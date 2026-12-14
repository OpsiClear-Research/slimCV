"""Compare warmed CPU pipelines on the same seeded images.

Install with python -m pip install ".[benchmark]", then run
python benchmarks/compare_pipeline.py --quick --workers 1
or add --dtype float64 uint8 --layout transposed stepped reversed.

Filters compare SlimCV plans with OpenCV, SciPy and scikit-image. Contrast
uses OpenCV and NumPy; NumPy arithmetic is not attributed to SciPy or skimage.
"""
import argparse
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
from statistics import median
import sys


WARMUPS = 17  # Include the pilot; allow the adaptive CPU scheduler to explore.
ORDER_SEED = 81
INPUT_SEED = 2026
SCORE_DTYPES = {'float32': 'float32', 'float64': 'float64', 'uint8': 'float64'}
LAYOUTS = ('contiguous', 'transposed', 'stepped', 'reversed')
BYTE_CONTRAST = 'uint8 contrast is unsupported: scale, add and clamp require floating-point input'


def _inputs(shape, dtype, layouts):
    import numpy as np

    # Match Workload.image() for float32 and uint8, and draw doubles directly.
    rng = np.random.default_rng(INPUT_SEED)
    dense = (rng.integers(256, size=shape, dtype=np.uint8) if dtype == 'uint8'
             else rng.random(shape, dtype=np.dtype(dtype)))
    logical_hash = hashlib.sha256(dense).hexdigest()
    h, w = shape
    for layout in layouts:
        if layout == 'contiguous':
            image = dense
        elif layout == 'transposed':
            image = np.empty((w, h), dtype=dtype).T
        elif layout == 'stepped':
            image = np.zeros((h, 2 * w), dtype=dtype)[:, ::2]
        elif layout == 'reversed':
            image = np.empty_like(dense)[:, ::-1]
        else:
            raise ValueError(f'unknown layout {layout!r}')
        # Keep the logical pixels, axis order and shape identical for every
        # layout. Check the entire backing allocation, including skipped bytes.
        storage_hash = logical_hash
        if image is not dense:
            image[...] = dense
            storage_hash = hashlib.sha256(image.base).hexdigest()
        yield image, {'shape': shape, 'input_dtype': image.dtype.name, 'layout': layout,
                      'strides': image.strides, 'input_sha256': logical_hash, 'storage_sha256': storage_hash}


def _cases(pipeline, cv, cv2, dtype='float32'):
    import numpy as np
    from scipy import ndimage as ndi
    from skimage import filters

    base = {work.name: work for work in pipeline.CASES}
    gaussian, scharr = base['gaussian'], base['scharr']
    sobel = replace(scharr, name='sobel', graph=lambda p, x: p.sobel(x),
                    eager=lambda a: cv._core.gradient(a, 'sobel'))
    edges = replace(sobel, name='gaussian_sobel', family='multi_op',
                    ops_per_site=gaussian.ops_per_site + sobel.ops_per_site,
                    graph=lambda p, x: p.sobel(p.gaussian(x)),
                    eager=lambda a: sobel.eager(gaussian.eager(a)))

    # A radius-one derivative repeats the endpoint. OpenCV's default
    # REFLECT_101 does not. The Gaussian needs a full 9-tap replicated halo.
    border = cv2.BORDER_REPLICATE
    score_type = np.dtype(SCORE_DTYPES[dtype]).type
    depth = cv2.CV_32F if score_type == np.float32 else cv2.CV_64F
    root_two = score_type(math.sqrt(2))

    def cv_gradient(a, derivative, scale):
        # Pack once inside the timed call rather than once per OpenCV axis.
        if not a.flags.c_contiguous:
            a = np.ascontiguousarray(a)
        x = derivative(a, depth, 1, 0, scale=scale, borderType=border)
        y = derivative(a, depth, 0, 1, scale=scale, borderType=border)
        magnitude = cv2.magnitude(x, y, x)
        magnitude /= root_two
        return magnitude

    def rms(x, y, divisor):
        x *= x
        y *= y
        x += y
        np.sqrt(x, out=x)
        x /= divisor
        return x

    # ndimage.sobel has smoothing weights [1, 2, 1]. ndimage has no
    # named Scharr primitive, so use its two correlations directly.
    scharr_x = np.array([[-3, 0, 3], [-10, 0, 10], [-3, 0, 3]], dtype=np.float64) / 16
    sobel_divisor = score_type(4) * root_two
    blur = {
        'opencv': lambda a: cv2.GaussianBlur(a, (9, 9), 1., sigmaY=1., borderType=border),
        'scipy': lambda a: ndi.gaussian_filter(a, 1., mode='nearest', truncate=4.),
        'scikit-image': lambda a: filters.gaussian(a, 1., mode='nearest', truncate=4., preserve_range=dtype != 'uint8'),
    }
    gradients = {
        'opencv': lambda a: cv_gradient(a, cv2.Sobel, 1 / 4),
        'scipy': lambda a: rms(ndi.sobel(a, axis=1, mode='nearest'),
                               ndi.sobel(a, axis=0, mode='nearest'), sobel_divisor),
        'scikit-image': lambda a: filters.sobel(a, mode='nearest'),
    }
    scharr_gradients = {
        'opencv': lambda a: cv_gradient(a, cv2.Scharr, 1 / 16),
        'scipy': lambda a: rms(ndi.correlate(a, scharr_x, mode='nearest'),
                               ndi.correlate(a, scharr_x.T, mode='nearest'), root_two),
        'scikit-image': lambda a: filters.scharr(a, mode='nearest'),
    }
    compound = {k: lambda a, g=g, b=blur[k]: g(b(a)) for k, g in gradients.items()}
    if dtype == 'uint8':
        # The SDK and scikit-image normalize bytes internally. OpenCV and
        # SciPy would quantize a byte blur. Wrap each *complete* operation
        # after composing it, so the timed conversion precedes the first
        # stencil and is never repeated on the intermediate float64 blur.
        for implementations in (blur, gradients, scharr_gradients, compound):
            for lib in ('opencv', 'scipy'):
                fn = implementations[lib]
                implementations[lib] = lambda a, fn=fn: fn(np.multiply(a, 1 / 255, dtype=np.float64, order='C'))

    def cv_contrast(a):
        result = cv2.multiply(a, 1.5)
        cv2.add(result, -0.25, result)
        cv2.max(result, 0., result)
        cv2.min(result, 1., result)
        # OpenCV 5's subtract signature requires two arrays, not scalar - array.
        return cv2.addWeighted(result, -1., result, 0., 1., result)

    def numpy_contrast(a):
        result = a * 1.5
        result -= 0.25
        np.clip(result, 0, 1, out=result)
        return np.subtract(1., result, out=result)

    # The last field is a strict threshold on the corresponding float score.
    cases = {
        'gaussian': (gaussian, blur, None),
        'sobel': (sobel, gradients, None),
        'scharr': (scharr, scharr_gradients, None),
        'gaussian_sobel': (edges, compound, None),
        'gaussian_sobel_mask': (edges, compound, 0.0625),
    }
    if dtype != 'uint8':
        cases['contrast'] = (base['contrast'], {'opencv': cv_contrast, 'numpy': numpy_contrast}, None)
    return cases


def _accuracy(image, reference, score, *, exact, threshold=None, mask=None, worst=None):
    import numpy as np

    def check(value, dtype):
        if not isinstance(value, np.ndarray) or value.shape != image.shape or value.dtype != dtype:
            raise ValueError(f'expected {image.shape} {np.dtype(dtype).name} array')
        if np.shares_memory(value, image):
            raise ValueError('output aliases the input')

    dtype = np.dtype(SCORE_DTYPES[image.dtype.name])
    check(reference, dtype)
    check(score, dtype)
    # Match run.py for external filters. The compiled plan must instead
    # match its unfused SDK kernels exactly, as must the pointwise arithmetic.
    atol = rtol = 0. if exact else (2e-6 if dtype == np.float32 else 2e-13)
    error = np.subtract(score, reference, dtype=np.float64)
    np.abs(error, out=error)
    maximum = float(error.max())
    if not math.isfinite(maximum):
        raise ValueError('nonfinite score or reference')
    if maximum == 0:
        outside, relative = 0, (0. if reference.any() else None)
    else:
        absolute = np.abs(reference, dtype=np.float64)
        outside = int(np.count_nonzero(error > atol + rtol * absolute))
        nonzero = absolute != 0
        np.divide(error, absolute, out=error, where=nonzero)
        relative = float(error.max(where=nonzero, initial=0.)) if nonzero.any() else None
    result = {'atol': atol, 'rtol': rtol, 'max_abs_error': maximum, 'max_rel_error': relative,
              'scores_outside_tolerance': outside, 'passed': outside == 0}
    if threshold is not None:
        check(mask, np.bool_)
        # Never hide flips near the decision boundary. A flip is explainable
        # only if the scores agree within tolerance AND the actual mask is the
        # exact strict comparison on this implementation's own score.
        flips = int(np.count_nonzero(mask != (reference > threshold)))
        wrong = int(np.count_nonzero(mask != (score > threshold)))
        result.update(mask_disagreements=flips, mask_disagreement_fraction=flips / mask.size,
                      incorrect_threshold_pixels=wrong, passed=outside == 0 and wrong == 0)
    if worst is None:
        return dict(result, validated_calls=1)
    worst['validated_calls'] += 1
    worst['passed'] &= result['passed']
    for key in ('max_abs_error', 'max_rel_error', 'scores_outside_tolerance',
                'mask_disagreements', 'mask_disagreement_fraction', 'incorrect_threshold_pixels'):
        if result.get(key) is not None:
            worst[key] = max(worst[key], result[key])
    return worst


def _thresholded(fn, threshold):
    def apply(image):
        # Preserve the score that actually produced the mask. Recomputing it
        # can change the last bit, e.g. with OpenCV's alignment-dependent SIMD.
        score = fn(image)
        return score, score > threshold
    return apply


def _compare(pipeline, case, image, provenance, repeat, target_ms):
    work, alternatives, threshold = case
    name = work.name if threshold is None else work.name + '_mask'
    storage = image if image.base is None else image.base
    reference = work.eager(image)
    plan = work.compile()
    if threshold is not None:
        # Retain the fused mask plan for timing. Its separate float plan must
        # match the SDK exactly, and every timed mask must match it exactly.
        slim_score = plan.run(image)
        plan = replace(work, graph=lambda p, x: p.greater(work.graph(p, x), threshold)).compile()
        alternatives = {k: _thresholded(f, threshold) for k, f in alternatives.items()}
    functions = {'slimcv': plan.run, **alternatives}

    def observe(lib, value, worst=None):
        if threshold is None:
            score, mask = value, None
        elif lib == 'slimcv':
            score, mask = slim_score, value
        else:
            score, mask = value
        return _accuracy(image, reference, score, exact=lib == 'slimcv' or name == 'contrast',
                         threshold=threshold, mask=mask, worst=worst)

    rows = {}
    for lib, fn in functions.items():
        for _ in range(WARMUPS - 1):
            fn(image)
        pilot, value = pipeline._timed(fn, image)
        accuracy = observe(lib, value)
        if lib == 'slimcv':
            output_dtype = value.dtype.name
        del value
        loops = max(1, min(1000, int(target_ms * 1e6 / pilot)))
        rows[lib] = {'accuracy': accuracy, 'loops': loops, 'samples_ns': []}
    if hashlib.sha256(storage).hexdigest() != provenance['storage_sha256']:
        raise ValueError(f'{name}: input mutated during warmup')
    row = {'case': name, **provenance, 'score_dtype': reference.dtype.name,
           'output_dtype': output_dtype, 'threshold': threshold, 'libraries': rows,
           'passed': all(r['accuracy']['passed'] for r in rows.values()), 'sample_order': []}
    if not row['passed']:
        return row  # Keep the error evidence, never publish an invalid speedup.

    rng = random.Random(ORDER_SEED)
    labels = list(functions)
    for _ in range(repeat):
        order = rng.sample(labels, len(labels))
        row['sample_order'].append(order)
        for lib in order:
            measurement = rows[lib]
            # Validate outside each timed call, without holding a batch of
            # full-size outputs alive or discarding all but the last result.
            elapsed = 0
            for _ in range(measurement['loops']):
                ns, value = pipeline._timed(functions[lib], image)
                elapsed += ns
                observe(lib, value, measurement['accuracy'])
                del value
            measurement['samples_ns'].append(elapsed / measurement['loops'])
    if hashlib.sha256(storage).hexdigest() != provenance['storage_sha256']:
        raise ValueError(f'{name}: input mutated during timing')
    row['plan_explain'] = plan.explain()
    if 'backend=cpu' not in row['plan_explain'] or 'backend=cuda' in row['plan_explain']:
        raise ValueError(f'{name}: expected CPU plan')
    for measurement in rows.values():
        ns = median(measurement['samples_ns'])
        measurement.update(median_ns=ns, mpixels_per_s=image.size * 1000 / ns, frames_per_s=1e9 / ns)
    row['passed'] = all(r['accuracy']['passed'] for r in rows.values())
    if row['passed']:
        for measurement in rows.values():
            measurement['time_over_slimcv'] = measurement['median_ns'] / rows['slimcv']['median_ns']
    return row


def _print_row(row):
    h, w = row['shape']
    for lib, measurement in row['libraries'].items():
        accuracy = measurement['accuracy']
        timing = (f"{measurement['median_ns'] / 1e6:9.4f} {measurement['mpixels_per_s']:9.1f} "
                  f"{measurement['time_over_slimcv']:7.2f}x" if row['passed'] else 'FAILED accuracy')
        print(f"{h}x{w} {row['input_dtype']:7} {row['layout']:10} {row['case']:20} {lib:12} "
              f"{timing} {accuracy['max_abs_error']:.3g} {accuracy.get('mask_disagreements', '-')}")


def _binary_digest(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as binary:
        for block in iter(lambda: binary.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quick', action='store_true', help='256 square, 3 repeats, 1 ms batches')
    parser.add_argument('--size', nargs='+', type=int, help='square sizes (default: pipeline shape 480x672)')
    parser.add_argument('--case', nargs='+', help='gaussian sobel scharr gaussian_sobel gaussian_sobel_mask contrast')
    parser.add_argument('--dtype', nargs='+', choices=SCORE_DTYPES, default=['float32'],
                        help='input types (default float32; uint8 omits float-only contrast)')
    parser.add_argument('--layout', nargs='+', choices=LAYOUTS, default=['contiguous'],
                        help='input views (default contiguous; noncontiguous requires size >= 2)')
    parser.add_argument('--workers', type=int, choices=range(1, 17), default=1, help='common CPU cap (default 1)')
    parser.add_argument('--repeat', type=int, help='interleaved rounds (default 7, minimum 3)')
    parser.add_argument('--target-ms', type=float, help='target duration per sample (default 5 ms)')
    parser.add_argument('--output', type=Path, help='JSON path (default: unique file under build/benchmarks/)')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args(argv)
    if args.repeat is None:
        args.repeat = 3 if args.quick else 7
    if args.target_ms is None:
        args.target_ms = 1. if args.quick else 5.
    if args.repeat < 3 or not math.isfinite(args.target_ms) or args.target_ms <= 0:
        parser.error('repeat must be at least 3 and target-ms must be finite and positive')
    if args.size and min(args.size) < 1:
        parser.error('sizes must be positive')
    if args.size and 1 in args.size and any(layout != 'contiguous' for layout in args.layout):
        parser.error('noncontiguous layouts require size >= 2; a 1x1 view is always contiguous')
    if 'uint8' in args.dtype and args.case and 'contrast' in args.case:
        parser.error(BYTE_CONTRAST)
    available = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1
    if args.workers > available:
        parser.error(f'only {available} logical CPUs available')
    now = datetime.now(timezone.utc)
    output = args.output or Path('build/benchmarks') / f'compare-pipeline-{now:%Y%m%dT%H%M%S%fZ}-{os.getpid()}.json'
    if output.exists() and not args.overwrite:
        parser.error(f'refusing to overwrite {output} without --overwrite')

    # Apply limits before any numerical imports, including pipeline.py.
    controls = dict.fromkeys(('OMP_NUM_THREADS', 'OMP_THREAD_LIMIT', 'OPENBLAS_NUM_THREADS',
                              'MKL_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'), str(args.workers))
    controls.update(OMP_DYNAMIC='FALSE', OMP_WAIT_POLICY='PASSIVE', SLIMCV_PIPELINE_BACKEND='cpu',
                    OPENCV_OPENCL_RUNTIME='disabled')
    os.environ.update(controls)
    os.environ.pop('SLIMCV_TUNING_PATH', None)
    try:
        import cv2
        import numpy as np
        import scipy
        import skimage
        import slimcv as cv
        if __package__:
            from . import pipeline
            from .provenance import source_fingerprint
        else:
            import pipeline
            from provenance import source_fingerprint
        case_sets = {dtype: _cases(pipeline, cv, cv2, dtype) for dtype in args.dtype}
    except ImportError as exc:
        parser.error(f'{exc}. Install SlimCV, opencv-python-headless, scipy and scikit-image with '
                     'python -m pip install ".[benchmark]"')
    for cases in case_sets.values():
        for name in args.case or ():
            if name not in cases:
                parser.error(f'unknown case {name!r}: choose from {", ".join(cases)}')
    omitted = [BYTE_CONTRAST] if 'uint8' in args.dtype and not args.case else []
    for reason in omitted:
        print(f'Skipping {reason}', file=sys.stderr)
    cv.set_num_threads(args.workers)
    cv2.setNumThreads(args.workers)
    cv2.ocl.setUseOpenCL(False)
    if cv2.ocl.useOpenCL() or cv2.getNumThreads() != args.workers or cv.get_num_threads() != args.workers:
        parser.error('could not enforce the requested CPU controls')

    metadata = {
        'timestamp_utc': now.isoformat(), 'command': sys.argv if argv is None else [__file__, *argv],
        'platform': platform.platform(), 'cpu': platform.processor(), 'machine': platform.machine(),
        'available_cpus': available, 'python': platform.python_version(), 'numpy': np.__version__,
        'opencv': cv2.__version__, 'scipy': scipy.__version__, 'scikit_image': skimage.__version__,
        'slimcv': cv.__version__, 'avx2': cv.has_avx2(), 'openmp': cv._core.has_openmp,
        'controls': controls, 'slimcv_threads': cv.get_num_threads(), 'opencv_threads': cv2.getNumThreads(),
        'opencv_opencl': cv2.ocl.useOpenCL(), 'opencv_optimized': cv2.useOptimized(),
        'input_seed': INPUT_SEED, 'order_seed': ORDER_SEED, 'warmups': WARMUPS, 'repeat': args.repeat,
        'dtypes': args.dtype, 'layouts': args.layout, 'omitted_cases': omitted,
        'target_ms': args.target_ms, 'binary_sha256': _binary_digest(cv._core.__file__),
        'workload_sha256': hashlib.sha256(Path(pipeline.__file__).read_bytes().replace(b'\r\n', b'\n')).hexdigest(),
        'driver_sha256': hashlib.sha256(Path(__file__).read_bytes().replace(b'\r\n', b'\n')).hexdigest(),
        **source_fingerprint(Path(__file__).resolve().parents[1]),
        'scope': 'Warm allocation-inclusive CPU calls in ns/call, including input conversions and packing. '
                 'Excludes compilation, input generation and checks. Thread settings are caps, not observed '
                 'parallelism. Contrast compares OpenCV and NumPy only.',
        'inputs': 'Same logical pixels across layouts; signed byte strides. input_sha256 hashes logical C-order '
                  'bytes; storage_sha256 hashes the backing allocation including zero padding.',
        'filters': 'Nearest borders; Gaussian sigma=1 radius=4; RMS of Sobel /4 or Scharr /16 derivatives. '
                   'SciPy uses ndimage.sobel or two Scharr correlations and NumPy RMS. External masks use NumPy >. '
                   'OpenCV gradients pack strided views once per call. SlimCV and scikit-image normalize uint8 '
                   'internally; OpenCV and SciPy use a timed NumPy float64 multiply by 1/255 before the first filter.',
        'accuracy': 'Against unfused SlimCV SDK (NumPy for contrast); |error| <= atol + rtol * |reference|. '
                    'Error and disagreement fields are maxima over the pilot and every timed call. '
                    'Max relative error excludes zero references. External masks must match their same-call score '
                    'exactly; SlimCV masks and the separate float plan must match the SDK exactly.',
    }
    template = next(iter(case_sets.values()))['gaussian'][0]
    sizes = args.size or ([256] if args.quick else [])
    shapes = [(n, n) for n in sizes] or [template.shape]
    results = []
    print(f'CPU cap {args.workers}; median ms, MPix/s, time / SlimCV, max abs error, max mask disagreements')
    for shape in shapes:
        for dtype, cases in case_sets.items():
            for image, provenance in _inputs(shape, dtype, args.layout):
                for name in args.case or cases:
                    row = _compare(pipeline, cases[name], image, provenance, args.repeat, args.target_ms)
                    results.append(row)
                    _print_row(row)
    passed = all(row['passed'] for row in results)
    report = {'schema_version': 1, 'metadata': metadata, 'results': results, 'passed': passed}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w' if args.overwrite else 'x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(f'Full report written to {output}')
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
