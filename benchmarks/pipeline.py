"""Isolated workloads and host probes for formal/verify_pipeline_perf.py.

Each --case measures one worker cap and one side (plan or --eager). The
driver compares their results across fresh processes. Only the plan worker
continues into paired warm measurements, after recording its first call.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
import hashlib
import json
import os
import platform
from statistics import median
import sys
from time import perf_counter_ns
from typing import Callable

import numpy as np
import slimcv as cv


@dataclass(frozen=True)
class Workload:
    name: str
    family: str
    shape: tuple[int, ...]
    dtype: str
    ops_per_site: int
    graph: Callable
    eager: Callable
    strided: bool = False
    single_shot: bool = False
    channels: int = 1

    def compile(self):
        p = cv.Pipeline()
        outputs = self.graph(p, p.input())
        return p.compile(*outputs) if isinstance(outputs, tuple) else p.compile(outputs)

    def image(self):
        rng = np.random.default_rng(2026)
        if self.strided:
            h, w = self.shape
            return rng.random((h, 2 * w), dtype=np.float32)[::-1, ::2]
        if self.dtype == 'uint8':
            return rng.integers(256, size=self.shape, dtype=np.uint8)
        return rng.random(self.shape, dtype=np.float32)


def _branches(p, x):
    smooth = p.gaussian(x)
    return p.greater(p.scharr(smooth), 0.0625), p.greater(p.prewitt(smooth), 0.03125)


def _eager_branches(image):
    smooth = cv._core.gaussian(image)
    return cv._core.gradient(smooth, 'scharr') > 0.0625, cv._core.gradient(smooth, 'prewitt') > 0.03125


# Use the unfused SDK kernels, not public wrappers with different rounding.
# Work counts are per pixel/voxel: radius-4 symmetric Gaussian = 1+4*3 per
# axis, gradient magnitude = 2*8+5, RGB dot = 5. Count a comparison as one.
_HW = (480, 672)
_POINT = Workload('contrast', 'pointwise', _HW, 'float32', 5,
                  lambda p, x: p.invert(p.clamp(p.add(p.scale(x, 1.5), -0.25))),
                  lambda a: 1 - np.clip(a * 1.5 - 0.25, 0, 1))
_RGB = Workload('rgb_edges', 'multi_op', (*_HW, 3), 'uint8', 5 + 26 + 21 + 1,
                lambda p, x: p.greater(p.sobel(p.gaussian(p.rgb2gray(x))), 0.0625),
                lambda a: cv._core.gradient(cv._core.gaussian(cv._core.rgb2gray(a)), 'sobel') > 0.0625,
                channels=3)
_VOLUME = Workload('volume', 'separable', (24, 112, 128), 'float32', 3 * 13,
                   lambda p, x: p.call(cv.filters.gaussian, x), cv.filters.gaussian)
CASES = (
    _POINT,
    replace(_POINT, name='strided_contrast', strided=True),
    Workload('scharr', 'stencil', _HW, 'float32', 21,
             lambda p, x: p.scharr(x), lambda a: cv._core.gradient(a, 'scharr')),
    Workload('gaussian', 'separable', _HW, 'float32', 26,
             lambda p, x: p.gaussian(x), cv._core.gaussian),
    Workload('mean', 'reduction', _HW, 'uint8', 1,
             lambda p, x: p.call(cv.filters.threshold_mean, x), cv.filters.threshold_mean),
    Workload('edge_pair', 'branched', _HW, 'float32', 26 + 2 * (21 + 1), _branches, _eager_branches),
    _RGB,
    _VOLUME,
    Workload('signed_sobel_1d', 'stencil', (322_561,), 'float32', 1,
             lambda p, x: p.sobel(x), cv._core.sobel),
    # Odd row and plane sizes put worker boundaries inside the volume.
    # Three dense 18-tap derivatives, three squares, two adds, sqrt and divide.
    Workload('sobel_3d', 'stencil', (17, 63, 129), 'float32', 3 * 18 * 2 + 7,
             lambda p, x: p.sobel(x), cv._core.sobel),
    # Four Gaussian passes, then four dense 54-tap derivatives and RMS.
    Workload('gaussian_scharr_4d', 'multi_op', (4, 8, 8, 128), 'float32', 4 * 13 + 4 * 54 * 2 + 9,
             lambda p, x: p.scharr(p.gaussian(x)),
             lambda a: cv._core.gradient(cv._core.gaussian(a), 'scharr')),
    replace(_RGB, name='rgb_edges_1080p', shape=(1080, 1920, 3), single_shot=True),
    Workload('sobel_mask_4k', 'stencil', (2160, 3840), 'float32', 22,
             lambda p, x: p.greater(p.sobel(x), 0.25),
             lambda a: cv._core.gradient(a, 'sobel') > 0.25, single_shot=True),
    Workload('invert_mask_8k', 'pointwise', (4320, 7680), 'uint8', 2,
             lambda p, x: p.greater(p.invert(x), 127), lambda a: ~a > 127, single_shot=True),
    replace(_VOLUME, name='volume_8m', shape=(128, 256, 256), single_shot=True),
)


def _peak_rss():
    if sys.platform != 'win32':
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak if sys.platform == 'darwin' else peak * 1024

    import ctypes as ct

    class Counters(ct.Structure):
        _fields_ = [('cb', ct.c_ulong), ('faults', ct.c_ulong),
                    ('peak_working_set', ct.c_size_t), ('remaining', ct.c_size_t * 7)]

    info = Counters()
    info.cb = ct.sizeof(info)
    get_info = ct.WinDLL('kernel32', use_last_error=True).K32GetProcessMemoryInfo
    if not get_info(ct.c_void_p(-1), ct.byref(info), info.cb):
        raise ct.WinError(ct.get_last_error())
    return info.peak_working_set


def _probe(workers):
    # Effective CPU ceilings, not theoretical device peaks. Pre-fault both
    # sides of the stream and keep the fp32 add working set cache-resident.
    src = np.ones((workers, (4 << 20) // workers), dtype=np.float32)
    dst = np.ones_like(src)
    lanes, passes = 65536, 64

    def copy(i):
        np.copyto(dst[i], src[i])

    def add(i):
        a, b = src[i, :lanes], dst[i, :lanes]
        for _ in range(passes):
            np.add(a, b, out=b)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        def measure(fn):
            samples = []
            for _ in range(7):
                start = perf_counter_ns()
                if workers == 1:
                    fn(0)
                else:
                    for _ in pool.map(fn, range(workers)):
                        pass
                samples.append(perf_counter_ns() - start)
            return samples[2:]

        copy_ns, add_ns = measure(copy), measure(add)
    copy_bytes, add_ops = 2 * src.nbytes, passes * lanes * workers
    return {'copy_gbps': copy_bytes / median(copy_ns), 'copy_bytes': copy_bytes,
            'copy_samples_ns': copy_ns, 'fp32_add_gops': add_ops / median(add_ns),
            'fp32_add_ops': add_ops, 'fp32_add_samples_ns': add_ns}


def calibrate(workers):
    available = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1
    if workers is None:
        workers = min(4, available) if cv._core.has_openmp else 1
    cv.set_num_threads(workers)
    hardware = json.loads(cv.hardware_report())
    digest = hashlib.sha256()
    with open(cv._core.__file__, 'rb') as binary:
        for chunk in iter(lambda: binary.read(1 << 20), b''):
            digest.update(chunk)
    caps = [1, workers] if workers > 1 else [1]
    return {'hardware': hardware, 'worker_caps': caps, 'openmp': cv._core.has_openmp,
            'available_cpus': available, 'os': sys.platform, 'arch': platform.machine(),
            'python': platform.python_version(), 'numpy': np.__version__, 'slimcv': cv.__version__,
            'binary_sha256': digest.hexdigest(), 'ceilings': {str(n): _probe(n) for n in caps}}


def _output_array(value, image):
    array = np.asarray(value)
    if np.shares_memory(array, image):
        raise AssertionError('workload returned input storage')
    return array


def _hash_output(value, image, digest):
    # Validate the actual cold results without transferring large arrays or
    # running the other implementation in a single-shot worker.
    if isinstance(value, tuple):
        digest.update(f'tuple:{len(value)}:'.encode())
        return sum(_hash_output(branch, image, digest) for branch in value)
    array = _output_array(value, image)
    digest.update(f'{type(value)}:{array.dtype.str}:{array.shape}:'.encode())
    digest.update(array if array.flags.c_contiguous else np.ascontiguousarray(array))
    return array.nbytes


def check_output(actual, expected, image):
    if isinstance(expected, tuple):
        if not isinstance(actual, tuple) or len(actual) != len(expected):
            raise AssertionError('wrong branch count')
        return sum(check_output(a, e, image) for a, e in zip(actual, expected))
    got, want = _output_array(actual, image), np.asarray(expected)
    if type(actual) is not type(expected) or got.dtype != want.dtype or not np.array_equal(got, want):
        raise AssertionError(f'pipeline {got.shape} {got.dtype} differs from eager {want.shape} {want.dtype}')
    return got.nbytes


def _timed(fn, image, loops=1):
    start = perf_counter_ns()
    for _ in range(loops - 1):
        fn(image)
    result = fn(image)
    return (perf_counter_ns() - start) // loops, result


def _measure(case, image, repeat, eager):
    before = _peak_rss()
    if eager:
        elapsed, result = _timed(case.eager, image)
        peak = _peak_rss()
        row = {'reference_first_ns': elapsed, 'pre_reference_peak_rss_bytes': before,
               'reference_first_run_peak_rss_bytes': peak}
    else:
        start = perf_counter_ns()
        plan = case.compile()
        compile_ns = perf_counter_ns() - start
        cold, result = _timed(plan.run, image)
        peak = _peak_rss()
        row = {'compile_ns': compile_ns, 'cold_ns': cold, 'pre_plan_peak_rss_bytes': before,
               'first_run_peak_rss_bytes': peak, 'cold_explain': plan.explain()}

    digest = hashlib.sha256()
    row['output_bytes'] = _hash_output(result, image, digest)
    row['output_sha256'] = digest.hexdigest()
    if not eager and not case.single_shot:
        # This local eager pilot sizes the warm loops, never the cold comparison.
        pilot, expected = _timed(case.eager, image)
        check_output(result, expected, image)
        del result
        # Let the adaptive scheduler explore before taking paired AB/BA samples.
        for _ in range(17):
            check_output(plan.run(image), expected, image)
        loops = min(16, max(1, int(300_000 / pilot)))
        functions = (plan.run, case.eager)
        samples = ([], [])
        for index in range(repeat):
            for side in ((0, 1) if index % 2 else (1, 0)):
                elapsed, value = _timed(functions[side], image, loops)
                samples[side].append(elapsed)
                check_output(value, expected, image)
                del value
        row.update(loops=loops, warm_samples_ns=samples[0], reference_samples_ns=samples[1],
                   warm_explain=plan.explain())
    return row


def benchmark(case, workers, repeat, *, eager=False):
    original = cv.get_num_threads()
    try:
        # hardware_report() starts a worker team. Only the probe process calls it.
        cv.set_num_threads(workers)
        image = case.image()
        storage = image.base if case.strided else image
        initial = hashlib.sha256(storage).hexdigest()
        row = _measure(case, image, repeat, eager)
        row['workers'] = cv.get_num_threads()
        if row['workers'] != workers:
            raise AssertionError('workload changed the worker limit')
    finally:
        cv.set_num_threads(original)
    if hashlib.sha256(storage).hexdigest() != initial:
        raise AssertionError('workload mutated its input')
    sites = image.size // case.channels
    metadata = {'name': case.name, 'family': case.family, 'shape': image.shape, 'dtype': image.dtype.name,
                'strides': image.strides, 'sites': sites, 'useful_ops': sites * case.ops_per_site,
                'input_bytes': image.nbytes, 'input_sha256': initial, 'single_shot': case.single_shot}
    return {'case': metadata, 'run': row}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cases = {case.name: case for case in CASES}
    parser.add_argument('--case', choices=cases, help='measure one workload instead of probing the host')
    parser.add_argument('--eager', action='store_true', help='measure the isolated eager first call for --case')
    parser.add_argument('--workers', type=int, choices=range(1, 17))
    parser.add_argument('--repeat', type=int, default=7)
    parser.add_argument('--smoke', action='store_true', help='list only compact workloads')
    args = parser.parse_args()
    if args.case:
        if args.repeat < 3:
            parser.error('at least three paired samples required')
        result = benchmark(cases[args.case], args.workers or 1, args.repeat, eager=args.eager)
    else:
        if args.eager:
            parser.error('--eager requires --case')
        result = calibrate(args.workers)
        result['cases'] = [c.name for c in CASES if not (args.smoke and c.single_shot)]
    print(json.dumps(result, allow_nan=False, separators=(',', ':')))


if __name__ == '__main__':
    main()
