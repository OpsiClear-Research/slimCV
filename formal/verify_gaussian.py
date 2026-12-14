"""Check installed Gaussian plans against the unfused SDK and independent fast arithmetic."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import re

import numpy as np
from scipy.ndimage import gaussian_filter
import slimcv as cv

if __package__:
    from .gaussian_evidence import evidence, fast_error_bound
else:
    from gaussian_evidence import evidence, fast_error_bound


def _cases():
    rng = np.random.default_rng(24601)
    yield 'identity', np.array([[-0., 0., -1., 1.]], np.float32), 0., 'nearest', 4.
    yield 'singleton', np.array([[-0.]], np.float32), 1., 'reflect', 4.
    impulse = np.zeros((2, 7), np.float32)
    impulse[0, 0], impulse[-1, -1] = 1., -1.
    yield 'repeated_reflection', impulse, 2., 'reflect', 4.
    # Switching the separable passes changes low bits after cancellation.
    yield 'axis_order', np.array([[2.**27, -(2.**27)], [2., 2.]], np.float32), 1., 'reflect', 1.
    for width, sigma, mode in ((8, .5, 'nearest'), (9, 1., 'reflect'), (31, 2., 'nearest'),
                               (32, 1., 'nearest'), (33, .5, 'reflect'), (4097, 2., 'reflect')):
        yield f'width_{width}', rng.uniform(-1., 1., (35, width)).astype(np.float32), sigma, mode, 4.
    yield 'strided', rng.standard_normal((13, 138), dtype=np.float32)[::-1, ::-2], 1.3, 'nearest', 2.75
    yield 'shared', rng.random((83, 117), dtype=np.float32), 1., 'reflect', 4.
    # Weighting each neighbor before summing is essential on the plateau.
    extreme = np.full((5, 69), np.finfo(np.float32).max * .75, np.float32)
    extreme[:, 35:] *= -1
    extreme[2, 34] = np.finfo(np.float32).max
    yield 'finite_extremes', extreme, 4.125, 'reflect', 4.
    tiny = np.arange(-112, 113, dtype=np.float32).reshape(9, 25) * np.float32(2.**-149)
    yield 'subnormals', tiny, 1., 'nearest', 4.
    yield 'bytes', rng.integers(0, 256, (11, 67), dtype=np.uint8), .5, 'reflect', 4.
    yield 'double', rng.standard_normal((7, 65)), 2., 'nearest', 4.


def _equal(actual, expected, label):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise AssertionError(f'{label}: expected {expected.shape} {expected.dtype}, got {actual.shape} {actual.dtype}')
    bits = f'u{actual.itemsize}'
    np.testing.assert_array_equal(actual.view(bits), expected.view(bits), err_msg=label)


def _pass_axis0(data, kernel, mode):
    radius, n = len(kernel) - 1, len(data)
    indices = np.arange(-radius, n + radius, dtype=np.intp)
    if mode == 'nearest':
        np.clip(indices, 0, n - 1, out=indices)
    else:
        indices %= 2 * n
        np.minimum(indices, 2 * n - 1 - indices, out=indices)
    padded = data[indices]
    acc = data * kernel[0]
    for k, weight in enumerate(kernel[1:], 1):
        left, right = radius - k, radius + k
        acc += padded[left:left + n] * weight + padded[right:right + n] * weight
    return acc


def _fast_reference(data, sigma, mode, radius):
    """Evaluate the rounded two-pass contract independently of SlimCV's kernels."""
    if not radius:
        return data
    raw, half_sum = [1.], 0.
    for k in range(1, radius + 1):
        x = k / sigma
        weight = math.exp(-.5 * x * x)
        half_sum += weight
        raw.append(weight)
    total = 1. + 2. * half_sum
    kernel = np.array([w / total for w in raw], dtype=np.float32)
    with np.errstate(under='ignore'):
        vertical = _pass_axis0(data, kernel, mode)
        return _pass_axis0(vertical.T, kernel, mode).T


def _check_error(actual, data, sigma, mode, radius, max_abs_input):
    # A nonnegative, normalized kernel is nonexpansive in the infinity norm.
    # Compare in double, not relative to a possibly cancelled output pixel.
    ref = data if not radius else gaussian_filter(data, sigma, mode=mode, radius=radius, output=np.float64)
    bound = fast_error_bound(radius, max_abs_input)
    error = float(np.max(np.abs(actual - ref)))
    if not math.isfinite(bound) or not 0 <= error <= bound:
        raise AssertionError(f'fast Gaussian error {error} exceeds bound {bound} at radius {radius}')
    return error, bound


@contextmanager
def _backend(name):
    key = 'SLIMCV_PIPELINE_BACKEND'
    saved = os.environ.get(key)
    os.environ[key] = name
    try:
        yield
    finally:
        if saved is None:
            del os.environ[key]
        else:
            os.environ[key] = saved


def _dispatch(report, backend):
    # The pipeline header reports host capabilities, not the executed kernel.
    schedules = re.findall(r'\bsimd=(\S+)\s+backend=(\S+)', report)
    if (not schedules or len(schedules) != report.count('backend=') or 'cuda fallback' in report
            or any(ran != backend for _, ran in schedules)):
        raise RuntimeError(f'expected executed {backend} schedule without fallback: {report}')
    for simd, _ in schedules:
        if backend == 'cpu' and (simd == 'none' or ('SLIMCV_DISABLE_SIMD' in os.environ and simd != 'scalar')):
            raise RuntimeError(f'invalid CPU dispatch: {report}')
    return schedules[0][0]


def _host(plan, data, backend='cpu', out=None):
    with _backend(backend):
        result = plan.run(data) if out is None else plan.run_into(out, data)
        report = plan.explain()
    simd = _dispatch(report, backend)
    if out is not None and result is not out:
        raise AssertionError('run_into did not return the supplied output')
    execution = dict(backend=backend, explain=report)
    if backend == 'cpu':
        execution['simd'] = simd
    return result, execution


def _download(image, device):
    if not isinstance(image, cv.DeviceImage) or image.device != device:
        raise RuntimeError(f'expected a resident CUDA result on device {device}')
    return image.download()


def _branches(data, options, precise, fast, backend):
    """Check private and returned prefixes against independent executions, including after reuse."""
    p = cv.Pipeline()
    x = p.input()
    exact = p.gaussian(x, **options)
    approx = p.gaussian(x, **options, precision='fast')
    masks, thresholds = [], []
    for name in ('sobel', 'scharr'):
        a, b = (cv._core.gradient(image, name) for image in (precise, fast))
        i = np.abs(a - b).argmax()
        if a.flat[i] == b.flat[i]:
            raise AssertionError(f'{name} case does not distinguish fast from precise')
        # An exactly representable limit makes both > versus >= and an
        # accidental switch to the other precision observable.
        thresholds.append(float(min(a.flat[i], b.flat[i])))
    for blur in (exact, approx):
        masks.extend((p.greater(p.sobel(blur), thresholds[0]), p.greater(p.scharr(blur), thresholds[1])))
    nodes = (exact, p.gaussian(x, **options, precision='precise'), approx, p.gaussian(approx, **options), *masks)
    single = [p.compile(node) for node in nodes]
    shared = p.compile(*nodes, approx)
    private = (p.compile(*masks[:2]), p.compile(*masks[2:]))
    previous = []
    for pixels in (data, np.ascontiguousarray(data[::-1, ::-1])):
        expected = [_host(plan, pixels)[0] for plan in single]
        if pixels is data:
            reference = [precise, precise, fast, cv._core.gaussian(fast, **options)]
            for blur in (precise, fast):
                reference.extend(cv._core.gradient(blur, name) > limit
                                 for name, limit in zip(('sobel', 'scharr'), thresholds, strict=True))
            for actual, ref in zip(expected, reference, strict=True):
                _equal(actual, ref, 'independent branch vs unfused SDK')
            expected = reference
        cpu = _host(shared, pixels)[0]
        if cpu[2] is not cpu[-1] or np.shares_memory(cpu[0], cpu[1]):
            raise AssertionError('repeated or independently requested CPU outputs lost ownership')
        for actual, ref in zip(cpu[:-1], expected, strict=True):
            _equal(actual, ref, 'shared CPU branch')
        for plan, refs in zip(private, (expected[4:6], expected[6:]), strict=True):
            for mask, ref in zip(_host(plan, pixels)[0], refs, strict=True):
                _equal(mask, ref, 'private CPU mask')
        if backend == 'cuda':
            source = cv.DeviceImage.upload(pixels)
            device = source.device
            live = shared.run_device(source)
            if live[2] is not live[-1] or live[0] is live[1]:
                raise AssertionError('repeated or independently requested CUDA outputs lost ownership')
            for plan, ref in zip(single, expected, strict=True):
                _equal(_download(plan.run_device(source), device), ref, 'independent CUDA branch')
            for plan, refs in zip(private, (expected[4:6], expected[6:]), strict=True):
                for mask, ref in zip(plan.run_device(source), refs, strict=True):
                    _equal(_download(mask, device), ref, 'private CUDA mask')
            _equal(source.download(), pixels, 'resident input changed')
            del source
        else:
            live = cpu
        if previous and any(a is b for a, b in zip(previous[0][0], live[:-1], strict=True)):
            raise AssertionError(f'{backend} returned a live result again for a different submission')
        previous.append((live[:-1], expected))
    del shared, private, single
    for images, expected in previous:
        for output, ref in zip(images, expected, strict=True):
            if backend == 'cuda':
                _download(output, device).fill(0)
                output = _download(output, device)
            _equal(output, ref, f'{backend} output after second submission')


def verify(backend='cpu'):
    if backend not in ('cpu', 'cuda'):
        raise ValueError('backend must be cpu or cuda')
    if backend == 'cuda' and not cv.gpu_available():
        raise RuntimeError('CUDA verification requires a CUDA-enabled build and a visible device')
    rows = []
    for case, data, sigma, mode, truncate in _cases():
        options = dict(sigma=sigma, mode=mode, truncate=truncate)
        radius = math.floor(sigma * truncate + .5)
        dense = np.ascontiguousarray(data)
        max_abs_input = float(np.max(np.abs(dense)))
        precise = cv._core.gaussian(dense, **options)
        references = {'precise': precise}
        if data.dtype == np.float32:
            references['fast'] = _fast_reference(dense, sigma, mode, radius)
        if case == 'shared':
            _branches(dense, options, precise, references['fast'], backend)
        for precision, reference in references.items():
            p = cv.Pipeline()
            x = p.input()
            node = p.gaussian(x, **options) if precision == 'precise' else p.gaussian(x, **options, precision='fast')
            plan = p.compile(node)
            label = f'{case}/{precision}'
            cpu, execution = _host(plan, data)
            if radius and dense.shape[1] >= 8 and cv._core.has_avx2() and execution['simd'] != 'avx2':
                raise RuntimeError(f'{label}: expected AVX2 Gaussian dispatch: {execution["explain"]}')
            _equal(cpu, reference, f'{label} CPU')
            actual = cpu
            checks = ['run', 'run_into']
            if not data.flags.c_contiguous:
                checks.append('strided')
            if case == 'shared':
                checks.extend(('mixed_precision', 'shared_masks', 'output_lifetime'))
            if backend == 'cuda':
                host, execution = _host(plan, data, 'cuda')
                _equal(host, cpu, f'{label} host CUDA')
                source = cv.DeviceImage.upload(dense)
                actual = _download(plan.run_device(source), source.device)
                _equal(actual, cpu, f'{label} resident CUDA')
                execution.update(resident=True, device=source.device)
                checks.append('run_device')
            out = np.full(reference.shape, np.nan, dtype=reference.dtype)
            _host(plan, dense, backend, out)
            _equal(out, cpu, f'{label} preallocated')
            error, bound = (0., 0.)
            if precision == 'fast':
                error, bound = _check_error(actual, dense, sigma, mode, radius, max_abs_input)
            rows.append(dict(case=case, precision=precision, passed=True, bitwise=True, checks=checks,
                             shape=list(data.shape), dtype=data.dtype.name, mode=mode, sigma=sigma, truncate=truncate,
                             radius=radius, max_abs_input=max_abs_input, max_abs_error=error,
                             error_bound=bound, **execution))
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--receipt', type=Path)
    args = parser.parse_args(argv)
    if args.receipt:
        args.receipt.unlink(missing_ok=True)
    rows = verify(args.backend)
    payload = json.dumps(evidence('gaussian', args.backend, rows), allow_nan=False, indent=2) + '\n'
    if args.receipt:
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        args.receipt.write_text(payload, encoding='utf-8')
    else:
        print(payload, end='')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
