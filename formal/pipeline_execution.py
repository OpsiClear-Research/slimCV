"""Run an installed image plan and verify the executed host or resident path."""
from contextlib import contextmanager
import os

import numpy as np
import slimcv as cv

if __package__:
    from .pipeline_evidence import _SCHEDULE, _VALID_SIMD
else:
    from pipeline_evidence import _SCHEDULE, _VALID_SIMD


def equal(actual, expected, label):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise AssertionError(f'{label}: expected {expected.shape} {expected.dtype}, got {actual.shape} {actual.dtype}')
    bits = f'u{actual.itemsize}'
    np.testing.assert_array_equal(actual.view(bits), expected.view(bits), err_msg=label)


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


def dispatch(report, backend):
    # The pipeline header reports host capabilities, not the executed kernel.
    schedules = _SCHEDULE.findall(report)
    if (not schedules or len(schedules) != report.count('backend=') or 'fallback' in report.lower()
            or any(ran != backend for _, ran in schedules)):
        raise RuntimeError(f'expected executed {backend} schedule without fallback: {report}')
    for simd, _ in schedules:
        if backend == 'cuda' and simd != 'none':
            raise RuntimeError(f'invalid CUDA dispatch: {report}')
        if backend == 'cpu' and (simd not in _VALID_SIMD or ('SLIMCV_DISABLE_SIMD' in os.environ and simd != 'scalar')):
            raise RuntimeError(f'invalid CPU dispatch: {report}')
    return schedules[0][0]


def host(plan, data, backend='cpu', out=None):
    with _backend(backend):
        result = plan.run(data) if out is None else plan.run_into(out, data)
        report = plan.explain()
    simd = dispatch(report, backend)
    if out is not None and result is not out:
        raise AssertionError('run_into did not return the supplied output')
    execution = dict(backend=backend, explain=report)
    if backend == 'cpu':
        execution['simd'] = simd
    return result, execution


def download(image, device):
    if not isinstance(image, cv.DeviceImage) or image.device != device:
        raise RuntimeError(f'expected a resident CUDA result on device {device}')
    return image.download()
