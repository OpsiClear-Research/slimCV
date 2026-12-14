"""Build and check Gaussian receipts without probing CUDA for CPU verification."""
from __future__ import annotations

import re
import sys

if __package__:
    from .pipeline_evidence import (
        _check_finite, _require, _successful, _text, environment, valid_schedule, validate_dispatch, validate_environment,
    )
else:
    from pipeline_evidence import (
        _check_finite, _require, _successful, _text, environment, valid_schedule, validate_dispatch, validate_environment,
    )

_VALID_PRECISIONS = ('precise', 'fast')
_PRECISION = re.compile(r'\bprecision=(\S+)')
_SOURCES = ('src/image_gaussian.hpp', 'src/pipeline_fast_gaussian.hpp')


def _nonnegative(row, key):
    value = row.get(key)
    # Reject booleans and oversized JSON integers without converting them to double.
    _require(type(value) in (int, float) and 0 <= value <= sys.float_info.max,
             f'{key} must be finite and nonnegative')
    return value


def fast_error_bound(radius: int, max_abs_input: float) -> float:
    """Absolute error budget for two normalized, nonexpansive float32 passes."""
    if radius == 0:
        return 0.0
    # Per summand: rounded weight, product, pair, r accumulations, and
    # one allowance for double kernel/reference rounding in each pass.
    nu = 2 * (radius + 4) * 2.0**-24
    # Each pass also has 4r+1 operations with up to half a subnormal ULP.
    return (nu * max_abs_input + (4 * radius + 1) * 2.0**-149) / (1 - nu)


def _numeric_row(row, label):
    precision, backend = row['precision'], row['backend']
    report = row.get('explain')
    _require(valid_schedule(report, row) and set(_PRECISION.findall(report)) == {precision},
             f'{label}: execution contradicts schedule')
    checks = row.get('checks')
    _require(row.get('bitwise') is True and isinstance(checks, list) and all(_text(c) for c in checks) and
             'run' in checks and 'run_into' in checks and ('run_device' in checks) == (backend == 'cuda'),
             f'{label}: missing bitwise execution evidence')
    radius = row.get('radius')
    sigma, truncate = _nonnegative(row, 'sigma'), _nonnegative(row, 'truncate')
    extent = 0 if sigma <= 1e-15 else sigma * truncate
    _require(type(radius) is int and 0 <= radius <= 100_000 and radius - .5 <= extent < radius + .5,
             f'{label}: invalid Gaussian radius')
    shape = row.get('shape')
    _require(isinstance(shape, list) and len(shape) == 2 and all(type(n) is int and n > 0 for n in shape)
             and row.get('mode') in ('nearest', 'reflect') and row.get('dtype') in ('uint8', 'float32', 'float64'),
             f'{label}: invalid Gaussian input')
    maximum = _nonnegative(row, 'max_abs_input')
    error = _nonnegative(row, 'max_abs_error')
    bound = _nonnegative(row, 'error_bound')
    if precision == 'precise':
        _require(error == bound == 0, f'{label}: precise Gaussian requires zero error and bound')
    else:
        _require(row['dtype'] == 'float32' and maximum <= float.fromhex('0x1.fffffep127'),
                 f'{label}: fast Gaussian requires float32 input')
        _require(bound == fast_error_bound(radius, maximum) and error <= bound,
                 f'{label}: incorrect or exceeded fast Gaussian error bound')


def _validate_rows(kind, backend, rows):
    _require(kind in ('gaussian', 'gaussian_perf') and backend in ('cpu', 'cuda'), 'invalid kind or backend')
    _require(isinstance(rows, list) and rows, 'rows must be a nonempty list')
    seen = set()
    simds = set()
    radii = {precision: set() for precision in _VALID_PRECISIONS}
    for index, row in enumerate(rows):
        label = f'rows[{index}]'
        _successful(row, label)
        precision, case = row.get('precision'), row.get('case')
        _require(precision in _VALID_PRECISIONS and _text(case) and (precision, case) not in seen,
                 f'{label}: invalid or duplicate precision/case')
        seen.add((precision, case))
        validate_dispatch(row, backend, label, simds)
        if kind == 'gaussian':
            _numeric_row(row, label)
            radii[precision].add(row['radius'])
        else:
            _require(_nonnegative(row, 'median_ns') > 0 and type(row.get('workers')) is int and row['workers'] > 0
                     and type(row.get('peak_bytes')) is int and row['peak_bytes'] >= 0,
                     f'{label}: invalid performance measurement')
    _require({p for p, _ in seen} == set(_VALID_PRECISIONS), 'both Gaussian precisions must be exercised')
    if kind == 'gaussian':
        _require(all({2, 4, 8} <= values for values in radii.values()),
                 'both precisions require 5-, 9- and 17-tap Gaussian evidence')
    return sorted(simds)


def evidence(kind: str, backend: str, rows: list[dict]) -> dict:
    """Bind successful measurements to the loaded native build and its source tree."""
    simds = _validate_rows(kind, backend, rows)
    env = environment(backend, simds, _SOURCES)
    env['precisions'] = sorted(_VALID_PRECISIONS)
    return {'schema_version': 1, 'kind': kind, 'backend': backend, 'passed': True, 'environment': env, 'rows': rows}


def validate_evidence(receipt: dict, *, require_cuda: bool = False, check_fingerprint: bool = False) -> None:
    """Check portable row and build evidence; performance policy is replayed separately."""
    _successful(receipt, 'receipt')
    _require(type(receipt.get('schema_version')) is int and receipt['schema_version'] == 1,
             'Gaussian schema_version must be 1')
    _check_finite(receipt)
    backend = receipt.get('backend')
    _require(not require_cuda or backend == 'cuda', 'CUDA evidence required')
    simds = _validate_rows(receipt.get('kind'), backend, receipt.get('rows'))
    env = receipt.get('environment')
    validate_environment(env, backend, simds, _SOURCES, check_fingerprint=check_fingerprint)
    _require(env.get('precisions') == sorted(_VALID_PRECISIONS), 'invalid Gaussian precisions')
    if receipt['kind'] == 'gaussian_perf':
        host = receipt.get('hardware')
        _require(isinstance(host, dict) and all(host.get(k) == env[k] for k in ('os', 'arch', 'python')) and
                 host.get('openmp') is env['build']['openmp'], 'calibration host and execution environment differ')
        if backend == 'cuda':
            gpu = host.get('gpu')
            _require(isinstance(gpu, dict) and type(gpu.get('ordinal')) is int and gpu['ordinal'] == 0 and
                     gpu.get('name') == env['gpu_model'], 'calibration GPU and execution device differ')
