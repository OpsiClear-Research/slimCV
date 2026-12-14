"""Build and check Gaussian receipts without probing CUDA for CPU verification."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import platform
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
_VALID_PRECISIONS = ('precise', 'fast')
_VALID_SIMD = ('scalar', 'avx2', 'avx512', 'neon')
_SCHEDULE = re.compile(r'\bsimd=(\S+)\s+backend=(\S+)')
_PRECISION = re.compile(r'\bprecision=(\S+)')
_SHA256 = re.compile(r'[0-9a-f]{64}')


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _nonnegative(row, key):
    value = row.get(key)
    # Reject booleans and oversized JSON integers without converting them to double.
    _require(type(value) in (int, float) and 0 <= value <= sys.float_info.max,
             f'{key} must be finite and nonnegative')
    return value


def _check_finite(value):
    if isinstance(value, dict):
        for item in value.values():
            _check_finite(item)
    elif isinstance(value, list):
        for item in value:
            _check_finite(item)
    elif type(value) is float and not math.isfinite(value):
        raise ValueError('nonfinite Gaussian evidence')


def fast_error_bound(radius: int, max_abs_input: float) -> float:
    """Absolute error budget for two normalized, nonexpansive float32 passes."""
    if radius == 0:
        return 0.0
    # Per summand: rounded weight, product, pair, r accumulations, and
    # one allowance for double kernel/reference rounding in each pass.
    nu = 2 * (radius + 4) * 2.0**-24
    # Each pass also has 4r+1 operations with up to half a subnormal ULP.
    return (nu * max_abs_input + (4 * radius + 1) * 2.0**-149) / (1 - nu)


def _successful(record, label):
    _require(isinstance(record, dict) and record.get('passed') is True and
             record.get('fallback', False) is False and not record.get('fallbacks') and
             not record.get('failures') and not record.get('errors') and not record.get('skipped') and
             record.get('status', 'passed') == 'passed', f'{label}: failed, skipped or fallback execution')


def _numeric_row(row, label):
    precision, backend = row['precision'], row['backend']
    report = row.get('explain')
    # The plan header's simd= describes host capabilities. Only the executed
    # schedule pairs simd= with backend=; CUDA host runs report simd=none.
    _require(_text(report) and 'fallback' not in report.lower() and 'awaiting input' not in report and
             report.count('backend=') == 1 and _SCHEDULE.findall(report) == [(row.get('simd', 'none'), backend)] and
             set(_PRECISION.findall(report)) == {precision}, f'{label}: execution contradicts schedule')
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
        _require(row.get('backend') == backend, f'{label}: backend mismatch')
        if backend == 'cpu':
            _require(row.get('simd') in _VALID_SIMD and 'device' not in row and not row.get('resident'),
                     f'{label}: invalid CPU SIMD evidence')
            simds.add(row['simd'])
        else:
            # DeviceImage is bound to the first visible driver ordinal. It
            # cannot run on the host; availability alone is not evidence.
            _require('simd' not in row and row.get('resident') is True and type(row.get('device')) is int
                     and row['device'] == 0, f'{label}: expected resident CUDA device 0')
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


def _loaded_binary_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _source_sha256(sources):
    # This list comes from the installed extension, never from a receipt.
    digest = hashlib.sha256()
    for name in sources:
        data = (ROOT / name).read_bytes().replace(b'\r\n', b'\n')
        digest.update(f'{name}:{hashlib.sha256(data).hexdigest()}\n'.encode())
    return digest.hexdigest()


def _native_build(core):
    if not hasattr(core, '_gaussian_build_info'):
        raise ValueError('rebuild SlimCV to expose native Gaussian build provenance')
    build = core._gaussian_build_info()
    build['sources'] = build['sources'].split(';')
    _require(build['source_sha256'] == _source_sha256(build['sources']),
             'installed Gaussian sources differ from this checkout; rebuild SlimCV')
    return build


def _validate_environment(env, backend, simds):
    _require(isinstance(env, dict) and env.get('backend') == backend and
             env.get('precisions') == sorted(_VALID_PRECISIONS) and
             all(_text(env.get(k)) for k in ('os', 'arch', 'slimcv', 'python')), 'invalid execution environment')
    build = env.get('build')
    _require(isinstance(build, dict) and all(_text(build.get(k)) for k in ('compiler', 'config', 'flags')) and
             build['flags'].lstrip().startswith(('-', '/')) and
             type(build.get('cuda')) is bool and type(build.get('openmp')) is bool,
             'missing compiler flags or build metadata')
    sources = build.get('sources')
    _require(isinstance(sources, list) and all(_text(name) for name in sources) and
             'src/image_gaussian.hpp' in sources and 'src/pipeline_fast_gaussian.hpp' in sources and
             ('gpu/pipeline_cuda.hpp' in sources) == build['cuda'], 'missing Gaussian source inventory')
    for digest in (build.get('source_sha256'), env.get('binary_sha256')):
        _require(isinstance(digest, str) and _SHA256.fullmatch(digest), 'invalid SHA-256 digest')
    if backend == 'cpu':
        _require(env.get('simds') == simds and 'gpu_model' not in env, 'CPU SIMD summary mismatch')
    else:
        model = env.get('gpu_model')
        _require(build['cuda'] and 'simds' not in env and _text(model) and
                 model.strip().lower() not in ('none', 'unknown', 'n/a', 'cuda', 'cpu', 'fallback'),
                 'missing CUDA build or GPU model')


def evidence(kind: str, backend: str, rows: list[dict]) -> dict:
    """Bind successful measurements to the loaded native build and its source tree."""
    simds = _validate_rows(kind, backend, rows)
    import slimcv as cv

    core = cv._core
    env = {'backend': backend, 'precisions': sorted(_VALID_PRECISIONS), 'os': sys.platform,
           'arch': platform.machine(), 'python': platform.python_version(), 'slimcv': cv.__version__,
           'build': _native_build(core), 'binary_sha256': _loaded_binary_sha256(core.__file__)}
    if backend == 'cpu':
        env['simds'] = simds
    else:
        env['gpu_model'] = core._gaussian_gpu_name()
    _validate_environment(env, backend, simds)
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
    _validate_environment(env, backend, simds)
    if receipt['kind'] == 'gaussian_perf':
        host = receipt.get('hardware')
        _require(isinstance(host, dict) and all(host.get(k) == env[k] for k in ('os', 'arch', 'python')) and
                 host.get('openmp') is env['build']['openmp'], 'calibration host and execution environment differ')
        if backend == 'cuda':
            gpu = host.get('gpu')
            _require(isinstance(gpu, dict) and type(gpu.get('ordinal')) is int and gpu['ordinal'] == 0 and
                     gpu.get('name') == env['gpu_model'], 'calibration GPU and execution device differ')
    if check_fingerprint:
        try:
            from slimcv import _core
        except ImportError as exc:
            raise ValueError('checking the fingerprint requires an installed SlimCV extension') from exc
        _require(env['build'] == _native_build(_core) and env['binary_sha256'] == _loaded_binary_sha256(_core.__file__),
                 'installed Gaussian build or binary fingerprint mismatch')
