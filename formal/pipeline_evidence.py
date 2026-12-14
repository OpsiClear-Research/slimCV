"""Portable dispatch and native build evidence for installed pipeline checks."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import platform
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
_VALID_SIMD = ('scalar', 'avx2', 'avx512', 'neon')
_SCHEDULE = re.compile(r'\bsimd=(\S+)\s+backend=(\S+)')
_SHA256 = re.compile(r'[0-9a-f]{64}')


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _check_finite(value):
    if isinstance(value, dict):
        for item in value.values():
            _check_finite(item)
    elif isinstance(value, list):
        for item in value:
            _check_finite(item)
    elif type(value) is float and not math.isfinite(value):
        raise ValueError('nonfinite pipeline evidence')


def _successful(record, label):
    _require(isinstance(record, dict) and record.get('passed') is True and
             record.get('fallback', False) is False and not record.get('fallbacks') and
             not record.get('failures') and not record.get('errors') and not record.get('skipped') and
             record.get('status', 'passed') == 'passed', f'{label}: failed, skipped or fallback execution')


def validate_dispatch(row, backend, label, simds):
    _require(row.get('backend') == backend, f'{label}: backend mismatch')
    if backend == 'cpu':
        _require(row.get('simd') in _VALID_SIMD and 'device' not in row and not row.get('resident'),
                 f'{label}: invalid CPU SIMD evidence')
        simds.add(row['simd'])
    else:
        # The explicit DeviceImage API cannot run on the host. Availability
        # alone, or the SIMD capabilities in a plan header, are not evidence.
        _require('simd' not in row and row.get('resident') is True and type(row.get('device')) is int
                 and row['device'] == 0, f'{label}: expected resident CUDA device 0')


def valid_schedule(report, row):
    return (_text(report) and 'fallback' not in report.lower() and 'awaiting input' not in report and
            report.count('backend=') == 1 and _SCHEDULE.findall(report) == [(row.get('simd', 'none'), row['backend'])])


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
    # The generated Gaussian manifest includes all pipeline translation units
    # and headers, plus the NVRTC source when CUDA is enabled.
    if not hasattr(core, '_gaussian_build_info'):
        raise ValueError('rebuild SlimCV to expose native pipeline build provenance')
    build = core._gaussian_build_info()
    build['sources'] = build['sources'].split(';')
    _require(build['source_sha256'] == _source_sha256(build['sources']),
             'installed pipeline sources differ from this checkout; rebuild SlimCV')
    return build


def validate_environment(env, backend, simds, required_sources, *, check_fingerprint=False):
    _require(isinstance(env, dict) and env.get('backend') == backend and
             all(_text(env.get(k)) for k in ('os', 'arch', 'slimcv', 'python')), 'invalid execution environment')
    build = env.get('build')
    _require(isinstance(build, dict) and all(_text(build.get(k)) for k in ('compiler', 'config', 'flags')) and
             build['flags'].lstrip().startswith(('-', '/')) and
             type(build.get('cuda')) is bool and type(build.get('openmp')) is bool,
             'missing compiler flags or build metadata')
    sources = build.get('sources')
    _require(isinstance(sources, list) and all(_text(name) for name in sources) and
             all(name in sources for name in required_sources) and
             ('gpu/pipeline_cuda.hpp' in sources) == build['cuda'], 'missing pipeline source inventory')
    for digest in (build.get('source_sha256'), env.get('binary_sha256')):
        _require(isinstance(digest, str) and _SHA256.fullmatch(digest), 'invalid SHA-256 digest')
    if backend == 'cpu':
        _require(env.get('simds') == simds and 'gpu_model' not in env, 'CPU SIMD summary mismatch')
    else:
        model = env.get('gpu_model')
        _require(build['cuda'] and 'simds' not in env and _text(model) and
                 model.strip().lower() not in ('none', 'unknown', 'n/a', 'cuda', 'cpu', 'fallback'),
                 'missing CUDA build or GPU model')
    if check_fingerprint:
        try:
            from slimcv import _core
        except ImportError as exc:
            raise ValueError('checking the fingerprint requires an installed SlimCV extension') from exc
        _require(build == _native_build(_core) and env['binary_sha256'] == _loaded_binary_sha256(_core.__file__),
                 'installed pipeline build or binary fingerprint mismatch')


def environment(backend, simds, required_sources):
    import slimcv as cv

    core = cv._core
    env = {'backend': backend, 'os': sys.platform, 'arch': platform.machine(),
           'python': platform.python_version(), 'slimcv': cv.__version__,
           'build': _native_build(core), 'binary_sha256': _loaded_binary_sha256(core.__file__)}
    if backend == 'cpu':
        env['simds'] = simds
    else:
        env['gpu_model'] = core._gaussian_gpu_name()
    validate_environment(env, backend, simds, required_sources)
    return env
