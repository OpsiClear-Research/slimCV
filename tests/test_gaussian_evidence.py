"""Offline receipt mutation controls; only the installed-build test needs SlimCV."""
import json

import pytest

from formal.gaussian_evidence import evidence, fast_error_bound
from tools import verify_release_receipts as receipts


def _numeric_fixture(backend='cpu'):
    # Schema specimens, not measurements. Keep the CPU and CUDA dispatch
    # fields mutually exclusive, including the host schedule for a device run.
    cuda = backend == 'cuda'
    sources = ['src/image_gaussian.hpp', 'src/pipeline_fast_gaussian.hpp']
    build = dict(compiler='fixture', config='fixture', flags='-O2', sources=sources,
                 source_sha256='a' * 64, cuda=cuda, openmp=False)
    env = dict(backend=backend, precisions=['fast', 'precise'], os='linux', arch='x86_64',
               python='3.13', slimcv='test', build=build, binary_sha256='b' * 64)
    if cuda:
        env['gpu_model'] = 'fixture device'
        sources.append('gpu/pipeline_cuda.hpp')
    else:
        env['simds'] = ['scalar']
    rows = []
    for radius in (2, 4, 8):
        for precision in ('precise', 'fast'):
            bound = fast_error_bound(radius, 1.) if precision == 'fast' else 0.
            schedule = (f'halo={radius} workers=1 simd={"none" if cuda else "scalar"} '
                        f'backend={backend} scratch_bytes=0 precision={precision}')
            row = dict(case=f'radius_{radius}', precision=precision, backend=backend, passed=True,
                       checks=['run', 'run_into'], bitwise=True, shape=[7, 11], dtype='float32',
                       sigma=radius / 4, truncate=4., radius=radius, mode='reflect',
                       max_abs_input=1., max_abs_error=bound / 2, error_bound=bound, explain=schedule)
            if cuda:
                row.update(resident=True, device=0)
                row['checks'].append('run_device')
            else:
                row['simd'] = 'scalar'
            rows.append(row)
    return dict(schema_version=1, kind='gaussian', passed=True, backend=backend, environment=env, rows=rows)


def test_offline_cli_does_not_count_cpu_as_cuda(tmp_path, capsys):
    path = tmp_path / 'receipt.json'
    argv = ['--gaussian-receipt', str(path)]
    assert receipts.main(argv) != 0
    path.write_text('{', encoding='utf-8')
    assert receipts.main(argv) != 0
    path.write_text(json.dumps(_numeric_fixture()), encoding='utf-8')
    assert receipts.main(argv) == 0
    assert receipts.main([*argv, '--require-cuda']) != 0
    assert 'CUDA evidence required' in capsys.readouterr().err
    with pytest.raises(SystemExit) as error:
        receipts.main(['--require-cuda'])
    assert error.value.code != 0


@pytest.mark.parametrize('rows', [None, {}, [], [None], [{'passed': True}]])
def test_empty_or_summary_only_rows_never_pass(rows):
    report = _numeric_fixture()
    report['rows'] = rows
    with pytest.raises(AssertionError):
        receipts.validate_gaussian_receipt(report)


@pytest.mark.parametrize('index,change', [
    (0, {'passed': 1}), (0, {'case': ' '}), (0, {'bitwise': False}), (0, {'checks': ['run']}),
    (0, {'precision': 'mixed'}), (0, {'precision': 'fast'}), (0, {'simd': 'none'}),
    (0, {'explain': 'simd=scalar backend=cpu'}), (0, {'device': 0}), (0, {'max_abs_error': 1e-30}),
    (0, {'error_bound': 1e-8}), (1, {'max_abs_error': True}), (1, {'max_abs_error': -1e-7}),
    (1, {'max_abs_error': 1.}), (1, {'max_abs_error': float('nan')}), (1, {'error_bound': float('inf')}),
    (1, {'error_bound': 1.}), (1, {'max_abs_input': 2.}), (1, {'max_abs_input': 10**400}),
    (1, {'radius': True}), (1, {'sigma': 4.}), (1, {'dtype': 'float64'}),
])
def test_numeric_claim_must_match_raw_rows(index, change):
    report = _numeric_fixture()
    report['rows'][index].update(change)
    with pytest.raises(AssertionError):
        receipts.validate_gaussian_receipt(report)


def test_false_precise_schedule_and_missing_tap_cannot_pass():
    report = _numeric_fixture()
    row = report['rows'][0]
    row['explain'] = row['explain'].replace('precision=precise', 'precision=fast')
    with pytest.raises(AssertionError, match='schedule'):
        receipts.validate_gaussian_receipt(report)
    report['rows'].pop(0)
    with pytest.raises(AssertionError, match='tap'):
        receipts.validate_gaussian_receipt(report)


@pytest.mark.parametrize('change', [
    {'backend': 'cpu'}, {'device': False}, {'device': None}, {'device': 1}, {'resident': False},
    {'fallback': True}, {'simd': 'scalar'}, {'checks': ['run', 'run_into']},
    {'explain': 'simd=scalar backend=cpu precision=precise'},
    {'explain': 'simd=none backend=cuda precision=precise cuda fallback'},
])
def test_cuda_requires_every_resident_execution_without_fallback(change):
    report = _numeric_fixture('cuda')
    receipts.validate_gaussian_receipt(report, require_cuda=True)
    report['rows'][0].update(change)
    with pytest.raises(AssertionError):
        receipts.validate_gaussian_receipt(report, require_cuda=True)


@pytest.mark.parametrize('key,value', [
    ('gpu_model', ''), ('gpu_model', 'unknown'), ('backend', 'cpu'), ('precisions', ['fast']),
    ('binary_sha256', 'z' * 64), ('build.compiler', ''), ('build.flags', []), ('build.flags', 'unknown'),
    ('build.config', None),
    ('build.source_sha256', 'a' * 63), ('build.sources', []), ('build.cuda', False), ('build.openmp', 1),
])
def test_incomplete_build_or_device_identity_is_rejected(key, value):
    report = _numeric_fixture('cuda')
    env = report['environment']
    if key.startswith('build.'):
        env = env['build']
    env[key.split('.')[-1]] = value
    with pytest.raises(AssertionError):
        receipts.validate_gaussian_receipt(report)


def test_timing_summary_cannot_replace_calibration_or_raw_samples():
    report = _numeric_fixture()
    report.update(kind='gaussian_perf', stability=dict(valid=True, warnings=[], calibration={}),
                  hardware=dict(arch='x86_64', os='linux', python='3.13', openmp=False), baseline={'mode': 'none'})
    for row in report['rows']:
        row.update(median_ns=10, peak_bytes=0, workers=1)
    with pytest.raises(AssertionError):
        receipts.validate_gaussian_receipt(report)


def test_installed_cpu_build_and_binary_are_bound_to_receipt():
    pytest.importorskip('slimcv')
    pytest.importorskip('scipy')
    from formal.verify_gaussian import verify

    report = evidence('gaussian', 'cpu', verify('cpu'))
    receipts.validate_gaussian_receipt(report, check_fingerprint=True)
    env = report['environment']
    assert 'gpu_model' not in env
    env['binary_sha256'] = '0' * 64
    with pytest.raises(AssertionError, match='fingerprint'):
        receipts.validate_gaussian_receipt(report, check_fingerprint=True)
