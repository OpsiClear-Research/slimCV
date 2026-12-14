"""Mutation controls for the offline performance checks, not hardware timings."""
import json
import math

import pytest

from formal import verify_gaussian_perf as perf


def _observations(backend='cpu'):
    protocol = perf._protocol(True)
    frame = math.prod(protocol['shape']) * 4
    n = protocol['repeat']
    controls = ['copy_1', 'add_1']
    host = dict(key='a' * 16, simd='avx2', node_sha256='a' * 64, openmp=True, disable_simd=None,
                affinity=[0, 1, 2, 3], arch='x86_64', os='linux', numpy='2', python='3.13')
    if backend == 'cuda':
        controls.extend(('roundtrip', 'resident_invert'))
        host.update(gpu={'ordinal': 0, 'name': 'test GPU', 'uuid': '12345678-1234-1234-1234-123456789abc'},
                    driver_api_version=12000)
    else:
        controls.extend(('copy_4', 'add_4'))
    calibration = {phase: {name: [1000] * protocol['control_samples'] for name in controls}
                   for phase in ('before', 'after')}
    rows = []
    for spec in perf._matrix(backend):
        exact = spec['precision'] == 'precise'
        single = spec['branch'] == 'gaussian'
        taps = spec['taps']
        time = 1000 if spec['workers'] == 1 else 400
        digest = perf._digest(f"{spec['precision']}-{taps}".encode())
        output = digest if single else perf._digest(f'branches-{digest}'.encode())
        row = dict(spec, passed=True, backend=backend, samples_ns=[time] * n, median_ns=time,
                   gaussian_sha256=digest, precise_sha256=perf._digest(f'precise-{taps}'.encode()),
                   reference_sha256=output, output_sha256=output, max_relative_error=0. if exact else 1e-7,
                   max_abs_error=0. if exact else 5e-8,
                   error_bound=0. if exact else perf.fast_error_bound(taps // 2, .875),
                   output_bytes=frame if single else 2 * frame,
                   pre_peak_bytes=64 << 20, post_peak_bytes=65 << 20, peak_bytes=1 << 20)
        if backend == 'cpu':
            schedule = (f"f32 480x672x1 direct halo={taps // 2} workers={spec['workers']} "
                        f"simd=avx2 backend=cpu scratch_bytes=128 precision={spec['precision']}")
            row.update(simd='avx2', scratch_bytes=128, explain=[schedule] * n)
        else:
            row.update(device=0, resident=True, plan_count=2 if spec['branch'] == 'independent' else 1,
                       device_output_bytes=row['output_bytes'],
                       upload_ns=[100] * n, execute_ns=[time] * n, download_ns=[200] * n,
                       host_samples_ns=[time + 300] * n)
        rows.append(row)
    return dict(schema_version=1, kind='gaussian_perf', backend=backend, passed=True, hardware=host,
                measured_utc='2026-01-01T00:00:00+00:00',
                input_sha256='f' * 64, max_abs_input=.875, protocol=protocol, rows=rows, baseline={'mode': 'none'},
                stability=dict(valid=True, warnings=[], calibration=calibration))


def _comparison(backend='cpu'):
    prior = _observations(backend)
    prior['baseline']['mode'] = 'freeze'
    prior['metrics'] = perf._assess(prior)
    prior['frozen_sha256'] = perf._frozen_digest(prior)
    current = _observations(backend)
    current['baseline'] = dict(mode='compare', reference=prior, frozen_sha256=prior['frozen_sha256'])
    current['metrics'] = perf._assess(current, prior)
    return current


def test_frozen_reference_requires_digest_and_complete_raw_evidence():
    report = _comparison()
    prior = report['baseline']['reference']
    prior['rows'][-1]['samples_ns'].pop()
    with pytest.raises(ValueError, match='SHA-256'):
        perf.validate_performance(report)
    # Recomputing the checksum must not bless missing samples or stale summaries.
    report['baseline']['frozen_sha256'] = prior['frozen_sha256'] = perf._frozen_digest(prior)
    with pytest.raises(ValueError, match='invalid timing samples'):
        perf.validate_performance(report)


@pytest.mark.parametrize('field,value', [('key', 'b' * 16), ('affinity', [0]), ('disable_simd', '1')])
def test_baseline_is_hardware_specific(field, value):
    report = _comparison()
    report['hardware'][field] = value
    with pytest.raises(ValueError, match='incompatible baseline hardware'):
        perf.validate_performance(report)


@pytest.mark.parametrize('before,after', [
    ([1000] * 7, [1500] * 7),  # closing drift
    ([1500] * 7, [1500] * 7),  # stable here, incomparable to baseline
    ([500, 500, 1000, 1000, 1000, 2000, 2000], [1000] * 7),  # unchanged median
])
def test_unstable_controls_block_timing_comparisons(before, after):
    report = _comparison()
    controls = report['stability']['calibration']
    controls['before']['copy_4'], controls['after']['copy_4'] = before, after
    report['rows'][0].update(median_ns=2000, samples_ns=[2000] * 7)
    with pytest.raises(ValueError, match='unstable calibration'):
        perf.validate_performance(report)


@pytest.mark.parametrize('field', [
    'control_precondition_ns', 'copy_float32_words', 'add_passes',
    'cuda_roundtrips_per_sample', 'cuda_inverts_per_sample',
])
def test_changed_batch_work_or_preconditioning_is_not_comparable(field):
    report = _comparison('cuda')
    report['protocol'][field] //= 2
    with pytest.raises(ValueError, match='incompatible Gaussian protocol'):
        perf.validate_performance(report)


def test_parallel_control_includes_late_worker_without_double_counting_overlap():
    first = [(100, 180), (510, 570)]
    second = [(115, 225), (500, 530)]
    assert perf._elapsed(first, second) == [125, 70]


@pytest.mark.parametrize('backend,control', [
    ('cpu', 'copy_4'), ('cpu', 'add_4'), ('cuda', 'copy_1'), ('cuda', 'add_1'),
    ('cuda', 'roundtrip'), ('cuda', 'resident_invert'),
])
def test_missing_backend_control_fails_even_with_valid_summary(backend, control):
    report = _observations(backend)
    del report['stability']['calibration']['before'][control]
    with pytest.raises(ValueError, match='incomplete calibration'):
        perf._assess(report)


def test_a_noisy_frozen_tail_cannot_raise_the_regression_threshold():
    report = _comparison()
    prior = report['baseline']['reference']
    prior['rows'][0]['samples_ns'][-2:] = [5000, 5000]
    report['baseline']['frozen_sha256'] = prior['frozen_sha256'] = perf._frozen_digest(prior)
    with pytest.raises(ValueError, match='unstable timing spread'):
        perf.validate_performance(report)


def test_drift_without_baseline_and_missing_controls_never_pass():
    report = _observations()
    closing = report['stability']['calibration']['after']
    closing['add_1'] = [2000] * 7
    with pytest.raises(ValueError, match='unstable calibration'):
        perf._assess(report)
    del closing['add_1']
    with pytest.raises(ValueError, match='incomplete calibration'):
        perf._assess(report)


def test_sustained_cap_four_loss_is_not_hidden_by_single_worker_or_other_cases():
    report = _comparison()
    row = report['rows'][1]
    row['samples_ns'][-1] = 10000
    perf.validate_performance(report)  # one outlier leaves the median and quartile intact
    assert report['metrics'][f"{row['case']}_scaling_efficiency"] == 0.625
    row.update(samples_ns=[600] * 7, median_ns=600)
    with pytest.raises(ValueError, match='cap4 samples_ns: sustained timing regression'):
        perf.validate_performance(report)


def test_scaling_regression_can_be_material_even_if_each_cap_is_within_budget():
    report = _comparison()
    report['rows'][0].update(samples_ns=[900] * 7, median_ns=900)
    report['rows'][1].update(samples_ns=[475] * 7, median_ns=475)
    with pytest.raises(ValueError, match='scaling regression'):
        perf.validate_performance(report)


@pytest.mark.parametrize('field,value,reason', [
    ('workers', True, 'wrong case'), ('median_ns', 100, 'median'),
    ('samples_ns', [1000] * 6 + [False], 'timing samples'),
    ('max_relative_error', float('nan'), 'numerical'), ('output_sha256', 'b' * 64, 'reference'),
    ('peak_bytes', 0, 'peak RSS'), ('simd', 'scalar', 'SIMD'), ('explain', [], 'schedules'),
])
def test_summary_cannot_mask_invalid_observations(field, value, reason):
    report = _comparison()
    report['rows'][0][field] = value
    with pytest.raises(ValueError, match=reason):
        perf.validate_performance(report)


def test_fast_error_limit_is_derived_from_the_input_not_the_row():
    report = _observations()
    row = next(r for r in report['rows'] if r['precision'] == 'fast')
    row['max_abs_error'] = row['error_bound'] * 2
    row['error_bound'] = row['max_abs_error']
    with pytest.raises(ValueError, match='numerical regression'):
        perf._assess(report)


def test_peak_growth_and_full_frame_intermediate_have_independent_budgets():
    report = _observations()
    row = report['rows'][0]
    row['peak_bytes'] = row['output_bytes'] + perf._RSS_ALLOWANCE + 1
    row['post_peak_bytes'] = row['pre_peak_bytes'] + row['peak_bytes']
    with pytest.raises(ValueError, match='peak RSS'):
        perf._assess(report)
    row['post_peak_bytes'], row['peak_bytes'] = row['pre_peak_bytes'], 0
    row['scratch_bytes'] = row['output_bytes']
    row['explain'][0] = row['explain'][0].replace('scratch_bytes=128', f"scratch_bytes={row['output_bytes']}")
    with pytest.raises(ValueError, match='full-frame intermediate'):
        perf._assess(report)


def test_missing_variant_and_out_of_cap_schedule_cannot_pass():
    report = _observations()
    row = report['rows'][0]
    row['explain'][1] = row['explain'][1].replace('workers=1', 'workers=2')
    with pytest.raises(ValueError, match='worker cap'):
        perf._assess(report)
    report['rows'].pop(0)
    with pytest.raises(ValueError, match='wrong case'):
        perf._assess(report)


def test_cuda_upload_regression_is_visible_even_if_compute_and_total_medians_look_good():
    report = _comparison('cuda')
    row = report['rows'][1]
    row.update(upload_ns=[180] * 7, host_samples_ns=[1380] * 7)
    with pytest.raises(ValueError, match='shared upload_ns: sustained timing regression'):
        perf.validate_performance(report)


@pytest.mark.parametrize('field,value,reason', [
    ('backend', 'cpu', 'backend'), ('resident', False, 'device'), ('device', False, 'device'),
    ('plan_count', 1, 'branch'), ('host_samples_ns', [1] * 7, 'transfer'),
])
def test_cuda_independent_plan_provenance_and_transfer_accounting(field, value, reason):
    report = _comparison('cuda')
    report['rows'][2][field] = value
    with pytest.raises(ValueError, match=reason):
        perf.validate_performance(report)


def test_refused_freeze_preserves_baseline_and_invalidates_stale_receipt(tmp_path, capsys):
    baseline, receipt = tmp_path / 'host.json', tmp_path / 'receipt.json'
    baseline.write_text('original', encoding='utf-8')
    receipt.write_text('{"passed":true}', encoding='utf-8')
    assert perf.main(['--freeze-baseline', str(baseline), '--receipt', str(receipt)]) != 0
    summary = json.loads(capsys.readouterr().out)
    failed = json.loads(receipt.read_text(encoding='utf-8'))
    assert summary['passed'] is failed['passed'] is False
    assert summary['metrics'] == failed['metrics'] == {'completed_case_count': 0, 'calibration_warning_count': 0}
    assert summary['failures'] == failed['failures']
    assert 'baseline already exists' in summary['failures'][0]
    assert baseline.read_text(encoding='utf-8') == 'original'


def test_invalid_cli_reports_a_native_failure_not_a_missing_metrics_error(capsys):
    assert perf.main(['--backend', 'auto']) != 0
    result = json.loads(capsys.readouterr().out)
    assert result['passed'] is False and result['metrics']['completed_case_count'] == 0
    assert 'invalid choice' in result['failures'][0]


def test_receipt_alias_cannot_clobber_baseline(tmp_path):
    path = tmp_path / 'frozen.json'
    path.write_text('original', encoding='utf-8')
    assert perf.main(['--baseline', str(path), '--receipt', str(path)]) != 0
    assert path.read_text(encoding='utf-8') == 'original'
