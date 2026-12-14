"""Deterministic negative controls for the performance gate, not timing tests."""
from dataclasses import replace
import json

import numpy as np
import pytest

import slimcv as cv
from benchmarks import pipeline
from formal.verify_pipeline_perf import (
    POLICY, SCHEMA_VERSION, _admit_workloads, _baseline, _cold_pair, _cpu_protocol, _finish_stability,
    _frozen_digest, assess, main,
)


def _receipt(samples, reference=None, *, workers=1, single=False):
    report = (f'pipeline inputs=1 workers={workers} simd=scalar\n'
              '#1 f32 40x50x1 direct workers=1 simd=scalar backend=cpu')
    row = {'workers': workers, 'compile_ns': 25_000, 'cold_ns': 100_000, 'reference_first_ns': 95_000,
           'output_bytes': 8000, 'cold_explain': report,
           'pre_plan_peak_rss_bytes': 80 << 20, 'first_run_peak_rss_bytes': 81 << 20,
           'pre_reference_peak_rss_bytes': 76 << 20, 'reference_first_run_peak_rss_bytes': 78 << 20}
    if not single:
        row.update(warm_samples_ns=samples, reference_samples_ns=reference or samples, warm_explain=report)
    case = {'correct': True, 'single_shot': single, 'name': 'edges', 'family': 'stencil',
            'shape': [40, 50], 'dtype': 'float32', 'strides': [200, 4], 'sites': 2000,
            'input_bytes': 8000, 'input_sha256': 'same', 'useful_ops': 42_000, 'runs': [row]}
    return case


def _large_shot(cold_ns, eager_ns):
    case = _receipt([], workers=4, single=True)
    sites = 2048 * 4096
    case.update(shape=[2048, 4096], strides=[4096 * 4, 4], sites=sites,
                input_bytes=sites * 4, useful_ops=sites * 21)
    case['runs'][0].update(cold_ns=cold_ns, reference_first_ns=eager_ns,
                           output_bytes=sites * 4, first_run_peak_rss_bytes=115 << 20)
    return case


def _host(*caps):
    return {'worker_caps': list(caps), 'ceilings': {
        str(n): {'copy_gbps': 8 * n, 'fp32_add_gops': 7 * n} for n in caps}}


def _saved_baseline(tmp_path, prior_host):
    metadata = dict(schema_version=SCHEMA_VERSION, mode='smoke', repeat=5, backend='cpu', workload_sha256='same')
    machine = dict(cases=['edges'], arch='x64', os='win32', numpy='2', python='3.12', hardware={'key': 'host'})
    case = _receipt([8000] * 5, workers=4)
    case['runs'].extend(_receipt([8000] * 5)['runs'])
    path = tmp_path / 'baseline.json'
    path.write_text(json.dumps(dict(metadata, host=dict(machine, **prior_host), workloads=[case], passed=True)),
                    encoding='utf-8')
    return path, dict(metadata, host=dict(machine, **_host(1, 4)))


def test_shared_process_baselines_are_incompatible_even_on_the_same_host(tmp_path):
    path, receipt = _saved_baseline(tmp_path, _host(1, 4))
    prior = json.loads(path.read_text(encoding='utf-8'))
    prior['schema_version'] = 2
    path.write_text(json.dumps(prior), encoding='utf-8')
    with pytest.raises(ValueError, match='incompatible baseline: schema_version'):
        _baseline(path, receipt)


def test_baseline_preflight_compares_each_cap_before_workloads(tmp_path, capsys):
    path, receipt = _saved_baseline(tmp_path, _host(1, 4))
    receipt['host']['ceilings']['1']['fp32_add_gops'] = 8.75
    receipt['host']['ceilings']['4']['copy_gbps'] = 25.6
    _baseline(path, receipt)
    report = receipt['baseline_preflight']
    assert report['current_over_baseline'] == {
        '1': {'copy_gbps': 1, 'fp32_add_gops': 1.25},
        '4': {'copy_gbps': 0.8, 'fp32_add_gops': 1}}
    assert not report['warnings']
    output = capsys.readouterr()
    assert not output.out and 'copy_gbps=0.8x' in output.err and 'fp32_add_gops=1.25x' in output.err


def test_contended_controls_warn_without_excusing_or_failing_workloads(tmp_path, capsys):
    path, receipt = _saved_baseline(tmp_path, _host(1, 4))
    host = receipt['host']
    host['ceilings']['4']['copy_gbps'] = 4
    host['ceilings']['1']['fp32_add_gops'] = 1.75
    prior, = _baseline(path, receipt)
    report = receipt['baseline_preflight']
    assert report['current_over_baseline']['4']['copy_gbps'] == 0.125
    assert report['current_over_baseline']['1']['fp32_add_gops'] == 0.25
    assert len(report['warnings']) == 2
    stderr = capsys.readouterr().err
    assert all(f'WARNING: {warning}' in stderr for warning in report['warnings'])
    for elapsed in (8000, 16_000):
        case = _receipt([elapsed] * 5, workers=4)
        case['runs'].extend(_receipt([8000] * 5)['runs'])
        failures = assess(case, host, 5, prior)
        if elapsed == 8000:
            assert not failures
        else:
            assert failures == ['edges (cap 4): warm regression vs baseline']


def test_baseline_without_control_still_compares_timings_but_rejects_other_hardware(tmp_path, capsys):
    host = _host(1, 4)
    del host['ceilings']['4']['copy_gbps']
    path, receipt = _saved_baseline(tmp_path, host)
    prior, = _baseline(path, receipt)
    report = receipt['baseline_preflight']
    assert report['current_over_baseline']['4'] == {'copy_gbps': None, 'fp32_add_gops': 1}
    assert 'copy_gbps comparison unavailable' in capsys.readouterr().err
    # Exceed the historical time budget without also hitting the host floor.
    case = _receipt([12_000] * 5, workers=4)
    case['runs'].extend(_receipt([8000] * 5)['runs'])
    assert assess(case, receipt['host'], 5, prior) == ['edges (cap 4): warm regression vs baseline']
    receipt['host']['hardware']['key'] = 'other'
    with pytest.raises(ValueError, match='incompatible baseline hardware'):
        _baseline(path, receipt)
    assert not capsys.readouterr().err


def test_memory_and_compute_regressions_fail_even_if_eager_also_regressed():
    host = _host(1)
    compute = _receipt([100_000] * 5)
    assert assess(compute, host, 5)
    assert compute['runs'][0]['roof_ns'] == 6000

    memory = _receipt([100_000] * 5)
    memory['useful_ops'] = memory['sites']
    assert assess(memory, host, 5)
    assert memory['runs'][0]['roof_ns'] == 2000


def test_matched_eager_regression_requires_persistent_paired_slowdown():
    host = _host(1)
    spike = _receipt([6000, 6000, 900_000, 6000, 6000], [6000] * 5)
    assert not assess(spike, host, 5)
    row = spike['runs'][0]
    assert row['warm_ns'] == 6000 and row['paired_plan_over_eager'] == 1
    slow = _receipt([24_000] * 5, [6000] * 5)
    assert any('eager' in reason for reason in assess(slow, host, 5))


def test_cpu_chain_regression_uses_matched_pairs_even_when_plan_median_is_faster():
    # Four paired losses of 20%; one unusually fast call hides them if
    # the plan and eager samples are sorted independently.
    case = _receipt([8400, 10_800, 13_200, 15_600, 7000], [7000, 9000, 11_000, 13_000, 15_000])
    case['family'] = 'multi_op'
    failures = assess(case, _host(1), 5)
    assert len(failures) == 1 and 'chain' in failures[0] and 'eager' in failures[0]
    assert case['runs'][0]['reference_over_plan'] > 1


def test_cpu_chain_gate_tolerates_intermittent_slowdowns():
    case = _receipt([8400, 8700, 9600, 10_400, 200_000], [8000] * 5)
    case['family'] = 'multi_op'
    assert not assess(case, _host(1), 5)


def test_cuda_chain_is_not_gated_against_cpu_eager_overhead():
    case = _receipt([12_000] * 5, [8000] * 5)
    case['family'] = 'multi_op'
    case['runs'][0]['warm_explain'] = 'workers=1 simd=scalar backend=cuda'
    assert not assess(case, _host(1), 5)


def test_warm_baseline_detects_shared_regressions_but_not_outliers():
    prior = _receipt([8000, 8200, 7900, 8000, 200_000])
    host = _host(1)
    assert not assess(_receipt([8400, 8100, 1_000_000, 8300, 7900]), host, 5, prior)
    regress = _receipt([8000, 16_000, 16_100, 15_900, 16_200])
    assert any('baseline' in reason for reason in assess(regress, host, 5, prior))
    prior['strides'][0] *= -1
    with pytest.raises(ValueError, match='mismatch'):
        assess(regress, host, 5, prior)


@pytest.mark.parametrize('samples', [[0] * 5, [-1] * 5, [float('nan')] * 5, [float('inf')] * 5, [1]])
def test_invalid_samples_cannot_pass(samples):
    with pytest.raises(ValueError, match='timing'):
        assess(_receipt(samples), _host(1), 5)


@pytest.mark.parametrize('field', ['compile_ns', 'cold_ns', 'reference_first_ns'])
def test_each_cold_measurement_requires_a_positive_duration(field):
    case = _receipt([8000] * 5)
    case['runs'][0][field] = 0
    with pytest.raises(ValueError, match='timing'):
        assess(case, _host(1), 5)


def test_isolated_cold_cost_uses_paired_savings_and_counts_the_first_call():
    # Difference of warm medians is 2,000 ns, but the typical pair saves 1,000.
    case = _receipt([8000, 9000, 10_000, 18_000, 19_000], [9000, 10_000, 12_000, 19_000, 22_000])
    prior = _receipt([8000] * 5)
    prior['runs'][0].update(compile_ns=50_000, cold_ns=200_000)
    assert not assess(case, _host(1), 5, prior)
    cost = case['runs'][0]['isolated_cost']
    assert cost['extra_ns'] == 30_000 and cost['paired_warm_savings_ns'] == 1000
    assert cost['estimated_break_even_calls'] == 31
    assert cost['over_baseline'] == {'compile_ns': 0.5, 'first_run_ns': 0.5,
                                     'compile_and_run_ns': 0.5, 'eager_first_ns': 1}
    prior['runs'][0]['compile_ns'] = 0
    with pytest.raises(ValueError, match='timing'):
        assess(case, _host(1), 5, prior)


def test_first_call_and_compilation_are_not_sustained_warm_regressions():
    case = _receipt([8000] * 5)
    row = case['runs'][0]
    row.update(compile_ns=2_000_000, cold_ns=8_000_000, reference_first_ns=200_000)
    assert not assess(case, _host(1), 5)
    assert row['cold_plan_over_eager'] == 40 and row['cold_deficit_ns'] == 7_800_000
    assert row['cold_total_ns'] == 10_000_000 and row['cold_total_over_eager'] == 50
    assert row['isolated_cost']['estimated_break_even_calls'] is None
    assert row['paired_plan_over_eager'] == 1


def test_scaling_uses_warm_serial_control_and_each_caps_own_ceiling():
    case = _receipt([6000] * 5, workers=4)
    case['runs'].extend(_receipt([12_000] * 5)['runs'])
    assert not assess(case, _host(1, 4), 5)
    parallel, serial = case['runs']
    assert parallel['roof_ns'] * 4 == serial['roof_ns']
    assert case['scaling'] == {'speedup': 2, 'efficiency': 0.5}
    assert parallel['workers'] == 4 and parallel['cold_selected_workers'] == [1]
    assert serial['first_run_peak_growth_bytes'] == 1 << 20
    assert serial['reference_first_run_peak_growth_bytes'] == 2 << 20
    assert serial['cold_deficit_ns'] == 5000 and serial['reference_over_plan'] == 1
    del serial['pre_reference_peak_rss_bytes']
    assert any('cap 1' in reason and 'peak RSS' in reason for reason in assess(case, _host(1, 4), 5))


def test_schedule_uses_selected_catalog_budget_not_the_cap_or_prediction():
    case = _receipt([6000] * 5, workers=4)
    case['runs'].extend(_receipt([8000] * 5)['runs'])
    row = case['runs'][0]
    row['cold_explain'] = ('pipeline inputs=1 workers=4 simd=scalar\n'
                           'signature="f32" workers=4 simd=scalar worker_budget selected=2 next=4 learned_workers=1')
    row['warm_explain'] = 'pipeline inputs=1 workers=4 simd=scalar\n#1 catalog "filters.gaussian" profiles=0'
    assert not assess(case, _host(1, 4), 5)
    assert row['cold_selected_workers'] == [2] and row['cold_backend'] == 'catalog'
    assert row['warm_selected_workers'] == []
    row['warm_explain'] = 'signature="f32" workers=4 simd=scalar worker_budget selected=8 next=1'
    with pytest.raises(ValueError, match='worker cap'):
        assess(case, _host(1, 4), 5)


def test_single_shot_has_no_invented_warm_timing_but_still_has_a_gate():
    case = _receipt([], single=True)
    row = case['runs'][0]
    row['cold_ns'] = 5_000_000
    assert any('host proxy' in reason for reason in assess(case, _host(1), 5))
    assert 'warm_ns' not in row and row['frames_per_s'] == 200
    assert 'estimated_break_even_calls' not in row['isolated_cost']


@pytest.mark.parametrize(('cold', 'eager'), [(24_900_000, 20_670_000), (20_010_000, 20_000_000),
                                             (20_000_000, 20_010_000), (1_900_000, 800_000)])
def test_cold_deficit_is_visible_even_when_not_material(cold, eager):
    case = _large_shot(cold, eager)
    row = case['runs'][0]
    row['compile_ns'] = 100_000_000
    assert not assess(case, _host(1, 4), 5)
    assert row['cold_total_ns'] == cold + row['compile_ns']
    assert row['cold_deficit_ns'] == max(0, cold - eager)
    assert row['reference_over_plan'] == eager / cold
    assert 'warm_ns' not in row and 'paired_plan_over_eager' not in row


def test_material_single_shot_overhead_fails_despite_adequate_host_efficiency():
    case = _large_shot(50_000_000, 20_000_000)
    failures = assess(case, _host(1, 4), 5)
    assert len(failures) == 1 and 'single-shot' in failures[0] and 'eager' in failures[0]
    assert not case['passed']


def test_single_shot_baseline_catches_shared_loss_but_tolerates_noise():
    host = _host(1, 4)
    prior = _large_shot(20_000_000, 21_000_000)
    assert not assess(_large_shot(22_000_000, 21_000_000), host, 5, prior)
    slower = _large_shot(40_000_000, 41_000_000)
    failures = assess(slower, host, 5, prior)
    assert len(failures) == 1 and 'single-shot' in failures[0] and 'baseline' in failures[0]
    assert slower['runs'][0]['plan_over_baseline'] == 2
    del prior['runs'][0]['cold_ns']
    with pytest.raises(ValueError, match='timing'):
        assess(_large_shot(20_000_000, 20_000_000), host, 5, prior)


def _repeated_8k(times):
    case = _large_shot(4_000_000, 10_000_000)
    sites = 4320 * 7680
    case.update(name='invert_mask_8k', family='pointwise', dtype='uint8', shape=[4320, 7680],
                strides=[7680, 1], sites=sites, useful_ops=2 * sites, input_bytes=sites, input_sha256='a' * 64)
    row, = case['runs']
    row.update(output_bytes=sites, output_sha256='b' * 64)
    eager = [12, 8, 10, 9, 11]
    trials = [dict(row, cold_ns=ns, compile_ns=25_000 + i, reference_first_ns=eager[i] * 1_000_000,
                   reference_first_run_peak_rss_bytes=(78 + i) << 20) for i, ns in enumerate(times)]
    case['runs'] = [{'workers': 4, 'cold_trials': trials}]
    return case


def test_fresh_8k_medians_ignore_spikes_but_gate_sustained_sub_two_ms_loss():
    host = _host(1, 4)
    prior = _repeated_8k([4_100_000, 3_900_000, 13_900_000, 3_800_000, 4_000_000])
    assert not assess(prior, host, 7, repeated=True)
    row, = prior['runs']
    assert (row['cold_ns'], row['compile_ns']) == (4_000_000, 25_004)
    assert (row['reference_first_ns'], row['reference_first_run_peak_rss_bytes']) == (10_000_000, 80 << 20)
    assert 'warm_ns' not in row

    spike = _repeated_8k([90_000_000, 4_800_000, 4_700_000, 4_800_000, 4_500_000])
    assert not assess(spike, host, 7, prior, repeated=True)
    # Three losses out of five; the one-observation jitter allowance would miss this regression.
    slower = _repeated_8k([4_000_000, 5_400_000, 5_300_000, 5_200_000, 4_100_000])
    failure, = assess(slower, host, 7, prior, repeated=True)
    assert 'invert_mask_8k (cap 4)' in failure and 'baseline' in failure and '1.30x' in failure
    assert slower['runs'][0]['plan_over_baseline'] == 1.3


@pytest.mark.parametrize(('field', 'value', 'reason'), [
    ('cold_ns', 0, 'timing'), ('compile_ns', float('nan'), 'timing'), ('reference_first_ns', -1, 'timing'),
    ('workers', 1, 'worker cap'), ('output_sha256', 'd' * 64, 'output differs'),
    ('cold_explain', 'workers=4 simd=scalar backend=cuda', 'CUDA'),
])
def test_even_discarded_cold_trials_require_valid_evidence(field, value, reason):
    case = _repeated_8k([70_000_000] + [4_000_000] * 4)
    case['runs'][0]['cold_trials'][0][field] = value
    with pytest.raises(ValueError, match=reason):
        assess(case, _host(1, 4), 7, repeated=True)


def test_peak_budget_cannot_be_hidden_by_median_latency():
    case = _repeated_8k([70_000_000] + [4_000_000] * 4)
    case['runs'][0]['cold_trials'][0]['first_run_peak_rss_bytes'] = 160 << 20
    failure, = assess(case, _host(1, 4), 7, repeated=True)
    assert 'cold pair 1' in failure and 'peak RSS' in failure


def _pooled_warm(sets, *, workers=1):
    samples = [ns for batch in sets for ns in batch]
    case = _receipt(samples, reference=samples.copy(), workers=workers)
    case['input_sha256'] = 'a' * 64
    row, = case['runs']
    row.update(loops=1, output_sha256='b' * 64)
    if len(sets) > 1:
        # Only the first process is paired with an isolated cold reference.
        evidence = {k: v for k, v in row.items() if not k.startswith(('reference_', 'pre_reference_'))
                    and k != 'warm_samples_ns'}
        row['additional_warm_sets'] = [dict(evidence, loops=i, cold_ns=100_000 + i)
                                       for i in range(2, len(sets) + 1)]
    return case


def test_cold_total_takes_median_of_real_pairs_without_reusing_eager_pilots():
    case = _pooled_warm([[8000] * 7] * 5)
    row, = case['runs']
    # compile median 25k + run median 100k != median observed total 155k.
    for trial, compile_ns, cold_ns in zip(row['additional_warm_sets'],
                                          (55_000, 60_000, 10_000, 15_000),
                                          (100_000, 95_000, 200_000, 80_000), strict=True):
        trial.update(compile_ns=compile_ns, cold_ns=cold_ns)
    assert not assess(case, _host(1), 7, repeated=True, warm_sets=5)
    cost = row['isolated_cost']
    assert cost['plan_processes'] == 5 and cost['eager_processes'] == 1
    assert cost['compile_and_run_ns'] == 155_000 and cost['extra_ns'] == 60_000
    assert row['cold_total_ns'] == 125_000 and row['reference_first_ns'] == 95_000


def test_frozen_warm_gate_pools_pairs_not_process_medians_or_first_process():
    host = _host(1)
    fast, slow = [8000] * 7, [16_000] * 7
    prior = _pooled_warm([fast] * 5)
    assert not assess(prior, host, 7, repeated=True, warm_sets=5)
    # First process is entirely slow. Four others each have a fast median,
    # but 19 of the 35 observations are slow. The pooled p25 is still fast.
    mixed = _pooled_warm([slow] + [[8000] * 4 + [16_000] * 3] * 4)
    assert not assess(mixed, host, 7, prior, repeated=True, warm_sets=5)
    row, = mixed['runs']
    assert row['warm_ns'] == row['reference_ns'] == 16_000 and row['paired_plan_over_eager'] == 1
    assert row['cold_ns'] == 100_000 and row['reference_first_ns'] == 95_000
    # Four entire slow processes cannot be hidden by one fast first process.
    sustained = _pooled_warm([fast] + [slow] * 4)
    failure, = assess(sustained, host, 7, prior, repeated=True, warm_sets=5)
    assert 'warm regression' in failure and 'p25 16000' in failure


@pytest.mark.parametrize(('field', 'reason'), [
    ('additional_warm_sets', 'independent warm sets'), ('warm_samples_ns', 'timing'),
    ('reference_samples_ns', 'timing'),
])
def test_missing_warm_process_or_paired_sample_cannot_pass(field, reason):
    case = _pooled_warm([[8000] * 7] * 5)
    case['runs'][0][field].pop()
    with pytest.raises(ValueError, match=reason):
        assess(case, _host(1), 7, repeated=True, warm_sets=5)


@pytest.mark.parametrize(('field', 'value', 'reason'), [
    ('workers', 2, 'worker cap'), ('output_sha256', 'e' * 64, 'output differs'),
    ('cold_ns', 0, 'timing'), ('loops', 0, 'loop count'), ('cold_explain', '', 'cold schedule'),
    ('warm_explain', 'worker_budget selected=2', 'worker cap'),
])
def test_secondary_warm_process_must_prove_valid_first_call_and_schedule(field, value, reason):
    case = _pooled_warm([[8000] * 7] * 5)
    case['runs'][0]['additional_warm_sets'][-1][field] = value
    with pytest.raises(ValueError, match=reason):
        assess(case, _host(1), 7, repeated=True, warm_sets=5)


def test_secondary_warm_process_cannot_hide_missing_peak_evidence():
    case = _pooled_warm([[8000] * 7] * 5)
    del case['runs'][0]['additional_warm_sets'][-1]['pre_plan_peak_rss_bytes']
    failure, = assess(case, _host(1), 7, repeated=True, warm_sets=5)
    assert 'warm set 5' in failure and 'plan first-run peak RSS' in failure


def _frozen_receipt(binary):
    host = dict(_host(1, 4), arch='x64', os='linux', python='3.13', numpy='2', openmp=True, available_cpus=4,
                hardware={'key': 'host', 'simd': 'avx2'}, cases=['invert_mask_8k'], binary_sha256=binary * 64)
    for control in host['ceilings'].values():
        control.update(copy_samples_ns=[1000] * 5, copy_bytes=1000 * control['copy_gbps'],
                       fp32_add_samples_ns=[1000] * 5, fp32_add_ops=1000 * control['fp32_add_gops'])
    return dict(schema_version=SCHEMA_VERSION, mode='quick', repeat=7, backend='cpu', workload_sha256='c' * 64,
                host=host, scope='', policy=POLICY, failures=[])


def _environment(*, strict=False):
    return dict(_frozen_receipt('2'), workloads=[],
                stability=dict(strict=strict, background_busy_fraction={'before': None, 'after': 0.01}))


def _preflight():
    receipt = _environment(strict=True)
    receipt['stability'].update(affinity=[0, 1, 2, 3], preflight_passed=False,
                                background_busy_fraction={'before': 0.01, 'preflight': 0.02})
    return receipt, _frozen_receipt('2')['host']


def test_preflight_rejects_compounded_loss_against_frozen_reference(tmp_path):
    path, frozen = _save_frozen(tmp_path)
    receipt, confirmation = _preflight()
    for host, duration in ((receipt['host'], 1200), (confirmation, 1400)):
        control = host['ceilings']['4']
        control.update(copy_samples_ns=[duration] * 5, copy_gbps=control['copy_bytes'] / duration)
    _baseline(path, receipt, confirmation=confirmation)
    assert not _admit_workloads(receipt, confirmation)
    report = receipt['stability']
    assert report['stable'] and not report['valid'] and not report['preflight_passed']
    assert report['preflight_over_before']['4']['copy_gbps'] > 0.8
    warning, = report['warnings']
    assert 'copy_gbps' in warning and 'baseline' in warning and receipt['failures']
    assert receipt['baseline']['frozen_sha256'] == frozen['frozen_sha256']


@pytest.mark.parametrize('busy', [None, 0.6])
def test_quiet_second_probe_cannot_replace_contended_or_unobserved_opening(busy):
    receipt, confirmation = _preflight()
    receipt['stability']['background_busy_fraction']['before'] = busy
    assert not _admit_workloads(receipt, confirmation)
    assert 'background CPU' in receipt['stability']['warnings'][0] and receipt['failures']


def test_preflight_preserves_noisy_samples_and_rejects_drift_without_baseline():
    receipt, confirmation = _preflight()
    confirmation['ceilings']['4'].update(copy_samples_ns=[1500] * 5, copy_gbps=32_000 / 1500)
    confirmation['ceilings']['1']['fp32_add_samples_ns'] = [500, 500, 1000, 1000, 9000]
    assert not _admit_workloads(receipt, confirmation)
    report = receipt['stability']
    assert report['preflight_ceilings']['1']['fp32_add_samples_ns'] == [500, 500, 1000, 1000, 9000]
    assert any('noisy fp32_add' in w for w in report['warnings'])
    assert any('copy_gbps' in w for w in report['warnings'])
    assert not report['stable'] and receipt['failures']


def test_preflight_does_not_rebase_ceiling_or_excuse_later_drift():
    receipt, confirmation = _preflight()
    confirmation['ceilings']['4'].update(copy_samples_ns=[1250] * 5, copy_gbps=25.6)
    assert _admit_workloads(receipt, confirmation)
    report = receipt['stability']
    assert report['preflight_passed'] and receipt['host']['ceilings']['4']['copy_gbps'] == 32
    after = _frozen_receipt('2')['host']
    after['ceilings']['4'].update(copy_samples_ns=[1400] * 5, copy_gbps=32_000 / 1400)
    report['background_busy_fraction']['after'] = 0.01
    _finish_stability(receipt, after)
    assert not report['valid'] and report['after_over_before']['4']['copy_gbps'] < 0.8
    assert receipt['failures']


@pytest.mark.parametrize('strict', [False, True])
def test_material_bandwidth_loss_invalidates_comparison_even_if_run_is_stable(tmp_path, capsys, strict):
    path, _ = _save_frozen(tmp_path)
    receipt = _environment(strict=strict)
    controls = receipt['host']['ceilings']['1']
    controls.update(copy_samples_ns=[1500] * 5, copy_gbps=controls['copy_bytes'] / 1500)
    _baseline(path, receipt)
    _finish_stability(receipt, receipt['host'])
    result = receipt['stability']
    assert result['stable'] and not result['valid']
    assert 'copy_gbps' in result['warnings'][0] and 'baseline' in result['warnings'][0]
    assert 'competing builds' in result['guidance'] and result['guidance'] in capsys.readouterr().err
    assert bool(receipt['failures']) == strict


def test_drift_and_contention_do_not_rescale_or_replace_a_regression():
    receipt = _environment(strict=True)
    receipt['stability']['background_busy_fraction']['before'] = 0.6
    after = _frozen_receipt('2')['host']
    after['ceilings']['4'].update(copy_samples_ns=[2000] * 5, copy_gbps=16)
    after['ceilings']['1']['fp32_add_samples_ns'] = [500, 500, 1000, 1000, 1000]
    case = _receipt([12_000] * 5, workers=4)
    case['runs'].extend(_receipt([8000] * 5)['runs'])
    prior = _receipt([8000] * 5, workers=4)
    prior['runs'].extend(_receipt([8000] * 5)['runs'])
    receipt['workloads'].append(case)
    receipt['failures'].extend(assess(case, receipt['host'], 5, prior))
    _finish_stability(receipt, after)
    report = receipt['stability']
    assert not report['stable'] and not report['valid']
    assert report['after_over_before']['4']['copy_gbps'] == 0.5
    assert report['after_p75_over_p25']['1']['fp32_add_gops'] == 2
    assert any('background CPU' in w for w in report['warnings'])
    assert any('noisy fp32_add_gops' in w for w in report['warnings'])
    assert case['runs'][0]['plan_over_baseline'] == 1.5
    regression, instability = receipt['failures']
    assert 'warm regression' in regression and 'stability' in instability


@pytest.mark.parametrize('shared', [False, True])
def test_shared_warm_variability_can_detect_contention_between_quiet_probes(shared):
    receipt = _environment()
    samples = [8000, 8000, 8000, 16_000, 16_000]
    case = _receipt(samples, samples if shared else [8000] * 4 + [500_000], workers=4)
    case['runs'].extend(_receipt([8000] * 5)['runs'])
    assert not assess(case, receipt['host'], 5)
    receipt['workloads'].append(case)
    after = _frozen_receipt('2')['host']
    after['ceilings']['1']['copy_samples_ns'][-1] = 100_000
    _finish_stability(receipt, after)
    report = receipt['stability']
    assert report['stable'] == report['valid'] == (not shared)
    assert any('contention' in w for w in report['warnings']) == shared
    assert not receipt['failures']


def _save_frozen(tmp_path):
    prior = _frozen_receipt('1')
    _cpu_protocol(prior)
    case = _repeated_8k([4_000_000] * 5)
    assert not assess(case, prior['host'], 7, repeated=True)
    prior.update(workloads=[case], passed=True)
    prior['frozen_sha256'] = _frozen_digest(prior)
    path = tmp_path / 'cpu.json'
    path.write_text(json.dumps(prior), encoding='utf-8')
    return path, prior


@pytest.mark.parametrize('sets', [1, 5])
def test_frozen_comparison_replays_original_warm_sample_count(tmp_path, sets):
    path, prior = _save_frozen(tmp_path)
    if sets == 1:
        del prior['warm_sets']
    batches = [[8000] * 7] * sets
    warm = _pooled_warm(batches, workers=4)
    warm['runs'].extend(_pooled_warm(batches)['runs'])
    assert not assess(warm, prior['host'], 7, repeated=True, warm_sets=sets)
    prior['workloads'].insert(0, warm)
    prior['host']['cases'].insert(0, warm['name'])
    prior['frozen_sha256'] = _frozen_digest(prior)
    path.write_text(json.dumps(prior), encoding='utf-8')
    receipt = _frozen_receipt('2')
    receipt['host']['cases'].insert(0, warm['name'])
    baseline = _baseline(path, receipt)
    assert receipt.get('warm_sets', 1) == sets
    assert len(baseline[0]['runs'][0]['warm_samples_ns']) == receipt['repeat'] * sets


def test_frozen_comparison_allows_new_binary_not_new_inputs_or_outputs(tmp_path):
    path, frozen = _save_frozen(tmp_path)
    receipt = _frozen_receipt('2')
    prior, = _baseline(path, receipt)
    assert receipt['baseline']['binary_sha256'] == frozen['host']['binary_sha256']
    assert receipt['baseline']['frozen_sha256'] == frozen['frozen_sha256']
    for field, value in (('shape', [2160, 3840]), ('input_sha256', 'e' * 64)):
        case = _repeated_8k([4_000_000] * 5)
        case[field] = value
        with pytest.raises(ValueError, match=field):
            assess(case, receipt['host'], 7, prior, repeated=True)
    case = _repeated_8k([4_000_000] * 5)
    for trial in case['runs'][0]['cold_trials']:
        trial['output_sha256'] = 'f' * 64
    with pytest.raises(ValueError, match='baseline output'):
        assess(case, receipt['host'], 7, prior, repeated=True)


def test_frozen_baseline_rejects_tampering_and_truncated_trials(tmp_path):
    path, prior = _save_frozen(tmp_path)
    prior['workloads'][0]['runs'][0]['cold_trials'].pop()
    path.write_text(json.dumps(prior), encoding='utf-8')
    with pytest.raises(ValueError, match='SHA-256'):
        _baseline(path, _frozen_receipt('2'))
    # Even with a fresh checksum, do not trust a stale scalar median or passed flag.
    prior['frozen_sha256'] = _frozen_digest(prior)
    path.write_text(json.dumps(prior), encoding='utf-8')
    with pytest.raises(ValueError, match='fresh cold pairs'):
        _baseline(path, _frozen_receipt('2'))


def test_frozen_comparison_requires_matching_caps_coverage_and_valid_controls(tmp_path):
    path, _ = _save_frozen(tmp_path)
    for key, value in (('cases', []), ('worker_caps', [1]), ('openmp', False)):
        receipt = _frozen_receipt('2')
        receipt['host'][key] = value
        with pytest.raises(ValueError, match=key):
            _baseline(path, receipt)
    receipt = _frozen_receipt('2')
    receipt['host']['ceilings']['4']['copy_samples_ns'] = [1] * 5
    with pytest.raises(ValueError, match='copy_gbps calibration at cap 4'):
        _baseline(path, receipt)


@pytest.mark.parametrize('option', ['--receipt', '--freeze-baseline'])
def test_frozen_file_cannot_be_replaced_without_even_naming_a_baseline(tmp_path, option, capsys):
    path, prior = _save_frozen(tmp_path)
    with pytest.raises(SystemExit) as error:
        main([option, str(path)])
    assert error.value.code == 2 and 'baseline' in capsys.readouterr().err
    assert json.loads(path.read_text(encoding='utf-8')) == prior


def test_first_run_peak_bounds_growth_not_process_size():
    case = _large_shot(20_000_000, 21_000_000)
    row = case['runs'][0]
    row.update(pre_plan_peak_rss_bytes=512 << 20, first_run_peak_rss_bytes=547 << 20)
    assert not assess(case, _host(1, 4), 5)
    assert row['first_run_peak_growth_bytes'] == 35 << 20
    row['first_run_peak_rss_bytes'] = row['pre_plan_peak_rss_bytes'] + 2 * row['output_bytes']
    failures = assess(case, _host(1, 4), 5)
    assert len(failures) == 1 and 'peak RSS' in failures[0]
    assert row['first_run_peak_growth_bytes'] > row['first_run_peak_growth_limit_bytes']


@pytest.mark.parametrize('field', ['pre_plan_peak_rss_bytes', 'first_run_peak_rss_bytes'])
def test_missing_peak_evidence_is_not_zero_growth(field):
    case = _large_shot(20_000_000, 21_000_000)
    row = case['runs'][0]
    del row[field]
    assert any('peak RSS' in reason for reason in assess(case, _host(1, 4), 5))
    assert row['first_run_peak_growth_bytes'] is None


def test_equal_high_water_marks_are_valid_but_decreasing_marks_are_not():
    case = _large_shot(20_000_000, 21_000_000)
    row = case['runs'][0]
    row['first_run_peak_rss_bytes'] = row['pre_plan_peak_rss_bytes']
    assert not assess(case, _host(1, 4), 5)
    assert row['first_run_peak_growth_bytes'] == 0
    row['first_run_peak_rss_bytes'] -= 4096
    assert any('peak RSS' in reason for reason in assess(case, _host(1, 4), 5))
    assert row['first_run_peak_growth_bytes'] is None


def test_single_shot_workers_compare_actual_results_without_running_the_other_side():
    case = replace(next(c for c in pipeline.CASES if c.family == 'branched'), shape=(13, 17), single_shot=True)

    def forbidden(*args):
        raise AssertionError('cold worker ran the other side')

    plan = pipeline.benchmark(replace(case, eager=forbidden), workers=1, repeat=3)
    eager = pipeline.benchmark(replace(case, graph=forbidden), workers=1, repeat=3, eager=True)
    row = _cold_pair(plan, eager, 1)
    assert row['output_bytes'] == 2 * 13 * 17
    assert 'warm_samples_ns' not in row and 'reference_samples_ns' not in row
    assert row['reference_first_ns'] == eager['run']['reference_first_ns']
    # Reversing equally sized branches must not pass based on size or shape.
    swapped = replace(case, eager=lambda image: case.eager(image)[::-1])
    wrong = pipeline.benchmark(swapped, workers=1, repeat=3, eager=True)
    with pytest.raises(ValueError, match='output differs'):
        _cold_pair(plan, wrong, 1)


def test_cold_pair_rejects_different_inputs_and_worker_caps_even_when_results_match():
    case = replace(next(c for c in pipeline.CASES if c.strided), shape=(7, 11), single_shot=True)
    plan = pipeline.benchmark(case, workers=1, repeat=3)
    eager = pipeline.benchmark(case, workers=1, repeat=3, eager=True)
    with pytest.raises(ValueError, match='worker cap mismatch'):
        _cold_pair(plan, eager, 2)
    eager['case']['input_sha256'] = 'different'
    with pytest.raises(ValueError, match='input mismatch'):
        _cold_pair(plan, eager, 1)


def test_strided_workload_matches_contiguous_arithmetic_without_modifying_input():
    case = replace(next(c for c in pipeline.CASES if c.strided), shape=(19, 37))
    image = case.image()
    original = image.copy()
    assert image.strides[0] < 0 and image.strides[1] > image.itemsize
    actual = case.compile().run(image)
    expected = 1 - np.maximum(0, np.minimum(1, original * 1.5 - 0.25))
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(image, original)


@pytest.mark.parametrize('shape', [(5, 7, 9), (5, 7, 9, 3)])
def test_volume_accounting_counts_voxels_not_rgb_pixels(shape):
    volume = next(c for c in pipeline.CASES if len(c.shape) == len(shape) and c.channels == 1)
    receipt = pipeline.benchmark(replace(volume, shape=shape), workers=1, repeat=3)
    assert receipt['case']['sites'] == np.prod(shape)
    assert receipt['case']['input_bytes'] == receipt['run']['output_bytes'] == np.prod(shape) * 4


def test_signal_workload_keeps_signed_responses_including_endpoints():
    case = next(c for c in pipeline.CASES if len(c.shape) == 1)
    signal = np.array([0, .25, 1, .75, 0, .5, .25], dtype=np.float32)
    actual = case.compile().run(signal)
    np.testing.assert_array_equal(actual, case.eager(signal))
    padded = np.pad(signal, 1, mode='edge')
    np.testing.assert_array_equal(actual, padded[2:] - padded[:-2])


def test_volume_sobel_keeps_depth_response_across_worker_boundaries():
    case = next(c for c in pipeline.CASES if c.name == 'sobel_3d')
    data = np.zeros(case.shape, np.float32)
    mid = data.shape[0] // 2
    data[mid:] = 1
    expected = np.zeros_like(data)
    expected[mid - 1:mid + 1] = 1 / np.sqrt(np.float32(3))
    previous = cv.get_num_threads()
    try:
        cv.set_num_threads(4 if cv._core.has_openmp else 1)
        np.testing.assert_array_equal(case.compile().run(data), expected)
        np.testing.assert_array_equal(case.eager(data), expected)
    finally:
        cv.set_num_threads(previous)


def test_four_dimensional_impulse_spreads_and_differentiates_on_every_axis():
    case = next(c for c in pipeline.CASES if len(c.shape) == 4)
    data = np.zeros((11, 11, 11, 11), np.float32)
    data[5, 5, 5, 5] = 1
    plan = case.compile()
    actual = plan.run(data)
    np.testing.assert_array_equal(actual, case.eager(data))
    # One sample off center on all four axes, every directional component
    # has the same magnitude. No independent stack of 2D/3D filters has it.
    weights = np.exp(-0.5 * np.arange(-4, 5) ** 2)
    center, near, far = (weights / weights.sum())[4:7]
    smooth = (3 * center + 10 * near + 3 * far) / 16
    assert actual[6, 6, 6, 6] == pytest.approx((center - far) * smooth**3, rel=2e-6)

    # Reuse the compiled chain and the same input storage, but move the
    # impulse to a boundary so stale intermediates cannot pass warm parity.
    data[5, 5, 5, 5] = 0
    data[0, 3, 5, 7] = 1
    np.testing.assert_array_equal(plan.run(data), case.eager(data))


def test_validation_rejects_dtype_broadcast_alias_and_partial_branch_results():
    image = np.zeros((4, 5), np.float32)
    expected = image.copy()
    for wrong in (image, image[0], image.astype(np.float64), np.ones_like(image)):
        with pytest.raises(AssertionError):
            pipeline.check_output(wrong, expected, image)
    with pytest.raises(AssertionError, match='branch'):
        pipeline.check_output((expected,), (expected, expected), image)
