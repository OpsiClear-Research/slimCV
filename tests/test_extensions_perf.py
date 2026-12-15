"""Offline negative controls for frozen extension measurements."""
from copy import deepcopy
import json

import pytest

from formal import verify_extensions_perf as perf


def _frozen():
    warmup = perf._TARGET_NS // 3 + 1
    rows = [dict(name=name, correct=True, warmup_ns=[warmup] * perf._WARMUPS, batch_size=3,
                 batch_samples_ns=[6_000_000] * perf._REPEAT) for name in perf._NAMES]
    metrics, failures = perf._assess(rows)
    return dict(kind='extensions_perf', schema_version=1, backend='cpu', mode='freeze', passed=True,
                measured_utc='2026-01-01T00:00:00+00:00', host=dict(affinity=[2], numpy='2.0'),
                protocol=perf._protocol(), binary_sha256='a' * 64, rows=rows, metrics=metrics, failures=failures)


def _save(path, report):
    report['frozen_sha256'] = perf.pipeline._frozen_digest(report)
    path.write_text(json.dumps(report), encoding='utf-8')


@pytest.mark.parametrize('slow', [
    'vision3d', 'fft_prime', 'spatial_boundary_128', 'spatial_boundary_1024', 'spatial_boundary_4096',
])
def test_per_call_medians_allow_speedups_and_exact_limit_but_not_one_slow_case(tmp_path, slow):
    path = tmp_path / 'host.json'
    frozen = _frozen()
    _save(path, frozen)
    current = dict(frozen, binary_sha256='b' * 64)
    prior = perf._baseline(path, current)['rows']
    rows = deepcopy(prior)
    rows[0]['warmup_ns'] = [900_000] * perf._WARMUPS  # Do not recalibrate the candidate.
    rows[0]['batch_samples_ns'] = [3_000_000] * (perf._REPEAT - 1) + [200_000_000]
    rows[1]['batch_samples_ns'] = [7_500_000] * perf._REPEAT
    metrics, failures = perf._assess(rows, prior)
    assert not failures
    assert metrics['calib3d_median_ns'] == 1_000_000
    assert metrics['calib3d_baseline_ns'] == 2_000_000
    assert metrics['calib3d_ratio'] == 0.5 and metrics['fft_ratio'] == 1.25
    row = next(row for row in rows if row['name'] == slow)
    row['batch_samples_ns'] = [7_500_001] * perf._REPEAT
    metrics, failures = perf._assess(rows, prior)
    assert metrics[f'{slow}_ratio'] > 1.25
    assert len(failures) == 1 and f'{slow}: regression' in failures[0]


def test_seven_case_baseline_is_incomplete_even_with_current_protocol(tmp_path):
    path = tmp_path / 'host.json'
    prior = _frozen()
    prior['rows'] = prior['rows'][:7]
    prior['metrics'] = {f"{row['name']}_median_ns": 2_000_000 for row in prior['rows']}
    _save(path, prior)
    with pytest.raises(ValueError, match='incomplete extension workload'):
        perf._baseline(path, prior)


@pytest.mark.parametrize('invalid', [0, -1, True, float('inf'), float('nan')])
def test_bad_sample_cannot_hide_outside_the_median(invalid):
    rows = _frozen()['rows']
    rows[0]['batch_samples_ns'][-1] = invalid
    with pytest.raises(ValueError, match='invalid timing'):
        perf._assess(rows)


def test_changed_batch_size_or_unstable_candidate_cannot_pass():
    prior = _frozen()['rows']
    rows = deepcopy(prior)
    rows[1]['batch_size'] = 2
    with pytest.raises(ValueError, match='fft: inconsistent batch'):
        perf._assess(rows, prior)
    rows[1]['batch_size'] = 3
    rows[1]['batch_samples_ns'][::2] = [3_000_000] * ((perf._REPEAT + 1) // 2)
    metrics, failures = perf._assess(rows, prior)
    assert metrics['fft_ratio'] < 1 and 'fft: unstable' in failures[0]


def test_altered_baseline_and_rehashed_unreliable_evidence_are_rejected(tmp_path):
    path = tmp_path / 'host.json'
    prior = _frozen()
    _save(path, prior)
    prior['rows'][0]['batch_samples_ns'][0] += 1
    path.write_text(json.dumps(prior), encoding='utf-8')
    with pytest.raises(ValueError, match='SHA-256'):
        perf._baseline(path, prior)
    samples = prior['rows'][0]['batch_samples_ns']
    count = perf._REPEAT // 4 + 1
    samples[:count] = [10_000_000] * count
    _save(path, prior)
    with pytest.raises(ValueError, match='unstable'):
        perf._baseline(path, prior)


@pytest.mark.parametrize('field,value,reason', [
    ('batch_size', 1, 'batch size'), ('correct', False, 'unverified'),
    ('name', 'fft', 'workload'), ('warmup_ns', [], 'timing'), ('batch_samples_ns', [1], 'timing'),
])
def test_frozen_summary_cannot_mask_invalid_workload(tmp_path, field, value, reason):
    path = tmp_path / 'host.json'
    prior = _frozen()
    prior['rows'][0][field] = value
    _save(path, prior)
    with pytest.raises(ValueError, match=reason):
        perf._baseline(path, prior)


def test_reference_is_bound_to_host_fixtures_and_raw_medians(tmp_path):
    path = tmp_path / 'host.json'
    prior = _frozen()
    _save(path, prior)
    for key, changes in [('host', dict(affinity=[3])), ('protocol', dict(workload_sha256='b' * 64))]:
        current = deepcopy(prior)
        current[key].update(changes)
        with pytest.raises(ValueError, match=f'incompatible baseline {key}'):
            perf._baseline(path, current)
    prior['metrics']['fft_median_ns'] *= 2
    _save(path, prior)
    with pytest.raises(ValueError, match='metrics disagree'):
        perf._baseline(path, prior)


def test_missing_baseline_replaces_stale_success_with_failed_evidence(tmp_path, capsys):
    receipt = tmp_path / 'result.json'
    receipt.write_text('{"passed":true}', encoding='utf-8')
    assert perf.main(['--receipt', str(receipt)]) != 0
    summary = json.loads(capsys.readouterr().out)
    saved = json.loads(receipt.read_text(encoding='utf-8'))
    assert saved['passed'] is summary['passed'] is False
    assert saved['failures'] == summary['failures'] and '--baseline' in saved['failures'][0]
    assert saved['metrics'] == summary['metrics'] == {}


def test_freeze_and_comparison_cannot_overwrite_a_reference(tmp_path, capsys):
    path = tmp_path / 'host.json'
    prior = _frozen()
    _save(path, prior)
    for args in (['--freeze-baseline', str(path)], ['--baseline', str(path), '--receipt', str(path)],
                 ['--baseline', str(tmp_path / 'other.json'), '--receipt', str(path)]):
        assert perf.main(args) != 0
        summary = json.loads(capsys.readouterr().out)
        assert summary['passed'] is False and summary['receipt'] is None
        assert json.loads(path.read_text(encoding='utf-8')) == prior
