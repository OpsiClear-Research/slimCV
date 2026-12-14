"""CUDA runner negative controls that do not require a driver or SlimCV build."""
import json

import pytest

from benchmarks.verify_pipeline_cuda import _aggregate, main


def test_burst_accounting_includes_start_skew_and_distinguishes_disjoint_calls():
    timings = [
        {'starts_ns': [10, 100, 200], 'samples_ns': [20, 20, 10]},
        {'starts_ns': [15, 110, 230], 'samples_ns': [5, 25, 10]},
    ]
    result = _aggregate(timings, 1024)
    assert result['samples_ns'] == [20, 35, 40]
    assert result['frames_per_s'] == pytest.approx(6e9 / 95)
    assert result['all_calls_overlap_ns'] == [5, 10, 0]
    assert result['overlapping_bursts'] == 2


@pytest.mark.parametrize('mask', ['', '-1', '-1,0'])
def test_hidden_devices_cannot_pass_or_produce_multi_gpu_rates(mask, monkeypatch, capsys):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', mask)
    assert main(['--min-devices', '2']) != 0
    report = json.loads(capsys.readouterr().out)
    assert not report['passed'] and not report['gpus']
    assert not report['concurrent']['performed'] and 'cases' not in report['concurrent']
    assert any('CUDA_VISIBLE_DEVICES' in reason for reason in report['failures'])
