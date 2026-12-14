"""Differential controls for the installed Gaussian kernels and receipt CLI."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import slimcv as cv

from formal import verify_gaussian as gate
from formal.pipeline_execution import dispatch


def _run(backend, receipt, **env):
    return subprocess.run(
        [sys.executable, str(Path(gate.__file__)), '--backend', backend, '--receipt', str(receipt)],
        env={**os.environ, **env}, text=True, capture_output=True,
    )


def test_scalar_receipt_uses_executed_cpu_schedule(tmp_path):
    # The SDK caches AVX2 availability, so select scalar before importing it.
    path = tmp_path / 'cpu.json'
    result = _run('cpu', path, SLIMCV_PIPELINE_BACKEND='cuda', SLIMCV_DISABLE_SIMD='1', CUDA_VISIBLE_DEVICES='-1')
    assert result.returncode == 0, result.stderr
    rows = json.loads(path.read_text(encoding='utf-8'))['rows']
    assert {(r['backend'], r['simd']) for r in rows} == {('cpu', 'scalar')}
    for precision in ('precise', 'fast'):
        assert {2, 4, 8} <= {r['radius'] for r in rows if r['precision'] == precision}
    assert any(0 < r['max_abs_error'] <= r['error_bound'] for r in rows if r['precision'] == 'fast')
    assert all(r['max_abs_error'] == r['error_bound'] == 0 for r in rows if r['precision'] == 'precise')


def test_hidden_device_cannot_leave_a_passing_receipt(tmp_path):
    path = tmp_path / 'cuda.json'
    path.write_text('{"passed":true}', encoding='utf-8')
    result = _run('cuda', path, CUDA_VISIBLE_DEVICES='-1')
    assert result.returncode != 0 and 'CUDA' in result.stderr
    assert not path.exists()


def test_host_result_cannot_be_claimed_as_cuda(monkeypatch):
    monkeypatch.setenv('SLIMCV_PIPELINE_BACKEND', 'cpu')
    p = cv.Pipeline()
    plan = p.compile(p.gaussian(p.input()))
    plan.run(np.ones((5, 33), np.float32))
    with pytest.raises(RuntimeError, match='cuda'):
        dispatch(plan.explain(), 'cuda')


def test_bitwise_check_rejects_changed_zero_sign():
    with pytest.raises(AssertionError):
        gate._equal(np.array([-0.], np.float32), np.array([0.], np.float32), 'signed zero')


@pytest.mark.parametrize('bad_pixel', [np.nan, np.inf, 1.e-4])
def test_fast_error_gate_rejects_nonfinite_and_out_of_bound_tail(bad_pixel):
    pixels = np.zeros((3, 33), np.float32)
    pixels[0, 0] = 1.
    actual = gate._fast_reference(pixels, 1., 'nearest', 4)
    actual[-1, -1] = bad_pixel
    with pytest.raises(AssertionError, match='error'):
        gate._check_error(actual, pixels, 1., 'nearest', 4, 1.)


def test_nearest_cannot_substitute_for_repeated_reflection():
    data = np.array([[1., 10.], [-2., 4.], [7., -5.]], np.float32)
    nearest = gate._fast_reference(data, 1.25, 'nearest', 4)
    with pytest.raises(AssertionError, match='error'):
        gate._check_error(nearest, data, 1.25, 'reflect', 4, 10.)


def test_zero_radius_rejects_even_a_single_ulp():
    data = np.ones((2, 3), np.float32)
    changed = np.nextafter(data, np.float32(np.inf))
    with pytest.raises(AssertionError, match='error'):
        gate._check_error(changed, data, 0., 'nearest', 0, 1.)


def test_pass_order_changes_bits_even_within_the_forward_error_bound():
    data = np.array([[2.**27, -(2.**27)], [2., 2.]], np.float32)
    expected = gate._fast_reference(data, 1., 'reflect', 1)
    reordered = gate._fast_reference(data.T, 1., 'reflect', 1).T
    error, bound = gate._check_error(reordered, data, 1., 'reflect', 1, 2.**27)
    assert error <= bound
    with pytest.raises(AssertionError):
        gate._equal(reordered, expected, 'axis order')


def test_subnormal_error_is_not_hidden_by_unit_scale_tolerance():
    pixels = np.full((2, 7), np.float32(2.**-140))
    with pytest.raises(AssertionError, match='error'):
        gate._check_error(np.zeros_like(pixels), pixels, 1., 'reflect', 4, 2.**-140)


@pytest.mark.skipif(os.environ.get('SLIMCV_PIPELINE_BACKEND') != 'cuda', reason='requires a forced CUDA build')
def test_cuda_submissions_match_cpu_and_survive_reuse():
    rows = gate.verify('cuda')
    assert {r['precision'] for r in rows if r['resident'] and 'shared_masks' in r['checks']} == {'precise', 'fast'}
    assert all(r['backend'] == 'cuda' and r['device'] == 0 and r['bitwise'] for r in rows)
