"""Bounded schedule accounting and installed native execution controls."""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import slimcv as cv

from formal import verify_schedule as gate


CHECKER = os.environ.get('KERNELVERIFY')


def _read(out, name):
    return json.loads((out / f'{name}.json').read_bytes())


def _run(out, *args, **env):
    return subprocess.run([sys.executable, gate.__file__, '--out', str(out), *args],
                          env={**os.environ, **env}, capture_output=True, text=True)


@pytest.mark.parametrize('backend,fusion,count', [('cpu', True, 33), ('cpu', False, 14), ('cuda', True, 12)])
def test_additive_terms_account_for_all_legal_lowerings(backend, fusion, count):
    spec = gate.model(backend, cpu_fusion=fusion)
    schedules = list(gate._feasible(spec))
    assert len(schedules) == count
    assert {s['placement'] for s, _ in schedules} == ({'cuda'} if backend == 'cuda' else {'cpu', 'cuda'})
    for selection, direct in schedules:
        summed = dict.fromkeys(direct, 0)
        for term in spec['terms']:
            if term['when'].items() <= selection.items():
                for name, amount in term['cost'].items():
                    summed[name] += amount
        assert summed == direct, selection
    # A split host submission uploads twice, but recomputing the private
    # blur on retained input does not. The last ballot is padded in both.
    cuda = {s['residency']: c for s, c in schedules if s['placement'] == 'cuda' and s['blur'] == 'recompute'
            and s['sobel'] == s['scharr'] == 'fused'}
    n = 97 * 61
    assert cuda['retain']['host_transfer_bytes'] == 4*n + 2*24*32
    assert cuda['reload']['host_transfer_bytes'] == 8*n + 2*24*32
    assert cuda['retain']['launches'] == cuda['reload']['traversals'] == 4
    assert cuda['retain']['operations'] == 112*n + 2*23*8*17


def test_scalar_cli_checks_real_streamed_plan_and_separates_latency(tmp_path):
    result = _run(tmp_path, '--pairs', '2', SLIMCV_PIPELINE_BACKEND='cuda', SLIMCV_DISABLE_SIMD='1',
                  CUDA_VISIBLE_DEVICES='-1')
    assert result.returncode == 0, result.stderr
    evidence = _read(tmp_path, 'evidence')
    assert not evidence['optimality_checked'] and not (tmp_path / 'receipt.json').exists()
    assert 'simd=scalar backend=cpu' in evidence['explain'] and 'prefix=streamed' in evidence['explain']
    assert evidence['bitwise'] and [r['id'] for r in evidence['ordered_outputs']] == ['sobel_mask', 'scharr_mask']
    assert len({r['sha256'] for r in evidence['ordered_outputs']}) == 2
    for name in ('model', 'claim', 'timings'):
        assert evidence[name + '_sha256'] == sha256((tmp_path / f'{name}.json').read_bytes()).hexdigest()
    n = 97 * 61
    claim = _read(tmp_path, 'claim')
    assert claim['cost'] == dict(operations=72*n, traversals=1, traffic_bytes=6*n, scratch_bytes=1024,
                                 host_transfer_bytes=0, launches=0)
    samples = _read(tmp_path, 'timings')['pairs_ns']
    assert [row['first'] for row in samples] == ['shared', 'recompute']
    assert all(row['shared'] > 0 and row['recompute'] > 0 for row in samples)


def test_cpu_export_restores_controls_and_rejects_wrong_dispatch(tmp_path, monkeypatch):
    monkeypatch.setenv('SLIMCV_PIPELINE_BACKEND', 'cuda')
    previous = cv.get_num_threads()
    evidence = gate.verify(tmp_path)
    assert cv.get_num_threads() == previous and os.environ['SLIMCV_PIPELINE_BACKEND'] == 'cuda'
    spec, claim = _read(tmp_path, 'model'), _read(tmp_path, 'claim')
    assert (claim['selection'], claim['cost']) in list(gate._feasible(spec))
    assert claim['cost']['operations'] == min(c['operations'] for _, c in gate._feasible(spec))
    report = evidence['explain']
    fusion = claim['selection']['storage'] == 'streamed'
    for wrong in (report.replace('backend=cpu', 'backend=cuda'), report.replace('horizontal=2', 'horizontal=1'),
                  report.replace('precision=precise', 'precision=fast'), report + ' cuda fallback'):
        with pytest.raises(RuntimeError):
            gate._selection(wrong, 'cpu', fusion)


def test_byte_oracle_rejects_swapped_noncanonical_or_nonstrict_masks():
    pixels = gate._image()
    expected = gate._reference(pixels)
    a, b = expected
    with pytest.raises(AssertionError):
        gate._check_outputs((b, a), expected)
    noncanonical = (a.view(np.uint8)*255).view(np.bool_)
    with pytest.raises(AssertionError):
        gate._check_outputs((noncanonical, b), expected)
    blurred = cv._core.gaussian(pixels, sigma=1., truncate=4., mode='reflect')
    for i, (name, threshold) in enumerate(gate.FILTERS):
        wrong = list(expected)
        wrong[i] = cv._core.gradient(blurred, name) >= threshold
        with pytest.raises(AssertionError):
            gate._check_outputs(tuple(wrong), expected)


def test_failed_verification_cannot_reuse_previous_evidence(tmp_path):
    keep = tmp_path / 'unrelated.json'
    keep.write_text('{}', encoding='utf-8')
    for name in ('model', 'claim', 'receipt', 'timings', 'evidence'):
        (tmp_path / f'{name}.json').write_text('{"passed":true}', encoding='utf-8')
    result = _run(tmp_path, '--backend', 'cuda', CUDA_VISIBLE_DEVICES='-1')
    assert result.returncode != 0 and 'CUDA' in result.stderr
    assert list(tmp_path.iterdir()) == [keep]
    with pytest.raises(OSError):
        gate.verify(tmp_path, kernelverify=tmp_path / 'missing-checker')
    assert list(tmp_path.iterdir()) == [keep]


@pytest.mark.skipif(not CHECKER, reason='set KERNELVERIFY to the optimality-enabled executable')
def test_real_checker_binds_exact_inputs_and_finds_a_cheaper_schedule(tmp_path):
    evidence = gate.verify(tmp_path, kernelverify=CHECKER)
    spec, claim, receipt = (_read(tmp_path, name) for name in ('model', 'claim', 'receipt'))
    assert evidence['optimality_checked'] and receipt['passed'] is True
    assert evidence['receipt_sha256'] == sha256((tmp_path / 'receipt.json').read_bytes()).hexdigest()
    hashes = {key: evidence[key] for key in ('model_sha256', 'claim_sha256')}
    for damage in (dict(model_sha256='0'*64), dict(claim_sha256='0'*64), dict(gap=False),
                   dict(feasible=1), dict(witness={}), dict(passed=False), dict(optimal_cost=0)):
        with pytest.raises(ValueError):
            gate._validate_receipt(dict(receipt, **damage), spec, claim, hashes)

    # Supply the *correct* direct costs of a feasible alternative, not a
    # dishonest self-reported cost. The returned witness must beat it.
    choice = dict(claim['selection'], blur='recompute', gradients='independent')
    alternate = dict(claim, selection=choice, cost=gate.cost(choice))
    path = tmp_path / 'alternate.json'
    path.write_text(json.dumps(alternate), encoding='utf-8')
    counterexample = tmp_path / 'counterexample.json'
    result = subprocess.run([str(Path(CHECKER).resolve()), 'optimality', '--spec', str(tmp_path / 'model.json'),
                             '--claim', str(path), '--out', str(counterexample)], capture_output=True, text=True)
    assert result.returncode == 1, result.stderr
    failure = _read(tmp_path, 'counterexample')
    assert failure['passed'] is False and failure['witness'] == receipt['witness']
    assert failure['gap'] == alternate['cost']['operations'] - claim['cost']['operations'] > 0


@pytest.mark.skipif(os.environ.get('SLIMCV_PIPELINE_BACKEND') != 'cuda', reason='requires forced CUDA')
def test_forced_cuda_accounts_for_private_prefix_and_padded_downloads(tmp_path):
    evidence = gate.verify(tmp_path, backend='cuda', kernelverify=CHECKER, pairs=2)
    assert 'backend=cuda' in evidence['explain'] and 'cuda_prefix_stages=1' in evidence['explain']
    claim = _read(tmp_path, 'claim')
    n = 97 * 61
    assert claim['cost'] == dict(operations=78*n + 23*8*17, traversals=3, traffic_bytes=18*n,
                                 scratch_bytes=4*n, host_transfer_bytes=4*n + 2*24*32, launches=3)
    assert claim['selection']['residency'] == 'retain' and claim['selection']['storage'] == 'materialized'
