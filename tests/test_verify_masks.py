"""Installed threshold and stencil checks and portable mask receipt controls."""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from formal import verify_masks as gate
from tools.verify_release_receipts import main, validate_mask_receipt


def _run(backend, path, **env):
    return subprocess.run(
        [sys.executable, str(Path(gate.__file__)), '--backend', backend, '--receipt', str(path)],
        env={**os.environ, **env}, capture_output=True, text=True,
    )


@pytest.fixture(scope='module')
def scalar_receipt(tmp_path_factory):
    path = tmp_path_factory.mktemp('masks') / 'receipt.json'
    result = _run('cpu', path, SLIMCV_PIPELINE_BACKEND='cuda', SLIMCV_DISABLE_SIMD='1', CUDA_VISIBLE_DEVICES='-1')
    assert result.returncode == 0, result.stderr
    return path


def test_mask_receipt_requires_the_executed_backend(scalar_receipt):
    args = ['--mask-receipt', str(scalar_receipt), '--check-fingerprint']
    assert main(args) == 0
    assert main([*args, '--require-cuda']) == 1
    report = json.loads(scalar_receipt.read_text(encoding='utf-8'))
    assert report['environment']['simds'] == ['scalar']
    native = gate.verify('cpu')
    validate_mask_receipt(native, check_fingerprint=True)
    expected = {row['case']: row['sha256'] for row in report['rows']}
    assert {row['case']: row['sha256'] for row in native['rows']} == expected


@pytest.mark.parametrize('damage', ['missing', 'duplicate', 'fallback', 'dispatch', 'tail', 'canary', 'binary'])
def test_mask_receipt_recomputes_expected_bytes_and_rejects_incomplete_runs(scalar_receipt, damage):
    report = json.loads(scalar_receipt.read_text(encoding='utf-8'))
    rows = report['rows']
    last = rows[-1]
    if damage == 'missing':
        rows.pop()
    elif damage == 'duplicate':
        rows[-1] = rows[0]
    elif damage == 'fallback':
        last['into_explain'] += ' cuda fallback'
    elif damage == 'dispatch':
        last['explain'] = last['explain'].replace('backend=cpu', 'backend=cuda')
    elif damage == 'tail':
        # Both paths agreeing on the same wrong mask must not suffice.
        wrong = sha256(bytes(np.prod(last['shape']))).hexdigest()
        last['sha256'] = {'run': wrong, 'run_into': wrong}
    elif damage == 'canary':
        last['canaries'] = False
    else:
        report['environment']['binary_sha256'] = '0' * 64
    with pytest.raises(AssertionError):
        validate_mask_receipt(report, check_fingerprint=damage == 'binary')


def test_logically_true_is_not_a_canonical_true_byte():
    actual = np.array([1, 0, 255], dtype=np.uint8).view(np.bool_)
    with pytest.raises(AssertionError):
        gate._digest(actual, np.array([True, False, True]), 'last lane')


def test_no_visible_gpu_cannot_leave_a_passing_mask_receipt(tmp_path):
    path = tmp_path / 'masks.json'
    path.write_text('{"passed":true}', encoding='utf-8')
    result = _run('cuda', path, CUDA_VISIBLE_DEVICES='-1')
    assert result.returncode != 0 and 'CUDA' in result.stderr
    assert not path.exists()


@pytest.mark.skipif(os.environ.get('SLIMCV_PIPELINE_BACKEND') != 'cuda', reason='requires a forced CUDA build')
def test_cuda_resident_masks():
    report = gate.verify('cuda')
    validate_mask_receipt(report, require_cuda=True, check_fingerprint=True)
    report['rows'][0]['resident'] = False
    with pytest.raises(AssertionError, match='resident'):
        validate_mask_receipt(report, require_cuda=True)
    report['rows'][0]['resident'] = True
    del report['rows'][-1]['sha256']['resident_invert']
    with pytest.raises(AssertionError, match='digest'):
        validate_mask_receipt(report, require_cuda=True)
