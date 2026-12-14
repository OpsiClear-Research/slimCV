"""Verify strict masks, packed ballot tails and resident mask consumers."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
import slimcv as cv

if __package__:
    from .mask_evidence import CASES, SOURCES, reference, samples
    from .pipeline_evidence import environment, valid_schedule, validate_dispatch
    from .pipeline_execution import download, equal, host
else:
    from mask_evidence import CASES, SOURCES, reference, samples
    from pipeline_evidence import environment, valid_schedule, validate_dispatch
    from pipeline_execution import download, equal, host


def _plan(case):
    p = cv.Pipeline()
    x = p.input()
    if case.operation == 'invert':
        return p.compile(p.invert(x))
    if case.operation == 'byte':
        if case.prefix:
            x = p.invert(x)
    elif case.operation in ('clamp', 'float32'):
        x = getattr(p, case.operation)(x)
    else:
        # A typed pointwise prefix drives the tiled stencil path. Its partial
        # row ballots have a different publication layout from linear masks.
        x = getattr(p, case.operation)(p.clamp(x))
    mask = p.greater(x, case.threshold)
    return p.compile(p.invert(mask) if case.suffix else mask)


def _digest(actual, expected, label):
    # Compare bytes, not truthiness: an unpacker writing 0xff for true is wrong.
    equal(actual, expected, label)
    return sha256(actual).hexdigest()


def verify(backend='cpu'):
    if backend not in ('cpu', 'cuda'):
        raise ValueError('backend must be cpu or cuda')
    if backend == 'cuda':
        if not cv.gpu_available():
            raise RuntimeError('CUDA verification requires a CUDA-enabled build and a visible device')
        p = cv.Pipeline()
        consumer = p.compile(p.invert(p.input()))
    rows, simds = [], set()
    for case in CASES:
        raw = samples(case)
        # Pipeline views must ultimately point to ndarray-owned storage.
        pixels = np.frombuffer(raw, dtype=case.dtype).copy().reshape(case.shape)
        expected = np.frombuffer(reference(case, raw), dtype=np.bool_).reshape(case.shape)
        plan = _plan(case)
        result, row = host(plan, pixels, backend)
        if (backend == 'cpu' and case.operation == 'byte' and 'SLIMCV_DISABLE_SIMD' not in os.environ
                and cv._core.has_avx2() and row['simd'] not in ('avx2', 'avx512')):
            raise RuntimeError(f'{case.name}: expected vector byte predicate dispatch: {row["explain"]}')
        digests = {'run': _digest(result, expected, f'{case.name}: run')}
        guarded = np.full(pixels.size + 2, 0xa5, np.uint8)
        out = guarded[1:-1].view(np.bool_).reshape(case.shape)
        _, into = host(plan, pixels, backend, out)
        if guarded[0] != 0xa5 or guarded[-1] != 0xa5:
            raise AssertionError(f'{case.name}: mask store escaped the output buffer')
        digests['run_into'] = _digest(out, expected, f'{case.name}: run_into')
        if not valid_schedule(row['explain'], row) or not valid_schedule(into['explain'], row):
            raise RuntimeError(f'{case.name}: contradictory mask schedules: {row} {into}')
        if backend == 'cuda':
            source = cv.DeviceImage.upload(pixels)
            device = source.device
            mask = plan.run_device(source)
            del source
            # Feed the resident mask to another plan before any download.
            # The consumer must see unpacked booleans, and cannot clobber it.
            inverse = consumer.run_device(mask)
            digests['resident_invert'] = _digest(download(inverse, device), ~expected, f'{case.name}: consumer')
            digests['run_device'] = _digest(download(mask, device), expected, f'{case.name}: resident')
            row.update(resident=True, device=device)
        validate_dispatch(row, backend, case.name, simds)
        row.update(case=case.name, shape=list(pixels.shape), dtype=pixels.dtype.name, passed=True,
                   bitwise=True, canaries=True, into_explain=into['explain'], sha256=digests)
        rows.append(row)
    return dict(schema_version=1, kind='masks', passed=True, backend=backend, rows=rows,
                environment=environment(backend, sorted(simds), SOURCES))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--receipt', type=Path)
    args = parser.parse_args(argv)
    if args.receipt:
        args.receipt.unlink(missing_ok=True)
    payload = json.dumps(verify(args.backend), allow_nan=False, indent=2) + '\n'
    if args.receipt:
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        args.receipt.write_text(payload, encoding='utf-8')
    else:
        print(payload, end='')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
