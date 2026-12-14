"""Deterministic mask inputs and offline byte-for-byte receipt validation.

Reconstruct expected outputs from the trusted case list, never from a supplied
reference digest, a host implementation, or receipt-controlled dimensions.
"""
from __future__ import annotations

from array import array
from hashlib import sha256
import math
import struct
from typing import NamedTuple

if __package__:
    from .pipeline_evidence import (
        _check_finite, _require, _successful, valid_schedule, validate_dispatch, validate_environment,
    )
else:
    from pipeline_evidence import (
        _check_finite, _require, _successful, valid_schedule, validate_dispatch, validate_environment,
    )


SOURCES = ('src/pipeline_dense.hpp', 'src/pipeline_vector.cpp', 'src/pipeline_image.cpp', 'src/pipeline_gpu.cpp')


class Case(NamedTuple):
    name: str
    shape: tuple[int, ...]
    dtype: str
    operation: str
    threshold: float | None = None
    prefix: bool = False
    suffix: bool = False


CASES = (
    Case('byte', (257,), 'uint8', 'byte', 0.),
    Case('byte_prefix', (9, 31), 'uint8', 'byte', 127.5, prefix=True),
    Case('byte_suffix', (17, 257), 'uint8', 'byte', 254.75, suffix=True),
    Case('byte_both', (2, 3, 5, 33), 'uint8', 'byte', 127., prefix=True, suffix=True),
    Case('raw_boolean', (3, 5, 17), 'bool', 'invert'),
    Case('ordered_double', (13, 33), 'float64', 'clamp', 0.),
    Case('rounded_single', (31,), 'float64', 'float32', math.nextafter(.5, 0.)),
    Case('singleton_column', (11, 1), 'float32', 'sobel', .25),
    Case('tile_left', (9, 31), 'float32', 'prewitt', .25),
    Case('tile_exact', (8, 32), 'float32', 'scharr', .25),
    Case('tile_right', (17, 33), 'float32', 'sobel', .25),
    Case('tile_partial', (9, 65), 'float32', 'scharr', .25),
)


def samples(case):
    n = math.prod(case.shape)
    if case.operation == 'byte':
        # An odd step visits every byte within each 256-pixel block.
        return bytes((73*i + 7) & 255 for i in range(n))
    if case.operation == 'invert':
        raw = b'\x00\x02\x01\x80\xff\x00\x55'
        return bytes(raw[i % len(raw)] for i in range(n))
    if case.dtype == 'float64':
        values = (-math.inf, -1., -0., 0., math.ulp(0.), .5 - 2.**-25, .5 - 2.**-28,
                  math.nextafter(.5, 0.), .5, math.nextafter(.5, 1.), 1., 2., math.inf, math.nan)
        return array('d', (values[i % len(values)] for i in range(n)))
    return array('f', (((37*i) ^ (11*(i//3))) % 7 - 3 for i in range(n)))


def _gradient(case, data):
    # After the clamp every sample is exactly zero or one. Evaluate integer
    # numerators at repeated-edge borders and square the strict comparison;
    # no floating sqrt or SlimCV gradient is used as the oracle. The only
    # possible tie at 1/4 is |dx|=|dy|=1/4, exact also after normalization.
    outer, center = {'sobel': (1, 2), 'prewitt': (1, 1), 'scharr': (3, 10)}[case.operation]
    limit = 2 * (case.threshold * (2*outer + center))**2
    h, w = case.shape
    clipped = bytes(x > 0 for x in data)
    for y in range(h):
        top, middle, bottom = max(0, y-1)*w, y*w, min(h-1, y+1)*w
        for x in range(w):
            left, right = max(0, x-1), min(w-1, x+1)
            tl, tr = clipped[top+left], clipped[top+right]
            bl, br = clipped[bottom+left], clipped[bottom+right]
            dx = outer*(tr-tl + br-bl) + center*(clipped[middle+right] - clipped[middle+left])
            dy = outer*(bl-tl + br-tr) + center*(clipped[bottom+x] - clipped[top+x])
            yield dx*dx + dy*dy > limit


def reference(case, data):
    if case.operation == 'byte':
        return bytes(((255-x if case.prefix else x) > case.threshold) != case.suffix for x in data)
    if case.operation == 'invert':
        return bytes(x == 0 for x in data)
    if case.operation == 'clamp':
        return bytes((0. if x < 0 else 1. if x > 1 else x) > case.threshold for x in data)
    if case.operation == 'float32':
        single = struct.Struct('f')
        return bytes(single.unpack(single.pack(x))[0] > case.threshold for x in data)
    return bytes(_gradient(case, data))


def validate_evidence(receipt, *, require_cuda=False, check_fingerprint=False):
    _successful(receipt, 'receipt')
    _require(type(receipt.get('schema_version')) is int and receipt['schema_version'] == 1 and
             receipt.get('kind') == 'masks', 'expected mask evidence version 1')
    _check_finite(receipt)
    backend = receipt.get('backend')
    _require(backend in ('cpu', 'cuda'), 'invalid mask backend')
    _require(not require_cuda or backend == 'cuda', 'CUDA evidence required')
    rows = receipt.get('rows')
    _require(isinstance(rows, list) and len(rows) == len(CASES), 'missing or extra mask cases')
    remaining = {case.name: case for case in CASES}
    simds = set()
    for row in rows:
        _successful(row, 'mask row')
        name = row.get('case')
        _require(isinstance(name, str) and name in remaining, 'unknown or duplicate mask case')
        case = remaining.pop(name)
        shape = row.get('shape')
        _require(isinstance(shape, list) and all(type(n) is int for n in shape) and tuple(shape) == case.shape
                 and row.get('dtype') == case.dtype and row.get('bitwise') is True and row.get('canaries') is True,
                 f'{name}: missing bitwise execution or invalid layout')
        validate_dispatch(row, backend, name, simds)
        _require(valid_schedule(row.get('explain'), row) and valid_schedule(row.get('into_explain'), row),
                 f'{name}: execution contradicts schedule')
        expected = reference(case, samples(case))
        digest = sha256(expected).hexdigest()
        wanted = {'run': digest, 'run_into': digest}
        if backend == 'cuda':
            wanted['run_device'] = digest
            wanted['resident_invert'] = sha256(bytes(x ^ 1 for x in expected)).hexdigest()
        _require(row.get('sha256') == wanted, f'{name}: missing or incorrect mask output digest')
    validate_environment(receipt.get('environment'), backend, sorted(simds), SOURCES,
                         check_fingerprint=check_fingerprint)
