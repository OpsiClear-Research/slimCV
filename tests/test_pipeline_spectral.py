import ctypes
import math
import platform
import re
import sys

import numpy as np
import pytest

import slimcv as cv


def _resources(plan):
    report = plan.explain()
    match = re.search(r"resources hits=(\d+) misses=(\d+) retained_bytes=(\d+)", report)
    assert match, report
    return tuple(map(int, match.groups()))


def _exact(actual, expected):
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape and actual.strides == expected.strides
    assert actual.flags.owndata == expected.flags.owndata
    assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize("shape,dtype,channel,order,pad", [
    ((25,), np.float32, None, 1, 0),
    ((7, 9), np.float64, None, 2.5, 0),
    ((2, 3, 5, 6), np.complex64, 1, 3, 1),
    ((7, 9, 3), np.float32, -1, 4, 1),
    ((2, 5, 9), np.complex128, 0, 7, 0),
])
def test_butterworth_reuses_gains_not_spectrum_or_output(shape, dtype, channel, order, pad):
    image = np.arange(math.prod(shape), dtype=np.float64).reshape(shape).astype(dtype)
    if np.iscomplexobj(image):
        image.imag = image.real * -0.125
    options = dict(cutoff_frequency_ratio=0.2, order=order, channel_axis=channel,
                   squared_butterworth=False, npad=pad)
    p = cv.Pipeline()
    plan = p.compile(p.call(cv.filters.butterworth, p.input(), **options))
    expected = cv.filters.butterworth(image, **options)
    first = plan.run(image)
    _exact(first, expected)
    hits, misses, retained = _resources(plan)
    assert (hits, misses) == (0, 1) and retained > 0

    image.flat[0] += 13.25
    fresh = cv.filters.butterworth(image, **options)
    second = plan.run(image)
    _exact(second, fresh)
    assert not np.shares_memory(image, second) and not np.shares_memory(first, second)
    _exact(first, expected)
    assert _resources(plan) == (1, 1, retained)


def test_butterworth_keys_exact_parameters_packed_geometry_and_precision():
    p = cv.Pipeline()
    x, ratio, high, order, channel, squared, pad = (p.input() for _ in range(7))
    plan = p.compile(p.call(cv.filters.butterworth, x, ratio, high, order, channel,
                            squared_butterworth=squared, npad=pad))
    image = np.arange(192, dtype=np.float64).reshape(4, 6, 8)
    cases = [
        (image, 0.2, True, 2, 0, True, 0),
        (image, math.nextafter(0.2, 1), True, 2, 0, True, 0),
        (image, 0.2, False, 2, 0, True, 0),
        (image, 0.2, True, math.nextafter(2, 3), 0, True, 0),
        (image, 0.2, True, 2, 1, True, 0),
        (image, 0.2, True, 2, 0, False, 0),
        (image[1:-1, 1:-1, 1:-1], 0.2, True, 2, 0, True, 1),
        (image[..., ::-1], 0.2, True, 2, 0, True, 0),
        (image.astype(np.float32), 0.2, True, 2, 0, True, 0),
        # Both an odd-length real FFT and a full complex FFT can have the
        # same packed shape (4, 6, 5) as the first call.
        (np.pad(image, ((0, 0), (0, 0), (0, 1))), 0.2, True, 2, 0, True, 0),
        (image[..., :5].astype(np.complex128), 0.2, True, 2, 0, True, 0),
    ]
    for data, cutoff, high_pass, degree, axis, square, padding in cases:
        expected = cv.filters.butterworth(data, cutoff, high_pass, degree, axis,
                                          squared_butterworth=square, npad=padding)
        for equivalent_axis in (axis, axis - data.ndim):
            _exact(plan.run(data, cutoff, high_pass, degree, equivalent_axis, square, padding), expected)
    assert _resources(plan)[:2] == (len(cases), len(cases))


def test_butterworth_keeps_scalar_conversion_errors_and_fallback_live():
    seen = []

    class Cutoff:
        def __float__(self):
            seen.append(self.value)
            return self.value

    image = np.arange(35, dtype=np.float32).reshape(5, 7)
    p = cv.Pipeline()
    source, ratio, order = p.input(), p.input(), p.input()
    plan = p.compile(p.call(cv.filters.butterworth, source, ratio, order=order))
    cutoff = Cutoff()
    for value in (0.2, 0.2, 0.3):
        cutoff.value = value
        _exact(plan.run(image, cutoff, 2), cv.filters.butterworth(image, value, order=2))
    cutoff.value = -0.1
    with pytest.raises(ValueError, match="cutoff_frequency_ratio"):
        plan.run(image, cutoff, 2)
    assert seen == [0.2, 0.2, 0.3, -0.1]
    _exact(plan.run(image, 0.2, 0), cv.filters.butterworth(image, 0.2, order=0))
    assert _resources(plan)[:2] == (1, 2)


def test_butterworth_shares_gains_across_channels_but_not_compiled_plans():
    image = np.arange(32 * 17 * 64, dtype=np.float32).reshape(32, 17, 64)
    p = cv.Pipeline()
    filtered = p.call(cv.filters.butterworth, p.input(), 0.16, channel_axis=1)
    first, second = p.compile(filtered), p.compile(filtered)
    expected = cv.filters.butterworth(image, 0.16, channel_axis=1)
    _exact(first.run(image), expected)
    assert _resources(second) == (0, 0, 0)
    _exact(second.run(image), expected)
    hits, misses, retained = _resources(second)
    assert (hits, misses) == (0, 1)
    # A per-channel table would occupy over half the input size.
    assert 0 < retained < image.nbytes // 4


def test_large_butterworth_reuses_only_axis_terms():
    # The packed float64 mask alone would exceed 2 MiB.
    image = np.zeros((1024, 512), dtype=np.float64)
    p = cv.Pipeline()
    plan = p.compile(p.call(cv.filters.butterworth, p.input(), 0.18))
    previous = cv.get_num_threads()
    try:
        cv.set_num_threads(1)
        for row in (0, 301):
            image[row, 19] = 1
            _exact(plan.run(image), cv.filters.butterworth(image, 0.18))
        hits, misses, retained = _resources(plan)
        assert (hits, misses) == (1, 1) and 0 < retained < image.nbytes // 8
    finally:
        cv.set_num_threads(previous)


_linux_x86_fenv = pytest.mark.skipif(
    sys.platform != "linux" or platform.machine() != "x86_64",
    reason="fenv constants and exception flag storage are platform-specific",
)


@_linux_x86_fenv
@pytest.mark.parametrize("cutoff", [1e-200, 1e-125], ids=["axis-square", "gain-power"])
def test_warm_butterworth_preserves_overflow_from_frequency_math(cutoff):
    # The nonzero frequency overflows either when squared or when raised to
    # order two. The low-pass gain and both FFTs of zero are finite and exact.
    image = np.zeros(2, dtype=np.float64)
    options = dict(cutoff_frequency_ratio=cutoff, high_pass=False, order=2)
    p = cv.Pipeline()
    plan = p.compile(p.call(cv.filters.butterworth, p.input(), **options))
    libc = ctypes.CDLL(None)
    all_flags, overflow = 0x3D, 0x08
    saved = ctypes.c_uint()
    assert libc.fegetexceptflag(ctypes.byref(saved), all_flags) == 0
    try:
        assert libc.feclearexcept(all_flags) == 0
        expected = cv.filters.butterworth(image, **options)
        assert libc.fetestexcept(overflow) == overflow
        for _ in range(2):
            assert libc.feclearexcept(all_flags) == 0
            actual = plan.run(image)
            assert libc.fetestexcept(overflow) == overflow
            _exact(actual, expected)
        assert _resources(plan)[:2] == (1, 1)
    finally:
        assert libc.fesetexceptflag(ctypes.byref(saved), all_flags) == 0


@_linux_x86_fenv
def test_nondefault_rounding_bypasses_even_a_warm_butterworth_plan():
    image = np.arange(31, dtype=np.float64)
    p = cv.Pipeline()
    plan = p.compile(p.call(cv.filters.butterworth, p.input(), 0.19, order=1.75))
    _exact(plan.run(image), cv.filters.butterworth(image, 0.19, order=1.75))
    warm = _resources(plan)
    libc = ctypes.CDLL(None)
    previous = libc.fegetround()
    try:
        assert libc.fesetround(0x400) == 0  # FE_DOWNWARD on Linux x86-64
        expected = cv.filters.butterworth(image, 0.19, order=1.75)
        actual = plan.run(image)
    finally:
        assert libc.fesetround(previous) == 0
    _exact(actual, expected)
    assert _resources(plan) == warm
