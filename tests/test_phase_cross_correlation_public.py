"""Periodic, subpixel, masked and real-space translation registration."""
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
import slimcv as xx

try:
    from skimage.registration import phase_cross_correlation as reference
except ModuleNotFoundError:
    reference = None

public = xx.registration.phase_cross_correlation


def fourier_shift(spectrum, offset):
    phase = np.zeros(spectrum.shape)
    for axis, step in enumerate(offset):
        shape = [1] * spectrum.ndim
        shape[axis] = -1
        phase += step * np.fft.fftfreq(spectrum.shape[axis]).reshape(shape)
    return (spectrum * np.exp(-2j * np.pi * phase)).astype(spectrum.dtype)


def check(left, right, **options):
    saved = left.copy(), right.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        actual = public(left, right, **options)
        assert isinstance(actual, tuple) and len(actual) == 3
        assert actual[0].shape == (left.ndim,) and actual[0].flags.writeable
        if reference:
            expected = reference(left, right, **options)
            assert actual[0].dtype == expected[0].dtype
            assert tuple(map(type, actual[1:])) == tuple(map(type, expected[1:]))
            assert_array_equal(actual[0], expected[0])
            tol = 8e-4 if expected[0].dtype == np.float32 else 8e-8
            assert_allclose(actual[1:], expected[1:], atol=tol, rtol=tol, equal_nan=True)
    assert_array_equal(left, saved[0])
    assert_array_equal(right, saved[1])
    return actual


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("factor", [1, 8, 32])
@pytest.mark.parametrize("normalization", ["phase", None])
@pytest.mark.parametrize("fourier", [False, True])
def test_phase_cross_correlation_hot_swap(dtype, factor, normalization, fourier):
    rng = np.random.default_rng(37281)
    left = rng.normal(size=(29, 37)).astype(dtype)
    if fourier:
        left = np.fft.fftn(left).astype(np.complex64 if dtype == np.float32 else np.complex128)
        offset = (4.375, -8.25) if factor > 1 else (4, -8)
        right = (fourier_shift(left, offset) * np.exp(0.3j)).astype(left.dtype)
    else:
        offset = (4, -8)
        right = np.roll(left, offset, axis=(0, 1)) + rng.normal(scale=0.08, size=left.shape).astype(dtype)
    result = check(left, right, space="FoUrIeR" if fourier else "rEal", upsample_factor=factor, normalization=normalization)
    assert_allclose(result[0], -np.array(offset), atol=1.0 / factor, rtol=0)
    assert np.isfinite(result[1:]).all()


@pytest.mark.parametrize("shape, displacement", [((1, 31), (0, 8)), ((8, 1), (4, 0)), ((1, 1), (0, 0))])
@pytest.mark.parametrize("factor", [1, 8])
def test_length_one_and_midpoint(shape, displacement, factor):
    left = (np.arange(np.prod(shape), dtype=np.float64) + 10).reshape(shape)
    right = np.roll(left, displacement, axis=(0, 1))
    shift, _, _ = check(left, right, upsample_factor=factor)
    assert_array_equal(np.roll(right, shift.astype(int), axis=(0, 1)), left)


@pytest.mark.parametrize("domain", ["masks", "disambiguate", "noncontiguous", "swapped", "mixed", "rank",
                                     "volume", "factor", "zero", "complex-real", "read-only",
                                     "bool", "uint16", "float16", "int32"])
def test_public_input_domains(domain):
    rng = np.random.default_rng(291)
    left = rng.normal(size=(18, 20))
    if domain == "volume":
        left = rng.normal(size=(9, 12, 15))
    if domain == "rank":
        left = left[0]
    if domain in ("bool", "uint16", "float16", "int32"):
        left = (left > 0 if domain == "bool" else left * 13 + 50).astype(domain)
    axes = tuple(range(left.ndim))
    offset = (2, -5, 3)[:left.ndim]
    right = np.roll(left, offset, axis=axes)
    options = {}
    if domain == "masks":
        mask = np.ones_like(left, dtype=bool)
        mask[:2] = False
        options["reference_mask"] = mask
    elif domain == "disambiguate":
        options["disambiguate"] = True
    elif domain == "noncontiguous":
        left, right = left.T, right.T
        offset = offset[::-1]
    elif domain == "swapped":
        left = left.astype(left.dtype.newbyteorder("S"))
    elif domain == "mixed":
        right = right.astype(np.float32)
    elif domain == "factor":
        options["upsample_factor"] = 33
    elif domain == "zero":
        left = np.zeros_like(left)
    elif domain == "complex-real":
        left, right = left.astype(np.complex128), right.astype(np.complex128)
    elif domain == "read-only":
        left.flags.writeable = False
    shift, error, _ = check(left, right, **options)
    if domain == "zero":
        assert np.isnan(error)
    else:
        assert_array_equal((shift + offset) % left.shape, np.zeros(left.ndim))


def test_registration_rejects_unbounded_storage():
    allocation = np.zeros(1, dtype=np.float32)
    invalid = np.lib.stride_tricks.as_strided(allocation, shape=(3, 3), strides=(12, 4))
    with pytest.raises(ValueError, match="storage"):
        public(invalid, np.ones((3, 3), dtype=np.float32))


@pytest.mark.parametrize("options", [dict(space="unknown"), dict(normalization="other"), dict(upsample_factor=0)])
def test_invalid_options(options):
    with pytest.raises(ValueError):
        public(np.ones((3, 4)), np.ones((3, 4)), **options)


def test_phase_cross_correlation_worker_parity():
    left = np.random.default_rng(299).normal(size=(527, 535)).astype(np.float32)
    right = np.roll(left, (7, -12), axis=(0, 1))
    previous = xx.get_num_threads()
    try:
        xx.set_num_threads(1)
        serial = check(left, right)
        assert_array_equal(serial[0], [-7, 12])
        xx.set_num_threads(4)
        parallel = public(left, right)
        for a, b in zip(serial, parallel):
            assert_array_equal(a, b)
    finally:
        xx.set_num_threads(previous)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_phase_cross_correlation_fractional_real(dtype):
    left = np.random.default_rng(300).normal(size=(35, 39)).astype(dtype)
    right = np.fft.ifftn(fourier_shift(np.fft.fftn(left), (3.25, -5.375))).real.astype(dtype)
    shift, _, _ = check(left, right, upsample_factor=16)
    assert_array_equal(shift, [-3.25, 5.375])


def test_masked_different_extents():
    image = np.random.default_rng(42).normal(size=(19, 23))
    moving = image[3:15, 2:16]
    result = check(image, moving, reference_mask=np.ones_like(image, bool), moving_mask=np.ones_like(moving, bool))
    # Masked registration measures translation between the two image centers.
    assert_allclose(result[0], [3, 2] + (np.array(moving.shape) - image.shape) / 2)
    assert np.isnan(result[1:]).all()


def test_disambiguate_fractional_shift():
    left = np.random.default_rng(300).normal(size=(35, 39))
    displacement = np.array([3.25, -5.375])
    right = np.fft.ifftn(fourier_shift(np.fft.fftn(left), displacement)).real
    shift, _, _ = check(left, right, upsample_factor=16, disambiguate=True)
    assert_array_equal((shift + displacement) % left.shape, [0, 0])
