"""Tests for slimcv.fft and ND convolution extensions (WP A.1)."""
import numpy as np
import pytest
import slimcv

scipy_fft = pytest.importorskip("scipy.fft")
scipy_signal = pytest.importorskip("scipy.signal")
scipy_ndimage = pytest.importorskip("scipy.ndimage")


def test_next_fast_len():
    for n in (1, 7, 13, 17, 97, 513):
        assert slimcv.fft.next_fast_len(n, real=True) == scipy_fft.next_fast_len(n, real=True)
        assert slimcv.fft.next_fast_len(n, real=False) == scipy_fft.next_fast_len(n, real=False)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("norm", ["backward", "ortho", "forward"])
def test_fftn_ifftn(dtype, norm):
    rng = np.random.default_rng(42)
    x = (rng.normal(size=(8, 10, 5)) + 1j * rng.normal(size=(8, 10, 5))).astype(
        np.complex64 if dtype == np.float32 else np.complex128
    )
    tol = 1e-4 if dtype == np.float32 else 1e-11
    y = slimcv.fft.fftn(x, axes=(0, 2), norm=norm)
    ref = scipy_fft.fftn(x, axes=(0, 2), norm=norm)
    np.testing.assert_allclose(y, ref, rtol=tol, atol=tol)
    x_rec = slimcv.fft.ifftn(y, axes=(0, 2), norm=norm)
    np.testing.assert_allclose(x_rec, x, rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("norm", ["backward", "ortho", "forward"])
def test_rfftn_irfftn(dtype, norm):
    rng = np.random.default_rng(7)
    x = rng.normal(size=(6, 9, 7)).astype(dtype)
    tol = 1e-4 if dtype == np.float32 else 1e-11
    y = slimcv.fft.rfftn(x, norm=norm)
    ref = scipy_fft.rfftn(x, norm=norm)
    np.testing.assert_allclose(y, ref, rtol=tol, atol=tol)
    x_rec = slimcv.fft.irfftn(y, s=x.shape, norm=norm)
    np.testing.assert_allclose(x_rec, x, rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("s,axes,norm", [
    ((2,), (-1,), "backward"),     # crop every row, keeping its original stride
    ((11,), None, "ortho"),        # zero-pad just the trailing axis
    ((6, 5), None, "forward"),     # pad one axis and crop another
    ((2, 9), (-1, 0), "ortho"),   # packed axis first in memory, middle batch axis
    ((7, 3), (2, 0), "backward"),
    ((5,), (0,), "forward"),      # odd real length, unchanged spectrum
    ((1,), (1,), "backward"),
])
def test_irfftn_resize(dtype, s, axes, norm):
    rng = np.random.default_rng(861)
    x = (rng.normal(size=(3, 4, 5)) + 1j * rng.normal(size=(3, 4, 5))).astype(dtype)
    expected = scipy_fft.irfftn(x, s=s, axes=axes, norm=norm)
    actual = slimcv.fft.irfftn(x, s=s, axes=axes, norm=norm)
    assert actual.dtype == expected.dtype
    tol = 1e-5 if dtype == np.complex64 else 1e-11
    np.testing.assert_allclose(actual, expected, rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("rows,cols,bins,step,norm", [
    (8, 15, 9, 1, "ortho"),
    (8, 16, 9, 1, "forward"),
    (8, 19, 9, -1, "backward"),
    (15, 17, 9, 1, "ortho"),       # partial row and frequency tiles
    (19, 18, 10, 1, "forward"),    # prime columns, real Nyquist
    (61, 67, 34, 1, "ortho"),      # both axes prime, tails on both axes
    (15, 22, 11, -1, "backward"),  # composite lengths, padded Nyquist
])
def test_irfftn_batched_planes(dtype, rows, cols, bins, step, norm):
    # Arbitrary complex boundary bins exercise both the real DC slot and the
    # odd/even distinction at the last bin. Crop, retain, or pad each row.
    rng = np.random.default_rng(812)
    shape = (2, 3, rows, bins)
    x = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(dtype)[..., ::step]
    before = x.copy()
    expected = scipy_fft.irfftn(x, s=(rows, cols), axes=(-2, -1), norm=norm)
    actual = slimcv.fft.irfftn(x, s=(rows, cols), axes=(-2, -1), norm=norm)
    np.testing.assert_array_equal(x, before)
    tol = 1e-5 if dtype == np.complex64 else 1e-11
    np.testing.assert_allclose(actual, expected, rtol=tol, atol=tol)


@pytest.mark.parametrize("s,axes", [
    ((), None), ((1, 2, 3), None), ((3,), (0, 1)), ((0,), None), ((-2,), None),
    ((np.iinfo(np.intp).max,), None),
])
def test_irfftn_invalid_shape(s, axes):
    with pytest.raises(ValueError):
        slimcv.fft.irfftn(np.ones((2, 3), dtype=np.complex128), s=s, axes=axes)


@pytest.mark.parametrize("dct_type", [1, 2, 3, 4])
@pytest.mark.parametrize("norm", ["backward", "ortho", "forward"])
def test_dctn_dstn_types(dct_type, norm):
    rng = np.random.default_rng(123)
    x = rng.normal(size=(6, 8))
    y_c = slimcv.fft.dctn(x, type=dct_type, norm=norm)
    ref_c = scipy_fft.dctn(x, type=dct_type, norm=norm)
    np.testing.assert_allclose(y_c, ref_c, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(slimcv.fft.idctn(y_c, type=dct_type, norm=norm), x, rtol=1e-11, atol=1e-11)

    y_s = slimcv.fft.dstn(x, type=dct_type, norm=norm)
    ref_s = scipy_fft.dstn(x, type=dct_type, norm=norm)
    np.testing.assert_allclose(y_s, ref_s, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(slimcv.fft.idstn(y_s, type=dct_type, norm=norm), x, rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("mode", ["full", "same", "valid"])
def test_fftconvolve_oaconvolve(mode):
    rng = np.random.default_rng(99)
    a = rng.normal(size=(75, 63))
    k = rng.normal(size=(7, 9))
    ref = scipy_signal.fftconvolve(a, k, mode=mode)
    np.testing.assert_allclose(slimcv.filters.fftconvolve(a, k, mode=mode), ref, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(slimcv.filters.oaconvolve(a, k, mode=mode), ref, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("border", ["reflect", "constant", "nearest", "mirror", "wrap"])
def test_nd_convolve_correlate(border):
    rng = np.random.default_rng(55)
    a = rng.normal(size=(19, 23))
    k = rng.normal(size=(4, 5))
    np.testing.assert_allclose(
        slimcv.filters.convolve(a, k, mode=border, cval=0.25),
        scipy_ndimage.convolve(a, k, mode=border, cval=0.25),
        rtol=1e-11,
        atol=1e-11,
    )
    np.testing.assert_allclose(
        slimcv.filters.correlate(a, k, mode=border, cval=0.25),
        scipy_ndimage.correlate(a, k, mode=border, cval=0.25),
        rtol=1e-11,
        atol=1e-11,
    )
    a3 = rng.normal(size=(7, 8, 9))
    k3 = rng.normal(size=(3, 3, 3))
    np.testing.assert_allclose(
        slimcv.filters.convolve(a3, k3, mode=border, cval=0.5),
        scipy_ndimage.convolve(a3, k3, mode=border, cval=0.5),
        rtol=1e-11,
        atol=1e-11,
    )
