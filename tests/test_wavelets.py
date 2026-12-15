import importlib.util
import numpy as np
import pytest

import slimcv
from slimcv import fft as wfft

_HAS_PYWT = importlib.util.find_spec("pywt") is not None

ALL_WAVELETS = (
    "haar",
    *(f"db{i}" for i in range(1, 11)),
    *(f"sym{i}" for i in range(2, 9)),
    *(f"coif{i}" for i in range(1, 6)),
    "bior2.2", "bior5.3", "bior4.4", "bior9.7",
    "rbio2.2", "rbio5.3", "rbio4.4", "rbio9.7",
)

ALL_MODES = ("symmetric", "reflect", "zero", "constant", "periodic", "periodization")


def test_wavelets_exported_on_fft():
    for name in ("dwt", "idwt", "wavedec", "waverec", "swt"):
        assert hasattr(wfft, name)
        assert name in wfft.__all__


@pytest.mark.parametrize("wavelet", ALL_WAVELETS)
@pytest.mark.parametrize("mode", ALL_MODES)
def test_dwt_idwt_1d_perfect_reconstruction(wavelet, mode):
    rng = np.random.default_rng(1001)
    for n in (16, 33, 64):
        x = rng.normal(size=n).astype(np.float64)
        cA, cD = wfft.dwt(x, wavelet=wavelet, mode=mode)
        rec = wfft.idwt((cA, cD), wavelet=wavelet, mode=mode)
        assert rec.dtype == np.float64
        np.testing.assert_allclose(rec[:n], x, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("wavelet", ALL_WAVELETS)
def test_dwt_idwt_2d_and_3d_perfect_reconstruction(wavelet):
    rng = np.random.default_rng(2002)
    x2 = rng.normal(size=(32, 40)).astype(np.float64)
    cA, (cH, cV, cD) = wfft.dwt(x2, wavelet=wavelet)
    assert cA.shape == cD.shape or wavelet.startswith(("bior", "rbio"))
    rec2 = wfft.idwt((cA, (cH, cV, cD)), wavelet=wavelet)
    assert rec2.shape == x2.shape
    np.testing.assert_allclose(rec2, x2, rtol=1e-12, atol=1e-12)

    x3 = rng.normal(size=(12, 14, 16)).astype(np.float64)
    bands = wfft.dwt(x3, wavelet=wavelet)
    assert isinstance(bands, dict)
    assert len(bands) == 8
    rec3 = wfft.idwt(bands, wavelet=wavelet)
    assert rec3.shape == x3.shape
    np.testing.assert_allclose(rec3, x3, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("wavelet", ("haar", "db4", "sym4", "coif2", "bior5.3", "bior9.7"))
def test_dwt_idwt_float32(wavelet):
    rng = np.random.default_rng(3003)
    x = rng.normal(size=(48, 56)).astype(np.float32)
    coeffs = wfft.dwt(x, wavelet=wavelet)
    rec = wfft.idwt(coeffs, wavelet=wavelet)
    assert rec.dtype == np.float32
    assert rec.shape == x.shape
    np.testing.assert_allclose(rec, x, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("wavelet", ("bior2.2", "bior5.3", "rbio2.2", "rbio5.3"))
@pytest.mark.parametrize("shape", ((63,), (31, 45), (9, 11, 13)))
def test_int16_cdf53_lossless_bit_exact(wavelet, shape):
    rng = np.random.default_rng(4004)
    x = rng.integers(-32768, 32768, size=shape, dtype=np.int16)
    x.flat[0] = -32768
    x.flat[-1] = 32767

    coeffs = wfft.dwt(x, wavelet=wavelet)
    rec = wfft.idwt(coeffs, wavelet=wavelet)
    assert rec.shape == x.shape
    assert np.issubdtype(rec.dtype, np.integer)
    np.testing.assert_array_equal(rec, x.astype(rec.dtype))

    # Multi-level integer CDF 5/3 lossless roundtrip
    dec = wfft.wavedec(x, wavelet=wavelet, level=2)
    rec_ml = wfft.waverec(dec, wavelet=wavelet)
    assert rec_ml.shape == x.shape
    np.testing.assert_array_equal(rec_ml, x.astype(rec_ml.dtype))


@pytest.mark.parametrize("wavelet", ALL_WAVELETS)
def test_wavedec_waverec_1d_2d_3d(wavelet):
    rng = np.random.default_rng(5005)
    x1 = rng.normal(size=100)
    c1 = wfft.wavedec(x1, wavelet=wavelet)
    r1 = wfft.waverec(c1, wavelet=wavelet)
    np.testing.assert_allclose(r1[:100], x1, rtol=1e-12, atol=1e-12)

    x2 = rng.normal(size=(44, 52))
    c2 = wfft.wavedec(x2, wavelet=wavelet, level=2)
    assert len(c2) == 3
    r2 = wfft.waverec(c2, wavelet=wavelet)
    assert r2.shape == x2.shape
    np.testing.assert_allclose(r2, x2, rtol=1e-12, atol=1e-12)

    x3 = rng.normal(size=(16, 18, 20))
    c3 = wfft.wavedec(x3, wavelet=wavelet, level=1)
    assert len(c3) == 2 and isinstance(c3[1], dict) and len(c3[1]) == 7
    r3 = wfft.waverec(c3, wavelet=wavelet)
    assert r3.shape == x3.shape
    np.testing.assert_allclose(r3, x3, rtol=1e-12, atol=1e-12)


def test_partial_axes_and_none_subbands():
    rng = np.random.default_rng(6006)
    x = rng.normal(size=(8, 16, 20))
    cA, cD = wfft.dwt(x, wavelet="db4", axes=(1,))
    assert cA.shape[0] == 8 and cA.shape[2] == 20
    rec = wfft.idwt((cA, cD), wavelet="db4", axes=(1,))
    assert rec.shape == x.shape
    np.testing.assert_allclose(rec, x, rtol=1e-12, atol=1e-12)

    cA2, (cH2, cV2, cD2) = wfft.dwt(x, wavelet="bior5.3", axes=(-2, -1))
    rec2 = wfft.idwt((cA2, (cH2, cV2, cD2)), wavelet="bior5.3", axes=(-2, -1))
    assert rec2.shape == x.shape
    np.testing.assert_allclose(rec2, x, rtol=1e-12, atol=1e-12)

    # Zero-subband reconstruction via None
    zero_det = wfft.idwt((cA, None), wavelet="db4", axes=(1,))
    np.testing.assert_allclose(zero_det, wfft.idwt((cA, np.zeros_like(cD)), wavelet="db4", axes=(1,)))


@pytest.mark.parametrize("wavelet", ("haar", "db2", "db4", "sym4", "coif2"))
def test_swt_1d_and_2d(wavelet):
    rng = np.random.default_rng(7007)
    x1 = rng.normal(size=64)
    s1 = wfft.swt(x1, wavelet=wavelet, level=3, start_level=0)
    assert len(s1) == 3
    for cA, cD in s1:
        assert cA.shape == x1.shape and cD.shape == x1.shape

    # Shift equivariance & energy invariance of SWT
    x1_shifted = np.roll(x1, 1)
    s1_shifted = wfft.swt(x1_shifted, wavelet=wavelet, level=2)
    np.testing.assert_allclose(s1_shifted[0][1], np.roll(s1[1][1], 1), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.sum(s1[1][1] ** 2), np.sum(s1_shifted[0][1] ** 2), rtol=1e-12)

    x2 = rng.normal(size=(32, 32))
    s2 = wfft.swt(x2, wavelet=wavelet, level=2)
    assert len(s2) == 2
    for cA, (cH, cV, cD) in s2:
        assert cA.shape == x2.shape and cH.shape == x2.shape and cV.shape == x2.shape and cD.shape == x2.shape


@pytest.mark.skipif(not _HAS_PYWT, reason="PyWavelets not installed")
@pytest.mark.parametrize("wavelet", ("haar", "db2", "db4", "sym4", "coif2"))
@pytest.mark.parametrize("mode", ("symmetric", "reflect", "zero", "constant", "periodic", "periodization"))
def test_pywt_parity_when_available(wavelet, mode):
    import pywt
    rng = np.random.default_rng(8008)
    x1 = rng.normal(size=57)
    cA, cD = wfft.dwt(x1, wavelet=wavelet, mode=mode)
    pA, pD = pywt.dwt(x1, wavelet=wavelet, mode=mode)
    np.testing.assert_allclose(cA, pA, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cD, pD, rtol=1e-12, atol=1e-12)

    x2 = rng.normal(size=(32, 40))
    s_c = wfft.swt(x2, wavelet=wavelet, level=2)
    s_p = pywt.swt2(x2, wavelet=wavelet, level=2)
    for (a1, (h1, v1, d1)), (a2, (h2, v2, d2)) in zip(s_c, s_p):
        np.testing.assert_allclose(a1, a2, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(h1, h2, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(v1, v2, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(d1, d2, rtol=1e-11, atol=1e-11)


def test_thread_determinism_and_validation():
    rng = np.random.default_rng(9009)
    x = rng.normal(size=(64, 64))
    saved = slimcv.get_num_threads()
    try:
        slimcv.set_num_threads(1)
        ref = wfft.wavedec(x, wavelet="db4", level=2)
        slimcv.set_num_threads(4)
        par = wfft.wavedec(x, wavelet="db4", level=2)
        np.testing.assert_array_equal(ref[0], par[0])
        for b1, b2 in zip(ref[1], par[1]):
            np.testing.assert_array_equal(b1, b2)
    finally:
        slimcv.set_num_threads(saved)

    with pytest.raises(ValueError):
        wfft.dwt(x, wavelet="nonexistent_wavelet")
    with pytest.raises(ValueError):
        wfft.dwt(x, mode="nonexistent_mode")
    with pytest.raises(ValueError):
        wfft.dwt(x, axes=(0, 0))
    with pytest.raises(ValueError):
        wfft.swt(np.zeros((8, 8, 8)), level=1)
