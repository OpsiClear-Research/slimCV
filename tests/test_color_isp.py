"""Tests for Extended Color Science & Camera ISP Pipeline on slimcv.color."""
import inspect
import time
import numpy as np
import pytest

import slimcv.color as color


def _make_bayer(rgb, pattern):
    h, w, _ = rgb.shape
    bayer = np.empty((h, w), dtype=rgb.dtype)
    origins = {
        "RGGB": (0, 0),
        "BGGR": (1, 1),
        "GRBG": (0, 1),
        "GBRG": (1, 0),
    }
    ry, rx = origins[pattern]
    for y in range(h):
        py = (y & 1) ^ ry
        for x in range(w):
            px = (x & 1) ^ rx
            c = 0 if (py == 0 and px == 0) else (2 if (py == 1 and px == 1) else 1)
            bayer[y, x] = rgb[y, x, c]
    return bayer


def test_color_isp_signatures():
    expected_params = {
        "demosaic_bayer": ("bayer", "pattern", "method"),
        "rgb2oklab": ("rgb",),
        "oklab2rgb": ("oklab",),
        "rgb2oklch": ("rgb",),
        "oklch2rgb": ("oklch",),
        "rgb2ictcp": ("rgb", "peak_nits"),
        "ictcp2rgb": ("ictcp", "peak_nits"),
        "white_balance": ("rgb", "method", "p"),
        "retinex_msrcr": ("rgb", "sigmas", "alpha", "beta", "gain", "offset"),
    }
    for name, params in expected_params.items():
        fn = getattr(color, name)
        sig = inspect.signature(fn)
        assert tuple(sig.parameters.keys()) == params


@pytest.mark.parametrize("pattern", ["RGGB", "BGGR", "GRBG", "GBRG"])
@pytest.mark.parametrize("method", ["malvar", "ahd"])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32, np.float64])
def test_demosaic_bayer_patterns_methods_dtypes(pattern, method, dtype):
    h, w = 36, 40
    yy, xx = np.mgrid[0:h, 0:w]
    gt = np.stack(
        [
            0.5 + 0.35 * np.sin(xx / 7.0 + yy / 11.0),
            0.5 + 0.35 * np.cos(xx / 9.0 - yy / 8.0),
            0.5 + 0.35 * np.sin(xx / 6.0 - yy / 10.0 + 0.8),
        ],
        axis=-1,
    )
    if dtype == np.uint8:
        gt_typed = np.round(gt * 255.0).astype(np.uint8)
        scale = 255.0
    elif dtype == np.uint16:
        gt_typed = np.round(gt * 65535.0).astype(np.uint16)
        scale = 65535.0
    else:
        gt_typed = gt.astype(dtype)
        scale = 1.0

    bayer = _make_bayer(gt_typed, pattern)
    out = color.demosaic_bayer(bayer, pattern=pattern, method=method)
    assert out.dtype == dtype
    assert out.shape == (h, w, 3)

    interior_out = out[4:-4, 4:-4].astype(np.float64) / scale
    interior_gt = gt_typed[4:-4, 4:-4].astype(np.float64) / scale
    mae = float(np.mean(np.abs(interior_out - interior_gt)))
    assert mae < 0.025


@pytest.mark.parametrize("shape", [(3,), (7, 3), (12, 16, 3), (2, 4, 5, 3)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_oklab_oklch_shapes_and_roundtrip(shape, dtype):
    rng = np.random.default_rng(42)
    rgb = rng.uniform(0.0, 1.0, size=shape).astype(dtype)
    tol = 1e-5 if dtype == np.float32 else 1e-12

    lab = color.rgb2oklab(rgb)
    assert lab.shape == shape and lab.dtype == dtype
    back = color.oklab2rgb(lab)
    assert back.shape == shape and back.dtype == dtype
    np.testing.assert_allclose(back, rgb, atol=tol, rtol=tol)

    lch = color.rgb2oklch(rgb)
    assert lch.shape == shape and lch.dtype == dtype
    assert np.all(lch[..., 1] >= 0.0)
    assert np.all((lch[..., 2] >= 0.0) & (lch[..., 2] < 2.0 * np.pi))
    back_lch = color.oklch2rgb(lch)
    assert back_lch.shape == shape and back_lch.dtype == dtype
    np.testing.assert_allclose(back_lch, rgb, atol=tol, rtol=tol)


def test_oklab_reference_and_unclipped_roundtrip():
    # White, Black, Primary Red
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    lab = color.rgb2oklab(pts)
    np.testing.assert_allclose(lab[0], [0.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(lab[1], [1.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(lab[2], [0.627955, 0.224863, 0.125846], atol=1e-4)

    # Out-of-gamut OKLab must roundtrip without [0, 1] RGB clipping
    oog = np.array([[0.55, 0.35, -0.35], [0.85, -0.25, 0.30]], dtype=np.float64)
    rgb_oog = color.oklab2rgb(oog)
    assert np.any(rgb_oog < 0.0) or np.any(rgb_oog > 1.0)
    np.testing.assert_allclose(color.rgb2oklab(rgb_oog), oog, atol=1e-11)

    # uint8 input produces float64
    u8 = np.array([[0, 128, 255]], dtype=np.uint8)
    lab_u8 = color.rgb2oklab(u8)
    assert lab_u8.dtype == np.float64
    np.testing.assert_allclose(lab_u8, color.rgb2oklab(u8.astype(np.float64) / 255.0), atol=1e-12)


@pytest.mark.parametrize("peak_nits", [100.0, 1000.0, 10000.0])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_ictcp_pq_roundtrip(peak_nits, dtype):
    rng = np.random.default_rng(7)
    rgb = rng.uniform(0.0, 1.0, size=(8, 10, 3)).astype(dtype)
    tol = 2e-5 if dtype == np.float32 else 1e-11

    ictcp = color.rgb2ictcp(rgb, peak_nits=peak_nits)
    assert ictcp.shape == rgb.shape and ictcp.dtype == dtype
    back = color.ictcp2rgb(ictcp, peak_nits=peak_nits)
    assert back.shape == rgb.shape and back.dtype == dtype
    np.testing.assert_allclose(back, rgb, atol=tol, rtol=tol)

    white = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    w_ictcp = color.rgb2ictcp(white, peak_nits=peak_nits)
    assert abs(w_ictcp[1]) < 1e-12 and abs(w_ictcp[2]) < 1e-12
    if peak_nits == 10000.0:
        assert abs(w_ictcp[0] - 1.0) < 1e-12
    elif peak_nits == 100.0:
        assert abs(w_ictcp[0] - 0.5080784215) < 1e-6


@pytest.mark.parametrize("method", ["gray_world", "shades_of_gray"])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32, np.float64])
def test_white_balance(method, dtype):
    rng = np.random.default_rng(11)
    gray = rng.uniform(0.15, 0.55, size=(24, 24, 1))
    biased = np.concatenate([gray * 1.4, gray * 1.0, gray * 0.6], axis=-1)
    if dtype == np.uint8:
        inp = np.round(biased * 255.0).astype(np.uint8)
        tol = 2.0
    elif dtype == np.uint16:
        inp = np.round(biased * 65535.0).astype(np.uint16)
        tol = 5.0
    else:
        inp = biased.astype(dtype)
        tol = 1e-5 if dtype == np.float32 else 1e-12

    out = color.white_balance(inp, method=method, p=6.0)
    assert out.dtype == dtype and out.shape == inp.shape
    out_f = out.astype(np.float64)
    np.testing.assert_allclose(out_f[..., 0], out_f[..., 1], atol=tol)
    np.testing.assert_allclose(out_f[..., 1], out_f[..., 2], atol=tol)

    # Minkowski p=1 matches Gray-World
    if dtype == np.float64 and method == "shades_of_gray":
        gw = color.white_balance(inp, method="gray_world")
        sog1 = color.white_balance(inp, method="shades_of_gray", p=1.0)
        np.testing.assert_allclose(sog1, gw, atol=1e-12)


def test_retinex_msrcr_enhancement_and_runtime():
    h, w = 96, 96
    yy, xx = np.mgrid[0:h, 0:w]
    tex = 0.5 + 0.35 * np.sin(xx / 4.0) * np.cos(yy / 5.0)
    illum = np.where(xx < w // 2, 0.1, 1.0)
    rgb = np.stack([tex * illum, 0.85 * tex * illum, 0.7 * tex * illum], axis=-1)

    out = color.retinex_msrcr(rgb, sigmas=(15.0, 80.0, 250.0), alpha=125.0, beta=46.0, gain=1.0, offset=0.0)
    assert out.dtype == np.float64 and out.shape == rgb.shape
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0
    # Shadow half should be significantly brightened compared to original ~0.04
    assert float(out[:, : w // 2].mean()) > 0.15

    # O(N) runtime invariance vs large sigma
    img_big = np.random.default_rng(3).random((256, 256, 3), dtype=np.float32)
    _ = color.retinex_msrcr(img_big, sigmas=(5.0,))
    t0 = time.perf_counter()
    _ = color.retinex_msrcr(img_big, sigmas=(5.0, 10.0, 15.0))
    t_small = time.perf_counter() - t0
    t1 = time.perf_counter()
    _ = color.retinex_msrcr(img_big, sigmas=(100.0, 200.0, 400.0))
    t_large = time.perf_counter() - t1
    assert t_large < max(t_small * 3.0, t_small + 0.05)


def test_color_isp_validation():
    with pytest.raises(ValueError):
        color.demosaic_bayer(np.zeros((8, 8), dtype=np.float64), pattern="INVALID")
    with pytest.raises(ValueError):
        color.demosaic_bayer(np.zeros((8, 8), dtype=np.float64), method="bilinear")
    with pytest.raises(ValueError):
        color.demosaic_bayer(np.zeros((8, 8, 3), dtype=np.float64))
    with pytest.raises(TypeError):
        color.demosaic_bayer(np.zeros((8, 8), dtype=np.int32))
    with pytest.raises(ValueError):
        color.rgb2oklab(np.zeros((8, 8, 4), dtype=np.float64))
    with pytest.raises(ValueError):
        color.rgb2ictcp(np.zeros((8, 8, 3), dtype=np.float64), peak_nits=0.0)
    with pytest.raises(ValueError):
        color.white_balance(np.zeros((8, 8, 3), dtype=np.float64), method="invalid")
    with pytest.raises(ValueError):
        color.white_balance(np.zeros((8, 8, 3), dtype=np.float64), method="shades_of_gray", p=-1.0)
    with pytest.raises(ValueError):
        color.retinex_msrcr(np.zeros((8, 8, 3), dtype=np.float64), sigmas=())
    with pytest.raises(ValueError):
        color.retinex_msrcr(np.zeros((8, 8, 3), dtype=np.float64), sigmas=(-1.0,))
