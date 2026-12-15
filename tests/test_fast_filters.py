"""Tests for fast O(1) / O(N) filters: gaussian_iir, guided_filter, bilateral_grid, permutohedral_filter."""
import time
import numpy as np
import pytest
import scipy.ndimage as ndi

import slimcv.filters as flt


def _exact_bilateral(src, guide, sigma_spatial, sigma_range):
    h, w = src.shape[:2]
    src_3d = src[:, :, None] if src.ndim == 2 else src
    guide_3d = guide[:, :, None] if guide.ndim == 2 else guide
    out = np.zeros_like(src_3d, dtype=np.float64)
    rad = int(np.ceil(3.5 * sigma_spatial))
    inv_2s2 = 0.5 / (sigma_spatial * sigma_spatial)
    inv_2r2 = 0.5 / (sigma_range * sigma_range)
    for y in range(h):
        y0, y1 = max(0, y - rad), min(h, y + rad + 1)
        for x in range(w):
            x0, x1 = max(0, x - rad), min(w, x + rad + 1)
            yy, xx = np.mgrid[y0:y1, x0:x1]
            ds2 = ((yy - y) ** 2 + (xx - x) ** 2) * inv_2s2
            dg = guide_3d[y0:y1, x0:x1] - guide_3d[y, x]
            dr2 = np.sum(dg * dg, axis=2) * inv_2r2
            wt = np.exp(-ds2 - dr2)
            out[y, x] = np.sum(wt[:, :, None] * src_3d[y0:y1, x0:x1], axis=(0, 1)) / np.sum(wt)
    return out[:, :, 0] if src.ndim == 2 else out


@pytest.mark.parametrize("sigma", [5.0, 15.0, 50.0])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_gaussian_iir_yvv_accuracy(sigma, dtype):
    rng = np.random.default_rng(123)
    yy, xx = np.mgrid[0:256, 0:256]
    img = (np.sin(yy / 25.0) + np.cos(xx / 31.0) + 0.1 * rng.standard_normal((256, 256))).astype(dtype)

    out = flt.gaussian_iir(img, sigma=sigma, method="young_van_vliet")
    ref = ndi.gaussian_filter(img.astype(np.float64), sigma=sigma, mode="reflect")
    assert out.dtype == dtype
    assert out.shape == img.shape
    np.testing.assert_allclose(out, ref, atol=0.025, rtol=0.02)


@pytest.mark.parametrize("order", [0, 1, 2])
def test_gaussian_iir_deriche_orders(order):
    yy, xx = np.mgrid[0:192, 0:192]
    img = np.sin(yy / 20.0) * np.cos(xx / 23.0)
    sigma = 8.0

    out = flt.gaussian_iir(img, sigma=sigma, order=order, method="deriche")
    ref = ndi.gaussian_filter(img, sigma=sigma, order=order, mode="nearest")
    # Compare interior where boundary effects vanish.
    margin = 40
    interior_out = out[margin:-margin, margin:-margin]
    interior_ref = ref[margin:-margin, margin:-margin]
    scale = max(1e-6, float(np.max(np.abs(interior_ref))))
    assert np.max(np.abs(interior_out - interior_ref)) < 0.06 * scale


def test_gaussian_iir_channel_axis_uint8_and_out():
    rng = np.random.default_rng(7)
    rgb = rng.integers(0, 256, size=(64, 80, 3), dtype=np.uint8)
    out = flt.gaussian_iir(rgb, sigma=6.0, channel_axis=-1)
    assert out.dtype == np.uint8 and out.shape == rgb.shape

    # Zero sigma on all axes is exact identity and respects out buffer.
    buf = np.empty_like(rgb)
    ret = flt.gaussian_iir(rgb, sigma=(0.0, 0.0), channel_axis=-1, out=buf)
    assert ret is buf
    np.testing.assert_array_equal(buf, rgb)


def test_gaussian_iir_runtime_invariance():
    rng = np.random.default_rng(99)
    img = rng.random((512, 512), dtype=np.float32)

    # Warmup
    _ = flt.gaussian_iir(img, sigma=5.0)

    t0 = time.perf_counter()
    for _ in range(3):
        _ = flt.gaussian_iir(img, sigma=5.0)
    t_small = time.perf_counter() - t0

    t1 = time.perf_counter()
    for _ in range(3):
        _ = flt.gaussian_iir(img, sigma=100.0)
    t_large = time.perf_counter() - t1

    # Runtime for sigma=100 must remain O(1) comparable to sigma=5 (not 20x slower).
    assert t_large < max(t_small * 3.0, t_small + 0.05)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_guided_filter_1ch_3ch_and_fast_subsample(dtype):
    rng = np.random.default_rng(5)
    h, w = 96, 112
    guide = np.zeros((h, w), dtype=dtype)
    guide[:, w // 2 :] = 1.0
    src = (guide + 0.05 * rng.standard_normal((h, w))).astype(dtype)

    q_exact = flt.guided_filter(guide, src, radius=8, eps=1e-4)
    q_fast = flt.guided_filter(guide, src, radius=8, eps=1e-4, subsample=4)
    assert q_exact.dtype == dtype and q_exact.shape == src.shape
    assert q_fast.dtype == dtype and q_fast.shape == src.shape

    # Edge preservation across x = w // 2 and smoothing inside flat regions.
    assert float(q_exact[h // 2, w // 2] - q_exact[h // 2, w // 2 - 1]) > 0.85
    assert float(q_fast[h // 2, w // 2] - q_fast[h // 2, w // 2 - 1]) > 0.75
    assert float(np.std(q_exact[10:-10, 10 : w // 2 - 10])) < 0.02

    # 3-channel RGB color guidance.
    guide_rgb = np.stack([guide, 1.0 - guide, 0.5 * np.ones_like(guide)], axis=-1).astype(dtype)
    src_rgb = (guide_rgb + 0.04 * rng.standard_normal((h, w, 3))).astype(dtype)
    q_rgb = flt.guided_filter(guide_rgb, src_rgb, radius=5, eps=1e-4)
    assert q_rgb.dtype == dtype and q_rgb.shape == src_rgb.shape
    assert float(q_rgb[h // 2, w // 2, 0] - q_rgb[h // 2, w // 2 - 1, 0]) > 0.80


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_bilateral_grid_and_permutohedral_vs_exact_bilateral(dtype):
    rng = np.random.default_rng(17)
    h, w = 48, 48
    img = np.zeros((h, w), dtype=dtype)
    img[:, w // 2 :] = 1.0
    img = (img + 0.08 * rng.standard_normal((h, w))).astype(dtype)

    ss, sr = 4.0, 0.25
    exact = _exact_bilateral(img.astype(np.float64), img.astype(np.float64), ss, sr)

    grid = flt.bilateral_grid(img, sigma_spatial=ss, sigma_range=sr)
    assert grid.dtype == dtype and grid.shape == img.shape
    assert float(np.mean(np.abs(grid - exact))) < 0.02

    yy, xx = np.mgrid[0:h, 0:w]
    feats = np.stack([xx / ss, yy / ss, img / sr], axis=-1).astype(dtype)
    perm = flt.permutohedral_filter(feats, img)
    assert perm.dtype == dtype and perm.shape == img.shape
    assert float(np.mean(np.abs(perm - exact))) < 0.025


def test_permutohedral_5d_xy_rgb_joint_bilateral():
    rng = np.random.default_rng(21)
    h, w = 40, 40
    guide = np.zeros((h, w, 3), dtype=np.float64)
    guide[:, w // 2 :, 0] = 1.0
    guide[h // 2 :, :, 1] = 0.8
    guide[:, :, 2] = 0.3
    src = guide + 0.06 * rng.standard_normal((h, w, 3))

    ss, sr = 3.0, 0.25
    exact = _exact_bilateral(src, guide, ss, sr)

    yy, xx = np.mgrid[0:h, 0:w]
    feats_5d = np.concatenate(
        [xx[:, :, None] / ss, yy[:, :, None] / ss, guide / sr],
        axis=-1,
    )
    perm_5d = flt.permutohedral_filter(feats_5d, src)
    assert perm_5d.shape == src.shape
    assert float(np.mean(np.abs(perm_5d - exact))) < 0.03


def test_fast_filters_validation():
    arr = np.zeros((16, 16), dtype=np.float64)
    with pytest.raises(ValueError):
        flt.gaussian_iir(arr, sigma=-1.0)
    with pytest.raises(ValueError):
        flt.gaussian_iir(arr, sigma=1.0, order=3)
    with pytest.raises(ValueError):
        flt.gaussian_iir(arr, sigma=1.0, method="unknown")
    with pytest.raises(ValueError):
        flt.guided_filter(arr, arr, radius=-1)
    with pytest.raises(ValueError):
        flt.guided_filter(arr, arr, subsample=0)
    with pytest.raises(ValueError):
        flt.bilateral_grid(arr, sigma_spatial=0.0)
    with pytest.raises(ValueError):
        flt.permutohedral_filter(np.zeros((10, 3)), np.zeros((11, 1)))
