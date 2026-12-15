"""Tests for Computational Photography, Matting & Advanced ISP (Cycle 6)."""
import inspect
import numpy as np
import pytest

import slimcv.color as color
import slimcv.restoration as restoration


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


def _psnr(a, b, peak=1.0):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse <= 1e-18:
        return 120.0
    return 10.0 * np.log10((peak * peak) / mse)


def test_comp_photo_signatures():
    rest_params = {
        "focus_stack": ("images", "kernel_size", "levels"),
        "merge_burst_hdr_plus": ("frames", "tile_size", "noise_sigma", "c_factor"),
        "alpha_matting_closed_form": ("image", "trimap", "eps", "win_radius"),
    }
    for name, expected in rest_params.items():
        fn = getattr(restoration, name)
        assert tuple(inspect.signature(fn).parameters.keys()) == expected

    color_params = {
        "transfer_color_ot": ("source", "target", "n_projections", "iterations", "seed"),
        "correct_vignetting": ("image", "k1", "k2", "k3", "center", "inv"),
        "correct_chromatic_aberration": ("image", "red_scale", "blue_scale", "center"),
    }
    for name, expected in color_params.items():
        fn = getattr(color, name)
        assert tuple(inspect.signature(fn).parameters.keys()) == expected


@pytest.mark.parametrize("pattern", ["RGGB", "BGGR", "GRBG", "GBRG"])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32, np.float64])
def test_demosaic_bayer_rcd_chart(pattern, dtype):
    h, w = 64, 64
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    dx = xx - 31.5
    dy = yy - 31.5
    diag = 0.5 + 0.35 * np.sin(0.35 * (dx + dy))
    ring = 0.5 + 0.30 * np.cos(0.45 * np.hypot(dx, dy))
    gt = np.stack(
        [
            np.clip(0.6 * diag + 0.4 * ring, 0.05, 0.95),
            np.clip(0.5 * diag + 0.5 * ring, 0.05, 0.95),
            np.clip(0.4 * diag + 0.6 * ring, 0.05, 0.95),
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
    out = color.demosaic_bayer(bayer, pattern=pattern, method="rcd")
    assert out.dtype == dtype
    assert out.shape == (h, w, 3)

    psnr = _psnr(out[4:-4, 4:-4].astype(np.float64) / scale, gt[4:-4, 4:-4], peak=1.0)
    assert psnr > 30.0


def test_focus_stack_sharpness_selection():
    h, w = 48, 64
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    sharp_gray = 0.5 + 0.4 * np.sin(0.9 * xx) * np.cos(0.9 * yy)
    sharp = np.stack([sharp_gray, 0.8 * sharp_gray + 0.1, 0.6 * sharp_gray + 0.2], axis=-1)

    # Separable 7x7 box blur for defocused region
    pad = np.pad(sharp, ((3, 3), (3, 3), (0, 0)), mode="edge")
    blurred = np.zeros_like(sharp)
    for dy in range(7):
        for dx in range(7):
            blurred += pad[dy : dy + h, dx : dx + w]
    blurred /= 49.0

    f0 = sharp.copy()
    f0[:, w // 2 :] = blurred[:, w // 2 :]
    f1 = blurred.copy()
    f1[:, w // 2 :] = sharp[:, w // 2 :]

    # Stacked ndarray input
    stack = np.stack([f0, f1], axis=0)
    fused = restoration.focus_stack(stack, kernel_size=5, levels=4)
    assert fused.dtype == np.float64
    assert fused.shape == (h, w, 3)
    assert np.mean(np.abs(fused[4:-4, 4 : w // 2 - 4] - sharp[4:-4, 4 : w // 2 - 4])) < 0.025
    assert np.mean(np.abs(fused[4:-4, w // 2 + 4 : -4] - sharp[4:-4, w // 2 + 4 : -4])) < 0.025

    # List of 2D grayscale frames
    fused_list = restoration.focus_stack([f0[..., 0], f1[..., 0]], kernel_size=5, levels=4)
    assert fused_list.shape == (h, w)
    assert np.mean(np.abs(fused_list[4:-4, 4 : w // 2 - 4] - sharp[4:-4, 4 : w // 2 - 4, 0])) < 0.025


def test_merge_burst_hdr_plus_denoise_and_ghost_rejection():
    h, w = 48, 48
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    base = 0.5 + 0.3 * np.sin(0.2 * xx + 0.15 * yy)
    gt = np.stack([base, 0.8 * base + 0.1, 0.6 * base + 0.2], axis=-1)

    rng = np.random.default_rng(123)
    sigma = 0.05
    shifts = [(0, 0), (1, 0), (0, -1), (-1, 1), (2, -1), (-1, -1), (1, 2), (0, 1)]
    frames = []
    for dy, dx in shifts:
        sy = np.clip(np.arange(h) - dy, 0, h - 1)[:, None]
        sx = np.clip(np.arange(w) - dx, 0, w - 1)[None, :]
        noisy = gt[sy, sx] + rng.normal(0.0, sigma, size=gt.shape)
        frames.append(noisy)
    # Inject ghosting outlier into frame 3
    frames[3][16:28, 16:28] += 0.7

    burst = np.stack(frames, axis=0)
    merged = restoration.merge_burst_hdr_plus(burst, tile_size=16, noise_sigma=sigma, c_factor=8.0)
    assert merged.shape == gt.shape
    assert merged.dtype == np.float64

    psnr_ref = _psnr(frames[0][4:-4, 4:-4], gt[4:-4, 4:-4], peak=1.0)
    psnr_merged = _psnr(merged[4:-4, 4:-4], gt[4:-4, 4:-4], peak=1.0)
    assert psnr_merged > psnr_ref + 4.0


def test_alpha_matting_closed_form():
    h, w = 40, 40
    alpha_gt = np.zeros((h, w), dtype=np.float64)
    trimap = np.zeros((h, w), dtype=np.float64)
    alpha_gt[:, 28:] = 1.0
    trimap[:, 28:] = 1.0
    for x in range(12, 28):
        alpha_gt[:, x] = (x - 11) / 17.0
        trimap[:, x] = 0.5

    yy = np.arange(h, dtype=np.float64)[:, None]
    fg = np.stack(
        [np.full((h, w), 0.95), 0.35 + 0.05 * np.sin(0.2 * yy) * np.ones((1, w)), np.full((h, w), 0.15)],
        axis=-1,
    )
    bg = np.stack(
        [np.full((h, w), 0.10), np.full((h, w), 0.25), 0.85 + 0.05 * np.cos(0.2 * yy) * np.ones((1, w))],
        axis=-1,
    )
    comp = alpha_gt[..., None] * fg + (1.0 - alpha_gt[..., None]) * bg

    matte = restoration.alpha_matting_closed_form(comp, trimap, eps=1e-7, win_radius=1)
    assert matte.dtype == np.float64
    assert matte.shape == (h, w)
    assert np.all((matte >= 0.0) & (matte <= 1.0))
    assert float(np.mean(np.abs(matte - alpha_gt))) < 0.02

    # Also test uint8 inputs
    comp_u8 = np.round(comp * 255.0).astype(np.uint8)
    tri_u8 = np.round(trimap * 255.0).astype(np.uint8)
    matte_u8 = restoration.alpha_matting_closed_form(comp_u8, tri_u8, eps=1e-7, win_radius=1)
    assert matte_u8.dtype == np.float64
    assert float(np.mean(np.abs(matte_u8 - alpha_gt))) < 0.025


def test_transfer_color_ot():
    rng = np.random.default_rng(7)
    src = np.stack(
        [
            0.2 + 0.05 * rng.normal(size=(24, 24)),
            0.3 + 0.08 * rng.normal(size=(24, 24)),
            0.8 + 0.04 * rng.normal(size=(24, 24)),
        ],
        axis=-1,
    )
    tgt = np.stack(
        [
            0.75 + 0.10 * rng.normal(size=(20, 20)),
            0.50 + 0.04 * rng.normal(size=(20, 20)),
            0.20 + 0.09 * rng.normal(size=(20, 20)),
        ],
        axis=-1,
    )
    out = color.transfer_color_ot(src, tgt, n_projections=32, iterations=12, seed=42)
    assert out.shape == src.shape
    assert out.dtype == np.float64
    np.testing.assert_allclose(out.mean(axis=(0, 1)), tgt.mean(axis=(0, 1)), atol=0.015)
    np.testing.assert_allclose(out.std(axis=(0, 1)), tgt.std(axis=(0, 1)), atol=0.015)

    # Deterministic seed
    out2 = color.transfer_color_ot(src, tgt, n_projections=32, iterations=12, seed=42)
    np.testing.assert_array_equal(out, out2)


def test_correct_vignetting_flatness_and_roundtrip():
    flat = np.full((48, 64, 3), 0.8, dtype=np.float64)
    vignetted = color.correct_vignetting(flat, k1=-0.25, k2=0.05, k3=0.0, inv=True)
    assert vignetted.shape == flat.shape
    assert vignetted[0, 0, 0] < flat[0, 0, 0]
    restored = color.correct_vignetting(vignetted, k1=-0.25, k2=0.05, k3=0.0, inv=False)
    np.testing.assert_allclose(restored, flat, atol=1e-12)

    # Grayscale float32 preserves dtype
    gray_f32 = np.full((32, 32), 0.6, dtype=np.float32)
    out_f32 = color.correct_vignetting(gray_f32, k1=-0.2, center=(15.5, 15.5), inv=False)
    assert out_f32.dtype == np.float32
    assert out_f32.shape == (32, 32)


def test_correct_chromatic_aberration_alignment():
    h, w = 48, 64
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)

    def ring_fn(y, x):
        d = np.hypot(x - cx, y - cy)
        return 0.5 + 0.4 * np.exp(-0.02 * (d - 14.0) ** 2)

    red_scale, blue_scale = 1.02, 0.98
    r_ca = ring_fn(cy + (yy - cy) / red_scale, cx + (xx - cx) / red_scale)
    g_ca = ring_fn(yy, xx)
    b_ca = ring_fn(cy + (yy - cy) / blue_scale, cx + (xx - cx) / blue_scale)
    alpha = np.full((h, w), 0.75)
    rgba_ca = np.stack([r_ca, g_ca, b_ca, alpha], axis=-1)

    corr = color.correct_chromatic_aberration(rgba_ca, red_scale=red_scale, blue_scale=blue_scale)
    assert corr.shape == rgba_ca.shape
    assert corr.dtype == np.float64
    np.testing.assert_array_equal(corr[..., 1], g_ca)
    np.testing.assert_array_equal(corr[..., 3], alpha)

    err_before = np.mean(np.abs(rgba_ca[4:-4, 4:-4, 0] - g_ca[4:-4, 4:-4])) + np.mean(
        np.abs(rgba_ca[4:-4, 4:-4, 2] - g_ca[4:-4, 4:-4])
    )
    err_after = np.mean(np.abs(corr[4:-4, 4:-4, 0] - g_ca[4:-4, 4:-4])) + np.mean(
        np.abs(corr[4:-4, 4:-4, 2] - g_ca[4:-4, 4:-4])
    )
    assert err_after < 0.004
    assert err_after < 0.1 * err_before
