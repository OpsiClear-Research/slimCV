"""Tests for Poisson blending, Telea inpainting, HDR/tonemapping, DCP dehazing, pyramid collapse, ECC, and Fourier-Mellin."""
import numpy as np
import pytest
import slimcv


def _discrete_laplacian(img: np.ndarray) -> np.ndarray:
    return (
        4.0 * img[1:-1, 1:-1]
        - img[:-2, 1:-1]
        - img[2:, 1:-1]
        - img[1:-1, :-2]
        - img[1:-1, 2:]
    )


@pytest.mark.parametrize("method", ["normal", "mixed", "monochrome"])
def test_poisson_blend_modes_and_laplacian_residual(method):
    h, w = 48, 56
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    src = 100.0 + 25.0 * np.sin(yy * 0.2) * np.cos(xx * 0.15)
    dst = 30.0 + 0.4 * yy - 0.2 * xx

    mask = np.zeros((h, w), dtype=bool)
    mask[10:36, 12:44] = True

    out = slimcv.restoration.poisson_blend(src, dst, mask, center=(23, 28), method=method)
    assert out.shape == dst.shape
    assert out.dtype == np.float64
    assert np.all(np.isfinite(out))
    np.testing.assert_array_equal(out[~mask], dst[~mask])

    if method == "normal":
        lap_out = _discrete_laplacian(out)
        lap_src = _discrete_laplacian(src)
        interior = mask[1:-1, 1:-1]
        assert np.max(np.abs(lap_out[interior] - lap_src[interior])) < 1e-10


def test_poisson_blend_arbitrary_mask_and_uint8_rgb():
    h, w = 48, 48
    yy, xx = np.mgrid[0:h, 0:w]
    disk = ((yy - 23.5) ** 2 + (xx - 23.5) ** 2) <= 12.0**2
    src = np.stack([120 + 40 * np.sin(yy * 0.2), 80 + 30 * np.cos(xx * 0.2), np.full((h, w), 100.0)], axis=-1)
    dst = np.full((h, w, 3), 50.0, dtype=np.float64)

    out_f = slimcv.restoration.poisson_blend(src, dst, disk, center=(24, 24), method="normal")
    for c in range(3):
        lap_out = _discrete_laplacian(out_f[:, :, c])
        lap_src = _discrete_laplacian(src[:, :, c])
        assert np.max(np.abs(lap_out[disk[1:-1, 1:-1]] - lap_src[disk[1:-1, 1:-1]])) < 1e-10

    out_u8 = slimcv.restoration.poisson_blend(
        np.clip(src, 0, 255).astype(np.uint8),
        dst.astype(np.uint8),
        disk,
        center=(24, 24),
    )
    assert out_u8.dtype == np.uint8 and out_u8.shape == (h, w, 3)


def test_inpaint_telea_grayscale_and_rgb():
    h, w = 40, 48
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    gt = 15.0 + 1.2 * yy + 2.5 * xx
    mask = np.zeros((h, w), dtype=bool)
    mask[14:24, 16:28] = True

    corrupted = gt.copy()
    corrupted[mask] = 0.0
    repaired = slimcv.restoration.inpaint_telea(corrupted, mask, radius=3.0)
    assert repaired.shape == gt.shape and repaired.dtype == np.float64
    np.testing.assert_allclose(repaired, gt, atol=1e-5)

    rgb_u8 = np.stack([gt, gt * 0.5, gt * 0.8], axis=-1).clip(0, 255).astype(np.uint8)
    rgb_corrupted = rgb_u8.copy()
    rgb_corrupted[mask] = 0
    rgb_out = slimcv.restoration.inpaint_telea(rgb_corrupted, mask, radius=3.5)
    assert rgb_out.dtype == np.uint8 and rgb_out.shape == rgb_u8.shape


def test_debevec_calibrate_merge_mertens_and_tonemaps():
    h, w = 32, 32
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    rad = np.exp(-2.0 + 4.5 * (yy * w + xx) / (h * w - 1))
    hdr_true = np.stack([rad, rad * 1.1, rad * 0.9], axis=-1)

    times = np.array([0.03125, 0.125, 0.5, 2.0, 8.0], dtype=np.float64)
    exposures = [
        np.clip(np.round(((hdr_true * dt) / (1.0 + hdr_true * dt)) ** (1.0 / 2.2) * 255.0), 0, 255).astype(np.uint8)
        for dt in times
    ]

    resp = slimcv.restoration.calibrate_debevec(exposures, times, lam=10.0, samples=70)
    assert resp.shape == (256, 3) and np.all(np.isfinite(resp))

    hdr_rec = slimcv.restoration.merge_debevec(exposures, times, response=resp)
    assert hdr_rec.shape == hdr_true.shape and np.all(np.isfinite(hdr_rec)) and np.all(hdr_rec > 0)

    fused = slimcv.restoration.merge_mertens(exposures, contrast_weight=1.0, saturation_weight=1.0, exposure_weight=1.0)
    assert fused.shape == hdr_true.shape and np.all(np.isfinite(fused))
    assert fused.min() >= 0.0 and fused.max() <= 1.0

    for fn in (
        slimcv.restoration.tonemap_reinhard,
        slimcv.restoration.tonemap_drago,
        slimcv.restoration.tonemap_durand,
        slimcv.restoration.tonemap_mantiuk,
    ):
        ldr = fn(hdr_true)
        assert ldr.shape == hdr_true.shape
        assert np.all(np.isfinite(ldr))
        assert ldr.min() >= 0.0 and ldr.max() <= 1.0


def test_dehaze_dcp_multiband_blend_and_pyramid_collapse():
    rng = np.random.default_rng(11)
    h, w = 48, 64
    clean = np.clip(0.3 + 0.4 * rng.random((h, w, 3)), 0.0, 1.0)
    hazy = 0.65 * clean + 0.35 * 0.9
    dehazed = slimcv.restoration.dehaze_dcp(hazy, patch_size=9, omega=0.95, t_min=0.1, radius=15, eps=1e-3)
    assert dehazed.shape == hazy.shape and np.all(np.isfinite(dehazed))
    assert dehazed.min() >= 0.0 and dehazed.max() <= 1.0
    assert float(np.std(dehazed)) > float(np.std(hazy))

    img1 = np.ones((h, w, 3), dtype=np.float64) * 0.2
    img2 = np.ones((h, w, 3), dtype=np.float64) * 0.8
    mask = np.zeros((h, w), dtype=np.float64)
    mask[:, w // 2 :] = 1.0
    blended = slimcv.restoration.multiband_blend(img1, img2, mask, levels=4)
    assert blended.shape == img1.shape and np.all(np.isfinite(blended))
    assert blended[:, 0, 0].mean() < 0.3 and blended[:, -1, 0].mean() > 0.7

    # Pyramid collapse exactness for constant base + zero residuals
    pyr = [np.zeros((25, 31, 3)), np.zeros((13, 16, 3)), np.full((7, 8, 3), 2.5)]
    collapsed = slimcv.transform.pyramid_collapse(pyr)
    assert collapsed.shape == (25, 31, 3)
    np.testing.assert_allclose(collapsed, 2.5, atol=1e-12)


def test_ecc_and_fourier_mellin():
    h, w = 96, 96
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    tmpl = np.exp(-0.002 * ((xx - cx) ** 2 + (yy - cy) ** 2)) * (
        1.0 + 0.5 * np.sin((xx - cx) * 0.18) * np.cos((yy - cy) * 0.15)
    )

    # Known translation + gain + bias: input(x, y) = 1.7 * tmpl(x - 3.5, y + 2.2) + 0.2
    # => warp_matrix maps template (x, y) to (x - 3.5, y + 2.2)
    tx, ty = -3.5, 2.2
    theta = 0.06
    ca, sa = np.cos(theta), np.sin(theta)
    warp_gt = np.array([[ca, -sa, tx], [sa, ca, ty]], dtype=np.float64)
    # Build input via scipy or bilinear formula
    inv_m = np.array([[ca, sa, -(ca * tx + sa * ty)], [-sa, ca, -(-sa * tx + ca * ty)]], dtype=np.float64)
    input_img = slimcv.transform.warp(tmpl, np.vstack([inv_m, [0, 0, 1]]), order=3, mode="constant", cval=0.0)
    input_img = 1.7 * input_img + 0.2

    cc, M = slimcv.registration.find_transform_ecc(
        tmpl, input_img, motion_type="affine", max_iters=80, eps=1e-7, gauss_filt_size=3
    )
    assert cc > 0.999
    assert M.shape == (2, 3)
    np.testing.assert_allclose(M, warp_gt, atol=0.08)

    # Fourier-Mellin rotation + translation recovery
    ang_deg = 22.0
    ang = np.deg2rad(ang_deg)
    ca, sa = np.cos(ang), np.sin(ang)
    rot_m = np.array(
        [
            [ca, sa, cx - ca * (cx + 4.0) - sa * (cy - 3.0)],
            [-sa, ca, cy + sa * (cx + 4.0) - ca * (cy - 3.0)],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    mov = slimcv.transform.warp(tmpl, rot_m, order=3, mode="constant", cval=0.0)
    fm = slimcv.registration.fourier_mellin(tmpl, mov)
    assert set(fm.keys()) == {"angle", "scale", "shift", "matrix"}
    assert abs(fm["angle"] - ang_deg) < 2.5
    assert abs(fm["scale"] - 1.0) < 0.1
    assert fm["shift"].shape == (2,)
    assert fm["matrix"].shape == (2, 3)
