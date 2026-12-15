import inspect
import numpy as np
import pytest

import slimcv as xx


def _gaussian_psf(shape: tuple[int, ...], sigma: float) -> np.ndarray:
    grids = np.meshgrid(*[np.arange(s, dtype=np.float64) - 0.5 * (s - 1) for s in shape], indexing="ij")
    r2 = sum(g * g for g in grids)
    psf = np.exp(-r2 / (2.0 * sigma * sigma))
    psf /= psf.sum()
    return psf


def _blur_fft(image: np.ndarray, psf: np.ndarray) -> np.ndarray:
    pad_psf = np.zeros_like(image, dtype=np.float64)
    slices = tuple(slice(0, s) for s in psf.shape)
    pad_psf[slices] = psf
    shifts = tuple(-((s - 1) // 2) for s in psf.shape)
    pad_psf = np.roll(pad_psf, shift=shifts, axis=tuple(range(psf.ndim)))
    axes = tuple(range(image.ndim))
    return np.fft.irfftn(np.fft.rfftn(image, axes=axes) * np.fft.rfftn(pad_psf, axes=axes), s=image.shape, axes=axes)


def test_pde_deconv_signatures():
    sig_ls = inspect.signature(xx.segmentation.level_set_narrow_band)
    assert list(sig_ls.parameters) == [
        "image", "init_phi", "method", "max_iters", "mu",
        "lambda1", "lambda2", "dt", "reinit_interval", "tol",
    ]
    sig_rl = inspect.signature(xx.restoration.richardson_lucy_3d)
    assert list(sig_rl.parameters) == [
        "image", "psf", "num_iter", "accelerated", "reflective_bc", "clip", "eps",
    ]
    sig_admm = inspect.signature(xx.restoration.deconvolve_tv_admm)
    assert list(sig_admm.parameters) == [
        "image", "psf", "lam", "rho", "max_iters", "tol", "isotropic",
    ]
    sig_pm = inspect.signature(xx.restoration.inpaint_patchmatch)
    assert list(sig_pm.parameters) == [
        "image", "mask", "patch_size", "num_iters", "pyramid_levels", "seed",
    ]


@pytest.mark.parametrize("method", ["chan_vese", "gac"])
def test_level_set_narrow_band_2d(method: str):
    yy, xx_grid = np.mgrid[:48, :48]
    r = np.hypot(yy - 23.5, xx_grid - 23.5)
    gt = r <= 10.0
    img = np.where(gt, 0.9, 0.1).astype(np.float64)

    if method == "chan_vese":
        mask, phi = xx.segmentation.level_set_narrow_band(img, method="chan_vese", max_iters=200)
    else:
        init_phi = np.where(r <= 17.0, 1.0, -1.0)
        mask, phi = xx.segmentation.level_set_narrow_band(
            img, init_phi=init_phi, method="gac", max_iters=200, lambda1=0.0, lambda2=1.0
        )

    assert mask.dtype == np.bool_
    assert phi.dtype == np.float64
    assert mask.shape == img.shape and phi.shape == img.shape
    np.testing.assert_array_equal(mask, phi >= 0.0)
    iou = np.logical_and(mask, gt).sum() / np.logical_or(mask, gt).sum()
    assert iou > 0.80


def test_level_set_narrow_band_3d_and_large():
    zz, yy, xx_grid = np.mgrid[:18, :18, :18]
    r = np.sqrt((zz - 8.5) ** 2 + (yy - 8.5) ** 2 + (xx_grid - 8.5) ** 2)
    gt = r <= 4.8
    vol = np.where(gt, 0.9, 0.1).astype(np.float32)
    init_phi = np.where(r <= 7.0, 1.0, -1.0)

    mask, phi = xx.segmentation.level_set_narrow_band(vol, init_phi=init_phi, max_iters=120, mu=0.15)
    assert mask.shape == vol.shape and mask.dtype == np.bool_
    assert phi.shape == vol.shape and phi.dtype == np.float64
    iou = np.logical_and(mask, gt).sum() / np.logical_or(mask, gt).sum()
    assert iou > 0.80

    # Verify > 1 MP images are accepted (no 1 MP cap)
    large = np.zeros((1025, 1025), dtype=np.float32)
    large[300:700, 300:700] = 1.0
    lmask, lphi = xx.segmentation.level_set_narrow_band(large, max_iters=2, reinit_interval=0)
    assert lmask.shape == large.shape and lphi.shape == large.shape


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("accelerated", [True, False])
def test_richardson_lucy_3d_deconvolution(ndim: int, accelerated: bool):
    if ndim == 2:
        sharp = np.full((32, 32), 0.05, dtype=np.float64)
        sharp[8:24, 8:24] = 0.85
        psf = _gaussian_psf((5, 5), 1.2)
    else:
        sharp = np.full((12, 14, 14), 0.05, dtype=np.float64)
        sharp[3:9, 4:10, 4:10] = 0.90
        psf = _gaussian_psf((3, 3, 3), 0.9)

    blurred = _blur_fft(sharp, psf)
    blur_mse = float(np.mean((blurred - sharp) ** 2))

    deconv = xx.restoration.richardson_lucy_3d(
        blurred, psf, num_iter=20, accelerated=accelerated, reflective_bc=True, clip=True
    )
    assert deconv.shape == sharp.shape
    assert deconv.dtype == np.float64
    assert float(np.mean((deconv - sharp) ** 2)) < blur_mse * 0.65

    deconv_f32 = xx.restoration.richardson_lucy_3d(
        blurred.astype(np.float32), psf.astype(np.float32), num_iter=15
    )
    assert deconv_f32.dtype == np.float32


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("isotropic", [True, False])
def test_deconvolve_tv_admm(ndim: int, isotropic: bool):
    if ndim == 2:
        sharp = np.full((32, 32), 0.05, dtype=np.float64)
        sharp[8:24, 8:24] = 0.85
        psf = _gaussian_psf((5, 5), 1.2)
    else:
        sharp = np.full((12, 14, 14), 0.05, dtype=np.float64)
        sharp[3:9, 4:10, 4:10] = 0.90
        psf = _gaussian_psf((3, 3, 3), 0.9)

    blurred = _blur_fft(sharp, psf)
    blur_mse = float(np.mean((blurred - sharp) ** 2))

    restored = xx.restoration.deconvolve_tv_admm(
        blurred, psf, lam=0.005, rho=1.0, max_iters=80, tol=1e-4, isotropic=isotropic
    )
    assert restored.shape == sharp.shape
    assert restored.dtype == np.float64
    assert float(np.mean((restored - sharp) ** 2)) < blur_mse * 0.5


def test_inpaint_patchmatch_gray_and_rgb():
    # Grayscale striped pattern
    yy, xx_grid = np.mgrid[:32, :32]
    gt = np.where((xx_grid // 4) % 2 == 0, 0.2, 0.8).astype(np.float64)
    mask = np.zeros((32, 32), dtype=bool)
    mask[12:20, 12:20] = True
    corrupted = gt.copy()
    corrupted[mask] = 0.0

    out = xx.restoration.inpaint_patchmatch(corrupted, mask, patch_size=5, num_iters=5, pyramid_levels=3, seed=42)
    assert out.shape == gt.shape
    assert out.dtype == np.float64
    np.testing.assert_array_equal(out[~mask], gt[~mask])
    assert float(np.mean((out[mask] - gt[mask]) ** 2)) < 0.05

    # Determinism
    out2 = xx.restoration.inpaint_patchmatch(corrupted, mask, patch_size=5, num_iters=5, pyramid_levels=3, seed=42)
    np.testing.assert_array_equal(out, out2)

    # Color uint8 HxWx3
    stripes = np.where((yy // 4) % 2 == 0, 200, 50).astype(np.uint8)
    rgb = np.stack([stripes, np.full_like(stripes, 100), 255 - stripes], axis=-1)
    rgb_corr = rgb.copy()
    rgb_corr[mask] = 0

    rgb_out = xx.restoration.inpaint_patchmatch(rgb_corr, mask, patch_size=5, num_iters=5, pyramid_levels=3, seed=7)
    assert rgb_out.shape == rgb.shape
    assert rgb_out.dtype == np.uint8
    np.testing.assert_array_equal(rgb_out[~mask], rgb[~mask])
    hole_mse = float(np.mean((rgb_out[mask].astype(np.float64) - rgb[mask].astype(np.float64)) ** 2))
    assert hole_mse < 2000.0
