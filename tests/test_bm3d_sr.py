"""Tests for BM3D denoising and classical multi-frame BTV super-resolution."""
import inspect
import numpy as np
import pytest
import slimcv


def _blur_and_sample_lr(hr: np.ndarray, scale: int, sigma: float, dy_lr: float, dx_lr: float) -> np.ndarray:
    radius = max(1, int(np.ceil(3.0 * sigma)))
    ax = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (ax / sigma) ** 2)
    k /= k.sum()

    def conv1d_clamp(arr: np.ndarray, axis: int) -> np.ndarray:
        out = np.zeros_like(arr)
        n = arr.shape[axis]
        for m, wt in zip(range(-radius, radius + 1), k):
            idx = np.clip(np.arange(n) + m, 0, n - 1)
            out += wt * np.take(arr, idx, axis=axis)
        return out

    blurred = conv1d_clamp(conv1d_clamp(hr, 0), 1)
    hr_h, hr_w = hr.shape[:2]
    lr_h, lr_w = hr_h // scale, hr_w // scale

    ys = np.arange(lr_h, dtype=np.float64) * scale + dy_lr * scale
    xs = np.arange(lr_w, dtype=np.float64) * scale + dx_lr * scale
    y0 = np.clip(np.floor(ys).astype(int), 0, hr_h - 1)
    y1 = np.clip(y0 + 1, 0, hr_h - 1)
    x0 = np.clip(np.floor(xs).astype(int), 0, hr_w - 1)
    x1 = np.clip(x0 + 1, 0, hr_w - 1)
    fy = (ys - np.floor(ys))[:, None]
    fx = (xs - np.floor(xs))[None, :]
    if hr.ndim == 3:
        fy = fy[:, :, None]
        fx = fx[:, :, None]
    return (
        (1.0 - fy) * (1.0 - fx) * blurred[np.ix_(y0, x0)]
        + (1.0 - fy) * fx * blurred[np.ix_(y0, x1)]
        + fy * (1.0 - fx) * blurred[np.ix_(y1, x0)]
        + fy * fx * blurred[np.ix_(y1, x1)]
    )


def test_bm3d_sr_signatures():
    sig_bm3d = inspect.signature(slimcv.restoration.denoise_bm3d)
    assert list(sig_bm3d.parameters.keys()) == [
        "image",
        "sigma",
        "stage",
        "patch_size",
        "search_window",
        "max_matches",
        "step",
    ]
    for kw in ("stage", "patch_size", "search_window", "max_matches", "step"):
        assert sig_bm3d.parameters[kw].kind == inspect.Parameter.KEYWORD_ONLY

    sig_sr = inspect.signature(slimcv.restoration.superres_btv)
    assert list(sig_sr.parameters.keys()) == [
        "frames",
        "scale",
        "shifts",
        "psf_sigma",
        "lam",
        "alpha",
        "p_radius",
        "max_iters",
    ]
    for kw in ("shifts", "psf_sigma", "lam", "alpha", "p_radius", "max_iters"):
        assert sig_sr.parameters[kw].kind == inspect.Parameter.KEYWORD_ONLY


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_denoise_bm3d_grayscale_stages_and_dtypes(dtype):
    rng = np.random.default_rng(7)
    h, w = 64, 64
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    clean = np.clip(0.5 + 0.3 * np.sin(0.2 * xx) * np.cos(0.18 * yy), 0.0, 1.0).astype(dtype)
    sigma = 0.08
    noisy = (clean + rng.normal(0.0, sigma, size=clean.shape)).astype(dtype)

    rmse_noisy = float(np.sqrt(np.mean((noisy - clean) ** 2)))
    out_hard = slimcv.restoration.denoise_bm3d(noisy, sigma, stage="hard")
    out_all = slimcv.restoration.denoise_bm3d(noisy, sigma, stage="all")

    assert out_hard.shape == clean.shape and out_hard.dtype == dtype
    assert out_all.shape == clean.shape and out_all.dtype == dtype
    assert np.all(np.isfinite(out_all))

    rmse_hard = float(np.sqrt(np.mean((out_hard - clean) ** 2)))
    rmse_all = float(np.sqrt(np.mean((out_all - clean) ** 2)))
    assert rmse_hard < rmse_noisy * 0.5
    assert rmse_all < rmse_noisy * 0.45


def test_denoise_bm3d_rgb_and_uint8():
    rng = np.random.default_rng(19)
    h, w = 48, 48
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    clean = np.stack(
        [
            128.0 + 60.0 * np.sin(0.2 * xx),
            128.0 + 50.0 * np.cos(0.2 * yy),
            np.where((xx > 12) & (xx < 36) & (yy > 12) & (yy < 36), 190.0, 70.0),
        ],
        axis=-1,
    )
    sigma = 18.0
    noisy_u8 = np.clip(np.round(clean + rng.normal(0.0, sigma, size=clean.shape)), 0, 255).astype(np.uint8)
    out_u8 = slimcv.restoration.denoise_bm3d(noisy_u8, sigma)
    assert out_u8.shape == noisy_u8.shape
    assert out_u8.dtype == np.uint8

    rmse_in = float(np.sqrt(np.mean((noisy_u8.astype(np.float64) - clean) ** 2)))
    rmse_out = float(np.sqrt(np.mean((out_u8.astype(np.float64) - clean) ** 2)))
    assert rmse_out < rmse_in * 0.5


def test_denoise_bm3d_validation():
    img = np.zeros((16, 16), dtype=np.float64)
    with pytest.raises(ValueError):
        slimcv.restoration.denoise_bm3d(img, -1.0)
    with pytest.raises(ValueError):
        slimcv.restoration.denoise_bm3d(img, 0.1, stage="invalid")
    with pytest.raises(ValueError):
        slimcv.restoration.denoise_bm3d(img, 0.1, patch_size=1)
    with pytest.raises(ValueError):
        slimcv.restoration.denoise_bm3d(img.astype(np.complex128), 0.1)


def test_superres_btv_explicit_and_auto_shifts():
    scale = 2
    lr_h, lr_w = 32, 32
    hr_h, hr_w = lr_h * scale, lr_w * scale
    yy, xx = np.mgrid[0:hr_h, 0:hr_w].astype(np.float64)
    disk = ((yy - 31.5) ** 2 + (xx - 31.5) ** 2) < 18.0**2
    hr_gt = np.clip(0.3 + 0.45 * disk + 0.25 * np.sin(0.3 * xx + 0.15 * yy), 0.0, 1.0)

    shifts = np.array([[0.0, 0.0], [0.0, 0.5], [0.5, 0.0], [0.5, 0.5]], dtype=np.float64)
    frames = np.stack([_blur_and_sample_lr(hr_gt, scale, 0.8, dy, dx) for dy, dx in shifts], axis=0)

    baseline = slimcv.restoration.superres_btv(frames[:1], scale=scale, max_iters=0)
    rmse_base = float(np.sqrt(np.mean((baseline - hr_gt) ** 2)))

    sr_exp = slimcv.restoration.superres_btv(frames, scale=scale, shifts=shifts, max_iters=40)
    assert sr_exp.shape == (hr_h, hr_w) and sr_exp.dtype == np.float64
    rmse_exp = float(np.sqrt(np.mean((sr_exp - hr_gt) ** 2)))
    assert rmse_exp < rmse_base * 0.6

    sr_auto = slimcv.restoration.superres_btv(list(frames), scale=scale, shifts=None, max_iters=40)
    assert sr_auto.shape == (hr_h, hr_w) and sr_auto.dtype == np.float64
    rmse_auto = float(np.sqrt(np.mean((sr_auto - hr_gt) ** 2)))
    assert rmse_auto < rmse_base * 0.7


def test_superres_btv_color_uint8_and_float32():
    hr_h, hr_w, scale = 48, 48, 3
    yy, xx = np.mgrid[0:hr_h, 0:hr_w].astype(np.float64)
    hr_rgb = np.stack(
        [
            0.5 + 0.3 * np.sin(0.2 * xx),
            0.5 + 0.3 * np.cos(0.2 * yy),
            np.where((xx > 14) & (xx < 34) & (yy > 14) & (yy < 34), 0.85, 0.2),
        ],
        axis=-1,
    )
    shifts = [(0.0, 0.0), (0.0, 1.0 / 3.0), (1.0 / 3.0, 0.0), (2.0 / 3.0, 2.0 / 3.0)]
    frames_f32 = [_blur_and_sample_lr(hr_rgb, scale, 0.8, dy, dx).astype(np.float32) for dy, dx in shifts]
    out_f32 = slimcv.restoration.superres_btv(frames_f32, scale=scale, shifts=shifts, max_iters=25)
    assert out_f32.shape == (hr_h, hr_w, 3) and out_f32.dtype == np.float32
    assert np.all(np.isfinite(out_f32))

    frames_u8 = np.clip(np.round(np.stack(frames_f32, axis=0) * 255.0), 0, 255).astype(np.uint8)
    out_u8 = slimcv.restoration.superres_btv(frames_u8, scale=scale, shifts=shifts, max_iters=20)
    assert out_u8.shape == (hr_h, hr_w, 3) and out_u8.dtype == np.uint8


def test_superres_btv_validation():
    frames = np.zeros((2, 16, 16), dtype=np.float64)
    with pytest.raises(ValueError):
        slimcv.restoration.superres_btv(frames, scale=0)
    with pytest.raises(ValueError):
        slimcv.restoration.superres_btv(frames, scale=2, shifts=np.zeros((3, 2)))
    with pytest.raises(ValueError):
        slimcv.restoration.superres_btv(frames, scale=2, lam=-0.1)
    with pytest.raises(ValueError):
        slimcv.restoration.superres_btv([], scale=2)
