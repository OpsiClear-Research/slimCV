import inspect
import numpy as np
import pytest

import slimcv


def _make_moving_frame(h, w, cx, cy, obj_w=28, obj_h=28, channels=3):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    bg = 25.0 + 10.0 * np.sin(0.2 * xx) * np.cos(0.2 * yy)
    dx = xx - cx
    dy = yy - cy
    mask = (np.abs(dx) <= 0.5 * obj_w) & (np.abs(dy) <= 0.5 * obj_h)
    fg = 140.0 + 70.0 * np.cos(0.6 * dx) * np.sin(0.6 * dy) + 30.0 * np.where(dx > 0, 1.0, -1.0)
    gray = np.where(mask, fg, bg)
    if channels == 1:
        return np.clip(gray, 0, 255).astype(np.uint8)
    rgb = np.stack([gray, np.where(mask, gray * 0.6, gray), gray], axis=-1)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def test_signatures_match_contract():
    sig_ad = inspect.signature(slimcv.filters.anisotropic_diffusion)
    assert list(sig_ad.parameters.keys()) == [
        "image",
        "method",
        "kappa",
        "num_iter",
        "tau",
        "sigma",
        "rho",
        "scheme",
    ]
    assert sig_ad.parameters["method"].kind == inspect.Parameter.KEYWORD_ONLY

    sig_dt = inspect.signature(slimcv.filters.domain_transform)
    assert list(sig_dt.parameters.keys()) == [
        "image",
        "sigma_s",
        "sigma_r",
        "num_iter",
        "mode",
        "guide",
    ]
    assert sig_dt.parameters["sigma_s"].kind == inspect.Parameter.KEYWORD_ONLY

    sig_sp = inspect.signature(slimcv.filters.steerable_pyramid)
    assert list(sig_sp.parameters.keys()) == [
        "image",
        "num_scales",
        "num_orientations",
        "return_reconstructed",
    ]
    assert sig_sp.parameters["num_scales"].kind == inspect.Parameter.KEYWORD_ONLY

    sig_ms = inspect.signature(slimcv.tracking.mean_shift_track)
    assert list(sig_ms.parameters.keys()) == ["prob_image", "window", "max_iters", "eps"]
    assert sig_ms.parameters["max_iters"].kind == inspect.Parameter.KEYWORD_ONLY

    sig_cs = inspect.signature(slimcv.tracking.camshift)
    assert list(sig_cs.parameters.keys()) == ["prob_image", "window", "max_iters", "eps"]
    assert sig_cs.parameters["max_iters"].kind == inspect.Parameter.KEYWORD_ONLY


def test_anisotropic_diffusion_pm_ced_aos_and_explicit():
    rng = np.random.default_rng(42)
    base = np.zeros((48, 48), dtype=np.float64)
    base[:, 24:] = 0.8
    base[:, :24] = 0.2
    noisy = np.clip(base + rng.normal(0.0, 0.05, size=base.shape), 0.0, 1.0)

    for method in ("pm_g1", "pm_g2"):
        out_aos = slimcv.filters.anisotropic_diffusion(
            noisy, method=method, kappa=0.05, num_iter=15, tau=0.5, sigma=1.0, scheme="aos"
        )
        assert out_aos.shape == noisy.shape
        assert out_aos.dtype == np.float64
        np.testing.assert_allclose(out_aos.mean(), noisy.mean(), atol=1e-11)
        assert np.std(out_aos[4:-4, 2:20]) < 0.35 * np.std(noisy[4:-4, 2:20])
        assert out_aos[24, 26] - out_aos[24, 21] > 0.45

        out_large_tau = slimcv.filters.anisotropic_diffusion(
            noisy, method=method, kappa=0.05, num_iter=10, tau=5.0, sigma=1.0, scheme="aos"
        )
        np.testing.assert_allclose(out_large_tau.mean(), noisy.mean(), atol=1e-11)
        assert np.all(np.isfinite(out_large_tau))
        assert out_large_tau.min() >= -1e-9 and out_large_tau.max() <= 1.0 + 1e-9

        out_exp = slimcv.filters.anisotropic_diffusion(
            noisy.astype(np.float32), method=method, kappa=0.08, num_iter=15, tau=0.2, sigma=1.0, scheme="explicit"
        )
        assert out_exp.dtype == np.float32
        np.testing.assert_allclose(out_exp.mean(), noisy.astype(np.float32).mean(), atol=1e-5)

    # CED coherence along stripes
    yy, xx = np.mgrid[0:48, 0:48].astype(np.float64)
    stripes = 0.5 + 0.3 * np.sin(2.0 * np.pi * yy / 8.0) + rng.normal(0.0, 0.04, size=(48, 48))
    ced = slimcv.filters.anisotropic_diffusion(
        stripes, method="ced", kappa=0.05, num_iter=15, tau=0.25, sigma=1.0, rho=3.0, scheme="aos"
    )
    np.testing.assert_allclose(ced.mean(), stripes.mean(), atol=1e-11)
    dx_var = np.mean(np.abs(np.diff(ced[6:-6, 6:-6], axis=1)))
    dy_var = np.mean(np.abs(np.diff(ced[6:-6, 6:-6], axis=0)))
    assert dx_var < 0.25 * dy_var

    # RGB uint8 support
    rgb_u8 = np.stack([np.clip(noisy * 255.0, 0, 255).astype(np.uint8)] * 3, axis=-1)
    rgb_out = slimcv.filters.anisotropic_diffusion(rgb_u8, method="pm_g2", num_iter=10)
    assert rgb_out.shape == rgb_u8.shape
    assert rgb_out.dtype == np.float64


def test_domain_transform_rf_nc_ic_and_guide():
    rng = np.random.default_rng(11)
    img = np.zeros((40, 48), dtype=np.float64)
    img[:, :24] = 0.1
    img[:, 24:] = 0.9
    noisy = np.clip(img + rng.normal(0.0, 0.04, size=img.shape), 0.0, 1.0)

    for mode in ("rf", "nc", "ic"):
        out = slimcv.filters.domain_transform(noisy, sigma_s=10.0, sigma_r=0.15, num_iter=3, mode=mode)
        assert out.shape == noisy.shape
        assert out.dtype == np.float64
        assert out[20, 22] < 0.25
        assert out[20, 25] > 0.75
        assert np.std(out[4:-4, 2:20]) < 0.5 * np.std(noisy[4:-4, 2:20])

    # Cross-bilateral / guided mode
    guide = np.stack([img, img, img], axis=-1).astype(np.float32)
    src = noisy.astype(np.float32)
    guided_out = slimcv.filters.domain_transform(src, sigma_s=12.0, sigma_r=0.15, num_iter=3, mode="rf", guide=guide)
    assert guided_out.dtype == np.float32
    assert guided_out.shape == src.shape
    assert guided_out[20, 22] < 0.25
    assert guided_out[20, 25] > 0.75


def test_steerable_pyramid_perfect_reconstruction_and_orientation():
    rng = np.random.default_rng(7)
    for shape in [(64, 64), (45, 61), (32, 32, 3)]:
        img = rng.uniform(0.0, 1.0, size=shape)
        res = slimcv.filters.steerable_pyramid(img, num_scales=3, num_orientations=4, return_reconstructed=True)
        assert set(res.keys()) == {"highpass", "bands", "lowpass", "reconstructed"}
        assert res["highpass"].shape == shape
        assert res["lowpass"].shape == shape
        assert len(res["bands"]) == 3
        assert all(len(sc) == 4 for sc in res["bands"])
        assert res["bands"][0][0].shape == shape
        np.testing.assert_allclose(res["reconstructed"], img, atol=1e-12)

    res_no_rec = slimcv.filters.steerable_pyramid(np.zeros((32, 32)), return_reconstructed=False)
    assert "reconstructed" not in res_no_rec

    # Orientation selectivity check
    yy, xx = np.mgrid[0:64, 0:64].astype(np.float64)
    vert_wave = np.sin(2.0 * np.pi * xx / 8.0)
    pyr = slimcv.filters.steerable_pyramid(vert_wave, num_scales=3, num_orientations=4)
    e0 = np.sum(pyr["bands"][1][0] ** 2)
    e90 = np.sum(pyr["bands"][1][2] ** 2)
    assert e0 > 100.0 * e90


@pytest.mark.parametrize(
    "make_tracker",
    [
        lambda: slimcv.tracking.TrackerMOSSE(),
        lambda: slimcv.tracking.TrackerKCF(feature="hog", interp_factor=0.02, sigma=0.6, lam=1e-4),
        lambda: slimcv.tracking.TrackerKCF(feature="raw", interp_factor=0.02, sigma=0.6, lam=1e-4),
        lambda: slimcv.tracking.TrackerCSRT(num_hog_bins=9, padding=3.0),
    ],
)
def test_correlation_trackers_synthetic_sequence(make_tracker):
    h, w = 120, 160
    x0, y0, bw, bh = 40.0, 30.0, 28.0, 28.0
    vx, vy = 2.5, 1.5
    f0 = _make_moving_frame(h, w, x0 + 0.5 * bw, y0 + 0.5 * bh, bw, bh, channels=3)

    tracker = make_tracker()
    assert tracker.init(f0, (x0, y0, bw, bh)) is True

    for t in range(1, 9):
        gx = x0 + vx * t
        gy = y0 + vy * t
        ft = _make_moving_frame(h, w, gx + 0.5 * bw, gy + 0.5 * bh, bw, bh, channels=3)
        ok, bbox = tracker.update(ft)
        assert ok is True
        assert len(bbox) == 4
        cx = bbox[0] + 0.5 * bbox[2]
        cy = bbox[1] + 0.5 * bbox[3]
        assert abs(cx - (gx + 0.5 * bw)) <= 3.0
        assert abs(cy - (gy + 0.5 * bh)) <= 3.0


def test_mean_shift_and_camshift():
    yy, xx = np.mgrid[0:80, 0:100].astype(np.float64)
    cx_true, cy_true = 62.0, 44.0
    theta = np.deg2rad(35.0)
    dx = xx - cx_true
    dy = yy - cy_true
    u = np.cos(theta) * dx + np.sin(theta) * dy
    v = -np.sin(theta) * dx + np.cos(theta) * dy
    prob = np.exp(-0.5 * ((u / 5.0) ** 2 + (v / 2.0) ** 2))

    init_win = (45.0, 30.0, 24.0, 24.0)
    win, iters = slimcv.tracking.mean_shift_track(prob, init_win, max_iters=20, eps=0.5)
    assert 1 <= iters <= 20
    assert abs((win[0] + 0.5 * (win[2] - 1.0)) - cx_true) <= 1.0
    assert abs((win[1] + 0.5 * (win[3] - 1.0)) - cy_true) <= 1.0

    (ell_center, ell_size, angle_deg), box = slimcv.tracking.camshift(prob, init_win, max_iters=20, eps=0.5)
    assert abs(ell_center[0] - cx_true) <= 0.5
    assert abs(ell_center[1] - cy_true) <= 0.5
    assert abs(angle_deg - 35.0) <= 2.5
    assert ell_size[0] > ell_size[1] * 1.8
    assert len(box) == 4 and box[2] > 0 and box[3] > 0
