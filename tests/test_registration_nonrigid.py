"""Tests for multiresolution nonrigid registration APIs."""
import inspect
import numpy as np
import pytest

import slimcv
import slimcv.registration as reg


def _smooth_pattern(x: np.ndarray, y: np.ndarray, cx: float, cy: float) -> np.ndarray:
    dx = (x - cx) / 14.0
    dy = (y - cy) / 14.0
    env = np.exp(-0.12 * (dx ** 2 + dy ** 2))
    return env * (
        0.55
        + 0.35 * np.sin(dx * 1.9 + 0.3) * np.cos(dy * 1.7 - 0.2)
        + 0.20 * np.cos(0.9 * dx - 1.2 * dy)
    )


def _min_jacobian_det(disp_y: np.ndarray, disp_x: np.ndarray, margin: int = 2) -> float:
    dux_dx = 0.5 * (disp_x[margin:-margin, margin + 1 : -margin + 1] - disp_x[margin:-margin, margin - 1 : -margin - 1])
    dux_dy = 0.5 * (disp_x[margin + 1 : -margin + 1, margin:-margin] - disp_x[margin - 1 : -margin - 1, margin:-margin])
    duy_dx = 0.5 * (disp_y[margin:-margin, margin + 1 : -margin + 1] - disp_y[margin:-margin, margin - 1 : -margin - 1])
    duy_dy = 0.5 * (disp_y[margin + 1 : -margin + 1, margin:-margin] - disp_y[margin - 1 : -margin - 1, margin:-margin])
    det = (1.0 + dux_dx) * (1.0 + duy_dy) - dux_dy * duy_dx
    return float(np.min(det))


def _make_smooth_warp_pair(h: int = 80, w: int = 80, amp: float = 3.0):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    cx = 0.5 * (w - 1)
    cy = 0.5 * (h - 1)
    sig = 0.22 * min(h, w)
    fixed = _smooth_pattern(xx, yy, cx, cy)
    rx = (xx - cx) / sig
    ry = (yy - cy) / sig
    g = np.exp(-0.5 * (rx ** 2 + ry ** 2))
    gt_dx = amp * g * np.sin(rx * 1.4)
    gt_dy = amp * g * np.cos(ry * 1.2) * 0.85

    # Invert gt displacement via fixed-point iteration so moving(x + gt(x)) == fixed(x)
    inv_x = -gt_dx.copy()
    inv_y = -gt_dy.copy()
    gt_pair = np.stack([gt_dy, gt_dx], axis=-1)
    for _ in range(20):
        sampled = slimcv.transform.remap(
            gt_pair, yy + inv_y, xx + inv_x, order=3, mode="nearest", prefilter=False
        )
        inv_y = -sampled[..., 0]
        inv_x = -sampled[..., 1]

    moving = _smooth_pattern(xx + inv_x, yy + inv_y, cx, cy)
    return fixed, moving, gt_dy, gt_dx


def test_nonrigid_signatures():
    sig_mi = inspect.signature(reg.register_mattes_mi)
    assert list(sig_mi.parameters.keys()) == [
        "fixed", "moving", "transform", "num_bins", "levels", "max_iters", "tol"
    ]
    sig_ffd = inspect.signature(reg.register_bspline_ffd)
    assert list(sig_ffd.parameters.keys()) == [
        "fixed", "moving", "grid_spacing", "metric", "reg_weight", "levels", "max_iters"
    ]
    sig_dem = inspect.signature(reg.register_demons)
    assert list(sig_dem.parameters.keys()) == [
        "fixed", "moving", "diffeomorphic", "sigma_fluid", "sigma_diff", "levels", "max_iters", "max_step"
    ]
    sig_syn = inspect.signature(reg.register_syn)
    assert list(sig_syn.parameters.keys()) == [
        "fixed", "moving", "sigma_grad", "sigma_total", "levels", "max_iters", "step_size"
    ]


@pytest.mark.parametrize("transform", ["translation", "rigid", "affine"])
def test_mattes_mi_contrast_inverted_multimodal(transform):
    h, w = 96, 96
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    cx, cy = 0.5 * (w - 1), 0.5 * (h - 1)
    fixed = _smooth_pattern(xx, yy, cx, cy)

    if transform == "translation":
        M_gt = np.array([[1.0, 0.0, 3.2], [0.0, 1.0, -2.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    elif transform == "rigid":
        theta = 0.14
        ct, st = np.cos(theta), np.sin(theta)
        tx, ty = 3.5, -2.8
        M_gt = np.array(
            [
                [ct, -st, cx + tx - ct * cx + st * cy],
                [st, ct, cy + ty - st * cx - ct * cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
    else:
        a00, a01, a10, a11 = 1.05, -0.08, 0.06, 0.96
        tx, ty = 2.4, -2.1
        M_gt = np.array(
            [
                [a00, a01, cx + tx - a00 * cx - a01 * cy],
                [a10, a11, cy + ty - a10 * cx - a11 * cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    inv_M = np.linalg.inv(M_gt)
    ix = inv_M[0, 0] * xx + inv_M[0, 1] * yy + inv_M[0, 2]
    iy = inv_M[1, 0] * xx + inv_M[1, 1] * yy + inv_M[1, 2]
    warped_src = _smooth_pattern(ix, iy, cx, cy)
    # Contrast-inverted + nonlinear intensity remapping
    moving = 200.0 * (1.0 - warped_src ** 2)

    res = reg.register_mattes_mi(
        fixed, moving, transform=transform, num_bins=32, levels=3, max_iters=100, tol=1e-6
    )
    assert set(res.keys()) == {"matrix", "mi", "warped", "converged"}
    assert res["matrix"].shape == (3, 3)
    assert res["matrix"].dtype == np.float64
    assert res["warped"].shape == fixed.shape
    assert res["warped"].dtype == np.float64
    assert res["mi"] >= 0.0
    assert res["mi"] > 0.3
    assert isinstance(res["converged"], bool)
    if transform == "affine":
        np.testing.assert_allclose(res["matrix"][:2, :2], M_gt[:2, :2], atol=0.05)
        np.testing.assert_allclose(res["matrix"][2, :], M_gt[2, :], atol=1e-12)
        c_act = (res["matrix"] @ np.array([cx, cy, 1.0]))[:2]
        c_gt = (M_gt @ np.array([cx, cy, 1.0]))[:2]
        np.testing.assert_allclose(c_act, c_gt, atol=0.25)
    else:
        np.testing.assert_allclose(res["matrix"], M_gt, atol=0.3)


@pytest.mark.parametrize("metric", ["ssd", "ncc", "mi"])
def test_bspline_ffd_recovery(metric):
    fixed, moving, _, _ = _make_smooth_warp_pair(80, 80, amp=3.0)
    sl = slice(10, -10)
    init_rmse = float(np.sqrt(np.mean((fixed[sl, sl] - moving[sl, sl]) ** 2)))

    warped, disp_y, disp_x = reg.register_bspline_ffd(
        fixed, moving, grid_spacing=12, metric=metric, reg_weight=0.01, levels=3, max_iters=60
    )
    assert warped.shape == fixed.shape and warped.dtype == np.float64
    assert disp_y.shape == fixed.shape and disp_y.dtype == np.float64
    assert disp_x.shape == fixed.shape and disp_x.dtype == np.float64

    final_rmse = float(np.sqrt(np.mean((fixed[sl, sl] - warped[sl, sl]) ** 2)))
    min_det = _min_jacobian_det(disp_y, disp_x, margin=2)
    assert min_det > 0.0
    if metric == "mi":
        assert final_rmse < 0.7 * init_rmse
    else:
        assert final_rmse < 0.25 * init_rmse


@pytest.mark.parametrize("diffeomorphic", [True, False])
def test_demons_recovery(diffeomorphic):
    fixed, moving, _, _ = _make_smooth_warp_pair(80, 80, amp=3.0)
    sl = slice(10, -10)
    init_rmse = float(np.sqrt(np.mean((fixed[sl, sl] - moving[sl, sl]) ** 2)))

    warped, disp_y, disp_x = reg.register_demons(
        fixed, moving, diffeomorphic=diffeomorphic, sigma_fluid=1.0, sigma_diff=2.0,
        levels=3, max_iters=40, max_step=2.0
    )
    assert warped.shape == fixed.shape and warped.dtype == np.float64
    assert disp_y.shape == fixed.shape and disp_y.dtype == np.float64
    assert disp_x.shape == fixed.shape and disp_x.dtype == np.float64

    final_rmse = float(np.sqrt(np.mean((fixed[sl, sl] - warped[sl, sl]) ** 2)))
    assert final_rmse < 0.3 * init_rmse
    if diffeomorphic:
        assert _min_jacobian_det(disp_y, disp_x, margin=2) > 0.0


def test_syn_symmetric_and_inverse_consistent():
    fixed, moving, _, _ = _make_smooth_warp_pair(80, 80, amp=3.0)
    sl = slice(10, -10)
    init_rmse = float(np.sqrt(np.mean((fixed[sl, sl] - moving[sl, sl]) ** 2)))

    res = reg.register_syn(
        fixed, moving, sigma_grad=3.0, sigma_total=0.5, levels=3, max_iters=35, step_size=0.25
    )
    assert set(res.keys()) == {"warped_moving", "warped_fixed", "forward_flow", "inverse_flow"}
    wm = res["warped_moving"]
    wf = res["warped_fixed"]
    fwd = res["forward_flow"]
    inv = res["inverse_flow"]

    assert wm.shape == fixed.shape and wm.dtype == np.float64
    assert wf.shape == fixed.shape and wf.dtype == np.float64
    assert fwd.shape == (2, fixed.shape[0], fixed.shape[1]) and fwd.dtype == np.float64
    assert inv.shape == (2, fixed.shape[0], fixed.shape[1]) and inv.dtype == np.float64

    rmse_m = float(np.sqrt(np.mean((fixed[sl, sl] - wm[sl, sl]) ** 2)))
    rmse_f = float(np.sqrt(np.mean((moving[sl, sl] - wf[sl, sl]) ** 2)))
    assert rmse_m < 0.3 * init_rmse
    assert rmse_f < 0.3 * init_rmse

    assert _min_jacobian_det(fwd[0], fwd[1], margin=2) > 0.0
    assert _min_jacobian_det(inv[0], inv[1], margin=2) > 0.0

    # Inverse consistency: inv(x + fwd(x)) + fwd(x) < 0.5 px
    h, w = fixed.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    inv_hwc = np.stack([inv[0], inv[1]], axis=-1)
    sampled = slimcv.transform.remap(
        inv_hwc, yy + fwd[0], xx + fwd[1], order=3, mode="nearest", prefilter=False
    )
    ic_err = np.hypot(fwd[0] + sampled[..., 0], fwd[1] + sampled[..., 1])
    assert float(np.max(ic_err[8:-8, 8:-8])) < 0.5


def test_nonrigid_rgb_and_validation():
    fixed, moving, _, _ = _make_smooth_warp_pair(48, 48, amp=2.0)
    fixed_rgb = np.stack([fixed, fixed * 0.8, fixed * 0.5], axis=-1)
    moving_rgb = np.stack([moving, moving * 0.8, moving * 0.5], axis=-1)

    res_mi = reg.register_mattes_mi(fixed_rgb, moving_rgb, transform="translation", levels=2, max_iters=30)
    assert res_mi["warped"].shape == fixed_rgb.shape

    warped_ffd, dy, dx = reg.register_bspline_ffd(fixed_rgb, moving_rgb, grid_spacing=12, levels=2, max_iters=20)
    assert warped_ffd.shape == fixed_rgb.shape
    assert dy.shape == (48, 48) and dx.shape == (48, 48)

    res_syn = reg.register_syn(fixed_rgb, moving_rgb, levels=2, max_iters=15)
    assert res_syn["warped_moving"].shape == fixed_rgb.shape
    assert res_syn["warped_fixed"].shape == fixed_rgb.shape

    # Constant image edge case
    zeros = np.zeros((32, 32), dtype=np.float64)
    c_res = reg.register_mattes_mi(zeros, zeros)
    assert c_res["mi"] == 0.0
    assert c_res["converged"] is True

    # Invalid arguments
    with pytest.raises(ValueError):
        reg.register_mattes_mi(fixed, moving, transform="invalid")
    with pytest.raises(ValueError):
        reg.register_bspline_ffd(fixed, moving, metric="invalid")
    with pytest.raises(ValueError):
        reg.register_demons(fixed, np.zeros((32, 32), dtype=np.float64))
    bad = fixed.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        reg.register_syn(bad, moving)
