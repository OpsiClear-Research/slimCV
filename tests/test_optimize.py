"""Tests for slimcv.optimize (LM, L-BFGS / L-BFGS-B, and Schur-complement BA)."""
import numpy as np
import pytest

import slimcv as cv


def _rodrigues_rotate(r: np.ndarray, pts: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(r))
    if theta < 1e-12:
        # First-order + second-order Taylor
        k = r
        cross1 = np.cross(k, pts)
        cross2 = np.cross(k, cross1)
        return pts + cross1 + 0.5 * cross2
    k = r / theta
    c = np.cos(theta)
    s = np.sin(theta)
    return (
        pts * c
        + np.cross(k, pts) * s
        + np.outer(pts @ k, k) * (1.0 - c)
    )


def _rosen_residuals(x: np.ndarray) -> np.ndarray:
    return np.concatenate([10.0 * (x[1:] - x[:-1] ** 2), 1.0 - x[:-1]])


def _rosen_jac(x: np.ndarray) -> np.ndarray:
    n = x.shape[0]
    m = 2 * (n - 1)
    J = np.zeros((m, n), dtype=np.float64)
    for i in range(n - 1):
        J[i, i] = -20.0 * x[i]
        J[i, i + 1] = 10.0
        J[(n - 1) + i, i] = -1.0
    return J


def _rosen_value_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
    t1 = x[1:] - x[:-1] ** 2
    t2 = 1.0 - x[:-1]
    val = float(np.sum(100.0 * t1 ** 2 + t2 ** 2))
    grad = np.zeros_like(x, dtype=np.float64)
    grad[:-1] += -400.0 * x[:-1] * t1 - 2.0 * t2
    grad[1:] += 200.0 * t1
    return val, grad


@pytest.mark.parametrize("dim", [2, 10])
@pytest.mark.parametrize("use_analytic_jac", [True, False])
def test_least_squares_rosenbrock(dim, use_analytic_jac):
    x0 = np.full(dim, -0.5, dtype=np.float64)
    x0[0] = -1.2
    jac = _rosen_jac if use_analytic_jac else None
    res = cv.optimize.least_squares(_rosen_residuals, x0, jac=jac, max_nfev=250)
    assert res.converged and res.success
    np.testing.assert_allclose(res.x, np.ones(dim), rtol=1e-5, atol=1e-5)
    assert res.cost < 1e-10


def test_least_squares_bounded():
    x0 = np.array([-1.2, 1.0], dtype=np.float64)
    res = cv.optimize.least_squares(
        _rosen_residuals,
        x0,
        jac=_rosen_jac,
        bounds=([-2.0, -2.0], [0.5, 2.0]),
        max_nfev=200,
    )
    assert res.converged
    np.testing.assert_allclose(res.x, np.array([0.5, 0.25]), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("dim", [2, 10])
@pytest.mark.parametrize("jac_mode", [True, False, "separate"])
def test_minimize_lbfgs_rosenbrock(dim, jac_mode):
    x0 = np.zeros(dim, dtype=np.float64)
    x0[0] = -1.2
    if jac_mode == "separate":
        res = cv.optimize.minimize_lbfgs(
            lambda x: _rosen_value_and_grad(x)[0],
            x0,
            jac=lambda x: _rosen_value_and_grad(x)[1],
            max_iter=400,
        )
    elif jac_mode is False:
        res = cv.optimize.minimize_lbfgs(
            lambda x: _rosen_value_and_grad(x)[0],
            x0,
            jac=False,
            max_iter=400,
        )
    else:
        res = cv.optimize.minimize_lbfgs(_rosen_value_and_grad, x0, max_iter=400)
    assert res.converged and res.success
    np.testing.assert_allclose(res.x, np.ones(dim), rtol=1e-4, atol=1e-4)


def test_minimize_lbfgs_retained_trials_and_aliased_gradients():
    x0 = np.zeros(2)
    target = np.array([0.25, -0.125])
    weights = np.array([20.0, 3.0])
    retained = []

    def objective(x):
        # The caller may use each trial array as its gradient buffer, even
        # for rejected trials outside the objective's finite domain.
        if x[0] > 0.5:
            value = np.inf
            x.fill(np.nan)
        else:
            x -= target
            value = 0.5 * np.dot(x, weights * x)
            x *= weights
        retained.append((x, x.copy()))
        return value, x

    res = cv.optimize.minimize_lbfgs(objective, x0, m=1, ftol=0.0, gtol=1e-9)
    assert res.converged and res.grad_norm <= 1e-9
    assert res.nfev == len(retained)
    np.testing.assert_allclose(res.x, target, rtol=0, atol=1e-9)
    np.testing.assert_array_equal(x0, np.zeros(2))
    for array, snapshot in retained:
        np.testing.assert_array_equal(array, snapshot)


@pytest.mark.parametrize("dim", [2, 10])
def test_minimize_lbfgs_bounded(dim):
    x0 = np.full(dim, -0.5, dtype=np.float64)
    x0[0] = -1.2
    res = cv.optimize.minimize_lbfgs(
        _rosen_value_and_grad,
        x0,
        bounds=(-2.0, 0.5),
        gtol=1e-8,
        max_iter=400,
    )
    assert res.converged
    assert res.grad_norm <= 1e-5
    assert np.all(res.x >= -2.0 - 1e-12) and np.all(res.x <= 0.5 + 1e-12)
    if dim == 2:
        np.testing.assert_allclose(res.x, np.array([0.5, 0.25]), rtol=1e-4, atol=1e-4)
    else:
        np.testing.assert_allclose(res.x[0], 0.5, atol=1e-4)


@pytest.mark.parametrize("loss", ["huber", "soft_l1", "cauchy", "tukey"])
def test_least_squares_robust_curve_fit_outliers(loss):
    rng = np.random.default_rng(42)
    t = np.linspace(0.0, 4.0, 40)
    true_params = np.array([2.5, -0.7, 0.5])
    y = true_params[0] * np.exp(true_params[1] * t) + true_params[2]
    y += rng.normal(0.0, 0.02, size=t.shape)

    # 30% wild outliers
    outlier_idx = np.arange(0, 40, 3)[:12]
    y[outlier_idx] += np.where(np.arange(outlier_idx.size) % 2 == 0, 15.0, -12.0)

    def fun(p):
        return p[0] * np.exp(p[1] * t) + p[2] - y

    def jac(p):
        e = np.exp(p[1] * t)
        return np.column_stack([e, p[0] * t * e, np.ones_like(t)])

    x0 = np.array([1.5, -0.3, 0.0])
    res_linear = cv.optimize.least_squares(fun, x0, jac=jac, loss="linear")
    assert np.linalg.norm(res_linear.x - true_params) > 0.5

    res_robust = cv.optimize.least_squares(
        fun, x0, jac=jac, loss=loss, f_scale=0.25, max_nfev=200
    )
    assert res_robust.converged
    np.testing.assert_allclose(res_robust.x, true_params, atol=0.15)


@pytest.mark.parametrize("threads", [1, 4])
def test_schur_bundle_adjustment_10_cams_200_pts(threads):
    rng = np.random.default_rng(777)
    n_cams = 10
    n_points = 200
    intrinsics = np.array([800.0, 800.0, 320.0, 240.0], dtype=np.float64)

    true_poses = np.zeros((n_cams, 6), dtype=np.float64)
    for c in range(n_cams):
        true_poses[c, 0] = 0.02 * np.sin(c)
        true_poses[c, 1] = 0.06 * (c - 4.5)
        true_poses[c, 2] = 0.01 * np.cos(c)
        true_poses[c, 3] = -0.35 * (c - 4.5)
        true_poses[c, 4] = 0.15 * np.sin(0.5 * c)
        true_poses[c, 5] = 0.2 * np.cos(0.4 * c)

    true_pts = np.column_stack([
        rng.uniform(-2.5, 2.5, size=n_points),
        rng.uniform(-2.5, 2.5, size=n_points),
        rng.uniform(6.0, 12.0, size=n_points),
    ])

    cam_idx_list = []
    pt_idx_list = []
    uv_list = []
    for c in range(n_cams):
        pts_cam = _rodrigues_rotate(true_poses[c, :3], true_pts) + true_poses[c, 3:]
        u = intrinsics[0] * (pts_cam[:, 0] / pts_cam[:, 2]) + intrinsics[2]
        v = intrinsics[1] * (pts_cam[:, 1] / pts_cam[:, 2]) + intrinsics[3]
        uv = np.column_stack([u, v]) + rng.normal(0.0, 0.25, size=(n_points, 2))
        cam_idx_list.append(np.full(n_points, c, dtype=np.int64))
        pt_idx_list.append(np.arange(n_points, dtype=np.int64))
        uv_list.append(uv)

    obs_cam_idx = np.concatenate(cam_idx_list)
    obs_pt_idx = np.concatenate(pt_idx_list)
    obs_uv = np.vstack(uv_list)

    init_poses = true_poses.copy()
    init_poses[1:, :3] += rng.normal(0.0, 0.012, size=(n_cams - 1, 3))
    init_poses[1:, 3:] += rng.normal(0.0, 0.04, size=(n_cams - 1, 3))
    init_pts = true_pts + rng.normal(0.0, 0.08, size=true_pts.shape)

    cv.set_num_threads(threads)
    try:
        res = cv.optimize.schur_bundle_adjust(
            init_poses,
            init_pts,
            obs_cam_idx,
            obs_pt_idx,
            obs_uv,
            intrinsics,
            fixed_cams=1,
            loss="huber",
            f_scale=2.0,
            max_iters=50,
        )
    finally:
        cv.set_num_threads(1)

    assert res.initial_rmse > 3.0
    assert res.final_rmse < 0.5
    assert res.cam_poses.shape == (n_cams, 6)
    assert res.points_3d.shape == (n_points, 3)
    np.testing.assert_allclose(res.cam_poses[0], init_poses[0], atol=1e-12)


def test_schur_bundle_adjustment_per_camera_intrinsics_and_gauge_free():
    rng = np.random.default_rng(99)
    n_cams = 5
    n_points = 40
    intrinsics = np.tile(np.array([750.0, 760.0, 320.0, 240.0]), (n_cams, 1))
    intrinsics[:, 0] += np.linspace(-20.0, 20.0, n_cams)

    true_poses = np.zeros((n_cams, 6), dtype=np.float64)
    true_poses[:, 1] = np.linspace(-0.15, 0.15, n_cams)
    true_poses[:, 3] = np.linspace(-0.8, 0.8, n_cams)

    true_pts = np.column_stack([
        rng.uniform(-1.5, 1.5, size=n_points),
        rng.uniform(-1.5, 1.5, size=n_points),
        rng.uniform(5.0, 9.0, size=n_points),
    ])

    obs_cam_idx = np.repeat(np.arange(n_cams, dtype=np.int64), n_points)
    obs_pt_idx = np.tile(np.arange(n_points, dtype=np.int64), n_cams)
    uv = np.zeros((n_cams * n_points, 2), dtype=np.float64)
    for c in range(n_cams):
        pts_cam = _rodrigues_rotate(true_poses[c, :3], true_pts) + true_poses[c, 3:]
        s = slice(c * n_points, (c + 1) * n_points)
        uv[s, 0] = intrinsics[c, 0] * (pts_cam[:, 0] / pts_cam[:, 2]) + intrinsics[c, 2]
        uv[s, 1] = intrinsics[c, 1] * (pts_cam[:, 1] / pts_cam[:, 2]) + intrinsics[c, 3]

    init_poses = true_poses + rng.normal(0.0, 0.015, size=true_poses.shape)
    init_pts = true_pts + rng.normal(0.0, 0.08, size=true_pts.shape)

    res = cv.optimize.schur_bundle_adjust(
        init_poses, init_pts, obs_cam_idx, obs_pt_idx, uv, intrinsics,
        fixed_cams=0, loss="cauchy", f_scale=2.0, max_iters=50,
    )
    assert res.initial_rmse > 3.0
    assert res.final_rmse < 0.2


def test_optimize_validation_errors():
    with pytest.raises((ValueError, RuntimeError)):
        cv.optimize.least_squares(_rosen_residuals, np.array([0.0, 0.0]), loss="unknown")
    with pytest.raises((ValueError, RuntimeError)):
        cv.optimize.least_squares(_rosen_residuals, np.array([0.0, 0.0]), bounds=([2.0, 0.0], [1.0, 1.0]))
