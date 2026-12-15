import inspect
import numpy as np
import pytest

from slimcv import calib3d


def _rotation_error_rad(R1: np.ndarray, R2: np.ndarray) -> float:
    w = calib3d.so3_log(R1.T @ R2)
    return float(np.linalg.norm(w))


def test_exports_and_signatures():
    expected = [
        "project_points_fisheye",
        "undistort_points_fisheye",
        "calibrate_camera_fisheye",
        "calibrate_stereo",
        "ImuPreintegrator",
        "SfmResult",
        "reconstruct_sfm",
        "direct_align_se3",
    ]
    for name in expected:
        assert hasattr(calib3d, name), f"Missing calib3d.{name}"

    assert list(inspect.signature(calib3d.project_points_fisheye).parameters) == [
        "object_points", "rvec", "tvec", "K", "D",
    ]
    assert list(inspect.signature(calib3d.undistort_points_fisheye).parameters) == [
        "distorted", "K", "D", "R", "P", "max_iters",
    ]
    assert list(inspect.signature(calib3d.calibrate_camera_fisheye).parameters) == [
        "object_points_list", "image_points_list", "image_size", "D", "flags",
    ]
    assert list(inspect.signature(calib3d.calibrate_stereo).parameters) == [
        "object_points_list", "image_points_1", "image_points_2",
        "K1", "D1", "K2", "D2", "image_size", "fix_intrinsics",
    ]
    assert list(inspect.signature(calib3d.reconstruct_sfm).parameters) == [
        "K", "keypoints_list", "pairwise_matches",
        "max_reproj_err", "min_inliers", "ba_iters",
    ]
    assert list(inspect.signature(calib3d.direct_align_se3).parameters) == [
        "rgb0", "depth0", "rgb1", "depth1", "K",
        "init_T", "max_iters", "min_depth", "max_depth",
    ]


def test_fisheye_roundtrip_and_calibration():
    K = np.array([[420.0, 0.0, 324.0], [0.0, 418.0, 238.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    D = np.array([-0.21, 0.055, -0.012, 0.002], dtype=np.float64)

    xs, ys = np.meshgrid(np.linspace(-0.56, 0.56, 9), np.linspace(-0.42, 0.42, 7))
    board = np.column_stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)])

    rvec = np.array([0.18, -0.25, 0.31], dtype=np.float64)
    tvec = np.array([0.08, -0.06, 1.25], dtype=np.float64)

    uv = calib3d.project_points_fisheye(board, rvec, tvec, K, D)
    assert uv.shape == (board.shape[0], 2) and uv.dtype == np.float64

    # Check short/empty D padding
    uv_short = calib3d.project_points_fisheye(board, rvec, tvec, K, D[:2])
    uv_pad = calib3d.project_points_fisheye(board, rvec, tvec, K, [D[0], D[1], 0.0, 0.0])
    np.testing.assert_allclose(uv_short, uv_pad, atol=1e-12)

    uv_empty = calib3d.project_points_fisheye(board, rvec, tvec, K, [])
    uv_zero = calib3d.project_points_fisheye(board, rvec, tvec, K, np.zeros(4))
    np.testing.assert_allclose(uv_empty, uv_zero, atol=1e-12)

    # Undistort roundtrip to normalized rays
    Xc = (calib3d.so3_exp(rvec) @ board.T).T + tvec
    norm_gt = Xc[:, :2] / Xc[:, 2:3]
    norm_est = calib3d.undistort_points_fisheye(uv, K, D)
    np.testing.assert_allclose(norm_est, norm_gt, atol=1e-10)

    # Undistort with R and P rectification
    R_rect = calib3d.so3_exp(np.array([0.03, -0.02, 0.05]))
    P_new = np.array([[380.0, 0.0, 320.0], [0.0, 380.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    rect_px = calib3d.undistort_points_fisheye(uv, K, D, R=R_rect, P=P_new, max_iters=20)
    rays = np.column_stack([norm_gt, np.ones(norm_gt.shape[0])])
    proj_rect = (P_new @ (R_rect @ rays.T)).T
    proj_rect = proj_rect[:, :2] / proj_rect[:, 2:3]
    np.testing.assert_allclose(rect_px, proj_rect, atol=1e-9)

    # Multi-view fisheye calibration
    poses = [
        ([0.25, -0.18, 0.08], [0.04, -0.02, 1.05]),
        ([-0.22, 0.28, -0.12], [-0.09, 0.06, 1.15]),
        ([0.32, 0.20, 0.25], [0.12, 0.08, 1.00]),
        ([-0.28, -0.22, -0.16], [-0.08, -0.10, 1.20]),
        ([0.12, -0.34, 0.19], [0.14, -0.05, 0.98]),
        ([-0.15, 0.31, 0.24], [-0.12, 0.10, 1.10]),
    ]
    obj_list = [board for _ in poses]
    img_list = [
        calib3d.project_points_fisheye(board, np.array(rv), np.array(tv), K, D)
        for rv, tv in poses
    ]
    cal = calib3d.calibrate_camera_fisheye(obj_list, img_list, (640, 480))
    assert cal.converged is True
    assert cal.rms < 1e-4
    np.testing.assert_allclose(cal.camera_matrix, K, atol=1.0)
    np.testing.assert_allclose(cal.dist_coeffs, D, atol=2e-3)


def test_calibrate_stereo_recovery():
    K1 = np.array([[550.0, 0.0, 320.0], [0.0, 548.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    K2 = np.array([[560.0, 0.0, 315.0], [0.0, 558.0, 245.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    D1 = np.array([-0.12, 0.03, 0.001, -0.001], dtype=np.float64)
    D2 = np.array([-0.10, 0.025, -0.001, 0.0015], dtype=np.float64)

    R_gt = calib3d.so3_exp(np.array([0.04, -0.09, 0.03]))
    T_gt = np.array([-0.12, 0.015, 0.02], dtype=np.float64)

    xs, ys = np.meshgrid(np.arange(-3, 4) * 0.08, np.arange(-2, 3) * 0.08)
    board = np.column_stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)])

    cam1_poses = [
        ([0.12, -0.15, 0.05], [0.02, -0.03, 1.10]),
        ([-0.18, 0.22, -0.08], [-0.05, 0.04, 1.25]),
        ([0.25, 0.12, 0.14], [0.08, 0.05, 1.05]),
        ([-0.20, -0.18, 0.10], [-0.04, -0.06, 1.30]),
        ([0.08, 0.25, -0.12], [0.06, -0.02, 1.15]),
    ]
    obj_list, img1_list, img2_list = [], [], []
    for rv1, tv1 in cam1_poses:
        rv1_a = np.array(rv1, dtype=np.float64)
        tv1_a = np.array(tv1, dtype=np.float64)
        R1 = calib3d.so3_exp(rv1_a)
        R2 = R_gt @ R1
        tv2_a = R_gt @ tv1_a + T_gt
        rv2_a = calib3d.so3_log(R2)
        obj_list.append(board)
        img1_list.append(calib3d.project_points(board, rv1_a, tv1_a, K1, D1))
        img2_list.append(calib3d.project_points(board, rv2_a, tv2_a, K2, D2))

    rms, K1_o, D1_o, K2_o, D2_o, R_o, T_o, E_o, F_o = calib3d.calibrate_stereo(
        obj_list, img1_list, img2_list, K1, D1, K2, D2, (640, 480), fix_intrinsics=True
    )
    assert rms < 1e-5
    assert _rotation_error_rad(R_o, R_gt) < 1e-6
    np.testing.assert_allclose(T_o, T_gt, atol=1e-6)

    Tx = np.array([[0.0, -T_o[2], T_o[1]], [T_o[2], 0.0, -T_o[0]], [-T_o[1], T_o[0], 0.0]])
    np.testing.assert_allclose(E_o, Tx @ R_o, atol=1e-10)
    np.testing.assert_allclose(F_o, np.linalg.inv(K2_o).T @ E_o @ np.linalg.inv(K1_o), atol=1e-10)

    # Check epipolar constraint x2^T F x1 = 0 on undistorted pixel projections
    p1_u = calib3d.undistort_points(img1_list[0], K1, D1, P=K1)
    p2_u = calib3d.undistort_points(img2_list[0], K2, D2, P=K2)
    h1 = np.column_stack([p1_u, np.ones(p1_u.shape[0])])
    h2 = np.column_stack([p2_u, np.ones(p2_u.shape[0])])
    epipolar_err = np.sum(h2 * (h1 @ F_o.T), axis=1)
    np.testing.assert_allclose(epipolar_err, 0.0, atol=1e-6)

    # Also test fix_intrinsics=False
    K1_pert = K1 + np.array([[-12.0, 0.0, -4.0], [0.0, -10.0, 3.0], [0.0, 0.0, 0.0]])
    K2_pert = K2 + np.array([[10.0, 0.0, 3.0], [0.0, 12.0, -4.0], [0.0, 0.0, 0.0]])
    rms_f, K1_f, _, K2_f, _, R_f, T_f, _, _ = calib3d.calibrate_stereo(
        obj_list, img1_list, img2_list, K1_pert, D1, K2_pert, D2, (640, 480), fix_intrinsics=False
    )
    assert rms_f < 1e-4
    assert _rotation_error_rad(R_f, R_gt) < 1e-3
    np.testing.assert_allclose(T_f, T_gt, atol=2e-3)
    np.testing.assert_allclose(K1_f, K1, atol=1.5)
    np.testing.assert_allclose(K2_f, K2, atol=1.5)


def test_imu_preintegrator_psd_and_bias_shift():
    bg = np.array([0.01, -0.02, 0.005], dtype=np.float64)
    ba = np.array([0.05, -0.03, 0.02], dtype=np.float64)
    grav = np.array([0.0, 0.0, -9.81], dtype=np.float64)

    imu = calib3d.ImuPreintegrator(0.01, 0.1, 1e-4, 1e-3, bg, ba, grav)
    K = 100
    dt = 0.01
    t = np.arange(K, dtype=np.float64) * dt
    gyros = np.column_stack([0.25 * np.cos(t), -0.18 * np.sin(t), np.full(K, 0.30)]) + bg
    accels = np.column_stack([0.4 * np.sin(2.0 * t), -0.3 * np.cos(2.0 * t), 9.81 + 0.2 * np.sin(t)]) + ba
    dts = np.full(K, dt, dtype=np.float64)

    imu.integrate_batch(gyros, accels, dts)
    assert abs(imu.dt_sum - 1.0) < 1e-12
    assert imu.delta_R.shape == (3, 3)
    assert imu.delta_p.shape == (3,)
    assert imu.delta_v.shape == (3,)
    np.testing.assert_allclose(imu.delta_R.T @ imu.delta_R, np.eye(3), atol=1e-12)

    cov = imu.covariance
    assert cov.shape == (9, 9)
    np.testing.assert_allclose(cov, cov.T, atol=1e-14)
    eigvals = np.linalg.eigvalsh(cov)
    assert np.all(eigvals > 0.0)

    jacs = imu.jacobians()
    assert set(jacs.keys()) == {"dR_dbg", "dv_dba", "dv_dbg", "dp_dba", "dp_dbg"}
    for mat in jacs.values():
        assert mat.shape == (3, 3)

    R_i = calib3d.so3_exp(np.array([0.1, -0.2, 0.3]))
    p_i = np.array([1.0, -0.5, 0.2])
    v_i = np.array([0.5, 0.2, -0.1])
    R_j, p_j, v_j = imu.predict(R_i, p_i, v_i)
    res0 = imu.residual(R_i, p_i, v_i, R_j, p_j, v_j)
    assert res0.shape == (9,)
    np.testing.assert_allclose(res0, 0.0, atol=1e-12)

    # First-order bias shift test
    dbg = np.array([0.002, -0.0015, 0.001])
    dba = np.array([0.01, -0.008, 0.006])
    imu_pert = calib3d.ImuPreintegrator(0.01, 0.1, 1e-4, 1e-3, bg + dbg, ba + dba, grav)
    imu_pert.integrate_batch(gyros, accels, dts)
    R_ex, p_ex, v_ex = imu_pert.predict(R_i, p_i, v_i)
    R_lin, p_lin, v_lin = imu.predict(R_i, p_i, v_i, dbg=dbg, dba=dba)
    assert _rotation_error_rad(R_ex, R_lin) < 1e-5
    np.testing.assert_allclose(v_ex, v_lin, atol=2e-5)
    np.testing.assert_allclose(p_ex, p_lin, atol=2e-5)

    imu.reset()
    assert imu.dt_sum == 0.0
    np.testing.assert_allclose(imu.covariance, 0.0, atol=1e-15)


def test_reconstruct_sfm_multiview():
    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    rng = np.random.default_rng(123)
    n_pts = 45
    pts3d = np.column_stack([
        rng.uniform(-1.4, 1.4, n_pts),
        rng.uniform(-1.0, 1.0, n_pts),
        rng.uniform(3.5, 6.0, n_pts),
    ])

    n_views = 5
    keypoints_list = []
    for v in range(n_views):
        ang = 0.14 * (v - 2.0)
        rvec = np.array([0.03 * v, ang, -0.02 * v], dtype=np.float64)
        R = calib3d.so3_exp(rvec)
        C = np.array([0.65 * v, 0.1 * np.sin(v), 0.0], dtype=np.float64)
        tvec = -(R @ C)
        uv = calib3d.project_points(pts3d, rvec, tvec, K)
        keypoints_list.append(uv)

    pairwise_matches = []
    idx = np.arange(n_pts, dtype=np.int64)
    base_matches = np.column_stack([idx, idx])
    for i in range(n_views):
        for j in range(i + 1, n_views):
            pairwise_matches.append((i, j, base_matches))

    res = calib3d.reconstruct_sfm(K, keypoints_list, pairwise_matches,
                                  max_reproj_err=3.0, min_inliers=12, ba_iters=30)
    assert isinstance(res, calib3d.SfmResult)
    assert res.poses.shape == (n_views, 4, 4) and res.poses.dtype == np.float64
    assert res.points3d.ndim == 2 and res.points3d.shape[1] == 3
    assert res.camera_indices.dtype == np.int64 and res.point_indices.dtype == np.int64
    assert res.registered_views.dtype == np.int64
    assert list(res.registered_views) == [0, 1, 2, 3, 4]
    assert res.points3d.shape[0] >= 40
    assert res.reproj_rmse < 0.5


def test_direct_align_se3_rgbd():
    H, W = 120, 160
    K = np.array([[150.0, 0.0, 80.0], [0.0, 150.0, 60.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    def render_rgbd(T_cw: np.ndarray):
        R = T_cw[:3, :3]
        t = T_cw[:3, 3]
        C = -(R.T @ t)
        u_grid, v_grid = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
        xc = (u_grid - K[0, 2]) / K[0, 0]
        yc = (v_grid - K[1, 2]) / K[1, 1]
        dirs = np.stack([xc, yc, np.ones_like(xc)], axis=-1) @ R  # R^T * d_cam
        lo = np.full((H, W), 0.2, dtype=np.float64)
        hi = np.full((H, W), 5.0, dtype=np.float64)
        for _ in range(36):
            mid = 0.5 * (lo + hi)
            xw = C[0] + mid * dirs[..., 0]
            yw = C[1] + mid * dirs[..., 1]
            zw = C[2] + mid * dirs[..., 2]
            surf_z = 2.0 + 0.30 * np.sin(1.4 * xw) * np.cos(1.1 * yw)
            mask = zw < surf_z
            lo = np.where(mask, mid, lo)
            hi = np.where(mask, hi, mid)
        s = 0.5 * (lo + hi)
        xw = C[0] + s * dirs[..., 0]
        yw = C[1] + s * dirs[..., 1]
        gray = (
            0.5
            + 0.22 * np.sin(4.2 * xw) * np.cos(3.6 * yw)
            + 0.18 * np.cos(6.5 * xw + 4.8 * yw)
            + 0.08 * np.sin(9.0 * xw - 7.0 * yw)
        )
        return gray, s

    T0 = np.eye(4, dtype=np.float64)
    T_gt = calib3d.se3_exp(np.array([0.035, -0.025, 0.04, 0.015, -0.02, 0.018], dtype=np.float64))
    g0, d0 = render_rgbd(T0)
    g1, d1 = render_rgbd(T_gt)

    T_est, rmse, valid_px = calib3d.direct_align_se3(g0, d0, g1, d1, K, max_iters=25)
    assert T_est.shape == (4, 4) and T_est.dtype == np.float64
    assert isinstance(valid_px, int) and valid_px > 5000
    assert rmse < 0.01
    t_err = float(np.linalg.norm(T_est[:3, 3] - T_gt[:3, 3]))
    r_err_deg = _rotation_error_rad(T_est[:3, :3], T_gt[:3, :3]) * (180.0 / np.pi)
    assert t_err < 1e-3, f"translation error {t_err} m >= 1 mm"
    assert r_err_deg < 0.2, f"rotation error {r_err_deg} deg >= 0.2 deg"

    # Also test uint8 RGB 3-channel input
    rgb0_u8 = np.repeat((np.clip(g0, 0.0, 1.0) * 255.0).round().astype(np.uint8)[..., None], 3, axis=-1)
    rgb1_u8 = np.repeat((np.clip(g1, 0.0, 1.0) * 255.0).round().astype(np.uint8)[..., None], 3, axis=-1)
    T_u8, _, valid_u8 = calib3d.direct_align_se3(rgb0_u8, d0, rgb1_u8, d1, K, max_iters=25)
    assert valid_u8 > 5000
    assert float(np.linalg.norm(T_u8[:3, 3] - T_gt[:3, 3])) < 2e-3
    assert _rotation_error_rad(T_u8[:3, :3], T_gt[:3, :3]) * (180.0 / np.pi) < 0.3
