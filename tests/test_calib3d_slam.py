import inspect
import numpy as np
import pytest

import slimcv
from slimcv import calib3d, feature


def _rotation_error(R1: np.ndarray, R2: np.ndarray) -> float:
    w = calib3d.so3_log(R1.T @ R2)
    return float(np.linalg.norm(w))


def _sim3_matrix(s: float, rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = s * calib3d.so3_exp(rvec)
    T[:3, 3] = tvec
    return T


def test_signatures_and_exports():
    expected = [
        "PoseGraphResult",
        "optimize_pose_graph",
        "project_points_omni",
        "undistort_points_omni",
        "calibrate_camera_omni",
        "calibrate_hand_eye",
        "detect_charuco_corners",
        "estimate_pose_charuco_board",
    ]
    for name in expected:
        assert hasattr(calib3d, name), f"Missing calib3d.{name}"

    assert list(inspect.signature(calib3d.optimize_pose_graph).parameters) == [
        "init_poses", "edges", "relative_poses", "information", "mode",
        "fixed_nodes", "loss", "f_scale", "max_iters", "tol",
    ]
    assert list(inspect.signature(calib3d.project_points_omni).parameters) == [
        "points_3d", "rvec", "tvec", "K", "xi", "dist_coeffs", "return_jacobian",
    ]
    assert list(inspect.signature(calib3d.undistort_points_omni).parameters) == [
        "points_2d", "K", "xi", "dist_coeffs", "max_iters", "tol",
    ]
    assert list(inspect.signature(calib3d.calibrate_camera_omni).parameters) == [
        "object_points_list", "image_points_list", "image_size",
        "init_K", "init_xi", "max_iters",
    ]
    assert list(inspect.signature(calib3d.calibrate_hand_eye).parameters) == [
        "R_gripper2base", "t_gripper2base", "R_target2cam", "t_target2cam", "method",
    ]
    assert list(inspect.signature(calib3d.detect_charuco_corners).parameters) == [
        "image", "marker_corners", "marker_ids",
        "squares_x", "squares_y", "square_length", "marker_length", "subpix_win",
    ]
    assert list(inspect.signature(calib3d.estimate_pose_charuco_board).parameters) == [
        "charuco_corners", "charuco_ids",
        "squares_x", "squares_y", "square_length", "marker_length", "K", "dist_coeffs",
    ]


def test_optimize_pose_graph_se3_and_sim3():
    rng = np.random.default_rng(7)
    n = 6
    true_poses = np.zeros((n, 4, 4), dtype=np.float64)
    for i in range(n):
        ang = 2.0 * np.pi * i / n
        xi = np.array([2.0 * np.cos(ang), 2.0 * np.sin(ang), 0.1 * i,
                       0.04 * np.sin(ang), -0.05 * np.cos(ang), 0.25 * ang])
        true_poses[i] = calib3d.se3_exp(xi)

    edges = []
    rel_poses = []
    for i in range(n - 1):
        edges.append([i, i + 1])
        rel_poses.append(np.linalg.inv(true_poses[i]) @ true_poses[i + 1])
    edges.append([n - 1, 0])
    rel_poses.append(np.linalg.inv(true_poses[n - 1]) @ true_poses[0])
    edges.append([0, 3])
    rel_poses.append(np.linalg.inv(true_poses[0]) @ true_poses[3])

    edges_arr = np.array(edges, dtype=np.int32)
    rel_arr = np.array(rel_poses, dtype=np.float64)
    info = np.broadcast_to(np.eye(6) * 10.0, (len(edges), 6, 6)).copy()

    init_poses = true_poses.copy()
    for i in range(1, n):
        init_poses[i] = init_poses[i] @ calib3d.se3_exp(rng.normal(0.0, 0.06, size=6))

    res = calib3d.optimize_pose_graph(
        init_poses, edges_arr, rel_arr, information=info,
        mode="se3", fixed_nodes=[0], loss="linear", max_iters=50, tol=1e-10
    )
    assert isinstance(res, calib3d.PoseGraphResult)
    assert res.poses.shape == (n, 4, 4) and res.poses.dtype == np.float64
    assert res.scales.shape == (n,) and res.scales.dtype == np.float64
    assert res.converged is True
    assert res.final_cost < 1e-12
    assert res.final_cost < res.initial_cost
    assert res.iterations >= 1
    np.testing.assert_allclose(res.scales, 1.0, atol=1e-12)
    np.testing.assert_allclose(res.poses, true_poses, atol=1e-6)

    # Sim(3) test with scale drift
    true_scales = np.exp(0.07 * np.arange(n, dtype=np.float64))
    true_sim3 = np.array([
        _sim3_matrix(true_scales[i], np.array([0.05, -0.04, 0.1 * i]), np.array([0.7 * i, 0.2 * np.sin(i), -0.1]))
        for i in range(n)
    ])
    rel_sim3 = np.array([np.linalg.inv(true_sim3[i]) @ true_sim3[j] for i, j in edges], dtype=np.float64)
    init_sim3 = true_sim3.copy()
    for i in range(1, n):
        init_sim3[i] = init_sim3[i] @ _sim3_matrix(0.92, np.array([0.04, -0.03, 0.05]), np.array([0.06, -0.05, 0.04]))

    res_sim = calib3d.optimize_pose_graph(
        init_sim3, edges_arr, rel_sim3, mode="sim3", loss="huber", f_scale=1.0, max_iters=60, tol=1e-10
    )
    assert res_sim.converged is True
    assert res_sim.final_cost < 1e-10
    np.testing.assert_allclose(res_sim.scales, true_scales, atol=1e-4)
    np.testing.assert_allclose(res_sim.poses, true_sim3, atol=1e-4)


def test_omni_project_undistort_and_calibrate():
    K = np.array([[520.0, 0.0, 322.0], [0.0, 515.0, 241.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    xi = 1.12
    dist = np.array([-0.16, 0.05, 0.0012, -0.0008], dtype=np.float64)
    rvec = np.array([0.15, -0.22, 0.30], dtype=np.float64)
    tvec = np.array([0.1, -0.05, 1.8], dtype=np.float64)

    gx, gy = np.meshgrid(np.linspace(-0.7, 0.7, 5), np.linspace(-0.5, 0.5, 4))
    pts3d = np.column_stack([gx.ravel(), gy.ravel(), 0.08 * np.cos(gx.ravel() + gy.ravel())])

    uv, jac = calib3d.project_points_omni(pts3d, rvec, tvec, K, xi, dist, return_jacobian=True)
    assert uv.shape == (pts3d.shape[0], 2)
    assert jac.shape == (2 * pts3d.shape[0], 11 + len(dist))

    eps = 1e-6
    params = np.concatenate([rvec, tvec, [K[0, 0], K[1, 1], K[0, 2], K[1, 2], xi], dist])
    for idx in range(len(params)):
        pp, pm = params.copy(), params.copy()
        pp[idx] += eps
        pm[idx] -= eps
        Kp = np.array([[pp[6], 0.0, pp[8]], [0.0, pp[7], pp[9]], [0.0, 0.0, 1.0]])
        Km = np.array([[pm[6], 0.0, pm[8]], [0.0, pm[7], pm[9]], [0.0, 0.0, 1.0]])
        uvp = calib3d.project_points_omni(pts3d, pp[:3], pp[3:6], Kp, float(pp[10]), pp[11:])
        uvm = calib3d.project_points_omni(pts3d, pm[:3], pm[3:6], Km, float(pm[10]), pm[11:])
        fd = (uvp.ravel() - uvm.ravel()) / (2.0 * eps)
        np.testing.assert_allclose(jac[:, idx], fd, atol=1e-6, rtol=1e-5)

    # Undistort roundtrip to normalized plane z=1 (X/Z, Y/Z)
    norm_est = calib3d.undistort_points_omni(uv, K, xi, dist)
    Xc = (calib3d.so3_exp(rvec) @ pts3d.T).T + tvec
    norm_true = Xc[:, :2] / Xc[:, 2:3]
    np.testing.assert_allclose(norm_est, norm_true, atol=1e-10)

    # Multi-view omni calibration
    xs, ys = np.meshgrid(np.arange(8) * 0.14 - 0.49, np.arange(6) * 0.14 - 0.35)
    board = np.column_stack([xs.ravel(), ys.ravel(), np.zeros(48)])
    rvecs_gt = [
        np.array([0.25, -0.15, 0.05]),
        np.array([-0.20, 0.28, -0.10]),
        np.array([0.32, 0.18, 0.22]),
        np.array([-0.28, -0.22, -0.15]),
        np.array([0.10, -0.35, 0.18]),
        np.array([-0.15, 0.30, 0.25]),
    ]
    tvecs_gt = [
        np.array([0.05, -0.02, 0.95]),
        np.array([-0.12, 0.08, 1.10]),
        np.array([0.15, 0.10, 1.00]),
        np.array([-0.08, -0.10, 1.15]),
        np.array([0.18, -0.05, 0.90]),
        np.array([-0.15, 0.12, 1.05]),
    ]
    obj_list = [board for _ in rvecs_gt]
    img_list = [calib3d.project_points_omni(board, rv, tv, K, xi, dist) for rv, tv in zip(rvecs_gt, tvecs_gt)]

    cal = calib3d.calibrate_camera_omni(obj_list, img_list, (640, 480), init_xi=1.0, max_iters=100)
    assert set(cal.keys()) == {"K", "xi", "dist_coeffs", "rvecs", "tvecs", "rmse", "converged"}
    assert cal["converged"] is True
    assert cal["rmse"] < 1e-4
    assert abs(cal["xi"] - xi) < 1e-2
    np.testing.assert_allclose(cal["K"], K, atol=2.0)

    # Also test with explicit init_K
    K_init = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    cal2 = calib3d.calibrate_camera_omni(obj_list, img_list, (640, 480), init_K=K_init, init_xi=1.0, max_iters=100)
    assert cal2["converged"] is True
    assert cal2["rmse"] < 1e-4


@pytest.mark.parametrize("method", ["tsai", "daniilidis"])
def test_calibrate_hand_eye(method: str):
    R_x_true = calib3d.so3_exp(np.array([0.22, -0.31, 0.44]))
    t_x_true = np.array([0.07, -0.11, 0.16], dtype=np.float64)
    T_x = np.eye(4)
    T_x[:3, :3] = R_x_true
    T_x[:3, 3] = t_x_true
    T_x_inv = np.linalg.inv(T_x)

    T_b2t = calib3d.se3_exp(np.array([0.4, -0.2, 1.1, 0.1, -0.2, 0.25]))
    g_twists = [
        [0.1, 0.2, 0.3, 0.2, -0.1, 0.4],
        [-0.3, 0.1, 0.4, -0.3, 0.4, 0.1],
        [0.2, -0.4, 0.2, 0.5, 0.2, -0.3],
        [-0.1, -0.2, 0.5, -0.2, -0.5, 0.2],
        [0.4, 0.3, -0.1, 0.1, 0.6, -0.2],
        [-0.2, 0.4, 0.1, -0.4, 0.1, 0.5],
        [0.3, -0.1, 0.4, 0.3, -0.3, -0.4],
    ]
    R_g2b, t_g2b, R_t2c, t_t2c = [], [], [], []
    for xi_g in g_twists:
        Tg = calib3d.se3_exp(np.array(xi_g, dtype=np.float64))
        Tc = T_x_inv @ np.linalg.inv(Tg) @ T_b2t
        R_g2b.append(Tg[:3, :3])
        t_g2b.append(Tg[:3, 3])
        R_t2c.append(Tc[:3, :3])
        t_t2c.append(Tc[:3, 3])

    R_est, t_est = calib3d.calibrate_hand_eye(
        np.array(R_g2b), np.array(t_g2b), np.array(R_t2c), np.array(t_t2c), method=method
    )
    assert R_est.shape == (3, 3) and t_est.shape == (3,)
    assert _rotation_error(R_est, R_x_true) < 1e-9
    np.testing.assert_allclose(t_est, t_x_true, atol=1e-9)


def test_charuco_end_to_end():
    # Render a 4x4 ChArUco board with real dict_4x4_50 ArUco markers
    codes_4x4 = [
        0x00b532, 0x000f9a, 0x00332d, 0x009946,
        0x00549e, 0x0079cd, 0x009e2e, 0x00c4f2,
    ]
    sq_x, sq_y = 4, 4
    sq_len = 0.04
    mk_len = 0.025
    px_sq = 96
    pad = 40
    W = sq_x * px_sq + 2 * pad
    H = sq_y * px_sq + 2 * pad
    img = np.full((H, W), 240.0, dtype=np.float64)

    mid = 0
    for r in range(sq_y):
        for c in range(sq_x):
            y0, x0 = pad + r * px_sq, pad + c * px_sq
            if (r + c) % 2 == 0:
                img[y0:y0 + px_sq, x0:x0 + px_sq] = 15.0
            else:
                code = codes_4x4[mid]
                mid += 1
                mk_px = int(round(px_sq * (mk_len / sq_len)))  # 60
                m_pad = (px_sq - mk_px) // 2                  # 18
                cell = mk_px // 6                             # 10 (6*10 == 60 exact)
                mx0, my0 = x0 + m_pad, y0 + m_pad
                img[my0:my0 + 6 * cell, mx0:mx0 + 6 * cell] = 15.0
                for br in range(4):
                    for bc in range(4):
                        bit = (code >> (15 - (br * 4 + bc))) & 1
                        if bit:
                            cy0 = my0 + (br + 1) * cell
                            cx0 = mx0 + (bc + 1) * cell
                            img[cy0:cy0 + cell, cx0:cx0 + cell] = 240.0

    m_ids, m_corners = feature.detect_aruco(img / 255.0, dictionary="dict_4x4_50")
    for expected_mid in range(8):
        assert expected_mid in set(int(x) for x in m_ids)

    # Also test passing extra spurious marker IDs not belonging to the board
    spurious_corners = np.concatenate([m_corners, np.array([[[10.0, 10.0], [10.0, 30.0], [30.0, 30.0], [30.0, 10.0]]])], axis=0)
    spurious_ids = np.concatenate([m_ids, np.array([42], dtype=np.int32)])

    c_corners, c_ids = calib3d.detect_charuco_corners(
        img, spurious_corners, spurious_ids, sq_x, sq_y, sq_len, mk_len, subpix_win=3
    )
    assert c_corners.shape == (9, 2)
    assert c_ids.shape == (9,) and c_ids.dtype == np.int32
    assert list(c_ids) == list(range(9))

    for idx, cid in enumerate(c_ids):
        cy, cx = divmod(int(cid), sq_x - 1)
        gt_x = pad + (cx + 1) * px_sq - 0.5
        gt_y = pad + (cy + 1) * px_sq - 0.5
        assert np.hypot(c_corners[idx, 0] - gt_x, c_corners[idx, 1] - gt_y) < 0.5

    # Synthetic camera intrinsics matching the rendered orthographic-like view at Z=1.0
    f = px_sq / sq_len
    K = np.array([[f, 0.0, pad - 0.5], [0.0, f, pad - 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    ok, rvec, tvec, inliers = calib3d.estimate_pose_charuco_board(
        c_corners, c_ids, sq_x, sq_y, sq_len, mk_len, K
    )
    assert ok is True
    assert rvec.shape == (3,) and tvec.shape == (3,)
    assert inliers.shape == (9,) and inliers.dtype == bool
    assert int(np.sum(inliers)) == 9
    assert np.linalg.norm(rvec) < 0.02
    np.testing.assert_allclose(tvec, np.array([0.0, 0.0, 1.0]), atol=0.01)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        calib3d.optimize_pose_graph(
            np.eye(4)[None, :, :], np.zeros((0, 2), dtype=np.int32), np.zeros((0, 4, 4)),
            mode="invalid"
        )
    with pytest.raises(ValueError):
        calib3d.calibrate_hand_eye(
            np.zeros((2, 3, 3)), np.zeros((2, 3)), np.zeros((2, 3, 3)), np.zeros((2, 3))
        )
    with pytest.raises(ValueError):
        calib3d.calibrate_hand_eye(
            np.zeros((3, 3, 3)), np.zeros((3, 3)), np.zeros((3, 3, 3)), np.zeros((3, 3)),
            method="bad_method"
        )
    with pytest.raises(ValueError):
        calib3d.detect_charuco_corners(
            np.zeros((32, 32)), np.zeros((0, 4, 2)), np.zeros((0,), dtype=np.int32),
            4, 4, 0.04, 0.05
        )
