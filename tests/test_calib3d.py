import numpy as np
import pytest

import slimcv
from slimcv import calib3d, transform


def _rotation_error(R1: np.ndarray, R2: np.ndarray) -> float:
    w = calib3d.so3_log(R1.T @ R2)
    return float(np.linalg.norm(w))


def test_project_points_and_jacobian():
    K = np.array([[800.0, 0.0, 320.0], [0.0, 810.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    rvec = np.array([0.15, -0.25, 0.35], dtype=np.float64)
    tvec = np.array([0.2, -0.1, 3.5], dtype=np.float64)
    dist = np.array([-0.22, 0.06, 0.002, -0.0015, 0.01], dtype=np.float64)

    gx, gy = np.meshgrid(np.linspace(-0.75, 0.75, 5), np.linspace(-0.5, 0.5, 4))
    pts3d = np.column_stack([gx.ravel(), gy.ravel(), 0.1 * np.sin(gx.ravel() + gy.ravel())])

    uv, jac = calib3d.project_points(pts3d, rvec, tvec, K, dist, model='pinhole', return_jacobian=True)
    assert uv.shape == (pts3d.shape[0], 2)
    assert jac.shape == (2 * pts3d.shape[0], 10 + len(dist))

    # Compare analytic Jacobian with central finite differences
    eps = 1e-6
    params = np.concatenate([rvec, tvec, [K[0, 0], K[1, 1], K[0, 2], K[1, 2]], dist])
    for idx in range(len(params)):
        pp = params.copy()
        pm = params.copy()
        pp[idx] += eps
        pm[idx] -= eps
        Kp = np.array([[pp[6], 0.0, pp[8]], [0.0, pp[7], pp[9]], [0.0, 0.0, 1.0]])
        Km = np.array([[pm[6], 0.0, pm[8]], [0.0, pm[7], pm[9]], [0.0, 0.0, 1.0]])
        uvp = calib3d.project_points(pts3d, pp[:3], pp[3:6], Kp, pp[10:], model='pinhole')
        uvm = calib3d.project_points(pts3d, pm[:3], pm[3:6], Km, pm[10:], model='pinhole')
        fd = (uvp.ravel() - uvm.ravel()) / (2.0 * eps)
        np.testing.assert_allclose(jac[:, idx], fd, atol=1e-6, rtol=1e-5)

    # Also test R matrix input and fisheye model
    R = calib3d.so3_exp(rvec)
    uv_from_R = calib3d.project_points(pts3d, R, tvec, K, dist, model='pinhole')
    np.testing.assert_allclose(uv_from_R, uv, atol=1e-12)

    fdist = np.array([0.05, -0.02, 0.005, -0.001], dtype=np.float64)
    uv_fe, jac_fe = calib3d.project_points(pts3d, rvec, tvec, K, fdist, model='fisheye', return_jacobian=True)
    assert uv_fe.shape == (pts3d.shape[0], 2)
    assert jac_fe.shape == (2 * pts3d.shape[0], 14)


def test_undistort_points_roundtrip():
    K = np.array([[600.0, 0.0, 320.0], [0.0, 610.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    rvec = np.array([-0.1, 0.2, 0.05], dtype=np.float64)
    tvec = np.array([0.1, -0.2, 2.8], dtype=np.float64)
    gx, gy = np.meshgrid(np.linspace(-0.6, 0.6, 5), np.linspace(-0.5, 0.5, 5))
    pts3d = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(25)])

    for model, dist in [
        ('pinhole', np.array([-0.25, 0.08, 0.001, -0.002], dtype=np.float64)),
        ('fisheye', np.array([0.06, -0.02, 0.004, -0.001], dtype=np.float64)),
    ]:
        distorted = calib3d.project_points(pts3d, rvec, tvec, K, dist, model=model)
        ideal_norm = calib3d.project_points(
            pts3d, rvec, tvec, np.eye(3), None, model='pinhole'
        )
        undist_norm = calib3d.undistort_points(distorted, K, dist, model=model)
        np.testing.assert_allclose(undist_norm, ideal_norm, atol=1e-8)

        ideal_px = calib3d.project_points(pts3d, rvec, tvec, K, None, model='pinhole')
        undist_px = calib3d.undistort_points(distorted, K, dist, P=K, model=model)
        np.testing.assert_allclose(undist_px, ideal_px, atol=1e-7)


def test_init_undistort_rectify_map_and_undistort_image():
    H, W = 64, 80
    K = np.array([[90.0, 0.0, 40.0], [0.0, 90.0, 32.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.array([-0.15, 0.04, 0.0, 0.0], dtype=np.float64)

    map_y, map_x = calib3d.init_undistort_rectify_map(K, dist, None, K, (H, W), dtype='float32')
    assert map_y.shape == (H, W) and map_x.shape == (H, W)
    assert map_y.dtype == np.float32 and map_x.dtype == np.float32
    np.testing.assert_allclose(map_x[32, 40], 40.0, atol=1e-6)
    np.testing.assert_allclose(map_y[32, 40], 32.0, atol=1e-6)

    yy, xx = np.mgrid[0:H, 0:W]
    img = (0.5 * yy + 0.3 * xx).astype(np.float64)
    undist_direct = calib3d.undistort_image(img, K, dist, order='linear', mode='constant')
    map_y64, map_x64 = calib3d.init_undistort_rectify_map(K, dist, None, K, (H, W), dtype='float64')
    undist_remap = transform.remap(img, map_y64, map_x64, order='linear', mode='constant')
    np.testing.assert_allclose(undist_direct, undist_remap, atol=1e-12)


def test_calibrate_camera_pinhole_and_fisheye():
    xs, ys = np.meshgrid(np.arange(8) * 0.05, np.arange(6) * 0.05)
    board = np.column_stack([xs.ravel(), ys.ravel(), np.zeros(48)])
    K_true = np.array([[720.0, 0.0, 325.0], [0.0, 715.0, 238.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist_true = np.array([-0.18, 0.07, 0.0012, -0.0009], dtype=np.float64)

    rvecs_true = [
        np.array([0.20, -0.15, 0.08]),
        np.array([-0.25, 0.18, -0.12]),
        np.array([0.12, 0.28, 0.30]),
        np.array([-0.18, -0.22, 0.15]),
        np.array([0.30, 0.05, -0.25]),
    ]
    tvecs_true = [
        np.array([-0.15, -0.10, 0.85]),
        np.array([-0.10, -0.12, 0.95]),
        np.array([-0.20, -0.08, 1.05]),
        np.array([-0.12, -0.14, 0.90]),
        np.array([-0.18, -0.09, 1.10]),
    ]

    obj_views = [board for _ in rvecs_true]
    img_views = [
        calib3d.project_points(board, rv, tv, K_true, dist_true, model='pinhole')
        for rv, tv in zip(rvecs_true, tvecs_true)
    ]

    res = calib3d.calibrate_camera(obj_views, img_views, model='pinhole', n_dist=4)
    assert res.converged
    assert res.rms < 1e-8
    np.testing.assert_allclose(res.camera_matrix, K_true, atol=1e-6)
    np.testing.assert_allclose(res.dist_coeffs, dist_true, atol=1e-6)
    np.testing.assert_allclose(res['camera_matrix'], K_true, atol=1e-6)
    for i, (rv_gt, tv_gt) in enumerate(zip(rvecs_true, tvecs_true)):
        assert _rotation_error(calib3d.so3_exp(res.rvecs[i]), calib3d.so3_exp(rv_gt)) < 1e-7
        np.testing.assert_allclose(res.tvecs[i], tv_gt, atol=1e-7)

    # Fisheye calibration
    fdist_true = np.array([0.04, -0.015, 0.003, -0.0005], dtype=np.float64)
    fimg_views = [
        calib3d.project_points(board, rv, tv, K_true, fdist_true, model='fisheye')
        for rv, tv in zip(rvecs_true, tvecs_true)
    ]
    fres = calib3d.calibrate_camera(obj_views, fimg_views, model='fisheye', n_dist=4)
    assert fres.converged
    assert fres.rms < 1e-7
    np.testing.assert_allclose(fres.camera_matrix, K_true, atol=1e-5)
    np.testing.assert_allclose(fres.dist_coeffs, fdist_true, atol=1e-5)

    # A free skew inserts a shared parameter between principal point and
    # distortion; different view sizes also exercise the pose-block offsets.
    K_skew = K_true.copy()
    K_skew[0, 1] = 3.5
    boards = [board[:32], board, board[8:], board[:40], board[16:]]
    images = [calib3d.project_points(b, r, t, K_skew, dist_true)
              for b, r, t in zip(boards, rvecs_true, tvecs_true)]
    fitted = calib3d.calibrate_camera(boards, images, fix_skew=False, n_dist=4)
    assert fitted.converged and fitted.rms < 1e-8
    np.testing.assert_allclose(fitted.camera_matrix, K_skew, atol=1e-6, rtol=0)
    np.testing.assert_allclose(fitted.dist_coeffs, dist_true, atol=1e-6, rtol=0)
    np.testing.assert_allclose(fitted.rvecs, rvecs_true, atol=1e-7, rtol=0)
    np.testing.assert_allclose(fitted.tvecs, tvecs_true, atol=1e-7, rtol=0)


def test_calibrate_camera_four_corners():
    board = np.array([[0, 0, 0], [0.25, 0, 0], [0.25, 0.25, 0], [0, 0.25, 0]])
    K = np.array([[720., 0., 325.], [0., 715., 238.], [0., 0., 1.]])
    rotations = np.array([[.2, -.15, .08], [-.25, .18, -.12], [.12, .28, .3],
                          [-.18, -.22, .15], [.3, .05, -.25]])
    translations = np.array([[-.15, -.10, .85], [-.10, -.12, .95], [-.20, -.08, 1.05],
                             [-.12, -.14, .90], [-.18, -.09, 1.10]])
    objects = [board] * len(rotations)
    images = [calib3d.project_points(board, r, t, K) for r, t in zip(rotations, translations)]
    result = calib3d.calibrate_camera(objects, images)
    assert result.converged and result.rms < 1e-8
    np.testing.assert_allclose(result.camera_matrix, K, atol=1e-6, rtol=0)
    np.testing.assert_allclose(result.rvecs, rotations, atol=1e-7)
    np.testing.assert_allclose(result.tvecs, translations, atol=1e-7)

    # A limited iteration budget can still return a complete, usable estimate.
    images[-1][0, 0] += 3
    partial = calib3d.calibrate_camera(objects, images, n_dist=0, max_iters=1)
    assert not partial.converged and np.isfinite(partial.rms)
    assert partial.rvecs.shape == partial.tvecs.shape == rotations.shape

    images[-1].fill(0)
    with pytest.raises(RuntimeError, match="calibrate_camera"):
        calib3d.calibrate_camera(objects, images)


def test_find_essential_matrix_5pt_and_recover_pose():
    rng = np.random.default_rng(123)
    R_gt = calib3d.so3_exp(np.array([0.12, -0.28, 0.15]))
    t_gt = np.array([0.4, -0.15, 0.2], dtype=np.float64)
    t_gt /= np.linalg.norm(t_gt)

    pts3d = rng.uniform([-1.5, -1.5, 2.5], [1.5, 1.5, 6.0], size=(40, 3))
    pts1 = pts3d[:, :2] / pts3d[:, 2:3]
    pts3d_2 = (R_gt @ pts3d.T).T + t_gt
    pts2 = pts3d_2[:, :2] / pts3d_2[:, 2:3]

    cands = calib3d.find_essential_matrix_5pt(pts1[:5], pts2[:5], return_all_candidates=True)
    assert 1 <= cands.shape[0] <= 10 and cands.shape[1:] == (3, 3)
    for E_c in cands:
        _, s, _ = np.linalg.svd(E_c)
        assert abs(s[0] / s[1] - 1.0) < 1e-12
        assert abs(s[2]) < 1e-12

    pts2_noisy = pts2.copy()
    pts2_noisy[32:] += np.array([0.6, -0.5])
    E, inliers = calib3d.find_essential_matrix_5pt(pts1, pts2_noisy, threshold=1e-3)
    assert inliers.dtype == bool and int(inliers.sum()) == 32
    _, s, _ = np.linalg.svd(E)
    assert abs(s[0] / s[1] - 1.0) < 1e-12 and abs(s[2]) < 1e-12

    n_in, R_est, t_est, pose_mask = calib3d.recover_pose(E, pts1, pts2_noisy, mask=inliers)
    assert n_in == 32 and int(pose_mask.sum()) == 32
    assert _rotation_error(R_est, R_gt) < 1e-7
    np.testing.assert_allclose(t_est, t_gt, atol=1e-7)


def test_find_fundamental_matrix_7pt():
    rng = np.random.default_rng(777)
    K1 = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
    K2 = np.array([[650.0, 0.0, 310.0], [0.0, 650.0, 250.0], [0.0, 0.0, 1.0]])
    rvec = np.array([0.1, 0.25, -0.12])
    tvec = np.array([0.5, -0.1, 0.15])
    pts3d = rng.uniform([-1.5, -1.5, 3.0], [1.5, 1.5, 7.0], size=(30, 3))
    pts1 = calib3d.project_points(pts3d, np.zeros(3), np.zeros(3), K1)
    pts2 = calib3d.project_points(pts3d, rvec, tvec, K2)

    cands = calib3d.find_fundamental_matrix_7pt(pts1[:7], pts2[:7], return_all_candidates=True)
    assert 1 <= cands.shape[0] <= 3 and cands.shape[1:] == (3, 3)

    F, inliers = calib3d.find_fundamental_matrix_7pt(pts1, pts2, threshold=1.0)
    assert F.shape == (3, 3)
    assert int(inliers.sum()) == 30
    assert abs(np.linalg.det(F)) < 1e-10


def test_solve_pnp_p3p_and_sqpnp():
    rng = np.random.default_rng(999)
    K = np.array([[700.0, 0.0, 320.0], [0.0, 700.0, 240.0], [0.0, 0.0, 1.0]])
    rvec_gt = np.array([0.22, -0.35, 0.18])
    R_gt = calib3d.so3_exp(rvec_gt)
    t_gt = np.array([-0.3, 0.25, 4.2])

    obj = rng.uniform([-1.5, -1.5, -0.8], [1.5, 1.5, 0.8], size=(25, 3))
    img = calib3d.project_points(obj, rvec_gt, t_gt, K)

    rv_sq, tv_sq = calib3d.solve_pnp_sqpnp(obj, img, K)
    assert _rotation_error(calib3d.so3_exp(rv_sq), R_gt) < 1e-7
    np.testing.assert_allclose(tv_sq, t_gt, atol=1e-7)

    # Planar target
    obj_pl = obj.copy()
    obj_pl[:, 2] = 0.0
    img_pl = calib3d.project_points(obj_pl, rvec_gt, t_gt, K)
    rv_pl, tv_pl = calib3d.solve_pnp_sqpnp(obj_pl, img_pl, K)
    assert _rotation_error(calib3d.so3_exp(rv_pl), R_gt) < 1e-6
    np.testing.assert_allclose(tv_pl, t_gt, atol=1e-6)

    # P3P minimal candidates + USAC with outliers
    rvecs_c, tvecs_c = calib3d.solve_pnp_p3p(obj[:3], img[:3], K, return_all_candidates=True)
    assert 1 <= rvecs_c.shape[0] <= 4
    assert min(_rotation_error(calib3d.so3_exp(r), R_gt) for r in rvecs_c) < 1e-7

    img_noisy = img.copy()
    img_noisy[20:] += np.array([80.0, -60.0])
    rv_p3p, tv_p3p, inliers = calib3d.solve_pnp_p3p(obj, img_noisy, K, threshold=2.0)
    assert int(inliers.sum()) == 20
    assert _rotation_error(calib3d.so3_exp(rv_p3p), R_gt) < 1e-6
    np.testing.assert_allclose(tv_p3p, t_gt, atol=1e-6)


def test_triangulate_points_lindstrom_and_nview():
    rng = np.random.default_rng(555)
    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
    P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
    R2 = calib3d.so3_exp(np.array([0.05, -0.3, 0.08]))
    t2 = np.array([0.8, -0.1, 0.2])
    P2 = K @ np.hstack([R2, t2[:, None]])
    R3 = calib3d.so3_exp(np.array([-0.08, 0.25, -0.05]))
    t3 = np.array([-0.7, 0.2, 0.1])
    P3 = K @ np.hstack([R3, t3[:, None]])

    pts3d = rng.uniform([-1.2, -1.2, 3.5], [1.2, 1.2, 8.0], size=(30, 3))
    pts1 = calib3d.project_points(pts3d, np.zeros(3), np.zeros(3), K)
    pts2 = calib3d.project_points(pts3d, R2, t2, K)
    pts3 = calib3d.project_points(pts3d, R3, t3, K)

    rec2 = calib3d.triangulate_points(P1, P2, pts1, pts2)
    np.testing.assert_allclose(rec2, pts3d, atol=1e-8)

    # Noisy observations: Lindstrom <= DLT reprojection error
    n1 = pts1 + rng.normal(0.0, 1.0, size=pts1.shape)
    n2 = pts2 + rng.normal(0.0, 1.0, size=pts2.shape)
    rec_lind = calib3d.triangulate_points(P1, P2, n1, n2)
    rec_dlt = calib3d.triangulate_points_nview(np.stack([P1, P2]), np.stack([n1, n2]))

    def reproj_err(X):
        Xh = np.hstack([X, np.ones((X.shape[0], 1))])
        e = 0.0
        for P, obs in [(P1, n1), (P2, n2)]:
            p = (P @ Xh.T).T
            uv = p[:, :2] / p[:, 2:3]
            e += float(np.sum((uv - obs) ** 2))
        return e

    assert reproj_err(rec_lind) <= reproj_err(rec_dlt) + 1e-12

    rec3 = calib3d.triangulate_points_nview(np.stack([P1, P2, P3]), np.stack([pts1, pts2, pts3]))
    np.testing.assert_allclose(rec3, pts3d, atol=1e-8)


def test_calib3d_lie_reexports():
    w = np.array([0.3, -0.4, 0.2], dtype=np.float64)
    R = calib3d.so3_exp(w)
    np.testing.assert_allclose(calib3d.so3_log(R), w, atol=1e-12)

    xi = np.array([0.5, -0.2, 1.1, 0.1, -0.3, 0.25], dtype=np.float64)
    T = calib3d.se3_exp(xi)
    np.testing.assert_allclose(calib3d.se3_log(T), xi, atol=1e-12)
