"""Tests for stereo rectification, SGM/BM matching, WLS filtering, and 3D reprojection in slimcv.calib3d."""
import os
import subprocess
import sys
import numpy as np
import pytest
import slimcv.calib3d as calib3d


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ], dtype=np.float64)


def _rot_from_euler(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    return Rz @ Ry @ Rx


def _make_slanted_stereo_pair(h: int = 120, w: int = 200, seed: int = 2026):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    raw_noise = rng.uniform(-65.0, 65.0, size=(h, w))
    pad = np.pad(raw_noise, 1, mode="edge")
    smooth_noise = sum(
        pad[dy:dy + h, dx:dx + w] for dy in range(3) for dx in range(3)
    ) / 9.0
    tex = (
        128.0
        + 40.0 * np.sin(xx * 0.17 + yy * 0.11)
        + 30.0 * np.cos(xx * 0.29 - yy * 0.23)
        + 20.0 * np.sin(xx * 0.47 + yy * 0.41)
        + smooth_noise * 1.5
    )
    tex = np.clip(tex, 0.0, 255.0)
    left = np.rint(tex).astype(np.uint8)

    gt_disp = 50.0 + 0.05 * (xx - 0.5 * w) + 0.02 * (yy - 0.5 * h)
    c_y = 50.0 - 0.05 * 0.5 * w + 0.02 * (yy - 0.5 * h)
    x_l = np.clip((xx + c_y) / 0.95, 0.0, float(w - 1))

    x0 = np.floor(x_l).astype(np.intp)
    x1 = np.minimum(x0 + 1, w - 1)
    dx = x_l - x0
    yi = yy.astype(np.intp)
    right_f = (1.0 - dx) * tex[yi, x0] + dx * tex[yi, x1]
    right = np.clip(np.rint(right_f), 0.0, 255.0).astype(np.uint8)
    return left, right, gt_disp


@pytest.mark.parametrize("flags", [1024, 0])
@pytest.mark.parametrize("alpha", [-1.0, 0.0, 0.5, 1.0])
def test_stereo_rectify_bouguet_epipolar_and_reproject(flags, alpha):
    K1 = np.array([[520.0, 0.0, 320.0], [0.0, 520.0, 240.0], [0.0, 0.0, 1.0]])
    K2 = np.array([[530.0, 0.0, 315.0], [0.0, 525.0, 245.0], [0.0, 0.0, 1.0]])
    dist1 = np.array([-0.05, 0.02, 0.001, -0.001, 0.0])
    dist2 = np.array([-0.04, 0.01, -0.001, 0.001, 0.0])
    R = _rot_from_euler(0.04, -0.08, 0.03)
    t = np.array([-0.12, 0.015, -0.02])

    R1, R2, P1, P2, Q = calib3d.stereo_rectify(
        K1, dist1, K2, dist2, (640, 480), R, t, flags=flags, alpha=alpha
    )
    assert R1.shape == (3, 3) and R2.shape == (3, 3)
    assert P1.shape == (3, 4) and P2.shape == (3, 4)
    assert Q.shape == (4, 4)
    assert np.allclose(R1.T @ R1, np.eye(3), atol=1e-12)
    assert np.allclose(R2.T @ R2, np.eye(3), atol=1e-12)
    assert np.allclose(R2 @ R, R1, atol=1e-12)

    rng = np.random.default_rng(42)
    Z = rng.uniform(1.5, 6.0, size=50)
    X1 = np.stack([rng.uniform(-0.8, 0.8, 50) * Z, rng.uniform(-0.8, 0.8, 50) * Z, Z], axis=1)
    X2 = X1 @ R.T + t

    Xr1 = X1 @ R1.T
    Xr2 = X2 @ R2.T
    u1 = P1[0, 0] * (Xr1[:, 0] / Xr1[:, 2]) + P1[0, 2]
    v1 = P1[1, 1] * (Xr1[:, 1] / Xr1[:, 2]) + P1[1, 2]
    u2 = P2[0, 0] * (Xr2[:, 0] / Xr2[:, 2]) + P2[0, 2]
    v2 = P2[1, 1] * (Xr2[:, 1] / Xr2[:, 2]) + P2[1, 2]

    assert np.max(np.abs(v1 - v2)) < 1e-9

    d = u1 - u2
    pts_h = np.stack([u1, v1, d, np.ones_like(u1)], axis=1) @ Q.T
    xyz = pts_h[:, :3] / pts_h[:, 3:4]
    assert np.allclose(xyz, Xr1, atol=1e-9)


def test_stereo_rectify_vertical_baseline():
    K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
    R = _rot_from_euler(0.05, 0.02, -0.02)
    t = np.array([0.01, -0.15, 0.02])
    R1, R2, P1, P2, Q = calib3d.stereo_rectify(K, None, K, None, (640, 480), R, t)
    X1 = np.array([0.2, -0.1, 3.0])
    X2 = R @ X1 + t
    Xr1 = R1 @ X1
    Xr2 = R2 @ X2
    u1 = P1[0, 0] * (Xr1[0] / Xr1[2]) + P1[0, 2]
    u2 = P2[0, 0] * (Xr2[0] / Xr2[2]) + P2[0, 2]
    assert abs(u1 - u2) < 1e-9
    assert Q.shape == (4, 4)


def test_stereo_rectify_uncalibrated_hartley():
    K1 = np.array([[550.0, 0.0, 320.0], [0.0, 550.0, 240.0], [0.0, 0.0, 1.0]])
    K2 = np.array([[540.0, 0.0, 310.0], [0.0, 540.0, 235.0], [0.0, 0.0, 1.0]])
    R = _rot_from_euler(0.06, -0.14, 0.05)
    t = np.array([-0.25, 0.03, 0.04])
    E = _skew(t) @ R
    F = np.linalg.inv(K2).T @ E @ np.linalg.inv(K1)

    rng = np.random.default_rng(77)
    Z = rng.uniform(2.0, 5.0, size=40)
    X1 = np.stack([rng.uniform(-0.5, 0.5, 40) * Z, rng.uniform(-0.5, 0.5, 40) * Z, Z], axis=1)
    X2 = X1 @ R.T + t
    pts1_in = np.stack([K1[0, 0] * X1[:, 0] / X1[:, 2] + K1[0, 2],
                        K1[1, 1] * X1[:, 1] / X1[:, 2] + K1[1, 2]], axis=1)
    pts2_in = np.stack([K2[0, 0] * X2[:, 0] / X2[:, 2] + K2[0, 2],
                        K2[1, 1] * X2[:, 1] / X2[:, 2] + K2[1, 2]], axis=1)

    # Inject outliers that threshold=2.0 must filter
    pts1 = np.vstack([pts1_in, np.full((5, 2), 100.0)])
    pts2 = np.vstack([pts2_in, np.full((5, 2), 400.0)])

    ok, H1, H2 = calib3d.stereo_rectify_uncalibrated(pts1, pts2, F, (640, 480), threshold=2.0)
    assert ok is True
    assert H1.shape == (3, 3) and H2.shape == (3, 3)

    q1 = np.hstack([pts1_in, np.ones((40, 1))]) @ H1.T
    q2 = np.hstack([pts2_in, np.ones((40, 1))]) @ H2.T
    y1 = q1[:, 1] / q1[:, 2]
    y2 = q2[:, 1] / q2[:, 2]
    assert np.max(np.abs(y1 - y2)) < 1e-8


@pytest.mark.parametrize("mode", ["sgm_8path", "sgm_5path", "sgm_4path"])
def test_stereo_sgm_slanted_plane_and_reproject_3d(mode):
    left, right, gt_disp = _make_slanted_stereo_pair(120, 200, seed=2026)
    disp = calib3d.stereo_sgm(
        left, right, min_disparity=0, num_disparities=64,
        P1=10, P2=120, census_radius=2, mode=mode,
        uniqueness_ratio=10, disp12_max_diff=1,
        speckle_window_size=64, speckle_range=2,
    )
    assert disp.shape == left.shape
    assert disp.dtype == np.float64

    interior = disp[6:-6, 65:-6]
    gt_int = gt_disp[6:-6, 65:-6]
    valid = interior >= 0.0
    assert np.mean(valid) > 0.95
    rmse = float(np.sqrt(np.mean((interior[valid] - gt_int[valid]) ** 2)))
    assert rmse < 0.15

    # Reproject to 3D and verify relative depth accuracy < 0.2%
    K = np.array([[500.0, 0.0, 100.0], [0.0, 500.0, 60.0], [0.0, 0.0, 1.0]])
    _, _, _, _, Q = calib3d.stereo_rectify(
        K, None, K, None, (200, 120), np.eye(3), np.array([-0.1, 0.0, 0.0])
    )
    disp_wls = calib3d.filter_disparity_wls(disp, left, lambda_reg=8000.0, sigma_color=1.5)
    xyz = calib3d.reproject_image_to_3d(disp_wls, Q, handle_missing_values=True)
    assert xyz.shape == (120, 200, 3)
    assert xyz.dtype == np.float64

    z_est = xyz[6:-6, 65:-6, 2][valid]
    z_gt = (500.0 * 0.1) / gt_int[valid]
    mean_rel_err = float(np.mean(np.abs(z_est - z_gt) / z_gt))
    assert mean_rel_err < 0.002


def test_stereo_sgm_avx2_scalar_bit_exact():
    left, right, _ = _make_slanted_stereo_pair(80, 160, seed=99)
    disp_default = calib3d.stereo_sgm(
        left, right, min_disparity=0, num_disparities=64,
        P1=10, P2=120, census_radius=2, mode="sgm_8path",
        uniqueness_ratio=10, disp12_max_diff=1,
        speckle_window_size=40, speckle_range=2,
    )

    env = os.environ.copy()
    env["SLIMCV_DISABLE_SIMD"] = "1"
    code = (
        "import sys, numpy as np, slimcv.calib3d as c; "
        "d = np.load(sys.argv[1]); "
        "out = c.stereo_sgm(d['l'], d['r'], min_disparity=0, num_disparities=64, "
        "P1=10, P2=120, census_radius=2, mode='sgm_8path', "
        "uniqueness_ratio=10, disp12_max_diff=1, speckle_window_size=40, speckle_range=2); "
        "np.save(sys.argv[2], out)"
    )
    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        in_npz = os.path.join(tmpdir, "in.npz")
        out_npy = os.path.join(tmpdir, "out.npy")
        np.savez(in_npz, l=left, r=right)
        subprocess.run([sys.executable, "-c", code, in_npz, out_npy], env=env, check=True)
        disp_scalar = np.load(out_npy)

    assert np.array_equal(disp_default, disp_scalar)


def test_stereo_bm_and_wls_filter():
    left, right, gt_disp = _make_slanted_stereo_pair(120, 200, seed=2026)
    disp_bm = calib3d.stereo_bm(
        left, right, num_disparities=64, block_size=9,
        min_disparity=0, uniqueness_ratio=10,
        speckle_window_size=50, speckle_range=2, prefilter_cap=31,
    )
    assert disp_bm.shape == left.shape
    interior = disp_bm[8:-8, 65:-8]
    gt_int = gt_disp[8:-8, 65:-8]
    valid = interior >= 0.0
    assert np.mean(valid) > 0.85
    assert float(np.sqrt(np.mean((interior[valid] - gt_int[valid]) ** 2))) < 0.35

    # WLS hole filling + edge preservation
    guide = np.full((80, 100), 30, dtype=np.uint8)
    guide[:, 50:] = 210
    disp_step = np.full((80, 100), 10.0, dtype=np.float64)
    disp_step[:, 50:] = 28.0
    disp_step[35:40, 45:49] = -1.0  # hole right next to edge
    disp_step[20:23, 20:23] = np.nan

    filtered = calib3d.filter_disparity_wls(disp_step, guide, lambda_reg=8000.0, sigma_color=1.5)
    assert filtered.shape == (80, 100)
    assert np.all(np.isfinite(filtered))
    assert np.allclose(filtered[35:40, 45:49], 10.0, atol=1e-2)
    assert np.allclose(filtered[20:23, 20:23], 10.0, atol=1e-2)
    assert np.allclose(filtered[:, 50:], 28.0, atol=1e-2)


@pytest.mark.parametrize("min_disparity", [1, 5, -4])
def test_disparity_holes_use_matcher_minimum(min_disparity):
    sentinel = min_disparity - 1
    disp = np.array([[sentinel, np.nan, np.inf, min_disparity, min_disparity + 0.25]])
    guide = np.zeros_like(disp)
    # With no smoothing, unsupported holes must retain the matcher's pixel sentinel.
    filtered = calib3d.filter_disparity_wls(disp, guide, lambda_reg=0, min_disparity=min_disparity)
    np.testing.assert_array_equal(filtered[0, :3], [sentinel] * 3)
    np.testing.assert_array_equal(filtered[0, 3:], disp[0, 3:])

    Q = np.eye(4)
    for values in (disp, filtered):
        xyz = calib3d.reproject_image_to_3d(values, Q, handle_missing_values=True, min_disparity=min_disparity)
        np.testing.assert_array_equal(xyz[0, :3], [[0, 0, 10000]] * 3)
        np.testing.assert_array_equal(xyz[0, 3:, 2], disp[0, 3:])
    raw = calib3d.reproject_image_to_3d(filtered, Q, False, min_disparity)
    np.testing.assert_array_equal(raw[..., 2], filtered)


def test_reproject_valid_minimum_without_holes():
    disp = np.array([[-3.5, -1.0, 0.0, 0.5]])
    xyz = calib3d.reproject_image_to_3d(disp, np.eye(4), True, -4)
    np.testing.assert_array_equal(xyz[..., 2], disp)
    default = calib3d.reproject_image_to_3d(disp[:, 1:], np.eye(4), True)
    np.testing.assert_array_equal(default[..., 2], [[10000.0, 0.0, 0.5]])


def test_stereo_validation():
    img = np.zeros((32, 48), dtype=np.uint8)
    with pytest.raises(ValueError):
        calib3d.stereo_bm(img, img, num_disparities=0)
    with pytest.raises(ValueError):
        calib3d.stereo_bm(img, img, block_size=4)
    with pytest.raises(ValueError):
        calib3d.stereo_sgm(img, img, mode="invalid_mode")
    with pytest.raises(ValueError):
        calib3d.stereo_sgm(img, img, P1=50, P2=10)
    with pytest.raises(ValueError):
        calib3d.filter_disparity_wls(np.zeros((32, 48)), img, sigma_color=0.0)
    with pytest.raises(ValueError):
        calib3d.reproject_image_to_3d(np.zeros((32, 48)), np.eye(3))
