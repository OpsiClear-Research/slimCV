"""Tests for slimcv.vision3d point cloud processing and ICP registration."""

import inspect
import numpy as np
import pytest
import slimcv


def _make_fibonacci_sphere(n: int, radius: float = 1.0, center=(0.0, 0.0, 0.0)):
    i = np.arange(n, dtype=np.float64)
    y = 1.0 - 2.0 * (i + 0.5) / n
    r = np.sqrt(np.maximum(0.0, 1.0 - y * y))
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    theta = golden_angle * i
    normals = np.stack([np.cos(theta) * r, y, np.sin(theta) * r], axis=1)
    pts = np.asarray(center, dtype=np.float64)[None, :] + radius * normals
    return pts, normals


def test_signatures_and_exports():
    assert hasattr(slimcv, "vision3d")
    v3d = slimcv.vision3d
    for name in (
        "voxel_downsample",
        "remove_statistical_outliers",
        "remove_radius_outliers",
        "estimate_normals",
        "icp_point_to_point",
        "icp_point_to_plane",
    ):
        assert hasattr(v3d, name)

    sig_vd = inspect.signature(v3d.voxel_downsample)
    assert sig_vd.parameters["normals"].kind == inspect.Parameter.KEYWORD_ONLY
    assert sig_vd.parameters["colors"].kind == inspect.Parameter.KEYWORD_ONLY

    sig_en = inspect.signature(v3d.estimate_normals)
    assert sig_en.parameters["radius"].kind == inspect.Parameter.KEYWORD_ONLY
    assert sig_en.parameters["max_nn"].kind == inspect.Parameter.KEYWORD_ONLY
    assert sig_en.parameters["orient_consistent"].kind == inspect.Parameter.KEYWORD_ONLY
    assert sig_en.parameters["k_mst"].kind == inspect.Parameter.KEYWORD_ONLY

    sig_p2p = inspect.signature(v3d.icp_point_to_point)
    assert sig_p2p.parameters["init_transform"].kind == inspect.Parameter.KEYWORD_ONLY
    assert sig_p2p.parameters["robust_loss"].kind == inspect.Parameter.KEYWORD_ONLY

    sig_p2pl = inspect.signature(v3d.icp_point_to_plane)
    assert sig_p2pl.parameters["init_transform"].kind == inspect.Parameter.KEYWORD_ONLY
    assert sig_p2pl.parameters["robust_loss"].kind == inspect.Parameter.KEYWORD_ONLY


def test_voxel_downsample_centroids_normals_colors():
    pts = np.array(
        [
            [0.1, 0.2, 0.3],
            [0.5, 0.6, 0.7],
            [0.9, 0.4, 0.2],
            [1.2, 0.1, 0.9],
            [1.8, 0.3, 0.5],
        ],
        dtype=np.float32,
    )
    normals = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    colors = np.array(
        [
            [10.0, 20.0, 30.0],
            [20.0, 40.0, 60.0],
            [30.0, 60.0, 90.0],
            [100.0, 200.0, 50.0],
            [200.0, 100.0, 150.0],
        ],
        dtype=np.float64,
    )

    down_only = slimcv.vision3d.voxel_downsample(pts, 1.0)
    assert down_only.shape == (2, 3)
    assert down_only.dtype == np.float64
    np.testing.assert_allclose(down_only[0], [0.5, 0.4, 0.4], atol=1e-6)
    np.testing.assert_allclose(down_only[1], [1.5, 0.2, 0.7], atol=1e-6)

    down_pn, down_n = slimcv.vision3d.voxel_downsample(pts, 1.0, normals=normals)
    assert down_pn.shape == (2, 3) and down_n.shape == (2, 3)
    np.testing.assert_allclose(down_n[0], np.full(3, 1.0 / np.sqrt(3.0)), atol=1e-12)
    np.testing.assert_allclose(down_n[1], [0.0, 0.0, 1.0], atol=1e-12)

    down_pc, down_c = slimcv.vision3d.voxel_downsample(pts, 1.0, colors=colors)
    assert down_pc.shape == (2, 3) and down_c.shape == (2, 3)
    np.testing.assert_allclose(down_c[0], [20.0, 40.0, 60.0], atol=1e-12)

    down_all_p, down_all_n, down_all_c = slimcv.vision3d.voxel_downsample(
        pts, 1.0, normals=normals, colors=colors
    )
    assert down_all_p.shape == (2, 3)
    assert down_all_n.shape == (2, 3)
    assert down_all_c.shape == (2, 3)

    empty = slimcv.vision3d.voxel_downsample(np.zeros((0, 3)), 0.1)
    assert empty.shape == (0, 3)


def test_outlier_removal():
    gx, gy, gz = np.meshgrid(
        np.arange(5) * 0.02,
        np.arange(5) * 0.02,
        np.arange(2) * 0.02,
        indexing="ij",
    )
    inliers = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    outliers = np.array([[5.0, 5.0, 5.0], [-4.0, 3.0, 2.0]], dtype=np.float64)
    pts = np.vstack([inliers, outliers])

    stat_pts, stat_idx = slimcv.vision3d.remove_statistical_outliers(
        pts, nb_neighbors=8, std_ratio=1.5
    )
    assert stat_pts.shape == (50, 3)
    assert stat_idx.dtype == np.int64
    np.testing.assert_array_equal(stat_idx, np.arange(50, dtype=np.int64))
    np.testing.assert_allclose(stat_pts, inliers)

    rad_pts, rad_idx = slimcv.vision3d.remove_radius_outliers(
        pts, nb_points=4, radius=0.045
    )
    assert rad_pts.shape == (50, 3)
    assert rad_idx.dtype == np.int64
    np.testing.assert_array_equal(rad_idx, np.arange(50, dtype=np.int64))
    np.testing.assert_allclose(rad_pts, inliers)


def test_estimate_normals_sphere_oriented():
    pts, gt_normals = _make_fibonacci_sphere(40000, radius=1.0, center=(3.0, -2.0, 1.0))
    est = slimcv.vision3d.estimate_normals(
        pts, radius=0.04, max_nn=64, orient_consistent=True, k_mst=15
    )
    assert est.shape == (40000, 3)
    assert est.dtype == np.float64
    norms = np.linalg.norm(est, axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-12)

    dots = np.sum(est * gt_normals, axis=1)
    assert np.all(dots > 0.0)
    angles = np.arccos(np.clip(dots, -1.0, 1.0))
    assert float(np.mean(angles)) < 1e-3
    assert float(np.max(angles)) < 5e-3


def test_icp_point_to_point_recovery():
    rng = np.random.default_rng(123)
    src = rng.uniform(-2.0, 2.0, size=(350, 3))
    xi_true = np.array([0.12, -0.08, 0.15, 0.14, -0.11, 0.18], dtype=np.float64)
    t_true = slimcv.linalg.se3_exp(xi_true)
    tgt = src @ t_true[:3, :3].T + t_true[:3, 3]

    res = slimcv.vision3d.icp_point_to_point(
        src,
        tgt,
        max_correspondence_distance=1.0,
        max_iters=100,
        tolerance=1e-12,
        robust_loss="linear",
    )
    assert res.converged is True
    assert res["converged"] is True
    assert res.transformation.shape == (4, 4)
    np.testing.assert_allclose(res.fitness, 1.0, atol=1e-12)
    assert res.inlier_rmse < 1e-10
    np.testing.assert_allclose(res.transformation, t_true, atol=1e-9)


@pytest.mark.parametrize("loss", ["huber", "tukey"])
def test_icp_point_to_plane_robust_recovery(loss):
    rng = np.random.default_rng(77)
    xy = rng.uniform(-1.5, 1.5, size=(600, 2))
    x, y = xy[:, 0], xy[:, 1]
    z = 0.35 * x * x - 0.25 * y * y + 0.15 * np.sin(2.0 * x) * np.cos(y)
    dz_dx = 0.70 * x + 0.30 * np.cos(2.0 * x) * np.cos(y)
    dz_dy = -0.50 * y - 0.15 * np.sin(2.0 * x) * np.sin(y)
    src = np.stack([x, y, z], axis=1)
    src_nrm = np.stack([-dz_dx, -dz_dy, np.ones_like(x)], axis=1)
    src_nrm /= np.linalg.norm(src_nrm, axis=1, keepdims=True)

    xi_true = np.array([0.09, -0.07, 0.11, 0.08, -0.10, 0.12], dtype=np.float64)
    t_true = slimcv.linalg.se3_exp(xi_true)
    tgt = src @ t_true[:3, :3].T + t_true[:3, 3]
    tgt_nrm = src_nrm @ t_true[:3, :3].T

    # Noise-free recovery
    res_clean = slimcv.vision3d.icp_point_to_plane(
        src,
        tgt,
        tgt_nrm,
        max_correspondence_distance=1.0,
        max_iters=60,
        tolerance=1e-12,
        robust_loss="linear",
    )
    assert res_clean.converged is True
    np.testing.assert_allclose(res_clean.transformation, t_true, atol=1e-9)

    # Corrupt ~14% of source points with z-outliers within correspondence radius
    src_corrupt = src.copy()
    src_corrupt[::7, 2] += 0.20

    res_linear = slimcv.vision3d.icp_point_to_plane(
        src_corrupt,
        tgt,
        tgt_nrm,
        max_correspondence_distance=0.8,
        max_iters=80,
        tolerance=1e-10,
        robust_loss="linear",
        robust_scale=1.0,
    )
    res_huber = slimcv.vision3d.icp_point_to_plane(
        src_corrupt,
        tgt,
        tgt_nrm,
        max_correspondence_distance=0.8,
        max_iters=80,
        tolerance=1e-10,
        robust_loss="huber",
        robust_scale=0.02,
    )
    init_mat = res_huber.transformation if loss == "tukey" else None
    res_robust = slimcv.vision3d.icp_point_to_plane(
        src_corrupt,
        tgt,
        tgt_nrm,
        init_transform=init_mat,
        max_correspondence_distance=0.8,
        max_iters=80,
        tolerance=1e-10,
        robust_loss=loss,
        robust_scale=0.02 if loss == "huber" else 0.08,
    )
    assert res_robust.converged is True
    err_linear = float(np.max(np.abs(res_linear.transformation - t_true)))
    err_robust = float(np.max(np.abs(res_robust.transformation - t_true)))
    assert err_robust < 0.5 * err_linear
    if loss == "tukey":
        assert err_robust < 1e-4


def test_validation_errors():
    pts = np.zeros((10, 3), dtype=np.float64)
    with pytest.raises((ValueError, TypeError)):
        slimcv.vision3d.voxel_downsample(pts, 0.0)
    with pytest.raises((ValueError, TypeError)):
        slimcv.vision3d.voxel_downsample(np.zeros((10, 2)), 0.1)
    with pytest.raises((ValueError, TypeError)):
        slimcv.vision3d.remove_statistical_outliers(pts, nb_neighbors=0)
    with pytest.raises((ValueError, TypeError)):
        slimcv.vision3d.remove_radius_outliers(pts, radius=-0.1)
    with pytest.raises((ValueError, TypeError)):
        slimcv.vision3d.icp_point_to_point(pts, pts, robust_loss="invalid_loss")
