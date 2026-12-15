"""Tests for slimcv.vision3d global registration (FPFH, RANSAC, Colored ICP, NDT)."""

import inspect
import numpy as np
import pytest
import slimcv


def _make_asymmetric_surface(nx: int = 24, ny: int = 24):
    xs = np.linspace(-1.5, 1.5, nx, dtype=np.float64)
    ys = np.linspace(-1.5, 1.5, ny, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    x = gx.ravel()
    y = gy.ravel()
    bump = np.exp(-((x - 0.5) ** 2 + (y + 0.4) ** 2))
    z = 0.40 * np.sin(2.1 * x + 0.3) * np.cos(1.7 * y) + 0.25 * x * x - 0.18 * y * y + 0.12 * x * y + 0.15 * bump
    dz_dx = 0.40 * 2.1 * np.cos(2.1 * x + 0.3) * np.cos(1.7 * y) + 0.50 * x + 0.12 * y - 0.30 * (x - 0.5) * bump
    dz_dy = -0.40 * 1.7 * np.sin(2.1 * x + 0.3) * np.sin(1.7 * y) - 0.36 * y + 0.12 * x - 0.30 * (y + 0.4) * bump

    pts = np.stack([x, y, z], axis=1)
    nrms = np.stack([-dz_dx, -dz_dy, np.ones_like(x)], axis=1)
    nrms /= np.linalg.norm(nrms, axis=1, keepdims=True)
    return pts, nrms


def _rotation_error_deg(a: np.ndarray, b: np.ndarray) -> float:
    tr = float(np.trace(a[:3, :3].T @ b[:3, :3]))
    cos_t = np.clip(0.5 * (tr - 1.0), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_t)))


def test_exports_and_signatures():
    v3d = slimcv.vision3d
    for name in (
        "compute_fpfh",
        "register_global_ransac",
        "colored_icp",
        "register_ndt",
    ):
        assert hasattr(v3d, name), f"Missing vision3d.{name}"

    sig_fpfh = inspect.signature(v3d.compute_fpfh)
    assert list(sig_fpfh.parameters.keys()) == ["points", "normals", "radius", "max_nn"]
    assert sig_fpfh.parameters["radius"].default == 0.05
    assert sig_fpfh.parameters["max_nn"].default == 100

    sig_ransac = inspect.signature(v3d.register_global_ransac)
    assert list(sig_ransac.parameters.keys()) == [
        "source",
        "target",
        "source_fpfh",
        "target_fpfh",
        "distance_threshold",
        "ransac_n",
        "max_iterations",
        "mutual_filter",
        "seed",
    ]
    assert sig_ransac.parameters["distance_threshold"].default == 0.05
    assert sig_ransac.parameters["ransac_n"].default == 3
    assert sig_ransac.parameters["max_iterations"].default == 4000
    assert sig_ransac.parameters["mutual_filter"].default is True
    assert sig_ransac.parameters["seed"].default == 0

    sig_cicp = inspect.signature(v3d.colored_icp)
    assert list(sig_cicp.parameters.keys()) == [
        "source",
        "target",
        "source_colors",
        "target_colors",
        "max_correspondence_distance",
        "init",
        "lambda_geometric",
        "max_iterations",
        "relative_fitness",
        "relative_rmse",
        "source_normals",
        "target_normals",
    ]
    assert sig_cicp.parameters["lambda_geometric"].default == 0.968
    assert sig_cicp.parameters["max_iterations"].default == 50

    sig_ndt = inspect.signature(v3d.register_ndt)
    assert list(sig_ndt.parameters.keys()) == [
        "source",
        "target",
        "resolution",
        "init",
        "max_iterations",
        "step_size",
        "outlier_ratio",
        "relative_eps",
    ]
    assert sig_ndt.parameters["resolution"].default == 0.5
    assert sig_ndt.parameters["max_iterations"].default == 35
    assert sig_ndt.parameters["step_size"].default == 0.1
    assert sig_ndt.parameters["outlier_ratio"].default == 0.55


def test_compute_fpfh_se3_invariance():
    src, src_nrm = _make_asymmetric_surface(24, 24)
    xi_true = np.array([1.5, -1.1, 0.8, 0.80, -1.05, 1.25], dtype=np.float64)
    t_true = slimcv.linalg.se3_exp(xi_true)

    tgt = src @ t_true[:3, :3].T + t_true[:3, 3]
    tgt_nrm = src_nrm @ t_true[:3, :3].T

    f_src = slimcv.vision3d.compute_fpfh(src, src_nrm, radius=0.35, max_nn=64)
    f_tgt = slimcv.vision3d.compute_fpfh(tgt, tgt_nrm, radius=0.35, max_nn=64)

    assert f_src.shape == (src.shape[0], 33)
    assert f_src.dtype == np.float64
    assert np.all(np.isfinite(f_src))
    assert np.all((f_src >= 0.0) & (f_src <= 1.0))
    np.testing.assert_allclose(np.sum(f_src, axis=1), 1.0, atol=1e-9)
    np.testing.assert_allclose(f_src, f_tgt, atol=1e-9)

    empty_f = slimcv.vision3d.compute_fpfh(np.zeros((0, 3)), np.zeros((0, 3)))
    assert empty_f.shape == (0, 33)


@pytest.mark.parametrize("mutual_filter", [True, False])
def test_register_global_ransac_large_rotation(mutual_filter):
    src, src_nrm = _make_asymmetric_surface(24, 24)
    # ~100 deg rotation + large translation
    xi_true = np.array([2.0, -1.4, 0.7, 0.70, -0.90, 1.30], dtype=np.float64)
    t_true = slimcv.linalg.se3_exp(xi_true)

    tgt_ordered = src @ t_true[:3, :3].T + t_true[:3, 3]
    tgt_nrm_ordered = src_nrm @ t_true[:3, :3].T

    rng = np.random.default_rng(1234)
    perm = rng.permutation(src.shape[0])
    tgt = tgt_ordered[perm]
    tgt_nrm = tgt_nrm_ordered[perm]

    f_src = slimcv.vision3d.compute_fpfh(src, src_nrm, radius=0.35, max_nn=64)
    f_tgt = slimcv.vision3d.compute_fpfh(tgt, tgt_nrm, radius=0.35, max_nn=64)

    res = slimcv.vision3d.register_global_ransac(
        src,
        tgt,
        f_src,
        f_tgt,
        distance_threshold=0.04,
        ransac_n=3,
        max_iterations=4000,
        mutual_filter=mutual_filter,
        seed=7,
    )
    assert res.converged is True
    assert res["converged"] is True
    assert "correspondence_count" in res
    assert res.transformation.shape == (4, 4)
    assert res.fitness > 0.99
    assert res.correspondence_count == src.shape[0]
    assert res.inlier_rmse < 1e-6
    assert _rotation_error_deg(res.transformation, t_true) < 1e-3
    np.testing.assert_allclose(res.transformation[:3, 3], t_true[:3, 3], atol=1e-4)


def test_colored_icp_tangent_plane_lock():
    xs = np.linspace(-1.2, 1.2, 32, dtype=np.float64)
    ys = np.linspace(-1.2, 1.2, 32, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    x, y = gx.ravel(), gy.ravel()

    src = np.stack([x, y, np.zeros_like(x)], axis=1)
    src_nrm = np.tile(np.array([[0.0, 0.0, 1.0]]), (src.shape[0], 1))
    src_clr = np.stack(
        [
            0.5 + 0.45 * np.sin(1.8 * x + 0.4 * y),
            0.5 + 0.45 * np.cos(1.5 * y - 0.3 * x),
            0.5 + 0.35 * np.sin(1.2 * x - 1.4 * y),
        ],
        axis=1,
    )

    xi_true = np.array([0.06, -0.05, 0.04, 0.04, -0.03, 0.08], dtype=np.float64)
    t_true = slimcv.linalg.se3_exp(xi_true)
    tgt = src @ t_true[:3, :3].T + t_true[:3, 3]
    tgt_nrm = src_nrm @ t_true[:3, :3].T

    res_color = slimcv.vision3d.colored_icp(
        src,
        tgt,
        src_clr,
        src_clr,
        max_correspondence_distance=0.18,
        lambda_geometric=0.90,
        max_iterations=80,
        relative_fitness=1e-8,
        relative_rmse=1e-8,
        source_normals=src_nrm,
        target_normals=tgt_nrm,
    )
    res_geom = slimcv.vision3d.colored_icp(
        src,
        tgt,
        src_clr,
        src_clr,
        max_correspondence_distance=0.18,
        lambda_geometric=1.0,
        max_iterations=50,
        source_normals=src_nrm,
        target_normals=tgt_nrm,
    )
    assert res_color.converged is True
    assert res_color.fitness > 0.90
    err_color = float(np.max(np.abs(res_color.transformation - t_true)))
    err_geom = float(np.max(np.abs(res_geom.transformation - t_true)))
    assert err_color < 2e-3
    assert err_color < 0.1 * err_geom

    # Also verify uint8 colors + automatic target normal estimation
    src_u8 = np.clip(np.rint(src_clr * 255.0), 0, 255).astype(np.uint8)
    res_u8 = slimcv.vision3d.colored_icp(
        src,
        tgt,
        src_u8,
        src_u8,
        max_correspondence_distance=0.18,
        lambda_geometric=0.90,
        max_iterations=80,
    )
    assert res_u8.converged is True
    assert float(np.max(np.abs(res_u8.transformation - t_true))) < 5e-3


def test_register_ndt_voxel_lock():
    u = np.linspace(0.05, 1.95, 20, dtype=np.float64)
    gu, gv = np.meshgrid(u, u, indexing="ij")
    uu, vv = gu.ravel(), gv.ravel()
    p0 = np.stack([0.06 * np.sin(2.5 * uu), uu, vv], axis=1)
    p1 = np.stack([uu, 0.06 * np.cos(2.5 * vv), vv], axis=1)
    p2 = np.stack([uu, vv, 0.06 * np.sin(2.0 * uu) * np.cos(2.0 * vv)], axis=1)
    src = np.vstack([p0, p1, p2])

    xi_true = np.array([0.14, -0.11, 0.12, 0.10, -0.09, 0.14], dtype=np.float64)
    t_true = slimcv.linalg.se3_exp(xi_true)
    tgt = src @ t_true[:3, :3].T + t_true[:3, 3]

    res = slimcv.vision3d.register_ndt(
        src,
        tgt,
        resolution=0.45,
        max_iterations=50,
        step_size=0.1,
        outlier_ratio=0.55,
        relative_eps=1e-6,
    )
    assert res.converged is True
    assert res.fitness > 0.95
    assert _rotation_error_deg(res.transformation, t_true) < 0.5
    np.testing.assert_allclose(res.transformation[:3, 3], t_true[:3, 3], atol=1e-2)


def test_validation_errors():
    pts = np.zeros((10, 3), dtype=np.float64)
    with pytest.raises((ValueError, TypeError)):
        slimcv.vision3d.compute_fpfh(pts, pts, radius=0.0)
    with pytest.raises((ValueError, TypeError)):
        slimcv.vision3d.compute_fpfh(pts, np.zeros((9, 3)))
    with pytest.raises((ValueError, TypeError)):
        slimcv.vision3d.register_global_ransac(pts, pts, np.zeros((10, 33)), np.zeros((10, 32)))
    with pytest.raises((ValueError, TypeError)):
        slimcv.vision3d.colored_icp(pts, pts, pts, pts, lambda_geometric=1.5)
    with pytest.raises((ValueError, TypeError)):
        slimcv.vision3d.register_ndt(pts, pts, outlier_ratio=1.0)
