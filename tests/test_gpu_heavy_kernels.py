"""CPU vs CUDA/Vulkan parity tests for SlimCV heavy classical GPU kernels."""
from __future__ import annotations

import numpy as np
import pytest

import slimcv as cv


@pytest.mark.parametrize("backend", ["cuda", "vulkan"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("guide_channels,src_channels,subsample", [(1, 1, 1), (3, 3, 2)])
def test_guided_filter_parity(monkeypatch, backend, dtype, guide_channels, src_channels, subsample):
    rng = np.random.default_rng(101)
    h, w = 48, 64
    g_shape = (h, w) if guide_channels == 1 else (h, w, guide_channels)
    s_shape = (h, w) if src_channels == 1 else (h, w, src_channels)
    guide = rng.uniform(0.1, 0.9, size=g_shape).astype(dtype)
    src = rng.uniform(0.1, 0.9, size=s_shape).astype(dtype)

    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "cpu")
    ref = cv.filters.guided_filter(guide, src, radius=4, eps=1e-2, subsample=subsample)

    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", backend)
    got = cv.filters.guided_filter(guide, src, radius=4, eps=1e-2, subsample=subsample)

    tol = 1e-5 if dtype == np.float32 else 1e-9
    np.testing.assert_allclose(got, ref, rtol=tol, atol=tol)


@pytest.mark.parametrize("backend", ["cuda", "vulkan"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("channels", [1, 3])
def test_bilateral_grid_parity(monkeypatch, backend, dtype, channels):
    rng = np.random.default_rng(202)
    h, w = 48, 64
    shape = (h, w) if channels == 1 else (h, w, channels)
    img = rng.uniform(0.05, 0.95, size=shape).astype(dtype)

    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "cpu")
    ref = cv.filters.bilateral_grid(img, sigma_spatial=4.0, sigma_range=0.15)

    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", backend)
    got = cv.filters.bilateral_grid(img, sigma_spatial=4.0, sigma_range=0.15)

    tol = 1e-5 if dtype == np.float32 else 1e-9
    np.testing.assert_allclose(got, ref, rtol=tol, atol=tol)


def _make_textured_pair(h: int, w: int, dx: float, dy: float):
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    def f(x, y):
        return 128.0 + 50.0 * np.sin(0.14 * x) * np.cos(0.12 * y) + 30.0 * np.cos(0.27 * x + 0.19 * y)
    return f(xx, yy).astype(np.float32), f(xx - dx, yy - dy).astype(np.float32)


@pytest.mark.parametrize("backend", ["cuda", "vulkan"])
def test_optical_flow_dis_parity(monkeypatch, backend):
    img0, img1 = _make_textured_pair(72, 88, 1.75, -1.25)

    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "cpu")
    ref = cv.registration.optical_flow_dis(
        img0, img1, preset="medium", patch_size=8, grad_descent_iters=12, variational_refinement_iters=3
    )

    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", backend)
    got = cv.registration.optical_flow_dis(
        img0, img1, preset="medium", patch_size=8, grad_descent_iters=12, variational_refinement_iters=3
    )

    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("backend", ["cuda", "vulkan"])
@pytest.mark.parametrize("pts_dtype", [np.float32, np.float64])
def test_optical_flow_pyrlk_parity(monkeypatch, backend, pts_dtype):
    img0, img1 = _make_textured_pair(80, 96, 2.25, -1.5)
    xs, ys = np.meshgrid(np.arange(16, 81, 12), np.arange(16, 65, 12))
    pts = np.stack([xs.ravel(), ys.ravel()], axis=1).astype(pts_dtype) + 0.25

    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "cpu")
    ref_pts, ref_st, ref_err = cv.registration.optical_flow_pyrlk(
        img0, img1, pts, win_size=(15, 15), max_level=3, max_iters=25, fb_threshold=0.5
    )

    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", backend)
    got_pts, got_st, got_err = cv.registration.optical_flow_pyrlk(
        img0, img1, pts, win_size=(15, 15), max_level=3, max_iters=25, fb_threshold=0.5
    )

    np.testing.assert_array_equal(got_st, ref_st)
    np.testing.assert_allclose(got_pts[ref_st], ref_pts[ref_st], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(got_err[ref_st], ref_err[ref_st], rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("backend", ["cuda", "vulkan"])
def test_tsdf_volume_parity(monkeypatch, backend):
    h, w = 64, 80
    K = np.array([[80.0, 0.0, 40.0], [0.0, 80.0, 32.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    pose1 = np.eye(4, dtype=np.float64)
    pose2 = np.eye(4, dtype=np.float64)
    pose2[0, 3] = 0.05
    pose2[1, 3] = -0.02

    yy, xx = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
    dx = (xx - 40.0) / 80.0
    dy = (yy - 32.0) / 80.0
    depth = 1.2 + 0.15 * (dx * dx + dy * dy)
    rgb = np.stack([0.2 + 0.5 * xx / w, 0.3 + 0.4 * yy / h, np.full_like(xx, 0.7)], axis=-1)

    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "cpu")
    vol_ref = cv.vision3d.TSDFVolume(voxel_size=0.03, sdf_trunc=0.09, block_size=8)
    vol_ref.integrate(depth, K, pose1, rgb=rgb, depth_scale=1.0, depth_trunc=3.0)
    vol_ref.integrate(depth, K, pose2, rgb=rgb, depth_scale=1.0, depth_trunc=3.0)
    rv, rf, rn, rc = vol_ref.extract_mesh()

    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", backend)
    vol_got = cv.vision3d.TSDFVolume(voxel_size=0.03, sdf_trunc=0.09, block_size=8)
    vol_got.integrate(depth, K, pose1, rgb=rgb, depth_scale=1.0, depth_trunc=3.0)
    vol_got.integrate(depth, K, pose2, rgb=rgb, depth_scale=1.0, depth_trunc=3.0)
    gv, gf, gn, gc = vol_got.extract_mesh()

    assert vol_got.num_blocks == vol_ref.num_blocks
    np.testing.assert_array_equal(gf, rf)
    np.testing.assert_allclose(gv, rv, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(gn, rn, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(gc, rc, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("backend", ["cuda", "vulkan"])
@pytest.mark.parametrize("geo", [False, True])
def test_patchmatch_mvs_parity(monkeypatch, backend, geo):
    h, w = 36, 44
    K0 = np.array([[60.0, 0.0, 22.0], [0.0, 60.0, 18.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    intrinsics = np.stack([K0, K0, K0], axis=0)
    poses = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], 3, axis=0)
    poses[1, 0, 3] = 0.12
    poses[2, 0, 3] = -0.10
    poses[2, 1, 3] = 0.03

    yy, xx = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
    imgs = []
    for m in range(3):
        X = ((xx - 22.0) / 60.0) * 2.0 + poses[m, 0, 3]
        Y = ((yy - 18.0) / 60.0) * 2.0 + poses[m, 1, 3]
        imgs.append(0.5 + 0.3 * np.sin(7.0 * X + 3.0 * Y) * np.cos(5.0 * X - 6.0 * Y))

    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "cpu")
    rd, rn, rc = cv.vision3d.patchmatch_mvs(
        imgs, intrinsics, poses, depth_min=1.2, depth_max=3.0,
        ref_index=0, window_radius=2, iterations=2, geometric_consistency=geo
    )

    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", backend)
    gd, gn, gc = cv.vision3d.patchmatch_mvs(
        imgs, intrinsics, poses, depth_min=1.2, depth_max=3.0,
        ref_index=0, window_radius=2, iterations=2, geometric_consistency=geo
    )

    np.testing.assert_allclose(gd, rd, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(gn, rn, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(gc, rc, rtol=1e-4, atol=1e-4)
