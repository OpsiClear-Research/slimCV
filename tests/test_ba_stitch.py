import numpy as np
import pytest

import slimcv
from slimcv import calib3d, transform


def test_bundle_adjust_pinhole_and_fisheye():
    rng = np.random.default_rng(42)
    K_true = np.array([[720.0, 0.0, 320.0], [0.0, 725.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist_true = np.array([-0.15, 0.04, 0.001, -0.001, 0.0], dtype=np.float64)

    n_cams = 4
    n_pts = 36
    rvecs_true = np.array(
        [[0.0, 0.1 * (c - 1.5), -0.02 * c] for c in range(n_cams)],
        dtype=np.float64,
    )
    tvecs_true = np.array(
        [[-0.4 * c, 0.05 * np.sin(c), 0.1 * (c % 2)] for c in range(n_cams)],
        dtype=np.float64,
    )
    pts_true = np.column_stack([
        rng.uniform(-1.0, 1.0, size=n_pts) + 0.5,
        rng.uniform(-0.8, 0.8, size=n_pts),
        rng.uniform(3.5, 5.5, size=n_pts),
    ])

    cam_idx = []
    pt_idx = []
    uvs = []
    for c in range(n_cams):
        uv = calib3d.project_points(pts_true, rvecs_true[c], tvecs_true[c], K_true, dist_true, model="pinhole")
        for p in range(n_pts):
            cam_idx.append(c)
            pt_idx.append(p)
            uvs.append(uv[p])
    obs_cam_idx = np.array(cam_idx, dtype=np.int32)
    obs_pt_idx = np.array(pt_idx, dtype=np.int32)
    obs_uv = np.array(uvs, dtype=np.float64)

    rvecs_init = rvecs_true.copy()
    tvecs_init = tvecs_true.copy()
    rvecs_init[1:] += rng.normal(0.0, 0.02, size=(n_cams - 1, 3))
    tvecs_init[1:] += rng.normal(0.0, 0.03, size=(n_cams - 1, 3))
    pts_init = pts_true + rng.normal(0.0, 0.04, size=pts_true.shape)
    K_init = np.array([[700.0, 0.0, 324.0], [0.0, 740.0, 236.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist_init = np.zeros(5, dtype=np.float64)

    res = calib3d.bundle_adjust(
        rvecs_init,
        tvecs_init,
        K_init,
        dist_init,
        pts_init,
        obs_cam_idx,
        obs_pt_idx,
        obs_uv,
        model="pinhole",
        fixed_cams=1,
        optimize_intrinsics=True,
        optimize_distortion=True,
        loss="linear",
        f_scale=1.0,
        max_iters=50,
    )
    assert set(res.keys()) == {
        "rvecs", "tvecs", "K", "dist_coeffs", "points_3d",
        "initial_rmse", "final_rmse", "iterations", "converged",
    }
    assert res["converged"] is True
    assert res["final_rmse"] < 1e-4
    assert res["final_rmse"] < res["initial_rmse"]
    np.testing.assert_allclose(res["rvecs"][0], rvecs_init[0], atol=1e-12)
    np.testing.assert_allclose(res["tvecs"][0], tvecs_init[0], atol=1e-12)
    np.testing.assert_allclose(res["dist_coeffs"][:2], dist_true[:2], atol=1e-2)

    # Robust Cauchy BA under outliers + fisheye model
    fdist = np.array([0.07, -0.02, 0.003, -0.001], dtype=np.float64)
    uvs_fe = []
    for c in range(n_cams):
        uv = calib3d.project_points(pts_true, rvecs_true[c], tvecs_true[c], K_true, fdist, model="fisheye")
        uvs_fe.append(uv)
    obs_uv_fe = np.vstack(uvs_fe)
    obs_uv_fe[::11] += np.array([40.0, -30.0])

    res_fe = calib3d.bundle_adjust(
        rvecs_init,
        tvecs_init,
        K_true,
        np.zeros(4, dtype=np.float64),
        pts_init,
        obs_cam_idx,
        obs_pt_idx,
        obs_uv_fe,
        model="fisheye",
        fixed_cams=1,
        optimize_intrinsics=False,
        optimize_distortion=True,
        loss="cauchy",
        f_scale=1.0,
        max_iters=50,
    )
    assert res_fe["iterations"] > 0
    assert np.isfinite(res_fe["final_rmse"])


def test_cylindrical_and_spherical_warp_gray_and_rgb():
    h, w = 49, 65
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    gray = np.sin(xx * 0.2) * np.cos(yy * 0.15)
    rgb = np.stack([xx / (w - 1), yy / (h - 1), np.full((h, w), 0.5)], axis=-1)

    for fn in (transform.cylindrical_warp, transform.spherical_warp):
        out_g = fn(gray, 60.0, order="linear", mode="constant", cval=-1.0)
        assert out_g.shape == gray.shape and out_g.dtype == gray.dtype
        assert np.all(np.isfinite(out_g))
        np.testing.assert_allclose(out_g[24, 32], gray[24, 32], atol=1e-12)

        out_c = fn(rgb, 60.0, center=(32.0, 24.0), order="cubic", mode="reflect")
        assert out_c.shape == rgb.shape and out_c.dtype == rgb.dtype
        np.testing.assert_allclose(out_c[24, 32], rgb[24, 32], atol=1e-10)

        rgb_u8 = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
        out_u8 = fn(rgb_u8, 60.0)
        assert out_u8.dtype == np.uint8 and out_u8.shape == rgb_u8.shape


@pytest.mark.parametrize("projection", ["cylindrical", "spherical", "planar"])
@pytest.mark.parametrize("seam_method", ["graphcut", "voronoi"])
def test_stitch_panorama_views_and_gain_comp(projection, seam_method):
    scene_h, scene_w = 140, 260
    yy, xx = np.mgrid[0:scene_h, 0:scene_w].astype(np.float64)
    p1 = 0.25 * np.sin(0.0012 * xx * xx + 0.03 * yy)
    p2 = 0.20 * np.cos(0.0009 * yy * yy + 0.05 * xx + 0.002 * xx * yy)
    p3 = 0.15 * np.sin(0.11 * xx + 0.07 * yy) * np.cos(0.037 * xx - 0.043 * yy)
    scene = np.stack([
        np.clip(0.45 + p1 + p2, 0.0, 1.0),
        np.clip(0.45 + p2 + p3, 0.0, 1.0),
        np.clip(0.45 + p3 - p1, 0.0, 1.0),
    ], axis=-1)
    rng = np.random.default_rng(99)
    for k in range(55):
        cx = int(rng.integers(10, scene_w - 10))
        cy = int(rng.integers(10, scene_h - 10))
        rad = int(rng.integers(4, 10))
        col = rng.uniform(0.05, 0.95, size=3)
        scene[cy - rad : cy + rad + 1, cx - rad : cx + rad + 1] = col

    vh, vw = 100, 130
    offsets = [15, 70, 120]
    gains = [1.0, 0.85, 1.1]
    views = [
        np.clip(scene[20 : 20 + vh, ox : ox + vw] * g_fac, 0.0, 1.0)
        for ox, g_fac in zip(offsets, gains)
    ]

    pano = transform.stitch_panorama(
        views,
        projection=projection,
        blend_levels=4,
        gain_comp=True,
        seam_method=seam_method,
    )
    assert pano.ndim == 3 and pano.shape[2] == 3
    assert pano.dtype == np.float64
    assert pano.shape[0] >= (vh * 3) // 4 and pano.shape[1] > vw + 50
    assert np.all(np.isfinite(pano))
    assert np.min(pano) >= 0.0 and np.max(pano) <= 1.0

    # uint8 grayscale roundtrip
    views_u8 = [
        np.clip(np.round(v[:, :, 0] * 255.0), 0, 255).astype(np.uint8)
        for v in views
    ]
    pano_u8 = transform.stitch_panorama(views_u8, projection=projection, seam_method=seam_method)
    assert pano_u8.ndim == 2 and pano_u8.dtype == np.uint8
    assert pano_u8.shape[1] > vw + 50
