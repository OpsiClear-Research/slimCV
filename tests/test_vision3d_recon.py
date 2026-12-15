"""Tests for slimcv.vision3d 3D reconstruction (Poisson, Ball-Pivoting, PatchMatch MVS)."""

import inspect
import numpy as np
import pytest
import slimcv


def _make_fibonacci_sphere(n_pts: int = 1200, radius: float = 1.0):
    i = np.arange(n_pts, dtype=np.float64)
    y = 1.0 - (2.0 * i + 1.0) / n_pts
    r = np.sqrt(np.maximum(0.0, 1.0 - y * y))
    theta = np.pi * (3.0 - np.sqrt(5.0)) * i
    normals = np.column_stack([np.cos(theta) * r, y, np.sin(theta) * r])
    points = normals * radius
    return points, normals


def _make_torus(nu: int = 50, nv: int = 28, major_r: float = 1.0, minor_r: float = 0.35):
    u = np.linspace(0.0, 2.0 * np.pi, nu, endpoint=False)
    v = np.linspace(0.0, 2.0 * np.pi, nv, endpoint=False)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    cu, su = np.cos(uu), np.sin(uu)
    cv, sv = np.cos(vv), np.sin(vv)
    normals = np.stack([cu * cv, su * cv, sv], axis=-1).reshape(-1, 3)
    points = np.stack(
        [(major_r + minor_r * cv) * cu, (major_r + minor_r * cv) * su, minor_r * sv],
        axis=-1,
    ).reshape(-1, 3)
    return points, normals


def test_exports_and_signatures():
    v3d = slimcv.vision3d
    for name in (
        "poisson_surface_reconstruction",
        "ball_pivoting_mesh",
        "patchmatch_mvs",
    ):
        assert hasattr(v3d, name), f"Missing vision3d.{name}"

    sig_p = inspect.signature(v3d.poisson_surface_reconstruction)
    assert list(sig_p.parameters.keys()) == [
        "points",
        "normals",
        "depth",
        "point_weight",
        "scale",
    ]
    assert sig_p.parameters["depth"].default == 6
    assert sig_p.parameters["point_weight"].default == 4.0
    assert sig_p.parameters["scale"].default == 1.1

    sig_b = inspect.signature(v3d.ball_pivoting_mesh)
    assert list(sig_b.parameters.keys()) == ["points", "normals", "radii"]

    sig_m = inspect.signature(v3d.patchmatch_mvs)
    assert list(sig_m.parameters.keys()) == [
        "images",
        "intrinsics",
        "poses",
        "depth_min",
        "depth_max",
        "ref_index",
        "window_radius",
        "iterations",
        "geometric_consistency",
    ]
    assert sig_m.parameters["ref_index"].default == 0
    assert sig_m.parameters["window_radius"].default == 3
    assert sig_m.parameters["iterations"].default == 3
    assert sig_m.parameters["geometric_consistency"].default is True


def test_poisson_sphere_and_torus():
    v3d = slimcv.vision3d
    pts, nrms = _make_fibonacci_sphere(1500, radius=1.0)
    verts, faces, densities = v3d.poisson_surface_reconstruction(
        pts, nrms, depth=5, point_weight=4.0, scale=1.15
    )

    assert verts.dtype == np.float64 and verts.ndim == 2 and verts.shape[1] == 3
    assert faces.dtype == np.int64 and faces.ndim == 2 and faces.shape[1] == 3
    assert densities.dtype == np.float64 and densities.ndim == 1
    assert densities.shape[0] == verts.shape[0]
    assert verts.shape[0] > 100 and faces.shape[0] > 100
    assert np.all(np.isfinite(verts))
    assert np.all(np.isfinite(densities)) and np.all(densities >= 0.0)
    assert np.mean(densities) > 0.0

    radii = np.linalg.norm(verts, axis=1)
    assert abs(np.mean(radii) - 1.0) < 0.05

    vol = v3d.mesh_volume(verts, faces)
    expected_vol = (4.0 / 3.0) * np.pi
    assert vol > 0.0
    assert abs(vol - expected_vol) / expected_vol < 0.12

    # Torus reconstruction
    t_pts, t_nrms = _make_torus()
    t_verts, t_faces, t_dens = v3d.poisson_surface_reconstruction(
        t_pts, t_nrms, depth=5, point_weight=4.0, scale=1.15
    )
    assert t_verts.shape[0] > 100 and t_faces.shape[0] > 100
    assert t_dens.shape == (t_verts.shape[0],)
    t_vol = v3d.mesh_volume(t_verts, t_faces)
    expected_t_vol = 2.0 * (np.pi ** 2) * 1.0 * (0.35 ** 2)
    assert t_vol > 0.0
    assert abs(t_vol - expected_t_vol) / expected_t_vol < 0.2


def test_poisson_validation():
    v3d = slimcv.vision3d
    pts, nrms = _make_fibonacci_sphere(100)
    with pytest.raises(ValueError):
        v3d.poisson_surface_reconstruction(pts, nrms, depth=1)
    with pytest.raises(ValueError):
        v3d.poisson_surface_reconstruction(pts, nrms, depth=10)
    with pytest.raises(ValueError):
        v3d.poisson_surface_reconstruction(pts, nrms, scale=1.0)
    with pytest.raises(ValueError):
        v3d.poisson_surface_reconstruction(pts, nrms, point_weight=-0.5)
    with pytest.raises(ValueError):
        v3d.poisson_surface_reconstruction(pts[:-1], nrms)
    bad_nrms = nrms.copy()
    bad_nrms[0] = 0.0
    with pytest.raises(ValueError):
        v3d.poisson_surface_reconstruction(pts, bad_nrms)


def test_ball_pivoting_sphere():
    v3d = slimcv.vision3d
    pts, nrms = _make_fibonacci_sphere(350, radius=1.0)
    verts, faces = v3d.ball_pivoting_mesh(pts, nrms, [0.16, 0.25, 0.45])

    assert verts.dtype == np.float64 and verts.shape == (350, 3)
    assert faces.dtype == np.int64 and faces.ndim == 2 and faces.shape[1] == 3
    assert faces.shape[0] > 400
    assert np.all(faces >= 0) and np.all(faces < verts.shape[0])

    # Check manifoldness and outward face orientation
    edge_counts = {}
    tri_set = set()
    for f in faces:
        i0, i1, i2 = int(f[0]), int(f[1]), int(f[2])
        assert len({i0, i1, i2}) == 3
        key = tuple(sorted((i0, i1, i2)))
        assert key not in tri_set
        tri_set.add(key)
        for a, b in ((i0, i1), (i1, i2), (i2, i0)):
            ek = (min(a, b), max(a, b))
            edge_counts[ek] = edge_counts.get(ek, 0) + 1
            assert edge_counts[ek] <= 2

    vol = v3d.mesh_volume(verts, faces)
    expected_vol = (4.0 / 3.0) * np.pi
    assert vol > 0.0
    assert abs(vol - expected_vol) / expected_vol < 0.15


def test_ball_pivoting_validation():
    v3d = slimcv.vision3d
    pts, nrms = _make_fibonacci_sphere(60)
    with pytest.raises(ValueError):
        v3d.ball_pivoting_mesh(pts, nrms, [])
    with pytest.raises(ValueError):
        v3d.ball_pivoting_mesh(pts, nrms, [0.1, -0.2])
    with pytest.raises(ValueError):
        v3d.ball_pivoting_mesh(pts[:0], nrms[:0], [0.2])


def _render_synthetic_mvs_scene(h: int = 48, w: int = 64):
    fx = fy = 60.0
    cx = (w - 1) * 0.5
    cy = (h - 1) * 0.5
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    offsets = [(0.0, 0.0), (0.25, 0.0), (-0.2, 0.15)]
    m = len(offsets)
    intrinsics = np.broadcast_to(K, (m, 3, 3)).copy()
    poses = np.broadcast_to(np.eye(4, dtype=np.float64), (m, 4, 4)).copy()
    for i, (ox, oy) in enumerate(offsets):
        poses[i, 0, 3] = ox
        poses[i, 1, 3] = oy

    n_w = np.array([0.15, -0.1, -1.0], dtype=np.float64)
    n_w /= np.linalg.norm(n_w)
    plane_d = 2.2 * n_w[2]

    uu, vv = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    rx = (uu - cx) / fx
    ry = (vv - cy) / fy

    images = []
    gt_depths = []
    for ox, oy in offsets:
        z_bg = (plane_d - n_w[0] * ox - n_w[1] * oy) / (n_w[0] * rx + n_w[1] * ry + n_w[2])
        wx = ox + z_bg * rx
        wy = oy + z_bg * ry
        z = z_bg.copy()

        z_box = 1.5
        bx = ox + z_box * rx
        by = oy + z_box * ry
        mask = (np.abs(bx) <= 0.35) & (np.abs(by) <= 0.25)
        z[mask] = z_box
        wx[mask] = bx[mask]
        wy[mask] = by[mask]

        tex = 0.5 + 0.25 * np.sin(11.0 * wx + 5.0 * wy) + 0.2 * np.cos(17.0 * wy - 7.0 * wx)
        images.append(tex)
        gt_depths.append(z)

    return np.stack(images, axis=0), intrinsics, poses, gt_depths


def test_patchmatch_mvs_box_and_plane():
    v3d = slimcv.vision3d
    images, intrinsics, poses, gt_depths = _render_synthetic_mvs_scene()
    h, w = images.shape[1], images.shape[2]

    depth, normals, conf = v3d.patchmatch_mvs(
        images,
        intrinsics,
        poses,
        depth_min=1.0,
        depth_max=3.5,
        ref_index=0,
        window_radius=3,
        iterations=3,
        geometric_consistency=True,
    )
    assert depth.dtype == np.float64 and depth.shape == (h, w)
    assert normals.dtype == np.float64 and normals.shape == (h, w, 3)
    assert conf.dtype == np.float64 and conf.shape == (h, w)
    assert np.all(np.isfinite(depth))
    assert np.all((conf >= 0.0) & (conf <= 1.0))

    n_norms = np.linalg.norm(normals, axis=-1)
    assert np.allclose(n_norms, 1.0, atol=1e-6)

    interior = np.s_[6:-6, 6:-6]
    err = np.abs(depth[interior] - gt_depths[0][interior])
    assert np.median(err) < 0.05
    assert np.mean(conf[interior]) > 0.5

    # Also test uint8 RGB list input + non-zero ref_index + geometric_consistency=False
    rgb_u8_list = [
        np.clip(np.repeat(img[..., None], 3, axis=-1) * 255.0, 0, 255).astype(np.uint8)
        for img in images
    ]
    d1, n1, c1 = v3d.patchmatch_mvs(
        rgb_u8_list,
        intrinsics,
        poses,
        depth_min=1.0,
        depth_max=3.5,
        ref_index=1,
        window_radius=3,
        iterations=3,
        geometric_consistency=False,
    )
    assert d1.shape == (h, w) and n1.shape == (h, w, 3) and c1.shape == (h, w)
    assert np.median(np.abs(d1[interior] - gt_depths[1][interior])) < 0.08


def test_patchmatch_mvs_validation():
    v3d = slimcv.vision3d
    images, intrinsics, poses, _ = _render_synthetic_mvs_scene()
    with pytest.raises(ValueError):
        v3d.patchmatch_mvs(images[:1], intrinsics[:1], poses[:1], 1.0, 3.5)
    with pytest.raises(ValueError):
        v3d.patchmatch_mvs(images, intrinsics, poses, 3.5, 1.0)
    with pytest.raises(ValueError):
        v3d.patchmatch_mvs(images, intrinsics, poses, 0.0, 3.5)
    with pytest.raises(ValueError):
        v3d.patchmatch_mvs(images, intrinsics, poses, 1.0, 3.5, ref_index=3)
    with pytest.raises(ValueError):
        v3d.patchmatch_mvs(images, intrinsics, poses, 1.0, 3.5, window_radius=0)
    with pytest.raises(ValueError):
        v3d.patchmatch_mvs(images, intrinsics, poses, 1.0, 3.5, iterations=0)
