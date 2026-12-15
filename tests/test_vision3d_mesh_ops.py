"""Tests for Cycle 6 MeshBVH closest_points/signed_distance and mesh geometry ops."""

import inspect
import numpy as np
import pytest
import slimcv


def _make_unit_cube():
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 1], [0, 3, 2],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [0, 4, 7], [0, 7, 3],
            [1, 2, 6], [1, 6, 5],
        ],
        dtype=np.int64,
    )
    return verts, faces


def _make_icosphere(subdivisions: int = 2, radius: float = 1.0):
    t = (1.0 + np.sqrt(5.0)) * 0.5
    verts = [
        [-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
        [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
        [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1],
    ]
    verts = [list(np.array(v, dtype=np.float64) / np.linalg.norm(v)) for v in verts]
    faces = [
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ]
    for _ in range(subdivisions):
        cache = {}

        def get_mid(a: int, b: int) -> int:
            key = (min(a, b), max(a, b))
            if key in cache:
                return cache[key]
            m = 0.5 * (np.array(verts[a]) + np.array(verts[b]))
            m /= np.linalg.norm(m)
            idx = len(verts)
            verts.append(m.tolist())
            cache[key] = idx
            return idx

        next_faces = []
        for v0, v1, v2 in faces:
            a = get_mid(v0, v1)
            b = get_mid(v1, v2)
            c = get_mid(v2, v0)
            next_faces.extend([[v0, a, c], [v1, b, a], [v2, c, b], [a, b, c]])
        faces = next_faces
    return np.asarray(verts, dtype=np.float64) * radius, np.asarray(faces, dtype=np.int64)


def _make_planar_grid(nx: int, ny: int, lx: float = 1.0, ly: float = 1.0):
    xs = np.linspace(0.0, lx, nx)
    ys = np.linspace(0.0, ly, ny)
    gx, gy = np.meshgrid(xs, ys)
    verts = np.stack([gx.ravel(), gy.ravel(), np.zeros(nx * ny)], axis=1)
    faces = []
    for y in range(ny - 1):
        for x in range(nx - 1):
            i0 = y * nx + x
            i1 = i0 + 1
            i2 = i0 + nx
            i3 = i2 + 1
            faces.append([i0, i1, i3])
            faces.append([i0, i3, i2])
    return verts, np.asarray(faces, dtype=np.int64)


def _count_boundary_edges(faces: np.ndarray) -> int:
    counts = {}
    for f in faces:
        for k in range(3):
            a = int(f[k])
            b = int(f[(k + 1) % 3])
            key = (min(a, b), max(a, b))
            counts[key] = counts.get(key, 0) + 1
    return sum(1 for c in counts.values() if c == 1)


def test_exports_and_signatures():
    v3d = slimcv.vision3d
    for name in (
        "mesh_geodesic_distance",
        "mesh_remesh_isotropic",
        "mesh_fill_holes",
        "mesh_parameterize_lscm",
    ):
        assert hasattr(v3d, name), f"Missing vision3d.{name}"
        assert name in v3d.__all__

    assert hasattr(v3d.MeshBVH, "closest_points")
    assert hasattr(v3d.MeshBVH, "signed_distance")
    assert "time_scale" in inspect.signature(v3d.mesh_geodesic_distance).parameters
    assert "iterations" in inspect.signature(v3d.mesh_remesh_isotropic).parameters
    assert "max_boundary_edges" in inspect.signature(v3d.mesh_fill_holes).parameters


def test_bvh_closest_points_and_signed_distance():
    verts, faces = _make_unit_cube()
    bvh = slimcv.vision3d.MeshBVH(verts, faces)
    queries = np.array(
        [
            [0.5, 0.5, 0.5],     # inside (-0.5)
            [0.2, 0.4, 0.05],    # inside (-0.05)
            [0.5, 0.5, 0.0],     # on surface (0.0)
            [1.5, 0.5, 0.5],     # outside face (+0.5)
            [1.3, 1.4, 0.5],     # outside edge (+0.5)
            [2.0, 3.0, 3.0],     # outside vertex (+3.0)
        ],
        dtype=np.float64,
    )
    pts, dists, tri_idx, bary = bvh.closest_points(queries)
    assert pts.shape == (6, 3) and pts.dtype == np.float64
    assert dists.shape == (6,) and dists.dtype == np.float64
    assert tri_idx.shape == (6,) and tri_idx.dtype == np.int64
    assert bary.shape == (6, 3) and bary.dtype == np.float64
    np.testing.assert_allclose(bary.sum(axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(dists, [0.5, 0.05, 0.0, 0.5, 0.5, 3.0], atol=1e-12)
    np.testing.assert_allclose(pts[5], [1.0, 1.0, 1.0], atol=1e-12)

    sdf = bvh.signed_distance(queries)
    assert sdf.shape == (6,) and sdf.dtype == np.float64
    np.testing.assert_allclose(sdf, [-0.5, -0.05, 0.0, 0.5, 0.5, 3.0], atol=1e-12)

    sph_v, sph_f = _make_icosphere(3, 1.5)
    sph_bvh = slimcv.vision3d.MeshBVH(sph_v, sph_f)
    sph_q = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.5, 0.5, 0.5]], dtype=np.float64)
    sph_sdf = sph_bvh.signed_distance(sph_q)
    assert sph_sdf[0] < -1.45
    np.testing.assert_allclose(sph_sdf[1], 0.5, atol=0.02)
    assert sph_sdf[2] < 0.0


def test_mesh_geodesic_distance_plane_and_sphere():
    verts, faces = _make_planar_grid(15, 15, 1.0, 1.0)
    src = 7 * 15 + 7
    geo = slimcv.vision3d.mesh_geodesic_distance(verts, faces, [src], time_scale=1.0)
    assert geo.shape == (len(verts),) and geo.dtype == np.float64
    assert np.isclose(geo[src], 0.0, atol=1e-12)
    exact = np.linalg.norm(verts[:, :2] - np.array([0.5, 0.5]), axis=1)
    assert np.max(np.abs(geo - exact)) < 0.06

    sph_v, sph_f = _make_icosphere(3, 1.0)
    s_geo = slimcv.vision3d.mesh_geodesic_distance(sph_v, sph_f, [0], time_scale=1.0)
    exact_s = np.arccos(np.clip(sph_v @ sph_v[0], -1.0, 1.0))
    assert np.mean(np.abs(s_geo - exact_s)) < 0.05


def test_mesh_remesh_isotropic():
    sph_v, sph_f = _make_icosphere(1, 1.0)
    target_l = 0.25
    rv, rf = slimcv.vision3d.mesh_remesh_isotropic(sph_v, sph_f, target_l, iterations=5)
    assert rv.dtype == np.float64 and rf.dtype == np.int64
    assert len(rv) > len(sph_v) and len(rf) > len(sph_f)
    assert _count_boundary_edges(rf) == 0

    orig_bvh = slimcv.vision3d.MeshBVH(sph_v, sph_f)
    _, surf_dists, _, _ = orig_bvh.closest_points(rv)
    assert np.max(surf_dists) < 1e-10

    edges = np.concatenate([rf[:, [0, 1]], rf[:, [1, 2]], rf[:, [2, 0]]], axis=0)
    lens = np.linalg.norm(rv[edges[:, 1]] - rv[edges[:, 0]], axis=1)
    assert 0.75 * target_l < np.mean(lens) < 1.3 * target_l

    sph2_v, sph2_f = _make_icosphere(2, 1.0)
    rv2, _ = slimcv.vision3d.mesh_remesh_isotropic(sph2_v, sph2_f, 0.18, iterations=5)
    radii = np.linalg.norm(rv2, axis=1)
    assert np.mean(np.abs(radii - 1.0)) < 0.02


def test_mesh_fill_holes():
    cube_v, cube_f = _make_unit_cube()
    punctured_f = cube_f[2:]  # remove z=0 quad face (4 boundary edges)
    assert _count_boundary_edges(punctured_f) == 4

    fv, ff = slimcv.vision3d.mesh_fill_holes(cube_v, punctured_f, max_boundary_edges=64)
    assert fv.dtype == np.float64 and ff.dtype == np.int64
    assert _count_boundary_edges(ff) == 0
    assert np.isclose(slimcv.vision3d.mesh_volume(fv, ff), 1.0, atol=1e-10)

    sph_v, sph_f = _make_icosphere(2, 1.0)
    mask = ~np.any(sph_f == 0, axis=1)
    sph_punctured = sph_f[mask]
    assert _count_boundary_edges(sph_punctured) >= 5
    sv2, sf2 = slimcv.vision3d.mesh_fill_holes(sph_v, sph_punctured, max_boundary_edges=64)
    assert _count_boundary_edges(sf2) == 0


def test_mesh_parameterize_lscm():
    verts, faces = _make_planar_grid(6, 5, 2.0, 1.5)
    uv = slimcv.vision3d.mesh_parameterize_lscm(verts, faces)
    assert uv.shape == (len(verts), 2) and uv.dtype == np.float64
    assert np.all(np.isfinite(uv))

    # Open hemisphere test: zero inverted UV triangles.
    sph_v, sph_f = _make_icosphere(2, 1.0)
    zc = sph_v[sph_f].mean(axis=1)[:, 2]
    h_faces = sph_f[zc > 0.0]
    used, inv = np.unique(h_faces, return_inverse=True)
    h_verts = sph_v[used]
    h_faces = inv.reshape(-1, 3)

    h_uv = slimcv.vision3d.mesh_parameterize_lscm(h_verts, h_faces)
    assert h_uv.shape == (len(h_verts), 2)
    assert np.all(np.isfinite(h_uv))
    e1 = h_uv[h_faces[:, 1]] - h_uv[h_faces[:, 0]]
    e2 = h_uv[h_faces[:, 2]] - h_uv[h_faces[:, 0]]
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    assert np.all(det > 0.0)
