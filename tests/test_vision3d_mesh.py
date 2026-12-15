"""Tests for slimcv.vision3d TSDFVolume, MeshBVH, mesh ops, and PLY/OBJ I/O."""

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


def test_exports_and_signatures():
    v3d = slimcv.vision3d
    for name in (
        "TSDFVolume",
        "MeshBVH",
        "mesh_volume",
        "mesh_normals",
        "mesh_decimate_qem",
        "mesh_smooth_taubin",
        "read_ply",
        "write_ply",
        "read_obj",
        "write_obj",
    ):
        assert hasattr(v3d, name), f"Missing vision3d.{name}"

    sig_dec = inspect.signature(v3d.mesh_decimate_qem)
    assert sig_dec.parameters["boundary_weight"].kind == inspect.Parameter.KEYWORD_ONLY
    assert sig_dec.parameters["boundary_weight"].default == 10.0

    sig_smooth = inspect.signature(v3d.mesh_smooth_taubin)
    for kw in ("iterations", "lam", "mu"):
        assert sig_smooth.parameters[kw].kind == inspect.Parameter.KEYWORD_ONLY

    sig_wply = inspect.signature(v3d.write_ply)
    for kw in ("faces", "normals", "colors", "binary"):
        assert sig_wply.parameters[kw].kind == inspect.Parameter.KEYWORD_ONLY

    sig_wobj = inspect.signature(v3d.write_obj)
    assert sig_wobj.parameters["normals"].kind == inspect.Parameter.KEYWORD_ONLY

    int_doc = v3d.TSDFVolume.integrate.__doc__ or ""
    for kw in ("rgb", "depth_scale", "depth_trunc"):
        assert kw in int_doc


def test_tsdf_volume_depth_and_rgb():
    K = np.array([[60.0, 0.0, 32.0], [0.0, 60.0, 32.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    pose = np.eye(4, dtype=np.float64)
    depth = np.full((64, 64), 1.5, dtype=np.float32)

    vol = slimcv.vision3d.TSDFVolume(voxel_size=0.02, sdf_trunc=0.06, block_size=8)
    assert vol.num_blocks == 0
    vol.integrate(depth, K, pose)
    assert vol.num_blocks > 0

    verts, faces, normals = vol.extract_mesh()
    assert verts.ndim == 2 and verts.shape[1] == 3 and verts.dtype == np.float64
    assert faces.ndim == 2 and faces.shape[1] == 3 and faces.dtype == np.int64
    assert normals.shape == verts.shape and normals.dtype == np.float64
    assert len(verts) > 0 and len(faces) > 0
    np.testing.assert_allclose(verts[:, 2].mean(), 1.5, atol=0.01)
    assert normals[:, 2].mean() < -0.9

    pcd = vol.extract_point_cloud()
    assert pcd.shape == verts.shape

    # RGB integration (uint8) returns 4-tuple (verts, faces, normals, colors)
    vol_rgb = slimcv.vision3d.TSDFVolume(voxel_size=0.02, sdf_trunc=0.06, block_size=8)
    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    rgb[..., 1] = 255
    depth_mm = np.full((64, 64), 1500, dtype=np.uint16)
    vol_rgb.integrate(depth_mm, K, pose, rgb=rgb, depth_scale=1000.0, depth_trunc=4.0)
    v2, f2, n2, c2 = vol_rgb.extract_mesh()
    assert c2.shape == v2.shape
    np.testing.assert_allclose(c2.mean(axis=0), [0.0, 1.0, 0.0], atol=1e-5)


def test_tsdf_volume_color_weights():
    K = np.array([[32.0, 0.0, 15.5], [0.0, 32.0, 15.5], [0.0, 0.0, 1.0]])
    pose = np.eye(4)
    depth = np.ones((32, 32))
    green = np.zeros((*depth.shape, 3))
    green[..., 1] = 1.0
    red = np.zeros_like(green)
    red[..., 0] = 1.0
    red[:, :16, 2] = np.nan  # Left half only observes green.
    # At the outer edges only one endpoint of a crossing has valid RGB.
    green[:, [0, -1], 0] = np.inf
    red[:, [0, -1], 0] = np.inf

    frames = [(depth + 3 / 128, None), (depth, green), (depth, red)]
    for order in ((0, 1, 2), (1, 0, 2), (2, 1, 0)):
        vol = slimcv.vision3d.TSDFVolume(voxel_size=1 / 16, sdf_trunc=1 / 8)
        for i in order:
            d, rgb = frames[i]
            vol.integrate(d, K, pose, rgb=rgb)
        verts, _, _, colors = vol.extract_mesh()
        assert verts[:, 0].min() < -0.45 and verts[:, 0].max() > 0.45
        np.testing.assert_allclose(verts[:, 2], 1 + 1 / 128, atol=1e-6)
        expected = np.where(verts[:, :1] < 0, [0.0, 1.0, 0.0], [0.5, 0.5, 0.0])
        np.testing.assert_allclose(colors, expected, atol=1e-6)


@pytest.mark.parametrize("block_size", [1, 7])
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_tsdf_block_seams_with_missing_sample(block_size, axis):
    # Aim down each negative world axis. In particular, along -X a row
    # can start behind the truncation band but still cross the surface.
    pose = np.eye(4)
    pose[:3, :3] = np.roll(np.diag([-1., 1., -1.]), axis + 1, axis=0)
    K = np.array([[8., 0., 3.5], [0., 8., 3.5], [0., 0., 1.]])
    depth = np.ones((8, 8))
    depth[2, 3] = np.nan
    y, x = np.indices(depth.shape)
    rgb = np.stack((30 * x, 30 * y, x + y), axis=-1).astype(np.uint8)[:, ::-1]
    rgb.flags.writeable = False

    vol = slimcv.vision3d.TSDFVolume(voxel_size=1 / 8, sdf_trunc=1 / 4, block_size=block_size)
    vol.integrate(depth, K, pose, rgb=rgb)
    vertices, faces, normals, colors = vol.extract_mesh()
    # Every observed sample gives one vertex, even on a four-block seam.
    # The missing sample removes exactly its four incident squares.
    valid = np.isfinite(depth)
    expected = np.column_stack(((x[valid] - 3.5) / 8, (y[valid] - 3.5) / 8, depth[valid]))
    camera = vertices @ pose[:3, :3]
    order = np.lexsort((camera[:, 0], camera[:, 1]))
    np.testing.assert_allclose(camera[order], expected, atol=1e-12)
    np.testing.assert_allclose(colors[order], rgb[valid] / 255, atol=1e-7)
    np.testing.assert_allclose(normals, np.broadcast_to(-pose[:3, 2], normals.shape), atol=1e-12)
    assert faces.shape == (2 * (7 * 7 - 4), 3)


def test_mesh_bvh_ray_intersection():
    verts, faces = _make_icosphere(2, 1.0)
    bvh = slimcv.vision3d.MeshBVH(verts, faces)
    origins = np.array(
        [[0.0, 0.0, -3.0], [0.25, -0.15, -3.0], [3.0, 3.0, -3.0]],
        dtype=np.float64,
    )
    directions = np.array(
        [[0.0, 0.0, 1.0], [0.0, 0.0, 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    hit, t, tri_idx, bary = bvh.intersect_rays(origins, directions)
    assert hit.dtype == np.bool_ and hit.shape == (3,)
    assert t.dtype == np.float64 and t.shape == (3,)
    assert tri_idx.dtype == np.int64 and tri_idx.shape == (3,)
    assert bary.dtype == np.float64 and bary.shape == (3, 3)
    assert list(hit) == [True, True, False]
    assert tri_idx[2] == -1 and np.isinf(t[2])

    for i in range(2):
        fi = tri_idx[i]
        p_ray = origins[i] + t[i] * directions[i]
        p_tri = (
            bary[i, 0] * verts[faces[fi, 0]]
            + bary[i, 1] * verts[faces[fi, 1]]
            + bary[i, 2] * verts[faces[fi, 2]]
        )
        np.testing.assert_allclose(bary[i].sum(), 1.0, atol=1e-12)
        np.testing.assert_allclose(p_ray, p_tri, atol=1e-12)


def test_mesh_volume_normals_decimate_smooth():
    cube_v, cube_f = _make_unit_cube()
    assert np.isclose(slimcv.vision3d.mesh_volume(cube_v, cube_f), 1.0, atol=1e-12)
    vn, fn = slimcv.vision3d.mesh_normals(cube_v, cube_f)
    assert vn.shape == cube_v.shape and fn.shape == cube_f.shape
    np.testing.assert_allclose(np.linalg.norm(fn, axis=1), 1.0, atol=1e-12)

    sph_v, sph_f = _make_icosphere(2, 1.0)
    vol_orig = slimcv.vision3d.mesh_volume(sph_v, sph_f)

    dec_v, dec_f = slimcv.vision3d.mesh_decimate_qem(sph_v, sph_f, 80, boundary_weight=10.0)
    assert dec_f.shape == (80, 3)
    vol_dec = slimcv.vision3d.mesh_volume(dec_v, dec_f)
    assert abs(vol_dec - vol_orig) / vol_orig < 0.15

    rng = np.random.default_rng(7)
    noisy_v = sph_v * (1.0 + rng.uniform(-0.08, 0.08, size=(len(sph_v), 1)))
    var_before = np.var(np.linalg.norm(noisy_v, axis=1) - 1.0)
    smooth_v = slimcv.vision3d.mesh_smooth_taubin(noisy_v, sph_f, iterations=15, lam=0.5, mu=-0.53)
    var_after = np.var(np.linalg.norm(smooth_v, axis=1) - 1.0)
    assert var_after < 0.25 * var_before
    vol_smooth = slimcv.vision3d.mesh_volume(smooth_v, sph_f)
    assert abs(vol_smooth - vol_orig) / vol_orig < 0.05


def test_ply_and_obj_io(tmp_path):
    verts, faces = _make_unit_cube()
    vn, _ = slimcv.vision3d.mesh_normals(verts, faces)
    colors = np.linspace(0.0, 1.0, len(verts) * 3, dtype=np.float64).reshape(-1, 3)

    # PLY bytes round-trip (binary + ASCII)
    for binary in (True, False):
        blob = slimcv.vision3d.write_ply(None, verts, faces=faces, normals=vn, colors=colors, binary=binary)
        assert isinstance(blob, bytes)
        res = slimcv.vision3d.read_ply(blob)
        np.testing.assert_allclose(res["verts"], verts, atol=1e-6)
        np.testing.assert_array_equal(res["faces"], faces)
        np.testing.assert_allclose(res["normals"], vn, atol=1e-6)
        np.testing.assert_allclose(res["colors"], colors, atol=1e-6)

    # PLY file PathLike round-trip
    ply_path = tmp_path / "cube.ply"
    assert slimcv.vision3d.write_ply(ply_path, verts, faces=faces) is None
    res_file = slimcv.vision3d.read_ply(str(ply_path))
    np.testing.assert_allclose(res_file["verts"], verts, atol=1e-6)
    assert res_file["normals"] is None and res_file["colors"] is None

    # OBJ str & file round-trip
    obj_text = slimcv.vision3d.write_obj(None, verts, faces, normals=vn)
    assert isinstance(obj_text, str)
    res_obj = slimcv.vision3d.read_obj(obj_text)
    np.testing.assert_allclose(res_obj["verts"], verts, atol=1e-6)
    np.testing.assert_array_equal(res_obj["faces"], faces)
    np.testing.assert_allclose(res_obj["normals"], vn, atol=1e-6)

    obj_path = tmp_path / "cube.obj"
    assert slimcv.vision3d.write_obj(obj_path, verts, faces) is None
    res_obj_file = slimcv.vision3d.read_obj(obj_path)
    np.testing.assert_allclose(res_obj_file["verts"], verts, atol=1e-6)
    assert res_obj_file["normals"] is None
