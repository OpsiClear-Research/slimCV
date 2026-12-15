import inspect

import numpy as np
import pytest

from slimcv import feature, measure, transform


def _analytical_sphere_cone_beam(shape, angles, dso=200.0, dsd=400.0, det_shape=(40, 40), center=(1.5, -1.0, 0.0), radius=5.0):
    """Analytically compute cone-beam line integrals through a uniform sphere."""
    n_ang = len(angles)
    dv, du = det_shape
    projs = np.zeros((n_ang, dv, du), dtype=np.float64)
    cu = 0.5 * (du - 1)
    cv = 0.5 * (dv - 1)
    cx0, cy0, cz0 = center

    u_grid = np.arange(du, dtype=np.float64) - cu
    v_grid = np.arange(dv, dtype=np.float64) - cv
    vv, uu = np.meshgrid(v_grid, u_grid, indexing="ij")

    for k, theta in enumerate(angles):
        c = np.cos(theta)
        s = np.sin(theta)
        sx, sy, sz = dso * c, dso * s, 0.0
        px = (dso - dsd) * c - uu * s
        py = (dso - dsd) * s + uu * c
        pz = vv
        rx = px - sx
        ry = py - sy
        rz = pz - sz
        norm = np.sqrt(rx * rx + ry * ry + rz * rz)
        dx, dy, dz = rx / norm, ry / norm, rz / norm

        ox, oy, oz = sx - cx0, sy - cy0, sz - cz0
        b = ox * dx + oy * dy + oz * dz
        c_val = ox * ox + oy * oy + oz * oz - radius * radius
        disc = b * b - c_val
        mask = disc > 0.0
        projs[k, mask] = 2.0 * np.sqrt(disc[mask])
    return projs


def test_public_signatures():
    sig_fdk = inspect.signature(transform.iradon_fdk)
    assert list(sig_fdk.parameters.keys()) == [
        "projections", "angles", "dso", "dsd", "volume_shape", "filter_name"
    ]
    assert sig_fdk.parameters["dso"].kind == inspect.Parameter.KEYWORD_ONLY
    assert sig_fdk.parameters["dso"].default == 200.0
    assert sig_fdk.parameters["dsd"].default == 400.0
    assert sig_fdk.parameters["volume_shape"].default is None
    assert sig_fdk.parameters["filter_name"].default == "ramp"

    sig_cgls = inspect.signature(transform.iradon_cgls_3d)
    assert list(sig_cgls.parameters.keys()) == [
        "projections", "angles", "dso", "dsd", "volume_shape", "num_iter", "damping"
    ]
    assert sig_cgls.parameters["num_iter"].kind == inspect.Parameter.KEYWORD_ONLY
    assert sig_cgls.parameters["num_iter"].default == 15
    assert sig_cgls.parameters["damping"].default == 0.0

    sig_glrlm = inspect.signature(measure.radiomics_glrlm)
    assert list(sig_glrlm.parameters.keys()) == ["image", "mask", "levels", "distances"]
    assert sig_glrlm.parameters["mask"].kind == inspect.Parameter.KEYWORD_ONLY
    assert sig_glrlm.parameters["levels"].default == 32
    assert sig_glrlm.parameters["distances"].default == (1,)

    sig_glszm = inspect.signature(measure.radiomics_glszm)
    assert list(sig_glszm.parameters.keys()) == ["image", "mask", "levels"]
    assert sig_glszm.parameters["mask"].kind == inspect.Parameter.KEYWORD_ONLY
    assert sig_glszm.parameters["levels"].default == 32

    sig_ngtdm = inspect.signature(measure.radiomics_ngtdm)
    assert list(sig_ngtdm.parameters.keys()) == ["image", "mask", "levels", "distance"]
    assert sig_ngtdm.parameters["mask"].kind == inspect.Parameter.KEYWORD_ONLY
    assert sig_ngtdm.parameters["levels"].default == 32
    assert sig_ngtdm.parameters["distance"].default == 1

    sig_vlad = inspect.signature(feature.vlad_encode)
    assert list(sig_vlad.parameters.keys()) == [
        "descriptors", "codebook", "power_norm", "intra_norm", "l2_norm"
    ]
    assert sig_vlad.parameters["power_norm"].kind == inspect.Parameter.KEYWORD_ONLY
    assert sig_vlad.parameters["power_norm"].default is True
    assert sig_vlad.parameters["intra_norm"].default is True
    assert sig_vlad.parameters["l2_norm"].default is True


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("filter_name", ["ramp", "shepp-logan", "cosine", "hann"])
def test_iradon_fdk_reconstruction(dtype, filter_name):
    angles = np.linspace(0.0, 2.0 * np.pi, 48, endpoint=False)
    projs = _analytical_sphere_cone_beam((20, 20, 20), angles, det_shape=(40, 40)).astype(dtype)
    rec = transform.iradon_fdk(projs, angles, dso=200.0, dsd=400.0,
                               volume_shape=(20, 20, 20), filter_name=filter_name)
    assert rec.shape == (20, 20, 20)
    assert rec.dtype == np.float64

    z, y, x = np.ogrid[:20, :20, :20]
    cx, cy, cz = 9.5 + 1.5, 9.5 - 1.0, 9.5
    sphere = ((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) <= 3.5 ** 2
    outside = ((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) >= 7.0 ** 2
    assert rec[sphere].mean() > 0.70
    assert abs(rec[outside].mean()) < 0.15


def test_iradon_fdk_default_shape_and_errors():
    angles = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
    projs = np.zeros((8, 12, 14), dtype=np.float32)
    rec = transform.iradon_fdk(projs, angles)
    assert rec.shape == (12, 14, 14)
    assert rec.dtype == np.float64
    np.testing.assert_allclose(rec, 0.0)

    with pytest.raises(ValueError):
        transform.iradon_fdk(projs, angles, filter_name="unknown")
    with pytest.raises(ValueError):
        transform.iradon_fdk(projs, angles[:-1])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_iradon_cgls_3d_reconstruction(dtype):
    angles = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False)
    projs = _analytical_sphere_cone_beam((16, 16, 16), angles, det_shape=(32, 32), radius=4.0).astype(dtype)
    rec = transform.iradon_cgls_3d(
        projs, angles, dso=200.0, dsd=400.0, volume_shape=(16, 16, 16), num_iter=12, damping=0.1
    )
    assert rec.shape == (16, 16, 16)
    assert rec.dtype == np.float64

    z, y, x = np.ogrid[:16, :16, :16]
    cx, cy, cz = 7.5 + 1.5, 7.5 - 1.0, 7.5
    sphere = ((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) <= 3.0 ** 2
    outside = ((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) >= 6.0 ** 2
    assert rec[sphere].mean() > 0.65
    assert abs(rec[outside].mean()) < 0.15


def test_radiomics_glrlm_2d_and_3d():
    img2d = np.array([
        [0, 0, 1],
        [0, 1, 1],
        [2, 2, 2],
    ], dtype=np.float64)
    res = measure.radiomics_glrlm(img2d, levels=3, distances=(1,))
    assert set(res.keys()) == {"matrix", "sre", "lre", "gln", "rln", "rp"}
    expected_mat = np.array([
        [6, 3, 0],
        [6, 3, 0],
        [9, 0, 1],
    ], dtype=np.float64)
    np.testing.assert_allclose(res["matrix"], expected_mat)
    np.testing.assert_array_equal(measure.radiomics_glrlm(img2d, levels=3)["matrix"], expected_mat)
    assert 0.0 < res["rp"] <= 1.0

    vol3d = np.arange(27, dtype=np.float64).reshape(3, 3, 3)
    mask3d = np.ones((3, 3, 3), dtype=bool)
    mask3d[0, 0, 0] = False
    res3d = measure.radiomics_glrlm(vol3d, mask=mask3d, levels=8, distances=(1,))
    assert res3d["matrix"].shape[0] == 8
    weighted = np.sum(res3d["matrix"] * np.arange(1, res3d["matrix"].shape[1] + 1)[None, :])
    np.testing.assert_allclose(weighted, 13.0 * 26.0)


def test_radiomics_glszm_2d_and_3d():
    img2d = np.array([
        [0, 0, 1],
        [0, 1, 1],
        [2, 2, 2],
    ], dtype=np.uint8)
    res = measure.radiomics_glszm(img2d, levels=3)
    assert set(res.keys()) == {"matrix", "sze", "lze", "gln", "zsn", "zp"}
    np.testing.assert_allclose(res["matrix"], np.array([[0, 0, 1], [0, 0, 1], [0, 0, 1]], dtype=np.float64))
    np.testing.assert_allclose(res["zp"], 3.0 / 9.0)

    vol3d = np.zeros((3, 3, 3), dtype=np.float32)
    vol3d[0, 0, 0] = 1.0
    vol3d[1, 1, 1] = 1.0
    vol3d[2, 2, 2] = 1.0
    res3d = measure.radiomics_glszm(vol3d, levels=2)
    assert res3d["matrix"][1, 2] == 1.0  # 26-connected diagonal zone of size 3


def test_radiomics_ngtdm_2d_and_3d():
    img2d = np.array([
        [0, 0, 1],
        [0, 1, 1],
        [2, 2, 2],
    ], dtype=np.float64)
    res = measure.radiomics_ngtdm(img2d, levels=3, distance=1)
    assert set(res.keys()) == {"s", "p", "coarseness", "contrast", "busyness", "complexity", "strength"}
    np.testing.assert_allclose(res["p"], [1.0 / 3.0] * 3)
    np.testing.assert_allclose(res["s"], [29.0 / 15.0, 8.0 / 15.0, 37.0 / 15.0])
    assert res["coarseness"] > 0.0
    assert res["contrast"] > 0.0
    assert res["busyness"] > 0.0
    assert res["complexity"] > 0.0
    assert res["strength"] > 0.0

    vol3d = np.full((4, 4, 4), 5.0, dtype=np.float64)
    res_flat = measure.radiomics_ngtdm(vol3d, levels=4)
    np.testing.assert_allclose(res_flat["s"], 0.0)
    assert res_flat["coarseness"] == 1e6
    assert res_flat["contrast"] == 0.0


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_vlad_encode(dtype):
    cb = np.array([[0.0, 0.0], [10.0, 10.0]], dtype=dtype)
    desc = np.array([[1.0, 0.0], [0.0, 4.0], [11.0, 10.0]], dtype=dtype)

    raw = feature.vlad_encode(desc, cb, power_norm=False, intra_norm=False, l2_norm=False)
    assert raw.shape == (4,)
    assert raw.dtype == np.float64
    np.testing.assert_allclose(raw, [1.0, 4.0, 1.0, 0.0])

    full = feature.vlad_encode(desc, cb, power_norm=True, intra_norm=True, l2_norm=True)
    assert full.shape == (4,)
    assert full.dtype == np.float64
    np.testing.assert_allclose(np.linalg.norm(full), 1.0)
    np.testing.assert_allclose(
        full,
        [1.0 / np.sqrt(10.0), 2.0 / np.sqrt(10.0), 1.0 / np.sqrt(2.0), 0.0],
        atol=1e-6,
    )

    empty = feature.vlad_encode(np.zeros((0, 2), dtype=dtype), cb)
    np.testing.assert_allclose(empty, 0.0)

    with pytest.raises(ValueError):
        feature.vlad_encode(np.zeros((3, 5), dtype=dtype), cb)
