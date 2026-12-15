import inspect
import numpy as np
import pytest

import slimcv as xx


def test_signatures_and_exports():
    assert hasattr(xx.measure, "persistent_homology")
    assert hasattr(xx.measure, "betti_numbers")
    assert hasattr(xx.morphology, "medial_axis_3d")
    assert hasattr(xx.feature, "detect_affine_regions")

    sig_ph = inspect.signature(xx.measure.persistent_homology)
    assert list(sig_ph.parameters.keys()) == ["image", "max_dim", "persistence_threshold"]
    assert sig_ph.parameters["max_dim"].kind == inspect.Parameter.KEYWORD_ONLY
    assert sig_ph.parameters["persistence_threshold"].kind == inspect.Parameter.KEYWORD_ONLY

    sig_bn = inspect.signature(xx.measure.betti_numbers)
    assert list(sig_bn.parameters.keys()) == ["binary_image"]

    sig_ma = inspect.signature(xx.morphology.medial_axis_3d)
    assert list(sig_ma.parameters.keys()) == ["image", "return_distance"]
    assert sig_ma.parameters["return_distance"].kind == inspect.Parameter.KEYWORD_ONLY

    sig_af = inspect.signature(xx.feature.detect_affine_regions)
    assert list(sig_af.parameters.keys()) == [
        "image", "method", "threshold", "max_iters", "sigma_init", "max_regions"
    ]
    for name in ("method", "threshold", "max_iters", "sigma_init", "max_regions"):
        assert sig_af.parameters[name].kind == inspect.Parameter.KEYWORD_ONLY


def test_persistent_homology_2d_rings_and_options():
    img = np.ones((9, 9), dtype=np.float64)
    img[:, :] = 0.0
    img[1:8, 1:8] = 1.0
    img[2:7, 2:7] = 0.0
    img[3:6, 3:6] = 2.5

    dgms = xx.measure.persistent_homology(img)
    assert isinstance(dgms, list) and len(dgms) == 2
    for dgm in dgms:
        assert dgm.dtype == np.float64 and dgm.ndim == 2 and dgm.shape[1] == 2

    np.testing.assert_allclose(dgms[0], [[0.0, 1.0], [0.0, np.inf]])
    np.testing.assert_allclose(dgms[1], [[0.0, 1.0], [0.0, 2.5]])

    dgms_th = xx.measure.persistent_homology(img, persistence_threshold=1.5)
    np.testing.assert_allclose(dgms_th[0], [[0.0, np.inf]])
    np.testing.assert_allclose(dgms_th[1], [[0.0, 2.5]])

    dgms_dim0 = xx.measure.persistent_homology(img, max_dim=0)
    assert len(dgms_dim0) == 1
    np.testing.assert_allclose(dgms_dim0[0], [[0.0, 1.0], [0.0, np.inf]])

    empty_dgms = xx.measure.persistent_homology(np.zeros((0, 4), dtype=np.float32))
    assert len(empty_dgms) == 2
    assert empty_dgms[0].shape == (0, 2) and empty_dgms[1].shape == (0, 2)


def test_persistent_homology_3d_shell_and_tunnel():
    # Hollow 3D shell -> H2 has (0, 2)
    shell = np.zeros((5, 5, 5), dtype=np.float32)
    shell[2, 2, 2] = 2.0
    dgms = xx.measure.persistent_homology(shell)
    assert len(dgms) == 3
    np.testing.assert_allclose(dgms[0], [[0.0, np.inf]])
    assert dgms[1].shape == (0, 2)
    np.testing.assert_allclose(dgms[2], [[0.0, 2.0]])

    # Tunnel through solid 3D block -> H1 has (0, 1)
    tunnel = np.zeros((4, 5, 5), dtype=np.float64)
    tunnel[:, 2, 2] = 1.0
    dgms_t = xx.measure.persistent_homology(tunnel)
    np.testing.assert_allclose(dgms_t[0], [[0.0, np.inf]])
    np.testing.assert_allclose(dgms_t[1], [[0.0, 1.0]])
    assert dgms_t[2].shape == (0, 2)


def test_betti_numbers_euler_poincare_and_ph_consistency():
    rng = np.random.default_rng(42)

    for _ in range(10):
        b2 = rng.integers(0, 2, size=(10, 11), dtype=np.uint8).astype(bool)
        betti = xx.measure.betti_numbers(b2)
        assert isinstance(betti, tuple) and len(betti) == 2
        chi = int(xx.measure.euler_number(b2))
        assert betti[0] - betti[1] == chi

        dgms = xx.measure.persistent_homology((~b2).astype(np.float64))
        for k in range(2):
            alive = int(np.sum((dgms[k][:, 0] <= 0.5) & (dgms[k][:, 1] > 0.5)))
            assert alive == betti[k]

    for _ in range(6):
        b3 = rng.integers(0, 2, size=(5, 6, 6), dtype=np.uint8).astype(bool)
        betti3 = xx.measure.betti_numbers(b3)
        assert isinstance(betti3, tuple) and len(betti3) == 3
        chi3 = int(xx.measure.euler_number(b3))
        assert betti3[0] - betti3[1] + betti3[2] == chi3

        dgms3 = xx.measure.persistent_homology((~b3).astype(np.float64))
        for k in range(3):
            alive = int(np.sum((dgms3[k][:, 0] <= 0.5) & (dgms3[k][:, 1] > 0.5)))
            assert alive == betti3[k]


def test_medial_axis_3d_topology_and_distance():
    # Hollow shell (b0=1, b1=0, b2=1)
    vol = np.zeros((9, 9, 9), dtype=bool)
    vol[1:8, 1:8, 1:8] = True
    vol[3:6, 3:6, 3:6] = False

    skel = xx.morphology.medial_axis_3d(vol)
    assert skel.dtype == bool and skel.shape == vol.shape
    assert np.all(skel <= vol)
    assert 0 < int(skel.sum()) < int(vol.sum())
    assert xx.measure.betti_numbers(skel) == xx.measure.betti_numbers(vol)

    # Solid block distance check
    solid = np.zeros((9, 9, 9), dtype=bool)
    solid[1:8, 1:8, 1:8] = True
    skel_s, dist_s = xx.morphology.medial_axis_3d(solid, return_distance=True)
    assert skel_s.dtype == bool and skel_s.shape == solid.shape
    assert dist_s.dtype == np.float64 and dist_s.shape == solid.shape
    assert dist_s[0, 0, 0] == 0.0
    assert dist_s[4, 4, 4] == pytest.approx(4.0)
    assert xx.measure.betti_numbers(skel_s) == (1, 0, 0)

    # Empty volume
    empty = np.zeros((0, 4, 4), dtype=bool)
    es, ed = xx.morphology.medial_axis_3d(empty, return_distance=True)
    assert es.shape == (0, 4, 4) and es.dtype == bool
    assert ed.shape == (0, 4, 4) and ed.dtype == np.float64


@pytest.mark.parametrize("method", ["harris_affine", "hessian_affine"])
def test_detect_affine_regions_spd_and_anisotropy(method: str):
    yy, xx_g = np.mgrid[0:64, 0:64]
    theta = np.deg2rad(30.0)
    dr = yy - 32.0
    dc = xx_g - 32.0
    u = np.cos(theta) * dr + np.sin(theta) * dc
    v = -np.sin(theta) * dr + np.cos(theta) * dc
    blob = np.exp(-0.5 * ((u / 5.0) ** 2 + (v / 2.2) ** 2))

    # Add a sharp corner block too so both Harris and Hessian detect clear features
    img = blob.copy()
    img[8:20, 8:20] = np.maximum(img[8:20, 8:20], 0.9)

    kps, shapes, resps = xx.feature.detect_affine_regions(
        img, method=method, threshold=1e-4, max_iters=16, sigma_init=1.6, max_regions=100
    )
    assert kps.dtype == np.float64 and kps.ndim == 2 and kps.shape[1] == 2
    assert shapes.dtype == np.float64 and shapes.ndim == 3 and shapes.shape == (len(kps), 2, 2)
    assert resps.dtype == np.float64 and resps.ndim == 1 and resps.shape == (len(kps),)
    assert len(kps) >= 1
    assert np.all(np.diff(resps) <= 0.0)

    for m in shapes:
        np.testing.assert_allclose(m, m.T, atol=1e-10)
        eigvals = np.linalg.eigvalsh(m)
        assert np.all(eigvals > 0.0)

    # Check anisotropy recovery on pure rotated Gaussian blob
    kps_b, shapes_b, _ = xx.feature.detect_affine_regions(
        blob, method="hessian_affine", threshold=1e-4, max_iters=16, sigma_init=1.6, max_regions=10
    )
    assert len(kps_b) >= 1
    assert np.hypot(kps_b[0, 0] - 32.0, kps_b[0, 1] - 32.0) < 1.5
    ev = np.linalg.eigvalsh(shapes_b[0])
    axis_ratio = float(np.sqrt(ev[1] / ev[0]))
    assert 1.6 < axis_ratio < 3.0

    # uint8 RGB support & max_regions=0
    rgb_u8 = np.stack([(img * 255).astype(np.uint8)] * 3, axis=-1)
    k_rgb, s_rgb, r_rgb = xx.feature.detect_affine_regions(rgb_u8, method=method, max_regions=5)
    assert len(k_rgb) <= 5 and s_rgb.shape == (len(k_rgb), 2, 2) and r_rgb.shape == (len(k_rgb),)

    k0, s0, r0 = xx.feature.detect_affine_regions(img, method=method, max_regions=0)
    assert k0.shape == (0, 2) and s0.shape == (0, 2, 2) and r0.shape == (0,)


def test_topo_affine_error_handling():
    with pytest.raises(ValueError):
        xx.measure.persistent_homology(np.zeros((4,), dtype=np.float64))
    with pytest.raises(ValueError):
        xx.measure.persistent_homology(np.array([[np.nan, 0.0], [0.0, 1.0]]))
    with pytest.raises(ValueError):
        xx.measure.betti_numbers(np.zeros((4,), dtype=bool))
    with pytest.raises(ValueError):
        xx.morphology.medial_axis_3d(np.zeros((4, 4), dtype=bool))
    with pytest.raises(ValueError):
        xx.feature.detect_affine_regions(np.zeros((16, 16), dtype=np.float64), method="invalid")
