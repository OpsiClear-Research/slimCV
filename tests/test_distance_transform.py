"""Tests for ND distance transforms, parabolic morphology, and fast/parabolic rolling ball (WP A.2)."""
import time
import numpy as np
import pytest
import slimcv

scipy_ndimage = pytest.importorskip("scipy.ndimage")


@pytest.mark.parametrize("shape,sampling", [
    ((25,), None),
    ((25,), 1.5),
    ((17, 23), None),
    ((17, 23), (0.75, 1.25)),
    ((7, 9, 11), (1.0, 0.5, 2.0)),
    ((4, 5, 6, 4), (0.5, 1.0, 1.5, 0.75)),
    ((3, 3, 3, 3, 3), (1.0, 0.5, 1.25, 0.75, 2.0)),  # 5D uncapped rank
])
def test_distance_transform_edt_parity(shape, sampling):
    rng = np.random.default_rng(100 + len(shape))
    mask = rng.random(shape) > 0.15
    mask.flat[0] = False
    mask.flat[-1] = False

    d_ref, idx_ref = scipy_ndimage.distance_transform_edt(
        mask, sampling=sampling, return_distances=True, return_indices=True
    )
    d_act, idx_act = slimcv.morphology.distance_transform_edt(
        mask, sampling=sampling, return_distances=True, return_indices=True
    )
    np.testing.assert_allclose(d_act, d_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(idx_act, idx_ref)

    d_only = slimcv.morphology.distance_transform_edt(
        mask, sampling=sampling, return_distances=True, return_indices=False
    )
    np.testing.assert_allclose(d_only, d_ref, rtol=1e-12, atol=1e-12)

    idx_only = slimcv.morphology.distance_transform_edt(
        mask, sampling=sampling, return_distances=False, return_indices=True
    )
    np.testing.assert_array_equal(idx_only, idx_ref)


def test_distance_transform_edt_all_ones_sentinel_and_preallocated():
    mask = np.ones((4, 5, 3), dtype=bool)
    sampling = (0.5, 1.0, 1.5)
    d_ref, idx_ref = scipy_ndimage.distance_transform_edt(
        mask, sampling=sampling, return_distances=True, return_indices=True
    )
    d_out = np.empty(mask.shape, dtype=np.float32)
    idx_out = np.empty((mask.ndim, *mask.shape), dtype=np.int64)
    res_d, res_i = slimcv.morphology.distance_transform_edt(
        mask, sampling=sampling, return_distances=True, return_indices=True,
        distances=d_out, indices=idx_out
    )
    assert res_d is d_out and res_i is idx_out
    np.testing.assert_allclose(d_out, d_ref, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(idx_out, idx_ref)


@pytest.mark.parametrize("metric", ["cityblock", "taxicab", "chessboard"])
@pytest.mark.parametrize("shape", [(19,), (12, 15), (6, 7, 8), (4, 5, 4, 3)])
def test_distance_transform_cdt_parity(metric, shape):
    rng = np.random.default_rng(77)
    mask = rng.random(shape) > 0.2
    mask.flat[1] = False
    mask.flat[-2] = False

    d_ref = scipy_ndimage.distance_transform_cdt(mask, metric=metric)
    d_act, idx_act = slimcv.morphology.distance_transform_cdt(
        mask, metric=metric, return_distances=True, return_indices=True
    )
    np.testing.assert_array_equal(d_act, d_ref)

    # Verify every returned coordinate points to a zero site at the exact minimum distance
    coords = np.indices(shape)
    delta = np.abs(coords - idx_act)
    if metric in ("cityblock", "taxicab"):
        computed = delta.sum(axis=0)
    else:
        computed = delta.max(axis=0)
    np.testing.assert_array_equal(computed, d_ref)
    assert not mask[tuple(idx_act)].any()


def test_distance_transform_cdt_all_ones_sentinel():
    mask = np.ones((3, 4), dtype=bool)
    d_ref, idx_ref = scipy_ndimage.distance_transform_cdt(
        mask, metric="cityblock", return_distances=True, return_indices=True
    )
    d_act, idx_act = slimcv.morphology.distance_transform_cdt(
        mask, metric="cityblock", return_distances=True, return_indices=True
    )
    np.testing.assert_array_equal(d_act, d_ref)
    np.testing.assert_array_equal(idx_act, idx_ref)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_signed_distance_transform_and_parabolic_morphology(dtype):
    rng = np.random.default_rng(202)
    mask = np.zeros((16, 20), dtype=bool)
    mask[4:12, 5:15] = True
    sampling = (0.75, 1.25)

    ref_sdt = (
        scipy_ndimage.distance_transform_edt(mask, sampling=sampling)
        - scipy_ndimage.distance_transform_edt(~mask, sampling=sampling)
    ).astype(dtype)
    act_sdt = slimcv.morphology.signed_distance_transform(mask, sampling=sampling, dtype=dtype)
    tol = 1e-5 if dtype == np.float32 else 1e-12
    assert act_sdt.dtype == dtype
    np.testing.assert_allclose(act_sdt, ref_sdt, rtol=tol, atol=tol)

    img = rng.normal(size=(11, 13)).astype(dtype)
    scale = 0.35
    ero = slimcv.morphology.parabolic_erosion(img, scale=scale, sampling=sampling)
    dil = slimcv.morphology.parabolic_dilation(img, scale=scale, sampling=sampling)
    assert ero.dtype == dtype and dil.dtype == dtype

    # Brute-force oracle for 2D parabolic erosion
    rr, cc = np.indices(img.shape)
    ref_ero = np.empty_like(img, dtype=np.float64)
    for r in range(img.shape[0]):
        for c in range(img.shape[1]):
            q = ((rr - r) * sampling[0]) ** 2 + ((cc - c) * sampling[1]) ** 2
            ref_ero[r, c] = np.min(img + scale * q)
    np.testing.assert_allclose(ero, ref_ero.astype(dtype), rtol=tol, atol=tol)

    # Duality: parabolic_dilation(x) == -parabolic_erosion(-x)
    ero_neg = slimcv.morphology.parabolic_erosion(-img, scale=scale, sampling=sampling)
    np.testing.assert_allclose(dil, -ero_neg, rtol=tol, atol=tol)


def test_rolling_ball_parabolic_accuracy_and_radius_invariance():
    # Linear ramp should be recovered in the interior (beyond contact offset slope * radius)
    yy, xx = np.mgrid[0:64, 0:64]
    ramp = (5.0 + 0.1 * yy + 0.2 * xx).astype(np.float64)
    bg = slimcv.restoration.rolling_ball_parabolic(ramp, radius=15.0)
    np.testing.assert_allclose(bg[4:-4, 4:-4], ramp[4:-4, 4:-4], rtol=1e-9, atol=1e-9)

    # Light background mode removes dark spikes instead of bright spikes
    inv_spiked = np.full((32, 32), 100.0, dtype=np.float64)
    inv_spiked[16, 16] = 10.0
    bg_light = slimcv.restoration.rolling_ball_parabolic(inv_spiked, radius=20.0, light_background=True)
    np.testing.assert_allclose(bg_light[16, 16], 100.0 - 1.0 / 40.0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(bg_light[0, 0], 100.0, rtol=1e-12, atol=1e-12)

    # O(DN) radius-invariance scaling assertion: radius=5 vs radius=5000 take ~same time
    img = np.random.default_rng(7).normal(size=(256, 256)).astype(np.float64)
    _ = slimcv.restoration.rolling_ball_parabolic(img, radius=5.0)  # warmup
    t0 = time.perf_counter()
    for _ in range(3):
        _ = slimcv.restoration.rolling_ball_parabolic(img, radius=5.0)
    t_small = time.perf_counter() - t0

    t1 = time.perf_counter()
    for _ in range(3):
        _ = slimcv.restoration.rolling_ball_parabolic(img, radius=5000.0)
    t_large = time.perf_counter() - t1

    assert t_large < max(t_small * 3.0, t_small + 0.05)


@pytest.mark.parametrize("dtype", [np.uint8, np.float32, np.float64])
def test_rolling_ball_fast_and_avx2_wide_rows(dtype):
    yy, xx = np.mgrid[0:64, 0:64]
    smooth = 40.0 + 10.0 * np.sin(yy / 16.0) * np.cos(xx / 16.0)
    spiked = smooth.copy()
    spiked[30:33, 30:33] += 80.0
    if dtype == np.uint8:
        img = np.clip(spiked, 0, 255).astype(np.uint8)
        smooth_ref = np.clip(smooth, 0, 255)
    else:
        img = spiked.astype(dtype)
        smooth_ref = smooth

    bg_fast = slimcv.restoration.rolling_ball_fast(img, radius=40.0, shrink_factor=4)
    assert bg_fast.dtype == img.dtype
    assert bg_fast.shape == img.shape
    # Spike at (31, 31) should be suppressed close to smooth background
    assert abs(float(bg_fast[31, 31]) - float(smooth_ref[31, 31])) < 8.0

    # Wide row exact rolling_ball exercises AVX2 row vectorization (width >= 8 f32 / >= 4 f64)
    if dtype in (np.float32, np.float64):
        wide = np.random.default_rng(11).uniform(0, 10, size=(12, 43)).astype(dtype)
        wide[3, 19] = np.nan
        bg_exact = slimcv.restoration.rolling_ball(wide, radius=2.0, nansafe=True)
        assert np.isnan(bg_exact[3, 19])
        bg_unsafe = slimcv.restoration.rolling_ball(wide, radius=2.0, nansafe=False)
        assert np.all(np.isfinite(bg_unsafe))
