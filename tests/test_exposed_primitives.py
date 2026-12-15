"""Tests for the 13 newly exposed C++ primitives (WP A.3)."""
import numpy as np
import pytest
import slimcv

scipy_ndimage = pytest.importorskip("scipy.ndimage")

if __package__:
    from . import spline_reference
else:
    import spline_reference


# ---------------------------------------------------------------------------
# 1. slimcv.transform.windowed_resample
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("method", ["lanczos", "bicubic", "hamming", "box", "bilinear", "nearest"])
@pytest.mark.parametrize("dtype", [np.uint8, np.float32, np.float64])
def test_windowed_resample_constant_and_shapes(method, dtype):
    val = 123 if dtype == np.uint8 else 0.42
    img2d = np.full((16, 20), val, dtype=dtype)
    out2d = slimcv.transform.windowed_resample(img2d, (8, 10), method=method)
    assert out2d.shape == (8, 10)
    assert out2d.dtype == dtype
    np.testing.assert_allclose(out2d, img2d[:8, :10], rtol=1e-6, atol=1e-6 if dtype != np.uint8 else 0)

    img3d = np.full((12, 16, 3), val, dtype=dtype)
    out3d = slimcv.transform.windowed_resample(img3d, (6, 8), method=method, reducing_gap=2.0)
    assert out3d.shape == (6, 8, 3)
    assert out3d.dtype == dtype
    np.testing.assert_allclose(out3d, img3d[:6, :8, :], rtol=1e-6, atol=1e-6 if dtype != np.uint8 else 0)


def test_windowed_resample_lanczos_antialiasing():
    # High-frequency alternating checkerboard downsampled to a non-divisor odd shape:
    # Lanczos averages out Nyquist energy, whereas nearest exhibits strong aliasing.
    yy, xx = np.indices((64, 64))
    checker = ((yy + xx) % 2).astype(np.float64)
    down_lanczos = slimcv.transform.windowed_resample(checker, (17, 17), method="lanczos")
    down_nearest = slimcv.transform.windowed_resample(checker, (17, 17), method="nearest")
    assert np.std(down_lanczos[2:-2, 2:-2]) < 0.1
    assert np.std(down_nearest) > 0.3


def test_windowed_resample_premultiply_alpha():
    # Transparent red pixels next to opaque white pixels should NOT bleed red when premultiply_alpha=True.
    rgba = np.zeros((4, 8, 4), dtype=np.float64)
    rgba[:, :4, :] = [1.0, 0.0, 0.0, 0.0]  # transparent red
    rgba[:, 4:, :] = [1.0, 1.0, 1.0, 1.0]  # opaque white
    out_premul = slimcv.transform.windowed_resample(rgba, (4, 4), method="bilinear", premultiply_alpha=True)
    # At column 1 (partially transparent boundary), G == B == 1.0 (no red bleed from alpha=0)
    assert np.allclose(out_premul[:, 1, :3], 1.0, atol=1e-12)


# ---------------------------------------------------------------------------
# 2. slimcv.transform.spline_filter
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("shape", [(15,), (11, 13), (5, 7, 6)])
@pytest.mark.parametrize("order", [0, 1, 2, 3, 4, 5])
@pytest.mark.parametrize("mode,scipy_mode", [
    ("mirror", "mirror"),
    ("reflect", "reflect"),
    ("nearest", "nearest"),
    ("wrap", "grid-wrap"),
])
def test_spline_filter_scipy_parity(shape, order, mode, scipy_mode):
    rng = np.random.default_rng(101)
    x = rng.normal(size=shape)
    actual = slimcv.transform.spline_filter(x, order=order, mode=mode)
    assert actual.dtype == np.float64
    if order < 2:
        # SciPy spline_filter only supports orders 2..5; order < 2 is identity prefilter.
        np.testing.assert_allclose(actual, x, rtol=1e-12, atol=1e-12)
    else:
        # Unpadded nearest uses the same half-sample boundary as reflect.
        if scipy_mode in ("reflect", "nearest") and spline_reference.legacy_reflect():
            expected = spline_reference.reflect_coefficients(x, order)
        else:
            expected = scipy_ndimage.spline_filter(x, order=order, mode=scipy_mode)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_spline_filter_output_arg():
    rng = np.random.default_rng(102)
    x = rng.normal(size=(9, 11))
    out = np.empty_like(x, dtype=np.float32)
    ret = slimcv.transform.spline_filter(x, order=3, output=out, mode="mirror")
    assert ret is out
    ref = scipy_ndimage.spline_filter(x, order=3, output=np.float32, mode="mirror")
    np.testing.assert_allclose(out, ref, rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# 3. slimcv.filters.uniform_filter
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shape,size", [
    ((21,), 5),
    ((13, 17), (3, 5)),
    ((6, 7, 8), 3),
    ((4, 5, 3, 6), (2, 3, 2, 4)),
])
@pytest.mark.parametrize("mode", ["reflect", "constant", "nearest", "mirror", "wrap"])
def test_uniform_filter_scipy_parity(dtype, shape, size, mode):
    rng = np.random.default_rng(202)
    x = rng.normal(size=shape).astype(dtype)
    actual = slimcv.filters.uniform_filter(x, size=size, mode=mode, cval=0.5)
    expected = scipy_ndimage.uniform_filter(x, size=size, mode=mode, cval=0.5)
    tol = 1e-5 if dtype == np.float32 else 1e-12
    assert actual.dtype == dtype
    np.testing.assert_allclose(actual, expected, rtol=tol, atol=tol)


# ---------------------------------------------------------------------------
# 4. slimcv.color.apply_lut_3d
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [np.uint8, np.float32, np.float64])
def test_apply_lut_3d_identity_and_swap(dtype):
    # Build a 5x5x5 identity LUT and channel-swap (R,G,B -> B,G,R,1) LUT
    sr, sg, sb = 5, 5, 5
    b_vals = np.linspace(0.0, 1.0, sb, dtype=np.float32)
    g_vals = np.linspace(0.0, 1.0, sg, dtype=np.float32)
    r_vals = np.linspace(0.0, 1.0, sr, dtype=np.float32)
    bb, gg, rr = np.meshgrid(b_vals, g_vals, r_vals, indexing="ij")

    id_lut = np.stack([rr, gg, bb], axis=-1).astype(np.float32)
    swap_lut = np.stack([bb, gg, rr, np.ones_like(rr)], axis=-1).astype(np.float32)

    rng = np.random.default_rng(303)
    if dtype == np.uint8:
        img = rng.integers(0, 256, size=(12, 16, 3), dtype=np.uint8)
        tol = 1
    else:
        img = rng.uniform(0.0, 1.0, size=(12, 16, 3)).astype(dtype)
        tol = 1e-6

    out_id = slimcv.color.apply_lut_3d(img, id_lut)
    assert out_id.shape == img.shape
    assert out_id.dtype == dtype
    np.testing.assert_allclose(out_id, img, atol=tol, rtol=1e-6)

    out_swap = slimcv.color.apply_lut_3d(img, swap_lut)
    assert out_swap.shape == (12, 16, 4)
    assert out_swap.dtype == dtype
    np.testing.assert_allclose(out_swap[..., :3], img[..., ::-1], atol=tol, rtol=1e-6)
    expected_alpha = 255 if dtype == np.uint8 else 1.0
    np.testing.assert_allclose(out_swap[..., 3], expected_alpha, atol=tol)


# ---------------------------------------------------------------------------
# 5. slimcv.util.alpha_composite
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.uint8])
def test_alpha_composite_porter_duff(dtype):
    if dtype == np.uint8:
        dst = np.array([[[200, 100, 50, 255], [100, 150, 200, 128], [10, 20, 30, 0]]], dtype=np.uint8)
        src = np.array([[[10, 20, 30, 0], [50, 100, 150, 255], [80, 90, 100, 128]]], dtype=np.uint8)
        out = slimcv.util.alpha_composite(dst, src)
        assert out.dtype == np.uint8
        np.testing.assert_array_equal(out[0, 0], dst[0, 0])  # transparent src -> dst
        np.testing.assert_array_equal(out[0, 1], src[0, 1])  # opaque src -> src
        np.testing.assert_array_equal(out[0, 2], src[0, 2])  # transparent dst -> src
    else:
        dst = np.array([[[0.8, 0.4, 0.2, 1.0], [0.2, 0.6, 0.8, 0.5], [0.1, 0.2, 0.3, 0.0]]], dtype=dtype)
        src = np.array([[[0.1, 0.2, 0.3, 0.0], [0.3, 0.5, 0.7, 1.0], [0.6, 0.4, 0.2, 0.5]]], dtype=dtype)
        out = slimcv.util.alpha_composite(dst, src)
        assert out.dtype == dtype
        np.testing.assert_allclose(out[0, 0], dst[0, 0], atol=1e-6)
        np.testing.assert_allclose(out[0, 1], src[0, 1], atol=1e-6)
        np.testing.assert_allclose(out[0, 2], src[0, 2], atol=1e-6)

        # General semi-transparent over semi-transparent
        d = np.array([[[0.2, 0.4, 0.6, 0.5]]], dtype=dtype)
        s = np.array([[[0.8, 0.6, 0.2, 0.4]]], dtype=dtype)
        o = slimcv.util.alpha_composite(d, s)
        ao = 0.4 + 0.5 * (1.0 - 0.4)
        co = (s[0, 0, :3] * 0.4 + d[0, 0, :3] * 0.5 * 0.6) / ao
        np.testing.assert_allclose(o[0, 0, 3], ao, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(o[0, 0, :3], co, rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# 6. slimcv.util.orient_2d
# ---------------------------------------------------------------------------

def test_orient_2d_all_d4_ops():
    rng = np.random.default_rng(404)
    img2d = rng.integers(0, 256, size=(7, 11), dtype=np.uint8)
    img3d = rng.normal(size=(7, 11, 3)).astype(np.float32)

    refs = {
        1: lambda a: a,
        2: lambda a: np.fliplr(a),
        3: lambda a: np.rot90(a, 2),
        4: lambda a: np.flipud(a),
        5: lambda a: np.swapaxes(a, 0, 1),
        6: lambda a: np.rot90(a, -1),
        7: lambda a: np.fliplr(np.rot90(a, 1)),
        8: lambda a: np.rot90(a, 1),
    }
    names = {
        1: "identity", 2: "flip_h", 3: "rotate_180", 4: "flip_v",
        5: "transpose", 6: "rotate_90_cw", 7: "transverse", 8: "rotate_270_cw",
    }
    for tag, fn in refs.items():
        np.testing.assert_array_equal(slimcv.util.orient_2d(img2d, tag), fn(img2d))
        np.testing.assert_array_equal(slimcv.util.orient_2d(img3d, names[tag]), fn(img3d))

    # Inverse check: rotate_90_cw followed by rotate_270_cw == identity
    rt = slimcv.util.orient_2d(slimcv.util.orient_2d(img3d, 6), 8)
    np.testing.assert_array_equal(rt, img3d)


# ---------------------------------------------------------------------------
# 7. slimcv.util.band_stats
# ---------------------------------------------------------------------------

def test_band_stats_welford_and_mask():
    rng = np.random.default_rng(505)
    # Large constant offset tests Welford variance numerical stability
    base = 1e9
    rgb = base + rng.normal(scale=0.5, size=(20, 25, 3))
    stats = slimcv.util.band_stats(rgb)
    assert stats["count"] == [500, 500, 500]
    for c in range(3):
        band = rgb[..., c]
        np.testing.assert_allclose(stats["min"][c], band.min(), rtol=1e-12)
        np.testing.assert_allclose(stats["max"][c], band.max(), rtol=1e-12)
        np.testing.assert_allclose(stats["mean"][c], band.mean(), rtol=1e-12)
        np.testing.assert_allclose(stats["var"][c], band.var(ddof=0), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(stats["stddev"][c], band.std(ddof=0), rtol=1e-6, atol=1e-6)

    # Masked grayscale 2D uint8
    gray = rng.integers(0, 256, size=(16, 18), dtype=np.uint8)
    mask = rng.random((16, 18)) > 0.3
    mstats = slimcv.util.band_stats(gray, mask=mask)
    sel = gray[mask].astype(np.float64)
    assert mstats["count"] == [int(mask.sum())]
    np.testing.assert_allclose(mstats["mean"][0], sel.mean(), rtol=1e-12)
    np.testing.assert_allclose(mstats["rms"][0], np.sqrt(np.mean(sel ** 2)), rtol=1e-12)
    np.testing.assert_allclose(mstats["stddev"][0], sel.std(ddof=0), rtol=1e-12)


# ---------------------------------------------------------------------------
# 8-13. slimcv.morphology exposed primitives
# ---------------------------------------------------------------------------

def test_morphological_gradient_identity():
    rng = np.random.default_rng(606)
    img = rng.integers(0, 200, size=(24, 28), dtype=np.uint8)
    fp = np.ones((3, 3), dtype=bool)
    grad = slimcv.morphology.morphological_gradient(img, footprint=fp)
    expected = slimcv.morphology.dilation(img, footprint=fp) - slimcv.morphology.erosion(img, footprint=fp)
    np.testing.assert_array_equal(grad, expected)

    img_f = rng.normal(size=(16, 16))
    grad_f = slimcv.morphology.morphological_gradient(img_f)
    expected_f = slimcv.morphology.dilation(img_f) - slimcv.morphology.erosion(img_f)
    np.testing.assert_allclose(grad_f, expected_f, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("shape", [(15, 17), (7, 9, 8)])
def test_binary_fill_holes_scipy_parity(shape):
    arr = np.zeros(shape, dtype=bool)
    if len(shape) == 2:
        arr[2:13, 2:15] = True
        arr[4:10, 5:11] = False  # interior hole
        arr[0:3, 7:9] = False    # open concavity on border (must NOT be filled)
    else:
        arr[1:6, 1:8, 1:7] = True
        arr[2:5, 3:6, 3:5] = False  # interior 3D hole
    actual = slimcv.morphology.binary_fill_holes(arr)
    expected = scipy_ndimage.binary_fill_holes(arr)
    assert actual.dtype == bool
    np.testing.assert_array_equal(actual, expected)

    # Custom 8-connected structure
    struct = np.ones((3,) * len(shape), dtype=bool)
    actual_8 = slimcv.morphology.binary_fill_holes(arr, structure=struct)
    expected_8 = scipy_ndimage.binary_fill_holes(arr, structure=struct)
    np.testing.assert_array_equal(actual_8, expected_8)


def test_impose_minima_regional_minima_invariant():
    x = np.linspace(0, 4 * np.pi, 31)
    yy, xx = np.meshgrid(x, x, indexing="ij")
    img = 2.0 + np.sin(yy) + np.cos(xx)
    markers = np.zeros_like(img, dtype=bool)
    markers[7, 7] = True
    markers[23, 23] = True

    imposed = slimcv.morphology.impose_minima(img, markers)
    minima = slimcv.morphology.local_minima(imposed)
    np.testing.assert_array_equal(minima, markers)


def test_opening_and_closing_by_reconstruction_invariants():
    rng = np.random.default_rng(707)
    img = rng.uniform(0.0, 10.0, size=(24, 24))
    fp = np.ones((3, 3), dtype=bool)

    opened_r = slimcv.morphology.opening_by_reconstruction(img, footprint=fp)
    assert np.all(opened_r <= img + 1e-12)
    assert np.all(opened_r >= slimcv.morphology.opening(img, footprint=fp) - 1e-12)
    # Idempotence
    np.testing.assert_allclose(
        slimcv.morphology.opening_by_reconstruction(opened_r, footprint=fp),
        opened_r,
        rtol=1e-12,
        atol=1e-12,
    )

    closed_r = slimcv.morphology.closing_by_reconstruction(img, footprint=fp)
    assert np.all(closed_r >= img - 1e-12)
    assert np.all(closed_r <= slimcv.morphology.closing(img, footprint=fp) + 1e-12)
    np.testing.assert_allclose(
        slimcv.morphology.closing_by_reconstruction(closed_r, footprint=fp),
        closed_r,
        rtol=1e-12,
        atol=1e-12,
    )


def test_h_dome_analytical_properties():
    # Two peaks on a background of 10: a short peak of height 3 and a tall peak of height 12.
    img = np.full((15, 15), 10.0, dtype=np.float64)
    img[3:5, 3:5] = 13.0   # dome height 3 < h=5 -> extracted completely as 3
    img[9:12, 9:12] = 22.0 # dome height 12 > h=5 -> capped at h=5

    dome = slimcv.morphology.h_dome(img, h=5.0)
    assert np.all(dome >= 0.0)
    assert np.all(dome <= 5.0 + 1e-12)
    np.testing.assert_allclose(dome[3:5, 3:5], 3.0, atol=1e-12)
    np.testing.assert_allclose(dome[9:12, 9:12], 5.0, atol=1e-12)
    np.testing.assert_allclose(dome[0, 0], 0.0, atol=1e-12)

    # Shift invariance
    dome_shifted = slimcv.morphology.h_dome(img + 100.0, h=5.0)
    np.testing.assert_allclose(dome_shifted, dome, atol=1e-12)

    # h = 0 -> zeros
    np.testing.assert_array_equal(slimcv.morphology.h_dome(img, h=0.0), np.zeros_like(img))
