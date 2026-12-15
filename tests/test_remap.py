"""Tests for ND map_coordinates and 2D HWC remap (WP B2)."""
import numpy as np
import pytest
import slimcv

scipy_ndimage = pytest.importorskip("scipy.ndimage")

if __package__:
    from . import spline_reference
else:
    import spline_reference


# ---------------------------------------------------------------------------
# 1. slimcv.transform.map_coordinates vs scipy.ndimage.map_coordinates
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("shape", [(13,), (9, 11), (5, 6, 7)])
@pytest.mark.parametrize("order", [0, 1, 2, 3, 4, 5])
@pytest.mark.parametrize("mode", ["constant", "reflect", "nearest", "mirror", "wrap"])
@pytest.mark.parametrize("prefilter", [True, False])
def test_map_coordinates_scipy_parity(shape, order, mode, prefilter):
    rng = np.random.default_rng(42)
    x = rng.normal(size=shape)
    ndim = len(shape)
    out_shape = (3, 7)
    coords = np.stack([
        rng.uniform(-1.5, shape[d] + 0.5, size=out_shape)
        for d in range(ndim)
    ], axis=0)

    actual = slimcv.transform.map_coordinates(
        x, coords, order=order, mode=mode, cval=-3.25, prefilter=prefilter
    )
    expected = spline_reference.map_coordinates(
        x, coords, order=order, mode=mode, cval=-3.25, prefilter=prefilter
    )
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("dtype", [np.uint8, np.int16, np.float32, np.float64, bool])
@pytest.mark.parametrize("order", [0, 1, 3])
def test_map_coordinates_dtypes_and_output(dtype, order):
    rng = np.random.default_rng(123)
    if dtype is bool:
        x = rng.integers(0, 2, size=(8, 10), dtype=np.uint8).astype(bool)
    elif np.issubdtype(dtype, np.integer):
        x = rng.integers(0, 100, size=(8, 10)).astype(dtype)
    else:
        x = rng.normal(size=(8, 10)).astype(dtype)

    coords = np.array([
        [-0.5, 0.0, 1.3, 4.7, 7.0, 8.2],
        [-0.2, 0.0, 2.6, 5.1, 9.0, 9.5],
    ])
    actual = slimcv.transform.map_coordinates(x, coords, order=order, mode="constant", cval=2.0)
    expected = scipy_ndimage.map_coordinates(x, coords, order=order, mode="constant", cval=2.0)
    assert actual.dtype == expected.dtype
    if dtype == np.float32:
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
    elif dtype == np.float64:
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    else:
        np.testing.assert_array_equal(actual, expected)

    # output as dtype
    out_f32 = slimcv.transform.map_coordinates(
        x, coords, output=np.float32, order=order, mode="reflect"
    )
    ref_f32 = spline_reference.map_coordinates(
        x, coords, output=np.float32, order=order, mode="reflect"
    )
    assert out_f32.dtype == np.float32
    np.testing.assert_allclose(out_f32, ref_f32, rtol=1e-5, atol=1e-5)

    # output as preallocated ndarray
    buf = np.empty(coords.shape[1:], dtype=np.float64)
    ret = slimcv.transform.map_coordinates(x, coords, output=buf, order=order, mode="mirror")
    assert ret is buf
    ref_f64 = scipy_ndimage.map_coordinates(
        x, coords, output=np.float64, order=order, mode="mirror"
    )
    np.testing.assert_allclose(buf, ref_f64, rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("mode", ["constant", "reflect", "mirror", "wrap"])
def test_map_coordinates_nan_and_empty(mode):
    x = np.arange(20, dtype=np.float64).reshape(4, 5)
    coords = np.array([
        [np.nan, np.inf, -np.inf, -1.0, 1.5],
        [1.0, 2.0, 2.0, 2.0, 2.5],
    ])
    actual = slimcv.transform.map_coordinates(x, coords, order=3, mode=mode, cval=-7.0)
    expected = spline_reference.map_coordinates(x, coords, order=3, mode=mode, cval=-7.0)
    if mode == "wrap":
        assert actual[1] == -7.0
        np.testing.assert_allclose(actual[[0, 2, 3, 4]], expected[[0, 2, 3, 4]], rtol=1e-12, atol=1e-12)
    else:
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

    empty_coords = np.empty((2, 0), dtype=np.float64)
    empty_out = slimcv.transform.map_coordinates(x, empty_coords, order=3)
    assert empty_out.shape == (0,)
    assert empty_out.dtype == x.dtype


# ---------------------------------------------------------------------------
# 2. slimcv.transform.remap (2D HWC / HW OpenCV-style remap)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [np.uint8, np.float32, np.float64])
@pytest.mark.parametrize("map_dtype", [np.float32, np.float64])
@pytest.mark.parametrize("channels", [None, 1, 3, 4])
@pytest.mark.parametrize("order", [0, 1, 3, "lanczos"])
def test_remap_2d_hwc_and_gray(dtype, map_dtype, channels, order):
    rng = np.random.default_rng(77)
    h, w = 24, 32
    shape = (h, w) if channels is None else (h, w, channels)
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
    base = 2.0 * yy + 3.0 * xx + 10.0
    if channels is None:
        img_f64 = base
    else:
        img_f64 = np.stack([base + 11.0 * k for k in range(channels)], axis=-1)

    if dtype == np.uint8:
        img = np.clip(np.rint(img_f64), 0, 255).astype(np.uint8)
    else:
        img = img_f64.astype(dtype)

    dh, dw = 14, 18
    my = np.linspace(3.25, h - 4.5, dh, dtype=map_dtype)[:, None] * np.ones((1, dw), dtype=map_dtype)
    mx = np.ones((dh, 1), dtype=map_dtype) * np.linspace(4.5, w - 5.25, dw, dtype=map_dtype)[None, :]

    out = slimcv.transform.remap(
        img, my, mx, order=order, mode="constant", cval=0.0, prefilter=(order != 3)
    )
    assert out.dtype == img.dtype
    assert out.shape == ((dh, dw) if channels is None else (dh, dw, channels))

    # Linear affine plane should be reproduced accurately in the interior
    if order != 0:
        exp_base = 2.0 * my.astype(np.float64) + 3.0 * mx.astype(np.float64) + 10.0
        exp = exp_base if channels is None else np.stack([exp_base + 11.0 * k for k in range(channels)], axis=-1)
        if dtype == np.uint8:
            np.testing.assert_allclose(out, np.clip(np.rint(exp), 0, 255), atol=2.0)
        elif order == "lanczos":
            np.testing.assert_allclose(out, exp, rtol=1e-2, atol=0.15)
        elif dtype == np.float32:
            np.testing.assert_allclose(out, exp, rtol=1e-4, atol=1e-4)
        else:
            np.testing.assert_allclose(out, exp, rtol=1e-10, atol=1e-10)
    else:
        # Random-free identity map check for nearest
        iy, ix = np.meshgrid(np.arange(h, dtype=map_dtype), np.arange(w, dtype=map_dtype), indexing="ij")
        ident = slimcv.transform.remap(img, iy, ix, order=0)
        np.testing.assert_array_equal(ident, img)
        _ = rng


@pytest.mark.parametrize("prefilter", [True, False])
@pytest.mark.parametrize("mode", ["constant", "nearest", "reflect", "mirror", "wrap"])
def test_remap_cubic_modes_and_nan_oob(prefilter, mode):
    rng = np.random.default_rng(99)
    img = rng.normal(size=(16, 20, 3))
    my = rng.uniform(-3.0, 19.0, size=(10, 12))
    mx = rng.uniform(-3.0, 23.0, size=(10, 12))
    my[0, 0] = np.nan
    mx[0, 1] = np.inf
    my[0, 2] = -np.inf

    out = slimcv.transform.remap(img, my, mx, order=3, mode=mode, cval=-4.5, prefilter=prefilter)
    assert out.shape == (10, 12, 3)
    assert out.dtype == np.float64
    assert np.all(out[0, 0] == -4.5)
    assert np.all(out[0, 1] == -4.5)
    assert np.all(out[0, 2] == -4.5)
    assert np.all(np.isfinite(out))


def test_remap_lanczos_constant_and_sharpness():
    # Constant multi-channel image stays exact under Lanczos-3
    img = np.broadcast_to(np.array([0.2, 0.5, 0.8]), (16, 16, 3)).copy()
    yy, xx = np.meshgrid(
        np.linspace(2.3, 13.7, 12),
        np.linspace(2.1, 13.9, 12),
        indexing="ij",
    )
    out = slimcv.transform.remap(img, yy, xx, order=6, mode="nearest")
    np.testing.assert_allclose(out, img[:12, :12, :], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("mode", ["nearest", "reflect", "mirror"])
def test_remap_spline_cubic_matches_scipy(mode):
    rng = np.random.default_rng(2026)
    img = rng.normal(size=(12, 14, 3))
    my = rng.uniform(-1.0, 13.0, size=(8, 9))
    mx = rng.uniform(-1.0, 15.0, size=(8, 9))
    out = slimcv.transform.remap(img, my, mx, order=3, mode=mode, prefilter=True)
    for ch in range(3):
        ref = spline_reference.map_coordinates(img[:, :, ch], [my, mx], order=3, mode=mode)
        np.testing.assert_allclose(out[:, :, ch], ref, rtol=1e-11, atol=1e-11)
