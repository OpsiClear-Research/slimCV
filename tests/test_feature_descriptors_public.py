import inspect

import numpy as np
import pytest
try:
    from skimage import feature as original
except ModuleNotFoundError:
    has_reference = False
else:
    has_reference = True

live_reference = pytest.mark.skipif(not has_reference, reason="live differential reference")

from slimcv import _core, feature


_APIS = (
    "hog", "daisy", "local_binary_pattern", "multiblock_lbp", "match_template",
    "multiscale_basic_features",
)


@pytest.mark.parametrize("name", _APIS)
@live_reference
def test_signatures(name):
    assert inspect.signature(getattr(feature, name)) == inspect.signature(getattr(original, name))


@pytest.mark.parametrize("method", ("default", "ror", "uniform", "nri_uniform", "var"))
@pytest.mark.parametrize("points,radius", ((8, 1), (16, 2.25), (4, 0)))
@live_reference
def test_local_binary_pattern(method, points, radius):
    image = np.random.default_rng(201).integers(0, 256, (31, 37), np.uint8)
    image[6:13, 8:16] = 42
    expected = original.local_binary_pattern(image, points, radius, method.upper())
    actual = feature.local_binary_pattern(image, points, radius, method.upper())
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("dtype", ("f", "d", "Q", "L"))
@pytest.mark.parametrize("row,col", ((0, 0), (0, 2), (2, 0), (3, 4)))
@live_reference
def test_multiblock_lbp(dtype, row, col):
    rng = np.random.default_rng(210)
    ii = rng.integers(0, 255, (19, 25)).cumsum(0).cumsum(1).astype(dtype)
    args = (ii, row, col, 5, 4)
    # Native widths of NumPy unsigned integer aliases depend on the platform.
    if ii.dtype.itemsize == 4 and ii.dtype.kind == "u":
        args = (ii.astype(np.uint64), *args[1:])
    assert feature.multiblock_lbp(*args) == original.multiblock_lbp(*args)


def test_multiblock_out_of_bounds():
    with pytest.raises(ValueError, match="grid must fit"):
        feature.multiblock_lbp(np.zeros((10, 10), np.float32), 6, 6, 2, 2)


def test_multiblock_keeps_whole_table_cast_warning():
    image = np.ones((12, 12), dtype=np.float64)
    image[-1, -1] = 1e100
    with pytest.warns(RuntimeWarning, match="overflow"):
        assert feature.multiblock_lbp(image, 0, 0, 2, 2) == 255


@pytest.mark.parametrize("norm", ("L1", "L1-sqrt", "L2", "L2-Hys"))
@pytest.mark.parametrize("dtype,channels", ((np.uint8, False), (np.float32, True), (np.float64, False)))
@live_reference
def test_hog(norm, dtype, channels):
    shape = (64, 53, 3) if channels else (64, 53)
    image = np.random.default_rng(217).integers(0, 256, shape, np.uint8).astype(dtype)
    if np.issubdtype(dtype, np.floating):
        image /= 255
    kwargs = dict(
        orientations=8, pixels_per_cell=(5, 7), cells_per_block=(3, 2),
        block_norm=norm, visualize=True, transform_sqrt=channels, feature_vector=False,
        channel_axis=-1 if channels else None,
    )
    expected = original.hog(image, **kwargs)
    actual = feature.hog(image, **kwargs)
    for a, e in zip(actual, expected, strict=True):
        assert a.dtype == e.dtype
        np.testing.assert_allclose(a, e, atol=2e-7, rtol=3e-7)


@live_reference
def test_hog_default_and_worker_counts():
    image = np.random.default_rng(221).integers(0, 255, (512, 524), np.uint8)
    expected = original.hog(image)
    previous = _core.get_num_threads()
    try:
        _core.set_num_threads(1)
        one = feature.hog(image)
        _core.set_num_threads(4)
        four = feature.hog(image)
    finally:
        _core.set_num_threads(previous)
    np.testing.assert_allclose(one, expected, atol=1e-14)
    np.testing.assert_array_equal(four, one)


def test_lbp_worker_counts():
    image = np.random.default_rng(220).integers(0, 255, (520, 521), np.uint8)
    previous = _core.get_num_threads()
    try:
        _core.set_num_threads(1)
        one = feature.local_binary_pattern(image, 8, 1, "uniform")
        _core.set_num_threads(4)
        four = feature.local_binary_pattern(image, 8, 1, "uniform")
    finally:
        _core.set_num_threads(previous)
    np.testing.assert_array_equal(one, four)


@pytest.mark.parametrize("norm", ("l1", "l2", "daisy", "off"))
@pytest.mark.parametrize("dtype", (np.uint8, np.float32, np.float64))
@live_reference
def test_daisy(norm, dtype):
    image = np.random.default_rng(223).integers(0, 256, (48, 55), np.uint8).astype(dtype)
    if np.issubdtype(dtype, np.floating):
        image /= 255
    kwargs = dict(step=3, histograms=5, orientations=6, normalization=norm,
                  sigmas=[1.0, 2.0, 3.5], ring_radii=[3.5, 7])
    expected = original.daisy(image, **kwargs)
    actual = feature.daisy(image, **kwargs)
    assert actual.dtype == expected.dtype
    np.testing.assert_allclose(actual, expected, atol=2e-7, rtol=2e-6)


@live_reference
def test_daisy_default():
    image = np.random.default_rng(225).random((57, 63))
    np.testing.assert_allclose(feature.daisy(image), original.daisy(image), atol=1e-14)


@pytest.mark.parametrize("dtype", (np.dtype("=f4"), np.dtype("=f8")))
@pytest.mark.parametrize("size", ((4, 6), (12, 13), (1, 1)))
@pytest.mark.parametrize("pad", (False, True))
@live_reference
def test_match_template(dtype, size, pad):
    rng = np.random.default_rng(227)
    image = rng.normal(size=(55, 59)).astype(dtype)
    patch = image[9:9 + size[0], 11:11 + size[1]].copy()
    args = (image, patch)
    kwargs = dict(pad_input=pad, constant_values=0.25)
    expected = original.match_template(*args, **kwargs)
    actual = feature.match_template(*args, **kwargs)
    assert actual.dtype == expected.dtype
    tol = 3e-5 if dtype.itemsize == 4 else 3e-12
    np.testing.assert_allclose(actual, expected, atol=tol, rtol=tol)
    if size != (1, 1):
        peak = (9 + size[0] // 2, 11 + size[1] // 2) if pad else (9, 11)
        assert np.unravel_index(actual.argmax(), actual.shape) == peak


@live_reference
def test_match_template_bytes():
    image = np.random.default_rng(228).integers(0, 256, (51, 53), np.uint8)
    patch = image[8:21, 9:24].copy()
    expected = original.match_template(image, patch, pad_input=True)
    actual = feature.match_template(image, patch, pad_input=True)
    assert actual.dtype == np.float64
    np.testing.assert_allclose(actual, expected, atol=1e-12)


@live_reference
def test_match_template_positive_float32():
    rng = np.random.default_rng(228)
    image = rng.random((130, 143), dtype=np.float32)
    patch = image[8:12, 9:14].copy()
    expected = original.match_template(image, patch)
    actual = feature.match_template(image, patch)
    np.testing.assert_allclose(actual, expected, atol=3e-5, rtol=3e-5)


@live_reference
def test_match_template_high_offset():
    rng = np.random.default_rng(228)
    image = rng.random((37, 42), dtype=np.float32) + 100
    patch = image[8:12, 9:14].copy()
    actual = feature.match_template(image, patch)
    np.testing.assert_array_equal(actual, original.match_template(image, patch))


@pytest.mark.parametrize("name", ("daisy", "match_template", "multiscale_basic_features"))
def test_shared_kernels_with_four_workers(name):
    image = np.random.default_rng(229).random((514, 515), dtype=np.float32)
    if name == "daisy":
        args = (image,)
        kwargs = dict(step=16, radius=4, histograms=3, orientations=3, rings=1)
    elif name == "match_template":
        args = (image, image[8:21, 9:24].copy())
        kwargs = {}
    else:
        args = (image,)
        kwargs = dict(num_sigma=2, sigma_max=3, workers=1)
    func = getattr(feature, name)
    previous = _core.get_num_threads()
    try:
        _core.set_num_threads(1)
        one = func(*args, **kwargs)
        _core.set_num_threads(4)
        four = func(*args, **kwargs)
    finally:
        _core.set_num_threads(previous)
    np.testing.assert_array_equal(one, four)


@pytest.mark.parametrize("dtype,channels", ((np.uint8, False), (np.float32, True), (np.float64, False)))
@pytest.mark.parametrize("selected", ((True, True, True), (False, True, False), (False, False, True)))
@live_reference
def test_multiscale(dtype, channels, selected):
    shape = (47, 53, 3) if channels else (47, 53)
    image = np.random.default_rng(229).integers(0, 256, shape, np.uint8).astype(dtype)
    if np.issubdtype(dtype, np.floating):
        image /= 255
    kwargs = dict(sigma_min=0.7, sigma_max=3.4, num_sigma=3,
                  channel_axis=-1 if channels else None, workers=1)
    expected = original.multiscale_basic_features(image, *selected, **kwargs)
    actual = feature.multiscale_basic_features(image, *selected, **kwargs)
    assert actual.dtype == expected.dtype == np.float32
    np.testing.assert_allclose(actual, expected, atol=2e-7, rtol=2e-6)


def _routing_case(name, image):
    if name == "local_binary_pattern":
        return (image, 8, 1), {}
    if name == "multiblock_lbp":
        return (image, 0, 0, 2, 2), {}
    if name == "match_template":
        patch = np.arange(25, dtype=image.dtype).reshape(5, 5).copy()
        return (image, patch), {}
    return (image,), {}


@pytest.mark.parametrize("name", _APIS)
@pytest.mark.parametrize("kind", ("tagged", "subclass", "readonly", "strided"))
@live_reference
def test_layout_parity(name, kind):
    dtype = np.uint8 if name == "local_binary_pattern" else np.float64
    image = np.random.default_rng(230).integers(0, 100, (38, 76), np.uint8).astype(dtype)
    if dtype is np.float64:
        image /= 255
    if kind == "tagged":
        image = image.view(np.dtype(dtype, metadata={"tag": True}))
    elif kind == "subclass":
        class ArraySubclass(np.ndarray):
            pass
        image = image.view(ArraySubclass)
    elif kind == "readonly":
        image.flags.writeable = False
    else:
        image = image[:, ::2]
    args, kwargs = _routing_case(name, image)
    actual = getattr(feature, name)(*args, **kwargs)
    expected = getattr(original, name)(*args, **kwargs)
    # Compare the layout adapter exactly against its native contiguous path.
    packed = tuple(np.array(a, dtype=a.dtype.type) if isinstance(a, np.ndarray) else a for a in args)
    np.testing.assert_array_equal(actual, getattr(feature, name)(*packed, **kwargs))
    if name in ("local_binary_pattern", "multiblock_lbp"):
        np.testing.assert_array_equal(actual, expected)
    else:
        tol = 2e-7 if actual.dtype == np.float32 else 1e-12
        np.testing.assert_allclose(actual, expected, rtol=tol, atol=tol)


@pytest.mark.parametrize("name,symbol", (
    ("hog", "hog_native"),
    ("daisy", "daisy_native"),
    ("local_binary_pattern", "local_binary_pattern_u8"),
    ("multiblock_lbp", "multiblock_lbp_native"),
    ("match_template", "match_template_native"),
    ("multiscale_basic_features", "multiscale_basic_features_native"),
))
def test_native_entry_and_dtype_alias(monkeypatch, name, symbol):
    dtype = "=u1" if name == "local_binary_pattern" else "=f8"
    image = np.ones((38, 44), dtype=dtype)
    native = getattr(_core, symbol)
    calls = []

    def spy(*args, **kwargs):
        value = native(*args, **kwargs)
        assert value is not None
        calls.append(name)
        return value

    monkeypatch.setattr(_core, symbol, spy)
    args, kwargs = _routing_case(name, image)
    getattr(feature, name)(*args, **kwargs)
    assert calls == [name]


@live_reference
def test_long_double_conversion():
    image = np.random.default_rng(231).random((38, 44)).astype(np.longdouble)
    value = feature.hog(image)
    np.testing.assert_allclose(value, original.hog(image), rtol=1e-14, atol=1e-14)


def test_native_module_and_detector_inputs():
    import json
    from pathlib import Path
    import slimcv

    assert feature is _core.feature
    assert getattr(feature, "__file__", None) is None
    ext_spec = json.loads((Path(__file__).resolve().parents[1] / "spec" / "extensions.json").read_text(encoding="utf-8"))
    ext_feature = {e["api"].split(".", 1)[1] for e in ext_spec["entries"] if e["api"].startswith("feature.")}
    assert len(set(feature.__all__)) == len(feature.__all__)
    assert len(set(feature.__all__) - ext_feature) == 40
    assert all(callable(getattr(feature, name)) for name in feature.__all__)
    image = np.zeros((64, 65), dtype=np.uint8)
    image[20:43, 19:45] = 255
    assert feature.canny(image).any()
    for response in (feature.corner_fast(image, n=9), feature.corner_moravec(image)):
        assert response.shape == image.shape and response.max() > 0
    corners = np.array([[20, 19], [42, 44]])
    angles = feature.corner_orientations(image, corners, np.ones((3, 3), dtype=bool))
    np.testing.assert_allclose(angles, [np.pi / 4, -3 * np.pi / 4])
    detector = feature.CENSURE()
    detector.detect(image)
    assert detector.keypoints.shape == (len(detector.scales), 2)
    source = np.random.default_rng(19).random((96, 100))
    for detector in (feature.ORB(n_keypoints=24), feature.SIFT(upsampling=1)):
        detector.detect_and_extract(source)
        assert len(detector.keypoints) == len(detector.descriptors) > 0
    assert slimcv.feature is feature


@pytest.mark.parametrize("name", ["blob_doh", "blob_dog", "blob_log"])
def test_blob_detector_scale_space(name):
    y, x = np.ogrid[:65, :67]
    image = np.exp(-((y - 30) ** 2 + (x - 34) ** 2) / 32)
    blobs = getattr(feature, name)(image, min_sigma=2, max_sigma=6, threshold=.01)
    assert blobs.shape[1] == 3
    assert np.linalg.norm(blobs[:, :2] - [30, 34], axis=1).min() < 3


def test_haar_lbp_and_gray_texture():
    gray = np.array([[0, 1], [1, 1]], dtype=np.uint8)
    counts = feature.graycomatrix(gray, [1], [0], levels=2)
    np.testing.assert_array_equal(counts[:, :, 0, 0], [[0, 1], [0, 1]])
    np.testing.assert_array_equal(feature.graycoprops(counts), [[.5]])
    image = np.arange(36, dtype=np.uint8).reshape(6, 6)
    coords, types = feature.haar_like_feature_coord(2, 2, "type-2-x")
    ii = image.cumsum(0).cumsum(1)
    generated = feature.haar_like_feature(ii, 0, 0, 2, 2, "type-2-x")
    np.testing.assert_array_equal(generated, feature.haar_like_feature(ii, 0, 0, 2, 2, types, coords))
    np.testing.assert_array_equal(generated, [1, 2, 1])
    painted = feature.draw_haar_like_feature(image, 0, 0, 2, 2, coords[:1], alpha=1)
    np.testing.assert_array_equal(painted[0, :2], [[0, 1, 0], [1, 0, 0]])
    painted = feature.draw_multiblock_lbp(image, 0, 0, 2, 2, lbp_code=128, alpha=1)
    np.testing.assert_array_equal(painted[0, :2], [[1, 1, 1]] * 2)
    np.testing.assert_allclose(painted[0, 2], [0, .69, .96])


def test_corner_tensor_and_peak_coordinates():
    image = np.zeros((19, 23), np.float32)
    image[4:10, 6:12] = 1
    tensor = feature.structure_tensor(image)
    eig = feature.structure_tensor_eigenvalues(tensor)
    np.testing.assert_allclose(feature.corner_shi_tomasi(image), eig[1], atol=1e-6)
    np.testing.assert_allclose(feature.corner_harris(image), tensor[0]*tensor[2] - tensor[1]**2 - .05*(tensor[0]+tensor[2])**2, atol=1e-6)
    for field in (*feature.corner_foerstner(image), feature.corner_kitchen_rosenfeld(image)):
        assert field.dtype == image.dtype and field.shape == image.shape
    h = feature.hessian_matrix(image, use_gaussian_derivatives=False)
    assert len(h) == 3
    np.testing.assert_allclose(feature.hessian_matrix_det(image, approximate=False), h[0]*h[2]-h[1]**2, atol=1e-7)
    assert feature.hessian_matrix_eigvals(h).shape == (2, *image.shape)
    assert np.nanmax(np.abs(feature.shape_index(image))) <= 1
    points = feature.peak_local_max(feature.corner_harris(image), min_distance=2, threshold_rel=.1)
    assert set(map(tuple, points)) == {(4, 6), (9, 6), (4, 11), (9, 11)}
    np.testing.assert_array_equal(feature.corner_peaks(feature.corner_harris(image), min_distance=2, threshold_rel=.1), points)
    assert feature.corner_subpix(image, points).shape == points.shape
    identity = np.eye(len(points))
    np.testing.assert_array_equal(feature.match_descriptors(identity, identity), np.column_stack((np.arange(4),)*2))


@pytest.mark.parametrize("name", ["blob_log", "blob_dog"])
def test_volume_blob(name):
    image = np.zeros((25, 26, 28), dtype=np.float32)
    image[12, 13, 14] = 1
    points = getattr(feature, name)(image, min_sigma=1, max_sigma=3, threshold=.001)
    np.testing.assert_array_equal(points, [[12, 13, 14, 1]])
    assert points.dtype == np.float32


@pytest.mark.parametrize("metric", [
    "correlation", "canberra", "braycurtis", "seuclidean", "mahalanobis",
    "jensenshannon", lambda a, b: np.abs(a - b).sum(),
])
def test_descriptor_distance_metrics(metric):
    rng = np.random.default_rng(7)
    left, right = rng.random((9, 4)), rng.random((11, 4))
    left[3] = right[6]
    matches = feature.match_descriptors(left, right, metric=metric)
    assert (3, 6) in set(map(tuple, matches))
    if has_reference:
        np.testing.assert_array_equal(matches, original.match_descriptors(left, right, metric=metric))


def test_corner_neighborhoods_outside_fast_path():
    image = np.random.default_rng(11).normal(size=(35, 36)) * 1000
    footprint = np.ones((5, 5), dtype=bool)
    coords = np.array([[0, 0], [2, 3]])
    angles = feature.corner_orientations(image, coords, footprint)
    weights = image[:3, :3]
    expected = np.arctan2((weights * np.arange(3)[:, None]).sum(), (weights * np.arange(3)).sum())
    np.testing.assert_allclose(angles[0], expected)
    fast = feature.corner_fast(image)
    subpix = feature.corner_subpix(image, np.array([[17, 18]]), window_size=33)
    if has_reference:
        np.testing.assert_array_equal(fast, original.corner_fast(image))
        np.testing.assert_array_equal(subpix, original.corner_subpix(image, np.array([[17, 18]]), window_size=33))
