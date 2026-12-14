"""Spatial shape, channel interpretation and storage contracts for compiled image plans."""

import numpy as np
import pytest

import slimcv as cv
from test_gaussian_nd import float_image, sampled_gaussian


@pytest.fixture
def cpu_workers(monkeypatch):
    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "cpu")
    before = cv.get_num_threads()
    try:
        yield 2 if cv._core.has_openmp else 1
    finally:
        cv.set_num_threads(before)


def _gradient(image, name):
    # Independent separable reference: difference along one axis, smooth all others.
    values = float_image(image)
    weights = np.array({"sobel": [1, 2, 1], "prewitt": [1, 1, 1], "scharr": [3, 10, 3]}[name])
    smooth = weights / weights.sum()
    squares = np.zeros_like(values)
    for direction in range(values.ndim):
        component = values.astype(np.float64, copy=False)
        for axis in range(values.ndim):
            widths = [(0, 0)] * values.ndim
            widths[axis] = (1, 1)
            padded = np.pad(component, widths, mode="symmetric")
            windows = np.lib.stride_tricks.sliding_window_view(padded, 3, axis=axis)
            component = windows @ ([-1, 0, 1] if axis == direction else smooth)
        component = component.astype(values.dtype, copy=False)
        if values.ndim == 1:
            return component
        squares += np.square(component)
    return np.sqrt(squares) / values.dtype.type(np.sqrt(values.ndim))


def _assert_image(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert actual.flags.c_contiguous and actual.flags.writeable
    tol = 2e-6 if expected.dtype == np.float32 else 2e-13
    np.testing.assert_allclose(actual, expected, rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype", [np.uint8, np.float32, np.float64])
def test_stencils_reuse_one_plan_across_ranks_and_equal_flattened_layouts(dtype):
    p = cv.Pipeline()
    x = p.input()
    edges = ("sobel", "prewitt", "scharr")
    modes = ("nearest", "reflect")
    plan = p.compile(*(getattr(p, name)(x) for name in edges),
                     *(p.gaussian(x, 0.875, mode, 3) for mode in modes))
    rng = np.random.default_rng(190)
    for shape in ((1,), (72,), (24, 3), (3, 4, 3), (3, 8, 3), (2, 3, 4, 3), (2, 4, 3, 3), (3, 4, 6, 1)):
        image = rng.integers(0, 256, shape, np.uint8) if dtype == np.uint8 else rng.random(shape, dtype=dtype)
        outputs = plan.run(image)
        for actual, name in zip(outputs[:3], edges, strict=True):
            _assert_image(actual, _gradient(image, name))
        for actual, mode in zip(outputs[3:], modes, strict=True):
            _assert_image(actual, sampled_gaussian(image, 0.875, mode, truncate=3))


@pytest.mark.parametrize("dtype, name, options", [
    (np.float32, "scharr", {}),
    (np.float32, "sobel", dict(sigma=1.125, mode="reflect", truncate=3)),
    (np.float32, "prewitt", dict(sigma=0.75, truncate=2)),
    (np.float64, "scharr", dict(sigma=1.625, mode="reflect", truncate=3)),
])
def test_tensor_chain_first_run_and_reused_storage(cpu_workers, dtype, name, options):
    p = cv.Pipeline()
    plan = p.compile(getattr(p, name)(p.gaussian(p.input(), **options)))

    def check(actual, expected):
        assert actual.dtype == expected.dtype and actual.shape == expected.shape
        np.testing.assert_array_equal(actual.view(np.uint8), expected.view(np.uint8))

    def eager(image):
        # Direct graph nodes use SDK weights, not the public filters.gaussian weights.
        return cv._core.gradient(cv._core.gaussian(np.ascontiguousarray(image), **options), name)

    cv.set_num_threads(cpu_workers)
    image = np.random.default_rng(707).random((3, 5, 7, 37), dtype=dtype) + dtype(1)
    original = image.copy()
    first = plan.run(image)
    blurred = cv._core.gaussian(original, **options)
    expected = cv._core.gradient(blurred, name)
    check(first, expected)
    if dtype == np.float32 and name != "prewitt":
        # Bounded dyadic samples: the independent float64 contractions are exact.
        np.testing.assert_array_equal(first, _gradient(blurred, name), strict=True)

    image.flat[-1] = -(2**60)
    changed = eager(image)
    check(plan.run(image), changed)
    image.flat[-1] = original.flat[-1]
    cv.set_num_threads(1)
    for view in (image.reshape(5, 3, 7, 37), image.reshape(15, 7, 37),
                 image.reshape(3, 5, 259, 1), image[::-1, :, ::-1, ::2]):
        check(plan.run(view), eager(view))
    cv.set_num_threads(cpu_workers)
    check(plan.run(image), expected)
    check(first, expected)
    check(image, original)


def test_single_axis_gradient_retains_sign_at_both_boundaries():
    p = cv.Pipeline()
    x = p.input()
    plan = p.compile(p.sobel(x), p.prewitt(x), p.scharr(x))
    for actual in plan.run(np.array([8., 5., 2., 2., 9.])):
        np.testing.assert_array_equal(actual, [-3., -6., -3., 7., 7.])


@pytest.mark.parametrize("dtype", [np.uint8, np.float32, np.float64])
def test_owned_unary_signal_and_plane_keep_rank_dtype_and_destinations(cpu_workers, dtype):
    p = cv.Pipeline()
    x = p.input()
    edge, gray = p.compile(p.scharr(x)), p.compile(p.rgb2gray(x))
    blur = p.compile(p.gaussian(x, 0.875, mode="reflect", truncate=3))
    rng = np.random.default_rng(93)
    for shape in ((17,), (1, 17), (17, 1), (5, 7)):
        rgb = rng.integers(0, 256, (*shape, 3), np.uint8).astype(dtype)
        source = rgb[..., 0].copy()
        source.flags.writeable = rgb.flags.writeable = False
        for plan, data, expected in (
            (edge, source, _gradient(source, "scharr")),
            (blur, source, cv._core.gaussian(source, 0.875, mode="reflect", truncate=3)),
            (gray, rgb, cv._core.rgb2gray(rgb)),
        ):
            result = plan.run(data)
            _assert_image(result, expected)
            assert result.flags.owndata and not np.shares_memory(result, data)
            target = np.empty_like(result)
            assert plan.run_into(target, data) is target
            np.testing.assert_array_equal(target, result, strict=True)


def test_owned_gray_switches_dtype_and_rank_with_arbitrary_singleton_strides(cpu_workers):
    p = cv.Pipeline()
    gray = p.compile(p.rgb2gray(p.input()))
    for dtype, shape, steps in (
        (np.float32, (1, 5, 3), (-91, 3, 1)),
        (np.uint8, (5, 1, 3), (3, 77, 1)),
        (np.float64, (1, 3), (23, 1)),
        (np.float32, (1, 1, 3), (31, -19, 1)),
    ):
        strides = tuple(step * np.dtype(dtype).itemsize for step in steps)
        source = np.ndarray(shape, dtype, strides=strides)
        source.flat[:] = np.arange(source.size)
        source.flags.writeable = False
        expected = cv._core.rgb2gray(source.copy())
        actual = gray.run(source)
        np.testing.assert_array_equal(actual, expected, strict=True)
        assert actual.flags.owndata and actual.flags.writeable and not np.shares_memory(actual, source)
        target = np.empty_like(expected)
        assert gray.run_into(target, source) is target
        np.testing.assert_array_equal(target, expected, strict=True)


def test_owned_unary_rechecks_type_backend_and_inplace_rules(cpu_workers, monkeypatch):
    p = cv.Pipeline()
    x = p.input()
    data = np.array([0.25, 0.5, -1.0, 1.25], dtype=np.float32)
    threshold = np.nextafter(0.5, 0.0)
    mask = p.compile(p.greater(x, threshold))
    target = np.empty(data.shape, bool)
    assert mask.run_into(target, data) is target
    np.testing.assert_array_equal(target, data.astype(np.float64) > threshold)
    invert = p.compile(p.invert(x))
    np.testing.assert_array_equal(invert.run(target), ~target, strict=True)
    expected = ~target
    assert invert.run_into(target, target) is target
    np.testing.assert_array_equal(target, expected)
    np.testing.assert_array_equal(invert.run(data), 1 - data, strict=True)

    offset = 0.123456789
    shifted = p.compile(p.add(x, offset))
    expected = (data.astype(np.float64) + offset).astype(np.float32)
    np.testing.assert_array_equal(shifted.run(data), expected, strict=True)
    converted = np.empty(data.shape, np.float64)
    assert p.compile(p.float64(x)).run_into(converted, data) is converted
    np.testing.assert_array_equal(converted, data.astype(np.float64), strict=True)

    saved = data.copy()
    with pytest.raises(ValueError):
        p.compile(p.sobel(x)).run_into(data, data)
    with pytest.raises(ValueError, match="floating-point"):
        p.compile(p.scale(x, 2)).run(np.arange(4, dtype=np.uint8))
    with pytest.raises(ValueError, match="finite"):
        p.compile(p.gaussian(x, np.inf)).run_into(data, saved)
    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "invalid")
    with pytest.raises(ValueError, match="SLIMCV_PIPELINE_BACKEND"):
        invert.run_into(data, saved)
    np.testing.assert_array_equal(data, saved)


def test_color_fused_chain_direct_destination_and_worker_parity(cpu_workers):
    p = cv.Pipeline()
    gray = p.rgb2gray(p.input())
    blur = p.gaussian(gray, 0.75, mode="reflect")
    edge = p.scharr(blur)
    result = p.float64(p.clamp(p.add(p.scale(p.float32(edge), 2.25), -0.0625)))
    plan = p.compile(result)
    binary = p.compile(p.invert(p.greater(result, 0.25)))
    fork = p.compile(p.sobel(gray), p.add(gray, 0.125))
    rng = np.random.default_rng(317)
    for shape in ((8193,), (71, 67), (9, 23, 31), (5, 7, 9, 19)):
        image = rng.integers(0, 256, (*shape, 3), np.uint8)
        image.flags.writeable = False
        cv.set_num_threads(1)
        baseline = plan.run(image)
        mono = cv.color.rgb2gray(image)
        derivative = _gradient(sampled_gaussian(mono, 0.75, "reflect"), "scharr").astype(np.float32)
        expected = np.clip(derivative * 2.25 - 0.0625, 0, 1).astype(np.float64)
        np.testing.assert_allclose(baseline, expected, rtol=2e-6, atol=2e-6)
        cv.set_num_threads(cpu_workers)
        storage = np.full(image.size // 3 + 2, -3.)
        target = storage[1:-1].reshape(shape)
        assert plan.run_into(target, image) is target
        np.testing.assert_array_equal(target, baseline)
        assert storage[0] == storage[-1] == -3
        mask = np.empty(shape, bool)
        assert binary.run_into(mask, image) is mask
        np.testing.assert_array_equal(mask, ~(baseline > 0.25))
        gradient, shifted = fork.run(image)
        _assert_image(gradient, _gradient(mono, "sobel"))
        np.testing.assert_array_equal(shifted, mono + 0.125)


def test_same_input_is_spatial_or_rgb_per_branch_and_observed_copies_remain_independent():
    p = cv.Pipeline()
    x, other = p.input(), p.input()
    inverse = p.invert(x)
    plan = p.compile(inverse, p.rgb2gray(x), p.sobel(x), p.prewitt(other),
                     p.rgb2gray(inverse), p.invert(x), inverse)
    rng = np.random.default_rng(891)
    for shape, independent in [((11, 3), (3, 5, 7)), ((5, 7, 3), (17,)), ((2, 5, 7, 3), (2, 3, 1, 5))]:
        image = rng.integers(0, 256, shape, np.uint8)[::-1]
        second = rng.random(independent, dtype=np.float32)
        a, gray, edge, sibling, post, copy, repeated = plan.run(image, second)
        assert a is repeated and not np.shares_memory(a, copy)
        np.testing.assert_array_equal(a, ~image)
        np.testing.assert_array_equal(gray, cv.color.rgb2gray(image))
        np.testing.assert_array_equal(post, cv.color.rgb2gray(~image))
        _assert_image(edge, _gradient(image, "sobel"))
        _assert_image(sibling, _gradient(second, "prewitt"))
        a.fill(0)
        np.testing.assert_array_equal(copy, ~image)


def test_rgb_can_consume_intermediates_without_losing_direct_shape_or_alias_checks():
    p = cv.Pipeline()
    x = p.input()
    first = p.rgb2gray(p.invert(x))
    second = p.rgb2gray(first)
    plan = p.compile(second)
    fork = p.compile(p.scale(first, 2), second)
    image = np.random.default_rng(83).random((4, 5, 3, 3), dtype=np.float32)
    before = image.copy()
    gray = cv.color.rgb2gray(1 - image)
    expected = cv.color.rgb2gray(gray)
    spatial, nested = fork.run(image)
    np.testing.assert_array_equal(spatial, 2 * gray)
    np.testing.assert_array_equal(nested, expected)
    target = np.empty_like(expected)
    assert plan.run_into(target, image) is target
    np.testing.assert_array_equal(target, expected)
    for offset in (0, 1):
        overlap = image.ravel()[offset:offset + target.size].reshape(target.shape)
        with pytest.raises(ValueError):
            plan.run_into(overlap, image)
    np.testing.assert_array_equal(image, before)
    with pytest.raises(ValueError):
        plan.run_into(target, np.zeros((4, 5, 2, 3), np.float32))
    np.testing.assert_array_equal(target, expected)


def test_explicit_rgb_requires_a_separate_three_channel_axis():
    p = cv.Pipeline()
    plan = p.compile(p.rgb2gray(p.input()))
    for shape in ((), (3,), (5, 1), (0, 3), (1, 3, 4), (4, 5, 3, 2), (2, 2, 2, 2, 2, 3)):
        with pytest.raises(ValueError):
            plan.run(np.empty(shape, np.uint8))


@pytest.mark.parametrize("shape", [(23,), (3, 4, 3), (2, 1, 5, 3)])
def test_storage_conversion_exact_inplace_and_no_writes_on_invalid_layout(shape):
    p = cv.Pipeline()
    x = p.input()
    plan = p.compile(p.clamp(p.add(p.scale(x, 2), -0.5)))
    storage = np.linspace(-1, 2, np.prod(shape) + 1, dtype=np.float32)
    original = storage.copy()
    source = storage[:-1].reshape(shape)
    expected = np.clip(2 * source - 0.5, 0, 1)
    target = np.full_like(source, 7)
    swapped = source.astype(source.dtype.newbyteorder("S"))
    for view in (source[::-1], swapped):
        np.testing.assert_array_equal(plan.run(view), np.clip(2 * view - 0.5, 0, 1))
        with pytest.raises(ValueError):
            plan.run_into(target, view)
    readonly = source.view()
    readonly.flags.writeable = False
    with pytest.raises(ValueError):
        plan.run_into(source, readonly)
    with pytest.raises(ValueError):
        plan.run_into(storage[1:].reshape(shape), source)
    with pytest.raises(ValueError):
        p.compile(p.sobel(x)).run_into(source, source)
    with pytest.raises(ValueError, match="shape"):
        plan.run_into(target.reshape(1, *shape), source)
    if len(shape) > 1:
        with pytest.raises(ValueError, match="shape"):
            plan.run_into(target.reshape(shape[1], shape[0], *shape[2:]), source)
    with pytest.raises(ValueError):
        plan.run_into(target[::-1], source)
    np.testing.assert_array_equal(storage, original)
    np.testing.assert_array_equal(target, np.full_like(target, 7))
    assert plan.run_into(source, source.view()) is source
    np.testing.assert_array_equal(source, expected)


def test_serial_owned_images_preserve_singleton_axes_and_metadata_fallback(cpu_workers):
    cv.set_num_threads(1)
    p = cv.Pipeline()
    image = p.compile(p.invert(p.input()))
    q = cv.Pipeline()
    edge = q.compile(q.call(cv.filters.sobel, q.input()))
    values = np.arange(15, dtype=np.uint8).reshape(3, 1, 5)
    tagged = np.dtype(np.uint8, metadata={"unit": "intensity"})
    for dtype, route in ((np.uint8, "adaptive"), (tagged, "ordered")):
        source = np.ndarray(values.shape, dtype, strides=(5, 101, 1))
        source[:] = values
        source.flags.writeable = False
        result = image.run(source)
        np.testing.assert_array_equal(result, ~values)
        assert result.flags.owndata and result.flags.c_contiguous and result.flags.writeable
        assert result.dtype.metadata is None
        np.testing.assert_array_equal(edge.run(source), cv.filters.sobel(source))
        assert f"dispatch={route}" in edge.explain()
        np.testing.assert_array_equal(source, values)


def test_catalog_rechecks_rank_full_shape_and_color_interpretation(cpu_workers):
    p, q = cv.Pipeline(), cv.Pipeline()
    blur = p.compile(p.call(cv.filters.gaussian, p.input()))
    color = q.compile(q.call(cv.color.rgb2gray, q.input()))
    image = np.arange(72, dtype=np.uint8)
    # A serial invocation must still qualify the input, but must not seed
    # a shared timing profile when this same plan later runs in parallel.
    cv.set_num_threads(1)
    np.testing.assert_array_equal(blur.run(image), cv.filters.gaussian(image))
    assert "dispatch=adaptive" in blur.explain()
    assert "profiles=0" in blur.explain()
    cv.set_num_threads(cpu_workers)
    shapes = [(72,), (24, 3), (3, 8, 3), (6, 4, 3), (2, 3, 4, 3), (2, 3, 12, 1)]
    for shape in shapes:
        image.resize(shape)
        np.testing.assert_array_equal(blur.run(image), cv.filters.gaussian(image))
        assert "dispatch=adaptive" in blur.explain()
        if shape[-1] == 3:
            np.testing.assert_array_equal(color.run(image), cv.color.rgb2gray(image))
            assert "dispatch=adaptive" in color.explain()
    if cpu_workers > 1:
        assert f"profiles={len(shapes)}" in blur.explain()
    image.resize((2, 2, 2, 3, 3))
    np.testing.assert_array_equal(color.run(image), cv.color.rgb2gray(image))
    assert "dispatch=adaptive" in color.explain()
    np.testing.assert_array_equal(blur.run(image), cv.filters.gaussian(image))
    assert "dispatch=ordered" in blur.explain()


@pytest.mark.parametrize("shape", [(11,), (3, 5, 7), (2, 3, 4, 5)])
def test_catalog_axis_footprint_and_live_vector_options(shape):
    p = cv.Pipeline()
    x, factors = p.input(), p.input()
    axis = len(shape) - 1
    sigma = [0] * axis + [0.75]
    target = [n + 1 for n in shape]
    footprint = np.ones((3,) * len(shape), np.uint8)
    operations = [
        (cv.filters.gaussian, dict(sigma=sigma)),
        (cv.filters.scharr, dict(axis=axis)),
        (cv.filters.rank.mean, dict(footprint=footprint)),
        (cv.measure.block_reduce, dict(block_size=(2,) * len(shape))),
        (cv.transform.resize, dict(output_shape=target)),
    ]
    plan = p.compile(*(p.call(fn, x, **kwargs) for fn, kwargs in operations), p.call(cv.transform.rescale, x, factors))
    image = np.random.default_rng(101).integers(0, 256, shape, np.uint8)
    for scale in ((1.25,) * len(shape), (0.75,) * len(shape)):
        *actual, scaled = plan.run(image, scale)
        for output, (fn, kwargs) in zip(actual, operations, strict=True):
            np.testing.assert_array_equal(output, fn(image, **kwargs))
        np.testing.assert_array_equal(scaled, cv.transform.rescale(image, scale))
        assert plan.explain().count("dispatch=adaptive") == len(operations) + 1
        sigma[:] = [1] * len(shape)
        target[-1] -= 1
    sigma.append(0)
    with pytest.raises(RuntimeError, match="input rank"):
        plan.run(image, scale)
    step = next(line for line in plan.explain().splitlines() if 'catalog "filters.gaussian"' in line)
    assert "dispatch=ordered" in step


def test_catalog_mismatched_pairs_and_2d_only_filters_preserve_eager_errors():
    p = cv.Pipeline()
    x, y = p.input(), p.input()
    plan = p.compile(p.call(cv.metrics.mean_squared_error, x, y))
    image = np.ones((2, 3, 4, 3), np.uint8)
    with pytest.raises(ValueError, match="same dimensions"):
        plan.run(image, np.ones((4, 3, 2, 3), np.uint8))
    assert "dispatch=ordered" in plan.explain()
    assert plan.run(image, image.copy()) == 0
    assert "dispatch=adaptive" in plan.explain()
    q = cv.Pipeline()
    direction = q.compile(q.call(cv.filters.sobel_h, q.input()))
    with pytest.raises(ValueError, match="2-dimensional"):
        direction.run(image)
    assert "dispatch=ordered" in direction.explain()
