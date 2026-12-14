import gc
import json
import os
import subprocess
import sys
import weakref

import numpy as np
import pytest

import slimcv as cv


def _dispatch(plan, name):
    line = next(s for s in plan.explain().splitlines() if f'catalog "{name}"' in s)
    return line.split("dispatch=")[1].split()[0]


def test_immutable_constants_do_not_cache_mutable_python_results():
    p = cv.Pipeline()
    values = (None, False, 2**100, -0.5, 1 + 2j, "xy", b"abc")
    nodes = [p.constant(v) for v in values]
    plan = p.compile(*nodes, p.pure(list, nodes[-2]))
    del p
    *constants, first = plan.run()
    assert tuple(constants) == values and list(map(type, constants)) == list(map(type, values))
    first.clear()
    assert plan.run()[-1] == ["x", "y"]

    class Derived(int):
        pass

    other = cv.Pipeline()
    for value in ([], {}, bytearray(2), ([],), Derived(3), np.array([1]), nodes[0]):
        with pytest.raises(TypeError):
            other.constant(value)
    with pytest.raises(ValueError):
        other.compile(nodes[0])


@pytest.mark.parametrize("dtype", [np.uint8, np.float32, np.float64])
def test_gradient_chains_match_eager_and_keep_independent_branch_results(dtype):
    p = cv.Pipeline()
    x, y = p.input(), p.input()
    left = p.prewitt(x)
    right = p.scharr(y)
    plan = p.compile(left, p.scharr(x), right, p.prewitt(x), left)
    rng = np.random.default_rng(204)
    a = rng.integers(0, 255, (83, 101), dtype=np.uint8).astype(dtype)[:, ::-1]
    b = rng.integers(0, 255, (79, 89), dtype=np.uint8).astype(dtype)
    actual, sibling, independent, equal, repeated = plan.run(a, b)
    assert actual is repeated and not np.shares_memory(actual, equal)
    expected = cv.filters.prewitt(a)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(sibling, cv.filters.scharr(a))
    np.testing.assert_array_equal(independent, cv.filters.scharr(b))
    actual.fill(0)
    plan.run(b, a)
    del plan, p, a, b
    gc.collect()
    np.testing.assert_array_equal(equal, expected)
    assert cv.filters.threshold_mean(equal) == cv.filters.threshold_mean(expected)


def test_shared_prefix_branches_feed_eager_calls_without_aliasing():
    p = cv.Pipeline()
    cast = p.float32(p.input())
    left, right = p.add(cast, 0.5), p.scale(cast, -2.0)
    plan = p.compile(left, right, p.call(cv.filters.prewitt, left))
    data = np.random.default_rng(7).integers(0, 256, (129, 81), dtype=np.uint8)[:, ::-1]
    a, b, edges = plan.run(data)
    expected = data.astype(np.float32)
    np.testing.assert_array_equal(a, expected + 0.5)
    np.testing.assert_array_equal(edges, cv.filters.prewitt(a))
    assert _dispatch(plan, "filters.prewitt") == "adaptive"
    a.fill(0)
    np.testing.assert_array_equal(b, -2 * expected)


def test_fused_cast_and_arithmetic_round_at_each_step():
    p = cv.Pipeline()
    x = p.input()
    scale, offset = 0.004123456789, -0.014987654321
    single = p.float32(p.float32(x))
    result = p.float64(p.clamp(p.add(p.scale(single, value=scale), offset)))
    plan = p.compile(result)
    raw = np.arange(256, dtype=np.uint8).reshape(16, 16)
    for data in (raw, raw.astype(np.float32), raw.astype(np.float64).T + 1e-6):
        cast = data.astype(np.float32)
        scaled = (cast.astype(np.float64) * scale).astype(np.float32)
        shifted = (scaled.astype(np.float64) + offset).astype(np.float32)
        expected = np.clip(shifted, 0, 1).astype(np.float64)
        actual = plan.run(data)
        assert actual.dtype == np.float64
        np.testing.assert_array_equal(actual, expected)
        unchanged = p.compile(single).run(data)
        assert unchanged.dtype == np.float32 and not np.shares_memory(data, unchanged)
        np.testing.assert_array_equal(unchanged, cast)
    np.testing.assert_array_equal(plan.run(raw[..., None]), plan.run(raw)[..., None])
    with pytest.raises(ValueError):
        plan.run(raw[..., None, None, None])
    with pytest.raises(ValueError):
        p.compile(p.scale(x, 0.5)).run(raw)


def test_repeated_clamp_keeps_snapshot_and_rechecks_mutated_pixels():
    p = cv.Pipeline()
    clipped = p.clamp(p.input())
    snapshot = p.clamp(clipped)
    p.call(np.ndarray.fill, clipped, 3)
    after = p.clamp(clipped)
    plan = p.compile(clipped, snapshot, after, snapshot)
    bits = np.array([0x80000000, 0x7F800123, 0x7FC00042, 0xBF800000, 0x40000000], np.uint32)
    changed, before, current, repeated = plan.run(bits.view(np.float32))
    assert before is repeated and not np.shares_memory(before, changed)
    np.testing.assert_array_equal(before.view(np.uint32), [*bits[:3], 0, 0x3F800000])
    np.testing.assert_array_equal(changed, np.full(bits.shape, 3, np.float32))
    np.testing.assert_array_equal(current, np.ones(bits.shape, np.float32))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_clamp_range_facts_do_not_cancel_numeric_inversion_or_round_thresholds(dtype):
    p = cv.Pipeline()
    x = p.input()
    inner = p.clamp(x)
    widened = p.float64(inner)
    bounded = p.clamp(p.invert(p.clamp(widened)))
    plan = p.compile(bounded)
    data = np.array([-np.inf, -0., 2.**-60, 0.5, 1., np.inf, np.nan], dtype=dtype)
    expected = np.clip(data, 0, 1).astype(np.float64)
    np.testing.assert_array_equal(plan.run(data), 1 - expected)
    assert "clamps_removed=2" in plan.explain()
    numeric = p.compile(p.invert(p.invert(x)))
    assert numeric.run(data).tobytes() == (1 - (1 - data)).tobytes()

    threshold = np.nextafter(0.5, 0.)
    clipped = p.clamp(p.float32(x))
    mask = p.greater(clipped, threshold)
    for limit in (-np.inf, -0.25, -0., np.nextafter(1., 0.), 1., np.inf, np.nan):
        np.testing.assert_array_equal(p.compile(p.greater(clipped, limit)).run(data), expected > limit)
        plan = p.compile(p.greater(mask, limit))
        out = np.empty(data.shape, bool)
        assert plan.run_into(out, data) is out
        np.testing.assert_array_equal(out, (expected > threshold) > limit)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_bounded_gain_and_bias_keep_signed_zero_nan_and_rounding(dtype):
    p = cv.Pipeline()
    clipped = p.clamp(p.input())
    data = np.array([-np.inf, -0., 0., 0.25, 0.5, 1., np.inf, np.nan], dtype=dtype)
    zero = p.compile(p.clamp(p.scale(clipped, -0.)))
    dest = data.copy()
    assert zero.run_into(dest, dest) is dest
    assert np.isnan(dest[-1]) and np.all(dest[:-1] == 0)
    np.testing.assert_array_equal(np.signbit(dest[:-1]), [True, False, True, True, True, True, True])
    assert "clamps_removed=1" in zero.explain()

    # An arbitrarily small negative offset can invalidate the lower bound.
    # A narrowing conversion must round before the next comparison.
    half = p.scale(clipped, 0.5)
    low = p.compile(p.clamp(p.add(half, -2.**-40)))
    assert low.run(data)[0] == 0
    boundary = np.nextafter(0.5, 0.)
    narrow = p.compile(p.greater(p.float64(p.float32(clipped)), boundary))
    fine = np.array([np.nextafter(boundary, 0.), 0.5, np.nan], np.float64)
    out = np.empty(fine.shape, bool)
    assert narrow.run_into(out, fine) is out
    np.testing.assert_array_equal(out, [True, True, False])


def test_widened_predicate_keeps_validation_and_snapshot_across_calls():
    p = cv.Pipeline()
    x = p.input()
    checked = p.compile(p.greater(p.float64(x), 0.5))
    with pytest.raises(ValueError, match="boolean"):
        checked.run(np.array([False, True]))

    values = p.float32(x)
    wide = p.float64(values)
    p.call(np.ndarray.fill, wide, 1.)
    after = p.greater(wide, 0.5)
    original, mask = p.compile(values, after).run(np.array([0., 0.75]))
    np.testing.assert_array_equal(original, [0., 0.75])
    np.testing.assert_array_equal(mask, [True, True])


@pytest.mark.parametrize("shared_gradient", [False, True])
def test_rgb_blur_mask_forks_preserve_thresholds_repeated_roots_and_escaping_pixels(shared_gradient):
    p = cv.Pipeline()
    blur = p.gaussian(p.rgb2gray(p.input()), sigma=1.125, mode="reflect")
    sobel = p.sobel(blur)
    edges = (sobel, sobel, sobel) if shared_gradient else (sobel, p.prewitt(blur), p.scharr(blur))
    thresholds = (0.0125, 0.035, 0.075)
    masks = [p.greater(p.float64(edge), limit) for edge, limit in zip(edges, thresholds)]
    plan = p.compile(masks[2], masks[0], masks[1], masks[0])
    data = np.random.default_rng(97).integers(0, 256, (39, 83, 3), dtype=np.uint8)
    visible = p.compile(blur, *edges, *masks).run(data)
    high, low, middle, repeated = plan.run(data)
    assert "fanout prefix" in plan.explain()
    assert low is repeated and not np.shares_memory(low, middle)
    for branch, result in enumerate((low, middle, high)):
        np.testing.assert_array_equal(result, visible[1 + branch] > thresholds[branch])
        np.testing.assert_array_equal(result, visible[4 + branch])
    low.fill(False)
    np.testing.assert_array_equal(middle, visible[2] > thresholds[1])
    np.testing.assert_array_equal(visible[0], p.compile(blur).run(data))


def test_predicate_simplification_preserves_dtype_validation_and_effect_order():
    p = cv.Pipeline()
    x = p.input()
    events = []

    def change_dtype(image):
        events.append("before")
        image.dtype = np.uint8

    cast = p.float32(x)
    p.call(change_dtype, cast)
    mask = p.greater(p.clamp(p.clamp(cast)), 0.5)
    invalid = p.gaussian(x, sigma=-1)
    p.call(events.append, "after")
    plan = p.compile(invalid, mask)
    with pytest.raises(ValueError, match="floating-point"):
        plan.run(np.arange(5, dtype=np.float32))
    assert events == ["before"]

    p = cv.Pipeline()
    x = p.input()
    checked = p.compile(p.greater(p.clamp(p.clamp(x)), 0))
    for dtype in (np.uint8, np.bool_):
        with pytest.raises(ValueError):
            checked.run(np.array([0, 1], dtype=dtype))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_strided_pointwise_chains_keep_bits_and_return_private_storage(dtype):
    p = cv.Pipeline()
    x = p.input()
    clamp = p.compile(p.clamp(x))
    contrast = p.compile(p.invert(p.clamp(p.add(p.scale(x, 1.375), -0.125))))
    data = np.linspace(-1, 2, 3 * 5 * 17 * 39, dtype=dtype)
    data[::31], data[1::31], data[2::31], data[3::31] = -0.0, np.nan, np.inf, -np.inf
    before = data.tobytes()
    volume = data.reshape(3, 5, 17, 39)
    for view in (data[::-2], data.reshape(-1, 39)[::-1, ::2], volume[0].T, volume[::-1, :, ::-2, 1::2]):
        view.flags.writeable = False
        dense = np.ascontiguousarray(view)
        for plan in (clamp, contrast):
            expected = plan.run(dense)
            result = plan.run(view)
            assert result.shape == view.shape and result.dtype == view.dtype
            assert result.flags.c_contiguous and result.flags.owndata and result.flags.writeable
            assert not np.shares_memory(result, data)
            assert result.tobytes() == expected.tobytes()
            result.fill(7)
            with pytest.raises(ValueError, match="C-contiguous input"):
                plan.run_into(result, view)
            assert np.all(result == 7)
    assert data.tobytes() == before


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_strided_pointwise_row_ends_and_dispatch_changes(dtype, monkeypatch):
    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "cpu")
    p = cv.Pipeline()
    x = p.input()
    plans = (p.compile(p.clamp(x)),
             p.compile(p.invert(p.clamp(p.add(p.scale(x, 1.5), -0.25)))),
             p.compile(p.add(p.scale(x, 1 + 2**-24), -(1 + 2**-30))))
    unsigned = np.uint32 if dtype == np.float32 else np.uint64
    signaling = 0x7f800123 if dtype == np.float32 else 0x7ff0000000000123
    for width in (7, 8, 31, 32, 63, 64, 65):
        # No padding beyond the last sampled element of the first logical row.
        data = np.linspace(-1, 2, 3 * (2*width - 1), dtype=dtype).reshape(3, -1)
        view = data[::-1, ::2]
        view[:, 0], view[:, 1], view[:, 2], view[:, 3] = -0., 1., np.inf, -np.inf
        view.view(unsigned)[0, -1] = signaling
        view.flags.writeable = False
        dense = np.ascontiguousarray(view)
        for disabled in (False, True):
            if disabled:
                monkeypatch.setenv("SLIMCV_DISABLE_SIMD", "1")
            else:
                monkeypatch.delenv("SLIMCV_DISABLE_SIMD", raising=False)
            for plan in plans:
                expected = plan.run(dense)
                assert " strided" not in plan.explain()
                assert plan.run(view).tobytes() == expected.tobytes()
                report = plan.explain()
                assert " strided" in report and " in-place" not in report
                assert "passes=1 " in report and "scratch_bytes=0 " in report
                if disabled:
                    assert "simd=scalar " in report


def test_strided_pointwise_partitions_split_odd_rows_and_ignore_singleton_strides(monkeypatch):
    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "cpu")
    p = cv.Pipeline()
    plan = p.compile(p.invert(p.input()))
    data = np.arange(513 * 1025, dtype=np.float32).reshape(513, 1025)
    unused = np.iinfo(np.intp).min
    image = np.ndarray((513, 1, 1025, 1), dtype=data.dtype, buffer=data,
                       strides=(data.strides[0], unused, data.strides[1], unused))
    previous = cv.get_num_threads()
    try:
        cv.set_num_threads(2 if cv._core.has_openmp else 1)
        for view in (image[::-1], image[::-1, :, ::2], image[:, :, ::-2], np.broadcast_to(data[:, :1], data.shape)):
            np.testing.assert_array_equal(plan.run(view), 1 - view)
    finally:
        cv.set_num_threads(previous)

    escaped = np.lib.stride_tricks.as_strided(data, shape=(3, 5), strides=(-data.strides[0], data.strides[1]))
    with pytest.raises(ValueError):
        plan.run(escaped)


def test_strided_pointwise_conversions_preserve_native_array_contract():
    class Subclass(np.ndarray):
        pass

    p = cv.Pipeline()
    x = p.input()
    plan = p.compile(p.invert(x))
    data = np.linspace(0, 1, 77, dtype=np.float32).reshape(7, 11)
    unaligned = np.ndarray(data.shape, data.dtype, buffer=bytearray(data.nbytes + 1), offset=1)
    unaligned[:] = data
    tagged = data.view(np.dtype(np.float32, metadata={"unit": "intensity"}))
    for source in (data.view(Subclass), data.astype(data.dtype.newbyteorder("S")), unaligned, tagged):
        view = source[::-1, ::-2]
        result = plan.run(view)
        assert type(result) is np.ndarray and result.dtype == data.dtype and result.dtype.metadata is None
        assert result.flags.owndata and not np.shares_memory(result, source)
        np.testing.assert_array_equal(result, 1 - data[::-1, ::-2])

    raw = np.arange(255, dtype=np.uint8)[::-2]
    np.testing.assert_array_equal(plan.run(raw), ~raw)
    np.testing.assert_array_equal(plan.run(raw.view(np.bool_)), raw == 0)
    mask = p.compile(p.greater(p.invert(x), 127)).run(raw)
    assert mask.dtype == np.bool_ and not np.shares_memory(mask, raw)
    np.testing.assert_array_equal(mask, ~raw > 127)


def test_run_into_returns_caller_storage_and_releases_borrows():
    p = cv.Pipeline()
    plan = p.compile(p.float32(p.scharr(p.rgb2gray(p.input()))))
    image = np.random.default_rng(36).integers(0, 256, (73, 89, 3), dtype=np.uint8)
    image.flags.writeable = False
    expected = cv.filters.scharr(cv.color.rgb2gray(image)).astype(np.float32)
    storage = bytearray(b"skip" + bytes(expected.nbytes) + b"stop")
    target = np.ndarray(expected.shape, dtype=np.float32, buffer=storage, offset=4)
    assert plan.run_into(target, image) is target
    np.testing.assert_array_equal(target, expected)
    assert storage[:4] == b"skip" and storage[-4:] == b"stop"
    source_ref, target_ref = weakref.ref(image), weakref.ref(target)
    del image, target
    gc.collect()
    assert source_ref() is target_ref() is None
    plan.run(np.zeros((2, 3, 3), dtype=np.uint8))
    np.testing.assert_array_equal(np.frombuffer(storage, np.float32, expected.size, 4), expected.ravel())


def test_run_into_allows_only_exact_safe_in_place_operations():
    p = cv.Pipeline()
    x = p.input()
    plan = p.compile(p.clamp(p.add(p.scale(x, 2), -0.5)))
    data = np.linspace(-1, 2, 95, dtype=np.float32).reshape(5, 19)
    expected = np.clip(2 * data - 0.5, 0, 1)
    assert plan.run_into(data, data) is data
    np.testing.assert_array_equal(data, expected)
    special = np.array([[-np.inf, -0.0, np.nan, np.inf]])
    p.compile(p.clamp(x)).run_into(special, special.view())
    np.testing.assert_array_equal(special, [[0.0, -0.0, np.nan, 1.0]])
    assert np.signbit(special[0, 1])

    base = np.arange(31, dtype=np.float32)
    source = base[:-1].reshape(5, 6)
    with pytest.raises(ValueError):
        plan.run_into(base[1:].reshape(5, 6), source)
    with pytest.raises(ValueError):
        p.compile(p.sobel(x)).run_into(source, source)
    readonly = source.view()
    readonly.flags.writeable = False
    with pytest.raises(ValueError):
        plan.run_into(source, readonly)
    np.testing.assert_array_equal(base, np.arange(31))
    raw = np.arange(12, dtype=np.uint8).reshape(3, 4)
    with pytest.raises(ValueError):
        p.compile(p.greater(x, 1)).run_into(raw.view(np.bool_), raw)
    np.testing.assert_array_equal(raw, np.arange(12).reshape(3, 4))


def test_run_into_rejects_invalid_storage_before_writing():
    p = cv.Pipeline()
    plan = p.compile(p.invert(p.input()))
    src = np.ones((5, 7), dtype=np.float32)
    out = np.full_like(src, 7)
    readonly = out.view()
    readonly.flags.writeable = False
    unaligned = np.ndarray(src.shape, src.dtype, buffer=bytearray(src.nbytes + 1), offset=1)
    swapped = src.astype(src.dtype.newbyteorder("S"))
    forged = np.lib.stride_tricks.as_strided(out, shape=src.shape, strides=src.strides)
    for invalid in (src[:, ::-1], np.asfortranarray(src), unaligned, swapped, forged):
        with pytest.raises(ValueError):
            plan.run_into(out, invalid)
        with pytest.raises((TypeError, ValueError)):
            plan.run_into(invalid, src)
    for invalid in (readonly, out[:4], out.astype(np.float64), bytearray(out.nbytes)):
        with pytest.raises((TypeError, ValueError)):
            plan.run_into(invalid, src)
    np.testing.assert_array_equal(out, np.full_like(src, 7))


def test_run_into_cannot_skip_observable_effects_or_additional_outputs():
    p = cv.Pipeline()
    x = p.input()
    y = p.invert(x)
    simple, identity, pair = p.compile(y), p.compile(x), p.compile(y, y)
    seen = []
    p.call(seen.append, "ordered")
    ordered = p.compile(y)
    data = np.arange(12, dtype=np.uint8).reshape(3, 4)
    out = np.zeros_like(data)
    for plan in (identity, pair, ordered):
        with pytest.raises(ValueError):
            plan.run_into(out, data)
    for args in ((), (data, data)):
        with pytest.raises(ValueError):
            simple.run_into(out, *args)
    assert seen == [] and not out.any()
    np.testing.assert_array_equal(ordered.run(data), ~data)
    assert seen == ["ordered"]


@pytest.mark.parametrize("name, fn, options", [
    ("filters.gaussian", cv.filters.gaussian, {"sigma": 0.75}),
    ("filters.unsharp_mask", cv.filters.unsharp_mask, {"amount": 1.5, "radius": 0.75}),
    ("filters.butterworth", cv.filters.butterworth, {"cutoff_frequency_ratio": 0.15}),
    ("transform.rotate", cv.transform.rotate, {"angle": 15.0}),
    ("transform.resize", cv.transform.resize, {"output_shape": (13, 23)}),
])
def test_verified_options_dispatch_and_recheck_input_layout(name, fn, options):
    p = cv.Pipeline()
    plan = p.compile(p.call(fn, p.input(), **options))
    image = np.random.default_rng(82).integers(0, 256, (19, 21), dtype=np.uint8)
    for arg, dispatch in [(image, "adaptive"), (image[:, ::-1], "ordered"), (image, "adaptive")]:
        if name == "transform.rotate" and not arg.flags.c_contiguous:
            # The eager warp path rejects negative strides. Ordered execution
            # must preserve that error, not silently materialize a valid image.
            with pytest.raises(ValueError, match="warp: unsupported input") as eager:
                fn(arg, **options)
            with pytest.raises(ValueError) as planned:
                plan.run(arg)
            assert planned.value.args == eager.value.args
        else:
            np.testing.assert_array_equal(plan.run(arg), fn(arg, **options))
        assert _dispatch(plan, name) == dispatch


def test_live_literal_options_survive_graph_and_do_not_hide_cycles():
    p = cv.Pipeline()
    x = p.input()
    shape = [7, 11]
    footprint = np.ones((3, 3), np.uint8)
    resized = p.call(cv.transform.resize, x, shape)
    ranked = p.call(cv.filters.rank.mean, x, footprint=footprint)
    plan = p.compile(resized, ranked)
    del p
    image = np.random.default_rng(6).integers(0, 256, (17, 19), dtype=np.uint8)
    for target in ([7, 11], [8, 5]):
        shape[:] = target
        a, b = plan.run(image)
        np.testing.assert_array_equal(a, cv.transform.resize(image, shape))
        np.testing.assert_array_equal(b, cv.filters.rank.mean(image, footprint))
        assert _dispatch(plan, "filters.rank.mean") == _dispatch(plan, "transform.resize") == "adaptive"
        footprint[0] = 0
    shape.append(plan)
    ref = weakref.ref(plan)
    del plan, shape
    gc.collect()
    assert ref() is None


def test_dynamic_scalar_volume_and_factory_guards_keep_invalid_calls_ordered():
    p = cv.Pipeline()
    volume, sigma = p.input(), p.input()
    blur = p.compile(p.call(cv.filters.gaussian, volume, sigma=sigma))
    data = np.random.default_rng(17).integers(0, 256, (7, 9, 5), dtype=np.uint8)

    class Float(float):
        pass

    for value, route in [(0.5, "adaptive"), (1.25, "adaptive"), (1, "adaptive"), (Float(1.5), "ordered")]:
        np.testing.assert_array_equal(blur.run(data, value), cv.filters.gaussian(data, value))
        assert _dispatch(blur, "filters.gaussian") == route
    if cv.get_num_threads() > 1:
        assert "profiles=3" in blur.explain()
    with pytest.raises(ValueError, match="Sigma"):
        blur.run(data, -1.0)
    assert _dispatch(blur, "filters.gaussian") == "ordered"
    p = cv.Pipeline()
    disk = p.compile(p.call(cv.morphology.disk, p.input()))
    np.testing.assert_array_equal(disk.run(3), cv.morphology.disk(3))
    assert _dispatch(disk, "morphology.disk") == "adaptive"


def test_keyword_only_max_size_does_not_optimize_deprecated_positional_calls():
    fn = cv.morphology.remove_small_objects
    mask = np.array([[1, 0, 1], [0, 0, 1]], dtype=bool)
    p = cv.Pipeline()
    modern = p.compile(p.call(fn, p.input(), max_size=p.constant(1)))
    np.testing.assert_array_equal(modern.run(mask), [[0, 0, 1], [0, 0, 1]])
    assert _dispatch(modern, "morphology.remove_small_objects") == "adaptive"
    q = cv.Pipeline()
    legacy = q.compile(q.call(fn, q.input(), 1))
    with pytest.warns(FutureWarning, match="min_size") as emitted:
        np.testing.assert_array_equal(legacy.run(mask), mask)
    assert len(emitted) == 1
    assert _dispatch(legacy, "morphology.remove_small_objects") == "ordered"


def test_rank_mask_and_positional_out_with_identical_metadata_use_different_routes():
    mean = cv.filters.rank.mean
    fp = np.ones((3, 3), np.uint8)
    p = cv.Pipeline()
    masked = p.compile(p.call(mean, p.input(), fp, mask=p.input()))
    q = cv.Pipeline()
    writing = q.compile(q.call(mean, q.input(), fp, q.input()))
    image = np.random.default_rng(20).integers(0, 256, (9, 11), dtype=np.uint8)
    argument = np.ones_like(image)
    argument[::2, ::2] = 0
    before = argument.copy()
    np.testing.assert_array_equal(masked.run(image, argument), mean(image, fp, mask=before))
    np.testing.assert_array_equal(argument, before)
    assert _dispatch(masked, "filters.rank.mean") == "adaptive"
    result = writing.run(image, argument)
    assert np.shares_memory(result, argument)
    np.testing.assert_array_equal(argument, mean(image, fp))
    assert _dispatch(writing, "filters.rank.mean") == "ordered"


def test_writability_guard_rechecks_the_same_array():
    p = cv.Pipeline()
    fn = cv.segmentation.inverse_gaussian_gradient
    plan = p.compile(p.call(fn, p.input()))
    image = np.ones((11, 13), dtype=np.float32)
    np.testing.assert_array_equal(plan.run(image), fn(image))
    assert _dispatch(plan, "segmentation.inverse_gaussian_gradient") == "adaptive"
    image.flags.writeable = False
    with pytest.raises(ValueError, match="writable"):
        plan.run(image)
    assert _dispatch(plan, "segmentation.inverse_gaussian_gradient") == "ordered"


def test_unsupported_options_still_execute_registered_catalog_calls():
    p = cv.Pipeline()
    x = p.input()
    resized = p.call(cv.transform.resize, x, (7, 5), anti_aliasing=False)
    filtered = p.call(cv.filters.butterworth, x, 0.15, high_pass=False)
    plan = p.compile(resized, filtered)
    image = np.random.default_rng(17).integers(0, 256, (13, 17), dtype=np.uint8)
    a, b = plan.run(image)
    np.testing.assert_array_equal(a, cv.transform.resize(image, (7, 5), anti_aliasing=False))
    np.testing.assert_array_equal(b, cv.filters.butterworth(image, 0.15, high_pass=False))
    assert _dispatch(plan, "transform.resize") == _dispatch(plan, "filters.butterworth") == "ordered"


def test_hardware_and_persistent_tuning_round_trip_in_isolated_process(tmp_path):
    profile = json.loads(cv.hardware_report())
    assert profile["logical_cores"] >= profile["physical_cores"] >= 1
    assert profile["bandwidth_gbps"] > 0 and profile["vector_gops"] > 0
    # Do not replace the test runner's process-wide tuning store or worker cap.
    script = '''
from pathlib import Path
import sys
import numpy as np
import slimcv as cv

cv.set_num_threads(1)
cv.set_tuning_path("")
empty = cv.export_tuning()
p = cv.Pipeline()
plan = p.compile(p.invert(p.sobel(p.invert(p.input()))))
image = np.linspace(0, 1, 256 * 256).reshape(256, 256)
out = np.empty_like(image)
for _ in range(16):
    plan.run_into(out, image)
np.testing.assert_array_equal(out, 1 - cv.filters.sobel(1 - image))
learned = cv.export_tuning()
assert learned != empty
path = Path(sys.argv[1]) / "profiles.dat"
cv.set_tuning_path(path)
cv.import_tuning(learned)
try:
    cv.import_tuning("invalid snapshot")
except ValueError:
    pass
else:
    raise AssertionError("malformed tuning import accepted")
assert cv.export_tuning() == learned
cv.flush_tuning()
assert path.stat().st_size > 0
cv.set_tuning_path("")
assert cv.export_tuning() == empty
cv.set_tuning_path(path)
assert "persistent=yes" in cv.tuning_report()
assert cv.export_tuning() == learned
'''
    env = dict(os.environ, SLIMCV_PIPELINE_BACKEND="cpu")
    env.pop("SLIMCV_TUNING_PATH", None)
    subprocess.run([sys.executable, "-c", script, str(tmp_path)], check=True, env=env)
