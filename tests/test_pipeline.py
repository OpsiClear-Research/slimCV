import gc
import json
import operator
from pathlib import Path
import weakref

import numpy as np
import pytest

import slimcv as cv


def test_generic_calls_preserve_public_api_options_and_use_live_pure_nodes():
    p = cv.Pipeline()
    image, sigma = p.input(), p.input()
    blurred = p.call(cv.filters.gaussian, image, sigma=sigma, mode="reflect", preserve_range=True)
    integral = p.pure(cv.transform.integral_image, blurred)
    error = p.pure(cv.metrics.mean_squared_error, image, blurred)
    plan = p.compile(blurred, integral, error)
    assert isinstance(image, cv.Node) and isinstance(plan, cv.Plan)
    previous = cv.get_num_threads()
    try:
        if cv._core.has_openmp:
            cv.set_num_threads(2)
        for shape, s in [((7, 11), 0.75), ((19, 9), 1.25)]:
            data = np.arange(np.prod(shape), dtype=np.uint8).reshape(shape)
            expected = cv.filters.gaussian(data, sigma=s, mode="reflect", preserve_range=True)
            result, summed, mse = plan.run(data, s)
            np.testing.assert_array_equal(result, expected)
            np.testing.assert_array_equal(summed, cv.transform.integral_image(expected))
            assert mse == cv.metrics.mean_squared_error(data, expected)
        if cv._core.has_openmp:
            assert "worker_budget" in plan.explain()
    finally:
        cv.set_num_threads(previous)


def _catalog_step(plan, name):
    return next(line for line in plan.explain().splitlines() if f'catalog "{name}"' in line)


def test_ordinary_native_calls_adapt_by_shape_and_dtype_without_changing_thread_count():
    p = cv.Pipeline()
    x = p.input()
    plan = p.compile(p.call(cv.filters.prewitt, x), p.call(cv.morphology.erosion, x))
    for name in ("filters.prewitt", "morphology.erosion"):
        assert "eligible=yes dispatch=pending" in _catalog_step(plan, name)

    previous = cv.get_num_threads()
    workers = 2 if cv._core.has_openmp else 1
    rng = np.random.default_rng(82)
    try:
        cv.set_num_threads(workers)
        for rows, dtype in [(11, np.uint8), (19, np.uint8), (19, np.float32), (19, np.float64)]:
            data = rng.integers(0, 256, (rows, 23), dtype=np.uint8).astype(dtype, copy=False)
            expected = cv.filters.prewitt(data), cv.morphology.erosion(data)
            for _ in range(2):
                edge, eroded = plan.run(data)
                np.testing.assert_array_equal(edge, expected[0])
                np.testing.assert_array_equal(eroded, expected[1])
                assert cv.get_num_threads() == workers
            assert "dispatch=adaptive" in _catalog_step(plan, "filters.prewitt")
            route = "adaptive" if dtype == np.uint8 else "ordered"
            assert f"dispatch={route}" in _catalog_step(plan, "morphology.erosion")
        if workers > 1:
            assert "profiles=4" in _catalog_step(plan, "filters.prewitt")
            assert "profiles=2" in _catalog_step(plan, "morphology.erosion")
            report = plan.explain()
            assert "worker_budget" in report and "[2 samples=1 " in report and "[1 samples=1 " in report
    finally:
        cv.set_num_threads(previous)


def test_catalog_fallback_preserves_eager_conversion_and_storage_errors():
    p = cv.Pipeline()
    plan = p.compile(p.call(cv.filters.prewitt, p.input()))
    data = np.arange(48, dtype=np.uint8).reshape(6, 8).copy()

    class Subclass(np.ndarray):
        pass

    derived = Subclass(data.shape, dtype=data.dtype)
    derived[:] = data
    tagged = np.empty(data.shape, dtype=np.dtype(np.uint8, metadata={"tag": 1}))
    tagged[:] = data
    unaligned = data.astype(np.float32)
    unaligned.setflags(align=False)
    for value in (data.view(), data[::-1], np.asfortranarray(data), derived, tagged, unaligned,
                  data.astype(np.uint16), data.astype(np.dtype(np.float32).newbyteorder("S"))):
        np.testing.assert_array_equal(plan.run(value), cv.filters.prewitt(value))
        assert "dispatch=ordered" in plan.explain()

    conversions = []

    class ArrayLike:
        def __array__(self, dtype=None, copy=None):
            conversions.append(self)
            return data

    source = ArrayLike()
    np.testing.assert_array_equal(plan.run(source), cv.filters.prewitt(data))
    assert conversions == [source]
    bad = np.lib.stride_tricks.as_strided(data, shape=(9, 8), strides=data.strides)
    with pytest.raises(ValueError):
        plan.run(bad)
    assert "profiles=0" in plan.explain()
    np.testing.assert_array_equal(plan.run(data), cv.filters.prewitt(data))
    assert "dispatch=adaptive" in plan.explain()


def test_unary_catalog_reentry_preserves_the_outer_input_and_output_selection():
    p = cv.Pipeline()
    x = p.input()
    edge = p.call(cv.filters.prewitt, x)
    plan = p.compile(edge)
    outer = np.arange(48, dtype=np.uint8).reshape(6, 8).copy()
    inner = np.ones((3, 7), dtype=np.uint8)
    nested = []

    class ArrayLike:
        def __array__(self, dtype=None, copy=None):
            nested.append(plan.run(inner))
            return outer

    source = ArrayLike()
    expected = cv.filters.prewitt(outer)
    np.testing.assert_array_equal(plan.run(source), expected)
    assert p.compile(x).run(source) is source  # edge is used only for its effect
    first, second = p.compile(edge, edge).run(source)
    assert first is second
    np.testing.assert_array_equal(first, expected)
    assert len(nested) == 3
    expected_inner = cv.filters.prewitt(inner)
    for result in nested:
        np.testing.assert_array_equal(result, expected_inner)


def test_unused_catalog_pair_keeps_error_order_and_recovers():
    p = cv.Pipeline()
    left, right = p.input(), p.input()
    events = []
    p.call(events.append, "before")
    p.call(cv.metrics.mean_squared_error, left, right)
    p.call(events.append, "after")
    plan = p.compile(left)
    data = np.ones((4, 7), dtype=np.uint8)
    with pytest.raises(ValueError, match="same dimensions"):
        plan.run(data, np.ones((7, 4), dtype=data.dtype))
    assert events == ["before"]
    assert plan.run(data, data.astype(np.float32)) is data
    assert "dispatch=ordered" in _catalog_step(plan, "metrics.mean_squared_error")
    assert plan.run(data, data.copy()) is data
    assert "dispatch=adaptive" in _catalog_step(plan, "metrics.mean_squared_error")
    assert events == ["before", "before", "after", "before", "after"]


def test_catalog_distinguishes_rgb_and_mask_inputs():
    p = cv.Pipeline()
    rgb, mask = p.input(), p.input()
    plan = p.compile(p.call(cv.color.rgb2gray, rgb), p.call(cv.morphology.remove_small_objects, mask))
    image = np.random.default_rng(17).integers(0, 256, (10, 11, 3), dtype=np.uint8)
    binary = image[..., 0] > 10
    for a, b, route in [(image, binary, "adaptive"), (image.astype(np.float32), image[..., 1].copy(), "ordered")]:
        gray, cleaned = plan.run(a, b)
        np.testing.assert_array_equal(gray, cv.color.rgb2gray(a))
        np.testing.assert_array_equal(cleaned, cv.morphology.remove_small_objects(b))
        assert plan.explain().count(f"dispatch={route}") == 2


def test_catalog_preserves_mutation_out_and_nondefault_argument_layouts():
    p = cv.Pipeline()
    x, dst = p.input(), p.input()
    data = np.full((4, 7), 9, dtype=np.uint8)
    original = data.copy()
    p.call(cv.draw.set_color, x, ([1], [2]), 0)
    eroded = p.call(cv.morphology.erosion, x, out=dst)
    constant = p.call(cv.morphology.erosion, original)
    nested = p.call(cv.morphology.erosion, [x])
    plan = p.compile(eroded, constant, nested)
    target = np.empty_like(data)
    result, unchanged, volume = plan.run(data, target)
    assert data[1, 2] == 0 and result is target
    np.testing.assert_array_equal(result, cv.morphology.erosion(data))
    np.testing.assert_array_equal(unchanged, cv.morphology.erosion(original))
    np.testing.assert_array_equal(volume, cv.morphology.erosion([data]))
    assert plan.explain().count("eligible=no dispatch=ordered") == 4

    p.call(cv.filters.prewitt, x, not_an_option=True)
    with pytest.raises(TypeError):
        p.compile(x).run(data, target)


def test_catalog_trusts_captured_identity_not_names_or_dynamic_callables(monkeypatch):
    original = cv.filters.prewitt
    calls = []

    def prewitt(value):
        calls.append("patched")
        return value

    prewitt.__module__ = original.__module__
    prewitt.__qualname__ = original.__qualname__
    monkeypatch.setattr(cv.filters, "prewitt", prewitt)

    class Unverified:
        __hash__ = None

        @property
        def __name__(self):
            raise AssertionError("must not inspect a user descriptor")

        def __call__(self, value):
            calls.append("object")
            return value

    p = cv.Pipeline()
    x, dynamic = p.input(), p.input()
    p.call(cv.filters.prewitt, x)
    p.call(Unverified(), x)
    plan = p.compile(p.call(dynamic, x))
    data = np.ones((5, 6), dtype=np.uint8)
    np.testing.assert_array_equal(plan.run(data, original), original(data))
    assert calls == ["patched", "object"]
    assert "catalog " not in plan.explain() and "worker_budget" not in plan.explain()

    trusted = cv.Pipeline()
    saved = trusted.compile(trusted.call(original, trusted.input()))
    np.testing.assert_array_equal(saved.run(data), original(data))
    assert "dispatch=adaptive" in _catalog_step(saved, "filters.prewitt")


def test_registry_callables_and_constructors_can_be_pruned_without_invocation():
    spec = json.loads((Path(__file__).parents[1] / "spec" / "api.json").read_text(encoding="utf-8"))
    p = cv.Pipeline()
    x = p.input()
    effects = []
    p.call(effects.append, "before")
    for entry in spec["entries"]:
        target = operator.attrgetter(entry["api"])(cv)
        # This keyword isn't a valid argument for the reference APIs. Dead calls
        # must neither invoke their targets nor try to bind their signatures.
        p.pure(target, unused_pipeline_argument=x)
    p.call(effects.append, x)
    plan = p.compile(p.call(operator.mul, x, 3))
    assert plan.run(7) == 21
    assert effects == ["before", 7]
    assert f"pruned={len(spec['entries'])} " in plan.explain()


def test_graph_constructor_unbound_methods_and_callable_result():
    p = cv.Pipeline()
    weight, coords = p.input(), p.input()
    graph = p.call(cv.graph.RAG, note="network")
    p.call(cv.graph.RAG.add_edge, graph, 1, 2, weight=weight)
    edge = p.call(cv.graph.RAG.get_edge_data, graph, 1, 2)
    transform = p.call(cv.transform.AffineTransform, translation=(weight, 3.0))
    moved = p.call(transform, coords)
    plan = p.compile(graph, edge, moved)
    points = np.array([[0., 1.], [2., 3.]])
    first, attrs, actual = plan.run(4, points)
    assert first.graph == {"note": "network"}
    assert attrs == {"weight": 4} and first.number_of_edges() == 1
    np.testing.assert_array_equal(actual, points + [4, 3])
    second, changed, _ = plan.run(9, points)
    assert second is not first and changed == {"weight": 9} and attrs == {"weight": 4}


def test_nested_arguments_aliases_constants_and_duplicate_outputs():
    p = cv.Pipeline()
    x, key = p.input(), p.input()
    nested = [{key: (x, [x])}]
    received = []

    def record(value, *, fn, options, sink):
        assert value is fn and sink is received
        sink.append((value, options))
        return value[0]["a"][0]

    out = p.call(record, nested, fn=nested, options={"flags": frozenset({key})}, sink=received)
    first_two = p.call(operator.getitem, x, slice(None, 2))
    plan = p.compile(out, out, first_two)
    nested.clear()
    for item in ([1, 2, 3], [9, 8, 7]):
        left, right, portion = plan.run(item, "a")
        assert left is right is item and portion == item[:2]
        value, options = received[-1]
        assert value[0]["a"][1][0] is item and options == {"flags": frozenset({"a"})}
    assert received[0][0] is not received[1][0]


def test_variants_evaluate_once_per_run_and_profile_by_shape_and_dtype():
    invoked = []

    def first(data, *, offset):
        invoked.append("first")
        return data + offset

    def second(data, *, offset):
        invoked.append("second")
        return np.add(offset, data)

    p = cv.Pipeline()
    x, delta = p.input(), p.input()
    plan = p.compile(p.variants([first, second], x, offset=delta))
    for n, dtype in [(5, np.float32), (7, np.float32), (7, np.float64)]:
        data = np.arange(n, dtype=dtype)
        for i in range(2):
            np.testing.assert_array_equal(plan.run(data, i), data + i)
        assert set(invoked[-2:]) == {"first", "second"}
    assert len(invoked) == 6
    assert "profiles=3" in plan.explain()


def test_plan_lifetime_snapshots_and_callback_cycles():
    p = cv.Pipeline()
    data = np.arange(6)
    ref = weakref.ref(data)
    output = p.call(operator.getitem, data, 2)
    plan = p.compile(output)
    p.call(operator.truediv, 1, 0)
    del p, data
    assert plan.run() == 2
    del plan
    gc.collect()
    assert ref() is None

    def make_cycle():
        builder = cv.Pipeline()

        def callback():
            return builder, compiled

        builder.call(cv.filters.prewitt, callback)
        compiled = builder.compile(builder.call(callback))
        return weakref.ref(callback)

    callback_ref = make_cycle()
    gc.collect()
    assert callback_ref() is None


def test_foreign_nodes_invalid_arguments_and_failure_recovery():
    p = cv.Pipeline()
    x = p.input()
    foreign = cv.Pipeline().input()
    with pytest.raises(ValueError, match="pipeline"):
        p.call(dict, data=[{"from": (foreign,)}])
    with pytest.raises(ValueError, match="pipeline"):
        p.compile(foreign)
    with pytest.raises(ValueError, match="pipeline"):
        p.sobel(foreign)
    with pytest.raises(TypeError):
        p.call(7, x)
    with pytest.raises(TypeError):
        p.variants([sum, None], x)
    with pytest.raises(ValueError):
        p.variants([sum], x)
    with pytest.raises(ValueError, match="output"):
        p.compile()
    with pytest.raises(TypeError):
        p.compile(4)
    cycle = [x]
    cycle.append(cycle)
    with pytest.raises(ValueError, match="cyclic"):
        p.call(list, cycle)
    events = []
    p.call(events.append, "start")
    result = p.call(operator.getitem, x, "value")
    p.call(events.append, result)
    plan = p.compile(result)
    with pytest.raises(ValueError, match="input"):
        plan.run()
    with pytest.raises(KeyError, match="value"):
        plan.run({})
    assert plan.run({"value": None}) is None
    assert events == ["start", "start", None]


def test_run_checks_receiver_and_preserves_positional_call_contract():
    class Impostor:
        @property
        def __class__(self):
            raise AssertionError("must check the actual receiver type")

    p = cv.Pipeline()
    plan = p.compile(p.invert(p.input()))
    data = np.arange(32, dtype=np.uint8)
    with pytest.raises(TypeError):
        cv.Plan.run(Impostor(), data)
    with pytest.raises(TypeError):
        plan.run(data, extra=True)
    with pytest.raises(ValueError, match="input"):
        plan.run(data, data)
    np.testing.assert_array_equal(cv.Plan.run(plan, data), ~data)

    p = cv.Pipeline()
    values = tuple(range(32))
    plan = p.compile(*(p.input() for _ in values))
    assert plan.run(*values) == values


def test_single_image_run_preserves_native_validation_error():
    p = cv.Pipeline()
    plan = p.compile(p.gaussian(p.input(), sigma=-1.0))
    with pytest.raises(ValueError, match="sigma"):
        plan.run(np.arange(32, dtype=np.float32))


def test_image_pipeline_matches_separate_steps_across_input_shapes():
    p = cv.Pipeline()
    x = p.input()
    gray = p.rgb2gray(x)
    blur = p.gaussian(gray, sigma=1.125, mode="reflect", truncate=3)
    edges = p.sobel(blur)
    mask = p.greater(edges, threshold=0.04)
    output = p.invert(mask)
    fused = p.compile(output)
    separate = p.compile(gray, blur, edges, mask, output)
    assert "chain length=5" in fused.explain()
    rng = np.random.default_rng(42)
    for h, w, dtype in [(4, 7, np.uint8), (131, 159, np.float32), (23, 29, np.float64)]:
        rgb = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        if dtype != np.uint8:
            rgb = (rgb.astype(dtype) / 255)[:, ::-1]
        actual = fused.run(rgb)
        y, smooth, gradient, binary, expected = separate.run(rgb)
        direct = cv._core.rgb2gray(np.ascontiguousarray(rgb))
        np.testing.assert_array_equal(y, direct)
        np.testing.assert_array_equal(smooth, cv._core.gaussian(direct, 1.125, mode="reflect", truncate=3))
        np.testing.assert_array_equal(binary, gradient > 0.04)
        np.testing.assert_array_equal(expected, ~binary)
        np.testing.assert_array_equal(actual, expected)
        assert actual.dtype == np.bool_ and actual.shape == (h, w)


def test_image_storage_views_eager_consumers_and_no_clobber():
    p = cv.Pipeline()
    x = p.input()
    inverted = p.invert(x)
    mean = p.call(cv.filters.threshold_mean, inverted)
    plan = p.compile(inverted, mean)
    data = np.linspace(0, 1, 48, dtype=np.float32).reshape(6, 8)
    unaligned = np.ndarray(data.shape, data.dtype, buffer=bytearray(data.nbytes + 1), offset=1)
    unaligned[:] = data
    data.flags.writeable = False
    for view in [data, data.T, data[::2, ::-1], data.astype(">f4"), unaligned]:
        actual, measured = plan.run(view)
        # A transpose preserves Fortran order under subtraction. Match the
        # native output's C-order reduction, including float32 rounding.
        expected = np.subtract(1, view, order="C")
        assert actual.flags.writeable and actual.flags.c_contiguous
        assert not np.shares_memory(view, actual)
        assert measured == cv.filters.threshold_mean(expected)
        again, _ = plan.run(np.ones_like(view))
        again.fill(5)
        np.testing.assert_array_equal(actual, expected)


def test_effect_barrier_between_image_operations():
    p = cv.Pipeline()
    x = p.input()
    inverted = p.invert(x)
    p.call(np.ndarray.fill, x, 0)
    plan = p.compile(p.invert(inverted))
    data = np.arange(12, dtype=np.uint8).reshape(3, 4)
    before = data.copy()
    np.testing.assert_array_equal(plan.run(data), before)
    assert not data.any()


def test_image_rejects_invalid_layout_before_conversion():
    p = cv.Pipeline()
    x = p.input()
    with pytest.raises(ValueError, match="mode"):
        p.gaussian(x, mode="unsupported")
    plan = p.compile(p.sobel(x))
    with pytest.raises(TypeError, match="dtype"):
        plan.run(np.ones((3, 4), np.int16))
    for shape in ((), (0,), (0, 3), (3, 4, 0), (2, 0, 3, 4), (2, 3, 4, 5, 3)):
        with pytest.raises(ValueError):
            plan.run(np.empty(shape))
    bad = np.lib.stride_tricks.as_strided(np.arange(4., dtype=np.float32), shape=(5, 3), strides=(16, 4))
    with pytest.raises(ValueError):
        plan.run(bad)
