import json
import operator
from pathlib import Path
import re

import numpy as np
import pytest

import slimcv as cv


def test_all_public_calls_are_identified_even_when_their_results_are_unused():
    spec = json.loads((Path(__file__).parents[1] / "spec" / "api.json").read_text(encoding="utf-8"))
    targets = {e["api"]: operator.attrgetter(e["api"])(cv) for e in spec["entries"]}
    p = cv.Pipeline()
    source = p.input()
    for target in targets.values():
        # Capture only: some of these calls require more arguments or perform I/O.
        p.call(target, source)
    explanation = p.compile(source).explain()
    calls = re.findall(r'^#\d+ catalog "([^"]+)" effect=(\S+)', explanation, re.MULTILINE)
    for entry, (name, effect) in zip(spec["entries"], calls, strict=True):
        # Nested rank exports, for example, can share a single callable.
        assert targets[name] is targets[entry["api"]], entry["api"]
        if entry["kind"] == "class":
            assert effect == "constructor"


@pytest.mark.parametrize("operation", [
    cv.exposure.equalize_adapthist,
    cv.feature.canny,
    cv.filters.rank.generic.median,
    cv.measure.block_reduce,
    cv.segmentation.expand_labels,
    cv.transform.integral_image,
    cv.util.img_as_float32,
])
def test_default_image_calls_match_eager_results(operation):
    p = cv.Pipeline()
    plan = p.compile(p.call(operation, p.input()))
    image = np.random.default_rng(73).integers(0, 9, (19, 27), dtype=np.uint8)
    expected = operation(image)
    actual = plan.run(image)
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)
    assert "dispatch=adaptive" in plan.explain()


def test_pixel_graph_preserves_csr_and_rechecks_boolean_node_selection():
    p = cv.Pipeline()
    plan = p.compile(p.call(cv.graph.pixel_graph, p.input()))
    data = np.array([[0, 4, 0], [1, 4, 2], [6, 0, 8]], dtype=np.uint8)
    for image, route in [(data, "adaptive"), (data != 0, "ordered")]:
        graph, nodes = plan.run(image)
        expected, expected_nodes = cv.graph.pixel_graph(image)
        np.testing.assert_array_equal(nodes, expected_nodes)
        assert graph.shape == expected.shape
        for field in ("data", "indices", "indptr"):
            np.testing.assert_array_equal(getattr(graph, field), getattr(expected, field))
        assert f"dispatch={route}" in plan.explain()


def test_match_histograms_different_reference_size_still_uses_eager_semantics():
    p = cv.Pipeline()
    plan = p.compile(p.call(cv.exposure.match_histograms, p.input(), p.input()))
    rng = np.random.default_rng(123)
    image = rng.integers(0, 256, (17, 19), dtype=np.uint8)
    for shape, route in [((7, 11), "ordered"), (image.shape, "adaptive")]:
        reference = rng.integers(0, 256, shape, dtype=np.uint8)
        np.testing.assert_array_equal(plan.run(image, reference), cv.exposure.match_histograms(image, reference))
        assert f"dispatch={route}" in plan.explain()


@pytest.mark.skipif(not cv._core.has_openmp, reason="requires competing worker budgets")
def test_volume_catalog_compares_warm_teams_and_persists_the_winner():
    p = cv.Pipeline()
    blur = p.call(cv.filters.gaussian, p.input())
    plan = p.compile(blur)
    volume = np.random.default_rng(38).random((16, 128, 128), dtype=np.float32)
    previous = cv.get_num_threads()
    try:
        cv.set_num_threads(4)
        expected = cv.filters.gaussian(volume)
        # Full, serial, half and possibly a distinct model budget. Don't
        # assume a particular winner, initial hint or relative runtime.
        for count in range(1, 17):
            np.testing.assert_array_equal(plan.run(volume), expected)
            report = plan.explain()
            selected, following = re.search(r"worker_budget selected=(\d+) next=(\d+)", report).groups()
            samples = dict(re.findall(r"\[(\d+) samples=(\d+) ", report))
            assert sum(map(int, samples.values())) == count
            warm = dict(re.findall(r"\[(\d+) [^]]*warm_median_ns=([^]]+)\]", report))
            if samples[selected] == "1":
                assert selected not in warm
            if selected not in warm:
                assert following == selected
            if warm.keys() == samples.keys():
                break
        assert {"1", "2", "4"} <= warm.keys() == samples.keys()
        assert float(warm[following]) == min(map(float, warm.values()))

        restored = p.compile(blur)
        np.testing.assert_array_equal(restored.run(volume), expected)
        report = restored.explain()
        assert f"worker_budget selected={following} " in report
        assert f"learned_workers={following}" in report
    finally:
        cv.set_num_threads(previous)


def test_threshold_mean_rechecks_byte_owners_and_preserves_parallel_profiles():
    p = cv.Pipeline()
    plan = p.compile(p.call(cv.filters.threshold_mean, p.input()))
    image = np.full((1, 3, 7, 13), 255, dtype=np.uint8)
    image.flat[-1] = 11  # A nonuniform tail and a sum above 65535.
    image.flags.writeable = False
    mask = np.empty(4, dtype=bool)
    mask.view(np.uint8)[:] = [0, 1, 2, 255]
    unaligned = image.copy()
    unaligned.setflags(align=False)
    tagged = np.full(17, 42, dtype=np.dtype(np.uint8, metadata={"tag": 1}))

    class Subclass(np.ndarray):
        pass

    derived = Subclass((3, 9), dtype=np.uint8)
    derived.fill(19)
    previous = cv.get_num_threads()
    try:
        cv.set_num_threads(1)
        for value, route in [(image, "adaptive"), (image.view(), "ordered"), (unaligned, "ordered"),
                             (np.asfortranarray(image), "ordered"), (derived, "ordered"),
                             (mask, "ordered"), (tagged, "ordered"), (np.array(7, np.uint8), "ordered"),
                             (np.ones((1,) * 5, np.uint8), "ordered"), (np.arange(8, dtype=np.uint8), "adaptive")]:
            result = plan.run(value)
            expected = cv.filters.threshold_mean(value) if value is derived else np.mean(value)
            assert type(result) is type(expected) and result == expected
            assert f"dispatch={route}" in plan.explain()

        owner = np.full(4097, 255, np.uint8)
        for tail in (1, 254):
            owner[-1] = tail
            assert plan.run(owner) == np.mean(owner)
            assert "dispatch=adaptive" in plan.explain()
        bad = np.lib.stride_tricks.as_strided(owner, shape=owner.shape, strides=owner.strides)
        with pytest.raises(ValueError):
            plan.run(bad)
        assert "dispatch=ordered" in plan.explain()
        with np.errstate(invalid="ignore"), pytest.warns(RuntimeWarning, match="Mean of empty slice"):
            assert np.isnan(plan.run(np.empty((2, 0), np.uint8)))
        assert "dispatch=ordered" in plan.explain()
        assert "profiles=0" in plan.explain()
        if cv._core.has_openmp:
            cv.set_num_threads(2)
            for value in (image, image.copy()):
                assert plan.run(value) == np.mean(value)
            assert "profiles=2" in plan.explain()
    finally:
        cv.set_num_threads(previous)


def test_float_pixels_are_eligible_but_float_reductions_keep_eager_order():
    p = cv.Pipeline()
    source = p.input()
    expanded = p.call(cv.color.gray2rgb, source)
    mean = p.call(cv.filters.threshold_mean, source)
    plan = p.compile(expanded, mean)
    rng = np.random.default_rng(271)
    previous = cv.get_num_threads()
    try:
        if cv._core.has_openmp:
            cv.set_num_threads(2)
        for dtype in (np.float32, np.float64):
            image = rng.random((513, 515), dtype=dtype)
            expected = cv.filters.threshold_mean(image)
            for _ in range(2):
                rgb, value = plan.run(image)
                np.testing.assert_array_equal(rgb, cv.color.gray2rgb(image))
                assert type(value) is type(expected) and value == expected
            assert re.findall(r"dispatch=(\w+)", plan.explain()) == ["adaptive", "ordered"]
    finally:
        cv.set_num_threads(previous)


def test_warnings_aliases_and_value_dependent_results_remain_ordered():
    p = cv.Pipeline()
    source = p.input()
    p.call(cv.morphology.binary_erosion, source)  # Unused, but still warns exactly once.
    alias = p.call(cv.util.img_as_ubyte, source)
    histogram = p.call(cv.exposure.histogram, source)
    threshold = p.call(cv.filters.threshold_otsu, source)
    plan = p.compile(alias, histogram, threshold)
    image = np.zeros((11, 17), dtype=np.uint8)
    for high in (0, 123):
        image[::2] = high
        with pytest.warns(FutureWarning, match="binary_erosion") as emitted:
            same, (counts, centers), value = plan.run(image)
        assert len(emitted) == 1
        assert same is image
        expected_counts, expected_centers = cv.exposure.histogram(image)
        np.testing.assert_array_equal(counts, expected_counts)
        np.testing.assert_array_equal(centers, expected_centers)
        expected = cv.filters.threshold_otsu(image)
        assert type(value) is type(expected) and value == expected
        assert re.findall(r"dispatch=(\w+)", plan.explain()) == ["ordered"] * 4
