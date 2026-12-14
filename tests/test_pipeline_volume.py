"""Exact CPU parity and buffer ownership for standalone 3D Gaussian plans."""

from functools import partial

import numpy as np
import pytest

import slimcv as cv


@pytest.fixture(autouse=True)
def cpu_workers(monkeypatch):
    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "cpu")
    previous = cv.get_num_threads()
    try:
        cv.set_num_threads(3 if cv._core.has_openmp else 1)
        yield
    finally:
        cv.set_num_threads(previous)


def _gaussian(route, **options):
    # The public and native APIs construct their weights differently.
    p = cv.Pipeline()
    x = p.input()
    if route == "call":
        node = p.call(cv.filters.gaussian, x, **options)
        eager = cv.filters.gaussian
    else:
        node = p.gaussian(x, **options)
        eager = cv._core.gaussian
    return p.compile(node), partial(eager, **options)


@pytest.mark.parametrize("route", ["call", "direct"])
@pytest.mark.parametrize("dtype, options", [
    (np.float32, {}),
    (np.float64, {"sigma": 1.625, "truncate": 3.0, "mode": "reflect"}),
])
def test_wide_odd_planes_across_worker_caps(route, dtype, options):
    # Wide enough for multiple strips, with both edges inside the depth radius.
    image = np.random.default_rng(87).standard_normal((3, 301, 521), dtype=dtype)
    image.flags.writeable = False
    plan, eager = _gaussian(route, **options)
    expected = eager(image)
    np.testing.assert_array_equal(plan.run(image), expected, strict=True)
    if cv.get_num_threads() > 1:
        cv.set_num_threads(1)
        np.testing.assert_array_equal(plan.run(image), expected, strict=True)


@pytest.mark.parametrize("route", ["call", "direct"])
def test_volume_plan_reuses_geometry_not_pixels_or_outputs(route):
    plan, eager = _gaussian(route, sigma=2.25, mode="reflect")
    image = np.random.default_rng(91).standard_normal((17, 31, 53), dtype=np.float32)
    original = image.copy()
    expected = eager(original)
    first = plan.run(image)
    np.testing.assert_array_equal(image, original, strict=True)
    assert not np.shares_memory(first, image)

    # Reuse the same allocation, first with new values, then different axis
    # strides (including equal flattened height/width and each singleton axis).
    image[::2, 1::3, ::5] *= -7
    for shape in (image.shape, (31, 17, 53), (1, 527, 53), (527, 1, 53), (527, 53, 1)):
        volume = image.reshape(shape)
        reference = eager(volume)
        result = plan.run(volume)
        np.testing.assert_array_equal(result, reference, strict=True)
        assert not np.shares_memory(first, result)
    np.testing.assert_array_equal(first, expected, strict=True)


@pytest.mark.parametrize("mode", ["wrap", "constant"])
def test_catalog_volume_live_weights_and_repeated_borders(mode):
    p = cv.Pipeline()
    x, sigma = p.input(), p.input()
    plan = p.compile(p.call(cv.filters.gaussian, x, sigma, mode=mode, cval=-0.123456789))
    image = np.random.default_rng(14).standard_normal((3, 7, 1301))
    # The first two scales have equal radii but different weights. The last
    # reaches beyond both ends of the first two axes.
    for scale in (1.0, 1.0625, 2.25):
        expected = cv.filters.gaussian(image, scale, mode=mode, cval=-0.123456789)
        np.testing.assert_array_equal(plan.run(image, scale), expected, strict=True)
