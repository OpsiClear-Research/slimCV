import re

import numpy as np
import pytest

import slimcv as cv


def _resources(plan):
    report = plan.explain()
    match = re.search(r"resources hits=(\d+) misses=(\d+) retained_bytes=(\d+)", report)
    assert match, report
    return tuple(map(int, match.groups()))


def _exact(actual, expected):
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape and actual.strides == expected.strides
    assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize("order,dtype", [(0, np.uint16), (1, np.float32), (3, np.float64), (5, np.float32)])
def test_resize_hits_use_current_pixels_and_constant_border(order, dtype):
    p = cv.Pipeline()
    source, fill = p.input(), p.input()
    shape = (9, 13)
    options = dict(order=order, mode="constant", clip=False, anti_aliasing=False)
    plan = p.compile(p.call(cv.transform.resize, source, shape, cval=fill, **options))
    image = np.arange(35, dtype=dtype).reshape(5, 7)
    expected = cv.transform.resize(image, shape, cval=-3.25, **options)
    first = plan.run(image, -3.25)
    _exact(first, expected)
    hits, misses, retained = _resources(plan)
    assert (hits, misses) == (0, 1) and retained > 0

    image[:] = 79 - image
    for value in (-3.25, 123.125):
        fresh = cv.transform.resize(image, shape, cval=value, **options)
        result = plan.run(image, value)
        _exact(result, fresh)
        assert not np.shares_memory(result, image) and not np.shares_memory(result, first)
    _exact(first, expected)
    assert _resources(plan) == (2, 1, retained)


def test_resize_distinguishes_axis_lengths_order_and_boundary_rules():
    p = cv.Pipeline()
    source, target, order, mode = p.input(), p.input(), p.input(), p.input()
    options = dict(cval=-23.75, clip=False, anti_aliasing=False)
    plan = p.compile(p.call(cv.transform.resize, source, target, order=order, mode=mode, **options))
    image = np.arange(35, dtype=np.float64).reshape(5, 7)
    shape = (9, 13)
    cases = [
        (image, shape, 1, "reflect"),
        (image.T, shape, 1, "reflect"),
        (image, shape[::-1], 1, "reflect"),
        (image[..., None], shape, 1, "reflect"),
        (image, shape, 1, "symmetric"),
        (image, shape, 1, "constant"),
        (image, shape, 3, "constant"),
        (image, shape, 3, "edge"),
        (image, shape, 3, "wrap"),
    ]
    for data, size, degree, border in cases:
        for view in (data, data[::-1]):
            expected = cv.transform.resize(view, size, order=degree, mode=border, **options)
            _exact(plan.run(view, size, degree, border), expected)
    assert _resources(plan)[:2] == (len(cases), len(cases))

    with pytest.raises(ValueError) as eager:
        cv.transform.resize(image, shape, order=6, mode="wrap", **options)
    with pytest.raises(ValueError) as compiled:
        plan.run(image, shape, 6, "wrap")
    assert str(compiled.value) == str(eager.value)
    expected = cv.transform.resize(image, shape, order=3, mode="wrap", **options)
    _exact(plan.run(image, shape, 3, "wrap"), expected)
    assert _resources(plan)[:2] == (len(cases) + 1, len(cases))


def test_rescale_reuses_normalized_geometry_across_layouts_and_dtypes():
    p = cv.Pipeline()
    source, factor = p.input(), p.input()
    options = dict(order=1, channel_axis=0, mode="wrap", preserve_range=True)
    plan = p.compile(p.call(cv.transform.rescale, source, factor, **options))
    image = np.arange(240, dtype=np.uint16).reshape(3, 8, 10)
    other = np.asfortranarray(image[:, ::-1, ::-1], dtype=np.float32)
    for scale in ((0.5, 1.5), (1.5, 0.5)):
        for data in (image, other):
            expected = cv.transform.rescale(data, scale, **options)
            _exact(plan.run(data, scale), expected)
    assert _resources(plan)[:2] == (2, 2)


def test_identity_and_oversized_axes_leave_small_geometry_available():
    p = cv.Pipeline()
    source, target = p.input(), p.input()
    plan = p.compile(p.call(cv.transform.resize, source, target, anti_aliasing=False))
    image = np.arange(35, dtype=np.float32).reshape(5, 7)
    shape = (101, 109)
    first = plan.run(image, shape)
    _exact(first, cv.transform.resize(image, shape, anti_aliasing=False))
    retained = _resources(plan)[2]
    assert 0 < retained < first.nbytes
    for size in (image.shape, (1, 131072), shape):
        expected = cv.transform.resize(image, size, anti_aliasing=False)
        result = plan.run(image, size)
        _exact(result, expected)
        assert not np.shares_memory(result, image)
    assert _resources(plan) == (1, 1, retained)
