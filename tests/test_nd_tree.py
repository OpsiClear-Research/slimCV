"""Component-set references for the spatial max-tree and its consumers."""
from itertools import product

import numpy as np
import pytest

from slimcv import _core, morphology as m


def _reference(image, connectivity, threshold):
    """Flood upper level sets independently, without a union forest or tree traversal."""
    values = image.ravel()
    coords = np.array(list(np.ndindex(image.shape)))
    distance = np.abs(coords[:, None] - coords)
    adjacent = (distance.max(axis=-1) <= 1) & (distance.sum(axis=-1) <= connectivity)
    parent = np.empty(values.size, np.int64)
    owner = np.full(values.size, -1, np.int64)
    maxima = []
    area = np.zeros_like(values)
    diameter = np.zeros_like(values)
    for level in np.unique(values):
        pending = values >= level
        while pending.any():
            start = pending.argmax()
            component = [start]
            pending[start] = False
            for vertex in component:
                added = np.flatnonzero(pending & adjacent[vertex])
                pending[added] = False
                component.extend(added)
            pixels = np.asarray(component)
            fresh = pixels[values[pixels] == level]
            if not fresh.size:
                continue
            root = fresh.min()
            parent[fresh] = root
            parent[root] = root if owner[root] == -1 else owner[root]
            owner[pixels] = root
            if pixels.size == fresh.size:
                maxima.append((level, root, pixels))
            if not pixels.size < threshold:
                area[pixels] = level
            if not np.ptp(coords[pixels], axis=0).max() + 1 < threshold:
                diameter[pixels] = level
    labels = np.zeros_like(values, dtype=np.uint64)
    for label, (_, _, pixels) in enumerate(sorted(maxima, reverse=True), 1):
        labels[pixels] = label
    return (parent.reshape(image.shape), np.argsort(values, kind="stable"),
            labels.reshape(image.shape), area.reshape(image.shape), diameter.reshape(image.shape))


def _inverse(a):
    return 1 - a if a.dtype.kind == "f" else ~a


@pytest.mark.parametrize("shape, connectivity, dtype", [
    ((1,), 1, np.uint8), ((2,), 1, np.int16), ((19,), 1, np.uint64),
    ((23,), 1, np.float32), ((1, 2), 2, np.uint16), ((2, 1, 3), 3, np.int8),
    ((17,), 1, bool), ((3, 2, 2, 1), 2, bool),
    ((1, 1, 1, 1), 4, np.float64), ((4, 1, 2, 3), 1, np.int64),
    ((2, 2, 2, 2), 2, np.uint8), ((2, 3, 2, 2), 3, np.float32),
    ((3, 4, 3, 4), 4, np.uint64), ((3, 3, 3, 3), 1, np.float64),
])
def test_tree_and_consumers_by_level_sets(shape, connectivity, dtype):
    a = np.random.default_rng(303).integers(0, 6, shape).astype(dtype)
    if dtype == np.uint64:
        a = np.iinfo(np.uint64).max - a
    elif a.dtype.kind == "f":
        a = a / 7 - 0.25
    elif a.dtype.kind == "i":
        a -= 3
    a = a[..., ::-1]
    a.flags.writeable = False
    threshold = 2.5
    for closing in (False, True):
        work = _inverse(a) if closing else a
        p, s, labels, area, diameter = _reference(work, connectivity, threshold)
        parent, order = m.max_tree(work, connectivity)
        np.testing.assert_array_equal(parent, p, strict=True)
        np.testing.assert_array_equal(order, s.astype(np.int64), strict=True)
        parent.flags.writeable = order.flags.writeable = False
        reuse = dict(parent=parent, tree_traverser=order, connectivity=0)
        if not closing:
            np.testing.assert_array_equal(m.max_tree_local_maxima(a, connectivity), labels, strict=True)
            np.testing.assert_array_equal(m.max_tree_local_maxima(a, **reuse), labels, strict=True)
        for kind, expected in (("area", area), ("diameter", diameter)):
            fn = getattr(m, kind + ("_closing" if closing else "_opening"))
            if closing:
                expected = _inverse(expected)
            np.testing.assert_array_equal(fn(a, threshold, connectivity), expected, strict=True)
            np.testing.assert_array_equal(fn(a, threshold, **reuse), expected, strict=True)
        np.testing.assert_array_equal(parent, p)
        np.testing.assert_array_equal(order, s)


@pytest.mark.parametrize("axis", range(4))
def test_diameter_tracks_every_spatial_axis_on_compact_and_supplied_tree(axis):
    a = np.zeros((5,) * 4, np.uint8)
    line = [2] * 4
    line[axis] = slice(1, 5)
    a[tuple(line)] = 4
    a[0, 0, :2, :2] = 8
    expected = a.copy()
    expected[0] = 0
    tree = m.max_tree(a)
    np.testing.assert_array_equal(m.area_opening(a, 4), a)
    np.testing.assert_array_equal(m.diameter_opening(a, 4), expected)
    np.testing.assert_array_equal(m.diameter_opening(a, 4, 1, *tree), expected)
    np.testing.assert_array_equal(m.diameter_closing(~a, 4, 1, *tree), ~expected)


def test_full_footprint_and_flat_ties():
    a = np.zeros((2,) * 4, np.int16)
    a.flat[0] = a.flat[-1] = 5
    fp = np.ones((3,) * 4, bool)
    p, s, labels, area, diameter = _reference(a, 4, 2)
    got_p, got_s = m.max_tree(a, fp)
    np.testing.assert_array_equal(got_p, p)
    np.testing.assert_array_equal(got_s, s)
    np.testing.assert_array_equal(m.max_tree_local_maxima(a, fp), labels)
    np.testing.assert_array_equal(m.area_opening(a, 2, fp), area)
    np.testing.assert_array_equal(m.diameter_opening(a, 2, fp), diameter)
    for op in (m.area_opening, m.diameter_opening):
        zero = np.array([-0.0, 0.0, 0.0, -0.0]).reshape(1, 2, 1, 2)
        assert np.signbit(op(zero, np.nan)).all()
        assert not np.signbit(op(zero, np.inf)).any()


@pytest.mark.parametrize("shape", [(1,), (7,), (2, 1, 2, 3), (3, 3, 3, 3)])
def test_prepared_tree_and_caller_supplied_stencil(shape):
    a = np.arange(np.prod(shape), dtype=np.int16).reshape(shape) % 7
    rank = a.ndim
    p, s, _, _, diameter = _reference(a, rank, 2)
    parent = np.empty(shape, np.int64)
    order = np.empty(a.size, np.int64)
    _core.max_tree_run(a, None, parent, order, 0, rank, 0)
    np.testing.assert_array_equal(parent, p)
    np.testing.assert_array_equal(order, s)
    points = [v for v in product((-1, 0, 1), repeat=rank) if any(v)]
    points.sort(key=lambda v: sum(abs(t) for t in v))
    points = np.array(points, dtype=np.int32)
    offsets = points @ np.array(a.strides, dtype=np.int32) // a.itemsize
    dims = np.array(shape, np.int32)
    mask = np.zeros(shape, np.uint8)
    mask[(slice(1, -1),) * rank] = 1
    roots = np.empty_like(order)
    flat = a.ravel()
    stage_parent = np.full_like(order, -7)
    args = (flat, mask.ravel(), offsets, dims, points, stage_parent, order, roots)
    _core.max_tree_build_stage(*args)
    np.testing.assert_array_equal(stage_parent, p.ravel())
    low = np.array(list(np.ndindex(shape)), dtype=np.float64)
    high = low.copy(order="F")
    attribute = np.ones(a.size, dtype=np.float64)
    _core.max_tree_extension_stage(flat, dims, stage_parent, order, attribute, low, high)
    out = np.empty_like(flat)
    _core.max_tree_filter_stage(flat, out, stage_parent, order, attribute, 2)
    np.testing.assert_array_equal(out, diameter.ravel())
    mask.flat[0] = 1
    stage_parent.fill(-7)
    with pytest.raises(ValueError, match="boundary"):
        _core.max_tree_build_stage(*args)
    np.testing.assert_array_equal(stage_parent, -7)


@pytest.mark.parametrize("shape", [(8,), (2, 2, 1, 2)])
def test_reject_bad_supplied_trees_before_writing(shape):
    a = np.arange(8, dtype=np.uint8).reshape(shape)
    p, s = m.max_tree(a)
    with pytest.raises(ValueError, match="one index"):
        m.area_opening(a, parent=p, tree_traverser=s[:-1])
    with pytest.raises(TypeError, match="integers"):
        m.area_opening(a, parent=p.astype(float), tree_traverser=s)
    with pytest.raises(ValueError, match="permutation"):
        m.max_tree_local_maxima(a, parent=p, tree_traverser=s[::-1])
    with pytest.raises(ValueError, match="permutation"):
        m.diameter_closing(a, parent=p, tree_traverser=s)
    p.flat[-1] = a.size
    out = np.full_like(a, 37)
    with pytest.raises(NotImplementedError, match="out of bounds"):
        _core.max_tree_run(a, out, p, s, 4, 1, 3, True)
    np.testing.assert_array_equal(out, 37)


def test_reject_bad_geometry_and_footprint():
    for a in (np.array(5), np.empty((0,)), np.empty((1, 2, 0, 3))):
        with pytest.raises(ValueError, match="nonempty"):
            m.max_tree(a)
    with pytest.raises(ValueError, match="footprint"):
        m.max_tree(np.arange(6), np.ones(5, bool))
    a = np.ones((1,) * 5, np.uint8)
    with pytest.raises(ValueError, match="spatial rank"):
        _core.max_tree_run(a, None, np.empty_like(a, dtype=np.int64), np.empty(1, np.int64), 0, 1, 0)
