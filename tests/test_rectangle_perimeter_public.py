from importlib.util import find_spec

import slimcv

import numpy as np
import pytest
from numpy.testing import assert_array_equal

if find_spec("skimage") is not None and find_spec("matplotlib") is not None:
    from skimage import draw as ref_draw
else:
    ref_draw = None


@pytest.mark.parametrize(('start', 'kwargs', 'saved'), [
    ((1, 1), {'end': (2, 2)},
     ([0, 0, 0, 0, 0, 1, 2, 3, 3, 3, 3, 3, 3, 2, 1, 0], [0, 1, 2, 3, 3, 3, 3, 3, 3, 2, 1, 0, 0, 0, 0, 0])),
    ((5, 3), {'end': (-1, 6)},
     ([-2] * 7 + list(range(-1, 6)) + [6] * 8 + list(range(5, -3, -1)),
      [2, 3, 4, 5, 6] + [7] * 11 + [6, 5, 4, 3] + [2] * 10)),
    ([0, 0], {'extent': (0, 0)}, ([-1, -1, -1, 0, 0, 0, 0, -1], [-1, 0, 0, 0, 0, -1, -1, -1])),
    ((1, 1), {'extent': (10, 0), 'shape': (5, 5)},
     ([0, 0, 0, 1, 2, 3, 4, 4, 3, 2, 1, 0], [0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0])),
    ((2, 3), {'extent': (-2, -2), 'shape': (3, 4), 'clip': True},
     ([0, 1, 2, 2, 2, 2, 2, 2, 1, 0, 0, 0, 0, 0], [3, 3, 3, 3, 2, 1, 0, 0, 0, 0, 0, 1, 2, 3])),
    ((2, 3), {'end': (10, 10), 'shape': (5, 5), 'clip': True},
     ([1, 1, 1, 1, 2, 3, 4, 4, 4, 4, 4, 3, 2, 1], [2, 3, 4, 4, 4, 4, 4, 4, 3, 2, 2, 2, 2, 2])),
    ((2, 3), {'end': (10, 10), 'shape': (1, 1)}, ([], [])),
    (np.array([3, 4], dtype=np.intp), {'extent': np.array([-2, 0], dtype=np.intp)},
     ([0, 0, 0, 1, 2, 3, 3, 3, 3, 2, 1, 0], [3, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3])),
])
@pytest.mark.parametrize('workers', [1, 4])
def test_rectangle_perimeter_preserves_order(start, kwargs, saved, workers):
    expected = tuple(np.array(v, dtype=np.intp) for v in saved)
    if ref_draw is not None:
        actual_reference = ref_draw.rectangle_perimeter(start, **kwargs)
        assert_array_equal(actual_reference, expected)
    before = np.asarray(start).copy()
    old_workers = slimcv.get_num_threads()
    try:
        slimcv.set_num_threads(workers)
        result = slimcv.draw.rectangle_perimeter(start, **kwargs)
    finally:
        slimcv.set_num_threads(old_workers)
    assert type(result) is tuple and len(result) == 2
    assert result[0] is not result[1] and not np.shares_memory(*result)
    for array, reference in zip(result, expected, strict=True):
        assert type(array) is np.ndarray and array.dtype == reference.dtype == np.dtype(np.intp)
        assert array.dtype.metadata is None and array.strides == reference.strides
        assert array.flags.owndata and array.flags.writeable and array.flags.aligned and array.base is None
        assert not np.shares_memory(array, reference)
        assert_array_equal(array, reference)
    assert_array_equal(start, before)


@pytest.mark.parametrize(('kwargs', 'error', 'message'), [
    ({}, ValueError, 'Either `end` or `extent` must be given.'),
    ({'end': (2, 2), 'extent': (1, 1)}, ValueError, 'Cannot provide both `end` and `extent`.'),
    ({'end': (2, 2), 'clip': True}, ValueError, 'Must specify clipping shape'),
    ({'end': (5, 5), 'shape': (1, 1), 'clip': True}, IndexError, 'list index out of range'),
])
def test_rectangle_perimeter_errors(kwargs, error, message):
    with pytest.raises(error) as actual:
        slimcv.draw.rectangle_perimeter((2, 2), **kwargs)
    assert str(actual.value) == message
    if ref_draw is not None:
        with pytest.raises(error) as expected:
            ref_draw.rectangle_perimeter((2, 2), **kwargs)
        assert str(expected.value) == message


@pytest.mark.parametrize('layout', ['metadata', 'float', 'readonly', 'strided'])
def test_rectangle_perimeter_array_layouts(layout):
    start = np.array([1, 2], dtype=np.intp)
    if layout == 'metadata':
        start = start.astype(np.dtype(np.intp, metadata={'label': 'origin'}))
    elif layout == 'float':
        start = (1.5, 2.5)
    elif layout == 'readonly':
        start.flags.writeable = False
    else:
        start = np.array([1, 0, 2], dtype=np.intp)[::2]
    actual = slimcv.draw.rectangle_perimeter(start, extent=(3, 4))
    first, stop = np.rint(start).astype(int), np.rint(np.asarray(start) + (3, 4)).astype(int)
    r0, c0 = first - 1
    r1, c1 = stop
    rows = [r0] * (c1 - c0 + 1) + list(range(r0, r1 + 1)) + [r1] * (c1 - c0 + 1) + list(range(r1, r0 - 1, -1))
    cols = list(range(c0, c1 + 1)) + [c1] * (r1 - r0 + 1) + list(range(c1, c0 - 1, -1)) + [c0] * (r1 - r0 + 1)
    assert_array_equal(actual, (rows, cols))
    if ref_draw is not None:
        assert_array_equal(actual, ref_draw.rectangle_perimeter(start, extent=(3, 4)))
