from importlib.util import find_spec

import numpy as np
import pytest

from slimcv.draw import ellipse_perimeter


@pytest.mark.parametrize("args,shape,rows,cols", [
    ((2, 3, 2, 4), (6, 6),
     [3, 1, 4, 4, 0, 0, 4, 4, 0, 0, 4, 4, 0, 0], [0, 0, 5, 1, 1, 5, 4, 2, 2, 4, 3, 3, 3, 3]),
    ((4, 6, 2, 3, 0.7), (7, 8),
     [1, 1, 2, 6, 6, 5, 5, 4, 3, 2, 6, 1, 1, 2, 2], [4, 3, 2, 7, 6, 5, 4, 3, 2, 2, 7, 4, 5, 6, 7]),
    ((4, 6, 0, 3, 0.5), (15, 15),
     [2, 2, 2, 2, 3, 3, 4, 4, 4, 5, 5, 5, 5, 5, 5, 4, 4, 3, 3, 3, 2, 2],
     [2, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 9, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1]),
    ((0, 0, 2, 4), (0, 0), [], []),
])
def test_ellipse_perimeter_order(args, shape, rows, cols):
    actual = ellipse_perimeter(*args, shape=shape)
    assert type(actual) is tuple
    for a, saved in zip(actual, (rows, cols), strict=True):
        np.testing.assert_array_equal(a, np.array(saved, np.intp), strict=True)
        assert a.flags.owndata and a.flags.writeable
    if find_spec("skimage") is not None:
        from skimage import draw
        np.testing.assert_array_equal(actual, draw.ellipse_perimeter(*args, shape=shape))


def test_zero_radii_return_scalar_coordinates_before_clipping():
    rr, cc = ellipse_perimeter(4, 6, 0, 0, orientation=float("nan"), shape=object())
    np.testing.assert_array_equal(rr, np.array(4, dtype=np.intp), strict=True)
    np.testing.assert_array_equal(cc, np.array(6, dtype=np.intp), strict=True)


def test_index_protocol_is_consumed_once_in_argument_order():
    seen = []

    class Index:
        def __init__(self, value):
            self.value = value

        def __index__(self):
            seen.append(self.value)
            return self.value

    coords = (4, 6, 2, 3)
    actual = ellipse_perimeter(*(Index(v) for v in coords))
    assert seen == list(coords)
    np.testing.assert_array_equal(actual, ellipse_perimeter(*coords))


@pytest.mark.parametrize("args,shape,error", [
    ((4, 6, 2, 3), object(), TypeError),
    ((4, 6, 2, 3), (7,), ValueError),
    ((4, 6, 2, 3, float("nan")), None, ValueError),
    ((4, 6, -1, 3, 0.5), None, ValueError),
])
def test_invalid_ellipse_perimeter(args, shape, error):
    with pytest.raises(error):
        ellipse_perimeter(*args, shape=shape)
