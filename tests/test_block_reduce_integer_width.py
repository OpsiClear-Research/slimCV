"""Exercise both the default accumulator and explicit 32-bit integer overflow."""
import importlib.util
import numpy as np
import pytest
from slimcv.measure import block_reduce


@pytest.mark.parametrize('dtype', ['bool', 'int32', 'uint32'])
@pytest.mark.parametrize('shape, order', [((6, 2), 'F'), ((4, 6), 'F'), ((2, 6), 'C')])
def test_integer_width(dtype, shape, order):
    image = np.empty(shape, dtype=dtype, order=order)
    values = {'bool': (True, False, True, True),
              'int32': (2**31-1, 2**31-2, -2**31+3, -17),
              'uint32': (2**32-1, 2**32-2, 17, 3)}[dtype]
    for y, x in np.ndindex(shape):
        image[y, x] = values[(y*shape[1]+x) % len(values)]
    before = image.copy()
    for accumulator in (None, np.uint32 if dtype == 'uint32' else np.int32):
        options = {} if accumulator is None else {'dtype': accumulator}
        expected = np.array([[image[y:y+2,x:x+2].sum(**options)
                              for x in range(0,shape[1],2)] for y in range(0,shape[0],2)])
        actual = block_reduce(image, 2, func_kwargs=options)
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual, expected)
        if importlib.util.find_spec('skimage'):
            from skimage.measure import block_reduce as reference
            np.testing.assert_array_equal(actual, reference(image, 2, func_kwargs=options))
    np.testing.assert_array_equal(image, before)
