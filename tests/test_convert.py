"""Dtype conversion parity: values, range rules, warnings, and copy identity."""
import warnings
import numpy as np
import pytest
try:
    from skimage import util as original
except ModuleNotFoundError:
    original = None
import slimcv as xx

FUNCTIONS = ['img_as_float', 'img_as_float32', 'img_as_float64', 'img_as_ubyte',
             'img_as_uint', 'img_as_int', 'img_as_bool']
DTYPES = [np.bool_, np.uint8, np.int8, np.uint16, np.int16, np.uint32, np.int32,
          np.uint64, np.int64, np.float16, np.float32, np.float64]


@pytest.fixture(autouse=True, params=[1, 4])
def configuration(request):
    previous = xx.get_num_threads()
    xx.set_num_threads(request.param)
    try:
        yield
    finally:
        xx.set_num_threads(previous)


def numpy_conversion(name, image, force_copy=False):
    """Independent dtype and integer scaling expectations for dependency-free runs."""
    a = np.asarray(image)
    source = a.dtype
    types = dict(img_as_float32=np.float32, img_as_float64=np.float64,
                 img_as_bool=np.bool_, img_as_uint=np.uint16,
                 img_as_int=np.int16, img_as_ubyte=np.uint8)
    target = np.dtype(types.get(name, source if source.kind == 'f' else np.float64))
    if target.type is source.type:
        return a.copy() if force_copy else a
    if target.kind == 'b':
        maximum = np.iinfo(source).max if source.kind in 'iu' else 1
        return a > source.type(maximum / 2)
    if source.kind == 'b':
        result = a.astype(target)
        if target.kind != 'f':
            result *= np.iinfo(target).max
        return result
    if target.kind == 'f':
        if source.kind == 'f':
            return a.astype(target)
        precision = target if target.itemsize >= source.itemsize else np.float64
        f = np.multiply(a, 1.0 / np.iinfo(source).max, dtype=precision)
        return np.asarray(np.maximum(f, -1) if source.kind == 'i' else f, dtype=target)
    if source.kind == 'f':
        if a.min() < -1 or a.max() > 1:
            raise ValueError('Images of type float must be between -1 and 1.')
        if not a.ndim:
            raise TypeError('return arrays must be of ArrayType')
        bounds = np.iinfo(target)
        scale = bounds.max if target.kind == 'u' else (bounds.max - bounds.min) / 2
        v = np.multiply(a, scale, dtype=source)
        if target.kind == 'i':
            v -= 0.5
        return np.clip(np.rint(v), bounds.min, bounds.max).astype(target)
    # Integer conversion repeats the significant bits when widening and
    # discards low bits when narrowing. A small maximum permits a plain cast.
    n = source.itemsize * 8 - (source.kind == 'i')
    m = target.itemsize * 8 - (target.kind == 'i')
    if n > m and int(a.max()) < 2**m:
        if source.kind == 'i' and target.kind == 'u':
            intermediate = next(np.dtype(f'i{b}') for b in (1, 2, 4, 8) if b * 8 > m)
            return np.maximum(a.astype(intermediate), 0).astype(target)
        return a.astype(target)
    values = a.astype(object)
    signed_widen = source.kind == target.kind == 'i' and n < m
    if signed_widen:
        values = values - np.iinfo(source).min
        n, m = n + 1, m + 1
    if n > m:
        values = values // 2**(n - m)
    elif n < m:
        width = ((m + n - 1) // n) * n
        values = values * ((2**width - 1) // (2**n - 1)) // 2**(width - m)
    if signed_widen:
        values = values + np.iinfo(target).min
    if target.kind == 'u':
        values = np.maximum(values, 0)
    return np.asarray(values, dtype=target)


def compare(name, image, force_copy=False):
    reference = getattr(original, name) if original else lambda a, copy: numpy_conversion(name, a, copy)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        try:
            expected = reference(image, force_copy)
        except (ValueError, TypeError) as error:
            with pytest.raises(type(error)):
                getattr(xx.util, name)(image, force_copy)
            return
        actual = getattr(xx.util, name)(image, force_copy)
    assert actual.dtype == expected.dtype
    assert type(actual) is type(expected)
    np.testing.assert_array_equal(actual, expected)
    if isinstance(image, np.ndarray):
        assert (actual is image) == (expected is image)
        assert np.shares_memory(actual, image) == np.shares_memory(expected, image)


def values(dtype):
    if dtype == np.bool_:
        return np.array([False, True, True, False], dtype=dtype)
    if np.issubdtype(dtype, np.integer):
        bounds = np.iinfo(dtype)
        selected = [bounds.min, bounds.max, 0, 1, bounds.max//2, bounds.max//2+1]
        if bounds.min < 0:
            selected += [-1, -2, bounds.min+1]
        return np.array(selected, dtype=dtype)
    return np.array([-1, -0.999, -0.5, -0.0, 0, 0.25, 0.5, 0.999, 1], dtype=dtype)


@pytest.mark.parametrize('name', FUNCTIONS)
@pytest.mark.parametrize('dtype', DTYPES)
@pytest.mark.parametrize('force_copy', [False, True])
def test_all_boundary_conversions(name, dtype, force_copy):
    # Repeat boundaries through SIMD blocks and scalar tails, not just tiny arrays.
    compare(name, np.tile(values(dtype), 65), force_copy)


@pytest.mark.parametrize('dtype', [np.uint8, np.int8, np.uint16, np.int16])
@pytest.mark.parametrize('name', FUNCTIONS)
def test_exhaustive_small_integer_inputs(name, dtype):
    bounds = np.iinfo(dtype)
    compare(name, np.arange(int(bounds.min), int(bounds.max)+1, dtype=np.int64).astype(dtype))


@pytest.mark.parametrize('dtype', [np.uint16, np.int16, np.uint32, np.int32, np.uint64, np.int64])
@pytest.mark.parametrize('name', ['img_as_ubyte', 'img_as_uint', 'img_as_int'])
def test_data_dependent_downcasting_and_negative_wrap(name, dtype):
    low = np.iinfo(dtype).min
    a = np.array([low, 0, 1, 42, 127], dtype=dtype)
    compare(name, np.tile(a, 65))
    if low < 0:
        compare(name, np.tile(np.array([low, low+1, -65535, -257, -1], dtype=np.int64).astype(dtype), 65))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('name', FUNCTIONS)
def test_float_special_values_and_range_errors(name, dtype):
    for a in [np.array([0, 1, -1, np.nan, np.inf, -np.inf], dtype=dtype),
              np.array([0, 2], dtype=dtype), np.array([-2, 0], dtype=dtype)]:
        compare(name, a)


@pytest.mark.parametrize('name', ['img_as_ubyte', 'img_as_uint', 'img_as_int'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_float_quantization_ties(name, dtype):
    scale = {'img_as_ubyte': 255, 'img_as_uint': 65535, 'img_as_int': 32767.5}[name]
    offset = 0.5 if name == 'img_as_int' else 0
    ties = (np.arange(-128, 256)+0.5+offset)/scale
    a = np.concatenate([ties, np.nextafter(ties, -np.inf), np.nextafter(ties, np.inf)])
    a = a[(a >= -1) & (a <= 1)].astype(dtype)
    compare(name, a)


@pytest.mark.parametrize('name', FUNCTIONS)
@pytest.mark.parametrize('shape', [(), (0,), (3, 0, 5), (2, 3, 5, 7)])
def test_dimensions_empty_and_lists(name, shape):
    a = np.zeros(shape, dtype=np.float32)
    compare(name, a)
    compare(name, [0, 1, 2])


@pytest.mark.parametrize('dtype', [np.uint8, np.int16, np.float32, np.float64])
@pytest.mark.parametrize('name', FUNCTIONS)
def test_strided_unaligned_and_parallel(name, dtype):
    rng = np.random.default_rng(43)
    a = rng.integers(0, 128, (519, 521), dtype=np.int16).astype(dtype)
    if np.issubdtype(dtype, np.floating):
        a /= dtype(127)
    compare(name, a)
    compare(name, a.T[::-1, ::2])
    storage = np.empty(a.nbytes+1, dtype=np.uint8)
    unaligned = np.ndarray(a.shape, dtype=dtype, buffer=storage, offset=1)
    unaligned[:] = a
    compare(name, unaligned)


@pytest.mark.parametrize('dtype', DTYPES)
@pytest.mark.parametrize('clip_negative', [False, True])
def test_dtype_limits(dtype, clip_negative):
    a = np.empty(0, dtype=dtype)
    limits = np.iinfo(dtype) if a.dtype.kind in 'iu' else None
    expected = (limits.min, limits.max) if limits else ((False, True) if dtype == np.bool_ else (-1, 1))
    if clip_negative:
        expected = (0, expected[1])
    assert xx.util.dtype_limits(a, clip_negative) == expected
    if original:
        assert expected == original.dtype_limits(a, clip_negative)




def test_identity_float16_and_byte_order():
    for a, name in [(np.arange(7, dtype=np.float16), 'img_as_float'),
                    (np.arange(7, dtype='>f4'), 'img_as_float32'),
                    (np.arange(7, dtype='>u2'), 'img_as_uint')]:
        compare(name, a)
        compare(name, a, True)


def test_noncanonical_boolean_storage():
    a = np.tile(np.array([0, 1, 2, 128, 255], dtype=np.uint8), 19).view(np.bool_)
    for name in FUNCTIONS:
        compare(name, a)


def test_float32_cast_rounding_boundaries_and_warnings():
    maximum = float(np.finfo(np.float32).max)
    threshold = maximum+2.0**103
    a = np.array([maximum, np.nextafter(maximum, np.inf), np.nextafter(threshold, 0), threshold,
                  1e300, 1e-300, float(np.nextafter(np.float32(0), np.float32(1))), -1e-40])
    compare('img_as_float32', a)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('name', ['img_as_ubyte', 'img_as_uint', 'img_as_int'])
def test_nan_suppresses_range_validation_but_keeps_cast_warnings(dtype, name):
    a = np.array([np.nan, np.finfo(dtype).max, -np.finfo(dtype).max, 0], dtype=dtype)
    compare(name, a)


def test_root_conversion_aliases_for_hot_swap():
    for name in FUNCTIONS:
        assert getattr(xx, name) is getattr(xx.util, name)
    a = np.arange(65536, dtype=np.uint16).reshape(256, 256)
    expected = np.rint(a.astype(np.float32) * np.float32(1 / 65535) * 255).astype(np.uint8)
    np.testing.assert_array_equal(xx.img_as_ubyte(xx.img_as_float32(a)), expected)
    if original:
        np.testing.assert_array_equal(original.img_as_ubyte(original.img_as_float32(a)), expected)


@pytest.mark.parametrize('dtype,target,raw', [(np.float32,'img_as_float64',0x7f800001),
                                            (np.float64,'img_as_float32',0x7ff0000000000001)])
def test_signaling_nan_float_cast_warnings(dtype, target, raw):
    integer = np.uint32 if dtype == np.float32 else np.uint64
    a = np.tile(np.array([raw], dtype=integer), 19).view(dtype)
    compare(target, a)


@pytest.mark.parametrize('dtype', DTYPES[:9])
@pytest.mark.parametrize('name', FUNCTIONS)
def test_full_width_random_integer_patterns(dtype, name):
    dtype = np.dtype(dtype)
    a = np.random.default_rng(88).integers(0, 256, 129*257*dtype.itemsize, dtype=np.uint8).view(dtype).reshape(129,257)
    if dtype.kind == 'b':
        a = a.view(np.uint8) > 127
    compare(name, a)
