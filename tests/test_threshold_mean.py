"""Check the public mean threshold with and without the pinned reference."""

import warnings

import numpy as np
import pytest

import slimcv
from slimcv.filters import threshold_mean


@pytest.fixture(params=["numpy", "skimage"], scope="module")
def reference(request):
    if request.param == "numpy":
        return np.mean
    skimage = pytest.importorskip("skimage")
    if skimage.__version__ != "0.26.0":
        pytest.skip("requires scikit-image 0.26.0")
    from skimage.filters import threshold_mean as reference_threshold_mean

    return reference_threshold_mean




def observe_mean(operation, image):
    with warnings.catch_warnings(record=True) as caught, np.errstate(all="warn"):
        warnings.simplefilter("always")
        value = operation(image)
    return value, [(warning.category, str(warning.message)) for warning in caught]


FLOAT32_MAX = np.finfo(np.float32).max
LAYOUT_IMAGE = np.array([[2**24, 1], [-2**24, 1]], dtype=np.float32)


@pytest.mark.parametrize("dtype", [
    "bool", "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64",
    "float16", "float32", "float64", "longdouble", "complex64", "complex128",
    "clongdouble", "timedelta64[ns]", "object",
])
def test_threshold_mean_dtype(reference, dtype):
    image = np.array([[0, 1, 1]], dtype=dtype)
    expected, expected_warnings = observe_mean(reference, image)
    actual, actual_warnings = observe_mean(threshold_mean, image)
    assert type(actual) is type(expected)
    np.testing.assert_equal(actual, expected)
    assert actual_warnings == expected_warnings == []


@pytest.mark.parametrize("image", [
    pytest.param(np.array([[2**24, 1, -2**24]], dtype=np.float32), id="float32-cancellation"),
    pytest.param(np.full((1, 2), FLOAT32_MAX, dtype=np.float32), id="float32-overflow"),
    pytest.param(np.full((1, 2), np.finfo(np.float16).max, dtype=np.float16), id="float16-accumulation"),
    pytest.param(np.array([[np.nan, 1]], dtype=np.float32), id="nan"),
    pytest.param(np.array([[np.inf, -np.inf]], dtype=np.float64), id="invalid"),
    pytest.param(np.empty((0, 3), dtype=np.float32), id="empty"),
    pytest.param(LAYOUT_IMAGE, id="c-order"),
    pytest.param(np.asfortranarray(LAYOUT_IMAGE), id="fortran-order"),
    pytest.param(LAYOUT_IMAGE[:, ::-1], id="negative-stride"),
    pytest.param(LAYOUT_IMAGE.astype(LAYOUT_IMAGE.dtype.newbyteorder("S")), id="swapped-endian"),
    pytest.param(LAYOUT_IMAGE[None, ...], id="three-dimensional"),
    pytest.param(np.array(5.5, dtype=np.float32), id="zero-dimensional"),
    pytest.param(np.array([[1 + 2j, 2 - 4j]], dtype=np.complex64), id="complex"),
    pytest.param(np.ma.array([[1, 10]], mask=[[False, True]]), id="masked"),
    pytest.param(np.ma.array([[1, 10]], mask=[[False, True]], dtype=np.int32), id="masked-int32"),
    pytest.param(np.ma.array([[1, 10]], mask=[[False, True]], dtype=np.float32), id="masked-float32"),
])
def test_threshold_mean_values_and_warnings(reference, image):
    expected, expected_warnings = observe_mean(reference, image)
    actual, actual_warnings = observe_mean(threshold_mean, image)
    assert type(actual) is type(expected)
    np.testing.assert_equal(actual, expected)
    assert actual_warnings == expected_warnings


def test_threshold_mean_float64_pairwise_cancellation(reference):
    # Offset the data by one double. The first two leaves start at 0 and 120;
    # their cancellation orders differ, and the final leaf has a scalar tail.
    image = np.zeros(256, dtype=np.float64)[1:].reshape(15, 17)
    image.flat[[0, 1, 8, 120, 121, 124, -1]] = [2**53, 1, -(2**53), 2**53, 1, -(2**53), 3]
    image.flags.writeable = False
    expected = reference(image)
    actual = threshold_mean(image)
    assert type(actual) is type(expected)
    assert actual == expected


@pytest.mark.parametrize("dtype, shape", [(np.float32, (1, 2)), (np.float64, (15, 17))])
def test_threshold_mean_respects_numpy_overflow_policy(dtype, shape):
    image = np.full(shape, np.finfo(dtype).max, dtype=dtype)
    with np.errstate(over="raise"), pytest.raises(FloatingPointError, match="overflow encountered"):
        threshold_mean(image)


@pytest.mark.parametrize("dtype", ["datetime64[D]", "U1"])
def test_threshold_mean_unsupported_dtype(reference, dtype):
    image = np.array([[0, 1]], dtype=dtype)
    with pytest.raises(TypeError) as expected:
        reference(image)
    with pytest.raises(type(expected.value)) as actual:
        threshold_mean(image)
    assert str(actual.value) == str(expected.value)
