"""Public colocalization reductions: ROI selection, typed products and empty support."""
import numpy as np
import pytest

from slimcv import measure

reference = pytest.importorskip("skimage.measure")


def compare(name, first, second, mask):
    expected = getattr(reference, name)(first, second, mask=mask)
    actual = getattr(measure, name)(first, second, mask=mask)
    assert type(actual) is type(expected)
    np.testing.assert_equal(actual, expected)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float16, np.float32, np.float64])
def test_manders_products_before_reduction_on_reversed_planes(dtype):
    values = np.arange(2 * 1 * 3 * 11).reshape(2, 1, 3, 11)
    first = (values * 7 % 37).astype(dtype)
    second = (values * 3 % 29).astype(dtype)
    roi = values % 4 != 0
    if first.dtype.kind == "f":
        first /= 32
        second /= 32
        # Masking must happen before the non-negative check or any multiply.
        first.flat[0], second.flat[4] = -1., np.nan
    # For uint8, squares and products wrap *before* NumPy widens the sum.
    first, second, roi = first[::-1], second[::-1], roi[::-1]
    compare("manders_overlap_coeff", first, second, roi)
    compare("manders_coloc_coeff", first, second > second.dtype.type(0), roi)


@pytest.mark.parametrize("dtype", [np.bool_, np.int8, np.uint16, np.float32])
def test_intersection_with_independently_strided_binary_inputs(dtype):
    grid = np.arange(35).reshape(5, 7)
    first = (grid % 3 == 0).astype(dtype)[:, ::-1]
    second = (grid % 5 < 2).astype(dtype)[::-1]
    roi = np.broadcast_to((grid[0] % 2 == 0).astype(np.uint8), grid.shape)
    compare("intersection_coeff", first, second, roi)
    compare("intersection_coeff", first, second, np.zeros_like(grid, dtype=bool))


@pytest.mark.parametrize("dtype,bad", [(np.uint8, 2), (np.int8, -1), (np.float32, np.nan)])
def test_binary_mask_validation_precedes_roi_selection(dtype, bad):
    first = np.array([1, 0, 1, 1], dtype=bool)
    second = np.array([1, bad, 0, 1], dtype=dtype)
    roi = np.array([1, 0, 1, 1], dtype=bool)
    for name in ("intersection_coeff", "manders_coloc_coeff"):
        with pytest.raises(ValueError) as expected:
            getattr(reference, name)(first, second, mask=roi)
        with pytest.raises(ValueError) as actual:
            getattr(measure, name)(first, second, mask=roi)
        assert str(actual.value) == str(expected.value)


def test_zero_intensity_is_not_an_empty_region():
    first = np.array([[0., -1.]], dtype=np.float32)
    second = np.ones_like(first, dtype=bool)
    compare("manders_coloc_coeff", first, second, first == 0)
    for module in (reference, measure):
        with pytest.raises(ValueError, match="zero-size array"):
            module.manders_coloc_coeff(first, second, mask=first > 0)
        with pytest.raises(ValueError, match="negative values"):
            module.manders_coloc_coeff(first, second, mask=first < 0)
