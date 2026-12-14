"""Exact match indices at SciPy distance ties and skimage rejection boundaries."""
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from slimcv import feature

reference = pytest.importorskip("skimage.feature")


def compare(left, right, **options):
    expected = reference.match_descriptors(left, right, **options)
    actual = feature.match_descriptors(left, right, **options)
    assert_array_equal(actual, expected, strict=True)


@pytest.mark.parametrize("dtype", [np.int16, np.float16, np.float32, np.float64])
@pytest.mark.parametrize("metric,p", [
    ("minkowski", np.inf), ("minkowski", -np.inf), ("minkowski", 3),
    ("Minkowski", np.inf), ("mi", np.inf), ("cheby", 2),
])
def test_norm_dispatch_on_reversed_descriptors(dtype, metric, p):
    # From (0, 0), (3, 3) is closer in the infinity norm, but (0, 4)
    # wins in the default L2 norm and is exactly on the exclusion boundary.
    left = np.array([[7, 7], [0, 0]], dtype=dtype)[::-1, ::-1]
    right = np.array([[7, 7], [3, 3], [4, 0]], dtype=dtype)[::-1, ::-1]
    left.flags.writeable = right.flags.writeable = False
    compare(left, right, metric=metric, p=p, max_distance=4.)


@pytest.mark.parametrize("metric,p,small", [
    ("cityblock", 2, 2.**-54), ("minkowski", 1, 2.**-54),
    ("euclidean", 2, 2.**-27), ("sqeuclidean", 2, 2.**-27), ("minkowski", 2, 2.**-27),
])
def test_first_minimum_depends_on_descriptor_reduction_order(metric, p, small):
    # Every term after the leading 1 is individually below half an ulp.
    # Grouping the tail first changes the winner instead of preserving the tie.
    left = np.zeros((1, 33))
    right = np.full((2, 33), small)
    right[1] = 0
    right[:, -1] = 1
    compare(left, right[:, ::-1], metric=metric, p=p, max_distance=np.nextafter(1., np.inf))


@pytest.mark.parametrize("width", [64, 65])
@pytest.mark.parametrize("cross_check", [False, True])
def test_hamming_first_tie_and_strict_ratio_and_distance(width, cross_check):
    # One-bit best and two-bit runner-up, plus duplicate exact matches on
    # both sides. Reverse the bits so the differing bit ends up in the tail.
    left = np.zeros((4, width), dtype=bool)
    right = np.zeros_like(left)
    left[1, 0] = right[0, 0] = True
    right[1, :2] = True
    left[2:] = right[2:] = True
    for option, cutoff in [("max_distance", 1. / width), ("max_ratio", .5)]:
        for bound in (cutoff, np.nextafter(cutoff, np.inf)):
            compare(left[:, ::-1], right[:, ::-1], cross_check=cross_check, **{option: bound})


@pytest.mark.parametrize("dtype", [np.bool_, np.uint8, np.float32])
@pytest.mark.parametrize("limit", [-np.inf, 0., np.inf, np.nan])
def test_single_candidate_and_nonfinite_distance_limits(dtype, limit):
    left = np.array([[1, 0], [0, 1]], dtype=dtype)
    right = left[:1]
    compare(left, right, cross_check=False, max_distance=limit, max_ratio=.5)


@pytest.mark.parametrize("options", [dict(cross_check=False, max_distance=2.), dict(cross_check=True)])
def test_ratio_ignores_discarded_infinite_distances(options):
    left = np.array([[np.inf], [0.]])
    right = np.array([[1.], [0.]])
    with np.errstate(invalid="raise"):
        compare(left, right, max_ratio=.75, **options)
