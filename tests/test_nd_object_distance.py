"""All-site references for greedy removal in one through four spatial axes."""
import numpy as np
import pytest

from slimcv import _core
from slimcv.morphology import remove_objects_by_distance as remove


def all_sites(labels, radius, spacing, p_norm, priority):
    sites = {i: np.argwhere(labels == i) * spacing for i in np.unique(labels) if i}

    def key(i):
        return (len(sites[i]) if priority is None else priority[i], i)

    result = labels.copy()
    retained = []
    for i in sorted(sites, key=key, reverse=True):
        for other in retained:
            delta = sites[i][:, None, :] - other
            if np.any(np.linalg.norm(delta, ord=p_norm, axis=-1) <= radius):
                result[labels == i] = 0
                break
        else:
            retained.append(sites[i])
    return result


@pytest.mark.parametrize('shape', [(53,), (9, 12), (5, 6, 7), (5, 4, 4, 5)])
@pytest.mark.parametrize('p_norm', [1., 2., np.inf])
def test_weighted_neighborhoods_match_all_sites(shape, p_norm):
    rng = np.random.default_rng(8241 + len(shape))
    labels = rng.integers(1, 32, shape, dtype=np.int16)
    labels[rng.random(shape) < 0.3] = 0
    original = labels.copy()
    spacing = (1.5, 0.5, 1.25, 0.75)[-len(shape):]
    for priority in (None, rng.integers(-2, 3, 32).astype(np.float64)):
        expected = all_sites(labels, 1.125, spacing, p_norm, priority)
        native = _core.remove_objects_by_distance_integer(labels, 1.125, p_norm, spacing, priority)
        public = remove(labels, 1.125, spacing=spacing, p_norm=p_norm, priority=priority)
        for actual in (native, public):
            np.testing.assert_array_equal(actual, expected)
            assert actual.dtype == labels.dtype and actual.flags.owndata
            assert not np.shares_memory(actual, labels)
        np.testing.assert_array_equal(labels, original)


@pytest.mark.parametrize('dtype', [np.int8, np.uint8, np.int16, np.uint16,
                                   np.int32, np.uint32, np.int64, np.uint64])
@pytest.mark.parametrize('p_norm,cutoff', [(1., 9.), (2., 5.), (np.inf, 4.)])
def test_four_axis_exact_inclusive_cutoff(dtype, p_norm, cutoff):
    # Opposite corners have weighted displacement (1, 2, 2, 4).
    labels = np.zeros((2, 3, 2, 5), dtype=dtype)
    labels.flat[0] = 1
    labels.flat[-1] = 2
    spacing = (1., 1., 2., 1.)
    priority = np.array([0., 3., -1.])
    below = _core.remove_objects_by_distance_integer(
        labels, float(np.nextafter(cutoff, 0.)), p_norm, spacing, priority)
    np.testing.assert_array_equal(below, labels)
    expected = labels.copy()
    expected.flat[-1] = 0
    exact = _core.remove_objects_by_distance_integer(labels, cutoff, p_norm, spacing, priority)
    np.testing.assert_array_equal(exact, expected)


def test_area_and_tied_priorities_decide_across_disconnected_hyperplanes():
    labels = np.zeros((7, 3, 3, 3), dtype=np.uint16)
    labels[:3] = 3  # More sites than 8 but fewer boundary sites.
    labels[[3, 5]] = 8
    labels[6] = 4
    options = dict(spacing=(0.5, 1., 2., 1.25), p_norm=np.inf)
    expected = labels.copy()
    expected[labels == 8] = 0
    out = np.empty(labels.shape, dtype=np.int32, order='F')
    assert remove(labels, 0.5, out=out, **options) is out
    np.testing.assert_array_equal(out, expected)
    # Equal priorities select the higher ID. Both fragments of 8 participate.
    reversed_view = labels[::-1]
    expected = np.where(reversed_view == 8, 8, 0)
    assert remove(reversed_view, 0.5, priority=np.zeros(9), out=reversed_view, **options) is reversed_view
    np.testing.assert_array_equal(reversed_view, expected)


def test_large_weighted_axis_does_not_wrap_squared_distances():
    labels = np.zeros((32768, 1, 1, 1), dtype=np.uint8)
    labels.flat[0] = 1
    labels.flat[-1] = 2
    spacing = (16., 1., 1., 1.)
    distance = 32767. * 16
    below = _core.remove_objects_by_distance_integer(labels, distance - 1, 2., spacing, None)
    np.testing.assert_array_equal(below, labels)
    exact = _core.remove_objects_by_distance_integer(labels, distance, 2., spacing, None)
    expected = labels.copy()
    expected.flat[0] = 0
    np.testing.assert_array_equal(exact, expected)


def test_general_python_path_preserves_uint64_ids_and_priority_order():
    labels = np.zeros((2, 2, 1, 2), dtype=np.uint64)
    labels[0, 0, 0, 0] = 1
    labels[1, 0, 0, 0] = np.iinfo(np.uint64).max
    assert _core.remove_objects_by_distance_integer(labels, 1., 2., (1.,) * 4, None) is None
    expected = labels.copy()
    expected.flat[0] = 0
    np.testing.assert_array_equal(remove(labels, 1.), expected)
    labels[1, 0, 0, 0] = 2
    priority = np.array([0, 2**63 + 1, 2**63], dtype=np.uint64)
    spacing = (0.7, 1.25, 0.3, 1.5)
    expected = all_sites(labels, 0.8, spacing, 3, priority)
    np.testing.assert_array_equal(remove(labels, 0.8, p_norm=3, spacing=spacing, priority=priority), expected)


@pytest.mark.parametrize('shape', [(), (1,) * 5, (1, 0, 1, 1), (1, 1, 1, 32769)])
def test_native_descriptor_boundaries(shape):
    labels = np.zeros(shape, np.int16)
    assert _core.remove_objects_by_distance_integer(labels, 1., 2., (1.,) * len(shape), None) is None


def test_invalid_four_axis_parameters_leave_output_untouched():
    labels = np.array([1, 2], np.int32).reshape(1, 1, 1, 2)
    out = np.full_like(labels, 73)
    for kwargs in (dict(spacing=(1.,) * 3), dict(spacing=(1., 1., 1., 0.)),
                   dict(spacing=(np.inf, 1., 1., 1.)), dict(p_norm=0.5),
                   dict(priority=np.zeros(2)), dict(priority=np.zeros((1, 3)))):
        with pytest.raises(ValueError):
            remove(labels, 1., out=out, **kwargs)
        np.testing.assert_array_equal(out, 73)
    with pytest.raises(ValueError, match='nonnegative'):
        remove(labels, -1.)
    with pytest.raises(ValueError, match='Negative'):
        remove(-labels, 1.)
    for priority in (np.zeros(2), np.array([0., np.nan, 1.])):
        assert _core.remove_objects_by_distance_integer(labels, 1., 2., (1.,) * 4, priority) is None
