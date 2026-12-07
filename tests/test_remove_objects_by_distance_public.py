"""Public greedy distance filtering, layout handling and exact distance cutoffs."""
import numpy as np
import pytest
import slimcv as xx
from slimcv import _core
from slimcv.morphology import remove_objects_by_distance as owned

try:
    from skimage import morphology as original
except ModuleNotFoundError as exc:
    if exc.name != "skimage":
        raise
    original = None


def reference_filter(image, radius, *, priority=None, p_norm=2, spacing=None, out=None):
    if original is not None:
        return original.remove_objects_by_distance(image, radius, priority=priority, p_norm=p_norm,
                                                   spacing=spacing, out=out)
    target = image.copy() if out is None else out
    target[...] = image
    ids, counts = np.unique(image[image != 0], return_counts=True)
    if not target.dtype.isnative and ids.size:
        raise ValueError("non-native label dtype")
    if np.any(ids < 0):
        raise ValueError("negative label")
    if len(ids) < 2:
        return target
    if priority is not None and len(priority) <= ids[-1]:
        raise ValueError("missing label priority")
    weights = counts if priority is None else np.asarray(priority)[ids]
    order = ids[np.argsort(weights, kind="stable")[::-1]]
    sites = {i:np.argwhere(image == i)*(1 if spacing is None else spacing) for i in ids}
    kept = []
    for i in order:
        for j in kept:
            distances = np.linalg.norm(sites[i][:,None,:] - sites[j], ord=p_norm, axis=-1)
            if np.any(distances <= radius):
                target[target == i] = 0
                break
        else:
            kept.append(i)
    return target


def test_remove_objects_by_distance_public_owner():
    exports = {}
    exec("from slimcv.morphology import *", exports)
    assert exports["remove_objects_by_distance"] is owned is _core.morphology.remove_objects_by_distance


@pytest.mark.parametrize('workers', (1, 4))
@pytest.mark.parametrize('dtype', ('int8', 'uint8', 'int16', 'uint16', 'int32', 'uint32', 'int64', 'uint64'))
def test_remove_objects_by_distance_greedy_ties(dtype, workers):
    labels = np.array([3, 0, 2, 0, 1, 0, 2, 2, 0, 5, 5, 5, 0, 6, 6, 6], dtype=dtype)
    scores = np.array([0, 8, -3, 8, 0, 9, 9], dtype=np.float64)
    cases = (
        (2, {}),
        (2, dict(priority=scores)),
        (np.nextafter(2., 0.).item(), dict(priority=scores, p_norm=1)),
        (2.5, dict(spacing=(1.25,), p_norm=np.inf)),
    )
    expected = [reference_filter(labels, radius, **kw) for radius, kw in cases]
    before = labels.tobytes(), scores.tobytes()
    old_threads = xx.get_num_threads()
    try:
        xx.set_num_threads(workers)
        for (radius, kw), reference in zip(cases, expected):
            actual = xx.morphology.remove_objects_by_distance(labels, radius, **kw)
            np.testing.assert_array_equal(actual, reference)
            assert actual.dtype == reference.dtype
            assert actual.flags.owndata and actual.flags.c_contiguous and actual.flags.writeable
            assert actual.base is None and not np.shares_memory(actual, labels)
        assert (labels.tobytes(), scores.tobytes()) == before
        assert xx.get_num_threads() == workers
    finally:
        xx.set_num_threads(old_threads)


def test_remove_objects_by_distance_boundaries_and_cutoffs():
    rng = np.random.default_rng(71279)
    for case in range(180):
        rank = 1 + case % 3
        shape = tuple(rng.integers(1, 10, rank))
        labels = rng.integers(0, 12, size=shape, dtype=np.int16)
        labels[rng.random(shape) < 0.45] = 0
        spacing = tuple(rng.choice((0.25, 0.75, 1.0, 1.5, 2.0), rank).tolist())
        if case % 2:
            spacing = (spacing[0],) * rank
        radius = (0., 0.25, 0.75, 1., 1.5, 2., 9.)[(case // 3) % 7]
        norm = (1, 2, np.inf)[(case // 9) % 3]
        priority = None if case % 2 else rng.integers(-3, 4, size=12).astype(np.float64)
        options = dict(priority=priority, spacing=spacing, p_norm=norm)
        expected = reference_filter(labels, radius, **options)
        np.testing.assert_array_equal(owned(labels, radius, **options), expected)

    labels = np.array([[3, 0], [0, 2]], dtype=np.uint16)
    for radius in (np.sqrt(2.), np.nextafter(np.sqrt(2.), 0.),
                   np.nextafter(np.sqrt(2.), np.inf)):
        radius = float(radius)
        np.testing.assert_array_equal(
            owned(labels, radius), reference_filter(labels, radius))
    for labels in (np.zeros((3, 5), dtype=np.int32), np.full((2, 5, 3), 9, dtype=np.uint64)):
        np.testing.assert_array_equal(owned(labels, 5), labels)


def test_remove_objects_by_distance_checks_owner_before_read():
    backing = np.array([1], dtype=np.int16)
    invalid = np.lib.stride_tricks.as_strided(backing, (4,), (backing.itemsize,), writeable=True)
    with pytest.raises(ValueError, match='requires ndarray-backed storage'):
        _core.remove_objects_by_distance_integer(invalid, 1., 2., (1.,), None)


class Subclass(np.ndarray):
    pass


@pytest.mark.parametrize('case', ('priority-type', 'priority-short', 'priority-nan', 'out-c',
                             'out-f', 'out-in-place', 'tagged', 'subclass', 'negative',
                             'p-norm', 'spacing', 'noncontiguous', 'empty', 'swapped',
                             'readonly', 'priority-readonly', 'priority-long-double'))
def test_remove_objects_by_distance_layouts_and_errors(case):
    def make():
        labels = np.array([[3, 0, 1], [0, 5, 5]], dtype=np.int32)
        options = {}
        if case == 'priority-type':
            options['priority'] = np.arange(6, dtype=np.int32)
        elif case == 'priority-short':
            options['priority'] = np.zeros(4)
        elif case == 'priority-nan':
            options['priority'] = np.array([0., 1., 2., np.nan, 4., 5.])
        elif case == 'out-c':
            options['out'] = np.empty_like(labels, dtype=np.int64)
        elif case == 'out-f':
            options['out'] = np.empty_like(labels, order='F')
        elif case == 'out-in-place':
            options['out'] = labels
        elif case == 'tagged':
            labels = labels.view(np.dtype(np.int32, metadata={'label': 'tag'}))
        elif case == 'subclass':
            labels = labels.view(Subclass)
        elif case == 'negative':
            labels[0, 0] = -3
        elif case == 'p-norm':
            options['p_norm'] = 3
        elif case == 'spacing':
            options['spacing'] = (1., 1.3)
        elif case == 'noncontiguous':
            labels = labels[:, ::-1]
        elif case == 'empty':
            labels = labels[:, :0]
        elif case == 'swapped':
            labels = labels.astype(labels.dtype.newbyteorder('S'))
        elif case == 'readonly':
            labels.flags.writeable = False
        elif case == 'priority-readonly':
            options['priority'] = np.zeros(6)
            options['priority'].flags.writeable = False
        elif case == 'priority-long-double':
            options['priority'] = np.zeros(6, dtype=np.longdouble)
        return labels, options

    labels, options = make()
    before = labels.tobytes()
    original_input, original_options = make()
    try:
        expected = reference_filter(original_input, 2, **original_options)
    except (TypeError, ValueError) as error:
        with pytest.raises(type(error)):
            owned(labels, 2, **options)
        assert labels.tobytes() == before
    else:
        actual = owned(labels, 2, **options)
        np.testing.assert_array_equal(actual, expected)
        assert actual.dtype == expected.dtype
        if 'out' in options:
            assert actual is options['out']
        np.testing.assert_array_equal(labels, original_input)
