"""Connected components in logical C order, including the fourth spatial axis."""
from itertools import product

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import slimcv as cv


LABELERS = (cv.measure.label, cv.morphology.label)
SHAPES = [(13,), (4, 5), (3, 4, 5), (2, 3, 4, 5), (3, 1, 4, 1), (1, 1, 1, 1)]


def reference_labels(image, background, connectivity):
    # Independent flood-fill oracle: no row runs, flattened neighbor strides,
    # or dependency on skimage's dimension limit for non-boolean keys.
    steps = [step for step in product((-1, 0, 1), repeat=image.ndim)
             if 0 < sum(map(abs, step)) <= connectivity]
    labels = np.zeros(image.shape, dtype=np.intp)
    count = 0
    for seed in np.ndindex(image.shape):
        value = image[seed]
        if value == background or labels[seed]:
            continue
        count += 1
        labels[seed] = count
        pending = [seed]
        while pending:
            point = pending.pop()
            for step in steps:
                other = tuple(x + dx for x, dx in zip(point, step))
                if not all(0 <= x < n for x, n in zip(other, image.shape)):
                    continue
                if not labels[other] and image[other] == value:
                    labels[other] = count
                    pending.append(other)
    return labels, count


@pytest.mark.parametrize('shape', SHAPES)
@pytest.mark.parametrize('binary', [False, True])
def test_label_connectivity(shape, binary):
    raw = np.random.default_rng(21).integers(-1, 3, shape, dtype=np.int16)
    image = raw > 0 if binary else raw
    background = 1 if binary else -1
    for connectivity in range(1, image.ndim + 1):
        expected, count = reference_labels(image, background, connectivity)
        for label in LABELERS:
            actual, n = label(image, background, True, connectivity)
            assert_array_equal(actual, expected)
            assert actual.dtype == (np.int32 if binary else np.intp)
            assert type(n) is int and n == count
            if connectivity == image.ndim:
                assert_array_equal(label(image, background=background), expected)


@pytest.mark.parametrize('label', LABELERS)
def test_singleton_order_and_connectivity(label):
    # Legacy skimage swaps the first and last axes for (H, W, 1).
    image = np.array([[0, 4, 2], [7, 3, 0]], dtype=np.int16)[..., None]
    assert_array_equal(label(image)[..., 0], [[0, 2, 4], [1, 3, 0]])
    # A fourth axis must not trigger that permutation or reduce allowed connectivity.
    four = image[..., None]
    assert_array_equal(label(four, connectivity=4)[..., 0, 0], [[0, 1, 2], [3, 4, 0]])
    for bad in (0, 5):
        with pytest.raises(ValueError, match='[Cc]onnectivity'):
            label(four, connectivity=bad)


@pytest.mark.parametrize('label', LABELERS)
def test_strided_swapped_and_noncanonical_keys(label):
    source = np.random.default_rng(84).integers(0, 4, (4, 5, 6, 7), dtype=np.int16)
    swapped = source.astype('>i8').transpose(2, 1, 3, 0)[::-2, :, :, ::-1]
    noncanonical = np.array([0, 1, 255, 128], dtype=np.uint8)[source].view(bool)
    for image in (swapped, noncanonical, noncanonical[:, ::-1, :, ::2]):
        expected, n = reference_labels(image, 0, 2)
        actual, count = label(image, return_num=True, connectivity=2)
        assert_array_equal(actual, expected)
        assert count == n
    for dtype in (bool, np.int16):
        empty = np.empty((3, 0, 2, 1), dtype=dtype)
        actual, count = label(empty, return_num=True)
        assert actual.shape == empty.shape and count == 0


@pytest.mark.parametrize('shape', SHAPES)
@pytest.mark.parametrize('holes', [False, True])
def test_small_components_and_output_views(shape, holes):
    remove = cv.morphology.remove_small_holes if holes else cv.morphology.remove_small_objects
    mask = np.random.default_rng(123).random(shape) < 0.2
    image = ~mask if holes else mask
    for connectivity in range(1, image.ndim + 1):
        ids, _ = reference_labels(mask, False, connectivity)
        kept = mask & (np.bincount(ids.ravel())[ids] > 2)
        expected = ~kept if holes else kept
        options = dict(max_size=2, connectivity=connectivity)
        assert_array_equal(remove(image, **options), expected)
        inplace = image.copy()
        assert remove(inplace, out=inplace, **options) is inplace
        assert_array_equal(inplace, expected)
        backing = np.ones(shape + (2,), dtype=bool)
        out = backing[..., 0][::-1]
        assert remove(image[::-1], out=out, **options) is out
        assert_array_equal(out, expected[::-1])
        assert backing[..., 1].all()


def test_integer_components_and_border_consumers():
    image = np.zeros((6, 6, 6, 6), dtype=np.int32)
    image[0, 1, 1, 1] = image[1, 2, 2, 2] = image[4, 3, 3, 3] = 42
    expected = np.zeros_like(image)
    expected[4, 3, 3, 3] = 42
    assert_array_equal(cv.segmentation.clear_border(image), expected)
    relabeled, _, _ = cv.segmentation.relabel_sequential(image, offset=3)
    assert_array_equal(relabeled, (image != 0) * 3)
    # Object removal on integer data counts labels, not connected regions.
    with_small = image.copy()
    with_small[2, 1, 2, 3] = 7
    assert_array_equal(cv.morphology.remove_small_objects(with_small, max_size=2), image)
    with pytest.warns(UserWarning, match='boolean'):
        filled = cv.morphology.remove_small_holes((image == 0).astype(np.uint16), max_size=1, connectivity=4)
    assert filled.dtype == bool
    assert_array_equal(filled, (image == 0) | (expected != 0))


def test_parallel_seams_and_bit_word_boundaries():
    # At four workers one volume spans multiple strips. The touching flat
    # endpoints are *not* neighbors, whereas runs across volumes are.
    image = np.zeros((2, 17, 121, 67), dtype=np.int16)
    expected = np.zeros_like(image)
    volume = (slice(None), slice(2, 5), slice(1, 20), slice(1, 66))
    image[volume], expected[volume] = 8, 1
    image[0, 11, 78, 63] = image[1, 12, 79, 64] = 8
    expected[0, 11, 78, 63] = expected[1, 12, 79, 64] = 2
    image[0, -1, -1, -1] = image[1, 0, 0, 0] = 3
    expected[0, -1, -1, -1], expected[1, 0, 0, 0] = 3, 4
    mask = image != 0
    previous = cv.get_num_threads()
    try:
        for workers in ((1, 4) if cv._core.has_openmp else (1,)):
            cv.set_num_threads(workers)
            for source in (image, mask):
                actual, count = cv.measure.label(source, return_num=True)
                assert count == 4
                assert_array_equal(actual, expected)
            assert_array_equal(cv.morphology.remove_small_objects(mask, max_size=2, connectivity=4), expected == 1)
            assert_array_equal(cv.morphology.remove_small_holes(~mask, max_size=2, connectivity=4), expected != 1)
    finally:
        cv.set_num_threads(previous)
