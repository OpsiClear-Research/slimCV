"""Small exhaustive Euclidean oracles, independent of the separable transform."""
import numpy as np
import pytest

import slimcv as cv


def nearest(sites, spacing):
    # Visit the last axis first in the tie key, not in C-order seed order.
    seeds = np.argwhere(sites.T)[:, ::-1]
    if not seeds.size:
        seeds = np.zeros((1, sites.ndim), dtype=int)
        seeds[0, 0] = -1
    pixels = np.indices(sites.shape).reshape(sites.ndim, -1).T
    offsets = (pixels[:, None, :] - seeds) * spacing
    squared = (offsets * offsets).sum(axis=2)
    winner = squared.argmin(axis=1)
    distances = np.sqrt(squared[np.arange(sites.size), winner]).reshape(sites.shape)
    return distances, tuple(seeds[winner].T)


@pytest.mark.parametrize("dtype", [np.int8, np.uint8, np.int16, np.uint16,
                                   np.int32, np.uint32, np.int64, np.uint64])
@pytest.mark.parametrize("spacing", [0.5, (0.5, 1., 1.5, 0.5)])
def test_expand_labels_four_axis_ties_and_cutoff(dtype, spacing):
    labels = np.zeros((3, 4, 3, 5), dtype=dtype)
    labels[0, 0, 0, 1] = 2
    labels[1, 0, 0, 0] = np.iinfo(dtype).max
    labels[2, 2, 1, 3] = np.iinfo(dtype).min if labels.dtype.kind == 'i' else 3
    labels[1, 1, 2, 4] = 7
    distances, indices = nearest(labels != 0, spacing)
    expected = labels[indices].reshape(labels.shape)
    expected[distances > 1.] = 0
    actual = cv.segmentation.expand_labels(labels, 1., spacing=spacing)
    assert actual.dtype == labels.dtype and actual.flags.c_contiguous
    assert actual[0, 0, 0, 0] == np.iinfo(dtype).max
    np.testing.assert_array_equal(actual, expected)


def test_expand_labels_singletons_strides_and_nonfinite_distances():
    labels = np.zeros((2, 1, 3, 5), dtype=np.int32)
    labels[0, 0, 1, 0] = -5
    labels = labels[..., ::-1]
    np.testing.assert_array_equal(cv.segmentation.expand_labels(labels, np.inf), np.full_like(labels, -5))
    np.testing.assert_array_equal(cv.segmentation.expand_labels(labels, -0.), labels)
    for distance in (-1., np.nan):
        np.testing.assert_array_equal(cv.segmentation.expand_labels(labels, distance), np.zeros_like(labels))
    empty = np.zeros_like(labels)
    np.testing.assert_array_equal(cv.segmentation.expand_labels(empty, np.inf), empty)


PASSES = {
    'isotropic_erosion': (True,),
    'isotropic_dilation': (False,),
    'isotropic_opening': (True, False),
    'isotropic_closing': (False, True),
}


@pytest.mark.parametrize("operation,name", list(enumerate(PASSES)))
@pytest.mark.parametrize("spacing", [0.75, (0.75, 1.5, 1., 0.5)])
def test_four_axis_isotropic_output_and_overlap(operation, name, spacing):
    mask = np.zeros((4, 4, 4, 5), dtype=bool)
    mask[:3, :3, :3, :4] = True
    mask[1, 1, 2, 2] = False
    mask[-1, -1, -1, -1] = True
    expected = mask
    for erosion in PASSES[name]:
        distances, _ = nearest(~expected if erosion else expected, spacing)
        expected = distances > 1.5 if erosion else distances <= 1.5

    out = np.empty((4, 4, 4, 10), dtype=bool)[..., ::2]
    assert getattr(cv.morphology, name)(mask, 1.5, out=out, spacing=spacing) is out
    np.testing.assert_array_equal(out, expected)

    storage = np.empty(mask.size + 1, dtype=bool)
    src, dst = storage[:-1].reshape(mask.shape), storage[1:].reshape(mask.shape)
    src[...] = mask
    factors = np.broadcast_to(spacing, mask.ndim).tolist()
    assert cv._core.isotropic_morphology_mask(src, 1.5, factors, operation, dst) is dst
    np.testing.assert_array_equal(dst, expected)


@pytest.mark.parametrize("shape", [(4,), (4, 3), (4, 3, 2), (4, 3, 2, 5)])
def test_no_site_sentinel_in_every_dimension(shape):
    mask = np.zeros(shape, dtype=bool)
    spacing = (0.5, 1., 0.75, 0.25)[:len(shape)]
    distances, _ = nearest(mask, spacing)
    np.testing.assert_array_equal(cv.morphology.isotropic_dilation(mask, 1.5, spacing=spacing),
                                  distances <= 1.5)
    np.testing.assert_array_equal(cv.morphology.isotropic_erosion(~mask, 1.5, spacing=spacing),
                                  distances > 1.5)


def test_rounded_euclidean_boundary_including_no_site_case():
    labels = np.zeros((2, 2, 2, 2), dtype=np.int16)
    labels[0, 0, 0, 0] = 4
    mask = np.zeros_like(labels, dtype=bool)
    spacing = (0.5, 0.5, 0.5, 1.5)
    radius = np.sqrt(3.)  # Squaring this rounded radius gives less than 3.
    for distance, inside in [(radius, True), (np.nextafter(radius, 0.), False)]:
        expanded = cv.segmentation.expand_labels(labels, distance, spacing=spacing)
        assert expanded[1, 1, 1, 1] == (4 if inside else 0)
        dilated = cv.morphology.isotropic_dilation(mask, distance, spacing=spacing)
        assert dilated[0, 1, 1, 1] == inside


@pytest.mark.parametrize("shape,spacing", [((2,) * 5, (1.,) * 5), ((2,) * 4, (1.,) * 3),
                                           ((2,) * 4, (1., 1., 1., 0.)),
                                           ((1, 1, 1, 65537), (1.,) * 4)])
def test_native_geometry_rejected_before_writing(shape, spacing):
    labels = np.zeros(shape, dtype=np.uint8)
    mask = labels.view(bool)
    out = np.ones(shape, dtype=bool)
    with pytest.raises(ValueError):
        cv._core.expand_labels_integer(labels, 0., spacing)
    with pytest.raises(ValueError):
        cv._core.isotropic_morphology_mask(mask, 0., spacing, 1, out)
    assert out.all()


def test_spacing_conversion_cannot_change_input_rank():
    mask = np.zeros((2,) * 4, dtype=bool)

    class Spacing:
        def __array__(self, dtype=None, copy=None):
            mask.shape = (4, 4)
            return np.ones(4, dtype=dtype)

    with pytest.raises(ValueError, match="changed"):
        cv.morphology.isotropic_dilation(mask, 1., spacing=Spacing())
