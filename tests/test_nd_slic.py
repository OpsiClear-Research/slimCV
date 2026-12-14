from itertools import product

import numpy as np
import pytest

from slimcv.segmentation import slic


def _dense_cube(features, spacing, compactness, iterations, zero):
    # A 4^4 cube with 16 seeds has step 2 in each axis. Every seed's
    # search window spans the whole cube, so exhaustive distances suffice.
    sites = np.indices((4,) * 4).reshape(4, -1).T
    centers = np.array(list(product((1, 3), repeat=4)), dtype=float)
    values = features.reshape(len(sites), -1) * (1. / compactness)
    colors = np.zeros((len(centers), values.shape[1]))
    scale = np.ones(len(centers))
    for _ in range(iterations):
        spatial = np.sum(((sites[:, None] - centers) * spacing) ** 2, axis=2) / 4
        color = np.sum((values[:, None] - colors) ** 2, axis=2)
        labels = np.argmin(spatial + color / scale, axis=1)
        for k in range(len(centers)):
            members = labels == k
            if not members.any():
                centers[k] = np.inf
                continue
            centers[k] = sites[members].mean(axis=0)
            colors[k] = values[members].mean(axis=0)
            if zero:
                residual = np.sum((values[members] - colors[k]) ** 2, axis=1)
                scale[k] = max(scale[k], residual.max())
    return labels.reshape((4,) * 4)


@pytest.mark.parametrize('channels,zero', [(None, False), (2, True)])
def test_four_dimensional_slic_matches_exhaustive_clustering(channels, zero):
    shape = (4,) * 4 + (() if channels is None else (channels,))
    image = np.random.default_rng(5008).random(shape)
    features = (image - image.min()) / np.ptp(image)
    spacing = (1.5, .75, 2., .5)
    expected = _dense_cube(features, spacing, .25, 5, zero)
    options = dict(n_segments=16, compactness=.25, max_num_iter=5, spacing=spacing,
                   enforce_connectivity=False, slic_zero=zero, start_label=0)
    if channels is None:
        actual = slic(image, channel_axis=None, **options)
        np.testing.assert_array_equal(actual, expected)
    else:
        np.testing.assert_array_equal(slic(image, **options), expected)
        moved = np.moveaxis(image, -1, 1)
        for data in (moved, moved.copy()):
            np.testing.assert_array_equal(slic(data, channel_axis=-4, **options), expected)


@pytest.mark.parametrize('axis', range(4))
@pytest.mark.parametrize('distance,boundary', [(1., 3), (8., 4)])
def test_four_dimensional_spacing_and_face_connectivity(axis, distance, boundary):
    # Two seeds lie at 2 and 6 along the long axis. Larger spacing makes
    # the spatial term outweigh the intensity jump between sites 2 and 3.
    shape = [2] * 4
    shape[axis] = 8
    positions = np.indices(shape)[axis]
    image = (positions >= 3).astype(np.float32)
    spacing = [1.] * 4
    spacing[axis] = distance
    actual = slic(image, n_segments=2, compactness=.25, max_num_iter=3, spacing=spacing,
                  channel_axis=None, start_label=1, min_size_factor=0)
    assert actual.dtype == np.intp
    np.testing.assert_array_equal(actual, 1 + (positions >= boundary))


@pytest.mark.parametrize('channels', [None, 2, 3])
def test_signal_slic_matches_one_row_image(channels):
    original = pytest.importorskip('skimage.segmentation')
    shape = (31,) if channels is None else (31, channels)
    signal = np.random.default_rng(199).integers(0, 256, shape, dtype=np.uint8)
    axis = None if channels is None else -1
    options = dict(n_segments=5, compactness=.35, start_label=0, channel_axis=axis,
                   max_num_iter=5, slic_zero=True, enforce_connectivity=False)
    expected = original.slic(signal[None], spacing=(1., 1.5), sigma=(0., .5), **options)[0]
    actual = slic(signal, spacing=(1.5,), sigma=.75, **options)
    assert actual.shape == (31,)
    np.testing.assert_array_equal(actual, expected)
    if channels is not None:
        options['channel_axis'] = 0
        moved = np.ascontiguousarray(signal.T)
        np.testing.assert_array_equal(slic(moved, spacing=(1.5,), sigma=(.5,), **options), expected)


def test_four_dimensional_rgb_preparation_and_physical_sigma():
    ndi = pytest.importorskip('scipy.ndimage')
    color = pytest.importorskip('skimage.color')
    image = np.random.default_rng(888).random((4, 4, 4, 4, 3))
    spacing = (1., 1.5, .75, 2.)
    widths = np.array([.75 / s for s in spacing])
    lab = color.rgb2lab((image - image.min()) / np.ptp(image))
    smoothed = ndi.gaussian_filter(lab, (*widths, 0.), mode='reflect')
    expected = _dense_cube(smoothed, spacing, 12., 4, False)
    options = dict(n_segments=16, compactness=12., max_num_iter=4, spacing=spacing,
                   enforce_connectivity=False, start_label=0)
    np.testing.assert_array_equal(slic(image, sigma=.75, **options), expected)
    moved = np.moveaxis(image, -1, 2).copy()
    np.testing.assert_array_equal(slic(moved, channel_axis=2, sigma=widths, **options), expected)


def test_signal_channels_connectivity_and_label_origin():
    signal = np.zeros((8, 2), dtype=np.uint8)
    signal[3:, 1] = 255
    before = signal.copy()
    kwargs = dict(n_segments=2, compactness=.25, max_num_iter=3, min_size_factor=0.)
    np.testing.assert_array_equal(slic(signal, **kwargs), [1, 1, 1, 2, 2, 2, 2, 2])
    np.testing.assert_array_equal(slic(signal, spacing=[8.], start_label=0, **kwargs),
                                  [0, 0, 0, 0, 1, 1, 1, 1])
    np.testing.assert_array_equal(signal, before)
    # The size limit forces a single one-dimensional component to split.
    labels = slic(np.zeros(8), channel_axis=None, n_segments=1, min_size_factor=0.,
                  max_size_factor=.25, start_label=0)
    np.testing.assert_array_equal(labels, [0, 0, 1, 1, 2, 2, 3, 3])


def test_four_dimensional_connectivity_limit_visits_face_neighbors_first():
    labels = slic(np.zeros((2,) * 4), channel_axis=None, n_segments=1, start_label=0,
                  min_size_factor=0, max_size_factor=5 / 16)
    # The first component fills the cap at the origin and its four neighbors.
    np.testing.assert_array_equal(np.flatnonzero(labels == 0), [0, 1, 2, 4, 8])


def test_default_axis_is_still_the_last_channel_not_a_fourth_spatial_axis():
    original = pytest.importorskip('skimage.segmentation')
    image = np.random.default_rng(650).random((4, 6, 8, 3))
    expected = original.slic(image, n_segments=8)
    np.testing.assert_array_equal(slic(image, n_segments=8), expected)
    labels = slic(image, n_segments=1, channel_axis=None)
    np.testing.assert_array_equal(labels, np.ones_like(image, dtype=np.intp))


@pytest.mark.parametrize('shape,axis,options,error', [
    ((8,), -1, {}, NotImplementedError),
    ((2,) * 5, None, {}, NotImplementedError),
    ((2,) * 4, None, {'spacing': (1., 2., 3.)}, ValueError),
    ((2,) * 5, -1, {'sigma': (1., 1., 1., 1., 1.)}, ValueError),
    ((8,), None, {'spacing': (0.,)}, NotImplementedError),
    ((8, 2), -3, {}, ValueError),
    ((8, 2), 2, {}, ValueError),
    ((8, 2), 1, {'convert2lab': True}, NotImplementedError),
])
def test_slic_rejects_invalid_geometry(shape, axis, options, error):
    with pytest.raises(error):
        slic(np.zeros(shape), channel_axis=axis, **options)
