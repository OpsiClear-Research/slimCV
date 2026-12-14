"""Region measurements in a line and a four-dimensional label field."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from slimcv import measure


def _scene(rank, dtype=np.int32):
    if rank == 1:
        shape = (10,)
        points = np.array([[1], [3], [4], [7]])
    else:
        shape = (5, 6, 5, 7)
        points = np.array([[1, 1, 1, 2], [1, 1, 1, 3], [1, 2, 2, 3], [1, 3, 2, 2],
                           [2, 1, 3, 5], [3, 2, 2, 5], [3, 4, 1, 2]])
    labels = np.zeros(shape, dtype=dtype)[..., ::-1]
    labels.flat[0], labels.flat[-1] = 3, -1
    labels[tuple(points.T)] = 1009
    spacing = np.array([0.5, 3., 2., 1.5][:rank])
    offset = np.array([7, -2, 1, 8][:rank])
    return labels, points, spacing, offset


def _moments(points, weights):
    rank = points.shape[1]
    powers = np.indices((4,) * rank).reshape(rank, -1).T
    terms = (points[:, None, :] ** powers).prod(-1)
    return (terms.T @ weights).reshape((4,) * rank)


def _normalized(mu, spacing):
    orders = np.indices(mu.shape).sum(0)
    result = mu / spacing.min() ** orders / mu.flat[0] ** (1 + orders / mu.ndim)
    result[orders < 2] = np.nan
    return result


def spatial_sizes(mask):
    return np.array(mask.shape)


def masked_sum(mask, intensity):
    return intensity[mask].sum()


@pytest.mark.parametrize('rank', [1, 4])
@pytest.mark.parametrize('dtype', ['>i4', np.int16])
def test_strided_sparse_geometry_and_moments(rank, dtype):
    labels, points, spacing, offset = _scene(rank, dtype)
    small, region = measure.regionprops(labels, spacing=spacing, offset=offset)
    assert (small.label, region.label) == (3, 1009)
    assert region._label_image is labels
    lo, hi = points.min(0), points.max(0) + 1
    assert region.bbox == (*lo, *hi)
    assert region.slice == tuple(slice(a, b) for a, b in zip(lo, hi))
    assert_array_equal(region.image, labels[region.slice] == region.label)
    assert region.num_pixels == len(points)
    assert region.area == len(points) * spacing.prod()
    assert region.area_bbox == (hi - lo).prod() * spacing.prod()
    assert region.extent == pytest.approx(len(points) / (hi - lo).prod())
    assert_array_equal(region.coords, points + offset)
    assert_allclose(region.coords_scaled, points * spacing + offset)
    assert_allclose(region.centroid, (points * spacing + offset).mean(0))
    local = (points - lo) * spacing
    assert_allclose(region.centroid_local, local.mean(0))
    centered = local - local.mean(0)
    mu = _moments(centered, np.ones(len(points)))
    assert_allclose(region.moments, _moments(local, np.ones(len(points))))
    assert_allclose(region.moments_central, mu, atol=1e-9)
    assert_allclose(region.moments_normalized, _normalized(mu, spacing), atol=1e-9)
    cov = centered.T @ centered / len(points)
    tensor = np.trace(cov) * np.eye(rank) - cov
    assert_allclose(region.inertia_tensor, tensor, atol=1e-12)
    assert_allclose(region.inertia_tensor_eigvals, np.linalg.eigvalsh(tensor)[::-1], atol=1e-12)
    lengths = 2 * np.sqrt((rank + 2) * np.linalg.eigvalsh(cov))
    assert_allclose([region.axis_minor_length, region.axis_major_length], lengths[[0, -1]])
    unit_ball = 2 if rank == 1 else np.pi**2 / 2
    assert_allclose(region.equivalent_diameter_area, 2 * (region.area / unit_ball) ** (1 / rank))
    fresh = measure.regionprops(labels, cache=False, spacing=2)[1]
    labels[tuple(points[0])] = 0
    assert fresh.num_pixels == len(points) - 1 and fresh.area == (len(points) - 1) * 2**rank
    assert_array_equal(fresh.coords, points[1:])
    assert_array_equal(region.coords, points + offset)


@pytest.mark.parametrize('rank', [1, 4])
@pytest.mark.parametrize('channels', [None, 1, 2])
def test_channel_statistics_weighted_moments_and_table(rank, channels):
    labels, points, spacing, offset = _scene(rank)
    shape = labels.shape if channels is None else (*labels.shape, channels)
    intensity = np.full(shape, 10000., dtype=np.float64)
    w = np.arange(1., len(points) + 1)
    weights = np.stack((w, w[::-1] ** 2), axis=-1)[:, :channels or 1]
    intensity[tuple(points.T)] = weights[:, 0] if channels is None else weights
    options = dict(spacing=spacing, extra_properties=(spatial_sizes, masked_sum))
    region = measure.regionprops(labels, intensity, offset=offset, **options)[1]
    local = (points - points.min(0)) * spacing
    field = intensity[region.slice]
    mask = region.image if channels is None else region.image[..., None]
    assert_array_equal(region.image_intensity, np.where(mask, field, 0))
    assert_array_equal(region.spatial_sizes, region.image.shape)
    samples = intensity[labels == region.label]
    assert_allclose(region.masked_sum, samples.sum(axis=0))
    for stat in ('min', 'mean', 'median', 'max', 'std'):
        result = region['intensity_' + stat]
        assert np.shape(result) == (() if channels is None else (channels,))
        assert_allclose(result, getattr(np, stat)(samples, axis=0))
    centers = local.T @ weights / weights.sum(0)
    global_centers = centers + (points.min(0) * spacing)[:, None]
    if channels is None:
        centers, global_centers = centers[:, 0], global_centers[:, 0]
    assert_allclose(region.centroid_weighted_local, centers)
    # Like the 2D/3D Python API, weighted centroids do not add offset.
    assert_allclose(region.centroid_weighted, global_centers)
    for c, wc in enumerate(weights.T):
        idx = (..., c) if channels is not None else (...,)
        center = np.average(local, axis=0, weights=wc)
        mu = _moments(local - center, wc)
        assert_allclose(region.moments_weighted[idx], _moments(local, wc))
        assert_allclose(region.moments_weighted_central[idx], mu, atol=1e-8)
        assert_allclose(region.moments_weighted_normalized[idx], _normalized(mu, spacing), atol=1e-9)

    properties = ('label', 'bbox', 'image', 'image_intensity', 'coords', 'slice', 'centroid_weighted',
                  'mean_intensity', 'moments', 'moments_weighted', 'inertia_tensor')
    table = measure.regionprops_table(labels, intensity, properties, separator=':', **options)
    assert_array_equal(table['label'], [3, 1009])
    assert_array_equal(table[f'bbox:{2 * rank - 1}'], [1, points[:, -1].max() + 1])
    for name in ('image', 'image_intensity', 'slice'):
        assert table[name].dtype == object
        assert_array_equal(table[name][1], region[name])
    assert table['coords'].dtype == object
    assert_array_equal(table['coords'][1], points)
    assert_array_equal(region.coords, points + offset)
    assert table[f'spatial_sizes:{rank - 1}'][1] == region.image.shape[-1]
    assert table[f'inertia_tensor:0:{rank - 1}'][1] == pytest.approx(region.inertia_tensor[0, -1])
    orders = (1,) * rank
    assert table['moments' + ':1' * rank][1] == pytest.approx(region.moments[orders])
    suffix = '' if channels is None else f':{channels - 1}'
    assert table['masked_sum' + suffix][1] == weights[:, -1].sum()
    assert table['mean_intensity' + suffix][1] == pytest.approx(weights[:, -1].mean())
    assert table[f'centroid_weighted:{rank - 1}' + suffix][1] == pytest.approx(global_centers.flat[-1])
    assert table['moments_weighted' + ':1' * rank + suffix][1] == pytest.approx(_moments(local, weights[:, -1])[orders])
    with np.errstate(invalid='ignore'):
        empty = measure.regionprops_table(np.zeros_like(labels), intensity, properties, separator=':', **options)
    assert table.keys() == empty.keys()
    assert all(column.shape == (0,) and column.dtype == table[key].dtype for key, column in empty.items())


def test_line_intervals_and_four_dimensional_topology():
    line, = measure.regionprops(np.array([0, 3, 3, 0, 3, 0, 0, 3]), spacing=(2,))
    assert line.euler_number == 3
    assert line.area_filled == line.area_convex == line.feret_diameter_max == 14
    assert line.solidity == pytest.approx(4 / 7)
    assert_array_equal(line.image_filled, np.ones(7, bool))
    labels = np.ones((3,) * 4, dtype=np.uint8)
    labels[(1,) * 4] = 0
    shell, = measure.regionprops(labels, spacing=(2, 3, 4, 5))
    assert shell.euler_number == 0  # The boundary of a 4-ball is a 3-sphere.
    assert shell.area_filled == 81 * 120
    assert_array_equal(shell.image_filled, np.ones_like(labels, bool))
    labels[(0,) * 4] = 0
    opened, = measure.regionprops(labels)
    assert_array_equal(opened.image_filled, labels.astype(bool))
    for key in ('solidity', 'area_convex', 'image_convex', 'feret_diameter_max'):
        with pytest.raises(NotImplementedError):
            opened[key]


def test_singleton_axes_and_large_unsigned_ids():
    large = 2**64 - 1
    labels = np.array([large, 3, 0, large], dtype='>u8').reshape(1, 2, 1, 2)
    small, region = measure.regionprops(labels)
    assert (small.label, region.label) == (3, large)
    assert region.bbox == (0, 0, 0, 0, 1, 2, 1, 2)
    assert_array_equal(region.coords, [[0, 0, 0, 0], [0, 1, 0, 1]])
    assert region.euler_number == 1
    table = measure.regionprops_table(labels)
    assert table['label'].tolist() == [3, large]
    assert table['bbox-7'].tolist() == [2, 2]


@pytest.mark.parametrize('rank', [1, 4])
def test_invalid_regions_and_planar_properties(rank):
    labels = np.ones((2,) * rank, np.int32)
    region, = measure.regionprops(labels)
    for prop in ('orientation', 'perimeter', 'perimeter_crofton', 'eccentricity', 'moments_hu',
                 'moments_weighted_hu'):
        with pytest.raises(NotImplementedError, match=f'{rank}D'):
            region[prop]
        with pytest.raises(NotImplementedError, match=f'{rank}D'):
            measure.regionprops_table(labels, properties=(prop,))
    with pytest.raises(AttributeError):
        _ = region.intensity_mean
    with pytest.raises(TypeError):
        measure.regionprops(labels.astype(bool))
    with pytest.raises(TypeError):
        measure.regionprops(labels.astype(float))
    for shape in ((), (1,) * 5):
        with pytest.raises(TypeError):
            measure.regionprops(np.ones(shape, int))
    for shape in ((3,) + labels.shape[1:], (*labels.shape, 1, 2)):
        with pytest.raises(ValueError):
            measure.regionprops(labels, np.ones(shape))
    with pytest.raises(ValueError):
        measure.regionprops(labels, offset=(0,) * (rank + 1))
    with pytest.raises(ValueError):
        measure.regionprops_table(labels, spacing=(1,) * (rank + 1))
