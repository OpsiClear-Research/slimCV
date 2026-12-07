"""Native region geometry, lazy properties, intensity channels and table columns."""
import importlib.util
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from slimcv import _core, measure

if importlib.util.find_spec('skimage'):
    from skimage import measure as reference
else:
    reference = None


def area_pixels(mask):
    return np.count_nonzero(mask)


def masked_sum(mask, intensity):
    return intensity[mask].sum()


def test_native_region_type_and_exports():
    assert measure is _core.measure and measure.__file__ is None
    assert len(measure.__all__) == len(set(measure.__all__)) == 35
    assert all(getattr(measure, name).__module__ == measure.__name__ for name in measure.__all__)
    region, = measure.regionprops(np.ones((2, 3), int))
    assert type(region) is measure.RegionProperties
    assert region['Area'] == region.area == 6
    assert set(region.keys()) == set(region)
    assert 'intensity_mean' not in region.keys()
    with pytest.raises(AttributeError):
        region.intensity_mean


@pytest.mark.parametrize('rank', [2, 3])
@pytest.mark.parametrize('cache', [True, False])
def test_geometry_and_mutations(rank, cache):
    points = np.array([(1, 2), (1, 3), (2, 2)] if rank == 2 else
                      [(1, 0, 2), (1, 1, 2), (2, 1, 3)])
    spacing = np.array((.5, 3) if rank == 2 else (2, 3, .5))
    offset = np.array((5, -2) if rank == 2 else (-3, 4, 7))
    lo, hi = points.min(0), points.max(0) + 1
    labels = np.zeros(hi, dtype='>i2')
    labels.flat[0] = 1
    labels[tuple(points.T)] = 3
    options = dict(cache=cache, spacing=spacing, offset=offset)
    first, region = measure.regionprops(labels, **options)
    assert (first.label, region.label) == (1, 3)
    assert region._label_image is labels and region._cache_active is cache
    assert region.slice == tuple(slice(a,b) for a,b in zip(lo,hi))
    assert region.bbox == (*lo, *hi)
    assert region.area == len(points)*spacing.prod()
    mask = region.image
    assert_array_equal(mask, labels[region.slice] == 3)
    assert region.area_bbox == mask.size*spacing.prod()
    assert region.extent == len(points)/mask.size
    assert_array_equal(region.coords, points + offset)
    assert_array_equal(region.coords_scaled, points*spacing + offset)
    assert_allclose(region.centroid, (points*spacing + offset).mean(0))
    assert_allclose(region.centroid_local, ((points-lo)*spacing).mean(0))
    assert region == measure.regionprops(labels, **options)[1] and region != first
    if reference:
        upstream = reference.regionprops(labels, **options)[1]
        for name in ('area','bbox','coords_scaled','centroid','centroid_local','moments','inertia_tensor'):
            assert_allclose(region[name], upstream[name])
    labels[tuple(points[0])] = 0
    assert (region.image is mask) is cache
    count = len(points) if cache else len(points) - 1
    assert region.num_pixels == count and region.area == count*spacing.prod()


@pytest.mark.parametrize('rank', [2, 3])
@pytest.mark.parametrize('channels', [1, 3])
def test_descriptors_and_table(rank, channels):
    shape = (7, 8) if rank == 2 else (5, 6, 7)
    labels = np.zeros(shape, dtype=np.int32)
    labels[(slice(1,-1),)*rank] = 7
    labels[(2,)*rank] = 0
    labels[(0,)*rank] = 3
    intensity = np.arange(labels.size, dtype=float).reshape(shape) + 1
    if channels > 1:
        intensity = np.stack([intensity*i for i in range(1,channels+1)],axis=-1)
    options = dict(extra_properties=(area_pixels, masked_sum))
    small, r = measure.regionprops(labels, intensity, **options)
    assert r.area_filled == np.prod(np.array(shape)-2)
    assert r.area_convex == r.area_filled and r.area == r.area_filled-1
    assert r.area_pixels == r.area
    assert_allclose(r.masked_sum, intensity[labels==7].sum(0))
    if reference:
        upstream = reference.regionprops(labels, intensity, **options)[1]
        for name in r.keys():
            if rank == 3 and name in {'orientation','moments_hu','moments_weighted_hu','eccentricity','perimeter','perimeter_crofton'}:
                with pytest.raises(NotImplementedError):
                    r[name]
            elif name == 'slice':
                assert r[name] == upstream[name]
            else:
                assert_allclose(r[name], upstream[name], atol=1e-11, err_msg=name)
    properties = ('label','bbox','centroid','area','intensity_mean','coords','slice','inertia_tensor')
    for data in (labels, np.zeros_like(labels)):
        table = measure.regionprops_table(data,intensity,properties,separator=':',**options)
        assert table['coords'].dtype == object and table['slice'].dtype == object
        assert len(table['label']) == (2 if data.any() else 0)
        assert 'inertia_tensor:0:1' in table and 'masked_sum' + (':0' if channels > 1 else '') in table
        if reference:
            expected = reference.regionprops_table(data,intensity,properties,separator=':',**options)
            assert table.keys() == expected.keys()
            for name in table:
                assert table[name].dtype == expected[name].dtype
                if table[name].dtype != object:
                    assert_allclose(table[name], expected[name])
                else:
                    for actual, original in zip(table[name], expected[name]):
                        assert_array_equal(actual, original)


@pytest.mark.parametrize('rank', [2, 3])
def test_mutable_label_and_slice(rank):
    labels = np.array([[1, 2, 0], [1, 0, 2]])
    if rank == 3:
        labels = np.stack([labels, labels])
    options = dict(cache=False, spacing=(2,) * rank, offset=(1,) * rank)
    first, second = measure.regionprops(labels, **options)
    first.label, first.slice = second.label, second.slice
    assert_array_equal(first.image, labels[second.slice] == 2)
    assert_array_equal(first.coords, np.argwhere(labels == 2) + 1)
    if reference:
        upstream = reference.regionprops(labels, **options)[1]
        assert_array_equal(first.image, upstream.image)
        assert_array_equal(first.coords, upstream.coords)


@pytest.mark.parametrize('dtype', [bool, np.int16, np.int64, np.float32, np.complex64, object, 'U3'])
@pytest.mark.parametrize('shape', [(9,), (3, 3), (3, 1, 3), (1, 3, 3)])
def test_label_to_regions(dtype, shape):
    data = np.array([0,2,2,1,2,0,1,0,1], dtype=dtype).reshape(shape)
    connectivity = len(shape)
    if np.dtype(dtype).kind == 'c':
        with pytest.warns(np.exceptions.ComplexWarning):
            labels, count = measure.label(data, return_num=True, connectivity=connectivity)
    else:
        labels, count = measure.label(data, return_num=True, connectivity=connectivity)
    assert count == labels.max() and labels.shape == shape
    if data.dtype.kind == 'b':
        assert labels.dtype == np.int32
    else:
        assert labels.dtype == np.intp
    if reference:
        if data.dtype.kind == 'c':
            with pytest.warns(np.exceptions.ComplexWarning):
                expected, number = reference.label(data, return_num=True, connectivity=connectivity)
        else:
            expected, number = reference.label(data, return_num=True, connectivity=connectivity)
        assert number == count
        assert_array_equal(labels, expected)
    if len(shape) > 1:
        table = measure.regionprops_table(labels, properties=('label','num_pixels'))
        assert table['num_pixels'].sum() == np.count_nonzero(labels)
