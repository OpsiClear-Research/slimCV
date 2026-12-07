import subprocess
import sys
import warnings
from importlib.util import find_spec

import numpy as np
import pytest


@pytest.fixture
def set_policy():
    import slimcv

    previous = slimcv.set_fallback_enabled(True)
    try:
        yield slimcv.set_fallback_enabled
    finally:
        slimcv.set_fallback_enabled(previous)


@pytest.mark.parametrize('enabled', [False, True])
@pytest.mark.parametrize('route', ['intensity', 'extra_properties', 'array_subclass', 'native_declined'])
def test_whole_function_fallback(route, enabled, set_policy):
    import slimcv

    labels = np.array([[0, 2], [2, 2]], dtype=np.int16)
    options = dict(cache=False, spacing=(2, 3), offset=(7, -1))
    if route == 'intensity':
        options['intensity_image'] = np.arange(4).reshape(labels.shape)
    elif route == 'extra_properties':
        def population(mask):
            return np.count_nonzero(mask)
        options['extra_properties'] = (population,)
    elif route == 'array_subclass':
        class Labels(np.ndarray):
            pass
        labels = labels.view(Labels)
    else:
        labels = labels.astype(labels.dtype.newbyteorder('S'))

    set_policy(enabled)
    if not enabled:
        with warnings.catch_warnings():
            warnings.simplefilter('error', slimcv.FallbackWarning)
            with pytest.raises(NotImplementedError, match=r'measure\.regionprops.*fallback is disabled'):
                slimcv.measure.regionprops(labels, **options)
        return

    if find_spec('skimage') is None:
        with pytest.warns(slimcv.FallbackWarning), pytest.raises(ImportError, match='scikit-image'):
            slimcv.measure.regionprops(labels, **options)
        return
    from skimage import measure
    expected, = measure.regionprops(labels, **options)
    with pytest.warns(slimcv.FallbackWarning, match=r'measure\.regionprops') as notices:
        actual, = slimcv.measure.regionprops(labels, **options)
    assert len(notices) == 1
    assert type(actual) is type(expected)
    assert actual._cache_active is False
    np.testing.assert_array_equal(actual.coords_scaled, expected.coords_scaled)
    if route == 'intensity':
        assert actual.intensity_mean == expected.intensity_mean
    if route == 'extra_properties':
        assert actual.population == expected.population


def test_prepared_region_keeps_provider_descriptors(set_policy):
    import slimcv

    measure = pytest.importorskip('skimage.measure')
    labels = np.array([[0, 1, 1], [0, 1, 0]], dtype=np.int16)
    expected, = measure.regionprops(labels)
    set_policy(False)
    with warnings.catch_warnings():
        warnings.simplefilter('error', slimcv.FallbackWarning)
        actual, = slimcv.measure.regionprops(labels)
        assert type(actual) is not type(expected) and isinstance(actual, type(expected))
        for name in ('moments', 'inertia_tensor', 'eccentricity', 'centroid_local', 'image'):
            np.testing.assert_equal(actual[name], expected[name])


def _check_standalone_geometry(regionprops, points, spacing, offset, cache):
    points = np.array(points)
    start = points.min(axis=0)
    stop = points.max(axis=0) + 1
    slices = tuple(slice(a, b) for a, b in zip(start, stop))
    labels = np.zeros(stop, dtype=np.int16)
    labels.flat[0] = 1
    labels[tuple(points.T)] = 3
    options = dict(cache=cache, spacing=spacing, offset=offset)
    first, region = regionprops(labels, **options)
    assert (first.label, region.label) == (1, 3)
    assert region.slice == slices and region['bbox'] == (*start, *stop)
    assert region._label_image is labels and region._intensity_image is None
    assert region._cache_active is cache
    np.testing.assert_array_equal(region._spacing, spacing)
    np.testing.assert_array_equal(region._offset, offset)
    image = region.image
    assert image.dtype == np.bool_
    np.testing.assert_array_equal(image, labels[slices] == 3)
    assert region.num_pixels == len(points)
    assert region['area'] == len(points) * np.prod(spacing)
    assert region.area_bbox == image.size * np.prod(spacing)
    assert region.extent == len(points) / image.size
    np.testing.assert_array_equal(region.coords, points + offset)
    scaled = points * spacing + offset
    np.testing.assert_array_equal(region['coords_scaled'], scaled)
    np.testing.assert_allclose(region.centroid, scaled.mean(axis=0))
    np.testing.assert_allclose(region.centroid_local, ((points - start) * spacing).mean(axis=0))
    assert region == regionprops(labels, **options)[1] and region != first

    labels[tuple(points[0])] = 0
    assert (region.image is image) is cache
    count = len(points) if cache else len(points) - 1
    assert region.num_pixels == count and region.area == count * np.prod(spacing)


def _standalone_checks():
    class NoSkimage:
        def find_spec(self, fullname, path=None, target=None):
            if fullname.split('.')[0] == 'skimage':
                attempts.append(fullname)
                raise ModuleNotFoundError("No module named 'skimage'", name=fullname)

    attempts = []
    assert 'skimage' not in sys.modules
    sys.meta_path.insert(0, NoSkimage())
    import slimcv
    from slimcv.measure import regionprops

    labels = np.ones((2, 2), dtype=np.int16)
    slimcv.set_fallback_enabled(False)
    attempts.clear()
    with pytest.raises(NotImplementedError, match='fallback is disabled'):
        regionprops(labels, intensity_image=labels)
    assert not attempts
    slimcv.set_fallback_enabled(True)
    with pytest.warns(slimcv.FallbackWarning), pytest.raises(ImportError, match='scikit-image'):
        regionprops(labels, intensity_image=labels)
    assert 'slimcv._regionprops_state_class' not in sys.modules

    slimcv.set_fallback_enabled(False)
    for cache in (True, False):
        _check_standalone_geometry(regionprops, [(1, 2), (1, 3), (2, 2)], (0.5, 3), (5, -2), cache)
        _check_standalone_geometry(regionprops, [(1, 0, 2), (1, 1, 2), (2, 1, 3)],
                                   (2, 3, 0.5), (-3, 4, 7), cache)
    region, = regionprops(labels)
    assert region.area == 4 and region.centroid == (0.5, 0.5)
    with pytest.raises(NotImplementedError, match='fallback is disabled'):
        region.inertia_tensor
    slimcv.set_fallback_enabled(True)
    with pytest.raises(ImportError, match='scikit-image'):
        region['inertia_tensor']
    assert 'skimage' not in sys.modules


def test_regionprops_in_standalone_install():
    subprocess.run([sys.executable, __file__], check=True)


if __name__ == '__main__':
    _standalone_checks()
