"""Nested and package-level native nanobind namespace contracts."""
import importlib
import inspect
import subprocess
import sys

import numpy as np
import pytest
import slimcv as xx

try:
    import skimage
except ModuleNotFoundError:
    skimage = None


def test_root_wildcard_keeps_submodules_and_native_aliases():
    namespace = {}
    exec('from slimcv import *', namespace)
    assert set(xx.__all__) <= namespace.keys()
    assert namespace['__version__'] == xx.__version__
    assert namespace['threshold_li'] is xx.filters.threshold_li
    assert namespace['rank_order'] is xx.filters.rank_order
    assert namespace['label2rgb'] is xx.color.label2rgb
    for name in xx.__all__:
        assert namespace[name] is getattr(xx, name)


def test_root_discovery():
    result = subprocess.run(
        [sys.executable, '-c', 'import slimcv as x; assert set(x.__all__) <= set(dir(x))'],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize('path,name,public', [
    ('color', 'rgb2gray', 'color'),
    ('filters', 'threshold_li', 'filters'),
    ('util', 'img_as_float32', 'util'),
    ('morphology', 'erosion', 'morphology'),
    ('transform', 'integral_image', 'transform'),
    ('exposure', 'histogram', 'exposure'),
])
def test_native_submodule_attribute_and_import_identity(path, name, public):
    namespace = importlib.import_module('slimcv.' + path)
    public_namespace = importlib.import_module('slimcv.' + public)
    assert getattr(namespace, name) is getattr(public_namespace, name)
    assert getattr(namespace, '__file__', None) is None


def test_native_wildcard_import_does_not_require_upstream():
    script = '''
import importlib.abc
import sys
class NoUpstream(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'skimage' or fullname.startswith('skimage.'):
            raise ModuleNotFoundError('upstream is unavailable', name=fullname)
sys.meta_path.insert(0, NoUpstream())
namespace = {}
exec('from slimcv import *', namespace)
assert 'threshold_li' in namespace and 'morphology' in namespace
from slimcv import _core
assert namespace['measure'] is _core.measure
assert not any(name == 'skimage' or name.startswith('skimage.') for name in sys.modules)
'''
    result = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_regionprops_native_identity_and_lookup():
    from slimcv import _core
    assert xx.measure.RegionProperties is _core.measure.RegionProperties
    labels = np.ones((2, 3), dtype=np.int16)
    region, = xx.measure.regionprops(labels, np.arange(6).reshape(2, 3))
    assert type(region) is xx.measure.RegionProperties
    assert region['intensity_mean'] == region.intensity_mean == 2.5


@pytest.mark.parametrize('path', ['filters.rank', 'filters.rank.generic', 'filters.rank.bilateral'])
def test_nested_rank_namespace_import_and_identity(path):
    native = importlib.import_module('slimcv.' + path)
    assert native is importlib.import_module('slimcv.' + path)
    parent, name = path.rsplit('.', 1)
    assert getattr(importlib.import_module('slimcv.' + parent), name) is native
    assert getattr(native, '__file__', None) is None
    if skimage is not None:
        assert native is not importlib.import_module('skimage.' + path)


def test_rank_nested_imports_and_parity():
    from slimcv.filters.rank import mean, geometric_mean, majority, otsu
    from slimcv.filters.rank.generic import maximum
    image = np.arange(25, dtype=np.uint8).reshape(5, 5)
    footprint = np.ones((3, 3), dtype=bool)
    canonical = importlib.import_module('slimcv.filters.rank')
    generic = importlib.import_module('slimcv.filters.rank.generic')
    assert maximum is getattr(generic, 'maximum')
    for fn in (mean, geometric_mean, majority, otsu, maximum):
        res = fn(image, footprint)
        assert res.shape == image.shape and res.dtype == image.dtype
    if skimage is not None:
        from skimage.filters import rank as original_rank
        from skimage.filters.rank.generic import maximum as orig_max
        assert callable(mean) and callable(geometric_mean) and callable(maximum)
        for name in ('mean', 'geometric_mean', 'majority', 'otsu'):
            np.testing.assert_array_equal(
                getattr(canonical, name)(image, footprint),
                getattr(original_rank, name)(image, footprint),
            )
        np.testing.assert_array_equal(maximum(image, footprint), orig_max(image, footprint))


@pytest.mark.parametrize('path', ['filters.not_a_module', 'filters._median',
                                  'coverage.rank', '_core.rank'])
def test_unknown_private_and_native_paths_are_not_intercepted(path):
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module('slimcv.' + path)
    assert 'slimcv.' + path not in sys.modules
