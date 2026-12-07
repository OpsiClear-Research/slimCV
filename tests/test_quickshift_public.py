import inspect

import numpy as np
import pytest
from slimcv import _core, segmentation


def reference(*args, **kwargs):
    return pytest.importorskip("skimage.segmentation").quickshift(*args, **kwargs)


def test_signature():
    fn = segmentation.quickshift
    assert fn.__module__ == "slimcv._core.segmentation"
    for param in inspect.signature(pytest.importorskip("skimage.segmentation").quickshift).parameters:
        assert param in fn.__doc__.splitlines()[0]


@pytest.mark.parametrize(
    'shape,dtype,options',
    [
        ((27, 33, 3), 'uint8', {}),
        ((20, 23, 3), 'float32', {}),
        ((27, 19), 'float64', {'convert2lab': False, 'kernel_size': 2.5, 'rng': 7}),
        ((3, 22, 25), 'float32', {
            'convert2lab': False, 'channel_axis': 0, 'ratio': 0.45, 'kernel_size': 3.1,
            'max_dist': 3.25, 'sigma': 0.85,
        }),
        ((21, 22, 2), 'float64', {'convert2lab': False, 'kernel_size': 1, 'max_dist': 0}),
    ],
)
def test_native(shape, dtype, options):
    random = np.random.default_rng(924)
    image = (random.integers(0, 255, shape, dtype=np.uint8) if dtype == 'uint8'
             else random.random(shape).astype(np.dtype(dtype).newbyteorder('=')))
    result = segmentation.quickshift(image, **options)
    expected = reference(image, **options)
    assert result.dtype == expected.dtype
    np.testing.assert_array_equal(result, expected)


def test_density_ties():
    image = np.ones((44, 45), dtype=np.float32)
    options = {'convert2lab': False, 'rng': 19, 'kernel_size': 2.5, 'max_dist': 7}
    result = segmentation.quickshift(image, **options)
    np.testing.assert_array_equal(result, reference(image, **options))


class ArraySubclass(np.ndarray):
    pass


@pytest.mark.parametrize('variant', ['metadata', 'strided', 'readonly', 'subclass', 'longdouble', 'int16', 'tree'])
def test_unsupported_inputs_raise(variant):
    image = np.random.default_rng(55).random((10, 12, 3))
    if variant == 'metadata':
        image = image.view(np.dtype('f8', metadata={'units': 'test'}))
    elif variant == 'strided':
        image = image[:, ::2]
    elif variant == 'readonly':
        image.flags.writeable = False
    elif variant == 'subclass':
        image = image.view(ArraySubclass)
    elif variant == 'longdouble':
        image = image.astype(np.longdouble)
    elif variant == 'int16':
        image = image.astype(np.int16)
    options = {'return_tree': variant == 'tree', 'kernel_size': 1, 'convert2lab': False}
    with pytest.raises(NotImplementedError, match="quickshift"):
        segmentation.quickshift(image, **options)


def test_native_descriptor_and_storage_guard():
    image = np.zeros((8, 9, 3))
    noise = np.random.default_rng(42).normal(scale=0.00001, size=image.shape[:2])
    alias = image.view(np.dtype('=f8').newbyteorder('='))
    np.testing.assert_array_equal(_core.quickshift_prepared(alias, noise, 5, 10), reference(image))
    for invalid in (
        image.view(np.dtype('f8', metadata={'test': True})),
        image.view(ArraySubclass),
        image.astype(np.longdouble),
    ):
        with pytest.raises(TypeError):
            _core.quickshift_prepared(invalid, noise, 5, 10)
    unsafe_root = np.lib.stride_tricks.as_strided(image, shape=image.shape)
    with pytest.raises(ValueError, match='storage'):
        _core.quickshift_prepared(unsafe_root, noise, 5, 10)
