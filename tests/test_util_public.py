"""Public extension identity and numerical/storage behavior of image utilities."""
import ast
import importlib
import inspect
import re

import numpy as np
import pytest
import slimcv
from slimcv import util

try:
    from skimage import util as reference
except ModuleNotFoundError:
    reference = None

EXPORTS = {
    'util': ('invert img_as_float img_as_float32 img_as_float64 img_as_ubyte img_as_uint img_as_int '
             'img_as_bool dtype_limits view_as_blocks view_as_windows compare_images crop label_points '
             'map_array montage random_noise regular_grid regular_seeds slice_along_axes unique_rows'),
    'exposure': ('adjust_gamma adjust_log adjust_sigmoid rescale_intensity histogram cumulative_distribution '
                 'equalize_hist equalize_adapthist is_low_contrast match_histograms'),
    'registration': 'phase_cross_correlation optical_flow_ilk optical_flow_tvl1',
}


@pytest.mark.parametrize('name', EXPORTS)
def test_native_submodule(name):
    import json
    from pathlib import Path

    ext_spec = json.loads((Path(__file__).resolve().parents[1] / 'spec' / 'extensions.json').read_text(encoding='utf-8'))
    ext_names = {e['api'].rsplit('.', 1)[1] for e in ext_spec['entries'] if e['api'].rsplit('.', 1)[0] == name}
    module = importlib.import_module('slimcv.' + name)
    assert module is getattr(slimcv._core, name) is getattr(slimcv, name)
    assert module.__file__ is None
    assert sorted(set(module.__all__) - ext_names) == sorted(EXPORTS[name].split())
    assert set(module.__all__) <= set(dir(module))
    for entry in module.__all__:
        if entry in ext_names:
            continue
        function = getattr(module, entry)
        assert type(function).__name__ == 'nb_func'
        assert function.__module__ == 'slimcv._core.' + name
        if name == 'util':
            assert getattr(slimcv, entry) is function
        if reference:
            original = getattr(importlib.import_module('skimage.' + name), entry)
            signature = inspect.signature(original)
            template, _, defaults = function.__nb_signature__[0]
            declaration = re.sub(r'\\(\d+)', r'default_\1', template)
            args = ast.parse(declaration + ': pass').body[0].args
            names = [p.arg for p in args.args + args.kwonlyargs]
            if args.kwarg:
                names.append(args.kwarg.arg)
            assert names == list(signature.parameters)
            assert [p.arg for p in args.kwonlyargs] == [
                p.name for p in signature.parameters.values() if p.kind == p.KEYWORD_ONLY]
            assert tuple(defaults or ()) == tuple(
                p.default for p in signature.parameters.values() if p.default is not p.empty)


@pytest.mark.parametrize('dtype', [bool, np.int8, np.uint16, np.int64, np.uint64, np.float16, np.float32, np.float64])
@pytest.mark.parametrize('signed', [False, True])
def test_invert(dtype, signed):
    a = np.array([[0, 1], [0, 1]], dtype=dtype)[:, ::-1]
    expected = (-a if signed else 1 - a) if a.dtype.kind == 'f' else np.bitwise_not(a)
    actual = util.invert(a, signed_float=signed)
    assert actual.dtype == a.dtype
    np.testing.assert_array_equal(actual, expected)
    scalar = np.array(a[0, 0])
    inverted = util.invert(scalar, signed_float=signed)
    assert isinstance(inverted, scalar.dtype.type) and inverted == expected[0, 0]
    if reference:
        np.testing.assert_array_equal(actual, reference.invert(a, signed_float=signed))


def test_complex_and_swapped_invert():
    a = np.array([.25 - .5j, 1 + 1j], dtype=np.complex64)
    for signed in [False, True]:
        result = util.invert(a, signed_float=signed)
        np.testing.assert_array_equal(result, -a if signed else 1-a)
        if reference:
            np.testing.assert_array_equal(result, reference.invert(a, signed_float=signed))
    for dt in ['i2', 'u2', 'f2', 'f4', 'f8']:
        swapped = np.arange(4).astype(np.dtype(dt).newbyteorder('S'))
        with pytest.raises(TypeError):
            util.invert(swapped)
        if swapped.dtype.kind == 'f':
            np.testing.assert_array_equal(util.invert(swapped, signed_float=True), -swapped)


@pytest.mark.parametrize('readonly', [False, True])
@pytest.mark.parametrize('transposed', [False, True])
def test_block_and_window_aliases(readonly, transposed):
    a = np.arange(72).reshape(6, 12)[::-1]
    if transposed:
        a = a.T
    a.flags.writeable = not readonly
    for name, size in [('view_as_blocks', (2, 3)), ('view_as_windows', (2, 3))]:
        args = (a, size) if name.endswith('blocks') else (a, size, (2, 3))
        actual = getattr(util, name)(*args)
        assert np.shares_memory(a, actual)
        assert actual.flags.writeable == a.flags.writeable
        np.testing.assert_array_equal(actual[1, 1], a[2:4, 3:6])
        if reference:
            expected = getattr(reference, name)(*args)
            np.testing.assert_array_equal(actual, expected)
            assert actual.strides == expected.strides
        if not readonly:
            actual[0, 0, 0, 0] = 731
            assert a[0, 0] == 731


def test_numeric_window_shape():
    a = np.arange(30).reshape(5, 6)
    for window in [2.9, np.array([2., 3.])]:
        shape = (2, 2) if np.isscalar(window) else (2, 3)
        actual = util.view_as_windows(a, window, np.array([2, 1]))
        np.testing.assert_array_equal(actual, np.lib.stride_tricks.sliding_window_view(a, shape)[::2])
        if reference:
            np.testing.assert_array_equal(actual, reference.view_as_windows(a, window, (2, 1)))


@pytest.mark.parametrize('copy', [False, True])
@pytest.mark.parametrize('order', ['K', 'C', 'F'])
def test_crop_and_slice(copy, order):
    a = np.arange(7*9*11).reshape(7, 9, 11).T[::-1]
    expected = a[2:-1, 1:, :-2]
    cropped = util.crop(a, [(2, 1), (1, 0), (0, 2)], copy=copy, order=order)
    np.testing.assert_array_equal(cropped, expected)
    assert np.shares_memory(cropped, a) != copy
    if reference:
        ref = reference.crop(a, [(2, 1), (1, 0), (0, 2)], copy=copy, order=order)
        np.testing.assert_array_equal(ref, cropped)
        assert ref.strides == cropped.strides
    sliced = util.slice_along_axes(a, [(-3, -1), (1, 4)], axes=[2, 0], copy=copy)
    np.testing.assert_array_equal(sliced, a[1:4, :, -3:-1])
    assert np.shares_memory(sliced, a) != copy
    assert util.slice_along_axes(a, [], copy=True) is a


@pytest.mark.parametrize('method', ['diff', 'blend', 'checkerboard'])
@pytest.mark.parametrize('dtype', [np.uint8, np.int16, np.float16, np.float32, np.float64])
def test_compare_images(method, dtype):
    a = np.arange(63).astype(dtype).reshape(7, 9)
    b = a[::-1, ::-1]
    options = dict(method=method, n_tiles=(3, 2))
    result = util.compare_images(a, b, **options)
    x, y = (v / np.iinfo(dtype).max if v.dtype.kind in 'iu' else v for v in (a, b))
    if method == 'diff':
        expected = np.abs(y - x)
    elif method == 'blend':
        expected = .5 * (y + x)
    else:
        expected = y.copy()
        for i in range(3):
            for j in range(2):
                if (i + j) % 2 == 0:
                    expected[2*i:2*i+2, 4*j:4*j+4] = x[2*i:2*i+2, 4*j:4*j+4]
    np.testing.assert_allclose(result, expected, atol=1e-15)
    if reference:
        expected = reference.compare_images(a, b, **options)
        assert result.dtype == expected.dtype
        np.testing.assert_array_equal(result, expected)


def test_label_points_and_unique_rows():
    points = np.array([[0, .5], [1.6, 2.8], [0, .2], [1, 2]])
    labels = util.label_points(points, (4, 5))
    expected = np.zeros((4, 5), np.uint64)
    expected[[0, 2, 1], [0, 3, 2]] = [3, 2, 4]
    np.testing.assert_array_equal(labels, expected)
    a = np.array([[0, 1], [4, 1], [0, 1], [0, 2]], np.float32)[::-1]
    result = util.unique_rows(a)
    assert {tuple(row) for row in result} == {(0, 1), (4, 1), (0, 2)}
    if reference:
        np.testing.assert_array_equal(labels, reference.label_points(points, expected.shape))
        np.testing.assert_array_equal(result, reference.unique_rows(a))
    with pytest.raises(ValueError):
        util.unique_rows(np.empty((3, 0), dtype=np.int64))


@pytest.mark.parametrize('dtype', [np.uint8, np.int16, np.float16, np.float32, np.float64, bool])
def test_map_array_strided_output(dtype):
    a = np.array([1, -3, 2, 7, 1], np.int16)
    backing = np.zeros(10, dtype=dtype)
    out = backing[::2]
    keys = np.array([1, -3, 1], np.int16)
    vals = np.array([4, 5, 7], dtype)
    assert util.map_array(a, keys, vals, out=out) is out
    np.testing.assert_array_equal(out, np.array([7, 5, 0, 0, 7], dtype))
    np.testing.assert_array_equal(backing[1::2], 0)
    if reference and dtype != np.float16:
        np.testing.assert_array_equal(out, reference.map_array(a, keys, vals))


@pytest.mark.parametrize('key_dtype,value_dtype', [(np.uint8, np.uint16), (np.uint64, np.uint64)])
def test_map_array_overlapping_input(key_dtype, value_dtype):
    backing = np.arange(8, dtype=value_dtype)
    a = backing.view(key_dtype)[:8]
    keys = np.arange(8, dtype=key_dtype)
    expected = (37 - a).astype(value_dtype)
    assert util.map_array(a, keys, (37 - keys).astype(value_dtype), out=backing) is backing
    np.testing.assert_array_equal(backing, expected)


@pytest.mark.parametrize('axis', [None, -1, 1])
@pytest.mark.parametrize('rescale', [True, False])
def test_montage_grid_fill_and_channels(axis, rescale):
    a = np.arange(3*5*7*(1 if axis is None else 3), dtype=np.uint16)
    a = a.reshape((3, 5, 7) if axis is None else (3, 5, 7, 3))
    if axis == 1:
        a = np.moveaxis(a, -1, 1)
    pristine = a.copy()
    opts = dict(grid_shape=(2, 2), padding_width=1, rescale_intensity=rescale, channel_axis=axis)
    out = util.montage(a, **opts)
    tiles = np.moveaxis(a, axis, -1) if axis is not None else a
    np.testing.assert_array_equal(out[1:6, 1:8], tiles[0])
    np.testing.assert_array_equal(out[7:12, 1:8], tiles[2])
    assert out.dtype == a.dtype and out.shape[:2] == (13, 17)
    if reference:
        np.testing.assert_array_equal(out, reference.montage(pristine, **opts))
        np.testing.assert_array_equal(a, pristine)


@pytest.mark.parametrize('mode,options', [
    ('gaussian', dict(mean=.02, var=.1)), ('speckle', dict(var=.03)), ('localvar', dict()),
    ('poisson', {}), ('salt', dict(amount=.25)), ('pepper', dict(amount=.25)),
    ('s&p', dict(amount=.25, salt_vs_pepper=.7)), ('s&p', dict(amount=1., salt_vs_pepper=0.)),
])
@pytest.mark.parametrize('dtype', [np.uint8, np.float16, np.float32, np.float64])
def test_random_noise_distribution_and_rng_state(mode, options, dtype):
    a = np.arange(63, dtype=np.uint8).reshape(7, 9)
    if dtype != np.uint8:
        a = ((a.astype(dtype) - 12) / 64).astype(dtype)
    rng = np.random.default_rng(81)
    result = util.random_noise(a, mode=mode, rng=rng, **options)
    assert result.shape == a.shape and np.all(np.isfinite(result))
    assert result.min() >= (-1 if a.min() < 0 else 0) and result.max() <= 1
    again = np.random.default_rng(81)
    x = a.astype(np.float64) * (1. / 255) if dtype == np.uint8 else a
    low = -1. if np.min(x) < 0 else 0.
    if mode in ('gaussian', 'speckle'):
        noise = again.normal(options.get('mean', 0), np.sqrt(options['var']), x.shape)
        expected = x + (noise if mode == 'gaussian' else x * noise)
    elif mode == 'localvar':
        expected = x + again.normal(0, np.sqrt(np.full_like(x, .01)))
    elif mode == 'poisson':
        levels = 2 ** np.ceil(np.log2(np.unique(x).size))
        positive = (x + 1.) / (x.max() + 1.) if low < 0 else x
        expected = again.poisson(positive * levels) / levels
        if low < 0:
            expected = expected * (x.max() + 1.) - 1.
    else:
        def mask(probability):
            if probability in (0, 1):
                return np.full(x.shape, bool(probability))
            return again.random(x.shape) <= probability

        flip = mask(options['amount'])
        salt = mask(options.get('salt_vs_pepper', float(mode == 'salt')))
        expected = x.copy()
        expected[flip & salt], expected[flip & ~salt] = 1, low
    expected = np.clip(expected, low, 1.)
    np.testing.assert_array_equal(result, expected)
    assert result.dtype == expected.dtype
    assert rng.random() == again.random()
    if reference:
        np.testing.assert_array_equal(result, reference.random_noise(a, mode=mode, rng=81, **options))


def test_invalid_util_arguments():
    a = np.zeros((4, 6), np.uint8)
    for function, args in [(util.view_as_blocks, (a, (3, 3))), (util.view_as_windows, (a, (5, 2))),
                           (util.compare_images, (a, a.T)), (util.crop, (a, (1, 2, 3))),
                           (util.label_points, (np.array([[-1, 0]]), a.shape)),
                           (util.slice_along_axes, (a, [(2, 1)])), (util.unique_rows, (a[0],))]:
        with pytest.raises((TypeError, ValueError)):
            function(*args)
    with pytest.raises(ValueError):
        util.random_noise(a, rng=17, unknown_option=1)
