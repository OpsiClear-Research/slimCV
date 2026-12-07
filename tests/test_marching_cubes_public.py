"""Ordered isosurfaces, including every nontrivial single-cube sign pattern."""
import hashlib
import importlib.util
import numpy as np
import pytest
from numpy.testing import assert_array_equal
from slimcv import measure

if importlib.util.find_spec('skimage'):
    from skimage import measure as reference
else:
    reference = None


def fingerprint(mesh, digest):
    for array in mesh:
        digest.update(array.dtype.str.encode())
        digest.update(np.asarray(array.shape, dtype='<i8').tobytes())
        digest.update(array.tobytes())


def assert_mesh(actual, expected):
    assert len(actual) == len(expected) == 4
    for a, e in zip(actual, expected):
        assert a.dtype == e.dtype
        assert_array_equal(a, e)


def cube_signs(method):
    rng = np.random.default_rng(123)
    for index in range(1, 255):
        signs = np.array([1 if index & (1 << k) else -1 for k in range(8)])
        volume = (signs * rng.uniform(.1, 2, size=8)).reshape(2, 2, 2).astype(np.float32)
        yield volume, 0, dict(method=method)


def masked_volume(method, step, allow_degenerate):
    z, y, x = np.ogrid[-6:7, -7:8, -8:9]
    volume = (z*z + 2*y*y + 3*x*x).astype(np.float32).transpose(2, 0, 1)
    mask = np.array(volume < 60, dtype='uint8', order='C')[:, :, ::-1]
    return volume, 35, dict(method=method, step_size=step, allow_degenerate=allow_degenerate,
                            gradient_direction='ascent', spacing=(.5, 2, 1.25), mask=mask)


def check_meshes(cases, expected_digest):
    digest = hashlib.sha256()
    for volume, level, options in cases:
        actual = measure.marching_cubes(volume, level, **options)
        if reference:
            assert_mesh(actual, reference.marching_cubes(volume, level, **options))
        fingerprint(actual, digest)
    assert digest.hexdigest() == expected_digest


# Digests cover dtype, shape and every output word from scikit-image 0.26.
GOLDEN = {'lewiner': '020c4789213f763f5ad21917f14d7ef7b5324cf0e2023071a15232e1609bd1ce',
 ('lewiner', 1, True): '5dc7473ad14b16c33247e1e44ee0017454334d573551c08ba0a7932898754f63',
 ('lewiner', 1, False): 'c06c48b1d20c2c076ce3ca5c1873a0718eaf8cbd131148e0f18403e3bf7489de',
 ('lewiner', 2, True): '9be57190e2a4efdc34f7b9b9c87ed6eaf8d7ccda0939d1951b28bc3efabf6704',
 ('lewiner', 2, False): '0d0aacb4547dad9b43230798a017af4df0f72f2b984b4f995f6aa8c3b32e2a5b',
 ('lewiner', 3, True): 'aac9489341b1bc3b6c144f0a5595557180e3ea7430a671525d002c8255126352',
 ('lewiner', 3, False): 'd9ae39da09079c0bcc16690ca9fa0e021f8722e361494eed91c99064184749a9',
 'lorensen': '5697eabd67e216da85c969da72303e9b09c2d6bf6c45696de07e9cb158590a75',
 ('lorensen', 1, True): '5dc7473ad14b16c33247e1e44ee0017454334d573551c08ba0a7932898754f63',
 ('lorensen', 1, False): 'c06c48b1d20c2c076ce3ca5c1873a0718eaf8cbd131148e0f18403e3bf7489de',
 ('lorensen', 2, True): '9be57190e2a4efdc34f7b9b9c87ed6eaf8d7ccda0939d1951b28bc3efabf6704',
 ('lorensen', 2, False): '0d0aacb4547dad9b43230798a017af4df0f72f2b984b4f995f6aa8c3b32e2a5b',
 ('lorensen', 3, True): 'aac9489341b1bc3b6c144f0a5595557180e3ea7430a671525d002c8255126352',
 ('lorensen', 3, False): 'd9ae39da09079c0bcc16690ca9fa0e021f8722e361494eed91c99064184749a9',
 'cuboid': 'b0f15cec42e2b2248877b9512e078127b68cc880e4594531d30eef08b2dce543'}


@pytest.mark.parametrize('method', ['lewiner', 'lorensen'])
def test_all_cube_signs(method):
    check_meshes(cube_signs(method), GOLDEN[method])


@pytest.mark.parametrize('method', ['lewiner', 'lorensen'])
@pytest.mark.parametrize('step', [1, 2, 3])
@pytest.mark.parametrize('allow_degenerate', [True, False])
def test_ordered_mesh(method, step, allow_degenerate):
    args = method, step, allow_degenerate
    check_meshes([masked_volume(*args)], GOLDEN[args])


@pytest.mark.parametrize('dtype', ['float64', 'uint16', '>f4', 'bool', np.dtype('f4', metadata={'unit': 'voxel'})])
def test_default_level_dtypes(dtype):
    volume = np.zeros((7, 8, 9), dtype=dtype)
    volume[2:5, 3:6, 3:7] = 1
    check_meshes([(volume, None, {})], GOLDEN['cuboid'])


@pytest.mark.parametrize('options, error', [
    ({'method': 'unknown'}, ValueError), ({'spacing': (1, 2)}, ValueError),
    ({'level': 7}, ValueError), ({'step_size': 0}, ValueError),
    ({'gradient_direction': 'sideways'}, ValueError),
    ({'mask': np.zeros((2, 2, 2), bool)}, ValueError), ({'step_size': 4}, RuntimeError),
])
def test_errors(options, error):
    volume = np.zeros((4, 4, 4), np.float32)
    volume[1, 1, 1] = 1
    with pytest.raises(error) as actual:
        measure.marching_cubes(volume, **options)
    if reference:
        with pytest.raises(error) as upstream:
            reference.marching_cubes(volume, **options)
        assert str(actual.value) == str(upstream.value)


def test_pipeline_storage_owners():
    volume = np.zeros((4, 4, 4), np.float32)
    volume[1:3, 1:3, 1:3] = 1
    output = measure.marching_cubes(volume)
    assert not any(np.shares_memory(array, volume) for array in output)
    assert output[0].base.flags.owndata and output[2].base.flags.owndata
    if reference:
        assert_mesh(output, reference.marching_cubes(volume))


@pytest.mark.parametrize('connected', ['low', 'high'])
@pytest.mark.parametrize('orientation', ['low', 'high'])
@pytest.mark.parametrize('shape', [(5, 6), (365, 365)])
def test_contours_with_mask_and_nans(shape, connected, orientation):
    a = np.zeros(shape)
    a[1:4, 1:3] = [[1, 0], [0, 1], [1, 1]]
    a[-1, -1] = np.nan
    mask = np.ones(shape, bool)
    mask[1, 2] = False
    options = dict(mask=mask, fully_connected=connected, positive_orientation=orientation)
    contours = measure.find_contours(a, .5, **options)
    assert contours and all(p.ndim == 2 and p.shape[1] == 2 for p in contours)
    if reference:
        expected = reference.find_contours(a, .5, **options)
        assert len(contours) == len(expected)
        for actual, original in zip(contours, expected):
            assert_array_equal(actual, original)


def test_contour_reference_cases():
    if __package__:
        from .find_contours_cases import cases
        from .find_contours_comparison import assert_contours_equal
    else:
        from find_contours_cases import cases
        from find_contours_comparison import assert_contours_equal
    import warnings

    digest = hashlib.sha256()
    for name, image, options, _ in cases(np):
        digest.update(name.encode())
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            try:
                contours = measure.find_contours(image, **options)
            except (TypeError, ValueError) as error:
                digest.update(type(error).__name__.encode())
                if reference:
                    with pytest.raises(type(error)) as original:
                        reference.find_contours(image, **options)
                    assert str(error) == str(original.value)
            else:
                fingerprint(contours, digest)
                if reference:
                    assert_contours_equal(contours, reference.find_contours(image, **options))
    assert digest.hexdigest() == 'd6a57e18b806f77fad307989f68bdd27a25005c5d46f445786fe19b11d793f69'
