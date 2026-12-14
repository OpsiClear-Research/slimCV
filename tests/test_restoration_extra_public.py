"""Live scikit-image 0.26 public contracts for the restoration leaf."""

import inspect

import numpy as np
import pytest
import slimcv as xx
from slimcv import restoration as native


@pytest.fixture
def original():
    return pytest.importorskip("skimage.restoration")


def compare(actual, expected, **tolerance):
    assert type(actual) is type(expected)
    assert actual.dtype == expected.dtype
    assert actual.dtype.metadata == expected.dtype.metadata
    assert actual.shape == expected.shape
    assert actual.strides == expected.strides
    assert actual.flags.owndata == expected.flags.owndata
    assert actual.flags.writeable == expected.flags.writeable
    np.testing.assert_allclose(actual, expected, **tolerance)


@pytest.mark.parametrize('name', (
    'wiener', 'unsupervised_wiener', 'denoise_invariant', 'calibrate_denoiser', 'cycle_spin'
))
def test_signature(original, name):
    fn = getattr(native, name)
    assert fn.__module__ == 'slimcv._core.restoration'
    assert all(key in fn.__doc__.splitlines()[0] for key in inspect.signature(getattr(original, name)).parameters)


@pytest.mark.parametrize('dtype', [np.float16, np.float32, np.float64, np.int16, 'longlong', '>f4'])
@pytest.mark.parametrize('shape', [(9, 13), (6, 9, 10)])
def test_wiener_array_and_dtype(original, dtype, shape):
    source = np.random.default_rng(3).normal(size=shape)
    image = (source * 12).astype(np.dtype(dtype, metadata={'source': 'tag'}))[..., ::-1]
    psf = np.ones((3,) * len(shape)) / 3**len(shape)
    compare(native.wiener(image, psf, 0.16), original.wiener(image, psf, 0.16),
            rtol=5e-5, atol=3e-6)


@pytest.mark.parametrize('transfer', [False, True])
def test_wiener_supplied_regularizer(original, transfer):
    from skimage.restoration.uft import ir2tf

    image = np.arange(13 * 14, dtype=np.float64).reshape(13, 14) / 128
    psf = np.array([[0.3, 0.1], [0.1, 0.5]])
    reg = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=np.float32)
    if transfer:
        psf, reg = (ir2tf(value, image.shape) for value in (psf, reg))
    compare(native.wiener(image, psf, 0.5, reg=reg, clip=False),
            original.wiener(image, psf, 0.5, reg=reg, clip=False), atol=1e-7)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('shape', [(17, 19), (11, 20)])
def test_gibbs_chains_and_generator_state(original, dtype, shape):
    image = np.random.default_rng(4).random(shape).astype(dtype)
    kernel = np.ones((3, 3), dtype=dtype) / 9
    params = {'max_num_iter': 12, 'burnin': 3, 'min_num_iter': 5, 'threshold': 0}
    rng = np.random.default_rng(25)
    reference_rng = np.random.default_rng(25)
    actual, chains = native.unsupervised_wiener(image, kernel, user_params=params, rng=rng)
    expected, reference = original.unsupervised_wiener(
        image, kernel, user_params=params, rng=reference_rng
    )
    compare(actual, expected, rtol=4e-5, atol=2e-6)
    assert tuple(chains) == tuple(reference)
    for key in chains:
        assert len(chains[key]) == params['max_num_iter'] + 1
        np.testing.assert_allclose(chains[key], reference[key], rtol=4e-6)
    assert rng.bit_generator.state == reference_rng.bit_generator.state


def _scale(image, *, weight=1, channel_axis=None):
    return image * weight


@pytest.mark.parametrize('dtype', [np.float16, np.float32, np.float64, np.uint8])
@pytest.mark.parametrize('channel_axis,shape', [(None, (3, 1, 11)), (-1, (7, 11, 3))])
def test_j_invariant_masks_dtype_and_callback(original, dtype, channel_axis, shape):
    image = np.asfortranarray(np.arange(np.prod(shape)).reshape(shape)).astype(
        np.dtype(dtype, metadata={'payload': 9})
    )
    kwargs = dict(weight=0.7, channel_axis=channel_axis)
    snapshots = []

    def callback(value, **options):
        snapshots.append(value.copy())
        return _scale(value, **options)

    spatial_shape = shape if channel_axis is None else shape[:-1]
    masks = [np.indices(spatial_shape).sum(axis=0) % 3 == 0,
             (slice(1, None, 2),) * len(spatial_shape)]
    actual = native.denoise_invariant(image, callback, masks=iter(masks), denoiser_kwargs=kwargs)
    native_snapshots = snapshots[:]
    snapshots.clear()
    expected = original.denoise_invariant(image, callback, masks=masks, denoiser_kwargs=kwargs)
    compare(actual, expected, atol=0, rtol=0)
    assert len(native_snapshots) == len(snapshots) == len(masks)
    for a, b in zip(native_snapshots, snapshots):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize('approximate', [True, False])
@pytest.mark.parametrize('dtype', [np.uint8, np.float16, np.float32])
def test_calibration_search_and_returned_partial(original, dtype, approximate):
    image = np.arange(147, dtype=np.float64).reshape(7, 21).astype(dtype)
    params = {'weight': [0.3, 0.5, 0.7, 0.9], 'channel_axis': [None]}
    args = dict(stride=2, approximate_loss=approximate, extra_output=True)
    actual, (settings, losses) = native.calibrate_denoiser(image, _scale, params, **args)
    expected, (ref_settings, ref_losses) = original.calibrate_denoiser(image, _scale, params, **args)
    assert settings == ref_settings
    assert actual.keywords == expected.keywords
    np.testing.assert_allclose(losses, ref_losses, atol=0, rtol=0)
    compare(actual(image), expected(image), atol=0, rtol=0)


@pytest.mark.parametrize('channel_axis,shape', [(None, (13, 17)), (-1, (9, 14, 3)), (0, (3, 9, 14))])
@pytest.mark.parametrize('tagged', [False, True])
def test_cycle_spin_order_shift_steps_and_layout(original, channel_axis, shape, tagged):
    image = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    if tagged:
        image = image.view(np.dtype('f4', metadata={'source': 'test'}))
    calls = []

    def callback(x, offset):
        calls.append(x[0, 0].copy())
        x[0] += offset
        return x

    options = dict(max_shifts=(4, 2), shift_steps=(2, 1), workers=1, channel_axis=channel_axis,
                   func_kw={'offset': 3})
    actual = native.cycle_spin(image, callback, **options)
    native_calls = calls[:]
    calls.clear()
    expected = original.cycle_spin(image, callback, **options)
    compare(actual, expected, atol=0, rtol=0)
    np.testing.assert_array_equal(native_calls, calls)
    assert len(calls) == 9


def test_cycle_numpy_integer_error_and_validation(original):
    image = np.arange(15).reshape(3, 5)
    for function in (original.cycle_spin, native.cycle_spin):
        with pytest.raises(TypeError, match='Cannot cast'):
            function(image, lambda value: value, 1, workers=1)
        with pytest.raises(ValueError, match='shift_steps must all be'):
            function(image, lambda value: value, 1, shift_steps=0, workers=1)


def test_cycle_deprecated_worker_alias(original):
    image = np.arange(15, dtype=np.float64).reshape(3, 5)
    results = []
    messages = []
    for function in (original.cycle_spin, native.cycle_spin):
        with pytest.warns(FutureWarning) as recorded:
            results.append(function(image, _scale, 1, 1, 1, {'weight': 0.5}))
        messages.append(str(recorded[0].message))
        with pytest.warns(FutureWarning), pytest.raises(ValueError, match='conflicting values'):
            function(image, _scale, 1, num_workers=1, workers=None)
    compare(*results, atol=0, rtol=0)
    assert messages[0] == messages[1]


@pytest.mark.parametrize('cycle', [False, True])
def test_callback_retained_views_and_live_mutations(original, cycle):
    def run(api):
        image = np.arange(6, dtype=np.float32).reshape(2, 3)
        options = {'offset': 1}
        retained = []

        def callback(value, offset):
            value[0] += offset
            retained.append(value[:, 1:])
            image[1, 1] += 2
            options['offset'] += 1
            return value[:, ::-1] if len(retained) % 2 else value.view()

        if cycle:
            # Both offsets wrap, but every occurrence still invokes Python.
            out = api.cycle_spin(image, callback, (4, 6), (2, 3), func_kw=options, workers=1)
        else:
            # Includes empty masks; interpolation precedes all source mutations.
            out = api.denoise_invariant(image, callback, stride=4, denoiser_kwargs=options)
        return out, retained

    actual, kept = run(native)
    expected, reference = run(original)
    compare(actual, expected, rtol=0, atol=0)
    assert len(kept) == len(reference) == (9 if cycle else 16)
    for view, ref in zip(kept, reference):
        np.testing.assert_array_equal(view, ref)
        assert not np.shares_memory(view, actual)
    kept[0][:] = -1
    np.testing.assert_array_equal(kept[-1], reference[-1])


def test_replaced_tv_callable_is_not_a_native_solver(monkeypatch):
    image = np.zeros((2, 2), dtype=np.float64)
    calls = iter(range(8))

    def callback(value):
        return np.full_like(value, next(calls))

    monkeypatch.setattr(native, 'denoise_tv_chambolle', callback)
    actual = native.denoise_invariant(image, native.denoise_tv_chambolle, stride=2)
    np.testing.assert_array_equal(actual, [[0, 1], [2, 3]])
    actual = native.cycle_spin(image, native.denoise_tv_chambolle, 1, workers=1)
    np.testing.assert_array_equal(actual, np.full_like(image, 5.5))


def test_cycle_spin_result_shape_uses_unreduced_shift(original):
    image = np.arange(6, dtype=np.float32).reshape(2, 3)

    def transpose(value):
        return value.T.astype(np.float64, order='C')

    options = dict(max_shifts=(4, 6), shift_steps=(2, 3), workers=1)
    compare(native.cycle_spin(image, transpose, **options),
            original.cycle_spin(image, transpose, **options), rtol=0, atol=0)


def test_cycle_spin_accumulation_stops_at_numpy_error():
    values = iter([np.finfo(np.float32).max, np.finfo(np.float32).max, 3])

    def callback(value):
        return np.full_like(value, next(values))

    with np.errstate(over='raise'), pytest.raises(FloatingPointError, match='overflow'):
        native.cycle_spin(np.zeros((3, 5), dtype=np.float32), callback, 1, workers=1)
    assert next(values) == 3


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('shape,stride,steps,iterations,threads', [
    ((1, 3), 4, (1, 3), 5, 1),
    ((9, 11), 1, (1, 1), 1, 3),
    ((35, 67), 3, (1, 1), 11, 1),
    ((33, 64), 2, (1, 64), 200, 3),
])
def test_chambolle_batches_preserve_solver_words(dtype, shape, stride, steps, iterations, threads):
    image = np.random.default_rng(9).random(shape, dtype=dtype)
    image[::2, ::3] = -0.0
    kwargs = {'weight': 0.1, 'max_num_iter': iterations}
    denoise = native.denoise_tv_chambolle

    def separate(value, **options):
        return denoise(value, **options)

    def invariant(fn):
        return native.denoise_invariant(image, fn, stride=stride, denoiser_kwargs=kwargs)

    def cycle(fn):
        return native.cycle_spin(image, fn, (2 * steps[0], 3 * steps[1]), steps,
                                 func_kw=kwargs, workers=threads)

    before = xx.get_num_threads()
    try:
        try:
            xx.set_num_threads(threads)
        except ValueError as error:
            assert 'no OpenMP support' in str(error)
        for operation in (invariant, cycle):
            actual, expected = operation(denoise), operation(separate)
            compare(actual, expected, atol=0, rtol=0)
            assert actual.tobytes() == expected.tobytes()
    finally:
        xx.set_num_threads(before)


@pytest.mark.parametrize('denoiser', [native.denoise_tv_chambolle, native.denoise_tv_bregman])
def test_calibration_compact_workspace_resets_between_weights(denoiser):
    image = np.random.default_rng(17).random((11, 13), dtype=np.float32)
    params = {'weight': [0.2, 0.7], 'max_num_iter': [5]}

    def callback(value, **options):
        return denoiser(value, **options)

    def calibrate(fn):
        return native.calibrate_denoiser(image, fn, params, stride=3, extra_output=True)

    selected, (settings, losses) = calibrate(denoiser)
    expected, (expected_settings, expected_losses) = calibrate(callback)
    assert settings == expected_settings
    np.testing.assert_array_equal(losses, expected_losses)
    compare(selected(image), expected(image), atol=0, rtol=0)


def test_cycle_tv_restores_leading_channel_axis():
    image = np.asfortranarray(np.arange(10, dtype=np.float64).reshape(2, 5))
    kwargs = {'max_num_iter': 3}
    actual = native.cycle_spin(image, native.denoise_tv_chambolle, 4, channel_axis=0,
                               func_kw=kwargs, workers=1)
    expected = np.zeros_like(image.T)
    for shift in range(5):
        shifted = np.roll(image.T, shift, axis=0)
        denoised = native.denoise_tv_chambolle(shifted, **kwargs)
        expected += np.roll(denoised, -shift, axis=0)
    expected /= 5
    compare(actual, expected.T, rtol=0, atol=0)


def test_global_fft_worker_snapshot(original):
    image = np.random.default_rng(8).normal(size=(128, 155))
    psf = np.full((5, 5), 0.04)
    original_workers = xx.get_num_threads()
    assert original_workers == 1
    try:
        try:
            xx.set_num_threads(2)
        except ValueError as error:
            # Minimum serial builds verify their existing worker rejection.
            assert 'no OpenMP support' in str(error)
        np.testing.assert_allclose(native.wiener(image, psf, 0.3),
                                   original.wiener(image, psf, 0.3), atol=2e-12)
    finally:
        xx.set_num_threads(original_workers)


def test_complex_wiener_unsupported():
    image = np.arange(80, dtype=np.float64).reshape(8, 10) / 80
    psf = np.ones((3, 3)) / 9
    with pytest.raises(NotImplementedError, match='restoration.wiener'):
        native.wiener(image, psf, 0.2, is_real=False)


def test_standalone_restoration_geometry_and_filters():
    rows, cols = np.indices((5, 5)) - 2
    squared = rows**2 + cols**2
    expected = np.where(squared <= 4, np.sqrt(np.maximum(0, 4 - squared)), np.inf)
    np.testing.assert_array_equal(native.ball_kernel(2, 2), expected)
    np.testing.assert_array_equal(native.ellipsoid_kernel((5, 5), 2), expected)
    flat = np.full((13, 17), 0.5)
    np.testing.assert_array_equal(native.rolling_ball(flat, radius=2), flat)
    np.testing.assert_array_equal(native.denoise_bilateral(flat), flat)
    np.testing.assert_array_equal(native.denoise_tv_chambolle(flat), flat)
    np.testing.assert_allclose(native.denoise_tv_bregman(flat, max_num_iter=20), flat, atol=0.05)


def test_standalone_denoiser_composition():
    image = np.random.default_rng(12).random((9, 11))
    psf = np.zeros((3, 3))
    psf[1, 1] = 1
    np.testing.assert_allclose(native.wiener(image, psf, 0), image, atol=1e-14)
    np.testing.assert_allclose(native.cycle_spin(image, lambda x: x, 2, workers=1), image)
    kwargs = {"max_num_iter": 3}
    for denoiser in (native.denoise_tv_chambolle, native.denoise_tv_bregman):
        fused = native.denoise_invariant(image, denoiser, stride=2, denoiser_kwargs=kwargs)
        separate = native.denoise_invariant(image, lambda x, **kw: denoiser(x, **kw),
                                            stride=2, denoiser_kwargs=kwargs)
        np.testing.assert_allclose(fused, separate, rtol=1e-12, atol=1e-15)
        fused = native.cycle_spin(image, denoiser, 1, workers=1, func_kw=kwargs)
        separate = native.cycle_spin(image, lambda x: denoiser(x, **kwargs), 1, workers=1)
        np.testing.assert_allclose(fused, separate, rtol=1e-12, atol=1e-15)
