"""Native exposure correction contracts against scikit-image 0.26."""
import warnings
import numpy as np
import pytest
try:
    from skimage import exposure as original
except ModuleNotFoundError:
    original = None
import slimcv as xx


def _bounds(a):
    if a.dtype.kind in 'ui':
        info = np.iinfo(a.dtype)
        return info.min, info.max
    return (0, 1) if a.dtype.kind == 'b' else (-1, 1)


def _numpy_expected(name, image, **kwargs):
    a = image
    if name.startswith('adjust_'):
        if np.any(a < 0):
            raise ValueError('non-negative image required')
        scale = float(_bounds(a)[1])
        gain = kwargs.get('gain', 10 if name == 'adjust_sigmoid' else 1)
        inv = kwargs.get('inv', False)
        x = a / scale
        if name == 'adjust_gamma':
            gamma = kwargs.get('gamma', 1)
            if a.dtype == np.uint8:
                lut = np.minimum(np.rint((255 * gain) * np.linspace(0, 1, 256)**gamma), 255)
                return lut.astype(a.dtype)[a]
            y = x**gamma * scale * gain
        elif name == 'adjust_log':
            y = ((2**x - 1) if inv else np.log2(1 + x)) * scale * gain
        else:
            curve = 1 / (1 + np.exp(gain * (kwargs.get('cutoff', 0.5) - x)))
            y = ((1 - curve) if inv else curve) * scale
        return y.astype(a.dtype)
    if name == 'rescale_intensity':
        def bounds(spec, positive):
            if spec == 'image':
                return float(a.min()), float(a.max())
            if spec == 'dtype':
                lo, hi = _bounds(a)
                return (0. if positive else float(lo)), float(hi)
            return spec
        low, high = bounds(kwargs.get('in_range', 'image'), False)
        out = kwargs.get('out_range', 'dtype')
        bottom, top = bounds(out, low >= 0)
        if any(np.isnan(x) for x in (low, high, bottom, top)):
            warnings.warn('intensity levels are NaN', UserWarning)
        clipped = np.clip(a, low, high)
        result = ((clipped - low) / (high - low)) * (top - bottom) + bottom if low != high else np.clip(clipped, bottom, top)
        dtype = a.dtype if isinstance(out, str) else np.float32 if a.dtype.kind == 'f' and a.itemsize <= 4 else np.float64
        return result.astype(dtype)
    mask = kwargs.get('mask')
    data = a if mask is None else a[np.asarray(mask, dtype=bool)]
    axis = kwargs.get('channel_axis')
    if data.ndim == 3 and data.shape[-1] < 4 and axis is None:
        warnings.warn('This might be a color image.', UserWarning)
    samples = [data] if axis is None else np.moveaxis(data, axis, 0)
    bounds = _bounds(data) if kwargs.get('source_range') == 'dtype' else (data.min(), data.max())
    counts = []
    for sample in samples:
        if data.dtype.kind in 'ui':
            low, high = map(int, bounds)
            centers = np.arange(low, high + 1)
            h = np.bincount(sample.ravel().astype(np.int64) - low, minlength=high - low + 1)
        else:
            h, edges = np.histogram(sample, bins=kwargs.get('nbins', 256), range=bounds)
            centers = (edges[1:] + edges[:-1]) / 2
        counts.append(h / h.sum() if kwargs.get('normalize') else h)
    if name == 'histogram':
        return (counts[0] if axis is None else np.stack(counts)), centers
    dt = np.float32 if a.dtype.kind == 'f' and a.itemsize <= 4 else np.float64
    cdf = (counts[0].cumsum() / counts[0].sum()).astype(dt)
    if name == 'cumulative_distribution':
        return cdf, centers
    return np.interp(a.ravel(), centers, cdf).reshape(a.shape).astype(dt)


def expected_call(name, a, **options):
    return getattr(original, name)(a, **options) if original else _numpy_expected(name, a, **options)


@pytest.fixture(autouse=True, params=[1, 4])
def configuration(request):
    previous = xx.get_num_threads()
    xx.set_num_threads(request.param)
    try:
        yield
    finally:
        xx.set_num_threads(previous)


def compare(name, image, **kwargs):
    actual = getattr(xx.exposure, name)(image, **kwargs)
    expected = expected_call(name, image, **kwargs)
    assert actual.dtype == expected.dtype
    if image.dtype == np.uint8:
        np.testing.assert_array_equal(actual, expected)
    else:
        tol = 2e-6 if image.dtype == np.float32 else 2e-13
        np.testing.assert_allclose(actual, expected, rtol=tol, atol=tol)


@pytest.mark.parametrize('gamma', [0, 0.1, 0.5, 1, 1.3, 2, 3.7, 10])
@pytest.mark.parametrize('gain', [0, 0.3, 1, 2.5])
def test_all_gamma_uint8_values(gamma, gain):
    compare('adjust_gamma', np.arange(256, dtype=np.uint8).reshape(16, 16), gamma=gamma, gain=gain)


@pytest.mark.parametrize('gain', [0, 0.1, 0.5, 1])
@pytest.mark.parametrize('inv', [False, True])
def test_all_log_uint8_values(gain, inv):
    compare('adjust_log', np.arange(256, dtype=np.uint8).reshape(16, 16), gain=gain, inv=inv)


@pytest.mark.parametrize('gain', [0, 1, 10, 40])
@pytest.mark.parametrize('cutoff', [-0.5, 0, 0.3, 0.5, 1, 1.5])
@pytest.mark.parametrize('inv', [False, True])
def test_all_sigmoid_uint8_values(gain, cutoff, inv):
    compare('adjust_sigmoid', np.arange(256, dtype=np.uint8).reshape(16, 16), gain=gain, cutoff=cutoff, inv=inv)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('name,options', [
    ('adjust_gamma', {'gamma': 0.3, 'gain': 1.7}),
    ('adjust_gamma', {'gamma': 2, 'gain': 0}),
    ('adjust_log', {'gain': 1.9}), ('adjust_log', {'gain': 0.7, 'inv': True}),
    ('adjust_sigmoid', {'gain': 7, 'cutoff': 0.3}),
    ('adjust_sigmoid', {'gain': 7, 'cutoff': 0.7, 'inv': True}),
])
def test_float_ranges_strides_and_no_mutation(dtype, name, options):
    a = np.random.default_rng(43).uniform(0, 3, (51, 67)).astype(dtype).T[::-1, ::2]
    before = a.copy()
    compare(name, a, **options)
    np.testing.assert_array_equal(a, before)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('name', ['adjust_gamma', 'adjust_log', 'adjust_sigmoid'])
def test_negative_inputs(dtype, name):
    a = np.array([[0, 1, -1]], dtype=dtype)
    with pytest.raises(ValueError, match='non-negative'):
        getattr(xx.exposure, name)(a)
    with pytest.raises(ValueError, match='non-negative'):
        expected_call(name, a)


def test_log_gain_above_one():
    compare('adjust_log', np.arange(256, dtype=np.uint8).reshape(16, 16), gain=2)


def test_exposure_pipeline_hot_swap():
    a = np.random.default_rng(0).integers(0, 256, (519, 521), dtype=np.uint8)
    expected = expected_call('adjust_log', expected_call('adjust_gamma', a, gamma=0.7), inv=True)
    actual = xx.exposure.adjust_log(xx.exposure.adjust_gamma(a, 0.7), inv=True)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('dtype', [np.uint8, np.float32, np.float64])
@pytest.mark.parametrize('shape', [(), (17,), (3, 5, 7), (2, 3, 5, 7)])
@pytest.mark.parametrize('name', ['adjust_gamma', 'adjust_log', 'adjust_sigmoid', 'rescale_intensity'])
def test_pointwise_dimensions(dtype, shape, name):
    a = np.random.default_rng(42).integers(0, 256, shape, dtype=np.uint8)
    if dtype != np.uint8:
        a = (a/255).astype(dtype)
    a = np.asarray(a)
    compare(name, a)
    if not a.ndim:
        assert isinstance(getattr(xx.exposure, name)(a), a.dtype.type)


@pytest.mark.parametrize('dtype', [np.uint8, np.float32, np.float64])
@pytest.mark.parametrize('in_range', ['image', 'dtype', (0, 0.7), (0.7, 0), (12, 190)])
@pytest.mark.parametrize('out_range', ['image', 'dtype', (0, 0.7), (0.7, 0), (-2, 4)])
def test_rescale_ranges(dtype, in_range, out_range):
    a = np.arange(256, dtype=np.uint8).reshape(16, 16)
    if dtype != np.uint8:
        a = (a/255).astype(dtype)
        a -= dtype(0.3)
    compare('rescale_intensity', a, in_range=in_range, out_range=out_range)


@pytest.mark.parametrize('value', [0, 0.3, 1, 130])
@pytest.mark.parametrize('dtype', [np.uint8, np.float32, np.float64])
def test_rescale_constants(value, dtype):
    a = np.full((17, 19), value, dtype=dtype)
    compare('rescale_intensity', a)
    compare('rescale_intensity', a, out_range=(0, 0.7))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_rescale_nan_behavior_and_warning(dtype):
    a = np.ones((7, 13), dtype=dtype)
    a[2, 3] = np.nan
    with pytest.warns(UserWarning, match='intensity levels are NaN'):
        expected = expected_call('rescale_intensity', a)
    with pytest.warns(UserWarning, match='intensity levels are NaN'):
        actual = xx.exposure.rescale_intensity(a)
    np.testing.assert_array_equal(actual, expected)
    compare('rescale_intensity', a, in_range=(0, 2), out_range=(0, 1))


@pytest.mark.parametrize('source_range', ['image', 'dtype'])
@pytest.mark.parametrize('normalize', [False, True])
@pytest.mark.parametrize('shape', [(1,), (17, 19), (519, 521)])
def test_histogram_exact_counts_centers_dtype(source_range, normalize, shape):
    a = np.random.default_rng(77).integers(11, 177, shape, dtype=np.uint8)
    actual = xx.exposure.histogram(a, nbins=3, source_range=source_range, normalize=normalize)
    expected = expected_call('histogram', a, nbins=3, source_range=source_range, normalize=normalize)
    for left, right in zip(actual, expected):
        assert left.dtype == right.dtype
        np.testing.assert_array_equal(left, right)


@pytest.mark.parametrize('pattern', ['constant', 'binary', 'ramp', 'random'])
def test_equalization_and_cdf(pattern):
    rng = np.random.default_rng(11)
    a = {'constant': np.full((519, 521), 17, np.uint8),
         'binary': rng.integers(0, 2, (519, 521), dtype=np.uint8)*255,
         'ramp': np.arange(256, dtype=np.uint8).reshape(16, 16),
         'random': rng.integers(11, 177, (519, 521), dtype=np.uint8)}[pattern]
    for view in [a, a.T[::-1, ::2]]:
        actual, centers = xx.exposure.cumulative_distribution(view, nbins=3)
        expected, expected_centers = expected_call('cumulative_distribution', view, nbins=3)
        assert actual.dtype == expected.dtype
        assert centers.dtype == expected_centers.dtype
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(centers, expected_centers)
        compare('equalize_hist', view, nbins=3)


@pytest.mark.parametrize('name', ['histogram', 'cumulative_distribution', 'equalize_hist'])
def test_flattened_rgb_warning(name):
    a = np.arange(90, dtype=np.uint8).reshape(5, 6, 3)
    with pytest.warns(UserWarning, match='color image'):
        expected = expected_call(name, a)
    with pytest.warns(UserWarning, match='color image'):
        actual = getattr(xx.exposure, name)(a)
    np.testing.assert_array_equal(actual, expected)


def test_histogram_channels_and_equalization_mask():
    a = np.arange(90, dtype=np.uint8).reshape(5, 6, 3)
    for left, right in zip(xx.exposure.histogram(a, channel_axis=-1), expected_call('histogram', a, channel_axis=-1)):
        np.testing.assert_array_equal(left, right)
    compare('equalize_hist', a, mask=a > 20)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('gamma', [0, 0.01, 0.3, 0.7, 1.3, 2.7, 5])
def test_vector_math_dynamic_range(dtype, gamma):
    values = np.logspace(-20, 20, 1025).astype(dtype)
    # Keep the expected power representable in float32 as well as float64.
    if dtype == np.float32:
        values = np.minimum(values, dtype(1e6))
    a = values.reshape(25, 41)
    compare('adjust_gamma', a, gamma=gamma, gain=0.7)
    compare('adjust_log', a, gain=1.3)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('gain', [0, 0.7, 10, 40, 1000])
def test_vector_sigmoid_range(dtype, gain):
    a = np.linspace(0, 10, 1025, dtype=dtype).reshape(25, 41)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        compare('adjust_sigmoid', a, gain=gain, cutoff=0.7)
        compare('adjust_sigmoid', a, gain=gain, cutoff=0.7, inv=True)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('name', ['adjust_gamma', 'adjust_log', 'adjust_sigmoid'])
def test_nonfinite_exposure_values(dtype, name):
    a = np.array([[0, -0.0, 1, np.nan, np.inf, np.nextafter(dtype(0), dtype(1)), 0.3]], dtype=dtype)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        compare(name, a)


@pytest.mark.parametrize('dtype', [np.uint16, np.int16, np.float16, np.float32, np.float64])
@pytest.mark.parametrize('axis', [None, 0, -1])
def test_histogram_and_cdf_dtype_range(dtype, axis):
    a = (np.arange(120).reshape(4, 5, 6) % 17).astype(dtype)
    if a.dtype.kind == 'f':
        a /= 17
    actual = xx.exposure.histogram(a, 7, normalize=True, channel_axis=axis)
    expected = expected_call('histogram', a, nbins=7, normalize=True, channel_axis=axis)
    for left, right in zip(actual, expected):
        assert left.dtype == right.dtype
        np.testing.assert_array_equal(left, right)
    for left, right in zip(xx.exposure.cumulative_distribution(a, 7), expected_call('cumulative_distribution', a, nbins=7)):
        np.testing.assert_array_equal(left, right)


@pytest.mark.parametrize('source_range', ['image', 'dtype'])
@pytest.mark.parametrize('pattern', ['mixed', 'ones', 'zeros'])
def test_boolean_channel_histogram(source_range, pattern):
    a = np.eye(3, dtype=bool)
    if pattern != 'mixed':
        a.fill(pattern == 'ones')
    hist, centers = xx.exposure.histogram(a, 4, channel_axis=-1, source_range=source_range)
    counts = np.zeros((3, 4), dtype=np.intp)
    if source_range == 'dtype' or pattern == 'mixed':
        counts[:, 0], counts[:, -1] = (~a).sum(axis=0), a.sum(axis=0)
        expected_centers = np.full(4, .5)
    else:
        counts[:, 2] = 3
        expected_centers = np.arange(4) / 4 - .375 + (pattern == 'ones')
    np.testing.assert_array_equal(hist, counts)
    np.testing.assert_array_equal(centers, expected_centers)
    if original:
        expected = original.histogram(a, 4, channel_axis=-1, source_range=source_range)
        for left, right in zip((hist, centers), expected):
            np.testing.assert_array_equal(left, right)


def test_histogram_high_unsigned_values():
    a = np.array([2**64-12, 2**64-10, 2**64-12], dtype=np.uint64)
    hist, centers = xx.exposure.histogram(a)
    np.testing.assert_array_equal(hist, [2, 0, 1])
    np.testing.assert_array_equal(centers, [-12, -11, -10])
    if original:
        for left, right in zip((hist, centers), original.histogram(a)):
            np.testing.assert_array_equal(left, right)


@pytest.mark.parametrize('name', ['adjust_gamma', 'adjust_log', 'adjust_sigmoid', 'rescale_intensity'])
@pytest.mark.parametrize('dt', [np.int16, np.uint16, np.float16, np.float32, np.float64])
def test_swapped_exposure_result_dtype(name, dt):
    a = np.linspace(0, 1, 8).astype(dt)
    swapped = a.astype(a.dtype.newbyteorder('S'))
    result = getattr(xx.exposure, name)(swapped)
    expected = expected_call(name, a)
    assert result.dtype == expected.dtype == a.dtype
    np.testing.assert_array_equal(result, getattr(xx.exposure, name)(a))
    tolerance = np.finfo(dt).eps * 2 if a.dtype.kind == 'f' else 0
    np.testing.assert_allclose(result, expected, rtol=tolerance, atol=0)


def test_boolean_histogram_dtype_endpoints():
    image = np.array([True, False, True])
    try:
        counts, edges = np.histogram(image, bins=4, range=(False, True))
    except TypeError:
        with pytest.raises(TypeError):
            xx.exposure.histogram(image, 4, source_range='dtype')
        if original:
            with pytest.raises(TypeError):
                original.histogram(image, 4, source_range='dtype')
    else:
        hist, centers = xx.exposure.histogram(image, 4, source_range='dtype')
        np.testing.assert_array_equal(hist, counts)
        np.testing.assert_array_equal(centers, (edges[:-1] + edges[1:]) / 2)
