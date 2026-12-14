import numpy as np
import pytest
from numpy.lib.stride_tricks import sliding_window_view

from slimcv import _core, measure, metrics


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('width', [2, 5, 11])
def test_uniform_filter_4d_every_axis(dtype, width):
    rng = np.random.default_rng(524)
    image = rng.integers(-64, 64, (2, 5, 1, 4)).astype(dtype) / 64
    for axis in range(image.ndim):
        padding = [(0, 0)] * image.ndim
        padding[axis] = (width // 2, width - 1 - width // 2)
        padded = np.pad(image, padding, mode='symmetric')
        windows = sliding_window_view(padded, width, axis=axis)
        expected = windows.mean(axis=-1, dtype=np.float64).astype(dtype)
        actual = _core.uniform_filter1d(image, axis, width, 1)
        assert actual.dtype == dtype
        np.testing.assert_array_equal(actual, expected)


def _reference(x, y, width, sample, k1=.01):
    """Explicit reflected windows, centered covariance and the public map gradient."""
    x, y = x.astype(np.float64), y.astype(np.float64)
    pad = width // 2
    axes = tuple(range(x.ndim, 2 * x.ndim))

    def windows(values):
        return sliding_window_view(np.pad(values, pad, mode='symmetric'), (width,) * x.ndim)

    def mean(values):
        return windows(values).mean(axis=axes)

    ux, uy = mean(x), mean(y)
    trailing = (None,) * x.ndim
    dx = windows(x) - ux[(...,) + trailing]
    dy = windows(y) - uy[(...,) + trailing]
    divisor = width ** x.ndim - int(sample)
    vx, vy, vxy = ((a * b).sum(axis=axes) / divisor for a, b in ((dx, dx), (dy, dy), (dx, dy)))
    a1, a2 = 2 * ux * uy + k1**2, 2 * vxy + .03**2
    b1, b2 = ux**2 + uy**2 + k1**2, vx + vy + .03**2
    denominator = b1 * b2
    full = a1 * a2 / denominator
    grad = mean(a1 / denominator) * x + mean(-full / b2) * y
    grad += mean((ux * (a2 - a1) - uy * (b2 - b1) * full) / denominator)
    crop = (slice(pad, -pad),) * x.ndim
    return full[crop].mean(), grad * (2 / x.size), full


@pytest.mark.parametrize('shape', [(11,), (5, 6, 4), (4, 5, 3, 6)])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('sample', [False, True])
def test_ssim_every_spatial_axis(shape, dtype, sample):
    x, y = np.random.default_rng(57).integers(1, 32, (2, *shape)).astype(dtype) / 128
    # Avoid nearly constant float32 windows when comparing against float64 moments.
    x[..., 1::2] += .625
    y[..., ::2] += .625
    options = dict(win_size=3, data_range=1, use_sample_covariance=sample)
    expected, gradient, similarity = _reference(x, y, 3, sample)
    atol = 4e-6 if dtype == np.float32 else 1e-13
    native = _core.structural_similarity_score(x, y, 3, 1., sample)
    assert native == pytest.approx(expected, abs=atol, rel=0)
    score = metrics.structural_similarity(x, y, **options)
    assert type(score) is np.float64
    assert score == pytest.approx(expected, abs=atol, rel=0)
    score, grad, full = metrics.structural_similarity(x, y, gradient=True, full=True, **options)
    assert score == pytest.approx(expected, abs=atol, rel=0)
    assert grad.dtype == full.dtype == dtype
    np.testing.assert_allclose(grad, gradient, atol=atol, rtol=0)
    np.testing.assert_allclose(full, similarity, atol=atol, rtol=0)


def test_ssim_decline_and_nonlast_channel_axis():
    x, y = np.random.default_rng(82).random((2, 4, 3, 4, 5))
    x.flat[0] = 1e-12
    assert _core.structural_similarity_score(x, y, 3, 1., True) is None
    score, _, _ = _reference(x, y, 3, True)
    assert metrics.structural_similarity(x, y, win_size=3, data_range=1) == pytest.approx(score, abs=1e-13)

    ref, gradient, similarity = _reference(x, y, 3, True, k1=.05)
    a, b = np.stack((x, x), axis=1), np.stack((y, x), axis=1)
    score, grad, full = metrics.structural_similarity(
        a, b, win_size=3, data_range=1, K1=.05, channel_axis=1, full=True, gradient=True)
    assert score == pytest.approx((ref + 1) / 2, abs=1e-13)
    assert grad.shape == full.shape == a.shape
    np.testing.assert_allclose(grad[:, 0], gradient, atol=1e-13)
    np.testing.assert_allclose(grad[:, 1], 0, atol=1e-13)
    np.testing.assert_allclose(full[:, 0], similarity, atol=1e-13)
    np.testing.assert_allclose(full[:, 1], 1, atol=1e-13)


def test_statistics_rank_axis_and_window_errors():
    high = np.zeros((3,) * 5)
    with pytest.raises(ValueError):
        _core.uniform_filter1d(high, 0, 3, 1)
    with pytest.raises(ValueError):
        _core.structural_similarity_score(high, high, 3, 1., False)
    short = np.zeros((3, 2, 4, 5))
    with pytest.raises(ValueError):
        _core.uniform_filter1d(short, 4, 3, 1)
    with pytest.raises(ValueError):
        _core.structural_similarity_score(short, short, 3, 1., True)
    with pytest.raises(ValueError, match='extent'):
        metrics.structural_similarity(short, short, win_size=3, data_range=1)


def test_blur_effect_4d_ramp():
    shape = (4, 5, 6, 7)
    image = np.indices(shape, dtype=np.float64).sum(axis=0)
    # The 3-tap mean reduces the last interior difference from 2 to 5/3.
    expected = [1 - 1 / (6 * (length - 3)) for length in shape]
    observed = measure.blur_effect(image, h_size=3, reduce_func=None)
    np.testing.assert_allclose(observed, expected, atol=1e-13, rtol=0)
