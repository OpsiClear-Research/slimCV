import numpy as np
import pytest

from slimcv import feature


def _reference(image, template, pad=False, mode="constant", constant=0):
    # Compute each centered dot product independently, without integral sums or FFTs.
    data = image.astype(np.float64)
    weights = template.astype(np.float64)
    if pad:
        options = {"constant_values": constant} if mode == "constant" else {}
        data = np.pad(data, [(k, k) for k in template.shape], mode=mode, **options)
    windows = np.lib.stride_tricks.sliding_window_view(data, template.shape)
    if pad:
        starts = [(k + 1) // 2 for k in template.shape]
        windows = windows[tuple(slice(s, s + n) for s, n in zip(starts, image.shape))]
    axes = tuple(range(image.ndim, 2 * image.ndim))
    weights -= weights.mean()
    centered = windows - windows.mean(axis=axes, keepdims=True)
    dot = (centered * weights).sum(axis=axes)
    denom = np.sqrt((centered * centered).sum(axis=axes) * (weights * weights).sum())
    eps = np.finfo(np.float32 if image.dtype == np.float32 else np.float64).eps
    return np.divide(dot, denom, out=np.zeros_like(dot), where=denom > eps)


@pytest.mark.parametrize("shape,size,origin", [
    ((17,), (4,), (7,)),
    ((3, 4, 5, 7), (2, 3, 2, 4), (1, 0, 2, 1)),
])
@pytest.mark.parametrize("mode", [None, "constant", "edge", "wrap", "reflect", "symmetric",
                                  "linear_ramp", "minimum", "maximum", "mean", "median"])
def test_match_template_nd_even_anchor_and_padding(shape, size, origin, mode):
    image = np.random.default_rng(17).normal(size=shape)[..., ::-1]
    template = image[tuple(slice(i, i + k) for i, k in zip(origin, size))]
    pad = mode is not None
    actual = feature.match_template(image, template, pad, mode or "constant", -2.75)
    expected = _reference(image, template, pad, mode or "constant", -2.75)
    np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=2e-12)
    peak = tuple(i + k // 2 for i, k in zip(origin, size)) if pad else origin
    assert np.unravel_index(actual.argmax(), actual.shape) == peak


@pytest.mark.parametrize("shape,size,pad", [
    ((513,), (160,), False),
    ((3, 3, 3, 80), (2, 2, 2, 48), True),
    ((3, 1, 4, 6), (2, 1, 3, 2), False),
])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.uint8])
def test_match_template_nd_large_windows_and_dtypes(shape, size, pad, dtype):
    rng = np.random.default_rng(57)
    image = rng.integers(0, 200, shape).astype(dtype)
    template = rng.integers(0, 200, size).astype(dtype)
    actual = feature.match_template(image, template, pad, "reflect")
    assert actual.dtype == (np.float32 if dtype == np.float32 else np.float64)
    tol = 2e-5 if dtype == np.float32 else 2e-12
    np.testing.assert_allclose(actual, _reference(image, template, pad, "reflect"), atol=tol, rtol=tol)


def test_match_template_nd_axis_specific_constant_values():
    image = np.arange(24., dtype=np.float64).reshape(2, 2, 2, 3)
    template = image[..., ::-1]
    constant = ((1, -1), (2, -2), (3, -3), (4, -4))
    actual = feature.match_template(image, template, True, constant_values=constant)
    np.testing.assert_allclose(actual, _reference(image, template, True, constant=constant), atol=2e-12)


@pytest.mark.parametrize("shape", [(8,), (2, 2, 1, 2)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_match_template_nd_flat_and_high_offset(shape, dtype):
    signal = np.array([2, 0, 1, 4, 5, 7, 3, 6], dtype=dtype).reshape(shape)
    offset = 2 ** (19 if dtype == np.float32 else 45)
    image = signal + dtype(offset)
    flat = np.full_like(image, 0.1)
    np.testing.assert_array_equal(feature.match_template(image, flat, True), np.zeros_like(image))
    np.testing.assert_array_equal(feature.match_template(flat, signal), np.zeros((1,) * len(shape)))
    np.testing.assert_allclose(feature.match_template(image, signal), np.ones((1,) * len(shape)), atol=1e-7)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_match_template_nd_flat_windows_after_nonzero_halo(dtype):
    image = np.full(512, 0.1, dtype=dtype)
    template = np.arange(160, dtype=dtype)
    actual = feature.match_template(image, template, True, constant_values=dtype(0.35))
    np.testing.assert_array_equal(actual[80:-79], np.zeros(353))
    assert actual[0] < 0 < actual[-1]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_match_template_nd_epsilon_cutoff(dtype):
    image = np.array([0, 1, 1, 1.5, 3.5], dtype=dtype) * np.finfo(dtype).eps
    actual = feature.match_template(image, np.array([-1, 1], dtype=dtype))
    np.testing.assert_allclose(actual, [0, 0, 0, 1], atol=1e-7)


@pytest.mark.parametrize("image,template", [
    ((), ()), ((0,), (0,)), ((5,), (0,)), ((3,), (4,)),
    ((2, 3, 4, 5), (2, 4, 1, 2)), ((2, 3, 4, 5), (2, 3, 4)),
    ((1,), (1, 1, 1, 1)), ((1,) * 5, (1,) * 5),
])
def test_match_template_nd_shape_errors(image, template):
    with pytest.raises(ValueError):
        feature.match_template(np.zeros(image), np.zeros(template), pad_input=True)


def test_match_template_nd_rejects_unknown_padding():
    with pytest.raises(ValueError):
        feature.match_template(np.arange(5), np.arange(2), True, "unknown")
