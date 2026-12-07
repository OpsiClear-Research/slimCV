"""Native optical flow precision, input layout and coarse-to-fine behavior."""
import numpy as np
import pytest
import slimcv as xx
from slimcv import registration as native

try:
    from skimage import registration as reference
except ModuleNotFoundError:
    reference = None

APIS = ("optical_flow_ilk", "optical_flow_tvl1")


def images(shape, dtype):
    rng = np.random.default_rng(1371)
    a = rng.random(shape).astype(dtype)
    # A separable three-tap blur followed by a fractional translation, with
    # no filtering dependency in the test's input generator.
    for axis in range(a.ndim):
        a = (np.roll(a, -1, axis=axis) + 2 * a + np.roll(a, 1, axis=axis)) / 4
    moving = a.copy()
    for axis, offset in enumerate((0.8, -1.25, 0.3)[:a.ndim]):
        lo = int(np.floor(offset))
        fraction = offset - lo
        bounds = np.arange(shape[axis])
        below = np.take(moving, np.clip(bounds - lo, 0, shape[axis] - 1), axis=axis)
        above = np.take(moving, np.clip(bounds - lo - 1, 0, shape[axis] - 1), axis=axis)
        moving = ((1 - fraction) * below + fraction * above).astype(dtype)
    return a, moving


def check(api, pair, *, dtype=np.float32, **options):
    before = [a.copy() for a in pair]
    actual = getattr(native, api)(*pair, dtype=dtype, **options)
    assert actual.dtype == np.dtype(dtype)
    assert actual.shape == (pair[0].ndim, *pair[0].shape)
    assert np.isfinite(actual).all()
    if reference:
        expected = getattr(reference, api)(*pair, dtype=dtype, **options)
        tolerance = 5e-5 if np.dtype(dtype) == np.float32 else 1e-9
        np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=tolerance)
    for a, saved in zip(pair, before):
        np.testing.assert_array_equal(a, saved)
    return actual


@pytest.mark.parametrize("api", APIS)
def test_keyword_only_options(api):
    pair = images((11, 17), np.float32)
    with pytest.raises(TypeError):
        getattr(native, api)(*pair, 2)
    with pytest.raises(ValueError):
        getattr(native, api)(*pair, dtype=np.float16)
    for dtype in (np.float32, np.float64):
        swapped = np.dtype(dtype).newbyteorder("S")
        with pytest.raises(ValueError):
            getattr(native, api)(*pair, dtype=swapped)
        if reference:
            with pytest.raises(ValueError):
                getattr(reference, api)(*pair, dtype=swapped)
    with pytest.raises(ValueError):
        getattr(native, api)(pair[0], pair[1][:-1])


@pytest.mark.parametrize("api", APIS)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("custom", [False, True])
def test_native_parity(api, dtype, custom):
    pair = images((65, 77) if custom else (41, 54), dtype)
    options = {}
    if custom:
        options = {"num_warp": 3, "prefilter": True}
        if api == "optical_flow_ilk":
            options.update(radius=4, gaussian=True)
        else:
            options.update(attachment=12, tightness=0.24, num_iter=7, tol=2e-5)
    actual = check(api, pair, dtype=dtype, **options)
    means = np.median(actual[:, 7:-7, 7:-7], axis=(1, 2))
    np.testing.assert_allclose(means, [0.8, -1.25], atol=.25, rtol=0)


@pytest.mark.parametrize("api", APIS)
@pytest.mark.parametrize("kind", ["readonly", "strided", "uint8", "int16", "float16", "bool", "byteorder", "mixed", "volume"])
def test_input_domains(api, kind):
    pair = images((8, 9, 11) if kind == "volume" else (14, 19), np.float32)
    if kind == "readonly":
        for a in pair:
            a.flags.writeable = False
    elif kind == "strided":
        pair = tuple(a[:, ::2] for a in pair)
    elif kind in ("uint8", "int16", "float16", "bool"):
        pair = tuple((a > .5 if kind == "bool" else a * 125).astype(kind) for a in pair)
    elif kind == "byteorder":
        pair = tuple(a.astype(a.dtype.newbyteorder("S")) for a in pair)
    elif kind == "mixed":
        pair = pair[0], pair[1].astype(np.float64)
    check(api, pair, num_warp=1)


@pytest.mark.parametrize("api", APIS)
def test_zero_motion(api):
    a, _ = images((33, 47), np.float64)
    flow = check(api, (a, a.copy()), dtype=np.dtype("float64"), num_warp=2)
    np.testing.assert_allclose(flow, 0, atol=1e-12)


@pytest.mark.parametrize("api", APIS)
def test_worker_parity(api):
    pair = images((514, 521), np.float32)
    options = {"num_warp": 1}
    if api == "optical_flow_tvl1":
        options["num_iter"] = 2
    previous = xx.get_num_threads()
    try:
        xx.set_num_threads(1)
        serial = getattr(native, api)(*pair, **options)
        xx.set_num_threads(4)
        np.testing.assert_array_equal(getattr(native, api)(*pair, **options), serial)
    finally:
        xx.set_num_threads(previous)


def test_ill_conditioned_ilk():
    a, b = images((35, 53), np.float64)
    ramp = .01 * np.indices(a.shape).sum(axis=0)
    check("optical_flow_ilk", (.001 * a + ramp, .001 * b + ramp), dtype=np.float64)


@pytest.mark.parametrize("api", APIS)
def test_volume_pyramid_and_prefilter(api):
    pair = images((33, 35, 34), np.float32)
    options = dict(num_warp=2, prefilter=True)
    options.update(dict(radius=2, gaussian=True) if api == "optical_flow_ilk" else dict(num_iter=2))
    actual = check(api, pair, **options)
    assert np.linalg.norm(actual) > 1


@pytest.mark.parametrize("api", APIS)
def test_nonfinite_flow_input(api):
    a, b = images((7, 8), np.float64)
    for value in (np.nan, np.inf):
        b[3, 3] = value
        with pytest.raises(ValueError, match="finite"):
            getattr(native, api)(a, b)


def test_tvl1_single_pixel_translation():
    image = np.random.default_rng(3).random((24, 24))
    moving = np.roll(image, 1, axis=1)
    result = check("optical_flow_tvl1", (image, moving))
    median = np.median(result[:, 3:-3, 3:-3], axis=(1, 2))
    np.testing.assert_allclose(median, [0, 1], rtol=0, atol=.15)
    if reference:
        np.testing.assert_allclose(result, reference.optical_flow_tvl1(image, moving), rtol=1e-6, atol=1e-6)
