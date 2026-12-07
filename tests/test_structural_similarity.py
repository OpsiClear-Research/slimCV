"""Uniform and Gaussian SSIM scores, gradient and full maps."""
import numpy as np
import pytest
from slimcv import metrics
from structural_similarity_reference import ATOL, cases

try:
    from skimage.metrics import structural_similarity as original
except ModuleNotFoundError:
    original = None

# scikit-image 0.26.0, for the deterministic inputs in cases().
SCORES = {
    'float32-single-center': 0.3836471438407898, 'float32-signed': 0.00016949247668905713,
    'float32-default-window': -0.004834929852267472, 'float32-wide-window': 0.0010978924401570112,
    'float32-constant': -0.9936203360557556, 'float32-near-constant': 1.0000040778746973,
    'float32-cutover': 0.0032484475889869345, 'float64-single-center': 0.3836471371370302,
    'float64-signed': 0.0001694905660221001, 'float64-default-window': -0.00483493152599696,
    'float64-wide-window': 0.0010978924064476373, 'float64-constant': -0.9936204146730461,
    'float64-near-constant': 0.9999992761369771, 'float64-cutover': 0.0032484476206463527,
}


@pytest.mark.parametrize("label,left,right,options",list(cases()),ids=list(SCORES))
def test_uniform_score(label,left,right,options):
    before = left.tobytes(),right.tobytes()
    actual = metrics.structural_similarity(left,right,**options)
    assert type(actual) is np.float64
    assert actual == pytest.approx(SCORES[label],abs=ATOL[left.dtype.name],rel=0)
    if original:
        assert actual == pytest.approx(original(left,right,**options),abs=ATOL[left.dtype.name],rel=0)
    assert before == (left.tobytes(),right.tobytes())


@pytest.mark.parametrize("dtype",[np.float32,np.float64])
@pytest.mark.parametrize("axis",[None,0,-1])
@pytest.mark.parametrize("gaussian",[False,True])
def test_ssim_maps_and_gradient(dtype,axis,gaussian):
    rng = np.random.default_rng(32)
    shape = (13,15) if axis is None else ((3,13,15) if axis == 0 else (13,15,3))
    a,b = rng.random(shape).astype(dtype),rng.random(shape).astype(dtype)
    options = dict(gradient=True,full=True,gaussian_weights=gaussian,channel_axis=axis,data_range=1)
    score,gradient,ssim_map = metrics.structural_similarity(a,b,**options)
    assert gradient.shape == ssim_map.shape == a.shape
    assert gradient.dtype == ssim_map.dtype == a.dtype
    assert np.all(np.isfinite(gradient))
    pad = 5 if gaussian else 3
    planes = ssim_map[None,...] if axis is None else np.moveaxis(ssim_map,axis,0)
    np.testing.assert_allclose(score,planes[:,pad:-pad,pad:-pad].mean(dtype=np.float64),rtol=2e-6)
    identical = metrics.structural_similarity(a,a,**options)
    np.testing.assert_allclose(identical[0],1)
    np.testing.assert_allclose(identical[1],0,atol=1e-7)
    np.testing.assert_allclose(identical[2],1)
    if original:
        for actual,expected in zip((score,gradient,ssim_map),original(a,b,**options)):
            np.testing.assert_allclose(actual,expected,rtol=2e-6 if dtype is np.float32 else 2e-13,atol=ATOL[np.dtype(dtype).name])


def test_readonly_and_default_window():
    x = np.arange(63,dtype=np.float32).reshape(7,9)/64
    x.flags.writeable = False
    assert metrics.structural_similarity(x,x,data_range=1) == 1


@pytest.mark.parametrize("shape,window", [((9,),1), ((9,9),1), ((257,257),257), ((7,9,11),5)])
def test_general_uniform_window(shape,window):
    a,b = np.random.default_rng(73).random((2,*shape))
    options = dict(data_range=1,win_size=window,use_sample_covariance=False)
    assert metrics.structural_similarity(a,a,**options) == pytest.approx(1)
    score = metrics.structural_similarity(a,b,**options)
    if original:
        np.testing.assert_allclose(score,original(a,b,**options),atol=1e-13)
    elif window == 1:
        np.testing.assert_allclose(score,np.mean((2*a*b+.0001)/(a*a+b*b+.0001)))


@pytest.mark.parametrize("mode", ("full", "gaussian", "channels", "layout", "integer", "mixed",
                                  "owner", "exceptional", "wide", "range", "option", "short",
                                  "missing-range"))
def test_ssim_options(mode):
    a = np.zeros((15, 15))
    b = np.full_like(a, 0.25)
    options = {"data_range": 1.0}
    if mode == "full":
        options["full"] = True
    elif mode == "gaussian":
        options["gaussian_weights"] = True
    elif mode == "channels":
        a, b = a[..., None], b[..., None]
        options["channel_axis"] = -1
    elif mode == "layout":
        a, b = a.T, b.T
    elif mode == "integer":
        a, b = a.astype("uint8"), b.astype("uint8")
    elif mode == "mixed":
        a = a.astype("float32")
    elif mode == "owner":
        a = np.frombuffer(bytearray(a.tobytes()), dtype=a.dtype).reshape(a.shape)
    elif mode == "exceptional":
        a[0, 0] = np.nan
    elif mode == "wide":
        a[0, 0] = 1.5
    elif mode == "range":
        options["data_range"] = 5.0
    elif mode == "option":
        options["K1"] = 0.025
    elif mode == "short":
        a, b = a[:2], b[:2]
    else:
        options.clear()
    if mode in ('short','missing-range'):
        with pytest.raises(ValueError):
            metrics.structural_similarity(a,b,**options)
    else:
        actual = metrics.structural_similarity(a,b,**options)
        if original:
            expected = original(a,b,**options)
            for x,y in zip(np.atleast_1d(actual) if mode != 'full' else actual,
                           np.atleast_1d(expected) if mode != 'full' else expected):
                np.testing.assert_allclose(x,y,rtol=2e-6,atol=1e-13,equal_nan=True)
        elif mode == 'exceptional':
            assert np.isnan(actual)
        else:
            assert np.all(np.isfinite(actual[0] if mode == 'full' else actual))
