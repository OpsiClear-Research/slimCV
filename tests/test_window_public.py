"""Symmetric window generation and radial sampling, with an optional live reference."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import sys
import warnings

import pytest

if __package__:
    from .window_cases import BLOCKED_INTAKE, cases, error_limits, fixture
else:
    from window_cases import BLOCKED_INTAKE, cases, error_limits, fixture

CASES = cases()
SOURCE_SHA256 = "c4eff2c7b0d21174c1216c0f85796c28d8ab99f1fa2a873b93952cffa035c1f6"


def original_runtime():
    import numpy as np
    import scipy
    import skimage
    from skimage.filters import _window as original
    assert skimage.__version__ == "0.26.0"
    assert (np.__version__, scipy.__version__) == ("1.24.4", "1.15.3") or (
        np.lib.NumpyVersion(np.__version__) >= "2.0.0" and np.lib.NumpyVersion(scipy.__version__) >= "1.15.0"
    )
    raw = Path(original.__file__).read_bytes()
    assert hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest() == SOURCE_SHA256
    assert np.geterr() == dict(divide="warn", over="warn", under="ignore", invalid="warn")
    return np, original, dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
                             skimage=skimage.__version__, original_raw_sha256=hashlib.sha256(raw).hexdigest(),
                             original_canonical_lf_sha256=SOURCE_SHA256)


@pytest.fixture(scope="module")
def reference_runtime():
    import importlib.util
    return original_runtime() if importlib.util.find_spec("skimage") else None


def metadata(array):
    return (type(array), array.dtype.str, array.dtype.metadata, array.shape, array.strides,
            array.flags.owndata, array.flags.writeable, type(array.base))


def snapshot(value, np):
    if isinstance(value, np.ndarray):
        return metadata(value), value.tobytes(order="C")
    if isinstance(value, dict):
        return type(value), [(key, snapshot(item, np)) for key, item in value.items()]
    if isinstance(value, (list, tuple)):
        return type(value), [snapshot(item, np) for item in value]
    return type(value), repr(value)


def observe(call, arguments, np):
    before = snapshot(arguments, np)
    policy, handler, buffer = np.geterr(), np.geterrcall(), np.getbufsize()
    result, error = None, None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            result = call(*arguments)
        except Exception as exc:
            error = (type(exc).__module__, type(exc).__name__, str(exc))
    assert snapshot(arguments, np) == before, "window/shape/options mutation"
    assert np.geterr() == policy and np.geterrcall() is handler and np.getbufsize() == buffer
    return result, error, [(type(w.message).__module__, type(w.message).__name__, str(w.message)) for w in caught]


def reference_case(spec, np, original):
    arguments = fixture(spec, np)
    result, error, messages = observe(original.window, arguments, np)
    assert (error is None) == (spec["outcome"] == "success"), (spec["id"], error)
    if error is None:
        assert type(result) is np.ndarray and result.shape == tuple(spec["output_shape"])
        assert result.dtype == np.dtype("float64")
        if spec["id"] in ("geometry-0", "geometry-1", "geometry-9", "boxcar-small-clip-true"):
            assert np.all(result == 1.)
        elif spec["id"] == "boxcar-small-clip-false":
            # For2x2 the radial coordinate is inside the final grid-constant
            # interpolation cell. No output is0; source clip=True therefore
            # clips the entire result back up to the positive window minimum.
            assert np.all((result > 0.) & (result < 1.))
        elif spec["id"] == "named-hamming":
            assert np.all(result == result.flat[0]) and np.all(result > 0.)
        elif spec["id"] == "hamming-small-clip-false":
            assert np.all((result > 0.) & (result < .08))
        elif spec["id"] == "boxcar-large-actual-zero":
            assert np.any(result == 0.) and np.any(result == 1.)
    return result, error, messages


def compare_result(actual, expected, np):
    assert metadata(actual) == metadata(expected)
    assert np.array_equal(np.isnan(actual), np.isnan(expected))
    assert np.array_equal(np.isposinf(actual), np.isposinf(expected))
    assert np.array_equal(np.isneginf(actual), np.isneginf(expected))
    assert np.array_equal(actual == 0, expected == 0)
    zeros = expected == 0
    assert np.array_equal(np.signbit(actual[zeros]), np.signbit(expected[zeros]))
    finite = np.isfinite(expected)
    relative, absolute = error_limits(expected, np)
    assert np.all(np.abs(actual[finite] - expected[finite]) <= relative * np.abs(expected[finite]) + absolute)


# Symmetric 1-D samples from the pinned reference, before radial resampling.
# NumPy independently interpolates these samples in the standalone environment.
SYMMETRIC_WINDOWS = {'named-boxcar': [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
 'named-triang': [0.25, 0.5, 0.75, 1.0, 0.75, 0.5, 0.25],
 'named-blackman': [-1.3877787807814457e-17, 0.1299999999999999, 0.6299999999999999, 0.9999999999999999,
                    0.6300000000000002, 0.1300000000000002, -1.3877787807814457e-17],
 'named-hamming': [0.08000000000000007, 0.08000000000000007],
 'named-hann': [0.0, 0.2499999999999999, 0.75, 1.0, 0.7500000000000002, 0.25000000000000033, 0.0],
 'named-bartlett': [0.0, 0.3333333333333333, 0.6666666666666666, 1.0, 0.6666666666666667, 0.33333333333333326,
                    0.0],
 'named-flattop': [-0.0004210510000000013, -0.05126315599999999, 0.19821052999999986, 1.000000003,
                   0.1982105300000003, -0.05126315600000005, -0.0004210510000000013],
 'named-parzen': [0.0058309037900874695, 0.15743440233236156, 0.6501457725947521, 1.0, 0.6501457725947521,
                  0.15743440233236156, 0.0058309037900874695],
 'named-bohman': [0.0, 0.10899778104422933, 0.6089977810442293, 1.0, 0.6089977810442295, 0.10899778104422961,
                  0.0],
 'named-blackmanharris': [6.0000000000001025e-05, 0.05564499999999996, 0.5205749999999999, 1.0,
                          0.5205750000000002, 0.05564500000000017, 6.0000000000001025e-05],
 'named-nuttall': [0.0003628000000000381, 0.06133449999999996, 0.5292298, 1.0, 0.5292298000000003,
                   0.06133450000000017, 0.0003628000000000381],
 'named-barthann': [0.0, 0.2699999999999999, 0.73, 1.0, 0.7300000000000002, 0.2699999999999999, 0.0],
 'named-cosine': [0.2225209339563144, 0.6234898018587335, 0.9009688679024191, 1.0, 0.9009688679024191,
                  0.6234898018587336, 0.2225209339563145],
 'named-lanczos': [3.8981718325193755e-17, 0.41349667156634395, 0.8269933431326882, 1.0, 0.8269933431326882,
                   0.41349667156634395, 3.8981718325193755e-17],
 'parameter-kaiser-float': [0.0013325139979024198, 0.13040194654166437, 0.6304119273359405, 1.0,
                            0.6304119273359405, 0.13040194654166437, 0.0013325139979024198],
 'parameter-kaiser-tuple': [0.0013325139979024198, 0.13040194654166437, 0.6304119273359405, 1.0,
                            0.6304119273359405, 0.13040194654166437, 0.0013325139979024198],
 'parameter-tukey': [0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0],
 'parameter-gaussian': [0.1353352832366127, 0.41111229050718745, 0.8007374029168081, 1.0, 0.8007374029168081,
                        0.41111229050718745, 0.1353352832366127],
 'parameter-general-gaussian': [0.18498139990730428, 0.6065306597126334, 0.9394130628134758, 1.0,
                                0.9394130628134758, 0.6065306597126334, 0.18498139990730428],
 'parameter-dpss': [0.10528227448070611, 0.41148208509870693, 0.8102018042499629, 1.0, 0.8102018042499629,
                    0.4114820850987068, 0.10528227448070608],
 'parameter-chebwin': [0.06494203210681586, 0.336240455843155, 0.77146568855399, 1.0, 0.77146568855399,
                       0.336240455843155, 0.06494203210681586],
 'parameter-chebwin-warning': [0.5438622610519473, 0.6941801967848995, 0.9156913127962631, 1.0,
                               0.9156913127962631, 0.6941801967848995, 0.5438622610519473],
 'parameter-exponential': [0.22313016014842982, 0.36787944117144233, 0.6065306597126334, 1.0,
                           0.6065306597126334, 0.36787944117144233, 0.22313016014842982],
 'parameter-general-hamming': [0.08000000000000007, 0.30999999999999994, 0.77, 1.0, 0.7700000000000002,
                               0.31000000000000033, 0.08000000000000007],
 'parameter-general-cosine': [0.0, 0.2499999999999999, 0.75, 1.0, 0.7500000000000002, 0.25000000000000033,
                              0.0],
 'parameter-taylor': [0.2900953127271472, 0.5782126011092212, 0.8780082248652833, 1.0, 0.8780082248652833,
                      0.5782126011092212, 0.2900953127271472]}

SPLINE_WINDOWS = {'order-2-deferred': [[0.002762211888019666, 0.0, 0.0, 0.0, 0.0, 0.0, 0.002762211888019666],
                      [0.0, 0.07181889448655585, 0.29870082039994994, 0.4412842467118376, 0.29870082039994994,
                       0.07181889448655585, 0.0],
                      [0.0, 0.24591440470759526, 0.7413976889787194, 0.9886291446794795, 0.7413976889787194,
                       0.24591440470759526, 0.0],
                      [0.0, 0.13179936379371193, 0.46221439324264507, 0.6578211422035919, 0.46221439324264507,
                       0.13179936379371193, 0.0],
                      [0.0, 0.0, 0.028211152231346234, 0.06326165139546219, 0.028211152231346234, 0.0, 0.0]],
 'order-3-deferred': [[0.003505560743828085, 0.0, 0.0, 1.734259435834947e-17, 0.0, 0.0, 0.003505560743828085],
                      [0.0, 0.0679863562390233, 0.30059824179357825, 0.44372169195814926, 0.30059824179357825,
                       0.0679863562390233, 0.0],
                      [0.0, 0.24576047739270107, 0.7409114578605892, 0.9885846783511938, 0.7409114578605892,
                       0.24576047739270107, 0.0],
                      [0.0, 0.12864140924008854, 0.46363171125058356, 0.6533226268904588, 0.46363171125058356,
                       0.12864140924008854, 0.0],
                      [0.0, 0.0, 0.02557434024991598, 0.05948237526465119, 0.02557434024991598, 0.0, 0.0]],
 'order-4-deferred': [[0.0038745772838420676, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0038745772838420676],
                      [0.0, 0.06527175713610452, 0.3006897811596217, 0.44326218270949735, 0.3006897811596217,
                       0.06527175713610452, 0.0],
                      [0.0, 0.24572327933556293, 0.7408443862132109, 0.9892406345339023, 0.7408443862132109,
                       0.24572327933556293, 0.0],
                      [0.0, 0.1263233112597085, 0.4631457725867346, 0.6529772931109252, 0.4631457725867346,
                       0.1263233112597085, 0.0],
                      [0.0, 0.0, 0.024016248219770265, 0.05687724790617525, 0.024016248219770265, 0.0, 0.0]],
 'order-5-deferred': [[0.0037130939679824357, 0.0, 0.0, 2.838201547603413e-17, 0.0, 0.0,
                       0.0037130939679824357],
                      [0.0, 0.06432801318771815, 0.30090756522548034, 0.4435626913765864, 0.30090756522548034,
                       0.06432801318771815, 0.0],
                      [0.0, 0.24570189125900294, 0.7408248567821187, 0.9892956646471214, 0.7408248567821187,
                       0.24570189125900294, 0.0],
                      [0.0, 0.12562390925829503, 0.46339446408231844, 0.6528314352678108, 0.46339446408231844,
                       0.12562390925829503, 0.0],
                      [0.0, 0.0, 0.02334754369660358, 0.055938823298114476, 0.02334754369660358, 0.0, 0.0]]}


def standalone_window(spec, np):
    if spec["id"] in SPLINE_WINDOWS:
        return np.array(SPLINE_WINDOWS[spec["id"]])
    window_type, shape, kwargs = fixture(spec, np)
    dims = tuple(np.rint(np.atleast_1d(shape)).astype(int))
    length = max(dims)
    if spec["id"] in SYMMETRIC_WINDOWS:
        taps = np.array(SYMMETRIC_WINDOWS[spec["id"]])
    elif isinstance(window_type, tuple) and window_type[0] == "gaussian":
        with np.errstate(all="ignore"):
            taps = np.exp(-((np.arange(length) - (length-1)/2)**2)/(2*window_type[1]**2))
    elif isinstance(window_type, tuple) and window_type[0] == "kaiser":
        taps = np.full(length, np.nan)
    else:
        taps = {"hann": np.hanning, "hamming": np.hamming, "boxcar": np.ones}[window_type](length)
    center = (length-1)/2
    grids = np.ogrid[tuple(slice(0, n) for n in dims)]
    coord = np.sqrt(sum((g.astype(np.float32)*(length/n)-center)**2 for g,n in zip(grids,dims))) + center
    coord = coord.astype(np.float32)
    options = kwargs or {}
    if options.get("order") == 0:
        indices = np.floor(coord+.5).astype(int)
        values = np.r_[taps, 0.][np.minimum(indices,len(taps))]
    else:
        values = np.interp(coord, np.arange(-1,length+1), np.r_[0., taps, 0.], left=0, right=0)
    if options.get("clip", True) and np.any(np.isfinite(taps)):
        lo, hi = np.nanmin(taps), np.nanmax(taps)
        if np.any(values == 0):
            lo, hi = min(0, lo), max(0, hi)
        values = np.clip(values, lo, hi)
    if options.get("clip", True) and np.all(np.isnan(taps)):
        values.fill(np.nan)
    return values


def test_window_public_signature():
    import slimcv as xx
    assert xx.window is xx._core.filters.window
    assert xx.window.__module__ == xx._core.filters.__name__


@pytest.mark.parametrize("spec", CASES, ids=[case["id"] for case in CASES])
@pytest.mark.parametrize("workers", (1,4))
def test_window_owned_sampling(reference_runtime, spec, workers, monkeypatch):
    import numpy as np
    import slimcv as xx
    if reference_runtime:
        expected, reference_error, _ = reference_case(spec, np, reference_runtime[1])
        import scipy.signal
        def forbidden(*args, **kwargs):
            raise AssertionError("the native window must generate its own coefficients")
        monkeypatch.setattr(scipy.signal, "get_window", forbidden)
    elif spec["outcome"] == "success":
        expected = standalone_window(spec, np)
    args = fixture(spec,np)
    previous = xx.get_num_threads()
    try:
        xx.set_num_threads(workers)
        if spec["outcome"] == "error":
            with pytest.raises((ValueError, TypeError, IndexError, OverflowError)):
                xx.window(*args)
        else:
            actual = xx.window(*args)
            assert actual.shape == expected.shape and actual.dtype == expected.dtype
            relative, absolute = error_limits(expected, np)
            np.testing.assert_allclose(actual, expected, rtol=relative, atol=absolute, equal_nan=True)
    finally:
        xx.set_num_threads(previous)


def reference_only():
    np, original, runtime = original_runtime()
    rows = []
    for spec in CASES:
        result, error, messages = reference_case(spec, np, original)
        rows.append(dict(id=spec["id"], initial_route=spec["route"], error=error, warnings=messages,
            result_dtype=None if error else result.dtype.str,
            result_shape=None if error else list(result.shape),
            nonfinite=0 if error else int(np.count_nonzero(~np.isfinite(result))),
            zeros=0 if error else int(np.count_nonzero(result == 0))))
    print(json.dumps(dict(status="REFERENCE_ONLY", native_coverage=0, specifications=len(rows),
        source_returns=sum(r["error"] is None for r in rows), source_errors=sum(r["error"] is not None for r in rows),
        initial_higher_order_refusals=sum(r["initial_route"] == "strict-refusal" for r in rows),
        blocked_intake=dict(shapes=BLOCKED_INTAKE, status="NOT_CALLED_NOT_NATIVE", reason="Mixed-empty coordinate outputs require a separate safety assessment of the ndimage zero-output path"),
        runtime=runtime, observations=rows), indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-only", action="store_true", required=True)
    parser.parse_args()
    reference_only()
