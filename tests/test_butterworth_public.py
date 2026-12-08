"""Butterworth FFT, mask, dtype, padding, and channel-axis tests."""
import argparse
import hashlib
import inspect
import json
import math
from pathlib import Path
import sys
import warnings

import pytest

if __package__:
    from .butterworth_cases import cases, error_limits, fixture
else:
    from butterworth_cases import cases, error_limits, fixture

CASES = cases()
SOURCE_SHA256 = "2d4c1bf4996f6ab5612e548fe673da72c23a0b9768565256b9f4e1f7942a38e8"
FFT_ENTRIES = frozenset(("fft", "ifft", "fft2", "ifft2", "fftn", "ifftn",
    "rfft", "irfft", "rfft2", "irfft2", "rfftn", "irfftn", "hfft", "ihfft",
    "hfft2", "ihfft2", "hfftn", "ihfftn", "c2c", "c2r", "r2c",
    "c2cn", "c2rn", "r2cn", "dct", "idct", "dst", "idst", "dctn", "idctn", "dstn", "idstn"))


def original_runtime():
    import numpy as np
    import scipy
    import skimage
    from skimage.filters import _fft_based as original
    assert skimage.__version__ == "0.26.0"
    assert (np.__version__, scipy.__version__) == ("1.24.4", "1.15.3") or (
        np.lib.NumpyVersion(np.__version__) >= "2.0.0" and np.lib.NumpyVersion(scipy.__version__) >= "1.15.0"
    )
    assert hashlib.sha256(Path(original.__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == SOURCE_SHA256
    assert np.geterr() == dict(divide="warn", over="warn", under="ignore", invalid="warn")
    return np, original, dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
                             skimage=skimage.__version__, original_source_sha256=SOURCE_SHA256)


@pytest.fixture(scope="module")
def reference_runtime():
    import importlib.util
    return original_runtime() if importlib.util.find_spec("skimage") else None


def snapshot(image):
    return (image.dtype.str, image.shape, image.strides, image.flags.writeable,
            image.flags.owndata, image.tobytes(order="C"))


def observe(call, image, kwargs, np):
    before = snapshot(image)
    policy, handler, buffer = np.geterr(), np.geterrcall(), np.getbufsize()
    result, error = None, None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            result = call(image, **kwargs)
        except Exception as exc:
            error = (type(exc).__module__, type(exc).__name__, str(exc))
    assert snapshot(image) == before, "input mutation or metadata change"
    assert np.geterr() == policy and np.geterrcall() is handler and np.getbufsize() == buffer
    messages = [(type(w.message).__module__, type(w.message).__name__, str(w.message)) for w in caught]
    return result, error, messages


def reference_case(spec, np, original):
    image, kwargs = fixture(spec, np)
    result, error, messages = observe(original.butterworth, image, kwargs, np)
    assert (error is None) == (spec["outcome"] == "success"), (spec["id"], error)
    if error is None:
        assert type(result) is np.ndarray and result.shape == image.shape
        assert result.dtype.kind in "fc" and not np.shares_memory(result, image)
        # Independent source-derived controls constrain the Fourier convention.
        if spec["id"] in ("analytic-zero", "analytic-constant-high"):
            assert np.count_nonzero(result) == 0
        elif spec["id"] == "analytic-constant-low":
            assert np.all(result == 3)
        elif spec["id"] == "analytic-impulse-7":
            n = 7
            mask = [1 / (1 + ((k if k <= n // 2 else k - n) / (n * .2)) ** 4) for k in range(n)]
            direct = np.asarray([sum(mask[k] * math.cos(2 * math.pi * k * x / n) for k in range(n)) / n for x in range(n)])
            relative, absolute = error_limits(spec, image, kwargs, result, np)
            assert np.all(np.abs(result - direct) <= relative * np.abs(direct) + absolute)
    return image, kwargs, result, error, messages


def compare_result(actual, expected, image, spec, kwargs, np):
    assert type(actual) is type(expected) is np.ndarray
    assert actual.shape == expected.shape and actual.dtype.str == expected.dtype.str
    assert actual.dtype.metadata == expected.dtype.metadata
    assert type(actual.base) is type(expected.base)
    assert actual.strides == expected.strides
    assert actual.flags.owndata == expected.flags.owndata and actual.flags.writeable == expected.flags.writeable
    assert not np.shares_memory(actual, image)
    relative, absolute = error_limits(spec, image, kwargs, expected, np)
    pairs = [(actual.real, expected.real)]
    if expected.dtype.kind == "c":
        pairs.append((actual.imag, expected.imag))
    for got, want in pairs:
        # Exceptional masks and infinity signs are structural, never tolerated.
        assert np.array_equal(np.isnan(got), np.isnan(want))
        assert np.array_equal(np.isposinf(got), np.isposinf(want))
        assert np.array_equal(np.isneginf(got), np.isneginf(want))
        finite = np.isfinite(want)
        assert np.all(np.abs(got[finite] - want[finite]) <= relative * np.abs(want[finite]) + absolute), spec["id"]


def standalone_butterworth(image, options, np):
    pad = int(options.get("npad", 0))
    data = np.pad(image, pad, mode="edge") if pad else image
    channel = options.get("channel_axis")
    axes = tuple(i for i in range(data.ndim) if channel is None or i != channel % data.ndim)
    cutoff = options.get("cutoff_frequency_ratio", .005)
    real = np.isrealobj(data)
    square = 0
    for axis in axes:
        length = data.shape[axis]
        freq = np.fft.rfftfreq(length) if real and axis == axes[-1] else np.fft.fftfreq(length)
        dims = [1] * data.ndim
        dims[axis] = len(freq)
        square = square + (freq.reshape(dims) / cutoff)**2
    dtype = np.float32 if image.dtype.char in "ef" else np.float64 if real else image.dtype
    power = square.astype(dtype) ** options.get("order", 2.)
    mask = 1 / (1 + power)
    if options.get("high_pass", True):
        mask *= power
    if not options.get("squared_butterworth", True):
        mask = np.sqrt(mask)
    if real:
        result = np.fft.irfftn(np.fft.rfftn(data, axes=axes)*mask, s=[data.shape[i] for i in axes], axes=axes)
    else:
        result = np.fft.ifftn(np.fft.fftn(data, axes=axes)*mask, axes=axes)
    return result[tuple(slice(pad,pad+n) for n in image.shape)]


def test_butterworth_public_signature():
    from slimcv import _core, butterworth
    assert butterworth is _core.filters.butterworth


@pytest.mark.parametrize("spec", CASES, ids=[case["id"] for case in CASES])
@pytest.mark.parametrize("workers", (1,4))
def test_butterworth_owned_fft(reference_runtime, spec, workers, monkeypatch):
    import numpy as np
    import slimcv as xx
    image, kwargs = fixture(spec,np)
    if reference_runtime:
        _, _, expected, expected_error, _ = reference_case(spec,np,reference_runtime[1])
    elif spec["outcome"] == "success":
        expected = standalone_butterworth(image,kwargs,np)
    previous = xx.get_num_threads()
    try:
        xx.set_num_threads(workers)
        for attr in ("fftn","ifftn","rfftn","irfftn"):
            monkeypatch.setattr(np.fft, attr, lambda *a,**kw: pytest.fail("unexpected NumPy FFT"))
        if spec["outcome"] == "error":
            with pytest.raises((TypeError, ValueError, IndexError, OverflowError)):
                xx.butterworth(image,**kwargs)
        else:
            actual = xx.butterworth(image,**kwargs)
            relative, absolute = error_limits(spec,image,kwargs,expected,np)
            if not reference_runtime and image.dtype.char in "efF":
                # The forward single-precision FFT rounds before a promoted mask is applied.
                relative,absolute=max(relative,2e-6),max(absolute,2e-6)
            assert actual.shape == expected.shape and actual.dtype == expected.dtype
            np.testing.assert_allclose(actual,expected,rtol=relative,atol=absolute,equal_nan=True)
    finally:
        xx.set_num_threads(previous)


def reference_only():
    """Small original-only check, not a native test substitute or snapshot corpus."""
    np, original, runtime = original_runtime()
    rows = []
    for spec in CASES:
        _, _, result, error, messages = reference_case(spec, np, original)
        rows.append(dict(id=spec["id"], error=error, warnings=messages,
                         result_dtype=None if error else result.dtype.str,
                         result_shape=None if error else list(result.shape),
                         nonfinite_components=0 if error else int(np.count_nonzero(~np.isfinite(result)))))
    print(json.dumps(dict(status="REFERENCE_ONLY", native_coverage=0, cases=len(rows),
                         successes=sum(row["error"] is None for row in rows),
                         source_errors=sum(row["error"] is not None for row in rows),
                         runtime=runtime, observations=rows), indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-only", action="store_true", required=True)
    parser.parse_args()
    reference_only()
