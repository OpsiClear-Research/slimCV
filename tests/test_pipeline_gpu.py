"""Exercise the real CUDA path; a CPU fallback must not mask a failed upload."""

from concurrent.futures import ThreadPoolExecutor
import os
from threading import Barrier
import weakref

import numpy as np
import pytest

import slimcv as cv


requires_cuda = pytest.mark.skipif(
    os.environ.get("SLIMCV_PIPELINE_BACKEND") != "cuda",
    reason="requires a CUDA build and SLIMCV_PIPELINE_BACKEND=cuda",
)


def test_explicit_upload_requires_a_real_device_even_when_host_fallback_is_available():
    image = np.arange(17, dtype=np.uint8)
    if not cv.gpu_available():
        with pytest.raises(RuntimeError, match="CUDA"):
            cv.DeviceImage.upload(image)
    else:
        device = cv.DeviceImage.upload(image)
        np.testing.assert_array_equal(device.download(), image)


def test_device_upload_rejects_implicit_layout_and_dtype_changes():
    source = np.arange(21, dtype=np.float32).reshape(3, 7)
    for image in (source.T, source[::-1], source.astype(source.dtype.newbyteorder("S")),
                  np.ndarray(source.shape, source.dtype, buffer=bytearray(source.nbytes + 1), offset=1),
                  source[:0], np.lib.stride_tricks.as_strided(source, shape=(4, 7), strides=source.strides)):
        with pytest.raises(ValueError):
            cv.DeviceImage.upload(image)
    for image in (source.astype(np.int64), source.view(np.dtype(np.float32, metadata={"unit": "mm"})), [1.0]):
        with pytest.raises(TypeError):
            cv.DeviceImage.upload(image)
    with pytest.raises(ValueError):
        cv.DeviceImage.upload(source, rgb=True)


@requires_cuda
@pytest.mark.parametrize("shape", [(257,), (37, 521), (3, 5, 29), (2, 3, 7, 17)])
def test_resident_results_are_independent_across_plans_and_host_lifetimes(shape, monkeypatch):
    # An explicit device call must not silently honor a host-only preference.
    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "cpu")
    image = np.random.default_rng(129).integers(0, 256, (*shape, 3), np.uint8)
    p = cv.Pipeline()
    x = p.input()
    prepare = p.compile(p.float32(p.gaussian(p.rgb2gray(x), 0.75, mode="reflect")))
    edge = p.compile(p.float64(p.scharr(p.gaussian(x, 1.25))))
    threshold = p.compile(p.greater(x, 0.05))
    invert = p.compile(p.invert(x))
    expected_pixels = image.copy()
    expected_blurred = prepare.run(image)
    expected_edge = edge.run(expected_blurred)
    image.flags.writeable = False
    uploaded = cv.DeviceImage.upload(image, rgb=True)
    assert uploaded.device == 0 and uploaded.shape == image.shape and uploaded.channels == 3
    assert uploaded.dtype == np.uint8
    ref = weakref.ref(image)
    image.flags.writeable = True
    image.fill(0)
    del image
    assert ref() is None

    blurred = prepare.run_device(uploaded)
    assert blurred.dtype == np.float32 and blurred.shape == shape and blurred.channels == 1
    np.testing.assert_array_equal(uploaded.download(), expected_pixels)
    del uploaded, prepare
    first = edge.run_device(blurred)
    mask = threshold.run_device(first)
    assert mask.dtype == np.bool_ and mask.shape == shape
    # Resident masks are byte-addressable even at partial ballot/block tails.
    for _ in range(3):
        duplicate = invert.run_device(mask).download()
        np.testing.assert_array_equal(duplicate, ~(expected_edge > 0.05))
        duplicate[:] = False
        edge.run_device(blurred).download().fill(0)
    np.testing.assert_array_equal(mask.download(), expected_edge > 0.05)
    np.testing.assert_array_equal(first.download().view(np.uint64), expected_edge.view(np.uint64))
    np.testing.assert_array_equal(blurred.download().view(np.uint32), expected_blurred.view(np.uint32))


@requires_cuda
@pytest.mark.parametrize("dtype,shape,rgb", [
    (np.bool_, (13, 37), False),
    (np.uint8, (2, 13, 37), True),
    (np.float32, (2, 3, 13, 37), False),
    (np.float64, (13, 37), True),
])
def test_resident_crop_and_orientation_are_bitwise_and_feed_other_plans(dtype, shape, rgb, monkeypatch):
    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "cpu")
    rng = np.random.default_rng(89)
    full = (*shape, 3) if rgb else shape
    pixels = rng.integers(0, 256, full, np.uint8)
    if dtype == np.bool_:
        pixels = pixels > 127
    elif dtype != np.uint8:
        pixels = pixels.astype(dtype) / dtype(255)
    src = cv.DeviceImage.upload(pixels, rgb=rgb)
    axes = (len(shape)-2, len(shape)-1)
    patch = pixels[..., 2:12, 3:36, :] if rgb else pixels[..., 2:12, 3:36]
    rotated = np.ascontiguousarray(np.rot90(patch, -1, axes=axes))
    device = src.crop(top=2, left=3, height=10, width=33, orientation=6)
    assert device.shape == rotated.shape and device.channels == (3 if rgb else 1)
    np.testing.assert_array_equal(device.download().view(np.uint8), rotated.view(np.uint8))
    np.testing.assert_array_equal(device.orient(8).download(), patch)
    np.testing.assert_array_equal(src.download(), pixels)
    p = cv.Pipeline()
    x = p.input()
    if rgb:
        x = p.rgb2gray(x)
    plan = p.compile(p.invert(x) if dtype == np.bool_ else p.sobel(x))
    result = plan.run_device(device)
    del src, device
    np.testing.assert_array_equal(result.download().view(np.uint8), plan.run(rotated).view(np.uint8))


@requires_cuda
def test_resident_plane_validation_precedes_indexing_and_does_not_quiet_nans():
    bits = np.array([[0x8000000000000000, 0x7FF0000000000042, 0x7FF8000000AABCDF],
                     [1, 0xFFF0000000000000, 0x7FF0000000000000]], dtype=np.uint64)
    src = cv.DeviceImage.upload(bits.view(np.float64))
    for tag in (0, -1, 9, 257):
        with pytest.raises(ValueError, match="orientation"):
            src.orient(tag)
        with pytest.raises(ValueError, match="orientation"):
            src.crop(0, 0, 1, 1, orientation=tag)
    for box in ((2, 0, 1, 1), (0, 2, 1, 2), (0, 0, 0, 1), (0, 0, 1, 0),
                (np.iinfo(np.uintp).max, 1, 1, 1)):
        with pytest.raises(ValueError, match="crop"):
            src.crop(*box)
    line = cv.DeviceImage.upload(bits[0].view(np.float64))
    with pytest.raises(ValueError, match="spatial"):
        line.orient(5)
    with pytest.raises(ValueError, match="spatial"):
        line.crop(0, 0, 1, 1)
    np.testing.assert_array_equal(src.orient(7).download().view(np.uint64), bits[::-1, ::-1].T)
    np.testing.assert_array_equal(src.crop(0, 1, 1, 2).download().view(np.uint64), bits[:1, 1:])
    np.testing.assert_array_equal(src.download().view(np.uint64), bits)


@requires_cuda
@pytest.mark.parametrize("precision", ["precise", "fast"])
def test_forced_host_masks_share_one_upload_and_allow_private_nans(precision):
    pixels = np.random.default_rng(82).random((43, 71), dtype=np.float32)
    p = cv.Pipeline()
    blur = p.gaussian(p.input(), 1.125, mode="reflect", precision=precision)
    left, right = p.sobel(blur), p.scharr(blur)
    plan = p.compile(p.greater(left, 0.03125), p.greater(right, 0.0625))
    reference = p.compile(blur)
    for tail in (np.nan, -0.0):
        pixels[-1, -1] = tail
        # Independent CPU paths produce the rounded blur and both gradients.
        with pytest.MonkeyPatch.context() as change:
            change.setenv("SLIMCV_PIPELINE_BACKEND", "cpu")
            rounded = reference.run(pixels)
            expected = (cv._core.gradient(rounded, "sobel") > 0.03125, cv._core.gradient(rounded, "scharr") > 0.0625)
        outputs = plan.run(pixels)
        report = plan.explain()
        assert "backend=cuda" in report and "cuda fallback" not in report
        assert "horizontal=2" in report and "cuda_prefix_stages=1" in report
        assert f"cuda_payload_bytes={pixels.nbytes+2*((pixels.size+7)//8)} " in report
        for actual, ref in zip(outputs, expected, strict=True):
            np.testing.assert_array_equal(actual, ref)


@requires_cuda
def test_automatic_device_estimate_charges_tiled_ballots_before_any_probe(monkeypatch):
    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "auto")
    p = cv.Pipeline()
    x = p.input()
    plan = p.compile(p.greater(p.sobel(p.invert(x)), 0.125))
    for width in (3, 5, 33):
        image = np.random.default_rng(51).random((5501, width), dtype=np.float32)
        result = plan.run(image)
        np.testing.assert_array_equal(result, cv._core.gradient(1.0-image, "sobel") > 0.125)
        report = plan.explain()
        wire = image.nbytes + min(image.size, image.shape[0]*((width+31)//32)*4)
        assert "backend=cpu" in report and "cuda_probe_setup_us" not in report
        assert f"cuda_transfer_bytes={wire} " in report


def test_resident_branches_reject_host_inputs():
    p = cv.Pipeline()
    x = p.input()
    plan = p.compile(p.sobel(x), p.scharr(x))
    with pytest.raises(TypeError):
        plan.run_device(image=np.ones((3, 7), np.float32))


def _assert_device_outputs(outputs, expected):
    assert isinstance(outputs, tuple)
    for image, reference in zip(outputs, expected, strict=True):
        assert isinstance(image, cv.DeviceImage)
        assert image.shape == reference.shape and image.dtype == reference.dtype
        np.testing.assert_array_equal(image.download().view(np.uint8), reference.view(np.uint8))


@requires_cuda
def test_resident_branches_keep_private_and_returned_prefixes_in_output_order(monkeypatch):
    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "cpu")
    pixels = np.random.default_rng(195).integers(0, 256, (37, 109, 3), np.uint8)
    p = cv.Pipeline()
    x = p.input()
    blur = p.gaussian(p.rgb2gray(x), mode="reflect")
    sobel, scharr = p.sobel(blur), p.scharr(blur)
    a, b = p.greater(sobel, 0.025), p.greater(scharr, 0.075)
    masks = p.compile(b, a, b)
    visible = p.compile(a, scharr, blur, sobel, b, p.sobel(blur), sobel)
    uploaded = cv.DeviceImage.upload(pixels, rgb=True)
    with pytest.raises(TypeError):
        visible.run_device(uploaded, image=uploaded)
    private = masks.run_device(image=uploaded)
    results = visible.run_device(uploaded)
    del uploaded
    assert private[0] is private[2]
    assert results[3] is results[6] and results[3] is not results[5]
    _assert_device_outputs(private, masks.run(pixels))
    _assert_device_outputs(results, visible.run(pixels))
    inverted = p.compile(p.invert(x)).run_device(image=private[0])
    assert isinstance(inverted, cv.DeviceImage)
    np.testing.assert_array_equal(inverted.download(), ~results[4].download())


@requires_cuda
@pytest.mark.parametrize("mode", ["nearest", "reflect"])
def test_resident_fast_and_precise_gaussian_prefixes_are_distinct(mode, monkeypatch):
    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "cpu")
    pixels = np.random.default_rng(724).random((59, 93), dtype=np.float32)
    p = cv.Pipeline()
    x = p.input()
    precise = p.gaussian(x, mode=mode)
    fast = p.gaussian(x, mode=mode, precision="fast")
    plan = p.compile(p.greater(p.scharr(fast), 0.05), precise, p.sobel(precise), fast)
    expected = plan.run(pixels)
    assert np.any(expected[1] != expected[3])
    _assert_device_outputs(plan.run_device(cv.DeviceImage.upload(pixels)), expected)
    for invalid in (pixels.astype(np.float64), pixels[0]):
        with pytest.raises(ValueError):
            plan.run_device(cv.DeviceImage.upload(invalid))


@requires_cuda
def test_resident_nan_policy_and_failed_graphs_leave_the_source_available():
    image = np.linspace(-1, 1, 521)
    image.view(np.uint64)[-1] = 0x7FF80000000042AB
    image[0] = -0.0
    image[1] = np.inf
    source = cv.DeviceImage.upload(image)
    p = cv.Pipeline()
    x = p.input()
    y = p.invert(x)
    invert = p.compile(y)
    compare = p.compile(p.greater(y, 0.5))
    repeated = p.compile(y, y)
    seen = []
    invalid = [p.compile(x), p.compile(y, x), p.compile(p.rgb2gray(x)), p.compile(y, p.rgb2gray(y)),
               p.compile(y, p.constant(1)), p.compile(y, p.pure(seen.append, x))]
    p.call(seen.append, "ordered")
    invalid.extend((p.compile(y), p.compile(y, y)))
    other = cv.Pipeline()
    left, right = other.input(), other.input()
    invalid.append(other.compile(other.invert(left), other.invert(right)))
    for plan in invalid:
        with pytest.raises(ValueError):
            plan.run_device(source)
    assert seen == []
    with pytest.raises(TypeError):
        invert.run_device(image)
    for plan in (invert, repeated):
        with pytest.raises(RuntimeError, match="NaN"):
            plan.run_device(source)
    np.testing.assert_array_equal(compare.run_device(source).download(), (1.0 - image) > 0.5)
    np.testing.assert_array_equal(source.download().view(np.uint64), image.view(np.uint64))
    image[-1] = 0.75
    clean = cv.DeviceImage.upload(image)
    np.testing.assert_array_equal(invert.run_device(clean).download(), 1.0 - image)
    first, second = repeated.run_device(clean)
    assert first is second
    np.testing.assert_array_equal(first.download(), 1.0 - image)


@requires_cuda
def test_concurrent_resident_consumers_share_only_immutable_images(monkeypatch):
    monkeypatch.setenv("SLIMCV_PIPELINE_BACKEND", "cpu")
    image = np.random.default_rng(731).random((193, 263), dtype=np.float64)
    source = cv.DeviceImage.upload(image)
    p = cv.Pipeline()
    x = p.input()
    plans = [p.compile(p.prewitt(p.gaussian(x, sigma, mode="reflect"))) for sigma in (1.0, 1.0625)]
    expected = [plan.run(image) for plan in plans]
    start = Barrier(8)

    def run(index):
        start.wait()
        result = plans[index].run_device(source)
        for _ in range(2):
            check = plans[1-index].run_device(source).download()
            np.testing.assert_array_equal(check.view(np.uint64), expected[1-index].view(np.uint64))
        return result

    with ThreadPoolExecutor(start.parties) as pool:
        outputs = list(pool.map(run, [0, 1] * 4))
    for i, output in enumerate(outputs):
        np.testing.assert_array_equal(output.download().view(np.uint64), expected[i % 2].view(np.uint64))


@requires_cuda
def test_gaussian_reuse_tracks_pixels_coefficients_shape_and_nan_status():
    p = cv.Pipeline()
    x = p.input()
    # Both sigmas have radius four: equal allocation size does not imply equal weights.
    plans = {s: p.compile(p.gaussian(x, s, mode="reflect")) for s in (1.0, 1.0625)}
    pixels = np.random.default_rng(818).random(73 * 91)
    first = plans[1.0].run(pixels.reshape(73, 91))
    assert "backend=cuda" in plans[1.0].explain()
    original = cv._core.gaussian(pixels.reshape(73, 91), 1.0, mode="reflect")
    for sigma, shape in ((1.0, (73, 91)), (1.0625, (73, 91)), (1.0625, (91, 73)),
                         (1.0625, (7, 13, 73)), (1.0, (73, 91))):
        pixels[37] += 0.5
        image = pixels.reshape(shape)
        expected = cv._core.gaussian(image, sigma, mode="reflect")
        actual = plans[sigma].run(image)
        assert "backend=cuda" in plans[sigma].explain()
        np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))

    # A declined result must preserve the NaN payload, then the very same plan
    # and input allocation must be usable on CUDA again with its status reset.
    for bits, backend in ((0x7FF8000000001234, "cpu"), (0x8000000000000000, "cuda")):
        image.view(np.uint64)[-1, -1] = bits
        expected = cv._core.gaussian(image, 1.0, mode="reflect")
        actual = plans[1.0].run(image)
        assert f"backend={backend}" in plans[1.0].explain()
        np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
    np.testing.assert_array_equal(first.view(np.uint64), original.view(np.uint64))


@requires_cuda
def test_concurrent_pageable_transfers_keep_results_private():
    rng = np.random.default_rng(917)
    cases = []
    for dtype, sigma, mask in ((np.uint8, 1.0, False), (np.float64, 1.0625, True),
                               (np.float32, 1.125, False), (np.float64, 0.875, False)):
        p = cv.Pipeline()
        edge = p.sobel(p.gaussian(p.input(), sigma, mode="reflect"))
        plan = p.compile(p.greater(edge, 0.05) if mask else edge)
        frames = []
        for _ in range(2):
            shape = (257, 263)
            image = rng.integers(0, 256, shape, dtype) if dtype == np.uint8 else rng.random(shape, dtype=dtype)
            expected = cv._core.gradient(cv._core.gaussian(image, sigma, mode="reflect"), "sobel")
            frames.append((image, expected > 0.05 if mask else expected))
        cases.append((plan, frames))

    # A narrow result must not put the mapped NaN flag in the middle of
    # the wider upload when the same private staging serves both directions.
    p = cv.Pipeline()
    narrow = p.compile(p.float32(p.input()))
    sources = [rng.random((257, 263)) for _ in range(2)]
    cases.append((narrow, [(image, image.astype(np.float32)) for image in sources]))

    start = Barrier(len(cases))

    def run(case):
        start.wait()
        plan, frames = case
        target = np.empty_like(frames[0][1])
        for image, expected in frames * 2:
            assert plan.run_into(target, image) is target
            assert "backend=cuda" in plan.explain()
            np.testing.assert_array_equal(target.view(np.uint8), expected.view(np.uint8))

    with ThreadPoolExecutor(len(cases)) as pool:
        list(pool.map(run, cases))
