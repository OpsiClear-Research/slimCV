"""Independent clipped-neighborhood checks for the extended spatial rank filters."""

import numpy as np
import pytest

import slimcv as cv
from slimcv.filters import rank


def neighborhoods(image, footprint, shifts, mask=None, *, exclude_center=False):
    anchor = np.array(footprint.shape) // 2 + shifts
    offsets = np.argwhere(footprint > 0) - anchor
    if exclude_center:
        offsets = offsets[np.any(offsets != 0, axis=1)]
    for point in np.ndindex(image.shape):
        coords = offsets + point
        valid = ((0 <= coords) & (coords < image.shape)).all(axis=1)
        indices = tuple(coords[valid].T)
        values = image[indices]
        if mask is not None:
            values = values[mask[indices] != 0]
        yield point, int(image[point]), values.astype(np.int64)


@pytest.mark.parametrize("shape,shifts", [((13,), (1,)), ((2, 3, 3, 5), (0, 1, -1, 1))])
def test_shifted_generic_windows_and_strided_output(shape, shifts):
    rng = np.random.default_rng(214)
    wide = (*shape[:-1], 2 * shape[-1])
    image = rng.integers(0, 997, wide, dtype=np.uint16)[..., ::-2]
    mask = rng.integers(0, 2, wide, dtype=np.uint8)[..., ::2]
    footprint = np.ones((3,) * image.ndim, np.int8)
    footprint.flat[::5] = -1
    expected_mean = np.zeros(shape, np.float32)
    expected_median = np.zeros(shape, np.uint16)
    expected_entropy = np.zeros(shape, np.float64)
    for point, _, values in neighborhoods(image, footprint, shifts, mask):
        if values.size:
            expected_mean[point] = values.mean()
            expected_median[point] = np.sort(values)[values.size // 2]
            p = np.unique(values, return_counts=True)[1] / values.size
            expected_entropy[point] = -(p * np.log2(p)).sum()
    options = dict(shift_x=1, shift_y=-1, shift_z=1, mask=mask)
    storage = np.full(wide, -1, np.float32)
    out = storage[..., 1::2]
    actual = rank.generic.mean(image, footprint, out=out, **options)
    assert np.shares_memory(actual, out)
    np.testing.assert_array_equal(actual, expected_mean)
    np.testing.assert_array_equal(storage[..., ::2], -1)
    median = rank.median(image, footprint, **options)
    assert median.dtype == np.uint16
    np.testing.assert_array_equal(median, expected_median)
    entropy = rank.entropy(image, footprint, **options)
    assert entropy.dtype == np.float64
    np.testing.assert_allclose(entropy, expected_entropy, atol=1e-14)


@pytest.mark.parametrize("shape", [(5,), (5, 1, 1, 1)])
def test_decisions_and_default_median_across_first_axis(shape):
    image = np.array([7, 1, 9, 1, 7], np.uint8).reshape(shape)
    footprint = np.ones((9,) + (1,) * (image.ndim - 1), np.uint8)
    np.testing.assert_array_equal(rank.otsu(image, footprint), np.ones(shape, np.uint8))
    np.testing.assert_array_equal(rank.majority(image, footprint), np.ones(shape, np.uint8))
    np.testing.assert_array_equal(rank.median(image), np.array([7, 7, 1, 7, 7], np.uint8).reshape(shape))


@pytest.mark.parametrize("shape,shifts", [((7,), (-1,)), ((3, 2, 2, 4), (0, -1, 1, 0))])
def test_noise_excludes_shifted_center_without_mutating_footprint(shape, shifts):
    image = (3 * np.arange(np.prod(shape), dtype=np.uint8) + 30).reshape(shape)
    footprint = np.ones((3,) * image.ndim, np.uint8)
    footprint.flags.writeable = False
    expected = np.empty_like(image)
    for point, center, values in neighborhoods(image, footprint, shifts, exclude_center=True):
        expected[point] = np.abs(np.r_[values, 0, 255] - center).min()
    actual = rank.noise_filter(image, footprint, shift_x=-1, shift_y=1)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(footprint, 1)


@pytest.mark.parametrize("shape,shifts", [
    ((13,), (1,)), ((3, 4, 5), (0, -1, 1)), ((2, 3, 4, 5), (0, 1, -1, 0)),
])
def test_whole_bin_percentiles_strict_bilateral_and_clipped_histogram(shape, shifts):
    rng = np.random.default_rng(873)
    image = rng.integers(0, 12, shape, dtype=np.uint8)
    mask = rng.random(shape) > .32
    footprint = np.ones((3,) * image.ndim, np.uint8)
    footprint.flat[1::7] = 0
    footprint = footprint[..., ::-1]
    quantile = np.zeros_like(image)
    mean = np.zeros_like(image)
    bilateral = np.zeros_like(image)
    histogram = np.zeros(shape + (7,), np.float32)
    for point, center, values in neighborhoods(image, footprint, shifts, mask):
        if not values.size:
            continue
        quantile[point] = np.sort(values)[values.size // 4]
        levels, counts = np.unique(values, return_counts=True)
        cdf = counts.cumsum() / values.size
        selected = np.repeat(levels, counts * ((cdf >= .25) & (cdf <= .75)))
        if selected.size:
            mean[point] = selected.sum() // selected.size
        band = values[(center - 4 < values) & (values < center + 2)]
        if band.size:
            bilateral[point] = band.sum() // band.size
        # Omitted high bins still count towards the normalization denominator.
        histogram[point] = np.bincount(values, minlength=7)[:7] / values.size
    options = dict(mask=mask, shift_x=1, shift_y=-1)
    np.testing.assert_array_equal(rank.percentile(image, footprint, p0=.25, **options), quantile)
    np.testing.assert_array_equal(rank.mean_percentile(image, footprint, p0=.25, p1=.75, **options), mean)
    result = rank.bilateral.mean_bilateral(image, footprint, s0=2, s1=4, **options)
    np.testing.assert_array_equal(result, bilateral)
    storage = np.full(shape + (9,), -1, np.float32)
    out = storage[..., :7]
    result = rank.windowed_histogram(image, footprint, out=out, **options)
    assert np.shares_memory(result, out)
    np.testing.assert_array_equal(result, histogram)
    np.testing.assert_array_equal(storage[..., 7:], -1)
    actual = rank.generic.windowed_histogram(image, footprint, n_bins=np.int64(7), **options)
    assert actual.dtype == np.float64
    np.testing.assert_allclose(actual, histogram, rtol=1e-7)


@pytest.mark.parametrize("values,normalized", [
    (np.array([False, True]), [0, 255]),
    (np.array([-1, 0, .5, 1], np.float32), [0, 0, 128, 255]),
])
def test_default_histogram_depth_uses_converted_image(values, normalized):
    with pytest.warns(UserWarning, match="precision loss"):
        actual = rank.windowed_histogram(values, np.ones(1, bool))
    np.testing.assert_array_equal(actual, np.eye(256)[normalized])


def test_readonly_inputs_unaligned_output_and_small_uint16_histogram():
    image = np.array([2, 0, 1], np.uint16)
    mask = np.array([1, 0, 1], np.uint8)
    image.flags.writeable = mask.flags.writeable = False
    out = np.ndarray(image.shape, np.uint16, buffer=bytearray(image.nbytes + 1), offset=1)
    rank.sum(image, np.ones(3), out=out, mask=mask)
    np.testing.assert_array_equal(out, [2, 3, 1])
    actual = rank.windowed_histogram(image, np.ones(1), mask=mask)
    np.testing.assert_array_equal(actual, [[0, 0, 1], [0, 0, 0], [0, 1, 0]])


@pytest.mark.parametrize("alias", ["image", "reversed", "mask", "bool_mask", "footprint"])
def test_original_input_aliases_are_rejected_before_stores(alias):
    image = np.arange(24, dtype=np.uint8).reshape(2, 2, 2, 3)
    footprint = np.ones_like(image)
    mask = np.ones_like(image)
    mask.flat[::3] = 0
    if alias == "reversed":
        out, image = image.view(), image[..., ::-1]
    elif alias == "bool_mask":
        out, mask = mask.view(), mask.view(bool)
    else:
        out = {"image": image, "mask": mask, "footprint": footprint}[alias].view()
    before = out.copy()
    with pytest.raises(ValueError, match="overlap"):
        rank.mean_bilateral(image, footprint, mask=mask, out=out)
    np.testing.assert_array_equal(out, before)


@pytest.mark.parametrize("operation,options", [
    (rank.mean, {"shift_x": 2}),
    (rank.mean, {"mask": np.ones((2, 3, 2, 4), np.uint8)}),
    (rank.mean_percentile, {"p0": .9, "p1": .1}),
    (rank.percentile, {"p0": np.nan}),
    (rank.windowed_histogram, {"n_bins": 3}),
    (rank.windowed_histogram, {"n_bins": 257}),
])
def test_invalid_parameters_preserve_caller_storage(operation, options):
    image = np.arange(48, dtype=np.uint8).reshape(2, 2, 3, 4)
    shape = image.shape + ((2,) if operation is rank.windowed_histogram else ())
    out = np.full(shape, 91, np.uint8)
    with pytest.raises(ValueError):
        operation(image, np.ones((3,) * 4), out=out, **options)
    np.testing.assert_array_equal(out, 91)


def test_invalid_scalar_and_vector_destinations_are_never_partially_written():
    image = np.arange(7, dtype=np.uint8)
    footprint = np.ones(3)
    storage = np.full((7, 4), -1, np.float64)
    for out in (storage[:6, 0], storage[:, :2], storage[::-1, 0]):
        with pytest.raises((ValueError, OverflowError)):
            rank.median(image, footprint, out=out)
    for out in (storage[:, 0], storage[:, :0], storage[:, ::2]):
        with pytest.raises(ValueError):
            rank.windowed_histogram(image, footprint, out=out)
    storage.flags.writeable = False
    with pytest.raises(ValueError, match="read-only"):
        rank.windowed_histogram(image, footprint, out=storage)
    np.testing.assert_array_equal(storage, -1)


@pytest.mark.parametrize("shape", [(), (1,) * 5, (3, 0, 2, 1)])
def test_spatial_rank_limits_and_empty_images(shape):
    with pytest.raises(ValueError):
        rank.median(np.zeros(shape, np.uint8))


def test_percentile_hook_revoking_output_access_prevents_stores():
    image = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    out = np.full_like(image, 42)

    class Percentile:
        def __float__(self):
            out.flags.writeable = False
            return .5

    with pytest.raises(ValueError, match="read-only"):
        rank.percentile(image, np.ones((3, 3, 3)), out=out, p0=Percentile())
    np.testing.assert_array_equal(out, 42)


def test_shift_hook_cannot_exceed_prepared_uint16_bins_after_partial_output():
    image = np.full(9, 2, np.uint16)
    out = np.full_like(image, 42)

    class Shift:
        def __int__(self):
            image[-1] = 500
            return 0

    with pytest.raises(ValueError):
        rank.minimum(image, np.ones(3), out=out, shift_x=Shift())
    np.testing.assert_array_equal(out, 42)


@pytest.mark.parametrize("shape", [(11,), (2, 3, 5), (2, 3, 2, 5)])
def test_pipeline_rank_mask_and_histogram_have_distinct_output_ranks(shape):
    image = np.random.default_rng(96).integers(0, 16, shape, dtype=np.uint8)
    mask = np.ones(shape, np.uint8)
    mask[::2] = 0
    footprint = np.ones((3,) * image.ndim, np.uint8)
    pipeline = cv.Pipeline()
    x = pipeline.input()
    low = pipeline.call(rank.percentile, x, footprint, mask=pipeline.input())
    hist = pipeline.call(rank.windowed_histogram, x, footprint, n_bins=16)
    plan = pipeline.compile(low, hist)
    actual_low, actual_hist = plan.run(image, mask)
    expected_low = np.zeros_like(image)
    expected_hist = np.empty(shape + (16,), np.float64)
    for point, _, values in neighborhoods(image, footprint, 0, mask):
        if values.size:
            expected_low[point] = values.min()
    for point, _, values in neighborhoods(image, footprint, 0):
        expected_hist[point] = np.bincount(values, minlength=16) / values.size
    np.testing.assert_array_equal(actual_low, expected_low)
    np.testing.assert_allclose(actual_hist, expected_hist)
