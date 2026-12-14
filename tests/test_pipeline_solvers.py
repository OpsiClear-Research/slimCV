import numpy as np
import pytest

import slimcv as cv


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_tv_fallback_matches_finite_iterations_and_keeps_input_alias_only_once(dtype):
    pipeline = cv.Pipeline()
    image, iterations = pipeline.input(), pipeline.input()
    # Negative eps forces the staged fallback. Like zero eps, it cannot
    # satisfy the strict stopping test on this positive-energy image.
    plan = pipeline.compile(pipeline.call(cv.restoration.denoise_tv_chambolle, image,
                                          weight=0.375, eps=-1.0, max_num_iter=iterations))
    owner = np.random.default_rng(52).random((11, 17)).astype(dtype)
    view = owner[::-1, ::2]
    view.setflags(write=False)
    for count in (1, 2, 9):
        owner[2, 4] = count / 16
        before = owner.copy()
        expected = cv.restoration.denoise_tv_chambolle(view, weight=0.375, eps=0.0, max_num_iter=count)
        actual = plan.run(view, count)
        assert actual.dtype == dtype and actual.shape == view.shape
        assert actual.tobytes() == expected.tobytes()
        if count == 1:
            assert actual is view
        else:
            assert actual.flags.owndata and not np.shares_memory(actual, owner)
        np.testing.assert_array_equal(owner, before)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_tv_fallback_stops_after_square_and_norm_reductions(dtype):
    # The energies are 1/2, 4/9, 23/49. Only the third step crosses
    # eps * E0 = 0.05. The large cap puts this outside finite admission.
    image = np.array([0, 2], dtype=dtype)
    denoise = cv.restoration.denoise_tv_chambolle
    expected = denoise(image, weight=0.5, eps=0.0, max_num_iter=3)
    actual = denoise(image, weight=0.5, eps=0.1, max_num_iter=20001)
    np.testing.assert_array_equal(actual, expected)


def test_tv_fallback_keeps_channels_independent_and_propagates_numpy_errors():
    image = np.asfortranarray(np.random.default_rng(49).random((9, 3, 7)).astype(np.float32))
    denoise = cv.restoration.denoise_tv_chambolle
    with np.errstate(over="raise"), pytest.raises(FloatingPointError, match="overflow encountered in multiply"):
        denoise(np.array([0.0, 1000.0]), weight=1e-307, max_num_iter=4)
    actual = denoise(image, eps=-1.0, max_num_iter=6, channel_axis=1)
    expected = np.stack([denoise(image[:, c], eps=0.0, max_num_iter=6) for c in range(3)], axis=1)
    assert actual.flags.f_contiguous and not np.shares_memory(actual, image)
    np.testing.assert_array_equal(actual, expected)


def test_tv_fallback_does_not_bypass_subclass_addition():
    additions = []

    class Shifted(np.ndarray):
        def __add__(self, delta):
            additions.append(delta.copy())
            return np.asarray(self) + delta + np.float32(0.125)

    image = np.arange(20, dtype=np.float32).reshape(4, 5).view(Shifted)
    actual = cv.restoration.denoise_tv_chambolle(image, eps=-1.0, max_num_iter=5)
    assert len(additions) == 4
    np.testing.assert_array_equal(actual, np.asarray(image) + additions[-1] + np.float32(0.125))


@pytest.mark.parametrize("shape, compact", [
    ((13,), True), ((33, 35), False), ((5, 8, 9), True), ((4, 7, 7, 8), False),
])
def test_random_walker_bytes_match_normalized_double_on_changed_images_and_seeds(shape, compact):
    options = dict(beta=7.0, tol=1e-7, spacing=(1.25, 0.75, 1.5, 2.0)[:len(shape)])
    walk = cv.segmentation.random_walker
    pipeline = cv.Pipeline()
    image, seeds = pipeline.input(), pipeline.input()
    plan = pipeline.compile(pipeline.call(walk, image, seeds, **options),
                            pipeline.call(walk, image, seeds, return_full_prob=True, **options))
    data = (np.arange(np.prod(shape)) * 73 + 19).astype(np.uint8).reshape(shape)
    markers = np.zeros(shape, dtype=np.int16)
    if compact:
        markers.flat[::3] = 41
        markers.flat[1::3] = 3
    else:
        markers.flat[0], markers.flat[-1] = 41, 3
    markers.flat[5] = 9
    with pytest.raises(NotImplementedError, match="random_walker"):
        plan.run(np.zeros_like(data), markers)
    for new_seed in (0, 13):
        markers.flat[8] = new_seed
        before, original_seeds = data.copy(), markers.copy()
        normalized = data.astype(np.float64) * (1.0 / 255.0)
        expected = walk(normalized, markers, return_full_prob=True, **options)
        labels, probabilities = plan.run(data, markers)
        assert labels.dtype == markers.dtype and probabilities.dtype == np.float64
        np.testing.assert_array_equal(probabilities, expected)
        np.testing.assert_array_equal(labels, np.argmax(expected, axis=0) + 1)
        np.testing.assert_array_equal(data, before)
        np.testing.assert_array_equal(markers, original_seeds)
        data ^= np.uint8(0x95)
