"""Numerical and input-layout edge cases for CPU comparisons."""
import hashlib

import numpy as np
import pytest

from benchmarks.compare_pipeline import _accuracy, _cases, _inputs, _thresholded, main


@pytest.mark.parametrize('dtype, score_type', [(np.float32, np.float32), (np.float64, np.float64),
                                               (np.uint8, np.float64)])
def test_rounded_threshold_crossing_is_reported_but_wrong_comparison_fails(dtype, score_type):
    threshold = 0.0625
    image = np.zeros((1, 1), dtype)
    score = np.full(image.shape, threshold, score_type)
    reference = np.nextafter(score, score_type(1))

    observed = _accuracy(image, reference, score, exact=False, threshold=threshold, mask=score > threshold)
    assert observed['passed'] and observed['mask_disagreements'] == 1
    assert observed['mask_disagreement_fraction'] == 1
    assert not _accuracy(image, reference, score, exact=True)['passed']

    # A >= bug can even agree with the reference mask despite being wrong
    # on the actual score. Comparing just the two binary images misses it.
    wrong = _accuracy(image, reference, score, exact=False, threshold=threshold, mask=score >= threshold)
    assert wrong['mask_disagreements'] == 0
    assert wrong['incorrect_threshold_pixels'] == 1 and not wrong['passed']


def test_alignment_scale_variation_preserves_worst_mask_and_score_evidence():
    threshold = 0.0625
    image = np.zeros((1, 2), np.float32)
    reference = np.full_like(image, threshold)
    higher = np.nextafter(reference, np.float32(1))
    lower = np.nextafter(reference, np.float32(0))
    scores = iter((reference, higher, lower))
    apply = _thresholded(lambda _: next(scores), threshold)
    evidence = None
    for _ in range(3):
        score, mask = apply(image)
        evidence = _accuracy(image, reference, score, exact=False, threshold=threshold, mask=mask, worst=evidence)
    assert evidence['passed'] and evidence['validated_calls'] == 3
    assert evidence['mask_disagreements'] == 2 and evidence['incorrect_threshold_pixels'] == 0
    assert evidence['max_abs_error'] == float(higher[0, 0]) - threshold
    assert evidence['max_rel_error'] == evidence['max_abs_error'] / threshold


def test_later_correct_output_does_not_cancel_an_invalid_timed_mask():
    image = np.zeros((1, 1), np.float32)
    score = np.full_like(image, 0.0625)
    evidence = None
    for mask in (score > 0.0625, score >= 0.0625, score > 0.0625):
        evidence = _accuracy(image, score, score, exact=False, threshold=0.0625, mask=mask, worst=evidence)
    assert not evidence['passed'] and evidence['incorrect_threshold_pixels'] == 1


def test_error_limits_are_per_pixel_and_zero_is_not_a_relative_denominator():
    image = np.zeros((1, 3), np.float32)
    reference = np.array([[0, 1e-6, 1]], np.float32)
    score = np.array([[2.1e-6, 1.5e-6, 1.000003]], np.float32)
    observed = _accuracy(image, reference, score, exact=False)
    assert observed['max_rel_error'] == pytest.approx(0.5)
    assert observed['max_abs_error'] == float(score[0, 2]) - 1
    assert not observed['passed'] and observed['scores_outside_tolerance'] == 1


def test_invalid_scores_cannot_pass_by_broadcast_cast_alias_or_nan():
    image = np.zeros((2, 3), np.float32)
    reference = np.zeros_like(image)
    for invalid in (reference[:1], reference.astype(np.float64), image, np.full_like(image, np.nan)):
        with pytest.raises(ValueError):
            _accuracy(image, reference, invalid, exact=False)
    with pytest.raises(ValueError):
        _accuracy(image, reference, reference, exact=False, threshold=0, mask=np.zeros(image.shape, np.uint8))


@pytest.mark.parametrize('dtype', [np.float64, np.uint8])
def test_double_scores_require_double_tolerances_and_no_downcast(dtype):
    image = np.zeros((1, 2), dtype)
    reference = np.array([[0., 1.]])
    score = np.array([[2.1e-13, 1. + 3e-13]])
    observed = _accuracy(image, reference, score, exact=False)
    assert not observed['passed'] and observed['scores_outside_tolerance'] == 1
    assert _accuracy(image, reference, score, exact=True)['scores_outside_tolerance'] == 2
    with pytest.raises(ValueError, match='float64'):
        _accuracy(image, reference, score.astype(np.float32), exact=False)
    with pytest.raises(ValueError, match='float64'):
        _accuracy(image, reference.astype(np.float32), score, exact=False)


@pytest.mark.parametrize('dtype', ['float32', 'float64', 'uint8'])
def test_layouts_keep_rectangular_pixels_and_hash_the_entire_allocation(dtype):
    inputs = _inputs((5, 9), dtype, ('contiguous', 'transposed', 'stepped', 'reversed'))
    dense, original = next(inputs)
    assert dense.dtype == dtype and dense.shape == (5, 9)
    assert original['input_sha256'] == original['storage_sha256'] == hashlib.sha256(dense).hexdigest()
    for image, info in inputs:
        np.testing.assert_array_equal(image, dense)
        assert not image.flags.c_contiguous and image.strides == info['strides']
        assert info['input_sha256'] == hashlib.sha256(image.tobytes()).hexdigest() == original['input_sha256']
        assert info['storage_sha256'] == hashlib.sha256(image.base).hexdigest()
        if info['layout'] == 'transposed':
            assert image.flags.f_contiguous
        elif info['layout'] == 'stepped':
            assert image.strides[1] == 2 * image.itemsize
            image.base[0, 1] = 1
            assert info['storage_sha256'] != hashlib.sha256(image.base).hexdigest()
            np.testing.assert_array_equal(image, dense)
        else:
            assert image.strides[1] < 0


@pytest.mark.parametrize('dtype', ['uint8', 'float64'])
def test_external_filters_normalize_once_before_blurring_a_strided_image(dtype):
    cv2 = pytest.importorskip('cv2')
    import slimcv as cv
    from benchmarks import pipeline

    raw = np.random.default_rng(41).integers(256, size=(11, 34), dtype=np.uint8)
    values = raw.astype(np.float64) / 255
    image = (raw if dtype == 'uint8' else values)[:, ::-2]
    cases = _cases(pipeline, cv, cv2, dtype)
    for name in ('gaussian', 'sobel', 'scharr', 'gaussian_sobel_mask'):
        work, alternatives, threshold = cases[name]
        expected = work.eager(values[:, ::-2])
        for fn in alternatives.values():
            actual = fn(image)
            assert actual.dtype == np.float64
            np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=2e-13)
            if threshold is not None:
                np.testing.assert_array_equal(actual > threshold, expected > threshold)


@pytest.mark.parametrize('args, reason', [
    (['--dtype', 'float64', 'uint8', '--case', 'contrast'], 'uint8 contrast is unsupported'),
    (['--size', '1', '--layout', 'transposed'], 'a 1x1 view is always contiguous'),
])
def test_unsupported_combinations_are_rejected_before_timing(args, reason, capsys):
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2 and reason in capsys.readouterr().err
