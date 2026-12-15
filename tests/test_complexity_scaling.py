"""Complexity-cliff scaling and correctness regression tests for Phase A.5 upgrades."""

import time

import numpy as np
import pytest

import slimcv as xx
from slimcv import draw, feature, filters, measure, segmentation, transform

try:
    from skimage import feature as ref_feature
    from skimage import filters as ref_filters
    from skimage import transform as ref_transform
except ModuleNotFoundError:
    HAS_SKIMAGE = False
else:
    HAS_SKIMAGE = True


def _checker_blobs(shape, dtype=np.float32):
    y, x = np.mgrid[:shape[0], :shape[1]]
    img = (
        np.sin(x * 0.13) * np.cos(y * 0.17)
        + 0.5 * np.sin((x + y) * 0.07)
        + 0.25 * np.cos((x - y) * 0.29)
    )
    img = (img - img.min()) / (img.max() - img.min())
    return img.astype(dtype)


def test_gabor_oblique_isotropic_correctness_and_speed():
    image = _checker_blobs((256, 256), dtype=np.float64)
    t0 = time.perf_counter()
    real, imag = filters.gabor(image, frequency=0.2, theta=np.pi / 4, sigma_x=3.0, sigma_y=3.0)
    elapsed = time.perf_counter() - t0
    assert real.shape == image.shape and imag.shape == image.shape
    assert np.all(np.isfinite(real)) and np.all(np.isfinite(imag))
    assert elapsed < 5.0
    if HAS_SKIMAGE:
        exp_r, exp_i = ref_filters.gabor(image, frequency=0.2, theta=np.pi / 4, sigma_x=3.0, sigma_y=3.0)
        np.testing.assert_allclose(real, exp_r, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(imag, exp_i, rtol=1e-11, atol=1e-12)


def test_resize_3d_cubic_scaling():
    z, y, x = np.mgrid[:48, :48, :48]
    vol = (0.3 * z + 0.5 * y - 0.2 * x + 10.0).astype(np.float64)
    t0 = time.perf_counter()
    out = transform.resize(vol, (72, 72, 72), order=3, mode="reflect", anti_aliasing=False, preserve_range=True)
    elapsed = time.perf_counter() - t0
    assert out.shape == (72, 72, 72) and out.dtype == np.float64
    assert np.all(np.isfinite(out))
    assert elapsed < 5.0
    if HAS_SKIMAGE:
        expected = ref_transform.resize(vol, (72, 72, 72), order=3, mode="reflect", anti_aliasing=False, preserve_range=True)
        np.testing.assert_allclose(out, expected, rtol=1e-11, atol=1e-11)


def test_farid_f64_large_values():
    y, x = np.mgrid[:128, :128]
    image = 100.0 + 25.0 * np.sin(x * 0.1) + 30.0 * np.cos(y * 0.12)
    assert image.dtype == np.float64 and image.max() > 16.0
    mag = filters.farid(image)
    assert mag.shape == image.shape and mag.dtype == np.float64
    assert np.all(np.isfinite(mag)) and mag.max() > 0.0
    # Constant plane > 16.0 must have zero Farid gradient.
    flat = np.full((64, 64), 250.0, dtype=np.float64)
    np.testing.assert_allclose(filters.farid(flat), 0.0, atol=1e-12)
    if HAS_SKIMAGE:
        np.testing.assert_allclose(mag, ref_filters.farid(image), rtol=1e-12, atol=1e-12)


def test_multiotsu_6_classes():
    rng = np.random.default_rng(77)
    modes = np.array([20, 60, 100, 145, 190, 235], dtype=np.float64)
    labels = rng.integers(0, 6, size=(256, 256))
    image = np.clip(modes[labels] + rng.normal(0.0, 4.0, size=(256, 256)), 0, 255).astype(np.uint8)
    t0 = time.perf_counter()
    thresholds = filters.threshold_multiotsu(image, classes=6)
    elapsed = time.perf_counter() - t0
    assert len(thresholds) == 5
    assert np.all(np.diff(thresholds) > 0)
    assert elapsed < 1.0
    # Each threshold should sit cleanly between adjacent mode centers.
    for thr, lo, hi in zip(thresholds, modes[:-1], modes[1:]):
        assert lo < thr < hi
    if HAS_SKIMAGE:
        np.testing.assert_array_equal(
            filters.threshold_multiotsu(image, classes=6, nbins=32),
            ref_filters.threshold_multiotsu(image, classes=6, nbins=32),
        )


def test_median_monotonic_ramp_linear_scaling():
    y, x = np.mgrid[:256, :256]
    ramp = (y + x).astype(np.uint16)
    t0 = time.perf_counter()
    m5 = filters.median(ramp, footprint=np.ones((5, 5), dtype=bool))
    t_5 = time.perf_counter() - t0
    t1 = time.perf_counter()
    m15 = filters.median(ramp, footprint=np.ones((15, 15), dtype=bool))
    t_15 = time.perf_counter() - t1
    # In the interior of a separable linear ramp, median equals the center pixel.
    np.testing.assert_array_equal(m5[2:-2, 2:-2], ramp[2:-2, 2:-2])
    np.testing.assert_array_equal(m15[7:-7, 7:-7], ramp[7:-7, 7:-7])
    # O(N) vs O(N |B|^2): 9x footprint area should scale far slower than 9x.
    assert t_15 < max(0.5, 5.0 * t_5)


def test_ellipse_model_eberly_residuals_and_noisy_circle():
    rng = np.random.default_rng(2025)
    t = np.linspace(0.0, 2.0 * np.pi, 200, endpoint=False)
    pts_circle = np.column_stack((5.0 + 10.0 * np.cos(t), -3.0 + 10.0 * np.sin(t)))
    pts_noisy = pts_circle + rng.normal(0.0, 0.02, size=pts_circle.shape)
    fitted = measure.EllipseModel.from_estimate(pts_noisy)
    assert isinstance(fitted, measure.EllipseModel)
    np.testing.assert_allclose(fitted.center, [5.0, -3.0], atol=0.1)
    np.testing.assert_allclose(fitted.axis_lengths, [10.0, 10.0], atol=0.1)

    # Eberly residuals on many points: exact match to CircleModel for a == b, and fast.
    circle_model = measure.EllipseModel((1.5, -2.5), (8.0, 8.0), 0.37)
    probe = rng.normal(scale=12.0, size=(20000, 2))
    t0 = time.perf_counter()
    res = circle_model.residuals(probe)
    elapsed = time.perf_counter() - t0
    expected = np.abs(np.hypot(probe[:, 0] - 1.5, probe[:, 1] + 2.5) - 8.0)
    np.testing.assert_allclose(res, expected, rtol=1e-12, atol=1e-12)
    assert elapsed < 1.0


def test_orb_large_image_scaling():
    image = _checker_blobs((1024, 1024), dtype=np.float32)
    detector = feature.ORB(n_keypoints=300)
    t0 = time.perf_counter()
    detector.detect_and_extract(image)
    elapsed = time.perf_counter() - t0
    assert 0 < len(detector.keypoints) <= 300
    assert detector.descriptors.shape == (len(detector.keypoints), 256)
    assert elapsed < 5.0


def test_sift_large_image_scaling():
    image = _checker_blobs((768, 768), dtype=np.float32)
    detector = feature.SIFT(upsampling=1)
    t0 = time.perf_counter()
    detector.detect_and_extract(image)
    elapsed = time.perf_counter() - t0
    assert len(detector.keypoints) > 0
    assert detector.descriptors.shape == (len(detector.keypoints), 128)
    assert elapsed < 10.0


def test_corner_moravec_window_correctness_and_scaling():
    rng = np.random.default_rng(123)
    small = rng.integers(0, 256, size=(33, 33), dtype=np.uint8)
    small_f = small.astype(np.float64) / 255.0

    def naive_moravec(img_f, w):
        h, width = img_f.shape
        out = np.zeros_like(img_f)
        b = 2 * w
        for y in range(b, h - b):
            for x in range(b, width - b):
                best = np.inf
                for dy in range(-w, w + 1):
                    for dx in range(-w, w + 1):
                        if dy != 0 and dx != 0:
                            p = img_f[y - w : y + w + 1, x - w : x + w + 1]
                            q = img_f[y - w + dy : y + w + 1 + dy, x - w + dx : x + w + 1 + dx]
                            best = min(best, float(np.sum((p - q) ** 2)))
                out[y, x] = best
        return out

    for w in (2, 3, 5):
        actual = feature.corner_moravec(small, window_size=w)
        np.testing.assert_allclose(actual, naive_moravec(small_f, w), rtol=1e-12, atol=1e-12)

    large_u8 = rng.integers(0, 256, size=(320, 320), dtype=np.uint8)
    t0 = time.perf_counter()
    resp3 = feature.corner_moravec(large_u8, window_size=3)
    elapsed3 = time.perf_counter() - t0
    assert resp3.shape == (320, 320) and resp3.max() > 0
    assert elapsed3 < 2.0

    med_u8 = rng.integers(0, 256, size=(128, 128), dtype=np.uint8)
    resp5 = feature.corner_moravec(med_u8, window_size=5)
    assert resp5.shape == (128, 128) and resp5.max() > 0


def test_felzenszwalb_zero_tie_radix_and_scaling():
    img = np.zeros((512, 512, 3), dtype=np.uint8)
    img[64:220, 80:300] = [200, 40, 20]
    img[260:450, 180:440] = [30, 180, 210]
    t0 = time.perf_counter()
    labels = segmentation.felzenszwalb(img, scale=100, sigma=0.8, min_size=50)
    elapsed = time.perf_counter() - t0
    assert labels.shape == (512, 512)
    assert labels.min() == 0 and len(np.unique(labels)) >= 3
    assert elapsed < 5.0
    if HAS_SKIMAGE:
        from skimage import segmentation as ref_seg
        np.testing.assert_array_equal(labels, ref_seg.felzenszwalb(img, scale=100, sigma=0.8, min_size=50))


def test_hough_line_1200x1200_and_peaks():
    mask = np.zeros((1200, 1200), dtype=np.uint8)
    mask[350, :] = 1
    mask[:, 720] = 1
    t0 = time.perf_counter()
    h, theta, d = transform.hough_line(mask)
    votes, angles, dists = transform.hough_line_peaks(h, theta, d, num_peaks=4)
    elapsed = time.perf_counter() - t0
    assert h.shape[1] == 180 and h.shape[0] > 3000
    assert len(votes) == 2
    assert int(votes[0]) == 1200 and int(votes[1]) == 1200
    assert elapsed < 5.0


def test_hough_circle_800x800_and_peaks():
    mask = np.zeros((800, 800), dtype=np.uint8)
    rr, cc = draw.circle_perimeter(400, 350, 75, shape=mask.shape)
    mask[rr, cc] = 1
    radii = np.arange(65, 86, 5)
    t0 = time.perf_counter()
    acc = transform.hough_circle(mask, radii)
    votes, cx, cy, r = transform.hough_circle_peaks(acc, radii, total_num_peaks=3)
    elapsed = time.perf_counter() - t0
    assert acc.shape == (len(radii), 800, 800)
    assert len(votes) >= 1
    assert (int(cx[0]), int(cy[0]), int(r[0])) == (350, 400, 75)
    assert elapsed < 5.0


def test_probabilistic_hough_line_large():
    mask = np.zeros((600, 600), dtype=np.uint8)
    mask[150, 50:550] = 1
    mask[420, 40:560] = 1
    for k in range(0, 600, 30):
        mask[k, :] = 1
    assert int(np.count_nonzero(mask)) > 4096
    t0 = time.perf_counter()
    lines = transform.probabilistic_hough_line(mask, threshold=40, line_length=80, line_gap=5, rng=42)
    elapsed = time.perf_counter() - t0
    assert len(lines) >= 10
    assert elapsed < 3.0
