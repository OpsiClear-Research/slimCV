"""Tests for modern local feature detectors & descriptors (FAST, AGAST, AKAZE)."""
import numpy as np
import pytest

import slimcv
from slimcv import feature, spatial


def _make_textured_image(shape=(192, 192)):
    rows, cols = shape
    y, x = np.mgrid[0:rows, 0:cols].astype(np.float64)
    img = np.full(shape, 25.0, dtype=np.float64)
    # Checkerboard square
    cb = ((np.arange(rows)[:, None] // 16 + np.arange(cols)[None, :] // 16) % 2) == 0
    mask = (y >= 24) & (y < 104) & (x >= 24) & (x < 104)
    img[mask & cb] += 170.0
    # Gaussian blobs
    blobs = [
        (40.0, 150.0, 6.0, 190.0),
        (85.0, 165.0, 9.0, 160.0),
        (140.0, 60.0, 7.0, 200.0),
        (150.0, 140.0, 5.0, 180.0),
        (115.0, 110.0, 11.0, 150.0),
    ]
    for cy, cx, sigma, amp in blobs:
        img += amp * np.exp(-0.5 * ((y - cy) ** 2 + (x - cx) ** 2) / (sigma ** 2))
    # Fine checkerboard patch
    fine_mask = (y >= 130) & (y < 175) & (x >= 90) & (x < 125)
    fine_cb = ((np.arange(rows)[:, None] % 12 < 6) ^ (np.arange(cols)[None, :] % 12 < 6))
    img[fine_mask] = np.where(fine_cb[fine_mask], 225.0, 35.0)
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def _rotate_u8_bilinear(img, angle_rad):
    rows, cols = img.shape
    cy = 0.5 * (rows - 1)
    cx = 0.5 * (cols - 1)
    co = np.cos(angle_rad)
    si = np.sin(angle_rad)
    yy, xx = np.mgrid[0:rows, 0:cols].astype(np.float64)
    dy = yy - cy
    dx = xx - cx
    sy = cy + (-dx * si + dy * co)
    sx = cx + (dx * co + dy * si)
    valid = (sy >= 0) & (sy < rows - 1) & (sx >= 0) & (sx < cols - 1)
    sy_c = np.clip(sy, 0, rows - 2)
    sx_c = np.clip(sx, 0, cols - 2)
    y0 = np.floor(sy_c).astype(np.intp)
    x0 = np.floor(sx_c).astype(np.intp)
    fy = sy_c - y0
    fx = sx_c - x0
    src = img.astype(np.float64)
    interp = (
        (src[y0, x0] * (1.0 - fx) + src[y0, x0 + 1] * fx) * (1.0 - fy)
        + (src[y0 + 1, x0] * (1.0 - fx) + src[y0 + 1, x0 + 1] * fx) * fy
    )
    out = np.full_like(src, 20.0)
    out[valid] = interp[valid]
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def test_fast_detect_basic_and_nms():
    sq = np.zeros((64, 64), dtype=np.uint8)
    sq[15:45, 15:45] = 200

    kps_nms, resp_nms = feature.fast_detect(sq, threshold=20, nonmax_suppression=True, n=9)
    kps_raw, resp_raw = feature.fast_detect(sq, threshold=20, nonmax_suppression=False, n=9)

    assert kps_nms.dtype == np.float64 and kps_nms.ndim == 2 and kps_nms.shape[1] == 2
    assert resp_nms.dtype == np.float64 and resp_nms.shape == (len(kps_nms),)
    assert len(kps_nms) == 4
    assert len(kps_raw) >= len(kps_nms)
    assert np.all(resp_nms >= 20.0)

    kps12, resp12 = feature.fast_detect(sq, threshold=20, nonmax_suppression=True, n=12)
    assert kps12.shape[1] == 2 and len(kps12) <= len(kps_nms)
    assert len(resp12) == len(kps12)


def test_fast_detect_dtypes_and_errors():
    img = _make_textured_image((80, 80))
    kps_u8, resp_u8 = feature.fast_detect(img, threshold=15, n=9)
    kps_f32, resp_f32 = feature.fast_detect(img.astype(np.float32), threshold=15, n=9)
    assert len(kps_u8) > 0 and len(kps_f32) == len(kps_u8)
    np.testing.assert_array_equal(kps_u8, kps_f32)
    assert np.all(resp_u8 >= 15.0)
    assert np.all(resp_f32 >= 15.0)

    with pytest.raises(ValueError):
        feature.fast_detect(img, threshold=-1.0)
    with pytest.raises(ValueError):
        feature.fast_detect(img, n=0)
    with pytest.raises(ValueError):
        feature.fast_detect(np.zeros((16, 16, 3), dtype=np.uint8))


@pytest.mark.parametrize("agast_type", ["agast_5_8", "agast_7_12d", "agast_7_12s", "oast_9_16"])
def test_agast_detect_types(agast_type):
    img = _make_textured_image((96, 96))
    kps, resp = feature.agast_detect(img, threshold=15, nonmax_suppression=True, type=agast_type)
    assert kps.dtype == np.float64 and kps.ndim == 2 and kps.shape[1] == 2
    assert resp.dtype == np.float64 and resp.shape == (len(kps),)
    assert len(kps) > 0

    if agast_type == "oast_9_16":
        fkps, fresp = feature.fast_detect(img, threshold=15, nonmax_suppression=True, n=9)
        np.testing.assert_array_equal(kps, fkps)
        np.testing.assert_array_equal(resp, fresp)


def test_agast_invalid_type():
    img = np.zeros((32, 32), dtype=np.uint8)
    with pytest.raises(ValueError):
        feature.agast_detect(img, type="invalid_type")


@pytest.mark.parametrize("diffusivity", ["pm_g1", "pm_g2", "weickert", "charbonnier"])
def test_akaze_diffusivities_and_shapes(diffusivity):
    img = _make_textured_image((192, 192))
    kps, scales, angles, responses, desc = feature.akaze_detect_and_compute(
        img, threshold=0.001, n_octaves=4, n_sublevels=4, diffusivity=diffusivity
    )
    n = len(kps)
    assert n >= 5
    assert kps.shape == (n, 2) and kps.dtype == np.float64
    assert scales.shape == (n,) and scales.dtype == np.float64
    assert angles.shape == (n,) and angles.dtype == np.float64
    assert responses.shape == (n,) and responses.dtype == np.float64
    assert desc.shape == (n, 61) and desc.dtype == np.uint8


def test_akaze_descriptor_options_and_constant():
    const = np.full((64, 64), 42, dtype=np.uint8)
    kps, scales, angles, responses, desc = feature.akaze_detect_and_compute(const)
    assert kps.shape == (0, 2)
    assert scales.shape == (0,)
    assert angles.shape == (0,)
    assert responses.shape == (0,)
    assert desc.shape == (0, 61) and desc.dtype == np.uint8

    img = _make_textured_image((128, 128))
    _, _, _, _, d256 = feature.akaze_detect_and_compute(
        img, descriptor_size=256, descriptor_channels=3
    )
    assert d256.shape[1] == 32 and d256.dtype == np.uint8

    _, _, _, _, d1ch = feature.akaze_detect_and_compute(
        img, descriptor_size=0, descriptor_channels=1
    )
    assert d1ch.shape[1] == 21 and d1ch.dtype == np.uint8


def test_akaze_rotation_repeatability_and_spatial_hamming_match():
    img1 = _make_textured_image((192, 192))
    angle = 0.35
    img2 = _rotate_u8_bilinear(img1, angle)

    kps1, _, _, _, desc1 = feature.akaze_detect_and_compute(img1, threshold=0.001)
    kps2, _, _, _, desc2 = feature.akaze_detect_and_compute(img2, threshold=0.001)
    assert len(kps1) >= 5 and len(kps2) >= 5

    idx, dist = spatial.knn_match(desc1, desc2, k=1, metric="hamming")
    assert idx.shape == (len(kps1), 1)
    assert dist.shape == (len(kps1), 1)

    cy = 0.5 * (img1.shape[0] - 1)
    cx = 0.5 * (img1.shape[1] - 1)
    co, si = np.cos(angle), np.sin(angle)
    y1 = kps1[:, 0] - cy
    x1 = kps1[:, 1] - cx
    pred = np.column_stack([cy + (x1 * si + y1 * co), cx + (x1 * co - y1 * si)])
    matched = kps2[idx[:, 0]]
    errs = np.linalg.norm(pred - matched, axis=1)
    assert int(np.sum(errs <= 4.0)) >= 3


def test_corner_fast_existing_regression():
    rng = np.random.default_rng(7)
    img = rng.integers(0, 256, size=(48, 57), dtype=np.uint8)
    resp = feature.corner_fast(img, n=12, threshold=0.15)
    assert resp.shape == img.shape and resp.dtype == np.float64
    assert np.all(resp >= 0.0)
    assert np.any(resp > 0.0)
