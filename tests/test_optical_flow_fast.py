"""Tests for fast optical flow APIs: optical_flow_pyrlk and optical_flow_dis."""
import numpy as np
import pytest

import slimcv.registration as reg


def _eval_texture(x, y, scale=1.0):
    v = (
        0.35 * np.sin(0.18 * x) * np.cos(0.16 * y)
        + 0.25 * np.cos(0.31 * x + 0.23 * y)
        + 0.20 * np.sin(0.43 * x - 0.29 * y)
        + 0.20 * np.cos(0.11 * x * 1.1) * np.sin(0.13 * y)
        + 1.0
    )
    return 0.5 * v * scale


def _make_shift_pair(h=128, w=128, dx=3.25, dy=-2.4, scale=255.0, offset=0.0):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    prev = _eval_texture(xx, yy, scale)
    nxt = _eval_texture(xx - dx, yy - dy, scale) + offset
    return prev, nxt


def _make_rotation_pair(h=128, w=128, theta=0.025, scale=255.0):
    cx, cy = w * 0.5, h * 0.5
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    prev = _eval_texture(xx, yy, scale)
    ct, st = np.cos(theta), np.sin(theta)
    rx = xx - cx
    ry = yy - cy
    sx = ct * rx + st * ry + cx
    sy = -st * rx + ct * ry + cy
    nxt = _eval_texture(sx, sy, scale)
    return prev, nxt


@pytest.mark.parametrize("pts_dtype", [np.float32, np.float64])
@pytest.mark.parametrize("img_dtype", [np.uint8, np.float32])
def test_pyrlk_shift(pts_dtype, img_dtype):
    dx, dy = 3.25, -2.4
    scale = 255.0 if img_dtype == np.uint8 else 1.0
    prev_f, next_f = _make_shift_pair(128, 128, dx=dx, dy=dy, scale=scale)
    prev = np.clip(np.rint(prev_f), 0, 255).astype(np.uint8) if img_dtype == np.uint8 else prev_f.astype(np.float32)
    nxt = np.clip(np.rint(next_f), 0, 255).astype(np.uint8) if img_dtype == np.uint8 else next_f.astype(np.float32)

    ys, xs = np.mgrid[28:101:18, 28:101:18]
    pts = np.stack([xs.ravel(), ys.ravel()], axis=1).astype(pts_dtype)

    next_pts, status, err = reg.optical_flow_pyrlk(
        prev, nxt, pts, win_size=(21, 21), max_level=3, max_iters=30, eps=0.005
    )
    assert next_pts.shape == pts.shape
    assert next_pts.dtype == np.dtype(pts_dtype)
    assert status.shape == (len(pts),)
    assert status.dtype == np.bool_
    assert err.shape == (len(pts),)
    assert err.dtype == np.dtype(pts_dtype)
    assert np.all(status)

    expected = pts + np.array([dx, dy], dtype=pts_dtype)
    dist = np.hypot(next_pts[:, 0] - expected[:, 0], next_pts[:, 1] - expected[:, 1])
    assert np.max(dist) < 0.06


def test_pyrlk_rgb_and_rotation():
    theta = 0.02
    prev_f, next_f = _make_rotation_pair(128, 128, theta=theta, scale=1.0)
    prev_rgb = np.stack([prev_f, prev_f, prev_f], axis=-1).astype(np.float32)
    next_rgb = np.stack([next_f, next_f, next_f], axis=-1).astype(np.float32)

    ys, xs = np.mgrid[32:97:16, 32:97:16]
    pts = np.stack([xs.ravel(), ys.ravel()], axis=1).astype(np.float64)
    next_pts, status, err = reg.optical_flow_pyrlk(
        prev_rgb, next_rgb, pts, win_size=(15, 15), max_level=3, eps=0.005
    )
    assert np.all(status)
    assert np.all(np.isfinite(err))

    cx, cy = 64.0, 64.0
    ct, st = np.cos(theta), np.sin(theta)
    rx = pts[:, 0] - cx
    ry = pts[:, 1] - cy
    exp_x = ct * rx - st * ry + cx
    exp_y = st * rx + ct * ry + cy
    mean_dist = np.mean(np.hypot(next_pts[:, 0] - exp_x, next_pts[:, 1] - exp_y))
    assert mean_dist < 0.05


def test_pyrlk_initial_guess_empty_and_gating():
    dx, dy = 7.5, -5.5
    prev_f, next_f = _make_shift_pair(96, 96, dx=dx, dy=dy, scale=1.0)
    prev = prev_f.astype(np.float32)
    nxt = next_f.astype(np.float32)
    prev[:26, :26] = 0.5
    nxt[:26, :26] = 0.5

    # Empty points
    ep, es, ee = reg.optical_flow_pyrlk(prev, nxt, np.zeros((0, 2), dtype=np.float32))
    assert ep.shape == (0, 2) and es.shape == (0,) and ee.shape == (0,)

    # Initial guess + flat patch rejection
    pts = np.array([[48.0, 48.0], [12.0, 12.0]], dtype=np.float64)
    guess = np.array([[48.0 + dx - 1.0, 48.0 + dy + 0.8], [12.0, 12.0]], dtype=np.float64)
    out, st, _ = reg.optical_flow_pyrlk(
        prev, nxt, pts, guess, win_size=(15, 15), max_level=0, eps=0.002, min_eig_threshold=1e-4
    )
    assert st[0] and not st[1]
    assert np.hypot(out[0, 0] - (48.0 + dx), out[0, 1] - (48.0 + dy)) < 0.05

    # Forward-backward occlusion rejection
    nxt_occ = nxt.copy()
    nxt_occ[34:52, 48:66] = 0.2
    _, st_fb, _ = reg.optical_flow_pyrlk(
        prev, nxt_occ, np.array([[48.0, 48.0]], dtype=np.float64),
        win_size=(15, 15), max_level=2, fb_threshold=0.5,
    )
    assert not st_fb[0]


@pytest.mark.parametrize("preset", ["ultrafast", "fast", "medium"])
def test_dis_shift_presets(preset):
    dx, dy = 2.35, -1.75
    prev_f, next_f = _make_shift_pair(128, 128, dx=dx, dy=dy, scale=255.0)
    prev = np.clip(np.rint(prev_f), 0, 255).astype(np.uint8)
    nxt = np.clip(np.rint(next_f), 0, 255).astype(np.uint8)

    flow = reg.optical_flow_dis(prev, nxt, preset=preset)
    assert flow.shape == (2, 128, 128)
    assert flow.dtype == np.float32
    assert np.all(np.isfinite(flow))

    # flow[0] = v (dy), flow[1] = u (dx)
    v_est = flow[0, 16:-16, 16:-16]
    u_est = flow[1, 16:-16, 16:-16]
    epe = np.mean(np.hypot(u_est - dx, v_est - dy))
    assert epe < 0.25


def test_dis_brightness_offset():
    dx, dy = 2.35, -1.75
    prev_f, next_f = _make_shift_pair(128, 128, dx=dx, dy=dy, scale=255.0, offset=20.0)
    flow = reg.optical_flow_dis(prev_f.astype(np.float32), next_f.astype(np.float32), preset="fast", delta=0.0)
    epe = np.mean(np.hypot(flow[1, 16:-16, 16:-16] - dx, flow[0, 16:-16, 16:-16] - dy))
    assert epe < 0.15


def test_dis_rotation_and_normalized_float():
    theta = 0.025
    prev_f, next_f = _make_rotation_pair(128, 128, theta=theta, scale=1.0)
    flow = reg.optical_flow_dis(prev_f.astype(np.float32), next_f.astype(np.float32), preset="fast")
    assert flow.shape == (2, 128, 128)

    yy, xx = np.mgrid[20:108, 20:108].astype(np.float64)
    cx, cy = 64.0, 64.0
    ct, st = np.cos(theta), np.sin(theta)
    u_true = (ct * (xx - cx) - st * (yy - cy) + cx) - xx
    v_true = (st * (xx - cx) + ct * (yy - cy) + cy) - yy
    epe = np.mean(np.hypot(flow[1, 20:108, 20:108] - u_true, flow[0, 20:108, 20:108] - v_true))
    assert epe < 0.25


def test_validation_errors():
    a = np.zeros((32, 32), dtype=np.float32)
    b = np.zeros((32, 32), dtype=np.float32)
    pts = np.zeros((4, 2), dtype=np.float32)

    with pytest.raises(TypeError):
        reg.optical_flow_pyrlk(a, b, pts, None, (21, 21))
    with pytest.raises(TypeError):
        reg.optical_flow_dis(a, b, "fast")
    with pytest.raises(ValueError):
        reg.optical_flow_dis(a, b, preset="invalid")
    with pytest.raises(ValueError):
        reg.optical_flow_pyrlk(a, b[:-1], pts)
    with pytest.raises(ValueError):
        reg.optical_flow_pyrlk(a, b, pts, win_size=(0, 5))
    a_nan = a.copy()
    a_nan[0, 0] = np.nan
    with pytest.raises(ValueError):
        reg.optical_flow_dis(a_nan, b)
