"""Tests for LSD line segment detection, geometry detectors, and fiducial detectors in slimcv.feature."""

import numpy as np
import pytest
import slimcv.feature as feature


def _make_line_image(h: int, w: int, y1: float, x1: float, y2: float, x2: float) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    dy = y2 - y1
    dx = x2 - x1
    length = float(np.hypot(dy, dx))
    ny, nx = -dx / length, dy / length
    ty, tx = dy / length, dx / length
    d_perp = (yy - y1) * ny + (xx - x1) * nx
    d_along = (yy - y1) * ty + (xx - x1) * tx
    mask = (d_along >= 0.0) & (d_along <= length) & (np.abs(d_perp) < 15.0)
    img = np.full((h, w), 20.0, dtype=np.float64)
    alpha = np.clip(0.5 + d_perp, 0.0, 1.0)
    img[mask] = 20.0 + 210.0 * alpha[mask]
    return img


def test_detect_line_segments_uint8_and_float():
    h, w = 200, 220
    y1, x1, y2, x2 = 40.3, 35.7, 155.3, 180.7
    img = _make_line_image(h, w, y1, x1, y2, x2)

    segs, widths, precs, nfas = feature.detect_line_segments(
        img.astype(np.uint8), scale=1.0, sigma_scale=0.6, quant=2.0, ang_th=22.5, log_eps=0.0, density_th=0.7
    )
    assert segs.ndim == 2 and segs.shape[1] == 4
    assert segs.dtype == np.float64
    assert widths.shape == (len(segs),)
    assert precs.shape == (len(segs),)
    assert nfas.shape == (len(segs),)
    assert len(segs) >= 1

    lengths = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    best = segs[int(np.argmax(lengths))]
    assert lengths.max() > 130.0
    dy, dx = y2 - y1, x2 - x1
    L = float(np.hypot(dy, dx))
    d1 = abs((best[0] - y1) * dx - (best[1] - x1) * dy) / L
    d2 = abs((best[2] - y1) * dx - (best[3] - x1) * dy) / L
    assert d1 < 0.25 and d2 < 0.25
    assert np.all(nfas > 0.0)

    # [0, 1] float image with default parameters
    segs_f, _, _, _ = feature.detect_line_segments(img / 255.0)
    assert len(segs_f) >= 1


def test_hough_circles_gradient():
    h, w = 220, 240
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    gt = [(82.37, 94.62, 34.45), (148.18, 186.81, 22.30)]
    img = np.full((h, w), 25.0, dtype=np.float64)
    for cy, cx, r in gt:
        d = np.hypot(yy - cy, xx - cx)
        alpha = np.clip(r + 0.5 - d, 0.0, 1.0)
        img = np.maximum(img, 25.0 + 210.0 * alpha)

    circles, scores = feature.hough_circles_gradient(
        img.astype(np.uint8), dp=1.0, min_dist=25.0, param1=100.0, param2=0.85, min_radius=10, max_radius=0
    )
    assert circles.shape == (2, 3)
    assert circles.dtype == np.float64
    assert scores.shape == (2,)
    assert np.all(scores >= 0.85)
    for cy, cx, r in gt:
        dists = np.hypot(circles[:, 0] - cy, circles[:, 1] - cx)
        idx = int(np.argmin(dists))
        assert dists[idx] < 0.15
        assert abs(circles[idx, 2] - r) < 0.15


def test_detect_ellipses():
    h, w = 240, 260
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    cy, cx, a, b, angle = 118.4, 132.7, 50.0, 25.0, 0.55
    ca, sa = np.cos(angle), np.sin(angle)
    dy, dx = yy - cy, xx - cx
    u = ca * dx + sa * dy
    v = -sa * dx + ca * dy
    q = np.hypot(u / a, v / b)
    grad = np.maximum(1e-6, np.hypot(u / (a * a), v / (b * b)))
    alpha = np.clip(0.5 - (q - 1.0) / grad, 0.0, 1.0)
    img = (20.0 + 215.0 * alpha) / 255.0

    ellipses, scores = feature.detect_ellipses(img, edge_threshold=30.0, min_major_axis=8.0, score_threshold=0.6)
    assert ellipses.ndim == 2 and ellipses.shape[1] == 5
    assert len(ellipses) >= 1
    assert scores[0] >= 0.8
    assert np.hypot(ellipses[0, 0] - cy, ellipses[0, 1] - cx) < 0.25
    assert abs(ellipses[0, 2] - a) < 0.3
    assert abs(ellipses[0, 3] - b) < 0.3


def test_corner_subpix_iter():
    h, w = 128, 128
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    ty, tx = 61.37, 74.68
    img = 0.5 + 0.4 * np.tanh(1.2 * (yy - ty)) * np.tanh(1.2 * (xx - tx))
    init = np.array([[ty + 1.5, tx - 1.4], [ty - 1.1, tx + 1.6]], dtype=np.float64)
    refined = feature.corner_subpix_iter(img, init, win_size=(5, 5), zero_zone=(-1, -1), max_iters=30, eps=1e-4)
    assert refined.shape == (2, 2)
    assert refined.dtype == np.float64
    errs = np.hypot(refined[:, 0] - ty, refined[:, 1] - tx)
    assert np.all(errs < 0.05)


def test_detect_chessboard_sb():
    h, w = 220, 260
    pat_cols, pat_rows = 5, 4  # 6x5 squares
    sq = 26.0
    theta = 0.1
    ct, st = np.cos(theta), np.sin(theta)
    ox, oy = 48.3, 42.7

    def board_to_img(u, v):
        lx = (u - 3.0) * sq
        ly = (v - 2.5) * sq
        px = lx * ct - ly * st + ox + 3.0 * sq
        py = lx * st + ly * ct + oy + 2.5 * sq
        wh = 1.0 + 0.0004 * lx - 0.0003 * ly
        return py / wh, px / wh

    img = np.full((h, w), 180.0, dtype=np.float64)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    acc = np.zeros_like(img)
    for sy in (-0.375, -0.125, 0.125, 0.375):
        for sx in (-0.375, -0.125, 0.125, 0.375):
            py_t = yy + sy
            px_t = xx + sx
            u = np.full_like(img, 3.0)
            v = np.full_like(img, 2.5)
            for _ in range(4):
                p_y, p_x = board_to_img(u, v)
                pu_y, pu_x = board_to_img(u + 0.01, v)
                pv_y, pv_x = board_to_img(u, v + 0.01)
                j00, j01 = (pu_x - p_x) * 100.0, (pv_x - p_x) * 100.0
                j10, j11 = (pu_y - p_y) * 100.0, (pv_y - p_y) * 100.0
                det = j00 * j11 - j01 * j10
                ex, ey = px_t - p_x, py_t - p_y
                u += (j11 * ex - j01 * ey) / det
                v += (j00 * ey - j10 * ex) / det
            inside = (u >= 0.0) & (u <= 6.0) & (v >= 0.0) & (v <= 5.0)
            parity = ((np.floor(u).astype(np.int32) + np.floor(v).astype(np.int32)) & 1) == 0
            acc += np.where(inside, np.where(parity, 25.0, 230.0), 180.0)
    img = acc / 16.0

    found, corners = feature.detect_chessboard_sb(img.astype(np.uint8), (pat_cols, pat_rows), normalize=True)
    assert found is True
    assert corners.shape == (pat_cols * pat_rows, 2)
    assert corners.dtype == np.float64
    for r in range(pat_rows):
        for c in range(pat_cols):
            gy, gx = board_to_img(float(c + 1), float(r + 1))
            idx = r * pat_cols + c
            assert np.hypot(corners[idx, 0] - gy, corners[idx, 1] - gx) < 0.05

    found_empty, corners_empty = feature.detect_chessboard_sb(np.zeros((80, 80), dtype=np.uint8), (5, 4))
    assert found_empty is False
    assert corners_empty.shape == (0, 2)


def _render_warped_marker(h: int, w: int, grid_bits: np.ndarray, dst_rc: np.ndarray) -> np.ndarray:
    grid_n = grid_bits.shape[0]
    x0, y0 = dst_rc[0, 1], dst_rc[0, 0]
    x1, y1 = dst_rc[1, 1], dst_rc[1, 0]
    x2, y2 = dst_rc[2, 1], dst_rc[2, 0]
    x3, y3 = dst_rc[3, 1], dst_rc[3, 0]
    dx1, dx2, dx3 = x1 - x2, x3 - x2, x0 - x1 + x2 - x3
    dy1, dy2, dy3 = y1 - y2, y3 - y2, y0 - y1 + y2 - y3
    det = dx1 * dy2 - dx2 * dy1
    g = (dx3 * dy2 - dx2 * dy3) / det
    hh = (dx1 * dy3 - dx3 * dy1) / det
    H = np.array([
        [x1 - x0 + g * x1, x3 - x0 + hh * x3, x0],
        [y1 - y0 + g * y1, y3 - y0 + hh * y3, y0],
        [g, hh, 1.0],
    ])
    H_inv = np.linalg.inv(H)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    acc = np.zeros((h, w), dtype=np.float64)
    for sy in (-0.33, 0.0, 0.33):
        for sx in (-0.33, 0.0, 0.33):
            py, px = yy + sy, xx + sx
            denom = H_inv[2, 0] * px + H_inv[2, 1] * py + H_inv[2, 2]
            u = (H_inv[0, 0] * px + H_inv[0, 1] * py + H_inv[0, 2]) / denom
            v = (H_inv[1, 0] * px + H_inv[1, 1] * py + H_inv[1, 2]) / denom
            inside = (u >= 0.0) & (u < 1.0) & (v >= 0.0) & (v < 1.0)
            gc = np.clip(np.floor(u * grid_n).astype(np.int32), 0, grid_n - 1)
            gr = np.clip(np.floor(v * grid_n).astype(np.int32), 0, grid_n - 1)
            vals = np.where(grid_bits[gr, gc] > 0, 240.0, 15.0)
            acc += np.where(inside, vals, 240.0)
    return acc / 9.0


@pytest.mark.parametrize("family,code,inner_n,xy,expected_id", [
    ("tag16h5", 0x00000000000031b6, 4,
     [(1, 1), (2, 1), (3, 1), (2, 2), (4, 1), (4, 2), (4, 3), (3, 2),
      (4, 4), (3, 4), (2, 4), (3, 3), (1, 4), (1, 3), (1, 2), (2, 3)], 1),
    ("tag25h9", 0x00000000016ce32c, 5,
     [(1, 1), (2, 1), (3, 1), (4, 1), (2, 2), (3, 2),
      (5, 1), (5, 2), (5, 3), (5, 4), (4, 2), (4, 3),
      (5, 5), (4, 5), (3, 5), (2, 5), (4, 4), (3, 4),
      (1, 5), (1, 4), (1, 3), (1, 2), (2, 4), (2, 3), (3, 3)], 2),
    ("tag36h11", 0x0000000e17b470e9, 6,
     [(1, 1), (2, 1), (3, 1), (4, 1), (5, 1), (2, 2), (3, 2), (4, 2), (3, 3),
      (6, 1), (6, 2), (6, 3), (6, 4), (6, 5), (5, 2), (5, 3), (5, 4), (4, 3),
      (6, 6), (5, 6), (4, 6), (3, 6), (2, 6), (5, 5), (4, 5), (3, 5), (4, 4),
      (1, 6), (1, 5), (1, 4), (1, 3), (1, 2), (2, 5), (2, 4), (2, 3), (3, 4)], 3),
])
def test_detect_apriltag(family, code, inner_n, xy, expected_id):
    g = inner_n + 2
    grid = np.zeros((g, g), dtype=np.uint8)
    nbits = inner_n * inner_n
    for i, (bx, by) in enumerate(xy):
        grid[by, bx] = (code >> (nbits - 1 - i)) & 1
    dst = np.array([[42.0, 178.0], [168.0, 185.0], [174.0, 52.0], [48.0, 44.0]], dtype=np.float64)
    img = _render_warped_marker(220, 240, grid, dst)
    ids, corners = feature.detect_apriltag(img.astype(np.uint8), family=family)
    assert ids.dtype == np.int32
    assert list(ids) == [expected_id]
    assert corners.shape == (1, 4, 2)
    assert np.all(np.hypot(corners[0, :, 0] - dst[:, 0], corners[0, :, 1] - dst[:, 1]) < 0.45)


@pytest.mark.parametrize("dictionary,code,inner_n,expected_id", [
    ("dict_4x4_50", 0x000000549e, 4, 4),
    ("dict_5x5_50", 0x0001af0edd, 5, 2),
    ("dict_6x6_50", 0x00efba3891, 6, 1),
])
def test_detect_aruco(dictionary, code, inner_n, expected_id):
    g = inner_n + 2
    grid = np.zeros((g, g), dtype=np.uint8)
    nbits = inner_n * inner_n
    for r in range(inner_n):
        for c in range(inner_n):
            grid[r + 1, c + 1] = (code >> (nbits - 1 - (r * inner_n + c))) & 1
    dst = np.array([[172.0, 182.0], [165.0, 48.0], [42.0, 56.0], [46.0, 174.0]], dtype=np.float64)
    img = _render_warped_marker(220, 240, grid, dst)
    ids, corners = feature.detect_aruco(img / 255.0, dictionary=dictionary)
    assert ids.dtype == np.int32
    assert list(ids) == [expected_id]
    assert corners.shape == (1, 4, 2)
    assert np.all(np.hypot(corners[0, :, 0] - dst[:, 0], corners[0, :, 1] - dst[:, 1]) < 0.45)


def test_invalid_fiducial_options():
    img = np.zeros((32, 32), dtype=np.uint8)
    with pytest.raises(ValueError):
        feature.detect_apriltag(img, family="tag_unknown")
    with pytest.raises(ValueError):
        feature.detect_aruco(img, dictionary="dict_unknown")
