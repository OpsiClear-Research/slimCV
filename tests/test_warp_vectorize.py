"""Tests for Cycle 6 seam carving, MLS warping, Bezier contour vectorization, CDT, and polygon offsetting."""
import inspect
import numpy as np
import pytest
import slimcv


def _poly_signed_area(pts: np.ndarray) -> float:
    if len(pts) < 3:
        return 0.0
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _sample_bezier_contour(bezier_segs: np.ndarray, steps_per_seg: int = 24) -> np.ndarray:
    t = np.linspace(0.0, 1.0, steps_per_seg, endpoint=False)
    u = 1.0 - t
    b0 = (u ** 3)[:, None]
    b1 = (3.0 * (u ** 2) * t)[:, None]
    b2 = (3.0 * u * (t ** 2))[:, None]
    b3 = (t ** 3)[:, None]
    chunks = []
    for seg in bezier_segs:
        pts = b0 * seg[0] + b1 * seg[1] + b2 * seg[2] + b3 * seg[3]
        chunks.append(pts)
    return np.vstack(chunks)


def _rasterize_polygon(pts: np.ndarray, h: int, w: int) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    inside = np.zeros((h, w), dtype=bool)
    n = len(pts)
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        cond = (y0 > yy) != (y1 > yy)
        x_int = (x1 - x0) * (yy - y0) / (y1 - y0 + 1e-30) + x0
        inside ^= cond & (xx < x_int)
    return inside


def test_signatures_and_exports():
    for name in ("seam_carve", "warp_mls", "trace_contours_bezier"):
        assert hasattr(slimcv.transform, name)
        sig = inspect.signature(getattr(slimcv.transform, name))
        assert len(sig.parameters) >= 3

    for name in ("constrained_delaunay", "offset_polygon"):
        assert hasattr(slimcv.spatial, name)
        sig = inspect.signature(getattr(slimcv.spatial, name))
        assert len(sig.parameters) >= 2


@pytest.mark.parametrize("dtype", [np.uint8, np.float64])
@pytest.mark.parametrize("energy_mode", ["forward", "backward"])
def test_seam_carve_shrink_remove_and_protect(dtype, energy_mode):
    h, w = 28, 36
    bg = 20 if dtype == np.uint8 else 0.1
    prot_val = 210 if dtype == np.uint8 else 0.8
    rem_val = 250 if dtype == np.uint8 else 0.98

    img = np.full((h, w, 3), bg, dtype=dtype)
    protect_mask = np.zeros((h, w), dtype=bool)
    remove_mask = np.zeros((h, w), dtype=bool)

    img[:, 5:9, :] = prot_val
    protect_mask[:, 5:9] = True

    img[:, 20:25, :] = rem_val
    remove_mask[:, 20:25] = True

    out = slimcv.transform.seam_carve(
        img,
        h,
        w - 5,
        energy_mode=energy_mode,
        protect_mask=protect_mask,
        remove_mask=remove_mask,
    )
    assert out.shape == (h, w - 5, 3)
    assert out.dtype == img.dtype
    # Protected region intact
    np.testing.assert_allclose(out[:, 5:9, :], prot_val)
    # Removed region gone
    assert np.max(out) < (230 if dtype == np.uint8 else 0.9)


def test_seam_carve_enlarge_multi_seam_and_2d():
    h, w = 24, 28
    img = np.full((h, w), 0.1, dtype=np.float64)
    # High-energy textured vertical bar of width 4 at cols 12..16
    for r in range(h):
        for c in range(12, 16):
            img[r, c] = 0.75 + 0.06 * (c - 12) + 0.02 * (r % 2)

    out = slimcv.transform.seam_carve(img, h + 6, w + 12, energy_mode="forward")
    assert out.shape == (h + 6, w + 12)
    assert out.dtype == np.float64

    # High-energy foreground bar remains 4 columns wide (seams spread in low-energy background)
    bar_cols = np.sum(out[h // 2, :] > 0.7)
    assert bar_cols == 4

    # >2x width enlargement preserves constant image cleanly
    const_u8 = np.full((12, 10), 123, dtype=np.uint8)
    big_u8 = slimcv.transform.seam_carve(const_u8, 12, 27, energy_mode="backward")
    assert big_u8.shape == (12, 27)
    assert big_u8.dtype == np.uint8
    np.testing.assert_array_equal(big_u8, 123)


@pytest.mark.parametrize("mode", ["rigid", "similarity", "affine"])
def test_warp_mls_exact_handles_and_modes(mode):
    h, w = 64, 64
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    img = xx * 1.2 + yy * 2.1

    # Rigid/similarity/affine handles
    src_pts = np.array([[16.0, 16.0], [48.0, 16.0], [48.0, 48.0], [16.0, 48.0]], dtype=np.float64)
    theta = np.deg2rad(25.0)
    c, s = np.cos(theta), np.sin(theta)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    scale = 1.15 if mode != "rigid" else 1.0
    dst_pts = (src_pts - 32.0) @ (scale * rot.T) + np.array([34.0, 30.0])

    warped = slimcv.transform.warp_mls(img, src_pts, dst_pts, mode=mode, alpha=1.0, grid_step=4)
    assert warped.shape == img.shape
    assert warped.dtype == np.float64

    for sp, dp in zip(src_pts, dst_pts):
        x0, y0 = int(np.floor(dp[0])), int(np.floor(dp[1]))
        fx, fy = dp[0] - x0, dp[1] - y0
        val = (
            (1.0 - fy) * ((1.0 - fx) * warped[y0, x0] + fx * warped[y0, x0 + 1])
            + fy * ((1.0 - fx) * warped[y0 + 1, x0] + fx * warped[y0 + 1, x0 + 1])
        )
        expected = sp[0] * 1.2 + sp[1] * 2.1
        assert val == pytest.approx(expected, abs=1e-7)

    # Local nonlinear handle alignment on uint8 RGB with grid_step=1
    rgb = np.zeros((48, 48, 3), dtype=np.uint8)
    rgb[12, 14] = [250, 120, 40]
    p_src = np.array([[0, 0], [47, 0], [47, 47], [0, 47], [14, 12]], dtype=np.float64)
    p_dst = np.array([[0, 0], [47, 0], [47, 47], [0, 47], [24, 28]], dtype=np.float64)
    out_rgb = slimcv.transform.warp_mls(rgb, p_src, p_dst, mode="rigid", alpha=1.0, grid_step=1)
    assert out_rgb.dtype == np.uint8 and out_rgb.shape == rgb.shape
    np.testing.assert_array_equal(out_rgb[28, 24], [250, 120, 40])


def test_trace_contours_bezier_reconstruction_and_turdsize():
    h, w = 80, 80
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    mask = ((xx - 40.0) ** 2 + (yy - 40.0) ** 2) <= (22.0 ** 2)
    # Add 1-pixel speckle that should be removed by turdsize=2
    mask[3, 3] = True

    contours = slimcv.transform.trace_contours_bezier(mask, turdsize=2, alphamax=1.0, opttolerance=0.2)
    assert isinstance(contours, list) and len(contours) == 1
    c = contours[0]
    assert c.dtype == np.float64 and c.ndim == 3 and c.shape[1:] == (4, 2)
    assert c.shape[0] >= 4

    # Closed-loop invariant: P3[i] == P0[(i + 1) % N]
    np.testing.assert_allclose(c[:, 3, :], np.roll(c[:, 0, :], -1, axis=0), atol=1e-12)

    poly = _sample_bezier_contour(c, steps_per_seg=24)
    reconstructed = _rasterize_polygon(poly, h, w)
    inter = np.sum(mask & reconstructed)
    union = np.sum(mask | reconstructed)
    iou = float(inter) / float(union)
    assert iou >= 0.97

    area_rel_err = abs(abs(_poly_signed_area(poly)) - float(np.sum(mask))) / float(np.sum(mask))
    assert area_rel_err < 0.03

    # Rectangle yields exact 4-segment loop
    rect_mask = np.zeros((64, 64), dtype=bool)
    rect_mask[12:44, 16:48] = True
    rect_contours = slimcv.transform.trace_contours_bezier(rect_mask, turdsize=2, alphamax=1.0, opttolerance=0.2)
    assert len(rect_contours) == 1 and rect_contours[0].shape == (4, 4, 2)


def test_constrained_delaunay_nonconvex_and_edges():
    pts = np.array(
        [
            [0.0, 0.0],
            [4.0, 0.0],
            [4.0, 1.0],
            [1.0, 1.0],
            [1.0, 4.0],
            [0.0, 4.0],
            [0.4, 0.4],
            [3.5, 0.5],
            [0.5, 3.5],
        ],
        dtype=np.float64,
    )
    edges = np.array(
        [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 0], [2, 4], [6, 7], [6, 8]],
        dtype=np.int64,
    )

    tris = slimcv.spatial.constrained_delaunay(pts, edges=edges)
    assert tris.dtype == np.int64 and tris.ndim == 2 and tris.shape[1] == 3

    tri_edges = set()
    total_area = 0.0
    for i0, i1, i2 in tris:
        tri = pts[[i0, i1, i2]]
        area = _poly_signed_area(tri)
        assert area > 0.0
        total_area += area
        for a, b in ((i0, i1), (i1, i2), (i2, i0)):
            tri_edges.add((int(min(a, b)), int(max(a, b))))

    assert total_area == pytest.approx(11.5, abs=1e-10)
    for u, v in edges:
        assert (int(min(u, v)), int(max(u, v))) in tri_edges

    # Unconstrained call (edges=None) works cleanly
    tris_uncon = slimcv.spatial.constrained_delaunay(pts, edges=None)
    assert tris_uncon.dtype == np.int64 and tris_uncon.shape[1] == 3

    # Crossing constraints raise ValueError
    sq = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    crossing = np.array([[0, 2], [1, 3]], dtype=np.int64)
    with pytest.raises(ValueError):
        slimcv.spatial.constrained_delaunay(sq, edges=crossing)


def test_offset_polygon_inward_outward_collapse_and_split():
    sq = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]], dtype=np.float64)

    out_miter = slimcv.spatial.offset_polygon(sq, 2.0, join_type="miter", miter_limit=2.0)
    assert len(out_miter) == 1 and out_miter[0].dtype == np.float64
    assert abs(_poly_signed_area(out_miter[0])) == pytest.approx(196.0, abs=1e-8)

    out_bevel = slimcv.spatial.offset_polygon(sq, 2.0, join_type="bevel")
    assert len(out_bevel) == 1
    assert abs(_poly_signed_area(out_bevel[0])) == pytest.approx(188.0, abs=1e-8)

    out_round = slimcv.spatial.offset_polygon(sq, 2.0, join_type="round", arc_segments=16)
    assert len(out_round) == 1
    assert abs(_poly_signed_area(out_round[0])) == pytest.approx(180.0 + np.pi * 4.0, abs=0.05)

    in_sq = slimcv.spatial.offset_polygon(sq, -2.0, join_type="miter")
    assert len(in_sq) == 1
    assert abs(_poly_signed_area(in_sq[0])) == pytest.approx(36.0, abs=1e-8)

    # Past collapse -> empty list
    assert slimcv.spatial.offset_polygon(sq, -5.5) == []

    # Dumbbell splits into 2 simple rings on negative offset
    dumbbell = np.array(
        [
            [0.0, 0.0], [4.0, 0.0], [4.0, 1.5], [6.0, 1.5], [6.0, 0.0], [10.0, 0.0],
            [10.0, 4.0], [6.0, 4.0], [6.0, 2.5], [4.0, 2.5], [4.0, 4.0], [0.0, 4.0],
        ],
        dtype=np.float64,
    )
    split_rings = slimcv.spatial.offset_polygon(dumbbell, -0.6, join_type="miter")
    assert len(split_rings) == 2
    assert sum(abs(_poly_signed_area(r)) for r in split_rings) == pytest.approx(2.0 * 2.8 * 2.8, abs=1e-6)


def test_error_handling():
    img = np.zeros((16, 16), dtype=np.uint8)
    with pytest.raises(ValueError):
        slimcv.transform.seam_carve(img, 0, 16)
    with pytest.raises(ValueError):
        slimcv.transform.seam_carve(img, 16, 16, energy_mode="invalid")
    with pytest.raises(ValueError):
        slimcv.transform.warp_mls(img, np.zeros((2, 2)), np.zeros((3, 2)))
    with pytest.raises(ValueError):
        slimcv.transform.warp_mls(img, np.zeros((2, 2)), np.zeros((2, 2)), mode="bad")
    with pytest.raises(ValueError):
        slimcv.transform.trace_contours_bezier(np.zeros((2, 2, 3), dtype=bool))
    with pytest.raises(ValueError):
        slimcv.spatial.constrained_delaunay(np.zeros((2, 2), dtype=np.float64))
    with pytest.raises(ValueError):
        slimcv.spatial.offset_polygon(np.zeros((2, 2), dtype=np.float64), 1.0)
    with pytest.raises(ValueError):
        slimcv.spatial.offset_polygon(
            np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]), 1.0, join_type="bad"
        )
