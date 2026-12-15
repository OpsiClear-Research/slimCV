import inspect
import numpy as np
import pytest

import slimcv as xx


def _poly_signed_area(pts: np.ndarray) -> float:
    if len(pts) < 3:
        return 0.0
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def test_signatures_and_exports():
    for name in ("min_area_rect", "min_enclosing_circle", "clip_polygon_convex", "polygon_boolean"):
        assert hasattr(xx.spatial, name)
    assert hasattr(xx.morphology, "prune_skeleton_spurs")

    sig_mar = inspect.signature(xx.spatial.min_area_rect)
    assert list(sig_mar.parameters.keys()) == ["points"]

    sig_mec = inspect.signature(xx.spatial.min_enclosing_circle)
    assert list(sig_mec.parameters.keys()) == ["points"]

    sig_clip = inspect.signature(xx.spatial.clip_polygon_convex)
    assert list(sig_clip.parameters.keys()) == ["subject", "clip_polygon"]

    sig_bool = inspect.signature(xx.spatial.polygon_boolean)
    assert list(sig_bool.parameters.keys()) == ["poly_a", "poly_b", "op"]
    assert sig_bool.parameters["op"].default == "intersection"

    sig_prune = inspect.signature(xx.morphology.prune_skeleton_spurs)
    assert list(sig_prune.parameters.keys()) == ["skeleton", "min_length", "preserve_cycles"]
    assert sig_prune.parameters["min_length"].default == 5
    assert sig_prune.parameters["preserve_cycles"].default is True


def test_min_area_rect_rotated_and_degenerate():
    # Single point
    cx, cy, w, h, ang, corners = xx.spatial.min_area_rect(np.array([[2.5, -1.5]]))
    assert (cx, cy, w, h, ang) == pytest.approx((2.5, -1.5, 0.0, 0.0, 0.0))
    assert corners.shape == (4, 2) and corners.dtype == np.float64
    np.testing.assert_allclose(corners, np.tile([2.5, -1.5], (4, 1)))

    # Collinear points
    t = np.linspace(0.0, 1.0, 7)
    col_pts = np.column_stack([1.0 + 3.0 * t, -2.0 + 4.0 * t])
    cx, cy, w, h, _, corners = xx.spatial.min_area_rect(col_pts)
    assert w == pytest.approx(0.0, abs=1e-12)
    assert h == pytest.approx(5.0, abs=1e-12)
    assert (cx, cy) == pytest.approx((2.5, 0.0), abs=1e-12)

    # Rotated rectangle + interior random points
    rng = np.random.default_rng(77)
    theta = 0.78
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    box = np.array([[-2.0, -5.0], [2.0, -5.0], [2.0, 5.0], [-2.0, 5.0]])
    interior = rng.uniform([-2.0, -5.0], [2.0, 5.0], size=(60, 2))
    pts = (np.vstack([box, interior]) @ rot.T) + np.array([15.0, -8.0])

    cx, cy, w, h, ang, corners = xx.spatial.min_area_rect(pts)
    assert (cx, cy) == pytest.approx((15.0, -8.0), abs=1e-10)
    assert w == pytest.approx(4.0, abs=1e-10)
    assert h == pytest.approx(10.0, abs=1e-10)
    assert w <= h + 1e-12
    assert _poly_signed_area(corners) == pytest.approx(40.0, abs=1e-10)

    # All points contained in returned rectangle
    u = np.array([np.cos(ang), np.sin(ang)])
    v = np.array([-np.sin(ang), np.cos(ang)])
    rel = pts - np.array([cx, cy])
    assert np.all(np.abs(rel @ u) <= 0.5 * w + 1e-11)
    assert np.all(np.abs(rel @ v) <= 0.5 * h + 1e-11)

    with pytest.raises(ValueError):
        xx.spatial.min_area_rect(np.zeros((0, 2)))
    with pytest.raises(ValueError):
        xx.spatial.min_area_rect(np.array([[1.0, np.nan]]))


def test_min_enclosing_circle_welzl_optimality():
    rng = np.random.default_rng(1234)
    pts = rng.normal(loc=[300.0, -150.0], scale=25.0, size=(35, 2))
    cx, cy, r = xx.spatial.min_enclosing_circle(pts)

    dists = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
    assert np.all(dists <= r + 1e-11)

    # Verify optimality against brute-force 2-point & 3-point circles
    best_r = np.inf
    n = len(pts)
    for i in range(n):
        for j in range(i + 1, n):
            mc = 0.5 * (pts[i] + pts[j])
            mr = 0.5 * float(np.hypot(*(pts[i] - pts[j])))
            if np.all(np.hypot(pts[:, 0] - mc[0], pts[:, 1] - mc[1]) <= mr + 1e-11):
                best_r = min(best_r, mr)
            for k in range(j + 1, n):
                a, b, c = pts[i], pts[j], pts[k]
                bx, by = b - a
                cx_, cy_ = c - a
                d = 2.0 * (bx * cy_ - by * cx_)
                if abs(d) > 1e-10:
                    ux = (cy_ * (bx * bx + by * by) - by * (cx_ * cx_ + cy_ * cy_)) / d
                    uy = (bx * (cx_ * cx_ + cy_ * cy_) - cx_ * (bx * bx + by * by)) / d
                    ccx, ccy = a[0] + ux, a[1] + uy
                    cr = float(np.hypot(ux, uy))
                    if np.all(np.hypot(pts[:, 0] - ccx, pts[:, 1] - ccy) <= cr + 1e-11):
                        best_r = min(best_r, cr)
    assert r == pytest.approx(best_r, abs=1e-10)

    # Single point & obtuse triangle
    assert xx.spatial.min_enclosing_circle(np.array([[1.0, 2.0]])) == pytest.approx((1.0, 2.0, 0.0))
    obt = np.array([[0.0, 0.0], [10.0, 0.0], [5.0, 0.2]])
    assert xx.spatial.min_enclosing_circle(obt) == pytest.approx((5.0, 0.0, 5.0), abs=1e-11)

    with pytest.raises(ValueError):
        xx.spatial.min_enclosing_circle(np.zeros((0, 2)))


def test_clip_polygon_convex_and_degeneracies():
    # Concave dart subject clipped against CW vs CCW square
    subj = np.array([[0.0, 1.0], [3.0, 0.0], [1.5, 1.0], [3.0, 2.0]])
    clip_ccw = np.array([[0.5, 0.0], [2.5, 0.0], [2.5, 2.0], [0.5, 2.0]])
    clip_cw = clip_ccw[::-1].copy()

    res_ccw = xx.spatial.clip_polygon_convex(subj, clip_ccw)
    res_cw = xx.spatial.clip_polygon_convex(subj, clip_cw)
    assert res_ccw.dtype == np.float64 and res_ccw.ndim == 2 and res_ccw.shape[1] == 2
    assert abs(_poly_signed_area(res_ccw)) == pytest.approx(abs(_poly_signed_area(res_cw)), abs=1e-11)
    assert abs(_poly_signed_area(res_ccw)) > 0.0

    # Disjoint -> (0, 2)
    disjoint_clip = clip_ccw + np.array([10.0, 0.0])
    empty_res = xx.spatial.clip_polygon_convex(subj, disjoint_clip)
    assert empty_res.shape == (0, 2) and empty_res.dtype == np.float64

    # Non-convex clip polygon raises ValueError
    non_convex = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [1.0, 1.0], [1.0, 2.0], [0.0, 2.0]])
    with pytest.raises(ValueError):
        xx.spatial.clip_polygon_convex(subj, non_convex)


def test_polygon_boolean_ops_and_shared_edges():
    poly_a = np.array([[0.0, 0.0], [3.0, 0.0], [3.0, 1.0], [1.0, 1.0], [1.0, 3.0], [0.0, 3.0]])  # area 5
    poly_b = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]])  # area 4

    inter = xx.spatial.polygon_boolean(poly_a, poly_b, op="intersection")
    union = xx.spatial.polygon_boolean(poly_a, poly_b, op="union")
    diff = xx.spatial.polygon_boolean(poly_a, poly_b, op="difference")
    xor_res = xx.spatial.polygon_boolean(poly_a, poly_b, op="xor")

    assert isinstance(inter, list) and all(r.dtype == np.float64 and r.ndim == 2 and r.shape[1] == 2 for r in inter)
    assert sum(abs(_poly_signed_area(r)) for r in inter) == pytest.approx(3.0, abs=1e-10)
    assert sum(abs(_poly_signed_area(r)) for r in union) == pytest.approx(6.0, abs=1e-10)
    assert len(diff) == 2 and sum(abs(_poly_signed_area(r)) for r in diff) == pytest.approx(2.0, abs=1e-10)
    assert sum(abs(_poly_signed_area(r)) for r in xor_res) == pytest.approx(3.0, abs=1e-10)

    # Disjoint polygons
    sq_a = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    sq_b = sq_a + np.array([5.0, 0.0])
    assert xx.spatial.polygon_boolean(sq_a, sq_b, "intersection") == []
    assert len(xx.spatial.polygon_boolean(sq_a, sq_b, "union")) == 2
    assert len(xx.spatial.polygon_boolean(sq_a, sq_b, "difference")) == 1
    assert len(xx.spatial.polygon_boolean(sq_a, sq_b, "xor")) == 2

    # Adjacent polygons sharing an edge
    sq_adj = sq_a + np.array([1.0, 0.0])
    assert xx.spatial.polygon_boolean(sq_a, sq_adj, "intersection") == []
    adj_u = xx.spatial.polygon_boolean(sq_a, sq_adj, "union")
    assert len(adj_u) == 1 and abs(_poly_signed_area(adj_u[0])) == pytest.approx(2.0, abs=1e-10)

    with pytest.raises(ValueError):
        xx.spatial.polygon_boolean(sq_a, sq_b, op="invalid")


def test_prune_skeleton_spurs_and_cycles():
    skel = np.zeros((13, 18), dtype=bool)
    # Closed 5x5 cycle (rows 2..6, cols 2..6, perimeter = 16)
    skel[2, 2:7] = True
    skel[6, 2:7] = True
    skel[2:7, 2] = True
    skel[2:7, 6] = True
    # Long branch (length 9 from cycle to col 15; length 6 past spur at col 9) + short spur (length 3)
    skel[4, 7:16] = True
    skel[5:8, 9] = True  # short spur of length 3 at (4, 9)

    pruned = xx.morphology.prune_skeleton_spurs(skel, min_length=5, preserve_cycles=True)
    assert pruned.dtype == np.bool_ and pruned.shape == skel.shape
    # Short spur removed, junction at (4, 9) and long branch kept, cycle kept
    assert not np.any(pruned[5:8, 9])
    assert np.all(pruned[4, 7:16])
    assert np.all(pruned[2, 2:7]) and np.all(pruned[6, 2:7])

    # Short stub directly attached to cycle wall is cleanly pruned down to the wall
    lollipop = np.zeros((9, 12), dtype=bool)
    lollipop[2, 2:7] = True
    lollipop[6, 2:7] = True
    lollipop[2:7, 2] = True
    lollipop[2:7, 6] = True
    lollipop[4, 7:10] = True  # length 3 from (4, 6)
    pruned_lolli = xx.morphology.prune_skeleton_spurs(lollipop, min_length=5, preserve_cycles=True)
    assert not np.any(pruned_lolli[4, 7:10])
    assert np.all(pruned_lolli[2:7, 6])

    # Standalone small cycle with preserve_cycles=True vs False
    ring = np.zeros((9, 9), dtype=bool)
    ring[2, 2:7] = True
    ring[6, 2:7] = True
    ring[2:7, 2] = True
    ring[2:7, 6] = True
    kept = xx.morphology.prune_skeleton_spurs(ring, min_length=20, preserve_cycles=True)
    np.testing.assert_array_equal(kept, ring)
    removed = xx.morphology.prune_skeleton_spurs(ring, min_length=20, preserve_cycles=False)
    assert not np.any(removed)

    with pytest.raises(ValueError):
        xx.morphology.prune_skeleton_spurs(skel, min_length=-1.0)
    with pytest.raises(ValueError):
        xx.morphology.prune_skeleton_spurs(np.zeros((2, 2, 2), dtype=bool))
