"""Tests for max-flow/min-cut (BK & Push-Relabel) and Eikonal (FMM & FSM) in slimcv.graph."""
import numpy as np
import pytest
import slimcv


def _cut_capacity(t_source, t_sink, edge_u, edge_v, cap_uv, cap_vu, source_mask):
    cut = float(np.sum(t_sink[source_mask]) + np.sum(t_source[~source_mask]))
    u_src = source_mask[edge_u]
    v_src = source_mask[edge_v]
    cut += float(np.sum(cap_uv[u_src & (~v_src)]))
    if cap_vu is not None:
        cut += float(np.sum(cap_vu[(~u_src) & v_src]))
    return cut


def test_maxflow_graph_analytical_clrs():
    t_source = np.array([16.0, 13.0, 0.0, 0.0])
    t_sink = np.array([0.0, 0.0, 20.0, 4.0])
    edge_u = np.array([0, 1, 0, 1, 2, 3], dtype=np.int64)
    edge_v = np.array([1, 0, 2, 3, 1, 2], dtype=np.int64)
    cap_uv = np.array([10.0, 4.0, 12.0, 14.0, 9.0, 7.0])

    flow_bk, mask_bk = slimcv.graph.maxflow_graph(
        4, t_source, t_sink, edge_u, edge_v, cap_uv, method="bk"
    )
    flow_pr, mask_pr = slimcv.graph.maxflow_graph(
        4, t_source, t_sink, edge_u, edge_v, cap_uv, method="push_relabel"
    )

    assert mask_bk.dtype == np.bool_ and mask_bk.shape == (4,)
    assert mask_pr.dtype == np.bool_ and mask_pr.shape == (4,)
    assert flow_bk == pytest.approx(23.0, abs=1e-9)
    assert flow_pr == pytest.approx(23.0, abs=1e-9)
    assert _cut_capacity(t_source, t_sink, edge_u, edge_v, cap_uv, None, mask_bk) == pytest.approx(23.0, abs=1e-9)
    assert _cut_capacity(t_source, t_sink, edge_u, edge_v, cap_uv, None, mask_pr) == pytest.approx(23.0, abs=1e-9)


@pytest.mark.parametrize("bidirectional", [False, True])
def test_maxflow_graph_bk_vs_push_relabel_random(bidirectional):
    rng = np.random.default_rng(1234 if bidirectional else 5678)
    for n in (5, 12, 25, 40):
        m = n * 4
        t_source = rng.uniform(0.0, 8.0, size=n) * (rng.random(n) < 0.45)
        t_sink = rng.uniform(0.0, 8.0, size=n) * (rng.random(n) < 0.45)
        edge_u = rng.integers(0, n, size=m, dtype=np.int64)
        edge_v = rng.integers(0, n, size=m, dtype=np.int64)
        cap_uv = rng.uniform(0.0, 5.0, size=m)
        cap_vu = rng.uniform(0.0, 5.0, size=m) if bidirectional else None

        flow_bk, mask_bk = slimcv.graph.maxflow_graph(
            n, t_source, t_sink, edge_u, edge_v, cap_uv, cap_vu, method="bk"
        )
        flow_pr, mask_pr = slimcv.graph.maxflow_graph(
            n, t_source, t_sink, edge_u, edge_v, cap_uv, cap_vu, method="push_relabel"
        )

        assert abs(flow_bk - flow_pr) < 1e-9
        assert _cut_capacity(t_source, t_sink, edge_u, edge_v, cap_uv, cap_vu, mask_bk) == pytest.approx(flow_bk, abs=1e-9)
        assert _cut_capacity(t_source, t_sink, edge_u, edge_v, cap_uv, cap_vu, mask_pr) == pytest.approx(flow_pr, abs=1e-9)


def test_maxflow_grid_segmentation_and_compact_edges():
    H, W = 10, 12
    src = np.full((H, W), 0.2, dtype=np.float64)
    snk = np.full((H, W), 4.0, dtype=np.float64)
    src[3:7, 4:8] = 4.0
    snk[3:7, 4:8] = 0.2

    right_full = np.ones((H, W), dtype=np.float64)
    down_full = np.ones((H, W), dtype=np.float64)
    d1_full = np.full((H, W), 0.5, dtype=np.float64)
    d2_full = np.full((H, W), 0.5, dtype=np.float64)

    flow_full, mask_full = slimcv.graph.maxflow_grid(
        src, snk, right_full, down_full, diag1_caps=d1_full, diag2_caps=d2_full
    )
    flow_cmp, mask_cmp = slimcv.graph.maxflow_grid(
        src, snk,
        right_full[:, :-1], down_full[:-1, :],
        diag1_caps=d1_full[:-1, :-1], diag2_caps=d2_full[:-1, 1:]
    )

    assert mask_full.dtype == np.bool_ and mask_full.shape == (H, W)
    assert flow_full == pytest.approx(flow_cmp, abs=1e-9)
    assert np.array_equal(mask_full, mask_cmp)

    expected = np.zeros((H, W), dtype=bool)
    expected[3:7, 4:8] = True
    assert np.array_equal(mask_full, expected)

    # Cross-check 4-connected grid against sparse push_relabel
    flow4, mask4 = slimcv.graph.maxflow_grid(src, snk, right_full, down_full)
    eu, ev, cap = [], [], []
    for r in range(H):
        for c in range(W):
            u = r * W + c
            if c + 1 < W:
                eu.append(u); ev.append(u + 1); cap.append(right_full[r, c])
            if r + 1 < H:
                eu.append(u); ev.append(u + W); cap.append(down_full[r, c])
    flow_sp, mask_sp = slimcv.graph.maxflow_graph(
        H * W, src.ravel(), snk.ravel(),
        np.array(eu, dtype=np.int64), np.array(ev, dtype=np.int64),
        np.array(cap, dtype=np.float64), np.array(cap, dtype=np.float64),
        method="push_relabel"
    )
    assert flow4 == pytest.approx(flow_sp, abs=1e-9)
    assert np.array_equal(mask4.ravel(), mask_sp)


def test_maxflow_validation():
    with pytest.raises(ValueError):
        slimcv.graph.maxflow_graph(2, [1.0, 0.0], [0.0, 1.0], [0], [1], [1.0], method="invalid")
    with pytest.raises(ValueError):
        slimcv.graph.maxflow_graph(2, [-1.0, 0.0], [0.0, 1.0], [0], [1], [1.0])


def test_eikonal_circle_distance_and_coordinates():
    H, W = 51, 51
    speed = np.ones((H, W), dtype=np.float64)
    seeds_mask = np.zeros((H, W), dtype=bool)
    seeds_mask[25, 25] = True

    t_fmm = slimcv.graph.fast_marching(speed, seeds_mask)
    t_fsm = slimcv.graph.fast_sweeping(speed, seeds_mask, tol=1e-12, max_iters=50)
    t_fmm_coord = slimcv.graph.fast_marching(speed, [(25, 25)])

    assert t_fmm.dtype == np.float64 and t_fmm.shape == (H, W)
    np.testing.assert_allclose(t_fmm, t_fsm, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(t_fmm, t_fmm_coord, rtol=1e-12, atol=1e-12)

    yy, xx = np.indices((H, W))
    exact = np.hypot(yy - 25.0, xx - 25.0)
    assert np.max(np.abs(t_fmm - exact)) < 1.1
    # Exact on coordinate axes
    np.testing.assert_allclose(t_fmm[25, 25:], np.arange(26, dtype=np.float64), atol=1e-12)
    np.testing.assert_allclose(t_fmm[25:, 25], np.arange(26, dtype=np.float64), atol=1e-12)


def test_eikonal_variable_speed_and_anisotropic():
    # 1D analytical variable speed F(x) = 1 + 0.5 * x => T(x) = 2 * ln(1 + 0.5 * x)
    N = 801
    dx = 0.005
    x = np.arange(N, dtype=np.float64) * dx
    speed_1d = 1.0 + 0.5 * x
    seeds_1d = np.zeros(N, dtype=bool)
    seeds_1d[0] = True

    t1_fmm = slimcv.graph.fast_marching(speed_1d, seeds_1d, spacing=(dx,))
    t1_fsm = slimcv.graph.fast_sweeping(speed_1d, seeds_1d, spacing=(dx,), tol=1e-12)
    exact_1d = 2.0 * np.log(1.0 + 0.5 * x)
    np.testing.assert_allclose(t1_fmm, t1_fsm, atol=1e-11)
    assert np.max(np.abs(t1_fmm - exact_1d)) < 5e-3

    # 2D smooth variable speed + anisotropic spacing + nonzero seed_values
    yy, xx = np.indices((25, 30))
    speed_2d = 1.0 + 0.04 * yy + 0.03 * xx
    t2_fmm = slimcv.graph.fast_marching(
        speed_2d, [(5, 6), (18, 22)], seed_values=[0.5, 2.0], spacing=(1.5, 0.8)
    )
    t2_fsm = slimcv.graph.fast_sweeping(
        speed_2d, [(5, 6), (18, 22)], seed_values=[0.5, 2.0], spacing=(1.5, 0.8),
        tol=1e-10, max_iters=60
    )
    np.testing.assert_allclose(t2_fmm, t2_fsm, rtol=1e-9, atol=1e-9)
    assert t2_fmm[5, 6] == pytest.approx(0.5, abs=1e-12)
    assert t2_fmm[18, 22] == pytest.approx(2.0, abs=1e-12)


def test_eikonal_obstacle_wall_wrapping_and_3d():
    speed = np.ones((25, 25), dtype=np.float64)
    speed[12, :] = 0.0
    speed[12, 1:3] = 1.0  # narrow doorway
    # Enclosed unreachable pocket
    speed[18:23, 18] = 0.0
    speed[18:23, 22] = 0.0
    speed[18, 18:23] = 0.0
    speed[22, 18:23] = 0.0

    seeds = np.zeros((25, 25), dtype=bool)
    seeds[5, 20] = True

    t_fmm = slimcv.graph.fast_marching(speed, seeds)
    t_fsm = slimcv.graph.fast_sweeping(speed, seeds, tol=1e-10, max_iters=80)

    assert np.array_equal(np.isinf(t_fmm), np.isinf(t_fsm))
    finite = np.isfinite(t_fmm)
    np.testing.assert_allclose(t_fmm[finite], t_fsm[finite], rtol=1e-9, atol=1e-9)
    assert np.isinf(t_fmm[12, 15])
    assert np.isinf(t_fmm[20, 20])
    assert np.isfinite(t_fmm[16, 20]) and t_fmm[16, 20] > 30.0

    # 3D Eikonal parity
    speed3 = np.full((8, 9, 10), 1.25, dtype=np.float64)
    speed3[4, 4, 4] = 0.0
    t3_fmm = slimcv.graph.fast_marching(speed3, [(1, 2, 3)], spacing=(1.2, 1.0, 0.7))
    t3_fsm = slimcv.graph.fast_sweeping(speed3, [(1, 2, 3)], spacing=(1.2, 1.0, 0.7), tol=1e-10, max_iters=50)
    assert np.isinf(t3_fmm[4, 4, 4]) and np.isinf(t3_fsm[4, 4, 4])
    f3 = np.isfinite(t3_fmm)
    np.testing.assert_allclose(t3_fmm[f3], t3_fsm[f3], rtol=1e-9, atol=1e-9)
