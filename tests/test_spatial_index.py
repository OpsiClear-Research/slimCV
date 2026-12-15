"""Tests for slimcv.spatial (KDTree, MultiIndexHash, HNSWIndex, knn_match, radius_match)."""

import numpy as np
import pytest
import slimcv


def _numpy_knn_oracle(queries: np.ndarray, database: np.ndarray, k: int, metric: str):
    if queries.shape[0] == 0 or k == 0:
        return np.empty((queries.shape[0], k), dtype=np.int64), np.empty((queries.shape[0], k), dtype=np.float64)
    if database.shape[0] == 0:
        return (
            np.full((queries.shape[0], k), -1, dtype=np.int64),
            np.full((queries.shape[0], k), np.inf, dtype=np.float64),
        )
    q = queries.astype(np.float64)
    db = database.astype(np.float64)
    if metric in ("l2", "l2_sq"):
        diff = q[:, None, :] - db[None, :, :]
        dists = np.sum(diff * diff, axis=2)
        if metric == "l2":
            dists = np.sqrt(dists)
    elif metric == "l1":
        dists = np.sum(np.abs(q[:, None, :] - db[None, :, :]), axis=2)
    elif metric == "cosine":
        qn = np.linalg.norm(q, axis=1, keepdims=True)
        dn = np.linalg.norm(db, axis=1, keepdims=True).T
        dots = q @ db.T
        denom = qn * dn
        sim = np.where(denom > 0.0, dots / np.where(denom > 0.0, denom, 1.0), 0.0)
        dists = np.clip(1.0 - np.clip(sim, -1.0, 1.0), 0.0, 2.0)
        zero_q = (qn[:, 0] == 0.0)[:, None]
        zero_d = (dn[0, :] == 0.0)[None, :]
        dists = np.where(zero_q & zero_d, 0.0, np.where(zero_q | zero_d, 1.0, dists))
    else:
        raise ValueError(f"Unsupported metric: {metric}")

    nq, ndb = dists.shape
    take = min(k, ndb)
    idx_out = np.full((nq, k), -1, dtype=np.int64)
    dist_out = np.full((nq, k), np.inf, dtype=np.float64)
    for i in range(nq):
        order = np.lexsort((np.arange(ndb), dists[i]))[:take]
        idx_out[i, :take] = order
        dist_out[i, :take] = dists[i, order]
    return idx_out, dist_out


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("metric", ["l2", "l2_sq", "l1", "cosine"])
def test_knn_match_float_parity(dtype, metric):
    rng = np.random.default_rng(101)
    db = rng.normal(size=(250, 17)).astype(dtype)
    queries = rng.normal(size=(35, 17)).astype(dtype)

    idx, dist = slimcv.spatial.knn_match(queries, db, k=5, metric=metric)
    ref_idx, ref_dist = _numpy_knn_oracle(queries, db, k=5, metric=metric)

    assert idx.dtype == np.int64 and idx.shape == (35, 5)
    assert dist.dtype == np.float64 and dist.shape == (35, 5)
    np.testing.assert_array_equal(idx, ref_idx)
    tol = 1e-4 if dtype == np.float32 else 1e-11
    np.testing.assert_allclose(dist, ref_dist, rtol=tol, atol=tol)


@pytest.mark.parametrize("bytes_per_desc", [4, 32, 61])
def test_knn_and_mih_hamming_parity(bytes_per_desc):
    rng = np.random.default_rng(202 + bytes_per_desc)
    n_db = 400
    n_q = 40
    db = rng.integers(0, 256, size=(n_db, bytes_per_desc), dtype=np.uint8)
    queries = db[:n_q].copy()
    # Flip 1..5 random bits per query so there are close neighbors
    for qi in range(n_q // 2):
        for _ in range(1 + (qi % 5)):
            byte_i = int(rng.integers(0, bytes_per_desc))
            bit_i = int(rng.integers(0, 8))
            queries[qi, byte_i] ^= np.uint8(1 << bit_i)
    queries[n_q // 2 :] = rng.integers(0, 256, size=(n_q - n_q // 2, bytes_per_desc), dtype=np.uint8)

    # Exact Hamming oracle via unpackbits
    q_bits = np.unpackbits(queries, axis=1).astype(np.int32)
    db_bits = np.unpackbits(db, axis=1).astype(np.int32)
    ham_mat = (q_bits[:, None, :] ^ db_bits[None, :, :]).sum(axis=2)

    bf_idx, bf_dist = slimcv.spatial.knn_match(queries, db, k=5, metric="hamming")
    for qi in range(n_q):
        order = np.lexsort((np.arange(n_db), ham_mat[qi]))[:5]
        np.testing.assert_array_equal(bf_idx[qi], order)
        np.testing.assert_array_equal(bf_dist[qi], ham_mat[qi, order].astype(np.float64))

    mih = slimcv.spatial.MultiIndexHash(db)
    assert len(mih) == n_db
    assert mih.bytes_per_desc == bytes_per_desc
    mih_idx, mih_dist = mih.query_knn(queries, k=5)
    np.testing.assert_array_equal(mih_idx, bf_idx)
    np.testing.assert_array_equal(mih_dist, bf_dist)

    for r in (0, 4, 16):
        bf_off, bf_ridx, bf_rdist = slimcv.spatial.radius_match(queries, db, radius=r, metric="hamming")
        mih_off, mih_ridx, mih_rdist = mih.query_radius(queries, radius=r)
        np.testing.assert_array_equal(mih_off, bf_off)
        np.testing.assert_array_equal(mih_ridx, bf_ridx)
        np.testing.assert_array_equal(mih_rdist, bf_rdist)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("metric", ["l2", "l2_sq", "l1"])
def test_kdtree_exact_parity(dtype, metric):
    rng = np.random.default_rng(303)
    db = rng.normal(size=(350, 12)).astype(dtype)
    queries = rng.normal(size=(45, 12)).astype(dtype)

    tree = slimcv.spatial.KDTree(db, metric=metric, leaf_size=8)
    assert len(tree) == 350
    assert tree.dim == 12
    assert tree.metric == metric

    kd_idx, kd_dist = tree.query_knn(queries, k=6)
    bf_idx, bf_dist = slimcv.spatial.knn_match(queries, db, k=6, metric=metric)
    np.testing.assert_array_equal(kd_idx, bf_idx)
    tol = 1e-5 if dtype == np.float32 else 1e-12
    np.testing.assert_allclose(kd_dist, bf_dist, rtol=tol, atol=tol)

    radius = 12.0 if metric == "l1" else (3.5 if metric == "l2" else 12.25)
    kd_off, kd_ridx, kd_rdist = tree.query_radius(queries, radius=radius)
    bf_off, bf_ridx, bf_rdist = slimcv.spatial.radius_match(queries, db, radius=radius, metric=metric)
    np.testing.assert_array_equal(kd_off, bf_off)
    np.testing.assert_array_equal(kd_ridx, bf_ridx)
    np.testing.assert_allclose(kd_rdist, bf_rdist, rtol=tol, atol=tol)


def _recall_at_k(approx_idx: np.ndarray, approx_dist: np.ndarray, exact_idx: np.ndarray, exact_dist: np.ndarray) -> float:
    k = exact_idx.shape[1]
    hits = 0
    for q in range(exact_idx.shape[0]):
        kth = exact_dist[q, k - 1]
        exact_set = set(int(x) for x in exact_idx[q] if x >= 0)
        for c in range(k):
            idx = int(approx_idx[q, c])
            if idx < 0:
                continue
            if idx in exact_set or approx_dist[q, c] <= kth + 1e-6:
                hits += 1
    return hits / (exact_idx.shape[0] * k)


@pytest.mark.parametrize("metric", ["l2", "cosine"])
def test_hnsw_recall_and_incremental(metric):
    rng = np.random.default_rng(404)
    dim = 16
    n_clusters = 12
    n_db = 1200
    n_q = 80
    centers = rng.uniform(-4.0, 4.0, size=(n_clusters, dim)).astype(np.float32)
    db = centers[np.arange(n_db) % n_clusters] + rng.normal(0.0, 0.25, size=(n_db, dim)).astype(np.float32)
    queries = centers[np.arange(n_q) % n_clusters] + rng.normal(0.0, 0.25, size=(n_q, dim)).astype(np.float32)

    hnsw = slimcv.spatial.HNSWIndex(dim=dim, metric=metric, M=16, ef_construction=200, ef_search=64, seed=42)
    hnsw.add(db[:400])
    hnsw.add(db[400:])
    assert len(hnsw) == n_db
    assert hnsw.ef_search == 64
    hnsw.set_ef_search(96)
    assert hnsw.ef_search == 96

    exact_idx, exact_dist = slimcv.spatial.knn_match(queries, db, k=10, metric=metric)
    approx_idx, approx_dist = hnsw.query_knn(queries, k=10)
    recall = _recall_at_k(approx_idx, approx_dist, exact_idx, exact_dist)
    assert recall >= 0.95, f"HNSW {metric} recall@10={recall:.4f} < 0.95"


def test_ratio_filter_and_thread_determinism_and_edges():
    rng = np.random.default_rng(505)
    db = rng.normal(size=(500, 16)).astype(np.float32)
    queries = rng.normal(size=(80, 16)).astype(np.float32)
    bdb = rng.integers(0, 256, size=(500, 32), dtype=np.uint8)
    bqueries = rng.integers(0, 256, size=(80, 32), dtype=np.uint8)

    prev = slimcv.get_num_threads()
    try:
        slimcv.set_num_threads(1)
        bf1 = slimcv.spatial.knn_match(queries, db, k=4, metric="l2")
        tree = slimcv.spatial.KDTree(db, metric="l2")
        kd1 = tree.query_knn(queries, k=4)
        mih = slimcv.spatial.MultiIndexHash(bdb)
        mih1 = mih.query_knn(bqueries, k=4)
        hnsw = slimcv.spatial.HNSWIndex(16, metric="l2", seed=7)
        hnsw.add(db)
        hnsw1 = hnsw.query_knn(queries, k=4)

        slimcv.set_num_threads(4)
        bf4 = slimcv.spatial.knn_match(queries, db, k=4, metric="l2")
        kd4 = tree.query_knn(queries, k=4)
        mih4 = mih.query_knn(bqueries, k=4)
        hnsw4 = hnsw.query_knn(queries, k=4)
    finally:
        slimcv.set_num_threads(prev)

    for a, b in ((bf1, bf4), (kd1, kd4), (mih1, mih4), (hnsw1, hnsw4)):
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])

    # Ratio filter
    k2_idx, k2_dist = slimcv.spatial.knn_match(queries, db, k=2, metric="l2")
    q_idx, t_idx, d_vals = slimcv.spatial.ratio_filter_matches(k2_idx, k2_dist, ratio=0.8)
    expected_mask = k2_dist[:, 0] < 0.8 * k2_dist[:, 1]
    np.testing.assert_array_equal(q_idx, np.flatnonzero(expected_mask))
    np.testing.assert_array_equal(t_idx, k2_idx[expected_mask, 0])
    np.testing.assert_array_equal(d_vals, k2_dist[expected_mask, 0])

    # Edge cases: empty DB, small DB < k, k == 0, empty queries
    e_idx, e_dist = slimcv.spatial.knn_match(queries[:3], np.empty((0, 16), dtype=np.float32), k=4)
    assert e_idx.shape == (3, 4) and np.all(e_idx == -1) and np.all(np.isinf(e_dist))

    s_idx, s_dist = slimcv.spatial.knn_match(queries[:2], db[:2], k=5)
    assert np.all(s_idx[:, :2] >= 0) and np.all(s_idx[:, 2:] == -1) and np.all(np.isinf(s_dist[:, 2:]))

    z_idx, z_dist = slimcv.spatial.knn_match(queries[:2], db, k=0)
    assert z_idx.shape == (2, 0) and z_dist.shape == (2, 0)

    q0_idx, q0_dist = slimcv.spatial.knn_match(np.empty((0, 16), dtype=np.float32), db, k=3)
    assert q0_idx.shape == (0, 3) and q0_dist.shape == (0, 3)

    with pytest.raises(TypeError):
        slimcv.spatial.MultiIndexHash(db)
    with pytest.raises(ValueError):
        slimcv.spatial.KDTree(db, metric="cosine")
