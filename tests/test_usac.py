"""Tests for unified USAC / MAGSAC++ robust estimation in slimcv.measure."""
import numpy as np
import pytest
import slimcv.measure as measure


def _f1_score(pred: np.ndarray, gt: np.ndarray) -> float:
    pred_b = np.asarray(pred, dtype=bool)
    gt_b = np.asarray(gt, dtype=bool)
    tp = int(np.sum(pred_b & gt_b))
    fp = int(np.sum(pred_b & ~gt_b))
    fn = int(np.sum(~pred_b & gt_b))
    if tp == 0:
        return 0.0
    return (2.0 * tp) / (2 * tp + fp + fn)


def _epipolar_synthetic(n_inliers: int, n_outliers: int, pixel_scale: bool, seed: int):
    rng = np.random.default_rng(seed)
    ay, ax = 0.25, -0.1
    cy, sy = np.cos(ay), np.sin(ay)
    cx, sx = np.cos(ax), np.sin(ax)
    R = np.array([
        [cy, 0.0, sy],
        [sx * sy, cx, -sx * cy],
        [-cx * sy, sx, cx * cy],
    ])
    t = np.array([0.6, -0.2, 0.3])
    tx = np.array([
        [0.0, -t[2], t[1]],
        [t[2], 0.0, -t[0]],
        [-t[1], t[0], 0.0],
    ])
    E = tx @ R
    if pixel_scale:
        K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
    else:
        K = np.eye(3)
    K_inv = np.linalg.inv(K)
    F = K_inv.T @ E @ K_inv
    F = F / np.linalg.norm(F)

    Z = rng.uniform(3.0, 8.0, size=n_inliers)
    X = rng.uniform(-0.6, 0.6, size=n_inliers) * Z
    Y = rng.uniform(-0.6, 0.6, size=n_inliers) * Z
    pts3d = np.stack([X, Y, Z], axis=1)
    pts3d_2 = pts3d @ R.T + t

    p1 = (pts3d / pts3d[:, 2:3]) @ K.T
    p2 = (pts3d_2 / pts3d_2[:, 2:3]) @ K.T
    in1, in2 = p1[:, :2], p2[:, :2]

    if n_outliers > 0:
        span = 400.0 if pixel_scale else 1.0
        center = np.array([320.0, 240.0]) if pixel_scale else np.array([0.0, 0.0])
        out1 = center + rng.uniform(-span, span, size=(n_outliers, 2))
        out2 = center + rng.uniform(-span, span, size=(n_outliers, 2))
        all1 = np.vstack([in1, out1])
        all2 = np.vstack([in2, out2])
    else:
        all1, all2 = in1, in2

    gt_mask = np.zeros(n_inliers + n_outliers, dtype=bool)
    gt_mask[:n_inliers] = True
    return all1, all2, gt_mask, F


@pytest.mark.parametrize("method", ["ransac", "msac", "magsac++"])
@pytest.mark.parametrize("sampler", ["uniform", "prosac", "napsac"])
def test_usac_homography_clean_and_outliers(method, sampler):
    rng = np.random.default_rng(1234)
    H_true = np.array([
        [1.15, -0.22, 35.0],
        [0.18, 0.94, -18.0],
        [0.0004, -0.0003, 1.0],
    ])

    # Clean recovery
    src_clean = rng.uniform(0.0, 500.0, size=(30, 2))
    hom = np.hstack([src_clean, np.ones((30, 1))]) @ H_true.T
    dst_clean = hom[:, :2] / hom[:, 2:3]
    H_est, mask_clean = measure.usac_homography(
        src_clean, dst_clean, threshold=2.0, method=method, sampler=sampler, seed=42
    )
    assert H_est.shape == (3, 3)
    assert mask_clean.dtype == np.bool_
    assert np.all(mask_clean)
    assert np.allclose(H_est, H_true, atol=1e-4)

    # 55% outliers shuffled
    n_in, n_out = 45, 55
    src = rng.uniform(0.0, 500.0, size=(n_in + n_out, 2))
    hom_all = np.hstack([src, np.ones((n_in + n_out, 1))]) @ H_true.T
    dst = hom_all[:, :2] / hom_all[:, 2:3]
    gt = np.zeros(n_in + n_out, dtype=bool)
    gt[:n_in] = True
    dst[n_in:] = rng.uniform(-200.0, 700.0, size=(n_out, 2)) + 150.0

    perm = rng.permutation(n_in + n_out)
    src, dst, gt = src[perm], dst[perm], gt[perm]

    H_rob, mask_rob = measure.usac_homography(
        src, dst, threshold=2.5, confidence=0.99, max_iterations=5000,
        method=method, sampler=sampler, seed=42,
    )
    assert _f1_score(mask_rob, gt) > 0.95
    assert np.allclose(H_rob, H_true, atol=1e-4)


@pytest.mark.parametrize("method", ["ransac", "msac", "magsac++"])
def test_usac_fundamental_clean_and_outliers(method):
    pts1, pts2, gt, F_true = _epipolar_synthetic(66, 54, pixel_scale=True, seed=2024)

    F_clean, m_clean = measure.usac_fundamental(
        pts1[:66], pts2[:66], threshold=1.5, method=method, sampler="prosac", seed=42
    )
    assert F_clean.shape == (3, 3)
    assert np.all(m_clean)
    assert min(np.max(np.abs(F_clean - F_true)), np.max(np.abs(F_clean + F_true))) < 1e-4

    F_rob, m_rob = measure.usac_fundamental(
        pts1, pts2, threshold=1.5, method=method, sampler="prosac", seed=42
    )
    assert _f1_score(m_rob, gt) > 0.95
    assert min(np.max(np.abs(F_rob - F_true)), np.max(np.abs(F_rob + F_true))) < 1e-4


@pytest.mark.parametrize("method", ["ransac", "msac", "magsac++"])
def test_usac_essential_clean_and_outliers(method):
    pts1, pts2, gt, E_true = _epipolar_synthetic(70, 50, pixel_scale=False, seed=3030)

    E_clean, m_clean = measure.usac_essential(
        pts1[:70], pts2[:70], threshold=0.001, method=method, sampler="uniform", seed=42
    )
    assert E_clean.shape == (3, 3)
    assert np.all(m_clean)
    assert min(np.max(np.abs(E_clean - E_true)), np.max(np.abs(E_clean + E_true))) < 1e-4

    E_rob, m_rob = measure.usac_essential(
        pts1, pts2, threshold=0.001, method=method, sampler="prosac", seed=42
    )
    assert _f1_score(m_rob, gt) > 0.95
    tol = 1e-2 if method == "ransac" else 1e-4
    assert min(np.max(np.abs(E_rob - E_true)), np.max(np.abs(E_rob + E_true))) < tol


def test_usac_affine_plane_line_and_determinism():
    rng = np.random.default_rng(777)

    # Affine (55% outliers)
    A_true = np.array([[1.2, -0.35, 14.5], [0.4, 0.85, -9.2], [0.0, 0.0, 1.0]])
    src = rng.uniform(-100.0, 100.0, size=(110, 2))
    dst = src @ A_true[:2, :2].T + A_true[:2, 2]
    gt_aff = np.zeros(110, dtype=bool)
    gt_aff[:50] = True
    dst[50:] += rng.uniform(50.0, 200.0, size=(60, 2))
    A_est, m_aff = measure.usac_affine(src, dst, threshold=2.0, seed=11)
    assert _f1_score(m_aff, gt_aff) > 0.95
    assert np.allclose(A_est, A_true, atol=1e-4)

    # Plane 3D (55% outliers)
    gt_plane = np.array([1.0, 2.0, 3.0, -6.0]) / np.sqrt(14.0)
    xy = rng.uniform(-50.0, 50.0, size=(135, 2))
    z = (6.0 - xy[:, 0] - 2.0 * xy[:, 1]) / 3.0
    pts3d = np.column_stack([xy, z])
    gt_pl = np.zeros(135, dtype=bool)
    gt_pl[:60] = True
    pts3d[60:, 2] += rng.choice([-1.0, 1.0], size=75) * rng.uniform(30.0, 100.0, size=75)

    p1, mp1 = measure.usac_plane(pts3d, threshold=1.0, sampler="napsac", seed=99)
    p2, mp2 = measure.usac_plane(pts3d, threshold=1.0, sampler="napsac", seed=99)
    assert p1.shape == (4,)
    assert _f1_score(mp1, gt_pl) > 0.95
    assert min(np.max(np.abs(p1 - gt_plane)), np.max(np.abs(p1 + gt_plane))) < 1e-4
    assert np.array_equal(p1, p2)
    assert np.array_equal(mp1, mp2)

    # Line 2D (55% outliers)
    gt_line = np.array([0.6, -0.8, 2.0])
    x = rng.uniform(-50.0, 50.0, size=110)
    y = (0.6 * x + 2.0) / 0.8
    pts2d = np.column_stack([x, y])
    gt_ln = np.zeros(110, dtype=bool)
    gt_ln[:50] = True
    pts2d[50:, 1] += rng.choice([-1.0, 1.0], size=60) * rng.uniform(30.0, 100.0, size=60)

    l1, ml1 = measure.usac_line(pts2d, threshold=1.0, seed=42)
    l2, ml2 = measure.usac_line(pts2d, threshold=1.0, seed=42)
    assert l1.shape == (3,)
    assert _f1_score(ml1, gt_ln) > 0.95
    assert min(np.max(np.abs(l1 - gt_line)), np.max(np.abs(l1 + gt_line))) < 1e-4
    assert np.array_equal(l1, l2)
    assert np.array_equal(ml1, ml2)


def test_usac_validation():
    pts = np.zeros((10, 2), dtype=np.float64)
    with pytest.raises(ValueError):
        measure.usac_line(pts, threshold=0.0)
    with pytest.raises(ValueError):
        measure.usac_line(pts, confidence=1.0)
    with pytest.raises(ValueError):
        measure.usac_line(pts, method="unknown")
    with pytest.raises(ValueError):
        measure.usac_line(pts, sampler="unknown")
    with pytest.raises(ValueError):
        measure.usac_plane(pts)  # needs (N, 3)
