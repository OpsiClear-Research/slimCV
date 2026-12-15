"""Tests for slimcv.linalg dense linear algebra and SO(3)/SE(3) Lie group operations."""
import numpy as np
import pytest
import slimcv

scipy_linalg = pytest.importorskip("scipy.linalg")


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_solve_and_inv(dtype):
    rng = np.random.default_rng(42)
    tol = 1e-4 if dtype == np.float32 else 1e-11
    a = (rng.normal(size=(8, 8)) + 4.0 * np.eye(8)).astype(dtype)
    b1 = rng.normal(size=(8,)).astype(dtype)
    b2 = rng.normal(size=(8, 3)).astype(dtype)

    x1 = slimcv.linalg.solve(a, b1)
    assert x1.dtype == np.dtype(dtype)
    np.testing.assert_allclose(x1, np.linalg.solve(a, b1), rtol=tol, atol=tol)

    x2 = slimcv.linalg.solve(a, b2)
    assert x2.dtype == np.dtype(dtype)
    np.testing.assert_allclose(x2, np.linalg.solve(a, b2), rtol=tol, atol=tol)

    a_inv = slimcv.linalg.inv(a)
    assert a_inv.dtype == np.dtype(dtype)
    np.testing.assert_allclose(a_inv, np.linalg.inv(a), rtol=tol, atol=tol)


def test_singular_raises():
    a = np.array([[1.0, 2.0], [2.0, 4.0]], dtype=np.float64)
    with pytest.raises((ValueError, RuntimeError)):
        slimcv.linalg.inv(a)
    with pytest.raises((ValueError, RuntimeError)):
        slimcv.linalg.solve(a, np.array([1.0, 2.0]))


@pytest.mark.parametrize("shape", [(6, 4), (5, 5), (4, 6)])
def test_lu_parity(shape):
    rng = np.random.default_rng(7)
    a = rng.normal(size=shape)
    p, l, u = slimcv.linalg.lu(a)
    p_ref, l_ref, u_ref = scipy_linalg.lu(a)
    np.testing.assert_allclose(p @ l @ u, a, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(p, p_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(l, l_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(u, u_ref, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("upper", [False, True])
def test_cholesky_parity(upper):
    rng = np.random.default_rng(11)
    g = rng.normal(size=(7, 7))
    a = g @ g.T + 2.0 * np.eye(7)
    factor = slimcv.linalg.cholesky(a, upper=upper)
    ref = scipy_linalg.cholesky(a, lower=not upper)
    np.testing.assert_allclose(factor, ref, rtol=1e-12, atol=1e-12)

    not_spd = np.array([[1.0, 3.0], [3.0, 1.0]])
    with pytest.raises((ValueError, RuntimeError)):
        slimcv.linalg.cholesky(not_spd)


@pytest.mark.parametrize("shape", [(8, 5), (5, 5), (5, 8)])
@pytest.mark.parametrize("mode", ["reduced", "complete"])
def test_qr_parity(shape, mode):
    rng = np.random.default_rng(19)
    a = rng.normal(size=shape)
    q, r = slimcv.linalg.qr(a, mode=mode)
    np.testing.assert_allclose(q @ r, a, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(q.T @ q, np.eye(q.shape[1]), rtol=1e-12, atol=1e-12)
    assert np.allclose(np.tril(r, -1), 0.0, atol=1e-12)


@pytest.mark.parametrize("shape", [(9, 4), (20, 4), (5, 5), (4, 9)])
@pytest.mark.parametrize("full_matrices", [True, False])
def test_svd_pinv_lstsq(shape, full_matrices):
    rng = np.random.default_rng(23)
    a = rng.normal(size=shape)
    u, s, vt = slimcv.linalg.svd(a, full_matrices=full_matrices)
    _, s_ref, _ = np.linalg.svd(a, full_matrices=full_matrices)
    np.testing.assert_allclose(s, s_ref, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(u.T @ u, np.eye(u.shape[1]), rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(vt @ vt.T, np.eye(vt.shape[0]), rtol=1e-11, atol=1e-11)

    m, n = shape
    k = min(m, n)
    sig = np.zeros((u.shape[1], vt.shape[0]))
    sig[:k, :k] = np.diag(s)
    np.testing.assert_allclose(u @ sig @ vt, a, rtol=1e-11, atol=1e-11)

    np.testing.assert_allclose(slimcv.linalg.pinv(a), np.linalg.pinv(a), rtol=1e-11, atol=1e-11)

    b = rng.normal(size=(m, 2))
    x, res, rank, s_ls = slimcv.linalg.lstsq(a, b)
    x_ref, res_ref, rank_ref, s_ref2 = np.linalg.lstsq(a, b, rcond=None)
    np.testing.assert_allclose(x, x_ref, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(res, res_ref, rtol=1e-11, atol=1e-11)
    assert rank == rank_ref
    np.testing.assert_allclose(s_ls, s_ref2, rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("uplo", ["L", "U"])
def test_eigh_parity(uplo):
    rng = np.random.default_rng(31)
    m = rng.normal(size=(9, 9))
    a = 0.5 * (m + m.T)
    w, v = slimcv.linalg.eigh(a, UPLO=uplo)
    w_ref, _ = np.linalg.eigh(a, UPLO=uplo)
    np.testing.assert_allclose(w, w_ref, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(v.T @ v, np.eye(9), rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(a @ v, v @ np.diag(w), rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("theta", [0.0, 1e-10, 1e-4, 1.2, np.pi - 1e-7, np.pi])
def test_so3_se3_roundtrips(theta):
    axis = np.array([1.0, -2.0, 3.0]) / np.sqrt(14.0)
    w = theta * axis
    r = slimcv.linalg.so3_exp(w)
    np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(r), 1.0, atol=1e-12)

    w_rec = slimcv.linalg.so3_log(r)
    np.testing.assert_allclose(slimcv.linalg.so3_exp(w_rec), r, atol=1e-11)
    if theta < np.pi - 1e-12:
        np.testing.assert_allclose(w_rec, w, atol=1e-9)
    else:
        np.testing.assert_allclose(np.linalg.norm(w_rec), np.pi, atol=1e-11)

    jl = slimcv.linalg.so3_left_jacobian(w)
    eps = 1e-7
    dw = np.array([0.3, -0.4, 0.5]) * eps
    r_pert = slimcv.linalg.so3_exp(w + dw)
    delta_w = slimcv.linalg.so3_log(r_pert @ r.T)
    np.testing.assert_allclose(delta_w, jl @ dw, atol=1e-9)

    xi = np.concatenate([np.array([0.4, -1.1, 0.8]), w])
    t = slimcv.linalg.se3_exp(xi)
    t_inv = slimcv.linalg.se3_inverse(t)
    np.testing.assert_allclose(slimcv.linalg.se3_compose(t, t_inv), np.eye(4), atol=1e-12)
    xi_rec = slimcv.linalg.se3_log(t)
    np.testing.assert_allclose(slimcv.linalg.se3_exp(xi_rec), t, atol=1e-11)


def test_quaternions_and_slerp():
    q0 = np.array([1.0, 0.0, 0.0, 0.0])
    w1 = np.array([0.5, -0.6, 0.7])
    r1 = slimcv.linalg.so3_exp(w1)
    q1 = slimcv.linalg.rot_to_quat(r1)
    np.testing.assert_allclose(slimcv.linalg.quat_to_rot(q1), r1, atol=1e-12)

    q_mid = slimcv.linalg.quat_slerp(q0, q1, 0.5)
    q_mid_anti = slimcv.linalg.quat_slerp(q0, -q1, 0.5)
    np.testing.assert_allclose(slimcv.linalg.quat_to_rot(q_mid), slimcv.linalg.so3_exp(0.5 * w1), atol=1e-12)
    np.testing.assert_allclose(slimcv.linalg.quat_to_rot(q_mid_anti), slimcv.linalg.so3_exp(0.5 * w1), atol=1e-12)
