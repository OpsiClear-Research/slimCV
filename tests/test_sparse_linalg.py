"""Tests for sparse linear algebra, GMG/AMG multigrid, and AMD-ordered sparse Cholesky."""
import numpy as np
import pytest
import slimcv

scipy_sparse = pytest.importorskip("scipy.sparse")
scipy_spla = pytest.importorskip("scipy.sparse.linalg")


def _make_2d_poisson_csr(h: int, w: int, alpha: float = 0.0):
    n = h * w
    rows, cols, vals = [], [], []
    for r in range(h):
        for c in range(w):
            idx = r * w + c
            rows.append(idx)
            cols.append(idx)
            vals.append(4.0 + alpha)
            if r > 0:
                rows.append(idx)
                cols.append(idx - w)
                vals.append(-1.0)
            if r + 1 < h:
                rows.append(idx)
                cols.append(idx + w)
                vals.append(-1.0)
            if c > 0:
                rows.append(idx)
                cols.append(idx - 1)
                vals.append(-1.0)
            if c + 1 < w:
                rows.append(idx)
                cols.append(idx + 1)
                vals.append(-1.0)
    return scipy_sparse.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()


def _make_irregular_spd_graph(n: int = 320, seed: int = 123):
    rng = np.random.default_rng(seed)
    rows, cols, vals = [], [], []
    diag = np.full(n, 0.5, dtype=np.float64)

    for i in range(n - 1):
        w = float(rng.uniform(0.2, 2.5))
        rows.extend([i, i + 1])
        cols.extend([i + 1, i])
        vals.extend([-w, -w])
        diag[i] += w
        diag[i + 1] += w

    for _ in range(n * 3):
        u = int(rng.integers(0, n))
        v = int(rng.integers(0, n))
        if u == v:
            continue
        w = float(rng.uniform(0.2, 2.5))
        rows.extend([u, v])
        cols.extend([v, u])
        vals.extend([-w, -w])
        diag[u] += w
        diag[v] += w

    rows.extend(range(n))
    cols.extend(range(n))
    vals.extend(diag.tolist())
    return scipy_sparse.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()


@pytest.mark.parametrize("precond", ["none", "jacobi", "ic0", "amg"])
def test_sparse_solve_pcg_preconditioners(precond):
    A = _make_2d_poisson_csr(24, 24, alpha=0.05)
    rng = np.random.default_rng(7)
    b = rng.standard_normal(A.shape[0])
    x_ref = scipy_spla.spsolve(A, b)

    # CSR invocation
    x_csr = slimcv.linalg.sparse_solve(
        A.shape[0], A.shape[1], A.indptr, A.indices, A.data, b,
        solver="pcg", precond=precond, tol=1e-11, max_iter=2000,
    )
    assert np.linalg.norm(A @ x_csr - b) < 1e-10
    np.testing.assert_allclose(x_csr, x_ref, rtol=1e-8, atol=1e-9)

    # COO invocation
    A_coo = A.tocoo()
    x_coo = slimcv.linalg.sparse_solve(
        A.shape[0], A.shape[1], A_coo.row, A_coo.col, A_coo.data, b,
        solver="pcg", precond=precond, tol=1e-11, max_iter=2000,
    )
    np.testing.assert_allclose(x_coo, x_csr, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("precond", ["none", "jacobi", "ic0"])
def test_sparse_solve_bicgstab_nonsymmetric(precond):
    n = 150
    diags = [
        np.full(n, 4.5),
        np.full(n - 1, -1.7),
        np.full(n - 1, -0.7),
    ]
    A = scipy_sparse.diags(diags, offsets=[0, -1, 1], format="csr")
    rng = np.random.default_rng(19)
    b = rng.standard_normal(n)
    x_ref = scipy_spla.spsolve(A, b)

    x = slimcv.linalg.sparse_solve(
        n, n, A.indptr, A.indices, A.data, b,
        solver="bicgstab", precond=precond, tol=1e-11, max_iter=1000,
    )
    assert np.linalg.norm(A @ x - b) < 1e-10
    np.testing.assert_allclose(x, x_ref, rtol=1e-8, atol=1e-9)


@pytest.mark.parametrize("solver", ["sor", "rbgs"])
def test_sparse_solve_sor_rbgs(solver):
    A = _make_2d_poisson_csr(10, 10, alpha=0.2)
    rng = np.random.default_rng(29)
    b = rng.standard_normal(A.shape[0])
    x_ref = scipy_spla.spsolve(A, b)

    x = slimcv.linalg.sparse_solve(
        A.shape[0], A.shape[1], A.indptr, A.indices, A.data, b,
        solver=solver, tol=1e-11, max_iter=2000,
    )
    assert np.linalg.norm(A @ x - b) < 1e-10
    np.testing.assert_allclose(x, x_ref, rtol=1e-8, atol=1e-9)


@pytest.mark.parametrize("use_amd", [True, False])
def test_sparse_cholesky_and_amd_vs_spsolve(use_amd):
    A = _make_irregular_spd_graph(320, seed=99)
    n = A.shape[0]
    rng = np.random.default_rng(101)
    b = rng.standard_normal(n)
    x_ref = scipy_spla.spsolve(A, b)

    perm = slimcv.linalg.amd_order(n, A.indptr, A.indices)
    assert perm.shape == (n,)
    assert perm.dtype == np.int64
    np.testing.assert_array_equal(np.sort(perm), np.arange(n, dtype=np.int64))

    x = slimcv.linalg.sparse_cholesky_solve(
        n, A.indptr, A.indices, A.data, b, use_amd=use_amd,
    )
    assert np.linalg.norm(A @ x - b) < 1e-10
    np.testing.assert_allclose(x, x_ref, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("shape,alpha", [
    ((32, 32), 0.0),
    ((256, 256), 0.0),
    ((48, 64), 0.25),
])
def test_poisson_solve_2d_dirichlet(shape, alpha):
    h, w = shape
    yy, xx = np.meshgrid(np.linspace(0.1, 3.1, h), np.linspace(0.2, 2.7, w), indexing="ij")
    rhs = np.sin(yy) * np.cos(xx) + 0.1

    u = slimcv.linalg.poisson_solve_2d(rhs, screened_alpha=alpha, boundary="dirichlet")
    assert u.shape == rhs.shape
    assert u.dtype == np.float64

    upad = np.pad(u, 1, mode="constant", constant_values=0.0)
    lap = (
        (4.0 + alpha) * u
        - upad[:-2, 1:-1]
        - upad[2:, 1:-1]
        - upad[1:-1, :-2]
        - upad[1:-1, 2:]
    )
    res = np.linalg.norm(lap - rhs)
    assert res < 1e-8


def test_poisson_solve_2d_neumann():
    h, w = 32, 32
    rng = np.random.default_rng(55)
    rhs = rng.standard_normal((h, w))
    alpha = 0.2

    u = slimcv.linalg.poisson_solve_2d(rhs, screened_alpha=alpha, boundary="neumann")
    lap = np.empty_like(u)
    for r in range(h):
        for c in range(w):
            nbr = 0.0
            deg = 0
            if r > 0:
                nbr += u[r - 1, c]
                deg += 1
            if r + 1 < h:
                nbr += u[r + 1, c]
                deg += 1
            if c > 0:
                nbr += u[r, c - 1]
                deg += 1
            if c + 1 < w:
                nbr += u[r, c + 1]
                deg += 1
            lap[r, c] = (deg + alpha) * u[r, c] - nbr
    assert np.linalg.norm(lap - rhs) < 1e-8


@pytest.mark.parametrize("shape,alpha", [
    ((16, 16, 16), 0.0),
    ((32, 32, 32), 0.0),
    ((16, 20, 24), 0.15),
])
def test_poisson_solve_3d(shape, alpha):
    d, h, w = shape
    zz, yy, xx = np.meshgrid(
        np.linspace(0.1, 2.0, d),
        np.linspace(0.2, 2.5, h),
        np.linspace(0.3, 3.0, w),
        indexing="ij",
    )
    rhs = np.sin(zz) * np.cos(yy) + 0.3 * np.sin(xx)

    u = slimcv.linalg.poisson_solve_3d(rhs, screened_alpha=alpha)
    assert u.shape == rhs.shape
    assert u.dtype == np.float64

    upad = np.pad(u, 1, mode="constant", constant_values=0.0)
    lap = (
        (6.0 + alpha) * u
        - upad[:-2, 1:-1, 1:-1]
        - upad[2:, 1:-1, 1:-1]
        - upad[1:-1, :-2, 1:-1]
        - upad[1:-1, 2:, 1:-1]
        - upad[1:-1, 1:-1, :-2]
        - upad[1:-1, 1:-1, 2:]
    )
    assert np.linalg.norm(lap - rhs) < 1e-8
