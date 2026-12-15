#include "slimcv/sparse_linalg.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

namespace {

using namespace slimcv::sparse;

CsrMatrix make_2d_poisson_csr(std::size_t h, std::size_t w, double alpha = 0.0) {
    const std::size_t n = h * w;
    std::vector<std::int64_t> rows, cols;
    std::vector<double> vals;
    rows.reserve(5 * n);
    cols.reserve(5 * n);
    vals.reserve(5 * n);

    for (std::size_t r = 0; r < h; ++r) {
        for (std::size_t c = 0; c < w; ++c) {
            const std::int64_t idx = static_cast<std::int64_t>(r * w + c);
            rows.push_back(idx);
            cols.push_back(idx);
            vals.push_back(4.0 + alpha);
            if (r > 0) {
                rows.push_back(idx);
                cols.push_back(idx - static_cast<std::int64_t>(w));
                vals.push_back(-1.0);
            }
            if (r + 1 < h) {
                rows.push_back(idx);
                cols.push_back(idx + static_cast<std::int64_t>(w));
                vals.push_back(-1.0);
            }
            if (c > 0) {
                rows.push_back(idx);
                cols.push_back(idx - 1);
                vals.push_back(-1.0);
            }
            if (c + 1 < w) {
                rows.push_back(idx);
                cols.push_back(idx + 1);
                vals.push_back(-1.0);
            }
        }
    }
    return build_csr_from_coo(n, n, rows, cols, vals);
}

CsrMatrix make_irregular_spd_graph(std::size_t n, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<std::size_t> node_dist(0, n - 1);
    std::uniform_real_distribution<double> wt_dist(0.2, 2.5);

    std::vector<std::int64_t> rows, cols;
    std::vector<double> vals;
    std::vector<double> diag(n, 0.5);

    // Connect chain for connectivity plus random irregular chords.
    for (std::size_t i = 0; i + 1 < n; ++i) {
        const double w = wt_dist(rng);
        rows.push_back(static_cast<std::int64_t>(i));
        cols.push_back(static_cast<std::int64_t>(i + 1));
        vals.push_back(-w);
        rows.push_back(static_cast<std::int64_t>(i + 1));
        cols.push_back(static_cast<std::int64_t>(i));
        vals.push_back(-w);
        diag[i] += w;
        diag[i + 1] += w;
    }
    for (std::size_t e = 0; e < n * 3; ++e) {
        const std::size_t u = node_dist(rng);
        const std::size_t v = node_dist(rng);
        if (u == v) continue;
        const double w = wt_dist(rng);
        rows.push_back(static_cast<std::int64_t>(u));
        cols.push_back(static_cast<std::int64_t>(v));
        vals.push_back(-w);
        rows.push_back(static_cast<std::int64_t>(v));
        cols.push_back(static_cast<std::int64_t>(u));
        vals.push_back(-w);
        diag[u] += w;
        diag[v] += w;
    }
    for (std::size_t i = 0; i < n; ++i) {
        rows.push_back(static_cast<std::int64_t>(i));
        cols.push_back(static_cast<std::int64_t>(i));
        vals.push_back(diag[i]);
    }
    return build_csr_from_coo(n, n, rows, cols, vals);
}

double compute_residual_norm(const CsrMatrix& A, const std::vector<double>& x, const std::vector<double>& b) {
    std::vector<double> Ax(A.rows, 0.0);
    csr_spmv(A, x, Ax);
    double ss = 0.0;
    for (std::size_t i = 0; i < A.rows; ++i) {
        const double d = Ax[i] - b[i];
        ss += d * d;
    }
    return std::sqrt(ss);
}

void test_csr_ops() {
    // Unsorted COO with duplicate entries.
    std::vector<std::int64_t> r = {1, 0, 1, 2, 0, 2};
    std::vector<std::int64_t> c = {2, 1, 2, 0, 0, 2};
    std::vector<double> v = {1.5, 2.0, 2.5, -1.0, 3.0, 5.0};
    CsrMatrix A = build_csr_from_coo(3, 3, r, c, v);
    assert(A.rows == 3 && A.cols == 3);
    assert(A.nnz() == 5); // (1,2) coalesced to 4.0

    std::vector<double> dense_A = {
        3.0, 2.0, 0.0,
        0.0, 0.0, 4.0,
       -1.0, 0.0, 5.0
    };
    std::vector<double> x = {1.0, -2.0, 0.5};
    std::vector<double> y(3, 0.0);
    csr_spmv(A, x, y);
    for (std::size_t i = 0; i < 3; ++i) {
        double ref = 0.0;
        for (std::size_t j = 0; j < 3; ++j) ref += dense_A[i * 3 + j] * x[j];
        assert(std::abs(y[i] - ref) < 1e-13);
    }

    CsrMatrix AT = csr_transpose(A);
    CsrMatrix C = csr_spmm(A, AT);
    std::vector<double> yc(3, 0.0), y_at(3, 0.0), y_aat(3, 0.0);
    csr_spmv(C, x, yc);
    csr_spmv(AT, x, y_at);
    csr_spmv(A, y_at, y_aat);
    for (std::size_t i = 0; i < 3; ++i) {
        assert(std::abs(yc[i] - y_aat[i]) < 1e-12);
    }
    std::cout << "[PASS] test_csr_ops\n";
}

void test_iterative_solvers() {
    const std::size_t side = 32;
    const CsrMatrix A = make_2d_poisson_csr(side, side, 0.01);
    const std::size_t n = A.rows;
    std::vector<double> b(n);
    for (std::size_t i = 0; i < n; ++i) {
        b[i] = std::sin(0.13 * static_cast<double>(i)) + 0.5;
    }

    auto res_none = pcg_solve(A, b, 2000, 1e-10, Preconditioner::none);
    auto res_jac = pcg_solve(A, b, 2000, 1e-10, Preconditioner::jacobi);
    auto res_ic0 = pcg_solve(A, b, 2000, 1e-10, Preconditioner::ic0);
    auto res_amg = pcg_solve(A, b, 500, 1e-10, Preconditioner::amg);

    assert(res_none.converged && compute_residual_norm(A, res_none.x, b) < 1e-10);
    assert(res_jac.converged && compute_residual_norm(A, res_jac.x, b) < 1e-10);
    assert(res_ic0.converged && compute_residual_norm(A, res_ic0.x, b) < 1e-10);
    assert(res_amg.converged && compute_residual_norm(A, res_amg.x, b) < 1e-10);
    assert(res_amg.iterations < res_none.iterations);
    assert(res_ic0.iterations < res_none.iterations);

    // Nonsymmetric convection-diffusion-like system for BiCGSTAB.
    std::vector<std::int64_t> nr, nc;
    std::vector<double> nv;
    const std::size_t m = 200;
    for (std::size_t i = 0; i < m; ++i) {
        nr.push_back(static_cast<std::int64_t>(i));
        nc.push_back(static_cast<std::int64_t>(i));
        nv.push_back(4.5);
        if (i > 0) {
            nr.push_back(static_cast<std::int64_t>(i));
            nc.push_back(static_cast<std::int64_t>(i - 1));
            nv.push_back(-1.6); // asymmetric lower
        }
        if (i + 1 < m) {
            nr.push_back(static_cast<std::int64_t>(i));
            nc.push_back(static_cast<std::int64_t>(i + 1));
            nv.push_back(-0.8); // asymmetric upper
        }
    }
    const CsrMatrix N = build_csr_from_coo(m, m, nr, nc, nv);
    std::vector<double> bn(m, 1.0);
    for (std::size_t i = 0; i < m; ++i) bn[i] = std::cos(0.2 * static_cast<double>(i));

    auto res_bi_jac = bicgstab_solve(N, bn, 1000, 1e-10, Preconditioner::jacobi);
    auto res_bi_ilu = bicgstab_solve(N, bn, 1000, 1e-10, Preconditioner::ic0);
    assert(res_bi_jac.converged && compute_residual_norm(N, res_bi_jac.x, bn) < 1e-10);
    assert(res_bi_ilu.converged && compute_residual_norm(N, res_bi_ilu.x, bn) < 1e-10);

    // SOR & RBGS on smaller SPD matrix.
    const CsrMatrix A_small = make_2d_poisson_csr(12, 12, 0.25);
    std::vector<double> bs(A_small.rows, 1.0);
    auto res_sor = sor_solve(A_small, bs, 1.4, 2000, 1e-10);
    auto res_rbgs = rbgs_solve(A_small, bs, 2000, 1e-10);
    assert(res_sor.converged && compute_residual_norm(A_small, res_sor.x, bs) < 1e-10);
    assert(res_rbgs.converged && compute_residual_norm(A_small, res_rbgs.x, bs) < 1e-10);

    std::cout << "[PASS] test_iterative_solvers (PCG none=" << res_none.iterations
              << ", jacobi=" << res_jac.iterations
              << ", ic0=" << res_ic0.iterations
              << ", amg=" << res_amg.iterations << ")\n";
}

void test_gmg_poisson() {
    auto check_2d = [](std::size_t h, std::size_t w, bool dirichlet, double alpha) {
        const std::size_t n = h * w;
        std::vector<double> rhs(n);
        for (std::size_t r = 0; r < h; ++r) {
            for (std::size_t c = 0; c < w; ++c) {
                rhs[r * w + c] = std::sin(0.11 * static_cast<double>(r + 1)) *
                                 std::cos(0.07 * static_cast<double>(c + 1));
            }
        }
        std::vector<double> x(n, 0.0);
        auto res = gmg_poisson_2d_solve(rhs, h, w, x, dirichlet, alpha, 15, 1e-9);
        std::cout << "  GMG 2D (" << h << "x" << w << ", dirichlet=" << dirichlet
                  << ", alpha=" << alpha << "): iters=" << res.iterations
                  << ", res=" << res.residual_norm << std::endl;
        assert(res.iterations <= 15);
        assert(res.residual_norm < 1e-8);
        assert(res.converged);
    };

    check_2d(32, 32, true, 0.0);
    check_2d(256, 256, true, 0.0);
    check_2d(33, 33, true, 0.1);
    check_2d(32, 32, false, 0.2);
    check_2d(32, 32, false, 0.0);

    auto check_3d = [](std::size_t d, std::size_t h, std::size_t w, double alpha) {
        const std::size_t n = d * h * w;
        std::vector<double> rhs(n);
        for (std::size_t i = 0; i < n; ++i) {
            rhs[i] = std::sin(0.09 * static_cast<double>(i % 37)) + 0.25;
        }
        std::vector<double> x(n, 0.0);
        auto res = gmg_poisson_3d_solve(rhs, d, h, w, x, true, alpha, 15, 1e-9);
        std::cout << "  GMG 3D (" << d << "x" << h << "x" << w
                  << ", alpha=" << alpha << "): iters=" << res.iterations
                  << ", res=" << res.residual_norm << "\n";
        assert(res.iterations <= 15);
        assert(res.residual_norm < 1e-8);
        assert(res.converged);
    };

    check_3d(16, 16, 16, 0.0);
    check_3d(32, 32, 32, 0.0);
    check_3d(16, 16, 16, 0.15);

    std::cout << "[PASS] test_gmg_poisson\n";
}

void test_amd_and_sparse_cholesky() {
    // 1. 2D grid graph: AMD should significantly reduce fill-in vs natural ordering.
    const CsrMatrix grid = make_2d_poisson_csr(30, 30, 0.05);
    SparseCholesky chol_nat(grid, false);
    SparseCholesky chol_amd(grid, true);

    assert(chol_amd.perm().size() == grid.rows);
    std::vector<bool> seen(grid.rows, false);
    for (std::int64_t p : chol_amd.perm()) {
        assert(p >= 0 && static_cast<std::size_t>(p) < grid.rows);
        assert(!seen[static_cast<std::size_t>(p)]);
        seen[static_cast<std::size_t>(p)] = true;
    }
    assert(chol_amd.nnz_factor() < chol_nat.nnz_factor());

    std::vector<double> b_grid(grid.rows);
    for (std::size_t i = 0; i < grid.rows; ++i) {
        b_grid[i] = std::sin(0.17 * static_cast<double>(i));
    }
    std::vector<double> x_amd = chol_amd.solve(b_grid);
    std::vector<double> x_nat = chol_nat.solve(b_grid);
    assert(compute_residual_norm(grid, x_amd, b_grid) < 1e-10);
    assert(compute_residual_norm(grid, x_nat, b_grid) < 1e-10);

    // 2. Irregular SPD mesh graph.
    const CsrMatrix graph = make_irregular_spd_graph(350, 42);
    SparseCholesky chol_graph(graph, true);
    SparseCholesky chol_graph_nat(graph, false);
    assert(chol_graph.nnz_factor() < chol_graph_nat.nnz_factor());
    std::vector<double> b_graph(graph.rows);
    for (std::size_t i = 0; i < graph.rows; ++i) {
        b_graph[i] = static_cast<double>(static_cast<int>(i % 13) - 6) * 0.35;
    }
    std::vector<double> x_graph = chol_graph.solve(b_graph);
    const double res_graph = compute_residual_norm(graph, x_graph, b_graph);
    assert(res_graph < 1e-10);

    // 3. Reuse symbolic analysis for updated SPD values.
    CsrMatrix graph2 = graph;
    for (std::size_t r = 0; r < graph2.rows; ++r) {
        for (std::int64_t p = graph2.indptr[r]; p < graph2.indptr[r + 1]; ++p) {
            if (graph2.indices[static_cast<std::size_t>(p)] == static_cast<std::int64_t>(r)) {
                graph2.data[static_cast<std::size_t>(p)] += 2.0;
            }
        }
    }
    chol_graph.factorize(graph2);
    std::vector<double> x_graph2 = chol_graph.solve(b_graph);
    assert(compute_residual_norm(graph2, x_graph2, b_graph) < 1e-10);

    std::cout << "[PASS] test_amd_and_sparse_cholesky (nnz_nat=" << chol_nat.nnz_factor()
              << ", nnz_amd=" << chol_amd.nnz_factor()
              << ", graph_res=" << res_graph << ")\n";
}

} // namespace

int main() {
    test_csr_ops();
    test_iterative_solvers();
    test_gmg_poisson();
    test_amd_and_sparse_cholesky();
    std::cout << "ALL NATIVE SPARSE LINALG TESTS PASSED\n";
    return 0;
}
