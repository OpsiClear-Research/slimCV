#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace slimcv::sparse {

struct CsrMatrix {
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::vector<std::int64_t> indptr;
    std::vector<std::int64_t> indices;
    std::vector<double> data;

    std::size_t nnz() const noexcept { return data.size(); }
};

struct SolveResult {
    std::vector<double> x;
    std::size_t iterations = 0;
    double residual_norm = 0.0;
    bool converged = false;
};

enum class Preconditioner {
    none,
    jacobi,
    ic0,
    amg,
};

// Build a canonical CSR matrix (sorted column indices, coalesced duplicates) from COO triplets.
CsrMatrix build_csr_from_coo(
    std::size_t rows,
    std::size_t cols,
    std::span<const std::int64_t> row_idx,
    std::span<const std::int64_t> col_idx,
    std::span<const double> vals);

// Validate and canonicalize user-provided CSR arrays (sorts column indices and coalesces duplicates).
CsrMatrix normalize_csr(
    std::size_t rows,
    std::size_t cols,
    std::span<const std::int64_t> indptr,
    std::span<const std::int64_t> indices,
    std::span<const double> vals);

// Compute CSR transpose A^T with sorted column indices.
CsrMatrix csr_transpose(const CsrMatrix& A);

// Sparse matrix-vector multiply y = A * x.
void csr_spmv(const CsrMatrix& A, std::span<const double> x, std::span<double> y);

// Sparse matrix-matrix multiply C = A * B.
CsrMatrix csr_spmm(const CsrMatrix& A, const CsrMatrix& B);

// Smoothed-aggregation / symmetric Galerkin Algebraic Multigrid preconditioner & solver.
class AmgPreconditioner {
public:
    struct Level {
        CsrMatrix A;
        CsrMatrix P;
        CsrMatrix R;
        std::vector<double> diag_inv;
    };

    AmgPreconditioner() = default;
    explicit AmgPreconditioner(
        const CsrMatrix& A,
        std::size_t max_levels = 20,
        std::size_t coarse_size = 64,
        double strength_threshold = 0.08,
        int smooth_sweeps = 1);

    void setup(
        const CsrMatrix& A,
        std::size_t max_levels = 20,
        std::size_t coarse_size = 64,
        double strength_threshold = 0.08,
        int smooth_sweeps = 1);

    // Apply one V-cycle preconditioner step: z ~ A^{-1} r.
    void apply(std::span<const double> r, std::span<double> z) const;

    // Solve A x = b using standalone AMG V-cycles.
    SolveResult solve(std::span<const double> b, std::size_t max_iter = 100, double tol = 1e-10) const;

    std::size_t num_levels() const noexcept { return levels_.size(); }
    bool empty() const noexcept { return levels_.empty(); }

private:
    void vcycle(std::size_t lvl, std::span<const double> b, std::span<double> x) const;

    std::vector<Level> levels_;
    std::vector<double> coarse_cholesky_;
    std::size_t coarse_n_ = 0;
    int smooth_sweeps_ = 1;
    bool coarse_spd_ = false;
};

// Preconditioned Conjugate Gradient for SPD systems A x = b.
SolveResult pcg_solve(
    const CsrMatrix& A,
    std::span<const double> b,
    std::size_t max_iter = 1000,
    double tol = 1e-10,
    Preconditioner precond = Preconditioner::amg);

// Preconditioned BiCGSTAB for general nonsymmetric sparse systems A x = b.
SolveResult bicgstab_solve(
    const CsrMatrix& A,
    std::span<const double> b,
    std::size_t max_iter = 1000,
    double tol = 1e-10,
    Preconditioner precond = Preconditioner::jacobi);

// Successive Over-Relaxation (omega = 1.0 corresponds to Gauss-Seidel).
SolveResult sor_solve(
    const CsrMatrix& A,
    std::span<const double> b,
    double omega = 1.0,
    std::size_t max_iter = 1000,
    double tol = 1e-10);

// Graph-colored Red-Black Gauss-Seidel solver for sparse systems A x = b.
SolveResult rbgs_solve(
    const CsrMatrix& A,
    std::span<const double> b,
    std::size_t max_iter = 1000,
    double tol = 1e-10);

// 2D Geometric Multigrid Poisson / screened-Poisson solver for (alpha * I - Delta) u = f.
// Uses Red-Black Gauss-Seidel smoothing, 9-point full-weighting restriction,
// bilinear prolongation, and direct coarse solve.
SolveResult gmg_poisson_2d_solve(
    std::span<const double> rhs,
    std::size_t h,
    std::size_t w,
    std::span<double> x_out,
    bool dirichlet_bc = true,
    double screened_alpha = 0.0,
    std::size_t max_vcycles = 50,
    double tol = 1e-10);

// 3D Geometric Multigrid Poisson / screened-Poisson solver for (alpha * I - Delta) u = f.
// Uses 3D 7-point Red-Black Gauss-Seidel smoothing, 27-point full-weighting restriction,
// trilinear prolongation, and direct coarse solve.
SolveResult gmg_poisson_3d_solve(
    std::span<const double> rhs,
    std::size_t d,
    std::size_t h,
    std::size_t w,
    std::span<double> x_out,
    bool dirichlet_bc = true,
    double screened_alpha = 0.0,
    std::size_t max_vcycles = 50,
    double tol = 1e-10);

// Approximate Minimum Degree (AMD) fill-reducing permutation on pattern of A + A^T.
std::vector<std::int64_t> amd_ordering(const CsrMatrix& A);

// Direct Sparse Cholesky (LL^T) solver with AMD ordering, Liu elimination tree,
// symbolic CSR pattern analysis, up-looking numeric factorization, and O(nnz(L)) solve.
class SparseCholesky {
public:
    SparseCholesky() = default;
    explicit SparseCholesky(const CsrMatrix& A, bool use_amd = true);

    void analyze(const CsrMatrix& A, bool use_amd = true);
    void factorize(const CsrMatrix& A);
    void compute(const CsrMatrix& A, bool use_amd = true);

    void solve(std::span<const double> b, std::span<double> x) const;
    std::vector<double> solve(std::span<const double> b) const;

    std::size_t size() const noexcept { return n_; }
    std::size_t nnz_factor() const noexcept { return L_.data.size() + n_; }
    const std::vector<std::int64_t>& perm() const noexcept { return perm_; }
    const std::vector<std::int64_t>& inv_perm() const noexcept { return inv_perm_; }
    const std::vector<std::int64_t>& etree() const noexcept { return etree_; }
    const CsrMatrix& factor_l() const noexcept { return L_; }
    const std::vector<double>& diag() const noexcept { return diag_; }
    bool is_analyzed() const noexcept { return analyzed_; }
    bool is_factorized() const noexcept { return factorized_; }

private:
    std::size_t n_ = 0;
    bool analyzed_ = false;
    bool factorized_ = false;
    std::vector<std::int64_t> perm_;
    std::vector<std::int64_t> inv_perm_;
    std::vector<std::int64_t> etree_;
    CsrMatrix L_;          // Strictly lower triangular part in CSR (sorted col indices j < i)
    std::vector<double> diag_; // Diagonal entries L_{ii}
};

} // namespace slimcv::sparse
