#pragma once

#include <complex>
#include <cstddef>
#include <span>
#include <vector>

namespace slimcv::linalg {

// Dense row-major linear algebra routines.
// Matrices are contiguous in row-major order: element (i, j) is at i * cols + j.
// Status-returning functions return true on success and false on singular,
// non-SPD, non-finite, or invalid inputs.

// LU factorization with partial pivoting of an n x n matrix A: P * A = L * U.
// `lu` (n * n) receives U in the upper triangle and L's strict lower multipliers below the diagonal.
// `piv` (length n) receives row swap indices (row k was swapped with row piv[k]).
// Optional `sign_out` receives +1 or -1 for the permutation parity.
bool lu_factor(const double* a, std::size_t n, double* lu, std::size_t* piv, int* sign_out = nullptr);
bool lu_factor(std::span<const double> a, std::size_t n, std::span<double> lu, std::span<std::size_t> piv, int* sign_out = nullptr);

// Rectangular LU factorization with partial pivoting of an m x n matrix A: A = P * L * U.
// Let k = min(m, n). P is m x m permutation, L is m x k unit lower trapezoidal, U is k x n upper trapezoidal.
bool lu(const double* a, std::size_t m, std::size_t n, double* p_mat, double* l_mat, double* u_mat);
bool lu(std::span<const double> a, std::size_t m, std::size_t n, std::span<double> p_mat, std::span<double> l_mat, std::span<double> u_mat);
bool lu(const float* a, std::size_t m, std::size_t n, float* p_mat, float* l_mat, float* u_mat);

// Solve A * X = B using precomputed LU factors (n x n, B is n x nrhs, X is n x nrhs).
bool lu_solve(const double* lu, const std::size_t* piv, std::size_t n, const double* b, std::size_t nrhs, double* x);
bool lu_solve(std::span<const double> lu, std::span<const std::size_t> piv, std::size_t n, std::span<const double> b, std::size_t nrhs, std::span<double> x);

// Direct linear system solve A * X = B (n x n, B is n x nrhs, X is n x nrhs).
bool solve(const double* a, std::size_t n, const double* b, std::size_t nrhs, double* x);
bool solve(std::span<const double> a, std::size_t n, std::span<const double> b, std::size_t nrhs, std::span<double> x);
bool solve(const float* a, std::size_t n, const float* b, std::size_t nrhs, float* x);

// Determinant of square n x n matrix A via LU with partial pivoting.
bool det(const double* a, std::size_t n, double& out);
bool det(std::span<const double> a, std::size_t n, double& out);
double det(std::span<const double> a, std::size_t n);

// Matrix inverse of square n x n matrix A into `a_inv` (n x n).
bool inv(const double* a, std::size_t n, double* a_inv);
bool inv(std::span<const double> a, std::size_t n, std::span<double> a_inv);
bool inv(const float* a, std::size_t n, float* a_inv);

// Cholesky decomposition: A = L * L^T (lower triangular L, n x n) or U^T * U if `upper == true`.
// Returns false if A is not symmetric positive definite.
bool cholesky(const double* a, std::size_t n, double* factor, bool upper = false);
bool cholesky(std::span<const double> a, std::size_t n, std::span<double> factor, bool upper = false);
bool cholesky(const float* a, std::size_t n, float* factor, bool upper = false);

// Solve A * X = B given lower-triangular Cholesky factor L (A = L * L^T).
bool cholesky_solve(const double* l_mat, std::size_t n, const double* b, std::size_t nrhs, double* x);
bool cholesky_solve(std::span<const double> l_mat, std::size_t n, std::span<const double> b, std::size_t nrhs, std::span<double> x);

// Symmetric indefinite LDL^T factorization with Bunch-Kaufman partial pivoting:
// P * A * P^T = L * D * L^T, where L is unit lower triangular (n x n),
// D is block-diagonal with 1x1 and 2x2 symmetric blocks (stored in n x n `d_mat`),
// and `perm` (length n) maps row i of P*A*P^T to row perm[i] of A.
bool ldlt(const double* a, std::size_t n, double* l_mat, double* d_mat, std::size_t* perm);
bool ldlt(std::span<const double> a, std::size_t n, std::span<double> l_mat, std::span<double> d_mat, std::span<std::size_t> perm);

// Solve A * X = B using precomputed Bunch-Kaufman LDL^T factors.
bool ldlt_solve(const double* l_mat, const double* d_mat, const std::size_t* perm, std::size_t n,
                const double* b, std::size_t nrhs, double* x);
bool ldlt_solve(std::span<const double> l_mat, std::span<const double> d_mat, std::span<const std::size_t> perm,
                std::size_t n, std::span<const double> b, std::size_t nrhs, std::span<double> x);

// Householder QR factorization of m x n matrix A: A = Q * R.
// If full == false (reduced): k = min(m, n), Q is m x k, R is k x n.
// If full == true  (complete): Q is m x m, R is m x n.
bool qr(const double* a, std::size_t m, std::size_t n, double* q_mat, double* r_mat, bool full = false);
bool qr(std::span<const double> a, std::size_t m, std::size_t n, std::span<double> q_mat, std::span<double> r_mat, bool full = false);
bool qr(const float* a, std::size_t m, std::size_t n, float* q_mat, float* r_mat, bool full = false);

// QR least-squares solve for full-column-rank A (m >= n): min ||A * X - B||_2.
bool qr_solve(const double* a, std::size_t m, std::size_t n, const double* b, std::size_t nrhs, double* x);
bool qr_solve(std::span<const double> a, std::size_t m, std::size_t n, std::span<const double> b, std::size_t nrhs, std::span<double> x);

// Singular Value Decomposition: A (m x n) = U * diag(S) * Vt.
// `s_vec` has length k = min(m, n), sorted descending non-negative.
// If full_matrices == false: U is m x k, Vt is k x n.
// If full_matrices == true:  U is m x m, Vt is n x n.
bool svd(const double* a, std::size_t m, std::size_t n, double* u_mat, double* s_vec, double* vt_mat, bool full_matrices = true);
bool svd(std::span<const double> a, std::size_t m, std::size_t n, std::span<double> u_mat, std::span<double> s_vec, std::span<double> vt_mat, bool full_matrices = true);
bool svd(const float* a, std::size_t m, std::size_t n, float* u_mat, float* s_vec, float* vt_mat, bool full_matrices = true);

// Minimum-norm least-squares solver for m x n A and m x nrhs B (output X is n x nrhs).
// Handles overdetermined (m > n), underdetermined (m < n), and rank-deficient matrices via QR/SVD.
// If rcond < 0, uses default max(m, n) * eps.
bool lstsq(const double* a, std::size_t m, std::size_t n, const double* b, std::size_t nrhs,
           double* x, double rcond = -1.0, std::size_t* rank_out = nullptr, double* s_out = nullptr);
bool lstsq(std::span<const double> a, std::size_t m, std::size_t n, std::span<const double> b, std::size_t nrhs,
           std::span<double> x, double rcond = -1.0, std::size_t* rank_out = nullptr, std::span<double> s_out = {});
bool lstsq(const float* a, std::size_t m, std::size_t n, const float* b, std::size_t nrhs,
           float* x, float rcond = -1.0f, std::size_t* rank_out = nullptr, float* s_out = nullptr);

// Moore-Penrose pseudoinverse of m x n matrix A into n x m matrix A_pinv.
// Singular values <= rcond * max(S) are zeroed (if rcond < 0, uses max(m, n) * eps).
bool pinv(const double* a, std::size_t m, std::size_t n, double* a_pinv, double rcond = -1.0);
bool pinv(std::span<const double> a, std::size_t m, std::size_t n, std::span<double> a_pinv, double rcond = -1.0);
bool pinv(const float* a, std::size_t m, std::size_t n, float* a_pinv, float rcond = -1.0f);

// Orthonormal basis for the right nullspace of m x n matrix A.
// `basis_out` receives row-major n x nullity_out matrix whose columns span ker(A).
bool nullspace(const double* a, std::size_t m, std::size_t n, std::vector<double>& basis_out, std::size_t& nullity_out, double rcond = -1.0);
bool nullspace(std::span<const double> a, std::size_t m, std::size_t n, std::vector<double>& basis_out, std::size_t& nullity_out, double rcond = -1.0);

// Real symmetric eigendecomposition: A (n x n) = V * diag(W) * V^T.
// `w_vec` (length n) receives eigenvalues sorted ascending.
// `v_mat` (n x n) receives orthonormal eigenvectors as columns (column j corresponds to w_vec[j]).
// Reads lower triangle when `lower == true`, upper triangle when `lower == false`.
bool eigh(const double* a, std::size_t n, double* w_vec, double* v_mat, bool lower = true);
bool eigh(std::span<const double> a, std::size_t n, std::span<double> w_vec, std::span<double> v_mat, bool lower = true);
bool eigh(const float* a, std::size_t n, float* w_vec, float* v_mat, bool lower = true);

// Roots of polynomial coeffs[0]*x^d + coeffs[1]*x^(d-1) + ... + coeffs[d] = 0
// via companion matrix balancing and Francis double-shift QR.
std::vector<std::complex<double>> poly_roots(std::span<const double> coeffs);

}  // namespace slimcv::linalg
