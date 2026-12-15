#include "slimcv/lie.hpp"
#include "slimcv/linalg.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("Assertion failed: " + msg);
    }
}

void check_close(double a, double b, double tol, const std::string& msg) {
    if (!(std::abs(a - b) <= tol)) {
        std::ostringstream oss;
        oss << msg << " (got " << a << ", expected " << b << ", diff=" << std::abs(a - b) << ", tol=" << tol << ")";
        throw std::runtime_error(oss.str());
    }
}

std::vector<double> matmul(const double* A, std::size_t m, std::size_t k, const double* B, std::size_t n) {
    std::vector<double> C(m * n, 0.0);
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t p = 0; p < k; ++p) {
            for (std::size_t j = 0; j < n; ++j) {
                C[i * n + j] += A[i * k + p] * B[p * n + j];
            }
        }
    }
    return C;
}

std::vector<double> transpose(const double* A, std::size_t m, std::size_t n) {
    std::vector<double> T(n * m);
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            T[j * m + i] = A[i * n + j];
        }
    }
    return T;
}

double max_abs_diff(const double* A, const double* B, std::size_t count) {
    double m = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        m = std::max(m, std::abs(A[i] - B[i]));
    }
    return m;
}

void check_orthonormal_cols(const double* Q, std::size_t m, std::size_t k, double tol, const std::string& label) {
    auto Qt = transpose(Q, m, k);
    auto QtQ = matmul(Qt.data(), k, m, Q, k);
    for (std::size_t i = 0; i < k; ++i) {
        for (std::size_t j = 0; j < k; ++j) {
            check_close(QtQ[i * k + j], (i == j) ? 1.0 : 0.0, tol, label + " orthonormality");
        }
    }
}

void test_lu_solve_det_inv() {
    std::mt19937_64 rng(1234);
    std::uniform_real_distribution<double> dist(-3.0, 3.0);

    for (std::size_t n : {1, 2, 5, 16}) {
        std::vector<double> A(n * n), B(n * 3), X(n * 3), Ainv(n * n);
        for (auto& v : A) v = dist(rng);
        for (std::size_t i = 0; i < n; ++i) A[i * n + i] += 5.0;
        for (auto& v : B) v = dist(rng);

        check(slimcv::linalg::solve(A, n, B, 3, X), "solve failed");
        auto AX = matmul(A.data(), n, n, X.data(), 3);
        check(max_abs_diff(AX.data(), B.data(), n * 3) < 1e-11, "A*X == B");

        check(slimcv::linalg::inv(A, n, Ainv), "inv failed");
        auto AAinv = matmul(A.data(), n, n, Ainv.data(), n);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
                check_close(AAinv[i * n + j], (i == j) ? 1.0 : 0.0, 1e-11, "A * inv(A) == I");
            }
        }
        double d = 0.0, dinv = 0.0;
        check(slimcv::linalg::det(A, n, d), "det failed");
        check(slimcv::linalg::det(Ainv, n, dinv), "det(inv) failed");
        check_close(d * dinv, 1.0, 1e-10, "det(A)*det(inv(A)) == 1");
    }

    // Singular matrix handling.
    std::vector<double> S = {1.0, 2.0, 2.0, 4.0};
    std::vector<double> b = {1.0, 2.0}, x(2), Sinv(4);
    check(!slimcv::linalg::solve(S, 2, b, 1, x), "singular solve should return false");
    check(!slimcv::linalg::inv(S, 2, Sinv), "singular inv should return false");
    double sd = -1.0;
    check(slimcv::linalg::det(S, 2, sd), "det on singular matrix should succeed");
    check_close(sd, 0.0, 1e-14, "det(singular) == 0");

    // Rectangular LU: A = P * L * U for m > n, m == n, m < n.
    for (auto [m, n] : std::vector<std::pair<std::size_t, std::size_t>>{{6, 4}, {4, 4}, {4, 6}}) {
        std::vector<double> M(m * n);
        for (auto& v : M) v = dist(rng);
        const std::size_t k = std::min(m, n);
        std::vector<double> P(m * m), L(m * k), U(k * n);
        check(slimcv::linalg::lu(M, m, n, P, L, U), "rectangular lu failed");
        auto LU = matmul(L.data(), m, k, U.data(), n);
        auto PLU = matmul(P.data(), m, m, LU.data(), n);
        check(max_abs_diff(PLU.data(), M.data(), m * n) < 1e-11, "P*L*U == A");
    }

    // A cyclic permutation forces successive row swaps. Both row widths
    // leave partial vector tiles, and the factors and RHS are overwritten in place.
    constexpr std::size_t n = 18, nrhs = 13;
    std::vector<double> A(n * n), expected(n * nrhs);
    for (auto& v : A) v = dist(rng);
    for (std::size_t i = 0; i < n; ++i) A[i * n + (i + 1) % n] += 64.0;
    for (auto& v : expected) v = dist(rng);
    auto rhs = matmul(A.data(), n, n, expected.data(), nrhs);
    std::vector<std::size_t> piv(n);
    int sign = 0;
    check(slimcv::linalg::lu_factor(A, n, A, piv, &sign), "in-place LU failed");
    check(sign == -1, "cyclic pivot parity");
    check(slimcv::linalg::lu_solve(A, piv, n, rhs, nrhs, rhs), "in-place LU solve failed");
    for (std::size_t i = 0; i < rhs.size(); ++i)
        check_close(rhs[i], expected[i], 1e-11, "in-place pivoted solve");
}

void test_cholesky_and_ldlt() {
    std::mt19937_64 rng(5678);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    const std::size_t n = 8;
    std::vector<double> G(n * n);
    for (auto& v : G) v = dist(rng);
    auto Gt = transpose(G.data(), n, n);
    auto A = matmul(G.data(), n, n, Gt.data(), n);
    for (std::size_t i = 0; i < n; ++i) A[i * n + i] += 2.0;

    std::vector<double> L(n * n), U(n * n);
    check(slimcv::linalg::cholesky(A, n, L, false), "cholesky lower failed");
    check(slimcv::linalg::cholesky(A, n, U, true), "cholesky upper failed");
    auto Lt = transpose(L.data(), n, n);
    auto LLt = matmul(L.data(), n, n, Lt.data(), n);
    check(max_abs_diff(LLt.data(), A.data(), n * n) < 1e-12, "L*L^T == A");
    auto Ut = transpose(U.data(), n, n);
    auto UtU = matmul(Ut.data(), n, n, U.data(), n);
    check(max_abs_diff(UtU.data(), A.data(), n * n) < 1e-12, "U^T*U == A");

    std::vector<double> B(n * 2), X(n * 2);
    for (auto& v : B) v = dist(rng);
    check(slimcv::linalg::cholesky_solve(L, n, B, 2, X), "cholesky_solve failed");
    auto AX = matmul(A.data(), n, n, X.data(), 2);
    check(max_abs_diff(AX.data(), B.data(), n * 2) < 1e-11, "cholesky_solve A*X == B");

    // Non-SPD rejection.
    std::vector<double> NotSPD = {1.0, 2.0, 2.0, 1.0};
    std::vector<double> Lbad(4);
    check(!slimcv::linalg::cholesky(NotSPD, 2, Lbad), "non-SPD cholesky should fail");

    // Symmetric indefinite LDL^T (zero diagonal, 2x2 Bunch-Kaufman pivots).
    std::vector<double> Indef = {
        0.0,  1.0,  2.0, -0.5,
        1.0,  0.0, -1.0,  3.0,
        2.0, -1.0,  0.0,  1.5,
       -0.5,  3.0,  1.5,  0.0
    };
    const std::size_t m = 4;
    std::vector<double> L_ldlt(m * m), D_ldlt(m * m);
    std::vector<std::size_t> perm(m);
    check(slimcv::linalg::ldlt(Indef, m, L_ldlt, D_ldlt, perm), "ldlt indefinite failed");
    auto Lt_ind = transpose(L_ldlt.data(), m, m);
    auto LD = matmul(L_ldlt.data(), m, m, D_ldlt.data(), m);
    auto LDLt = matmul(LD.data(), m, m, Lt_ind.data(), m);
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < m; ++j) {
            check_close(LDLt[i * m + j], Indef[perm[i] * m + perm[j]], 1e-12, "P*A*P^T == L*D*L^T");
        }
    }
    std::vector<double> bindef = {1.0, -2.0, 3.0, 4.0}, xindef(m);
    check(slimcv::linalg::ldlt_solve(L_ldlt, D_ldlt, perm, m, bindef, 1, xindef), "ldlt_solve failed");
    auto Ax_ind = matmul(Indef.data(), m, m, xindef.data(), 1);
    check(max_abs_diff(Ax_ind.data(), bindef.data(), m) < 1e-11, "ldlt_solve A*x == b");
}

void test_qr_svd_lstsq_pinv_nullspace() {
    std::mt19937_64 rng(999);
    std::uniform_real_distribution<double> dist(-2.0, 2.0);

    // QR across square, tall, wide.
    for (auto [m, n] : std::vector<std::pair<std::size_t, std::size_t>>{{7, 4}, {5, 5}, {4, 7}}) {
        std::vector<double> A(m * n);
        for (auto& v : A) v = dist(rng);
        const std::size_t k = std::min(m, n);
        std::vector<double> Qr(m * k), Rr(k * n);
        check(slimcv::linalg::qr(A, m, n, Qr, Rr, false), "qr reduced failed");
        check_orthonormal_cols(Qr.data(), m, k, 1e-12, "qr reduced Q");
        auto AR = matmul(Qr.data(), m, k, Rr.data(), n);
        check(max_abs_diff(AR.data(), A.data(), m * n) < 1e-12, "qr reduced Q*R == A");

        std::vector<double> Qf(m * m), Rf(m * n);
        check(slimcv::linalg::qr(A, m, n, Qf, Rf, true), "qr complete failed");
        check_orthonormal_cols(Qf.data(), m, m, 1e-12, "qr complete Q");
        auto AF = matmul(Qf.data(), m, m, Rf.data(), n);
        check(max_abs_diff(AF.data(), A.data(), m * n) < 1e-12, "qr complete Q*R == A");
    }

    // SVD across square, tall (including m > 2n), wide, rank-deficient, zero, 1x1.
    for (auto [m, n] : std::vector<std::pair<std::size_t, std::size_t>>{{1, 1}, {6, 6}, {9, 4}, {20, 5}, {4, 9}}) {
        std::vector<double> A(m * n);
        for (auto& v : A) v = dist(rng);
        const std::size_t k = std::min(m, n);
        std::vector<double> U(m * m), S(k), Vt(n * n);
        check(slimcv::linalg::svd(A, m, n, U, S, Vt, true), "svd full failed");
        check_orthonormal_cols(U.data(), m, m, 1e-11, "svd full U");
        auto V = transpose(Vt.data(), n, n);
        check_orthonormal_cols(V.data(), n, n, 1e-11, "svd full V");
        for (std::size_t i = 0; i + 1 < k; ++i) {
            check(S[i] >= S[i + 1] && S[i + 1] >= 0.0, "singular values descending non-negative");
        }
        std::vector<double> Sig(m * n, 0.0);
        for (std::size_t i = 0; i < k; ++i) Sig[i * n + i] = S[i];
        auto US = matmul(U.data(), m, m, Sig.data(), n);
        auto USVt = matmul(US.data(), m, n, Vt.data(), n);
        const double diff = max_abs_diff(USVt.data(), A.data(), m * n);
        if (!(diff < 1e-11)) {
            std::ostringstream oss;
            oss << "U*S*Vt == A failed for m=" << m << " n=" << n << " diff=" << diff;
            throw std::runtime_error(oss.str());
        }

        // Thin SVD.
        std::vector<double> Ut(m * k), St(k), Vtt(k * n);
        check(slimcv::linalg::svd(A, m, n, Ut, St, Vtt, false), "svd thin failed");
        for (std::size_t i = 0; i < k; ++i) check_close(S[i], St[i], 1e-12, "svd thin S matches full");
    }

    // Rank-deficient matrix (rank 2 in 6x5) + pinv + lstsq + nullspace.
    std::vector<double> Lf(6 * 2), Rf(2 * 5);
    for (auto& v : Lf) v = dist(rng);
    for (auto& v : Rf) v = dist(rng);
    auto Rank2 = matmul(Lf.data(), 6, 2, Rf.data(), 5);
    std::vector<double> Pinv(5 * 6);
    check(slimcv::linalg::pinv(Rank2, 6, 5, Pinv), "pinv failed");
    auto A_Ap = matmul(Rank2.data(), 6, 5, Pinv.data(), 6);
    auto A_Ap_A = matmul(A_Ap.data(), 6, 6, Rank2.data(), 5);
    check(max_abs_diff(A_Ap_A.data(), Rank2.data(), 6 * 5) < 1e-11, "A * A+ * A == A");
    auto Ap_A = matmul(Pinv.data(), 5, 6, Rank2.data(), 5);
    auto Ap_A_Ap = matmul(Ap_A.data(), 5, 5, Pinv.data(), 6);
    check(max_abs_diff(Ap_A_Ap.data(), Pinv.data(), 5 * 6) < 1e-11, "A+ * A * A+ == A+");

    std::vector<double> null_basis;
    std::size_t nullity = 0;
    check(slimcv::linalg::nullspace(Rank2, 6, 5, null_basis, nullity), "nullspace failed");
    check(nullity == 3, "expected nullity == 3 for rank-2 6x5 matrix");
    check_orthonormal_cols(null_basis.data(), 5, nullity, 1e-12, "nullspace basis");
    auto AN = matmul(Rank2.data(), 6, 5, null_basis.data(), nullity);
    for (double v : AN) check_close(v, 0.0, 1e-11, "A * N == 0");

    // Underdetermined lstsq: minimum norm check (A*x = b, x orthogonal to nullspace).
    std::vector<double> Under(3 * 5);
    for (auto& v : Under) v = dist(rng);
    std::vector<double> bu = {1.0, -2.0, 0.5}, xu(5);
    std::size_t urank = 0;
    check(slimcv::linalg::lstsq(Under, 3, 5, bu, 1, xu, -1.0, &urank), "underdetermined lstsq failed");
    check(urank == 3, "underdetermined rank == 3");
    auto Axu = matmul(Under.data(), 3, 5, xu.data(), 1);
    check(max_abs_diff(Axu.data(), bu.data(), 3) < 1e-11, "underdetermined A*x == b");
    std::vector<double> unull;
    std::size_t unullity = 0;
    check(slimcv::linalg::nullspace(Under, 3, 5, unull, unullity), "underdetermined nullspace failed");
    auto NtX = matmul(transpose(unull.data(), 5, unullity).data(), unullity, 5, xu.data(), 1);
    for (double v : NtX) check_close(v, 0.0, 1e-11, "minimum norm x orthogonal to nullspace");
}

void test_eigh_and_poly_roots() {
    std::mt19937_64 rng(777);
    std::uniform_real_distribution<double> dist(-2.0, 2.0);
    const std::size_t n = 10;
    std::vector<double> M(n * n);
    for (auto& v : M) v = dist(rng);
    std::vector<double> Sym(n * n);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            Sym[i * n + j] = 0.5 * (M[i * n + j] + M[j * n + i]);
        }
    }
    std::vector<double> W(n), V(n * n);
    check(slimcv::linalg::eigh(Sym, n, W, V, true), "eigh failed");
    check_orthonormal_cols(V.data(), n, n, 1e-11, "eigh eigenvectors");
    for (std::size_t i = 0; i + 1 < n; ++i) {
        check(W[i] <= W[i + 1], "eigh eigenvalues sorted ascending");
    }
    auto AV = matmul(Sym.data(), n, n, V.data(), n);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            check_close(AV[i * n + j], V[i * n + j] * W[j], 1e-10, "A*V == V*diag(W)");
        }
    }

    // Polynomial roots: (x - 1)(x + 2)(x^2 + 1)(x - 0) = x^5 + x^4 - x^3 + x^2 - 2x
    std::vector<double> coeffs = {1.0, 1.0, -1.0, 1.0, -2.0, 0.0};
    auto roots = slimcv::linalg::poly_roots(coeffs);
    check(roots.size() == 5, "poly_roots count");
    for (const auto& z : roots) {
        std::complex<double> p = 0.0;
        for (double c : coeffs) p = p * z + c;
        check(std::abs(p) < 1e-10, "poly_roots residual");
    }
}

void test_lie_so3_se3_quat() {
    const double pi = std::acos(-1.0);
    std::vector<double> angles = {0.0, 1e-10, 1e-4, 1.2, pi - 1e-7, pi};
    const double axis[3] = {1.0 / std::sqrt(14.0), -2.0 / std::sqrt(14.0), 3.0 / std::sqrt(14.0)};

    for (double theta : angles) {
        double w[3] = {theta * axis[0], theta * axis[1], theta * axis[2]};
        double R[9], w_rec[3];
        slimcv::lie::so3_exp(w, R);
        slimcv::lie::so3_log(R, w_rec);

        // Verify R is in SO(3).
        check_orthonormal_cols(R, 3, 3, 1e-12, "so3_exp orthogonality");
        double detR = 0.0;
        check(slimcv::linalg::det(R, 3, detR), "det(R)");
        check_close(detR, 1.0, 1e-12, "det(R) == 1");

        // Verify exp(log(R)) == R and norm matches theta.
        double R_rec[9];
        slimcv::lie::so3_exp(w_rec, R_rec);
        check(max_abs_diff(R, R_rec, 9) < 1e-11, "exp(so3_log(R)) == R");
        if (theta < pi - 1e-12) {
            check(max_abs_diff(w, w_rec, 3) < 1e-9, "so3_log(so3_exp(w)) == w");
        } else {
            const double norm_rec = std::sqrt(w_rec[0]*w_rec[0] + w_rec[1]*w_rec[1] + w_rec[2]*w_rec[2]);
            check_close(norm_rec, pi, 1e-11, "theta == pi norm");
        }

        // Jacobians: J_l * J_l_inv == I, J_r * J_r_inv == I, J_r == J_l^T.
        double Jl[9], Jl_inv[9], Jr[9], Jr_inv[9];
        slimcv::lie::so3_left_jacobian(w, Jl);
        slimcv::lie::so3_left_jacobian_inv(w, Jl_inv);
        slimcv::lie::so3_right_jacobian(w, Jr);
        slimcv::lie::so3_right_jacobian_inv(w, Jr_inv);
        auto Jl_prod = matmul(Jl, 3, 3, Jl_inv, 3);
        auto Jr_prod = matmul(Jr, 3, 3, Jr_inv, 3);
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                check_close(Jl_prod[i * 3 + j], (i == j) ? 1.0 : 0.0, 1e-11, "Jl * Jl_inv == I");
                check_close(Jr_prod[i * 3 + j], (i == j) ? 1.0 : 0.0, 1e-11, "Jr * Jr_inv == I");
                check_close(Jr[i * 3 + j], Jl[j * 3 + i], 1e-12, "Jr == Jl^T");
            }
        }

        // SE(3) exp / log / inverse / compose / adjoint.
        double xi[6] = {0.4, -1.2, 0.7, w[0], w[1], w[2]};
        double T[16], T_inv[16], T_rec[16], xi_rec[6];
        slimcv::lie::se3_exp(xi, T);
        slimcv::lie::se3_log(T, xi_rec);
        slimcv::lie::se3_exp(xi_rec, T_rec);
        check(max_abs_diff(T, T_rec, 16) < 1e-11, "se3 exp(log(T)) == T");
        if (theta < pi - 1e-12) {
            check(max_abs_diff(xi, xi_rec, 6) < 1e-9, "se3 log(exp(xi)) == xi");
        }
        slimcv::lie::se3_inverse(T, T_inv);
        double I4[16];
        slimcv::lie::se3_compose(T, T_inv, I4);
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                check_close(I4[i * 4 + j], (i == j) ? 1.0 : 0.0, 1e-12, "T * T_inv == I4");
            }
        }
    }

    // SE(3) adjoint identity: exp(Ad_T * eta) == T * exp(eta) * T^-1.
    double xi_t[6] = {1.1, -0.5, 2.3, 0.3, -0.4, 0.6};
    double eta[6] = {-0.2, 0.8, 0.1, 0.25, 0.15, -0.35};
    double T[16], T_inv[16], Ad[36], E[16], TE[16], TETinv[16], Ad_eta[6], E_ad[16];
    slimcv::lie::se3_exp(xi_t, T);
    slimcv::lie::se3_inverse(T, T_inv);
    slimcv::lie::se3_adjoint(T, Ad);
    slimcv::lie::se3_exp(eta, E);
    slimcv::lie::se3_compose(T, E, TE);
    slimcv::lie::se3_compose(TE, T_inv, TETinv);
    auto Ad_eta_vec = matmul(Ad, 6, 6, eta, 1);
    std::copy_n(Ad_eta_vec.data(), 6, Ad_eta);
    slimcv::lie::se3_exp(Ad_eta, E_ad);
    check(max_abs_diff(TETinv, E_ad, 16) < 1e-12, "Adjoint identity exp(Ad_T * eta) == T*exp(eta)*T^-1");

    // Quaternion roundtrips & SLERP.
    double q0[4] = {1.0, 0.0, 0.0, 0.0};
    double w1[3] = {0.7, -0.3, 0.9};
    double R1[9], q1[4], R1_rec[9];
    slimcv::lie::so3_exp(w1, R1);
    slimcv::lie::rot_to_quat(R1, q1);
    slimcv::lie::quat_to_rot(q1, R1_rec);
    check(max_abs_diff(R1, R1_rec, 9) < 1e-12, "quat_to_rot(rot_to_quat(R)) == R");

    // SLERP geodesic linearity & antipodal shortest arc.
    double q1_neg[4] = {-q1[0], -q1[1], -q1[2], -q1[3]};
    double q_mid[4], q_mid_neg[4], R_mid[9], R_half[9];
    slimcv::lie::quat_slerp(q0, q1, 0.5, q_mid);
    slimcv::lie::quat_slerp(q0, q1_neg, 0.5, q_mid_neg);
    slimcv::lie::quat_to_rot(q_mid, R_mid);
    double w1_half[3] = {0.5 * w1[0], 0.5 * w1[1], 0.5 * w1[2]};
    slimcv::lie::so3_exp(w1_half, R_half);
    check(max_abs_diff(R_mid, R_half, 9) < 1e-12, "SLERP midpoint matches half-angle rotation");
    double R_mid_neg[9];
    slimcv::lie::quat_to_rot(q_mid_neg, R_mid_neg);
    check(max_abs_diff(R_mid, R_mid_neg, 9) < 1e-12, "SLERP shortest-arc antipodal invariance");
}

}  // namespace

int main() {
    try {
        test_lu_solve_det_inv();
        test_cholesky_and_ldlt();
        test_qr_svd_lstsq_pinv_nullspace();
        test_eigh_and_poly_roots();
        test_lie_so3_se3_quat();
        std::cout << "All linalg & Lie group native C++ tests passed.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAILED: " << e.what() << "\n";
        return 1;
    }
}
