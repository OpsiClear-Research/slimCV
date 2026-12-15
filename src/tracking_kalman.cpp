#include "slimcv/tracking.hpp"
#include "slimcv/linalg.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace slimcv::tracking {
namespace {

std::vector<double> make_identity(std::size_t n) {
    std::vector<double> mat(n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        mat[i * n + i] = 1.0;
    }
    return mat;
}

void symmetrize(double* mat, std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = i + 1; j < n; ++j) {
            const double avg = 0.5 * (mat[i * n + j] + mat[j * n + i]);
            mat[i * n + j] = avg;
            mat[j * n + i] = avg;
        }
    }
}

void check_finite(const double* data, std::size_t n, const char* name) {
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(data[i])) {
            throw std::invalid_argument(std::string(name) + " contains non-finite values");
        }
    }
}

// C (rA x cB) = A (rA x cA) * B (cA x cB)
void matmul(const double* A, std::size_t rA, std::size_t cA,
            const double* B, std::size_t cB, double* C) noexcept {
    for (std::size_t i = 0; i < rA; ++i) {
        double* ci = C + i * cB;
        std::fill(ci, ci + cB, 0.0);
        const double* ai = A + i * cA;
        for (std::size_t k = 0; k < cA; ++k) {
            const double aik = ai[k];
            const double* bk = B + k * cB;
            for (std::size_t j = 0; j < cB; ++j) {
                ci[j] += aik * bk[j];
            }
        }
    }
}

// C (rA x rB) = A (rA x c) * B^T (c x rB), where B is rB x c
void matmul_ABt(const double* A, std::size_t rA, std::size_t c,
                const double* B, std::size_t rB, double* C) noexcept {
    for (std::size_t i = 0; i < rA; ++i) {
        const double* ai = A + i * c;
        double* ci = C + i * rB;
        for (std::size_t j = 0; j < rB; ++j) {
            const double* bj = B + j * c;
            double sum = 0.0;
            for (std::size_t k = 0; k < c; ++k) {
                sum += ai[k] * bj[k];
            }
            ci[j] = sum;
        }
    }
}

void solve_psd_system(const double* S, std::size_t m,
                      const double* B, std::size_t nrhs, double* X) {
    std::vector<double> S_sym(S, S + m * m);
    symmetrize(S_sym.data(), m);
    std::vector<double> L(m * m, 0.0);
    if (slimcv::linalg::cholesky(S_sym.data(), m, L.data(), false)) {
        if (slimcv::linalg::cholesky_solve(L.data(), m, B, nrhs, X)) {
            return;
        }
    }
    if (!slimcv::linalg::solve(S_sym.data(), m, B, nrhs, X)) {
        throw std::runtime_error("Innovation covariance matrix S is singular or non-finite");
    }
}

// P <- F * P * F^T + Q, symmetrized.
void propagate_covariance(std::size_t nx, std::vector<double>& P,
                          const double* F, const double* Q) {
    std::vector<double> FP(nx * nx, 0.0);
    matmul(F, nx, nx, P.data(), nx, FP.data());
    std::vector<double> P_next(nx * nx, 0.0);
    matmul_ABt(FP.data(), nx, nx, F, nx, P_next.data());
    for (std::size_t i = 0; i < nx * nx; ++i) {
        P_next[i] += Q[i];
    }
    symmetrize(P_next.data(), nx);
    P.swap(P_next);
}

// Joseph-form PSD-preserving measurement update:
// y = z - h_or_Hx (passed in),
// S = H P H^T + R,
// K = P H^T S^{-1},
// x += K y,
// P = (I - K H) P (I - K H)^T + K R K^T.
void joseph_update(std::size_t nx, std::size_t nz,
                   std::vector<double>& x, std::vector<double>& P,
                   const double* y, const double* H, const double* R) {
    // HP = H (nz x nx) * P (nx x nx) -> nz x nx
    std::vector<double> HP(nz * nx, 0.0);
    matmul(H, nz, nx, P.data(), nx, HP.data());

    // S = HP * H^T + R -> nz x nz
    std::vector<double> S(nz * nz, 0.0);
    matmul_ABt(HP.data(), nz, nx, H, nz, S.data());
    for (std::size_t i = 0; i < nz * nz; ++i) {
        S[i] += R[i];
    }
    symmetrize(S.data(), nz);

    // Solve S * K^T = HP (where P is symmetric so (HP)^T = P H^T)
    std::vector<double> Kt(nz * nx, 0.0);
    solve_psd_system(S.data(), nz, HP.data(), nx, Kt.data());

    // Transpose Kt (nz x nx) -> K (nx x nz)
    std::vector<double> K(nx * nz, 0.0);
    for (std::size_t i = 0; i < nx; ++i) {
        for (std::size_t j = 0; j < nz; ++j) {
            K[i * nz + j] = Kt[j * nx + i];
        }
    }

    // x += K * y
    for (std::size_t i = 0; i < nx; ++i) {
        double dx = 0.0;
        const double* ki = K.data() + i * nz;
        for (std::size_t j = 0; j < nz; ++j) {
            dx += ki[j] * y[j];
        }
        x[i] += dx;
    }

    // A = I - K * H (nx x nx)
    std::vector<double> A(nx * nx, 0.0);
    matmul(K.data(), nx, nz, H, nx, A.data());
    for (std::size_t i = 0; i < nx * nx; ++i) {
        A[i] = -A[i];
    }
    for (std::size_t i = 0; i < nx; ++i) {
        A[i * nx + i] += 1.0;
    }

    // AP = A * P -> nx x nx, then APA^T = AP * A^T -> nx x nx
    std::vector<double> AP(nx * nx, 0.0);
    matmul(A.data(), nx, nx, P.data(), nx, AP.data());
    std::vector<double> P_new(nx * nx, 0.0);
    matmul_ABt(AP.data(), nx, nx, A.data(), nx, P_new.data());

    // KR = K * R -> nx x nz, then KRK^T = KR * K^T -> nx x nx
    std::vector<double> KR(nx * nz, 0.0);
    matmul(K.data(), nx, nz, R, nz, KR.data());
    std::vector<double> KRKt(nx * nx, 0.0);
    matmul_ABt(KR.data(), nx, nz, K.data(), nx, KRKt.data());

    for (std::size_t i = 0; i < nx * nx; ++i) {
        P_new[i] += KRKt[i];
    }
    symmetrize(P_new.data(), nx);
    P.swap(P_new);
}

void validate_dims(std::size_t dim_x, std::size_t dim_z) {
    if (dim_x == 0 || dim_z == 0) {
        throw std::invalid_argument("dim_x and dim_z must be positive");
    }
}

} // namespace

// ---------------- KalmanFilter ----------------

KalmanFilter::KalmanFilter(std::size_t dim_x, std::size_t dim_z)
    : dim_x_(dim_x),
      dim_z_(dim_z),
      x_(dim_x, 0.0),
      P_(make_identity(dim_x)),
      F_(make_identity(dim_x)),
      H_(dim_z * dim_x, 0.0),
      Q_(make_identity(dim_x)),
      R_(make_identity(dim_z)) {
    validate_dims(dim_x, dim_z);
}

void KalmanFilter::predict(const double* F_override, const double* Q_override) {
    const double* F_use = F_override ? F_override : F_.data();
    const double* Q_use = Q_override ? Q_override : Q_.data();
    check_finite(F_use, dim_x_ * dim_x_, "F");
    check_finite(Q_use, dim_x_ * dim_x_, "Q");
    check_finite(x_.data(), dim_x_, "x");
    check_finite(P_.data(), dim_x_ * dim_x_, "P");

    std::vector<double> x_next(dim_x_, 0.0);
    matmul(F_use, dim_x_, dim_x_, x_.data(), 1, x_next.data());
    x_.swap(x_next);

    propagate_covariance(dim_x_, P_, F_use, Q_use);
}

void KalmanFilter::update(const double* z, const double* H_override, const double* R_override) {
    if (!z) throw std::invalid_argument("z must not be null");
    const double* H_use = H_override ? H_override : H_.data();
    const double* R_use = R_override ? R_override : R_.data();
    check_finite(z, dim_z_, "z");
    check_finite(H_use, dim_z_ * dim_x_, "H");
    check_finite(R_use, dim_z_ * dim_z_, "R");
    check_finite(x_.data(), dim_x_, "x");
    check_finite(P_.data(), dim_x_ * dim_x_, "P");

    std::vector<double> Hx(dim_z_, 0.0);
    matmul(H_use, dim_z_, dim_x_, x_.data(), 1, Hx.data());
    std::vector<double> y(dim_z_, 0.0);
    for (std::size_t i = 0; i < dim_z_; ++i) {
        y[i] = z[i] - Hx[i];
    }

    joseph_update(dim_x_, dim_z_, x_, P_, y.data(), H_use, R_use);
}

// ---------------- ExtendedKalmanFilter ----------------

ExtendedKalmanFilter::ExtendedKalmanFilter(std::size_t dim_x, std::size_t dim_z)
    : dim_x_(dim_x),
      dim_z_(dim_z),
      x_(dim_x, 0.0),
      P_(make_identity(dim_x)),
      Q_(make_identity(dim_x)),
      R_(make_identity(dim_z)) {
    validate_dims(dim_x, dim_z);
}

void ExtendedKalmanFilter::predict(const double* x_next, const double* F, const double* Q_override) {
    if (!x_next) throw std::invalid_argument("x_next must not be null");
    if (!F) throw std::invalid_argument("F must not be null");
    const double* Q_use = Q_override ? Q_override : Q_.data();
    check_finite(x_next, dim_x_, "x_next");
    check_finite(F, dim_x_ * dim_x_, "F");
    check_finite(Q_use, dim_x_ * dim_x_, "Q");
    check_finite(P_.data(), dim_x_ * dim_x_, "P");

    std::copy(x_next, x_next + dim_x_, x_.begin());
    propagate_covariance(dim_x_, P_, F, Q_use);
}

void ExtendedKalmanFilter::update(const double* z, const double* h_z, const double* H, const double* R_override) {
    if (!z) throw std::invalid_argument("z must not be null");
    if (!h_z) throw std::invalid_argument("h_z must not be null");
    if (!H) throw std::invalid_argument("H must not be null");
    const double* R_use = R_override ? R_override : R_.data();
    check_finite(z, dim_z_, "z");
    check_finite(h_z, dim_z_, "h_z");
    check_finite(H, dim_z_ * dim_x_, "H");
    check_finite(R_use, dim_z_ * dim_z_, "R");
    check_finite(x_.data(), dim_x_, "x");
    check_finite(P_.data(), dim_x_ * dim_x_, "P");

    std::vector<double> y(dim_z_, 0.0);
    for (std::size_t i = 0; i < dim_z_; ++i) {
        y[i] = z[i] - h_z[i];
    }

    joseph_update(dim_x_, dim_z_, x_, P_, y.data(), H, R_use);
}

// ---------------- UnscentedKalmanFilter ----------------

UnscentedKalmanFilter::UnscentedKalmanFilter(
    std::size_t dim_x,
    std::size_t dim_z,
    double alpha,
    double beta,
    double kappa)
    : dim_x_(dim_x),
      dim_z_(dim_z),
      alpha_(alpha),
      beta_(beta),
      kappa_(kappa),
      lambda_(0.0),
      x_(dim_x, 0.0),
      P_(make_identity(dim_x)),
      Q_(make_identity(dim_x)),
      R_(make_identity(dim_z)),
      wm_(2 * dim_x + 1, 0.0),
      wc_(2 * dim_x + 1, 0.0) {
    validate_dims(dim_x, dim_z);
    if (!std::isfinite(alpha) || alpha <= 0.0) {
        throw std::invalid_argument("alpha must be positive and finite");
    }
    if (!std::isfinite(beta) || !std::isfinite(kappa)) {
        throw std::invalid_argument("beta and kappa must be finite");
    }
    const double n = static_cast<double>(dim_x_);
    const double n_plus_kappa = n + kappa_;
    if (n_plus_kappa <= 0.0) {
        throw std::invalid_argument("dim_x + kappa must be positive");
    }
    lambda_ = alpha_ * alpha_ * n_plus_kappa - n;
    const double denom = n + lambda_; // == alpha^2 * (n + kappa) > 0
    wm_[0] = lambda_ / denom;
    wc_[0] = wm_[0] + (1.0 - alpha_ * alpha_ + beta_);
    const double w_tail = 0.5 / denom;
    for (std::size_t i = 1; i < wm_.size(); ++i) {
        wm_[i] = w_tail;
        wc_[i] = w_tail;
    }
}

std::vector<double> UnscentedKalmanFilter::sigma_points() const {
    check_finite(x_.data(), dim_x_, "x");
    check_finite(P_.data(), dim_x_ * dim_x_, "P");

    const double c = static_cast<double>(dim_x_) + lambda_;
    std::vector<double> scaled_P(dim_x_ * dim_x_, 0.0);
    for (std::size_t i = 0; i < dim_x_ * dim_x_; ++i) {
        scaled_P[i] = c * P_[i];
    }
    symmetrize(scaled_P.data(), dim_x_);

    std::vector<double> L(dim_x_ * dim_x_, 0.0);
    bool ok = slimcv::linalg::cholesky(scaled_P.data(), dim_x_, L.data(), false);
    if (!ok) {
        double trace = 0.0;
        for (std::size_t i = 0; i < dim_x_; ++i) {
            trace += scaled_P[i * dim_x_ + i];
        }
        const double scale = std::max(1.0, trace / static_cast<double>(dim_x_));
        for (const double eps : {1e-12, 1e-10, 1e-8}) {
            std::vector<double> P_jit = scaled_P;
            for (std::size_t i = 0; i < dim_x_; ++i) {
                P_jit[i * dim_x_ + i] += eps * scale;
            }
            std::fill(L.begin(), L.end(), 0.0);
            if (slimcv::linalg::cholesky(P_jit.data(), dim_x_, L.data(), false)) {
                ok = true;
                break;
            }
        }
    }
    if (!ok) {
        throw std::runtime_error("Covariance matrix P is not positive definite for Cholesky sigma points");
    }

    const std::size_t ns = num_sigma_points();
    std::vector<double> sigmas(ns * dim_x_, 0.0);
    std::copy(x_.begin(), x_.end(), sigmas.begin());

    for (std::size_t col = 0; col < dim_x_; ++col) {
        double* row_pos = sigmas.data() + (1 + col) * dim_x_;
        double* row_neg = sigmas.data() + (1 + dim_x_ + col) * dim_x_;
        for (std::size_t row = 0; row < dim_x_; ++row) {
            const double offset = L[row * dim_x_ + col];
            row_pos[row] = x_[row] + offset;
            row_neg[row] = x_[row] - offset;
        }
    }
    return sigmas;
}

void UnscentedKalmanFilter::predict_from_sigma_points(const double* sigmas_f, const double* Q_override) {
    if (!sigmas_f) throw std::invalid_argument("sigmas_f must not be null");
    const std::size_t ns = num_sigma_points();
    const double* Q_use = Q_override ? Q_override : Q_.data();
    check_finite(sigmas_f, ns * dim_x_, "sigmas_f");
    check_finite(Q_use, dim_x_ * dim_x_, "Q");

    std::vector<double> x_mean(dim_x_, 0.0);
    for (std::size_t i = 0; i < ns; ++i) {
        const double w = wm_[i];
        const double* si = sigmas_f + i * dim_x_;
        for (std::size_t r = 0; r < dim_x_; ++r) {
            x_mean[r] += w * si[r];
        }
    }

    std::vector<double> P_new(Q_use, Q_use + dim_x_ * dim_x_);
    for (std::size_t i = 0; i < ns; ++i) {
        const double w = wc_[i];
        const double* si = sigmas_f + i * dim_x_;
        for (std::size_t r = 0; r < dim_x_; ++r) {
            const double dr = si[r] - x_mean[r];
            for (std::size_t c = 0; c < dim_x_; ++c) {
                P_new[r * dim_x_ + c] += w * dr * (si[c] - x_mean[c]);
            }
        }
    }
    symmetrize(P_new.data(), dim_x_);

    x_.swap(x_mean);
    P_.swap(P_new);
}

void UnscentedKalmanFilter::update_from_sigma_points(
    const double* z,
    const double* sigmas_h,
    const double* R_override,
    const double* sigmas_x_override) {
    if (!z) throw std::invalid_argument("z must not be null");
    if (!sigmas_h) throw std::invalid_argument("sigmas_h must not be null");
    const std::size_t ns = num_sigma_points();
    const double* R_use = R_override ? R_override : R_.data();
    check_finite(z, dim_z_, "z");
    check_finite(sigmas_h, ns * dim_z_, "sigmas_h");
    check_finite(R_use, dim_z_ * dim_z_, "R");

    std::vector<double> local_sigmas_x;
    const double* sigmas_x = sigmas_x_override;
    if (!sigmas_x) {
        local_sigmas_x = sigma_points();
        sigmas_x = local_sigmas_x.data();
    } else {
        check_finite(sigmas_x, ns * dim_x_, "sigmas_x");
    }

    std::vector<double> z_mean(dim_z_, 0.0);
    for (std::size_t i = 0; i < ns; ++i) {
        const double w = wm_[i];
        const double* zi = sigmas_h + i * dim_z_;
        for (std::size_t r = 0; r < dim_z_; ++r) {
            z_mean[r] += w * zi[r];
        }
    }

    std::vector<double> Pz(R_use, R_use + dim_z_ * dim_z_);
    std::vector<double> Pxz(dim_x_ * dim_z_, 0.0);
    for (std::size_t i = 0; i < ns; ++i) {
        const double w = wc_[i];
        const double* zi = sigmas_h + i * dim_z_;
        const double* xi = sigmas_x + i * dim_x_;
        for (std::size_t r = 0; r < dim_z_; ++r) {
            const double dzr = zi[r] - z_mean[r];
            for (std::size_t c = 0; c < dim_z_; ++c) {
                Pz[r * dim_z_ + c] += w * dzr * (zi[c] - z_mean[c]);
            }
        }
        for (std::size_t r = 0; r < dim_x_; ++r) {
            const double dxr = xi[r] - x_[r];
            for (std::size_t c = 0; c < dim_z_; ++c) {
                Pxz[r * dim_z_ + c] += w * dxr * (zi[c] - z_mean[c]);
            }
        }
    }
    symmetrize(Pz.data(), dim_z_);

    // Pxz^T is dim_z x dim_x
    std::vector<double> Pxz_t(dim_z_ * dim_x_, 0.0);
    for (std::size_t r = 0; r < dim_x_; ++r) {
        for (std::size_t c = 0; c < dim_z_; ++c) {
            Pxz_t[c * dim_x_ + r] = Pxz[r * dim_z_ + c];
        }
    }

    // Solve Pz * K^T = Pxz^T
    std::vector<double> Kt(dim_z_ * dim_x_, 0.0);
    solve_psd_system(Pz.data(), dim_z_, Pxz_t.data(), dim_x_, Kt.data());

    std::vector<double> K(dim_x_ * dim_z_, 0.0);
    for (std::size_t r = 0; r < dim_x_; ++r) {
        for (std::size_t c = 0; c < dim_z_; ++c) {
            K[r * dim_z_ + c] = Kt[c * dim_x_ + r];
        }
    }

    // x += K * (z - z_mean)
    std::vector<double> innov(dim_z_, 0.0);
    for (std::size_t c = 0; c < dim_z_; ++c) {
        innov[c] = z[c] - z_mean[c];
    }
    for (std::size_t r = 0; r < dim_x_; ++r) {
        double dx = 0.0;
        for (std::size_t c = 0; c < dim_z_; ++c) {
            dx += K[r * dim_z_ + c] * innov[c];
        }
        x_[r] += dx;
    }

    // P -= K * Pz * K^T
    std::vector<double> KPz(dim_x_ * dim_z_, 0.0);
    matmul(K.data(), dim_x_, dim_z_, Pz.data(), dim_z_, KPz.data());
    std::vector<double> KPzKt(dim_x_ * dim_x_, 0.0);
    matmul_ABt(KPz.data(), dim_x_, dim_z_, K.data(), dim_x_, KPzKt.data());
    for (std::size_t i = 0; i < dim_x_ * dim_x_; ++i) {
        P_[i] -= KPzKt[i];
    }
    symmetrize(P_.data(), dim_x_);
}

} // namespace slimcv::tracking
