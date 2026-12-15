#include "slimcv/optimize.hpp"

#include "execution.hpp"
#include "slimcv/worker_scope.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace slimcv::optimize {

namespace {

constexpr double kPi = 3.1415926535897932384626433832795;

double dot_vec(const double* a, const double* b, std::size_t n) noexcept {
    double s = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        s += a[i] * b[i];
    }
    return s;
}

double norm2_vec(const double* a, std::size_t n) noexcept {
    return std::sqrt(dot_vec(a, a, n));
}

double norm_inf_vec(const double* a, std::size_t n) noexcept {
    double m = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        m = std::max(m, std::abs(a[i]));
    }
    return m;
}

bool all_finite(const double* a, std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i])) return false;
    }
    return true;
}

double clamp_scalar(double v, double lo, double hi) noexcept {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

void validate_bounds(std::size_t n, const double* lb, const double* ub) {
    for (std::size_t j = 0; j < n; ++j) {
        const double l = lb ? lb[j] : -std::numeric_limits<double>::infinity();
        const double u = ub ? ub[j] : std::numeric_limits<double>::infinity();
        if (std::isnan(l) || std::isnan(u)) {
            throw std::invalid_argument("bounds must not contain NaN");
        }
        if (l > u) {
            throw std::invalid_argument("lower bound exceeds upper bound");
        }
    }
}

void clamp_to_bounds(double* x, std::size_t n, const double* lb, const double* ub) noexcept {
    if (!lb && !ub) return;
    for (std::size_t j = 0; j < n; ++j) {
        const double l = lb ? lb[j] : -std::numeric_limits<double>::infinity();
        const double u = ub ? ub[j] : std::numeric_limits<double>::infinity();
        x[j] = clamp_scalar(x[j], l, u);
    }
}

double projected_grad_inf_norm(
    const double* x, const double* g, std::size_t n,
    const double* lb, const double* ub) noexcept {
    if (!lb && !ub) {
        return norm_inf_vec(g, n);
    }
    double m = 0.0;
    for (std::size_t j = 0; j < n; ++j) {
        const double l = lb ? lb[j] : -std::numeric_limits<double>::infinity();
        const double u = ub ? ub[j] : std::numeric_limits<double>::infinity();
        const double pg = x[j] - clamp_scalar(x[j] - g[j], l, u);
        m = std::max(m, std::abs(pg));
    }
    return m;
}

// In-place Cholesky solve for symmetric positive definite A (n x n row-major) and rhs b (n).
// Overwrites lower triangle of A with L and b with solution x.
bool cholesky_solve(std::vector<double>& A, std::vector<double>& b, std::size_t n) noexcept {
    if (n == 0) return true;
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j <= i; ++j) {
            double sum = A[i * n + j];
            for (std::size_t k = 0; k < j; ++k) {
                sum -= A[i * n + k] * A[j * n + k];
            }
            if (i == j) {
                if (!(sum > 0.0) || !std::isfinite(sum)) {
                    return false;
                }
                A[i * n + i] = std::sqrt(sum);
            } else {
                A[i * n + j] = sum / A[j * n + j];
            }
        }
    }
    // Forward solve: L y = b
    for (std::size_t i = 0; i < n; ++i) {
        double sum = b[i];
        for (std::size_t k = 0; k < i; ++k) {
            sum -= A[i * n + k] * b[k];
        }
        b[i] = sum / A[i * n + i];
    }
    // Backward solve: L^T x = y
    for (std::size_t ii = n; ii-- > 0;) {
        double sum = b[ii];
        for (std::size_t k = ii + 1; k < n; ++k) {
            sum -= A[k * n + ii] * b[k];
        }
        b[ii] = sum / A[ii * n + ii];
    }
    return all_finite(b.data(), n);
}

// Gaussian elimination with partial pivoting fallback for dense n x n system A x = b.
bool lu_solve(std::vector<double> A, std::vector<double>& b, std::size_t n) noexcept {
    if (n == 0) return true;
    for (std::size_t col = 0; col < n; ++col) {
        std::size_t pivot_row = col;
        double max_val = std::abs(A[col * n + col]);
        for (std::size_t row = col + 1; row < n; ++row) {
            const double val = std::abs(A[row * n + col]);
            if (val > max_val) {
                max_val = val;
                pivot_row = row;
            }
        }
        if (!(max_val > 1e-18) || !std::isfinite(max_val)) {
            return false;
        }
        if (pivot_row != col) {
            for (std::size_t k = col; k < n; ++k) {
                std::swap(A[col * n + k], A[pivot_row * n + k]);
            }
            std::swap(b[col], b[pivot_row]);
        }
        const double inv_piv = 1.0 / A[col * n + col];
        for (std::size_t row = col + 1; row < n; ++row) {
            const double factor = A[row * n + col] * inv_piv;
            A[row * n + col] = 0.0;
            for (std::size_t k = col + 1; k < n; ++k) {
                A[row * n + k] -= factor * A[col * n + k];
            }
            b[row] -= factor * b[col];
        }
    }
    for (std::size_t ii = n; ii-- > 0;) {
        double sum = b[ii];
        for (std::size_t k = ii + 1; k < n; ++k) {
            sum -= A[ii * n + k] * b[k];
        }
        b[ii] = sum / A[ii * n + ii];
    }
    return all_finite(b.data(), n);
}

// Analytical inverse of a 3x3 symmetric positive definite matrix.
bool invert_spd_3x3(const double* V, double* V_inv) noexcept {
    const double a = V[0], b = V[1], c = V[2];
    const double d = V[4], e = V[5], f = V[8];

    const double c00 = d * f - e * e;
    const double c01 = c * e - b * f;
    const double c02 = b * e - c * d;
    const double c11 = a * f - c * c;
    const double c12 = b * c - a * e;
    const double c22 = a * d - b * b;

    const double det = a * c00 + b * c01 + c * c02;
    const double scale = std::max({std::abs(a), std::abs(d), std::abs(f), 1.0});
    if (det > 1e-24 * scale * scale * scale && std::isfinite(det)) {
        const double inv_det = 1.0 / det;
        V_inv[0] = c00 * inv_det;
        V_inv[1] = c01 * inv_det;
        V_inv[2] = c02 * inv_det;
        V_inv[3] = V_inv[1];
        V_inv[4] = c11 * inv_det;
        V_inv[5] = c12 * inv_det;
        V_inv[6] = V_inv[2];
        V_inv[7] = V_inv[5];
        V_inv[8] = c22 * inv_det;
        return all_finite(V_inv, 9);
    }

    // Fallback via regularized 3x3 Cholesky
    std::vector<double> M(V, V + 9);
    for (int i = 0; i < 3; ++i) {
        M[static_cast<std::size_t>(i) * 4] += 1e-9 * scale;
    }
    for (std::size_t col = 0; col < 3; ++col) {
        std::vector<double> rhs(3, 0.0);
        rhs[col] = 1.0;
        auto M_copy = M;
        if (!cholesky_solve(M_copy, rhs, 3)) {
            return false;
        }
        V_inv[0 * 3 + col] = rhs[0];
        V_inv[1 * 3 + col] = rhs[1];
        V_inv[2 * 3 + col] = rhs[2];
    }
    return all_finite(V_inv, 9);
}

double eval_lm_cost(
    const double* r, std::size_t m, RobustLoss loss, double scale,
    std::vector<double>* weights_out = nullptr) noexcept {
    if (weights_out) weights_out->resize(m);
    double total = 0.0;
    const double s2 = scale * scale;
    for (std::size_t i = 0; i < m; ++i) {
        const double r2 = r[i] * r[i];
        if (weights_out) {
            (*weights_out)[i] = robust_weight(r2, loss, scale);
        }
        if (loss == RobustLoss::trivial) {
            total += 0.5 * r2;
        } else {
            total += 0.5 * s2 * robust_rho(r2, loss, scale);
        }
    }
    return total;
}

void compute_fd_jacobian(
    std::size_t m,
    std::size_t n,
    const double* x,
    const double* r0,
    const double* lb,
    const double* ub,
    double fd_step,
    const ResidualJacFn& fn,
    double* J,
    std::size_t& nfev) {
    const int workers = std::min<int>(detail::worker_limit(), static_cast<int>(std::max<std::size_t>(1, n)));
    std::atomic<std::size_t> eval_count{0};

    detail::partition(n, workers, [&](std::size_t begin, std::size_t end, std::size_t /*tid*/) {
        std::vector<double> xw(x, x + n);
        std::vector<double> rp(m);
        std::vector<double> rm(m);

        for (std::size_t j = begin; j < end; ++j) {
            const double xj = x[j];
            const double l = lb ? lb[j] : -std::numeric_limits<double>::infinity();
            const double u = ub ? ub[j] : std::numeric_limits<double>::infinity();
            double h = fd_step * std::max(1.0, std::abs(xj));

            const bool can_plus = (xj + h <= u);
            const bool can_minus = (xj - h >= l);

            if (can_plus && can_minus) {
                xw[j] = xj + h;
                fn(xw.data(), rp.data(), nullptr);
                xw[j] = xj - h;
                fn(xw.data(), rm.data(), nullptr);
                eval_count.fetch_add(2, std::memory_order_relaxed);
                const double inv_2h = 1.0 / (2.0 * h);
                for (std::size_t i = 0; i < m; ++i) {
                    J[i * n + j] = (rp[i] - rm[i]) * inv_2h;
                }
            } else if (can_plus) {
                xw[j] = xj + h;
                fn(xw.data(), rp.data(), nullptr);
                eval_count.fetch_add(1, std::memory_order_relaxed);
                const double inv_h = 1.0 / h;
                for (std::size_t i = 0; i < m; ++i) {
                    J[i * n + j] = (rp[i] - r0[i]) * inv_h;
                }
            } else if (can_minus) {
                xw[j] = xj - h;
                fn(xw.data(), rm.data(), nullptr);
                eval_count.fetch_add(1, std::memory_order_relaxed);
                const double inv_h = 1.0 / h;
                for (std::size_t i = 0; i < m; ++i) {
                    J[i * n + j] = (r0[i] - rm[i]) * inv_h;
                }
            } else {
                const double span = u - l;
                if (span > 0.0 && std::isfinite(span)) {
                    const double hs = 0.25 * span;
                    xw[j] = clamp_scalar(xj + hs, l, u);
                    const double xp = xw[j];
                    fn(xw.data(), rp.data(), nullptr);
                    xw[j] = clamp_scalar(xj - hs, l, u);
                    const double xm = xw[j];
                    fn(xw.data(), rm.data(), nullptr);
                    eval_count.fetch_add(2, std::memory_order_relaxed);
                    const double denom = xp - xm;
                    if (denom > 0.0) {
                        for (std::size_t i = 0; i < m; ++i) {
                            J[i * n + j] = (rp[i] - rm[i]) / denom;
                        }
                    } else {
                        for (std::size_t i = 0; i < m; ++i) J[i * n + j] = 0.0;
                    }
                } else {
                    for (std::size_t i = 0; i < m; ++i) J[i * n + j] = 0.0;
                }
            }
            xw[j] = xj;
        }
    });

    nfev += eval_count.load(std::memory_order_relaxed);
}

double eval_fd_objective_grad(
    std::size_t n,
    const double* x,
    const double* lb,
    const double* ub,
    double fd_step,
    const ObjectiveGradFn& fn,
    double* grad,
    std::size_t& nfev) {
    const double f0 = fn(x, nullptr);
    nfev += 1;
    if (!grad || n == 0) return f0;

    const int workers = std::min<int>(detail::worker_limit(), static_cast<int>(n));
    std::atomic<std::size_t> eval_count{0};

    detail::partition(n, workers, [&](std::size_t begin, std::size_t end, std::size_t /*tid*/) {
        std::vector<double> xw(x, x + n);
        for (std::size_t j = begin; j < end; ++j) {
            const double xj = x[j];
            const double l = lb ? lb[j] : -std::numeric_limits<double>::infinity();
            const double u = ub ? ub[j] : std::numeric_limits<double>::infinity();
            const double h = fd_step * std::max(1.0, std::abs(xj));

            const bool can_plus = (xj + h <= u);
            const bool can_minus = (xj - h >= l);

            if (can_plus && can_minus) {
                xw[j] = xj + h;
                const double fp = fn(xw.data(), nullptr);
                xw[j] = xj - h;
                const double fm = fn(xw.data(), nullptr);
                eval_count.fetch_add(2, std::memory_order_relaxed);
                grad[j] = (fp - fm) / (2.0 * h);
            } else if (can_plus) {
                xw[j] = xj + h;
                const double fp = fn(xw.data(), nullptr);
                eval_count.fetch_add(1, std::memory_order_relaxed);
                grad[j] = (fp - f0) / h;
            } else if (can_minus) {
                xw[j] = xj - h;
                const double fm = fn(xw.data(), nullptr);
                eval_count.fetch_add(1, std::memory_order_relaxed);
                grad[j] = (f0 - fm) / h;
            } else {
                const double span = u - l;
                if (span > 0.0 && std::isfinite(span)) {
                    const double hs = 0.25 * span;
                    xw[j] = clamp_scalar(xj + hs, l, u);
                    const double xp = xw[j];
                    const double fp = fn(xw.data(), nullptr);
                    xw[j] = clamp_scalar(xj - hs, l, u);
                    const double xm = xw[j];
                    const double fm = fn(xw.data(), nullptr);
                    eval_count.fetch_add(2, std::memory_order_relaxed);
                    grad[j] = (xp > xm) ? ((fp - fm) / (xp - xm)) : 0.0;
                } else {
                    grad[j] = 0.0;
                }
            }
            xw[j] = xj;
        }
    });

    nfev += eval_count.load(std::memory_order_relaxed);
    return f0;
}

struct LineSample {
    double alpha;
    double value;
    double slope;
};

// Minimize the cubic Hermite interpolant in a Strong Wolfe bracket. Orient
// the derivatives from lo towards hi, which can be a *smaller* step.
double wolfe_trial(const LineSample& lo, const LineSample& hi) noexcept {
    const double width = hi.alpha - lo.alpha;
    double t = 0.5;
    if (width != 0.0 && std::isfinite(hi.value)) {
        const double a = width > 0.0 ? lo.slope : -lo.slope;
        const double b = width > 0.0 ? hi.slope : -hi.slope;
        const double m = a + b - 3.0 * ((hi.value - lo.value) / std::abs(width));
        const double disc = m * m - a * b;
        if (disc >= 0.0) {
            const double denom = std::sqrt(disc) - m - a;
            if (denom > 0.0 && std::isfinite(denom)) {
                // Keep both endpoints moving even for a poor cubic fit.
                t = std::clamp(-a / denom, 0.1, 0.9);
            }
        }
    }
    return lo.alpha + t * width;
}

// Rodrigues axis-angle -> 3x3 row-major rotation matrix.
void rodrigues_to_mat(const double* r, double* R) noexcept {
    const double rx = r[0], ry = r[1], rz = r[2];
    const double theta2 = rx * rx + ry * ry + rz * rz;
    double c = 0.0, sinc = 0.0, omc = 0.0;
    if (theta2 < 1e-8) {
        c = 1.0 - 0.5 * theta2 + theta2 * theta2 / 24.0;
        sinc = 1.0 - theta2 / 6.0 + theta2 * theta2 / 120.0;
        omc = 0.5 - theta2 / 24.0 + theta2 * theta2 / 720.0;
    } else {
        const double theta = std::sqrt(theta2);
        c = std::cos(theta);
        sinc = std::sin(theta) / theta;
        omc = (1.0 - c) / theta2;
    }

    const double xx = rx * rx * omc;
    const double yy = ry * ry * omc;
    const double zz = rz * rz * omc;
    const double xy = rx * ry * omc;
    const double xz = rx * rz * omc;
    const double yz = ry * rz * omc;

    const double sx = rx * sinc;
    const double sy = ry * sinc;
    const double sz = rz * sinc;

    R[0] = c + xx;  R[1] = xy - sz; R[2] = xz + sy;
    R[3] = xy + sz; R[4] = c + yy;  R[5] = yz - sx;
    R[6] = xz - sy; R[7] = yz + sx; R[8] = c + zz;
}

void mat_to_rodrigues(const double* R, double* r) noexcept {
    const double trace = R[0] + R[4] + R[8];
    const double cos_theta = clamp_scalar(0.5 * (trace - 1.0), -1.0, 1.0);
    const double theta = std::acos(cos_theta);

    const double vx = R[7] - R[5];
    const double vy = R[2] - R[6];
    const double vz = R[3] - R[1];

    if (theta < 1e-8) {
        const double factor = 0.5 / (1.0 - theta * theta / 6.0);
        r[0] = factor * vx;
        r[1] = factor * vy;
        r[2] = factor * vz;
        return;
    }

    if (theta < kPi - 1e-4) {
        const double sin_theta = std::sin(theta);
        const double factor = theta / (2.0 * sin_theta);
        r[0] = factor * vx;
        r[1] = factor * vy;
        r[2] = factor * vz;
        return;
    }

    // Angle near pi: extract rotation axis from diagonal of (R + I) / 2.
    double ax = std::sqrt(std::max(0.0, 0.5 * (R[0] + 1.0)));
    double ay = std::sqrt(std::max(0.0, 0.5 * (R[4] + 1.0)));
    double az = std::sqrt(std::max(0.0, 0.5 * (R[8] + 1.0)));
    if (ax >= ay && ax >= az) {
        if (vx < 0.0) ax = -ax;
        ay = (R[1] + R[3]) / (4.0 * ax);
        az = (R[2] + R[6]) / (4.0 * ax);
    } else if (ay >= ax && ay >= az) {
        if (vy < 0.0) ay = -ay;
        ax = (R[1] + R[3]) / (4.0 * ay);
        az = (R[5] + R[7]) / (4.0 * ay);
    } else {
        if (vz < 0.0) az = -az;
        ax = (R[2] + R[6]) / (4.0 * az);
        ay = (R[5] + R[7]) / (4.0 * az);
    }
    const double norm = std::sqrt(ax * ax + ay * ay + az * az);
    if (norm > 0.0) {
        const double s = theta / norm;
        r[0] = ax * s;
        r[1] = ay * s;
        r[2] = az * s;
    } else {
        r[0] = r[1] = r[2] = 0.0;
    }
}

void compose_so3_left(const double* d_omega, const double* r, double* r_out) noexcept {
    double dR[9], R[9], R_new[9];
    rodrigues_to_mat(d_omega, dR);
    rodrigues_to_mat(r, R);
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            R_new[i * 3 + j] =
                dR[i * 3 + 0] * R[0 * 3 + j] +
                dR[i * 3 + 1] * R[1 * 3 + j] +
                dR[i * 3 + 2] * R[2 * 3 + j];
        }
    }
    mat_to_rodrigues(R_new, r_out);
}

} // namespace

double robust_weight(double r_sq, RobustLoss loss, double scale) noexcept {
    if (loss == RobustLoss::trivial) return 1.0;
    if (!(scale > 0.0) || !std::isfinite(scale)) return 0.0;
    if (!(r_sq > 0.0)) return std::isfinite(r_sq) ? 1.0 : 0.0;

    const double z = r_sq / (scale * scale);
    switch (loss) {
        case RobustLoss::trivial:
            return 1.0;
        case RobustLoss::huber:
            return z <= 1.0 ? 1.0 : (1.0 / std::sqrt(z));
        case RobustLoss::soft_l1:
            return 1.0 / std::sqrt(1.0 + z);
        case RobustLoss::cauchy:
            return 1.0 / (1.0 + z);
        case RobustLoss::tukey: {
            if (z >= 1.0) return 0.0;
            const double omz = 1.0 - z;
            return omz * omz;
        }
    }
    return 1.0;
}

double robust_rho(double r_sq, RobustLoss loss, double scale) noexcept {
    if (!(scale > 0.0) || !std::isfinite(scale)) {
        return loss == RobustLoss::trivial ? std::max(0.0, r_sq) : 0.0;
    }
    if (!(r_sq > 0.0)) return 0.0;

    const double z = r_sq / (scale * scale);
    switch (loss) {
        case RobustLoss::trivial:
            return z;
        case RobustLoss::huber:
            return z <= 1.0 ? z : (2.0 * std::sqrt(z) - 1.0);
        case RobustLoss::soft_l1:
            return 2.0 * (std::sqrt(1.0 + z) - 1.0);
        case RobustLoss::cauchy:
            return std::log1p(z);
        case RobustLoss::tukey: {
            if (z >= 1.0) return 1.0 / 3.0;
            const double omz = 1.0 - z;
            return (1.0 - omz * omz * omz) / 3.0;
        }
    }
    return z;
}

RobustLoss parse_robust_loss(const std::string& name) {
    if (name == "linear" || name == "trivial") return RobustLoss::trivial;
    if (name == "huber") return RobustLoss::huber;
    if (name == "soft_l1") return RobustLoss::soft_l1;
    if (name == "cauchy") return RobustLoss::cauchy;
    if (name == "tukey") return RobustLoss::tukey;
    throw std::invalid_argument("Unsupported robust loss: '" + name + "'");
}

OptResult levenberg_marquardt(
    std::size_t m,
    std::size_t n,
    const double* x0,
    const ResidualJacFn& fn,
    const double* lb,
    const double* ub,
    const LmOptions& opts,
    bool analytic_jacobian) {
    if (!fn) throw std::invalid_argument("ResidualJacFn must be callable");
    if (n > 0 && !x0) throw std::invalid_argument("x0 must not be null");
    if (n > 0 && !all_finite(x0, n)) throw std::invalid_argument("x0 must be finite");
    if (!(opts.loss_scale > 0.0) || !std::isfinite(opts.loss_scale)) {
        throw std::invalid_argument("loss_scale must be positive and finite");
    }
    if (!(opts.init_lambda > 0.0) || !std::isfinite(opts.init_lambda)) {
        throw std::invalid_argument("init_lambda must be positive and finite");
    }
    validate_bounds(n, lb, ub);

    OptResult res;
    if (n == 0) {
        res.converged = true;
        return res;
    }

    res.x.assign(x0, x0 + n);
    clamp_to_bounds(res.x.data(), n, lb, ub);

    if (m == 0) {
        res.converged = true;
        return res;
    }

    const bool has_bounds = (lb != nullptr || ub != nullptr);
    std::vector<double> r(m);
    std::vector<double> r_cand(m);
    std::vector<double> J(m * n);
    std::vector<double> w(m);
    std::vector<double> g(n);
    std::vector<double> A(n * n);
    std::vector<double> x_cand(n);
    std::vector<double> step(n);

    if (analytic_jacobian) {
        fn(res.x.data(), r.data(), J.data());
        res.nfev += 1;
    } else {
        fn(res.x.data(), r.data(), nullptr);
        res.nfev += 1;
        compute_fd_jacobian(m, n, res.x.data(), r.data(), lb, ub, opts.fd_step, fn, J.data(), res.nfev);
    }

    if (!all_finite(r.data(), m) || !all_finite(J.data(), m * n)) {
        throw std::runtime_error("Non-finite residual or Jacobian at initial point");
    }

    double cost = eval_lm_cost(r.data(), m, opts.loss, opts.loss_scale, &w);
    double lambda = opts.init_lambda;
    double nu = 2.0;
    bool need_jac = false;

    for (std::size_t iter = 0; iter < opts.max_iters; ++iter) {
        if (need_jac) {
            if (analytic_jacobian) {
                fn(res.x.data(), r.data(), J.data());
                res.nfev += 1;
            } else {
                compute_fd_jacobian(m, n, res.x.data(), r.data(), lb, ub, opts.fd_step, fn, J.data(), res.nfev);
            }
            if (!all_finite(J.data(), m * n)) {
                break;
            }
            need_jac = false;
        }

        // g = J^T * (w .* r), A = J^T * diag(w) * J
        std::fill(g.begin(), g.end(), 0.0);
        std::fill(A.begin(), A.end(), 0.0);
        for (std::size_t i = 0; i < m; ++i) {
            const double wi = w[i];
            if (wi == 0.0) continue;
            const double wr = wi * r[i];
            const double* Ji = J.data() + i * n;
            for (std::size_t j = 0; j < n; ++j) {
                const double Jij = Ji[j];
                g[j] += Jij * wr;
                const double wJij = wi * Jij;
                for (std::size_t k = j; k < n; ++k) {
                    A[j * n + k] += wJij * Ji[k];
                }
            }
        }
        for (std::size_t j = 0; j < n; ++j) {
            for (std::size_t k = 0; k < j; ++k) {
                A[j * n + k] = A[k * n + j];
            }
        }

        const double gnorm = projected_grad_inf_norm(res.x.data(), g.data(), n, lb, ub);
        res.grad_norm = gnorm;
        if (gnorm <= opts.gtol) {
            res.converged = true;
            break;
        }

        // Build free-variable set for active box constraints.
        std::vector<std::size_t> free_vars;
        free_vars.reserve(n);
        for (std::size_t j = 0; j < n; ++j) {
            const double l = lb ? lb[j] : -std::numeric_limits<double>::infinity();
            const double u = ub ? ub[j] : std::numeric_limits<double>::infinity();
            const bool at_lb = (res.x[j] <= l + 1e-15 && g[j] > 0.0);
            const bool at_ub = (res.x[j] >= u - 1e-15 && g[j] < 0.0);
            if (!at_lb && !at_ub) {
                free_vars.push_back(j);
            }
        }
        if (free_vars.empty()) {
            res.converged = true;
            break;
        }

        bool accepted = false;
        while (lambda <= 1e16) {
            const std::size_t nf = free_vars.size();
            std::vector<double> A_sub(nf * nf);
            std::vector<double> rhs_sub(nf);
            std::vector<double> diag_sub(nf);

            for (std::size_t a = 0; a < nf; ++a) {
                const std::size_t ja = free_vars[a];
                rhs_sub[a] = -g[ja];
                const double d_val = std::max(A[ja * n + ja], 1e-6);
                diag_sub[a] = d_val;
                for (std::size_t b = 0; b < nf; ++b) {
                    const std::size_t jb = free_vars[b];
                    A_sub[a * nf + b] = A[ja * n + jb];
                }
                A_sub[a * nf + a] += lambda * d_val;
            }

            if (!cholesky_solve(A_sub, rhs_sub, nf)) {
                lambda *= nu;
                nu *= 2.0;
                continue;
            }

            for (std::size_t j = 0; j < n; ++j) x_cand[j] = res.x[j];
            for (std::size_t a = 0; a < nf; ++a) {
                x_cand[free_vars[a]] += rhs_sub[a];
            }
            if (has_bounds) {
                clamp_to_bounds(x_cand.data(), n, lb, ub);
            }
            for (std::size_t j = 0; j < n; ++j) {
                step[j] = x_cand[j] - res.x[j];
            }

            const double step_norm = norm2_vec(step.data(), n);
            const double x_norm = norm2_vec(res.x.data(), n);
            if (step_norm <= opts.xtol * (opts.xtol + x_norm) * 1e-3 && gnorm <= opts.gtol * 100.0) {
                res.converged = true;
                accepted = true;
                break;
            }

            fn(x_cand.data(), r_cand.data(), nullptr);
            res.nfev += 1;

            if (!all_finite(r_cand.data(), m)) {
                lambda *= nu;
                nu *= 2.0;
                continue;
            }

            std::vector<double> w_cand;
            const double cost_cand = eval_lm_cost(r_cand.data(), m, opts.loss, opts.loss_scale, &w_cand);
            const double actual_red = cost - cost_cand;

            // Predicted quadratic reduction: -g^T s - 0.5 s^T A s
            double s_As = 0.0;
            for (std::size_t j = 0; j < n; ++j) {
                double row_dot = 0.0;
                for (std::size_t k = 0; k < n; ++k) {
                    row_dot += A[j * n + k] * step[k];
                }
                s_As += step[j] * row_dot;
            }
            double pred_red = -dot_vec(g.data(), step.data(), n) - 0.5 * s_As;
            if (!(pred_red > 0.0)) {
                pred_red = std::max(1e-30, -dot_vec(g.data(), step.data(), n));
            }

            if (actual_red > 0.0 && std::isfinite(cost_cand)) {
                const double rho = actual_red / pred_red;
                res.x.swap(x_cand);
                r.swap(r_cand);
                w.swap(w_cand);
                cost = cost_cand;
                res.iterations += 1;
                need_jac = true;

                const double t = 2.0 * rho - 1.0;
                lambda = std::max(1e-15, lambda * std::max(1.0 / 3.0, 1.0 - t * t * t));
                nu = 2.0;
                accepted = true;

                if (actual_red <= opts.ftol * std::max(1e-12, cost) && rho > 0.25 &&
                    pred_red <= opts.ftol * std::max(1e-12, cost)) {
                    res.converged = true;
                } else if (step_norm <= opts.xtol * (opts.xtol + x_norm) && rho > 0.1) {
                    res.converged = true;
                }
                break;
            }

            lambda *= nu;
            nu *= 2.0;
        }

        if (res.converged || !accepted) {
            break;
        }
    }

    if (!res.converged) {
        // Compute final projected gradient norm if we broke right after accepting.
        if (need_jac) {
            if (analytic_jacobian) {
                fn(res.x.data(), r.data(), J.data());
                res.nfev += 1;
            } else {
                compute_fd_jacobian(m, n, res.x.data(), r.data(), lb, ub, opts.fd_step, fn, J.data(), res.nfev);
            }
            std::fill(g.begin(), g.end(), 0.0);
            for (std::size_t i = 0; i < m; ++i) {
                const double wr = w[i] * r[i];
                const double* Ji = J.data() + i * n;
                for (std::size_t j = 0; j < n; ++j) g[j] += Ji[j] * wr;
            }
            res.grad_norm = projected_grad_inf_norm(res.x.data(), g.data(), n, lb, ub);
            if (res.grad_norm <= opts.gtol) res.converged = true;
        }
    }
    res.cost = cost;
    return res;
}

OptResult lbfgs_minimize(
    std::size_t n,
    const double* x0,
    const ObjectiveGradFn& fn,
    const double* lb,
    const double* ub,
    const LbfgsOptions& opts,
    bool analytic_grad) {
    if (!fn) throw std::invalid_argument("ObjectiveGradFn must be callable");
    if (n > 0 && !x0) throw std::invalid_argument("x0 must not be null");
    if (n > 0 && !all_finite(x0, n)) throw std::invalid_argument("x0 must be finite");
    validate_bounds(n, lb, ub);

    OptResult res;
    if (n == 0) {
        res.converged = true;
        return res;
    }

    res.x.assign(x0, x0 + n);
    clamp_to_bounds(res.x.data(), n, lb, ub);

    const bool has_bounds = (lb != nullptr || ub != nullptr);
    const std::size_t m_cap = std::max<std::size_t>(1, opts.m);

    std::vector<double> g(n);
    auto eval_fg = [&](const double* x_in, double* g_out) -> double {
        if (analytic_grad) {
            res.nfev += 1;
            return fn(x_in, g_out);
        }
        return eval_fd_objective_grad(n, x_in, lb, ub, opts.fd_step, fn, g_out, res.nfev);
    };

    double f = eval_fg(res.x.data(), g.data());
    if (!std::isfinite(f) || !all_finite(g.data(), n)) {
        throw std::runtime_error("Non-finite objective or gradient at initial point");
    }

    res.cost = f;
    if (opts.max_iters == 0) return res;
    res.grad_norm = projected_grad_inf_norm(res.x.data(), g.data(), n, lb, ub);
    if (res.grad_norm <= opts.gtol) {
        res.converged = true;
        return res;
    }

    // Grow the ring only as corrections arrive. Once full, recycle the
    // oldest pair's storage as the next trial point and gradient.
    struct Correction {
        explicit Correction(std::size_t size) : s(size), y(size) {}
        std::vector<double> s, y;
        double rho = 0.0;
        double scale = 1.0;
        double alpha = 0.0;
    };
    std::vector<Correction> history;
    std::size_t first = 0;
    auto pair_at = [&](std::size_t k) -> Correction& {
        const std::size_t i = first + k;
        return history[i < history.size() ? i : i - history.size()];
    };

    std::vector<double> d(n), x_trial(n), g_trial(n);
    std::vector<double> best_x, best_g;
    std::vector<unsigned char> binding(has_bounds ? n : 0);
    auto add_scaled = [&](double scale, const std::vector<double>& v) {
        if (!has_bounds) {
            for (std::size_t j = 0; j < n; ++j) d[j] += scale * v[j];
        } else {
            for (std::size_t j = 0; j < n; ++j) {
                if (!binding[j]) d[j] += scale * v[j];
            }
        }
    };

    double initial_scale = 1.0;
    int small_f_streak = 0;
    for (std::size_t iter = 0; iter < opts.max_iters; ++iter) {
        // L-BFGS two-loop recursion. Bound coordinates stay zero in d
        // throughout both passes, including the dot products.
        if (has_bounds) {
            for (std::size_t j = 0; j < n; ++j) {
                const double l = lb ? lb[j] : -std::numeric_limits<double>::infinity();
                const double u = ub ? ub[j] : std::numeric_limits<double>::infinity();
                const bool is_bind = (res.x[j] <= l + 1e-15 && g[j] >= 0.0) ||
                                     (res.x[j] >= u - 1e-15 && g[j] <= 0.0);
                binding[j] = is_bind ? 1 : 0;
                d[j] = is_bind ? 0.0 : g[j];
            }
        } else {
            d = g;
        }

        const std::size_t k_hist = history.size();
        for (std::size_t k = k_hist; k-- > 0;) {
            auto& pair = pair_at(k);
            const double a = pair.rho * dot_vec(pair.s.data(), d.data(), n);
            pair.alpha = a * pair.scale;
            add_scaled(-a, pair.y);
        }

        double gamma = initial_scale;
        if (has_bounds && k_hist > 0) {
            const auto& last = pair_at(k_hist - 1);
            double yy = 0.0;
            double sy = 0.0;
            for (std::size_t j = 0; j < n; ++j) {
                if (!binding[j]) {
                    yy += last.y[j] * last.y[j];
                    sy += last.s[j] * last.y[j];
                }
            }
            if (yy > 1e-30 && sy > 0.0) {
                gamma = sy / yy;
            }
        }
        for (double& v : d) v *= gamma;

        for (std::size_t k = 0; k < k_hist; ++k) {
            const auto& pair = pair_at(k);
            const double beta = pair.rho * dot_vec(pair.y.data(), d.data(), n);
            add_scaled(pair.alpha - beta, pair.s);
        }
        for (std::size_t j = 0; j < n; ++j) {
            d[j] = (has_bounds && binding[j]) ? 0.0 : -d[j];
        }

        if (has_bounds) {
            for (std::size_t j = 0; j < n; ++j) {
                const double l = lb ? lb[j] : -std::numeric_limits<double>::infinity();
                const double u = ub ? ub[j] : std::numeric_limits<double>::infinity();
                if ((res.x[j] <= l + 1e-15 && d[j] < 0.0) ||
                    (res.x[j] >= u - 1e-15 && d[j] > 0.0)) {
                    d[j] = 0.0;
                }
            }
        }

        double dg0 = dot_vec(d.data(), g.data(), n);
        if (!(dg0 < 0.0) || !all_finite(d.data(), n)) {
            // Reset history and fall back to projected steepest descent.
            history.clear();
            first = 0;
            initial_scale = 1.0;
            for (std::size_t j = 0; j < n; ++j) {
                if (has_bounds) {
                    const double l = lb ? lb[j] : -std::numeric_limits<double>::infinity();
                    const double u = ub ? ub[j] : std::numeric_limits<double>::infinity();
                    d[j] = clamp_scalar(res.x[j] - g[j], l, u) - res.x[j];
                } else {
                    d[j] = -g[j];
                }
            }
            dg0 = dot_vec(d.data(), g.data(), n);
            if (!(dg0 < 0.0)) {
                res.converged = true;
                break;
            }
        }

        // Before any correction, d = -g in the unconstrained case. Limit
        // the RMS displacement to one rather than shrinking it with n.
        double alpha0 = 1.0;
        if (k_hist == 0) {
            alpha0 = has_bounds ? 1.0 / std::max(1.0, norm2_vec(d.data(), n))
                                : std::min(1.0, std::sqrt(static_cast<double>(n) / -dg0));
        }

        bool step_ok = false;
        double f_next = f;

        if (!has_bounds) {
            // Strong Wolfe line search (Nocedal & Wright Algorithms 3.5 & 3.6)
            double backtrack_from = alpha0;
            auto eval_at = [&](double alpha) -> LineSample {
                for (std::size_t j = 0; j < n; ++j) x_trial[j] = res.x[j] + alpha * d[j];
                const double fc = eval_fg(x_trial.data(), g_trial.data());
                if (!std::isfinite(fc) || !all_finite(g_trial.data(), n)) {
                    backtrack_from = std::min(backtrack_from, alpha);
                    return {alpha, std::numeric_limits<double>::infinity(), 0.0};
                }
                return {alpha, fc, dot_vec(g_trial.data(), d.data(), n)};
            };
            auto armijo = [&](const LineSample& trial) {
                return std::isfinite(trial.value) && trial.value <= f + opts.c1 * trial.alpha * dg0;
            };

            double best_f = f;
            auto accept_or_save = [&](const LineSample& trial) {
                if (std::abs(trial.slope) <= -opts.c2 * dg0) {
                    f_next = trial.value;
                    step_ok = true;
                    return true;
                }
                // An immediately accepted step needs no Armijo backup.
                if (trial.value < best_f) {
                    best_f = trial.value;
                    if (best_x.empty()) {
                        best_x.resize(n);
                        best_g.resize(n);
                    }
                    best_x.swap(x_trial);
                    best_g.swap(g_trial);
                }
                return false;
            };

            auto zoom = [&](LineSample lo, LineSample hi) {
                for (int zi = 0; zi < 16; ++zi) {
                    const auto trial = eval_at(wolfe_trial(lo, hi));
                    if (!armijo(trial) || trial.value >= lo.value) {
                        hi = trial;
                    } else {
                        if (accept_or_save(trial)) return;
                        if (trial.slope * (hi.alpha - lo.alpha) >= 0.0) hi = lo;
                        lo = trial;
                    }
                    if (std::abs(hi.alpha - lo.alpha) <= 1e-15 * std::max(1.0, trial.alpha)) break;
                }
            };

            LineSample prev{0.0, f, dg0};
            double a_curr = alpha0;
            for (int bi = 0; bi < 20; ++bi) {
                const auto trial = eval_at(a_curr);
                if (!armijo(trial) || (bi > 0 && trial.value >= prev.value)) {
                    zoom(prev, trial);
                    break;
                }
                if (accept_or_save(trial)) break;
                if (trial.slope >= 0.0) {
                    zoom(trial, prev);
                    break;
                }
                prev = trial;
                a_curr = std::min(a_curr * 2.0, 64.0);
                if (a_curr == prev.alpha) break;
            }

            if (!step_ok && best_f < f) {
                x_trial.swap(best_x);
                g_trial.swap(best_g);
                f_next = best_f;
                step_ok = true;
            }
            if (!step_ok) {
                // Continue below any non-finite trials already bracketed.
                double a = backtrack_from * 0.5;
                for (int k = 0; k < 35; ++k) {
                    const auto trial = eval_at(a);
                    if (armijo(trial)) {
                        f_next = trial.value;
                        step_ok = true;
                        break;
                    }
                    a *= 0.5;
                    if (a < 1e-15) break;
                }
            }
        } else {
            // Bounded projected Armijo backtracking line search
            double a = alpha0;
            for (int k = 0; k < 40; ++k) {
                double gs = 0.0;
                for (std::size_t j = 0; j < n; ++j) {
                    const double l = lb ? lb[j] : -std::numeric_limits<double>::infinity();
                    const double u = ub ? ub[j] : std::numeric_limits<double>::infinity();
                    x_trial[j] = clamp_scalar(res.x[j] + a * d[j], l, u);
                    gs += g[j] * (x_trial[j] - res.x[j]);
                }
                if (gs < 0.0) {
                    const double fc = eval_fg(x_trial.data(), g_trial.data());
                    if (std::isfinite(fc) && all_finite(g_trial.data(), n) && fc <= f + opts.c1 * gs) {
                        f_next = fc;
                        step_ok = true;
                        break;
                    }
                }
                a *= 0.5;
                if (a < 1e-15) break;
            }
        }

        if (!step_ok) {
            break;
        }

        const double f_diff = f - f_next;
        const double objective_scale = std::max(std::abs(f), std::abs(f_next));
        const double f_scale = std::max(objective_scale, 1.0);
        res.x.swap(x_trial);
        g.swap(g_trial);
        f = f_next;
        res.iterations += 1;
        res.grad_norm = projected_grad_inf_norm(res.x.data(), g.data(), n, lb, ub);

        if (res.grad_norm <= opts.gtol) {
            res.converged = true;
            break;
        }
        if (opts.ftol > 0.0 && f_diff >= 0.0 && f_diff <= opts.ftol * f_scale) {
            ++small_f_streak;
            if (small_f_streak >= 3) {
                res.converged = true;
                break;
            }
        } else {
            small_f_streak = 0;
        }
        if (res.iterations == opts.max_iters) break;

        // The old point and gradient are now in the trial buffers.
        double sy = 0.0, ss = 0.0, yy = 0.0, slope_sum = 0.0;
        for (std::size_t j = 0; j < n; ++j) {
            const double s = res.x[j] - x_trial[j];
            const double y = g[j] - g_trial[j];
            if (!has_bounds) slope_sum += s * (g[j] + g_trial[j]);
            x_trial[j] = s;
            g_trial[j] = y;
            sy += s * y;
            ss += s * s;
            yy += y * y;
        }
        if (sy > 1e-12 * std::sqrt(ss) * std::sqrt(yy)) {
            if (history.size() < m_cap) {
                history.emplace_back(n);
            } else if (++first == m_cap) {
                first = 0;
            }
            auto& pair = pair_at(history.size() - 1);
            pair.s.swap(x_trial);
            pair.y.swap(g_trial);
            pair.rho = 1.0 / sy;
            pair.scale = 1.0;
            if (!has_bounds) {
                // The endpoint curvature of the cubic along s is s'y plus
                // this correction. Use it only when resolved and within a
                // factor of two of the positive secant curvature. Replacing
                // y by y / scale cancels in both products rho*y, leaving
                // just alpha and the initial inverse-Hessian scale to adjust.
                const double adjustment = 3.0 * (2.0 * f_diff + slope_sum);
                if (f_diff > 16.0 * std::numeric_limits<double>::epsilon() * objective_scale &&
                    adjustment > -0.5 * sy && adjustment < sy && std::isfinite(sy + adjustment)) {
                    pair.scale = sy / (sy + adjustment);
                }
                initial_scale = yy > 1e-30 ? (sy / yy) * pair.scale : 1.0;
            }
        }
    }

    res.cost = f;
    return res;
}

BaResult schur_ba_solve(
    std::size_t n_cams,
    std::size_t n_points,
    const double* init_cam_poses,
    const double* init_points_3d,
    const BaObservation* observations,
    std::size_t n_obs,
    const BaIntrinsics& intrinsics,
    const BaOptions& opts) {
    return schur_ba_solve(n_cams, n_points, init_cam_poses, init_points_3d,
                          observations, n_obs, &intrinsics, false, opts);
}

BaResult schur_ba_solve(
    std::size_t n_cams,
    std::size_t n_points,
    const double* init_cam_poses,
    const double* init_points_3d,
    const BaObservation* observations,
    std::size_t n_obs,
    const BaIntrinsics* intrinsics,
    bool per_camera_intrinsics,
    const BaOptions& opts) {
    if (n_cams > 0 && !init_cam_poses) {
        throw std::invalid_argument("init_cam_poses must not be null");
    }
    if (n_points > 0 && !init_points_3d) {
        throw std::invalid_argument("init_points_3d must not be null");
    }
    if (n_obs > 0 && !observations) {
        throw std::invalid_argument("observations must not be null");
    }
    if (!intrinsics) {
        throw std::invalid_argument("intrinsics must not be null");
    }
    if (!(opts.loss_scale > 0.0) || !std::isfinite(opts.loss_scale)) {
        throw std::invalid_argument("loss_scale must be positive and finite");
    }
    if (!(opts.init_lambda > 0.0) || !std::isfinite(opts.init_lambda)) {
        throw std::invalid_argument("init_lambda must be positive and finite");
    }
    if (n_cams > 0 && !all_finite(init_cam_poses, n_cams * 6)) {
        throw std::invalid_argument("init_cam_poses must be finite");
    }
    if (n_points > 0 && !all_finite(init_points_3d, n_points * 3)) {
        throw std::invalid_argument("init_points_3d must be finite");
    }

    const std::size_t n_intr = per_camera_intrinsics ? n_cams : 1;
    for (std::size_t i = 0; i < n_intr; ++i) {
        const auto& K = intrinsics[i];
        if (!std::isfinite(K.fx) || !std::isfinite(K.fy) ||
            !std::isfinite(K.cx) || !std::isfinite(K.cy) ||
            K.fx == 0.0 || K.fy == 0.0) {
            throw std::invalid_argument("invalid camera intrinsics");
        }
    }

    for (std::size_t k = 0; k < n_obs; ++k) {
        const auto& ob = observations[k];
        if (ob.cam_idx < 0 || static_cast<std::size_t>(ob.cam_idx) >= n_cams) {
            throw std::out_of_range("observation cam_idx out of range");
        }
        if (ob.pt_idx < 0 || static_cast<std::size_t>(ob.pt_idx) >= n_points) {
            throw std::out_of_range("observation pt_idx out of range");
        }
        if (!std::isfinite(ob.obs_x) || !std::isfinite(ob.obs_y) ||
            !std::isfinite(ob.weight) || ob.weight < 0.0) {
            throw std::invalid_argument("invalid observation values");
        }
    }

    BaResult result;
    result.cam_poses.assign(init_cam_poses, init_cam_poses + n_cams * 6);
    result.points_3d.assign(init_points_3d, init_points_3d + n_points * 3);

    if (n_obs == 0 || n_points == 0 || n_cams == 0) {
        result.converged = true;
        return result;
    }

    const std::size_t fixed_cams = static_cast<std::size_t>(
        std::clamp(opts.fixed_cams, 0, static_cast<int>(n_cams)));
    const std::size_t free_cams = n_cams - fixed_cams;
    const std::size_t cam_dim = free_cams * 6;

    // Group observations by point index (CSR) so point blocks can be solved cleanly in parallel.
    std::vector<std::size_t> pt_counts(n_points, 0);
    for (std::size_t k = 0; k < n_obs; ++k) {
        pt_counts[static_cast<std::size_t>(observations[k].pt_idx)] += 1;
    }
    std::vector<std::size_t> pt_offsets(n_points + 1, 0);
    for (std::size_t p = 0; p < n_points; ++p) {
        pt_offsets[p + 1] = pt_offsets[p] + pt_counts[p];
    }
    std::vector<std::size_t> pt_obs(n_obs);
    std::vector<std::size_t> cursor = pt_offsets;
    for (std::size_t k = 0; k < n_obs; ++k) {
        const auto p = static_cast<std::size_t>(observations[k].pt_idx);
        pt_obs[cursor[p]++] = k;
    }
    for (std::size_t p = 0; p < n_points; ++p) {
        std::sort(pt_obs.begin() + static_cast<std::ptrdiff_t>(pt_offsets[p]),
                  pt_obs.begin() + static_cast<std::ptrdiff_t>(pt_offsets[p + 1]),
                  [&](std::size_t a, std::size_t b) {
                      return observations[a].cam_idx < observations[b].cam_idx;
                  });
    }

    auto get_intr = [&](std::size_t c) -> const BaIntrinsics& {
        return intrinsics[per_camera_intrinsics ? c : 0];
    };

    auto eval_state = [&](const std::vector<double>& poses,
                          const std::vector<double>& pts,
                          bool require_positive_z,
                          double& out_cost,
                          double& out_rmse) -> bool {
        std::vector<double> R_all(n_cams * 9);
        for (std::size_t c = 0; c < n_cams; ++c) {
            rodrigues_to_mat(poses.data() + c * 6, R_all.data() + c * 9);
        }
        double cost_sum = 0.0;
        double sq_sum = 0.0;
        const double s2 = opts.loss_scale * opts.loss_scale;
        for (std::size_t k = 0; k < n_obs; ++k) {
            const auto& ob = observations[k];
            const auto c = static_cast<std::size_t>(ob.cam_idx);
            const auto p = static_cast<std::size_t>(ob.pt_idx);
            const double* R = R_all.data() + c * 9;
            const double* t = poses.data() + c * 6 + 3;
            const double* X = pts.data() + p * 3;

            const double Xc = R[0] * X[0] + R[1] * X[1] + R[2] * X[2] + t[0];
            const double Yc = R[3] * X[0] + R[4] * X[1] + R[5] * X[2] + t[1];
            const double Zc = R[6] * X[0] + R[7] * X[1] + R[8] * X[2] + t[2];
            if (require_positive_z ? !(Zc > 1e-9) : (std::abs(Zc) < 1e-12)) {
                return false;
            }
            if (!std::isfinite(Xc) || !std::isfinite(Yc) || !std::isfinite(Zc)) {
                return false;
            }
            const auto& K = get_intr(c);
            const double inv_z = 1.0 / Zc;
            const double eu = K.fx * (Xc * inv_z) + K.cx - ob.obs_x;
            const double ev = K.fy * (Yc * inv_z) + K.cy - ob.obs_y;
            const double r2 = eu * eu + ev * ev;
            sq_sum += r2;
            if (opts.loss == RobustLoss::trivial) {
                cost_sum += 0.5 * ob.weight * r2;
            } else {
                cost_sum += 0.5 * ob.weight * s2 * robust_rho(r2, opts.loss, opts.loss_scale);
            }
        }
        if (!std::isfinite(cost_sum) || !std::isfinite(sq_sum)) return false;
        out_cost = cost_sum;
        out_rmse = std::sqrt(sq_sum / static_cast<double>(n_obs));
        return true;
    };

    double cost = 0.0;
    double rmse = 0.0;
    if (!eval_state(result.cam_poses, result.points_3d, false, cost, rmse)) {
        throw std::runtime_error("Initial bundle adjustment state has degenerate camera projection");
    }
    result.initial_rmse = rmse;
    result.final_rmse = rmse;
    result.cost = cost;

    bool all_initial_z_pos = true;
    {
        std::vector<double> R_all(n_cams * 9);
        for (std::size_t c = 0; c < n_cams; ++c) {
            rodrigues_to_mat(result.cam_poses.data() + c * 6, R_all.data() + c * 9);
        }
        for (std::size_t k = 0; k < n_obs; ++k) {
            const auto c = static_cast<std::size_t>(observations[k].cam_idx);
            const auto p = static_cast<std::size_t>(observations[k].pt_idx);
            const double* R = R_all.data() + c * 9;
            const double* t = result.cam_poses.data() + c * 6 + 3;
            const double* X = result.points_3d.data() + p * 3;
            const double Zc = R[6] * X[0] + R[7] * X[1] + R[8] * X[2] + t[2];
            if (!(Zc > 0.0)) {
                all_initial_z_pos = false;
                break;
            }
        }
    }

    const int workers = std::min<int>(detail::worker_limit(), static_cast<int>(std::max<std::size_t>(1, n_points)));
    const bool use_parallel_schur = (workers > 1 && cam_dim <= 300);

    std::vector<double> R_cams(n_cams * 9);
    std::vector<double> Vp_all(n_points * 9);
    std::vector<double> V_inv_all(n_points * 9);
    std::vector<double> V_inv_gp_all(n_points * 3);
    std::vector<double> gp_all(n_points * 3);
    std::vector<double> Dp_all(n_points * 3);

    // Compact per-point observed free-camera W_{cf, p} blocks (6 x 3 = 18 doubles).
    struct PointCamBlock {
        std::size_t cf = 0;
        std::array<double, 18> W{}; // 6 x 3 row-major
    };
    std::vector<std::vector<PointCamBlock>> pt_W_blocks(n_points);

    std::vector<double> S(cam_dim * cam_dim);
    std::vector<double> rhs(cam_dim);
    std::vector<double> U_diag_blocks(free_cams * 36);
    std::vector<double> gc_all(cam_dim);
    std::vector<double> Dc_all(cam_dim);
    std::vector<double> dc(cam_dim);
    std::vector<double> dp(n_points * 3);
    std::vector<double> poses_cand(n_cams * 6);
    std::vector<double> pts_cand(n_points * 3);

    double lambda = opts.init_lambda;
    double nu = 2.0;

    for (std::size_t iter = 0; iter < opts.max_iters; ++iter) {
        for (std::size_t c = 0; c < n_cams; ++c) {
            rodrigues_to_mat(result.cam_poses.data() + c * 6, R_cams.data() + c * 9);
        }

        // Step 1: Compute per-observation residuals & Jacobians grouped by point,
        // accumulate V_p, g_p, U_cf, g_c, and store W_{cf, p} blocks in parallel.
        const std::size_t n_threads = static_cast<std::size_t>(workers);
        std::vector<std::vector<double>> U_local(n_threads, std::vector<double>(free_cams * 36, 0.0));
        std::vector<std::vector<double>> gc_local(n_threads, std::vector<double>(cam_dim, 0.0));

        detail::partition(n_points, workers, [&](std::size_t begin, std::size_t end, std::size_t tid) {
            double* U_t = U_local[tid].data();
            double* gc_t = gc_local[tid].data();

            for (std::size_t p = begin; p < end; ++p) {
                const std::size_t obs_begin = pt_offsets[p];
                const std::size_t obs_end = pt_offsets[p + 1];

                double Vp[9]{};
                double gp[3]{};
                auto& w_blocks = pt_W_blocks[p];
                w_blocks.clear();

                const double* X = result.points_3d.data() + p * 3;
                std::size_t prev_cf = std::numeric_limits<std::size_t>::max();

                for (std::size_t idx = obs_begin; idx < obs_end; ++idx) {
                    const auto& ob = observations[pt_obs[idx]];
                    const auto c = static_cast<std::size_t>(ob.cam_idx);
                    const double* R = R_cams.data() + c * 9;
                    const double* t = result.cam_poses.data() + c * 6 + 3;

                    const double px = R[0] * X[0] + R[1] * X[1] + R[2] * X[2];
                    const double py = R[3] * X[0] + R[4] * X[1] + R[5] * X[2];
                    const double pz = R[6] * X[0] + R[7] * X[1] + R[8] * X[2];

                    const double Xc = px + t[0];
                    const double Yc = py + t[1];
                    const double Zc = pz + t[2];
                    const double inv_z = 1.0 / Zc;
                    const double inv_z2 = inv_z * inv_z;

                    const auto& K = get_intr(c);
                    const double eu = K.fx * (Xc * inv_z) + K.cx - ob.obs_x;
                    const double ev = K.fy * (Yc * inv_z) + K.cy - ob.obs_y;
                    const double r2 = eu * eu + ev * ev;
                    const double w = ob.weight * robust_weight(r2, opts.loss, opts.loss_scale);
                    if (w == 0.0) continue;

                    // J_proj (2 x 3)
                    const double jp00 = K.fx * inv_z;
                    const double jp02 = -K.fx * Xc * inv_z2;
                    const double jp11 = K.fy * inv_z;
                    const double jp12 = -K.fy * Yc * inv_z2;

                    // J_pt (2 x 3) = J_proj * R
                    double Jp[6];
                    for (int col = 0; col < 3; ++col) {
                        Jp[col]     = jp00 * R[col]     + jp02 * R[6 + col];
                        Jp[3 + col] = jp11 * R[3 + col] + jp12 * R[6 + col];
                    }

                    for (int a = 0; a < 3; ++a) {
                        gp[a] += w * (Jp[a] * eu + Jp[3 + a] * ev);
                        for (int b = 0; b < 3; ++b) {
                            Vp[a * 3 + b] += w * (Jp[a] * Jp[b] + Jp[3 + a] * Jp[3 + b]);
                        }
                    }

                    if (c >= fixed_cams) {
                        const std::size_t cf = c - fixed_cams;
                        // J_cam (2 x 6): [J_proj * (-[p_rot]_x), J_proj]
                        const double Jc[12] = {
                            jp02 * py,               jp00 * pz - jp02 * px, -jp00 * py, jp00, 0.0,  jp02,
                            -jp11 * pz + jp12 * py, -jp12 * px,              jp11 * px, 0.0,  jp11, jp12,
                        };

                        double* U_cf = U_t + cf * 36;
                        double* gc_cf = gc_t + cf * 6;
                        for (int a = 0; a < 6; ++a) {
                            gc_cf[a] += w * (Jc[a] * eu + Jc[6 + a] * ev);
                            for (int b = 0; b < 6; ++b) {
                                U_cf[a * 6 + b] += w * (Jc[a] * Jc[b] + Jc[6 + a] * Jc[6 + b]);
                            }
                        }

                        if (cf != prev_cf) {
                            w_blocks.emplace_back();
                            w_blocks.back().cf = cf;
                            prev_cf = cf;
                        }
                        auto& Wb = w_blocks.back().W;
                        for (int a = 0; a < 6; ++a) {
                            for (int b = 0; b < 3; ++b) {
                                Wb[static_cast<std::size_t>(a) * 3 + static_cast<std::size_t>(b)] +=
                                    w * (Jc[a] * Jp[b] + Jc[6 + a] * Jp[3 + b]);
                            }
                        }
                    }
                }

                for (int i = 0; i < 9; ++i) {
                    Vp_all[p * 9 + static_cast<std::size_t>(i)] = Vp[i];
                }
                for (int a = 0; a < 3; ++a) {
                    gp_all[p * 3 + static_cast<std::size_t>(a)] = gp[a];
                    Dp_all[p * 3 + static_cast<std::size_t>(a)] = std::max(Vp[a * 3 + a], 1e-6);
                }
            }
        });

        std::fill(U_diag_blocks.begin(), U_diag_blocks.end(), 0.0);
        std::fill(gc_all.begin(), gc_all.end(), 0.0);
        for (std::size_t t = 0; t < n_threads; ++t) {
            for (std::size_t i = 0; i < free_cams * 36; ++i) {
                U_diag_blocks[i] += U_local[t][i];
            }
            for (std::size_t i = 0; i < cam_dim; ++i) {
                gc_all[i] += gc_local[t][i];
            }
        }
        for (std::size_t cf = 0; cf < free_cams; ++cf) {
            for (std::size_t a = 0; a < 6; ++a) {
                Dc_all[cf * 6 + a] = std::max(U_diag_blocks[cf * 36 + a * 6 + a], 1e-6);
            }
        }

        const double gnorm = std::max(
            norm_inf_vec(gc_all.data(), cam_dim),
            norm_inf_vec(gp_all.data(), n_points * 3));
        if (gnorm <= opts.gtol) {
            result.converged = true;
            break;
        }

        bool accepted = false;
        while (lambda <= 1e16) {
            // Step 2: Invert each 3x3 block V_p^{-1} in parallel.
            std::atomic<bool> inv_ok{true};
            detail::partition(n_points, workers, [&](std::size_t begin, std::size_t end, std::size_t /*tid*/) {
                for (std::size_t p = begin; p < end; ++p) {
                    double Vp_damped[9];
                    for (int i = 0; i < 9; ++i) {
                        Vp_damped[i] = Vp_all[p * 9 + static_cast<std::size_t>(i)];
                    }
                    for (int a = 0; a < 3; ++a) {
                        Vp_damped[a * 3 + a] += lambda * Dp_all[p * 3 + static_cast<std::size_t>(a)];
                    }
                    double* V_inv = V_inv_all.data() + p * 9;
                    if (!invert_spd_3x3(Vp_damped, V_inv)) {
                        inv_ok.store(false, std::memory_order_relaxed);
                        continue;
                    }
                    const double* gp = gp_all.data() + p * 3;
                    double* V_inv_gp = V_inv_gp_all.data() + p * 3;
                    for (int a = 0; a < 3; ++a) {
                        V_inv_gp[a] = V_inv[a * 3 + 0] * gp[0] +
                                      V_inv[a * 3 + 1] * gp[1] +
                                      V_inv[a * 3 + 2] * gp[2];
                    }
                }
            });

            if (!inv_ok.load(std::memory_order_relaxed)) {
                lambda *= nu;
                nu *= 2.0;
                continue;
            }

            // Step 3: Form & solve Schur-complement camera system (U - W V^-1 W^T) dc = -g_c + W V^-1 g_p
            if (cam_dim > 0) {
                std::fill(S.begin(), S.end(), 0.0);
                std::fill(rhs.begin(), rhs.end(), 0.0);

                auto accum_point_schur = [&](std::size_t p, double* S_dst, double* rhs_dst) {
                    const auto& w_blocks = pt_W_blocks[p];
                    if (w_blocks.empty()) return;
                    const double* V_inv = V_inv_all.data() + p * 9;
                    const double* V_inv_gp = V_inv_gp_all.data() + p * 3;

                    for (std::size_t a_idx = 0; a_idx < w_blocks.size(); ++a_idx) {
                        const std::size_t cf_a = w_blocks[a_idx].cf;
                        const auto& Wa = w_blocks[a_idx].W;
                        double* rhs_a = rhs_dst + cf_a * 6;
                        for (int i = 0; i < 6; ++i) {
                            rhs_a[i] += Wa[static_cast<std::size_t>(i) * 3 + 0] * V_inv_gp[0] +
                                        Wa[static_cast<std::size_t>(i) * 3 + 1] * V_inv_gp[1] +
                                        Wa[static_cast<std::size_t>(i) * 3 + 2] * V_inv_gp[2];
                        }

                        // WVinv = Wa * V_inv (6 x 3)
                        double WVinv[18];
                        for (int i = 0; i < 6; ++i) {
                            for (int j = 0; j < 3; ++j) {
                                WVinv[i * 3 + j] =
                                    Wa[static_cast<std::size_t>(i) * 3 + 0] * V_inv[0 * 3 + j] +
                                    Wa[static_cast<std::size_t>(i) * 3 + 1] * V_inv[1 * 3 + j] +
                                    Wa[static_cast<std::size_t>(i) * 3 + 2] * V_inv[2 * 3 + j];
                            }
                        }

                        for (std::size_t b_idx = a_idx; b_idx < w_blocks.size(); ++b_idx) {
                            const std::size_t cf_b = w_blocks[b_idx].cf;
                            const auto& Wb = w_blocks[b_idx].W;
                            for (int i = 0; i < 6; ++i) {
                                const std::size_t row = cf_a * 6 + static_cast<std::size_t>(i);
                                for (int j = 0; j < 6; ++j) {
                                    const std::size_t col = cf_b * 6 + static_cast<std::size_t>(j);
                                    const double val =
                                        WVinv[i * 3 + 0] * Wb[static_cast<std::size_t>(j) * 3 + 0] +
                                        WVinv[i * 3 + 1] * Wb[static_cast<std::size_t>(j) * 3 + 1] +
                                        WVinv[i * 3 + 2] * Wb[static_cast<std::size_t>(j) * 3 + 2];
                                    S_dst[row * cam_dim + col] -= val;
                                    if (cf_a != cf_b) {
                                        S_dst[col * cam_dim + row] -= val;
                                    }
                                }
                            }
                        }
                    }
                };

                if (use_parallel_schur) {
                    std::vector<std::vector<double>> S_local(n_threads, std::vector<double>(cam_dim * cam_dim, 0.0));
                    std::vector<std::vector<double>> rhs_local(n_threads, std::vector<double>(cam_dim, 0.0));
                    detail::partition(n_points, workers, [&](std::size_t begin, std::size_t end, std::size_t tid) {
                        for (std::size_t p = begin; p < end; ++p) {
                            accum_point_schur(p, S_local[tid].data(), rhs_local[tid].data());
                        }
                    });
                    for (std::size_t t = 0; t < n_threads; ++t) {
                        for (std::size_t i = 0; i < cam_dim * cam_dim; ++i) S[i] += S_local[t][i];
                        for (std::size_t i = 0; i < cam_dim; ++i) rhs[i] += rhs_local[t][i];
                    }
                } else {
                    for (std::size_t p = 0; p < n_points; ++p) {
                        accum_point_schur(p, S.data(), rhs.data());
                    }
                }

                // Add damped U blocks and -g_c
                for (std::size_t cf = 0; cf < free_cams; ++cf) {
                    const double* U_cf = U_diag_blocks.data() + cf * 36;
                    for (std::size_t i = 0; i < 6; ++i) {
                        const std::size_t row = cf * 6 + i;
                        rhs[row] -= gc_all[row];
                        for (std::size_t j = 0; j < 6; ++j) {
                            const std::size_t col = cf * 6 + j;
                            S[row * cam_dim + col] += U_cf[i * 6 + j];
                        }
                        S[row * cam_dim + row] += lambda * Dc_all[row];
                    }
                }

                auto S_work = S;
                dc = rhs;
                bool solved = cholesky_solve(S_work, dc, cam_dim);
                if (!solved) {
                    dc = rhs;
                    solved = lu_solve(S, dc, cam_dim);
                }
                if (!solved) {
                    lambda *= nu;
                    nu *= 2.0;
                    continue;
                }
            }

            // Step 4: Back-substitute dp = -V^-1 g_p - V^-1 W^T dc in parallel.
            detail::partition(n_points, workers, [&](std::size_t begin, std::size_t end, std::size_t /*tid*/) {
                for (std::size_t p = begin; p < end; ++p) {
                    double wt_dc[3]{};
                    for (const auto& blk : pt_W_blocks[p]) {
                        const double* dc_cf = dc.data() + blk.cf * 6;
                        for (int j = 0; j < 3; ++j) {
                            double sum = 0.0;
                            for (int i = 0; i < 6; ++i) {
                                sum += blk.W[static_cast<std::size_t>(i) * 3 + static_cast<std::size_t>(j)] * dc_cf[i];
                            }
                            wt_dc[j] += sum;
                        }
                    }
                    const double* V_inv = V_inv_all.data() + p * 9;
                    const double* V_inv_gp = V_inv_gp_all.data() + p * 3;
                    double* dp_p = dp.data() + p * 3;
                    for (int a = 0; a < 3; ++a) {
                        dp_p[a] = -V_inv_gp[a] - (V_inv[a * 3 + 0] * wt_dc[0] +
                                                  V_inv[a * 3 + 1] * wt_dc[1] +
                                                  V_inv[a * 3 + 2] * wt_dc[2]);
                    }
                }
            });

            // Candidate state update
            for (std::size_t c = 0; c < n_cams; ++c) {
                if (c < fixed_cams) {
                    for (std::size_t i = 0; i < 6; ++i) {
                        poses_cand[c * 6 + i] = result.cam_poses[c * 6 + i];
                    }
                } else {
                    const std::size_t cf = c - fixed_cams;
                    compose_so3_left(dc.data() + cf * 6, result.cam_poses.data() + c * 6, poses_cand.data() + c * 6);
                    poses_cand[c * 6 + 3] = result.cam_poses[c * 6 + 3] + dc[cf * 6 + 3];
                    poses_cand[c * 6 + 4] = result.cam_poses[c * 6 + 4] + dc[cf * 6 + 4];
                    poses_cand[c * 6 + 5] = result.cam_poses[c * 6 + 5] + dc[cf * 6 + 5];
                }
            }
            for (std::size_t i = 0; i < n_points * 3; ++i) {
                pts_cand[i] = result.points_3d[i] + dp[i];
            }

            const double step_norm = std::sqrt(
                dot_vec(dc.data(), dc.data(), cam_dim) +
                dot_vec(dp.data(), dp.data(), n_points * 3));
            const double state_norm = std::sqrt(
                dot_vec(result.cam_poses.data(), result.cam_poses.data(), n_cams * 6) +
                dot_vec(result.points_3d.data(), result.points_3d.data(), n_points * 3));

            double cost_cand = 0.0;
            double rmse_cand = 0.0;
            if (!eval_state(poses_cand, pts_cand, all_initial_z_pos, cost_cand, rmse_cand)) {
                lambda *= nu;
                nu *= 2.0;
                continue;
            }

            const double actual_red = cost - cost_cand;
            double pred_red = 0.0;
            for (std::size_t i = 0; i < cam_dim; ++i) {
                pred_red += 0.5 * dc[i] * (lambda * Dc_all[i] * dc[i] - gc_all[i]);
            }
            for (std::size_t i = 0; i < n_points * 3; ++i) {
                pred_red += 0.5 * dp[i] * (lambda * Dp_all[i] * dp[i] - gp_all[i]);
            }
            if (!(pred_red > 0.0)) {
                pred_red = std::max(1e-30, -dot_vec(gc_all.data(), dc.data(), cam_dim) -
                                            dot_vec(gp_all.data(), dp.data(), n_points * 3));
            }

            if (actual_red > 0.0) {
                const double rho = actual_red / pred_red;
                result.cam_poses.swap(poses_cand);
                result.points_3d.swap(pts_cand);
                cost = cost_cand;
                rmse = rmse_cand;
                result.final_rmse = rmse;
                result.cost = cost;
                result.iterations += 1;

                const double t = 2.0 * rho - 1.0;
                lambda = std::max(1e-15, lambda * std::max(1.0 / 3.0, 1.0 - t * t * t));
                nu = 2.0;
                accepted = true;

                if ((actual_red <= opts.ftol * std::max(1e-12, cost) && rho > 0.25 &&
                     pred_red <= opts.ftol * std::max(1e-12, cost)) ||
                    (step_norm <= opts.xtol * (opts.xtol + state_norm) && rho > 0.1)) {
                    result.converged = true;
                }
                break;
            }

            lambda *= nu;
            nu *= 2.0;
        }

        if (result.converged || !accepted) {
            break;
        }
    }

    return result;
}

} // namespace slimcv::optimize
