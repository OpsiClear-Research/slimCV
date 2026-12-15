#include "slimcv/usac.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

namespace slimcv {
namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kSqrtPi = 1.772453850905516027298167483341145183;
constexpr double kEulerGamma = 0.577215664901532860606512090082402431;

// ---------------------------------------------------------------------------
// Incomplete Gamma & MAGSAC++ Marginalized Scale Consensus
// ---------------------------------------------------------------------------

// Exponential integral E1(x) = Gamma(0, x) for x > 0.
double upper_gamma_zero(double x) {
    if (x <= 1.0) {
        double sum = 0.0;
        double term = 1.0;
        for (int k = 1; k <= 40; ++k) {
            term *= -x / static_cast<double>(k);
            const double add = term / static_cast<double>(k);
            sum += add;
            if (std::abs(add) <= 1e-16 * (1.0 + std::abs(sum))) break;
        }
        return -kEulerGamma - std::log(x) - sum;
    }
    // Modified Lentz continued fraction: E1(x) = exp(-x) / (x + 1 - 1^2/(x+3 - 2^2/(x+5 - ...)))
    constexpr double tiny = 1e-30;
    double b = x + 1.0;
    double c = 1.0 / tiny;
    double d = 1.0 / b;
    double h = d;
    for (int k = 1; k <= 100; ++k) {
        const double a = -static_cast<double>(k) * static_cast<double>(k);
        b += 2.0;
        d = a * d + b;
        if (std::abs(d) < tiny) d = tiny;
        c = b + a / c;
        if (std::abs(c) < tiny) c = tiny;
        d = 1.0 / d;
        const double delta = c * d;
        h *= delta;
        if (std::abs(delta - 1.0) <= 1e-15) break;
    }
    return std::exp(-x) * h;
}

// Upper incomplete gamma Gamma((dof - 1)/2, x) for dof in {1, 2, 3, 4}.
double magsac_upper_gamma(std::size_t dof, double x) {
    switch (dof) {
        case 1:
            return upper_gamma_zero(std::max(x, 1e-12));
        case 2:
            return kSqrtPi * std::erfc(std::sqrt(x));
        case 3:
            return std::exp(-x);
        case 4:
        default: {
            const double sx = std::sqrt(x);
            return 0.5 * kSqrtPi * std::erfc(sx) + sx * std::exp(-x);
        }
    }
}

// Lower incomplete gamma gamma((dof + 1)/2, x) for dof in {1, 2, 3, 4}.
double magsac_lower_gamma_next(std::size_t dof, double x) {
    switch (dof) {
        case 1:
            return 1.0 - std::exp(-x);
        case 2: {
            const double sx = std::sqrt(x);
            return 0.5 * kSqrtPi * std::erf(sx) - sx * std::exp(-x);
        }
        case 3:
            return 1.0 - (1.0 + x) * std::exp(-x);
        case 4:
        default: {
            const double sx = std::sqrt(x);
            return 0.75 * kSqrtPi * std::erf(sx) - (1.5 + x) * sx * std::exp(-x);
        }
    }
}

struct MagsacParams {
    std::size_t dof = 1;
    double threshold = 3.0;
    double sigma_max = 1.0;
    double inv_two_sigma_sq = 0.5;
    double x_max = 1.0;
    double gamma_s_xmax = 0.0;
    double c_norm = 1.0;
    double max_loss = 1.0;
    double inv_threshold_sq = 1.0;

    static MagsacParams create(std::size_t dof_in, double threshold_in) {
        MagsacParams p;
        p.dof = std::clamp<std::size_t>(dof_in, 1, 4);
        p.threshold = threshold_in;
        p.inv_threshold_sq = 1.0 / (threshold_in * threshold_in);
        // 0.99 quantiles of chi_nu for nu = 1, 2, 3, 4.
        constexpr double kQuantile99[4] = {
            2.5758293035489004,
            3.0348542587702925,
            3.3682141796518106,
            3.6437781377050794
        };
        const double k = kQuantile99[p.dof - 1];
        p.sigma_max = threshold_in / k;
        p.inv_two_sigma_sq = 0.5 / (p.sigma_max * p.sigma_max);
        p.x_max = 0.5 * k * k;
        p.gamma_s_xmax = magsac_upper_gamma(p.dof, p.x_max);
        // C(nu) * 2^((nu - 1)/2) where C(nu) = 1 / (2^(nu/2 - 1) * Gamma(nu/2))
        // simplifies to sqrt(2) / Gamma(nu/2).
        const double gamma_half_nu = std::tgamma(0.5 * static_cast<double>(p.dof));
        p.c_norm = std::sqrt(2.0) / gamma_half_nu;
        p.max_loss = p.sigma_max * p.c_norm * magsac_lower_gamma_next(p.dof, p.x_max);
        return p;
    }

    double weight(double r) const {
        if (r >= threshold) return 0.0;
        const double x = r * r * inv_two_sigma_sq;
        const double x_clamped = (dof == 1) ? std::max(x, 1e-6) : x;
        const double diff = magsac_upper_gamma(dof, x_clamped) - gamma_s_xmax;
        return std::max(0.0, (c_norm / sigma_max) * diff);
    }

    double loss(double r) const {
        if (r >= threshold) return max_loss;
        const double x = r * r * inv_two_sigma_sq;
        const double tail = (dof == 1 && x <= 1e-15)
                                ? 0.0
                                : x * (magsac_upper_gamma(dof, x) - gamma_s_xmax);
        const double val = sigma_max * c_norm * (tail + magsac_lower_gamma_next(dof, x));
        return std::clamp(val, 0.0, max_loss);
    }
};

// ---------------------------------------------------------------------------
// Compact Linear Algebra (Householder QR + One-Sided Jacobi SVD, 3x3 SVD)
// ---------------------------------------------------------------------------

// Computes right singular vectors Vt (k x k row-major, row j is j-th right singular vector,
// ordered by descending singular value) and singular_values[0..k-1] for A (nrows x k).
bool svd_right_singular(const double* A, std::size_t nrows, std::size_t k,
                        std::vector<double>& Vt_out, std::vector<double>& singular_values) {
    if (k == 0 || k > 12) return false;
    std::vector<double> R(k * k, 0.0);

    if (nrows <= k) {
        for (std::size_t r = 0; r < nrows; ++r) {
            for (std::size_t c = 0; c < k; ++c) {
                const double val = A[r * k + c];
                if (!std::isfinite(val)) return false;
                R[r * k + c] = val;
            }
        }
    } else {
        std::vector<double> M(A, A + nrows * k);
        for (double v : M) {
            if (!std::isfinite(v)) return false;
        }
        std::vector<double> v(nrows);
        for (std::size_t col = 0; col < k; ++col) {
            double norm_sq = 0.0;
            for (std::size_t r = col; r < nrows; ++r) {
                const double val = M[r * k + col];
                norm_sq += val * val;
            }
            const double norm_x = std::sqrt(norm_sq);
            if (norm_x <= 0.0) continue;
            const double x0 = M[col * k + col];
            const double alpha = (x0 >= 0.0) ? -norm_x : norm_x;
            const double v0 = x0 - alpha;
            v[col] = v0;
            double v_norm_sq = v0 * v0;
            for (std::size_t r = col + 1; r < nrows; ++r) {
                v[r] = M[r * k + col];
                v_norm_sq += v[r] * v[r];
            }
            if (v_norm_sq <= 0.0) continue;
            const double tau = 2.0 / v_norm_sq;
            for (std::size_t j = col; j < k; ++j) {
                double dot = 0.0;
                for (std::size_t r = col; r < nrows; ++r) {
                    dot += v[r] * M[r * k + j];
                }
                const double scale = tau * dot;
                for (std::size_t r = col; r < nrows; ++r) {
                    M[r * k + j] -= scale * v[r];
                }
            }
        }
        for (std::size_t r = 0; r < k; ++r) {
            for (std::size_t c = r; c < k; ++c) {
                R[r * k + c] = M[r * k + c];
            }
        }
    }

    // One-sided Jacobi SVD on R (k x k), accumulating V (k x k).
    std::vector<double> V(k * k, 0.0);
    for (std::size_t i = 0; i < k; ++i) V[i * k + i] = 1.0;

    for (int sweep = 0; sweep < 32; ++sweep) {
        bool converged = true;
        for (std::size_t p = 0; p + 1 < k; ++p) {
            for (std::size_t q = p + 1; q < k; ++q) {
                double app = 0.0, aqq = 0.0, apq = 0.0;
                for (std::size_t i = 0; i < k; ++i) {
                    const double rp = R[i * k + p];
                    const double rq = R[i * k + q];
                    app += rp * rp;
                    aqq += rq * rq;
                    apq += rp * rq;
                }
                const double scale_pq = std::sqrt(app * aqq);
                if (scale_pq <= 0.0 || std::abs(apq) <= 1e-15 * scale_pq) continue;
                converged = false;
                const double tau = (aqq - app) / (2.0 * apq);
                const double t = std::copysign(1.0, tau) / (std::abs(tau) + std::hypot(1.0, tau));
                const double c = 1.0 / std::hypot(1.0, t);
                const double s = t * c;
                for (std::size_t i = 0; i < k; ++i) {
                    const double rp = R[i * k + p];
                    const double rq = R[i * k + q];
                    R[i * k + p] = c * rp - s * rq;
                    R[i * k + q] = s * rp + c * rq;

                    const double vp = V[i * k + p];
                    const double vq = V[i * k + q];
                    V[i * k + p] = c * vp - s * vq;
                    V[i * k + q] = s * vp + c * vq;
                }
            }
        }
        if (converged) break;
    }

    std::vector<double> norms(k, 0.0);
    std::vector<std::size_t> order(k);
    for (std::size_t j = 0; j < k; ++j) {
        order[j] = j;
        double sum_sq = 0.0;
        for (std::size_t i = 0; i < k; ++i) {
            sum_sq += R[i * k + j] * R[i * k + j];
        }
        norms[j] = std::sqrt(sum_sq);
    }
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return norms[a] > norms[b];
    });

    singular_values.resize(k);
    Vt_out.resize(k * k);
    for (std::size_t j = 0; j < k; ++j) {
        const std::size_t src_col = order[j];
        singular_values[j] = norms[src_col];
        for (std::size_t row = 0; row < k; ++row) {
            Vt_out[j * k + row] = V[row * k + src_col];
        }
    }
    return true;
}

// 3x3 SVD: A = U * diag(s) * V^T (row-major 3x3).
bool svd3x3(const double* a, double* u, double* s, double* v) {
    double b[9];
    std::copy_n(a, 9, b);
    for (double val : b) {
        if (!std::isfinite(val)) return false;
    }
    std::fill_n(u, 9, 0.0);
    std::fill_n(v, 9, 0.0);
    u[0] = u[4] = u[8] = 1.0;
    v[0] = v[4] = v[8] = 1.0;

    constexpr int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
    for (int sweep = 0; sweep < 30; ++sweep) {
        double off_sq = 0.0;
        double diag_sq = b[0] * b[0] + b[4] * b[4] + b[8] * b[8];
        for (int p = 0; p < 3; ++p) {
            for (int q = 0; q < 3; ++q) {
                if (p != q) off_sq += b[3 * p + q] * b[3 * p + q];
            }
        }
        if (off_sq <= 1e-30 * std::max(1.0, diag_sq)) break;

        for (const auto& pair : pairs) {
            const int p = pair[0], q = pair[1];
            const double bpp = b[3 * p + p], bpq = b[3 * p + q];
            const double bqp = b[3 * q + p], bqq = b[3 * q + q];
            if (std::abs(bpq) + std::abs(bqp) == 0.0) continue;

            const double sum_diag = bpp + bqq;
            const double diff_off = bqp - bpq;
            double c1 = 1.0, s1 = 0.0;
            if (diff_off != 0.0) {
                const double h = std::hypot(sum_diag, diff_off);
                c1 = sum_diag / h;
                s1 = diff_off / h;
            }
            const double mpp = c1 * bpp + s1 * bqp;
            const double mpq = c1 * bpq + s1 * bqq;
            const double mqp = -s1 * bpp + c1 * bqp;
            const double mqq = -s1 * bpq + c1 * bqq;

            const double off = 0.5 * (mpq + mqp);
            double c2 = 1.0, s2 = 0.0;
            if (off != 0.0) {
                const double tau = (mpp - mqq) / (2.0 * off);
                const double t = std::copysign(1.0 / (std::abs(tau) + std::hypot(1.0, tau)), tau);
                c2 = 1.0 / std::hypot(1.0, t);
                s2 = t * c2;
            }
            const double cl = c2 * c1 - s2 * s1;
            const double sl = c2 * s1 + s2 * c1;

            for (int col = 0; col < 3; ++col) {
                const double rp = b[3 * p + col], rq = b[3 * q + col];
                b[3 * p + col] = cl * rp + sl * rq;
                b[3 * q + col] = -sl * rp + cl * rq;
            }
            for (int row = 0; row < 3; ++row) {
                const double bp = b[3 * row + p], bq = b[3 * row + q];
                b[3 * row + p] = c2 * bp + s2 * bq;
                b[3 * row + q] = -s2 * bp + c2 * bq;

                const double up = u[3 * row + p], uq = u[3 * row + q];
                u[3 * row + p] = cl * up + sl * uq;
                u[3 * row + q] = -sl * up + cl * uq;

                const double vp = v[3 * row + p], vq = v[3 * row + q];
                v[3 * row + p] = c2 * vp + s2 * vq;
                v[3 * row + q] = -s2 * vp + c2 * vq;
            }
        }
    }

    int order[3] = {0, 1, 2};
    double vals[3] = {b[0], b[4], b[8]};
    for (int k = 0; k < 3; ++k) {
        if (vals[k] < 0.0) {
            vals[k] = -vals[k];
            for (int row = 0; row < 3; ++row) u[3 * row + k] = -u[3 * row + k];
        }
    }
    if (vals[order[0]] < vals[order[1]]) std::swap(order[0], order[1]);
    if (vals[order[1]] < vals[order[2]]) std::swap(order[1], order[2]);
    if (vals[order[0]] < vals[order[1]]) std::swap(order[0], order[1]);

    double u_sorted[9], v_sorted[9];
    for (int k = 0; k < 3; ++k) {
        s[k] = vals[order[k]];
        for (int row = 0; row < 3; ++row) {
            u_sorted[3 * row + k] = u[3 * row + order[k]];
            v_sorted[3 * row + k] = v[3 * row + order[k]];
        }
    }
    std::copy_n(u_sorted, 9, u);
    std::copy_n(v_sorted, 9, v);
    return true;
}

// Symmetric 3x3 Jacobi eigensolver returning eigenvalues ascending and corresponding unit eigenvectors (rows of vecs).
void sym_eigen_3x3(const double C[9], double evals[3], double evecs[9]) {
    double a[9];
    std::copy_n(C, 9, a);
    std::fill_n(evecs, 9, 0.0);
    evecs[0] = evecs[4] = evecs[8] = 1.0;

    constexpr int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
    for (int sweep = 0; sweep < 32; ++sweep) {
        const double off = std::max({std::abs(a[1]), std::abs(a[2]), std::abs(a[5])});
        const double diag = std::abs(a[0]) + std::abs(a[4]) + std::abs(a[8]);
        if (off <= 1e-15 * std::max(1.0, diag)) break;
        for (const auto& pair : pairs) {
            const int p = pair[0], q = pair[1];
            const double apq = a[3 * p + q];
            if (apq == 0.0) continue;
            const double tau = (a[3 * q + q] - a[3 * p + p]) / (2.0 * apq);
            const double t = std::copysign(1.0, tau) / (std::abs(tau) + std::hypot(1.0, tau));
            const double c = 1.0 / std::hypot(1.0, t);
            const double s = t * c;
            a[3 * p + p] -= t * apq;
            a[3 * q + q] += t * apq;
            a[3 * p + q] = a[3 * q + p] = 0.0;
            for (int r = 0; r < 3; ++r) {
                if (r != p && r != q) {
                    const double arp = a[3 * r + p];
                    const double arq = a[3 * r + q];
                    a[3 * r + p] = a[3 * p + r] = c * arp - s * arq;
                    a[3 * r + q] = a[3 * q + r] = s * arp + c * arq;
                }
                const double vp = evecs[3 * r + p];
                const double vq = evecs[3 * r + q];
                evecs[3 * r + p] = c * vp - s * vq;
                evecs[3 * r + q] = s * vp + c * vq;
            }
        }
    }

    int order[3] = {0, 1, 2};
    const double d[3] = {a[0], a[4], a[8]};
    if (d[order[0]] > d[order[1]]) std::swap(order[0], order[1]);
    if (d[order[1]] > d[order[2]]) std::swap(order[1], order[2]);
    if (d[order[0]] > d[order[1]]) std::swap(order[0], order[1]);

    double sorted[9];
    for (int k = 0; k < 3; ++k) {
        evals[k] = d[order[k]];
        for (int row = 0; row < 3; ++row) {
            sorted[3 * k + row] = evecs[3 * row + order[k]];
        }
    }
    std::copy_n(sorted, 9, evecs);
}

double det3x3(const double* m) {
    return m[0] * (m[4] * m[8] - m[5] * m[7]) -
           m[1] * (m[3] * m[8] - m[5] * m[6]) +
           m[2] * (m[3] * m[7] - m[4] * m[6]);
}

bool solve_linear_system(double* A, double* b, std::size_t n) {
    for (std::size_t col = 0; col < n; ++col) {
        std::size_t pivot = col;
        double max_val = std::abs(A[col * n + col]);
        for (std::size_t r = col + 1; r < n; ++r) {
            const double val = std::abs(A[r * n + col]);
            if (val > max_val) {
                max_val = val;
                pivot = r;
            }
        }
        if (max_val <= 1e-15 || !std::isfinite(max_val)) return false;
        if (pivot != col) {
            for (std::size_t j = col; j < n; ++j) std::swap(A[col * n + j], A[pivot * n + j]);
            std::swap(b[col], b[pivot]);
        }
        const double inv_diag = 1.0 / A[col * n + col];
        for (std::size_t r = col + 1; r < n; ++r) {
            const double factor = A[r * n + col] * inv_diag;
            for (std::size_t j = col + 1; j < n; ++j) {
                A[r * n + j] -= factor * A[col * n + j];
            }
            b[r] -= factor * b[col];
        }
    }
    for (std::size_t i = n; i-- > 0;) {
        double sum = b[i];
        for (std::size_t j = i + 1; j < n; ++j) sum -= A[i * n + j] * b[j];
        b[i] = sum / A[i * n + i];
        if (!std::isfinite(b[i])) return false;
    }
    return true;
}

void matmul3x3(const double* A, const double* B, double* C) {
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            C[3 * r + c] = A[3 * r] * B[c] + A[3 * r + 1] * B[3 + c] + A[3 * r + 2] * B[6 + c];
        }
    }
}

void canonicalize_sign(double* v, std::size_t len) {
    for (std::size_t i = 0; i < len; ++i) {
        if (std::abs(v[i]) > 1e-12) {
            if (v[i] < 0.0) {
                for (std::size_t j = 0; j < len; ++j) v[j] = -v[j];
            }
            return;
        }
    }
}

bool normalize_frobenius_3x3(double* m) {
    double norm_sq = 0.0;
    for (int i = 0; i < 9; ++i) {
        if (!std::isfinite(m[i])) return false;
        norm_sq += m[i] * m[i];
    }
    const double norm = std::sqrt(norm_sq);
    if (!(norm > 1e-15)) return false;
    const double inv = 1.0 / norm;
    for (int i = 0; i < 9; ++i) m[i] *= inv;
    canonicalize_sign(m, 9);
    return true;
}

bool normalize_homography_h22(double* H) {
    double norm_sq = 0.0;
    for (int i = 0; i < 9; ++i) {
        if (!std::isfinite(H[i])) return false;
        norm_sq += H[i] * H[i];
    }
    const double norm = std::sqrt(norm_sq);
    if (!(norm > 1e-15)) return false;
    if (std::abs(H[8]) > 1e-12 * norm) {
        const double inv = 1.0 / H[8];
        for (int i = 0; i < 8; ++i) H[i] *= inv;
        H[8] = 1.0;
    } else {
        const double inv = 1.0 / norm;
        for (int i = 0; i < 9; ++i) H[i] *= inv;
        canonicalize_sign(H, 9);
    }
    return true;
}

// Hartley 2D isotropic normalization for a set of indexed points with optional weights.
bool hartley_normalize_2d(const double* pts, const std::size_t* indices, const double* weights,
                          std::size_t count, double T[9], double T_inv[9]) {
    if (count == 0) return false;
    double cx = 0.0, cy = 0.0, wsum = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        const std::size_t idx = indices ? indices[i] : i;
        const double w = weights ? weights[i] : 1.0;
        if (w <= 0.0) continue;
        const double x = pts[2 * idx];
        const double y = pts[2 * idx + 1];
        if (!std::isfinite(x) || !std::isfinite(y)) return false;
        cx += w * x;
        cy += w * y;
        wsum += w;
    }
    if (!(wsum > 0.0)) return false;
    cx /= wsum;
    cy /= wsum;

    double rms_sq = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        const std::size_t idx = indices ? indices[i] : i;
        const double w = weights ? weights[i] : 1.0;
        if (w <= 0.0) continue;
        const double dx = pts[2 * idx] - cx;
        const double dy = pts[2 * idx + 1] - cy;
        rms_sq += w * (dx * dx + dy * dy);
    }
    const double scale = std::sqrt(rms_sq / (2.0 * wsum));
    if (!(scale > 1e-12) || !std::isfinite(scale)) return false;
    const double inv_s = 1.0 / scale;

    T[0] = inv_s; T[1] = 0.0;   T[2] = -cx * inv_s;
    T[3] = 0.0;   T[4] = inv_s; T[5] = -cy * inv_s;
    T[6] = 0.0;   T[7] = 0.0;   T[8] = 1.0;

    T_inv[0] = scale; T_inv[1] = 0.0;   T_inv[2] = cx;
    T_inv[3] = 0.0;   T_inv[4] = scale; T_inv[5] = cy;
    T_inv[6] = 0.0;   T_inv[7] = 0.0;   T_inv[8] = 1.0;
    return true;
}

// ---------------------------------------------------------------------------
// Samplers (Uniform, PROSAC, NAPSAC)
// ---------------------------------------------------------------------------

// FORMAL_PIN_START:USAC_SAMPLE
std::size_t uniform_index(std::mt19937_64& rng, std::size_t upper_exclusive) {
    std::uniform_int_distribution<std::size_t> dist(0, upper_exclusive - 1);
    return dist(rng);
}

void draw_uniform_sample(std::mt19937_64& rng, std::size_t pool_size, std::size_t m,
                         std::vector<std::size_t>& sample) {
    sample.resize(m);
    for (std::size_t i = 0; i < m; ++i) {
        while (true) {
            const std::size_t candidate = uniform_index(rng, pool_size);
            bool dup = false;
            for (std::size_t j = 0; j < i; ++j) {
                if (sample[j] == candidate) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                sample[i] = candidate;
                break;
            }
        }
    }
}

class ProsacSampler {
public:
    ProsacSampler(std::size_t n, std::size_t m, std::size_t max_iters, std::size_t min_iters)
        : n_(n), m_(m), pool_(m) {
        horizon_ = std::min<std::size_t>(max_iters, std::max<std::size_t>(min_iters, std::min<std::size_t>(max_iters / 2, 400)));
        if (horizon_ == 0) horizon_ = 1;
        log_denom_ = std::lgamma(static_cast<double>(n_ + 1)) -
                     std::lgamma(static_cast<double>(m_ + 1)) -
                     std::lgamma(static_cast<double>(n_ - m_ + 1));
    }

    void draw(std::mt19937_64& rng, std::size_t iter, std::vector<std::size_t>& sample) {
        if (iter == 0) {
            sample.resize(m_);
            for (std::size_t i = 0; i < m_; ++i) sample[i] = i;
            return;
        }
        if (pool_ < n_) {
            const std::size_t min_pool =
                m_ + ((n_ - m_) * std::min(iter, horizon_)) / horizon_;
            if (iter >= t_thresh_ || pool_ < min_pool) {
                const double t_curr = eval_T(pool_);
                const double t_next = eval_T(pool_ + 1);
                const double step = std::max(1.0, std::ceil(t_next - t_curr));
                t_thresh_ += static_cast<std::size_t>(step);
                pool_ = std::max(pool_ + 1, min_pool);
                if (pool_ > n_) pool_ = n_;
            }
        }
        if (pool_ < n_ && iter <= horizon_) {
            draw_uniform_sample(rng, pool_ - 1, m_ - 1, sample);
            sample.push_back(pool_ - 1);
        } else {
            draw_uniform_sample(rng, n_, m_, sample);
        }
    }

private:
    double eval_T(std::size_t k) const {
        if (k >= n_) return static_cast<double>(horizon_);
        const double log_num = std::lgamma(static_cast<double>(k + 1)) -
                               std::lgamma(static_cast<double>(m_ + 1)) -
                               std::lgamma(static_cast<double>(k - m_ + 1));
        return static_cast<double>(horizon_) * std::exp(log_num - log_denom_);
    }

    std::size_t n_;
    std::size_t m_;
    std::size_t pool_;
    std::size_t horizon_;
    std::size_t t_thresh_ = 1;
    double log_denom_ = 0.0;
};
// FORMAL_PIN_END:USAC_SAMPLE

class NapsacSampler {
public:
    NapsacSampler(std::size_t n, std::size_t m, std::size_t dim, const double* coords, double radius)
        : n_(n), m_(m), dim_(dim), coords_(coords), radius_sq_(radius * radius),
          neighbors_(n), computed_(n, 0) {}

    void draw(std::mt19937_64& rng, std::vector<std::size_t>& sample) {
        if (!coords_ || dim_ == 0 || radius_sq_ <= 0.0) {
            draw_uniform_sample(rng, n_, m_, sample);
            return;
        }
        const std::size_t anchor = uniform_index(rng, n_);
        if (!computed_[anchor]) {
            computed_[anchor] = 1;
            const double* a_ptr = coords_ + anchor * dim_;
            std::vector<std::pair<double, std::size_t>> closest;
            for (std::size_t i = 0; i < n_; ++i) {
                if (i == anchor) continue;
                const double* p_ptr = coords_ + i * dim_;
                double d2 = 0.0;
                for (std::size_t d = 0; d < dim_; ++d) {
                    const double diff = p_ptr[d] - a_ptr[d];
                    d2 += diff * diff;
                }
                if (d2 <= radius_sq_) {
                    neighbors_[anchor].push_back(i);
                } else if (neighbors_[anchor].size() + 1 < m_) {
                    closest.emplace_back(d2, i);
                }
            }
            if (neighbors_[anchor].size() + 1 < m_ && !closest.empty()) {
                const std::size_t need = m_ - 1 - neighbors_[anchor].size();
                const std::size_t take = std::min(need, closest.size());
                std::partial_sort(closest.begin(), closest.begin() + static_cast<std::ptrdiff_t>(take),
                                  closest.end(), [](const auto& x, const auto& y) { return x.first < y.first; });
                for (std::size_t k = 0; k < take; ++k) {
                    neighbors_[anchor].push_back(closest[k].second);
                }
            }
        }
        const auto& nbrs = neighbors_[anchor];
        if (nbrs.size() + 1 < m_) {
            draw_uniform_sample(rng, n_, m_, sample);
            return;
        }
        std::vector<std::size_t> local_idx;
        draw_uniform_sample(rng, nbrs.size(), m_ - 1, local_idx);
        sample.resize(m_);
        sample[0] = anchor;
        for (std::size_t k = 0; k < m_ - 1; ++k) {
            sample[k + 1] = nbrs[local_idx[k]];
        }
    }

private:
    std::size_t n_;
    std::size_t m_;
    std::size_t dim_;
    const double* coords_;
    double radius_sq_;
    std::vector<std::vector<std::size_t>> neighbors_;
    std::vector<std::uint8_t> computed_;
};

// ---------------------------------------------------------------------------
// Model Estimators
// ---------------------------------------------------------------------------

// Homography
bool homography_has_collinear(const double* pts, const std::size_t* idx) {
    constexpr int tris[4][3] = {{0, 1, 2}, {0, 1, 3}, {0, 2, 3}, {1, 2, 3}};
    for (const auto& t : tris) {
        const double x0 = pts[2 * idx[t[0]]], y0 = pts[2 * idx[t[0]] + 1];
        const double x1 = pts[2 * idx[t[1]]], y1 = pts[2 * idx[t[1]] + 1];
        const double x2 = pts[2 * idx[t[2]]], y2 = pts[2 * idx[t[2]] + 1];
        const double ux = x1 - x0, uy = y1 - y0;
        const double vx = x2 - x0, vy = y2 - y0;
        const double area2 = std::abs(ux * vy - uy * vx);
        const double e2 = std::max({ux * ux + uy * uy, vx * vx + vy * vy,
                                    (x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1)});
        if (!(area2 > 1e-9 * std::max(1.0, e2))) return true;
    }
    return false;
}

bool homography_dlt(const double* src, const double* dst, const std::size_t* indices,
                    const double* weights, std::size_t count, double H_out[9]) {
    double T1[9], T1_inv[9], T2[9], T2_inv[9];
    if (!hartley_normalize_2d(src, indices, weights, count, T1, T1_inv)) return false;
    if (!hartley_normalize_2d(dst, indices, weights, count, T2, T2_inv)) return false;

    std::vector<double> A(2 * count * 9, 0.0);
    std::size_t row_idx = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const double w = weights ? weights[i] : 1.0;
        if (w <= 0.0) continue;
        const double sw = std::sqrt(w);
        const std::size_t idx = indices ? indices[i] : i;
        const double x = T1[0] * src[2 * idx] + T1[2];
        const double y = T1[4] * src[2 * idx + 1] + T1[5];
        const double u = T2[0] * dst[2 * idx] + T2[2];
        const double v = T2[4] * dst[2 * idx + 1] + T2[5];

        double* r0 = A.data() + row_idx * 9;
        r0[3] = -sw * x;
        r0[4] = -sw * y;
        r0[5] = -sw;
        r0[6] = sw * v * x;
        r0[7] = sw * v * y;
        r0[8] = sw * v;

        double* r1 = A.data() + (row_idx + 1) * 9;
        r1[0] = sw * x;
        r1[1] = sw * y;
        r1[2] = sw;
        r1[6] = -sw * u * x;
        r1[7] = -sw * u * y;
        r1[8] = -sw * u;
        row_idx += 2;
    }
    if (row_idx < 8) return false;

    std::vector<double> Vt, sv;
    if (!svd_right_singular(A.data(), row_idx, 9, Vt, sv)) return false;

    const double* h_hat = Vt.data() + 8 * 9;
    double tmp[9];
    matmul3x3(h_hat, T1, tmp);
    matmul3x3(T2_inv, tmp, H_out);
    if (std::abs(det3x3(H_out)) <= 1e-15) return false;
    return normalize_homography_h22(H_out);
}

void homography_lm_refine(const double* src, const double* dst, const std::size_t* indices,
                          const double* weights, std::size_t count, double H[9]) {
    if (std::abs(H[8]) <= 1e-8) return;
    double h[8];
    for (int i = 0; i < 8; ++i) h[i] = H[i] / H[8];

    auto eval_err = [&](const double p[8]) -> double {
        double sum = 0.0;
        for (std::size_t i = 0; i < count; ++i) {
            const double w = weights[i];
            if (w <= 0.0) continue;
            const std::size_t idx = indices[i];
            const double x = src[2 * idx], y = src[2 * idx + 1];
            const double u = dst[2 * idx], v = dst[2 * idx + 1];
            const double Z = p[6] * x + p[7] * y + 1.0;
            if (std::abs(Z) <= 1e-9) return std::numeric_limits<double>::infinity();
            const double dx = (p[0] * x + p[1] * y + p[2]) / Z - u;
            const double dy = (p[3] * x + p[4] * y + p[5]) / Z - v;
            sum += w * (dx * dx + dy * dy);
        }
        return sum;
    };

    double cur_err = eval_err(h);
    if (!std::isfinite(cur_err)) return;
    double lambda = 1e-3;

    for (int iter = 0; iter < 10; ++iter) {
        double JtWJ[64]{};
        double JtWr[8]{};
        for (std::size_t i = 0; i < count; ++i) {
            const double w = weights[i];
            if (w <= 0.0) continue;
            const std::size_t idx = indices[i];
            const double x = src[2 * idx], y = src[2 * idx + 1];
            const double u = dst[2 * idx], v = dst[2 * idx + 1];
            const double X = h[0] * x + h[1] * y + h[2];
            const double Y = h[3] * x + h[4] * y + h[5];
            const double Z = h[6] * x + h[7] * y + 1.0;
            if (std::abs(Z) <= 1e-9) continue;
            const double invZ = 1.0 / Z;
            const double invZ2 = invZ * invZ;
            const double rx = X * invZ - u;
            const double ry = Y * invZ - v;

            const double jx[8] = {x * invZ, y * invZ, invZ, 0.0, 0.0, 0.0, -x * X * invZ2, -y * X * invZ2};
            const double jy[8] = {0.0, 0.0, 0.0, x * invZ, y * invZ, invZ, -x * Y * invZ2, -y * Y * invZ2};

            for (int r = 0; r < 8; ++r) {
                JtWr[r] -= w * (jx[r] * rx + jy[r] * ry);
                for (int c = r; c < 8; ++c) {
                    JtWJ[r * 8 + c] += w * (jx[r] * jx[c] + jy[r] * jy[c]);
                }
            }
        }
        for (int r = 0; r < 8; ++r) {
            for (int c = 0; c < r; ++c) JtWJ[r * 8 + c] = JtWJ[c * 8 + r];
            JtWJ[r * 8 + r] += lambda * std::max(1e-6, JtWJ[r * 8 + r]);
        }
        double delta[8];
        std::copy_n(JtWr, 8, delta);
        if (!solve_linear_system(JtWJ, delta, 8)) {
            lambda *= 10.0;
            continue;
        }
        double candidate[8];
        double step_sq = 0.0;
        for (int r = 0; r < 8; ++r) {
            candidate[r] = h[r] + delta[r];
            step_sq += delta[r] * delta[r];
        }
        const double new_err = eval_err(candidate);
        if (new_err < cur_err) {
            std::copy_n(candidate, 8, h);
            cur_err = new_err;
            lambda = std::max(lambda * 0.3, 1e-9);
            if (step_sq <= 1e-22) break;
        } else {
            lambda *= 5.0;
            if (lambda > 1e8) break;
        }
    }
    for (int i = 0; i < 8; ++i) H[i] = h[i];
    H[8] = 1.0;
}

double homography_residual(const double* src, const double* dst, std::size_t idx, const double* H) {
    const double x = src[2 * idx], y = src[2 * idx + 1];
    const double u = dst[2 * idx], v = dst[2 * idx + 1];
    const double z = H[6] * x + H[7] * y + H[8];
    if (std::abs(z) <= 1e-12) return 1e12;
    const double px = (H[0] * x + H[1] * y + H[2]) / z;
    const double py = (H[3] * x + H[4] * y + H[5]) / z;
    return std::hypot(px - u, py - v);
}

// Epipolar helpers (Fundamental & Essential)
void epipolar_uncondition(const double* raw, const double* T1, const double* T2, double* out) {
    // out = T2^T * raw * T1
    double tmp[9];
    matmul3x3(raw, T1, tmp);
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            out[3 * r + c] = T2[r] * tmp[c] + T2[3 + r] * tmp[3 + c] + T2[6 + r] * tmp[6 + c];
        }
    }
}

double sampson_residual(const double* src, const double* dst, std::size_t idx, const double* M) {
    const double x = src[2 * idx], y = src[2 * idx + 1];
    const double u = dst[2 * idx], v = dst[2 * idx + 1];
    const double a = M[0] * x + M[1] * y + M[2];
    const double b = M[3] * x + M[4] * y + M[5];
    const double c = M[6] * x + M[7] * y + M[8];
    const double d = M[0] * u + M[3] * v + M[6];
    const double e = M[1] * u + M[4] * v + M[7];
    const double denom = std::sqrt(a * a + b * b + d * d + e * e);
    if (!(denom > 1e-15)) return 1e12;
    return std::abs(u * a + v * b + c) / denom;
}

std::size_t solve_cubic_real(double c3, double c2, double c1, double c0, double roots[3]) {
    if (std::abs(c3) <= 1e-14) {
        if (std::abs(c2) <= 1e-14) {
            if (std::abs(c1) <= 1e-14) return 0;
            roots[0] = -c0 / c1;
            return 1;
        }
        const double disc = c1 * c1 - 4.0 * c2 * c0;
        if (disc < 0.0) return 0;
        const double sd = std::sqrt(disc);
        roots[0] = (-c1 - sd) / (2.0 * c2);
        roots[1] = (-c1 + sd) / (2.0 * c2);
        return (disc == 0.0) ? 1 : 2;
    }

    const double a = c2 / c3;
    const double b = c1 / c3;
    const double c = c0 / c3;
    const double p = b - (a * a) / 3.0;
    const double q = (2.0 * a * a * a) / 27.0 - (a * b) / 3.0 + c;
    const double half_q = 0.5 * q;
    const double third_p = p / 3.0;
    const double disc = half_q * half_q + third_p * third_p * third_p;

    std::size_t count = 0;
    if (disc <= 0.0) {
        if (std::abs(p) <= 1e-15) {
            roots[0] = -a / 3.0;
            count = 1;
        } else {
            const double r = 2.0 * std::sqrt(-third_p);
            const double arg = std::clamp((3.0 * q) / (2.0 * p) * std::sqrt(-3.0 / p), -1.0, 1.0);
            const double theta = std::acos(arg) / 3.0;
            for (int k = 0; k < 3; ++k) {
                roots[k] = r * std::cos(theta - (2.0 * kPi * k) / 3.0) - a / 3.0;
            }
            count = 3;
        }
    } else {
        const double s = std::sqrt(disc);
        roots[0] = std::cbrt(-half_q + s) + std::cbrt(-half_q - s) - a / 3.0;
        count = 1;
    }

    // Polish roots with Newton iterations.
    for (std::size_t i = 0; i < count; ++i) {
        double x = roots[i];
        for (int step = 0; step < 3; ++step) {
            const double fx = ((x + a) * x + b) * x + c;
            const double dfx = (3.0 * x + 2.0 * a) * x + b;
            if (std::abs(dfx) <= 1e-15) break;
            x -= fx / dfx;
        }
        if (std::isfinite(x)) roots[i] = x;
    }
    return count;
}

std::size_t fundamental_7pt(const double* src, const double* dst, const std::size_t* indices,
                            std::vector<double>& models) {
    models.clear();
    double T1[9], T1_inv[9], T2[9], T2_inv[9];
    if (!hartley_normalize_2d(src, indices, nullptr, 7, T1, T1_inv)) return 0;
    if (!hartley_normalize_2d(dst, indices, nullptr, 7, T2, T2_inv)) return 0;

    double A[7 * 9];
    for (std::size_t i = 0; i < 7; ++i) {
        const std::size_t idx = indices[i];
        const double x = T1[0] * src[2 * idx] + T1[2];
        const double y = T1[4] * src[2 * idx + 1] + T1[5];
        const double u = T2[0] * dst[2 * idx] + T2[2];
        const double v = T2[4] * dst[2 * idx + 1] + T2[5];
        double* row = A + i * 9;
        row[0] = u * x; row[1] = u * y; row[2] = u;
        row[3] = v * x; row[4] = v * y; row[5] = v;
        row[6] = x;     row[7] = y;     row[8] = 1.0;
    }

    std::vector<double> Vt, sv;
    if (!svd_right_singular(A, 7, 9, Vt, sv)) return 0;

    const double* f1 = Vt.data() + 7 * 9;
    const double* f2 = Vt.data() + 8 * 9;

    double F1[9], F2[9], Fp[9], Fm[9];
    std::copy_n(f1, 9, F1);
    std::copy_n(f2, 9, F2);

    double c0 = det3x3(F1);
    double c3 = det3x3(F2);
    if (std::abs(c3) < std::abs(c0)) {
        std::swap_ranges(F1, F1 + 9, F2);
        std::swap(c0, c3);
    }
    for (int i = 0; i < 9; ++i) {
        Fp[i] = F1[i] + F2[i];
        Fm[i] = F1[i] - F2[i];
    }
    const double dp = det3x3(Fp);
    const double dm = det3x3(Fm);
    const double c1 = 0.5 * (dp - dm) - c3;
    const double c2 = 0.5 * (dp + dm) - c0;

    double roots[3];
    const std::size_t nroots = solve_cubic_real(c3, c2, c1, c0, roots);
    std::size_t valid = 0;
    for (std::size_t k = 0; k < nroots; ++k) {
        double F_hat[9];
        for (int i = 0; i < 9; ++i) F_hat[i] = F1[i] + roots[k] * F2[i];
        double F[9];
        epipolar_uncondition(F_hat, T1, T2, F);
        // Enforce exact rank-2.
        double u[9], s[3], v[9];
        if (!svd3x3(F, u, s, v)) continue;
        double F_rank2[9];
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                F_rank2[3 * r + c] = u[3 * r] * s[0] * v[3 * c] + u[3 * r + 1] * s[1] * v[3 * c + 1];
            }
        }
        if (!normalize_frobenius_3x3(F_rank2)) continue;
        models.insert(models.end(), F_rank2, F_rank2 + 9);
        ++valid;
    }
    return valid;
}

bool epipolar_8pt_weighted(const double* src, const double* dst, const std::size_t* indices,
                           const double* weights, std::size_t count, bool essential,
                           double M_out[9]) {
    if (count < 8) return false;
    double T1[9], T1_inv[9], T2[9], T2_inv[9];
    if (!hartley_normalize_2d(src, indices, weights, count, T1, T1_inv)) return false;
    if (!hartley_normalize_2d(dst, indices, weights, count, T2, T2_inv)) return false;

    std::vector<double> A(count * 9);
    std::size_t used = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const double w = weights ? weights[i] : 1.0;
        if (w <= 0.0) continue;
        const double sw = std::sqrt(w);
        const std::size_t idx = indices ? indices[i] : i;
        const double x = T1[0] * src[2 * idx] + T1[2];
        const double y = T1[4] * src[2 * idx + 1] + T1[5];
        const double u = T2[0] * dst[2 * idx] + T2[2];
        const double v = T2[4] * dst[2 * idx + 1] + T2[5];
        double* row = A.data() + used * 9;
        row[0] = sw * u * x; row[1] = sw * u * y; row[2] = sw * u;
        row[3] = sw * v * x; row[4] = sw * v * y; row[5] = sw * v;
        row[6] = sw * x;     row[7] = sw * y;     row[8] = sw;
        ++used;
    }
    if (used < 8) return false;

    std::vector<double> Vt, sv;
    if (!svd_right_singular(A.data(), used, 9, Vt, sv)) return false;

    double raw[9];
    epipolar_uncondition(Vt.data() + 8 * 9, T1, T2, raw);

    double u[9], s[3], v[9];
    if (!svd3x3(raw, u, s, v)) return false;
    const double s0 = essential ? 0.5 * (s[0] + s[1]) : s[0];
    const double s1 = essential ? 0.5 * (s[0] + s[1]) : s[1];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            M_out[3 * r + c] = u[3 * r] * s0 * v[3 * c] + u[3 * r + 1] * s1 * v[3 * c + 1];
        }
    }
    return normalize_frobenius_3x3(M_out);
}

// 2D Affine
bool affine_3pt(const double* src, const double* dst, const std::size_t* indices, double A_out[9]) {
    double M1[9], M2[9], bx[3], by[3];
    for (int i = 0; i < 3; ++i) {
        const std::size_t idx = indices[i];
        const double x = src[2 * idx], y = src[2 * idx + 1];
        M1[3 * i] = M2[3 * i] = x;
        M1[3 * i + 1] = M2[3 * i + 1] = y;
        M1[3 * i + 2] = M2[3 * i + 2] = 1.0;
        bx[i] = dst[2 * idx];
        by[i] = dst[2 * idx + 1];
    }
    if (!solve_linear_system(M1, bx, 3)) return false;
    if (!solve_linear_system(M2, by, 3)) return false;
    A_out[0] = bx[0]; A_out[1] = bx[1]; A_out[2] = bx[2];
    A_out[3] = by[0]; A_out[4] = by[1]; A_out[5] = by[2];
    A_out[6] = 0.0;   A_out[7] = 0.0;   A_out[8] = 1.0;
    return true;
}

bool affine_weighted(const double* src, const double* dst, const std::size_t* indices,
                     const double* weights, std::size_t count, double A_out[9]) {
    double wsum = 0.0, mx = 0.0, my = 0.0, mu = 0.0, mv = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        const double w = weights[i];
        if (w <= 0.0) continue;
        const std::size_t idx = indices[i];
        mx += w * src[2 * idx];
        my += w * src[2 * idx + 1];
        mu += w * dst[2 * idx];
        mv += w * dst[2 * idx + 1];
        wsum += w;
    }
    if (!(wsum > 0.0)) return false;
    mx /= wsum; my /= wsum; mu /= wsum; mv /= wsum;

    double cxx = 0.0, cxy = 0.0, cyy = 0.0;
    double rx0 = 0.0, ry0 = 0.0, rx1 = 0.0, ry1 = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        const double w = weights[i];
        if (w <= 0.0) continue;
        const std::size_t idx = indices[i];
        const double dx = src[2 * idx] - mx;
        const double dy = src[2 * idx + 1] - my;
        const double du = dst[2 * idx] - mu;
        const double dv = dst[2 * idx + 1] - mv;
        cxx += w * dx * dx;
        cxy += w * dx * dy;
        cyy += w * dy * dy;
        rx0 += w * dx * du;
        ry0 += w * dy * du;
        rx1 += w * dx * dv;
        ry1 += w * dy * dv;
    }
    const double det = cxx * cyy - cxy * cxy;
    if (!(std::abs(det) > 1e-15 * std::max(1.0, (cxx + cyy) * (cxx + cyy)))) return false;
    const double inv_det = 1.0 / det;
    const double a00 = (cyy * rx0 - cxy * ry0) * inv_det;
    const double a01 = (-cxy * rx0 + cxx * ry0) * inv_det;
    const double a10 = (cyy * rx1 - cxy * ry1) * inv_det;
    const double a11 = (-cxy * rx1 + cxx * ry1) * inv_det;
    A_out[0] = a00; A_out[1] = a01; A_out[2] = mu - (a00 * mx + a01 * my);
    A_out[3] = a10; A_out[4] = a11; A_out[5] = mv - (a10 * mx + a11 * my);
    A_out[6] = 0.0; A_out[7] = 0.0; A_out[8] = 1.0;
    return std::isfinite(A_out[2]) && std::isfinite(A_out[5]);
}

double affine_residual(const double* src, const double* dst, std::size_t idx, const double* A) {
    const double x = src[2 * idx], y = src[2 * idx + 1];
    const double px = A[0] * x + A[1] * y + A[2];
    const double py = A[3] * x + A[4] * y + A[5];
    return std::hypot(px - dst[2 * idx], py - dst[2 * idx + 1]);
}

// 2D Similarity
bool similarity_weighted(const double* src, const double* dst, const std::size_t* indices,
                         const double* weights, std::size_t count, double S_out[9]) {
    double wsum = 0.0, mx = 0.0, my = 0.0, mu = 0.0, mv = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        const double w = weights ? weights[i] : 1.0;
        if (w <= 0.0) continue;
        const std::size_t idx = indices[i];
        mx += w * src[2 * idx];
        my += w * src[2 * idx + 1];
        mu += w * dst[2 * idx];
        mv += w * dst[2 * idx + 1];
        wsum += w;
    }
    if (!(wsum > 0.0)) return false;
    mx /= wsum; my /= wsum; mu /= wsum; mv /= wsum;

    double var_p = 0.0, num_a = 0.0, num_b = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        const double w = weights ? weights[i] : 1.0;
        if (w <= 0.0) continue;
        const std::size_t idx = indices[i];
        const double dx = src[2 * idx] - mx;
        const double dy = src[2 * idx + 1] - my;
        const double du = dst[2 * idx] - mu;
        const double dv = dst[2 * idx + 1] - mv;
        var_p += w * (dx * dx + dy * dy);
        num_a += w * (dx * du + dy * dv);
        num_b += w * (dx * dv - dy * du);
    }
    if (!(var_p > 1e-18)) return false;
    const double a = num_a / var_p;
    const double b = num_b / var_p;
    S_out[0] = a;   S_out[1] = -b;  S_out[2] = mu - (a * mx - b * my);
    S_out[3] = b;   S_out[4] = a;   S_out[5] = mv - (b * mx + a * my);
    S_out[6] = 0.0; S_out[7] = 0.0; S_out[8] = 1.0;
    return std::isfinite(S_out[2]) && std::isfinite(S_out[5]);
}

// 2D Line [a, b, c] with a^2 + b^2 = 1
bool line2d_2pt(const double* pts, const std::size_t* indices, double model[3]) {
    const std::size_t i0 = indices[0], i1 = indices[1];
    const double x0 = pts[2 * i0], y0 = pts[2 * i0 + 1];
    const double dx = pts[2 * i1] - x0;
    const double dy = pts[2 * i1 + 1] - y0;
    const double len = std::hypot(dx, dy);
    if (!(len > 1e-15)) return false;
    model[0] = -dy / len;
    model[1] = dx / len;
    model[2] = -(model[0] * x0 + model[1] * y0);
    canonicalize_sign(model, 3);
    return true;
}

bool line2d_weighted(const double* pts, const std::size_t* indices, const double* weights,
                     std::size_t count, double model[3]) {
    double wsum = 0.0, mx = 0.0, my = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        const double w = weights[i];
        if (w <= 0.0) continue;
        const std::size_t idx = indices[i];
        mx += w * pts[2 * idx];
        my += w * pts[2 * idx + 1];
        wsum += w;
    }
    if (!(wsum > 0.0)) return false;
    mx /= wsum;
    my /= wsum;

    double cxx = 0.0, cxy = 0.0, cyy = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        const double w = weights[i];
        if (w <= 0.0) continue;
        const std::size_t idx = indices[i];
        const double dx = pts[2 * idx] - mx;
        const double dy = pts[2 * idx + 1] - my;
        cxx += w * dx * dx;
        cxy += w * dx * dy;
        cyy += w * dy * dy;
    }
    if (cxx + cyy <= 1e-18) return false;
    // Unit eigenvector corresponding to smaller eigenvalue of 2x2 symmetric [[cxx, cxy], [cxy, cyy]].
    const double diff = cxx - cyy;
    double a = 0.0, b = 0.0;
    if (std::abs(cxy) <= 1e-18 * (cxx + cyy)) {
        if (cxx <= cyy) {
            a = 1.0; b = 0.0;
        } else {
            a = 0.0; b = 1.0;
        }
    } else {
        const double disc = std::hypot(diff, 2.0 * cxy);
        const double lambda_min = 0.5 * (cxx + cyy - disc);
        // (cxx - lambda_min) * a + cxy * b = 0 -> ( -cxy, cxx - lambda_min ) or ( cyy - lambda_min, -cxy )
        if (std::abs(cxx - lambda_min) >= std::abs(cyy - lambda_min)) {
            a = -cxy;
            b = cxx - lambda_min;
        } else {
            a = cyy - lambda_min;
            b = -cxy;
        }
        const double n = std::hypot(a, b);
        if (!(n > 0.0)) return false;
        a /= n;
        b /= n;
    }
    model[0] = a;
    model[1] = b;
    model[2] = -(a * mx + b * my);
    canonicalize_sign(model, 3);
    return true;
}

double line2d_residual(const double* pts, std::size_t idx, const double* m) {
    return std::abs(m[0] * pts[2 * idx] + m[1] * pts[2 * idx + 1] + m[2]);
}

// 3D Plane [a, b, c, d] with a^2 + b^2 + c^2 = 1
bool plane3d_3pt(const double* pts, const std::size_t* indices, double model[4]) {
    const double* p0 = pts + 3 * indices[0];
    const double* p1 = pts + 3 * indices[1];
    const double* p2 = pts + 3 * indices[2];
    const double ux = p1[0] - p0[0], uy = p1[1] - p0[1], uz = p1[2] - p0[2];
    const double vx = p2[0] - p0[0], vy = p2[1] - p0[1], vz = p2[2] - p0[2];
    const double nx = uy * vz - uz * vy;
    const double ny = uz * vx - ux * vz;
    const double nz = ux * vy - uy * vx;
    const double len = std::sqrt(nx * nx + ny * ny + nz * nz);
    if (!(len > 1e-15)) return false;
    model[0] = nx / len;
    model[1] = ny / len;
    model[2] = nz / len;
    model[3] = -(model[0] * p0[0] + model[1] * p0[1] + model[2] * p0[2]);
    canonicalize_sign(model, 4);
    return true;
}

bool plane3d_weighted(const double* pts, const std::size_t* indices, const double* weights,
                      std::size_t count, double model[4]) {
    double wsum = 0.0, mx = 0.0, my = 0.0, mz = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        const double w = weights[i];
        if (w <= 0.0) continue;
        const double* p = pts + 3 * indices[i];
        mx += w * p[0];
        my += w * p[1];
        mz += w * p[2];
        wsum += w;
    }
    if (!(wsum > 0.0)) return false;
    mx /= wsum; my /= wsum; mz /= wsum;

    double C[9]{};
    for (std::size_t i = 0; i < count; ++i) {
        const double w = weights[i];
        if (w <= 0.0) continue;
        const double* p = pts + 3 * indices[i];
        const double dx = p[0] - mx, dy = p[1] - my, dz = p[2] - mz;
        C[0] += w * dx * dx; C[1] += w * dx * dy; C[2] += w * dx * dz;
        C[4] += w * dy * dy; C[5] += w * dy * dz; C[8] += w * dz * dz;
    }
    C[3] = C[1]; C[6] = C[2]; C[7] = C[5];
    if (C[0] + C[4] + C[8] <= 1e-18) return false;

    double evals[3], evecs[9];
    sym_eigen_3x3(C, evals, evecs);
    // Smallest eigenvalue eigenvector is row 0 of evecs.
    const double nx = evecs[0], ny = evecs[1], nz = evecs[2];
    const double nrm = std::sqrt(nx * nx + ny * ny + nz * nz);
    if (!(nrm > 0.0)) return false;
    model[0] = nx / nrm;
    model[1] = ny / nrm;
    model[2] = nz / nrm;
    model[3] = -(model[0] * mx + model[1] * my + model[2] * mz);
    canonicalize_sign(model, 4);
    return true;
}

double plane3d_residual(const double* pts, std::size_t idx, const double* m) {
    const double* p = pts + 3 * idx;
    return std::abs(m[0] * p[0] + m[1] * p[1] + m[2] * p[2] + m[3]);
}

// ---------------------------------------------------------------------------
// USAC Scoring & Adaptive Trial Estimation
// ---------------------------------------------------------------------------

struct EvalMetrics {
    double score = -1.0;
    std::size_t inlier_count = 0;
};

EvalMetrics score_model(std::size_t n, const UsacModelSpec& spec, const UsacOptions& opt,
                        const MagsacParams& magsac, const double* model,
                        const std::vector<std::size_t>& eval_order, bool allow_sprt,
                        double eps_inlier_est, std::vector<double>& residuals_buf) {
    EvalMetrics m;
    const double thr = opt.threshold;

    // Wald's SPRT early rejection when enabled and an existing hypothesis exists.
    bool sprt_active = allow_sprt && opt.sprt && n >= 32 && eps_inlier_est > 0.0;
    constexpr double kSprtThreshold = 200.0;
    constexpr double kDeltaBad = 0.01;
    const double eps_safe = std::clamp(eps_inlier_est, 0.08, 0.98);
    const double lr_in = kDeltaBad / eps_safe;
    const double lr_out = (1.0 - kDeltaBad) / (1.0 - eps_safe);
    const std::size_t min_sprt_checks = std::max<std::size_t>(16, 2 * spec.min_samples);
    double lambda = 1.0;

    if (sprt_active) {
        std::size_t tested = 0;
        for (std::size_t k = 0; k < n; ++k) {
            const std::size_t idx = eval_order[k];
            const double r = spec.residual(idx, model);
            if (!std::isfinite(r)) return m;
            residuals_buf[idx] = r;
            ++tested;
            lambda *= (r <= thr) ? lr_in : lr_out;
            if (lambda > kSprtThreshold && tested >= min_sprt_checks) {
                return m;  // Early rejection: score remains -1.0.
            }
            if (lambda < 1e-12) lambda = 1e-12;
        }
    } else {
        for (std::size_t i = 0; i < n; ++i) {
            const double r = spec.residual(i, model);
            if (!std::isfinite(r)) return m;
            residuals_buf[i] = r;
        }
    }

    double total_score = 0.0;
    std::size_t inliers = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const double r = residuals_buf[i];
        if (r <= thr) ++inliers;
        switch (opt.score) {
            case UsacScore::ransac:
                if (r <= thr) total_score += 1.0;
                break;
            case UsacScore::msac:
                if (r < thr) total_score += (1.0 - (r * r) * magsac.inv_threshold_sq);
                break;
            case UsacScore::magsac_pp:
                total_score += (magsac.max_loss - magsac.loss(r));
                break;
        }
    }
    m.score = total_score;
    m.inlier_count = inliers;
    return m;
}

std::size_t adaptive_trial_limit(std::size_t inliers, std::size_t n, std::size_t m,
                                 double confidence, std::size_t max_iters) {
    if (inliers <= m || n == 0) return max_iters;
    if (inliers >= n) return 1;
    const double eps = static_cast<double>(inliers) / static_cast<double>(n);
    const double prob_good = std::pow(eps, static_cast<double>(m));
    if (prob_good >= 1.0 - 1e-12) return 1;
    if (prob_good <= 1e-15) return max_iters;
    const double num = std::log(1.0 - confidence);
    const double den = std::log(1.0 - prob_good);
    if (!(den < 0.0)) return max_iters;
    const double k = num / den;
    if (!std::isfinite(k) || k >= static_cast<double>(max_iters)) return max_iters;
    return static_cast<std::size_t>(std::ceil(k));
}

void fill_weights_for_score(std::size_t n, const UsacOptions& opt, const MagsacParams& magsac,
                            const double* residuals, std::vector<double>& weights,
                            std::vector<std::size_t>& active_indices,
                            std::vector<double>& active_weights) {
    active_indices.clear();
    active_weights.clear();
    weights.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double r = residuals[i];
        double w = 0.0;
        if (r < opt.threshold) {
            if (opt.score == UsacScore::magsac_pp) {
                w = magsac.weight(r);
            } else if (opt.score == UsacScore::msac) {
                w = 1.0 - 0.5 * (r * r) * magsac.inv_threshold_sq;
            } else {
                w = 1.0;
            }
        }
        weights[i] = w;
        if (w > 0.0) {
            active_indices.push_back(i);
            active_weights.push_back(w);
        }
    }
}

void run_irls_refit(std::size_t n, const UsacModelSpec& spec, const UsacOptions& opt,
                    const MagsacParams& magsac, std::size_t max_steps,
                    std::vector<double>& best_model, EvalMetrics& best_metrics,
                    std::vector<double>& best_residuals) {
    if (!spec.estimate_weighted || max_steps == 0) return;
    std::vector<double> weights(n), active_weights;
    std::vector<std::size_t> active_indices;
    std::vector<double> cand_model(spec.model_dim);
    std::vector<double> cand_residuals(n);
    const std::vector<std::size_t> dummy_order;

    active_indices.reserve(n);
    active_weights.reserve(n);

    for (std::size_t step = 0; step < max_steps; ++step) {
        fill_weights_for_score(n, opt, magsac, best_residuals.data(), weights,
                               active_indices, active_weights);
        if (active_indices.size() < spec.min_samples) break;
        if (!spec.estimate_weighted(active_indices.data(), active_weights.data(),
                                    active_indices.size(), cand_model.data())) {
            break;
        }
        const auto m = score_model(n, spec, opt, magsac, cand_model.data(),
                                   dummy_order, false, 0.0, cand_residuals);
        if (m.score < 0.0) break;
        const bool improved =
            (m.score > best_metrics.score + 1e-12) ||
            (m.score >= best_metrics.score - 1e-12 && m.inlier_count > best_metrics.inlier_count);
        if (!improved) break;
        best_model = cand_model;
        best_metrics = m;
        best_residuals = cand_residuals;
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

UsacResult usac_solve(std::size_t n, const UsacModelSpec& spec, const UsacOptions& opt) {
    UsacResult res;
    if (n < spec.min_samples || spec.min_samples == 0 || spec.model_dim == 0 ||
        !spec.estimate_minimal || !spec.residual ||
        !(opt.threshold > 0.0) || !std::isfinite(opt.threshold) ||
        !(opt.confidence > 0.0 && opt.confidence < 1.0) || opt.max_iterations == 0) {
        return res;
    }

    const MagsacParams magsac = MagsacParams::create(spec.dof, opt.threshold);
    std::mt19937_64 rng(opt.seed);

    // Deterministic shuffled evaluation order for unbiased Wald SPRT.
    std::vector<std::size_t> eval_order(n);
    std::iota(eval_order.begin(), eval_order.end(), std::size_t{0});
    if (opt.sprt && n >= 32) {
        std::shuffle(eval_order.begin(), eval_order.end(), rng);
    }

    ProsacSampler prosac(n, spec.min_samples, opt.max_iterations, opt.min_iterations);
    NapsacSampler napsac(n, spec.min_samples, spec.spatial_dim, spec.spatial_coords, opt.napsac_radius);

    std::vector<std::size_t> sample;
    std::vector<double> candidates;
    std::vector<double> cand_residuals(n);
    std::vector<double> best_residuals(n, std::numeric_limits<double>::infinity());

    EvalMetrics best_metrics;
    std::vector<double> best_model;

    const std::size_t effective_min_iters =
        (n == spec.min_samples) ? 1 : std::min(opt.min_iterations, opt.max_iterations);
    std::size_t dynamic_max_iters = (n == spec.min_samples) ? 1 : opt.max_iterations;

    std::size_t iter = 0;
    while (iter < dynamic_max_iters) {
        ++iter;
        switch (opt.sampler) {
            case UsacSampler::uniform:
                draw_uniform_sample(rng, n, spec.min_samples, sample);
                break;
            case UsacSampler::prosac:
                prosac.draw(rng, iter - 1, sample);
                break;
            case UsacSampler::napsac:
                napsac.draw(rng, sample);
                break;
        }

        const std::size_t ncand = spec.estimate_minimal(sample.data(), candidates);
        if (ncand == 0) continue;

        bool found_new_best = false;
        for (std::size_t c = 0; c < ncand; ++c) {
            const double* model_ptr = candidates.data() + c * spec.model_dim;
            const double eps_est =
                (best_metrics.inlier_count > spec.min_samples)
                    ? static_cast<double>(best_metrics.inlier_count) / static_cast<double>(n)
                    : 0.0;
            const auto metrics = score_model(
                n, spec, opt, magsac, model_ptr, eval_order,
                best_metrics.inlier_count > spec.min_samples, eps_est, cand_residuals);
            if (metrics.score < 0.0) continue;

            if (metrics.score > best_metrics.score) {
                best_metrics = metrics;
                best_model.assign(model_ptr, model_ptr + spec.model_dim);
                best_residuals = cand_residuals;
                found_new_best = true;
            }
        }

        if (found_new_best) {
            if (opt.local_optimization && opt.lo_inner_iters > 0 &&
                best_metrics.inlier_count >= spec.min_samples) {
                run_irls_refit(n, spec, opt, magsac, opt.lo_inner_iters,
                               best_model, best_metrics, best_residuals);
            }
            const std::size_t adaptive_k = adaptive_trial_limit(
                best_metrics.inlier_count, n, spec.min_samples, opt.confidence, opt.max_iterations);
            dynamic_max_iters = std::min(opt.max_iterations, std::max(effective_min_iters, adaptive_k));
        }
    }

    if (best_model.empty()) {
        res.iterations = iter;
        return res;
    }

    // Final non-minimal weighted polish even if local_optimization was off during search for MAGSAC++.
    if ((opt.local_optimization || opt.score == UsacScore::magsac_pp) &&
        best_metrics.inlier_count >= spec.min_samples) {
        const std::size_t polish_steps = std::max<std::size_t>(1, opt.lo_inner_iters);
        run_irls_refit(n, spec, opt, magsac, polish_steps,
                       best_model, best_metrics, best_residuals);
    }

    res.model = std::move(best_model);
    res.inliers.assign(n, 0);
    res.weights.assign(n, 0.0);
    std::size_t final_inliers = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const double r = best_residuals[i];
        if (r <= opt.threshold) {
            res.inliers[i] = 1;
            ++final_inliers;
            if (opt.score == UsacScore::magsac_pp) {
                res.weights[i] = magsac.weight(r);
            } else if (opt.score == UsacScore::msac) {
                res.weights[i] = std::max(0.0, 1.0 - (r * r) * magsac.inv_threshold_sq);
            } else {
                res.weights[i] = 1.0;
            }
        }
    }
    res.inlier_count = final_inliers;
    res.iterations = iter;
    res.score = best_metrics.score;
    res.success = final_inliers >= spec.min_samples;
    return res;
}

UsacResult usac_homography(const double* src, const double* dst, std::size_t n,
                           const UsacOptions& opt) {
    if (!src || !dst) return {};
    UsacModelSpec spec;
    spec.min_samples = 4;
    spec.model_dim = 9;
    spec.dof = 2;
    spec.spatial_dim = 2;
    spec.spatial_coords = src;
    spec.estimate_minimal = [src, dst](const std::size_t* indices, std::vector<double>& models) -> std::size_t {
        if (homography_has_collinear(src, indices) || homography_has_collinear(dst, indices)) return 0;
        models.resize(9);
        return homography_dlt(src, dst, indices, nullptr, 4, models.data()) ? 1 : 0;
    };
    spec.estimate_weighted = [src, dst](const std::size_t* indices, const double* weights,
                                        std::size_t count, double* model) -> bool {
        if (!homography_dlt(src, dst, indices, weights, count, model)) return false;
        homography_lm_refine(src, dst, indices, weights, count, model);
        return normalize_homography_h22(model);
    };
    spec.residual = [src, dst](std::size_t idx, const double* model) {
        return homography_residual(src, dst, idx, model);
    };
    return usac_solve(n, spec, opt);
}

UsacResult usac_fundamental(const double* src, const double* dst, std::size_t n,
                            const UsacOptions& opt) {
    if (!src || !dst) return {};
    UsacModelSpec spec;
    spec.min_samples = 7;
    spec.model_dim = 9;
    spec.dof = 1;
    spec.spatial_dim = 2;
    spec.spatial_coords = src;
    spec.estimate_minimal = [src, dst](const std::size_t* indices, std::vector<double>& models) -> std::size_t {
        return fundamental_7pt(src, dst, indices, models);
    };
    spec.estimate_weighted = [src, dst](const std::size_t* indices, const double* weights,
                                        std::size_t count, double* model) -> bool {
        return epipolar_8pt_weighted(src, dst, indices, weights, count, false, model);
    };
    spec.residual = [src, dst](std::size_t idx, const double* model) {
        return sampson_residual(src, dst, idx, model);
    };
    return usac_solve(n, spec, opt);
}

UsacResult usac_essential(const double* pts1_norm, const double* pts2_norm, std::size_t n,
                          const UsacOptions& opt) {
    if (!pts1_norm || !pts2_norm) return {};
    UsacModelSpec spec;
    spec.min_samples = 8;
    spec.model_dim = 9;
    spec.dof = 1;
    spec.spatial_dim = 2;
    spec.spatial_coords = pts1_norm;
    spec.estimate_minimal = [pts1_norm, pts2_norm](const std::size_t* indices, std::vector<double>& models) -> std::size_t {
        models.resize(9);
        return epipolar_8pt_weighted(pts1_norm, pts2_norm, indices, nullptr, 8, true, models.data()) ? 1 : 0;
    };
    spec.estimate_weighted = [pts1_norm, pts2_norm](const std::size_t* indices, const double* weights,
                                                    std::size_t count, double* model) -> bool {
        return epipolar_8pt_weighted(pts1_norm, pts2_norm, indices, weights, count, true, model);
    };
    spec.residual = [pts1_norm, pts2_norm](std::size_t idx, const double* model) {
        return sampson_residual(pts1_norm, pts2_norm, idx, model);
    };
    return usac_solve(n, spec, opt);
}

UsacResult usac_affine2d(const double* src, const double* dst, std::size_t n,
                         const UsacOptions& opt) {
    if (!src || !dst) return {};
    UsacModelSpec spec;
    spec.min_samples = 3;
    spec.model_dim = 9;
    spec.dof = 2;
    spec.spatial_dim = 2;
    spec.spatial_coords = src;
    spec.estimate_minimal = [src, dst](const std::size_t* indices, std::vector<double>& models) -> std::size_t {
        models.resize(9);
        return affine_3pt(src, dst, indices, models.data()) ? 1 : 0;
    };
    spec.estimate_weighted = [src, dst](const std::size_t* indices, const double* weights,
                                        std::size_t count, double* model) -> bool {
        return affine_weighted(src, dst, indices, weights, count, model);
    };
    spec.residual = [src, dst](std::size_t idx, const double* model) {
        return affine_residual(src, dst, idx, model);
    };
    return usac_solve(n, spec, opt);
}

UsacResult usac_similarity2d(const double* src, const double* dst, std::size_t n,
                             const UsacOptions& opt) {
    if (!src || !dst) return {};
    UsacModelSpec spec;
    spec.min_samples = 2;
    spec.model_dim = 9;
    spec.dof = 2;
    spec.spatial_dim = 2;
    spec.spatial_coords = src;
    spec.estimate_minimal = [src, dst](const std::size_t* indices, std::vector<double>& models) -> std::size_t {
        models.resize(9);
        return similarity_weighted(src, dst, indices, nullptr, 2, models.data()) ? 1 : 0;
    };
    spec.estimate_weighted = [src, dst](const std::size_t* indices, const double* weights,
                                        std::size_t count, double* model) -> bool {
        return similarity_weighted(src, dst, indices, weights, count, model);
    };
    spec.residual = [src, dst](std::size_t idx, const double* model) {
        return affine_residual(src, dst, idx, model);
    };
    return usac_solve(n, spec, opt);
}

UsacResult usac_line2d(const double* pts, std::size_t n, const UsacOptions& opt) {
    if (!pts) return {};
    UsacModelSpec spec;
    spec.min_samples = 2;
    spec.model_dim = 3;
    spec.dof = 1;
    spec.spatial_dim = 2;
    spec.spatial_coords = pts;
    spec.estimate_minimal = [pts](const std::size_t* indices, std::vector<double>& models) -> std::size_t {
        models.resize(3);
        return line2d_2pt(pts, indices, models.data()) ? 1 : 0;
    };
    spec.estimate_weighted = [pts](const std::size_t* indices, const double* weights,
                                   std::size_t count, double* model) -> bool {
        return line2d_weighted(pts, indices, weights, count, model);
    };
    spec.residual = [pts](std::size_t idx, const double* model) {
        return line2d_residual(pts, idx, model);
    };
    return usac_solve(n, spec, opt);
}

UsacResult usac_plane3d(const double* pts, std::size_t n, const UsacOptions& opt) {
    if (!pts) return {};
    UsacModelSpec spec;
    spec.min_samples = 3;
    spec.model_dim = 4;
    spec.dof = 1;
    spec.spatial_dim = 3;
    spec.spatial_coords = pts;
    spec.estimate_minimal = [pts](const std::size_t* indices, std::vector<double>& models) -> std::size_t {
        models.resize(4);
        return plane3d_3pt(pts, indices, models.data()) ? 1 : 0;
    };
    spec.estimate_weighted = [pts](const std::size_t* indices, const double* weights,
                                   std::size_t count, double* model) -> bool {
        return plane3d_weighted(pts, indices, weights, count, model);
    };
    spec.residual = [pts](std::size_t idx, const double* model) {
        return plane3d_residual(pts, idx, model);
    };
    return usac_solve(n, spec, opt);
}

}  // namespace slimcv
