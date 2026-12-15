#include "slimcv/calib3d.hpp"
#include "slimcv/linalg.hpp"
#include "execution.hpp"
#include "slimcv/runtime.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace slimcv::calib3d {
namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

inline void mat3_mul(const double* A, const double* B, double* C) noexcept {
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            C[3 * r + c] = A[3 * r] * B[c] + A[3 * r + 1] * B[3 + c] + A[3 * r + 2] * B[6 + c];
        }
    }
}

inline void mat3_mul_vec3(const double* A, const double* v, double* out) noexcept {
    const double x = v[0], y = v[1], z = v[2];
    out[0] = A[0] * x + A[1] * y + A[2] * z;
    out[1] = A[3] * x + A[4] * y + A[5] * z;
    out[2] = A[6] * x + A[7] * y + A[8] * z;
}

inline double det3(const double* m) noexcept {
    return m[0] * (m[4] * m[8] - m[5] * m[7]) -
           m[1] * (m[3] * m[8] - m[5] * m[6]) +
           m[2] * (m[3] * m[7] - m[4] * m[6]);
}

void canonicalize_sign(double* v, std::size_t len) noexcept {
    for (std::size_t i = 0; i < len; ++i) {
        if (std::abs(v[i]) > 1e-12) {
            if (v[i] < 0.0) {
                for (std::size_t j = 0; j < len; ++j) v[j] = -v[j];
            }
            return;
        }
    }
}

bool normalize_frobenius_3x3(double* m) noexcept {
    double s = 0.0;
    for (int i = 0; i < 9; ++i) {
        if (!std::isfinite(m[i])) return false;
        s += m[i] * m[i];
    }
    const double n = std::sqrt(s);
    if (!(n > 1e-15)) return false;
    const double inv = 1.0 / n;
    for (int i = 0; i < 9; ++i) m[i] *= inv;
    canonicalize_sign(m, 9);
    return true;
}

// Project 3x3 matrix to nearest Essential matrix with singular values [1/sqrt(2), 1/sqrt(2), 0].
bool project_to_essential(double E[9]) noexcept {
    double U[9], S[3], Vt[9];
    if (!slimcv::linalg::svd(E, 3, 3, U, S, Vt, true)) return false;
    if (!(S[0] > 1e-15) || !(S[1] > 1e-15)) return false;
    const double sv = 0.70710678118654752440;  // 1 / sqrt(2)
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            E[3 * r + c] = sv * (U[3 * r + 0] * Vt[0 * 3 + c] + U[3 * r + 1] * Vt[1 * 3 + c]);
        }
    }
    canonicalize_sign(E, 9);
    return true;
}

// Nearest SO(3) rotation matrix to arbitrary 3x3 matrix M via SVD.
bool nearest_so3(const double M[9], double R[9]) noexcept {
    double U[9], S[3], Vt[9];
    if (!slimcv::linalg::svd(M, 3, 3, U, S, Vt, true)) return false;
    mat3_mul(U, Vt, R);
    if (det3(R) < 0.0) {
        U[2] = -U[2]; U[5] = -U[5]; U[8] = -U[8];
        mat3_mul(U, Vt, R);
    }
    return true;
}

double sampson_distance(const double* pts1, const double* pts2, std::size_t idx, const double* M) noexcept {
    const double x = pts1[2 * idx], y = pts1[2 * idx + 1];
    const double u = pts2[2 * idx], v = pts2[2 * idx + 1];
    const double a = M[0] * x + M[1] * y + M[2];
    const double b = M[3] * x + M[4] * y + M[5];
    const double c = M[6] * x + M[7] * y + M[8];
    const double d = M[0] * u + M[3] * v + M[6];
    const double e = M[1] * u + M[4] * v + M[7];
    const double denom = std::sqrt(a * a + b * b + d * d + e * e);
    if (!(denom > 1e-15)) return 1e12;
    return std::abs(u * a + v * b + c) / denom;
}

std::size_t solve_cubic_real(double c3, double c2, double c1, double c0, double roots[3]) noexcept {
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

    for (std::size_t i = 0; i < count; ++i) {
        double x = roots[i];
        for (int iter = 0; iter < 4; ++iter) {
            const double f = ((c3 * x + c2) * x + c1) * x + c0;
            const double df = (3.0 * c3 * x + 2.0 * c2) * x + c1;
            if (std::abs(df) <= 1e-15) break;
            x -= f / df;
        }
        if (std::isfinite(x)) roots[i] = x;
    }
    return count;
}

bool hartley_normalize_indexed(const double* pts, const std::size_t* indices, const double* weights,
                               std::size_t count, double T[9], double T_inv[9]) {
    if (count == 0) return false;
    double cx = 0.0, cy = 0.0, wsum = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        const std::size_t idx = indices ? indices[i] : i;
        const double w = weights ? weights[i] : 1.0;
        if (w <= 0.0) continue;
        const double x = pts[2 * idx], y = pts[2 * idx + 1];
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

bool essential_8pt_weighted(const double* pts1, const double* pts2,
                            const std::size_t* indices, const double* weights,
                            std::size_t count, double E_out[9]) {
    if (count < 8) return false;
    double T1[9], T1_inv[9], T2[9], T2_inv[9];
    if (!hartley_normalize_indexed(pts1, indices, weights, count, T1, T1_inv)) return false;
    if (!hartley_normalize_indexed(pts2, indices, weights, count, T2, T2_inv)) return false;

    std::vector<double> A(count * 9);
    std::size_t rows = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const double w = weights ? weights[i] : 1.0;
        if (w <= 0.0) continue;
        const double sw = std::sqrt(w);
        const std::size_t idx = indices ? indices[i] : i;
        const double x = T1[0] * pts1[2 * idx] + T1[2];
        const double y = T1[4] * pts1[2 * idx + 1] + T1[5];
        const double u = T2[0] * pts2[2 * idx] + T2[2];
        const double v = T2[4] * pts2[2 * idx + 1] + T2[5];
        double* row = A.data() + rows * 9;
        row[0] = sw * u * x; row[1] = sw * u * y; row[2] = sw * u;
        row[3] = sw * v * x; row[4] = sw * v * y; row[5] = sw * v;
        row[6] = sw * x;     row[7] = sw * y;     row[8] = sw;
        ++rows;
    }
    if (rows < 8) return false;

    std::vector<double> U(rows * 9), S(9), Vt(81);
    if (!slimcv::linalg::svd(A.data(), rows, 9, U.data(), S.data(), Vt.data(), false)) return false;

    const double* e_hat = Vt.data() + 8 * 9;
    double tmp[9], E_raw[9];
    mat3_mul(e_hat, T1, tmp);
    // T2^T * tmp
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            E_raw[3 * r + c] = T2[r] * tmp[c] + T2[3 + r] * tmp[3 + c] + T2[6 + r] * tmp[6 + c];
        }
    }
    if (!project_to_essential(E_raw)) return false;
    std::copy_n(E_raw, 9, E_out);
    return true;
}

// ---------------------------------------------------------------------------
// Stewénius 5-Point Essential Matrix Helpers
// ---------------------------------------------------------------------------

// Poly1: c0*x + c1*y + c2*z + c3
using Poly1 = std::array<double, 4>;
// Poly2: [x^2, xy, y^2, xz, yz, z^2, x, y, z, 1]
using Poly2 = std::array<double, 10>;
// Poly3:
// 0..9:  [x^3, x^2y, xy^2, y^3, x^2z, xyz, y^2z, xz^2, yz^2, z^3]
// 10..19: [x^2, xy, y^2, xz, yz, z^2, x, y, z, 1]
using Poly3 = std::array<double, 20>;

Poly2 mul_1_1(const Poly1& a, const Poly1& b) noexcept {
    Poly2 p{};
    p[0] = a[0] * b[0];
    p[1] = a[0] * b[1] + a[1] * b[0];
    p[2] = a[1] * b[1];
    p[3] = a[0] * b[2] + a[2] * b[0];
    p[4] = a[1] * b[2] + a[2] * b[1];
    p[5] = a[2] * b[2];
    p[6] = a[0] * b[3] + a[3] * b[0];
    p[7] = a[1] * b[3] + a[3] * b[1];
    p[8] = a[2] * b[3] + a[3] * b[2];
    p[9] = a[3] * b[3];
    return p;
}

Poly3 mul_2_1(const Poly2& a, const Poly1& b) noexcept {
    Poly3 p{};
    // Degree 3 terms:
    p[0] = a[0] * b[0];                                  // x^3
    p[1] = a[0] * b[1] + a[1] * b[0];                    // x^2 y
    p[2] = a[1] * b[1] + a[2] * b[0];                    // x y^2
    p[3] = a[2] * b[1];                                  // y^3
    p[4] = a[0] * b[2] + a[3] * b[0];                    // x^2 z
    p[5] = a[1] * b[2] + a[3] * b[1] + a[4] * b[0];      // x y z
    p[6] = a[2] * b[2] + a[4] * b[1];                    // y^2 z
    p[7] = a[3] * b[2] + a[5] * b[0];                    // x z^2
    p[8] = a[4] * b[2] + a[5] * b[1];                    // y z^2
    p[9] = a[5] * b[2];                                  // z^3
    // Degree <= 2 terms:
    p[10] = a[0] * b[3] + a[6] * b[0];                   // x^2
    p[11] = a[1] * b[3] + a[6] * b[1] + a[7] * b[0];     // xy
    p[12] = a[2] * b[3] + a[7] * b[1];                   // y^2
    p[13] = a[3] * b[3] + a[6] * b[2] + a[8] * b[0];     // xz
    p[14] = a[4] * b[3] + a[7] * b[2] + a[8] * b[1];     // yz
    p[15] = a[5] * b[3] + a[8] * b[2];                   // z^2
    p[16] = a[6] * b[3] + a[9] * b[0];                   // x
    p[17] = a[7] * b[3] + a[9] * b[1];                   // y
    p[18] = a[8] * b[3] + a[9] * b[2];                   // z
    p[19] = a[9] * b[3];                                 // 1
    return p;
}

// Householder reduction of 10x10 matrix A to upper Hessenberg form H, plus Francis QR eigenvalues.
void hessenberg_reduce_10x10(double H[100]) noexcept {
    constexpr int n = 10;
    for (int k = 0; k < n - 2; ++k) {
        double norm_sq = 0.0;
        for (int i = k + 1; i < n; ++i) {
            norm_sq += H[i * n + k] * H[i * n + k];
        }
        const double norm = std::sqrt(norm_sq);
        if (norm <= 1e-18) continue;
        double v[10]{};
        const double x0 = H[(k + 1) * n + k];
        const double alpha = (x0 >= 0.0) ? -norm : norm;
        v[k + 1] = x0 - alpha;
        double v_sq = v[k + 1] * v[k + 1];
        for (int i = k + 2; i < n; ++i) {
            v[i] = H[i * n + k];
            v_sq += v[i] * v[i];
        }
        if (v_sq <= 1e-30) continue;
        const double tau = 2.0 / v_sq;
        // Left multiply: H <- (I - tau v v^T) H
        for (int j = k; j < n; ++j) {
            double dot = 0.0;
            for (int i = k + 1; i < n; ++i) dot += v[i] * H[i * n + j];
            const double s = tau * dot;
            for (int i = k + 1; i < n; ++i) H[i * n + j] -= s * v[i];
        }
        // Right multiply: H <- H (I - tau v v^T)
        for (int i = 0; i < n; ++i) {
            double dot = 0.0;
            for (int j = k + 1; j < n; ++j) dot += H[i * n + j] * v[j];
            const double s = tau * dot;
            for (int j = k + 1; j < n; ++j) H[i * n + j] -= s * v[j];
        }
        for (int i = k + 2; i < n; ++i) H[i * n + k] = 0.0;
    }
}

std::vector<double> real_eigenvalues_10x10(const double M[100]) {
    constexpr int n = 10;
    double h[100];
    std::copy_n(M, 100, h);
    hessenberg_reduce_10x10(h);

    double anorm = 0.0;
    for (int i = 0; i < n; ++i) {
        for (int j = (i > 0 ? i - 1 : 0); j < n; ++j) {
            anorm += std::abs(h[i * n + j]);
        }
    }
    const double eps = std::numeric_limits<double>::epsilon();
    std::vector<double> real_evals;
    real_evals.reserve(10);

    int nn = n - 1;
    double t = 0.0;
    while (nn >= 0) {
        int its = 0;
        int l = nn;
        do {
            for (l = nn; l >= 1; --l) {
                double s = std::abs(h[(l - 1) * n + (l - 1)]) + std::abs(h[l * n + l]);
                if (s == 0.0) s = anorm;
                if (std::abs(h[l * n + (l - 1)]) <= eps * s) {
                    h[l * n + (l - 1)] = 0.0;
                    break;
                }
            }
            double x = h[nn * n + nn];
            if (l == nn) {
                real_evals.push_back(x + t);
                --nn;
            } else {
                double y = h[(nn - 1) * n + (nn - 1)];
                double w = h[nn * n + (nn - 1)] * h[(nn - 1) * n + nn];
                if (l == nn - 1) {
                    const double p = 0.5 * (y - x);
                    const double q = p * p + w;
                    const double z = std::sqrt(std::abs(q));
                    x += t;
                    if (q >= 0.0) {
                        const double zp = p + std::copysign(z, p);
                        real_evals.push_back(x + zp);
                        real_evals.push_back(zp != 0.0 ? x - w / zp : x + zp);
                    }
                    nn -= 2;
                } else {
                    if (its >= 600) {
                        real_evals.push_back(x + t);
                        --nn;
                        break;
                    }
                    if (its == 10 || its == 20 || (its > 20 && (its % 15) == 0)) {
                        t += x;
                        for (int i = 0; i <= nn; ++i) h[i * n + i] -= x;
                        const double s = std::abs(h[nn * n + (nn - 1)]) +
                                         std::abs(h[(nn - 1) * n + (nn - 2)]);
                        y = x = 0.75 * s;
                        w = -0.4375 * s * s;
                    }
                    ++its;
                    int m = nn - 2;
                    double p = 0.0, q = 0.0, r = 0.0;
                    for (; m >= l; --m) {
                        const double z = h[m * n + m];
                        const double rr = x - z;
                        const double ss = y - z;
                        p = (rr * ss - w) / h[(m + 1) * n + m] + h[m * n + (m + 1)];
                        q = h[(m + 1) * n + (m + 1)] - z - rr - ss;
                        r = h[(m + 2) * n + (m + 1)];
                        const double scale = std::abs(p) + std::abs(q) + std::abs(r);
                        if (scale == 0.0) break;
                        p /= scale;
                        q /= scale;
                        r /= scale;
                        if (m == l) break;
                        const double u = std::abs(h[m * n + (m - 1)]) * (std::abs(q) + std::abs(r));
                        const double v = std::abs(p) * (std::abs(h[(m - 1) * n + (m - 1)]) +
                                                        std::abs(z) +
                                                        std::abs(h[(m + 1) * n + (m + 1)]));
                        if (u <= eps * v) break;
                    }
                    for (int i = m; i <= nn - 2; ++i) {
                        h[(i + 2) * n + i] = 0.0;
                        if (i != m) h[(i + 2) * n + (i - 1)] = 0.0;
                    }
                    for (int k = m; k <= nn - 1; ++k) {
                        if (k != m) {
                            p = h[k * n + (k - 1)];
                            q = h[(k + 1) * n + (k - 1)];
                            r = (k != nn - 1) ? h[(k + 2) * n + (k - 1)] : 0.0;
                            x = std::abs(p) + std::abs(q) + std::abs(r);
                            if (x != 0.0) {
                                p /= x; q /= x; r /= x;
                            }
                        } else {
                            x = 1.0;
                        }
                        if (x != 0.0) {
                            const double s = std::copysign(std::sqrt(p * p + q * q + r * r), p);
                            if (s != 0.0) {
                                if (k == m) {
                                    if (l != m) h[k * n + (k - 1)] = -h[k * n + (k - 1)];
                                } else {
                                    h[k * n + (k - 1)] = -s * x;
                                }
                                p += s;
                                x = p / s;
                                y = q / s;
                                const double z = r / s;
                                q /= p;
                                r /= p;
                                for (int j = k; j <= nn; ++j) {
                                    double pp = h[k * n + j] + q * h[(k + 1) * n + j];
                                    if (k != nn - 1) {
                                        pp += r * h[(k + 2) * n + j];
                                        h[(k + 2) * n + j] -= pp * z;
                                    }
                                    h[(k + 1) * n + j] -= pp * y;
                                    h[k * n + j] -= pp * x;
                                }
                                const int mmin = std::min(nn, k + 3);
                                for (int i = l; i <= mmin; ++i) {
                                    double pp = x * h[i * n + k] + y * h[i * n + (k + 1)];
                                    if (k != nn - 1) {
                                        pp += z * h[i * n + (k + 2)];
                                        h[i * n + (k + 2)] -= pp * r;
                                    }
                                    h[i * n + (k + 1)] -= pp * q;
                                    h[i * n + k] -= pp;
                                }
                            }
                        }
                    }
                }
            }
        } while (l < nn - 1);
    }
    return real_evals;
}

std::vector<std::array<double, 9>> solve_5pt_from_basis(const double* E_basis[4]) {
    std::vector<std::array<double, 9>> out;
    Poly1 E[3][3];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            const int idx = 3 * r + c;
            E[r][c] = {E_basis[0][idx], E_basis[1][idx], E_basis[2][idx], E_basis[3][idx]};
        }
    }

    Poly2 EEt[3][3];
    for (int i = 0; i < 3; ++i) {
        for (int j = i; j < 3; ++j) {
            Poly2 sum{};
            for (int k = 0; k < 3; ++k) {
                const Poly2 prod = mul_1_1(E[i][k], E[j][k]);
                for (int m = 0; m < 10; ++m) sum[m] += prod[m];
            }
            EEt[i][j] = sum;
            EEt[j][i] = sum;
        }
    }

    Poly2 trace_EEt{};
    for (int m = 0; m < 10; ++m) {
        trace_EEt[m] = EEt[0][0][m] + EEt[1][1][m] + EEt[2][2][m];
    }

    std::array<Poly3, 10> eqs{};
    // 9 trace constraint equations: 2 * E * E^T * E - trace(E * E^T) * E = 0
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            Poly3 term1{};
            for (int k = 0; k < 3; ++k) {
                const Poly3 prod = mul_2_1(EEt[i][k], E[k][j]);
                for (int m = 0; m < 20; ++m) term1[m] += prod[m];
            }
            const Poly3 term2 = mul_2_1(trace_EEt, E[i][j]);
            Poly3& eq = eqs[3 * i + j];
            for (int m = 0; m < 20; ++m) eq[m] = 2.0 * term1[m] - term2[m];
        }
    }

    // Determinant equation: det(E) = 0
    {
        auto minor_mul = [&](int r1, int c1, int r2, int c2, int r3, int c3, double sign) {
            const Poly2 p2 = mul_1_1(E[r2][c2], E[r3][c3]);
            const Poly3 p3 = mul_2_1(p2, E[r1][c1]);
            for (int m = 0; m < 20; ++m) eqs[9][m] += sign * p3[m];
        };
        minor_mul(0, 0, 1, 1, 2, 2,  1.0);
        minor_mul(0, 0, 1, 2, 2, 1, -1.0);
        minor_mul(0, 1, 1, 0, 2, 2, -1.0);
        minor_mul(0, 1, 1, 2, 2, 0,  1.0);
        minor_mul(0, 2, 1, 0, 2, 1,  1.0);
        minor_mul(0, 2, 1, 1, 2, 0, -1.0);
    }

    double C_deg3[100];
    double C_le2[100];
    for (int r = 0; r < 10; ++r) {
        for (int c = 0; c < 10; ++c) {
            C_deg3[r * 10 + c] = eqs[r][c];
            C_le2[r * 10 + c] = -eqs[r][10 + c];
        }
    }

    double B[100];
    if (!slimcv::linalg::solve(C_deg3, 10, C_le2, 10, B)) {
        return out;
    }

    // Action matrix M_z for multiplication by z on b = [x^2, xy, y^2, xz, yz, z^2, x, y, z, 1]
    double M_z[100]{};
    constexpr int deg3_for_z_b[6] = {4, 5, 6, 7, 8, 9};
    for (int r = 0; r < 6; ++r) {
        const int src_row = deg3_for_z_b[r];
        for (int c = 0; c < 10; ++c) {
            M_z[r * 10 + c] = B[src_row * 10 + c];
        }
    }
    M_z[6 * 10 + 3] = 1.0;  // z * x = xz
    M_z[7 * 10 + 4] = 1.0;  // z * y = yz
    M_z[8 * 10 + 5] = 1.0;  // z * z = z^2
    M_z[9 * 10 + 8] = 1.0;  // z * 1 = z

    auto evals = real_eigenvalues_10x10(M_z);
    std::sort(evals.begin(), evals.end());

    std::vector<double> unique_evals;
    for (double lam : evals) {
        if (!std::isfinite(lam)) continue;
        if (unique_evals.empty() || std::abs(lam - unique_evals.back()) > 1e-8) {
            unique_evals.push_back(lam);
        }
    }

    double U10[100], S10[10], Vt10[100];
    for (double lam : unique_evals) {
        double A_eig[100];
        std::copy_n(M_z, 100, A_eig);
        for (int i = 0; i < 10; ++i) A_eig[i * 10 + i] -= lam;
        if (!slimcv::linalg::svd(A_eig, 10, 10, U10, S10, Vt10, true)) continue;

        const double* v = Vt10 + 9 * 10;
        if (std::abs(v[9]) <= 1e-11) continue;
        const double x = v[6] / v[9];
        const double y = v[7] / v[9];
        const double z = v[8] / v[9];
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;

        std::array<double, 9> E_cand{};
        for (int i = 0; i < 9; ++i) {
            E_cand[i] = x * E_basis[0][i] + y * E_basis[1][i] + z * E_basis[2][i] + E_basis[3][i];
        }
        if (!normalize_frobenius_3x3(E_cand.data())) continue;

        // Verify singular value structure before manifold projection
        double U3[9], S3[3], Vt3[9];
        if (!slimcv::linalg::svd(E_cand.data(), 3, 3, U3, S3, Vt3, true)) continue;
        if (S3[0] <= 1e-12 || S3[2] / S3[0] > 1e-2 || std::abs(S3[0] - S3[1]) / S3[0] > 1e-2) {
            continue;
        }
        if (!project_to_essential(E_cand.data())) continue;

        bool dup = false;
        for (const auto& prev : out) {
            double diff = 0.0;
            for (int i = 0; i < 9; ++i) diff += std::abs(prev[i] - E_cand[i]);
            if (diff < 1e-6) {
                dup = true;
                break;
            }
        }
        if (!dup) out.push_back(E_cand);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Triangulation Helpers (Lindstrom 2010 + DLT)
// ---------------------------------------------------------------------------

bool triangulate_dlt_single(const double P1[12], const double P2[12],
                            double u1, double v1, double u2, double v2,
                            double X_out[3]) noexcept {
    double A[16];
    for (int c = 0; c < 4; ++c) {
        A[0 * 4 + c] = u1 * P1[2 * 4 + c] - P1[0 * 4 + c];
        A[1 * 4 + c] = v1 * P1[2 * 4 + c] - P1[1 * 4 + c];
        A[2 * 4 + c] = u2 * P2[2 * 4 + c] - P2[0 * 4 + c];
        A[3 * 4 + c] = v2 * P2[2 * 4 + c] - P2[1 * 4 + c];
    }
    double U[16], S[4], Vt[16];
    if (!slimcv::linalg::svd(A, 4, 4, U, S, Vt, true)) return false;
    const double* Xh = Vt + 3 * 4;
    if (std::abs(Xh[3]) <= 1e-14 || !std::isfinite(Xh[3])) return false;
    X_out[0] = Xh[0] / Xh[3];
    X_out[1] = Xh[1] / Xh[3];
    X_out[2] = Xh[2] / Xh[3];
    return std::isfinite(X_out[0]) && std::isfinite(X_out[1]) && std::isfinite(X_out[2]);
}

double reproj_sq_2view(const double P1[12], const double P2[12],
                       double u1, double v1, double u2, double v2,
                       const double X[3]) noexcept {
    const double z1 = P1[8] * X[0] + P1[9] * X[1] + P1[10] * X[2] + P1[11];
    const double z2 = P2[8] * X[0] + P2[9] * X[1] + P2[10] * X[2] + P2[11];
    if (std::abs(z1) <= 1e-12 || std::abs(z2) <= 1e-12) return std::numeric_limits<double>::infinity();
    const double x1 = (P1[0] * X[0] + P1[1] * X[1] + P1[2] * X[2] + P1[3]) / z1;
    const double y1 = (P1[4] * X[0] + P1[5] * X[1] + P1[6] * X[2] + P1[7]) / z1;
    const double x2 = (P2[0] * X[0] + P2[1] * X[1] + P2[2] * X[2] + P2[3]) / z2;
    const double y2 = (P2[4] * X[0] + P2[5] * X[1] + P2[6] * X[2] + P2[7]) / z2;
    const double d1 = (x1 - u1) * (x1 - u1) + (y1 - v1) * (y1 - v1);
    const double d2 = (x2 - u2) * (x2 - u2) + (y2 - v2) * (y2 - v2);
    return d1 + d2;
}

// Compute Fundamental matrix F = [P2 * C1]_x * P2 * P1^+ such that x2^T F x1 = 0.
bool fundamental_from_projections(const double P1[12], const double P2[12], double F[9]) noexcept {
    double U1[9], S1[3], Vt1[16];
    if (!slimcv::linalg::svd(P1, 3, 4, U1, S1, Vt1, true)) return false;
    const double* C1 = Vt1 + 3 * 4;

    double e2[3]{};
    for (int r = 0; r < 3; ++r) {
        e2[r] = P2[4 * r] * C1[0] + P2[4 * r + 1] * C1[1] + P2[4 * r + 2] * C1[2] + P2[4 * r + 3] * C1[3];
    }

    double P1_pinv[12]{};
    if (!slimcv::linalg::pinv(P1, 3, 4, P1_pinv)) return false;

    double P2_P1p[9]{};
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            double s = 0.0;
            for (int k = 0; k < 4; ++k) s += P2[4 * r + k] * P1_pinv[3 * k + c];
            P2_P1p[3 * r + c] = s;
        }
    }

    const double e2x[9] = {
         0.0,   -e2[2],  e2[1],
         e2[2],  0.0,   -e2[0],
        -e2[1],  e2[0],  0.0
    };
    mat3_mul(e2x, P2_P1p, F);
    return normalize_frobenius_3x3(F);
}

// ---------------------------------------------------------------------------
// 3x3 Symmetric Eigensolver for P3P Lambda-Twist
// ---------------------------------------------------------------------------

void sym_eigen_3x3(const double C[9], double evals[3], double evecs[9]) noexcept {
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
                    const double arp = a[3 * r + p], arq = a[3 * r + q];
                    a[3 * r + p] = a[3 * p + r] = c * arp - s * arq;
                    a[3 * r + q] = a[3 * q + r] = s * arp + c * arq;
                }
                const double vp = evecs[3 * r + p], vq = evecs[3 * r + q];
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

    // Store sorted eigenvectors as rows of evecs
    double sorted[9];
    for (int k = 0; k < 3; ++k) {
        evals[k] = d[order[k]];
        for (int row = 0; row < 3; ++row) {
            sorted[3 * k + row] = evecs[3 * row + order[k]];
        }
    }
    std::copy_n(sorted, 9, evecs);
}

// Procrustes alignment: P_cam[i] = R * X_world[i] + t for 3 points.
bool procrustes_3pt(const double X[9], const double Pc[9], double R[9], double t[3]) noexcept {
    double mx[3]{}, mp[3]{};
    for (int i = 0; i < 3; ++i) {
        for (int d = 0; d < 3; ++d) {
            mx[d] += X[3 * i + d];
            mp[d] += Pc[3 * i + d];
        }
    }
    for (int d = 0; d < 3; ++d) {
        mx[d] /= 3.0;
        mp[d] /= 3.0;
    }

    // Covariance H = sum (P_c - mp) * (X - mx)^T  -> R = U * V^T
    double H[9]{};
    for (int i = 0; i < 3; ++i) {
        for (int r = 0; r < 3; ++r) {
            const double pr = Pc[3 * i + r] - mp[r];
            for (int c = 0; c < 3; ++c) {
                H[3 * r + c] += pr * (X[3 * i + c] - mx[c]);
            }
        }
    }
    if (!nearest_so3(H, R)) return false;
    double Rmx[3];
    mat3_mul_vec3(R, mx, Rmx);
    for (int d = 0; d < 3; ++d) t[d] = mp[d] - Rmx[d];
    return true;
}

double quad_form_3(const double M[9], const double v[3]) noexcept {
    double Mv[3];
    mat3_mul_vec3(M, v, Mv);
    return v[0] * Mv[0] + v[1] * Mv[1] + v[2] * Mv[2];
}

// Orthonormal basis {p1, p2} orthogonal to unit vector n.
void tangent_basis_3(const double n[3], double p1[3], double p2[3]) noexcept {
    const double ax = std::abs(n[0]), ay = std::abs(n[1]), az = std::abs(n[2]);
    double seed[3] = {0.0, 0.0, 0.0};
    if (ax <= ay && ax <= az) seed[0] = 1.0;
    else if (ay <= ax && ay <= az) seed[1] = 1.0;
    else seed[2] = 1.0;

    // p1 = normalize(n x seed)
    p1[0] = n[1] * seed[2] - n[2] * seed[1];
    p1[1] = n[2] * seed[0] - n[0] * seed[2];
    p1[2] = n[0] * seed[1] - n[1] * seed[0];
    const double n1 = std::sqrt(p1[0] * p1[0] + p1[1] * p1[1] + p1[2] * p1[2]);
    p1[0] /= n1; p1[1] /= n1; p1[2] /= n1;

    // p2 = n x p1
    p2[0] = n[1] * p1[2] - n[2] * p1[1];
    p2[1] = n[2] * p1[0] - n[0] * p1[2];
    p2[2] = n[0] * p1[1] - n[1] * p1[0];
}

// Helper for planar homography initialization in SQPnP when world points are coplanar.
bool planar_homography_init(const double* obj_pts, const double* norm_pts, std::size_t n,
                            double R_out[9], double t_out[3]) {
    if (n < 4) return false;
    double A_mat[8 * 9]{};
    std::vector<double> A(2 * n * 9, 0.0);
    (void)A_mat;
    for (std::size_t i = 0; i < n; ++i) {
        const double x = obj_pts[3 * i], y = obj_pts[3 * i + 1];
        const double u = norm_pts[2 * i], v = norm_pts[2 * i + 1];
        double* r0 = A.data() + (2 * i) * 9;
        r0[3] = -x; r0[4] = -y; r0[5] = -1.0;
        r0[6] = v * x; r0[7] = v * y; r0[8] = v;
        double* r1 = A.data() + (2 * i + 1) * 9;
        r1[0] = x; r1[1] = y; r1[2] = 1.0;
        r1[6] = -u * x; r1[7] = -u * y; r1[8] = -u;
    }
    std::vector<double> U(2 * n * 9), S(9), Vt(81);
    if (!slimcv::linalg::svd(A.data(), 2 * n, 9, U.data(), S.data(), Vt.data(), false)) return false;
    const double* H = Vt.data() + 8 * 9;
    const double h1[3] = {H[0], H[3], H[6]};
    const double h2[3] = {H[1], H[4], H[7]};
    const double h3[3] = {H[2], H[5], H[8]};
    const double n1 = std::sqrt(h1[0] * h1[0] + h1[1] * h1[1] + h1[2] * h1[2]);
    const double n2 = std::sqrt(h2[0] * h2[0] + h2[1] * h2[1] + h2[2] * h2[2]);
    if (!(n1 > 1e-12) || !(n2 > 1e-12)) return false;
    double lam = 0.5 * (1.0 / n1 + 1.0 / n2);
    if (h3[2] * lam < 0.0) lam = -lam;
    const double r1[3] = {h1[0] * lam, h1[1] * lam, h1[2] * lam};
    const double r2[3] = {h2[0] * lam, h2[1] * lam, h2[2] * lam};
    const double r3[3] = {
        r1[1] * r2[2] - r1[2] * r2[1],
        r1[2] * r2[0] - r1[0] * r2[2],
        r1[0] * r2[1] - r1[1] * r2[0]
    };
    const double Q[9] = {
        r1[0], r2[0], r3[0],
        r1[1], r2[1], r3[1],
        r1[2], r2[2], r3[2]
    };
    if (!nearest_so3(Q, R_out)) return false;
    t_out[0] = h3[0] * lam;
    t_out[1] = h3[1] * lam;
    t_out[2] = h3[2] * lam;
    return true;
}

}  // namespace

// ---------------------------------------------------------------------------
// 6. Stewénius 5-Point Essential Matrix
// ---------------------------------------------------------------------------

std::vector<std::array<double, 9>> essential_5pt_minimal(
    const double* pts1_norm,
    const double* pts2_norm) {
    if (!pts1_norm || !pts2_norm) return {};

    double A[5 * 9];
    for (int i = 0; i < 5; ++i) {
        const double x = pts1_norm[2 * i], y = pts1_norm[2 * i + 1];
        const double u = pts2_norm[2 * i], v = pts2_norm[2 * i + 1];
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(u) || !std::isfinite(v)) return {};
        double* row = A + i * 9;
        row[0] = u * x; row[1] = u * y; row[2] = u;
        row[3] = v * x; row[4] = v * y; row[5] = v;
        row[6] = x;     row[7] = y;     row[8] = 1.0;
    }

    double U[25], S[5], Vt[81];
    if (!slimcv::linalg::svd(A, 5, 9, U, S, Vt, true)) return {};

    // Try permutations of the 4 nullvectors in case E4 sits on w=0 hyperplane
    const double* basis_raw[4] = {
        Vt + 5 * 9,
        Vt + 6 * 9,
        Vt + 7 * 9,
        Vt + 8 * 9
    };
    constexpr int perms[4][4] = {
        {0, 1, 2, 3},
        {1, 2, 3, 0},
        {2, 3, 0, 1},
        {3, 0, 1, 2}
    };
    for (int p = 0; p < 4; ++p) {
        const double* ordered[4] = {
            basis_raw[perms[p][0]],
            basis_raw[perms[p][1]],
            basis_raw[perms[p][2]],
            basis_raw[perms[p][3]]
        };
        auto cands = solve_5pt_from_basis(ordered);
        if (!cands.empty()) return cands;
    }
    return {};
}

UsacResult find_essential_matrix_5pt(
    const double* pts1,
    const double* pts2,
    std::size_t n,
    const double* K1,
    const double* K2,
    const UsacOptions& opt) {
    if (!pts1 || !pts2 || n < 5) return {};

    std::vector<double> norm1, norm2;
    const double* p1 = pts1;
    const double* p2 = pts2;
    UsacOptions opt_eff = opt;

    if (K1 != nullptr) {
        const double* K2_eff = K2 ? K2 : K1;
        norm1.resize(2 * n);
        norm2.resize(2 * n);
        std::vector<double> zero_dist;
        if (!undistort_points(pts1, n, K1, zero_dist, DistortionModel::pinhole, norm1.data()) ||
            !undistort_points(pts2, n, K2_eff, zero_dist, DistortionModel::pinhole, norm2.data())) {
            return {};
        }
        p1 = norm1.data();
        p2 = norm2.data();
        const double f_avg = 0.25 * (std::abs(K1[0]) + std::abs(K1[4]) +
                                     std::abs(K2_eff[0]) + std::abs(K2_eff[4]));
        if (f_avg > 1e-12) {
            opt_eff.threshold = opt.threshold / f_avg;
        }
    }

    UsacModelSpec spec;
    spec.min_samples = 5;
    spec.model_dim = 9;
    spec.dof = 1;
    spec.spatial_dim = 2;
    spec.spatial_coords = p1;
    spec.estimate_minimal = [p1, p2](const std::size_t* indices, std::vector<double>& models) -> std::size_t {
        double s1[10], s2[10];
        for (int i = 0; i < 5; ++i) {
            const std::size_t idx = indices[i];
            s1[2 * i] = p1[2 * idx]; s1[2 * i + 1] = p1[2 * idx + 1];
            s2[2 * i] = p2[2 * idx]; s2[2 * i + 1] = p2[2 * idx + 1];
        }
        const auto cands = essential_5pt_minimal(s1, s2);
        models.resize(cands.size() * 9);
        for (std::size_t k = 0; k < cands.size(); ++k) {
            std::copy_n(cands[k].data(), 9, models.data() + k * 9);
        }
        return cands.size();
    };
    spec.estimate_weighted = [p1, p2](const std::size_t* indices, const double* weights,
                                      std::size_t count, double* model) -> bool {
        return essential_8pt_weighted(p1, p2, indices, weights, count, model);
    };
    spec.residual = [p1, p2](std::size_t idx, const double* model) {
        return sampson_distance(p1, p2, idx, model);
    };

    auto res = slimcv::usac_solve(n, spec, opt_eff);
    if (res.success && res.model.size() == 9) {
        project_to_essential(res.model.data());
    }
    return res;
}

// ---------------------------------------------------------------------------
// 7. 7-Point Fundamental Matrix
// ---------------------------------------------------------------------------

std::vector<std::array<double, 9>> fundamental_7pt_minimal(
    const double* pts1,
    const double* pts2) {
    if (!pts1 || !pts2) return {};
    double T1[9], T1_inv[9], T2[9], T2_inv[9];
    if (!hartley_normalize_indexed(pts1, nullptr, nullptr, 7, T1, T1_inv)) return {};
    if (!hartley_normalize_indexed(pts2, nullptr, nullptr, 7, T2, T2_inv)) return {};

    double A[7 * 9];
    for (int i = 0; i < 7; ++i) {
        const double x = T1[0] * pts1[2 * i] + T1[2];
        const double y = T1[4] * pts1[2 * i + 1] + T1[5];
        const double u = T2[0] * pts2[2 * i] + T2[2];
        const double v = T2[4] * pts2[2 * i + 1] + T2[5];
        double* row = A + i * 9;
        row[0] = u * x; row[1] = u * y; row[2] = u;
        row[3] = v * x; row[4] = v * y; row[5] = v;
        row[6] = x;     row[7] = y;     row[8] = 1.0;
    }

    double U[49], S[7], Vt[81];
    if (!slimcv::linalg::svd(A, 7, 9, U, S, Vt, true)) return {};

    const double* F1 = Vt + 7 * 9;
    const double* F2 = Vt + 8 * 9;

    // det(alpha * F1 + (1 - alpha) * F2) = det(F2 + alpha * D) = 0, D = F1 - F2
    double D[9];
    for (int i = 0; i < 9; ++i) D[i] = F1[i] - F2[i];

    auto eval_det = [&](double a) {
        double M[9];
        for (int i = 0; i < 9; ++i) M[i] = F2[i] + a * D[i];
        return det3(M);
    };
    const double d0 = eval_det(0.0);
    const double dp1 = eval_det(1.0);
    const double dm1 = eval_det(-1.0);
    const double dp2 = eval_det(2.0);
    const double c0 = d0;
    const double c2 = 0.5 * (dp1 + dm1) - d0;
    const double diff_odd = 0.5 * (dp1 - dm1);
    const double c3 = (dp2 - d0 - 2.0 * diff_odd - 4.0 * c2) / 6.0;
    const double c1 = diff_odd - c3;

    double roots[3];
    const std::size_t nr = solve_cubic_real(c3, c2, c1, c0, roots);
    std::vector<std::array<double, 9>> out;
    out.reserve(nr);

    for (std::size_t r = 0; r < nr; ++r) {
        const double alpha = roots[r];
        double F_hat[9];
        for (int i = 0; i < 9; ++i) F_hat[i] = alpha * F1[i] + (1.0 - alpha) * F2[i];

        double tmp[9], F_out[9];
        mat3_mul(F_hat, T1, tmp);
        for (int row = 0; row < 3; ++row) {
            for (int col = 0; col < 3; ++col) {
                F_out[3 * row + col] = T2[row] * tmp[col] + T2[3 + row] * tmp[3 + col] + T2[6 + row] * tmp[6 + col];
            }
        }
        // Enforce exact rank-2
        double U3[9], S3[3], Vt3[9];
        if (!slimcv::linalg::svd(F_out, 3, 3, U3, S3, Vt3, true)) continue;
        for (int row = 0; row < 3; ++row) {
            for (int col = 0; col < 3; ++col) {
                F_out[3 * row + col] =
                    U3[3 * row + 0] * S3[0] * Vt3[0 * 3 + col] +
                    U3[3 * row + 1] * S3[1] * Vt3[1 * 3 + col];
            }
        }
        if (normalize_frobenius_3x3(F_out)) {
            std::array<double, 9> arr{};
            std::copy_n(F_out, 9, arr.data());
            out.push_back(arr);
        }
    }
    return out;
}

UsacResult find_fundamental_matrix_7pt(
    const double* pts1,
    const double* pts2,
    std::size_t n,
    const UsacOptions& opt) {
    if (!pts1 || !pts2 || n < 7) return {};
    return slimcv::usac_fundamental(pts1, pts2, n, opt);
}

// ---------------------------------------------------------------------------
// 8. Recover Pose from Essential Matrix
// ---------------------------------------------------------------------------

RecoverPoseResult recover_pose(
    const double E[9],
    const double* pts1,
    const double* pts2,
    std::size_t n,
    const double* K1,
    const double* K2,
    const std::uint8_t* in_mask,
    double distance_thresh) {
    RecoverPoseResult out;
    if (!E || !pts1 || !pts2 || n == 0) return out;

    double U[9], S[3], Vt[9];
    if (!slimcv::linalg::svd(E, 3, 3, U, S, Vt, true)) return out;
    if (det3(U) < 0.0) {
        U[2] = -U[2]; U[5] = -U[5]; U[8] = -U[8];
    }
    if (det3(Vt) < 0.0) {
        Vt[6] = -Vt[6]; Vt[7] = -Vt[7]; Vt[8] = -Vt[8];
    }

    constexpr double W[9] = {
        0.0, -1.0, 0.0,
        1.0,  0.0, 0.0,
        0.0,  0.0, 1.0
    };
    constexpr double Wt[9] = {
         0.0, 1.0, 0.0,
        -1.0, 0.0, 0.0,
         0.0, 0.0, 1.0
    };

    double UW[9], UWt[9], R1[9], R2[9];
    mat3_mul(U, W, UW);
    mat3_mul(UW, Vt, R1);
    mat3_mul(U, Wt, UWt);
    mat3_mul(UWt, Vt, R2);

    const double t1[3] = { U[2],  U[5],  U[8]};
    const double t2[3] = {-U[2], -U[5], -U[8]};

    std::vector<double> norm1, norm2;
    const double* p1 = pts1;
    const double* p2 = pts2;
    if (K1 != nullptr) {
        const double* K2_eff = K2 ? K2 : K1;
        norm1.resize(2 * n);
        norm2.resize(2 * n);
        std::vector<double> zero_dist;
        if (!undistort_points(pts1, n, K1, zero_dist, DistortionModel::pinhole, norm1.data()) ||
            !undistort_points(pts2, n, K2_eff, zero_dist, DistortionModel::pinhole, norm2.data())) {
            return out;
        }
        p1 = norm1.data();
        p2 = norm2.data();
    }

    std::vector<std::size_t> active_indices;
    active_indices.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        if (!in_mask || in_mask[i] != 0) active_indices.push_back(i);
    }
    if (active_indices.empty()) return out;

    const std::size_t m = active_indices.size();
    std::vector<double> active_p1(2 * m), active_p2(2 * m), pts3d(3 * m);
    for (std::size_t k = 0; k < m; ++k) {
        const std::size_t idx = active_indices[k];
        active_p1[2 * k] = p1[2 * idx]; active_p1[2 * k + 1] = p1[2 * idx + 1];
        active_p2[2 * k] = p2[2 * idx]; active_p2[2 * k + 1] = p2[2 * idx + 1];
    }

    constexpr double P1[12] = {
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0
    };

    const double* R_cands[4] = {R1, R1, R2, R2};
    const double* t_cands[4] = {t1, t2, t1, t2};

    int best_count = -1;
    double best_err = std::numeric_limits<double>::infinity();
    int best_idx = 0;
    std::vector<std::uint8_t> best_mask(n, 0);

    for (int c = 0; c < 4; ++c) {
        const double* Rc = R_cands[c];
        const double* tc = t_cands[c];
        const double P2[12] = {
            Rc[0], Rc[1], Rc[2], tc[0],
            Rc[3], Rc[4], Rc[5], tc[1],
            Rc[6], Rc[7], Rc[8], tc[2]
        };
        if (!triangulate_points(P1, P2, active_p1.data(), active_p2.data(), m, pts3d.data())) {
            continue;
        }
        int good = 0;
        double err_sum = 0.0;
        std::vector<std::uint8_t> cand_mask(n, 0);
        for (std::size_t k = 0; k < m; ++k) {
            const double* X = pts3d.data() + 3 * k;
            if (!std::isfinite(X[0]) || !std::isfinite(X[1]) || !std::isfinite(X[2])) continue;
            const double z1 = X[2];
            const double z2 = Rc[6] * X[0] + Rc[7] * X[1] + Rc[8] * X[2] + tc[2];
            if (z1 > 0.0 && z2 > 0.0 &&
                (!(distance_thresh > 0.0) || (z1 < distance_thresh && z2 < distance_thresh))) {
                cand_mask[active_indices[k]] = 1;
                ++good;
                err_sum += reproj_sq_2view(P1, P2, active_p1[2 * k], active_p1[2 * k + 1],
                                           active_p2[2 * k], active_p2[2 * k + 1], X);
            }
        }
        const double avg_err = (good > 0) ? (err_sum / static_cast<double>(good))
                                          : std::numeric_limits<double>::infinity();
        if (good > best_count || (good == best_count && avg_err < best_err)) {
            best_count = good;
            best_err = avg_err;
            best_idx = c;
            best_mask = std::move(cand_mask);
        }
    }

    if (best_count < 0) return out;
    std::copy_n(R_cands[best_idx], 9, out.R.data());
    std::copy_n(t_cands[best_idx], 3, out.t.data());
    out.inlier_count = best_count;
    out.mask = std::move(best_mask);
    out.success = (best_count > 0);
    return out;
}

// ---------------------------------------------------------------------------
// 9. Persson-Nordberg Lambda-Twist P3P
// ---------------------------------------------------------------------------

std::vector<PoseCandidate> pnp_p3p_minimal(
    const double* obj_pts3,
    const double* img_pts2,
    const double* K) {
    if (!obj_pts3 || !img_pts2) return {};

    double y_vecs[3][3];
    for (int i = 0; i < 3; ++i) {
        double xn = img_pts2[2 * i], yn = img_pts2[2 * i + 1];
        if (!std::isfinite(xn) || !std::isfinite(yn)) return {};
        if (K != nullptr) {
            const double fx = K[0], skew = K[1], cx = K[2], fy = K[4], cy = K[5];
            if (std::abs(fx) <= 1e-15 || std::abs(fy) <= 1e-15) return {};
            yn = (yn - cy) / fy;
            xn = (xn - cx - skew * yn) / fx;
        }
        const double inv_n = 1.0 / std::sqrt(xn * xn + yn * yn + 1.0);
        y_vecs[i][0] = xn * inv_n;
        y_vecs[i][1] = yn * inv_n;
        y_vecs[i][2] = inv_n;
    }

    auto sq_dist = [&](int i, int j) {
        const double dx = obj_pts3[3 * i + 0] - obj_pts3[3 * j + 0];
        const double dy = obj_pts3[3 * i + 1] - obj_pts3[3 * j + 1];
        const double dz = obj_pts3[3 * i + 2] - obj_pts3[3 * j + 2];
        return dx * dx + dy * dy + dz * dz;
    };
    const double a12 = sq_dist(0, 1);
    const double a13 = sq_dist(0, 2);
    const double a23 = sq_dist(1, 2);
    if (!(a12 > 1e-15) || !(a13 > 1e-15) || !(a23 > 1e-15)) return {};

    auto dot3 = [&](int i, int j) {
        return y_vecs[i][0] * y_vecs[j][0] + y_vecs[i][1] * y_vecs[j][1] + y_vecs[i][2] * y_vecs[j][2];
    };
    const double b12 = dot3(0, 1);
    const double b13 = dot3(0, 2);
    const double b23 = dot3(1, 2);

    const double M12[9] = {
         1.0, -b12,  0.0,
        -b12,  1.0,  0.0,
         0.0,  0.0,  0.0
    };
    const double M13[9] = {
         1.0,  0.0, -b13,
         0.0,  0.0,  0.0,
        -b13,  0.0,  1.0
    };
    const double M23[9] = {
         0.0,  0.0,  0.0,
         0.0,  1.0, -b23,
         0.0, -b23,  1.0
    };

    double D1[9], D2[9];
    for (int i = 0; i < 9; ++i) {
        D1[i] = M12[i] * a23 - M23[i] * a12;
        D2[i] = M13[i] * a23 - M23[i] * a13;
    }

    auto eval_det = [&](double g) {
        double M[9];
        for (int i = 0; i < 9; ++i) M[i] = D1[i] + g * D2[i];
        return det3(M);
    };
    const double d0 = eval_det(0.0);
    const double dp1 = eval_det(1.0);
    const double dm1 = eval_det(-1.0);
    const double dp2 = eval_det(2.0);
    const double c0 = d0;
    const double c2 = 0.5 * (dp1 + dm1) - d0;
    const double diff_odd = 0.5 * (dp1 - dm1);
    const double c3 = (dp2 - d0 - 2.0 * diff_odd - 4.0 * c2) / 6.0;
    const double c1 = diff_odd - c3;

    double gammas[3];
    const std::size_t ng = solve_cubic_real(c3, c2, c1, c0, gammas);
    if (ng == 0) return {};

    // Select gamma root yielding an indefinite rank-2 D0 = D1 + gamma * D2
    double best_evals[3]{}, best_evecs[9]{};
    bool found_D0 = false;
    double best_zero_gap = std::numeric_limits<double>::infinity();
    int idx_pos = 0, idx_neg = 2;

    for (std::size_t r = 0; r < ng; ++r) {
        double D0[9];
        for (int i = 0; i < 9; ++i) D0[i] = D1[i] + gammas[r] * D2[i];
        double ev[3], evec[9];
        sym_eigen_3x3(D0, ev, evec);
        // Find eigenvalue closest to zero and verify the other two have opposite signs
        int zero_k = 0;
        for (int k = 1; k < 3; ++k) {
            if (std::abs(ev[k]) < std::abs(ev[zero_k])) zero_k = k;
        }
        const int o1 = (zero_k + 1) % 3;
        const int o2 = (zero_k + 2) % 3;
        if (ev[o1] * ev[o2] <= 1e-12 * (ev[o1] * ev[o1] + ev[o2] * ev[o2] + 1e-24)) {
            const double gap = std::abs(ev[zero_k]);
            if (!found_D0 || gap < best_zero_gap) {
                found_D0 = true;
                best_zero_gap = gap;
                std::copy_n(ev, 3, best_evals);
                std::copy_n(evec, 9, best_evecs);
                if (ev[o1] >= ev[o2]) {
                    idx_pos = o1;
                    idx_neg = o2;
                } else {
                    idx_pos = o2;
                    idx_neg = o1;
                }
            }
        }
    }
    if (!found_D0) return {};

    const double d_pos = std::max(0.0, best_evals[idx_pos]);
    const double d_neg = std::max(0.0, -best_evals[idx_neg]);
    if (d_pos <= 1e-18 && d_neg <= 1e-18) return {};

    const double tau = (d_pos > 1e-18) ? std::sqrt(d_neg / d_pos) : 0.0;
    const double* u_pos = best_evecs + 3 * idx_pos;
    const double* u_neg = best_evecs + 3 * idx_neg;

    // Pick whichever of D1, D2 has larger Frobenius norm for intersecting with the two planes
    double n1_d = 0.0, n2_d = 0.0;
    for (int i = 0; i < 9; ++i) {
        n1_d += D1[i] * D1[i];
        n2_d += D2[i] * D2[i];
    }
    const double* D_sec = (n2_d >= n1_d) ? D2 : D1;

    std::vector<PoseCandidate> out;
    const double signs[2] = {1.0, -1.0};
    for (double s : signs) {
        double normal[3] = {
            u_pos[0] + s * tau * u_neg[0],
            u_pos[1] + s * tau * u_neg[1],
            u_pos[2] + s * tau * u_neg[2]
        };
        const double nn = std::sqrt(normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]);
        if (nn <= 1e-15) continue;
        normal[0] /= nn; normal[1] /= nn; normal[2] /= nn;

        double p1[3], p2[3];
        tangent_basis_3(normal, p1, p2);

        // (alpha * p1 + beta * p2)^T D_sec (alpha * p1 + beta * p2) = 0
        double Dp1[3], Dp2[3];
        mat3_mul_vec3(D_sec, p1, Dp1);
        mat3_mul_vec3(D_sec, p2, Dp2);
        const double A_q = p1[0] * Dp1[0] + p1[1] * Dp1[1] + p1[2] * Dp1[2];
        const double B_q = 2.0 * (p1[0] * Dp2[0] + p1[1] * Dp2[1] + p1[2] * Dp2[2]);
        const double C_q = p2[0] * Dp2[0] + p2[1] * Dp2[1] + p2[2] * Dp2[2];

        double ab_pairs[2][2]{};
        int n_roots = 0;
        if (std::abs(A_q) >= std::abs(C_q)) {
            if (std::abs(A_q) > 1e-18) {
                const double disc = B_q * B_q - 4.0 * A_q * C_q;
                if (disc >= -1e-12 * (B_q * B_q + 4.0 * std::abs(A_q * C_q) + 1e-18)) {
                    const double sd = std::sqrt(std::max(0.0, disc));
                    ab_pairs[0][0] = (-B_q + sd) / (2.0 * A_q); ab_pairs[0][1] = 1.0;
                    ab_pairs[1][0] = (-B_q - sd) / (2.0 * A_q); ab_pairs[1][1] = 1.0;
                    n_roots = (sd > 1e-12) ? 2 : 1;
                }
            } else {
                ab_pairs[0][0] = 1.0; ab_pairs[0][1] = 0.0;
                n_roots = 1;
            }
        } else {
            if (std::abs(C_q) > 1e-18) {
                const double disc = B_q * B_q - 4.0 * A_q * C_q;
                if (disc >= -1e-12 * (B_q * B_q + 4.0 * std::abs(A_q * C_q) + 1e-18)) {
                    const double sd = std::sqrt(std::max(0.0, disc));
                    ab_pairs[0][0] = 1.0; ab_pairs[0][1] = (-B_q + sd) / (2.0 * C_q);
                    ab_pairs[1][0] = 1.0; ab_pairs[1][1] = (-B_q - sd) / (2.0 * C_q);
                    n_roots = (sd > 1e-12) ? 2 : 1;
                }
            }
        }

        for (int k = 0; k < n_roots; ++k) {
            double lam[3] = {
                ab_pairs[k][0] * p1[0] + ab_pairs[k][1] * p2[0],
                ab_pairs[k][0] * p1[1] + ab_pairs[k][1] * p2[1],
                ab_pairs[k][0] * p1[2] + ab_pairs[k][1] * p2[2]
            };
            // Ensure positive ray depths
            double max_abs = 0.0;
            int max_idx = 0;
            for (int i = 0; i < 3; ++i) {
                if (std::abs(lam[i]) > max_abs) {
                    max_abs = std::abs(lam[i]);
                    max_idx = i;
                }
            }
            if (lam[max_idx] < 0.0) {
                lam[0] = -lam[0]; lam[1] = -lam[1]; lam[2] = -lam[2];
            }
            if (lam[0] <= 1e-10 || lam[1] <= 1e-10 || lam[2] <= 1e-10) continue;

            const double denom_sum = quad_form_3(M12, lam) + quad_form_3(M13, lam) + quad_form_3(M23, lam);
            if (!(denom_sum > 1e-15)) continue;
            const double scale = std::sqrt((a12 + a13 + a23) / denom_sum);
            lam[0] *= scale; lam[1] *= scale; lam[2] *= scale;

            // 2 Gauss-Newton polish iterations on law-of-cosines residuals
            for (int gn = 0; gn < 2; ++gn) {
                const double r[3] = {
                    lam[0] * lam[0] + lam[1] * lam[1] - 2.0 * b12 * lam[0] * lam[1] - a12,
                    lam[0] * lam[0] + lam[2] * lam[2] - 2.0 * b13 * lam[0] * lam[2] - a13,
                    lam[1] * lam[1] + lam[2] * lam[2] - 2.0 * b23 * lam[1] * lam[2] - a23
                };
                double J[9] = {
                    2.0 * (lam[0] - b12 * lam[1]), 2.0 * (lam[1] - b12 * lam[0]), 0.0,
                    2.0 * (lam[0] - b13 * lam[2]), 0.0,                           2.0 * (lam[2] - b13 * lam[0]),
                    0.0,                           2.0 * (lam[1] - b23 * lam[2]), 2.0 * (lam[2] - b23 * lam[1])
                };
                double rhs[3] = {-r[0], -r[1], -r[2]};
                double dl[3];
                if (!slimcv::linalg::solve(J, 3, rhs, 1, dl)) break;
                lam[0] += dl[0]; lam[1] += dl[1]; lam[2] += dl[2];
            }
            if (lam[0] <= 1e-10 || lam[1] <= 1e-10 || lam[2] <= 1e-10) continue;

            double Pc[9];
            for (int i = 0; i < 3; ++i) {
                Pc[3 * i + 0] = lam[i] * y_vecs[i][0];
                Pc[3 * i + 1] = lam[i] * y_vecs[i][1];
                Pc[3 * i + 2] = lam[i] * y_vecs[i][2];
            }
            PoseCandidate cand;
            if (!procrustes_3pt(obj_pts3, Pc, cand.R.data(), cand.t.data())) continue;

            bool dup = false;
            for (const auto& prev : out) {
                double d = 0.0;
                for (int i = 0; i < 9; ++i) d += std::abs(prev.R[i] - cand.R[i]);
                for (int i = 0; i < 3; ++i) d += std::abs(prev.t[i] - cand.t[i]);
                if (d < 1e-7) {
                    dup = true;
                    break;
                }
            }
            if (!dup) out.push_back(cand);
        }
    }
    return out;
}

PnpResult solve_pnp_p3p(
    const double* obj_pts,
    const double* img_pts,
    std::size_t n,
    const double K[9],
    std::span<const double> dist,
    DistortionModel model,
    bool use_ransac,
    const UsacOptions& opt) {
    PnpResult out;
    if (!obj_pts || !img_pts || !K || n < 3) return out;

    // Undistort to normalized coordinates and also keep undistorted pixel coordinates for reprojection error
    std::vector<double> norm_pts(2 * n);
    if (!undistort_points(img_pts, n, K, dist, model, norm_pts.data())) return out;

    if (n == 3) {
        const auto cands = pnp_p3p_minimal(obj_pts, norm_pts.data(), nullptr);
        if (cands.empty()) return out;
        out.R = cands[0].R;
        out.tvec = cands[0].t;
        slimcv::lie::so3_log(out.R.data(), out.rvec.data());
        out.inliers.assign(3, 1);
        out.inlier_count = 3;
        out.success = true;
        return out;
    }

    if (!use_ransac || n == 4) {
        // Use first 3 points to generate P3P candidates, disambiguate with remaining points
        const auto cands = pnp_p3p_minimal(obj_pts, norm_pts.data(), nullptr);
        if (cands.empty()) return out;
        double best_err = std::numeric_limits<double>::infinity();
        std::size_t best_idx = 0;
        for (std::size_t c = 0; c < cands.size(); ++c) {
            double err = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                const double* X = obj_pts + 3 * i;
                const double* R = cands[c].R.data();
                const double* t = cands[c].t.data();
                const double xc = R[0] * X[0] + R[1] * X[1] + R[2] * X[2] + t[0];
                const double yc = R[3] * X[0] + R[4] * X[1] + R[5] * X[2] + t[1];
                const double zc = R[6] * X[0] + R[7] * X[1] + R[8] * X[2] + t[2];
                if (zc <= 1e-12) {
                    err = std::numeric_limits<double>::infinity();
                    break;
                }
                const double dx = xc / zc - norm_pts[2 * i];
                const double dy = yc / zc - norm_pts[2 * i + 1];
                err += dx * dx + dy * dy;
            }
            if (err < best_err) {
                best_err = err;
                best_idx = c;
            }
        }
        if (!std::isfinite(best_err)) return out;
        out.R = cands[best_idx].R;
        out.tvec = cands[best_idx].t;
        slimcv::lie::so3_log(out.R.data(), out.rvec.data());
        out.inliers.assign(n, 1);
        out.inlier_count = n;
        out.success = true;
        return out;
    }

    // USAC RANSAC/MAGSAC++ loop using 3-pt Lambda-Twist minimal solver + SQPnP weighted refit
    std::vector<double> undist_px(2 * n);
    if (!undistort_points(img_pts, n, K, dist, model, undist_px.data(), nullptr, K)) return out;

    UsacModelSpec spec;
    spec.min_samples = 3;
    spec.model_dim = 12;  // [R(9), t(3)]
    spec.dof = 2;
    spec.spatial_dim = 2;
    spec.spatial_coords = undist_px.data();

    spec.estimate_minimal = [obj_pts, &norm_pts](const std::size_t* indices, std::vector<double>& models) -> std::size_t {
        double o3[9], p2[6];
        for (int i = 0; i < 3; ++i) {
            const std::size_t idx = indices[i];
            o3[3 * i + 0] = obj_pts[3 * idx + 0];
            o3[3 * i + 1] = obj_pts[3 * idx + 1];
            o3[3 * i + 2] = obj_pts[3 * idx + 2];
            p2[2 * i + 0] = norm_pts[2 * idx + 0];
            p2[2 * i + 1] = norm_pts[2 * idx + 1];
        }
        const auto cands = pnp_p3p_minimal(o3, p2, nullptr);
        models.resize(cands.size() * 12);
        for (std::size_t k = 0; k < cands.size(); ++k) {
            std::copy_n(cands[k].R.data(), 9, models.data() + k * 12);
            std::copy_n(cands[k].t.data(), 3, models.data() + k * 12 + 9);
        }
        return cands.size();
    };

    spec.estimate_weighted = [obj_pts, &undist_px, K](const std::size_t* indices, const double* weights,
                                                       std::size_t count, double* model) -> bool {
        if (count < 4) return false;
        std::vector<double> sub_obj(3 * count), sub_img(2 * count);
        for (std::size_t k = 0; k < count; ++k) {
            const std::size_t idx = indices[k];
            sub_obj[3 * k + 0] = obj_pts[3 * idx + 0];
            sub_obj[3 * k + 1] = obj_pts[3 * idx + 1];
            sub_obj[3 * k + 2] = obj_pts[3 * idx + 2];
            sub_img[2 * k + 0] = undist_px[2 * idx + 0];
            sub_img[2 * k + 1] = undist_px[2 * idx + 1];
        }
        std::vector<double> empty_dist;
        const auto sq = solve_pnp_sqpnp(sub_obj.data(), sub_img.data(), count, K,
                                        empty_dist, DistortionModel::pinhole, weights);
        if (!sq.success) return false;
        std::copy_n(sq.R.data(), 9, model);
        std::copy_n(sq.tvec.data(), 3, model + 9);
        return true;
    };

    spec.residual = [obj_pts, &undist_px, K](std::size_t idx, const double* model) -> double {
        const double* R = model;
        const double* t = model + 9;
        const double* X = obj_pts + 3 * idx;
        const double xc = R[0] * X[0] + R[1] * X[1] + R[2] * X[2] + t[0];
        const double yc = R[3] * X[0] + R[4] * X[1] + R[5] * X[2] + t[1];
        const double zc = R[6] * X[0] + R[7] * X[1] + R[8] * X[2] + t[2];
        if (zc <= 1e-12) return 1e12;
        const double xn = xc / zc;
        const double yn = yc / zc;
        const double u = K[0] * xn + K[1] * yn + K[2];
        const double v = K[4] * yn + K[5];
        return std::hypot(u - undist_px[2 * idx], v - undist_px[2 * idx + 1]);
    };

    const auto res = slimcv::usac_solve(n, spec, opt);
    if (!res.success || res.model.size() != 12) return out;
    std::copy_n(res.model.data(), 9, out.R.data());
    std::copy_n(res.model.data() + 9, 3, out.tvec.data());
    slimcv::lie::so3_log(out.R.data(), out.rvec.data());
    out.inliers = res.inliers;
    out.inlier_count = res.inlier_count;
    out.success = true;
    return out;
}

// ---------------------------------------------------------------------------
// 10. SQPnP (Terzakis & Lourakis, ECCV 2020)
// ---------------------------------------------------------------------------

PnpResult solve_pnp_sqpnp(
    const double* obj_pts,
    const double* img_pts,
    std::size_t n,
    const double K[9],
    std::span<const double> dist,
    DistortionModel model,
    const double* weights) {
    PnpResult out;
    if (!obj_pts || !img_pts || !K || n < 3) return out;

    std::vector<double> norm_pts(2 * n);
    if (!undistort_points(img_pts, n, K, dist, model, norm_pts.data())) return out;

    // Center world points around weighted mean for optimal conditioning
    double wsum = 0.0;
    double P_mean[3]{};
    for (std::size_t i = 0; i < n; ++i) {
        const double w = weights ? weights[i] : 1.0;
        if (w <= 0.0) continue;
        P_mean[0] += w * obj_pts[3 * i + 0];
        P_mean[1] += w * obj_pts[3 * i + 1];
        P_mean[2] += w * obj_pts[3 * i + 2];
        wsum += w;
    }
    if (!(wsum > 0.0)) return out;
    P_mean[0] /= wsum; P_mean[1] /= wsum; P_mean[2] /= wsum;

    std::vector<double> P_centered(3 * n);
    double cov_p[9]{};
    for (std::size_t i = 0; i < n; ++i) {
        P_centered[3 * i + 0] = obj_pts[3 * i + 0] - P_mean[0];
        P_centered[3 * i + 1] = obj_pts[3 * i + 1] - P_mean[1];
        P_centered[3 * i + 2] = obj_pts[3 * i + 2] - P_mean[2];
        const double w = weights ? weights[i] : 1.0;
        if (w <= 0.0) continue;
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                cov_p[3 * r + c] += w * P_centered[3 * i + r] * P_centered[3 * i + c];
            }
        }
    }

    // Accumulate S_Q (3x3), S_QPi (3x9), Omega_raw (9x9) in O(N)
    double S_Q[9]{};
    double S_QPi[27]{};
    double Omega_raw[81]{};

    for (std::size_t i = 0; i < n; ++i) {
        const double w = weights ? weights[i] : 1.0;
        if (w <= 0.0) continue;
        const double x = norm_pts[2 * i + 0];
        const double y = norm_pts[2 * i + 1];
        const double X = P_centered[3 * i + 0];
        const double Y = P_centered[3 * i + 1];
        const double Z = P_centered[3 * i + 2];
        const double P[3] = {X, Y, Z};

        // Q = [[1, 0, -x], [0, 1, -y], [-x, -y, x^2 + y^2]]
        const double Q[9] = {
             1.0,  0.0, -x,
             0.0,  1.0, -y,
            -x,   -y,    x * x + y * y
        };
        for (int k = 0; k < 9; ++k) S_Q[k] += w * Q[k];

        // Pi = I_3 (x) P^T: row a has P^T in block a*3..a*3+2
        for (int a = 0; a < 3; ++a) {
            for (int b = 0; b < 3; ++b) {
                const double wq = w * Q[3 * a + b];
                for (int c = 0; c < 3; ++c) {
                    S_QPi[a * 9 + (3 * b + c)] += wq * P[c];
                }
            }
        }

        // Omega_raw += w * Pi^T * Q * Pi -> block (a, b) is w * Q[a, b] * (P * P^T)
        double PPt[9];
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) PPt[3 * r + c] = P[r] * P[c];
        }
        for (int a = 0; a < 3; ++a) {
            for (int b = 0; b < 3; ++b) {
                const double wq = w * Q[3 * a + b];
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        Omega_raw[(3 * a + r) * 9 + (3 * b + c)] += wq * PPt[3 * r + c];
                    }
                }
            }
        }
    }

    double S_Q_inv[9]{};
    if (!slimcv::linalg::inv(S_Q, 3, S_Q_inv)) return out;

    // M_t = -S_Q_inv * S_QPi (3x9)
    double M_t[27]{};
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 9; ++c) {
            double s = 0.0;
            for (int k = 0; k < 3; ++k) s += S_Q_inv[3 * r + k] * S_QPi[k * 9 + c];
            M_t[r * 9 + c] = -s;
        }
    }

    // Omega = Omega_raw - S_QPi^T * S_Q_inv * S_QPi = Omega_raw + S_QPi^T * M_t
    double Omega[81]{};
    for (int r = 0; r < 9; ++r) {
        for (int c = 0; c < 9; ++c) {
            double s = Omega_raw[r * 9 + c];
            for (int k = 0; k < 3; ++k) s += S_QPi[k * 9 + r] * M_t[k * 9 + c];
            Omega[r * 9 + c] = s;
        }
    }
    for (int r = 0; r < 9; ++r) {
        for (int c = r + 1; c < 9; ++c) {
            const double sym = 0.5 * (Omega[r * 9 + c] + Omega[c * 9 + r]);
            Omega[r * 9 + c] = Omega[c * 9 + r] = sym;
        }
    }

    double evals[9], evecs[81];
    if (!slimcv::linalg::eigh(Omega, 9, evals, evecs, true)) return out;

    std::vector<std::array<double, 9>> R_inits;
    constexpr double kSqrt3 = 1.73205080756887729352;
    const std::size_t n_eigs = std::min<std::size_t>(4, 9);
    for (std::size_t k = 0; k < n_eigs; ++k) {
        if (k > 1 && evals[k] > 0.05 * evals[8] + 1e-6) break;
        double Mp[9], Mm[9], Rp[9], Rm[9];
        for (int r = 0; r < 9; ++r) {
            const double v = kSqrt3 * evecs[r * 9 + k];
            Mp[r] = v;
            Mm[r] = -v;
        }
        if (nearest_so3(Mp, Rp)) R_inits.push_back({Rp[0], Rp[1], Rp[2], Rp[3], Rp[4], Rp[5], Rp[6], Rp[7], Rp[8]});
        if (nearest_so3(Mm, Rm)) R_inits.push_back({Rm[0], Rm[1], Rm[2], Rm[3], Rm[4], Rm[5], Rm[6], Rm[7], Rm[8]});
    }

    // Planar fallback candidate if world points are near-planar
    double p_ev[3], p_evec[9];
    sym_eigen_3x3(cov_p, p_ev, p_evec);
    if (p_ev[0] <= 1e-6 * std::max(1.0, p_ev[2]) && n >= 4) {
        double R_pl[9], t_pl[3];
        if (planar_homography_init(P_centered.data(), norm_pts.data(), n, R_pl, t_pl)) {
            R_inits.push_back({R_pl[0], R_pl[1], R_pl[2], R_pl[3], R_pl[4], R_pl[5], R_pl[6], R_pl[7], R_pl[8]});
        }
    }

    auto eval_omega = [&](const double r[9]) -> double {
        double Or[9]{};
        for (int i = 0; i < 9; ++i) {
            double s = 0.0;
            for (int j = 0; j < 9; ++j) s += Omega[i * 9 + j] * r[j];
            Or[i] = s;
        }
        double q = 0.0;
        for (int i = 0; i < 9; ++i) q += r[i] * Or[i];
        return q;
    };

    int best_pos_depth = -1;
    double best_cost = std::numeric_limits<double>::infinity();
    std::array<double, 9> best_R{};
    std::array<double, 3> best_t{};

    for (const auto& R0 : R_inits) {
        std::array<double, 9> R = R0;
        double cur_cost = eval_omega(R.data());
        double lambda = 1e-6;

        for (int iter = 0; iter < 30; ++iter) {
            // Tangent basis G (9x3) for dR = [dw]_x R
            double G[27]{};
            for (int c = 0; c < 3; ++c) {
                const double r0 = R[0 * 3 + c], r1 = R[1 * 3 + c], r2 = R[2 * 3 + c];
                // Row 0..2: [0, r2, -r1]
                G[(0 * 3 + c) * 3 + 1] = r2;  G[(0 * 3 + c) * 3 + 2] = -r1;
                // Row 3..5: [-r2, 0, r0]
                G[(1 * 3 + c) * 3 + 0] = -r2; G[(1 * 3 + c) * 3 + 2] = r0;
                // Row 6..8: [r1, -r0, 0]
                G[(2 * 3 + c) * 3 + 0] = r1;  G[(2 * 3 + c) * 3 + 1] = -r0;
            }

            double Or[9]{};
            for (int i = 0; i < 9; ++i) {
                double s = 0.0;
                for (int j = 0; j < 9; ++j) s += Omega[i * 9 + j] * R[j];
                Or[i] = s;
            }
            double grad[3]{};
            for (int a = 0; a < 3; ++a) {
                double s = 0.0;
                for (int i = 0; i < 9; ++i) s += G[i * 3 + a] * Or[i];
                grad[a] = -s;
            }
            const double grad_norm = std::sqrt(grad[0] * grad[0] + grad[1] * grad[1] + grad[2] * grad[2]);
            if (grad_norm < 1e-12) break;

            double H[9]{};
            double OG[27]{};
            for (int i = 0; i < 9; ++i) {
                for (int a = 0; a < 3; ++a) {
                    double s = 0.0;
                    for (int j = 0; j < 9; ++j) s += Omega[i * 9 + j] * G[j * 3 + a];
                    OG[i * 3 + a] = s;
                }
            }
            for (int a = 0; a < 3; ++a) {
                for (int b = a; b < 3; ++b) {
                    double s = 0.0;
                    for (int i = 0; i < 9; ++i) s += G[i * 3 + a] * OG[i * 3 + b];
                    H[3 * a + b] = H[3 * b + a] = s;
                }
                H[3 * a + a] += lambda * std::max(1.0, H[3 * a + a]);
            }

            double dw[3]{};
            if (!slimcv::linalg::solve(H, 3, grad, 1, dw)) {
                lambda *= 10.0;
                continue;
            }
            if (dw[0] * dw[0] + dw[1] * dw[1] + dw[2] * dw[2] < 1e-26) break;

            double dR[9], R_cand[9];
            slimcv::lie::so3_exp(dw, dR);
            mat3_mul(dR, R.data(), R_cand);
            const double cand_cost = eval_omega(R_cand);
            if (cand_cost < cur_cost) {
                std::copy_n(R_cand, 9, R.data());
                cur_cost = cand_cost;
                lambda = std::max(lambda * 0.25, 1e-12);
            } else {
                lambda *= 4.0;
                if (lambda > 1e10) break;
            }
        }

        nearest_so3(R.data(), R.data());
        cur_cost = eval_omega(R.data());

        double t_cent[3]{};
        for (int a = 0; a < 3; ++a) {
            double s = 0.0;
            for (int c = 0; c < 9; ++c) s += M_t[a * 9 + c] * R[c];
            t_cent[a] = s;
        }
        double R_mean[3]{};
        mat3_mul_vec3(R.data(), P_mean, R_mean);
        const double t_full[3] = {
            t_cent[0] - R_mean[0],
            t_cent[1] - R_mean[1],
            t_cent[2] - R_mean[2]
        };

        int pos_depth = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const double z = R[6] * obj_pts[3 * i + 0] + R[7] * obj_pts[3 * i + 1] + R[8] * obj_pts[3 * i + 2] + t_full[2];
            if (z > 0.0) ++pos_depth;
        }

        if (pos_depth > best_pos_depth ||
            (pos_depth == best_pos_depth && cur_cost < best_cost)) {
            best_pos_depth = pos_depth;
            best_cost = cur_cost;
            best_R = R;
            best_t = {t_full[0], t_full[1], t_full[2]};
        }
    }

    if (best_pos_depth <= 0 || !std::isfinite(best_cost)) return out;
    out.R = best_R;
    out.tvec = best_t;
    slimcv::lie::so3_log(out.R.data(), out.rvec.data());
    out.inliers.assign(n, 1);
    out.inlier_count = n;
    out.success = true;
    return out;
}

// ---------------------------------------------------------------------------
// 11. Lindstrom (2010) Optimal 2-View Triangulation
// ---------------------------------------------------------------------------

bool triangulate_points(
    const double P1[12],
    const double P2[12],
    const double* pts1,
    const double* pts2,
    std::size_t n,
    double* pts3d_out) {
    if (!P1 || !P2) return false;
    if (n == 0) return true;
    if (!pts1 || !pts2 || !pts3d_out) return false;

    double F[9];
    const bool have_F = fundamental_from_projections(P1, P2, F);
    const double f00 = F[0], f01 = F[1], f10 = F[3], f11 = F[4];

    const int threads = slimcv::get_num_threads();
    slimcv::detail::partition(n, (n >= 1024 ? threads : 1), [&](std::size_t begin, std::size_t end, std::size_t) {
        for (std::size_t i = begin; i < end; ++i) {
            const double u1 = pts1[2 * i + 0], v1 = pts1[2 * i + 1];
            const double u2 = pts2[2 * i + 0], v2 = pts2[2 * i + 1];

            double X_dlt[3]{};
            const bool have_dlt = triangulate_dlt_single(P1, P2, u1, v1, u2, v2, X_dlt);
            const double dlt_err = have_dlt ? reproj_sq_2view(P1, P2, u1, v1, u2, v2, X_dlt)
                                            : std::numeric_limits<double>::infinity();

            double* X_dst = pts3d_out + 3 * i;
            if (!have_F) {
                if (have_dlt) {
                    X_dst[0] = X_dlt[0]; X_dst[1] = X_dlt[1]; X_dst[2] = X_dlt[2];
                } else {
                    X_dst[0] = X_dst[1] = X_dst[2] = std::numeric_limits<double>::quiet_NaN();
                }
                continue;
            }

            // Lindstrom quadratic fixed-point iteration for exact L2 optimal point correction
            const double ax = F[0] * u1 + F[1] * v1 + F[2];
            const double ay = F[3] * u1 + F[4] * v1 + F[5];
            const double bx = F[0] * u2 + F[3] * v2 + F[6];
            const double by = F[1] * u2 + F[4] * v2 + F[7];
            const double c_epi = u2 * ax + v2 * ay + (F[6] * u1 + F[7] * v1 + F[8]);

            double dx1 = 0.0, dy1 = 0.0, dx2 = 0.0, dy2 = 0.0;
            bool lindstrom_ok = true;
            for (int iter = 0; iter < 5; ++iter) {
                const double n1x = bx - (f00 * dx2 + f10 * dy2);
                const double n1y = by - (f01 * dx2 + f11 * dy2);
                const double n2x = ax - (f00 * dx1 + f01 * dy1);
                const double n2y = ay - (f10 * dx1 + f11 * dy1);

                const double Aq = n2x * (f00 * n1x + f01 * n1y) + n2y * (f10 * n1x + f11 * n1y);
                const double Bq = 0.5 * (ax * n2x + ay * n2y + bx * n1x + by * n1y);
                const double disc = Bq * Bq - Aq * c_epi;
                if (disc < 0.0 || std::abs(Bq) <= 1e-18) {
                    lindstrom_ok = false;
                    break;
                }
                const double lam = c_epi / (Bq + std::copysign(std::sqrt(disc), Bq));
                const double next_dx1 = lam * n1x;
                const double next_dy1 = lam * n1y;
                const double next_dx2 = lam * n2x;
                const double next_dy2 = lam * n2y;
                const double step_sq = (next_dx1 - dx1) * (next_dx1 - dx1) +
                                       (next_dy1 - dy1) * (next_dy1 - dy1) +
                                       (next_dx2 - dx2) * (next_dx2 - dx2) +
                                       (next_dy2 - dy2) * (next_dy2 - dy2);
                dx1 = next_dx1; dy1 = next_dy1; dx2 = next_dx2; dy2 = next_dy2;
                if (step_sq <= 1e-28) break;
            }

            if (lindstrom_ok) {
                const double hu1 = u1 - dx1, hv1 = v1 - dy1;
                const double hu2 = u2 - dx2, hv2 = v2 - dy2;
                double X_opt[3]{};
                if (triangulate_dlt_single(P1, P2, hu1, hv1, hu2, hv2, X_opt)) {
                    const double opt_err = reproj_sq_2view(P1, P2, u1, v1, u2, v2, X_opt);
                    if (opt_err <= dlt_err + 1e-14) {
                        X_dst[0] = X_opt[0]; X_dst[1] = X_opt[1]; X_dst[2] = X_opt[2];
                        continue;
                    }
                }
            }

            if (have_dlt) {
                X_dst[0] = X_dlt[0]; X_dst[1] = X_dlt[1]; X_dst[2] = X_dlt[2];
            } else {
                X_dst[0] = X_dst[1] = X_dst[2] = std::numeric_limits<double>::quiet_NaN();
            }
        }
    });
    return true;
}

// ---------------------------------------------------------------------------
// 12. Weighted N-View DLT Triangulation
// ---------------------------------------------------------------------------

bool triangulate_points_nview(
    const double* Ps,
    const double* pts,
    std::size_t n_views,
    std::size_t n_points,
    double* pts3d_out,
    const double* weights) {
    if (!Ps || n_views < 2) return false;
    if (n_points == 0) return true;
    if (!pts || !pts3d_out) return false;

    const int threads = slimcv::get_num_threads();
    slimcv::detail::partition(n_points, (n_points >= 512 ? threads : 1),
        [&](std::size_t begin, std::size_t end, std::size_t) {
            std::vector<double> A(2 * n_views * 4);
            std::vector<double> U(2 * n_views * 4);
            double S[4], Vt[16];

            for (std::size_t j = begin; j < end; ++j) {
                std::size_t rows = 0;
                for (std::size_t m = 0; m < n_views; ++m) {
                    const double w = weights ? weights[m * n_points + j] : 1.0;
                    if (!(w > 0.0)) continue;
                    const double u = pts[(m * n_points + j) * 2 + 0];
                    const double v = pts[(m * n_points + j) * 2 + 1];
                    if (!std::isfinite(u) || !std::isfinite(v)) continue;

                    const double* P = Ps + m * 12;
                    const double sw = std::sqrt(w);
                    double* r0 = A.data() + rows * 4;
                    double* r1 = A.data() + (rows + 1) * 4;
                    double n0 = 0.0, n1 = 0.0;
                    for (int c = 0; c < 4; ++c) {
                        r0[c] = u * P[8 + c] - P[0 + c];
                        r1[c] = v * P[8 + c] - P[4 + c];
                        n0 += r0[c] * r0[c];
                        n1 += r1[c] * r1[c];
                    }
                    const double s0 = (n0 > 1e-24) ? (sw / std::sqrt(n0)) : sw;
                    const double s1 = (n1 > 1e-24) ? (sw / std::sqrt(n1)) : sw;
                    for (int c = 0; c < 4; ++c) {
                        r0[c] *= s0;
                        r1[c] *= s1;
                    }
                    rows += 2;
                }

                double* X_dst = pts3d_out + 3 * j;
                if (rows < 4 ||
                    !slimcv::linalg::svd(A.data(), rows, 4, U.data(), S, Vt, false)) {
                    X_dst[0] = X_dst[1] = X_dst[2] = std::numeric_limits<double>::quiet_NaN();
                    continue;
                }
                const double* Xh = Vt + 3 * 4;
                if (std::abs(Xh[3]) <= 1e-14 || !std::isfinite(Xh[3])) {
                    X_dst[0] = X_dst[1] = X_dst[2] = std::numeric_limits<double>::quiet_NaN();
                    continue;
                }
                X_dst[0] = Xh[0] / Xh[3];
                X_dst[1] = Xh[1] / Xh[3];
                X_dst[2] = Xh[2] / Xh[3];
            }
        });
    return true;
}

}  // namespace slimcv::calib3d
