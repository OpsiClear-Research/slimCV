#include "slimcv/linalg.hpp"
#include "execution.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

#ifdef SLIMCV_AVX2
#include <immintrin.h>
#endif

namespace slimcv::linalg {
namespace {

inline bool all_finite(const double* ptr, std::size_t count) {
    for (std::size_t i = 0; i < count; ++i) {
        if (!std::isfinite(ptr[i])) return false;
    }
    return true;
}

inline void givens(double a, double b, double& c, double& s, double& r) noexcept {
    r = std::hypot(a, b);
    if (r == 0.0) {
        c = 1.0;
        s = 0.0;
    } else {
        c = a / r;
        s = b / r;
    }
}

// Compute Householder vector for x[0..len-1]: H = I - beta * v * v^T with v[0] = 1.
// `x` is overwritten with alpha at x[0] and v[1..len-1] at x[1..len-1] (stride `stride`).
double make_householder(double* x, std::size_t len, std::size_t stride) {
    if (len <= 1) return 0.0;
    double max_abs = 0.0;
    for (std::size_t i = 0; i < len; ++i) {
        max_abs = std::max(max_abs, std::abs(x[i * stride]));
    }
    if (max_abs == 0.0) return 0.0;

    double tail_sq = 0.0;
    for (std::size_t i = 1; i < len; ++i) {
        const double scaled = x[i * stride] / max_abs;
        tail_sq += scaled * scaled;
    }
    if (tail_sq == 0.0) return 0.0;

    const double x0_scaled = x[0] / max_abs;
    const double norm_scaled = std::sqrt(x0_scaled * x0_scaled + tail_sq);
    const double alpha_scaled = (x0_scaled >= 0.0) ? -norm_scaled : norm_scaled;
    const double v0_scaled = x0_scaled - alpha_scaled;
    const double v0 = v0_scaled * max_abs;
    const double alpha = alpha_scaled * max_abs;

    for (std::size_t i = 1; i < len; ++i) {
        x[i * stride] /= v0;
    }
    x[0] = alpha;
    return -v0_scaled / alpha_scaled;
}

// Bidiagonal SVD core on m_b x n_b matrix `work` (m_b >= n_b), producing:
// work = U * diag(s) * Vt, where U is m_b x u_cols, s is length n_b, Vt is n_b x n_b.
bool bidiagonal_svd_core(std::vector<double>& work, std::size_t m_b, std::size_t n_b,
                         double* u_mat, std::size_t u_cols, double* s_vec, double* vt_mat) {
    if (n_b == 0) {
        if (u_cols > 0) {
            std::fill_n(u_mat, m_b * u_cols, 0.0);
            for (std::size_t i = 0; i < std::min(m_b, u_cols); ++i) u_mat[i * u_cols + i] = 1.0;
        }
        return true;
    }

    std::vector<double> d(n_b, 0.0);
    std::vector<double> e(n_b > 1 ? n_b - 1 : 1, 0.0);
    std::vector<double> beta_l(n_b, 0.0);
    std::vector<double> beta_r(n_b > 1 ? n_b - 1 : 1, 0.0);

    // 1. Householder bidiagonalization: A = U_1 * B * V_1^T.
    for (std::size_t j = 0; j < n_b; ++j) {
        const std::size_t col_len = m_b - j;
        if (col_len > 1) {
            const double bl = make_householder(work.data() + j * n_b + j, col_len, n_b);
            beta_l[j] = bl;
            d[j] = work[j * n_b + j];
            if (bl != 0.0 && j + 1 < n_b) {
                for (std::size_t col = j + 1; col < n_b; ++col) {
                    double dot = work[j * n_b + col];
                    for (std::size_t i = j + 1; i < m_b; ++i) {
                        dot += work[i * n_b + j] * work[i * n_b + col];
                    }
                    const double scale = bl * dot;
                    work[j * n_b + col] -= scale;
                    for (std::size_t i = j + 1; i < m_b; ++i) {
                        work[i * n_b + col] -= scale * work[i * n_b + j];
                    }
                }
            }
        } else {
            d[j] = work[j * n_b + j];
        }

        if (j + 2 < n_b) {
            const std::size_t row_len = n_b - (j + 1);
            const double br = make_householder(work.data() + j * n_b + (j + 1), row_len, 1);
            beta_r[j] = br;
            e[j] = work[j * n_b + (j + 1)];
            if (br != 0.0) {
                for (std::size_t row = j + 1; row < m_b; ++row) {
                    double dot = work[row * n_b + (j + 1)];
                    for (std::size_t col = j + 2; col < n_b; ++col) {
                        dot += work[j * n_b + col] * work[row * n_b + col];
                    }
                    const double scale = br * dot;
                    work[row * n_b + (j + 1)] -= scale;
                    for (std::size_t col = j + 2; col < n_b; ++col) {
                        work[row * n_b + col] -= scale * work[j * n_b + col];
                    }
                }
            }
        } else if (j + 1 < n_b) {
            e[j] = work[j * n_b + (j + 1)];
        }
    }

    // 2. Accumulate U_1 (m_b x u_cols) backwards.
    std::fill_n(u_mat, m_b * u_cols, 0.0);
    for (std::size_t i = 0; i < std::min(m_b, u_cols); ++i) {
        u_mat[i * u_cols + i] = 1.0;
    }
    for (std::size_t jj = n_b; jj-- > 0;) {
        const double bl = beta_l[jj];
        if (bl == 0.0) continue;
        for (std::size_t col = jj; col < u_cols; ++col) {
            double dot = u_mat[jj * u_cols + col];
            for (std::size_t i = jj + 1; i < m_b; ++i) {
                dot += work[i * n_b + jj] * u_mat[i * u_cols + col];
            }
            const double scale = bl * dot;
            u_mat[jj * u_cols + col] -= scale;
            for (std::size_t i = jj + 1; i < m_b; ++i) {
                u_mat[i * u_cols + col] -= scale * work[i * n_b + jj];
            }
        }
    }

    // 3. Accumulate V_1^T (n_b x n_b) backwards.
    std::fill_n(vt_mat, n_b * n_b, 0.0);
    for (std::size_t i = 0; i < n_b; ++i) {
        vt_mat[i * n_b + i] = 1.0;
    }
    if (n_b >= 3) {
        for (std::size_t jj = n_b - 2; jj-- > 0;) {
            const double br = beta_r[jj];
            if (br == 0.0) continue;
            // V_1^T = H_{R, n_b-3} * ... * H_{R, 0}: right-multiply by H_{R, jj} on rows/cols jj+1..n_b-1.
            for (std::size_t row = jj + 1; row < n_b; ++row) {
                double dot = vt_mat[row * n_b + (jj + 1)];
                for (std::size_t col = jj + 2; col < n_b; ++col) {
                    dot += vt_mat[row * n_b + col] * work[jj * n_b + col];
                }
                const double scale = br * dot;
                vt_mat[row * n_b + (jj + 1)] -= scale;
                for (std::size_t col = jj + 2; col < n_b; ++col) {
                    vt_mat[row * n_b + col] -= scale * work[jj * n_b + col];
                }
            }
        }
    }

    // 4. Implicit Golub-Kahan QR iteration on upper bidiagonal B.
    auto rotate_u_cols = [&](std::size_t c0, std::size_t c1, double c, double s) {
        for (std::size_t row = 0; row < m_b; ++row) {
            const double u0 = u_mat[row * u_cols + c0];
            const double u1 = u_mat[row * u_cols + c1];
            u_mat[row * u_cols + c0] = c * u0 + s * u1;
            u_mat[row * u_cols + c1] = -s * u0 + c * u1;
        }
    };
    auto rotate_vt_rows = [&](std::size_t r0, std::size_t r1, double c, double s) {
        double* row0 = vt_mat + r0 * n_b;
        double* row1 = vt_mat + r1 * n_b;
        for (std::size_t col = 0; col < n_b; ++col) {
            const double v0 = row0[col];
            const double v1 = row1[col];
            row0[col] = c * v0 + s * v1;
            row1[col] = -s * v0 + c * v1;
        }
    };

    double max_elem = 0.0;
    for (std::size_t i = 0; i < n_b; ++i) max_elem = std::max(max_elem, std::abs(d[i]));
    for (std::size_t i = 0; i + 1 < n_b; ++i) max_elem = std::max(max_elem, std::abs(e[i]));

    if (max_elem > 0.0 && n_b >= 2) {
        for (std::size_t i = 0; i < n_b; ++i) d[i] /= max_elem;
        for (std::size_t i = 0; i + 1 < n_b; ++i) e[i] /= max_elem;

        const double eps = std::numeric_limits<double>::epsilon();
        const std::size_t max_iter = 64 * n_b;
        std::size_t m_end = n_b - 1;
        std::size_t iter = 0;

        while (m_end > 0 && iter < max_iter) {
            const double tol_mul = (iter > 32 * n_b) ? 16.0 * eps : 2.0 * eps;
            std::size_t l = m_end;
            while (l > 0) {
                const double thresh = tol_mul * (std::abs(d[l - 1]) + std::abs(d[l]));
                if (std::abs(e[l - 1]) <= thresh || std::abs(e[l - 1]) <= eps * 1e-2) {
                    if (std::abs(e[l - 1]) <= std::max(thresh, eps * 1e-12)) {
                        e[l - 1] = 0.0;
                        break;
                    }
                }
                --l;
            }
            if (l == m_end) {
                --m_end;
                continue;
            }

            // Check for zero diagonal entries in [l .. m_end - 1].
            bool split_zero = false;
            for (std::size_t i = l; i < m_end; ++i) {
                if (std::abs(d[i]) <= eps) {
                    d[i] = 0.0;
                    double bulge = e[i];
                    e[i] = 0.0;
                    for (std::size_t k = i + 1; k <= m_end; ++k) {
                        double c = 1.0, s = 0.0, r = 0.0;
                        givens(d[k], bulge, c, s, r);
                        d[k] = r;
                        if (k < m_end) {
                            bulge = -s * e[k];
                            e[k] = c * e[k];
                        }
                        rotate_u_cols(k, i, c, s);
                    }
                    split_zero = true;
                    break;
                }
            }
            if (split_zero) continue;

            // Check for zero diagonal at m_end.
            if (std::abs(d[m_end]) <= eps) {
                d[m_end] = 0.0;
                double bulge = e[m_end - 1];
                e[m_end - 1] = 0.0;
                for (std::size_t k = m_end; k-- > l;) {
                    double c = 1.0, s = 0.0, r = 0.0;
                    givens(d[k], bulge, c, s, r);
                    d[k] = r;
                    if (k > l) {
                        bulge = -s * e[k - 1];
                        e[k - 1] = c * e[k - 1];
                    }
                    rotate_vt_rows(k, m_end, c, s);
                }
                --m_end;
                continue;
            }

            // Wilkinson shift from trailing 2x2 of B^T B.
            double mu = 0.0;
            if ((iter % 25) != 24) {
                const double dm1 = d[m_end - 1];
                const double dm = d[m_end];
                const double em1 = e[m_end - 1];
                const double em2 = (m_end - 1 > l) ? e[m_end - 2] : 0.0;
                const double t11 = dm1 * dm1 + em2 * em2;
                const double t22 = dm * dm + em1 * em1;
                const double t12 = dm1 * em1;
                const double delta = 0.5 * (t11 - t22);
                const double denom = delta + std::copysign(std::hypot(delta, t12), delta);
                mu = t22 - (denom != 0.0 ? (t12 * t12) / denom : 0.0);
            }

            double y = d[l] * d[l] - mu;
            double z = d[l] * e[l];
            for (std::size_t k = l; k < m_end; ++k) {
                double c = 1.0, s = 0.0, r = 0.0;
                givens(y, z, c, s, r);
                if (k > l) e[k - 1] = r;
                const double dk = d[k];
                const double ek = e[k];
                const double dk1 = d[k + 1];
                const double dkp = c * dk + s * ek;
                const double ekp = -s * dk + c * ek;
                const double bulge = s * dk1;
                const double dk1p = c * dk1;
                rotate_vt_rows(k, k + 1, c, s);

                givens(dkp, bulge, c, s, r);
                d[k] = r;
                e[k] = c * ekp + s * dk1p;
                d[k + 1] = -s * ekp + c * dk1p;
                rotate_u_cols(k, k + 1, c, s);

                if (k + 1 < m_end) {
                    y = e[k];
                    z = s * e[k + 1];
                    e[k + 1] = c * e[k + 1];
                }
            }
            ++iter;
        }

        for (std::size_t i = 0; i < n_b; ++i) d[i] *= max_elem;
    }

    // 5. Ensure non-negative singular values and sort descending.
    for (std::size_t i = 0; i < n_b; ++i) {
        if (d[i] < 0.0) {
            d[i] = -d[i];
            for (std::size_t row = 0; row < m_b; ++row) {
                u_mat[row * u_cols + i] = -u_mat[row * u_cols + i];
            }
        }
    }

    std::vector<std::size_t> order(n_b);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return d[a] > d[b];
    });

    bool needs_perm = false;
    for (std::size_t i = 0; i < n_b; ++i) {
        if (order[i] != i) {
            needs_perm = true;
            break;
        }
    }
    if (needs_perm) {
        std::vector<double> u_copy(m_b * n_b);
        std::vector<double> vt_copy(n_b * n_b);
        for (std::size_t row = 0; row < m_b; ++row) {
            for (std::size_t k = 0; k < n_b; ++k) {
                u_copy[row * n_b + k] = u_mat[row * u_cols + order[k]];
            }
        }
        for (std::size_t k = 0; k < n_b; ++k) {
            std::copy_n(vt_mat + order[k] * n_b, n_b, vt_copy.data() + k * n_b);
            s_vec[k] = d[order[k]];
        }
        for (std::size_t row = 0; row < m_b; ++row) {
            std::copy_n(u_copy.data() + row * n_b, n_b, u_mat + row * u_cols);
        }
        std::copy_n(vt_copy.data(), n_b * n_b, vt_mat);
    } else {
        std::copy_n(d.data(), n_b, s_vec);
    }
    return true;
}

// Balance a d x d companion/general matrix before Hessenberg/Francis QR.
void balance_matrix(std::vector<double>& h, std::size_t n) {
    constexpr double radix = 2.0;
    constexpr double sqrdx = radix * radix;
    bool converged = false;
    while (!converged) {
        converged = true;
        for (std::size_t i = 0; i < n; ++i) {
            double r = 0.0, c = 0.0;
            for (std::size_t j = 0; j < n; ++j) {
                if (j != i) {
                    c += std::abs(h[j * n + i]);
                    r += std::abs(h[i * n + j]);
                }
            }
            if (c != 0.0 && r != 0.0) {
                double g = r / radix;
                double f = 1.0;
                const double s = c + r;
                while (c < g) {
                    f *= radix;
                    c *= sqrdx;
                }
                g = r * radix;
                while (c > g) {
                    f /= radix;
                    c /= sqrdx;
                }
                if ((c + r) / f < 0.95 * s) {
                    converged = false;
                    const double inv_f = 1.0 / f;
                    for (std::size_t j = 0; j < n; ++j) h[i * n + j] *= inv_f;
                    for (std::size_t j = 0; j < n; ++j) h[j * n + i] *= f;
                }
            }
        }
    }
}

// Francis double-shift QR on an upper Hessenberg n x n matrix H.
std::vector<std::complex<double>> hessenberg_qr_eigenvalues(std::vector<double>& h, std::size_t n) {
    std::vector<std::complex<double>> roots;
    roots.reserve(n);
    if (n == 0) return roots;

    double anorm = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = (i > 0 ? i - 1 : 0); j < n; ++j) {
            anorm += std::abs(h[i * n + j]);
        }
    }
    const double eps = std::numeric_limits<double>::epsilon();

    std::ptrdiff_t nn = static_cast<std::ptrdiff_t>(n) - 1;
    double t = 0.0;
    while (nn >= 0) {
        std::size_t its = 0;
        std::ptrdiff_t l = nn;
        do {
            for (l = nn; l >= 1; --l) {
                double s = std::abs(h[static_cast<std::size_t>(l - 1) * n + static_cast<std::size_t>(l - 1)]) +
                           std::abs(h[static_cast<std::size_t>(l) * n + static_cast<std::size_t>(l)]);
                if (s == 0.0) s = anorm;
                if (std::abs(h[static_cast<std::size_t>(l) * n + static_cast<std::size_t>(l - 1)]) <= eps * s) {
                    h[static_cast<std::size_t>(l) * n + static_cast<std::size_t>(l - 1)] = 0.0;
                    break;
                }
            }
            const auto un = static_cast<std::size_t>(nn);
            double x = h[un * n + un];
            if (l == nn) {
                roots.emplace_back(x + t, 0.0);
                --nn;
            } else {
                const auto un1 = static_cast<std::size_t>(nn - 1);
                double y = h[un1 * n + un1];
                double w = h[un * n + un1] * h[un1 * n + un];
                if (l == nn - 1) {
                    double p = 0.5 * (y - x);
                    double q = p * p + w;
                    double z = std::sqrt(std::abs(q));
                    x += t;
                    if (q >= 0.0) {
                        z = p + std::copysign(z, p);
                        roots.emplace_back(x + z, 0.0);
                        roots.emplace_back(z != 0.0 ? x - w / z : x + z, 0.0);
                    } else {
                        roots.emplace_back(x + p, z);
                        roots.emplace_back(x + p, -z);
                    }
                    nn -= 2;
                } else {
                    if (its >= 60 * n) {
                        // Fallback: return diagonal entries if stagnant.
                        roots.emplace_back(x + t, 0.0);
                        --nn;
                        break;
                    }
                    if (its == 10 || its == 20 || (its > 20 && (its % 15) == 0)) {
                        t += x;
                        for (std::size_t i = 0; i <= un; ++i) h[i * n + i] -= x;
                        const double s = std::abs(h[un * n + un1]) +
                                         std::abs(h[un1 * n + static_cast<std::size_t>(nn - 2)]);
                        y = x = 0.75 * s;
                        w = -0.4375 * s * s;
                    }
                    ++its;
                    std::ptrdiff_t m = nn - 2;
                    double p = 0.0, q = 0.0, r = 0.0;
                    for (; m >= l; --m) {
                        const auto um = static_cast<std::size_t>(m);
                        const double z = h[um * n + um];
                        const double rr = x - z;
                        const double ss = y - z;
                        p = (rr * ss - w) / h[(um + 1) * n + um] + h[um * n + (um + 1)];
                        q = h[(um + 1) * n + (um + 1)] - z - rr - ss;
                        r = h[(um + 2) * n + (um + 1)];
                        const double scale = std::abs(p) + std::abs(q) + std::abs(r);
                        p /= scale;
                        q /= scale;
                        r /= scale;
                        if (m == l) break;
                        const double u = std::abs(h[um * n + (um - 1)]) * (std::abs(q) + std::abs(r));
                        const double v = std::abs(p) * (std::abs(h[(um - 1) * n + (um - 1)]) +
                                                       std::abs(z) +
                                                       std::abs(h[(um + 1) * n + (um + 1)]));
                        if (u <= eps * v) break;
                    }
                    for (std::ptrdiff_t i = m; i <= nn - 2; ++i) {
                        h[static_cast<std::size_t>(i + 2) * n + static_cast<std::size_t>(i)] = 0.0;
                        if (i != m) {
                            h[static_cast<std::size_t>(i + 2) * n + static_cast<std::size_t>(i - 1)] = 0.0;
                        }
                    }
                    for (std::ptrdiff_t k = m; k <= nn - 1; ++k) {
                        const auto uk = static_cast<std::size_t>(k);
                        if (k != m) {
                            p = h[uk * n + (uk - 1)];
                            q = h[(uk + 1) * n + (uk - 1)];
                            r = (k != nn - 1) ? h[(uk + 2) * n + (uk - 1)] : 0.0;
                            x = std::abs(p) + std::abs(q) + std::abs(r);
                            if (x != 0.0) {
                                p /= x;
                                q /= x;
                                r /= x;
                            }
                        } else {
                            x = 1.0;
                        }
                        if (x != 0.0) {
                            double s = std::copysign(std::sqrt(p * p + q * q + r * r), p);
                            if (s != 0.0) {
                                if (k == m) {
                                    if (l != m) {
                                        h[uk * n + (uk - 1)] = -h[uk * n + (uk - 1)];
                                    }
                                } else {
                                    h[uk * n + (uk - 1)] = -s * x;
                                }
                                p += s;
                                x = p / s;
                                y = q / s;
                                const double z = r / s;
                                q /= p;
                                r /= p;
                                for (std::size_t j = uk; j <= un; ++j) {
                                    double pp = h[uk * n + j] + q * h[(uk + 1) * n + j];
                                    if (k != nn - 1) {
                                        pp += r * h[(uk + 2) * n + j];
                                        h[(uk + 2) * n + j] -= pp * z;
                                    }
                                    h[(uk + 1) * n + j] -= pp * y;
                                    h[uk * n + j] -= pp * x;
                                }
                                const std::size_t mmin = static_cast<std::size_t>(std::min(nn, k + 3));
                                for (std::size_t i = static_cast<std::size_t>(l); i <= mmin; ++i) {
                                    double pp = x * h[i * n + uk] + y * h[i * n + (uk + 1)];
                                    if (k != nn - 1) {
                                        pp += z * h[i * n + (uk + 2)];
                                        h[i * n + (uk + 2)] -= pp * r;
                                    }
                                    h[i * n + (uk + 1)] -= pp * q;
                                    h[i * n + uk] -= pp;
                                }
                            }
                        }
                    }
                }
            }
        } while (l < nn - 1);
    }
    return roots;
}

// ---------------- LU / Solve / Det / Inv ----------------

#ifdef SLIMCV_AVX2
#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(push)
#pragma warning(disable: 4752)
#define LU_AVX2 __declspec(noinline)
#else
#define LU_AVX2 __attribute__((target("avx2"), noinline))
#endif

// Each lane updates a separate column. Keep the pivot order and separate
// multiply/subtract roundings of the scalar factorization and triangular solves.
LU_AVX2 void eliminate_rows_avx2(double* lu, std::size_t n, std::size_t k,
                                std::size_t first, std::size_t last) {
    const double* pivot = lu + k * n;
    for (std::size_t i = first; i < last; ++i) {
        double* row = lu + i * n;
        const double mult = row[k];
        const auto factor = _mm256_set1_pd(mult);
        std::size_t j = k + 1;
        for (; n - j >= 4; j += 4) {
            const auto product = _mm256_mul_pd(factor, _mm256_loadu_pd(pivot + j));
            _mm256_storeu_pd(row + j, _mm256_sub_pd(_mm256_loadu_pd(row + j), product));
        }
        for (; j < n; ++j) row[j] -= mult * pivot[j];
    }
}

// Hold a tile of right-hand sides in registers across the entire substitution.
LU_AVX2 std::size_t substitute_row_avx2(double* row, const double* coefficients, const double* x,
                                        std::size_t nrhs, std::size_t first, std::size_t last) {
    std::size_t j = 0;
    for (; nrhs - j >= 8; j += 8) {
        auto lo = _mm256_loadu_pd(row + j);
        auto hi = _mm256_loadu_pd(row + j + 4);
        for (std::size_t k = first; k < last; ++k) {
            const auto factor = _mm256_set1_pd(coefficients[k]);
            const double* known = x + k * nrhs + j;
            lo = _mm256_sub_pd(lo, _mm256_mul_pd(factor, _mm256_loadu_pd(known)));
            hi = _mm256_sub_pd(hi, _mm256_mul_pd(factor, _mm256_loadu_pd(known + 4)));
        }
        _mm256_storeu_pd(row + j, lo);
        _mm256_storeu_pd(row + j + 4, hi);
    }
    if (nrhs - j >= 4) {
        auto value = _mm256_loadu_pd(row + j);
        for (std::size_t k = first; k < last; ++k) {
            const auto factor = _mm256_set1_pd(coefficients[k]);
            value = _mm256_sub_pd(value, _mm256_mul_pd(factor, _mm256_loadu_pd(x + k * nrhs + j)));
        }
        _mm256_storeu_pd(row + j, value);
        j += 4;
    }
    return j;
}

#undef LU_AVX2
#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(pop)
#endif
#endif

bool factor_and_solve(double* lu, std::size_t n, const double* b, std::size_t nrhs, double* x) {
    auto piv = std::make_unique_for_overwrite<std::size_t[]>(n);
    if (!lu_factor(lu, n, lu, piv.get())) return false;
    return lu_solve(lu, piv.get(), n, b, nrhs, x);
}

}  // namespace

bool lu_factor(const double* a, std::size_t n, double* lu, std::size_t* piv, int* sign_out) {
    if (n == 0) {
        if (sign_out) *sign_out = 1;
        return true;
    }
    if (!a || !lu || !piv) return false;
    if (!all_finite(a, n * n)) return false;

    if (a != lu) std::copy_n(a, n * n, lu);
    int sign = 1;
#ifdef SLIMCV_AVX2
    const bool vectorized = n > 4 && has_avx2();
#endif

    for (std::size_t k = 0; k < n; ++k) {
        std::size_t p = k;
        double max_val = std::abs(lu[k * n + k]);
        for (std::size_t i = k + 1; i < n; ++i) {
            const double val = std::abs(lu[i * n + k]);
            if (val > max_val) {
                max_val = val;
                p = i;
            }
        }
        if (max_val == 0.0 || !std::isfinite(max_val)) {
            return false;
        }
        piv[k] = p;
        if (p != k) {
            double* row_k = lu + k * n;
            double* row_p = lu + p * n;
            for (std::size_t j = 0; j < n; ++j) std::swap(row_k[j], row_p[j]);
            sign = -sign;
        }
        const double inv_diag = 1.0 / lu[k * n + k];
        for (std::size_t i = k + 1; i < n; ++i) {
            lu[i * n + k] *= inv_diag;
        }
        const std::size_t rem = n - (k + 1);
        const double* row_k = lu + k * n;
        const auto workers = detail::active_workers(rem * rem);
        detail::partition(rem, workers, [=](std::size_t begin, std::size_t end, std::size_t) {
            const std::size_t first = k + 1 + begin, last = k + 1 + end;
#ifdef SLIMCV_AVX2
            if (vectorized && rem >= 4) {
                eliminate_rows_avx2(lu, n, k, first, last);
                return;
            }
#endif
            for (std::size_t i = first; i < last; ++i) {
                double* row_i = lu + i * n;
                const double mult = row_i[k];
                for (std::size_t j = k + 1; j < n; ++j) {
                    row_i[j] -= mult * row_k[j];
                }
            }
        });
    }
    if (sign_out) *sign_out = sign;
    return true;
}

bool lu_factor(std::span<const double> a, std::size_t n, std::span<double> lu, std::span<std::size_t> piv, int* sign_out) {
    if (a.size() < n * n || lu.size() < n * n || piv.size() < n) return false;
    return lu_factor(a.data(), n, lu.data(), piv.data(), sign_out);
}

bool lu(const double* a, std::size_t m, std::size_t n, double* p_mat, double* l_mat, double* u_mat) {
    const std::size_t k = std::min(m, n);
    if (m == 0 || n == 0) {
        if (m > 0 && p_mat) {
            std::fill_n(p_mat, m * m, 0.0);
            for (std::size_t i = 0; i < m; ++i) p_mat[i * m + i] = 1.0;
        }
        return true;
    }
    if (!a || !p_mat || !l_mat || !u_mat) return false;
    if (!all_finite(a, m * n)) return false;

    std::vector<double> w(a, a + m * n);
    std::vector<std::size_t> perm(m);
    std::iota(perm.begin(), perm.end(), 0);

    for (std::size_t col = 0; col < k; ++col) {
        std::size_t p = col;
        double max_val = std::abs(w[col * n + col]);
        for (std::size_t i = col + 1; i < m; ++i) {
            const double val = std::abs(w[i * n + col]);
            if (val > max_val) {
                max_val = val;
                p = i;
            }
        }
        if (p != col) {
            for (std::size_t j = 0; j < n; ++j) std::swap(w[col * n + j], w[p * n + j]);
            std::swap(perm[col], perm[p]);
        }
        const double diag = w[col * n + col];
        if (diag != 0.0) {
            const double inv_diag = 1.0 / diag;
            for (std::size_t i = col + 1; i < m; ++i) {
                const double mult = (w[i * n + col] *= inv_diag);
                for (std::size_t j = col + 1; j < n; ++j) {
                    w[i * n + j] -= mult * w[col * n + j];
                }
            }
        }
    }

    std::fill_n(p_mat, m * m, 0.0);
    for (std::size_t i = 0; i < m; ++i) {
        p_mat[perm[i] * m + i] = 1.0;
    }

    std::fill_n(l_mat, m * k, 0.0);
    for (std::size_t i = 0; i < m; ++i) {
        if (i < k) l_mat[i * k + i] = 1.0;
        for (std::size_t j = 0; j < std::min(i, k); ++j) {
            l_mat[i * k + j] = w[i * n + j];
        }
    }

    std::fill_n(u_mat, k * n, 0.0);
    for (std::size_t i = 0; i < k; ++i) {
        for (std::size_t j = i; j < n; ++j) {
            u_mat[i * n + j] = w[i * n + j];
        }
    }
    return true;
}

bool lu(std::span<const double> a, std::size_t m, std::size_t n, std::span<double> p_mat, std::span<double> l_mat, std::span<double> u_mat) {
    const std::size_t k = std::min(m, n);
    if (a.size() < m * n || p_mat.size() < m * m || l_mat.size() < m * k || u_mat.size() < k * n) return false;
    return lu(a.data(), m, n, p_mat.data(), l_mat.data(), u_mat.data());
}

bool lu(const float* a, std::size_t m, std::size_t n, float* p_mat, float* l_mat, float* u_mat) {
    const std::size_t k = std::min(m, n);
    std::vector<double> ad(a, a + m * n);
    std::vector<double> pd(m * m), ld(m * k), ud(k * n);
    if (!lu(ad.data(), m, n, pd.data(), ld.data(), ud.data())) return false;
    for (std::size_t i = 0; i < m * m; ++i) p_mat[i] = static_cast<float>(pd[i]);
    for (std::size_t i = 0; i < m * k; ++i) l_mat[i] = static_cast<float>(ld[i]);
    for (std::size_t i = 0; i < k * n; ++i) u_mat[i] = static_cast<float>(ud[i]);
    return true;
}

bool lu_solve(const double* lu, const std::size_t* piv, std::size_t n, const double* b, std::size_t nrhs, double* x) {
    if (n == 0 || nrhs == 0) return true;
    if (!lu || !piv || !b || !x) return false;
    if (!all_finite(b, n * nrhs)) return false;

    if (x != b) std::copy_n(b, n * nrhs, x);
    for (std::size_t k = 0; k < n; ++k) {
        const std::size_t p = piv[k];
        if (p >= n) return false;
        if (p != k) {
            for (std::size_t j = 0; j < nrhs; ++j) {
                std::swap(x[k * nrhs + j], x[p * nrhs + j]);
            }
        }
    }

#ifdef SLIMCV_AVX2
    const bool vectorized = nrhs >= 4 && has_avx2();
#endif
    const auto substitute = [&](std::size_t i, std::size_t first, std::size_t last) {
        double* row = x + i * nrhs;
        const double* coefficients = lu + i * n;
        std::size_t column = 0;
#ifdef SLIMCV_AVX2
        if (vectorized) {
            column = substitute_row_avx2(row, coefficients, x, nrhs, first, last);
            if (column == nrhs) return;
        }
#endif
        for (std::size_t k = first; k < last; ++k) {
            const double factor = coefficients[k];
            const double* known = x + k * nrhs;
            for (std::size_t j = column; j < nrhs; ++j) row[j] -= factor * known[j];
        }
    };

    // Forward substitution L * Y = P * B.
    for (std::size_t i = 1; i < n; ++i) substitute(i, 0, i);

    // Backward substitution U * X = Y.
    for (std::size_t ii = n; ii-- > 0;) {
        const double diag = lu[ii * n + ii];
        if (diag == 0.0 || !std::isfinite(diag)) return false;
        if (ii + 1 < n) substitute(ii, ii + 1, n);
        const double inv_diag = 1.0 / diag;
        for (std::size_t j = 0; j < nrhs; ++j) {
            x[ii * nrhs + j] *= inv_diag;
        }
    }
    return true;
}

bool lu_solve(std::span<const double> lu, std::span<const std::size_t> piv, std::size_t n, std::span<const double> b, std::size_t nrhs, std::span<double> x) {
    if (lu.size() < n * n || piv.size() < n || b.size() < n * nrhs || x.size() < n * nrhs) return false;
    return lu_solve(lu.data(), piv.data(), n, b.data(), nrhs, x.data());
}

bool solve(const double* a, std::size_t n, const double* b, std::size_t nrhs, double* x) {
    if (n == 0 || nrhs == 0) return true;
    if (!a || !b || !x) return false;
    std::vector<double> lu_buf(a, a + n * n);
    return factor_and_solve(lu_buf.data(), n, b, nrhs, x);
}

bool solve(std::span<const double> a, std::size_t n, std::span<const double> b, std::size_t nrhs, std::span<double> x) {
    if (a.size() < n * n || b.size() < n * nrhs || x.size() < n * nrhs) return false;
    return solve(a.data(), n, b.data(), nrhs, x.data());
}

bool solve(const float* a, std::size_t n, const float* b, std::size_t nrhs, float* x) {
    if (n == 0 || nrhs == 0) return true;
    if (!a || !b || !x) return false;
    std::vector<double> ad(a, a + n * n);
    std::vector<double> bd(b, b + n * nrhs);
    if (!factor_and_solve(ad.data(), n, bd.data(), nrhs, bd.data())) return false;
    for (std::size_t i = 0; i < n * nrhs; ++i) x[i] = static_cast<float>(bd[i]);
    return true;
}

bool det(const double* a, std::size_t n, double& out) {
    if (n == 0) {
        out = 1.0;
        return true;
    }
    if (!a || !all_finite(a, n * n)) return false;
    std::vector<double> lu_buf(n * n);
    std::vector<std::size_t> piv(n);
    int sign = 1;
    if (!lu_factor(a, n, lu_buf.data(), piv.data(), &sign)) {
        out = 0.0;
        return true;
    }
    double prod = static_cast<double>(sign);
    for (std::size_t i = 0; i < n; ++i) prod *= lu_buf[i * n + i];
    out = prod;
    return true;
}

bool det(std::span<const double> a, std::size_t n, double& out) {
    if (a.size() < n * n) return false;
    return det(a.data(), n, out);
}

double det(std::span<const double> a, std::size_t n) {
    double out = 0.0;
    if (!det(a, n, out)) return std::numeric_limits<double>::quiet_NaN();
    return out;
}

bool inv(const double* a, std::size_t n, double* a_inv) {
    if (n == 0) return true;
    if (!a || !a_inv) return false;
    std::vector<double> lu_buf(n * n);
    std::vector<std::size_t> piv(n);
    if (!lu_factor(a, n, lu_buf.data(), piv.data())) return false;
    std::vector<double> eye(n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) eye[i * n + i] = 1.0;
    return lu_solve(lu_buf.data(), piv.data(), n, eye.data(), n, a_inv);
}

bool inv(std::span<const double> a, std::size_t n, std::span<double> a_inv) {
    if (a.size() < n * n || a_inv.size() < n * n) return false;
    return inv(a.data(), n, a_inv.data());
}

bool inv(const float* a, std::size_t n, float* a_inv) {
    if (n == 0) return true;
    if (!a || !a_inv) return false;
    std::vector<double> ad(a, a + n * n);
    std::vector<double> invd(n * n);
    if (!inv(ad.data(), n, invd.data())) return false;
    for (std::size_t i = 0; i < n * n; ++i) a_inv[i] = static_cast<float>(invd[i]);
    return true;
}

// ---------------- Cholesky & LDLT ----------------

bool cholesky(const double* a, std::size_t n, double* factor, bool upper) {
    if (n == 0) return true;
    if (!a || !factor) return false;
    if (!all_finite(a, n * n)) return false;

    std::fill_n(factor, n * n, 0.0);
    if (!upper) {
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j <= i; ++j) {
                double sum = a[i * n + j];
                for (std::size_t k = 0; k < j; ++k) {
                    sum -= factor[i * n + k] * factor[j * n + k];
                }
                if (i == j) {
                    if (!(sum > 0.0) || !std::isfinite(sum)) return false;
                    factor[i * n + j] = std::sqrt(sum);
                } else {
                    factor[i * n + j] = sum / factor[j * n + j];
                }
            }
        }
    } else {
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = i; j < n; ++j) {
                double sum = a[i * n + j];
                for (std::size_t k = 0; k < i; ++k) {
                    sum -= factor[k * n + i] * factor[k * n + j];
                }
                if (i == j) {
                    if (!(sum > 0.0) || !std::isfinite(sum)) return false;
                    factor[i * n + j] = std::sqrt(sum);
                } else {
                    factor[i * n + j] = sum / factor[i * n + i];
                }
            }
        }
    }
    return true;
}

bool cholesky(std::span<const double> a, std::size_t n, std::span<double> factor, bool upper) {
    if (a.size() < n * n || factor.size() < n * n) return false;
    return cholesky(a.data(), n, factor.data(), upper);
}

bool cholesky(const float* a, std::size_t n, float* factor, bool upper) {
    if (n == 0) return true;
    if (!a || !factor) return false;
    std::vector<double> ad(a, a + n * n);
    std::vector<double> fd(n * n);
    if (!cholesky(ad.data(), n, fd.data(), upper)) return false;
    for (std::size_t i = 0; i < n * n; ++i) factor[i] = static_cast<float>(fd[i]);
    return true;
}

bool cholesky_solve(const double* l_mat, std::size_t n, const double* b, std::size_t nrhs, double* x) {
    if (n == 0 || nrhs == 0) return true;
    if (!l_mat || !b || !x) return false;
    if (!all_finite(b, n * nrhs)) return false;
    if (x != b) std::copy_n(b, n * nrhs, x);

    // Forward solve L * Y = B.
    for (std::size_t i = 0; i < n; ++i) {
        const double diag = l_mat[i * n + i];
        if (!(diag > 0.0) || !std::isfinite(diag)) return false;
        for (std::size_t k = 0; k < i; ++k) {
            const double lik = l_mat[i * n + k];
            for (std::size_t j = 0; j < nrhs; ++j) {
                x[i * nrhs + j] -= lik * x[k * nrhs + j];
            }
        }
        const double inv_diag = 1.0 / diag;
        for (std::size_t j = 0; j < nrhs; ++j) x[i * nrhs + j] *= inv_diag;
    }

    // Backward solve L^T * X = Y.
    for (std::size_t ii = n; ii-- > 0;) {
        const double diag = l_mat[ii * n + ii];
        for (std::size_t k = ii + 1; k < n; ++k) {
            const double lki = l_mat[k * n + ii];
            for (std::size_t j = 0; j < nrhs; ++j) {
                x[ii * nrhs + j] -= lki * x[k * nrhs + j];
            }
        }
        const double inv_diag = 1.0 / diag;
        for (std::size_t j = 0; j < nrhs; ++j) x[ii * nrhs + j] *= inv_diag;
    }
    return true;
}

bool cholesky_solve(std::span<const double> l_mat, std::size_t n, std::span<const double> b, std::size_t nrhs, std::span<double> x) {
    if (l_mat.size() < n * n || b.size() < n * nrhs || x.size() < n * nrhs) return false;
    return cholesky_solve(l_mat.data(), n, b.data(), nrhs, x.data());
}

bool ldlt(const double* a, std::size_t n, double* l_mat, double* d_mat, std::size_t* perm) {
    if (n == 0) return true;
    if (!a || !l_mat || !d_mat || !perm) return false;
    if (!all_finite(a, n * n)) return false;

    std::vector<double> w(n * n);
    for (std::size_t i = 0; i < n; ++i) {
        w[i * n + i] = a[i * n + i];
        for (std::size_t j = 0; j < i; ++j) {
            const double v = a[i * n + j];
            w[i * n + j] = v;
            w[j * n + i] = v;
        }
    }
    std::fill_n(l_mat, n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) l_mat[i * n + i] = 1.0;
    std::fill_n(d_mat, n * n, 0.0);
    std::iota(perm, perm + n, 0);

    const double alpha = (1.0 + std::sqrt(17.0)) / 8.0;
    std::size_t k = 0;
    while (k < n) {
        if (k == n - 1) {
            d_mat[k * n + k] = w[k * n + k];
            break;
        }
        const double wkk = std::abs(w[k * n + k]);
        std::size_t r = k + 1;
        double colmax = std::abs(w[r * n + k]);
        for (std::size_t i = k + 2; i < n; ++i) {
            const double v = std::abs(w[i * n + k]);
            if (v > colmax) {
                colmax = v;
                r = i;
            }
        }
        if (wkk == 0.0 && colmax == 0.0) {
            d_mat[k * n + k] = 0.0;
            ++k;
            continue;
        }

        std::size_t kstep = 1;
        std::size_t kp = k;
        if (wkk >= alpha * colmax) {
            kp = k;
        } else {
            double rowmax = 0.0;
            for (std::size_t j = k; j < n; ++j) {
                if (j != r) rowmax = std::max(rowmax, std::abs(w[r * n + j]));
            }
            if (wkk * rowmax >= alpha * colmax * colmax) {
                kp = k;
            } else if (std::abs(w[r * n + r]) >= alpha * rowmax) {
                kp = r;
            } else {
                kp = r;
                kstep = 2;
            }
        }

        const std::size_t kk = k + kstep - 1;
        if (kp != kk) {
            // Symmetric swap of rows/cols kk and kp in W.
            for (std::size_t j = 0; j < n; ++j) std::swap(w[kk * n + j], w[kp * n + j]);
            for (std::size_t i = 0; i < n; ++i) std::swap(w[i * n + kk], w[i * n + kp]);
            for (std::size_t j = 0; j < k; ++j) std::swap(l_mat[kk * n + j], l_mat[kp * n + j]);
            std::swap(perm[kk], perm[kp]);
        }

        if (kstep == 1) {
            const double d11 = w[k * n + k];
            d_mat[k * n + k] = d11;
            if (d11 != 0.0) {
                const double inv_d11 = 1.0 / d11;
                for (std::size_t i = k + 1; i < n; ++i) {
                    l_mat[i * n + k] = w[i * n + k] * inv_d11;
                }
                for (std::size_t i = k + 1; i < n; ++i) {
                    const double lik = l_mat[i * n + k];
                    for (std::size_t j = k + 1; j <= i; ++j) {
                        const double val = w[i * n + j] - lik * w[j * n + k];
                        w[i * n + j] = val;
                        w[j * n + i] = val;
                    }
                }
            }
            ++k;
        } else {
            const double d00 = w[k * n + k];
            const double d10 = w[(k + 1) * n + k];
            const double d11 = w[(k + 1) * n + (k + 1)];
            d_mat[k * n + k] = d00;
            d_mat[(k + 1) * n + k] = d10;
            d_mat[k * n + (k + 1)] = d10;
            d_mat[(k + 1) * n + (k + 1)] = d11;
            const double det2 = d00 * d11 - d10 * d10;
            if (det2 != 0.0) {
                const double inv_det2 = 1.0 / det2;
                for (std::size_t i = k + 2; i < n; ++i) {
                    const double wi0 = w[i * n + k];
                    const double wi1 = w[i * n + (k + 1)];
                    l_mat[i * n + k] = (d11 * wi0 - d10 * wi1) * inv_det2;
                    l_mat[i * n + (k + 1)] = (d00 * wi1 - d10 * wi0) * inv_det2;
                }
                for (std::size_t i = k + 2; i < n; ++i) {
                    const double li0 = l_mat[i * n + k];
                    const double li1 = l_mat[i * n + (k + 1)];
                    for (std::size_t j = k + 2; j <= i; ++j) {
                        const double val = w[i * n + j] - li0 * w[j * n + k] - li1 * w[j * n + (k + 1)];
                        w[i * n + j] = val;
                        w[j * n + i] = val;
                    }
                }
            }
            k += 2;
        }
    }
    return true;
}

bool ldlt(std::span<const double> a, std::size_t n, std::span<double> l_mat, std::span<double> d_mat, std::span<std::size_t> perm) {
    if (a.size() < n * n || l_mat.size() < n * n || d_mat.size() < n * n || perm.size() < n) return false;
    return ldlt(a.data(), n, l_mat.data(), d_mat.data(), perm.data());
}

bool ldlt_solve(const double* l_mat, const double* d_mat, const std::size_t* perm, std::size_t n,
                const double* b, std::size_t nrhs, double* x) {
    if (n == 0 || nrhs == 0) return true;
    if (!l_mat || !d_mat || !perm || !b || !x) return false;
    if (!all_finite(b, n * nrhs)) return false;

    std::vector<double> work(n * nrhs);
    for (std::size_t i = 0; i < n; ++i) {
        if (perm[i] >= n) return false;
        std::copy_n(b + perm[i] * nrhs, nrhs, work.data() + i * nrhs);
    }

    // Forward solve L * Y = P * B.
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t k = 0; k < i; ++k) {
            const double lik = l_mat[i * n + k];
            for (std::size_t j = 0; j < nrhs; ++j) {
                work[i * nrhs + j] -= lik * work[k * nrhs + j];
            }
        }
    }

    // Block-diagonal solve D * Z = Y.
    std::size_t k = 0;
    while (k < n) {
        const bool is_2x2 = (k + 1 < n) && (d_mat[(k + 1) * n + k] != 0.0 || d_mat[k * n + (k + 1)] != 0.0);
        if (is_2x2) {
            const double d00 = d_mat[k * n + k];
            const double d10 = d_mat[(k + 1) * n + k];
            const double d11 = d_mat[(k + 1) * n + (k + 1)];
            const double det2 = d00 * d11 - d10 * d10;
            if (det2 == 0.0 || !std::isfinite(det2)) return false;
            const double inv_det2 = 1.0 / det2;
            for (std::size_t j = 0; j < nrhs; ++j) {
                const double y0 = work[k * nrhs + j];
                const double y1 = work[(k + 1) * nrhs + j];
                work[k * nrhs + j] = (d11 * y0 - d10 * y1) * inv_det2;
                work[(k + 1) * nrhs + j] = (d00 * y1 - d10 * y0) * inv_det2;
            }
            k += 2;
        } else {
            const double dkk = d_mat[k * n + k];
            if (dkk == 0.0 || !std::isfinite(dkk)) return false;
            const double inv_d = 1.0 / dkk;
            for (std::size_t j = 0; j < nrhs; ++j) work[k * nrhs + j] *= inv_d;
            ++k;
        }
    }

    // Backward solve L^T * W = Z.
    for (std::size_t ii = n; ii-- > 0;) {
        for (std::size_t r = ii + 1; r < n; ++r) {
            const double lri = l_mat[r * n + ii];
            for (std::size_t j = 0; j < nrhs; ++j) {
                work[ii * nrhs + j] -= lri * work[r * nrhs + j];
            }
        }
    }

    for (std::size_t i = 0; i < n; ++i) {
        std::copy_n(work.data() + i * nrhs, nrhs, x + perm[i] * nrhs);
    }
    return true;
}

bool ldlt_solve(std::span<const double> l_mat, std::span<const double> d_mat, std::span<const std::size_t> perm,
                std::size_t n, std::span<const double> b, std::size_t nrhs, std::span<double> x) {
    if (l_mat.size() < n * n || d_mat.size() < n * n || perm.size() < n ||
        b.size() < n * nrhs || x.size() < n * nrhs) return false;
    return ldlt_solve(l_mat.data(), d_mat.data(), perm.data(), n, b.data(), nrhs, x.data());
}

// ---------------- QR & Least Squares ----------------

bool qr(const double* a, std::size_t m, std::size_t n, double* q_mat, double* r_mat, bool full) {
    const std::size_t k = std::min(m, n);
    const std::size_t q_cols = full ? m : k;
    const std::size_t r_rows = full ? m : k;
    if (m == 0 || n == 0) {
        if (m > 0 && full && q_mat) {
            std::fill_n(q_mat, m * m, 0.0);
            for (std::size_t i = 0; i < m; ++i) q_mat[i * m + i] = 1.0;
        }
        return true;
    }
    if (!a || !q_mat || !r_mat) return false;
    if (!all_finite(a, m * n)) return false;

    std::vector<double> w(a, a + m * n);
    std::vector<double> beta(k, 0.0);

    for (std::size_t j = 0; j < k; ++j) {
        const std::size_t len = m - j;
        const double bj = make_householder(w.data() + j * n + j, len, n);
        beta[j] = bj;
        if (bj == 0.0 || j + 1 >= n) continue;

        const std::size_t rem_cols = n - (j + 1);
        const auto workers = detail::active_workers(len * rem_cols);
        detail::partition(rem_cols, workers, [&](std::size_t begin, std::size_t end, std::size_t) {
            for (std::size_t offset = begin; offset < end; ++offset) {
                const std::size_t col = j + 1 + offset;
                double dot = w[j * n + col];
                for (std::size_t i = j + 1; i < m; ++i) {
                    dot += w[i * n + j] * w[i * n + col];
                }
                const double scale = bj * dot;
                w[j * n + col] -= scale;
                for (std::size_t i = j + 1; i < m; ++i) {
                    w[i * n + col] -= scale * w[i * n + j];
                }
            }
        });
    }

    // Accumulate Q backwards.
    std::fill_n(q_mat, m * q_cols, 0.0);
    for (std::size_t i = 0; i < std::min(m, q_cols); ++i) q_mat[i * q_cols + i] = 1.0;
    for (std::size_t jj = k; jj-- > 0;) {
        const double bj = beta[jj];
        if (bj == 0.0) continue;
        const std::size_t len = m - jj;
        const std::size_t rem_cols = q_cols - jj;
        const auto workers = detail::active_workers(len * rem_cols);
        detail::partition(rem_cols, workers, [&](std::size_t begin, std::size_t end, std::size_t) {
            for (std::size_t offset = begin; offset < end; ++offset) {
                const std::size_t col = jj + offset;
                double dot = q_mat[jj * q_cols + col];
                for (std::size_t i = jj + 1; i < m; ++i) {
                    dot += w[i * n + jj] * q_mat[i * q_cols + col];
                }
                const double scale = bj * dot;
                q_mat[jj * q_cols + col] -= scale;
                for (std::size_t i = jj + 1; i < m; ++i) {
                    q_mat[i * q_cols + col] -= scale * w[i * n + jj];
                }
            }
        });
    }

    std::fill_n(r_mat, r_rows * n, 0.0);
    for (std::size_t i = 0; i < k; ++i) {
        for (std::size_t j = i; j < n; ++j) {
            r_mat[i * n + j] = w[i * n + j];
        }
    }
    return true;
}

bool qr(std::span<const double> a, std::size_t m, std::size_t n, std::span<double> q_mat, std::span<double> r_mat, bool full) {
    const std::size_t k = std::min(m, n);
    const std::size_t q_cols = full ? m : k;
    const std::size_t r_rows = full ? m : k;
    if (a.size() < m * n || q_mat.size() < m * q_cols || r_mat.size() < r_rows * n) return false;
    return qr(a.data(), m, n, q_mat.data(), r_mat.data(), full);
}

bool qr(const float* a, std::size_t m, std::size_t n, float* q_mat, float* r_mat, bool full) {
    const std::size_t k = std::min(m, n);
    const std::size_t q_cols = full ? m : k;
    const std::size_t r_rows = full ? m : k;
    if (m == 0 || n == 0) {
        if (m > 0 && full && q_mat) {
            std::fill_n(q_mat, m * m, 0.0f);
            for (std::size_t i = 0; i < m; ++i) q_mat[i * m + i] = 1.0f;
        }
        return true;
    }
    if (!a || !q_mat || !r_mat) return false;
    std::vector<double> ad(a, a + m * n);
    std::vector<double> qd(m * q_cols), rd(r_rows * n);
    if (!qr(ad.data(), m, n, qd.data(), rd.data(), full)) return false;
    for (std::size_t i = 0; i < m * q_cols; ++i) q_mat[i] = static_cast<float>(qd[i]);
    for (std::size_t i = 0; i < r_rows * n; ++i) r_mat[i] = static_cast<float>(rd[i]);
    return true;
}

bool qr_solve(const double* a, std::size_t m, std::size_t n, const double* b, std::size_t nrhs, double* x) {
    if (m < n) return false;
    if (n == 0 || nrhs == 0) return true;
    if (!a || !b || !x) return false;
    if (!all_finite(b, m * nrhs)) return false;

    std::vector<double> q(m * n), r(n * n);
    if (!qr(a, m, n, q.data(), r.data(), false)) return false;

    double r_max = 0.0;
    for (std::size_t i = 0; i < n; ++i) r_max = std::max(r_max, std::abs(r[i * n + i]));
    const double tol = static_cast<double>(std::max(m, n)) * std::numeric_limits<double>::epsilon() * r_max;
    for (std::size_t i = 0; i < n; ++i) {
        if (std::abs(r[i * n + i]) <= tol || r[i * n + i] == 0.0) return false;
    }

    // Y = Q^T * B (n x nrhs) stored in x.
    std::fill_n(x, n * nrhs, 0.0);
    for (std::size_t p = 0; p < m; ++p) {
        for (std::size_t i = 0; i < n; ++i) {
            const double qpi = q[p * n + i];
            for (std::size_t j = 0; j < nrhs; ++j) {
                x[i * nrhs + j] += qpi * b[p * nrhs + j];
            }
        }
    }

    // Back-substitution R * X = Y.
    for (std::size_t ii = n; ii-- > 0;) {
        for (std::size_t k = ii + 1; k < n; ++k) {
            const double rik = r[ii * n + k];
            for (std::size_t j = 0; j < nrhs; ++j) {
                x[ii * nrhs + j] -= rik * x[k * nrhs + j];
            }
        }
        const double inv_diag = 1.0 / r[ii * n + ii];
        for (std::size_t j = 0; j < nrhs; ++j) x[ii * nrhs + j] *= inv_diag;
    }
    return true;
}

bool qr_solve(std::span<const double> a, std::size_t m, std::size_t n, std::span<const double> b, std::size_t nrhs, std::span<double> x) {
    if (a.size() < m * n || b.size() < m * nrhs || x.size() < n * nrhs) return false;
    return qr_solve(a.data(), m, n, b.data(), nrhs, x.data());
}

// ---------------- SVD / lstsq / pinv / nullspace ----------------

bool svd(const double* a, std::size_t m, std::size_t n, double* u_mat, double* s_vec, double* vt_mat, bool full_matrices) {
    const std::size_t k = std::min(m, n);
    const std::size_t u_cols = full_matrices ? m : k;
    const std::size_t vt_rows = full_matrices ? n : k;
    if (m == 0 || n == 0) {
        if (full_matrices) {
            if (m > 0 && u_mat) {
                std::fill_n(u_mat, m * m, 0.0);
                for (std::size_t i = 0; i < m; ++i) u_mat[i * m + i] = 1.0;
            }
            if (n > 0 && vt_mat) {
                std::fill_n(vt_mat, n * n, 0.0);
                for (std::size_t i = 0; i < n; ++i) vt_mat[i * n + i] = 1.0;
            }
        }
        return true;
    }
    if (!a || !u_mat || !s_vec || !vt_mat) return false;
    if (!all_finite(a, m * n)) return false;

    if (m < n) {
        // Compute SVD of A^T (n x m) = U_t * diag(S) * Vt_t, then U = Vt_t^T, Vt = U_t^T.
        std::vector<double> at(n * m);
        for (std::size_t i = 0; i < m; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
                at[j * m + i] = a[i * n + j];
            }
        }
        std::vector<double> ut(n * vt_rows);
        std::vector<double> vtt(u_cols * m);
        if (!svd(at.data(), n, m, ut.data(), s_vec, vtt.data(), full_matrices)) return false;
        for (std::size_t i = 0; i < m; ++i) {
            for (std::size_t j = 0; j < u_cols; ++j) {
                u_mat[i * u_cols + j] = vtt[j * m + i];
            }
        }
        for (std::size_t i = 0; i < vt_rows; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
                vt_mat[i * n + j] = ut[j * vt_rows + i];
            }
        }
        return true;
    }

    // Here m >= n, k = n.
    if (m > 2 * n) {
        // Chan's R-SVD: A = Q * R, then SVD(R) = U_r * S * Vt, U[:, 0..n-1] = Q[:, 0..n-1] * U_r.
        std::vector<double> q(m * u_cols);
        std::vector<double> r_full(u_cols * n);
        if (!qr(a, m, n, q.data(), r_full.data(), full_matrices)) return false;
        std::vector<double> r_sq(n * n);
        for (std::size_t i = 0; i < n; ++i) {
            std::copy_n(r_full.data() + i * n, n, r_sq.data() + i * n);
        }
        std::vector<double> ur(n * n);
        if (!bidiagonal_svd_core(r_sq, n, n, ur.data(), n, s_vec, vt_mat)) return false;
        if (full_matrices) {
            std::copy_n(q.data(), m * u_cols, u_mat);
        }
        // Compute U[:, 0..n-1] = Q[:, 0..n-1] * U_r.
        const auto workers = detail::active_workers(m * n * n);
        detail::partition(m, workers, [&](std::size_t row_begin, std::size_t row_end, std::size_t) {
            for (std::size_t i = row_begin; i < row_end; ++i) {
                const double* qrow = q.data() + i * u_cols;
                double* urow = u_mat + i * u_cols;
                for (std::size_t j = 0; j < n; ++j) urow[j] = 0.0;
                for (std::size_t p = 0; p < n; ++p) {
                    const double qip = qrow[p];
                    const double* ur_row = ur.data() + p * n;
                    for (std::size_t j = 0; j < n; ++j) {
                        urow[j] += qip * ur_row[j];
                    }
                }
            }
        });
        return true;
    }

    std::vector<double> work(a, a + m * n);
    return bidiagonal_svd_core(work, m, n, u_mat, u_cols, s_vec, vt_mat);
}

bool svd(std::span<const double> a, std::size_t m, std::size_t n, std::span<double> u_mat, std::span<double> s_vec, std::span<double> vt_mat, bool full_matrices) {
    const std::size_t k = std::min(m, n);
    const std::size_t u_cols = full_matrices ? m : k;
    const std::size_t vt_rows = full_matrices ? n : k;
    if (a.size() < m * n || u_mat.size() < m * u_cols || s_vec.size() < k || vt_mat.size() < vt_rows * n) return false;
    return svd(a.data(), m, n, u_mat.data(), s_vec.data(), vt_mat.data(), full_matrices);
}

bool svd(const float* a, std::size_t m, std::size_t n, float* u_mat, float* s_vec, float* vt_mat, bool full_matrices) {
    const std::size_t k = std::min(m, n);
    const std::size_t u_cols = full_matrices ? m : k;
    const std::size_t vt_rows = full_matrices ? n : k;
    if (m == 0 || n == 0) {
        if (full_matrices) {
            if (m > 0 && u_mat) {
                std::fill_n(u_mat, m * m, 0.0f);
                for (std::size_t i = 0; i < m; ++i) u_mat[i * m + i] = 1.0f;
            }
            if (n > 0 && vt_mat) {
                std::fill_n(vt_mat, n * n, 0.0f);
                for (std::size_t i = 0; i < n; ++i) vt_mat[i * n + i] = 1.0f;
            }
        }
        return true;
    }
    if (!a || !u_mat || !s_vec || !vt_mat) return false;
    std::vector<double> ad(a, a + m * n);
    std::vector<double> ud(m * u_cols), sd(k), vtd(vt_rows * n);
    if (!svd(ad.data(), m, n, ud.data(), sd.data(), vtd.data(), full_matrices)) return false;
    for (std::size_t i = 0; i < m * u_cols; ++i) u_mat[i] = static_cast<float>(ud[i]);
    for (std::size_t i = 0; i < k; ++i) s_vec[i] = static_cast<float>(sd[i]);
    for (std::size_t i = 0; i < vt_rows * n; ++i) vt_mat[i] = static_cast<float>(vtd[i]);
    return true;
}

bool lstsq(const double* a, std::size_t m, std::size_t n, const double* b, std::size_t nrhs,
           double* x, double rcond, std::size_t* rank_out, double* s_out) {
    const std::size_t k = std::min(m, n);
    if (k == 0 || nrhs == 0) {
        if (x && n > 0 && nrhs > 0) std::fill_n(x, n * nrhs, 0.0);
        if (rank_out) *rank_out = 0;
        return true;
    }
    if (!a || !b || !x) return false;
    if (!all_finite(a, m * n) || !all_finite(b, m * nrhs)) return false;

    std::vector<double> u(m * k), s(k), vt(k * n);
    if (!svd(a, m, n, u.data(), s.data(), vt.data(), false)) return false;
    if (s_out) std::copy_n(s.data(), k, s_out);

    const double effective_rcond = (rcond < 0.0)
        ? static_cast<double>(std::max(m, n)) * std::numeric_limits<double>::epsilon()
        : rcond;
    const double cutoff = effective_rcond * s[0];

    std::size_t rank = 0;
    for (std::size_t i = 0; i < k; ++i) {
        if (s[i] > cutoff && s[i] > 0.0) ++rank;
    }
    if (rank_out) *rank_out = rank;

    // Y = diag(s_inv) * U^T * B (k x nrhs).
    std::vector<double> y(k * nrhs, 0.0);
    for (std::size_t p = 0; p < m; ++p) {
        for (std::size_t i = 0; i < rank; ++i) {
            const double upi = u[p * k + i];
            for (std::size_t j = 0; j < nrhs; ++j) {
                y[i * nrhs + j] += upi * b[p * nrhs + j];
            }
        }
    }
    for (std::size_t i = 0; i < rank; ++i) {
        const double inv_s = 1.0 / s[i];
        for (std::size_t j = 0; j < nrhs; ++j) y[i * nrhs + j] *= inv_s;
    }

    // X = V * Y = Vt^T * Y (n x nrhs).
    std::fill_n(x, n * nrhs, 0.0);
    for (std::size_t i = 0; i < rank; ++i) {
        const double* vt_row = vt.data() + i * n;
        const double* y_row = y.data() + i * nrhs;
        for (std::size_t r = 0; r < n; ++r) {
            const double vri = vt_row[r];
            for (std::size_t j = 0; j < nrhs; ++j) {
                x[r * nrhs + j] += vri * y_row[j];
            }
        }
    }
    return true;
}

bool lstsq(std::span<const double> a, std::size_t m, std::size_t n, std::span<const double> b, std::size_t nrhs,
           std::span<double> x, double rcond, std::size_t* rank_out, std::span<double> s_out) {
    const std::size_t k = std::min(m, n);
    if (a.size() < m * n || b.size() < m * nrhs || x.size() < n * nrhs) return false;
    if (!s_out.empty() && s_out.size() < k) return false;
    return lstsq(a.data(), m, n, b.data(), nrhs, x.data(), rcond, rank_out, s_out.empty() ? nullptr : s_out.data());
}

bool lstsq(const float* a, std::size_t m, std::size_t n, const float* b, std::size_t nrhs,
           float* x, float rcond, std::size_t* rank_out, float* s_out) {
    const std::size_t k = std::min(m, n);
    if (k == 0 || nrhs == 0) {
        if (x && n > 0 && nrhs > 0) std::fill_n(x, n * nrhs, 0.0f);
        if (rank_out) *rank_out = 0;
        return true;
    }
    if (!a || !b || !x) return false;
    std::vector<double> ad(a, a + m * n);
    std::vector<double> bd(b, b + m * nrhs);
    std::vector<double> xd(n * nrhs);
    std::vector<double> sd(s_out ? k : 0);
    const double rc = (rcond < 0.0f)
        ? static_cast<double>(std::max(m, n)) * static_cast<double>(std::numeric_limits<float>::epsilon())
        : static_cast<double>(rcond);
    if (!lstsq(ad.data(), m, n, bd.data(), nrhs, xd.data(), rc, rank_out, s_out ? sd.data() : nullptr)) return false;
    for (std::size_t i = 0; i < n * nrhs; ++i) x[i] = static_cast<float>(xd[i]);
    if (s_out) {
        for (std::size_t i = 0; i < k; ++i) s_out[i] = static_cast<float>(sd[i]);
    }
    return true;
}

bool pinv(const double* a, std::size_t m, std::size_t n, double* a_pinv, double rcond) {
    const std::size_t k = std::min(m, n);
    if (m == 0 || n == 0) return true;
    if (!a || !a_pinv) return false;
    if (!all_finite(a, m * n)) return false;

    std::vector<double> u(m * k), s(k), vt(k * n);
    if (!svd(a, m, n, u.data(), s.data(), vt.data(), false)) return false;

    const double effective_rcond = (rcond < 0.0)
        ? static_cast<double>(std::max(m, n)) * std::numeric_limits<double>::epsilon()
        : rcond;
    const double cutoff = effective_rcond * s[0];

    std::fill_n(a_pinv, n * m, 0.0);
    for (std::size_t p = 0; p < k; ++p) {
        if (s[p] <= cutoff || s[p] == 0.0) continue;
        const double inv_s = 1.0 / s[p];
        const double* vt_row = vt.data() + p * n;
        for (std::size_t i = 0; i < n; ++i) {
            const double vs = vt_row[i] * inv_s;
            double* out_row = a_pinv + i * m;
            for (std::size_t j = 0; j < m; ++j) {
                out_row[j] += vs * u[j * k + p];
            }
        }
    }
    return true;
}

bool pinv(std::span<const double> a, std::size_t m, std::size_t n, std::span<double> a_pinv, double rcond) {
    if (a.size() < m * n || a_pinv.size() < n * m) return false;
    return pinv(a.data(), m, n, a_pinv.data(), rcond);
}

bool pinv(const float* a, std::size_t m, std::size_t n, float* a_pinv, float rcond) {
    if (m == 0 || n == 0) return true;
    if (!a || !a_pinv) return false;
    std::vector<double> ad(a, a + m * n);
    std::vector<double> pd(n * m);
    const double rc = (rcond < 0.0f)
        ? static_cast<double>(std::max(m, n)) * static_cast<double>(std::numeric_limits<float>::epsilon())
        : static_cast<double>(rcond);
    if (!pinv(ad.data(), m, n, pd.data(), rc)) return false;
    for (std::size_t i = 0; i < n * m; ++i) a_pinv[i] = static_cast<float>(pd[i]);
    return true;
}

bool nullspace(const double* a, std::size_t m, std::size_t n, std::vector<double>& basis_out, std::size_t& nullity_out, double rcond) {
    if (n == 0) {
        basis_out.clear();
        nullity_out = 0;
        return true;
    }
    if (m == 0) {
        nullity_out = n;
        basis_out.assign(n * n, 0.0);
        for (std::size_t i = 0; i < n; ++i) basis_out[i * n + i] = 1.0;
        return true;
    }
    if (!a) return false;
    if (!all_finite(a, m * n)) return false;

    const std::size_t k = std::min(m, n);
    std::vector<double> u(m * k), s(k), vt(n * n);
    // Need full Vt (n x n) when n > m or to extract trailing null rows.
    std::vector<double> u_full(m * m);
    if (!svd(a, m, n, u_full.data(), s.data(), vt.data(), true)) return false;

    const double effective_rcond = (rcond < 0.0)
        ? static_cast<double>(std::max(m, n)) * std::numeric_limits<double>::epsilon()
        : rcond;
    const double cutoff = effective_rcond * s[0];
    std::size_t rank = 0;
    for (std::size_t i = 0; i < k; ++i) {
        if (s[i] > cutoff && s[i] > 0.0) ++rank;
    }
    nullity_out = n - rank;
    basis_out.resize(n * nullity_out);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < nullity_out; ++j) {
            basis_out[i * nullity_out + j] = vt[(rank + j) * n + i];
        }
    }
    return true;
}

bool nullspace(std::span<const double> a, std::size_t m, std::size_t n, std::vector<double>& basis_out, std::size_t& nullity_out, double rcond) {
    if (a.size() < m * n) return false;
    return nullspace(a.data(), m, n, basis_out, nullity_out, rcond);
}

// ---------------- Symmetric Eigendecomposition (eigh) ----------------

bool eigh(const double* a, std::size_t n, double* w_vec, double* v_mat, bool lower) {
    if (n == 0) return true;
    if (!a || !w_vec || !v_mat) return false;
    if (!all_finite(a, n * n)) return false;

    // Copy selected triangle into symmetric buffer Z (stored in v_mat).
    for (std::size_t i = 0; i < n; ++i) {
        v_mat[i * n + i] = a[i * n + i];
        for (std::size_t j = 0; j < i; ++j) {
            const double val = lower ? a[i * n + j] : a[j * n + i];
            v_mat[i * n + j] = val;
            v_mat[j * n + i] = val;
        }
    }

    if (n == 1) {
        w_vec[0] = v_mat[0];
        v_mat[0] = 1.0;
        return true;
    }

    std::vector<double> d(n, 0.0), e(n, 0.0);

    // 1. Householder tridiagonalization (tred2).
    for (std::size_t i = n - 1; i >= 1; --i) {
        const std::size_t l = i - 1;
        double h = 0.0;
        double scale = 0.0;
        if (l > 0) {
            for (std::size_t k = 0; k <= l; ++k) scale += std::abs(v_mat[i * n + k]);
            if (scale == 0.0) {
                e[i] = v_mat[i * n + l];
            } else {
                const double inv_scale = 1.0 / scale;
                for (std::size_t k = 0; k <= l; ++k) {
                    const double vk = (v_mat[i * n + k] *= inv_scale);
                    h += vk * vk;
                }
                const double f = v_mat[i * n + l];
                const double g = (f >= 0.0) ? -std::sqrt(h) : std::sqrt(h);
                e[i] = scale * g;
                h -= f * g;
                v_mat[i * n + l] = f - g;
                double ff = 0.0;
                for (std::size_t j = 0; j <= l; ++j) {
                    v_mat[j * n + i] = v_mat[i * n + j] / h;
                    double gg = 0.0;
                    for (std::size_t k = 0; k <= j; ++k) gg += v_mat[j * n + k] * v_mat[i * n + k];
                    for (std::size_t k = j + 1; k <= l; ++k) gg += v_mat[k * n + j] * v_mat[i * n + k];
                    e[j] = gg / h;
                    ff += e[j] * v_mat[i * n + j];
                }
                const double hh = ff / (h + h);
                for (std::size_t j = 0; j <= l; ++j) {
                    const double fval = v_mat[i * n + j];
                    const double gval = e[j] - hh * fval;
                    e[j] = gval;
                    for (std::size_t k = 0; k <= j; ++k) {
                        v_mat[j * n + k] -= (fval * e[k] + gval * v_mat[i * n + k]);
                    }
                }
            }
        } else {
            e[i] = v_mat[i * n + l];
        }
        d[i] = h;
    }
    d[0] = 0.0;
    e[0] = 0.0;

    // Accumulate orthogonal matrix Q in v_mat.
    for (std::size_t i = 0; i < n; ++i) {
        if (d[i] != 0.0) {
            for (std::size_t j = 0; j < i; ++j) {
                double g = 0.0;
                for (std::size_t k = 0; k < i; ++k) g += v_mat[i * n + k] * v_mat[k * n + j];
                for (std::size_t k = 0; k < i; ++k) v_mat[k * n + j] -= g * v_mat[k * n + i];
            }
        }
        d[i] = v_mat[i * n + i];
        v_mat[i * n + i] = 1.0;
        for (std::size_t j = 0; j < i; ++j) {
            v_mat[j * n + i] = 0.0;
            v_mat[i * n + j] = 0.0;
        }
    }

    // 2. Implicit QL with Wilkinson shift (tqli).
    for (std::size_t i = 1; i < n; ++i) e[i - 1] = e[i];
    e[n - 1] = 0.0;
    const double eps = std::numeric_limits<double>::epsilon();

    for (std::size_t l = 0; l < n; ++l) {
        std::size_t iter = 0;
        while (true) {
            std::size_t m = l;
            for (; m < n - 1; ++m) {
                const double dd = std::abs(d[m]) + std::abs(d[m + 1]);
                if (std::abs(e[m]) <= eps * dd) break;
            }
            if (m == l) break;
            if (iter++ >= 60 * n) break;

            double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            double r = std::hypot(g, 1.0);
            g = d[m] - d[l] + e[l] / (g + std::copysign(r, g));
            double s = 1.0, c = 1.0, p = 0.0;
            bool split = false;
            for (std::size_t i = m; i-- > l;) {
                const double f = s * e[i];
                const double b = c * e[i];
                r = std::hypot(f, g);
                e[i + 1] = r;
                if (r == 0.0) {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    split = true;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
                for (std::size_t k = 0; k < n; ++k) {
                    const double vk0 = v_mat[k * n + i];
                    const double vk1 = v_mat[k * n + (i + 1)];
                    v_mat[k * n + (i + 1)] = s * vk0 + c * vk1;
                    v_mat[k * n + i] = c * vk0 - s * vk1;
                }
            }
            if (split) continue;
            d[l] -= p;
            e[l] = g;
            e[m] = 0.0;
        }
    }

    // 3. Sort eigenvalues ascending and permute eigenvector columns.
    std::vector<std::size_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](std::size_t lhs, std::size_t rhs) {
        return d[lhs] < d[rhs];
    });
    for (std::size_t i = 0; i < n; ++i) w_vec[i] = d[order[i]];
    std::vector<double> v_sorted(n * n);
    for (std::size_t row = 0; row < n; ++row) {
        for (std::size_t col = 0; col < n; ++col) {
            v_sorted[row * n + col] = v_mat[row * n + order[col]];
        }
    }
    std::copy_n(v_sorted.data(), n * n, v_mat);
    return true;
}

bool eigh(std::span<const double> a, std::size_t n, std::span<double> w_vec, std::span<double> v_mat, bool lower) {
    if (a.size() < n * n || w_vec.size() < n || v_mat.size() < n * n) return false;
    return eigh(a.data(), n, w_vec.data(), v_mat.data(), lower);
}

bool eigh(const float* a, std::size_t n, float* w_vec, float* v_mat, bool lower) {
    if (n == 0) return true;
    if (!a || !w_vec || !v_mat) return false;
    std::vector<double> ad(a, a + n * n);
    std::vector<double> wd(n), vd(n * n);
    if (!eigh(ad.data(), n, wd.data(), vd.data(), lower)) return false;
    for (std::size_t i = 0; i < n; ++i) w_vec[i] = static_cast<float>(wd[i]);
    for (std::size_t i = 0; i < n * n; ++i) v_mat[i] = static_cast<float>(vd[i]);
    return true;
}

// ---------------- Polynomial Roots ----------------

std::vector<std::complex<double>> poly_roots(std::span<const double> coeffs) {
    std::size_t start = 0;
    while (start < coeffs.size() && coeffs[start] == 0.0) ++start;
    if (start + 1 >= coeffs.size()) return {};

    std::size_t end = coeffs.size();
    std::size_t zero_roots = 0;
    while (end > start + 1 && coeffs[end - 1] == 0.0) {
        ++zero_roots;
        --end;
    }

    std::vector<std::complex<double>> roots(zero_roots, std::complex<double>(0.0, 0.0));
    const std::size_t d = end - start - 1;
    if (d == 0) return roots;

    const double c0 = coeffs[start];
    if (d == 1) {
        roots.emplace_back(-coeffs[start + 1] / c0, 0.0);
        return roots;
    }
    if (d == 2) {
        const double b = coeffs[start + 1] / c0;
        const double c = coeffs[start + 2] / c0;
        const double disc = b * b - 4.0 * c;
        if (disc >= 0.0) {
            const double sq = std::sqrt(disc);
            const double q = -0.5 * (b + std::copysign(sq, b));
            if (q != 0.0) {
                roots.emplace_back(q, 0.0);
                roots.emplace_back(c / q, 0.0);
            } else {
                roots.emplace_back(0.0, 0.0);
                roots.emplace_back(0.0, 0.0);
            }
        } else {
            const double im = 0.5 * std::sqrt(-disc);
            roots.emplace_back(-0.5 * b, im);
            roots.emplace_back(-0.5 * b, -im);
        }
        return roots;
    }

    std::vector<double> comp(d * d, 0.0);
    for (std::size_t j = 0; j < d; ++j) {
        comp[j] = -coeffs[start + 1 + j] / c0;
    }
    for (std::size_t i = 1; i < d; ++i) {
        comp[i * d + (i - 1)] = 1.0;
    }

    balance_matrix(comp, d);
    auto eig = hessenberg_qr_eigenvalues(comp, d);
    roots.insert(roots.end(), eig.begin(), eig.end());
    return roots;
}

}  // namespace slimcv::linalg
