#include "slimcv/fast_filters.hpp"
#include "slimcv/gpu_dispatch.hpp"
#include "slimcv/gpu_heavy_kernels.hpp"

#include "checked_math.hpp"
#include "execution.hpp"
#include "slimcv/runtime.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

namespace slimcv {
namespace {

// =============================================================================
// Shared validation & helpers
// =============================================================================

inline bool is_supported_iir_type(PixelType pt) noexcept {
    return pt == PixelType::uint8 || pt == PixelType::float32 || pt == PixelType::float64;
}

inline std::size_t reflect_index(std::ptrdiff_t idx, std::size_t n) noexcept {
    if (n <= 1) return 0;
    const auto sn = static_cast<std::ptrdiff_t>(n);
    while (idx < 0 || idx >= sn) {
        idx = (idx < 0) ? (-idx - 1) : (2 * sn - idx - 1);
    }
    return static_cast<std::size_t>(idx);
}

inline std::size_t nearest_index(std::ptrdiff_t idx, std::size_t n) noexcept {
    if (n <= 1) return 0;
    if (idx < 0) return 0;
    const auto sn = static_cast<std::ptrdiff_t>(n);
    if (idx >= sn) return n - 1;
    return static_cast<std::size_t>(idx);
}

// Solve dense 9x9 linear system via Gaussian elimination with partial pivoting.
inline bool solve_9x9(double A[9][9], double b[9], double x[9]) noexcept {
    for (int col = 0; col < 9; ++col) {
        int piv = col;
        double best = std::abs(A[col][col]);
        for (int row = col + 1; row < 9; ++row) {
            const double val = std::abs(A[row][col]);
            if (val > best) {
                best = val;
                piv = row;
            }
        }
        if (best <= 1e-30) return false;
        if (piv != col) {
            for (int c = col; c < 9; ++c) std::swap(A[col][c], A[piv][c]);
            std::swap(b[col], b[piv]);
        }
        const double inv = 1.0 / A[col][col];
        for (int row = col + 1; row < 9; ++row) {
            const double factor = A[row][col] * inv;
            if (factor == 0.0) continue;
            for (int c = col; c < 9; ++c) A[row][c] -= factor * A[col][c];
            b[row] -= factor * b[col];
        }
    }
    for (int row = 8; row >= 0; --row) {
        double sum = b[row];
        for (int c = row + 1; c < 9; ++c) sum -= A[row][c] * x[c];
        x[row] = sum / A[row][row];
    }
    return true;
}

// =============================================================================
// 1. Recursive O(1) IIR Gaussian (YVV + Triggs-Sdika, and Deriche 4th-order)
// =============================================================================

struct YvvPlan {
    double a1 = 0.0;
    double a2 = 0.0;
    double a3 = 0.0;
    double B = 1.0;
    double M[3][3]{};
};

inline YvvPlan make_yvv_plan(double sigma) {
    // Van Vliet, Young, Verbeek (1998) 3rd-order poles with Newton variance matching.
    const std::complex<double> d0(1.41650, 1.00829);
    const double d2 = 1.86543;
    const std::complex<double> l0 = std::log(d0);
    const double l2 = std::log(d2);
    const double target_var = sigma * sigma;

    double u = 2.0 / sigma;
    for (int iter = 0; iter < 14; ++iter) {
        const std::complex<double> p0 = std::exp(-u * l0);
        const double p2 = std::exp(-u * l2);
        const std::complex<double> om0 = 1.0 - p0;
        const double om2 = 1.0 - p2;
        const double var =
            2.0 * (2.0 * p0 / (om0 * om0)).real() + (2.0 * p2 / (om2 * om2));
        const double dvar =
            2.0 * (-l0 * p0 * 2.0 * (1.0 + p0) / (om0 * om0 * om0)).real() +
            (-l2 * p2 * 2.0 * (1.0 + p2) / (om2 * om2 * om2));
        if (std::abs(dvar) <= 1e-30) break;
        const double step = (var - target_var) / dvar;
        u -= step;
        if (u <= 1e-12) u = 1e-12;
        if (std::abs(step) <= 1e-13 * u) break;
    }

    const std::complex<double> p0 = std::exp(-u * l0);
    const std::complex<double> p1 = std::conj(p0);
    const double p2 = std::exp(-u * l2);

    YvvPlan plan;
    plan.a1 = (p0 + p1 + p2).real();
    plan.a2 = -(p0 * p1 + p0 * p2 + p1 * p2).real();
    plan.a3 = (p0 * p1 * p2).real();
    plan.B = 1.0 - (plan.a1 + plan.a2 + plan.a3);

    // Solve Triggs-Sdika (2006) exact 3x3 endpoint matrix M:
    // z_{N-1} = M * s_{N-1} where A = [[a1, a2, a3], [1, 0, 0], [0, 1, 0]].
    const double A_shift[3][3] = {
        {plan.a1, plan.a2, plan.a3},
        {1.0, 0.0, 0.0},
        {0.0, 1.0, 0.0}
    };
    const double a[3] = {plan.a1, plan.a2, plan.a3};
    double K[9][9]{};
    double rhs[9]{};
    for (int c = 0; c < 3; ++c) {
        K[c][c] = 1.0;
        for (int k = 0; k < 3; ++k) {
            for (int j = 0; j < 3; ++j) {
                K[c][k * 3 + j] -= a[k] * A_shift[j][c];
            }
        }
        rhs[c] = (c == 0) ? plan.B : 0.0;

        K[3 + c][3 + c] = 1.0;
        for (int j = 0; j < 3; ++j) {
            K[3 + c][j] -= A_shift[j][c];
        }

        K[6 + c][6 + c] = 1.0;
        for (int j = 0; j < 3; ++j) {
            K[6 + c][3 + j] -= A_shift[j][c];
        }
    }
    double m_flat[9]{};
    if (solve_9x9(K, rhs, m_flat)) {
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                plan.M[r][c] = m_flat[r * 3 + c];
            }
        }
    }
    return plan;
}

struct DerichePlan {
    double np[4]{};
    double nm[4]{};
    double d[4]{};
    double alpha_p = 0.0;
    double alpha_m = 0.0;
};

inline DerichePlan make_deriche_plan(double sigma, int order) {
    // Deriche (1993) INRIA RR-1893 4th-order parameters for orders 0, 1, 2.
    double a0 = 0.0, a1 = 0.0, b0 = 0.0, b1 = 0.0;
    double c0 = 0.0, c1 = 0.0, w0 = 0.0, w1 = 0.0;
    if (order == 0) {
        a0 = 1.67972887;  a1 = -0.68027793;
        b0 = 3.73481235;  b1 = -0.25982563;
        c0 = 1.78318857;  c1 = 1.72282756;
        w0 = 0.63181109;  w1 = 1.99692697;
    } else if (order == 1) {
        a0 = -0.648309;   a1 = 0.648309; // a0 + a1 == 0 enforces zero DC response
        b0 = -4.5306604;  b1 = 0.95572811;
        c0 = 1.52675766;  c1 = 1.51596946;
        w0 = 0.67190552;  w1 = 2.07189494;
    } else {
        a0 = -1.3312201;  a1 = 0.32245037;
        b0 = 3.66069205;  b1 = -1.73828325;
        c0 = 1.24021692;  c1 = 1.31380414;
        w0 = 0.7479886;   w1 = 2.1656031;
    }

    const double c0s = c0 / sigma, c1s = c1 / sigma;
    const double w0s = w0 / sigma, w1s = w1 / sigma;
    const double e0 = std::exp(-c0s), e1 = std::exp(-c1s);
    const double e02 = std::exp(-2.0 * c0s), e12 = std::exp(-2.0 * c1s);
    const double cw0 = std::cos(w0s), sw0 = std::sin(w0s);
    const double cw1 = std::cos(w1s), sw1 = std::sin(w1s);

    const double D0[3] = {1.0, -2.0 * e0 * cw0, e02};
    const double D1[3] = {1.0, -2.0 * e1 * cw1, e12};
    const double N0[2] = {a0, (b0 * sw0 - a0 * cw0) * e0};
    const double N1[2] = {a1, (b1 * sw1 - a1 * cw1) * e1};

    double D[5]{};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) D[i + j] += D0[i] * D1[j];
    }
    double Np[4]{};
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 3; ++j) {
            Np[i + j] += N0[i] * D1[j] + N1[i] * D0[j];
        }
    }
    const double sign = (order == 1) ? -1.0 : 1.0;
    double Nm[5]{};
    auto build_nm = [&]() {
        for (int i = 0; i < 5; ++i) {
            const double npv = (i < 4) ? Np[i] : 0.0;
            Nm[i] = sign * (npv - Np[0] * D[i]);
        }
    };
    build_nm();

    double sumD = 0.0;
    for (int i = 0; i < 5; ++i) sumD += D[i];

    if (order == 2) {
        // Enforce exact zero DC response so constants produce 0.0.
        double sumNp = 0.0;
        for (int i = 0; i < 4; ++i) sumNp += Np[i];
        const double dc = 2.0 * sumNp - Np[0] * sumD;
        if (std::abs(sumD - 2.0) > 1e-12) {
            Np[0] += dc / (sumD - 2.0);
            build_nm();
        }
    }

    double norm = 1.0;
    if (order == 0) {
        double sumN = 0.0;
        for (int i = 0; i < 4; ++i) sumN += Np[i];
        for (int i = 0; i < 5; ++i) sumN += Nm[i];
        norm = sumN / sumD;
    } else if (order == 1) {
        double dd1 = 0.0;
        for (int i = 0; i < 5; ++i) dd1 += i * D[i];
        double snp = 0.0, snp1 = 0.0;
        for (int i = 0; i < 4; ++i) {
            snp += Np[i];
            snp1 += i * Np[i];
        }
        double snm = 0.0, snm1 = 0.0;
        for (int i = 0; i < 5; ++i) {
            snm += Nm[i];
            snm1 += i * Nm[i];
        }
        const double m1_p = (snp1 * sumD - snp * dd1) / (sumD * sumD);
        const double m1_m = -(snm1 * sumD - snm * dd1) / (sumD * sumD);
        norm = -(m1_p + m1_m);
    } else {
        auto m2_causal = [&](const double* N, int len) {
            double d1 = 0.0, d2 = 0.0;
            for (int i = 0; i < 5; ++i) {
                d1 += i * D[i];
                d2 += i * (i - 1) * D[i];
            }
            double n0 = 0.0, n1 = 0.0, n2 = 0.0;
            for (int i = 0; i < len; ++i) {
                n0 += N[i];
                n1 += i * N[i];
                n2 += i * (i - 1) * N[i];
            }
            const double f1 = (n1 * sumD - n0 * d1) / (sumD * sumD);
            const double f2 =
                ((n2 * sumD - n0 * d2) * sumD - 2.0 * (n1 * sumD - n0 * d1) * d1) /
                (sumD * sumD * sumD);
            return f1 + f2;
        };
        norm = 0.5 * (m2_causal(Np, 4) + m2_causal(Nm, 5));
    }

    DerichePlan plan;
    double sp = 0.0, sm = 0.0;
    for (int i = 0; i < 4; ++i) {
        plan.np[i] = Np[i] / norm;
        plan.nm[i] = Nm[i + 1] / norm;
        plan.d[i] = D[i + 1];
        sp += plan.np[i];
        sm += plan.nm[i];
    }
    plan.alpha_p = sp / sumD;
    plan.alpha_m = sm / sumD;
    return plan;
}

// Small exact FIR fallback for sub-pixel sigma (0 < sigma < 0.5), O(1) per pixel.
inline void fir_gaussian_1d(
    const double* in,
    double* out,
    std::size_t n,
    double sigma,
    int order,
    bool reflect_border) {
    if (n == 0) return;
    if (n == 1) {
        out[0] = (order == 0) ? in[0] : 0.0;
        return;
    }
    const int radius = std::max(1, static_cast<int>(std::ceil(6.0 * sigma)));
    const int len = 2 * radius + 1;
    std::array<double, 17> weights{};
    double sum = 0.0;
    const double inv_2v = -0.5 / (sigma * sigma);
    for (int k = 0; k < len; ++k) {
        const double x = static_cast<double>(k - radius);
        const double g = std::exp(x * x * inv_2v);
        weights[static_cast<std::size_t>(k)] = g;
        sum += g;
    }
    for (int k = 0; k < len; ++k) weights[static_cast<std::size_t>(k)] /= sum;

    if (order == 1) {
        const double inv_v = 1.0 / (sigma * sigma);
        for (int k = 0; k < len; ++k) {
            const double x = static_cast<double>(k - radius);
            weights[static_cast<std::size_t>(k)] *= x * inv_v;
        }
    } else if (order == 2) {
        const double v = sigma * sigma;
        const double inv_v2 = 1.0 / (v * v);
        double mean_w = 0.0;
        for (int k = 0; k < len; ++k) {
            const double x = static_cast<double>(k - radius);
            weights[static_cast<std::size_t>(k)] *= (x * x - v) * inv_v2;
            mean_w += weights[static_cast<std::size_t>(k)];
        }
        mean_w /= static_cast<double>(len);
        for (int k = 0; k < len; ++k) weights[static_cast<std::size_t>(k)] -= mean_w;
    }

    for (std::size_t i = 0; i < n; ++i) {
        double acc = 0.0;
        for (int k = 0; k < len; ++k) {
            const auto pos = static_cast<std::ptrdiff_t>(i) + (k - radius);
            const std::size_t idx = reflect_border ? reflect_index(pos, n) : nearest_index(pos, n);
            acc += weights[static_cast<std::size_t>(k)] * in[idx];
        }
        out[i] = acc;
    }
}

struct IirLineScratch {
    std::vector<double> in;
    std::vector<double> w;
    std::vector<double> aux;
    std::vector<double> yp;
    std::vector<double> ym;

    void ensure(std::size_t n) {
        if (in.size() < n) {
            in.resize(n);
            w.resize(n);
            aux.resize(n);
            yp.resize(n);
            ym.resize(n);
        }
    }
};

inline void yvv_smooth_1d(
    const double* x,
    double* y,
    std::size_t n,
    double sigma,
    const YvvPlan& plan,
    IirLineScratch& sc) {
    if (n == 0) return;
    if (n == 1) {
        y[0] = x[0];
        return;
    }
    const double a1 = plan.a1, a2 = plan.a2, a3 = plan.a3, B = plan.B;
    double* anti = sc.aux.data();
    double* w = sc.w.data();
    double* w_right = sc.yp.data();

    double init_val = x[n - 1];
    double mean_val = 0.0;
    const bool large_sigma = (3.0 * sigma > static_cast<double>(n));
    if (large_sigma) {
        for (std::size_t i = 0; i < n; ++i) mean_val += x[i];
        mean_val /= static_cast<double>(n);
        init_val = mean_val;
    }

    // Left boundary: anticausal pass on x initializes causal history over reflected prefix.
    double ap1 = init_val, ap2 = init_val, ap3 = init_val;
    for (std::size_t i = n; i-- > 0;) {
        const double val = B * x[i] + a1 * ap1 + a2 * ap2 + a3 * ap3;
        anti[i] = val;
        ap3 = ap2;
        ap2 = ap1;
        ap1 = val;
    }

    double wm1 = anti[0];
    double wm2 = anti[1];
    double wm3 = (n > 2) ? anti[2] : anti[1];
    for (std::size_t i = 0; i < n; ++i) {
        const double val = B * x[i] + a1 * wm1 + a2 * wm2 + a3 * wm3;
        w[i] = val;
        wm3 = wm2;
        wm2 = wm1;
        wm1 = val;
    }

    // Continue causal pass onto reflected right extension x[n-1..0] for symmetric reflect BCs.
    for (std::size_t i = 0; i < n; ++i) {
        const double val = B * x[n - 1 - i] + a1 * wm1 + a2 * wm2 + a3 * wm3;
        w_right[i] = val;
        wm3 = wm2;
        wm2 = wm1;
        wm1 = val;
    }

    const double u_plus = large_sigma ? mean_val : x[0];
    const double s0 = w_right[n - 1] - u_plus;
    const double s1 = w_right[n - 2] - u_plus;
    const double s2 = ((n >= 3) ? w_right[n - 3] : w[n - 1]) - u_plus;

    const double z0 = plan.M[0][0] * s0 + plan.M[0][1] * s1 + plan.M[0][2] * s2 + u_plus;
    const double z1 = plan.M[1][0] * s0 + plan.M[1][1] * s1 + plan.M[1][2] * s2 + u_plus;
    const double z2 = plan.M[2][0] * s0 + plan.M[2][1] * s1 + plan.M[2][2] * s2 + u_plus;

    double yp1 = z0, yp2 = z1, yp3 = z2;
    for (std::size_t i = n - 1; i-- > 0;) {
        const double val = B * w_right[i] + a1 * yp1 + a2 * yp2 + a3 * yp3;
        yp3 = yp2;
        yp2 = yp1;
        yp1 = val;
    }

    for (std::size_t i = n; i-- > 0;) {
        const double val = B * w[i] + a1 * yp1 + a2 * yp2 + a3 * yp3;
        y[i] = val;
        yp3 = yp2;
        yp2 = yp1;
        yp1 = val;
    }
}

inline void deriche_1d(
    const double* x,
    double* y,
    std::size_t n,
    int order,
    const DerichePlan& plan,
    IirLineScratch& sc) {
    if (n == 0) return;
    if (n == 1) {
        y[0] = (order == 0) ? x[0] : 0.0;
        return;
    }
    double* yp = sc.yp.data();
    double* ym = sc.ym.data();
    const double x_left = x[0];
    const double x_right = x[n - 1];
    const double yp_init = plan.alpha_p * x_left;
    const double ym_init = plan.alpha_m * x_right;

    double xm1 = x_left, xm2 = x_left, xm3 = x_left;
    double ym1 = yp_init, ym2 = yp_init, ym3 = yp_init, ym4 = yp_init;
    for (std::size_t i = 0; i < n; ++i) {
        const double x0 = x[i];
        const double val =
            plan.np[0] * x0 + plan.np[1] * xm1 + plan.np[2] * xm2 + plan.np[3] * xm3 -
            (plan.d[0] * ym1 + plan.d[1] * ym2 + plan.d[2] * ym3 + plan.d[3] * ym4);
        yp[i] = val;
        xm3 = xm2; xm2 = xm1; xm1 = x0;
        ym4 = ym3; ym3 = ym2; ym2 = ym1; ym1 = val;
    }

    double xp1 = x_right, xp2 = x_right, xp3 = x_right, xp4 = x_right;
    double yp1 = ym_init, yp2 = ym_init, yp3 = ym_init, yp4 = ym_init;
    for (std::size_t i = n; i-- > 0;) {
        const double val =
            plan.nm[0] * xp1 + plan.nm[1] * xp2 + plan.nm[2] * xp3 + plan.nm[3] * xp4 -
            (plan.d[0] * yp1 + plan.d[1] * yp2 + plan.d[2] * yp3 + plan.d[3] * yp4);
        ym[i] = val;
        xp4 = xp3; xp3 = xp2; xp2 = xp1; xp1 = x[i];
        yp4 = yp3; yp3 = yp2; yp2 = yp1; yp1 = val;
    }

    for (std::size_t i = 0; i < n; ++i) {
        y[i] = yp[i] + ym[i];
    }
}

inline void iir_pass_1d(
    const double* x,
    double* y,
    std::size_t n,
    double sigma,
    int order,
    IirMethod method,
    const YvvPlan* yvv_plan,
    const DerichePlan* deriche_plan,
    IirLineScratch& sc) {
    if (sigma < 0.5) {
        fir_gaussian_1d(x, y, n, sigma, order, method == IirMethod::young_van_vliet);
        return;
    }
    if (method == IirMethod::young_van_vliet) {
        if (order == 0) {
            yvv_smooth_1d(x, y, n, sigma, *yvv_plan, sc);
            return;
        }
        // Van Vliet-Young-Verbeek (1998) derivative via adjusted sigma + central difference.
        if (sigma >= 1.5 && yvv_plan != nullptr) {
            double* sm = sc.ym.data();
            yvv_smooth_1d(x, sm, n, sigma, *yvv_plan, sc);
            if (n == 1) {
                y[0] = 0.0;
                return;
            }
            if (order == 1) {
                for (std::size_t i = 0; i < n; ++i) {
                    const std::size_t il = reflect_index(static_cast<std::ptrdiff_t>(i) - 1, n);
                    const std::size_t ir = reflect_index(static_cast<std::ptrdiff_t>(i) + 1, n);
                    y[i] = 0.5 * (sm[ir] - sm[il]);
                }
            } else {
                for (std::size_t i = 0; i < n; ++i) {
                    const std::size_t il = reflect_index(static_cast<std::ptrdiff_t>(i) - 1, n);
                    const std::size_t ir = reflect_index(static_cast<std::ptrdiff_t>(i) + 1, n);
                    y[i] = sm[ir] - 2.0 * sm[i] + sm[il];
                }
            }
            return;
        }
    }
    deriche_1d(x, y, n, order, *deriche_plan, sc);
}

// =============================================================================
// 2. Fast O(1) Guided Filter (He et al. 2013 & Fast Subsampled 2015)
// =============================================================================

// Separable O(H * W) normalized box mean with clipped borders (no 2D SAT drift).
inline void box_mean_2d(
    const double* src,
    double* dst,
    double* tmp,
    std::size_t h,
    std::size_t w,
    int radius,
    int workers) {
    if (h == 0 || w == 0) return;
    if (radius <= 0) {
        std::memcpy(dst, src, h * w * sizeof(double));
        return;
    }
    const std::size_t r = static_cast<std::size_t>(radius);

    // Horizontal pass: 1D prefix sum per row -> tmp[y, x] = row mean in [x-r, x+r].
    detail::partition(h, workers, [&](std::size_t y0, std::size_t y1, std::size_t) {
        std::vector<double> pref(w + 1, 0.0);
        for (std::size_t y = y0; y < y1; ++y) {
            const double* row = src + y * w;
            double* out_row = tmp + y * w;
            pref[0] = 0.0;
            for (std::size_t x = 0; x < w; ++x) pref[x + 1] = pref[x] + row[x];
            for (std::size_t x = 0; x < w; ++x) {
                const std::size_t lo = (x > r) ? (x - r) : 0;
                const std::size_t hi = std::min(w, x + r + 1);
                out_row[x] = (pref[hi] - pref[lo]) / static_cast<double>(hi - lo);
            }
        }
    });

    // Vertical pass: 1D prefix sum per column in cache-friendly strips.
    const std::size_t strip_w = 64;
    const std::size_t n_strips = (w + strip_w - 1) / strip_w;
    detail::partition(n_strips, workers, [&](std::size_t s0, std::size_t s1, std::size_t) {
        std::vector<double> col_pref((h + 1) * strip_w, 0.0);
        for (std::size_t s = s0; s < s1; ++s) {
            const std::size_t x0 = s * strip_w;
            const std::size_t cw = std::min(strip_w, w - x0);
            std::fill_n(col_pref.data(), cw, 0.0);
            for (std::size_t y = 0; y < h; ++y) {
                const double* t_row = tmp + y * w + x0;
                const double* p_prev = col_pref.data() + y * cw;
                double* p_curr = col_pref.data() + (y + 1) * cw;
                for (std::size_t k = 0; k < cw; ++k) {
                    p_curr[k] = p_prev[k] + t_row[k];
                }
            }
            for (std::size_t y = 0; y < h; ++y) {
                const std::size_t lo = (y > r) ? (y - r) : 0;
                const std::size_t hi = std::min(h, y + r + 1);
                const double inv_cnt = 1.0 / static_cast<double>(hi - lo);
                const double* p_hi = col_pref.data() + hi * cw;
                const double* p_lo = col_pref.data() + lo * cw;
                double* d_row = dst + y * w + x0;
                for (std::size_t k = 0; k < cw; ++k) {
                    d_row[k] = (p_hi[k] - p_lo[k]) * inv_cnt;
                }
            }
        }
    });
}

// Bilinear resize of planar or interleaved image (src_h, src_w, C) -> (dst_h, dst_w, C).
inline void bilinear_resize_hwc(
    const double* src,
    std::size_t src_h,
    std::size_t src_w,
    double* dst,
    std::size_t dst_h,
    std::size_t dst_w,
    std::size_t channels,
    int workers) {
    if (src_h == dst_h && src_w == dst_w) {
        std::memcpy(dst, src, src_h * src_w * channels * sizeof(double));
        return;
    }
    const double sy = static_cast<double>(src_h) / static_cast<double>(dst_h);
    const double sx = static_cast<double>(src_w) / static_cast<double>(dst_w);

    detail::partition(dst_h, workers, [&](std::size_t y0, std::size_t y1, std::size_t) {
        for (std::size_t y = y0; y < y1; ++y) {
            double fy = (static_cast<double>(y) + 0.5) * sy - 0.5;
            fy = std::clamp(fy, 0.0, static_cast<double>(src_h - 1));
            const std::size_t iy0 = static_cast<std::size_t>(std::floor(fy));
            const std::size_t iy1 = std::min(iy0 + 1, src_h - 1);
            const double wy1 = fy - static_cast<double>(iy0);
            const double wy0 = 1.0 - wy1;

            for (std::size_t x = 0; x < dst_w; ++x) {
                double fx = (static_cast<double>(x) + 0.5) * sx - 0.5;
                fx = std::clamp(fx, 0.0, static_cast<double>(src_w - 1));
                const std::size_t ix0 = static_cast<std::size_t>(std::floor(fx));
                const std::size_t ix1 = std::min(ix0 + 1, src_w - 1);
                const double wx1 = fx - static_cast<double>(ix0);
                const double wx0 = 1.0 - wx1;

                const double w00 = wy0 * wx0;
                const double w01 = wy0 * wx1;
                const double w10 = wy1 * wx0;
                const double w11 = wy1 * wx1;

                const double* p00 = src + (iy0 * src_w + ix0) * channels;
                const double* p01 = src + (iy0 * src_w + ix1) * channels;
                const double* p10 = src + (iy1 * src_w + ix0) * channels;
                const double* p11 = src + (iy1 * src_w + ix1) * channels;
                double* out = dst + (y * dst_w + x) * channels;
                for (std::size_t c = 0; c < channels; ++c) {
                    out[c] = w00 * p00[c] + w01 * p01[c] + w10 * p10[c] + w11 * p11[c];
                }
            }
        }
    });
}

template <class T>
bool guided_filter_impl(
    const T* guide,
    const T* src,
    T* dst,
    std::size_t height,
    std::size_t width,
    std::size_t guide_channels,
    std::size_t src_channels,
    int radius,
    double eps,
    int subsample) {
    if (!guide || !src || !dst || height == 0 || width == 0) return false;
    if (guide_channels != 1 && guide_channels != 3) return false;
    if (src_channels == 0 || radius < 0 || !std::isfinite(eps) || eps < 0.0 || subsample < 1) {
        return false;
    }

    std::size_t full_pixels = 0;
    if (!detail::try_multiply(height, width, std::numeric_limits<std::ptrdiff_t>::max(), full_pixels)) {
        return false;
    }
    const int full_workers = detail::active_workers(full_pixels);

    if (radius == 0) {
        const std::size_t total_elems = full_pixels * src_channels;
        if (dst != src) std::memcpy(dst, src, total_elems * sizeof(T));
        return true;
    }

    if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>) {
        const auto gpu_backend = slimcv::gpu::select_gpu_backend(
            full_pixels * std::max(guide_channels, src_channels), 262144);
        if (gpu_backend != slimcv::gpu::GpuBackend::cpu) {
            if (slimcv::gpu_heavy::gpu_guided_filter_box_ab(
                    guide, src, dst, height, width, guide_channels, src_channels,
                    radius, eps, subsample, std::is_same_v<T, double>, gpu_backend)) {
                return true;
            }
        }
    }

    // Prepare full-resolution double guide (de-interleaved planar for fast box ops).
    std::vector<double> full_guide_hwc;
    if (subsample > 1) {
        full_guide_hwc.resize(full_pixels * guide_channels);
        for (std::size_t i = 0; i < full_pixels * guide_channels; ++i) {
            full_guide_hwc[i] = static_cast<double>(guide[i]);
        }
    }

    const std::size_t sub_h = (subsample > 1)
        ? std::max<std::size_t>(1, (height + static_cast<std::size_t>(subsample) - 1) / static_cast<std::size_t>(subsample))
        : height;
    const std::size_t sub_w = (subsample > 1)
        ? std::max<std::size_t>(1, (width + static_cast<std::size_t>(subsample) - 1) / static_cast<std::size_t>(subsample))
        : width;
    const std::size_t n = sub_h * sub_w;
    const int sub_workers = detail::active_workers(n);
    const int r_work = (subsample > 1) ? std::max(1, (radius + subsample / 2) / subsample) : radius;

    std::vector<double> sub_guide_hwc;
    std::vector<double> sub_src_hwc;
    if (subsample > 1) {
        std::vector<double> full_src_hwc(full_pixels * src_channels);
        for (std::size_t i = 0; i < full_pixels * src_channels; ++i) {
            full_src_hwc[i] = static_cast<double>(src[i]);
        }
        sub_guide_hwc.resize(n * guide_channels);
        sub_src_hwc.resize(n * src_channels);
        bilinear_resize_hwc(full_guide_hwc.data(), height, width, sub_guide_hwc.data(), sub_h, sub_w, guide_channels, full_workers);
        bilinear_resize_hwc(full_src_hwc.data(), height, width, sub_src_hwc.data(), sub_h, sub_w, src_channels, full_workers);
    }

    // Extract planar guide channels at working resolution.
    std::array<std::vector<double>, 3> I_p;
    std::array<std::vector<double>, 3> mean_I;
    for (std::size_t m = 0; m < guide_channels; ++m) {
        I_p[m].resize(n);
        mean_I[m].resize(n);
        if (subsample > 1) {
            for (std::size_t i = 0; i < n; ++i) I_p[m][i] = sub_guide_hwc[i * guide_channels + m];
        } else {
            for (std::size_t i = 0; i < n; ++i) I_p[m][i] = static_cast<double>(guide[i * guide_channels + m]);
        }
    }

    std::vector<double> tmp(n);
    std::vector<double> prod(n);
    std::vector<double> mean_p(n);
    std::vector<double> a_sub(n * guide_channels);
    std::vector<double> b_sub(n);
    std::vector<double> mean_a_sub(n * guide_channels);
    std::vector<double> mean_b_sub(n);

    // Upsampled coefficient buffers when subsample > 1.
    std::vector<double> mean_a_full;
    std::vector<double> mean_b_full;
    if (subsample > 1) {
        mean_a_full.resize(full_pixels * guide_channels);
        mean_b_full.resize(full_pixels);
    }

    for (std::size_t m = 0; m < guide_channels; ++m) {
        box_mean_2d(I_p[m].data(), mean_I[m].data(), tmp.data(), sub_h, sub_w, r_work, sub_workers);
    }

    // Precompute guide covariance inverse once across all src_channels.
    std::vector<double> inv_var_1;
    std::array<std::vector<double>, 6> inv_cov_3;
    std::vector<double> det_3;

    if (guide_channels == 1) {
        inv_var_1.resize(n);
        for (std::size_t i = 0; i < n; ++i) prod[i] = I_p[0][i] * I_p[0][i];
        box_mean_2d(prod.data(), inv_var_1.data(), tmp.data(), sub_h, sub_w, r_work, sub_workers);
        for (std::size_t i = 0; i < n; ++i) {
            const double v = std::max(0.0, inv_var_1[i] - mean_I[0][i] * mean_I[0][i]) + eps;
            inv_var_1[i] = (v > 1e-30) ? (1.0 / v) : 0.0;
        }
    } else {
        for (int k = 0; k < 6; ++k) inv_cov_3[k].resize(n);
        det_3.resize(n);
        // Upper triangle pairs: (0,0), (0,1), (0,2), (1,1), (1,2), (2,2).
        const int pair_a[6] = {0, 0, 0, 1, 1, 2};
        const int pair_b[6] = {0, 1, 2, 1, 2, 2};
        std::array<std::vector<double>, 6> sig;
        for (int k = 0; k < 6; ++k) {
            sig[k].resize(n);
            const int ca = pair_a[k], cb = pair_b[k];
            for (std::size_t i = 0; i < n; ++i) prod[i] = I_p[ca][i] * I_p[cb][i];
            box_mean_2d(prod.data(), sig[k].data(), tmp.data(), sub_h, sub_w, r_work, sub_workers);
            const double diag = (ca == cb) ? eps : 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                double cval = sig[k][i] - mean_I[ca][i] * mean_I[cb][i];
                if (ca == cb) cval = std::max(0.0, cval) + diag;
                sig[k][i] = cval;
            }
        }
        // Compute symmetric 3x3 cofactors & determinant.
        for (std::size_t i = 0; i < n; ++i) {
            const double s00 = sig[0][i], s01 = sig[1][i], s02 = sig[2][i];
            const double s11 = sig[3][i], s12 = sig[4][i], s22 = sig[5][i];
            const double c00 = s11 * s22 - s12 * s12;
            const double c01 = s02 * s12 - s01 * s22;
            const double c02 = s01 * s12 - s02 * s11;
            const double c11 = s00 * s22 - s02 * s02;
            const double c12 = s01 * s02 - s00 * s12;
            const double c22 = s00 * s11 - s01 * s01;
            const double det = s00 * c00 + s01 * c01 + s02 * c02;
            if (std::abs(det) > 1e-30) {
                const double inv_det = 1.0 / det;
                inv_cov_3[0][i] = c00 * inv_det;
                inv_cov_3[1][i] = c01 * inv_det;
                inv_cov_3[2][i] = c02 * inv_det;
                inv_cov_3[3][i] = c11 * inv_det;
                inv_cov_3[4][i] = c12 * inv_det;
                inv_cov_3[5][i] = c22 * inv_det;
            } else {
                for (int k = 0; k < 6; ++k) inv_cov_3[k][i] = 0.0;
            }
        }
    }

    std::vector<double> p_plane(n);
    std::array<std::vector<double>, 3> cov_Ip;
    for (std::size_t m = 0; m < guide_channels; ++m) cov_Ip[m].resize(n);
    std::vector<double> plane_a(n);
    std::vector<double> plane_mean_a(n);

    for (std::size_t sc_idx = 0; sc_idx < src_channels; ++sc_idx) {
        if (subsample > 1) {
            for (std::size_t i = 0; i < n; ++i) p_plane[i] = sub_src_hwc[i * src_channels + sc_idx];
        } else {
            for (std::size_t i = 0; i < n; ++i) p_plane[i] = static_cast<double>(src[i * src_channels + sc_idx]);
        }

        box_mean_2d(p_plane.data(), mean_p.data(), tmp.data(), sub_h, sub_w, r_work, sub_workers);
        for (std::size_t m = 0; m < guide_channels; ++m) {
            for (std::size_t i = 0; i < n; ++i) prod[i] = I_p[m][i] * p_plane[i];
            box_mean_2d(prod.data(), cov_Ip[m].data(), tmp.data(), sub_h, sub_w, r_work, sub_workers);
            for (std::size_t i = 0; i < n; ++i) {
                cov_Ip[m][i] -= mean_I[m][i] * mean_p[i];
            }
        }

        if (guide_channels == 1) {
            for (std::size_t i = 0; i < n; ++i) {
                const double a = cov_Ip[0][i] * inv_var_1[i];
                a_sub[i] = a;
                b_sub[i] = mean_p[i] - a * mean_I[0][i];
            }
            box_mean_2d(a_sub.data(), mean_a_sub.data(), tmp.data(), sub_h, sub_w, r_work, sub_workers);
            box_mean_2d(b_sub.data(), mean_b_sub.data(), tmp.data(), sub_h, sub_w, r_work, sub_workers);
        } else {
            for (std::size_t i = 0; i < n; ++i) {
                const double c0 = cov_Ip[0][i], c1 = cov_Ip[1][i], c2 = cov_Ip[2][i];
                const double a0 = inv_cov_3[0][i] * c0 + inv_cov_3[1][i] * c1 + inv_cov_3[2][i] * c2;
                const double a1 = inv_cov_3[1][i] * c0 + inv_cov_3[3][i] * c1 + inv_cov_3[4][i] * c2;
                const double a2 = inv_cov_3[2][i] * c0 + inv_cov_3[4][i] * c1 + inv_cov_3[5][i] * c2;
                a_sub[i * 3 + 0] = a0;
                a_sub[i * 3 + 1] = a1;
                a_sub[i * 3 + 2] = a2;
                b_sub[i] = mean_p[i] - (a0 * mean_I[0][i] + a1 * mean_I[1][i] + a2 * mean_I[2][i]);
            }
            for (int m = 0; m < 3; ++m) {
                for (std::size_t i = 0; i < n; ++i) plane_a[i] = a_sub[i * 3 + m];
                box_mean_2d(plane_a.data(), plane_mean_a.data(), tmp.data(), sub_h, sub_w, r_work, sub_workers);
                for (std::size_t i = 0; i < n; ++i) mean_a_sub[i * 3 + m] = plane_mean_a[i];
            }
            box_mean_2d(b_sub.data(), mean_b_sub.data(), tmp.data(), sub_h, sub_w, r_work, sub_workers);
        }

        const double* final_a = mean_a_sub.data();
        const double* final_b = mean_b_sub.data();
        if (subsample > 1) {
            bilinear_resize_hwc(mean_a_sub.data(), sub_h, sub_w, mean_a_full.data(), height, width, guide_channels, full_workers);
            bilinear_resize_hwc(mean_b_sub.data(), sub_h, sub_w, mean_b_full.data(), height, width, 1, full_workers);
            final_a = mean_a_full.data();
            final_b = mean_b_full.data();
        }

        detail::partition(full_pixels, full_workers, [&](std::size_t i0, std::size_t i1, std::size_t) {
            for (std::size_t i = i0; i < i1; ++i) {
                double q = final_b[i];
                for (std::size_t m = 0; m < guide_channels; ++m) {
                    q += final_a[i * guide_channels + m] * static_cast<double>(guide[i * guide_channels + m]);
                }
                dst[i * src_channels + sc_idx] = static_cast<T>(q);
            }
        });
    }

    return true;
}

// =============================================================================
// 3. Paris-Durand Bilateral Grid (O(N))
// =============================================================================

template <class T>
bool bilateral_grid_impl(
    const T* src,
    T* dst,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double sigma_spatial,
    double sigma_range) {
    if (!src || !dst || height == 0 || width == 0 || channels == 0) return false;
    if (!std::isfinite(sigma_spatial) || sigma_spatial <= 0.0 ||
        !std::isfinite(sigma_range) || sigma_range <= 0.0) {
        return false;
    }

    std::size_t n_pixels = 0;
    if (!detail::try_multiply(height, width, std::numeric_limits<std::ptrdiff_t>::max(), n_pixels)) {
        return false;
    }

    std::vector<double> range_val(n_pixels);
    double i_min = std::numeric_limits<double>::infinity();
    double i_max = -std::numeric_limits<double>::infinity();
    const double inv_ch = 1.0 / static_cast<double>(channels);
    for (std::size_t i = 0; i < n_pixels; ++i) {
        double sum = 0.0;
        const std::size_t base = i * channels;
        for (std::size_t c = 0; c < channels; ++c) {
            sum += static_cast<double>(src[base + c]);
        }
        const double v = sum * inv_ch;
        if (!std::isfinite(v)) return false;
        range_val[i] = v;
        if (v < i_min) i_min = v;
        if (v > i_max) i_max = v;
    }

    const double i_delta = i_max - i_min;
    if (i_delta <= 1e-12) {
        if (dst != src) std::memcpy(dst, src, n_pixels * channels * sizeof(T));
        return true;
    }

    constexpr std::size_t kPad = 2;
    const double gh_d = std::floor(static_cast<double>(height - 1) / sigma_spatial) + 1.0 + 2.0 * kPad + 1.0;
    const double gw_d = std::floor(static_cast<double>(width - 1) / sigma_spatial) + 1.0 + 2.0 * kPad + 1.0;
    const double gr_d = std::floor(i_delta / sigma_range) + 1.0 + 2.0 * kPad + 1.0;
    if (gh_d > 1e7 || gw_d > 1e7 || gr_d > 1e7) return false;

    const std::size_t gh = static_cast<std::size_t>(gh_d);
    const std::size_t gw = static_cast<std::size_t>(gw_d);
    const std::size_t gr = static_cast<std::size_t>(gr_d);
    const std::size_t stride_dim = channels + 1;

    std::size_t grid_cells = 0;
    std::size_t grid_elems = 0;
    const std::size_t max_elems = std::size_t{1} << 29;
    if (!detail::try_multiply(gh, gw, max_elems, grid_cells) ||
        !detail::try_multiply(grid_cells, gr, max_elems, grid_cells) ||
        !detail::try_multiply(grid_cells, stride_dim, max_elems, grid_elems)) {
        return false;
    }

    std::vector<double> grid_a(grid_elems, 0.0);
    std::vector<double> grid_b(grid_elems, 0.0);

    const std::size_t row_stride = gw * gr * stride_dim;
    const std::size_t col_stride = gr * stride_dim;

    // 1. Trilinear homogeneous splatting.
    for (std::size_t y = 0; y < height; ++y) {
        const double fy = static_cast<double>(y) / sigma_spatial + static_cast<double>(kPad);
        const std::size_t iy0 = static_cast<std::size_t>(std::floor(fy));
        const double ty = fy - static_cast<double>(iy0);
        const double wy[2] = {1.0 - ty, ty};

        for (std::size_t x = 0; x < width; ++x) {
            const double fx = static_cast<double>(x) / sigma_spatial + static_cast<double>(kPad);
            const std::size_t ix0 = static_cast<std::size_t>(std::floor(fx));
            const double tx = fx - static_cast<double>(ix0);
            const double wx[2] = {1.0 - tx, tx};

            const std::size_t pix = y * width + x;
            const double fr = (range_val[pix] - i_min) / sigma_range + static_cast<double>(kPad);
            const std::size_t ir0 = static_cast<std::size_t>(std::floor(fr));
            const double tr = fr - static_cast<double>(ir0);
            const double wr[2] = {1.0 - tr, tr};

            const std::size_t base_pix = pix * channels;
            for (std::size_t dy = 0; dy < 2; ++dy) {
                const std::size_t oy = (iy0 + dy) * row_stride;
                for (std::size_t dx = 0; dx < 2; ++dx) {
                    const std::size_t oxy = oy + (ix0 + dx) * col_stride;
                    const double wxy = wy[dy] * wx[dx];
                    for (std::size_t dr = 0; dr < 2; ++dr) {
                        const double w = wxy * wr[dr];
                        double* cell = grid_a.data() + oxy + (ir0 + dr) * stride_dim;
                        for (std::size_t c = 0; c < channels; ++c) {
                            cell[c] += static_cast<double>(src[base_pix + c]) * w;
                        }
                        cell[channels] += w;
                    }
                }
            }
        }
    }

    // 2. Separable 3D Gaussian [1, 4, 6, 4, 1]/16 binomial blur passes.
    if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>) {
        const auto gpu_backend = slimcv::gpu::select_gpu_backend(
            grid_elems + n_pixels * channels, 262144);
        if (gpu_backend != slimcv::gpu::GpuBackend::cpu) {
            if (slimcv::gpu_heavy::gpu_bilateral_grid_slice(
                    grid_a.data(), range_val.data(), src, dst,
                    height, width, channels, gh, gw, gr,
                    sigma_spatial, sigma_range, i_min,
                    std::is_same_v<T, double>, gpu_backend)) {
                return true;
            }
        }
    }
    const int grid_workers = detail::active_workers(grid_elems);
    constexpr double kInv16 = 1.0 / 16.0;

    // Pass along r (innermost grid axis, length gr, step stride_dim).
    detail::partition(gh * gw, grid_workers, [&](std::size_t b0, std::size_t b1, std::size_t) {
        for (std::size_t yx = b0; yx < b1; ++yx) {
            const std::size_t base = yx * col_stride;
            for (std::size_t r = 0; r < gr; ++r) {
                const double* m2 = (r >= 2) ? (grid_a.data() + base + (r - 2) * stride_dim) : nullptr;
                const double* m1 = (r >= 1) ? (grid_a.data() + base + (r - 1) * stride_dim) : nullptr;
                const double* c0 = grid_a.data() + base + r * stride_dim;
                const double* p1 = (r + 1 < gr) ? (grid_a.data() + base + (r + 1) * stride_dim) : nullptr;
                const double* p2 = (r + 2 < gr) ? (grid_a.data() + base + (r + 2) * stride_dim) : nullptr;
                double* out_c = grid_b.data() + base + r * stride_dim;
                for (std::size_t d = 0; d < stride_dim; ++d) {
                    const double v =
                        (m2 ? m2[d] : 0.0) + 4.0 * (m1 ? m1[d] : 0.0) + 6.0 * c0[d] +
                        4.0 * (p1 ? p1[d] : 0.0) + (p2 ? p2[d] : 0.0);
                    out_c[d] = v * kInv16;
                }
            }
        }
    });

    // Pass along x (length gw, step col_stride).
    detail::partition(gh, grid_workers, [&](std::size_t y0, std::size_t y1, std::size_t) {
        for (std::size_t y = y0; y < y1; ++y) {
            const std::size_t ybase = y * row_stride;
            for (std::size_t x = 0; x < gw; ++x) {
                const std::size_t m2_off = (x >= 2) ? (ybase + (x - 2) * col_stride) : 0;
                const std::size_t m1_off = (x >= 1) ? (ybase + (x - 1) * col_stride) : 0;
                const std::size_t c0_off = ybase + x * col_stride;
                const std::size_t p1_off = (x + 1 < gw) ? (ybase + (x + 1) * col_stride) : 0;
                const std::size_t p2_off = (x + 2 < gw) ? (ybase + (x + 2) * col_stride) : 0;
                const bool has_m2 = (x >= 2), has_m1 = (x >= 1);
                const bool has_p1 = (x + 1 < gw), has_p2 = (x + 2 < gw);
                for (std::size_t k = 0; k < col_stride; ++k) {
                    const double v =
                        (has_m2 ? grid_b[m2_off + k] : 0.0) +
                        4.0 * (has_m1 ? grid_b[m1_off + k] : 0.0) +
                        6.0 * grid_b[c0_off + k] +
                        4.0 * (has_p1 ? grid_b[p1_off + k] : 0.0) +
                        (has_p2 ? grid_b[p2_off + k] : 0.0);
                    grid_a[c0_off + k] = v * kInv16;
                }
            }
        }
    });

    // Pass along y (outermost grid axis, length gh, step row_stride).
    detail::partition(gh, grid_workers, [&](std::size_t y0, std::size_t y1, std::size_t) {
        for (std::size_t y = y0; y < y1; ++y) {
            const double* m2 = (y >= 2) ? (grid_a.data() + (y - 2) * row_stride) : nullptr;
            const double* m1 = (y >= 1) ? (grid_a.data() + (y - 1) * row_stride) : nullptr;
            const double* c0 = grid_a.data() + y * row_stride;
            const double* p1 = (y + 1 < gh) ? (grid_a.data() + (y + 1) * row_stride) : nullptr;
            const double* p2 = (y + 2 < gh) ? (grid_a.data() + (y + 2) * row_stride) : nullptr;
            double* out_y = grid_b.data() + y * row_stride;
            for (std::size_t k = 0; k < row_stride; ++k) {
                const double v =
                    (m2 ? m2[k] : 0.0) + 4.0 * (m1 ? m1[k] : 0.0) + 6.0 * c0[k] +
                    4.0 * (p1 ? p1[k] : 0.0) + (p2 ? p2[k] : 0.0);
                out_y[k] = v * kInv16;
            }
        }
    });

    // 3. Trilinear slicing normalized by homogeneous weight.
    const int pix_workers = detail::active_workers(n_pixels);
    detail::partition(height, pix_workers, [&](std::size_t y0, std::size_t y1, std::size_t) {
        std::vector<double> acc(stride_dim, 0.0);
        for (std::size_t y = y0; y < y1; ++y) {
            const double fy = static_cast<double>(y) / sigma_spatial + static_cast<double>(kPad);
            const std::size_t iy0 = static_cast<std::size_t>(std::floor(fy));
            const double ty = fy - static_cast<double>(iy0);
            const double wy[2] = {1.0 - ty, ty};

            for (std::size_t x = 0; x < width; ++x) {
                const double fx = static_cast<double>(x) / sigma_spatial + static_cast<double>(kPad);
                const std::size_t ix0 = static_cast<std::size_t>(std::floor(fx));
                const double tx = fx - static_cast<double>(ix0);
                const double wx[2] = {1.0 - tx, tx};

                const std::size_t pix = y * width + x;
                const double fr = (range_val[pix] - i_min) / sigma_range + static_cast<double>(kPad);
                const std::size_t ir0 = static_cast<std::size_t>(std::floor(fr));
                const double tr = fr - static_cast<double>(ir0);
                const double wr[2] = {1.0 - tr, tr};

                std::fill(acc.begin(), acc.end(), 0.0);
                for (std::size_t dy = 0; dy < 2; ++dy) {
                    const std::size_t oy = (iy0 + dy) * row_stride;
                    for (std::size_t dx = 0; dx < 2; ++dx) {
                        const std::size_t oxy = oy + (ix0 + dx) * col_stride;
                        const double wxy = wy[dy] * wx[dx];
                        for (std::size_t dr = 0; dr < 2; ++dr) {
                            const double w = wxy * wr[dr];
                            const double* cell = grid_b.data() + oxy + (ir0 + dr) * stride_dim;
                            for (std::size_t c = 0; c < stride_dim; ++c) {
                                acc[c] += cell[c] * w;
                            }
                        }
                    }
                }

                const std::size_t base_pix = pix * channels;
                const double weight = acc[channels];
                if (weight > 1e-12) {
                    const double inv_w = 1.0 / weight;
                    for (std::size_t c = 0; c < channels; ++c) {
                        dst[base_pix + c] = static_cast<T>(acc[c] * inv_w);
                    }
                } else if (dst != src) {
                    for (std::size_t c = 0; c < channels; ++c) {
                        dst[base_pix + c] = src[base_pix + c];
                    }
                }
            }
        }
    });

    return true;
}

// =============================================================================
// 4. Permutohedral Lattice (Adams et al. EG 2010, O(d^2 N))
// =============================================================================

class PermutohedralHashTable {
public:
    PermutohedralHashTable(std::size_t key_len, std::size_t initial_points)
        : d_(key_len) {
        std::size_t cap = 1024;
        const std::size_t target = std::max<std::size_t>(1024, initial_points * 4);
        while (cap < target) cap <<= 1;
        entries_.assign(cap, -1);
        keys_.reserve(target * d_);
    }

    std::int32_t find(const std::int32_t* key) const noexcept {
        const std::size_t mask = entries_.size() - 1;
        std::size_t slot = hash_key(key) & mask;
        while (true) {
            const std::int32_t id = entries_[slot];
            if (id < 0) return -1;
            if (keys_equal(keys_.data() + static_cast<std::size_t>(id) * d_, key)) {
                return id;
            }
            slot = (slot + 1) & mask;
        }
    }

    std::int32_t insert_or_find(const std::int32_t* key) {
        if ((count_ + 1) * 2 >= entries_.size()) {
            rehash(entries_.size() * 2);
        }
        const std::size_t mask = entries_.size() - 1;
        std::size_t slot = hash_key(key) & mask;
        while (true) {
            const std::int32_t id = entries_[slot];
            if (id < 0) {
                const auto new_id = static_cast<std::int32_t>(count_++);
                keys_.insert(keys_.end(), key, key + d_);
                entries_[slot] = new_id;
                return new_id;
            }
            if (keys_equal(keys_.data() + static_cast<std::size_t>(id) * d_, key)) {
                return id;
            }
            slot = (slot + 1) & mask;
        }
    }

    std::size_t size() const noexcept { return count_; }
    const std::int32_t* key_at(std::size_t id) const noexcept {
        return keys_.data() + id * d_;
    }

private:
    std::size_t hash_key(const std::int32_t* key) const noexcept {
        std::uint64_t h = 0x9e3779b97f4a7c15ULL;
        for (std::size_t i = 0; i < d_; ++i) {
            std::uint64_t k = static_cast<std::uint32_t>(key[i]);
            k *= 0xbf58476d1ce4e5b9ULL;
            k ^= k >> 30;
            h ^= k;
            h = (h * 0x94d049bb133111ebULL) ^ (h >> 27);
        }
        return static_cast<std::size_t>(h);
    }

    bool keys_equal(const std::int32_t* a, const std::int32_t* b) const noexcept {
        for (std::size_t i = 0; i < d_; ++i) {
            if (a[i] != b[i]) return false;
        }
        return true;
    }

    void rehash(std::size_t new_cap) {
        std::vector<std::int32_t> next(new_cap, -1);
        const std::size_t mask = new_cap - 1;
        for (std::size_t id = 0; id < count_; ++id) {
            const std::int32_t* key = keys_.data() + id * d_;
            std::size_t slot = hash_key(key) & mask;
            while (next[slot] >= 0) slot = (slot + 1) & mask;
            next[slot] = static_cast<std::int32_t>(id);
        }
        entries_.swap(next);
    }

    std::size_t d_ = 0;
    std::size_t count_ = 0;
    std::vector<std::int32_t> entries_;
    std::vector<std::int32_t> keys_;
};

template <class T>
bool permutohedral_filter_impl(
    const T* features,
    std::size_t feature_dim,
    const T* values,
    std::size_t value_dim,
    T* out,
    std::size_t n_points,
    double spatial_std) {
    if (n_points == 0) return true;
    if (!features || !values || !out) return false;
    if (feature_dim == 0 || value_dim == 0 || !std::isfinite(spatial_std) || spatial_std <= 0.0) {
        return false;
    }

    const std::size_t d = feature_dim;
    const std::size_t d1 = d + 1;
    const double inv_std = 1.0 / spatial_std;
    const double scale_c = std::sqrt(2.0 / 3.0) * static_cast<double>(d1);
    const double inv_d1 = 1.0 / static_cast<double>(d1);

    std::vector<double> scale_factor(d);
    for (std::size_t i = 0; i < d; ++i) {
        const double id = static_cast<double>(i + 1);
        scale_factor[i] = scale_c / std::sqrt(id * (id + 1.0));
    }

    std::vector<std::int32_t> replay(n_points * d1);
    std::vector<double> bary_all(n_points * d1);
    PermutohedralHashTable table(d, n_points);

    std::vector<double> elevated(d1);
    std::vector<std::int32_t> greedy(d1);
    std::vector<double> rem(d1);
    std::vector<std::int32_t> rank(d1);
    std::vector<double> bary(d1 + 1);
    std::vector<std::int32_t> key(d);

    // 1. Elevate to A_d^* hyperplane, simplex rounding, canonical key insertion.
    for (std::size_t p = 0; p < n_points; ++p) {
        const T* feat = features + p * d;
        double sm = 0.0;
        for (std::size_t i = d; i-- > 0;) {
            const double x = static_cast<double>(feat[i]) * inv_std;
            if (!std::isfinite(x)) return false;
            const double cf = x * scale_factor[i];
            elevated[i + 1] = sm - static_cast<double>(i + 1) * cf;
            sm += cf;
        }
        elevated[0] = sm;

        std::int32_t sum_g = 0;
        for (std::size_t i = 0; i < d1; ++i) {
            const double v = std::round(elevated[i] * inv_d1);
            const auto iv = static_cast<std::int32_t>(v);
            greedy[i] = iv * static_cast<std::int32_t>(d1);
            sum_g += iv;
            rem[i] = elevated[i] - static_cast<double>(greedy[i]);
            rank[i] = 0;
        }

        for (std::size_t i = 0; i < d1; ++i) {
            for (std::size_t j = i + 1; j < d1; ++j) {
                if (rem[i] < rem[j]) {
                    rank[i] += 1;
                } else {
                    rank[j] += 1;
                }
            }
        }

        for (std::size_t i = 0; i < d1; ++i) {
            rank[i] += sum_g;
            if (rank[i] < 0) {
                greedy[i] += static_cast<std::int32_t>(d1);
                rank[i] += static_cast<std::int32_t>(d1);
            } else if (rank[i] > static_cast<std::int32_t>(d)) {
                greedy[i] -= static_cast<std::int32_t>(d1);
                rank[i] -= static_cast<std::int32_t>(d1);
            }
        }

        std::fill(bary.begin(), bary.end(), 0.0);
        for (std::size_t i = 0; i < d1; ++i) {
            const double r_val = (elevated[i] - static_cast<double>(greedy[i])) * inv_d1;
            const std::size_t rk = static_cast<std::size_t>(rank[i]);
            bary[d - rk] += r_val;
            bary[d1 - rk] -= r_val;
        }
        bary[0] += 1.0 + bary[d1];

        for (std::size_t k = 0; k < d1; ++k) {
            bary_all[p * d1 + k] = bary[k];
            const std::int32_t thresh = static_cast<std::int32_t>(d - k);
            for (std::size_t i = 0; i < d; ++i) {
                std::int32_t kv = greedy[i] + static_cast<std::int32_t>(k);
                if (rank[i] > thresh) kv -= static_cast<std::int32_t>(d1);
                key[i] = kv;
            }
            replay[p * d1 + k] = table.insert_or_find(key.data());
        }
    }

    // 2. Splat homogeneous (values, 1) onto lattice vertices.
    const std::size_t M = table.size();
    const std::size_t val_stride = value_dim + 1;
    std::vector<double> buf_a(M * val_stride, 0.0);
    std::vector<double> buf_b(M * val_stride, 0.0);

    for (std::size_t p = 0; p < n_points; ++p) {
        const T* vp = values + p * value_dim;
        for (std::size_t k = 0; k < d1; ++k) {
            const std::int32_t id = replay[p * d1 + k];
            const double w = bary_all[p * d1 + k];
            double* dst_cell = buf_a.data() + static_cast<std::size_t>(id) * val_stride;
            for (std::size_t c = 0; c < value_dim; ++c) {
                dst_cell[c] += static_cast<double>(vp[c]) * w;
            }
            dst_cell[value_dim] += w;
        }
    }

    // 3. Separable (d + 1)-axis lattice blur with [0.25, 0.5, 0.25] weights.
    const int lattice_workers = detail::active_workers(M * val_stride);
    for (std::size_t axis = 0; axis < d1; ++axis) {
        detail::partition(M, lattice_workers, [&](std::size_t m0, std::size_t m1, std::size_t) {
            std::vector<std::int32_t> kp(d);
            std::vector<std::int32_t> km(d);
            for (std::size_t id = m0; id < m1; ++id) {
                const std::int32_t* k_base = table.key_at(id);
                for (std::size_t i = 0; i < d; ++i) {
                    const std::int32_t dp = (i == axis) ? static_cast<std::int32_t>(d) : -1;
                    const std::int32_t dm = (i == axis) ? -static_cast<std::int32_t>(d) : 1;
                    kp[i] = k_base[i] + dp;
                    km[i] = k_base[i] + dm;
                }
                const std::int32_t id_p = table.find(kp.data());
                const std::int32_t id_m = table.find(km.data());

                const double* src_c = buf_a.data() + id * val_stride;
                const double* src_p = (id_p >= 0) ? (buf_a.data() + static_cast<std::size_t>(id_p) * val_stride) : nullptr;
                const double* src_m = (id_m >= 0) ? (buf_a.data() + static_cast<std::size_t>(id_m) * val_stride) : nullptr;
                double* dst_c = buf_b.data() + id * val_stride;

                for (std::size_t c = 0; c < val_stride; ++c) {
                    double acc = 0.5 * src_c[c];
                    if (src_p) acc += 0.25 * src_p[c];
                    if (src_m) acc += 0.25 * src_m[c];
                    dst_c[c] = acc;
                }
            }
        });
        buf_a.swap(buf_b);
    }

    // 4. Barycentric slice & homogeneous alpha normalization.
    const int point_workers = detail::active_workers(n_points * value_dim);
    detail::partition(n_points, point_workers, [&](std::size_t p0, std::size_t p1, std::size_t) {
        std::vector<double> acc(val_stride, 0.0);
        for (std::size_t p = p0; p < p1; ++p) {
            std::fill(acc.begin(), acc.end(), 0.0);
            for (std::size_t k = 0; k < d1; ++k) {
                const std::int32_t id = replay[p * d1 + k];
                const double w = bary_all[p * d1 + k];
                const double* cell = buf_a.data() + static_cast<std::size_t>(id) * val_stride;
                for (std::size_t c = 0; c < val_stride; ++c) {
                    acc[c] += w * cell[c];
                }
            }
            const double w_sum = acc[value_dim];
            T* dst_p = out + p * value_dim;
            if (w_sum > 0.0) {
                const double inv_w = 1.0 / w_sum;
                for (std::size_t c = 0; c < value_dim; ++c) {
                    dst_p[c] = static_cast<T>(acc[c] * inv_w);
                }
            } else if (out != values) {
                const T* vp = values + p * value_dim;
                for (std::size_t c = 0; c < value_dim; ++c) {
                    dst_p[c] = vp[c];
                }
            }
        }
    });

    return true;
}

template <class T>
bool permutohedral_bilateral_2d_impl(
    const T* src,
    const T* guide,
    T* dst,
    std::size_t height,
    std::size_t width,
    std::size_t src_channels,
    std::size_t guide_channels,
    double sigma_spatial,
    double sigma_range) {
    if (!src || !dst || height == 0 || width == 0 || src_channels == 0) return false;
    if (!std::isfinite(sigma_spatial) || sigma_spatial <= 0.0 ||
        !std::isfinite(sigma_range) || sigma_range <= 0.0) {
        return false;
    }

    const T* eff_guide = guide ? guide : src;
    const std::size_t eff_gch = guide ? guide_channels : src_channels;
    if (eff_gch == 0) return false;

    std::size_t n_points = 0;
    if (!detail::try_multiply(height, width, std::numeric_limits<std::ptrdiff_t>::max(), n_points)) {
        return false;
    }
    const std::size_t feat_dim = 2 + eff_gch;
    std::vector<T> features(n_points * feat_dim);
    const T inv_ss = static_cast<T>(1.0 / sigma_spatial);
    const T inv_sr = static_cast<T>(1.0 / sigma_range);

    const int workers = detail::active_workers(n_points);
    detail::partition(height, workers, [&](std::size_t y0, std::size_t y1, std::size_t) {
        for (std::size_t y = y0; y < y1; ++y) {
            const T fy = static_cast<T>(y) * inv_ss;
            for (std::size_t x = 0; x < width; ++x) {
                const std::size_t idx = y * width + x;
                T* f = features.data() + idx * feat_dim;
                const T* g = eff_guide + idx * eff_gch;
                f[0] = static_cast<T>(x) * inv_ss;
                f[1] = fy;
                for (std::size_t c = 0; c < eff_gch; ++c) {
                    f[2 + c] = g[c] * inv_sr;
                }
            }
        }
    });

    return permutohedral_filter_impl(features.data(), feat_dim, src, src_channels, dst, n_points, 1.0);
}

} // namespace

// =============================================================================
// Public C++ API definitions
// =============================================================================

bool gaussian_iir_into(
    const void* input,
    void* output,
    PixelType source_type,
    PixelType output_type,
    std::span<const std::size_t> shape,
    std::span<const double> sigmas,
    int order,
    IirMethod method) {
    if (!is_supported_iir_type(source_type) || !is_supported_iir_type(output_type)) {
        return false;
    }
    if (shape.empty() || shape.size() != sigmas.size()) return false;
    if (order < 0 || order > 2) return false;

    std::size_t total = 1;
    for (std::size_t d = 0; d < shape.size(); ++d) {
        if (!std::isfinite(sigmas[d]) || sigmas[d] < 0.0) return false;
        if (shape[d] == 0) {
            total = 0;
        } else if (total > 0) {
            if (!detail::try_multiply(total, shape[d], std::numeric_limits<std::ptrdiff_t>::max(), total)) {
                return false;
            }
        }
    }
    if (total == 0) return true;
    if (!input || !output) return false;

    std::vector<double> buf_a(total);
    const int workers = detail::active_workers(total);

    if (source_type == PixelType::float64) {
        const auto* src = static_cast<const double*>(input);
        std::memcpy(buf_a.data(), src, total * sizeof(double));
    } else if (source_type == PixelType::float32) {
        const auto* src = static_cast<const float*>(input);
        detail::partition(total, workers, [&](std::size_t i0, std::size_t i1, std::size_t) {
            for (std::size_t i = i0; i < i1; ++i) buf_a[i] = static_cast<double>(src[i]);
        });
    } else {
        const auto* src = static_cast<const std::uint8_t*>(input);
        detail::partition(total, workers, [&](std::size_t i0, std::size_t i1, std::size_t) {
            for (std::size_t i = i0; i < i1; ++i) buf_a[i] = static_cast<double>(src[i]);
        });
    }

    std::vector<double> buf_b;
    double* curr = buf_a.data();
    double* next = nullptr;

    for (std::size_t axis = 0; axis < shape.size(); ++axis) {
        const double sigma = sigmas[axis];
        if (sigma == 0.0) continue;

        if (buf_b.empty()) {
            buf_b.resize(total);
            next = buf_b.data();
        }

        const std::size_t line_len = shape[axis];
        std::size_t inner = 1;
        for (std::size_t d = axis + 1; d < shape.size(); ++d) inner *= shape[d];
        const std::size_t num_lines = total / line_len;

        YvvPlan yvv_plan{};
        DerichePlan deriche_plan{};
        if (sigma >= 0.5) {
            if (method == IirMethod::young_van_vliet) {
                double eff_sigma = sigma;
                if (order == 1 && sigma * sigma > 1.0 / 3.0) {
                    eff_sigma = std::sqrt(sigma * sigma - 1.0 / 3.0);
                } else if (order == 2 && sigma * sigma > 1.0 / 6.0) {
                    eff_sigma = std::sqrt(sigma * sigma - 1.0 / 6.0);
                }
                if (order == 0 || sigma >= 1.5) {
                    yvv_plan = make_yvv_plan(eff_sigma);
                } else {
                    deriche_plan = make_deriche_plan(sigma, order);
                }
            } else {
                deriche_plan = make_deriche_plan(sigma, order);
            }
        }

        const YvvPlan* yvv_ptr = &yvv_plan;
        const DerichePlan* deriche_ptr = &deriche_plan;

        detail::partition(num_lines, workers, [&](std::size_t l0, std::size_t l1, std::size_t) {
            IirLineScratch sc;
            sc.ensure(line_len);
            if (inner == 1) {
                for (std::size_t line = l0; line < l1; ++line) {
                    const std::size_t off = line * line_len;
                    iir_pass_1d(curr + off, next + off, line_len, sigma, order, method, yvv_ptr, deriche_ptr, sc);
                }
            } else {
                std::vector<double> out_line(line_len);
                for (std::size_t line = l0; line < l1; ++line) {
                    const std::size_t outer_idx = line / inner;
                    const std::size_t inner_idx = line % inner;
                    const std::size_t base = outer_idx * line_len * inner + inner_idx;
                    for (std::size_t k = 0; k < line_len; ++k) {
                        sc.in[k] = curr[base + k * inner];
                    }
                    iir_pass_1d(sc.in.data(), out_line.data(), line_len, sigma, order, method, yvv_ptr, deriche_ptr, sc);
                    for (std::size_t k = 0; k < line_len; ++k) {
                        next[base + k * inner] = out_line[k];
                    }
                }
            }
        });

        std::swap(curr, next);
    }

    if (output_type == PixelType::float64) {
        std::memcpy(output, curr, total * sizeof(double));
    } else if (output_type == PixelType::float32) {
        auto* dst = static_cast<float*>(output);
        detail::partition(total, workers, [&](std::size_t i0, std::size_t i1, std::size_t) {
            for (std::size_t i = i0; i < i1; ++i) dst[i] = static_cast<float>(curr[i]);
        });
    } else {
        auto* dst = static_cast<std::uint8_t*>(output);
        detail::partition(total, workers, [&](std::size_t i0, std::size_t i1, std::size_t) {
            for (std::size_t i = i0; i < i1; ++i) {
                const double v = std::clamp(std::round(curr[i]), 0.0, 255.0);
                dst[i] = static_cast<std::uint8_t>(v);
            }
        });
    }
    return true;
}

bool guided_filter_into(
    const double* guide,
    const double* src,
    double* dst,
    std::size_t height,
    std::size_t width,
    std::size_t guide_channels,
    std::size_t src_channels,
    int radius,
    double eps,
    int subsample) {
    return guided_filter_impl(guide, src, dst, height, width, guide_channels, src_channels, radius, eps, subsample);
}

bool guided_filter_into(
    const float* guide,
    const float* src,
    float* dst,
    std::size_t height,
    std::size_t width,
    std::size_t guide_channels,
    std::size_t src_channels,
    int radius,
    double eps,
    int subsample) {
    return guided_filter_impl(guide, src, dst, height, width, guide_channels, src_channels, radius, eps, subsample);
}

bool bilateral_grid_into(
    const float* src,
    float* dst,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double sigma_spatial,
    double sigma_range) {
    return bilateral_grid_impl(src, dst, height, width, channels, sigma_spatial, sigma_range);
}

bool bilateral_grid_into(
    const double* src,
    double* dst,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double sigma_spatial,
    double sigma_range) {
    return bilateral_grid_impl(src, dst, height, width, channels, sigma_spatial, sigma_range);
}

bool permutohedral_filter_into(
    const float* features,
    std::size_t feature_dim,
    const float* values,
    std::size_t value_dim,
    float* out,
    std::size_t n_points,
    double spatial_std) {
    return permutohedral_filter_impl(features, feature_dim, values, value_dim, out, n_points, spatial_std);
}

bool permutohedral_filter_into(
    const double* features,
    std::size_t feature_dim,
    const double* values,
    std::size_t value_dim,
    double* out,
    std::size_t n_points,
    double spatial_std) {
    return permutohedral_filter_impl(features, feature_dim, values, value_dim, out, n_points, spatial_std);
}

bool permutohedral_bilateral_2d_into(
    const float* src,
    const float* guide,
    float* dst,
    std::size_t height,
    std::size_t width,
    std::size_t src_channels,
    std::size_t guide_channels,
    double sigma_spatial,
    double sigma_range) {
    return permutohedral_bilateral_2d_impl(src, guide, dst, height, width, src_channels, guide_channels, sigma_spatial, sigma_range);
}

bool permutohedral_bilateral_2d_into(
    const double* src,
    const double* guide,
    double* dst,
    std::size_t height,
    std::size_t width,
    std::size_t src_channels,
    std::size_t guide_channels,
    double sigma_spatial,
    double sigma_range) {
    return permutohedral_bilateral_2d_impl(src, guide, dst, height, width, src_channels, guide_channels, sigma_spatial, sigma_range);
}

} // namespace slimcv
