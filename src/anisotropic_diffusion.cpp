#include "slimcv/anisotropic_diffusion.hpp"
#include "slimcv/fft.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <complex>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace slimcv {
namespace {

constexpr double kPi = 3.14159265358979323846264338327950288;

std::string to_lower_ascii(std::string s) {
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

std::vector<double> make_gaussian_kernel_1d(double sigma) {
    if (sigma <= 0.0) {
        return {1.0};
    }
    const int radius = std::max(1, static_cast<int>(std::ceil(3.5 * sigma)));
    std::vector<double> k(static_cast<std::size_t>(2 * radius + 1));
    const double inv_2s2 = 0.5 / (sigma * sigma);
    double sum = 0.0;
    for (int i = -radius; i <= radius; ++i) {
        const double v = std::exp(-static_cast<double>(i * i) * inv_2s2);
        k[static_cast<std::size_t>(i + radius)] = v;
        sum += v;
    }
    for (double& v : k) {
        v /= sum;
    }
    return k;
}

inline std::size_t clamp_idx(std::ptrdiff_t idx, std::size_t n) {
    if (idx < 0) return 0;
    if (static_cast<std::size_t>(idx) >= n) return n - 1;
    return static_cast<std::size_t>(idx);
}

void gaussian_smooth_2d(
    const double* src,
    double* dst,
    std::size_t h,
    std::size_t w,
    double sigma,
    std::vector<double>& tmp) {
    const std::size_t n = h * w;
    if (sigma <= 1e-12 || n == 0) {
        std::copy(src, src + n, dst);
        return;
    }
    const auto k = make_gaussian_kernel_1d(sigma);
    const std::ptrdiff_t r = static_cast<std::ptrdiff_t>(k.size() / 2);
    tmp.resize(n);

    // Horizontal pass
    for (std::size_t y = 0; y < h; ++y) {
        const double* row = src + y * w;
        double* out_row = tmp.data() + y * w;
        for (std::size_t x = 0; x < w; ++x) {
            double acc = 0.0;
            for (std::ptrdiff_t d = -r; d <= r; ++d) {
                const std::size_t sx = clamp_idx(static_cast<std::ptrdiff_t>(x) + d, w);
                acc += k[static_cast<std::size_t>(d + r)] * row[sx];
            }
            out_row[x] = acc;
        }
    }

    // Vertical pass
    for (std::size_t y = 0; y < h; ++y) {
        double* out_row = dst + y * w;
        std::fill(out_row, out_row + w, 0.0);
        for (std::ptrdiff_t d = -r; d <= r; ++d) {
            const std::size_t sy = clamp_idx(static_cast<std::ptrdiff_t>(y) + d, h);
            const double w_k = k[static_cast<std::size_t>(d + r)];
            const double* in_row = tmp.data() + sy * w;
            for (std::size_t x = 0; x < w; ++x) {
                out_row[x] += w_k * in_row[x];
            }
        }
    }
}

void compute_central_gradients(
    const double* img,
    std::size_t h,
    std::size_t w,
    double* gx,
    double* gy) {
    for (std::size_t y = 0; y < h; ++y) {
        const std::size_t ym = (y > 0) ? (y - 1) : 0;
        const std::size_t yp = (y + 1 < h) ? (y + 1) : (h - 1);
        const double dy_scale = (yp > ym) ? (1.0 / static_cast<double>(yp - ym)) : 0.0;
        const double* row = img + y * w;
        const double* row_m = img + ym * w;
        const double* row_p = img + yp * w;
        double* gx_row = gx + y * w;
        double* gy_row = gy + y * w;

        for (std::size_t x = 0; x < w; ++x) {
            const std::size_t xm = (x > 0) ? (x - 1) : 0;
            const std::size_t xp = (x + 1 < w) ? (x + 1) : (w - 1);
            const double dx_scale = (xp > xm) ? (1.0 / static_cast<double>(xp - xm)) : 0.0;
            gx_row[x] = (row[xp] - row[xm]) * dx_scale;
            gy_row[x] = (row_p[x] - row_m[x]) * dy_scale;
        }
    }
}

// Solve tridiagonal AOS along rows: (I - 2 * tau * A_x) dst = rhs
// where g_xx is the per-pixel diffusivity field.
void aos_solve_rows(
    const double* rhs,
    const double* g_xx,
    double* dst,
    std::size_t h,
    std::size_t w,
    double two_tau,
    std::vector<double>& c_prime,
    std::vector<double>& d_prime) {
    if (w == 0 || h == 0) return;
    if (w == 1) {
        std::copy(rhs, rhs + h, dst);
        return;
    }
    c_prime.resize(w);
    d_prime.resize(w);

    for (std::size_t y = 0; y < h; ++y) {
        const double* r_row = rhs + y * w;
        const double* g_row = g_xx + y * w;
        double* out_row = dst + y * w;

        double alpha_right = two_tau * 0.5 * (g_row[0] + g_row[1]);
        double b0 = 1.0 + alpha_right;
        double c0 = -alpha_right;
        c_prime[0] = c0 / b0;
        d_prime[0] = r_row[0] / b0;

        for (std::size_t x = 1; x < w; ++x) {
            const double alpha_left = alpha_right;
            alpha_right = (x + 1 < w) ? (two_tau * 0.5 * (g_row[x] + g_row[x + 1])) : 0.0;
            const double a = -alpha_left;
            const double b = 1.0 + alpha_left + alpha_right;
            const double c = -alpha_right;
            const double denom = b - a * c_prime[x - 1];
            c_prime[x] = (x + 1 < w) ? (c / denom) : 0.0;
            d_prime[x] = (r_row[x] - a * d_prime[x - 1]) / denom;
        }

        out_row[w - 1] = d_prime[w - 1];
        for (std::size_t x = w - 1; x-- > 0;) {
            out_row[x] = d_prime[x] - c_prime[x] * out_row[x + 1];
        }
    }
}

// Solve tridiagonal AOS along columns: (I - 2 * tau * A_y) dst = rhs
// Executed row-by-row for sequential cache access.
void aos_solve_cols(
    const double* rhs,
    const double* g_yy,
    double* dst,
    std::size_t h,
    std::size_t w,
    double two_tau,
    std::vector<double>& c_prime,
    std::vector<double>& d_prime) {
    if (w == 0 || h == 0) return;
    if (h == 1) {
        std::copy(rhs, rhs + w, dst);
        return;
    }
    const std::size_t n = h * w;
    c_prime.resize(n);
    d_prime.resize(n);

    // y = 0
    {
        const double* r0 = rhs;
        const double* g0 = g_yy;
        const double* g1 = g_yy + w;
        for (std::size_t x = 0; x < w; ++x) {
            const double alpha_down = two_tau * 0.5 * (g0[x] + g1[x]);
            const double b0 = 1.0 + alpha_down;
            c_prime[x] = -alpha_down / b0;
            d_prime[x] = r0[x] / b0;
        }
    }

    // y = 1 .. h - 1
    for (std::size_t y = 1; y < h; ++y) {
        const double* r_cur = rhs + y * w;
        const double* g_prev = g_yy + (y - 1) * w;
        const double* g_cur = g_yy + y * w;
        const double* g_next = (y + 1 < h) ? (g_yy + (y + 1) * w) : nullptr;

        const double* cp_prev = c_prime.data() + (y - 1) * w;
        const double* dp_prev = d_prime.data() + (y - 1) * w;
        double* cp_cur = c_prime.data() + y * w;
        double* dp_cur = d_prime.data() + y * w;

        for (std::size_t x = 0; x < w; ++x) {
            const double alpha_up = two_tau * 0.5 * (g_prev[x] + g_cur[x]);
            const double alpha_down = g_next ? (two_tau * 0.5 * (g_cur[x] + g_next[x])) : 0.0;
            const double a = -alpha_up;
            const double b = 1.0 + alpha_up + alpha_down;
            const double c = -alpha_down;
            const double denom = b - a * cp_prev[x];
            cp_cur[x] = g_next ? (c / denom) : 0.0;
            dp_cur[x] = (r_cur[x] - a * dp_prev[x]) / denom;
        }
    }

    // Back substitution
    std::copy(d_prime.data() + (h - 1) * w, d_prime.data() + h * w, dst + (h - 1) * w);
    for (std::size_t y = h - 1; y-- > 0;) {
        const double* cp_cur = c_prime.data() + y * w;
        const double* dp_cur = d_prime.data() + y * w;
        const double* out_next = dst + (y + 1) * w;
        double* out_cur = dst + y * w;
        for (std::size_t x = 0; x < w; ++x) {
            out_cur[x] = dp_cur[x] - cp_cur[x] * out_next[x];
        }
    }
}

void compute_cross_flux_div(
    const double* u,
    const double* d_xy,
    double* cross,
    std::size_t h,
    std::size_t w,
    std::vector<double>& fx_buf,
    std::vector<double>& fy_buf) {
    const std::size_t n = h * w;
    if (h < 2 || w < 2) {
        std::fill(cross, cross + n, 0.0);
        return;
    }
    fx_buf.resize(n);
    fy_buf.resize(n);

    // fx = d_xy * du/dy, fy = d_xy * du/dx (zero-flux at boundaries -> du/dn = 0 or central diff)
    for (std::size_t y = 0; y < h; ++y) {
        const std::size_t ym = (y > 0) ? (y - 1) : 0;
        const std::size_t yp = (y + 1 < h) ? (y + 1) : (h - 1);
        const double dy_s = 1.0 / static_cast<double>(yp - ym);
        const double* row = u + y * w;
        const double* row_m = u + ym * w;
        const double* row_p = u + yp * w;
        const double* dxy_row = d_xy + y * w;
        for (std::size_t x = 0; x < w; ++x) {
            const std::size_t xm = (x > 0) ? (x - 1) : 0;
            const std::size_t xp = (x + 1 < w) ? (x + 1) : (w - 1);
            const double dx_s = 1.0 / static_cast<double>(xp - xm);
            const double uy = (row_p[x] - row_m[x]) * dy_s;
            const double ux = (row[xp] - row[xm]) * dx_s;
            fx_buf[y * w + x] = dxy_row[x] * uy;
            fy_buf[y * w + x] = dxy_row[x] * ux;
        }
    }

    // Divergence d(fx)/dx + d(fy)/dy with odd-reflected zero-flux boundary (exact sum = 0)
    for (std::size_t y = 0; y < h; ++y) {
        const double* fx_row = fx_buf.data() + y * w;
        const double* fy_m = (y > 0) ? (fy_buf.data() + (y - 1) * w) : nullptr;
        const double* fy_c = fy_buf.data() + y * w;
        const double* fy_p = (y + 1 < h) ? (fy_buf.data() + (y + 1) * w) : nullptr;
        double* out_row = cross + y * w;

        for (std::size_t x = 0; x < w; ++x) {
            double dfx = 0.0;
            if (x == 0) {
                dfx = 0.5 * (fx_row[1] + fx_row[0]);
            } else if (x + 1 == w) {
                dfx = -0.5 * (fx_row[w - 1] + fx_row[w - 2]);
            } else {
                dfx = 0.5 * (fx_row[x + 1] - fx_row[x - 1]);
            }

            double dfy = 0.0;
            if (y == 0) {
                dfy = 0.5 * (fy_p[x] + fy_c[x]);
            } else if (y + 1 == h) {
                dfy = -0.5 * (fy_c[x] + fy_m[x]);
            } else {
                dfy = 0.5 * (fy_p[x] - fy_m[x]);
            }
            out_row[x] = dfx + dfy;
        }
    }
}

void compute_explicit_div(
    const double* u,
    const double* g_xx,
    const double* g_yy,
    double* div_out,
    std::size_t h,
    std::size_t w) {
    for (std::size_t y = 0; y < h; ++y) {
        const double* u_row = u + y * w;
        const double* gx_row = g_xx + y * w;
        const double* gy_row = g_yy + y * w;
        double* out_row = div_out + y * w;

        for (std::size_t x = 0; x < w; ++x) {
            double acc = 0.0;
            if (x > 0) {
                acc += 0.5 * (gx_row[x] + gx_row[x - 1]) * (u_row[x - 1] - u_row[x]);
            }
            if (x + 1 < w) {
                acc += 0.5 * (gx_row[x] + gx_row[x + 1]) * (u_row[x + 1] - u_row[x]);
            }
            if (y > 0) {
                const std::size_t up = (y - 1) * w + x;
                acc += 0.5 * (gy_row[x] + g_yy[up]) * (u[up] - u_row[x]);
            }
            if (y + 1 < h) {
                const std::size_t dn = (y + 1) * w + x;
                acc += 0.5 * (gy_row[x] + g_yy[dn]) * (u[dn] - u_row[x]);
            }
            out_row[x] = acc;
        }
    }
}

template <class T>
bool anisotropic_diffusion_impl(
    const T* src,
    T* dst,
    std::size_t h,
    std::size_t w,
    std::size_t c,
    DiffusionMethod method,
    double kappa,
    int num_iter,
    double tau,
    double sigma,
    double rho,
    DiffusionScheme scheme) {
    if (!src || !dst || h == 0 || w == 0 || c == 0) {
        return false;
    }
    if (!std::isfinite(kappa) || kappa <= 0.0 ||
        num_iter < 0 ||
        !std::isfinite(tau) || tau <= 0.0 ||
        !std::isfinite(sigma) || sigma < 0.0 ||
        !std::isfinite(rho) || rho < 0.0) {
        return false;
    }

    const std::size_t n = h * w;
    // Planar layout [c][n] in double for precision and cache locality
    std::vector<double> planes(c * n);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t ch = 0; ch < c; ++ch) {
            const double val = static_cast<double>(src[i * c + ch]);
            if (!std::isfinite(val)) {
                return false;
            }
            planes[ch * n + i] = val;
        }
    }

    if (num_iter == 0) {
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t ch = 0; ch < c; ++ch) {
                dst[i * c + ch] = static_cast<T>(planes[ch * n + i]);
            }
        }
        return true;
    }

    std::vector<double> smoothed(n);
    std::vector<double> tmp_gauss(n);
    std::vector<double> gx(n), gy(n);
    std::vector<double> jxx(n), jxy(n), jyy(n);
    std::vector<double> jxx_s(n), jxy_s(n), jyy_s(n);
    std::vector<double> dxx(n), dxy(n), dyy(n);
    std::vector<double> ux_buf(n), uy_buf(n), rhs_buf(n), cross_buf(n);
    std::vector<double> fx_buf, fy_buf, c_prime, d_prime;

    const double inv_k2 = 1.0 / (kappa * kappa);
    const double ced_c = std::max(1e-16, kappa * kappa * kappa * kappa);
    const double inv_c = 1.0 / static_cast<double>(c);
    constexpr double kCedAlpha = 0.001;

    for (int iter = 0; iter < num_iter; ++iter) {
        std::fill(jxx.begin(), jxx.end(), 0.0);
        std::fill(jxy.begin(), jxy.end(), 0.0);
        std::fill(jyy.begin(), jyy.end(), 0.0);

        for (std::size_t ch = 0; ch < c; ++ch) {
            const double* plane = planes.data() + ch * n;
            gaussian_smooth_2d(plane, smoothed.data(), h, w, sigma, tmp_gauss);
            compute_central_gradients(smoothed.data(), h, w, gx.data(), gy.data());
            if (method == DiffusionMethod::ced) {
                for (std::size_t i = 0; i < n; ++i) {
                    jxx[i] += gx[i] * gx[i] * inv_c;
                    jxy[i] += gx[i] * gy[i] * inv_c;
                    jyy[i] += gy[i] * gy[i] * inv_c;
                }
            } else {
                for (std::size_t i = 0; i < n; ++i) {
                    jxx[i] += (gx[i] * gx[i] + gy[i] * gy[i]) * inv_c;
                }
            }
        }

        if (method == DiffusionMethod::pm_g1) {
            for (std::size_t i = 0; i < n; ++i) {
                const double g = std::exp(-jxx[i] * inv_k2);
                dxx[i] = g;
                dyy[i] = g;
            }
        } else if (method == DiffusionMethod::pm_g2) {
            for (std::size_t i = 0; i < n; ++i) {
                const double g = 1.0 / (1.0 + jxx[i] * inv_k2);
                dxx[i] = g;
                dyy[i] = g;
            }
        } else {
            gaussian_smooth_2d(jxx.data(), jxx_s.data(), h, w, rho, tmp_gauss);
            gaussian_smooth_2d(jxy.data(), jxy_s.data(), h, w, rho, tmp_gauss);
            gaussian_smooth_2d(jyy.data(), jyy_s.data(), h, w, rho, tmp_gauss);

            for (std::size_t i = 0; i < n; ++i) {
                const double a = jxx_s[i];
                const double b = jxy_s[i];
                const double d = jyy_s[i];
                const double diff = a - d;
                const double delta = std::sqrt(diff * diff + 4.0 * b * b);

                double v1x = 1.0;
                double v1y = 0.0;
                if (delta > 1e-15) {
                    if (a >= d) {
                        v1x = diff + delta;
                        v1y = 2.0 * b;
                    } else {
                        v1x = 2.0 * b;
                        v1y = (d - a) + delta;
                    }
                    const double norm = std::hypot(v1x, v1y);
                    if (norm > 1e-15) {
                        v1x /= norm;
                        v1y /= norm;
                    } else {
                        v1x = 1.0;
                        v1y = 0.0;
                    }
                }
                const double v2x = -v1y;
                const double v2y = v1x;

                const double coh = delta * delta;
                const double lam1 = kCedAlpha;
                const double lam2 = (coh > 1e-30)
                    ? (kCedAlpha + (1.0 - kCedAlpha) * std::exp(-ced_c / coh))
                    : kCedAlpha;

                dxx[i] = lam1 * v1x * v1x + lam2 * v2x * v2x;
                dxy[i] = (lam1 - lam2) * v1x * v1y;
                dyy[i] = lam1 * v1y * v1y + lam2 * v2y * v2y;
            }
        }

        for (std::size_t ch = 0; ch < c; ++ch) {
            double* plane = planes.data() + ch * n;
            if (scheme == DiffusionScheme::explicit_scheme) {
                compute_explicit_div(plane, dxx.data(), dyy.data(), ux_buf.data(), h, w);
                if (method == DiffusionMethod::ced) {
                    compute_cross_flux_div(plane, dxy.data(), cross_buf.data(), h, w, fx_buf, fy_buf);
                    for (std::size_t i = 0; i < n; ++i) {
                        plane[i] += tau * (ux_buf[i] + cross_buf[i]);
                    }
                } else {
                    for (std::size_t i = 0; i < n; ++i) {
                        plane[i] += tau * ux_buf[i];
                    }
                }
            } else {
                if (method == DiffusionMethod::ced) {
                    const int n_sub = (tau > 0.25) ? static_cast<int>(std::ceil(tau / 0.25)) : 1;
                    const double sub_tau = tau / static_cast<double>(n_sub);
                    for (int s = 0; s < n_sub; ++s) {
                        compute_cross_flux_div(plane, dxy.data(), cross_buf.data(), h, w, fx_buf, fy_buf);
                        for (std::size_t i = 0; i < n; ++i) {
                            rhs_buf[i] = plane[i] + sub_tau * cross_buf[i];
                        }
                        aos_solve_rows(rhs_buf.data(), dxx.data(), ux_buf.data(), h, w, 2.0 * sub_tau, c_prime, d_prime);
                        aos_solve_cols(rhs_buf.data(), dyy.data(), uy_buf.data(), h, w, 2.0 * sub_tau, c_prime, d_prime);
                        for (std::size_t i = 0; i < n; ++i) {
                            plane[i] = 0.5 * (ux_buf[i] + uy_buf[i]);
                        }
                    }
                } else {
                    aos_solve_rows(plane, dxx.data(), ux_buf.data(), h, w, 2.0 * tau, c_prime, d_prime);
                    aos_solve_cols(plane, dyy.data(), uy_buf.data(), h, w, 2.0 * tau, c_prime, d_prime);
                    for (std::size_t i = 0; i < n; ++i) {
                        plane[i] = 0.5 * (ux_buf[i] + uy_buf[i]);
                    }
                }
            }
        }
    }

    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t ch = 0; ch < c; ++ch) {
            dst[i * c + ch] = static_cast<T>(planes[ch * n + i]);
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Domain Transform (Gastal & Oliveira 2011)
// ---------------------------------------------------------------------------

void dt_rf_1d(
    const double* in_line,
    const double* d_line,
    double* out_line,
    std::size_t len,
    double a,
    std::vector<double>& v_buf) {
    if (len == 0) return;
    v_buf.resize(len);
    out_line[0] = in_line[0];
    for (std::size_t i = 1; i < len; ++i) {
        const double v = std::pow(a, d_line[i]);
        v_buf[i] = v;
        out_line[i] = in_line[i] + v * (out_line[i - 1] - in_line[i]);
    }
    for (std::size_t i = len - 1; i-- > 0;) {
        const double v = v_buf[i + 1];
        out_line[i] = out_line[i] + v * (out_line[i + 1] - out_line[i]);
    }
}

void dt_nc_1d(
    const double* in_line,
    const double* ct_line,
    double* out_line,
    std::size_t len,
    double radius,
    std::vector<double>& prefix) {
    if (len == 0) return;
    prefix.resize(len + 1);
    prefix[0] = 0.0;
    for (std::size_t i = 0; i < len; ++i) {
        prefix[i + 1] = prefix[i] + in_line[i];
    }
    std::size_t left = 0;
    std::size_t right = 0;
    for (std::size_t i = 0; i < len; ++i) {
        const double lo = ct_line[i] - radius;
        const double hi = ct_line[i] + radius;
        while (left < i && ct_line[left] < lo) {
            ++left;
        }
        while (right + 1 < len && ct_line[right + 1] <= hi) {
            ++right;
        }
        const double count = static_cast<double>(right - left + 1);
        out_line[i] = (prefix[right + 1] - prefix[left]) / count;
    }
}

inline double eval_ic_integral(
    double t,
    const double* ct,
    const double* f,
    const double* area,
    std::size_t len,
    std::size_t& seg_hint) {
    if (t <= ct[0]) {
        return (t - ct[0]) * f[0];
    }
    if (t >= ct[len - 1]) {
        return area[len - 1] + (t - ct[len - 1]) * f[len - 1];
    }
    while (seg_hint + 1 < len && ct[seg_hint + 1] < t) {
        ++seg_hint;
    }
    const std::size_t j = seg_hint;
    const double dt = t - ct[j];
    const double h = ct[j + 1] - ct[j];
    const double alpha = (h > 0.0) ? (dt / h) : 0.0;
    return area[j] + dt * (f[j] + 0.5 * alpha * (f[j + 1] - f[j]));
}

void dt_ic_1d(
    const double* in_line,
    const double* ct_line,
    double* out_line,
    std::size_t len,
    double radius,
    std::vector<double>& area) {
    if (len == 0) return;
    if (len == 1) {
        out_line[0] = in_line[0];
        return;
    }
    area.resize(len);
    area[0] = 0.0;
    for (std::size_t j = 0; j + 1 < len; ++j) {
        area[j + 1] = area[j] + 0.5 * (in_line[j] + in_line[j + 1]) * (ct_line[j + 1] - ct_line[j]);
    }
    const double inv_width = 1.0 / (2.0 * radius);
    std::size_t hint_lo = 0;
    std::size_t hint_hi = 0;
    for (std::size_t i = 0; i < len; ++i) {
        const double i_lo = eval_ic_integral(ct_line[i] - radius, ct_line, in_line, area.data(), len, hint_lo);
        const double i_hi = eval_ic_integral(ct_line[i] + radius, ct_line, in_line, area.data(), len, hint_hi);
        out_line[i] = (i_hi - i_lo) * inv_width;
    }
}

template <class T>
bool domain_transform_impl(
    const T* src,
    T* dst,
    std::size_t h,
    std::size_t w,
    std::size_t c,
    double sigma_s,
    double sigma_r,
    int num_iter,
    DomainTransformMode mode,
    const T* guide,
    std::size_t guide_channels) {
    if (!src || !dst || h == 0 || w == 0 || c == 0) {
        return false;
    }
    if (!std::isfinite(sigma_s) || sigma_s <= 0.0 ||
        !std::isfinite(sigma_r) || sigma_r <= 0.0 ||
        num_iter < 1) {
        return false;
    }

    const T* g_ptr = guide ? guide : src;
    const std::size_t gc = guide ? guide_channels : c;
    if (gc == 0) {
        return false;
    }

    const std::size_t n = h * w;
    std::vector<double> planes(c * n);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t ch = 0; ch < c; ++ch) {
            const double v = static_cast<double>(src[i * c + ch]);
            if (!std::isfinite(v)) return false;
            planes[ch * n + i] = v;
        }
    }

    const double ratio = sigma_s / sigma_r;
    std::vector<double> d_x(h * w, 1.0);
    std::vector<double> d_y(h * w, 1.0);
    std::vector<double> ct_x(h * w, 0.0);
    std::vector<double> ct_y(h * w, 0.0);

    // Horizontal derivative and cumulative transform (row-major)
    for (std::size_t y = 0; y < h; ++y) {
        const T* g_row = g_ptr + y * w * gc;
        double* dx_row = d_x.data() + y * w;
        double* ctx_row = ct_x.data() + y * w;
        dx_row[0] = 1.0;
        ctx_row[0] = 0.0;
        for (std::size_t x = 1; x < w; ++x) {
            double diff = 0.0;
            for (std::size_t ch = 0; ch < gc; ++ch) {
                const double a = static_cast<double>(g_row[x * gc + ch]);
                const double b = static_cast<double>(g_row[(x - 1) * gc + ch]);
                if (!std::isfinite(a) || !std::isfinite(b)) return false;
                diff += std::abs(a - b);
            }
            const double d = 1.0 + ratio * diff;
            dx_row[x] = d;
            ctx_row[x] = ctx_row[x - 1] + d;
        }
    }

    // Vertical derivative and cumulative transform stored transposed [x][y] for contiguous 1D access
    for (std::size_t x = 0; x < w; ++x) {
        double* dy_col = d_y.data() + x * h;
        double* cty_col = ct_y.data() + x * h;
        dy_col[0] = 1.0;
        cty_col[0] = 0.0;
        for (std::size_t y = 1; y < h; ++y) {
            double diff = 0.0;
            const std::size_t p_cur = (y * w + x) * gc;
            const std::size_t p_prev = ((y - 1) * w + x) * gc;
            for (std::size_t ch = 0; ch < gc; ++ch) {
                diff += std::abs(static_cast<double>(g_ptr[p_cur + ch]) -
                                 static_cast<double>(g_ptr[p_prev + ch]));
            }
            const double d = 1.0 + ratio * diff;
            dy_col[y] = d;
            cty_col[y] = cty_col[y - 1] + d;
        }
    }

    const double denom_4n = std::sqrt(std::pow(4.0, static_cast<double>(num_iter)) - 1.0);
    std::vector<double> line_in(std::max(h, w));
    std::vector<double> line_out(std::max(h, w));
    std::vector<double> scratch;

    for (int iter = 0; iter < num_iter; ++iter) {
        const double sigma_h = sigma_s * std::sqrt(3.0) *
            std::pow(2.0, static_cast<double>(num_iter - (iter + 1))) / denom_4n;
        const double a = std::exp(-std::sqrt(2.0) / sigma_h);
        const double box_radius = std::sqrt(3.0) * sigma_h;

        for (std::size_t ch = 0; ch < c; ++ch) {
            double* plane = planes.data() + ch * n;

            // Horizontal pass (all rows)
            for (std::size_t y = 0; y < h; ++y) {
                double* row = plane + y * w;
                std::copy(row, row + w, line_in.data());
                if (mode == DomainTransformMode::rf) {
                    dt_rf_1d(line_in.data(), d_x.data() + y * w, row, w, a, scratch);
                } else if (mode == DomainTransformMode::nc) {
                    dt_nc_1d(line_in.data(), ct_x.data() + y * w, row, w, box_radius, scratch);
                } else {
                    dt_ic_1d(line_in.data(), ct_x.data() + y * w, row, w, box_radius, scratch);
                }
            }

            // Vertical pass (all columns)
            for (std::size_t x = 0; x < w; ++x) {
                for (std::size_t y = 0; y < h; ++y) {
                    line_in[y] = plane[y * w + x];
                }
                if (mode == DomainTransformMode::rf) {
                    dt_rf_1d(line_in.data(), d_y.data() + x * h, line_out.data(), h, a, scratch);
                } else if (mode == DomainTransformMode::nc) {
                    dt_nc_1d(line_in.data(), ct_y.data() + x * h, line_out.data(), h, box_radius, scratch);
                } else {
                    dt_ic_1d(line_in.data(), ct_y.data() + x * h, line_out.data(), h, box_radius, scratch);
                }
                for (std::size_t y = 0; y < h; ++y) {
                    plane[y * w + x] = line_out[y];
                }
            }
        }
    }

    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t ch = 0; ch < c; ++ch) {
            dst[i * c + ch] = static_cast<T>(planes[ch * n + i]);
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Simoncelli Steerable Pyramid
// ---------------------------------------------------------------------------

inline double radial_low0(double r) {
    if (r <= 0.5) return 1.0;
    if (r >= 1.0) return 0.0;
    return std::cos(0.5 * kPi * std::log2(2.0 * r));
}

inline double radial_high0(double r) {
    if (r <= 0.5) return 0.0;
    if (r >= 1.0) return 1.0;
    return std::cos(0.5 * kPi * std::log2(r));
}

double angular_norm_constant(int k_orient) {
    // 2^(2*(K-1)) / (K * binom(2*(K-1), K-1))
    const int m = k_orient - 1;
    double binom = 1.0;
    for (int i = 1; i <= m; ++i) {
        binom = binom * static_cast<double>(m + i) / static_cast<double>(i);
    }
    const double pow4 = std::pow(4.0, static_cast<double>(m));
    return std::sqrt(pow4 / (static_cast<double>(k_orient) * binom));
}

} // namespace

DiffusionMethod parse_diffusion_method(const std::string& method) {
    const std::string key = to_lower_ascii(method);
    if (key == "pm_g1" || key == "g1") return DiffusionMethod::pm_g1;
    if (key == "pm_g2" || key == "g2") return DiffusionMethod::pm_g2;
    if (key == "ced" || key == "weickert") return DiffusionMethod::ced;
    throw std::invalid_argument("Unsupported anisotropic_diffusion method: '" + method + "'");
}

DiffusionScheme parse_diffusion_scheme(const std::string& scheme) {
    const std::string key = to_lower_ascii(scheme);
    if (key == "aos") return DiffusionScheme::aos;
    if (key == "explicit") return DiffusionScheme::explicit_scheme;
    throw std::invalid_argument("Unsupported anisotropic_diffusion scheme: '" + scheme + "'");
}

DomainTransformMode parse_domain_transform_mode(const std::string& mode) {
    const std::string key = to_lower_ascii(mode);
    if (key == "rf") return DomainTransformMode::rf;
    if (key == "nc") return DomainTransformMode::nc;
    if (key == "ic") return DomainTransformMode::ic;
    throw std::invalid_argument("Unsupported domain_transform mode: '" + mode + "'");
}

bool anisotropic_diffusion_into(
    const float* src,
    float* dst,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    DiffusionMethod method,
    double kappa,
    int num_iter,
    double tau,
    double sigma,
    double rho,
    DiffusionScheme scheme) {
    return anisotropic_diffusion_impl<float>(
        src, dst, height, width, channels, method, kappa, num_iter, tau, sigma, rho, scheme);
}

bool anisotropic_diffusion_into(
    const double* src,
    double* dst,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    DiffusionMethod method,
    double kappa,
    int num_iter,
    double tau,
    double sigma,
    double rho,
    DiffusionScheme scheme) {
    return anisotropic_diffusion_impl<double>(
        src, dst, height, width, channels, method, kappa, num_iter, tau, sigma, rho, scheme);
}

bool domain_transform_into(
    const float* src,
    float* dst,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double sigma_s,
    double sigma_r,
    int num_iter,
    DomainTransformMode mode,
    const float* guide,
    std::size_t guide_channels) {
    return domain_transform_impl<float>(
        src, dst, height, width, channels, sigma_s, sigma_r, num_iter, mode, guide, guide_channels);
}

bool domain_transform_into(
    const double* src,
    double* dst,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double sigma_s,
    double sigma_r,
    int num_iter,
    DomainTransformMode mode,
    const double* guide,
    std::size_t guide_channels) {
    return domain_transform_impl<double>(
        src, dst, height, width, channels, sigma_s, sigma_r, num_iter, mode, guide, guide_channels);
}

SteerablePyramidResult steerable_pyramid(
    const double* image,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    int num_scales,
    int num_orientations,
    bool return_reconstructed) {
    if (!image || height == 0 || width == 0 || channels == 0) {
        throw std::invalid_argument("steerable_pyramid requires a non-empty image");
    }
    if (num_scales < 1) {
        throw std::invalid_argument("steerable_pyramid num_scales must be >= 1");
    }
    if (num_orientations < 1) {
        throw std::invalid_argument("steerable_pyramid num_orientations must be >= 1");
    }

    const std::size_t n = height * width;
    for (std::size_t i = 0; i < n * channels; ++i) {
        if (!std::isfinite(image[i])) {
            throw std::invalid_argument("steerable_pyramid input contains non-finite values");
        }
    }

    SteerablePyramidResult res;
    res.height = height;
    res.width = width;
    res.channels = channels;
    res.num_scales = num_scales;
    res.num_orientations = num_orientations;
    res.highpass.resize(n * channels);
    res.lowpass.resize(n * channels);
    res.bands.resize(static_cast<std::size_t>(num_scales));
    for (int s = 0; s < num_scales; ++s) {
        res.bands[static_cast<std::size_t>(s)].assign(
            static_cast<std::size_t>(num_orientations),
            std::vector<double>(n * channels, 0.0));
    }
    if (return_reconstructed) {
        res.reconstructed.assign(n * channels, 0.0);
    }

    const std::array<std::size_t, 2> shape = {height, width};
    const std::span<const std::size_t> shape_span(shape);

    // Precompute frequency grid (radius r and angle theta)
    std::vector<double> freq_r(n);
    std::vector<double> freq_theta(n);
    const double half_h = 0.5 * static_cast<double>(height);
    const double half_w = 0.5 * static_cast<double>(width);

    for (std::size_t ky = 0; ky < height; ++ky) {
        const std::ptrdiff_t sy = (ky <= height / 2)
            ? static_cast<std::ptrdiff_t>(ky)
            : static_cast<std::ptrdiff_t>(ky) - static_cast<std::ptrdiff_t>(height);
        const double wy = static_cast<double>(sy) / half_h;
        for (std::size_t kx = 0; kx < width; ++kx) {
            const std::ptrdiff_t sx = (kx <= width / 2)
                ? static_cast<std::ptrdiff_t>(kx)
                : static_cast<std::ptrdiff_t>(kx) - static_cast<std::ptrdiff_t>(width);
            const double wx = static_cast<double>(sx) / half_w;
            const std::size_t idx = ky * width + kx;
            freq_r[idx] = std::hypot(wx, wy);
            freq_theta[idx] = std::atan2(wy, wx);
        }
    }

    // (-i)^(K-1) complex factor for Hermitian symmetry of oriented filters
    const int k_order = num_orientations - 1;
    std::complex<double> neg_i_pow(1.0, 0.0);
    switch (k_order % 4) {
        case 0: neg_i_pow = {1.0, 0.0}; break;
        case 1: neg_i_pow = {0.0, -1.0}; break;
        case 2: neg_i_pow = {-1.0, 0.0}; break;
        case 3: neg_i_pow = {0.0, 1.0}; break;
        default: break;
    }
    const double ang_gamma = angular_norm_constant(num_orientations);

    // Precompute filter masks in frequency domain
    std::vector<double> mask_hp(n);
    std::vector<double> mask_lp(n);
    for (std::size_t i = 0; i < n; ++i) {
        mask_hp[i] = radial_high0(freq_r[i]);
        const double scale_last = std::pow(2.0, static_cast<double>(num_scales));
        mask_lp[i] = radial_low0(scale_last * freq_r[i]);
    }

    std::vector<std::complex<double>> ang_masks(static_cast<std::size_t>(num_orientations) * n);
    for (int o = 0; o < num_orientations; ++o) {
        const double theta_k = kPi * static_cast<double>(o) / static_cast<double>(num_orientations);
        std::complex<double>* dst_ang = ang_masks.data() + static_cast<std::size_t>(o) * n;
        for (std::size_t i = 0; i < n; ++i) {
            const double c = std::cos(freq_theta[i] - theta_k);
            const double p = (k_order == 0) ? 1.0 : std::pow(c, static_cast<double>(k_order));
            dst_ang[i] = neg_i_pow * (ang_gamma * p);
        }
    }

    std::vector<std::complex<double>> spatial_c(n);
    std::vector<std::complex<double>> spec_in(n);
    std::vector<std::complex<double>> spec_band(n);
    std::vector<std::complex<double>> spatial_band(n);
    std::vector<std::complex<double>> spec_recon(n);

    for (std::size_t ch = 0; ch < channels; ++ch) {
        for (std::size_t i = 0; i < n; ++i) {
            spatial_c[i] = {image[i * channels + ch], 0.0};
        }
        fftn_into(spatial_c.data(), spec_in.data(), shape_span);

        if (return_reconstructed) {
            std::fill(spec_recon.begin(), spec_recon.end(), std::complex<double>(0.0, 0.0));
        }

        // Highpass residual
        for (std::size_t i = 0; i < n; ++i) {
            spec_band[i] = spec_in[i] * mask_hp[i];
        }
        ifftn_into(spec_band.data(), spatial_band.data(), shape_span);
        for (std::size_t i = 0; i < n; ++i) {
            res.highpass[i * channels + ch] = spatial_band[i].real();
        }
        if (return_reconstructed) {
            for (std::size_t i = 0; i < n; ++i) {
                spatial_c[i] = {res.highpass[i * channels + ch], 0.0};
            }
            fftn_into(spatial_c.data(), spec_band.data(), shape_span);
            for (std::size_t i = 0; i < n; ++i) {
                spec_recon[i] += spec_band[i] * mask_hp[i];
            }
        }

        // Bandpass scales and orientations
        for (int s = 0; s < num_scales; ++s) {
            const double mul_lo = std::pow(2.0, static_cast<double>(s));
            const double mul_hi = mul_lo * 2.0;
            for (int o = 0; o < num_orientations; ++o) {
                const std::complex<double>* ang = ang_masks.data() + static_cast<std::size_t>(o) * n;
                for (std::size_t i = 0; i < n; ++i) {
                    const double rad = radial_low0(mul_lo * freq_r[i]) * radial_high0(mul_hi * freq_r[i]);
                    spec_band[i] = spec_in[i] * (rad * ang[i]);
                }
                ifftn_into(spec_band.data(), spatial_band.data(), shape_span);
                auto& out_band = res.bands[static_cast<std::size_t>(s)][static_cast<std::size_t>(o)];
                for (std::size_t i = 0; i < n; ++i) {
                    out_band[i * channels + ch] = spatial_band[i].real();
                }

                if (return_reconstructed) {
                    for (std::size_t i = 0; i < n; ++i) {
                        spatial_c[i] = {out_band[i * channels + ch], 0.0};
                    }
                    fftn_into(spatial_c.data(), spec_band.data(), shape_span);
                    for (std::size_t i = 0; i < n; ++i) {
                        const double rad = radial_low0(mul_lo * freq_r[i]) * radial_high0(mul_hi * freq_r[i]);
                        spec_recon[i] += spec_band[i] * std::conj(rad * ang[i]);
                    }
                }
            }
        }

        // Lowpass residual
        for (std::size_t i = 0; i < n; ++i) {
            spec_band[i] = spec_in[i] * mask_lp[i];
        }
        ifftn_into(spec_band.data(), spatial_band.data(), shape_span);
        for (std::size_t i = 0; i < n; ++i) {
            res.lowpass[i * channels + ch] = spatial_band[i].real();
        }
        if (return_reconstructed) {
            for (std::size_t i = 0; i < n; ++i) {
                spatial_c[i] = {res.lowpass[i * channels + ch], 0.0};
            }
            fftn_into(spatial_c.data(), spec_band.data(), shape_span);
            for (std::size_t i = 0; i < n; ++i) {
                spec_recon[i] += spec_band[i] * mask_lp[i];
            }
            ifftn_into(spec_recon.data(), spatial_band.data(), shape_span);
            for (std::size_t i = 0; i < n; ++i) {
                res.reconstructed[i * channels + ch] = spatial_band[i].real();
            }
        }
    }

    return res;
}

} // namespace slimcv
