#include "slimcv/ecc.hpp"
#include "slimcv/fast_filters.hpp"
#include "slimcv/fft.hpp"
#include "slimcv/linalg.hpp"
#include "slimcv/phase_cross_correlation.hpp"
#include "slimcv/remap.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <numbers>
#include <vector>

namespace slimcv {
namespace {

inline std::size_t reflect101_idx(std::ptrdiff_t idx, std::size_t len) noexcept {
    if (len <= 1) return 0;
    std::ptrdiff_t n = static_cast<std::ptrdiff_t>(len);
    while (idx < 0 || idx >= n) {
        if (idx < 0) idx = -idx;
        if (idx >= n) idx = 2 * n - 2 - idx;
    }
    return static_cast<std::size_t>(idx);
}

struct GrayLevel {
    std::size_t h = 0;
    std::size_t w = 0;
    std::vector<double> data;
};

GrayLevel downsample_2x(const GrayLevel& src) {
    const std::size_t nh = (src.h + 1) / 2;
    const std::size_t nw = (src.w + 1) / 2;
    constexpr double kW[5] = {1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0};
    std::vector<double> tmp(src.h * nw, 0.0);
    for (std::size_t y = 0; y < src.h; ++y) {
        for (std::size_t ox = 0; ox < nw; ++ox) {
            const std::ptrdiff_t sx0 = static_cast<std::ptrdiff_t>(ox * 2);
            double acc = 0.0;
            for (int k = -2; k <= 2; ++k) {
                acc += kW[k + 2] * src.data[y * src.w + reflect101_idx(sx0 + k, src.w)];
            }
            tmp[y * nw + ox] = acc;
        }
    }
    GrayLevel dst{nh, nw, std::vector<double>(nh * nw, 0.0)};
    for (std::size_t oy = 0; oy < nh; ++oy) {
        const std::ptrdiff_t sy0 = static_cast<std::ptrdiff_t>(oy * 2);
        for (std::size_t ox = 0; ox < nw; ++ox) {
            double acc = 0.0;
            for (int k = -2; k <= 2; ++k) {
                acc += kW[k + 2] * tmp[reflect101_idx(sy0 + k, src.h) * nw + ox];
            }
            dst.data[oy * nw + ox] = acc;
        }
    }
    return dst;
}

void compute_gradients_packed(
    const std::vector<double>& img,
    std::size_t h,
    std::size_t w,
    std::vector<double>& packed_3ch) {
    packed_3ch.resize(h * w * 3);
    for (std::size_t y = 0; y < h; ++y) {
        const std::size_t ym = (y > 0) ? (y - 1) : 0;
        const std::size_t yp = (y + 1 < h) ? (y + 1) : (h - 1);
        const double dy_scale = (y > 0 && y + 1 < h) ? 0.5 : 1.0;
        for (std::size_t x = 0; x < w; ++x) {
            const std::size_t xm = (x > 0) ? (x - 1) : 0;
            const std::size_t xp = (x + 1 < w) ? (x + 1) : (w - 1);
            const double dx_scale = (x > 0 && x + 1 < w) ? 0.5 : 1.0;
            const std::size_t idx = y * w + x;
            packed_3ch[idx * 3 + 0] = img[idx];
            packed_3ch[idx * 3 + 1] = (img[y * w + xp] - img[y * w + xm]) * dx_scale;
            packed_3ch[idx * 3 + 2] = (img[yp * w + x] - img[ym * w + x]) * dy_scale;
        }
    }
}

void scale_warp_matrix(std::array<double, 9>& M, EccMotionType motion, double s_trans) noexcept {
    M[2] *= s_trans;
    M[5] *= s_trans;
    if (motion == EccMotionType::homography && s_trans != 0.0) {
        M[6] /= s_trans;
        M[7] /= s_trans;
    }
}

void compute_warp_maps(
    const std::array<double, 9>& M,
    EccMotionType motion,
    std::size_t tmpl_h,
    std::size_t tmpl_w,
    std::vector<double>& map_y,
    std::vector<double>& map_x) {
    const std::size_t n = tmpl_h * tmpl_w;
    map_y.resize(n);
    map_x.resize(n);
    const bool is_h = (motion == EccMotionType::homography);
    for (std::size_t y = 0; y < tmpl_h; ++y) {
        const double yd = static_cast<double>(y);
        for (std::size_t x = 0; x < tmpl_w; ++x) {
            const double xd = static_cast<double>(x);
            const std::size_t idx = y * tmpl_w + x;
            double xp = M[0] * xd + M[1] * yd + M[2];
            double yp = M[3] * xd + M[4] * yd + M[5];
            if (is_h) {
                const double den = M[6] * xd + M[7] * yd + M[8];
                if (std::abs(den) > 1e-12) {
                    xp /= den;
                    yp /= den;
                } else {
                    xp = -1.0;
                    yp = -1.0;
                }
            }
            map_x[idx] = xp;
            map_y[idx] = yp;
        }
    }
}

double evaluate_ecc_score(
    const std::vector<double>& tmpl,
    std::size_t tmpl_h,
    std::size_t tmpl_w,
    const std::vector<double>& in_img,
    std::size_t in_h,
    std::size_t in_w,
    const std::array<double, 9>& M,
    EccMotionType motion,
    std::vector<double>& map_y,
    std::vector<double>& map_x,
    std::vector<double>& warped) {
    compute_warp_maps(M, motion, tmpl_h, tmpl_w, map_y, map_x);
    warped.resize(tmpl_h * tmpl_w);
    RemapOptions opts;
    opts.order = RemapOrder::cubic;
    opts.border = GaussianBorder::constant;
    opts.cval = 0.0;
    opts.prefilter = false;
    if (!remap_2d_into(in_img.data(), map_y.data(), map_x.data(), warped.data(),
                       PixelType::float64, PixelType::float64, PixelType::float64,
                       in_h, in_w, 1, tmpl_h, tmpl_w, opts)) {
        return -1.0;
    }

    const double max_x = static_cast<double>(in_w - 1);
    const double max_y = static_cast<double>(in_h - 1);
    double sum_t = 0.0;
    double sum_w = 0.0;
    std::size_t valid = 0;
    const std::size_t n = tmpl_h * tmpl_w;
    for (std::size_t i = 0; i < n; ++i) {
        if (map_x[i] >= 0.0 && map_x[i] <= max_x && map_y[i] >= 0.0 && map_y[i] <= max_y) {
            sum_t += tmpl[i];
            sum_w += warped[i];
            ++valid;
        }
    }
    if (valid < 16) return -1.0;

    const double mean_t = sum_t / static_cast<double>(valid);
    const double mean_w = sum_w / static_cast<double>(valid);
    double num = 0.0;
    double nt2 = 0.0;
    double nw2 = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        if (map_x[i] >= 0.0 && map_x[i] <= max_x && map_y[i] >= 0.0 && map_y[i] <= max_y) {
            const double dt = tmpl[i] - mean_t;
            const double dw = warped[i] - mean_w;
            num += dt * dw;
            nt2 += dt * dt;
            nw2 += dw * dw;
        }
    }
    if (nt2 <= 1e-24 || nw2 <= 1e-24) return 0.0;
    return num / std::sqrt(nt2 * nw2);
}

void apply_param_step(
    std::array<double, 9>& M,
    EccMotionType motion,
    const double* dp,
    double alpha,
    double& theta_state) noexcept {
    switch (motion) {
        case EccMotionType::translation:
            M[2] += alpha * dp[0];
            M[5] += alpha * dp[1];
            break;
        case EccMotionType::euclidean:
            theta_state += alpha * dp[0];
            M[0] = std::cos(theta_state);
            M[1] = -std::sin(theta_state);
            M[2] += alpha * dp[1];
            M[3] = std::sin(theta_state);
            M[4] = std::cos(theta_state);
            M[5] += alpha * dp[2];
            break;
        case EccMotionType::affine:
            M[0] += alpha * dp[0];
            M[1] += alpha * dp[1];
            M[2] += alpha * dp[2];
            M[3] += alpha * dp[3];
            M[4] += alpha * dp[4];
            M[5] += alpha * dp[5];
            break;
        case EccMotionType::homography:
            M[0] += alpha * dp[0];
            M[1] += alpha * dp[1];
            M[2] += alpha * dp[2];
            M[3] += alpha * dp[3];
            M[4] += alpha * dp[4];
            M[5] += alpha * dp[5];
            M[6] += alpha * dp[6];
            M[7] += alpha * dp[7];
            M[8] = 1.0;
            break;
    }
}

void run_ecc_level(
    const std::vector<double>& tmpl,
    std::size_t tmpl_h,
    std::size_t tmpl_w,
    const std::vector<double>& in_img,
    std::size_t in_h,
    std::size_t in_w,
    EccMotionType motion,
    int max_iters,
    double eps,
    std::array<double, 9>& M,
    double& out_cc,
    int& out_iters,
    bool& out_converged) {
    std::vector<double> in_packed;
    compute_gradients_packed(in_img, in_h, in_w, in_packed);

    std::size_t n_params = 6;
    if (motion == EccMotionType::translation) n_params = 2;
    else if (motion == EccMotionType::euclidean) n_params = 3;
    else if (motion == EccMotionType::homography) n_params = 8;

    double theta_state = (motion == EccMotionType::euclidean) ? std::atan2(M[3], M[0]) : 0.0;

    const std::size_t n = tmpl_h * tmpl_w;
    std::vector<double> map_y(n);
    std::vector<double> map_x(n);
    std::vector<double> warped_packed(n * 3);
    std::vector<double> warped_single(n);
    std::vector<std::uint8_t> valid_mask(n);

    std::vector<double> j_sum(n_params);
    std::vector<double> j_mean(n_params);
    std::vector<double> j_row(n_params);
    std::vector<double> G(n_params * n_params);
    std::vector<double> L(n_params * n_params);
    std::vector<double> rhs(n_params * 2);
    std::vector<double> sol(n_params * 2);
    std::vector<double> dp(n_params);
    std::vector<double> jt_vec(n_params);
    std::vector<double> jw_vec(n_params);

    RemapOptions opts;
    opts.order = RemapOrder::cubic;
    opts.border = GaussianBorder::constant;
    opts.cval = 0.0;
    opts.prefilter = false;

    const double max_x = static_cast<double>(in_w - 1);
    const double max_y = static_cast<double>(in_h - 1);

    double prev_cc = -1.0;
    out_converged = false;
    out_iters = 0;

    for (int iter = 0; iter < max_iters; ++iter) {
        out_iters = iter + 1;
        compute_warp_maps(M, motion, tmpl_h, tmpl_w, map_y, map_x);
        if (!remap_2d_into(in_packed.data(), map_y.data(), map_x.data(), warped_packed.data(),
                           PixelType::float64, PixelType::float64, PixelType::float64,
                           in_h, in_w, 3, tmpl_h, tmpl_w, opts)) {
            break;
        }

        std::size_t valid_count = 0;
        double sum_t = 0.0;
        double sum_w = 0.0;
        std::fill(j_sum.begin(), j_sum.end(), 0.0);

        for (std::size_t y = 0; y < tmpl_h; ++y) {
            const double yd = static_cast<double>(y);
            for (std::size_t x = 0; x < tmpl_w; ++x) {
                const std::size_t idx = y * tmpl_w + x;
                const double xp = map_x[idx];
                const double yp = map_y[idx];
                if (xp < 0.0 || xp > max_x || yp < 0.0 || yp > max_y) {
                    valid_mask[idx] = 0;
                    continue;
                }
                valid_mask[idx] = 1;
                ++valid_count;
                sum_t += tmpl[idx];
                sum_w += warped_packed[idx * 3 + 0];

                const double ix = warped_packed[idx * 3 + 1];
                const double iy = warped_packed[idx * 3 + 2];
                const double xd = static_cast<double>(x);

                if (motion == EccMotionType::translation) {
                    j_sum[0] += ix;
                    j_sum[1] += iy;
                } else if (motion == EccMotionType::euclidean) {
                    const double s = std::sin(theta_state);
                    const double c = std::cos(theta_state);
                    const double dx_dth = -xd * s - yd * c;
                    const double dy_dth = xd * c - yd * s;
                    j_sum[0] += ix * dx_dth + iy * dy_dth;
                    j_sum[1] += ix;
                    j_sum[2] += iy;
                } else if (motion == EccMotionType::affine) {
                    j_sum[0] += ix * xd;
                    j_sum[1] += ix * yd;
                    j_sum[2] += ix;
                    j_sum[3] += iy * xd;
                    j_sum[4] += iy * yd;
                    j_sum[5] += iy;
                } else {
                    const double den = M[6] * xd + M[7] * yd + M[8];
                    const double inv_den = (std::abs(den) > 1e-12) ? (1.0 / den) : 0.0;
                    j_sum[0] += ix * xd * inv_den;
                    j_sum[1] += ix * yd * inv_den;
                    j_sum[2] += ix * inv_den;
                    j_sum[3] += iy * xd * inv_den;
                    j_sum[4] += iy * yd * inv_den;
                    j_sum[5] += iy * inv_den;
                    const double g_proj = (ix * xp + iy * yp) * inv_den;
                    j_sum[6] -= xd * g_proj;
                    j_sum[7] -= yd * g_proj;
                }
            }
        }

        if (valid_count < n_params + 8) {
            break;
        }

        const double inv_v = 1.0 / static_cast<double>(valid_count);
        const double mean_t = sum_t * inv_v;
        const double mean_w = sum_w * inv_v;
        for (std::size_t k = 0; k < n_params; ++k) {
            j_mean[k] = j_sum[k] * inv_v;
        }

        std::fill(G.begin(), G.end(), 0.0);
        std::fill(jt_vec.begin(), jt_vec.end(), 0.0);
        std::fill(jw_vec.begin(), jw_vec.end(), 0.0);
        double nt2 = 0.0;
        double nw2 = 0.0;
        double tw = 0.0;

        for (std::size_t y = 0; y < tmpl_h; ++y) {
            const double yd = static_cast<double>(y);
            for (std::size_t x = 0; x < tmpl_w; ++x) {
                const std::size_t idx = y * tmpl_w + x;
                if (!valid_mask[idx]) continue;

                const double dt = tmpl[idx] - mean_t;
                const double dw = warped_packed[idx * 3 + 0] - mean_w;
                nt2 += dt * dt;
                nw2 += dw * dw;
                tw += dt * dw;

                const double ix = warped_packed[idx * 3 + 1];
                const double iy = warped_packed[idx * 3 + 2];
                const double xd = static_cast<double>(x);

                if (motion == EccMotionType::translation) {
                    j_row[0] = ix - j_mean[0];
                    j_row[1] = iy - j_mean[1];
                } else if (motion == EccMotionType::euclidean) {
                    const double s = std::sin(theta_state);
                    const double c = std::cos(theta_state);
                    const double dx_dth = -xd * s - yd * c;
                    const double dy_dth = xd * c - yd * s;
                    j_row[0] = (ix * dx_dth + iy * dy_dth) - j_mean[0];
                    j_row[1] = ix - j_mean[1];
                    j_row[2] = iy - j_mean[2];
                } else if (motion == EccMotionType::affine) {
                    j_row[0] = ix * xd - j_mean[0];
                    j_row[1] = ix * yd - j_mean[1];
                    j_row[2] = ix - j_mean[2];
                    j_row[3] = iy * xd - j_mean[3];
                    j_row[4] = iy * yd - j_mean[4];
                    j_row[5] = iy - j_mean[5];
                } else {
                    const double xp = map_x[idx];
                    const double yp = map_y[idx];
                    const double den = M[6] * xd + M[7] * yd + M[8];
                    const double inv_den = (std::abs(den) > 1e-12) ? (1.0 / den) : 0.0;
                    j_row[0] = ix * xd * inv_den - j_mean[0];
                    j_row[1] = ix * yd * inv_den - j_mean[1];
                    j_row[2] = ix * inv_den - j_mean[2];
                    j_row[3] = iy * xd * inv_den - j_mean[3];
                    j_row[4] = iy * yd * inv_den - j_mean[4];
                    j_row[5] = iy * inv_den - j_mean[5];
                    const double g_proj = (ix * xp + iy * yp) * inv_den;
                    j_row[6] = -xd * g_proj - j_mean[6];
                    j_row[7] = -yd * g_proj - j_mean[7];
                }

                for (std::size_t r = 0; r < n_params; ++r) {
                    const double jr = j_row[r];
                    jt_vec[r] += jr * dt;
                    jw_vec[r] += jr * dw;
                    for (std::size_t c = r; c < n_params; ++c) {
                        G[r * n_params + c] += jr * j_row[c];
                    }
                }
            }
        }

        if (nt2 <= 1e-24 || nw2 <= 1e-24) {
            out_cc = 0.0;
            break;
        }
        const double cur_cc = tw / std::sqrt(nt2 * nw2);
        out_cc = cur_cc;

        if (iter > 0 && std::abs(cur_cc - prev_cc) < eps) {
            out_converged = true;
            break;
        }
        prev_cc = cur_cc;

        // Symmetrize G and add tiny ridge for numerical robustness
        double trace_g = 0.0;
        for (std::size_t r = 0; r < n_params; ++r) {
            trace_g += G[r * n_params + r];
            for (std::size_t c = 0; c < r; ++c) {
                G[r * n_params + c] = G[c * n_params + r];
            }
        }
        const double ridge = 1e-10 * std::max(1.0, trace_g / static_cast<double>(n_params));
        for (std::size_t r = 0; r < n_params; ++r) {
            G[r * n_params + r] += ridge;
            rhs[r * 2 + 0] = jt_vec[r];
            rhs[r * 2 + 1] = jw_vec[r];
        }

        bool solved = linalg::cholesky(G.data(), n_params, L.data(), false) &&
                      linalg::cholesky_solve(L.data(), n_params, rhs.data(), 2, sol.data());
        if (!solved) {
            solved = linalg::lstsq(G.data(), n_params, n_params, rhs.data(), 2, sol.data());
        }
        if (!solved) {
            break;
        }

        // Compute closed-form Evangelidis-Psarakis Lagrange multiplier lambda
        double w_proj2 = 0.0;
        double tw_proj = 0.0;
        double t_proj2 = 0.0;
        for (std::size_t r = 0; r < n_params; ++r) {
            const double gt_r = sol[r * 2 + 0];
            const double gw_r = sol[r * 2 + 1];
            w_proj2 += jw_vec[r] * gw_r;
            tw_proj += jt_vec[r] * gw_r;
            t_proj2 += jt_vec[r] * gt_r;
        }

        const double num = nw2 - w_proj2;
        const double den = tw - tw_proj;
        double lambda = 0.0;
        if (den > 1e-12 * std::sqrt(nt2 * nw2)) {
            lambda = num / den;
        } else {
            // Fallback when initial overlap correlation is negative or near-orthogonal
            const double nt = std::sqrt(nt2);
            const double nw = std::sqrt(nw2);
            lambda = nw / nt;
            if (t_proj2 > 0.0 && tw < 0.0) {
                lambda = std::max(lambda, 1.0);
            }
        }

        double max_step = 0.0;
        for (std::size_t r = 0; r < n_params; ++r) {
            dp[r] = lambda * sol[r * 2 + 0] - sol[r * 2 + 1];
            max_step = std::max(max_step, std::abs(dp[r]));
        }
        if (!std::isfinite(max_step) || max_step == 0.0) {
            break;
        }

        // Backtracking line search to guarantee monotonic ECC improvement
        const std::array<double, 9> M_saved = M;
        const double theta_saved = theta_state;
        double alpha = 1.0;
        bool accepted = false;
        for (int ls = 0; ls < 5; ++ls) {
            M = M_saved;
            theta_state = theta_saved;
            apply_param_step(M, motion, dp.data(), alpha, theta_state);
            const double cand_cc = evaluate_ecc_score(
                tmpl, tmpl_h, tmpl_w, in_img, in_h, in_w, M, motion, map_y, map_x, warped_single);
            if (cand_cc >= cur_cc - 1e-12) {
                accepted = true;
                out_cc = cand_cc;
                break;
            }
            alpha *= 0.5;
        }
        if (!accepted) {
            M = M_saved;
            break;
        }

        if (max_step * alpha < eps * 0.1) {
            out_converged = true;
            break;
        }
    }
}

template <typename T>
bool find_transform_ecc_impl(
    const T* template_image,
    std::size_t tmpl_h,
    std::size_t tmpl_w,
    const T* input_image,
    std::size_t in_h,
    std::size_t in_w,
    EccMotionType motion_type,
    int max_iters,
    double eps,
    int gauss_filt_size,
    const double* init_warp,
    EccResult& result) {
    if (!template_image || !input_image) return false;
    if (tmpl_h < 4 || tmpl_w < 4 || in_h < 4 || in_w < 4) return false;
    if (max_iters < 1 || !std::isfinite(eps) || eps < 0.0) return false;

    std::array<double, 9> M{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    if (init_warp) {
        const std::size_t n_copy = (motion_type == EccMotionType::homography) ? 9 : 6;
        for (std::size_t i = 0; i < n_copy; ++i) {
            if (!std::isfinite(init_warp[i])) return false;
            M[i] = init_warp[i];
        }
        if (motion_type == EccMotionType::homography) {
            if (std::abs(M[8]) < 1e-12) return false;
            const double inv_h22 = 1.0 / M[8];
            for (double& v : M) v *= inv_h22;
        }
    }

    const std::size_t tmpl_n = tmpl_h * tmpl_w;
    const std::size_t in_n = in_h * in_w;
    std::vector<double> tmpl_d(tmpl_n);
    std::vector<double> in_d(in_n);
    for (std::size_t i = 0; i < tmpl_n; ++i) {
        if (!std::isfinite(template_image[i])) return false;
        tmpl_d[i] = static_cast<double>(template_image[i]);
    }
    for (std::size_t i = 0; i < in_n; ++i) {
        if (!std::isfinite(input_image[i])) return false;
        in_d[i] = static_cast<double>(input_image[i]);
    }

    if (gauss_filt_size > 1 && std::min({tmpl_h, tmpl_w, in_h, in_w}) >= 8) {
        const double sigma = 0.3 * (static_cast<double>(gauss_filt_size - 1) * 0.5 - 1.0) + 0.8;
        if (sigma > 0.0) {
            std::vector<double> tmpl_s(tmpl_n);
            std::vector<double> in_s(in_n);
            const std::size_t t_sh[2] = {tmpl_h, tmpl_w};
            const std::size_t i_sh[2] = {in_h, in_w};
            const double sigmas[2] = {sigma, sigma};
            if (gaussian_iir_into(tmpl_d.data(), tmpl_s.data(), PixelType::float64, PixelType::float64, t_sh, sigmas)) {
                tmpl_d = std::move(tmpl_s);
            }
            if (gaussian_iir_into(in_d.data(), in_s.data(), PixelType::float64, PixelType::float64, i_sh, sigmas)) {
                in_d = std::move(in_s);
            }
        }
    }

    // Build multi-scale Gaussian pyramid while dimensions >= 64 (max 4 levels)
    std::vector<GrayLevel> tmpl_pyr;
    std::vector<GrayLevel> in_pyr;
    tmpl_pyr.push_back({tmpl_h, tmpl_w, std::move(tmpl_d)});
    in_pyr.push_back({in_h, in_w, std::move(in_d)});

    while (tmpl_pyr.size() < 4 &&
           std::min(tmpl_pyr.back().h, tmpl_pyr.back().w) >= 64 &&
           std::min(in_pyr.back().h, in_pyr.back().w) >= 64) {
        tmpl_pyr.push_back(downsample_2x(tmpl_pyr.back()));
        in_pyr.push_back(downsample_2x(in_pyr.back()));
    }

    const std::size_t levels = tmpl_pyr.size();
    if (levels > 1) {
        const double scale_down = 1.0 / static_cast<double>(1ULL << (levels - 1));
        scale_warp_matrix(M, motion_type, scale_down);
    }

    double cc = 0.0;
    int iters = 0;
    bool converged = false;

    for (std::size_t lvl = levels; lvl-- > 0;) {
        const int lvl_iters = (lvl == 0) ? max_iters : std::max(15, max_iters / 2);
        const double lvl_eps = (lvl == 0) ? eps : std::max(eps, 1e-4);
        run_ecc_level(
            tmpl_pyr[lvl].data, tmpl_pyr[lvl].h, tmpl_pyr[lvl].w,
            in_pyr[lvl].data, in_pyr[lvl].h, in_pyr[lvl].w,
            motion_type, lvl_iters, lvl_eps, M, cc, iters, converged);
        if (lvl > 0) {
            scale_warp_matrix(M, motion_type, 2.0);
        }
    }

    result.cc = cc;
    result.warp_matrix = M;
    result.iterations = iters;
    result.converged = converged;
    return true;
}

template <typename T>
bool fourier_mellin_impl(
    const T* ref,
    const T* mov,
    std::size_t height,
    std::size_t width,
    FourierMellinResult& result) {
    if (!ref || !mov || height < 8 || width < 8) return false;
    const std::size_t n = height * width;

    double mean_r = 0.0;
    double mean_m = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(ref[i]) || !std::isfinite(mov[i])) return false;
        mean_r += static_cast<double>(ref[i]);
        mean_m += static_cast<double>(mov[i]);
    }
    mean_r /= static_cast<double>(n);
    mean_m /= static_cast<double>(n);

    // Build 2D Hann window and zero-mean windowed buffers
    const double pi = std::numbers::pi;
    std::vector<double> wy(height);
    std::vector<double> wx(width);
    for (std::size_t y = 0; y < height; ++y) {
        wy[y] = 0.5 * (1.0 - std::cos(2.0 * pi * static_cast<double>(y) / static_cast<double>(height - 1)));
    }
    for (std::size_t x = 0; x < width; ++x) {
        wx[x] = 0.5 * (1.0 - std::cos(2.0 * pi * static_cast<double>(x) / static_cast<double>(width - 1)));
    }

    std::vector<double> ref_zm(n);
    std::vector<double> mov_zm(n);
    std::vector<std::complex<double>> ref_c(n);
    std::vector<std::complex<double>> mov_c(n);
    for (std::size_t y = 0; y < height; ++y) {
        for (std::size_t x = 0; x < width; ++x) {
            const std::size_t idx = y * width + x;
            const double w = wy[y] * wx[x];
            const double r_val = (static_cast<double>(ref[idx]) - mean_r) * w;
            const double m_val = (static_cast<double>(mov[idx]) - mean_m) * w;
            ref_zm[idx] = r_val;
            mov_zm[idx] = m_val;
            ref_c[idx] = std::complex<double>(r_val, 0.0);
            mov_c[idx] = std::complex<double>(m_val, 0.0);
        }
    }

    const std::size_t shape[2] = {height, width};
    std::vector<std::complex<double>> f_ref(n);
    std::vector<std::complex<double>> f_mov(n);
    fftn_into(ref_c.data(), f_ref.data(), shape);
    fftn_into(mov_c.data(), f_mov.data(), shape);

    // Centered isotropic log-magnitude spectra (DC suppressed, inscribed circle tapered)
    std::vector<double> mag_ref(n, 0.0);
    std::vector<double> mag_mov(n, 0.0);
    const std::size_t hy = height / 2;
    const std::size_t hx = width / 2;
    const double cy = static_cast<double>(hy);
    const double cx = static_cast<double>(hx);
    const double r_outer = 0.48 * static_cast<double>(std::min(height, width));

    for (std::size_t y = 0; y < height; ++y) {
        const std::size_t sy = (y + hy) % height;
        const double dy = static_cast<double>(sy) - cy;
        for (std::size_t x = 0; x < width; ++x) {
            const std::size_t sx = (x + hx) % width;
            const double dx = static_cast<double>(sx) - cx;
            const double r = std::hypot(dx, dy);
            double w = 1.0 - std::exp(-(r * r) / 4.0);
            if (r > r_outer * 0.85) {
                const double t = std::clamp((r - r_outer * 0.85) / (r_outer * 0.15), 0.0, 1.0);
                w *= 0.5 * (1.0 + std::cos(pi * t));
            }
            const std::size_t src_idx = y * width + x;
            const std::size_t dst_idx = sy * width + sx;
            mag_ref[dst_idx] = w * std::log1p(std::abs(f_ref[src_idx]));
            mag_mov[dst_idx] = w * std::log1p(std::abs(f_mov[src_idx]));
        }
    }

    // Log-polar resampling over theta in [0, pi) and log(rho)
    constexpr std::size_t kNTheta = 360;
    constexpr std::size_t kNRho = 256;
    const double rho_min = 1.5;
    const double rho_max = std::max(3.0, r_outer);
    const double d_logrho = std::log(rho_max / rho_min) / static_cast<double>(kNRho - 1);
    const double d_theta = pi / static_cast<double>(kNTheta);

    std::vector<double> map_y(kNTheta * kNRho);
    std::vector<double> map_x(kNTheta * kNRho);
    for (std::size_t it = 0; it < kNTheta; ++it) {
        const double theta = static_cast<double>(it) * d_theta;
        const double st = std::sin(theta);
        const double ct = std::cos(theta);
        for (std::size_t ir = 0; ir < kNRho; ++ir) {
            const double rho = rho_min * std::exp(static_cast<double>(ir) * d_logrho);
            const std::size_t idx = it * kNRho + ir;
            map_y[idx] = cy + rho * st;
            map_x[idx] = cx + rho * ct;
        }
    }

    std::vector<double> lp_ref(kNTheta * kNRho);
    std::vector<double> lp_mov(kNTheta * kNRho);
    RemapOptions lp_opts;
    lp_opts.order = RemapOrder::linear;
    lp_opts.border = GaussianBorder::constant;
    lp_opts.cval = 0.0;
    lp_opts.prefilter = false;

    if (!remap_2d_into(mag_ref.data(), map_y.data(), map_x.data(), lp_ref.data(),
                       PixelType::float64, PixelType::float64, PixelType::float64,
                       height, width, 1, kNTheta, kNRho, lp_opts) ||
        !remap_2d_into(mag_mov.data(), map_y.data(), map_x.data(), lp_mov.data(),
                       PixelType::float64, PixelType::float64, PixelType::float64,
                       height, width, 1, kNTheta, kNRho, lp_opts)) {
        return false;
    }

    // Apply radial taper & zero-mean to log-polar maps so non-periodic rho axis does not wrap-artifact
    double lp_mean_r = 0.0;
    double lp_mean_m = 0.0;
    for (std::size_t it = 0; it < kNTheta; ++it) {
        for (std::size_t ir = 0; ir < kNRho; ++ir) {
            const double u = static_cast<double>(ir) / static_cast<double>(kNRho - 1);
            double wr = 1.0;
            if (u < 0.1) wr = 0.5 * (1.0 - std::cos(pi * u / 0.1));
            else if (u > 0.9) wr = 0.5 * (1.0 + std::cos(pi * (u - 0.9) / 0.1));
            const std::size_t idx = it * kNRho + ir;
            lp_ref[idx] *= wr;
            lp_mov[idx] *= wr;
            lp_mean_r += lp_ref[idx];
            lp_mean_m += lp_mov[idx];
        }
    }
    lp_mean_r /= static_cast<double>(kNTheta * kNRho);
    lp_mean_m /= static_cast<double>(kNTheta * kNRho);
    for (std::size_t i = 0; i < kNTheta * kNRho; ++i) {
        lp_ref[i] -= lp_mean_r;
        lp_mov[i] -= lp_mean_m;
    }

    // Cross-correlate zero-mean log-polar maps with regularized cross-power spectrum
    const std::size_t lp_shape[2] = {kNTheta, kNRho};
    const std::size_t lp_half = kNRho / 2 + 1;
    std::vector<std::complex<double>> lp_fr(kNTheta * lp_half);
    std::vector<std::complex<double>> lp_fm(kNTheta * lp_half);
    rfftn_into(lp_ref.data(), lp_fr.data(), lp_shape);
    rfftn_into(lp_mov.data(), lp_fm.data(), lp_shape);

    double max_cp = 0.0;
    for (std::size_t i = 0; i < kNTheta * lp_half; ++i) {
        lp_fr[i] *= std::conj(lp_fm[i]);
        max_cp = std::max(max_cp, std::abs(lp_fr[i]));
    }
    if (max_cp <= 1e-24) {
        return false;
    }
    const double cp_reg = 0.02 * max_cp;
    for (std::size_t i = 0; i < kNTheta * lp_half; ++i) {
        lp_fr[i] /= (std::abs(lp_fr[i]) + cp_reg);
    }

    std::vector<double> lp_corr(kNTheta * kNRho);
    irfftn_into(lp_fr.data(), lp_corr.data(), lp_shape);

    std::size_t best_it = 0;
    std::size_t best_ir = 0;
    double best_corr = -std::numeric_limits<double>::infinity();
    for (std::size_t it = 0; it < kNTheta; ++it) {
        for (std::size_t ir = 0; ir < kNRho; ++ir) {
            const double v = lp_corr[it * kNRho + ir];
            if (v > best_corr) {
                best_corr = v;
                best_it = it;
                best_ir = ir;
            }
        }
    }

    // Parabolic subpixel refinement along periodic theta and rho
    auto wrap_shift = [](double idx, std::size_t len) -> double {
        const double half_len = 0.5 * static_cast<double>(len);
        return (idx > half_len) ? (idx - static_cast<double>(len)) : idx;
    };
    const std::size_t it_m = (best_it + kNTheta - 1) % kNTheta;
    const std::size_t it_p = (best_it + 1) % kNTheta;
    const double denom_t = 2.0 * (lp_corr[it_m * kNRho + best_ir] - 2.0 * best_corr + lp_corr[it_p * kNRho + best_ir]);
    const double sub_t = (std::abs(denom_t) > 1e-18)
        ? std::clamp((lp_corr[it_m * kNRho + best_ir] - lp_corr[it_p * kNRho + best_ir]) / denom_t, -0.5, 0.5)
        : 0.0;

    double sub_r = 0.0;
    if (best_ir > 0 && best_ir + 1 < kNRho) {
        const double denom_r = 2.0 * (lp_corr[best_it * kNRho + (best_ir - 1)] - 2.0 * best_corr + lp_corr[best_it * kNRho + (best_ir + 1)]);
        if (std::abs(denom_r) > 1e-18) {
            sub_r = std::clamp((lp_corr[best_it * kNRho + (best_ir - 1)] - lp_corr[best_it * kNRho + (best_ir + 1)]) / denom_r, -0.5, 0.5);
        }
    }

    const double lp_shift_theta = wrap_shift(static_cast<double>(best_it) + sub_t, kNTheta);
    const double lp_shift_rho = wrap_shift(static_cast<double>(best_ir) + sub_r, kNRho);

    PhaseCorrelationOptions pc_opts;
    pc_opts.upsample_factor = 16;
    pc_opts.normalize_phase = false;

    double scale = std::exp(lp_shift_rho * d_logrho);
    if (!std::isfinite(scale) || scale <= 0.05 || scale >= 20.0) {
        scale = 1.0;
    }
    double base_angle = -lp_shift_theta * d_theta;
    while (base_angle <= -0.5 * pi) base_angle += pi;
    while (base_angle > 0.5 * pi) base_angle -= pi;

    // Disambiguate 180-degree ambiguity (base_angle vs base_angle + pi) & recover translation
    const double img_cy = 0.5 * static_cast<double>(height - 1);
    const double img_cx = 0.5 * static_cast<double>(width - 1);

    std::vector<double> wmap_y(n);
    std::vector<double> wmap_x(n);
    std::vector<double> mov_derot(n);
    std::vector<double> mov_aligned(n);

    double best_score = -std::numeric_limits<double>::infinity();
    double best_angle = base_angle;
    std::array<double, 2> best_shift{0.0, 0.0};

    for (int k = 0; k < 2; ++k) {
        const double alpha = (k == 0) ? base_angle : (base_angle + pi);
        const double ca = scale * std::cos(alpha);
        const double sa = scale * std::sin(alpha);
        for (std::size_t y = 0; y < height; ++y) {
            const double dy = static_cast<double>(y) - img_cy;
            for (std::size_t x = 0; x < width; ++x) {
                const double dx = static_cast<double>(x) - img_cx;
                const std::size_t idx = y * width + x;
                wmap_x[idx] = ca * dx - sa * dy + img_cx;
                wmap_y[idx] = sa * dx + ca * dy + img_cy;
            }
        }
        if (!remap_2d_into(mov_zm.data(), wmap_y.data(), wmap_x.data(), mov_derot.data(),
                           PixelType::float64, PixelType::float64, PixelType::float64,
                           height, width, 1, height, width, lp_opts)) {
            continue;
        }

        PhaseCorrelationResult<double> t_res{};
        if (!phase_cross_correlation(ref_zm.data(), mov_derot.data(), height, width, pc_opts, t_res)) {
            continue;
        }

        // Evaluate direct zero-mean NCC after applying recovered shift to mov_derot
        const double sy = t_res.shift[0];
        const double sx = t_res.shift[1];
        for (std::size_t y = 0; y < height; ++y) {
            for (std::size_t x = 0; x < width; ++x) {
                const std::size_t idx = y * width + x;
                wmap_y[idx] = static_cast<double>(y) - sy;
                wmap_x[idx] = static_cast<double>(x) - sx;
            }
        }
        if (!remap_2d_into(mov_derot.data(), wmap_y.data(), wmap_x.data(), mov_aligned.data(),
                           PixelType::float64, PixelType::float64, PixelType::float64,
                           height, width, 1, height, width, lp_opts)) {
            continue;
        }

        double dot = 0.0, nr2 = 0.0, nm2 = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            dot += ref_zm[i] * mov_aligned[i];
            nr2 += ref_zm[i] * ref_zm[i];
            nm2 += mov_aligned[i] * mov_aligned[i];
        }
        const double ncc = (nr2 > 1e-24 && nm2 > 1e-24) ? (dot / std::sqrt(nr2 * nm2)) : -1.0;
        if (ncc > best_score) {
            best_score = ncc;
            best_angle = alpha;
            best_shift = t_res.shift;
        }
    }

    if (!std::isfinite(best_score)) {
        return false;
    }

    double angle_deg = best_angle * (180.0 / pi);
    while (angle_deg <= -180.0) angle_deg += 360.0;
    while (angle_deg > 180.0) angle_deg -= 360.0;

    const double ca = scale * std::cos(best_angle);
    const double sa = scale * std::sin(best_angle);
    const double tx = img_cx - ca * (img_cx + best_shift[1]) + sa * (img_cy + best_shift[0]);
    const double ty = img_cy - sa * (img_cx + best_shift[1]) - ca * (img_cy + best_shift[0]);

    result.angle = angle_deg;
    result.scale = scale;
    result.shift = best_shift;
    result.matrix = {ca, -sa, tx, sa, ca, ty};
    return true;
}

} // namespace

bool find_transform_ecc(
    const double* template_image,
    std::size_t tmpl_h,
    std::size_t tmpl_w,
    const double* input_image,
    std::size_t in_h,
    std::size_t in_w,
    EccMotionType motion_type,
    int max_iters,
    double eps,
    int gauss_filt_size,
    const double* init_warp,
    EccResult& result) {
    return find_transform_ecc_impl<double>(
        template_image, tmpl_h, tmpl_w, input_image, in_h, in_w,
        motion_type, max_iters, eps, gauss_filt_size, init_warp, result);
}

bool find_transform_ecc(
    const float* template_image,
    std::size_t tmpl_h,
    std::size_t tmpl_w,
    const float* input_image,
    std::size_t in_h,
    std::size_t in_w,
    EccMotionType motion_type,
    int max_iters,
    double eps,
    int gauss_filt_size,
    const double* init_warp,
    EccResult& result) {
    return find_transform_ecc_impl<float>(
        template_image, tmpl_h, tmpl_w, input_image, in_h, in_w,
        motion_type, max_iters, eps, gauss_filt_size, init_warp, result);
}

bool fourier_mellin(
    const double* ref,
    const double* mov,
    std::size_t height,
    std::size_t width,
    FourierMellinResult& result) {
    return fourier_mellin_impl<double>(ref, mov, height, width, result);
}

bool fourier_mellin(
    const float* ref,
    const float* mov,
    std::size_t height,
    std::size_t width,
    FourierMellinResult& result) {
    return fourier_mellin_impl<float>(ref, mov, height, width, result);
}

} // namespace slimcv
