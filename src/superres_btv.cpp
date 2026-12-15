#include "slimcv/superres_btv.hpp"
#include "slimcv/ecc.hpp"
#include "slimcv/phase_cross_correlation.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <span>
#include <vector>

namespace slimcv {
namespace {

struct HrWarp {
    // Maps HR warped pixel (x, y) -> HR reference sample coordinate (xs, ys):
    // xs = a * x + b * y + tx
    // ys = c * x + d * y + ty
    double a = 1.0;
    double b = 0.0;
    double tx = 0.0;
    double c = 0.0;
    double d = 1.0;
    double ty = 0.0;
    bool pure_translation = true;
};

inline std::size_t clamp_idx(std::ptrdiff_t idx, std::size_t len) noexcept {
    if (idx <= 0) return 0;
    const std::ptrdiff_t hi = static_cast<std::ptrdiff_t>(len - 1);
    if (idx >= hi) return len - 1;
    return static_cast<std::size_t>(idx);
}

bool invert_affine_lr_to_hr(const std::array<double, 6>& m_lr, std::size_t scale, HrWarp& out) noexcept {
    const double a = m_lr[0];
    const double b = m_lr[1];
    const double tx_hr = m_lr[2] * static_cast<double>(scale);
    const double c = m_lr[3];
    const double d = m_lr[4];
    const double ty_hr = m_lr[5] * static_cast<double>(scale);

    const double det = a * d - b * c;
    if (!std::isfinite(det) || std::abs(det) < 1e-12) {
        return false;
    }
    const double inv_det = 1.0 / det;
    out.a = d * inv_det;
    out.b = -b * inv_det;
    out.c = -c * inv_det;
    out.d = a * inv_det;
    out.tx = -(out.a * tx_hr + out.b * ty_hr);
    out.ty = -(out.c * tx_hr + out.d * ty_hr);
    out.pure_translation = (out.a == 1.0 && out.b == 0.0 && out.c == 0.0 && out.d == 1.0);
    return std::isfinite(out.a) && std::isfinite(out.b) && std::isfinite(out.tx) &&
           std::isfinite(out.c) && std::isfinite(out.d) && std::isfinite(out.ty);
}

std::vector<double> make_hann_window(std::size_t h, std::size_t w) {
    std::vector<double> wy(h, 1.0);
    std::vector<double> wx(w, 1.0);
    constexpr double kTwoPi = 2.0 * std::numbers::pi;
    if (h > 1) {
        for (std::size_t y = 0; y < h; ++y) {
            wy[y] = 0.5 * (1.0 - std::cos(kTwoPi * static_cast<double>(y) / static_cast<double>(h - 1)));
        }
    }
    if (w > 1) {
        for (std::size_t x = 0; x < w; ++x) {
            wx[x] = 0.5 * (1.0 - std::cos(kTwoPi * static_cast<double>(x) / static_cast<double>(w - 1)));
        }
    }
    std::vector<double> win(h * w);
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            win[y * w + x] = wy[y] * wx[x];
        }
    }
    return win;
}

std::vector<double> make_gaussian_kernel_1d(double sigma) {
    if (sigma <= 0.0) {
        return {1.0};
    }
    const int radius = std::max(1, static_cast<int>(std::ceil(3.0 * sigma)));
    std::vector<double> k(static_cast<std::size_t>(2 * radius + 1));
    double sum = 0.0;
    const double inv2s2 = 0.5 / (sigma * sigma);
    for (int i = -radius; i <= radius; ++i) {
        const double val = std::exp(-static_cast<double>(i * i) * inv2s2);
        k[static_cast<std::size_t>(i + radius)] = val;
        sum += val;
    }
    for (double& v : k) {
        v /= sum;
    }
    return k;
}

void blur_forward(
    const double* src,
    double* dst,
    std::size_t h,
    std::size_t w,
    const std::vector<double>& kernel,
    std::vector<double>& tmp) {
    if (kernel.size() <= 1) {
        std::copy_n(src, h * w, dst);
        return;
    }
    const int radius = static_cast<int>(kernel.size() / 2);
    tmp.resize(h * w);

    for (std::size_t y = 0; y < h; ++y) {
        const double* srow = src + y * w;
        double* trow = tmp.data() + y * w;
        for (std::size_t x = 0; x < w; ++x) {
            double acc = 0.0;
            for (int m = -radius; m <= radius; ++m) {
                const std::size_t sx = clamp_idx(static_cast<std::ptrdiff_t>(x) + m, w);
                acc += kernel[static_cast<std::size_t>(m + radius)] * srow[sx];
            }
            trow[x] = acc;
        }
    }

    for (std::size_t y = 0; y < h; ++y) {
        double* drow = dst + y * w;
        std::fill_n(drow, w, 0.0);
        for (int m = -radius; m <= radius; ++m) {
            const std::size_t sy = clamp_idx(static_cast<std::ptrdiff_t>(y) + m, h);
            const double wt = kernel[static_cast<std::size_t>(m + radius)];
            const double* trow = tmp.data() + sy * w;
            for (std::size_t x = 0; x < w; ++x) {
                drow[x] += wt * trow[x];
            }
        }
    }
}

void blur_adjoint(
    const double* src,
    double* dst,
    std::size_t h,
    std::size_t w,
    const std::vector<double>& kernel,
    std::vector<double>& tmp) {
    if (kernel.size() <= 1) {
        std::copy_n(src, h * w, dst);
        return;
    }
    const int radius = static_cast<int>(kernel.size() / 2);
    tmp.assign(h * w, 0.0);

    // Adjoint of vertical pass
    for (std::size_t y = 0; y < h; ++y) {
        const double* srow = src + y * w;
        for (int m = -radius; m <= radius; ++m) {
            const std::size_t sy = clamp_idx(static_cast<std::ptrdiff_t>(y) + m, h);
            const double wt = kernel[static_cast<std::size_t>(m + radius)];
            double* trow = tmp.data() + sy * w;
            for (std::size_t x = 0; x < w; ++x) {
                trow[x] += wt * srow[x];
            }
        }
    }

    // Adjoint of horizontal pass
    std::fill_n(dst, h * w, 0.0);
    for (std::size_t y = 0; y < h; ++y) {
        const double* trow = tmp.data() + y * w;
        double* drow = dst + y * w;
        for (std::size_t x = 0; x < w; ++x) {
            const double val = trow[x];
            for (int m = -radius; m <= radius; ++m) {
                const std::size_t sx = clamp_idx(static_cast<std::ptrdiff_t>(x) + m, w);
                drow[sx] += kernel[static_cast<std::size_t>(m + radius)] * val;
            }
        }
    }
}

void warp_forward(
    const double* src,
    double* dst,
    std::size_t h,
    std::size_t w,
    const HrWarp& warp) {
    for (std::size_t y = 0; y < h; ++y) {
        const double yd = static_cast<double>(y);
        for (std::size_t x = 0; x < w; ++x) {
            const double xd = static_cast<double>(x);
            const double xs = warp.pure_translation ? (xd + warp.tx) : (warp.a * xd + warp.b * yd + warp.tx);
            const double ys = warp.pure_translation ? (yd + warp.ty) : (warp.c * xd + warp.d * yd + warp.ty);

            const double fx_floor = std::floor(xs);
            const double fy_floor = std::floor(ys);
            const std::ptrdiff_t x0_s = static_cast<std::ptrdiff_t>(fx_floor);
            const std::ptrdiff_t y0_s = static_cast<std::ptrdiff_t>(fy_floor);
            const double fx = xs - fx_floor;
            const double fy = ys - fy_floor;

            const std::size_t x0 = clamp_idx(x0_s, w);
            const std::size_t x1 = clamp_idx(x0_s + 1, w);
            const std::size_t y0 = clamp_idx(y0_s, h);
            const std::size_t y1 = clamp_idx(y0_s + 1, h);

            const double w00 = (1.0 - fy) * (1.0 - fx);
            const double w01 = (1.0 - fy) * fx;
            const double w10 = fy * (1.0 - fx);
            const double w11 = fy * fx;

            dst[y * w + x] =
                w00 * src[y0 * w + x0] +
                w01 * src[y0 * w + x1] +
                w10 * src[y1 * w + x0] +
                w11 * src[y1 * w + x1];
        }
    }
}

void warp_adjoint_accumulate(
    const double* src,
    double* dst,
    std::size_t h,
    std::size_t w,
    const HrWarp& warp) {
    for (std::size_t y = 0; y < h; ++y) {
        const double yd = static_cast<double>(y);
        for (std::size_t x = 0; x < w; ++x) {
            const double val = src[y * w + x];
            if (val == 0.0) {
                continue;
            }
            const double xd = static_cast<double>(x);
            const double xs = warp.pure_translation ? (xd + warp.tx) : (warp.a * xd + warp.b * yd + warp.tx);
            const double ys = warp.pure_translation ? (yd + warp.ty) : (warp.c * xd + warp.d * yd + warp.ty);

            const double fx_floor = std::floor(xs);
            const double fy_floor = std::floor(ys);
            const std::ptrdiff_t x0_s = static_cast<std::ptrdiff_t>(fx_floor);
            const std::ptrdiff_t y0_s = static_cast<std::ptrdiff_t>(fy_floor);
            const double fx = xs - fx_floor;
            const double fy = ys - fy_floor;

            const std::size_t x0 = clamp_idx(x0_s, w);
            const std::size_t x1 = clamp_idx(x0_s + 1, w);
            const std::size_t y0 = clamp_idx(y0_s, h);
            const std::size_t y1 = clamp_idx(y0_s + 1, h);

            dst[y0 * w + x0] += (1.0 - fy) * (1.0 - fx) * val;
            dst[y0 * w + x1] += (1.0 - fy) * fx * val;
            dst[y1 * w + x0] += fy * (1.0 - fx) * val;
            dst[y1 * w + x1] += fy * fx * val;
        }
    }
}

void bilinear_upsample(
    const double* lr,
    std::size_t lr_h,
    std::size_t lr_w,
    std::size_t scale,
    double* hr) {
    const std::size_t hr_h = lr_h * scale;
    const std::size_t hr_w = lr_w * scale;
    const double inv_s = 1.0 / static_cast<double>(scale);
    for (std::size_t y = 0; y < hr_h; ++y) {
        const double ys = static_cast<double>(y) * inv_s;
        const std::ptrdiff_t y0_s = static_cast<std::ptrdiff_t>(std::floor(ys));
        const double fy = ys - static_cast<double>(y0_s);
        const std::size_t y0 = clamp_idx(y0_s, lr_h);
        const std::size_t y1 = clamp_idx(y0_s + 1, lr_h);
        for (std::size_t x = 0; x < hr_w; ++x) {
            const double xs = static_cast<double>(x) * inv_s;
            const std::ptrdiff_t x0_s = static_cast<std::ptrdiff_t>(std::floor(xs));
            const double fx = xs - static_cast<double>(x0_s);
            const std::size_t x0 = clamp_idx(x0_s, lr_w);
            const std::size_t x1 = clamp_idx(x0_s + 1, lr_w);

            hr[y * hr_w + x] =
                (1.0 - fy) * (1.0 - fx) * lr[y0 * lr_w + x0] +
                (1.0 - fy) * fx * lr[y0 * lr_w + x1] +
                fy * (1.0 - fx) * lr[y1 * lr_w + x0] +
                fy * fx * lr[y1 * lr_w + x1];
        }
    }
}

std::vector<HrWarp> estimate_warps(
    const std::vector<std::vector<double>>& y_frames,
    std::size_t lr_h,
    std::size_t lr_w,
    std::size_t channels,
    std::size_t scale) {
    const std::size_t n_frames = y_frames.size();
    std::vector<HrWarp> warps(n_frames);
    if (n_frames <= 1 || lr_h < 4 || lr_w < 4) {
        return warps;
    }

    const std::size_t lr_hw = lr_h * lr_w;
    std::vector<std::vector<double>> grays(n_frames, std::vector<double>(lr_hw));
    for (std::size_t k = 0; k < n_frames; ++k) {
        const double* src = y_frames[k].data();
        if (channels == 1) {
            std::copy_n(src, lr_hw, grays[k].data());
        } else if (channels == 2) {
            for (std::size_t i = 0; i < lr_hw; ++i) {
                grays[k][i] = 0.5 * (src[i * 2] + src[i * 2 + 1]);
            }
        } else {
            for (std::size_t i = 0; i < lr_hw; ++i) {
                grays[k][i] = 0.299 * src[i * channels + 0] +
                              0.587 * src[i * channels + 1] +
                              0.114 * src[i * channels + 2];
            }
        }
    }

    const auto hann = make_hann_window(lr_h, lr_w);
    auto make_windowed = [&](const std::vector<double>& img) {
        double mean = 0.0;
        for (double v : img) mean += v;
        mean /= static_cast<double>(lr_hw);
        std::vector<double> out(lr_hw);
        for (std::size_t i = 0; i < lr_hw; ++i) {
            out[i] = (img[i] - mean) * hann[i];
        }
        return out;
    };

    const auto hw_0 = make_windowed(grays[0]);
    const int gauss_size = (std::min(lr_h, lr_w) >= 16) ? 5 : 3;
    PhaseCorrelationOptions pcc_opts;
    pcc_opts.upsample_factor = 16;
    pcc_opts.normalize_phase = true;

    for (std::size_t k = 1; k < n_frames; ++k) {
        const auto hw_k = make_windowed(grays[k]);
        PhaseCorrelationResult<double> pcc_res{};
        double init_dy_lr = 0.0;
        double init_dx_lr = 0.0;
        if (phase_cross_correlation(hw_0.data(), hw_k.data(), lr_h, lr_w, pcc_opts, pcc_res)) {
            init_dy_lr = pcc_res.shift[0];
            init_dx_lr = pcc_res.shift[1];
        }

        std::array<double, 6> init_trans{1.0, 0.0, -init_dx_lr, 0.0, 1.0, -init_dy_lr};
        EccResult ecc_trans{};
        bool ok_trans = find_transform_ecc(
            grays[0].data(), lr_h, lr_w,
            grays[k].data(), lr_h, lr_w,
            EccMotionType::translation, 60, 1e-6, gauss_size,
            init_trans.data(), ecc_trans);

        if (!ok_trans || ecc_trans.cc < 0.8) {
            EccResult ecc_id{};
            if (find_transform_ecc(
                    grays[0].data(), lr_h, lr_w,
                    grays[k].data(), lr_h, lr_w,
                    EccMotionType::translation, 60, 1e-6, gauss_size,
                    nullptr, ecc_id)) {
                if (!ok_trans || ecc_id.cc > ecc_trans.cc) {
                    ecc_trans = ecc_id;
                    ok_trans = true;
                }
            }
        }

        if (ok_trans && ecc_trans.cc > 0.3) {
            std::array<double, 6> best_m{
                ecc_trans.warp_matrix[0], ecc_trans.warp_matrix[1], ecc_trans.warp_matrix[2],
                ecc_trans.warp_matrix[3], ecc_trans.warp_matrix[4], ecc_trans.warp_matrix[5]
            };

            EccResult ecc_aff{};
            if (find_transform_ecc(
                    grays[0].data(), lr_h, lr_w,
                    grays[k].data(), lr_h, lr_w,
                    EccMotionType::affine, 60, 1e-6, gauss_size,
                    best_m.data(), ecc_aff)) {
                const double det = ecc_aff.warp_matrix[0] * ecc_aff.warp_matrix[4] -
                                   ecc_aff.warp_matrix[1] * ecc_aff.warp_matrix[3];
                if (ecc_aff.cc > ecc_trans.cc + 0.005 &&
                    det > 0.5 && det < 2.0 &&
                    std::abs(ecc_aff.warp_matrix[2]) <= 0.5 * static_cast<double>(lr_w) &&
                    std::abs(ecc_aff.warp_matrix[5]) <= 0.5 * static_cast<double>(lr_h)) {
                    best_m = {
                        ecc_aff.warp_matrix[0], ecc_aff.warp_matrix[1], ecc_aff.warp_matrix[2],
                        ecc_aff.warp_matrix[3], ecc_aff.warp_matrix[4], ecc_aff.warp_matrix[5]
                    };
                }
            }

            HrWarp w_hr;
            if (invert_affine_lr_to_hr(best_m, scale, w_hr)) {
                warps[k] = w_hr;
                continue;
            }
        }

        // Fallback to phase cross correlation translation
        warps[k].tx = init_dx_lr * static_cast<double>(scale);
        warps[k].ty = init_dy_lr * static_cast<double>(scale);
        warps[k].pure_translation = true;
    }
    return warps;
}

struct BtvShift {
    int dy;
    int dx;
    double weight;
};

std::vector<BtvShift> build_btv_shifts(int p_radius, double alpha) {
    std::vector<BtvShift> shifts;
    if (p_radius <= 0) {
        return shifts;
    }
    double w_sum = 0.0;
    for (int l = 0; l <= p_radius; ++l) {
        for (int m = -p_radius; m <= p_radius; ++m) {
            if (l == 0 && m <= 0) {
                continue;
            }
            const double w = std::pow(alpha, static_cast<double>(std::abs(l) + std::abs(m)));
            shifts.push_back({l, m, w});
            w_sum += w;
        }
    }
    if (w_sum > 0.0) {
        for (auto& s : shifts) {
            s.weight /= w_sum;
        }
    }
    return shifts;
}

template <typename T>
bool superres_btv_impl(
    std::span<const T* const> frames,
    std::size_t lr_h,
    std::size_t lr_w,
    std::size_t channels,
    T* out,
    const SuperresBtvOptions& options) {
    if (frames.empty() || lr_h == 0 || lr_w == 0 || channels == 0 || !out) {
        return false;
    }
    if (options.scale < 1 || options.scale > 16) {
        return false;
    }
    if (lr_h > std::numeric_limits<std::size_t>::max() / options.scale ||
        lr_w > std::numeric_limits<std::size_t>::max() / options.scale) {
        return false;
    }
    const std::size_t hr_h = lr_h * options.scale;
    const std::size_t hr_w = lr_w * options.scale;
    if (hr_h > std::numeric_limits<std::size_t>::max() / hr_w ||
        (hr_h * hr_w) > std::numeric_limits<std::size_t>::max() / channels) {
        return false;
    }
    if (!std::isfinite(options.psf_sigma) || options.psf_sigma < 0.0 ||
        !std::isfinite(options.lam) || options.lam < 0.0 ||
        !std::isfinite(options.alpha) || options.alpha <= 0.0 || options.alpha > 1.0 ||
        options.p_radius < 0 || options.p_radius > 8 ||
        options.max_iters < 0) {
        return false;
    }
    if (!options.shifts.empty() && !options.affine_warps.empty()) {
        return false;
    }
    if (!options.shifts.empty() && options.shifts.size() != frames.size()) {
        return false;
    }
    if (!options.affine_warps.empty() && options.affine_warps.size() != frames.size()) {
        return false;
    }

    const std::size_t n_frames = frames.size();
    const std::size_t lr_hw = lr_h * lr_w;
    const std::size_t lr_elems = lr_hw * channels;
    for (std::size_t k = 0; k < n_frames; ++k) {
        if (!frames[k]) {
            return false;
        }
        for (std::size_t i = 0; i < lr_elems; ++i) {
            if (!std::isfinite(static_cast<double>(frames[k][i]))) {
                return false;
            }
        }
    }

    std::vector<HrWarp> warps(n_frames);
    if (!options.shifts.empty()) {
        for (std::size_t k = 0; k < n_frames; ++k) {
            const double dy = options.shifts[k][0];
            const double dx = options.shifts[k][1];
            if (!std::isfinite(dy) || !std::isfinite(dx)) {
                return false;
            }
            warps[k].tx = dx * static_cast<double>(options.scale);
            warps[k].ty = dy * static_cast<double>(options.scale);
            warps[k].pure_translation = true;
        }
    } else if (!options.affine_warps.empty()) {
        for (std::size_t k = 0; k < n_frames; ++k) {
            for (double v : options.affine_warps[k]) {
                if (!std::isfinite(v)) {
                    return false;
                }
            }
            if (!invert_affine_lr_to_hr(options.affine_warps[k], options.scale, warps[k])) {
                return false;
            }
        }
    }

    double min_v = static_cast<double>(frames[0][0]);
    double max_v = min_v;
    for (std::size_t k = 0; k < n_frames; ++k) {
        for (std::size_t i = 0; i < lr_elems; ++i) {
            const double v = static_cast<double>(frames[k][i]);
            min_v = std::min(min_v, v);
            max_v = std::max(max_v, v);
        }
    }
    const double span_v = max_v - min_v;
    const double val_scale = (span_v <= 2.0 && min_v >= -1.0 && max_v <= 2.0)
        ? 1.0
        : std::max(1.0, span_v);
    const double inv_val_scale = 1.0 / val_scale;

    std::vector<std::vector<double>> y_frames(n_frames, std::vector<double>(lr_elems));
    for (std::size_t k = 0; k < n_frames; ++k) {
        for (std::size_t i = 0; i < lr_elems; ++i) {
            y_frames[k][i] = static_cast<double>(frames[k][i]) * inv_val_scale;
        }
    }

    if (options.shifts.empty() && options.affine_warps.empty()) {
        warps = estimate_warps(y_frames, lr_h, lr_w, channels, options.scale);
    }

    const std::size_t hr_hw = hr_h * hr_w;
    const auto kernel = make_gaussian_kernel_1d(options.psf_sigma);
    const auto btv_shifts = build_btv_shifts(options.p_radius, options.alpha);
    const double w_data = 1.0 / std::max(1.0, static_cast<double>(n_frames) /
                                            static_cast<double>(options.scale * options.scale));

    // Precompute shift-and-add denominator (shared across channels)
    std::vector<double> ones_hr(hr_hw, 0.0);
    for (std::size_t iy = 0; iy < lr_h; ++iy) {
        for (std::size_t ix = 0; ix < lr_w; ++ix) {
            ones_hr[(iy * options.scale) * hr_w + (ix * options.scale)] = 1.0;
        }
    }
    std::vector<double> init_den(hr_hw, 0.0);
    for (std::size_t k = 0; k < n_frames; ++k) {
        warp_adjoint_accumulate(ones_hr.data(), init_den.data(), hr_h, hr_w, warps[k]);
    }

    // Scratch buffers reused across channels and iterations
    std::vector<double> splat_hr(hr_hw);
    std::vector<double> init_num(hr_hw);
    std::vector<double> base_up(hr_hw);
    std::vector<double> x(hr_hw);
    std::vector<double> b_data(hr_hw);
    std::vector<double> rhs(hr_hw);
    std::vector<double> r_cg(hr_hw);
    std::vector<double> p_cg(hr_hw);
    std::vector<double> ap_cg(hr_hw);
    std::vector<double> warped(hr_hw);
    std::vector<double> blurred(hr_hw);
    std::vector<double> res_hr(hr_hw);
    std::vector<double> adj_blur(hr_hw);
    std::vector<double> blur_tmp;

    const std::size_t n_shifts = btv_shifts.size();
    const double eff_lam = 0.05 * options.lam;
    const bool use_btv = (eff_lam > 0.0 && n_shifts > 0);
    const double rho = use_btv ? std::max(0.02, eff_lam * 8.0) : 0.0;
    std::vector<double> z_btv(use_btv ? n_shifts * hr_hw : 0, 0.0);
    std::vector<double> u_btv(use_btv ? n_shifts * hr_hw : 0, 0.0);

    auto apply_system = [&](const double* cur, double* out_vec) {
        std::fill_n(out_vec, hr_hw, 0.0);
        for (std::size_t k = 0; k < n_frames; ++k) {
            warp_forward(cur, warped.data(), hr_h, hr_w, warps[k]);
            blur_forward(warped.data(), blurred.data(), hr_h, hr_w, kernel, blur_tmp);
            std::fill_n(res_hr.data(), hr_hw, 0.0);
            for (std::size_t iy = 0; iy < lr_h; ++iy) {
                const std::size_t hy = iy * options.scale;
                for (std::size_t ix = 0; ix < lr_w; ++ix) {
                    const std::size_t hx = ix * options.scale;
                    res_hr[hy * hr_w + hx] = w_data * blurred[hy * hr_w + hx];
                }
            }
            blur_adjoint(res_hr.data(), adj_blur.data(), hr_h, hr_w, kernel, blur_tmp);
            warp_adjoint_accumulate(adj_blur.data(), out_vec, hr_h, hr_w, warps[k]);
        }
        if (use_btv) {
            for (const auto& sh : btv_shifts) {
                for (std::size_t y = 0; y < hr_h; ++y) {
                    const std::size_t ys = clamp_idx(static_cast<std::ptrdiff_t>(y) + sh.dy, hr_h);
                    for (std::size_t x_idx = 0; x_idx < hr_w; ++x_idx) {
                        const std::size_t xs = clamp_idx(static_cast<std::ptrdiff_t>(x_idx) + sh.dx, hr_w);
                        const std::size_t p0 = y * hr_w + x_idx;
                        const std::size_t p1 = ys * hr_w + xs;
                        const double d = rho * (cur[p0] - cur[p1]);
                        out_vec[p0] += d;
                        out_vec[p1] -= d;
                    }
                }
            }
        }
        for (std::size_t i = 0; i < hr_hw; ++i) {
            out_vec[i] += 1e-6 * cur[i];
        }
    };

    for (std::size_t ch = 0; ch < channels; ++ch) {
        // Extract channel `ch` into per-frame planar buffer inside y_frames?
        // Wait: y_frames currently stores interleaved (H, W, C). Keep y_frames untouched and
        // temporarily store channel `ch` into a planar copy for fast inner loop!
        std::vector<std::vector<double>> y_ch(n_frames, std::vector<double>(lr_hw));
        for (std::size_t k = 0; k < n_frames; ++k) {
            const double* src = y_frames[k].data();
            for (std::size_t i = 0; i < lr_hw; ++i) {
                y_ch[k][i] = src[i * channels + ch];
            }
        }
        // Temporarily swap into y_frames? No, just bind eval_objective to y_ch if we swap, or pass y_ch!
        // Let's temporarily swap y_ch[k] with y_frames[k] if channels == 1? Easier: write a small lambda over y_ch!
        // Actually, let's make y_ch the active array inside a local lambda:
        // Shift-and-add initialization blended with bilinear upsample of frame 0
        std::fill(init_num.begin(), init_num.end(), 0.0);
        for (std::size_t k = 0; k < n_frames; ++k) {
            std::fill(splat_hr.begin(), splat_hr.end(), 0.0);
            for (std::size_t iy = 0; iy < lr_h; ++iy) {
                for (std::size_t ix = 0; ix < lr_w; ++ix) {
                    splat_hr[(iy * options.scale) * hr_w + (ix * options.scale)] = y_ch[k][iy * lr_w + ix];
                }
            }
            warp_adjoint_accumulate(splat_hr.data(), init_num.data(), hr_h, hr_w, warps[k]);
        }
        bilinear_upsample(y_ch[0].data(), lr_h, lr_w, options.scale, base_up.data());
        for (std::size_t i = 0; i < hr_hw; ++i) {
            x[i] = (init_num[i] + 1e-3 * base_up[i]) / (init_den[i] + 1e-3);
        }
        if (options.max_iters > 0) {
            // Compute constant data RHS: b_data = w_data * sum_k A_k^T y_k
            std::fill(b_data.begin(), b_data.end(), 0.0);
            for (std::size_t k = 0; k < n_frames; ++k) {
                std::fill(res_hr.begin(), res_hr.end(), 0.0);
                for (std::size_t iy = 0; iy < lr_h; ++iy) {
                    for (std::size_t ix = 0; ix < lr_w; ++ix) {
                        res_hr[(iy * options.scale) * hr_w + (ix * options.scale)] =
                            w_data * y_ch[k][iy * lr_w + ix];
                    }
                }
                blur_adjoint(res_hr.data(), adj_blur.data(), hr_h, hr_w, kernel, blur_tmp);
                warp_adjoint_accumulate(adj_blur.data(), b_data.data(), hr_h, hr_w, warps[k]);
            }

            if (use_btv) {
                for (std::size_t s_idx = 0; s_idx < n_shifts; ++s_idx) {
                    const auto& sh = btv_shifts[s_idx];
                    double* zr = z_btv.data() + s_idx * hr_hw;
                    double* ur = u_btv.data() + s_idx * hr_hw;
                    for (std::size_t y = 0; y < hr_h; ++y) {
                        const std::size_t ys = clamp_idx(static_cast<std::ptrdiff_t>(y) + sh.dy, hr_h);
                        for (std::size_t x_idx = 0; x_idx < hr_w; ++x_idx) {
                            const std::size_t xs = clamp_idx(static_cast<std::ptrdiff_t>(x_idx) + sh.dx, hr_w);
                            const std::size_t p0 = y * hr_w + x_idx;
                            const std::size_t p1 = ys * hr_w + xs;
                            zr[p0] = x[p0] - x[p1];
                            ur[p0] = 0.0;
                        }
                    }
                }
            }

            const int outer_iters = use_btv ? options.max_iters : 1;
            const int cg_iters = use_btv ? 4 : options.max_iters;

            for (int iter = 0; iter < outer_iters; ++iter) {
                std::copy_n(b_data.data(), hr_hw, rhs.data());
                if (use_btv) {
                    for (std::size_t s_idx = 0; s_idx < n_shifts; ++s_idx) {
                        const auto& sh = btv_shifts[s_idx];
                        const double* zr = z_btv.data() + s_idx * hr_hw;
                        const double* ur = u_btv.data() + s_idx * hr_hw;
                        for (std::size_t y = 0; y < hr_h; ++y) {
                            const std::size_t ys = clamp_idx(static_cast<std::ptrdiff_t>(y) + sh.dy, hr_h);
                            for (std::size_t x_idx = 0; x_idx < hr_w; ++x_idx) {
                                const std::size_t xs = clamp_idx(static_cast<std::ptrdiff_t>(x_idx) + sh.dx, hr_w);
                                const std::size_t p0 = y * hr_w + x_idx;
                                const std::size_t p1 = ys * hr_w + xs;
                                const double val = rho * (zr[p0] - ur[p0]);
                                rhs[p0] += val;
                                rhs[p1] -= val;
                            }
                        }
                    }
                }

                // Warm-started Conjugate Gradient for X-subproblem
                apply_system(x.data(), ap_cg.data());
                double rz_old = 0.0;
                for (std::size_t i = 0; i < hr_hw; ++i) {
                    r_cg[i] = rhs[i] - ap_cg[i];
                    p_cg[i] = r_cg[i];
                    rz_old += r_cg[i] * r_cg[i];
                }
                for (int cg = 0; cg < cg_iters; ++cg) {
                    if (rz_old < 1e-18 * static_cast<double>(hr_hw)) {
                        break;
                    }
                    apply_system(p_cg.data(), ap_cg.data());
                    double p_ap = 0.0;
                    for (std::size_t i = 0; i < hr_hw; ++i) {
                        p_ap += p_cg[i] * ap_cg[i];
                    }
                    if (p_ap <= 1e-24) {
                        break;
                    }
                    const double alpha_cg = rz_old / p_ap;
                    double rz_new = 0.0;
                    for (std::size_t i = 0; i < hr_hw; ++i) {
                        x[i] += alpha_cg * p_cg[i];
                        r_cg[i] -= alpha_cg * ap_cg[i];
                        rz_new += r_cg[i] * r_cg[i];
                    }
                    const double beta_cg = rz_new / rz_old;
                    for (std::size_t i = 0; i < hr_hw; ++i) {
                        p_cg[i] = r_cg[i] + beta_cg * p_cg[i];
                    }
                    rz_old = rz_new;
                }

                if (use_btv) {
                    double max_diff = 0.0;
                    for (std::size_t s_idx = 0; s_idx < n_shifts; ++s_idx) {
                        const auto& sh = btv_shifts[s_idx];
                        const double thresh = (eff_lam * sh.weight) / rho;
                        double* zr = z_btv.data() + s_idx * hr_hw;
                        double* ur = u_btv.data() + s_idx * hr_hw;
                        for (std::size_t y = 0; y < hr_h; ++y) {
                            const std::size_t ys = clamp_idx(static_cast<std::ptrdiff_t>(y) + sh.dy, hr_h);
                            for (std::size_t x_idx = 0; x_idx < hr_w; ++x_idx) {
                                const std::size_t xs = clamp_idx(static_cast<std::ptrdiff_t>(x_idx) + sh.dx, hr_w);
                                const std::size_t p0 = y * hr_w + x_idx;
                                const std::size_t p1 = ys * hr_w + xs;
                                const double d_x = x[p0] - x[p1];
                                const double v = d_x + ur[p0];
                                const double z_new = (v > thresh) ? (v - thresh)
                                                   : (v < -thresh) ? (v + thresh) : 0.0;
                                max_diff = std::max(max_diff, std::abs(d_x - z_new));
                                zr[p0] = z_new;
                                ur[p0] += d_x - z_new;
                            }
                        }
                    }
                    if (iter > 4 && max_diff < 1e-6) {
                        break;
                    }
                }
            }
        }

        for (std::size_t i = 0; i < hr_hw; ++i) {
            out[i * channels + ch] = static_cast<T>(x[i] * val_scale);
        }
    }

    return true;
}

} // namespace

bool superres_btv_into(
    std::span<const double* const> frames,
    std::size_t lr_height,
    std::size_t lr_width,
    std::size_t channels,
    double* out,
    const SuperresBtvOptions& options) {
    return superres_btv_impl(frames, lr_height, lr_width, channels, out, options);
}

bool superres_btv_into(
    std::span<const float* const> frames,
    std::size_t lr_height,
    std::size_t lr_width,
    std::size_t channels,
    float* out,
    const SuperresBtvOptions& options) {
    return superres_btv_impl(frames, lr_height, lr_width, channels, out, options);
}

} // namespace slimcv
