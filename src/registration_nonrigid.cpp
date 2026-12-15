#include "slimcv/registration_nonrigid.hpp"
#include "slimcv/convert.hpp"
#include "slimcv/fast_filters.hpp"
#include "slimcv/gaussian_nd.hpp"
#include "slimcv/optimize.hpp"
#include "slimcv/remap.hpp"
#include "slimcv/spline_filter.hpp"
#include "slimcv/windowed_resample.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace slimcv {
namespace {

std::string to_lower_ascii(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

bool all_finite(const double* ptr, std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(ptr[i])) return false;
    }
    return true;
}

inline std::size_t mirror_index(std::ptrdiff_t idx, std::size_t len) noexcept {
    if (len <= 1) return 0;
    const std::ptrdiff_t n = static_cast<std::ptrdiff_t>(len);
    while (idx < 0 || idx >= n) {
        if (idx < 0) idx = -idx;
        if (idx >= n) idx = 2 * n - 2 - idx;
    }
    return static_cast<std::size_t>(idx);
}

// Evaluate cubic B-spline basis beta^(3)(u) for u = t - k in [-2, 2].
// Given t in [0, 1), evaluates weights at offsets {-1, 0, +1, +2} relative to floor.
inline void cubic_bspline_weights(double t, double w[4]) noexcept {
    const double omt = 1.0 - t;
    w[0] = (omt * omt * omt) / 6.0;
    w[1] = (t * t * (t - 2.0) * 3.0 + 4.0) / 6.0;
    w[2] = (omt * omt * (omt - 2.0) * 3.0 + 4.0) / 6.0;
    w[3] = (t * t * t) / 6.0;
}

// First derivative d/dt of cubic B-spline basis at offsets {-1, 0, +1, +2}.
// Note that d/d(coord) beta^(3)(coord - knot) = d/dt (since t = coord - floor(coord)).
inline void cubic_bspline_derivs(double t, double dw[4]) noexcept {
    const double omt = 1.0 - t;
    dw[0] = -0.5 * omt * omt;
    dw[1] = 1.5 * t * t - 2.0 * t;
    dw[2] = -1.5 * omt * omt + 2.0 * omt;
    dw[3] = 0.5 * t * t;
}

// Second derivative d^2/dt^2 of cubic B-spline basis at offsets {-1, 0, +1, +2}.
inline void cubic_bspline_derivs2(double t, double d2w[4]) noexcept {
    d2w[0] = 1.0 - t;
    d2w[1] = 3.0 * t - 2.0;
    d2w[2] = 1.0 - 3.0 * t;
    d2w[3] = t;
}

// Evaluate prefiltered cubic B-spline 2D image value and spatial derivatives (dx, dy)
// using mirror boundary conditions (matching spline_filter_into(..., GaussianBorder::mirror)).
inline void eval_cubic_bspline_2d(
    const double* coeff,
    std::size_t h,
    std::size_t w,
    double x,
    double y,
    double& val,
    double& dval_dx,
    double& dval_dy) noexcept {
    const double fx = std::floor(x);
    const double fy = std::floor(y);
    const double tx = x - fx;
    const double ty = y - fy;
    const std::ptrdiff_t ix0 = static_cast<std::ptrdiff_t>(fx) - 1;
    const std::ptrdiff_t iy0 = static_cast<std::ptrdiff_t>(fy) - 1;

    double wx[4], dwx[4], wy[4], dwy[4];
    cubic_bspline_weights(tx, wx);
    cubic_bspline_derivs(tx, dwx);
    cubic_bspline_weights(ty, wy);
    cubic_bspline_derivs(ty, dwy);

    std::size_t sx[4];
    for (int b = 0; b < 4; ++b) {
        sx[b] = mirror_index(ix0 + b, w);
    }

    double v = 0.0;
    double gx = 0.0;
    double gy = 0.0;
    for (int a = 0; a < 4; ++a) {
        const std::size_t sy = mirror_index(iy0 + a, h);
        const double* row = coeff + sy * w;
        double row_v = 0.0;
        double row_gx = 0.0;
        for (int b = 0; b < 4; ++b) {
            const double c = row[sx[b]];
            row_v += wx[b] * c;
            row_gx += dwx[b] * c;
        }
        v += wy[a] * row_v;
        gx += wy[a] * row_gx;
        gy += dwy[a] * row_v;
    }
    val = v;
    dval_dx = gx;
    dval_dy = gy;
}

// Smoothstep boundary window in 1D over margin [0, margin] and [len - 1 - margin, len - 1].
inline void boundary_weight_1d(double coord, std::size_t len, double margin, double& w, double& dw) noexcept {
    if (len <= 1) {
        w = (coord >= -0.5 && coord <= 0.5) ? 1.0 : 0.0;
        dw = 0.0;
        return;
    }
    const double max_c = static_cast<double>(len - 1);
    if (coord <= 0.0 || coord >= max_c) {
        w = 0.0;
        dw = 0.0;
        return;
    }
    const double eff_m = std::min(margin, 0.45 * max_c);
    if (coord < eff_m) {
        const double t = coord / eff_m;
        w = t * t * (3.0 - 2.0 * t);
        dw = (6.0 * t * (1.0 - t)) / eff_m;
    } else if (coord > max_c - eff_m) {
        const double t = (max_c - coord) / eff_m;
        w = t * t * (3.0 - 2.0 * t);
        dw = -(6.0 * t * (1.0 - t)) / eff_m;
    } else {
        w = 1.0;
        dw = 0.0;
    }
}

inline void boundary_weight_2d(
    double x,
    double y,
    std::size_t w_img,
    std::size_t h_img,
    double margin,
    double& weight,
    double& dw_dx,
    double& dw_dy) noexcept {
    double wx = 0.0, dwx = 0.0, wy = 0.0, dwy = 0.0;
    boundary_weight_1d(x, w_img, margin, wx, dwx);
    boundary_weight_1d(y, h_img, margin, wy, dwy);
    weight = wx * wy;
    dw_dx = dwx * wy;
    dw_dy = wx * dwy;
}

struct ImageLevel {
    std::size_t h = 0;
    std::size_t w = 0;
    double scale_x = 1.0; // full_w / w
    double scale_y = 1.0; // full_h / h
    std::vector<double> data;
};

std::vector<ImageLevel> build_pyramid(
    const double* img,
    std::size_t h,
    std::size_t w,
    int requested_levels) {
    const int max_lvl = std::max(1, requested_levels);
    std::vector<ImageLevel> pyr;
    ImageLevel base;
    base.h = h;
    base.w = w;
    base.scale_x = 1.0;
    base.scale_y = 1.0;
    base.data.assign(img, img + h * w);
    pyr.push_back(std::move(base));

    for (int l = 1; l < max_lvl; ++l) {
        const ImageLevel& prev = pyr.back();
        if (std::min(prev.h, prev.w) <= 12) {
            break;
        }
        const std::size_t nh = std::max<std::size_t>(6, (prev.h + 1) / 2);
        const std::size_t nw = std::max<std::size_t>(6, (prev.w + 1) / 2);
        if (nh == prev.h && nw == prev.w) {
            break;
        }
        std::vector<double> smoothed(prev.h * prev.w);
        const std::array<std::size_t, 2> shape{prev.h, prev.w};
        const std::array<double, 2> sigmas{0.7, 0.7};
        if (!gaussian_iir_into(prev.data.data(), smoothed.data(),
                               PixelType::float64, PixelType::float64,
                               shape, sigmas, 0)) {
            smoothed = prev.data;
        }

        ImageLevel next;
        next.h = nh;
        next.w = nw;
        next.scale_x = static_cast<double>(w) / static_cast<double>(nw);
        next.scale_y = static_cast<double>(h) / static_cast<double>(nh);
        next.data.resize(nh * nw);
        WindowedResampleOptions ropts;
        ropts.kernel = ResampleKernel::bilinear;
        windowed_resample_into(smoothed.data(), next.data.data(), PixelType::float64,
                               prev.h, prev.w, nh, nw, 1, ropts);
        pyr.push_back(std::move(next));
    }
    return pyr;
}

void smooth_image_2d(const double* src, double* dst, std::size_t h, std::size_t w, double sigma) {
    if (!(sigma > 0.0)) {
        if (src != dst) {
            std::memcpy(dst, src, h * w * sizeof(double));
        }
        return;
    }
    if (sigma <= 6.0) {
        const int radius = std::max(1, static_cast<int>(std::ceil(3.5 * sigma)));
        const std::size_t len = static_cast<std::size_t>(2 * radius + 1);
        std::vector<double> weights(len);
        double sum = 0.0;
        const double inv_2v = -0.5 / (sigma * sigma);
        for (int k = -radius; k <= radius; ++k) {
            const double g = std::exp(static_cast<double>(k * k) * inv_2v);
            weights[static_cast<std::size_t>(k + radius)] = g;
            sum += g;
        }
        for (double& wt : weights) wt /= sum;

        const std::vector<std::size_t> shape{h, w};
        std::vector<GaussianPass> passes(2);
        passes[0].axis = 0;
        passes[0].weights = weights;
        passes[0].border = GaussianBorder::nearest;
        passes[1].axis = 1;
        passes[1].weights = std::move(weights);
        passes[1].border = GaussianBorder::nearest;

        if (src == dst) {
            std::vector<double> tmp(h * w);
            gaussian_nd_into(src, tmp.data(), PixelType::float64, PixelType::float64, shape, passes, true);
            std::memcpy(dst, tmp.data(), h * w * sizeof(double));
        } else {
            gaussian_nd_into(src, dst, PixelType::float64, PixelType::float64, shape, passes, true);
        }
        return;
    }
    const std::array<std::size_t, 2> shape{h, w};
    const std::array<double, 2> sigmas{sigma, sigma};
    if (!gaussian_iir_into(src, dst, PixelType::float64, PixelType::float64, shape, sigmas, 0)) {
        if (src != dst) {
            std::memcpy(dst, src, h * w * sizeof(double));
        }
    }
}

void smooth_field_2c(double* fy, double* fx, std::size_t h, std::size_t w, double sigma) {
    if (!(sigma > 0.0)) return;
    std::vector<double> tmp(h * w);
    smooth_image_2d(fy, tmp.data(), h, w, sigma);
    std::memcpy(fy, tmp.data(), h * w * sizeof(double));
    smooth_image_2d(fx, tmp.data(), h, w, sigma);
    std::memcpy(fx, tmp.data(), h * w * sizeof(double));
}

void compute_gradients_2d(
    const double* img,
    std::size_t h,
    std::size_t w,
    std::vector<double>& gy,
    std::vector<double>& gx) {
    const std::size_t n = h * w;
    gy.resize(n);
    gx.resize(n);
    for (std::size_t y = 0; y < h; ++y) {
        const std::size_t ym = (y > 0) ? (y - 1) : 0;
        const std::size_t yp = (y + 1 < h) ? (y + 1) : (h - 1);
        const double dy_s = (y > 0 && y + 1 < h) ? 0.5 : (h > 1 ? 1.0 : 0.0);
        for (std::size_t x = 0; x < w; ++x) {
            const std::size_t xm = (x > 0) ? (x - 1) : 0;
            const std::size_t xp = (x + 1 < w) ? (x + 1) : (w - 1);
            const double dx_s = (x > 0 && x + 1 < w) ? 0.5 : (w > 1 ? 1.0 : 0.0);
            const std::size_t idx = y * w + x;
            gx[idx] = (img[y * w + xp] - img[y * w + xm]) * dx_s;
            gy[idx] = (img[yp * w + x] - img[ym * w + x]) * dy_s;
        }
    }
}

bool warp_scalar_with_flow(
    const double* src,
    std::size_t src_h,
    std::size_t src_w,
    const double* disp_y,
    const double* disp_x,
    std::size_t dst_h,
    std::size_t dst_w,
    double* dst,
    RemapOrder order,
    GaussianBorder border,
    bool prefilter = false) {
    const std::size_t n = dst_h * dst_w;
    std::vector<double> map_y(n);
    std::vector<double> map_x(n);
    for (std::size_t y = 0; y < dst_h; ++y) {
        const double yd = static_cast<double>(y);
        for (std::size_t x = 0; x < dst_w; ++x) {
            const std::size_t idx = y * dst_w + x;
            map_y[idx] = yd + disp_y[idx];
            map_x[idx] = static_cast<double>(x) + disp_x[idx];
        }
    }
    RemapOptions opts;
    opts.order = order;
    opts.border = border;
    opts.cval = 0.0;
    opts.prefilter = prefilter;
    return remap_2d_into(src, map_y.data(), map_x.data(), dst,
                         PixelType::float64, PixelType::float64, PixelType::float64,
                         src_h, src_w, 1, dst_h, dst_w, opts);
}

// Compose two displacement fields: (id + a) o (id + b) = id + b + a(id + b).
void compose_fields(
    const double* ay,
    const double* ax,
    const double* by,
    const double* bx,
    double* out_y,
    double* out_x,
    std::size_t h,
    std::size_t w) {
    const std::size_t n = h * w;
    std::vector<double> a_packed(n * 2);
    std::vector<double> map_y(n);
    std::vector<double> map_x(n);
    std::vector<double> sampled(n * 2);
    for (std::size_t y = 0; y < h; ++y) {
        const double yd = static_cast<double>(y);
        for (std::size_t x = 0; x < w; ++x) {
            const std::size_t i = y * w + x;
            a_packed[i * 2 + 0] = ay[i];
            a_packed[i * 2 + 1] = ax[i];
            map_y[i] = yd + by[i];
            map_x[i] = static_cast<double>(x) + bx[i];
        }
    }
    RemapOptions opts;
    opts.order = RemapOrder::linear;
    opts.border = GaussianBorder::nearest;
    opts.prefilter = false;
    remap_2d_into(a_packed.data(), map_y.data(), map_x.data(), sampled.data(),
                  PixelType::float64, PixelType::float64, PixelType::float64,
                  h, w, 2, h, w, opts);
    for (std::size_t i = 0; i < n; ++i) {
        out_y[i] = by[i] + sampled[i * 2 + 0];
        out_x[i] = bx[i] + sampled[i * 2 + 1];
    }
}

// Scaling-and-squaring exponential of a stationary velocity field v -> exp(sign * v).
void exp_field(
    const double* vy_in,
    const double* vx_in,
    double sign,
    double* out_y,
    double* out_x,
    std::size_t h,
    std::size_t w) {
    const std::size_t n = h * w;
    double max_norm = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double nrm = std::hypot(vy_in[i], vx_in[i]);
        if (nrm > max_norm) max_norm = nrm;
    }
    if (max_norm < 1e-12) {
        std::fill_n(out_y, n, 0.0);
        std::fill_n(out_x, n, 0.0);
        return;
    }

    int n_sq = 0;
    double scale = 1.0;
    while (max_norm * scale > 0.5 && n_sq < 10) {
        scale *= 0.5;
        ++n_sq;
    }
    const double factor = sign * scale;
    std::vector<double> cur_y(n), cur_x(n), next_y(n), next_x(n);
    for (std::size_t i = 0; i < n; ++i) {
        cur_y[i] = vy_in[i] * factor;
        cur_x[i] = vx_in[i] * factor;
    }

    std::vector<double> packed(n * 2), map_y(n), map_x(n), sampled(n * 2);
    RemapOptions opts;
    opts.order = RemapOrder::linear;
    opts.border = GaussianBorder::nearest;
    opts.prefilter = false;

    for (int s = 0; s < n_sq; ++s) {
        for (std::size_t y = 0; y < h; ++y) {
            const double yd = static_cast<double>(y);
            for (std::size_t x = 0; x < w; ++x) {
                const std::size_t i = y * w + x;
                packed[i * 2 + 0] = cur_y[i];
                packed[i * 2 + 1] = cur_x[i];
                map_y[i] = yd + cur_y[i];
                map_x[i] = static_cast<double>(x) + cur_x[i];
            }
        }
        remap_2d_into(packed.data(), map_y.data(), map_x.data(), sampled.data(),
                      PixelType::float64, PixelType::float64, PixelType::float64,
                      h, w, 2, h, w, opts);
        for (std::size_t i = 0; i < n; ++i) {
            next_y[i] = cur_y[i] + sampled[i * 2 + 0];
            next_x[i] = cur_x[i] + sampled[i * 2 + 1];
        }
        cur_y.swap(next_y);
        cur_x.swap(next_x);
    }

    std::memcpy(out_y, cur_y.data(), n * sizeof(double));
    std::memcpy(out_x, cur_x.data(), n * sizeof(double));
}

void upsample_field(
    const double* src_y,
    const double* src_x,
    std::size_t src_h,
    std::size_t src_w,
    double* dst_y,
    double* dst_x,
    std::size_t dst_h,
    std::size_t dst_w) {
    WindowedResampleOptions ropts;
    ropts.kernel = ResampleKernel::bilinear;
    windowed_resample_into(src_y, dst_y, PixelType::float64, src_h, src_w, dst_h, dst_w, 1, ropts);
    windowed_resample_into(src_x, dst_x, PixelType::float64, src_h, src_w, dst_h, dst_w, 1, ropts);
    const double sy = static_cast<double>(dst_h) / static_cast<double>(src_h);
    const double sx = static_cast<double>(dst_w) / static_cast<double>(src_w);
    const std::size_t n = dst_h * dst_w;
    for (std::size_t i = 0; i < n; ++i) {
        dst_y[i] *= sy;
        dst_x[i] *= sx;
    }
}

// Damped 2D Newton displacement field inversion: solves v(x) + u(x + v(x)) = 0.
void invert_displacement_field(
    const double* uy,
    const double* ux,
    double* vy,
    double* vx,
    std::size_t h,
    std::size_t w,
    int max_iters,
    bool warm_start) {
    const std::size_t n = h * w;
    if (!warm_start) {
        for (std::size_t i = 0; i < n; ++i) {
            vy[i] = -uy[i];
            vx[i] = -ux[i];
        }
    }
    std::vector<double> uy_gy, uy_gx, ux_gy, ux_gx;
    compute_gradients_2d(uy, h, w, uy_gy, uy_gx);
    compute_gradients_2d(ux, h, w, ux_gy, ux_gx);

    std::vector<double> u_packed(n * 6);
    for (std::size_t i = 0; i < n; ++i) {
        u_packed[i * 6 + 0] = uy[i];
        u_packed[i * 6 + 1] = ux[i];
        u_packed[i * 6 + 2] = uy_gy[i];
        u_packed[i * 6 + 3] = uy_gx[i];
        u_packed[i * 6 + 4] = ux_gy[i];
        u_packed[i * 6 + 5] = ux_gx[i];
    }
    std::vector<double> map_y(n), map_x(n), sampled(n * 6);
    RemapOptions opts;
    opts.order = RemapOrder::cubic;
    opts.border = GaussianBorder::nearest;
    opts.prefilter = false;

    for (int it = 0; it < max_iters; ++it) {
        for (std::size_t y = 0; y < h; ++y) {
            const double yd = static_cast<double>(y);
            for (std::size_t x = 0; x < w; ++x) {
                const std::size_t i = y * w + x;
                map_y[i] = yd + vy[i];
                map_x[i] = static_cast<double>(x) + vx[i];
            }
        }
        remap_2d_into(u_packed.data(), map_y.data(), map_x.data(), sampled.data(),
                      PixelType::float64, PixelType::float64, PixelType::float64,
                      h, w, 6, h, w, opts);
        double max_upd = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const double ry = vy[i] + sampled[i * 6 + 0];
            const double rx = vx[i] + sampled[i * 6 + 1];
            const double m00 = 1.0 + sampled[i * 6 + 2];
            const double m01 = sampled[i * 6 + 3];
            const double m10 = sampled[i * 6 + 4];
            const double m11 = 1.0 + sampled[i * 6 + 5];
            const double det = m00 * m11 - m01 * m10;
            double dy = 0.0, dx = 0.0;
            if (det > 0.05) {
                dy = -(m11 * ry - m01 * rx) / det;
                dx = -(-m10 * ry + m00 * rx) / det;
            } else {
                dy = -0.5 * ry;
                dx = -0.5 * rx;
            }
            const double step_n = std::hypot(dy, dx);
            if (step_n > 1.0) {
                const double sc = 1.0 / step_n;
                dy *= sc;
                dx *= sc;
            }
            vy[i] += dy;
            vx[i] += dx;
            if (step_n > max_upd) max_upd = step_n;
        }
        if (max_upd < 1e-4) break;
    }
}

// Intensity range mapping for MI Parzen windows: maps [min_v, max_v] -> [2.5, B - 3.5]
// so cubic B-spline support [-2, 2] stays strictly inside [0, B - 1].
struct BinMapping {
    int num_bins = 32;
    double offset = 2.5;
    double scale = 1.0;
    double min_bin = 2.0;
    double max_bin = 28.9999;

    static BinMapping create(const double* data, std::size_t n, int bins) {
        BinMapping m;
        m.num_bins = bins;
        auto [mn_it, mx_it] = std::minmax_element(data, data + n);
        const double mn = *mn_it;
        const double mx = *mx_it;
        const double span = mx - mn;
        m.offset = 2.5;
        m.min_bin = 2.0;
        m.max_bin = static_cast<double>(bins) - 3.0001;
        const double target_span = std::max(1.0, static_cast<double>(bins) - 6.0);
        m.scale = (span > 1e-12) ? (target_span / span) : 0.0;
        m.offset = 2.5 - mn * m.scale;
        if (span <= 1e-12) {
            m.offset = 0.5 * static_cast<double>(bins - 1);
        }
        return m;
    }

    inline int quantize_fixed(double v) const noexcept {
        const double b = std::clamp(v * scale + offset, min_bin, max_bin);
        return static_cast<int>(std::llround(b));
    }

    inline double to_bin_moving(double v) const noexcept {
        return std::clamp(v * scale + offset, min_bin, max_bin);
    }
};

// Precomputed 3x3 homogeneous matrix helpers for Mattes MI
void params_to_matrix(
    const double* p,
    MattesTransformType kind,
    double cx,
    double cy,
    double ang_scale,
    std::array<double, 9>& M) noexcept {
    double a00 = 1.0, a01 = 0.0, a10 = 0.0, a11 = 1.0;
    double tx = 0.0, ty = 0.0;
    if (kind == MattesTransformType::translation) {
        tx = p[0];
        ty = p[1];
    } else if (kind == MattesTransformType::rigid) {
        const double theta = p[0] / ang_scale;
        const double ct = std::cos(theta);
        const double st = std::sin(theta);
        a00 = ct;  a01 = -st;
        a10 = st;  a11 = ct;
        tx = p[1];
        ty = p[2];
    } else {
        a00 = 1.0 + p[0] / ang_scale;
        a01 = p[1] / ang_scale;
        a10 = p[2] / ang_scale;
        a11 = 1.0 + p[3] / ang_scale;
        tx = p[4];
        ty = p[5];
    }
    M[0] = a00;
    M[1] = a01;
    M[2] = cx + tx - a00 * cx - a01 * cy;
    M[3] = a10;
    M[4] = a11;
    M[5] = cy + ty - a10 * cx - a11 * cy;
    M[6] = 0.0;
    M[7] = 0.0;
    M[8] = 1.0;
}

void matrix_to_params(
    const std::array<double, 9>& M,
    MattesTransformType kind,
    double cx,
    double cy,
    double ang_scale,
    std::vector<double>& p) {
    const double tx = M[0] * cx + M[1] * cy + M[2] - cx;
    const double ty = M[3] * cx + M[4] * cy + M[5] - cy;
    if (kind == MattesTransformType::translation) {
        p.assign({tx, ty});
    } else if (kind == MattesTransformType::rigid) {
        const double theta = std::atan2(M[3], M[0]);
        p.assign({theta * ang_scale, tx, ty});
    } else {
        p.assign({
            (M[0] - 1.0) * ang_scale,
            M[1] * ang_scale,
            M[3] * ang_scale,
            (M[4] - 1.0) * ang_scale,
            tx,
            ty,
        });
    }
}

// Compute separable 2D local box sums of radius r using 1D sliding window.
void box_sum_2d(const double* src, double* dst, std::size_t h, std::size_t w, int radius) {
    const std::ptrdiff_t hi = static_cast<std::ptrdiff_t>(h);
    const std::ptrdiff_t wi = static_cast<std::ptrdiff_t>(w);
    const std::ptrdiff_t r = static_cast<std::ptrdiff_t>(radius);
    std::vector<double> tmp(h * w);

    // Horizontal pass
    for (std::ptrdiff_t y = 0; y < hi; ++y) {
        const double* row = src + y * wi;
        double* out_row = tmp.data() + y * wi;
        double acc = 0.0;
        for (std::ptrdiff_t x = 0; x <= std::min(r, wi - 1); ++x) {
            acc += row[x];
        }
        out_row[0] = acc;
        for (std::ptrdiff_t x = 1; x < wi; ++x) {
            if (x + r < wi) acc += row[x + r];
            if (x - r - 1 >= 0) acc -= row[x - r - 1];
            out_row[x] = acc;
        }
    }

    // Vertical pass
    for (std::ptrdiff_t x = 0; x < wi; ++x) {
        double acc = 0.0;
        for (std::ptrdiff_t y = 0; y <= std::min(r, hi - 1); ++y) {
            acc += tmp[y * wi + x];
        }
        dst[x] = acc;
        for (std::ptrdiff_t y = 1; y < hi; ++y) {
            if (y + r < hi) acc += tmp[(y + r) * wi + x];
            if (y - r - 1 >= 0) acc -= tmp[(y - r - 1) * wi + x];
            dst[y * wi + x] = acc;
        }
    }
}

} // namespace

MattesTransformType parse_mattes_transform(const std::string& name) {
    const std::string low = to_lower_ascii(name);
    if (low == "translation") return MattesTransformType::translation;
    if (low == "rigid") return MattesTransformType::rigid;
    if (low == "affine") return MattesTransformType::affine;
    throw std::invalid_argument("Unsupported Mattes MI transform: " + name);
}

NonrigidMetric parse_nonrigid_metric(const std::string& name) {
    const std::string low = to_lower_ascii(name);
    if (low == "ssd") return NonrigidMetric::ssd;
    if (low == "ncc") return NonrigidMetric::ncc;
    if (low == "mi") return NonrigidMetric::mi;
    throw std::invalid_argument("Unsupported nonrigid metric: " + name);
}

// ============================================================================
// 1. Multiresolution Mattes Mutual Information Registration
// ============================================================================

bool register_mattes_mi(
    const double* fixed,
    std::size_t fixed_h,
    std::size_t fixed_w,
    const double* moving,
    std::size_t moving_h,
    std::size_t moving_w,
    const MattesMiOptions& opts,
    MattesMiResult& result) {
    if (!fixed || !moving || fixed_h < 2 || fixed_w < 2 || moving_h < 2 || moving_w < 2) {
        return false;
    }
    if (opts.num_bins < 6 || opts.levels < 1 || opts.max_iters < 1 ||
        !std::isfinite(opts.tol) || opts.tol <= 0.0) {
        return false;
    }
    const std::size_t fn = fixed_h * fixed_w;
    const std::size_t mn = moving_h * moving_w;
    if (!all_finite(fixed, fn) || !all_finite(moving, mn)) {
        return false;
    }

    result.matrix = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    result.mi = 0.0;
    result.converged = false;
    result.warped.assign(fn, 0.0);

    // Check constant images
    auto [f_mn, f_mx] = std::minmax_element(fixed, fixed + fn);
    auto [m_mn, m_mx] = std::minmax_element(moving, moving + mn);
    if (*f_mx - *f_mn <= 1e-12 || *m_mx - *m_mn <= 1e-12) {
        result.converged = true;
        warp_scalar_with_flow(moving, moving_h, moving_w,
                              std::vector<double>(fn, 0.0).data(),
                              std::vector<double>(fn, 0.0).data(),
                              fixed_h, fixed_w, result.warped.data(),
                              RemapOrder::cubic, GaussianBorder::constant, true);
        return true;
    }

    const auto f_pyr = build_pyramid(fixed, fixed_h, fixed_w, opts.levels);
    const auto m_pyr = build_pyramid(moving, moving_h, moving_w, static_cast<int>(f_pyr.size()));
    const std::size_t num_levels = std::min(f_pyr.size(), m_pyr.size());

    // Maintain full-resolution matrix M_full across levels
    std::array<double, 9> M_full{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    const int B = opts.num_bins;
    bool last_converged = false;

    for (std::size_t lvl = num_levels; lvl-- > 0;) {
        const ImageLevel& fl = f_pyr[lvl];
        const ImageLevel& ml = m_pyr[lvl];
        const std::size_t f_pix = fl.h * fl.w;
        const std::size_t m_pix = ml.h * ml.w;

        // Prefilter moving image once for C^2 cubic B-spline interpolation
        std::vector<double> m_coeff(m_pix);
        spline_filter_into(ml.data.data(), m_coeff.data(), {ml.h, ml.w}, 3, GaussianBorder::mirror);

        const BinMapping f_map = BinMapping::create(fl.data.data(), f_pix, B);
        const BinMapping m_map = BinMapping::create(ml.data.data(), m_pix, B);

        std::vector<int> f_bins(f_pix);
        for (std::size_t i = 0; i < f_pix; ++i) {
            f_bins[i] = f_map.quantize_fixed(fl.data[i]);
        }

        // Convert M_full -> M_lvl via pixel-center scale mapping:
        // x_full = sf_x * x_lvl + 0.5*(sf_x - 1), x'_lvl = (x'_full - 0.5*(sm_x - 1)) / sm_x
        std::array<double, 9> M_lvl = M_full;
        {
            const double sfx = fl.scale_x, sfy = fl.scale_y;
            const double smx = ml.scale_x, smy = ml.scale_y;
            const double tfx = 0.5 * (sfx - 1.0);
            const double tfy = 0.5 * (sfy - 1.0);
            const double tmx = 0.5 * (smx - 1.0);
            const double tmy = 0.5 * (smy - 1.0);
            M_lvl[0] = (M_full[0] * sfx) / smx;
            M_lvl[1] = (M_full[1] * sfy) / smx;
            M_lvl[2] = (M_full[0] * tfx + M_full[1] * tfy + M_full[2] - tmx) / smx;
            M_lvl[3] = (M_full[3] * sfx) / smy;
            M_lvl[4] = (M_full[4] * sfy) / smy;
            M_lvl[5] = (M_full[3] * tfx + M_full[4] * tfy + M_full[5] - tmy) / smy;
        }

        const double cx = 0.5 * static_cast<double>(fl.w - 1);
        const double cy = 0.5 * static_cast<double>(fl.h - 1);
        const double ang_scale = 0.25 * static_cast<double>(std::max(fl.h, fl.w));

        std::vector<double> p0;
        matrix_to_params(M_lvl, opts.transform, cx, cy, ang_scale, p0);
        const std::size_t n_params = p0.size();

        // Bounds to prevent degenerate collapse out of image domain
        std::vector<double> lb(n_params), ub(n_params);
        const double max_tx = 0.75 * static_cast<double>(fl.w);
        const double max_ty = 0.75 * static_cast<double>(fl.h);
        if (opts.transform == MattesTransformType::translation) {
            lb = {-max_tx, -max_ty};
            ub = {max_tx, max_ty};
        } else if (opts.transform == MattesTransformType::rigid) {
            const double max_ang = 3.14159265358979323846 * ang_scale;
            lb = {-max_ang, -max_tx, -max_ty};
            ub = {max_ang, max_tx, max_ty};
        } else {
            const double max_lin = 0.7 * ang_scale;
            lb = {-max_lin, -max_lin, -max_lin, -max_lin, -max_tx, -max_ty};
            ub = {max_lin, max_lin, max_lin, max_lin, max_tx, max_ty};
        }

        struct SampleRecord {
            std::size_t f_idx;
            int f_bin;
            int m_b0;
            double m_t;
            double weight;
            double dw_dx;
            double dw_dy;
            double gx;
            double gy;
        };
        std::vector<SampleRecord> samples;
        samples.reserve(f_pix);
        std::vector<double> hist(static_cast<std::size_t>(B * B), 0.0);
        std::vector<double> pf(static_cast<std::size_t>(B), 0.0);
        std::vector<double> pm(static_cast<std::size_t>(B), 0.0);
        std::vector<double> log_ratio(static_cast<std::size_t>(B * B), 0.0);

        auto objective = [&](const double* p, double* grad) -> double {
            std::array<double, 9> M{};
            params_to_matrix(p, opts.transform, cx, cy, ang_scale, M);

            std::fill(hist.begin(), hist.end(), 0.0);
            samples.clear();
            double total_w = 0.0;

            for (std::size_t y = 0; y < fl.h; ++y) {
                const double yd = static_cast<double>(y);
                for (std::size_t x = 0; x < fl.w; ++x) {
                    const double xd = static_cast<double>(x);
                    const double xp = M[0] * xd + M[1] * yd + M[2];
                    const double yp = M[3] * xd + M[4] * yd + M[5];
                    double wi = 0.0, dwx = 0.0, dwy = 0.0;
                    boundary_weight_2d(xp, yp, ml.w, ml.h, 1.5, wi, dwx, dwy);
                    if (wi <= 0.0) continue;

                    double mval = 0.0, mgx = 0.0, mgy = 0.0;
                    eval_cubic_bspline_2d(m_coeff.data(), ml.h, ml.w, xp, yp, mval, mgx, mgy);
                    const double bm = m_map.to_bin_moving(mval);
                    const double bm_floor = std::floor(bm);
                    const int m0 = static_cast<int>(bm_floor) - 1;
                    const double mt = bm - bm_floor;
                    double bw[4];
                    cubic_bspline_weights(mt, bw);

                    const std::size_t idx = y * fl.w + x;
                    const int fb = f_bins[idx];
                    double* hrow = hist.data() + static_cast<std::size_t>(fb) * B;
                    for (int r = 0; r < 4; ++r) {
                        hrow[m0 + r] += wi * bw[r];
                    }
                    total_w += wi;

                    if (grad) {
                        samples.push_back({idx, fb, m0, mt, wi, dwx, dwy, mgx, mgy});
                    }
                }
            }

            if (total_w <= 1e-6) {
                if (grad) std::fill_n(grad, n_params, 0.0);
                return 0.0;
            }

            const double inv_w = 1.0 / total_w;
            std::fill(pf.begin(), pf.end(), 0.0);
            std::fill(pm.begin(), pm.end(), 0.0);
            for (int k = 0; k < B; ++k) {
                double row_sum = 0.0;
                const double* hrow = hist.data() + static_cast<std::size_t>(k) * B;
                for (int m = 0; m < B; ++m) {
                    const double pkm = hrow[m] * inv_w;
                    row_sum += pkm;
                    pm[m] += pkm;
                }
                pf[k] = row_sum;
            }

            double mi = 0.0;
            constexpr double kEps = 1e-16;
            for (int k = 0; k < B; ++k) {
                if (pf[k] <= kEps) {
                    std::fill_n(log_ratio.data() + static_cast<std::size_t>(k) * B, B, 0.0);
                    continue;
                }
                const double* hrow = hist.data() + static_cast<std::size_t>(k) * B;
                double* lrow = log_ratio.data() + static_cast<std::size_t>(k) * B;
                for (int m = 0; m < B; ++m) {
                    const double pkm = hrow[m] * inv_w;
                    if (pkm > kEps && pm[m] > kEps) {
                        const double lr = std::log(pkm / (pf[k] * pm[m]));
                        lrow[m] = lr;
                        mi += pkm * lr;
                    } else {
                        lrow[m] = 0.0;
                    }
                }
            }
            mi = std::max(0.0, mi);

            if (grad) {
                std::fill_n(grad, n_params, 0.0);
                const double theta = (opts.transform == MattesTransformType::rigid) ? (p[0] / ang_scale) : 0.0;
                const double ct = std::cos(theta);
                const double st = std::sin(theta);

                for (const SampleRecord& s : samples) {
                    double bw[4], dbw[4];
                    cubic_bspline_weights(s.m_t, bw);
                    cubic_bspline_derivs(s.m_t, dbw);
                    const double* lrow = log_ratio.data() + static_cast<std::size_t>(s.f_bin) * B;
                    double s_val = 0.0;
                    double s_drv = 0.0;
                    for (int r = 0; r < 4; ++r) {
                        const double lr = lrow[s.m_b0 + r];
                        s_val += bw[r] * lr;
                        s_drv += dbw[r] * lr;
                    }
                    s_drv *= m_map.scale;

                    const double fx_c = static_cast<double>(s.f_idx % fl.w) - cx;
                    const double fy_c = static_cast<double>(s.f_idx / fl.w) - cy;
                    const double dmi_dxp = inv_w * (s.weight * s_drv * s.gx + (s_val - mi) * s.dw_dx);
                    const double dmi_dyp = inv_w * (s.weight * s_drv * s.gy + (s_val - mi) * s.dw_dy);

                    if (opts.transform == MattesTransformType::translation) {
                        grad[0] -= dmi_dxp;
                        grad[1] -= dmi_dyp;
                    } else if (opts.transform == MattesTransformType::rigid) {
                        const double dx_dtheta = (-st * fx_c - ct * fy_c) / ang_scale;
                        const double dy_dtheta = (ct * fx_c - st * fy_c) / ang_scale;
                        grad[0] -= dmi_dxp * dx_dtheta + dmi_dyp * dy_dtheta;
                        grad[1] -= dmi_dxp;
                        grad[2] -= dmi_dyp;
                    } else {
                        grad[0] -= dmi_dxp * (fx_c / ang_scale);
                        grad[1] -= dmi_dxp * (fy_c / ang_scale);
                        grad[2] -= dmi_dyp * (fx_c / ang_scale);
                        grad[3] -= dmi_dyp * (fy_c / ang_scale);
                        grad[4] -= dmi_dxp;
                        grad[5] -= dmi_dyp;
                    }
                }
            }

            return -mi;
        };

        optimize::LbfgsOptions lopts;
        lopts.max_iters = static_cast<std::size_t>(opts.max_iters);
        lopts.gtol = opts.tol;
        lopts.ftol = std::min(opts.tol * 0.01, 1e-12);
        lopts.m = 10;

        const optimize::OptResult opt_res = optimize::lbfgs_minimize(
            n_params, p0.data(), objective, lb.data(), ub.data(), lopts, true);
        last_converged = opt_res.converged;

        params_to_matrix(opt_res.x.data(), opts.transform, cx, cy, ang_scale, M_lvl);
        // Convert M_lvl back to M_full
        {
            const double sfx = fl.scale_x, sfy = fl.scale_y;
            const double smx = ml.scale_x, smy = ml.scale_y;
            const double tfx = 0.5 * (sfx - 1.0);
            const double tfy = 0.5 * (sfy - 1.0);
            const double tmx = 0.5 * (smx - 1.0);
            const double tmy = 0.5 * (smy - 1.0);
            M_full[0] = (M_lvl[0] * smx) / sfx;
            M_full[1] = (M_lvl[1] * smx) / sfy;
            M_full[2] = smx * M_lvl[2] + tmx - M_full[0] * tfx - M_full[1] * tfy;
            M_full[3] = (M_lvl[3] * smy) / sfx;
            M_full[4] = (M_lvl[4] * smy) / sfy;
            M_full[5] = smy * M_lvl[5] + tmy - M_full[3] * tfx - M_full[4] * tfy;
            M_full[6] = 0.0;
            M_full[7] = 0.0;
            M_full[8] = 1.0;
        }
        if (lvl == 0) {
            result.mi = std::max(0.0, -opt_res.cost);
        }
    }

    result.matrix = M_full;
    result.converged = last_converged;

    // Warp full-resolution moving image using M_full
    std::vector<double> map_y(fn), map_x(fn);
    for (std::size_t y = 0; y < fixed_h; ++y) {
        const double yd = static_cast<double>(y);
        for (std::size_t x = 0; x < fixed_w; ++x) {
            const double xd = static_cast<double>(x);
            const std::size_t idx = y * fixed_w + x;
            map_x[idx] = M_full[0] * xd + M_full[1] * yd + M_full[2];
            map_y[idx] = M_full[3] * xd + M_full[4] * yd + M_full[5];
        }
    }
    RemapOptions ropts;
    ropts.order = RemapOrder::cubic;
    ropts.border = GaussianBorder::constant;
    ropts.cval = 0.0;
    ropts.prefilter = true;
    return remap_2d_into(moving, map_y.data(), map_x.data(), result.warped.data(),
                         PixelType::float64, PixelType::float64, PixelType::float64,
                         moving_h, moving_w, 1, fixed_h, fixed_w, ropts);
}

// ============================================================================
// 2. Rueckert Multiresolution Cubic B-Spline FFD
// ============================================================================

namespace {

struct FfdGrid {
    std::size_t ny = 0;
    std::size_t nx = 0;
    double dy = 1.0;
    double dx = 1.0;

    static FfdGrid create(std::size_t img_h, std::size_t img_w, double spacing) {
        FfdGrid g;
        g.dy = std::max(4.0, spacing);
        g.dx = std::max(4.0, spacing);
        const std::size_t cells_y = std::max<std::size_t>(
            1, static_cast<std::size_t>(std::ceil(static_cast<double>(img_h - 1) / g.dy)));
        const std::size_t cells_x = std::max<std::size_t>(
            1, static_cast<std::size_t>(std::ceil(static_cast<double>(img_w - 1) / g.dx)));
        // Control points 0..ny-1 where index 1 aligns with coord 0 and ny-2 aligns with >= img_h-1
        g.ny = cells_y + 3;
        g.nx = cells_x + 3;
        return g;
    }

    std::size_t num_ctrl() const noexcept { return ny * nx; }
};

void evaluate_ffd_field(
    const FfdGrid& grid,
    const double* cy,
    const double* cx,
    std::size_t h,
    std::size_t w,
    double* disp_y,
    double* disp_x) {
    for (std::size_t y = 0; y < h; ++y) {
        const double v = 1.0 + static_cast<double>(y) / grid.dy;
        const double fv = std::floor(v);
        const std::size_t j0 = static_cast<std::size_t>(std::max<std::ptrdiff_t>(0, static_cast<std::ptrdiff_t>(fv) - 1));
        double wy[4];
        cubic_bspline_weights(v - fv, wy);
        for (std::size_t x = 0; x < w; ++x) {
            const double u = 1.0 + static_cast<double>(x) / grid.dx;
            const double fu = std::floor(u);
            const std::size_t i0 = static_cast<std::size_t>(std::max<std::ptrdiff_t>(0, static_cast<std::ptrdiff_t>(fu) - 1));
            double wx[4];
            cubic_bspline_weights(u - fu, wx);

            double dy_val = 0.0;
            double dx_val = 0.0;
            for (int a = 0; a < 4; ++a) {
                const std::size_t jy = std::min(j0 + static_cast<std::size_t>(a), grid.ny - 1);
                const std::size_t row_off = jy * grid.nx;
                double ry = 0.0;
                double rx = 0.0;
                for (int b = 0; b < 4; ++b) {
                    const std::size_t ix = std::min(i0 + static_cast<std::size_t>(b), grid.nx - 1);
                    ry += wx[b] * cy[row_off + ix];
                    rx += wx[b] * cx[row_off + ix];
                }
                dy_val += wy[a] * ry;
                dx_val += wy[a] * rx;
            }
            const std::size_t idx = y * w + x;
            disp_y[idx] = dy_val;
            disp_x[idx] = dx_val;
        }
    }
}

void fit_ffd_from_displacement(
    const FfdGrid& grid,
    const double* disp_y,
    const double* disp_x,
    std::size_t h,
    std::size_t w,
    double* cy,
    double* cx) {
    const std::size_t nc = grid.num_ctrl();
    std::vector<double> sy(nc), sx(nc);
    std::vector<double> map_y(nc), map_x(nc);
    for (std::size_t j = 0; j < grid.ny; ++j) {
        const double py = (static_cast<double>(j) - 1.0) * grid.dy;
        for (std::size_t i = 0; i < grid.nx; ++i) {
            const std::size_t idx = j * grid.nx + i;
            map_y[idx] = py;
            map_x[idx] = (static_cast<double>(i) - 1.0) * grid.dx;
        }
    }
    RemapOptions ropts;
    ropts.order = RemapOrder::linear;
    ropts.border = GaussianBorder::nearest;
    ropts.prefilter = false;
    remap_2d_into(disp_y, map_y.data(), map_x.data(), sy.data(),
                  PixelType::float64, PixelType::float64, PixelType::float64,
                  h, w, 1, grid.ny, grid.nx, ropts);
    remap_2d_into(disp_x, map_y.data(), map_x.data(), sx.data(),
                  PixelType::float64, PixelType::float64, PixelType::float64,
                  h, w, 1, grid.ny, grid.nx, ropts);
    spline_filter_into(sy.data(), cy, {grid.ny, grid.nx}, 3, GaussianBorder::nearest);
    spline_filter_into(sx.data(), cx, {grid.ny, grid.nx}, 3, GaussianBorder::nearest);
}

} // namespace

bool register_bspline_ffd(
    const double* fixed,
    const double* moving,
    std::size_t height,
    std::size_t width,
    const BsplineFfdOptions& opts,
    NonrigidFieldResult& result) {
    if (!fixed || !moving || height < 4 || width < 4) {
        return false;
    }
    if (opts.grid_spacing < 2 || opts.levels < 1 || opts.max_iters < 1 ||
        !std::isfinite(opts.reg_weight) || opts.reg_weight < 0.0) {
        return false;
    }
    const std::size_t n_full = height * width;
    if (!all_finite(fixed, n_full) || !all_finite(moving, n_full)) {
        return false;
    }

    result.disp_y.assign(n_full, 0.0);
    result.disp_x.assign(n_full, 0.0);
    result.warped.assign(n_full, 0.0);

    auto [f_mn, f_mx] = std::minmax_element(fixed, fixed + n_full);
    auto [m_mn, m_mx] = std::minmax_element(moving, moving + n_full);
    const double global_mn = std::min(*f_mn, *m_mn);
    const double global_mx = std::max(*f_mx, *m_mx);
    if (*f_mx - *f_mn <= 1e-12 || *m_mx - *m_mn <= 1e-12) {
        std::memcpy(result.warped.data(), moving, n_full * sizeof(double));
        return true;
    }
    double f_mean = 0.0;
    for (std::size_t i = 0; i < n_full; ++i) f_mean += fixed[i];
    f_mean /= static_cast<double>(n_full);
    double f_var = 0.0;
    for (std::size_t i = 0; i < n_full; ++i) {
        const double d = fixed[i] - f_mean;
        f_var += d * d;
    }
    const double f_std = std::sqrt(f_var / static_cast<double>(n_full));
    const double ssd_scale = (f_std > 1e-12) ? (1.0 / f_std) : (1.0 / std::max(1e-12, global_mx - global_mn));
    const double norm_scale = (opts.metric == NonrigidMetric::ssd)
        ? ssd_scale
        : (1.0 / std::max(1e-12, global_mx - global_mn));

    const auto f_pyr = build_pyramid(fixed, height, width, opts.levels);
    const auto m_pyr = build_pyramid(moving, height, width, static_cast<int>(f_pyr.size()));
    const std::size_t num_levels = f_pyr.size();

    std::vector<double> prev_dy, prev_dx;
    std::size_t prev_h = 0, prev_w = 0;

    for (std::size_t lvl = num_levels; lvl-- > 0;) {
        const std::size_t lh = f_pyr[lvl].h;
        const std::size_t lw = f_pyr[lvl].w;
        const std::size_t ln = lh * lw;

        std::vector<double> fl_norm(ln), ml_norm(ln);
        for (std::size_t i = 0; i < ln; ++i) {
            fl_norm[i] = (f_pyr[lvl].data[i] - global_mn) * norm_scale;
            ml_norm[i] = (m_pyr[lvl].data[i] - global_mn) * norm_scale;
        }

        std::vector<double> m_coeff(ln);
        spline_filter_into(ml_norm.data(), m_coeff.data(), {lh, lw}, 3, GaussianBorder::mirror);

        const FfdGrid grid = FfdGrid::create(lh, lw, static_cast<double>(opts.grid_spacing));
        const std::size_t nc = grid.num_ctrl();
        std::vector<double> p0(2 * nc, 0.0);

        if (!prev_dy.empty()) {
            std::vector<double> up_dy(ln), up_dx(ln);
            upsample_field(prev_dy.data(), prev_dx.data(), prev_h, prev_w, up_dy.data(), up_dx.data(), lh, lw);
            fit_ffd_from_displacement(grid, up_dy.data(), up_dx.data(), lh, lw, p0.data(), p0.data() + nc);
        }

        // Precompute B-spline basis tables along y and x for fast objective & gradient evaluation
        struct AxisBasis {
            std::size_t i0 = 0;
            double w[4]{};
            double dw[4]{};
            double d2w[4]{};
        };
        std::vector<AxisBasis> basis_y(lh), basis_x(lw);
        for (std::size_t y = 0; y < lh; ++y) {
            const double v = 1.0 + static_cast<double>(y) / grid.dy;
            const double fv = std::floor(v);
            basis_y[y].i0 = static_cast<std::size_t>(std::max<std::ptrdiff_t>(0, static_cast<std::ptrdiff_t>(fv) - 1));
            const double t = v - fv;
            cubic_bspline_weights(t, basis_y[y].w);
            cubic_bspline_derivs(t, basis_y[y].dw);
            cubic_bspline_derivs2(t, basis_y[y].d2w);
        }
        for (std::size_t x = 0; x < lw; ++x) {
            const double u = 1.0 + static_cast<double>(x) / grid.dx;
            const double fu = std::floor(u);
            basis_x[x].i0 = static_cast<std::size_t>(std::max<std::ptrdiff_t>(0, static_cast<std::ptrdiff_t>(fu) - 1));
            const double t = u - fu;
            cubic_bspline_weights(t, basis_x[x].w);
            cubic_bspline_derivs(t, basis_x[x].dw);
            cubic_bspline_derivs2(t, basis_x[x].d2w);
        }

        constexpr int kMiBins = 32;
        const BinMapping f_map = BinMapping::create(fl_norm.data(), ln, kMiBins);
        const BinMapping m_map = BinMapping::create(ml_norm.data(), ln, kMiBins);
        std::vector<int> f_bins(ln);
        for (std::size_t i = 0; i < ln; ++i) {
            f_bins[i] = f_map.quantize_fixed(fl_norm[i]);
        }

        std::vector<double> w_img(ln), mgx(ln), mgy(ln), bweight(ln), bdwx(ln), bdwy(ln);
        std::vector<double> hist(static_cast<std::size_t>(kMiBins * kMiBins), 0.0);
        std::vector<double> pf(static_cast<std::size_t>(kMiBins), 0.0);
        std::vector<double> pm(static_cast<std::size_t>(kMiBins), 0.0);
        std::vector<double> log_ratio(static_cast<std::size_t>(kMiBins * kMiBins), 0.0);
        std::vector<int> m0_arr(ln);
        std::vector<double> mt_arr(ln);

        const double max_disp = 0.45 * static_cast<double>(std::max(lh, lw));
        std::vector<double> lb(2 * nc, -max_disp), ub(2 * nc, max_disp);

        const double inv_dy2 = 1.0 / (grid.dy * grid.dy);
        const double inv_dx2 = 1.0 / (grid.dx * grid.dx);
        const double inv_dxdy = 1.0 / (grid.dx * grid.dy);

        auto objective = [&](const double* p, double* grad) -> double {
            const double* cy = p;
            const double* cx = p + nc;
            double* g_cy = grad ? grad : nullptr;
            double* g_cx = grad ? (grad + nc) : nullptr;
            if (grad) {
                std::fill_n(grad, 2 * nc, 0.0);
            }

            double total_w = 0.0;
            double e_bend = 0.0;
            const double inv_n = 1.0 / static_cast<double>(ln);

            for (std::size_t y = 0; y < lh; ++y) {
                const AxisBasis& by = basis_y[y];
                const double yd = static_cast<double>(y);
                for (std::size_t x = 0; x < lw; ++x) {
                    const AxisBasis& bx = basis_x[x];
                    const std::size_t idx = y * lw + x;

                    double dy_v = 0.0, dx_v = 0.0;
                    double dyy_y = 0.0, dxy_y = 0.0, dxx_y = 0.0;
                    double dyy_x = 0.0, dxy_x = 0.0, dxx_x = 0.0;

                    for (int a = 0; a < 4; ++a) {
                        const std::size_t jy = std::min(by.i0 + static_cast<std::size_t>(a), grid.ny - 1);
                        const std::size_t roff = jy * grid.nx;
                        double r0y = 0.0, r1y = 0.0, r2y = 0.0;
                        double r0x = 0.0, r1x = 0.0, r2x = 0.0;
                        for (int b = 0; b < 4; ++b) {
                            const std::size_t ix = std::min(bx.i0 + static_cast<std::size_t>(b), grid.nx - 1);
                            const double cyv = cy[roff + ix];
                            const double cxv = cx[roff + ix];
                            r0y += bx.w[b] * cyv;
                            r1y += bx.dw[b] * cyv;
                            r2y += bx.d2w[b] * cyv;
                            r0x += bx.w[b] * cxv;
                            r1x += bx.dw[b] * cxv;
                            r2x += bx.d2w[b] * cxv;
                        }
                        dy_v += by.w[a] * r0y;
                        dx_v += by.w[a] * r0x;
                        if (opts.reg_weight > 0.0) {
                            dyy_y += by.d2w[a] * r0y;
                            dxy_y += by.dw[a] * r1y;
                            dxx_y += by.w[a] * r2y;
                            dyy_x += by.d2w[a] * r0x;
                            dxy_x += by.dw[a] * r1x;
                            dxx_x += by.w[a] * r2x;
                        }
                    }

                    if (opts.reg_weight > 0.0) {
                        dyy_y *= inv_dy2;
                        dxy_y *= inv_dxdy;
                        dxx_y *= inv_dx2;
                        dyy_x *= inv_dy2;
                        dxy_x *= inv_dxdy;
                        dxx_x *= inv_dx2;
                        e_bend += (dyy_y * dyy_y + 2.0 * dxy_y * dxy_y + dxx_y * dxx_y)
                                + (dyy_x * dyy_x + 2.0 * dxy_x * dxy_x + dxx_x * dxx_x);
                        if (grad) {
                            const double rw2 = 2.0 * opts.reg_weight * inv_n;
                            for (int a = 0; a < 4; ++a) {
                                const std::size_t jy = std::min(by.i0 + static_cast<std::size_t>(a), grid.ny - 1);
                                const std::size_t roff = jy * grid.nx;
                                for (int b = 0; b < 4; ++b) {
                                    const std::size_t ix = std::min(bx.i0 + static_cast<std::size_t>(b), grid.nx - 1);
                                    const double b_yy = by.d2w[a] * bx.w[b] * inv_dy2;
                                    const double b_xy = 2.0 * by.dw[a] * bx.dw[b] * inv_dxdy;
                                    const double b_xx = by.w[a] * bx.d2w[b] * inv_dx2;
                                    g_cy[roff + ix] += rw2 * (dyy_y * b_yy + dxy_y * b_xy + dxx_y * b_xx);
                                    g_cx[roff + ix] += rw2 * (dyy_x * b_yy + dxy_x * b_xy + dxx_x * b_xx);
                                }
                            }
                        }
                    }

                    const double xp = static_cast<double>(x) + dx_v;
                    const double yp = yd + dy_v;
                    double wi = 0.0, dwx = 0.0, dwy = 0.0;
                    boundary_weight_2d(xp, yp, lw, lh, 1.0, wi, dwx, dwy);
                    bweight[idx] = wi;
                    bdwx[idx] = dwx;
                    bdwy[idx] = dwy;
                    total_w += wi;

                    if (wi > 0.0) {
                        eval_cubic_bspline_2d(m_coeff.data(), lh, lw, xp, yp, w_img[idx], mgx[idx], mgy[idx]);
                    } else {
                        w_img[idx] = 0.0;
                        mgx[idx] = 0.0;
                        mgy[idx] = 0.0;
                    }
                }
            }

            e_bend *= opts.reg_weight * inv_n;
            if (total_w <= 1e-6) {
                return e_bend + 10.0;
            }
            const double inv_w = 1.0 / total_w;

            double data_cost = 0.0;
            if (opts.metric == NonrigidMetric::ssd) {
                double sum_sq = 0.0;
                for (std::size_t i = 0; i < ln; ++i) {
                    if (bweight[i] > 0.0) {
                        const double d = w_img[i] - fl_norm[i];
                        sum_sq += bweight[i] * d * d;
                    }
                }
                data_cost = 0.5 * sum_sq * inv_w;

                if (grad) {
                    for (std::size_t y = 0; y < lh; ++y) {
                        const AxisBasis& by = basis_y[y];
                        for (std::size_t x = 0; x < lw; ++x) {
                            const std::size_t idx = y * lw + x;
                            const double wi = bweight[idx];
                            if (wi <= 0.0 && bdwx[idx] == 0.0 && bdwy[idx] == 0.0) continue;
                            const double d = w_img[idx] - fl_norm[idx];
                            const double d_outer = (0.5 * d * d - data_cost);
                            const double g_dx = inv_w * (wi * d * mgx[idx] + d_outer * bdwx[idx]);
                            const double g_dy = inv_w * (wi * d * mgy[idx] + d_outer * bdwy[idx]);

                            const AxisBasis& bx = basis_x[x];
                            for (int a = 0; a < 4; ++a) {
                                const std::size_t jy = std::min(by.i0 + static_cast<std::size_t>(a), grid.ny - 1);
                                const std::size_t roff = jy * grid.nx;
                                for (int b = 0; b < 4; ++b) {
                                    const std::size_t ix = std::min(bx.i0 + static_cast<std::size_t>(b), grid.nx - 1);
                                    const double w_ab = by.w[a] * bx.w[b];
                                    g_cy[roff + ix] += w_ab * g_dy;
                                    g_cx[roff + ix] += w_ab * g_dx;
                                }
                            }
                        }
                    }
                }
            } else if (opts.metric == NonrigidMetric::ncc) {
                double mean_f = 0.0, mean_w = 0.0;
                for (std::size_t i = 0; i < ln; ++i) {
                    const double wi = bweight[i];
                    if (wi > 0.0) {
                        mean_f += wi * fl_norm[i];
                        mean_w += wi * w_img[i];
                    }
                }
                mean_f *= inv_w;
                mean_w *= inv_w;

                double sff = 0.0, sww = 0.0, sfw = 0.0;
                for (std::size_t i = 0; i < ln; ++i) {
                    const double wi = bweight[i];
                    if (wi > 0.0) {
                        const double df = fl_norm[i] - mean_f;
                        const double dw = w_img[i] - mean_w;
                        sff += wi * df * df;
                        sww += wi * dw * dw;
                        sfw += wi * df * dw;
                    }
                }
                const double denom = std::sqrt(std::max(1e-16, sff * sww));
                const double ncc = (sff > 1e-14 && sww > 1e-14) ? (sfw / denom) : 0.0;
                data_cost = 1.0 - ncc;

                if (grad && sff > 1e-14 && sww > 1e-14) {
                    const double inv_den = 1.0 / denom;
                    const double c_ww = sfw / sww;
                    const double c_ff = sfw / sff;
                    for (std::size_t y = 0; y < lh; ++y) {
                        const AxisBasis& by = basis_y[y];
                        for (std::size_t x = 0; x < lw; ++x) {
                            const std::size_t idx = y * lw + x;
                            const double wi = bweight[idx];
                            if (wi <= 0.0 && bdwx[idx] == 0.0 && bdwy[idx] == 0.0) continue;
                            const double df = fl_norm[idx] - mean_f;
                            const double dw = w_img[idx] - mean_w;
                            const double dE_dW = -wi * inv_den * (df - c_ww * dw);
                            const double dE_dw = -inv_den * (df * dw - 0.5 * c_ff * df * df - 0.5 * c_ww * dw * dw);
                            const double g_dx = dE_dW * mgx[idx] + dE_dw * bdwx[idx];
                            const double g_dy = dE_dW * mgy[idx] + dE_dw * bdwy[idx];

                            const AxisBasis& bx = basis_x[x];
                            for (int a = 0; a < 4; ++a) {
                                const std::size_t jy = std::min(by.i0 + static_cast<std::size_t>(a), grid.ny - 1);
                                const std::size_t roff = jy * grid.nx;
                                for (int b = 0; b < 4; ++b) {
                                    const std::size_t ix = std::min(bx.i0 + static_cast<std::size_t>(b), grid.nx - 1);
                                    const double w_ab = by.w[a] * bx.w[b];
                                    g_cy[roff + ix] += w_ab * g_dy;
                                    g_cx[roff + ix] += w_ab * g_dx;
                                }
                            }
                        }
                    }
                }
            } else {
                // Mutual Information
                std::fill(hist.begin(), hist.end(), 0.0);
                for (std::size_t i = 0; i < ln; ++i) {
                    const double wi = bweight[i];
                    if (wi <= 0.0) continue;
                    const double bm = m_map.to_bin_moving(w_img[i]);
                    const double bm_floor = std::floor(bm);
                    const int m0 = static_cast<int>(bm_floor) - 1;
                    const double mt = bm - bm_floor;
                    m0_arr[i] = m0;
                    mt_arr[i] = mt;
                    double bw[4];
                    cubic_bspline_weights(mt, bw);
                    double* hrow = hist.data() + static_cast<std::size_t>(f_bins[i]) * kMiBins;
                    for (int r = 0; r < 4; ++r) {
                        hrow[m0 + r] += wi * bw[r];
                    }
                }

                std::fill(pf.begin(), pf.end(), 0.0);
                std::fill(pm.begin(), pm.end(), 0.0);
                for (int k = 0; k < kMiBins; ++k) {
                    double rsum = 0.0;
                    const double* hrow = hist.data() + static_cast<std::size_t>(k) * kMiBins;
                    for (int m = 0; m < kMiBins; ++m) {
                        const double pkm = hrow[m] * inv_w;
                        rsum += pkm;
                        pm[m] += pkm;
                    }
                    pf[k] = rsum;
                }
                double mi = 0.0;
                constexpr double kEps = 1e-16;
                for (int k = 0; k < kMiBins; ++k) {
                    if (pf[k] <= kEps) {
                        std::fill_n(log_ratio.data() + static_cast<std::size_t>(k) * kMiBins, kMiBins, 0.0);
                        continue;
                    }
                    const double* hrow = hist.data() + static_cast<std::size_t>(k) * kMiBins;
                    double* lrow = log_ratio.data() + static_cast<std::size_t>(k) * kMiBins;
                    for (int m = 0; m < kMiBins; ++m) {
                        const double pkm = hrow[m] * inv_w;
                        if (pkm > kEps && pm[m] > kEps) {
                            const double lr = std::log(pkm / (pf[k] * pm[m]));
                            lrow[m] = lr;
                            mi += pkm * lr;
                        } else {
                            lrow[m] = 0.0;
                        }
                    }
                }
                mi = std::max(0.0, mi);
                data_cost = -mi;

                if (grad) {
                    for (std::size_t y = 0; y < lh; ++y) {
                        const AxisBasis& by = basis_y[y];
                        for (std::size_t x = 0; x < lw; ++x) {
                            const std::size_t idx = y * lw + x;
                            const double wi = bweight[idx];
                            if (wi <= 0.0) continue;
                            double bw[4], dbw[4];
                            cubic_bspline_weights(mt_arr[idx], bw);
                            cubic_bspline_derivs(mt_arr[idx], dbw);
                            const double* lrow = log_ratio.data() + static_cast<std::size_t>(f_bins[idx]) * kMiBins;
                            double s_val = 0.0, s_drv = 0.0;
                            for (int r = 0; r < 4; ++r) {
                                const double lr = lrow[m0_arr[idx] + r];
                                s_val += bw[r] * lr;
                                s_drv += dbw[r] * lr;
                            }
                            s_drv *= m_map.scale;
                            const double g_dx = -inv_w * (wi * s_drv * mgx[idx] + (s_val - mi) * bdwx[idx]);
                            const double g_dy = -inv_w * (wi * s_drv * mgy[idx] + (s_val - mi) * bdwy[idx]);

                            const AxisBasis& bx = basis_x[x];
                            for (int a = 0; a < 4; ++a) {
                                const std::size_t jy = std::min(by.i0 + static_cast<std::size_t>(a), grid.ny - 1);
                                const std::size_t roff = jy * grid.nx;
                                for (int b = 0; b < 4; ++b) {
                                    const std::size_t ix = std::min(bx.i0 + static_cast<std::size_t>(b), grid.nx - 1);
                                    const double w_ab = by.w[a] * bx.w[b];
                                    g_cy[roff + ix] += w_ab * g_dy;
                                    g_cx[roff + ix] += w_ab * g_dx;
                                }
                            }
                        }
                    }
                }
            }

            return data_cost + e_bend;
        };

        optimize::LbfgsOptions lopts;
        lopts.max_iters = static_cast<std::size_t>(opts.max_iters);
        lopts.gtol = 1e-6;
        lopts.ftol = 1e-9;
        lopts.m = 10;

        const optimize::OptResult opt_res = optimize::lbfgs_minimize(
            2 * nc, p0.data(), objective, lb.data(), ub.data(), lopts, true);

        prev_dy.resize(ln);
        prev_dx.resize(ln);
        evaluate_ffd_field(grid, opt_res.x.data(), opt_res.x.data() + nc, lh, lw,
                           prev_dy.data(), prev_dx.data());
        prev_h = lh;
        prev_w = lw;
    }

    result.disp_y = std::move(prev_dy);
    result.disp_x = std::move(prev_dx);
    return warp_scalar_with_flow(moving, height, width,
                                 result.disp_y.data(), result.disp_x.data(),
                                 height, width, result.warped.data(),
                                 RemapOrder::cubic, GaussianBorder::nearest, true);
}

// ============================================================================
// 3. Thirion / Vercauteren Diffeomorphic Demons
// ============================================================================

bool register_demons(
    const double* fixed,
    const double* moving,
    std::size_t height,
    std::size_t width,
    const DemonsOptions& opts,
    NonrigidFieldResult& result) {
    if (!fixed || !moving || height < 4 || width < 4) {
        return false;
    }
    if (opts.levels < 1 || opts.max_iters < 1 ||
        !std::isfinite(opts.sigma_fluid) || opts.sigma_fluid < 0.0 ||
        !std::isfinite(opts.sigma_diff) || opts.sigma_diff < 0.0 ||
        !std::isfinite(opts.max_step) || opts.max_step <= 0.0) {
        return false;
    }
    const std::size_t n_full = height * width;
    if (!all_finite(fixed, n_full) || !all_finite(moving, n_full)) {
        return false;
    }

    result.disp_y.assign(n_full, 0.0);
    result.disp_x.assign(n_full, 0.0);
    result.warped.assign(n_full, 0.0);

    auto [f_mn, f_mx] = std::minmax_element(fixed, fixed + n_full);
    auto [m_mn, m_mx] = std::minmax_element(moving, moving + n_full);
    const double global_mn = std::min(*f_mn, *m_mn);
    const double global_mx = std::max(*f_mx, *m_mx);
    if (*f_mx - *f_mn <= 1e-12 || *m_mx - *m_mn <= 1e-12) {
        std::memcpy(result.warped.data(), moving, n_full * sizeof(double));
        return true;
    }
    const double norm_scale = 1.0 / std::max(1e-12, global_mx - global_mn);

    const auto f_pyr = build_pyramid(fixed, height, width, opts.levels);
    const auto m_pyr = build_pyramid(moving, height, width, static_cast<int>(f_pyr.size()));
    const std::size_t num_levels = f_pyr.size();

    const double kappa = 1.0 / (4.0 * opts.max_step * opts.max_step);

    std::vector<double> s_y, s_x;
    std::size_t prev_h = 0, prev_w = 0;

    for (std::size_t lvl = num_levels; lvl-- > 0;) {
        const std::size_t lh = f_pyr[lvl].h;
        const std::size_t lw = f_pyr[lvl].w;
        const std::size_t ln = lh * lw;

        std::vector<double> fl(ln), ml(ln);
        for (std::size_t i = 0; i < ln; ++i) {
            fl[i] = (f_pyr[lvl].data[i] - global_mn) * norm_scale;
            ml[i] = (m_pyr[lvl].data[i] - global_mn) * norm_scale;
        }

        if (s_y.empty()) {
            s_y.assign(ln, 0.0);
            s_x.assign(ln, 0.0);
        } else {
            std::vector<double> up_y(ln), up_x(ln);
            upsample_field(s_y.data(), s_x.data(), prev_h, prev_w, up_y.data(), up_x.data(), lh, lw);
            s_y.swap(up_y);
            s_x.swap(up_x);
        }
        prev_h = lh;
        prev_w = lw;

        std::vector<double> f_gy, f_gx;
        compute_gradients_2d(fl.data(), lh, lw, f_gy, f_gx);

        std::vector<double> warped_m(ln), m_gy, m_gx;
        std::vector<double> u_y(ln), u_x(ln), exp_y(ln), exp_x(ln), next_y(ln), next_x(ln);
        double best_mse = std::numeric_limits<double>::infinity();
        std::vector<double> best_sy = s_y;
        std::vector<double> best_sx = s_x;
        int stall = 0;

        for (int it = 0; it < opts.max_iters; ++it) {
            warp_scalar_with_flow(ml.data(), lh, lw, s_y.data(), s_x.data(),
                                  lh, lw, warped_m.data(),
                                  RemapOrder::linear, GaussianBorder::nearest, false);

            double mse = 0.0;
            for (std::size_t i = 0; i < ln; ++i) {
                const double diff = fl[i] - warped_m[i];
                mse += diff * diff;
            }
            mse /= static_cast<double>(ln);
            if (mse < best_mse - 1e-8) {
                best_mse = mse;
                best_sy = s_y;
                best_sx = s_x;
                stall = 0;
            } else {
                ++stall;
                if (stall >= 6 && it >= 8) {
                    s_y = best_sy;
                    s_x = best_sx;
                    break;
                }
            }

            compute_gradients_2d(warped_m.data(), lh, lw, m_gy, m_gx);

            for (std::size_t i = 0; i < ln; ++i) {
                const double diff = fl[i] - warped_m[i];
                const double jy = 0.5 * (f_gy[i] + m_gy[i]);
                const double jx = 0.5 * (f_gx[i] + m_gx[i]);
                const double j2 = jy * jy + jx * jx;
                const double den = j2 + kappa * diff * diff;
                if (den > 1e-12) {
                    double uy = (diff * jy) / den;
                    double ux = (diff * jx) / den;
                    const double nrm = std::hypot(uy, ux);
                    if (nrm > opts.max_step) {
                        const double sc = opts.max_step / nrm;
                        uy *= sc;
                        ux *= sc;
                    }
                    u_y[i] = uy;
                    u_x[i] = ux;
                } else {
                    u_y[i] = 0.0;
                    u_x[i] = 0.0;
                }
            }

            if (opts.sigma_fluid > 0.0) {
                smooth_field_2c(u_y.data(), u_x.data(), lh, lw, opts.sigma_fluid);
            }

            if (opts.diffeomorphic) {
                exp_field(u_y.data(), u_x.data(), 1.0, exp_y.data(), exp_x.data(), lh, lw);
                compose_fields(s_y.data(), s_x.data(), exp_y.data(), exp_x.data(),
                               next_y.data(), next_x.data(), lh, lw);
                s_y.swap(next_y);
                s_x.swap(next_x);
            } else {
                for (std::size_t i = 0; i < ln; ++i) {
                    s_y[i] += u_y[i];
                    s_x[i] += u_x[i];
                }
            }

            if (opts.sigma_diff > 0.0) {
                smooth_field_2c(s_y.data(), s_x.data(), lh, lw, opts.sigma_diff);
            }
        }
        // Check final warped MSE vs best_mse
        warp_scalar_with_flow(ml.data(), lh, lw, s_y.data(), s_x.data(),
                              lh, lw, warped_m.data(),
                              RemapOrder::linear, GaussianBorder::nearest, false);
        double final_mse = 0.0;
        for (std::size_t i = 0; i < ln; ++i) {
            const double diff = fl[i] - warped_m[i];
            final_mse += diff * diff;
        }
        final_mse /= static_cast<double>(ln);
        if (final_mse > best_mse) {
            s_y = best_sy;
            s_x = best_sx;
        }
    }

    result.disp_y = std::move(s_y);
    result.disp_x = std::move(s_x);
    return warp_scalar_with_flow(moving, height, width,
                                 result.disp_y.data(), result.disp_x.data(),
                                 height, width, result.warped.data(),
                                 RemapOrder::cubic, GaussianBorder::nearest, true);
}

// ============================================================================
// 4. Avants Symmetric Normalization (SyN)
// ============================================================================

bool register_syn(
    const double* fixed,
    const double* moving,
    std::size_t height,
    std::size_t width,
    const SynOptions& opts,
    SynResult& result) {
    if (!fixed || !moving || height < 4 || width < 4) {
        return false;
    }
    if (opts.levels < 1 || opts.max_iters < 1 ||
        !std::isfinite(opts.sigma_grad) || opts.sigma_grad < 0.0 ||
        !std::isfinite(opts.sigma_total) || opts.sigma_total < 0.0 ||
        !std::isfinite(opts.step_size) || opts.step_size <= 0.0) {
        return false;
    }
    const std::size_t n_full = height * width;
    if (!all_finite(fixed, n_full) || !all_finite(moving, n_full)) {
        return false;
    }

    result.warped_moving.assign(n_full, 0.0);
    result.warped_fixed.assign(n_full, 0.0);
    result.forward_flow.assign(2 * n_full, 0.0);
    result.inverse_flow.assign(2 * n_full, 0.0);

    auto [f_mn, f_mx] = std::minmax_element(fixed, fixed + n_full);
    auto [m_mn, m_mx] = std::minmax_element(moving, moving + n_full);
    const double global_mn = std::min(*f_mn, *m_mn);
    const double global_mx = std::max(*f_mx, *m_mx);
    if (*f_mx - *f_mn <= 1e-12 || *m_mx - *m_mn <= 1e-12) {
        std::memcpy(result.warped_moving.data(), moving, n_full * sizeof(double));
        std::memcpy(result.warped_fixed.data(), fixed, n_full * sizeof(double));
        return true;
    }
    const double norm_scale = 1.0 / std::max(1e-12, global_mx - global_mn);

    const auto f_pyr = build_pyramid(fixed, height, width, opts.levels);
    const auto m_pyr = build_pyramid(moving, height, width, static_cast<int>(f_pyr.size()));
    const std::size_t num_levels = f_pyr.size();

    std::vector<double> u1y, u1x, u1iy, u1ix;
    std::vector<double> u2y, u2x, u2iy, u2ix;
    std::size_t prev_h = 0, prev_w = 0;

    for (std::size_t lvl = num_levels; lvl-- > 0;) {
        const std::size_t lh = f_pyr[lvl].h;
        const std::size_t lw = f_pyr[lvl].w;
        const std::size_t ln = lh * lw;

        std::vector<double> fl(ln), ml(ln);
        for (std::size_t i = 0; i < ln; ++i) {
            fl[i] = (f_pyr[lvl].data[i] - global_mn) * norm_scale;
            ml[i] = (m_pyr[lvl].data[i] - global_mn) * norm_scale;
        }

        if (u1y.empty()) {
            u1y.assign(ln, 0.0);  u1x.assign(ln, 0.0);
            u1iy.assign(ln, 0.0); u1ix.assign(ln, 0.0);
            u2y.assign(ln, 0.0);  u2x.assign(ln, 0.0);
            u2iy.assign(ln, 0.0); u2ix.assign(ln, 0.0);
        } else {
            std::vector<double> ny(ln), nx(ln);
            upsample_field(u1y.data(), u1x.data(), prev_h, prev_w, ny.data(), nx.data(), lh, lw);
            u1y.swap(ny); u1x.swap(nx);
            ny.resize(ln); nx.resize(ln);
            upsample_field(u2y.data(), u2x.data(), prev_h, prev_w, ny.data(), nx.data(), lh, lw);
            u2y.swap(ny); u2x.swap(nx);
            u1iy.resize(ln); u1ix.resize(ln);
            u2iy.resize(ln); u2ix.resize(ln);
            invert_displacement_field(u1y.data(), u1x.data(), u1iy.data(), u1ix.data(), lh, lw, 12, false);
            invert_displacement_field(u2y.data(), u2x.data(), u2iy.data(), u2ix.data(), lh, lw, 12, false);
        }
        prev_h = lh;
        prev_w = lw;

        const int lcc_radius = std::max(2, std::min<int>(4, static_cast<int>(std::min(lh, lw) / 6)));
        std::vector<double> ones(ln, 1.0), win_cnt(ln);
        box_sum_2d(ones.data(), win_cnt.data(), lh, lw, lcc_radius);

        double f_mean_l = 0.0;
        for (std::size_t i = 0; i < ln; ++i) f_mean_l += fl[i];
        f_mean_l /= static_cast<double>(ln);
        double f_var_l = 0.0;
        for (std::size_t i = 0; i < ln; ++i) {
            const double d = fl[i] - f_mean_l;
            f_var_l += d * d;
        }
        f_var_l /= static_cast<double>(ln);
        const double var_floor = std::max(1e-8, 0.05 * f_var_l);
        const double sigma_grad_lvl = (opts.sigma_grad > 0.0)
            ? std::max(0.5, opts.sigma_grad / f_pyr[lvl].scale_x)
            : 0.0;

        std::vector<double> i1(ln), i2(ln), i1_gy, i1_gx, i2_gy, i2_gx;
        std::vector<double> i1_sq(ln), i2_sq(ln), i12(ln);
        std::vector<double> s_i1(ln), s_i2(ln), s_i1_sq(ln), s_i2_sq(ln), s_i12(ln);
        std::vector<double> f1y(ln), f1x(ln), f2y(ln), f2x(ln);
        std::vector<double> alpha_arr(ln), am2_arr(ln), am1_arr(ln), b1_arr(ln), b1m1_arr(ln), b2_arr(ln), b2m2_arr(ln);
        std::vector<double> s_alpha(ln), s_am2(ln), s_am1(ln), s_b1(ln), s_b1m1(ln), s_b2(ln), s_b2m2(ln);
        std::vector<double> exp_y(ln), exp_x(ln), tmp_y(ln), tmp_x(ln);

        double best_energy = std::numeric_limits<double>::infinity();
        auto best_u1y = u1y, best_u1x = u1x, best_u1iy = u1iy, best_u1ix = u1ix;
        auto best_u2y = u2y, best_u2x = u2x, best_u2iy = u2iy, best_u2ix = u2ix;
        double eff_step = opts.step_size;
        double max_n1_init = 0.0;
        double max_n2_init = 0.0;
        int stall = 0;

        for (int it = 0; it < opts.max_iters; ++it) {
            warp_scalar_with_flow(fl.data(), lh, lw, u1y.data(), u1x.data(), lh, lw, i1.data(),
                                  RemapOrder::cubic, GaussianBorder::nearest, false);
            warp_scalar_with_flow(ml.data(), lh, lw, u2y.data(), u2x.data(), lh, lw, i2.data(),
                                  RemapOrder::cubic, GaussianBorder::nearest, false);

            compute_gradients_2d(i1.data(), lh, lw, i1_gy, i1_gx);
            compute_gradients_2d(i2.data(), lh, lw, i2_gy, i2_gx);

            double energy = 0.0;
            if (opts.metric == NonrigidMetric::ssd) {
                for (std::size_t i = 0; i < ln; ++i) {
                    const double diff = i1[i] - i2[i];
                    energy += 0.5 * diff * diff;
                    // Move i1 toward i2 (-diff * grad_i1), move i2 toward i1 (+diff * grad_i2)
                    f1y[i] = -diff * i1_gy[i];
                    f1x[i] = -diff * i1_gx[i];
                    f2y[i] = diff * i2_gy[i];
                    f2x[i] = diff * i2_gx[i];
                }
                energy /= static_cast<double>(ln);
            } else {
                for (std::size_t i = 0; i < ln; ++i) {
                    i1_sq[i] = i1[i] * i1[i];
                    i2_sq[i] = i2[i] * i2[i];
                    i12[i] = i1[i] * i2[i];
                }
                box_sum_2d(i1.data(), s_i1.data(), lh, lw, lcc_radius);
                box_sum_2d(i2.data(), s_i2.data(), lh, lw, lcc_radius);
                box_sum_2d(i1_sq.data(), s_i1_sq.data(), lh, lw, lcc_radius);
                box_sum_2d(i2_sq.data(), s_i2_sq.data(), lh, lw, lcc_radius);
                box_sum_2d(i12.data(), s_i12.data(), lh, lw, lcc_radius);

                double sum_cc = 0.0;
                for (std::size_t i = 0; i < ln; ++i) {
                    const double cnt = win_cnt[i];
                    const double m1 = s_i1[i] / cnt;
                    const double m2 = s_i2[i] / cnt;
                    const double A = s_i12[i] - cnt * m1 * m2;
                    const double B = std::max(0.0, s_i1_sq[i] - cnt * m1 * m1);
                    const double C = std::max(0.0, s_i2_sq[i] - cnt * m2 * m2);
                    const double eps_bc = (var_floor * cnt) * (var_floor * cnt);
                    const double denom = B * C + eps_bc;
                    const double inv_BC = 1.0 / denom;
                    if (A > 0.0) {
                        sum_cc += (A * A) * inv_BC;
                        const double a = 2.0 * A * inv_BC;
                        const double b1 = a * (A * C * inv_BC);
                        const double b2 = a * (A * B * inv_BC);
                        alpha_arr[i] = a;
                        am2_arr[i] = a * m2;
                        am1_arr[i] = a * m1;
                        b1_arr[i] = b1;
                        b1m1_arr[i] = b1 * m1;
                        b2_arr[i] = b2;
                        b2m2_arr[i] = b2 * m2;
                    } else {
                        alpha_arr[i] = 0.0;
                        am2_arr[i] = 0.0;
                        am1_arr[i] = 0.0;
                        b1_arr[i] = 0.0;
                        b1m1_arr[i] = 0.0;
                        b2_arr[i] = 0.0;
                        b2m2_arr[i] = 0.0;
                    }
                }
                box_sum_2d(alpha_arr.data(), s_alpha.data(), lh, lw, lcc_radius);
                box_sum_2d(am2_arr.data(), s_am2.data(), lh, lw, lcc_radius);
                box_sum_2d(am1_arr.data(), s_am1.data(), lh, lw, lcc_radius);
                box_sum_2d(b1_arr.data(), s_b1.data(), lh, lw, lcc_radius);
                box_sum_2d(b1m1_arr.data(), s_b1m1.data(), lh, lw, lcc_radius);
                box_sum_2d(b2_arr.data(), s_b2.data(), lh, lw, lcc_radius);
                box_sum_2d(b2m2_arr.data(), s_b2m2.data(), lh, lw, lcc_radius);
                for (std::size_t i = 0; i < ln; ++i) {
                    const double w1 = i2[i] * s_alpha[i] - s_am2[i] - i1[i] * s_b1[i] + s_b1m1[i];
                    const double w2 = i1[i] * s_alpha[i] - s_am1[i] - i2[i] * s_b2[i] + s_b2m2[i];
                    f1y[i] = w1 * i1_gy[i];
                    f1x[i] = w1 * i1_gx[i];
                    f2y[i] = w2 * i2_gy[i];
                    f2x[i] = w2 * i2_gx[i];
                }
                energy = -sum_cc / static_cast<double>(ln);
            }

            if (energy < best_energy - 1e-8) {
                best_energy = energy;
                best_u1y = u1y; best_u1x = u1x; best_u1iy = u1iy; best_u1ix = u1ix;
                best_u2y = u2y; best_u2x = u2x; best_u2iy = u2iy; best_u2ix = u2ix;
                stall = 0;
            } else {
                ++stall;
                eff_step *= 0.75;
                if (stall >= 6 && it >= 8) {
                    u1y = best_u1y; u1x = best_u1x; u1iy = best_u1iy; u1ix = best_u1ix;
                    u2y = best_u2y; u2x = best_u2x; u2iy = best_u2iy; u2ix = best_u2ix;
                    break;
                }
            }

            if (sigma_grad_lvl > 0.0) {
                smooth_field_2c(f1y.data(), f1x.data(), lh, lw, sigma_grad_lvl);
                smooth_field_2c(f2y.data(), f2x.data(), lh, lw, sigma_grad_lvl);
            }

            auto scale_normalize = [&](std::vector<double>& vy, std::vector<double>& vx, double& max_n_init) {
                double max_n = 0.0;
                for (std::size_t i = 0; i < ln; ++i) {
                    const double nrm = std::hypot(vy[i], vx[i]);
                    if (nrm > max_n) max_n = nrm;
                }
                if (max_n_init == 0.0) max_n_init = max_n;
                const double den = std::max(max_n, 0.2 * max_n_init);
                if (den > 1e-12) {
                    const double sc = eff_step / den;
                    for (std::size_t i = 0; i < ln; ++i) {
                        vy[i] *= sc;
                        vx[i] *= sc;
                    }
                } else {
                    std::fill(vy.begin(), vy.end(), 0.0);
                    std::fill(vx.begin(), vx.end(), 0.0);
                }
            };
            scale_normalize(f1y, f1x, max_n1_init);
            scale_normalize(f2y, f2x, max_n2_init);

            // Update phi_1 and phi_1^-1
            exp_field(f1y.data(), f1x.data(), 1.0, exp_y.data(), exp_x.data(), lh, lw);
            compose_fields(u1y.data(), u1x.data(), exp_y.data(), exp_x.data(), tmp_y.data(), tmp_x.data(), lh, lw);
            u1y.swap(tmp_y); u1x.swap(tmp_x);

            exp_field(f1y.data(), f1x.data(), -1.0, exp_y.data(), exp_x.data(), lh, lw);
            compose_fields(exp_y.data(), exp_x.data(), u1iy.data(), u1ix.data(), tmp_y.data(), tmp_x.data(), lh, lw);
            u1iy.swap(tmp_y); u1ix.swap(tmp_x);

            // Update phi_2 and phi_2^-1
            exp_field(f2y.data(), f2x.data(), 1.0, exp_y.data(), exp_x.data(), lh, lw);
            compose_fields(u2y.data(), u2x.data(), exp_y.data(), exp_x.data(), tmp_y.data(), tmp_x.data(), lh, lw);
            u2y.swap(tmp_y); u2x.swap(tmp_x);

            exp_field(f2y.data(), f2x.data(), -1.0, exp_y.data(), exp_x.data(), lh, lw);
            compose_fields(exp_y.data(), exp_x.data(), u2iy.data(), u2ix.data(), tmp_y.data(), tmp_x.data(), lh, lw);
            u2iy.swap(tmp_y); u2ix.swap(tmp_x);

            if (opts.sigma_total > 0.0) {
                smooth_field_2c(u1y.data(), u1x.data(), lh, lw, opts.sigma_total);
                smooth_field_2c(u2y.data(), u2x.data(), lh, lw, opts.sigma_total);
            }
            invert_displacement_field(u1y.data(), u1x.data(), u1iy.data(), u1ix.data(), lh, lw, 6, true);
            invert_displacement_field(u2y.data(), u2x.data(), u2iy.data(), u2ix.data(), lh, lw, 6, true);
        }
        if (stall > 0 && std::isfinite(best_energy)) {
            u1y = best_u1y; u1x = best_u1x; u1iy = best_u1iy; u1ix = best_u1ix;
            u2y = best_u2y; u2x = best_u2x; u2iy = best_u2iy; u2ix = best_u2ix;
        }
    }

    // Final exact inverse polish at full resolution
    invert_displacement_field(u1y.data(), u1x.data(), u1iy.data(), u1ix.data(), height, width, 20, true);
    invert_displacement_field(u2y.data(), u2x.data(), u2iy.data(), u2ix.data(), height, width, 20, true);

    // forward_flow = phi_2 o phi_1^-1  (warps moving -> fixed)
    // inverse_flow = phi_1 o phi_2^-1  (warps fixed -> moving)
    compose_fields(u2y.data(), u2x.data(), u1iy.data(), u1ix.data(),
                   result.forward_flow.data(), result.forward_flow.data() + n_full, height, width);
    compose_fields(u1y.data(), u1x.data(), u2iy.data(), u2ix.data(),
                   result.inverse_flow.data(), result.inverse_flow.data() + n_full, height, width);

    const bool ok_m = warp_scalar_with_flow(
        moving, height, width,
        result.forward_flow.data(), result.forward_flow.data() + n_full,
        height, width, result.warped_moving.data(),
        RemapOrder::cubic, GaussianBorder::nearest, true);
    const bool ok_f = warp_scalar_with_flow(
        fixed, height, width,
        result.inverse_flow.data(), result.inverse_flow.data() + n_full,
        height, width, result.warped_fixed.data(),
        RemapOrder::cubic, GaussianBorder::nearest, true);
    return ok_m && ok_f;
}

} // namespace slimcv
