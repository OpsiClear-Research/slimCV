#include "slimcv/optical_flow_fast.hpp"
#include "slimcv/gpu_dispatch.hpp"
#include "slimcv/gpu_heavy_kernels.hpp"
#include "slimcv/runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace slimcv::detail {

namespace {

inline std::size_t reflect101(std::ptrdiff_t idx, std::size_t len) noexcept {
    if (len <= 1) return 0;
    const std::ptrdiff_t n = static_cast<std::ptrdiff_t>(len);
    while (idx < 0 || idx >= n) {
        if (idx < 0) idx = -idx;
        if (idx >= n) idx = 2 * n - 2 - idx;
    }
    return static_cast<std::size_t>(idx);
}

void downsample_binomial_2x(
    const float* src,
    std::size_t src_h,
    std::size_t src_w,
    float* dst,
    std::size_t dst_h,
    std::size_t dst_w,
    std::vector<float>& scratch) {
    // 5-tap separable binomial kernel [1, 4, 6, 4, 1] / 16.
    // Horizontal pass evaluates only even columns (2*c) into scratch (src_h x dst_w).
    scratch.resize(src_h * dst_w);
    constexpr float inv16 = 1.0f / 16.0f;

    for (std::size_t r = 0; r < src_h; ++r) {
        const float* srow = src + r * src_w;
        float* drow = scratch.data() + r * dst_w;
        for (std::size_t c = 0; c < dst_w; ++c) {
            const std::ptrdiff_t sc = static_cast<std::ptrdiff_t>(2 * c);
            if (sc >= 2 && static_cast<std::size_t>(sc + 2) < src_w) {
                drow[c] = (srow[sc - 2] + 4.0f * srow[sc - 1] + 6.0f * srow[sc] +
                           4.0f * srow[sc + 1] + srow[sc + 2]) * inv16;
            } else {
                const float v_m2 = srow[reflect101(sc - 2, src_w)];
                const float v_m1 = srow[reflect101(sc - 1, src_w)];
                const float v_0 = srow[reflect101(sc, src_w)];
                const float v_p1 = srow[reflect101(sc + 1, src_w)];
                const float v_p2 = srow[reflect101(sc + 2, src_w)];
                drow[c] = (v_m2 + 4.0f * v_m1 + 6.0f * v_0 + 4.0f * v_p1 + v_p2) * inv16;
            }
        }
    }

    // Vertical pass evaluates even rows (2*r) into dst (dst_h x dst_w).
    for (std::size_t r = 0; r < dst_h; ++r) {
        const std::ptrdiff_t sr = static_cast<std::ptrdiff_t>(2 * r);
        const float* r_m2 = scratch.data() + reflect101(sr - 2, src_h) * dst_w;
        const float* r_m1 = scratch.data() + reflect101(sr - 1, src_h) * dst_w;
        const float* r_0 = scratch.data() + reflect101(sr, src_h) * dst_w;
        const float* r_p1 = scratch.data() + reflect101(sr + 1, src_h) * dst_w;
        const float* r_p2 = scratch.data() + reflect101(sr + 2, src_h) * dst_w;
        float* drow = dst + r * dst_w;
        for (std::size_t c = 0; c < dst_w; ++c) {
            drow[c] = (r_m2[c] + 4.0f * r_m1[c] + 6.0f * r_0[c] +
                       4.0f * r_p1[c] + r_p2[c]) * inv16;
        }
    }
}

} // namespace

std::vector<PyramidLevelF32> build_gaussian_pyramid_f32(
    const float* src,
    std::size_t height,
    std::size_t width,
    int max_level,
    std::size_t min_dim) {
    std::vector<PyramidLevelF32> levels;
    levels.reserve(static_cast<std::size_t>(std::max(0, max_level)) + 1);

    PyramidLevelF32 level0;
    level0.height = height;
    level0.width = width;
    level0.img.assign(src, src + height * width);
    levels.push_back(std::move(level0));

    std::vector<float> scratch;
    for (int lvl = 1; lvl <= max_level; ++lvl) {
        const auto& prev = levels.back();
        const std::size_t next_h = (prev.height + 1) / 2;
        const std::size_t next_w = (prev.width + 1) / 2;
        if (next_h < min_dim || next_w < min_dim || prev.height <= 1 || prev.width <= 1) {
            break;
        }
        PyramidLevelF32 next_lvl;
        next_lvl.height = next_h;
        next_lvl.width = next_w;
        next_lvl.img.resize(next_h * next_w);
        downsample_binomial_2x(
            prev.img.data(), prev.height, prev.width,
            next_lvl.img.data(), next_h, next_w, scratch);
        levels.push_back(std::move(next_lvl));
    }
    return levels;
}

void compute_scharr_f32(
    const float* src,
    std::size_t height,
    std::size_t width,
    float* dx,
    float* dy) {
    // Normalized Scharr: 1/32 * [-3, 0, 3; -10, 0, 10; -3, 0, 3].
    const std::size_t n = height * width;
    std::vector<float> tmp_hx(n);
    std::vector<float> tmp_hs(n);
    constexpr float inv32 = 1.0f / 32.0f;

    for (std::size_t r = 0; r < height; ++r) {
        const float* srow = src + r * width;
        float* hx = tmp_hx.data() + r * width;
        float* hs = tmp_hs.data() + r * width;
        if (width >= 3) {
            hx[0] = srow[reflect101(1, width)] - srow[reflect101(-1, width)];
            hs[0] = 3.0f * srow[reflect101(-1, width)] + 10.0f * srow[0] +
                    3.0f * srow[reflect101(1, width)];
            for (std::size_t c = 1; c + 1 < width; ++c) {
                hx[c] = srow[c + 1] - srow[c - 1];
                hs[c] = 3.0f * srow[c - 1] + 10.0f * srow[c] + 3.0f * srow[c + 1];
            }
            const std::size_t last = width - 1;
            hx[last] = srow[reflect101(static_cast<std::ptrdiff_t>(last) + 1, width)] - srow[last - 1];
            hs[last] = 3.0f * srow[last - 1] + 10.0f * srow[last] +
                       3.0f * srow[reflect101(static_cast<std::ptrdiff_t>(last) + 1, width)];
        } else {
            for (std::size_t c = 0; c < width; ++c) {
                const std::size_t cm = reflect101(static_cast<std::ptrdiff_t>(c) - 1, width);
                const std::size_t cp = reflect101(static_cast<std::ptrdiff_t>(c) + 1, width);
                hx[c] = srow[cp] - srow[cm];
                hs[c] = 3.0f * srow[cm] + 10.0f * srow[c] + 3.0f * srow[cp];
            }
        }
    }

    for (std::size_t r = 0; r < height; ++r) {
        const std::size_t rm = reflect101(static_cast<std::ptrdiff_t>(r) - 1, height);
        const std::size_t rp = reflect101(static_cast<std::ptrdiff_t>(r) + 1, height);
        const float* hx_m = tmp_hx.data() + rm * width;
        const float* hx_0 = tmp_hx.data() + r * width;
        const float* hx_p = tmp_hx.data() + rp * width;
        const float* hs_m = tmp_hs.data() + rm * width;
        const float* hs_p = tmp_hs.data() + rp * width;
        float* dx_row = dx + r * width;
        float* dy_row = dy + r * width;
        for (std::size_t c = 0; c < width; ++c) {
            dx_row[c] = (3.0f * hx_m[c] + 10.0f * hx_0[c] + 3.0f * hx_p[c]) * inv32;
            dy_row[c] = (hs_p[c] - hs_m[c]) * inv32;
        }
    }
}

float sample_bilinear_f32(
    const float* img,
    std::size_t height,
    std::size_t width,
    float x,
    float y) {
    const float max_x = static_cast<float>(width - 1);
    const float max_y = static_cast<float>(height - 1);
    const float cx = std::clamp(x, 0.0f, max_x);
    const float cy = std::clamp(y, 0.0f, max_y);
    const std::size_t x0 = static_cast<std::size_t>(cx);
    const std::size_t y0 = static_cast<std::size_t>(cy);
    const std::size_t x1 = (x0 + 1 < width) ? (x0 + 1) : x0;
    const std::size_t y1 = (y0 + 1 < height) ? (y0 + 1) : y0;
    const float fx = cx - static_cast<float>(x0);
    const float fy = cy - static_cast<float>(y0);
    const float* r0 = img + y0 * width;
    const float* r1 = img + y1 * width;
    const float a = r0[x0] * (1.0f - fx) + r0[x1] * fx;
    const float b = r1[x0] * (1.0f - fx) + r1[x1] * fx;
    return a * (1.0f - fy) + b * fy;
}

} // namespace slimcv::detail

namespace slimcv {

namespace {

void dis_patch_template_stats_scalar(
    const float* tpl_dx,
    const float* tpl_dy,
    int patch_size,
    float& sum_tx,
    float& sum_ty,
    float& sum_txx,
    float& sum_txy,
    float& sum_tyy) {
    const std::size_t count = static_cast<std::size_t>(patch_size) * static_cast<std::size_t>(patch_size);
    float sx = 0.0f;
    float sy = 0.0f;
    float sxx = 0.0f;
    float sxy = 0.0f;
    float syy = 0.0f;
    for (std::size_t i = 0; i < count; ++i) {
        const float tx = tpl_dx[i];
        const float ty = tpl_dy[i];
        sx += tx;
        sy += ty;
        sxx += tx * tx;
        sxy += tx * ty;
        syy += ty * ty;
    }
    sum_tx = sx;
    sum_ty = sy;
    sum_txx = sxx;
    sum_txy = sxy;
    sum_tyy = syy;
}

void dis_patch_bilinear_grad_stats_scalar(
    const float* img1,
    std::size_t height,
    std::size_t width,
    const float* tpl,
    const float* tpl_dx,
    const float* tpl_dy,
    int patch_size,
    float x0,
    float y0,
    float& out_sum_d,
    float& out_sum_dx,
    float& out_sum_dy,
    float& out_sum_d2) {
    float sd = 0.0f;
    float sdx = 0.0f;
    float sdy = 0.0f;
    float sd2 = 0.0f;
    for (int r = 0; r < patch_size; ++r) {
        const float sy = y0 + static_cast<float>(r);
        const std::size_t row_off = static_cast<std::size_t>(r) * static_cast<std::size_t>(patch_size);
        for (int c = 0; c < patch_size; ++c) {
            const float sx = x0 + static_cast<float>(c);
            const float warped = detail::sample_bilinear_f32(img1, height, width, sx, sy);
            const std::size_t k = row_off + static_cast<std::size_t>(c);
            const float d = warped - tpl[k];
            sd += d;
            sdx += tpl_dx[k] * d;
            sdy += tpl_dy[k] * d;
            sd2 += d * d;
        }
    }
    out_sum_d = sd;
    out_sum_dx = sdx;
    out_sum_dy = sdy;
    out_sum_d2 = sd2;
}

void upsample_flow_2x(
    const float* src_u,
    const float* src_v,
    std::size_t src_h,
    std::size_t src_w,
    float* dst_u,
    float* dst_v,
    std::size_t dst_h,
    std::size_t dst_w) {
    for (std::size_t r = 0; r < dst_h; ++r) {
        const float sy = static_cast<float>(r) * 0.5f;
        for (std::size_t c = 0; c < dst_w; ++c) {
            const float sx = static_cast<float>(c) * 0.5f;
            const std::size_t idx = r * dst_w + c;
            dst_u[idx] = 2.0f * detail::sample_bilinear_f32(src_u, src_h, src_w, sx, sy);
            dst_v[idx] = 2.0f * detail::sample_bilinear_f32(src_v, src_h, src_w, sx, sy);
        }
    }
}

std::vector<std::size_t> make_patch_starts(std::size_t dim, int patch_size, int stride) {
    const std::size_t ps = static_cast<std::size_t>(patch_size);
    const std::size_t st = static_cast<std::size_t>(stride);
    std::vector<std::size_t> starts;
    if (dim <= ps) {
        starts.push_back(0);
        return starts;
    }
    const std::size_t limit = dim - ps;
    for (std::size_t p = 0; p < limit; p += st) {
        starts.push_back(p);
    }
    if (starts.empty() || starts.back() != limit) {
        starts.push_back(limit);
    }
    return starts;
}

void variational_refine_scale(
    const float* i0,
    const float* i0x,
    const float* i0y,
    const float* i1,
    std::size_t h,
    std::size_t w,
    float* u,
    float* v,
    int iters,
    float alpha,
    float delta,
    float gamma) {
    if (iters <= 0 || h < 2 || w < 2) return;
    const std::size_t n = h * w;

    std::vector<float> i1x(n), i1y(n), i1xx(n), i1xy(n), i1yx_unused(n), i1yy(n);
    detail::compute_scharr_f32(i1, h, w, i1x.data(), i1y.data());
    detail::compute_scharr_f32(i1x.data(), h, w, i1xx.data(), i1xy.data());
    detail::compute_scharr_f32(i1y.data(), h, w, i1yx_unused.data(), i1yy.data());

    std::vector<float> a11(n), a12(n), a22(n), rhs1(n), rhs2(n);
    std::vector<float> w_horiz(n, 0.0f), w_vert(n, 0.0f);
    std::vector<float> du(n, 0.0f), dv(n, 0.0f);

    constexpr float eps_sq = 1e-4f;
    constexpr float eps_flow_sq = 1e-4f;

    for (std::size_t r = 0; r < h; ++r) {
        for (std::size_t c = 0; c < w; ++c) {
            const std::size_t idx = r * w + c;
            const float wx = static_cast<float>(c) + u[idx];
            const float wy = static_cast<float>(r) + v[idx];
            const float i1w = detail::sample_bilinear_f32(i1, h, w, wx, wy);
            const float i1xw = detail::sample_bilinear_f32(i1x.data(), h, w, wx, wy);
            const float i1yw = detail::sample_bilinear_f32(i1y.data(), h, w, wx, wy);
            const float i1xxw = detail::sample_bilinear_f32(i1xx.data(), h, w, wx, wy);
            const float i1xyw = detail::sample_bilinear_f32(i1xy.data(), h, w, wx, wy);
            const float i1yyw = detail::sample_bilinear_f32(i1yy.data(), h, w, wx, wy);

            const float it = i1w - i0[idx];
            const float ixt = i1xw - i0x[idx];
            const float iyt = i1yw - i0y[idx];

            const float psi_d = delta * 0.5f / std::sqrt(it * it + eps_sq);
            const float psi_g = gamma * 0.5f / std::sqrt(ixt * ixt + iyt * iyt + eps_sq);

            a11[idx] = psi_d * i1xw * i1xw + psi_g * (i1xxw * i1xxw + i1xyw * i1xyw);
            a22[idx] = psi_d * i1yw * i1yw + psi_g * (i1xyw * i1xyw + i1yyw * i1yyw);
            a12[idx] = psi_d * i1xw * i1yw + psi_g * (i1xxw * i1xyw + i1xyw * i1yyw);
            rhs1[idx] = -(psi_d * it * i1xw + psi_g * (ixt * i1xxw + iyt * i1xyw));
            rhs2[idx] = -(psi_d * it * i1yw + psi_g * (ixt * i1xyw + iyt * i1yyw));

            if (c + 1 < w) {
                const float dxu = u[idx + 1] - u[idx];
                const float dxv = v[idx + 1] - v[idx];
                w_horiz[idx] = alpha * 0.5f / std::sqrt(dxu * dxu + dxv * dxv + eps_flow_sq);
            }
            if (r + 1 < h) {
                const float dyu = u[idx + w] - u[idx];
                const float dyv = v[idx + w] - v[idx];
                w_vert[idx] = alpha * 0.5f / std::sqrt(dyu * dyu + dyv * dyv + eps_flow_sq);
            }
        }
    }

    constexpr float omega = 1.6f;
    for (int it = 0; it < iters; ++it) {
        for (int color = 0; color < 2; ++color) {
            for (std::size_t r = 0; r < h; ++r) {
                const std::size_t c_start = (r + static_cast<std::size_t>(color)) & 1ULL;
                for (std::size_t c = c_start; c < w; c += 2) {
                    const std::size_t idx = r * w + c;
                    float sum_w = 0.0f;
                    float sum_bu = rhs1[idx];
                    float sum_bv = rhs2[idx];

                    if (c > 0) {
                        const float wn = w_horiz[idx - 1];
                        sum_w += wn;
                        sum_bu += wn * (u[idx - 1] + du[idx - 1] - u[idx]);
                        sum_bv += wn * (v[idx - 1] + dv[idx - 1] - v[idx]);
                    }
                    if (c + 1 < w) {
                        const float wn = w_horiz[idx];
                        sum_w += wn;
                        sum_bu += wn * (u[idx + 1] + du[idx + 1] - u[idx]);
                        sum_bv += wn * (v[idx + 1] + dv[idx + 1] - v[idx]);
                    }
                    if (r > 0) {
                        const float wn = w_vert[idx - w];
                        sum_w += wn;
                        sum_bu += wn * (u[idx - w] + du[idx - w] - u[idx]);
                        sum_bv += wn * (v[idx - w] + dv[idx - w] - v[idx]);
                    }
                    if (r + 1 < h) {
                        const float wn = w_vert[idx];
                        sum_w += wn;
                        sum_bu += wn * (u[idx + w] + du[idx + w] - u[idx]);
                        sum_bv += wn * (v[idx + w] + dv[idx + w] - v[idx]);
                    }

                    const float m11 = a11[idx] + sum_w;
                    const float m22 = a22[idx] + sum_w;
                    const float m12 = a12[idx];
                    const float det = m11 * m22 - m12 * m12;
                    if (det > 1e-9f) {
                        const float inv_det = 1.0f / det;
                        const float du_gs = (m22 * sum_bu - m12 * sum_bv) * inv_det;
                        const float dv_gs = (m11 * sum_bv - m12 * sum_bu) * inv_det;
                        du[idx] = (1.0f - omega) * du[idx] + omega * du_gs;
                        dv[idx] = (1.0f - omega) * dv[idx] + omega * dv_gs;
                    }
                }
            }
        }
    }

    for (std::size_t idx = 0; idx < n; ++idx) {
        if (std::isfinite(du[idx]) && std::isfinite(dv[idx])) {
            u[idx] += std::clamp(du[idx], -2.0f, 2.0f);
            v[idx] += std::clamp(dv[idx], -2.0f, 2.0f);
        }
    }
}

} // namespace

bool optical_flow_dis_into(
    const float* prev_img,
    const float* next_img,
    float* flow,
    std::size_t height,
    std::size_t width,
    const DisOptions& options) {
    if (!prev_img || !next_img || !flow || height < 2 || width < 2) {
        throw std::invalid_argument("optical_flow_dis requires nonnull images with height >= 2 and width >= 2");
    }
    if (options.patch_size < 2) {
        throw std::invalid_argument("optical_flow_dis requires patch_size >= 2");
    }
    if (options.grad_descent_iters < 0 || options.variational_refinement_iters < 0) {
        throw std::invalid_argument("optical_flow_dis iteration counts must be non-negative");
    }
    if (!std::isfinite(options.alpha) || options.alpha < 0.0 ||
        !std::isfinite(options.delta) || options.delta < 0.0 ||
        !std::isfinite(options.gamma) || options.gamma < 0.0) {
        throw std::invalid_argument("optical_flow_dis variational weights must be finite and non-negative");
    }

    const std::size_t total = height * width;
    float vmin = std::numeric_limits<float>::infinity();
    float vmax = -std::numeric_limits<float>::infinity();
    for (std::size_t i = 0; i < total; ++i) {
        const float a = prev_img[i];
        const float b = next_img[i];
        if (!std::isfinite(a) || !std::isfinite(b)) {
            throw std::invalid_argument("optical_flow_dis requires finite input images");
        }
        vmin = std::min(vmin, std::min(a, b));
        vmax = std::max(vmax, std::max(a, b));
    }

    // Calibrate [0, 1] normalized images to [0, 255] so alpha/delta/gamma defaults match Kroeger et al.
    float intensity_scale = 1.0f;
    if (vmin >= -0.01f && vmax <= 1.01f && (vmax - vmin) <= 1.01f && vmax > vmin) {
        intensity_scale = 255.0f;
    }

    std::vector<float> scaled_prev(total);
    std::vector<float> scaled_next(total);
    for (std::size_t i = 0; i < total; ++i) {
        scaled_prev[i] = prev_img[i] * intensity_scale;
        scaled_next[i] = next_img[i] * intensity_scale;
    }

    int preset_finest = 1;
    int preset_stride = std::max(1, options.patch_size / 2);
    switch (options.preset) {
        case DisPreset::ultrafast:
            preset_finest = 2;
            preset_stride = std::max(1, options.patch_size / 2);
            break;
        case DisPreset::fast:
            preset_finest = 1;
            preset_stride = std::max(1, options.patch_size / 2);
            break;
        case DisPreset::medium:
            preset_finest = 0;
            preset_stride = std::max(1, (options.patch_size * 3) / 8);
            break;
    }
    const int requested_finest = (options.finest_scale >= 0) ? options.finest_scale : preset_finest;
    const int patch_stride = (options.patch_stride > 0) ? options.patch_stride : preset_stride;

    const std::size_t min_dim = static_cast<std::size_t>(std::min<std::size_t>(
        static_cast<std::size_t>(options.patch_size), std::min(height, width)));
    auto pyr0 = detail::build_gaussian_pyramid_f32(scaled_prev.data(), height, width, 6, min_dim);
    auto pyr1 = detail::build_gaussian_pyramid_f32(scaled_next.data(), height, width, 6, min_dim);

    const int coarsest = static_cast<int>(pyr0.size()) - 1;
    const int finest = std::clamp(requested_finest, 0, coarsest);

#if defined(SLIMCV_AVX2) && !defined(__EMSCRIPTEN__)
    const bool use_avx2 = slimcv::has_avx2();
#endif

    std::vector<float> u_cur;
    std::vector<float> v_cur;
    std::vector<float> u_prev;
    std::vector<float> v_prev;
    std::size_t prev_h = 0;
    std::size_t prev_w = 0;

    std::vector<float> i0x, i0y;
    std::vector<float> num_u, num_v, den;
    std::vector<float> tpl, tpl_dx, tpl_dy;

    for (int s = coarsest; s >= finest; --s) {
        const auto& lvl0 = pyr0[static_cast<std::size_t>(s)];
        const auto& lvl1 = pyr1[static_cast<std::size_t>(s)];
        const std::size_t hs = lvl0.height;
        const std::size_t ws = lvl0.width;
        const std::size_t ns = hs * ws;

        u_cur.resize(ns);
        v_cur.resize(ns);
        if (s == coarsest) {
            std::fill(u_cur.begin(), u_cur.end(), 0.0f);
            std::fill(v_cur.begin(), v_cur.end(), 0.0f);
        } else {
            upsample_flow_2x(
                u_prev.data(), v_prev.data(), prev_h, prev_w,
                u_cur.data(), v_cur.data(), hs, ws);
        }

        i0x.resize(ns);
        i0y.resize(ns);
        detail::compute_scharr_f32(lvl0.img.data(), hs, ws, i0x.data(), i0y.data());

        const int ps = std::min(options.patch_size, static_cast<int>(std::min(hs, ws)));
        const std::size_t work_units = ns * static_cast<std::size_t>(ps) * static_cast<std::size_t>(ps) *
            static_cast<std::size_t>(std::max(1, options.grad_descent_iters));
        const auto gpu_backend = slimcv::gpu::select_gpu_backend(work_units, 262144);
        bool gpu_done = false;
        if (gpu_backend != slimcv::gpu::GpuBackend::cpu) {
            std::vector<float> out_u(ns);
            std::vector<float> out_v(ns);
            if (slimcv::gpu_heavy::gpu_optical_flow_dis_search(
                    lvl0.img.data(), i0x.data(), i0y.data(), lvl1.img.data(),
                    hs, ws, u_cur.data(), v_cur.data(), out_u.data(), out_v.data(),
                    ps, patch_stride, options.grad_descent_iters, gpu_backend)) {
                u_cur.swap(out_u);
                v_cur.swap(out_v);
                gpu_done = true;
            }
        }

        if (!gpu_done) {
        const std::size_t ps_u = static_cast<std::size_t>(ps);
        const std::size_t pcount = ps_u * ps_u;
        const float inv_n = 1.0f / static_cast<float>(pcount);

        tpl.resize(pcount);
        tpl_dx.resize(pcount);
        tpl_dy.resize(pcount);

        num_u.assign(ns, 0.0f);
        num_v.assign(ns, 0.0f);
        den.assign(ns, 0.0f);

        const auto y_starts = make_patch_starts(hs, ps, patch_stride);
        const auto x_starts = make_patch_starts(ws, ps, patch_stride);

        for (std::size_t y0 : y_starts) {
            for (std::size_t x0 : x_starts) {
                for (std::size_t r = 0; r < ps_u; ++r) {
                    const std::size_t src_off = (y0 + r) * ws + x0;
                    const std::size_t dst_off = r * ps_u;
                    for (std::size_t c = 0; c < ps_u; ++c) {
                        tpl[dst_off + c] = lvl0.img[src_off + c];
                        tpl_dx[dst_off + c] = i0x[src_off + c];
                        tpl_dy[dst_off + c] = i0y[src_off + c];
                    }
                }

                float sum_tx = 0.0f, sum_ty = 0.0f;
                float sum_txx = 0.0f, sum_txy = 0.0f, sum_tyy = 0.0f;
#if defined(SLIMCV_AVX2) && !defined(__EMSCRIPTEN__)
                if (use_avx2) {
                    simd::dis_patch_template_stats_avx2(
                        tpl_dx.data(), tpl_dy.data(), ps,
                        sum_tx, sum_ty, sum_txx, sum_txy, sum_tyy);
                } else
#endif
                {
                    dis_patch_template_stats_scalar(
                        tpl_dx.data(), tpl_dy.data(), ps,
                        sum_tx, sum_ty, sum_txx, sum_txy, sum_tyy);
                }

                const float hxx = sum_txx - sum_tx * sum_tx * inv_n;
                const float hxy = sum_txy - sum_tx * sum_ty * inv_n;
                const float hyy = sum_tyy - sum_ty * sum_ty * inv_n;
                const float hess_det = hxx * hyy - hxy * hxy;

                const std::size_t cy = std::min(hs - 1, y0 + ps_u / 2);
                const std::size_t cx = std::min(ws - 1, x0 + ps_u / 2);
                const float init_u = u_cur[cy * ws + cx];
                const float init_v = v_cur[cy * ws + cx];
                float u_p = init_u;
                float v_p = init_v;
                float best_u = init_u;
                float best_v = init_v;
                float best_ssd = std::numeric_limits<float>::infinity();
                float best_sum_d = 0.0f;

                const bool well_conditioned = (hess_det > 1e-6f * (hxx + hyy + 1.0f));
                const float inv_det = well_conditioned ? (1.0f / hess_det) : 0.0f;
                const float max_drift = static_cast<float>(2 * ps);

                if (well_conditioned && options.grad_descent_iters > 0) {
                    for (int it = 0; it < options.grad_descent_iters; ++it) {
                        float sum_d = 0.0f, sum_dx = 0.0f, sum_dy = 0.0f, sum_d2 = 0.0f;
#if defined(SLIMCV_AVX2) && !defined(__EMSCRIPTEN__)
                        if (use_avx2) {
                            simd::dis_patch_bilinear_grad_stats_avx2(
                                lvl1.img.data(), hs, ws,
                                tpl.data(), tpl_dx.data(), tpl_dy.data(), ps,
                                static_cast<float>(x0) + u_p, static_cast<float>(y0) + v_p,
                                sum_d, sum_dx, sum_dy, sum_d2);
                        } else
#endif
                        {
                            dis_patch_bilinear_grad_stats_scalar(
                                lvl1.img.data(), hs, ws,
                                tpl.data(), tpl_dx.data(), tpl_dy.data(), ps,
                                static_cast<float>(x0) + u_p, static_cast<float>(y0) + v_p,
                                sum_d, sum_dx, sum_dy, sum_d2);
                        }

                        const float ssd = std::max(0.0f, sum_d2 - sum_d * sum_d * inv_n);
                        if (ssd < best_ssd) {
                            best_ssd = ssd;
                            best_u = u_p;
                            best_v = v_p;
                            best_sum_d = sum_d;
                        }

                        const float bx = (sum_tx * sum_d) * inv_n - sum_dx;
                        const float by = (sum_ty * sum_d) * inv_n - sum_dy;
                        const float du = (hyy * bx - hxy * by) * inv_det;
                        const float dv = (hxx * by - hxy * bx) * inv_det;
                        if (!std::isfinite(du) || !std::isfinite(dv)) {
                            break;
                        }
                        u_p += du;
                        v_p += dv;
                        if (std::abs(u_p - init_u) > max_drift || std::abs(v_p - init_v) > max_drift) {
                            u_p = best_u;
                            v_p = best_v;
                            break;
                        }
                        if (du * du + dv * dv < 1e-4f) {
                            break;
                        }
                    }

                    // Final check at converged (u_p, v_p) if it moved past best_u/best_v
                    if (u_p != best_u || v_p != best_v) {
                        float sum_d = 0.0f, sum_dx = 0.0f, sum_dy = 0.0f, sum_d2 = 0.0f;
#if defined(SLIMCV_AVX2) && !defined(__EMSCRIPTEN__)
                        if (use_avx2) {
                            simd::dis_patch_bilinear_grad_stats_avx2(
                                lvl1.img.data(), hs, ws,
                                tpl.data(), tpl_dx.data(), tpl_dy.data(), ps,
                                static_cast<float>(x0) + u_p, static_cast<float>(y0) + v_p,
                                sum_d, sum_dx, sum_dy, sum_d2);
                        } else
#endif
                        {
                            dis_patch_bilinear_grad_stats_scalar(
                                lvl1.img.data(), hs, ws,
                                tpl.data(), tpl_dx.data(), tpl_dy.data(), ps,
                                static_cast<float>(x0) + u_p, static_cast<float>(y0) + v_p,
                                sum_d, sum_dx, sum_dy, sum_d2);
                        }
                        const float ssd = std::max(0.0f, sum_d2 - sum_d * sum_d * inv_n);
                        if (ssd < best_ssd) {
                            best_u = u_p;
                            best_v = v_p;
                            best_sum_d = sum_d;
                        }
                    }
                } else {
                    float sum_d = 0.0f, sum_dx = 0.0f, sum_dy = 0.0f, sum_d2 = 0.0f;
                    dis_patch_bilinear_grad_stats_scalar(
                        lvl1.img.data(), hs, ws,
                        tpl.data(), tpl_dx.data(), tpl_dy.data(), ps,
                        static_cast<float>(x0) + best_u, static_cast<float>(y0) + best_v,
                        sum_d, sum_dx, sum_dy, sum_d2);
                    best_sum_d = sum_d;
                }

                const float mean_d = best_sum_d * inv_n;
                for (std::size_t r = 0; r < ps_u; ++r) {
                    const float sy = static_cast<float>(y0 + r) + best_v;
                    for (std::size_t c = 0; c < ps_u; ++c) {
                        const float sx = static_cast<float>(x0 + c) + best_u;
                        const float warped = detail::sample_bilinear_f32(lvl1.img.data(), hs, ws, sx, sy);
                        const float diff = warped - tpl[r * ps_u + c] - mean_d;
                        const float wgt = 1.0f / std::max(1.0f, std::abs(diff));
                        const std::size_t idx = (y0 + r) * ws + (x0 + c);
                        num_u[idx] += wgt * best_u;
                        num_v[idx] += wgt * best_v;
                        den[idx] += wgt;
                    }
                }
            }
        }

        for (std::size_t idx = 0; idx < ns; ++idx) {
            if (den[idx] > 0.0f) {
                u_cur[idx] = num_u[idx] / den[idx];
                v_cur[idx] = num_v[idx] / den[idx];
            }
        }
        }

        if (options.variational_refinement_iters > 0) {
            variational_refine_scale(
                lvl0.img.data(), i0x.data(), i0y.data(), lvl1.img.data(),
                hs, ws, u_cur.data(), v_cur.data(),
                options.variational_refinement_iters,
                static_cast<float>(options.alpha),
                static_cast<float>(options.delta),
                static_cast<float>(options.gamma));
        }

        u_prev.swap(u_cur);
        v_prev.swap(v_cur);
        prev_h = hs;
        prev_w = ws;
    }

    for (int s = finest - 1; s >= 0; --s) {
        const auto& lvl = pyr0[static_cast<std::size_t>(s)];
        u_cur.resize(lvl.height * lvl.width);
        v_cur.resize(lvl.height * lvl.width);
        upsample_flow_2x(
            u_prev.data(), v_prev.data(), prev_h, prev_w,
            u_cur.data(), v_cur.data(), lvl.height, lvl.width);
        u_prev.swap(u_cur);
        v_prev.swap(v_cur);
        prev_h = lvl.height;
        prev_w = lvl.width;
    }

    // Output layout matches SlimCV registration flows: flow[0] = v (dy), flow[1] = u (dx).
    for (std::size_t i = 0; i < total; ++i) {
        flow[i] = v_prev[i];
        flow[total + i] = u_prev[i];
    }
    return true;
}

} // namespace slimcv
