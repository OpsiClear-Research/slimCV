#include "slimcv/comp_photo.hpp"

#include "checked_math.hpp"
#include "execution.hpp"
#include "slimcv/fft.hpp"
#include "slimcv/sparse_linalg.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <vector>

namespace slimcv {
namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kTwoPi = 2.0 * kPi;

inline std::size_t reflect101(std::ptrdiff_t idx, std::size_t len) noexcept {
    if (len <= 1) return 0;
    const auto n = static_cast<std::ptrdiff_t>(len);
    while (idx < 0 || idx >= n) {
        if (idx < 0) idx = -idx;
        if (idx >= n) idx = 2 * n - 2 - idx;
    }
    return static_cast<std::size_t>(idx);
}

inline std::size_t clamp_coord(std::ptrdiff_t idx, std::size_t len) noexcept {
    if (len <= 1) return 0;
    if (idx <= 0) return 0;
    const auto hi = static_cast<std::ptrdiff_t>(len - 1);
    return static_cast<std::size_t>(idx >= hi ? hi : idx);
}

// =============================================================================
// 1. Focus Stacking Helpers (Modified Laplacian + Tenengrad + Laplacian Pyramid)
// =============================================================================

void separable_box_sum(
    const std::vector<double>& src,
    std::vector<double>& dst,
    std::size_t height,
    std::size_t width,
    int radius) {
    const std::size_t n = height * width;
    dst.resize(n);
    if (radius <= 0) {
        std::copy(src.begin(), src.end(), dst.begin());
        return;
    }

    std::vector<double> tmp(n, 0.0);
    const auto r = static_cast<std::ptrdiff_t>(radius);
    const double inv_k = 1.0 / static_cast<double>(2 * radius + 1);

    // Horizontal pass
    for (std::size_t y = 0; y < height; ++y) {
        const std::size_t row = y * width;
        for (std::size_t x = 0; x < width; ++x) {
            const auto sx = static_cast<std::ptrdiff_t>(x);
            double acc = 0.0;
            for (std::ptrdiff_t dx = -r; dx <= r; ++dx) {
                acc += src[row + reflect101(sx + dx, width)];
            }
            tmp[row + x] = acc * inv_k;
        }
    }

    // Vertical pass
    for (std::size_t y = 0; y < height; ++y) {
        const auto sy = static_cast<std::ptrdiff_t>(y);
        for (std::size_t x = 0; x < width; ++x) {
            double acc = 0.0;
            for (std::ptrdiff_t dy = -r; dy <= r; ++dy) {
                acc += tmp[reflect101(sy + dy, height) * width + x];
            }
            dst[y * width + x] = acc * inv_k;
        }
    }
}

void pyr_down(
    const std::vector<double>& src,
    std::size_t h,
    std::size_t w,
    std::size_t ch,
    std::vector<double>& dst,
    std::size_t& out_h,
    std::size_t& out_w) {
    out_h = (h + 1) / 2;
    out_w = (w + 1) / 2;
    constexpr std::array<double, 5> kWeights{1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0};

    std::vector<double> horiz(h * out_w * ch, 0.0);
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t ox = 0; ox < out_w; ++ox) {
            const auto sx = static_cast<std::ptrdiff_t>(ox * 2);
            double* d = &horiz[(y * out_w + ox) * ch];
            for (int t = -2; t <= 2; ++t) {
                const std::size_t ix = reflect101(sx + t, w);
                const double wt = kWeights[static_cast<std::size_t>(t + 2)];
                const double* s = &src[(y * w + ix) * ch];
                for (std::size_t c = 0; c < ch; ++c) {
                    d[c] += wt * s[c];
                }
            }
        }
    }

    dst.assign(out_h * out_w * ch, 0.0);
    for (std::size_t oy = 0; oy < out_h; ++oy) {
        const auto sy = static_cast<std::ptrdiff_t>(oy * 2);
        for (int t = -2; t <= 2; ++t) {
            const std::size_t iy = reflect101(sy + t, h);
            const double wt = kWeights[static_cast<std::size_t>(t + 2)];
            const double* s_row = &horiz[iy * out_w * ch];
            double* d_row = &dst[oy * out_w * ch];
            for (std::size_t i = 0; i < out_w * ch; ++i) {
                d_row[i] += wt * s_row[i];
            }
        }
    }
}

void pyr_up(
    const std::vector<double>& src,
    std::size_t sh,
    std::size_t sw,
    std::size_t ch,
    std::size_t dh,
    std::size_t dw,
    std::vector<double>& dst) {
    // 5-tap upsampling normalized so constant signals expand identically.
    // Even positions: taps at k-1, k, k+1 with weights [1, 6, 1] / 8.
    // Odd positions:  taps at k, k+1 with weights [4, 4] / 8.
    std::vector<double> horiz(sh * dw * ch, 0.0);
    for (std::size_t y = 0; y < sh; ++y) {
        const double* s_row = &src[y * sw * ch];
        double* h_row = &horiz[y * dw * ch];
        for (std::size_t dx = 0; dx < dw; ++dx) {
            double* d = &h_row[dx * ch];
            if ((dx & 1u) == 0u) {
                const auto k = static_cast<std::ptrdiff_t>(dx / 2);
                const std::size_t im1 = reflect101(k - 1, sw);
                const std::size_t i0 = reflect101(k, sw);
                const std::size_t ip1 = reflect101(k + 1, sw);
                for (std::size_t c = 0; c < ch; ++c) {
                    d[c] = (s_row[im1 * ch + c] + 6.0 * s_row[i0 * ch + c] + s_row[ip1 * ch + c]) * 0.125;
                }
            } else {
                const auto k = static_cast<std::ptrdiff_t>(dx / 2);
                const std::size_t i0 = reflect101(k, sw);
                const std::size_t ip1 = reflect101(k + 1, sw);
                for (std::size_t c = 0; c < ch; ++c) {
                    d[c] = (s_row[i0 * ch + c] + s_row[ip1 * ch + c]) * 0.5;
                }
            }
        }
    }

    dst.assign(dh * dw * ch, 0.0);
    const std::size_t row_len = dw * ch;
    for (std::size_t dy = 0; dy < dh; ++dy) {
        double* d_row = &dst[dy * row_len];
        if ((dy & 1u) == 0u) {
            const auto k = static_cast<std::ptrdiff_t>(dy / 2);
            const double* rm1 = &horiz[reflect101(k - 1, sh) * row_len];
            const double* r0 = &horiz[reflect101(k, sh) * row_len];
            const double* rp1 = &horiz[reflect101(k + 1, sh) * row_len];
            for (std::size_t i = 0; i < row_len; ++i) {
                d_row[i] = (rm1[i] + 6.0 * r0[i] + rp1[i]) * 0.125;
            }
        } else {
            const auto k = static_cast<std::ptrdiff_t>(dy / 2);
            const double* r0 = &horiz[reflect101(k, sh) * row_len];
            const double* rp1 = &horiz[reflect101(k + 1, sh) * row_len];
            for (std::size_t i = 0; i < row_len; ++i) {
                d_row[i] = (r0[i] + rp1[i]) * 0.5;
            }
        }
    }
}

// =============================================================================
// 2. HDR+ Helpers
// =============================================================================

inline double sample_bilinear_reflect(
    const double* img,
    std::size_t h,
    std::size_t w,
    std::size_t ch,
    std::size_t c,
    double sy,
    double sx) noexcept {
    const auto iy0 = static_cast<std::ptrdiff_t>(std::floor(sy));
    const auto ix0 = static_cast<std::ptrdiff_t>(std::floor(sx));
    const double fy = sy - static_cast<double>(iy0);
    const double fx = sx - static_cast<double>(ix0);

    const std::size_t y0 = reflect101(iy0, h);
    const std::size_t y1 = reflect101(iy0 + 1, h);
    const std::size_t x0 = reflect101(ix0, w);
    const std::size_t x1 = reflect101(ix0 + 1, w);

    const double v00 = img[(y0 * w + x0) * ch + c];
    const double v01 = img[(y0 * w + x1) * ch + c];
    const double v10 = img[(y1 * w + x0) * ch + c];
    const double v11 = img[(y1 * w + x1) * ch + c];

    const double top = v00 + fx * (v01 - v00);
    const double bot = v10 + fx * (v11 - v10);
    return top + fy * (bot - top);
}

// =============================================================================
// 3. Closed-Form Matting Helpers
// =============================================================================

inline bool invert_3x3_sym(
    double a00, double a01, double a02,
    double a11, double a12,
    double a22,
    std::array<double, 6>& inv) noexcept {
    const double c00 = a11 * a22 - a12 * a12;
    const double c01 = a02 * a12 - a01 * a22;
    const double c02 = a01 * a12 - a02 * a11;
    const double c11 = a00 * a22 - a02 * a02;
    const double c12 = a02 * a01 - a00 * a12;
    const double c22 = a00 * a11 - a01 * a01;

    const double det = a00 * c00 + a01 * c01 + a02 * c02;
    if (!(det > 0.0) || !std::isfinite(det)) {
        return false;
    }
    const double inv_det = 1.0 / det;
    inv[0] = c00 * inv_det;
    inv[1] = c01 * inv_det;
    inv[2] = c02 * inv_det;
    inv[3] = c11 * inv_det;
    inv[4] = c12 * inv_det;
    inv[5] = c22 * inv_det;
    return true;
}

// =============================================================================
// 5 & 6. Vignetting & Chromatic Aberration Templates
// =============================================================================

template <typename T>
bool correct_vignetting_impl(
    const T* image,
    T* out,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double k1,
    double k2,
    double k3,
    std::optional<std::array<double, 2>> center,
    bool inv) {
    if (!image || !out || height == 0 || width == 0 || channels == 0) {
        return false;
    }
    if (!std::isfinite(k1) || !std::isfinite(k2) || !std::isfinite(k3)) {
        return false;
    }
    std::size_t total = 0;
    if (!detail::try_multiply(height, width, std::numeric_limits<std::size_t>::max() / channels, total)) {
        return false;
    }
    (void)total;

    const double cx = center ? (*center)[0] : 0.5 * static_cast<double>(width - 1);
    const double cy = center ? (*center)[1] : 0.5 * static_cast<double>(height - 1);
    if (!std::isfinite(cx) || !std::isfinite(cy)) {
        return false;
    }

    const double max_dx = std::max(std::abs(cx), std::abs(static_cast<double>(width - 1) - cx));
    const double max_dy = std::max(std::abs(cy), std::abs(static_cast<double>(height - 1) - cy));
    double r_max2 = max_dx * max_dx + max_dy * max_dy;
    if (r_max2 <= 0.0) {
        r_max2 = 1.0;
    }
    const double inv_rmax2 = 1.0 / r_max2;

    const int workers = detail::active_workers(height * width);
    detail::partition(height, workers, [&](std::size_t y0, std::size_t y1, std::size_t) {
        for (std::size_t y = y0; y < y1; ++y) {
            const double dy = static_cast<double>(y) - cy;
            const double dy2 = dy * dy;
            for (std::size_t x = 0; x < width; ++x) {
                const double dx = static_cast<double>(x) - cx;
                const double r2 = (dx * dx + dy2) * inv_rmax2;
                const double gain = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3));
                const double scale = inv ? gain : (1.0 / std::max(gain, 1e-6));

                const std::size_t base = (y * width + x) * channels;
                for (std::size_t c = 0; c < channels; ++c) {
                    out[base + c] = static_cast<T>(static_cast<double>(image[base + c]) * scale);
                }
            }
        }
    });
    return true;
}

inline void catmull_rom_weights(double t, std::array<double, 4>& w) noexcept {
    const double t2 = t * t;
    const double t3 = t2 * t;
    w[0] = -0.5 * t + t2 - 0.5 * t3;
    w[1] = 1.0 - 2.5 * t2 + 1.5 * t3;
    w[2] = 0.5 * t + 2.0 * t2 - 1.5 * t3;
    w[3] = -0.5 * t2 + 0.5 * t3;
}

template <typename T>
inline double sample_bicubic_clamped(
    const T* image,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double sy,
    double sx,
    std::size_t c) noexcept {
    const double ry = std::round(sy);
    const double rx = std::round(sx);
    if (std::abs(sy - ry) < 1e-12 && std::abs(sx - rx) < 1e-12) {
        const std::size_t iy = clamp_coord(static_cast<std::ptrdiff_t>(ry), height);
        const std::size_t ix = clamp_coord(static_cast<std::ptrdiff_t>(rx), width);
        return static_cast<double>(image[(iy * width + ix) * channels + c]);
    }

    const auto iy0 = static_cast<std::ptrdiff_t>(std::floor(sy));
    const auto ix0 = static_cast<std::ptrdiff_t>(std::floor(sx));
    std::array<double, 4> wy{};
    std::array<double, 4> wx{};
    catmull_rom_weights(sy - static_cast<double>(iy0), wy);
    catmull_rom_weights(sx - static_cast<double>(ix0), wx);

    std::array<std::size_t, 4> xs{};
    for (int k = 0; k < 4; ++k) {
        xs[static_cast<std::size_t>(k)] = clamp_coord(ix0 + (k - 1), width);
    }

    double sum = 0.0;
    for (int j = 0; j < 4; ++j) {
        const std::size_t iy = clamp_coord(iy0 + (j - 1), height);
        const T* row = image + iy * width * channels;
        double row_sum = 0.0;
        for (int k = 0; k < 4; ++k) {
            row_sum += wx[static_cast<std::size_t>(k)]
                     * static_cast<double>(row[xs[static_cast<std::size_t>(k)] * channels + c]);
        }
        sum += wy[static_cast<std::size_t>(j)] * row_sum;
    }
    return sum;
}

template <typename T>
bool correct_chromatic_aberration_impl(
    const T* image,
    T* out,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double red_scale,
    double blue_scale,
    std::optional<std::array<double, 2>> center) {
    if (!image || !out || height == 0 || width == 0 || channels < 3) {
        return false;
    }
    if (!std::isfinite(red_scale) || !std::isfinite(blue_scale) || red_scale <= 0.0 || blue_scale <= 0.0) {
        return false;
    }
    std::size_t total = 0;
    if (!detail::try_multiply(height, width, std::numeric_limits<std::size_t>::max() / channels, total)) {
        return false;
    }
    (void)total;

    const double cx = center ? (*center)[0] : 0.5 * static_cast<double>(width - 1);
    const double cy = center ? (*center)[1] : 0.5 * static_cast<double>(height - 1);
    if (!std::isfinite(cx) || !std::isfinite(cy)) {
        return false;
    }

    const int workers = detail::active_workers(height * width);
    detail::partition(height, workers, [&](std::size_t y0, std::size_t y1, std::size_t) {
        for (std::size_t y = y0; y < y1; ++y) {
            const double dy = static_cast<double>(y) - cy;
            const double ry = cy + red_scale * dy;
            const double by = cy + blue_scale * dy;
            for (std::size_t x = 0; x < width; ++x) {
                const double dx = static_cast<double>(x) - cx;
                const double rx = cx + red_scale * dx;
                const double bx = cx + blue_scale * dx;

                const std::size_t base = (y * width + x) * channels;
                out[base + 0] = static_cast<T>(sample_bicubic_clamped(image, height, width, channels, ry, rx, 0));
                out[base + 1] = image[base + 1];
                out[base + 2] = static_cast<T>(sample_bicubic_clamped(image, height, width, channels, by, bx, 2));
                for (std::size_t c = 3; c < channels; ++c) {
                    out[base + c] = image[base + c];
                }
            }
        }
    });
    return true;
}

} // namespace

// =============================================================================
// Public API Implementations
// =============================================================================

bool focus_stack_into(
    std::span<const double* const> frames,
    double* out,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    int kernel_size,
    int levels) {
    if (frames.empty() || !out || height == 0 || width == 0 || channels == 0) {
        return false;
    }
    if (kernel_size < 1 || levels < 1) {
        return false;
    }
    std::size_t pix = 0;
    if (!detail::try_multiply(height, width, std::numeric_limits<std::size_t>::max() / channels, pix)) {
        return false;
    }
    for (const double* ptr : frames) {
        if (!ptr) return false;
    }

    const std::size_t n_frames = frames.size();
    const std::size_t total_elems = pix * channels;
    if (n_frames == 1) {
        std::memcpy(out, frames[0], total_elems * sizeof(double));
        return true;
    }

    // Step 1: Compute per-frame focus measure (Modified Laplacian + Tenengrad smoothed).
    const int box_radius = kernel_size / 2;
    std::vector<std::vector<double>> focus_maps(n_frames, std::vector<double>(pix, 0.0));
    std::vector<double> luma(pix);
    std::vector<double> raw_focus(pix);

    for (std::size_t k = 0; k < n_frames; ++k) {
        const double* img = frames[k];
        for (std::size_t p = 0; p < pix; ++p) {
            const double* px = img + p * channels;
            if (channels >= 3) {
                luma[p] = 0.299 * px[0] + 0.587 * px[1] + 0.114 * px[2];
            } else if (channels == 2) {
                luma[p] = 0.5 * (px[0] + px[1]);
            } else {
                luma[p] = px[0];
            }
        }

        for (std::size_t y = 0; y < height; ++y) {
            const auto sy = static_cast<std::ptrdiff_t>(y);
            const std::size_t ym1 = reflect101(sy - 1, height);
            const std::size_t yp1 = reflect101(sy + 1, height);
            for (std::size_t x = 0; x < width; ++x) {
                const auto sx = static_cast<std::ptrdiff_t>(x);
                const std::size_t xm1 = reflect101(sx - 1, width);
                const std::size_t xp1 = reflect101(sx + 1, width);

                const double c00 = luma[y * width + x];
                const double cn1 = luma[ym1 * width + x];
                const double cs1 = luma[yp1 * width + x];
                const double cw1 = luma[y * width + xm1];
                const double ce1 = luma[y * width + xp1];

                const double ml = std::abs(2.0 * c00 - cw1 - ce1) + std::abs(2.0 * c00 - cn1 - cs1);

                const double cnw = luma[ym1 * width + xm1];
                const double cne = luma[ym1 * width + xp1];
                const double csw = luma[yp1 * width + xm1];
                const double cse = luma[yp1 * width + xp1];
                const double gx = (cne + 2.0 * ce1 + cse) - (cnw + 2.0 * cw1 + csw);
                const double gy = (csw + 2.0 * cs1 + cse) - (cnw + 2.0 * cn1 + cne);

                raw_focus[y * width + x] = ml + 0.25 * std::sqrt(gx * gx + gy * gy);
            }
        }

        separable_box_sum(raw_focus, focus_maps[k], height, width, box_radius);
    }

    // Step 2: Winner-take-all masks (with equal tie splitting for flat regions).
    std::vector<std::vector<double>> masks(n_frames, std::vector<double>(pix, 0.0));
    for (std::size_t p = 0; p < pix; ++p) {
        double max_f = focus_maps[0][p];
        for (std::size_t k = 1; k < n_frames; ++k) {
            if (focus_maps[k][p] > max_f) {
                max_f = focus_maps[k][p];
            }
        }
        if (max_f <= 1e-12) {
            const double w = 1.0 / static_cast<double>(n_frames);
            for (std::size_t k = 0; k < n_frames; ++k) {
                masks[k][p] = w;
            }
        } else {
            const double thresh = max_f * (1.0 - 1e-12);
            std::size_t ties = 0;
            for (std::size_t k = 0; k < n_frames; ++k) {
                if (focus_maps[k][p] >= thresh) ++ties;
            }
            const double w = 1.0 / static_cast<double>(ties);
            for (std::size_t k = 0; k < n_frames; ++k) {
                if (focus_maps[k][p] >= thresh) {
                    masks[k][p] = w;
                }
            }
        }
    }

    // Determine effective pyramid depth.
    std::vector<std::pair<std::size_t, std::size_t>> level_dims;
    level_dims.emplace_back(height, width);
    while (static_cast<int>(level_dims.size()) < levels) {
        const auto [ch_h, ch_w] = level_dims.back();
        if (ch_h < 4 || ch_w < 4) break;
        level_dims.emplace_back((ch_h + 1) / 2, (ch_w + 1) / 2);
    }
    const std::size_t L = level_dims.size();

    if (L == 1) {
        std::fill(out, out + total_elems, 0.0);
        for (std::size_t k = 0; k < n_frames; ++k) {
            const double* img = frames[k];
            const std::vector<double>& m = masks[k];
            for (std::size_t p = 0; p < pix; ++p) {
                const double w = m[p];
                if (w == 0.0) continue;
                for (std::size_t c = 0; c < channels; ++c) {
                    out[p * channels + c] += w * img[p * channels + c];
                }
            }
        }
        return true;
    }

    // Step 3: Accumulate Laplacian pyramid weighted by Gaussian pyramid of masks.
    std::vector<std::vector<double>> fused_lap(L);
    std::vector<std::vector<double>> weight_sum(L);
    for (std::size_t l = 0; l < L; ++l) {
        const std::size_t lp = level_dims[l].first * level_dims[l].second;
        fused_lap[l].assign(lp * channels, 0.0);
        weight_sum[l].assign(lp, 0.0);
    }

    std::vector<std::vector<double>> img_pyr(L);
    std::vector<std::vector<double>> w_pyr(L);
    std::vector<double> up_buf;

    for (std::size_t k = 0; k < n_frames; ++k) {
        img_pyr[0].assign(frames[k], frames[k] + total_elems);
        w_pyr[0] = std::move(masks[k]);
        for (std::size_t l = 0; l + 1 < L; ++l) {
            std::size_t nh = 0, nw = 0;
            pyr_down(img_pyr[l], level_dims[l].first, level_dims[l].second, channels, img_pyr[l + 1], nh, nw);
            pyr_down(w_pyr[l], level_dims[l].first, level_dims[l].second, 1, w_pyr[l + 1], nh, nw);
        }

        for (std::size_t l = 0; l < L; ++l) {
            const std::size_t lh = level_dims[l].first;
            const std::size_t lw = level_dims[l].second;
            const std::size_t lp = lh * lw;
            for (std::size_t p = 0; p < lp; ++p) {
                weight_sum[l][p] += w_pyr[l][p];
            }
            if (l + 1 < L) {
                pyr_up(img_pyr[l + 1], level_dims[l + 1].first, level_dims[l + 1].second,
                       channels, lh, lw, up_buf);
                for (std::size_t p = 0; p < lp; ++p) {
                    const double w = w_pyr[l][p];
                    if (w == 0.0) continue;
                    const std::size_t base = p * channels;
                    for (std::size_t c = 0; c < channels; ++c) {
                        fused_lap[l][base + c] += w * (img_pyr[l][base + c] - up_buf[base + c]);
                    }
                }
            } else {
                for (std::size_t p = 0; p < lp; ++p) {
                    const double w = w_pyr[l][p];
                    if (w == 0.0) continue;
                    const std::size_t base = p * channels;
                    for (std::size_t c = 0; c < channels; ++c) {
                        fused_lap[l][base + c] += w * img_pyr[l][base + c];
                    }
                }
            }
        }
    }

    // Normalize pyramid levels by accumulated weight (guards any boundary drift)
    for (std::size_t l = 0; l < L; ++l) {
        const std::size_t lp = level_dims[l].first * level_dims[l].second;
        for (std::size_t p = 0; p < lp; ++p) {
            const double ws = weight_sum[l][p];
            if (ws > 0.0 && std::abs(ws - 1.0) > 1e-12) {
                const double inv_ws = 1.0 / ws;
                const std::size_t base = p * channels;
                for (std::size_t c = 0; c < channels; ++c) {
                    fused_lap[l][base + c] *= inv_ws;
                }
            }
        }
    }

    // Step 4: Collapse Laplacian pyramid from coarsest to finest.
    std::vector<double> cur = std::move(fused_lap[L - 1]);
    for (std::size_t l = L - 1; l-- > 0;) {
        const std::size_t dh = level_dims[l].first;
        const std::size_t dw = level_dims[l].second;
        pyr_up(cur, level_dims[l + 1].first, level_dims[l + 1].second, channels, dh, dw, up_buf);
        const std::size_t n_elems = dh * dw * channels;
        cur.resize(n_elems);
        for (std::size_t i = 0; i < n_elems; ++i) {
            cur[i] = fused_lap[l][i] + up_buf[i];
        }
    }

    std::memcpy(out, cur.data(), total_elems * sizeof(double));
    return true;
}

bool merge_burst_hdr_plus_into(
    std::span<const double* const> frames,
    double* out,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    int tile_size,
    double noise_sigma,
    double c_factor) {
    if (frames.empty() || !out || height == 0 || width == 0 || channels == 0) {
        return false;
    }
    if (tile_size < 4 || !std::isfinite(noise_sigma) || noise_sigma < 0.0 ||
        !std::isfinite(c_factor) || c_factor < 0.0) {
        return false;
    }
    std::size_t pix = 0;
    if (!detail::try_multiply(height, width, std::numeric_limits<std::size_t>::max() / channels, pix)) {
        return false;
    }
    for (const double* ptr : frames) {
        if (!ptr) return false;
    }

    const std::size_t n_frames = frames.size();
    const std::size_t total_elems = pix * channels;
    if (n_frames == 1) {
        std::memcpy(out, frames[0], total_elems * sizeof(double));
        return true;
    }

    const std::size_t T = static_cast<std::size_t>(tile_size);
    const std::size_t step = std::max<std::size_t>(1, T / 2);

    // Precompute 2D modified Hann window W and its mean squared norm.
    std::vector<double> wy(T), wx(T);
    for (std::size_t i = 0; i < T; ++i) {
        const double v = 0.5 * (1.0 - std::cos(kTwoPi * (static_cast<double>(i) + 0.5) / static_cast<double>(T)));
        wy[i] = v;
        wx[i] = v;
    }
    std::vector<double> win(T * T);
    double w2_sum = 0.0;
    for (std::size_t dy = 0; dy < T; ++dy) {
        for (std::size_t dx = 0; dx < T; ++dx) {
            const double v = wy[dy] * wx[dx];
            win[dy * T + dx] = v;
            w2_sum += v * v;
        }
    }
    const double w_norm2 = w2_sum / static_cast<double>(T * T);
    const double sigma_eff2 = w_norm2 * noise_sigma * noise_sigma;
    const double wiener_thresh = c_factor * sigma_eff2;

    // Extract luminance and 2x downsampled coarse luminance for every frame.
    const std::size_t ch = std::max<std::size_t>(1, height / 2);
    const std::size_t cw = std::max<std::size_t>(1, width / 2);
    std::vector<std::vector<double>> luma(n_frames, std::vector<double>(pix));
    std::vector<std::vector<double>> luma_c(n_frames, std::vector<double>(ch * cw));

    for (std::size_t k = 0; k < n_frames; ++k) {
        const double* img = frames[k];
        std::vector<double>& y_full = luma[k];
        for (std::size_t p = 0; p < pix; ++p) {
            const double* px = img + p * channels;
            if (channels >= 3) {
                y_full[p] = 0.299 * px[0] + 0.587 * px[1] + 0.114 * px[2];
            } else if (channels == 2) {
                y_full[p] = 0.5 * (px[0] + px[1]);
            } else {
                y_full[p] = px[0];
            }
        }
        std::vector<double>& y_c = luma_c[k];
        for (std::size_t y = 0; y < ch; ++y) {
            const std::size_t y0 = std::min(2 * y, height - 1);
            const std::size_t y1 = std::min(2 * y + 1, height - 1);
            for (std::size_t x = 0; x < cw; ++x) {
                const std::size_t x0 = std::min(2 * x, width - 1);
                const std::size_t x1 = std::min(2 * x + 1, width - 1);
                y_c[y * cw + x] = 0.25 * (y_full[y0 * width + x0] + y_full[y0 * width + x1]
                                        + y_full[y1 * width + x0] + y_full[y1 * width + x1]);
            }
        }
    }

    auto make_tile_starts = [T, step](std::size_t dim) {
        std::vector<std::size_t> starts;
        if (dim <= T) {
            starts.push_back(0);
            return starts;
        }
        for (std::size_t s = 0; s + T <= dim; s += step) {
            starts.push_back(s);
        }
        if (starts.back() + T < dim) {
            starts.push_back(dim - T);
        }
        return starts;
    };

    const std::vector<std::size_t> ty_list = make_tile_starts(height);
    const std::vector<std::size_t> tx_list = make_tile_starts(width);

    const std::size_t T_c = std::max<std::size_t>(4, T / 2);
    const int coarse_rad = std::max<int>(4, static_cast<int>(T / 2));

    std::vector<double> out_acc(total_elems, 0.0);
    std::vector<double> weight_acc(pix, 0.0);

    const std::array<std::size_t, 2> fft_shape{T, T};
    const std::size_t spec_len = T * (T / 2 + 1);
    std::vector<double> tile_buf(T * T);
    std::vector<double> tile_out(T * T);
    std::vector<std::complex<double>> spec_ref(spec_len);
    std::vector<std::complex<double>> spec_k(spec_len);
    std::vector<std::complex<double>> spec_merged(spec_len);
    std::vector<std::pair<double, double>> shifts(n_frames);

    for (std::size_t ty : ty_list) {
        for (std::size_t tx : tx_list) {
            shifts[0] = {0.0, 0.0};

            // 2-level coarse-to-fine block matching for frames 1 .. N-1 relative to frame 0.
            for (std::size_t k = 1; k < n_frames; ++k) {
                const std::vector<double>& ref_c = luma_c[0];
                const std::vector<double>& alt_c = luma_c[k];
                const std::size_t cty = std::min(ty / 2, ch - 1);
                const std::size_t ctx = std::min(tx / 2, cw - 1);

                double best_sad = std::numeric_limits<double>::infinity();
                int best_cdy = 0;
                int best_cdx = 0;
                for (int dy = -coarse_rad; dy <= coarse_rad; ++dy) {
                    for (int dx = -coarse_rad; dx <= coarse_rad; ++dx) {
                        double sad = 0.0;
                        for (std::size_t py = 0; py < T_c; ++py) {
                            const std::size_t ry = reflect101(static_cast<std::ptrdiff_t>(cty + py), ch);
                            const std::size_t ay = reflect101(static_cast<std::ptrdiff_t>(cty + py) + dy, ch);
                            for (std::size_t px = 0; px < T_c; ++px) {
                                const std::size_t rx = reflect101(static_cast<std::ptrdiff_t>(ctx + px), cw);
                                const std::size_t ax = reflect101(static_cast<std::ptrdiff_t>(ctx + px) + dx, cw);
                                sad += std::abs(ref_c[ry * cw + rx] - alt_c[ay * cw + ax]);
                            }
                        }
                        const int dist2 = dy * dy + dx * dx;
                        const int best_dist2 = best_cdy * best_cdy + best_cdx * best_cdx;
                        if (sad < best_sad - 1e-12 || (std::abs(sad - best_sad) <= 1e-12 && dist2 < best_dist2)) {
                            best_sad = sad;
                            best_cdy = dy;
                            best_cdx = dx;
                        }
                    }
                }

                // Fine search in [-2, +2] x [-2, +2] around (2 * best_cdy, 2 * best_cdx)
                const std::vector<double>& ref_f = luma[0];
                const std::vector<double>& alt_f = luma[k];
                const int init_dy = 2 * best_cdy;
                const int init_dx = 2 * best_cdx;

                double fine_ssd[5][5]{};
                double best_ssd = std::numeric_limits<double>::infinity();
                int best_fi = 2;
                int best_fj = 2;

                for (int i = 0; i < 5; ++i) {
                    const int dy = init_dy + (i - 2);
                    for (int j = 0; j < 5; ++j) {
                        const int dx = init_dx + (j - 2);
                        double ssd = 0.0;
                        for (std::size_t py = 0; py < T; ++py) {
                            const std::size_t ry = reflect101(static_cast<std::ptrdiff_t>(ty + py), height);
                            const std::size_t ay = reflect101(static_cast<std::ptrdiff_t>(ty + py) + dy, height);
                            for (std::size_t px = 0; px < T; ++px) {
                                const std::size_t rx = reflect101(static_cast<std::ptrdiff_t>(tx + px), width);
                                const std::size_t ax = reflect101(static_cast<std::ptrdiff_t>(tx + px) + dx, width);
                                const double diff = ref_f[ry * width + rx] - alt_f[ay * width + ax];
                                ssd += diff * diff;
                            }
                        }
                        fine_ssd[i][j] = ssd;
                        const int dist2 = dy * dy + dx * dx;
                        const int best_dy_cur = init_dy + (best_fi - 2);
                        const int best_dx_cur = init_dx + (best_fj - 2);
                        const int best_dist2 = best_dy_cur * best_dy_cur + best_dx_cur * best_dx_cur;
                        if (ssd < best_ssd - 1e-12 || (std::abs(ssd - best_ssd) <= 1e-12 && dist2 < best_dist2)) {
                            best_ssd = ssd;
                            best_fi = i;
                            best_fj = j;
                        }
                    }
                }

                double sub_dy = 0.0;
                double sub_dx = 0.0;
                if (best_fi > 0 && best_fi < 4) {
                    const double s_m = fine_ssd[best_fi - 1][best_fj];
                    const double s_0 = fine_ssd[best_fi][best_fj];
                    const double s_p = fine_ssd[best_fi + 1][best_fj];
                    const double denom = s_m - 2.0 * s_0 + s_p;
                    if (denom > 1e-12) {
                        sub_dy = std::clamp(0.5 * (s_m - s_p) / denom, -0.5, 0.5);
                        if (std::abs(sub_dy) < 1e-3) sub_dy = 0.0;
                    }
                }
                if (best_fj > 0 && best_fj < 4) {
                    const double s_m = fine_ssd[best_fi][best_fj - 1];
                    const double s_0 = fine_ssd[best_fi][best_fj];
                    const double s_p = fine_ssd[best_fi][best_fj + 1];
                    const double denom = s_m - 2.0 * s_0 + s_p;
                    if (denom > 1e-12) {
                        sub_dx = std::clamp(0.5 * (s_m - s_p) / denom, -0.5, 0.5);
                        if (std::abs(sub_dx) < 1e-3) sub_dx = 0.0;
                    }
                }

                shifts[k] = {
                    static_cast<double>(init_dy + (best_fi - 2)) + sub_dy,
                    static_cast<double>(init_dx + (best_fj - 2)) + sub_dx
                };
            }

            // Accumulate synthesis weights once per tile.
            for (std::size_t py = 0; py < T; ++py) {
                const std::size_t iy = ty + py;
                if (iy >= height) continue;
                for (std::size_t px = 0; px < T; ++px) {
                    const std::size_t ix = tx + px;
                    if (ix >= width) continue;
                    const double w = win[py * T + px];
                    weight_acc[iy * width + ix] += w * w;
                }
            }

            // Per-channel 2D DFT temporal Wiener shrinkage merge.
            for (std::size_t c = 0; c < channels; ++c) {
                const double* ref_img = frames[0];
                for (std::size_t py = 0; py < T; ++py) {
                    const std::size_t ry = reflect101(static_cast<std::ptrdiff_t>(ty + py), height);
                    for (std::size_t px = 0; px < T; ++px) {
                        const std::size_t rx = reflect101(static_cast<std::ptrdiff_t>(tx + px), width);
                        const std::size_t idx = py * T + px;
                        tile_buf[idx] = win[idx] * ref_img[(ry * width + rx) * channels + c];
                    }
                }
                rfftn_into(tile_buf.data(), spec_ref.data(), fft_shape, {}, true, false);
                std::copy(spec_ref.begin(), spec_ref.end(), spec_merged.begin());

                for (std::size_t k = 1; k < n_frames; ++k) {
                    const double* alt_img = frames[k];
                    const double sdy = shifts[k].first;
                    const double sdx = shifts[k].second;
                    const bool is_int = (std::abs(sdy - std::round(sdy)) < 1e-12) &&
                                        (std::abs(sdx - std::round(sdx)) < 1e-12);
                    if (is_int) {
                        const auto idy = static_cast<std::ptrdiff_t>(std::llround(sdy));
                        const auto idx_s = static_cast<std::ptrdiff_t>(std::llround(sdx));
                        for (std::size_t py = 0; py < T; ++py) {
                            const std::size_t ay = reflect101(static_cast<std::ptrdiff_t>(ty + py) + idy, height);
                            for (std::size_t px = 0; px < T; ++px) {
                                const std::size_t ax = reflect101(static_cast<std::ptrdiff_t>(tx + px) + idx_s, width);
                                const std::size_t idx = py * T + px;
                                tile_buf[idx] = win[idx] * alt_img[(ay * width + ax) * channels + c];
                            }
                        }
                    } else {
                        for (std::size_t py = 0; py < T; ++py) {
                            const double sy = static_cast<double>(ty + py) + sdy;
                            for (std::size_t px = 0; px < T; ++px) {
                                const double sx = static_cast<double>(tx + px) + sdx;
                                const std::size_t idx = py * T + px;
                                tile_buf[idx] = win[idx] * sample_bilinear_reflect(alt_img, height, width, channels, c, sy, sx);
                            }
                        }
                    }

                    rfftn_into(tile_buf.data(), spec_k.data(), fft_shape, {}, true, false);
                    for (std::size_t f = 0; f < spec_len; ++f) {
                        const std::complex<double> d = spec_ref[f] - spec_k[f];
                        const double d2 = std::norm(d);
                        const double denom = d2 + wiener_thresh;
                        const double w = (denom > 0.0) ? (d2 / denom) : 1.0;
                        spec_merged[f] += spec_k[f] + w * d;
                    }
                }

                const double inv_n = 1.0 / static_cast<double>(n_frames);
                for (std::size_t f = 0; f < spec_len; ++f) {
                    spec_merged[f] *= inv_n;
                }
                irfftn_into(spec_merged.data(), tile_out.data(), fft_shape, {}, true, false);

                for (std::size_t py = 0; py < T; ++py) {
                    const std::size_t iy = ty + py;
                    if (iy >= height) continue;
                    for (std::size_t px = 0; px < T; ++px) {
                        const std::size_t ix = tx + px;
                        if (ix >= width) continue;
                        const std::size_t idx = py * T + px;
                        out_acc[(iy * width + ix) * channels + c] += win[idx] * tile_out[idx];
                    }
                }
            }
        }
    }

    for (std::size_t p = 0; p < pix; ++p) {
        const double wa = weight_acc[p];
        const double inv_w = (wa > 0.0) ? (1.0 / wa) : 1.0;
        for (std::size_t c = 0; c < channels; ++c) {
            out[p * channels + c] = out_acc[p * channels + c] * inv_w;
        }
    }
    return true;
}

bool alpha_matting_closed_form_into(
    const double* image,
    const double* trimap,
    double* out_alpha,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double eps,
    int win_radius) {
    if (!image || !trimap || !out_alpha || height == 0 || width == 0 || channels == 0) {
        return false;
    }
    if (!std::isfinite(eps) || eps <= 0.0 || win_radius < 1) {
        return false;
    }
    std::size_t pix = 0;
    if (!detail::try_multiply(height, width, std::numeric_limits<std::size_t>::max() / channels, pix)) {
        return false;
    }

    std::vector<std::uint8_t> is_known(pix, 0);
    std::vector<double> known_val(pix, 0.0);
    std::size_t known_count = 0;
    for (std::size_t i = 0; i < pix; ++i) {
        const double t = trimap[i];
        if (t <= 0.01) {
            is_known[i] = 1;
            known_val[i] = 0.0;
            ++known_count;
        } else if (t >= 0.99) {
            is_known[i] = 1;
            known_val[i] = 1.0;
            ++known_count;
        }
    }

    if (known_count == pix) {
        std::memcpy(out_alpha, known_val.data(), pix * sizeof(double));
        return true;
    }
    if (known_count == 0) {
        for (std::size_t i = 0; i < pix; ++i) {
            out_alpha[i] = std::clamp(trimap[i], 0.0, 1.0);
        }
        return true;
    }

    const std::size_t r = static_cast<std::size_t>(win_radius);
    const std::size_t win_side = 2 * r + 1;
    const bool full_windows = (height >= win_side && width >= win_side);
    const std::size_t cy_beg = full_windows ? r : 0;
    const std::size_t cy_end = full_windows ? (height - r) : height;
    const std::size_t cx_beg = full_windows ? r : 0;
    const std::size_t cx_end = full_windows ? (width - r) : width;

    // Identify active pixels (belonging to at least one window containing an unknown pixel).
    std::vector<std::int64_t> pix_to_act(pix, -1);
    std::vector<std::size_t> act_to_pix;
    struct WinRect {
        std::size_t y0, y1, x0, x1;
    };
    std::vector<WinRect> active_windows;

    for (std::size_t cy = cy_beg; cy < cy_end; ++cy) {
        const std::size_t y0 = (cy >= r) ? (cy - r) : 0;
        const std::size_t y1 = std::min(height, cy + r + 1);
        for (std::size_t cx = cx_beg; cx < cx_end; ++cx) {
            const std::size_t x0 = (cx >= r) ? (cx - r) : 0;
            const std::size_t x1 = std::min(width, cx + r + 1);
            bool has_unknown = false;
            for (std::size_t y = y0; y < y1 && !has_unknown; ++y) {
                for (std::size_t x = x0; x < x1; ++x) {
                    if (!is_known[y * width + x]) {
                        has_unknown = true;
                        break;
                    }
                }
            }
            if (!has_unknown) continue;

            active_windows.push_back({y0, y1, x0, x1});
            for (std::size_t y = y0; y < y1; ++y) {
                for (std::size_t x = x0; x < x1; ++x) {
                    const std::size_t p = y * width + x;
                    if (pix_to_act[p] < 0) {
                        pix_to_act[p] = static_cast<std::int64_t>(act_to_pix.size());
                        act_to_pix.push_back(p);
                    }
                }
            }
        }
    }

    const std::size_t n_act = act_to_pix.size();
    if (n_act == 0) {
        for (std::size_t i = 0; i < pix; ++i) {
            out_alpha[i] = is_known[i] ? known_val[i] : std::clamp(trimap[i], 0.0, 1.0);
        }
        return true;
    }

    const std::size_t max_m = win_side * win_side;
    std::vector<std::int64_t> coo_r;
    std::vector<std::int64_t> coo_c;
    std::vector<double> coo_v;
    coo_r.reserve(active_windows.size() * max_m * max_m + n_act);
    coo_c.reserve(active_windows.size() * max_m * max_m + n_act);
    coo_v.reserve(active_windows.size() * max_m * max_m + n_act);

    const std::size_t use_ch = (channels >= 3) ? 3 : channels;
    std::vector<std::int64_t> win_act(max_m);
    std::vector<std::array<double, 3>> win_diff(max_m);
    std::vector<std::array<double, 3>> win_pdiff(max_m);

    for (const auto& wr : active_windows) {
        std::size_t m = 0;
        std::array<double, 3> mu{0.0, 0.0, 0.0};
        for (std::size_t y = wr.y0; y < wr.y1; ++y) {
            for (std::size_t x = wr.x0; x < wr.x1; ++x) {
                const std::size_t p = y * width + x;
                win_act[m] = pix_to_act[p];
                const double* px = image + p * channels;
                for (std::size_t c = 0; c < use_ch; ++c) {
                    const double v = px[c];
                    win_diff[m][c] = v;
                    mu[c] += v;
                }
                ++m;
            }
        }
        const double inv_m = 1.0 / static_cast<double>(m);
        for (std::size_t c = 0; c < use_ch; ++c) {
            mu[c] *= inv_m;
        }
        for (std::size_t a = 0; a < m; ++a) {
            for (std::size_t c = 0; c < use_ch; ++c) {
                win_diff[a][c] -= mu[c];
            }
        }

        if (use_ch == 3) {
            double c00 = 0.0, c01 = 0.0, c02 = 0.0, c11 = 0.0, c12 = 0.0, c22 = 0.0;
            for (std::size_t a = 0; a < m; ++a) {
                const double d0 = win_diff[a][0];
                const double d1 = win_diff[a][1];
                const double d2 = win_diff[a][2];
                c00 += d0 * d0;
                c01 += d0 * d1;
                c02 += d0 * d2;
                c11 += d1 * d1;
                c12 += d1 * d2;
                c22 += d2 * d2;
            }
            const double reg = eps * inv_m;
            c00 = c00 * inv_m + reg;
            c01 = c01 * inv_m;
            c02 = c02 * inv_m;
            c11 = c11 * inv_m + reg;
            c12 = c12 * inv_m;
            c22 = c22 * inv_m + reg;

            std::array<double, 6> inv_cov{};
            if (!invert_3x3_sym(c00, c01, c02, c11, c12, c22, inv_cov)) {
                inv_cov = {1.0 / reg, 0.0, 0.0, 1.0 / reg, 0.0, 1.0 / reg};
            }
            for (std::size_t a = 0; a < m; ++a) {
                const double d0 = win_diff[a][0];
                const double d1 = win_diff[a][1];
                const double d2 = win_diff[a][2];
                win_pdiff[a][0] = inv_cov[0] * d0 + inv_cov[1] * d1 + inv_cov[2] * d2;
                win_pdiff[a][1] = inv_cov[1] * d0 + inv_cov[3] * d1 + inv_cov[4] * d2;
                win_pdiff[a][2] = inv_cov[2] * d0 + inv_cov[4] * d1 + inv_cov[5] * d2;
            }
        } else if (use_ch == 2) {
            double c00 = 0.0, c01 = 0.0, c11 = 0.0;
            for (std::size_t a = 0; a < m; ++a) {
                c00 += win_diff[a][0] * win_diff[a][0];
                c01 += win_diff[a][0] * win_diff[a][1];
                c11 += win_diff[a][1] * win_diff[a][1];
            }
            const double reg = eps * inv_m;
            c00 = c00 * inv_m + reg;
            c01 = c01 * inv_m;
            c11 = c11 * inv_m + reg;
            const double det = c00 * c11 - c01 * c01;
            const double inv_det = (det > 0.0) ? (1.0 / det) : (1.0 / (reg * reg));
            for (std::size_t a = 0; a < m; ++a) {
                win_pdiff[a][0] = (c11 * win_diff[a][0] - c01 * win_diff[a][1]) * inv_det;
                win_pdiff[a][1] = (-c01 * win_diff[a][0] + c00 * win_diff[a][1]) * inv_det;
                win_pdiff[a][2] = 0.0;
            }
        } else {
            double var = 0.0;
            for (std::size_t a = 0; a < m; ++a) {
                var += win_diff[a][0] * win_diff[a][0];
            }
            const double inv_var = 1.0 / (var * inv_m + eps * inv_m);
            for (std::size_t a = 0; a < m; ++a) {
                win_pdiff[a][0] = win_diff[a][0] * inv_var;
                win_pdiff[a][1] = 0.0;
                win_pdiff[a][2] = 0.0;
            }
        }

        for (std::size_t a = 0; a < m; ++a) {
            const std::int64_t ra = win_act[a];
            const double d0 = win_diff[a][0];
            const double d1 = win_diff[a][1];
            const double d2 = win_diff[a][2];
            for (std::size_t b = 0; b < m; ++b) {
                const double quad = d0 * win_pdiff[b][0] + d1 * win_pdiff[b][1] + d2 * win_pdiff[b][2];
                const double val = ((a == b) ? 1.0 : 0.0) - inv_m * (1.0 + quad);
                coo_r.push_back(ra);
                coo_c.push_back(win_act[b]);
                coo_v.push_back(val);
            }
        }
    }

    constexpr double kLambda = 100.0;
    std::vector<double> rhs(n_act, 0.0);
    for (std::size_t a = 0; a < n_act; ++a) {
        const std::size_t p = act_to_pix[a];
        if (is_known[p]) {
            const auto ia = static_cast<std::int64_t>(a);
            coo_r.push_back(ia);
            coo_c.push_back(ia);
            coo_v.push_back(kLambda);
            rhs[a] = kLambda * known_val[p];
        }
    }

    const sparse::CsrMatrix A = sparse::build_csr_from_coo(n_act, n_act, coo_r, coo_c, coo_v);
    const std::size_t max_iter = std::max<std::size_t>(4000, 4 * n_act);
    const sparse::SolveResult sol = sparse::pcg_solve(A, rhs, max_iter, 1e-8, sparse::Preconditioner::jacobi);

    for (std::size_t i = 0; i < pix; ++i) {
        out_alpha[i] = is_known[i] ? known_val[i] : 0.0;
    }
    for (std::size_t a = 0; a < n_act; ++a) {
        const std::size_t p = act_to_pix[a];
        out_alpha[p] = is_known[p] ? known_val[p] : std::clamp(sol.x[a], 0.0, 1.0);
    }
    return true;
}

bool transfer_color_ot_into(
    const double* source,
    std::size_t src_height,
    std::size_t src_width,
    const double* target,
    std::size_t tgt_height,
    std::size_t tgt_width,
    double* out,
    int n_projections,
    int iterations,
    std::uint64_t seed) {
    if (!source || !target || !out || src_height == 0 || src_width == 0 || tgt_height == 0 || tgt_width == 0) {
        return false;
    }
    if (n_projections < 1 || iterations < 1) {
        return false;
    }
    std::size_t ns = 0, nt = 0;
    if (!detail::try_multiply(src_height, src_width, std::numeric_limits<std::size_t>::max() / 3, ns) ||
        !detail::try_multiply(tgt_height, tgt_width, std::numeric_limits<std::size_t>::max() / 3, nt)) {
        return false;
    }

    std::vector<double> cur(source, source + ns * 3);
    std::vector<double> proj_s(ns);
    std::vector<double> proj_t(nt);
    std::vector<std::size_t> idx_s(ns);
    std::vector<double> disp(ns * 3);

    std::mt19937_64 rng(seed);
    std::normal_distribution<double> normal(0.0, 1.0);

    const std::size_t k_proj = static_cast<std::size_t>(n_projections);
    std::vector<std::array<double, 3>> dirs(k_proj);

    auto draw_unit = [&]() -> std::array<double, 3> {
        for (;;) {
            std::array<double, 3> v{normal(rng), normal(rng), normal(rng)};
            const double norm = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
            if (norm > 1e-12) {
                return {v[0] / norm, v[1] / norm, v[2] / norm};
            }
        }
    };

    const double step = (k_proj >= 3) ? (3.0 / static_cast<double>(k_proj))
                                      : (k_proj == 2 ? 1.5 : 1.0);

    for (int it = 0; it < iterations; ++it) {
        // Generate orthonormal 3D frames in triples for low-variance sliced Wasserstein transport.
        std::size_t k = 0;
        while (k + 3 <= k_proj) {
            std::array<double, 3> u0 = draw_unit();
            std::array<double, 3> v1 = draw_unit();
            const double d01 = u0[0] * v1[0] + u0[1] * v1[1] + u0[2] * v1[2];
            v1[0] -= d01 * u0[0];
            v1[1] -= d01 * u0[1];
            v1[2] -= d01 * u0[2];
            double n1 = std::sqrt(v1[0] * v1[0] + v1[1] * v1[1] + v1[2] * v1[2]);
            if (n1 <= 1e-12) {
                v1 = (std::abs(u0[0]) < 0.9) ? std::array<double, 3>{1.0, 0.0, 0.0}
                                             : std::array<double, 3>{0.0, 1.0, 0.0};
                const double dp = u0[0] * v1[0] + u0[1] * v1[1] + u0[2] * v1[2];
                v1[0] -= dp * u0[0];
                v1[1] -= dp * u0[1];
                v1[2] -= dp * u0[2];
                n1 = std::sqrt(v1[0] * v1[0] + v1[1] * v1[1] + v1[2] * v1[2]);
            }
            const std::array<double, 3> u1{v1[0] / n1, v1[1] / n1, v1[2] / n1};
            const std::array<double, 3> u2{
                u0[1] * u1[2] - u0[2] * u1[1],
                u0[2] * u1[0] - u0[0] * u1[2],
                u0[0] * u1[1] - u0[1] * u1[0]
            };
            dirs[k] = u0;
            dirs[k + 1] = u1;
            dirs[k + 2] = u2;
            k += 3;
        }
        while (k < k_proj) {
            dirs[k++] = draw_unit();
        }

        std::fill(disp.begin(), disp.end(), 0.0);
        for (const auto& u : dirs) {
            for (std::size_t i = 0; i < ns; ++i) {
                proj_s[i] = cur[i * 3 + 0] * u[0] + cur[i * 3 + 1] * u[1] + cur[i * 3 + 2] * u[2];
                idx_s[i] = i;
            }
            for (std::size_t j = 0; j < nt; ++j) {
                proj_t[j] = target[j * 3 + 0] * u[0] + target[j * 3 + 1] * u[1] + target[j * 3 + 2] * u[2];
            }

            std::sort(idx_s.begin(), idx_s.end(), [&](std::size_t a, std::size_t b) {
                return proj_s[a] < proj_s[b];
            });
            std::sort(proj_t.begin(), proj_t.end());

            for (std::size_t r = 0; r < ns; ++r) {
                double t_val = 0.0;
                if (nt == 1) {
                    t_val = proj_t[0];
                } else if (ns == 1) {
                    t_val = proj_t[nt / 2];
                } else {
                    const double pos = static_cast<double>(r) * static_cast<double>(nt - 1) / static_cast<double>(ns - 1);
                    const auto lo = static_cast<std::size_t>(std::floor(pos));
                    const std::size_t hi = std::min(lo + 1, nt - 1);
                    const double frac = pos - static_cast<double>(lo);
                    t_val = (1.0 - frac) * proj_t[lo] + frac * proj_t[hi];
                }

                const std::size_t i = idx_s[r];
                const double diff = t_val - proj_s[i];
                disp[i * 3 + 0] += diff * u[0];
                disp[i * 3 + 1] += diff * u[1];
                disp[i * 3 + 2] += diff * u[2];
            }
        }

        for (std::size_t m = 0; m < ns * 3; ++m) {
            cur[m] += step * disp[m];
        }
    }

    std::memcpy(out, cur.data(), ns * 3 * sizeof(double));
    return true;
}

bool correct_vignetting_into(
    const double* image,
    double* out,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double k1,
    double k2,
    double k3,
    std::optional<std::array<double, 2>> center,
    bool inv) {
    return correct_vignetting_impl(image, out, height, width, channels, k1, k2, k3, center, inv);
}

bool correct_vignetting_into(
    const float* image,
    float* out,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double k1,
    double k2,
    double k3,
    std::optional<std::array<double, 2>> center,
    bool inv) {
    return correct_vignetting_impl(image, out, height, width, channels, k1, k2, k3, center, inv);
}

bool correct_chromatic_aberration_into(
    const double* image,
    double* out,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double red_scale,
    double blue_scale,
    std::optional<std::array<double, 2>> center) {
    return correct_chromatic_aberration_impl(image, out, height, width, channels, red_scale, blue_scale, center);
}

bool correct_chromatic_aberration_into(
    const float* image,
    float* out,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double red_scale,
    double blue_scale,
    std::optional<std::array<double, 2>> center) {
    return correct_chromatic_aberration_impl(image, out, height, width, channels, red_scale, blue_scale, center);
}

} // namespace slimcv
