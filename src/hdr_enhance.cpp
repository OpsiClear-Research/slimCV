#include "slimcv/hdr_enhance.hpp"
#include "slimcv/fast_filters.hpp"
#include "slimcv/linalg.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <numeric>
#include <span>
#include <vector>

namespace slimcv {
namespace {

inline std::size_t reflect101(std::ptrdiff_t idx, std::size_t len) noexcept {
    if (len <= 1) return 0;
    std::ptrdiff_t n = static_cast<std::ptrdiff_t>(len);
    while (idx < 0 || idx >= n) {
        if (idx < 0) idx = -idx;
        if (idx >= n) idx = 2 * n - 2 - idx;
    }
    return static_cast<std::size_t>(idx);
}

// Separable Burt-Adelson 5-tap Gaussian blur + 2x downsample: (h, w) -> ((h+1)/2, (w+1)/2)
std::vector<double> pyr_down(
    const double* src,
    std::size_t h,
    std::size_t w,
    std::size_t channels,
    std::size_t& out_h,
    std::size_t& out_w) {
    out_h = (h + 1) / 2;
    out_w = (w + 1) / 2;
    constexpr double kW[5] = {1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0};

    std::vector<double> tmp(h * out_w * channels, 0.0);
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t ox = 0; ox < out_w; ++ox) {
            const std::ptrdiff_t sx0 = static_cast<std::ptrdiff_t>(ox * 2);
            double* dst_px = tmp.data() + (y * out_w + ox) * channels;
            for (int k = -2; k <= 2; ++k) {
                const std::size_t sx = reflect101(sx0 + k, w);
                const double wk = kW[k + 2];
                const double* src_px = src + (y * w + sx) * channels;
                for (std::size_t c = 0; c < channels; ++c) {
                    dst_px[c] += wk * src_px[c];
                }
            }
        }
    }

    std::vector<double> out(out_h * out_w * channels, 0.0);
    for (std::size_t oy = 0; oy < out_h; ++oy) {
        const std::ptrdiff_t sy0 = static_cast<std::ptrdiff_t>(oy * 2);
        for (std::size_t ox = 0; ox < out_w; ++ox) {
            double* dst_px = out.data() + (oy * out_w + ox) * channels;
            for (int k = -2; k <= 2; ++k) {
                const std::size_t sy = reflect101(sy0 + k, h);
                const double wk = kW[k + 2];
                const double* src_px = tmp.data() + (sy * out_w + ox) * channels;
                for (std::size_t c = 0; c < channels; ++c) {
                    dst_px[c] += wk * src_px[c];
                }
            }
        }
    }
    return out;
}

// Separable Burt-Adelson 2x upsample from (sh, sw) to arbitrary (th, tw), preserving constants exactly.
std::vector<double> pyr_up(
    const double* src,
    std::size_t sh,
    std::size_t sw,
    std::size_t th,
    std::size_t tw,
    std::size_t channels) {
    std::vector<double> tmp(sh * tw * channels, 0.0);
    for (std::size_t sy = 0; sy < sh; ++sy) {
        for (std::size_t tx = 0; tx < tw; ++tx) {
            double* dst_px = tmp.data() + (sy * tw + tx) * channels;
            const std::ptrdiff_t base = static_cast<std::ptrdiff_t>(tx / 2);
            if ((tx & 1u) == 0u) {
                const std::size_t x_m = reflect101(base - 1, sw);
                const std::size_t x_0 = reflect101(base, sw);
                const std::size_t x_p = reflect101(base + 1, sw);
                const double* pm = src + (sy * sw + x_m) * channels;
                const double* p0 = src + (sy * sw + x_0) * channels;
                const double* pp = src + (sy * sw + x_p) * channels;
                for (std::size_t c = 0; c < channels; ++c) {
                    dst_px[c] = 0.125 * pm[c] + 0.75 * p0[c] + 0.125 * pp[c];
                }
            } else {
                const std::size_t x_0 = reflect101(base, sw);
                const std::size_t x_p = reflect101(base + 1, sw);
                const double* p0 = src + (sy * sw + x_0) * channels;
                const double* pp = src + (sy * sw + x_p) * channels;
                for (std::size_t c = 0; c < channels; ++c) {
                    dst_px[c] = 0.5 * (p0[c] + pp[c]);
                }
            }
        }
    }

    std::vector<double> out(th * tw * channels, 0.0);
    for (std::size_t ty = 0; ty < th; ++ty) {
        const std::ptrdiff_t base = static_cast<std::ptrdiff_t>(ty / 2);
        if ((ty & 1u) == 0u) {
            const std::size_t y_m = reflect101(base - 1, sh);
            const std::size_t y_0 = reflect101(base, sh);
            const std::size_t y_p = reflect101(base + 1, sh);
            for (std::size_t tx = 0; tx < tw; ++tx) {
                const double* pm = tmp.data() + (y_m * tw + tx) * channels;
                const double* p0 = tmp.data() + (y_0 * tw + tx) * channels;
                const double* pp = tmp.data() + (y_p * tw + tx) * channels;
                double* dst_px = out.data() + (ty * tw + tx) * channels;
                for (std::size_t c = 0; c < channels; ++c) {
                    dst_px[c] = 0.125 * pm[c] + 0.75 * p0[c] + 0.125 * pp[c];
                }
            }
        } else {
            const std::size_t y_0 = reflect101(base, sh);
            const std::size_t y_p = reflect101(base + 1, sh);
            for (std::size_t tx = 0; tx < tw; ++tx) {
                const double* p0 = tmp.data() + (y_0 * tw + tx) * channels;
                const double* pp = tmp.data() + (y_p * tw + tx) * channels;
                double* dst_px = out.data() + (ty * tw + tx) * channels;
                for (std::size_t c = 0; c < channels; ++c) {
                    dst_px[c] = 0.5 * (p0[c] + pp[c]);
                }
            }
        }
    }
    return out;
}

struct PyrLevel {
    std::size_t h = 0;
    std::size_t w = 0;
    std::vector<double> data;
};

std::vector<PyrLevel> build_gaussian_pyramid(
    const double* img,
    std::size_t h,
    std::size_t w,
    std::size_t channels,
    int levels) {
    std::vector<PyrLevel> g;
    g.reserve(static_cast<std::size_t>(levels));
    g.push_back({h, w, std::vector<double>(img, img + h * w * channels)});
    for (int l = 1; l < levels; ++l) {
        if (g.back().h <= 1 && g.back().w <= 1) break;
        std::size_t nh = 0, nw = 0;
        std::vector<double> next = pyr_down(g.back().data.data(), g.back().h, g.back().w, channels, nh, nw);
        g.push_back({nh, nw, std::move(next)});
    }
    return g;
}

std::vector<PyrLevel> build_laplacian_pyramid(
    const double* img,
    std::size_t h,
    std::size_t w,
    std::size_t channels,
    int levels) {
    std::vector<PyrLevel> g = build_gaussian_pyramid(img, h, w, channels, levels);
    const std::size_t n = g.size();
    std::vector<PyrLevel> lap(n);
    for (std::size_t l = 0; l + 1 < n; ++l) {
        std::vector<double> up = pyr_up(
            g[l + 1].data.data(), g[l + 1].h, g[l + 1].w, g[l].h, g[l].w, channels);
        lap[l].h = g[l].h;
        lap[l].w = g[l].w;
        lap[l].data.resize(g[l].data.size());
        for (std::size_t i = 0; i < lap[l].data.size(); ++i) {
            lap[l].data[i] = g[l].data[i] - up[i];
        }
    }
    lap[n - 1] = std::move(g[n - 1]);
    return lap;
}

template <typename T>
bool pyramid_collapse_impl(
    std::span<const T* const> levels,
    std::span<const std::size_t> heights,
    std::span<const std::size_t> widths,
    std::size_t channels,
    T* out) {
    const std::size_t n = levels.size();
    if (n == 0 || heights.size() != n || widths.size() != n || channels == 0 || !out) return false;
    for (std::size_t k = 0; k < n; ++k) {
        if (!levels[k] || heights[k] == 0 || widths[k] == 0) return false;
    }

    std::size_t cur_h = heights[n - 1];
    std::size_t cur_w = widths[n - 1];
    std::vector<double> acc(cur_h * cur_w * channels);
    for (std::size_t i = 0; i < acc.size(); ++i) {
        acc[i] = static_cast<double>(levels[n - 1][i]);
    }

    for (std::size_t k = n - 1; k-- > 0;) {
        const std::size_t th = heights[k];
        const std::size_t tw = widths[k];
        std::vector<double> up = pyr_up(acc.data(), cur_h, cur_w, th, tw, channels);
        const T* lvl = levels[k];
        for (std::size_t i = 0; i < up.size(); ++i) {
            up[i] += static_cast<double>(lvl[i]);
        }
        acc = std::move(up);
        cur_h = th;
        cur_w = tw;
    }

    for (std::size_t i = 0; i < acc.size(); ++i) {
        out[i] = static_cast<T>(acc[i]);
    }
    return true;
}

inline double debevec_weight(int z) noexcept {
    return static_cast<double>(std::min(z, 255 - z));
}

template <typename T>
double pixel_luminance(const T* px, std::size_t channels) noexcept {
    if (channels == 1) return std::max(0.0, static_cast<double>(px[0]));
    if (channels == 2) return std::max(0.0, 0.5 * (static_cast<double>(px[0]) + static_cast<double>(px[1])));
    const double r = std::max(0.0, static_cast<double>(px[0]));
    const double g = std::max(0.0, static_cast<double>(px[1]));
    const double b = std::max(0.0, static_cast<double>(px[2]));
    return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

template <typename T>
void apply_luminance_ratio_and_gamma(
    const T* hdr,
    T* ldr,
    std::size_t n_pix,
    std::size_t channels,
    const std::vector<double>& lum_in,
    const std::vector<double>& lum_out,
    double saturation,
    double gamma) {
    const double inv_gamma = (gamma > 0.0) ? (1.0 / gamma) : 1.0;
    for (std::size_t i = 0; i < n_pix; ++i) {
        const T* sp = hdr + i * channels;
        T* dp = ldr + i * channels;
        const double li = lum_in[i];
        const double lo = std::clamp(lum_out[i], 0.0, 1.0);
        if (channels == 1) {
            const double v = (gamma != 1.0 && lo > 0.0) ? std::pow(lo, inv_gamma) : lo;
            dp[0] = static_cast<T>(std::clamp(v, 0.0, 1.0));
        } else {
            const std::size_t color_ch = (channels >= 3) ? 3 : channels;
            for (std::size_t c = 0; c < color_ch; ++c) {
                double v = 0.0;
                if (li > 1e-12) {
                    const double ratio = std::max(0.0, static_cast<double>(sp[c])) / li;
                    v = lo * std::pow(ratio, saturation);
                } else {
                    v = lo;
                }
                v = std::clamp(v, 0.0, 1.0);
                if (gamma != 1.0 && v > 0.0) {
                    v = std::pow(v, inv_gamma);
                }
                dp[c] = static_cast<T>(std::clamp(v, 0.0, 1.0));
            }
            for (std::size_t c = color_ch; c < channels; ++c) {
                dp[c] = sp[c];
            }
        }
    }
}

template <typename T>
bool tonemap_reinhard_impl(
    const T* hdr,
    T* ldr,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double gamma,
    double intensity,
    double light_adapt,
    double color_adapt) {
    if (!hdr || !ldr || height == 0 || width == 0 || channels == 0) return false;
    if (!std::isfinite(gamma) || gamma <= 0.0 || !std::isfinite(intensity) ||
        !std::isfinite(light_adapt) || !std::isfinite(color_adapt)) {
        return false;
    }

    const std::size_t n_pix = height * width;
    std::vector<double> lum(n_pix);
    double log_sum = 0.0;
    double lum_sum = 0.0;
    double min_lum = std::numeric_limits<double>::infinity();
    double max_lum = 0.0;
    std::vector<double> chan_mean(channels, 0.0);

    for (std::size_t i = 0; i < n_pix; ++i) {
        const T* px = hdr + i * channels;
        const double l = pixel_luminance(px, channels);
        lum[i] = l;
        lum_sum += l;
        const double ll = std::log(l + 1e-6);
        log_sum += ll;
        min_lum = std::min(min_lum, ll);
        max_lum = std::max(max_lum, ll);
        for (std::size_t c = 0; c < channels; ++c) {
            chan_mean[c] += std::max(0.0, static_cast<double>(px[c]));
        }
    }

    if (max_lum <= min_lum || lum_sum <= 0.0) {
        std::fill_n(ldr, n_pix * channels, T(0));
        return true;
    }

    const double inv_n = 1.0 / static_cast<double>(n_pix);
    const double log_avg = log_sum * inv_n;
    const double lum_mean = lum_sum * inv_n;
    for (std::size_t c = 0; c < channels; ++c) {
        chan_mean[c] *= inv_n;
    }

    const double k_val = (max_lum - log_avg) / (max_lum - min_lum);
    const double m = std::clamp(0.3 + 0.7 * std::pow(std::clamp(k_val, 0.0, 1.0), 1.4), 0.3, 1.0);
    const double f = std::exp(-intensity);
    const double inv_gamma = (gamma != 1.0) ? (1.0 / gamma) : 1.0;

    const std::size_t color_ch = (channels >= 3) ? 3 : channels;
    double out_min = std::numeric_limits<double>::infinity();
    double out_max = -std::numeric_limits<double>::infinity();
    std::vector<double> tmp(n_pix * channels, 0.0);

    for (std::size_t i = 0; i < n_pix; ++i) {
        const T* px = hdr + i * channels;
        const double l = lum[i];
        for (std::size_t c = 0; c < color_ch; ++c) {
            const double val = std::max(0.0, static_cast<double>(px[c]));
            const double i_local = color_adapt * val + (1.0 - color_adapt) * l;
            const double i_global = color_adapt * chan_mean[c] + (1.0 - color_adapt) * lum_mean;
            const double i_adapt = light_adapt * i_local + (1.0 - light_adapt) * i_global;
            const double denom = val + std::pow(std::max(f * i_adapt, 1e-12), m);
            const double mapped = (denom > 0.0) ? (val / denom) : 0.0;
            tmp[i * channels + c] = mapped;
            out_min = std::min(out_min, mapped);
            out_max = std::max(out_max, mapped);
        }
        for (std::size_t c = color_ch; c < channels; ++c) {
            tmp[i * channels + c] = static_cast<double>(px[c]);
        }
    }

    const double span = out_max - out_min;
    for (std::size_t i = 0; i < n_pix; ++i) {
        for (std::size_t c = 0; c < color_ch; ++c) {
            double v = (span > 1e-12) ? ((tmp[i * channels + c] - out_min) / span) : 0.0;
            v = std::clamp(v, 0.0, 1.0);
            if (gamma != 1.0 && v > 0.0) {
                v = std::pow(v, inv_gamma);
            }
            ldr[i * channels + c] = static_cast<T>(std::clamp(v, 0.0, 1.0));
        }
        for (std::size_t c = color_ch; c < channels; ++c) {
            ldr[i * channels + c] = static_cast<T>(tmp[i * channels + c]);
        }
    }
    return true;
}

template <typename T>
bool tonemap_drago_impl(
    const T* hdr,
    T* ldr,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double gamma,
    double saturation,
    double bias) {
    if (!hdr || !ldr || height == 0 || width == 0 || channels == 0) return false;
    if (!std::isfinite(gamma) || gamma <= 0.0 || !std::isfinite(saturation) ||
        !std::isfinite(bias) || bias <= 0.0 || bias >= 1.0) {
        return false;
    }

    const std::size_t n_pix = height * width;
    std::vector<double> lum_in(n_pix);
    double log_sum = 0.0;
    double max_lw = 0.0;
    for (std::size_t i = 0; i < n_pix; ++i) {
        const double l = pixel_luminance(hdr + i * channels, channels);
        lum_in[i] = l;
        log_sum += std::log(l + 1e-6);
        max_lw = std::max(max_lw, l);
    }

    if (max_lw <= 0.0) {
        std::fill_n(ldr, n_pix * channels, T(0));
        return true;
    }

    const double lw_bar = std::exp(log_sum / static_cast<double>(n_pix));
    const double l_max = max_lw / lw_bar;
    const double p = std::log(bias) / std::log(0.5);
    const double norm = 1.0 / std::log10(l_max + 1.0);

    std::vector<double> lum_out(n_pix);
    for (std::size_t i = 0; i < n_pix; ++i) {
        const double lw_n = lum_in[i] / lw_bar;
        const double denom = std::log(2.0 + 8.0 * std::pow(std::clamp(lw_n / l_max, 0.0, 1.0), p));
        lum_out[i] = norm * std::log(lw_n + 1.0) / denom;
    }

    apply_luminance_ratio_and_gamma(hdr, ldr, n_pix, channels, lum_in, lum_out, saturation, gamma);
    return true;
}

template <typename T>
bool tonemap_durand_impl(
    const T* hdr,
    T* ldr,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double gamma,
    double contrast,
    double saturation,
    double sigma_spatial,
    double sigma_range) {
    if (!hdr || !ldr || height == 0 || width == 0 || channels == 0) return false;
    if (!std::isfinite(gamma) || gamma <= 0.0 || !std::isfinite(contrast) || contrast <= 0.0 ||
        !std::isfinite(saturation) || !std::isfinite(sigma_spatial) || sigma_spatial <= 0.0 ||
        !std::isfinite(sigma_range) || sigma_range <= 0.0) {
        return false;
    }

    const std::size_t n_pix = height * width;
    std::vector<double> lum_in(n_pix);
    std::vector<double> log_lum(n_pix);
    double log_min = std::numeric_limits<double>::infinity();
    double log_max = -std::numeric_limits<double>::infinity();

    for (std::size_t i = 0; i < n_pix; ++i) {
        const double l = pixel_luminance(hdr + i * channels, channels);
        lum_in[i] = l;
        const double ll = std::log10(std::max(l, 1e-6));
        log_lum[i] = ll;
        log_min = std::min(log_min, ll);
        log_max = std::max(log_max, ll);
    }

    if (log_max - log_min <= 1e-12) {
        std::fill_n(ldr, n_pix * channels, T(0));
        return true;
    }

    const double eff_sigma_range = std::max(sigma_range, (log_max - log_min) / 256.0);
    std::vector<double> base(n_pix);
    if (!bilateral_grid_into(log_lum.data(), base.data(), height, width, 1, sigma_spatial, eff_sigma_range)) {
        return false;
    }

    double base_min = std::numeric_limits<double>::infinity();
    double base_max = -std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < n_pix; ++i) {
        base_min = std::min(base_min, base[i]);
        base_max = std::max(base_max, base[i]);
    }

    const double base_span = std::max(base_max - base_min, 1e-6);
    const double comp = std::log10(contrast) / base_span;

    std::vector<double> lum_out(n_pix);
    double l_min = std::numeric_limits<double>::infinity();
    double l_max = -std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < n_pix; ++i) {
        const double detail = log_lum[i] - base[i];
        const double compressed = (base[i] - base_max) * comp + detail;
        const double val = std::pow(10.0, compressed);
        lum_out[i] = val;
        l_min = std::min(l_min, val);
        l_max = std::max(l_max, val);
    }

    const double l_span = l_max - l_min;
    if (l_span > 1e-12) {
        for (double& v : lum_out) {
            v = (v - l_min) / l_span;
        }
    }

    apply_luminance_ratio_and_gamma(hdr, ldr, n_pix, channels, lum_in, lum_out, saturation, gamma);
    return true;
}

template <typename T>
bool tonemap_mantiuk_impl(
    const T* hdr,
    T* ldr,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double gamma,
    double scale,
    double saturation) {
    if (!hdr || !ldr || height == 0 || width == 0 || channels == 0) return false;
    if (!std::isfinite(gamma) || gamma <= 0.0 || !std::isfinite(scale) ||
        !std::isfinite(saturation)) {
        return false;
    }

    const std::size_t n_pix = height * width;
    std::vector<double> lum_in(n_pix);
    std::vector<double> log_lum(n_pix);
    double log_min = std::numeric_limits<double>::infinity();
    double log_max = -std::numeric_limits<double>::infinity();

    for (std::size_t i = 0; i < n_pix; ++i) {
        const double l = pixel_luminance(hdr + i * channels, channels);
        lum_in[i] = l;
        const double ll = std::log10(std::max(l, 1e-6));
        log_lum[i] = ll;
        log_min = std::min(log_min, ll);
        log_max = std::max(log_max, ll);
    }

    if (log_max - log_min <= 1e-12) {
        std::fill_n(ldr, n_pix * channels, T(0));
        return true;
    }

    // Build Laplacian pyramid of log luminance and apply Mantiuk perceptual contrast compression
    const int max_lvl = std::max(1, std::min(8, static_cast<int>(std::floor(std::log2(static_cast<double>(std::min(height, width)))))));
    std::vector<PyrLevel> lap = build_laplacian_pyramid(log_lum.data(), height, width, 1, max_lvl);

    // Perceptual transducer compression on bandpass Laplacian details + scale
    for (std::size_t l = 0; l + 1 < lap.size(); ++l) {
        for (double& d : lap[l].data) {
            const double ad = std::abs(d);
            if (ad > 0.0) {
                const double mapped = scale * std::log1p(ad * 10.0) / std::log1p(10.0) * (ad / (1.0 + 0.2 * ad) + 1.0);
                // Smooth monotone contraction proportional to scale
                const double sign = (d >= 0.0) ? 1.0 : -1.0;
                d = sign * std::min(ad, mapped * 0.5 + scale * ad * 0.5);
            }
        }
    }
    // Compress coarsest base layer dynamic range smoothly
    {
        auto& base = lap.back().data;
        const double b_mean = std::accumulate(base.begin(), base.end(), 0.0) / static_cast<double>(base.size());
        for (double& b : base) {
            b = b_mean + scale * (b - b_mean);
        }
    }

    std::vector<const double*> lvl_ptrs(lap.size());
    std::vector<std::size_t> lvl_h(lap.size());
    std::vector<std::size_t> lvl_w(lap.size());
    for (std::size_t l = 0; l < lap.size(); ++l) {
        lvl_ptrs[l] = lap[l].data.data();
        lvl_h[l] = lap[l].h;
        lvl_w[l] = lap[l].w;
    }

    std::vector<double> log_out(n_pix);
    if (!pyramid_collapse_impl<double>(lvl_ptrs, lvl_h, lvl_w, 1, log_out.data())) {
        return false;
    }

    double out_min = std::numeric_limits<double>::infinity();
    double out_max = -std::numeric_limits<double>::infinity();
    std::vector<double> lum_out(n_pix);
    for (std::size_t i = 0; i < n_pix; ++i) {
        const double v = std::pow(10.0, log_out[i]);
        lum_out[i] = v;
        out_min = std::min(out_min, v);
        out_max = std::max(out_max, v);
    }
    const double span = out_max - out_min;
    if (span > 1e-12) {
        for (double& v : lum_out) {
            v = (v - out_min) / span;
        }
    }

    apply_luminance_ratio_and_gamma(hdr, ldr, n_pix, channels, lum_in, lum_out, saturation, gamma);
    return true;
}

// O(N) separable sliding-window minimum via monotonic deque (van Herk / Gil-Werman style)
void sliding_min_1d(const double* src, double* dst, std::size_t n, std::size_t stride, int radius) {
    std::deque<std::size_t> dq;
    const std::size_t r = static_cast<std::size_t>(std::max(0, radius));
    for (std::size_t i = 0; i < n + r; ++i) {
        if (i < n) {
            const double val = src[i * stride];
            while (!dq.empty() && src[dq.back() * stride] >= val) {
                dq.pop_back();
            }
            dq.push_back(i);
        }
        if (i >= r) {
            const std::size_t out_i = i - r;
            while (!dq.empty() && dq.front() + r < out_i) {
                dq.pop_front();
            }
            dst[out_i * stride] = src[dq.front() * stride];
        }
    }
}

std::vector<double> box_min_2d(const std::vector<double>& img, std::size_t h, std::size_t w, int patch_size) {
    const int rad = std::max(0, (patch_size - 1) / 2);
    std::vector<double> tmp(h * w);
    std::vector<double> out(h * w);
    for (std::size_t y = 0; y < h; ++y) {
        sliding_min_1d(img.data() + y * w, tmp.data() + y * w, w, 1, rad);
    }
    for (std::size_t x = 0; x < w; ++x) {
        sliding_min_1d(tmp.data() + x, out.data() + x, h, w, rad);
    }
    return out;
}

template <typename T>
bool dehaze_dcp_impl(
    const T* image,
    T* out,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    int patch_size,
    double omega,
    double t_min,
    int radius,
    double eps) {
    if (!image || !out || height == 0 || width == 0 || (channels != 1 && channels != 3)) return false;
    if (patch_size < 1 || !std::isfinite(omega) || omega < 0.0 || omega > 1.0 ||
        !std::isfinite(t_min) || t_min <= 0.0 || t_min > 1.0 || radius < 0 ||
        !std::isfinite(eps) || eps < 0.0) {
        return false;
    }

    const std::size_t n_pix = height * width;
    std::vector<double> img_d(n_pix * channels);
    std::vector<double> min_c(n_pix);
    for (std::size_t i = 0; i < n_pix; ++i) {
        double m = std::numeric_limits<double>::infinity();
        for (std::size_t c = 0; c < channels; ++c) {
            const double v = std::clamp(static_cast<double>(image[i * channels + c]), 0.0, 1.0);
            img_d[i * channels + c] = v;
            m = std::min(m, v);
        }
        min_c[i] = m;
    }

    const std::vector<double> dark = box_min_2d(min_c, height, width, patch_size);

    // Estimate atmospheric light A from top 0.1% brightest pixels in dark channel
    const std::size_t top_k = std::max<std::size_t>(1, n_pix / 1000);
    std::vector<std::size_t> idx(n_pix);
    std::iota(idx.begin(), idx.end(), 0);
    std::nth_element(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(n_pix - top_k), idx.end(),
                     [&](std::size_t a, std::size_t b) { return dark[a] < dark[b]; });

    std::size_t best_pix = idx[n_pix - top_k];
    double best_intensity = -1.0;
    for (std::size_t k = n_pix - top_k; k < n_pix; ++k) {
        const std::size_t p = idx[k];
        double inten = 0.0;
        for (std::size_t c = 0; c < channels; ++c) {
            inten += img_d[p * channels + c];
        }
        if (inten > best_intensity) {
            best_intensity = inten;
            best_pix = p;
        }
    }

    double A[3] = {1.0, 1.0, 1.0};
    for (std::size_t c = 0; c < channels; ++c) {
        A[c] = std::max(img_d[best_pix * channels + c], 1e-4);
    }

    // Normalized image dark channel -> raw transmission
    std::vector<double> norm_min_c(n_pix);
    for (std::size_t i = 0; i < n_pix; ++i) {
        double m = std::numeric_limits<double>::infinity();
        for (std::size_t c = 0; c < channels; ++c) {
            m = std::min(m, img_d[i * channels + c] / A[c]);
        }
        norm_min_c[i] = m;
    }
    const std::vector<double> norm_dark = box_min_2d(norm_min_c, height, width, patch_size);
    std::vector<double> raw_t(n_pix);
    for (std::size_t i = 0; i < n_pix; ++i) {
        raw_t[i] = 1.0 - omega * norm_dark[i];
    }

    // Refine transmission using O(1) Guided Filter
    std::vector<double> refined_t(n_pix);
    if (!guided_filter_into(img_d.data(), raw_t.data(), refined_t.data(),
                            height, width, channels, 1, radius, eps, 1)) {
        return false;
    }

    // Recover scene radiance
    for (std::size_t i = 0; i < n_pix; ++i) {
        const double t = std::max(refined_t[i], t_min);
        for (std::size_t c = 0; c < channels; ++c) {
            const double j = (img_d[i * channels + c] - A[c]) / t + A[c];
            out[i * channels + c] = static_cast<T>(std::clamp(j, 0.0, 1.0));
        }
    }
    return true;
}

template <typename T>
bool merge_mertens_impl(
    std::span<const T* const> images,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double contrast_weight,
    double saturation_weight,
    double exposure_weight,
    T* out) {
    const std::size_t P = images.size();
    if (P == 0 || !out || height == 0 || width == 0 || channels == 0) return false;
    for (std::size_t p = 0; p < P; ++p) {
        if (!images[p]) return false;
    }

    const std::size_t n_pix = height * width;
    std::vector<std::vector<double>> imgs_d(P, std::vector<double>(n_pix * channels));
    std::vector<std::vector<double>> weights(P, std::vector<double>(n_pix, 0.0));
    std::vector<double> w_sum(n_pix, 0.0);

    double global_min = std::numeric_limits<double>::infinity();
    double global_max = -std::numeric_limits<double>::infinity();

    std::vector<double> gray(n_pix);
    for (std::size_t p = 0; p < P; ++p) {
        const T* src = images[p];
        for (std::size_t i = 0; i < n_pix; ++i) {
            double mean_c = 0.0;
            double exp_w = 1.0;
            for (std::size_t c = 0; c < channels; ++c) {
                const double v = static_cast<double>(src[i * channels + c]);
                imgs_d[p][i * channels + c] = v;
                global_min = std::min(global_min, v);
                global_max = std::max(global_max, v);
                mean_c += v;
                if (exposure_weight > 0.0) {
                    const double d = v - 0.5;
                    exp_w *= std::exp(-(d * d) / (2.0 * 0.2 * 0.2));
                }
            }
            mean_c /= static_cast<double>(channels);
            if (channels >= 3) {
                gray[i] = 0.299 * imgs_d[p][i * channels + 0] +
                          0.587 * imgs_d[p][i * channels + 1] +
                          0.114 * imgs_d[p][i * channels + 2];
            } else {
                gray[i] = mean_c;
            }

            double sat_w = 1.0;
            if (saturation_weight > 0.0 && channels > 1) {
                double var = 0.0;
                for (std::size_t c = 0; c < channels; ++c) {
                    const double diff = imgs_d[p][i * channels + c] - mean_c;
                    var += diff * diff;
                }
                sat_w = std::sqrt(var / static_cast<double>(channels));
            }

            double w = 1.0;
            if (saturation_weight > 0.0) w *= std::pow(sat_w, saturation_weight);
            if (exposure_weight > 0.0) w *= std::pow(exp_w, exposure_weight);
            weights[p][i] = w;
        }

        // Contrast via 4-neighbor discrete Laplacian magnitude
        if (contrast_weight > 0.0) {
            for (std::size_t y = 0; y < height; ++y) {
                const std::size_t ym = (y > 0) ? (y - 1) : 0;
                const std::size_t yp = (y + 1 < height) ? (y + 1) : (height - 1);
                for (std::size_t x = 0; x < width; ++x) {
                    const std::size_t xm = (x > 0) ? (x - 1) : 0;
                    const std::size_t xp = (x + 1 < width) ? (x + 1) : (width - 1);
                    const std::size_t i = y * width + x;
                    const double lap = std::abs(
                        gray[ym * width + x] + gray[yp * width + x] +
                        gray[y * width + xm] + gray[y * width + xp] - 4.0 * gray[i]);
                    weights[p][i] *= std::pow(lap, contrast_weight);
                }
            }
        }

        for (std::size_t i = 0; i < n_pix; ++i) {
            weights[p][i] += 1e-12;
            w_sum[i] += weights[p][i];
        }
    }

    for (std::size_t p = 0; p < P; ++p) {
        for (std::size_t i = 0; i < n_pix; ++i) {
            weights[p][i] /= w_sum[i];
        }
    }

    const int max_lvl = std::max(1, std::min(8, static_cast<int>(std::floor(std::log2(static_cast<double>(std::min(height, width)))))));
    std::vector<PyrLevel> acc_pyr;

    for (std::size_t p = 0; p < P; ++p) {
        std::vector<PyrLevel> g_w = build_gaussian_pyramid(weights[p].data(), height, width, 1, max_lvl);
        std::vector<PyrLevel> l_i = build_laplacian_pyramid(imgs_d[p].data(), height, width, channels, max_lvl);
        if (p == 0) {
            acc_pyr.resize(l_i.size());
            for (std::size_t l = 0; l < l_i.size(); ++l) {
                acc_pyr[l].h = l_i[l].h;
                acc_pyr[l].w = l_i[l].w;
                acc_pyr[l].data.assign(l_i[l].data.size(), 0.0);
            }
        }
        for (std::size_t l = 0; l < acc_pyr.size(); ++l) {
            const std::size_t ln = acc_pyr[l].h * acc_pyr[l].w;
            for (std::size_t i = 0; i < ln; ++i) {
                const double gw = g_w[l].data[i];
                for (std::size_t c = 0; c < channels; ++c) {
                    acc_pyr[l].data[i * channels + c] += gw * l_i[l].data[i * channels + c];
                }
            }
        }
    }

    std::vector<const double*> lvl_ptrs(acc_pyr.size());
    std::vector<std::size_t> lvl_h(acc_pyr.size());
    std::vector<std::size_t> lvl_w(acc_pyr.size());
    for (std::size_t l = 0; l < acc_pyr.size(); ++l) {
        lvl_ptrs[l] = acc_pyr[l].data.data();
        lvl_h[l] = acc_pyr[l].h;
        lvl_w[l] = acc_pyr[l].w;
    }

    std::vector<double> fused(n_pix * channels);
    if (!pyramid_collapse_impl<double>(lvl_ptrs, lvl_h, lvl_w, channels, fused.data())) {
        return false;
    }
    for (std::size_t i = 0; i < fused.size(); ++i) {
        out[i] = static_cast<T>(std::clamp(fused[i], global_min, global_max));
    }
    return true;
}

template <typename T>
bool multiband_blend_impl(
    const T* img1,
    const T* img2,
    const T* mask,
    T* out,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    int levels) {
    if (!img1 || !img2 || !mask || !out || height == 0 || width == 0 || channels == 0 || levels < 1) {
        return false;
    }
    const std::size_t n_pix = height * width;
    std::vector<double> i1(n_pix * channels);
    std::vector<double> i2(n_pix * channels);
    std::vector<double> m(n_pix);
    for (std::size_t i = 0; i < n_pix * channels; ++i) {
        i1[i] = static_cast<double>(img1[i]);
        i2[i] = static_cast<double>(img2[i]);
    }
    for (std::size_t i = 0; i < n_pix; ++i) {
        m[i] = std::clamp(static_cast<double>(mask[i]), 0.0, 1.0);
    }

    const int eff_levels = std::max(1, std::min(levels, static_cast<int>(std::floor(std::log2(static_cast<double>(std::min(height, width))))) + 1));
    std::vector<PyrLevel> l1 = build_laplacian_pyramid(i1.data(), height, width, channels, eff_levels);
    std::vector<PyrLevel> l2 = build_laplacian_pyramid(i2.data(), height, width, channels, eff_levels);
    std::vector<PyrLevel> gm = build_gaussian_pyramid(m.data(), height, width, 1, eff_levels);

    std::vector<PyrLevel> blended(l1.size());
    std::vector<const double*> lvl_ptrs(l1.size());
    std::vector<std::size_t> lvl_h(l1.size());
    std::vector<std::size_t> lvl_w(l1.size());

    for (std::size_t l = 0; l < l1.size(); ++l) {
        blended[l].h = l1[l].h;
        blended[l].w = l1[l].w;
        const std::size_t ln = l1[l].h * l1[l].w;
        blended[l].data.resize(ln * channels);
        for (std::size_t i = 0; i < ln; ++i) {
            const double w2 = gm[l].data[i];
            const double w1 = 1.0 - w2;
            for (std::size_t c = 0; c < channels; ++c) {
                blended[l].data[i * channels + c] =
                    w1 * l1[l].data[i * channels + c] + w2 * l2[l].data[i * channels + c];
            }
        }
        lvl_ptrs[l] = blended[l].data.data();
        lvl_h[l] = blended[l].h;
        lvl_w[l] = blended[l].w;
    }

    std::vector<double> collapsed(n_pix * channels);
    if (!pyramid_collapse_impl<double>(lvl_ptrs, lvl_h, lvl_w, channels, collapsed.data())) {
        return false;
    }
    for (std::size_t i = 0; i < collapsed.size(); ++i) {
        out[i] = static_cast<T>(collapsed[i]);
    }
    return true;
}

} // namespace

bool pyramid_collapse_into(
    std::span<const double* const> levels,
    std::span<const std::size_t> heights,
    std::span<const std::size_t> widths,
    std::size_t channels,
    double* out) {
    return pyramid_collapse_impl<double>(levels, heights, widths, channels, out);
}

bool pyramid_collapse_into(
    std::span<const float* const> levels,
    std::span<const std::size_t> heights,
    std::span<const std::size_t> widths,
    std::size_t channels,
    float* out) {
    return pyramid_collapse_impl<float>(levels, heights, widths, channels, out);
}

bool calibrate_debevec_into(
    std::span<const std::uint8_t* const> images,
    std::span<const double> times,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double lam,
    std::size_t samples,
    double* response_out) {
    const std::size_t P = images.size();
    if (P < 2 || times.size() != P || height == 0 || width == 0 || channels == 0 || !response_out) {
        return false;
    }
    if (!std::isfinite(lam) || lam < 0.0 || samples == 0) {
        return false;
    }
    for (std::size_t j = 0; j < P; ++j) {
        if (!images[j] || !std::isfinite(times[j]) || times[j] <= 0.0) {
            return false;
        }
    }

    const std::size_t total = height * width;
    const std::size_t N = std::min(samples, total);
    std::vector<std::size_t> sample_idx(N);
    for (std::size_t i = 0; i < N; ++i) {
        sample_idx[i] = (i * total + total / 2) / N;
    }

    constexpr std::size_t n_levels = 256;
    const std::size_t n_cols = n_levels + N;
    const std::size_t n_rows = N * P + 1 + 254;

    std::vector<double> A(n_rows * n_cols, 0.0);
    std::vector<double> b(n_rows, 0.0);
    std::vector<double> x(n_cols, 0.0);
    std::vector<double> log_dt(P);
    for (std::size_t j = 0; j < P; ++j) {
        log_dt[j] = std::log(times[j]);
    }

    for (std::size_t c = 0; c < channels; ++c) {
        std::fill(A.begin(), A.end(), 0.0);
        std::fill(b.begin(), b.end(), 0.0);
        std::size_t k = 0;

        for (std::size_t i = 0; i < N; ++i) {
            const std::size_t pix = sample_idx[i];
            for (std::size_t j = 0; j < P; ++j) {
                const int z = static_cast<int>(images[j][pix * channels + c]);
                const double w = debevec_weight(z);
                A[k * n_cols + static_cast<std::size_t>(z)] = w;
                A[k * n_cols + n_levels + i] = -w;
                b[k] = w * log_dt[j];
                ++k;
            }
        }

        // Fix scale by setting middle intensity g(127) = 0
        A[k * n_cols + 127] = 1.0;
        b[k] = 0.0;
        ++k;

        // Smoothness equations for z = 1..254
        for (int z = 1; z <= 254; ++z) {
            const double w = lam * debevec_weight(z);
            A[k * n_cols + static_cast<std::size_t>(z - 1)] = w;
            A[k * n_cols + static_cast<std::size_t>(z)] = -2.0 * w;
            A[k * n_cols + static_cast<std::size_t>(z + 1)] = w;
            b[k] = 0.0;
            ++k;
        }

        if (!linalg::lstsq(A.data(), n_rows, n_cols, b.data(), 1, x.data())) {
            return false;
        }
        for (std::size_t z = 0; z < n_levels; ++z) {
            response_out[z * channels + c] = x[z];
        }
    }
    return true;
}

bool merge_debevec_into(
    std::span<const std::uint8_t* const> images,
    std::span<const double> times,
    const double* response,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double* hdr_out) {
    const std::size_t P = images.size();
    if (P == 0 || times.size() != P || height == 0 || width == 0 || channels == 0 || !hdr_out) {
        return false;
    }
    for (std::size_t j = 0; j < P; ++j) {
        if (!images[j] || !std::isfinite(times[j]) || times[j] <= 0.0) {
            return false;
        }
    }

    std::vector<double> calibrated;
    const double* g_ptr = response;
    if (!g_ptr) {
        calibrated.resize(256 * channels);
        if (P >= 2) {
            if (!calibrate_debevec_into(images, times, height, width, channels, 10.0, 70, calibrated.data())) {
                return false;
            }
        } else {
            for (int z = 0; z < 256; ++z) {
                const double val = std::log((static_cast<double>(z) + 0.5) / 255.5);
                for (std::size_t c = 0; c < channels; ++c) {
                    calibrated[static_cast<std::size_t>(z) * channels + c] = val;
                }
            }
        }
        g_ptr = calibrated.data();
    }

    std::vector<double> log_dt(P);
    std::size_t min_dt_idx = 0;
    std::size_t max_dt_idx = 0;
    for (std::size_t j = 0; j < P; ++j) {
        log_dt[j] = std::log(times[j]);
        if (times[j] < times[min_dt_idx]) min_dt_idx = j;
        if (times[j] > times[max_dt_idx]) max_dt_idx = j;
    }

    const std::size_t total = height * width;
    for (std::size_t i = 0; i < total; ++i) {
        for (std::size_t c = 0; c < channels; ++c) {
            double num = 0.0;
            double den = 0.0;
            bool all_high = true;
            bool all_low = true;
            for (std::size_t j = 0; j < P; ++j) {
                const int z = static_cast<int>(images[j][i * channels + c]);
                if (z < 128) all_high = false;
                if (z > 128) all_low = false;
                const double w = debevec_weight(z);
                if (w > 0.0) {
                    num += w * (g_ptr[static_cast<std::size_t>(z) * channels + c] - log_dt[j]);
                    den += w;
                }
            }
            double log_e = 0.0;
            if (den > 0.0) {
                log_e = num / den;
            } else if (all_high) {
                const int z = static_cast<int>(images[min_dt_idx][i * channels + c]);
                log_e = g_ptr[static_cast<std::size_t>(z) * channels + c] - log_dt[min_dt_idx];
            } else if (all_low) {
                const int z = static_cast<int>(images[max_dt_idx][i * channels + c]);
                log_e = g_ptr[static_cast<std::size_t>(z) * channels + c] - log_dt[max_dt_idx];
            } else {
                for (std::size_t j = 0; j < P; ++j) {
                    const int z = static_cast<int>(images[j][i * channels + c]);
                    log_e += g_ptr[static_cast<std::size_t>(z) * channels + c] - log_dt[j];
                }
                log_e /= static_cast<double>(P);
            }
            hdr_out[i * channels + c] = std::exp(std::clamp(log_e, -40.0, 40.0));
        }
    }
    return true;
}

bool merge_mertens_into(
    std::span<const double* const> images,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double contrast_weight,
    double saturation_weight,
    double exposure_weight,
    double* out) {
    return merge_mertens_impl<double>(images, height, width, channels, contrast_weight, saturation_weight, exposure_weight, out);
}

bool merge_mertens_into(
    std::span<const float* const> images,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double contrast_weight,
    double saturation_weight,
    double exposure_weight,
    float* out) {
    return merge_mertens_impl<float>(images, height, width, channels, contrast_weight, saturation_weight, exposure_weight, out);
}

bool tonemap_reinhard_into(
    const double* hdr,
    double* ldr,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double gamma,
    double intensity,
    double light_adapt,
    double color_adapt) {
    return tonemap_reinhard_impl<double>(hdr, ldr, height, width, channels, gamma, intensity, light_adapt, color_adapt);
}

bool tonemap_reinhard_into(
    const float* hdr,
    float* ldr,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double gamma,
    double intensity,
    double light_adapt,
    double color_adapt) {
    return tonemap_reinhard_impl<float>(hdr, ldr, height, width, channels, gamma, intensity, light_adapt, color_adapt);
}

bool tonemap_drago_into(
    const double* hdr,
    double* ldr,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double gamma,
    double saturation,
    double bias) {
    return tonemap_drago_impl<double>(hdr, ldr, height, width, channels, gamma, saturation, bias);
}

bool tonemap_drago_into(
    const float* hdr,
    float* ldr,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double gamma,
    double saturation,
    double bias) {
    return tonemap_drago_impl<float>(hdr, ldr, height, width, channels, gamma, saturation, bias);
}

bool tonemap_durand_into(
    const double* hdr,
    double* ldr,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double gamma,
    double contrast,
    double saturation,
    double sigma_spatial,
    double sigma_range) {
    return tonemap_durand_impl<double>(hdr, ldr, height, width, channels, gamma, contrast, saturation, sigma_spatial, sigma_range);
}

bool tonemap_durand_into(
    const float* hdr,
    float* ldr,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double gamma,
    double contrast,
    double saturation,
    double sigma_spatial,
    double sigma_range) {
    return tonemap_durand_impl<float>(hdr, ldr, height, width, channels, gamma, contrast, saturation, sigma_spatial, sigma_range);
}

bool tonemap_mantiuk_into(
    const double* hdr,
    double* ldr,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double gamma,
    double scale,
    double saturation) {
    return tonemap_mantiuk_impl<double>(hdr, ldr, height, width, channels, gamma, scale, saturation);
}

bool tonemap_mantiuk_into(
    const float* hdr,
    float* ldr,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double gamma,
    double scale,
    double saturation) {
    return tonemap_mantiuk_impl<float>(hdr, ldr, height, width, channels, gamma, scale, saturation);
}

bool dehaze_dcp_into(
    const double* image,
    double* out,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    int patch_size,
    double omega,
    double t_min,
    int radius,
    double eps) {
    return dehaze_dcp_impl<double>(image, out, height, width, channels, patch_size, omega, t_min, radius, eps);
}

bool dehaze_dcp_into(
    const float* image,
    float* out,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    int patch_size,
    double omega,
    double t_min,
    int radius,
    double eps) {
    return dehaze_dcp_impl<float>(image, out, height, width, channels, patch_size, omega, t_min, radius, eps);
}

bool multiband_blend_into(
    const double* img1,
    const double* img2,
    const double* mask,
    double* out,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    int levels) {
    return multiband_blend_impl<double>(img1, img2, mask, out, height, width, channels, levels);
}

bool multiband_blend_into(
    const float* img1,
    const float* img2,
    const float* mask,
    float* out,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    int levels) {
    return multiband_blend_impl<float>(img1, img2, mask, out, height, width, channels, levels);
}

} // namespace slimcv
