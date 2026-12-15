#include "slimcv/color_isp.hpp"

#include "checked_math.hpp"
#include "execution.hpp"
#include "slimcv/fast_filters.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <type_traits>
#include <vector>

namespace slimcv {
namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kTwoPi = 2.0 * kPi;

// Sign-symmetric extended sRGB transfer functions for unclipped roundtrip.
inline double srgb_to_linear(double v) noexcept {
    const double av = std::abs(v);
    const double lin = (av > 0.04045)
        ? std::pow((av + 0.055) / 1.055, 2.4)
        : (av / 12.92);
    return (v < 0.0) ? -lin : lin;
}

inline double linear_to_srgb(double v) noexcept {
    const double av = std::abs(v);
    const double srgb = (av > 0.0031308)
        ? (1.055 * std::pow(av, 1.0 / 2.4) - 0.055)
        : (av * 12.92);
    return (v < 0.0) ? -srgb : srgb;
}

inline std::size_t reflect101(std::ptrdiff_t idx, std::size_t len) noexcept {
    if (len <= 1) return 0;
    const auto n = static_cast<std::ptrdiff_t>(len);
    while (idx < 0 || idx >= n) {
        if (idx < 0) idx = -idx;
        if (idx >= n) idx = 2 * n - 2 - idx;
    }
    return static_cast<std::size_t>(idx);
}

template <typename T>
inline T store_pixel_value(double v) noexcept {
    if constexpr (std::is_same_v<T, std::uint8_t>) {
        return static_cast<std::uint8_t>(std::clamp(std::round(v), 0.0, 255.0));
    } else if constexpr (std::is_same_v<T, std::uint16_t>) {
        return static_cast<std::uint16_t>(std::clamp(std::round(v), 0.0, 65535.0));
    } else {
        return static_cast<T>(v);
    }
}

// =============================================================================
// 1. Bayer CFA Demosaicing (Malvar-He-Cutler 5x5 & Hirakawa-Parks AHD)
// =============================================================================

inline void pattern_red_origin(BayerPattern pattern, std::size_t& ry, std::size_t& rx) noexcept {
    switch (pattern) {
        case BayerPattern::rggb: ry = 0; rx = 0; break;
        case BayerPattern::bggr: ry = 1; rx = 1; break;
        case BayerPattern::grbg: ry = 0; rx = 1; break;
        case BayerPattern::gbrg: ry = 1; rx = 0; break;
    }
}

template <typename T>
bool demosaic_malvar_impl(
    const T* bayer,
    T* rgb,
    std::size_t height,
    std::size_t width,
    BayerPattern pattern) {
    std::size_t ry = 0, rx = 0;
    pattern_red_origin(pattern, ry, rx);

    auto at = [&](std::ptrdiff_t y, std::ptrdiff_t x) noexcept -> double {
        const std::size_t sy = reflect101(y, height);
        const std::size_t sx = reflect101(x, width);
        return static_cast<double>(bayer[sy * width + sx]);
    };

    const int workers = detail::active_workers(height * width);
    detail::partition(height, workers, [&](std::size_t y0, std::size_t y1, std::size_t) {
        for (std::size_t y = y0; y < y1; ++y) {
            const std::size_t py = (y & 1u) ^ ry;
            const auto sy = static_cast<std::ptrdiff_t>(y);
            for (std::size_t x = 0; x < width; ++x) {
                const std::size_t px = (x & 1u) ^ rx;
                const auto sx = static_cast<std::ptrdiff_t>(x);

                const double c00 = at(sy, sx);
                const double c_n1 = at(sy - 1, sx);
                const double c_s1 = at(sy + 1, sx);
                const double c_w1 = at(sy, sx - 1);
                const double c_e1 = at(sy, sx + 1);
                const double c_n2 = at(sy - 2, sx);
                const double c_s2 = at(sy + 2, sx);
                const double c_w2 = at(sy, sx - 2);
                const double c_e2 = at(sy, sx + 2);
                const double c_nw = at(sy - 1, sx - 1);
                const double c_ne = at(sy - 1, sx + 1);
                const double c_sw = at(sy + 1, sx - 1);
                const double c_se = at(sy + 1, sx + 1);

                const double cross1 = c_n1 + c_s1 + c_w1 + c_e1;
                const double cross2 = c_n2 + c_s2 + c_w2 + c_e2;
                const double diag1 = c_nw + c_ne + c_sw + c_se;

                // G at R or B: (4*c00 + 2*cross1 - cross2) / 8
                const double g_at_rb = (4.0 * c00 + 2.0 * cross1 - cross2) * 0.125;
                // R/B at opposite B/R: (6*c00 + 2*diag1 - 1.5*cross2) / 8
                const double opp_at_rb = (6.0 * c00 + 2.0 * diag1 - 1.5 * cross2) * 0.125;
                // R at G in R-row (or B at G in B-row): horizontal chroma neighbors
                const double h_at_g = (5.0 * c00 + 4.0 * (c_w1 + c_e1) - (c_w2 + c_e2) - diag1 + 0.5 * (c_n2 + c_s2)) * 0.125;
                // R at G in B-row (or B at G in R-row): vertical chroma neighbors
                const double v_at_g = (5.0 * c00 + 4.0 * (c_n1 + c_s1) - (c_n2 + c_s2) - diag1 + 0.5 * (c_w2 + c_e2)) * 0.125;

                double r = 0.0, g = 0.0, b = 0.0;
                if (py == 0 && px == 0) {
                    r = c00;
                    g = g_at_rb;
                    b = opp_at_rb;
                } else if (py == 1 && px == 1) {
                    r = opp_at_rb;
                    g = g_at_rb;
                    b = c00;
                } else if (py == 0 && px == 1) {
                    r = h_at_g;
                    g = c00;
                    b = v_at_g;
                } else {
                    r = v_at_g;
                    g = c00;
                    b = h_at_g;
                }

                T* dst = rgb + (y * width + x) * 3;
                dst[0] = store_pixel_value<T>(r);
                dst[1] = store_pixel_value<T>(g);
                dst[2] = store_pixel_value<T>(b);
            }
        }
    });
    return true;
}

inline void srgb_unit_to_cielab(double r, double g, double b, double& L, double& a, double& bb) noexcept {
    const double lr = srgb_to_linear(std::clamp(r, 0.0, 1.0));
    const double lg = srgb_to_linear(std::clamp(g, 0.0, 1.0));
    const double lb = srgb_to_linear(std::clamp(b, 0.0, 1.0));

    // sRGB -> XYZ (D65/2) normalized by D65 white point (0.95047, 1.0, 1.08883)
    const double x = (0.4124564 * lr + 0.3575761 * lg + 0.1804375 * lb) / 0.95047;
    const double y = (0.2126729 * lr + 0.7151522 * lg + 0.0721750 * lb);
    const double z = (0.0193339 * lr + 0.1191920 * lg + 0.9503041 * lb) / 1.08883;

    auto f = [](double t) noexcept -> double {
        return (t > 0.008856) ? std::cbrt(t) : (7.787 * t + 16.0 / 116.0);
    };
    const double fx = f(x);
    const double fy = f(y);
    const double fz = f(z);
    L = 116.0 * fy - 16.0;
    a = 500.0 * (fx - fy);
    bb = 200.0 * (fy - fz);
}

inline double median9(std::array<double, 9>& vals) noexcept {
    std::nth_element(vals.begin(), vals.begin() + 4, vals.end());
    return vals[4];
}

template <typename T>
bool demosaic_ahd_impl(
    const T* bayer,
    T* rgb,
    std::size_t height,
    std::size_t width,
    BayerPattern pattern) {
    const std::size_t n = height * width;
    std::size_t ry = 0, rx = 0;
    pattern_red_origin(pattern, ry, rx);

    std::vector<double> raw(n);
    double max_sample = 1.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double v = static_cast<double>(bayer[i]);
        raw[i] = v;
        if (std::isfinite(v) && v > max_sample) max_sample = v;
    }

    double lab_scale = 1.0;
    if constexpr (std::is_same_v<T, std::uint8_t>) {
        lab_scale = 255.0;
    } else if constexpr (std::is_same_v<T, std::uint16_t>) {
        lab_scale = 65535.0;
    } else {
        lab_scale = max_sample;
    }
    const double inv_lab_scale = 1.0 / lab_scale;

    auto idx_at = [&](std::ptrdiff_t y, std::ptrdiff_t x) noexcept -> std::size_t {
        return reflect101(y, height) * width + reflect101(x, width);
    };

    // Step 1: Directional Green interpolation (Hamilton-Adams) for H and V.
    std::vector<double> gh(n), gv(n);
    for (std::size_t y = 0; y < height; ++y) {
        const std::size_t py = (y & 1u) ^ ry;
        const auto sy = static_cast<std::ptrdiff_t>(y);
        for (std::size_t x = 0; x < width; ++x) {
            const std::size_t px = (x & 1u) ^ rx;
            const auto sx = static_cast<std::ptrdiff_t>(x);
            const std::size_t p = y * width + x;
            if (py != px) {
                gh[p] = raw[p];
                gv[p] = raw[p];
            } else {
                const double c0 = raw[p];
                const double w1 = raw[idx_at(sy, sx - 1)];
                const double e1 = raw[idx_at(sy, sx + 1)];
                const double w2 = raw[idx_at(sy, sx - 2)];
                const double e2 = raw[idx_at(sy, sx + 2)];
                const double n1 = raw[idx_at(sy - 1, sx)];
                const double s1 = raw[idx_at(sy + 1, sx)];
                const double n2 = raw[idx_at(sy - 2, sx)];
                const double s2 = raw[idx_at(sy + 2, sx)];
                gh[p] = 0.5 * (w1 + e1) + 0.25 * (2.0 * c0 - w2 - e2);
                gv[p] = 0.5 * (n1 + s1) + 0.25 * (2.0 * c0 - n2 - s2);
            }
        }
    }

    // Step 2: Constant-hue R and B interpolation for H and V.
    std::vector<double> rh(n), bh(n), rv(n), bv(n);
    auto interp_rb = [&](const std::vector<double>& g_dir, std::vector<double>& r_out, std::vector<double>& b_out) {
        for (std::size_t y = 0; y < height; ++y) {
            const std::size_t py = (y & 1u) ^ ry;
            const auto sy = static_cast<std::ptrdiff_t>(y);
            for (std::size_t x = 0; x < width; ++x) {
                const std::size_t px = (x & 1u) ^ rx;
                const auto sx = static_cast<std::ptrdiff_t>(x);
                const std::size_t p = y * width + x;
                const double g0 = g_dir[p];
                if (py == 0 && px == 0) {
                    r_out[p] = raw[p];
                    const std::size_t p_nw = idx_at(sy - 1, sx - 1);
                    const std::size_t p_ne = idx_at(sy - 1, sx + 1);
                    const std::size_t p_sw = idx_at(sy + 1, sx - 1);
                    const std::size_t p_se = idx_at(sy + 1, sx + 1);
                    b_out[p] = g0 + 0.25 * ((raw[p_nw] - g_dir[p_nw]) + (raw[p_ne] - g_dir[p_ne]) +
                                            (raw[p_sw] - g_dir[p_sw]) + (raw[p_se] - g_dir[p_se]));
                } else if (py == 1 && px == 1) {
                    b_out[p] = raw[p];
                    const std::size_t p_nw = idx_at(sy - 1, sx - 1);
                    const std::size_t p_ne = idx_at(sy - 1, sx + 1);
                    const std::size_t p_sw = idx_at(sy + 1, sx - 1);
                    const std::size_t p_se = idx_at(sy + 1, sx + 1);
                    r_out[p] = g0 + 0.25 * ((raw[p_nw] - g_dir[p_nw]) + (raw[p_ne] - g_dir[p_ne]) +
                                            (raw[p_sw] - g_dir[p_sw]) + (raw[p_se] - g_dir[p_se]));
                } else {
                    const std::size_t p_w = idx_at(sy, sx - 1);
                    const std::size_t p_e = idx_at(sy, sx + 1);
                    const std::size_t p_n = idx_at(sy - 1, sx);
                    const std::size_t p_s = idx_at(sy + 1, sx);
                    const double h_val = g0 + 0.5 * ((raw[p_w] - g_dir[p_w]) + (raw[p_e] - g_dir[p_e]));
                    const double v_val = g0 + 0.5 * ((raw[p_n] - g_dir[p_n]) + (raw[p_s] - g_dir[p_s]));
                    if (py == 0 && px == 1) {
                        r_out[p] = h_val;
                        b_out[p] = v_val;
                    } else {
                        r_out[p] = v_val;
                        b_out[p] = h_val;
                    }
                }
            }
        }
    };
    interp_rb(gh, rh, bh);
    interp_rb(gv, rv, bv);

    // Step 3: CIELab homogeneity evaluation.
    std::vector<double> lh(n), ah(n), bh_lab(n);
    std::vector<double> lv(n), av(n), bv_lab(n);
    for (std::size_t i = 0; i < n; ++i) {
        srgb_unit_to_cielab(rh[i] * inv_lab_scale, gh[i] * inv_lab_scale, bh[i] * inv_lab_scale,
                            lh[i], ah[i], bh_lab[i]);
        srgb_unit_to_cielab(rv[i] * inv_lab_scale, gv[i] * inv_lab_scale, bv[i] * inv_lab_scale,
                            lv[i], av[i], bv_lab[i]);
    }

    std::vector<int> hom_h(n, 0), hom_v(n, 0);
    for (std::size_t y = 0; y < height; ++y) {
        const auto sy = static_cast<std::ptrdiff_t>(y);
        for (std::size_t x = 0; x < width; ++x) {
            const auto sx = static_cast<std::ptrdiff_t>(x);
            const std::size_t p = y * width + x;

            const std::size_t pw = idx_at(sy, sx - 1);
            const std::size_t pe = idx_at(sy, sx + 1);
            const std::size_t pn = idx_at(sy - 1, sx);
            const std::size_t ps = idx_at(sy + 1, sx);

            const double dl_h = std::max(std::abs(lh[p] - lh[pw]), std::abs(lh[p] - lh[pe]));
            const double dl_v = std::max(std::abs(lv[p] - lv[pn]), std::abs(lv[p] - lv[ps]));
            const double eps_l = std::min(dl_h, dl_v);

            auto dc2 = [](double a1, double b1, double a2, double b2) noexcept -> double {
                const double da = a1 - a2;
                const double db = b1 - b2;
                return da * da + db * db;
            };
            const double dc_h = std::max(dc2(ah[p], bh_lab[p], ah[pw], bh_lab[pw]),
                                         dc2(ah[p], bh_lab[p], ah[pe], bh_lab[pe]));
            const double dc_v = std::max(dc2(av[p], bv_lab[p], av[pn], bv_lab[pn]),
                                         dc2(av[p], bv_lab[p], av[ps], bv_lab[ps]));
            const double eps_c2 = std::min(dc_h, dc_v);

            int cnt_h = 0;
            int cnt_v = 0;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    const std::size_t q = idx_at(sy + dy, sx + dx);
                    if (std::abs(lh[p] - lh[q]) <= eps_l &&
                        dc2(ah[p], bh_lab[p], ah[q], bh_lab[q]) <= eps_c2) {
                        ++cnt_h;
                    }
                    if (std::abs(lv[p] - lv[q]) <= eps_l &&
                        dc2(av[p], bv_lab[p], av[q], bv_lab[q]) <= eps_c2) {
                        ++cnt_v;
                    }
                }
            }
            hom_h[p] = cnt_h;
            hom_v[p] = cnt_v;
        }
    }

    // 3x3 smoothing of homogeneity counts and directional candidate selection.
    std::vector<double> r_sel(n), g_sel(n), b_sel(n);
    for (std::size_t y = 0; y < height; ++y) {
        const auto sy = static_cast<std::ptrdiff_t>(y);
        for (std::size_t x = 0; x < width; ++x) {
            const auto sx = static_cast<std::ptrdiff_t>(x);
            const std::size_t p = y * width + x;
            int sum_h = 0;
            int sum_v = 0;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    const std::size_t q = idx_at(sy + dy, sx + dx);
                    sum_h += hom_h[q];
                    sum_v += hom_v[q];
                }
            }
            if (sum_h > sum_v) {
                r_sel[p] = rh[p];
                g_sel[p] = gh[p];
                b_sel[p] = bh[p];
            } else if (sum_v > sum_h) {
                r_sel[p] = rv[p];
                g_sel[p] = gv[p];
                b_sel[p] = bv[p];
            } else {
                r_sel[p] = 0.5 * (rh[p] + rv[p]);
                g_sel[p] = 0.5 * (gh[p] + gv[p]);
                b_sel[p] = 0.5 * (bh[p] + bv[p]);
            }
        }
    }

    // Step 4: Two iterations of 3x3 median filtering on color differences (R-G, B-G),
    // preserving exact sampled Bayer CFA pixels.
    std::vector<double> dr(n), db(n), dr_med(n), db_med(n);
    for (int iter = 0; iter < 2; ++iter) {
        for (std::size_t i = 0; i < n; ++i) {
            dr[i] = r_sel[i] - g_sel[i];
            db[i] = b_sel[i] - g_sel[i];
        }
        for (std::size_t y = 0; y < height; ++y) {
            const std::size_t py = (y & 1u) ^ ry;
            const auto sy = static_cast<std::ptrdiff_t>(y);
            for (std::size_t x = 0; x < width; ++x) {
                const std::size_t px = (x & 1u) ^ rx;
                const auto sx = static_cast<std::ptrdiff_t>(x);
                const std::size_t p = y * width + x;

                std::array<double, 9> wr{};
                std::array<double, 9> wb{};
                std::size_t k = 0;
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        const std::size_t q = idx_at(sy + dy, sx + dx);
                        wr[k] = dr[q];
                        wb[k] = db[q];
                        ++k;
                    }
                }
                const double mr = median9(wr);
                const double mb = median9(wb);
                dr_med[p] = mr;
                db_med[p] = mb;

                if (py == 0 && px == 0) {
                    r_sel[p] = raw[p];
                    g_sel[p] = raw[p] - mr;
                    b_sel[p] = g_sel[p] + mb;
                } else if (py == 1 && px == 1) {
                    b_sel[p] = raw[p];
                    g_sel[p] = raw[p] - mb;
                    r_sel[p] = g_sel[p] + mr;
                } else {
                    g_sel[p] = raw[p];
                    r_sel[p] = raw[p] + mr;
                    b_sel[p] = raw[p] + mb;
                }
            }
        }
    }

    for (std::size_t i = 0; i < n; ++i) {
        rgb[i * 3 + 0] = store_pixel_value<T>(r_sel[i]);
        rgb[i * 3 + 1] = store_pixel_value<T>(g_sel[i]);
        rgb[i * 3 + 2] = store_pixel_value<T>(b_sel[i]);
    }
    return true;
}

template <typename T>
bool demosaic_rcd_impl(
    const T* bayer,
    T* rgb,
    std::size_t height,
    std::size_t width,
    BayerPattern pattern) {
    const std::size_t n = height * width;
    std::size_t ry = 0, rx = 0;
    pattern_red_origin(pattern, ry, rx);

    std::vector<double> raw(n);
    double max_sample = 1.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double v = static_cast<double>(bayer[i]);
        raw[i] = v;
        if (std::isfinite(v) && v > max_sample) max_sample = v;
    }

    double scale = 1.0;
    if constexpr (std::is_same_v<T, std::uint8_t>) {
        scale = 255.0;
    } else if constexpr (std::is_same_v<T, std::uint16_t>) {
        scale = 65535.0;
    } else {
        scale = max_sample;
    }
    const double eps = 1e-7 * scale;
    const double eps2 = eps * eps;

    auto idx_at = [&](std::ptrdiff_t y, std::ptrdiff_t x) noexcept -> std::size_t {
        return reflect101(y, height) * width + reflect101(x, width);
    };

    // Step 1: Universal 3x3 Bayer low-pass filter and H/V directional gradient energy.
    std::vector<double> v_stat(n, 0.0), h_stat(n, 0.0);
    const int workers = detail::active_workers(n);
    detail::partition(height, workers, [&](std::size_t y0, std::size_t y1, std::size_t) {
        for (std::size_t y = y0; y < y1; ++y) {
            const auto sy = static_cast<std::ptrdiff_t>(y);
            for (std::size_t x = 0; x < width; ++x) {
                const auto sx = static_cast<std::ptrdiff_t>(x);
                const std::size_t p = y * width + x;

                const double c00 = raw[p];
                const double cn1 = raw[idx_at(sy - 1, sx)];
                const double cs1 = raw[idx_at(sy + 1, sx)];
                const double cn2 = raw[idx_at(sy - 2, sx)];
                const double cs2 = raw[idx_at(sy + 2, sx)];
                const double cn3 = raw[idx_at(sy - 3, sx)];
                const double cs3 = raw[idx_at(sy + 3, sx)];

                const double cw1 = raw[idx_at(sy, sx - 1)];
                const double ce1 = raw[idx_at(sy, sx + 1)];
                const double cw2 = raw[idx_at(sy, sx - 2)];
                const double ce2 = raw[idx_at(sy, sx + 2)];
                const double cw3 = raw[idx_at(sy, sx - 3)];
                const double ce3 = raw[idx_at(sy, sx + 3)];

                const double dv1 = cn1 - cs1;
                const double dv2 = cn2 - c00;
                const double dv3 = c00 - cs2;
                const double dv4 = cn3 - cn1;
                const double dv5 = cs3 - cs1;
                const double dv2nd = cn2 + cs2 - 2.0 * c00;

                const double dh1 = cw1 - ce1;
                const double dh2 = cw2 - c00;
                const double dh3 = c00 - ce2;
                const double dh4 = cw3 - cw1;
                const double dh5 = ce3 - ce1;
                const double dh2nd = cw2 + ce2 - 2.0 * c00;

                v_stat[p] = dv1 * dv1 + dv2 * dv2 + dv3 * dv3
                          + 0.5 * (dv4 * dv4 + dv5 * dv5) + 0.5 * dv2nd * dv2nd;
                h_stat[p] = dh1 * dh1 + dh2 * dh2 + dh3 * dh3
                          + 0.5 * (dh4 * dh4 + dh5 * dh5) + 0.5 * dh2nd * dh2nd;
            }
        }
    });

    auto smooth_3x3 = [&](const std::vector<double>& src, std::ptrdiff_t sy, std::ptrdiff_t sx) noexcept -> double {
        return (4.0 * src[idx_at(sy, sx)]
              + 2.0 * (src[idx_at(sy - 1, sx)] + src[idx_at(sy + 1, sx)]
                     + src[idx_at(sy, sx - 1)] + src[idx_at(sy, sx + 1)])
              + (src[idx_at(sy - 1, sx - 1)] + src[idx_at(sy - 1, sx + 1)]
               + src[idx_at(sy + 1, sx - 1)] + src[idx_at(sy + 1, sx + 1)])) * 0.0625;
    };

    std::vector<double> vh_disc(n, 0.5);
    detail::partition(height, workers, [&](std::size_t y0, std::size_t y1, std::size_t) {
        for (std::size_t y = y0; y < y1; ++y) {
            const auto sy = static_cast<std::ptrdiff_t>(y);
            for (std::size_t x = 0; x < width; ++x) {
                const auto sx = static_cast<std::ptrdiff_t>(x);
                const double vs = smooth_3x3(v_stat, sy, sx);
                const double hs = smooth_3x3(h_stat, sy, sx);
                vh_disc[y * width + x] = vs / (vs + hs + eps2);
            }
        }
    });

    // Step 2: Ratio-corrected directional Green interpolation at R and B sites.
    std::vector<double> g(n, 0.0);
    auto ratio_corr = [eps](double g_nbr, double c0, double c2) noexcept -> double {
        if (g_nbr < 0.0 || c0 < 0.0 || c2 < 0.0) {
            return 1.0;
        }
        const double denom = 0.5 * (c0 + c2);
        if (denom <= eps) {
            return (g_nbr <= eps) ? 0.0 : 1.0;
        }
        return std::clamp(g_nbr / denom, 0.0, 4.0);
    };

    detail::partition(height, workers, [&](std::size_t y0, std::size_t y1, std::size_t) {
        for (std::size_t y = y0; y < y1; ++y) {
            const std::size_t py = (y & 1u) ^ ry;
            const auto sy = static_cast<std::ptrdiff_t>(y);
            for (std::size_t x = 0; x < width; ++x) {
                const std::size_t px = (x & 1u) ^ rx;
                const auto sx = static_cast<std::ptrdiff_t>(x);
                const std::size_t p = y * width + x;

                if (py != px) {
                    g[p] = raw[p];
                    continue;
                }

                const double c00 = raw[p];
                const double cn1 = raw[idx_at(sy - 1, sx)];
                const double cs1 = raw[idx_at(sy + 1, sx)];
                const double cn2 = raw[idx_at(sy - 2, sx)];
                const double cs2 = raw[idx_at(sy + 2, sx)];
                const double cn3 = raw[idx_at(sy - 3, sx)];
                const double cs3 = raw[idx_at(sy + 3, sx)];

                const double cw1 = raw[idx_at(sy, sx - 1)];
                const double ce1 = raw[idx_at(sy, sx + 1)];
                const double cw2 = raw[idx_at(sy, sx - 2)];
                const double ce2 = raw[idx_at(sy, sx + 2)];
                const double cw3 = raw[idx_at(sy, sx - 3)];
                const double ce3 = raw[idx_at(sy, sx + 3)];

                const double n_grad = eps + std::abs(cn1 - cs1) + std::abs(c00 - cn2) + 0.5 * std::abs(cn1 - cn3);
                const double s_grad = eps + std::abs(cn1 - cs1) + std::abs(c00 - cs2) + 0.5 * std::abs(cs1 - cs3);
                const double gn = cn1 + 0.5 * ratio_corr(cn1, c00, cn2) * (c00 - cn2);
                const double gs = cs1 + 0.5 * ratio_corr(cs1, c00, cs2) * (c00 - cs2);
                const double g_v = (s_grad * gn + n_grad * gs) / (n_grad + s_grad);

                const double w_grad = eps + std::abs(cw1 - ce1) + std::abs(c00 - cw2) + 0.5 * std::abs(cw1 - cw3);
                const double e_grad = eps + std::abs(cw1 - ce1) + std::abs(c00 - ce2) + 0.5 * std::abs(ce1 - ce3);
                const double gw = cw1 + 0.5 * ratio_corr(cw1, c00, cw2) * (c00 - cw2);
                const double ge = ce1 + 0.5 * ratio_corr(ce1, c00, ce2) * (c00 - ce2);
                const double g_h = (e_grad * gw + w_grad * ge) / (w_grad + e_grad);

                const double vh = vh_disc[p];
                g[p] = vh * g_h + (1.0 - vh) * g_v;
            }
        }
    });

    // Step 3: Diagonal P/Q directional discrimination and R-at-B / B-at-R interpolation.
    std::vector<double> p_stat(n, 0.0), q_stat(n, 0.0);
    detail::partition(height, workers, [&](std::size_t y0, std::size_t y1, std::size_t) {
        for (std::size_t y = y0; y < y1; ++y) {
            const auto sy = static_cast<std::ptrdiff_t>(y);
            for (std::size_t x = 0; x < width; ++x) {
                const auto sx = static_cast<std::ptrdiff_t>(x);
                const std::size_t p = y * width + x;

                const std::size_t p_ne = idx_at(sy - 1, sx + 1);
                const std::size_t p_sw = idx_at(sy + 1, sx - 1);
                const std::size_t p_nw = idx_at(sy - 1, sx - 1);
                const std::size_t p_se = idx_at(sy + 1, sx + 1);

                const double dp1 = raw[p_ne] - raw[p_sw];
                const double dp2 = g[p_ne] - g[p_sw];
                const double dp3 = raw[idx_at(sy - 2, sx + 2)] - raw[p];
                const double dp4 = raw[p] - raw[idx_at(sy + 2, sx - 2)];
                p_stat[p] = dp1 * dp1 + dp2 * dp2 + 0.5 * (dp3 * dp3 + dp4 * dp4);

                const double dq1 = raw[p_nw] - raw[p_se];
                const double dq2 = g[p_nw] - g[p_se];
                const double dq3 = raw[idx_at(sy - 2, sx - 2)] - raw[p];
                const double dq4 = raw[p] - raw[idx_at(sy + 2, sx + 2)];
                q_stat[p] = dq1 * dq1 + dq2 * dq2 + 0.5 * (dq3 * dq3 + dq4 * dq4);
            }
        }
    });

    std::vector<double> r(n, 0.0), b(n, 0.0);
    detail::partition(height, workers, [&](std::size_t y0, std::size_t y1, std::size_t) {
        for (std::size_t y = y0; y < y1; ++y) {
            const std::size_t py = (y & 1u) ^ ry;
            const auto sy = static_cast<std::ptrdiff_t>(y);
            for (std::size_t x = 0; x < width; ++x) {
                const std::size_t px = (x & 1u) ^ rx;
                const auto sx = static_cast<std::ptrdiff_t>(x);
                const std::size_t p = y * width + x;

                if (py == px) {
                    const double ps = smooth_3x3(p_stat, sy, sx);
                    const double qs = smooth_3x3(q_stat, sy, sx);
                    const double pq = ps / (ps + qs + eps2);

                    const std::size_t p_ne = idx_at(sy - 1, sx + 1);
                    const std::size_t p_sw = idx_at(sy + 1, sx - 1);
                    const std::size_t p_nw = idx_at(sy - 1, sx - 1);
                    const std::size_t p_se = idx_at(sy + 1, sx + 1);

                    const double cd_ne = raw[p_ne] - g[p_ne];
                    const double cd_sw = raw[p_sw] - g[p_sw];
                    const double w_ne = 1.0 / (eps + std::abs(g[p] - g[p_ne]) + std::abs(raw[p_ne] - raw[idx_at(sy - 3, sx + 3)]));
                    const double w_sw = 1.0 / (eps + std::abs(g[p] - g[p_sw]) + std::abs(raw[p_sw] - raw[idx_at(sy + 3, sx - 3)]));
                    const double opp_p = g[p] + (w_ne * cd_ne + w_sw * cd_sw) / (w_ne + w_sw);

                    const double cd_nw = raw[p_nw] - g[p_nw];
                    const double cd_se = raw[p_se] - g[p_se];
                    const double w_nw = 1.0 / (eps + std::abs(g[p] - g[p_nw]) + std::abs(raw[p_nw] - raw[idx_at(sy - 3, sx - 3)]));
                    const double w_se = 1.0 / (eps + std::abs(g[p] - g[p_se]) + std::abs(raw[p_se] - raw[idx_at(sy + 3, sx + 3)]));
                    const double opp_q = g[p] + (w_nw * cd_nw + w_se * cd_se) / (w_nw + w_se);

                    const double opp = pq * opp_q + (1.0 - pq) * opp_p;
                    if (py == 0) {
                        r[p] = raw[p];
                        b[p] = opp;
                    } else {
                        b[p] = raw[p];
                        r[p] = opp;
                    }
                }
            }
        }
    });

    // Step 4: R and B at G sites using H/V directional blend and color-difference continuity.
    detail::partition(height, workers, [&](std::size_t y0, std::size_t y1, std::size_t) {
        for (std::size_t y = y0; y < y1; ++y) {
            const std::size_t py = (y & 1u) ^ ry;
            const auto sy = static_cast<std::ptrdiff_t>(y);
            for (std::size_t x = 0; x < width; ++x) {
                const std::size_t px = (x & 1u) ^ rx;
                const auto sx = static_cast<std::ptrdiff_t>(x);
                const std::size_t p = y * width + x;

                if (py != px) {
                    const std::size_t p_n = idx_at(sy - 1, sx);
                    const std::size_t p_s = idx_at(sy + 1, sx);
                    const std::size_t p_w = idx_at(sy, sx - 1);
                    const std::size_t p_e = idx_at(sy, sx + 1);

                    const double wn = 1.0 / (eps + std::abs(g[p] - g[p_n]));
                    const double ws = 1.0 / (eps + std::abs(g[p] - g[p_s]));
                    const double ww = 1.0 / (eps + std::abs(g[p] - g[p_w]));
                    const double we = 1.0 / (eps + std::abs(g[p] - g[p_e]));

                    const double dr_v = (wn * (r[p_n] - g[p_n]) + ws * (r[p_s] - g[p_s])) / (wn + ws);
                    const double dr_h = (ww * (r[p_w] - g[p_w]) + we * (r[p_e] - g[p_e])) / (ww + we);
                    const double db_v = (wn * (b[p_n] - g[p_n]) + ws * (b[p_s] - g[p_s])) / (wn + ws);
                    const double db_h = (ww * (b[p_w] - g[p_w]) + we * (b[p_e] - g[p_e])) / (ww + we);

                    const double vh = vh_disc[p];
                    r[p] = g[p] + vh * dr_h + (1.0 - vh) * dr_v;
                    b[p] = g[p] + vh * db_h + (1.0 - vh) * db_v;
                }
            }
        }
    });

    for (std::size_t i = 0; i < n; ++i) {
        rgb[i * 3 + 0] = store_pixel_value<T>(r[i]);
        rgb[i * 3 + 1] = store_pixel_value<T>(g[i]);
        rgb[i * 3 + 2] = store_pixel_value<T>(b[i]);
    }
    return true;
}

template <typename T>
bool demosaic_bayer_impl(
    const T* bayer,
    T* rgb,
    std::size_t height,
    std::size_t width,
    BayerPattern pattern,
    DemosaicMethod method) {
    if (height == 0 || width == 0) return true;
    if (!bayer || !rgb) return false;
    std::size_t pixels = 0;
    if (!detail::try_multiply(height, width, std::numeric_limits<std::size_t>::max() / 3, pixels)) {
        return false;
    }
    if (method == DemosaicMethod::malvar) {
        return demosaic_malvar_impl(bayer, rgb, height, width, pattern);
    }
    if (method == DemosaicMethod::rcd) {
        return demosaic_rcd_impl(bayer, rgb, height, width, pattern);
    }
    return demosaic_ahd_impl(bayer, rgb, height, width, pattern);
}

// =============================================================================
// 2-5. Bjorn Ottosson OKLab / OKLCh
// =============================================================================

inline void linear_rgb_to_oklab(double r, double g, double b, double& L, double& a, double& okb) noexcept {
    const double l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b;
    const double m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b;
    const double s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b;

    const double l_ = std::cbrt(l);
    const double m_ = std::cbrt(m);
    const double s_ = std::cbrt(s);

    L   = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_;
    a   = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_;
    okb = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_;
}

inline void oklab_to_linear_rgb(double L, double a, double okb, double& r, double& g, double& b) noexcept {
    // Full-precision inverses of Ottosson M2 and M1 for <1e-14 roundtrip accuracy.
    const double l_ = 0.9999999984505196 * L + 0.39633779217376774 * a + 0.2158037580607588 * okb;
    const double m_ = 1.0000000088817607 * L - 0.10556134232365633 * a - 0.0638541747717059 * okb;
    const double s_ = 1.0000000546724108 * L - 0.08948418209496574 * a - 1.2914855378640917 * okb;

    const double l = l_ * l_ * l_;
    const double m = m_ * m_ * m_;
    const double s = s_ * s_ * s_;

    r =  4.076741661347994  * l - 3.3077115904081933 * m + 0.23096992872942793 * s;
    g = -1.2684380040921763 * l + 2.6097574006633715 * m - 0.3413193963102196  * s;
    b = -0.004196086541837079 * l - 0.7034186144594495 * m + 1.7076147009309446 * s;
}

template <typename T>
bool rgb2oklab_impl(const T* rgb, T* oklab, std::size_t count) {
    if (count == 0) return true;
    if (!rgb || !oklab) return false;
    const int workers = detail::active_workers(count);
    detail::partition(count, workers, [&](std::size_t i0, std::size_t i1, std::size_t) {
        for (std::size_t i = i0; i < i1; ++i) {
            const double r = srgb_to_linear(static_cast<double>(rgb[i * 3 + 0]));
            const double g = srgb_to_linear(static_cast<double>(rgb[i * 3 + 1]));
            const double b = srgb_to_linear(static_cast<double>(rgb[i * 3 + 2]));
            double L = 0.0, a = 0.0, okb = 0.0;
            linear_rgb_to_oklab(r, g, b, L, a, okb);
            oklab[i * 3 + 0] = static_cast<T>(L);
            oklab[i * 3 + 1] = static_cast<T>(a);
            oklab[i * 3 + 2] = static_cast<T>(okb);
        }
    });
    return true;
}

template <typename T>
bool oklab2rgb_impl(const T* oklab, T* rgb, std::size_t count) {
    if (count == 0) return true;
    if (!oklab || !rgb) return false;
    const int workers = detail::active_workers(count);
    detail::partition(count, workers, [&](std::size_t i0, std::size_t i1, std::size_t) {
        for (std::size_t i = i0; i < i1; ++i) {
            double r = 0.0, g = 0.0, b = 0.0;
            oklab_to_linear_rgb(static_cast<double>(oklab[i * 3 + 0]),
                                static_cast<double>(oklab[i * 3 + 1]),
                                static_cast<double>(oklab[i * 3 + 2]),
                                r, g, b);
            rgb[i * 3 + 0] = static_cast<T>(linear_to_srgb(r));
            rgb[i * 3 + 1] = static_cast<T>(linear_to_srgb(g));
            rgb[i * 3 + 2] = static_cast<T>(linear_to_srgb(b));
        }
    });
    return true;
}

template <typename T>
bool rgb2oklch_impl(const T* rgb, T* oklch, std::size_t count) {
    if (count == 0) return true;
    if (!rgb || !oklch) return false;
    const int workers = detail::active_workers(count);
    detail::partition(count, workers, [&](std::size_t i0, std::size_t i1, std::size_t) {
        for (std::size_t i = i0; i < i1; ++i) {
            const double r = srgb_to_linear(static_cast<double>(rgb[i * 3 + 0]));
            const double g = srgb_to_linear(static_cast<double>(rgb[i * 3 + 1]));
            const double b = srgb_to_linear(static_cast<double>(rgb[i * 3 + 2]));
            double L = 0.0, a = 0.0, okb = 0.0;
            linear_rgb_to_oklab(r, g, b, L, a, okb);
            const double C = std::hypot(a, okb);
            double h = std::atan2(okb, a);
            if (h < 0.0) h += kTwoPi;
            if (h == 0.0) h = 0.0;
            oklch[i * 3 + 0] = static_cast<T>(L);
            oklch[i * 3 + 1] = static_cast<T>(C);
            oklch[i * 3 + 2] = static_cast<T>(h);
        }
    });
    return true;
}

template <typename T>
bool oklch2rgb_impl(const T* oklch, T* rgb, std::size_t count) {
    if (count == 0) return true;
    if (!oklch || !rgb) return false;
    const int workers = detail::active_workers(count);
    detail::partition(count, workers, [&](std::size_t i0, std::size_t i1, std::size_t) {
        for (std::size_t i = i0; i < i1; ++i) {
            const double L = static_cast<double>(oklch[i * 3 + 0]);
            const double C = static_cast<double>(oklch[i * 3 + 1]);
            const double h = static_cast<double>(oklch[i * 3 + 2]);
            const double a = C * std::cos(h);
            const double okb = C * std::sin(h);
            double r = 0.0, g = 0.0, b = 0.0;
            oklab_to_linear_rgb(L, a, okb, r, g, b);
            rgb[i * 3 + 0] = static_cast<T>(linear_to_srgb(r));
            rgb[i * 3 + 1] = static_cast<T>(linear_to_srgb(g));
            rgb[i * 3 + 2] = static_cast<T>(linear_to_srgb(b));
        }
    });
    return true;
}

// =============================================================================
// 6-7. Dolby ICtCp (BT.2100-2 + SMPTE ST 2084 PQ OETF/EOTF)
// =============================================================================

constexpr double kPqC1 = 3424.0 / 4096.0;
constexpr double kPqC2 = (2413.0 / 4096.0) * 32.0;
constexpr double kPqC3 = (2392.0 / 4096.0) * 32.0;
constexpr double kPqM1 = 2610.0 / 16384.0;
constexpr double kPqM2 = (2523.0 / 4096.0) * 128.0;

inline double pq_oetf(double y) noexcept {
    const double yc = (y <= 0.0) ? 0.0 : y;
    const double ym1 = std::pow(yc, kPqM1);
    return std::pow((kPqC1 + kPqC2 * ym1) / (1.0 + kPqC3 * ym1), kPqM2);
}

inline double pq_eotf(double e) noexcept {
    if (e <= 0.0) return 0.0;
    const double em2 = std::pow(e, 1.0 / kPqM2);
    const double num = std::max(em2 - kPqC1, 0.0);
    const double den = std::max(kPqC2 - kPqC3 * em2, 1e-12);
    return std::pow(num / den, 1.0 / kPqM1);
}

template <typename T>
bool rgb2ictcp_impl(const T* rgb, T* ictcp, std::size_t count, double peak_nits) {
    if (!std::isfinite(peak_nits) || peak_nits <= 0.0) return false;
    if (count == 0) return true;
    if (!rgb || !ictcp) return false;

    const double scale = peak_nits / 10000.0;
    const int workers = detail::active_workers(count);
    detail::partition(count, workers, [&](std::size_t i0, std::size_t i1, std::size_t) {
        for (std::size_t i = i0; i < i1; ++i) {
            const double r709 = srgb_to_linear(static_cast<double>(rgb[i * 3 + 0]));
            const double g709 = srgb_to_linear(static_cast<double>(rgb[i * 3 + 1]));
            const double b709 = srgb_to_linear(static_cast<double>(rgb[i * 3 + 2]));

            // ITU-R BT.2087: linear BT.709 -> linear BT.2020
            const double r2020 = 0.6274038959346988  * r709 + 0.3292830383778838  * g709 + 0.04331306568741722  * b709;
            const double g2020 = 0.06909728935823195 * r709 + 0.9195403950754587  * g709 + 0.011362315566309171 * b709;
            const double b2020 = 0.016391438875150224* r709 + 0.08801330787722578 * g709 + 0.895595253247624    * b709;

            // ITU-R BT.2100-2: linear BT.2020 -> LMS (scaled to 10000-nit PQ domain)
            const double l = ((1688.0 * r2020 + 2146.0 * g2020 +  262.0 * b2020) / 4096.0) * scale;
            const double m = (( 683.0 * r2020 + 2951.0 * g2020 +  462.0 * b2020) / 4096.0) * scale;
            const double s = ((  99.0 * r2020 +  309.0 * g2020 + 3688.0 * b2020) / 4096.0) * scale;

            const double lp = pq_oetf(l);
            const double mp = pq_oetf(m);
            const double sp = pq_oetf(s);

            const double I  = ( 2048.0 * lp +  2048.0 * mp                ) / 4096.0;
            const double Ct = ( 6610.0 * lp - 13613.0 * mp + 7003.0 * sp  ) / 4096.0;
            const double Cp = (17933.0 * lp - 17390.0 * mp -  543.0 * sp  ) / 4096.0;

            ictcp[i * 3 + 0] = static_cast<T>(I);
            ictcp[i * 3 + 1] = static_cast<T>(Ct);
            ictcp[i * 3 + 2] = static_cast<T>(Cp);
        }
    });
    return true;
}

template <typename T>
bool ictcp2rgb_impl(const T* ictcp, T* rgb, std::size_t count, double peak_nits) {
    if (!std::isfinite(peak_nits) || peak_nits <= 0.0) return false;
    if (count == 0) return true;
    if (!ictcp || !rgb) return false;

    const double inv_scale = 10000.0 / peak_nits;
    const int workers = detail::active_workers(count);
    detail::partition(count, workers, [&](std::size_t i0, std::size_t i1, std::size_t) {
        for (std::size_t i = i0; i < i1; ++i) {
            const double I  = static_cast<double>(ictcp[i * 3 + 0]);
            const double Ct = static_cast<double>(ictcp[i * 3 + 1]);
            const double Cp = static_cast<double>(ictcp[i * 3 + 2]);

            const double lp = I + 0.008609037037932761 * Ct + 0.11102962500302598 * Cp;
            const double mp = I - 0.008609037037932752 * Ct - 0.11102962500302593 * Cp;
            const double sp = I + 0.5600313357106791   * Ct - 0.3206271749873188  * Cp;

            const double l = pq_eotf(lp) * inv_scale;
            const double m = pq_eotf(mp) * inv_scale;
            const double s = pq_eotf(sp) * inv_scale;

            const double r2020 =  3.436606694333079    * l - 2.5064521186562705  * m + 0.06984542432319152 * s;
            const double g2020 = -0.7913295555989289   * l + 1.9836004517922912  * m - 0.19227089619336202 * s;
            const double b2020 = -0.025949899690592672 * l - 0.09891371471172646 * m + 1.1248636144023192  * s;

            const double r709 =  1.6604910021084347  * r2020 - 0.5876411387885497  * g2020 - 0.07284986331988487  * b2020;
            const double g709 = -0.1245504745215906  * r2020 + 1.13289989712596    * g2020 - 0.008349422604369472 * b2020;
            const double b709 = -0.018150763354905213* r2020 - 0.1005788980080074  * g2020 + 1.1187296613629125   * b2020;

            rgb[i * 3 + 0] = static_cast<T>(linear_to_srgb(r709));
            rgb[i * 3 + 1] = static_cast<T>(linear_to_srgb(g709));
            rgb[i * 3 + 2] = static_cast<T>(linear_to_srgb(b709));
        }
    });
    return true;
}

// =============================================================================
// 8. White Balance (Gray-World & Minkowski L^p Shades-of-Gray)
// =============================================================================

template <typename T>
bool white_balance_impl(
    const T* rgb,
    T* out,
    std::size_t count,
    WhiteBalanceMethod method,
    double p) {
    if (method == WhiteBalanceMethod::shades_of_gray && (!std::isfinite(p) || p <= 0.0)) {
        return false;
    }
    if (count == 0) return true;
    if (!rgb || !out) return false;

    std::array<double, 3> est{0.0, 0.0, 0.0};
    if (method == WhiteBalanceMethod::gray_world) {
        for (std::size_t i = 0; i < count; ++i) {
            est[0] += static_cast<double>(rgb[i * 3 + 0]);
            est[1] += static_cast<double>(rgb[i * 3 + 1]);
            est[2] += static_cast<double>(rgb[i * 3 + 2]);
        }
        const double inv_n = 1.0 / static_cast<double>(count);
        for (int c = 0; c < 3; ++c) est[c] *= inv_n;
    } else {
        std::array<double, 3> ch_max{0.0, 0.0, 0.0};
        for (std::size_t i = 0; i < count; ++i) {
            for (int c = 0; c < 3; ++c) {
                const double av = std::abs(static_cast<double>(rgb[i * 3 + c]));
                if (av > ch_max[c]) ch_max[c] = av;
            }
        }
        std::array<double, 3> sum_p{0.0, 0.0, 0.0};
        for (std::size_t i = 0; i < count; ++i) {
            for (int c = 0; c < 3; ++c) {
                if (ch_max[c] > 0.0) {
                    const double ratio = std::abs(static_cast<double>(rgb[i * 3 + c])) / ch_max[c];
                    sum_p[c] += std::pow(ratio, p);
                }
            }
        }
        const double inv_n = 1.0 / static_cast<double>(count);
        const double inv_p = 1.0 / p;
        for (int c = 0; c < 3; ++c) {
            est[c] = (ch_max[c] > 0.0) ? (ch_max[c] * std::pow(sum_p[c] * inv_n, inv_p)) : 0.0;
        }
    }

    const double mean_est = (est[0] + est[1] + est[2]) / 3.0;
    std::array<double, 3> gains{1.0, 1.0, 1.0};
    if (mean_est > 0.0) {
        for (int c = 0; c < 3; ++c) {
            if (est[c] > 1e-12 * mean_est) {
                gains[c] = mean_est / est[c];
            }
        }
    }

    const int workers = detail::active_workers(count);
    detail::partition(count, workers, [&](std::size_t i0, std::size_t i1, std::size_t) {
        for (std::size_t i = i0; i < i1; ++i) {
            out[i * 3 + 0] = store_pixel_value<T>(static_cast<double>(rgb[i * 3 + 0]) * gains[0]);
            out[i * 3 + 1] = store_pixel_value<T>(static_cast<double>(rgb[i * 3 + 1]) * gains[1]);
            out[i * 3 + 2] = store_pixel_value<T>(static_cast<double>(rgb[i * 3 + 2]) * gains[2]);
        }
    });
    return true;
}

// =============================================================================
// 9. Multi-Scale Retinex with Color Restoration (MSRCR)
// =============================================================================

template <typename T>
bool retinex_msrcr_impl(
    const T* rgb,
    T* out,
    std::size_t height,
    std::size_t width,
    std::span<const double> sigmas,
    double alpha,
    double beta,
    double gain,
    double offset) {
    if (sigmas.empty()) return false;
    if (!std::isfinite(alpha) || alpha <= 0.0 ||
        !std::isfinite(beta) || !std::isfinite(gain) || !std::isfinite(offset)) {
        return false;
    }
    for (double s : sigmas) {
        if (!std::isfinite(s) || s <= 0.0) return false;
    }
    if (height == 0 || width == 0) return true;
    if (!rgb || !out) return false;

    std::size_t pixels = 0;
    std::size_t total = 0;
    if (!detail::try_multiply(height, width, std::numeric_limits<std::size_t>::max() / 3, pixels)) {
        return false;
    }
    total = pixels * 3;

    // Canonical [0, 255] intensity scale for Jobson-Rahman-Woodell (alpha=125, beta=46).
    std::vector<double> img255(total);
    for (std::size_t i = 0; i < total; ++i) {
        const double v = static_cast<double>(rgb[i]);
        img255[i] = (std::isfinite(v) && v > 0.0) ? (v * 255.0) : 0.0;
    }

    std::vector<double> log1p_img(total);
    for (std::size_t i = 0; i < total; ++i) {
        log1p_img[i] = std::log1p(img255[i]);
    }

    std::vector<double> msr(total, 0.0);
    std::vector<double> blur(total);
    const std::array<std::size_t, 3> shape{height, width, 3};
    const double weight = 1.0 / static_cast<double>(sigmas.size());

    for (double sigma : sigmas) {
        const std::array<double, 3> axis_sigmas{sigma, sigma, 0.0};
        if (!gaussian_iir_into(
                img255.data(),
                blur.data(),
                PixelType::float64,
                PixelType::float64,
                shape,
                axis_sigmas,
                0,
                IirMethod::young_van_vliet)) {
            return false;
        }
        for (std::size_t i = 0; i < total; ++i) {
            const double b = std::max(blur[i], 0.0);
            msr[i] += weight * (log1p_img[i] - std::log1p(b));
        }
    }

    // Color Restoration Factor (CRF) + per-channel min/max canonical dynamic range stretch.
    std::vector<double> msrcr(total);
    std::array<double, 3> ch_min{
        std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::infinity()
    };
    std::array<double, 3> ch_max{
        -std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity()
    };

    for (std::size_t p = 0; p < pixels; ++p) {
        const double r = img255[p * 3 + 0];
        const double g = img255[p * 3 + 1];
        const double b = img255[p * 3 + 2];
        const double log_sum = std::log1p(r + g + b);
        for (int c = 0; c < 3; ++c) {
            const double ic = img255[p * 3 + static_cast<std::size_t>(c)];
            const double crf = beta * (std::log1p(alpha * ic) - log_sum);
            const double val = crf * msr[p * 3 + static_cast<std::size_t>(c)];
            msrcr[p * 3 + static_cast<std::size_t>(c)] = val;
            if (val < ch_min[c]) ch_min[c] = val;
            if (val > ch_max[c]) ch_max[c] = val;
        }
    }

    for (std::size_t p = 0; p < pixels; ++p) {
        for (int c = 0; c < 3; ++c) {
            const double lo = ch_min[c];
            const double hi = ch_max[c];
            const double span = hi - lo;
            const double raw_val = msrcr[p * 3 + static_cast<std::size_t>(c)];
            const double stretched = (span > 1e-12) ? ((raw_val - lo) / span) : 0.0;
            const double final_val = std::clamp(gain * stretched + offset, 0.0, 1.0);
            out[p * 3 + static_cast<std::size_t>(c)] = static_cast<T>(final_val);
        }
    }
    return true;
}

} // namespace

bool demosaic_bayer_into(
    const std::uint8_t* bayer, std::uint8_t* rgb, std::size_t height, std::size_t width,
    BayerPattern pattern, DemosaicMethod method) {
    return demosaic_bayer_impl(bayer, rgb, height, width, pattern, method);
}

bool demosaic_bayer_into(
    const std::uint16_t* bayer, std::uint16_t* rgb, std::size_t height, std::size_t width,
    BayerPattern pattern, DemosaicMethod method) {
    return demosaic_bayer_impl(bayer, rgb, height, width, pattern, method);
}

bool demosaic_bayer_into(
    const float* bayer, float* rgb, std::size_t height, std::size_t width,
    BayerPattern pattern, DemosaicMethod method) {
    return demosaic_bayer_impl(bayer, rgb, height, width, pattern, method);
}

bool demosaic_bayer_into(
    const double* bayer, double* rgb, std::size_t height, std::size_t width,
    BayerPattern pattern, DemosaicMethod method) {
    return demosaic_bayer_impl(bayer, rgb, height, width, pattern, method);
}

bool rgb2oklab_into(const float* rgb, float* oklab, std::size_t count) {
    return rgb2oklab_impl(rgb, oklab, count);
}
bool rgb2oklab_into(const double* rgb, double* oklab, std::size_t count) {
    return rgb2oklab_impl(rgb, oklab, count);
}

bool oklab2rgb_into(const float* oklab, float* rgb, std::size_t count) {
    return oklab2rgb_impl(oklab, rgb, count);
}
bool oklab2rgb_into(const double* oklab, double* rgb, std::size_t count) {
    return oklab2rgb_impl(oklab, rgb, count);
}

bool rgb2oklch_into(const float* rgb, float* oklch, std::size_t count) {
    return rgb2oklch_impl(rgb, oklch, count);
}
bool rgb2oklch_into(const double* rgb, double* oklch, std::size_t count) {
    return rgb2oklch_impl(rgb, oklch, count);
}

bool oklch2rgb_into(const float* oklch, float* rgb, std::size_t count) {
    return oklch2rgb_impl(oklch, rgb, count);
}
bool oklch2rgb_into(const double* oklch, double* rgb, std::size_t count) {
    return oklch2rgb_impl(oklch, rgb, count);
}

bool rgb2ictcp_into(const float* rgb, float* ictcp, std::size_t count, double peak_nits) {
    return rgb2ictcp_impl(rgb, ictcp, count, peak_nits);
}
bool rgb2ictcp_into(const double* rgb, double* ictcp, std::size_t count, double peak_nits) {
    return rgb2ictcp_impl(rgb, ictcp, count, peak_nits);
}

bool ictcp2rgb_into(const float* ictcp, float* rgb, std::size_t count, double peak_nits) {
    return ictcp2rgb_impl(ictcp, rgb, count, peak_nits);
}
bool ictcp2rgb_into(const double* ictcp, double* rgb, std::size_t count, double peak_nits) {
    return ictcp2rgb_impl(ictcp, rgb, count, peak_nits);
}

bool white_balance_into(
    const std::uint8_t* rgb, std::uint8_t* out, std::size_t count,
    WhiteBalanceMethod method, double p) {
    return white_balance_impl(rgb, out, count, method, p);
}

bool white_balance_into(
    const std::uint16_t* rgb, std::uint16_t* out, std::size_t count,
    WhiteBalanceMethod method, double p) {
    return white_balance_impl(rgb, out, count, method, p);
}

bool white_balance_into(
    const float* rgb, float* out, std::size_t count,
    WhiteBalanceMethod method, double p) {
    return white_balance_impl(rgb, out, count, method, p);
}

bool white_balance_into(
    const double* rgb, double* out, std::size_t count,
    WhiteBalanceMethod method, double p) {
    return white_balance_impl(rgb, out, count, method, p);
}

bool retinex_msrcr_into(
    const float* rgb, float* out, std::size_t height, std::size_t width,
    std::span<const double> sigmas, double alpha, double beta, double gain, double offset) {
    return retinex_msrcr_impl(rgb, out, height, width, sigmas, alpha, beta, gain, offset);
}

bool retinex_msrcr_into(
    const double* rgb, double* out, std::size_t height, std::size_t width,
    std::span<const double> sigmas, double alpha, double beta, double gain, double offset) {
    return retinex_msrcr_impl(rgb, out, height, width, sigmas, alpha, beta, gain, offset);
}

} // namespace slimcv
