#include "slimcv/simd_portable_hot.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace slimcv::simd_portable;

void require(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error(msg);
    }
}

std::size_t ref_box_bound(std::ptrdiff_t idx, std::size_t n, bool reflect) {
    if (n <= 1) return 0;
    const auto sn = static_cast<std::ptrdiff_t>(n);
    if (!reflect) {
        return static_cast<std::size_t>(std::clamp(idx, std::ptrdiff_t{0}, sn - 1));
    }
    const std::ptrdiff_t period = 2 * sn;
    idx %= period;
    if (idx < 0) idx += period;
    return static_cast<std::size_t>(idx < sn ? idx : period - 1 - idx);
}

int ref_remap_bound(int idx, int len, bool reflect) {
    if (len <= 1) return 0;
    if (!reflect) return std::clamp(idx, 0, len - 1);
    const int period = 2 * len;
    int r = idx % period;
    if (r < 0) r += period;
    return r < len ? r : (period - 1 - r);
}

double ref_extend_reflect(double coord, int len) {
    if (len <= 1) return 0.0;
    const double len_d = static_cast<double>(len);
    if (coord >= 0.0 && coord <= len_d - 1.0) return coord;
    const double period = 2.0 * len_d;
    if (coord < 0.0) {
        if (coord < -period) {
            coord = std::fmod(coord, period);
            if (coord == 0.0) return 0.0;
        }
        if (coord < -len_d) coord += period;
        else coord = (coord > -1e-15 ? 1e-15 : -coord) - 1.0;
    } else {
        coord = std::fmod(coord, period);
        if (coord >= len_d) coord = period - coord - 1.0;
    }
    return coord;
}

float ref_remap_one(const float* src, int sh, int sw, float raw_y, float raw_x,
                    int border_mode, float cval) {
    if (!std::isfinite(raw_y) || !std::isfinite(raw_x)) return cval;
    if (border_mode == kBorderConstant) {
        if (raw_y < 0.0f || raw_y > static_cast<float>(sh - 1) ||
            raw_x < 0.0f || raw_x > static_cast<float>(sw - 1)) {
            return cval;
        }
        const double fy = std::floor(static_cast<double>(raw_y));
        const double fx = std::floor(static_cast<double>(raw_x));
        const double dy = static_cast<double>(raw_y) - fy;
        const double dx = static_cast<double>(raw_x) - fx;
        const int iy0 = std::clamp(static_cast<int>(fy), 0, sh - 1);
        const int ix0 = std::clamp(static_cast<int>(fx), 0, sw - 1);
        const int iy1 = std::min(iy0 + 1, sh - 1);
        const int ix1 = std::min(ix0 + 1, sw - 1);
        const double v00 = src[static_cast<std::size_t>(iy0) * sw + ix0];
        const double v01 = src[static_cast<std::size_t>(iy0) * sw + ix1];
        const double v10 = src[static_cast<std::size_t>(iy1) * sw + ix0];
        const double v11 = src[static_cast<std::size_t>(iy1) * sw + ix1];
        const double top = (1.0 - dx) * v00 + dx * v01;
        const double bot = (1.0 - dx) * v10 + dx * v11;
        return static_cast<float>((1.0 - dy) * top + dy * bot);
    }
    const bool reflect = (border_mode == kBorderReflect);
    const double cy = reflect
        ? ref_extend_reflect(static_cast<double>(raw_y), sh)
        : (sh <= 1 ? 0.0 : std::clamp(static_cast<double>(raw_y), 0.0, static_cast<double>(sh - 1)));
    const double cx = reflect
        ? ref_extend_reflect(static_cast<double>(raw_x), sw)
        : (sw <= 1 ? 0.0 : std::clamp(static_cast<double>(raw_x), 0.0, static_cast<double>(sw - 1)));
    const double fy = std::floor(cy);
    const double fx = std::floor(cx);
    const double dy = cy - fy;
    const double dx = cx - fx;
    const int iy = static_cast<int>(fy);
    const int ix = static_cast<int>(fx);
    const int my0 = ref_remap_bound(iy, sh, reflect);
    const int my1 = ref_remap_bound(iy + 1, sh, reflect);
    const int mx0 = ref_remap_bound(ix, sw, reflect);
    const int mx1 = ref_remap_bound(ix + 1, sw, reflect);
    const double v00 = src[static_cast<std::size_t>(my0) * sw + mx0];
    const double v01 = src[static_cast<std::size_t>(my0) * sw + mx1];
    const double v10 = src[static_cast<std::size_t>(my1) * sw + mx0];
    const double v11 = src[static_cast<std::size_t>(my1) * sw + mx1];
    const double top = (1.0 - dx) * v00 + dx * v01;
    const double bot = (1.0 - dx) * v10 + dx * v11;
    return static_cast<float>((1.0 - dy) * top + dy * bot);
}

std::uint16_t ref_fast9(const std::uint8_t* p, std::size_t stride,
                        std::uint8_t center, int threshold) {
    constexpr int dy[16] = {0, 1, 2, 3, 3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1};
    constexpr int dx[16] = {3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1, 0, 1, 2, 3};
    const int hi = static_cast<int>(center) + threshold;
    const int lo = static_cast<int>(center) - threshold;
    std::uint16_t out = 0;
    for (int start = 0; start < 16; ++start) {
        bool all_b = true;
        bool all_d = true;
        for (int j = 0; j < 9; ++j) {
            const int k = (start + j) & 15;
            const int v = static_cast<int>(p[static_cast<std::ptrdiff_t>(dy[k]) * static_cast<std::ptrdiff_t>(stride) + dx[k]]);
            if (!(v > hi)) all_b = false;
            if (!(v < lo)) all_d = false;
        }
        if (all_b || all_d) out |= static_cast<std::uint16_t>(1u << start);
    }
    return out;
}

constexpr std::array<std::size_t, 7> kLengths = {0, 1, 7, 16, 17, 129, 1024};

void test_rgb2gray() {
    for (std::size_t n : kLengths) {
        std::vector<std::uint8_t> rgb(n * 3);
        for (std::size_t i = 0; i < n; ++i) {
            rgb[3 * i + 0] = static_cast<std::uint8_t>((i * 73 + 11) & 0xFF);
            rgb[3 * i + 1] = static_cast<std::uint8_t>((i * 139 + 47) & 0xFF);
            rgb[3 * i + 2] = static_cast<std::uint8_t>((i * 211 + 97) & 0xFF);
        }
        std::vector<std::uint8_t> got(n, 0xA5);
        rgb2gray_u8_row(rgb.data(), got.data(), n);
        for (std::size_t i = 0; i < n; ++i) {
            const unsigned r = rgb[3 * i + 0];
            const unsigned g = rgb[3 * i + 1];
            const unsigned b = rgb[3 * i + 2];
            const std::uint8_t exp_fixed = static_cast<std::uint8_t>((77u * r + 150u * g + 29u * b + 128u) >> 8);
            if (got[i] != exp_fixed) {
                std::ostringstream oss;
                oss << "rgb2gray mismatch n=" << n << " i=" << i
                    << " got=" << int(got[i]) << " exp=" << int(exp_fixed);
                throw std::runtime_error(oss.str());
            }
            const double bt601 = 0.299 * r + 0.587 * g + 0.114 * b;
            require(std::abs(static_cast<double>(got[i]) - bt601) <= 1.0,
                    "rgb2gray deviated > 1 LSB from floating BT.601");
        }
    }
    // Neutral gray invariant: R=G=B=v => gray=v
    std::vector<std::uint8_t> neutral(256 * 3);
    std::vector<std::uint8_t> neutral_out(256);
    for (int v = 0; v < 256; ++v) {
        neutral[3 * v + 0] = static_cast<std::uint8_t>(v);
        neutral[3 * v + 1] = static_cast<std::uint8_t>(v);
        neutral[3 * v + 2] = static_cast<std::uint8_t>(v);
    }
    rgb2gray_u8_row(neutral.data(), neutral_out.data(), 256);
    for (int v = 0; v < 256; ++v) {
        require(neutral_out[v] == static_cast<std::uint8_t>(v), "rgb2gray neutral invariant failed");
    }
}

void test_box_row() {
    for (std::size_t n : kLengths) {
        std::vector<float> src(n);
        for (std::size_t i = 0; i < n; ++i) {
            src[i] = static_cast<float>(std::sin(0.13 * static_cast<double>(i)) * 50.0 + 25.0);
        }
        for (int radius : {0, 1, 3, 5, 40}) {
            for (bool reflect : {false, true}) {
                std::vector<float> got(n, -999.0f);
                box_row_f32(src.data(), got.data(), n, radius, reflect);
                const std::size_t win = 2u * static_cast<std::size_t>(radius) + 1u;
                for (std::size_t i = 0; i < n; ++i) {
                    double acc = 0.0;
                    for (int k = -radius; k <= radius; ++k) {
                        acc += static_cast<double>(src[ref_box_bound(static_cast<std::ptrdiff_t>(i) + k, n, reflect)]);
                    }
                    const float exp = static_cast<float>(acc / static_cast<double>(win));
                    if (std::abs(got[i] - exp) > 1e-4f) {
                        std::ostringstream oss;
                        oss << "box_row_f32 mismatch n=" << n << " r=" << radius
                            << " reflect=" << reflect << " i=" << i
                            << " got=" << got[i] << " exp=" << exp;
                        throw std::runtime_error(oss.str());
                    }
                }
            }
        }
    }
    // Non-finite containment check for radius > 32
    std::vector<float> nan_src(128, 1.0f);
    nan_src[10] = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> nan_dst(128, 0.0f);
    box_row_f32(nan_src.data(), nan_dst.data(), nan_src.size(), 35, false);
    require(std::isnan(nan_dst[10]), "box_row_f32 should keep NaN inside its window");
    require(std::abs(nan_dst[120] - 1.0f) < 1e-6f, "box_row_f32 should not leak NaN outside its window");
}

void test_remap_bilinear() {
    constexpr int sh = 19;
    constexpr int sw = 23;
    std::vector<float> src(sh * sw);
    for (int y = 0; y < sh; ++y) {
        for (int x = 0; x < sw; ++x) {
            src[static_cast<std::size_t>(y) * sw + x] =
                static_cast<float>(y) * 1.75f + static_cast<float>(x) * 0.625f - 4.0f;
        }
    }

    for (std::size_t n : kLengths) {
        std::vector<float> map_y(n);
        std::vector<float> map_x(n);
        for (std::size_t i = 0; i < n; ++i) {
            const float t = static_cast<float>(i);
            map_y[i] = std::fmod(t * 0.43f, static_cast<float>(sh + 6)) - 3.0f;
            map_x[i] = std::fmod(t * 0.61f, static_cast<float>(sw + 6)) - 3.0f;
        }
        if (n >= 7) {
            map_y[3] = std::numeric_limits<float>::quiet_NaN();
            map_x[5] = std::numeric_limits<float>::infinity();
            map_y[6] = static_cast<float>(sh - 1);
            map_x[6] = static_cast<float>(sw - 1);
        }
        for (int border : {kBorderNearest, kBorderReflect, kBorderConstant}) {
            std::vector<float> got(n, -999.0f);
            constexpr float cval = -12.5f;
            remap_bilinear_f32_row(src.data(), sh, sw, map_y.data(), map_x.data(),
                                   got.data(), n, border, cval);
            for (std::size_t i = 0; i < n; ++i) {
                const float exp = ref_remap_one(src.data(), sh, sw, map_y[i], map_x[i], border, cval);
                if (std::abs(got[i] - exp) > 1e-4f) {
                    std::ostringstream oss;
                    oss << "remap_bilinear mismatch n=" << n << " border=" << border
                        << " i=" << i << " got=" << got[i] << " exp=" << exp;
                    throw std::runtime_error(oss.str());
                }
            }
        }
    }
}

void test_fast9() {
    constexpr int dy[16] = {0, 1, 2, 3, 3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1};
    constexpr int dx[16] = {3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1, 0, 1, 2, 3};

    for (std::size_t stride : {std::size_t{7}, std::size_t{16}, std::size_t{17}, std::size_t{129}, std::size_t{1024}}) {
        const std::size_t rows = 11;
        std::vector<std::uint8_t> img(rows * stride, 100);
        const std::size_t cy = 5;
        const std::size_t cx = stride / 2;
        std::uint8_t* center_ptr = img.data() + cy * stride + cx;

        // Flat -> 0
        require(fast9_u8_16(center_ptr, stride, 100, 10) == 0, "flat patch must not trigger fast9");

        // Exact 9-arc bright and dark at every start offset 0..15
        for (int start = 0; start < 16; ++start) {
            std::fill(img.begin(), img.end(), std::uint8_t{100});
            for (int j = 0; j < 9; ++j) {
                const int k = (start + j) & 15;
                center_ptr[static_cast<std::ptrdiff_t>(dy[k]) * static_cast<std::ptrdiff_t>(stride) + dx[k]] = 130;
            }
            const std::uint16_t b_got = fast9_u8_16(center_ptr, stride, 100, 20);
            const std::uint16_t b_exp = ref_fast9(center_ptr, stride, 100, 20);
            require(b_got == b_exp && b_got == static_cast<std::uint16_t>(1u << start),
                    "fast9 bright 9-arc bitmask mismatch");

            std::fill(img.begin(), img.end(), std::uint8_t{100});
            for (int j = 0; j < 9; ++j) {
                const int k = (start + j) & 15;
                center_ptr[static_cast<std::ptrdiff_t>(dy[k]) * static_cast<std::ptrdiff_t>(stride) + dx[k]] = 70;
            }
            const std::uint16_t d_got = fast9_u8_16(center_ptr, stride, 100, 20);
            const std::uint16_t d_exp = ref_fast9(center_ptr, stride, 100, 20);
            require(d_got == d_exp && d_got == static_cast<std::uint16_t>(1u << start),
                    "fast9 dark 9-arc bitmask mismatch");
        }

        // 8-arc must NOT trigger
        std::fill(img.begin(), img.end(), std::uint8_t{100});
        for (int j = 0; j < 8; ++j) {
            center_ptr[static_cast<std::ptrdiff_t>(dy[j]) * static_cast<std::ptrdiff_t>(stride) + dx[j]] = 200;
        }
        require(fast9_u8_16(center_ptr, stride, 100, 20) == 0, "8-arc must not trigger fast9");

        // Random parity across thresholds including 0, 255, -1
        for (std::size_t iter = 0; iter < 64; ++iter) {
            for (std::size_t p = 0; p < img.size(); ++p) {
                img[p] = static_cast<std::uint8_t>((p * 37 + iter * 53) & 0xFF);
            }
            const std::uint8_t cval = *center_ptr;
            for (int thresh : {-1, 0, 10, 40, 255, 300}) {
                const std::uint16_t got = fast9_u8_16(center_ptr, stride, cval, thresh);
                const std::uint16_t exp = ref_fast9(center_ptr, stride, cval, thresh);
                require(got == exp, "fast9 random parity mismatch");
            }
        }
    }
}

void test_sgm_horiz() {
    auto sat_add = [](std::uint16_t a, std::uint16_t b) -> std::uint16_t {
        const std::uint32_t s = static_cast<std::uint32_t>(a) + b;
        return static_cast<std::uint16_t>(s > 65535u ? 65535u : s);
    };
    for (std::size_t d_count : kLengths) {
        std::vector<std::uint16_t> cost(d_count);
        std::vector<std::uint16_t> prev(d_count);
        std::uint16_t m_prev = 0xFFFFu;
        for (std::size_t d = 0; d < d_count; ++d) {
            cost[d] = static_cast<std::uint16_t>((d * 131 + 17) % 600);
            prev[d] = static_cast<std::uint16_t>(100 + ((d * 97 + 29) % 500));
            if (d == 5) prev[d] = 65500u; // test saturation
            if (prev[d] < m_prev) m_prev = prev[d];
        }
        if (d_count == 0) m_prev = 0;
        const std::uint16_t p1 = 45;
        const std::uint16_t p2 = 180;
        std::vector<std::uint16_t> got(d_count, 0xAAAAu);
        sgm_horiz_u16_step(cost.data(), prev.data(), got.data(), d_count, m_prev, p1, p2);
        const std::uint16_t p2_base = sat_add(m_prev, p2);
        for (std::size_t d = 0; d < d_count; ++d) {
            const std::uint16_t c0 = prev[d];
            const std::uint16_t cl = (d > 0) ? sat_add(prev[d - 1], p1) : 0xFFFFu;
            const std::uint16_t cr = (d + 1 < d_count) ? sat_add(prev[d + 1], p1) : 0xFFFFu;
            const std::uint16_t m_step = std::min({c0, p2_base, cl, cr});
            const std::uint16_t diff = m_step > m_prev ? static_cast<std::uint16_t>(m_step - m_prev) : 0;
            const std::uint16_t exp = sat_add(cost[d], diff);
            if (got[d] != exp) {
                std::ostringstream oss;
                oss << "sgm_horiz_u16_step mismatch d_count=" << d_count << " d=" << d
                    << " got=" << got[d] << " exp=" << exp;
                throw std::runtime_error(oss.str());
            }
        }
    }
}

void test_threshold_f32() {
    constexpr float thresh = 0.35f;
    for (std::size_t n : kLengths) {
        std::vector<float> src(n);
        for (std::size_t i = 0; i < n; ++i) {
            if (i % 19 == 0) src[i] = thresh; // exact tie -> 0
            else if (i % 23 == 0) src[i] = std::numeric_limits<float>::quiet_NaN();
            else if (i % 29 == 0) src[i] = std::numeric_limits<float>::infinity();
            else if (i % 31 == 0) src[i] = -std::numeric_limits<float>::infinity();
            else src[i] = std::sin(static_cast<float>(i) * 0.37f);
        }
        std::vector<std::uint8_t> got(n, 0xFF);
        threshold_f32_to_u8(src.data(), got.data(), n, thresh);
        for (std::size_t i = 0; i < n; ++i) {
            const std::uint8_t exp = (src[i] > thresh) ? 1u : 0u;
            if (got[i] != exp) {
                std::ostringstream oss;
                oss << "threshold_f32_to_u8 mismatch n=" << n << " i=" << i
                    << " got=" << int(got[i]) << " exp=" << int(exp);
                throw std::runtime_error(oss.str());
            }
        }
    }
}

}  // namespace

int main() {
    try {
        std::cout << "simd_portable backend: " << simd_portable_backend_name() << "\n";
        test_rgb2gray();
        test_box_row();
        test_remap_bilinear();
        test_fast9();
        test_sgm_horiz();
        test_threshold_f32();
        std::cout << "ALL 6 SIMD PORTABLE HOT KERNEL TESTS PASSED\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
