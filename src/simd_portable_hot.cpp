#include "slimcv/simd_portable_hot.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
#define SLIMCV_PORTABLE_WASM128 1
#elif defined(SLIMCV_PIPELINE_NEON) || defined(__aarch64__) || defined(_M_ARM64)
#define SLIMCV_PORTABLE_NEON 1
#if defined(_MSC_VER) && !defined(__clang__)
#include <arm64_neon.h>
#else
#include <arm_neon.h>
#endif
#endif

namespace slimcv::simd_portable {
namespace {

constexpr int kFastRingDy[16] = {
    0, 1, 2, 3, 3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1};
constexpr int kFastRingDx[16] = {
    3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1, 0, 1, 2, 3};

inline std::size_t map_box_bound(std::ptrdiff_t idx, std::size_t n, bool reflect) noexcept {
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

inline int map_remap_bound(int idx, int len, bool reflect) noexcept {
    if (len <= 1) return 0;
    if (!reflect) {
        return std::clamp(idx, 0, len - 1);
    }
    const int period = 2 * len;
    int r = idx % period;
    if (r < 0) r += period;
    return r < len ? r : (period - 1 - r);
}

inline double extend_reflect_coord(double coord, int len) noexcept {
    if (len <= 1) return 0.0;
    const double len_d = static_cast<double>(len);
    if (coord >= 0.0 && coord <= len_d - 1.0) return coord;
    const double period = 2.0 * len_d;
    if (coord < 0.0) {
        if (coord < -period) {
            coord = std::fmod(coord, period);
            if (coord == 0.0) return 0.0;
        }
        if (coord < -len_d) {
            coord += period;
        } else {
            coord = (coord > -1e-15 ? 1e-15 : -coord) - 1.0;
        }
    } else {
        coord = std::fmod(coord, period);
        if (coord >= len_d) {
            coord = period - coord - 1.0;
        }
    }
    return coord;
}

inline float remap_scalar_one(const float* src, int sh, int sw,
                              float raw_y, float raw_x,
                              int border_mode, float cval) noexcept {
    if (!std::isfinite(raw_y) || !std::isfinite(raw_x)) {
        return cval;
    }
    if (border_mode == kBorderConstant) {
        if (raw_y < 0.0f || raw_y > static_cast<float>(sh - 1) ||
            raw_x < 0.0f || raw_x > static_cast<float>(sw - 1)) {
            return cval;
        }
        const float fy = std::floor(raw_y);
        const float fx = std::floor(raw_x);
        const float dy = raw_y - fy;
        const float dx = raw_x - fx;
        const float omy = 1.0f - dy;
        const float omx = 1.0f - dx;
        const int iy0 = std::clamp(static_cast<int>(fy), 0, sh - 1);
        const int ix0 = std::clamp(static_cast<int>(fx), 0, sw - 1);
        const int iy1 = std::min(iy0 + 1, sh - 1);
        const int ix1 = std::min(ix0 + 1, sw - 1);
        const float v00 = src[static_cast<std::size_t>(iy0) * static_cast<std::size_t>(sw) + static_cast<std::size_t>(ix0)];
        const float v01 = src[static_cast<std::size_t>(iy0) * static_cast<std::size_t>(sw) + static_cast<std::size_t>(ix1)];
        const float v10 = src[static_cast<std::size_t>(iy1) * static_cast<std::size_t>(sw) + static_cast<std::size_t>(ix0)];
        const float v11 = src[static_cast<std::size_t>(iy1) * static_cast<std::size_t>(sw) + static_cast<std::size_t>(ix1)];
        const float top = omx * v00 + dx * v01;
        const float bot = omx * v10 + dx * v11;
        return omy * top + dy * bot;
    }
    if (border_mode == kBorderNearest || border_mode == kBorderReflect) {
        const bool reflect = (border_mode == kBorderReflect);
        float cy = raw_y;
        float cx = raw_x;
        if (reflect) {
            cy = static_cast<float>(extend_reflect_coord(static_cast<double>(raw_y), sh));
            cx = static_cast<float>(extend_reflect_coord(static_cast<double>(raw_x), sw));
        } else {
            cy = (sh <= 1) ? 0.0f : std::clamp(raw_y, 0.0f, static_cast<float>(sh - 1));
            cx = (sw <= 1) ? 0.0f : std::clamp(raw_x, 0.0f, static_cast<float>(sw - 1));
        }
        const float fy = std::floor(cy);
        const float fx = std::floor(cx);
        const float dy = cy - fy;
        const float dx = cx - fx;
        const float omy = 1.0f - dy;
        const float omx = 1.0f - dx;
        const int iy = static_cast<int>(fy);
        const int ix = static_cast<int>(fx);
        const int my0 = map_remap_bound(iy, sh, reflect);
        const int my1 = map_remap_bound(iy + 1, sh, reflect);
        const int mx0 = map_remap_bound(ix, sw, reflect);
        const int mx1 = map_remap_bound(ix + 1, sw, reflect);
        const float v00 = src[static_cast<std::size_t>(my0) * static_cast<std::size_t>(sw) + static_cast<std::size_t>(mx0)];
        const float v01 = src[static_cast<std::size_t>(my0) * static_cast<std::size_t>(sw) + static_cast<std::size_t>(mx1)];
        const float v10 = src[static_cast<std::size_t>(my1) * static_cast<std::size_t>(sw) + static_cast<std::size_t>(mx0)];
        const float v11 = src[static_cast<std::size_t>(my1) * static_cast<std::size_t>(sw) + static_cast<std::size_t>(mx1)];
        const float top = omx * v00 + dx * v01;
        const float bot = omx * v10 + dx * v11;
        return omy * top + dy * bot;
    }
    return cval;
}

inline std::uint16_t fast9_arc_from_masks(std::uint16_t bright_mask, std::uint16_t dark_mask) noexcept {
    auto arc9 = [](std::uint16_t m) noexcept -> std::uint16_t {
        const std::uint32_t r = static_cast<std::uint32_t>(m) | (static_cast<std::uint32_t>(m) << 16);
        const std::uint32_t r2 = r & (r >> 1);
        const std::uint32_t r4 = r2 & (r2 >> 2);
        const std::uint32_t r8 = r4 & (r4 >> 4);
        return static_cast<std::uint16_t>((r8 & (r >> 8)) & 0xFFFFu);
    };
    return static_cast<std::uint16_t>(arc9(bright_mask) | arc9(dark_mask));
}

inline std::uint16_t sat_add_u16(std::uint16_t a, std::uint16_t b) noexcept {
    const std::uint32_t s = static_cast<std::uint32_t>(a) + static_cast<std::uint32_t>(b);
    return static_cast<std::uint16_t>(s > 65535u ? 65535u : s);
}

inline std::uint16_t sat_sub_u16(std::uint16_t a, std::uint16_t b) noexcept {
    return a > b ? static_cast<std::uint16_t>(a - b) : std::uint16_t{0};
}

inline void sgm_horiz_scalar_one(const std::uint16_t* cost, const std::uint16_t* prev,
                                 std::uint16_t* curr, std::size_t disp_count,
                                 std::size_t d, std::uint16_t m_prev,
                                 std::uint16_t p1, std::uint16_t p2_base) noexcept {
    const std::uint16_t c0 = prev[d];
    const std::uint16_t c_left = (d > 0) ? sat_add_u16(prev[d - 1], p1) : std::uint16_t{0xFFFFu};
    const std::uint16_t c_right = (d + 1 < disp_count) ? sat_add_u16(prev[d + 1], p1) : std::uint16_t{0xFFFFu};
    std::uint16_t m_step = std::min(c0, p2_base);
    m_step = std::min(m_step, c_left);
    m_step = std::min(m_step, c_right);
    const std::uint16_t diff = sat_sub_u16(m_step, m_prev);
    curr[d] = sat_add_u16(cost[d], diff);
}

inline float box_direct_at(const float* src, std::size_t w, std::size_t i,
                           int radius, bool reflect, float win_f) noexcept {
    const std::ptrdiff_t pi = static_cast<std::ptrdiff_t>(i);
    float acc = src[i];
    for (int k = 1; k <= radius; ++k) {
        const std::size_t lo = map_box_bound(pi - k, w, reflect);
        const std::size_t hi = map_box_bound(pi + k, w, reflect);
        acc += src[lo] + src[hi];
    }
    return acc / win_f;
}

}  // namespace

const char* simd_portable_backend_name() noexcept {
#if defined(SLIMCV_PORTABLE_WASM128)
    return "wasm_simd128";
#elif defined(SLIMCV_PORTABLE_NEON)
    return "arm64_neon";
#else
    return "scalar";
#endif
}

void rgb2gray_u8_row(const std::uint8_t* rgb, std::uint8_t* gray, std::size_t n) noexcept {
    if (!rgb || !gray || n == 0) return;
    std::size_t i = 0;

#if defined(SLIMCV_PORTABLE_WASM128)
    const v128_t wr = wasm_i16x8_splat(77);
    const v128_t wg = wasm_i16x8_splat(150);
    const v128_t wb = wasm_i16x8_splat(29);
    const v128_t bias = wasm_i16x8_splat(128);
    for (; i + 16 <= n; i += 16) {
        const v128_t c0 = wasm_v128_load(rgb + 3 * i);
        const v128_t c1 = wasm_v128_load(rgb + 3 * i + 16);
        const v128_t c2 = wasm_v128_load(rgb + 3 * i + 32);

        const v128_t r01 = wasm_i8x16_shuffle(
            c0, c1, 0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 0, 0, 0, 0, 0);
        const v128_t r = wasm_i8x16_shuffle(
            r01, c2, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 17, 20, 23, 26, 29);

        const v128_t g01 = wasm_i8x16_shuffle(
            c0, c1, 1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 0, 0, 0, 0, 0);
        const v128_t g = wasm_i8x16_shuffle(
            g01, c2, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 18, 21, 24, 27, 30);

        const v128_t b01 = wasm_i8x16_shuffle(
            c0, c1, 2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 0, 0, 0, 0, 0, 0);
        const v128_t b = wasm_i8x16_shuffle(
            b01, c2, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 19, 22, 25, 28, 31);

        const v128_t r_lo = wasm_u16x8_extend_low_u8x16(r);
        const v128_t g_lo = wasm_u16x8_extend_low_u8x16(g);
        const v128_t b_lo = wasm_u16x8_extend_low_u8x16(b);
        v128_t acc_lo = wasm_i16x8_add(
            wasm_i16x8_add(wasm_i16x8_mul(r_lo, wr), wasm_i16x8_mul(g_lo, wg)),
            wasm_i16x8_add(wasm_i16x8_mul(b_lo, wb), bias));
        acc_lo = wasm_u16x8_shr(acc_lo, 8);

        const v128_t r_hi = wasm_u16x8_extend_high_u8x16(r);
        const v128_t g_hi = wasm_u16x8_extend_high_u8x16(g);
        const v128_t b_hi = wasm_u16x8_extend_high_u8x16(b);
        v128_t acc_hi = wasm_i16x8_add(
            wasm_i16x8_add(wasm_i16x8_mul(r_hi, wr), wasm_i16x8_mul(g_hi, wg)),
            wasm_i16x8_add(wasm_i16x8_mul(b_hi, wb), bias));
        acc_hi = wasm_u16x8_shr(acc_hi, 8);

        wasm_v128_store(gray + i, wasm_u8x16_narrow_i16x8(acc_lo, acc_hi));
    }
#elif defined(SLIMCV_PORTABLE_NEON)
    const uint8x8_t wr = vdup_n_u8(77);
    const uint8x8_t wg = vdup_n_u8(150);
    const uint8x8_t wb = vdup_n_u8(29);
    for (; i + 16 <= n; i += 16) {
        const uint8x16x3_t px = vld3q_u8(rgb + 3 * i);
        uint16x8_t lo = vmull_u8(vget_low_u8(px.val[0]), wr);
        lo = vmlal_u8(lo, vget_low_u8(px.val[1]), wg);
        lo = vmlal_u8(lo, vget_low_u8(px.val[2]), wb);

        uint16x8_t hi = vmull_u8(vget_high_u8(px.val[0]), wr);
        hi = vmlal_u8(hi, vget_high_u8(px.val[1]), wg);
        hi = vmlal_u8(hi, vget_high_u8(px.val[2]), wb);

        const uint8x8_t out_lo = vrshrn_n_u16(lo, 8);
        const uint8x8_t out_hi = vrshrn_n_u16(hi, 8);
        vst1q_u8(gray + i, vcombine_u8(out_lo, out_hi));
    }
#endif

    for (; i < n; ++i) {
        const unsigned r = rgb[3 * i];
        const unsigned g = rgb[3 * i + 1];
        const unsigned b = rgb[3 * i + 2];
        gray[i] = static_cast<std::uint8_t>((77u * r + 150u * g + 29u * b + 128u) >> 8);
    }
}

void box_row_f32(const float* src, float* dst, std::size_t w, int radius, bool reflect) noexcept {
    if (!src || !dst || w == 0) return;
    if (radius <= 0) {
        if (src != dst) {
            std::memcpy(dst, src, w * sizeof(float));
        }
        return;
    }

    const std::size_t r = static_cast<std::size_t>(radius);
    const std::size_t win = 2u * r + 1u;
    const float win_f = static_cast<float>(win);

    if (radius > 32) {
        bool all_finite = true;
        for (std::size_t i = 0; i < w; ++i) {
            if (!std::isfinite(src[i])) {
                all_finite = false;
                break;
            }
        }
        if (all_finite) {
            const double inv_win = 1.0 / static_cast<double>(win);
            double sum = 0.0;
            for (std::ptrdiff_t k = -static_cast<std::ptrdiff_t>(r);
                 k <= static_cast<std::ptrdiff_t>(r); ++k) {
                sum += static_cast<double>(src[map_box_bound(k, w, reflect)]);
            }
            dst[0] = static_cast<float>(sum * inv_win);
            for (std::size_t i = 1; i < w; ++i) {
                const std::ptrdiff_t pi = static_cast<std::ptrdiff_t>(i);
                const std::size_t add_idx = map_box_bound(pi + static_cast<std::ptrdiff_t>(r), w, reflect);
                const std::size_t sub_idx = map_box_bound(pi - static_cast<std::ptrdiff_t>(r) - 1, w, reflect);
                sum += static_cast<double>(src[add_idx]) - static_cast<double>(src[sub_idx]);
                dst[i] = static_cast<float>(sum * inv_win);
            }
            return;
        }
    }

    const std::size_t left_end = std::min(w, r);
    std::size_t i = 0;
    for (; i < left_end; ++i) {
        dst[i] = box_direct_at(src, w, i, radius, reflect, win_f);
    }

    [[maybe_unused]] const std::size_t right_begin = (w > r) ? std::max(left_end, w - r) : w;

#if defined(SLIMCV_PORTABLE_WASM128)
    const v128_t v_win = wasm_f32x4_splat(win_f);
    for (; i + 4 <= right_begin; i += 4) {
        v128_t acc = wasm_v128_load(src + i);
        for (int k = 1; k <= radius; ++k) {
            const v128_t lo = wasm_v128_load(src + i - static_cast<std::size_t>(k));
            const v128_t hi = wasm_v128_load(src + i + static_cast<std::size_t>(k));
            acc = wasm_f32x4_add(acc, wasm_f32x4_add(lo, hi));
        }
        wasm_v128_store(dst + i, wasm_f32x4_div(acc, v_win));
    }
#elif defined(SLIMCV_PORTABLE_NEON)
    const float32x4_t v_win = vdupq_n_f32(win_f);
    for (; i + 4 <= right_begin; i += 4) {
        float32x4_t acc = vld1q_f32(src + i);
        for (int k = 1; k <= radius; ++k) {
            const float32x4_t lo = vld1q_f32(src + i - static_cast<std::size_t>(k));
            const float32x4_t hi = vld1q_f32(src + i + static_cast<std::size_t>(k));
            acc = vaddq_f32(acc, vaddq_f32(lo, hi));
        }
        vst1q_f32(dst + i, vdivq_f32(acc, v_win));
    }
#endif

    for (; i < w; ++i) {
        dst[i] = box_direct_at(src, w, i, radius, reflect, win_f);
    }
}

void remap_bilinear_f32_row(const float* src, int sh, int sw,
                            const float* map_y, const float* map_x,
                            float* dst, std::size_t n,
                            int border_mode, float cval) noexcept {
    if (!dst || n == 0) return;
    if (!src || !map_y || !map_x || sh <= 0 || sw <= 0) {
        std::fill_n(dst, n, cval);
        return;
    }

    std::size_t i = 0;

#if defined(SLIMCV_PORTABLE_WASM128)
    if (sh > 1 && sw > 1 &&
        (border_mode == kBorderNearest || border_mode == kBorderReflect || border_mode == kBorderConstant)) {
        const v128_t v_zero = wasm_f32x4_splat(0.0f);
        const v128_t v_one = wasm_f32x4_splat(1.0f);
        const v128_t v_ymax = wasm_f32x4_splat(static_cast<float>(sh - 1));
        const v128_t v_xmax = wasm_f32x4_splat(static_cast<float>(sw - 1));
        const std::size_t sw_sz = static_cast<std::size_t>(sw);
        for (; i + 4 <= n; i += 4) {
            const v128_t vcy = wasm_v128_load(map_y + i);
            const v128_t vcx = wasm_v128_load(map_x + i);
            const v128_t ok_y = wasm_v128_and(wasm_f32x4_ge(vcy, v_zero), wasm_f32x4_lt(vcy, v_ymax));
            const v128_t ok_x = wasm_v128_and(wasm_f32x4_ge(vcx, v_zero), wasm_f32x4_lt(vcx, v_xmax));
            if (wasm_i32x4_all_true(wasm_v128_and(ok_y, ok_x))) {
                const v128_t vfy = wasm_f32x4_floor(vcy);
                const v128_t vfx = wasm_f32x4_floor(vcx);
                const v128_t vdy = wasm_f32x4_sub(vcy, vfy);
                const v128_t vdx = wasm_f32x4_sub(vcx, vfx);
                const v128_t vomy = wasm_f32x4_sub(v_one, vdy);
                const v128_t vomx = wasm_f32x4_sub(v_one, vdx);
                const v128_t viy = wasm_i32x4_trunc_sat_f32x4(vfy);
                const v128_t vix = wasm_i32x4_trunc_sat_f32x4(vfx);

                const std::size_t p0 = static_cast<std::size_t>(wasm_i32x4_extract_lane(viy, 0)) * sw_sz +
                                       static_cast<std::size_t>(wasm_i32x4_extract_lane(vix, 0));
                const std::size_t p1 = static_cast<std::size_t>(wasm_i32x4_extract_lane(viy, 1)) * sw_sz +
                                       static_cast<std::size_t>(wasm_i32x4_extract_lane(vix, 1));
                const std::size_t p2 = static_cast<std::size_t>(wasm_i32x4_extract_lane(viy, 2)) * sw_sz +
                                       static_cast<std::size_t>(wasm_i32x4_extract_lane(vix, 2));
                const std::size_t p3 = static_cast<std::size_t>(wasm_i32x4_extract_lane(viy, 3)) * sw_sz +
                                       static_cast<std::size_t>(wasm_i32x4_extract_lane(vix, 3));

                const v128_t v00 = wasm_f32x4_make(src[p0], src[p1], src[p2], src[p3]);
                const v128_t v01 = wasm_f32x4_make(src[p0 + 1], src[p1 + 1], src[p2 + 1], src[p3 + 1]);
                const v128_t v10 = wasm_f32x4_make(src[p0 + sw_sz], src[p1 + sw_sz], src[p2 + sw_sz], src[p3 + sw_sz]);
                const v128_t v11 = wasm_f32x4_make(src[p0 + sw_sz + 1], src[p1 + sw_sz + 1],
                                                   src[p2 + sw_sz + 1], src[p3 + sw_sz + 1]);

                const v128_t top = wasm_f32x4_add(wasm_f32x4_mul(vomx, v00), wasm_f32x4_mul(vdx, v01));
                const v128_t bot = wasm_f32x4_add(wasm_f32x4_mul(vomx, v10), wasm_f32x4_mul(vdx, v11));
                const v128_t out = wasm_f32x4_add(wasm_f32x4_mul(vomy, top), wasm_f32x4_mul(vdy, bot));
                wasm_v128_store(dst + i, out);
            } else {
                for (std::size_t k = 0; k < 4; ++k) {
                    dst[i + k] = remap_scalar_one(src, sh, sw, map_y[i + k], map_x[i + k], border_mode, cval);
                }
            }
        }
    }
#elif defined(SLIMCV_PORTABLE_NEON)
    if (sh > 1 && sw > 1 &&
        (border_mode == kBorderNearest || border_mode == kBorderReflect || border_mode == kBorderConstant)) {
        const float32x4_t v_zero = vdupq_n_f32(0.0f);
        const float32x4_t v_one = vdupq_n_f32(1.0f);
        const float32x4_t v_ymax = vdupq_n_f32(static_cast<float>(sh - 1));
        const float32x4_t v_xmax = vdupq_n_f32(static_cast<float>(sw - 1));
        const std::size_t sw_sz = static_cast<std::size_t>(sw);
        for (; i + 4 <= n; i += 4) {
            const float32x4_t vcy = vld1q_f32(map_y + i);
            const float32x4_t vcx = vld1q_f32(map_x + i);
            const uint32x4_t ok_y = vandq_u32(vcgeq_f32(vcy, v_zero), vcltq_f32(vcy, v_ymax));
            const uint32x4_t ok_x = vandq_u32(vcgeq_f32(vcx, v_zero), vcltq_f32(vcx, v_xmax));
            if (vminvq_u32(vandq_u32(ok_y, ok_x)) == 0xFFFFFFFFu) {
                const float32x4_t vfy = vrndmq_f32(vcy);
                const float32x4_t vfx = vrndmq_f32(vcx);
                const float32x4_t vdy = vsubq_f32(vcy, vfy);
                const float32x4_t vdx = vsubq_f32(vcx, vfx);
                const float32x4_t vomy = vsubq_f32(v_one, vdy);
                const float32x4_t vomx = vsubq_f32(v_one, vdx);
                const int32x4_t viy = vcvtq_s32_f32(vfy);
                const int32x4_t vix = vcvtq_s32_f32(vfx);

                const std::size_t p0 = static_cast<std::size_t>(vgetq_lane_s32(viy, 0)) * sw_sz +
                                       static_cast<std::size_t>(vgetq_lane_s32(vix, 0));
                const std::size_t p1 = static_cast<std::size_t>(vgetq_lane_s32(viy, 1)) * sw_sz +
                                       static_cast<std::size_t>(vgetq_lane_s32(vix, 1));
                const std::size_t p2 = static_cast<std::size_t>(vgetq_lane_s32(viy, 2)) * sw_sz +
                                       static_cast<std::size_t>(vgetq_lane_s32(vix, 2));
                const std::size_t p3 = static_cast<std::size_t>(vgetq_lane_s32(viy, 3)) * sw_sz +
                                       static_cast<std::size_t>(vgetq_lane_s32(vix, 3));

                const float a00[4] = {src[p0], src[p1], src[p2], src[p3]};
                const float a01[4] = {src[p0 + 1], src[p1 + 1], src[p2 + 1], src[p3 + 1]};
                const float a10[4] = {src[p0 + sw_sz], src[p1 + sw_sz], src[p2 + sw_sz], src[p3 + sw_sz]};
                const float a11[4] = {src[p0 + sw_sz + 1], src[p1 + sw_sz + 1],
                                      src[p2 + sw_sz + 1], src[p3 + sw_sz + 1]};
                const float32x4_t v00 = vld1q_f32(a00);
                const float32x4_t v01 = vld1q_f32(a01);
                const float32x4_t v10 = vld1q_f32(a10);
                const float32x4_t v11 = vld1q_f32(a11);

                const float32x4_t top = vaddq_f32(vmulq_f32(vomx, v00), vmulq_f32(vdx, v01));
                const float32x4_t bot = vaddq_f32(vmulq_f32(vomx, v10), vmulq_f32(vdx, v11));
                const float32x4_t out = vaddq_f32(vmulq_f32(vomy, top), vmulq_f32(vdy, bot));
                vst1q_f32(dst + i, out);
            } else {
                for (std::size_t k = 0; k < 4; ++k) {
                    dst[i + k] = remap_scalar_one(src, sh, sw, map_y[i + k], map_x[i + k], border_mode, cval);
                }
            }
        }
    }
#endif

    for (; i < n; ++i) {
        dst[i] = remap_scalar_one(src, sh, sw, map_y[i], map_x[i], border_mode, cval);
    }
}

std::uint16_t fast9_u8_16(const std::uint8_t* p, std::size_t stride,
                          std::uint8_t center, int threshold) noexcept {
    if (!p || threshold >= 255) return 0;

    const std::ptrdiff_t s = static_cast<std::ptrdiff_t>(stride);
    auto tap = [&](int k) noexcept -> std::uint8_t {
        return p[static_cast<std::ptrdiff_t>(kFastRingDy[k]) * s + kFastRingDx[k]];
    };

#if defined(SLIMCV_PORTABLE_WASM128)
    const v128_t ring = wasm_u8x16_make(
        tap(0), tap(1), tap(2), tap(3), tap(4), tap(5), tap(6), tap(7),
        tap(8), tap(9), tap(10), tap(11), tap(12), tap(13), tap(14), tap(15));
    std::uint16_t bright_mask = 0;
    std::uint16_t dark_mask = 0;
    if (threshold >= 0) {
        const std::uint8_t hi_u8 = static_cast<std::uint8_t>(std::min(255, static_cast<int>(center) + threshold));
        const std::uint8_t lo_u8 = static_cast<std::uint8_t>(std::max(0, static_cast<int>(center) - threshold));
        const v128_t v_hi = wasm_u8x16_splat(hi_u8);
        const v128_t v_lo = wasm_u8x16_splat(lo_u8);
        bright_mask = static_cast<std::uint16_t>(wasm_i8x16_bitmask(wasm_u8x16_gt(ring, v_hi)));
        dark_mask = static_cast<std::uint16_t>(wasm_i8x16_bitmask(wasm_u8x16_lt(ring, v_lo)));
    } else {
        const std::int16_t hi_s16 = static_cast<std::int16_t>(std::clamp(static_cast<int>(center) + threshold, -32768, 32767));
        const std::int16_t lo_s16 = static_cast<std::int16_t>(std::clamp(static_cast<int>(center) - threshold, -32768, 32767));
        const v128_t v_hi = wasm_i16x8_splat(hi_s16);
        const v128_t v_lo = wasm_i16x8_splat(lo_s16);
        const v128_t r_lo = wasm_u16x8_extend_low_u8x16(ring);
        const v128_t r_hi = wasm_u16x8_extend_high_u8x16(ring);
        const v128_t b = wasm_i8x16_narrow_i16x8(wasm_i16x8_gt(r_lo, v_hi), wasm_i16x8_gt(r_hi, v_hi));
        const v128_t d = wasm_i8x16_narrow_i16x8(wasm_i16x8_lt(r_lo, v_lo), wasm_i16x8_lt(r_hi, v_lo));
        bright_mask = static_cast<std::uint16_t>(wasm_i8x16_bitmask(b));
        dark_mask = static_cast<std::uint16_t>(wasm_i8x16_bitmask(d));
    }
    return fast9_arc_from_masks(bright_mask, dark_mask);
#elif defined(SLIMCV_PORTABLE_NEON)
    const std::uint8_t ring_arr[16] = {
        tap(0), tap(1), tap(2), tap(3), tap(4), tap(5), tap(6), tap(7),
        tap(8), tap(9), tap(10), tap(11), tap(12), tap(13), tap(14), tap(15)
    };
    const uint8x16_t ring = vld1q_u8(ring_arr);
    static constexpr std::uint8_t kBitWeights[16] = {
        1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u,
        1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u
    };
    const uint8x16_t weights = vld1q_u8(kBitWeights);
    auto pack_mask = [&](uint8x16_t m) noexcept -> std::uint16_t {
        const uint8x16_t w = vandq_u8(m, weights);
        const uint8x16_t p1 = vpaddq_u8(w, w);
        const uint8x16_t p2 = vpaddq_u8(p1, p1);
        const uint8x16_t p3 = vpaddq_u8(p2, p2);
        return static_cast<std::uint16_t>(
            static_cast<std::uint16_t>(vgetq_lane_u8(p3, 0)) |
            (static_cast<std::uint16_t>(vgetq_lane_u8(p3, 1)) << 8));
    };

    std::uint16_t bright_mask = 0;
    std::uint16_t dark_mask = 0;
    if (threshold >= 0) {
        const std::uint8_t hi_u8 = static_cast<std::uint8_t>(std::min(255, static_cast<int>(center) + threshold));
        const std::uint8_t lo_u8 = static_cast<std::uint8_t>(std::max(0, static_cast<int>(center) - threshold));
        bright_mask = pack_mask(vcgtq_u8(ring, vdupq_n_u8(hi_u8)));
        dark_mask = pack_mask(vcltq_u8(ring, vdupq_n_u8(lo_u8)));
    } else {
        const int16x8_t v_hi = vdupq_n_s16(static_cast<std::int16_t>(
            std::clamp(static_cast<int>(center) + threshold, -32768, 32767)));
        const int16x8_t v_lo = vdupq_n_s16(static_cast<std::int16_t>(
            std::clamp(static_cast<int>(center) - threshold, -32768, 32767)));
        const int16x8_t r_lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(ring)));
        const int16x8_t r_hi = vreinterpretq_s16_u16(vmovl_high_u8(ring));
        const uint8x16_t b = vcombine_u8(vmovn_u16(vcgtq_s16(r_lo, v_hi)), vmovn_u16(vcgtq_s16(r_hi, v_hi)));
        const uint8x16_t d = vcombine_u8(vmovn_u16(vcltq_s16(r_lo, v_lo)), vmovn_u16(vcltq_s16(r_hi, v_lo)));
        bright_mask = pack_mask(b);
        dark_mask = pack_mask(d);
    }
    return fast9_arc_from_masks(bright_mask, dark_mask);
#else
    const int hi = static_cast<int>(center) + threshold;
    const int lo = static_cast<int>(center) - threshold;
    std::uint16_t bright_mask = 0;
    std::uint16_t dark_mask = 0;
    for (int k = 0; k < 16; ++k) {
        const int v = static_cast<int>(tap(k));
        if (v > hi) bright_mask |= static_cast<std::uint16_t>(1u << k);
        if (v < lo) dark_mask |= static_cast<std::uint16_t>(1u << k);
    }
    return fast9_arc_from_masks(bright_mask, dark_mask);
#endif
}

void sgm_horiz_u16_step(const std::uint16_t* cost, const std::uint16_t* prev,
                        std::uint16_t* curr, std::size_t disp_count,
                        std::uint16_t m_prev, std::uint16_t p1, std::uint16_t p2) noexcept {
    if (!cost || !prev || !curr || disp_count == 0) return;

    const std::uint16_t p2_base = sat_add_u16(m_prev, p2);
    sgm_horiz_scalar_one(cost, prev, curr, disp_count, 0, m_prev, p1, p2_base);
    std::size_t d = 1;

#if defined(SLIMCV_PORTABLE_WASM128)
    const v128_t v_p1 = wasm_i16x8_splat(static_cast<std::int16_t>(p1));
    const v128_t v_p2_base = wasm_i16x8_splat(static_cast<std::int16_t>(p2_base));
    const v128_t v_m_prev = wasm_i16x8_splat(static_cast<std::int16_t>(m_prev));
    for (; d + 8 < disp_count; d += 8) {
        const v128_t c0 = wasm_v128_load(prev + d);
        const v128_t c_left = wasm_u16x8_add_sat(wasm_v128_load(prev + d - 1), v_p1);
        const v128_t c_right = wasm_u16x8_add_sat(wasm_v128_load(prev + d + 1), v_p1);
        const v128_t m0 = wasm_u16x8_min(c0, v_p2_base);
        const v128_t m1 = wasm_u16x8_min(c_left, c_right);
        const v128_t m_step = wasm_u16x8_min(m0, m1);
        const v128_t diff = wasm_u16x8_sub_sat(m_step, v_m_prev);
        const v128_t val = wasm_u16x8_add_sat(wasm_v128_load(cost + d), diff);
        wasm_v128_store(curr + d, val);
    }
#elif defined(SLIMCV_PORTABLE_NEON)
    const uint16x8_t v_p1 = vdupq_n_u16(p1);
    const uint16x8_t v_p2_base = vdupq_n_u16(p2_base);
    const uint16x8_t v_m_prev = vdupq_n_u16(m_prev);
    for (; d + 8 < disp_count; d += 8) {
        const uint16x8_t c0 = vld1q_u16(prev + d);
        const uint16x8_t c_left = vqaddq_u16(vld1q_u16(prev + d - 1), v_p1);
        const uint16x8_t c_right = vqaddq_u16(vld1q_u16(prev + d + 1), v_p1);
        const uint16x8_t m0 = vminq_u16(c0, v_p2_base);
        const uint16x8_t m1 = vminq_u16(c_left, c_right);
        const uint16x8_t m_step = vminq_u16(m0, m1);
        const uint16x8_t diff = vqsubq_u16(m_step, v_m_prev);
        const uint16x8_t val = vqaddq_u16(vld1q_u16(cost + d), diff);
        vst1q_u16(curr + d, val);
    }
#endif

    for (; d < disp_count; ++d) {
        sgm_horiz_scalar_one(cost, prev, curr, disp_count, d, m_prev, p1, p2_base);
    }
}

void threshold_f32_to_u8(const float* src, std::uint8_t* dst,
                         std::size_t n, float thresh) noexcept {
    if (!src || !dst || n == 0) return;
    std::size_t i = 0;

#if defined(SLIMCV_PORTABLE_WASM128)
    const v128_t v_thresh = wasm_f32x4_splat(thresh);
    const v128_t v_one = wasm_i8x16_splat(1);
    for (; i + 16 <= n; i += 16) {
        const v128_t m0 = wasm_f32x4_gt(wasm_v128_load(src + i), v_thresh);
        const v128_t m1 = wasm_f32x4_gt(wasm_v128_load(src + i + 4), v_thresh);
        const v128_t m2 = wasm_f32x4_gt(wasm_v128_load(src + i + 8), v_thresh);
        const v128_t m3 = wasm_f32x4_gt(wasm_v128_load(src + i + 12), v_thresh);
        const v128_t n0 = wasm_i16x8_narrow_i32x4(m0, m1);
        const v128_t n1 = wasm_i16x8_narrow_i32x4(m2, m3);
        const v128_t b = wasm_v128_and(wasm_i8x16_narrow_i16x8(n0, n1), v_one);
        wasm_v128_store(dst + i, b);
    }
#elif defined(SLIMCV_PORTABLE_NEON)
    const float32x4_t v_thresh = vdupq_n_f32(thresh);
    const uint8x16_t v_one = vdupq_n_u8(1);
    for (; i + 16 <= n; i += 16) {
        const uint32x4_t m0 = vcgtq_f32(vld1q_f32(src + i), v_thresh);
        const uint32x4_t m1 = vcgtq_f32(vld1q_f32(src + i + 4), v_thresh);
        const uint32x4_t m2 = vcgtq_f32(vld1q_f32(src + i + 8), v_thresh);
        const uint32x4_t m3 = vcgtq_f32(vld1q_f32(src + i + 12), v_thresh);
        const uint16x8_t n0 = vcombine_u16(vmovn_u32(m0), vmovn_u32(m1));
        const uint16x8_t n1 = vcombine_u16(vmovn_u32(m2), vmovn_u32(m3));
        const uint8x16_t b = vandq_u8(vcombine_u8(vmovn_u16(n0), vmovn_u16(n1)), v_one);
        vst1q_u8(dst + i, b);
    }
#endif

    for (; i < n; ++i) {
        dst[i] = (src[i] > thresh) ? std::uint8_t{1} : std::uint8_t{0};
    }
}

}  // namespace slimcv::simd_portable
