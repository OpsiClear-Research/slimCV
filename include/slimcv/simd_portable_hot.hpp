#pragma once

#include <cstddef>
#include <cstdint>

namespace slimcv::simd_portable {

/// Border extension modes for remap_bilinear_f32_row.
inline constexpr int kBorderNearest = 0;
inline constexpr int kBorderReflect = 1;
inline constexpr int kBorderConstant = 2;

/// Returns the active portable SIMD backend name:
/// "wasm_simd128", "arm64_neon", or "scalar".
const char* simd_portable_backend_name() noexcept;

/// 1. BT.601 RGB uint8 -> Gray uint8 row conversion.
/// Computes (77 * R + 150 * G + 29 * B + 128) >> 8 for n pixels.
/// rgb must point to at least 3 * n bytes; gray must point to at least n bytes.
void rgb2gray_u8_row(const std::uint8_t* rgb, std::uint8_t* gray, std::size_t n) noexcept;

/// 2. 1D separable box filter row on float32[w].
/// Computes the arithmetic mean over [i - radius, i + radius] (window 2*radius + 1).
/// If reflect is true, uses half-sample reflection; otherwise uses nearest clamp.
/// dst must not alias src when radius > 0.
void box_row_f32(const float* src, float* dst, std::size_t w, int radius, bool reflect) noexcept;

/// 3. 2D bilinear remap row on float32[sh * sw] at n coordinate pairs (map_y[i], map_x[i]).
/// border_mode: 0 = nearest, 1 = reflect (half-sample), 2 = constant (cval).
/// Non-finite coordinates output cval.
void remap_bilinear_f32_row(const float* src, int sh, int sw,
                            const float* map_y, const float* map_x,
                            float* dst, std::size_t n,
                            int border_mode, float cval) noexcept;

/// 4. Exact FAST-9 Bresenham circle bitmask around center pixel pointer p.
/// p must have at least a 3-pixel valid border in all directions under row stride.
/// Returns a 16-bit mask where bit k (0..15) is 1 iff the 9-tap contiguous arc
/// starting at circle tap k is all strictly > center + threshold OR strictly < center - threshold.
/// Returns nonzero iff p is an exact FAST-9 corner.
std::uint16_t fast9_u8_16(const std::uint8_t* p, std::size_t stride,
                          std::uint8_t center, int threshold) noexcept;

/// 5. One horizontal SGM dynamic programming step over disp_count disparities.
/// For each d in [0, disp_count):
///   c0      = prev[d]
///   c_left  = (d > 0) ? sat_add_u16(prev[d - 1], p1) : 0xFFFF
///   c_right = (d + 1 < disp_count) ? sat_add_u16(prev[d + 1], p1) : 0xFFFF
///   m_step  = min(c0, sat_add_u16(m_prev, p2), c_left, c_right)
///   curr[d] = sat_add_u16(cost[d], sat_sub_u16(m_step, m_prev))
/// curr must not alias prev.
void sgm_horiz_u16_step(const std::uint16_t* cost, const std::uint16_t* prev,
                        std::uint16_t* curr, std::size_t disp_count,
                        std::uint16_t m_prev, std::uint16_t p1, std::uint16_t p2) noexcept;

/// 6. Strict float32 -> uint8 binary threshold: dst[i] = (src[i] > thresh) ? 1 : 0.
void threshold_f32_to_u8(const float* src, std::uint8_t* dst,
                         std::size_t n, float thresh) noexcept;

}  // namespace slimcv::simd_portable
