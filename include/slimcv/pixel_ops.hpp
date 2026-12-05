#pragma once
#include "convert.hpp"
#include <cstddef>
#include <cstdint>

namespace slimcv {

// 1-D LUT mapping. Tables have 256 or 65536 entries, shared across channels
// or repeated consecutively for each channel.
void apply_lut_u8_into(const std::uint8_t* src, std::uint8_t* dst,
                       std::size_t pixels, std::size_t channels,
                       const std::uint8_t* lut, bool per_channel_lut = false);
void apply_lut_u16_into(const std::uint16_t* src, std::uint16_t* dst,
                        std::size_t pixels, std::size_t channels,
                        const std::uint16_t* lut, bool per_channel_lut = false);

// Tetrahedral RGB LUT with three or four output channels and each axis size >= 2.
// Table layout is [b][g][r][c], with float32 entries in [0, 1].
// Supports uint8 (scaled to [0, 255]), float32 and float64.
// Source and destination buffers must be disjoint when expanding to RGBA.
void apply_lut_3d_into(const void* src_rgb, void* dst, PixelType type,
                       std::size_t pixels, std::size_t out_channels,
                       std::size_t size_r, std::size_t size_g, std::size_t size_b,
                       const float* lut_table);

// Porter-Duff source-over compositing of straight RGBA pixels.
// Supports uint8, float32 and float64.
void alpha_composite_into(const void* dst_rgba, const void* src_rgba, void* out_rgba,
                          PixelType type, std::size_t pixels);

// Linear blend a * (1 - alpha) + b * alpha, with extrapolation allowed.
// Alpha 0 and 1 copy a and b respectively, including nonfinite values.
// Supports uint8, uint16, float32 and float64. Integer results are rounded and clamped.
void blend_into(const void* a, const void* b, void* out,
                PixelType type, std::size_t count, double alpha);

// Composite a * mask + b * (1 - mask) with one mask value per pixel.
// Images have one to four channels. Image and mask types can independently be
// uint8 (mask in [0, 255]), float32 or float64 (mask in [0, 1]).
void composite_mask_into(const void* a, const void* b, const void* mask, void* out,
                         PixelType image_type, PixelType mask_type,
                         std::size_t pixels, std::size_t channels);

enum class ChannelOp {
    add_sat, sub_sat, add_mod, sub_mod, absdiff,
    multiply, screen, overlay, soft_light, hard_light,
    darker, lighter, bit_and, bit_or, bit_xor
};

// Supports uint8, uint16, float32 and float64. Bitwise operations require integers.
// Scale and offset affect only add_sat and sub_sat: clamp((a +/- b) / scale + offset).
void channel_op_into(const void* a, const void* b, void* out,
                     PixelType type, std::size_t count, ChannelOp op,
                     double scale = 1.0, double offset = 0.0);

}  // namespace slimcv
