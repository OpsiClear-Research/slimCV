#pragma once

#include "slimcv/convert.hpp"

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace slimcv::io {

enum class TiffCompression : std::uint16_t {
    none = 1,
    lzw = 5,
    packbits = 32773,
};

enum class ExrPixelType : std::uint32_t {
    uint32 = 0,
    half = 1,
    float32 = 2,
};

enum class ExrCompression : std::uint8_t {
    none = 0,
    rle = 1,
};

struct DecodedTiff {
    std::size_t depth = 1;
    std::size_t height = 0;
    std::size_t width = 0;
    std::size_t channels = 1;
    bool is_stack = false;
    PixelType dtype = PixelType::uint8;
    std::vector<std::uint8_t> data;
};

struct DecodedHdr {
    std::size_t height = 0;
    std::size_t width = 0;
    std::vector<float> data;
};

struct DecodedExr {
    std::size_t height = 0;
    std::size_t width = 0;
    std::size_t channels = 0;
    std::vector<float> data;
};

TiffCompression parse_tiff_compression(std::string_view name);
ExrPixelType parse_exr_pixel_type(std::string_view name);
ExrCompression parse_exr_compression(std::string_view name);

// Classic TIFF (II little-endian & MM big-endian; single-page and multi-page stacks;
// uint8, uint16, int16, float32, float64; None / LZW / PackBits compression).
DecodedTiff decode_tiff(const std::uint8_t* bytes, std::size_t size);
std::vector<std::uint8_t> encode_tiff(
    const void* pixels,
    PixelType dtype,
    std::size_t depth,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    TiffCompression compression = TiffCompression::none);

// Radiance RGBE (.hdr) linear HDR RGB float32 codec.
DecodedHdr decode_hdr(const std::uint8_t* bytes, std::size_t size);
std::vector<std::uint8_t> encode_hdr(
    const void* pixels,
    PixelType dtype,
    std::size_t height,
    std::size_t width);

// OpenEXR scanline single-part (.exr) codec (HALF / FLOAT; NONE / RLE).
DecodedExr decode_exr(const std::uint8_t* bytes, std::size_t size);
std::vector<std::uint8_t> encode_exr(
    const void* pixels,
    PixelType dtype,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    ExrPixelType pixel_type = ExrPixelType::half,
    ExrCompression compression = ExrCompression::rle);

// IEEE 754 binary16 <-> binary32 conversion helpers.
std::uint16_t float32_to_float16(float value) noexcept;
float float16_to_float32(std::uint16_t bits) noexcept;

} // namespace slimcv::io
