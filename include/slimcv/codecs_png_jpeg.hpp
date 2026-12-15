#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace slimcv::io {

struct DecodedImage {
    std::size_t width = 0;
    std::size_t height = 0;
    std::size_t channels = 0;   // 1, 2, 3, or 4
    int bit_depth = 8;          // 8 or 16
    std::vector<std::uint8_t> data; // Native endian u8/u16 pixels in row-major HxWxC order
};

// IEEE 802.3 CRC-32 and RFC 1950 Adler-32 checksums (reusable across IO codecs).
std::uint32_t crc32(std::span<const std::uint8_t> data, std::uint32_t seed = 0) noexcept;
std::uint32_t adler32(std::span<const std::uint8_t> data, std::uint32_t seed = 1) noexcept;

// RFC 1950 / 1951 zlib compress & decompress (pure C++20, zero external dependencies).
// compression_level: 0 (stored) .. 9 (max), or -1 for default (6).
std::vector<std::uint8_t> zlib_compress(
    std::span<const std::uint8_t> raw,
    int compression_level = 6);

// Decompress a zlib stream. If exact_output_bytes > 0, enforces exact decoded byte count.
std::vector<std::uint8_t> zlib_decompress(
    std::span<const std::uint8_t> compressed,
    std::size_t max_output_bytes = (512u << 20),
    std::size_t exact_output_bytes = 0);

// Decode a PNG file buffer (8-bit/16-bit, Gray/GA/RGB/RGBA/Palette+tRNS, non-interlaced/Adam7).
DecodedImage decode_png_bytes(std::span<const std::uint8_t> bytes);

// Encode native-endian uint8 or uint16 image pixels into a PNG file buffer.
// channels must be 1, 2, 3, or 4; bit_depth must be 8 or 16; compression_level in [0, 9] (or -1).
std::vector<std::uint8_t> encode_png_bytes(
    const void* data,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    int bit_depth,
    int compression_level = 6);

// Decode a baseline (SOF0) or progressive (SOF2) 8-bit JPEG buffer into 1ch Gray or 3ch RGB.
DecodedImage decode_jpeg_bytes(std::span<const std::uint8_t> bytes);

// Encode uint8 1ch Gray or 3ch RGB image pixels into a baseline JPEG buffer.
// quality in [1, 100]; subsampling in {"420", "444"}.
std::vector<std::uint8_t> encode_jpeg_bytes(
    const std::uint8_t* data,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    int quality = 90,
    const std::string& subsampling = "420");

} // namespace slimcv::io
