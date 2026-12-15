#include "slimcv/codecs_tiff_hdr.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const char* expr, int line) {
    if (!cond) {
        throw std::runtime_error("line " + std::to_string(line) + ": " + expr);
    }
}

#define CHECK(...) require((__VA_ARGS__), #__VA_ARGS__, __LINE__)

template <typename Fn>
void expect_invalid(Fn&& fn, int line) {
    bool threw = false;
    try {
        fn();
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    if (!threw) {
        throw std::runtime_error("line " + std::to_string(line) + ": expected std::invalid_argument");
    }
}

#define EXPECT_INVALID(...) expect_invalid([&]() { __VA_ARGS__; }, __LINE__)

void append_be16(std::vector<std::uint8_t>& out, std::uint16_t v) {
    out.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFu));
    out.push_back(static_cast<std::uint8_t>(v & 0xFFu));
}

void append_be32(std::vector<std::uint8_t>& out, std::uint32_t v) {
    out.push_back(static_cast<std::uint8_t>((v >> 24) & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((v >> 16) & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFu));
    out.push_back(static_cast<std::uint8_t>(v & 0xFFu));
}

std::vector<std::uint8_t> build_big_endian_multipage_f32_tiff(
    std::size_t depth,
    std::size_t height,
    std::size_t width,
    const float* data) {
    std::vector<std::uint8_t> buf;
    // MM header + magic 42 + first IFD offset
    buf.push_back('M');
    buf.push_back('M');
    append_be16(buf, 42);
    append_be32(buf, 0);

    std::size_t prev_next_patch = 4;
    const std::size_t page_floats = height * width;
    const std::size_t page_bytes = page_floats * 4;

    for (std::size_t z = 0; z < depth; ++z) {
        const std::uint32_t strip_off = static_cast<std::uint32_t>(buf.size());
        for (std::size_t i = 0; i < page_floats; ++i) {
            std::uint32_t u = 0;
            std::memcpy(&u, &data[z * page_floats + i], sizeof(u));
            append_be32(buf, u);
        }
        const std::uint32_t ifd_off = static_cast<std::uint32_t>(buf.size());
        buf[prev_next_patch + 0] = static_cast<std::uint8_t>((ifd_off >> 24) & 0xFFu);
        buf[prev_next_patch + 1] = static_cast<std::uint8_t>((ifd_off >> 16) & 0xFFu);
        buf[prev_next_patch + 2] = static_cast<std::uint8_t>((ifd_off >> 8) & 0xFFu);
        buf[prev_next_patch + 3] = static_cast<std::uint8_t>(ifd_off & 0xFFu);

        auto write_short = [&](std::uint16_t tag, std::uint16_t val) {
            append_be16(buf, tag);
            append_be16(buf, 3);
            append_be32(buf, 1);
            append_be16(buf, val); // inline SHORT in first 2 bytes of 4-byte field!
            append_be16(buf, 0);
        };
        auto write_long = [&](std::uint16_t tag, std::uint32_t val) {
            append_be16(buf, tag);
            append_be16(buf, 4);
            append_be32(buf, 1);
            append_be32(buf, val);
        };

        append_be16(buf, 10);
        write_long(256, static_cast<std::uint32_t>(width));
        write_long(257, static_cast<std::uint32_t>(height));
        write_short(258, 32); // BitsPerSample
        write_short(259, 1);  // Compression = None
        write_short(262, 1);  // BlackIsZero
        write_long(273, strip_off);
        write_short(277, 1);  // SamplesPerPixel
        write_long(278, static_cast<std::uint32_t>(height));
        write_long(279, static_cast<std::uint32_t>(page_bytes));
        write_short(339, 3);  // SampleFormat = IEEE float

        prev_next_patch = buf.size();
        append_be32(buf, 0);
    }
    return buf;
}

void test_tiff_all_dtypes_and_compressions() {
    using namespace slimcv::io;
    const TiffCompression comps[] = {
        TiffCompression::none,
        TiffCompression::lzw,
        TiffCompression::packbits,
    };

    const std::size_t H = 19;
    const std::size_t W = 23;
    const std::size_t C = 3;

    // uint8 RGB
    std::vector<std::uint8_t> u8(H * W * C);
    for (std::size_t i = 0; i < u8.size(); ++i) {
        u8[i] = static_cast<std::uint8_t>((i * 37 + (i / 17) * 5) % 256);
    }
    for (auto comp : comps) {
        auto enc = encode_tiff(u8.data(), slimcv::PixelType::uint8, 1, H, W, C, comp);
        auto dec = decode_tiff(enc.data(), enc.size());
        CHECK(!dec.is_stack);
        CHECK(dec.depth == 1 && dec.height == H && dec.width == W && dec.channels == C);
        CHECK(dec.dtype == slimcv::PixelType::uint8);
        CHECK(dec.data == u8);
    }

    // uint16 Gray
    std::vector<std::uint16_t> u16(H * W);
    for (std::size_t i = 0; i < u16.size(); ++i) {
        u16[i] = static_cast<std::uint16_t>((i * 257) % 65535);
    }
    for (auto comp : comps) {
        auto enc = encode_tiff(u16.data(), slimcv::PixelType::uint16, 1, H, W, 1, comp);
        auto dec = decode_tiff(enc.data(), enc.size());
        CHECK(dec.dtype == slimcv::PixelType::uint16);
        CHECK(dec.data.size() == u16.size() * 2);
        CHECK(std::memcmp(dec.data.data(), u16.data(), dec.data.size()) == 0);
    }

    // int16 Gray (negative and positive)
    std::vector<std::int16_t> i16(H * W);
    for (std::size_t i = 0; i < i16.size(); ++i) {
        i16[i] = static_cast<std::int16_t>(static_cast<int>((i * 193) % 60000) - 30000);
    }
    for (auto comp : comps) {
        auto enc = encode_tiff(i16.data(), slimcv::PixelType::int16, 1, H, W, 1, comp);
        auto dec = decode_tiff(enc.data(), enc.size());
        CHECK(dec.dtype == slimcv::PixelType::int16);
        CHECK(std::memcmp(dec.data.data(), i16.data(), dec.data.size()) == 0);
    }

    // float32 RGBA
    std::vector<float> f32(H * W * 4);
    for (std::size_t i = 0; i < f32.size(); ++i) {
        f32[i] = static_cast<float>(std::sin(static_cast<double>(i) * 0.17) * 100.5);
    }
    for (auto comp : comps) {
        auto enc = encode_tiff(f32.data(), slimcv::PixelType::float32, 1, H, W, 4, comp);
        auto dec = decode_tiff(enc.data(), enc.size());
        CHECK(dec.dtype == slimcv::PixelType::float32 && dec.channels == 4);
        CHECK(std::memcmp(dec.data.data(), f32.data(), dec.data.size()) == 0);
    }

    // float64 Gray
    std::vector<double> f64(H * W);
    for (std::size_t i = 0; i < f64.size(); ++i) {
        f64[i] = static_cast<double>(i) * 1.234567890123 - 50.0;
    }
    for (auto comp : comps) {
        auto enc = encode_tiff(f64.data(), slimcv::PixelType::float64, 1, H, W, 1, comp);
        auto dec = decode_tiff(enc.data(), enc.size());
        CHECK(dec.dtype == slimcv::PixelType::float64);
        CHECK(std::memcmp(dec.data.data(), f64.data(), dec.data.size()) == 0);
    }
}

void test_tiff_multipage_multistrip_and_big_endian() {
    using namespace slimcv::io;

    // Multi-page 3D float32 stack (Z=4, H=15, W=17, C=1)
    const std::size_t Z = 4, H = 15, W = 17;
    std::vector<float> vol(Z * H * W);
    for (std::size_t i = 0; i < vol.size(); ++i) {
        vol[i] = static_cast<float>(i) * 0.25f - 100.0f;
    }
    for (auto comp : {TiffCompression::none, TiffCompression::lzw, TiffCompression::packbits}) {
        auto enc = encode_tiff(vol.data(), slimcv::PixelType::float32, Z, H, W, 1, comp);
        auto dec = decode_tiff(enc.data(), enc.size());
        CHECK(dec.is_stack);
        CHECK(dec.depth == Z && dec.height == H && dec.width == W && dec.channels == 1);
        CHECK(dec.dtype == slimcv::PixelType::float32);
        CHECK(std::memcmp(dec.data.data(), vol.data(), vol.size() * sizeof(float)) == 0);
    }

    // Big-endian (MM) multi-page float32 stack
    auto be_tiff = build_big_endian_multipage_f32_tiff(Z, H, W, vol.data());
    auto dec_be = decode_tiff(be_tiff.data(), be_tiff.size());
    CHECK(dec_be.is_stack);
    CHECK(dec_be.depth == Z && dec_be.height == H && dec_be.width == W && dec_be.channels == 1);
    CHECK(dec_be.dtype == slimcv::PixelType::float32);
    CHECK(std::memcmp(dec_be.data.data(), vol.data(), vol.size() * sizeof(float)) == 0);

    // Large multi-strip LZW (> 64 KB strip threshold and > 4096 LZW dictionary codes to exercise CLEAR_CODE)
    const std::size_t LH = 240, LW = 240, LC = 3;
    std::vector<std::uint8_t> large_u8(LH * LW * LC);
    for (std::size_t i = 0; i < large_u8.size(); ++i) {
        // Semi-structured pattern that produces > 4096 LZW entries in a strip
        large_u8[i] = static_cast<std::uint8_t>((i * 131 + (i >> 5) * 17) & 0xFFu);
    }
    auto enc_large_lzw = encode_tiff(large_u8.data(), slimcv::PixelType::uint8, 1, LH, LW, LC, TiffCompression::lzw);
    auto dec_large_lzw = decode_tiff(enc_large_lzw.data(), enc_large_lzw.size());
    CHECK(dec_large_lzw.data == large_u8);

    auto enc_large_pb = encode_tiff(large_u8.data(), slimcv::PixelType::uint8, 1, LH, LW, LC, TiffCompression::packbits);
    auto dec_large_pb = decode_tiff(enc_large_pb.data(), enc_large_pb.size());
    CHECK(dec_large_pb.data == large_u8);
}

void test_tiff_errors() {
    using namespace slimcv::io;
    const std::uint8_t bad_magic[] = {'X', 'X', 42, 0, 8, 0, 0, 0};
    EXPECT_INVALID(decode_tiff(bad_magic, sizeof(bad_magic)));
    EXPECT_INVALID(decode_tiff(bad_magic, 4));
    EXPECT_INVALID(decode_tiff(nullptr, 0));

    // Valid small TIFF truncated at various points
    std::vector<std::uint8_t> img(8 * 8, 42);
    auto enc = encode_tiff(img.data(), slimcv::PixelType::uint8, 1, 8, 8, 1, TiffCompression::lzw);
    EXPECT_INVALID(decode_tiff(enc.data(), enc.size() - 5));
    EXPECT_INVALID(decode_tiff(enc.data(), 12));
    EXPECT_INVALID(parse_tiff_compression("deflate"));
}

void test_hdr_rgbe() {
    using namespace slimcv::io;

    // Uncompressed width < 8
    {
        const std::size_t H = 4, W = 5;
        std::vector<float> img(H * W * 3);
        for (std::size_t i = 0; i < H * W; ++i) {
            img[3 * i + 0] = 0.25f * static_cast<float>(i + 1);
            img[3 * i + 1] = 0.0f;
            img[3 * i + 2] = 4.0f;
        }
        auto enc = encode_hdr(img.data(), slimcv::PixelType::float32, H, W);
        auto dec = decode_hdr(enc.data(), enc.size());
        CHECK(dec.height == H && dec.width == W && dec.data.size() == img.size());
        for (std::size_t i = 0; i < img.size(); ++i) {
            const float ref = img[i];
            if (ref == 0.0f) {
                CHECK(dec.data[i] == 0.0f);
            } else {
                CHECK(std::abs(dec.data[i] - ref) <= 0.01f * ref);
            }
        }
    }

    // RLE wide dynamic range 1e-4 to 1e+4
    {
        const std::size_t H = 16, W = 32;
        std::vector<float> img(H * W * 3);
        for (std::size_t y = 0; y < H; ++y) {
            for (std::size_t x = 0; x < W; ++x) {
                const double t = static_cast<double>(y * W + x) / static_cast<double>(H * W - 1);
                const float lum = static_cast<float>(std::pow(10.0, -4.0 + 8.0 * t));
                const std::size_t idx = (y * W + x) * 3;
                img[idx + 0] = lum;
                img[idx + 1] = lum * 0.5f;
                img[idx + 2] = (x % 4 == 0) ? 0.0f : lum * 0.25f;
            }
        }
        auto enc = encode_hdr(img.data(), slimcv::PixelType::float32, H, W);
        auto dec = decode_hdr(enc.data(), enc.size());
        CHECK(dec.height == H && dec.width == W && dec.data.size() == img.size());
        for (std::size_t i = 0; i < img.size(); ++i) {
            const float ref = img[i];
            if (ref == 0.0f) {
                CHECK(dec.data[i] == 0.0f);
            } else {
                const float rel_err = std::abs(dec.data[i] - ref) / ref;
                CHECK(rel_err < 0.015f);
            }
        }

        // Verify truncated HDR throws
        EXPECT_INVALID(decode_hdr(enc.data(), enc.size() / 2));
    }

    // NaN / invalid header rejection
    float bad_px[3] = {std::numeric_limits<float>::quiet_NaN(), 1.0f, 1.0f};
    EXPECT_INVALID(encode_hdr(bad_px, slimcv::PixelType::float32, 1, 1));
    const std::string bad_hdr = "#?BAD\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 1\n\x00\x00\x00\x00";
    EXPECT_INVALID(decode_hdr(reinterpret_cast<const std::uint8_t*>(bad_hdr.data()), bad_hdr.size()));
}

void test_exr_half_float_and_rle() {
    using namespace slimcv::io;

    // 1. IEEE 754 binary16 exact edge cases
    CHECK(float32_to_float16(0.0f) == 0x0000u);
    CHECK(float32_to_float16(-0.0f) == 0x8000u);
    CHECK(float32_to_float16(1.0f) == 0x3C00u);
    CHECK(float32_to_float16(-2.0f) == 0xC000u);
    CHECK(float32_to_float16(65504.0f) == 0x7BFFu);
    CHECK(float32_to_float16(100000.0f) == 0x7C00u); // Inf
    CHECK(float32_to_float16(std::numeric_limits<float>::infinity()) == 0x7C00u);
    CHECK(float32_to_float16(-std::numeric_limits<float>::infinity()) == 0xFC00u);

    const float subnormal_min = std::ldexp(1.0f, -24);
    const std::uint16_t h_sub = float32_to_float16(subnormal_min);
    CHECK(h_sub == 0x0001u);
    CHECK(float16_to_float32(h_sub) == subnormal_min);
    CHECK(std::isinf(float16_to_float32(0x7C00u)));
    CHECK(std::isnan(float16_to_float32(0x7E01u)));
    CHECK(std::isnan(float16_to_float32(float32_to_float16(std::numeric_limits<float>::quiet_NaN()))));

    // 2. EXR Y, RGB, RGBA across HALF/FLOAT and NONE/RLE
    const std::size_t H = 18, W = 29;
    std::vector<float> y_img(H * W);
    for (std::size_t i = 0; i < y_img.size(); ++i) {
        y_img[i] = static_cast<float>(i % 16) * 0.5f;
    }
    auto enc_y = encode_exr(
        y_img.data(), slimcv::PixelType::float32, H, W, 1,
        ExrPixelType::half, ExrCompression::rle);
    auto dec_y = decode_exr(enc_y.data(), enc_y.size());
    CHECK(dec_y.height == H && dec_y.width == W && dec_y.channels == 1);
    CHECK(dec_y.data == y_img);

    std::vector<float> rgba(H * W * 4);
    for (std::size_t y = 0; y < H; ++y) {
        for (std::size_t x = 0; x < W; ++x) {
            const std::size_t idx = (y * W + x) * 4;
            rgba[idx + 0] = static_cast<float>(x) * 0.25f;
            rgba[idx + 1] = static_cast<float>(y) * 1.5f;
            rgba[idx + 2] = static_cast<float>((x + y) % 7) * 0.125f;
            rgba[idx + 3] = 1.0f;
        }
    }
    for (auto comp : {ExrCompression::none, ExrCompression::rle}) {
        auto enc_f32 = encode_exr(
            rgba.data(), slimcv::PixelType::float32, H, W, 4,
            ExrPixelType::float32, comp);
        auto dec_f32 = decode_exr(enc_f32.data(), enc_f32.size());
        CHECK(dec_f32.height == H && dec_f32.width == W && dec_f32.channels == 4);
        CHECK(dec_f32.data == rgba);

        auto enc_half = encode_exr(
            rgba.data(), slimcv::PixelType::float32, H, W, 4,
            ExrPixelType::half, comp);
        auto dec_half = decode_exr(enc_half.data(), enc_half.size());
        CHECK(dec_half.height == H && dec_half.width == W && dec_half.channels == 4);
        CHECK(dec_half.data == rgba);
    }

    // Verify RLE compresses constant/smooth image smaller than uncompressed
    std::vector<float> smooth_rgb(64 * 64 * 3, 1.5f);
    auto enc_raw = encode_exr(
        smooth_rgb.data(), slimcv::PixelType::float32, 64, 64, 3,
        ExrPixelType::half, ExrCompression::none);
    auto enc_rle = encode_exr(
        smooth_rgb.data(), slimcv::PixelType::float32, 64, 64, 3,
        ExrPixelType::half, ExrCompression::rle);
    CHECK(enc_rle.size() < enc_raw.size() / 2);
    auto dec_rle = decode_exr(enc_rle.data(), enc_rle.size());
    CHECK(dec_rle.data == smooth_rgb);

    // Truncated / malformed EXR
    EXPECT_INVALID(decode_exr(enc_rle.data(), enc_rle.size() - 4));
    EXPECT_INVALID(decode_exr(enc_rle.data(), 8));
    EXPECT_INVALID(parse_exr_pixel_type("uint8"));
    EXPECT_INVALID(parse_exr_compression("zip"));
}

void test_tiff_lzw_bit_width_transitions() {
    using namespace slimcv::io;
    // Exercise 9->10 (511/512), 10->11 (1023/1024), 11->12 (2047/2048), and Clear=256 (4095)
    for (std::size_t w : {std::size_t{253}, std::size_t{254}, std::size_t{255},
                          std::size_t{256}, std::size_t{260}, std::size_t{1200},
                          std::size_t{5000}, std::size_t{12000}}) {
        std::vector<std::uint8_t> row(w);
        for (std::size_t i = 0; i < w; ++i) {
            row[i] = static_cast<std::uint8_t>((i + (i / 256) * 13) & 0xFFu);
        }
        auto enc = encode_tiff(row.data(), slimcv::PixelType::uint8, 1, 1, w, 1, TiffCompression::lzw);
        auto dec = decode_tiff(enc.data(), enc.size());
        CHECK(dec.height == 1 && dec.width == w && dec.channels == 1);
        CHECK(dec.data == row);
    }
    // Exercise LZW KwKwK edge case (long constant runs)
    std::vector<std::uint8_t> runs(4096, 0xAB);
    auto enc_runs = encode_tiff(runs.data(), slimcv::PixelType::uint8, 1, 64, 64, 1, TiffCompression::lzw);
    auto dec_runs = decode_tiff(enc_runs.data(), enc_runs.size());
    CHECK(dec_runs.data == runs);
}

} // namespace

int main() {
    try {
        test_tiff_all_dtypes_and_compressions();
        test_tiff_lzw_bit_width_transitions();
        test_tiff_multipage_multistrip_and_big_endian();
        test_tiff_errors();
        test_hdr_rgbe();
        test_exr_half_float_and_rle();
        std::cout << "test_codecs_tiff_hdr_native: all tests passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
