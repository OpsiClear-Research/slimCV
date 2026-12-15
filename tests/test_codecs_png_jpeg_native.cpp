#include "slimcv/codecs_png_jpeg.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const char* msg) {
    if (!cond) {
        throw std::runtime_error(std::string("test_codecs_png_jpeg_native failed: ") + msg);
    }
}

template <typename Fn>
void require_throws(Fn&& fn, const char* msg) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception&) {
        threw = true;
    }
    require(threw, msg);
}

void append_be16(std::vector<std::uint8_t>& out, std::uint16_t v) {
    out.push_back(static_cast<std::uint8_t>((v >> 8) & 0xffu));
    out.push_back(static_cast<std::uint8_t>(v & 0xffu));
}

void append_be32(std::vector<std::uint8_t>& out, std::uint32_t v) {
    out.push_back(static_cast<std::uint8_t>((v >> 24) & 0xffu));
    out.push_back(static_cast<std::uint8_t>((v >> 16) & 0xffu));
    out.push_back(static_cast<std::uint8_t>((v >> 8) & 0xffu));
    out.push_back(static_cast<std::uint8_t>(v & 0xffu));
}

void append_png_chunk(
    std::vector<std::uint8_t>& out,
    const char type[4],
    std::span<const std::uint8_t> payload) {
    append_be32(out, static_cast<std::uint32_t>(payload.size()));
    const std::size_t start = out.size();
    out.insert(out.end(), type, type + 4);
    out.insert(out.end(), payload.begin(), payload.end());
    const std::uint32_t c = slimcv::io::crc32(
        std::span<const std::uint8_t>(out.data() + start, 4 + payload.size()));
    append_be32(out, c);
}

double compute_psnr(
    const std::uint8_t* a,
    const std::uint8_t* b,
    std::size_t count) {
    double mse = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        mse += d * d;
    }
    mse /= static_cast<double>(count);
    if (mse <= 1e-12) return 100.0;
    return 10.0 * std::log10((255.0 * 255.0) / mse);
}

void test_zlib_roundtrip_and_errors() {
    // 1. Empty
    {
        const std::vector<std::uint8_t> empty;
        const auto c = slimcv::io::zlib_compress(empty, 6);
        const auto d = slimcv::io::zlib_decompress(c);
        require(d.empty(), "zlib empty roundtrip failed");
    }
    // 2. Repetitive + mixed patterns across levels 0, 1, 6, 9 (multi-block > 64KB)
    {
        std::vector<std::uint8_t> data(90000);
        for (std::size_t i = 0; i < data.size(); ++i) {
            data[i] = static_cast<std::uint8_t>((i % 37) + ((i / 256) % 7));
        }
        for (int lvl : {0, 1, 6, 9}) {
            const auto c = slimcv::io::zlib_compress(data, lvl);
            const auto d = slimcv::io::zlib_decompress(c, 1 << 20, data.size());
            require(d == data, "zlib multi-block roundtrip mismatch");
            if (lvl >= 6) {
                require(c.size() < data.size() / 4, "zlib compression ratio too weak on repetitive data");
            }
        }
    }
    // 3. Incompressible random data (triggers stored block fallback)
    {
        std::mt19937 rng(123);
        std::vector<std::uint8_t> rnd(40000);
        for (auto& b : rnd) b = static_cast<std::uint8_t>(rng() & 0xffu);
        const auto c = slimcv::io::zlib_compress(rnd, 6);
        const auto d = slimcv::io::zlib_decompress(c);
        require(d == rnd, "zlib random roundtrip failed");
    }
    // 4. Corrupt checksum & truncated errors
    {
        const std::vector<std::uint8_t> sample{1, 2, 3, 4, 5, 6, 7, 8};
        auto c = slimcv::io::zlib_compress(sample, 6);
        auto bad_adler = c;
        bad_adler.back() ^= 0xffu;
        require_throws([&]() { slimcv::io::zlib_decompress(bad_adler); }, "bad Adler-32 should throw");
        auto trunc = std::vector<std::uint8_t>(c.begin(), c.end() - 2);
        require_throws([&]() { slimcv::io::zlib_decompress(trunc); }, "truncated zlib should throw");
    }
}

void test_png_u8_u16_roundtrips() {
    std::mt19937 rng(42);
    const std::array<std::pair<std::size_t, std::size_t>, 4> sizes{{
        {1, 1}, {13, 17}, {48, 64}, {65, 49}
    }};

    for (auto [h, w] : sizes) {
        for (std::size_t ch : {1, 2, 3, 4}) {
            // uint8
            std::vector<std::uint8_t> img8(h * w * ch);
            for (std::size_t y = 0; y < h; ++y) {
                for (std::size_t x = 0; x < w; ++x) {
                    for (std::size_t c = 0; c < ch; ++c) {
                        const std::size_t idx = (y * w + x) * ch + c;
                        img8[idx] = static_cast<std::uint8_t>((y * 13 + x * 7 + c * 53 + (rng() & 0x1fu)) & 0xffu);
                    }
                }
            }
            for (int lvl : {0, 6}) {
                const auto png = slimcv::io::encode_png_bytes(img8.data(), h, w, ch, 8, lvl);
                const auto dec = slimcv::io::decode_png_bytes(png);
                require(dec.width == w && dec.height == h && dec.channels == ch && dec.bit_depth == 8,
                        "PNG u8 metadata mismatch");
                require(dec.data == img8, "PNG u8 pixel roundtrip mismatch");
            }

            // uint16
            std::vector<std::uint16_t> img16(h * w * ch);
            for (std::size_t i = 0; i < img16.size(); ++i) {
                img16[i] = static_cast<std::uint16_t>((i * 7919u + (rng() & 0x3ffu)) & 0xffffu);
            }
            const auto png16 = slimcv::io::encode_png_bytes(img16.data(), h, w, ch, 16, 6);
            const auto dec16 = slimcv::io::decode_png_bytes(png16);
            require(dec16.width == w && dec16.height == h && dec16.channels == ch && dec16.bit_depth == 16,
                    "PNG u16 metadata mismatch");
            require(dec16.data.size() == img16.size() * 2, "PNG u16 byte size mismatch");
            require(std::memcmp(dec16.data.data(), img16.data(), dec16.data.size()) == 0,
                    "PNG u16 pixel roundtrip mismatch");
        }
    }
}

void test_png_adam7_palette_trns_and_errors() {
    // Construct an Adam7 interlaced 9x7 RGBA PNG with mixed filters 0..4 and split IDAT chunks
    constexpr std::size_t W = 9, H = 7, CH = 4;
    std::vector<std::uint8_t> pixels(W * H * CH);
    for (std::size_t i = 0; i < pixels.size(); ++i) {
        pixels[i] = static_cast<std::uint8_t>((i * 37 + 11) & 0xffu);
    }

    constexpr struct { std::size_t x, y, dx, dy; } kAdam7[7] = {
        {0, 0, 8, 8}, {4, 0, 8, 8}, {0, 4, 4, 8}, {2, 0, 4, 4},
        {0, 2, 2, 4}, {1, 0, 2, 2}, {0, 1, 1, 2}
    };
    auto paeth = [](int a, int b, int c) {
        const int p = a + b - c;
        const int pa = std::abs(p - a), pb = std::abs(p - b), pc = std::abs(p - c);
        return (pa <= pb && pa <= pc) ? a : (pb <= pc ? b : c);
    };

    std::vector<std::uint8_t> raw;
    for (const auto& p : kAdam7) {
        if (W <= p.x || H <= p.y) continue;
        const std::size_t pw = (W - p.x + p.dx - 1) / p.dx;
        const std::size_t ph = (H - p.y + p.dy - 1) / p.dy;
        const std::size_t rb = pw * CH;
        std::vector<std::uint8_t> prev(rb, 0);
        for (std::size_t y = 0; y < ph; ++y) {
            std::vector<std::uint8_t> row(rb);
            for (std::size_t x = 0; x < pw; ++x) {
                const std::size_t src_off = ((p.y + y * p.dy) * W + (p.x + x * p.dx)) * CH;
                std::memcpy(row.data() + x * CH, pixels.data() + src_off, CH);
            }
            const std::uint8_t f = static_cast<std::uint8_t>((y + p.x + p.y) % 5);
            raw.push_back(f);
            for (std::size_t i = 0; i < rb; ++i) {
                const int x = row[i];
                const int a = (i >= CH) ? row[i - CH] : 0;
                const int b = prev[i];
                const int c = (i >= CH) ? prev[i - CH] : 0;
                int pred = 0;
                if (f == 1) pred = a;
                else if (f == 2) pred = b;
                else if (f == 3) pred = (a + b) / 2;
                else if (f == 4) pred = paeth(a, b, c);
                raw.push_back(static_cast<std::uint8_t>(x - pred));
            }
            prev.swap(row);
        }
    }

    const auto z = slimcv::io::zlib_compress(raw, 6);
    std::vector<std::uint8_t> png{137, 80, 78, 71, 13, 10, 26, 10};
    std::vector<std::uint8_t> ihdr;
    append_be32(ihdr, W);
    append_be32(ihdr, H);
    ihdr.insert(ihdr.end(), {8, 6, 0, 0, 1}); // Adam7 RGBA
    append_png_chunk(png, "IHDR", ihdr);
    const std::size_t mid = z.size() / 2;
    append_png_chunk(png, "IDAT", std::span<const std::uint8_t>(z.data(), mid));
    append_png_chunk(png, "IDAT", std::span<const std::uint8_t>(z.data() + mid, z.size() - mid));
    append_png_chunk(png, "IEND", {});

    const auto dec = slimcv::io::decode_png_bytes(png);
    require(dec.width == W && dec.height == H && dec.channels == 4 && dec.bit_depth == 8,
            "Adam7 metadata mismatch");
    require(dec.data == pixels, "Adam7 pixel mismatch");

    // Palette + tRNS test (2x2, 2-bit)
    std::vector<std::uint8_t> pal_raw{0, static_cast<std::uint8_t>((0 << 6) | (1 << 4)),
                                      0, static_cast<std::uint8_t>((2 << 6) | (1 << 4))};
    const auto pal_z = slimcv::io::zlib_compress(pal_raw, 6);
    std::vector<std::uint8_t> pal_png{137, 80, 78, 71, 13, 10, 26, 10};
    std::vector<std::uint8_t> pal_ihdr;
    append_be32(pal_ihdr, 2);
    append_be32(pal_ihdr, 2);
    pal_ihdr.insert(pal_ihdr.end(), {2, 3, 0, 0, 0});
    append_png_chunk(pal_png, "IHDR", pal_ihdr);
    const std::vector<std::uint8_t> plte{10, 20, 30, 40, 50, 60, 70, 80, 90};
    append_png_chunk(pal_png, "PLTE", plte);
    const std::vector<std::uint8_t> trns{0, 128};
    append_png_chunk(pal_png, "tRNS", trns);
    append_png_chunk(pal_png, "IDAT", pal_z);
    append_png_chunk(pal_png, "IEND", {});

    const auto pal_dec = slimcv::io::decode_png_bytes(pal_png);
    require(pal_dec.width == 2 && pal_dec.height == 2 && pal_dec.channels == 4,
            "Palette+tRNS metadata mismatch");
    const std::vector<std::uint8_t> pal_expected{
        10, 20, 30, 0,   40, 50, 60, 128,
        70, 80, 90, 255, 40, 50, 60, 128
    };
    require(pal_dec.data == pal_expected, "Palette+tRNS pixel mismatch");

    // Corrupt CRC & truncated checks
    auto bad_crc = png;
    bad_crc[20] ^= 0x01u;
    require_throws([&]() { slimcv::io::decode_png_bytes(bad_crc); }, "corrupt PNG CRC should throw");
    auto trunc_png = std::vector<std::uint8_t>(png.begin(), png.end() - 5);
    require_throws([&]() { slimcv::io::decode_png_bytes(trunc_png); }, "truncated PNG should throw");
    require_throws([&]() {
        slimcv::io::encode_png_bytes(pixels.data(), 2, 2, 5, 8, 6);
    }, "invalid PNG channels should throw");
}

void test_jpeg_baseline_roundtrip() {
    // 1. Grayscale smooth gradient + high-contrast pattern (non-multiple-of-8: 37x29)
    {
        constexpr std::size_t H = 29, W = 37;
        std::vector<std::uint8_t> gray(H * W);
        for (std::size_t y = 0; y < H; ++y) {
            for (std::size_t x = 0; x < W; ++x) {
                const double val = 128.0 + 90.0 * std::sin(0.2 * x) * std::cos(0.25 * y);
                gray[y * W + x] = static_cast<std::uint8_t>(std::clamp(std::lround(val), 0L, 255L));
            }
        }
        const auto jpg = slimcv::io::encode_jpeg_bytes(gray.data(), H, W, 1, 95, "420");
        const auto dec = slimcv::io::decode_jpeg_bytes(jpg);
        require(dec.width == W && dec.height == H && dec.channels == 1 && dec.bit_depth == 8,
                "JPEG gray metadata mismatch");
        const double psnr = compute_psnr(gray.data(), dec.data.data(), gray.size());
        require(psnr > 36.0, "JPEG gray PSNR too low");
    }

    // 2. RGB 4:4:4 vs 4:2:0 & quality monotonicity (non-multiple-of-16: 53x41)
    {
        constexpr std::size_t H = 41, W = 53;
        std::vector<std::uint8_t> rgb(H * W * 3);
        for (std::size_t y = 0; y < H; ++y) {
            for (std::size_t x = 0; x < W; ++x) {
                const std::size_t i = (y * W + x) * 3;
                rgb[i]     = static_cast<std::uint8_t>(128.0 + 100.0 * std::sin(0.25 * x + 0.1 * y));
                rgb[i + 1] = static_cast<std::uint8_t>(128.0 + 100.0 * std::cos(0.2 * y));
                rgb[i + 2] = static_cast<std::uint8_t>(128.0 + 100.0 * std::sin(0.15 * x - 0.2 * y));
            }
        }
        const auto j444 = slimcv::io::encode_jpeg_bytes(rgb.data(), H, W, 3, 92, "444");
        const auto d444 = slimcv::io::decode_jpeg_bytes(j444);
        require(d444.width == W && d444.height == H && d444.channels == 3 && d444.bit_depth == 8,
                "JPEG 444 metadata mismatch");
        const double psnr_444 = compute_psnr(rgb.data(), d444.data.data(), rgb.size());
        require(psnr_444 > 34.0, "JPEG 444 PSNR too low");

        const auto j420 = slimcv::io::encode_jpeg_bytes(rgb.data(), H, W, 3, 92, "420");
        const auto d420 = slimcv::io::decode_jpeg_bytes(j420);
        require(d420.width == W && d420.height == H && d420.channels == 3,
                "JPEG 420 metadata mismatch");
        const double psnr_420 = compute_psnr(rgb.data(), d420.data.data(), rgb.size());
        require(psnr_420 > 31.0, "JPEG 420 PSNR too low");

        const auto j_low = slimcv::io::encode_jpeg_bytes(rgb.data(), H, W, 3, 25, "420");
        const auto d_low = slimcv::io::decode_jpeg_bytes(j_low);
        const double psnr_low = compute_psnr(rgb.data(), d_low.data.data(), rgb.size());
        require(psnr_420 > psnr_low, "Higher JPEG quality must yield higher PSNR");
        require(j420.size() > j_low.size(), "Higher JPEG quality should yield larger stream");
    }
}

void test_jpeg_progressive_and_dri() {
    // Hand-craft a valid 16x8 grayscale progressive (SOF2) JPEG with DRI=1 (RST0 between the two 8x8 blocks)
    // and verify DC ah=0/ah=1 + AC ah=0/ah=1 + AC remaining scans decode without error to bounded valid pixels.
    static constexpr std::array<std::uint8_t, 16> kDcBits{0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0};
    static constexpr std::array<std::uint8_t, 12> kDcVals{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    static constexpr std::array<std::uint8_t, 16> kAcBits{0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 125};
    static constexpr std::array<std::uint8_t, 162> kAcVals{
        0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
        0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0,
        0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28,
        0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
        0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
        0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
        0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7,
        0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5,
        0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2,
        0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
        0xf9, 0xfa
    };

    struct HuffEnc {
        std::array<std::uint16_t, 256> code{};
        std::array<std::uint8_t, 256> len{};
    };
    auto build = [](const auto& bits, const auto& vals) {
        HuffEnc t{};
        std::uint16_t c = 0;
        std::size_t idx = 0;
        for (int l = 1; l <= 16; ++l) {
            for (int k = 0; k < bits[static_cast<std::size_t>(l - 1)]; ++k) {
                const std::uint8_t s = vals[idx++];
                t.code[s] = c++;
                t.len[s] = static_cast<std::uint8_t>(l);
            }
            c = static_cast<std::uint16_t>(c << 1);
        }
        return t;
    };
    const HuffEnc dc_h = build(kDcBits, kDcVals);
    const HuffEnc ac_h = build(kAcBits, kAcVals);

    struct BW {
        std::vector<std::uint8_t>& out;
        std::uint32_t bb = 0;
        int bc = 0;
        void write(std::uint32_t v, int n) {
            bb = (bb << n) | (v & ((1u << n) - 1u));
            bc += n;
            while (bc >= 8) {
                const std::uint8_t b = static_cast<std::uint8_t>((bb >> (bc - 8)) & 0xffu);
                out.push_back(b);
                if (b == 0xffu) out.push_back(0x00u);
                bc -= 8;
            }
        }
        void flush() {
            if (bc > 0) write((1u << (8 - bc)) - 1u, 8 - bc);
        }
        void rst0() {
            flush();
            out.push_back(0xffu);
            out.push_back(0xd0u);
        }
    };

    std::vector<std::uint8_t> jpg{0xffu, 0xd8u};
    // DQT: all 1s for exact coefficient check
    jpg.insert(jpg.end(), {0xffu, 0xdbu, 0x00u, 67u, 0x00u});
    jpg.insert(jpg.end(), 64, 1);
    // DRI = 1
    jpg.insert(jpg.end(), {0xffu, 0xddu, 0x00u, 0x04u, 0x00u, 0x01u});
    // SOF2 16x8 1ch
    jpg.insert(jpg.end(), {0xffu, 0xc2u, 0x00u, 11u, 8u, 0x00u, 8u, 0x00u, 16u, 1u, 1u, 0x11u, 0x00u});
    // DHT DC & AC
    jpg.insert(jpg.end(), {0xffu, 0xc4u});
    append_be16(jpg, static_cast<std::uint16_t>(19 + kDcVals.size()));
    jpg.push_back(0x00u);
    jpg.insert(jpg.end(), kDcBits.begin(), kDcBits.end());
    jpg.insert(jpg.end(), kDcVals.begin(), kDcVals.end());
    jpg.insert(jpg.end(), {0xffu, 0xc4u});
    append_be16(jpg, static_cast<std::uint16_t>(19 + kAcVals.size()));
    jpg.push_back(0x10u);
    jpg.insert(jpg.end(), kAcBits.begin(), kAcBits.end());
    jpg.insert(jpg.end(), kAcVals.begin(), kAcVals.end());

    auto write_sos = [&](std::uint8_t ss, std::uint8_t se, std::uint8_t ahal) {
        jpg.insert(jpg.end(), {0xffu, 0xdau, 0x00u, 8u, 1u, 1u, 0x00u, ss, se, ahal});
    };

    // Block 0: DC=10 (1010b), zz[1]=3, zz[2]=-2, zz[3]=1
    // Block 1: DC=13 (1101b), zz[1]=-1
    // Scan 1: DC ah=0, al=1 -> Block0 DC>>1=5 (cat3: 101), RST0, Block1 DC>>1=6 (cat3: 110)
    write_sos(0, 0, 0x01u);
    {
        BW bw{jpg};
        bw.write(dc_h.code[3], dc_h.len[3]);
        bw.write(5, 3);
        bw.rst0();
        bw.write(dc_h.code[3], dc_h.len[3]);
        bw.write(6, 3);
        bw.flush();
    }
    // Scan 2: DC ah=1, al=0 -> Block0 bit=0, RST0, Block1 bit=1
    write_sos(0, 0, 0x10u);
    {
        BW bw{jpg};
        bw.write(0, 1);
        bw.rst0();
        bw.write(1, 1);
        bw.flush();
    }
    // Scan 3: AC Ss=1..5, ah=0, al=1 -> Block0: zz[1]>>1=1 (s=1,1), zz[2]>>1=-1 (s=1,0), EOB; RST0; Block1: EOB
    write_sos(1, 5, 0x01u);
    {
        BW bw{jpg};
        bw.write(ac_h.code[0x01u], ac_h.len[0x01u]);
        bw.write(1, 1);
        bw.write(ac_h.code[0x01u], ac_h.len[0x01u]);
        bw.write(0, 1);
        bw.write(ac_h.code[0x00u], ac_h.len[0x00u]);
        bw.rst0();
        bw.write(ac_h.code[0x00u], ac_h.len[0x00u]);
        bw.flush();
    }
    // Scan 4: AC Ss=1..5, ah=1, al=0 -> Block0: new nz zz[3]=+1 (r=0,s=1,sign=1), refine zz[1](1), zz[2](0), EOB
    // Block1: new nz zz[1]=-1 (r=0,s=1,sign=0), EOB
    write_sos(1, 5, 0x10u);
    {
        BW bw{jpg};
        bw.write(ac_h.code[0x01u], ac_h.len[0x01u]);
        bw.write(1, 1); // sign of zz[3]
        bw.write(1, 1); // refine zz[1] -> 3
        bw.write(0, 1); // refine zz[2] -> -2
        bw.write(ac_h.code[0x00u], ac_h.len[0x00u]);
        bw.rst0();
        bw.write(ac_h.code[0x01u], ac_h.len[0x01u]);
        bw.write(0, 1); // sign of zz[1] -> -1
        bw.write(ac_h.code[0x00u], ac_h.len[0x00u]);
        bw.flush();
    }
    // Scan 5: AC Ss=6..63, ah=0, al=0 -> EOB, RST0, EOB
    write_sos(6, 63, 0x00u);
    {
        BW bw{jpg};
        bw.write(ac_h.code[0x00u], ac_h.len[0x00u]);
        bw.rst0();
        bw.write(ac_h.code[0x00u], ac_h.len[0x00u]);
        bw.flush();
    }
    jpg.push_back(0xffu);
    jpg.push_back(0xd9u);

    const auto dec = slimcv::io::decode_jpeg_bytes(jpg);
    require(dec.width == 16 && dec.height == 8 && dec.channels == 1 && dec.bit_depth == 8,
            "Progressive JPEG metadata mismatch");

    // Verify expected mean brightness of block 0 (DC=10 -> 128 + 10/8 = 129.25) and block 1 (DC=13 -> 128 + 13/8 = 129.625)
    double sum0 = 0.0, sum1 = 0.0;
    for (std::size_t y = 0; y < 8; ++y) {
        for (std::size_t x = 0; x < 8; ++x) {
            sum0 += dec.data[y * 16 + x];
            sum1 += dec.data[y * 16 + 8 + x];
        }
    }
    require(std::abs(sum0 / 64.0 - 129.25) < 0.75, "Progressive JPEG block 0 DC mismatch");
    require(std::abs(sum1 / 64.0 - 129.625) < 0.75, "Progressive JPEG block 1 DC mismatch");

    // Invalid JPEG error checks
    require_throws([&]() {
        const std::vector<std::uint8_t> bad{0x00u, 0xd8u, 0xffu, 0xd9u};
        slimcv::io::decode_jpeg_bytes(bad);
    }, "invalid JPEG SOI should throw");
    require_throws([&]() {
        const auto trunc = std::vector<std::uint8_t>(jpg.begin(), jpg.end() - 2);
        slimcv::io::decode_jpeg_bytes(trunc);
    }, "truncated JPEG missing EOI should throw");
    require_throws([&]() {
        const std::vector<std::uint8_t> px(16, 0);
        slimcv::io::encode_jpeg_bytes(px.data(), 4, 4, 1, 0, "420");
    }, "invalid JPEG quality should throw");
    require_throws([&]() {
        const std::vector<std::uint8_t> px(48, 0);
        slimcv::io::encode_jpeg_bytes(px.data(), 4, 4, 3, 90, "422");
    }, "invalid JPEG subsampling should throw");
}

} // namespace

int main() {
    try {
        test_zlib_roundtrip_and_errors();
        test_png_u8_u16_roundtrips();
        test_png_adam7_palette_trns_and_errors();
        test_jpeg_baseline_roundtrip();
        test_jpeg_progressive_and_dri();
        std::cout << "test_codecs_png_jpeg_native: ALL PASSED\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "EXCEPTION: " << e.what() << "\n";
        return 1;
    }
}
