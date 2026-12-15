#include "wasm_io_gray.hpp"
#include "slimcv/contrast.hpp"
#include "slimcv/data_checkerboard.hpp"
#include "slimcv/data_loaders_a.hpp"
#include "slimcv/data_loaders_b.hpp"
#include "slimcv/data_shepp_logan_phantom.hpp"
#include "slimcv/draw_polygon.hpp"
#include "slimcv/feature_descriptors.hpp"
#include "slimcv/future_filters.hpp"
#include "slimcv/gaussian_nd.hpp"
#include "slimcv/image.hpp"
#include "slimcv/io_suite.hpp"
#include <emscripten/bind.h>
#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace slimcv::wasm::io_data_future {
namespace {

inline std::uint16_t read_le16(const std::uint8_t* p) {
    return static_cast<std::uint16_t>(p[0]) | (static_cast<std::uint16_t>(p[1]) << 8);
}

inline std::uint32_t read_le32(const std::uint8_t* p) {
    return static_cast<std::uint32_t>(p[0])
         | (static_cast<std::uint32_t>(p[1]) << 8)
         | (static_cast<std::uint32_t>(p[2]) << 16)
         | (static_cast<std::uint32_t>(p[3]) << 24);
}

inline std::int32_t read_le_i32(const std::uint8_t* p) {
    const std::uint32_t u = read_le32(p);
    std::int32_t s = 0;
    std::memcpy(&s, &u, sizeof(s));
    return s;
}

inline void write_le16(std::uint8_t* p, std::uint16_t v) {
    p[0] = static_cast<std::uint8_t>(v & 0xffu);
    p[1] = static_cast<std::uint8_t>((v >> 8) & 0xffu);
}

inline void write_le32(std::uint8_t* p, std::uint32_t v) {
    p[0] = static_cast<std::uint8_t>(v & 0xffu);
    p[1] = static_cast<std::uint8_t>((v >> 8) & 0xffu);
    p[2] = static_cast<std::uint8_t>((v >> 16) & 0xffu);
    p[3] = static_cast<std::uint8_t>((v >> 24) & 0xffu);
}

inline void write_le_i32(std::uint8_t* p, std::int32_t v) {
    std::uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    write_le32(p, u);
}

bool decode_ascii_netpbm(std::string_view text, std::size_t max_pixels, WasmArray& out) {
    auto next_token = [&](std::string_view& tok) -> bool {
        while (!text.empty()) {
            const char c = text.front();
            if (c == '#') {
                const auto nl = text.find('\n');
                if (nl == std::string_view::npos) {
                    text = {};
                } else {
                    text.remove_prefix(nl + 1);
                }
            } else if (std::isspace(static_cast<unsigned char>(c))) {
                text.remove_prefix(1);
            } else {
                break;
            }
        }
        if (text.empty()) return false;
        std::size_t len = 0;
        while (len < text.size() && !std::isspace(static_cast<unsigned char>(text[len])) && text[len] != '#') {
            ++len;
        }
        tok = text.substr(0, len);
        text.remove_prefix(len);
        return true;
    };
    auto parse_size = [&](std::size_t& v) -> bool {
        std::string_view tok;
        if (!next_token(tok)) return false;
        const auto res = std::from_chars(tok.data(), tok.data() + tok.size(), v);
        return res.ec == std::errc{} && res.ptr == tok.data() + tok.size();
    };

    std::string_view magic;
    if (!next_token(magic) || (magic != "P2" && magic != "P3")) {
        return false;
    }
    const std::size_t ch = (magic == "P3") ? 3 : 1;
    std::size_t w = 0, h = 0, maxval = 0;
    if (!parse_size(w) || !parse_size(h) || !parse_size(maxval) || w == 0 || h == 0 || maxval == 0 || maxval > 255) {
        return false;
    }
    if (h > max_pixels / w) {
        return false;
    }
    std::vector<std::size_t> sh = (ch == 3) ? std::vector<std::size_t>{h, w, 3} : std::vector<std::size_t>{h, w};
    out = WasmArray(WasmDType::UInt8, sh);
    auto* dst = out.mut_ptr<std::uint8_t>();
    const std::size_t total = w * h * ch;
    for (std::size_t i = 0; i < total; ++i) {
        std::size_t v = 0;
        if (!parse_size(v) || v > maxval) return false;
        dst[i] = static_cast<std::uint8_t>((v * 255) / maxval);
    }
    return true;
}

std::string to_hex_lower(const std::uint8_t* digest, std::size_t len) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(len * 2, '0');
    for (std::size_t i = 0; i < len; ++i) {
        out[2 * i] = kHex[(digest[i] >> 4) & 0x0f];
        out[2 * i + 1] = kHex[digest[i] & 0x0f];
    }
    return out;
}

inline std::uint32_t rotr32(std::uint32_t x, unsigned n) {
    return (x >> n) | (x << (32 - n));
}

inline std::uint64_t rotr64(std::uint64_t x, unsigned n) {
    return (x >> n) | (x << (64 - n));
}

std::string sha256_bytes(const std::uint8_t* data, std::size_t len) {
    static constexpr std::uint32_t kK[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    std::uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    auto compress = [&](const std::uint8_t* blk) {
        std::uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<std::uint32_t>(blk[4 * i]) << 24)
                 | (static_cast<std::uint32_t>(blk[4 * i + 1]) << 16)
                 | (static_cast<std::uint32_t>(blk[4 * i + 2]) << 8)
                 | static_cast<std::uint32_t>(blk[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const std::uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const std::uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        std::uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        std::uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const std::uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            const std::uint32_t ch = (e & f) ^ ((~e) & g);
            const std::uint32_t t1 = hh + S1 + ch + kK[i] + w[i];
            const std::uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const std::uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    };

    std::size_t off = 0;
    while (len - off >= 64) {
        compress(data + off);
        off += 64;
    }
    std::uint8_t tail[128] = {};
    const std::size_t rem = len - off;
    if (rem > 0) {
        std::memcpy(tail, data + off, rem);
    }
    tail[rem] = 0x80u;
    const std::size_t pad_blocks = (rem < 56) ? 1 : 2;
    const std::uint64_t bit_len = static_cast<std::uint64_t>(len) * 8ull;
    const std::size_t len_pos = pad_blocks * 64 - 8;
    for (int i = 0; i < 8; ++i) {
        tail[len_pos + i] = static_cast<std::uint8_t>((bit_len >> ((7 - i) * 8)) & 0xffu);
    }
    compress(tail);
    if (pad_blocks == 2) {
        compress(tail + 64);
    }

    std::uint8_t out[32];
    for (int i = 0; i < 8; ++i) {
        out[4 * i] = static_cast<std::uint8_t>((h[i] >> 24) & 0xffu);
        out[4 * i + 1] = static_cast<std::uint8_t>((h[i] >> 16) & 0xffu);
        out[4 * i + 2] = static_cast<std::uint8_t>((h[i] >> 8) & 0xffu);
        out[4 * i + 3] = static_cast<std::uint8_t>(h[i] & 0xffu);
    }
    return to_hex_lower(out, 32);
}

std::string sha512_bytes(const std::uint8_t* data, std::size_t len) {
    static constexpr std::uint64_t kK[80] = {
        0x428a2f98d728ae22ULL, 0x7137449123ef65cdULL, 0xb5c0fbcfec4d3b2fULL, 0xe9b5dba58189dbbcULL,
        0x3956c25bf348b538ULL, 0x59f111f1b605d019ULL, 0x923f82a4af194f9bULL, 0xab1c5ed5da6d8118ULL,
        0xd807aa98a3030242ULL, 0x12835b0145706fbeULL, 0x243185be4ee4b28cULL, 0x550c7dc3d5ffb4e2ULL,
        0x72be5d74f27b896fULL, 0x80deb1fe3b1696b1ULL, 0x9bdc06a725c71235ULL, 0xc19bf174cf692694ULL,
        0xe49b69c19ef14ad2ULL, 0xefbe4786384f25e3ULL, 0x0fc19dc68b8cd5b5ULL, 0x240ca1cc77ac9c65ULL,
        0x2de92c6f592b0275ULL, 0x4a7484aa6ea6e483ULL, 0x5cb0a9dcbd41fbd4ULL, 0x76f988da831153b5ULL,
        0x983e5152ee66dfabULL, 0xa831c66d2db43210ULL, 0xb00327c898fb213fULL, 0xbf597fc7beef0ee4ULL,
        0xc6e00bf33da88fc2ULL, 0xd5a79147930aa725ULL, 0x06ca6351e003826fULL, 0x142929670a0e6e70ULL,
        0x27b70a8546d22ffcULL, 0x2e1b21385c26c926ULL, 0x4d2c6dfc5ac42aedULL, 0x53380d139d95b3dfULL,
        0x650a73548baf63deULL, 0x766a0abb3c77b2a8ULL, 0x81c2c92e47edaee6ULL, 0x92722c851482353bULL,
        0xa2bfe8a14cf10364ULL, 0xa81a664bbc423001ULL, 0xc24b8b70d0f89791ULL, 0xc76c51a30654be30ULL,
        0xd192e819d6ef5218ULL, 0xd69906245565a910ULL, 0xf40e35855771202aULL, 0x106aa07032bbd1b8ULL,
        0x19a4c116b8d2d0c8ULL, 0x1e376c085141ab53ULL, 0x2748774cdf8eeb99ULL, 0x34b0bcb5e19b48a8ULL,
        0x391c0cb3c5c95a63ULL, 0x4ed8aa4ae3418acbULL, 0x5b9cca4f7763e373ULL, 0x682e6ff3d6b2b8a3ULL,
        0x748f82ee5defb2fcULL, 0x78a5636f43172f60ULL, 0x84c87814a1f0ab72ULL, 0x8cc702081a6439ecULL,
        0x90befffa23631e28ULL, 0xa4506cebde82bde9ULL, 0xbef9a3f7b2c67915ULL, 0xc67178f2e372532bULL,
        0xca273eceea26619cULL, 0xd186b8c721c0c207ULL, 0xeada7dd6cde0eb1eULL, 0xf57d4f7fee6ed178ULL,
        0x06f067aa72176fbaULL, 0x0a637dc5a2c898a6ULL, 0x113f9804bef90daeULL, 0x1b710b35131c471bULL,
        0x28db77f523047d84ULL, 0x32caab7b40c72493ULL, 0x3c9ebe0a15c9bebcULL, 0x431d67c49c100d4cULL,
        0x4cc5d4becb3e42b6ULL, 0x597f299cfc657e2aULL, 0x5fcb6fab3ad6faecULL, 0x6c44198c4a475817ULL
    };
    std::uint64_t h[8] = {
        0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL, 0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
        0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL, 0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL
    };
    auto compress = [&](const std::uint8_t* blk) {
        std::uint64_t w[80];
        for (int i = 0; i < 16; ++i) {
            std::uint64_t v = 0;
            for (int b = 0; b < 8; ++b) {
                v = (v << 8) | static_cast<std::uint64_t>(blk[8 * i + b]);
            }
            w[i] = v;
        }
        for (int i = 16; i < 80; ++i) {
            const std::uint64_t s0 = rotr64(w[i - 15], 1) ^ rotr64(w[i - 15], 8) ^ (w[i - 15] >> 7);
            const std::uint64_t s1 = rotr64(w[i - 2], 19) ^ rotr64(w[i - 2], 61) ^ (w[i - 2] >> 6);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        std::uint64_t a = h[0], b = h[1], c = h[2], d = h[3];
        std::uint64_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 80; ++i) {
            const std::uint64_t S1 = rotr64(e, 14) ^ rotr64(e, 18) ^ rotr64(e, 41);
            const std::uint64_t ch = (e & f) ^ ((~e) & g);
            const std::uint64_t t1 = hh + S1 + ch + kK[i] + w[i];
            const std::uint64_t S0 = rotr64(a, 28) ^ rotr64(a, 34) ^ rotr64(a, 39);
            const std::uint64_t maj = (a & b) ^ (a & c) ^ (b & c);
            const std::uint64_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    };

    std::size_t off = 0;
    while (len - off >= 128) {
        compress(data + off);
        off += 128;
    }
    std::uint8_t tail[256] = {};
    const std::size_t rem = len - off;
    if (rem > 0) {
        std::memcpy(tail, data + off, rem);
    }
    tail[rem] = 0x80u;
    const std::size_t pad_blocks = (rem < 112) ? 1 : 2;
    const std::uint64_t bit_len = static_cast<std::uint64_t>(len) * 8ull;
    const std::size_t len_pos = pad_blocks * 128 - 8;
    for (int i = 0; i < 8; ++i) {
        tail[len_pos + i] = static_cast<std::uint8_t>((bit_len >> ((7 - i) * 8)) & 0xffu);
    }
    compress(tail);
    if (pad_blocks == 2) {
        compress(tail + 128);
    }

    std::uint8_t out[64];
    for (int i = 0; i < 8; ++i) {
        for (int b = 0; b < 8; ++b) {
            out[8 * i + b] = static_cast<std::uint8_t>((h[i] >> ((7 - b) * 8)) & 0xffu);
        }
    }
    return to_hex_lower(out, 64);
}

SegmentLabel to_segment_label(WasmDType dt) {
    switch (dt) {
        case WasmDType::Bool: return SegmentLabel::boolean;
        case WasmDType::Int8: return SegmentLabel::i8;
        case WasmDType::UInt8: return SegmentLabel::u8;
        case WasmDType::Int16: return SegmentLabel::i16;
        case WasmDType::UInt16: return SegmentLabel::u16;
        case WasmDType::Int32: return SegmentLabel::i32;
        case WasmDType::UInt32: return SegmentLabel::u32;
        case WasmDType::Int64: return SegmentLabel::i64;
        case WasmDType::UInt64: return SegmentLabel::u64;
        default:
            throw std::invalid_argument("Unsupported label dtype for segmenter");
    }
}

} // namespace

// =========================================================================
// IO bindings
// =========================================================================

WasmArray io_decode_netpbm(std::uintptr_t ptr, std::size_t len, std::size_t max_pixels) {
    if (len == 0 || !ptr) {
        throw std::invalid_argument("Empty Netpbm input");
    }
    const std::string_view sv(reinterpret_cast<const char*>(ptr), len);
    const auto img = slimcv::io::netpbm_view(sv);
    if (img) {
        if (img->height > max_pixels / img->width) {
            throw std::invalid_argument("Netpbm image exceeds max_pixels");
        }
        std::vector<std::size_t> sh = (img->channels == 3)
            ? std::vector<std::size_t>{img->height, img->width, 3}
            : std::vector<std::size_t>{img->height, img->width};
        WasmArray out(WasmDType::UInt8, sh);
        if (!img->pixels.empty()) {
            std::memcpy(out.bytes.data(), img->pixels.data(), img->pixels.size());
        }
        return out;
    }
    WasmArray ascii_out;
    if (decode_ascii_netpbm(sv, max_pixels, ascii_out)) {
        return ascii_out;
    }
    throw std::invalid_argument("Invalid Netpbm (PGM/PPM) image");
}

WasmArray io_encode_netpbm(std::uintptr_t ptr, int dtype_code, const std::vector<double>& shape_js) {
    auto view = WasmInputView::from_wasm_heap(ptr, dtype_code, shape_js);
    if (view.dtype != WasmDType::UInt8) {
        throw std::invalid_argument("Netpbm encoder requires uint8 image");
    }
    std::size_t h = 0, w = 0, ch = 1;
    if (view.shape.size() == 2) {
        h = view.shape[0];
        w = view.shape[1];
        ch = 1;
    } else if (view.shape.size() == 3 && (view.shape[2] == 1 || view.shape[2] == 3)) {
        h = view.shape[0];
        w = view.shape[1];
        ch = view.shape[2];
    } else {
        throw std::invalid_argument("Netpbm encoder expects 2D grayscale or (H, W, 3) RGB uint8 image");
    }
    const std::string hdr = slimcv::io::netpbm_header(w, h, ch);
    const std::size_t total = hdr.size() + view.n;
    WasmArray out(WasmDType::UInt8, {total});
    std::memcpy(out.bytes.data(), hdr.data(), hdr.size());
    if (view.n > 0) {
        std::memcpy(out.bytes.data() + hdr.size(), view.ptr, view.n);
    }
    return out;
}

WasmArray io_decode_bmp(std::uintptr_t ptr, std::size_t len) {
    if (!ptr || len < 54) {
        throw std::invalid_argument("Invalid BMP header");
    }
    const auto* raw = reinterpret_cast<const std::uint8_t*>(ptr);
    if (raw[0] != 'B' || raw[1] != 'M') {
        throw std::invalid_argument("Not a BMP file");
    }
    const std::uint32_t data_offset = read_le32(raw + 10);
    const std::uint32_t dib_size = read_le32(raw + 14);
    if (dib_size < 40 || data_offset > len) {
        throw std::invalid_argument("Unsupported BMP DIB header");
    }
    const std::int32_t width_i = read_le_i32(raw + 18);
    const std::int32_t height_i = read_le_i32(raw + 22);
    const std::uint16_t planes = read_le16(raw + 26);
    const std::uint16_t bpp = read_le16(raw + 28);
    const std::uint32_t compression = read_le32(raw + 30);
    if (width_i <= 0 || height_i == 0 || planes != 1) {
        throw std::invalid_argument("Invalid BMP dimensions");
    }
    if (compression != 0 && !(compression == 3 && bpp == 32)) {
        throw std::invalid_argument("Only uncompressed BMP is supported");
    }
    const std::size_t w = static_cast<std::size_t>(width_i);
    const std::size_t h = static_cast<std::size_t>(height_i < 0 ? -static_cast<std::int64_t>(height_i) : height_i);
    const DataRowOrder order = height_i > 0 ? DataRowOrder::bottom_up : DataRowOrder::top_down;

    if (bpp != 8 && bpp != 24 && bpp != 32) {
        throw std::invalid_argument("Unsupported BMP bit depth (expected 8, 24, or 32)");
    }
    const std::size_t src_ch = bpp / 8;
    const std::size_t row_bytes = w * src_ch;
    const std::size_t padded_row = ((w * bpp + 31) / 32) * 4;
    if (padded_row > (len - data_offset) / h) {
        throw std::invalid_argument("Truncated BMP pixel data");
    }

    std::vector<std::uint8_t> tight(h * row_bytes);
    if (padded_row == row_bytes) {
        slimcv::copy_data_rows(raw + data_offset, h * row_bytes, tight.data(), h * row_bytes, h, row_bytes, order);
    } else {
        for (std::size_t r = 0; r < h; ++r) {
            const std::size_t src_row = (order == DataRowOrder::bottom_up) ? (h - 1 - r) : r;
            std::memcpy(tight.data() + r * row_bytes, raw + data_offset + src_row * padded_row, row_bytes);
        }
    }

    if (bpp == 8) {
        const std::size_t pal_off = 14 + dib_size;
        const std::uint32_t colors_used = read_le32(raw + 46);
        const std::size_t pal_entries = colors_used == 0 ? 256 : std::min<std::size_t>(colors_used, 256);
        bool is_gray_pal = true;
        if (pal_off + pal_entries * 4 <= data_offset) {
            const std::uint8_t* pal = raw + pal_off;
            for (std::size_t i = 0; i < pal_entries; ++i) {
                if (pal[4 * i] != i || pal[4 * i + 1] != i || pal[4 * i + 2] != i) {
                    is_gray_pal = false;
                    break;
                }
            }
            if (!is_gray_pal) {
                WasmArray out(WasmDType::UInt8, {h, w, 3});
                auto* dst = out.mut_ptr<std::uint8_t>();
                for (std::size_t i = 0; i < h * w; ++i) {
                    const std::size_t idx = std::min<std::size_t>(tight[i], pal_entries - 1);
                    dst[3 * i] = pal[4 * idx + 2];
                    dst[3 * i + 1] = pal[4 * idx + 1];
                    dst[3 * i + 2] = pal[4 * idx];
                }
                return out;
            }
        }
        WasmArray out(WasmDType::UInt8, {h, w});
        std::memcpy(out.bytes.data(), tight.data(), h * w);
        return out;
    }

    WasmArray out(WasmDType::UInt8, {h, w, src_ch});
    auto* dst = out.mut_ptr<std::uint8_t>();
    const std::size_t npix = h * w;
    if (src_ch == 3) {
        for (std::size_t i = 0; i < npix; ++i) {
            dst[3 * i] = tight[3 * i + 2];
            dst[3 * i + 1] = tight[3 * i + 1];
            dst[3 * i + 2] = tight[3 * i];
        }
    } else {
        for (std::size_t i = 0; i < npix; ++i) {
            dst[4 * i] = tight[4 * i + 2];
            dst[4 * i + 1] = tight[4 * i + 1];
            dst[4 * i + 2] = tight[4 * i];
            dst[4 * i + 3] = tight[4 * i + 3];
        }
    }
    return out;
}

WasmArray io_encode_bmp(std::uintptr_t ptr, int dtype_code, const std::vector<double>& shape_js) {
    auto view = WasmInputView::from_wasm_heap(ptr, dtype_code, shape_js);
    if (view.dtype != WasmDType::UInt8) {
        throw std::invalid_argument("BMP encoder requires uint8 image");
    }
    std::size_t h = 0, w = 0, ch = 1;
    if (view.shape.size() == 2) {
        h = view.shape[0];
        w = view.shape[1];
        ch = 1;
    } else if (view.shape.size() == 3 && (view.shape[2] == 1 || view.shape[2] == 3 || view.shape[2] == 4)) {
        h = view.shape[0];
        w = view.shape[1];
        ch = view.shape[2];
    } else {
        throw std::invalid_argument("BMP encoder expects (H, W), (H, W, 3), or (H, W, 4) uint8 image");
    }
    if (h == 0 || w == 0) {
        throw std::invalid_argument("BMP encoder requires nonempty image");
    }
    const std::uint16_t bpp = static_cast<std::uint16_t>(ch * 8);
    const std::size_t pal_bytes = (ch == 1) ? 1024 : 0;
    const std::size_t data_offset = 54 + pal_bytes;
    const std::size_t padded_row = ((w * bpp + 31) / 32) * 4;
    const std::size_t pixel_bytes = padded_row * h;
    const std::size_t total = data_offset + pixel_bytes;

    WasmArray out(WasmDType::UInt8, {total});
    auto* dst = out.mut_ptr<std::uint8_t>();
    std::memset(dst, 0, total);
    dst[0] = 'B';
    dst[1] = 'M';
    write_le32(dst + 2, static_cast<std::uint32_t>(total));
    write_le32(dst + 10, static_cast<std::uint32_t>(data_offset));
    write_le32(dst + 14, 40);
    write_le_i32(dst + 18, static_cast<std::int32_t>(w));
    write_le_i32(dst + 22, static_cast<std::int32_t>(h));
    write_le16(dst + 26, 1);
    write_le16(dst + 28, bpp);
    write_le32(dst + 30, 0);
    write_le32(dst + 34, static_cast<std::uint32_t>(pixel_bytes));
    write_le32(dst + 38, 2835);
    write_le32(dst + 42, 2835);
    if (ch == 1) {
        write_le32(dst + 46, 256);
        for (std::size_t i = 0; i < 256; ++i) {
            dst[54 + 4 * i] = static_cast<std::uint8_t>(i);
            dst[54 + 4 * i + 1] = static_cast<std::uint8_t>(i);
            dst[54 + 4 * i + 2] = static_cast<std::uint8_t>(i);
            dst[54 + 4 * i + 3] = 0;
        }
    }

    const auto* src = view.as_typed<std::uint8_t>();
    for (std::size_t r = 0; r < h; ++r) {
        const std::size_t src_row = h - 1 - r;
        const std::uint8_t* srow = src + src_row * w * ch;
        std::uint8_t* drow = dst + data_offset + r * padded_row;
        if (ch == 1) {
            std::memcpy(drow, srow, w);
        } else if (ch == 3) {
            for (std::size_t c = 0; c < w; ++c) {
                drow[3 * c] = srow[3 * c + 2];
                drow[3 * c + 1] = srow[3 * c + 1];
                drow[3 * c + 2] = srow[3 * c];
            }
        } else {
            for (std::size_t c = 0; c < w; ++c) {
                drow[4 * c] = srow[4 * c + 2];
                drow[4 * c + 1] = srow[4 * c + 1];
                drow[4 * c + 2] = srow[4 * c];
                drow[4 * c + 3] = srow[4 * c + 3];
            }
        }
    }
    return out;
}

bool io_gray_low_contrast(std::uintptr_t ptr, int dtype_code, const std::vector<double>& shape_js) {
    auto view = WasmInputView::from_wasm_heap(ptr, dtype_code, shape_js);
    if (view.n == 0) {
        return false;
    }
    if (view.dtype == WasmDType::Bool) {
        return false;
    }
    if (view.dtype == WasmDType::UInt8 && view.n <= (1u << 26)) {
        const auto bins = slimcv::histogram_u8(view.as_typed<std::uint8_t>(), 1, view.n);
        const auto size = static_cast<std::uint64_t>(view.n);
        auto scaled_pct = [&](std::uint64_t percent) -> std::uint64_t {
            const auto pos = (size - 1) * percent;
            const auto rank = pos / 100;
            const auto frac = pos % 100;
            std::uint64_t below = 0;
            std::size_t val = 0;
            while (below + bins[val] <= rank) {
                below += bins[val++];
            }
            const auto lower = val;
            if (frac != 0 && below + bins[val] == rank + 1) {
                do {
                    ++val;
                } while (bins[val] == 0);
            }
            return lower * (100 - frac) + val * frac;
        };
        const auto span = scaled_pct(99) - scaled_pct(1);
        return span < 1275;
    }
    ContrastView cv{};
    cv.data = view.ptr;
    cv.type = to_pixel_type(view.dtype);
    cv.shape = view.shape;
    cv.strides.resize(view.shape.size());
    std::ptrdiff_t s = static_cast<std::ptrdiff_t>(dtype_size(view.dtype));
    for (std::size_t i = view.shape.size(); i-- > 0;) {
        cv.strides[i] = s;
        s *= static_cast<std::ptrdiff_t>(view.shape[i]);
    }
    const double r_low = static_cast<double>(view.n - 1) * 0.01;
    const double r_high = static_cast<double>(view.n - 1) * 0.99;
    std::array<double, 2> pct{};
    if (!slimcv::contrast_percentiles(cv, {r_low, r_high}, pct)) {
        return false;
    }
    double full_range = 1.0;
    switch (view.dtype) {
        case WasmDType::UInt8: full_range = 255.0; break;
        case WasmDType::Int8: full_range = 255.0; break;
        case WasmDType::UInt16: full_range = 65535.0; break;
        case WasmDType::Int16: full_range = 65535.0; break;
        case WasmDType::UInt32: full_range = 4294967295.0; break;
        case WasmDType::Int32: full_range = 4294967295.0; break;
        case WasmDType::Float32:
        case WasmDType::Float64: full_range = 2.0; break;
        default: full_range = 1.0; break;
    }
    return (pct[1] - pct[0]) < 0.05 * full_range;
}

WasmArray io_concatenate_images(const std::vector<double>& ptrs, int dtype_code, const std::vector<double>& item_shape_js) {
    if (ptrs.empty()) {
        throw std::invalid_argument("concatenate_images requires at least one image");
    }
    const WasmDType dt = static_cast<WasmDType>(dtype_code);
    const auto item_shape = cast_shape(item_shape_js);
    const std::size_t item_elems = checked_numel(item_shape);
    const std::size_t item_size = dtype_size(dt);
    const std::size_t frame_bytes = item_elems * item_size;

    std::vector<std::size_t> out_shape;
    out_shape.reserve(item_shape.size() + 1);
    out_shape.push_back(ptrs.size());
    out_shape.insert(out_shape.end(), item_shape.begin(), item_shape.end());

    WasmArray out(dt, out_shape);
    if (frame_bytes == 0) {
        return out;
    }
    std::vector<std::ptrdiff_t> shapes(item_shape.size());
    std::vector<std::ptrdiff_t> strides(item_shape.size());
    std::ptrdiff_t s = static_cast<std::ptrdiff_t>(item_size);
    for (std::size_t i = item_shape.size(); i-- > 0;) {
        shapes[i] = static_cast<std::ptrdiff_t>(item_shape[i]);
        strides[i] = s;
        s *= shapes[i];
    }
    auto* dst = out.bytes.data();
    for (std::size_t i = 0; i < ptrs.size(); ++i) {
        const auto* src = reinterpret_cast<const void*>(static_cast<std::uintptr_t>(ptrs[i]));
        if (!src) {
            throw std::invalid_argument("Null image pointer in concatenate_images");
        }
        slimcv::io::copy_image(src, dst + i * frame_bytes, shapes.data(), strides.data(), shapes.size(), item_size);
    }
    return out;
}

WasmArray io_read_features(std::uintptr_t ptr, std::size_t len, bool is_surf) {
    if (!ptr || len == 0) {
        throw std::invalid_argument("Empty feature descriptor file");
    }
    const std::string_view text(reinterpret_cast<const char*>(ptr), len);
    const auto layout = slimcv::io::feature_layout(
        text, is_surf ? slimcv::io::FeatureFormat::surf : slimcv::io::FeatureFormat::sift);
    if (!layout) {
        throw std::invalid_argument("Invalid SIFT/SURF feature header");
    }
    const std::size_t total = layout->count * layout->values_per_record;
    WasmArray out(WasmDType::Float64, {layout->count, layout->values_per_record});
    if (total > 0) {
        if (!slimcv::io::read_feature_values(layout->values, out.mut_ptr<double>(), total)) {
            throw std::invalid_argument("Invalid SIFT/SURF feature values");
        }
    }
    return out;
}

WasmArray decoded_gray_f64(const void* data, WasmDType dtype,
                           std::vector<std::size_t> spatial_shape, std::size_t channels) {
    WasmArray out(WasmDType::Float64, std::move(spatial_shape));
    const std::size_t count = out.numel();
    if (!count) return out;
    auto* dst = out.mut_ptr<double>();

    // Composite over white in the same pass as luminance conversion. Both
    // color and opacity use the full sample range, not the observed maximum.
    const auto convert = [&]<class T>(const T* src) {
        if constexpr (std::is_same_v<T, std::uint8_t> || std::is_same_v<T, double>) {
            if (channels == 3) {
                slimcv::rgb2gray_into(src, dst, 1, count);
                return;
            }
        }
        const auto sample = [](T value) -> double {
            if constexpr (std::is_floating_point_v<T>) return value;
            const double scaled = value * (1.0 / std::numeric_limits<T>::max());
            return std::is_signed_v<T> ? std::max(-1.0, scaled) : scaled;
        };
        for (std::size_t i = 0; i < count; ++i, src += channels) {
            const double gray = channels == 2 ? sample(src[0])
                : 0.2125 * sample(src[0]) + 0.7154 * sample(src[1]) + 0.0721 * sample(src[2]);
            if (channels == 3) {
                dst[i] = gray;
            } else {
                const double alpha = sample(src[channels - 1]);
                dst[i] = (1.0 - alpha) + alpha * gray;
            }
        }
    };
    switch (dtype) {
        case WasmDType::UInt8: convert(static_cast<const std::uint8_t*>(data)); break;
        case WasmDType::UInt16: convert(static_cast<const std::uint16_t*>(data)); break;
        case WasmDType::Int16: convert(static_cast<const std::int16_t*>(data)); break;
        case WasmDType::Float32: convert(static_cast<const float*>(data)); break;
        case WasmDType::Float64: convert(static_cast<const double*>(data)); break;
        default: throw std::invalid_argument("Unsupported decoded image dtype");
    }
    return out;
}

WasmArray io_rgb2gray_f64(std::uintptr_t ptr, int dtype_code, const std::vector<double>& shape_js) {
    auto view = WasmInputView::from_wasm_heap(ptr, dtype_code, shape_js);
    if (view.shape.size() != 3 || view.shape[2] < 2 || view.shape[2] > 4) {
        throw std::invalid_argument("io_rgb2gray_f64 expects a GA, RGB, or RGBA image");
    }
    const auto channels = view.shape.back();
    view.shape.pop_back();
    return decoded_gray_f64(view.ptr, view.dtype, std::move(view.shape), channels);
}

// =========================================================================
// DATA bindings
// =========================================================================

WasmArray data_checkerboard() {
    WasmArray out(WasmDType::UInt8, {slimcv::data_checkerboard_rows, slimcv::data_checkerboard_columns});
    if (!slimcv::data_checkerboard_u8_into(out.mut_ptr<std::uint8_t>(), slimcv::data_checkerboard_elements)) {
        throw std::runtime_error("data_checkerboard failed");
    }
    return out;
}

WasmArray data_shepp_logan_phantom() {
    WasmArray out(WasmDType::Float64, {slimcv::data_shepp_logan_phantom_rows, slimcv::data_shepp_logan_phantom_columns});
    if (!slimcv::data_shepp_logan_phantom_f64_into(out.mut_ptr<double>(), slimcv::data_shepp_logan_phantom_elements)) {
        throw std::runtime_error("data_shepp_logan_phantom failed");
    }
    return out;
}

WasmArray data_materialize_asset(std::uintptr_t ptr, std::size_t byte_len, int dtype_code, const std::vector<double>& shape_js) {
    const WasmDType dt = static_cast<WasmDType>(dtype_code);
    const auto shape = cast_shape(shape_js);
    WasmArray out(dt, shape);
    if (out.byte_length() != byte_len) {
        throw std::invalid_argument("Asset byte length does not match shape and dtype");
    }
    if (byte_len > 0) {
        if (!ptr) {
            throw std::invalid_argument("Null asset buffer");
        }
        slimcv::copy_sample_data_into(reinterpret_cast<const void*>(ptr), byte_len, out.bytes.data(), byte_len);
    }
    return out;
}

std::string data_sha256_hex(std::uintptr_t ptr, std::size_t byte_len) {
    const auto* p = byte_len > 0 ? reinterpret_cast<const std::uint8_t*>(ptr) : nullptr;
    if (byte_len > 0 && !p) {
        throw std::invalid_argument("Null buffer for sha256");
    }
    return sha256_bytes(p, byte_len);
}

std::string data_sha512_hex(std::uintptr_t ptr, std::size_t byte_len) {
    const auto* p = byte_len > 0 ? reinterpret_cast<const std::uint8_t*>(ptr) : nullptr;
    if (byte_len > 0 && !p) {
        throw std::invalid_argument("Null buffer for sha512");
    }
    return sha512_bytes(p, byte_len);
}

WasmArray data_binary_blobs_field(std::uintptr_t mask_ptr, const std::vector<double>& shape_js,
                                  double sigma, const std::string& boundary_mode, double volume_fraction) {
    auto view = WasmInputView::from_wasm_heap(mask_ptr, static_cast<int>(WasmDType::Float64), shape_js);
    if (view.shape.empty()) {
        throw std::invalid_argument("binary_blobs requires n_dim >= 1");
    }
    GaussianBorder border = GaussianBorder::nearest;
    if (boundary_mode == "nearest") {
        border = GaussianBorder::nearest;
    } else if (boundary_mode == "wrap") {
        border = GaussianBorder::wrap;
    } else {
        throw std::invalid_argument("Unsupported binary_blobs boundary_mode: " + boundary_mode);
    }

    std::vector<GaussianPass> passes;
    if (sigma > 1e-15) {
        const long long radius_ll = static_cast<long long>(4.0 * sigma + 0.5);
        if (radius_ll < 0 || radius_ll > 100000) {
            throw std::invalid_argument("Invalid Gaussian radius in binary_blobs");
        }
        const std::ptrdiff_t radius = static_cast<std::ptrdiff_t>(radius_ll);
        const std::size_t taps = static_cast<std::size_t>(2 * radius + 1);
        std::vector<double> weights(taps);
        const double inv_2var = -0.5 / (sigma * sigma);
        double sum = 0.0;
        for (std::ptrdiff_t pos = -radius; pos <= radius; ++pos) {
            const double w = std::exp(inv_2var * static_cast<double>(pos) * static_cast<double>(pos));
            weights[static_cast<std::size_t>(radius - pos)] = w;
            sum += w;
        }
        for (double& w : weights) {
            w /= sum;
        }
        passes.reserve(view.shape.size());
        for (std::size_t ax = 0; ax < view.shape.size(); ++ax) {
            passes.push_back(GaussianPass{ax, weights, border, 0.0});
        }
    }

    std::vector<double> field(view.n);
    slimcv::gaussian_nd_into(
        view.ptr, field.data(),
        PixelType::float64, PixelType::float64,
        view.shape, passes, false);

    ContrastView cv{};
    cv.data = field.data();
    cv.type = PixelType::float64;
    cv.shape = view.shape;
    cv.strides.resize(view.shape.size());
    std::ptrdiff_t stride = static_cast<std::ptrdiff_t>(sizeof(double));
    for (std::size_t i = view.shape.size(); i-- > 0;) {
        cv.strides[i] = stride;
        stride *= static_cast<std::ptrdiff_t>(view.shape[i]);
    }
    const double rank = static_cast<double>(view.n - 1) * (1.0 - volume_fraction);
    std::array<double, 2> pct{};
    if (!slimcv::contrast_percentiles(cv, {rank, rank}, pct)) {
        throw std::runtime_error("binary_blobs percentile threshold failed");
    }
    const double threshold = pct[0];

    WasmArray out(WasmDType::Bool, view.shape);
    auto* dst = out.mut_ptr<std::uint8_t>();
    for (std::size_t i = 0; i < view.n; ++i) {
        dst[i] = field[i] >= threshold ? 1 : 0;
    }
    return out;
}

// =========================================================================
// FUTURE bindings
// =========================================================================

std::vector<WasmArray> future_segment_gather_training(
    std::uintptr_t labels_ptr, int labels_dt_code, const std::vector<double>& labels_sh_js,
    std::uintptr_t features_ptr, int features_dt_code, const std::vector<double>& features_sh_js) {
    auto v_lbl = WasmInputView::from_wasm_heap(labels_ptr, labels_dt_code, labels_sh_js);
    auto v_feat = WasmInputView::from_wasm_heap(features_ptr, features_dt_code, features_sh_js);

    if (v_lbl.shape.empty() || v_feat.shape.size() != v_lbl.shape.size() + 1) {
        throw std::invalid_argument("features must have one more dimension than labels");
    }
    for (std::size_t i = 0; i < v_lbl.shape.size(); ++i) {
        if (v_lbl.shape[i] != v_feat.shape[i]) {
            throw std::invalid_argument("labels and features spatial dimensions must match");
        }
    }

    const SegmentLabel kind = to_segment_label(v_lbl.dtype);
    const std::size_t n_pixels = v_lbl.n;
    const std::size_t n_features = v_feat.shape.back();
    const std::size_t feature_bytes = n_features * dtype_size(v_feat.dtype);
    const std::size_t label_bytes = dtype_size(v_lbl.dtype);

    const std::vector<std::size_t> selected = slimcv::segment_positive_indices(v_lbl.ptr, n_pixels, kind);
    const std::size_t sel_count = selected.size();

    WasmArray out_features(v_feat.dtype, {sel_count, n_features});
    WasmArray out_labels(v_lbl.dtype, {sel_count});
    if (sel_count > 0) {
        slimcv::segment_gather_rows(
            selected,
            v_feat.ptr, feature_bytes,
            v_lbl.ptr, label_bytes,
            out_features.bytes.data(), out_labels.bytes.data());
    }
    return {std::move(out_features), std::move(out_labels)};
}

bool future_segment_stamp_polygon(std::uintptr_t out_ptr, const std::vector<double>& out_sh_js,
                                  const std::vector<double>& rows, const std::vector<double>& cols,
                                  int label) {
    const auto shape = cast_shape(out_sh_js);
    if (shape.size() != 2 || rows.size() != cols.size() || !out_ptr) {
        throw std::invalid_argument("Invalid segment_stamp_polygon arguments");
    }
    if (rows.empty()) {
        return true;
    }
    const std::size_t h = shape[0];
    const std::size_t w = shape[1];
    if (h == 0 || w == 0) {
        return true;
    }

    double min_r = rows[0], max_r = rows[0];
    double min_c = cols[0], max_c = cols[0];
    for (std::size_t i = 1; i < rows.size(); ++i) {
        if (rows[i] < min_r) min_r = rows[i];
        if (rows[i] > max_r) max_r = rows[i];
        if (cols[i] < min_c) min_c = cols[i];
        if (cols[i] > max_c) max_c = cols[i];
    }
    const std::array<std::intptr_t, 2> first{
        static_cast<std::intptr_t>(std::max(0.0, std::floor(min_r))),
        static_cast<std::intptr_t>(std::max(0.0, std::floor(min_c)))
    };
    const std::array<std::intptr_t, 2> last{
        std::min(static_cast<std::intptr_t>(h - 1), static_cast<std::intptr_t>(std::ceil(max_r))),
        std::min(static_cast<std::intptr_t>(w - 1), static_cast<std::intptr_t>(std::ceil(max_c)))
    };

    detail::DrawPolygonPlan plan;
    if (!detail::draw_polygon_prepare(
            {rows.data(), cols.data(), rows.size()},
            {first, last},
            plan,
            slimcv::get_num_threads())) {
        return false;
    }
    slimcv::segment_stamp_polygon(
        plan, h, w, static_cast<std::intptr_t>(label),
        reinterpret_cast<std::intptr_t*>(out_ptr));
    return true;
}

WasmArray future_multiscale_basic_features(
    std::uintptr_t img_ptr, int img_dt_code, const std::vector<double>& img_sh_js,
    bool intensity, bool edges, bool texture, const std::vector<double>& sigmas) {
    auto view = WasmInputView::from_wasm_heap(img_ptr, img_dt_code, img_sh_js);
    if (view.shape.size() != 2 && view.shape.size() != 3) {
        throw std::invalid_argument("multiscale_basic_features expects 2D or 3D (H, W, C) image");
    }
    if (sigmas.empty()) {
        throw std::invalid_argument("sigmas must be nonempty");
    }
    const int rows = static_cast<int>(view.shape[0]);
    const int cols = static_cast<int>(view.shape[1]);
    const int channels = (view.shape.size() == 3) ? static_cast<int>(view.shape[2]) : 1;
    const int scales = static_cast<int>(sigmas.size());
    const int per_scale = static_cast<int>(intensity) + static_cast<int>(edges) + 2 * static_cast<int>(texture);
    const std::size_t out_ch = static_cast<std::size_t>(channels) * static_cast<std::size_t>(scales) * static_cast<std::size_t>(per_scale);
    WasmArray out(WasmDType::Float32, {view.shape[0], view.shape[1], out_ch});
    if (view.n == 0 || out_ch == 0) {
        return out;
    }
    const BasicFeatureOptions opts{rows, cols, channels, intensity, edges, texture};
    if (view.dtype == WasmDType::UInt8) {
        slimcv::multiscale_basic_features_into(
            view.as_typed<std::uint8_t>(), opts, sigmas.data(), scales, out.mut_ptr<float>());
    } else if (view.dtype == WasmDType::Float32) {
        slimcv::multiscale_basic_features_into(
            view.as_typed<float>(), opts, sigmas.data(), scales, out.mut_ptr<float>());
    } else if (view.dtype == WasmDType::Float64) {
        slimcv::multiscale_basic_features_into(
            view.as_typed<double>(), opts, sigmas.data(), scales, out.mut_ptr<float>());
    } else {
        auto f64 = view_as_const<double>(view);
        slimcv::multiscale_basic_features_into(
            f64.data(), opts, sigmas.data(), scales, out.mut_ptr<float>());
    }
    return out;
}

} // namespace slimcv::wasm::io_data_future

EMSCRIPTEN_BINDINGS(slimcv_io_data_future) {
    using namespace emscripten;
    using namespace slimcv::wasm::io_data_future;

    function("io_decode_netpbm", &io_decode_netpbm);
    function("io_encode_netpbm", &io_encode_netpbm);
    function("io_decode_bmp", &io_decode_bmp);
    function("io_encode_bmp", &io_encode_bmp);
    function("io_gray_low_contrast", &io_gray_low_contrast);
    function("io_concatenate_images", &io_concatenate_images);
    function("io_read_features", &io_read_features);
    function("io_rgb2gray_f64", &io_rgb2gray_f64);

    function("data_checkerboard", &data_checkerboard);
    function("data_shepp_logan_phantom", &data_shepp_logan_phantom);
    function("data_materialize_asset", &data_materialize_asset);
    function("data_sha256_hex", &data_sha256_hex);
    function("data_sha512_hex", &data_sha512_hex);
    function("data_binary_blobs_field", &data_binary_blobs_field);

    function("future_segment_gather_training", &future_segment_gather_training);
    function("future_segment_stamp_polygon", &future_segment_stamp_polygon);
    function("future_multiscale_basic_features", &future_multiscale_basic_features);
}
