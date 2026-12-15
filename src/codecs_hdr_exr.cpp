#include "slimcv/codecs_tiff_hdr.hpp"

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
#include <vector>

namespace slimcv::io {

namespace {

bool ascii_iequals(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(a[i])) !=
            std::tolower(static_cast<unsigned char>(b[i]))) {
            return false;
        }
    }
    return true;
}

std::size_t checked_mul(std::size_t a, std::size_t b, const char* msg) {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::invalid_argument(msg);
    }
    return a * b;
}

inline std::uint16_t read_le16(const std::uint8_t* p) noexcept {
    return static_cast<std::uint16_t>(p[0]) | (static_cast<std::uint16_t>(p[1]) << 8);
}

inline std::uint32_t read_le32(const std::uint8_t* p) noexcept {
    return static_cast<std::uint32_t>(p[0])
         | (static_cast<std::uint32_t>(p[1]) << 8)
         | (static_cast<std::uint32_t>(p[2]) << 16)
         | (static_cast<std::uint32_t>(p[3]) << 24);
}

inline std::int32_t read_le_i32(const std::uint8_t* p) noexcept {
    const std::uint32_t u = read_le32(p);
    std::int32_t s = 0;
    std::memcpy(&s, &u, sizeof(s));
    return s;
}

inline std::uint64_t read_le64(const std::uint8_t* p) noexcept {
    std::uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<std::uint64_t>(p[i]) << (8 * i);
    }
    return v;
}

inline float read_le_f32(const std::uint8_t* p) noexcept {
    const std::uint32_t u = read_le32(p);
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline void append_le32(std::vector<std::uint8_t>& out, std::uint32_t v) {
    out.push_back(static_cast<std::uint8_t>(v & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((v >> 16) & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((v >> 24) & 0xFFu));
}

inline void append_le_i32(std::vector<std::uint8_t>& out, std::int32_t v) {
    std::uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    append_le32(out, u);
}

inline void append_le_f32(std::vector<std::uint8_t>& out, float f) {
    std::uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    append_le32(out, u);
}

inline void write_le64_at(std::uint8_t* p, std::uint64_t v) noexcept {
    for (int i = 0; i < 8; ++i) {
        p[i] = static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFu);
    }
}

// ---------- Radiance RGBE helpers ----------

inline void rgbe_to_float(std::uint8_t r, std::uint8_t g, std::uint8_t b, std::uint8_t e, float* out) noexcept {
    if (e == 0) {
        out[0] = 0.0f;
        out[1] = 0.0f;
        out[2] = 0.0f;
        return;
    }
    const float scale = std::ldexp(1.0f, static_cast<int>(e) - (128 + 8));
    out[0] = static_cast<float>(r) * scale;
    out[1] = static_cast<float>(g) * scale;
    out[2] = static_cast<float>(b) * scale;
}

inline void float_to_rgbe(double r, double g, double b, std::uint8_t* out) {
    if (!std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b)) {
        throw std::invalid_argument("encode_hdr requires finite pixel values");
    }
    const double cr = (r > 0.0) ? r : 0.0;
    const double cg = (g > 0.0) ? g : 0.0;
    const double cb = (b > 0.0) ? b : 0.0;
    const double v = std::max({cr, cg, cb});
    if (v < 1e-32) {
        out[0] = 0;
        out[1] = 0;
        out[2] = 0;
        out[3] = 0;
        return;
    }
    int exp = 0;
    const double mant = std::frexp(v, &exp);
    const int biased_exp = exp + 128;
    if (biased_exp <= 0) {
        out[0] = 0;
        out[1] = 0;
        out[2] = 0;
        out[3] = 0;
        return;
    }
    if (biased_exp > 255) {
        // Clamp to maximum representable RGBE value
        const double max_v = std::ldexp(255.0, 255 - 136);
        const double scale_clamp = 255.0 / max_v;
        out[0] = static_cast<std::uint8_t>(std::clamp(std::floor(cr * scale_clamp + 0.5), 0.0, 255.0));
        out[1] = static_cast<std::uint8_t>(std::clamp(std::floor(cg * scale_clamp + 0.5), 0.0, 255.0));
        out[2] = static_cast<std::uint8_t>(std::clamp(std::floor(cb * scale_clamp + 0.5), 0.0, 255.0));
        out[3] = 255;
        return;
    }
    const double scale = (mant * 256.0) / v;
    out[0] = static_cast<std::uint8_t>(std::clamp(std::floor(cr * scale + 0.5), 0.0, 255.0));
    out[1] = static_cast<std::uint8_t>(std::clamp(std::floor(cg * scale + 0.5), 0.0, 255.0));
    out[2] = static_cast<std::uint8_t>(std::clamp(std::floor(cb * scale + 0.5), 0.0, 255.0));
    out[3] = static_cast<std::uint8_t>(biased_exp);
}

void encode_hdr_rle_plane(const std::uint8_t* src, std::size_t len, std::vector<std::uint8_t>& out) {
    std::size_t i = 0;
    while (i < len) {
        if (i + 3 < len &&
            src[i] == src[i + 1] &&
            src[i] == src[i + 2] &&
            src[i] == src[i + 3]) {
            std::size_t run = 4;
            while (i + run < len && run < 127 && src[i + run] == src[i]) {
                ++run;
            }
            out.push_back(static_cast<std::uint8_t>(128 + run));
            out.push_back(src[i]);
            i += run;
        } else {
            const std::size_t lit_start = i;
            std::size_t lit = 0;
            while (i < len && lit < 128) {
                if (i + 3 < len &&
                    src[i] == src[i + 1] &&
                    src[i] == src[i + 2] &&
                    src[i] == src[i + 3]) {
                    break;
                }
                ++i;
                ++lit;
            }
            out.push_back(static_cast<std::uint8_t>(lit));
            out.insert(out.end(), src + lit_start, src + lit_start + lit);
        }
    }
}

bool read_hdr_line(const std::uint8_t* data, std::size_t size, std::size_t& pos, std::string_view& line) {
    if (pos >= size) {
        return false;
    }
    const std::size_t start = pos;
    while (pos < size && data[pos] != '\n') {
        ++pos;
    }
    if (pos >= size) {
        return false;
    }
    std::size_t end = pos;
    if (end > start && data[end - 1] == '\r') {
        --end;
    }
    ++pos; // skip '\n'
    line = std::string_view(reinterpret_cast<const char*>(data + start), end - start);
    return true;
}

bool parse_uint_token(std::string_view sv, std::size_t& out) noexcept {
    if (sv.empty()) return false;
    std::size_t val = 0;
    const auto res = std::from_chars(sv.data(), sv.data() + sv.size(), val);
    if (res.ec != std::errc{} || res.ptr != sv.data() + sv.size()) {
        return false;
    }
    out = val;
    return true;
}

// ---------- OpenEXR helpers ----------

std::string_view read_cstr(const std::uint8_t* data, std::size_t size, std::size_t& pos) {
    const std::size_t start = pos;
    while (pos < size && data[pos] != 0) {
        ++pos;
    }
    if (pos >= size) {
        throw std::invalid_argument("Truncated null-terminated string in OpenEXR header");
    }
    const std::string_view sv(reinterpret_cast<const char*>(data + start), pos - start);
    ++pos; // consume NUL
    return sv;
}

void append_cstr(std::vector<std::uint8_t>& out, std::string_view sv) {
    out.insert(out.end(), sv.begin(), sv.end());
    out.push_back(0);
}

std::vector<std::uint8_t> exr_rle_uncompress_scanline(
    const std::uint8_t* src,
    std::size_t src_len,
    std::size_t expected_len) {
    std::vector<std::uint8_t> tmp;
    tmp.reserve(expected_len);

    std::size_t pos = 0;
    while (pos < src_len) {
        const auto count_signed = static_cast<std::int8_t>(src[pos++]);
        if (count_signed < 0) {
            const std::size_t count = static_cast<std::size_t>(-static_cast<int>(count_signed));
            if (pos + count > src_len) {
                throw std::invalid_argument("Truncated OpenEXR RLE literal run");
            }
            if (tmp.size() + count > expected_len) {
                throw std::invalid_argument("OpenEXR RLE output exceeds scanline byte size");
            }
            tmp.insert(tmp.end(), src + pos, src + pos + count);
            pos += count;
        } else {
            const std::size_t count = static_cast<std::size_t>(count_signed) + 1;
            if (pos >= src_len) {
                throw std::invalid_argument("Truncated OpenEXR RLE repeat run");
            }
            if (tmp.size() + count > expected_len) {
                throw std::invalid_argument("OpenEXR RLE output exceeds scanline byte size");
            }
            const std::uint8_t val = src[pos++];
            tmp.insert(tmp.end(), count, val);
        }
    }

    if (tmp.size() != expected_len) {
        throw std::invalid_argument("Truncated OpenEXR RLE scanline");
    }

    // Undo horizontal byte difference predictor (offset 128)
    for (std::size_t i = 1; i < expected_len; ++i) {
        const int d = static_cast<int>(tmp[i - 1]) + static_cast<int>(tmp[i]) - 128;
        tmp[i] = static_cast<std::uint8_t>(d & 0xFF);
    }

    // Undo byte-interleaving (even bytes in first half, odd bytes in second half)
    std::vector<std::uint8_t> out(expected_len);
    const std::uint8_t* t1 = tmp.data();
    const std::uint8_t* t2 = tmp.data() + (expected_len + 1) / 2;
    std::size_t k = 0;
    while (k < expected_len) {
        out[k++] = *t1++;
        if (k < expected_len) {
            out[k++] = *t2++;
        }
    }
    return out;
}

std::vector<std::uint8_t> exr_rle_compress_scanline(const std::uint8_t* src, std::size_t len) {
    // Step 1: reorder bytes (even -> first half, odd -> second half)
    std::vector<std::uint8_t> tmp(len);
    std::uint8_t* t1 = tmp.data();
    std::uint8_t* t2 = tmp.data() + (len + 1) / 2;
    std::size_t k = 0;
    while (k < len) {
        *t1++ = src[k++];
        if (k < len) {
            *t2++ = src[k++];
        }
    }

    // Step 2: byte horizontal difference with 128 bias (in-place from back to front)
    for (std::size_t i = len; i-- > 1;) {
        const int d = static_cast<int>(tmp[i]) - static_cast<int>(tmp[i - 1]) + 128;
        tmp[i] = static_cast<std::uint8_t>(d & 0xFF);
    }

    // Step 3: OpenEXR PackBits RLE (count >= 0 => repeat count+1; count < 0 => literal -count)
    std::vector<std::uint8_t> out;
    out.reserve(len);
    std::size_t i = 0;
    while (i < len) {
        if (i + 2 < len && tmp[i] == tmp[i + 1] && tmp[i] == tmp[i + 2]) {
            std::size_t run = 3;
            while (i + run < len && run < 127 && tmp[i + run] == tmp[i]) {
                ++run;
            }
            out.push_back(static_cast<std::uint8_t>(static_cast<std::int8_t>(run - 1)));
            out.push_back(tmp[i]);
            i += run;
        } else {
            const std::size_t lit_start = i;
            std::size_t lit = 0;
            while (i < len && lit < 127) {
                if (i + 2 < len && tmp[i] == tmp[i + 1] && tmp[i] == tmp[i + 2]) {
                    break;
                }
                ++i;
                ++lit;
            }
            out.push_back(static_cast<std::uint8_t>(static_cast<std::int8_t>(-static_cast<int>(lit))));
            out.insert(out.end(), tmp.begin() + static_cast<std::ptrdiff_t>(lit_start),
                       tmp.begin() + static_cast<std::ptrdiff_t>(lit_start + lit));
        }
    }

    if (out.size() >= len) {
        return std::vector<std::uint8_t>(src, src + len);
    }
    return out;
}

} // namespace

// ---------- IEEE 754 binary16 <-> binary32 ----------

std::uint16_t float32_to_float16(float value) noexcept {
    std::uint32_t u = 0;
    std::memcpy(&u, &value, sizeof(u));
    const std::uint16_t sign = static_cast<std::uint16_t>((u >> 16) & 0x8000u);
    const std::uint32_t abs_u = u & 0x7FFFFFFFu;

    // NaN
    if (abs_u > 0x7F800000u) {
        std::uint16_t nan_mant = static_cast<std::uint16_t>((abs_u >> 13) & 0x03FFu);
        if (nan_mant == 0) {
            nan_mant = 1;
        }
        return static_cast<std::uint16_t>(sign | 0x7E00u | nan_mant);
    }
    // Overflow / Inf (>= 65520.0f rounds to Inf)
    if (abs_u >= 0x477FF000u) {
        return static_cast<std::uint16_t>(sign | 0x7C00u);
    }
    // Subnormal or underflow (< 2^-14)
    if (abs_u < 0x38800000u) {
        if (abs_u < 0x33000000u) {
            return sign;
        }
        const std::uint32_t exp = abs_u >> 23;
        const std::uint32_t mant = (abs_u & 0x007FFFFFu) | 0x00800000u;
        const std::uint32_t shift = 126u - exp;
        const std::uint32_t half_bit = 1u << (shift - 1u);
        const std::uint32_t mask = (1u << shift) - 1u;
        const std::uint32_t rem = mant & mask;
        std::uint32_t res = mant >> shift;
        if (rem > half_bit || (rem == half_bit && (res & 1u) != 0u)) {
            ++res;
        }
        return static_cast<std::uint16_t>(sign | res);
    }
    // Normalized half
    std::uint32_t h = (abs_u - 0x38000000u) >> 13;
    const std::uint32_t rem = abs_u & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u) != 0u)) {
        ++h;
    }
    return static_cast<std::uint16_t>(sign | h);
}

float float16_to_float32(std::uint16_t bits) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(bits & 0x8000u) << 16;
    const std::uint32_t exp = (bits >> 10) & 0x1Fu;
    const std::uint32_t mant = bits & 0x03FFu;
    std::uint32_t u = 0;

    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            std::uint32_t m = mant;
            std::uint32_t e = 113u; // 127 - 15 + 1
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            u = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        if (mant == 0) {
            u = sign | 0x7F800000u;
        } else {
            u = sign | 0x7FC00000u | (mant << 13);
        }
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }

    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

// ---------- Radiance RGBE (.hdr) ----------

DecodedHdr decode_hdr(const std::uint8_t* bytes, std::size_t size) {
    if (!bytes || size < 11) {
        throw std::invalid_argument("Invalid or truncated Radiance HDR buffer");
    }

    std::size_t pos = 0;
    std::string_view line;
    if (!read_hdr_line(bytes, size, pos, line)) {
        throw std::invalid_argument("Truncated Radiance HDR header");
    }
    if (!line.starts_with("#?RADIANCE") && !line.starts_with("#?RGBE")) {
        throw std::invalid_argument("Invalid Radiance HDR magic header (expected #?RADIANCE or #?RGBE)");
    }

    bool saw_format = false;
    bool valid_format = false;
    while (true) {
        if (!read_hdr_line(bytes, size, pos, line)) {
            throw std::invalid_argument("Truncated Radiance HDR header before empty line");
        }
        if (line.empty()) {
            break;
        }
        if (line.front() == '#') {
            continue;
        }
        if (line.starts_with("FORMAT=")) {
            saw_format = true;
            const std::string_view fmt = line.substr(7);
            valid_format = (fmt == "32-bit_rle_rgbe");
        }
    }
    if (saw_format && !valid_format) {
        throw std::invalid_argument("Unsupported Radiance HDR FORMAT (expected 32-bit_rle_rgbe)");
    }

    if (!read_hdr_line(bytes, size, pos, line)) {
        throw std::invalid_argument("Missing Radiance HDR resolution line");
    }

    // Parse orientation and dimensions, e.g. "-Y 512 +X 1024"
    std::array<std::string_view, 4> tokens{};
    std::size_t tok_idx = 0;
    std::size_t cur = 0;
    while (cur < line.size() && tok_idx < 4) {
        while (cur < line.size() && std::isspace(static_cast<unsigned char>(line[cur]))) {
            ++cur;
        }
        if (cur >= line.size()) break;
        const std::size_t t0 = cur;
        while (cur < line.size() && !std::isspace(static_cast<unsigned char>(line[cur]))) {
            ++cur;
        }
        tokens[tok_idx++] = line.substr(t0, cur - t0);
    }
    while (cur < line.size() && std::isspace(static_cast<unsigned char>(line[cur]))) {
        ++cur;
    }
    if (tok_idx != 4 || cur != line.size()) {
        throw std::invalid_argument("Malformed Radiance HDR resolution string");
    }

    bool flip_y = false;
    bool flip_x = false;
    if (tokens[0] == "-Y") {
        flip_y = false;
    } else if (tokens[0] == "+Y") {
        flip_y = true;
    } else {
        throw std::invalid_argument("Unsupported Radiance HDR Y orientation (expected -Y or +Y)");
    }
    if (tokens[2] == "+X") {
        flip_x = false;
    } else if (tokens[2] == "-X") {
        flip_x = true;
    } else {
        throw std::invalid_argument("Unsupported Radiance HDR X orientation (expected +X or -X)");
    }

    std::size_t height = 0;
    std::size_t width = 0;
    if (!parse_uint_token(tokens[1], height) || !parse_uint_token(tokens[3], width) ||
        height == 0 || width == 0) {
        throw std::invalid_argument("Invalid Radiance HDR dimensions");
    }

    const std::size_t npix = checked_mul(height, width, "Radiance HDR pixel count overflow");
    const std::size_t total_floats = checked_mul(npix, 3, "Radiance HDR float count overflow");

    DecodedHdr res;
    res.height = height;
    res.width = width;
    res.data.resize(total_floats);

    std::vector<std::uint8_t> scanline(width * 4);
    for (std::size_t row = 0; row < height; ++row) {
        if (pos + 4 > size) {
            throw std::invalid_argument("Truncated Radiance HDR scanline");
        }
        const std::uint8_t b0 = bytes[pos];
        const std::uint8_t b1 = bytes[pos + 1];
        const std::uint8_t b2 = bytes[pos + 2];
        const std::uint8_t b3 = bytes[pos + 3];

        const bool is_new_rle =
            (width >= 8 && width <= 32767) &&
            (b0 == 2 && b1 == 2 && (b2 & 0x80u) == 0u) &&
            (((static_cast<std::size_t>(b2) << 8) | static_cast<std::size_t>(b3)) == width);

        if (!is_new_rle) {
            const std::size_t raw_bytes = checked_mul(width, 4, "Radiance HDR scanline byte overflow");
            if (pos + raw_bytes > size) {
                throw std::invalid_argument("Truncated uncompressed Radiance HDR scanline");
            }
            for (std::size_t x = 0; x < width; ++x) {
                scanline[x] = bytes[pos + 4 * x];
                scanline[width + x] = bytes[pos + 4 * x + 1];
                scanline[2 * width + x] = bytes[pos + 4 * x + 2];
                scanline[3 * width + x] = bytes[pos + 4 * x + 3];
            }
            pos += raw_bytes;
        } else {
            pos += 4;
            for (std::size_t ch = 0; ch < 4; ++ch) {
                std::uint8_t* dst_plane = scanline.data() + ch * width;
                std::size_t x = 0;
                while (x < width) {
                    if (pos >= size) {
                        throw std::invalid_argument("Truncated Radiance HDR RLE stream");
                    }
                    const std::uint8_t code = bytes[pos++];
                    if (code > 128) {
                        const std::size_t count = static_cast<std::size_t>(code) - 128;
                        if (pos >= size || x + count > width) {
                            throw std::invalid_argument("Corrupt or overflowing Radiance HDR RLE run");
                        }
                        const std::uint8_t val = bytes[pos++];
                        std::fill_n(dst_plane + x, count, val);
                        x += count;
                    } else {
                        const std::size_t count = static_cast<std::size_t>(code);
                        if (count == 0 || pos + count > size || x + count > width) {
                            throw std::invalid_argument("Corrupt or overflowing Radiance HDR RLE literal");
                        }
                        std::memcpy(dst_plane + x, bytes + pos, count);
                        pos += count;
                        x += count;
                    }
                }
            }
        }

        const std::size_t dst_y = flip_y ? (height - 1 - row) : row;
        float* dst_row = res.data.data() + dst_y * width * 3;
        for (std::size_t x = 0; x < width; ++x) {
            const std::size_t dst_x = flip_x ? (width - 1 - x) : x;
            rgbe_to_float(
                scanline[x],
                scanline[width + x],
                scanline[2 * width + x],
                scanline[3 * width + x],
                dst_row + dst_x * 3);
        }
    }

    return res;
}

std::vector<std::uint8_t> encode_hdr(
    const void* pixels,
    PixelType dtype,
    std::size_t height,
    std::size_t width) {
    if (!pixels) {
        throw std::invalid_argument("encode_hdr received null pixel pointer");
    }
    if (height == 0 || width == 0) {
        throw std::invalid_argument("encode_hdr requires non-empty dimensions");
    }
    if (dtype != PixelType::float32 && dtype != PixelType::float64) {
        throw std::invalid_argument("encode_hdr supports float32 or float64 RGB images");
    }
    const std::size_t npix = checked_mul(height, width, "encode_hdr pixel count overflow");
    (void)checked_mul(npix, 3, "encode_hdr element count overflow");

    const std::string header =
        "#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y " +
        std::to_string(height) + " +X " + std::to_string(width) + "\n";

    std::vector<std::uint8_t> out;
    out.reserve(header.size() + npix * 4);
    out.insert(out.end(), header.begin(), header.end());

    const bool use_rle = (width >= 8 && width <= 32767);
    std::vector<std::uint8_t> planes(width * 4);
    std::uint8_t rgbe[4]{};

    const auto* f32 = (dtype == PixelType::float32) ? static_cast<const float*>(pixels) : nullptr;
    const auto* f64 = (dtype == PixelType::float64) ? static_cast<const double*>(pixels) : nullptr;

    for (std::size_t y = 0; y < height; ++y) {
        const std::size_t row_off = y * width * 3;
        if (!use_rle) {
            for (std::size_t x = 0; x < width; ++x) {
                const std::size_t idx = row_off + x * 3;
                const double r = f32 ? static_cast<double>(f32[idx]) : f64[idx];
                const double g = f32 ? static_cast<double>(f32[idx + 1]) : f64[idx + 1];
                const double b = f32 ? static_cast<double>(f32[idx + 2]) : f64[idx + 2];
                float_to_rgbe(r, g, b, rgbe);
                out.insert(out.end(), rgbe, rgbe + 4);
            }
        } else {
            for (std::size_t x = 0; x < width; ++x) {
                const std::size_t idx = row_off + x * 3;
                const double r = f32 ? static_cast<double>(f32[idx]) : f64[idx];
                const double g = f32 ? static_cast<double>(f32[idx + 1]) : f64[idx + 1];
                const double b = f32 ? static_cast<double>(f32[idx + 2]) : f64[idx + 2];
                float_to_rgbe(r, g, b, rgbe);
                planes[x] = rgbe[0];
                planes[width + x] = rgbe[1];
                planes[2 * width + x] = rgbe[2];
                planes[3 * width + x] = rgbe[3];
            }
            out.push_back(2);
            out.push_back(2);
            out.push_back(static_cast<std::uint8_t>((width >> 8) & 0xFFu));
            out.push_back(static_cast<std::uint8_t>(width & 0xFFu));
            for (std::size_t ch = 0; ch < 4; ++ch) {
                encode_hdr_rle_plane(planes.data() + ch * width, width, out);
            }
        }
    }

    return out;
}

// ---------- OpenEXR (.exr) ----------

ExrPixelType parse_exr_pixel_type(std::string_view name) {
    if (ascii_iequals(name, "half") || ascii_iequals(name, "float16")) {
        return ExrPixelType::half;
    }
    if (ascii_iequals(name, "float") || ascii_iequals(name, "float32")) {
        return ExrPixelType::float32;
    }
    throw std::invalid_argument("Unsupported OpenEXR pixel_type (expected 'half' or 'float')");
}

ExrCompression parse_exr_compression(std::string_view name) {
    if (ascii_iequals(name, "none") || ascii_iequals(name, "no")) {
        return ExrCompression::none;
    }
    if (ascii_iequals(name, "rle")) {
        return ExrCompression::rle;
    }
    throw std::invalid_argument("Unsupported OpenEXR compression (expected 'none' or 'rle')");
}

DecodedExr decode_exr(const std::uint8_t* bytes, std::size_t size) {
    if (!bytes || size < 16) {
        throw std::invalid_argument("Invalid or truncated OpenEXR buffer");
    }
    // Magic 0x01312f76 (little-endian) => bytes 0x76, 0x2f, 0x31, 0x01
    if (bytes[0] != 0x76u || bytes[1] != 0x2Fu || bytes[2] != 0x31u || bytes[3] != 0x01u) {
        throw std::invalid_argument("Invalid OpenEXR magic number");
    }
    const std::uint32_t version_field = read_le32(bytes + 4);
    const std::uint32_t version = version_field & 0xFFu;
    const std::uint32_t flags = version_field & ~0xFFu;
    if (version != 2u) {
        throw std::invalid_argument("Unsupported OpenEXR format version");
    }
    if ((flags & (0x200u | 0x800u | 0x1000u)) != 0u) {
        throw std::invalid_argument("Only single-part scanline OpenEXR images are supported");
    }

    struct ExrChannelInfo {
        std::string name;
        std::uint32_t pixel_type = 1;
        std::size_t elem_bytes = 2;
        std::size_t out_slot = 0;
    };

    std::size_t pos = 8;
    std::vector<ExrChannelInfo> chlist;
    std::uint8_t compression = 0;
    bool has_channels = false;
    bool has_compression = false;
    bool has_data_window = false;
    std::int32_t x_min = 0, y_min = 0, x_max = -1, y_max = -1;

    while (true) {
        if (pos >= size) {
            throw std::invalid_argument("Truncated OpenEXR header");
        }
        if (bytes[pos] == 0) {
            ++pos;
            break;
        }
        const std::string_view attr_name = read_cstr(bytes, size, pos);
        const std::string_view attr_type = read_cstr(bytes, size, pos);
        if (pos + 4 > size) {
            throw std::invalid_argument("Truncated OpenEXR attribute size");
        }
        const std::int32_t attr_size_i = read_le_i32(bytes + pos);
        pos += 4;
        if (attr_size_i < 0) {
            throw std::invalid_argument("Negative OpenEXR attribute size");
        }
        const std::size_t attr_size = static_cast<std::size_t>(attr_size_i);
        if (attr_size > size - pos) {
            throw std::invalid_argument("Truncated OpenEXR attribute payload");
        }
        const std::size_t attr_end = pos + attr_size;

        if (attr_name == "channels" && attr_type == "chlist") {
            has_channels = true;
            std::size_t cpos = pos;
            while (cpos < attr_end) {
                if (bytes[cpos] == 0) {
                    ++cpos;
                    break;
                }
                const std::string_view ch_name = read_cstr(bytes, attr_end, cpos);
                if (cpos + 16 > attr_end) {
                    throw std::invalid_argument("Truncated OpenEXR channel descriptor");
                }
                const std::uint32_t ptype = read_le32(bytes + cpos);
                const std::int32_t xsamp = read_le_i32(bytes + cpos + 8);
                const std::int32_t ysamp = read_le_i32(bytes + cpos + 12);
                cpos += 16;
                if (xsamp != 1 || ysamp != 1) {
                    throw std::invalid_argument("Subsampled OpenEXR channels are not supported");
                }
                std::size_t ebytes = 0;
                if (ptype == 0 || ptype == 2) {
                    ebytes = 4;
                } else if (ptype == 1) {
                    ebytes = 2;
                } else {
                    throw std::invalid_argument("Unsupported OpenEXR channel pixel type");
                }
                chlist.push_back(ExrChannelInfo{std::string(ch_name), ptype, ebytes, 0});
            }
            if (cpos != attr_end) {
                throw std::invalid_argument("Malformed OpenEXR chlist attribute");
            }
        } else if (attr_name == "compression" && attr_type == "compression") {
            if (attr_size != 1) {
                throw std::invalid_argument("Invalid OpenEXR compression attribute size");
            }
            compression = bytes[pos];
            has_compression = true;
        } else if (attr_name == "dataWindow" && attr_type == "box2i") {
            if (attr_size != 16) {
                throw std::invalid_argument("Invalid OpenEXR dataWindow attribute size");
            }
            x_min = read_le_i32(bytes + pos);
            y_min = read_le_i32(bytes + pos + 4);
            x_max = read_le_i32(bytes + pos + 8);
            y_max = read_le_i32(bytes + pos + 12);
            has_data_window = true;
        } else if (attr_name == "displayWindow" && attr_type == "box2i") {
            if (attr_size != 16) {
                throw std::invalid_argument("Invalid OpenEXR displayWindow attribute size");
            }
        } else if (attr_name == "lineOrder" && attr_type == "lineOrder") {
            if (attr_size != 1 || bytes[pos] > 2) {
                throw std::invalid_argument("Invalid OpenEXR lineOrder attribute");
            }
        }

        pos = attr_end;
    }

    if (!has_channels || !has_compression || !has_data_window) {
        throw std::invalid_argument("OpenEXR missing required header attributes (channels, compression, dataWindow)");
    }
    if (compression != 0 && compression != 1) {
        throw std::invalid_argument("Unsupported OpenEXR compression (only NONE=0 and RLE=1 are supported)");
    }
    if (x_max < x_min || y_max < y_min) {
        throw std::invalid_argument("Invalid OpenEXR dataWindow bounds");
    }

    const std::int64_t width_i64 = static_cast<std::int64_t>(x_max) - static_cast<std::int64_t>(x_min) + 1;
    const std::int64_t height_i64 = static_cast<std::int64_t>(y_max) - static_cast<std::int64_t>(y_min) + 1;
    if (width_i64 <= 0 || height_i64 <= 0) {
        throw std::invalid_argument("Invalid OpenEXR dimensions");
    }
    const std::size_t width = static_cast<std::size_t>(width_i64);
    const std::size_t height = static_cast<std::size_t>(height_i64);

    // Validate and map channel names to output slots (Y -> 1ch; RGB -> 3ch; RGBA -> 4ch)
    std::size_t out_channels = 0;
    if (chlist.size() == 1 && chlist[0].name == "Y") {
        out_channels = 1;
        chlist[0].out_slot = 0;
    } else if (chlist.size() == 3 || chlist.size() == 4) {
        out_channels = chlist.size();
        std::array<bool, 4> seen{};
        for (auto& ch : chlist) {
            if (ch.name == "R") {
                ch.out_slot = 0;
            } else if (ch.name == "G") {
                ch.out_slot = 1;
            } else if (ch.name == "B") {
                ch.out_slot = 2;
            } else if (ch.name == "A" && out_channels == 4) {
                ch.out_slot = 3;
            } else {
                throw std::invalid_argument("Unsupported OpenEXR channel name (expected Y, RGB, or RGBA)");
            }
            if (seen[ch.out_slot]) {
                throw std::invalid_argument("Duplicate channel in OpenEXR chlist");
            }
            seen[ch.out_slot] = true;
        }
        for (std::size_t c = 0; c < out_channels; ++c) {
            if (!seen[c]) {
                throw std::invalid_argument("Incomplete RGB/RGBA channel set in OpenEXR chlist");
            }
        }
    } else {
        throw std::invalid_argument("Unsupported OpenEXR channel count (expected 1=Y, 3=RGB, or 4=RGBA)");
    }

    std::size_t bytes_per_pixel = 0;
    for (const auto& ch : chlist) {
        bytes_per_pixel += ch.elem_bytes;
    }
    const std::size_t scanline_bytes = checked_mul(width, bytes_per_pixel, "OpenEXR scanline byte count overflow");
    const std::size_t offset_table_bytes = checked_mul(height, 8, "OpenEXR offset table overflow");
    if (offset_table_bytes > size - pos) {
        throw std::invalid_argument("Truncated OpenEXR scanline offset table");
    }

    const std::size_t total_pixels = checked_mul(height, width, "OpenEXR pixel count overflow");
    const std::size_t total_floats = checked_mul(total_pixels, out_channels, "OpenEXR output size overflow");

    DecodedExr res;
    res.height = height;
    res.width = width;
    res.channels = out_channels;
    res.data.resize(total_floats);

    std::vector<bool> row_seen(height, false);
    std::vector<std::uint8_t> raw_line;

    for (std::size_t s = 0; s < height; ++s) {
        const std::uint64_t chunk_off_u64 = read_le64(bytes + pos + s * 8);
        if (chunk_off_u64 > size || chunk_off_u64 + 8 > size) {
            throw std::invalid_argument("OpenEXR scanline offset out of bounds");
        }
        const std::size_t chunk_off = static_cast<std::size_t>(chunk_off_u64);
        const std::int32_t chunk_y = read_le_i32(bytes + chunk_off);
        const std::int32_t data_size_i = read_le_i32(bytes + chunk_off + 4);
        if (chunk_y < y_min || chunk_y > y_max) {
            throw std::invalid_argument("OpenEXR scanline y coordinate out of dataWindow range");
        }
        if (data_size_i < 0) {
            throw std::invalid_argument("Negative OpenEXR scanline data size");
        }
        const std::size_t data_size = static_cast<std::size_t>(data_size_i);
        if (data_size > size - (chunk_off + 8)) {
            throw std::invalid_argument("Truncated OpenEXR scanline chunk data");
        }

        const std::size_t row = static_cast<std::size_t>(
            static_cast<std::int64_t>(chunk_y) - static_cast<std::int64_t>(y_min));
        if (row_seen[row]) {
            throw std::invalid_argument("Duplicate OpenEXR scanline y coordinate");
        }
        row_seen[row] = true;

        const std::uint8_t* payload = bytes + chunk_off + 8;
        const std::uint8_t* line_ptr = nullptr;
        if (compression == 0) {
            if (data_size != scanline_bytes) {
                throw std::invalid_argument("OpenEXR uncompressed scanline size mismatch");
            }
            line_ptr = payload;
        } else {
            if (data_size == scanline_bytes) {
                line_ptr = payload;
            } else if (data_size < scanline_bytes) {
                raw_line = exr_rle_uncompress_scanline(payload, data_size, scanline_bytes);
                line_ptr = raw_line.data();
            } else {
                throw std::invalid_argument("OpenEXR RLE scanline exceeds uncompressed size");
            }
        }

        float* dst_row = res.data.data() + row * width * out_channels;
        std::size_t line_off = 0;
        for (const auto& ch : chlist) {
            const std::size_t ch_bytes = width * ch.elem_bytes;
            const std::uint8_t* ch_src = line_ptr + line_off;
            const std::size_t slot = ch.out_slot;
            if (ch.pixel_type == 1) {
                for (std::size_t x = 0; x < width; ++x) {
                    const std::uint16_t hbits = read_le16(ch_src + x * 2);
                    dst_row[x * out_channels + slot] = float16_to_float32(hbits);
                }
            } else if (ch.pixel_type == 2) {
                for (std::size_t x = 0; x < width; ++x) {
                    dst_row[x * out_channels + slot] = read_le_f32(ch_src + x * 4);
                }
            } else {
                for (std::size_t x = 0; x < width; ++x) {
                    dst_row[x * out_channels + slot] = static_cast<float>(read_le32(ch_src + x * 4));
                }
            }
            line_off += ch_bytes;
        }
    }

    return res;
}

std::vector<std::uint8_t> encode_exr(
    const void* pixels,
    PixelType dtype,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    ExrPixelType pixel_type,
    ExrCompression compression) {
    if (!pixels) {
        throw std::invalid_argument("encode_exr received null pixel pointer");
    }
    if (height == 0 || width == 0) {
        throw std::invalid_argument("encode_exr requires non-empty dimensions");
    }
    if (channels != 1 && channels != 3 && channels != 4) {
        throw std::invalid_argument("encode_exr supports 1 (Y), 3 (RGB), or 4 (RGBA) channels");
    }
    if (dtype != PixelType::float32 && dtype != PixelType::float64) {
        throw std::invalid_argument("encode_exr supports float32 or float64 images");
    }
    if (pixel_type != ExrPixelType::half && pixel_type != ExrPixelType::float32) {
        throw std::invalid_argument("encode_exr pixel_type must be 'half' or 'float'");
    }
    if (height > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) ||
        width > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("OpenEXR dimensions exceed int32 range");
    }

    const std::size_t npix = checked_mul(height, width, "encode_exr pixel count overflow");
    (void)checked_mul(npix, channels, "encode_exr element count overflow");

    // Alphabetically sorted channels per OpenEXR specification:
    // 1ch -> ["Y"], 3ch -> ["B","G","R"], 4ch -> ["A","B","G","R"]
    struct OutChannel {
        const char* name;
        std::size_t src_idx;
    };
    std::vector<OutChannel> out_ch;
    if (channels == 1) {
        out_ch.push_back({"Y", 0});
    } else if (channels == 3) {
        out_ch.push_back({"B", 2});
        out_ch.push_back({"G", 1});
        out_ch.push_back({"R", 0});
    } else {
        out_ch.push_back({"A", 3});
        out_ch.push_back({"B", 2});
        out_ch.push_back({"G", 1});
        out_ch.push_back({"R", 0});
    }

    const std::uint32_t exr_ptype = static_cast<std::uint32_t>(pixel_type);
    const std::size_t elem_bytes = (pixel_type == ExrPixelType::half) ? 2 : 4;
    const std::size_t scanline_bytes = checked_mul(width * channels, elem_bytes, "OpenEXR scanline overflow");

    std::vector<std::uint8_t> out;
    out.reserve(512 + height * (8 + 8 + scanline_bytes));

    // Magic + Version 2 (single-part scanline)
    out.push_back(0x76u);
    out.push_back(0x2Fu);
    out.push_back(0x31u);
    out.push_back(0x01u);
    append_le32(out, 2u);

    auto write_attr = [&](std::string_view name, std::string_view type, const std::vector<std::uint8_t>& payload) {
        append_cstr(out, name);
        append_cstr(out, type);
        append_le_i32(out, static_cast<std::int32_t>(payload.size()));
        out.insert(out.end(), payload.begin(), payload.end());
    };

    // 1. channels (chlist)
    {
        std::vector<std::uint8_t> chlist_buf;
        for (const auto& c : out_ch) {
            append_cstr(chlist_buf, c.name);
            append_le32(chlist_buf, exr_ptype);
            chlist_buf.push_back(0); // pLinear
            chlist_buf.push_back(0);
            chlist_buf.push_back(0);
            chlist_buf.push_back(0);
            append_le_i32(chlist_buf, 1); // xSampling
            append_le_i32(chlist_buf, 1); // ySampling
        }
        chlist_buf.push_back(0);
        write_attr("channels", "chlist", chlist_buf);
    }

    // 2. compression
    write_attr("compression", "compression", {static_cast<std::uint8_t>(compression)});

    // 3. dataWindow & 4. displayWindow (box2i)
    {
        std::vector<std::uint8_t> box;
        append_le_i32(box, 0);
        append_le_i32(box, 0);
        append_le_i32(box, static_cast<std::int32_t>(width - 1));
        append_le_i32(box, static_cast<std::int32_t>(height - 1));
        write_attr("dataWindow", "box2i", box);
        write_attr("displayWindow", "box2i", box);
    }

    // 5. lineOrder (0 = INCREASING_Y)
    write_attr("lineOrder", "lineOrder", {0});

    // 6. pixelAspectRatio
    {
        std::vector<std::uint8_t> f;
        append_le_f32(f, 1.0f);
        write_attr("pixelAspectRatio", "float", f);
    }

    // 7. screenWindowCenter
    {
        std::vector<std::uint8_t> v2f;
        append_le_f32(v2f, 0.0f);
        append_le_f32(v2f, 0.0f);
        write_attr("screenWindowCenter", "v2f", v2f);
    }

    // 8. screenWindowWidth
    {
        std::vector<std::uint8_t> f;
        append_le_f32(f, 1.0f);
        write_attr("screenWindowWidth", "float", f);
    }

    // End of header
    out.push_back(0);

    // Reserve scanline offset table
    const std::size_t offset_table_pos = out.size();
    out.resize(offset_table_pos + height * 8, 0);

    const auto* f32 = (dtype == PixelType::float32) ? static_cast<const float*>(pixels) : nullptr;
    const auto* f64 = (dtype == PixelType::float64) ? static_cast<const double*>(pixels) : nullptr;

    std::vector<std::uint8_t> raw_line(scanline_bytes);

    for (std::size_t y = 0; y < height; ++y) {
        write_le64_at(out.data() + offset_table_pos + y * 8, static_cast<std::uint64_t>(out.size()));

        const std::size_t row_off = y * width * channels;
        std::size_t dst_off = 0;
        for (const auto& c : out_ch) {
            const std::size_t src_slot = c.src_idx;
            if (pixel_type == ExrPixelType::half) {
                for (std::size_t x = 0; x < width; ++x) {
                    const float val = f32
                        ? f32[row_off + x * channels + src_slot]
                        : static_cast<float>(f64[row_off + x * channels + src_slot]);
                    const std::uint16_t h = float32_to_float16(val);
                    raw_line[dst_off + x * 2] = static_cast<std::uint8_t>(h & 0xFFu);
                    raw_line[dst_off + x * 2 + 1] = static_cast<std::uint8_t>((h >> 8) & 0xFFu);
                }
                dst_off += width * 2;
            } else {
                for (std::size_t x = 0; x < width; ++x) {
                    const float val = f32
                        ? f32[row_off + x * channels + src_slot]
                        : static_cast<float>(f64[row_off + x * channels + src_slot]);
                    std::uint32_t u = 0;
                    std::memcpy(&u, &val, sizeof(u));
                    raw_line[dst_off + x * 4] = static_cast<std::uint8_t>(u & 0xFFu);
                    raw_line[dst_off + x * 4 + 1] = static_cast<std::uint8_t>((u >> 8) & 0xFFu);
                    raw_line[dst_off + x * 4 + 2] = static_cast<std::uint8_t>((u >> 16) & 0xFFu);
                    raw_line[dst_off + x * 4 + 3] = static_cast<std::uint8_t>((u >> 24) & 0xFFu);
                }
                dst_off += width * 4;
            }
        }

        append_le_i32(out, static_cast<std::int32_t>(y));
        if (compression == ExrCompression::none) {
            append_le_i32(out, static_cast<std::int32_t>(raw_line.size()));
            out.insert(out.end(), raw_line.begin(), raw_line.end());
        } else {
            const auto comp = exr_rle_compress_scanline(raw_line.data(), raw_line.size());
            append_le_i32(out, static_cast<std::int32_t>(comp.size()));
            out.insert(out.end(), comp.begin(), comp.end());
        }
    }

    return out;
}

} // namespace slimcv::io
