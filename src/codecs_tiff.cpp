#include "slimcv/codecs_tiff_hdr.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace slimcv::io {

namespace {

bool ascii_iequals(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const auto ca = static_cast<unsigned char>(a[i]);
        const auto cb = static_cast<unsigned char>(b[i]);
        if (std::tolower(ca) != std::tolower(cb)) return false;
    }
    return true;
}

inline std::uint16_t read_u16(const std::uint8_t* p, bool le) noexcept {
    if (le) {
        return static_cast<std::uint16_t>(p[0]) | (static_cast<std::uint16_t>(p[1]) << 8);
    }
    return (static_cast<std::uint16_t>(p[0]) << 8) | static_cast<std::uint16_t>(p[1]);
}

inline std::uint32_t read_u32(const std::uint8_t* p, bool le) noexcept {
    if (le) {
        return static_cast<std::uint32_t>(p[0])
             | (static_cast<std::uint32_t>(p[1]) << 8)
             | (static_cast<std::uint32_t>(p[2]) << 16)
             | (static_cast<std::uint32_t>(p[3]) << 24);
    }
    return (static_cast<std::uint32_t>(p[0]) << 24)
         | (static_cast<std::uint32_t>(p[1]) << 16)
         | (static_cast<std::uint32_t>(p[2]) << 8)
         | static_cast<std::uint32_t>(p[3]);
}

inline void write_le32_at(std::uint8_t* p, std::uint32_t v) noexcept {
    p[0] = static_cast<std::uint8_t>(v & 0xFFu);
    p[1] = static_cast<std::uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<std::uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<std::uint8_t>((v >> 24) & 0xFFu);
}

inline void append_le16(std::vector<std::uint8_t>& out, std::uint16_t v) {
    out.push_back(static_cast<std::uint8_t>(v & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFu));
}

inline void append_le32(std::vector<std::uint8_t>& out, std::uint32_t v) {
    out.push_back(static_cast<std::uint8_t>(v & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((v >> 16) & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((v >> 24) & 0xFFu));
}

inline bool host_is_little_endian() noexcept {
    const std::uint16_t x = 1;
    std::uint8_t b = 0;
    std::memcpy(&b, &x, 1);
    return b == 1;
}

std::size_t checked_mul(std::size_t a, std::size_t b, const char* msg) {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::invalid_argument(msg);
    }
    return a * b;
}

// TIFF LZW (MSB-first bit stream, Clear=256, EOI=257, EarlyChange=1)
std::vector<std::uint8_t> decompress_tiff_lzw(
    const std::uint8_t* src,
    std::size_t src_len,
    std::size_t expected_len) {
    static constexpr std::uint16_t kClearCode = 256;
    static constexpr std::uint16_t kEoiCode = 257;

    std::vector<std::uint8_t> out;
    out.reserve(expected_len);

    std::array<std::int16_t, 4096> prefix{};
    std::array<std::uint8_t, 4096> suffix{};
    std::array<std::uint8_t, 4096> first_char{};
    std::array<std::uint8_t, 4096> stack{};

    std::uint32_t free_ent = 258;
    unsigned int nbits = 9;
    std::uint32_t maxcode = 510;
    std::int32_t old_code = -1;

    auto reset_table = [&]() {
        for (std::uint16_t i = 0; i < 256; ++i) {
            prefix[i] = -1;
            suffix[i] = static_cast<std::uint8_t>(i);
            first_char[i] = static_cast<std::uint8_t>(i);
        }
        free_ent = 258;
        nbits = 9;
        maxcode = 510;
        old_code = -1;
    };
    reset_table();

    std::size_t byte_pos = 0;
    std::uint64_t bit_buf = 0;
    unsigned int bit_cnt = 0;

    auto read_code = [&](unsigned int width, std::uint16_t& code_out) -> bool {
        while (bit_cnt < width) {
            if (byte_pos >= src_len) {
                return false;
            }
            bit_buf = (bit_buf << 8) | static_cast<std::uint64_t>(src[byte_pos++]);
            bit_cnt += 8;
        }
        const unsigned int shift = bit_cnt - width;
        code_out = static_cast<std::uint16_t>((bit_buf >> shift) & ((1ULL << width) - 1ULL));
        bit_cnt = shift;
        bit_buf &= (1ULL << shift) - 1ULL;
        return true;
    };

    auto emit_code_string = [&](std::uint16_t code) {
        std::size_t sp = 0;
        std::int32_t cur = static_cast<std::int32_t>(code);
        while (cur >= 0) {
            if (sp >= stack.size()) {
                throw std::invalid_argument("Corrupt TIFF LZW dictionary cycle");
            }
            stack[sp++] = suffix[static_cast<std::size_t>(cur)];
            cur = prefix[static_cast<std::size_t>(cur)];
        }
        if (out.size() + sp > expected_len) {
            throw std::invalid_argument("TIFF LZW decompressed strip exceeds expected byte count");
        }
        for (std::size_t i = sp; i-- > 0;) {
            out.push_back(stack[i]);
        }
    };

    std::uint16_t code = 0;
    while (out.size() < expected_len && read_code(nbits, code)) {
        if (code == kEoiCode) {
            break;
        }
        if (code == kClearCode) {
            reset_table();
            continue;
        }
        if (old_code < 0) {
            if (code >= 256) {
                throw std::invalid_argument("Invalid initial TIFF LZW code");
            }
            if (out.size() + 1 > expected_len) {
                throw std::invalid_argument("TIFF LZW decompressed strip exceeds expected byte count");
            }
            out.push_back(static_cast<std::uint8_t>(code));
            old_code = static_cast<std::int32_t>(code);
            continue;
        }

        if (code < free_ent) {
            emit_code_string(code);
            if (free_ent < 4096) {
                prefix[free_ent] = static_cast<std::int16_t>(old_code);
                suffix[free_ent] = first_char[code];
                first_char[free_ent] = first_char[static_cast<std::size_t>(old_code)];
                ++free_ent;
            }
        } else if (code == free_ent) {
            if (free_ent >= 4096) {
                throw std::invalid_argument("TIFF LZW dictionary overflow");
            }
            const std::uint8_t fc = first_char[static_cast<std::size_t>(old_code)];
            prefix[free_ent] = static_cast<std::int16_t>(old_code);
            suffix[free_ent] = fc;
            first_char[free_ent] = fc;
            ++free_ent;
            emit_code_string(code);
        } else {
            throw std::invalid_argument("Invalid out-of-range TIFF LZW code");
        }

        old_code = static_cast<std::int32_t>(code);
        // TIFF LZW EarlyChange=1: decoder steps up at free_ent == 511, 1023, 2047
        if (free_ent > maxcode && nbits < 12) {
            ++nbits;
            maxcode = (1u << nbits) - 2u;
        }
    }

    if (out.size() != expected_len) {
        throw std::invalid_argument("Truncated TIFF LZW strip data");
    }
    return out;
}

std::vector<std::uint8_t> compress_tiff_lzw(const std::uint8_t* src, std::size_t len) {
    static constexpr std::uint16_t kClearCode = 256;
    static constexpr std::uint16_t kEoiCode = 257;
    static constexpr std::size_t kHashSize = 9001;

    std::vector<std::uint8_t> out;
    out.reserve(len / 2 + 16);
    if (len == 0) {
        return out;
    }

    struct Slot {
        std::int32_t key = -1;
        std::int16_t code = -1;
    };
    std::vector<Slot> table(kHashSize);

    std::uint32_t free_ent = 258;
    unsigned int nbits = 9;
    std::uint32_t maxcode = 511;

    auto reset_dict = [&]() {
        for (auto& s : table) {
            s.key = -1;
        }
        free_ent = 258;
        nbits = 9;
        maxcode = 511;
    };

    auto find_slot = [&](std::int32_t key) -> std::size_t {
        std::size_t idx = (static_cast<std::size_t>(key) * 2654435761ULL) % kHashSize;
        while (table[idx].key != -1 && table[idx].key != key) {
            idx = (idx + 1 == kHashSize) ? 0 : idx + 1;
        }
        return idx;
    };

    std::uint64_t bit_buf = 0;
    unsigned int bit_cnt = 0;

    auto write_code = [&](std::uint16_t code, unsigned int width) {
        bit_buf = (bit_buf << width) | static_cast<std::uint64_t>(code);
        bit_cnt += width;
        while (bit_cnt >= 8) {
            bit_cnt -= 8;
            out.push_back(static_cast<std::uint8_t>((bit_buf >> bit_cnt) & 0xFFu));
            bit_buf &= (1ULL << bit_cnt) - 1ULL;
        }
    };

    auto flush_bits = [&]() {
        if (bit_cnt > 0) {
            out.push_back(static_cast<std::uint8_t>((bit_buf << (8 - bit_cnt)) & 0xFFu));
            bit_buf = 0;
            bit_cnt = 0;
        }
    };

    reset_dict();
    write_code(kClearCode, nbits);

    std::int32_t omega = static_cast<std::int32_t>(src[0]);
    for (std::size_t i = 1; i < len; ++i) {
        const std::uint8_t k = src[i];
        const std::int32_t key = (omega << 8) | static_cast<std::int32_t>(k);
        const std::size_t idx = find_slot(key);
        if (table[idx].key == key) {
            omega = table[idx].code;
        } else {
            write_code(static_cast<std::uint16_t>(omega), nbits);
            table[idx].key = key;
            table[idx].code = static_cast<std::int16_t>(free_ent);
            ++free_ent;
            // TIFF LZW EarlyChange=1: encoder steps up at free_ent == 512, 1024, 2048
            // and resets via CLEAR_CODE before exceeding 12-bit dictionary capacity.
            if (nbits == 12 && free_ent >= 4095) {
                write_code(kClearCode, nbits);
                reset_dict();
            } else if (free_ent > maxcode && nbits < 12) {
                ++nbits;
                maxcode = (1u << nbits) - 1u;
            }
            omega = static_cast<std::int32_t>(k);
        }
    }

    write_code(static_cast<std::uint16_t>(omega), nbits);
    write_code(kEoiCode, nbits);
    flush_bits();
    return out;
}

// TIFF PackBits (Compression = 32773)
std::vector<std::uint8_t> decompress_packbits(
    const std::uint8_t* src,
    std::size_t src_len,
    std::size_t expected_len) {
    std::vector<std::uint8_t> out;
    out.reserve(expected_len);

    std::size_t pos = 0;
    while (pos < src_len && out.size() < expected_len) {
        const auto n = static_cast<std::int8_t>(src[pos++]);
        if (n >= 0) {
            const std::size_t count = static_cast<std::size_t>(n) + 1;
            if (pos + count > src_len) {
                throw std::invalid_argument("Truncated TIFF PackBits literal run");
            }
            if (out.size() + count > expected_len) {
                throw std::invalid_argument("TIFF PackBits decompressed strip exceeds expected byte count");
            }
            out.insert(out.end(), src + pos, src + pos + count);
            pos += count;
        } else if (n != -128) {
            const std::size_t count = static_cast<std::size_t>(1 - static_cast<int>(n));
            if (pos >= src_len) {
                throw std::invalid_argument("Truncated TIFF PackBits repeat run");
            }
            if (out.size() + count > expected_len) {
                throw std::invalid_argument("TIFF PackBits decompressed strip exceeds expected byte count");
            }
            const std::uint8_t val = src[pos++];
            out.insert(out.end(), count, val);
        }
    }

    if (out.size() != expected_len) {
        throw std::invalid_argument("Truncated TIFF PackBits strip data");
    }
    return out;
}

void compress_packbits_row(const std::uint8_t* row, std::size_t len, std::vector<std::uint8_t>& out) {
    std::size_t i = 0;
    while (i < len) {
        // Check for a run of identical bytes (min length 2, or 3 when breaking literals)
        if (i + 1 < len && row[i] == row[i + 1]) {
            std::size_t run = 2;
            while (i + run < len && run < 128 && row[i + run] == row[i]) {
                ++run;
            }
            const auto header = static_cast<std::int8_t>(1 - static_cast<int>(run));
            out.push_back(static_cast<std::uint8_t>(header));
            out.push_back(row[i]);
            i += run;
        } else {
            const std::size_t lit_start = i;
            std::size_t lit_len = 0;
            while (i < len && lit_len < 128) {
                if (i + 2 < len && row[i] == row[i + 1] && row[i] == row[i + 2]) {
                    break;
                }
                ++i;
                ++lit_len;
            }
            out.push_back(static_cast<std::uint8_t>(lit_len - 1));
            out.insert(out.end(), row + lit_start, row + lit_start + lit_len);
        }
    }
}

std::vector<std::uint8_t> compress_packbits_strip(
    const std::uint8_t* src,
    std::size_t rows,
    std::size_t row_bytes) {
    std::vector<std::uint8_t> out;
    out.reserve(rows * row_bytes);
    for (std::size_t r = 0; r < rows; ++r) {
        compress_packbits_row(src + r * row_bytes, row_bytes, out);
    }
    return out;
}

std::size_t tiff_type_size(std::uint16_t type) {
    switch (type) {
        case 1: // BYTE
        case 2: // ASCII
        case 6: // SBYTE
        case 7: // UNDEFINED
            return 1;
        case 3: // SHORT
        case 8: // SSHORT
            return 2;
        case 4: // LONG
        case 9: // SLONG
        case 11: // FLOAT
            return 4;
        case 5: // RATIONAL
        case 10: // SRATIONAL
        case 12: // DOUBLE
            return 8;
        default:
            return 0;
    }
}

std::vector<std::uint32_t> read_ifd_uint_array(
    const std::uint8_t* file,
    std::size_t file_size,
    const std::uint8_t* entry,
    bool le) {
    const std::uint16_t type = read_u16(entry + 2, le);
    const std::uint32_t count = read_u32(entry + 4, le);
    const std::size_t esz = tiff_type_size(type);
    if (esz == 0 || count == 0) {
        throw std::invalid_argument("Unsupported or empty TIFF IFD tag value");
    }
    if (type != 1 && type != 3 && type != 4) {
        throw std::invalid_argument("Expected unsigned integer TIFF IFD tag type");
    }
    const std::size_t total_bytes = checked_mul(count, esz, "TIFF IFD tag byte count overflow");
    const std::uint8_t* ptr = nullptr;
    if (total_bytes <= 4) {
        ptr = entry + 8;
    } else {
        const std::uint32_t off = read_u32(entry + 8, le);
        if (off > file_size || total_bytes > file_size - off) {
            throw std::invalid_argument("TIFF IFD tag offset out of bounds");
        }
        ptr = file + off;
    }
    std::vector<std::uint32_t> vals(count);
    for (std::uint32_t i = 0; i < count; ++i) {
        if (type == 1) {
            vals[i] = ptr[i];
        } else if (type == 3) {
            vals[i] = read_u16(ptr + static_cast<std::size_t>(i) * 2, le);
        } else {
            vals[i] = read_u32(ptr + static_cast<std::size_t>(i) * 4, le);
        }
    }
    return vals;
}

std::uint32_t read_ifd_single_uint(
    const std::uint8_t* file,
    std::size_t file_size,
    const std::uint8_t* entry,
    bool le) {
    const auto vals = read_ifd_uint_array(file, file_size, entry, le);
    if (vals.empty()) {
        throw std::invalid_argument("Expected non-empty TIFF scalar tag");
    }
    return vals[0];
}

void swap_endian_inplace(
    std::uint8_t* buf,
    std::size_t num_samples,
    std::size_t elem_bytes,
    bool src_le) {
    if (elem_bytes <= 1 || src_le == host_is_little_endian()) {
        return;
    }
    for (std::size_t i = 0; i < num_samples; ++i) {
        std::uint8_t* p = buf + i * elem_bytes;
        for (std::size_t k = 0; k < elem_bytes / 2; ++k) {
            std::swap(p[k], p[elem_bytes - 1 - k]);
        }
    }
}

void undo_horizontal_predictor(
    std::uint8_t* buf,
    std::size_t rows,
    std::size_t width,
    std::size_t samples_per_pixel,
    std::size_t elem_bytes) {
    if (elem_bytes == 1) {
        const std::size_t stride = width * samples_per_pixel;
        for (std::size_t r = 0; r < rows; ++r) {
            std::uint8_t* row = buf + r * stride;
            for (std::size_t i = samples_per_pixel; i < stride; ++i) {
                row[i] = static_cast<std::uint8_t>(row[i] + row[i - samples_per_pixel]);
            }
        }
    } else if (elem_bytes == 2) {
        const std::size_t stride = width * samples_per_pixel;
        for (std::size_t r = 0; r < rows; ++r) {
            std::uint8_t* row = buf + r * stride * 2;
            for (std::size_t i = samples_per_pixel; i < stride; ++i) {
                std::uint16_t cur = 0;
                std::uint16_t prev = 0;
                std::memcpy(&cur, row + i * 2, 2);
                std::memcpy(&prev, row + (i - samples_per_pixel) * 2, 2);
                const std::uint16_t sum = static_cast<std::uint16_t>(cur + prev);
                std::memcpy(row + i * 2, &sum, 2);
            }
        }
    } else {
        throw std::invalid_argument("TIFF horizontal differencing predictor=2 only supports 8-bit and 16-bit integer samples");
    }
}

struct TiffPageMeta {
    std::size_t width = 0;
    std::size_t height = 0;
    std::size_t channels = 1;
    std::size_t bps = 8;
    std::size_t sample_format = 1;
    PixelType dtype = PixelType::uint8;
};

TiffPageMeta decode_tiff_page(
    const std::uint8_t* bytes,
    std::size_t size,
    std::uint32_t ifd_off,
    bool le,
    std::vector<std::uint8_t>& page_pixels,
    std::uint32_t& next_ifd_off) {
    if (ifd_off == 0 || static_cast<std::size_t>(ifd_off) + 2 > size) {
        throw std::invalid_argument("Truncated or invalid TIFF IFD offset");
    }
    const std::uint16_t num_entries = read_u16(bytes + ifd_off, le);
    const std::size_t entries_bytes = checked_mul(num_entries, 12, "TIFF IFD entry overflow");
    if (static_cast<std::size_t>(ifd_off) + 2 + entries_bytes + 4 > size) {
        throw std::invalid_argument("Truncated TIFF IFD table");
    }

    std::size_t width = 0;
    std::size_t height = 0;
    std::size_t samples = 1;
    std::vector<std::uint32_t> bps_vec;
    std::vector<std::uint32_t> sample_fmt_vec;
    std::uint32_t compression = 1;
    std::uint32_t photometric = 0xFFFFFFFFu;
    std::uint32_t rows_per_strip = 0xFFFFFFFFu;
    std::uint32_t planar_cfg = 1;
    std::uint32_t predictor = 1;
    std::vector<std::uint32_t> strip_offsets;
    std::vector<std::uint32_t> strip_byte_counts;
    bool has_width = false;
    bool has_height = false;
    bool has_strip_offsets = false;
    bool has_strip_byte_counts = false;

    for (std::uint16_t idx = 0; idx < num_entries; ++idx) {
        const std::uint8_t* entry = bytes + ifd_off + 2 + static_cast<std::size_t>(idx) * 12;
        const std::uint16_t tag = read_u16(entry, le);
        switch (tag) {
            case 256: // ImageWidth
                width = read_ifd_single_uint(bytes, size, entry, le);
                has_width = true;
                break;
            case 257: // ImageLength
                height = read_ifd_single_uint(bytes, size, entry, le);
                has_height = true;
                break;
            case 258: // BitsPerSample
                bps_vec = read_ifd_uint_array(bytes, size, entry, le);
                break;
            case 259: // Compression
                compression = read_ifd_single_uint(bytes, size, entry, le);
                break;
            case 262: // PhotometricInterpretation
                photometric = read_ifd_single_uint(bytes, size, entry, le);
                break;
            case 273: // StripOffsets
                strip_offsets = read_ifd_uint_array(bytes, size, entry, le);
                has_strip_offsets = true;
                break;
            case 277: // SamplesPerPixel
                samples = read_ifd_single_uint(bytes, size, entry, le);
                break;
            case 278: // RowsPerStrip
                rows_per_strip = read_ifd_single_uint(bytes, size, entry, le);
                break;
            case 279: // StripByteCounts
                strip_byte_counts = read_ifd_uint_array(bytes, size, entry, le);
                has_strip_byte_counts = true;
                break;
            case 284: // PlanarConfiguration
                planar_cfg = read_ifd_single_uint(bytes, size, entry, le);
                break;
            case 317: // Predictor
                predictor = read_ifd_single_uint(bytes, size, entry, le);
                break;
            case 339: // SampleFormat
                sample_fmt_vec = read_ifd_uint_array(bytes, size, entry, le);
                break;
            default:
                break;
        }
    }

    next_ifd_off = read_u32(bytes + ifd_off + 2 + entries_bytes, le);

    if (!has_width || !has_height || width == 0 || height == 0) {
        throw std::invalid_argument("TIFF page missing valid ImageWidth / ImageLength");
    }
    if (samples == 0 || samples > 4) {
        throw std::invalid_argument("Unsupported TIFF SamplesPerPixel (expected 1..4)");
    }
    if (!has_strip_offsets || strip_offsets.empty()) {
        throw std::invalid_argument("TIFF page missing StripOffsets (tiled TIFFs are not supported)");
    }
    if (compression != 1 && compression != 5 && compression != 32773) {
        throw std::invalid_argument("Unsupported TIFF compression (expected None=1, LZW=5, or PackBits=32773)");
    }
    if (planar_cfg != 1 && planar_cfg != 2) {
        throw std::invalid_argument("Unsupported TIFF PlanarConfiguration");
    }
    if (predictor != 1 && predictor != 2) {
        throw std::invalid_argument("Unsupported TIFF Predictor");
    }

    if (photometric == 0xFFFFFFFFu) {
        photometric = (samples >= 3) ? 2u : 1u;
    }
    if (samples <= 2 && photometric != 0 && photometric != 1) {
        throw std::invalid_argument("Unsupported TIFF PhotometricInterpretation for grayscale image");
    }
    if (samples >= 3 && photometric != 2) {
        throw std::invalid_argument("Unsupported TIFF PhotometricInterpretation for color image (expected 2=RGB)");
    }

    std::size_t bps = 8;
    if (!bps_vec.empty()) {
        if (bps_vec.size() != 1 && bps_vec.size() != samples) {
            throw std::invalid_argument("TIFF BitsPerSample count does not match SamplesPerPixel");
        }
        bps = bps_vec[0];
        for (std::uint32_t v : bps_vec) {
            if (v != bps) {
                throw std::invalid_argument("TIFF mixed BitsPerSample across channels is not supported");
            }
        }
    }

    std::size_t sample_fmt = 1;
    if (!sample_fmt_vec.empty()) {
        if (sample_fmt_vec.size() != 1 && sample_fmt_vec.size() != samples) {
            throw std::invalid_argument("TIFF SampleFormat count does not match SamplesPerPixel");
        }
        sample_fmt = sample_fmt_vec[0];
        for (std::uint32_t v : sample_fmt_vec) {
            if (v != sample_fmt) {
                throw std::invalid_argument("TIFF mixed SampleFormat across channels is not supported");
            }
        }
    }

    PixelType dtype = PixelType::uint8;
    if (bps == 8 && sample_fmt == 1) {
        dtype = PixelType::uint8;
    } else if (bps == 16 && sample_fmt == 1) {
        dtype = PixelType::uint16;
    } else if (bps == 16 && sample_fmt == 2) {
        dtype = PixelType::int16;
    } else if (bps == 32 && sample_fmt == 3) {
        dtype = PixelType::float32;
    } else if (bps == 64 && sample_fmt == 3) {
        dtype = PixelType::float64;
    } else {
        throw std::invalid_argument("Unsupported TIFF (BitsPerSample, SampleFormat) combination");
    }

    const std::size_t elem_bytes = bps / 8;
    if (rows_per_strip == 0 || rows_per_strip > height) {
        rows_per_strip = static_cast<std::uint32_t>(height);
    }
    const std::size_t strips_per_plane =
        (height + static_cast<std::size_t>(rows_per_strip) - 1) / static_cast<std::size_t>(rows_per_strip);
    const std::size_t expected_strips = (planar_cfg == 1) ? strips_per_plane : checked_mul(strips_per_plane, samples, "TIFF strip count overflow");
    if (strip_offsets.size() != expected_strips) {
        throw std::invalid_argument("TIFF StripOffsets count does not match image strip layout");
    }

    const std::size_t total_samples = checked_mul(
        checked_mul(height, width, "TIFF pixel count overflow"),
        samples,
        "TIFF sample count overflow");
    const std::size_t total_bytes = checked_mul(total_samples, elem_bytes, "TIFF byte count overflow");
    page_pixels.resize(total_bytes);

    if (!has_strip_byte_counts) {
        if (compression != 1 || expected_strips != 1) {
            throw std::invalid_argument("TIFF page missing StripByteCounts");
        }
        strip_byte_counts.push_back(static_cast<std::uint32_t>(total_bytes));
    } else if (strip_byte_counts.size() != expected_strips) {
        throw std::invalid_argument("TIFF StripByteCounts count does not match StripOffsets");
    }

    const std::size_t samples_in_strip = (planar_cfg == 1) ? samples : 1;
    const std::size_t strip_row_bytes = checked_mul(
        checked_mul(width, samples_in_strip, "TIFF strip row overflow"),
        elem_bytes,
        "TIFF strip row byte overflow");

    for (std::size_t s = 0; s < expected_strips; ++s) {
        const std::size_t plane = (planar_cfg == 1) ? 0 : (s / strips_per_plane);
        const std::size_t s_in_plane = (planar_cfg == 1) ? s : (s % strips_per_plane);
        const std::size_t y0 = s_in_plane * static_cast<std::size_t>(rows_per_strip);
        const std::size_t strip_rows = std::min<std::size_t>(rows_per_strip, height - y0);
        const std::size_t expected_strip_bytes = checked_mul(strip_rows, strip_row_bytes, "TIFF strip byte overflow");

        const std::size_t off = strip_offsets[s];
        const std::size_t bc = strip_byte_counts[s];
        if (off > size || bc > size - off) {
            throw std::invalid_argument("TIFF strip data extends past end of file");
        }

        std::vector<std::uint8_t> decoded;
        const std::uint8_t* src_strip = bytes + off;
        if (compression == 1) {
            if (bc < expected_strip_bytes) {
                throw std::invalid_argument("Truncated uncompressed TIFF strip");
            }
            decoded.assign(src_strip, src_strip + expected_strip_bytes);
        } else if (compression == 5) {
            decoded = decompress_tiff_lzw(src_strip, bc, expected_strip_bytes);
        } else {
            decoded = decompress_packbits(src_strip, bc, expected_strip_bytes);
        }

        swap_endian_inplace(decoded.data(), strip_rows * width * samples_in_strip, elem_bytes, le);
        if (predictor == 2) {
            undo_horizontal_predictor(decoded.data(), strip_rows, width, samples_in_strip, elem_bytes);
        }

        if (planar_cfg == 1) {
            std::memcpy(page_pixels.data() + y0 * strip_row_bytes, decoded.data(), expected_strip_bytes);
        } else {
            const std::size_t pix_stride = width * samples * elem_bytes;
            for (std::size_t r = 0; r < strip_rows; ++r) {
                const std::uint8_t* src_row = decoded.data() + r * width * elem_bytes;
                std::uint8_t* dst_row = page_pixels.data() + (y0 + r) * pix_stride;
                for (std::size_t x = 0; x < width; ++x) {
                    std::memcpy(
                        dst_row + (x * samples + plane) * elem_bytes,
                        src_row + x * elem_bytes,
                        elem_bytes);
                }
            }
        }
    }

    return TiffPageMeta{width, height, samples, bps, sample_fmt, dtype};
}

} // namespace

TiffCompression parse_tiff_compression(std::string_view name) {
    if (ascii_iequals(name, "none") || ascii_iequals(name, "uncompressed")) {
        return TiffCompression::none;
    }
    if (ascii_iequals(name, "lzw")) {
        return TiffCompression::lzw;
    }
    if (ascii_iequals(name, "packbits")) {
        return TiffCompression::packbits;
    }
    throw std::invalid_argument("Unsupported TIFF compression (expected 'none', 'lzw', or 'packbits')");
}

DecodedTiff decode_tiff(const std::uint8_t* bytes, std::size_t size) {
    if (!bytes || size < 8) {
        throw std::invalid_argument("Invalid or truncated TIFF buffer");
    }
    bool le = false;
    if (bytes[0] == 'I' && bytes[1] == 'I') {
        le = true;
    } else if (bytes[0] == 'M' && bytes[1] == 'M') {
        le = false;
    } else {
        throw std::invalid_argument("Invalid TIFF byte-order marker");
    }

    const std::uint16_t magic = read_u16(bytes + 2, le);
    if (magic != 42) {
        throw std::invalid_argument("Unsupported TIFF magic number (expected Classic TIFF 42)");
    }

    std::uint32_t ifd_off = read_u32(bytes + 4, le);
    if (ifd_off == 0) {
        throw std::invalid_argument("TIFF contains no IFD pages");
    }

    DecodedTiff result;
    std::unordered_set<std::uint32_t> visited_ifds;
    std::size_t page_count = 0;

    while (ifd_off != 0) {
        if (!visited_ifds.insert(ifd_off).second) {
            throw std::invalid_argument("Cyclic IFD pointer detected in TIFF");
        }
        std::vector<std::uint8_t> page_pixels;
        std::uint32_t next_ifd = 0;
        const TiffPageMeta meta = decode_tiff_page(bytes, size, ifd_off, le, page_pixels, next_ifd);
        if (page_count == 0) {
            result.height = meta.height;
            result.width = meta.width;
            result.channels = meta.channels;
            result.dtype = meta.dtype;
        } else {
            if (meta.height != result.height ||
                meta.width != result.width ||
                meta.channels != result.channels ||
                meta.dtype != result.dtype) {
                throw std::invalid_argument("Multi-page TIFF pages must have uniform shape and dtype");
            }
        }
        result.data.insert(result.data.end(), page_pixels.begin(), page_pixels.end());
        ++page_count;
        ifd_off = next_ifd;
    }

    result.depth = page_count;
    result.is_stack = (page_count > 1);
    return result;
}

std::vector<std::uint8_t> encode_tiff(
    const void* pixels,
    PixelType dtype,
    std::size_t depth,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    TiffCompression compression) {
    if (!pixels) {
        throw std::invalid_argument("encode_tiff received null pixel pointer");
    }
    if (depth == 0 || height == 0 || width == 0) {
        throw std::invalid_argument("encode_tiff requires non-empty dimensions");
    }
    if (channels != 1 && channels != 3 && channels != 4) {
        throw std::invalid_argument("encode_tiff supports 1 (Gray), 3 (RGB), or 4 (RGBA) channels");
    }

    std::uint16_t bps = 0;
    std::uint16_t sample_fmt = 0;
    switch (dtype) {
        case PixelType::uint8:
            bps = 8;
            sample_fmt = 1;
            break;
        case PixelType::uint16:
            bps = 16;
            sample_fmt = 1;
            break;
        case PixelType::int16:
            bps = 16;
            sample_fmt = 2;
            break;
        case PixelType::float32:
            bps = 32;
            sample_fmt = 3;
            break;
        case PixelType::float64:
            bps = 64;
            sample_fmt = 3;
            break;
        default:
            throw std::invalid_argument("encode_tiff supports uint8, uint16, int16, float32, float64");
    }

    const std::size_t elem_bytes = bps / 8;
    const std::size_t row_bytes = checked_mul(
        checked_mul(width, channels, "TIFF row size overflow"),
        elem_bytes,
        "TIFF row byte size overflow");
    const std::size_t page_bytes = checked_mul(height, row_bytes, "TIFF page byte size overflow");
    const std::size_t total_raw_bytes = checked_mul(depth, page_bytes, "TIFF total byte size overflow");
    if (total_raw_bytes > 0xFFFFFFFFULL - 1024ULL) {
        throw std::invalid_argument("Image exceeds Classic TIFF 4GB size limit");
    }

    const std::size_t rows_per_strip = std::max<std::size_t>(
        1, std::min<std::size_t>(height, 65536 / std::max<std::size_t>(1, row_bytes)));
    const std::size_t num_strips = (height + rows_per_strip - 1) / rows_per_strip;

    std::vector<std::uint8_t> out;
    out.reserve(std::min<std::size_t>(total_raw_bytes + depth * 512, 64ULL * 1024ULL * 1024ULL));

    // Classic TIFF little-endian header
    out.push_back('I');
    out.push_back('I');
    append_le16(out, 42);
    append_le32(out, 0); // patched with first IFD offset

    std::size_t prev_next_ifd_patch = 4;
    const auto* base_ptr = static_cast<const std::uint8_t*>(pixels);
    const bool need_swap = (elem_bytes > 1) && !host_is_little_endian();

    std::vector<std::uint8_t> strip_le_buf;

    for (std::size_t z = 0; z < depth; ++z) {
        const std::uint8_t* page_src = base_ptr + z * page_bytes;
        std::vector<std::uint32_t> strip_offsets(num_strips, 0);
        std::vector<std::uint32_t> strip_byte_counts(num_strips, 0);

        for (std::size_t s = 0; s < num_strips; ++s) {
            const std::size_t y0 = s * rows_per_strip;
            const std::size_t strip_rows = std::min<std::size_t>(rows_per_strip, height - y0);
            const std::size_t strip_raw_bytes = strip_rows * row_bytes;
            const std::uint8_t* strip_src = page_src + y0 * row_bytes;

            const std::uint8_t* le_src = strip_src;
            if (need_swap) {
                strip_le_buf.assign(strip_src, strip_src + strip_raw_bytes);
                swap_endian_inplace(strip_le_buf.data(), strip_rows * width * channels, elem_bytes, false);
                le_src = strip_le_buf.data();
            }

            if (out.size() > 0xFFFFFFFFULL) {
                throw std::invalid_argument("Encoded TIFF exceeds Classic TIFF 4GB offset limit");
            }
            strip_offsets[s] = static_cast<std::uint32_t>(out.size());

            if (compression == TiffCompression::none) {
                out.insert(out.end(), le_src, le_src + strip_raw_bytes);
                strip_byte_counts[s] = static_cast<std::uint32_t>(strip_raw_bytes);
            } else if (compression == TiffCompression::lzw) {
                const auto comp = compress_tiff_lzw(le_src, strip_raw_bytes);
                out.insert(out.end(), comp.begin(), comp.end());
                strip_byte_counts[s] = static_cast<std::uint32_t>(comp.size());
            } else {
                const auto comp = compress_packbits_strip(le_src, strip_rows, row_bytes);
                out.insert(out.end(), comp.begin(), comp.end());
                strip_byte_counts[s] = static_cast<std::uint32_t>(comp.size());
            }
        }

        if ((out.size() & 1u) != 0u) {
            out.push_back(0);
        }

        // Write out-of-line tag arrays if > 4 bytes
        std::uint32_t bps_off = 0;
        if (channels > 2) {
            bps_off = static_cast<std::uint32_t>(out.size());
            for (std::size_t c = 0; c < channels; ++c) {
                append_le16(out, bps);
            }
            if ((out.size() & 1u) != 0u) out.push_back(0);
        }

        std::uint32_t strip_off_array = 0;
        std::uint32_t strip_bc_array = 0;
        if (num_strips > 1) {
            strip_off_array = static_cast<std::uint32_t>(out.size());
            for (std::uint32_t v : strip_offsets) {
                append_le32(out, v);
            }
            strip_bc_array = static_cast<std::uint32_t>(out.size());
            for (std::uint32_t v : strip_byte_counts) {
                append_le32(out, v);
            }
        }

        std::uint32_t sample_fmt_off = 0;
        if (channels > 2) {
            sample_fmt_off = static_cast<std::uint32_t>(out.size());
            for (std::size_t c = 0; c < channels; ++c) {
                append_le16(out, sample_fmt);
            }
            if ((out.size() & 1u) != 0u) out.push_back(0);
        }

        if (out.size() > 0xFFFFFFFFULL - 256ULL) {
            throw std::invalid_argument("Encoded TIFF exceeds Classic TIFF 4GB offset limit");
        }
        const std::uint32_t ifd_off = static_cast<std::uint32_t>(out.size());
        write_le32_at(out.data() + prev_next_ifd_patch, ifd_off);

        const std::uint16_t num_entries = (channels == 4) ? 12 : 11;
        append_le16(out, num_entries);

        auto write_entry_short1 = [&](std::uint16_t tag, std::uint16_t val) {
            append_le16(out, tag);
            append_le16(out, 3); // SHORT
            append_le32(out, 1);
            append_le16(out, val);
            append_le16(out, 0);
        };
        auto write_entry_long1 = [&](std::uint16_t tag, std::uint32_t val) {
            append_le16(out, tag);
            append_le16(out, 4); // LONG
            append_le32(out, 1);
            append_le32(out, val);
        };
        auto write_entry_short_arr = [&](std::uint16_t tag, std::size_t count, std::uint16_t val, std::uint32_t off) {
            append_le16(out, tag);
            append_le16(out, 3); // SHORT
            append_le32(out, static_cast<std::uint32_t>(count));
            if (count == 1) {
                append_le16(out, val);
                append_le16(out, 0);
            } else {
                append_le32(out, off);
            }
        };

        // Tags MUST be in ascending numerical order:
        // 256 ImageWidth
        write_entry_long1(256, static_cast<std::uint32_t>(width));
        // 257 ImageLength
        write_entry_long1(257, static_cast<std::uint32_t>(height));
        // 258 BitsPerSample
        write_entry_short_arr(258, channels, bps, bps_off);
        // 259 Compression
        write_entry_short1(259, static_cast<std::uint16_t>(compression));
        // 262 PhotometricInterpretation (1=BlackIsZero, 2=RGB)
        write_entry_short1(262, (channels == 1) ? 1u : 2u);
        // 273 StripOffsets
        if (num_strips == 1) {
            write_entry_long1(273, strip_offsets[0]);
        } else {
            append_le16(out, 273);
            append_le16(out, 4);
            append_le32(out, static_cast<std::uint32_t>(num_strips));
            append_le32(out, strip_off_array);
        }
        // 277 SamplesPerPixel
        write_entry_short1(277, static_cast<std::uint16_t>(channels));
        // 278 RowsPerStrip
        write_entry_long1(278, static_cast<std::uint32_t>(rows_per_strip));
        // 279 StripByteCounts
        if (num_strips == 1) {
            write_entry_long1(279, strip_byte_counts[0]);
        } else {
            append_le16(out, 279);
            append_le16(out, 4);
            append_le32(out, static_cast<std::uint32_t>(num_strips));
            append_le32(out, strip_bc_array);
        }
        // 284 PlanarConfiguration (1=Chunky)
        write_entry_short1(284, 1);
        // 338 ExtraSamples (2=Unassociated alpha) if RGBA
        if (channels == 4) {
            write_entry_short1(338, 2);
        }
        // 339 SampleFormat
        write_entry_short_arr(339, channels, sample_fmt, sample_fmt_off);

        prev_next_ifd_patch = out.size();
        append_le32(out, 0); // next IFD offset (patched on next page or left 0)
    }

    return out;
}

} // namespace slimcv::io
