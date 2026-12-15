#include "slimcv/codecs_png_jpeg.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace slimcv::io {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr std::size_t kMaxJpegPixels = 256u << 20; // 256 megapixels safety cap

inline std::uint16_t read_be16(const std::uint8_t* p) noexcept {
    return static_cast<std::uint16_t>((static_cast<unsigned>(p[0]) << 8) | p[1]);
}

inline void append_be16(std::vector<std::uint8_t>& out, std::uint16_t v) {
    out.push_back(static_cast<std::uint8_t>((v >> 8) & 0xffu));
    out.push_back(static_cast<std::uint8_t>(v & 0xffu));
}

inline std::uint8_t clamp_u8(double v) noexcept {
    if (v <= 0.0) return 0;
    if (v >= 255.0) return 255;
    return static_cast<std::uint8_t>(v + 0.5);
}

// Standard JPEG zig-zag scan order: natural index = kZigZag[zigzag_idx].
constexpr std::array<std::uint8_t, 64> kZigZag{{
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63
}};

// Precomputed 8x8 orthonormal DCT basis M[x][u] = 0.5 * c(u) * cos((2*x + 1)*u*pi/16).
struct DctBasis {
    std::array<std::array<double, 8>, 8> m{};
    DctBasis() noexcept {
        const double inv_sqrt2 = 1.0 / std::sqrt(2.0);
        for (int x = 0; x < 8; ++x) {
            for (int u = 0; u < 8; ++u) {
                const double cu = (u == 0) ? inv_sqrt2 : 1.0;
                m[x][u] = 0.5 * cu * std::cos(((2 * x + 1) * u * kPi) / 16.0);
            }
        }
    }
};

const DctBasis& dct_basis() noexcept {
    static const DctBasis basis;
    return basis;
}

void fdct_8x8(const double in[64], double out[64]) noexcept {
    const auto& m = dct_basis().m;
    double tmp[8][8];
    for (int r = 0; r < 8; ++r) {
        for (int u = 0; u < 8; ++u) {
            double s = 0.0;
            for (int c = 0; c < 8; ++c) {
                s += in[r * 8 + c] * m[c][u];
            }
            tmp[r][u] = s;
        }
    }
    for (int v = 0; v < 8; ++v) {
        for (int u = 0; u < 8; ++u) {
            double s = 0.0;
            for (int r = 0; r < 8; ++r) {
                s += m[r][v] * tmp[r][u];
            }
            out[v * 8 + u] = s;
        }
    }
}

void idct_8x8(const double in[64], std::uint8_t* out, std::size_t stride) noexcept {
    const auto& m = dct_basis().m;
    double tmp[8][8];
    for (int r = 0; r < 8; ++r) {
        for (int c = 0; c < 8; ++c) {
            double s = 0.0;
            for (int u = 0; u < 8; ++u) {
                s += in[r * 8 + u] * m[c][u];
            }
            tmp[r][c] = s;
        }
    }
    for (int y = 0; y < 8; ++y) {
        std::uint8_t* row = out + y * stride;
        for (int c = 0; c < 8; ++c) {
            double s = 0.0;
            for (int v = 0; v < 8; ++v) {
                s += m[y][v] * tmp[v][c];
            }
            row[c] = clamp_u8(s + 128.0);
        }
    }
}

// ============================================================================
// JPEG Decoder
// ============================================================================

struct JpegHuffTable {
    bool defined = false;
    std::array<std::int8_t, 256> fast_len{};
    std::array<std::uint8_t, 256> fast_val{};
    std::array<std::int32_t, 17> mincode{};
    std::array<std::int32_t, 17> maxcode{};
    std::array<std::int32_t, 17> valptr{};
    std::vector<std::uint8_t> huffval;

    void build(const std::array<std::uint8_t, 16>& bits, const std::vector<std::uint8_t>& vals) {
        huffval = vals;
        fast_len.fill(0);
        fast_val.fill(0);
        mincode.fill(0);
        maxcode.fill(-1);
        valptr.fill(0);

        int code = 0;
        int idx = 0;
        for (int len = 1; len <= 16; ++len) {
            const int cnt = bits[static_cast<std::size_t>(len - 1)];
            if (cnt > 0) {
                if (idx + cnt > static_cast<int>(huffval.size())) {
                    throw std::invalid_argument("Invalid JPEG Huffman table values");
                }
                valptr[len] = idx;
                mincode[len] = code;
                maxcode[len] = code + cnt - 1;
                if (len <= 8) {
                    const int shift = 8 - len;
                    for (int k = 0; k < cnt; ++k) {
                        const int base = (code + k) << shift;
                        const int span = 1 << shift;
                        const std::uint8_t sym = huffval[static_cast<std::size_t>(idx + k)];
                        for (int s = 0; s < span; ++s) {
                            fast_len[static_cast<std::size_t>(base + s)] = static_cast<std::int8_t>(len);
                            fast_val[static_cast<std::size_t>(base + s)] = sym;
                        }
                    }
                }
                idx += cnt;
                code += cnt;
            }
            if (code > (1 << len)) {
                throw std::invalid_argument("Oversubscribed JPEG Huffman table");
            }
            code <<= 1;
        }
        defined = true;
    }
};

struct JpegBitReader {
    const std::uint8_t* data = nullptr;
    std::size_t size = 0;
    std::size_t pos = 0;
    std::uint32_t bitbuf = 0;
    int bitcnt = 0;
    bool hit_marker = false;

    void reset(const std::uint8_t* d, std::size_t sz, std::size_t p) noexcept {
        data = d;
        size = sz;
        pos = p;
        bitbuf = 0;
        bitcnt = 0;
        hit_marker = false;
    }

    void refill() {
        while (bitcnt <= 24 && !hit_marker) {
            if (pos >= size) {
                hit_marker = true;
                break;
            }
            std::uint8_t b = data[pos++];
            if (b == 0xffu) {
                if (pos >= size) {
                    hit_marker = true;
                    break;
                }
                const std::uint8_t b2 = data[pos++];
                if (b2 == 0x00u) {
                    b = 0xffu;
                } else {
                    pos -= 2;
                    hit_marker = true;
                    break;
                }
            }
            bitbuf |= static_cast<std::uint32_t>(b) << (24 - bitcnt);
            bitcnt += 8;
        }
    }

    std::uint32_t read_bit() {
        refill();
        if (bitcnt < 1) {
            throw std::invalid_argument("Truncated JPEG entropy stream");
        }
        const std::uint32_t v = (bitbuf >> 31) & 1u;
        bitbuf <<= 1;
        --bitcnt;
        return v;
    }

    std::uint32_t read_bits(int n) {
        if (n == 0) return 0;
        refill();
        if (bitcnt < n) {
            throw std::invalid_argument("Truncated JPEG entropy stream");
        }
        const std::uint32_t v = bitbuf >> (32 - n);
        bitbuf <<= n;
        bitcnt -= n;
        return v;
    }

    std::uint8_t decode_huff(const JpegHuffTable& ht) {
        refill();
        if (bitcnt <= 0) {
            throw std::invalid_argument("Truncated JPEG entropy stream");
        }
        const std::uint8_t peek8 = static_cast<std::uint8_t>(bitbuf >> 24);
        const int flen = ht.fast_len[peek8];
        if (flen > 0 && flen <= bitcnt) {
            bitbuf <<= flen;
            bitcnt -= flen;
            return ht.fast_val[peek8];
        }
        std::int32_t code = 0;
        for (int len = 1; len <= 16; ++len) {
            code = (code << 1) | static_cast<std::int32_t>(read_bit());
            if (ht.maxcode[len] >= 0 && code <= ht.maxcode[len]) {
                const int idx = ht.valptr[len] + (code - ht.mincode[len]);
                return ht.huffval[static_cast<std::size_t>(idx)];
            }
        }
        throw std::invalid_argument("Invalid JPEG Huffman code in entropy stream");
    }

    void align_and_expect_rst(std::uint32_t expected_rst_idx) {
        bitbuf = 0;
        bitcnt = 0;
        hit_marker = false;
        while (pos < size && data[pos] != 0xffu) {
            ++pos;
        }
        while (pos < size && data[pos] == 0xffu) {
            ++pos;
        }
        if (pos >= size) {
            throw std::invalid_argument("Truncated JPEG stream at restart marker");
        }
        const std::uint8_t marker = data[pos++];
        const std::uint8_t expected = static_cast<std::uint8_t>(0xd0u + (expected_rst_idx & 7u));
        if (marker != expected) {
            throw std::invalid_argument("Unexpected JPEG restart marker");
        }
    }
};

inline std::int32_t receive_extend(std::uint32_t bits, int s) noexcept {
    if (s == 0) return 0;
    const std::uint32_t vt = 1u << (s - 1);
    if (bits < vt) {
        return static_cast<std::int32_t>(bits) - static_cast<std::int32_t>((1u << s) - 1u);
    }
    return static_cast<std::int32_t>(bits);
}

struct JpegComponent {
    std::uint8_t id = 0;
    std::uint8_t hi = 1;
    std::uint8_t vi = 1;
    std::uint8_t tq = 0;
    std::size_t alloc_bx = 0;
    std::size_t alloc_by = 0;
    std::size_t scan_bx = 0;
    std::size_t scan_by = 0;
    std::vector<std::int16_t> coeffs; // 64 coeffs per block in zig-zag order
    std::int32_t last_dc = 0;
};

struct JpegDecoderState {
    std::size_t width = 0;
    std::size_t height = 0;
    std::size_t max_h = 1;
    std::size_t max_v = 1;
    std::size_t mcu_w = 0;
    std::size_t mcu_h = 0;
    bool has_sof = false;
    bool is_progressive = false;
    bool has_scan = false;
    bool has_adobe_app14 = false;
    std::uint8_t adobe_transform = 0;
    std::uint16_t restart_interval = 0;

    std::array<std::array<std::uint16_t, 64>, 4> qtables{};
    std::array<bool, 4> qtable_defined{};
    std::array<JpegHuffTable, 4> dc_tables{};
    std::array<JpegHuffTable, 4> ac_tables{};
    std::vector<JpegComponent> comps;

    int find_comp(std::uint8_t id) const noexcept {
        for (std::size_t i = 0; i < comps.size(); ++i) {
            if (comps[i].id == id) return static_cast<int>(i);
        }
        return -1;
    }
};

void parse_dqt(JpegDecoderState& st, const std::uint8_t* p, std::size_t len) {
    std::size_t off = 0;
    while (off < len) {
        const std::uint8_t pq_tq = p[off++];
        const unsigned pq = (pq_tq >> 4) & 0x0fu;
        const unsigned tq = pq_tq & 0x0fu;
        if (pq > 1 || tq >= 4) {
            throw std::invalid_argument("Invalid JPEG DQT table header");
        }
        const std::size_t elem_bytes = (pq == 0) ? 1 : 2;
        if (off + 64 * elem_bytes > len) {
            throw std::invalid_argument("Truncated JPEG DQT segment");
        }
        for (std::size_t k = 0; k < 64; ++k) {
            const std::uint16_t val = (pq == 0) ? p[off + k] : read_be16(p + off + 2 * k);
            if (val == 0) {
                throw std::invalid_argument("Zero entry in JPEG DQT quantization table");
            }
            st.qtables[tq][k] = val;
        }
        st.qtable_defined[tq] = true;
        off += 64 * elem_bytes;
    }
}

void parse_dht(JpegDecoderState& st, const std::uint8_t* p, std::size_t len) {
    std::size_t off = 0;
    while (off < len) {
        if (off + 17 > len) {
            throw std::invalid_argument("Truncated JPEG DHT header");
        }
        const std::uint8_t tc_th = p[off++];
        const unsigned tc = (tc_th >> 4) & 0x0fu;
        const unsigned th = tc_th & 0x0fu;
        if (tc > 1 || th >= 4) {
            throw std::invalid_argument("Invalid JPEG DHT table class or id");
        }
        std::array<std::uint8_t, 16> bits{};
        std::size_t total = 0;
        for (int i = 0; i < 16; ++i) {
            bits[static_cast<std::size_t>(i)] = p[off++];
            total += bits[static_cast<std::size_t>(i)];
        }
        if (total > 256 || off + total > len) {
            throw std::invalid_argument("Invalid or truncated JPEG DHT value list");
        }
        std::vector<std::uint8_t> vals(p + off, p + off + total);
        off += total;
        if (tc == 0) st.dc_tables[th].build(bits, vals);
        else st.ac_tables[th].build(bits, vals);
    }
}

void parse_sof(JpegDecoderState& st, bool progressive, const std::uint8_t* p, std::size_t len) {
    if (st.has_sof) {
        throw std::invalid_argument("Multiple JPEG SOF frames are not supported");
    }
    if (len < 6) {
        throw std::invalid_argument("Truncated JPEG SOF header");
    }
    const std::uint8_t precision = p[0];
    if (precision != 8) {
        throw std::invalid_argument("Only 8-bit JPEG precision is supported");
    }
    const std::size_t height = read_be16(p + 1);
    const std::size_t width = read_be16(p + 3);
    const std::size_t nf = p[5];
    if (width == 0 || height == 0 || width > kMaxJpegPixels / height) {
        throw std::invalid_argument("Invalid or oversized JPEG dimensions");
    }
    if (nf != 1 && nf != 3) {
        throw std::invalid_argument("Only 1-channel grayscale or 3-channel JPEG is supported");
    }
    if (len != 6 + 3 * nf) {
        throw std::invalid_argument("Invalid JPEG SOF segment length");
    }

    st.width = width;
    st.height = height;
    st.is_progressive = progressive;
    st.has_sof = true;
    st.comps.resize(nf);

    st.max_h = 1;
    st.max_v = 1;
    for (std::size_t i = 0; i < nf; ++i) {
        const std::uint8_t id = p[6 + 3 * i];
        const std::uint8_t hv = p[6 + 3 * i + 1];
        const std::uint8_t tq = p[6 + 3 * i + 2];
        const std::uint8_t hi = (hv >> 4) & 0x0fu;
        const std::uint8_t vi = hv & 0x0fu;
        if (hi < 1 || hi > 4 || vi < 1 || vi > 4 || tq >= 4) {
            throw std::invalid_argument("Invalid JPEG component sampling factor or qtable id");
        }
        for (std::size_t j = 0; j < i; ++j) {
            if (st.comps[j].id == id) {
                throw std::invalid_argument("Duplicate JPEG component ID");
            }
        }
        st.comps[i].id = id;
        st.comps[i].hi = hi;
        st.comps[i].vi = vi;
        st.comps[i].tq = tq;
        st.max_h = std::max<std::size_t>(st.max_h, hi);
        st.max_v = std::max<std::size_t>(st.max_v, vi);
    }

    st.mcu_w = (width + st.max_h * 8 - 1) / (st.max_h * 8);
    st.mcu_h = (height + st.max_v * 8 - 1) / (st.max_v * 8);

    for (auto& c : st.comps) {
        c.alloc_bx = st.mcu_w * c.hi;
        c.alloc_by = st.mcu_h * c.vi;
        const std::size_t cw = (width * c.hi + st.max_h - 1) / st.max_h;
        const std::size_t ch = (height * c.vi + st.max_v - 1) / st.max_v;
        c.scan_bx = (cw + 7) / 8;
        c.scan_by = (ch + 7) / 8;
        c.coeffs.assign(c.alloc_bx * c.alloc_by * 64, 0);
        c.last_dc = 0;
    }
}

std::size_t decode_sos(
    JpegDecoderState& st,
    const std::uint8_t* seg,
    std::size_t seg_len,
    const std::uint8_t* stream_data,
    std::size_t stream_size,
    std::size_t scan_start) {
    if (!st.has_sof) {
        throw std::invalid_argument("JPEG SOS appeared before SOF");
    }
    if (seg_len < 4) {
        throw std::invalid_argument("Truncated JPEG SOS segment");
    }
    const std::size_t ns = seg[0];
    if (ns < 1 || ns > st.comps.size() || seg_len != 4 + 2 * ns) {
        throw std::invalid_argument("Invalid JPEG SOS component count or length");
    }

    struct ScanSelector {
        std::size_t comp_idx;
        std::uint8_t td;
        std::uint8_t ta;
    };
    std::vector<ScanSelector> sel(ns);
    for (std::size_t i = 0; i < ns; ++i) {
        const std::uint8_t cs = seg[1 + 2 * i];
        const std::uint8_t td_ta = seg[1 + 2 * i + 1];
        const int cidx = st.find_comp(cs);
        if (cidx < 0) {
            throw std::invalid_argument("JPEG SOS references unknown component");
        }
        for (std::size_t j = 0; j < i; ++j) {
            if (sel[j].comp_idx == static_cast<std::size_t>(cidx)) {
                throw std::invalid_argument("Duplicate component in JPEG SOS");
            }
        }
        const std::uint8_t td = (td_ta >> 4) & 0x0fu;
        const std::uint8_t ta = td_ta & 0x0fu;
        if (td >= 4 || ta >= 4) {
            throw std::invalid_argument("Invalid JPEG Huffman selector in SOS");
        }
        sel[i] = {static_cast<std::size_t>(cidx), td, ta};
    }

    const int ss = seg[1 + 2 * ns];
    const int se = seg[2 + 2 * ns];
    const int ah = (seg[3 + 2 * ns] >> 4) & 0x0f;
    const int al = seg[3 + 2 * ns] & 0x0f;

    if (!st.is_progressive) {
        if (ss != 0 || se != 63 || ah != 0 || al != 0) {
            throw std::invalid_argument("Invalid spectral selection in baseline JPEG SOS");
        }
    } else {
        if (ss > se || se >= 64 || ah >= 16 || al >= 16) {
            throw std::invalid_argument("Invalid progressive spectral parameters in JPEG SOS");
        }
        if (ss == 0 && se != 0) {
            throw std::invalid_argument("Progressive DC scan cannot include AC coefficients");
        }
        if (ss > 0 && ns != 1) {
            throw std::invalid_argument("Progressive AC scan cannot be interleaved");
        }
        if (ah != 0 && ah != al + 1) {
            throw std::invalid_argument("Invalid progressive successive approximation bits");
        }
    }

    // Verify required tables exist
    for (const auto& s : sel) {
        if (!st.qtable_defined[st.comps[s.comp_idx].tq]) {
            throw std::invalid_argument("Missing JPEG quantization table");
        }
        if (ss == 0 && ah == 0 && !st.dc_tables[s.td].defined) {
            throw std::invalid_argument("Missing JPEG DC Huffman table");
        }
        if (se > 0 && !st.ac_tables[s.ta].defined) {
            throw std::invalid_argument("Missing JPEG AC Huffman table");
        }
    }

    for (auto& c : st.comps) c.last_dc = 0;

    JpegBitReader br;
    br.reset(stream_data, stream_size, scan_start);
    std::uint32_t rst_idx = 0;
    std::uint32_t unit_count = 0;
    std::uint32_t eobrun = 0;

    auto handle_restart = [&]() {
        if (st.restart_interval > 0 && unit_count > 0 && (unit_count % st.restart_interval) == 0) {
            br.align_and_expect_rst(rst_idx++);
            for (auto& c : st.comps) c.last_dc = 0;
            eobrun = 0;
        }
        ++unit_count;
    };

    auto decode_block = [&](std::size_t comp_idx, std::size_t bx, std::size_t by,
                            std::uint8_t td, std::uint8_t ta) {
        auto& comp = st.comps[comp_idx];
        std::int16_t* blk = comp.coeffs.data() + (by * comp.alloc_bx + bx) * 64;

        if (!st.is_progressive) {
            const std::uint8_t s_dc = br.decode_huff(st.dc_tables[td]);
            if (s_dc > 15) {
                throw std::invalid_argument("Invalid JPEG DC category");
            }
            const std::int32_t diff = receive_extend(br.read_bits(s_dc), s_dc);
            comp.last_dc += diff;
            blk[0] = static_cast<std::int16_t>(comp.last_dc);

            const auto& ac_tab = st.ac_tables[ta];
            int k = 1;
            while (k < 64) {
                const std::uint8_t rs = br.decode_huff(ac_tab);
                const int r = (rs >> 4) & 0x0f;
                const int s = rs & 0x0f;
                if (s == 0) {
                    if (r == 15) {
                        k += 16;
                    } else {
                        break; // EOB
                    }
                } else {
                    k += r;
                    if (k >= 64) {
                        throw std::invalid_argument("JPEG AC run exceeds 64 coefficients");
                    }
                    blk[k] = static_cast<std::int16_t>(receive_extend(br.read_bits(s), s));
                    ++k;
                }
            }
            return;
        }

        // Progressive modes
        if (ss == 0 && se == 0) {
            if (ah == 0) {
                const std::uint8_t s_dc = br.decode_huff(st.dc_tables[td]);
                if (s_dc > 15) {
                    throw std::invalid_argument("Invalid JPEG progressive DC category");
                }
                const std::int32_t diff = receive_extend(br.read_bits(s_dc), s_dc);
                comp.last_dc += diff;
                blk[0] = static_cast<std::int16_t>(
                    static_cast<std::uint16_t>(static_cast<std::int16_t>(comp.last_dc)) << al);
            } else {
                const std::uint32_t bit = br.read_bit();
                blk[0] = static_cast<std::int16_t>(
                    static_cast<std::uint16_t>(blk[0]) | static_cast<std::uint16_t>(bit << al));
            }
            return;
        }

        const auto& ac_tab = st.ac_tables[ta];
        if (ah == 0) {
            if (eobrun > 0) {
                --eobrun;
                return;
            }
            int k = ss;
            while (k <= se) {
                const std::uint8_t rs = br.decode_huff(ac_tab);
                const int r = (rs >> 4) & 0x0f;
                const int s = rs & 0x0f;
                if (s == 0) {
                    if (r == 15) {
                        k += 16;
                        if (k > se + 1) {
                            throw std::invalid_argument("Progressive JPEG ZRL exceeds spectral end");
                        }
                    } else {
                        eobrun = (1u << r) + br.read_bits(r) - 1u;
                        break;
                    }
                } else {
                    k += r;
                    if (k > se) {
                        throw std::invalid_argument("Progressive JPEG AC run exceeds spectral end");
                    }
                    const std::int32_t val = receive_extend(br.read_bits(s), s);
                    blk[k] = static_cast<std::int16_t>(val * (1 << al));
                    ++k;
                }
            }
            return;
        }

        // Progressive AC refinement (ah > 0)
        const std::int32_t p1 = 1 << al;
        const std::int32_t m1 = -(1 << al);
        auto refine_nz = [&](std::int16_t& coeff) {
            if (br.read_bit() != 0) {
                if ((coeff & p1) == 0) {
                    coeff = static_cast<std::int16_t>(coeff + (coeff > 0 ? p1 : m1));
                }
            }
        };

        if (eobrun > 0) {
            for (int k = ss; k <= se; ++k) {
                if (blk[k] != 0) refine_nz(blk[k]);
            }
            --eobrun;
            return;
        }

        int k = ss;
        while (k <= se) {
            const std::uint8_t rs = br.decode_huff(ac_tab);
            int r = (rs >> 4) & 0x0f;
            const int s = rs & 0x0f;
            if (s != 0) {
                if (s != 1) {
                    throw std::invalid_argument("Invalid magnitude in progressive AC refinement");
                }
                const std::int32_t new_val = (br.read_bit() != 0) ? p1 : m1;
                while (k <= se) {
                    if (blk[k] != 0) {
                        refine_nz(blk[k]);
                    } else {
                        if (r == 0) break;
                        --r;
                    }
                    ++k;
                }
                if (k > se) {
                    throw std::invalid_argument("Progressive AC refinement coefficient past spectral end");
                }
                blk[k] = static_cast<std::int16_t>(new_val);
                ++k;
            } else {
                if (r != 15) {
                    eobrun = (1u << r) + br.read_bits(r);
                    for (; k <= se; ++k) {
                        if (blk[k] != 0) refine_nz(blk[k]);
                    }
                    --eobrun;
                    break;
                }
                // ZRL: skip 16 zero-history coefficients, refining non-zeros in between
                int zeros = 15;
                while (k <= se) {
                    if (blk[k] != 0) {
                        refine_nz(blk[k]);
                    } else {
                        if (zeros == 0) break;
                        --zeros;
                    }
                    ++k;
                }
                if (k > se) {
                    throw std::invalid_argument("Progressive AC refinement ZRL past spectral end");
                }
                ++k;
            }
        }
    };

    if (ns == 1) {
        const auto& s0 = sel[0];
        const auto& comp = st.comps[s0.comp_idx];
        for (std::size_t by = 0; by < comp.scan_by; ++by) {
            for (std::size_t bx = 0; bx < comp.scan_bx; ++bx) {
                handle_restart();
                decode_block(s0.comp_idx, bx, by, s0.td, s0.ta);
            }
        }
    } else {
        for (std::size_t my = 0; my < st.mcu_h; ++my) {
            for (std::size_t mx = 0; mx < st.mcu_w; ++mx) {
                handle_restart();
                for (const auto& s : sel) {
                    const auto& comp = st.comps[s.comp_idx];
                    for (std::size_t vy = 0; vy < comp.vi; ++vy) {
                        for (std::size_t hx = 0; hx < comp.hi; ++hx) {
                            decode_block(s.comp_idx, mx * comp.hi + hx, my * comp.vi + vy, s.td, s.ta);
                        }
                    }
                }
            }
        }
    }

    st.has_scan = true;

    // Advance past any remaining entropy-coded data bytes up to the next marker (0xFF != 0x00).
    std::size_t pos = br.pos;
    while (pos < stream_size) {
        if (stream_data[pos] == 0xffu) {
            if (pos + 1 < stream_size && stream_data[pos + 1] == 0x00u) {
                pos += 2;
                continue;
            }
            break;
        }
        ++pos;
    }
    return pos;
}

// ============================================================================
// JPEG Encoder Tables (ITU-T T.81 Annex K)
// ============================================================================

constexpr std::array<std::uint8_t, 64> kAnnexKLumaQuant{{
    16, 11, 10, 16,  24,  40,  51,  61,
    12, 12, 14, 19,  26,  58,  60,  55,
    14, 13, 16, 24,  40,  57,  69,  56,
    14, 17, 22, 29,  51,  87,  80,  62,
    18, 22, 37, 56,  68, 109, 103,  77,
    24, 35, 55, 64,  81, 104, 113,  92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103,  99
}};

constexpr std::array<std::uint8_t, 64> kAnnexKChromaQuant{{
    17, 18, 24, 47, 99, 99, 99, 99,
    18, 21, 26, 66, 99, 99, 99, 99,
    24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99
}};

constexpr std::array<std::uint8_t, 16> kDcLumaBits{0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0};
constexpr std::array<std::uint8_t, 12> kDcLumaVals{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};

constexpr std::array<std::uint8_t, 16> kDcChromaBits{0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0};
constexpr std::array<std::uint8_t, 12> kDcChromaVals{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};

constexpr std::array<std::uint8_t, 16> kAcLumaBits{0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 125};
constexpr std::array<std::uint8_t, 162> kAcLumaVals{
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

constexpr std::array<std::uint8_t, 16> kAcChromaBits{0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 119};
constexpr std::array<std::uint8_t, 162> kAcChromaVals{
    0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
    0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0,
    0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26,
    0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
    0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
    0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
    0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5,
    0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3,
    0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda,
    0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa
};

struct HuffEncodeTable {
    std::array<std::uint16_t, 256> code{};
    std::array<std::uint8_t, 256> len{};
};

template <std::size_t N>
HuffEncodeTable build_encode_huff(
    const std::array<std::uint8_t, 16>& bits,
    const std::array<std::uint8_t, N>& vals) noexcept {
    HuffEncodeTable tbl{};
    std::uint16_t c = 0;
    std::size_t idx = 0;
    for (int l = 1; l <= 16; ++l) {
        const std::size_t cnt = bits[static_cast<std::size_t>(l - 1)];
        for (std::size_t k = 0; k < cnt; ++k) {
            const std::uint8_t sym = vals[idx++];
            tbl.code[sym] = c++;
            tbl.len[sym] = static_cast<std::uint8_t>(l);
        }
        c = static_cast<std::uint16_t>(c << 1);
    }
    return tbl;
}

struct JpegBitWriter {
    std::vector<std::uint8_t>& out;
    std::uint32_t bitbuf = 0;
    int bitcnt = 0;

    void write_bits(std::uint32_t bits, int n) {
        bitbuf = (bitbuf << n) | (bits & ((1u << n) - 1u));
        bitcnt += n;
        while (bitcnt >= 8) {
            const std::uint8_t b = static_cast<std::uint8_t>((bitbuf >> (bitcnt - 8)) & 0xffu);
            out.push_back(b);
            if (b == 0xffu) {
                out.push_back(0x00u); // JPEG byte-stuffing
            }
            bitcnt -= 8;
        }
    }

    void flush_pad_ones() {
        if (bitcnt > 0) {
            const int pad = 8 - bitcnt;
            write_bits((1u << pad) - 1u, pad);
        }
    }
};

inline int bit_category(std::int32_t val) noexcept {
    std::uint32_t abs_v = static_cast<std::uint32_t>(val < 0 ? -val : val);
    int s = 0;
    while (abs_v > 0) {
        abs_v >>= 1;
        ++s;
    }
    return s;
}

void encode_block(
    JpegBitWriter& bw,
    const double pixels[64],
    const std::uint8_t qtable_nat[64],
    std::int32_t& prev_dc,
    const HuffEncodeTable& dc_huff,
    const HuffEncodeTable& ac_huff) {
    double dct[64];
    fdct_8x8(pixels, dct);

    std::array<std::int32_t, 64> zz{};
    for (std::size_t k = 0; k < 64; ++k) {
        const std::size_t nat = kZigZag[k];
        zz[k] = static_cast<std::int32_t>(std::lround(dct[nat] / static_cast<double>(qtable_nat[nat])));
    }

    const std::int32_t dc = zz[0];
    const std::int32_t diff = dc - prev_dc;
    prev_dc = dc;
    const int s_dc = bit_category(diff);
    bw.write_bits(dc_huff.code[static_cast<std::size_t>(s_dc)], dc_huff.len[static_cast<std::size_t>(s_dc)]);
    if (s_dc > 0) {
        const std::uint32_t bits = (diff < 0)
            ? static_cast<std::uint32_t>(diff + ((1 << s_dc) - 1))
            : static_cast<std::uint32_t>(diff);
        bw.write_bits(bits, s_dc);
    }

    int last_nz = 63;
    while (last_nz > 0 && zz[static_cast<std::size_t>(last_nz)] == 0) {
        --last_nz;
    }
    int zero_run = 0;
    for (int k = 1; k <= last_nz; ++k) {
        const std::int32_t ac = zz[static_cast<std::size_t>(k)];
        if (ac == 0) {
            ++zero_run;
            if (zero_run == 16) {
                bw.write_bits(ac_huff.code[0xf0u], ac_huff.len[0xf0u]); // ZRL
                zero_run = 0;
            }
        } else {
            const int s = bit_category(ac);
            const std::uint8_t rs = static_cast<std::uint8_t>((zero_run << 4) | s);
            bw.write_bits(ac_huff.code[rs], ac_huff.len[rs]);
            const std::uint32_t bits = (ac < 0)
                ? static_cast<std::uint32_t>(ac + ((1 << s) - 1))
                : static_cast<std::uint32_t>(ac);
            bw.write_bits(bits, s);
            zero_run = 0;
        }
    }
    if (last_nz < 63) {
        bw.write_bits(ac_huff.code[0x00u], ac_huff.len[0x00u]); // EOB
    }
}

void write_dht_segment(
    std::vector<std::uint8_t>& out,
    std::uint8_t tc_th,
    const std::array<std::uint8_t, 16>& bits,
    const std::uint8_t* vals,
    std::size_t n_vals) {
    out.push_back(0xffu);
    out.push_back(0xc4u);
    append_be16(out, static_cast<std::uint16_t>(2 + 1 + 16 + n_vals));
    out.push_back(tc_th);
    out.insert(out.end(), bits.begin(), bits.end());
    out.insert(out.end(), vals, vals + n_vals);
}

void write_dqt_segment(
    std::vector<std::uint8_t>& out,
    std::uint8_t tq,
    const std::uint8_t qnat[64]) {
    out.push_back(0xffu);
    out.push_back(0xdbu);
    append_be16(out, 2 + 1 + 64);
    out.push_back(tq); // pq=0 (8-bit)
    for (std::size_t k = 0; k < 64; ++k) {
        out.push_back(qnat[kZigZag[k]]);
    }
}

} // namespace

// ============================================================================
// Public JPEG APIs
// ============================================================================

DecodedImage decode_jpeg_bytes(std::span<const std::uint8_t> bytes) {
    if (bytes.size() < 4 || bytes[0] != 0xffu || bytes[1] != 0xd8u) {
        throw std::invalid_argument("Invalid JPEG SOI signature");
    }

    JpegDecoderState st;
    std::size_t pos = 2;
    bool seen_eoi = false;

    while (pos < bytes.size()) {
        while (pos < bytes.size() && bytes[pos] != 0xffu) {
            ++pos;
        }
        while (pos < bytes.size() && bytes[pos] == 0xffu) {
            ++pos;
        }
        if (pos >= bytes.size()) {
            throw std::invalid_argument("Truncated JPEG marker stream");
        }
        const std::uint8_t marker = bytes[pos++];

        if (marker == 0x00u || (marker >= 0xd0u && marker <= 0xd7u) || marker == 0x01u) {
            continue;
        }
        if (marker == 0xd9u) { // EOI
            seen_eoi = true;
            break;
        }
        if (marker == 0xd8u) {
            throw std::invalid_argument("Unexpected JPEG SOI marker inside stream");
        }

        if (pos + 2 > bytes.size()) {
            throw std::invalid_argument("Truncated JPEG marker length");
        }
        const std::uint16_t seg_len = read_be16(bytes.data() + pos);
        pos += 2;
        if (seg_len < 2 || pos + (seg_len - 2) > bytes.size()) {
            throw std::invalid_argument("Invalid or truncated JPEG marker payload");
        }
        const std::size_t payload_len = static_cast<std::size_t>(seg_len - 2);
        const std::uint8_t* payload = bytes.data() + pos;
        pos += payload_len;

        if (marker == 0xc0u) { // SOF0 Baseline
            parse_sof(st, false, payload, payload_len);
        } else if (marker == 0xc2u) { // SOF2 Progressive
            parse_sof(st, true, payload, payload_len);
        } else if (marker >= 0xc1u && marker <= 0xcfu && marker != 0xc4u && marker != 0xc8u && marker != 0xccu) {
            throw std::invalid_argument("Unsupported JPEG SOF frame encoding");
        } else if (marker == 0xc4u) { // DHT
            parse_dht(st, payload, payload_len);
        } else if (marker == 0xdbu) { // DQT
            parse_dqt(st, payload, payload_len);
        } else if (marker == 0xddu) { // DRI
            if (payload_len != 2) {
                throw std::invalid_argument("Invalid JPEG DRI marker length");
            }
            st.restart_interval = read_be16(payload);
        } else if (marker == 0xdau) { // SOS
            pos = decode_sos(st, payload, payload_len, bytes.data(), bytes.size(), pos);
        } else if (marker == 0xeeu) { // APP14 (Adobe)
            if (payload_len >= 12 && std::memcmp(payload, "Adobe", 5) == 0) {
                st.has_adobe_app14 = true;
                st.adobe_transform = payload[11];
            }
        } else {
            // Skip APPn, COM, etc.
        }
    }

    if (!seen_eoi || !st.has_sof || !st.has_scan) {
        throw std::invalid_argument("Truncated or incomplete JPEG stream");
    }

    // Reconstruct per-component 8-bit planes via dequantization + 2D IDCT
    const std::size_t nf = st.comps.size();
    std::vector<std::vector<std::uint8_t>> planes(nf);
    std::vector<std::size_t> plane_strides(nf);

    for (std::size_t ci = 0; ci < nf; ++ci) {
        const auto& comp = st.comps[ci];
        if (!st.qtable_defined[comp.tq]) {
            throw std::invalid_argument("Missing JPEG quantization table for component");
        }
        const auto& qt = st.qtables[comp.tq];
        const std::size_t pw = comp.alloc_bx * 8;
        const std::size_t ph = comp.alloc_by * 8;
        plane_strides[ci] = pw;
        planes[ci].resize(pw * ph, 0);

        for (std::size_t by = 0; by < comp.alloc_by; ++by) {
            for (std::size_t bx = 0; bx < comp.alloc_bx; ++bx) {
                const std::int16_t* zz = comp.coeffs.data() + (by * comp.alloc_bx + bx) * 64;
                double nat[64];
                for (std::size_t k = 0; k < 64; ++k) {
                    nat[kZigZag[k]] = static_cast<double>(zz[k]) * static_cast<double>(qt[k]);
                }
                std::uint8_t* dst = planes[ci].data() + (by * 8) * pw + bx * 8;
                idct_8x8(nat, dst, pw);
            }
        }
    }

    DecodedImage out;
    out.width = st.width;
    out.height = st.height;
    out.channels = nf;
    out.bit_depth = 8;
    out.data.resize(st.height * st.width * nf);

    if (nf == 1) {
        const std::size_t stride = plane_strides[0];
        for (std::size_t y = 0; y < st.height; ++y) {
            std::memcpy(out.data.data() + y * st.width, planes[0].data() + y * stride, st.width);
        }
        return out;
    }

    const bool is_rgb_direct =
        (st.has_adobe_app14 && st.adobe_transform == 0) ||
        (st.comps[0].id == 'R' && st.comps[1].id == 'G' && st.comps[2].id == 'B');

    const std::size_t s0 = plane_strides[0], s1 = plane_strides[1], s2 = plane_strides[2];
    const auto& c0 = st.comps[0];
    const auto& c1 = st.comps[1];
    const auto& c2 = st.comps[2];
    const bool no_subsampling =
        (c0.hi == st.max_h && c0.vi == st.max_v &&
         c1.hi == st.max_h && c1.vi == st.max_v &&
         c2.hi == st.max_h && c2.vi == st.max_v);

    auto comp_dim_w = [&](const JpegComponent& c) -> std::size_t {
        return std::max<std::size_t>(1, (st.width * c.hi + st.max_h - 1) / st.max_h);
    };
    auto comp_dim_h = [&](const JpegComponent& c) -> std::size_t {
        return std::max<std::size_t>(1, (st.height * c.vi + st.max_v - 1) / st.max_v);
    };
    const std::size_t cw0 = comp_dim_w(c0), ch0 = comp_dim_h(c0);
    const std::size_t cw1 = comp_dim_w(c1), ch1 = comp_dim_h(c1);
    const std::size_t cw2 = comp_dim_w(c2), ch2 = comp_dim_h(c2);

    auto sample_comp = [&](std::size_t ci, const JpegComponent& c,
                           std::size_t cw, std::size_t ch, std::size_t stride,
                           std::size_t y, std::size_t x) -> double {
        const auto* p = planes[ci].data();
        if (c.hi == st.max_h && c.vi == st.max_v) {
            return static_cast<double>(p[y * stride + x]);
        }
        const double fy = std::clamp(
            (static_cast<double>(y) + 0.5) * static_cast<double>(c.vi) / static_cast<double>(st.max_v) - 0.5,
            0.0, static_cast<double>(ch - 1));
        const double fx = std::clamp(
            (static_cast<double>(x) + 0.5) * static_cast<double>(c.hi) / static_cast<double>(st.max_h) - 0.5,
            0.0, static_cast<double>(cw - 1));
        const std::size_t y0 = static_cast<std::size_t>(fy);
        const std::size_t x0 = static_cast<std::size_t>(fx);
        const std::size_t y1 = std::min(y0 + 1, ch - 1);
        const std::size_t x1 = std::min(x0 + 1, cw - 1);
        const double wy = fy - static_cast<double>(y0);
        const double wx = fx - static_cast<double>(x0);
        const double v00 = static_cast<double>(p[y0 * stride + x0]);
        const double v01 = static_cast<double>(p[y0 * stride + x1]);
        const double v10 = static_cast<double>(p[y1 * stride + x0]);
        const double v11 = static_cast<double>(p[y1 * stride + x1]);
        const double top = v00 + (v01 - v00) * wx;
        const double bot = v10 + (v11 - v10) * wx;
        return top + (bot - top) * wy;
    };

    for (std::size_t y = 0; y < st.height; ++y) {
        std::uint8_t* dst = out.data.data() + y * st.width * 3;
        if (no_subsampling) {
            const std::uint8_t* p0 = planes[0].data() + y * s0;
            const std::uint8_t* p1 = planes[1].data() + y * s1;
            const std::uint8_t* p2 = planes[2].data() + y * s2;
            for (std::size_t x = 0; x < st.width; ++x) {
                if (is_rgb_direct) {
                    dst[3 * x] = p0[x];
                    dst[3 * x + 1] = p1[x];
                    dst[3 * x + 2] = p2[x];
                } else {
                    const double Y = static_cast<double>(p0[x]);
                    const double Cb = static_cast<double>(p1[x]) - 128.0;
                    const double Cr = static_cast<double>(p2[x]) - 128.0;
                    dst[3 * x]     = clamp_u8(Y + 1.402 * Cr);
                    dst[3 * x + 1] = clamp_u8(Y - 0.344136 * Cb - 0.714136 * Cr);
                    dst[3 * x + 2] = clamp_u8(Y + 1.772 * Cb);
                }
            }
        } else {
            for (std::size_t x = 0; x < st.width; ++x) {
                const double s_0 = sample_comp(0, c0, cw0, ch0, s0, y, x);
                const double s_1 = sample_comp(1, c1, cw1, ch1, s1, y, x);
                const double s_2 = sample_comp(2, c2, cw2, ch2, s2, y, x);
                if (is_rgb_direct) {
                    dst[3 * x]     = clamp_u8(s_0);
                    dst[3 * x + 1] = clamp_u8(s_1);
                    dst[3 * x + 2] = clamp_u8(s_2);
                } else {
                    const double Y = s_0;
                    const double Cb = s_1 - 128.0;
                    const double Cr = s_2 - 128.0;
                    dst[3 * x]     = clamp_u8(Y + 1.402 * Cr);
                    dst[3 * x + 1] = clamp_u8(Y - 0.344136 * Cb - 0.714136 * Cr);
                    dst[3 * x + 2] = clamp_u8(Y + 1.772 * Cb);
                }
            }
        }
    }
    return out;
}

std::vector<std::uint8_t> encode_jpeg_bytes(
    const std::uint8_t* data,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    int quality,
    const std::string& subsampling) {
    if (!data) {
        throw std::invalid_argument("JPEG encoder received null pixel buffer");
    }
    if (height == 0 || width == 0 || height > 65535u || width > 65535u ||
        width > kMaxJpegPixels / height) {
        throw std::invalid_argument("JPEG dimensions must be in 1..65535 and within memory limits");
    }
    if (channels != 1 && channels != 3) {
        throw std::invalid_argument("JPEG encoder expects 1-channel gray or 3-channel RGB uint8 image");
    }
    if (quality < 1 || quality > 100) {
        throw std::invalid_argument("JPEG quality must be in 1..100");
    }
    if (subsampling != "420" && subsampling != "444") {
        throw std::invalid_argument("JPEG subsampling must be '420' or '444'");
    }

    const int scale = (quality < 50) ? (5000 / quality) : (200 - 2 * quality);
    std::array<std::uint8_t, 64> q_luma{};
    std::array<std::uint8_t, 64> q_chroma{};
    for (std::size_t i = 0; i < 64; ++i) {
        const int ql = (static_cast<int>(kAnnexKLumaQuant[i]) * scale + 50) / 100;
        const int qc = (static_cast<int>(kAnnexKChromaQuant[i]) * scale + 50) / 100;
        q_luma[i] = static_cast<std::uint8_t>(std::clamp(ql, 1, 255));
        q_chroma[i] = static_cast<std::uint8_t>(std::clamp(qc, 1, 255));
    }

    static const HuffEncodeTable kDcLuma = build_encode_huff(kDcLumaBits, kDcLumaVals);
    static const HuffEncodeTable kDcChroma = build_encode_huff(kDcChromaBits, kDcChromaVals);
    static const HuffEncodeTable kAcLuma = build_encode_huff(kAcLumaBits, kAcLumaVals);
    static const HuffEncodeTable kAcChroma = build_encode_huff(kAcChromaBits, kAcChromaVals);

    const bool use_420 = (channels == 3 && subsampling == "420");
    const std::size_t mcu_px_w = use_420 ? 16 : 8;
    const std::size_t mcu_px_h = use_420 ? 16 : 8;
    const std::size_t mcu_w = (width + mcu_px_w - 1) / mcu_px_w;
    const std::size_t mcu_h = (height + mcu_px_h - 1) / mcu_px_h;

    std::vector<std::uint8_t> out;
    out.reserve(width * height / 2 + 1024);

    // SOI
    out.push_back(0xffu);
    out.push_back(0xd8u);

    // APP0 JFIF 1.01
    static constexpr std::array<std::uint8_t, 18> kJfifApp0{
        0xff, 0xe0, 0x00, 0x10, 'J', 'F', 'I', 'F', 0x00,
        0x01, 0x01, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00
    };
    out.insert(out.end(), kJfifApp0.begin(), kJfifApp0.end());

    // DQT
    write_dqt_segment(out, 0, q_luma.data());
    if (channels == 3) {
        write_dqt_segment(out, 1, q_chroma.data());
    }

    // SOF0
    out.push_back(0xffu);
    out.push_back(0xc0u);
    append_be16(out, static_cast<std::uint16_t>(8 + 3 * channels));
    out.push_back(8); // precision
    append_be16(out, static_cast<std::uint16_t>(height));
    append_be16(out, static_cast<std::uint16_t>(width));
    out.push_back(static_cast<std::uint8_t>(channels));
    if (channels == 1) {
        out.push_back(1);
        out.push_back(0x11u);
        out.push_back(0);
    } else {
        out.push_back(1);
        out.push_back(use_420 ? 0x22u : 0x11u);
        out.push_back(0);
        out.push_back(2);
        out.push_back(0x11u);
        out.push_back(1);
        out.push_back(3);
        out.push_back(0x11u);
        out.push_back(1);
    }

    // DHT
    write_dht_segment(out, 0x00u, kDcLumaBits, kDcLumaVals.data(), kDcLumaVals.size());
    write_dht_segment(out, 0x10u, kAcLumaBits, kAcLumaVals.data(), kAcLumaVals.size());
    if (channels == 3) {
        write_dht_segment(out, 0x01u, kDcChromaBits, kDcChromaVals.data(), kDcChromaVals.size());
        write_dht_segment(out, 0x11u, kAcChromaBits, kAcChromaVals.data(), kAcChromaVals.size());
    }

    // SOS
    out.push_back(0xffu);
    out.push_back(0xdau);
    append_be16(out, static_cast<std::uint16_t>(6 + 2 * channels));
    out.push_back(static_cast<std::uint8_t>(channels));
    out.push_back(1);
    out.push_back(0x00u);
    if (channels == 3) {
        out.push_back(2);
        out.push_back(0x11u);
        out.push_back(3);
        out.push_back(0x11u);
    }
    out.push_back(0);  // Ss
    out.push_back(63); // Se
    out.push_back(0);  // Ah/Al

    JpegBitWriter bw{out};
    std::int32_t prev_y = 0;
    std::int32_t prev_cb = 0;
    std::int32_t prev_cr = 0;

    auto sample_rgb = [&](std::size_t y, std::size_t x, double& Y, double& Cb, double& Cr) {
        const std::size_t cy = std::min(y, height - 1);
        const std::size_t cx = std::min(x, width - 1);
        const std::uint8_t* px = data + (cy * width + cx) * 3;
        const double r = static_cast<double>(px[0]);
        const double g = static_cast<double>(px[1]);
        const double b = static_cast<double>(px[2]);
        Y  =  0.299 * r + 0.587 * g + 0.114 * b - 128.0;
        Cb = -0.168736 * r - 0.331264 * g + 0.5 * b;
        Cr =  0.5 * r - 0.418688 * g - 0.081312 * b;
    };

    for (std::size_t my = 0; my < mcu_h; ++my) {
        for (std::size_t mx = 0; mx < mcu_w; ++mx) {
            if (channels == 1) {
                double y_blk[64];
                for (std::size_t r = 0; r < 8; ++r) {
                    const std::size_t cy = std::min(my * 8 + r, height - 1);
                    for (std::size_t c = 0; c < 8; ++c) {
                        const std::size_t cx = std::min(mx * 8 + c, width - 1);
                        y_blk[r * 8 + c] = static_cast<double>(data[cy * width + cx]) - 128.0;
                    }
                }
                encode_block(bw, y_blk, q_luma.data(), prev_y, kDcLuma, kAcLuma);
            } else if (!use_420) {
                double y_blk[64], cb_blk[64], cr_blk[64];
                for (std::size_t r = 0; r < 8; ++r) {
                    for (std::size_t c = 0; c < 8; ++c) {
                        const std::size_t idx = r * 8 + c;
                        sample_rgb(my * 8 + r, mx * 8 + c, y_blk[idx], cb_blk[idx], cr_blk[idx]);
                    }
                }
                encode_block(bw, y_blk, q_luma.data(), prev_y, kDcLuma, kAcLuma);
                encode_block(bw, cb_blk, q_chroma.data(), prev_cb, kDcChroma, kAcChroma);
                encode_block(bw, cr_blk, q_chroma.data(), prev_cr, kDcChroma, kAcChroma);
            } else {
                // 4:2:0: 16x16 MCU -> four 8x8 Y blocks + one 8x8 Cb + one 8x8 Cr
                double y_16x16[256];
                double cb_blk[64];
                double cr_blk[64];
                const std::size_t y0 = my * 16;
                const std::size_t x0 = mx * 16;
                for (std::size_t by = 0; by < 8; ++by) {
                    for (std::size_t bx = 0; bx < 8; ++bx) {
                        double cb_sum = 0.0;
                        double cr_sum = 0.0;
                        for (std::size_t dy = 0; dy < 2; ++dy) {
                            for (std::size_t dx = 0; dx < 2; ++dx) {
                                const std::size_t ry = 2 * by + dy;
                                const std::size_t rx = 2 * bx + dx;
                                double yv = 0.0, cbv = 0.0, crv = 0.0;
                                sample_rgb(y0 + ry, x0 + rx, yv, cbv, crv);
                                y_16x16[ry * 16 + rx] = yv;
                                cb_sum += cbv;
                                cr_sum += crv;
                            }
                        }
                        cb_blk[by * 8 + bx] = 0.25 * cb_sum;
                        cr_blk[by * 8 + bx] = 0.25 * cr_sum;
                    }
                }
                for (std::size_t qy = 0; qy < 2; ++qy) {
                    for (std::size_t qx = 0; qx < 2; ++qx) {
                        double y_sub[64];
                        for (std::size_t r = 0; r < 8; ++r) {
                            for (std::size_t c = 0; c < 8; ++c) {
                                y_sub[r * 8 + c] = y_16x16[(qy * 8 + r) * 16 + (qx * 8 + c)];
                            }
                        }
                        encode_block(bw, y_sub, q_luma.data(), prev_y, kDcLuma, kAcLuma);
                    }
                }
                encode_block(bw, cb_blk, q_chroma.data(), prev_cb, kDcChroma, kAcChroma);
                encode_block(bw, cr_blk, q_chroma.data(), prev_cr, kDcChroma, kAcChroma);
            }
        }
    }

    bw.flush_pad_ones();
    // EOI
    out.push_back(0xffu);
    out.push_back(0xd9u);
    return out;
}

} // namespace slimcv::io
