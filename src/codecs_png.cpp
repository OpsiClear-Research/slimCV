#include "slimcv/codecs_png_jpeg.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace slimcv::io {

namespace {

constexpr std::array<std::uint32_t, 256> make_crc32_table() noexcept {
    std::array<std::uint32_t, 256> t{};
    for (std::uint32_t i = 0; i < 256; ++i) {
        std::uint32_t c = i;
        for (int k = 0; k < 8; ++k) {
            c = (c & 1u) ? (0xedb88320u ^ (c >> 1)) : (c >> 1);
        }
        t[i] = c;
    }
    return t;
}

constexpr auto kCrc32Table = make_crc32_table();

inline std::uint16_t read_be16(const std::uint8_t* p) noexcept {
    return static_cast<std::uint16_t>((static_cast<unsigned>(p[0]) << 8) | p[1]);
}

inline std::uint32_t read_be32(const std::uint8_t* p) noexcept {
    return (static_cast<std::uint32_t>(p[0]) << 24) |
           (static_cast<std::uint32_t>(p[1]) << 16) |
           (static_cast<std::uint32_t>(p[2]) << 8) |
           static_cast<std::uint32_t>(p[3]);
}

inline void append_be16(std::vector<std::uint8_t>& out, std::uint16_t v) {
    out.push_back(static_cast<std::uint8_t>((v >> 8) & 0xffu));
    out.push_back(static_cast<std::uint8_t>(v & 0xffu));
}

inline void append_be32(std::vector<std::uint8_t>& out, std::uint32_t v) {
    out.push_back(static_cast<std::uint8_t>((v >> 24) & 0xffu));
    out.push_back(static_cast<std::uint8_t>((v >> 16) & 0xffu));
    out.push_back(static_cast<std::uint8_t>((v >> 8) & 0xffu));
    out.push_back(static_cast<std::uint8_t>(v & 0xffu));
}

inline std::uint32_t reverse_bits(std::uint32_t code, int len) noexcept {
    std::uint32_t rev = 0;
    for (int i = 0; i < len; ++i) {
        rev = (rev << 1) | (code & 1u);
        code >>= 1;
    }
    return rev;
}

// ============================================================================
// RFC 1951 DEFLATE Inflate
// ============================================================================

struct DeflateBitReader {
    const std::uint8_t* src = nullptr;
    std::size_t size = 0;
    std::size_t pos = 0;
    std::uint64_t bitbuf = 0;
    int bitcnt = 0;

    void fill(int needed) {
        while (bitcnt < needed && pos < size) {
            bitbuf |= static_cast<std::uint64_t>(src[pos++]) << bitcnt;
            bitcnt += 8;
        }
    }

    std::uint32_t read_bits(int n) {
        if (n == 0) return 0;
        fill(n);
        if (bitcnt < n) {
            throw std::invalid_argument("Truncated zlib/deflate stream");
        }
        const std::uint32_t val = static_cast<std::uint32_t>(bitbuf & ((1ULL << n) - 1ULL));
        bitbuf >>= n;
        bitcnt -= n;
        return val;
    }

    std::uint32_t read_bit() {
        fill(1);
        if (bitcnt < 1) {
            throw std::invalid_argument("Truncated zlib/deflate stream");
        }
        const std::uint32_t val = static_cast<std::uint32_t>(bitbuf & 1ULL);
        bitbuf >>= 1;
        --bitcnt;
        return val;
    }

    void align_byte() noexcept {
        const int drop = bitcnt & 7;
        bitbuf >>= drop;
        bitcnt -= drop;
    }

    std::uint8_t read_aligned_byte() {
        if (bitcnt >= 8) {
            const auto b = static_cast<std::uint8_t>(bitbuf & 0xffu);
            bitbuf >>= 8;
            bitcnt -= 8;
            return b;
        }
        if (pos >= size) {
            throw std::invalid_argument("Truncated zlib/deflate stream");
        }
        return src[pos++];
    }

    std::uint16_t read_aligned_le16() {
        const std::uint16_t lo = read_aligned_byte();
        const std::uint16_t hi = read_aligned_byte();
        return static_cast<std::uint16_t>(lo | (hi << 8));
    }

    std::size_t remaining_aligned_bytes() const noexcept {
        return static_cast<std::size_t>(bitcnt / 8) + (size - pos);
    }

    void copy_aligned_bytes(std::vector<std::uint8_t>& out, std::size_t count) {
        if (count > remaining_aligned_bytes()) {
            throw std::invalid_argument("Truncated stored deflate block");
        }
        while (count > 0 && bitcnt >= 8) {
            out.push_back(read_aligned_byte());
            --count;
        }
        if (count > 0) {
            const std::size_t old_sz = out.size();
            out.resize(old_sz + count);
            std::memcpy(out.data() + old_sz, src + pos, count);
            pos += count;
        }
    }
};

struct InflateHuffman {
    static constexpr int kFastBits = 9;
    static constexpr int kFastSize = 1 << kFastBits;
    static constexpr int kMaxBits = 15;

    bool empty = true;
    std::array<std::uint16_t, kFastSize> fast{};
    std::array<std::uint32_t, kMaxBits + 1> first_code{};
    std::array<std::uint32_t, kMaxBits + 1> count{};
    std::array<std::uint32_t, kMaxBits + 1> first_idx{};
    std::vector<std::uint16_t> sorted_syms;

    void build(const std::uint8_t* lengths, std::size_t num_syms) {
        std::array<std::uint32_t, kMaxBits + 1> bl_count{};
        std::size_t total_syms = 0;
        for (std::size_t i = 0; i < num_syms; ++i) {
            if (lengths[i] > kMaxBits) {
                throw std::invalid_argument("Invalid deflate Huffman code length");
            }
            if (lengths[i] > 0) {
                ++bl_count[lengths[i]];
                ++total_syms;
            }
        }
        if (total_syms == 0) {
            empty = true;
            return;
        }
        empty = false;

        int left = 1;
        for (int bits = 1; bits <= kMaxBits; ++bits) {
            left <<= 1;
            left -= static_cast<int>(bl_count[bits]);
            if (left < 0) {
                throw std::invalid_argument("Oversubscribed deflate Huffman tree");
            }
        }

        std::array<std::uint32_t, kMaxBits + 1> next_code{};
        std::uint32_t code = 0;
        std::uint32_t idx = 0;
        for (int bits = 1; bits <= kMaxBits; ++bits) {
            code = (code + bl_count[bits - 1]) << 1;
            next_code[bits] = code;
            first_code[bits] = code;
            count[bits] = bl_count[bits];
            first_idx[bits] = idx;
            idx += bl_count[bits];
        }

        fast.fill(0xffffu);
        sorted_syms.assign(total_syms, 0);

        for (std::size_t sym = 0; sym < num_syms; ++sym) {
            const int len = lengths[sym];
            if (len == 0) continue;
            const std::uint32_t c = next_code[len]++;
            const std::uint32_t pos = first_idx[len] + (c - first_code[len]);
            sorted_syms[pos] = static_cast<std::uint16_t>(sym);
            if (len <= kFastBits) {
                const std::uint32_t rev = reverse_bits(c, len);
                const std::uint16_t entry = static_cast<std::uint16_t>((sym << 4) | static_cast<std::size_t>(len));
                const std::uint32_t step = 1u << len;
                for (std::uint32_t slot = rev; slot < kFastSize; slot += step) {
                    fast[slot] = entry;
                }
            }
        }
    }

    std::uint16_t decode(DeflateBitReader& r) const {
        if (empty) {
            throw std::invalid_argument("Symbol decoded from empty deflate Huffman tree");
        }
        r.fill(kFastBits);
        if (r.bitcnt > 0) {
            const std::uint16_t entry = fast[r.bitbuf & (kFastSize - 1)];
            if (entry != 0xffffu) {
                const int len = entry & 0x0f;
                if (len <= r.bitcnt) {
                    r.bitbuf >>= len;
                    r.bitcnt -= len;
                    return static_cast<std::uint16_t>(entry >> 4);
                }
            }
        }
        std::uint32_t code = 0;
        for (int len = 1; len <= kMaxBits; ++len) {
            code = (code << 1) | r.read_bit();
            const std::uint32_t cnt = count[len];
            if (cnt > 0 && code >= first_code[len] && (code - first_code[len]) < cnt) {
                return sorted_syms[first_idx[len] + (code - first_code[len])];
            }
        }
        throw std::invalid_argument("Invalid deflate Huffman symbol");
    }
};

constexpr std::array<std::uint16_t, 29> kLenBase{
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
    35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258
};
constexpr std::array<std::uint8_t, 29> kLenExtra{
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
    3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0
};
constexpr std::array<std::uint16_t, 30> kDistBase{
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
    257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577
};
constexpr std::array<std::uint8_t, 30> kDistExtra{
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
    7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13
};
constexpr std::array<std::uint8_t, 19> kClenOrder{
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15
};

void build_fixed_trees(InflateHuffman& litlen, InflateHuffman& dist) {
    std::array<std::uint8_t, 288> ll{};
    for (int i = 0; i <= 143; ++i) ll[i] = 8;
    for (int i = 144; i <= 255; ++i) ll[i] = 9;
    for (int i = 256; i <= 279; ++i) ll[i] = 7;
    for (int i = 280; i <= 287; ++i) ll[i] = 8;
    std::array<std::uint8_t, 32> dl{};
    dl.fill(5);
    litlen.build(ll.data(), ll.size());
    dist.build(dl.data(), dl.size());
}

void build_dynamic_trees(DeflateBitReader& r, InflateHuffman& litlen, InflateHuffman& dist) {
    const std::size_t hlit = r.read_bits(5) + 257;
    const std::size_t hdist = r.read_bits(5) + 1;
    const std::size_t hclen = r.read_bits(4) + 4;
    if (hlit > 286 || hdist > 30) {
        throw std::invalid_argument("Invalid dynamic deflate header counts");
    }

    std::array<std::uint8_t, 19> clen_lens{};
    for (std::size_t i = 0; i < hclen; ++i) {
        clen_lens[kClenOrder[i]] = static_cast<std::uint8_t>(r.read_bits(3));
    }
    InflateHuffman clen_tree;
    clen_tree.build(clen_lens.data(), clen_lens.size());

    const std::size_t total = hlit + hdist;
    std::vector<std::uint8_t> lens(total, 0);
    std::size_t i = 0;
    while (i < total) {
        const std::uint16_t sym = clen_tree.decode(r);
        if (sym < 16) {
            lens[i++] = static_cast<std::uint8_t>(sym);
        } else {
            std::uint8_t val = 0;
            std::size_t rep = 0;
            if (sym == 16) {
                if (i == 0) {
                    throw std::invalid_argument("Invalid repeat code in deflate code lengths");
                }
                val = lens[i - 1];
                rep = 3 + r.read_bits(2);
            } else if (sym == 17) {
                rep = 3 + r.read_bits(3);
            } else if (sym == 18) {
                rep = 11 + r.read_bits(7);
            } else {
                throw std::invalid_argument("Invalid deflate code-length symbol");
            }
            if (i + rep > total) {
                throw std::invalid_argument("Deflate code-length repeat overshoots table");
            }
            for (std::size_t k = 0; k < rep; ++k) {
                lens[i++] = val;
            }
        }
    }
    if (lens[256] == 0) {
        throw std::invalid_argument("Deflate block missing end-of-block symbol");
    }
    litlen.build(lens.data(), hlit);
    dist.build(lens.data() + hlit, hdist);
}

// ============================================================================
// RFC 1951 DEFLATE Deflate (Package-Merge Huffman + LZ77 Hash-Chain)
// ============================================================================

struct DeflateBitWriter {
    std::vector<std::uint8_t> buf;
    std::uint64_t bitbuf = 0;
    int bitcnt = 0;

    void write_bits(std::uint32_t val, int n) {
        bitbuf |= static_cast<std::uint64_t>(val) << bitcnt;
        bitcnt += n;
        while (bitcnt >= 8) {
            buf.push_back(static_cast<std::uint8_t>(bitbuf & 0xffu));
            bitbuf >>= 8;
            bitcnt -= 8;
        }
    }

    void align_byte() {
        if (bitcnt > 0) {
            buf.push_back(static_cast<std::uint8_t>(bitbuf & 0xffu));
            bitbuf = 0;
            bitcnt = 0;
        }
    }
};

struct PMNode {
    std::int32_t sym;
    std::int32_t left;
    std::int32_t right;
};

void count_pm_leaves(const std::vector<PMNode>& pool, std::int32_t id, std::vector<std::uint8_t>& lengths) {
    const auto& node = pool[static_cast<std::size_t>(id)];
    if (node.right < 0) {
        ++lengths[static_cast<std::size_t>(node.sym)];
        return;
    }
    count_pm_leaves(pool, node.left, lengths);
    count_pm_leaves(pool, node.right, lengths);
}

std::vector<std::uint8_t> package_merge_lengths(
    const std::uint32_t* freqs,
    std::size_t num_syms,
    int max_bits) {
    std::vector<std::uint8_t> lengths(num_syms, 0);

    struct SymFreq {
        std::uint64_t weight;
        std::size_t sym;
    };
    std::vector<SymFreq> active;
    active.reserve(num_syms);
    for (std::size_t s = 0; s < num_syms; ++s) {
        if (freqs[s] > 0) {
            active.push_back({freqs[s], s});
        }
    }
    if (active.empty()) {
        return lengths;
    }
    if (active.size() == 1) {
        lengths[active[0].sym] = 1;
        return lengths;
    }

    std::sort(active.begin(), active.end(), [](const SymFreq& a, const SymFreq& b) {
        if (a.weight != b.weight) return a.weight < b.weight;
        return a.sym < b.sym;
    });

    const std::size_t n = active.size();
    std::vector<PMNode> pool;
    pool.reserve(n * static_cast<std::size_t>(max_bits) * 2);

    struct Item {
        std::uint64_t weight;
        std::int32_t node_id;
    };
    std::vector<Item> singletons(n);
    for (std::size_t i = 0; i < n; ++i) {
        const std::int32_t id = static_cast<std::int32_t>(pool.size());
        pool.push_back({static_cast<std::int32_t>(active[i].sym), -1, -1});
        singletons[i] = {active[i].weight, id};
    }

    std::vector<Item> curr = singletons;
    std::vector<Item> pkgs;
    std::vector<Item> next;
    pkgs.reserve(n);
    next.reserve(2 * n);

    for (int lvl = 1; lvl < max_bits; ++lvl) {
        pkgs.clear();
        const std::size_t pairs = curr.size() / 2;
        for (std::size_t i = 0; i < pairs; ++i) {
            const Item& a = curr[2 * i];
            const Item& b = curr[2 * i + 1];
            const std::int32_t id = static_cast<std::int32_t>(pool.size());
            pool.push_back({-1, a.node_id, b.node_id});
            pkgs.push_back({a.weight + b.weight, id});
        }
        next.clear();
        std::size_t si = 0, pi = 0;
        while (si < singletons.size() && pi < pkgs.size()) {
            if (singletons[si].weight <= pkgs[pi].weight) {
                next.push_back(singletons[si++]);
            } else {
                next.push_back(pkgs[pi++]);
            }
        }
        while (si < singletons.size()) next.push_back(singletons[si++]);
        while (pi < pkgs.size()) next.push_back(pkgs[pi++]);
        curr.swap(next);
    }

    const std::size_t take = std::min(curr.size(), 2 * n - 2);
    for (std::size_t i = 0; i < take; ++i) {
        count_pm_leaves(pool, curr[i].node_id, lengths);
    }
    return lengths;
}

void build_canonical_codes(
    const std::uint8_t* lengths,
    std::size_t num_syms,
    std::uint16_t* out_codes_rev) {
    std::array<std::uint32_t, 16> bl_count{};
    for (std::size_t i = 0; i < num_syms; ++i) {
        if (lengths[i] > 0) ++bl_count[lengths[i]];
    }
    std::array<std::uint32_t, 16> next_code{};
    std::uint32_t code = 0;
    for (int bits = 1; bits <= 15; ++bits) {
        code = (code + bl_count[bits - 1]) << 1;
        next_code[bits] = code;
    }
    for (std::size_t i = 0; i < num_syms; ++i) {
        const int len = lengths[i];
        out_codes_rev[i] = len > 0 ? static_cast<std::uint16_t>(reverse_bits(next_code[len]++, len)) : 0;
    }
}

struct LZToken {
    std::uint16_t lit_or_len; // 0..255 literal, >= 257 length code (257..285)
    std::uint16_t len_extra_val;
    std::uint8_t len_extra_bits;
    std::uint8_t dist_sym;
    std::uint16_t dist_extra_val;
    std::uint8_t dist_extra_bits;
};

inline std::size_t find_len_code(std::size_t len) noexcept {
    if (len == 258) return 28;
    std::size_t lo = 0, hi = 27;
    while (lo < hi) {
        const std::size_t mid = (lo + hi + 1) / 2;
        if (kLenBase[mid] <= len) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

inline std::size_t find_dist_code(std::size_t dist) noexcept {
    std::size_t lo = 0, hi = 29;
    while (lo < hi) {
        const std::size_t mid = (lo + hi + 1) / 2;
        if (kDistBase[mid] <= dist) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

void encode_rle_code_lengths(
    const std::uint8_t* lens,
    std::size_t count,
    std::vector<std::uint8_t>& out_syms,
    std::vector<std::uint8_t>& out_extra_bits,
    std::vector<std::uint8_t>& out_extra_vals) {
    std::size_t i = 0;
    while (i < count) {
        const std::uint8_t val = lens[i];
        std::size_t run = 1;
        while (i + run < count && lens[i + run] == val) {
            ++run;
        }
        if (val == 0) {
            while (run >= 11) {
                const std::size_t n = std::min<std::size_t>(run, 138);
                out_syms.push_back(18);
                out_extra_bits.push_back(7);
                out_extra_vals.push_back(static_cast<std::uint8_t>(n - 11));
                i += n;
                run -= n;
            }
            while (run >= 3) {
                const std::size_t n = std::min<std::size_t>(run, 10);
                out_syms.push_back(17);
                out_extra_bits.push_back(3);
                out_extra_vals.push_back(static_cast<std::uint8_t>(n - 3));
                i += n;
                run -= n;
            }
            while (run-- > 0) {
                out_syms.push_back(0);
                out_extra_bits.push_back(0);
                out_extra_vals.push_back(0);
                ++i;
            }
        } else {
            out_syms.push_back(val);
            out_extra_bits.push_back(0);
            out_extra_vals.push_back(0);
            ++i;
            --run;
            while (run >= 3) {
                const std::size_t n = std::min<std::size_t>(run, 6);
                out_syms.push_back(16);
                out_extra_bits.push_back(2);
                out_extra_vals.push_back(static_cast<std::uint8_t>(n - 3));
                i += n;
                run -= n;
            }
            while (run-- > 0) {
                out_syms.push_back(val);
                out_extra_bits.push_back(0);
                out_extra_vals.push_back(0);
                ++i;
            }
        }
    }
}

void emit_deflate_block(
    DeflateBitWriter& w,
    bool bfinal,
    const std::uint8_t* raw_block,
    std::size_t raw_len,
    const std::vector<LZToken>& tokens,
    const std::array<std::uint32_t, 286>& ll_freqs,
    const std::array<std::uint32_t, 30>& d_freqs) {
    // 1. Stored block bit estimate
    const std::size_t stored_bits = (3 + 7) + 32 + raw_len * 8; // worst-case alignment

    // 2. Fixed Huffman bit estimate
    std::array<std::uint8_t, 288> fixed_ll_lens{};
    for (int i = 0; i <= 143; ++i) fixed_ll_lens[i] = 8;
    for (int i = 144; i <= 255; ++i) fixed_ll_lens[i] = 9;
    for (int i = 256; i <= 279; ++i) fixed_ll_lens[i] = 7;
    for (int i = 280; i <= 287; ++i) fixed_ll_lens[i] = 8;
    std::size_t extra_total_bits = 0;
    for (const auto& t : tokens) {
        extra_total_bits += t.len_extra_bits + t.dist_extra_bits;
    }
    std::size_t fixed_bits = 3 + extra_total_bits;
    for (std::size_t i = 0; i < 286; ++i) fixed_bits += static_cast<std::size_t>(ll_freqs[i]) * fixed_ll_lens[i];
    for (std::size_t i = 0; i < 30; ++i) fixed_bits += static_cast<std::size_t>(d_freqs[i]) * 5;

    // 3. Dynamic Huffman trees & bit estimate
    auto dyn_ll_lens = package_merge_lengths(ll_freqs.data(), 286, 15);
    auto dyn_d_lens = package_merge_lengths(d_freqs.data(), 30, 15);

    std::size_t hlit = 257;
    for (std::size_t i = 286; i-- > 257;) {
        if (dyn_ll_lens[i] > 0) { hlit = i + 1; break; }
    }
    std::size_t hdist = 1;
    for (std::size_t i = 30; i-- > 1;) {
        if (dyn_d_lens[i] > 0) { hdist = i + 1; break; }
    }
    std::vector<std::uint8_t> combined_lens;
    combined_lens.reserve(hlit + hdist);
    combined_lens.insert(combined_lens.end(), dyn_ll_lens.begin(), dyn_ll_lens.begin() + static_cast<std::ptrdiff_t>(hlit));
    combined_lens.insert(combined_lens.end(), dyn_d_lens.begin(), dyn_d_lens.begin() + static_cast<std::ptrdiff_t>(hdist));

    std::vector<std::uint8_t> rle_syms, rle_ebits, rle_evals;
    encode_rle_code_lengths(combined_lens.data(), combined_lens.size(), rle_syms, rle_ebits, rle_evals);

    std::array<std::uint32_t, 19> cl_freqs{};
    for (std::uint8_t s : rle_syms) ++cl_freqs[s];
    auto cl_lens = package_merge_lengths(cl_freqs.data(), 19, 7);

    std::size_t hclen = 4;
    for (std::size_t i = 19; i-- > 4;) {
        if (cl_lens[kClenOrder[i]] > 0) { hclen = i + 1; break; }
    }

    std::size_t dyn_bits = 3 + 5 + 5 + 4 + 3 * hclen + extra_total_bits;
    for (std::size_t i = 0; i < rle_syms.size(); ++i) {
        dyn_bits += cl_lens[rle_syms[i]] + rle_ebits[i];
    }
    for (std::size_t i = 0; i < hlit; ++i) dyn_bits += static_cast<std::size_t>(ll_freqs[i]) * dyn_ll_lens[i];
    for (std::size_t i = 0; i < hdist; ++i) dyn_bits += static_cast<std::size_t>(d_freqs[i]) * dyn_d_lens[i];

    if (raw_len <= 65535 && stored_bits <= fixed_bits && stored_bits <= dyn_bits) {
        w.write_bits(bfinal ? 1u : 0u, 1);
        w.write_bits(0u, 2); // Stored
        w.align_byte();
        const auto len16 = static_cast<std::uint16_t>(raw_len);
        const auto nlen16 = static_cast<std::uint16_t>(~len16);
        w.buf.push_back(static_cast<std::uint8_t>(len16 & 0xffu));
        w.buf.push_back(static_cast<std::uint8_t>((len16 >> 8) & 0xffu));
        w.buf.push_back(static_cast<std::uint8_t>(nlen16 & 0xffu));
        w.buf.push_back(static_cast<std::uint8_t>((nlen16 >> 8) & 0xffu));
        w.buf.insert(w.buf.end(), raw_block, raw_block + raw_len);
        return;
    }

    std::array<std::uint16_t, 288> ll_codes{};
    std::array<std::uint16_t, 32> d_codes{};
    std::array<std::uint8_t, 32> fixed_d_lens{};
    const std::uint8_t* use_ll_lens = nullptr;
    const std::uint8_t* use_d_lens = nullptr;

    w.write_bits(bfinal ? 1u : 0u, 1);
    if (dyn_bits < fixed_bits) {
        w.write_bits(2u, 2); // Dynamic Huffman
        w.write_bits(static_cast<std::uint32_t>(hlit - 257), 5);
        w.write_bits(static_cast<std::uint32_t>(hdist - 1), 5);
        w.write_bits(static_cast<std::uint32_t>(hclen - 4), 4);
        for (std::size_t i = 0; i < hclen; ++i) {
            w.write_bits(cl_lens[kClenOrder[i]], 3);
        }
        std::array<std::uint16_t, 19> cl_codes{};
        build_canonical_codes(cl_lens.data(), 19, cl_codes.data());
        for (std::size_t i = 0; i < rle_syms.size(); ++i) {
            const std::uint8_t s = rle_syms[i];
            w.write_bits(cl_codes[s], cl_lens[s]);
            if (rle_ebits[i] > 0) {
                w.write_bits(rle_evals[i], rle_ebits[i]);
            }
        }
        build_canonical_codes(dyn_ll_lens.data(), hlit, ll_codes.data());
        build_canonical_codes(dyn_d_lens.data(), hdist, d_codes.data());
        use_ll_lens = dyn_ll_lens.data();
        use_d_lens = dyn_d_lens.data();
    } else {
        w.write_bits(1u, 2); // Fixed Huffman
        fixed_d_lens.fill(5);
        build_canonical_codes(fixed_ll_lens.data(), 288, ll_codes.data());
        build_canonical_codes(fixed_d_lens.data(), 32, d_codes.data());
        use_ll_lens = fixed_ll_lens.data();
        use_d_lens = fixed_d_lens.data();
    }

    for (const auto& t : tokens) {
        const std::uint16_t ll = t.lit_or_len;
        w.write_bits(ll_codes[ll], use_ll_lens[ll]);
        if (ll >= 257) {
            if (t.len_extra_bits > 0) {
                w.write_bits(t.len_extra_val, t.len_extra_bits);
            }
            w.write_bits(d_codes[t.dist_sym], use_d_lens[t.dist_sym]);
            if (t.dist_extra_bits > 0) {
                w.write_bits(t.dist_extra_val, t.dist_extra_bits);
            }
        }
    }
    w.write_bits(ll_codes[256], use_ll_lens[256]);
}

// ============================================================================
// PNG Filter & Layout Helpers
// ============================================================================

inline constexpr std::array<std::uint8_t, 8> kPngSig{137, 80, 78, 71, 13, 10, 26, 10};
inline constexpr std::size_t kMaxImageBytes = 512u << 20;

struct Adam7Pass {
    std::size_t x, y, dx, dy;
};

inline constexpr std::array<Adam7Pass, 7> kAdam7{{
    {0, 0, 8, 8}, {4, 0, 8, 8}, {0, 4, 4, 8}, {2, 0, 4, 4},
    {0, 2, 2, 4}, {1, 0, 2, 2}, {0, 1, 1, 2}
}};

struct PngMeta {
    std::size_t width = 0;
    std::size_t height = 0;
    unsigned depth = 0;
    unsigned color = 0;
    bool interlace = false;
    std::span<const std::uint8_t> palette;
    std::span<const std::uint8_t> transparency;

    unsigned channels() const {
        switch (color) {
            case 0:
            case 3: return 1;
            case 2: return 3;
            case 4: return 2;
            case 6: return 4;
            default: throw std::invalid_argument("Invalid PNG color type");
        }
    }

    unsigned output_channels() const {
        return (color == 3 ? 3u : channels()) + (transparency.empty() ? 0u : 1u);
    }

    std::size_t row_bytes(std::size_t w) const {
        return depth < 8 ? (w * depth + 7) / 8 : w * channels() * (depth / 8);
    }

    void validate() const {
        const bool packed = (depth == 1 || depth == 2 || depth == 4);
        if (!(depth == 8 || (depth == 16 && color != 3) || (packed && (color == 0 || color == 3)))) {
            throw std::invalid_argument("Invalid PNG bit depth for color type");
        }
        const std::size_t out_ch = output_channels();
        const std::size_t sample_bytes = (depth == 16) ? 2 : 1;
        if (width == 0 || height == 0 ||
            width > kMaxImageBytes / height / out_ch / sample_bytes) {
            throw std::invalid_argument("Invalid or oversized PNG dimensions");
        }
    }

    template <class F>
    void visit_passes(F&& visit) const {
        if (!interlace) {
            visit(Adam7Pass{0, 0, 1, 1}, width, height, row_bytes(width));
            return;
        }
        for (const auto& p : kAdam7) {
            if (width <= p.x || height <= p.y) continue;
            const std::size_t pw = (width - p.x + p.dx - 1) / p.dx;
            const std::size_t ph = (height - p.y + p.dy - 1) / p.dy;
            visit(p, pw, ph, row_bytes(pw));
        }
    }

    std::size_t filtered_size() const {
        std::size_t total = 0;
        visit_passes([&](const Adam7Pass&, std::size_t, std::size_t ph, std::size_t n) {
            total += ph * (n + 1);
        });
        return total;
    }
};

inline int paeth_predictor(int a, int b, int c) noexcept {
    const int p = a + b - c;
    const int pa = std::abs(p - a);
    const int pb = std::abs(p - b);
    const int pc = std::abs(p - c);
    if (pa <= pb && pa <= pc) return a;
    if (pb <= pc) return b;
    return c;
}

void unfilter_scanline(
    std::uint8_t* out,
    const std::uint8_t* raw,
    const std::uint8_t* prev,
    std::size_t n,
    std::size_t bpp) {
    unsigned filter = raw[0];
    const std::uint8_t* in = raw + 1;
    if (!prev && filter == 2) filter = 0;
    if (!prev && filter == 4) filter = 1;
    switch (filter) {
        case 0:
            std::memcpy(out, in, n);
            break;
        case 1:
            std::memcpy(out, in, std::min(n, bpp));
            for (std::size_t i = bpp; i < n; ++i) {
                out[i] = static_cast<std::uint8_t>(in[i] + out[i - bpp]);
            }
            break;
        case 2:
            for (std::size_t i = 0; i < n; ++i) {
                out[i] = static_cast<std::uint8_t>(in[i] + prev[i]);
            }
            break;
        case 3:
            for (std::size_t i = 0; i < n; ++i) {
                const int left = (i < bpp) ? 0 : out[i - bpp];
                const int up = prev ? prev[i] : 0;
                out[i] = static_cast<std::uint8_t>(in[i] + ((left + up) >> 1));
            }
            break;
        case 4:
            for (std::size_t i = 0; i < std::min(n, bpp); ++i) {
                out[i] = static_cast<std::uint8_t>(in[i] + prev[i]);
            }
            for (std::size_t i = bpp; i < n; ++i) {
                out[i] = static_cast<std::uint8_t>(
                    in[i] + paeth_predictor(out[i - bpp], prev[i], prev[i - bpp]));
            }
            break;
        default:
            throw std::invalid_argument("Invalid PNG scanline filter type");
    }
}

void unpack_row_u8(
    const PngMeta& meta,
    const std::uint8_t* row,
    std::uint8_t* dst,
    std::size_t w,
    std::size_t dx) {
    const unsigned ch = meta.channels();
    const unsigned out_ch = meta.output_channels();
    const unsigned depth = meta.depth;
    const unsigned mask = (1u << depth) - 1u;
    const auto alpha = meta.transparency;

    for (std::size_t x = 0; x < w; ++x) {
        std::uint8_t* px = dst + x * dx * out_ch;
        if (meta.color == 3 || depth < 8) {
            const unsigned shift = 8u - depth - static_cast<unsigned>((x * depth) % 8u);
            const unsigned sample = (row[(x * depth) / 8u] >> shift) & mask;
            if (meta.color == 3) {
                if (sample >= meta.palette.size() / 3) {
                    throw std::invalid_argument("Invalid PNG palette index");
                }
                px[0] = meta.palette[3 * sample];
                px[1] = meta.palette[3 * sample + 1];
                px[2] = meta.palette[3 * sample + 2];
                if (!alpha.empty()) {
                    px[3] = (sample < alpha.size()) ? alpha[sample] : 255u;
                }
            } else {
                px[0] = static_cast<std::uint8_t>((sample * 255u) / mask);
                if (!alpha.empty()) {
                    px[1] = (sample == read_be16(alpha.data())) ? 0u : 255u;
                }
            }
        } else {
            bool is_trans = !alpha.empty();
            for (unsigned c = 0; c < ch; ++c) {
                const std::uint8_t s = row[x * ch + c];
                px[c] = s;
                if (is_trans && s != read_be16(alpha.data() + 2 * c)) {
                    is_trans = false;
                }
            }
            if (!alpha.empty()) {
                px[ch] = is_trans ? 0u : 255u;
            }
        }
    }
}

void unpack_row_u16(
    const PngMeta& meta,
    const std::uint8_t* row,
    std::uint16_t* dst,
    std::size_t w,
    std::size_t dx) {
    const unsigned ch = meta.channels();
    const unsigned out_ch = meta.output_channels();
    const auto alpha = meta.transparency;

    for (std::size_t x = 0; x < w; ++x) {
        std::uint16_t* px = dst + x * dx * out_ch;
        bool is_trans = !alpha.empty();
        for (unsigned c = 0; c < ch; ++c) {
            const std::uint16_t s = read_be16(row + (x * ch + c) * 2);
            px[c] = s;
            if (is_trans && s != read_be16(alpha.data() + 2 * c)) {
                is_trans = false;
            }
        }
        if (!alpha.empty()) {
            px[ch] = is_trans ? 0u : 65535u;
        }
    }
}

void append_png_chunk(
    std::vector<std::uint8_t>& out,
    std::string_view type,
    std::span<const std::uint8_t> payload) {
    append_be32(out, static_cast<std::uint32_t>(payload.size()));
    const std::size_t crc_start = out.size();
    out.insert(out.end(), type.begin(), type.end());
    out.insert(out.end(), payload.begin(), payload.end());
    const std::uint32_t c = crc32(std::span<const std::uint8_t>(out.data() + crc_start, 4 + payload.size()));
    append_be32(out, c);
}

} // namespace

// ============================================================================
// Public Checksum & Zlib APIs
// ============================================================================

std::uint32_t crc32(std::span<const std::uint8_t> data, std::uint32_t seed) noexcept {
    std::uint32_t c = ~seed;
    for (std::uint8_t b : data) {
        c = kCrc32Table[(c ^ b) & 0xffu] ^ (c >> 8);
    }
    return ~c;
}

std::uint32_t adler32(std::span<const std::uint8_t> data, std::uint32_t seed) noexcept {
    constexpr std::uint32_t kMod = 65521u;
    std::uint32_t s1 = seed & 0xffffu;
    std::uint32_t s2 = (seed >> 16) & 0xffffu;
    std::size_t i = 0;
    while (i < data.size()) {
        const std::size_t chunk = std::min<std::size_t>(data.size() - i, 5552u);
        for (std::size_t k = 0; k < chunk; ++k) {
            s1 += data[i + k];
            s2 += s1;
        }
        s1 %= kMod;
        s2 %= kMod;
        i += chunk;
    }
    return (s2 << 16) | s1;
}

std::vector<std::uint8_t> zlib_decompress(
    std::span<const std::uint8_t> compressed,
    std::size_t max_output_bytes,
    std::size_t exact_output_bytes) {
    if (compressed.size() < 6) {
        throw std::invalid_argument("Truncated zlib stream");
    }
    const std::uint8_t cmf = compressed[0];
    const std::uint8_t flg = compressed[1];
    if ((cmf & 0x0fu) != 8u || ((cmf >> 4) & 0x0fu) > 7u) {
        throw std::invalid_argument("Unsupported zlib compression method or window");
    }
    if (((static_cast<unsigned>(cmf) << 8) | flg) % 31u != 0) {
        throw std::invalid_argument("Invalid zlib header check bits");
    }
    if ((flg & 0x20u) != 0) {
        throw std::invalid_argument("Unsupported zlib preset dictionary");
    }

    DeflateBitReader reader;
    reader.src = compressed.data() + 2;
    reader.size = compressed.size() - 2;

    std::vector<std::uint8_t> out;
    if (exact_output_bytes > 0) {
        if (exact_output_bytes > max_output_bytes) {
            throw std::invalid_argument("Expected zlib output exceeds limit");
        }
        out.reserve(exact_output_bytes);
    }

    InflateHuffman fixed_ll, fixed_dist;
    bool fixed_built = false;
    InflateHuffman dyn_ll, dyn_dist;

    std::uint32_t bfinal = 0;
    do {
        bfinal = reader.read_bits(1);
        const std::uint32_t btype = reader.read_bits(2);
        if (btype == 0) {
            reader.align_byte();
            const std::uint16_t len = reader.read_aligned_le16();
            const std::uint16_t nlen = reader.read_aligned_le16();
            if ((len ^ nlen) != 0xffffu) {
                throw std::invalid_argument("Corrupt stored deflate block length");
            }
            if (len > max_output_bytes - out.size()) {
                throw std::invalid_argument("Zlib output exceeds maximum allowed size");
            }
            reader.copy_aligned_bytes(out, len);
        } else if (btype == 1 || btype == 2) {
            const InflateHuffman* ll_tree = nullptr;
            const InflateHuffman* d_tree = nullptr;
            if (btype == 1) {
                if (!fixed_built) {
                    build_fixed_trees(fixed_ll, fixed_dist);
                    fixed_built = true;
                }
                ll_tree = &fixed_ll;
                d_tree = &fixed_dist;
            } else {
                build_dynamic_trees(reader, dyn_ll, dyn_dist);
                ll_tree = &dyn_ll;
                d_tree = &dyn_dist;
            }

            while (true) {
                const std::uint16_t sym = ll_tree->decode(reader);
                if (sym < 256) {
                    if (out.size() >= max_output_bytes) {
                        throw std::invalid_argument("Zlib output exceeds maximum allowed size");
                    }
                    out.push_back(static_cast<std::uint8_t>(sym));
                } else if (sym == 256) {
                    break;
                } else {
                    if (sym > 285) {
                        throw std::invalid_argument("Invalid deflate length symbol");
                    }
                    const std::size_t lidx = sym - 257;
                    const std::size_t match_len = kLenBase[lidx] + reader.read_bits(kLenExtra[lidx]);
                    const std::uint16_t dsym = d_tree->decode(reader);
                    if (dsym >= 30) {
                        throw std::invalid_argument("Invalid deflate distance symbol");
                    }
                    const std::size_t match_dist = kDistBase[dsym] + reader.read_bits(kDistExtra[dsym]);
                    if (match_dist == 0 || match_dist > out.size()) {
                        throw std::invalid_argument("Invalid deflate back-reference distance");
                    }
                    if (match_len > max_output_bytes - out.size()) {
                        throw std::invalid_argument("Zlib output exceeds maximum allowed size");
                    }
                    const std::size_t old_sz = out.size();
                    out.resize(old_sz + match_len);
                    for (std::size_t k = 0; k < match_len; ++k) {
                        out[old_sz + k] = out[old_sz - match_dist + k];
                    }
                }
            }
        } else {
            throw std::invalid_argument("Invalid deflate block type");
        }
    } while (!bfinal);

    reader.align_byte();
    if (reader.remaining_aligned_bytes() != 4) {
        throw std::invalid_argument("Invalid or truncated zlib Adler-32 trailer");
    }
    std::array<std::uint8_t, 4> trailer{};
    for (int i = 0; i < 4; ++i) trailer[i] = reader.read_aligned_byte();
    const std::uint32_t expected_adler = read_be32(trailer.data());
    if (adler32(out) != expected_adler) {
        throw std::invalid_argument("Invalid zlib Adler-32 checksum");
    }
    if (exact_output_bytes > 0 && out.size() != exact_output_bytes) {
        throw std::invalid_argument("Zlib stream decoded unexpected byte count");
    }
    return out;
}

std::vector<std::uint8_t> zlib_compress(
    std::span<const std::uint8_t> raw,
    int compression_level) {
    if (compression_level == -1) compression_level = 6;
    if (compression_level < 0 || compression_level > 9) {
        throw std::invalid_argument("PNG/zlib compression_level must be in 0..9");
    }

    DeflateBitWriter writer;
    // Zlib header: CMF=0x78 (deflate, 32K window)
    const std::uint8_t cmf = 0x78u;
    const std::uint8_t flevel = (compression_level == 0) ? 0u
                              : (compression_level <= 3) ? 1u
                              : (compression_level <= 6) ? 2u
                                                         : 3u;
    std::uint8_t flg = static_cast<std::uint8_t>(flevel << 6);
    const unsigned rem = ((static_cast<unsigned>(cmf) << 8) | flg) % 31u;
    if (rem != 0) flg = static_cast<std::uint8_t>(flg + (31u - rem));
    writer.buf.push_back(cmf);
    writer.buf.push_back(flg);

    if (compression_level == 0 || raw.empty()) {
        std::size_t off = 0;
        do {
            const std::size_t chunk = std::min<std::size_t>(raw.size() - off, 65535u);
            const bool bfinal = (off + chunk == raw.size());
            writer.write_bits(bfinal ? 1u : 0u, 1);
            writer.write_bits(0u, 2);
            writer.align_byte();
            const auto len16 = static_cast<std::uint16_t>(chunk);
            const auto nlen16 = static_cast<std::uint16_t>(~len16);
            writer.buf.push_back(static_cast<std::uint8_t>(len16 & 0xffu));
            writer.buf.push_back(static_cast<std::uint8_t>((len16 >> 8) & 0xffu));
            writer.buf.push_back(static_cast<std::uint8_t>(nlen16 & 0xffu));
            writer.buf.push_back(static_cast<std::uint8_t>((nlen16 >> 8) & 0xffu));
            if (chunk > 0) {
                writer.buf.insert(writer.buf.end(), raw.begin() + static_cast<std::ptrdiff_t>(off),
                                  raw.begin() + static_cast<std::ptrdiff_t>(off + chunk));
            }
            off += chunk;
        } while (off < raw.size());
        append_be32(writer.buf, adler32(raw));
        return writer.buf;
    }

    constexpr std::size_t kWindow = 32768u;
    constexpr std::size_t kWindowMask = kWindow - 1u;
    constexpr std::size_t kHashSize = 32768u;
    constexpr std::size_t kHashMask = kHashSize - 1u;
    constexpr std::array<std::size_t, 10> kMaxChain{0, 4, 8, 16, 32, 64, 128, 256, 512, 1024};
    constexpr std::size_t kBlockRawLimit = 32768u;

    const std::size_t max_chain = kMaxChain[static_cast<std::size_t>(compression_level)];
    const bool use_lazy = (compression_level >= 4);

    std::vector<std::int32_t> head(kHashSize, -1);
    std::vector<std::int32_t> prev(kWindow, -1);

    auto hash3 = [&](std::size_t p) -> std::size_t {
        return ((static_cast<std::size_t>(raw[p]) << 10) ^
                (static_cast<std::size_t>(raw[p + 1]) << 5) ^
                static_cast<std::size_t>(raw[p + 2])) & kHashMask;
    };

    auto insert_hash = [&](std::size_t p) {
        if (p + 2 >= raw.size()) return;
        const std::size_t h = hash3(p);
        prev[p & kWindowMask] = head[h];
        head[h] = static_cast<std::int32_t>(p);
    };

    auto find_best_match = [&](std::size_t p, std::size_t& best_dist) -> std::size_t {
        if (p + 2 >= raw.size()) return 0;
        const std::size_t h = hash3(p);
        std::int32_t cur = head[h];
        const std::size_t max_len = std::min<std::size_t>(258u, raw.size() - p);
        const std::size_t min_pos = (p > kWindow) ? (p - kWindow) : 0;
        std::size_t best_len = 2;
        std::size_t chain = 0;

        while (cur >= 0 && static_cast<std::size_t>(cur) >= min_pos && chain < max_chain) {
            const std::size_t c = static_cast<std::size_t>(cur);
            if (raw[c + best_len] == raw[p + best_len] &&
                raw[c] == raw[p] && raw[c + 1] == raw[p + 1]) {
                std::size_t l = 2;
                while (l < max_len && raw[c + l] == raw[p + l]) ++l;
                if (l > best_len) {
                    best_len = l;
                    best_dist = p - c;
                    if (best_len == max_len) break;
                }
            }
            cur = prev[c & kWindowMask];
            ++chain;
        }
        return best_len >= 3 ? best_len : 0;
    };

    std::vector<LZToken> tokens;
    tokens.reserve(kBlockRawLimit);
    std::array<std::uint32_t, 286> ll_freqs{};
    std::array<std::uint32_t, 30> d_freqs{};

    std::size_t block_start = 0;
    std::size_t pos = 0;

    auto flush_block = [&](bool bfinal) {
        ll_freqs[256] = 1;
        emit_deflate_block(
            writer, bfinal,
            raw.data() + block_start, pos - block_start,
            tokens, ll_freqs, d_freqs);
        tokens.clear();
        ll_freqs.fill(0);
        d_freqs.fill(0);
        block_start = pos;
    };

    while (pos < raw.size()) {
        std::size_t dist = 0;
        std::size_t len = find_best_match(pos, dist);
        insert_hash(pos);

        if (len >= 3 && use_lazy && len < 64 && pos + 1 < raw.size()) {
            std::size_t next_dist = 0;
            const std::size_t next_len = find_best_match(pos + 1, next_dist);
            if (next_len > len + 1) {
                // Emit literal and let pos + 1 take the better match
                LZToken tok{};
                tok.lit_or_len = raw[pos];
                tokens.push_back(tok);
                ++ll_freqs[raw[pos]];
                ++pos;
                if (pos - block_start >= kBlockRawLimit || pos == raw.size()) {
                    flush_block(pos == raw.size());
                }
                continue;
            }
        }

        if (len >= 3) {
            const std::size_t lidx = find_len_code(len);
            const std::size_t didx = find_dist_code(dist);
            LZToken tok{};
            tok.lit_or_len = static_cast<std::uint16_t>(257u + lidx);
            tok.len_extra_bits = kLenExtra[lidx];
            tok.len_extra_val = static_cast<std::uint16_t>(len - kLenBase[lidx]);
            tok.dist_sym = static_cast<std::uint8_t>(didx);
            tok.dist_extra_bits = kDistExtra[didx];
            tok.dist_extra_val = static_cast<std::uint16_t>(dist - kDistBase[didx]);
            tokens.push_back(tok);
            ++ll_freqs[tok.lit_or_len];
            ++d_freqs[tok.dist_sym];

            for (std::size_t k = 1; k < len; ++k) {
                insert_hash(pos + k);
            }
            pos += len;
        } else {
            LZToken tok{};
            tok.lit_or_len = raw[pos];
            tokens.push_back(tok);
            ++ll_freqs[raw[pos]];
            ++pos;
        }

        if (pos - block_start >= kBlockRawLimit || pos == raw.size()) {
            flush_block(pos == raw.size());
        }
    }

    writer.align_byte();
    append_be32(writer.buf, adler32(raw));
    return writer.buf;
}

// ============================================================================
// PNG Decoder & Encoder
// ============================================================================

DecodedImage decode_png_bytes(std::span<const std::uint8_t> bytes) {
    if (bytes.size() < kPngSig.size() + 12 ||
        std::memcmp(bytes.data(), kPngSig.data(), kPngSig.size()) != 0) {
        throw std::invalid_argument("Invalid PNG signature");
    }

    PngMeta meta{};
    bool seen_ihdr = false;
    bool seen_idat = false;
    bool ended_idat = false;
    bool seen_iend = false;

    std::size_t single_idat_off = 0;
    std::size_t single_idat_len = 0;
    std::size_t idat_count = 0;
    std::vector<std::uint8_t> joined_idat;

    std::size_t pos = kPngSig.size();
    while (bytes.size() - pos >= 12) {
        const std::uint32_t chunk_len = read_be32(bytes.data() + pos);
        if (chunk_len > 0x7fffffffu || chunk_len > bytes.size() - pos - 12) {
            throw std::invalid_argument("Truncated or oversized PNG chunk");
        }
        const std::string_view type(reinterpret_cast<const char*>(bytes.data() + pos + 4), 4);
        for (char c : type) {
            if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'))) {
                throw std::invalid_argument("Invalid PNG chunk name");
            }
        }
        if (type[2] >= 'a') {
            throw std::invalid_argument("Invalid PNG reserved chunk bit");
        }
        const std::uint32_t expected_crc = read_be32(bytes.data() + pos + 8 + chunk_len);
        const std::uint32_t actual_crc = crc32(bytes.subspan(pos + 4, 4 + chunk_len));
        if (actual_crc != expected_crc) {
            throw std::invalid_argument("Invalid PNG chunk CRC-32");
        }

        const auto payload = bytes.subspan(pos + 8, chunk_len);
        pos += 12 + chunk_len;

        if (!seen_ihdr) {
            if (type != "IHDR" || chunk_len != 13 ||
                payload[10] != 0 || payload[11] != 0 || payload[12] > 1) {
                throw std::invalid_argument("Invalid PNG IHDR chunk");
            }
            meta.width = read_be32(payload.data());
            meta.height = read_be32(payload.data() + 4);
            meta.depth = payload[8];
            meta.color = payload[9];
            meta.interlace = (payload[12] != 0);
            meta.validate();
            seen_ihdr = true;
        } else if (type == "PLTE") {
            if (seen_idat || !meta.palette.empty() || !meta.transparency.empty() ||
                meta.color == 0 || meta.color == 4 || chunk_len == 0 ||
                chunk_len > 768 || (chunk_len % 3) != 0 ||
                (meta.color == 3 && chunk_len / 3 > (1u << meta.depth))) {
                throw std::invalid_argument("Invalid PNG PLTE chunk");
            }
            meta.palette = payload;
        } else if (type == "tRNS") {
            if (seen_idat || !meta.transparency.empty() || chunk_len == 0 ||
                (meta.color == 3
                     ? (chunk_len > meta.palette.size() / 3)
                     : ((meta.color != 0 && meta.color != 2) || chunk_len != 2u * meta.channels()))) {
                throw std::invalid_argument("Invalid PNG tRNS chunk");
            }
            if (meta.color != 3) {
                for (std::size_t i = 0; i < chunk_len; i += 2) {
                    if (read_be16(payload.data() + i) >= (1u << meta.depth)) {
                        throw std::invalid_argument("Invalid PNG transparency key");
                    }
                }
            }
            meta.transparency = payload;
        } else if (type == "IDAT") {
            if (ended_idat || (meta.color == 3 && meta.palette.empty())) {
                throw std::invalid_argument("Invalid PNG IDAT chunk sequence");
            }
            seen_idat = true;
            if (idat_count == 0) {
                single_idat_off = pos - 4 - chunk_len;
                single_idat_len = chunk_len;
            } else {
                if (idat_count == 1) {
                    joined_idat.assign(
                        bytes.data() + single_idat_off,
                        bytes.data() + single_idat_off + single_idat_len);
                }
                joined_idat.insert(joined_idat.end(), payload.begin(), payload.end());
            }
            ++idat_count;
        } else if (type == "IEND") {
            if (chunk_len != 0 || !seen_idat || pos != bytes.size()) {
                throw std::invalid_argument("Invalid PNG IEND chunk");
            }
            seen_iend = true;
            break;
        } else {
            if (seen_idat) {
                ended_idat = true;
            }
            if (type[0] < 'a') {
                throw std::invalid_argument("Unsupported critical PNG chunk");
            }
        }
    }

    if (!seen_iend) {
        throw std::invalid_argument("Truncated PNG stream missing IEND");
    }

    meta.validate();
    const std::size_t expected_filtered = meta.filtered_size();
    const std::span<const std::uint8_t> zlib_span =
        (idat_count == 1)
            ? bytes.subspan(single_idat_off, single_idat_len)
            : std::span<const std::uint8_t>(joined_idat);

    const std::vector<std::uint8_t> raw =
        zlib_decompress(zlib_span, kMaxImageBytes * 2, expected_filtered);

    DecodedImage out;
    out.width = meta.width;
    out.height = meta.height;
    out.channels = meta.output_channels();
    out.bit_depth = (meta.depth == 16) ? 16 : 8;
    const std::size_t sample_bytes = (out.bit_depth == 16) ? 2 : 1;
    out.data.resize(out.height * out.width * out.channels * sample_bytes);

    const std::size_t bpp = meta.row_bytes(1);
    const std::size_t max_row_bytes = meta.row_bytes(meta.width);
    std::vector<std::uint8_t> scratch(max_row_bytes * 2);

    std::size_t raw_off = 0;
    const bool direct_u8 = (!meta.interlace && meta.depth == 8 && meta.color != 3 && meta.transparency.empty());

    meta.visit_passes([&](const Adam7Pass& p, std::size_t pw, std::size_t ph, std::size_t row_bytes) {
        const std::uint8_t* prev = nullptr;
        for (std::size_t y = 0; y < ph; ++y) {
            const std::uint8_t* raw_row = raw.data() + raw_off;
            raw_off += row_bytes + 1;
            const std::size_t dst_y = p.y + y * p.dy;

            if (direct_u8) {
                std::uint8_t* dst = out.data.data() + (dst_y * out.width + p.x) * out.channels;
                unfilter_scanline(dst, raw_row, prev, row_bytes, bpp);
                prev = dst;
            } else {
                const std::uint8_t* unpacked = raw_row + 1;
                if (raw_row[0] != 0) {
                    std::uint8_t* buf = scratch.data() + (y & 1u) * max_row_bytes;
                    unfilter_scanline(buf, raw_row, prev, row_bytes, bpp);
                    unpacked = buf;
                }
                if (out.bit_depth == 16) {
                    auto* dst = reinterpret_cast<std::uint16_t*>(out.data.data()) +
                                (dst_y * out.width + p.x) * out.channels;
                    unpack_row_u16(meta, unpacked, dst, pw, p.dx);
                } else {
                    std::uint8_t* dst = out.data.data() + (dst_y * out.width + p.x) * out.channels;
                    unpack_row_u8(meta, unpacked, dst, pw, p.dx);
                }
                prev = unpacked;
            }
        }
    });

    return out;
}

std::vector<std::uint8_t> encode_png_bytes(
    const void* data,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    int bit_depth,
    int compression_level) {
    if (!data) {
        throw std::invalid_argument("PNG encoder received null pixel buffer");
    }
    if (height == 0 || width == 0) {
        throw std::invalid_argument("PNG encoder requires non-empty image");
    }
    if (channels < 1 || channels > 4) {
        throw std::invalid_argument("PNG encoder expects 1, 2, 3, or 4 channels");
    }
    if (bit_depth != 8 && bit_depth != 16) {
        throw std::invalid_argument("PNG encoder expects bit_depth 8 or 16");
    }
    if (compression_level == -1) compression_level = 6;
    if (compression_level < 0 || compression_level > 9) {
        throw std::invalid_argument("PNG compression_level must be in 0..9");
    }

    const std::size_t sample_bytes = static_cast<std::size_t>(bit_depth / 8);
    if (width > kMaxImageBytes / height / channels / sample_bytes) {
        throw std::invalid_argument("Invalid or oversized PNG dimensions");
    }

    constexpr std::array<std::uint8_t, 4> kColorTypes{0, 4, 2, 6};
    const std::uint8_t color_type = kColorTypes[channels - 1];
    const std::size_t row_bytes = width * channels * sample_bytes;
    const std::size_t bpp = channels * sample_bytes;

    std::vector<std::uint8_t> filtered(height * (row_bytes + 1));
    std::vector<std::uint8_t> prev_row(row_bytes, 0);
    std::vector<std::uint8_t> cur_row(row_bytes);
    std::array<std::vector<std::uint8_t>, 5> cand;
    if (compression_level > 0) {
        for (auto& c : cand) c.resize(row_bytes);
    }

    const auto* src_u8 = static_cast<const std::uint8_t*>(data);
    const auto* src_u16 = static_cast<const std::uint16_t*>(data);

    for (std::size_t y = 0; y < height; ++y) {
        if (bit_depth == 8) {
            std::memcpy(cur_row.data(), src_u8 + y * row_bytes, row_bytes);
        } else {
            const std::uint16_t* row16 = src_u16 + y * width * channels;
            for (std::size_t i = 0; i < width * channels; ++i) {
                const std::uint16_t v = row16[i];
                cur_row[2 * i] = static_cast<std::uint8_t>((v >> 8) & 0xffu);
                cur_row[2 * i + 1] = static_cast<std::uint8_t>(v & 0xffu);
            }
        }

        std::uint8_t* dst = filtered.data() + y * (row_bytes + 1);
        if (compression_level == 0) {
            dst[0] = 0;
            std::memcpy(dst + 1, cur_row.data(), row_bytes);
        } else {
            // Adaptive scanline filter selection using minimum sum of absolute signed residuals.
            std::array<std::uint64_t, 5> sad{};
            for (std::size_t i = 0; i < row_bytes; ++i) {
                const int x = cur_row[i];
                const int a = (i >= bpp) ? cur_row[i - bpp] : 0;
                const int b = (y > 0) ? prev_row[i] : 0;
                const int c = (y > 0 && i >= bpp) ? prev_row[i - bpp] : 0;

                const std::uint8_t f0 = static_cast<std::uint8_t>(x);
                const std::uint8_t f1 = static_cast<std::uint8_t>(x - a);
                const std::uint8_t f2 = static_cast<std::uint8_t>(x - b);
                const std::uint8_t f3 = static_cast<std::uint8_t>(x - ((a + b) >> 1));
                const std::uint8_t f4 = static_cast<std::uint8_t>(x - paeth_predictor(a, b, c));

                cand[0][i] = f0;
                cand[1][i] = f1;
                cand[2][i] = f2;
                cand[3][i] = f3;
                cand[4][i] = f4;

                sad[0] += static_cast<std::uint64_t>(std::abs(static_cast<int>(static_cast<std::int8_t>(f0))));
                sad[1] += static_cast<std::uint64_t>(std::abs(static_cast<int>(static_cast<std::int8_t>(f1))));
                sad[2] += static_cast<std::uint64_t>(std::abs(static_cast<int>(static_cast<std::int8_t>(f2))));
                sad[3] += static_cast<std::uint64_t>(std::abs(static_cast<int>(static_cast<std::int8_t>(f3))));
                sad[4] += static_cast<std::uint64_t>(std::abs(static_cast<int>(static_cast<std::int8_t>(f4))));
            }
            std::size_t best_f = 0;
            for (std::size_t f = 1; f < 5; ++f) {
                if (sad[f] < sad[best_f]) best_f = f;
            }
            dst[0] = static_cast<std::uint8_t>(best_f);
            std::memcpy(dst + 1, cand[best_f].data(), row_bytes);
        }
        prev_row.swap(cur_row);
    }

    const std::vector<std::uint8_t> compressed = zlib_compress(filtered, compression_level);

    std::vector<std::uint8_t> out;
    out.reserve(kPngSig.size() + 25 + 12 + compressed.size() + 12);
    out.insert(out.end(), kPngSig.begin(), kPngSig.end());

    std::vector<std::uint8_t> ihdr;
    ihdr.reserve(13);
    append_be32(ihdr, static_cast<std::uint32_t>(width));
    append_be32(ihdr, static_cast<std::uint32_t>(height));
    ihdr.push_back(static_cast<std::uint8_t>(bit_depth));
    ihdr.push_back(color_type);
    ihdr.push_back(0); // compression
    ihdr.push_back(0); // filter
    ihdr.push_back(0); // non-interlaced
    append_png_chunk(out, "IHDR", ihdr);
    append_png_chunk(out, "IDAT", compressed);
    append_png_chunk(out, "IEND", {});
    return out;
}

} // namespace slimcv::io
