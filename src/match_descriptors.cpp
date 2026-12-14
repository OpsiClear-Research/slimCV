#include "slimcv/match_descriptors.hpp"
#include "slimcv/runtime.hpp"
#include "execution.hpp"

#include <algorithm>
#include <cfenv>
#include <type_traits>
#include <utility>

#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#endif
#if defined(SLIMCV_AVX2) && (defined(_M_X64) || defined(__x86_64__))
#include <immintrin.h>
#define SLIMCV_MATCH_DESC_SIMD
#if defined(_MSC_VER) && !defined(__clang__)
#define SLIMCV_MATCH_DESC_AVX2 __declspec(noinline)
#else
#define SLIMCV_MATCH_DESC_AVX2 __attribute__((target("avx2"), noinline))
#endif
#endif

namespace slimcv {
namespace {

using PackedRow = std::array<std::uint64_t, match_descriptors_max_width / 64>;

#ifdef SLIMCV_MATCH_DESC_SIMD
SLIMCV_MATCH_DESC_AVX2
bool pack_avx2(const std::uint8_t* source, std::size_t width, std::vector<PackedRow>& rows) {
    const auto mask_invalid = _mm256_set1_epi8(static_cast<char>(0xFE));
    for (auto& row : rows) {
        std::size_t start = 0;
        for (; start + 64 <= width; start += 64, source += 64) {
            const auto lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(source));
            const auto hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(source + 32));
            const auto bad = _mm256_and_si256(_mm256_or_si256(lo, hi), mask_invalid);
            if (!_mm256_testz_si256(bad, bad)) return false;
            const auto bits_lo = static_cast<std::uint32_t>(_mm256_movemask_epi8(_mm256_slli_epi16(lo, 7)));
            const auto bits_hi = static_cast<std::uint32_t>(_mm256_movemask_epi8(_mm256_slli_epi16(hi, 7)));
            row[start / 64] = std::uint64_t(bits_lo) | (std::uint64_t(bits_hi) << 32);
        }
        if (start < width) {
            const auto remaining = width - start;
            std::uint64_t word = 0;
            std::size_t k = 0;
            if (remaining >= 32) {
                const auto lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(source));
                const auto bad = _mm256_and_si256(lo, mask_invalid);
                if (!_mm256_testz_si256(bad, bad)) return false;
                word = static_cast<std::uint32_t>(_mm256_movemask_epi8(_mm256_slli_epi16(lo, 7)));
                source += 32;
                k = 32;
            }
            for (; k < remaining; ++k) {
                const auto value = *source++;
                if (value > 1) return false;
                word |= std::uint64_t(value) << k;
            }
            row[start / 64] = word;
        }
    }
    return true;
}
#endif

bool pack(const std::uint8_t* source, std::size_t width, std::vector<PackedRow>& rows) {
#ifdef SLIMCV_MATCH_DESC_SIMD
    if (width >= 32 && has_avx2())
        return pack_avx2(source, width, rows);
#endif
    for (auto& row : rows) {
        for (std::size_t start = 0; start < width; start += 64) {
            const auto bits = std::min<std::size_t>(64, width - start);
            std::uint64_t word = 0;
            for (std::size_t k = 0; k < bits; ++k) {
                const auto value = *source++;
                if (value > 1) return false;
                word |= std::uint64_t(value) << k;
            }
            row[start / 64] = word;
        }
    }
    return true;
}

inline unsigned software_popcount(std::uint64_t word) {
    word -= (word >> 1) & UINT64_C(0x5555555555555555);
    word = (word & UINT64_C(0x3333333333333333)) + ((word >> 2) & UINT64_C(0x3333333333333333));
    word = (word + (word >> 4)) & UINT64_C(0x0f0f0f0f0f0f0f0f);
    return static_cast<unsigned>((word * UINT64_C(0x0101010101010101)) >> 56);
}

struct Nearest {
    unsigned count;
    std::size_t index = 0;
};

struct RowMatches {
    Nearest best;
    unsigned second;
};

template<std::size_t FixedWords, class Popcnt>
inline unsigned row_distance(const PackedRow& left, const PackedRow& right,
                             [[maybe_unused]] std::size_t words, Popcnt popcnt) {
    if constexpr (FixedWords == 1) {
        return popcnt(left[0] ^ right[0]);
    } else if constexpr (FixedWords == 2) {
        return popcnt(left[0] ^ right[0]) + popcnt(left[1] ^ right[1]);
    } else if constexpr (FixedWords == 4) {
        return popcnt(left[0] ^ right[0]) + popcnt(left[1] ^ right[1])
             + popcnt(left[2] ^ right[2]) + popcnt(left[3] ^ right[3]);
    } else {
        unsigned count = 0;
        for (std::size_t k = 0; k < words; ++k)
            count += popcnt(left[k] ^ right[k]);
        return count;
    }
}

template<std::size_t FixedWords, bool CrossCheck, class Popcnt>
inline void match_chunk(const PackedRow* left, std::size_t begin, std::size_t end,
                        const PackedRow* right, std::size_t right_size,
                        std::size_t words, unsigned no_count,
                        [[maybe_unused]] Nearest* reverse, RowMatches* rows, Popcnt popcnt) {
    auto update = [](Nearest& best, unsigned& second, unsigned count, std::size_t j) {
        if (count < best.count) {
            second = best.count;
            best = {count, j};
        } else if (count < second) {
            second = count;
        }
    };
    std::size_t i = begin;
    for (; i + 4 <= end; i += 4) {
        const auto& l0 = left[i];
        const auto& l1 = left[i + 1];
        const auto& l2 = left[i + 2];
        const auto& l3 = left[i + 3];
        Nearest b0{no_count}, b1{no_count}, b2{no_count}, b3{no_count};
        unsigned s0 = no_count, s1 = no_count, s2 = no_count, s3 = no_count;
        for (std::size_t j = 0; j < right_size; ++j) {
            const auto& r = right[j];
            const auto c0 = row_distance<FixedWords>(l0, r, words, popcnt);
            const auto c1 = row_distance<FixedWords>(l1, r, words, popcnt);
            const auto c2 = row_distance<FixedWords>(l2, r, words, popcnt);
            const auto c3 = row_distance<FixedWords>(l3, r, words, popcnt);
            update(b0, s0, c0, j);
            update(b1, s1, c1, j);
            update(b2, s2, c2, j);
            update(b3, s3, c3, j);
            if constexpr (CrossCheck) {
                auto& rev = reverse[j];
                if (c0 < rev.count) rev = {c0, i};
                if (c1 < rev.count) rev = {c1, i + 1};
                if (c2 < rev.count) rev = {c2, i + 2};
                if (c3 < rev.count) rev = {c3, i + 3};
            }
        }
        rows[i] = {b0, s0};
        rows[i + 1] = {b1, s1};
        rows[i + 2] = {b2, s2};
        rows[i + 3] = {b3, s3};
    }
    for (; i < end; ++i) {
        const auto& l = left[i];
        Nearest best{no_count};
        unsigned second = no_count;
        for (std::size_t j = 0; j < right_size; ++j) {
            const auto count = row_distance<FixedWords>(l, right[j], words, popcnt);
            update(best, second, count, j);
            if constexpr (CrossCheck) {
                if (count < reverse[j].count)
                    reverse[j] = {count, i};
            }
        }
        rows[i] = {best, second};
    }
}

template<std::size_t FixedWords, bool CrossCheck>
void match_chunk_sw(const PackedRow* left, std::size_t begin, std::size_t end,
                    const PackedRow* right, std::size_t right_size,
                    std::size_t words, unsigned no_count,
                    Nearest* reverse, RowMatches* rows) {
    match_chunk<FixedWords, CrossCheck>(left, begin, end, right, right_size, words, no_count,
                                        reverse, rows, software_popcount);
}

#if (defined(_MSC_VER) && defined(_M_X64)) || \
    (!defined(_MSC_VER) && (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__))
template<std::size_t FixedWords, bool CrossCheck>
#ifndef _MSC_VER
__attribute__((target("popcnt"), noinline))
#else
__declspec(noinline)
#endif
void match_chunk_hw(const PackedRow* left, std::size_t begin, std::size_t end,
                    const PackedRow* right, std::size_t right_size,
                    std::size_t words, unsigned no_count,
                    Nearest* reverse, RowMatches* rows) {
    auto hw_popcnt = [](std::uint64_t w) -> unsigned {
#ifdef _MSC_VER
        return static_cast<unsigned>(__popcnt64(w));
#else
        return static_cast<unsigned>(__builtin_popcountll(w));
#endif
    };
    match_chunk<FixedWords, CrossCheck>(left, begin, end, right, right_size, words, no_count,
                                        reverse, rows, hw_popcnt);
}

bool has_hardware_distance() {
    if (!has_avx2()) return false;
#ifdef _MSC_VER
    static const bool supported = [] {
        int registers[4];
        __cpuid(registers, 1);
        return (registers[2] & (1 << 23)) != 0;
    }();
    return supported;
#else
    return __builtin_cpu_supports("popcnt") != 0;
#endif
}
#endif

template<bool Hardware>
void find_matches_dispatch(const std::vector<PackedRow>& left, const std::vector<PackedRow>& right,
                           std::size_t words, unsigned no_count, std::vector<Nearest>& reverse,
                           std::vector<RowMatches>& rows) {
    const bool cross_check = !reverse.empty();
    rows.resize(left.size());
    const auto run_chunk = [&](std::size_t begin, std::size_t end, Nearest* rev_buf) {
        auto dispatch_words = [&](auto cc_tag) {
            constexpr bool CC = decltype(cc_tag)::value;
            auto call = [&](auto w_tag) {
                constexpr std::size_t W = decltype(w_tag)::value;
#if (defined(_MSC_VER) && defined(_M_X64)) || \
    (!defined(_MSC_VER) && (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__))
                if constexpr (Hardware)
                    match_chunk_hw<W, CC>(left.data(), begin, end, right.data(), right.size(),
                                          words, no_count, rev_buf, rows.data());
                else
#endif
                    match_chunk_sw<W, CC>(left.data(), begin, end, right.data(), right.size(),
                                          words, no_count, rev_buf, rows.data());
            };
            switch (words) {
            case 1: call(std::integral_constant<std::size_t, 1>{}); break;
            case 2: call(std::integral_constant<std::size_t, 2>{}); break;
            case 4: call(std::integral_constant<std::size_t, 4>{}); break;
            default: call(std::integral_constant<std::size_t, 0>{}); break;
            }
        };
        if (cross_check) dispatch_words(std::true_type{});
        else dispatch_words(std::false_type{});
    };

    const int workers = left.size() >= 16
        ? std::min<int>(detail::active_workers(left.size() * right.size() * words), int(left.size()))
        : 1;
    if (workers <= 1) {
        run_chunk(0, left.size(), reverse.data());
        return;
    }
    if (!cross_check) {
        detail::partition(left.size(), workers, [&](std::size_t begin, std::size_t end, std::size_t) {
            run_chunk(begin, end, nullptr);
        });
        return;
    }
    std::vector<Nearest> local_reverses(std::size_t(workers) * right.size(), Nearest{no_count});
    detail::partition(left.size(), workers, [&](std::size_t begin, std::size_t end, std::size_t id) {
        run_chunk(begin, end, local_reverses.data() + id * right.size());
    });
    for (int w = 0; w < workers; ++w) {
        const auto* local = local_reverses.data() + std::size_t(w) * right.size();
        for (std::size_t j = 0; j < right.size(); ++j) {
            const auto& cand = local[j];
            if (cand.count < reverse[j].count ||
                (cand.count == reverse[j].count && cand.index < reverse[j].index)) {
                reverse[j] = cand;
            }
        }
    }
}

} // namespace

bool match_descriptors_bool(const std::uint8_t* left, std::size_t left_rows,
                            const std::uint8_t* right, std::size_t right_rows,
                            std::size_t width, const DescriptorMatchOptions& options,
                            std::vector<DescriptorMatch>& matches) {
    const auto inf = std::numeric_limits<double>::infinity();
    const auto distance = options.max_distance;
    const auto ratio = options.max_ratio;
    if (!left || !right || left_rows == 0 || left_rows > match_descriptors_max_rows ||
        right_rows == 0 || right_rows > match_descriptors_max_rows ||
        width == 0 || width > match_descriptors_max_width ||
        !(distance == inf || (distance >= 0.0 && distance <= 1.0)) ||
        !(ratio >= 0.0 && ratio <= 1.0))
        return false;

    const bool filter_distance = distance < inf;
    const bool filter_ratio = ratio < 1.0;
    if ((filter_distance || filter_ratio) &&
        ((width & (width - 1)) != 0 || std::fegetround() != FE_TONEAREST))
        return false;

    std::vector<PackedRow> packed_left(left_rows);
    std::vector<PackedRow> packed_right(right_rows);
    if (!pack(left, width, packed_left) || !pack(right, width, packed_right))
        return false;

    const auto no_count = static_cast<unsigned>(width + 1);
    const auto words = (width + 63) / 64;
    std::vector<Nearest> reverse(options.cross_check ? right_rows : 0, Nearest{no_count});
    std::vector<RowMatches> rows;
#if (defined(_MSC_VER) && defined(_M_X64)) || \
    (!defined(_MSC_VER) && (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__))
    if (has_hardware_distance())
        find_matches_dispatch<true>(packed_left, packed_right, words, no_count, reverse, rows);
    else
#endif
        find_matches_dispatch<false>(packed_left, packed_right, words, no_count, reverse, rows);

    const double normalize =
        filter_distance || filter_ratio ? 1.0 / static_cast<double>(width) : 0.0;
    std::vector<DescriptorMatch> selected;
    selected.reserve(left_rows);
    for (std::size_t i = 0; i < left_rows; ++i) {
        const auto [best, second] = rows[i];
        if (options.cross_check && reverse[best.index].index != i) continue;
        if (filter_distance || filter_ratio) {
            const double best_distance = best.count * normalize;
            if (filter_distance && !(best_distance < distance)) continue;
            if (filter_ratio) {
                double alternative = second == no_count ? inf : second * normalize;
                if (alternative == 0.0) alternative = std::numeric_limits<double>::epsilon();
                if (!(best_distance / alternative < ratio)) continue;
            }
        }
        selected.push_back({static_cast<std::intptr_t>(i), static_cast<std::intptr_t>(best.index)});
    }

    matches = std::move(selected);
    return true;
}

} // namespace slimcv
