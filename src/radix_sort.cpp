#include "slimcv/radix_sort.hpp"
#include "execution.hpp"
#include <algorithm>
#include <array>
#include <vector>

namespace slimcv::detail {
namespace {

template <class Key>
void radix_sort_keys_impl(Key* values, std::size_t count, int workers) {
    if (count < 2 || !values) return;
    constexpr unsigned passes = sizeof(Key);
    std::array<std::array<std::size_t, 256>, passes> hist{};
    const Key first = values[0];
    Key diff = 0;
    bool unordered = false;
    Key prev = first;
    for (std::size_t i = 0; i < count; ++i) {
        const Key k = values[i];
        diff |= first ^ k;
        unordered |= k < prev;
        prev = k;
    }
    if (!unordered) return;

    if (workers <= 1 || count < 65536) {
        for (std::size_t i = 0; i < count; ++i) {
            const Key k = values[i];
            for (unsigned p = 0; p < passes; ++p) {
                if ((diff >> (p * 8)) & 0xFFu) ++hist[p][(k >> (p * 8)) & 0xFFu];
            }
        }
        std::vector<Key> scratch(count);
        Key* src = values;
        Key* dst = scratch.data();
        for (unsigned p = 0; p < passes; ++p) {
            const unsigned shift = p * 8;
            if (!((diff >> shift) & 0xFFu)) continue;
            std::size_t pos = 0;
            for (std::size_t b = 0; b < 256; ++b) {
                const auto f = hist[p][b];
                hist[p][b] = pos;
                pos += f;
            }
            for (std::size_t i = 0; i < count; ++i) {
                const Key k = src[i];
                dst[hist[p][(k >> shift) & 0xFFu]++] = k;
            }
            std::swap(src, dst);
        }
        if (src != values) std::copy_n(src, count, values);
        return;
    }

    std::vector<Key> scratch(count);
    std::vector<std::size_t> counts(std::size_t(workers) * 256);
    std::vector<std::size_t> offsets(std::size_t(workers) * 256);
    std::vector<std::pair<std::size_t, std::size_t>> segments(std::size_t(workers), {0, 0});
    Key* src = values;
    Key* dst = scratch.data();
    for (unsigned p = 0; p < passes; ++p) {
        const unsigned shift = p * 8;
        if (!((diff >> shift) & 0xFFu)) continue;
        std::fill(counts.begin(), counts.end(), 0);
        std::fill(segments.begin(), segments.end(), std::pair<std::size_t, std::size_t>{0, 0});
        partition(count, workers, [&](std::size_t begin, std::size_t end, int worker) {
            segments[std::size_t(worker)] = {begin, end};
            auto* h = counts.data() + std::size_t(worker) * 256;
            for (std::size_t i = begin; i < end; ++i) ++h[(src[i] >> shift) & 0xFFu];
        });
        std::size_t pos = 0;
        std::size_t occupied = 0;
        for (std::size_t b = 0; b < 256; ++b) {
            const std::size_t start = pos;
            for (int w = 0; w < workers; ++w) {
                const std::size_t idx = std::size_t(w) * 256 + b;
                offsets[idx] = pos;
                pos += counts[idx];
            }
            occupied += (pos != start);
        }
        if (occupied < 2) continue;
        partition(std::size_t(workers), workers, [&](std::size_t begin, std::size_t end, int) {
            for (std::size_t seg = begin; seg < end; ++seg) {
                auto* next = offsets.data() + seg * 256;
                for (std::size_t i = segments[seg].first; i < segments[seg].second; ++i) {
                    const Key k = src[i];
                    dst[next[(k >> shift) & 0xFFu]++] = k;
                }
            }
        });
        std::swap(src, dst);
    }
    if (src != values) std::copy_n(src, count, values);
}

template <class Key>
void radix_sort_pairs_impl(Key* keys, std::size_t* indices, std::size_t count, int workers) {
    if (count < 2 || !keys || !indices) return;
    constexpr unsigned passes = sizeof(Key);
    const Key first = keys[0];
    Key diff = 0;
    bool unordered = false;
    Key prev = first;
    for (std::size_t i = 0; i < count; ++i) {
        const Key k = keys[i];
        diff |= first ^ k;
        unordered |= k < prev;
        prev = k;
    }
    if (!unordered) return;

    std::vector<Key> tmp_keys(count);
    std::vector<std::size_t> tmp_idx(count);
    Key* k_src = keys;
    Key* k_dst = tmp_keys.data();
    std::size_t* i_src = indices;
    std::size_t* i_dst = tmp_idx.data();

    if (workers <= 1 || count < 65536) {
        std::array<std::array<std::size_t, 256>, passes> hist{};
        for (std::size_t i = 0; i < count; ++i) {
            const Key k = keys[i];
            for (unsigned p = 0; p < passes; ++p) {
                if ((diff >> (p * 8)) & 0xFFu) ++hist[p][(k >> (p * 8)) & 0xFFu];
            }
        }
        for (unsigned p = 0; p < passes; ++p) {
            const unsigned shift = p * 8;
            if (!((diff >> shift) & 0xFFu)) continue;
            std::size_t pos = 0;
            for (std::size_t b = 0; b < 256; ++b) {
                const auto f = hist[p][b];
                hist[p][b] = pos;
                pos += f;
            }
            for (std::size_t i = 0; i < count; ++i) {
                const Key k = k_src[i];
                const std::size_t out = hist[p][(k >> shift) & 0xFFu]++;
                k_dst[out] = k;
                i_dst[out] = i_src[i];
            }
            std::swap(k_src, k_dst);
            std::swap(i_src, i_dst);
        }
    } else {
        std::vector<std::size_t> counts(std::size_t(workers) * 256);
        std::vector<std::size_t> offsets(std::size_t(workers) * 256);
        std::vector<std::pair<std::size_t, std::size_t>> segments(std::size_t(workers), {0, 0});
        for (unsigned p = 0; p < passes; ++p) {
            const unsigned shift = p * 8;
            if (!((diff >> shift) & 0xFFu)) continue;
            std::fill(counts.begin(), counts.end(), 0);
            std::fill(segments.begin(), segments.end(), std::pair<std::size_t, std::size_t>{0, 0});
            partition(count, workers, [&](std::size_t begin, std::size_t end, int worker) {
                segments[std::size_t(worker)] = {begin, end};
                auto* h = counts.data() + std::size_t(worker) * 256;
                for (std::size_t i = begin; i < end; ++i) ++h[(k_src[i] >> shift) & 0xFFu];
            });
            std::size_t pos = 0;
            std::size_t occupied = 0;
            for (std::size_t b = 0; b < 256; ++b) {
                const std::size_t start = pos;
                for (int w = 0; w < workers; ++w) {
                    const std::size_t idx = std::size_t(w) * 256 + b;
                    offsets[idx] = pos;
                    pos += counts[idx];
                }
                occupied += (pos != start);
            }
            if (occupied < 2) continue;
            partition(std::size_t(workers), workers, [&](std::size_t begin, std::size_t end, int) {
                for (std::size_t seg = begin; seg < end; ++seg) {
                    auto* next = offsets.data() + seg * 256;
                    for (std::size_t i = segments[seg].first; i < segments[seg].second; ++i) {
                        const Key k = k_src[i];
                        const std::size_t out = next[(k >> shift) & 0xFFu]++;
                        k_dst[out] = k;
                        i_dst[out] = i_src[i];
                    }
                }
            });
            std::swap(k_src, k_dst);
            std::swap(i_src, i_dst);
        }
    }
    if (k_src != keys) std::copy_n(k_src, count, keys);
    if (i_src != indices) std::copy_n(i_src, count, indices);
}

}  // namespace

void radix_sort_u64(std::uint64_t* values, std::size_t count, int workers) {
    radix_sort_keys_impl(values, count, workers);
}

void radix_sort_u32(std::uint32_t* values, std::size_t count, int workers) {
    radix_sort_keys_impl(values, count, workers);
}

void radix_sort_pairs_u64(std::uint64_t* keys, std::size_t* indices, std::size_t count, int workers) {
    radix_sort_pairs_impl(keys, indices, count, workers);
}

void radix_sort_pairs_u32(std::uint32_t* keys, std::size_t* indices, std::size_t count, int workers) {
    radix_sort_pairs_impl(keys, indices, count, workers);
}

}  // namespace slimcv::detail
