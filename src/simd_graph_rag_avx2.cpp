#include "simd_graph_rag_avx2.hpp"

#ifdef SLIMCV_AVX2
#include "graph_rag_workspace.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <immintrin.h>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__GNUC__) || defined(__clang__)
#include <cpuid.h>
#endif

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize ("fp-contract=off")
#endif

namespace slimcv::graph_rag {
namespace {

struct alignas(32) Word256 {
    std::uint64_t w[4];
};

inline double hsum256_pd(__m256d v) {
    const __m128d lo = _mm256_castpd256_pd128(v);
    const __m128d hi = _mm256_extractf128_pd(v, 1);
    const __m128d sum2 = _mm_add_pd(lo, hi);
    const __m128d sum1 = _mm_add_sd(sum2, _mm_unpackhi_pd(sum2, sum2));
    return _mm_cvtsd_f64(sum1);
}

inline unsigned ctz32(std::uint32_t x) {
    return static_cast<unsigned>(std::countr_zero(x));
}

inline unsigned ctz64(std::uint64_t x) {
    return static_cast<unsigned>(std::countr_zero(x));
}

inline std::uint64_t popcount_vec1(__m256i v0, __m256i lut, __m256i lo_mask, __m256i zero) {
    const __m256i cnt0 = _mm256_add_epi8(
        _mm256_shuffle_epi8(lut, _mm256_and_si256(v0, lo_mask)),
        _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(v0, 4), lo_mask)));
    const __m256i sad = _mm256_sad_epu8(cnt0, zero);
    const __m128i s2 = _mm_add_epi64(_mm256_castsi256_si128(sad), _mm256_extracti128_si256(sad, 1));
    const __m128i s1 = _mm_add_epi64(s2, _mm_unpackhi_epi64(s2, s2));
    return static_cast<std::uint64_t>(_mm_cvtsi128_si64(s1));
}

inline std::uint64_t popcount_vec2(__m256i v0, __m256i v1, __m256i lut, __m256i lo_mask, __m256i zero) {
    const __m256i cnt0 = _mm256_add_epi8(
        _mm256_shuffle_epi8(lut, _mm256_and_si256(v0, lo_mask)),
        _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(v0, 4), lo_mask)));
    const __m256i cnt1 = _mm256_add_epi8(
        _mm256_shuffle_epi8(lut, _mm256_and_si256(v1, lo_mask)),
        _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(v1, 4), lo_mask)));
    const __m256i sad = _mm256_sad_epu8(_mm256_add_epi8(cnt0, cnt1), zero);
    const __m128i s2 = _mm_add_epi64(_mm256_castsi256_si128(sad), _mm256_extracti128_si256(sad, 1));
    const __m128i s1 = _mm_add_epi64(s2, _mm_unpackhi_epi64(s2, s2));
    return static_cast<std::uint64_t>(_mm_cvtsi128_si64(s1));
}

template<class WordT, class Vertex>
void central_msbfs_batches_avx2_impl(
    std::size_t nodes,
    const std::uint32_t* offsets,
    const Vertex* neighbors,
    const std::size_t* batch_offsets,
    const Vertex* batch_sources,
    std::size_t batch_begin,
    std::size_t batch_end,
    std::uint64_t* local_totals) {
    constexpr bool is_256 = std::is_same_v<WordT, Word256>;
    constexpr std::size_t num_u64 = sizeof(WordT) / 8;
    const __m256i zero = _mm256_setzero_si256();
    const __m256i lo_mask = _mm256_set1_epi8(0x0F);
    const __m256i lut = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
    const std::size_t n_words = (nodes + 63) / 64;
    const std::uint64_t tail_mask = (nodes & 63) != 0
        ? (std::uint64_t{1} << (nodes & 63)) - 1ULL : ~std::uint64_t{0};

    FrontierWorkspace<WordT, Vertex, 2, 3> workspace(nodes);
    WordT* seen_cur = workspace.waves;
    WordT* seen_next = seen_cur + nodes;
    Vertex* const active_arr = workspace.active;
    auto* const touched_bits = workspace.masks;
    auto* const done_bits = touched_bits + n_words;
    auto* const newly_full = done_bits + n_words;

    for (std::size_t batch = batch_begin; batch < batch_end; ++batch) {
        if (batch > batch_begin) {
            std::memset(seen_cur, 0, nodes * sizeof(WordT));
            std::memset(seen_next, 0, nodes * sizeof(WordT));
            std::fill_n(done_bits, n_words, 0);
        }
        std::size_t active_count = 0;
        const std::size_t b_start = batch_offsets[batch];
        const std::size_t b_end = batch_offsets[batch + 1];
        const std::size_t num_sources = b_end - b_start;
        WordT batch_mask{};
        for (std::size_t k = 0; k < num_u64; ++k) {
            if (num_sources >= (k + 1) * 64) {
                batch_mask.w[k] = ~std::uint64_t{0};
            } else if (num_sources > k * 64) {
                batch_mask.w[k] = (std::uint64_t{1} << (num_sources - k * 64)) - 1ULL;
            }
        }
        const __m256i bmask0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&batch_mask));
        __m256i bmask1 = zero;
        if constexpr (!is_256) {
            bmask1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&batch_mask) + 1);
        }

        for (std::size_t s = 0; s < num_sources; ++s) {
            const Vertex v = batch_sources[b_start + s];
            const std::uint64_t bit = std::uint64_t{1} << (s & 63);
            seen_cur[v].w[s >> 6] |= bit;
            seen_next[v].w[s >> 6] |= bit;
            active_arr[active_count++] = v;
            if (num_sources == 1) {
                done_bits[v >> 6] |= (std::uint64_t{1} << (v & 63));
            }
        }

        for (std::uint64_t level = 1; active_count != 0; ++level) {
            if (active_count >= nodes / 8) {
                // 2-array PULL pass: sequential read of seen_cur[v], sequential write to seen_next[v].
                active_count = 0;
                for (std::size_t w = 0; w < n_words; ++w) {
                    std::uint64_t todo = ~done_bits[w];
                    if (w + 1 == n_words) {
                        todo &= tail_mask;
                    }
                    while (todo) {
                        const unsigned bit = ctz64(todo);
                        todo &= todo - 1;
                        const std::size_t v = (w << 6) + bit;
                        const std::uint32_t row_begin = offsets[v];
                        const std::uint32_t row_end = offsets[v + 1];
                        __m256i acc0 = zero;
                        __m256i acc1 = zero;
                        if (row_end - row_begin == 4) {
                            const __m256i* const p0 = reinterpret_cast<const __m256i*>(&seen_cur[neighbors[row_begin]]);
                            const __m256i* const p1 = reinterpret_cast<const __m256i*>(&seen_cur[neighbors[row_begin + 1]]);
                            const __m256i* const p2 = reinterpret_cast<const __m256i*>(&seen_cur[neighbors[row_begin + 2]]);
                            const __m256i* const p3 = reinterpret_cast<const __m256i*>(&seen_cur[neighbors[row_begin + 3]]);
                            acc0 = _mm256_or_si256(
                                _mm256_or_si256(_mm256_load_si256(p0), _mm256_load_si256(p1)),
                                _mm256_or_si256(_mm256_load_si256(p2), _mm256_load_si256(p3)));
                            if constexpr (!is_256) {
                                acc1 = _mm256_or_si256(
                                    _mm256_or_si256(_mm256_load_si256(p0 + 1), _mm256_load_si256(p1 + 1)),
                                    _mm256_or_si256(_mm256_load_si256(p2 + 1), _mm256_load_si256(p3 + 1)));
                            }
                        } else {
                            for (std::uint32_t k = row_begin; k < row_end; ++k) {
                                const __m256i* const pk = reinterpret_cast<const __m256i*>(&seen_cur[neighbors[k]]);
                                acc0 = _mm256_or_si256(acc0, _mm256_load_si256(pk));
                                if constexpr (!is_256) {
                                    acc1 = _mm256_or_si256(acc1, _mm256_load_si256(pk + 1));
                                }
                            }
                        }
                        const __m256i* const cur_ptr = reinterpret_cast<const __m256i*>(&seen_cur[v]);
                        __m256i* const next_ptr = reinterpret_cast<__m256i*>(&seen_next[v]);
                        const __m256i sn0 = _mm256_load_si256(cur_ptr);
                        const __m256i diff0 = _mm256_andnot_si256(sn0, acc0);
                        const __m256i new_sn0 = _mm256_or_si256(sn0, diff0);
                        _mm256_store_si256(next_ptr, new_sn0);
                        if constexpr (is_256) {
                            if (!_mm256_testz_si256(diff0, diff0)) {
                                active_arr[active_count++] = static_cast<Vertex>(v);
                                local_totals[v] += level * popcount_vec1(diff0, lut, lo_mask, zero);
                                if (_mm256_movemask_epi8(_mm256_cmpeq_epi64(new_sn0, bmask0)) == -1) {
                                    newly_full[w] |= (std::uint64_t{1} << bit);
                                }
                            }
                        } else {
                            const __m256i sn1 = _mm256_load_si256(cur_ptr + 1);
                            const __m256i diff1 = _mm256_andnot_si256(sn1, acc1);
                            const __m256i new_sn1 = _mm256_or_si256(sn1, diff1);
                            _mm256_store_si256(next_ptr + 1, new_sn1);
                            const __m256i any = _mm256_or_si256(diff0, diff1);
                            if (!_mm256_testz_si256(any, any)) {
                                active_arr[active_count++] = static_cast<Vertex>(v);
                                local_totals[v] += level * popcount_vec2(diff0, diff1, lut, lo_mask, zero);
                                const __m256i eq0 = _mm256_cmpeq_epi64(new_sn0, bmask0);
                                const __m256i eq1 = _mm256_cmpeq_epi64(new_sn1, bmask1);
                                if (_mm256_movemask_epi8(_mm256_and_si256(eq0, eq1)) == -1) {
                                    newly_full[w] |= (std::uint64_t{1} << bit);
                                }
                            }
                        }
                    }
                }
            } else {
                // 2-array PUSH pass: first sync seen_next[u] = seen_cur[u] for previous active nodes,
                // ensuring seen_next == seen_cur everywhere before relaxing neighbors.
                for (std::size_t ai = 0; ai < active_count; ++ai) {
                    const Vertex u = active_arr[ai];
                    seen_next[u] = seen_cur[u];
                }
                for (std::size_t ai = 0; ai < active_count; ++ai) {
                    const Vertex u = active_arr[ai];
                    const __m256i* const cur_ptr = reinterpret_cast<const __m256i*>(&seen_cur[u]);
                    const __m256i wave0 = _mm256_load_si256(cur_ptr);
                    __m256i wave1 = zero;
                    if constexpr (!is_256) {
                        wave1 = _mm256_load_si256(cur_ptr + 1);
                    }
                    const std::uint32_t row_begin = offsets[u];
                    const std::uint32_t row_end = offsets[u + 1];
                    auto relax = [&](Vertex v) {
                        __m256i* const next_ptr = reinterpret_cast<__m256i*>(&seen_next[v]);
                        const __m256i n0 = _mm256_load_si256(next_ptr);
                        _mm256_store_si256(next_ptr, _mm256_or_si256(n0, wave0));
                        if constexpr (!is_256) {
                            const __m256i n1 = _mm256_load_si256(next_ptr + 1);
                            _mm256_store_si256(next_ptr + 1, _mm256_or_si256(n1, wave1));
                        }
                        touched_bits[v >> 6] |= (std::uint64_t{1} << (v & 63));
                    };
                    if (row_end - row_begin == 4) {
                        relax(neighbors[row_begin]);
                        relax(neighbors[row_begin + 1]);
                        relax(neighbors[row_begin + 2]);
                        relax(neighbors[row_begin + 3]);
                    } else {
                        for (std::uint32_t k = row_begin; k < row_end; ++k) {
                            relax(neighbors[k]);
                        }
                    }
                }
                active_count = 0;
                for (std::size_t w = 0; w < n_words; ++w) {
                    std::uint64_t tb = touched_bits[w];
                    if (!tb) continue;
                    touched_bits[w] = 0;
                    tb &= ~done_bits[w];
                    while (tb) {
                        const unsigned bit = ctz64(tb);
                        tb &= tb - 1;
                        const std::size_t v = (w << 6) + bit;
                        const __m256i* const next_ptr = reinterpret_cast<const __m256i*>(&seen_next[v]);
                        const __m256i* const cur_ptr = reinterpret_cast<const __m256i*>(&seen_cur[v]);
                        const __m256i nxt0 = _mm256_load_si256(next_ptr);
                        const __m256i sn0 = _mm256_load_si256(cur_ptr);
                        const __m256i diff0 = _mm256_andnot_si256(sn0, nxt0);
                        if constexpr (is_256) {
                            if (!_mm256_testz_si256(diff0, diff0)) {
                                active_arr[active_count++] = static_cast<Vertex>(v);
                                local_totals[v] += level * popcount_vec1(diff0, lut, lo_mask, zero);
                                if (_mm256_movemask_epi8(_mm256_cmpeq_epi64(nxt0, bmask0)) == -1) {
                                    newly_full[w] |= (std::uint64_t{1} << bit);
                                }
                            }
                        } else {
                            const __m256i nxt1 = _mm256_load_si256(next_ptr + 1);
                            const __m256i sn1 = _mm256_load_si256(cur_ptr + 1);
                            const __m256i diff1 = _mm256_andnot_si256(sn1, nxt1);
                            const __m256i any = _mm256_or_si256(diff0, diff1);
                            if (!_mm256_testz_si256(any, any)) {
                                active_arr[active_count++] = static_cast<Vertex>(v);
                                local_totals[v] += level * popcount_vec2(diff0, diff1, lut, lo_mask, zero);
                                const __m256i eq0 = _mm256_cmpeq_epi64(nxt0, bmask0);
                                const __m256i eq1 = _mm256_cmpeq_epi64(nxt1, bmask1);
                                if (_mm256_movemask_epi8(_mm256_and_si256(eq0, eq1)) == -1) {
                                    newly_full[w] |= (std::uint64_t{1} << bit);
                                }
                            }
                        }
                    }
                }
            }
            std::swap(seen_cur, seen_next);
            for (std::size_t w = 0; w < n_words; ++w) {
                std::uint64_t nf = newly_full[w];
                if (!nf) continue;
                done_bits[w] |= nf;
                newly_full[w] = 0;
                while (nf) {
                    const unsigned bit = ctz64(nf);
                    nf &= nf - 1;
                    seen_next[(w << 6) + bit] = batch_mask;
                }
            }
        }
    }
}

template<class LabelT>
inline __m256i cmpeq_label(__m256i a, __m256i b) {
    if constexpr (sizeof(LabelT) == 1) return _mm256_cmpeq_epi8(a, b);
    else if constexpr (sizeof(LabelT) == 2) return _mm256_cmpeq_epi16(a, b);
    else if constexpr (sizeof(LabelT) == 4) return _mm256_cmpeq_epi32(a, b);
    else return _mm256_cmpeq_epi64(a, b);
}

template<class LabelT>
inline __m256i vmin_label(__m256i a, __m256i b) {
    if constexpr (std::is_same_v<LabelT, std::uint8_t>) return _mm256_min_epu8(a, b);
    else if constexpr (std::is_same_v<LabelT, std::int16_t>) return _mm256_min_epi16(a, b);
    else if constexpr (std::is_same_v<LabelT, std::uint16_t>) return _mm256_min_epu16(a, b);
    else if constexpr (std::is_same_v<LabelT, std::int32_t>) return _mm256_min_epi32(a, b);
    else return _mm256_blendv_epi8(a, b, _mm256_cmpgt_epi64(a, b));
}

template<class LabelT>
inline __m256i vmax_label(__m256i a, __m256i b) {
    if constexpr (std::is_same_v<LabelT, std::uint8_t>) return _mm256_max_epu8(a, b);
    else if constexpr (std::is_same_v<LabelT, std::int16_t>) return _mm256_max_epi16(a, b);
    else if constexpr (std::is_same_v<LabelT, std::uint16_t>) return _mm256_max_epu16(a, b);
    else if constexpr (std::is_same_v<LabelT, std::int32_t>) return _mm256_max_epi32(a, b);
    else return _mm256_blendv_epi8(a, b, _mm256_cmpgt_epi64(b, a));
}

template<class LabelT>
inline std::uint32_t diff_mask_from_eq(__m256i eq) {
    if constexpr (sizeof(LabelT) == 4) {
        return (~static_cast<std::uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(eq)))) & 0xFFu;
    } else if constexpr (sizeof(LabelT) == 8) {
        return (~static_cast<std::uint32_t>(_mm256_movemask_pd(_mm256_castsi256_pd(eq)))) & 0xFu;
    } else {
        return ~static_cast<std::uint32_t>(_mm256_movemask_epi8(eq));
    }
}

template<class LabelT>
inline unsigned next_diff_lane(std::uint32_t& mask) {
    if constexpr (sizeof(LabelT) == 2) {
        const unsigned lane = ctz32(mask) >> 1;
        mask &= ~(std::uint32_t{3} << (lane << 1));
        return lane;
    } else {
        const unsigned lane = ctz32(mask);
        mask &= mask - 1;
        return lane;
    }
}

inline double dot_avx2_inline(std::size_t n, const double* a, const double* b) {
    __m256d acc0 = _mm256_setzero_pd();
    std::size_t i = 0;
    if (n >= 16) {
        __m256d acc1 = _mm256_setzero_pd();
        __m256d acc2 = _mm256_setzero_pd();
        __m256d acc3 = _mm256_setzero_pd();
        for (; i + 16 <= n; i += 16) {
            acc0 = _mm256_add_pd(acc0, _mm256_mul_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i)));
            acc1 = _mm256_add_pd(acc1, _mm256_mul_pd(_mm256_loadu_pd(a + i + 4), _mm256_loadu_pd(b + i + 4)));
            acc2 = _mm256_add_pd(acc2, _mm256_mul_pd(_mm256_loadu_pd(a + i + 8), _mm256_loadu_pd(b + i + 8)));
            acc3 = _mm256_add_pd(acc3, _mm256_mul_pd(_mm256_loadu_pd(a + i + 12), _mm256_loadu_pd(b + i + 12)));
        }
        acc0 = _mm256_add_pd(_mm256_add_pd(acc0, acc1), _mm256_add_pd(acc2, acc3));
    }
    for (; i + 4 <= n; i += 4) {
        acc0 = _mm256_add_pd(acc0, _mm256_mul_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i)));
    }
    double sum = hsum256_pd(acc0);
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

inline void axpy_avx2_inline(std::size_t n, double alpha, const double* x, double* y) {
    const __m256d a = _mm256_set1_pd(alpha);
    std::size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const __m256d yi = _mm256_loadu_pd(y + i);
        const __m256d xi = _mm256_loadu_pd(x + i);
        _mm256_storeu_pd(y + i, _mm256_add_pd(yi, _mm256_mul_pd(a, xi)));
    }
    for (; i < n; ++i) {
        y[i] += alpha * x[i];
    }
}

} // namespace

template<class Vertex>
void dispatch_msbfs_avx2(
    std::size_t nodes,
    const std::uint32_t* offsets,
    const Vertex* neighbors,
    const std::size_t* batch_offsets,
    const Vertex* batch_sources,
    std::size_t batch_begin,
    std::size_t batch_end,
    std::uint64_t* local_totals) {
    std::size_t max_sources = 0;
    for (std::size_t b = batch_begin; b < batch_end; ++b) {
        max_sources = std::max(max_sources, batch_offsets[b + 1] - batch_offsets[b]);
    }
    if (max_sources <= 256) {
        central_msbfs_batches_avx2_impl<Word256>(
            nodes, offsets, neighbors, batch_offsets, batch_sources,
            batch_begin, batch_end, local_totals);
    } else {
        central_msbfs_batches_avx2_impl<Word512>(
            nodes, offsets, neighbors, batch_offsets, batch_sources,
            batch_begin, batch_end, local_totals);
    }
}

void central_msbfs_batches_avx2(std::size_t nodes, const std::uint32_t* offsets,
    const std::uint16_t* neighbors, const std::size_t* batches, const std::uint16_t* sources,
    std::size_t begin, std::size_t end, std::uint64_t* totals) {
    dispatch_msbfs_avx2(nodes, offsets, neighbors, batches, sources, begin, end, totals);
}

void central_msbfs_batches_avx2(std::size_t nodes, const std::uint32_t* offsets,
    const std::uint32_t* neighbors, const std::size_t* batches, const std::uint32_t* sources,
    std::size_t begin, std::size_t end, std::uint64_t* totals) {
    dispatch_msbfs_avx2(nodes, offsets, neighbors, batches, sources, begin, end, totals);
}

double dot_avx2(std::size_t n, const double* a, const double* b) {
    return dot_avx2_inline(n, a, b);
}

void axpy_avx2(std::size_t n, double alpha, const double* x, double* y) {
    axpy_avx2_inline(n, alpha, x, y);
}

bool skyline_cholesky_avx2(std::size_t nodes,
                           const std::size_t* sky_first,
                           const std::size_t* sky_offsets,
                           double* sky,
                           double* inv_diag) {
    for (std::size_t j = 0; j < nodes; ++j) {
        const std::size_t first_j = sky_first[j];
        double* const row_j = sky + sky_offsets[j];
        for (std::size_t i = first_j; i < j; ++i) {
            const std::size_t first_i = sky_first[i];
            const std::size_t k_start = first_j > first_i ? first_j : first_i;
            const double* const row_i = sky + sky_offsets[i];
            double s = row_j[i - first_j];
            const std::size_t len = i - k_start;
            if (len > 0) {
                s -= dot_avx2_inline(len, row_j + (k_start - first_j), row_i + (k_start - first_i));
            }
            row_j[i - first_j] = s * inv_diag[i];
        }
        const std::size_t len_j = j - first_j;
        double diag = row_j[len_j];
        if (len_j > 0) {
            diag -= dot_avx2_inline(len_j, row_j, row_j);
        }
        if (!(diag > 1e-15) || !std::isfinite(diag)) {
            return false;
        }
        const double ljj = std::sqrt(diag);
        row_j[len_j] = ljj;
        inv_diag[j] = 1.0 / ljj;
    }
    return true;
}

void skyline_solve_avx2(std::size_t nodes,
                        const std::size_t* sky_first,
                        const std::size_t* sky_offsets,
                        const double* sky,
                        const double* inv_diag,
                        const double* x,
                        double* y) {
    for (std::size_t j = 0; j < nodes; ++j) {
        const std::size_t first_j = sky_first[j];
        const double* const row_j = sky + sky_offsets[j];
        const std::size_t len_j = j - first_j;
        double s = x[j];
        if (len_j > 0) {
            s -= dot_avx2_inline(len_j, row_j, y + first_j);
        }
        y[j] = s * inv_diag[j];
    }
    for (std::size_t j = nodes; j-- > 0;) {
        const std::size_t first_j = sky_first[j];
        const double* const row_j = sky + sky_offsets[j];
        const std::size_t len_j = j - first_j;
        const double yj = y[j] * inv_diag[j];
        y[j] = yj;
        if (len_j > 0) {
            axpy_avx2_inline(len_j, -yj, row_j, y + first_j);
        }
    }
}

void cgs_dot4_avx2(std::size_t n, const double* w, const double* const* vecs,
                   std::size_t count, double* dots) {
    std::size_t b = 0;
    for (; b + 4 <= count; b += 4) {
        const double* const v0 = vecs[b];
        const double* const v1 = vecs[b + 1];
        const double* const v2 = vecs[b + 2];
        const double* const v3 = vecs[b + 3];
        __m256d acc0 = _mm256_setzero_pd();
        __m256d acc1 = _mm256_setzero_pd();
        __m256d acc2 = _mm256_setzero_pd();
        __m256d acc3 = _mm256_setzero_pd();
        std::size_t i = 0;
        for (; i + 4 <= n; i += 4) {
            const __m256d wi = _mm256_loadu_pd(w + i);
            acc0 = _mm256_add_pd(acc0, _mm256_mul_pd(wi, _mm256_loadu_pd(v0 + i)));
            acc1 = _mm256_add_pd(acc1, _mm256_mul_pd(wi, _mm256_loadu_pd(v1 + i)));
            acc2 = _mm256_add_pd(acc2, _mm256_mul_pd(wi, _mm256_loadu_pd(v2 + i)));
            acc3 = _mm256_add_pd(acc3, _mm256_mul_pd(wi, _mm256_loadu_pd(v3 + i)));
        }
        double d0 = hsum256_pd(acc0);
        double d1 = hsum256_pd(acc1);
        double d2 = hsum256_pd(acc2);
        double d3 = hsum256_pd(acc3);
        for (; i < n; ++i) {
            const double wi = w[i];
            d0 += wi * v0[i];
            d1 += wi * v1[i];
            d2 += wi * v2[i];
            d3 += wi * v3[i];
        }
        dots[b] = d0;
        dots[b + 1] = d1;
        dots[b + 2] = d2;
        dots[b + 3] = d3;
    }
    for (; b < count; ++b) {
        dots[b] = dot_avx2(n, w, vecs[b]);
    }
}

double cgs_axpy4_avx2(std::size_t n, double* w, const double* const* vecs,
                      const double* coeffs, std::size_t count) {
    if (count == 0) {
        return dot_avx2(n, w, w);
    }
    std::size_t b = 0;
    for (; b + 4 <= count; b += 4) {
        const double* const v0 = vecs[b];
        const double* const v1 = vecs[b + 1];
        const double* const v2 = vecs[b + 2];
        const double* const v3 = vecs[b + 3];
        const double s0 = coeffs[b];
        const double s1 = coeffs[b + 1];
        const double s2 = coeffs[b + 2];
        const double s3 = coeffs[b + 3];
        const __m256d c0 = _mm256_set1_pd(s0);
        const __m256d c1 = _mm256_set1_pd(s1);
        const __m256d c2 = _mm256_set1_pd(s2);
        const __m256d c3 = _mm256_set1_pd(s3);
        if (b + 4 == count) {
            __m256d acc = _mm256_setzero_pd();
            std::size_t i = 0;
            for (; i + 4 <= n; i += 4) {
                __m256d wi = _mm256_loadu_pd(w + i);
                wi = _mm256_sub_pd(wi, _mm256_mul_pd(c0, _mm256_loadu_pd(v0 + i)));
                wi = _mm256_sub_pd(wi, _mm256_mul_pd(c1, _mm256_loadu_pd(v1 + i)));
                wi = _mm256_sub_pd(wi, _mm256_mul_pd(c2, _mm256_loadu_pd(v2 + i)));
                wi = _mm256_sub_pd(wi, _mm256_mul_pd(c3, _mm256_loadu_pd(v3 + i)));
                _mm256_storeu_pd(w + i, wi);
                acc = _mm256_add_pd(acc, _mm256_mul_pd(wi, wi));
            }
            double sum = hsum256_pd(acc);
            for (; i < n; ++i) {
                const double wi = w[i] - (s0 * v0[i] + s1 * v1[i] + s2 * v2[i] + s3 * v3[i]);
                w[i] = wi;
                sum += wi * wi;
            }
            return sum;
        }
        std::size_t i = 0;
        for (; i + 4 <= n; i += 4) {
            __m256d wi = _mm256_loadu_pd(w + i);
            wi = _mm256_sub_pd(wi, _mm256_mul_pd(c0, _mm256_loadu_pd(v0 + i)));
            wi = _mm256_sub_pd(wi, _mm256_mul_pd(c1, _mm256_loadu_pd(v1 + i)));
            wi = _mm256_sub_pd(wi, _mm256_mul_pd(c2, _mm256_loadu_pd(v2 + i)));
            wi = _mm256_sub_pd(wi, _mm256_mul_pd(c3, _mm256_loadu_pd(v3 + i)));
            _mm256_storeu_pd(w + i, wi);
        }
        for (; i < n; ++i) {
            w[i] -= s0 * v0[i] + s1 * v1[i] + s2 * v2[i] + s3 * v3[i];
        }
    }
    for (; b + 1 < count; ++b) {
        axpy_avx2(n, -coeffs[b], vecs[b], w);
    }
    const double alpha = -coeffs[b];
    const double* const x = vecs[b];
    const __m256d a = _mm256_set1_pd(alpha);
    __m256d acc = _mm256_setzero_pd();
    std::size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const __m256d yi = _mm256_add_pd(_mm256_loadu_pd(w + i),
                                         _mm256_mul_pd(a, _mm256_loadu_pd(x + i)));
        _mm256_storeu_pd(w + i, yi);
        acc = _mm256_add_pd(acc, _mm256_mul_pd(yi, yi));
    }
    double sum = hsum256_pd(acc);
    for (; i < n; ++i) {
        const double yi = w[i] + alpha * x[i];
        w[i] = yi;
        sum += yi * yi;
    }
    return sum;
}

template<class LabelT>
void minmax_avx2(const LabelT* data, std::size_t n, LabelT& low, LabelT& high) {
    if (!n) return;
    constexpr std::size_t K = 32 / sizeof(LabelT);
    low = data[0];
    high = data[0];
    std::size_t i = 0;
    if (n >= K) {
        __m256i vl = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data));
        __m256i vh = vl;
        for (i = K; i + K <= n; i += K) {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
            if constexpr (std::is_same_v<LabelT, std::uint8_t>) {
                vl = _mm256_min_epu8(vl, v);
                vh = _mm256_max_epu8(vh, v);
            } else if constexpr (std::is_same_v<LabelT, std::int16_t>) {
                vl = _mm256_min_epi16(vl, v);
                vh = _mm256_max_epi16(vh, v);
            } else if constexpr (std::is_same_v<LabelT, std::uint16_t>) {
                vl = _mm256_min_epu16(vl, v);
                vh = _mm256_max_epu16(vh, v);
            } else if constexpr (std::is_same_v<LabelT, std::int32_t>) {
                vl = _mm256_min_epi32(vl, v);
                vh = _mm256_max_epi32(vh, v);
            } else {
                const __m256i lt = _mm256_cmpgt_epi64(vl, v);
                const __m256i gt = _mm256_cmpgt_epi64(v, vh);
                vl = _mm256_blendv_epi8(vl, v, lt);
                vh = _mm256_blendv_epi8(vh, v, gt);
            }
        }
        alignas(32) LabelT lo_lanes[K];
        alignas(32) LabelT hi_lanes[K];
        _mm256_store_si256(reinterpret_cast<__m256i*>(lo_lanes), vl);
        _mm256_store_si256(reinterpret_cast<__m256i*>(hi_lanes), vh);
        low = lo_lanes[0];
        high = hi_lanes[0];
        for (std::size_t j = 1; j < K; ++j) {
            low = std::min(low, lo_lanes[j]);
            high = std::max(high, hi_lanes[j]);
        }
    }
    for (; i < n; ++i) {
        low = std::min(low, data[i]);
        high = std::max(high, data[i]);
    }
}

template<class LabelT>
void adjacency_scan_row_avx2(const LabelT* row, const LabelT* below,
                             std::size_t width, bool diagonal, EdgeSet& edge_set) {
    constexpr std::size_t K = 32 / sizeof(LabelT);
    const std::size_t x_limit = width - 1;
    std::size_t x = 1;
    while (x + K <= x_limit) {
        const __m256i c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + x));
        const __m256i r = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + x + 1));
        const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(below + x));
        __m256i any_diff = _mm256_or_si256(_mm256_xor_si256(c, r), _mm256_xor_si256(c, b));
        if (diagonal) {
            const __m256i bl = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(below + x - 1));
            const __m256i br = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(below + x + 1));
            any_diff = _mm256_or_si256(any_diff,
                _mm256_or_si256(_mm256_xor_si256(c, bl), _mm256_xor_si256(c, br)));
            if (!_mm256_testz_si256(any_diff, any_diff)) {
                const __m256i eq = _mm256_and_si256(
                    _mm256_and_si256(cmpeq_label<LabelT>(c, r), cmpeq_label<LabelT>(c, b)),
                    _mm256_and_si256(cmpeq_label<LabelT>(c, bl), cmpeq_label<LabelT>(c, br)));
                std::uint32_t mask = diff_mask_from_eq<LabelT>(eq);
                while (mask != 0) {
                    const unsigned lane = next_diff_lane<LabelT>(mask);
                    const std::size_t px = x + lane;
                    const auto cv = row[px];
                    edge_set.add(cv, row[px + 1]);
                    edge_set.add(cv, below[px - 1]);
                    edge_set.add(cv, below[px]);
                    edge_set.add(cv, below[px + 1]);
                }
            }
        } else {
            if (!_mm256_testz_si256(any_diff, any_diff)) {
                const __m256i eq = _mm256_and_si256(
                    cmpeq_label<LabelT>(c, r), cmpeq_label<LabelT>(c, b));
                std::uint32_t mask = diff_mask_from_eq<LabelT>(eq);
                while (mask != 0) {
                    const unsigned lane = next_diff_lane<LabelT>(mask);
                    const std::size_t px = x + lane;
                    const auto cv = row[px];
                    edge_set.add(cv, row[px + 1]);
                    edge_set.add(cv, below[px]);
                }
            }
        }
        x += K;
    }
    for (; x < x_limit; ++x) {
        const auto cv = row[x];
        if (diagonal) {
            if (!(cv == row[x + 1] && cv == below[x - 1] &&
                  cv == below[x] && cv == below[x + 1])) {
                edge_set.add(cv, row[x + 1]);
                edge_set.add(cv, below[x - 1]);
                edge_set.add(cv, below[x]);
                edge_set.add(cv, below[x + 1]);
            }
        } else {
            if (!(cv == row[x + 1] && cv == below[x])) {
                edge_set.add(cv, row[x + 1]);
                edge_set.add(cv, below[x]);
            }
        }
    }
}

template<class LabelT>
bool boundary_csr_interior_row_avx2(const LabelT* above, const LabelT* current,
                                    const LabelT* below, std::size_t width,
                                    std::size_t row_offset, bool diagonal,
                                    BoundaryCsrSamples& state) {
    constexpr std::size_t K = 32 / sizeof(LabelT);
    const std::size_t limit = width - 1;
    std::size_t x = 1;
    while (x + K <= limit) {
        const __m256i c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(current + x));
        const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(above + x));
        const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(below + x));
        const __m256i cl = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(current + x - 1));
        const __m256i cr = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(current + x + 1));
        __m256i any_diff = _mm256_or_si256(
            _mm256_or_si256(_mm256_xor_si256(c, a), _mm256_xor_si256(c, b)),
            _mm256_or_si256(_mm256_xor_si256(c, cl), _mm256_xor_si256(c, cr)));
        __m256i al{}, ar{}, bl{}, br{};
        if (diagonal) {
            al = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(above + x - 1));
            ar = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(above + x + 1));
            bl = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(below + x - 1));
            br = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(below + x + 1));
            any_diff = _mm256_or_si256(any_diff,
                _mm256_or_si256(
                    _mm256_or_si256(_mm256_xor_si256(c, al), _mm256_xor_si256(c, ar)),
                    _mm256_or_si256(_mm256_xor_si256(c, bl), _mm256_xor_si256(c, br))));
        }
        if (_mm256_testz_si256(any_diff, any_diff)) {
            x += K;
            continue;
        }
        __m256i vlo = vmin_label<LabelT>(c, vmin_label<LabelT>(a, b));
        __m256i vhi = vmax_label<LabelT>(c, vmax_label<LabelT>(a, b));
        vlo = vmin_label<LabelT>(vlo, vmin_label<LabelT>(cl, cr));
        vhi = vmax_label<LabelT>(vhi, vmax_label<LabelT>(cl, cr));
        if (diagonal) {
            vlo = vmin_label<LabelT>(
                vlo, vmin_label<LabelT>(vmin_label<LabelT>(al, ar), vmin_label<LabelT>(bl, br)));
            vhi = vmax_label<LabelT>(
                vhi, vmax_label<LabelT>(vmax_label<LabelT>(al, ar), vmax_label<LabelT>(bl, br)));
        }
        const std::uint32_t mlo = diff_mask_from_eq<LabelT>(cmpeq_label<LabelT>(vlo, c));
        const std::uint32_t mhi = diff_mask_from_eq<LabelT>(cmpeq_label<LabelT>(vhi, c));
        std::uint32_t m = mlo | mhi;
        if (m != 0) {
            alignas(32) LabelT lo_arr[K];
            alignas(32) LabelT hi_arr[K];
            _mm256_store_si256(reinterpret_cast<__m256i*>(lo_arr), vlo);
            _mm256_store_si256(reinterpret_cast<__m256i*>(hi_arr), vhi);
            while (m != 0) {
                const unsigned lane = next_diff_lane<LabelT>(m);
                const LabelT center = current[x + lane];
                const LabelT lo_val = lo_arr[lane];
                const LabelT hi_val = hi_arr[lane];
                if (lo_val != center &&
                    !record_csr_sample(lo_val, center, row_offset + x + lane, false, state)) {
                    return false;
                }
                if (hi_val != center &&
                    !record_csr_sample(center, hi_val, row_offset + x + lane, true, state)) {
                    return false;
                }
            }
        }
        x += K;
    }
    if (x < limit) {
        const auto min3 = [](LabelT u, LabelT v, LabelT w) {
            return std::min(u, std::min(v, w));
        };
        const auto max3 = [](LabelT u, LabelT v, LabelT w) {
            return std::max(u, std::max(v, w));
        };
        for (; x < limit; ++x) {
            const LabelT center = current[x];
            if (center == current[x - 1] && center == current[x + 1] &&
                center == above[x] && center == below[x] &&
                (!diagonal || (center == above[x - 1] && center == above[x + 1] &&
                               center == below[x - 1] && center == below[x + 1]))) {
                continue;
            }
            LabelT low = min3(center, above[x], below[x]);
            LabelT high = max3(center, above[x], below[x]);
            if (diagonal) {
                low = std::min(low, std::min(min3(current[x - 1], above[x - 1], below[x - 1]),
                                             min3(current[x + 1], above[x + 1], below[x + 1])));
                high = std::max(high, std::max(max3(current[x - 1], above[x - 1], below[x - 1]),
                                               max3(current[x + 1], above[x + 1], below[x + 1])));
            } else {
                low = std::min(low, std::min(current[x - 1], current[x + 1]));
                high = std::max(high, std::max(current[x - 1], current[x + 1]));
            }
            if (low != center && !record_csr_sample(low, center, row_offset + x, false, state)) {
                return false;
            }
            if (high != center && !record_csr_sample(center, high, row_offset + x, true, state)) {
                return false;
            }
        }
    }
    return true;
}

#define SLIMCV_INSTANTIATE_RAG_SIMD(LabelT) \
    template void minmax_avx2(const LabelT*, std::size_t, LabelT&, LabelT&); \
    template void adjacency_scan_row_avx2(const LabelT*, const LabelT*, std::size_t, bool, EdgeSet&); \
    template bool boundary_csr_interior_row_avx2(const LabelT*, const LabelT*, const LabelT*, \
                                                 std::size_t, std::size_t, bool, BoundaryCsrSamples&);
SLIMCV_INSTANTIATE_RAG_SIMD(std::uint8_t)
SLIMCV_INSTANTIATE_RAG_SIMD(std::int16_t)
SLIMCV_INSTANTIATE_RAG_SIMD(std::uint16_t)
SLIMCV_INSTANTIATE_RAG_SIMD(std::int32_t)
SLIMCV_INSTANTIATE_RAG_SIMD(std::int64_t)
#undef SLIMCV_INSTANTIATE_RAG_SIMD

} // namespace slimcv::graph_rag
#endif
