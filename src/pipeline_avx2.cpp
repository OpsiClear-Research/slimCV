#include "pipeline_dense.hpp"

#if defined(SLIMCV_AVX2)
#include "pipeline_fast_gaussian.hpp"
#include <immintrin.h>
#include <bit>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <utility>

namespace slimcv::pipeline::backend::vector_detail {
namespace {
using std::size_t;
using Byte = std::uint8_t;

// Test the encoding, not float(p) == p: even probing an unused narrowing
// conversion could set overflow, underflow or inexact on the caller's thread.
bool exact_f32(double p) {
    const auto bits = std::bit_cast<std::uint64_t>(p) & UINT64_C(0x7fffffffffffffff);
    const auto exponent = bits >> 52;
    return !bits || (exponent >= 1023 - 126 && exponent <= 1023 + 127 && !(bits & ((1u << 29) - 1)));
}

bool native_f32(const Chain& chain) {
    if (chain.compare && !exact_f32(chain.threshold)) return false;
    for (const auto& op : chain.numeric)
        if ((op.op == Op::scale || op.op == Op::add) && !exact_f32(op.parameter)) return false;
    return true;
}

// Compress four 64-bit comparison results into the low four dwords.
inline __m128i greater4(__m256d x, double p) {
    const auto mask = _mm256_cmp_pd(x, _mm256_set1_pd(p), _CMP_GT_OQ);
    const auto indices = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
    return _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(_mm256_castpd_si256(mask), indices));
}

inline __m128i pack(__m128i lo, __m128i hi) {
    const auto words = _mm_packs_epi32(lo, hi);
    return _mm_packs_epi16(words, words);
}

struct F64 {
    using T = double;
    using Vec = __m256d;
    static Vec load(const T* p) { return _mm256_loadu_pd(p); }
    static Vec load_pairs(const T* p) {
        // Overlap the two loads by one element: 0,4,2,6 -> 0,2,4,6.
        const auto x = _mm256_shuffle_pd(load(p), load(p+3), 0xa);
        return _mm256_permute4x64_pd(x, _MM_SHUFFLE(3, 1, 2, 0));
    }
    static Vec load_reverse(const T* p, bool pairs) {
        if (!pairs) return _mm256_permute4x64_pd(load(p), _MM_SHUFFLE(0, 1, 2, 3));
        const auto x = _mm256_shuffle_pd(load(p), load(p+3), 0xa);
        return _mm256_permute4x64_pd(x, _MM_SHUFFLE(0, 2, 1, 3));
    }
    static void store(T* p, Vec x) { _mm256_storeu_pd(p, x); }
    static __m256i valid(size_t n) {
        return _mm256_cmpgt_epi64(_mm256_set1_epi64x(static_cast<long long>(n)), _mm256_setr_epi64x(0, 1, 2, 3));
    }
    static Vec tail(const T* p, __m256i mask) {
        return _mm256_blendv_pd(_mm256_broadcast_sd(p), _mm256_maskload_pd(p, mask), _mm256_castsi256_pd(mask));
    }
    static void store_tail(T* p, __m256i mask, Vec x) { _mm256_maskstore_pd(p, mask, x); }
    static Vec scale(Vec x, double p) { return _mm256_mul_pd(x, _mm256_set1_pd(p)); }
    static Vec add(Vec x, double p) { return _mm256_add_pd(x, _mm256_set1_pd(p)); }
    static Vec invert(Vec x) { return _mm256_sub_pd(_mm256_set1_pd(1), x); }
    static Vec clamp(Vec x) {
        // The second operand wins ties and unordered comparisons, including -0 and signaling NaNs.
        return _mm256_min_pd(_mm256_set1_pd(1), _mm256_max_pd(_mm256_setzero_pd(), x));
    }
    static __m128i greater(Vec x, double p) {
        const auto mask = greater4(x, p);
        return pack(mask, mask);
    }
};

// Two binary32 operands need at most 48 bits for a product, and any sum
// near a binary32 rounding boundary fits in binary64. Use eight native lanes
// for such chains; otherwise widen and round back after *each* operation.
template<bool Native>
struct F32 {
    using T = float;
    using Vec = __m256;
    static Vec load(const T* p) { return _mm256_loadu_ps(p); }
    template<bool Interior = false>
    static Vec load_pairs(const T* p) {
        // Interior vectors can use consecutive register-width loads. At
        // the boundary select odd lanes of an overlapping second load:
        // p[14] is live but p[15] may already be outside the allocation.
        const auto x = Interior ? _mm256_shuffle_ps(load(p), load(p+8), _MM_SHUFFLE(2, 0, 2, 0))
                                : _mm256_shuffle_ps(load(p), load(p+7), _MM_SHUFFLE(3, 1, 2, 0));
        return _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(x), _MM_SHUFFLE(3, 1, 2, 0)));
    }
    static Vec load_reverse(const T* p, bool pairs) {
        if (!pairs) return _mm256_permutevar8x32_ps(load(p), _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0));
        const auto x = _mm256_shuffle_ps(load(p), load(p+7), _MM_SHUFFLE(1, 3, 0, 2));
        return _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(x), _MM_SHUFFLE(0, 2, 1, 3)));
    }
    static void store(T* p, Vec x) { _mm256_storeu_ps(p, x); }
    static __m256i valid(size_t n) {
        return _mm256_cmpgt_epi32(_mm256_set1_epi32(static_cast<int>(n)), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
    }
    static Vec tail(const T* p, __m256i mask) {
        return _mm256_blendv_ps(_mm256_broadcast_ss(p), _mm256_maskload_ps(p, mask), _mm256_castsi256_ps(mask));
    }
    static void store_tail(T* p, __m256i mask, Vec x) { _mm256_maskstore_ps(p, mask, x); }
    static __m256d low(Vec x) { return _mm256_cvtps_pd(_mm256_castps256_ps128(x)); }
    static __m256d high(Vec x) { return _mm256_cvtps_pd(_mm256_extractf128_ps(x, 1)); }
    static Vec narrow(__m256d lo, __m256d hi) {
        return _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(lo)), _mm256_cvtpd_ps(hi), 1);
    }
    static Vec scale(Vec x, double p) {
        if constexpr (Native) return _mm256_mul_ps(x, _mm256_set1_ps(static_cast<float>(p)));
        else return narrow(F64::scale(low(x), p), F64::scale(high(x), p));
    }
    static Vec add(Vec x, double p) {
        if constexpr (Native) return _mm256_add_ps(x, _mm256_set1_ps(static_cast<float>(p)));
        else return narrow(F64::add(low(x), p), F64::add(high(x), p));
    }
    static Vec invert(Vec x) { return _mm256_sub_ps(_mm256_set1_ps(1), x); }
    static Vec clamp(Vec x) {
        return _mm256_min_ps(_mm256_set1_ps(1), _mm256_max_ps(_mm256_setzero_ps(), x));
    }
    static __m128i greater(Vec x, double p) {
        if constexpr (Native) {
            const auto mask = _mm256_castps_si256(_mm256_cmp_ps(x, _mm256_set1_ps(static_cast<float>(p)), _CMP_GT_OQ));
            return pack(_mm256_castsi256_si128(mask), _mm256_extracti128_si256(mask, 1));
        } else return pack(greater4(low(x), p), greater4(high(x), p));
    }
};

// Run a register block at a time, including for negative unit and pair
// pitches. Read the whole block before writing (dense may be in-place).
template<int Step, class Evaluate, size_t... I>
size_t native_blocks(const float* src, float* dst, size_t n, Evaluate evaluate, std::index_sequence<I...>) {
    constexpr size_t width = 8 * sizeof...(I);
    size_t i = 0;
    for (; i + width <= n; i += width) {
        __m256 x[] = {linear_load<F32<true>, Step, (I+1 < sizeof...(I))>(
            src + static_cast<std::ptrdiff_t>(i + 8*I)*Step)...};
        evaluate(x);
        (F32<true>::store(dst + i + 8*I, x[I]), ...);
    }
    return i;
}

template<int Step>
size_t native_span(const float* src, float* dst, size_t n, std::span<const Transform> numeric) {
    // Decode an affine map with optional clipping and polarity once per
    // span. No opcode loop, literal conversions or stage tests in the hot
    // loop. Keep separate rounding points, even for identity parameters.
    if (numeric.size() >= 2 && numeric[0].op == Op::scale && numeric[1].op == Op::add) {
        auto suffix = numeric.subspan(2);
        const bool clip = !suffix.empty() && suffix.front().op == Op::clamp;
        if (clip) suffix = suffix.subspan(1);
        if (suffix.empty() || (suffix.size() == 1 && suffix.front().op == Op::invert)) {
            const auto gain = _mm256_set1_ps(static_cast<float>(numeric[0].parameter));
            const auto bias = _mm256_set1_ps(static_cast<float>(numeric[1].parameter));
            const auto run = [&]<bool Clip, bool Invert>() {
                return native_blocks<Step>(src, dst, n, [&](auto& block) {
                    for (auto& x : block) {
                        x = _mm256_add_ps(_mm256_mul_ps(x, gain), bias);
                        if constexpr (Clip) x = F32<true>::clamp(x);
                        if constexpr (Invert) x = F32<true>::invert(x);
                    }
                }, std::make_index_sequence<4>{});
            };
            if (clip) return suffix.empty() ? run.template operator()<true, false>()
                                            : run.template operator()<true, true>();
            return suffix.empty() ? run.template operator()<false, false>()
                                  : run.template operator()<false, true>();
        }
    }
    // Amortize the interpreter over more vectors for unrestricted chains.
    return native_blocks<Step>(src, dst, n, [&](auto& block) { apply<F32<true>>(numeric, block); },
                               std::make_index_sequence<8>{});
}

void native_row(const void* input, void* output, size_t n, std::ptrdiff_t step,
                std::span<const Transform> numeric) {
    const auto* src = static_cast<const float*>(input);
    auto* dst = static_cast<float*>(output);
    constexpr auto bytes = static_cast<std::ptrdiff_t>(sizeof(float));
    size_t i = 0;
    if (step == bytes) i = native_span<1>(src, dst, n, numeric);
    else if (step == 2*bytes) i = native_span<2>(src, dst, n, numeric);
    else if (step == -bytes) i = native_span<-1>(src, dst, n, numeric);
    else if (step == -2*bytes) i = native_span<-2>(src, dst, n, numeric);
    if (i == n) return;
    const auto* tail = static_cast<const std::byte*>(input) + static_cast<std::ptrdiff_t>(i)*step;
    strided_row<F32<true>>(tail, dst+i, n-i, step, numeric);
}

// Transpose register tiles so both the loads and stores are contiguous.
// A lane swap between 128-bit halves finishes each pair of output rows.
inline void transpose(__m256d (&v)[4]) {
    const auto a = _mm256_unpacklo_pd(v[0], v[1]), b = _mm256_unpackhi_pd(v[0], v[1]);
    const auto c = _mm256_unpacklo_pd(v[2], v[3]), d = _mm256_unpackhi_pd(v[2], v[3]);
    v[0] = _mm256_permute2f128_pd(a, c, 0x20);
    v[1] = _mm256_permute2f128_pd(b, d, 0x20);
    v[2] = _mm256_permute2f128_pd(a, c, 0x31);
    v[3] = _mm256_permute2f128_pd(b, d, 0x31);
}

inline void transpose(__m256 (&v)[8]) {
    for (size_t i = 0; i < 8; i += 4) {
        const auto a = _mm256_unpacklo_ps(v[i], v[i+1]), b = _mm256_unpackhi_ps(v[i], v[i+1]);
        const auto c = _mm256_unpacklo_ps(v[i+2], v[i+3]), d = _mm256_unpackhi_ps(v[i+2], v[i+3]);
        v[i]   = _mm256_shuffle_ps(a, c, 0x44);
        v[i+1] = _mm256_shuffle_ps(a, c, 0xee);
        v[i+2] = _mm256_shuffle_ps(b, d, 0x44);
        v[i+3] = _mm256_shuffle_ps(b, d, 0xee);
    }
    for (size_t i = 0; i < 4; ++i) {
        const auto lo = _mm256_permute2f128_ps(v[i], v[i+4], 0x20);
        v[i+4] = _mm256_permute2f128_ps(v[i], v[i+4], 0x31);
        v[i] = lo;
    }
}

template<class Ops>
void transposed(View input, void* output, std::ptrdiff_t row_step, std::ptrdiff_t column_step,
                std::span<const Transform> numeric) {
    using T = typename Ops::T;
    constexpr auto lanes = 32 / sizeof(T);
    const auto* src = static_cast<const std::byte*>(input.data);
    auto* dst = static_cast<T*>(output);
    const auto w = input.width;
    for (size_t y = 0; y < input.height; y += lanes) {
        const auto low = row_step < 0 ? y+lanes-1 : y;
        const auto* base = src + static_cast<std::ptrdiff_t>(low)*row_step;
        size_t x = 0;
        for (; x+lanes <= w; x += lanes) {
            typename Ops::Vec v[lanes];
            for (size_t j = 0; j < lanes; ++j) {
                const auto* p = base + static_cast<std::ptrdiff_t>(x+j)*column_step;
                v[j] = Ops::load(reinterpret_cast<const T*>(p));
            }
            transpose(v);
            apply<Ops>(numeric, v);
            for (size_t j = 0; j < lanes; ++j)
                Ops::store(dst + (row_step < 0 ? low-j : low+j)*w + x, v[j]);
        }
        if (x != w) {
            for (size_t r = y; r < y+lanes; ++r) {
                const auto* p = src + static_cast<std::ptrdiff_t>(r)*row_step;
                strided_row<Ops>(p + static_cast<std::ptrdiff_t>(x)*column_step, dst + r*w + x, w-x, column_step, numeric);
            }
        }
    }
}

template<class Ops>
inline __m128i compare(typename Ops::Vec x, const Chain& chain) {
    return _mm_blendv_epi8(_mm_set1_epi8(chain.on_false), _mm_set1_epi8(chain.on_true),
                           Ops::greater(x, chain.threshold));
}

template<class Ops, size_t N>
inline void block(const typename Ops::T* src, Byte* dst, const Chain& chain) {
    using T = typename Ops::T;
    constexpr auto lanes = 32 / sizeof(T);
    typename Ops::Vec values[N];
    for (size_t j = 0; j < N; ++j) values[j] = Ops::load(src + lanes*j);
    apply<Ops>(chain.numeric, values);
    if (chain.compare) {
        for (size_t j = 0; j < N; ++j) {
            const auto bits = compare<Ops>(values[j], chain);
            std::memcpy(dst + lanes*j, &bits, lanes);
        }
    } else {
        for (size_t j = 0; j < N; ++j) Ops::store(reinterpret_cast<T*>(dst) + lanes*j, values[j]);
    }
}

template<class Ops>
void floating(const void* input, void* output, size_t n, const Chain& chain) {
    using T = typename Ops::T;
    constexpr auto lanes = 32 / sizeof(T);
    const auto* src = static_cast<const T*>(input);
    auto* dst = static_cast<Byte*>(output);
    const auto stride = chain.compare ? 1 : sizeof(T);
    size_t i = 0;
    if constexpr (std::is_same_v<Ops, F32<true>>) {
        if (!chain.compare)
            i = native_span<1>(src, static_cast<float*>(output), n, chain.numeric);
    }
    for (; i + 4*lanes <= n; i += 4*lanes) block<Ops, 4>(src + i, dst + stride*i, chain);
    for (; i + lanes <= n; i += lanes) block<Ops, 1>(src + i, dst + stride*i, chain);
    if (i == n) return;

    // Repeat a live lane rather than evaluating padding (e.g. zero * infinity).
    const auto mask = Ops::valid(n - i);
    typename Ops::Vec tail[] = {Ops::tail(src + i, mask)};
    apply<Ops>(chain.numeric, tail);
    if (chain.compare) {
        const auto bits = compare<Ops>(tail[0], chain);
        std::memcpy(dst + i, &bits, n - i);
    } else Ops::store_tail(static_cast<T*>(output) + i, mask, tail[0]);
}

template<class MapByte, class MapVector>
void byte_stream(const Byte* src, Byte* dst, size_t n, MapByte map, MapVector vector) {
    const auto load = [&](const Byte* p) {
        return vector(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)));
    };
    const auto line = [&]<bool Stream>(const Byte* p, Byte* out) {
        const auto lo = load(p), hi = load(p + 32);
        if constexpr (Stream) {
            _mm256_stream_si256(reinterpret_cast<__m256i*>(out), lo);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(out + 32), hi);
        } else {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out), lo);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 32), hi);
        }
    };
    auto i = mask_lines(src, dst, n, map, line, [] { _mm_sfence(); });
    if (i + 32 <= n) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), load(src + i));
        i += 32;
    }
    for (; i < n; ++i) dst[i] = map(src[i]);
}

template<bool Less>
void mask_bytes(const Byte* src, Byte* dst, size_t n, ByteMask mask) {
    const auto limit = _mm256_set1_epi8(static_cast<char>(mask.limit));
    byte_stream(src, dst, n, mask, [=](__m256i x) {
        // Saturating subtraction selects the strict side; clamp to canonical 0/1.
        const auto d = Less ? _mm256_subs_epu8(limit, x) : _mm256_subs_epu8(x, limit);
        return _mm256_min_epu8(d, _mm256_set1_epi8(1));
    });
}

void bytes(const Byte* src, Byte* dst, size_t n, const Chain& chain) {
    if (chain.compare) {
        const ByteMask mask(chain);
        if (mask.less) return mask_bytes<true>(src, dst, n, mask);
        return mask_bytes<false>(src, dst, n, mask);
    }
    if (chain.numeric.size() % 2 == 0) {
        if (src != dst) std::memcpy(dst, src, n);
        return;
    }
    byte_stream(src, dst, n, [](Byte x) { return Byte(~x); },
                [](__m256i x) { return _mm256_xor_si256(x, _mm256_set1_epi8(-1)); });
}
} // namespace

void FastGaussian::avx2(const float* src, float* dst, size_t h, size_t first, size_t last) const {
    filter(src,dst,h,first,last,[&](auto at, float* out, size_t n) {
        size_t x = 0;
        // Broadcast a tap once for four independent accumulators. The tail
        // uses the same weighted pairs, including at the real image borders.
        const auto blocks = [&]<size_t N>() {
            const auto center = _mm256_set1_ps(kernel[0]);
            for (; x+8*N <= n; x += 8*N) {
                __m256 sum[N];
                const auto* mid = at(0)+x;
                for (size_t i = 0; i < N; ++i)
                    sum[i] = _mm256_mul_ps(_mm256_loadu_ps(mid+8*i),center);
                for (Index k = 1; k <= Index(radius); ++k) {
                    const auto weight = _mm256_set1_ps(kernel[k]);
                    const auto* left = at(-k)+x;
                    const auto* right = at(k)+x;
                    for (size_t i = 0; i < N; ++i) {
                        const auto a = _mm256_mul_ps(_mm256_loadu_ps(left+8*i),weight);
                        const auto b = _mm256_mul_ps(_mm256_loadu_ps(right+8*i),weight);
                        sum[i] = _mm256_add_ps(sum[i],_mm256_add_ps(a,b));
                    }
                }
                for (size_t i = 0; i < N; ++i) _mm256_storeu_ps(out+x+8*i,sum[i]);
            }
        };
        blocks.template operator()<4>();
        blocks.template operator()<1>();
        scalar(at,out,n,x);
    });
}

void transpose_avx2(View input, void* output, std::ptrdiff_t row_step, std::ptrdiff_t column_step,
                    std::span<const Transform> numeric) {
    if (input.dtype == DType::f64) transposed<F64>(input, output, row_step, column_step, numeric);
    else if (native_f32(Chain{numeric})) transposed<F32<true>>(input, output, row_step, column_step, numeric);
    else transposed<F32<false>>(input, output, row_step, column_step, numeric);
}

StridedRow select_row_avx2(DType type, std::span<const Transform> numeric) {
    if (type == DType::f64) return strided_row<F64>;
    if (native_f32(Chain{numeric})) return native_row;
    return strided_row<F32<false>>;
}

#if defined(_MSC_VER)
__declspec(noinline)
#else
__attribute__((noinline))
#endif
void execute_avx2(View input, const Chain& chain, void* output) {
    const auto n = input.height * input.width;
    if (input.dtype == DType::f32) {
        if (native_f32(chain)) floating<F32<true>>(input.data, output, n, chain);
        else floating<F32<false>>(input.data, output, n, chain);
    } else if (input.dtype == DType::f64) floating<F64>(input.data, output, n, chain);
    else bytes(static_cast<const Byte*>(input.data), static_cast<Byte*>(output), n, chain);
}
} // namespace slimcv::pipeline::backend::vector_detail
#endif
