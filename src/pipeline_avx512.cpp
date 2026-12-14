#include "pipeline_dense.hpp"

#if defined(SLIMCV_PIPELINE_AVX512)
#include <immintrin.h>
#include <cstdint>

namespace slimcv::pipeline::backend::vector_detail {
namespace {
using std::size_t;
using Byte = std::uint8_t;

// Eight pixels per register. A masked load repeats a live lane in the tail so
// padding cannot introduce a floating-point exception (e.g. zero * infinity).
struct F32 {
    using T = float;
    using Vec = __m256;
    static Vec load(const T* p, __mmask8 valid = 0xff) {
        return _mm256_mask_loadu_ps(_mm256_set1_ps(*p), valid, p);
    }
    static Vec load_pairs(const T* p) {
        return _mm256_permutex2var_ps(load(p), _mm256_setr_epi32(0, 2, 4, 6, 9, 11, 13, 15), load(p+7));
    }
    static void store(T* p, Vec x) { _mm256_storeu_ps(p, x); }
    static void store(T* p, __mmask8 valid, Vec x) { _mm256_mask_storeu_ps(p, valid, x); }
    static __m512d widen(Vec x) { return _mm512_maskz_cvtps_pd(0xff, x); }
    static Vec scale(Vec x, double p) { return _mm512_maskz_cvtpd_ps(0xff, _mm512_mul_pd(widen(x), _mm512_set1_pd(p))); }
    static Vec add(Vec x, double p) { return _mm512_maskz_cvtpd_ps(0xff, _mm512_add_pd(widen(x), _mm512_set1_pd(p))); }
    static Vec invert(Vec x) { return _mm256_sub_ps(_mm256_set1_ps(1), x); }
    static Vec clamp(Vec x) {
        // x86 min/max return operand two on ties and unordered comparisons.
        return _mm256_min_ps(_mm256_set1_ps(1), _mm256_max_ps(_mm256_setzero_ps(), x));
    }
};

struct F64 {
    using T = double;
    using Vec = __m512d;
    static Vec load(const T* p, __mmask8 valid = 0xff) {
        return _mm512_mask_loadu_pd(_mm512_set1_pd(*p), valid, p);
    }
    static Vec load_pairs(const T* p) {
        return _mm512_permutex2var_pd(load(p), _mm512_setr_epi64(0, 2, 4, 6, 9, 11, 13, 15), load(p+7));
    }
    static void store(T* p, Vec x) { _mm512_storeu_pd(p, x); }
    static void store(T* p, __mmask8 valid, Vec x) { _mm512_mask_storeu_pd(p, valid, x); }
    static Vec widen(Vec x) { return x; }
    static Vec scale(Vec x, double p) { return _mm512_mul_pd(x, _mm512_set1_pd(p)); }
    static Vec add(Vec x, double p) { return _mm512_add_pd(x, _mm512_set1_pd(p)); }
    static Vec invert(Vec x) { return _mm512_sub_pd(_mm512_set1_pd(1), x); }
    static Vec clamp(Vec x) {
        return _mm512_maskz_min_pd(0xff, _mm512_set1_pd(1), _mm512_maskz_max_pd(0xff, _mm512_setzero_pd(), x));
    }
};

template<class Ops, size_t N>
inline void block(const typename Ops::T* src, void* output, size_t i, const Chain& chain, __mmask8 valid) {
    typename Ops::Vec values[N];
    for (size_t j = 0; j < N; ++j) values[j] = Ops::load(src + i + 8*j, valid);
    apply<Ops>(chain.numeric, values);
    if (chain.compare) {
        const auto threshold = _mm512_set1_pd(chain.threshold);
        const auto low = _mm_set1_epi8(chain.on_false), high = _mm_set1_epi8(chain.on_true);
        auto* dst = static_cast<Byte*>(output);
        for (size_t j = 0; j < N; ++j) {
            const auto mask = _mm512_cmp_pd_mask(Ops::widen(values[j]), threshold, _CMP_GT_OQ);
            _mm_mask_storeu_epi8(dst + i + 8*j, valid, _mm_mask_blend_epi8(mask, low, high));
        }
    } else {
        auto* dst = static_cast<typename Ops::T*>(output);
        for (size_t j = 0; j < N; ++j) Ops::store(dst + i + 8*j, valid, values[j]);
    }
}

template<class Ops>
void floating(const void* input, void* output, size_t n, const Chain& chain) {
    const auto* src = static_cast<const typename Ops::T*>(input);
    size_t i = 0;
    for (; i + 32 <= n; i += 32) block<Ops, 4>(src, output, i, chain, 0xff);
    for (; i + 8 <= n; i += 8) block<Ops, 1>(src, output, i, chain, 0xff);
    if (i != n) block<Ops, 1>(src, output, i, chain, static_cast<__mmask8>((1u << (n - i)) - 1));
}

template<bool Less>
void mask_bytes(const Byte* src, Byte* dst, size_t n, ByteMask mask) {
    const auto limit = _mm512_set1_epi8(static_cast<char>(mask.limit));
    const auto compare = [=](__m512i x) {
        const auto bits = Less ? _mm512_cmpgt_epu8_mask(limit, x) : _mm512_cmpgt_epu8_mask(x, limit);
        return _mm512_maskz_set1_epi8(bits, 1);
    };
    const auto line = [&]<bool Stream>(const Byte* p, Byte* out) {
        const auto x = compare(_mm512_loadu_si512(p));
        if constexpr (Stream) _mm512_stream_si512(reinterpret_cast<__m512i*>(out), x);
        else _mm512_storeu_si512(out, x);
    };
    const auto i = mask_lines(src, dst, n, mask, line, [] { _mm_sfence(); });
    if (i != n) {
        const auto valid = (UINT64_C(1) << (n - i)) - 1;
        const auto x = _mm512_maskz_loadu_epi8(valid, src + i);
        _mm512_mask_storeu_epi8(dst + i, valid, compare(x));
    }
}

void bytes(const Byte* src, Byte* dst, size_t n, const Chain& chain) {
    if (chain.compare) {
        const ByteMask mask(chain);
        if (mask.less) return mask_bytes<true>(src, dst, n, mask);
        return mask_bytes<false>(src, dst, n, mask);
    }
    const bool invert = chain.numeric.size() % 2 != 0;
    const auto run = [&](size_t i, __mmask64 valid) {
        auto x = _mm512_maskz_loadu_epi8(valid, src + i);
        if (invert) x = _mm512_xor_si512(x, _mm512_set1_epi8(-1));
        _mm512_mask_storeu_epi8(dst + i, valid, x);
    };
    size_t i = 0;
    for (; i + 64 <= n; i += 64) run(i, UINT64_MAX);
    if (i != n) run(i, (UINT64_C(1) << (n - i)) - 1);
}
} // namespace

StridedRow select_row(DType type, std::span<const Transform>) {
    if (type == DType::f32) return strided_row<F32>;
    return strided_row<F64>;
}

#if defined(_MSC_VER)
__declspec(noinline)
#else
__attribute__((noinline))
#endif
void execute(View input, const Chain& chain, void* output) {
    const auto n = input.height * input.width;
    if (input.dtype == DType::f32) floating<F32>(input.data, output, n, chain);
    else if (input.dtype == DType::f64) floating<F64>(input.data, output, n, chain);
    else bytes(static_cast<const Byte*>(input.data), static_cast<Byte*>(output), n, chain);
}
} // namespace slimcv::pipeline::backend::vector_detail
#endif
