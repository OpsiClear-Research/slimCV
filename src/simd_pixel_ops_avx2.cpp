#include "pixel_ops_detail.hpp"

#ifdef SLIMCV_AVX2
#include <immintrin.h>
#include <limits>
#include <cmath>

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize ("fp-contract=off")
#endif

namespace slimcv::detail {
namespace {

template<ChannelOp Op>
std::size_t apply_u8(const std::uint8_t* a, const std::uint8_t* b,
                     std::uint8_t* out, std::size_t count) {
    const auto end = count - count % 32;
    for (std::size_t i = 0; i < end; i += 32) {
        const auto x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        const auto y = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        __m256i result;
        if constexpr (Op == ChannelOp::add_sat) result = _mm256_adds_epu8(x, y);
        else if constexpr (Op == ChannelOp::sub_sat) result = _mm256_subs_epu8(x, y);
        else if constexpr (Op == ChannelOp::add_mod) result = _mm256_add_epi8(x, y);
        else if constexpr (Op == ChannelOp::sub_mod) result = _mm256_sub_epi8(x, y);
        else if constexpr (Op == ChannelOp::absdiff) {
            result = _mm256_or_si256(_mm256_subs_epu8(x, y), _mm256_subs_epu8(y, x));
        } else if constexpr (Op == ChannelOp::darker) result = _mm256_min_epu8(x, y);
        else if constexpr (Op == ChannelOp::lighter) result = _mm256_max_epu8(x, y);
        else if constexpr (Op == ChannelOp::bit_and) result = _mm256_and_si256(x, y);
        else if constexpr (Op == ChannelOp::bit_or) result = _mm256_or_si256(x, y);
        else if constexpr (Op == ChannelOp::bit_xor) result = _mm256_xor_si256(x, y);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), result);
    }
    return end;
}

template<class T>
T blend_scalar(T x, T y, T wa, T wb, bool interpolate) {
    if (x == y) return x;
    if (std::signbit(x) != std::signbit(y) &&
        (interpolate || (std::isfinite(x) && std::isfinite(y) &&
         std::abs(x) > (std::numeric_limits<T>::max)() - std::abs(y)))) {
        return x * wa + y * wb;
    }
    return x + (y - x) * wb;
}

}  // namespace

std::size_t channel_op_u8_avx2(const std::uint8_t* a, const std::uint8_t* b,
                               std::uint8_t* out, std::size_t count, ChannelOp op) {
    switch (op) {
#define PIXEL_OP_CASE(name) case ChannelOp::name: return apply_u8<ChannelOp::name>(a, b, out, count)
        PIXEL_OP_CASE(add_sat);
        PIXEL_OP_CASE(sub_sat);
        PIXEL_OP_CASE(add_mod);
        PIXEL_OP_CASE(sub_mod);
        PIXEL_OP_CASE(absdiff);
        PIXEL_OP_CASE(darker);
        PIXEL_OP_CASE(lighter);
        PIXEL_OP_CASE(bit_and);
        PIXEL_OP_CASE(bit_or);
        PIXEL_OP_CASE(bit_xor);
#undef PIXEL_OP_CASE
        default: return 0;
    }
}

std::size_t blend_f32_avx2(const float* a, const float* b, float* out,
                           std::size_t count, float weight_a, float weight_b, bool interpolate) {
    const auto wa = _mm256_set1_ps(weight_a), wb = _mm256_set1_ps(weight_b);
    const auto zero = _mm256_setzero_ps();
    const auto end = count - count % 8;
    std::size_t i = 0;
    for (; i < end; i += 8) {
        const auto x = _mm256_loadu_ps(a + i);
        const auto y = _mm256_loadu_ps(b + i);
        const auto equal = _mm256_cmp_ps(x, y, _CMP_EQ_OQ);
        auto left = _mm256_andnot_ps(equal, x), right = _mm256_andnot_ps(equal, y);
        auto weighted = zero;
        if (interpolate) {
            const auto opposite = _mm256_xor_ps(left, right);
            const auto opposite_x = _mm256_blendv_ps(zero, left, opposite);
            const auto opposite_y = _mm256_blendv_ps(zero, right, opposite);
            weighted = _mm256_add_ps(_mm256_mul_ps(opposite_x, wa), _mm256_mul_ps(opposite_y, wb));
            left = _mm256_blendv_ps(left, zero, opposite);
            right = _mm256_blendv_ps(right, zero, opposite);
            const auto value = _mm256_add_ps(left, _mm256_mul_ps(_mm256_sub_ps(right, left), wb));
            weighted = _mm256_blendv_ps(value, weighted, opposite);
        } else {
            const auto limit = _mm256_set1_ps((std::numeric_limits<float>::max)());
            const auto sign = _mm256_set1_ps(-0.0f);
            const auto abs_x = _mm256_andnot_ps(sign, left), abs_y = _mm256_andnot_ps(sign, right);
            const auto finite = _mm256_and_ps(_mm256_cmp_ps(abs_x, limit, _CMP_LE_OQ),
                                              _mm256_cmp_ps(abs_y, limit, _CMP_LE_OQ));
            const auto overflow = _mm256_cmp_ps(abs_x, _mm256_sub_ps(limit, abs_y), _CMP_GT_OQ);
            const auto wide = _mm256_and_ps(_mm256_xor_ps(left, right), _mm256_and_ps(finite, overflow));
            const auto wx = _mm256_blendv_ps(zero, left, wide), wy = _mm256_blendv_ps(zero, right, wide);
            left = _mm256_blendv_ps(left, zero, wide);
            right = _mm256_blendv_ps(right, zero, wide);
            const auto value = _mm256_add_ps(left, _mm256_mul_ps(_mm256_sub_ps(right, left), wb));
            const auto safe = _mm256_add_ps(_mm256_mul_ps(wx, wa), _mm256_mul_ps(wy, wb));
            weighted = _mm256_blendv_ps(value, safe, wide);
        }
        const auto result = _mm256_blendv_ps(weighted, x, equal);
        // Let the scalar expression determine NaN payloads for this vector.
        if (_mm256_movemask_ps(_mm256_cmp_ps(result, result, _CMP_UNORD_Q))) {
            for (std::size_t lane = 0; lane < 8; ++lane)
                out[i + lane] = blend_scalar(a[i + lane], b[i + lane], weight_a, weight_b, interpolate);
            continue;
        }
        _mm256_storeu_ps(out + i, result);
    }
    return i;
}

std::size_t blend_f64_avx2(const double* a, const double* b, double* out,
                           std::size_t count, double weight_a, double weight_b, bool interpolate) {
    const auto wa = _mm256_set1_pd(weight_a), wb = _mm256_set1_pd(weight_b);
    const auto zero = _mm256_setzero_pd();
    const auto end = count - count % 4;
    std::size_t i = 0;
    for (; i < end; i += 4) {
        const auto x = _mm256_loadu_pd(a + i);
        const auto y = _mm256_loadu_pd(b + i);
        const auto equal = _mm256_cmp_pd(x, y, _CMP_EQ_OQ);
        auto left = _mm256_andnot_pd(equal, x), right = _mm256_andnot_pd(equal, y);
        auto weighted = zero;
        if (interpolate) {
            const auto opposite = _mm256_xor_pd(left, right);
            const auto opposite_x = _mm256_blendv_pd(zero, left, opposite);
            const auto opposite_y = _mm256_blendv_pd(zero, right, opposite);
            weighted = _mm256_add_pd(_mm256_mul_pd(opposite_x, wa), _mm256_mul_pd(opposite_y, wb));
            left = _mm256_blendv_pd(left, zero, opposite);
            right = _mm256_blendv_pd(right, zero, opposite);
            const auto value = _mm256_add_pd(left, _mm256_mul_pd(_mm256_sub_pd(right, left), wb));
            weighted = _mm256_blendv_pd(value, weighted, opposite);
        } else {
            const auto limit = _mm256_set1_pd((std::numeric_limits<double>::max)());
            const auto sign = _mm256_set1_pd(-0.0);
            const auto abs_x = _mm256_andnot_pd(sign, left), abs_y = _mm256_andnot_pd(sign, right);
            const auto finite = _mm256_and_pd(_mm256_cmp_pd(abs_x, limit, _CMP_LE_OQ),
                                              _mm256_cmp_pd(abs_y, limit, _CMP_LE_OQ));
            const auto overflow = _mm256_cmp_pd(abs_x, _mm256_sub_pd(limit, abs_y), _CMP_GT_OQ);
            const auto wide = _mm256_and_pd(_mm256_xor_pd(left, right), _mm256_and_pd(finite, overflow));
            const auto wx = _mm256_blendv_pd(zero, left, wide), wy = _mm256_blendv_pd(zero, right, wide);
            left = _mm256_blendv_pd(left, zero, wide);
            right = _mm256_blendv_pd(right, zero, wide);
            const auto value = _mm256_add_pd(left, _mm256_mul_pd(_mm256_sub_pd(right, left), wb));
            const auto safe = _mm256_add_pd(_mm256_mul_pd(wx, wa), _mm256_mul_pd(wy, wb));
            weighted = _mm256_blendv_pd(value, safe, wide);
        }
        const auto result = _mm256_blendv_pd(weighted, x, equal);
        if (_mm256_movemask_pd(_mm256_cmp_pd(result, result, _CMP_UNORD_Q))) {
            for (std::size_t lane = 0; lane < 4; ++lane)
                out[i + lane] = blend_scalar(a[i + lane], b[i + lane], weight_a, weight_b, interpolate);
            continue;
        }
        _mm256_storeu_pd(out + i, result);
    }
    return i;
}

}  // namespace slimcv::detail
#endif
