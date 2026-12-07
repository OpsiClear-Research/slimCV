#include "windowed_resample_detail.hpp"

#ifdef SLIMCV_AVX2
#include <immintrin.h>

#if defined(_MSC_VER) && !defined(__clang__)
#pragma float_control(precise, on, push)
#pragma fp_contract(off)
#elif defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize ("fp-contract=off")
#endif

namespace slimcv::detail {
namespace {

void accumulate_u8(__m256i pixels, __m256i weights, __m256i& even, __m256i& odd) {
    even = _mm256_add_epi64(even, _mm256_mul_epi32(pixels, weights));
    odd = _mm256_add_epi64(odd, _mm256_mul_epi32(_mm256_srli_epi64(pixels, 32),
                                                _mm256_srli_epi64(weights, 32)));
}

}  // namespace

std::uint8_t resample_horiz_u8_avx2(const std::uint8_t* src, std::size_t stride,
                                   const std::int32_t* weights, std::size_t taps) {
    auto even = _mm256_setzero_si256();
    auto odd = _mm256_setzero_si256();
    std::size_t tap = 0;
    for (; taps - tap >= 8; tap += 8) {
        const auto* pixel = src + tap * stride;
        const auto bytes = stride == 1
            ? _mm_loadl_epi64(reinterpret_cast<const __m128i*>(pixel))
            : _mm_setr_epi8(static_cast<char>(pixel[0]), static_cast<char>(pixel[stride]),
                            static_cast<char>(pixel[2 * stride]), static_cast<char>(pixel[3 * stride]),
                            static_cast<char>(pixel[4 * stride]), static_cast<char>(pixel[5 * stride]),
                            static_cast<char>(pixel[6 * stride]), static_cast<char>(pixel[7 * stride]),
                            0, 0, 0, 0, 0, 0, 0, 0);
        accumulate_u8(_mm256_cvtepu8_epi32(bytes),
                      _mm256_loadu_si256(reinterpret_cast<const __m256i*>(weights + tap)),
                      even, odd);
    }
    std::int64_t lanes[4];
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(lanes), _mm256_add_epi64(even, odd));
    auto sum = kHalf + lanes[0] + lanes[1] + lanes[2] + lanes[3];
    for (; tap < taps; ++tap) sum += std::int64_t{weights[tap]} * src[tap * stride];
    return resample_clip_u8(sum);
}

std::size_t resample_vert_u8_avx2(const std::uint8_t* src, std::uint8_t* dst,
                                 std::size_t width, const std::int32_t* weights,
                                 std::size_t taps) {
    std::size_t x = 0;
    for (; width - x >= 8; x += 8) {
        auto even = _mm256_set1_epi64x(kHalf);
        auto odd = even;
        for (std::size_t tap = 0; tap < taps; ++tap) {
            const auto bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + tap * width + x));
            accumulate_u8(_mm256_cvtepu8_epi32(bytes), _mm256_set1_epi32(weights[tap]), even, odd);
        }
        std::int64_t even_lanes[4], odd_lanes[4];
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(even_lanes), even);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(odd_lanes), odd);
        for (std::size_t lane = 0; lane < 4; ++lane) {
            dst[x + 2 * lane] = resample_clip_u8(even_lanes[lane]);
            dst[x + 2 * lane + 1] = resample_clip_u8(odd_lanes[lane]);
        }
    }
    return x;
}

std::size_t resample_vert_f32_avx2(const float* src, float* dst, std::size_t width,
                                  const float* weights, std::size_t taps) {
    std::size_t x = 0;
    for (; width - x >= 8; x += 8) {
        auto low = _mm256_setzero_pd();
        auto high = _mm256_setzero_pd();
        for (std::size_t tap = 0; tap < taps; ++tap) {
            const auto values = _mm256_loadu_ps(src + tap * width + x);
            const auto weight = _mm256_set1_pd(static_cast<double>(weights[tap]));
            const auto lo = _mm256_cvtps_pd(_mm256_castps256_ps128(values));
            const auto hi = _mm256_cvtps_pd(_mm256_extractf128_ps(values, 1));
            low = _mm256_add_pd(low, _mm256_mul_pd(lo, weight));
            high = _mm256_add_pd(high, _mm256_mul_pd(hi, weight));
        }
        _mm_storeu_ps(dst + x, _mm256_cvtpd_ps(low));
        _mm_storeu_ps(dst + x + 4, _mm256_cvtpd_ps(high));
    }
    return x;
}

}  // namespace slimcv::detail

#if defined(_MSC_VER) && !defined(__clang__)
#pragma float_control(pop)
#endif
#endif
