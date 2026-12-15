#include <cstddef>
#include <cstdint>
#include <immintrin.h>

#if defined(_MSC_VER) && !defined(__clang__)
#pragma float_control(precise, on, push)
#pragma fp_contract(off)
#elif defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

namespace slimcv::simd {

using RemapFallbackFn = void (*)(const void* ctx, std::size_t pixel_index);

namespace {

inline __m256i mul_u64_avx2(__m256i a, __m256i b) noexcept {
    const __m256i a_hi = _mm256_srli_epi64(a, 32);
    const __m256i b_hi = _mm256_srli_epi64(b, 32);
    const __m256i lo = _mm256_mul_epu32(a, b);
    const __m256i mid1 = _mm256_mul_epu32(a_hi, b);
    const __m256i mid2 = _mm256_mul_epu32(a, b_hi);
    const __m256i mid = _mm256_slli_epi64(_mm256_add_epi64(mid1, mid2), 32);
    return _mm256_add_epi64(lo, mid);
}

inline void fallback_range(RemapFallbackFn fallback, const void* ctx,
                           std::size_t start, std::size_t count) {
    for (std::size_t lane = 0; lane < count; ++lane) {
        fallback(ctx, start + lane);
    }
}

} // namespace

std::size_t remap_2d_bilinear_f32(
    const float* input, const void* map_y, const void* map_x, float* output,
    bool map_is_f64, std::size_t src_h, std::size_t src_w, std::size_t channels,
    std::size_t begin, std::size_t end,
    RemapFallbackFn fallback, const void* fallback_ctx) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const std::size_t row_elems = src_w * channels;
    std::size_t i = begin;

    if (!map_is_f64) {
        const auto* my = static_cast<const float*>(map_y);
        const auto* mx = static_cast<const float*>(map_x);
        const __m256 zero = _mm256_setzero_ps();
        const __m256 one = _mm256_set1_ps(1.0f);
        const __m256 max_x = _mm256_set1_ps(static_cast<float>(src_w - 1));
        const __m256 max_y = _mm256_set1_ps(static_cast<float>(src_h - 1));
        const __m256i row_stride = _mm256_set1_epi32(static_cast<int>(row_elems));
        const __m256i ch_stride = _mm256_set1_epi32(static_cast<int>(channels));

        for (; i + 8 <= end; i += 8) {
            const __m256 vx = _mm256_loadu_ps(mx + i);
            const __m256 vy = _mm256_loadu_ps(my + i);
            const __m256 ok_x = _mm256_and_ps(
                _mm256_cmp_ps(vx, zero, _CMP_GE_OQ),
                _mm256_cmp_ps(vx, max_x, _CMP_LT_OQ));
            const __m256 ok_y = _mm256_and_ps(
                _mm256_cmp_ps(vy, zero, _CMP_GE_OQ),
                _mm256_cmp_ps(vy, max_y, _CMP_LT_OQ));
            if (_mm256_movemask_ps(_mm256_and_ps(ok_x, ok_y)) != 0xff) {
                fallback_range(fallback, fallback_ctx, i, 8);
                continue;
            }

            const __m256 fx = _mm256_floor_ps(vx);
            const __m256 fy = _mm256_floor_ps(vy);
            const __m256 dx = _mm256_sub_ps(vx, fx);
            const __m256 dy = _mm256_sub_ps(vy, fy);
            const __m256 omx = _mm256_sub_ps(one, dx);
            const __m256 omy = _mm256_sub_ps(one, dy);

            const __m256i ix = _mm256_cvttps_epi32(fx);
            const __m256i iy = _mm256_cvttps_epi32(fy);
            const __m256i base = _mm256_add_epi32(
                _mm256_mullo_epi32(iy, row_stride),
                channels == 1 ? ix : _mm256_mullo_epi32(ix, ch_stride));

            if (channels == 1) {
                const __m256 tl = _mm256_i32gather_ps(input, base, 4);
                const __m256 tr = _mm256_i32gather_ps(input + 1, base, 4);
                const __m256 bl = _mm256_i32gather_ps(input + row_elems, base, 4);
                const __m256 br = _mm256_i32gather_ps(input + row_elems + 1, base, 4);
                const __m256 top = _mm256_add_ps(_mm256_mul_ps(omx, tl), _mm256_mul_ps(dx, tr));
                const __m256 bot = _mm256_add_ps(_mm256_mul_ps(omx, bl), _mm256_mul_ps(dx, br));
                const __m256 val = _mm256_add_ps(_mm256_mul_ps(omy, top), _mm256_mul_ps(dy, bot));
                _mm256_storeu_ps(output + i, val);
            } else {
                alignas(32) float scratch[8];
                for (std::size_t k = 0; k < channels; ++k) {
                    const float* ch_ptr = input + k;
                    const __m256 tl = _mm256_i32gather_ps(ch_ptr, base, 4);
                    const __m256 tr = _mm256_i32gather_ps(ch_ptr + channels, base, 4);
                    const __m256 bl = _mm256_i32gather_ps(ch_ptr + row_elems, base, 4);
                    const __m256 br = _mm256_i32gather_ps(ch_ptr + row_elems + channels, base, 4);
                    const __m256 top = _mm256_add_ps(_mm256_mul_ps(omx, tl), _mm256_mul_ps(dx, tr));
                    const __m256 bot = _mm256_add_ps(_mm256_mul_ps(omx, bl), _mm256_mul_ps(dx, br));
                    const __m256 val = _mm256_add_ps(_mm256_mul_ps(omy, top), _mm256_mul_ps(dy, bot));
                    _mm256_store_ps(scratch, val);
                    for (std::size_t lane = 0; lane < 8; ++lane) {
                        output[(i + lane) * channels + k] = scratch[lane];
                    }
                }
            }
        }
    } else {
        const auto* my = static_cast<const double*>(map_y);
        const auto* mx = static_cast<const double*>(map_x);
        const __m256d zero = _mm256_setzero_pd();
        const __m256d one = _mm256_set1_pd(1.0);
        const __m256d max_x = _mm256_set1_pd(static_cast<double>(src_w - 1));
        const __m256d max_y = _mm256_set1_pd(static_cast<double>(src_h - 1));
        const __m128i row_stride = _mm_set1_epi32(static_cast<int>(row_elems));
        const __m128i ch_stride = _mm_set1_epi32(static_cast<int>(channels));

        for (; i + 4 <= end; i += 4) {
            const __m256d vx = _mm256_loadu_pd(mx + i);
            const __m256d vy = _mm256_loadu_pd(my + i);
            const __m256d ok_x = _mm256_and_pd(
                _mm256_cmp_pd(vx, zero, _CMP_GE_OQ),
                _mm256_cmp_pd(vx, max_x, _CMP_LT_OQ));
            const __m256d ok_y = _mm256_and_pd(
                _mm256_cmp_pd(vy, zero, _CMP_GE_OQ),
                _mm256_cmp_pd(vy, max_y, _CMP_LT_OQ));
            if (_mm256_movemask_pd(_mm256_and_pd(ok_x, ok_y)) != 0x0f) {
                fallback_range(fallback, fallback_ctx, i, 4);
                continue;
            }

            const __m256d fx = _mm256_floor_pd(vx);
            const __m256d fy = _mm256_floor_pd(vy);
            const __m256d dx = _mm256_sub_pd(vx, fx);
            const __m256d dy = _mm256_sub_pd(vy, fy);
            const __m256d omx = _mm256_sub_pd(one, dx);
            const __m256d omy = _mm256_sub_pd(one, dy);

            const __m128i ix = _mm256_cvttpd_epi32(fx);
            const __m128i iy = _mm256_cvttpd_epi32(fy);
            const __m128i base = _mm_add_epi32(
                _mm_mullo_epi32(iy, row_stride),
                channels == 1 ? ix : _mm_mullo_epi32(ix, ch_stride));

            if (channels == 1) {
                const __m256d tl = _mm256_cvtps_pd(_mm_i32gather_ps(input, base, 4));
                const __m256d tr = _mm256_cvtps_pd(_mm_i32gather_ps(input + 1, base, 4));
                const __m256d bl = _mm256_cvtps_pd(_mm_i32gather_ps(input + row_elems, base, 4));
                const __m256d br = _mm256_cvtps_pd(_mm_i32gather_ps(input + row_elems + 1, base, 4));
                const __m256d top = _mm256_add_pd(_mm256_mul_pd(omx, tl), _mm256_mul_pd(dx, tr));
                const __m256d bot = _mm256_add_pd(_mm256_mul_pd(omx, bl), _mm256_mul_pd(dx, br));
                const __m256d val = _mm256_add_pd(_mm256_mul_pd(omy, top), _mm256_mul_pd(dy, bot));
                _mm_storeu_ps(output + i, _mm256_cvtpd_ps(val));
            } else {
                alignas(16) float scratch[4];
                for (std::size_t k = 0; k < channels; ++k) {
                    const float* ch_ptr = input + k;
                    const __m256d tl = _mm256_cvtps_pd(_mm_i32gather_ps(ch_ptr, base, 4));
                    const __m256d tr = _mm256_cvtps_pd(_mm_i32gather_ps(ch_ptr + channels, base, 4));
                    const __m256d bl = _mm256_cvtps_pd(_mm_i32gather_ps(ch_ptr + row_elems, base, 4));
                    const __m256d br = _mm256_cvtps_pd(_mm_i32gather_ps(ch_ptr + row_elems + channels, base, 4));
                    const __m256d top = _mm256_add_pd(_mm256_mul_pd(omx, tl), _mm256_mul_pd(dx, tr));
                    const __m256d bot = _mm256_add_pd(_mm256_mul_pd(omx, bl), _mm256_mul_pd(dx, br));
                    const __m256d val = _mm256_add_pd(_mm256_mul_pd(omy, top), _mm256_mul_pd(dy, bot));
                    _mm_store_ps(scratch, _mm256_cvtpd_ps(val));
                    for (std::size_t lane = 0; lane < 4; ++lane) {
                        output[(i + lane) * channels + k] = scratch[lane];
                    }
                }
            }
        }
    }

    _mm256_zeroupper();
    return i;
}

std::size_t remap_2d_bilinear_f64(
    const double* input, const void* map_y, const void* map_x, double* output,
    bool map_is_f64, std::size_t src_h, std::size_t src_w, std::size_t channels,
    std::size_t begin, std::size_t end,
    RemapFallbackFn fallback, const void* fallback_ctx) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const std::size_t row_elems = src_w * channels;
    const __m256d zero = _mm256_setzero_pd();
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d max_x = _mm256_set1_pd(static_cast<double>(src_w - 1));
    const __m256d max_y = _mm256_set1_pd(static_cast<double>(src_h - 1));
    const __m256i row_stride = _mm256_set1_epi64x(static_cast<std::int64_t>(row_elems));
    const __m256i ch_stride = _mm256_set1_epi64x(static_cast<std::int64_t>(channels));

    std::size_t i = begin;
    for (; i + 4 <= end; i += 4) {
        __m256d vx, vy;
        if (map_is_f64) {
            vx = _mm256_loadu_pd(static_cast<const double*>(map_x) + i);
            vy = _mm256_loadu_pd(static_cast<const double*>(map_y) + i);
        } else {
            vx = _mm256_cvtps_pd(_mm_loadu_ps(static_cast<const float*>(map_x) + i));
            vy = _mm256_cvtps_pd(_mm_loadu_ps(static_cast<const float*>(map_y) + i));
        }

        const __m256d ok_x = _mm256_and_pd(
            _mm256_cmp_pd(vx, zero, _CMP_GE_OQ),
            _mm256_cmp_pd(vx, max_x, _CMP_LT_OQ));
        const __m256d ok_y = _mm256_and_pd(
            _mm256_cmp_pd(vy, zero, _CMP_GE_OQ),
            _mm256_cmp_pd(vy, max_y, _CMP_LT_OQ));
        if (_mm256_movemask_pd(_mm256_and_pd(ok_x, ok_y)) != 0x0f) {
            fallback_range(fallback, fallback_ctx, i, 4);
            continue;
        }

        const __m256d fx = _mm256_floor_pd(vx);
        const __m256d fy = _mm256_floor_pd(vy);
        const __m256d dx = _mm256_sub_pd(vx, fx);
        const __m256d dy = _mm256_sub_pd(vy, fy);
        const __m256d omx = _mm256_sub_pd(one, dx);
        const __m256d omy = _mm256_sub_pd(one, dy);

        const __m256i ix = _mm256_cvtepi32_epi64(_mm256_cvttpd_epi32(fx));
        const __m256i iy = _mm256_cvtepi32_epi64(_mm256_cvttpd_epi32(fy));
        const __m256i base = _mm256_add_epi64(
            mul_u64_avx2(iy, row_stride),
            channels == 1 ? ix : mul_u64_avx2(ix, ch_stride));

        if (channels == 1) {
            const __m256d tl = _mm256_i64gather_pd(input, base, 8);
            const __m256d tr = _mm256_i64gather_pd(input + 1, base, 8);
            const __m256d bl = _mm256_i64gather_pd(input + row_elems, base, 8);
            const __m256d br = _mm256_i64gather_pd(input + row_elems + 1, base, 8);
            const __m256d top = _mm256_add_pd(_mm256_mul_pd(omx, tl), _mm256_mul_pd(dx, tr));
            const __m256d bot = _mm256_add_pd(_mm256_mul_pd(omx, bl), _mm256_mul_pd(dx, br));
            const __m256d val = _mm256_add_pd(_mm256_mul_pd(omy, top), _mm256_mul_pd(dy, bot));
            _mm256_storeu_pd(output + i, val);
        } else {
            alignas(32) double scratch[4];
            for (std::size_t k = 0; k < channels; ++k) {
                const double* ch_ptr = input + k;
                const __m256d tl = _mm256_i64gather_pd(ch_ptr, base, 8);
                const __m256d tr = _mm256_i64gather_pd(ch_ptr + channels, base, 8);
                const __m256d bl = _mm256_i64gather_pd(ch_ptr + row_elems, base, 8);
                const __m256d br = _mm256_i64gather_pd(ch_ptr + row_elems + channels, base, 8);
                const __m256d top = _mm256_add_pd(_mm256_mul_pd(omx, tl), _mm256_mul_pd(dx, tr));
                const __m256d bot = _mm256_add_pd(_mm256_mul_pd(omx, bl), _mm256_mul_pd(dx, br));
                const __m256d val = _mm256_add_pd(_mm256_mul_pd(omy, top), _mm256_mul_pd(dy, bot));
                _mm256_store_pd(scratch, val);
                for (std::size_t lane = 0; lane < 4; ++lane) {
                    output[(i + lane) * channels + k] = scratch[lane];
                }
            }
        }
    }

    _mm256_zeroupper();
    return i;
}

} // namespace slimcv::simd

#if defined(_MSC_VER) && !defined(__clang__)
#pragma float_control(pop)
#endif
