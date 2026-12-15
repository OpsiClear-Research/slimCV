#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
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
namespace {

// FORMAL_PIN_START:SGM_SIMD
inline void sgm_dp_step_u16_avx2_impl(
    const std::uint16_t* prev,
    const std::uint16_t* cost,
    std::uint16_t* curr,
    std::uint32_t* agg,
    std::size_t d_pad,
    std::uint16_t p1,
    std::uint16_t p2) noexcept {
    __m256i vmin = _mm256_set1_epi16(-1);
    for (std::size_t k = 0; k < d_pad; k += 16) {
        const __m256i vp = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(prev + k));
        vmin = _mm256_min_epu16(vmin, vp);
    }

    const __m128i lo = _mm256_castsi256_si128(vmin);
    const __m128i hi = _mm256_extracti128_si256(vmin, 1);
    __m128i m128 = _mm_min_epu16(lo, hi);
    m128 = _mm_min_epu16(m128, _mm_srli_si128(m128, 8));
    m128 = _mm_min_epu16(m128, _mm_srli_si128(m128, 4));
    m128 = _mm_min_epu16(m128, _mm_srli_si128(m128, 2));
    const std::uint16_t m_prev = static_cast<std::uint16_t>(_mm_extract_epi16(m128, 0));

    const __m256i vp1 = _mm256_set1_epi16(static_cast<std::int16_t>(p1));
    const __m256i vm_prev = _mm256_set1_epi16(static_cast<std::int16_t>(m_prev));
    const __m256i vp2_base = _mm256_adds_epu16(
        vm_prev, _mm256_set1_epi16(static_cast<std::int16_t>(p2)));

    for (std::size_t k = 0; k < d_pad; k += 16) {
        const __m256i v_cur = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(prev + k));
        const __m256i v_left = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(prev + k - 1));
        const __m256i v_right = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(prev + k + 1));

        __m256i m_step = _mm256_min_epu16(v_cur, vp2_base);
        m_step = _mm256_min_epu16(m_step, _mm256_adds_epu16(v_left, vp1));
        m_step = _mm256_min_epu16(m_step, _mm256_adds_epu16(v_right, vp1));

        const __m256i v_cost = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cost + k));
        const __m256i v_diff = _mm256_subs_epu16(m_step, vm_prev);
        const __m256i v_new = _mm256_adds_epu16(v_cost, v_diff);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(curr + k), v_new);

        const __m128i lo16 = _mm256_castsi256_si128(v_new);
        const __m128i hi16 = _mm256_extracti128_si256(v_new, 1);
        const __m256i lo32 = _mm256_cvtepu16_epi32(lo16);
        const __m256i hi32 = _mm256_cvtepu16_epi32(hi16);

        __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(agg + k));
        __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(agg + k + 8));
        a0 = _mm256_add_epi32(a0, lo32);
        a1 = _mm256_add_epi32(a1, hi32);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(agg + k), a0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(agg + k + 8), a1);
    }
}
// FORMAL_PIN_END:SGM_SIMD

inline void sgm_dp_init_u16_avx2_impl(
    const std::uint16_t* cost,
    std::uint16_t* curr,
    std::uint32_t* agg,
    std::size_t d_pad) noexcept {
    for (std::size_t k = 0; k < d_pad; k += 16) {
        const __m256i v_cost = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cost + k));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(curr + k), v_cost);

        const __m128i lo16 = _mm256_castsi256_si128(v_cost);
        const __m128i hi16 = _mm256_extracti128_si256(v_cost, 1);
        const __m256i lo32 = _mm256_cvtepu16_epi32(lo16);
        const __m256i hi32 = _mm256_cvtepu16_epi32(hi16);

        __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(agg + k));
        __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(agg + k + 8));
        a0 = _mm256_add_epi32(a0, lo32);
        a1 = _mm256_add_epi32(a1, hi32);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(agg + k), a0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(agg + k + 8), a1);
    }
}

} // namespace

void sgm_scanline_horiz_u16_avx2(
    const std::uint16_t* cost_row,
    std::uint32_t* agg_row,
    std::uint16_t* slot_a,
    std::uint16_t* slot_b,
    std::size_t width,
    std::size_t d_pad,
    bool forward_x,
    std::uint16_t p1,
    std::uint16_t p2) noexcept {
    if (width == 0 || d_pad == 0) return;

    std::uint16_t* prev = slot_a;
    std::uint16_t* curr = slot_b;

    if (forward_x) {
        sgm_dp_init_u16_avx2_impl(cost_row, prev, agg_row, d_pad);
        for (std::size_t x = 1; x < width; ++x) {
            sgm_dp_step_u16_avx2_impl(
                prev,
                cost_row + x * d_pad,
                curr,
                agg_row + x * d_pad,
                d_pad, p1, p2);
            std::swap(prev, curr);
        }
    } else {
        const std::size_t last = width - 1;
        sgm_dp_init_u16_avx2_impl(cost_row + last * d_pad, prev, agg_row + last * d_pad, d_pad);
        for (std::size_t x = last; x > 0; --x) {
            const std::size_t xi = x - 1;
            sgm_dp_step_u16_avx2_impl(
                prev,
                cost_row + xi * d_pad,
                curr,
                agg_row + xi * d_pad,
                d_pad, p1, p2);
            std::swap(prev, curr);
        }
    }
}

void sgm_scanline_vert_u16_avx2(
    const std::uint16_t* cost_row,
    std::uint32_t* agg_row,
    const std::uint16_t* prev_row_base,
    std::uint16_t* curr_row_base,
    std::size_t width,
    std::size_t d_pad,
    std::size_t slot_stride,
    int pred_dx,
    bool is_first_row,
    std::uint16_t p1,
    std::uint16_t p2) noexcept {
    if (width == 0 || d_pad == 0) return;

    if (is_first_row) {
        for (std::size_t x = 0; x < width; ++x) {
            sgm_dp_init_u16_avx2_impl(
                cost_row + x * d_pad,
                curr_row_base + x * slot_stride + 16,
                agg_row + x * d_pad,
                d_pad);
        }
        return;
    }

    for (std::size_t x = 0; x < width; ++x) {
        const std::ptrdiff_t src_x = static_cast<std::ptrdiff_t>(x) + static_cast<std::ptrdiff_t>(pred_dx);
        std::uint16_t* curr = curr_row_base + x * slot_stride + 16;
        const std::uint16_t* cost = cost_row + x * d_pad;
        std::uint32_t* agg = agg_row + x * d_pad;

        if (src_x < 0 || src_x >= static_cast<std::ptrdiff_t>(width)) {
            sgm_dp_init_u16_avx2_impl(cost, curr, agg, d_pad);
        } else {
            const std::uint16_t* prev = prev_row_base + static_cast<std::size_t>(src_x) * slot_stride + 16;
            sgm_dp_step_u16_avx2_impl(prev, cost, curr, agg, d_pad, p1, p2);
        }
    }
}

} // namespace slimcv::simd
