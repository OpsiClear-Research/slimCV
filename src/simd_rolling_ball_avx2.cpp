#include <slimcv/rolling_ball.hpp>

#include <immintrin.h>
#include <cstddef>
#include <cstring>
#include <limits>

namespace slimcv::simd {

std::size_t rolling_ball_scan_row_f32(
    const float* padded,
    const float* difference,
    std::size_t base,
    std::size_t width,
    const detail::RollingBallActiveRow* active_rows,
    std::size_t active_count,
    bool safe,
    unsigned char* out) {
    const __m256 v_inf = _mm256_set1_ps(std::numeric_limits<float>::infinity());
    std::size_t col = 0;
    for (; col + 8 <= width; col += 8) {
        const std::size_t col_base = base + col;
        __m256 minimum = v_inf;
        if (!safe) {
            for (std::size_t r = 0; r < active_count; ++r) {
                const auto& ar = active_rows[r];
                const float* p_row = padded + col_base + ar.row_off;
                const float* d_row = difference + ar.kernel_off;
                for (std::size_t j = ar.j_first; j < ar.j_last; ++j) {
                    const __m256 p = _mm256_loadu_ps(p_row + j);
                    const __m256 d = _mm256_set1_ps(d_row[j]);
                    const __m256 v = _mm256_add_ps(p, d);
                    minimum = _mm256_min_ps(v, minimum);
                }
            }
        } else {
            __m256 active_mask = _mm256_cmp_ps(minimum, minimum, _CMP_ORD_Q);
            for (std::size_t r = 0; r < active_count; ++r) {
                const auto& ar = active_rows[r];
                const float* p_row = padded + col_base + ar.row_off;
                const float* d_row = difference + ar.kernel_off;
                __m256 row_min = minimum;
                for (std::size_t j = ar.j_first; j < ar.j_last; ++j) {
                    const __m256 p = _mm256_loadu_ps(p_row + j);
                    const __m256 d = _mm256_set1_ps(d_row[j]);
                    const __m256 v = _mm256_add_ps(p, d);
                    const __m256 gt = _mm256_cmp_ps(row_min, v, _CMP_GT_OQ);
                    const __m256 isnan = _mm256_cmp_ps(v, v, _CMP_UNORD_Q);
                    row_min = _mm256_blendv_ps(row_min, v, _mm256_or_ps(gt, isnan));
                }
                minimum = _mm256_blendv_ps(minimum, row_min, active_mask);
                active_mask = _mm256_cmp_ps(minimum, minimum, _CMP_ORD_Q);
                if (_mm256_movemask_ps(active_mask) == 0) {
                    break;
                }
            }
        }
        alignas(32) float buf[8];
        _mm256_store_ps(buf, minimum);
        std::memcpy(out + col * sizeof(float), buf, sizeof(buf));
    }
    return col;
}

std::size_t rolling_ball_scan_row_f64(
    const double* padded,
    const double* difference,
    std::size_t base,
    std::size_t width,
    const detail::RollingBallActiveRow* active_rows,
    std::size_t active_count,
    bool safe,
    unsigned char* out) {
    const __m256d v_inf = _mm256_set1_pd(std::numeric_limits<double>::infinity());
    std::size_t col = 0;
    for (; col + 4 <= width; col += 4) {
        const std::size_t col_base = base + col;
        __m256d minimum = v_inf;
        if (!safe) {
            for (std::size_t r = 0; r < active_count; ++r) {
                const auto& ar = active_rows[r];
                const double* p_row = padded + col_base + ar.row_off;
                const double* d_row = difference + ar.kernel_off;
                for (std::size_t j = ar.j_first; j < ar.j_last; ++j) {
                    const __m256d p = _mm256_loadu_pd(p_row + j);
                    const __m256d d = _mm256_set1_pd(d_row[j]);
                    const __m256d v = _mm256_add_pd(p, d);
                    minimum = _mm256_min_pd(v, minimum);
                }
            }
        } else {
            __m256d active_mask = _mm256_cmp_pd(minimum, minimum, _CMP_ORD_Q);
            for (std::size_t r = 0; r < active_count; ++r) {
                const auto& ar = active_rows[r];
                const double* p_row = padded + col_base + ar.row_off;
                const double* d_row = difference + ar.kernel_off;
                __m256d row_min = minimum;
                for (std::size_t j = ar.j_first; j < ar.j_last; ++j) {
                    const __m256d p = _mm256_loadu_pd(p_row + j);
                    const __m256d d = _mm256_set1_pd(d_row[j]);
                    const __m256d v = _mm256_add_pd(p, d);
                    const __m256d gt = _mm256_cmp_pd(row_min, v, _CMP_GT_OQ);
                    const __m256d isnan = _mm256_cmp_pd(v, v, _CMP_UNORD_Q);
                    row_min = _mm256_blendv_pd(row_min, v, _mm256_or_pd(gt, isnan));
                }
                minimum = _mm256_blendv_pd(minimum, row_min, active_mask);
                active_mask = _mm256_cmp_pd(minimum, minimum, _CMP_ORD_Q);
                if (_mm256_movemask_pd(active_mask) == 0) {
                    break;
                }
            }
        }
        alignas(32) double buf[4];
        _mm256_store_pd(buf, minimum);
        std::memcpy(out + col * sizeof(double), buf, sizeof(buf));
    }
    return col;
}

} // namespace slimcv::simd
