#include "richardson_lucy_simd.hpp"

#include <immintrin.h>

namespace slimcv::simd {

void rl_multiply_spectrum(std::complex<float>* spectrum, const std::complex<float>* kernel,
                          std::size_t n, bool conjugate) {
    const auto sign = _mm256_set1_ps(-0.0f);
    const auto imaginary_sign = conjugate
        ? _mm256_setr_ps(0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f)
        : _mm256_setzero_ps();
    const auto max = _mm256_set1_ps(std::numeric_limits<float>::max());
    std::size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        auto* dst = reinterpret_cast<float*>(spectrum + i);
        const auto a = _mm256_loadu_ps(dst);
        const auto b = _mm256_xor_ps(_mm256_loadu_ps(reinterpret_cast<const float*>(kernel + i)), imaginary_sign);
        const auto swapped = _mm256_permute_ps(b, _MM_SHUFFLE(2, 3, 0, 1));
        const auto real = _mm256_mul_ps(_mm256_moveldup_ps(a), b);
        const auto imag = _mm256_mul_ps(_mm256_movehdup_ps(a), swapped);
        const auto value = _mm256_addsub_ps(real, imag);
        // A nonfinite product propagates through the add/subtract, so the
        // result check also catches lanes that need std::complex recovery.
        const auto finite = _mm256_cmp_ps(_mm256_andnot_ps(sign, value), max, _CMP_LE_OQ);
        if (_mm256_movemask_ps(finite) == 0xff)
            _mm256_storeu_ps(dst, value);
        else
            detail::rl_multiply_spectrum_scalar(spectrum + i, kernel + i, 4, conjugate);
    }
    detail::rl_multiply_spectrum_scalar(spectrum + i, kernel + i, n - i, conjugate);
}

void rl_multiply_spectrum(std::complex<double>* spectrum, const std::complex<double>* kernel,
                          std::size_t n, bool conjugate) {
    const auto sign = _mm256_set1_pd(-0.0);
    const auto imaginary_sign = conjugate ? _mm256_setr_pd(0.0, -0.0, 0.0, -0.0) : _mm256_setzero_pd();
    const auto max = _mm256_set1_pd(std::numeric_limits<double>::max());
    std::size_t i = 0;
    for (; i + 2 <= n; i += 2) {
        auto* dst = reinterpret_cast<double*>(spectrum + i);
        const auto a = _mm256_loadu_pd(dst);
        const auto b = _mm256_xor_pd(_mm256_loadu_pd(reinterpret_cast<const double*>(kernel + i)), imaginary_sign);
        const auto swapped = _mm256_permute_pd(b, 0x5);
        const auto real = _mm256_mul_pd(_mm256_permute_pd(a, 0x0), b);
        const auto imag = _mm256_mul_pd(_mm256_permute_pd(a, 0xf), swapped);
        const auto value = _mm256_addsub_pd(real, imag);
        const auto finite = _mm256_cmp_pd(_mm256_andnot_pd(sign, value), max, _CMP_LE_OQ);
        if (_mm256_movemask_pd(finite) == 0xf)
            _mm256_storeu_pd(dst, value);
        else
            detail::rl_multiply_spectrum_scalar(spectrum + i, kernel + i, 2, conjugate);
    }
    detail::rl_multiply_spectrum_scalar(spectrum + i, kernel + i, n - i, conjugate);
}

bool rl_ratio_row(const float* image, const float* conv, float* dst, std::size_t cols, double epsilon) {
    const auto offset = _mm256_set1_ps(static_cast<float>(1e-12));
    const auto minimum = _mm256_set1_ps(static_cast<float>(1e-8));
    const auto threshold = _mm256_set1_ps(static_cast<float>(epsilon));
    const auto relative = _mm256_set1_ps(16.0f * std::numeric_limits<float>::epsilon());
    std::size_t col = 0;
    for (; col + 8 <= cols; col += 8) {
        auto divisor = _mm256_add_ps(_mm256_loadu_ps(conv + col), offset);
        if (_mm256_movemask_ps(_mm256_cmp_ps(divisor, minimum, _CMP_GE_OQ)) != 0xff) return false;
        auto dividend = _mm256_loadu_ps(image + col);
        if (epsilon != 0) {
            const auto distance = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), _mm256_sub_ps(divisor, threshold));
            const auto margin = _mm256_mul_ps(relative, divisor);
            if (_mm256_movemask_ps(_mm256_cmp_ps(distance, margin, _CMP_GE_OQ)) != 0xff) return false;
            const auto masked = _mm256_cmp_ps(divisor, threshold, _CMP_LT_OQ);
            // Inactive lanes divide +0 by 1, matching the scalar skipped division.
            dividend = _mm256_andnot_ps(masked, dividend);
            divisor = _mm256_blendv_ps(divisor, _mm256_set1_ps(1.0f), masked);
        }
        _mm256_storeu_ps(dst + col, _mm256_div_ps(dividend, divisor));
    }
    return detail::rl_ratio_scalar(image + col, conv + col, dst + col, cols - col, epsilon);
}

bool rl_ratio_row(const double* image, const double* conv, double* dst, std::size_t cols, double epsilon) {
    const auto offset = _mm256_set1_pd(1e-12);
    const auto minimum = _mm256_set1_pd(1e-8);
    const auto threshold = _mm256_set1_pd(epsilon);
    const auto relative = _mm256_set1_pd(16.0 * std::numeric_limits<double>::epsilon());
    std::size_t col = 0;
    for (; col + 4 <= cols; col += 4) {
        auto divisor = _mm256_add_pd(_mm256_loadu_pd(conv + col), offset);
        if (_mm256_movemask_pd(_mm256_cmp_pd(divisor, minimum, _CMP_GE_OQ)) != 0xf) return false;
        auto dividend = _mm256_loadu_pd(image + col);
        if (epsilon != 0) {
            const auto distance = _mm256_andnot_pd(_mm256_set1_pd(-0.0), _mm256_sub_pd(divisor, threshold));
            const auto margin = _mm256_mul_pd(relative, divisor);
            if (_mm256_movemask_pd(_mm256_cmp_pd(distance, margin, _CMP_GE_OQ)) != 0xf) return false;
            const auto masked = _mm256_cmp_pd(divisor, threshold, _CMP_LT_OQ);
            dividend = _mm256_andnot_pd(masked, dividend);
            divisor = _mm256_blendv_pd(divisor, _mm256_set1_pd(1.0), masked);
        }
        _mm256_storeu_pd(dst + col, _mm256_div_pd(dividend, divisor));
    }
    return detail::rl_ratio_scalar(image + col, conv + col, dst + col, cols - col, epsilon);
}

void rl_update_row(float* out, const float* corr, float* next_real, std::size_t cols) {
    std::size_t col = 0;
    for (; col + 8 <= cols; col += 8) {
        const auto updated = _mm256_mul_ps(_mm256_loadu_ps(out + col), _mm256_loadu_ps(corr + col));
        _mm256_storeu_ps(out + col, updated);
        if (next_real) _mm256_storeu_ps(next_real + col, updated);
    }
    detail::rl_update_scalar(out + col, corr + col, next_real ? next_real + col : nullptr, cols - col);
}

void rl_update_row(double* out, const double* corr, double* next_real, std::size_t cols) {
    std::size_t col = 0;
    for (; col + 4 <= cols; col += 4) {
        const auto updated = _mm256_mul_pd(_mm256_loadu_pd(out + col), _mm256_loadu_pd(corr + col));
        _mm256_storeu_pd(out + col, updated);
        if (next_real) _mm256_storeu_pd(next_real + col, updated);
    }
    detail::rl_update_scalar(out + col, corr + col, next_real ? next_real + col : nullptr, cols - col);
}

} // namespace slimcv::simd
