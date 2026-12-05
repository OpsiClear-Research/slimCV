#pragma once

#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>

namespace slimcv::detail {

template<class T>
void rl_multiply_spectrum_scalar(std::complex<T>* spectrum, const std::complex<T>* kernel,
                                 std::size_t n, bool conjugate) {
    if (conjugate) {
        for (std::size_t i = 0; i < n; ++i) spectrum[i] *= std::conj(kernel[i]);
    } else {
        for (std::size_t i = 0; i < n; ++i) spectrum[i] *= kernel[i];
    }
}

template<class T>
bool rl_ratio_scalar(const T* image, const T* conv, T* dst, std::size_t cols, double epsilon) {
    for (std::size_t col = 0; col < cols; ++col) {
        const T divisor = conv[col] + static_cast<T>(1e-12);
        if (!(divisor >= static_cast<T>(1e-8) && (epsilon == 0 ||
              std::abs(divisor - static_cast<T>(epsilon)) >=
              T(16) * std::numeric_limits<T>::epsilon() * divisor))) return false;
        dst[col] = divisor < static_cast<T>(epsilon) ? T(0) : image[col] / divisor;
    }
    return true;
}

template<class T>
void rl_update_scalar(T* out, const T* corr, T* next_real, std::size_t cols) {
    for (std::size_t col = 0; col < cols; ++col) {
        const T updated = out[col] * corr[col];
        out[col] = updated;
        if (next_real) next_real[col] = updated;
    }
}

} // namespace slimcv::detail

namespace slimcv::simd {

void rl_multiply_spectrum(std::complex<float>* spectrum, const std::complex<float>* kernel,
                          std::size_t n, bool conjugate);
void rl_multiply_spectrum(std::complex<double>* spectrum, const std::complex<double>* kernel,
                          std::size_t n, bool conjugate);

// The conversion to T can round epsilon to zero; the safety branch uses double.
bool rl_ratio_row(const float* image, const float* conv, float* dst, std::size_t cols, double epsilon);
bool rl_ratio_row(const double* image, const double* conv, double* dst, std::size_t cols, double epsilon);

void rl_update_row(float* out, const float* corr, float* next_real, std::size_t cols);
void rl_update_row(double* out, const double* corr, double* next_real, std::size_t cols);

} // namespace slimcv::simd
