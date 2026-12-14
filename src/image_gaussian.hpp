#pragma once
#include "slimcv/image.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace slimcv::detail {

inline constexpr std::size_t gaussian_local_radius = 16;

inline constexpr bool gaussian_band_shape(std::size_t rows, std::size_t width, std::size_t radius) {
    return radius && radius <= gaussian_local_radius && width >= 64 && rows >= 2*radius;
}

inline std::size_t gaussian_boundary(std::ptrdiff_t x, std::size_t n, Border border) {
    const auto size = static_cast<std::ptrdiff_t>(n);
    if (border == Border::nearest) return static_cast<std::size_t>(std::clamp(x,std::ptrdiff_t{0},size-1));
    const auto period = 2*size;
    x %= period;
    if (x < 0) x += period;
    return static_cast<std::size_t>(x < size ? x : period-1-x);
}

inline std::size_t image_gaussian_radius(double sigma, Border border, double truncate) {
    if (border != Border::nearest && border != Border::reflect) throw std::invalid_argument("unsupported border mode");
    if (!std::isfinite(sigma) || sigma < 0 || !std::isfinite(truncate) || truncate < 0)
        throw std::invalid_argument("sigma and truncate must be finite and nonnegative");
    const double radius = sigma <= 1e-15 ? 0 : std::floor(sigma*truncate+0.5);
    if (!std::isfinite(radius) || radius > 100000)
        throw std::invalid_argument("Gaussian radius exceeds the supported limit (100000)");
    return static_cast<std::size_t>(radius);
}

// Accumulate outwards from the center and normalize in the same order on all
// backends. The device only needs the nonnegative offsets, starting at zero.
template<bool Half = false>
inline void gaussian_kernel(double* kernel, std::size_t radius, double sigma) {
    const auto center = Half ? 0 : radius;
    kernel[center] = 1.0;
    double half_sum = 0;
    for (std::size_t k = 1; k <= radius; ++k) {
        const double x = double(k)/sigma;
        const double v = std::exp(-0.5*x*x);
        kernel[center+k] = v;
        half_sum += v;
    }
    const double sum = 1.0+2.0*half_sum;
    kernel[center] /= sum;
    for (std::size_t k = 1; k <= radius; ++k) {
        const double v = kernel[center+k]/sum;
        if constexpr (!Half) kernel[center-k] = v;
        kernel[center+k] = v;
    }
}

inline void gaussian_half_kernel(double* kernel, std::size_t radius, double sigma) {
    gaussian_kernel<true>(kernel,radius,sigma);
}

} // namespace slimcv::detail
