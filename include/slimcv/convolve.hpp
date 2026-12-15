#pragma once

#include <cstddef>
#include <span>

namespace slimcv {

enum class ConvolveMode {
    full,
    same,
    valid,
};

enum class ConvolveBorder {
    constant,
    nearest,
    reflect,
    mirror,
    wrap,
};

/// N-D linear convolution via FFT (`full`, `same`, or `valid` output shape).
void fftconvolve_into(const float* in1, std::span<const std::size_t> shape1,
                      const float* in2, std::span<const std::size_t> shape2,
                      float* dst, ConvolveMode mode = ConvolveMode::full);
void fftconvolve_into(const double* in1, std::span<const std::size_t> shape1,
                      const double* in2, std::span<const std::size_t> shape2,
                      double* dst, ConvolveMode mode = ConvolveMode::full);

/// N-D overlap-add tiled FFT convolution (`O(N log K)` when kernel is smaller than input).
void oaconvolve_into(const float* in1, std::span<const std::size_t> shape1,
                     const float* in2, std::span<const std::size_t> shape2,
                     float* dst, ConvolveMode mode = ConvolveMode::full);
void oaconvolve_into(const double* in1, std::span<const std::size_t> shape1,
                     const double* in2, std::span<const std::size_t> shape2,
                     double* dst, ConvolveMode mode = ConvolveMode::full);

/// General N-D convolution / correlation matching `scipy.ndimage` border & origin semantics.
void convolve_into(const float* input, std::span<const std::size_t> shape,
                   const float* kernel, std::span<const std::size_t> kshape,
                   float* dst, ConvolveBorder border = ConvolveBorder::reflect,
                   float cval = 0.0f);
void convolve_into(const double* input, std::span<const std::size_t> shape,
                   const double* kernel, std::span<const std::size_t> kshape,
                   double* dst, ConvolveBorder border = ConvolveBorder::reflect,
                   double cval = 0.0);

void correlate_into(const float* input, std::span<const std::size_t> shape,
                    const float* kernel, std::span<const std::size_t> kshape,
                    float* dst, ConvolveBorder border = ConvolveBorder::reflect,
                    float cval = 0.0f);
void correlate_into(const double* input, std::span<const std::size_t> shape,
                    const double* kernel, std::span<const std::size_t> kshape,
                    double* dst, ConvolveBorder border = ConvolveBorder::reflect,
                    double cval = 0.0);

}  // namespace slimcv
