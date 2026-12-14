#pragma once

#include "slimcv/gaussian_nd.hpp"
#include <cstddef>
#include <span>

namespace slimcv::detail {

// Three checked nonempty spatial dimensions. Zero means the caller should
// schedule its usual ND path instead.
int gaussian_volume_workers(const std::size_t* dims, std::size_t radius,
                            std::size_t pixel_bytes, int requested) noexcept;

// Disjoint, naturally aligned buffers; validated odd symmetric kernel.
// False leaves the output untouched.
template<class T>
bool gaussian_volume_into(const T* input, T* output, const std::size_t* dims,
                          const double* weights, std::size_t wlen,
                          GaussianBorder border, double cval, int workers);

// Checked nonempty rank 3/4, disjoint full-size buffers and a validated
// odd kernel (radius >= 1) on every axis, nearest or reflect padding.
template<class T>
void gaussian_uniform_workspace(const T* input, T* output, T* workspace,
                                std::span<const std::size_t> shape, const double* weights,
                                std::size_t wlen, GaussianBorder border, int workers);

} // namespace slimcv::detail
