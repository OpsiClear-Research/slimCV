#pragma once

#include <cstddef>
#include <cstdint>

namespace slimcv::detail {

inline constexpr double farid_smooth[] = {
    .0376593171958126, .249153396177344, .426374573253687, .249153396177344, .0376593171958126
};

} // namespace slimcv::detail

namespace slimcv::simd {

// Strip kernels return the number of columns processed in complete vectors.
// Horizontal inputs start at the left halo. A null vertical source is constant.
std::size_t farid_2d_hsmooth_u8(const std::uint8_t* src, double* dst, std::size_t cols);
std::size_t farid_2d_hsmooth_f32(const float* src, double* dst, std::size_t cols);
std::size_t farid_2d_hsmooth_f64(const double* src, double* dst, std::size_t cols);

std::size_t farid_2d_vsmooth(const std::uint8_t* const* rows, double* dst, std::size_t cols, double cval);
std::size_t farid_2d_vsmooth(const float* const* rows, double* dst, std::size_t cols, double cval);
std::size_t farid_2d_vsmooth(const double* const* rows, double* dst, std::size_t cols, double cval);

std::size_t farid_2d_hedge(const double* src, float* dst, std::size_t cols,
                         const double* weights, bool directional, bool square);
std::size_t farid_2d_hedge(const double* src, double* dst, std::size_t cols,
                         const double* weights, bool directional, bool square);
std::size_t farid_2d_vedge(const double* const* rows, float* dst, std::size_t cols,
                         const double* weights, bool directional, bool square);
std::size_t farid_2d_vedge(const double* const* rows, double* dst, std::size_t cols,
                         const double* weights, bool directional, bool square);

} // namespace slimcv::simd
