#pragma once
#include "slimcv/pixel_ops.hpp"

namespace slimcv::detail {

#ifdef SLIMCV_AVX2
// Each kernel returns the number of elements written, leaving any tail to the caller.
std::size_t channel_op_u8_avx2(const std::uint8_t* a, const std::uint8_t* b,
                               std::uint8_t* out, std::size_t count, ChannelOp op);
std::size_t blend_f32_avx2(const float* a, const float* b, float* out,
                           std::size_t count, float weight_a, float weight_b, bool interpolate);
std::size_t blend_f64_avx2(const double* a, const double* b, double* out,
                           std::size_t count, double weight_a, double weight_b, bool interpolate);
#endif

}  // namespace slimcv::detail
