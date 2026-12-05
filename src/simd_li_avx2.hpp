#pragma once
#include "slimcv/li.hpp"
#include <cstddef>

namespace slimcv::detail {
using LiLogPairFn = void (*)(double a, double b, bool single, void* context, double& out_a, double& out_b);

LiResult li_run_with_log_pair(const LiImage& image, double tolerance, bool has_guess, double guess,
                              const LiMath* math, LiLogPairFn pair_fn);
LiDirectResult threshold_li_direct_with_log_pair(const void* source, std::size_t n, PixelType type,
                                                 const LiMath* math, LiLogPairFn pair_fn);
} // namespace slimcv::detail

#ifdef SLIMCV_AVX2
namespace slimcv::simd {
LiDirectResult li_direct_floating_avx2(const void* source, std::size_t n, bool single,
                                       const LiMath* math, detail::LiLogPairFn log_pair_fn);
double li_pairwise_sum(const void* input, std::size_t n, bool single);
} // namespace slimcv::simd
#endif
