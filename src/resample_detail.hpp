#pragma once
#include "spline_detail.hpp"
#include <cstdint>
#include <span>

namespace slimcv::detail {
struct ZoomPoint {
    std::array<std::ptrdiff_t,6> offsets{};
    std::array<double,6> weights{};
};
// Per-invocation sampler view. Only the underlying geometry can be shared.
struct ZoomPlan {
    std::span<const std::vector<ZoomPoint>> axes;
    std::span<const std::size_t> output_strides;
    std::span<const std::uint8_t> footprint;
    std::size_t count,corners;
    int order;
    double cval;
};
struct ZoomOptions {
    int order=1;
    GaussianBorder border=GaussianBorder::mirror;
    double cval=0;
    bool legacy_reflect=false;
    bool identity_copy=false;
    bool allow_simd=true;
};
// Private float64 grid-mode zoom foundation. It includes spline coefficient
// preparation and nearest/grid-constant prepadding. Input/output are disjoint
// contiguous buffers (identical buffers allowed only for identity_copy).
// Public resize/rescale conversion, AA and clipping are separate stages.
void zoom_into(const double* input,double* output,
               const std::vector<std::size_t>& input_shape,
               const std::vector<std::size_t>& output_shape,const ZoomOptions&);
// Native-endian aligned contiguous storage; source/output have the same type.
// Float32/64 support orders 0..5; integer/bool storage supports nearest only.
// A public resize wrapper converts integers to floating before higher orders.
void zoom_typed_into(const void* input,void* output,PixelType,
                     const std::vector<std::size_t>& input_shape,
                     const std::vector<std::size_t>& output_shape,const ZoomOptions&);
}
#ifdef SLIMCV_AVX2
namespace slimcv::simd {
std::size_t zoom_sample(const double*,double*,const detail::ZoomPlan&,
                        std::size_t begin,std::size_t end);
std::size_t zoom_sample_typed(const void*,void*,const detail::ZoomPlan&,
                             std::size_t begin,std::size_t end,PixelType source,PixelType target);
std::size_t profile_coordinate_row(double start,double delta,double step,
                                   std::size_t width,double* output);
std::size_t profile_coordinate_single(const double* centers,double radius,
                                      std::size_t count,double* output);
}
#endif

#include "slimcv/profile_line.hpp"
