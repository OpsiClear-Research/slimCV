#pragma once

#include "slimcv/convert.hpp"
#include "slimcv/gaussian_nd.hpp"

#include <cstddef>
#include <span>

namespace slimcv {

enum class RemapOrder {
    nearest = 0,
    linear = 1,
    quadratic = 2,
    cubic = 3,
    quartic = 4,
    quintic = 5,
    lanczos = 6
};

struct RemapOptions {
    RemapOrder order = RemapOrder::linear;
    GaussianBorder border = GaussianBorder::constant;
    double cval = 0.0;
    bool prefilter = true;
};

// N-D coordinate remapping matching scipy.ndimage.map_coordinates semantics.
// coords has shape [D, out_elems] in C-order where D = in_shape.size() and
// out_elems = product(out_shape). output holds out_elems elements of output_type.
// Supports arbitrary rank D >= 1, spline orders 0..5 (plus Lanczos-3), and
// all GaussianBorder modes. Returns false on invalid arguments or overflow.
bool remap_into(const void* input, const double* coords, void* output,
                PixelType source_type, PixelType output_type,
                std::span<const std::size_t> in_shape,
                std::span<const std::size_t> out_shape,
                const RemapOptions& options = {});

// 2D HWC image remapping (OpenCV cv::remap-style) with float32/float64 maps.
// input has shape [src_h, src_w, channels], map_y/map_x have shape [dst_h, dst_w],
// and output has shape [dst_h, dst_w, channels].
// When order == RemapOrder::cubic, prefilter == true selects B-spline cubic
// interpolation and prefilter == false selects Catmull-Rom cubic interpolation.
// Returns false on invalid arguments or overflow.
bool remap_2d_into(const void* input, const void* map_y, const void* map_x, void* output,
                   PixelType source_type, PixelType map_type, PixelType output_type,
                   std::size_t src_h, std::size_t src_w, std::size_t channels,
                   std::size_t dst_h, std::size_t dst_w,
                   const RemapOptions& options = {});

} // namespace slimcv
