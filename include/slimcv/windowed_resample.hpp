#pragma once
#include "convert.hpp"
#include <cstddef>

namespace slimcv {

enum class ResampleKernel { nearest, box, bilinear, hamming, bicubic, lanczos };

struct WindowedResampleOptions {
    ResampleKernel kernel = ResampleKernel::bicubic;
    // Source pixel coordinates [crop_x0, crop_x1) x [crop_y0, crop_y1).
    // A pair of zeros selects the full axis. Other pairs must be increasing and in bounds.
    double crop_x0 = 0.0, crop_y0 = 0.0, crop_x1 = 0.0, crop_y1 = 0.0;
    // Values > 1 enable integer box pre-shrinking before filtered resampling.
    double reducing_gap = 0.0;
    // Filter color weighted by alpha for LA and RGBA, then divide by the filtered alpha.
    bool premultiply_alpha = true;
};

// Contiguous, properly aligned, disjoint row-major interleaved buffers.
// Supports uint8 (normally 22-bit fixed-point weights without alpha association), float32,
// and float64 for 1 through 4 channels. Uses the process-wide worker budget.
void windowed_resample_into(const void* src, void* dst, PixelType type,
                            std::size_t src_h, std::size_t src_w,
                            std::size_t dst_h, std::size_t dst_w,
                            std::size_t channels,
                            const WindowedResampleOptions& options = {});

}  // namespace slimcv
