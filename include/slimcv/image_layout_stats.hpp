#pragma once

#include "convert.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace slimcv {

// EXIF orientation tags 1..8 (complete dihedral group D4).
enum class DihedralOp : std::uint8_t {
    identity = 1,
    flip_h = 2,
    rotate_180 = 3,
    flip_v = 4,
    transpose = 5,
    rotate_90_cw = 6,
    transverse = 7,
    rotate_270_cw = 8
};

// Output shape (height, width) is swapped for operations 5..8.
// Contiguous row-major buffers; src and dst must be disjoint.
void orient_2d_into(const void* src, void* dst, std::size_t height, std::size_t width,
                    std::size_t pixel_bytes, DihedralOp op);

// Constant-border padding. Output shape is (height + top + bottom, width + left + right).
// src and dst must be disjoint. fill_pixel has pixel_bytes bytes.
void pad_constant_into(const void* src, void* dst, std::size_t height, std::size_t width,
                       std::size_t pixel_bytes, std::size_t top, std::size_t bottom,
                       std::size_t left, std::size_t right, const void* fill_pixel);

struct BandStats {
    std::uint64_t count = 0;
    double min_val = 0.0;
    double max_val = 0.0;
    double sum = 0.0;
    double sum2 = 0.0;
    double mean_val = 0.0;
    double m2 = 0.0;
    double rms_val = 0.0;
    double stddev_val = 0.0;

    double mean() const noexcept { return count ? mean_val : 0.0; }
    double rms() const noexcept { return count ? rms_val : 0.0; }
    double var() const noexcept {
        if (!count) return 0.0;
        if (std::isnan(m2)) return m2;
        if (std::isinf(m2) || (m2 < (std::numeric_limits<double>::min)() && stddev_val > 0.0))
            return stddev_val * stddev_val;
        const double v = m2 / double(count);
        return v > 0.0 ? v : 0.0;
    }
    double stddev() const noexcept {
        if (!count) return 0.0;
        return std::isnan(m2) ? m2 : stddev_val;
    }
};

// Per-channel statistics. A null mask selects all pixels.
// A nonzero mask byte selects its entire pixel. Selected NaNs propagate to all band statistics except count.
// Supports uint8, uint16, int32, float32, float64 and channels >= 1.
void band_stats(const void* img, const std::uint8_t* mask, PixelType type, std::size_t pixels,
                std::size_t channels, BandStats* out_per_channel);

struct BBox2D {
    std::size_t x0 = 0, y0 = 0, x1 = 0, y1 = 0; // half-open [x0, x1) x [y0, y1)
    bool empty = true;
};

// Tight bounding box of pixels with any nonzero channel (including NaNs).
// Supports uint8, uint16, int32, float32, float64 and channels >= 1.
BBox2D nonzero_bbox(const void* img, PixelType type, std::size_t height, std::size_t width,
                    std::size_t channels);

} // namespace slimcv
