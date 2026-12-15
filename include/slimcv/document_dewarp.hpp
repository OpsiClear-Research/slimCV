#pragma once

#include "slimcv/convert.hpp"
#include "slimcv/gaussian_nd.hpp"
#include "slimcv/remap.hpp"

#include <array>
#include <cstddef>
#include <optional>
#include <span>
#include <vector>

namespace slimcv {

// Coordinate & orientation conventions for SlimCV document geometry:
// - All 2D points are (x, y) = (column, row) in pixel coordinates with (0, 0)
//   at the top-left pixel center.
// - Document quads are ordered [TL, TR, BR, BL] (top-left, top-right,
//   bottom-right, bottom-left) in (x, y) coordinates.
// - Skew angle (degrees): positive angle indicates clockwise skew in image
//   (x right, y down) coordinates, i.e. horizontal lines slope downward to
//   the right with dy/dx = +tan(angle). deskew_document rotates image content
//   by -angle to restore horizontal alignment.

struct DocumentSkewOptions {
    double max_angle = 45.0;
    double coarse_step = 1.0;
    double fine_step = 0.1;
};

struct DocumentDeskewOptions {
    std::optional<double> angle = std::nullopt;
    double max_angle = 45.0;
    GaussianBorder border = GaussianBorder::constant;
    double cval = 255.0;
};

struct DocumentQuadWarpOptions {
    std::size_t out_height = 0; // 0 = auto-compute from quad edge lengths
    std::size_t out_width = 0;  // 0 = auto-compute from quad edge lengths
    RemapOrder order = RemapOrder::linear;
    GaussianBorder border = GaussianBorder::constant;
    double cval = 0.0;
};

struct DocumentDewarpOptions {
    std::size_t num_cols = 16;
    std::size_t num_rows = 16;
    double cval = 255.0;
};

// A baseline curve is a sequence of (x, y) coordinates.
using DocumentBaseline = std::vector<std::array<double, 2>>;

// Estimates dominant skew angle in degrees within [-max_angle, +max_angle]
// via coarse-to-fine horizontal projection-profile variance maximization.
double estimate_skew_angle(
    const void* image,
    PixelType type,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    const DocumentSkewOptions& opts = {});

// Deskews an image by rotating content by -angle (or -estimate_skew_angle when
// opts.angle is nullopt), preserving dtype and channel count via remap_2d_into.
bool deskew_document_into(
    const void* image,
    void* output,
    PixelType type,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    const DocumentDeskewOptions& opts = {});

// Detects the largest convex quadrilateral document boundary in (x, y)
// coordinates ordered [TL, TR, BR, BL].
std::array<std::array<double, 2>, 4> detect_document_quad(
    const void* image,
    PixelType type,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double min_area_ratio = 0.1);

// Computes output (out_h, out_w) from quad [TL, TR, BR, BL] using maximum
// opposite edge lengths.
std::array<std::size_t, 2> compute_quad_output_shape(
    const std::array<std::array<double, 2>, 4>& quad);

// Perspective-rectifies `quad` ([TL, TR, BR, BL] in (x, y) coords) into
// `output` of size (dst_height, dst_width, channels) via 4-point normalized
// DLT homography and slimcv::remap_2d_into.
bool warp_document_quad_into(
    const void* image,
    void* output,
    PixelType type,
    std::size_t src_height,
    std::size_t src_width,
    std::size_t channels,
    const std::array<std::array<double, 2>, 4>& quad,
    std::size_t dst_height,
    std::size_t dst_width,
    const DocumentQuadWarpOptions& opts = {});

// Dewarps a curved page image using explicit baselines (each a vector of
// (x, y) coordinates) or auto-detected horizontal morphological text-line
// baselines when `baselines` is empty.
bool dewarp_page_into(
    const void* image,
    void* output,
    PixelType type,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    std::span<const DocumentBaseline> baselines,
    const DocumentDewarpOptions& opts = {});

} // namespace slimcv
