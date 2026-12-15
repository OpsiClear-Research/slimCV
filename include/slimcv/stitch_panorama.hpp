#pragma once

#include "slimcv/convert.hpp"
#include "slimcv/remap.hpp"

#include <cstddef>
#include <span>
#include <string>
#include <vector>

namespace slimcv {

enum class PanoramaProjection {
    cylindrical = 0,
    spherical = 1,
    planar = 2,
};

enum class PanoramaSeamMethod {
    graphcut = 0,
    voronoi = 1,
};

PanoramaProjection parse_panorama_projection(const std::string& name);
PanoramaSeamMethod parse_panorama_seam_method(const std::string& name);

// Warps a 2D (C=1) or 3D HWC image onto a cylindrical surface of radius `focal_length`
// centered at (cx, cy) using `slimcv::remap_2d_into`.
bool cylindrical_warp_into(
    const void* src,
    void* dst,
    PixelType pixel_type,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double focal_length,
    double cx,
    double cy,
    const RemapOptions& remap_opts = {});

// Warps a 2D (C=1) or 3D HWC image onto a spherical (equirectangular) surface of
// radius `focal_length` centered at (cx, cy) using `slimcv::remap_2d_into`.
bool spherical_warp_into(
    const void* src,
    void* dst,
    PixelType pixel_type,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double focal_length,
    double cx,
    double cy,
    const RemapOptions& remap_opts = {});

struct StitchPanoramaOptions {
    double focal_length = 0.0; // <= 0 selects max(H, W)
    PanoramaProjection projection = PanoramaProjection::cylindrical;
    int blend_levels = 5;
    bool gain_comp = true;
    PanoramaSeamMethod seam_method = PanoramaSeamMethod::graphcut;
};

struct StitchImageView {
    const double* data = nullptr; // row-major (height, width, channels)
    std::size_t height = 0;
    std::size_t width = 0;
    std::size_t channels = 0;
};

struct StitchPanoramaResult {
    std::vector<double> image; // row-major (height, width, channels)
    std::size_t height = 0;
    std::size_t width = 0;
    std::size_t channels = 0;
    bool success = false;
};

// End-to-end panorama stitching: AKAZE + USAC homography + ECC refinement,
// rotation-only bundle adjustment, least-squares gain compensation,
// Boykov-Kolmogorov graph-cut seams, and Burt-Adelson multi-band blending.
StitchPanoramaResult stitch_panorama(
    std::span<const StitchImageView> images,
    const StitchPanoramaOptions& opts = {});

}  // namespace slimcv
