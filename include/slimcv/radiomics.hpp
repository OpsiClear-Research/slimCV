#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace slimcv {

struct GlrlmResult {
    std::vector<double> matrix;   // row-major (levels, max_run_length)
    std::size_t levels = 0;
    std::size_t max_run_length = 0;
    double sre = 0.0;
    double lre = 0.0;
    double gln = 0.0;
    double rln = 0.0;
    double rp = 0.0;
};

struct GlszmResult {
    std::vector<double> matrix;   // row-major (levels, max_zone_size)
    std::size_t levels = 0;
    std::size_t max_zone_size = 0;
    double sze = 0.0;
    double lze = 0.0;
    double gln = 0.0;
    double zsn = 0.0;
    double zp = 0.0;
};

struct NgtdmResult {
    std::vector<double> s;        // length levels
    std::vector<double> p;        // length levels
    std::size_t levels = 0;
    double coarseness = 0.0;
    double contrast = 0.0;
    double busyness = 0.0;
    double complexity = 0.0;
    double strength = 0.0;
};

// All functions support 2D (shape length 2) and 3D (shape length 3) contiguous row-major images.
// mask may be nullptr (all voxels in ROI) or a non-null array of the same shape where nonzero
// bytes denote ROI membership.
GlrlmResult radiomics_glrlm(
    const double* image,
    std::span<const std::size_t> shape,
    const std::uint8_t* mask = nullptr,
    std::size_t levels = 32,
    std::span<const std::size_t> distances = {});

GlszmResult radiomics_glszm(
    const double* image,
    std::span<const std::size_t> shape,
    const std::uint8_t* mask = nullptr,
    std::size_t levels = 32);

NgtdmResult radiomics_ngtdm(
    const double* image,
    std::span<const std::size_t> shape,
    const std::uint8_t* mask = nullptr,
    std::size_t levels = 32,
    std::size_t distance = 1);

}  // namespace slimcv
