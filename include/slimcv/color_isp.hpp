#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace slimcv {

enum class BayerPattern {
    rggb,
    bggr,
    grbg,
    gbrg
};

enum class DemosaicMethod {
    malvar,
    ahd,
    rcd
};

enum class WhiteBalanceMethod {
    gray_world,
    shades_of_gray
};

// 1. Bayer CFA Demosaicing: (height, width) -> (height, width, 3) RGB.
// Supports Malvar-He-Cutler 5x5 gradient-corrected linear interpolation and
// Hirakawa-Parks Adaptive Homogeneity-Directed (AHD) demosaicing.
bool demosaic_bayer_into(
    const std::uint8_t* bayer,
    std::uint8_t* rgb,
    std::size_t height,
    std::size_t width,
    BayerPattern pattern = BayerPattern::rggb,
    DemosaicMethod method = DemosaicMethod::malvar);

bool demosaic_bayer_into(
    const std::uint16_t* bayer,
    std::uint16_t* rgb,
    std::size_t height,
    std::size_t width,
    BayerPattern pattern = BayerPattern::rggb,
    DemosaicMethod method = DemosaicMethod::malvar);

bool demosaic_bayer_into(
    const float* bayer,
    float* rgb,
    std::size_t height,
    std::size_t width,
    BayerPattern pattern = BayerPattern::rggb,
    DemosaicMethod method = DemosaicMethod::malvar);

bool demosaic_bayer_into(
    const double* bayer,
    double* rgb,
    std::size_t height,
    std::size_t width,
    BayerPattern pattern = BayerPattern::rggb,
    DemosaicMethod method = DemosaicMethod::malvar);

// 2-5. Bjorn Ottosson OKLab / OKLCh over contiguous (count, 3) triples.
// Exact unclipped roundtrip via sign-symmetric extended sRGB transfer.
bool rgb2oklab_into(const float* rgb, float* oklab, std::size_t count);
bool rgb2oklab_into(const double* rgb, double* oklab, std::size_t count);

bool oklab2rgb_into(const float* oklab, float* rgb, std::size_t count);
bool oklab2rgb_into(const double* oklab, double* rgb, std::size_t count);

bool rgb2oklch_into(const float* rgb, float* oklch, std::size_t count);
bool rgb2oklch_into(const double* rgb, double* oklch, std::size_t count);

bool oklch2rgb_into(const float* oklch, float* rgb, std::size_t count);
bool oklch2rgb_into(const double* oklch, double* rgb, std::size_t count);

// 6-7. Dolby ICtCp (BT.2100-2 + SMPTE ST 2084 PQ OETF/EOTF) over (count, 3) triples.
bool rgb2ictcp_into(const float* rgb, float* ictcp, std::size_t count, double peak_nits = 10000.0);
bool rgb2ictcp_into(const double* rgb, double* ictcp, std::size_t count, double peak_nits = 10000.0);

bool ictcp2rgb_into(const float* ictcp, float* rgb, std::size_t count, double peak_nits = 10000.0);
bool ictcp2rgb_into(const double* ictcp, double* rgb, std::size_t count, double peak_nits = 10000.0);

// 8. Automatic White Balance (Gray-World / Minkowski L^p Shades-of-Gray) over (count, 3) RGB.
bool white_balance_into(
    const std::uint8_t* rgb,
    std::uint8_t* out,
    std::size_t count,
    WhiteBalanceMethod method = WhiteBalanceMethod::gray_world,
    double p = 6.0);

bool white_balance_into(
    const std::uint16_t* rgb,
    std::uint16_t* out,
    std::size_t count,
    WhiteBalanceMethod method = WhiteBalanceMethod::gray_world,
    double p = 6.0);

bool white_balance_into(
    const float* rgb,
    float* out,
    std::size_t count,
    WhiteBalanceMethod method = WhiteBalanceMethod::gray_world,
    double p = 6.0);

bool white_balance_into(
    const double* rgb,
    double* out,
    std::size_t count,
    WhiteBalanceMethod method = WhiteBalanceMethod::gray_world,
    double p = 6.0);

// 9. Multi-Scale Retinex with Color Restoration (MSRCR) on (height, width, 3) [0, 1] RGB.
// Uses O(N) fast_filters.hpp recursive Gaussian and canonical stretch into [0, 1].
bool retinex_msrcr_into(
    const float* rgb,
    float* out,
    std::size_t height,
    std::size_t width,
    std::span<const double> sigmas,
    double alpha = 125.0,
    double beta = 46.0,
    double gain = 1.0,
    double offset = 0.0);

bool retinex_msrcr_into(
    const double* rgb,
    double* out,
    std::size_t height,
    std::size_t width,
    std::span<const double> sigmas,
    double alpha = 125.0,
    double beta = 46.0,
    double gain = 1.0,
    double offset = 0.0);

} // namespace slimcv
