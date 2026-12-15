#pragma once

#include <cstddef>
#include <cstdint>

namespace slimcv {

constexpr int kCalibZeroDisparity = 1024;

struct StereoRectifyResult {
    bool ok = false;
    double R1[9]{};
    double R2[9]{};
    double P1[12]{};
    double P2[12]{};
    double Q[16]{};
};

struct StereoRectifyUncalibratedResult {
    bool ok = false;
    double H1[9]{};
    double H2[9]{};
};

enum class StereoSgmMode {
    sgm_8path = 0,
    sgm_4path = 1,
    sgm_5path = 2
};

struct StereoBmOptions {
    int min_disparity = 0;
    int num_disparities = 64;
    int block_size = 11;
    int uniqueness_ratio = 15;
    int speckle_window_size = 100;
    int speckle_range = 2;
    int prefilter_cap = 31;
};

struct StereoSgmOptions {
    int min_disparity = 0;
    int num_disparities = 64;
    int P1 = 10;
    int P2 = 120;
    int census_radius = 2;
    StereoSgmMode mode = StereoSgmMode::sgm_8path;
    int uniqueness_ratio = 10;
    int disp12_max_diff = 1;
    int speckle_window_size = 100;
    int speckle_range = 2;
};

// Bouguet stereo rectification.
// K1, K2: 3x3 row-major camera matrices.
// dist1, dist2: 0..14 distortion coefficients (may be nullptr if *_len == 0).
// R: 3x3 row-major rotation (cam1 -> cam2); t: 3-vector translation (cam1 -> cam2).
StereoRectifyResult stereo_rectify(
    const double* K1,
    const double* dist1, std::size_t dist1_len,
    const double* K2,
    const double* dist2, std::size_t dist2_len,
    int image_width, int image_height,
    const double* R, const double* t,
    int flags = kCalibZeroDisparity,
    double alpha = -1.0);

// Hartley uncalibrated stereo rectification.
// points1, points2: N x 2 row-major correspondences; F: 3x3 row-major fundamental matrix.
StereoRectifyUncalibratedResult stereo_rectify_uncalibrated(
    const double* points1, const double* points2, std::size_t count,
    const double* F, int image_width, int image_height,
    double threshold = 5.0);

// Stereo Block Matching (gray uint8 inputs).
// float64 overload writes disparity in pixels (invalid = min_disparity - 1.0).
// int16 overload writes Q4 fixed-point disparity (invalid = (min_disparity - 1) * 16).
bool stereo_bm_into(
    const std::uint8_t* left, const std::uint8_t* right,
    std::size_t height, std::size_t width,
    double* disparity_out,
    const StereoBmOptions& options = {});

bool stereo_bm_into(
    const std::uint8_t* left, const std::uint8_t* right,
    std::size_t height, std::size_t width,
    std::int16_t* disparity_q4_out,
    const StereoBmOptions& options = {});

// Hirschmuller SGM with Census Hamming cost (gray uint8 inputs).
// float64 overload writes disparity in pixels (invalid = min_disparity - 1.0).
// int16 overload writes Q4 fixed-point disparity (invalid = (min_disparity - 1) * 16).
bool stereo_sgm_into(
    const std::uint8_t* left, const std::uint8_t* right,
    std::size_t height, std::size_t width,
    double* disparity_out,
    const StereoSgmOptions& options = {});

bool stereo_sgm_into(
    const std::uint8_t* left, const std::uint8_t* right,
    std::size_t height, std::size_t width,
    std::int16_t* disparity_q4_out,
    const StereoSgmOptions& options = {});

// Fast Global Smoother / WLS edge-preserving hole-aware disparity refinement.
// disparity: (height, width) float64; guide: (height, width, guide_channels) float64;
// out: (height, width) float64 (must not alias disparity).
// Use pixel disparities, not Q4, and the matcher's min_disparity. Non-finite
// values and values below that minimum are holes; unfilled holes get min_disparity - 1.
bool filter_disparity_wls_into(
    const double* disparity,
    const double* guide,
    std::size_t height, std::size_t width, std::size_t guide_channels,
    double* out,
    double lambda_reg = 8000.0,
    double sigma_color = 1.5,
    int min_disparity = 0);

// Reproject disparity (height, width) in pixels to (height, width, 3) points using 4x4 Q.
// With handle_missing_values, non-finite disparities and disparities below the
// matcher's min_disparity map to (0, 0, 10000). Otherwise the minimum is ignored.
bool reproject_image_to_3d_into(
    const double* disparity,
    std::size_t height, std::size_t width,
    const double* Q,
    double* out_xyz,
    bool handle_missing_values = false,
    int min_disparity = 0);

} // namespace slimcv
