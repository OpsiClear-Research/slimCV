#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace slimcv {

// ---------------------------------------------------------------------------
// 1. Slanted-Plane PatchMatch Stereo (Bleyer, Rhemann, Rother, BMVC 2011)
// ---------------------------------------------------------------------------

struct StereoPatchMatchOptions {
    int max_disparity = 64;
    int patch_radius = 7;
    int iterations = 3;
    double gamma = 10.0;
    double alpha = 0.9;
    double tau_col = 10.0;
    double tau_grad = 2.0;
};

struct StereoPatchMatchResult {
    std::size_t height = 0;
    std::size_t width = 0;
    std::vector<double> disparity; // (height * width) float64
    std::vector<double> normals;   // (height * width * 3) unit (nx, ny, nz)
};

// Computes dense subpixel disparity and 3D slanted plane normals from rectified
// left/right images. `left` and `right` are contiguous row-major (height x width x channels)
// with channels in {1, 3} scaled to [0, 255].
StereoPatchMatchResult stereo_patchmatch(
    const double* left,
    const double* right,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    const StereoPatchMatchOptions& options = {});

// ---------------------------------------------------------------------------
// 2 & 3. Line Band Descriptor (LBD, Zhang & Koch) & Matching
// ---------------------------------------------------------------------------

// Computes L2-normalized Line Band Descriptors of shape (n_lines, 8 * n_bands).
// `image` is contiguous row-major (height x width) grayscale in [0, 255].
// `lines` holds `n_lines` rows of [y1, x1, y2, x2].
std::vector<double> compute_lbd(
    const double* image,
    std::size_t height,
    std::size_t width,
    const double* lines,
    std::size_t n_lines,
    int n_bands = 9,
    int band_width = 7);

struct LbdMatchResult {
    std::vector<std::int64_t> matches; // (M * 2) [idx1, idx2]
    std::vector<double> distances;     // (M) L2 distances
};

// L2 descriptor ratio-test + cross-check matcher.
LbdMatchResult match_lbd(
    const double* desc1,
    std::size_t n1,
    const double* desc2,
    std::size_t n2,
    std::size_t dim,
    double ratio_thresh = 0.8);

// ---------------------------------------------------------------------------
// 4. Phase Congruency (Kovesi 2D Log-Gabor Filterbank)
// ---------------------------------------------------------------------------

struct PhaseCongruencyOptions {
    int n_scale = 4;
    int n_orient = 6;
    double min_wave_length = 3.0;
    double mult = 2.1;
    double sigma_onf = 0.55;
    double k = 2.0;
};

struct PhaseCongruencyResult {
    std::size_t height = 0;
    std::size_t width = 0;
    std::vector<double> pc;           // (height * width) in [0, 1]
    std::vector<double> orientation;  // (height * width) in [0, pi)
    std::vector<double> feature_type; // (height * width) in [-pi/2, pi/2]
};

PhaseCongruencyResult phase_congruency(
    const double* image,
    std::size_t height,
    std::size_t width,
    const PhaseCongruencyOptions& options = {});

// ---------------------------------------------------------------------------
// 5. Generalized Hough Transform (Ballard R-table)
// ---------------------------------------------------------------------------

struct GeneralizedHoughOptions {
    double angle_step = 15.0;
    double scale_min = 1.0;
    double scale_max = 1.0;
    double scale_step = 0.1;
    double threshold = 0.5;
};

struct GeneralizedHoughResult {
    std::vector<double> detections; // (N * 4) [y, x, scale, angle_deg]
    std::vector<double> scores;     // (N) normalized vote scores in [0, 1]
};

GeneralizedHoughResult hough_generalized(
    const double* image_edges,
    std::size_t height,
    std::size_t width,
    const double* template_edges,
    std::size_t t_height,
    std::size_t t_width,
    const GeneralizedHoughOptions& options = {});

// ---------------------------------------------------------------------------
// 6 & 7. Pure-Array QR Code & 1D Barcode Decoders
// ---------------------------------------------------------------------------

struct QrDetection {
    std::string text;
    std::array<std::array<double, 2>, 4> quad{}; // [TL, TR, BR, BL] as (y, x)
};

std::vector<QrDetection> detect_and_decode_qr(
    const double* image,
    std::size_t height,
    std::size_t width);

struct BarcodeDetection {
    std::string symbology;                 // "CODE128", "CODE39", or "EAN13"
    std::string text;
    std::array<std::int64_t, 4> bbox{};    // [y_min, x_min, y_max, x_max]
};

std::vector<BarcodeDetection> detect_barcodes(
    const double* image,
    std::size_t height,
    std::size_t width);

} // namespace slimcv
