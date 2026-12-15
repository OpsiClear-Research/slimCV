#pragma once

#include <cstddef>
#include <vector>

namespace slimcv {

struct CircleDetection {
    double cy = 0.0;
    double cx = 0.0;
    double radius = 0.0;
    double score = 0.0;
};

struct HoughCirclesGradientOptions {
    double dp = 1.0;
    double min_dist = 20.0;
    double param1 = 100.0;
    double param2 = 0.85;
    int min_radius = 5;
    int max_radius = 0;
};

struct EllipseDetection {
    double cy = 0.0;
    double cx = 0.0;
    double a = 0.0;     // semi-major axis (a >= b)
    double b = 0.0;     // semi-minor axis
    double angle = 0.0; // radians in [0, pi), angle of semi-major axis from +x toward +y
    double score = 0.0;
};

struct EllipseDetectOptions {
    double edge_threshold = 30.0;
    double min_major_axis = 8.0;
    double score_threshold = 0.6;
};

struct CornerSubpixOptions {
    int win_y = 5;
    int win_x = 5;
    int zero_y = -1;
    int zero_x = -1;
    int max_iters = 30;
    double eps = 1e-4;
};

// HOUGH_GRADIENT_ALT-style Scharr gradient-ray voting + concentric radius peak finding.
std::vector<CircleDetection> hough_circles_gradient(
    const double* image, std::size_t height, std::size_t width,
    const HoughCirclesGradientOptions& options = {});

// O(E) gradient-oriented arc-support extraction + iterative arc grouping + Fitzgibbon conic fit.
std::vector<EllipseDetection> detect_ellipses(
    const double* image, std::size_t height, std::size_t width,
    const EllipseDetectOptions& options = {});

// Bouguet iterative gradient-orthogonality subpixel corner refinement.
// `corners` holds `count` interleaved (row, col) coordinates.
// Returns `2 * count` interleaved (row, col) refined coordinates.
std::vector<double> corner_subpix_iter(
    const double* image, std::size_t height, std::size_t width,
    const double* corners, std::size_t count,
    const CornerSubpixOptions& options = {});

} // namespace slimcv
