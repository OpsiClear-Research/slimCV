#pragma once

#include <cstddef>
#include <vector>

namespace slimcv {

struct LsdOptions {
    double scale = 0.8;
    double sigma_scale = 0.6;
    double quant = 2.0;
    double ang_th = 22.5;
    double log_eps = 0.0;
    double density_th = 0.7;
    int n_bins = 1024;
};

struct LineSegment {
    double y1 = 0.0;
    double x1 = 0.0;
    double y2 = 0.0;
    double x2 = 0.0;
    double width = 0.0;
    double precision = 0.0;
    double nfa = 0.0;
};

// Grompone von Gioi Line Segment Detector (LSD).
// Input `image` is contiguous row-major (height x width) grayscale in [0, 255]
// (floating [0, 1] inputs are auto-scaled when max <= 1.0 and min >= 0.0).
std::vector<LineSegment> detect_line_segments(
    const double* image, std::size_t height, std::size_t width,
    const LsdOptions& options = {});

} // namespace slimcv
