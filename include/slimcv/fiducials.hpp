#pragma once

#include <array>
#include <cstddef>
#include <string_view>
#include <vector>

namespace slimcv {

struct ChessboardResult {
    bool found = false;
    std::vector<double> corners; // 2 * (cols * rows) interleaved (row, col)
};

struct FiducialDetection {
    int id = -1;
    std::array<std::array<double, 2>, 4> corners{}; // [TL, TR, BR, BL], each (row, col)
};

// Radon/Hessian saddle-point checkerboard corner detector + grid topology graph + subpixel refinement.
// `pattern_cols` and `pattern_rows` are the inner corner counts: pattern_size = (cols, rows).
ChessboardResult detect_chessboard_sb(
    const double* image, std::size_t height, std::size_t width,
    int pattern_cols, int pattern_rows, bool normalize = true);

// AprilTag detector supporting 'tag36h11', 'tag25h9', 'tag16h5'.
std::vector<FiducialDetection> detect_apriltag(
    const double* image, std::size_t height, std::size_t width,
    std::string_view family = "tag36h11");

// ArUco detector supporting 'dict_4x4_50', 'dict_5x5_50', 'dict_6x6_50'.
std::vector<FiducialDetection> detect_aruco(
    const double* image, std::size_t height, std::size_t width,
    std::string_view dictionary = "dict_4x4_50");

} // namespace slimcv
