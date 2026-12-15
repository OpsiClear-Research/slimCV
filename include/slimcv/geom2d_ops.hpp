#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace slimcv::spatial {

struct MinAreaRectResult {
    double center_x = 0.0;
    double center_y = 0.0;
    double width = 0.0;
    double height = 0.0;
    double angle_rad = 0.0;
    std::array<double, 8> corners{};  // (4, 2) CCW: [x0, y0, x1, y1, x2, y2, x3, y3]
};

struct MinEnclosingCircleResult {
    double center_x = 0.0;
    double center_y = 0.0;
    double radius = 0.0;
};

enum class PolygonBooleanOp {
    intersection,
    union_op,
    difference,
    xor_op,
};

PolygonBooleanOp parse_polygon_boolean_op(std::string_view op);

MinAreaRectResult min_area_rect(const double* points, std::size_t num_points);

MinEnclosingCircleResult min_enclosing_circle(const double* points, std::size_t num_points);

// Sutherland-Hodgman convex polygon clipping.
// Returns flattened (M, 2) coordinates [x0, y0, ...]; empty if disjoint.
std::vector<double> clip_polygon_convex(
    const double* subject,
    std::size_t num_subject,
    const double* clip_polygon,
    std::size_t num_clip);

// 2D simple-polygon boolean operation ('intersection', 'union', 'difference', 'xor').
// Returns simple boundary rings, each flattened (M_i, 2) coordinates.
std::vector<std::vector<double>> polygon_boolean(
    const double* poly_a,
    std::size_t num_a,
    const double* poly_b,
    std::size_t num_b,
    PolygonBooleanOp op = PolygonBooleanOp::intersection);

} // namespace slimcv::spatial

namespace slimcv {

// Prunes terminal 8-connected skeleton branches strictly shorter than min_length
// (Euclidean/geodesic path length from endpoint to nearest junction), preserving
// topological connectivity of junctions and cycles when preserve_cycles is true.
void prune_skeleton_spurs_into(
    const std::uint8_t* skeleton,
    std::size_t rows,
    std::size_t cols,
    std::uint8_t* out,
    double min_length = 5.0,
    bool preserve_cycles = true);

} // namespace slimcv
