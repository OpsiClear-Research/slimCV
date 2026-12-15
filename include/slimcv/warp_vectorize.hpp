#pragma once

#include "slimcv/convert.hpp"

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace slimcv {

// ============================================================================
// 1. Seam Carving (Avidan & Shamir / Rubinstein Forward Energy)
// ============================================================================

enum class SeamEnergyMode {
    forward,
    backward,
};

SeamEnergyMode parse_seam_energy_mode(std::string_view mode);

// Content-aware resizing via DP seam carving supporting both shrinking and
// enlarging (`target_width > width` / `target_height > height` via multi-seam
// insertion).
// - `image`: contiguous `(height, width, channels)` buffer of `type`.
// - `output`: pre-allocated contiguous `(target_height, target_width, channels)`
//   buffer of `type`, disjoint from `image`.
// - `protect_mask`, `remove_mask`: optional `(height, width)` byte masks
//   (non-zero entries add +1e9 or -1e6 energy bias respectively).
bool seam_carve_into(
    const void* image,
    void* output,
    PixelType type,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    std::size_t target_height,
    std::size_t target_width,
    SeamEnergyMode energy_mode = SeamEnergyMode::forward,
    const std::uint8_t* protect_mask = nullptr,
    const std::uint8_t* remove_mask = nullptr);

// ============================================================================
// 2. Moving Least Squares Image Deformation (Schaefer, McPhail, Warren 2006)
// ============================================================================

enum class MlsMode {
    affine,
    similarity,
    rigid,
};

MlsMode parse_mls_mode(std::string_view mode);

// Warps `(height, width, channels)` image according to `num_pts` control
// handles `(src_pts -> dst_pts)` in `(x, y)` coordinates using inverse MLS
// evaluated on a `grid_step` control grid and bilinearly interpolated per
// pixel, preserving exact handle alignment (`dst_pts[i]` samples `src_pts[i]`).
bool warp_mls_into(
    const void* image,
    void* output,
    PixelType type,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    const double* src_pts,
    const double* dst_pts,
    std::size_t num_pts,
    MlsMode mode = MlsMode::rigid,
    double alpha = 1.0,
    std::size_t grid_step = 4);

// ============================================================================
// 3. Potrace-Inspired Binary Contour Vectorization to Cubic Bezier Splines
// ============================================================================

struct BezierContour {
    // Flattened (num_segments, 4, 2) float64 control points:
    // Segment s has 4 (x, y) control points [P0, P1, P2, P3].
    // Closed-loop invariant: P3[s] == P0[(s + 1) % num_segments].
    std::vector<double> control_points;
    std::size_t num_segments = 0;
    bool is_hole = false;
};

// Traces closed cubic Bezier contour loops from a 2D binary `(height, width)`
// mask (non-zero is foreground). Discards components/loops with enclosed pixel
// area strictly smaller than `turdsize`, fits minimum-segment cyclic straight
// paths within a 0.5-pixel square corridor, detects corners via `alphamax`,
// and optimizes smooth cubic Bezier curves within `opttolerance`.
std::vector<BezierContour> trace_contours_bezier(
    const std::uint8_t* mask,
    std::size_t height,
    std::size_t width,
    std::size_t turdsize = 2,
    double alphamax = 1.0,
    double opttolerance = 0.2);

} // namespace slimcv

namespace slimcv::spatial {

// ============================================================================
// 4. Exact-Predicate 2D Constrained Delaunay Triangulation
// ============================================================================

// Computes a 2D Constrained Delaunay Triangulation over `(num_points, 2)`
// points using exact Shewchuk orient2d/incircle predicates.
// Optional `(num_edges, 2)` constrained segment indices `(u, v)` are enforced
// verbatim as edges in the returned flattened `(T, 3)` CCW triangle index array.
std::vector<std::int64_t> constrained_delaunay(
    const double* points,
    std::size_t num_points,
    const std::int64_t* edges = nullptr,
    std::size_t num_edges = 0);

// ============================================================================
// 5. Robust 2D Simple-Polygon Inward/Outward Offsetting
// ============================================================================

enum class OffsetJoinType {
    miter,
    bevel,
    round,
};

OffsetJoinType parse_offset_join_type(std::string_view join_type);

// Offsets a 2D simple polygon `(num_vertices, 2)` by signed `distance`
// (`distance > 0` outward, `distance < 0` inward). Returns simple boundary
// rings as flattened `(M_i, 2)` coordinate vectors (empty if negative offset
// shrinks the polygon past collapse).
std::vector<std::vector<double>> offset_polygon(
    const double* polygon,
    std::size_t num_vertices,
    double distance,
    OffsetJoinType join_type = OffsetJoinType::miter,
    double miter_limit = 2.0,
    std::size_t arc_segments = 8);

} // namespace slimcv::spatial
