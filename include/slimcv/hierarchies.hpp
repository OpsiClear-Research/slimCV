#pragma once

#include "slimcv/max_tree.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace slimcv {

enum class AlphaMetric {
    l1,
    linf,
    l2
};

enum class HierarchyAttribute {
    area,
    volume,
    dynamics
};

enum class ExtremaKind {
    maxima,
    minima
};

struct ComponentTreeResult {
    std::vector<std::int64_t> parent;     // flattened image shape
    std::vector<std::int64_t> traverser;  // length N (S)
    std::vector<std::size_t> shape;
};

struct TreeOfShapesResult {
    std::vector<std::int64_t> parent;          // flattened immersed shape (2*H+1, 2*W+1)
    std::vector<std::int64_t> traverser;       // length (2*H+1)*(2*W+1)
    std::vector<std::size_t> immersed_shape;   // {2*H+1, 2*W+1}
};

struct AlphaTreeResult {
    std::vector<std::int64_t> parent;  // length n_nodes (leaves 0..N-1, root at n_nodes-1)
    std::vector<double> alt;           // length n_nodes
    std::vector<double> node_attr;     // length n_nodes (region area)
};

struct HierarchicalWatershedResult {
    std::vector<std::int64_t> parent;  // length n_nodes (leaves 0..N-1, root at n_nodes-1)
    std::vector<double> alt;           // length n_nodes (ultrametric merge altitudes)
    std::vector<std::int64_t> labels;  // H * W, 1-based base watershed cut labels
};

struct MserRegion {
    std::vector<std::array<std::int64_t, 2>> coords;  // (row, col) pixel coordinates
    std::array<std::int64_t, 4> bbox{};               // (min_row, min_col, max_row_excl, max_col_excl)
    std::int64_t area = 0;
    double variation = 0.0;
};

struct MserResult {
    std::vector<MserRegion> regions;
};

/// Build min-tree matching max_tree structure (rank 1..4, all 10 MaxTreeType dtypes).
ComponentTreeResult min_tree_nd(
    const void* data,
    MaxTreeType type,
    std::span<const std::size_t> shape,
    int connectivity = 1);

/// Geraud et al. (2013) Fast Level Line Tree / Tree of Shapes on a 2D image (H x W)
/// via boundary-immersed Khalimsky interpolation of shape (2*H+1, 2*W+1).
TreeOfShapesResult tree_of_shapes_2d(
    const double* data,
    std::size_t height,
    std::size_t width);

/// Connected constrained alpha-CC hierarchy (alpha-tree) on 2D image (H x W x C).
AlphaTreeResult alpha_tree_2d(
    const double* data,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    AlphaMetric metric = AlphaMetric::l1);

/// Cousty et al. (2009) O(N) linear-time edge-weighted MSF watershed cuts on an ND relief.
std::vector<std::int64_t> watershed_cuts_nd(
    const double* data,
    std::span<const std::size_t> shape,
    int connectivity = 1);

/// Cousty et al. (2009) O(N) linear-time watershed cuts from explicit 2D 4-connected edge weights.
/// `right_weights`: (height, width) or compact (height, width - 1).
/// `down_weights`: (height, width) or compact (height - 1, width).
std::vector<std::int64_t> watershed_cuts_edges_2d(
    std::size_t height,
    std::size_t width,
    const double* right_weights,
    bool right_compact,
    const double* down_weights,
    bool down_compact);

/// Component-tree extinction values for every regional extremum (rank 1..4).
std::vector<double> extinction_values_nd(
    const void* data,
    MaxTreeType type,
    std::span<const std::size_t> shape,
    HierarchyAttribute attribute = HierarchyAttribute::area,
    int connectivity = 1,
    ExtremaKind extrema = ExtremaKind::maxima);

/// Cousty & Najman hierarchical watershed on 2D gradient (H x W) with optional
/// 2D integer markers (0 = unmarked, >0 = seed region).
HierarchicalWatershedResult hierarchical_watershed_2d(
    const double* gradient,
    std::size_t height,
    std::size_t width,
    HierarchyAttribute method = HierarchyAttribute::dynamics,
    const std::int64_t* markers = nullptr);

/// Ultrametric Contour Map of shape (2*H - 1, 2*W - 1) on 2D image or gradient (H x W x C).
/// Guaranteed to satisfy the ultrametric triangle inequality max(u(a,b), u(b,c)) >= u(a,c).
std::vector<double> ultrametric_contour_map_2d(
    const double* image_or_grad,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    HierarchyAttribute method = HierarchyAttribute::area);

/// Matas MSER via single-pass component-tree stability traversal on max-tree + inverted min-tree.
MserResult mser_2d(
    const void* data,
    MaxTreeType type,
    std::size_t height,
    std::size_t width,
    double delta = 5.0,
    std::int64_t min_area = 60,
    std::int64_t max_area = 14400,
    double max_variation = 0.25,
    double min_diversity = 0.2);

} // namespace slimcv
