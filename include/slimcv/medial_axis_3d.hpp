#pragma once

#include <cstddef>
#include <cstdint>

namespace slimcv {

// Computes the 3D medial axis (topology-preserving 26-connected skeleton) of a
// contiguous 3D binary volume (depth, rows, cols) where 0 = background and
// nonzero = foreground, using 3D Lee thinning (skeletonize.hpp) and optional
// 3D Euclidean Distance Transform (distance_transform.hpp).
// - skeleton_out: caller-owned buffer of depth * rows * cols bytes (receives 0/1).
// - distance_out: optional caller-owned buffer of depth * rows * cols doubles (may be nullptr).
void medial_axis_3d_into(
    const std::uint8_t* image,
    std::size_t depth,
    std::size_t rows,
    std::size_t cols,
    std::uint8_t* skeleton_out,
    double* distance_out = nullptr);

} // namespace slimcv
