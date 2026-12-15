#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace slimcv {

struct PersistencePair {
    double birth = 0.0;
    double death = 0.0;
};

// Computes sublevel cubical persistent homology (T-construction) for a 2D or 3D
// contiguous float64 scalar field.
// - shape: length 2 (rows, cols) or 3 (planes, rows, cols).
// - max_dim: >= 0, or -1 for default (shape.size() - 1).
// - persistence_threshold: >= 0.0 (zero-persistence pairs with death == birth are always excluded).
// Returns vector of length (resolved_max_dim + 1), where entry k holds (birth, death) pairs for H_k.
std::vector<std::vector<PersistencePair>> persistent_homology_cubical(
    const double* image,
    std::span<const std::size_t> shape,
    int max_dim = -1,
    double persistence_threshold = 0.0);

// Computes Betti numbers (b0, b1) for 2D or (b0, b1, b2) for 3D binary mask
// (0 = background, nonzero = foreground) using 8-connectivity (2D) / 26-connectivity (3D)
// for foreground, matching slimcv::euler_number and T-construction cubical homology:
//   sum_{k} (-1)^k * beta_k == euler_number(binary_image).
std::vector<std::int64_t> betti_numbers_binary(
    const std::uint8_t* binary_image,
    std::span<const std::size_t> shape);

} // namespace slimcv
