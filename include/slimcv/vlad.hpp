#pragma once

#include <cstddef>
#include <vector>

namespace slimcv {

// Compute Vector of Locally Aggregated Descriptors (VLAD).
// descriptors: row-major (n_desc, dim)
// codebook:    row-major (n_clusters, dim)
// Returns flattened (n_clusters * dim,) float64 vector.
std::vector<double> vlad_encode(
    const double* descriptors,
    std::size_t n_desc,
    const double* codebook,
    std::size_t n_clusters,
    std::size_t dim,
    bool power_norm = true,
    bool intra_norm = true,
    bool l2_norm = true);

std::vector<double> vlad_encode(
    const float* descriptors,
    std::size_t n_desc,
    const float* codebook,
    std::size_t n_clusters,
    std::size_t dim,
    bool power_norm = true,
    bool intra_norm = true,
    bool l2_norm = true);

}  // namespace slimcv
