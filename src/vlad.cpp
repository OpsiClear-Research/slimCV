#include "slimcv/vlad.hpp"
#include "slimcv/spatial_index.hpp"
#include "slimcv/worker_scope.hpp"
#include "execution.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace slimcv {
namespace {

template <class T>
void validate_finite(const T* ptr, std::size_t count, const char* name) {
    if (count > 0 && !ptr) {
        throw std::invalid_argument(std::string(name) + " pointer must be non-null");
    }
    for (std::size_t i = 0; i < count; ++i) {
        if (!std::isfinite(static_cast<double>(ptr[i]))) {
            throw std::invalid_argument(std::string(name) + " must contain finite values");
        }
    }
}

template <class T>
std::vector<double> vlad_encode_impl(
    const T* descriptors,
    std::size_t n_desc,
    const T* codebook,
    std::size_t n_clusters,
    std::size_t dim,
    bool power_norm,
    bool intra_norm,
    bool l2_norm) {
    if (n_clusters == 0 || dim == 0) {
        throw std::invalid_argument("codebook must have positive shape (K, D)");
    }
    if (n_clusters > std::numeric_limits<std::size_t>::max() / dim) {
        throw std::overflow_error("VLAD output size overflows size_t");
    }
    validate_finite(codebook, n_clusters * dim, "codebook");
    validate_finite(descriptors, n_desc * dim, "descriptors");

    const std::size_t total_len = n_clusters * dim;
    std::vector<double> out(total_len, 0.0);
    if (n_desc == 0) {
        return out;
    }

    spatial::KnnMatchResult matches;
    if (n_clusters > 64 && dim <= 16) {
        spatial::KDTree tree(codebook, n_clusters, dim, spatial::DistanceKind::l2_sq);
        matches = tree.query_knn(descriptors, n_desc, 1);
    } else {
        matches = spatial::knn_match_bruteforce(
            descriptors, n_desc, codebook, n_clusters, dim, 1, spatial::DistanceKind::l2_sq);
    }

    const int workers = std::min<int>(
        detail::active_workers(n_desc * dim),
        static_cast<int>(n_desc));

    if (workers <= 1) {
        for (std::size_t i = 0; i < n_desc; ++i) {
            const std::size_t k = static_cast<std::size_t>(matches.indices[i]);
            const T* desc = descriptors + i * dim;
            const T* cent = codebook + k * dim;
            double* dst = out.data() + k * dim;
            for (std::size_t d = 0; d < dim; ++d) {
                dst[d] += static_cast<double>(desc[d]) - static_cast<double>(cent[d]);
            }
        }
    } else {
        std::vector<std::vector<double>> locals(
            static_cast<std::size_t>(workers),
            std::vector<double>(total_len, 0.0));
        detail::partition(n_desc, workers, [&](std::size_t begin, std::size_t end, std::size_t wid) {
            double* loc = locals[wid].data();
            for (std::size_t i = begin; i < end; ++i) {
                const std::size_t k = static_cast<std::size_t>(matches.indices[i]);
                const T* desc = descriptors + i * dim;
                const T* cent = codebook + k * dim;
                double* dst = loc + k * dim;
                for (std::size_t d = 0; d < dim; ++d) {
                    dst[d] += static_cast<double>(desc[d]) - static_cast<double>(cent[d]);
                }
            }
        });
        for (const auto& loc : locals) {
            for (std::size_t j = 0; j < total_len; ++j) {
                out[j] += loc[j];
            }
        }
    }

    if (power_norm) {
        for (double& v : out) {
            if (v != 0.0) {
                v = std::copysign(std::sqrt(std::abs(v)), v);
            }
        }
    }

    if (intra_norm) {
        for (std::size_t k = 0; k < n_clusters; ++k) {
            double* row = out.data() + k * dim;
            double sq_sum = 0.0;
            for (std::size_t d = 0; d < dim; ++d) {
                sq_sum += row[d] * row[d];
            }
            if (sq_sum > 0.0) {
                const double inv_norm = 1.0 / std::sqrt(sq_sum);
                for (std::size_t d = 0; d < dim; ++d) {
                    row[d] *= inv_norm;
                }
            }
        }
    }

    if (l2_norm) {
        double sq_sum = 0.0;
        for (double v : out) {
            sq_sum += v * v;
        }
        if (sq_sum > 0.0) {
            const double inv_norm = 1.0 / std::sqrt(sq_sum);
            for (double& v : out) {
                v *= inv_norm;
            }
        }
    }

    return out;
}

}  // namespace

std::vector<double> vlad_encode(
    const double* descriptors,
    std::size_t n_desc,
    const double* codebook,
    std::size_t n_clusters,
    std::size_t dim,
    bool power_norm,
    bool intra_norm,
    bool l2_norm) {
    return vlad_encode_impl(
        descriptors, n_desc, codebook, n_clusters, dim,
        power_norm, intra_norm, l2_norm);
}

std::vector<double> vlad_encode(
    const float* descriptors,
    std::size_t n_desc,
    const float* codebook,
    std::size_t n_clusters,
    std::size_t dim,
    bool power_norm,
    bool intra_norm,
    bool l2_norm) {
    return vlad_encode_impl(
        descriptors, n_desc, codebook, n_clusters, dim,
        power_norm, intra_norm, l2_norm);
}

}  // namespace slimcv
