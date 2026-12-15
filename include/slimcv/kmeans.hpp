#pragma once

#include <cstddef>
#include <cstdint>

namespace slimcv {

struct KMeansOptions {
    int max_iter = 300;
    double tol = 0.0;
    bool stop_on_unchanged_labels = true;
};

struct KMeansResult {
    int iterations = 0;
    bool converged = false;
    double inertia = 0.0;
};

// Greedy k-means++ center initialization using 2 + floor(ln(k)) candidate trials
// per center. `data` is row-major (n_samples x n_features); `centers_out` is (k x n_features).
void kmeans_plusplus_init(const double* data, std::size_t n_samples, std::size_t n_features,
                          std::size_t k, std::uint64_t seed, double* centers_out);

// Elkan triangle-inequality k-means solver.
// `data`: row-major (n_samples x n_features).
// `centers`: row-major (k x n_features), caller-initialized on entry and updated on exit.
// `labels`: output array of length n_samples receiving cluster indices in [0, k).
KMeansResult kmeans_elkan(const double* data, std::size_t n_samples, std::size_t n_features,
                          std::size_t k, double* centers, std::int64_t* labels,
                          const KMeansOptions& options = {});

}  // namespace slimcv
