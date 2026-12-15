#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace slimcv::spatial {

enum class DistanceKind {
    l2,
    l2_sq,
    l1,
    cosine,
    hamming,
};

struct KnnMatchResult {
    std::vector<std::int64_t> indices;
    std::vector<double> distances;
    std::size_t queries = 0;
    std::size_t k = 0;
};

struct RadiusMatchResult {
    std::vector<std::size_t> offsets;
    std::vector<std::int64_t> indices;
    std::vector<double> distances;
    std::size_t queries = 0;
};

struct RatioMatch {
    std::int64_t query_idx = 0;
    std::int64_t train_idx = 0;
    double distance = 0.0;
};

KnnMatchResult knn_match_bruteforce(
    const float* queries, std::size_t n_queries,
    const float* database, std::size_t n_db,
    std::size_t dim, std::size_t k,
    DistanceKind metric = DistanceKind::l2);

KnnMatchResult knn_match_bruteforce(
    const double* queries, std::size_t n_queries,
    const double* database, std::size_t n_db,
    std::size_t dim, std::size_t k,
    DistanceKind metric = DistanceKind::l2);

KnnMatchResult knn_match_bruteforce(
    const std::uint8_t* queries, std::size_t n_queries,
    const std::uint8_t* database, std::size_t n_db,
    std::size_t bytes_per_desc, std::size_t k,
    DistanceKind metric = DistanceKind::hamming);

KnnMatchResult knn_match_bruteforce_hamming(
    const std::uint8_t* queries, std::size_t n_queries,
    const std::uint8_t* database, std::size_t n_db,
    std::size_t bytes_per_desc, std::size_t k);

RadiusMatchResult radius_match_bruteforce(
    const float* queries, std::size_t n_queries,
    const float* database, std::size_t n_db,
    std::size_t dim, double radius,
    DistanceKind metric = DistanceKind::l2);

RadiusMatchResult radius_match_bruteforce(
    const double* queries, std::size_t n_queries,
    const double* database, std::size_t n_db,
    std::size_t dim, double radius,
    DistanceKind metric = DistanceKind::l2);

RadiusMatchResult radius_match_bruteforce(
    const std::uint8_t* queries, std::size_t n_queries,
    const std::uint8_t* database, std::size_t n_db,
    std::size_t bytes_per_desc, double max_hamming,
    DistanceKind metric = DistanceKind::hamming);

RadiusMatchResult radius_match_bruteforce_hamming(
    const std::uint8_t* queries, std::size_t n_queries,
    const std::uint8_t* database, std::size_t n_db,
    std::size_t bytes_per_desc, double max_hamming);

std::vector<RatioMatch> ratio_filter_matches(
    const KnnMatchResult& knn2,
    double ratio = 0.75);

class KDTree {
public:
    KDTree(const float* data, std::size_t n, std::size_t dim,
           DistanceKind metric = DistanceKind::l2, std::size_t leaf_size = 16);
    KDTree(const double* data, std::size_t n, std::size_t dim,
           DistanceKind metric = DistanceKind::l2, std::size_t leaf_size = 16);
    ~KDTree();

    KDTree(KDTree&&) noexcept;
    KDTree& operator=(KDTree&&) noexcept;
    KDTree(const KDTree&) = delete;
    KDTree& operator=(const KDTree&) = delete;

    KnnMatchResult query_knn(const float* queries, std::size_t n_queries, std::size_t k) const;
    KnnMatchResult query_knn(const double* queries, std::size_t n_queries, std::size_t k) const;

    RadiusMatchResult query_radius(const float* queries, std::size_t n_queries, double radius) const;
    RadiusMatchResult query_radius(const double* queries, std::size_t n_queries, double radius) const;

    std::size_t size() const noexcept;
    std::size_t dim() const noexcept;
    DistanceKind metric() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class MultiIndexHash {
public:
    MultiIndexHash(const std::uint8_t* data, std::size_t n,
                   std::size_t bytes_per_desc = 32, std::size_t num_substrings = 0);
    ~MultiIndexHash();

    MultiIndexHash(MultiIndexHash&&) noexcept;
    MultiIndexHash& operator=(MultiIndexHash&&) noexcept;
    MultiIndexHash(const MultiIndexHash&) = delete;
    MultiIndexHash& operator=(const MultiIndexHash&) = delete;

    KnnMatchResult query_knn(const std::uint8_t* queries, std::size_t n_queries, std::size_t k) const;
    RadiusMatchResult query_radius(const std::uint8_t* queries, std::size_t n_queries,
                                   std::size_t max_hamming) const;

    std::size_t size() const noexcept;
    std::size_t bytes_per_desc() const noexcept;
    std::size_t num_substrings() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class HNSWIndex {
public:
    HNSWIndex(std::size_t dim, DistanceKind metric = DistanceKind::l2,
              std::size_t M = 16, std::size_t ef_construction = 200,
              std::size_t ef_search = 64, std::uint64_t seed = 42);
    ~HNSWIndex();

    HNSWIndex(HNSWIndex&&) noexcept;
    HNSWIndex& operator=(HNSWIndex&&) noexcept;
    HNSWIndex(const HNSWIndex&) = delete;
    HNSWIndex& operator=(const HNSWIndex&) = delete;

    void add(const float* data, std::size_t n, std::size_t dim);
    void add(const double* data, std::size_t n, std::size_t dim);
    void add(const std::uint8_t* data, std::size_t n, std::size_t bytes_per_desc);

    void set_ef_search(std::size_t ef_search);
    std::size_t ef_search() const noexcept;

    KnnMatchResult query_knn(const float* queries, std::size_t n_queries, std::size_t k) const;
    KnnMatchResult query_knn(const double* queries, std::size_t n_queries, std::size_t k) const;
    KnnMatchResult query_knn(const std::uint8_t* queries, std::size_t n_queries, std::size_t k) const;

    std::size_t size() const noexcept;
    std::size_t dim() const noexcept;
    DistanceKind metric() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace slimcv::spatial
