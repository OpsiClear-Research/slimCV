#include "slimcv/spatial_index.hpp"
#include "slimcv/gpu_dispatch.hpp"
#include "slimcv/gpu_kernels.hpp"
#include "slimcv/runtime.hpp"
#include "slimcv/worker_scope.hpp"
#include "execution.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef SLIMCV_AVX2
namespace slimcv::simd {
float l2_sq_f32(const float* a, const float* b, std::size_t dim);
double l2_sq_f64(const double* a, const double* b, std::size_t dim);
float l1_f32(const float* a, const float* b, std::size_t dim);
float dot_f32(const float* a, const float* b, std::size_t dim);
void l2_sq_batch_f32(const float* queries, std::size_t n_q,
                     const float* database, std::size_t n_db,
                     std::size_t dim, float* out_dists);
void l1_batch_f32(const float* queries, std::size_t n_q,
                  const float* database, std::size_t n_db,
                  std::size_t dim, float* out_dists);
void dot_batch_f32(const float* queries, std::size_t n_q,
                   const float* database, std::size_t n_db,
                   std::size_t dim, float* out_dots);
std::uint32_t hamming_bytes_popcnt(const std::uint8_t* a, const std::uint8_t* b, std::size_t bytes);
void hamming_batch_popcnt(const std::uint8_t* queries, std::size_t n_q,
                          const std::uint8_t* database, std::size_t n_db,
                          std::size_t bytes, std::uint32_t* out_dists);
} // namespace slimcv::simd
#endif

namespace slimcv::spatial {
namespace {

struct Candidate {
    double dist = std::numeric_limits<double>::infinity();
    std::int64_t idx = -1;
};

struct BetterCandidate {
    bool operator()(const Candidate& a, const Candidate& b) const noexcept {
        return a.dist < b.dist || (a.dist == b.dist && a.idx < b.idx);
    }
};

struct WorseFirst {
    bool operator()(const Candidate& a, const Candidate& b) const noexcept {
        return a.dist > b.dist || (a.dist == b.dist && a.idx > b.idx);
    }
};

inline bool is_better(double da, std::int64_t ia, double db, std::int64_t ib) noexcept {
    return da < db || (da == db && ia < ib);
}

inline std::uint64_t load_u64_unaligned(const std::uint8_t* p) noexcept {
    std::uint64_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

template <typename T>
inline double scalar_l2_sq(const T* a, const T* b, std::size_t dim) noexcept {
    double acc = 0.0;
    for (std::size_t d = 0; d < dim; ++d) {
        const double diff = static_cast<double>(a[d]) - static_cast<double>(b[d]);
        acc += diff * diff;
    }
    return acc;
}

template <typename T>
inline double scalar_l1(const T* a, const T* b, std::size_t dim) noexcept {
    double acc = 0.0;
    for (std::size_t d = 0; d < dim; ++d) {
        acc += std::abs(static_cast<double>(a[d]) - static_cast<double>(b[d]));
    }
    return acc;
}

template <typename T>
inline double scalar_dot(const T* a, const T* b, std::size_t dim) noexcept {
    double acc = 0.0;
    for (std::size_t d = 0; d < dim; ++d) {
        acc += static_cast<double>(a[d]) * static_cast<double>(b[d]);
    }
    return acc;
}

inline std::uint32_t scalar_hamming_bytes(const std::uint8_t* a, const std::uint8_t* b, std::size_t bytes) noexcept {
    std::uint32_t dist = 0;
    std::size_t i = 0;
    for (; i + 8 <= bytes; i += 8) {
        const std::uint64_t x = load_u64_unaligned(a + i) ^ load_u64_unaligned(b + i);
        dist += static_cast<std::uint32_t>(std::popcount(x));
    }
    for (; i < bytes; ++i) {
        dist += static_cast<std::uint32_t>(std::popcount(static_cast<unsigned>(a[i] ^ b[i])));
    }
    return dist;
}

inline std::uint32_t compute_hamming(const std::uint8_t* a, const std::uint8_t* b,
                                     std::size_t bytes, bool use_avx2) noexcept {
#ifdef SLIMCV_AVX2
    if (use_avx2 && bytes >= 8) {
        return simd::hamming_bytes_popcnt(a, b, bytes);
    }
#else
    (void)use_avx2;
#endif
    return scalar_hamming_bytes(a, b, bytes);
}

inline double compute_l2_sq_f32(const float* a, const float* b, std::size_t dim, bool use_avx2) noexcept {
#ifdef SLIMCV_AVX2
    if (use_avx2 && dim >= 8) {
        return static_cast<double>(simd::l2_sq_f32(a, b, dim));
    }
#else
    (void)use_avx2;
#endif
    float acc = 0.0f;
    for (std::size_t d = 0; d < dim; ++d) {
        const float diff = a[d] - b[d];
        acc += diff * diff;
    }
    return static_cast<double>(acc);
}

inline double compute_l2_sq_f64(const double* a, const double* b, std::size_t dim, bool use_avx2) noexcept {
#ifdef SLIMCV_AVX2
    if (use_avx2 && dim >= 4) {
        return simd::l2_sq_f64(a, b, dim);
    }
#else
    (void)use_avx2;
#endif
    return scalar_l2_sq(a, b, dim);
}

inline double compute_l1_f32(const float* a, const float* b, std::size_t dim, bool use_avx2) noexcept {
#ifdef SLIMCV_AVX2
    if (use_avx2 && dim >= 8) {
        return static_cast<double>(simd::l1_f32(a, b, dim));
    }
#else
    (void)use_avx2;
#endif
    float acc = 0.0f;
    for (std::size_t d = 0; d < dim; ++d) {
        const float diff = a[d] - b[d];
        acc += diff < 0.0f ? -diff : diff;
    }
    return static_cast<double>(acc);
}

inline double compute_dot_f32(const float* a, const float* b, std::size_t dim, bool use_avx2) noexcept {
#ifdef SLIMCV_AVX2
    if (use_avx2 && dim >= 8) {
        return static_cast<double>(simd::dot_f32(a, b, dim));
    }
#else
    (void)use_avx2;
#endif
    float acc = 0.0f;
    for (std::size_t d = 0; d < dim; ++d) {
        acc += a[d] * b[d];
    }
    return static_cast<double>(acc);
}

template <typename T>
inline std::vector<double> compute_inv_norms(const T* data, std::size_t n, std::size_t dim) {
    std::vector<double> inv_norms(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        const double sq = scalar_dot(data + i * dim, data + i * dim, dim);
        if (sq > 0.0 && std::isfinite(sq)) {
            inv_norms[i] = 1.0 / std::sqrt(sq);
        }
    }
    return inv_norms;
}

inline double cosine_from_dot(double dot, double inv_a, double inv_b) noexcept {
    if (inv_a == 0.0 && inv_b == 0.0) return 0.0;
    if (inv_a == 0.0 || inv_b == 0.0) return 1.0;
    const double sim = std::clamp(dot * inv_a * inv_b, -1.0, 1.0);
    return 1.0 - sim;
}

inline void validate_float_metric(DistanceKind metric) {
    if (metric == DistanceKind::hamming) {
        throw std::invalid_argument("Hamming distance requires uint8 packed binary descriptors");
    }
}

template <typename T>
void compute_tile_float(const T* q_blk, std::size_t bq,
                        const T* db_blk, std::size_t bd,
                        std::size_t dim, DistanceKind metric,
                        bool use_avx2, double* out_tile,
                        std::vector<float>& f32_scratch) {
    if constexpr (std::is_same_v<T, float>) {
#ifdef SLIMCV_AVX2
        if (use_avx2 && dim >= 4) {
            f32_scratch.resize(bq * bd);
            if (metric == DistanceKind::l2 || metric == DistanceKind::l2_sq) {
                simd::l2_sq_batch_f32(q_blk, bq, db_blk, bd, dim, f32_scratch.data());
            } else if (metric == DistanceKind::l1) {
                simd::l1_batch_f32(q_blk, bq, db_blk, bd, dim, f32_scratch.data());
            } else {
                simd::dot_batch_f32(q_blk, bq, db_blk, bd, dim, f32_scratch.data());
            }
            for (std::size_t i = 0; i < bq * bd; ++i) {
                out_tile[i] = static_cast<double>(f32_scratch[i]);
            }
            return;
        }
#else
        (void)use_avx2;
        (void)f32_scratch;
#endif
    } else {
        (void)use_avx2;
        (void)f32_scratch;
    }

    for (std::size_t i = 0; i < bq; ++i) {
        const T* qi = q_blk + i * dim;
        double* row = out_tile + i * bd;
        for (std::size_t j = 0; j < bd; ++j) {
            const T* dj = db_blk + j * dim;
            if constexpr (std::is_same_v<T, float>) {
                if (metric == DistanceKind::l2 || metric == DistanceKind::l2_sq) {
                    row[j] = compute_l2_sq_f32(qi, dj, dim, false);
                } else if (metric == DistanceKind::l1) {
                    row[j] = compute_l1_f32(qi, dj, dim, false);
                } else {
                    row[j] = compute_dot_f32(qi, dj, dim, false);
                }
            } else {
                if (metric == DistanceKind::l2 || metric == DistanceKind::l2_sq) {
                    row[j] = compute_l2_sq_f64(qi, dj, dim, use_avx2);
                } else if (metric == DistanceKind::l1) {
                    row[j] = scalar_l1(qi, dj, dim);
                } else {
                    row[j] = scalar_dot(qi, dj, dim);
                }
            }
        }
    }
}

template <typename T>
KnnMatchResult knn_match_float_impl(const T* queries, std::size_t n_queries,
                                    const T* database, std::size_t n_db,
                                    std::size_t dim, std::size_t k,
                                    DistanceKind metric) {
    validate_float_metric(metric);
    KnnMatchResult res;
    res.queries = n_queries;
    res.k = k;
    if (n_queries == 0 || k == 0) {
        return res;
    }
    if (!queries) {
        throw std::invalid_argument("queries pointer must not be null when n_queries > 0");
    }
    const double inf = std::numeric_limits<double>::infinity();
    res.indices.assign(n_queries * k, -1);
    res.distances.assign(n_queries * k, inf);
    if (n_db == 0) {
        return res;
    }
    if (!database || dim == 0) {
        throw std::invalid_argument("database pointer and dim must be valid when n_db > 0");
    }

    if constexpr (std::is_same_v<T, float>) {
        if (k <= 64 && (metric == DistanceKind::l2 || metric == DistanceKind::l2_sq)) {
            const std::size_t pair_units = (n_queries > std::numeric_limits<std::size_t>::max() / n_db)
                ? std::numeric_limits<std::size_t>::max()
                : (n_queries * n_db);
            const auto gpu_backend = slimcv::gpu::select_gpu_backend(pair_units, 262144);
            if (gpu_backend != slimcv::gpu::GpuBackend::cpu) {
                const auto knn_metric = (metric == DistanceKind::l2)
                    ? pipeline::backend::KnnMetric::l2
                    : pipeline::backend::KnnMetric::l2_sq;
                const bool gpu_ok = (gpu_backend == slimcv::gpu::GpuBackend::cuda)
                    ? pipeline::backend::cuda_tiled_knn_l2_popcnt(
                          queries, n_queries, database, n_db, dim, k, knn_metric,
                          res.indices.data(), res.distances.data())
                    : pipeline::backend::vulkan_tiled_knn_l2_popcnt(
                          queries, n_queries, database, n_db, dim, k, knn_metric,
                          res.indices.data(), res.distances.data());
                if (gpu_ok) {
                    return res;
                }
                res.indices.assign(n_queries * k, -1);
                res.distances.assign(n_queries * k, inf);
            }
        }
    }

    const bool use_avx2 = has_avx2();
    std::vector<double> inv_q;
    std::vector<double> inv_db;
    if (metric == DistanceKind::cosine) {
        inv_q = compute_inv_norms(queries, n_queries, dim);
        inv_db = compute_inv_norms(database, n_db, dim);
    }

    constexpr std::size_t kTileQ = 32;
    constexpr std::size_t kTileD = 64;
    const std::size_t work_units = n_queries * n_db * dim;
    const int workers = detail::active_workers(work_units);

    detail::partition(n_queries, workers, [&](std::size_t q_begin, std::size_t q_end, std::size_t) {
        std::vector<double> tile(kTileQ * kTileD);
        std::vector<float> f32_scratch;
        std::vector<std::vector<Candidate>> heaps(kTileQ);
        for (auto& h : heaps) {
            if (k > 1) h.reserve(k);
        }

        for (std::size_t qb = q_begin; qb < q_end; qb += kTileQ) {
            const std::size_t bq = std::min(kTileQ, q_end - qb);
            std::vector<Candidate> best1(bq);
            if (k > 1) {
                for (std::size_t i = 0; i < bq; ++i) {
                    heaps[i].clear();
                }
            }

            for (std::size_t db = 0; db < n_db; db += kTileD) {
                const std::size_t bd = std::min(kTileD, n_db - db);
                compute_tile_float(queries + qb * dim, bq,
                                   database + db * dim, bd,
                                   dim, metric, use_avx2, tile.data(), f32_scratch);

                for (std::size_t i = 0; i < bq; ++i) {
                    const double* row = tile.data() + i * bd;
                    const double iq = (metric == DistanceKind::cosine) ? inv_q[qb + i] : 0.0;
                    if (k == 1) {
                        Candidate& b = best1[i];
                        for (std::size_t j = 0; j < bd; ++j) {
                            const double d = (metric == DistanceKind::cosine)
                                ? cosine_from_dot(row[j], iq, inv_db[db + j])
                                : row[j];
                            const std::int64_t idx = static_cast<std::int64_t>(db + j);
                            if (b.idx < 0 || is_better(d, idx, b.dist, b.idx)) {
                                b = {d, idx};
                            }
                        }
                    } else {
                        auto& h = heaps[i];
                        for (std::size_t j = 0; j < bd; ++j) {
                            const double d = (metric == DistanceKind::cosine)
                                ? cosine_from_dot(row[j], iq, inv_db[db + j])
                                : row[j];
                            const std::int64_t idx = static_cast<std::int64_t>(db + j);
                            if (h.size() < k) {
                                h.push_back({d, idx});
                                std::push_heap(h.begin(), h.end(), BetterCandidate{});
                            } else if (is_better(d, idx, h.front().dist, h.front().idx)) {
                                std::pop_heap(h.begin(), h.end(), BetterCandidate{});
                                h.back() = {d, idx};
                                std::push_heap(h.begin(), h.end(), BetterCandidate{});
                            }
                        }
                    }
                }
            }

            for (std::size_t i = 0; i < bq; ++i) {
                const std::size_t q_idx = qb + i;
                std::int64_t* out_idx = res.indices.data() + q_idx * k;
                double* out_dist = res.distances.data() + q_idx * k;
                if (k == 1) {
                    out_idx[0] = best1[i].idx;
                    out_dist[0] = (metric == DistanceKind::l2 && best1[i].idx >= 0)
                        ? std::sqrt(std::max(0.0, best1[i].dist))
                        : best1[i].dist;
                } else {
                    auto& h = heaps[i];
                    std::sort(h.begin(), h.end(), BetterCandidate{});
                    for (std::size_t c = 0; c < h.size(); ++c) {
                        out_idx[c] = h[c].idx;
                        out_dist[c] = (metric == DistanceKind::l2)
                            ? std::sqrt(std::max(0.0, h[c].dist))
                            : h[c].dist;
                    }
                }
            }
        }
    });

    return res;
}

template <typename T>
RadiusMatchResult radius_match_float_impl(const T* queries, std::size_t n_queries,
                                          const T* database, std::size_t n_db,
                                          std::size_t dim, double radius,
                                          DistanceKind metric) {
    validate_float_metric(metric);
    RadiusMatchResult res;
    res.queries = n_queries;
    res.offsets.assign(n_queries + 1, 0);
    if (n_queries == 0 || n_db == 0 || radius < 0.0 || std::isnan(radius)) {
        return res;
    }
    if (!queries || !database || dim == 0) {
        throw std::invalid_argument("queries, database, and dim must be valid when non-empty");
    }

    const double threshold = (metric == DistanceKind::l2) ? (radius * radius) : radius;
    const bool use_avx2 = has_avx2();
    std::vector<double> inv_q;
    std::vector<double> inv_db;
    if (metric == DistanceKind::cosine) {
        inv_q = compute_inv_norms(queries, n_queries, dim);
        inv_db = compute_inv_norms(database, n_db, dim);
    }

    std::vector<std::vector<Candidate>> per_query(n_queries);
    constexpr std::size_t kTileQ = 32;
    constexpr std::size_t kTileD = 64;
    const int workers = detail::active_workers(n_queries * n_db * dim);

    detail::partition(n_queries, workers, [&](std::size_t q_begin, std::size_t q_end, std::size_t) {
        std::vector<double> tile(kTileQ * kTileD);
        std::vector<float> f32_scratch;
        for (std::size_t qb = q_begin; qb < q_end; qb += kTileQ) {
            const std::size_t bq = std::min(kTileQ, q_end - qb);
            for (std::size_t db = 0; db < n_db; db += kTileD) {
                const std::size_t bd = std::min(kTileD, n_db - db);
                compute_tile_float(queries + qb * dim, bq,
                                   database + db * dim, bd,
                                   dim, metric, use_avx2, tile.data(), f32_scratch);
                for (std::size_t i = 0; i < bq; ++i) {
                    const double* row = tile.data() + i * bd;
                    const double iq = (metric == DistanceKind::cosine) ? inv_q[qb + i] : 0.0;
                    auto& hits = per_query[qb + i];
                    for (std::size_t j = 0; j < bd; ++j) {
                        const double raw = (metric == DistanceKind::cosine)
                            ? cosine_from_dot(row[j], iq, inv_db[db + j])
                            : row[j];
                        if (raw <= threshold) {
                            const double final_d = (metric == DistanceKind::l2)
                                ? std::sqrt(std::max(0.0, raw))
                                : raw;
                            if (metric != DistanceKind::l2 || final_d <= radius) {
                                hits.push_back({final_d, static_cast<std::int64_t>(db + j)});
                            }
                        }
                    }
                }
            }
            for (std::size_t i = 0; i < bq; ++i) {
                auto& hits = per_query[qb + i];
                std::sort(hits.begin(), hits.end(), BetterCandidate{});
            }
        }
    });

    std::size_t total = 0;
    for (std::size_t q = 0; q < n_queries; ++q) {
        total += per_query[q].size();
        res.offsets[q + 1] = total;
    }
    res.indices.resize(total);
    res.distances.resize(total);
    for (std::size_t q = 0; q < n_queries; ++q) {
        const std::size_t base = res.offsets[q];
        const auto& hits = per_query[q];
        for (std::size_t m = 0; m < hits.size(); ++m) {
            res.indices[base + m] = hits[m].idx;
            res.distances[base + m] = hits[m].dist;
        }
    }
    return res;
}

} // namespace

KnnMatchResult knn_match_bruteforce(
    const float* queries, std::size_t n_queries,
    const float* database, std::size_t n_db,
    std::size_t dim, std::size_t k,
    DistanceKind metric) {
    return knn_match_float_impl(queries, n_queries, database, n_db, dim, k, metric);
}

KnnMatchResult knn_match_bruteforce(
    const double* queries, std::size_t n_queries,
    const double* database, std::size_t n_db,
    std::size_t dim, std::size_t k,
    DistanceKind metric) {
    return knn_match_float_impl(queries, n_queries, database, n_db, dim, k, metric);
}

KnnMatchResult knn_match_bruteforce(
    const std::uint8_t* queries, std::size_t n_queries,
    const std::uint8_t* database, std::size_t n_db,
    std::size_t bytes_per_desc, std::size_t k,
    DistanceKind metric) {
    if (metric != DistanceKind::hamming) {
        throw std::invalid_argument("uint8 descriptors only support DistanceKind::hamming");
    }
    return knn_match_bruteforce_hamming(queries, n_queries, database, n_db, bytes_per_desc, k);
}

KnnMatchResult knn_match_bruteforce_hamming(
    const std::uint8_t* queries, std::size_t n_queries,
    const std::uint8_t* database, std::size_t n_db,
    std::size_t bytes_per_desc, std::size_t k) {
    KnnMatchResult res;
    res.queries = n_queries;
    res.k = k;
    if (n_queries == 0 || k == 0) {
        return res;
    }
    if (!queries) {
        throw std::invalid_argument("queries pointer must not be null when n_queries > 0");
    }
    res.indices.assign(n_queries * k, -1);
    res.distances.assign(n_queries * k, std::numeric_limits<double>::infinity());
    if (n_db == 0) {
        return res;
    }
    if (!database || bytes_per_desc == 0) {
        throw std::invalid_argument("database pointer and bytes_per_desc must be valid when n_db > 0");
    }

    if (k <= 64) {
        const std::size_t pair_units = (n_queries > std::numeric_limits<std::size_t>::max() / n_db)
            ? std::numeric_limits<std::size_t>::max()
            : (n_queries * n_db);
        const auto gpu_backend = slimcv::gpu::select_gpu_backend(pair_units, 262144);
        if (gpu_backend != slimcv::gpu::GpuBackend::cpu) {
            const bool gpu_ok = (gpu_backend == slimcv::gpu::GpuBackend::cuda)
                ? pipeline::backend::cuda_tiled_knn_l2_popcnt(
                      queries, n_queries, database, n_db, bytes_per_desc, k,
                      pipeline::backend::KnnMetric::hamming,
                      res.indices.data(), res.distances.data())
                : pipeline::backend::vulkan_tiled_knn_l2_popcnt(
                      queries, n_queries, database, n_db, bytes_per_desc, k,
                      pipeline::backend::KnnMetric::hamming,
                      res.indices.data(), res.distances.data());
            if (gpu_ok) {
                return res;
            }
            res.indices.assign(n_queries * k, -1);
            res.distances.assign(n_queries * k, std::numeric_limits<double>::infinity());
        }
    }

    const bool use_avx2 = has_avx2();
    constexpr std::size_t kTileQ = 32;
    constexpr std::size_t kTileD = 64;
    const int workers = detail::active_workers(n_queries * n_db * bytes_per_desc);

    detail::partition(n_queries, workers, [&](std::size_t q_begin, std::size_t q_end, std::size_t) {
        std::vector<std::uint32_t> tile(kTileQ * kTileD);
        std::vector<std::vector<Candidate>> heaps(kTileQ);
        for (auto& h : heaps) {
            if (k > 1) h.reserve(k);
        }

        for (std::size_t qb = q_begin; qb < q_end; qb += kTileQ) {
            const std::size_t bq = std::min(kTileQ, q_end - qb);
            std::vector<Candidate> best1(bq);
            if (k > 1) {
                for (std::size_t i = 0; i < bq; ++i) heaps[i].clear();
            }

            for (std::size_t db = 0; db < n_db; db += kTileD) {
                const std::size_t bd = std::min(kTileD, n_db - db);
#ifdef SLIMCV_AVX2
                if (use_avx2 && bytes_per_desc >= 8) {
                    simd::hamming_batch_popcnt(queries + qb * bytes_per_desc, bq,
                                               database + db * bytes_per_desc, bd,
                                               bytes_per_desc, tile.data());
                } else
#endif
                {
                    for (std::size_t i = 0; i < bq; ++i) {
                        const std::uint8_t* qi = queries + (qb + i) * bytes_per_desc;
                        std::uint32_t* row = tile.data() + i * bd;
                        for (std::size_t j = 0; j < bd; ++j) {
                            row[j] = scalar_hamming_bytes(qi, database + (db + j) * bytes_per_desc, bytes_per_desc);
                        }
                    }
                }

                for (std::size_t i = 0; i < bq; ++i) {
                    const std::uint32_t* row = tile.data() + i * bd;
                    if (k == 1) {
                        Candidate& b = best1[i];
                        for (std::size_t j = 0; j < bd; ++j) {
                            const double d = static_cast<double>(row[j]);
                            const std::int64_t idx = static_cast<std::int64_t>(db + j);
                            if (b.idx < 0 || is_better(d, idx, b.dist, b.idx)) {
                                b = {d, idx};
                            }
                        }
                    } else {
                        auto& h = heaps[i];
                        for (std::size_t j = 0; j < bd; ++j) {
                            const double d = static_cast<double>(row[j]);
                            const std::int64_t idx = static_cast<std::int64_t>(db + j);
                            if (h.size() < k) {
                                h.push_back({d, idx});
                                std::push_heap(h.begin(), h.end(), BetterCandidate{});
                            } else if (is_better(d, idx, h.front().dist, h.front().idx)) {
                                std::pop_heap(h.begin(), h.end(), BetterCandidate{});
                                h.back() = {d, idx};
                                std::push_heap(h.begin(), h.end(), BetterCandidate{});
                            }
                        }
                    }
                }
            }

            for (std::size_t i = 0; i < bq; ++i) {
                const std::size_t q_idx = qb + i;
                std::int64_t* out_idx = res.indices.data() + q_idx * k;
                double* out_dist = res.distances.data() + q_idx * k;
                if (k == 1) {
                    out_idx[0] = best1[i].idx;
                    out_dist[0] = best1[i].dist;
                } else {
                    auto& h = heaps[i];
                    std::sort(h.begin(), h.end(), BetterCandidate{});
                    for (std::size_t c = 0; c < h.size(); ++c) {
                        out_idx[c] = h[c].idx;
                        out_dist[c] = h[c].dist;
                    }
                }
            }
        }
    });

    return res;
}

RadiusMatchResult radius_match_bruteforce(
    const float* queries, std::size_t n_queries,
    const float* database, std::size_t n_db,
    std::size_t dim, double radius,
    DistanceKind metric) {
    return radius_match_float_impl(queries, n_queries, database, n_db, dim, radius, metric);
}

RadiusMatchResult radius_match_bruteforce(
    const double* queries, std::size_t n_queries,
    const double* database, std::size_t n_db,
    std::size_t dim, double radius,
    DistanceKind metric) {
    return radius_match_float_impl(queries, n_queries, database, n_db, dim, radius, metric);
}

RadiusMatchResult radius_match_bruteforce(
    const std::uint8_t* queries, std::size_t n_queries,
    const std::uint8_t* database, std::size_t n_db,
    std::size_t bytes_per_desc, double max_hamming,
    DistanceKind metric) {
    if (metric != DistanceKind::hamming) {
        throw std::invalid_argument("uint8 descriptors only support DistanceKind::hamming");
    }
    return radius_match_bruteforce_hamming(queries, n_queries, database, n_db, bytes_per_desc, max_hamming);
}

RadiusMatchResult radius_match_bruteforce_hamming(
    const std::uint8_t* queries, std::size_t n_queries,
    const std::uint8_t* database, std::size_t n_db,
    std::size_t bytes_per_desc, double max_hamming) {
    RadiusMatchResult res;
    res.queries = n_queries;
    res.offsets.assign(n_queries + 1, 0);
    if (n_queries == 0 || n_db == 0 || max_hamming < 0.0 || std::isnan(max_hamming)) {
        return res;
    }
    if (!queries || !database || bytes_per_desc == 0) {
        throw std::invalid_argument("queries, database, and bytes_per_desc must be valid when non-empty");
    }

    const bool use_avx2 = has_avx2();
    const double max_d = std::floor(max_hamming);
    std::vector<std::vector<Candidate>> per_query(n_queries);
    constexpr std::size_t kTileQ = 32;
    constexpr std::size_t kTileD = 64;
    const int workers = detail::active_workers(n_queries * n_db * bytes_per_desc);

    detail::partition(n_queries, workers, [&](std::size_t q_begin, std::size_t q_end, std::size_t) {
        std::vector<std::uint32_t> tile(kTileQ * kTileD);
        for (std::size_t qb = q_begin; qb < q_end; qb += kTileQ) {
            const std::size_t bq = std::min(kTileQ, q_end - qb);
            for (std::size_t db = 0; db < n_db; db += kTileD) {
                const std::size_t bd = std::min(kTileD, n_db - db);
#ifdef SLIMCV_AVX2
                if (use_avx2 && bytes_per_desc >= 8) {
                    simd::hamming_batch_popcnt(queries + qb * bytes_per_desc, bq,
                                               database + db * bytes_per_desc, bd,
                                               bytes_per_desc, tile.data());
                } else
#endif
                {
                    for (std::size_t i = 0; i < bq; ++i) {
                        const std::uint8_t* qi = queries + (qb + i) * bytes_per_desc;
                        std::uint32_t* row = tile.data() + i * bd;
                        for (std::size_t j = 0; j < bd; ++j) {
                            row[j] = scalar_hamming_bytes(qi, database + (db + j) * bytes_per_desc, bytes_per_desc);
                        }
                    }
                }
                for (std::size_t i = 0; i < bq; ++i) {
                    const std::uint32_t* row = tile.data() + i * bd;
                    auto& hits = per_query[qb + i];
                    for (std::size_t j = 0; j < bd; ++j) {
                        const double d = static_cast<double>(row[j]);
                        if (d <= max_d) {
                            hits.push_back({d, static_cast<std::int64_t>(db + j)});
                        }
                    }
                }
            }
            for (std::size_t i = 0; i < bq; ++i) {
                auto& hits = per_query[qb + i];
                std::sort(hits.begin(), hits.end(), BetterCandidate{});
            }
        }
    });

    std::size_t total = 0;
    for (std::size_t q = 0; q < n_queries; ++q) {
        total += per_query[q].size();
        res.offsets[q + 1] = total;
    }
    res.indices.resize(total);
    res.distances.resize(total);
    for (std::size_t q = 0; q < n_queries; ++q) {
        const std::size_t base = res.offsets[q];
        const auto& hits = per_query[q];
        for (std::size_t m = 0; m < hits.size(); ++m) {
            res.indices[base + m] = hits[m].idx;
            res.distances[base + m] = hits[m].dist;
        }
    }
    return res;
}

std::vector<RatioMatch> ratio_filter_matches(const KnnMatchResult& knn2, double ratio) {
    if (knn2.k < 2) {
        throw std::invalid_argument("ratio_filter_matches requires k >= 2");
    }
    if (!(ratio > 0.0) || std::isnan(ratio)) {
        throw std::invalid_argument("ratio must be a positive finite number");
    }
    std::vector<RatioMatch> out;
    out.reserve(knn2.queries);
    const std::size_t k = knn2.k;
    for (std::size_t q = 0; q < knn2.queries; ++q) {
        const std::int64_t idx0 = knn2.indices[q * k];
        const double d0 = knn2.distances[q * k];
        const std::int64_t idx1 = knn2.indices[q * k + 1];
        const double d1 = knn2.distances[q * k + 1];
        if (idx0 < 0 || !std::isfinite(d0)) continue;
        if (idx1 < 0 || !std::isfinite(d1)) {
            out.push_back({static_cast<std::int64_t>(q), idx0, d0});
            continue;
        }
        if (d0 < ratio * d1) {
            out.push_back({static_cast<std::int64_t>(q), idx0, d0});
        }
    }
    return out;
}

// ============================================================================
// KDTree
// ============================================================================

struct KDTree::Impl {
    struct Node {
        std::int32_t axis = -1;
        double split_val = 0.0;
        double left_max = 0.0;
        double right_min = 0.0;
        std::uint32_t left = 0;
        std::uint32_t right = 0;
    };

    std::size_t size = 0;
    std::size_t dim = 0;
    DistanceKind metric = DistanceKind::l2;
    std::size_t leaf_size = 16;
    bool is_f64 = false;

    std::vector<float> pts_f32;
    std::vector<double> pts_f64;
    std::vector<std::int64_t> orig_indices;
    std::vector<Node> nodes;
    std::vector<double> root_min;
    std::vector<double> root_max;

    template <typename T>
    void build_from(const T* data, std::size_t n, std::size_t d, DistanceKind m, std::size_t ls) {
        if (m != DistanceKind::l2 && m != DistanceKind::l2_sq && m != DistanceKind::l1) {
            throw std::invalid_argument("KDTree supports l2, l2_sq, and l1 metrics");
        }
        if (d == 0) {
            throw std::invalid_argument("KDTree dim must be > 0");
        }
        if (n > 0 && !data) {
            throw std::invalid_argument("KDTree data pointer must not be null when n > 0");
        }
        size = n;
        dim = d;
        metric = m;
        leaf_size = std::max<std::size_t>(1, ls);
        is_f64 = std::is_same_v<T, double>;

        if (n == 0) {
            return;
        }

        std::vector<std::uint32_t> perm(n);
        std::iota(perm.begin(), perm.end(), 0u);
        root_min.assign(dim, std::numeric_limits<double>::infinity());
        root_max.assign(dim, -std::numeric_limits<double>::infinity());
        for (std::size_t i = 0; i < n; ++i) {
            const T* row = data + i * dim;
            for (std::size_t ax = 0; ax < dim; ++ax) {
                const double v = static_cast<double>(row[ax]);
                if (v < root_min[ax]) root_min[ax] = v;
                if (v > root_max[ax]) root_max[ax] = v;
            }
        }

        nodes.reserve(std::max<std::size_t>(1, (2 * n) / leaf_size + 4));
        std::vector<double> bmin(dim), bmax(dim);

        auto build_node = [&](auto& self, std::uint32_t start, std::uint32_t end) -> std::uint32_t {
            const std::uint32_t node_id = static_cast<std::uint32_t>(nodes.size());
            nodes.emplace_back();

            if (end - start <= leaf_size) {
                nodes[node_id] = Node{-1, 0.0, 0.0, 0.0, start, end};
                return node_id;
            }

            std::fill(bmin.begin(), bmin.end(), std::numeric_limits<double>::infinity());
            std::fill(bmax.begin(), bmax.end(), -std::numeric_limits<double>::infinity());
            for (std::uint32_t p = start; p < end; ++p) {
                const T* row = data + static_cast<std::size_t>(perm[p]) * dim;
                for (std::size_t ax = 0; ax < dim; ++ax) {
                    const double v = static_cast<double>(row[ax]);
                    if (v < bmin[ax]) bmin[ax] = v;
                    if (v > bmax[ax]) bmax[ax] = v;
                }
            }

            std::size_t best_ax = 0;
            double best_spread = -1.0;
            for (std::size_t ax = 0; ax < dim; ++ax) {
                const double spread = bmax[ax] - bmin[ax];
                if (spread > best_spread) {
                    best_spread = spread;
                    best_ax = ax;
                }
            }
            if (!(best_spread > 0.0)) {
                nodes[node_id] = Node{-1, 0.0, 0.0, 0.0, start, end};
                return node_id;
            }

            const std::uint32_t mid = start + (end - start) / 2;
            std::nth_element(perm.begin() + start, perm.begin() + mid, perm.begin() + end,
                             [&](std::uint32_t a, std::uint32_t b) {
                                 const double va = static_cast<double>(data[static_cast<std::size_t>(a) * dim + best_ax]);
                                 const double vb = static_cast<double>(data[static_cast<std::size_t>(b) * dim + best_ax]);
                                 return va < vb || (va == vb && a < b);
                             });

            double lmax = -std::numeric_limits<double>::infinity();
            for (std::uint32_t p = start; p < mid; ++p) {
                const double v = static_cast<double>(data[static_cast<std::size_t>(perm[p]) * dim + best_ax]);
                if (v > lmax) lmax = v;
            }
            double rmin = std::numeric_limits<double>::infinity();
            for (std::uint32_t p = mid; p < end; ++p) {
                const double v = static_cast<double>(data[static_cast<std::size_t>(perm[p]) * dim + best_ax]);
                if (v < rmin) rmin = v;
            }
            const double split_v = 0.5 * (lmax + rmin);

            const std::uint32_t left_c = self(self, start, mid);
            const std::uint32_t right_c = self(self, mid, end);
            nodes[node_id] = Node{
                static_cast<std::int32_t>(best_ax),
                split_v,
                lmax,
                rmin,
                left_c,
                right_c,
            };
            return node_id;
        };

        build_node(build_node, 0u, static_cast<std::uint32_t>(n));

        orig_indices.resize(n);
        if constexpr (std::is_same_v<T, double>) {
            pts_f64.resize(n * dim);
            for (std::size_t i = 0; i < n; ++i) {
                orig_indices[i] = static_cast<std::int64_t>(perm[i]);
                std::memcpy(pts_f64.data() + i * dim, data + static_cast<std::size_t>(perm[i]) * dim, dim * sizeof(double));
            }
        } else {
            pts_f32.resize(n * dim);
            for (std::size_t i = 0; i < n; ++i) {
                orig_indices[i] = static_cast<std::int64_t>(perm[i]);
                std::memcpy(pts_f32.data() + i * dim, data + static_cast<std::size_t>(perm[i]) * dim, dim * sizeof(float));
            }
        }
    }

    inline double coord_box_dist(double qv, double lo, double hi) const noexcept {
        double d = 0.0;
        if (qv < lo) d = lo - qv;
        else if (qv > hi) d = qv - hi;
        else return 0.0;
        return (metric == DistanceKind::l1) ? d : (d * d);
    }

    template <typename QueryT>
    inline double leaf_point_dist(const QueryT* q, std::size_t leaf_pos, bool use_avx2) const noexcept {
        if (!is_f64) {
            const float* p = pts_f32.data() + leaf_pos * dim;
            if constexpr (std::is_same_v<QueryT, float>) {
                if (metric == DistanceKind::l1) return compute_l1_f32(q, p, dim, use_avx2);
                return compute_l2_sq_f32(q, p, dim, use_avx2);
            } else {
                double acc = 0.0;
                for (std::size_t ax = 0; ax < dim; ++ax) {
                    const double diff = q[ax] - static_cast<double>(p[ax]);
                    acc += (metric == DistanceKind::l1) ? std::abs(diff) : (diff * diff);
                }
                return acc;
            }
        } else {
            const double* p = pts_f64.data() + leaf_pos * dim;
            if constexpr (std::is_same_v<QueryT, double>) {
                if (metric == DistanceKind::l1) return scalar_l1(q, p, dim);
                return compute_l2_sq_f64(q, p, dim, use_avx2);
            } else {
                double acc = 0.0;
                for (std::size_t ax = 0; ax < dim; ++ax) {
                    const double diff = static_cast<double>(q[ax]) - p[ax];
                    acc += (metric == DistanceKind::l1) ? std::abs(diff) : (diff * diff);
                }
                return acc;
            }
        }
    }

    template <typename QueryT>
    KnnMatchResult query_knn_impl(const QueryT* queries, std::size_t n_queries, std::size_t k) const {
        KnnMatchResult res;
        res.queries = n_queries;
        res.k = k;
        if (n_queries == 0 || k == 0) return res;
        if (!queries) throw std::invalid_argument("queries pointer must not be null when n_queries > 0");
        res.indices.assign(n_queries * k, -1);
        res.distances.assign(n_queries * k, std::numeric_limits<double>::infinity());
        if (size == 0) return res;

        const bool use_avx2 = has_avx2();
        const int workers = detail::active_workers(n_queries * std::max<std::size_t>(dim, 16) * 32);

        detail::partition(n_queries, workers, [&](std::size_t q_begin, std::size_t q_end, std::size_t) {
            std::vector<double> box_min(dim), box_max(dim), rd_dim(dim);
            std::vector<Candidate> heap;
            heap.reserve(k);

            for (std::size_t qi = q_begin; qi < q_end; ++qi) {
                const QueryT* q = queries + qi * dim;
                heap.clear();
                double rd = 0.0;
                for (std::size_t ax = 0; ax < dim; ++ax) {
                    box_min[ax] = root_min[ax];
                    box_max[ax] = root_max[ax];
                    const double cd = coord_box_dist(static_cast<double>(q[ax]), box_min[ax], box_max[ax]);
                    rd_dim[ax] = cd;
                    rd += cd;
                }

                auto search = [&](auto& self, std::uint32_t nid) -> void {
                    const Node& nd = nodes[nid];
                    if (nd.axis < 0) {
                        for (std::uint32_t pos = nd.left; pos < nd.right; ++pos) {
                            const double d = leaf_point_dist(q, pos, use_avx2);
                            const std::int64_t orig = orig_indices[pos];
                            if (heap.size() < k) {
                                heap.push_back({d, orig});
                                std::push_heap(heap.begin(), heap.end(), BetterCandidate{});
                            } else if (is_better(d, orig, heap.front().dist, heap.front().idx)) {
                                std::pop_heap(heap.begin(), heap.end(), BetterCandidate{});
                                heap.back() = {d, orig};
                                std::push_heap(heap.begin(), heap.end(), BetterCandidate{});
                            }
                        }
                        return;
                    }

                    const std::size_t ax = static_cast<std::size_t>(nd.axis);
                    const double qv = static_cast<double>(q[ax]);
                    const double old_min = box_min[ax];
                    const double old_max = box_max[ax];
                    const double old_rd_dim = rd_dim[ax];
                    const double old_rd = rd;

                    const bool go_left = (qv <= nd.split_val);
                    const std::uint32_t near_c = go_left ? nd.left : nd.right;
                    const std::uint32_t far_c = go_left ? nd.right : nd.left;

                    const double near_min = go_left ? old_min : nd.right_min;
                    const double near_max = go_left ? nd.left_max : old_max;
                    const double near_dim = coord_box_dist(qv, near_min, near_max);
                    box_min[ax] = near_min;
                    box_max[ax] = near_max;
                    rd_dim[ax] = near_dim;
                    rd = std::max(0.0, old_rd - old_rd_dim + near_dim);
                    self(self, near_c);

                    const double far_min = go_left ? nd.right_min : old_min;
                    const double far_max = go_left ? old_max : nd.left_max;
                    const double far_dim = coord_box_dist(qv, far_min, far_max);
                    const double rd_far = std::max(0.0, old_rd - old_rd_dim + far_dim);

                    if (heap.size() < k || rd_far * (1.0 - 1e-12) <= heap.front().dist) {
                        box_min[ax] = far_min;
                        box_max[ax] = far_max;
                        rd_dim[ax] = far_dim;
                        rd = rd_far;
                        self(self, far_c);
                    }

                    box_min[ax] = old_min;
                    box_max[ax] = old_max;
                    rd_dim[ax] = old_rd_dim;
                    rd = old_rd;
                };

                search(search, 0u);
                std::sort(heap.begin(), heap.end(), BetterCandidate{});
                std::int64_t* out_i = res.indices.data() + qi * k;
                double* out_d = res.distances.data() + qi * k;
                for (std::size_t c = 0; c < heap.size(); ++c) {
                    out_i[c] = heap[c].idx;
                    out_d[c] = (metric == DistanceKind::l2)
                        ? std::sqrt(std::max(0.0, heap[c].dist))
                        : heap[c].dist;
                }
            }
        });
        return res;
    }

    template <typename QueryT>
    RadiusMatchResult query_radius_impl(const QueryT* queries, std::size_t n_queries, double radius) const {
        RadiusMatchResult res;
        res.queries = n_queries;
        res.offsets.assign(n_queries + 1, 0);
        if (n_queries == 0 || size == 0 || radius < 0.0 || std::isnan(radius)) return res;
        if (!queries) throw std::invalid_argument("queries pointer must not be null when n_queries > 0");

        const double threshold = (metric == DistanceKind::l2) ? (radius * radius) : radius;
        const bool use_avx2 = has_avx2();
        std::vector<std::vector<Candidate>> per_query(n_queries);
        const int workers = detail::active_workers(n_queries * std::max<std::size_t>(dim, 16) * 32);

        detail::partition(n_queries, workers, [&](std::size_t q_begin, std::size_t q_end, std::size_t) {
            std::vector<double> box_min(dim), box_max(dim), rd_dim(dim);
            for (std::size_t qi = q_begin; qi < q_end; ++qi) {
                const QueryT* q = queries + qi * dim;
                auto& hits = per_query[qi];
                double rd = 0.0;
                for (std::size_t ax = 0; ax < dim; ++ax) {
                    box_min[ax] = root_min[ax];
                    box_max[ax] = root_max[ax];
                    const double cd = coord_box_dist(static_cast<double>(q[ax]), box_min[ax], box_max[ax]);
                    rd_dim[ax] = cd;
                    rd += cd;
                }
                if (rd * (1.0 - 1e-12) > threshold) continue;

                auto search = [&](auto& self, std::uint32_t nid) -> void {
                    const Node& nd = nodes[nid];
                    if (nd.axis < 0) {
                        for (std::uint32_t pos = nd.left; pos < nd.right; ++pos) {
                            const double raw = leaf_point_dist(q, pos, use_avx2);
                            if (raw <= threshold) {
                                const double final_d = (metric == DistanceKind::l2)
                                    ? std::sqrt(std::max(0.0, raw))
                                    : raw;
                                if (metric != DistanceKind::l2 || final_d <= radius) {
                                    hits.push_back({final_d, orig_indices[pos]});
                                }
                            }
                        }
                        return;
                    }

                    const std::size_t ax = static_cast<std::size_t>(nd.axis);
                    const double qv = static_cast<double>(q[ax]);
                    const double old_min = box_min[ax];
                    const double old_max = box_max[ax];
                    const double old_rd_dim = rd_dim[ax];
                    const double old_rd = rd;

                    const bool go_left = (qv <= nd.split_val);
                    const std::uint32_t near_c = go_left ? nd.left : nd.right;
                    const std::uint32_t far_c = go_left ? nd.right : nd.left;

                    const double near_min = go_left ? old_min : nd.right_min;
                    const double near_max = go_left ? nd.left_max : old_max;
                    const double near_dim = coord_box_dist(qv, near_min, near_max);
                    const double rd_near = std::max(0.0, old_rd - old_rd_dim + near_dim);
                    if (rd_near * (1.0 - 1e-12) <= threshold) {
                        box_min[ax] = near_min;
                        box_max[ax] = near_max;
                        rd_dim[ax] = near_dim;
                        rd = rd_near;
                        self(self, near_c);
                    }

                    const double far_min = go_left ? nd.right_min : old_min;
                    const double far_max = go_left ? old_max : nd.left_max;
                    const double far_dim = coord_box_dist(qv, far_min, far_max);
                    const double rd_far = std::max(0.0, old_rd - old_rd_dim + far_dim);
                    if (rd_far * (1.0 - 1e-12) <= threshold) {
                        box_min[ax] = far_min;
                        box_max[ax] = far_max;
                        rd_dim[ax] = far_dim;
                        rd = rd_far;
                        self(self, far_c);
                    }

                    box_min[ax] = old_min;
                    box_max[ax] = old_max;
                    rd_dim[ax] = old_rd_dim;
                    rd = old_rd;
                };

                search(search, 0u);
                std::sort(hits.begin(), hits.end(), BetterCandidate{});
            }
        });

        std::size_t total = 0;
        for (std::size_t q = 0; q < n_queries; ++q) {
            total += per_query[q].size();
            res.offsets[q + 1] = total;
        }
        res.indices.resize(total);
        res.distances.resize(total);
        for (std::size_t q = 0; q < n_queries; ++q) {
            const std::size_t base = res.offsets[q];
            const auto& hits = per_query[q];
            for (std::size_t m = 0; m < hits.size(); ++m) {
                res.indices[base + m] = hits[m].idx;
                res.distances[base + m] = hits[m].dist;
            }
        }
        return res;
    }
};

KDTree::KDTree(const float* data, std::size_t n, std::size_t dim, DistanceKind metric, std::size_t leaf_size)
    : impl_(std::make_unique<Impl>()) {
    impl_->build_from(data, n, dim, metric, leaf_size);
}

KDTree::KDTree(const double* data, std::size_t n, std::size_t dim, DistanceKind metric, std::size_t leaf_size)
    : impl_(std::make_unique<Impl>()) {
    impl_->build_from(data, n, dim, metric, leaf_size);
}

KDTree::~KDTree() = default;
KDTree::KDTree(KDTree&&) noexcept = default;
KDTree& KDTree::operator=(KDTree&&) noexcept = default;

KnnMatchResult KDTree::query_knn(const float* queries, std::size_t n_queries, std::size_t k) const {
    return impl_->query_knn_impl(queries, n_queries, k);
}

KnnMatchResult KDTree::query_knn(const double* queries, std::size_t n_queries, std::size_t k) const {
    return impl_->query_knn_impl(queries, n_queries, k);
}

RadiusMatchResult KDTree::query_radius(const float* queries, std::size_t n_queries, double radius) const {
    return impl_->query_radius_impl(queries, n_queries, radius);
}

RadiusMatchResult KDTree::query_radius(const double* queries, std::size_t n_queries, double radius) const {
    return impl_->query_radius_impl(queries, n_queries, radius);
}

std::size_t KDTree::size() const noexcept { return impl_->size; }
std::size_t KDTree::dim() const noexcept { return impl_->dim; }
DistanceKind KDTree::metric() const noexcept { return impl_->metric; }

// ============================================================================
// MultiIndexHash (Norouzi-Punjani-Fleet exact MIH)
// ============================================================================

namespace {

inline std::uint16_t extract_substring(const std::uint8_t* desc, std::size_t bit_off, std::size_t bit_len) noexcept {
    const std::size_t byte_idx = bit_off >> 3;
    const std::size_t shift = bit_off & 7;
    std::uint32_t word = static_cast<std::uint32_t>(desc[byte_idx]);
    if (shift + bit_len > 8) {
        word |= static_cast<std::uint32_t>(desc[byte_idx + 1]) << 8;
    }
    if (shift + bit_len > 16) {
        word |= static_cast<std::uint32_t>(desc[byte_idx + 2]) << 16;
    }
    const std::uint32_t mask = (std::uint32_t{1} << bit_len) - 1u;
    return static_cast<std::uint16_t>((word >> shift) & mask);
}

inline std::size_t binom_capped(std::size_t n, std::size_t k, std::size_t cap) noexcept {
    if (k > n) return 0;
    if (k == 0 || k == n) return 1;
    if (k > n - k) k = n - k;
    std::size_t res = 1;
    for (std::size_t i = 1; i <= k; ++i) {
        if (res > cap / (n - k + i) * i + 1) return cap + 1;
        res = (res * (n - k + i)) / i;
        if (res > cap) return cap + 1;
    }
    return res;
}

} // namespace

struct MultiIndexHash::Impl {
    struct Table {
        std::size_t bit_offset = 0;
        std::size_t bit_len = 0;
        std::vector<std::uint32_t> offsets;
        std::vector<std::uint32_t> entries;
    };

    std::size_t n_db = 0;
    std::size_t bytes = 0;
    std::size_t m = 0;
    std::vector<std::uint8_t> db_data;
    std::vector<Table> tables;

    void build(const std::uint8_t* data, std::size_t n, std::size_t bytes_per_desc, std::size_t num_substrings) {
        if (bytes_per_desc == 0) {
            throw std::invalid_argument("MultiIndexHash bytes_per_desc must be > 0");
        }
        if (n > 0 && !data) {
            throw std::invalid_argument("MultiIndexHash data pointer must not be null when n > 0");
        }

        n_db = n;
        bytes = bytes_per_desc;
        const std::size_t total_bits = bytes_per_desc * 8;

        if (num_substrings > 0) {
            m = std::min(num_substrings, total_bits);
            const std::size_t min_m = (total_bits + 15) / 16;
            if (m < min_m) m = min_m;
        } else {
            const std::size_t target_s = (n <= 1)
                ? std::min<std::size_t>(total_bits, 8)
                : std::clamp<std::size_t>(
                    static_cast<std::size_t>(std::floor(std::log2(static_cast<double>(n)))),
                    std::min<std::size_t>(total_bits, 8),
                    std::min<std::size_t>(total_bits, 16));
            m = (total_bits + target_s - 1) / target_s;
            m = std::max<std::size_t>(m, (total_bits + 15) / 16);
        }

        if (n == 0) {
            return;
        }

        db_data.assign(data, data + n * bytes_per_desc);
        tables.resize(m);
        const std::size_t base_len = total_bits / m;
        const std::size_t rem = total_bits % m;
        std::size_t bit_cursor = 0;

        for (std::size_t t = 0; t < m; ++t) {
            Table& tbl = tables[t];
            tbl.bit_offset = bit_cursor;
            tbl.bit_len = base_len + (t < rem ? 1 : 0);
            bit_cursor += tbl.bit_len;

            const std::size_t num_buckets = std::size_t{1} << tbl.bit_len;
            tbl.offsets.assign(num_buckets + 1, 0u);
            for (std::size_t i = 0; i < n; ++i) {
                const std::uint16_t code = extract_substring(db_data.data() + i * bytes, tbl.bit_offset, tbl.bit_len);
                ++tbl.offsets[static_cast<std::size_t>(code) + 1];
            }
            for (std::size_t b = 0; b < num_buckets; ++b) {
                tbl.offsets[b + 1] += tbl.offsets[b];
            }
            std::vector<std::uint32_t> write_pos = tbl.offsets;
            tbl.entries.resize(n);
            for (std::size_t i = 0; i < n; ++i) {
                const std::uint16_t code = extract_substring(db_data.data() + i * bytes, tbl.bit_offset, tbl.bit_len);
                tbl.entries[write_pos[code]++] = static_cast<std::uint32_t>(i);
            }
        }
    }

    template <typename Fn>
    void probe_exact_hamming(std::size_t table_idx, std::uint16_t base_code, std::size_t d, Fn&& fn) const {
        const Table& tbl = tables[table_idx];
        const std::size_t s = tbl.bit_len;
        if (d > s) return;

        auto visit_bucket = [&](std::uint32_t code) {
            const std::uint32_t b_start = tbl.offsets[code];
            const std::uint32_t b_end = tbl.offsets[code + 1];
            for (std::uint32_t pos = b_start; pos < b_end; ++pos) {
                fn(tbl.entries[pos]);
            }
        };

        if (d == 0) {
            visit_bucket(base_code);
            return;
        }
        if (d == 1) {
            for (std::size_t b = 0; b < s; ++b) {
                visit_bucket(base_code ^ (std::uint32_t{1} << b));
            }
            return;
        }
        if (d == 2) {
            for (std::size_t b0 = 0; b0 < s; ++b0) {
                const std::uint32_t c0 = base_code ^ (std::uint32_t{1} << b0);
                for (std::size_t b1 = b0 + 1; b1 < s; ++b1) {
                    visit_bucket(c0 ^ (std::uint32_t{1} << b1));
                }
            }
            return;
        }

        // Gosper's hack for all d-bit masks within s bits.
        std::uint32_t comb = (std::uint32_t{1} << d) - 1u;
        const std::uint32_t limit = std::uint32_t{1} << s;
        while (comb < limit) {
            visit_bucket(base_code ^ comb);
            const std::uint32_t c = comb & (~comb + 1u);
            const std::uint32_t r = comb + c;
            comb = (((r ^ comb) >> 2) / c) | r;
        }
    }
};

MultiIndexHash::MultiIndexHash(const std::uint8_t* data, std::size_t n,
                               std::size_t bytes_per_desc, std::size_t num_substrings)
    : impl_(std::make_unique<Impl>()) {
    impl_->build(data, n, bytes_per_desc, num_substrings);
}

MultiIndexHash::~MultiIndexHash() = default;
MultiIndexHash::MultiIndexHash(MultiIndexHash&&) noexcept = default;
MultiIndexHash& MultiIndexHash::operator=(MultiIndexHash&&) noexcept = default;

KnnMatchResult MultiIndexHash::query_knn(const std::uint8_t* queries, std::size_t n_queries, std::size_t k) const {
    KnnMatchResult res;
    res.queries = n_queries;
    res.k = k;
    if (n_queries == 0 || k == 0) return res;
    if (!queries) throw std::invalid_argument("queries pointer must not be null when n_queries > 0");
    res.indices.assign(n_queries * k, -1);
    res.distances.assign(n_queries * k, std::numeric_limits<double>::infinity());
    if (impl_->n_db == 0) return res;

    const std::size_t n_db = impl_->n_db;
    const std::size_t bytes = impl_->bytes;
    const std::size_t m = impl_->m;
    const std::size_t total_bits = bytes * 8;
    const bool use_avx2 = has_avx2();
    const int workers = detail::active_workers(n_queries * std::min<std::size_t>(n_db, 4096) * bytes);

    detail::partition(n_queries, workers, [&](std::size_t q_begin, std::size_t q_end, std::size_t) {
        std::vector<std::uint32_t> seen(n_db, 0u);
        std::uint32_t stamp = 0;
        std::vector<Candidate> heap;
        heap.reserve(k);
        std::vector<std::uint16_t> q_codes(m);

        for (std::size_t qi = q_begin; qi < q_end; ++qi) {
            const std::uint8_t* q = queries + qi * bytes;
            if (++stamp == 0) {
                std::fill(seen.begin(), seen.end(), 0u);
                stamp = 1;
            }
            heap.clear();
            for (std::size_t t = 0; t < m; ++t) {
                q_codes[t] = extract_substring(q, impl_->tables[t].bit_offset, impl_->tables[t].bit_len);
            }

            auto consider = [&](std::uint32_t db_idx) {
                if (seen[db_idx] == stamp) return;
                seen[db_idx] = stamp;
                const double d = static_cast<double>(
                    compute_hamming(q, impl_->db_data.data() + static_cast<std::size_t>(db_idx) * bytes, bytes, use_avx2));
                const std::int64_t idx = static_cast<std::int64_t>(db_idx);
                if (heap.size() < k) {
                    heap.push_back({d, idx});
                    std::push_heap(heap.begin(), heap.end(), BetterCandidate{});
                } else if (is_better(d, idx, heap.front().dist, heap.front().idx)) {
                    std::pop_heap(heap.begin(), heap.end(), BetterCandidate{});
                    heap.back() = {d, idx};
                    std::push_heap(heap.begin(), heap.end(), BetterCandidate{});
                }
            };

            const std::size_t probe_limit = std::max<std::size_t>(64, n_db / 4);
            for (std::size_t r = 0; r <= total_bits; ++r) {
                if (heap.size() == k && heap.front().dist < static_cast<double>(r)) {
                    break;
                }
                const std::size_t a = r / m;
                const std::size_t c = r % m;
                const std::size_t probes = binom_capped(impl_->tables[c].bit_len, a, probe_limit);
                if (probes > probe_limit) {
                    for (std::uint32_t j = 0; j < static_cast<std::uint32_t>(n_db); ++j) {
                        consider(j);
                    }
                    break;
                }
                impl_->probe_exact_hamming(c, q_codes[c], a, consider);
            }

            std::sort(heap.begin(), heap.end(), BetterCandidate{});
            std::int64_t* out_i = res.indices.data() + qi * k;
            double* out_d = res.distances.data() + qi * k;
            for (std::size_t i = 0; i < heap.size(); ++i) {
                out_i[i] = heap[i].idx;
                out_d[i] = heap[i].dist;
            }
        }
    });

    return res;
}

RadiusMatchResult MultiIndexHash::query_radius(const std::uint8_t* queries, std::size_t n_queries,
                                               std::size_t max_hamming) const {
    RadiusMatchResult res;
    res.queries = n_queries;
    res.offsets.assign(n_queries + 1, 0);
    if (n_queries == 0 || impl_->n_db == 0) return res;
    if (!queries) throw std::invalid_argument("queries pointer must not be null when n_queries > 0");

    const std::size_t n_db = impl_->n_db;
    const std::size_t bytes = impl_->bytes;
    const std::size_t m = impl_->m;
    const std::size_t total_bits = bytes * 8;
    const bool use_avx2 = has_avx2();

    if (max_hamming >= total_bits) {
        return radius_match_bruteforce_hamming(queries, n_queries, impl_->db_data.data(), n_db,
                                               bytes, static_cast<double>(max_hamming));
    }

    const std::size_t a = max_hamming / m;
    const std::size_t c = max_hamming % m;
    const std::size_t probe_limit = std::max<std::size_t>(64, n_db / 2);
    std::size_t est_probes = 0;
    for (std::size_t t = 0; t < m; ++t) {
        const std::size_t max_sub_d = (t <= c) ? a : (a > 0 ? a - 1 : 0);
        if (t > c && a == 0) continue;
        for (std::size_t d = 0; d <= max_sub_d; ++d) {
            est_probes += binom_capped(impl_->tables[t].bit_len, d, probe_limit);
            if (est_probes > probe_limit) break;
        }
        if (est_probes > probe_limit) break;
    }

    if (est_probes > probe_limit) {
        return radius_match_bruteforce_hamming(queries, n_queries, impl_->db_data.data(), n_db,
                                               bytes, static_cast<double>(max_hamming));
    }

    std::vector<std::vector<Candidate>> per_query(n_queries);
    const int workers = detail::active_workers(n_queries * std::min<std::size_t>(n_db, 4096) * bytes);

    detail::partition(n_queries, workers, [&](std::size_t q_begin, std::size_t q_end, std::size_t) {
        std::vector<std::uint32_t> seen(n_db, 0u);
        std::uint32_t stamp = 0;
        for (std::size_t qi = q_begin; qi < q_end; ++qi) {
            const std::uint8_t* q = queries + qi * bytes;
            if (++stamp == 0) {
                std::fill(seen.begin(), seen.end(), 0u);
                stamp = 1;
            }
            auto& hits = per_query[qi];
            auto consider = [&](std::uint32_t db_idx) {
                if (seen[db_idx] == stamp) return;
                seen[db_idx] = stamp;
                const std::uint32_t d = compute_hamming(
                    q, impl_->db_data.data() + static_cast<std::size_t>(db_idx) * bytes, bytes, use_avx2);
                if (d <= max_hamming) {
                    hits.push_back({static_cast<double>(d), static_cast<std::int64_t>(db_idx)});
                }
            };

            for (std::size_t t = 0; t < m; ++t) {
                if (t > c && a == 0) continue;
                const std::size_t max_sub_d = (t <= c) ? a : (a - 1);
                const std::uint16_t q_code = extract_substring(q, impl_->tables[t].bit_offset, impl_->tables[t].bit_len);
                for (std::size_t d = 0; d <= max_sub_d; ++d) {
                    impl_->probe_exact_hamming(t, q_code, d, consider);
                }
            }
            std::sort(hits.begin(), hits.end(), BetterCandidate{});
        }
    });

    std::size_t total = 0;
    for (std::size_t q = 0; q < n_queries; ++q) {
        total += per_query[q].size();
        res.offsets[q + 1] = total;
    }
    res.indices.resize(total);
    res.distances.resize(total);
    for (std::size_t q = 0; q < n_queries; ++q) {
        const std::size_t base = res.offsets[q];
        const auto& hits = per_query[q];
        for (std::size_t i = 0; i < hits.size(); ++i) {
            res.indices[base + i] = hits[i].idx;
            res.distances[base + i] = hits[i].dist;
        }
    }
    return res;
}

std::size_t MultiIndexHash::size() const noexcept { return impl_->n_db; }
std::size_t MultiIndexHash::bytes_per_desc() const noexcept { return impl_->bytes; }
std::size_t MultiIndexHash::num_substrings() const noexcept { return impl_->m; }

// ============================================================================
// HNSWIndex (Malkov & Yashunin 2018)
// ============================================================================

struct HNSWIndex::Impl {
    std::size_t dim = 0;
    DistanceKind metric = DistanceKind::l2;
    std::size_t M = 16;
    std::size_t M_max0 = 32;
    std::size_t ef_construction = 200;
    std::size_t ef_search = 64;
    double mL = 0.0;
    std::mt19937_64 rng;

    bool is_f64 = false;
    std::size_t count = 0;
    std::vector<float> data_f32;
    std::vector<double> data_f64;
    std::vector<std::uint8_t> data_u8;
    std::vector<double> inv_norms;

    std::int32_t entry_point = -1;
    int max_level = -1;
    std::vector<int> node_levels;
    std::vector<std::vector<std::vector<std::int32_t>>> adj;

    std::vector<std::uint32_t> add_visited;
    std::uint32_t add_stamp = 0;

    Impl(std::size_t d, DistanceKind m, std::size_t M_in, std::size_t ef_c, std::size_t ef_s, std::uint64_t seed)
        : dim(d),
          metric(m),
          M(std::max<std::size_t>(2, M_in)),
          M_max0(2 * std::max<std::size_t>(2, M_in)),
          ef_construction(std::max<std::size_t>(1, ef_c)),
          ef_search(std::max<std::size_t>(1, ef_s)),
          mL(1.0 / std::log(static_cast<double>(std::max<std::size_t>(2, M_in)))),
          rng(seed) {
        if (dim == 0) {
            throw std::invalid_argument("HNSWIndex dim must be > 0");
        }
    }

    int random_level() {
        std::uniform_real_distribution<double> dist(1e-12, 1.0);
        const double r = dist(rng);
        const int lvl = static_cast<int>(-std::log(r) * mL);
        return std::min(lvl, 32);
    }

    inline double eval_node_dist(std::int32_t a, std::int32_t b, bool use_avx2) const noexcept {
        const std::size_t ia = static_cast<std::size_t>(a);
        const std::size_t ib = static_cast<std::size_t>(b);
        if (metric == DistanceKind::hamming) {
            return static_cast<double>(
                compute_hamming(data_u8.data() + ia * dim, data_u8.data() + ib * dim, dim, use_avx2));
        }
        if (!is_f64) {
            const float* pa = data_f32.data() + ia * dim;
            const float* pb = data_f32.data() + ib * dim;
            if (metric == DistanceKind::l2 || metric == DistanceKind::l2_sq) return compute_l2_sq_f32(pa, pb, dim, use_avx2);
            if (metric == DistanceKind::l1) return compute_l1_f32(pa, pb, dim, use_avx2);
            return cosine_from_dot(compute_dot_f32(pa, pb, dim, use_avx2), inv_norms[ia], inv_norms[ib]);
        } else {
            const double* pa = data_f64.data() + ia * dim;
            const double* pb = data_f64.data() + ib * dim;
            if (metric == DistanceKind::l2 || metric == DistanceKind::l2_sq) return compute_l2_sq_f64(pa, pb, dim, use_avx2);
            if (metric == DistanceKind::l1) return scalar_l1(pa, pb, dim);
            return cosine_from_dot(scalar_dot(pa, pb, dim), inv_norms[ia], inv_norms[ib]);
        }
    }

    template <typename QueryT>
    inline double eval_query_dist(const QueryT* q, double q_inv_norm, std::int32_t b, bool use_avx2) const noexcept {
        const std::size_t ib = static_cast<std::size_t>(b);
        if constexpr (std::is_same_v<QueryT, std::uint8_t>) {
            return static_cast<double>(compute_hamming(q, data_u8.data() + ib * dim, dim, use_avx2));
        } else {
            if (!is_f64) {
                const float* pb = data_f32.data() + ib * dim;
                if constexpr (std::is_same_v<QueryT, float>) {
                    if (metric == DistanceKind::l2 || metric == DistanceKind::l2_sq) return compute_l2_sq_f32(q, pb, dim, use_avx2);
                    if (metric == DistanceKind::l1) return compute_l1_f32(q, pb, dim, use_avx2);
                    return cosine_from_dot(compute_dot_f32(q, pb, dim, use_avx2), q_inv_norm, inv_norms[ib]);
                } else {
                    double acc = 0.0;
                    for (std::size_t d = 0; d < dim; ++d) {
                        const double qv = static_cast<double>(q[d]);
                        const double pv = static_cast<double>(pb[d]);
                        if (metric == DistanceKind::l2 || metric == DistanceKind::l2_sq) acc += (qv - pv) * (qv - pv);
                        else if (metric == DistanceKind::l1) acc += std::abs(qv - pv);
                        else acc += qv * pv;
                    }
                    return (metric == DistanceKind::cosine) ? cosine_from_dot(acc, q_inv_norm, inv_norms[ib]) : acc;
                }
            } else {
                const double* pb = data_f64.data() + ib * dim;
                if constexpr (std::is_same_v<QueryT, double>) {
                    if (metric == DistanceKind::l2 || metric == DistanceKind::l2_sq) return compute_l2_sq_f64(q, pb, dim, use_avx2);
                    if (metric == DistanceKind::l1) return scalar_l1(q, pb, dim);
                    return cosine_from_dot(scalar_dot(q, pb, dim), q_inv_norm, inv_norms[ib]);
                } else {
                    double acc = 0.0;
                    for (std::size_t d = 0; d < dim; ++d) {
                        const double qv = static_cast<double>(q[d]);
                        const double pv = pb[d];
                        if (metric == DistanceKind::l2 || metric == DistanceKind::l2_sq) acc += (qv - pv) * (qv - pv);
                        else if (metric == DistanceKind::l1) acc += std::abs(qv - pv);
                        else acc += qv * pv;
                    }
                    return (metric == DistanceKind::cosine) ? cosine_from_dot(acc, q_inv_norm, inv_norms[ib]) : acc;
                }
            }
        }
    }

    template <typename QueryT>
    std::int32_t greedy_search_layer(const QueryT* q, double q_inv_norm, std::int32_t curr_ep,
                                     double& curr_dist, int level, bool use_avx2) const {
        bool changed = true;
        while (changed) {
            changed = false;
            const auto& neighbors = adj[static_cast<std::size_t>(curr_ep)][static_cast<std::size_t>(level)];
            for (std::int32_t nb : neighbors) {
                const double d = eval_query_dist(q, q_inv_norm, nb, use_avx2);
                if (is_better(d, nb, curr_dist, curr_ep)) {
                    curr_dist = d;
                    curr_ep = nb;
                    changed = true;
                }
            }
        }
        return curr_ep;
    }

    template <typename QueryT>
    std::vector<Candidate> search_layer(const QueryT* q, double q_inv_norm, std::int32_t ep,
                                        std::size_t ef, int level,
                                        std::vector<std::uint32_t>& visited, std::uint32_t& stamp,
                                        bool use_avx2) const {
        if (visited.size() < count) visited.resize(count, 0u);
        if (++stamp == 0) {
            std::fill(visited.begin(), visited.end(), 0u);
            stamp = 1;
        }

        const double ep_d = eval_query_dist(q, q_inv_norm, ep, use_avx2);
        visited[static_cast<std::size_t>(ep)] = stamp;

        std::priority_queue<Candidate, std::vector<Candidate>, WorseFirst> candidates;
        std::priority_queue<Candidate, std::vector<Candidate>, BetterCandidate> top_results;
        candidates.push({ep_d, ep});
        top_results.push({ep_d, ep});

        while (!candidates.empty()) {
            const Candidate c = candidates.top();
            candidates.pop();
            const Candidate& worst = top_results.top();
            if (top_results.size() >= ef && !is_better(c.dist, c.idx, worst.dist, worst.idx)) {
                break;
            }
            const auto& neighbors = adj[static_cast<std::size_t>(c.idx)][static_cast<std::size_t>(level)];
            for (std::int32_t nb : neighbors) {
                const std::size_t unb = static_cast<std::size_t>(nb);
                if (visited[unb] == stamp) continue;
                visited[unb] = stamp;
                const double d = eval_query_dist(q, q_inv_norm, nb, use_avx2);
                if (top_results.size() < ef || is_better(d, nb, top_results.top().dist, top_results.top().idx)) {
                    candidates.push({d, nb});
                    top_results.push({d, nb});
                    if (top_results.size() > ef) {
                        top_results.pop();
                    }
                }
            }
        }

        std::vector<Candidate> out;
        out.reserve(top_results.size());
        while (!top_results.empty()) {
            out.push_back(top_results.top());
            top_results.pop();
        }
        std::sort(out.begin(), out.end(), BetterCandidate{});
        return out;
    }

    std::vector<std::int32_t> select_neighbors_heuristic(const std::vector<Candidate>& cands,
                                                         std::size_t max_conn,
                                                         bool use_avx2) const {
        std::vector<std::int32_t> selected;
        selected.reserve(max_conn);
        std::vector<std::int32_t> discarded;
        discarded.reserve(cands.size());

        for (const Candidate& cand : cands) {
            if (selected.size() >= max_conn) break;
            const std::int32_t cid = static_cast<std::int32_t>(cand.idx);
            bool good = true;
            for (std::int32_t sid : selected) {
                if (eval_node_dist(cid, sid, use_avx2) < cand.dist) {
                    good = false;
                    break;
                }
            }
            if (good) {
                selected.push_back(cid);
            } else {
                discarded.push_back(cid);
            }
        }
        for (std::int32_t did : discarded) {
            if (selected.size() >= max_conn) break;
            selected.push_back(did);
        }
        return selected;
    }

    template <typename T>
    void append_storage(const T* data, std::size_t n, std::size_t d) {
        if (d != dim) {
            throw std::invalid_argument("HNSWIndex::add dim mismatch");
        }
        if (n == 0) return;
        if (!data) {
            throw std::invalid_argument("HNSWIndex::add null data pointer");
        }

        if constexpr (std::is_same_v<T, std::uint8_t>) {
            if (metric != DistanceKind::hamming) {
                throw std::invalid_argument("uint8 data requires DistanceKind::hamming");
            }
            data_u8.insert(data_u8.end(), data, data + n * dim);
        } else {
            if (metric == DistanceKind::hamming) {
                throw std::invalid_argument("DistanceKind::hamming requires uint8 descriptors");
            }
            if constexpr (std::is_same_v<T, double>) {
                if (!is_f64 && count > 0) {
                    data_f64.resize(count * dim);
                    for (std::size_t i = 0; i < count * dim; ++i) {
                        data_f64[i] = static_cast<double>(data_f32[i]);
                    }
                    data_f32.clear();
                    data_f32.shrink_to_fit();
                }
                is_f64 = true;
                data_f64.insert(data_f64.end(), data, data + n * dim);
            } else {
                if (is_f64) {
                    const std::size_t old_sz = data_f64.size();
                    data_f64.resize(old_sz + n * dim);
                    for (std::size_t i = 0; i < n * dim; ++i) {
                        data_f64[old_sz + i] = static_cast<double>(data[i]);
                    }
                } else {
                    data_f32.insert(data_f32.end(), data, data + n * dim);
                }
            }
            if (metric == DistanceKind::cosine) {
                const auto new_norms = compute_inv_norms(data, n, dim);
                inv_norms.insert(inv_norms.end(), new_norms.begin(), new_norms.end());
            }
        }
    }

    template <typename T>
    void add_impl(const T* data, std::size_t n, std::size_t d) {
        append_storage(data, n, d);
        if (n == 0) return;

        const std::size_t start_id = count;
        const std::size_t new_count = count + n;
        count = new_count;
        node_levels.resize(new_count);
        adj.resize(new_count);
        add_visited.resize(new_count, 0u);
        const bool use_avx2 = has_avx2();

        for (std::size_t offset = 0; offset < n; ++offset) {
            const std::int32_t id = static_cast<std::int32_t>(start_id + offset);
            const int level = random_level();
            node_levels[static_cast<std::size_t>(id)] = level;
            adj[static_cast<std::size_t>(id)].resize(static_cast<std::size_t>(level) + 1);

            if (entry_point < 0) {
                entry_point = id;
                max_level = level;
                continue;
            }

            const T* q_ptr = data + offset * dim;
            const double q_inv_norm = (metric == DistanceKind::cosine)
                ? inv_norms[static_cast<std::size_t>(id)] : 0.0;

            std::int32_t curr_ep = entry_point;
            double curr_dist = eval_query_dist(q_ptr, q_inv_norm, curr_ep, use_avx2);
            for (int lc = max_level; lc > level; --lc) {
                curr_ep = greedy_search_layer(q_ptr, q_inv_norm, curr_ep, curr_dist, lc, use_avx2);
            }

            const int top_connect = std::min(level, max_level);
            for (int lc = top_connect; lc >= 0; --lc) {
                const auto cands = search_layer(q_ptr, q_inv_norm, curr_ep, ef_construction, lc,
                                                add_visited, add_stamp, use_avx2);
                const std::size_t max_conn = (lc == 0) ? M_max0 : M;
                auto selected = select_neighbors_heuristic(cands, max_conn, use_avx2);
                adj[static_cast<std::size_t>(id)][static_cast<std::size_t>(lc)] = selected;

                for (std::int32_t nb : selected) {
                    auto& nb_adj = adj[static_cast<std::size_t>(nb)][static_cast<std::size_t>(lc)];
                    nb_adj.push_back(id);
                    if (nb_adj.size() > max_conn) {
                        std::vector<Candidate> nb_cands;
                        nb_cands.reserve(nb_adj.size());
                        for (std::int32_t x : nb_adj) {
                            nb_cands.push_back({eval_node_dist(nb, x, use_avx2), x});
                        }
                        std::sort(nb_cands.begin(), nb_cands.end(), BetterCandidate{});
                        nb_adj = select_neighbors_heuristic(nb_cands, max_conn, use_avx2);
                    }
                }
                if (!cands.empty()) {
                    curr_ep = static_cast<std::int32_t>(cands[0].idx);
                }
            }

            if (level > max_level) {
                entry_point = id;
                max_level = level;
            }
        }
    }

    template <typename QueryT>
    KnnMatchResult query_knn_impl(const QueryT* queries, std::size_t n_queries, std::size_t k) const {
        if constexpr (std::is_same_v<QueryT, std::uint8_t>) {
            if (metric != DistanceKind::hamming) {
                throw std::invalid_argument("uint8 queries require DistanceKind::hamming");
            }
        } else {
            if (metric == DistanceKind::hamming) {
                throw std::invalid_argument("DistanceKind::hamming requires uint8 queries");
            }
        }

        KnnMatchResult res;
        res.queries = n_queries;
        res.k = k;
        if (n_queries == 0 || k == 0) return res;
        if (!queries) throw std::invalid_argument("queries pointer must not be null when n_queries > 0");
        res.indices.assign(n_queries * k, -1);
        res.distances.assign(n_queries * k, std::numeric_limits<double>::infinity());
        if (count == 0 || entry_point < 0) return res;

        std::vector<double> q_inv_norms;
        if constexpr (!std::is_same_v<QueryT, std::uint8_t>) {
            if (metric == DistanceKind::cosine) {
                q_inv_norms = compute_inv_norms(queries, n_queries, dim);
            }
        }

        const std::size_t ef = std::max(ef_search, k);
        const bool use_avx2 = has_avx2();
        const int workers = detail::active_workers(n_queries * ef * std::max<std::size_t>(dim, 8));

        detail::partition(n_queries, workers, [&](std::size_t q_begin, std::size_t q_end, std::size_t) {
            std::vector<std::uint32_t> visited(count, 0u);
            std::uint32_t stamp = 0;

            for (std::size_t qi = q_begin; qi < q_end; ++qi) {
                const QueryT* q = queries + qi * dim;
                double q_inv = 0.0;
                if constexpr (!std::is_same_v<QueryT, std::uint8_t>) {
                    if (metric == DistanceKind::cosine) q_inv = q_inv_norms[qi];
                }

                std::int32_t curr_ep = entry_point;
                double curr_dist = eval_query_dist(q, q_inv, curr_ep, use_avx2);
                for (int lc = max_level; lc >= 1; --lc) {
                    curr_ep = greedy_search_layer(q, q_inv, curr_ep, curr_dist, lc, use_avx2);
                }

                const auto cands = search_layer(q, q_inv, curr_ep, ef, 0, visited, stamp, use_avx2);
                const std::size_t take = std::min(k, cands.size());
                std::int64_t* out_i = res.indices.data() + qi * k;
                double* out_d = res.distances.data() + qi * k;
                for (std::size_t c = 0; c < take; ++c) {
                    out_i[c] = cands[c].idx;
                    out_d[c] = (metric == DistanceKind::l2)
                        ? std::sqrt(std::max(0.0, cands[c].dist))
                        : cands[c].dist;
                }
            }
        });

        return res;
    }
};

HNSWIndex::HNSWIndex(std::size_t dim, DistanceKind metric, std::size_t M,
                     std::size_t ef_construction, std::size_t ef_search, std::uint64_t seed)
    : impl_(std::make_unique<Impl>(dim, metric, M, ef_construction, ef_search, seed)) {}

HNSWIndex::~HNSWIndex() = default;
HNSWIndex::HNSWIndex(HNSWIndex&&) noexcept = default;
HNSWIndex& HNSWIndex::operator=(HNSWIndex&&) noexcept = default;

void HNSWIndex::add(const float* data, std::size_t n, std::size_t dim) {
    impl_->add_impl(data, n, dim);
}

void HNSWIndex::add(const double* data, std::size_t n, std::size_t dim) {
    impl_->add_impl(data, n, dim);
}

void HNSWIndex::add(const std::uint8_t* data, std::size_t n, std::size_t bytes_per_desc) {
    impl_->add_impl(data, n, bytes_per_desc);
}

void HNSWIndex::set_ef_search(std::size_t ef_search) {
    if (ef_search == 0) {
        throw std::invalid_argument("ef_search must be >= 1");
    }
    impl_->ef_search = ef_search;
}

std::size_t HNSWIndex::ef_search() const noexcept { return impl_->ef_search; }

KnnMatchResult HNSWIndex::query_knn(const float* queries, std::size_t n_queries, std::size_t k) const {
    return impl_->query_knn_impl(queries, n_queries, k);
}

KnnMatchResult HNSWIndex::query_knn(const double* queries, std::size_t n_queries, std::size_t k) const {
    return impl_->query_knn_impl(queries, n_queries, k);
}

KnnMatchResult HNSWIndex::query_knn(const std::uint8_t* queries, std::size_t n_queries, std::size_t k) const {
    return impl_->query_knn_impl(queries, n_queries, k);
}

std::size_t HNSWIndex::size() const noexcept { return impl_->count; }
std::size_t HNSWIndex::dim() const noexcept { return impl_->dim; }
DistanceKind HNSWIndex::metric() const noexcept { return impl_->metric; }

} // namespace slimcv::spatial
