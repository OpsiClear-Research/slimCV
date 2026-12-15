#include "slimcv/vision3d.hpp"

#include "execution.hpp"
#include "slimcv/linalg.hpp"
#include "slimcv/runtime.hpp"
#include "slimcv/spatial_index.hpp"
#include "slimcv/worker_scope.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <queue>
#include <stdexcept>
#include <utility>
#include <vector>

namespace slimcv::vision3d {
namespace {

inline bool is_finite_point(const double* p) noexcept {
    return std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]);
}

inline std::uint64_t splitmix64(std::uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline std::uint64_t split_by_3_21bit(std::uint32_t a) noexcept {
    std::uint64_t x = static_cast<std::uint64_t>(a) & 0x1fffffULL;
    x = (x | (x << 32)) & 0x1f00000000ffffULL;
    x = (x | (x << 16)) & 0x1f0000ff0000ffULL;
    x = (x | (x << 8))  & 0x100f00f00f00f00fULL;
    x = (x | (x << 4))  & 0x10c30c30c30c30c3ULL;
    x = (x | (x << 2))  & 0x1249249249249249ULL;
    return x;
}

inline std::uint64_t voxel_hash64(std::int64_t ix, std::int64_t iy, std::int64_t iz) noexcept {
    constexpr std::int64_t kMin21 = -(1LL << 20);
    constexpr std::int64_t kMax21 = (1LL << 20) - 1LL;
    if (ix >= kMin21 && ix <= kMax21 &&
        iy >= kMin21 && iy <= kMax21 &&
        iz >= kMin21 && iz <= kMax21) {
        const std::uint32_t ux = static_cast<std::uint32_t>(ix - kMin21);
        const std::uint32_t uy = static_cast<std::uint32_t>(iy - kMin21);
        const std::uint32_t uz = static_cast<std::uint32_t>(iz - kMin21);
        const std::uint64_t morton =
            split_by_3_21bit(ux) |
            (split_by_3_21bit(uy) << 1) |
            (split_by_3_21bit(uz) << 2);
        return splitmix64(morton);
    }
    std::uint64_t h = splitmix64(static_cast<std::uint64_t>(ix));
    h = splitmix64(h ^ static_cast<std::uint64_t>(iy));
    h = splitmix64(h ^ static_cast<std::uint64_t>(iz));
    return h;
}

struct VoxelKey {
    std::int64_t ix = 0;
    std::int64_t iy = 0;
    std::int64_t iz = 0;
    std::uint64_t hash = 0;
    bool valid = false;
};

struct VoxelSlot {
    std::int64_t ix = 0;
    std::int64_t iy = 0;
    std::int64_t iz = 0;
    std::uint64_t hash = 0;
    std::size_t voxel_idx = std::numeric_limits<std::size_t>::max();
};

struct ShardOut {
    std::vector<double> points;
    std::vector<double> normals;
    std::vector<double> colors;
    std::size_t count = 0;
};

void reduce_voxel_shard(
    const std::size_t* pt_indices,
    std::size_t n_indices,
    const VoxelKey* keys,
    const double* points,
    const double* normals,
    const double* colors,
    std::size_t color_dim,
    ShardOut& out) {
    out.points.clear();
    out.normals.clear();
    out.colors.clear();
    out.count = 0;
    if (n_indices == 0) return;

    const std::size_t cap = std::bit_ceil(std::max<std::size_t>(16, n_indices * 2));
    const std::size_t mask = cap - 1;
    std::vector<VoxelSlot> table(cap);
    std::vector<std::size_t> counts;
    counts.reserve(n_indices / 2 + 1);
    out.points.reserve((n_indices / 2 + 1) * 3);
    if (normals) out.normals.reserve((n_indices / 2 + 1) * 3);
    if (colors) out.colors.reserve((n_indices / 2 + 1) * color_dim);

    constexpr std::size_t kEmpty = std::numeric_limits<std::size_t>::max();
    for (std::size_t idx_pos = 0; idx_pos < n_indices; ++idx_pos) {
        const std::size_t pi = pt_indices[idx_pos];
        const VoxelKey& key = keys[pi];
        std::size_t slot = static_cast<std::size_t>(key.hash) & mask;
        std::size_t vid = kEmpty;
        while (true) {
            VoxelSlot& s = table[slot];
            if (s.voxel_idx == kEmpty) {
                vid = out.count++;
                s.ix = key.ix;
                s.iy = key.iy;
                s.iz = key.iz;
                s.hash = key.hash;
                s.voxel_idx = vid;
                counts.push_back(1);
                const double* p = points + pi * 3;
                out.points.push_back(p[0]);
                out.points.push_back(p[1]);
                out.points.push_back(p[2]);
                if (normals) {
                    const double* nm = normals + pi * 3;
                    if (is_finite_point(nm)) {
                        out.normals.push_back(nm[0]);
                        out.normals.push_back(nm[1]);
                        out.normals.push_back(nm[2]);
                    } else {
                        out.normals.push_back(0.0);
                        out.normals.push_back(0.0);
                        out.normals.push_back(0.0);
                    }
                }
                if (colors) {
                    const double* cl = colors + pi * color_dim;
                    for (std::size_t c = 0; c < color_dim; ++c) {
                        out.colors.push_back(cl[c]);
                    }
                }
                break;
            }
            if (s.hash == key.hash && s.ix == key.ix && s.iy == key.iy && s.iz == key.iz) {
                vid = s.voxel_idx;
                counts[vid] += 1;
                const double* p = points + pi * 3;
                out.points[vid * 3 + 0] += p[0];
                out.points[vid * 3 + 1] += p[1];
                out.points[vid * 3 + 2] += p[2];
                if (normals) {
                    const double* nm = normals + pi * 3;
                    if (is_finite_point(nm)) {
                        out.normals[vid * 3 + 0] += nm[0];
                        out.normals[vid * 3 + 1] += nm[1];
                        out.normals[vid * 3 + 2] += nm[2];
                    }
                }
                if (colors) {
                    const double* cl = colors + pi * color_dim;
                    for (std::size_t c = 0; c < color_dim; ++c) {
                        out.colors[vid * color_dim + c] += cl[c];
                    }
                }
                break;
            }
            slot = (slot + 1) & mask;
        }
    }

    for (std::size_t v = 0; v < out.count; ++v) {
        const double inv_cnt = 1.0 / static_cast<double>(counts[v]);
        out.points[v * 3 + 0] *= inv_cnt;
        out.points[v * 3 + 1] *= inv_cnt;
        out.points[v * 3 + 2] *= inv_cnt;
        if (normals) {
            double nx = out.normals[v * 3 + 0];
            double ny = out.normals[v * 3 + 1];
            double nz = out.normals[v * 3 + 2];
            const double len = std::sqrt(nx * nx + ny * ny + nz * nz);
            if (len > 0.0 && std::isfinite(len)) {
                const double inv_len = 1.0 / len;
                out.normals[v * 3 + 0] = nx * inv_len;
                out.normals[v * 3 + 1] = ny * inv_len;
                out.normals[v * 3 + 2] = nz * inv_len;
            } else {
                out.normals[v * 3 + 0] = 0.0;
                out.normals[v * 3 + 1] = 0.0;
                out.normals[v * 3 + 2] = 0.0;
            }
        }
        if (colors) {
            for (std::size_t c = 0; c < color_dim; ++c) {
                out.colors[v * color_dim + c] *= inv_cnt;
            }
        }
    }
}

void collect_finite_points(
    const double* points, std::size_t n_points,
    std::vector<double>& out_pts,
    std::vector<std::size_t>& out_orig_idx,
    bool& all_finite) {
    all_finite = true;
    for (std::size_t i = 0; i < n_points; ++i) {
        if (!is_finite_point(points + i * 3)) {
            all_finite = false;
            break;
        }
    }
    if (all_finite) return;
    out_pts.reserve(n_points * 3);
    out_orig_idx.reserve(n_points);
    for (std::size_t i = 0; i < n_points; ++i) {
        const double* p = points + i * 3;
        if (is_finite_point(p)) {
            out_pts.push_back(p[0]);
            out_pts.push_back(p[1]);
            out_pts.push_back(p[2]);
            out_orig_idx.push_back(i);
        }
    }
}

void orient_normals_mst(
    const double* pts,
    std::size_t n,
    const slimcv::spatial::KnnMatchResult& knn,
    std::vector<double>& normals) {
    if (n == 0) return;

    // Build undirected Riemannian graph over kNN neighborhood.
    std::vector<std::vector<std::size_t>> adj(n);
    const std::size_t k = knn.k;
    for (std::size_t u = 0; u < n; ++u) {
        for (std::size_t j = 0; j < k; ++j) {
            const std::int64_t raw_v = knn.indices[u * k + j];
            if (raw_v < 0) continue;
            const std::size_t v = static_cast<std::size_t>(raw_v);
            if (v == u || v >= n) continue;
            adj[u].push_back(v);
            adj[v].push_back(u);
        }
    }

    struct HeapEdge {
        double cost;
        std::size_t u;
        std::size_t v;
        bool operator>(const HeapEdge& o) const noexcept {
            if (cost != o.cost) return cost > o.cost;
            if (u != o.u) return u > o.u;
            return v > o.v;
        }
    };

    std::vector<std::uint8_t> visited(n, 0);
    std::priority_queue<HeapEdge, std::vector<HeapEdge>, std::greater<HeapEdge>> pq;

    auto edge_cost = [&](std::size_t u, std::size_t v) noexcept {
        const double* nu = normals.data() + u * 3;
        const double* nv = normals.data() + v * 3;
        const double d = std::abs(nu[0] * nv[0] + nu[1] * nv[1] + nu[2] * nv[2]);
        return std::max(0.0, 1.0 - std::min(1.0, d));
    };

    while (true) {
        // Find unvisited seed with maximum z (tie-break y, x, smallest index).
        std::size_t root = n;
        for (std::size_t i = 0; i < n; ++i) {
            if (visited[i]) continue;
            if (root == n) {
                root = i;
                continue;
            }
            const double* pi = pts + i * 3;
            const double* pr = pts + root * 3;
            if (pi[2] > pr[2] ||
                (pi[2] == pr[2] && (pi[1] > pr[1] || (pi[1] == pr[1] && pi[0] > pr[0])))) {
                root = i;
            }
        }
        if (root == n) break;

        visited[root] = 1;
        double* nr = normals.data() + root * 3;
        if (std::abs(nr[2]) >= 1e-12) {
            if (nr[2] < 0.0) { nr[0] = -nr[0]; nr[1] = -nr[1]; nr[2] = -nr[2]; }
        } else if (std::abs(nr[1]) >= 1e-12) {
            if (nr[1] < 0.0) { nr[0] = -nr[0]; nr[1] = -nr[1]; nr[2] = -nr[2]; }
        } else if (nr[0] < 0.0) {
            nr[0] = -nr[0]; nr[1] = -nr[1]; nr[2] = -nr[2];
        }

        for (std::size_t nb_idx : adj[root]) {
            if (!visited[nb_idx]) {
                pq.push({edge_cost(root, nb_idx), root, nb_idx});
            }
        }

        while (!pq.empty()) {
            const HeapEdge e = pq.top();
            pq.pop();
            if (visited[e.v]) continue;
            visited[e.v] = 1;

            const double* nu = normals.data() + e.u * 3;
            double* nv = normals.data() + e.v * 3;
            const double dot = nu[0] * nv[0] + nu[1] * nv[1] + nu[2] * nv[2];
            if (dot < 0.0) {
                nv[0] = -nv[0];
                nv[1] = -nv[1];
                nv[2] = -nv[2];
            }

            for (std::size_t nb_idx : adj[e.v]) {
                if (!visited[nb_idx]) {
                    pq.push({edge_cost(e.v, nb_idx), e.v, nb_idx});
                }
            }
        }
    }
}

}  // namespace

VoxelDownsampleResult voxel_downsample(
    const double* points, std::size_t n_points,
    double voxel_size,
    const double* normals,
    const double* colors, std::size_t color_dim) {
    if (!(voxel_size > 0.0) || !std::isfinite(voxel_size)) {
        throw std::invalid_argument("voxel_size must be positive and finite");
    }
    if (colors != nullptr && color_dim == 0) {
        throw std::invalid_argument("color_dim must be >= 1 when colors are provided");
    }
    if (n_points > 0 && points == nullptr) {
        throw std::invalid_argument("points pointer must not be null when n_points > 0");
    }

    VoxelDownsampleResult res;
    res.color_dim = (colors != nullptr) ? color_dim : 0;
    if (n_points == 0) return res;

    const double inv_voxel = 1.0 / voxel_size;
    constexpr double kMaxCoord = 9e15;
    const std::size_t num_shards = (n_points >= 4096) ? 64 : 1;
    const std::size_t shard_mask = num_shards - 1;

    const int workers_pass1 = detail::active_workers(n_points * 8);
    const std::size_t wcount = static_cast<std::size_t>(std::max(1, workers_pass1));

    std::vector<VoxelKey> keys(n_points);
    std::vector<std::size_t> local_hist(wcount * num_shards, 0);

    detail::partition(n_points, workers_pass1, [&](std::size_t begin, std::size_t end, std::size_t tid) {
        std::size_t* hist = local_hist.data() + tid * num_shards;
        for (std::size_t i = begin; i < end; ++i) {
            const double* p = points + i * 3;
            if (!is_finite_point(p)) continue;
            const double sx = std::floor(p[0] * inv_voxel);
            const double sy = std::floor(p[1] * inv_voxel);
            const double sz = std::floor(p[2] * inv_voxel);
            if (!std::isfinite(sx) || !std::isfinite(sy) || !std::isfinite(sz) ||
                std::abs(sx) > kMaxCoord || std::abs(sy) > kMaxCoord || std::abs(sz) > kMaxCoord) {
                continue;
            }
            const std::int64_t ix = static_cast<std::int64_t>(sx);
            const std::int64_t iy = static_cast<std::int64_t>(sy);
            const std::int64_t iz = static_cast<std::int64_t>(sz);
            const std::uint64_t h = voxel_hash64(ix, iy, iz);
            keys[i] = {ix, iy, iz, h, true};
            const std::size_t s = static_cast<std::size_t>(h >> 58) & shard_mask;
            hist[s] += 1;
        }
    });

    // Prefix sums ordered by [shard][worker] so each shard keeps strictly ascending point indices.
    std::vector<std::size_t> shard_offsets(num_shards + 1, 0);
    std::vector<std::size_t> write_offsets(wcount * num_shards, 0);
    std::size_t running = 0;
    for (std::size_t s = 0; s < num_shards; ++s) {
        shard_offsets[s] = running;
        for (std::size_t t = 0; t < wcount; ++t) {
            write_offsets[t * num_shards + s] = running;
            running += local_hist[t * num_shards + s];
        }
    }
    shard_offsets[num_shards] = running;
    if (running == 0) return res;

    std::vector<std::size_t> scattered_indices(running);
    detail::partition(n_points, workers_pass1, [&](std::size_t begin, std::size_t end, std::size_t tid) {
        std::vector<std::size_t> cursor(num_shards);
        for (std::size_t s = 0; s < num_shards; ++s) {
            cursor[s] = write_offsets[tid * num_shards + s];
        }
        for (std::size_t i = begin; i < end; ++i) {
            if (!keys[i].valid) continue;
            const std::size_t s = static_cast<std::size_t>(keys[i].hash >> 58) & shard_mask;
            scattered_indices[cursor[s]++] = i;
        }
    });

    std::vector<ShardOut> shards(num_shards);
    const int workers_pass2 = (num_shards > 1) ? detail::active_workers(n_points * 16) : 1;
    detail::partition(num_shards, workers_pass2, [&](std::size_t s_begin, std::size_t s_end, std::size_t) {
        for (std::size_t s = s_begin; s < s_end; ++s) {
            const std::size_t off = shard_offsets[s];
            const std::size_t cnt = shard_offsets[s + 1] - off;
            reduce_voxel_shard(
                scattered_indices.data() + off, cnt,
                keys.data(), points, normals, colors, res.color_dim,
                shards[s]);
        }
    });

    if (num_shards == 1) {
        res.count = shards[0].count;
        res.points = std::move(shards[0].points);
        res.normals = std::move(shards[0].normals);
        res.colors = std::move(shards[0].colors);
        return res;
    }

    std::vector<std::size_t> out_offsets(num_shards + 1, 0);
    for (std::size_t s = 0; s < num_shards; ++s) {
        out_offsets[s + 1] = out_offsets[s] + shards[s].count;
    }
    res.count = out_offsets[num_shards];
    res.points.resize(res.count * 3);
    if (normals) res.normals.resize(res.count * 3);
    if (colors) res.colors.resize(res.count * res.color_dim);

    for (std::size_t s = 0; s < num_shards; ++s) {
        const std::size_t cnt = shards[s].count;
        if (cnt == 0) continue;
        const std::size_t base = out_offsets[s];
        std::memcpy(res.points.data() + base * 3, shards[s].points.data(), cnt * 3 * sizeof(double));
        if (normals) {
            std::memcpy(res.normals.data() + base * 3, shards[s].normals.data(), cnt * 3 * sizeof(double));
        }
        if (colors) {
            std::memcpy(res.colors.data() + base * res.color_dim,
                        shards[s].colors.data(), cnt * res.color_dim * sizeof(double));
        }
    }
    return res;
}

OutlierRemovalResult remove_statistical_outliers(
    const double* points, std::size_t n_points,
    std::size_t nb_neighbors,
    double std_ratio) {
    if (nb_neighbors == 0) {
        throw std::invalid_argument("nb_neighbors must be >= 1");
    }
    if (std_ratio < 0.0 || !std::isfinite(std_ratio)) {
        throw std::invalid_argument("std_ratio must be finite and >= 0");
    }
    if (n_points > 0 && points == nullptr) {
        throw std::invalid_argument("points pointer must not be null when n_points > 0");
    }

    OutlierRemovalResult res;
    if (n_points == 0) return res;

    std::vector<double> valid_pts_buf;
    std::vector<std::size_t> valid_orig_idx;
    bool all_finite = true;
    collect_finite_points(points, n_points, valid_pts_buf, valid_orig_idx, all_finite);

    const double* pts = all_finite ? points : valid_pts_buf.data();
    const std::size_t n = all_finite ? n_points : valid_orig_idx.size();
    if (n == 0) return res;

    if (n == 1) {
        const std::size_t orig = all_finite ? 0 : valid_orig_idx[0];
        res.indices.push_back(static_cast<std::int64_t>(orig));
        res.points.assign(pts, pts + 3);
        return res;
    }

    slimcv::spatial::KDTree tree(pts, n, 3, slimcv::spatial::DistanceKind::l2);
    const std::size_t k_eff = std::min(nb_neighbors, n - 1);
    const std::size_t k_query = std::min(nb_neighbors + 1, n);
    const auto knn = tree.query_knn(pts, n, k_query);

    std::vector<double> mean_dists(n, 0.0);
    const int workers = detail::active_workers(n * k_query * 4);
    detail::partition(n, workers, [&](std::size_t begin, std::size_t end, std::size_t) {
        for (std::size_t i = begin; i < end; ++i) {
            double sum = 0.0;
            std::size_t cnt = 0;
            for (std::size_t j = 0; j < k_query && cnt < k_eff; ++j) {
                const std::int64_t idx = knn.indices[i * k_query + j];
                if (idx == static_cast<std::int64_t>(i)) continue;
                const double d = knn.distances[i * k_query + j];
                if (std::isfinite(d)) {
                    sum += d;
                    ++cnt;
                }
            }
            mean_dists[i] = (cnt > 0) ? (sum / static_cast<double>(cnt)) : 0.0;
        }
    });

    double sum_mean = 0.0;
    for (double d : mean_dists) sum_mean += d;
    const double global_mean = sum_mean / static_cast<double>(n);

    double sum_sq = 0.0;
    for (double d : mean_dists) {
        const double diff = d - global_mean;
        sum_sq += diff * diff;
    }
    const double global_std = std::sqrt(sum_sq / static_cast<double>(n));
    const double threshold = global_mean + std_ratio * global_std;

    res.indices.reserve(n);
    res.points.reserve(n * 3);
    for (std::size_t i = 0; i < n; ++i) {
        if (mean_dists[i] <= threshold) {
            const std::size_t orig = all_finite ? i : valid_orig_idx[i];
            res.indices.push_back(static_cast<std::int64_t>(orig));
            const double* p = pts + i * 3;
            res.points.push_back(p[0]);
            res.points.push_back(p[1]);
            res.points.push_back(p[2]);
        }
    }
    return res;
}

OutlierRemovalResult remove_radius_outliers(
    const double* points, std::size_t n_points,
    std::size_t nb_points,
    double radius) {
    if (!(radius > 0.0) || !std::isfinite(radius)) {
        throw std::invalid_argument("radius must be positive and finite");
    }
    if (n_points > 0 && points == nullptr) {
        throw std::invalid_argument("points pointer must not be null when n_points > 0");
    }

    OutlierRemovalResult res;
    if (n_points == 0) return res;

    std::vector<double> valid_pts_buf;
    std::vector<std::size_t> valid_orig_idx;
    bool all_finite = true;
    collect_finite_points(points, n_points, valid_pts_buf, valid_orig_idx, all_finite);

    const double* pts = all_finite ? points : valid_pts_buf.data();
    const std::size_t n = all_finite ? n_points : valid_orig_idx.size();
    if (n == 0) return res;

    slimcv::spatial::KDTree tree(pts, n, 3, slimcv::spatial::DistanceKind::l2);
    const auto rad = tree.query_radius(pts, n, radius);

    res.indices.reserve(n);
    res.points.reserve(n * 3);
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t beg = rad.offsets[i];
        const std::size_t end = rad.offsets[i + 1];
        std::size_t neigh_count = 0;
        for (std::size_t pos = beg; pos < end; ++pos) {
            if (rad.indices[pos] != static_cast<std::int64_t>(i)) {
                ++neigh_count;
                if (neigh_count >= nb_points) break;
            }
        }
        if (neigh_count >= nb_points) {
            const std::size_t orig = all_finite ? i : valid_orig_idx[i];
            res.indices.push_back(static_cast<std::int64_t>(orig));
            const double* p = pts + i * 3;
            res.points.push_back(p[0]);
            res.points.push_back(p[1]);
            res.points.push_back(p[2]);
        }
    }
    return res;
}

std::vector<double> estimate_normals(
    const double* points, std::size_t n_points,
    double radius,
    std::size_t max_nn,
    bool orient_consistent,
    std::size_t k_mst) {
    if (std::isnan(radius)) {
        throw std::invalid_argument("radius must not be NaN");
    }
    if (max_nn == 0) {
        throw std::invalid_argument("max_nn must be >= 1");
    }
    if (orient_consistent && k_mst == 0) {
        throw std::invalid_argument("k_mst must be >= 1 when orient_consistent is true");
    }
    if (n_points > 0 && points == nullptr) {
        throw std::invalid_argument("points pointer must not be null when n_points > 0");
    }

    std::vector<double> normals_out(n_points * 3, 0.0);
    for (std::size_t i = 0; i < n_points; ++i) {
        normals_out[i * 3 + 2] = 1.0;
    }
    if (n_points < 3) return normals_out;

    std::vector<double> valid_pts_buf;
    std::vector<std::size_t> valid_orig_idx;
    bool all_finite = true;
    collect_finite_points(points, n_points, valid_pts_buf, valid_orig_idx, all_finite);

    const double* pts = all_finite ? points : valid_pts_buf.data();
    const std::size_t n = all_finite ? n_points : valid_orig_idx.size();
    if (n < 3) return normals_out;

    slimcv::spatial::KDTree tree(pts, n, 3, slimcv::spatial::DistanceKind::l2);
    const std::size_t k_pca = std::min(max_nn, n);
    const auto knn_pca = tree.query_knn(pts, n, k_pca);
    const bool use_radius = (radius > 0.0 && std::isfinite(radius));

    std::vector<double> valid_normals(n * 3, 0.0);
    const int workers = detail::active_workers(n * k_pca * 16);
    detail::partition(n, workers, [&](std::size_t begin, std::size_t end, std::size_t) {
        std::vector<std::size_t> nbrs;
        nbrs.reserve(k_pca);
        for (std::size_t i = begin; i < end; ++i) {
            nbrs.clear();
            for (std::size_t j = 0; j < k_pca; ++j) {
                const std::int64_t idx = knn_pca.indices[i * k_pca + j];
                if (idx < 0) continue;
                if (use_radius && knn_pca.distances[i * k_pca + j] > radius) continue;
                nbrs.push_back(static_cast<std::size_t>(idx));
            }
            if (nbrs.size() < 3) {
                valid_normals[i * 3 + 2] = 1.0;
                continue;
            }
            double cx = 0.0, cy = 0.0, cz = 0.0;
            for (std::size_t idx : nbrs) {
                const double* p = pts + idx * 3;
                cx += p[0];
                cy += p[1];
                cz += p[2];
            }
            const double inv_m = 1.0 / static_cast<double>(nbrs.size());
            cx *= inv_m;
            cy *= inv_m;
            cz *= inv_m;

            double cov[9] = {0.0};
            for (std::size_t idx : nbrs) {
                const double* p = pts + idx * 3;
                const double dx = p[0] - cx;
                const double dy = p[1] - cy;
                const double dz = p[2] - cz;
                cov[0] += dx * dx;
                cov[3] += dy * dx;
                cov[4] += dy * dy;
                cov[6] += dz * dx;
                cov[7] += dz * dy;
                cov[8] += dz * dz;
            }
            cov[1] = cov[3];
            cov[2] = cov[6];
            cov[5] = cov[7];
            for (double& c : cov) c *= inv_m;

            double evals[3] = {0.0};
            double evecs[9] = {0.0};
            if (!slimcv::linalg::eigh(cov, 3, evals, evecs, true)) {
                valid_normals[i * 3 + 2] = 1.0;
                continue;
            }
            double nx = evecs[0];
            double ny = evecs[3];
            double nz = evecs[6];
            const double len = std::sqrt(nx * nx + ny * ny + nz * nz);
            if (!(len > 0.0) || !std::isfinite(len)) {
                valid_normals[i * 3 + 2] = 1.0;
                continue;
            }
            const double inv_len = 1.0 / len;
            valid_normals[i * 3 + 0] = nx * inv_len;
            valid_normals[i * 3 + 1] = ny * inv_len;
            valid_normals[i * 3 + 2] = nz * inv_len;
        }
    });

    if (orient_consistent) {
        const std::size_t k_graph = std::min(k_mst + 1, n);
        if (k_graph <= k_pca) {
            orient_normals_mst(pts, n, knn_pca, valid_normals);
        } else {
            const auto knn_mst = tree.query_knn(pts, n, k_graph);
            orient_normals_mst(pts, n, knn_mst, valid_normals);
        }
    }

    if (all_finite) {
        return valid_normals;
    }
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t orig = valid_orig_idx[i];
        normals_out[orig * 3 + 0] = valid_normals[i * 3 + 0];
        normals_out[orig * 3 + 1] = valid_normals[i * 3 + 1];
        normals_out[orig * 3 + 2] = valid_normals[i * 3 + 2];
    }
    return normals_out;
}

}  // namespace slimcv::vision3d
