#include "wasm_ndarray.hpp"
#include "slimcv/spatial_index.hpp"

#include <emscripten/bind.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace slimcv::wasm::spatial {
namespace sp = slimcv::spatial;

namespace {

sp::DistanceKind parse_metric(const std::string& metric) {
    if (metric == "l2" || metric == "euclidean") return sp::DistanceKind::l2;
    if (metric == "l2_sq" || metric == "sqeuclidean") return sp::DistanceKind::l2_sq;
    if (metric == "l1" || metric == "manhattan" || metric == "cityblock") return sp::DistanceKind::l1;
    if (metric == "cosine") return sp::DistanceKind::cosine;
    if (metric == "hamming") return sp::DistanceKind::hamming;
    throw std::invalid_argument("Unsupported distance metric: " + metric);
}

std::string metric_name(sp::DistanceKind metric) {
    switch (metric) {
        case sp::DistanceKind::l2: return "l2";
        case sp::DistanceKind::l2_sq: return "l2_sq";
        case sp::DistanceKind::l1: return "l1";
        case sp::DistanceKind::cosine: return "cosine";
        case sp::DistanceKind::hamming: return "hamming";
    }
    return "l2";
}

void ensure_2d(const WasmInputView& v, const char* name) {
    if (v.shape.size() != 2) {
        throw std::invalid_argument(std::string(name) + " must be a 2D array");
    }
    if (v.shape[1] == 0) {
        throw std::invalid_argument(std::string(name) + " must have dim > 0");
    }
}

void ensure_uint8(const WasmInputView& v, const char* name) {
    if (v.dtype != WasmDType::UInt8) {
        throw std::invalid_argument(std::string(name) + " must have uint8 dtype for hamming");
    }
}

void ensure_real_numeric(const WasmInputView& v, const char* name) {
    if (v.dtype == WasmDType::Complex64 || v.dtype == WasmDType::Complex128) {
        throw std::invalid_argument(std::string(name) + " must have a real numeric dtype");
    }
}

std::vector<WasmArray> pack_knn(const sp::KnnMatchResult& res) {
    WasmArray idx_arr = WasmArray::create<std::int32_t>({res.queries, res.k});
    WasmArray dist_arr = WasmArray::create<double>({res.queries, res.k});
    auto* idx_dst = idx_arr.mut_ptr<std::int32_t>();
    auto* dist_dst = dist_arr.mut_ptr<double>();
    for (std::size_t i = 0; i < res.indices.size(); ++i) {
        idx_dst[i] = static_cast<std::int32_t>(res.indices[i]);
        dist_dst[i] = res.distances[i];
    }
    std::vector<WasmArray> out;
    out.push_back(std::move(idx_arr));
    out.push_back(std::move(dist_arr));
    return out;
}

std::vector<WasmArray> pack_radius(const sp::RadiusMatchResult& res) {
    const std::size_t total = res.indices.size();
    WasmArray off_arr = WasmArray::create<std::int32_t>({res.queries + 1});
    WasmArray idx_arr = WasmArray::create<std::int32_t>({total});
    WasmArray dist_arr = WasmArray::create<double>({total});
    auto* off_dst = off_arr.mut_ptr<std::int32_t>();
    for (std::size_t i = 0; i < res.offsets.size(); ++i) {
        off_dst[i] = static_cast<std::int32_t>(res.offsets[i]);
    }
    auto* idx_dst = idx_arr.mut_ptr<std::int32_t>();
    auto* dist_dst = dist_arr.mut_ptr<double>();
    for (std::size_t i = 0; i < total; ++i) {
        idx_dst[i] = static_cast<std::int32_t>(res.indices[i]);
        dist_dst[i] = res.distances[i];
    }
    std::vector<WasmArray> out;
    out.push_back(std::move(off_arr));
    out.push_back(std::move(idx_arr));
    out.push_back(std::move(dist_arr));
    return out;
}

} // namespace

class WasmKDTree {
public:
    WasmKDTree(std::uintptr_t ptr, int dt, const std::vector<double>& sh,
               const std::string& metric_str, int leaf_size) {
        if (leaf_size <= 0) throw std::invalid_argument("leaf_size must be positive");
        auto v = WasmInputView::from_wasm_heap(ptr, dt, sh);
        ensure_2d(v, "data");
        ensure_real_numeric(v, "data");
        const sp::DistanceKind metric = parse_metric(metric_str);
        const std::size_t n = v.shape[0];
        const std::size_t d = v.shape[1];
        const std::size_t ls = static_cast<std::size_t>(leaf_size);
        if (v.dtype == WasmDType::Float32) {
            tree_ = std::make_unique<sp::KDTree>(v.as_typed<float>(), n, d, metric, ls);
        } else {
            const auto f64 = view_as_const<double>(v);
            tree_ = std::make_unique<sp::KDTree>(f64.data(), n, d, metric, ls);
        }
    }

    std::vector<WasmArray> query_knn(std::uintptr_t ptr, int dt, const std::vector<double>& sh, int k) const {
        if (k < 0) throw std::invalid_argument("k must be non-negative");
        auto v = WasmInputView::from_wasm_heap(ptr, dt, sh);
        ensure_2d(v, "queries");
        ensure_real_numeric(v, "queries");
        if (v.shape[1] != tree_->dim()) {
            throw std::invalid_argument("queries dim does not match KDTree dim");
        }
        const std::size_t nq = v.shape[0];
        const std::size_t uk = static_cast<std::size_t>(k);
        if (v.dtype == WasmDType::Float32) {
            return pack_knn(tree_->query_knn(v.as_typed<float>(), nq, uk));
        }
        const auto f64 = view_as_const<double>(v);
        return pack_knn(tree_->query_knn(f64.data(), nq, uk));
    }

    std::vector<WasmArray> query_radius(std::uintptr_t ptr, int dt, const std::vector<double>& sh, double radius) const {
        auto v = WasmInputView::from_wasm_heap(ptr, dt, sh);
        ensure_2d(v, "queries");
        ensure_real_numeric(v, "queries");
        if (v.shape[1] != tree_->dim()) {
            throw std::invalid_argument("queries dim does not match KDTree dim");
        }
        const std::size_t nq = v.shape[0];
        if (v.dtype == WasmDType::Float32) {
            return pack_radius(tree_->query_radius(v.as_typed<float>(), nq, radius));
        }
        const auto f64 = view_as_const<double>(v);
        return pack_radius(tree_->query_radius(f64.data(), nq, radius));
    }

    int size() const { return static_cast<int>(tree_->size()); }
    int dim() const { return static_cast<int>(tree_->dim()); }
    std::string metric() const { return metric_name(tree_->metric()); }

private:
    std::unique_ptr<sp::KDTree> tree_;
};

class WasmMultiIndexHash {
public:
    WasmMultiIndexHash(std::uintptr_t ptr, int dt, const std::vector<double>& sh, int num_substrings) {
        if (num_substrings < 0) throw std::invalid_argument("num_substrings must be non-negative");
        auto v = WasmInputView::from_wasm_heap(ptr, dt, sh);
        ensure_2d(v, "data");
        ensure_uint8(v, "data");
        mih_ = std::make_unique<sp::MultiIndexHash>(
            v.as_typed<std::uint8_t>(), v.shape[0], v.shape[1], static_cast<std::size_t>(num_substrings));
    }

    std::vector<WasmArray> query_knn(std::uintptr_t ptr, int dt, const std::vector<double>& sh, int k) const {
        if (k < 0) throw std::invalid_argument("k must be non-negative");
        auto v = WasmInputView::from_wasm_heap(ptr, dt, sh);
        ensure_2d(v, "queries");
        ensure_uint8(v, "queries");
        if (v.shape[1] != mih_->bytes_per_desc()) {
            throw std::invalid_argument("queries bytes_per_desc does not match MultiIndexHash");
        }
        return pack_knn(mih_->query_knn(v.as_typed<std::uint8_t>(), v.shape[0], static_cast<std::size_t>(k)));
    }

    std::vector<WasmArray> query_radius(std::uintptr_t ptr, int dt, const std::vector<double>& sh, int radius) const {
        if (radius < 0) throw std::invalid_argument("radius must be non-negative");
        auto v = WasmInputView::from_wasm_heap(ptr, dt, sh);
        ensure_2d(v, "queries");
        ensure_uint8(v, "queries");
        if (v.shape[1] != mih_->bytes_per_desc()) {
            throw std::invalid_argument("queries bytes_per_desc does not match MultiIndexHash");
        }
        return pack_radius(mih_->query_radius(v.as_typed<std::uint8_t>(), v.shape[0], static_cast<std::size_t>(radius)));
    }

    int size() const { return static_cast<int>(mih_->size()); }
    int bytes_per_desc() const { return static_cast<int>(mih_->bytes_per_desc()); }
    int num_substrings() const { return static_cast<int>(mih_->num_substrings()); }

private:
    std::unique_ptr<sp::MultiIndexHash> mih_;
};

class WasmHNSWIndex {
public:
    WasmHNSWIndex(int dim, const std::string& metric_str, int M, int ef_construction, int ef_search, double seed) {
        if (dim <= 0) throw std::invalid_argument("dim must be positive");
        if (M <= 1) throw std::invalid_argument("M must be >= 2");
        if (ef_construction <= 0 || ef_search <= 0) {
            throw std::invalid_argument("ef_construction and ef_search must be positive");
        }
        const auto useed = (seed >= 0.0) ? static_cast<std::uint64_t>(seed) : std::uint64_t{42};
        index_ = std::make_unique<sp::HNSWIndex>(
            static_cast<std::size_t>(dim),
            parse_metric(metric_str),
            static_cast<std::size_t>(M),
            static_cast<std::size_t>(ef_construction),
            static_cast<std::size_t>(ef_search),
            useed);
    }

    void add(std::uintptr_t ptr, int dt, const std::vector<double>& sh) {
        auto v = WasmInputView::from_wasm_heap(ptr, dt, sh);
        ensure_2d(v, "data");
        if (v.shape[1] != index_->dim()) {
            throw std::invalid_argument("data dim does not match HNSWIndex dim");
        }
        if (index_->metric() == sp::DistanceKind::hamming) {
            ensure_uint8(v, "data");
            index_->add(v.as_typed<std::uint8_t>(), v.shape[0], v.shape[1]);
        } else {
            ensure_real_numeric(v, "data");
            if (v.dtype == WasmDType::Float32) {
                index_->add(v.as_typed<float>(), v.shape[0], v.shape[1]);
            } else {
                const auto f64 = view_as_const<double>(v);
                index_->add(f64.data(), v.shape[0], v.shape[1]);
            }
        }
    }

    void set_ef_search(int ef_search) {
        if (ef_search <= 0) throw std::invalid_argument("ef_search must be positive");
        index_->set_ef_search(static_cast<std::size_t>(ef_search));
    }

    int ef_search() const { return static_cast<int>(index_->ef_search()); }

    std::vector<WasmArray> query_knn(std::uintptr_t ptr, int dt, const std::vector<double>& sh, int k) const {
        if (k < 0) throw std::invalid_argument("k must be non-negative");
        auto v = WasmInputView::from_wasm_heap(ptr, dt, sh);
        ensure_2d(v, "queries");
        if (v.shape[1] != index_->dim()) {
            throw std::invalid_argument("queries dim does not match HNSWIndex dim");
        }
        const std::size_t uk = static_cast<std::size_t>(k);
        if (index_->metric() == sp::DistanceKind::hamming) {
            ensure_uint8(v, "queries");
            return pack_knn(index_->query_knn(v.as_typed<std::uint8_t>(), v.shape[0], uk));
        }
        ensure_real_numeric(v, "queries");
        if (v.dtype == WasmDType::Float32) {
            return pack_knn(index_->query_knn(v.as_typed<float>(), v.shape[0], uk));
        }
        const auto f64 = view_as_const<double>(v);
        return pack_knn(index_->query_knn(f64.data(), v.shape[0], uk));
    }

    int size() const { return static_cast<int>(index_->size()); }
    int dim() const { return static_cast<int>(index_->dim()); }
    std::string metric() const { return metric_name(index_->metric()); }

private:
    std::unique_ptr<sp::HNSWIndex> index_;
};

std::vector<WasmArray> spatial_knn_match(
    std::uintptr_t q_ptr, int q_dt, const std::vector<double>& q_sh,
    std::uintptr_t db_ptr, int db_dt, const std::vector<double>& db_sh,
    int k, const std::string& metric_str) {
    if (k < 0) throw std::invalid_argument("k must be non-negative");
    auto qv = WasmInputView::from_wasm_heap(q_ptr, q_dt, q_sh);
    auto dv = WasmInputView::from_wasm_heap(db_ptr, db_dt, db_sh);
    ensure_2d(qv, "queries");
    ensure_2d(dv, "database");
    if (qv.shape[1] != dv.shape[1]) {
        throw std::invalid_argument("queries and database must have the same dim");
    }
    const sp::DistanceKind metric = parse_metric(metric_str);
    const std::size_t nq = qv.shape[0], ndb = dv.shape[0], dim = qv.shape[1];
    const std::size_t uk = static_cast<std::size_t>(k);

    if (metric == sp::DistanceKind::hamming) {
        ensure_uint8(qv, "queries");
        ensure_uint8(dv, "database");
        return pack_knn(sp::knn_match_bruteforce_hamming(
            qv.as_typed<std::uint8_t>(), nq, dv.as_typed<std::uint8_t>(), ndb, dim, uk));
    }
    ensure_real_numeric(qv, "queries");
    ensure_real_numeric(dv, "database");
    if (qv.dtype == WasmDType::Float32 && dv.dtype == WasmDType::Float32) {
        return pack_knn(sp::knn_match_bruteforce(
            qv.as_typed<float>(), nq, dv.as_typed<float>(), ndb, dim, uk, metric));
    }
    const auto q64 = view_as_const<double>(qv);
    const auto d64 = view_as_const<double>(dv);
    return pack_knn(sp::knn_match_bruteforce(q64.data(), nq, d64.data(), ndb, dim, uk, metric));
}

std::vector<WasmArray> spatial_radius_match(
    std::uintptr_t q_ptr, int q_dt, const std::vector<double>& q_sh,
    std::uintptr_t db_ptr, int db_dt, const std::vector<double>& db_sh,
    double radius, const std::string& metric_str) {
    auto qv = WasmInputView::from_wasm_heap(q_ptr, q_dt, q_sh);
    auto dv = WasmInputView::from_wasm_heap(db_ptr, db_dt, db_sh);
    ensure_2d(qv, "queries");
    ensure_2d(dv, "database");
    if (qv.shape[1] != dv.shape[1]) {
        throw std::invalid_argument("queries and database must have the same dim");
    }
    const sp::DistanceKind metric = parse_metric(metric_str);
    const std::size_t nq = qv.shape[0], ndb = dv.shape[0], dim = qv.shape[1];

    if (metric == sp::DistanceKind::hamming) {
        ensure_uint8(qv, "queries");
        ensure_uint8(dv, "database");
        return pack_radius(sp::radius_match_bruteforce_hamming(
            qv.as_typed<std::uint8_t>(), nq, dv.as_typed<std::uint8_t>(), ndb, dim, radius));
    }
    ensure_real_numeric(qv, "queries");
    ensure_real_numeric(dv, "database");
    if (qv.dtype == WasmDType::Float32 && dv.dtype == WasmDType::Float32) {
        return pack_radius(sp::radius_match_bruteforce(
            qv.as_typed<float>(), nq, dv.as_typed<float>(), ndb, dim, radius, metric));
    }
    const auto q64 = view_as_const<double>(qv);
    const auto d64 = view_as_const<double>(dv);
    return pack_radius(sp::radius_match_bruteforce(q64.data(), nq, d64.data(), ndb, dim, radius, metric));
}

std::vector<WasmArray> spatial_kdtree_knn(
    std::uintptr_t db_ptr, int db_dt, const std::vector<double>& db_sh,
    std::uintptr_t q_ptr, int q_dt, const std::vector<double>& q_sh,
    int k, const std::string& metric_str, int leaf_size) {
    WasmKDTree tree(db_ptr, db_dt, db_sh, metric_str, leaf_size);
    return tree.query_knn(q_ptr, q_dt, q_sh, k);
}

std::vector<WasmArray> spatial_kdtree_radius(
    std::uintptr_t db_ptr, int db_dt, const std::vector<double>& db_sh,
    std::uintptr_t q_ptr, int q_dt, const std::vector<double>& q_sh,
    double radius, const std::string& metric_str, int leaf_size) {
    WasmKDTree tree(db_ptr, db_dt, db_sh, metric_str, leaf_size);
    return tree.query_radius(q_ptr, q_dt, q_sh, radius);
}

std::vector<WasmArray> spatial_mih_knn(
    std::uintptr_t db_ptr, int db_dt, const std::vector<double>& db_sh,
    std::uintptr_t q_ptr, int q_dt, const std::vector<double>& q_sh,
    int k, int num_substrings) {
    WasmMultiIndexHash mih(db_ptr, db_dt, db_sh, num_substrings);
    return mih.query_knn(q_ptr, q_dt, q_sh, k);
}

std::vector<WasmArray> spatial_mih_radius(
    std::uintptr_t db_ptr, int db_dt, const std::vector<double>& db_sh,
    std::uintptr_t q_ptr, int q_dt, const std::vector<double>& q_sh,
    int radius, int num_substrings) {
    WasmMultiIndexHash mih(db_ptr, db_dt, db_sh, num_substrings);
    return mih.query_radius(q_ptr, q_dt, q_sh, radius);
}

std::vector<WasmArray> spatial_hnsw_knn(
    std::uintptr_t db_ptr, int db_dt, const std::vector<double>& db_sh,
    std::uintptr_t q_ptr, int q_dt, const std::vector<double>& q_sh,
    int k, const std::string& metric_str, int M, int ef_construction, int ef_search, double seed) {
    auto dv = WasmInputView::from_wasm_heap(db_ptr, db_dt, db_sh);
    ensure_2d(dv, "database");
    WasmHNSWIndex hnsw(static_cast<int>(dv.shape[1]), metric_str, M, ef_construction, ef_search, seed);
    hnsw.add(db_ptr, db_dt, db_sh);
    return hnsw.query_knn(q_ptr, q_dt, q_sh, k);
}

std::vector<WasmArray> spatial_ratio_filter(
    std::uintptr_t idx_ptr, int idx_dt, const std::vector<double>& idx_sh,
    std::uintptr_t dist_ptr, int dist_dt, const std::vector<double>& dist_sh,
    double ratio) {
    auto iv = WasmInputView::from_wasm_heap(idx_ptr, idx_dt, idx_sh);
    auto dv = WasmInputView::from_wasm_heap(dist_ptr, dist_dt, dist_sh);
    ensure_2d(iv, "indices");
    ensure_2d(dv, "distances");
    if (iv.shape != dv.shape) {
        throw std::invalid_argument("indices and distances must have identical 2D shape");
    }
    const auto idx_cast = view_as_const<std::int64_t>(iv);
    const auto dist_cast = view_as_const<double>(dv);
    sp::KnnMatchResult knn;
    knn.queries = iv.shape[0];
    knn.k = iv.shape[1];
    knn.indices.assign(idx_cast.begin(), idx_cast.end());
    knn.distances.assign(dist_cast.begin(), dist_cast.end());

    const auto filtered = sp::ratio_filter_matches(knn, ratio);
    const std::size_t n = filtered.size();
    WasmArray q_out = WasmArray::create<std::int32_t>({n});
    WasmArray t_out = WasmArray::create<std::int32_t>({n});
    WasmArray d_out = WasmArray::create<double>({n});
    auto* qp = q_out.mut_ptr<std::int32_t>();
    auto* tp = t_out.mut_ptr<std::int32_t>();
    auto* dp = d_out.mut_ptr<double>();
    for (std::size_t i = 0; i < n; ++i) {
        qp[i] = static_cast<std::int32_t>(filtered[i].query_idx);
        tp[i] = static_cast<std::int32_t>(filtered[i].train_idx);
        dp[i] = filtered[i].distance;
    }
    std::vector<WasmArray> out;
    out.push_back(std::move(q_out));
    out.push_back(std::move(t_out));
    out.push_back(std::move(d_out));
    return out;
}

} // namespace slimcv::wasm::spatial

EMSCRIPTEN_BINDINGS(slimcv_spatial) {
    using namespace emscripten;
    using namespace slimcv::wasm::spatial;

    class_<WasmKDTree>("SpatialKDTree")
        .constructor<std::uintptr_t, int, const std::vector<double>&, const std::string&, int>()
        .function("queryKnn", &WasmKDTree::query_knn)
        .function("queryRadius", &WasmKDTree::query_radius)
        .function("size", &WasmKDTree::size)
        .function("dim", &WasmKDTree::dim)
        .function("metric", &WasmKDTree::metric);

    class_<WasmMultiIndexHash>("SpatialMultiIndexHash")
        .constructor<std::uintptr_t, int, const std::vector<double>&, int>()
        .function("queryKnn", &WasmMultiIndexHash::query_knn)
        .function("queryRadius", &WasmMultiIndexHash::query_radius)
        .function("size", &WasmMultiIndexHash::size)
        .function("bytesPerDesc", &WasmMultiIndexHash::bytes_per_desc)
        .function("numSubstrings", &WasmMultiIndexHash::num_substrings);

    class_<WasmHNSWIndex>("SpatialHNSWIndex")
        .constructor<int, const std::string&, int, int, int, double>()
        .function("add", &WasmHNSWIndex::add)
        .function("setEfSearch", &WasmHNSWIndex::set_ef_search)
        .function("efSearch", &WasmHNSWIndex::ef_search)
        .function("queryKnn", &WasmHNSWIndex::query_knn)
        .function("size", &WasmHNSWIndex::size)
        .function("dim", &WasmHNSWIndex::dim)
        .function("metric", &WasmHNSWIndex::metric);

    function("spatial_knn_match", &spatial_knn_match);
    function("spatial_radius_match", &spatial_radius_match);
    function("spatial_kdtree_knn", &spatial_kdtree_knn);
    function("spatial_kdtree_radius", &spatial_kdtree_radius);
    function("spatial_mih_knn", &spatial_mih_knn);
    function("spatial_mih_radius", &spatial_mih_radius);
    function("spatial_hnsw_knn", &spatial_hnsw_knn);
    function("spatial_ratio_filter", &spatial_ratio_filter);
}
