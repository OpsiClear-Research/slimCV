#include "bind_api_common.hpp"
#include "slimcv/spatial_index.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <utility>

namespace nb = nanobind;
using namespace nb::literals;
namespace b = slimcv::bindings;
namespace sp = slimcv::spatial;

namespace {

sp::DistanceKind parse_metric(const std::string& metric) {
    if (metric == "l2" || metric == "euclidean") return sp::DistanceKind::l2;
    if (metric == "l2_sq" || metric == "sqeuclidean") return sp::DistanceKind::l2_sq;
    if (metric == "l1" || metric == "manhattan" || metric == "cityblock") return sp::DistanceKind::l1;
    if (metric == "cosine") return sp::DistanceKind::cosine;
    if (metric == "hamming") return sp::DistanceKind::hamming;
    throw nb::value_error(("Unsupported distance metric: " + metric).c_str());
}

const char* metric_name(sp::DistanceKind metric) {
    switch (metric) {
        case sp::DistanceKind::l2: return "l2";
        case sp::DistanceKind::l2_sq: return "l2_sq";
        case sp::DistanceKind::l1: return "l1";
        case sp::DistanceKind::cosine: return "cosine";
        case sp::DistanceKind::hamming: return "hamming";
    }
    return "l2";
}

void ensure_2d(const b::array& arr, const char* name) {
    if (arr.ndim() != 2) {
        throw nb::value_error((std::string(name) + " must be a 2D array").c_str());
    }
    if (arr.shape(1) <= 0) {
        throw nb::value_error((std::string(name) + " must have dim > 0").c_str());
    }
}

void ensure_real_numeric(const b::array& arr, const char* name) {
    const char kind = arr.dtype().kind();
    if (kind != 'f' && kind != 'i' && kind != 'u' && kind != 'b') {
        throw nb::type_error((std::string(name) + " must have a real numeric dtype").c_str());
    }
}

void ensure_uint8(const b::array& arr, const char* name) {
    if (arr.dtype().kind() != 'u' || arr.itemsize() != 1) {
        throw nb::type_error((std::string(name) + " must have dtype uint8 for hamming metric").c_str());
    }
}

nb::tuple pack_knn_result(const sp::KnnMatchResult& res) {
    const auto nq = static_cast<Py_ssize_t>(res.queries);
    const auto k = static_cast<Py_ssize_t>(res.k);
    auto indices = b::alloc_c_array<std::int64_t>({nq, k});
    auto distances = b::alloc_c_array<double>({nq, k});
    if (!res.indices.empty()) {
        std::memcpy(indices.mutable_data(), res.indices.data(), res.indices.size() * sizeof(std::int64_t));
        std::memcpy(distances.mutable_data(), res.distances.data(), res.distances.size() * sizeof(double));
    }
    return nb::make_tuple(std::move(indices), std::move(distances));
}

nb::tuple pack_radius_result(const sp::RadiusMatchResult& res) {
    const auto nq = static_cast<Py_ssize_t>(res.queries);
    const auto total = static_cast<Py_ssize_t>(res.indices.size());
    auto offsets = b::alloc_c_array<std::int64_t>({nq + 1});
    auto indices = b::alloc_c_array<std::int64_t>({total});
    auto distances = b::alloc_c_array<double>({total});
    auto* off_ptr = offsets.mutable_data();
    for (std::size_t i = 0; i < res.offsets.size(); ++i) {
        off_ptr[i] = static_cast<std::int64_t>(res.offsets[i]);
    }
    if (total > 0) {
        std::memcpy(indices.mutable_data(), res.indices.data(), res.indices.size() * sizeof(std::int64_t));
        std::memcpy(distances.mutable_data(), res.distances.data(), res.distances.size() * sizeof(double));
    }
    return nb::make_tuple(std::move(offsets), std::move(indices), std::move(distances));
}

nb::tuple py_knn_match(nb::handle queries_obj, nb::handle database_obj,
                       Py_ssize_t k, const std::string& metric_str) {
    if (k < 0) throw nb::value_error("k must be non-negative");
    const sp::DistanceKind metric = parse_metric(metric_str);
    auto q_raw = b::as_array(queries_obj, 2);
    auto db_raw = b::as_array(database_obj, 2);
    ensure_2d(q_raw, "queries");
    ensure_2d(db_raw, "database");
    if (q_raw.shape(1) != db_raw.shape(1)) {
        throw nb::value_error("queries and database must have the same number of columns");
    }

    const auto nq = static_cast<std::size_t>(q_raw.shape(0));
    const auto ndb = static_cast<std::size_t>(db_raw.shape(0));
    const auto dim = static_cast<std::size_t>(q_raw.shape(1));
    const auto uk = static_cast<std::size_t>(k);

    sp::KnnMatchResult res;
    if (metric == sp::DistanceKind::hamming) {
        ensure_uint8(q_raw, "queries");
        ensure_uint8(db_raw, "database");
        auto q_arr = b::as_c_array<std::uint8_t>(q_raw);
        auto db_arr = b::as_c_array<std::uint8_t>(db_raw);
        const auto* qp = q_arr.data();
        const auto* dp = db_arr.data();
        nb::gil_scoped_release release;
        res = sp::knn_match_bruteforce_hamming(qp, nq, dp, ndb, dim, uk);
    } else {
        ensure_real_numeric(q_raw, "queries");
        ensure_real_numeric(db_raw, "database");
        if (q_raw.dtype().num() == NPY_FLOAT && db_raw.dtype().num() == NPY_FLOAT) {
            auto q_arr = b::as_c_array<float>(q_raw);
            auto db_arr = b::as_c_array<float>(db_raw);
            const auto* qp = q_arr.data();
            const auto* dp = db_arr.data();
            nb::gil_scoped_release release;
            res = sp::knn_match_bruteforce(qp, nq, dp, ndb, dim, uk, metric);
        } else {
            auto q_arr = b::as_c_array<double>(q_raw);
            auto db_arr = b::as_c_array<double>(db_raw);
            const auto* qp = q_arr.data();
            const auto* dp = db_arr.data();
            nb::gil_scoped_release release;
            res = sp::knn_match_bruteforce(qp, nq, dp, ndb, dim, uk, metric);
        }
    }
    return pack_knn_result(res);
}

nb::tuple py_radius_match(nb::handle queries_obj, nb::handle database_obj,
                          double radius, const std::string& metric_str) {
    const sp::DistanceKind metric = parse_metric(metric_str);
    auto q_raw = b::as_array(queries_obj, 2);
    auto db_raw = b::as_array(database_obj, 2);
    ensure_2d(q_raw, "queries");
    ensure_2d(db_raw, "database");
    if (q_raw.shape(1) != db_raw.shape(1)) {
        throw nb::value_error("queries and database must have the same number of columns");
    }

    const auto nq = static_cast<std::size_t>(q_raw.shape(0));
    const auto ndb = static_cast<std::size_t>(db_raw.shape(0));
    const auto dim = static_cast<std::size_t>(q_raw.shape(1));

    sp::RadiusMatchResult res;
    if (metric == sp::DistanceKind::hamming) {
        ensure_uint8(q_raw, "queries");
        ensure_uint8(db_raw, "database");
        auto q_arr = b::as_c_array<std::uint8_t>(q_raw);
        auto db_arr = b::as_c_array<std::uint8_t>(db_raw);
        const auto* qp = q_arr.data();
        const auto* dp = db_arr.data();
        nb::gil_scoped_release release;
        res = sp::radius_match_bruteforce_hamming(qp, nq, dp, ndb, dim, radius);
    } else {
        ensure_real_numeric(q_raw, "queries");
        ensure_real_numeric(db_raw, "database");
        if (q_raw.dtype().num() == NPY_FLOAT && db_raw.dtype().num() == NPY_FLOAT) {
            auto q_arr = b::as_c_array<float>(q_raw);
            auto db_arr = b::as_c_array<float>(db_raw);
            const auto* qp = q_arr.data();
            const auto* dp = db_arr.data();
            nb::gil_scoped_release release;
            res = sp::radius_match_bruteforce(qp, nq, dp, ndb, dim, radius, metric);
        } else {
            auto q_arr = b::as_c_array<double>(q_raw);
            auto db_arr = b::as_c_array<double>(db_raw);
            const auto* qp = q_arr.data();
            const auto* dp = db_arr.data();
            nb::gil_scoped_release release;
            res = sp::radius_match_bruteforce(qp, nq, dp, ndb, dim, radius, metric);
        }
    }
    return pack_radius_result(res);
}

nb::tuple py_ratio_filter_matches(nb::handle indices_obj, nb::handle distances_obj, double ratio) {
    auto idx_arr = b::as_c_array<std::int64_t>(indices_obj);
    auto dist_arr = b::as_c_array<double>(distances_obj);
    ensure_2d(idx_arr, "indices");
    ensure_2d(dist_arr, "distances");
    if (idx_arr.shape(0) != dist_arr.shape(0) || idx_arr.shape(1) != dist_arr.shape(1)) {
        throw nb::value_error("indices and distances must have identical 2D shape");
    }

    sp::KnnMatchResult knn;
    knn.queries = static_cast<std::size_t>(idx_arr.shape(0));
    knn.k = static_cast<std::size_t>(idx_arr.shape(1));
    knn.indices.assign(idx_arr.data(), idx_arr.data() + knn.queries * knn.k);
    knn.distances.assign(dist_arr.data(), dist_arr.data() + knn.queries * knn.k);

    std::vector<sp::RatioMatch> filtered;
    {
        nb::gil_scoped_release release;
        filtered = sp::ratio_filter_matches(knn, ratio);
    }

    const auto n = static_cast<Py_ssize_t>(filtered.size());
    auto q_out = b::alloc_c_array<std::int64_t>({n});
    auto t_out = b::alloc_c_array<std::int64_t>({n});
    auto d_out = b::alloc_c_array<double>({n});
    auto* qp = q_out.mutable_data();
    auto* tp = t_out.mutable_data();
    auto* dp = d_out.mutable_data();
    for (Py_ssize_t i = 0; i < n; ++i) {
        qp[i] = filtered[static_cast<std::size_t>(i)].query_idx;
        tp[i] = filtered[static_cast<std::size_t>(i)].train_idx;
        dp[i] = filtered[static_cast<std::size_t>(i)].distance;
    }
    return nb::make_tuple(std::move(q_out), std::move(t_out), std::move(d_out));
}

} // namespace

void bind_api_spatial(nb::module_& m) {
    auto sub = m.def_submodule("spatial", "Spatial indexing (KDTree, MultiIndexHash, HNSWIndex) and tiled kNN matching.");

    nb::class_<sp::KDTree>(sub, "KDTree")
        .def(nb::new_([](nb::handle data_obj, const std::string& metric_str, Py_ssize_t leaf_size) {
            if (leaf_size <= 0) throw nb::value_error("leaf_size must be positive");
            const sp::DistanceKind metric = parse_metric(metric_str);
            auto raw = b::as_array(data_obj, 2);
            ensure_2d(raw, "data");
            ensure_real_numeric(raw, "data");
            const auto n = static_cast<std::size_t>(raw.shape(0));
            const auto dim = static_cast<std::size_t>(raw.shape(1));
            const auto ls = static_cast<std::size_t>(leaf_size);
            if (raw.dtype().num() == NPY_FLOAT) {
                auto arr = b::as_c_array<float>(raw);
                const auto* ptr = arr.data();
                nb::gil_scoped_release release;
                return std::make_unique<sp::KDTree>(ptr, n, dim, metric, ls);
            } else {
                auto arr = b::as_c_array<double>(raw);
                const auto* ptr = arr.data();
                nb::gil_scoped_release release;
                return std::make_unique<sp::KDTree>(ptr, n, dim, metric, ls);
            }
        }), "data"_a, "metric"_a = "l2", "leaf_size"_a = 16)
        .def("query_knn", [](const sp::KDTree& self, nb::handle queries_obj, Py_ssize_t k) {
            if (k < 0) throw nb::value_error("k must be non-negative");
            auto raw = b::as_array(queries_obj, 2);
            ensure_2d(raw, "queries");
            ensure_real_numeric(raw, "queries");
            if (static_cast<std::size_t>(raw.shape(1)) != self.dim()) {
                throw nb::value_error("queries dim does not match KDTree dim");
            }
            const auto nq = static_cast<std::size_t>(raw.shape(0));
            const auto uk = static_cast<std::size_t>(k);
            sp::KnnMatchResult res;
            if (raw.dtype().num() == NPY_FLOAT) {
                auto arr = b::as_c_array<float>(raw);
                const auto* ptr = arr.data();
                nb::gil_scoped_release release;
                res = self.query_knn(ptr, nq, uk);
            } else {
                auto arr = b::as_c_array<double>(raw);
                const auto* ptr = arr.data();
                nb::gil_scoped_release release;
                res = self.query_knn(ptr, nq, uk);
            }
            return pack_knn_result(res);
        }, "queries"_a, "k"_a = 1)
        .def("query_radius", [](const sp::KDTree& self, nb::handle queries_obj, double radius) {
            auto raw = b::as_array(queries_obj, 2);
            ensure_2d(raw, "queries");
            ensure_real_numeric(raw, "queries");
            if (static_cast<std::size_t>(raw.shape(1)) != self.dim()) {
                throw nb::value_error("queries dim does not match KDTree dim");
            }
            const auto nq = static_cast<std::size_t>(raw.shape(0));
            sp::RadiusMatchResult res;
            if (raw.dtype().num() == NPY_FLOAT) {
                auto arr = b::as_c_array<float>(raw);
                const auto* ptr = arr.data();
                nb::gil_scoped_release release;
                res = self.query_radius(ptr, nq, radius);
            } else {
                auto arr = b::as_c_array<double>(raw);
                const auto* ptr = arr.data();
                nb::gil_scoped_release release;
                res = self.query_radius(ptr, nq, radius);
            }
            return pack_radius_result(res);
        }, "queries"_a, "radius"_a)
        .def_prop_ro("size", &sp::KDTree::size)
        .def_prop_ro("dim", &sp::KDTree::dim)
        .def_prop_ro("metric", [](const sp::KDTree& self) { return std::string(metric_name(self.metric())); })
        .def("__len__", &sp::KDTree::size);

    nb::class_<sp::MultiIndexHash>(sub, "MultiIndexHash")
        .def(nb::new_([](nb::handle data_obj, Py_ssize_t num_substrings) {
            if (num_substrings < 0) throw nb::value_error("num_substrings must be non-negative");
            auto raw = b::as_array(data_obj, 2);
            ensure_2d(raw, "data");
            ensure_uint8(raw, "data");
            auto arr = b::as_c_array<std::uint8_t>(raw);
            const auto n = static_cast<std::size_t>(arr.shape(0));
            const auto bpd = static_cast<std::size_t>(arr.shape(1));
            const auto* ptr = arr.data();
            nb::gil_scoped_release release;
            return std::make_unique<sp::MultiIndexHash>(ptr, n, bpd, static_cast<std::size_t>(num_substrings));
        }), "data"_a, "num_substrings"_a = 0)
        .def("query_knn", [](const sp::MultiIndexHash& self, nb::handle queries_obj, Py_ssize_t k) {
            if (k < 0) throw nb::value_error("k must be non-negative");
            auto raw = b::as_array(queries_obj, 2);
            ensure_2d(raw, "queries");
            ensure_uint8(raw, "queries");
            if (static_cast<std::size_t>(raw.shape(1)) != self.bytes_per_desc()) {
                throw nb::value_error("queries bytes_per_desc does not match MultiIndexHash");
            }
            auto arr = b::as_c_array<std::uint8_t>(raw);
            const auto nq = static_cast<std::size_t>(arr.shape(0));
            const auto* ptr = arr.data();
            sp::KnnMatchResult res;
            {
                nb::gil_scoped_release release;
                res = self.query_knn(ptr, nq, static_cast<std::size_t>(k));
            }
            return pack_knn_result(res);
        }, "queries"_a, "k"_a = 1)
        .def("query_radius", [](const sp::MultiIndexHash& self, nb::handle queries_obj, Py_ssize_t radius) {
            if (radius < 0) throw nb::value_error("radius must be non-negative");
            auto raw = b::as_array(queries_obj, 2);
            ensure_2d(raw, "queries");
            ensure_uint8(raw, "queries");
            if (static_cast<std::size_t>(raw.shape(1)) != self.bytes_per_desc()) {
                throw nb::value_error("queries bytes_per_desc does not match MultiIndexHash");
            }
            auto arr = b::as_c_array<std::uint8_t>(raw);
            const auto nq = static_cast<std::size_t>(arr.shape(0));
            const auto* ptr = arr.data();
            sp::RadiusMatchResult res;
            {
                nb::gil_scoped_release release;
                res = self.query_radius(ptr, nq, static_cast<std::size_t>(radius));
            }
            return pack_radius_result(res);
        }, "queries"_a, "radius"_a)
        .def_prop_ro("size", &sp::MultiIndexHash::size)
        .def_prop_ro("bytes_per_desc", &sp::MultiIndexHash::bytes_per_desc)
        .def_prop_ro("num_substrings", &sp::MultiIndexHash::num_substrings)
        .def("__len__", &sp::MultiIndexHash::size);

    nb::class_<sp::HNSWIndex>(sub, "HNSWIndex")
        .def(nb::new_([](Py_ssize_t dim, const std::string& metric_str, Py_ssize_t M,
                         Py_ssize_t ef_construction, Py_ssize_t ef_search, std::uint64_t seed) {
            if (dim <= 0) throw nb::value_error("dim must be positive");
            if (M <= 1) throw nb::value_error("M must be >= 2");
            if (ef_construction <= 0 || ef_search <= 0) {
                throw nb::value_error("ef_construction and ef_search must be positive");
            }
            return std::make_unique<sp::HNSWIndex>(
                static_cast<std::size_t>(dim),
                parse_metric(metric_str),
                static_cast<std::size_t>(M),
                static_cast<std::size_t>(ef_construction),
                static_cast<std::size_t>(ef_search),
                seed);
        }), "dim"_a, "metric"_a = "l2", "M"_a = 16, "ef_construction"_a = 200, "ef_search"_a = 64, "seed"_a = 42)
        .def("add", [](sp::HNSWIndex& self, nb::handle data_obj) {
            auto raw = b::as_array(data_obj, 2);
            ensure_2d(raw, "data");
            if (static_cast<std::size_t>(raw.shape(1)) != self.dim()) {
                throw nb::value_error("data dim does not match HNSWIndex dim");
            }
            const auto n = static_cast<std::size_t>(raw.shape(0));
            const auto d = static_cast<std::size_t>(raw.shape(1));
            if (self.metric() == sp::DistanceKind::hamming) {
                ensure_uint8(raw, "data");
                auto arr = b::as_c_array<std::uint8_t>(raw);
                const auto* ptr = arr.data();
                nb::gil_scoped_release release;
                self.add(ptr, n, d);
            } else {
                ensure_real_numeric(raw, "data");
                if (raw.dtype().num() == NPY_FLOAT) {
                    auto arr = b::as_c_array<float>(raw);
                    const auto* ptr = arr.data();
                    nb::gil_scoped_release release;
                    self.add(ptr, n, d);
                } else {
                    auto arr = b::as_c_array<double>(raw);
                    const auto* ptr = arr.data();
                    nb::gil_scoped_release release;
                    self.add(ptr, n, d);
                }
            }
        }, "data"_a)
        .def("set_ef_search", [](sp::HNSWIndex& self, Py_ssize_t ef_search) {
            if (ef_search <= 0) throw nb::value_error("ef_search must be positive");
            self.set_ef_search(static_cast<std::size_t>(ef_search));
        }, "ef_search"_a)
        .def_prop_rw("ef_search", &sp::HNSWIndex::ef_search, [](sp::HNSWIndex& self, Py_ssize_t ef_search) {
            if (ef_search <= 0) throw nb::value_error("ef_search must be positive");
            self.set_ef_search(static_cast<std::size_t>(ef_search));
        })
        .def("query_knn", [](const sp::HNSWIndex& self, nb::handle queries_obj, Py_ssize_t k) {
            if (k < 0) throw nb::value_error("k must be non-negative");
            auto raw = b::as_array(queries_obj, 2);
            ensure_2d(raw, "queries");
            if (static_cast<std::size_t>(raw.shape(1)) != self.dim()) {
                throw nb::value_error("queries dim does not match HNSWIndex dim");
            }
            const auto nq = static_cast<std::size_t>(raw.shape(0));
            const auto uk = static_cast<std::size_t>(k);
            sp::KnnMatchResult res;
            if (self.metric() == sp::DistanceKind::hamming) {
                ensure_uint8(raw, "queries");
                auto arr = b::as_c_array<std::uint8_t>(raw);
                const auto* ptr = arr.data();
                nb::gil_scoped_release release;
                res = self.query_knn(ptr, nq, uk);
            } else {
                ensure_real_numeric(raw, "queries");
                if (raw.dtype().num() == NPY_FLOAT) {
                    auto arr = b::as_c_array<float>(raw);
                    const auto* ptr = arr.data();
                    nb::gil_scoped_release release;
                    res = self.query_knn(ptr, nq, uk);
                } else {
                    auto arr = b::as_c_array<double>(raw);
                    const auto* ptr = arr.data();
                    nb::gil_scoped_release release;
                    res = self.query_knn(ptr, nq, uk);
                }
            }
            return pack_knn_result(res);
        }, "queries"_a, "k"_a = 1)
        .def_prop_ro("size", &sp::HNSWIndex::size)
        .def_prop_ro("dim", &sp::HNSWIndex::dim)
        .def_prop_ro("metric", [](const sp::HNSWIndex& self) { return std::string(metric_name(self.metric())); })
        .def("__len__", &sp::HNSWIndex::size);

    sub.def("knn_match", &py_knn_match,
            "queries"_a, "database"_a, "k"_a = 1, "metric"_a = "l2");
    sub.def("radius_match", &py_radius_match,
            "queries"_a, "database"_a, "radius"_a, "metric"_a = "l2");
    sub.def("ratio_filter_matches", &py_ratio_filter_matches,
            "indices"_a, "distances"_a, "ratio"_a = 0.75);

    nb::list all;
    for (const char* name : {"KDTree", "MultiIndexHash", "HNSWIndex", "knn_match", "radius_match", "ratio_filter_matches"}) {
        all.append(name);
    }
    bind_spatial_assignment(sub, all);
    bind_geometry_spatial(sub, all);
    bind_geom2d_spatial(sub, all);
    sub.attr("__all__") = all;
    slimcv::bind_api::register_spatial_cdt_offset_ext(sub);
}
