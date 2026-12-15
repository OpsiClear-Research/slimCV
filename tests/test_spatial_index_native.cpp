#include "slimcv/spatial_index.hpp"
#include "slimcv/runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace sp = slimcv::spatial;

namespace {

void require(bool cond, const char* msg) {
    if (!cond) {
        throw std::runtime_error(std::string("test_spatial_index_native failed: ") + msg);
    }
}

void require_near(double a, double b, double tol, const char* msg) {
    if (std::isinf(a) && std::isinf(b) && (a > 0) == (b > 0)) return;
    if (std::isnan(a) || std::isnan(b) || std::abs(a - b) > tol) {
        throw std::runtime_error(
            std::string("test_spatial_index_native failed: ") + msg +
            " (got " + std::to_string(a) + ", expected " + std::to_string(b) + ")");
    }
}

template <typename T>
sp::KnnMatchResult naive_knn_float(const T* queries, std::size_t nq,
                                   const T* db, std::size_t ndb,
                                   std::size_t dim, std::size_t k,
                                   sp::DistanceKind metric) {
    sp::KnnMatchResult out;
    out.queries = nq;
    out.k = k;
    out.indices.assign(nq * k, -1);
    out.distances.assign(nq * k, std::numeric_limits<double>::infinity());
    if (nq == 0 || k == 0 || ndb == 0) return out;

    for (std::size_t qi = 0; qi < nq; ++qi) {
        std::vector<std::pair<double, std::int64_t>> items;
        items.reserve(ndb);
        for (std::size_t j = 0; j < ndb; ++j) {
            double d = 0.0;
            if (metric == sp::DistanceKind::l2 || metric == sp::DistanceKind::l2_sq) {
                for (std::size_t ax = 0; ax < dim; ++ax) {
                    const double diff = static_cast<double>(queries[qi * dim + ax]) - static_cast<double>(db[j * dim + ax]);
                    d += diff * diff;
                }
                if (metric == sp::DistanceKind::l2) d = std::sqrt(d);
            } else if (metric == sp::DistanceKind::l1) {
                for (std::size_t ax = 0; ax < dim; ++ax) {
                    d += std::abs(static_cast<double>(queries[qi * dim + ax]) - static_cast<double>(db[j * dim + ax]));
                }
            } else if (metric == sp::DistanceKind::cosine) {
                double dot = 0.0, nq_sq = 0.0, nd_sq = 0.0;
                for (std::size_t ax = 0; ax < dim; ++ax) {
                    const double qv = static_cast<double>(queries[qi * dim + ax]);
                    const double dv = static_cast<double>(db[j * dim + ax]);
                    dot += qv * dv;
                    nq_sq += qv * qv;
                    nd_sq += dv * dv;
                }
                if (nq_sq == 0.0 && nd_sq == 0.0) d = 0.0;
                else if (nq_sq == 0.0 || nd_sq == 0.0) d = 1.0;
                else d = 1.0 - std::clamp(dot / (std::sqrt(nq_sq) * std::sqrt(nd_sq)), -1.0, 1.0);
            }
            items.emplace_back(d, static_cast<std::int64_t>(j));
        }
        std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
            return a.first < b.first || (a.first == b.first && a.second < b.second);
        });
        const std::size_t take = std::min(k, ndb);
        for (std::size_t c = 0; c < take; ++c) {
            out.indices[qi * k + c] = items[c].second;
            out.distances[qi * k + c] = items[c].first;
        }
    }
    return out;
}

void assert_knn_equal(const sp::KnnMatchResult& a, const sp::KnnMatchResult& b, double tol, const char* label) {
    require(a.queries == b.queries && a.k == b.k, label);
    require(a.indices.size() == b.indices.size() && a.distances.size() == b.distances.size(), label);
    for (std::size_t i = 0; i < a.indices.size(); ++i) {
        require(a.indices[i] == b.indices[i], label);
        require_near(a.distances[i], b.distances[i], tol, label);
    }
}

void assert_radius_equal(const sp::RadiusMatchResult& a, const sp::RadiusMatchResult& b, double tol, const char* label) {
    require(a.queries == b.queries, label);
    require(a.offsets == b.offsets, label);
    require(a.indices == b.indices, label);
    require(a.distances.size() == b.distances.size(), label);
    for (std::size_t i = 0; i < a.distances.size(); ++i) {
        require_near(a.distances[i], b.distances[i], tol, label);
    }
}

void test_bruteforce_and_kdtree() {
    std::mt19937 rng(12345);
    std::normal_distribution<double> gauss(0.0, 1.0);

    for (std::size_t dim : {std::size_t{2}, std::size_t{3}, std::size_t{11}, std::size_t{32}}) {
        const std::size_t n_db = 400;
        const std::size_t n_q = 64;
        std::vector<double> db64(n_db * dim), q64(n_q * dim);
        std::vector<float> db32(n_db * dim), q32(n_q * dim);
        for (std::size_t i = 0; i < db64.size(); ++i) {
            db64[i] = gauss(rng);
            db32[i] = static_cast<float>(db64[i]);
        }
        for (std::size_t i = 0; i < q64.size(); ++i) {
            q64[i] = gauss(rng);
            q32[i] = static_cast<float>(q64[i]);
        }

        for (auto metric : {sp::DistanceKind::l2, sp::DistanceKind::l2_sq, sp::DistanceKind::l1, sp::DistanceKind::cosine}) {
            const auto bf64 = sp::knn_match_bruteforce(q64.data(), n_q, db64.data(), n_db, dim, 5, metric);
            const auto oracle64 = naive_knn_float(q64.data(), n_q, db64.data(), n_db, dim, 5, metric);
            assert_knn_equal(bf64, oracle64, 1e-11, "bruteforce f64 vs naive");

            const auto bf32 = sp::knn_match_bruteforce(q32.data(), n_q, db32.data(), n_db, dim, 5, metric);
            const auto oracle32 = naive_knn_float(q32.data(), n_q, db32.data(), n_db, dim, 5, metric);
            assert_knn_equal(bf32, oracle32, 1e-4, "bruteforce f32 vs naive");

            if (metric != sp::DistanceKind::cosine) {
                sp::KDTree tree64(db64.data(), n_db, dim, metric, 8);
                const auto kd64 = tree64.query_knn(q64.data(), n_q, 5);
                assert_knn_equal(kd64, bf64, 1e-12, "kdtree f64 vs bf64");

                sp::KDTree tree32(db32.data(), n_db, dim, metric, 8);
                const auto kd32 = tree32.query_knn(q32.data(), n_q, 5);
                assert_knn_equal(kd32, bf32, 1e-5, "kdtree f32 vs bf32");

                const double radius = (metric == sp::DistanceKind::l1) ? (1.5 * static_cast<double>(dim)) : std::sqrt(static_cast<double>(dim));
                const auto rad_bf64 = sp::radius_match_bruteforce(q64.data(), n_q, db64.data(), n_db, dim, radius, metric);
                const auto rad_kd64 = tree64.query_radius(q64.data(), n_q, radius);
                assert_radius_equal(rad_kd64, rad_bf64, 1e-12, "kdtree radius f64 vs bf64");

                const auto rad_bf32 = sp::radius_match_bruteforce(q32.data(), n_q, db32.data(), n_db, dim, radius, metric);
                const auto rad_kd32 = tree32.query_radius(q32.data(), n_q, radius);
                assert_radius_equal(rad_kd32, rad_bf32, 1e-5, "kdtree radius f32 vs bf32");
            }
        }
    }

    // Duplicate points tie-break check for KDTree
    std::vector<double> dup_db = {1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 5.0, 5.0};
    std::vector<double> dup_q = {1.0, 2.0};
    sp::KDTree dup_tree(dup_db.data(), 4, 2, sp::DistanceKind::l2, 1);
    const auto dup_kd = dup_tree.query_knn(dup_q.data(), 1, 2);
    require(dup_kd.indices[0] == 0 && dup_kd.indices[1] == 1, "kdtree tie break");
}

void test_multi_index_hash() {
    std::mt19937 rng(98765);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> bit_dist(0, 255);

    for (std::size_t bytes : {std::size_t{4}, std::size_t{32}, std::size_t{61}}) {
        const std::size_t n_db = 600;
        const std::size_t n_q = 48;
        std::vector<std::uint8_t> db(n_db * bytes);
        for (auto& v : db) v = static_cast<std::uint8_t>(byte_dist(rng));

        // Queries: half noisy perturbations of DB points (small Hamming distance), half random
        std::vector<std::uint8_t> q(n_q * bytes);
        for (std::size_t qi = 0; qi < n_q; ++qi) {
            if (qi < n_q / 2) {
                const std::size_t src = (qi * 13) % n_db;
                std::copy(db.begin() + src * bytes, db.begin() + (src + 1) * bytes, q.begin() + qi * bytes);
                const std::size_t flips = 1 + (qi % 6);
                for (std::size_t f = 0; f < flips; ++f) {
                    const std::size_t bpos = static_cast<std::size_t>(bit_dist(rng)) % (bytes * 8);
                    q[qi * bytes + (bpos >> 3)] ^= static_cast<std::uint8_t>(1u << (bpos & 7));
                }
            } else {
                for (std::size_t b = 0; b < bytes; ++b) {
                    q[qi * bytes + b] = static_cast<std::uint8_t>(byte_dist(rng));
                }
            }
        }

        const auto bf_knn = sp::knn_match_bruteforce_hamming(q.data(), n_q, db.data(), n_db, bytes, 5);
        sp::MultiIndexHash mih(db.data(), n_db, bytes);
        const auto mih_knn = mih.query_knn(q.data(), n_q, 5);
        assert_knn_equal(mih_knn, bf_knn, 0.0, "mih knn vs bf");

        for (std::size_t r : {std::size_t{0}, std::size_t{4}, std::size_t{16}}) {
            const auto bf_rad = sp::radius_match_bruteforce_hamming(q.data(), n_q, db.data(), n_db, bytes, static_cast<double>(r));
            const auto mih_rad = mih.query_radius(q.data(), n_q, r);
            assert_radius_equal(mih_rad, bf_rad, 0.0, "mih radius vs bf");
        }
    }
}

double compute_recall_at_k(const sp::KnnMatchResult& approx, const sp::KnnMatchResult& exact) {
    std::size_t hits = 0;
    std::size_t total = 0;
    const std::size_t k = exact.k;
    for (std::size_t q = 0; q < exact.queries; ++q) {
        const double kth_dist = exact.distances[q * k + (k - 1)];
        for (std::size_t c = 0; c < k; ++c) {
            const std::int64_t idx = approx.indices[q * k + c];
            const double d = approx.distances[q * k + c];
            if (idx < 0) continue;
            bool found = false;
            for (std::size_t ec = 0; ec < k; ++ec) {
                if (exact.indices[q * k + ec] == idx) {
                    found = true;
                    break;
                }
            }
            if (found || d <= kth_dist + 1e-6) {
                ++hits;
            }
        }
        total += k;
    }
    return static_cast<double>(hits) / static_cast<double>(total);
}

void test_hnsw_recall_and_incremental() {
    std::mt19937 rng(777);
    std::normal_distribution<float> gauss(0.0f, 0.2f);
    std::uniform_real_distribution<float> uni(-5.0f, 5.0f);

    const std::size_t dim = 16;
    const std::size_t n_clusters = 15;
    const std::size_t n_db = 1500;
    const std::size_t n_q = 100;

    std::vector<float> centers(n_clusters * dim);
    for (auto& v : centers) v = uni(rng);

    std::vector<float> db(n_db * dim), q(n_q * dim);
    for (std::size_t i = 0; i < n_db; ++i) {
        const std::size_t cl = i % n_clusters;
        for (std::size_t d = 0; d < dim; ++d) db[i * dim + d] = centers[cl * dim + d] + gauss(rng);
    }
    for (std::size_t i = 0; i < n_q; ++i) {
        const std::size_t cl = i % n_clusters;
        for (std::size_t d = 0; d < dim; ++d) q[i * dim + d] = centers[cl * dim + d] + gauss(rng);
    }

    sp::HNSWIndex hnsw(dim, sp::DistanceKind::l2, 16, 200, 64, 42);
    hnsw.add(db.data(), 500, dim);
    hnsw.add(db.data() + 500 * dim, n_db - 500, dim);
    require(hnsw.size() == n_db, "hnsw incremental size");

    const auto exact_l2 = sp::knn_match_bruteforce(q.data(), n_q, db.data(), n_db, dim, 10, sp::DistanceKind::l2);
    const auto approx_l2 = hnsw.query_knn(q.data(), n_q, 10);
    const double recall_l2 = compute_recall_at_k(approx_l2, exact_l2);
    require(recall_l2 >= 0.95, "HNSW L2 recall@10 < 0.95");

    // Cosine HNSW
    sp::HNSWIndex hnsw_cos(dim, sp::DistanceKind::cosine, 16, 200, 64, 42);
    hnsw_cos.add(db.data(), n_db, dim);
    const auto exact_cos = sp::knn_match_bruteforce(q.data(), n_q, db.data(), n_db, dim, 10, sp::DistanceKind::cosine);
    const auto approx_cos = hnsw_cos.query_knn(q.data(), n_q, 10);
    const double recall_cos = compute_recall_at_k(approx_cos, exact_cos);
    require(recall_cos >= 0.95, "HNSW cosine recall@10 < 0.95");

    // Ratio filter check
    const auto knn2 = sp::knn_match_bruteforce(q.data(), n_q, db.data(), n_db, dim, 2, sp::DistanceKind::l2);
    const auto ratio_matches = sp::ratio_filter_matches(knn2, 0.8);
    for (const auto& m : ratio_matches) {
        const std::size_t qi = static_cast<std::size_t>(m.query_idx);
        require(m.train_idx == knn2.indices[qi * 2], "ratio match train_idx");
        require(knn2.distances[qi * 2] < 0.8 * knn2.distances[qi * 2 + 1], "ratio threshold");
    }
}

void test_determinism_threads_and_edge_cases() {
    std::mt19937 rng(4242);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    const std::size_t n_db = 800, n_q = 128, dim = 24;
    std::vector<float> db(n_db * dim), q(n_q * dim);
    for (auto& v : db) v = gauss(rng);
    for (auto& v : q) v = gauss(rng);

    std::vector<std::uint8_t> bdb(n_db * 32), bq(n_q * 32);
    for (std::size_t i = 0; i < bdb.size(); ++i) bdb[i] = static_cast<std::uint8_t>((i * 73 + 11) & 0xFF);
    for (std::size_t i = 0; i < bq.size(); ++i) bq[i] = static_cast<std::uint8_t>((i * 37 + 5) & 0xFF);

    const int prev_threads = slimcv::get_num_threads();
    slimcv::set_num_threads(1);
    const auto bf_1 = sp::knn_match_bruteforce(q.data(), n_q, db.data(), n_db, dim, 5, sp::DistanceKind::l2);
    sp::KDTree kd(db.data(), n_db, dim, sp::DistanceKind::l2);
    const auto kd_1 = kd.query_knn(q.data(), n_q, 5);
    sp::MultiIndexHash mih(bdb.data(), n_db, 32);
    const auto mih_1 = mih.query_knn(bq.data(), n_q, 5);
    sp::HNSWIndex hnsw(dim, sp::DistanceKind::l2, 16, 100, 48, 99);
    hnsw.add(db.data(), n_db, dim);
    const auto hnsw_1 = hnsw.query_knn(q.data(), n_q, 5);

    slimcv::set_num_threads(4);
    const auto bf_4 = sp::knn_match_bruteforce(q.data(), n_q, db.data(), n_db, dim, 5, sp::DistanceKind::l2);
    const auto kd_4 = kd.query_knn(q.data(), n_q, 5);
    const auto mih_4 = mih.query_knn(bq.data(), n_q, 5);
    const auto hnsw_4 = hnsw.query_knn(q.data(), n_q, 5);
    slimcv::set_num_threads(prev_threads);

    assert_knn_equal(bf_1, bf_4, 0.0, "bf 1 vs 4 threads");
    assert_knn_equal(kd_1, kd_4, 0.0, "kd 1 vs 4 threads");
    assert_knn_equal(mih_1, mih_4, 0.0, "mih 1 vs 4 threads");
    assert_knn_equal(hnsw_1, hnsw_4, 0.0, "hnsw 1 vs 4 threads");

    // Edge cases: empty db, n_db < k, k == 0, n_queries == 0
    const auto empty_db_res = sp::knn_match_bruteforce(q.data(), 3, db.data(), 0, dim, 4);
    require(empty_db_res.indices.size() == 12 && empty_db_res.indices[0] == -1 && std::isinf(empty_db_res.distances[0]),
            "empty db padding");

    const auto small_db_res = sp::knn_match_bruteforce(q.data(), 2, db.data(), 2, dim, 5);
    require(small_db_res.indices[0] >= 0 && small_db_res.indices[2] == -1 && std::isinf(small_db_res.distances[2]),
            "n_db < k padding");

    const auto zero_k = sp::knn_match_bruteforce(q.data(), 2, db.data(), n_db, dim, 0);
    require(zero_k.indices.empty() && zero_k.distances.empty() && zero_k.k == 0, "k == 0");

    const auto zero_q = sp::knn_match_bruteforce(q.data(), 0, db.data(), n_db, dim, 3);
    require(zero_q.indices.empty() && zero_q.distances.empty() && zero_q.queries == 0, "n_queries == 0");

    sp::KDTree empty_kd(db.data(), 0, dim);
    const auto ekd_res = empty_kd.query_knn(q.data(), 2, 3);
    require(ekd_res.indices.size() == 6 && ekd_res.indices[0] == -1, "empty kdtree");

    sp::MultiIndexHash empty_mih(bdb.data(), 0, 32);
    const auto emih_res = empty_mih.query_knn(bq.data(), 2, 3);
    require(emih_res.indices.size() == 6 && emih_res.indices[0] == -1, "empty mih");
}

} // namespace

int main() {
    try {
        test_bruteforce_and_kdtree();
        test_multi_index_hash();
        test_hnsw_recall_and_incremental();
        test_determinism_threads_and_edge_cases();
        std::cout << "test_spatial_index_native: ALL PASSED\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
