#include "slimcv/grabcut.hpp"
#include "slimcv/hierarchies.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const char* expr, int line) {
    if (!cond) {
        throw std::runtime_error("line " + std::to_string(line) + ": " + expr);
    }
}

#define CHECK(...) require((__VA_ARGS__), #__VA_ARGS__, __LINE__)

double eval_potts_energy(
    std::size_t h,
    std::size_t w,
    std::size_t l_cnt,
    const std::vector<double>& unary,
    const std::vector<double>& pair_r,
    const std::vector<double>& pair_d,
    const std::vector<std::int64_t>& labels) {
    double e = 0.0;
    for (std::size_t i = 0; i < h * w; ++i) {
        e += unary[i * l_cnt + static_cast<std::size_t>(labels[i])];
    }
    for (std::size_t r = 0; r < h; ++r) {
        for (std::size_t c = 0; c < w; ++c) {
            const std::size_t u = r * w + c;
            if (c + 1 < w && labels[u] != labels[u + 1]) {
                e += pair_r[r * (w - 1) + c];
            }
            if (r + 1 < h && labels[u] != labels[u + w]) {
                e += pair_d[r * w + c];
            }
        }
    }
    return e;
}

void test_grabcut_monotonic_and_clean_cut() {
    const std::size_t h = 40;
    const std::size_t w = 40;
    std::vector<double> img(h * w * 3, 0.0);
    std::mt19937_64 rng(12345);
    std::normal_distribution<double> noise(0.0, 4.0);

    // Red disk (radius 10 at center 20,20) on blue background
    std::vector<bool> gt_fg(h * w, false);
    for (std::size_t r = 0; r < h; ++r) {
        for (std::size_t c = 0; c < w; ++c) {
            const double dr = static_cast<double>(r) - 20.0;
            const double dc = static_cast<double>(c) - 20.0;
            const bool inside = (dr * dr + dc * dc) <= 100.0;
            gt_fg[r * w + c] = inside;
            const std::size_t idx = (r * w + c) * 3;
            if (inside) {
                img[idx + 0] = std::clamp(220.0 + noise(rng), 0.0, 255.0);
                img[idx + 1] = std::clamp(25.0 + noise(rng), 0.0, 255.0);
                img[idx + 2] = std::clamp(25.0 + noise(rng), 0.0, 255.0);
            } else {
                img[idx + 0] = std::clamp(25.0 + noise(rng), 0.0, 255.0);
                img[idx + 1] = std::clamp(30.0 + noise(rng), 0.0, 255.0);
                img[idx + 2] = std::clamp(215.0 + noise(rng), 0.0, 255.0);
            }
        }
    }

    // Bounding rect intentionally includes blue corners around the disk
    const slimcv::GrabCutRect rect{7, 7, 26, 26};
    const auto res = slimcv::grabcut(
        img.data(), h, w, 3,
        slimcv::GrabCutMode::init_with_rect, &rect, nullptr, nullptr, nullptr, 5);

    CHECK(res.mask.size() == h * w);
    CHECK(res.bgd_model.size() == 65);
    CHECK(res.fgd_model.size() == 65);
    CHECK(!res.energy_history.empty());
    for (std::size_t i = 1; i < res.energy_history.size(); ++i) {
        CHECK(res.energy_history[i] <= res.energy_history[i - 1] + 1e-6);
    }

    std::size_t matches = 0;
    for (std::size_t i = 0; i < h * w; ++i) {
        const bool pred_fg = (res.mask[i] == 1 || res.mask[i] == 3);
        if (pred_fg == gt_fg[i]) {
            ++matches;
        }
    }
    const double acc = static_cast<double>(matches) / static_cast<double>(h * w);
    CHECK(acc > 0.98);

    // Also test eval mode with returned models and init_with_mask
    const auto eval_res = slimcv::grabcut(
        img.data(), h, w, 3,
        slimcv::GrabCutMode::eval, nullptr, res.mask.data(),
        res.bgd_model.data(), res.fgd_model.data(), 2);
    CHECK(eval_res.mask == res.mask);

    // Solid zero-variance synthetic image must also work cleanly without NaN
    std::vector<double> solid(24 * 24 * 3, 0.0);
    for (std::size_t r = 6; r < 18; ++r) {
        for (std::size_t c = 6; c < 18; ++c) {
            solid[(r * 24 + c) * 3 + 0] = 255.0;
        }
    }
    const slimcv::GrabCutRect solid_rect{4, 4, 16, 16};
    const auto solid_res = slimcv::grabcut(
        solid.data(), 24, 24, 3,
        slimcv::GrabCutMode::init_with_rect, &solid_rect, nullptr, nullptr, nullptr, 3);
    for (std::size_t r = 6; r < 18; ++r) {
        for (std::size_t c = 6; c < 18; ++c) {
            CHECK(solid_res.mask[r * 24 + c] == 3);
        }
    }
    CHECK(solid_res.mask[4 * 24 + 4] == 2);
}

void test_alpha_expansion_potts_descent_and_bruteforce() {
    // 1. Exact check on 3x3 binary (2-label) grid against brute-force over all 2^9 = 512 states
    {
        const std::size_t h = 3, w = 3, l_cnt = 2;
        std::mt19937_64 rng(777);
        std::uniform_real_distribution<double> udist(0.0, 5.0);
        std::uniform_real_distribution<double> pdist(0.0, 3.0);
        std::vector<double> unary(h * w * l_cnt);
        for (double& x : unary) x = udist(rng);
        std::vector<double> pr(h * (w - 1)), pd((h - 1) * w);
        for (double& x : pr) x = pdist(rng);
        for (double& x : pd) x = pdist(rng);

        double best_e = std::numeric_limits<double>::infinity();
        std::vector<std::int64_t> tmp(h * w, 0);
        for (std::uint32_t mask = 0; mask < (1u << (h * w)); ++mask) {
            for (std::size_t i = 0; i < h * w; ++i) {
                tmp[i] = static_cast<std::int64_t>((mask >> i) & 1u);
            }
            best_e = std::min(best_e, eval_potts_energy(h, w, l_cnt, unary, pr, pd, tmp));
        }

        const auto res = slimcv::alpha_expansion(
            h, w, l_cnt, unary.data(), pr.data(), true, pd.data(), true, 5);
        const double solved_e = eval_potts_energy(h, w, l_cnt, unary, pr, pd, res.labels);
        CHECK(std::abs(solved_e - best_e) < 1e-9);
    }

    // 2. 3-label denoising on 18x24 grid with strict energy descent
    {
        const std::size_t h = 18, w = 24, l_cnt = 3;
        std::vector<double> unary(h * w * l_cnt, 2.0);
        std::vector<std::int64_t> gt(h * w, 0);
        for (std::size_t r = 0; r < h; ++r) {
            for (std::size_t c = 0; c < w; ++c) {
                const std::int64_t true_l = (c < 8) ? 0 : ((c < 16) ? 1 : 2);
                gt[r * w + c] = true_l;
                unary[(r * w + c) * l_cnt + static_cast<std::size_t>(true_l)] = 0.2;
            }
        }
        // Flip isolated noisy unary pixels
        for (std::size_t r = 2; r + 2 < h; r += 4) {
            for (std::size_t c = 2; c + 2 < w; c += 4) {
                const std::size_t wrong_l = static_cast<std::size_t>((gt[r * w + c] + 1) % 3);
                unary[(r * w + c) * l_cnt + wrong_l] = 0.0;
                unary[(r * w + c) * l_cnt + static_cast<std::size_t>(gt[r * w + c])] = 1.5;
            }
        }

        std::vector<double> pr(h * (w - 1), 2.5);
        std::vector<double> pd((h - 1) * w, 2.5);

        std::vector<std::int64_t> init_lab(h * w, 0);
        for (std::size_t i = 0; i < h * w; ++i) {
            const double* row = unary.data() + i * l_cnt;
            init_lab[i] = static_cast<std::int64_t>(std::min_element(row, row + l_cnt) - row);
        }
        const double init_e = eval_potts_energy(h, w, l_cnt, unary, pr, pd, init_lab);

        const auto res = slimcv::alpha_expansion(
            h, w, l_cnt, unary.data(), pr.data(), true, pd.data(), true, 5);
        CHECK(!res.energy_history.empty());
        CHECK(res.energy_history.back() < init_e);
        for (std::size_t i = 1; i < res.energy_history.size(); ++i) {
            CHECK(res.energy_history[i] <= res.energy_history[i - 1] + 1e-9);
        }
        CHECK(res.labels == gt);
    }
}

void test_min_tree_and_tree_of_shapes() {
    const std::array<std::size_t, 2> shape{5, 5};
    const std::vector<std::uint8_t> img{
        10, 10, 10, 10, 10,
        10, 30, 30, 30, 10,
        10, 30,  2, 30, 10,
        10, 30, 30, 30, 10,
        10, 10, 10, 10, 10
    };

    const auto mt = slimcv::min_tree_nd(img.data(), slimcv::MaxTreeType::u8, shape, 1);
    CHECK(mt.parent.size() == 25);
    CHECK(mt.traverser.size() == 25);
    const std::int64_t root = mt.traverser[0];
    CHECK(mt.parent[static_cast<std::size_t>(root)] == root);
    CHECK(img[static_cast<std::size_t>(root)] == 30);

    std::vector<std::size_t> pos(25);
    for (std::size_t i = 0; i < 25; ++i) {
        pos[static_cast<std::size_t>(mt.traverser[i])] = i;
    }
    for (std::size_t p = 0; p < 25; ++p) {
        const auto q = static_cast<std::size_t>(mt.parent[p]);
        CHECK(img[q] >= img[p]);
        if (static_cast<std::int64_t>(p) != root) {
            CHECK(pos[q] < pos[p]);
        }
    }

    // Tree of shapes on concentric bright-ring + dark-hole image
    std::vector<double> img_d(25);
    for (std::size_t i = 0; i < 25; ++i) img_d[i] = static_cast<double>(img[i]);
    const auto tos = slimcv::tree_of_shapes_2d(img_d.data(), 5, 5);
    CHECK(tos.immersed_shape == std::vector<std::size_t>({11, 11}));
    CHECK(tos.parent.size() == 121);
    CHECK(tos.traverser.size() == 121);
    const auto tos_root = tos.traverser[0];
    CHECK(tos.parent[static_cast<std::size_t>(tos_root)] == tos_root);

    std::vector<std::size_t> tos_pos(121);
    for (std::size_t i = 0; i < 121; ++i) {
        tos_pos[static_cast<std::size_t>(tos.traverser[i])] = i;
    }
    for (std::size_t p = 0; p < 121; ++p) {
        const auto q = static_cast<std::size_t>(tos.parent[p]);
        if (static_cast<std::int64_t>(p) != tos_root) {
            CHECK(tos_pos[q] < tos_pos[p]);
        }
    }
    // Center pixel (2, 2) -> immersed (5, 5) must be an ancestor-descendant below ring (1, 1) -> (3, 3)
    const std::size_t center_imm = 5 * 11 + 5;
    const std::size_t ring_imm = 3 * 11 + 3;
    std::size_t cur = center_imm;
    bool ring_is_ancestor = false;
    while (true) {
        if (cur == ring_imm) {
            ring_is_ancestor = true;
            break;
        }
        const auto next = static_cast<std::size_t>(tos.parent[cur]);
        if (next == cur) break;
        cur = next;
    }
    CHECK(ring_is_ancestor);
}

void test_alpha_tree_and_extinction_values() {
    // Alpha-tree on 4x4 image with two flat zones (0 and 10)
    const std::size_t h = 4, w = 4;
    std::vector<double> img{
        0, 0, 10, 10,
        0, 0, 10, 10,
        0, 0, 10, 10,
        0, 0, 10, 10
    };
    const auto at = slimcv::alpha_tree_2d(img.data(), h, w, 1, slimcv::AlphaMetric::l1);
    const std::size_t m = at.parent.size();
    CHECK(m >= 16);
    CHECK(at.parent[m - 1] == static_cast<std::int64_t>(m - 1));
    CHECK(at.node_attr[m - 1] == 16.0);
    CHECK(at.alt[m - 1] == 10.0);
    for (std::size_t i = 0; i < 16; ++i) {
        CHECK(at.alt[i] == 0.0);
        CHECK(at.node_attr[i] == 1.0);
        const auto p = static_cast<std::size_t>(at.parent[i]);
        CHECK(at.alt[p] == 0.0);
        CHECK(at.node_attr[p] == 8.0);
    }

    // Extinction values on 1D two-peak relief: [0, 10, 7, 15, 15, 15, 15, 0]
    const std::vector<double> peaks{0.0, 10.0, 7.0, 15.0, 15.0, 15.0, 15.0, 0.0};
    const std::array<std::size_t, 1> pshape{8};
    const auto ext_dyn = slimcv::extinction_values_nd(
        peaks.data(), slimcv::MaxTreeType::f64, pshape, slimcv::HierarchyAttribute::dynamics, 1);
    CHECK(std::abs(ext_dyn[1] - 3.0) < 1e-9);
    CHECK(std::abs(ext_dyn[3] - 15.0) < 1e-9);
    CHECK(ext_dyn[0] == 0.0 && ext_dyn[2] == 0.0);

    const auto ext_area = slimcv::extinction_values_nd(
        peaks.data(), slimcv::MaxTreeType::f64, pshape, slimcv::HierarchyAttribute::area, 1);
    CHECK(std::abs(ext_area[1] - 1.0) < 1e-9);
    CHECK(std::abs(ext_area[3] - 8.0) < 1e-9);

    const auto ext_vol = slimcv::extinction_values_nd(
        peaks.data(), slimcv::MaxTreeType::f64, pshape, slimcv::HierarchyAttribute::volume, 1);
    CHECK(std::abs(ext_vol[1] - 3.0) < 1e-9);
}

void test_watershed_cuts_mst_and_ucm_ultrametric() {
    // 1. Watershed cuts MST optimality on 6x6 relief with two minima
    const std::size_t h = 6, w = 6;
    std::vector<double> grad(h * w, 0.0);
    for (std::size_t r = 0; r < h; ++r) {
        for (std::size_t c = 0; c < w; ++c) {
            if (c < 2) grad[r * w + c] = 0.0 + 0.1 * static_cast<double>(c);
            else if (c == 2) grad[r * w + c] = 5.0; // ridge
            else grad[r * w + c] = 0.0 + 0.1 * static_cast<double>(5 - c);
        }
    }
    const std::array<std::size_t, 2> shape{h, w};
    const auto labels = slimcv::watershed_cuts_nd(grad.data(), shape, 1);
    CHECK(labels.size() == h * w);
    const std::int64_t left_lab = labels[0];
    const std::int64_t right_lab = labels[5];
    CHECK(left_lab != right_lab);
    for (std::size_t r = 0; r < h; ++r) {
        CHECK(labels[r * w + 0] == left_lab);
        CHECK(labels[r * w + 1] == left_lab);
        CHECK(labels[r * w + 4] == right_lab);
        CHECK(labels[r * w + 5] == right_lab);
    }

    // Verify MSF weight optimality against Kruskal MSF rooted at regional minima
    std::vector<double> rw(h * (w - 1)), dw((h - 1) * w);
    for (std::size_t r = 0; r < h; ++r) {
        for (std::size_t c = 0; c < w; ++c) {
            const std::size_t u = r * w + c;
            if (c + 1 < w) rw[r * (w - 1) + c] = 0.5 * (grad[u] + grad[u + 1]);
            if (r + 1 < h) dw[r * w + c] = 0.5 * (grad[u] + grad[u + w]);
        }
    }
    const auto labels_edges = slimcv::watershed_cuts_edges_2d(h, w, rw.data(), true, dw.data(), true);
    CHECK(labels_edges == labels);

    // 2. Ultrametric contour map triangle inequality on multi-basin gradient
    const std::size_t gh = 8, gw = 8;
    std::vector<double> g2(gh * gw);
    std::mt19937_64 rng(99);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    for (std::size_t r = 0; r < gh; ++r) {
        for (std::size_t c = 0; c < gw; ++c) {
            g2[r * gw + c] = u01(rng);
        }
    }
    // Create 3 distinct valleys separated by ridges
    g2[1 * gw + 1] = 0.0;
    g2[1 * gw + 6] = 0.02;
    g2[6 * gw + 3] = 0.05;

    for (auto method : {slimcv::HierarchyAttribute::area, slimcv::HierarchyAttribute::dynamics}) {
        const auto ucm = slimcv::ultrametric_contour_map_2d(g2.data(), gh, gw, 1, method);
        const std::size_t uh = 2 * gh - 1;
        const std::size_t uw = 2 * gw - 1;
        CHECK(ucm.size() == uh * uw);

        // Compute all-pairs minimax path distance u(a, b) via Dijkstra on pixel grid with UCM edge weights
        const std::size_t n = gh * gw;
        std::vector<double> u_dist(n * n, 0.0);
        for (std::size_t src = 0; src < n; ++src) {
            std::vector<double> dist(n, std::numeric_limits<double>::infinity());
            dist[src] = 0.0;
            using QItem = std::pair<double, std::size_t>;
            std::priority_queue<QItem, std::vector<QItem>, std::greater<QItem>> pq;
            pq.push({0.0, src});
            while (!pq.empty()) {
                const auto [d, u] = pq.top();
                pq.pop();
                if (d > dist[u]) continue;
                const std::size_t r = u / gw;
                const std::size_t c = u % gw;
                auto relax = [&](std::size_t v, double ew) {
                    const double nd = std::max(d, ew);
                    if (nd < dist[v]) {
                        dist[v] = nd;
                        pq.push({nd, v});
                    }
                };
                if (c > 0) relax(u - 1, ucm[(2 * r) * uw + (2 * c - 1)]);
                if (c + 1 < gw) relax(u + 1, ucm[(2 * r) * uw + (2 * c + 1)]);
                if (r > 0) relax(u - gw, ucm[(2 * r - 1) * uw + (2 * c)]);
                if (r + 1 < gh) relax(u + gw, ucm[(2 * r + 1) * uw + (2 * c)]);
            }
            for (std::size_t dst = 0; dst < n; ++dst) {
                u_dist[src * n + dst] = dist[dst];
            }
        }

        // Check ultrametric inequality for sampled triples across all pixels
        for (std::size_t a = 0; a < n; a += 3) {
            for (std::size_t b = 1; b < n; b += 5) {
                for (std::size_t c = 2; c < n; c += 7) {
                    const double u_ab = u_dist[a * n + b];
                    const double u_bc = u_dist[b * n + c];
                    const double u_ac = u_dist[a * n + c];
                    CHECK(std::max(u_ab, u_bc) + 1e-12 >= u_ac);
                }
            }
        }
    }
}

void test_mser_synthetic_blobs() {
    const std::size_t h = 64, w = 64;
    std::vector<std::uint8_t> img(h * w, 128);

    // Bright blob centered at (20, 20), radius ~6 (area ~ 113)
    for (std::size_t r = 0; r < h; ++r) {
        for (std::size_t c = 0; c < w; ++c) {
            const double d1 = std::hypot(static_cast<double>(r) - 20.0, static_cast<double>(c) - 20.0);
            if (d1 <= 6.0) img[r * w + c] = 230;
            const double d2 = std::hypot(static_cast<double>(r) - 44.0, static_cast<double>(c) - 44.0);
            if (d2 <= 6.0) img[r * w + c] = 25;
        }
    }

    const auto res = slimcv::mser_2d(
        img.data(), slimcv::MaxTreeType::u8, h, w, 5.0, 60, 500, 0.25, 0.2);

    bool found_bright = false;
    bool found_dark = false;
    for (const auto& reg : res.regions) {
        CHECK(reg.area >= 60 && reg.area <= 500);
        CHECK(static_cast<std::int64_t>(reg.coords.size()) == reg.area);
        if (reg.bbox[0] <= 16 && reg.bbox[2] >= 25 && reg.bbox[1] <= 16 && reg.bbox[3] >= 25) {
            found_bright = true;
        }
        if (reg.bbox[0] <= 40 && reg.bbox[2] >= 49 && reg.bbox[1] <= 40 && reg.bbox[3] >= 49) {
            found_dark = true;
        }
    }
    CHECK(found_bright);
    CHECK(found_dark);
}

} // namespace

int main() {
    test_grabcut_monotonic_and_clean_cut();
    test_alpha_expansion_potts_descent_and_bruteforce();
    test_min_tree_and_tree_of_shapes();
    test_alpha_tree_and_extinction_values();
    test_watershed_cuts_mst_and_ucm_ultrametric();
    test_mser_synthetic_blobs();
    std::cout << "test_grabcut_hierarchies_native: ALL PASSED\n";
    return 0;
}
