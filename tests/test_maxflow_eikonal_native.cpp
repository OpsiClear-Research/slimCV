#include "slimcv/eikonal.hpp"
#include "slimcv/maxflow.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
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

double compute_cut_capacity(
    std::size_t n_nodes,
    const std::vector<double>& t_source,
    const std::vector<double>& t_sink,
    const std::vector<std::int64_t>& eu,
    const std::vector<std::int64_t>& ev,
    const std::vector<double>& cuv,
    const std::vector<double>* cvu,
    const std::vector<std::uint8_t>& labels) {
    CHECK(labels.size() == n_nodes);
    double cut = 0.0;
    for (std::size_t i = 0; i < n_nodes; ++i) {
        if (labels[i] == 0) {
            cut += t_sink[i];   // S-side node cuts u -> T
        } else {
            cut += t_source[i]; // T-side node cuts S -> u
        }
    }
    for (std::size_t e = 0; e < eu.size(); ++e) {
        const auto u = static_cast<std::size_t>(eu[e]);
        const auto v = static_cast<std::size_t>(ev[e]);
        if (labels[u] == 0 && labels[v] == 1) {
            cut += cuv[e];
        } else if (cvu && labels[v] == 0 && labels[u] == 1) {
            cut += (*cvu)[e];
        }
    }
    return cut;
}

void test_maxflow_clrs_directed() {
    // Classic 6-node (4 internal + S + T) CLRS max-flow example -> exact flow = 23
    const std::size_t n = 4;
    const std::vector<double> ts{16.0, 13.0, 0.0, 0.0};
    const std::vector<double> tt{0.0, 0.0, 20.0, 4.0};
    const std::vector<std::int64_t> eu{0, 1, 0, 1, 2, 3};
    const std::vector<std::int64_t> ev{1, 0, 2, 3, 1, 2};
    const std::vector<double> cuv{10.0, 4.0, 12.0, 14.0, 9.0, 7.0};

    auto r_bk = slimcv::maxflow::maxflow_bk(n, ts.data(), tt.data(), eu.size(), eu.data(), ev.data(), cuv.data());
    auto r_pr = slimcv::maxflow::maxflow_push_relabel(n, ts.data(), tt.data(), eu.size(), eu.data(), ev.data(), cuv.data());

    CHECK(std::abs(r_bk.flow - 23.0) < 1e-9);
    CHECK(std::abs(r_pr.flow - 23.0) < 1e-9);
    CHECK(std::abs(compute_cut_capacity(n, ts, tt, eu, ev, cuv, nullptr, r_bk.labels) - 23.0) < 1e-9);
    CHECK(std::abs(compute_cut_capacity(n, ts, tt, eu, ev, cuv, nullptr, r_pr.labels) - 23.0) < 1e-9);

    // Also test CSR entry points
    const std::vector<std::int64_t> indptr{0, 2, 4, 5, 6};
    const std::vector<std::int64_t> indices{1, 2, 0, 3, 1, 2};
    const std::vector<double> csr_cap{10.0, 12.0, 4.0, 14.0, 9.0, 7.0};
    auto r_bk_csr = slimcv::maxflow::maxflow_bk_csr(n, ts.data(), tt.data(), indptr, indices, csr_cap);
    auto r_pr_csr = slimcv::maxflow::maxflow_push_relabel_csr(n, ts.data(), tt.data(), indptr, indices, csr_cap);
    CHECK(std::abs(r_bk_csr.flow - 23.0) < 1e-9);
    CHECK(std::abs(r_pr_csr.flow - 23.0) < 1e-9);
}

void test_maxflow_random_sparse_parity() {
    std::mt19937_64 rng(42);
    std::uniform_real_distribution<double> cap_dist(0.0, 10.0);
    std::uniform_real_distribution<double> term_prob(0.0, 1.0);

    for (int trial = 0; trial < 40; ++trial) {
        const std::size_t n = 6 + static_cast<std::size_t>(trial % 30);
        const std::size_t m = n * 3;
        std::vector<double> ts(n, 0.0), tt(n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            if (term_prob(rng) < 0.4) ts[i] = cap_dist(rng);
            if (term_prob(rng) < 0.4) tt[i] = cap_dist(rng);
        }

        std::uniform_int_distribution<std::int64_t> node_dist(0, static_cast<std::int64_t>(n - 1));
        std::vector<std::int64_t> eu(m), ev(m);
        std::vector<double> cuv(m), cvu(m);
        for (std::size_t e = 0; e < m; ++e) {
            eu[e] = node_dist(rng);
            ev[e] = node_dist(rng);
            cuv[e] = cap_dist(rng);
            cvu[e] = (trial % 2 == 0) ? cap_dist(rng) : 0.0;
        }

        auto r_bk = slimcv::maxflow::maxflow_bk(
            n, ts.data(), tt.data(), m, eu.data(), ev.data(), cuv.data(),
            (trial % 2 == 0) ? cvu.data() : nullptr);
        auto r_pr = slimcv::maxflow::maxflow_push_relabel(
            n, ts.data(), tt.data(), m, eu.data(), ev.data(), cuv.data(),
            (trial % 2 == 0) ? cvu.data() : nullptr);

        CHECK(std::abs(r_bk.flow - r_pr.flow) < 1e-9);
        const double cut_bk = compute_cut_capacity(
            n, ts, tt, eu, ev, cuv, (trial % 2 == 0) ? &cvu : nullptr, r_bk.labels);
        const double cut_pr = compute_cut_capacity(
            n, ts, tt, eu, ev, cuv, (trial % 2 == 0) ? &cvu : nullptr, r_pr.labels);
        CHECK(std::abs(cut_bk - r_bk.flow) < 1e-9);
        CHECK(std::abs(cut_pr - r_pr.flow) < 1e-9);
    }
}

void test_maxflow_grid_and_reuse() {
    // 1. 8-connected 12x16 grid vs sparse push-relabel
    const std::size_t H = 12, W = 16, N = H * W;
    std::mt19937_64 rng(1337);
    std::uniform_real_distribution<double> u01(0.0, 5.0);

    std::vector<double> src(N), snk(N), right(N), down(N), d1(N), d2(N);
    for (std::size_t i = 0; i < N; ++i) {
        src[i] = u01(rng);
        snk[i] = u01(rng);
        right[i] = u01(rng);
        down[i] = u01(rng);
        d1[i] = u01(rng);
        d2[i] = u01(rng);
    }

    auto gres = slimcv::maxflow::maxflow_grid_2d(
        H, W, src.data(), snk.data(), right.data(), down.data(), d1.data(), d2.data());

    std::vector<std::int64_t> eu, ev;
    std::vector<double> cap;
    for (std::size_t r = 0; r < H; ++r) {
        for (std::size_t c = 0; c < W; ++c) {
            const std::size_t u = r * W + c;
            if (c + 1 < W) {
                eu.push_back(static_cast<std::int64_t>(u));
                ev.push_back(static_cast<std::int64_t>(u + 1));
                cap.push_back(right[u]);
            }
            if (r + 1 < H) {
                eu.push_back(static_cast<std::int64_t>(u));
                ev.push_back(static_cast<std::int64_t>(u + W));
                cap.push_back(down[u]);
            }
            if (r + 1 < H && c + 1 < W) {
                eu.push_back(static_cast<std::int64_t>(u));
                ev.push_back(static_cast<std::int64_t>(u + W + 1));
                cap.push_back(d1[u]);
            }
            if (r + 1 < H && c > 0) {
                eu.push_back(static_cast<std::int64_t>(u));
                ev.push_back(static_cast<std::int64_t>(u + W - 1));
                cap.push_back(d2[u]);
            }
        }
    }
    auto sres = slimcv::maxflow::maxflow_push_relabel(
        N, src.data(), snk.data(), eu.size(), eu.data(), ev.data(), cap.data(), cap.data());
    CHECK(std::abs(gres.flow - sres.flow) < 1e-9);
    CHECK(std::abs(compute_cut_capacity(N, src, snk, eu, ev, cap, &cap, gres.labels) - gres.flow) < 1e-9);

    // 2. Iterative GrabCut-style tree reuse with negative t_cap deltas
    slimcv::maxflow::GridGraph2D reuse_graph(H, W, true);
    reuse_graph.set_grid_edges(right.data(), false, down.data(), false, d1.data(), false, d2.data(), false);
    for (std::size_t i = 0; i < N; ++i) {
        reuse_graph.set_tweights(i, src[i], snk[i]);
    }
    const double f0 = reuse_graph.solve(true);
    CHECK(std::abs(f0 - sres.flow) < 1e-9);

    for (int iter = 0; iter < 6; ++iter) {
        // Modify half of the nodes, including strong negative deltas and sign flips
        for (std::size_t i = 0; i < N; ++i) {
            if ((i + static_cast<std::size_t>(iter)) % 2 == 0) {
                src[i] = (iter % 3 == 0) ? 0.0 : u01(rng) * 2.0;
                snk[i] = (iter % 3 == 1) ? 0.0 : u01(rng) * 2.0;
                reuse_graph.set_tweights(i, src[i], snk[i]);
            }
        }
        const double f_reuse = reuse_graph.solve(true);
        auto r_reuse = reuse_graph.result();

        auto r_fresh = slimcv::maxflow::maxflow_grid_2d(
            H, W, src.data(), snk.data(), right.data(), down.data(), d1.data(), d2.data());
        CHECK(std::abs(f_reuse - r_fresh.flow) < 1e-9);
        const double cut_reuse = compute_cut_capacity(N, src, snk, eu, ev, cap, &cap, r_reuse.labels);
        CHECK(std::abs(cut_reuse - f_reuse) < 1e-9);
    }
}

void test_maxflow_grid_3d_and_seg() {
    // 3D 6-connected volume 4x5x6
    const std::size_t D = 4, H = 5, W = 6, N = D * H * W;
    std::mt19937_64 rng(99);
    std::uniform_real_distribution<double> u(0.0, 3.0);
    std::vector<double> src(N), snk(N), dz(N), dy(N), dx(N);
    for (std::size_t i = 0; i < N; ++i) {
        src[i] = u(rng);
        snk[i] = u(rng);
        dz[i] = u(rng);
        dy[i] = u(rng);
        dx[i] = u(rng);
    }
    auto r3 = slimcv::maxflow::maxflow_grid_3d(D, H, W, src.data(), snk.data(), dz.data(), dy.data(), dx.data());

    std::vector<std::int64_t> eu, ev;
    std::vector<double> cap;
    for (std::size_t z = 0; z < D; ++z) {
        for (std::size_t y = 0; y < H; ++y) {
            for (std::size_t x = 0; x < W; ++x) {
                const std::size_t id = (z * H + y) * W + x;
                if (z + 1 < D) { eu.push_back(static_cast<std::int64_t>(id)); ev.push_back(static_cast<std::int64_t>(id + H * W)); cap.push_back(dz[id]); }
                if (y + 1 < H) { eu.push_back(static_cast<std::int64_t>(id)); ev.push_back(static_cast<std::int64_t>(id + W)); cap.push_back(dy[id]); }
                if (x + 1 < W) { eu.push_back(static_cast<std::int64_t>(id)); ev.push_back(static_cast<std::int64_t>(id + 1)); cap.push_back(dx[id]); }
            }
        }
    }
    auto r_pr = slimcv::maxflow::maxflow_push_relabel(
        N, src.data(), snk.data(), eu.size(), eu.data(), ev.data(), cap.data(), cap.data());
    CHECK(std::abs(r3.flow - r_pr.flow) < 1e-9);

    // Toy segmentation: 8x8 foreground center 4x4 vs background border
    const std::size_t S = 8;
    std::vector<double> fg(S * S, 0.5), bg(S * S, 5.0), r_cap(S * S, 1.0), d_cap(S * S, 1.0);
    for (std::size_t r = 2; r < 6; ++r) {
        for (std::size_t c = 2; c < 6; ++c) {
            fg[r * S + c] = 5.0;
            bg[r * S + c] = 0.5;
        }
    }
    auto seg = slimcv::maxflow::maxflow_grid_2d(S, S, fg.data(), bg.data(), r_cap.data(), d_cap.data());
    for (std::size_t r = 0; r < S; ++r) {
        for (std::size_t c = 0; c < S; ++c) {
            const bool inside = (r >= 2 && r < 6 && c >= 2 && c < 6);
            CHECK(seg.labels[r * S + c] == (inside ? 0 : 1));
        }
    }
}

void test_eikonal_circle_and_anisotropic() {
    const std::size_t H = 51, W = 51;
    const std::array<std::size_t, 2> shape{H, W};
    std::vector<double> speed(H * W, 1.0);
    std::vector<std::uint8_t> seeds(H * W, 0);
    seeds[25 * W + 25] = 1;

    auto t_fmm = slimcv::eikonal::fast_marching_nd(shape, speed.data(), seeds.data());
    auto t_fsm = slimcv::eikonal::fast_sweeping_2d(H, W, speed.data(), seeds.data(), nullptr, 1.0, 1.0, 1e-12, 50);

    CHECK(t_fmm.size() == H * W && t_fsm.size() == H * W);
    double max_err = 0.0;
    for (std::size_t r = 0; r < H; ++r) {
        for (std::size_t c = 0; c < W; ++c) {
            const std::size_t i = r * W + c;
            CHECK(std::abs(t_fmm[i] - t_fsm[i]) < 1e-10);
            const double exact = std::hypot(static_cast<double>(r) - 25.0, static_cast<double>(c) - 25.0);
            max_err = std::max(max_err, std::abs(t_fmm[i] - exact));
        }
    }
    // First-order Godunov error on 51x51 unit grid (R_max ~ 35.35) is ~0.95 (< 1.1)
    CHECK(max_err < 1.1);
    // Exact along coordinate axes
    for (std::size_t k = 0; k <= 25; ++k) {
        CHECK(std::abs(t_fmm[(25 + k) * W + 25] - static_cast<double>(k)) < 1e-12);
        CHECK(std::abs(t_fmm[25 * W + (25 + k)] - static_cast<double>(k)) < 1e-12);
    }

    // Anisotropic spacing + nonzero seed value
    const std::array<double, 2> sp{2.0, 0.5};
    std::vector<double> sval(H * W, 3.5);
    auto ta_fmm = slimcv::eikonal::fast_marching_nd(shape, speed.data(), seeds.data(), sval.data(), sp.data());
    auto ta_fsm = slimcv::eikonal::fast_sweeping_nd(shape, speed.data(), seeds.data(), sval.data(), sp.data(), 1e-12, 50);
    for (std::size_t i = 0; i < H * W; ++i) {
        CHECK(std::abs(ta_fmm[i] - ta_fsm[i]) < 1e-10);
    }
    CHECK(std::abs(ta_fmm[25 * W + 25] - 3.5) < 1e-12);
    CHECK(std::abs(ta_fmm[30 * W + 25] - (3.5 + 5.0 * 2.0)) < 1e-12);
    CHECK(std::abs(ta_fmm[25 * W + 30] - (3.5 + 5.0 * 0.5)) < 1e-12);
}

void test_eikonal_variable_speed_and_obstacles() {
    // 1. 1D analytical variable speed F(x) = 1 + 0.5 * x -> T(x) = 2 * ln(1 + 0.5 * x)
    {
        const std::size_t N = 1001;
        const double dx = 0.004;
        const std::array<std::size_t, 1> shape{N};
        const std::array<double, 1> sp{dx};
        std::vector<double> speed(N);
        std::vector<std::uint8_t> seeds(N, 0);
        seeds[0] = 1;
        for (std::size_t i = 0; i < N; ++i) {
            speed[i] = 1.0 + 0.5 * static_cast<double>(i) * dx;
        }
        auto tfmm = slimcv::eikonal::fast_marching_nd(shape, speed.data(), seeds.data(), nullptr, sp.data());
        auto tfsm = slimcv::eikonal::fast_sweeping_nd(shape, speed.data(), seeds.data(), nullptr, sp.data(), 1e-12, 10);
        for (std::size_t i = 0; i < N; ++i) {
            CHECK(std::abs(tfmm[i] - tfsm[i]) < 1e-11);
            const double x = static_cast<double>(i) * dx;
            const double exact = 2.0 * std::log(1.0 + 0.5 * x);
            CHECK(std::abs(tfmm[i] - exact) < 5e-3);
        }
    }

    // 2. 2D obstacle wall wrapping + enclosed unreachable room
    {
        const std::size_t H = 25, W = 25;
        const std::array<std::size_t, 2> shape{H, W};
        std::vector<double> speed(H * W, 1.0);
        // Horizontal wall at r = 12 except gap at c = 1..2
        for (std::size_t c = 0; c < W; ++c) {
            if (c != 1 && c != 2) {
                speed[12 * W + c] = 0.0;
            }
        }
        // Closed 3x3 box around (20, 20)
        for (std::size_t r = 18; r <= 22; ++r) {
            for (std::size_t c = 18; c <= 22; ++c) {
                if (r == 18 || r == 22 || c == 18 || c == 22) {
                    speed[r * W + c] = 0.0;
                }
            }
        }
        std::vector<std::uint8_t> seeds(H * W, 0);
        seeds[5 * W + 20] = 1;

        auto t_fmm = slimcv::eikonal::fast_marching_nd(shape, speed.data(), seeds.data());
        auto t_fsm = slimcv::eikonal::fast_sweeping_2d(H, W, speed.data(), seeds.data(), nullptr, 1.0, 1.0, 1e-10, 80);

        for (std::size_t i = 0; i < H * W; ++i) {
            if (std::isinf(t_fmm[i])) {
                CHECK(std::isinf(t_fsm[i]));
            } else {
                CHECK(std::abs(t_fmm[i] - t_fsm[i]) < 1e-9);
            }
        }
        // Wall pixel is +inf
        CHECK(std::isinf(t_fmm[12 * W + 15]));
        // Enclosed room pixel (20, 20) is +inf
        CHECK(std::isinf(t_fmm[20 * W + 20]));
        // Pixel (16, 20) must wrap around through c=2 -> time > direct distance 11
        CHECK(std::isfinite(t_fmm[16 * W + 20]));
        CHECK(t_fmm[16 * W + 20] > 30.0);
    }

    // 3. 3D FMM vs FSM parity
    {
        const std::size_t D = 9, H = 10, W = 11;
        const std::array<std::size_t, 3> shape{D, H, W};
        const std::array<double, 3> sp{1.5, 1.0, 0.8};
        std::vector<double> speed(D * H * W, 1.2);
        speed[4 * H * W + 5 * W + 5] = 0.0; // obstacle voxel
        std::vector<std::uint8_t> seeds(D * H * W, 0);
        seeds[1 * H * W + 2 * W + 3] = 1;

        auto t3_fmm = slimcv::eikonal::fast_marching_nd(shape, speed.data(), seeds.data(), nullptr, sp.data());
        auto t3_fsm = slimcv::eikonal::fast_sweeping_3d(D, H, W, speed.data(), seeds.data(), nullptr, sp[0], sp[1], sp[2], 1e-10, 50);
        for (std::size_t i = 0; i < D * H * W; ++i) {
            if (std::isinf(t3_fmm[i])) {
                CHECK(std::isinf(t3_fsm[i]));
            } else {
                CHECK(std::abs(t3_fmm[i] - t3_fsm[i]) < 1e-9);
            }
        }
    }
}

} // namespace

int main() {
    try {
        test_maxflow_clrs_directed();
        std::cout << "clrs ok\n";
        test_maxflow_random_sparse_parity();
        std::cout << "random sparse ok\n";
        test_maxflow_grid_and_reuse();
        std::cout << "grid and reuse ok\n";
        test_maxflow_grid_3d_and_seg();
        std::cout << "grid 3d ok\n";
        test_eikonal_circle_and_anisotropic();
        std::cout << "eikonal circle ok\n";
        test_eikonal_variable_speed_and_obstacles();
        std::cout << "test_maxflow_eikonal_native: all checks passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAILED: " << e.what() << "\n";
        return 1;
    }
}
