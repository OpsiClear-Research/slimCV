#include "slimcv/distance_transform.hpp"
#include "slimcv/gpu_dispatch.hpp"
#include "slimcv/gpu_kernels.hpp"
#include "slimcv/poisson_inpaint.hpp"
#include "slimcv/remap.hpp"
#include "slimcv/spatial_index.hpp"
#include "slimcv/stereo.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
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

struct ScopedBackendEnv {
    std::string prev;
    bool had_prev = false;

    explicit ScopedBackendEnv(const char* value) {
#ifdef _MSC_VER
        char buf[64]{};
        std::size_t len = 0;
        if (getenv_s(&len, buf, sizeof(buf), "SLIMCV_PIPELINE_BACKEND") == 0 && len > 1) {
            had_prev = true;
            prev = buf;
        }
        _putenv_s("SLIMCV_PIPELINE_BACKEND", value ? value : "");
#else
        if (const char* p = std::getenv("SLIMCV_PIPELINE_BACKEND")) {
            had_prev = true;
            prev = p;
        }
        if (value) setenv("SLIMCV_PIPELINE_BACKEND", value, 1);
        else unsetenv("SLIMCV_PIPELINE_BACKEND");
#endif
    }

    ~ScopedBackendEnv() {
#ifdef _MSC_VER
        _putenv_s("SLIMCV_PIPELINE_BACKEND", had_prev ? prev.c_str() : "");
#else
        if (had_prev) setenv("SLIMCV_PIPELINE_BACKEND", prev.c_str(), 1);
        else unsetenv("SLIMCV_PIPELINE_BACKEND");
#endif
    }
};

void cpu_parabolic_1d(const double* src, double* dst, std::size_t n, double scale, bool lower) {
    for (std::size_t q = 0; q < n; ++q) {
        double best = lower ? std::numeric_limits<double>::infinity() : -std::numeric_limits<double>::infinity();
        for (std::size_t p = 0; p < n; ++p) {
            const double d = static_cast<double>(q) - static_cast<double>(p);
            const double cand = lower ? (src[p] + scale * d * d) : (src[p] - scale * d * d);
            best = lower ? std::min(best, cand) : std::max(best, cand);
        }
        dst[q] = best;
    }
}

void cpu_sgm_pass(
    const std::uint16_t* cost, std::uint32_t* agg,
    std::size_t h, std::size_t w, std::size_t D,
    int dx, int dy, std::uint16_t p1, std::uint16_t p2) {
    auto sat_add = [](std::uint16_t a, std::uint16_t b) -> std::uint16_t {
        const std::uint32_t s = static_cast<std::uint32_t>(a) + static_cast<std::uint32_t>(b);
        return static_cast<std::uint16_t>(s > 65535u ? 65535u : s);
    };
    const int ih = static_cast<int>(h), iw = static_cast<int>(w);
    const int num_lines = (dy == 0) ? ih : (dx == 0) ? iw : (iw + ih - 1);
    std::vector<std::uint16_t> prev(D), curr(D);
    for (int s = 0; s < num_lines; ++s) {
        int x0 = 0, y0 = 0;
        if (dy == 0) {
            y0 = s;
            x0 = dx > 0 ? 0 : iw - 1;
        } else if (dx == 0) {
            x0 = s;
            y0 = dy > 0 ? 0 : ih - 1;
        } else if (s < iw) {
            x0 = s;
            y0 = dy > 0 ? 0 : ih - 1;
        } else {
            x0 = dx > 0 ? 0 : iw - 1;
            y0 = (dy > 0 ? 1 : 0) + (s - iw);
        }
        const int sx = dx > 0 ? (iw - 1 - x0) : (dx < 0 ? x0 : iw);
        const int sy = dy > 0 ? (ih - 1 - y0) : (dy < 0 ? y0 : ih);
        const int len = 1 + (dx == 0 ? sy : dy == 0 ? sx : std::min(sx, sy));

        const std::size_t off0 = (static_cast<std::size_t>(y0) * w + static_cast<std::size_t>(x0)) * D;
        for (std::size_t d = 0; d < D; ++d) {
            prev[d] = cost[off0 + d];
            agg[off0 + d] += prev[d];
        }
        for (int t = 1; t < len; ++t) {
            std::uint16_t m_prev = 0xFFFFu;
            for (std::size_t d = 0; d < D; ++d) m_prev = std::min(m_prev, prev[d]);
            const std::uint16_t p2_base = sat_add(m_prev, p2);
            const int x = x0 + t * dx, y = y0 + t * dy;
            const std::size_t off = (static_cast<std::size_t>(y) * w + static_cast<std::size_t>(x)) * D;
            for (std::size_t d = 0; d < D; ++d) {
                const std::uint16_t c0 = prev[d];
                const std::uint16_t cl = d > 0 ? sat_add(prev[d - 1], p1) : 0xFFFFu;
                const std::uint16_t cr = d + 1 < D ? sat_add(prev[d + 1], p1) : 0xFFFFu;
                const std::uint16_t m_step = std::min({c0, p2_base, cl, cr});
                const std::uint16_t val = sat_add(cost[off + d], static_cast<std::uint16_t>(m_step - m_prev));
                curr[d] = val;
                agg[off + d] += val;
            }
            prev.swap(curr);
        }
    }
}

void cpu_gmg_rb_smooth(
    std::vector<float>& u_fine, const std::vector<float>& rhs_fine,
    std::size_t h, std::size_t w,
    double alpha, double inv_h2, double inv_h2_er, double inv_h2_ec,
    bool dirichlet_bc, int sweeps,
    const std::vector<float>* u_coarse, std::size_t hc, std::size_t wc) {
    auto sample_c = [&](int rc, int cc) -> double {
        if (rc < 0 || rc >= static_cast<int>(hc) || cc < 0 || cc >= static_cast<int>(wc)) {
            if (dirichlet_bc) return 0.0;
            const int rr = std::clamp(rc, 0, static_cast<int>(hc) - 1);
            const int cr = std::clamp(cc, 0, static_cast<int>(wc) - 1);
            return (*u_coarse)[static_cast<std::size_t>(rr) * wc + static_cast<std::size_t>(cr)];
        }
        return (*u_coarse)[static_cast<std::size_t>(rc) * wc + static_cast<std::size_t>(cc)];
    };
    if (u_coarse) {
        for (std::size_t row = 0; row < h; ++row) {
            for (std::size_t col = 0; col < w; ++col) {
                const bool ro = (row & 1u) != 0;
                const bool co = (col & 1u) != 0;
                const int rc0 = static_cast<int>(row / 2) - (ro ? 0 : 1);
                const int cc0 = static_cast<int>(col / 2) - (co ? 0 : 1);
                double corr = 0.0;
                if (ro && co) corr = sample_c(rc0, cc0);
                else if (ro && !co) corr = 0.5 * (sample_c(rc0, cc0) + sample_c(rc0, cc0 + 1));
                else if (!ro && co) corr = 0.5 * (sample_c(rc0, cc0) + sample_c(rc0 + 1, cc0));
                else corr = 0.25 * (sample_c(rc0, cc0) + sample_c(rc0, cc0 + 1) +
                                    sample_c(rc0 + 1, cc0) + sample_c(rc0 + 1, cc0 + 1));
                u_fine[row * w + col] += static_cast<float>(corr);
            }
        }
    }
    for (int s = 0; s < sweeps; ++s) {
        for (int color = 0; color < 2; ++color) {
            for (std::size_t row = 0; row < h; ++row) {
                for (std::size_t col = 0; col < w; ++col) {
                    if (static_cast<int>((row ^ col) & 1u) != color) continue;
                    const std::size_t idx = row * w + col;
                    double nbr = 0.0;
                    if (row > 0) nbr += u_fine[idx - w];
                    if (row + 1 < h) nbr += u_fine[idx + w];
                    if (col > 0) nbr += u_fine[idx - 1];
                    if (col + 1 < w) nbr += u_fine[idx + 1];
                    const double r_beg = (row > 0 || dirichlet_bc) ? inv_h2 : 0.0;
                    const double r_end = (row + 1 < h) ? inv_h2 : (dirichlet_bc ? inv_h2_er : 0.0);
                    const double c_beg = (col > 0 || dirichlet_bc) ? inv_h2 : 0.0;
                    const double c_end = (col + 1 < w) ? inv_h2 : (dirichlet_bc ? inv_h2_ec : 0.0);
                    const double diag = alpha + r_beg + r_end + c_beg + c_end;
                    u_fine[idx] = static_cast<float>((rhs_fine[idx] + inv_h2 * nbr) / diag);
                }
            }
        }
    }
}

void test_select_gpu_backend() {
    {
        ScopedBackendEnv env("cpu");
        CHECK(slimcv::gpu::select_gpu_backend(10000000) == slimcv::gpu::GpuBackend::cpu);
    }
    {
        ScopedBackendEnv env("vulkan");
        const auto expected = slimcv::pipeline::backend::vulkan_available()
            ? slimcv::gpu::GpuBackend::vulkan
            : slimcv::gpu::GpuBackend::cpu;
        CHECK(slimcv::gpu::select_gpu_backend(16) == expected);
    }
}

void test_direct_vulkan_kernels() {
    if (!slimcv::pipeline::backend::vulkan_available()) {
        std::cout << "[SKIP] Vulkan runtime not available; skipping direct kernel GPU execution.\n";
        return;
    }

    namespace bk = slimcv::pipeline::backend;
    std::mt19937 rng(42);

    // 1) vulkan_remap_2d (f32 and u8, nearest/bilinear, all 3 borders)
    {
        const std::size_t sh = 27, sw = 31, ch = 3, dh = 23, dw = 29;
        std::vector<float> src_f32(sh * sw * ch);
        std::vector<std::uint8_t> src_u8(sh * sw * ch);
        std::uniform_real_distribution<float> fdist(0.0f, 250.0f);
        for (std::size_t i = 0; i < src_f32.size(); ++i) {
            src_f32[i] = fdist(rng);
            src_u8[i] = static_cast<std::uint8_t>(std::round(src_f32[i]));
        }
        std::vector<float> map_y(dh * dw), map_x(dh * dw);
        for (std::size_t y = 0; y < dh; ++y) {
            for (std::size_t x = 0; x < dw; ++x) {
                map_y[y * dw + x] = static_cast<float>(y) * 1.3f - 3.5f;
                map_x[y * dw + x] = static_cast<float>(x) * 1.25f - 2.25f;
            }
        }
        for (int ord = 0; ord <= 1; ++ord) {
            for (int bm = 0; bm < 3; ++bm) {
                const auto r_interp = (ord == 0) ? bk::RemapInterp::nearest : bk::RemapInterp::bilinear;
                const auto r_border = (bm == 0) ? bk::RemapBorder::constant
                    : (bm == 1 ? bk::RemapBorder::reflect : bk::RemapBorder::nearest);
                slimcv::RemapOptions opt;
                opt.order = (ord == 0) ? slimcv::RemapOrder::nearest : slimcv::RemapOrder::linear;
                opt.border = (bm == 0) ? slimcv::GaussianBorder::constant
                    : (bm == 1 ? slimcv::GaussianBorder::reflect : slimcv::GaussianBorder::nearest);
                opt.cval = 7.5;

                std::vector<float> dst_vk(dh * dw * ch, 0.0f), dst_cpu(dh * dw * ch, 0.0f);
                CHECK(bk::vulkan_remap_2d(
                    src_f32.data(), map_y.data(), map_x.data(), dst_vk.data(),
                    slimcv::pipeline::DType::f32, slimcv::pipeline::DType::f32, slimcv::pipeline::DType::f32,
                    sh, sw, ch, dh, dw, r_interp, r_border, opt.cval));
                {
                    ScopedBackendEnv env("cpu");
                    CHECK(slimcv::remap_2d_into(
                        src_f32.data(), map_y.data(), map_x.data(), dst_cpu.data(),
                        slimcv::PixelType::float32, slimcv::PixelType::float32, slimcv::PixelType::float32,
                        sh, sw, ch, dh, dw, opt));
                }
                for (std::size_t i = 0; i < dst_vk.size(); ++i) {
                    CHECK(std::abs(dst_vk[i] - dst_cpu[i]) <= 1e-3f);
                }

                std::vector<std::uint8_t> u8_vk(dh * dw * ch, 0), u8_cpu(dh * dw * ch, 0);
                CHECK(bk::vulkan_remap_2d(
                    src_u8.data(), map_y.data(), map_x.data(), u8_vk.data(),
                    slimcv::pipeline::DType::u8, slimcv::pipeline::DType::f32, slimcv::pipeline::DType::u8,
                    sh, sw, ch, dh, dw, r_interp, r_border, 12.0));
                {
                    ScopedBackendEnv env("cpu");
                    opt.cval = 12.0;
                    CHECK(slimcv::remap_2d_into(
                        src_u8.data(), map_y.data(), map_x.data(), u8_cpu.data(),
                        slimcv::PixelType::uint8, slimcv::PixelType::float32, slimcv::PixelType::uint8,
                        sh, sw, ch, dh, dw, opt));
                }
                for (std::size_t i = 0; i < u8_vk.size(); ++i) {
                    CHECK(std::abs(static_cast<int>(u8_vk[i]) - static_cast<int>(u8_cpu[i])) <= 1);
                }
            }
        }
    }

    // 2) vulkan_parabolic_line (f32 lower & upper, strided)
    {
        const std::size_t outer = 5, line_len = 29, inner = 7;
        std::vector<float> src(outer * line_len * inner);
        std::uniform_real_distribution<float> fdist(-20.0f, 20.0f);
        for (float& v : src) v = fdist(rng);

        for (bool lower : {true, false}) {
            std::vector<float> dst_vk(src.size(), 0.0f);
            CHECK(bk::vulkan_parabolic_line(
                src.data(), dst_vk.data(), slimcv::pipeline::DType::f32,
                outer, line_len, inner, 0.75, lower));

            for (std::size_t o = 0; o < outer; ++o) {
                for (std::size_t i = 0; i < inner; ++i) {
                    std::vector<double> line_in(line_len), line_ref(line_len);
                    for (std::size_t q = 0; q < line_len; ++q) {
                        line_in[q] = src[(o * line_len + q) * inner + i];
                    }
                    cpu_parabolic_1d(line_in.data(), line_ref.data(), line_len, 0.75, lower);
                    for (std::size_t q = 0; q < line_len; ++q) {
                        const double got = dst_vk[(o * line_len + q) * inner + i];
                        CHECK(std::abs(got - line_ref[q]) <= 1e-4);
                    }
                }
            }
        }
    }

    // 3) vulkan_sgm_pass (bit-exact across all 8 directions)
    {
        const std::size_t h = 19, w = 23, D = 32;
        std::vector<std::uint16_t> cost(h * w * D);
        std::uniform_int_distribution<int> cdist(0, 400);
        for (auto& c : cost) c = static_cast<std::uint16_t>(cdist(rng));

        const int dirs[8][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, 1}, {-1, 1}, {-1, -1}, {1, -1}};
        std::vector<std::uint32_t> agg_vk(h * w * D, 0u), agg_cpu(h * w * D, 0u);
        for (const auto& d : dirs) {
            CHECK(bk::vulkan_sgm_pass(cost.data(), agg_vk.data(), h, w, D, d[0], d[1], 10u, 120u));
            cpu_sgm_pass(cost.data(), agg_cpu.data(), h, w, D, d[0], d[1], 10u, 120u);
        }
        CHECK(agg_vk == agg_cpu);
        CHECK(!bk::vulkan_sgm_pass(cost.data(), agg_vk.data(), h, w, 513, 1, 0, 10u, 120u));
    }

    // 4) vulkan_tiled_knn_l2_popcnt (f32 L2/L2^2 and u8 hamming unaligned/aligned)
    {
        const std::size_t nq = 37, ndb = 53, dim_f = 29, k = 5;
        std::vector<float> qf(nq * dim_f), dbf(ndb * dim_f);
        std::uniform_real_distribution<float> fdist(-2.0f, 2.0f);
        for (float& v : qf) v = fdist(rng);
        for (float& v : dbf) v = fdist(rng);

        for (auto metric : {bk::KnnMetric::l2, bk::KnnMetric::l2_sq}) {
            std::vector<std::int64_t> idx_vk(nq * k, -1);
            std::vector<double> dist_vk(nq * k, 0.0);
            CHECK(bk::vulkan_tiled_knn_l2_popcnt(
                qf.data(), nq, dbf.data(), ndb, dim_f, k, metric, idx_vk.data(), dist_vk.data()));

            ScopedBackendEnv env("cpu");
            const auto sp_metric = (metric == bk::KnnMetric::l2)
                ? slimcv::spatial::DistanceKind::l2 : slimcv::spatial::DistanceKind::l2_sq;
            const auto ref = slimcv::spatial::knn_match_bruteforce(
                qf.data(), nq, dbf.data(), ndb, dim_f, k, sp_metric);
            CHECK(idx_vk == ref.indices);
            for (std::size_t i = 0; i < dist_vk.size(); ++i) {
                CHECK(std::abs(dist_vk[i] - ref.distances[i]) <= 1e-4);
            }
        }

        for (std::size_t dim_u8 : {std::size_t{13}, std::size_t{32}}) {
            std::vector<std::uint8_t> qu(nq * dim_u8), dbu(ndb * dim_u8);
            std::uniform_int_distribution<int> bdist(0, 255);
            for (auto& v : qu) v = static_cast<std::uint8_t>(bdist(rng));
            for (auto& v : dbu) v = static_cast<std::uint8_t>(bdist(rng));

            std::vector<std::int64_t> idx_vk(nq * k, -1);
            std::vector<double> dist_vk(nq * k, 0.0);
            CHECK(bk::vulkan_tiled_knn_l2_popcnt(
                qu.data(), nq, dbu.data(), ndb, dim_u8, k, bk::KnnMetric::hamming,
                idx_vk.data(), dist_vk.data()));

            ScopedBackendEnv env("cpu");
            const auto ref = slimcv::spatial::knn_match_bruteforce_hamming(
                qu.data(), nq, dbu.data(), ndb, dim_u8, k);
            CHECK(idx_vk == ref.indices);
            CHECK(dist_vk == ref.distances);
        }
    }

    // 5) vulkan_gmg_rb_smooth (f32 with coarse prolongation & RB sweeps)
    {
        const std::size_t h = 24, w = 28, hc = 12, wc = 14;
        std::vector<float> u_vk(h * w, 0.25f), rhs(h * w), uc(hc * wc);
        std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
        for (float& v : rhs) v = fdist(rng);
        for (float& v : uc) v = fdist(rng);
        std::vector<float> u_cpu = u_vk;

        CHECK(bk::vulkan_gmg_rb_smooth(
            u_vk.data(), rhs.data(), slimcv::pipeline::DType::f32,
            h, w, 0.1, 1.0, 1.0, 1.0, true, 6, uc.data(), hc, wc));
        cpu_gmg_rb_smooth(u_cpu, rhs, h, w, 0.1, 1.0, 1.0, 1.0, true, 6, &uc, hc, wc);
        for (std::size_t i = 0; i < u_vk.size(); ++i) {
            CHECK(std::abs(u_vk[i] - u_cpu[i]) <= 1e-4f);
        }
    }
}

void test_high_level_hooks() {
    std::mt19937 rng(1337);

    // High-level remap_2d_into parity
    {
        const std::size_t h = 48, w = 64, ch = 3;
        std::vector<float> src(h * w * ch), my(h * w), mx(h * w);
        std::uniform_real_distribution<float> fdist(0.0f, 255.0f);
        for (float& v : src) v = fdist(rng);
        for (std::size_t y = 0; y < h; ++y) {
            for (std::size_t x = 0; x < w; ++x) {
                my[y * w + x] = static_cast<float>(y) + 0.35f;
                mx[y * w + x] = static_cast<float>(x) - 0.45f;
            }
        }
        slimcv::RemapOptions opt;
        opt.order = slimcv::RemapOrder::linear;
        opt.border = slimcv::GaussianBorder::reflect;
        std::vector<float> out_cpu(h * w * ch), out_vk(h * w * ch);
        {
            ScopedBackendEnv env("cpu");
            CHECK(slimcv::remap_2d_into(
                src.data(), my.data(), mx.data(), out_cpu.data(),
                slimcv::PixelType::float32, slimcv::PixelType::float32, slimcv::PixelType::float32,
                h, w, ch, h, w, opt));
        }
        {
            ScopedBackendEnv env("vulkan");
            CHECK(slimcv::remap_2d_into(
                src.data(), my.data(), mx.data(), out_vk.data(),
                slimcv::PixelType::float32, slimcv::PixelType::float32, slimcv::PixelType::float32,
                h, w, ch, h, w, opt));
        }
        for (std::size_t i = 0; i < out_cpu.size(); ++i) {
            CHECK(std::abs(out_cpu[i] - out_vk[i]) <= 1e-3f);
        }
    }

    // High-level parabolic_envelope_nd_into parity
    {
        const std::size_t shape[2] = {32, 40};
        std::vector<double> src(32 * 40), out_cpu(32 * 40), out_vk(32 * 40);
        std::uniform_real_distribution<double> ddist(-5.0, 5.0);
        for (double& v : src) v = ddist(rng);
        {
            ScopedBackendEnv env("cpu");
            slimcv::parabolic_envelope_nd_into(src.data(), out_cpu.data(), shape, {}, true, 0.5);
        }
        {
            ScopedBackendEnv env("vulkan");
            slimcv::parabolic_envelope_nd_into(src.data(), out_vk.data(), shape, {}, true, 0.5);
        }
        for (std::size_t i = 0; i < out_cpu.size(); ++i) {
            CHECK(std::abs(out_cpu[i] - out_vk[i]) <= 1e-9);
        }
    }

    // High-level stereo_sgm_into parity
    {
        const std::size_t h = 32, w = 48;
        std::vector<std::uint8_t> left(h * w), right(h * w);
        for (std::size_t y = 0; y < h; ++y) {
            for (std::size_t x = 0; x < w; ++x) {
                const std::uint8_t val = static_cast<std::uint8_t>((x * 7 + y * 13) & 255u);
                left[y * w + x] = val;
                right[y * w + (x >= 4 ? x - 4 : 0)] = val;
            }
        }
        slimcv::StereoSgmOptions opt;
        opt.num_disparities = 16;
        opt.census_radius = 1;
        opt.speckle_window_size = 0;
        std::vector<double> disp_cpu(h * w), disp_vk(h * w);
        {
            ScopedBackendEnv env("cpu");
            CHECK(slimcv::stereo_sgm_into(left.data(), right.data(), h, w, disp_cpu.data(), opt));
        }
        {
            ScopedBackendEnv env("vulkan");
            CHECK(slimcv::stereo_sgm_into(left.data(), right.data(), h, w, disp_vk.data(), opt));
        }
        CHECK(disp_cpu == disp_vk);
    }

    // High-level knn_match_bruteforce parity
    {
        const std::size_t nq = 24, ndb = 40, dim = 16, k = 3;
        std::vector<float> qf(nq * dim), dbf(ndb * dim);
        std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
        for (float& v : qf) v = fdist(rng);
        for (float& v : dbf) v = fdist(rng);
        slimcv::spatial::KnnMatchResult r_cpu, r_vk;
        {
            ScopedBackendEnv env("cpu");
            r_cpu = slimcv::spatial::knn_match_bruteforce(
                qf.data(), nq, dbf.data(), ndb, dim, k, slimcv::spatial::DistanceKind::l2);
        }
        {
            ScopedBackendEnv env("vulkan");
            r_vk = slimcv::spatial::knn_match_bruteforce(
                qf.data(), nq, dbf.data(), ndb, dim, k, slimcv::spatial::DistanceKind::l2);
        }
        CHECK(r_cpu.indices == r_vk.indices);
        for (std::size_t i = 0; i < r_cpu.distances.size(); ++i) {
            CHECK(std::abs(r_cpu.distances[i] - r_vk.distances[i]) <= 1e-4);
        }
    }

    // High-level poisson_blend_into parity (non-rectangular circular mask -> GMG + AMG)
    {
        const std::size_t h = 40, w = 40, ch = 1;
        std::vector<double> src(h * w, 100.0), dst(h * w, 20.0);
        std::vector<std::uint8_t> mask(h * w, 0);
        for (std::size_t y = 0; y < h; ++y) {
            for (std::size_t x = 0; x < w; ++x) {
                src[y * w + x] = 80.0 + 0.5 * static_cast<double>(x) + 0.25 * static_cast<double>(y);
                const double dy = static_cast<double>(y) - 20.0;
                const double dx = static_cast<double>(x) - 20.0;
                if (dy * dy + dx * dx <= 100.0) mask[y * w + x] = 255;
            }
        }
        std::vector<double> out_cpu(h * w, 0.0), out_vk(h * w, 0.0);
        {
            ScopedBackendEnv env("cpu");
            CHECK(slimcv::poisson_blend_into(
                src.data(), dst.data(), mask.data(), out_cpu.data(),
                h, w, h, w, ch, 20, 20, slimcv::PoissonBlendMethod::normal));
        }
        {
            ScopedBackendEnv env("vulkan");
            CHECK(slimcv::poisson_blend_into(
                src.data(), dst.data(), mask.data(), out_vk.data(),
                h, w, h, w, ch, 20, 20, slimcv::PoissonBlendMethod::normal));
        }
        for (std::size_t i = 0; i < out_cpu.size(); ++i) {
            CHECK(std::abs(out_cpu[i] - out_vk[i]) <= 1e-8);
        }
    }
}

} // namespace

int main() {
    try {
        test_select_gpu_backend();
        test_direct_vulkan_kernels();
        test_high_level_hooks();
        std::cout << "test_vulkan_hooks_native: PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
