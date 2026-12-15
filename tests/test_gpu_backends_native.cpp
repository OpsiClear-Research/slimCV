#include "slimcv/gpu_kernels.hpp"
#include "slimcv/pipeline_gpu.hpp"
#include "slimcv/pipeline_image.hpp"
#include "slimcv/distance_transform.hpp"
#include "slimcv/fast_filters.hpp"
#include "slimcv/remap.hpp"
#include "slimcv/spatial_index.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace slimcv;
using namespace slimcv::pipeline;
using namespace slimcv::pipeline::backend;

void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

void set_backend_env(const char* val) {
#ifdef _WIN32
    _putenv_s("SLIMCV_PIPELINE_BACKEND", val ? val : "");
#else
    if (val && *val) setenv("SLIMCV_PIPELINE_BACKEND", val, 1);
    else unsetenv("SLIMCV_PIPELINE_BACKEND");
#endif
}

std::string get_backend_env() {
#ifdef _WIN32
    char* v = nullptr;
    size_t n = 0;
    if (_dupenv_s(&v, &n, "SLIMCV_PIPELINE_BACKEND") != 0) return {};
    std::string out = v ? v : "";
    std::free(v);
    return out;
#else
    const char* v = std::getenv("SLIMCV_PIPELINE_BACKEND");
    return v ? v : "";
#endif
}

template <class T>
std::vector<T> make_seq(std::size_t n, std::uint32_t seed = 1337u) {
    std::vector<T> v(n);
    for (auto& x : v) {
        seed = 1664525u * seed + 1013904223u;
        if constexpr (std::is_same_v<T, std::uint8_t>) {
            x = static_cast<std::uint8_t>(seed >> 24);
        } else {
            x = static_cast<T>((static_cast<double>(seed) / 4294967296.0) * 2.0 - 1.0);
        }
    }
    return v;
}

void test_cuda_remap_2d() {
    constexpr std::size_t sh = 23, sw = 31, ch = 3, dh = 29, dw = 37;
    auto src_f32 = make_seq<float>(sh * sw * ch, 101u);
    auto src_f64 = make_seq<double>(sh * sw * ch, 202u);
    std::vector<float> my_f32(dh * dw), mx_f32(dh * dw);
    std::vector<double> my_f64(dh * dw), mx_f64(dh * dw);
    for (std::size_t y = 0; y < dh; ++y) {
        for (std::size_t x = 0; x < dw; ++x) {
            const double ry = -2.5 + static_cast<double>(y) * 1.15;
            const double rx = -3.0 + static_cast<double>(x) * 1.10;
            my_f32[y * dw + x] = static_cast<float>(ry);
            mx_f32[y * dw + x] = static_cast<float>(rx);
            my_f64[y * dw + x] = ry;
            mx_f64[y * dw + x] = rx;
        }
    }
    my_f32[5] = std::numeric_limits<float>::quiet_NaN();
    my_f64[7] = std::numeric_limits<double>::quiet_NaN();

    const RemapBorder borders[] = {RemapBorder::constant, RemapBorder::reflect, RemapBorder::nearest};
    const GaussianBorder cpu_borders[] = {GaussianBorder::constant, GaussianBorder::reflect, GaussianBorder::nearest};
    const RemapInterp interps[] = {RemapInterp::nearest, RemapInterp::bilinear};
    const RemapOrder cpu_orders[] = {RemapOrder::nearest, RemapOrder::linear};

    for (int bi = 0; bi < 3; ++bi) {
        for (int ii = 0; ii < 2; ++ii) {
            std::vector<float> ref_f32(dh * dw * ch), gpu_f32(dh * dw * ch);
            RemapOptions opt{cpu_orders[ii], cpu_borders[bi], -3.25, false};
            require(remap_2d_into(src_f32.data(), my_f32.data(), mx_f32.data(), ref_f32.data(),
                                  PixelType::float32, PixelType::float32, PixelType::float32,
                                  sh, sw, ch, dh, dw, opt), "CPU remap_2d f32 failed");
            require(cuda_remap_2d(src_f32.data(), my_f32.data(), mx_f32.data(), gpu_f32.data(),
                                  DType::f32, DType::f32, DType::f32,
                                  sh, sw, ch, dh, dw, interps[ii], borders[bi], -3.25),
                    "CUDA remap_2d f32 failed");
            for (std::size_t i = 0; i < ref_f32.size(); ++i) {
                if (std::abs(ref_f32[i] - gpu_f32[i]) > 1e-5f) {
                    throw std::runtime_error("cuda_remap_2d f32 mismatch");
                }
            }

            std::vector<double> ref_f64(dh * dw * ch), gpu_f64(dh * dw * ch);
            require(remap_2d_into(src_f64.data(), my_f64.data(), mx_f64.data(), ref_f64.data(),
                                  PixelType::float64, PixelType::float64, PixelType::float64,
                                  sh, sw, ch, dh, dw, opt), "CPU remap_2d f64 failed");
            require(cuda_remap_2d(src_f64.data(), my_f64.data(), mx_f64.data(), gpu_f64.data(),
                                  DType::f64, DType::f64, DType::f64,
                                  sh, sw, ch, dh, dw, interps[ii], borders[bi], -3.25),
                    "CUDA remap_2d f64 failed");
            for (std::size_t i = 0; i < ref_f64.size(); ++i) {
                if (std::abs(ref_f64[i] - gpu_f64[i]) > 1e-12) {
                    throw std::runtime_error("cuda_remap_2d f64 mismatch");
                }
            }
        }
    }
    std::cout << "  [PASS] cuda_remap_2d (f32/f64, nearest/bilinear, constant/reflect/nearest)\n";
}

void cpu_box_mean_2d(const double* src, double* dst, std::size_t h, std::size_t w, int radius) {
    std::vector<double> tmp(h * w);
    const std::size_t r = static_cast<std::size_t>(radius);
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            const std::size_t lo = x > r ? x - r : 0;
            const std::size_t hi = std::min(w, x + r + 1);
            double s = 0.0;
            for (std::size_t k = lo; k < hi; ++k) s += src[y * w + k];
            tmp[y * w + x] = s / static_cast<double>(hi - lo);
        }
    }
    for (std::size_t y = 0; y < h; ++y) {
        const std::size_t lo = y > r ? y - r : 0;
        const std::size_t hi = std::min(h, y + r + 1);
        for (std::size_t x = 0; x < w; ++x) {
            double s = 0.0;
            for (std::size_t k = lo; k < hi; ++k) s += tmp[k * w + x];
            dst[y * w + x] = s / static_cast<double>(hi - lo);
        }
    }
}

void test_cuda_box_iir_strip() {
    // Test both small-radius pixel-parallel and large-radius sliding box, plus YVV IIR
    {
        constexpr std::size_t h = 47, w = 83;
        auto src_f64 = make_seq<double>(h * w, 303u);
        std::vector<double> ref(h * w), gpu(h * w);
        for (int radius : {4, 70}) {
            cpu_box_mean_2d(src_f64.data(), ref.data(), h, w, radius);
            require(cuda_box_iir_strip(src_f64.data(), gpu.data(), DType::f64, h, w,
                                       StripFilterMode::box, radius),
                    "CUDA box_iir_strip box failed");
            for (std::size_t i = 0; i < ref.size(); ++i) {
                if (std::abs(ref[i] - gpu[i]) > 1e-12) {
                    throw std::runtime_error("cuda_box_iir_strip box f64 mismatch");
                }
            }
        }
    }
    {
        constexpr std::size_t h = 53, w = 61;
        auto src_f64 = make_seq<double>(h * w, 404u);
        std::vector<double> ref(h * w), gpu(h * w);
        const std::size_t shape[2] = {h, w};
        for (double sigma : {2.25, 25.0}) {
            const double sigmas[2] = {sigma, sigma};
            require(gaussian_iir_into(src_f64.data(), ref.data(), PixelType::float64, PixelType::float64,
                                      shape, sigmas, 0, IirMethod::young_van_vliet),
                    "CPU gaussian_iir_into failed");
            require(cuda_box_iir_strip(src_f64.data(), gpu.data(), DType::f64, h, w,
                                       StripFilterMode::iir_yvv, 0, sigma),
                    "CUDA box_iir_strip iir_yvv failed");
            for (std::size_t i = 0; i < ref.size(); ++i) {
                if (std::abs(ref[i] - gpu[i]) > 1e-11) {
                    throw std::runtime_error("cuda_box_iir_strip iir_yvv mismatch");
                }
            }
        }
    }
    std::cout << "  [PASS] cuda_box_iir_strip (separable box + YVV recursive IIR)\n";
}

void test_cuda_parabolic_line() {
    constexpr std::size_t h = 37, w = 53;
    auto src = make_seq<double>(h * w, 505u);
    src[10] = std::numeric_limits<double>::infinity();
    const std::size_t shape[2] = {h, w};
    const double samp[2] = {1.0, 1.0};
    std::vector<double> ref(h * w), tmp(h * w), gpu(h * w);

    // Full 2D separable parabolic envelope via two cuda_parabolic_line passes (rows then cols)
    for (bool lower : {true, false}) {
        parabolic_envelope_nd_into(src.data(), ref.data(), shape, samp, lower, 0.75);
        require(cuda_parabolic_line(src.data(), tmp.data(), DType::f64, h, w, 1, 0.75, lower),
                "CUDA parabolic_line row pass failed");
        require(cuda_parabolic_line(tmp.data(), gpu.data(), DType::f64, 1, h, w, 0.75, lower),
                "CUDA parabolic_line col pass failed");
        for (std::size_t i = 0; i < ref.size(); ++i) {
            if (std::abs(ref[i] - gpu[i]) > 1e-12) {
                throw std::runtime_error("cuda_parabolic_line mismatch");
            }
        }
    }
    std::cout << "  [PASS] cuda_parabolic_line (lower & upper envelope, row + strided col)\n";
}

void cpu_sgm_pass(const std::uint16_t* cost, std::uint32_t* agg,
                  std::size_t h, std::size_t w, std::size_t D,
                  int dx, int dy, std::uint16_t p1, std::uint16_t p2) {
    auto sat_add = [](std::uint16_t a, std::uint16_t b) -> std::uint16_t {
        const std::uint32_t s = static_cast<std::uint32_t>(a) + static_cast<std::uint32_t>(b);
        return static_cast<std::uint16_t>(s > 65535u ? 65535u : s);
    };
    const int num_lines = (dy == 0) ? int(h) : (dx == 0) ? int(w) : int(w + h - 1);
    std::vector<std::uint16_t> prev(D), curr(D);
    for (int s = 0; s < num_lines; ++s) {
        int x0 = 0, y0 = 0;
        if (dy == 0) {
            y0 = s; x0 = dx > 0 ? 0 : int(w) - 1;
        } else if (dx == 0) {
            x0 = s; y0 = dy > 0 ? 0 : int(h) - 1;
        } else if (s < int(w)) {
            x0 = s; y0 = dy > 0 ? 0 : int(h) - 1;
        } else {
            x0 = dx > 0 ? 0 : int(w) - 1;
            y0 = (dy > 0 ? 1 : 0) + (s - int(w));
        }
        const int sx = dx > 0 ? (int(w) - 1 - x0) : (dx < 0 ? x0 : int(w));
        const int sy = dy > 0 ? (int(h) - 1 - y0) : (dy < 0 ? y0 : int(h));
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
            const std::size_t x = static_cast<std::size_t>(x0 + t * dx);
            const std::size_t y = static_cast<std::size_t>(y0 + t * dy);
            const std::size_t off = (y * w + x) * D;
            for (std::size_t d = 0; d < D; ++d) {
                const std::uint16_t c0 = prev[d];
                const std::uint16_t cl = d > 0 ? sat_add(prev[d - 1], p1) : 0xFFFFu;
                const std::uint16_t cr = d + 1 < D ? sat_add(prev[d + 1], p1) : 0xFFFFu;
                const std::uint16_t m_step = std::min(std::min(c0, p2_base), std::min(cl, cr));
                const std::uint16_t val = sat_add(cost[off + d], static_cast<std::uint16_t>(m_step - m_prev));
                curr[d] = val;
                agg[off + d] += val;
            }
            prev.swap(curr);
        }
    }
}

void test_cuda_sgm_pass() {
    constexpr std::size_t h = 29, w = 41, D = 32;
    std::vector<std::uint16_t> cost(h * w * D);
    std::uint32_t seed = 606u;
    for (auto& c : cost) {
        seed = 1664525u * seed + 1013904223u;
        c = static_cast<std::uint16_t>((seed >> 16) % 256u);
    }
    const int dirs[8][2] = {{1,0}, {-1,0}, {0,1}, {0,-1}, {1,1}, {-1,1}, {-1,-1}, {1,-1}};
    std::vector<std::uint32_t> ref_agg(h * w * D, 0), gpu_agg(h * w * D, 0);
    for (auto [dx, dy] : dirs) {
        cpu_sgm_pass(cost.data(), ref_agg.data(), h, w, D, dx, dy, 10, 50);
        require(cuda_sgm_pass(cost.data(), gpu_agg.data(), h, w, D, dx, dy, 10, 50),
                "CUDA sgm_pass failed");
    }
    require(ref_agg == gpu_agg, "cuda_sgm_pass 8-direction mismatch");
    std::cout << "  [PASS] cuda_sgm_pass (8 directions bit-exact)\n";
}

void test_cuda_tiled_knn_l2_popcnt() {
    {
        constexpr std::size_t nq = 45, ndb = 73, dim = 53, k = 16;
        auto q = make_seq<float>(nq * dim, 707u);
        auto db = make_seq<float>(ndb * dim, 808u);
        const auto ref = spatial::knn_match_bruteforce(q.data(), nq, db.data(), ndb, dim, k, spatial::DistanceKind::l2);
        std::vector<std::int64_t> idx(nq * k);
        std::vector<double> dist(nq * k);
        require(cuda_tiled_knn_l2_popcnt(q.data(), nq, db.data(), ndb, dim, k, KnnMetric::l2,
                                         idx.data(), dist.data()),
                "CUDA tiled_knn L2 failed");
        require(idx == ref.indices, "cuda_tiled_knn_l2_popcnt L2 indices mismatch");
        for (std::size_t i = 0; i < dist.size(); ++i) {
            if (std::abs(dist[i] - ref.distances[i]) > 1e-5) {
                throw std::runtime_error("cuda_tiled_knn_l2_popcnt L2 distances mismatch");
            }
        }
    }
    {
        constexpr std::size_t nq = 37, ndb = 61, bpd = 35, k = 16;
        auto q = make_seq<std::uint8_t>(nq * bpd, 909u);
        auto db = make_seq<std::uint8_t>(ndb * bpd, 1010u);
        const auto ref = spatial::knn_match_bruteforce_hamming(q.data(), nq, db.data(), ndb, bpd, k);
        std::vector<std::int64_t> idx(nq * k);
        std::vector<double> dist(nq * k);
        require(cuda_tiled_knn_l2_popcnt(q.data(), nq, db.data(), ndb, bpd, k, KnnMetric::hamming,
                                         idx.data(), dist.data()),
                "CUDA tiled_knn Hamming failed");
        require(idx == ref.indices, "cuda_tiled_knn_l2_popcnt Hamming indices mismatch");
        require(dist == ref.distances, "cuda_tiled_knn_l2_popcnt Hamming distances mismatch");
    }
    std::cout << "  [PASS] cuda_tiled_knn_l2_popcnt (16-NN L2 f32 + __popc Hamming u8)\n";
}

void cpu_gmg_prolongate_and_rb(std::vector<double>& u, const std::vector<double>& rhs,
                               const std::vector<double>& uc, std::size_t h, std::size_t w,
                               std::size_t hc, std::size_t wc, double alpha, double inv_h2,
                               bool dirichlet, int sweeps) {
    auto sample_c = [&](std::ptrdiff_t rc, std::ptrdiff_t cc) -> double {
        if (rc < 0 || rc >= std::ptrdiff_t(hc) || cc < 0 || cc >= std::ptrdiff_t(wc)) {
            if (dirichlet) return 0.0;
            return uc[std::size_t(std::clamp<std::ptrdiff_t>(rc, 0, hc - 1)) * wc +
                      std::size_t(std::clamp<std::ptrdiff_t>(cc, 0, wc - 1))];
        }
        return uc[std::size_t(rc) * wc + std::size_t(cc)];
    };
    for (std::size_t rf = 0; rf < h; ++rf) {
        const bool r_odd = (rf & 1u) != 0;
        const std::ptrdiff_t rc0 = std::ptrdiff_t(rf) / 2 - (r_odd ? 0 : 1);
        for (std::size_t cf = 0; cf < w; ++cf) {
            const bool c_odd = (cf & 1u) != 0;
            const std::ptrdiff_t cc0 = std::ptrdiff_t(cf) / 2 - (c_odd ? 0 : 1);
            double corr = 0.0;
            if (r_odd && c_odd) corr = sample_c(rc0, cc0);
            else if (r_odd && !c_odd) corr = 0.5 * (sample_c(rc0, cc0) + sample_c(rc0, cc0 + 1));
            else if (!r_odd && c_odd) corr = 0.5 * (sample_c(rc0, cc0) + sample_c(rc0 + 1, cc0));
            else corr = 0.25 * (sample_c(rc0, cc0) + sample_c(rc0, cc0 + 1) + sample_c(rc0 + 1, cc0) + sample_c(rc0 + 1, cc0 + 1));
            u[rf * w + cf] += corr;
        }
    }
    for (int s = 0; s < sweeps; ++s) {
        for (int color = 0; color < 2; ++color) {
            for (std::size_t row = 0; row < h; ++row) {
                for (std::size_t col = (std::size_t(color) ^ (row & 1u)) & 1u; col < w; col += 2) {
                    const std::size_t idx = row * w + col;
                    double nbr = 0.0;
                    if (row > 0) nbr += u[idx - w];
                    if (row + 1 < h) nbr += u[idx + w];
                    if (col > 0) nbr += u[idx - 1];
                    if (col + 1 < w) nbr += u[idx + 1];
                    const double r_beg = (row > 0 || dirichlet) ? inv_h2 : 0.0;
                    const double r_end = (row + 1 < h) ? inv_h2 : (dirichlet ? inv_h2 : 0.0);
                    const double c_beg = (col > 0 || dirichlet) ? inv_h2 : 0.0;
                    const double c_end = (col + 1 < w) ? inv_h2 : (dirichlet ? inv_h2 : 0.0);
                    u[idx] = (rhs[idx] + inv_h2 * nbr) / (alpha + r_beg + r_end + c_beg + c_end);
                }
            }
        }
    }
}

void test_cuda_gmg_rb_smooth() {
    constexpr std::size_t h = 33, w = 45, hc = 16, wc = 22;
    auto u_init = make_seq<double>(h * w, 1111u);
    auto rhs = make_seq<double>(h * w, 1212u);
    auto u_coarse = make_seq<double>(hc * wc, 1313u);
    for (bool dirichlet : {true, false}) {
        auto ref = u_init;
        auto gpu = u_init;
        cpu_gmg_prolongate_and_rb(ref, rhs, u_coarse, h, w, hc, wc, 0.25, 4.0, dirichlet, 4);
        require(cuda_gmg_rb_smooth(gpu.data(), rhs.data(), DType::f64, h, w,
                                   0.25, 4.0, 4.0, 4.0, dirichlet, 4,
                                   u_coarse.data(), hc, wc),
                "CUDA gmg_rb_smooth failed");
        for (std::size_t i = 0; i < ref.size(); ++i) {
            if (std::abs(ref[i] - gpu[i]) > 1e-13) {
                throw std::runtime_error("cuda_gmg_rb_smooth mismatch");
            }
        }
    }
    std::cout << "  [PASS] cuda_gmg_rb_smooth (prolongation + Red-Black GS Dirichlet/Neumann)\n";
}

bool check_backend(BackendKind backend, bool required) {
    const char* name = backend == BackendKind::cuda ? "cuda" : "vulkan";
    set_backend_env(name);
    const bool available = gpu_available();
    if (backend == BackendKind::vulkan) {
        require(available == vulkan_available(), "GPU availability did not route to Vulkan");
    }
    if (available) {
        require(active_gpu_backend() == backend, "wrong active GPU backend");
        std::cout << "Running " << name << " tests on: " << gpu_name() << '\n';
        // Reference calls must not dispatch back to the GPU under test.
        set_backend_env("cpu");
        return true;
    }
    if (required) throw std::runtime_error(std::string(name) + " compute device required but unavailable");

    require(active_gpu_backend() == BackendKind::cpu && gpu_name().empty(),
            "unavailable GPU did not fall back to CPU");
    const float input = 0.25f;
    const View view{&input, 1, 1, 1, DType::f32};
    const Transform ops[] = {{Op::scale, 2.0}};
    float output = -1.0f;
    require(!gpu_supports(view, ops) && !gpu_run(view, ops, &output) && output == -1.0f,
            "unavailable GPU advertised or published a result");
    std::cout << "  " << name << " unavailable; checked fallback only.\n";
    return false;
}

void test_vulkan_backend() {
    require(!vulkan_name().empty(), "vulkan_name() must be non-empty when available");

    // 1. Verify f64 & GaussianPrecision::precise decline
    {
        auto f64_buf = make_seq<double>(64, 1u);
        auto v64 = View::from_shape(f64_buf.data(), std::array<std::size_t, 2>{8, 8}, DType::f64);
        const Transform t_scale{Op::scale, 2.0};
        require(!vulkan_supports(v64, {&t_scale, 1}), "Vulkan must decline f64 input");

        auto f32_buf = make_seq<float>(64, 2u);
        auto v32 = View::from_shape(f32_buf.data(), std::array<std::size_t, 2>{8, 8}, DType::f32);
        const Transform t_cast64{Op::cast_f64};
        require(!vulkan_supports(v32, {&t_cast64, 1}), "Vulkan must decline cast_f64");

        const Transform t_gauss_precise{Op::gaussian, 1.0, Border::nearest, 4.0, GaussianPrecision::precise};
        require(!vulkan_supports(v32, {&t_gauss_precise, 1}), "Vulkan must decline GaussianPrecision::precise");
    }

    // 2. Pointwise u8 -> f32 -> scale -> add -> clamp -> greater + workgroup mask packing
    {
        constexpr std::size_t h = 37, w = 53; // non-multiple of 256 to test tail packing
        auto src = make_seq<std::uint8_t>(h * w, 2026u);
        auto view = View::from_shape(src.data(), std::array<std::size_t, 2>{h, w}, DType::u8);
        const Transform ops[] = {
            {Op::cast_f32},
            {Op::scale, 1.0 / 255.0},
            {Op::add, 0.1},
            {Op::clamp},
            {Op::greater, 0.55},
        };
        require(vulkan_supports(view, ops), "Vulkan should support u8->f32 pointwise + mask chain");

        std::vector<std::uint8_t> cpu_out(h * w);
        for (std::size_t i = 0; i < h * w; ++i) {
            float x = static_cast<float>(src[i]);
            x = x * static_cast<float>(1.0 / 255.0);
            x = x + 0.1f;
            x = std::clamp(x, 0.0f, 1.0f);
            cpu_out[i] = static_cast<std::uint8_t>(x > 0.55f ? 1 : 0);
        }

        std::vector<std::uint8_t> vk_out(h * w + 2, 0xA5);
        require(vulkan_run(view, ops, vk_out.data() + 1), "vulkan_run pointwise+mask failed");
        require(vk_out.front() == 0xA5 && vk_out.back() == 0xA5, "vulkan_run buffer overrun");
        require(std::memcmp(vk_out.data() + 1, cpu_out.data(), h * w) == 0,
                "vulkan_run pointwise+mask diverged from CPU");
    }

    // 3. 2D f32 rgb2gray + Gaussian(fast) + Sobel + Clamp + Invert
    {
        constexpr std::size_t h = 29, w = 35;
        auto src_rgb = make_seq<float>(h * w * 3, 3029u);
        auto view_rgb = View::from_shape(src_rgb.data(), std::array<std::size_t, 2>{h, w}, DType::f32, 3);
        const Transform rgb_ops[] = {{Op::rgb2gray}, {Op::sobel}};
        require(vulkan_supports(view_rgb, rgb_ops), "Vulkan should support f32 rgb2gray+sobel");
        set_backend_env("cpu");
        ImageEngine cpu_eng;
        const auto cpu_rgb = cpu_eng.run(view_rgb, rgb_ops);
        std::vector<float> vk_rgb(h * w, 0.0f);
        require(vulkan_run(view_rgb, rgb_ops, vk_rgb.data()), "vulkan_run rgb2gray+sobel failed");
        const auto* crp = static_cast<const float*>(cpu_rgb.data());
        for (std::size_t i = 0; i < h * w; ++i) {
            if (std::abs(crp[i] - vk_rgb[i]) > 1e-4f) {
                throw std::runtime_error("vulkan_run rgb2gray+sobel diverged from CPU");
            }
        }

        auto src = make_seq<float>(h * w, 3030u);
        auto view = View::from_shape(src.data(), std::array<std::size_t, 2>{h, w}, DType::f32);
        const Transform ops[] = {
            {Op::gaussian, 1.0, Border::reflect, 4.0, GaussianPrecision::fast},
            {Op::sobel},
            {Op::clamp},
            {Op::invert},
        };
        require(vulkan_supports(view, ops), "Vulkan should support f32 gaussian(fast)+sobel+clamp+invert");
        std::vector<float> vk_out(h * w, 0.0f);
        require(vulkan_run(view, ops, vk_out.data()), "vulkan_run gaussian(fast)+sobel failed");

        const auto cpu_img = cpu_eng.run(view, ops);
        const auto* cpu_ptr = static_cast<const float*>(cpu_img.data());
        for (std::size_t i = 0; i < h * w; ++i) {
            if (std::abs(cpu_ptr[i] - vk_out[i]) > 1e-4f) {
                throw std::runtime_error("vulkan_run gaussian(fast)+sobel diverged from CPU");
            }
        }
    }

    // 4. NaN output declines cleanly without corrupting caller buffer
    {
        std::vector<float> src(16, 1.0f);
        auto view = View::from_shape(src.data(), std::array<std::size_t, 2>{4, 4}, DType::f32);
        const Transform ops[] = {{Op::add, std::numeric_limits<double>::quiet_NaN()}};
        std::vector<float> out(16, 42.0f);
        require(!vulkan_run(view, ops, out.data()), "vulkan_run must decline NaN result");
        for (float v : out) require(v == 42.0f, "declined vulkan_run touched output buffer");
    }

    // 5. SLIMCV_PIPELINE_BACKEND=vulkan routing
    {
        const auto saved = get_backend_env();
        set_backend_env("vulkan");
        require(active_gpu_backend() == BackendKind::vulkan, "active_gpu_backend() != vulkan");
        require(gpu_available() == vulkan_available(), "gpu_available() did not route to vulkan");
        require(gpu_name() == vulkan_name(), "gpu_name() did not route to vulkan");

        std::vector<float> src = {0.2f, 0.4f, 0.6f, 0.8f};
        auto view = View::from_shape(src.data(), std::array<std::size_t, 2>{2, 2}, DType::f32);
        const Transform ops[] = {{Op::scale, 2.0}};
        std::vector<float> dst(4, 0.0f);
        int workers = 4;
        require(gpu_supports(view, ops), "gpu_supports failed under SLIMCV_PIPELINE_BACKEND=vulkan");
        require(gpu_run(view, ops, dst.data(), &workers), "gpu_run failed under SLIMCV_PIPELINE_BACKEND=vulkan");
        require(workers == 1, "expected 1 worker for Vulkan run");
        for (std::size_t i = 0; i < 4; ++i) {
            require(std::abs(dst[i] - src[i] * 2.0f) < 1e-6f, "gpu_run vulkan result mismatch");
        }
        set_backend_env(saved.c_str());
    }
    std::cout << "  [PASS] Vulkan 1.1 / SPIR-V 1.3 Compute Backend\n";
}

} // namespace

int main(int argc, char** argv) {
    std::cout << std::unitbuf;
    auto requested = get_backend_env();
    if (argc == 2 && std::strcmp(argv[1], "--vulkan-only") == 0) {
        requested = "vulkan";
    } else if (argc == 2 && std::strcmp(argv[1], "--cuda-only") == 0) {
        requested = "cuda";
    } else if (argc != 1) {
        std::cerr << "Usage: test_gpu_backends_native [--vulkan-only | --cuda-only]\n";
        return 2;
    }
    try {
        if (requested != "vulkan" && check_backend(BackendKind::cuda, requested == "cuda")) {
            test_cuda_remap_2d();
            test_cuda_box_iir_strip();
            test_cuda_parabolic_line();
            test_cuda_sgm_pass();
            test_cuda_tiled_knn_l2_popcnt();
            test_cuda_gmg_rb_smooth();
        }
        if (requested != "cuda" && check_backend(BackendKind::vulkan, requested == "vulkan")) {
            test_vulkan_backend();
        }
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
    std::cout << "All GPU backend tests passed.\n";
    return 0;
}
