#include "slimcv/gpu_dispatch.hpp"
#include "slimcv/distance_transform.hpp"
#include "slimcv/pipeline_gpu.hpp"
#include "slimcv/poisson_inpaint.hpp"
#include "slimcv/remap.hpp"
#include "slimcv/spatial_index.hpp"
#include "slimcv/stereo.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace slimcv;

void require(bool cond, const char* msg) {
    if (!cond) {
        throw std::runtime_error(msg);
    }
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

void set_backend_env(const char* val) {
#ifdef _WIN32
    _putenv_s("SLIMCV_PIPELINE_BACKEND", val ? val : "");
#else
    if (val && *val) {
        setenv("SLIMCV_PIPELINE_BACKEND", val, 1);
    } else {
        unsetenv("SLIMCV_PIPELINE_BACKEND");
    }
#endif
}

struct ScopedBackendEnv {
    std::string saved;
    explicit ScopedBackendEnv(const char* val) : saved(get_backend_env()) {
        set_backend_env(val);
    }
    ~ScopedBackendEnv() {
        set_backend_env(saved.c_str());
    }
    ScopedBackendEnv(const ScopedBackendEnv&) = delete;
    ScopedBackendEnv& operator=(const ScopedBackendEnv&) = delete;
};

template <class T>
std::vector<T> make_seq(std::size_t n, std::uint32_t seed) {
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

void test_dispatch_policy() {
    {
        ScopedBackendEnv env("cpu");
        require(!gpu::should_use_cuda(10000000, 262144), "cpu mode must disable CUDA dispatch");
    }
    {
        ScopedBackendEnv env("vulkan");
        require(!gpu::should_use_cuda(10000000, 262144), "vulkan mode must disable CUDA direct hooks");
    }
    {
        ScopedBackendEnv env("auto");
        require(!gpu::should_use_cuda(1024, 262144), "auto mode below threshold must disable CUDA");
#if defined(SLIMCV_PIPELINE_CUDA) && SLIMCV_PIPELINE_CUDA
        require(gpu::should_use_cuda(262144, 262144) == pipeline::backend::gpu_available(),
                "auto mode at threshold must match gpu_available()");
#else
        require(!gpu::should_use_cuda(262144, 262144), "non-CUDA build must disable CUDA");
#endif
    }
    {
        ScopedBackendEnv env("cuda");
#if defined(SLIMCV_PIPELINE_CUDA) && SLIMCV_PIPELINE_CUDA
        require(gpu::should_use_cuda(1, 262144) == pipeline::backend::gpu_available(),
                "cuda mode must match gpu_available() even below threshold");
#else
        require(!gpu::should_use_cuda(1, 262144), "non-CUDA build must disable CUDA");
#endif
    }
    std::cout << "  [PASS] gpu_dispatch policy\n";
}

void test_remap_hook() {
    auto run_case = [](std::size_t sh, std::size_t sw, std::size_t dh, std::size_t dw,
                       std::size_t ch, const char* backend_b) {
        auto src_f32 = make_seq<float>(sh * sw * ch, 101u);
        auto src_u8 = make_seq<std::uint8_t>(sh * sw * ch, 102u);
        std::vector<float> my(dh * dw), mx(dh * dw);
        for (std::size_t y = 0; y < dh; ++y) {
            for (std::size_t x = 0; x < dw; ++x) {
                my[y * dw + x] = -1.25f + static_cast<float>(y) * (static_cast<float>(sh) / static_cast<float>(dh));
                mx[y * dw + x] = -1.50f + static_cast<float>(x) * (static_cast<float>(sw) / static_cast<float>(dw));
            }
        }
        my[3] = std::numeric_limits<float>::quiet_NaN();

        for (auto order : {RemapOrder::nearest, RemapOrder::linear}) {
            for (auto border : {GaussianBorder::constant, GaussianBorder::reflect, GaussianBorder::nearest}) {
                RemapOptions opt{order, border, 0.25, false};
                std::vector<float> ref(dh * dw * ch), got(dh * dw * ch);
                {
                    ScopedBackendEnv env("cpu");
                    require(remap_2d_into(src_f32.data(), my.data(), mx.data(), ref.data(),
                                          PixelType::float32, PixelType::float32, PixelType::float32,
                                          sh, sw, ch, dh, dw, opt),
                            "CPU remap_2d_into f32 failed");
                }
                {
                    ScopedBackendEnv env(backend_b);
                    require(remap_2d_into(src_f32.data(), my.data(), mx.data(), got.data(),
                                          PixelType::float32, PixelType::float32, PixelType::float32,
                                          sh, sw, ch, dh, dw, opt),
                            "Backend remap_2d_into f32 failed");
                }
                for (std::size_t i = 0; i < ref.size(); ++i) {
                    require(std::abs(ref[i] - got[i]) <= 1e-5f, "remap f32 parity mismatch");
                }
            }
        }

        // u8 nearest + reflect
        RemapOptions u8_opt{RemapOrder::nearest, GaussianBorder::reflect, 0.0, false};
        std::vector<std::uint8_t> ref_u8(dh * dw * ch), got_u8(dh * dw * ch);
        {
            ScopedBackendEnv env("cpu");
            require(remap_2d_into(src_u8.data(), my.data(), mx.data(), ref_u8.data(),
                                  PixelType::uint8, PixelType::float32, PixelType::uint8,
                                  sh, sw, ch, dh, dw, u8_opt),
                    "CPU remap_2d_into u8 failed");
        }
        {
            ScopedBackendEnv env(backend_b);
            require(remap_2d_into(src_u8.data(), my.data(), mx.data(), got_u8.data(),
                                  PixelType::uint8, PixelType::float32, PixelType::uint8,
                                  sh, sw, ch, dh, dw, u8_opt),
                    "Backend remap_2d_into u8 failed");
        }
        require(ref_u8 == got_u8, "remap u8 nearest parity mismatch");

        // Unsupported border (mirror) falls back cleanly under backend_b
        RemapOptions mirror_opt{RemapOrder::linear, GaussianBorder::mirror, 0.0, false};
        std::vector<float> ref_m(dh * dw * ch), got_m(dh * dw * ch);
        {
            ScopedBackendEnv env("cpu");
            require(remap_2d_into(src_f32.data(), my.data(), mx.data(), ref_m.data(),
                                  PixelType::float32, PixelType::float32, PixelType::float32,
                                  sh, sw, ch, dh, dw, mirror_opt),
                    "CPU remap mirror failed");
        }
        {
            ScopedBackendEnv env(backend_b);
            require(remap_2d_into(src_f32.data(), my.data(), mx.data(), got_m.data(),
                                  PixelType::float32, PixelType::float32, PixelType::float32,
                                  sh, sw, ch, dh, dw, mirror_opt),
                    "Backend remap mirror fallback failed");
        }
        require(ref_m == got_m, "remap mirror fallback mismatch");
    };

    // Small (forced CUDA) and Large (>= 262144 auto dispatch)
    run_case(31, 37, 29, 41, 3, "cuda");
    run_case(256, 256, 512, 512, 1, "auto");

    // Invalid input check
    require(!remap_2d_into(nullptr, nullptr, nullptr, nullptr,
                           PixelType::float32, PixelType::float32, PixelType::float32,
                           4, 4, 1, 4, 4, {}),
            "remap_2d_into must reject null pointers");
    std::cout << "  [PASS] remap_2d_into hook\n";
}

void test_knn_hook() {
    auto check_f32 = [](std::size_t nq, std::size_t ndb, std::size_t dim, std::size_t k,
                        spatial::DistanceKind metric, const char* backend_b) {
        auto q = make_seq<float>(nq * dim, 201u);
        auto db = make_seq<float>(ndb * dim, 202u);
        spatial::KnnMatchResult ref, got;
        {
            ScopedBackendEnv env("cpu");
            ref = spatial::knn_match_bruteforce(q.data(), nq, db.data(), ndb, dim, k, metric);
        }
        {
            ScopedBackendEnv env(backend_b);
            got = spatial::knn_match_bruteforce(q.data(), nq, db.data(), ndb, dim, k, metric);
        }
        require(ref.indices == got.indices, "knn f32 indices mismatch");
        for (std::size_t i = 0; i < ref.distances.size(); ++i) {
            require(std::abs(ref.distances[i] - got.distances[i]) <= 1e-4, "knn f32 distances mismatch");
        }
    };

    auto check_u8 = [](std::size_t nq, std::size_t ndb, std::size_t bpd, std::size_t k,
                       const char* backend_b) {
        auto q = make_seq<std::uint8_t>(nq * bpd, 301u);
        auto db = make_seq<std::uint8_t>(ndb * bpd, 302u);
        spatial::KnnMatchResult ref, got;
        {
            ScopedBackendEnv env("cpu");
            ref = spatial::knn_match_bruteforce(q.data(), nq, db.data(), ndb, bpd, k, spatial::DistanceKind::hamming);
        }
        {
            ScopedBackendEnv env(backend_b);
            got = spatial::knn_match_bruteforce(q.data(), nq, db.data(), ndb, bpd, k, spatial::DistanceKind::hamming);
        }
        require(ref.indices == got.indices, "knn u8 indices mismatch");
        require(ref.distances == got.distances, "knn u8 distances mismatch");
    };

    // Small (forced CUDA)
    check_f32(33, 51, 24, 5, spatial::DistanceKind::l2, "cuda");
    check_f32(33, 51, 24, 5, spatial::DistanceKind::l2_sq, "cuda");
    check_u8(29, 47, 32, 4, "cuda");

    // Large (auto dispatch >= 262144 pairs)
    check_f32(512, 512, 16, 3, spatial::DistanceKind::l2, "auto");
    check_u8(512, 512, 16, 3, "auto");

    // k > 64 fallback under cuda mode
    check_f32(16, 80, 8, 70, spatial::DistanceKind::l2, "cuda");

    // Invalid metric throws
    bool threw = false;
    try {
        std::uint8_t dummy[8]{};
        (void)spatial::knn_match_bruteforce(dummy, 1, dummy, 1, 8, 1, spatial::DistanceKind::l2);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, "knn u8 with l2 must throw");
    std::cout << "  [PASS] spatial knn_match hook\n";
}

void test_stereo_sgm_hook() {
    auto run_case = [](std::size_t h, std::size_t w, int ndisp, StereoSgmMode mode, const char* backend_b) {
        std::vector<std::uint8_t> left(h * w), right(h * w);
        std::uint32_t seed = 401u;
        for (std::size_t y = 0; y < h; ++y) {
            for (std::size_t x = 0; x < w; ++x) {
                seed = 1664525u * seed + 1013904223u;
                const std::uint8_t v = static_cast<std::uint8_t>((seed >> 24) ^ ((x * 7 + y * 3) & 0xFFu));
                left[y * w + x] = v;
            }
        }
        // Shift right image properly so disparity ~ 5
        for (std::size_t y = 0; y < h; ++y) {
            for (std::size_t x = 0; x < w; ++x) {
                right[y * w + x] = (x >= 5) ? left[y * w + x - 5] : left[y * w];
            }
        }

        StereoSgmOptions opt;
        opt.num_disparities = ndisp;
        opt.P1 = 10;
        opt.P2 = 120;
        opt.mode = mode;
        opt.census_radius = 2;
        opt.uniqueness_ratio = 5;
        opt.disp12_max_diff = 1;
        opt.speckle_window_size = 16;
        opt.speckle_range = 2;

        std::vector<double> ref(h * w), got(h * w);
        {
            ScopedBackendEnv env("cpu");
            require(stereo_sgm_into(left.data(), right.data(), h, w, ref.data(), opt),
                    "CPU stereo_sgm_into failed");
        }
        {
            ScopedBackendEnv env(backend_b);
            require(stereo_sgm_into(left.data(), right.data(), h, w, got.data(), opt),
                    "Backend stereo_sgm_into failed");
        }
        for (std::size_t i = 0; i < ref.size(); ++i) {
            require(std::abs(ref[i] - got[i]) <= 1e-12, "stereo_sgm disparity mismatch");
        }
    };

    // Small (forced CUDA) across all 3 path modes
    run_case(40, 64, 16, StereoSgmMode::sgm_8path, "cuda");
    run_case(40, 64, 16, StereoSgmMode::sgm_5path, "cuda");
    run_case(40, 64, 16, StereoSgmMode::sgm_4path, "cuda");

    // Large (>= 131072 work units for auto dispatch: 256 * 256 * 2 = 131072)
    run_case(256, 256, 16, StereoSgmMode::sgm_8path, "auto");

    // Invalid option check
    require(!stereo_sgm_into(nullptr, nullptr, 10, 10, static_cast<double*>(nullptr), {}),
            "stereo_sgm_into must reject null pointers");
    std::cout << "  [PASS] stereo_sgm_into hook\n";
}

void test_edt_hook() {
    auto run_case = [](std::span<const std::size_t> shape, std::span<const double> sampling, const char* backend_b) {
        std::size_t count = 1;
        for (std::size_t d : shape) count *= d;
        std::vector<std::uint8_t> mask(count, 1);
        for (std::size_t i = 0; i < count; i += 97) {
            mask[i] = 0;
        }
        mask[count / 2] = 0;

        std::vector<double> ref_d(count), got_d(count);
        std::vector<float> ref_f(count), got_f(count);
        {
            ScopedBackendEnv env("cpu");
            distance_transform_edt_into(mask.data(), shape, sampling, ref_d.data(), nullptr, 0);
            distance_transform_edt_into(mask.data(), shape, sampling, ref_f.data(), nullptr, 0);
        }
        {
            ScopedBackendEnv env(backend_b);
            distance_transform_edt_into(mask.data(), shape, sampling, got_d.data(), nullptr, 0);
            distance_transform_edt_into(mask.data(), shape, sampling, got_f.data(), nullptr, 0);
        }
        for (std::size_t i = 0; i < count; ++i) {
            require(std::abs(ref_d[i] - got_d[i]) <= 1e-12, "EDT f64 mismatch");
            require(std::abs(ref_f[i] - got_f[i]) <= 1e-5f, "EDT f32 mismatch");
        }
    };

    // Small 2D isotropic + 3D anisotropic (forced CUDA)
    const std::size_t s2_small[2] = {43, 57};
    run_case(s2_small, {}, "cuda");
    const std::size_t s3_small[3] = {11, 17, 23};
    const double samp3[3] = {1.5, 0.75, 2.0};
    run_case(s3_small, samp3, "cuda");

    // Large 2D (>= 262144 auto dispatch)
    const std::size_t s2_large[2] = {512, 512};
    const double samp2[2] = {1.25, 0.8};
    run_case(s2_large, samp2, "auto");

    std::cout << "  [PASS] distance_transform_edt_into hook\n";
}

void test_poisson_blend_hook() {
    auto run_disk = [](std::size_t h, std::size_t w, const char* backend_b) {
        std::vector<double> src(h * w * 3), dst(h * w * 3);
        std::vector<std::uint8_t> mask(h * w, 0);
        const double cy = 0.5 * static_cast<double>(h - 1);
        const double cx = 0.5 * static_cast<double>(w - 1);
        const double rad = 0.35 * static_cast<double>(std::min(h, w));
        for (std::size_t y = 0; y < h; ++y) {
            for (std::size_t x = 0; x < w; ++x) {
                for (std::size_t c = 0; c < 3; ++c) {
                    const std::size_t idx = (y * w + x) * 3 + c;
                    src[idx] = std::sin(0.07 * static_cast<double>(x) + 0.05 * static_cast<double>(y) + static_cast<double>(c));
                    dst[idx] = 0.5 + 0.1 * std::cos(0.03 * static_cast<double>(x) - 0.04 * static_cast<double>(y));
                }
                const double dy = static_cast<double>(y) - cy;
                const double dx = static_cast<double>(x) - cx;
                if (dy * dy + dx * dx <= rad * rad) {
                    mask[y * w + x] = 255;
                }
            }
        }
        std::vector<double> ref(h * w * 3), got(h * w * 3);
        {
            ScopedBackendEnv env("cpu");
            require(poisson_blend_into(src.data(), dst.data(), mask.data(), ref.data(),
                                       h, w, h, w, 3,
                                       static_cast<std::ptrdiff_t>(h / 2), static_cast<std::ptrdiff_t>(w / 2),
                                       PoissonBlendMethod::normal),
                    "CPU poisson_blend_into failed");
        }
        {
            ScopedBackendEnv env(backend_b);
            require(poisson_blend_into(src.data(), dst.data(), mask.data(), got.data(),
                                       h, w, h, w, 3,
                                       static_cast<std::ptrdiff_t>(h / 2), static_cast<std::ptrdiff_t>(w / 2),
                                       PoissonBlendMethod::normal),
                    "Backend poisson_blend_into failed");
        }
        for (std::size_t i = 0; i < ref.size(); ++i) {
            require(std::abs(ref[i] - got[i]) <= 1e-8, "poisson_blend_into arbitrary mask parity mismatch");
        }
    };

    // Small arbitrary mask (forced CUDA)
    run_disk(48, 56, "cuda");
    // Rectangular mask still matches CPU DST-I
    {
        constexpr std::size_t h = 40, w = 48;
        auto src = make_seq<float>(h * w, 501u);
        auto dst = make_seq<float>(h * w, 502u);
        std::vector<std::uint8_t> mask(h * w, 0);
        for (std::size_t y = 8; y < 32; ++y) {
            for (std::size_t x = 10; x < 38; ++x) {
                mask[y * w + x] = 1;
            }
        }
        std::vector<float> ref(h * w), got(h * w);
        {
            ScopedBackendEnv env("cpu");
            require(poisson_blend_into(src.data(), dst.data(), mask.data(), ref.data(),
                                       h, w, h, w, 1, 20, 24, PoissonBlendMethod::mixed),
                    "CPU rect poisson_blend_into failed");
        }
        {
            ScopedBackendEnv env("cuda");
            require(poisson_blend_into(src.data(), dst.data(), mask.data(), got.data(),
                                       h, w, h, w, 1, 20, 24, PoissonBlendMethod::mixed),
                    "CUDA rect poisson_blend_into failed");
        }
        for (std::size_t i = 0; i < ref.size(); ++i) {
            require(std::abs(ref[i] - got[i]) <= 1e-6f, "poisson_blend_into rect mismatch");
        }
    }

    require(!poisson_blend_into(static_cast<const double*>(nullptr), nullptr, nullptr, nullptr,
                                8, 8, 8, 8, 1, 4, 4),
            "poisson_blend_into must reject null pointers");
    std::cout << "  [PASS] poisson_blend_into hook\n";
}

} // namespace

int main() {
    std::cout << std::unitbuf;
    try {
        test_dispatch_policy();
        test_remap_hook();
        test_knn_hook();
        test_stereo_sgm_hook();
        test_edt_hook();
        test_poisson_blend_hook();
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
    std::cout << "All GPU hook native tests passed.\n";
    return 0;
}
