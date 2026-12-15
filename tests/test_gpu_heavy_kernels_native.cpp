#include "slimcv/fast_filters.hpp"
#include "slimcv/gpu_dispatch.hpp"
#include "slimcv/gpu_heavy_kernels.hpp"
#include "slimcv/optical_flow_fast.hpp"
#include "slimcv/pipeline_gpu.hpp"
#include "slimcv/vision3d_recon.hpp"
#include "slimcv/vision3d_tsdf.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <span>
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
std::vector<T> make_pattern(std::size_t n, std::uint32_t seed) {
    std::vector<T> out(n);
    for (std::size_t i = 0; i < n; ++i) {
        seed = 1664525u * seed + 1013904223u;
        const double u = static_cast<double>(seed) / 4294967296.0;
        out[i] = static_cast<T>(0.2 + 0.6 * u + 0.15 * std::sin(0.11 * static_cast<double>(i)));
    }
    return out;
}

std::vector<const char*> active_gpu_modes() {
    const auto requested = get_backend_env();
    std::vector<const char*> modes;
    if (requested != "vulkan") {
        ScopedBackendEnv env("cuda");
        if (gpu::should_use_cuda(1, 0)) modes.push_back("cuda");
        else require(requested != "cuda", "SLIMCV_PIPELINE_BACKEND=cuda requires a working CUDA device");
    }
    if (requested != "cuda") {
        ScopedBackendEnv env("vulkan");
        if (gpu::should_use_vulkan(1, 0)) modes.push_back("vulkan");
        else require(requested != "vulkan", "SLIMCV_PIPELINE_BACKEND=vulkan requires a Vulkan compute device");
    }
    return modes;
}

gpu::GpuBackend mode_to_enum(const char* mode) {
    if (std::strcmp(mode, "cuda") == 0) return gpu::GpuBackend::cuda;
    if (std::strcmp(mode, "vulkan") == 0) return gpu::GpuBackend::vulkan;
    return gpu::GpuBackend::cpu;
}

void test_guided_filter(const std::vector<const char*>& modes) {
    auto run_case = [&](std::size_t h, std::size_t w, std::size_t gch, std::size_t sch,
                        int radius, int subsample) {
        auto g_f32 = make_pattern<float>(h * w * gch, 101u);
        auto s_f32 = make_pattern<float>(h * w * sch, 102u);
        auto g_f64 = make_pattern<double>(h * w * gch, 103u);
        auto s_f64 = make_pattern<double>(h * w * sch, 104u);

        std::vector<float> ref_f32(h * w * sch), got_f32(h * w * sch);
        std::vector<double> ref_f64(h * w * sch), got_f64(h * w * sch);
        {
            ScopedBackendEnv env("cpu");
            require(guided_filter_into(g_f32.data(), s_f32.data(), ref_f32.data(),
                                       h, w, gch, sch, radius, 1e-2, subsample),
                    "CPU guided_filter f32 failed");
            require(guided_filter_into(g_f64.data(), s_f64.data(), ref_f64.data(),
                                       h, w, gch, sch, radius, 1e-2, subsample),
                    "CPU guided_filter f64 failed");
        }

        for (const char* mode : modes) {
            {
                ScopedBackendEnv env(mode);
                require(guided_filter_into(g_f32.data(), s_f32.data(), got_f32.data(),
                                           h, w, gch, sch, radius, 1e-2, subsample),
                        "GPU guided_filter f32 failed");
                require(guided_filter_into(g_f64.data(), s_f64.data(), got_f64.data(),
                                           h, w, gch, sch, radius, 1e-2, subsample),
                        "GPU guided_filter f64 failed");
            }
            for (std::size_t i = 0; i < ref_f32.size(); ++i) {
                require(std::abs(ref_f32[i] - got_f32[i]) <= 1e-5f, "guided_filter f32 mismatch");
                require(std::abs(ref_f64[i] - got_f64[i]) <= 1e-9, "guided_filter f64 mismatch");
            }

            // Direct gpu_guided_filter_box_ab check
            std::vector<double> direct_f64(h * w * sch, 0.0);
            const bool ok_dir = gpu_heavy::gpu_guided_filter_box_ab(
                g_f64.data(), s_f64.data(), direct_f64.data(),
                h, w, gch, sch, radius, 1e-2, subsample, true, mode_to_enum(mode));
            if (!ok_dir) {
                throw std::runtime_error(std::string("direct gpu_guided_filter_box_ab failed on ") + mode);
            }
            for (std::size_t i = 0; i < ref_f64.size(); ++i) {
                require(std::abs(ref_f64[i] - direct_f64[i]) <= 1e-9,
                        "direct gpu_guided_filter_box_ab f64 mismatch");
            }
        }
    };

    run_case(41, 53, 1, 1, 4, 1);
    run_case(41, 53, 3, 2, 4, 1);
    run_case(64, 72, 3, 3, 6, 2);
    run_case(75, 81, 1, 1, 36, 1); // exercises sliding-window r > 32 path
    std::cout << "  [PASS] guided_filter & gpu_guided_filter_box_ab\n";
}

void test_bilateral_grid(const std::vector<const char*>& modes) {
    auto run_case = [&](std::size_t h, std::size_t w, std::size_t ch) {
        auto s_f32 = make_pattern<float>(h * w * ch, 201u);
        auto s_f64 = make_pattern<double>(h * w * ch, 202u);
        std::vector<float> ref_f32(h * w * ch), got_f32(h * w * ch);
        std::vector<double> ref_f64(h * w * ch), got_f64(h * w * ch);
        {
            ScopedBackendEnv env("cpu");
            require(bilateral_grid_into(s_f32.data(), ref_f32.data(), h, w, ch, 4.0, 0.15),
                    "CPU bilateral_grid f32 failed");
            require(bilateral_grid_into(s_f64.data(), ref_f64.data(), h, w, ch, 4.0, 0.15),
                    "CPU bilateral_grid f64 failed");
        }
        for (const char* mode : modes) {
            ScopedBackendEnv env(mode);
            require(bilateral_grid_into(s_f32.data(), got_f32.data(), h, w, ch, 4.0, 0.15),
                    "GPU bilateral_grid f32 failed");
            require(bilateral_grid_into(s_f64.data(), got_f64.data(), h, w, ch, 4.0, 0.15),
                    "GPU bilateral_grid f64 failed");
            for (std::size_t i = 0; i < ref_f32.size(); ++i) {
                require(std::abs(ref_f32[i] - got_f32[i]) <= 1e-5f, "bilateral_grid f32 mismatch");
                require(std::abs(ref_f64[i] - got_f64[i]) <= 1e-9, "bilateral_grid f64 mismatch");
            }
        }
    };
    run_case(47, 59, 1);
    run_case(47, 59, 3);
    std::cout << "  [PASS] bilateral_grid & gpu_bilateral_grid_slice\n";
}

void make_flow_pair(std::size_t h, std::size_t w, float shift_x, float shift_y,
                    std::vector<float>& img0, std::vector<float>& img1) {
    img0.resize(h * w);
    img1.resize(h * w);
    auto field = [](float x, float y) -> float {
        return 128.0f + 50.0f * std::sin(0.14f * x) * std::cos(0.12f * y) +
               30.0f * std::cos(0.27f * x + 0.19f * y);
    };
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            img0[y * w + x] = field(static_cast<float>(x), static_cast<float>(y));
            img1[y * w + x] = field(static_cast<float>(x) - shift_x, static_cast<float>(y) - shift_y);
        }
    }
}

void test_dis_optical_flow(const std::vector<const char*>& modes) {
    constexpr std::size_t h = 72, w = 88;
    std::vector<float> img0, img1;
    make_flow_pair(h, w, 1.75f, -1.25f, img0, img1);

    DisOptions opt;
    opt.preset = DisPreset::medium;
    opt.patch_size = 8;
    opt.grad_descent_iters = 12;
    opt.variational_refinement_iters = 3;

    std::vector<float> ref(2 * h * w), got(2 * h * w);
    {
        ScopedBackendEnv env("cpu");
        require(optical_flow_dis_into(img0.data(), img1.data(), ref.data(), h, w, opt),
                "CPU optical_flow_dis failed");
    }

    for (const char* mode : modes) {
        {
            ScopedBackendEnv env(mode);
            require(optical_flow_dis_into(img0.data(), img1.data(), got.data(), h, w, opt),
                    "GPU optical_flow_dis failed");
        }
        for (std::size_t i = 0; i < ref.size(); ++i) {
            require(std::abs(ref[i] - got[i]) <= 1e-4f, "optical_flow_dis parity mismatch");
        }
    }
    std::cout << "  [PASS] optical_flow_dis & gpu_optical_flow_dis_search\n";
}

void test_pyrlk_optical_flow(const std::vector<const char*>& modes) {
    constexpr std::size_t h = 80, w = 96;
    std::vector<float> img0, img1;
    make_flow_pair(h, w, 2.25f, -1.5f, img0, img1);

    std::vector<float> pts_f32;
    std::vector<double> pts_f64;
    for (int y = 16; y <= 64; y += 12) {
        for (int x = 16; x <= 80; x += 12) {
            pts_f32.push_back(static_cast<float>(x) + 0.25f);
            pts_f32.push_back(static_cast<float>(y) + 0.5f);
            pts_f64.push_back(static_cast<double>(x) + 0.25);
            pts_f64.push_back(static_cast<double>(y) + 0.5);
        }
    }
    // Add an out-of-bounds test point
    pts_f32.push_back(-50.0f); pts_f32.push_back(10.0f);
    pts_f64.push_back(-50.0); pts_f64.push_back(10.0);

    const std::size_t npts = pts_f32.size() / 2;
    PyrLkOptions opt;
    opt.win_w = 15;
    opt.win_h = 15;
    opt.max_level = 3;
    opt.max_iters = 25;
    opt.fb_threshold = 0.5;

    std::vector<float> ref_f32(2 * npts), got_f32(2 * npts), ref_e32(npts), got_e32(npts);
    std::vector<double> ref_f64(2 * npts), got_f64(2 * npts), ref_e64(npts), got_e64(npts);
    std::vector<std::uint8_t> ref_st32(npts), got_st32(npts), ref_st64(npts), got_st64(npts);
    {
        ScopedBackendEnv env("cpu");
        require(optical_flow_pyrlk_into(img0.data(), img1.data(), h, w,
                                        pts_f32.data(), ref_f32.data(), ref_st32.data(), ref_e32.data(),
                                        npts, false, opt),
                "CPU pyrlk f32 failed");
        require(optical_flow_pyrlk_into(img0.data(), img1.data(), h, w,
                                        pts_f64.data(), ref_f64.data(), ref_st64.data(), ref_e64.data(),
                                        npts, false, opt),
                "CPU pyrlk f64 failed");
    }

    for (const char* mode : modes) {
        {
            ScopedBackendEnv env(mode);
            require(optical_flow_pyrlk_into(img0.data(), img1.data(), h, w,
                                            pts_f32.data(), got_f32.data(), got_st32.data(), got_e32.data(),
                                            npts, false, opt),
                    "GPU pyrlk f32 failed");
            require(optical_flow_pyrlk_into(img0.data(), img1.data(), h, w,
                                            pts_f64.data(), got_f64.data(), got_st64.data(), got_e64.data(),
                                            npts, false, opt),
                    "GPU pyrlk f64 failed");
        }
        require(ref_st32 == got_st32, "pyrlk f32 status mismatch");
        require(ref_st64 == got_st64, "pyrlk f64 status mismatch");
        for (std::size_t i = 0; i < npts; ++i) {
            if (ref_st32[i]) {
                require(std::abs(ref_f32[2 * i] - got_f32[2 * i]) <= 1e-4f &&
                        std::abs(ref_f32[2 * i + 1] - got_f32[2 * i + 1]) <= 1e-4f,
                        "pyrlk f32 coords mismatch");
                require(std::abs(ref_e32[i] - got_e32[i]) <= 1e-3f, "pyrlk f32 err mismatch");
            }
            if (ref_st64[i]) {
                require(std::abs(ref_f64[2 * i] - got_f64[2 * i]) <= 1e-4 &&
                        std::abs(ref_f64[2 * i + 1] - got_f64[2 * i + 1]) <= 1e-4,
                        "pyrlk f64 coords mismatch");
                require(std::abs(ref_e64[i] - got_e64[i]) <= 1e-3, "pyrlk f64 err mismatch");
            }
        }
    }
    std::cout << "  [PASS] optical_flow_pyrlk & gpu_pyrlk_patch_refine\n";
}

void test_tsdf_volume(const std::vector<const char*>& modes) {
    constexpr std::size_t h = 64, w = 80;
    const double K[9] = {80.0, 0.0, 40.0, 0.0, 80.0, 32.0, 0.0, 0.0, 1.0};
    const double pose1[16] = {
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    };
    const double pose2[16] = {
        1.0, 0.0, 0.0, 0.05,
        0.0, 1.0, 0.0, -0.02,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    };
    std::vector<double> depth(h * w);
    std::vector<double> rgb(h * w * 3);
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            const double dx = (static_cast<double>(x) - 40.0) / 80.0;
            const double dy = (static_cast<double>(y) - 32.0) / 80.0;
            depth[y * w + x] = 1.2 + 0.15 * (dx * dx + dy * dy);
            rgb[(y * w + x) * 3 + 0] = 0.2 + 0.5 * (static_cast<double>(x) / w);
            rgb[(y * w + x) * 3 + 1] = 0.3 + 0.4 * (static_cast<double>(y) / h);
            rgb[(y * w + x) * 3 + 2] = 0.7;
        }
    }

    vision3d::TsdfMesh ref_mesh;
    std::size_t ref_blocks = 0;
    {
        ScopedBackendEnv env("cpu");
        vision3d::TSDFVolume vol(0.03, 0.09, 8);
        vol.integrate(depth.data(), h, w, K, pose1, nullptr, 1.0, 3.0);
        vol.integrate(depth.data(), h, w, K, pose1, rgb.data(), 1.0, 3.0);
        vol.integrate(depth.data(), h, w, K, pose2, rgb.data(), 1.0, 3.0);
        ref_blocks = vol.num_blocks();
        ref_mesh = vol.extract_mesh();
        require(!ref_mesh.vertices.empty() && !ref_mesh.faces.empty(), "TSDF CPU mesh empty");
        require(ref_mesh.colors.size() == ref_mesh.vertices.size(), "TSDF CPU colors missing");
        for (std::size_t i = 2; i < ref_mesh.colors.size(); i += 3) {
            require(std::abs(ref_mesh.colors[i] - 0.7) <= 1e-5, "depth-only frame diluted TSDF color");
        }
    }

    for (const char* mode : modes) {
        vision3d::TsdfMesh got_mesh;
        std::size_t got_blocks = 0;
        {
            ScopedBackendEnv env(mode);
            vision3d::TSDFVolume vol(0.03, 0.09, 8);
            vol.integrate(depth.data(), h, w, K, pose1, rgb.data(), 1.0, 3.0);
            vol.integrate(depth.data(), h, w, K, pose1, nullptr, 1.0, 3.0);
            vol.integrate(depth.data(), h, w, K, pose2, rgb.data(), 1.0, 3.0);
            got_blocks = vol.num_blocks();
            got_mesh = vol.extract_mesh();
        }
        require(got_blocks == ref_blocks, "TSDF block count mismatch");
        require(got_mesh.vertices.size() == ref_mesh.vertices.size(), "TSDF vertex count mismatch");
        require(got_mesh.faces == ref_mesh.faces, "TSDF face topology mismatch");
        require(got_mesh.colors.size() == ref_mesh.colors.size(), "TSDF color count mismatch");
        for (std::size_t i = 0; i < ref_mesh.vertices.size(); ++i) {
            require(std::abs(ref_mesh.vertices[i] - got_mesh.vertices[i]) <= 1e-5,
                    "TSDF vertex mismatch");
            require(std::abs(ref_mesh.colors[i] - got_mesh.colors[i]) <= 1e-5,
                    "TSDF color mismatch");
        }

        // Direct block voxel parity test for gpu_tsdf_integrate_blocks
        std::vector<std::int32_t> bcoords;
        for (int bz = 4; bz <= 6; ++bz)
            for (int by = -3; by <= 2; ++by)
                for (int bx = -3; bx <= 2; ++bx) {
                    bcoords.push_back(bx); bcoords.push_back(by); bcoords.push_back(bz);
                }
        const std::size_t nb_dir = bcoords.size() / 3;
        std::vector<gpu_heavy::TsdfVoxel> vox_cpu(nb_dir * 512);

        // A finite black sample counts, but a single invalid channel excludes the triplet.
        std::vector<double> black(h * w * 3, 0.0);
        for (std::size_t p = 1; p < h * w; p += 2) black[p * 3 + 1] = std::numeric_limits<double>::quiet_NaN();

        // All three observations have the same depth and identity pose.
        const double inv_p[16] = {
            1, 0, 0, 0,
            0, 1, 0, 0,
            0, 0, 1, 0,
            0, 0, 0, 1
        };
        for (std::size_t bi = 0; bi < nb_dir; ++bi) {
            for (int lz = 0; lz < 8; ++lz) {
                for (int ly = 0; ly < 8; ++ly) {
                    for (int lx = 0; lx < 8; ++lx) {
                        const std::size_t idx = bi * 512 + static_cast<std::size_t>((lz * 8 + ly) * 8 + lx);
                        const double wx = (static_cast<double>(bcoords[bi * 3 + 0] * 8 + lx) + 0.5) * 0.03;
                        const double wy = (static_cast<double>(bcoords[bi * 3 + 1] * 8 + ly) + 0.5) * 0.03;
                        const double wz = (static_cast<double>(bcoords[bi * 3 + 2] * 8 + lz) + 0.5) * 0.03;
                        if (wz <= 0.0 || wz > 3.09) continue;
                        const auto u = static_cast<std::ptrdiff_t>(std::floor((K[0] * wx / wz + K[2]) + 0.5));
                        const auto v = static_cast<std::ptrdiff_t>(std::floor((K[4] * wy / wz + K[5]) + 0.5));
                        if (u < 0 || u >= static_cast<std::ptrdiff_t>(w) || v < 0 || v >= static_cast<std::ptrdiff_t>(h)) continue;
                        const std::size_t pix = static_cast<std::size_t>(v) * w + static_cast<std::size_t>(u);
                        const double zm = depth[pix];
                        const double sdf = zm - wz;
                        if (sdf < -0.09) continue;
                        const float tsdf_new = static_cast<float>(std::min(1.0, sdf / 0.09));
                        const float color_count = (pix % 2 == 0) ? 2.0f : 1.0f;
                        auto& voxel = vox_cpu[idx];
                        voxel.tsdf = tsdf_new;
                        voxel.depth_weight = 3.0f;
                        voxel.r = static_cast<float>(rgb[pix * 3]) / color_count;
                        voxel.g = static_cast<float>(rgb[pix * 3 + 1]) / color_count;
                        voxel.b = static_cast<float>(rgb[pix * 3 + 2]) / color_count;
                        voxel.color_weight = color_count;
                    }
                }
            }
        }
        auto integrate = [&](std::span<gpu_heavy::TsdfVoxel> voxels, const double* frame) {
            return gpu_heavy::gpu_tsdf_integrate_blocks(
                bcoords.data(), voxels, nb_dir, 8, 0.03, 0.09,
                depth.data(), frame, h, w, K, inv_p, 1.0, 3.0, mode_to_enum(mode));
        };
        std::vector<gpu_heavy::TsdfVoxel> vox_gpu(vox_cpu.size());
        require(!integrate(std::span{vox_gpu}.first(vox_gpu.size() - 1), rgb.data()),
                "TSDF accepted an undersized voxel span");
        auto check_order = [&](std::array<const double*, 3> frames) {
            for (const double* frame : frames) {
                require(integrate(vox_gpu, frame), "direct gpu_tsdf_integrate_blocks failed");
            }
            for (std::size_t i = 0; i < vox_cpu.size(); ++i) {
                const auto& a = vox_cpu[i];
                const auto& b = vox_gpu[i];
                require(a.depth_weight == b.depth_weight && a.color_weight == b.color_weight,
                        "direct gpu_tsdf_integrate_blocks weight mismatch");
                require(std::abs(a.tsdf - b.tsdf) <= 1e-5f && std::abs(a.r - b.r) <= 1e-5f &&
                        std::abs(a.g - b.g) <= 1e-5f && std::abs(a.b - b.b) <= 1e-5f,
                        "direct gpu_tsdf_integrate_blocks voxel mismatch");
            }
        };
        check_order({nullptr, black.data(), rgb.data()});
        std::fill(vox_gpu.begin(), vox_gpu.end(), gpu_heavy::TsdfVoxel{});
        check_order({rgb.data(), black.data(), nullptr});
    }
    std::cout << "  [PASS] TSDFVolume::integrate & gpu_tsdf_integrate_blocks\n";
}

void test_patchmatch_mvs(const std::vector<const char*>& modes) {
    constexpr std::size_t h = 36, w = 44;
    const double K[27] = {
        60.0, 0.0, 22.0, 0.0, 60.0, 18.0, 0.0, 0.0, 1.0,
        60.0, 0.0, 22.0, 0.0, 60.0, 18.0, 0.0, 0.0, 1.0,
        60.0, 0.0, 22.0, 0.0, 60.0, 18.0, 0.0, 0.0, 1.0,
    };
    const double poses[48] = {
        1, 0, 0,  0.00,  0, 1, 0, 0,  0, 0, 1, 0,  0, 0, 0, 1,
        1, 0, 0,  0.12,  0, 1, 0, 0,  0, 0, 1, 0,  0, 0, 0, 1,
        1, 0, 0, -0.10,  0, 1, 0, 0.03, 0, 0, 1, 0, 0, 0, 0, 1,
    };
    // Textured fronto-parallel plane at depth Z = 2.0
    auto tex = [](double X, double Y) -> double {
        return 0.5 + 0.3 * std::sin(7.0 * X + 3.0 * Y) * std::cos(5.0 * X - 6.0 * Y);
    };
    std::vector<std::vector<double>> imgs(3, std::vector<double>(h * w));
    for (int m = 0; m < 3; ++m) {
        const double tx = poses[m * 16 + 3];
        const double ty = poses[m * 16 + 7];
        for (std::size_t v = 0; v < h; ++v) {
            for (std::size_t u = 0; u < w; ++u) {
                const double X = ((static_cast<double>(u) - 22.0) / 60.0) * 2.0 + tx;
                const double Y = ((static_cast<double>(v) - 18.0) / 60.0) * 2.0 + ty;
                imgs[static_cast<std::size_t>(m)][v * w + u] = tex(X, Y);
            }
        }
    }
    std::vector<vision3d::MvsImageView> views = {
        {imgs[0].data(), h, w},
        {imgs[1].data(), h, w},
        {imgs[2].data(), h, w},
    };

    for (bool geo : {false, true}) {
        vision3d::PatchMatchMvsResult ref;
        {
            ScopedBackendEnv env("cpu");
            ref = vision3d::patchmatch_mvs(views, K, poses, 1.2, 3.0, 0, 2, 2, geo);
        }
        for (const char* mode : modes) {
            vision3d::PatchMatchMvsResult got;
            {
                ScopedBackendEnv env(mode);
                got = vision3d::patchmatch_mvs(views, K, poses, 1.2, 3.0, 0, 2, 2, geo);
            }
            require(got.depth.size() == ref.depth.size(), "MVS depth size mismatch");
            for (std::size_t i = 0; i < ref.depth.size(); ++i) {
                require(std::abs(ref.depth[i] - got.depth[i]) <= 1e-4, "MVS depth parity mismatch");
                require(std::abs(ref.confidence[i] - got.confidence[i]) <= 1e-4, "MVS conf parity mismatch");
            }
            for (std::size_t i = 0; i < ref.normals.size(); ++i) {
                require(std::abs(ref.normals[i] - got.normals[i]) <= 1e-4, "MVS normals parity mismatch");
            }
        }
    }

    // Direct gpu_patchmatch_mvs_eval check: true plane Z=2.0 should have near-zero ZNCC cost
    const double K_inv[9] = {
        1.0 / 60.0, 0.0, -22.0 / 60.0,
        0.0, 1.0 / 60.0, -18.0 / 60.0,
        0.0, 0.0, 1.0,
    };
    std::vector<double> src_flat;
    src_flat.insert(src_flat.end(), imgs[1].begin(), imgs[1].end());
    src_flat.insert(src_flat.end(), imgs[2].begin(), imgs[2].end());
    gpu_heavy::MvsSrcViewDesc sdescs[2]{};
    sdescs[0].img_offset = 0;
    sdescs[0].height = h; sdescs[0].width = w;
    std::memcpy(sdescs[0].K, K + 9, 9 * sizeof(double));
    sdescs[0].R_sr[0] = sdescs[0].R_sr[4] = sdescs[0].R_sr[8] = 1.0;
    sdescs[0].t_sr[0] = -0.12;
    sdescs[1].img_offset = h * w;
    sdescs[1].height = h; sdescs[1].width = w;
    std::memcpy(sdescs[1].K, K + 18, 9 * sizeof(double));
    sdescs[1].R_sr[0] = sdescs[1].R_sr[4] = sdescs[1].R_sr[8] = 1.0;
    sdescs[1].t_sr[0] = 0.10; sdescs[1].t_sr[1] = -0.03;

    const gpu_heavy::MvsCandInput cands[2] = {
        {22, 18, 2.0, 0.0, 0.0, -1.0},
        {22, 18, 0.8, 0.0, 0.0, -1.0},
    };
    std::vector<double> ref_costs(2);
    for (const char* mode : modes) {
        double costs[2]{};
        require(gpu_heavy::gpu_patchmatch_mvs_eval(
                    imgs[0].data(), h, w, K_inv,
                    src_flat.data(), src_flat.size(), sdescs, 2,
                    3, 2, cands, costs, 2, mode_to_enum(mode)),
                "direct gpu_patchmatch_mvs_eval failed");
        require(costs[0] < 0.02, "true depth MVS ZNCC cost must be near 0");
        require(costs[1] > costs[0] + 0.1, "wrong depth MVS ZNCC cost must exceed true depth");
        if (std::strcmp(mode, modes.front()) == 0) {
            ref_costs[0] = costs[0];
            ref_costs[1] = costs[1];
        } else {
            require(std::abs(costs[0] - ref_costs[0]) <= 1e-5 &&
                    std::abs(costs[1] - ref_costs[1]) <= 1e-5,
                    "CUDA vs Vulkan MVS ZNCC mismatch");
        }
    }
    std::cout << "  [PASS] patchmatch_mvs & gpu_patchmatch_mvs_eval\n";
}

} // namespace

int main() {
    std::cout << std::unitbuf;
    try {
        const auto modes = active_gpu_modes();
        std::cout << "Testing heavy GPU kernels on " << modes.size() << " backend(s):";
        for (const char* m : modes) std::cout << " " << m;
        std::cout << "\n";

        test_guided_filter(modes);
        test_bilateral_grid(modes);
        test_dis_optical_flow(modes);
        test_pyrlk_optical_flow(modes);
        test_tsdf_volume(modes);
        test_patchmatch_mvs(modes);
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
    std::cout << "All heavy GPU kernel native tests passed.\n";
    return 0;
}
