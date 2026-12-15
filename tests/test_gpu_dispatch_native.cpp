#include "slimcv/distance_transform.hpp"
#include "slimcv/gpu_kernels.hpp"
#include "slimcv/pipeline.hpp"
#include "slimcv/pipeline_gpu.hpp"
#include "slimcv/pipeline_image.hpp"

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
using namespace slimcv::pipeline;
using namespace slimcv::pipeline::backend;

void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

struct EnvGuard {
    std::string saved;
    bool had_saved = false;

    EnvGuard() {
#ifdef _WIN32
        char* v = nullptr;
        size_t n = 0;
        if (_dupenv_s(&v, &n, "SLIMCV_PIPELINE_BACKEND") == 0 && v) {
            saved = v;
            had_saved = true;
            std::free(v);
        }
#else
        if (const char* v = std::getenv("SLIMCV_PIPELINE_BACKEND")) {
            saved = v;
            had_saved = true;
        }
#endif
    }
    static void set(const char* val) {
#ifdef _WIN32
        _putenv_s("SLIMCV_PIPELINE_BACKEND", val ? val : "");
#else
        if (val && *val) setenv("SLIMCV_PIPELINE_BACKEND", val, 1);
        else unsetenv("SLIMCV_PIPELINE_BACKEND");
#endif
    }
    ~EnvGuard() {
        set(had_saved ? saved.c_str() : nullptr);
    }
};

template <class T>
std::vector<T> make_seq(std::size_t n, std::uint32_t seed = 2026u) {
    std::vector<T> v(n);
    for (auto& x : v) {
        seed = 1664525u * seed + 1013904223u;
        if constexpr (std::is_same_v<T, std::uint8_t>) {
            x = static_cast<std::uint8_t>(seed >> 24);
        } else {
            x = static_cast<T>((static_cast<double>(seed) / 4294967296.0) * 2.0 - 0.5);
        }
    }
    return v;
}

void assert_close_f32(const void* got_p, const void* ref_p, std::size_t n, float tol, const char* msg) {
    const auto* got = static_cast<const float*>(got_p);
    const auto* ref = static_cast<const float*>(ref_p);
    for (std::size_t i = 0; i < n; ++i) {
        if (!(std::abs(got[i] - ref[i]) <= tol)) {
            throw std::runtime_error(std::string(msg) + " at index " + std::to_string(i));
        }
    }
}

void assert_close_f64(const void* got_p, const void* ref_p, std::size_t n, double tol, const char* msg) {
    const auto* got = static_cast<const double*>(got_p);
    const auto* ref = static_cast<const double*>(ref_p);
    for (std::size_t i = 0; i < n; ++i) {
        if (!(std::abs(got[i] - ref[i]) <= tol)) {
            throw std::runtime_error(std::string(msg) + " at index " + std::to_string(i));
        }
    }
}

void verify_masks_for_backend(const char* backend_name, const char* expected_explain, bool large_mask) {
    ImageEngine cpu, gpu;
    const auto check = [&](View input, std::span<const Transform> ops, const char* msg) {
        EnvGuard::set("cpu");
        const Image ref = cpu.run(input, ops);
        EnvGuard::set(backend_name);
        const Image got = gpu.run(input, ops);
        require(gpu.explain().find(expected_explain) != std::string::npos, "mask fell back to CPU");
        require(got.view().dtype == DType::boolean &&
                std::memcmp(got.data(), ref.data(), input.height * input.width) == 0, msg);
    };

    // Both endpoints are one byte per pixel; the cast and both box passes
    // must have four-byte slots, including across device allocation pages.
    constexpr std::size_t h = 257, w = 263;
    const auto src = make_seq<std::uint8_t>(h * w);
    const Transform chain[] = {{Op::cast_f32}, {Op::box_filter, 1.0, Border::reflect}, {Op::greater, 127.5}};
    check({src.data(), h, w, 1, DType::u8}, chain, "u8 -> f32 -> box_filter -> greater mismatch");

    constexpr float inf = std::numeric_limits<float>::infinity();
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    constexpr float denorm = std::numeric_limits<float>::denorm_min();
    constexpr float max_f = std::numeric_limits<float>::max();
    constexpr double tiny = std::numeric_limits<double>::min();
    constexpr double huge = std::numeric_limits<double>::max();
    const std::array values{-inf, -max_f, -0.5f, -denorm, -0.0f, 0.0f, denorm, 0.5f, max_f, inf, nan};
    for (double threshold : {std::nextafter(0.5, 0.0), 0.5, std::nextafter(0.5, 1.0),
                             std::nextafter(-0.5, -1.0), -tiny, 0.0, tiny, -huge, huge,
                             -double(inf), double(inf), double(nan)}) {
        const Transform ops[] = {{Op::greater, threshold}};
        check({values.data(), 1, values.size(), 1, DType::f32}, ops, "strict f32 comparison mismatch");
    }

    // Packed mask with a partial final workgroup, including noncanonical true bytes.
    std::array<std::uint8_t, 257> bytes;
    for (std::size_t i = 0; i < bytes.size(); ++i) bytes[i] = static_cast<std::uint8_t>(i);
    for (auto type : {DType::boolean, DType::u8}) {
        for (double threshold : {-tiny, std::nextafter(1.0, 0.0), 1.0, std::nextafter(128.0, 0.0),
                                 std::nextafter(255.0, 0.0), -double(inf), double(inf), double(nan)}) {
            const Transform ops[] = {{Op::greater, threshold}};
            check({bytes.data(), 1, bytes.size(), 1, type}, ops, "strict byte comparison mismatch");
        }
    }

    if (large_mask) {
        // 65537 groups: crosses the Vulkan minimum X limit, leaving a padding
        // group on a two-row dispatch and just one valid bit in the last word.
        constexpr std::size_t n = 65536u * 256u + 1;
        std::vector<std::uint8_t> pixels(n, 0);
        pixels[n / 2] = pixels[n - 1] = 1;
        const Transform ops[] = {{Op::greater, std::nextafter(1.0, 0.0)}};
        check(View::from_shape(pixels.data(), std::array{n}, DType::u8), ops, "large linear mask mismatch");
    }
}

void verify_upper_envelope(const char* backend_name, const char* expected_explain) {
    constexpr float ninf = -std::numeric_limits<float>::infinity();
    const std::array<float, 4> src{ninf, ninf, 1, 2};
    const std::array<std::size_t, 2> shape{2, 2};
    const View view = View::from_shape(src.data(), shape, DType::f32);
    Transform upper{Op::parabolic_envelope, 1.0};
    upper.aux_order = 0;
    const Transform ops[] = {upper};
    ImageEngine engine;
    EnvGuard::set("cpu");
    const Image ref = engine.run(view, ops);
    const auto* expected = static_cast<const float*>(ref.data());
    EnvGuard::set(backend_name);
    const Image got = engine.run(view, ops);
    require(engine.explain().find(expected_explain) != std::string::npos, "upper envelope fell back to CPU");
    require(std::equal(expected, expected + src.size(), static_cast<const float*>(got.data())),
            "empty upper hull contaminated the second axis");

    // High-level dilation uses the double-precision line hook. Check both
    // submissions directly as the public operation can fall back per axis.
    const auto line = std::strcmp(backend_name, "cuda") == 0 ? cuda_parabolic_line : vulkan_parabolic_line;
    const std::array<double, 4> input{ninf, ninf, 1, 2};
    std::array<double, 4> result{};
    require(line(input.data(), result.data(), DType::f64, 2, 2, 1, 1.0, false), "upper row hook declined");
    require(result[0] == ninf && result[1] == ninf, "empty upper hull lost negative infinity");
    require(line(result.data(), result.data(), DType::f64, 1, 2, 2, 1.0, false), "upper column hook declined");
    require(std::equal(result.begin(), result.end(), expected), "upper line hooks disagree with CPU");
    std::array<float, 4> dilation{};
    parabolic_envelope_nd_into(src.data(), dilation.data(), shape, {}, false, 1.0);
    require(std::equal(dilation.begin(), dilation.end(), expected), "high-level dilation mismatch");
}

void verify_all_six_ops_for_backend(const char* backend_name, const char* expected_explain) {
    constexpr std::size_t h = 29, w = 37, n = h * w;
    auto img_f32 = make_seq<float>(n, 101u);
    auto aux_f32 = make_seq<float>(n, 202u);
    for (auto& v : aux_f32) {
        if (std::abs(v) < 0.1f) v = 0.35f;
    }
    std::vector<float> map_y(n), map_x(n);
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            map_y[y * w + x] = static_cast<float>(y) + 0.25f;
            map_x[y * w + x] = static_cast<float>(x) - 0.35f;
        }
    }
    map_y[7] = std::numeric_limits<float>::quiet_NaN();

    View v_f32 = View::from_shape(img_f32.data(), std::array<std::size_t, 2>{h, w}, DType::f32);
    auto img_u8 = make_seq<std::uint8_t>(n, 303u);
    View v_u8 = View::from_shape(img_u8.data(), std::array<std::size_t, 2>{h, w}, DType::u8);

    ImageEngine cpu_eng;
    ImageEngine gpu_eng;
    const Transform integral[] = {{Op::integral}};
    const bool has_f64 = std::strcmp(backend_name, "cuda") == 0 || vulkan_supports(v_f32, integral);
    if (has_f64) verify_upper_envelope(backend_name, expected_explain);
    else std::cout << "Vulkan shaderFloat64 unavailable; skipping double-precision cases.\n";

    // 1. box_filter (nearest & reflect, small & large radius)
    for (Border b : {Border::nearest, Border::reflect}) {
        for (double r : {0.0, 2.0, 130.0}) {
            const Transform ops[] = {{Op::box_filter, r, b}};
            EnvGuard::set("cpu");
            const Image ref = cpu_eng.run(v_f32, ops);
            EnvGuard::set(backend_name);
            const Image got = gpu_eng.run(v_f32, ops);
            require(gpu_eng.explain().find(expected_explain) != std::string::npos,
                    "box_filter did not run on expected GPU backend");
            assert_close_f32(got.data(), ref.data(), n, 1e-4f, "box_filter mismatch");
        }
    }

    // 2. iir_gaussian (YVV)
    if (has_f64) {
        const Transform ops[] = {{Op::iir_gaussian, 2.25, Border::nearest}};
        EnvGuard::set("cpu");
        const Image ref = cpu_eng.run(v_f32, ops);
        EnvGuard::set(backend_name);
        const Image got = gpu_eng.run(v_f32, ops);
        require(gpu_eng.explain().find(expected_explain) != std::string::npos,
                "iir_gaussian did not run on expected GPU backend");
        assert_close_f32(got.data(), ref.data(), n, 1e-4f, "iir_gaussian mismatch");
    }

    // 3. remap (nearest & bilinear, nearest & reflect borders, NaN coord -> cval)
    for (int order : {0, 1}) {
        for (Border b : {Border::nearest, Border::reflect}) {
            Transform t{Op::remap, 0.0, b, 4.0, GaussianPrecision::precise,
                        BinaryOp::sub, map_y.data(), map_x.data(), DType::f32, order, -2.5};
            const Transform ops[] = {t};
            EnvGuard::set("cpu");
            const Image ref = cpu_eng.run(v_f32, ops);
            EnvGuard::set(backend_name);
            const Image got = gpu_eng.run(v_f32, ops);
            require(gpu_eng.explain().find(expected_explain) != std::string::npos,
                    "remap did not run on expected GPU backend");
            assert_close_f32(got.data(), ref.data(), n, 1e-4f, "remap mismatch");
            require(static_cast<const float*>(got.data())[7] == -2.5f, "remap NaN->cval mismatch");
        }
    }

    // 4. parabolic_envelope (lower & upper)
    if (has_f64) for (int lower : {1, 0}) {
        Transform t{Op::parabolic_envelope, 0.75};
        t.aux_order = lower;
        const Transform ops[] = {t};
        EnvGuard::set("cpu");
        const Image ref = cpu_eng.run(v_f32, ops);
        EnvGuard::set(backend_name);
        const Image got = gpu_eng.run(v_f32, ops);
        require(gpu_eng.explain().find(expected_explain) != std::string::npos,
                "parabolic_envelope did not run on expected GPU backend");
        assert_close_f32(got.data(), ref.data(), n, 1e-4f, "parabolic_envelope mismatch");
    }

    // 5. integral (f32 -> f64 and u8 -> f64)
    if (has_f64) {
        EnvGuard::set("cpu");
        const Image ref_f = cpu_eng.run(v_f32, integral);
        const Image ref_u = cpu_eng.run(v_u8, integral);
        EnvGuard::set(backend_name);
        const Image got_f = gpu_eng.run(v_f32, integral);
        require(gpu_eng.explain().find(expected_explain) != std::string::npos,
                "integral f32 did not run on expected GPU backend");
        assert_close_f64(got_f.data(), ref_f.data(), n, 1e-9, "integral f32 mismatch");

        const Image got_u = gpu_eng.run(v_u8, integral);
        require(gpu_eng.explain().find(expected_explain) != std::string::npos,
                "integral u8 did not run on expected GPU backend");
        assert_close_f64(got_u.data(), ref_u.data(), n, 1e-12, "integral u8 mismatch");
    }

    // 6. binary_pointwise (all 5 ops)
    for (BinaryOp bop : {BinaryOp::sub, BinaryOp::mul, BinaryOp::div, BinaryOp::min, BinaryOp::max}) {
        Transform t{Op::binary_pointwise};
        t.binary_op = bop;
        t.aux_a = aux_f32.data();
        t.aux_dtype = DType::f32;
        const Transform ops[] = {t};
        EnvGuard::set("cpu");
        const Image ref = cpu_eng.run(v_f32, ops);
        EnvGuard::set(backend_name);
        const Image got = gpu_eng.run(v_f32, ops);
        require(gpu_eng.explain().find(expected_explain) != std::string::npos,
                "binary_pointwise did not run on expected GPU backend");
        assert_close_f32(got.data(), ref.data(), n, 1e-5f, "binary_pointwise mismatch");
    }

    // 7. Fused multi-stage chain: rgb2gray -> box_filter -> sobel -> greater
    {
        auto rgb = make_seq<float>(n * 3, 404u);
        View v_rgb = View::from_shape(rgb.data(), std::array<std::size_t, 2>{h, w}, DType::f32, 3);
        const Transform ops[] = {
            {Op::rgb2gray},
            {Op::box_filter, 2.0, Border::reflect},
            {Op::sobel},
            {Op::greater, 0.15},
        };
        EnvGuard::set("cpu");
        const Image ref = cpu_eng.run(v_rgb, ops);
        EnvGuard::set(backend_name);
        const Image got = gpu_eng.run(v_rgb, ops);
        require(gpu_eng.explain().find(expected_explain) != std::string::npos,
                "fused rgb2gray->box_filter->sobel->greater did not run on GPU");
        require(got.view().dtype == DType::boolean, "fused output must be boolean");
        require(std::memcmp(got.data(), ref.data(), n) == 0,
                "fused rgb2gray->box_filter->sobel->greater mismatch");
    }

    // 8. Multi-branch horizontal fan-out
    if (has_f64) {
        Transform b0{Op::box_filter, 1.0, Border::nearest};
        Transform b1{Op::binary_pointwise};
        b1.binary_op = BinaryOp::sub;
        b1.aux_a = aux_f32.data();
        b1.aux_dtype = DType::f32;
        Transform b2{Op::integral};
        const Transform c0[] = {b0, b1};
        const Transform c1[] = {b2};
        const std::span<const Transform> branches[] = {c0, c1};
        EnvGuard::set("cpu");
        const auto ref = cpu_eng.run_horizontal(v_f32, branches);
        EnvGuard::set(backend_name);
        const auto got = gpu_eng.run_horizontal(v_f32, branches);
        require(gpu_eng.explain().find(expected_explain) != std::string::npos,
                "horizontal group did not run on GPU");
        assert_close_f32(got[0].data(), ref[0].data(), n, 1e-4f, "horizontal branch 0 mismatch");
        assert_close_f64(got[1].data(), ref[1].data(), n, 1e-9, "horizontal branch 1 mismatch");
    }
}

void test_fallbacks_and_validation(bool test_vulkan, bool test_cuda) {
    ImageEngine eng;
    // Rank > 2 fallback on Vulkan (3D box_filter -> CPU fallback)
    if (test_vulkan) {
        EnvGuard::set("vulkan");
        const std::size_t dims3[3]{3, 5, 7};
        auto data3 = make_seq<float>(3 * 5 * 7, 505u);
        View v3 = View::from_shape(data3.data(), dims3, DType::f32);
        const Transform ops3[] = {{Op::box_filter, 1.0}};
        require(!vulkan_supports(v3, ops3), "Vulkan must decline rank > 2");
        const Image out = eng.run(v3, ops3);
        require(eng.explain().find("backend=cpu") != std::string::npos, "3D Vulkan fallback must run on CPU");
        EnvGuard::set("cpu");
        const Image ref = eng.run(v3, ops3);
        assert_close_f32(out.data(), ref.data(), 3 * 5 * 7, 1e-5f, "3D fallback result mismatch");
    }

    // Higher-order remap (order = 3) falls back cleanly to CPU on both Vulkan and CUDA
    {
        constexpr std::size_t h = 12, w = 14, n = h * w;
        auto data = make_seq<float>(n, 606u);
        std::vector<float> my(n), mx(n);
        for (std::size_t y = 0; y < h; ++y)
            for (std::size_t x = 0; x < w; ++x) {
                my[y * w + x] = static_cast<float>(y);
                mx[y * w + x] = static_cast<float>(x);
            }
        View v = View::from_shape(data.data(), std::array<std::size_t, 2>{h, w}, DType::f32);
        Transform t{Op::remap, 0.0, Border::nearest, 4.0, GaussianPrecision::precise,
                    BinaryOp::sub, my.data(), mx.data(), DType::f32, 3, 0.0};
        const Transform ops[] = {t};
        EnvGuard::set("cpu");
        const Image ref = eng.run(v, ops);
        if (test_vulkan) {
            EnvGuard::set("vulkan");
            require(!vulkan_supports(v, ops), "Vulkan must decline remap order=3");
            const Image got = eng.run(v, ops);
            require(eng.explain().find("backend=cpu") != std::string::npos, "remap order=3 must fall back to CPU");
            assert_close_f32(got.data(), ref.data(), n, 1e-5f, "remap order=3 fallback mismatch");
        }
        if (test_cuda) {
            EnvGuard::set("cuda");
            require(!gpu_supports(v, ops), "CUDA must decline remap order=3");
            const Image got_cuda = eng.run(v, ops);
            require(eng.explain().find("backend=cpu") != std::string::npos, "CUDA remap order=3 must fall back to CPU");
            assert_close_f32(got_cuda.data(), ref.data(), n, 1e-5f, "CUDA remap order=3 fallback mismatch");
        }
    }

    // NaN output declines without corrupting caller buffer, and falls back to CPU in ImageEngine
    {
        std::vector<float> src(16, 1.0f);
        src[4] = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> aux(16, 2.0f);
        View v = View::from_shape(src.data(), std::array<std::size_t, 2>{4, 4}, DType::f32);
        Transform t{Op::binary_pointwise};
        t.binary_op = BinaryOp::min;
        t.aux_a = aux.data();
        t.aux_dtype = DType::f32;
        const Transform ops[] = {t};
        std::vector<float> out(16, 99.0f);
        if (test_vulkan) {
            require(!vulkan_run(v, ops, out.data()), "vulkan_run must decline NaN in binary_pointwise min");
            for (float x : out) require(x == 99.0f, "vulkan_run touched output buffer on NaN");
            EnvGuard::set("vulkan");
            const Image got = eng.run(v, ops);
            require(eng.explain().find("cuda fallback") != std::string::npos, "expected NaN fallback in explain()");
            require(std::isnan(static_cast<const float*>(got.data())[4]), "CPU fallback must preserve NaN");
        }
        if (test_cuda) {
            EnvGuard::set("cuda");
            if (gpu_available()) {
                std::fill(out.begin(), out.end(), 99.0f);
                require(!gpu_run(v, ops, out.data()), "gpu_run must decline NaN in binary_pointwise min");
                for (float x : out) require(x == 99.0f, "gpu_run touched output buffer on NaN");
                const Image got = eng.run(v, ops);
                require(eng.explain().find("cuda fallback") != std::string::npos, "expected CUDA NaN fallback");
                require(std::isnan(static_cast<const float*>(got.data())[4]), "CUDA CPU fallback must preserve NaN");
            }
        }
    }

    // Invalid input exceptions
    {
        std::vector<float> src(16, 1.0f);
        View v = View::from_shape(src.data(), std::array<std::size_t, 2>{4, 4}, DType::f32);
        bool threw = false;
        try {
            (void)eng.run(v, std::array{Transform{Op::box_filter, -1.0}});
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        require(threw, "negative box_filter radius must throw");

        threw = false;
        try {
            Transform bad{Op::binary_pointwise};
            (void)eng.run(v, std::array{bad});
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        require(threw, "null binary_pointwise aux_a must throw");
    }
}

#if defined(SLIMCV_PIPELINE_CUDA) && SLIMCV_PIPELINE_CUDA
void test_auto_dispatch_threshold() {
    EnvGuard::set("auto");
    if (!gpu_available()) return;

    ImageEngine eng;
    // Below 262144 pixels: Cycle 4 op stays on CPU without CUDA cost probing
    {
        constexpr std::size_t h = 64, w = 256; // 16384 pixels (< 262144)
        auto data = make_seq<float>(h * w, 707u);
        View v = View::from_shape(data.data(), std::array<std::size_t, 2>{h, w}, DType::f32);
        const Transform ops[] = {{Op::box_filter, 3.0, Border::reflect}};
        (void)eng.run(v, ops);
        const std::string report = eng.explain();
        require(report.find("backend=cpu") != std::string::npos, "auto < 262144 must stay on CPU");
        require(report.find("cuda_payload_bytes=") == std::string::npos,
                "auto < 262144 Cycle 4 op must not trigger device_cost");
    }
    // >= 262144 pixels: Cycle 4 op is priced by CUDA cost model
    {
        constexpr std::size_t h = 512, w = 512; // 262144 pixels
        auto data = make_seq<float>(h * w, 808u);
        View v = View::from_shape(data.data(), std::array<std::size_t, 2>{h, w}, DType::f32);
        const Transform ops[] = {{Op::iir_gaussian, 2.5}};
        (void)eng.run(v, ops);
        const std::string report = eng.explain();
        require(report.find("cuda_payload_bytes=") != std::string::npos,
                "auto >= 262144 Cycle 4 op must price device_cost");
    }
}
#endif

} // namespace

int main() {
    std::cout << std::unitbuf;
    EnvGuard guard;
    try {
        const bool test_vulkan = guard.saved != "cuda" && vulkan_available();
        if (test_vulkan) {
            std::cout << "Testing Vulkan GPU dispatch on: " << vulkan_name() << '\n';
            verify_masks_for_backend("vulkan", "backend=vulkan", guard.saved == "vulkan");
            verify_all_six_ops_for_backend("vulkan", "backend=vulkan");
            std::cout << "  [PASS] Vulkan dispatch and CPU parity\n";
        } else if (guard.saved != "cuda") {
            require(guard.saved != "vulkan", "SLIMCV_PIPELINE_BACKEND=vulkan requires a Vulkan compute device");
            std::cout << "Vulkan compute device not available; skipping Vulkan dispatch assertions.\n";
        }

#if defined(SLIMCV_PIPELINE_CUDA) && SLIMCV_PIPELINE_CUDA
        const bool test_cuda = guard.saved != "vulkan";
        if (test_cuda) {
            EnvGuard::set("cuda");
            if (gpu_available()) {
                std::cout << "Testing CUDA GPU dispatch on: " << gpu_name() << '\n';
                verify_masks_for_backend("cuda", "backend=cuda", false);
                verify_all_six_ops_for_backend("cuda", "backend=cuda");
                test_auto_dispatch_threshold();
                std::cout << "  [PASS] CUDA dispatch, CPU parity and auto cost threshold\n";
            } else {
                require(guard.saved != "cuda", "SLIMCV_PIPELINE_BACKEND=cuda requires a working CUDA device");
                std::cout << "CUDA device not available; skipping CUDA dispatch assertions.\n";
            }
        }
#else
        constexpr bool test_cuda = false;
        require(guard.saved != "cuda", "SLIMCV_PIPELINE_BACKEND=cuda requires a CUDA build");
        if (guard.saved != "vulkan")
            std::cout << "CUDA disabled at build time; skipping CUDA dispatch assertions.\n";
#endif

        test_fallbacks_and_validation(test_vulkan, test_cuda);
        std::cout << "  [PASS] Fallbacks and invalid-input validation\n";
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
    std::cout << "All GPU dispatch native tests passed.\n";
    return 0;
}
