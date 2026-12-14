// Link with the Release C++20 SDK. See wasm/scripts/portable.mjs for the same workload.
// For correctness under emulation, compile with SLIMCV_VECTOR_ONLY and the target's
// SLIMCV_PIPELINE_NEON or SLIMCV_PIPELINE_AVX512, linking only the dispatcher and ISA TU.
#include "slimcv/pipeline_vector.hpp"
#include <array>
#include <cstdint>
#include <cstdio>
#include <span>
#include <string_view>

#ifndef SLIMCV_VECTOR_ONLY
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>
#endif

namespace {
using namespace slimcv::pipeline;
constexpr Transform contrast[] = {{Op::scale, 1.5}, {Op::add, -0.25}, {Op::clamp},
                                  {Op::invert}, {Op::greater, 0.6875}};

void fill_input(std::span<float> input) {
    std::uint32_t state = 81;
    for (float& x : input) {
        state = 1664525u * state + 1013904223u;
        x = (state >> 16) / 65536.f;
    }
    input[0] = 0.375f; // Exact tie: strict greater must return false.
}

// The inverted, clipped affine score exceeds 0.6875 exactly when x < 3/8.
int check_mask(std::span<const float> input, std::span<const std::uint8_t> output) {
    int sum = 0;
    for (std::size_t i = 0; i < input.size(); ++i) {
        if (output[i] != (input[i] < 0.375f)) {
            std::fprintf(stderr, "contrast_mask mismatch at %zu: got %u for %g\n",
                         i, unsigned(output[i]), input[i]);
            return -1;
        }
        sum += output[i];
    }
    return sum;
}

#ifndef SLIMCV_VECTOR_ONLY
constexpr Transform gaussian[] = {{Op::gaussian, 1, slimcv::Border::nearest, 4}};
constexpr int warmups = 17, samples = 101;

// Direct 2-D convolution in double, independent of the SDK's separable passes.
double gaussian_reference(std::span<const float> input, int side, int y, int x) {
    static const auto kernel = [] {
        std::array<double, 81> weights{};
        double sum = 0;
        int i = 0;
        for (int dy = -4; dy <= 4; ++dy)
            for (int dx = -4; dx <= 4; ++dx)
                sum += (weights[i++] = std::exp(-0.5 * (dy*dy + dx*dx)));
        for (auto& w : weights) w /= sum;
        return weights;
    }();
    double result = 0;
    int i = 0;
    for (int dy = -4; dy <= 4; ++dy) {
        const int row = std::clamp(y + dy, 0, side - 1) * side;
        for (int dx = -4; dx <= 4; ++dx)
            result += kernel[i++] * input[row + std::clamp(x + dx, 0, side - 1)];
    }
    return result;
}

template<class T>
void measure(const char* name, int side, std::span<const float> input, std::span<const Transform> ops,
             std::string_view expected_simd = {}) {
    using Clock = std::chrono::steady_clock;
    ImageEngine engine;
    const auto n = static_cast<std::size_t>(side);
    const View view{input.data(), n, n, 1, DType::f32};
    std::vector<T> output(input.size());
    const auto run = [&] { engine.run_into(view, ops, output.data()); };
    for (int i = 0; i < warmups; ++i) run();
    std::array<double, samples> us;
    for (auto& t : us) {
        const auto start = Clock::now();
        run();
        t = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    }
    std::sort(us.begin(), us.end());
    const auto report = engine.explain();
    constexpr std::string_view prefix = " workers=1 simd=";
    const auto start = report.find(prefix);
    const auto end = report.find(" backend=cpu ");
    if (start == std::string::npos || end == std::string::npos)
        throw std::runtime_error("expected one CPU worker: " + report);
    const auto simd = report.substr(start + prefix.size(), end - start - prefix.size());
    if (!expected_simd.empty() && simd != expected_simd)
        throw std::runtime_error(std::string(name) + " expected simd=" + std::string(expected_simd) + ": " + report);

    double sum = 0, max_error = 0;
    if constexpr (std::is_same_v<T, std::uint8_t>) {
        sum = check_mask(input, output);
        if (sum < 0) throw std::runtime_error("invalid contrast mask");
    } else {
        for (int i = 0; i < side * side; ++i) {
            const double expected = gaussian_reference(input, side, i / side, i % side);
            const double error = std::abs(output[i] - expected);
            if (!(error <= 1e-6))
                throw std::runtime_error("gaussian mismatch at " + std::to_string(i));
            max_error = std::max(max_error, error);
            sum += output[i];
        }
    }
#ifdef _WIN32
    constexpr auto platform = "win32";
#elif defined(__linux__)
    constexpr auto platform = "linux";
#else
    constexpr auto platform = "other";
#endif
    std::printf("{\"sdk\":\"cpp\",\"platform\":\"%s\",\"case\":\"%s\",\"side\":%d,\"backend\":\"cpu\","
                "\"simd\":\"%s\",\"workers\":1,\"warmups\":%d,\"samples\":%d,\"median_us\":%.3f,"
                "\"p95_us\":%.3f,\"checksum_sum\":%.17g,\"max_abs_error\":%.9g}\n",
                platform, name, side, simd.c_str(), warmups, samples, us[samples/2],
                us[(95*samples - 1)/100], sum, max_error);
}
#endif
} // namespace

#ifdef SLIMCV_VECTOR_ONLY
int main() {
#if defined(SLIMCV_PIPELINE_AVX512)
    constexpr std::string_view expected = "avx512";
#elif defined(SLIMCV_PIPELINE_NEON)
    constexpr std::string_view expected = "neon";
#else
#error Select SLIMCV_PIPELINE_NEON or SLIMCV_PIPELINE_AVX512 for the dispatcher and probe
#endif
    constexpr int side = 256;
    static std::array<float, side * side> input;
    static std::array<std::uint8_t, side * side> output;
    fill_input(input);
    const auto* actual = backend::vector_backend();
    if (expected != actual || !backend::vector_pointwise(
            {input.data(), side, side, 1, DType::f32}, contrast, output.data())) {
        std::fprintf(stderr, "vector_pointwise failed: expected %s, selected %s\n", expected.data(), actual);
        return 1;
    }
    const int sum = check_mask(input, output);
    if (sum < 0) return 1;
    std::printf("{\"sdk\":\"cpp\",\"mode\":\"correctness_only\",\"case\":\"contrast_mask\","
                "\"side\":%d,\"simd\":\"%s\",\"checksum_sum\":%d,\"max_abs_error\":0}\n", side, actual, sum);
}
#else
int main(int argc, char** argv) try {
    if (argc > 2 || (argc == 2 && !argv[1][0]))
        throw std::runtime_error("usage: benchmark_pipeline_portable [expected_contrast_simd]");
    const std::string_view expected = argc == 2 ? argv[1] : "";
#ifdef _WIN32
    const int status = _putenv_s("SLIMCV_PIPELINE_BACKEND", "cpu");
#else
    const int status = setenv("SLIMCV_PIPELINE_BACKEND", "cpu", 1);
#endif
    if (status != 0) throw std::runtime_error("cannot set CPU backend");
    slimcv::set_num_threads(1);
    for (int side : {256, 512}) {
        std::vector<float> input(side * side);
        fill_input(input);
        // Gaussian uses the SDK's independent dispatch, not the pointwise ISA.
        measure<std::uint8_t>("contrast_mask", side, input, contrast, expected);
        measure<float>("gaussian", side, input, gaussian);
    }
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
#endif
