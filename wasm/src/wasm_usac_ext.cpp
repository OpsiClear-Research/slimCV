#include "wasm_ndarray.hpp"
#include "slimcv/usac.hpp"

#include <emscripten/bind.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace slimcv::wasm::usac {

namespace {

std::string to_lower_ascii(std::string s) {
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

slimcv::UsacScore parse_method(const std::string& method) {
    const std::string key = to_lower_ascii(method);
    if (key == "magsac++" || key == "magsac_pp" || key == "magsac") {
        return slimcv::UsacScore::magsac_pp;
    }
    if (key == "msac") {
        return slimcv::UsacScore::msac;
    }
    if (key == "ransac") {
        return slimcv::UsacScore::ransac;
    }
    throw std::invalid_argument("Unsupported USAC method: " + method);
}

slimcv::UsacSampler parse_sampler(const std::string& sampler) {
    const std::string key = to_lower_ascii(sampler);
    if (key == "prosac") {
        return slimcv::UsacSampler::prosac;
    }
    if (key == "uniform") {
        return slimcv::UsacSampler::uniform;
    }
    if (key == "napsac") {
        return slimcv::UsacSampler::napsac;
    }
    throw std::invalid_argument("Unsupported USAC sampler: " + sampler);
}

slimcv::UsacOptions make_options(double threshold, double confidence, double max_iterations,
                                 const std::string& method, const std::string& sampler,
                                 double seed) {
    if (!std::isfinite(threshold) || threshold <= 0.0) {
        throw std::invalid_argument("threshold must be a finite positive number");
    }
    if (!std::isfinite(confidence) || confidence <= 0.0 || confidence >= 1.0) {
        throw std::invalid_argument("confidence must be strictly between 0 and 1");
    }
    if (!std::isfinite(max_iterations) || max_iterations < 1.0) {
        throw std::invalid_argument("max_iterations must be at least 1");
    }
    if (!std::isfinite(seed) || seed < 0.0) {
        throw std::invalid_argument("seed must be a finite non-negative number");
    }
    slimcv::UsacOptions opt;
    opt.threshold = threshold;
    opt.confidence = confidence;
    opt.max_iterations = static_cast<std::size_t>(max_iterations);
    opt.score = parse_method(method);
    opt.sampler = parse_sampler(sampler);
    opt.seed = static_cast<std::uint64_t>(seed);
    return opt;
}

struct UsacWasmResult {
    bool ok = false;
    WasmArray model;
    WasmArray inliers;
};

UsacWasmResult pack_result(const slimcv::UsacResult& res, std::size_t n,
                           const std::vector<std::size_t>& model_shape,
                           std::size_t expected_model_size) {
    UsacWasmResult out;
    out.ok = res.success && res.model.size() == expected_model_size;
    out.model = WasmArray::create<double>(model_shape);
    double* m_ptr = out.model.mut_ptr<double>();
    if (out.ok) {
        std::copy(res.model.begin(), res.model.end(), m_ptr);
    } else {
        std::fill_n(m_ptr, expected_model_size, std::numeric_limits<double>::quiet_NaN());
    }

    out.inliers = WasmArray(WasmDType::Bool, {n});
    auto* mask_ptr = out.inliers.mut_ptr<std::uint8_t>();
    if (out.ok && res.inliers.size() == n) {
        for (std::size_t i = 0; i < n; ++i) {
            mask_ptr[i] = res.inliers[i] ? 1 : 0;
        }
    } else {
        std::fill_n(mask_ptr, n, std::uint8_t{0});
    }
    return out;
}

template <typename EstimatorFn>
UsacWasmResult run_pairwise_2d(
    std::uintptr_t src_ptr, int src_dt, const std::vector<double>& src_sh,
    std::uintptr_t dst_ptr, int dst_dt, const std::vector<double>& dst_sh,
    double threshold, double confidence, double max_iterations,
    const std::string& method, const std::string& sampler, double seed,
    EstimatorFn fn) {
    const auto opt = make_options(threshold, confidence, max_iterations, method, sampler, seed);
    const auto src_view = WasmInputView::from_wasm_heap(src_ptr, src_dt, src_sh);
    const auto dst_view = WasmInputView::from_wasm_heap(dst_ptr, dst_dt, dst_sh);
    if (src_view.shape.size() != 2 || src_view.shape[1] != 2 ||
        dst_view.shape.size() != 2 || dst_view.shape[1] != 2 ||
        src_view.shape[0] != dst_view.shape[0] ||
        src_view.n != dst_view.n) {
        throw std::invalid_argument("Expected matching (N, 2) coordinate arrays");
    }
    const std::size_t n = src_view.shape[0];
    const auto src_f64 = view_as_const<double>(src_view);
    const auto dst_f64 = view_as_const<double>(dst_view);
    const auto res = fn(src_f64.data(), dst_f64.data(), n, opt);
    return pack_result(res, n, {3, 3}, 9);
}

UsacWasmResult measure_usac_homography(
    std::uintptr_t src_ptr, int src_dt, const std::vector<double>& src_sh,
    std::uintptr_t dst_ptr, int dst_dt, const std::vector<double>& dst_sh,
    double threshold, double confidence, double max_iterations,
    const std::string& method, const std::string& sampler, double seed) {
    return run_pairwise_2d(src_ptr, src_dt, src_sh, dst_ptr, dst_dt, dst_sh,
                           threshold, confidence, max_iterations, method, sampler, seed,
                           &slimcv::usac_homography);
}

UsacWasmResult measure_usac_fundamental(
    std::uintptr_t src_ptr, int src_dt, const std::vector<double>& src_sh,
    std::uintptr_t dst_ptr, int dst_dt, const std::vector<double>& dst_sh,
    double threshold, double confidence, double max_iterations,
    const std::string& method, const std::string& sampler, double seed) {
    return run_pairwise_2d(src_ptr, src_dt, src_sh, dst_ptr, dst_dt, dst_sh,
                           threshold, confidence, max_iterations, method, sampler, seed,
                           &slimcv::usac_fundamental);
}

UsacWasmResult measure_usac_essential(
    std::uintptr_t pts1_ptr, int pts1_dt, const std::vector<double>& pts1_sh,
    std::uintptr_t pts2_ptr, int pts2_dt, const std::vector<double>& pts2_sh,
    double threshold, double confidence, double max_iterations,
    const std::string& method, const std::string& sampler, double seed) {
    return run_pairwise_2d(pts1_ptr, pts1_dt, pts1_sh, pts2_ptr, pts2_dt, pts2_sh,
                           threshold, confidence, max_iterations, method, sampler, seed,
                           &slimcv::usac_essential);
}

UsacWasmResult measure_usac_affine(
    std::uintptr_t src_ptr, int src_dt, const std::vector<double>& src_sh,
    std::uintptr_t dst_ptr, int dst_dt, const std::vector<double>& dst_sh,
    double threshold, double confidence, double max_iterations,
    const std::string& method, const std::string& sampler, double seed) {
    return run_pairwise_2d(src_ptr, src_dt, src_sh, dst_ptr, dst_dt, dst_sh,
                           threshold, confidence, max_iterations, method, sampler, seed,
                           &slimcv::usac_affine2d);
}

UsacWasmResult measure_usac_plane(
    std::uintptr_t pts_ptr, int pts_dt, const std::vector<double>& pts_sh,
    double threshold, double confidence, double max_iterations,
    const std::string& method, const std::string& sampler, double seed) {
    const auto opt = make_options(threshold, confidence, max_iterations, method, sampler, seed);
    const auto pts_view = WasmInputView::from_wasm_heap(pts_ptr, pts_dt, pts_sh);
    if (pts_view.shape.size() != 2 || pts_view.shape[1] != 3 || pts_view.n != pts_view.shape[0] * 3) {
        throw std::invalid_argument("Expected (N, 3) coordinate array");
    }
    const std::size_t n = pts_view.shape[0];
    const auto pts_f64 = view_as_const<double>(pts_view);
    const auto res = slimcv::usac_plane3d(pts_f64.data(), n, opt);
    return pack_result(res, n, {4}, 4);
}

UsacWasmResult measure_usac_line(
    std::uintptr_t pts_ptr, int pts_dt, const std::vector<double>& pts_sh,
    double threshold, double confidence, double max_iterations,
    const std::string& method, const std::string& sampler, double seed) {
    const auto opt = make_options(threshold, confidence, max_iterations, method, sampler, seed);
    const auto pts_view = WasmInputView::from_wasm_heap(pts_ptr, pts_dt, pts_sh);
    if (pts_view.shape.size() != 2 || pts_view.shape[1] != 2 || pts_view.n != pts_view.shape[0] * 2) {
        throw std::invalid_argument("Expected (N, 2) coordinate array");
    }
    const std::size_t n = pts_view.shape[0];
    const auto pts_f64 = view_as_const<double>(pts_view);
    const auto res = slimcv::usac_line2d(pts_f64.data(), n, opt);
    return pack_result(res, n, {3}, 3);
}

}  // namespace

}  // namespace slimcv::wasm::usac

EMSCRIPTEN_BINDINGS(slimcv_usac_ext) {
    using namespace emscripten;
    using namespace slimcv::wasm::usac;

    value_object<UsacWasmResult>("measure_UsacResult")
        .field("ok", &UsacWasmResult::ok)
        .field("model", &UsacWasmResult::model)
        .field("inliers", &UsacWasmResult::inliers);

    function("measure_usac_homography", &measure_usac_homography);
    function("measure_usac_fundamental", &measure_usac_fundamental);
    function("measure_usac_essential", &measure_usac_essential);
    function("measure_usac_affine", &measure_usac_affine);
    function("measure_usac_plane", &measure_usac_plane);
    function("measure_usac_line", &measure_usac_line);
}
