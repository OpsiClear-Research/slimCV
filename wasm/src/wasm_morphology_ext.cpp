#include "wasm_ndarray.hpp"
#include "slimcv/distance_transform.hpp"

#include <emscripten/bind.h>

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace slimcv::wasm::morphology_ext {

namespace {

std::vector<std::uint8_t> to_mask_bytes(const WasmInputView& view) {
    std::vector<std::uint8_t> mask(view.n);
    if (view.n == 0) {
        return mask;
    }
    if (view.dtype == WasmDType::Bool || view.dtype == WasmDType::UInt8) {
        const auto* p = view.as_typed<std::uint8_t>();
        for (std::size_t i = 0; i < view.n; ++i) {
            mask[i] = p[i] != 0 ? 1 : 0;
        }
        return mask;
    }
    if (view.dtype == WasmDType::Float32) {
        const auto* p = view.as_typed<float>();
        for (std::size_t i = 0; i < view.n; ++i) {
            mask[i] = p[i] != 0.0f ? 1 : 0;
        }
        return mask;
    }
    auto vals = view_as_const<double>(view);
    for (std::size_t i = 0; i < view.n; ++i) {
        mask[i] = vals[i] != 0.0 ? 1 : 0;
    }
    return mask;
}

slimcv::CdtMetric parse_metric(const std::string& metric_in) {
    std::string lower;
    lower.reserve(metric_in.size());
    for (unsigned char c : metric_in) {
        lower.push_back(static_cast<char>(std::tolower(c)));
    }
    if (lower == "cityblock" || lower == "taxicab") {
        return slimcv::CdtMetric::cityblock;
    }
    if (lower == "chessboard") {
        return slimcv::CdtMetric::chessboard;
    }
    throw std::invalid_argument("metric must be 'cityblock', 'taxicab', or 'chessboard'");
}

} // namespace

std::vector<WasmArray> distance_transform_edt(
    std::uintptr_t img_ptr,
    int img_dt,
    const std::vector<double>& img_shape_js,
    const std::vector<double>& sampling,
    bool return_distances,
    bool return_indices) {
    if (!return_distances && !return_indices) {
        throw std::invalid_argument("at least one of return_distances/return_indices must be true");
    }
    const auto view = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_shape_js);
    if (view.shape.empty()) {
        throw std::invalid_argument("distance_transform_edt requires rank >= 1");
    }
    const auto mask = to_mask_bytes(view);

    std::vector<std::size_t> idx_shape;
    idx_shape.reserve(view.shape.size() + 1);
    idx_shape.push_back(view.shape.size());
    idx_shape.insert(idx_shape.end(), view.shape.begin(), view.shape.end());

    WasmArray dist_arr, idx_arr;
    double* dist_ptr = nullptr;
    std::int64_t* idx_ptr = nullptr;
    if (return_distances) {
        dist_arr = WasmArray::create<double>(view.shape);
        dist_ptr = dist_arr.mut_ptr<double>();
    }
    if (return_indices) {
        idx_arr = WasmArray::create<std::int64_t>(idx_shape);
        idx_ptr = idx_arr.mut_ptr<std::int64_t>();
    }

    slimcv::distance_transform_edt_into(mask.data(), view.shape, sampling, dist_ptr, idx_ptr);

    std::vector<WasmArray> out;
    if (return_distances) out.push_back(std::move(dist_arr));
    if (return_indices) out.push_back(std::move(idx_arr));
    return out;
}

std::vector<WasmArray> distance_transform_cdt(
    std::uintptr_t img_ptr,
    int img_dt,
    const std::vector<double>& img_shape_js,
    const std::string& metric_str,
    bool return_distances,
    bool return_indices) {
    if (!return_distances && !return_indices) {
        throw std::invalid_argument("at least one of return_distances/return_indices must be true");
    }
    const auto metric = parse_metric(metric_str);
    const auto view = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_shape_js);
    if (view.shape.empty()) {
        throw std::invalid_argument("distance_transform_cdt requires rank >= 1");
    }
    const auto mask = to_mask_bytes(view);

    std::vector<std::size_t> idx_shape;
    idx_shape.reserve(view.shape.size() + 1);
    idx_shape.push_back(view.shape.size());
    idx_shape.insert(idx_shape.end(), view.shape.begin(), view.shape.end());

    std::uint64_t sum_extents = 1;
    for (std::size_t s : view.shape) {
        sum_extents += static_cast<std::uint64_t>(s);
    }
    const bool use_i64 = sum_extents > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max());

    WasmArray dist_arr, idx_arr;
    std::int64_t* idx_ptr = nullptr;
    if (return_indices) {
        idx_arr = WasmArray::create<std::int64_t>(idx_shape);
        idx_ptr = idx_arr.mut_ptr<std::int64_t>();
    }
    if (return_distances) {
        if (use_i64) {
            dist_arr = WasmArray::create<std::int64_t>(view.shape);
            slimcv::distance_transform_cdt_into(
                mask.data(), view.shape, metric, dist_arr.mut_ptr<std::int64_t>(), idx_ptr);
        } else {
            dist_arr = WasmArray::create<std::int32_t>(view.shape);
            slimcv::distance_transform_cdt_into(
                mask.data(), view.shape, metric, dist_arr.mut_ptr<std::int32_t>(), idx_ptr);
        }
    } else {
        slimcv::distance_transform_cdt_into(
            mask.data(), view.shape, metric, static_cast<std::int32_t*>(nullptr), idx_ptr);
    }

    std::vector<WasmArray> out;
    if (return_distances) out.push_back(std::move(dist_arr));
    if (return_indices) out.push_back(std::move(idx_arr));
    return out;
}

WasmArray signed_distance_transform(
    std::uintptr_t img_ptr,
    int img_dt,
    const std::vector<double>& img_shape_js,
    const std::vector<double>& sampling) {
    const auto view = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_shape_js);
    if (view.shape.empty()) {
        throw std::invalid_argument("signed_distance_transform requires rank >= 1");
    }
    const auto mask = to_mask_bytes(view);
    WasmArray out = WasmArray::create<double>(view.shape);
    slimcv::signed_distance_transform_into(mask.data(), view.shape, sampling, out.mut_ptr<double>());
    return out;
}

WasmArray parabolic_morphology(
    std::uintptr_t img_ptr,
    int img_dt,
    const std::vector<double>& img_shape_js,
    double scale,
    const std::vector<double>& sampling,
    bool lower_envelope) {
    const auto view = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_shape_js);
    if (view.dtype == WasmDType::Complex64 || view.dtype == WasmDType::Complex128) {
        throw std::invalid_argument("complex valued input is not supported");
    }
    if (view.shape.empty()) {
        throw std::invalid_argument("parabolic morphology requires rank >= 1");
    }
    if (view.dtype == WasmDType::Float32) {
        WasmArray out = WasmArray::create<float>(view.shape);
        slimcv::parabolic_envelope_nd_into(
            view.as_typed<float>(), out.mut_ptr<float>(),
            view.shape, sampling, lower_envelope, scale);
        return out;
    }
    auto src = view_as_const<double>(view);
    WasmArray out = WasmArray::create<double>(view.shape);
    slimcv::parabolic_envelope_nd_into(
        src.data(), out.mut_ptr<double>(),
        view.shape, sampling, lower_envelope, scale);
    return out;
}

WasmArray parabolic_erosion(
    std::uintptr_t img_ptr,
    int img_dt,
    const std::vector<double>& img_shape_js,
    double scale,
    const std::vector<double>& sampling) {
    return parabolic_morphology(img_ptr, img_dt, img_shape_js, scale, sampling, true);
}

WasmArray parabolic_dilation(
    std::uintptr_t img_ptr,
    int img_dt,
    const std::vector<double>& img_shape_js,
    double scale,
    const std::vector<double>& sampling) {
    return parabolic_morphology(img_ptr, img_dt, img_shape_js, scale, sampling, false);
}

} // namespace slimcv::wasm::morphology_ext

EMSCRIPTEN_BINDINGS(slimcv_morphology_ext) {
    using namespace emscripten;
    using namespace slimcv::wasm::morphology_ext;

    function("morphology_distance_transform_edt", &distance_transform_edt);
    function("morphology_distance_transform_cdt", &distance_transform_cdt);
    function("morphology_signed_distance_transform", &signed_distance_transform);
    function("morphology_parabolic_erosion", &parabolic_erosion);
    function("morphology_parabolic_dilation", &parabolic_dilation);
}
