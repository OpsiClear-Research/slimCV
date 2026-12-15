#include "wasm_ndarray.hpp"
#include "slimcv/agast.hpp"
#include "slimcv/akaze.hpp"

#include <emscripten/bind.h>

#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace slimcv::wasm::features_modern {

struct FeatureModernKeypointsResult {
    WasmArray keypoints;
    WasmArray responses;
};

struct FeatureAkazeResult {
    WasmArray keypoints;
    WasmArray scales;
    WasmArray angles;
    WasmArray responses;
    WasmArray descriptors;
};

namespace {

std::string to_lower_ascii(std::string s) {
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

slimcv::AgastType parse_agast_type(const std::string& type_name) {
    const std::string key = to_lower_ascii(type_name);
    if (key == "agast_5_8") return slimcv::AgastType::agast_5_8;
    if (key == "agast_7_12d") return slimcv::AgastType::agast_7_12d;
    if (key == "agast_7_12s") return slimcv::AgastType::agast_7_12s;
    if (key == "oast_9_16") return slimcv::AgastType::oast_9_16;
    throw std::invalid_argument("Unsupported AGAST type: " + type_name);
}

slimcv::AkazeDiffusivity parse_akaze_diffusivity(const std::string& diff_name) {
    const std::string key = to_lower_ascii(diff_name);
    if (key == "pm_g1") return slimcv::AkazeDiffusivity::pm_g1;
    if (key == "pm_g2") return slimcv::AkazeDiffusivity::pm_g2;
    if (key == "weickert") return slimcv::AkazeDiffusivity::weickert;
    if (key == "charbonnier") return slimcv::AkazeDiffusivity::charbonnier;
    throw std::invalid_argument("Unsupported AKAZE diffusivity: " + diff_name);
}

void ensure_2d_real(const WasmInputView& iv, const char* fn_name) {
    if (iv.shape.size() != 2) {
        throw std::invalid_argument(std::string(fn_name) + " expects a 2D grayscale image");
    }
    if (iv.shape[0] == 0 || iv.shape[1] == 0) {
        throw std::invalid_argument(std::string(fn_name) + " image cannot be empty");
    }
    if (iv.dtype == WasmDType::Complex64 || iv.dtype == WasmDType::Complex128) {
        throw std::invalid_argument(std::string(fn_name) + " requires a real numeric dtype");
    }
}

FeatureModernKeypointsResult pack_keypoints(const slimcv::CornerKeypointsResult& res) {
    FeatureModernKeypointsResult out;
    out.keypoints = WasmArray::create<double>({res.count, 2});
    out.responses = WasmArray::create<double>({res.count});
    if (res.count > 0) {
        std::memcpy(out.keypoints.mut_ptr<double>(), res.keypoints.data(),
                    res.keypoints.size() * sizeof(double));
        std::memcpy(out.responses.mut_ptr<double>(), res.responses.data(),
                    res.responses.size() * sizeof(double));
    }
    return out;
}

template <typename Fn>
slimcv::CornerKeypointsResult dispatch_corner_wasm(const WasmInputView& iv, Fn&& fn) {
    const std::size_t rows = iv.shape[0];
    const std::size_t cols = iv.shape[1];
    if (iv.dtype == WasmDType::UInt8) {
        return fn(iv.as_typed<std::uint8_t>(), rows, cols, slimcv::PixelType::uint8);
    }
    if (iv.dtype == WasmDType::Float32) {
        return fn(iv.as_typed<float>(), rows, cols, slimcv::PixelType::float32);
    }
    if (iv.dtype == WasmDType::Float64) {
        return fn(iv.as_typed<double>(), rows, cols, slimcv::PixelType::float64);
    }
    auto f64 = view_as_const<double>(iv);
    return fn(f64.data(), rows, cols, slimcv::PixelType::float64);
}

FeatureModernKeypointsResult feature_fast_detect(
    std::uintptr_t img_ptr, int img_dtype, const std::vector<double>& img_shape,
    double threshold, bool nonmax_suppression, int n) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dtype, img_shape);
    ensure_2d_real(iv, "fast_detect");
    return pack_keypoints(dispatch_corner_wasm(
        iv, [&](const void* ptr, std::size_t r, std::size_t c, slimcv::PixelType pt) {
            return slimcv::fast_detect(ptr, r, c, pt, threshold, nonmax_suppression, n);
        }));
}

FeatureModernKeypointsResult feature_agast_detect(
    std::uintptr_t img_ptr, int img_dtype, const std::vector<double>& img_shape,
    double threshold, bool nonmax_suppression, const std::string& type) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dtype, img_shape);
    ensure_2d_real(iv, "agast_detect");
    const auto kind = parse_agast_type(type);
    return pack_keypoints(dispatch_corner_wasm(
        iv, [&](const void* ptr, std::size_t r, std::size_t c, slimcv::PixelType pt) {
            return slimcv::agast_detect(ptr, r, c, pt, threshold, nonmax_suppression, kind);
        }));
}

FeatureAkazeResult feature_akaze_detect_and_compute(
    std::uintptr_t img_ptr, int img_dtype, const std::vector<double>& img_shape,
    double threshold, int n_octaves, int n_sublevels, const std::string& diffusivity,
    int descriptor_size, int descriptor_channels) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dtype, img_shape);
    ensure_2d_real(iv, "akaze_detect_and_compute");

    slimcv::AkazeOptions opts;
    opts.threshold = threshold;
    opts.n_octaves = n_octaves;
    opts.n_sublevels = n_sublevels;
    opts.diffusivity = parse_akaze_diffusivity(diffusivity);
    opts.descriptor_size = descriptor_size;
    opts.descriptor_channels = descriptor_channels;

    const slimcv::AkazeResult res = slimcv::akaze_detect_and_compute(
        iv.ptr, iv.shape[0], iv.shape[1], to_pixel_type(iv.dtype), opts);

    FeatureAkazeResult out;
    out.keypoints = WasmArray::create<double>({res.count, 2});
    out.scales = WasmArray::create<double>({res.count});
    out.angles = WasmArray::create<double>({res.count});
    out.responses = WasmArray::create<double>({res.count});
    out.descriptors = WasmArray::create<std::uint8_t>({res.count, res.descriptor_bytes});

    if (res.count > 0) {
        std::memcpy(out.keypoints.mut_ptr<double>(), res.keypoints.data(),
                    res.keypoints.size() * sizeof(double));
        std::memcpy(out.scales.mut_ptr<double>(), res.scales.data(),
                    res.scales.size() * sizeof(double));
        std::memcpy(out.angles.mut_ptr<double>(), res.angles.data(),
                    res.angles.size() * sizeof(double));
        std::memcpy(out.responses.mut_ptr<double>(), res.responses.data(),
                    res.responses.size() * sizeof(double));
        if (res.descriptor_bytes > 0) {
            std::memcpy(out.descriptors.mut_ptr<std::uint8_t>(), res.descriptors.data(),
                        res.descriptors.size() * sizeof(std::uint8_t));
        }
    }
    return out;
}

}  // namespace

}  // namespace slimcv::wasm::features_modern

EMSCRIPTEN_BINDINGS(slimcv_features_modern) {
    using namespace emscripten;
    using namespace slimcv::wasm::features_modern;

    value_object<FeatureModernKeypointsResult>("feature_ModernKeypointsResult")
        .field("keypoints", &FeatureModernKeypointsResult::keypoints)
        .field("responses", &FeatureModernKeypointsResult::responses);

    value_object<FeatureAkazeResult>("feature_AkazeResult")
        .field("keypoints", &FeatureAkazeResult::keypoints)
        .field("scales", &FeatureAkazeResult::scales)
        .field("angles", &FeatureAkazeResult::angles)
        .field("responses", &FeatureAkazeResult::responses)
        .field("descriptors", &FeatureAkazeResult::descriptors);

    function("feature_fast_detect", &feature_fast_detect);
    function("feature_agast_detect", &feature_agast_detect);
    function("feature_akaze_detect_and_compute", &feature_akaze_detect_and_compute);
}
