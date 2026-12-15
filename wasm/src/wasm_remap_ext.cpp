#include "wasm_ndarray.hpp"
#include "slimcv/remap.hpp"

#include <emscripten/bind.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace slimcv::wasm::remap_ext {

namespace {

slimcv::GaussianBorder parse_remap_border(const std::string& mode) {
    if (mode == "constant") return slimcv::GaussianBorder::constant;
    if (mode == "nearest" || mode == "edge") return slimcv::GaussianBorder::nearest;
    if (mode == "reflect" || mode == "grid-mirror") return slimcv::GaussianBorder::reflect;
    if (mode == "mirror") return slimcv::GaussianBorder::mirror;
    if (mode == "wrap") return slimcv::GaussianBorder::wrap;
    throw std::invalid_argument("Unsupported remap boundary mode: " + mode);
}

slimcv::RemapOrder parse_remap_order(int order, bool allow_lanczos) {
    if (order < 0 || order > (allow_lanczos ? 6 : 5)) {
        throw std::invalid_argument(allow_lanczos
            ? "Remap order must be in 0..6"
            : "Spline order must be in 0..5");
    }
    return static_cast<slimcv::RemapOrder>(order);
}

} // namespace

WasmArray transform_map_coordinates(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    std::uintptr_t coords_ptr, int coords_dt, const std::vector<double>& coords_sh,
    int order, const std::string& mode, double cval, bool prefilter) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    auto cv = WasmInputView::from_wasm_heap(coords_ptr, coords_dt, coords_sh);

    if (iv.shape.empty() || cv.shape.size() < 2) {
        throw std::invalid_argument("map_coordinates requires input and output rank > 0");
    }
    if (cv.shape[0] != iv.shape.size()) {
        throw std::invalid_argument("coordinates first dimension must match input rank");
    }

    const auto remap_order = parse_remap_order(order, false);
    const auto border = parse_remap_border(mode);
    std::vector<std::size_t> out_shape(cv.shape.begin() + 1, cv.shape.end());

    WasmArray out(iv.dtype, out_shape);
    if (cv.n == 0 || out.numel() == 0) {
        return out;
    }
    if (iv.n == 0) {
        throw std::invalid_argument("map_coordinates requires nonempty input for nonempty coordinates");
    }

    auto coords_f64 = view_as_const<double>(cv);
    slimcv::RemapOptions opts;
    opts.order = remap_order;
    opts.border = border;
    opts.cval = cval;
    opts.prefilter = prefilter;

    const bool ok = slimcv::remap_into(
        iv.ptr, coords_f64.data(), out.bytes.data(),
        to_pixel_type(iv.dtype), to_pixel_type(iv.dtype),
        iv.shape, out_shape, opts);
    if (!ok) {
        throw std::invalid_argument("map_coordinates failed for given input and coordinates");
    }
    return out;
}

WasmArray transform_remap(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    std::uintptr_t my_ptr, int my_dt, const std::vector<double>& my_sh,
    std::uintptr_t mx_ptr, int mx_dt, const std::vector<double>& mx_sh,
    int order, const std::string& mode, double cval, bool prefilter) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    auto myv = WasmInputView::from_wasm_heap(my_ptr, my_dt, my_sh);
    auto mxv = WasmInputView::from_wasm_heap(mx_ptr, mx_dt, mx_sh);

    if (iv.shape.size() != 2 && iv.shape.size() != 3) {
        throw std::invalid_argument("remap requires a 2D (H, W) or 3D (H, W, C) image");
    }
    if (myv.shape.size() != 2 || mxv.shape.size() != 2 || myv.shape != mxv.shape) {
        throw std::invalid_argument("map_y and map_x must be 2D arrays with matching shapes");
    }

    const std::size_t src_h = iv.shape[0];
    const std::size_t src_w = iv.shape[1];
    const std::size_t channels = (iv.shape.size() == 3) ? iv.shape[2] : 1;
    if (src_h == 0 || src_w == 0 || channels == 0) {
        throw std::invalid_argument("remap requires nonempty image dimensions and channels >= 1");
    }

    const std::size_t dst_h = myv.shape[0];
    const std::size_t dst_w = myv.shape[1];
    std::vector<std::size_t> out_shape = (iv.shape.size() == 3)
        ? std::vector<std::size_t>{dst_h, dst_w, channels}
        : std::vector<std::size_t>{dst_h, dst_w};

    const auto remap_order = parse_remap_order(order, true);
    const auto border = parse_remap_border(mode);

    slimcv::RemapOptions opts;
    opts.order = remap_order;
    opts.border = border;
    opts.cval = cval;
    opts.prefilter = prefilter;

    const bool native_img = (iv.dtype == WasmDType::UInt8 ||
                             iv.dtype == WasmDType::Float32 ||
                             iv.dtype == WasmDType::Float64);
    const WasmDType out_dt = native_img ? iv.dtype : WasmDType::Float64;
    WasmArray out(out_dt, out_shape);
    if (myv.n == 0 || mxv.n == 0) {
        return out;
    }

    std::vector<double> img_f64;
    const void* src_ptr = iv.ptr;
    slimcv::PixelType src_pt = to_pixel_type(out_dt);
    if (!native_img) {
        img_f64 = copy_cast_real<double>(iv.ptr, iv.n, iv.dtype);
        src_ptr = img_f64.data();
    }

    bool ok = false;
    if (myv.dtype == WasmDType::Float32 && mxv.dtype == WasmDType::Float32) {
        ok = slimcv::remap_2d_into(
            src_ptr, myv.ptr, mxv.ptr, out.bytes.data(),
            src_pt, slimcv::PixelType::float32, src_pt,
            src_h, src_w, channels, dst_h, dst_w, opts);
    } else {
        auto my_f64 = view_as_const<double>(myv);
        auto mx_f64 = view_as_const<double>(mxv);
        ok = slimcv::remap_2d_into(
            src_ptr, my_f64.data(), mx_f64.data(), out.bytes.data(),
            src_pt, slimcv::PixelType::float64, src_pt,
            src_h, src_w, channels, dst_h, dst_w, opts);
    }
    if (!ok) {
        throw std::invalid_argument("remap failed for given image and coordinate maps");
    }
    return out;
}

} // namespace slimcv::wasm::remap_ext

EMSCRIPTEN_BINDINGS(slimcv_remap_ext) {
    using namespace emscripten;
    using namespace slimcv::wasm::remap_ext;

    function("transform_map_coordinates", &transform_map_coordinates);
    function("transform_remap", &transform_remap);
}
