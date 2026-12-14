#include "wasm_ndarray.hpp"
#include "slimcv/image.hpp"
#include <emscripten/bind.h>
#include <emscripten/val.h>
#include <cmath>
#include <span>
#include <string>
#include <type_traits>
#include <utility>

extern "C" {
void slimcv_wasm_shutdown_pool();
int slimcv_wasm_pool_workers_active();
std::uint32_t slimcv_wasm_parallel_dispatch_count();
}

namespace slimcv::wasm {

// Forward declarations for modular Embind registration functions.
// (Added incrementally as modules are wired in Step 3.)

bool has_simd128() {
#if defined(__wasm_simd128__)
    return true;
#else
    return false;
#endif
}

bool has_pthreads() {
#if defined(__EMSCRIPTEN_PTHREADS__)
    return true;
#else
    return false;
#endif
}

namespace {
WasmInputView image_view(std::uintptr_t ptr, int dtype_code, const std::vector<double>& shape_js,
                         bool rgb = false) {
    if (rgb && (shape_js.empty() || shape_js.back() != 3)) {
        throw std::invalid_argument("rgb2gray expects a final axis of size 3");
    }
    const auto rank = shape_js.size() - (rgb ? 1 : 0);
    if (rank < 1 || rank > 4) throw std::invalid_argument("Expected 1 to 4 spatial dimensions");
    for (const double extent : shape_js) {
        if (!std::isfinite(extent) || extent <= 0 || extent != std::floor(extent)) {
            throw std::invalid_argument("Image dimensions must be positive integers");
        }
    }
    return WasmInputView::from_wasm_heap(ptr, dtype_code, shape_js);
}

template <typename Apply>
WasmArray apply_image(WasmInputView view, Apply apply, bool promote_float = false) {
    const bool single = view.dtype == WasmDType::Float32 && !promote_float;
    WasmArray out(single ? WasmDType::Float32 : WasmDType::Float64, std::move(view.shape));
    const std::span<const std::size_t> spatial(out.shape);
    if (single) {
        apply(view.as_typed<float>(), out.mut_ptr<float>(), spatial);
    } else if (view.dtype == WasmDType::UInt8) {
        apply(view.as_typed<std::uint8_t>(), out.mut_ptr<double>(), spatial);
    } else {
        const auto src = view_as_const<double>(view);
        apply(src.data(), out.mut_ptr<double>(), spatial);
    }
    return out;
}
} // namespace

WasmArray smoke_rgb2gray(std::uintptr_t ptr, int dtype_code, const std::vector<double>& shape_js) {
    auto view = image_view(ptr, dtype_code, shape_js, true);
    view.shape.pop_back();
    return apply_image(std::move(view), [](const auto* src, auto* dst, auto spatial) {
        slimcv::rgb2gray_into(src, dst, spatial);
    });
}

WasmArray smoke_gaussian2d(std::uintptr_t ptr, int dtype_code, const std::vector<double>& shape_js,
                           double sigma, const std::string& mode, double truncate, bool preserve_range) {
    Border border;
    if (mode == "nearest" || mode == "edge") border = Border::nearest;
    else if (mode == "reflect" || mode == "mirror") border = Border::reflect;
    else throw std::invalid_argument("Unsupported border mode: " + mode);

    return apply_image(image_view(ptr, dtype_code, shape_js), [=]<class T>(const T* src, auto* dst, auto spatial) {
        if constexpr (std::is_same_v<T, std::uint8_t>) {
            slimcv::gaussian_into(src, dst, spatial, sigma, border, truncate, preserve_range);
        } else {
            slimcv::gaussian_into(src, dst, spatial, sigma, border, truncate);
        }
    }, preserve_range);
}

WasmArray smoke_sobel2d(std::uintptr_t ptr, int dtype_code, const std::vector<double>& shape_js) {
    return apply_image(image_view(ptr, dtype_code, shape_js), [](const auto* src, auto* dst, auto spatial) {
        slimcv::sobel_into(src, dst, spatial);
    });
}

std::vector<double> make_vec_double_from_ptr(std::uintptr_t ptr, std::size_t n) {
    if (n == 0) {
        return {};
    }
    if (ptr == 0) {
        throw std::invalid_argument("make_vec_double_from_ptr requires a non-null pointer");
    }
    const auto* src = reinterpret_cast<const double*>(ptr);
    return std::vector<double>(src, src + n);
}

std::vector<int> make_vec_int_from_ptr(std::uintptr_t ptr, std::size_t n) {
    if (n == 0) {
        return {};
    }
    if (ptr == 0) {
        throw std::invalid_argument("make_vec_int_from_ptr requires a non-null pointer");
    }
    const auto* src = reinterpret_cast<const int*>(ptr);
    return std::vector<int>(src, src + n);
}

} // namespace slimcv::wasm

EMSCRIPTEN_BINDINGS(slimcv_core_module) {
    using namespace emscripten;
    using namespace slimcv::wasm;

    register_vector<double>("VectorDouble");
    register_vector<int>("VectorInt");
    register_vector<std::uint8_t>("VectorUInt8");
    register_vector<std::string>("VectorString");
    register_vector<WasmArray>("VectorWasmArray");

    class_<WasmArray>("WasmArray")
        .constructor<>()
        .function("dtypeCode", &WasmArray::dtype_code)
        .function("shapeJs", &WasmArray::shape_js)
        .function("shapeAt", &WasmArray::shape_at)
        .function("dataPtr", &WasmArray::data_ptr)
        .function("byteLength", &WasmArray::byte_length)
        .function("numel", &WasmArray::numel)
        .function("ndim", &WasmArray::ndim)
        .function("metaInto", &WasmArray::meta_into);

    function("makeVecDoubleFromPtr", &make_vec_double_from_ptr);
    function("makeVecIntFromPtr", &make_vec_int_from_ptr);
    function("setNumThreads", &slimcv::set_num_threads);
    function("getNumThreads", &slimcv::get_num_threads);
    function("hasSimd128", &has_simd128);
    function("hasPthreads", &has_pthreads);
    function("poolWorkersActive", &slimcv_wasm_pool_workers_active);
    function("parallelDispatchCount", &slimcv_wasm_parallel_dispatch_count);
    function("shutdownThreadPool", &slimcv_wasm_shutdown_pool);

    function("smokeRgb2Gray", &smoke_rgb2gray);
    function("smokeGaussian2D", &smoke_gaussian2d);
    function("smokeSobel2D", &smoke_sobel2d);
}
