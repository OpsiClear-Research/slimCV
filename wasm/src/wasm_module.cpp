#include "wasm_ndarray.hpp"
#include "slimcv/image.hpp"
#include <emscripten/bind.h>
#include <emscripten/val.h>
#include <string>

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

WasmArray smoke_rgb2gray(std::uintptr_t ptr, int dtype_code, const std::vector<double>& shape_js) {
    auto view = WasmInputView::from_wasm_heap(ptr, dtype_code, shape_js);
    if (view.shape.size() != 3 || view.shape[2] != 3) {
        throw std::invalid_argument("rgb2gray expects (H, W, 3) input");
    }
    const std::size_t h = view.shape[0];
    const std::size_t w = view.shape[1];
    if (view.dtype == WasmDType::UInt8) {
        WasmArray out = WasmArray::create<double>({h, w});
        slimcv::rgb2gray_into(view.as_typed<std::uint8_t>(), out.mut_ptr<double>(), h, w);
        return out;
    }
    if (view.dtype == WasmDType::Float32) {
        WasmArray out = WasmArray::create<float>({h, w});
        slimcv::rgb2gray_into(view.as_typed<float>(), out.mut_ptr<float>(), h, w);
        return out;
    }
    if (view.dtype == WasmDType::Float64) {
        WasmArray out = WasmArray::create<double>({h, w});
        slimcv::rgb2gray_into(view.as_typed<double>(), out.mut_ptr<double>(), h, w);
        return out;
    }
    auto f64 = copy_cast_real<double>(view.ptr, view.n, view.dtype);
    WasmArray out = WasmArray::create<double>({h, w});
    slimcv::rgb2gray_into(f64.data(), out.mut_ptr<double>(), h, w);
    return out;
}

WasmArray smoke_gaussian2d(std::uintptr_t ptr, int dtype_code, const std::vector<double>& shape_js,
                           double sigma, const std::string& mode, double truncate, bool preserve_range) {
    auto view = WasmInputView::from_wasm_heap(ptr, dtype_code, shape_js);
    if (view.shape.size() != 2) {
        throw std::invalid_argument("smoke_gaussian2d expects 2D input");
    }
    Border border = Border::reflect;
    if (mode == "nearest" || mode == "edge") border = Border::nearest;
    else if (mode == "reflect" || mode == "mirror") border = Border::reflect;
    else throw std::invalid_argument("Unsupported border mode: " + mode);

    const std::size_t h = view.shape[0];
    const std::size_t w = view.shape[1];
    if (view.dtype == WasmDType::UInt8) {
        WasmArray out = WasmArray::create<double>({h, w});
        slimcv::gaussian_into(view.as_typed<std::uint8_t>(), out.mut_ptr<double>(), h, w,
                                 sigma, border, truncate, preserve_range);
        return out;
    }
    if (view.dtype == WasmDType::Float32 && !preserve_range) {
        WasmArray out = WasmArray::create<float>({h, w});
        slimcv::gaussian_into(view.as_typed<float>(), out.mut_ptr<float>(), h, w, sigma, border, truncate);
        return out;
    }
    if (view.dtype == WasmDType::Float64) {
        WasmArray out = WasmArray::create<double>({h, w});
        slimcv::gaussian_into(view.as_typed<double>(), out.mut_ptr<double>(), h, w, sigma, border, truncate);
        return out;
    }
    auto f64 = copy_cast_real<double>(view.ptr, view.n, view.dtype);
    WasmArray out = WasmArray::create<double>({h, w});
    slimcv::gaussian_into(f64.data(), out.mut_ptr<double>(), h, w, sigma, border, truncate);
    return out;
}

WasmArray smoke_sobel2d(std::uintptr_t ptr, int dtype_code, const std::vector<double>& shape_js) {
    auto view = WasmInputView::from_wasm_heap(ptr, dtype_code, shape_js);
    if (view.shape.size() != 2) {
        throw std::invalid_argument("smoke_sobel2d expects 2D input");
    }
    const std::size_t h = view.shape[0];
    const std::size_t w = view.shape[1];
    if (view.dtype == WasmDType::UInt8) {
        WasmArray out = WasmArray::create<double>({h, w});
        slimcv::sobel_into(view.as_typed<std::uint8_t>(), out.mut_ptr<double>(), h, w);
        return out;
    }
    if (view.dtype == WasmDType::Float32) {
        WasmArray out = WasmArray::create<float>({h, w});
        slimcv::sobel_into(view.as_typed<float>(), out.mut_ptr<float>(), h, w);
        return out;
    }
    if (view.dtype == WasmDType::Float64) {
        WasmArray out = WasmArray::create<double>({h, w});
        slimcv::sobel_into(view.as_typed<double>(), out.mut_ptr<double>(), h, w);
        return out;
    }
    auto f64 = copy_cast_real<double>(view.ptr, view.n, view.dtype);
    WasmArray out = WasmArray::create<double>({h, w});
    slimcv::sobel_into(f64.data(), out.mut_ptr<double>(), h, w);
    return out;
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
