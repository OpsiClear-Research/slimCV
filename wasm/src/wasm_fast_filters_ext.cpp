#include "wasm_ndarray.hpp"
#include "wasm_execution.hpp"

#include "slimcv/fast_filters.hpp"

#include <emscripten/bind.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace slimcv::wasm::fast_filters {

namespace {

slimcv::IirMethod parse_iir_method(const std::string& method) {
    if (method == "young_van_vliet" || method == "yvv") {
        return slimcv::IirMethod::young_van_vliet;
    }
    if (method == "deriche") {
        return slimcv::IirMethod::deriche;
    }
    throw std::invalid_argument("Unsupported IIR method: " + method);
}

WasmArray filters_gaussian_iir(
    std::uintptr_t img_ptr,
    int img_dt,
    const std::vector<double>& img_sh,
    const std::vector<double>& sigmas,
    int order,
    const std::string& method_str) {
    if (order < 0 || order > 2) {
        throw std::invalid_argument("gaussian_iir order must be 0, 1, or 2");
    }
    const auto method = parse_iir_method(method_str);
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    if (iv.shape.empty()) {
        throw std::invalid_argument("gaussian_iir requires at least a 1D array");
    }
    if (sigmas.size() != iv.shape.size()) {
        throw std::invalid_argument("sigmas length must match image dimensions");
    }
    for (double s : sigmas) {
        if (!std::isfinite(s) || s < 0.0) {
            throw std::invalid_argument("sigma entries must be finite and non-negative");
        }
    }

    if (iv.dtype == WasmDType::UInt8) {
        WasmArray out = WasmArray::create<std::uint8_t>(iv.shape);
        if (iv.n > 0) {
            if (!slimcv::gaussian_iir_into(
                    iv.ptr, out.bytes.data(),
                    slimcv::PixelType::uint8, slimcv::PixelType::uint8,
                    iv.shape, sigmas, order, method)) {
                throw std::runtime_error("gaussian_iir_into failed");
            }
        }
        return out;
    }

    if (iv.dtype == WasmDType::Float32) {
        WasmArray out = WasmArray::create<float>(iv.shape);
        if (iv.n > 0) {
            if (!slimcv::gaussian_iir_into(
                    iv.ptr, out.bytes.data(),
                    slimcv::PixelType::float32, slimcv::PixelType::float32,
                    iv.shape, sigmas, order, method)) {
                throw std::runtime_error("gaussian_iir_into failed");
            }
        }
        return out;
    }

    auto f64 = view_as_const<double>(iv);
    WasmArray out = WasmArray::create<double>(iv.shape);
    if (iv.n > 0) {
        if (!slimcv::gaussian_iir_into(
                f64.data(), out.bytes.data(),
                slimcv::PixelType::float64, slimcv::PixelType::float64,
                iv.shape, sigmas, order, method)) {
            throw std::runtime_error("gaussian_iir_into failed");
        }
    }
    return out;
}

WasmArray filters_guided_filter(
    std::uintptr_t guide_ptr,
    int guide_dt,
    const std::vector<double>& guide_sh,
    std::uintptr_t src_ptr,
    int src_dt,
    const std::vector<double>& src_sh,
    int radius,
    double eps,
    int subsample) {
    if (radius < 0 || !std::isfinite(eps) || eps < 0.0 || subsample < 1) {
        throw std::invalid_argument("Invalid guided_filter parameters");
    }
    auto gv = WasmInputView::from_wasm_heap(guide_ptr, guide_dt, guide_sh);
    auto sv = WasmInputView::from_wasm_heap(src_ptr, src_dt, src_sh);
    if ((gv.shape.size() != 2 && gv.shape.size() != 3) ||
        (sv.shape.size() != 2 && sv.shape.size() != 3)) {
        throw std::invalid_argument("guided_filter requires 2D or 3D guide and src");
    }
    if (gv.shape[0] == 0 || gv.shape[1] == 0 ||
        gv.shape[0] != sv.shape[0] || gv.shape[1] != sv.shape[1]) {
        throw std::invalid_argument("guided_filter guide and src spatial dimensions must match");
    }
    const std::size_t g_ch = (gv.shape.size() == 3) ? gv.shape[2] : 1;
    const std::size_t s_ch = (sv.shape.size() == 3) ? sv.shape[2] : 1;
    if ((g_ch != 1 && g_ch != 3) || s_ch == 0) {
        throw std::invalid_argument("guided_filter supports 1 or 3 guide channels and >= 1 src channels");
    }

    const bool use_f32 = (gv.dtype == WasmDType::Float32 && sv.dtype == WasmDType::Float32);
    if (use_f32) {
        WasmArray out = WasmArray::create<float>(sv.shape);
        if (!slimcv::guided_filter_into(
                gv.as_typed<float>(), sv.as_typed<float>(), out.mut_ptr<float>(),
                gv.shape[0], gv.shape[1], g_ch, s_ch, radius, eps, subsample)) {
            throw std::runtime_error("guided_filter_into failed");
        }
        return out;
    }

    auto gd = view_as_const<double>(gv);
    auto sd = view_as_const<double>(sv);
    WasmArray out = WasmArray::create<double>(sv.shape);
    if (!slimcv::guided_filter_into(
            gd.data(), sd.data(), out.mut_ptr<double>(),
            gv.shape[0], gv.shape[1], g_ch, s_ch, radius, eps, subsample)) {
        throw std::runtime_error("guided_filter_into failed");
    }
    return out;
}

WasmArray filters_bilateral_grid(
    std::uintptr_t img_ptr,
    int img_dt,
    const std::vector<double>& img_sh,
    double sigma_spatial,
    double sigma_range) {
    if (!std::isfinite(sigma_spatial) || sigma_spatial <= 0.0 ||
        !std::isfinite(sigma_range) || sigma_range <= 0.0) {
        throw std::invalid_argument("bilateral_grid sigmas must be finite and > 0");
    }
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    if (iv.shape.size() != 2 && iv.shape.size() != 3) {
        throw std::invalid_argument("bilateral_grid requires a 2D or 3D image");
    }
    const std::size_t h = iv.shape[0];
    const std::size_t w = iv.shape[1];
    const std::size_t ch = (iv.shape.size() == 3) ? iv.shape[2] : 1;
    if (h == 0 || w == 0 || ch == 0) {
        throw std::invalid_argument("bilateral_grid requires non-empty image");
    }

    if (iv.dtype == WasmDType::Float32) {
        WasmArray out = WasmArray::create<float>(iv.shape);
        if (!slimcv::bilateral_grid_into(
                iv.as_typed<float>(), out.mut_ptr<float>(),
                h, w, ch, sigma_spatial, sigma_range)) {
            throw std::runtime_error("bilateral_grid_into failed");
        }
        return out;
    }

    auto fd = view_as_const<double>(iv);
    WasmArray out = WasmArray::create<double>(iv.shape);
    if (!slimcv::bilateral_grid_into(
            fd.data(), out.mut_ptr<double>(),
            h, w, ch, sigma_spatial, sigma_range)) {
        throw std::runtime_error("bilateral_grid_into failed");
    }
    return out;
}

WasmArray filters_permutohedral_filter(
    std::uintptr_t feat_ptr,
    int feat_dt,
    const std::vector<double>& feat_sh,
    std::uintptr_t val_ptr,
    int val_dt,
    const std::vector<double>& val_sh,
    double spatial_std) {
    if (!std::isfinite(spatial_std) || spatial_std <= 0.0) {
        throw std::invalid_argument("permutohedral_filter spatial_std must be finite and > 0");
    }
    auto fv = WasmInputView::from_wasm_heap(feat_ptr, feat_dt, feat_sh);
    auto vv = WasmInputView::from_wasm_heap(val_ptr, val_dt, val_sh);

    std::size_t n_points = 0;
    std::size_t feat_dim = 0;
    std::size_t val_dim = 0;

    if (fv.shape.size() == 1 || fv.shape.size() == 2) {
        n_points = fv.shape[0];
        feat_dim = (fv.shape.size() == 2) ? fv.shape[1] : 1;
        if (vv.shape.size() != 1 && vv.shape.size() != 2) {
            throw std::invalid_argument("values must be 1D or 2D when features is 1D or 2D");
        }
        if (vv.shape[0] != n_points) {
            throw std::invalid_argument("features and values point counts must match");
        }
        val_dim = (vv.shape.size() == 2) ? vv.shape[1] : 1;
    } else if (fv.shape.size() == 3) {
        const std::size_t h = fv.shape[0];
        const std::size_t w = fv.shape[1];
        n_points = h * w;
        feat_dim = fv.shape[2];
        if (vv.shape.size() != 2 && vv.shape.size() != 3) {
            throw std::invalid_argument("values must be 2D or 3D when features is 3D");
        }
        if (vv.shape[0] != h || vv.shape[1] != w) {
            throw std::invalid_argument("features and values spatial dimensions must match");
        }
        val_dim = (vv.shape.size() == 3) ? vv.shape[2] : 1;
    } else {
        throw std::invalid_argument("features must be 1D, 2D, or 3D");
    }

    if (feat_dim == 0 || val_dim == 0) {
        throw std::invalid_argument("feature_dim and value_dim must be positive");
    }

    const bool use_f32 = (fv.dtype == WasmDType::Float32 && vv.dtype == WasmDType::Float32);
    if (use_f32) {
        WasmArray out = WasmArray::create<float>(vv.shape);
        if (fv.n > 0 && vv.n > 0) {
            if (!slimcv::permutohedral_filter_into(
                    fv.as_typed<float>(), feat_dim,
                    vv.as_typed<float>(), val_dim,
                    out.mut_ptr<float>(), n_points, spatial_std)) {
                throw std::runtime_error("permutohedral_filter_into failed");
            }
        }
        return out;
    }

    auto fd = view_as_const<double>(fv);
    auto vd = view_as_const<double>(vv);
    WasmArray out = WasmArray::create<double>(vv.shape);
    if (fv.n > 0 && vv.n > 0) {
        if (!slimcv::permutohedral_filter_into(
                fd.data(), feat_dim,
                vd.data(), val_dim,
                out.mut_ptr<double>(), n_points, spatial_std)) {
            throw std::runtime_error("permutohedral_filter_into failed");
        }
    }
    return out;
}

} // namespace

} // namespace slimcv::wasm::fast_filters

EMSCRIPTEN_BINDINGS(slimcv_fast_filters_ext) {
    using namespace emscripten;
    using namespace slimcv::wasm::fast_filters;

    function("filters_gaussian_iir", &filters_gaussian_iir);
    function("filters_guided_filter", &filters_guided_filter);
    function("filters_bilateral_grid", &filters_bilateral_grid);
    function("filters_permutohedral_filter", &filters_permutohedral_filter);
}
