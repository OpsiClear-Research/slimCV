#include "wasm_ndarray.hpp"
#include "slimcv/deconvolve_admm.hpp"
#include "slimcv/inpaint_patchmatch.hpp"
#include "slimcv/level_set_narrow_band.hpp"

#include <emscripten/bind.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace slimcv::wasm::pde_deconv {

struct LevelSetNarrowBandWasmResult {
    WasmArray mask; // Bool
    WasmArray phi;  // Float64
};

namespace {

slimcv::NarrowBandMethod parse_method(const std::string& method) {
    if (method == "chan_vese") return slimcv::NarrowBandMethod::chan_vese;
    if (method == "gac") return slimcv::NarrowBandMethod::gac;
    throw std::invalid_argument("Unsupported level_set_narrow_band method: " + method);
}

WasmArray to_float_or_double_wasm_array(
    const std::vector<double>& data,
    const std::vector<std::size_t>& shape,
    bool out_f32) {
    if (out_f32) {
        WasmArray out = WasmArray::create<float>(shape);
        float* dst = out.mut_ptr<float>();
        for (std::size_t i = 0; i < data.size(); ++i) {
            dst[i] = static_cast<float>(data[i]);
        }
        return out;
    }
    return WasmArray::from_vector(data, shape);
}

LevelSetNarrowBandWasmResult segmentation_level_set_narrow_band(
    std::uintptr_t img_ptr,
    int img_dt,
    const std::vector<double>& img_sh,
    bool has_init_phi,
    std::uintptr_t phi_ptr,
    int phi_dt,
    const std::vector<double>& phi_sh,
    const std::string& method_str,
    int max_iters,
    double mu,
    double lambda1,
    double lambda2,
    double dt,
    int reinit_interval,
    double tol) {
    if (max_iters < 0) {
        throw std::invalid_argument("max_iters must be non-negative");
    }
    if (reinit_interval < 0) {
        throw std::invalid_argument("reinit_interval must be non-negative");
    }

    const auto img_view = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    if (img_view.shape.size() != 2 && img_view.shape.size() != 3) {
        throw std::invalid_argument("level_set_narrow_band requires a 2D or 3D image");
    }
    if (img_view.n > 0 && !img_view.ptr) {
        throw std::invalid_argument("Null image pointer");
    }

    const auto img_vals = view_as_const<double>(img_view);

    ConstTypedView<double> phi_vals;
    const double* init_ptr = nullptr;
    if (has_init_phi) {
        const auto phi_view = WasmInputView::from_wasm_heap(phi_ptr, phi_dt, phi_sh);
        if (phi_view.shape != img_view.shape) {
            throw std::invalid_argument("init_phi shape must match image shape");
        }
        phi_vals = view_as_const<double>(phi_view);
        init_ptr = phi_vals.data();
    }

    slimcv::NarrowBandLevelSetOptions opts;
    opts.method = parse_method(method_str);
    opts.max_iters = static_cast<std::size_t>(max_iters);
    opts.mu = mu;
    opts.lambda1 = lambda1;
    opts.lambda2 = lambda2;
    opts.dt = dt;
    opts.reinit_interval = static_cast<std::size_t>(reinit_interval);
    opts.tol = tol;

    const auto res = slimcv::level_set_narrow_band(img_vals.data(), img_view.shape, init_ptr, opts);

    LevelSetNarrowBandWasmResult out;
    out.mask = WasmArray::create<bool>(img_view.shape);
    bool* mask_dst = out.mask.mut_ptr<bool>();
    for (std::size_t i = 0; i < res.mask.size(); ++i) {
        mask_dst[i] = (res.mask[i] != 0);
    }
    out.phi = WasmArray::from_vector(res.phi, img_view.shape);
    return out;
}

WasmArray restoration_richardson_lucy_3d(
    std::uintptr_t img_ptr,
    int img_dt,
    const std::vector<double>& img_sh,
    std::uintptr_t psf_ptr,
    int psf_dt,
    const std::vector<double>& psf_sh,
    int num_iter,
    bool accelerated,
    bool reflective_bc,
    bool clip,
    double eps) {
    if (num_iter < 0) {
        throw std::invalid_argument("num_iter must be non-negative");
    }

    const auto img_view = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    const auto psf_view = WasmInputView::from_wasm_heap(psf_ptr, psf_dt, psf_sh);
    if ((img_view.shape.size() != 2 && img_view.shape.size() != 3) ||
        psf_view.shape.size() != img_view.shape.size()) {
        throw std::invalid_argument("richardson_lucy_3d requires 2D or 3D image and matching-rank psf");
    }
    if ((img_view.n > 0 && !img_view.ptr) || (psf_view.n > 0 && !psf_view.ptr)) {
        throw std::invalid_argument("Null input pointer");
    }

    const auto img_vals = view_as_const<double>(img_view);
    const auto psf_vals = view_as_const<double>(psf_view);

    slimcv::RichardsonLucy3DOptions opts;
    opts.num_iter = static_cast<std::size_t>(num_iter);
    opts.accelerated = accelerated;
    opts.reflective_bc = reflective_bc;
    opts.clip = clip;
    opts.eps = eps;

    const auto res = slimcv::richardson_lucy_3d(
        img_vals.data(), img_view.shape, psf_vals.data(), psf_view.shape, opts);
    return to_float_or_double_wasm_array(res, img_view.shape, img_view.dtype == WasmDType::Float32);
}

WasmArray restoration_deconvolve_tv_admm(
    std::uintptr_t img_ptr,
    int img_dt,
    const std::vector<double>& img_sh,
    std::uintptr_t psf_ptr,
    int psf_dt,
    const std::vector<double>& psf_sh,
    double lam,
    double rho,
    int max_iters,
    double tol,
    bool isotropic) {
    if (max_iters < 0) {
        throw std::invalid_argument("max_iters must be non-negative");
    }

    const auto img_view = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    const auto psf_view = WasmInputView::from_wasm_heap(psf_ptr, psf_dt, psf_sh);
    if ((img_view.shape.size() != 2 && img_view.shape.size() != 3) ||
        psf_view.shape.size() != img_view.shape.size()) {
        throw std::invalid_argument("deconvolve_tv_admm requires 2D or 3D image and matching-rank psf");
    }
    if ((img_view.n > 0 && !img_view.ptr) || (psf_view.n > 0 && !psf_view.ptr)) {
        throw std::invalid_argument("Null input pointer");
    }

    const auto img_vals = view_as_const<double>(img_view);
    const auto psf_vals = view_as_const<double>(psf_view);

    slimcv::DeconvolveTvAdmmOptions opts;
    opts.lam = lam;
    opts.rho = rho;
    opts.max_iters = static_cast<std::size_t>(max_iters);
    opts.tol = tol;
    opts.isotropic = isotropic;

    const auto res = slimcv::deconvolve_tv_admm(
        img_vals.data(), img_view.shape, psf_vals.data(), psf_view.shape, opts);
    return to_float_or_double_wasm_array(res, img_view.shape, img_view.dtype == WasmDType::Float32);
}

WasmArray restoration_inpaint_patchmatch(
    std::uintptr_t img_ptr,
    int img_dt,
    const std::vector<double>& img_sh,
    std::uintptr_t mask_ptr,
    int mask_dt,
    const std::vector<double>& mask_sh,
    int patch_size,
    int num_iters,
    int pyramid_levels,
    double seed) {
    if (patch_size < 3 || (patch_size % 2) == 0) {
        throw std::invalid_argument("patch_size must be an odd integer >= 3");
    }
    if (num_iters < 1 || pyramid_levels < 1) {
        throw std::invalid_argument("num_iters and pyramid_levels must be >= 1");
    }
    if (!std::isfinite(seed) || seed < 0.0) {
        throw std::invalid_argument("seed must be finite and non-negative");
    }

    const auto img_view = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    const auto mask_view = WasmInputView::from_wasm_heap(mask_ptr, mask_dt, mask_sh);
    if (img_view.shape.size() != 2 && img_view.shape.size() != 3) {
        throw std::invalid_argument("inpaint_patchmatch requires 2D grayscale or 3D HxWxC image");
    }
    if (mask_view.shape.size() != 2 ||
        mask_view.shape[0] != img_view.shape[0] ||
        mask_view.shape[1] != img_view.shape[1]) {
        throw std::invalid_argument("mask must be a 2D array matching image spatial shape");
    }
    if ((img_view.n > 0 && !img_view.ptr) || (mask_view.n > 0 && !mask_view.ptr)) {
        throw std::invalid_argument("Null input pointer");
    }

    const std::size_t height = img_view.shape[0];
    const std::size_t width = img_view.shape[1];
    const std::size_t channels = (img_view.shape.size() == 3) ? img_view.shape[2] : 1;

    const auto img_vals = view_as_const<double>(img_view);
    std::vector<std::uint8_t> mask_u8(height * width, 0);
    if (mask_view.dtype == WasmDType::Bool || mask_view.dtype == WasmDType::UInt8) {
        const auto* mp = mask_view.as_typed<std::uint8_t>();
        for (std::size_t i = 0; i < mask_u8.size(); ++i) {
            mask_u8[i] = (mp[i] != 0) ? 1 : 0;
        }
    } else {
        const auto m_vals = view_as_const<double>(mask_view);
        for (std::size_t i = 0; i < mask_u8.size(); ++i) {
            mask_u8[i] = (m_vals[i] != 0.0) ? 1 : 0;
        }
    }

    slimcv::PatchMatchInpaintOptions opts;
    opts.patch_size = static_cast<std::size_t>(patch_size);
    opts.num_iters = static_cast<std::size_t>(num_iters);
    opts.pyramid_levels = static_cast<std::size_t>(pyramid_levels);
    opts.seed = static_cast<std::uint64_t>(seed);

    const auto res = slimcv::inpaint_patchmatch(
        img_vals.data(), mask_u8.data(), height, width, channels, opts);

    if (img_view.dtype == WasmDType::UInt8) {
        WasmArray out = WasmArray::create<std::uint8_t>(img_view.shape);
        std::uint8_t* dst = out.mut_ptr<std::uint8_t>();
        for (std::size_t i = 0; i < res.size(); ++i) {
            const double clamped = std::clamp(std::round(res[i]), 0.0, 255.0);
            dst[i] = static_cast<std::uint8_t>(clamped);
        }
        return out;
    }
    return to_float_or_double_wasm_array(res, img_view.shape, img_view.dtype == WasmDType::Float32);
}

} // namespace

} // namespace slimcv::wasm::pde_deconv

EMSCRIPTEN_BINDINGS(slimcv_pde_deconv_ext) {
    using namespace emscripten;
    using namespace slimcv::wasm::pde_deconv;

    value_object<LevelSetNarrowBandWasmResult>("segmentation_LevelSetNarrowBandResult")
        .field("mask", &LevelSetNarrowBandWasmResult::mask)
        .field("phi", &LevelSetNarrowBandWasmResult::phi);

    function("segmentation_level_set_narrow_band", &segmentation_level_set_narrow_band);
    function("restoration_richardson_lucy_3d", &restoration_richardson_lucy_3d);
    function("restoration_deconvolve_tv_admm", &restoration_deconvolve_tv_admm);
    function("restoration_inpaint_patchmatch", &restoration_inpaint_patchmatch);
}
