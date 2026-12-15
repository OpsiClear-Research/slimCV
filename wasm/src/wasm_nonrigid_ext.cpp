#include "wasm_ndarray.hpp"
#include "slimcv/registration_nonrigid.hpp"
#include "slimcv/remap.hpp"

#include <emscripten/bind.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace slimcv::wasm::nonrigid_ext {

struct WasmMattesMiResult {
    WasmArray matrix;
    double mi = 0.0;
    WasmArray warped;
    bool converged = false;
};

struct WasmBsplineFfdResult {
    WasmArray warped;
    WasmArray disp_y;
    WasmArray disp_x;
};

struct WasmDemonsResult {
    WasmArray warped;
    WasmArray disp_y;
    WasmArray disp_x;
};

struct WasmSynResult {
    WasmArray warped_moving;
    WasmArray warped_fixed;
    WasmArray forward_flow;
    WasmArray inverse_flow;
};

namespace {

struct ImageF64 {
    std::size_t h = 0;
    std::size_t w = 0;
    std::size_t c = 1;
    std::vector<std::size_t> shape;
    std::vector<double> data;
    std::vector<double> gray;
};

ImageF64 extract_finite_image(const WasmInputView& v, const char* name, std::size_t min_dim) {
    if (v.shape.size() != 2 && v.shape.size() != 3) {
        throw std::invalid_argument(std::string(name) + " must be 2D (H, W) or 3D (H, W, C)");
    }
    const std::size_t h = v.shape[0];
    const std::size_t w = v.shape[1];
    const std::size_t c = (v.shape.size() == 3) ? v.shape[2] : 1;
    if (h < min_dim || w < min_dim || c == 0) {
        throw std::invalid_argument(std::string(name) + " dimensions are too small or empty");
    }
    if (v.n > 0 && v.ptr == nullptr) {
        throw std::invalid_argument(std::string(name) + " has null data pointer");
    }

    const auto f64 = view_as_const<double>(v);
    const std::size_t total = h * w * c;
    for (std::size_t i = 0; i < total; ++i) {
        if (!std::isfinite(f64[i])) {
            throw std::invalid_argument(std::string(name) + " must contain only finite values");
        }
    }

    ImageF64 out;
    out.h = h;
    out.w = w;
    out.c = c;
    out.shape = v.shape;
    out.data.assign(f64.data(), f64.data() + total);
    const std::size_t n = h * w;
    out.gray.resize(n);
    if (c == 1) {
        std::memcpy(out.gray.data(), f64.data(), n * sizeof(double));
    } else if (c == 2) {
        for (std::size_t i = 0; i < n; ++i) {
            out.gray[i] = 0.5 * (f64[i * 2 + 0] + f64[i * 2 + 1]);
        }
    } else {
        for (std::size_t i = 0; i < n; ++i) {
            out.gray[i] = 0.299 * f64[i * c + 0] + 0.587 * f64[i * c + 1] + 0.114 * f64[i * c + 2];
        }
    }
    return out;
}

WasmArray warp_image_by_matrix(
    const ImageF64& mov,
    const std::array<double, 9>& M,
    std::size_t out_h,
    std::size_t out_w) {
    const std::vector<std::size_t> out_sh = (mov.shape.size() == 3)
        ? std::vector<std::size_t>{out_h, out_w, mov.c}
        : std::vector<std::size_t>{out_h, out_w};
    WasmArray out = WasmArray::create<double>(out_sh);
    std::vector<double> map_y(out_h * out_w), map_x(out_h * out_w);
    for (std::size_t y = 0; y < out_h; ++y) {
        const double yd = static_cast<double>(y);
        for (std::size_t x = 0; x < out_w; ++x) {
            const double xd = static_cast<double>(x);
            const std::size_t i = y * out_w + x;
            map_x[i] = M[0] * xd + M[1] * yd + M[2];
            map_y[i] = M[3] * xd + M[4] * yd + M[5];
        }
    }
    slimcv::RemapOptions ropts;
    ropts.order = slimcv::RemapOrder::cubic;
    ropts.border = slimcv::GaussianBorder::constant;
    ropts.cval = 0.0;
    ropts.prefilter = true;
    if (!slimcv::remap_2d_into(
            mov.data.data(), map_y.data(), map_x.data(), out.mut_ptr<double>(),
            slimcv::PixelType::float64, slimcv::PixelType::float64, slimcv::PixelType::float64,
            mov.h, mov.w, mov.c, out_h, out_w, ropts)) {
        throw std::runtime_error("remap_2d_into failed");
    }
    return out;
}

WasmArray warp_image_by_flow(
    const ImageF64& img,
    const double* disp_y,
    const double* disp_x) {
    WasmArray out = WasmArray::create<double>(img.shape);
    const std::size_t n = img.h * img.w;
    std::vector<double> map_y(n), map_x(n);
    for (std::size_t y = 0; y < img.h; ++y) {
        const double yd = static_cast<double>(y);
        for (std::size_t x = 0; x < img.w; ++x) {
            const std::size_t i = y * img.w + x;
            map_y[i] = yd + disp_y[i];
            map_x[i] = static_cast<double>(x) + disp_x[i];
        }
    }
    slimcv::RemapOptions ropts;
    ropts.order = slimcv::RemapOrder::cubic;
    ropts.border = slimcv::GaussianBorder::nearest;
    ropts.prefilter = true;
    if (!slimcv::remap_2d_into(
            img.data.data(), map_y.data(), map_x.data(), out.mut_ptr<double>(),
            slimcv::PixelType::float64, slimcv::PixelType::float64, slimcv::PixelType::float64,
            img.h, img.w, img.c, img.h, img.w, ropts)) {
        throw std::runtime_error("remap_2d_into failed");
    }
    return out;
}

} // namespace

WasmMattesMiResult registration_register_mattes_mi(
    std::uintptr_t fixed_ptr, int fixed_dt, const std::vector<double>& fixed_sh,
    std::uintptr_t moving_ptr, int moving_dt, const std::vector<double>& moving_sh,
    const std::string& transform, int num_bins, int levels, int max_iters, double tol) {
    const auto fv = WasmInputView::from_wasm_heap(fixed_ptr, fixed_dt, fixed_sh);
    const auto mv = WasmInputView::from_wasm_heap(moving_ptr, moving_dt, moving_sh);
    const ImageF64 fixed = extract_finite_image(fv, "fixed", 2);
    const ImageF64 moving = extract_finite_image(mv, "moving", 2);

    slimcv::MattesMiOptions opts;
    opts.transform = slimcv::parse_mattes_transform(transform);
    opts.num_bins = num_bins;
    opts.levels = levels;
    opts.max_iters = max_iters;
    opts.tol = tol;

    slimcv::MattesMiResult res;
    if (!slimcv::register_mattes_mi(
            fixed.gray.data(), fixed.h, fixed.w,
            moving.gray.data(), moving.h, moving.w,
            opts, res)) {
        throw std::runtime_error("register_mattes_mi failed");
    }

    WasmMattesMiResult out;
    out.matrix = WasmArray::from_vector(
        std::vector<double>(res.matrix.begin(), res.matrix.end()), {3, 3});
    out.mi = res.mi;
    out.converged = res.converged;
    out.warped = (moving.shape.size() == 2 && moving.c == 1)
        ? WasmArray::from_vector(res.warped, {fixed.h, fixed.w})
        : warp_image_by_matrix(moving, res.matrix, fixed.h, fixed.w);
    return out;
}

WasmBsplineFfdResult registration_register_bspline_ffd(
    std::uintptr_t fixed_ptr, int fixed_dt, const std::vector<double>& fixed_sh,
    std::uintptr_t moving_ptr, int moving_dt, const std::vector<double>& moving_sh,
    int grid_spacing, const std::string& metric, double reg_weight, int levels, int max_iters) {
    const auto fv = WasmInputView::from_wasm_heap(fixed_ptr, fixed_dt, fixed_sh);
    const auto mv = WasmInputView::from_wasm_heap(moving_ptr, moving_dt, moving_sh);
    const ImageF64 fixed = extract_finite_image(fv, "fixed", 4);
    const ImageF64 moving = extract_finite_image(mv, "moving", 4);
    if (fixed.h != moving.h || fixed.w != moving.w) {
        throw std::invalid_argument("fixed and moving must have matching spatial dimensions");
    }

    slimcv::BsplineFfdOptions opts;
    opts.grid_spacing = grid_spacing;
    opts.metric = slimcv::parse_nonrigid_metric(metric);
    opts.reg_weight = reg_weight;
    opts.levels = levels;
    opts.max_iters = max_iters;

    slimcv::NonrigidFieldResult res;
    if (!slimcv::register_bspline_ffd(
            fixed.gray.data(), moving.gray.data(), fixed.h, fixed.w, opts, res)) {
        throw std::runtime_error("register_bspline_ffd failed");
    }

    WasmBsplineFfdResult out;
    out.warped = (moving.shape.size() == 2 && moving.c == 1)
        ? WasmArray::from_vector(res.warped, {fixed.h, fixed.w})
        : warp_image_by_flow(moving, res.disp_y.data(), res.disp_x.data());
    out.disp_y = WasmArray::from_vector(res.disp_y, {fixed.h, fixed.w});
    out.disp_x = WasmArray::from_vector(res.disp_x, {fixed.h, fixed.w});
    return out;
}

WasmDemonsResult registration_register_demons(
    std::uintptr_t fixed_ptr, int fixed_dt, const std::vector<double>& fixed_sh,
    std::uintptr_t moving_ptr, int moving_dt, const std::vector<double>& moving_sh,
    bool diffeomorphic, double sigma_fluid, double sigma_diff, int levels, int max_iters, double max_step) {
    const auto fv = WasmInputView::from_wasm_heap(fixed_ptr, fixed_dt, fixed_sh);
    const auto mv = WasmInputView::from_wasm_heap(moving_ptr, moving_dt, moving_sh);
    const ImageF64 fixed = extract_finite_image(fv, "fixed", 4);
    const ImageF64 moving = extract_finite_image(mv, "moving", 4);
    if (fixed.h != moving.h || fixed.w != moving.w) {
        throw std::invalid_argument("fixed and moving must have matching spatial dimensions");
    }

    slimcv::DemonsOptions opts;
    opts.diffeomorphic = diffeomorphic;
    opts.sigma_fluid = sigma_fluid;
    opts.sigma_diff = sigma_diff;
    opts.levels = levels;
    opts.max_iters = max_iters;
    opts.max_step = max_step;

    slimcv::NonrigidFieldResult res;
    if (!slimcv::register_demons(
            fixed.gray.data(), moving.gray.data(), fixed.h, fixed.w, opts, res)) {
        throw std::runtime_error("register_demons failed");
    }

    WasmDemonsResult out;
    out.warped = (moving.shape.size() == 2 && moving.c == 1)
        ? WasmArray::from_vector(res.warped, {fixed.h, fixed.w})
        : warp_image_by_flow(moving, res.disp_y.data(), res.disp_x.data());
    out.disp_y = WasmArray::from_vector(res.disp_y, {fixed.h, fixed.w});
    out.disp_x = WasmArray::from_vector(res.disp_x, {fixed.h, fixed.w});
    return out;
}

WasmSynResult registration_register_syn(
    std::uintptr_t fixed_ptr, int fixed_dt, const std::vector<double>& fixed_sh,
    std::uintptr_t moving_ptr, int moving_dt, const std::vector<double>& moving_sh,
    double sigma_grad, double sigma_total, int levels, int max_iters, double step_size) {
    const auto fv = WasmInputView::from_wasm_heap(fixed_ptr, fixed_dt, fixed_sh);
    const auto mv = WasmInputView::from_wasm_heap(moving_ptr, moving_dt, moving_sh);
    const ImageF64 fixed = extract_finite_image(fv, "fixed", 4);
    const ImageF64 moving = extract_finite_image(mv, "moving", 4);
    if (fixed.h != moving.h || fixed.w != moving.w) {
        throw std::invalid_argument("fixed and moving must have matching spatial dimensions");
    }

    slimcv::SynOptions opts;
    opts.sigma_grad = sigma_grad;
    opts.sigma_total = sigma_total;
    opts.levels = levels;
    opts.max_iters = max_iters;
    opts.step_size = step_size;

    slimcv::SynResult res;
    if (!slimcv::register_syn(
            fixed.gray.data(), moving.gray.data(), fixed.h, fixed.w, opts, res)) {
        throw std::runtime_error("register_syn failed");
    }

    const std::size_t n = fixed.h * fixed.w;
    WasmSynResult out;
    out.warped_moving = (moving.shape.size() == 2 && moving.c == 1)
        ? WasmArray::from_vector(res.warped_moving, {fixed.h, fixed.w})
        : warp_image_by_flow(moving, res.forward_flow.data(), res.forward_flow.data() + n);
    out.warped_fixed = (fixed.shape.size() == 2 && fixed.c == 1)
        ? WasmArray::from_vector(res.warped_fixed, {fixed.h, fixed.w})
        : warp_image_by_flow(fixed, res.inverse_flow.data(), res.inverse_flow.data() + n);
    out.forward_flow = WasmArray::from_vector(res.forward_flow, {2, fixed.h, fixed.w});
    out.inverse_flow = WasmArray::from_vector(res.inverse_flow, {2, fixed.h, fixed.w});
    return out;
}

} // namespace slimcv::wasm::nonrigid_ext

EMSCRIPTEN_BINDINGS(slimcv_nonrigid_ext) {
    using namespace emscripten;
    using namespace slimcv::wasm::nonrigid_ext;

    value_object<WasmMattesMiResult>("registration_MattesMiResult")
        .field("matrix", &WasmMattesMiResult::matrix)
        .field("mi", &WasmMattesMiResult::mi)
        .field("warped", &WasmMattesMiResult::warped)
        .field("converged", &WasmMattesMiResult::converged);

    value_object<WasmBsplineFfdResult>("registration_BsplineFfdResult")
        .field("warped", &WasmBsplineFfdResult::warped)
        .field("disp_y", &WasmBsplineFfdResult::disp_y)
        .field("disp_x", &WasmBsplineFfdResult::disp_x);

    value_object<WasmDemonsResult>("registration_DemonsResult")
        .field("warped", &WasmDemonsResult::warped)
        .field("disp_y", &WasmDemonsResult::disp_y)
        .field("disp_x", &WasmDemonsResult::disp_x);

    value_object<WasmSynResult>("registration_SynResult")
        .field("warped_moving", &WasmSynResult::warped_moving)
        .field("warped_fixed", &WasmSynResult::warped_fixed)
        .field("forward_flow", &WasmSynResult::forward_flow)
        .field("inverse_flow", &WasmSynResult::inverse_flow);

    function("registration_register_mattes_mi", &registration_register_mattes_mi);
    function("registration_register_bspline_ffd", &registration_register_bspline_ffd);
    function("registration_register_demons", &registration_register_demons);
    function("registration_register_syn", &registration_register_syn);
}
