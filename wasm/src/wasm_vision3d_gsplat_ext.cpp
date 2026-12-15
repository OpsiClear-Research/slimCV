#include "wasm_ndarray.hpp"
#include "slimcv/vision3d_gsplat.hpp"

#include <emscripten/bind.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace slimcv::wasm::vision3d_gsplat {
namespace v3d = slimcv::vision3d;

namespace {

void ensure_real(const WasmInputView& v, const char* name) {
    if (v.dtype == WasmDType::Complex64 || v.dtype == WasmDType::Complex128) {
        throw std::invalid_argument(std::string(name) + " must have a real numeric dtype");
    }
}

void ensure_shape_2d(const WasmInputView& v, std::size_t rows, std::size_t cols, const char* name) {
    ensure_real(v, name);
    if (v.shape.size() != 2 || v.shape[0] != rows || v.shape[1] != cols) {
        throw std::invalid_argument(
            std::string(name) + " must have shape (" +
            std::to_string(rows) + ", " + std::to_string(cols) + ")");
    }
}

void ensure_shape_nxk(const WasmInputView& v, std::size_t n, std::size_t k, bool check_n, const char* name) {
    ensure_real(v, name);
    if (v.shape.size() != 2 || v.shape[1] != k || (check_n && v.shape[0] != n)) {
        throw std::invalid_argument(
            std::string(name) + " must have shape (N, " + std::to_string(k) + ")");
    }
}

WasmArray vec_to_1d_f64(const std::vector<double>& vec) {
    WasmArray arr = WasmArray::create<double>({vec.size()});
    if (!vec.empty()) {
        std::memcpy(arr.mut_ptr<double>(), vec.data(), vec.size() * sizeof(double));
    }
    return arr;
}

WasmArray vec_to_2d_f64(const std::vector<double>& vec, std::size_t rows, std::size_t cols) {
    WasmArray arr = WasmArray::create<double>({rows, cols});
    if (!vec.empty()) {
        std::memcpy(arr.mut_ptr<double>(), vec.data(), vec.size() * sizeof(double));
    }
    return arr;
}

WasmArray vec_to_3d_f64(const std::vector<double>& vec, std::size_t d0, std::size_t d1, std::size_t d2) {
    WasmArray arr = WasmArray::create<double>({d0, d1, d2});
    if (!vec.empty()) {
        std::memcpy(arr.mut_ptr<double>(), vec.data(), vec.size() * sizeof(double));
    }
    return arr;
}

WasmArray vec_to_1d_i32(const std::vector<std::int64_t>& vec) {
    WasmArray arr = WasmArray::create<std::int32_t>({vec.size()});
    auto* dst = arr.mut_ptr<std::int32_t>();
    for (std::size_t i = 0; i < vec.size(); ++i) {
        dst[i] = static_cast<std::int32_t>(vec[i]);
    }
    return arr;
}

struct ParsedWasmInputs {
    ConstTypedView<double> means;
    ConstTypedView<double> scales;
    ConstTypedView<double> quats;
    ConstTypedView<double> opacities;
    ConstTypedView<double> colors;
    ConstTypedView<double> viewmat;
    ConstTypedView<double> K;
    std::size_t n_gaussians = 0;
    std::size_t height = 0;
    std::size_t width = 0;
};

ParsedWasmInputs parse_common(
    std::uintptr_t means_ptr, int means_dt, const std::vector<double>& means_sh,
    std::uintptr_t scales_ptr, int scales_dt, const std::vector<double>& scales_sh,
    std::uintptr_t quats_ptr, int quats_dt, const std::vector<double>& quats_sh,
    std::uintptr_t opacities_ptr, int opacities_dt, const std::vector<double>& opacities_sh,
    std::uintptr_t colors_ptr, int colors_dt, const std::vector<double>& colors_sh,
    std::uintptr_t viewmat_ptr, int viewmat_dt, const std::vector<double>& viewmat_sh,
    std::uintptr_t k_ptr, int k_dt, const std::vector<double>& k_sh,
    int height, int width) {
    if (height <= 0 || width <= 0) {
        throw std::invalid_argument("height and width must be positive");
    }

    const auto mv = WasmInputView::from_wasm_heap(means_ptr, means_dt, means_sh);
    ensure_shape_nxk(mv, 0, 3, false, "means");
    const std::size_t n = mv.shape[0];

    const auto sv = WasmInputView::from_wasm_heap(scales_ptr, scales_dt, scales_sh);
    ensure_shape_nxk(sv, n, 3, true, "scales");

    const auto qv = WasmInputView::from_wasm_heap(quats_ptr, quats_dt, quats_sh);
    ensure_shape_nxk(qv, n, 4, true, "quats");

    const auto ov = WasmInputView::from_wasm_heap(opacities_ptr, opacities_dt, opacities_sh);
    ensure_real(ov, "opacities");
    if (ov.shape.size() != 1 || ov.shape[0] != n) {
        throw std::invalid_argument("opacities must have shape (N,)");
    }

    const auto cv = WasmInputView::from_wasm_heap(colors_ptr, colors_dt, colors_sh);
    ensure_shape_nxk(cv, n, 3, true, "colors");

    const auto vv = WasmInputView::from_wasm_heap(viewmat_ptr, viewmat_dt, viewmat_sh);
    ensure_shape_2d(vv, 4, 4, "viewmat");

    const auto kv = WasmInputView::from_wasm_heap(k_ptr, k_dt, k_sh);
    ensure_shape_2d(kv, 3, 3, "K");

    ParsedWasmInputs out;
    out.means = view_as_const<double>(mv);
    out.scales = view_as_const<double>(sv);
    out.quats = view_as_const<double>(qv);
    out.opacities = view_as_const<double>(ov);
    out.colors = view_as_const<double>(cv);
    out.viewmat = view_as_const<double>(vv);
    out.K = view_as_const<double>(kv);
    out.n_gaussians = n;
    out.height = static_cast<std::size_t>(height);
    out.width = static_cast<std::size_t>(width);
    return out;
}

}  // namespace

std::vector<WasmArray> vision3d_rasterize_gaussians_3d(
    std::uintptr_t means_ptr, int means_dt, const std::vector<double>& means_sh,
    std::uintptr_t scales_ptr, int scales_dt, const std::vector<double>& scales_sh,
    std::uintptr_t quats_ptr, int quats_dt, const std::vector<double>& quats_sh,
    std::uintptr_t opacities_ptr, int opacities_dt, const std::vector<double>& opacities_sh,
    std::uintptr_t colors_ptr, int colors_dt, const std::vector<double>& colors_sh,
    std::uintptr_t viewmat_ptr, int viewmat_dt, const std::vector<double>& viewmat_sh,
    std::uintptr_t k_ptr, int k_dt, const std::vector<double>& k_sh,
    int height,
    int width,
    double bg_r,
    double bg_g,
    double bg_b,
    double near_plane,
    double eps2d) {
    const ParsedWasmInputs in = parse_common(
        means_ptr, means_dt, means_sh,
        scales_ptr, scales_dt, scales_sh,
        quats_ptr, quats_dt, quats_sh,
        opacities_ptr, opacities_dt, opacities_sh,
        colors_ptr, colors_dt, colors_sh,
        viewmat_ptr, viewmat_dt, viewmat_sh,
        k_ptr, k_dt, k_sh,
        height, width);

    const std::array<double, 3> bg{bg_r, bg_g, bg_b};
    const auto res = v3d::rasterize_gaussians_3d(
        in.n_gaussians > 0 ? in.means.data() : nullptr,
        in.n_gaussians > 0 ? in.scales.data() : nullptr,
        in.n_gaussians > 0 ? in.quats.data() : nullptr,
        in.n_gaussians > 0 ? in.opacities.data() : nullptr,
        in.n_gaussians > 0 ? in.colors.data() : nullptr,
        in.n_gaussians,
        in.viewmat.data(),
        in.K.data(),
        in.height,
        in.width,
        bg,
        near_plane,
        eps2d);

    std::vector<WasmArray> out;
    out.reserve(4);
    out.push_back(vec_to_3d_f64(res.image, res.height, res.width, 3));
    out.push_back(vec_to_2d_f64(res.depth, res.height, res.width));
    out.push_back(vec_to_2d_f64(res.alpha, res.height, res.width));
    out.push_back(vec_to_1d_i32(res.radii));
    return out;
}

std::vector<WasmArray> vision3d_rasterize_gaussians_3d_backward(
    std::uintptr_t means_ptr, int means_dt, const std::vector<double>& means_sh,
    std::uintptr_t scales_ptr, int scales_dt, const std::vector<double>& scales_sh,
    std::uintptr_t quats_ptr, int quats_dt, const std::vector<double>& quats_sh,
    std::uintptr_t opacities_ptr, int opacities_dt, const std::vector<double>& opacities_sh,
    std::uintptr_t colors_ptr, int colors_dt, const std::vector<double>& colors_sh,
    std::uintptr_t viewmat_ptr, int viewmat_dt, const std::vector<double>& viewmat_sh,
    std::uintptr_t k_ptr, int k_dt, const std::vector<double>& k_sh,
    int height,
    int width,
    std::uintptr_t d_img_ptr, int d_img_dt, const std::vector<double>& d_img_sh, bool has_d_image,
    std::uintptr_t d_depth_ptr, int d_depth_dt, const std::vector<double>& d_depth_sh, bool has_d_depth,
    std::uintptr_t d_alpha_ptr, int d_alpha_dt, const std::vector<double>& d_alpha_sh, bool has_d_alpha,
    double bg_r,
    double bg_g,
    double bg_b,
    double near_plane,
    double eps2d) {
    const ParsedWasmInputs in = parse_common(
        means_ptr, means_dt, means_sh,
        scales_ptr, scales_dt, scales_sh,
        quats_ptr, quats_dt, quats_sh,
        opacities_ptr, opacities_dt, opacities_sh,
        colors_ptr, colors_dt, colors_sh,
        viewmat_ptr, viewmat_dt, viewmat_sh,
        k_ptr, k_dt, k_sh,
        height, width);

    ConstTypedView<double> d_img_v;
    if (has_d_image) {
        const auto iv = WasmInputView::from_wasm_heap(d_img_ptr, d_img_dt, d_img_sh);
        ensure_real(iv, "d_image");
        if (iv.shape.size() != 3 || iv.shape[0] != in.height || iv.shape[1] != in.width || iv.shape[2] != 3) {
            throw std::invalid_argument("d_image must have shape (height, width, 3)");
        }
        d_img_v = view_as_const<double>(iv);
    }

    ConstTypedView<double> d_depth_v;
    if (has_d_depth) {
        const auto dv = WasmInputView::from_wasm_heap(d_depth_ptr, d_depth_dt, d_depth_sh);
        ensure_shape_2d(dv, in.height, in.width, "d_depth");
        d_depth_v = view_as_const<double>(dv);
    }

    ConstTypedView<double> d_alpha_v;
    if (has_d_alpha) {
        const auto av = WasmInputView::from_wasm_heap(d_alpha_ptr, d_alpha_dt, d_alpha_sh);
        ensure_shape_2d(av, in.height, in.width, "d_alpha");
        d_alpha_v = view_as_const<double>(av);
    }

    const std::array<double, 3> bg{bg_r, bg_g, bg_b};
    const auto res = v3d::rasterize_gaussians_3d_backward(
        in.n_gaussians > 0 ? in.means.data() : nullptr,
        in.n_gaussians > 0 ? in.scales.data() : nullptr,
        in.n_gaussians > 0 ? in.quats.data() : nullptr,
        in.n_gaussians > 0 ? in.opacities.data() : nullptr,
        in.n_gaussians > 0 ? in.colors.data() : nullptr,
        in.n_gaussians,
        in.viewmat.data(),
        in.K.data(),
        in.height,
        in.width,
        has_d_image ? d_img_v.data() : nullptr,
        has_d_depth ? d_depth_v.data() : nullptr,
        has_d_alpha ? d_alpha_v.data() : nullptr,
        bg,
        near_plane,
        eps2d);

    std::vector<WasmArray> out;
    out.reserve(5);
    out.push_back(vec_to_2d_f64(res.d_means, in.n_gaussians, 3));
    out.push_back(vec_to_2d_f64(res.d_scales, in.n_gaussians, 3));
    out.push_back(vec_to_2d_f64(res.d_quats, in.n_gaussians, 4));
    out.push_back(vec_to_1d_f64(res.d_opacities));
    out.push_back(vec_to_2d_f64(res.d_colors, in.n_gaussians, 3));
    return out;
}

}  // namespace slimcv::wasm::vision3d_gsplat

EMSCRIPTEN_BINDINGS(slimcv_vision3d_gsplat_ext) {
    using namespace emscripten;
    using namespace slimcv::wasm::vision3d_gsplat;

    function("vision3d_rasterize_gaussians_3d", &vision3d_rasterize_gaussians_3d);
    function("vision3d_rasterize_gaussians_3d_backward", &vision3d_rasterize_gaussians_3d_backward);
}
