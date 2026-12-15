#include "wasm_ndarray.hpp"
#include "slimcv/vision3d_recon.hpp"

#include <emscripten/bind.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace slimcv::wasm::vision3d_recon {
namespace v3d = slimcv::vision3d;

namespace {

void ensure_real(const WasmInputView& v, const char* name) {
    if (v.dtype == WasmDType::Complex64 || v.dtype == WasmDType::Complex128) {
        throw std::invalid_argument(std::string(name) + " must have a real numeric dtype");
    }
}

void ensure_nx3(const WasmInputView& v, const char* name) {
    ensure_real(v, name);
    if (v.shape.size() != 2 || v.shape[1] != 3) {
        throw std::invalid_argument(std::string(name) + " must have shape (N, 3)");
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

WasmArray vec_to_2d_i32(const std::vector<std::int64_t>& vec, std::size_t rows, std::size_t cols) {
    WasmArray arr = WasmArray::create<std::int32_t>({rows, cols});
    auto* dst = arr.mut_ptr<std::int32_t>();
    for (std::size_t i = 0; i < vec.size(); ++i) {
        dst[i] = static_cast<std::int32_t>(vec[i]);
    }
    return arr;
}

}  // namespace

std::vector<WasmArray> vision3d_poisson_surface_reconstruction(
    std::uintptr_t pts_ptr, int pts_dt, const std::vector<double>& pts_sh,
    std::uintptr_t nrm_ptr, int nrm_dt, const std::vector<double>& nrm_sh,
    int depth,
    double point_weight,
    double scale) {
    const auto pts_view = WasmInputView::from_wasm_heap(pts_ptr, pts_dt, pts_sh);
    const auto nrm_view = WasmInputView::from_wasm_heap(nrm_ptr, nrm_dt, nrm_sh);
    ensure_nx3(pts_view, "points");
    ensure_nx3(nrm_view, "normals");
    if (pts_view.shape[0] != nrm_view.shape[0]) {
        throw std::invalid_argument("normals must have the same number of rows as points");
    }

    const auto pts_vals = copy_cast_real<double>(pts_view.ptr, pts_view.n, pts_view.dtype);
    const auto nrm_vals = copy_cast_real<double>(nrm_view.ptr, nrm_view.n, nrm_view.dtype);
    const auto res = v3d::poisson_surface_reconstruction(
        pts_vals.data(), pts_view.shape[0], nrm_vals.data(),
        depth, point_weight, scale);

    const std::size_t nv = res.vertices.size() / 3;
    const std::size_t nf = res.faces.size() / 3;
    std::vector<WasmArray> out;
    out.reserve(3);
    out.push_back(vec_to_2d_f64(res.vertices, nv, 3));
    out.push_back(vec_to_2d_i32(res.faces, nf, 3));
    out.push_back(vec_to_1d_f64(res.densities));
    return out;
}

std::vector<WasmArray> vision3d_ball_pivoting_mesh(
    std::uintptr_t pts_ptr, int pts_dt, const std::vector<double>& pts_sh,
    std::uintptr_t nrm_ptr, int nrm_dt, const std::vector<double>& nrm_sh,
    std::uintptr_t rad_ptr, int rad_dt, const std::vector<double>& rad_sh) {
    const auto pts_view = WasmInputView::from_wasm_heap(pts_ptr, pts_dt, pts_sh);
    const auto nrm_view = WasmInputView::from_wasm_heap(nrm_ptr, nrm_dt, nrm_sh);
    const auto rad_view = WasmInputView::from_wasm_heap(rad_ptr, rad_dt, rad_sh);
    ensure_nx3(pts_view, "points");
    ensure_nx3(nrm_view, "normals");
    ensure_real(rad_view, "radii");
    if (pts_view.shape[0] != nrm_view.shape[0]) {
        throw std::invalid_argument("normals must have the same number of rows as points");
    }
    if (rad_view.shape.size() != 1 || rad_view.shape[0] < 1) {
        throw std::invalid_argument("radii must be a non-empty 1D array");
    }

    const auto pts_vals = copy_cast_real<double>(pts_view.ptr, pts_view.n, pts_view.dtype);
    const auto nrm_vals = copy_cast_real<double>(nrm_view.ptr, nrm_view.n, nrm_view.dtype);
    const auto rad_vals = copy_cast_real<double>(rad_view.ptr, rad_view.n, rad_view.dtype);

    const auto res = v3d::ball_pivoting_mesh(
        pts_vals.data(), pts_view.shape[0], nrm_vals.data(),
        rad_vals.data(), rad_view.shape[0]);

    const std::size_t nv = res.vertices.size() / 3;
    const std::size_t nf = res.faces.size() / 3;
    std::vector<WasmArray> out;
    out.reserve(2);
    out.push_back(vec_to_2d_f64(res.vertices, nv, 3));
    out.push_back(vec_to_2d_i32(res.faces, nf, 3));
    return out;
}

std::vector<WasmArray> vision3d_patchmatch_mvs(
    std::uintptr_t imgs_ptr, int imgs_dt, const std::vector<double>& imgs_sh,
    std::uintptr_t k_ptr, int k_dt, const std::vector<double>& k_sh,
    std::uintptr_t p_ptr, int p_dt, const std::vector<double>& p_sh,
    double depth_min,
    double depth_max,
    int ref_index,
    int window_radius,
    int iterations,
    bool geometric_consistency) {
    const auto iv = WasmInputView::from_wasm_heap(imgs_ptr, imgs_dt, imgs_sh);
    const auto kv = WasmInputView::from_wasm_heap(k_ptr, k_dt, k_sh);
    const auto pv = WasmInputView::from_wasm_heap(p_ptr, p_dt, p_sh);
    ensure_real(iv, "images");
    ensure_real(kv, "intrinsics");
    ensure_real(pv, "poses");

    if (iv.shape.size() != 3 && iv.shape.size() != 4) {
        throw std::invalid_argument("images must have shape (M, H, W) or (M, H, W, C)");
    }
    const std::size_t m = iv.shape[0];
    const std::size_t h = iv.shape[1];
    const std::size_t w = iv.shape[2];
    const std::size_t ch = (iv.shape.size() == 4) ? iv.shape[3] : 1;
    if (m < 2 || h == 0 || w == 0 || ch == 0) {
        throw std::invalid_argument("images must have M >= 2 and non-zero H, W, C");
    }
    if (ref_index < 0 || static_cast<std::size_t>(ref_index) >= m) {
        throw std::invalid_argument("ref_index out of range");
    }
    if (kv.shape.size() != 3 || kv.shape[0] != m || kv.shape[1] != 3 || kv.shape[2] != 3) {
        throw std::invalid_argument("intrinsics must have shape (M, 3, 3)");
    }
    if (pv.shape.size() != 3 || pv.shape[0] != m || pv.shape[1] != 4 || pv.shape[2] != 4) {
        throw std::invalid_argument("poses must have shape (M, 4, 4)");
    }

    const auto raw_vals = copy_cast_real<double>(iv.ptr, iv.n, iv.dtype);
    const auto k_vals = copy_cast_real<double>(kv.ptr, kv.n, kv.dtype);
    const auto p_vals = copy_cast_real<double>(pv.ptr, pv.n, pv.dtype);

    double scale = 1.0;
    if (iv.dtype == WasmDType::UInt8) {
        scale = 1.0 / 255.0;
    } else if (iv.dtype == WasmDType::UInt16) {
        scale = 1.0 / 65535.0;
    }

    const std::size_t npix = h * w;
    std::vector<double> gray_all(m * npix);
    std::vector<v3d::MvsImageView> views(m);
    for (std::size_t vi = 0; vi < m; ++vi) {
        const double* src = raw_vals.data() + vi * npix * ch;
        double* dst = gray_all.data() + vi * npix;
        if (ch == 1) {
            for (std::size_t i = 0; i < npix; ++i) {
                const double val = src[i] * scale;
                if (!std::isfinite(val)) throw std::invalid_argument("images must be finite");
                dst[i] = val;
            }
        } else if (ch >= 3) {
            for (std::size_t i = 0; i < npix; ++i) {
                const double r = src[i * ch + 0] * scale;
                const double g = src[i * ch + 1] * scale;
                const double b = src[i * ch + 2] * scale;
                if (!std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b)) {
                    throw std::invalid_argument("images must be finite");
                }
                dst[i] = 0.299 * r + 0.587 * g + 0.114 * b;
            }
        } else {
            for (std::size_t i = 0; i < npix; ++i) {
                const double c0 = src[i * 2 + 0] * scale;
                const double c1 = src[i * 2 + 1] * scale;
                if (!std::isfinite(c0) || !std::isfinite(c1)) {
                    throw std::invalid_argument("images must be finite");
                }
                dst[i] = 0.5 * (c0 + c1);
            }
        }
        views[vi] = v3d::MvsImageView{dst, h, w};
    }

    const auto res = v3d::patchmatch_mvs(
        views, k_vals.data(), p_vals.data(),
        depth_min, depth_max,
        static_cast<std::size_t>(ref_index),
        window_radius, iterations, geometric_consistency);

    std::vector<WasmArray> out;
    out.reserve(3);
    out.push_back(vec_to_2d_f64(res.depth, res.height, res.width));
    out.push_back(vec_to_3d_f64(res.normals, res.height, res.width, 3));
    out.push_back(vec_to_2d_f64(res.confidence, res.height, res.width));
    return out;
}

}  // namespace slimcv::wasm::vision3d_recon

EMSCRIPTEN_BINDINGS(slimcv_vision3d_recon_ext) {
    using namespace emscripten;
    using namespace slimcv::wasm::vision3d_recon;

    function("vision3d_poisson_surface_reconstruction", &vision3d_poisson_surface_reconstruction);
    function("vision3d_ball_pivoting_mesh", &vision3d_ball_pivoting_mesh);
    function("vision3d_patchmatch_mvs", &vision3d_patchmatch_mvs);
}
