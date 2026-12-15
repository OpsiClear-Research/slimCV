#include "wasm_ndarray.hpp"
#include "slimcv/vision3d.hpp"

#include <emscripten/bind.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace slimcv::wasm::vision3d {
namespace v3d = slimcv::vision3d;

struct WasmIcpResult {
    WasmArray transformation;
    double fitness = 0.0;
    double inlier_rmse = 0.0;
    int iterations = 0;
    bool converged = false;
};

namespace {

void ensure_real(const WasmInputView& v, const char* name) {
    if (v.dtype == WasmDType::Complex64 || v.dtype == WasmDType::Complex128) {
        throw std::invalid_argument(std::string(name) + " must have a real numeric dtype");
    }
}

void ensure_points_2d3(const WasmInputView& v, const char* name) {
    ensure_real(v, name);
    if (v.shape.size() != 2 || v.shape[1] != 3) {
        throw std::invalid_argument(std::string(name) + " must have shape (N, 3)");
    }
}

WasmArray vec_to_2d_f64(const std::vector<double>& vec, std::size_t rows, std::size_t cols) {
    WasmArray arr = WasmArray::create<double>({rows, cols});
    if (!vec.empty()) {
        std::memcpy(arr.mut_ptr<double>(), vec.data(), vec.size() * sizeof(double));
    }
    return arr;
}

std::vector<WasmArray> pack_outlier_result(const v3d::OutlierRemovalResult& res) {
    const std::size_t m = res.indices.size();
    WasmArray pts_arr = vec_to_2d_f64(res.points, m, 3);
    WasmArray idx_arr = WasmArray::create<std::int32_t>({m});
    auto* dst = idx_arr.mut_ptr<std::int32_t>();
    for (std::size_t i = 0; i < m; ++i) {
        dst[i] = static_cast<std::int32_t>(res.indices[i]);
    }
    std::vector<WasmArray> out;
    out.reserve(2);
    out.push_back(std::move(pts_arr));
    out.push_back(std::move(idx_arr));
    return out;
}

WasmIcpResult to_wasm_icp_result(const v3d::IcpResult& res) {
    WasmIcpResult out;
    out.transformation = WasmArray::create<double>({std::size_t{4}, std::size_t{4}});
    std::memcpy(out.transformation.mut_ptr<double>(), res.transformation, sizeof(res.transformation));
    out.fitness = res.fitness;
    out.inlier_rmse = res.inlier_rmse;
    out.iterations = static_cast<int>(res.iterations);
    out.converged = res.converged;
    return out;
}

}  // namespace

std::vector<WasmArray> vision3d_voxel_downsample(
    std::uintptr_t pts_ptr, int pts_dt, const std::vector<double>& pts_sh,
    double voxel_size,
    std::uintptr_t nrm_ptr, int nrm_dt, const std::vector<double>& nrm_sh, bool has_normals,
    std::uintptr_t clr_ptr, int clr_dt, const std::vector<double>& clr_sh, bool has_colors) {
    const auto pts_view = WasmInputView::from_wasm_heap(pts_ptr, pts_dt, pts_sh);
    ensure_points_2d3(pts_view, "points");
    const std::size_t n_pts = pts_view.shape[0];
    if (pts_view.n != n_pts * 3) {
        throw std::invalid_argument("points buffer length mismatch");
    }
    const auto pts_vals = view_as_const<double>(pts_view);

    ConstTypedView<double> nrm_vals;
    if (has_normals) {
        const auto nrm_view = WasmInputView::from_wasm_heap(nrm_ptr, nrm_dt, nrm_sh);
        ensure_points_2d3(nrm_view, "normals");
        if (nrm_view.shape[0] != n_pts) {
            throw std::invalid_argument("normals must have the same number of rows as points");
        }
        nrm_vals = view_as_const<double>(nrm_view);
    }

    ConstTypedView<double> clr_vals;
    std::size_t color_dim = 0;
    if (has_colors) {
        const auto clr_view = WasmInputView::from_wasm_heap(clr_ptr, clr_dt, clr_sh);
        ensure_real(clr_view, "colors");
        if (clr_view.shape.size() != 2 || clr_view.shape[1] < 1) {
            throw std::invalid_argument("colors must have shape (N, C) with C >= 1");
        }
        if (clr_view.shape[0] != n_pts) {
            throw std::invalid_argument("colors must have the same number of rows as points");
        }
        color_dim = clr_view.shape[1];
        clr_vals = view_as_const<double>(clr_view);
    }

    const auto res = v3d::voxel_downsample(
        pts_vals.data(), n_pts, voxel_size,
        has_normals ? nrm_vals.data() : nullptr,
        has_colors ? clr_vals.data() : nullptr, color_dim);

    std::vector<WasmArray> out;
    out.reserve(1 + (has_normals ? 1 : 0) + (has_colors ? 1 : 0));
    out.push_back(vec_to_2d_f64(res.points, res.count, 3));
    if (has_normals) {
        out.push_back(vec_to_2d_f64(res.normals, res.count, 3));
    }
    if (has_colors) {
        out.push_back(vec_to_2d_f64(res.colors, res.count, res.color_dim));
    }
    return out;
}

std::vector<WasmArray> vision3d_remove_statistical_outliers(
    std::uintptr_t pts_ptr, int pts_dt, const std::vector<double>& pts_sh,
    int nb_neighbors, double std_ratio) {
    if (nb_neighbors < 1) {
        throw std::invalid_argument("nb_neighbors must be >= 1");
    }
    const auto pts_view = WasmInputView::from_wasm_heap(pts_ptr, pts_dt, pts_sh);
    ensure_points_2d3(pts_view, "points");
    const std::size_t n_pts = pts_view.shape[0];
    const auto pts_vals = view_as_const<double>(pts_view);
    return pack_outlier_result(
        v3d::remove_statistical_outliers(pts_vals.data(), n_pts, static_cast<std::size_t>(nb_neighbors), std_ratio));
}

std::vector<WasmArray> vision3d_remove_radius_outliers(
    std::uintptr_t pts_ptr, int pts_dt, const std::vector<double>& pts_sh,
    int nb_points, double radius) {
    if (nb_points < 0) {
        throw std::invalid_argument("nb_points must be >= 0");
    }
    const auto pts_view = WasmInputView::from_wasm_heap(pts_ptr, pts_dt, pts_sh);
    ensure_points_2d3(pts_view, "points");
    const std::size_t n_pts = pts_view.shape[0];
    const auto pts_vals = view_as_const<double>(pts_view);
    return pack_outlier_result(
        v3d::remove_radius_outliers(pts_vals.data(), n_pts, static_cast<std::size_t>(nb_points), radius));
}

WasmArray vision3d_estimate_normals(
    std::uintptr_t pts_ptr, int pts_dt, const std::vector<double>& pts_sh,
    bool has_radius, double radius,
    int max_nn, bool orient_consistent, int k_mst) {
    if (max_nn < 1) {
        throw std::invalid_argument("max_nn must be >= 1");
    }
    if (k_mst < 1) {
        throw std::invalid_argument("k_mst must be >= 1");
    }
    double r_eff = -1.0;
    if (has_radius) {
        if (!(radius > 0.0) || !std::isfinite(radius)) {
            throw std::invalid_argument("radius must be positive and finite when provided");
        }
        r_eff = radius;
    }
    const auto pts_view = WasmInputView::from_wasm_heap(pts_ptr, pts_dt, pts_sh);
    ensure_points_2d3(pts_view, "points");
    const std::size_t n_pts = pts_view.shape[0];
    const auto pts_vals = view_as_const<double>(pts_view);
    const auto normals = v3d::estimate_normals(
        pts_vals.data(), n_pts, r_eff,
        static_cast<std::size_t>(max_nn),
        orient_consistent,
        static_cast<std::size_t>(k_mst));
    return vec_to_2d_f64(normals, n_pts, 3);
}

WasmIcpResult vision3d_icp_point_to_point(
    std::uintptr_t src_ptr, int src_dt, const std::vector<double>& src_sh,
    std::uintptr_t tgt_ptr, int tgt_dt, const std::vector<double>& tgt_sh,
    std::uintptr_t init_ptr, int init_dt, const std::vector<double>& init_sh, bool has_init,
    double max_correspondence_distance,
    int max_iters,
    double tolerance,
    const std::string& robust_loss_str,
    double robust_scale) {
    if (max_iters < 0) {
        throw std::invalid_argument("max_iters must be >= 0");
    }
    const v3d::RobustLossKind loss_kind = v3d::parse_robust_loss(robust_loss_str);
    const auto src_view = WasmInputView::from_wasm_heap(src_ptr, src_dt, src_sh);
    const auto tgt_view = WasmInputView::from_wasm_heap(tgt_ptr, tgt_dt, tgt_sh);
    ensure_points_2d3(src_view, "source");
    ensure_points_2d3(tgt_view, "target");
    const auto src_vals = view_as_const<double>(src_view);
    const auto tgt_vals = view_as_const<double>(tgt_view);

    ConstTypedView<double> init_vals;
    if (has_init) {
        const auto init_view = WasmInputView::from_wasm_heap(init_ptr, init_dt, init_sh);
        ensure_real(init_view, "init_transform");
        if (init_view.shape.size() != 2 || init_view.shape[0] != 4 || init_view.shape[1] != 4 || init_view.n != 16) {
            throw std::invalid_argument("init_transform must have shape (4, 4)");
        }
        init_vals = view_as_const<double>(init_view);
    }

    const auto res = v3d::icp_point_to_point(
        src_vals.data(), src_view.shape[0],
        tgt_vals.data(), tgt_view.shape[0],
        has_init ? init_vals.data() : nullptr,
        max_correspondence_distance,
        static_cast<std::size_t>(max_iters),
        tolerance, loss_kind, robust_scale);
    return to_wasm_icp_result(res);
}

WasmIcpResult vision3d_icp_point_to_plane(
    std::uintptr_t src_ptr, int src_dt, const std::vector<double>& src_sh,
    std::uintptr_t tgt_ptr, int tgt_dt, const std::vector<double>& tgt_sh,
    std::uintptr_t nrm_ptr, int nrm_dt, const std::vector<double>& nrm_sh,
    std::uintptr_t init_ptr, int init_dt, const std::vector<double>& init_sh, bool has_init,
    double max_correspondence_distance,
    int max_iters,
    double tolerance,
    const std::string& robust_loss_str,
    double robust_scale) {
    if (max_iters < 0) {
        throw std::invalid_argument("max_iters must be >= 0");
    }
    const v3d::RobustLossKind loss_kind = v3d::parse_robust_loss(robust_loss_str);
    const auto src_view = WasmInputView::from_wasm_heap(src_ptr, src_dt, src_sh);
    const auto tgt_view = WasmInputView::from_wasm_heap(tgt_ptr, tgt_dt, tgt_sh);
    const auto nrm_view = WasmInputView::from_wasm_heap(nrm_ptr, nrm_dt, nrm_sh);
    ensure_points_2d3(src_view, "source");
    ensure_points_2d3(tgt_view, "target");
    ensure_points_2d3(nrm_view, "target_normals");
    if (nrm_view.shape[0] != tgt_view.shape[0]) {
        throw std::invalid_argument("target_normals must have the same number of rows as target");
    }
    const auto src_vals = view_as_const<double>(src_view);
    const auto tgt_vals = view_as_const<double>(tgt_view);
    const auto nrm_vals = view_as_const<double>(nrm_view);

    ConstTypedView<double> init_vals;
    if (has_init) {
        const auto init_view = WasmInputView::from_wasm_heap(init_ptr, init_dt, init_sh);
        ensure_real(init_view, "init_transform");
        if (init_view.shape.size() != 2 || init_view.shape[0] != 4 || init_view.shape[1] != 4 || init_view.n != 16) {
            throw std::invalid_argument("init_transform must have shape (4, 4)");
        }
        init_vals = view_as_const<double>(init_view);
    }

    const auto res = v3d::icp_point_to_plane(
        src_vals.data(), src_view.shape[0],
        tgt_vals.data(), tgt_view.shape[0],
        nrm_vals.data(),
        has_init ? init_vals.data() : nullptr,
        max_correspondence_distance,
        static_cast<std::size_t>(max_iters),
        tolerance, loss_kind, robust_scale);
    return to_wasm_icp_result(res);
}

}  // namespace slimcv::wasm::vision3d

EMSCRIPTEN_BINDINGS(slimcv_vision3d) {
    using namespace emscripten;
    using namespace slimcv::wasm::vision3d;

    class_<WasmIcpResult>("vision3d_IcpResult")
        .property("transformation", &WasmIcpResult::transformation)
        .property("fitness", &WasmIcpResult::fitness)
        .property("inlier_rmse", &WasmIcpResult::inlier_rmse)
        .property("iterations", &WasmIcpResult::iterations)
        .property("converged", &WasmIcpResult::converged);

    function("vision3d_voxel_downsample", &vision3d_voxel_downsample);
    function("vision3d_remove_statistical_outliers", &vision3d_remove_statistical_outliers);
    function("vision3d_remove_radius_outliers", &vision3d_remove_radius_outliers);
    function("vision3d_estimate_normals", &vision3d_estimate_normals);
    function("vision3d_icp_point_to_point", &vision3d_icp_point_to_point);
    function("vision3d_icp_point_to_plane", &vision3d_icp_point_to_plane);
}
