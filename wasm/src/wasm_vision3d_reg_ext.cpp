#include "wasm_ndarray.hpp"
#include "slimcv/vision3d_reg.hpp"

#include <emscripten/bind.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace slimcv::wasm::vision3d_reg {
namespace v3d = slimcv::vision3d;

struct WasmRegResult {
    WasmArray transformation;
    double fitness = 0.0;
    double inlier_rmse = 0.0;
    int iterations = 0;
    int correspondence_count = 0;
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

WasmRegResult to_wasm_reg_result(const v3d::RegistrationResult& res) {
    WasmRegResult out;
    out.transformation = WasmArray::create<double>({std::size_t{4}, std::size_t{4}});
    std::memcpy(out.transformation.mut_ptr<double>(), res.transformation, sizeof(res.transformation));
    out.fitness = res.fitness;
    out.inlier_rmse = res.inlier_rmse;
    out.iterations = static_cast<int>(res.iterations);
    out.correspondence_count = static_cast<int>(res.correspondence_count);
    out.converged = res.converged;
    return out;
}

ConstTypedView<double> parse_init_view(
    std::uintptr_t init_ptr,
    int init_dt,
    const std::vector<double>& init_sh) {
    const auto init_view = WasmInputView::from_wasm_heap(init_ptr, init_dt, init_sh);
    ensure_real(init_view, "init");
    if (init_view.shape.size() != 2 || init_view.shape[0] != 4 || init_view.shape[1] != 4 || init_view.n != 16) {
        throw std::invalid_argument("init must have shape (4, 4)");
    }
    return view_as_const<double>(init_view);
}

std::vector<double> parse_colors_view(
    std::uintptr_t clr_ptr,
    int clr_dt,
    const std::vector<double>& clr_sh,
    std::size_t expected_rows,
    const char* name,
    std::size_t& out_dim) {
    const auto view = WasmInputView::from_wasm_heap(clr_ptr, clr_dt, clr_sh);
    ensure_real(view, name);
    if (view.shape.size() != 2 || view.shape[1] < 1) {
        throw std::invalid_argument(std::string(name) + " must have shape (N, C) with C >= 1");
    }
    if (view.shape[0] != expected_rows) {
        throw std::invalid_argument(std::string(name) + " row count must match points");
    }
    out_dim = view.shape[1];
    std::vector<double> vals = copy_cast_real<double>(view.ptr, view.n, view.dtype);
    double scale = 1.0;
    if (view.dtype == WasmDType::UInt8) {
        scale = 1.0 / 255.0;
    } else if (view.dtype == WasmDType::UInt16) {
        scale = 1.0 / 65535.0;
    }
    if (scale != 1.0) {
        for (double& v : vals) {
            v *= scale;
        }
    }
    return vals;
}

}  // namespace

WasmArray vision3d_compute_fpfh(
    std::uintptr_t pts_ptr, int pts_dt, const std::vector<double>& pts_sh,
    std::uintptr_t nrm_ptr, int nrm_dt, const std::vector<double>& nrm_sh,
    double radius,
    int max_nn) {
    if (max_nn < 1) {
        throw std::invalid_argument("max_nn must be >= 1");
    }
    const auto pts_view = WasmInputView::from_wasm_heap(pts_ptr, pts_dt, pts_sh);
    const auto nrm_view = WasmInputView::from_wasm_heap(nrm_ptr, nrm_dt, nrm_sh);
    ensure_points_2d3(pts_view, "points");
    ensure_points_2d3(nrm_view, "normals");
    if (pts_view.shape[0] != nrm_view.shape[0]) {
        throw std::invalid_argument("normals must have the same number of rows as points");
    }

    const auto pts_vals = view_as_const<double>(pts_view);
    const auto nrm_vals = view_as_const<double>(nrm_view);
    const std::size_t n_pts = pts_view.shape[0];
    const auto fpfh = v3d::compute_fpfh(
        pts_vals.data(), nrm_vals.data(), n_pts, radius, static_cast<std::size_t>(max_nn));
    return vec_to_2d_f64(fpfh, n_pts, 33);
}

WasmRegResult vision3d_register_global_ransac(
    std::uintptr_t src_ptr, int src_dt, const std::vector<double>& src_sh,
    std::uintptr_t tgt_ptr, int tgt_dt, const std::vector<double>& tgt_sh,
    std::uintptr_t sf_ptr, int sf_dt, const std::vector<double>& sf_sh,
    std::uintptr_t tf_ptr, int tf_dt, const std::vector<double>& tf_sh,
    double distance_threshold,
    int ransac_n,
    int max_iterations,
    bool mutual_filter,
    double seed) {
    if (ransac_n < 3) {
        throw std::invalid_argument("ransac_n must be >= 3");
    }
    if (max_iterations < 0) {
        throw std::invalid_argument("max_iterations must be >= 0");
    }
    if (!std::isfinite(seed) || seed < 0.0) {
        throw std::invalid_argument("seed must be non-negative and finite");
    }

    const auto src_view = WasmInputView::from_wasm_heap(src_ptr, src_dt, src_sh);
    const auto tgt_view = WasmInputView::from_wasm_heap(tgt_ptr, tgt_dt, tgt_sh);
    const auto sf_view = WasmInputView::from_wasm_heap(sf_ptr, sf_dt, sf_sh);
    const auto tf_view = WasmInputView::from_wasm_heap(tf_ptr, tf_dt, tf_sh);
    ensure_points_2d3(src_view, "source");
    ensure_points_2d3(tgt_view, "target");
    ensure_real(sf_view, "source_fpfh");
    ensure_real(tf_view, "target_fpfh");

    if (sf_view.shape.size() != 2 || sf_view.shape[0] != src_view.shape[0] || sf_view.shape[1] < 1) {
        throw std::invalid_argument("source_fpfh must have shape (Ns, D) with D >= 1");
    }
    if (tf_view.shape.size() != 2 || tf_view.shape[0] != tgt_view.shape[0] || tf_view.shape[1] != sf_view.shape[1]) {
        throw std::invalid_argument("target_fpfh must have shape (Nt, D) matching source_fpfh");
    }

    const auto src_vals = view_as_const<double>(src_view);
    const auto tgt_vals = view_as_const<double>(tgt_view);
    const auto sf_vals = view_as_const<double>(sf_view);
    const auto tf_vals = view_as_const<double>(tf_view);

    const auto res = v3d::register_global_ransac(
        src_vals.data(), src_view.shape[0],
        tgt_vals.data(), tgt_view.shape[0],
        sf_vals.data(), tf_vals.data(), sf_view.shape[1],
        distance_threshold,
        static_cast<std::size_t>(ransac_n),
        static_cast<std::size_t>(max_iterations),
        mutual_filter,
        static_cast<std::uint64_t>(seed));
    return to_wasm_reg_result(res);
}

WasmRegResult vision3d_colored_icp(
    std::uintptr_t src_ptr, int src_dt, const std::vector<double>& src_sh,
    std::uintptr_t tgt_ptr, int tgt_dt, const std::vector<double>& tgt_sh,
    std::uintptr_t sc_ptr, int sc_dt, const std::vector<double>& sc_sh,
    std::uintptr_t tc_ptr, int tc_dt, const std::vector<double>& tc_sh,
    double max_correspondence_distance,
    std::uintptr_t init_ptr, int init_dt, const std::vector<double>& init_sh, bool has_init,
    double lambda_geometric,
    int max_iterations,
    double relative_fitness,
    double relative_rmse,
    std::uintptr_t sn_ptr, int sn_dt, const std::vector<double>& sn_sh, bool has_source_normals,
    std::uintptr_t tn_ptr, int tn_dt, const std::vector<double>& tn_sh, bool has_target_normals) {
    if (max_iterations < 0) {
        throw std::invalid_argument("max_iterations must be >= 0");
    }
    const auto src_view = WasmInputView::from_wasm_heap(src_ptr, src_dt, src_sh);
    const auto tgt_view = WasmInputView::from_wasm_heap(tgt_ptr, tgt_dt, tgt_sh);
    ensure_points_2d3(src_view, "source");
    ensure_points_2d3(tgt_view, "target");

    std::size_t src_cdim = 0;
    std::size_t tgt_cdim = 0;
    const auto sc_vals = parse_colors_view(sc_ptr, sc_dt, sc_sh, src_view.shape[0], "source_colors", src_cdim);
    const auto tc_vals = parse_colors_view(tc_ptr, tc_dt, tc_sh, tgt_view.shape[0], "target_colors", tgt_cdim);

    ConstTypedView<double> init_vals;
    if (has_init) {
        init_vals = parse_init_view(init_ptr, init_dt, init_sh);
    }

    ConstTypedView<double> sn_vals;
    if (has_source_normals) {
        const auto sn_view = WasmInputView::from_wasm_heap(sn_ptr, sn_dt, sn_sh);
        ensure_points_2d3(sn_view, "source_normals");
        if (sn_view.shape[0] != src_view.shape[0]) {
            throw std::invalid_argument("source_normals row count must match source");
        }
        sn_vals = view_as_const<double>(sn_view);
    }

    ConstTypedView<double> tn_vals;
    if (has_target_normals) {
        const auto tn_view = WasmInputView::from_wasm_heap(tn_ptr, tn_dt, tn_sh);
        ensure_points_2d3(tn_view, "target_normals");
        if (tn_view.shape[0] != tgt_view.shape[0]) {
            throw std::invalid_argument("target_normals row count must match target");
        }
        tn_vals = view_as_const<double>(tn_view);
    }

    const auto src_vals = view_as_const<double>(src_view);
    const auto tgt_vals = view_as_const<double>(tgt_view);

    const auto res = v3d::colored_icp(
        src_vals.data(), src_view.shape[0],
        tgt_vals.data(), tgt_view.shape[0],
        sc_vals.data(), src_cdim,
        tc_vals.data(), tgt_cdim,
        max_correspondence_distance,
        has_init ? init_vals.data() : nullptr,
        lambda_geometric,
        static_cast<std::size_t>(max_iterations),
        relative_fitness,
        relative_rmse,
        has_source_normals ? sn_vals.data() : nullptr,
        has_target_normals ? tn_vals.data() : nullptr);
    return to_wasm_reg_result(res);
}

WasmRegResult vision3d_register_ndt(
    std::uintptr_t src_ptr, int src_dt, const std::vector<double>& src_sh,
    std::uintptr_t tgt_ptr, int tgt_dt, const std::vector<double>& tgt_sh,
    double resolution,
    std::uintptr_t init_ptr, int init_dt, const std::vector<double>& init_sh, bool has_init,
    int max_iterations,
    double step_size,
    double outlier_ratio,
    double relative_eps) {
    if (max_iterations < 0) {
        throw std::invalid_argument("max_iterations must be >= 0");
    }
    const auto src_view = WasmInputView::from_wasm_heap(src_ptr, src_dt, src_sh);
    const auto tgt_view = WasmInputView::from_wasm_heap(tgt_ptr, tgt_dt, tgt_sh);
    ensure_points_2d3(src_view, "source");
    ensure_points_2d3(tgt_view, "target");

    ConstTypedView<double> init_vals;
    if (has_init) {
        init_vals = parse_init_view(init_ptr, init_dt, init_sh);
    }

    const auto src_vals = view_as_const<double>(src_view);
    const auto tgt_vals = view_as_const<double>(tgt_view);
    const auto res = v3d::register_ndt(
        src_vals.data(), src_view.shape[0],
        tgt_vals.data(), tgt_view.shape[0],
        resolution,
        has_init ? init_vals.data() : nullptr,
        static_cast<std::size_t>(max_iterations),
        step_size,
        outlier_ratio,
        relative_eps);
    return to_wasm_reg_result(res);
}

}  // namespace slimcv::wasm::vision3d_reg

EMSCRIPTEN_BINDINGS(slimcv_vision3d_reg_ext) {
    using namespace emscripten;
    using namespace slimcv::wasm::vision3d_reg;

    class_<WasmRegResult>("vision3d_RegResult")
        .property("transformation", &WasmRegResult::transformation)
        .property("fitness", &WasmRegResult::fitness)
        .property("inlier_rmse", &WasmRegResult::inlier_rmse)
        .property("iterations", &WasmRegResult::iterations)
        .property("correspondence_count", &WasmRegResult::correspondence_count)
        .property("converged", &WasmRegResult::converged);

    function("vision3d_compute_fpfh", &vision3d_compute_fpfh);
    function("vision3d_register_global_ransac", &vision3d_register_global_ransac);
    function("vision3d_colored_icp", &vision3d_colored_icp);
    function("vision3d_register_ndt", &vision3d_register_ndt);
}
