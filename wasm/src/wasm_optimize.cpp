#include "wasm_ndarray.hpp"

#include "slimcv/optimize.hpp"
#include "slimcv/worker_scope.hpp"

#include <emscripten/bind.h>
#include <emscripten/val.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace slimcv::wasm::optimize {

struct WasmOptResult {
    WasmArray x;
    double cost = 0.0;
    double grad_norm = 0.0;
    int iterations = 0;
    int nfev = 0;
    bool converged = false;
};

struct WasmBaResult {
    WasmArray cam_poses;
    WasmArray points_3d;
    double initial_rmse = 0.0;
    double final_rmse = 0.0;
    double cost = 0.0;
    int iterations = 0;
    bool converged = false;
};

namespace {

std::vector<double> parse_1d_bounds(
    std::uintptr_t ptr, int dt_code, const std::vector<double>& shape_js,
    std::size_t n, double default_val, bool has_bound) {
    if (!has_bound) {
        return std::vector<double>(n, default_val);
    }
    const auto view = WasmInputView::from_wasm_heap(ptr, dt_code, shape_js);
    if (view.shape.size() > 1 || (view.n != 1 && view.n != n)) {
        throw std::invalid_argument("Bound length must be 1 or match x0 length");
    }
    const auto vals = view_as_const<double>(view);
    if (view.n == 1) {
        return std::vector<double>(n, vals[0]);
    }
    return std::vector<double>(vals.begin(), vals.end());
}

emscripten::val make_js_float64(const double* x, std::size_t n) {
    return emscripten::val::global("Float64Array").new_(emscripten::typed_memory_view(n, x));
}

void read_js_doubles(const emscripten::val& arr, double* dst, std::size_t expected_len, const char* msg) {
    const auto vec = emscripten::convertJSArrayToNumberVector<double>(arr);
    if (vec.size() != expected_len) {
        throw std::invalid_argument(msg);
    }
    for (std::size_t i = 0; i < expected_len; ++i) {
        dst[i] = vec[i];
    }
}

WasmOptResult to_wasm_opt_result(const slimcv::optimize::OptResult& res) {
    WasmOptResult out;
    out.x = WasmArray::from_vector(res.x, {res.x.size()});
    out.cost = res.cost;
    out.grad_norm = res.grad_norm;
    out.iterations = static_cast<int>(res.iterations);
    out.nfev = static_cast<int>(res.nfev);
    out.converged = res.converged;
    return out;
}

} // namespace

WasmOptResult optimize_least_squares_js(
    std::uintptr_t x0_ptr, int x0_dt, const std::vector<double>& x0_sh,
    emscripten::val fun_val,
    emscripten::val jac_val,
    bool has_jac,
    std::uintptr_t lb_ptr, int lb_dt, const std::vector<double>& lb_sh, bool has_lb,
    std::uintptr_t ub_ptr, int ub_dt, const std::vector<double>& ub_sh, bool has_ub,
    const std::string& loss_str,
    double f_scale,
    double ftol,
    double xtol,
    double gtol,
    int max_nfev) {
    const auto x0_view = WasmInputView::from_wasm_heap(x0_ptr, x0_dt, x0_sh);
    if (x0_view.shape.size() != 1) {
        throw std::invalid_argument("x0 must be a 1D array");
    }
    const std::size_t n = x0_view.n;
    const auto x0_vals = view_as_const<double>(x0_view);
    std::vector<double> x0_vec(x0_vals.begin(), x0_vals.end());

    const bool has_bounds = has_lb || has_ub;
    std::vector<double> lb, ub;
    if (has_bounds) {
        lb = parse_1d_bounds(lb_ptr, lb_dt, lb_sh, n, -std::numeric_limits<double>::infinity(), has_lb);
        ub = parse_1d_bounds(ub_ptr, ub_dt, ub_sh, n, std::numeric_limits<double>::infinity(), has_ub);
    }

    slimcv::optimize::LmOptions opts;
    opts.loss = slimcv::optimize::parse_robust_loss(loss_str);
    opts.loss_scale = f_scale;
    opts.ftol = ftol;
    opts.xtol = xtol;
    opts.gtol = gtol;
    opts.max_iters = static_cast<std::size_t>(std::max(0, max_nfev));

    std::vector<double> x_probe = x0_vec;
    if (has_bounds) {
        for (std::size_t i = 0; i < n; ++i) {
            x_probe[i] = std::min(std::max(x_probe[i], lb[i]), ub[i]);
        }
    }
    const auto r0_js = fun_val(make_js_float64(x_probe.data(), n));
    const auto r0_vec = emscripten::convertJSArrayToNumberVector<double>(r0_js);
    const std::size_t m = r0_vec.size();

    auto callback = [&fun_val, &jac_val, m, n](const double* x, double* residuals, double* jacobian) {
        emscripten::val js_x = make_js_float64(x, n);
        emscripten::val js_r = fun_val(js_x);
        read_js_doubles(js_r, residuals, m, "fun returned unexpected residual length");
        if (jacobian != nullptr) {
            emscripten::val js_j = jac_val(js_x);
            read_js_doubles(js_j, jacobian, m * n, "jac returned unexpected Jacobian length");
        }
    };

    slimcv::detail::WorkerScope serial_scope(1);
    const auto res = slimcv::optimize::levenberg_marquardt(
        m, n, x0_vec.data(), callback,
        has_bounds ? lb.data() : nullptr,
        has_bounds ? ub.data() : nullptr,
        opts, has_jac);
    return to_wasm_opt_result(res);
}

WasmOptResult optimize_minimize_lbfgs_js(
    std::uintptr_t x0_ptr, int x0_dt, const std::vector<double>& x0_sh,
    emscripten::val fun_val,
    emscripten::val jac_val,
    bool has_separate_jac,
    bool analytic_grad,
    std::uintptr_t lb_ptr, int lb_dt, const std::vector<double>& lb_sh, bool has_lb,
    std::uintptr_t ub_ptr, int ub_dt, const std::vector<double>& ub_sh, bool has_ub,
    int m_hist,
    double gtol,
    double ftol,
    int max_iter) {
    const auto x0_view = WasmInputView::from_wasm_heap(x0_ptr, x0_dt, x0_sh);
    if (x0_view.shape.size() != 1) {
        throw std::invalid_argument("x0 must be a 1D array");
    }
    const std::size_t n = x0_view.n;
    const auto x0_vals = view_as_const<double>(x0_view);
    std::vector<double> x0_vec(x0_vals.begin(), x0_vals.end());

    const bool has_bounds = has_lb || has_ub;
    std::vector<double> lb, ub;
    if (has_bounds) {
        lb = parse_1d_bounds(lb_ptr, lb_dt, lb_sh, n, -std::numeric_limits<double>::infinity(), has_lb);
        ub = parse_1d_bounds(ub_ptr, ub_dt, ub_sh, n, std::numeric_limits<double>::infinity(), has_ub);
    }

    slimcv::optimize::LbfgsOptions opts;
    opts.m = static_cast<std::size_t>(std::max(1, m_hist));
    opts.gtol = gtol;
    opts.ftol = ftol;
    opts.max_iters = static_cast<std::size_t>(std::max(0, max_iter));

    auto callback = [&fun_val, &jac_val, has_separate_jac, n](const double* x, double* grad) -> double {
        emscripten::val js_x = make_js_float64(x, n);
        emscripten::val out = fun_val(js_x);
        if (grad == nullptr) {
            return out.as<double>();
        }
        if (has_separate_jac) {
            const double fval = out.as<double>();
            emscripten::val js_g = jac_val(js_x);
            read_js_doubles(js_g, grad, n, "jac returned unexpected gradient length");
            return fval;
        }
        const double fval = out[0].as<double>();
        read_js_doubles(out[1], grad, n, "fun_and_grad returned unexpected gradient length");
        return fval;
    };

    slimcv::detail::WorkerScope serial_scope(1);
    const auto res = slimcv::optimize::lbfgs_minimize(
        n, x0_vec.data(), callback,
        has_bounds ? lb.data() : nullptr,
        has_bounds ? ub.data() : nullptr,
        opts, analytic_grad);
    return to_wasm_opt_result(res);
}

WasmBaResult optimize_schur_bundle_adjust(
    std::uintptr_t poses_ptr, int poses_dt, const std::vector<double>& poses_sh,
    std::uintptr_t pts_ptr, int pts_dt, const std::vector<double>& pts_sh,
    std::uintptr_t cam_idx_ptr, int cam_idx_dt, const std::vector<double>& cam_idx_sh,
    std::uintptr_t pt_idx_ptr, int pt_idx_dt, const std::vector<double>& pt_idx_sh,
    std::uintptr_t uv_ptr, int uv_dt, const std::vector<double>& uv_sh,
    std::uintptr_t intr_ptr, int intr_dt, const std::vector<double>& intr_sh,
    int fixed_cams,
    const std::string& loss_str,
    double f_scale,
    int max_iters) {
    const auto poses_view = WasmInputView::from_wasm_heap(poses_ptr, poses_dt, poses_sh);
    const auto pts_view = WasmInputView::from_wasm_heap(pts_ptr, pts_dt, pts_sh);
    const auto cam_idx_view = WasmInputView::from_wasm_heap(cam_idx_ptr, cam_idx_dt, cam_idx_sh);
    const auto pt_idx_view = WasmInputView::from_wasm_heap(pt_idx_ptr, pt_idx_dt, pt_idx_sh);
    const auto uv_view = WasmInputView::from_wasm_heap(uv_ptr, uv_dt, uv_sh);
    const auto intr_view = WasmInputView::from_wasm_heap(intr_ptr, intr_dt, intr_sh);

    if (poses_view.shape.size() != 2 || poses_view.shape[1] != 6) {
        throw std::invalid_argument("cam_poses must have shape (n_cams, 6)");
    }
    if (pts_view.shape.size() != 2 || pts_view.shape[1] != 3) {
        throw std::invalid_argument("points_3d must have shape (n_points, 3)");
    }
    if (cam_idx_view.shape.size() != 1 || pt_idx_view.shape.size() != 1 ||
        cam_idx_view.n != pt_idx_view.n) {
        throw std::invalid_argument("obs_cam_idx and obs_pt_idx must be 1D arrays of matching length");
    }
    if (uv_view.shape.size() != 2 || uv_view.shape[1] != 2 || uv_view.shape[0] != cam_idx_view.n) {
        throw std::invalid_argument("obs_uv must have shape (n_obs, 2)");
    }

    const std::size_t n_cams = poses_view.shape[0];
    const std::size_t n_points = pts_view.shape[0];
    const std::size_t n_obs = cam_idx_view.n;

    const auto poses_vals = view_as_const<double>(poses_view);
    const auto pts_vals = view_as_const<double>(pts_view);
    const auto cam_idx_vals = view_as_const<double>(cam_idx_view);
    const auto pt_idx_vals = view_as_const<double>(pt_idx_view);
    const auto uv_vals = view_as_const<double>(uv_view);
    const auto intr_vals = view_as_const<double>(intr_view);

    bool per_cam_intr = false;
    std::vector<slimcv::optimize::BaIntrinsics> intr_vec;
    if (intr_view.shape.size() == 1 && intr_view.shape[0] == 4) {
        intr_vec.push_back({intr_vals[0], intr_vals[1], intr_vals[2], intr_vals[3]});
    } else if (intr_view.shape.size() == 2 &&
               intr_view.shape[0] == n_cams &&
               intr_view.shape[1] == 4) {
        per_cam_intr = true;
        intr_vec.resize(n_cams);
        for (std::size_t c = 0; c < n_cams; ++c) {
            intr_vec[c] = {intr_vals[c * 4 + 0], intr_vals[c * 4 + 1],
                           intr_vals[c * 4 + 2], intr_vals[c * 4 + 3]};
        }
    } else {
        throw std::invalid_argument("intrinsics must have shape (4,) or (n_cams, 4)");
    }

    std::vector<slimcv::optimize::BaObservation> obs_vec(n_obs);
    for (std::size_t k = 0; k < n_obs; ++k) {
        const int c = static_cast<int>(cam_idx_vals[k]);
        const int p = static_cast<int>(pt_idx_vals[k]);
        if (c < 0 || static_cast<std::size_t>(c) >= n_cams) {
            throw std::out_of_range("obs_cam_idx contains out-of-range camera index");
        }
        if (p < 0 || static_cast<std::size_t>(p) >= n_points) {
            throw std::out_of_range("obs_pt_idx contains out-of-range point index");
        }
        obs_vec[k] = {c, p, uv_vals[k * 2 + 0], uv_vals[k * 2 + 1], 1.0};
    }

    slimcv::optimize::BaOptions opts;
    opts.fixed_cams = fixed_cams;
    opts.loss = slimcv::optimize::parse_robust_loss(loss_str);
    opts.loss_scale = f_scale;
    opts.max_iters = static_cast<std::size_t>(std::max(0, max_iters));

    const auto ba_res = slimcv::optimize::schur_ba_solve(
        n_cams, n_points,
        poses_vals.data(), pts_vals.data(),
        obs_vec.data(), n_obs,
        intr_vec.data(), per_cam_intr, opts);

    WasmBaResult out;
    out.cam_poses = WasmArray::from_vector(ba_res.cam_poses, {n_cams, std::size_t{6}});
    out.points_3d = WasmArray::from_vector(ba_res.points_3d, {n_points, std::size_t{3}});
    out.initial_rmse = ba_res.initial_rmse;
    out.final_rmse = ba_res.final_rmse;
    out.cost = ba_res.cost;
    out.iterations = static_cast<int>(ba_res.iterations);
    out.converged = ba_res.converged;
    return out;
}

} // namespace slimcv::wasm::optimize

EMSCRIPTEN_BINDINGS(slimcv_optimize) {
    using namespace emscripten;
    using namespace slimcv::wasm::optimize;

    class_<WasmOptResult>("optimize_OptResult")
        .property("x", &WasmOptResult::x)
        .property("cost", &WasmOptResult::cost)
        .property("grad_norm", &WasmOptResult::grad_norm)
        .property("iterations", &WasmOptResult::iterations)
        .property("nfev", &WasmOptResult::nfev)
        .property("converged", &WasmOptResult::converged);

    class_<WasmBaResult>("optimize_BaResult")
        .property("cam_poses", &WasmBaResult::cam_poses)
        .property("points_3d", &WasmBaResult::points_3d)
        .property("initial_rmse", &WasmBaResult::initial_rmse)
        .property("final_rmse", &WasmBaResult::final_rmse)
        .property("cost", &WasmBaResult::cost)
        .property("iterations", &WasmBaResult::iterations)
        .property("converged", &WasmBaResult::converged);

    function("optimize_least_squares_js", &optimize_least_squares_js);
    function("optimize_minimize_lbfgs_js", &optimize_minimize_lbfgs_js);
    function("optimize_schur_bundle_adjust", &optimize_schur_bundle_adjust);
}
