#include "bind_api_common.hpp"

#include "slimcv/optimize.hpp"
#include "slimcv/worker_scope.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace nb = nanobind;
namespace b = slimcv::bindings;
using namespace nb::literals;

namespace {

struct PyOptResult {
    nb::object x;
    double cost = 0.0;
    double grad_norm = 0.0;
    std::size_t iterations = 0;
    std::size_t nfev = 0;
    bool converged = false;
};

struct PyBaResult {
    nb::object cam_poses;
    nb::object points_3d;
    double initial_rmse = 0.0;
    double final_rmse = 0.0;
    double cost = 0.0;
    std::size_t iterations = 0;
    bool converged = false;
};

nb::object vec_to_1d_ndarray(const std::vector<double>& v) {
    auto out = b::alloc_c_array<double>({static_cast<Py_ssize_t>(v.size())});
    if (!v.empty()) {
        std::memcpy(out.mutable_data(), v.data(), v.size() * sizeof(double));
    }
    return nb::cast<nb::object>(out);
}

nb::object vec_to_2d_ndarray(const std::vector<double>& v, Py_ssize_t rows, Py_ssize_t cols) {
    auto out = b::alloc_c_array<double>({rows, cols});
    if (!v.empty()) {
        std::memcpy(out.mutable_data(), v.data(), v.size() * sizeof(double));
    }
    return nb::cast<nb::object>(out);
}

PyOptResult make_py_opt_result(const slimcv::optimize::OptResult& res) {
    PyOptResult out;
    out.x = vec_to_1d_ndarray(res.x);
    out.cost = res.cost;
    out.grad_norm = res.grad_norm;
    out.iterations = res.iterations;
    out.nfev = res.nfev;
    out.converged = res.converged;
    return out;
}

void parse_bound_component(
    nb::handle obj, std::size_t n, double default_val, std::vector<double>& out) {
    if (obj.is_none()) {
        out.assign(n, default_val);
        return;
    }
    auto arr = b::as_c_array<double>(obj, true, "bounds must be numeric");
    if (arr.ndim() == 0 || (arr.ndim() == 1 && static_cast<std::size_t>(arr.shape(0)) == 1)) {
        const double val = arr.data()[0];
        out.assign(n, val);
        return;
    }
    if (arr.ndim() != 1 || static_cast<std::size_t>(arr.shape(0)) != n) {
        throw nb::value_error("bound array length must match x0 length");
    }
    out.assign(arr.data(), arr.data() + n);
}

void parse_bounds(
    nb::handle bounds_obj, std::size_t n,
    std::vector<double>& lb, std::vector<double>& ub, bool& has_bounds) {
    if (bounds_obj.is_none()) {
        has_bounds = false;
        return;
    }
    if (!PySequence_Check(bounds_obj.ptr()) || nb::len(bounds_obj) != 2) {
        throw nb::value_error("bounds must be None or a 2-tuple (lb, ub)");
    }
    nb::object lb_obj = nb::steal<nb::object>(PySequence_GetItem(bounds_obj.ptr(), 0));
    nb::object ub_obj = nb::steal<nb::object>(PySequence_GetItem(bounds_obj.ptr(), 1));
    if (!lb_obj || !ub_obj) throw nb::python_error();
    parse_bound_component(lb_obj, n, -std::numeric_limits<double>::infinity(), lb);
    parse_bound_component(ub_obj, n, std::numeric_limits<double>::infinity(), ub);
    for (std::size_t i = 0; i < n; ++i) {
        if (std::isnan(lb[i]) || std::isnan(ub[i]) || lb[i] > ub[i]) {
            throw nb::value_error("invalid bounds: lower bound exceeds upper bound or contains NaN");
        }
    }
    has_bounds = true;
}

nb::object make_x_ndarray(const double* x, std::size_t n) {
    auto arr = b::alloc_c_array<double>({static_cast<Py_ssize_t>(n)});
    if (n > 0) {
        std::memcpy(arr.mutable_data(), x, n * sizeof(double));
    }
    return arr;
}

void copy_1d_or_scalar(nb::handle obj, double* dst, std::size_t expected_len, const char* err_msg) {
    auto arr = b::as_c_array<double>(obj, true, err_msg);
    if (arr.ndim() == 0 && expected_len == 1) {
        dst[0] = arr.data()[0];
        return;
    }
    if (arr.ndim() != 1 || static_cast<std::size_t>(arr.shape(0)) != expected_len) {
        throw nb::value_error(err_msg);
    }
    if (expected_len > 0) {
        std::memcpy(dst, arr.data(), expected_len * sizeof(double));
    }
}

PyOptResult py_least_squares(
    nb::object fun,
    nb::handle x0_obj,
    nb::object jac_obj,
    nb::object bounds_obj,
    const std::string& loss_str,
    double f_scale,
    double ftol,
    double xtol,
    double gtol,
    std::size_t max_nfev) {
    if (!PyCallable_Check(fun.ptr())) {
        throw nb::type_error("fun must be callable");
    }
    auto x0_arr = b::as_c_array<double>(x0_obj, true, "x0 must be a 1D numeric array");
    if (x0_arr.ndim() != 1) {
        throw nb::value_error("x0 must be a 1D array");
    }
    const std::size_t n = static_cast<std::size_t>(x0_arr.shape(0));
    std::vector<double> x0_vec(x0_arr.data(), x0_arr.data() + n);

    std::vector<double> lb, ub;
    bool has_bounds = false;
    parse_bounds(bounds_obj, n, lb, ub, has_bounds);

    bool analytic_jac = false;
    if (jac_obj.is_none()) {
        analytic_jac = false;
    } else if (PyUnicode_Check(jac_obj.ptr())) {
        const auto mode = nb::cast<std::string>(jac_obj);
        if (mode != "2-point" && mode != "3-point") {
            throw nb::value_error("jac string must be '2-point' or '3-point'");
        }
        analytic_jac = false;
    } else if (PyCallable_Check(jac_obj.ptr())) {
        analytic_jac = true;
    } else {
        throw nb::type_error("jac must be None, '2-point', '3-point', or callable");
    }

    slimcv::optimize::LmOptions opts;
    opts.loss = slimcv::optimize::parse_robust_loss(loss_str);
    opts.loss_scale = f_scale;
    opts.ftol = ftol;
    opts.xtol = xtol;
    opts.gtol = gtol;
    opts.max_iters = max_nfev;

    // Probe initial residual length m.
    std::vector<double> x_init_clamped = x0_vec;
    if (has_bounds) {
        for (std::size_t i = 0; i < n; ++i) {
            x_init_clamped[i] = std::min(std::max(x_init_clamped[i], lb[i]), ub[i]);
        }
    }
    nb::object r0_obj = fun(make_x_ndarray(x_init_clamped.data(), n));
    auto r0_arr = b::as_c_array<double>(r0_obj, true, "fun must return a numeric 1D array");
    if (r0_arr.ndim() > 1) {
        throw nb::value_error("fun must return a scalar or 1D array");
    }
    const std::size_t m = r0_arr.ndim() == 0 ? std::size_t{1} : static_cast<std::size_t>(r0_arr.shape(0));

    auto callback = [&fun, &jac_obj, m, n](const double* x, double* residuals, double* jacobian) {
        nb::object x_py = make_x_ndarray(x, n);
        nb::object r_py = fun(x_py);
        copy_1d_or_scalar(r_py, residuals, m, "fun returned residual array with unexpected shape");
        if (jacobian != nullptr) {
            nb::object j_py = jac_obj(x_py);
            auto j_arr = b::as_c_array<double>(j_py, true, "jac must return a 2D numeric array");
            if (m == 1 && j_arr.ndim() == 1 && static_cast<std::size_t>(j_arr.shape(0)) == n) {
                std::memcpy(jacobian, j_arr.data(), n * sizeof(double));
            } else if (j_arr.ndim() == 2 &&
                       static_cast<std::size_t>(j_arr.shape(0)) == m &&
                       static_cast<std::size_t>(j_arr.shape(1)) == n) {
                if (m * n > 0) {
                    std::memcpy(jacobian, j_arr.data(), m * n * sizeof(double));
                }
            } else {
                throw nb::value_error("jac returned array with unexpected shape");
            }
        }
    };

    slimcv::detail::WorkerScope serial_scope(1);
    const auto res = slimcv::optimize::levenberg_marquardt(
        m, n, x0_vec.data(), callback,
        has_bounds ? lb.data() : nullptr,
        has_bounds ? ub.data() : nullptr,
        opts, analytic_jac);
    return make_py_opt_result(res);
}

PyOptResult py_minimize_lbfgs(
    nb::object fun_and_grad,
    nb::handle x0_obj,
    nb::object bounds_obj,
    std::size_t m,
    double gtol,
    std::size_t max_iter,
    nb::object jac_obj,
    double ftol) {
    if (!PyCallable_Check(fun_and_grad.ptr())) {
        throw nb::type_error("fun_and_grad must be callable");
    }
    auto x0_arr = b::as_c_array<double>(x0_obj, true, "x0 must be a 1D numeric array");
    if (x0_arr.ndim() != 1) {
        throw nb::value_error("x0 must be a 1D array");
    }
    const std::size_t n = static_cast<std::size_t>(x0_arr.shape(0));
    // The solver snapshots x0 before invoking the objective. Only bounds
    // conversion can call Python and change the array before that snapshot.
    std::vector<double> bounded_x0;
    if (!bounds_obj.is_none()) bounded_x0.assign(x0_arr.data(), x0_arr.data() + n);

    std::vector<double> lb, ub;
    bool has_bounds = false;
    parse_bounds(bounds_obj, n, lb, ub, has_bounds);

    bool analytic_grad = true;
    bool separate_jac = false;
    if (PyBool_Check(jac_obj.ptr())) {
        analytic_grad = nb::cast<bool>(jac_obj);
    } else if (PyCallable_Check(jac_obj.ptr())) {
        analytic_grad = true;
        separate_jac = true;
    } else {
        throw nb::type_error("jac must be a bool or callable");
    }

    slimcv::optimize::LbfgsOptions opts;
    opts.m = m;
    opts.gtol = gtol;
    opts.ftol = ftol;
    opts.max_iters = max_iter;

    auto callback = [&fun_and_grad, &jac_obj, separate_jac, n](const double* x, double* grad) -> double {
        nb::object x_py = make_x_ndarray(x, n);
        nb::object out = fun_and_grad(x_py);
        if (grad == nullptr) {
            return nb::cast<double>(out);
        }
        if (separate_jac) {
            const double fval = nb::cast<double>(out);
            nb::object g_py = jac_obj(x_py);
            copy_1d_or_scalar(g_py, grad, n, "jac returned gradient with unexpected shape");
            return fval;
        }
        if (PyTuple_CheckExact(out.ptr()) && PyTuple_GET_SIZE(out.ptr()) == 2) {
            // The immutable tuple owns both members until the copy completes.
            const double fval = nb::cast<double>(nb::handle(PyTuple_GET_ITEM(out.ptr(), 0)));
            copy_1d_or_scalar(nb::handle(PyTuple_GET_ITEM(out.ptr(), 1)), grad, n,
                              "fun_and_grad gradient has unexpected shape");
            return fval;
        }
        if (!PySequence_Check(out.ptr()) || nb::len(out) != 2) {
            throw nb::value_error("fun_and_grad must return a (value, grad) 2-tuple");
        }
        nb::object f_obj = nb::steal<nb::object>(PySequence_GetItem(out.ptr(), 0));
        nb::object g_obj = nb::steal<nb::object>(PySequence_GetItem(out.ptr(), 1));
        if (!f_obj || !g_obj) throw nb::python_error();
        const double fval = nb::cast<double>(f_obj);
        copy_1d_or_scalar(g_obj, grad, n, "fun_and_grad gradient has unexpected shape");
        return fval;
    };

    slimcv::detail::WorkerScope serial_scope(1);
    const auto res = slimcv::optimize::lbfgs_minimize(
        n, has_bounds ? bounded_x0.data() : x0_arr.data(), callback,
        has_bounds ? lb.data() : nullptr,
        has_bounds ? ub.data() : nullptr,
        opts, analytic_grad);
    return make_py_opt_result(res);
}

PyBaResult py_schur_bundle_adjust(
    nb::handle cam_poses_obj,
    nb::handle points_3d_obj,
    nb::handle obs_cam_idx_obj,
    nb::handle obs_pt_idx_obj,
    nb::handle obs_uv_obj,
    nb::handle intrinsics_obj,
    int fixed_cams,
    const std::string& loss_str,
    double f_scale,
    std::size_t max_iters) {
    auto poses_arr = b::as_c_array<double>(cam_poses_obj, true, "cam_poses must be numeric");
    auto pts_arr = b::as_c_array<double>(points_3d_obj, true, "points_3d must be numeric");
    auto cam_idx_arr = b::as_c_array<std::int64_t>(obs_cam_idx_obj, true, "obs_cam_idx must be integer");
    auto pt_idx_arr = b::as_c_array<std::int64_t>(obs_pt_idx_obj, true, "obs_pt_idx must be integer");
    auto uv_arr = b::as_c_array<double>(obs_uv_obj, true, "obs_uv must be numeric");
    auto intr_arr = b::as_c_array<double>(intrinsics_obj, true, "intrinsics must be numeric");

    if (poses_arr.ndim() != 2 || poses_arr.shape(1) != 6) {
        throw nb::value_error("cam_poses must have shape (n_cams, 6)");
    }
    if (pts_arr.ndim() != 2 || pts_arr.shape(1) != 3) {
        throw nb::value_error("points_3d must have shape (n_points, 3)");
    }
    if (cam_idx_arr.ndim() != 1 || pt_idx_arr.ndim() != 1 ||
        cam_idx_arr.shape(0) != pt_idx_arr.shape(0)) {
        throw nb::value_error("obs_cam_idx and obs_pt_idx must be 1D arrays of matching length");
    }
    if (uv_arr.ndim() != 2 || uv_arr.shape(1) != 2 ||
        uv_arr.shape(0) != cam_idx_arr.shape(0)) {
        throw nb::value_error("obs_uv must have shape (n_obs, 2)");
    }

    const std::size_t n_cams = static_cast<std::size_t>(poses_arr.shape(0));
    const std::size_t n_points = static_cast<std::size_t>(pts_arr.shape(0));
    const std::size_t n_obs = static_cast<std::size_t>(cam_idx_arr.shape(0));

    bool per_cam_intr = false;
    std::vector<slimcv::optimize::BaIntrinsics> intr_vec;
    if (intr_arr.ndim() == 1 && intr_arr.shape(0) == 4) {
        const double* p = intr_arr.data();
        intr_vec.push_back({p[0], p[1], p[2], p[3]});
    } else if (intr_arr.ndim() == 2 &&
               static_cast<std::size_t>(intr_arr.shape(0)) == n_cams &&
               intr_arr.shape(1) == 4) {
        per_cam_intr = true;
        intr_vec.resize(n_cams);
        const double* p = intr_arr.data();
        for (std::size_t c = 0; c < n_cams; ++c) {
            intr_vec[c] = {p[c * 4 + 0], p[c * 4 + 1], p[c * 4 + 2], p[c * 4 + 3]};
        }
    } else {
        throw nb::value_error("intrinsics must have shape (4,) or (n_cams, 4)");
    }

    std::vector<double> poses_vec(poses_arr.data(), poses_arr.data() + n_cams * 6);
    std::vector<double> pts_vec(pts_arr.data(), pts_arr.data() + n_points * 3);
    std::vector<slimcv::optimize::BaObservation> obs_vec(n_obs);
    const std::int64_t* c_ptr = cam_idx_arr.data();
    const std::int64_t* p_ptr = pt_idx_arr.data();
    const double* uv_ptr = uv_arr.data();
    for (std::size_t k = 0; k < n_obs; ++k) {
        if (c_ptr[k] < 0 || static_cast<std::size_t>(c_ptr[k]) >= n_cams) {
            throw nb::value_error("obs_cam_idx contains out-of-range camera index");
        }
        if (p_ptr[k] < 0 || static_cast<std::size_t>(p_ptr[k]) >= n_points) {
            throw nb::value_error("obs_pt_idx contains out-of-range point index");
        }
        obs_vec[k] = {
            static_cast<int>(c_ptr[k]),
            static_cast<int>(p_ptr[k]),
            uv_ptr[k * 2 + 0],
            uv_ptr[k * 2 + 1],
            1.0,
        };
    }

    slimcv::optimize::BaOptions opts;
    opts.fixed_cams = fixed_cams;
    opts.loss = slimcv::optimize::parse_robust_loss(loss_str);
    opts.loss_scale = f_scale;
    opts.max_iters = max_iters;

    slimcv::optimize::BaResult ba_res;
    {
        nb::gil_scoped_release release;
        ba_res = slimcv::optimize::schur_ba_solve(
            n_cams, n_points,
            poses_vec.data(), pts_vec.data(),
            obs_vec.data(), n_obs,
            intr_vec.data(), per_cam_intr, opts);
    }

    PyBaResult out;
    out.cam_poses = vec_to_2d_ndarray(ba_res.cam_poses, static_cast<Py_ssize_t>(n_cams), 6);
    out.points_3d = vec_to_2d_ndarray(ba_res.points_3d, static_cast<Py_ssize_t>(n_points), 3);
    out.initial_rmse = ba_res.initial_rmse;
    out.final_rmse = ba_res.final_rmse;
    out.cost = ba_res.cost;
    out.iterations = ba_res.iterations;
    out.converged = ba_res.converged;
    return out;
}

} // namespace

void bind_api_optimize(nb::module_& m) {
    nb::module_ sub = m.def_submodule("optimize", "Multivariate nonlinear optimization and bundle adjustment");

    nb::class_<PyOptResult>(sub, "OptimizeResult")
        .def_ro("x", &PyOptResult::x)
        .def_ro("cost", &PyOptResult::cost)
        .def_ro("grad_norm", &PyOptResult::grad_norm)
        .def_ro("iterations", &PyOptResult::iterations)
        .def_ro("nit", &PyOptResult::iterations)
        .def_ro("nfev", &PyOptResult::nfev)
        .def_ro("converged", &PyOptResult::converged)
        .def_ro("success", &PyOptResult::converged)
        .def("__getitem__", [](const PyOptResult& self, const std::string& key) -> nb::object {
            if (key == "x") return self.x;
            if (key == "cost") return nb::cast(self.cost);
            if (key == "grad_norm") return nb::cast(self.grad_norm);
            if (key == "iterations" || key == "nit") return nb::cast(self.iterations);
            if (key == "nfev") return nb::cast(self.nfev);
            if (key == "converged" || key == "success") return nb::cast(self.converged);
            throw nb::key_error(("Unknown OptimizeResult field: " + key).c_str());
        });

    nb::class_<PyBaResult>(sub, "BundleAdjustResult")
        .def_ro("cam_poses", &PyBaResult::cam_poses)
        .def_ro("points_3d", &PyBaResult::points_3d)
        .def_ro("initial_rmse", &PyBaResult::initial_rmse)
        .def_ro("final_rmse", &PyBaResult::final_rmse)
        .def_ro("cost", &PyBaResult::cost)
        .def_ro("iterations", &PyBaResult::iterations)
        .def_ro("nit", &PyBaResult::iterations)
        .def_ro("converged", &PyBaResult::converged)
        .def_ro("success", &PyBaResult::converged)
        .def("__getitem__", [](const PyBaResult& self, const std::string& key) -> nb::object {
            if (key == "cam_poses") return self.cam_poses;
            if (key == "points_3d") return self.points_3d;
            if (key == "initial_rmse") return nb::cast(self.initial_rmse);
            if (key == "final_rmse") return nb::cast(self.final_rmse);
            if (key == "cost") return nb::cast(self.cost);
            if (key == "iterations" || key == "nit") return nb::cast(self.iterations);
            if (key == "converged" || key == "success") return nb::cast(self.converged);
            throw nb::key_error(("Unknown BundleAdjustResult field: " + key).c_str());
        });

    sub.def(
        "least_squares",
        &py_least_squares,
        "fun"_a,
        "x0"_a,
        "jac"_a = nb::none(),
        "bounds"_a = nb::none(),
        "loss"_a = "linear",
        "f_scale"_a = 1.0,
        "ftol"_a = 1e-10,
        "xtol"_a = 1e-10,
        "gtol"_a = 1e-10,
        "max_nfev"_a = 200);

    sub.def(
        "minimize_lbfgs",
        &py_minimize_lbfgs,
        "fun_and_grad"_a,
        "x0"_a,
        "bounds"_a = nb::none(),
        "m"_a = 10,
        "gtol"_a = 1e-8,
        "max_iter"_a = 200,
        "jac"_a = true,
        "ftol"_a = 1e-12);

    sub.def(
        "schur_bundle_adjust",
        &py_schur_bundle_adjust,
        "cam_poses"_a,
        "points_3d"_a,
        "obs_cam_idx"_a,
        "obs_pt_idx"_a,
        "obs_uv"_a,
        "intrinsics"_a,
        nb::kw_only(),
        "fixed_cams"_a = 1,
        "loss"_a = "huber",
        "f_scale"_a = 1.0,
        "max_iters"_a = 50);

    nb::list all;
    for (auto name : {"OptimizeResult", "BundleAdjustResult", "least_squares", "minimize_lbfgs", "schur_bundle_adjust"}) {
        all.append(name);
    }
    sub.attr("__all__") = all;
}
