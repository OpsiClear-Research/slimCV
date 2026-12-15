#include "bind_api_common.hpp"
#include "slimcv/vision3d.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;
namespace b = slimcv::bindings;
namespace v3d = slimcv::vision3d;

namespace {

struct PyIcpResult {
    nb::object transformation;
    double fitness = 0.0;
    double inlier_rmse = 0.0;
    std::size_t iterations = 0;
    bool converged = false;

    nb::object get_field(const std::string& key) const {
        if (key == "transformation") return transformation;
        if (key == "fitness") return nb::cast(fitness);
        if (key == "inlier_rmse") return nb::cast(inlier_rmse);
        if (key == "iterations") return nb::cast(iterations);
        if (key == "converged") return nb::cast(converged);
        throw nb::key_error(("Unknown IcpResult field: " + key).c_str());
    }
};

void ensure_real_numeric(const b::array& arr, const char* name) {
    const char kind = arr.dtype().kind();
    if (kind != 'f' && kind != 'i' && kind != 'u' && kind != 'b') {
        throw nb::type_error((std::string(name) + " must have a real numeric dtype").c_str());
    }
}

void ensure_points_2d3(const b::array& arr, const char* name) {
    if (arr.ndim() != 2 || arr.shape(1) != 3) {
        throw nb::value_error((std::string(name) + " must have shape (N, 3)").c_str());
    }
}

nb::object vec_to_2d_f64(const std::vector<double>& v, Py_ssize_t rows, Py_ssize_t cols) {
    auto out = b::alloc_c_array<double>({rows, cols});
    if (!v.empty()) {
        std::memcpy(out.mutable_data(), v.data(), v.size() * sizeof(double));
    }
    return nb::cast<nb::object>(out);
}

nb::object vec_to_1d_i64(const std::vector<std::int64_t>& v) {
    auto out = b::alloc_c_array<std::int64_t>({static_cast<Py_ssize_t>(v.size())});
    if (!v.empty()) {
        std::memcpy(out.mutable_data(), v.data(), v.size() * sizeof(std::int64_t));
    }
    return nb::cast<nb::object>(out);
}

PyIcpResult make_py_icp_result(const v3d::IcpResult& res) {
    auto mat = b::alloc_c_array<double>({4, 4});
    std::memcpy(mat.mutable_data(), res.transformation, sizeof(res.transformation));
    PyIcpResult out;
    out.transformation = nb::cast<nb::object>(mat);
    out.fitness = res.fitness;
    out.inlier_rmse = res.inlier_rmse;
    out.iterations = res.iterations;
    out.converged = res.converged;
    return out;
}

nb::object py_voxel_downsample(
    nb::handle points_obj,
    double voxel_size,
    nb::handle normals_obj,
    nb::handle colors_obj) {
    auto pts_raw = b::as_array(points_obj, 2);
    ensure_real_numeric(pts_raw, "points");
    ensure_points_2d3(pts_raw, "points");
    auto pts_arr = b::as_c_array<double>(pts_raw);
    const std::size_t n_pts = static_cast<std::size_t>(pts_arr.shape(0));

    const bool has_normals = !normals_obj.is_none();
    b::array_t<double, b::array::c_style> nrm_arr;
    if (has_normals) {
        auto nrm_raw = b::as_array(normals_obj, 2);
        ensure_real_numeric(nrm_raw, "normals");
        ensure_points_2d3(nrm_raw, "normals");
        if (nrm_raw.shape(0) != pts_arr.shape(0)) {
            throw nb::value_error("normals must have the same number of rows as points");
        }
        nrm_arr = b::as_c_array<double>(nrm_raw);
    }

    const bool has_colors = !colors_obj.is_none();
    b::array_t<double, b::array::c_style> clr_arr;
    std::size_t color_dim = 0;
    if (has_colors) {
        auto clr_raw = b::as_array(colors_obj, 2);
        ensure_real_numeric(clr_raw, "colors");
        if (clr_raw.ndim() != 2 || clr_raw.shape(1) < 1) {
            throw nb::value_error("colors must have shape (N, C) with C >= 1");
        }
        if (clr_raw.shape(0) != pts_arr.shape(0)) {
            throw nb::value_error("colors must have the same number of rows as points");
        }
        clr_arr = b::as_c_array<double>(clr_raw);
        color_dim = static_cast<std::size_t>(clr_arr.shape(1));
    }

    const double* pts_ptr = pts_arr.data();
    const double* nrm_ptr = has_normals ? nrm_arr.data() : nullptr;
    const double* clr_ptr = has_colors ? clr_arr.data() : nullptr;

    v3d::VoxelDownsampleResult res;
    {
        nb::gil_scoped_release release;
        res = v3d::voxel_downsample(pts_ptr, n_pts, voxel_size, nrm_ptr, clr_ptr, color_dim);
    }

    const auto m = static_cast<Py_ssize_t>(res.count);
    nb::object out_pts = vec_to_2d_f64(res.points, m, 3);
    if (!has_normals && !has_colors) {
        return out_pts;
    }
    if (has_normals && !has_colors) {
        nb::object out_nrm = vec_to_2d_f64(res.normals, m, 3);
        return nb::make_tuple(std::move(out_pts), std::move(out_nrm));
    }
    if (!has_normals && has_colors) {
        nb::object out_clr = vec_to_2d_f64(res.colors, m, static_cast<Py_ssize_t>(res.color_dim));
        return nb::make_tuple(std::move(out_pts), std::move(out_clr));
    }
    nb::object out_nrm = vec_to_2d_f64(res.normals, m, 3);
    nb::object out_clr = vec_to_2d_f64(res.colors, m, static_cast<Py_ssize_t>(res.color_dim));
    return nb::make_tuple(std::move(out_pts), std::move(out_nrm), std::move(out_clr));
}

nb::tuple py_remove_statistical_outliers(
    nb::handle points_obj,
    Py_ssize_t nb_neighbors,
    double std_ratio) {
    if (nb_neighbors < 1) {
        throw nb::value_error("nb_neighbors must be >= 1");
    }
    auto pts_raw = b::as_array(points_obj, 2);
    ensure_real_numeric(pts_raw, "points");
    ensure_points_2d3(pts_raw, "points");
    auto pts_arr = b::as_c_array<double>(pts_raw);

    const double* pts_ptr = pts_arr.data();
    const std::size_t n_pts = static_cast<std::size_t>(pts_arr.shape(0));
    const std::size_t k = static_cast<std::size_t>(nb_neighbors);

    v3d::OutlierRemovalResult res;
    {
        nb::gil_scoped_release release;
        res = v3d::remove_statistical_outliers(pts_ptr, n_pts, k, std_ratio);
    }

    const auto m = static_cast<Py_ssize_t>(res.indices.size());
    return nb::make_tuple(vec_to_2d_f64(res.points, m, 3), vec_to_1d_i64(res.indices));
}

nb::tuple py_remove_radius_outliers(
    nb::handle points_obj,
    Py_ssize_t nb_points,
    double radius) {
    if (nb_points < 0) {
        throw nb::value_error("nb_points must be >= 0");
    }
    auto pts_raw = b::as_array(points_obj, 2);
    ensure_real_numeric(pts_raw, "points");
    ensure_points_2d3(pts_raw, "points");
    auto pts_arr = b::as_c_array<double>(pts_raw);

    const double* pts_ptr = pts_arr.data();
    const std::size_t n_pts = static_cast<std::size_t>(pts_arr.shape(0));
    const std::size_t min_pts = static_cast<std::size_t>(nb_points);

    v3d::OutlierRemovalResult res;
    {
        nb::gil_scoped_release release;
        res = v3d::remove_radius_outliers(pts_ptr, n_pts, min_pts, radius);
    }

    const auto m = static_cast<Py_ssize_t>(res.indices.size());
    return nb::make_tuple(vec_to_2d_f64(res.points, m, 3), vec_to_1d_i64(res.indices));
}

nb::object py_estimate_normals(
    nb::handle points_obj,
    nb::handle radius_obj,
    Py_ssize_t max_nn,
    bool orient_consistent,
    Py_ssize_t k_mst) {
    if (max_nn < 1) {
        throw nb::value_error("max_nn must be >= 1");
    }
    if (k_mst < 1) {
        throw nb::value_error("k_mst must be >= 1");
    }
    double radius = -1.0;
    if (!radius_obj.is_none()) {
        radius = nb::cast<double>(radius_obj);
        if (!(radius > 0.0) || !std::isfinite(radius)) {
            throw nb::value_error("radius must be positive and finite when provided");
        }
    }

    auto pts_raw = b::as_array(points_obj, 2);
    ensure_real_numeric(pts_raw, "points");
    ensure_points_2d3(pts_raw, "points");
    auto pts_arr = b::as_c_array<double>(pts_raw);

    const double* pts_ptr = pts_arr.data();
    const std::size_t n_pts = static_cast<std::size_t>(pts_arr.shape(0));

    std::vector<double> normals;
    {
        nb::gil_scoped_release release;
        normals = v3d::estimate_normals(
            pts_ptr, n_pts, radius,
            static_cast<std::size_t>(max_nn),
            orient_consistent,
            static_cast<std::size_t>(k_mst));
    }

    return vec_to_2d_f64(normals, static_cast<Py_ssize_t>(n_pts), 3);
}

b::array_t<double, b::array::c_style> parse_init_transform(nb::handle init_obj, bool& has_init) {
    if (init_obj.is_none()) {
        has_init = false;
        return {};
    }
    auto init_raw = b::as_array(init_obj, 2);
    ensure_real_numeric(init_raw, "init_transform");
    if (init_raw.ndim() != 2 || init_raw.shape(0) != 4 || init_raw.shape(1) != 4) {
        throw nb::value_error("init_transform must have shape (4, 4)");
    }
    has_init = true;
    return b::as_c_array<double>(init_raw);
}

PyIcpResult py_icp_point_to_point(
    nb::handle source_obj,
    nb::handle target_obj,
    nb::handle init_transform_obj,
    double max_correspondence_distance,
    Py_ssize_t max_iters,
    double tolerance,
    const std::string& robust_loss_str,
    double robust_scale) {
    if (max_iters < 0) {
        throw nb::value_error("max_iters must be >= 0");
    }
    const v3d::RobustLossKind loss_kind = v3d::parse_robust_loss(robust_loss_str);

    auto src_raw = b::as_array(source_obj, 2);
    auto tgt_raw = b::as_array(target_obj, 2);
    ensure_real_numeric(src_raw, "source");
    ensure_real_numeric(tgt_raw, "target");
    ensure_points_2d3(src_raw, "source");
    ensure_points_2d3(tgt_raw, "target");
    auto src_arr = b::as_c_array<double>(src_raw);
    auto tgt_arr = b::as_c_array<double>(tgt_raw);

    bool has_init = false;
    auto init_arr = parse_init_transform(init_transform_obj, has_init);

    const double* src_ptr = src_arr.data();
    const double* tgt_ptr = tgt_arr.data();
    const double* init_ptr = has_init ? init_arr.data() : nullptr;
    const std::size_t n_src = static_cast<std::size_t>(src_arr.shape(0));
    const std::size_t n_tgt = static_cast<std::size_t>(tgt_arr.shape(0));
    const std::size_t iters = static_cast<std::size_t>(max_iters);

    v3d::IcpResult res;
    {
        nb::gil_scoped_release release;
        res = v3d::icp_point_to_point(
            src_ptr, n_src, tgt_ptr, n_tgt, init_ptr,
            max_correspondence_distance, iters, tolerance,
            loss_kind, robust_scale);
    }
    return make_py_icp_result(res);
}

PyIcpResult py_icp_point_to_plane(
    nb::handle source_obj,
    nb::handle target_obj,
    nb::handle target_normals_obj,
    nb::handle init_transform_obj,
    double max_correspondence_distance,
    Py_ssize_t max_iters,
    double tolerance,
    const std::string& robust_loss_str,
    double robust_scale) {
    if (max_iters < 0) {
        throw nb::value_error("max_iters must be >= 0");
    }
    const v3d::RobustLossKind loss_kind = v3d::parse_robust_loss(robust_loss_str);

    auto src_raw = b::as_array(source_obj, 2);
    auto tgt_raw = b::as_array(target_obj, 2);
    auto nrm_raw = b::as_array(target_normals_obj, 2);
    ensure_real_numeric(src_raw, "source");
    ensure_real_numeric(tgt_raw, "target");
    ensure_real_numeric(nrm_raw, "target_normals");
    ensure_points_2d3(src_raw, "source");
    ensure_points_2d3(tgt_raw, "target");
    ensure_points_2d3(nrm_raw, "target_normals");
    if (nrm_raw.shape(0) != tgt_raw.shape(0)) {
        throw nb::value_error("target_normals must have the same number of rows as target");
    }

    auto src_arr = b::as_c_array<double>(src_raw);
    auto tgt_arr = b::as_c_array<double>(tgt_raw);
    auto nrm_arr = b::as_c_array<double>(nrm_raw);

    bool has_init = false;
    auto init_arr = parse_init_transform(init_transform_obj, has_init);

    const double* src_ptr = src_arr.data();
    const double* tgt_ptr = tgt_arr.data();
    const double* nrm_ptr = nrm_arr.data();
    const double* init_ptr = has_init ? init_arr.data() : nullptr;
    const std::size_t n_src = static_cast<std::size_t>(src_arr.shape(0));
    const std::size_t n_tgt = static_cast<std::size_t>(tgt_arr.shape(0));
    const std::size_t iters = static_cast<std::size_t>(max_iters);

    v3d::IcpResult res;
    {
        nb::gil_scoped_release release;
        res = v3d::icp_point_to_plane(
            src_ptr, n_src, tgt_ptr, n_tgt, nrm_ptr, init_ptr,
            max_correspondence_distance, iters, tolerance,
            loss_kind, robust_scale);
    }
    return make_py_icp_result(res);
}

PyObject* forward_call(PyObject* fn, PyObject* const* args, Py_ssize_t n, PyObject* kw) {
    return PyObject_Vectorcall(fn, args, static_cast<std::size_t>(n), kw);
}

void expose_signature(nb::handle owner, PyMethodDef& def) {
    nb::object target = owner.attr(def.ml_name);
    nb::object mod_name = owner.attr("__name__");
    nb::object fn = nb::steal<nb::object>(PyCFunction_NewEx(&def, target.ptr(), mod_name.ptr()));
    if (!fn.is_valid()) {
        throw nb::python_error();
    }
    owner.attr(def.ml_name) = fn;
}

#define VISION3D_SIGNATURE(name, args)                                                   \
    {#name, reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(forward_call)),   \
     METH_FASTCALL | METH_KEYWORDS, #name "(" args ")\n--\n\n"}

}  // namespace

void bind_api_vision3d(nb::module_& m) {
    nb::module_ sub = m.def_submodule("vision3d", "3D point cloud processing and ICP registration");

    nb::class_<PyIcpResult>(sub, "IcpResult")
        .def_ro("transformation", &PyIcpResult::transformation)
        .def_ro("fitness", &PyIcpResult::fitness)
        .def_ro("inlier_rmse", &PyIcpResult::inlier_rmse)
        .def_ro("iterations", &PyIcpResult::iterations)
        .def_ro("converged", &PyIcpResult::converged)
        .def("__getitem__", [](const PyIcpResult& self, const std::string& key) -> nb::object {
            return self.get_field(key);
        })
        .def("__contains__", [](const PyIcpResult&, const std::string& key) -> bool {
            return key == "transformation" || key == "fitness" ||
                   key == "inlier_rmse" || key == "iterations" || key == "converged";
        })
        .def("keys", [](const PyIcpResult&) -> nb::list {
            nb::list ks;
            for (const char* k : {"transformation", "fitness", "inlier_rmse", "iterations", "converged"}) {
                ks.append(k);
            }
            return ks;
        })
        .def("get", [](const PyIcpResult& self, const std::string& key, nb::object default_val) -> nb::object {
            if (key == "transformation" || key == "fitness" ||
                key == "inlier_rmse" || key == "iterations" || key == "converged") {
                return self.get_field(key);
            }
            return default_val;
        }, "key"_a, "default"_a = nb::none())
        .def("__repr__", [](const PyIcpResult& self) -> std::string {
            return "IcpResult(fitness=" + std::to_string(self.fitness) +
                   ", inlier_rmse=" + std::to_string(self.inlier_rmse) +
                   ", iterations=" + std::to_string(self.iterations) +
                   ", converged=" + (self.converged ? "True" : "False") + ")";
        });

    sub.def(
        "voxel_downsample",
        &py_voxel_downsample,
        "points"_a,
        "voxel_size"_a,
        nb::kw_only(),
        "normals"_a = nb::none(),
        "colors"_a = nb::none());

    sub.def(
        "remove_statistical_outliers",
        &py_remove_statistical_outliers,
        "points"_a,
        "nb_neighbors"_a = 20,
        "std_ratio"_a = 2.0);

    sub.def(
        "remove_radius_outliers",
        &py_remove_radius_outliers,
        "points"_a,
        "nb_points"_a = 8,
        "radius"_a = 0.05);

    sub.def(
        "estimate_normals",
        &py_estimate_normals,
        "points"_a,
        nb::kw_only(),
        "radius"_a = nb::none(),
        "max_nn"_a = 30,
        "orient_consistent"_a = false,
        "k_mst"_a = 15);

    sub.def(
        "icp_point_to_point",
        &py_icp_point_to_point,
        "source"_a,
        "target"_a,
        nb::kw_only(),
        "init_transform"_a = nb::none(),
        "max_correspondence_distance"_a = 1.0,
        "max_iters"_a = 50,
        "tolerance"_a = 1e-8,
        "robust_loss"_a = "linear",
        "robust_scale"_a = 1.0);

    sub.def(
        "icp_point_to_plane",
        &py_icp_point_to_plane,
        "source"_a,
        "target"_a,
        "target_normals"_a,
        nb::kw_only(),
        "init_transform"_a = nb::none(),
        "max_correspondence_distance"_a = 1.0,
        "max_iters"_a = 50,
        "tolerance"_a = 1e-8,
        "robust_loss"_a = "huber",
        "robust_scale"_a = 0.1);

    static PyMethodDef functions[] = {
        VISION3D_SIGNATURE(voxel_downsample, "points, voxel_size, *, normals=None, colors=None"),
        VISION3D_SIGNATURE(remove_statistical_outliers, "points, nb_neighbors=20, std_ratio=2.0"),
        VISION3D_SIGNATURE(remove_radius_outliers, "points, nb_points=8, radius=0.05"),
        VISION3D_SIGNATURE(estimate_normals, "points, *, radius=None, max_nn=30, orient_consistent=False, k_mst=15"),
        VISION3D_SIGNATURE(
            icp_point_to_point,
            "source, target, *, init_transform=None, max_correspondence_distance=1.0, "
            "max_iters=50, tolerance=1e-08, robust_loss='linear', robust_scale=1.0"),
        VISION3D_SIGNATURE(
            icp_point_to_plane,
            "source, target, target_normals, *, init_transform=None, max_correspondence_distance=1.0, "
            "max_iters=50, tolerance=1e-08, robust_loss='huber', robust_scale=0.1"),
    };
    for (auto& def : functions) {
        expose_signature(sub, def);
    }

    nb::list all;
    for (const char* name : {
        "IcpResult",
        "voxel_downsample",
        "remove_statistical_outliers",
        "remove_radius_outliers",
        "estimate_normals",
        "icp_point_to_point",
        "icp_point_to_plane",
    }) {
        all.append(name);
    }
    bind_vision3d_mesh(sub, all);
    bind_recon_vision3d(sub, all);
    sub.attr("__all__") = all;
    slimcv::bind_api::register_vision3d_reg_ext(sub);
    slimcv::bind_api::register_vision3d_gsplat_ext(sub);
}
