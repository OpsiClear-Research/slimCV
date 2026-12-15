#include "bind_api_common.hpp"
#include "slimcv/vision3d_reg.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;
namespace b = slimcv::bindings;
namespace v3d = slimcv::vision3d;

namespace {

// Separate Python wrapper matching slimcv.vision3d.IcpResult plus correspondence_count.
// Note: bind_api_vision3d.cpp registers an internal PyIcpResult (rather than
// slimcv::vision3d::IcpResult) under "IcpResult", so this extension defines a
// compatible RegistrationResult wrapper with the same attribute and dict-like API.
struct PyRegResult {
    nb::object transformation;
    double fitness = 0.0;
    double inlier_rmse = 0.0;
    std::size_t iterations = 0;
    std::size_t correspondence_count = 0;
    bool converged = false;

    nb::object get_field(const std::string& key) const {
        if (key == "transformation") return transformation;
        if (key == "fitness") return nb::cast(fitness);
        if (key == "inlier_rmse") return nb::cast(inlier_rmse);
        if (key == "iterations") return nb::cast(iterations);
        if (key == "correspondence_count") return nb::cast(correspondence_count);
        if (key == "converged") return nb::cast(converged);
        throw nb::key_error(("Unknown RegistrationResult field: " + key).c_str());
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

PyRegResult make_py_reg_result(const v3d::RegistrationResult& res) {
    auto mat = b::alloc_c_array<double>({4, 4});
    std::memcpy(mat.mutable_data(), res.transformation, sizeof(res.transformation));
    PyRegResult out;
    out.transformation = nb::cast<nb::object>(mat);
    out.fitness = res.fitness;
    out.inlier_rmse = res.inlier_rmse;
    out.iterations = res.iterations;
    out.correspondence_count = res.correspondence_count;
    out.converged = res.converged;
    return out;
}

b::array_t<double, b::array::c_style> parse_init_transform(nb::handle init_obj, bool& has_init) {
    if (init_obj.is_none()) {
        has_init = false;
        return {};
    }
    auto init_raw = b::as_array(init_obj, 2);
    ensure_real_numeric(init_raw, "init");
    if (init_raw.ndim() != 2 || init_raw.shape(0) != 4 || init_raw.shape(1) != 4) {
        throw nb::value_error("init must have shape (4, 4)");
    }
    has_init = true;
    return b::as_c_array<double>(init_raw);
}

std::vector<double> parse_colors_f64(
    nb::handle obj,
    Py_ssize_t expected_rows,
    const char* name,
    std::size_t& out_dim) {
    auto raw = b::as_array(obj, 2);
    ensure_real_numeric(raw, name);
    if (raw.ndim() != 2 || raw.shape(1) < 1) {
        throw nb::value_error((std::string(name) + " must have shape (N, C) with C >= 1").c_str());
    }
    if (raw.shape(0) != expected_rows) {
        throw nb::value_error((std::string(name) + " row count must match points").c_str());
    }
    const int dt_num = raw.dtype().num();
    double scale = 1.0;
    if (dt_num == NPY_UBYTE) {
        scale = 1.0 / 255.0;
    } else if (dt_num == NPY_USHORT) {
        scale = 1.0 / 65535.0;
    }
    auto arr = b::as_c_array<double>(raw);
    out_dim = static_cast<std::size_t>(arr.shape(1));
    const std::size_t total = static_cast<std::size_t>(arr.shape(0)) * out_dim;
    std::vector<double> out(total);
    const double* src = arr.data();
    for (std::size_t i = 0; i < total; ++i) {
        out[i] = src[i] * scale;
    }
    return out;
}

nb::object py_compute_fpfh(
    nb::handle points_obj,
    nb::handle normals_obj,
    double radius,
    Py_ssize_t max_nn) {
    if (max_nn < 1) {
        throw nb::value_error("max_nn must be >= 1");
    }
    auto pts_raw = b::as_array(points_obj, 2);
    auto nrm_raw = b::as_array(normals_obj, 2);
    ensure_real_numeric(pts_raw, "points");
    ensure_real_numeric(nrm_raw, "normals");
    ensure_points_2d3(pts_raw, "points");
    ensure_points_2d3(nrm_raw, "normals");
    if (pts_raw.shape(0) != nrm_raw.shape(0)) {
        throw nb::value_error("normals must have the same number of rows as points");
    }

    auto pts_arr = b::as_c_array<double>(pts_raw);
    auto nrm_arr = b::as_c_array<double>(nrm_raw);
    const double* pts_ptr = pts_arr.data();
    const double* nrm_ptr = nrm_arr.data();
    const std::size_t n_pts = static_cast<std::size_t>(pts_arr.shape(0));

    std::vector<double> fpfh;
    {
        nb::gil_scoped_release release;
        fpfh = v3d::compute_fpfh(pts_ptr, nrm_ptr, n_pts, radius, static_cast<std::size_t>(max_nn));
    }
    return vec_to_2d_f64(fpfh, static_cast<Py_ssize_t>(n_pts), 33);
}

PyRegResult py_register_global_ransac(
    nb::handle source_obj,
    nb::handle target_obj,
    nb::handle source_fpfh_obj,
    nb::handle target_fpfh_obj,
    double distance_threshold,
    Py_ssize_t ransac_n,
    Py_ssize_t max_iterations,
    bool mutual_filter,
    std::uint64_t seed) {
    if (ransac_n < 3) {
        throw nb::value_error("ransac_n must be >= 3");
    }
    if (max_iterations < 0) {
        throw nb::value_error("max_iterations must be >= 0");
    }

    auto src_raw = b::as_array(source_obj, 2);
    auto tgt_raw = b::as_array(target_obj, 2);
    auto sf_raw = b::as_array(source_fpfh_obj, 2);
    auto tf_raw = b::as_array(target_fpfh_obj, 2);
    ensure_real_numeric(src_raw, "source");
    ensure_real_numeric(tgt_raw, "target");
    ensure_real_numeric(sf_raw, "source_fpfh");
    ensure_real_numeric(tf_raw, "target_fpfh");
    ensure_points_2d3(src_raw, "source");
    ensure_points_2d3(tgt_raw, "target");

    if (sf_raw.ndim() != 2 || sf_raw.shape(0) != src_raw.shape(0) || sf_raw.shape(1) < 1) {
        throw nb::value_error("source_fpfh must have shape (Ns, D) with D >= 1");
    }
    if (tf_raw.ndim() != 2 || tf_raw.shape(0) != tgt_raw.shape(0) || tf_raw.shape(1) != sf_raw.shape(1)) {
        throw nb::value_error("target_fpfh must have shape (Nt, D) matching source_fpfh");
    }

    auto src_arr = b::as_c_array<double>(src_raw);
    auto tgt_arr = b::as_c_array<double>(tgt_raw);
    auto sf_arr = b::as_c_array<double>(sf_raw);
    auto tf_arr = b::as_c_array<double>(tf_raw);

    const double* src_ptr = src_arr.data();
    const double* tgt_ptr = tgt_arr.data();
    const double* sf_ptr = sf_arr.data();
    const double* tf_ptr = tf_arr.data();
    const std::size_t n_src = static_cast<std::size_t>(src_arr.shape(0));
    const std::size_t n_tgt = static_cast<std::size_t>(tgt_arr.shape(0));
    const std::size_t fdim = static_cast<std::size_t>(sf_arr.shape(1));

    v3d::RegistrationResult res;
    {
        nb::gil_scoped_release release;
        res = v3d::register_global_ransac(
            src_ptr, n_src, tgt_ptr, n_tgt, sf_ptr, tf_ptr, fdim,
            distance_threshold,
            static_cast<std::size_t>(ransac_n),
            static_cast<std::size_t>(max_iterations),
            mutual_filter,
            seed);
    }
    return make_py_reg_result(res);
}

PyRegResult py_colored_icp(
    nb::handle source_obj,
    nb::handle target_obj,
    nb::handle source_colors_obj,
    nb::handle target_colors_obj,
    double max_correspondence_distance,
    nb::handle init_obj,
    double lambda_geometric,
    Py_ssize_t max_iterations,
    double relative_fitness,
    double relative_rmse,
    nb::handle source_normals_obj,
    nb::handle target_normals_obj) {
    if (max_iterations < 0) {
        throw nb::value_error("max_iterations must be >= 0");
    }

    auto src_raw = b::as_array(source_obj, 2);
    auto tgt_raw = b::as_array(target_obj, 2);
    ensure_real_numeric(src_raw, "source");
    ensure_real_numeric(tgt_raw, "target");
    ensure_points_2d3(src_raw, "source");
    ensure_points_2d3(tgt_raw, "target");

    std::size_t src_cdim = 0;
    std::size_t tgt_cdim = 0;
    std::vector<double> src_colors = parse_colors_f64(
        source_colors_obj, src_raw.shape(0), "source_colors", src_cdim);
    std::vector<double> tgt_colors = parse_colors_f64(
        target_colors_obj, tgt_raw.shape(0), "target_colors", tgt_cdim);

    bool has_init = false;
    auto init_arr = parse_init_transform(init_obj, has_init);

    const bool has_src_nrm = !source_normals_obj.is_none();
    b::array_t<double, b::array::c_style> src_nrm_arr;
    if (has_src_nrm) {
        auto sn_raw = b::as_array(source_normals_obj, 2);
        ensure_real_numeric(sn_raw, "source_normals");
        ensure_points_2d3(sn_raw, "source_normals");
        if (sn_raw.shape(0) != src_raw.shape(0)) {
            throw nb::value_error("source_normals must have the same number of rows as source");
        }
        src_nrm_arr = b::as_c_array<double>(sn_raw);
    }

    const bool has_tgt_nrm = !target_normals_obj.is_none();
    b::array_t<double, b::array::c_style> tgt_nrm_arr;
    if (has_tgt_nrm) {
        auto tn_raw = b::as_array(target_normals_obj, 2);
        ensure_real_numeric(tn_raw, "target_normals");
        ensure_points_2d3(tn_raw, "target_normals");
        if (tn_raw.shape(0) != tgt_raw.shape(0)) {
            throw nb::value_error("target_normals must have the same number of rows as target");
        }
        tgt_nrm_arr = b::as_c_array<double>(tn_raw);
    }

    auto src_arr = b::as_c_array<double>(src_raw);
    auto tgt_arr = b::as_c_array<double>(tgt_raw);

    const double* src_ptr = src_arr.data();
    const double* tgt_ptr = tgt_arr.data();
    const double* sc_ptr = src_colors.data();
    const double* tc_ptr = tgt_colors.data();
    const double* init_ptr = has_init ? init_arr.data() : nullptr;
    const double* sn_ptr = has_src_nrm ? src_nrm_arr.data() : nullptr;
    const double* tn_ptr = has_tgt_nrm ? tgt_nrm_arr.data() : nullptr;
    const std::size_t n_src = static_cast<std::size_t>(src_arr.shape(0));
    const std::size_t n_tgt = static_cast<std::size_t>(tgt_arr.shape(0));

    v3d::RegistrationResult res;
    {
        nb::gil_scoped_release release;
        res = v3d::colored_icp(
            src_ptr, n_src, tgt_ptr, n_tgt,
            sc_ptr, src_cdim, tc_ptr, tgt_cdim,
            max_correspondence_distance, init_ptr, lambda_geometric,
            static_cast<std::size_t>(max_iterations),
            relative_fitness, relative_rmse,
            sn_ptr, tn_ptr);
    }
    return make_py_reg_result(res);
}

PyRegResult py_register_ndt(
    nb::handle source_obj,
    nb::handle target_obj,
    double resolution,
    nb::handle init_obj,
    Py_ssize_t max_iterations,
    double step_size,
    double outlier_ratio,
    double relative_eps) {
    if (max_iterations < 0) {
        throw nb::value_error("max_iterations must be >= 0");
    }

    auto src_raw = b::as_array(source_obj, 2);
    auto tgt_raw = b::as_array(target_obj, 2);
    ensure_real_numeric(src_raw, "source");
    ensure_real_numeric(tgt_raw, "target");
    ensure_points_2d3(src_raw, "source");
    ensure_points_2d3(tgt_raw, "target");

    bool has_init = false;
    auto init_arr = parse_init_transform(init_obj, has_init);

    auto src_arr = b::as_c_array<double>(src_raw);
    auto tgt_arr = b::as_c_array<double>(tgt_raw);
    const double* src_ptr = src_arr.data();
    const double* tgt_ptr = tgt_arr.data();
    const double* init_ptr = has_init ? init_arr.data() : nullptr;
    const std::size_t n_src = static_cast<std::size_t>(src_arr.shape(0));
    const std::size_t n_tgt = static_cast<std::size_t>(tgt_arr.shape(0));

    v3d::RegistrationResult res;
    {
        nb::gil_scoped_release release;
        res = v3d::register_ndt(
            src_ptr, n_src, tgt_ptr, n_tgt,
            resolution, init_ptr,
            static_cast<std::size_t>(max_iterations),
            step_size, outlier_ratio, relative_eps);
    }
    return make_py_reg_result(res);
}

}  // namespace

namespace slimcv::bind_api {

void register_vision3d_reg_ext(nanobind::module_& m) {
    nb::class_<PyRegResult>(m, "RegistrationResult")
        .def_ro("transformation", &PyRegResult::transformation)
        .def_ro("fitness", &PyRegResult::fitness)
        .def_ro("inlier_rmse", &PyRegResult::inlier_rmse)
        .def_ro("iterations", &PyRegResult::iterations)
        .def_ro("correspondence_count", &PyRegResult::correspondence_count)
        .def_ro("converged", &PyRegResult::converged)
        .def("__getitem__", [](const PyRegResult& self, const std::string& key) -> nb::object {
            return self.get_field(key);
        })
        .def("__contains__", [](const PyRegResult&, const std::string& key) -> bool {
            return key == "transformation" || key == "fitness" ||
                   key == "inlier_rmse" || key == "iterations" ||
                   key == "correspondence_count" || key == "converged";
        })
        .def("keys", [](const PyRegResult&) -> nb::list {
            nb::list ks;
            for (const char* k : {
                     "transformation", "fitness", "inlier_rmse",
                     "iterations", "correspondence_count", "converged"}) {
                ks.append(k);
            }
            return ks;
        })
        .def("get", [](const PyRegResult& self, const std::string& key, nb::object default_val) -> nb::object {
            if (key == "transformation" || key == "fitness" ||
                key == "inlier_rmse" || key == "iterations" ||
                key == "correspondence_count" || key == "converged") {
                return self.get_field(key);
            }
            return default_val;
        }, "key"_a, "default"_a = nb::none())
        .def("__repr__", [](const PyRegResult& self) -> std::string {
            return "RegistrationResult(fitness=" + std::to_string(self.fitness) +
                   ", inlier_rmse=" + std::to_string(self.inlier_rmse) +
                   ", correspondence_count=" + std::to_string(self.correspondence_count) +
                   ", iterations=" + std::to_string(self.iterations) +
                   ", converged=" + (self.converged ? "True" : "False") + ")";
        });

    m.def(
        "compute_fpfh",
        &py_compute_fpfh,
        "points"_a,
        "normals"_a,
        "radius"_a = 0.05,
        "max_nn"_a = 100,
        "Compute Rusu et al. 33-D Fast Point Feature Histograms (L1-normalized per point).");

    m.def(
        "register_global_ransac",
        &py_register_global_ransac,
        "source"_a,
        "target"_a,
        "source_fpfh"_a,
        "target_fpfh"_a,
        "distance_threshold"_a = 0.05,
        "ransac_n"_a = 3,
        "max_iterations"_a = 4000,
        "mutual_filter"_a = true,
        "seed"_a = 0,
        "Global rigid registration via FPFH matching, geometric consistency pruning, "
        "RANSAC Kabsch SVD, and truncated least-squares refinement.");

    m.def(
        "colored_icp",
        &py_colored_icp,
        "source"_a,
        "target"_a,
        "source_colors"_a,
        "target_colors"_a,
        "max_correspondence_distance"_a = 0.05,
        "init"_a = nb::none(),
        "lambda_geometric"_a = 0.968,
        "max_iterations"_a = 50,
        "relative_fitness"_a = 1e-6,
        "relative_rmse"_a = 1e-6,
        "source_normals"_a = nb::none(),
        "target_normals"_a = nb::none(),
        "Park-Zhou-Koltun colored ICP minimizing combined point-to-plane geometry and "
        "tangent-plane photometric residuals via linearized SE(3) Gauss-Newton.");

    m.def(
        "register_ndt",
        &py_register_ndt,
        "source"_a,
        "target"_a,
        "resolution"_a = 0.5,
        "init"_a = nb::none(),
        "max_iterations"_a = 35,
        "step_size"_a = 0.1,
        "outlier_ratio"_a = 0.55,
        "relative_eps"_a = 1e-6,
        "Magnusson 3D Normal Distributions Transform (NDT) registration via analytical "
        "SE(3) gradients and modified Newton-Cholesky optimization.");

    static PyMethodDef functions[] = {
        SLIMCV_EXPOSE_SIGNATURE(
            compute_fpfh,
            "points, normals, radius=0.05, max_nn=100"),
        SLIMCV_EXPOSE_SIGNATURE(
            register_global_ransac,
            "source, target, source_fpfh, target_fpfh, distance_threshold=0.05, "
            "ransac_n=3, max_iterations=4000, mutual_filter=True, seed=0"),
        SLIMCV_EXPOSE_SIGNATURE(
            colored_icp,
            "source, target, source_colors, target_colors, "
            "max_correspondence_distance=0.05, init=None, lambda_geometric=0.968, "
            "max_iterations=50, relative_fitness=1e-06, relative_rmse=1e-06, "
            "source_normals=None, target_normals=None"),
        SLIMCV_EXPOSE_SIGNATURE(
            register_ndt,
            "source, target, resolution=0.5, init=None, max_iterations=35, "
            "step_size=0.1, outlier_ratio=0.55, relative_eps=1e-06"),
    };
    for (auto& def : functions) {
        b::expose_signature(m, def);
    }

    if (nb::hasattr(m, "__all__")) {
        nb::object all_obj = m.attr("__all__");
        if (nb::isinstance<nb::list>(all_obj)) {
            nb::list all_list = nb::borrow<nb::list>(all_obj);
            for (const char* name : {
                     "compute_fpfh",
                     "register_global_ransac",
                     "colored_icp",
                     "register_ndt"}) {
                all_list.append(name);
            }
        }
    }
}

}  // namespace slimcv::bind_api
