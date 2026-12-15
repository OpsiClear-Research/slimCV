#include "bind_api_common.hpp"
#include "slimcv/geom2d_ops.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace nb = nanobind;
namespace b = slimcv::bindings;
namespace sp = slimcv::spatial;
using namespace nb::literals;

void bind_geom2d_spatial(nanobind::module_& sub, nanobind::list& names);
void bind_geom2d_morphology(nanobind::module_& sub, nanobind::list& names);

namespace {

b::array_t<double, b::array::c_style> prepare_points_2d(
    nb::handle obj,
    const char* name,
    bool allow_empty) {
    auto raw = b::as_array(obj);
    b::check_array_storage_with_buffers(raw);
    const char kind = raw.dtype().kind();
    if (!std::strchr("biuf", kind) || raw.dtype().itemsize() > 8) {
        throw nb::type_error((std::string(name) + " must have real numeric dtype").c_str());
    }
    if (raw.ndim() != 2 || raw.shape(1) != 2) {
        throw nb::value_error((std::string(name) + " must have shape (N, 2)").c_str());
    }
    if (!allow_empty && raw.shape(0) == 0) {
        throw nb::value_error((std::string(name) + " must be non-empty").c_str());
    }
    return b::as_c_array<double>(raw);
}

nb::tuple min_area_rect_py(nb::handle points_obj) {
    auto pts = prepare_points_2d(points_obj, "points", false);
    const auto n = static_cast<std::size_t>(pts.shape(0));
    const double* ptr = pts.data();

    sp::MinAreaRectResult res;
    {
        b::optional_gil_release release(n >= 1024);
        res = sp::min_area_rect(ptr, n);
    }

    auto corners = b::alloc_c_array<double>({Py_ssize_t{4}, Py_ssize_t{2}});
    std::memcpy(corners.mutable_data(), res.corners.data(), res.corners.size() * sizeof(double));
    return nb::make_tuple(
        res.center_x,
        res.center_y,
        res.width,
        res.height,
        res.angle_rad,
        std::move(corners));
}

nb::tuple min_enclosing_circle_py(nb::handle points_obj) {
    auto pts = prepare_points_2d(points_obj, "points", false);
    const auto n = static_cast<std::size_t>(pts.shape(0));
    const double* ptr = pts.data();

    sp::MinEnclosingCircleResult res;
    {
        b::optional_gil_release release(n >= 1024);
        res = sp::min_enclosing_circle(ptr, n);
    }
    return nb::make_tuple(res.center_x, res.center_y, res.radius);
}

b::array clip_polygon_convex_py(nb::handle subject_obj, nb::handle clip_obj) {
    auto subj = prepare_points_2d(subject_obj, "subject", true);
    auto clip = prepare_points_2d(clip_obj, "clip_polygon", true);
    const auto ns = static_cast<std::size_t>(subj.shape(0));
    const auto nc = static_cast<std::size_t>(clip.shape(0));
    const double* sptr = subj.data();
    const double* cptr = clip.data();

    std::vector<double> clipped;
    {
        b::optional_gil_release release(ns + nc >= 1024);
        clipped = sp::clip_polygon_convex(sptr, ns, cptr, nc);
    }

    const auto m = static_cast<Py_ssize_t>(clipped.size() / 2);
    auto out = b::alloc_c_array<double>({m, Py_ssize_t{2}});
    if (m > 0) {
        std::memcpy(out.mutable_data(), clipped.data(), clipped.size() * sizeof(double));
    }
    return out;
}

nb::list polygon_boolean_py(
    nb::handle poly_a_obj,
    nb::handle poly_b_obj,
    const std::string& op_str) {
    const auto op = sp::parse_polygon_boolean_op(op_str);
    auto pa = prepare_points_2d(poly_a_obj, "poly_a", true);
    auto pb = prepare_points_2d(poly_b_obj, "poly_b", true);
    const auto na = static_cast<std::size_t>(pa.shape(0));
    const auto nb_pts = static_cast<std::size_t>(pb.shape(0));
    const double* aptr = pa.data();
    const double* bptr = pb.data();

    std::vector<std::vector<double>> rings;
    {
        b::optional_gil_release release(na + nb_pts >= 512);
        rings = sp::polygon_boolean(aptr, na, bptr, nb_pts, op);
    }

    nb::list out;
    for (const auto& ring : rings) {
        const auto m = static_cast<Py_ssize_t>(ring.size() / 2);
        auto arr = b::alloc_c_array<double>({m, Py_ssize_t{2}});
        if (m > 0) {
            std::memcpy(arr.mutable_data(), ring.data(), ring.size() * sizeof(double));
        }
        out.append(std::move(arr));
    }
    return out;
}

b::array prune_skeleton_spurs_py(
    nb::handle skeleton_obj,
    double min_length,
    bool preserve_cycles) {
    if (!std::isfinite(min_length) || min_length < 0.0) {
        throw nb::value_error("min_length must be finite and non-negative");
    }
    auto raw = b::as_array(skeleton_obj);
    b::check_array_storage_with_buffers(raw);
    const char kind = raw.dtype().kind();
    if (!std::strchr("biuf", kind) || raw.dtype().itemsize() > 8) {
        throw nb::type_error("skeleton must have boolean or real numeric dtype");
    }
    if (raw.ndim() != 2) {
        throw nb::value_error("skeleton must be a 2D array");
    }
    auto skel = b::as_c_array<bool>(raw);
    const Py_ssize_t rows_py = skel.shape(0);
    const Py_ssize_t cols_py = skel.shape(1);
    const auto rows = static_cast<std::size_t>(rows_py);
    const auto cols = static_cast<std::size_t>(cols_py);

    auto out = b::alloc_c_array<bool>({rows_py, cols_py});
    const auto* in_ptr = reinterpret_cast<const std::uint8_t*>(skel.data());
    auto* out_ptr = reinterpret_cast<std::uint8_t*>(out.mutable_data());

    {
        b::optional_gil_release release(rows * cols >= 4096);
        slimcv::prune_skeleton_spurs_into(in_ptr, rows, cols, out_ptr, min_length, preserve_cycles);
    }
    return out;
}

} // namespace

void bind_geom2d_spatial(nanobind::module_& sub, nanobind::list& names) {
    sub.def("min_area_rect", &min_area_rect_py, "points"_a);
    sub.def("min_enclosing_circle", &min_enclosing_circle_py, "points"_a);
    sub.def("clip_polygon_convex", &clip_polygon_convex_py, "subject"_a, "clip_polygon"_a);
    sub.def("polygon_boolean", &polygon_boolean_py, "poly_a"_a, "poly_b"_a, "op"_a = "intersection");

    for (const char* name : {"min_area_rect", "min_enclosing_circle", "clip_polygon_convex", "polygon_boolean"}) {
        names.append(name);
    }

    static PyMethodDef spatial_functions[] = {
        SLIMCV_EXPOSE_SIGNATURE(min_area_rect, "points"),
        SLIMCV_EXPOSE_SIGNATURE(min_enclosing_circle, "points"),
        SLIMCV_EXPOSE_SIGNATURE(clip_polygon_convex, "subject, clip_polygon"),
        SLIMCV_EXPOSE_SIGNATURE(polygon_boolean, "poly_a, poly_b, op='intersection'"),
    };
    for (auto& def : spatial_functions) {
        b::expose_signature(sub, def);
    }
}

void bind_geom2d_morphology(nanobind::module_& sub, nanobind::list& names) {
    sub.def("prune_skeleton_spurs", &prune_skeleton_spurs_py,
            "skeleton"_a, "min_length"_a = 5.0, "preserve_cycles"_a = true);
    names.append("prune_skeleton_spurs");

    static PyMethodDef morph_functions[] = {
        SLIMCV_EXPOSE_SIGNATURE(prune_skeleton_spurs, "skeleton, min_length=5, preserve_cycles=True"),
    };
    for (auto& def : morph_functions) {
        b::expose_signature(sub, def);
    }
}
