#include "bind_api_common.hpp"
#include "slimcv/vision3d_gsplat.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace b = nanobind;
namespace sb = slimcv::bindings;
namespace v3d = slimcv::vision3d;
using namespace b::literals;

namespace {

void ensure_real_numeric(const sb::array& arr, const char* name) {
    const char kind = arr.dtype().kind();
    if (kind != 'f' && kind != 'i' && kind != 'u' && kind != 'b') {
        throw b::type_error((std::string(name) + " must have a real numeric dtype").c_str());
    }
}

void ensure_shape_2d(const sb::array& arr, Py_ssize_t rows, Py_ssize_t cols, const char* name) {
    if (arr.ndim() != 2 || arr.shape(0) != rows || arr.shape(1) != cols) {
        throw b::value_error(
            (std::string(name) + " must have shape (" +
             std::to_string(rows) + ", " + std::to_string(cols) + ")").c_str());
    }
}

void ensure_shape_nxk(const sb::array& arr, Py_ssize_t n, Py_ssize_t k, const char* name) {
    if (arr.ndim() != 2 || arr.shape(1) != k || (n >= 0 && arr.shape(0) != n)) {
        throw b::value_error(
            (std::string(name) + " must have shape (N, " + std::to_string(k) + ")").c_str());
    }
}

std::array<double, 3> parse_bg_color(b::handle obj) {
    if (PyArray_Check(obj.ptr())) {
        auto raw = sb::as_array(obj, 1);
        ensure_real_numeric(raw, "bg_color");
        if (raw.ndim() != 1 || raw.shape(0) != 3) {
            throw b::value_error("bg_color must have shape (3,)");
        }
        auto arr = sb::as_c_array<double>(raw);
        const double* p = arr.data();
        return {p[0], p[1], p[2]};
    }
    auto seq = sb::snapshot_sequence_tuple(obj, "bg_color must be a 3-element sequence");
    if (seq.size() != 3) {
        throw b::value_error("bg_color must have 3 elements");
    }
    std::array<double, 3> out{};
    for (std::size_t i = 0; i < 3; ++i) {
        out[i] = PyFloat_AsDouble(seq[i].ptr());
        if (PyErr_Occurred()) {
            throw b::python_error();
        }
    }
    return out;
}

b::object vec_to_1d_f64(const std::vector<double>& v) {
    auto out = sb::alloc_c_array<double>({static_cast<Py_ssize_t>(v.size())});
    if (!v.empty()) {
        std::memcpy(out.mutable_data(), v.data(), v.size() * sizeof(double));
    }
    return b::cast<b::object>(out);
}

b::object vec_to_2d_f64(const std::vector<double>& v, Py_ssize_t rows, Py_ssize_t cols) {
    auto out = sb::alloc_c_array<double>({rows, cols});
    if (!v.empty()) {
        std::memcpy(out.mutable_data(), v.data(), v.size() * sizeof(double));
    }
    return b::cast<b::object>(out);
}

b::object vec_to_3d_f64(const std::vector<double>& v, Py_ssize_t d0, Py_ssize_t d1, Py_ssize_t d2) {
    auto out = sb::alloc_c_array<double>({d0, d1, d2});
    if (!v.empty()) {
        std::memcpy(out.mutable_data(), v.data(), v.size() * sizeof(double));
    }
    return b::cast<b::object>(out);
}

b::object vec_to_1d_i64(const std::vector<std::int64_t>& v) {
    auto out = sb::alloc_c_array<std::int64_t>({static_cast<Py_ssize_t>(v.size())});
    if (!v.empty()) {
        std::memcpy(out.mutable_data(), v.data(), v.size() * sizeof(std::int64_t));
    }
    return b::cast<b::object>(out);
}

struct ParsedInputs {
    sb::array_t<double, sb::array::c_style> means;
    sb::array_t<double, sb::array::c_style> scales;
    sb::array_t<double, sb::array::c_style> quats;
    sb::array_t<double, sb::array::c_style> opacities;
    sb::array_t<double, sb::array::c_style> colors;
    sb::array_t<double, sb::array::c_style> viewmat;
    sb::array_t<double, sb::array::c_style> K;
    std::size_t n_gaussians = 0;
    std::size_t height = 0;
    std::size_t width = 0;
    std::array<double, 3> bg_color{};
};

ParsedInputs parse_common_inputs(
    b::handle means_obj,
    b::handle scales_obj,
    b::handle quats_obj,
    b::handle opacities_obj,
    b::handle colors_obj,
    b::handle viewmat_obj,
    b::handle k_obj,
    Py_ssize_t height,
    Py_ssize_t width,
    b::handle bg_color_obj) {
    if (height <= 0 || width <= 0) {
        throw b::value_error("height and width must be positive integers");
    }

    auto m_raw = sb::as_array(means_obj, 2);
    ensure_real_numeric(m_raw, "means");
    ensure_shape_nxk(m_raw, -1, 3, "means");
    const Py_ssize_t n = m_raw.shape(0);

    auto s_raw = sb::as_array(scales_obj, 2);
    ensure_real_numeric(s_raw, "scales");
    ensure_shape_nxk(s_raw, n, 3, "scales");

    auto q_raw = sb::as_array(quats_obj, 2);
    ensure_real_numeric(q_raw, "quats");
    ensure_shape_nxk(q_raw, n, 4, "quats");

    auto o_raw = sb::as_array(opacities_obj, 1);
    ensure_real_numeric(o_raw, "opacities");
    if (o_raw.ndim() != 1 || o_raw.shape(0) != n) {
        throw b::value_error("opacities must have shape (N,)");
    }

    auto c_raw = sb::as_array(colors_obj, 2);
    ensure_real_numeric(c_raw, "colors");
    ensure_shape_nxk(c_raw, n, 3, "colors");

    auto v_raw = sb::as_array(viewmat_obj, 2);
    ensure_real_numeric(v_raw, "viewmat");
    ensure_shape_2d(v_raw, 4, 4, "viewmat");

    auto k_raw = sb::as_array(k_obj, 2);
    ensure_real_numeric(k_raw, "K");
    ensure_shape_2d(k_raw, 3, 3, "K");

    ParsedInputs parsed;
    parsed.means = sb::as_c_array<double>(m_raw);
    parsed.scales = sb::as_c_array<double>(s_raw);
    parsed.quats = sb::as_c_array<double>(q_raw);
    parsed.opacities = sb::as_c_array<double>(o_raw);
    parsed.colors = sb::as_c_array<double>(c_raw);
    parsed.viewmat = sb::as_c_array<double>(v_raw);
    parsed.K = sb::as_c_array<double>(k_raw);
    parsed.n_gaussians = static_cast<std::size_t>(n);
    parsed.height = static_cast<std::size_t>(height);
    parsed.width = static_cast<std::size_t>(width);
    parsed.bg_color = parse_bg_color(bg_color_obj);
    return parsed;
}

b::tuple py_rasterize_gaussians_3d(
    b::handle means_obj,
    b::handle scales_obj,
    b::handle quats_obj,
    b::handle opacities_obj,
    b::handle colors_obj,
    b::handle viewmat_obj,
    b::handle k_obj,
    Py_ssize_t height,
    Py_ssize_t width,
    b::handle bg_color_obj,
    double near_plane,
    double eps2d) {
    const ParsedInputs in = parse_common_inputs(
        means_obj, scales_obj, quats_obj, opacities_obj, colors_obj,
        viewmat_obj, k_obj, height, width, bg_color_obj);

    const double* means_p = in.n_gaussians > 0 ? in.means.data() : nullptr;
    const double* scales_p = in.n_gaussians > 0 ? in.scales.data() : nullptr;
    const double* quats_p = in.n_gaussians > 0 ? in.quats.data() : nullptr;
    const double* opacities_p = in.n_gaussians > 0 ? in.opacities.data() : nullptr;
    const double* colors_p = in.n_gaussians > 0 ? in.colors.data() : nullptr;
    const double* viewmat_p = in.viewmat.data();
    const double* k_p = in.K.data();

    v3d::GsplatForwardResult res;
    try {
        b::gil_scoped_release release;
        res = v3d::rasterize_gaussians_3d(
            means_p, scales_p, quats_p, opacities_p, colors_p,
            in.n_gaussians, viewmat_p, k_p,
            in.height, in.width, in.bg_color, near_plane, eps2d);
    } catch (const std::invalid_argument& e) {
        throw b::value_error(e.what());
    }

    const auto h = static_cast<Py_ssize_t>(res.height);
    const auto w = static_cast<Py_ssize_t>(res.width);
    return b::make_tuple(
        vec_to_3d_f64(res.image, h, w, 3),
        vec_to_2d_f64(res.depth, h, w),
        vec_to_2d_f64(res.alpha, h, w),
        vec_to_1d_i64(res.radii));
}

b::tuple py_rasterize_gaussians_3d_backward(
    b::handle means_obj,
    b::handle scales_obj,
    b::handle quats_obj,
    b::handle opacities_obj,
    b::handle colors_obj,
    b::handle viewmat_obj,
    b::handle k_obj,
    Py_ssize_t height,
    Py_ssize_t width,
    b::handle d_image_obj,
    b::handle d_depth_obj,
    b::handle d_alpha_obj,
    b::handle bg_color_obj,
    double near_plane,
    double eps2d) {
    const ParsedInputs in = parse_common_inputs(
        means_obj, scales_obj, quats_obj, opacities_obj, colors_obj,
        viewmat_obj, k_obj, height, width, bg_color_obj);

    sb::array_t<double, sb::array::c_style> d_img_arr;
    const double* d_img_p = nullptr;
    if (!d_image_obj.is_none()) {
        auto di_raw = sb::as_array(d_image_obj, 3);
        ensure_real_numeric(di_raw, "d_image");
        if (di_raw.ndim() != 3 || di_raw.shape(0) != height || di_raw.shape(1) != width || di_raw.shape(2) != 3) {
            throw b::value_error("d_image must have shape (height, width, 3)");
        }
        d_img_arr = sb::as_c_array<double>(di_raw);
        d_img_p = d_img_arr.data();
    }

    sb::array_t<double, sb::array::c_style> d_depth_arr;
    const double* d_depth_p = nullptr;
    if (!d_depth_obj.is_none()) {
        auto dd_raw = sb::as_array(d_depth_obj, 2);
        ensure_real_numeric(dd_raw, "d_depth");
        ensure_shape_2d(dd_raw, height, width, "d_depth");
        d_depth_arr = sb::as_c_array<double>(dd_raw);
        d_depth_p = d_depth_arr.data();
    }

    sb::array_t<double, sb::array::c_style> d_alpha_arr;
    const double* d_alpha_p = nullptr;
    if (!d_alpha_obj.is_none()) {
        auto da_raw = sb::as_array(d_alpha_obj, 2);
        ensure_real_numeric(da_raw, "d_alpha");
        ensure_shape_2d(da_raw, height, width, "d_alpha");
        d_alpha_arr = sb::as_c_array<double>(da_raw);
        d_alpha_p = d_alpha_arr.data();
    }

    const double* means_p = in.n_gaussians > 0 ? in.means.data() : nullptr;
    const double* scales_p = in.n_gaussians > 0 ? in.scales.data() : nullptr;
    const double* quats_p = in.n_gaussians > 0 ? in.quats.data() : nullptr;
    const double* opacities_p = in.n_gaussians > 0 ? in.opacities.data() : nullptr;
    const double* colors_p = in.n_gaussians > 0 ? in.colors.data() : nullptr;
    const double* viewmat_p = in.viewmat.data();
    const double* k_p = in.K.data();

    v3d::GsplatBackwardResult res;
    try {
        b::gil_scoped_release release;
        res = v3d::rasterize_gaussians_3d_backward(
            means_p, scales_p, quats_p, opacities_p, colors_p,
            in.n_gaussians, viewmat_p, k_p,
            in.height, in.width, d_img_p, d_depth_p, d_alpha_p,
            in.bg_color, near_plane, eps2d);
    } catch (const std::invalid_argument& e) {
        throw b::value_error(e.what());
    }

    const auto n = static_cast<Py_ssize_t>(in.n_gaussians);
    return b::make_tuple(
        vec_to_2d_f64(res.d_means, n, 3),
        vec_to_2d_f64(res.d_scales, n, 3),
        vec_to_2d_f64(res.d_quats, n, 4),
        vec_to_1d_f64(res.d_opacities),
        vec_to_2d_f64(res.d_colors, n, 3));
}

}  // namespace

namespace slimcv::bind_api {

void register_vision3d_gsplat_ext(nanobind::module_& m) {
    b::module_ target = m;
    const std::string mod_name = b::cast<std::string>(m.attr("__name__"));
    const std::string suffix = "vision3d";
    if (mod_name.size() < suffix.size() ||
        mod_name.compare(mod_name.size() - suffix.size(), suffix.size(), suffix) != 0) {
        if (b::hasattr(m, "vision3d")) {
            target = b::borrow<b::module_>(m.attr("vision3d"));
        } else {
            target = m.def_submodule("vision3d", "3D vision processing");
        }
    }

    target.def(
        "rasterize_gaussians_3d",
        &py_rasterize_gaussians_3d,
        "means"_a,
        "scales"_a,
        "quats"_a,
        "opacities"_a,
        "colors"_a,
        "viewmat"_a,
        "K"_a,
        "height"_a,
        "width"_a,
        "bg_color"_a = b::make_tuple(0.0, 0.0, 0.0),
        "near_plane"_a = 0.05,
        "eps2d"_a = 0.3,
        "Differentiable 3D Gaussian Splatting forward EWA rasterizer returning "
        "(image, depth, alpha, radii).");

    target.def(
        "rasterize_gaussians_3d_backward",
        &py_rasterize_gaussians_3d_backward,
        "means"_a,
        "scales"_a,
        "quats"_a,
        "opacities"_a,
        "colors"_a,
        "viewmat"_a,
        "K"_a,
        "height"_a,
        "width"_a,
        "d_image"_a,
        "d_depth"_a = b::none(),
        "d_alpha"_a = b::none(),
        "bg_color"_a = b::make_tuple(0.0, 0.0, 0.0),
        "near_plane"_a = 0.05,
        "eps2d"_a = 0.3,
        "Analytical vector-Jacobian product (VJP) for rasterize_gaussians_3d returning "
        "(d_means, d_scales, d_quats, d_opacities, d_colors).");

    static PyMethodDef functions[] = {
        SLIMCV_EXPOSE_SIGNATURE(
            rasterize_gaussians_3d,
            "means, scales, quats, opacities, colors, viewmat, K, height, width, "
            "bg_color=(0.0, 0.0, 0.0), near_plane=0.05, eps2d=0.3"),
        SLIMCV_EXPOSE_SIGNATURE(
            rasterize_gaussians_3d_backward,
            "means, scales, quats, opacities, colors, viewmat, K, height, width, "
            "d_image, d_depth=None, d_alpha=None, "
            "bg_color=(0.0, 0.0, 0.0), near_plane=0.05, eps2d=0.3"),
    };
    for (auto& def : functions) {
        sb::expose_signature(target, def);
    }

    if (b::hasattr(target, "__all__")) {
        b::list all = b::cast<b::list>(target.attr("__all__"));
        for (const char* name : {"rasterize_gaussians_3d", "rasterize_gaussians_3d_backward"}) {
            b::str py_name(name);
            if (PySequence_Contains(all.ptr(), py_name.ptr()) == 0) {
                all.append(std::move(py_name));
            }
        }
    }
}

}  // namespace slimcv::bind_api
