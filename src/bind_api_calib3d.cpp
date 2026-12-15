#include "bind_api_common.hpp"
#include "bind_pixel_type.hpp"
#include "slimcv/calib3d.hpp"
#include "slimcv/lie.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <array>
#include <cctype>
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

std::string to_lower_ascii(std::string s) {
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

slimcv::UsacScore parse_usac_method(const std::string& method) {
    const std::string key = to_lower_ascii(method);
    if (key == "magsac++" || key == "magsac_pp" || key == "magsac") {
        return slimcv::UsacScore::magsac_pp;
    }
    if (key == "msac") {
        return slimcv::UsacScore::msac;
    }
    if (key == "ransac") {
        return slimcv::UsacScore::ransac;
    }
    throw nb::value_error(("unsupported USAC method: '" + method + "'").c_str());
}

slimcv::UsacSampler parse_usac_sampler(const std::string& sampler) {
    const std::string key = to_lower_ascii(sampler);
    if (key == "prosac") return slimcv::UsacSampler::prosac;
    if (key == "uniform") return slimcv::UsacSampler::uniform;
    if (key == "napsac") return slimcv::UsacSampler::napsac;
    throw nb::value_error(("unsupported USAC sampler: '" + sampler + "'").c_str());
}

slimcv::UsacOptions make_usac_options(double threshold, double confidence, std::size_t max_iterations,
                                      const std::string& method, const std::string& sampler,
                                      std::uint64_t seed) {
    if (!std::isfinite(threshold) || threshold <= 0.0) {
        throw nb::value_error("threshold must be a finite positive number");
    }
    if (!std::isfinite(confidence) || confidence <= 0.0 || confidence >= 1.0) {
        throw nb::value_error("confidence must be strictly between 0 and 1");
    }
    if (max_iterations == 0) {
        throw nb::value_error("max_iterations must be at least 1");
    }
    slimcv::UsacOptions opt;
    opt.threshold = threshold;
    opt.confidence = confidence;
    opt.max_iterations = max_iterations;
    opt.score = parse_usac_method(method);
    opt.sampler = parse_usac_sampler(sampler);
    opt.seed = seed;
    return opt;
}

b::array_t<double, b::array::c_style> require_mat_3x3(nb::handle obj, const char* name) {
    auto arr = b::as_c_array<double>(obj);
    if (arr.ndim() != 2 || arr.shape(0) != 3 || arr.shape(1) != 3) {
        throw nb::value_error((std::string(name) + " must have shape (3, 3)").c_str());
    }
    return arr;
}

void parse_proj_3x3(nb::handle obj, double out[9], const char* name) {
    auto arr = b::as_c_array<double>(obj);
    if (arr.ndim() != 2 || arr.shape(0) != 3 || (arr.shape(1) != 3 && arr.shape(1) != 4)) {
        throw nb::value_error((std::string(name) + " must have shape (3, 3) or (3, 4)").c_str());
    }
    const Py_ssize_t cols = arr.shape(1);
    const double* d = arr.data();
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            out[3 * r + c] = d[r * cols + c];
        }
    }
}

b::array_t<double, b::array::c_style> require_proj_3x4(nb::handle obj, const char* name) {
    auto arr = b::as_c_array<double>(obj);
    if (arr.ndim() != 2 || arr.shape(0) != 3 || arr.shape(1) != 4) {
        throw nb::value_error((std::string(name) + " must have shape (3, 4)").c_str());
    }
    return arr;
}

b::array_t<double, b::array::c_style> require_pts_nxk(nb::handle obj, Py_ssize_t k, const char* name) {
    auto arr = b::as_c_array<double>(obj);
    if (arr.ndim() != 2 || arr.shape(1) != k) {
        throw nb::value_error((std::string(name) + " must have shape (N, " + std::to_string(k) + ")").c_str());
    }
    return arr;
}

void parse_vec3(nb::handle obj, double out[3], const char* name) {
    auto arr = b::as_c_array<double>(obj);
    if (arr.size() != 3 || arr.ndim() > 2) {
        throw nb::value_error((std::string(name) + " must have 3 elements").c_str());
    }
    std::copy_n(arr.data(), 3, out);
}

std::vector<double> parse_dist_coeffs(nb::handle obj) {
    if (obj.is_none()) return {};
    auto arr = b::as_c_array<double>(obj);
    if (arr.ndim() > 2) {
        throw nb::value_error("dist_coeffs must be 1D");
    }
    return std::vector<double>(arr.data(), arr.data() + arr.size());
}

slimcv::GaussianBorder parse_remap_border(const std::string& mode) {
    if (mode == "constant") return slimcv::GaussianBorder::constant;
    if (mode == "nearest" || mode == "edge") return slimcv::GaussianBorder::nearest;
    if (mode == "reflect" || mode == "grid-mirror") return slimcv::GaussianBorder::reflect;
    if (mode == "mirror") return slimcv::GaussianBorder::mirror;
    if (mode == "wrap") return slimcv::GaussianBorder::wrap;
    throw nb::value_error(("unsupported boundary mode: '" + mode + "'").c_str());
}

slimcv::RemapOrder parse_remap_order(nb::handle order_obj) {
    if (PyIndex_Check(order_obj.ptr()) &&
        (!PyArray_Check(order_obj.ptr()) || nb::borrow<b::array>(order_obj).ndim() == 0)) {
        const auto ord = PyNumber_AsSsize_t(order_obj.ptr(), PyExc_OverflowError);
        if (ord == -1 && PyErr_Occurred()) throw nb::python_error();
        if (ord < 0 || ord > 6) {
            throw nb::value_error("remap order must be in 0..6");
        }
        return static_cast<slimcv::RemapOrder>(ord);
    }
    if (PyUnicode_Check(order_obj.ptr())) {
        const auto s = to_lower_ascii(nb::cast<std::string>(order_obj));
        if (s == "nearest") return slimcv::RemapOrder::nearest;
        if (s == "linear" || s == "bilinear") return slimcv::RemapOrder::linear;
        if (s == "quadratic") return slimcv::RemapOrder::quadratic;
        if (s == "cubic" || s == "bicubic") return slimcv::RemapOrder::cubic;
        if (s == "quartic") return slimcv::RemapOrder::quartic;
        if (s == "quintic") return slimcv::RemapOrder::quintic;
        if (s == "lanczos" || s == "lanczos3") return slimcv::RemapOrder::lanczos;
    }
    throw nb::value_error("invalid remap order");
}

b::array alloc_typed_array(const std::vector<Py_ssize_t>& shape, int typenum) {
    switch (typenum) {
        case NPY_BOOL: return b::alloc_c_array<bool>(shape);
        case NPY_UBYTE: return b::alloc_c_array<std::uint8_t>(shape);
        case NPY_BYTE: return b::alloc_c_array<std::int8_t>(shape);
        case NPY_USHORT: return b::alloc_c_array<std::uint16_t>(shape);
        case NPY_SHORT: return b::alloc_c_array<std::int16_t>(shape);
        case NPY_UINT: return b::alloc_c_array<std::uint32_t>(shape);
        case NPY_INT: return b::alloc_c_array<std::int32_t>(shape);
        case NPY_ULONG:
            return (sizeof(unsigned long) == 4)
                ? b::array(b::alloc_c_array<std::uint32_t>(shape))
                : b::array(b::alloc_c_array<std::uint64_t>(shape));
        case NPY_LONG:
            return (sizeof(long) == 4)
                ? b::array(b::alloc_c_array<std::int32_t>(shape))
                : b::array(b::alloc_c_array<std::int64_t>(shape));
        case NPY_ULONGLONG: return b::alloc_c_array<std::uint64_t>(shape);
        case NPY_LONGLONG: return b::alloc_c_array<std::int64_t>(shape);
        case NPY_FLOAT: return b::alloc_c_array<float>(shape);
        case NPY_DOUBLE: return b::alloc_c_array<double>(shape);
        default:
            throw nb::type_error("unsupported image dtype");
    }
}

struct PyCalibrateResult {
    double rms = 0.0;
    nb::object camera_matrix;
    nb::object dist_coeffs;
    nb::object rvecs;
    nb::object tvecs;
    bool converged = false;
};

nb::object project_points_py(
    nb::handle pts3d_obj,
    nb::handle rvec_obj,
    nb::handle tvec_obj,
    nb::handle K_obj,
    nb::handle dist_obj,
    const std::string& model_str,
    bool return_jacobian) {
    const auto model = slimcv::calib3d::parse_distortion_model(model_str);
    auto pts_raw = b::as_c_array<double>(pts3d_obj);
    Py_ssize_t n = 0;
    if (pts_raw.ndim() == 1 && pts_raw.shape(0) == 3) {
        n = 1;
    } else if (pts_raw.ndim() == 2 && pts_raw.shape(1) == 3) {
        n = pts_raw.shape(0);
    } else {
        throw nb::value_error("points_3d must have shape (N, 3) or (3,)");
    }

    auto r_arr = b::as_c_array<double>(rvec_obj);
    double R[9]{}, rvec[3]{};
    if (r_arr.ndim() == 2 && r_arr.shape(0) == 3 && r_arr.shape(1) == 3) {
        std::copy_n(r_arr.data(), 9, R);
        slimcv::lie::so3_log(R, rvec);
    } else if (r_arr.size() == 3 && r_arr.ndim() <= 2) {
        std::copy_n(r_arr.data(), 3, rvec);
        slimcv::lie::so3_exp(rvec, R);
    } else {
        throw nb::value_error("rvec must have shape (3,) or be a (3, 3) rotation matrix");
    }

    double t[3]{};
    parse_vec3(tvec_obj, t, "tvec");
    auto K = require_mat_3x3(K_obj, "K");
    const auto dist = parse_dist_coeffs(dist_obj);

    auto out_pts = b::alloc_c_array<double>({n, Py_ssize_t{2}});
    if (!return_jacobian) {
        bool ok = false;
        {
            nb::gil_scoped_release release;
            ok = slimcv::calib3d::project_points(
                pts_raw.data(), static_cast<std::size_t>(n),
                R, t, K.data(), dist, model, out_pts.mutable_data());
        }
        if (!ok) throw std::runtime_error("project_points failed");
        return out_pts;
    }

    const Py_ssize_t j_cols = static_cast<Py_ssize_t>(10 + dist.size());
    auto out_jac = b::alloc_c_array<double>({2 * n, j_cols});
    bool ok = false;
    {
        nb::gil_scoped_release release;
        ok = slimcv::calib3d::project_points(
            pts_raw.data(), static_cast<std::size_t>(n),
            R, t, K.data(), dist, model, out_pts.mutable_data(),
            out_jac.mutable_data(), rvec);
    }
    if (!ok) throw std::runtime_error("project_points failed");
    return nb::make_tuple(std::move(out_pts), std::move(out_jac));
}

nb::object undistort_points_py(
    nb::handle pts_obj,
    nb::handle K_obj,
    nb::handle dist_obj,
    nb::handle R_obj,
    nb::handle P_obj,
    const std::string& model_str,
    int max_iters,
    double tol) {
    if (max_iters <= 0) throw nb::value_error("max_iters must be positive");
    if (!std::isfinite(tol) || tol <= 0.0) throw nb::value_error("tol must be positive and finite");
    const auto model = slimcv::calib3d::parse_distortion_model(model_str);
    auto pts = require_pts_nxk(pts_obj, 2, "points");
    auto K = require_mat_3x3(K_obj, "K");
    const auto dist = parse_dist_coeffs(dist_obj);

    double R_buf[9]{}, P_buf[9]{};
    const double* R_ptr = nullptr;
    const double* P_ptr = nullptr;
    if (!R_obj.is_none()) {
        auto R_arr = require_mat_3x3(R_obj, "R");
        std::copy_n(R_arr.data(), 9, R_buf);
        R_ptr = R_buf;
    }
    if (!P_obj.is_none()) {
        parse_proj_3x3(P_obj, P_buf, "P");
        P_ptr = P_buf;
    }

    const Py_ssize_t n = pts.shape(0);
    auto out = b::alloc_c_array<double>({n, Py_ssize_t{2}});
    bool ok = false;
    {
        nb::gil_scoped_release release;
        ok = slimcv::calib3d::undistort_points(
            pts.data(), static_cast<std::size_t>(n),
            K.data(), dist, model, out.mutable_data(),
            R_ptr, P_ptr, max_iters, tol);
    }
    if (!ok) throw std::runtime_error("undistort_points failed");
    return out;
}

nb::tuple init_undistort_rectify_map_py(
    nb::handle K_obj,
    nb::handle dist_obj,
    nb::handle R_obj,
    nb::handle P_obj,
    nb::handle image_shape_obj,
    const std::string& model_str,
    nb::handle dtype_obj) {
    const auto model = slimcv::calib3d::parse_distortion_model(model_str);
    auto K = require_mat_3x3(K_obj, "K");
    const auto dist = parse_dist_coeffs(dist_obj);

    if (!PySequence_Check(image_shape_obj.ptr()) || nb::len(image_shape_obj) != 2) {
        throw nb::value_error("image_shape must be a 2-element sequence (height, width)");
    }
    const Py_ssize_t h = nb::cast<Py_ssize_t>(nb::steal<nb::object>(PySequence_GetItem(image_shape_obj.ptr(), 0)));
    const Py_ssize_t w = nb::cast<Py_ssize_t>(nb::steal<nb::object>(PySequence_GetItem(image_shape_obj.ptr(), 1)));
    if (h < 0 || w < 0) throw nb::value_error("image_shape dimensions must be non-negative");

    double R_buf[9]{}, P_buf[9]{};
    const double* R_ptr = nullptr;
    const double* P_ptr = nullptr;
    if (!R_obj.is_none()) {
        auto R_arr = require_mat_3x3(R_obj, "R");
        std::copy_n(R_arr.data(), 9, R_buf);
        R_ptr = R_buf;
    }
    if (!P_obj.is_none()) {
        parse_proj_3x3(P_obj, P_buf, "P");
        P_ptr = P_buf;
    }

    bool use_f32 = true;
    if (PyUnicode_Check(dtype_obj.ptr())) {
        const auto s = to_lower_ascii(nb::cast<std::string>(dtype_obj));
        if (s == "float32" || s == "f4") use_f32 = true;
        else if (s == "float64" || s == "f8") use_f32 = false;
        else throw nb::value_error("dtype must be 'float32' or 'float64'");
    } else {
        auto np = nb::module_::import_("numpy");
        auto dt = nb::cast<b::dtype>(np.attr("dtype")(dtype_obj));
        if (dt.num() == NPY_FLOAT) use_f32 = true;
        else if (dt.num() == NPY_DOUBLE) use_f32 = false;
        else throw nb::type_error("dtype must be float32 or float64");
    }

    if (use_f32) {
        auto my = b::alloc_c_array<float>({h, w});
        auto mx = b::alloc_c_array<float>({h, w});
        bool ok = false;
        {
            nb::gil_scoped_release release;
            ok = slimcv::calib3d::init_undistort_rectify_map_f32(
                K.data(), dist, model, R_ptr, P_ptr,
                static_cast<std::size_t>(h), static_cast<std::size_t>(w),
                my.mutable_data(), mx.mutable_data());
        }
        if (!ok) throw std::runtime_error("init_undistort_rectify_map failed");
        return nb::make_tuple(std::move(my), std::move(mx));
    }
    auto my = b::alloc_c_array<double>({h, w});
    auto mx = b::alloc_c_array<double>({h, w});
    bool ok = false;
    {
        nb::gil_scoped_release release;
        ok = slimcv::calib3d::init_undistort_rectify_map(
            K.data(), dist, model, R_ptr, P_ptr,
            static_cast<std::size_t>(h), static_cast<std::size_t>(w),
            my.mutable_data(), mx.mutable_data());
    }
    if (!ok) throw std::runtime_error("init_undistort_rectify_map failed");
    return nb::make_tuple(std::move(my), std::move(mx));
}

nb::object undistort_image_py(
    nb::handle image_obj,
    nb::handle K_obj,
    nb::handle dist_obj,
    nb::handle new_K_obj,
    const std::string& model_str,
    nb::handle order_obj,
    const std::string& mode_str,
    double cval,
    bool prefilter) {
    const auto model = slimcv::calib3d::parse_distortion_model(model_str);
    slimcv::RemapOptions ropts;
    ropts.order = parse_remap_order(order_obj);
    ropts.border = parse_remap_border(mode_str);
    ropts.cval = cval;
    ropts.prefilter = prefilter;

    auto img = b::as_array(image_obj);
    b::check_array_storage_with_buffers(img);
    if (!b::is_native_byteorder(img.dtype())) {
        img = nb::cast<b::array>(img.attr("astype")(img.dtype().attr("newbyteorder")("=")));
    }
    img = b::prepare_aligned_c_array(img, true, "unable to prepare contiguous image array");
    if (img.ndim() != 2 && img.ndim() != 3) {
        throw nb::value_error("image must have shape (H, W) or (H, W, C)");
    }
    const auto dt = img.dtype();
    if (!std::strchr("biuf", dt.kind()) || dt.itemsize() > 8) {
        throw nb::type_error("expected a real numeric image");
    }
    const bool was_f16 = (dt.num() == NPY_HALF);
    if (was_f16) {
        img = b::as_c_array<float>(img);
    }

    auto K = require_mat_3x3(K_obj, "K");
    const auto dist = parse_dist_coeffs(dist_obj);
    double new_K_buf[9]{};
    const double* new_K_ptr = nullptr;
    if (!new_K_obj.is_none()) {
        auto nk = require_mat_3x3(new_K_obj, "new_K");
        std::copy_n(nk.data(), 9, new_K_buf);
        new_K_ptr = new_K_buf;
    }

    const std::size_t h = static_cast<std::size_t>(img.shape(0));
    const std::size_t w = static_cast<std::size_t>(img.shape(1));
    const std::size_t ch = (img.ndim() == 3) ? static_cast<std::size_t>(img.shape(2)) : 1;
    std::vector<Py_ssize_t> out_shape = (img.ndim() == 3)
        ? std::vector<Py_ssize_t>{img.shape(0), img.shape(1), img.shape(2)}
        : std::vector<Py_ssize_t>{img.shape(0), img.shape(1)};

    const auto pt = b::pixel_type(img.dtype());
    auto out = alloc_typed_array(out_shape, img.dtype().num());
    bool ok = false;
    {
        nb::gil_scoped_release release;
        ok = slimcv::calib3d::undistort_image(
            img.data(), out.mutable_data(), pt, h, w, ch,
            K.data(), dist, model, new_K_ptr, ropts);
    }
    if (!ok) throw std::runtime_error("undistort_image failed");
    if (was_f16) {
        auto np = nb::module_::import_("numpy");
        return out.attr("astype")(np.attr("float16"));
    }
    return out;
}

PyCalibrateResult calibrate_camera_py(
    nb::handle obj_views_obj,
    nb::handle img_views_obj,
    nb::handle image_shape_obj,
    const std::string& model_str,
    std::size_t n_dist,
    bool fix_skew,
    std::size_t max_iters) {
    slimcv::calib3d::CalibrateOptions opts;
    opts.model = slimcv::calib3d::parse_distortion_model(model_str);
    opts.n_dist = n_dist;
    opts.fix_skew = fix_skew;
    opts.max_iters = max_iters;

    if (!image_shape_obj.is_none()) {
        if (!PySequence_Check(image_shape_obj.ptr()) || nb::len(image_shape_obj) != 2) {
            throw nb::value_error("image_shape must be None or (height, width)");
        }
        opts.image_height = nb::cast<std::size_t>(nb::steal<nb::object>(PySequence_GetItem(image_shape_obj.ptr(), 0)));
        opts.image_width = nb::cast<std::size_t>(nb::steal<nb::object>(PySequence_GetItem(image_shape_obj.ptr(), 1)));
    }

    if (!PySequence_Check(obj_views_obj.ptr()) || !PySequence_Check(img_views_obj.ptr())) {
        throw nb::type_error("object_points and image_points must be sequences of arrays");
    }
    const Py_ssize_t n_views = static_cast<Py_ssize_t>(nb::len(obj_views_obj));
    if (static_cast<std::size_t>(n_views) != nb::len(img_views_obj) || n_views < 2) {
        throw nb::value_error("expected matching sequences of at least 2 views");
    }

    std::vector<b::array_t<double, b::array::c_style>> obj_hold;
    std::vector<b::array_t<double, b::array::c_style>> img_hold;
    std::vector<const double*> obj_ptrs(static_cast<std::size_t>(n_views));
    std::vector<const double*> img_ptrs(static_cast<std::size_t>(n_views));
    std::vector<std::size_t> counts(static_cast<std::size_t>(n_views));
    obj_hold.reserve(static_cast<std::size_t>(n_views));
    img_hold.reserve(static_cast<std::size_t>(n_views));

    for (Py_ssize_t v = 0; v < n_views; ++v) {
        auto o_item = nb::steal<nb::object>(PySequence_GetItem(obj_views_obj.ptr(), v));
        auto i_item = nb::steal<nb::object>(PySequence_GetItem(img_views_obj.ptr(), v));
        auto o_arr = require_pts_nxk(o_item, 3, "object_points[v]");
        auto i_arr = require_pts_nxk(i_item, 2, "image_points[v]");
        if (o_arr.shape(0) != i_arr.shape(0) || o_arr.shape(0) < 4) {
            throw nb::value_error("each view must have matching >= 4 object and image points");
        }
        obj_ptrs[static_cast<std::size_t>(v)] = o_arr.data();
        img_ptrs[static_cast<std::size_t>(v)] = i_arr.data();
        counts[static_cast<std::size_t>(v)] = static_cast<std::size_t>(o_arr.shape(0));
        obj_hold.push_back(std::move(o_arr));
        img_hold.push_back(std::move(i_arr));
    }

    slimcv::calib3d::CalibrateResult res;
    {
        nb::gil_scoped_release release;
        res = slimcv::calib3d::calibrate_camera(obj_ptrs, img_ptrs, counts, opts);
    }
    if (res.rvecs.size() != counts.size() || res.tvecs.size() != counts.size()) {
        throw std::runtime_error("calibrate_camera failed to initialize poses for all views");
    }

    auto K_arr = b::alloc_c_array<double>({3, 3});
    std::copy_n(res.camera_matrix.data(), 9, K_arr.mutable_data());

    auto d_arr = b::alloc_c_array<double>({static_cast<Py_ssize_t>(res.dist_coeffs.size())});
    if (!res.dist_coeffs.empty()) {
        std::copy(res.dist_coeffs.begin(), res.dist_coeffs.end(), d_arr.mutable_data());
    }

    auto r_arr = b::alloc_c_array<double>({n_views, Py_ssize_t{3}});
    auto t_arr = b::alloc_c_array<double>({n_views, Py_ssize_t{3}});
    for (Py_ssize_t v = 0; v < n_views; ++v) {
        std::copy_n(res.rvecs[static_cast<std::size_t>(v)].data(), 3, r_arr.mutable_data() + 3 * v);
        std::copy_n(res.tvecs[static_cast<std::size_t>(v)].data(), 3, t_arr.mutable_data() + 3 * v);
    }

    PyCalibrateResult out;
    out.rms = res.rms;
    out.camera_matrix = nb::cast<nb::object>(std::move(K_arr));
    out.dist_coeffs = nb::cast<nb::object>(std::move(d_arr));
    out.rvecs = nb::cast<nb::object>(std::move(r_arr));
    out.tvecs = nb::cast<nb::object>(std::move(t_arr));
    out.converged = res.converged;
    return out;
}

nb::object find_essential_matrix_5pt_py(
    nb::handle pts1_obj,
    nb::handle pts2_obj,
    nb::handle K1_obj,
    nb::handle K2_obj,
    nb::handle threshold_obj,
    double confidence,
    std::size_t max_iterations,
    const std::string& method,
    const std::string& sampler,
    std::uint64_t seed,
    bool return_all_candidates) {
    auto pts1 = require_pts_nxk(pts1_obj, 2, "pts1");
    auto pts2 = require_pts_nxk(pts2_obj, 2, "pts2");
    if (pts1.shape(0) != pts2.shape(0)) {
        throw nb::value_error("pts1 and pts2 must have the same number of points");
    }
    const Py_ssize_t n = pts1.shape(0);

    double K1_buf[9]{}, K2_buf[9]{};
    const double* K1_ptr = nullptr;
    const double* K2_ptr = nullptr;
    if (!K1_obj.is_none()) {
        auto k1 = require_mat_3x3(K1_obj, "K1");
        std::copy_n(k1.data(), 9, K1_buf);
        K1_ptr = K1_buf;
    }
    if (!K2_obj.is_none()) {
        auto k2 = require_mat_3x3(K2_obj, "K2");
        std::copy_n(k2.data(), 9, K2_buf);
        K2_ptr = K2_buf;
    }

    if (return_all_candidates) {
        if (n < 5) throw nb::value_error("at least 5 point pairs required");
        std::vector<double> p1(10), p2(10);
        if (K1_ptr != nullptr) {
            const double* K2_eff = K2_ptr ? K2_ptr : K1_ptr;
            std::vector<double> empty_dist;
            slimcv::calib3d::undistort_points(pts1.data(), 5, K1_ptr, empty_dist,
                                              slimcv::calib3d::DistortionModel::pinhole, p1.data());
            slimcv::calib3d::undistort_points(pts2.data(), 5, K2_eff, empty_dist,
                                              slimcv::calib3d::DistortionModel::pinhole, p2.data());
        } else {
            std::copy_n(pts1.data(), 10, p1.data());
            std::copy_n(pts2.data(), 10, p2.data());
        }
        std::vector<std::array<double, 9>> cands;
        {
            nb::gil_scoped_release release;
            cands = slimcv::calib3d::essential_5pt_minimal(p1.data(), p2.data());
        }
        const Py_ssize_t m = static_cast<Py_ssize_t>(cands.size());
        auto arr = b::alloc_c_array<double>({m, Py_ssize_t{3}, Py_ssize_t{3}});
        for (Py_ssize_t i = 0; i < m; ++i) {
            std::copy_n(cands[static_cast<std::size_t>(i)].data(), 9, arr.mutable_data() + 9 * i);
        }
        return arr;
    }

    const double default_thr = (K1_ptr != nullptr) ? 1.0 : 1e-3;
    const double threshold = threshold_obj.is_none() ? default_thr : nb::cast<double>(threshold_obj);
    const auto opt = make_usac_options(threshold, confidence, max_iterations, method, sampler, seed);

    slimcv::UsacResult res;
    {
        nb::gil_scoped_release release;
        res = slimcv::calib3d::find_essential_matrix_5pt(
            pts1.data(), pts2.data(), static_cast<std::size_t>(n), K1_ptr, K2_ptr, opt);
    }

    auto E_arr = b::alloc_c_array<double>({3, 3});
    if (res.success && res.model.size() == 9) {
        std::copy_n(res.model.data(), 9, E_arr.mutable_data());
    } else {
        std::fill_n(E_arr.mutable_data(), 9, std::numeric_limits<double>::quiet_NaN());
    }
    auto mask_arr = b::alloc_c_array<bool>({n});
    bool* mptr = mask_arr.mutable_data();
    if (res.success && res.inliers.size() == static_cast<std::size_t>(n)) {
        for (Py_ssize_t i = 0; i < n; ++i) mptr[i] = (res.inliers[static_cast<std::size_t>(i)] != 0);
    } else {
        std::fill_n(mptr, static_cast<std::size_t>(n), false);
    }
    return nb::make_tuple(std::move(E_arr), std::move(mask_arr));
}

nb::object find_fundamental_matrix_7pt_py(
    nb::handle pts1_obj,
    nb::handle pts2_obj,
    double threshold,
    double confidence,
    std::size_t max_iterations,
    const std::string& method,
    const std::string& sampler,
    std::uint64_t seed,
    bool return_all_candidates) {
    auto pts1 = require_pts_nxk(pts1_obj, 2, "pts1");
    auto pts2 = require_pts_nxk(pts2_obj, 2, "pts2");
    if (pts1.shape(0) != pts2.shape(0)) {
        throw nb::value_error("pts1 and pts2 must have the same number of points");
    }
    const Py_ssize_t n = pts1.shape(0);

    if (return_all_candidates) {
        if (n < 7) throw nb::value_error("at least 7 point pairs required");
        std::vector<std::array<double, 9>> cands;
        {
            nb::gil_scoped_release release;
            cands = slimcv::calib3d::fundamental_7pt_minimal(pts1.data(), pts2.data());
        }
        const Py_ssize_t m = static_cast<Py_ssize_t>(cands.size());
        auto arr = b::alloc_c_array<double>({m, Py_ssize_t{3}, Py_ssize_t{3}});
        for (Py_ssize_t i = 0; i < m; ++i) {
            std::copy_n(cands[static_cast<std::size_t>(i)].data(), 9, arr.mutable_data() + 9 * i);
        }
        return arr;
    }

    const auto opt = make_usac_options(threshold, confidence, max_iterations, method, sampler, seed);
    slimcv::UsacResult res;
    {
        nb::gil_scoped_release release;
        res = slimcv::calib3d::find_fundamental_matrix_7pt(
            pts1.data(), pts2.data(), static_cast<std::size_t>(n), opt);
    }

    auto F_arr = b::alloc_c_array<double>({3, 3});
    if (res.success && res.model.size() == 9) {
        std::copy_n(res.model.data(), 9, F_arr.mutable_data());
    } else {
        std::fill_n(F_arr.mutable_data(), 9, std::numeric_limits<double>::quiet_NaN());
    }
    auto mask_arr = b::alloc_c_array<bool>({n});
    bool* mptr = mask_arr.mutable_data();
    if (res.success && res.inliers.size() == static_cast<std::size_t>(n)) {
        for (Py_ssize_t i = 0; i < n; ++i) mptr[i] = (res.inliers[static_cast<std::size_t>(i)] != 0);
    } else {
        std::fill_n(mptr, static_cast<std::size_t>(n), false);
    }
    return nb::make_tuple(std::move(F_arr), std::move(mask_arr));
}

nb::tuple recover_pose_py(
    nb::handle E_obj,
    nb::handle pts1_obj,
    nb::handle pts2_obj,
    nb::handle K1_obj,
    nb::handle K2_obj,
    nb::handle mask_obj,
    double distance_thresh) {
    auto E = require_mat_3x3(E_obj, "E");
    auto pts1 = require_pts_nxk(pts1_obj, 2, "pts1");
    auto pts2 = require_pts_nxk(pts2_obj, 2, "pts2");
    if (pts1.shape(0) != pts2.shape(0)) {
        throw nb::value_error("pts1 and pts2 must have the same number of points");
    }
    const Py_ssize_t n = pts1.shape(0);

    double K1_buf[9]{}, K2_buf[9]{};
    const double* K1_ptr = nullptr;
    const double* K2_ptr = nullptr;
    if (!K1_obj.is_none()) {
        auto k1 = require_mat_3x3(K1_obj, "K1");
        std::copy_n(k1.data(), 9, K1_buf);
        K1_ptr = K1_buf;
    }
    if (!K2_obj.is_none()) {
        auto k2 = require_mat_3x3(K2_obj, "K2");
        std::copy_n(k2.data(), 9, K2_buf);
        K2_ptr = K2_buf;
    }

    std::vector<std::uint8_t> in_mask;
    const std::uint8_t* in_mask_ptr = nullptr;
    if (!mask_obj.is_none()) {
        auto m_arr = b::as_c_array<bool>(mask_obj);
        if (m_arr.ndim() != 1 || m_arr.shape(0) != n) {
            throw nb::value_error("mask must be a 1D array of length N");
        }
        in_mask.resize(static_cast<std::size_t>(n));
        for (Py_ssize_t i = 0; i < n; ++i) {
            in_mask[static_cast<std::size_t>(i)] = m_arr.data()[i] ? 1 : 0;
        }
        in_mask_ptr = in_mask.data();
    }

    slimcv::calib3d::RecoverPoseResult res;
    {
        nb::gil_scoped_release release;
        res = slimcv::calib3d::recover_pose(
            E.data(), pts1.data(), pts2.data(), static_cast<std::size_t>(n),
            K1_ptr, K2_ptr, in_mask_ptr, distance_thresh);
    }
    if (!res.success) throw std::runtime_error("recover_pose failed");

    auto R_arr = b::alloc_c_array<double>({3, 3});
    auto t_arr = b::alloc_c_array<double>({3});
    std::copy_n(res.R.data(), 9, R_arr.mutable_data());
    std::copy_n(res.t.data(), 3, t_arr.mutable_data());

    auto mask_out = b::alloc_c_array<bool>({n});
    bool* mptr = mask_out.mutable_data();
    for (Py_ssize_t i = 0; i < n; ++i) {
        mptr[i] = (res.mask[static_cast<std::size_t>(i)] != 0);
    }
    return nb::make_tuple(res.inlier_count, std::move(R_arr), std::move(t_arr), std::move(mask_out));
}

nb::tuple solve_pnp_p3p_py(
    nb::handle obj_pts_obj,
    nb::handle img_pts_obj,
    nb::handle K_obj,
    nb::handle dist_obj,
    const std::string& model_str,
    bool use_ransac,
    double threshold,
    double confidence,
    std::size_t max_iterations,
    const std::string& method,
    const std::string& sampler,
    std::uint64_t seed,
    bool return_all_candidates) {
    const auto model = slimcv::calib3d::parse_distortion_model(model_str);
    auto obj = require_pts_nxk(obj_pts_obj, 3, "object_points");
    auto img = require_pts_nxk(img_pts_obj, 2, "image_points");
    if (obj.shape(0) != img.shape(0) || obj.shape(0) < 3) {
        throw nb::value_error("object_points and image_points must have matching length N >= 3");
    }
    auto K = require_mat_3x3(K_obj, "K");
    const auto dist = parse_dist_coeffs(dist_obj);
    const Py_ssize_t n = obj.shape(0);

    if (return_all_candidates) {
        std::vector<double> norm_pts(6);
        slimcv::calib3d::undistort_points(img.data(), 3, K.data(), dist, model, norm_pts.data());
        std::vector<slimcv::calib3d::PoseCandidate> cands;
        {
            nb::gil_scoped_release release;
            cands = slimcv::calib3d::pnp_p3p_minimal(obj.data(), norm_pts.data(), nullptr);
        }
        const Py_ssize_t m = static_cast<Py_ssize_t>(cands.size());
        auto rvecs = b::alloc_c_array<double>({m, Py_ssize_t{3}});
        auto tvecs = b::alloc_c_array<double>({m, Py_ssize_t{3}});
        for (Py_ssize_t i = 0; i < m; ++i) {
            slimcv::lie::so3_log(cands[static_cast<std::size_t>(i)].R.data(), rvecs.mutable_data() + 3 * i);
            std::copy_n(cands[static_cast<std::size_t>(i)].t.data(), 3, tvecs.mutable_data() + 3 * i);
        }
        return nb::make_tuple(std::move(rvecs), std::move(tvecs));
    }

    const auto opt = make_usac_options(threshold, confidence, max_iterations, method, sampler, seed);
    slimcv::calib3d::PnpResult res;
    {
        nb::gil_scoped_release release;
        res = slimcv::calib3d::solve_pnp_p3p(
            obj.data(), img.data(), static_cast<std::size_t>(n),
            K.data(), dist, model, use_ransac, opt);
    }
    if (!res.success) throw std::runtime_error("solve_pnp_p3p failed");

    auto rvec_arr = b::alloc_c_array<double>({3});
    auto tvec_arr = b::alloc_c_array<double>({3});
    std::copy_n(res.rvec.data(), 3, rvec_arr.mutable_data());
    std::copy_n(res.tvec.data(), 3, tvec_arr.mutable_data());

    auto mask_arr = b::alloc_c_array<bool>({n});
    bool* mptr = mask_arr.mutable_data();
    for (Py_ssize_t i = 0; i < n; ++i) {
        mptr[i] = (res.inliers[static_cast<std::size_t>(i)] != 0);
    }
    return nb::make_tuple(std::move(rvec_arr), std::move(tvec_arr), std::move(mask_arr));
}

nb::tuple solve_pnp_sqpnp_py(
    nb::handle obj_pts_obj,
    nb::handle img_pts_obj,
    nb::handle K_obj,
    nb::handle dist_obj,
    const std::string& model_str,
    nb::handle weights_obj) {
    const auto model = slimcv::calib3d::parse_distortion_model(model_str);
    auto obj = require_pts_nxk(obj_pts_obj, 3, "object_points");
    auto img = require_pts_nxk(img_pts_obj, 2, "image_points");
    if (obj.shape(0) != img.shape(0) || obj.shape(0) < 3) {
        throw nb::value_error("object_points and image_points must have matching length N >= 3");
    }
    auto K = require_mat_3x3(K_obj, "K");
    const auto dist = parse_dist_coeffs(dist_obj);
    const Py_ssize_t n = obj.shape(0);

    std::vector<double> w_vec;
    const double* w_ptr = nullptr;
    if (!weights_obj.is_none()) {
        auto w_arr = b::as_c_array<double>(weights_obj);
        if (w_arr.ndim() != 1 || w_arr.shape(0) != n) {
            throw nb::value_error("weights must be a 1D array of length N");
        }
        w_vec.assign(w_arr.data(), w_arr.data() + n);
        w_ptr = w_vec.data();
    }

    slimcv::calib3d::PnpResult res;
    {
        nb::gil_scoped_release release;
        res = slimcv::calib3d::solve_pnp_sqpnp(
            obj.data(), img.data(), static_cast<std::size_t>(n),
            K.data(), dist, model, w_ptr);
    }
    if (!res.success) throw std::runtime_error("solve_pnp_sqpnp failed");

    auto rvec_arr = b::alloc_c_array<double>({3});
    auto tvec_arr = b::alloc_c_array<double>({3});
    std::copy_n(res.rvec.data(), 3, rvec_arr.mutable_data());
    std::copy_n(res.tvec.data(), 3, tvec_arr.mutable_data());
    return nb::make_tuple(std::move(rvec_arr), std::move(tvec_arr));
}

nb::object triangulate_points_py(
    nb::handle P1_obj,
    nb::handle P2_obj,
    nb::handle pts1_obj,
    nb::handle pts2_obj) {
    auto P1 = require_proj_3x4(P1_obj, "P1");
    auto P2 = require_proj_3x4(P2_obj, "P2");
    auto pts1 = require_pts_nxk(pts1_obj, 2, "pts1");
    auto pts2 = require_pts_nxk(pts2_obj, 2, "pts2");
    if (pts1.shape(0) != pts2.shape(0)) {
        throw nb::value_error("pts1 and pts2 must have the same number of points");
    }
    const Py_ssize_t n = pts1.shape(0);
    auto out = b::alloc_c_array<double>({n, Py_ssize_t{3}});
    bool ok = false;
    {
        nb::gil_scoped_release release;
        ok = slimcv::calib3d::triangulate_points(
            P1.data(), P2.data(), pts1.data(), pts2.data(),
            static_cast<std::size_t>(n), out.mutable_data());
    }
    if (!ok) throw std::runtime_error("triangulate_points failed");
    return out;
}

nb::object triangulate_points_nview_py(
    nb::handle Ps_obj,
    nb::handle points_obj,
    nb::handle weights_obj) {
    std::vector<double> Ps_buf;
    std::vector<double> pts_buf;
    std::size_t n_views = 0;
    std::size_t n_pts = 0;

    auto Ps_arr = b::as_array(Ps_obj);
    if (Ps_arr.ndim() == 3 && Ps_arr.shape(1) == 3 && Ps_arr.shape(2) == 4) {
        auto Ps_c = b::as_c_array<double>(Ps_arr);
        n_views = static_cast<std::size_t>(Ps_c.shape(0));
        Ps_buf.assign(Ps_c.data(), Ps_c.data() + n_views * 12);
    } else if (PySequence_Check(Ps_obj.ptr())) {
        const Py_ssize_t m = nb::len(Ps_obj);
        n_views = static_cast<std::size_t>(m);
        Ps_buf.resize(n_views * 12);
        for (Py_ssize_t v = 0; v < m; ++v) {
            auto item = nb::steal<nb::object>(PySequence_GetItem(Ps_obj.ptr(), v));
            auto P = require_proj_3x4(item, "Ps[v]");
            std::copy_n(P.data(), 12, Ps_buf.data() + static_cast<std::size_t>(v) * 12);
        }
    } else {
        throw nb::value_error("Ps must have shape (M, 3, 4) or be a sequence of (3, 4) matrices");
    }

    if (n_views < 2) throw nb::value_error("at least 2 views are required");

    auto pts_arr = b::as_array(points_obj);
    if (pts_arr.ndim() == 3 && pts_arr.shape(0) == static_cast<Py_ssize_t>(n_views) && pts_arr.shape(2) == 2) {
        auto pts_c = b::as_c_array<double>(pts_arr);
        n_pts = static_cast<std::size_t>(pts_c.shape(1));
        pts_buf.assign(pts_c.data(), pts_c.data() + n_views * n_pts * 2);
    } else if (PySequence_Check(points_obj.ptr()) && nb::len(points_obj) == n_views) {
        for (std::size_t v = 0; v < n_views; ++v) {
            auto item = nb::steal<nb::object>(PySequence_GetItem(points_obj.ptr(), static_cast<Py_ssize_t>(v)));
            auto p = require_pts_nxk(item, 2, "points[v]");
            if (v == 0) {
                n_pts = static_cast<std::size_t>(p.shape(0));
                pts_buf.resize(n_views * n_pts * 2);
            } else if (static_cast<std::size_t>(p.shape(0)) != n_pts) {
                throw nb::value_error("all views in points must have the same number of points N");
            }
            std::copy_n(p.data(), n_pts * 2, pts_buf.data() + v * n_pts * 2);
        }
    } else {
        throw nb::value_error("points must have shape (M, N, 2) or be a sequence of M (N, 2) arrays");
    }

    std::vector<double> w_buf;
    const double* w_ptr = nullptr;
    if (!weights_obj.is_none()) {
        auto w_arr = b::as_c_array<double>(weights_obj);
        if (w_arr.ndim() != 2 ||
            static_cast<std::size_t>(w_arr.shape(0)) != n_views ||
            static_cast<std::size_t>(w_arr.shape(1)) != n_pts) {
            throw nb::value_error("weights must have shape (M, N)");
        }
        w_buf.assign(w_arr.data(), w_arr.data() + n_views * n_pts);
        w_ptr = w_buf.data();
    }

    auto out = b::alloc_c_array<double>({static_cast<Py_ssize_t>(n_pts), Py_ssize_t{3}});
    bool ok = false;
    {
        nb::gil_scoped_release release;
        ok = slimcv::calib3d::triangulate_points_nview(
            Ps_buf.data(), pts_buf.data(), n_views, n_pts, out.mutable_data(), w_ptr);
    }
    if (!ok) throw std::runtime_error("triangulate_points_nview failed");
    return out;
}

template <class T, class Fn>
nb::object lie_map_1_impl(const b::array& in_arr, std::initializer_list<Py_ssize_t> single_in,
                          std::initializer_list<Py_ssize_t> single_out, std::size_t in_stride,
                          std::size_t out_stride, Fn fn) {
    auto arr = b::as_c_array<T>(in_arr);
    const std::vector<Py_ssize_t> exp_in(single_in);
    const std::vector<Py_ssize_t> exp_out(single_out);
    if (arr.ndim() == static_cast<Py_ssize_t>(exp_in.size())) {
        for (std::size_t i = 0; i < exp_in.size(); ++i) {
            if (arr.shape(i) != exp_in[i]) {
                throw nb::value_error("unexpected input shape for Lie group operation");
            }
        }
        auto out = b::alloc_c_array<T>(exp_out);
        nb::gil_scoped_release release;
        fn(arr.data(), out.mutable_data());
        return out;
    }
    if (arr.ndim() == static_cast<Py_ssize_t>(exp_in.size() + 1)) {
        for (std::size_t i = 0; i < exp_in.size(); ++i) {
            if (arr.shape(i + 1) != exp_in[i]) {
                throw nb::value_error("unexpected batched input shape for Lie group operation");
            }
        }
        const Py_ssize_t batch = arr.shape(0);
        std::vector<Py_ssize_t> out_shape{batch};
        out_shape.insert(out_shape.end(), exp_out.begin(), exp_out.end());
        auto out = b::alloc_c_array<T>(out_shape);
        nb::gil_scoped_release release;
        const T* src = arr.data();
        T* dst = out.mutable_data();
        for (Py_ssize_t b_idx = 0; b_idx < batch; ++b_idx) {
            fn(src + static_cast<std::size_t>(b_idx) * in_stride,
               dst + static_cast<std::size_t>(b_idx) * out_stride);
        }
        return out;
    }
    throw nb::value_error("unexpected input ndim for Lie group operation");
}

}  // namespace

void bind_api_calib3d(nb::module_& m) {
    auto sub = m.def_submodule("calib3d", "Camera calibration, geometric solvers, and 3D vision routines.");

    nb::class_<PyCalibrateResult>(sub, "CalibrateResult")
        .def_ro("rms", &PyCalibrateResult::rms)
        .def_ro("camera_matrix", &PyCalibrateResult::camera_matrix)
        .def_ro("dist_coeffs", &PyCalibrateResult::dist_coeffs)
        .def_ro("rvecs", &PyCalibrateResult::rvecs)
        .def_ro("tvecs", &PyCalibrateResult::tvecs)
        .def_ro("converged", &PyCalibrateResult::converged)
        .def("__getitem__", [](const PyCalibrateResult& self, const std::string& key) -> nb::object {
            if (key == "rms") return nb::cast(self.rms);
            if (key == "camera_matrix") return self.camera_matrix;
            if (key == "dist_coeffs") return self.dist_coeffs;
            if (key == "rvecs") return self.rvecs;
            if (key == "tvecs") return self.tvecs;
            if (key == "converged") return nb::cast(self.converged);
            throw nb::key_error(("Unknown CalibrateResult field: " + key).c_str());
        });

    sub.def("project_points", &project_points_py,
            "points_3d"_a, "rvec"_a, "tvec"_a, "K"_a, "dist_coeffs"_a = nb::none(),
            nb::kw_only(), "model"_a = "pinhole", "return_jacobian"_a = false);

    sub.def("undistort_points", &undistort_points_py,
            "points"_a, "K"_a, "dist_coeffs"_a = nb::none(),
            nb::kw_only(), "R"_a = nb::none(), "P"_a = nb::none(),
            "model"_a = "pinhole", "max_iters"_a = 15, "tol"_a = 1e-12);

    sub.def("init_undistort_rectify_map", &init_undistort_rectify_map_py,
            "K"_a, "dist_coeffs"_a, "R"_a, "P"_a, "image_shape"_a,
            nb::kw_only(), "model"_a = "pinhole", "dtype"_a = "float32");

    sub.def("undistort_image", &undistort_image_py,
            "image"_a, "K"_a, "dist_coeffs"_a = nb::none(),
            nb::kw_only(), "new_K"_a = nb::none(), "model"_a = "pinhole",
            "order"_a = "linear", "mode"_a = "constant", "cval"_a = 0.0, "prefilter"_a = true);

    sub.def("calibrate_camera", &calibrate_camera_py,
            "object_points"_a, "image_points"_a, "image_shape"_a = nb::none(),
            nb::kw_only(), "model"_a = "pinhole", "n_dist"_a = 4,
            "fix_skew"_a = true, "max_iters"_a = 100);

    sub.def("find_essential_matrix_5pt", &find_essential_matrix_5pt_py,
            "pts1"_a, "pts2"_a, "K1"_a = nb::none(), "K2"_a = nb::none(),
            nb::kw_only(), "threshold"_a = nb::none(), "confidence"_a = 0.99,
            "max_iterations"_a = 1000, "method"_a = "magsac++", "sampler"_a = "prosac",
            "seed"_a = 42, "return_all_candidates"_a = false);

    sub.def("find_fundamental_matrix_7pt", &find_fundamental_matrix_7pt_py,
            "pts1"_a, "pts2"_a,
            nb::kw_only(), "threshold"_a = 1.0, "confidence"_a = 0.99,
            "max_iterations"_a = 2000, "method"_a = "magsac++", "sampler"_a = "prosac",
            "seed"_a = 42, "return_all_candidates"_a = false);

    sub.def("recover_pose", &recover_pose_py,
            "E"_a, "pts1"_a, "pts2"_a, "K1"_a = nb::none(), "K2"_a = nb::none(),
            nb::kw_only(), "mask"_a = nb::none(), "distance_thresh"_a = 50.0);

    sub.def("solve_pnp_p3p", &solve_pnp_p3p_py,
            "object_points"_a, "image_points"_a, "K"_a, "dist_coeffs"_a = nb::none(),
            nb::kw_only(), "model"_a = "pinhole", "use_ransac"_a = true,
            "threshold"_a = 3.0, "confidence"_a = 0.99, "max_iterations"_a = 1000,
            "method"_a = "magsac++", "sampler"_a = "prosac", "seed"_a = 42,
            "return_all_candidates"_a = false);

    sub.def("solve_pnp_sqpnp", &solve_pnp_sqpnp_py,
            "object_points"_a, "image_points"_a, "K"_a, "dist_coeffs"_a = nb::none(),
            nb::kw_only(), "model"_a = "pinhole", "weights"_a = nb::none());

    sub.def("triangulate_points", &triangulate_points_py,
            "P1"_a, "P2"_a, "pts1"_a, "pts2"_a);

    sub.def("triangulate_points_nview", &triangulate_points_nview_py,
            "Ps"_a, "points"_a, "weights"_a = nb::none());

    sub.def("so3_exp", [](nb::handle w_obj) {
        auto w = b::as_array(w_obj);
        if (w.dtype().kind() == 'c') throw nb::type_error("w must be a real numeric array");
        if (w.dtype().num() == NPY_FLOAT) {
            return lie_map_1_impl<float>(w, {3}, {3, 3}, 3, 9, [](const float* s, float* d) {
                slimcv::lie::so3_exp(s, d);
            });
        }
        return lie_map_1_impl<double>(w, {3}, {3, 3}, 3, 9, [](const double* s, double* d) {
            slimcv::lie::so3_exp(s, d);
        });
    }, "w"_a);

    sub.def("so3_log", [](nb::handle r_obj) {
        auto r = b::as_array(r_obj);
        if (r.dtype().kind() == 'c') throw nb::type_error("R must be a real numeric array");
        if (r.dtype().num() == NPY_FLOAT) {
            return lie_map_1_impl<float>(r, {3, 3}, {3}, 9, 3, [](const float* s, float* d) {
                slimcv::lie::so3_log(s, d);
            });
        }
        return lie_map_1_impl<double>(r, {3, 3}, {3}, 9, 3, [](const double* s, double* d) {
            slimcv::lie::so3_log(s, d);
        });
    }, "R"_a);

    sub.def("se3_exp", [](nb::handle xi_obj) {
        auto xi = b::as_array(xi_obj);
        if (xi.dtype().kind() == 'c') throw nb::type_error("xi must be a real numeric array");
        if (xi.dtype().num() == NPY_FLOAT) {
            return lie_map_1_impl<float>(xi, {6}, {4, 4}, 6, 16, [](const float* s, float* d) {
                slimcv::lie::se3_exp(s, d);
            });
        }
        return lie_map_1_impl<double>(xi, {6}, {4, 4}, 6, 16, [](const double* s, double* d) {
            slimcv::lie::se3_exp(s, d);
        });
    }, "xi"_a);

    sub.def("se3_log", [](nb::handle t_obj) {
        auto t = b::as_array(t_obj);
        if (t.dtype().kind() == 'c') throw nb::type_error("T must be a real numeric array");
        if (t.dtype().num() == NPY_FLOAT) {
            return lie_map_1_impl<float>(t, {4, 4}, {6}, 16, 6, [](const float* s, float* d) {
                slimcv::lie::se3_log(s, d);
            });
        }
        return lie_map_1_impl<double>(t, {4, 4}, {6}, 16, 6, [](const double* s, double* d) {
            slimcv::lie::se3_log(s, d);
        });
    }, "T"_a);

    nb::list names;
    for (const char* name : {
             "CalibrateResult",
             "project_points",
             "undistort_points",
             "init_undistort_rectify_map",
             "undistort_image",
             "calibrate_camera",
             "find_essential_matrix_5pt",
             "find_fundamental_matrix_7pt",
             "recover_pose",
             "solve_pnp_p3p",
             "solve_pnp_sqpnp",
             "triangulate_points",
             "triangulate_points_nview",
             "so3_exp",
             "so3_log",
             "se3_exp",
             "se3_log"}) {
        names.append(name);
    }
    bind_stereo_calib3d(sub, names);
    bind_ba_calib3d(sub, names);
    bind_slam_calib3d(sub, names);
    sub.attr("__all__") = names;
    slimcv::bind_api::register_calib3d_sfm_ext(sub);
    slimcv::bind_api::register_calib3d_detectors_c6_ext(sub);
}
