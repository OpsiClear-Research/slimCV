#include "bind_api_common.hpp"
#include "slimcv/fiducials.hpp"
#include "slimcv/geometry_detectors.hpp"
#include "slimcv/lsd.hpp"

#include <nanobind/stl/string.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nb = nanobind;
namespace b = slimcv::bindings;
using namespace nb::literals;

namespace {

struct GrayImage2D {
    std::vector<double> data;
    std::size_t height = 0;
    std::size_t width = 0;
};

GrayImage2D prepare_gray_image(nb::handle obj, const char* fn_name) {
    auto arr = b::as_array(obj);
    b::check_array_storage_with_buffers(arr);
    const char kind = arr.dtype().kind();
    if (!std::strchr("biuf", kind) || arr.dtype().itemsize() > 8) {
        throw nb::type_error((std::string(fn_name) + ": image must have real numeric or bool dtype").c_str());
    }

    if (arr.ndim() != 2 && arr.ndim() != 3) {
        throw nb::value_error((std::string(fn_name) + ": image must be 2D (H, W) or 3D (H, W, 3|4)").c_str());
    }

    const Py_ssize_t h_py = arr.shape(0);
    const Py_ssize_t w_py = arr.shape(1);
    if (h_py <= 0 || w_py <= 0) {
        throw nb::value_error((std::string(fn_name) + ": image dimensions must be positive").c_str());
    }

    const std::size_t h = static_cast<std::size_t>(h_py);
    const std::size_t w = static_cast<std::size_t>(w_py);
    const std::size_t n = h * w;
    const int num = arr.dtype().num();

    double int_scale = 1.0;
    if (num == NPY_BOOL) int_scale = 255.0;
    else if (num == NPY_USHORT) int_scale = 255.0 / 65535.0;

    auto f64 = b::as_c_array<double>(arr);
    const double* src = f64.data();

    GrayImage2D out;
    out.height = h;
    out.width = w;
    out.data.resize(n);

    if (arr.ndim() == 2) {
        for (std::size_t i = 0; i < n; ++i) {
            out.data[i] = src[i] * int_scale;
        }
        return out;
    }

    const Py_ssize_t c_py = arr.shape(2);
    if (c_py != 3 && c_py != 4) {
        throw nb::value_error((std::string(fn_name) + ": 3D image must have 3 (RGB) or 4 (RGBA) channels").c_str());
    }
    const std::size_t c = static_cast<std::size_t>(c_py);
    for (std::size_t i = 0; i < n; ++i) {
        const double* px = src + i * c;
        out.data[i] = (0.2125 * px[0] + 0.7154 * px[1] + 0.0721 * px[2]) * int_scale;
    }
    return out;
}

std::array<int, 2> parse_int_pair(nb::handle obj, const char* name, bool allow_scalar) {
    if (PyIndex_Check(obj.ptr()) &&
        (!PyArray_Check(obj.ptr()) || b::as_array(obj).ndim() == 0)) {
        if (!allow_scalar) {
            throw nb::value_error((std::string(name) + " must be a 2-tuple (first, second)").c_str());
        }
        const Py_ssize_t v = PyNumber_AsSsize_t(obj.ptr(), PyExc_OverflowError);
        if (v == -1 && PyErr_Occurred()) throw nb::python_error();
        return {static_cast<int>(v), static_cast<int>(v)};
    }
    auto seq = b::snapshot_sequence_tuple(
        obj, (std::string(name) + " must be a sequence of 2 ints").c_str());
    if (seq.size() != 2) {
        throw nb::value_error((std::string(name) + " must have length 2").c_str());
    }
    std::array<int, 2> out{};
    for (std::size_t i = 0; i < 2; ++i) {
        if (!PyIndex_Check(seq[i].ptr())) {
            throw nb::type_error((std::string(name) + " elements must be integers").c_str());
        }
        const Py_ssize_t v = PyNumber_AsSsize_t(seq[i].ptr(), PyExc_OverflowError);
        if (v == -1 && PyErr_Occurred()) throw nb::python_error();
        out[i] = static_cast<int>(v);
    }
    return out;
}

nb::tuple detect_line_segments_py(
    nb::handle image,
    double scale,
    double sigma_scale,
    double quant,
    double ang_th,
    double log_eps,
    double density_th) {

    GrayImage2D img = prepare_gray_image(image, "detect_line_segments");
    slimcv::LsdOptions opt;
    opt.scale = scale;
    opt.sigma_scale = sigma_scale;
    opt.quant = quant;
    opt.ang_th = ang_th;
    opt.log_eps = log_eps;
    opt.density_th = density_th;

    std::vector<slimcv::LineSegment> segs;
    {
        nb::gil_scoped_release release;
        segs = slimcv::detect_line_segments(img.data.data(), img.height, img.width, opt);
    }

    const Py_ssize_t n = static_cast<Py_ssize_t>(segs.size());
    auto seg_arr = b::alloc_c_array<double>({n, 4});
    auto wid_arr = b::alloc_c_array<double>({n});
    auto pre_arr = b::alloc_c_array<double>({n});
    auto nfa_arr = b::alloc_c_array<double>({n});

    double* sp = seg_arr.mutable_data();
    double* wp = wid_arr.mutable_data();
    double* pp = pre_arr.mutable_data();
    double* np = nfa_arr.mutable_data();

    for (std::size_t i = 0; i < segs.size(); ++i) {
        sp[4 * i + 0] = segs[i].y1;
        sp[4 * i + 1] = segs[i].x1;
        sp[4 * i + 2] = segs[i].y2;
        sp[4 * i + 3] = segs[i].x2;
        wp[i] = segs[i].width;
        pp[i] = segs[i].precision;
        np[i] = segs[i].nfa;
    }

    return nb::make_tuple(std::move(seg_arr), std::move(wid_arr), std::move(pre_arr), std::move(nfa_arr));
}

nb::tuple hough_circles_gradient_py(
    nb::handle image,
    double dp,
    double min_dist,
    double param1,
    double param2,
    int min_radius,
    int max_radius) {

    GrayImage2D img = prepare_gray_image(image, "hough_circles_gradient");
    slimcv::HoughCirclesGradientOptions opt;
    opt.dp = dp;
    opt.min_dist = min_dist;
    opt.param1 = param1;
    opt.param2 = param2;
    opt.min_radius = min_radius;
    opt.max_radius = max_radius;

    std::vector<slimcv::CircleDetection> circles;
    {
        nb::gil_scoped_release release;
        circles = slimcv::hough_circles_gradient(img.data.data(), img.height, img.width, opt);
    }

    const Py_ssize_t k = static_cast<Py_ssize_t>(circles.size());
    auto cir_arr = b::alloc_c_array<double>({k, 3});
    auto sco_arr = b::alloc_c_array<double>({k});
    double* cp = cir_arr.mutable_data();
    double* sc = sco_arr.mutable_data();

    for (std::size_t i = 0; i < circles.size(); ++i) {
        cp[3 * i + 0] = circles[i].cy;
        cp[3 * i + 1] = circles[i].cx;
        cp[3 * i + 2] = circles[i].radius;
        sc[i] = circles[i].score;
    }
    return nb::make_tuple(std::move(cir_arr), std::move(sco_arr));
}

nb::tuple detect_ellipses_py(
    nb::handle image,
    double edge_threshold,
    double min_major_axis,
    double score_threshold) {

    GrayImage2D img = prepare_gray_image(image, "detect_ellipses");
    slimcv::EllipseDetectOptions opt;
    opt.edge_threshold = edge_threshold;
    opt.min_major_axis = min_major_axis;
    opt.score_threshold = score_threshold;

    std::vector<slimcv::EllipseDetection> ellipses;
    {
        nb::gil_scoped_release release;
        ellipses = slimcv::detect_ellipses(img.data.data(), img.height, img.width, opt);
    }

    const Py_ssize_t k = static_cast<Py_ssize_t>(ellipses.size());
    auto ell_arr = b::alloc_c_array<double>({k, 5});
    auto sco_arr = b::alloc_c_array<double>({k});
    double* ep = ell_arr.mutable_data();
    double* sc = sco_arr.mutable_data();

    for (std::size_t i = 0; i < ellipses.size(); ++i) {
        ep[5 * i + 0] = ellipses[i].cy;
        ep[5 * i + 1] = ellipses[i].cx;
        ep[5 * i + 2] = ellipses[i].a;
        ep[5 * i + 3] = ellipses[i].b;
        ep[5 * i + 4] = ellipses[i].angle;
        sc[i] = ellipses[i].score;
    }
    return nb::make_tuple(std::move(ell_arr), std::move(sco_arr));
}

b::array_t<double> corner_subpix_iter_py(
    nb::handle image,
    nb::handle corners_obj,
    nb::handle win_size_obj,
    nb::handle zero_zone_obj,
    int max_iters,
    double eps) {

    GrayImage2D img = prepare_gray_image(image, "corner_subpix_iter");
    auto corners = b::as_c_array<double>(corners_obj);
    if (corners.ndim() != 2 || corners.shape(1) != 2) {
        throw nb::value_error("corner_subpix_iter: corners must have shape (N, 2)");
    }

    const auto win = parse_int_pair(win_size_obj, "win_size", true);
    const auto zero = parse_int_pair(zero_zone_obj, "zero_zone", true);

    slimcv::CornerSubpixOptions opt;
    opt.win_y = win[0];
    opt.win_x = win[1];
    opt.zero_y = zero[0];
    opt.zero_x = zero[1];
    opt.max_iters = max_iters;
    opt.eps = eps;

    const Py_ssize_t n = corners.shape(0);
    const double* c_ptr = (n > 0) ? corners.data() : nullptr;

    std::vector<double> refined;
    {
        nb::gil_scoped_release release;
        refined = slimcv::corner_subpix_iter(
            img.data.data(), img.height, img.width,
            c_ptr, static_cast<std::size_t>(n), opt);
    }

    auto out = b::alloc_c_array<double>({n, 2});
    if (n > 0) {
        std::copy(refined.begin(), refined.end(), out.mutable_data());
    }
    return out;
}

nb::tuple detect_chessboard_sb_py(
    nb::handle image,
    nb::handle pattern_size_obj,
    bool normalize) {

    GrayImage2D img = prepare_gray_image(image, "detect_chessboard_sb");
    const auto pat = parse_int_pair(pattern_size_obj, "pattern_size", false);
    if (pat[0] < 2 || pat[1] < 2) {
        throw nb::value_error("pattern_size dimensions must be >= 2");
    }

    slimcv::ChessboardResult res;
    {
        nb::gil_scoped_release release;
        res = slimcv::detect_chessboard_sb(
            img.data.data(), img.height, img.width, pat[0], pat[1], normalize);
    }

    const Py_ssize_t m = res.found ? static_cast<Py_ssize_t>(res.corners.size() / 2) : 0;
    auto corners_arr = b::alloc_c_array<double>({m, 2});
    if (res.found && m > 0) {
        std::copy(res.corners.begin(), res.corners.end(), corners_arr.mutable_data());
    }
    return nb::make_tuple(res.found, std::move(corners_arr));
}

nb::tuple pack_fiducial_result(const std::vector<slimcv::FiducialDetection>& dets) {
    const Py_ssize_t k = static_cast<Py_ssize_t>(dets.size());
    auto ids_arr = b::alloc_c_array<std::int32_t>({k});
    auto corners_arr = b::alloc_c_array<double>({k, 4, 2});

    std::int32_t* ip = ids_arr.mutable_data();
    double* cp = corners_arr.mutable_data();
    for (std::size_t i = 0; i < dets.size(); ++i) {
        ip[i] = dets[i].id;
        for (std::size_t c = 0; c < 4; ++c) {
            cp[8 * i + 2 * c + 0] = dets[i].corners[c][0];
            cp[8 * i + 2 * c + 1] = dets[i].corners[c][1];
        }
    }
    return nb::make_tuple(std::move(ids_arr), std::move(corners_arr));
}

nb::tuple detect_apriltag_py(nb::handle image, const std::string& family) {
    GrayImage2D img = prepare_gray_image(image, "detect_apriltag");
    std::vector<slimcv::FiducialDetection> dets;
    {
        nb::gil_scoped_release release;
        dets = slimcv::detect_apriltag(img.data.data(), img.height, img.width, family);
    }
    return pack_fiducial_result(dets);
}

nb::tuple detect_aruco_py(nb::handle image, const std::string& dictionary) {
    GrayImage2D img = prepare_gray_image(image, "detect_aruco");
    std::vector<slimcv::FiducialDetection> dets;
    {
        nb::gil_scoped_release release;
        dets = slimcv::detect_aruco(img.data.data(), img.height, img.width, dictionary);
    }
    return pack_fiducial_result(dets);
}

} // namespace

void bind_detectors_feature(nanobind::module_& sub, nanobind::list& names) {
    sub.def("detect_line_segments", &detect_line_segments_py,
            "image"_a, nb::kw_only(),
            "scale"_a = 0.8, "sigma_scale"_a = 0.6, "quant"_a = 2.0,
            "ang_th"_a = 22.5, "log_eps"_a = 0.0, "density_th"_a = 0.7);
    names.append("detect_line_segments");

    sub.def("hough_circles_gradient", &hough_circles_gradient_py,
            "image"_a, "dp"_a = 1.0, "min_dist"_a = 20.0,
            "param1"_a = 100.0, "param2"_a = 0.85,
            "min_radius"_a = 5, "max_radius"_a = 0);
    names.append("hough_circles_gradient");

    sub.def("detect_ellipses", &detect_ellipses_py,
            "image"_a, nb::kw_only(),
            "edge_threshold"_a = 30.0, "min_major_axis"_a = 8.0, "score_threshold"_a = 0.6);
    names.append("detect_ellipses");

    sub.def("corner_subpix_iter", &corner_subpix_iter_py,
            "image"_a, "corners"_a,
            "win_size"_a = nb::make_tuple(5, 5),
            "zero_zone"_a = nb::make_tuple(-1, -1),
            "max_iters"_a = 30, "eps"_a = 1e-4);
    names.append("corner_subpix_iter");

    sub.def("detect_chessboard_sb", &detect_chessboard_sb_py,
            "image"_a, "pattern_size"_a, nb::kw_only(), "normalize"_a = true);
    names.append("detect_chessboard_sb");

    sub.def("detect_apriltag", &detect_apriltag_py,
            "image"_a, "family"_a = "tag36h11");
    names.append("detect_apriltag");

    sub.def("detect_aruco", &detect_aruco_py,
            "image"_a, "dictionary"_a = "dict_4x4_50");
    names.append("detect_aruco");
}
