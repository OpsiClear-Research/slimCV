#include "bind_api_common.hpp"
#include "slimcv/calib3d_sfm_vio.hpp"
#include "slimcv/lie.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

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

namespace b = nanobind;
namespace sb = slimcv::bindings;
using namespace b::literals;

namespace {

sb::array_t<double, sb::array::c_style> require_mat_shape(
    b::handle obj, Py_ssize_t rows, Py_ssize_t cols, const char* name) {
    auto arr = sb::as_c_array<double>(obj);
    if (arr.ndim() != 2 || arr.shape(0) != rows || arr.shape(1) != cols) {
        throw b::value_error(
            (std::string(name) + " must have shape (" +
             std::to_string(rows) + ", " + std::to_string(cols) + ")").c_str());
    }
    return arr;
}

void parse_proj_3x3(b::handle obj, double out[9], const char* name) {
    auto arr = sb::as_c_array<double>(obj);
    if (arr.ndim() != 2 || arr.shape(0) != 3 || (arr.shape(1) != 3 && arr.shape(1) != 4)) {
        throw b::value_error((std::string(name) + " must have shape (3, 3) or (3, 4)").c_str());
    }
    const Py_ssize_t cols = arr.shape(1);
    const double* d = arr.data();
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            out[3 * r + c] = d[r * cols + c];
        }
    }
}

void parse_vec3(b::handle obj, double out[3], const char* name) {
    auto arr = sb::as_c_array<double>(obj);
    if (arr.size() != 3 || arr.ndim() > 2 ||
        (arr.ndim() == 2 && !(arr.shape(0) == 3 && arr.shape(1) == 1) &&
         !(arr.shape(0) == 1 && arr.shape(1) == 3))) {
        throw b::value_error((std::string(name) + " must have 3 elements").c_str());
    }
    std::copy_n(arr.data(), 3, out);
}

void parse_rot_or_rvec(b::handle obj, double R_out[9], double rvec_out[3], const char* name) {
    auto arr = sb::as_c_array<double>(obj);
    if (arr.ndim() == 2 && arr.shape(0) == 3 && arr.shape(1) == 3) {
        std::copy_n(arr.data(), 9, R_out);
        slimcv::lie::so3_log(R_out, rvec_out);
    } else if (arr.size() == 3 && arr.ndim() <= 2) {
        std::copy_n(arr.data(), 3, rvec_out);
        slimcv::lie::so3_exp(rvec_out, R_out);
    } else {
        throw b::value_error((std::string(name) + " must have shape (3,) or (3, 3)").c_str());
    }
}

std::vector<double> parse_fisheye_dist(b::handle obj) {
    if (obj.is_none()) return {};
    auto arr = sb::as_c_array<double>(obj);
    if (arr.size() == 0) return {};
    if (arr.ndim() > 2 || (arr.ndim() == 2 && arr.shape(0) != 1 && arr.shape(1) != 1)) {
        throw b::value_error("D must be 1D");
    }
    if (arr.size() > 4) {
        throw b::value_error("fisheye distortion D must have at most 4 elements");
    }
    return std::vector<double>(arr.data(), arr.data() + arr.size());
}

std::vector<double> parse_pinhole_dist(b::handle obj) {
    if (obj.is_none()) return {};
    auto arr = sb::as_c_array<double>(obj);
    if (arr.size() == 0) return {};
    if (arr.ndim() > 2 || (arr.ndim() == 2 && arr.shape(0) != 1 && arr.shape(1) != 1)) {
        throw b::value_error("distortion coefficients must be 1D");
    }
    if (arr.size() > 8) {
        throw b::value_error("pinhole distortion coefficients must have at most 8 elements");
    }
    return std::vector<double>(arr.data(), arr.data() + arr.size());
}

sb::array_t<double, sb::array::c_style> require_pts_nxk(b::handle obj, Py_ssize_t k, const char* name) {
    auto arr = sb::as_c_array<double>(obj);
    if (arr.ndim() == 3 && arr.shape(1) == 1 && arr.shape(2) == k) {
        return arr;
    }
    if (arr.ndim() == 2 && arr.shape(1) == k) {
        return arr;
    }
    throw b::value_error((std::string(name) + " must have shape (N, " + std::to_string(k) + ")").c_str());
}

std::pair<std::size_t, std::size_t> parse_image_size(b::handle obj) {
    if (!PySequence_Check(obj.ptr()) || b::len(obj) != 2) {
        throw b::value_error("image_size must be a (width, height) pair");
    }
    const auto w = b::cast<Py_ssize_t>(b::steal<b::object>(PySequence_GetItem(obj.ptr(), 0)));
    const auto h = b::cast<Py_ssize_t>(b::steal<b::object>(PySequence_GetItem(obj.ptr(), 1)));
    if (w <= 0 || h <= 0) {
        throw b::value_error("image_size width and height must be positive");
    }
    return {static_cast<std::size_t>(w), static_cast<std::size_t>(h)};
}

std::vector<double> image_to_gray_f64(
    b::handle obj,
    std::size_t& height,
    std::size_t& width,
    const char* name) {
    auto raw = sb::as_array(obj, 2);
    if (raw.ndim() != 2 && raw.ndim() != 3) {
        throw b::value_error((std::string(name) + " must be a 2D or 3D image").c_str());
    }
    const Py_ssize_t h = raw.shape(0);
    const Py_ssize_t w = raw.shape(1);
    const Py_ssize_t ch = (raw.ndim() == 3) ? raw.shape(2) : 1;
    if (h <= 0 || w <= 0) {
        throw b::value_error((std::string(name) + " must have positive height and width").c_str());
    }
    if (ch != 1 && ch != 3 && ch != 4) {
        throw b::value_error((std::string(name) + " must have 1, 3, or 4 channels").c_str());
    }
    const char kind = raw.dtype().kind();
    if (kind != 'u' && kind != 'i' && kind != 'f' && kind != 'b') {
        throw b::type_error((std::string(name) + " must have a real numeric dtype").c_str());
    }

    height = static_cast<std::size_t>(h);
    width = static_cast<std::size_t>(w);
    const std::size_t total = height * width;
    auto f64 = sb::as_c_array<double>(raw);
    const double* p = f64.data();

    double max_val = 0.0;
    const std::size_t elems = total * static_cast<std::size_t>(ch);
    for (std::size_t i = 0; i < elems; ++i) {
        if (std::isfinite(p[i]) && p[i] > max_val) {
            max_val = p[i];
        }
    }
    const double scale = (kind == 'u' || kind == 'i' || max_val > 1.5) ? (1.0 / 255.0) : 1.0;

    std::vector<double> out(total);
    if (ch == 1) {
        for (std::size_t i = 0; i < total; ++i) {
            out[i] = p[i] * scale;
        }
    } else {
        const std::size_t stride = static_cast<std::size_t>(ch);
        for (std::size_t i = 0; i < total; ++i) {
            out[i] = (0.299 * p[i * stride + 0] +
                      0.587 * p[i * stride + 1] +
                      0.114 * p[i * stride + 2]) * scale;
        }
    }
    return out;
}

struct PyFisheyeCalibrateResult {
    double rms = 0.0;
    b::object camera_matrix;
    b::object dist_coeffs;
    b::object rvecs;
    b::object tvecs;
    bool converged = false;
};

struct PySfmResult {
    b::object poses;
    b::object points3d;
    b::object camera_indices;
    b::object point_indices;
    b::object registered_views;
    double reproj_rmse = 0.0;
};

// 1. project_points_fisheye
b::object project_points_fisheye_py(
    b::handle object_points_obj,
    b::handle rvec_obj,
    b::handle tvec_obj,
    b::handle K_obj,
    b::handle D_obj) {
    auto pts_raw = sb::as_c_array<double>(object_points_obj);
    Py_ssize_t n = 0;
    if (pts_raw.ndim() == 1 && pts_raw.shape(0) == 3) {
        n = 1;
    } else if (pts_raw.ndim() == 2 && pts_raw.shape(1) == 3) {
        n = pts_raw.shape(0);
    } else {
        throw b::value_error("object_points must have shape (N, 3) or (3,)");
    }

    double R[9]{}, rvec[3]{};
    parse_rot_or_rvec(rvec_obj, R, rvec, "rvec");
    double t[3]{};
    parse_vec3(tvec_obj, t, "tvec");
    auto K = require_mat_shape(K_obj, 3, 3, "K");
    const auto D = parse_fisheye_dist(D_obj);

    auto out = sb::alloc_c_array<double>({n, Py_ssize_t{2}});
    bool ok = false;
    {
        sb::optional_gil_release release(n >= 1024);
        ok = slimcv::calib3d::project_points_fisheye_R(
            pts_raw.data(), static_cast<std::size_t>(n),
            R, t, K.data(), D, out.mutable_data());
    }
    if (!ok) {
        throw std::runtime_error("project_points_fisheye failed");
    }
    return std::move(out);
}

// 2. undistort_points_fisheye
b::object undistort_points_fisheye_py(
    b::handle distorted_obj,
    b::handle K_obj,
    b::handle D_obj,
    b::handle R_obj,
    b::handle P_obj,
    int max_iters) {
    if (max_iters <= 0) {
        throw b::value_error("max_iters must be positive");
    }
    auto pts = require_pts_nxk(distorted_obj, 2, "distorted");
    auto K = require_mat_shape(K_obj, 3, 3, "K");
    const auto D = parse_fisheye_dist(D_obj);

    double R_buf[9]{}, P_buf[9]{};
    const double* R_ptr = nullptr;
    const double* P_ptr = nullptr;
    if (!R_obj.is_none()) {
        auto R_arr = require_mat_shape(R_obj, 3, 3, "R");
        std::copy_n(R_arr.data(), 9, R_buf);
        R_ptr = R_buf;
    }
    if (!P_obj.is_none()) {
        parse_proj_3x3(P_obj, P_buf, "P");
        P_ptr = P_buf;
    }

    const Py_ssize_t n = pts.shape(0);
    auto out = sb::alloc_c_array<double>({n, Py_ssize_t{2}});
    bool ok = false;
    {
        sb::optional_gil_release release(n >= 1024);
        ok = slimcv::calib3d::undistort_points_fisheye(
            pts.data(), static_cast<std::size_t>(n),
            K.data(), D, out.mutable_data(), R_ptr, P_ptr, max_iters, 1e-12);
    }
    if (!ok) {
        throw std::runtime_error("undistort_points_fisheye failed");
    }
    return std::move(out);
}

// 3. calibrate_camera_fisheye
PyFisheyeCalibrateResult calibrate_camera_fisheye_py(
    b::handle object_points_list_obj,
    b::handle image_points_list_obj,
    b::handle image_size_obj,
    b::handle D_obj,
    int flags) {
    const auto [img_w, img_h] = parse_image_size(image_size_obj);
    const auto D_init = parse_fisheye_dist(D_obj);

    if (!PySequence_Check(object_points_list_obj.ptr()) ||
        !PySequence_Check(image_points_list_obj.ptr())) {
        throw b::type_error("object_points_list and image_points_list must be sequences of arrays");
    }
    const Py_ssize_t n_views = static_cast<Py_ssize_t>(b::len(object_points_list_obj));
    if (static_cast<std::size_t>(n_views) != b::len(image_points_list_obj) || n_views < 2) {
        throw b::value_error("expected matching sequences of at least 2 views");
    }

    std::vector<sb::array_t<double, sb::array::c_style>> obj_hold, img_hold;
    std::vector<const double*> obj_ptrs(static_cast<std::size_t>(n_views));
    std::vector<const double*> img_ptrs(static_cast<std::size_t>(n_views));
    std::vector<std::size_t> counts(static_cast<std::size_t>(n_views));
    obj_hold.reserve(static_cast<std::size_t>(n_views));
    img_hold.reserve(static_cast<std::size_t>(n_views));

    for (Py_ssize_t v = 0; v < n_views; ++v) {
        auto o_item = b::steal<b::object>(PySequence_GetItem(object_points_list_obj.ptr(), v));
        auto i_item = b::steal<b::object>(PySequence_GetItem(image_points_list_obj.ptr(), v));
        auto o_arr = require_pts_nxk(o_item, 3, "object_points_list[v]");
        auto i_arr = require_pts_nxk(i_item, 2, "image_points_list[v]");
        if (o_arr.shape(0) != i_arr.shape(0) || o_arr.shape(0) < 4) {
            throw b::value_error("each view must have matching >= 4 object and image points");
        }
        obj_ptrs[static_cast<std::size_t>(v)] = o_arr.data();
        img_ptrs[static_cast<std::size_t>(v)] = i_arr.data();
        counts[static_cast<std::size_t>(v)] = static_cast<std::size_t>(o_arr.shape(0));
        obj_hold.push_back(std::move(o_arr));
        img_hold.push_back(std::move(i_arr));
    }

    slimcv::calib3d::CalibrateResult res;
    {
        b::gil_scoped_release release;
        res = slimcv::calib3d::calibrate_camera_fisheye(
            obj_ptrs, img_ptrs, counts, img_w, img_h, D_init, flags);
    }

    auto K_arr = sb::alloc_c_array<double>({3, 3});
    std::copy_n(res.camera_matrix.data(), 9, K_arr.mutable_data());
    auto d_arr = sb::alloc_c_array<double>({static_cast<Py_ssize_t>(res.dist_coeffs.size())});
    if (!res.dist_coeffs.empty()) {
        std::copy(res.dist_coeffs.begin(), res.dist_coeffs.end(), d_arr.mutable_data());
    }
    auto r_arr = sb::alloc_c_array<double>({n_views, Py_ssize_t{3}});
    auto t_arr = sb::alloc_c_array<double>({n_views, Py_ssize_t{3}});
    for (Py_ssize_t v = 0; v < n_views; ++v) {
        std::copy_n(res.rvecs[static_cast<std::size_t>(v)].data(), 3, r_arr.mutable_data() + 3 * v);
        std::copy_n(res.tvecs[static_cast<std::size_t>(v)].data(), 3, t_arr.mutable_data() + 3 * v);
    }

    PyFisheyeCalibrateResult out;
    out.rms = res.rms;
    out.camera_matrix = b::cast<b::object>(std::move(K_arr));
    out.dist_coeffs = b::cast<b::object>(std::move(d_arr));
    out.rvecs = b::cast<b::object>(std::move(r_arr));
    out.tvecs = b::cast<b::object>(std::move(t_arr));
    out.converged = res.converged;
    return out;
}

// 4. calibrate_stereo
b::tuple calibrate_stereo_py(
    b::handle object_points_list_obj,
    b::handle image_points_1_obj,
    b::handle image_points_2_obj,
    b::handle K1_obj,
    b::handle D1_obj,
    b::handle K2_obj,
    b::handle D2_obj,
    b::handle image_size_obj,
    bool fix_intrinsics) {
    const auto [img_w, img_h] = parse_image_size(image_size_obj);
    auto K1 = require_mat_shape(K1_obj, 3, 3, "K1");
    auto K2 = require_mat_shape(K2_obj, 3, 3, "K2");
    const auto D1 = parse_pinhole_dist(D1_obj);
    const auto D2 = parse_pinhole_dist(D2_obj);

    if (!PySequence_Check(object_points_list_obj.ptr()) ||
        !PySequence_Check(image_points_1_obj.ptr()) ||
        !PySequence_Check(image_points_2_obj.ptr())) {
        throw b::type_error("object_points_list, image_points_1, image_points_2 must be sequences");
    }
    const Py_ssize_t n_views = static_cast<Py_ssize_t>(b::len(object_points_list_obj));
    if (static_cast<std::size_t>(n_views) != b::len(image_points_1_obj) ||
        static_cast<std::size_t>(n_views) != b::len(image_points_2_obj) ||
        n_views < 1) {
        throw b::value_error("expected matching sequences of at least 1 view");
    }

    std::vector<sb::array_t<double, sb::array::c_style>> obj_hold, i1_hold, i2_hold;
    std::vector<const double*> obj_ptrs(static_cast<std::size_t>(n_views));
    std::vector<const double*> i1_ptrs(static_cast<std::size_t>(n_views));
    std::vector<const double*> i2_ptrs(static_cast<std::size_t>(n_views));
    std::vector<std::size_t> counts(static_cast<std::size_t>(n_views));
    obj_hold.reserve(static_cast<std::size_t>(n_views));
    i1_hold.reserve(static_cast<std::size_t>(n_views));
    i2_hold.reserve(static_cast<std::size_t>(n_views));

    for (Py_ssize_t v = 0; v < n_views; ++v) {
        auto o_item = b::steal<b::object>(PySequence_GetItem(object_points_list_obj.ptr(), v));
        auto p1_item = b::steal<b::object>(PySequence_GetItem(image_points_1_obj.ptr(), v));
        auto p2_item = b::steal<b::object>(PySequence_GetItem(image_points_2_obj.ptr(), v));
        auto o_arr = require_pts_nxk(o_item, 3, "object_points_list[v]");
        auto p1_arr = require_pts_nxk(p1_item, 2, "image_points_1[v]");
        auto p2_arr = require_pts_nxk(p2_item, 2, "image_points_2[v]");
        if (o_arr.shape(0) != p1_arr.shape(0) || o_arr.shape(0) != p2_arr.shape(0) || o_arr.shape(0) < 4) {
            throw b::value_error("each view must have matching >= 4 points across object, cam1, and cam2");
        }
        obj_ptrs[static_cast<std::size_t>(v)] = o_arr.data();
        i1_ptrs[static_cast<std::size_t>(v)] = p1_arr.data();
        i2_ptrs[static_cast<std::size_t>(v)] = p2_arr.data();
        counts[static_cast<std::size_t>(v)] = static_cast<std::size_t>(o_arr.shape(0));
        obj_hold.push_back(std::move(o_arr));
        i1_hold.push_back(std::move(p1_arr));
        i2_hold.push_back(std::move(p2_arr));
    }

    slimcv::calib3d::CalibrateStereoResult res;
    {
        const double* k1_p = K1.data();
        const double* k2_p = K2.data();
        b::gil_scoped_release release;
        res = slimcv::calib3d::calibrate_stereo(
            obj_ptrs, i1_ptrs, i2_ptrs, counts,
            k1_p, D1, k2_p, D2, img_w, img_h, fix_intrinsics);
    }

    auto K1_out = sb::alloc_c_array<double>({3, 3});
    auto K2_out = sb::alloc_c_array<double>({3, 3});
    auto D1_out = sb::alloc_c_array<double>({static_cast<Py_ssize_t>(res.D1.size())});
    auto D2_out = sb::alloc_c_array<double>({static_cast<Py_ssize_t>(res.D2.size())});
    auto R_out = sb::alloc_c_array<double>({3, 3});
    auto T_out = sb::alloc_c_array<double>({3});
    auto E_out = sb::alloc_c_array<double>({3, 3});
    auto F_out = sb::alloc_c_array<double>({3, 3});

    std::copy_n(res.K1.data(), 9, K1_out.mutable_data());
    std::copy_n(res.K2.data(), 9, K2_out.mutable_data());
    if (!res.D1.empty()) std::copy(res.D1.begin(), res.D1.end(), D1_out.mutable_data());
    if (!res.D2.empty()) std::copy(res.D2.begin(), res.D2.end(), D2_out.mutable_data());
    std::copy_n(res.R.data(), 9, R_out.mutable_data());
    std::copy_n(res.T.data(), 3, T_out.mutable_data());
    std::copy_n(res.E.data(), 9, E_out.mutable_data());
    std::copy_n(res.F.data(), 9, F_out.mutable_data());

    return b::make_tuple(
        res.rms,
        std::move(K1_out),
        std::move(D1_out),
        std::move(K2_out),
        std::move(D2_out),
        std::move(R_out),
        std::move(T_out),
        std::move(E_out),
        std::move(F_out));
}

// 5. ImuPreintegrator Python wrapper
class PyImuPreintegrator {
public:
    PyImuPreintegrator(
        double gyro_noise,
        double accel_noise,
        double bias_walk_gyro,
        double bias_walk_accel,
        b::handle bias_gyro_obj,
        b::handle bias_accel_obj,
        b::handle gravity_obj) {
        double bg[3]{0.0, 0.0, 0.0};
        double ba[3]{0.0, 0.0, 0.0};
        double g[3]{0.0, 0.0, -9.81};
        if (!bias_gyro_obj.is_none()) parse_vec3(bias_gyro_obj, bg, "bias_gyro");
        if (!bias_accel_obj.is_none()) parse_vec3(bias_accel_obj, ba, "bias_accel");
        if (!gravity_obj.is_none()) parse_vec3(gravity_obj, g, "gravity");
        imu_ = slimcv::calib3d::ImuPreintegrator(
            gyro_noise, accel_noise, bias_walk_gyro, bias_walk_accel, bg, ba, g);
    }

    void integrate(b::handle gyro_obj, b::handle accel_obj, double dt) {
        double g_m[3]{}, a_m[3]{};
        parse_vec3(gyro_obj, g_m, "gyro");
        parse_vec3(accel_obj, a_m, "accel");
        imu_.integrate(g_m, a_m, dt);
    }

    void integrate_batch(b::handle gyros_obj, b::handle accels_obj, b::handle dts_obj) {
        auto g_arr = require_pts_nxk(gyros_obj, 3, "gyros");
        auto a_arr = require_pts_nxk(accels_obj, 3, "accels");
        auto dt_arr = sb::as_c_array<double>(dts_obj);
        if (g_arr.shape(0) != a_arr.shape(0) || dt_arr.ndim() != 1 || dt_arr.shape(0) != g_arr.shape(0)) {
            throw b::value_error("gyros (K, 3), accels (K, 3), and dts (K,) must have matching length K");
        }
        const std::size_t n = static_cast<std::size_t>(g_arr.shape(0));
        sb::optional_gil_release release(n >= 1024);
        imu_.integrate_batch(g_arr.data(), a_arr.data(), dt_arr.data(), n);
    }

    b::tuple predict(
        b::handle R_i_obj,
        b::handle p_i_obj,
        b::handle v_i_obj,
        b::handle dbg_obj,
        b::handle dba_obj) const {
        auto R_i = require_mat_shape(R_i_obj, 3, 3, "R_i");
        double p_i[3]{}, v_i[3]{}, dbg[3]{}, dba[3]{};
        parse_vec3(p_i_obj, p_i, "p_i");
        parse_vec3(v_i_obj, v_i, "v_i");
        const double* dbg_p = nullptr;
        const double* dba_p = nullptr;
        if (!dbg_obj.is_none()) {
            parse_vec3(dbg_obj, dbg, "dbg");
            dbg_p = dbg;
        }
        if (!dba_obj.is_none()) {
            parse_vec3(dba_obj, dba, "dba");
            dba_p = dba;
        }
        const auto st = imu_.predict(R_i.data(), p_i, v_i, dbg_p, dba_p);

        auto R_out = sb::alloc_c_array<double>({3, 3});
        auto p_out = sb::alloc_c_array<double>({3});
        auto v_out = sb::alloc_c_array<double>({3});
        std::copy_n(st.R.data(), 9, R_out.mutable_data());
        std::copy_n(st.p.data(), 3, p_out.mutable_data());
        std::copy_n(st.v.data(), 3, v_out.mutable_data());
        return b::make_tuple(std::move(R_out), std::move(p_out), std::move(v_out));
    }

    b::object residual(
        b::handle R_i_obj,
        b::handle p_i_obj,
        b::handle v_i_obj,
        b::handle R_j_obj,
        b::handle p_j_obj,
        b::handle v_j_obj,
        b::handle dbg_obj,
        b::handle dba_obj) const {
        auto R_i = require_mat_shape(R_i_obj, 3, 3, "R_i");
        auto R_j = require_mat_shape(R_j_obj, 3, 3, "R_j");
        double p_i[3]{}, v_i[3]{}, p_j[3]{}, v_j[3]{}, dbg[3]{}, dba[3]{};
        parse_vec3(p_i_obj, p_i, "p_i");
        parse_vec3(v_i_obj, v_i, "v_i");
        parse_vec3(p_j_obj, p_j, "p_j");
        parse_vec3(v_j_obj, v_j, "v_j");
        const double* dbg_p = nullptr;
        const double* dba_p = nullptr;
        if (!dbg_obj.is_none()) {
            parse_vec3(dbg_obj, dbg, "dbg");
            dbg_p = dbg;
        }
        if (!dba_obj.is_none()) {
            parse_vec3(dba_obj, dba, "dba");
            dba_p = dba;
        }
        const auto r = imu_.residual(R_i.data(), p_i, v_i, R_j.data(), p_j, v_j, dbg_p, dba_p);
        auto out = sb::alloc_c_array<double>({9});
        std::copy_n(r.data(), 9, out.mutable_data());
        return std::move(out);
    }

    b::dict jacobians() const {
        const auto j = imu_.jacobians();
        auto make3x3 = [](const std::array<double, 9>& m) {
            auto arr = sb::alloc_c_array<double>({3, 3});
            std::copy_n(m.data(), 9, arr.mutable_data());
            return arr;
        };
        b::dict d;
        d["dR_dbg"] = make3x3(j.dR_dbg);
        d["dv_dba"] = make3x3(j.dv_dba);
        d["dv_dbg"] = make3x3(j.dv_dbg);
        d["dp_dba"] = make3x3(j.dp_dba);
        d["dp_dbg"] = make3x3(j.dp_dbg);
        return d;
    }

    void reset(b::handle bias_gyro_obj, b::handle bias_accel_obj) {
        double bg[3]{}, ba[3]{};
        const double* bg_p = nullptr;
        const double* ba_p = nullptr;
        if (!bias_gyro_obj.is_none()) {
            parse_vec3(bias_gyro_obj, bg, "bias_gyro");
            bg_p = bg;
        }
        if (!bias_accel_obj.is_none()) {
            parse_vec3(bias_accel_obj, ba, "bias_accel");
            ba_p = ba;
        }
        imu_.reset(bg_p, ba_p);
    }

    b::object delta_R() const {
        auto out = sb::alloc_c_array<double>({3, 3});
        std::copy_n(imu_.delta_R().data(), 9, out.mutable_data());
        return std::move(out);
    }
    b::object delta_p() const {
        auto out = sb::alloc_c_array<double>({3});
        std::copy_n(imu_.delta_p().data(), 3, out.mutable_data());
        return std::move(out);
    }
    b::object delta_v() const {
        auto out = sb::alloc_c_array<double>({3});
        std::copy_n(imu_.delta_v().data(), 3, out.mutable_data());
        return std::move(out);
    }
    double dt_sum() const noexcept { return imu_.dt_sum(); }
    b::object covariance() const {
        auto out = sb::alloc_c_array<double>({9, 9});
        std::copy_n(imu_.covariance().data(), 81, out.mutable_data());
        return std::move(out);
    }
    b::object bias_gyro() const {
        auto out = sb::alloc_c_array<double>({3});
        std::copy_n(imu_.bias_gyro().data(), 3, out.mutable_data());
        return std::move(out);
    }
    b::object bias_accel() const {
        auto out = sb::alloc_c_array<double>({3});
        std::copy_n(imu_.bias_accel().data(), 3, out.mutable_data());
        return std::move(out);
    }
    b::object gravity() const {
        auto out = sb::alloc_c_array<double>({3});
        std::copy_n(imu_.gravity().data(), 3, out.mutable_data());
        return std::move(out);
    }

private:
    slimcv::calib3d::ImuPreintegrator imu_;
};

// 7. reconstruct_sfm
PySfmResult reconstruct_sfm_py(
    b::handle K_obj,
    b::handle keypoints_list_obj,
    b::handle pairwise_matches_obj,
    double max_reproj_err,
    std::size_t min_inliers,
    std::size_t ba_iters) {
    auto K = require_mat_shape(K_obj, 3, 3, "K");
    if (!PySequence_Check(keypoints_list_obj.ptr())) {
        throw b::type_error("keypoints_list must be a sequence of (N_v, 2) arrays");
    }
    if (!PySequence_Check(pairwise_matches_obj.ptr())) {
        throw b::type_error("pairwise_matches must be a sequence of (i, j, matches) tuples");
    }

    const std::size_t n_views = b::len(keypoints_list_obj);
    std::vector<sb::array_t<double, sb::array::c_style>> kp_hold;
    std::vector<const double*> kp_ptrs(n_views);
    std::vector<std::size_t> kp_counts(n_views);
    kp_hold.reserve(n_views);

    for (std::size_t v = 0; v < n_views; ++v) {
        auto item = b::steal<b::object>(
            PySequence_GetItem(keypoints_list_obj.ptr(), static_cast<Py_ssize_t>(v)));
        auto arr = require_pts_nxk(item, 2, "keypoints_list[v]");
        kp_ptrs[v] = arr.data();
        kp_counts[v] = static_cast<std::size_t>(arr.shape(0));
        kp_hold.push_back(std::move(arr));
    }

    const std::size_t n_pairs = b::len(pairwise_matches_obj);
    std::vector<slimcv::calib3d::PairwiseMatch> pairs(n_pairs);
    for (std::size_t p = 0; p < n_pairs; ++p) {
        auto rec = b::steal<b::object>(
            PySequence_GetItem(pairwise_matches_obj.ptr(), static_cast<Py_ssize_t>(p)));
        if (!PySequence_Check(rec.ptr()) || b::len(rec) != 3) {
            throw b::value_error("each pairwise_matches entry must be a 3-tuple (i, j, matches)");
        }
        const auto vi = b::cast<Py_ssize_t>(b::steal<b::object>(PySequence_GetItem(rec.ptr(), 0)));
        const auto vj = b::cast<Py_ssize_t>(b::steal<b::object>(PySequence_GetItem(rec.ptr(), 1)));
        if (vi < 0 || vj < 0 ||
            static_cast<std::size_t>(vi) >= n_views ||
            static_cast<std::size_t>(vj) >= n_views) {
            throw b::value_error("pairwise_matches view index out of bounds");
        }
        auto m_obj = b::steal<b::object>(PySequence_GetItem(rec.ptr(), 2));
        auto m_raw = sb::as_array(m_obj);
        if (m_raw.size() > 0 && m_raw.dtype().kind() != 'i' && m_raw.dtype().kind() != 'u') {
            throw b::type_error("pairwise matches array must have integer dtype");
        }
        auto m_arr = sb::as_c_array<std::int64_t>(m_raw);
        if (m_arr.ndim() != 2 || m_arr.shape(1) != 2) {
            throw b::value_error("pairwise matches array must have shape (P, 2)");
        }
        pairs[p].view_i = static_cast<std::size_t>(vi);
        pairs[p].view_j = static_cast<std::size_t>(vj);
        pairs[p].matches.assign(m_arr.data(), m_arr.data() + m_arr.size());
    }

    slimcv::calib3d::SfmResult res;
    {
        const double* k_p = K.data();
        b::gil_scoped_release release;
        res = slimcv::calib3d::reconstruct_sfm(
            k_p, kp_ptrs, kp_counts, pairs, max_reproj_err, min_inliers, ba_iters);
    }

    auto poses_arr = sb::alloc_c_array<double>(
        {static_cast<Py_ssize_t>(res.num_views), Py_ssize_t{4}, Py_ssize_t{4}});
    if (!res.poses.empty()) {
        std::memcpy(poses_arr.mutable_data(), res.poses.data(), res.poses.size() * sizeof(double));
    }

    const Py_ssize_t m_pts = static_cast<Py_ssize_t>(res.points3d.size() / 3);
    auto pts3d_arr = sb::alloc_c_array<double>({m_pts, Py_ssize_t{3}});
    if (!res.points3d.empty()) {
        std::memcpy(pts3d_arr.mutable_data(), res.points3d.data(), res.points3d.size() * sizeof(double));
    }

    const Py_ssize_t n_obs = static_cast<Py_ssize_t>(res.camera_indices.size());
    auto cam_idx_arr = sb::alloc_c_array<std::int64_t>({n_obs});
    auto pt_idx_arr = sb::alloc_c_array<std::int64_t>({n_obs});
    if (n_obs > 0) {
        std::memcpy(cam_idx_arr.mutable_data(), res.camera_indices.data(),
                    res.camera_indices.size() * sizeof(std::int64_t));
        std::memcpy(pt_idx_arr.mutable_data(), res.point_indices.data(),
                    res.point_indices.size() * sizeof(std::int64_t));
    }

    const Py_ssize_t n_reg = static_cast<Py_ssize_t>(res.registered_views.size());
    auto reg_arr = sb::alloc_c_array<std::int64_t>({n_reg});
    if (n_reg > 0) {
        std::memcpy(reg_arr.mutable_data(), res.registered_views.data(),
                    res.registered_views.size() * sizeof(std::int64_t));
    }

    PySfmResult out;
    out.poses = b::cast<b::object>(std::move(poses_arr));
    out.points3d = b::cast<b::object>(std::move(pts3d_arr));
    out.camera_indices = b::cast<b::object>(std::move(cam_idx_arr));
    out.point_indices = b::cast<b::object>(std::move(pt_idx_arr));
    out.registered_views = b::cast<b::object>(std::move(reg_arr));
    out.reproj_rmse = res.reproj_rmse;
    return out;
}

// 8. direct_align_se3
b::tuple direct_align_se3_py(
    b::handle rgb0_obj,
    b::handle depth0_obj,
    b::handle rgb1_obj,
    b::handle depth1_obj,
    b::handle K_obj,
    b::handle init_T_obj,
    std::size_t max_iters,
    double min_depth,
    double max_depth) {
    std::size_t h0 = 0, w0 = 0, h1 = 0, w1 = 0;
    auto g0 = image_to_gray_f64(rgb0_obj, h0, w0, "rgb0");
    auto g1 = image_to_gray_f64(rgb1_obj, h1, w1, "rgb1");
    if (h0 != h1 || w0 != w1) {
        throw b::value_error("rgb0 and rgb1 must have matching spatial dimensions");
    }

    auto d0_arr = sb::as_c_array<double>(depth0_obj);
    auto d1_arr = sb::as_c_array<double>(depth1_obj);
    if (d0_arr.ndim() != 2 || d1_arr.ndim() != 2 ||
        static_cast<std::size_t>(d0_arr.shape(0)) != h0 ||
        static_cast<std::size_t>(d0_arr.shape(1)) != w0 ||
        static_cast<std::size_t>(d1_arr.shape(0)) != h0 ||
        static_cast<std::size_t>(d1_arr.shape(1)) != w0) {
        throw b::value_error("depth0 and depth1 must have shape (H, W) matching rgb0");
    }

    auto K = require_mat_shape(K_obj, 3, 3, "K");

    double init_T_buf[16]{};
    const double* init_T_ptr = nullptr;
    if (!init_T_obj.is_none()) {
        auto T_arr = require_mat_shape(init_T_obj, 4, 4, "init_T");
        std::copy_n(T_arr.data(), 16, init_T_buf);
        init_T_ptr = init_T_buf;
    }

    slimcv::calib3d::DirectAlignResult res;
    {
        const double* d0_p = d0_arr.data();
        const double* d1_p = d1_arr.data();
        const double* k_p = K.data();
        b::gil_scoped_release release;
        res = slimcv::calib3d::direct_align_se3(
            g0.data(), d0_p, g1.data(), d1_p, h0, w0, k_p,
            init_T_ptr, max_iters, min_depth, max_depth);
    }

    auto T_out = sb::alloc_c_array<double>({4, 4});
    std::copy_n(res.T_01.data(), 16, T_out.mutable_data());
    return b::make_tuple(std::move(T_out), res.rmse, res.valid_pixels);
}

}  // namespace

namespace slimcv::bind_api {

void register_calib3d_sfm_ext(nanobind::module_& m) {
    b::module_ target = b::hasattr(m, "calib3d")
        ? b::borrow<b::module_>(m.attr("calib3d"))
        : m;

    b::class_<PyFisheyeCalibrateResult>(target, "FisheyeCalibrateResult")
        .def_ro("rms", &PyFisheyeCalibrateResult::rms)
        .def_ro("camera_matrix", &PyFisheyeCalibrateResult::camera_matrix)
        .def_ro("dist_coeffs", &PyFisheyeCalibrateResult::dist_coeffs)
        .def_ro("rvecs", &PyFisheyeCalibrateResult::rvecs)
        .def_ro("tvecs", &PyFisheyeCalibrateResult::tvecs)
        .def_ro("converged", &PyFisheyeCalibrateResult::converged)
        .def("__getitem__", [](const PyFisheyeCalibrateResult& self, const std::string& key) -> b::object {
            if (key == "rms") return b::cast(self.rms);
            if (key == "camera_matrix") return self.camera_matrix;
            if (key == "dist_coeffs") return self.dist_coeffs;
            if (key == "rvecs") return self.rvecs;
            if (key == "tvecs") return self.tvecs;
            if (key == "converged") return b::cast(self.converged);
            throw b::key_error(("Unknown FisheyeCalibrateResult field: " + key).c_str());
        })
        .def("__repr__", [](const PyFisheyeCalibrateResult& self) {
            return "<FisheyeCalibrateResult rms=" + std::to_string(self.rms) +
                   " converged=" + std::string(self.converged ? "True" : "False") + ">";
        });

    b::class_<PyImuPreintegrator>(target, "ImuPreintegrator",
        "On-manifold IMU preintegrator (Forster et al., TRO 2017) with bias Jacobians and 9x9 covariance propagation.")
        .def(b::init<double, double, double, double, b::handle, b::handle, b::handle>(),
             "gyro_noise"_a = 0.01,
             "accel_noise"_a = 0.1,
             "bias_walk_gyro"_a = 1e-4,
             "bias_walk_accel"_a = 1e-3,
             "bias_gyro"_a = b::none(),
             "bias_accel"_a = b::none(),
             "gravity"_a = b::none())
        .def("integrate", &PyImuPreintegrator::integrate,
             "gyro"_a, "accel"_a, "dt"_a,
             "Integrate a single IMU sample (gyro(3,), accel(3,), dt).")
        .def("integrate_batch", &PyImuPreintegrator::integrate_batch,
             "gyros"_a, "accels"_a, "dts"_a,
             "Integrate a batch of IMU samples (gyros(K,3), accels(K,3), dts(K,)).")
        .def("predict", &PyImuPreintegrator::predict,
             "R_i"_a, "p_i"_a, "v_i"_a, "dbg"_a = b::none(), "dba"_a = b::none(),
             "Predict state (R_j, p_j, v_j) from initial state (R_i, p_i, v_i) and optional bias deltas.")
        .def("residual", &PyImuPreintegrator::residual,
             "R_i"_a, "p_i"_a, "v_i"_a, "R_j"_a, "p_j"_a, "v_j"_a,
             "dbg"_a = b::none(), "dba"_a = b::none(),
             "Compute 9D manifold residual [log(dR^T * R_i^T R_j), dv_err, dp_err].")
        .def("jacobians", &PyImuPreintegrator::jacobians,
             "Return dict of 3x3 bias Jacobians: dR_dbg, dv_dba, dv_dbg, dp_dba, dp_dbg.")
        .def("reset", &PyImuPreintegrator::reset,
             "bias_gyro"_a = b::none(), "bias_accel"_a = b::none(),
             "Reset preintegrated delta state, covariance, and Jacobians.")
        .def_prop_ro("delta_R", &PyImuPreintegrator::delta_R)
        .def_prop_ro("delta_p", &PyImuPreintegrator::delta_p)
        .def_prop_ro("delta_v", &PyImuPreintegrator::delta_v)
        .def_prop_ro("dt_sum", &PyImuPreintegrator::dt_sum)
        .def_prop_ro("covariance", &PyImuPreintegrator::covariance)
        .def_prop_ro("bias_gyro", &PyImuPreintegrator::bias_gyro)
        .def_prop_ro("bias_accel", &PyImuPreintegrator::bias_accel)
        .def_prop_ro("gravity", &PyImuPreintegrator::gravity);

    b::class_<PySfmResult>(target, "SfmResult",
        "Result container returned by reconstruct_sfm.")
        .def_ro("poses", &PySfmResult::poses)
        .def_ro("points3d", &PySfmResult::points3d)
        .def_ro("camera_indices", &PySfmResult::camera_indices)
        .def_ro("point_indices", &PySfmResult::point_indices)
        .def_ro("registered_views", &PySfmResult::registered_views)
        .def_ro("reproj_rmse", &PySfmResult::reproj_rmse)
        .def("__getitem__", [](const PySfmResult& self, const std::string& key) -> b::object {
            if (key == "poses") return self.poses;
            if (key == "points3d") return self.points3d;
            if (key == "camera_indices") return self.camera_indices;
            if (key == "point_indices") return self.point_indices;
            if (key == "registered_views") return self.registered_views;
            if (key == "reproj_rmse") return b::cast(self.reproj_rmse);
            throw b::key_error(("Unknown SfmResult field: " + key).c_str());
        })
        .def("__repr__", [](const PySfmResult& self) {
            return "<SfmResult reproj_rmse=" + std::to_string(self.reproj_rmse) + ">";
        });

    target.def("project_points_fisheye", &project_points_fisheye_py,
               "object_points"_a, "rvec"_a, "tvec"_a, "K"_a, "D"_a = b::none(),
               "Project 3D points using the Kannala-Brandt equidistant fisheye model.");

    target.def("undistort_points_fisheye", &undistort_points_fisheye_py,
               "distorted"_a, "K"_a, "D"_a = b::none(),
               "R"_a = b::none(), "P"_a = b::none(), "max_iters"_a = 15,
               "Undistort 2D fisheye image points via damped Newton inversion.");

    target.def("calibrate_camera_fisheye", &calibrate_camera_fisheye_py,
               "object_points_list"_a, "image_points_list"_a, "image_size"_a,
               "D"_a = b::none(), "flags"_a = 0,
               "Calibrate a Kannala-Brandt fisheye camera across multi-view correspondences.");

    target.def("calibrate_stereo", &calibrate_stereo_py,
               "object_points_list"_a, "image_points_1"_a, "image_points_2"_a,
               "K1"_a, "D1"_a, "K2"_a, "D2"_a, "image_size"_a,
               "fix_intrinsics"_a = true,
               "Calibrate a stereo camera pair returning (rms, K1, D1, K2, D2, R, T, E, F).");

    target.def("reconstruct_sfm", &reconstruct_sfm_py,
               "K"_a, "keypoints_list"_a, "pairwise_matches"_a,
               "max_reproj_err"_a = 4.0, "min_inliers"_a = 12, "ba_iters"_a = 30,
               "Incremental Structure from Motion with 5-pt initialization, P3P/SQPnP, and sparse BA.");

    target.def("direct_align_se3", &direct_align_se3_py,
               "rgb0"_a, "depth0"_a, "rgb1"_a, "depth1"_a, "K"_a,
               "init_T"_a = b::none(), "max_iters"_a = 20,
               "min_depth"_a = 0.05, "max_depth"_a = 10.0,
               "Coarse-to-fine 3-level RGB-D SE(3) direct alignment returning (T_01, rmse, valid_pixels).");

    static PyMethodDef functions[] = {
        SLIMCV_EXPOSE_SIGNATURE(
            project_points_fisheye,
            "object_points, rvec, tvec, K, D=None"),
        SLIMCV_EXPOSE_SIGNATURE(
            undistort_points_fisheye,
            "distorted, K, D=None, R=None, P=None, max_iters=15"),
        SLIMCV_EXPOSE_SIGNATURE(
            calibrate_camera_fisheye,
            "object_points_list, image_points_list, image_size, D=None, flags=0"),
        SLIMCV_EXPOSE_SIGNATURE(
            calibrate_stereo,
            "object_points_list, image_points_1, image_points_2, K1, D1, K2, D2, image_size, fix_intrinsics=True"),
        SLIMCV_EXPOSE_SIGNATURE(
            reconstruct_sfm,
            "K, keypoints_list, pairwise_matches, max_reproj_err=4.0, min_inliers=12, ba_iters=30"),
        SLIMCV_EXPOSE_SIGNATURE(
            direct_align_se3,
            "rgb0, depth0, rgb1, depth1, K, init_T=None, max_iters=20, min_depth=0.05, max_depth=10.0"),
    };
    for (auto& def : functions) {
        sb::expose_signature(target, def);
    }

    if (b::hasattr(target, "__all__")) {
        auto all_obj = target.attr("__all__");
        if (b::isinstance<b::list>(all_obj)) {
            auto names = b::borrow<b::list>(all_obj);
            for (const char* name : {
                     "ImuPreintegrator",
                     "SfmResult",
                     "project_points_fisheye",
                     "undistort_points_fisheye",
                     "calibrate_camera_fisheye",
                     "calibrate_stereo",
                     "reconstruct_sfm",
                     "direct_align_se3"}) {
                names.append(name);
            }
        }
    }
}

}  // namespace slimcv::bind_api
