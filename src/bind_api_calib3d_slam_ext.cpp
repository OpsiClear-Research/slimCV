#include "bind_api_common.hpp"
#include "slimcv/calib3d_slam.hpp"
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
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nb = nanobind;
namespace b = slimcv::bindings;
using namespace nb::literals;

void bind_slam_calib3d(nanobind::module_& sub, nanobind::list& names);

namespace {

std::string to_lower_ascii(std::string s) {
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

b::array_t<double, b::array::c_style> require_mat_3x3(nb::handle obj, const char* name) {
    auto arr = b::as_c_array<double>(obj);
    if (arr.ndim() != 2 || arr.shape(0) != 3 || arr.shape(1) != 3) {
        throw nb::value_error((std::string(name) + " must have shape (3, 3)").c_str());
    }
    return arr;
}

std::vector<double> parse_dist_coeffs(nb::handle obj) {
    if (obj.is_none()) return {};
    auto arr = b::as_c_array<double>(obj);
    if (arr.ndim() > 2 || (arr.ndim() == 2 && arr.shape(0) != 1 && arr.shape(1) != 1)) {
        throw nb::value_error("dist_coeffs must be 1D");
    }
    return std::vector<double>(arr.data(), arr.data() + arr.size());
}

void parse_vec3(nb::handle obj, double out[3], const char* name) {
    auto arr = b::as_c_array<double>(obj);
    if (arr.size() != 3 || arr.ndim() > 2) {
        throw nb::value_error((std::string(name) + " must have 3 elements").c_str());
    }
    std::copy_n(arr.data(), 3, out);
}

struct PyPoseGraphResult {
    nb::object poses;
    nb::object scales;
    double initial_cost = 0.0;
    double final_cost = 0.0;
    std::size_t iterations = 0;
    bool converged = false;
};

PyPoseGraphResult optimize_pose_graph_py(
    nb::handle init_poses_obj,
    nb::handle edges_obj,
    nb::handle relative_poses_obj,
    nb::handle information_obj,
    const std::string& mode_str,
    nb::handle fixed_nodes_obj,
    const std::string& loss_str,
    double f_scale,
    std::size_t max_iters,
    double tol) {
    const auto mode = slimcv::calib3d::parse_pose_graph_mode(mode_str);
    const auto loss = slimcv::optimize::parse_robust_loss(to_lower_ascii(loss_str));
    if (!std::isfinite(f_scale) || f_scale <= 0.0) {
        throw nb::value_error("f_scale must be positive and finite");
    }
    if (!std::isfinite(tol) || tol < 0.0) {
        throw nb::value_error("tol must be non-negative and finite");
    }

    auto init_poses = b::as_c_array<double>(init_poses_obj);
    if (init_poses.ndim() != 3 || init_poses.shape(0) < 1 ||
        init_poses.shape(1) != 4 || init_poses.shape(2) != 4) {
        throw nb::value_error("init_poses must have shape (N, 4, 4) with N >= 1");
    }
    const std::size_t n_nodes = static_cast<std::size_t>(init_poses.shape(0));

    auto edges_raw = b::as_array(edges_obj);
    if (edges_raw.size() > 0 && edges_raw.dtype().kind() != 'i' && edges_raw.dtype().kind() != 'u') {
        throw nb::type_error("edges must have integer dtype");
    }
    auto edges_arr = b::as_c_array<std::int64_t>(edges_raw);
    if (edges_arr.ndim() != 2 || edges_arr.shape(1) != 2) {
        throw nb::value_error("edges must have shape (E, 2)");
    }
    const std::size_t n_edges = static_cast<std::size_t>(edges_arr.shape(0));

    auto rel_poses = b::as_c_array<double>(relative_poses_obj);
    if (rel_poses.ndim() != 3 ||
        static_cast<std::size_t>(rel_poses.shape(0)) != n_edges ||
        rel_poses.shape(1) != 4 || rel_poses.shape(2) != 4) {
        throw nb::value_error("relative_poses must have shape (E, 4, 4) matching edges");
    }

    std::vector<int> edges_i(n_edges * 2);
    for (std::size_t k = 0; k < n_edges * 2; ++k) {
        const std::int64_t idx = edges_arr.data()[k];
        if (idx < 0 || static_cast<std::size_t>(idx) >= n_nodes) {
            throw nb::value_error("edges contains out-of-bounds node index");
        }
        edges_i[k] = static_cast<int>(idx);
    }

    const std::size_t dof = (mode == slimcv::calib3d::PoseGraphMode::sim3) ? 7 : 6;
    b::array_t<double, b::array::c_style> info_arr;
    const double* info_ptr = nullptr;
    if (!information_obj.is_none()) {
        info_arr = b::as_c_array<double>(information_obj);
        if (info_arr.ndim() != 3 ||
            static_cast<std::size_t>(info_arr.shape(0)) != n_edges ||
            static_cast<std::size_t>(info_arr.shape(1)) != dof ||
            static_cast<std::size_t>(info_arr.shape(2)) != dof) {
            throw nb::value_error(
                ("information must have shape (E, " + std::to_string(dof) + ", " +
                 std::to_string(dof) + ")").c_str());
        }
        info_ptr = info_arr.data();
    }

    slimcv::calib3d::PoseGraphOptions opts;
    opts.mode = mode;
    opts.loss = loss;
    opts.f_scale = f_scale;
    opts.max_iters = max_iters;
    opts.tol = tol;

    if (fixed_nodes_obj.is_none()) {
        opts.fix_first_if_empty = true;
    } else {
        opts.fix_first_if_empty = false;
        auto fn_raw = b::as_array(fixed_nodes_obj);
        if (fn_raw.ndim() != 1) {
            throw nb::value_error("fixed_nodes must be None or a 1D integer sequence");
        }
        if (fn_raw.size() > 0 && fn_raw.dtype().kind() != 'i' && fn_raw.dtype().kind() != 'u') {
            throw nb::type_error("fixed_nodes must contain integers");
        }
        auto fn_arr = b::as_c_array<std::int64_t>(fn_raw);
        opts.fixed_nodes.resize(static_cast<std::size_t>(fn_arr.size()));
        for (Py_ssize_t k = 0; k < fn_arr.size(); ++k) {
            const std::int64_t idx = fn_arr.data()[k];
            if (idx < 0 || static_cast<std::size_t>(idx) >= n_nodes) {
                throw nb::value_error("fixed_nodes index out of bounds");
            }
            opts.fixed_nodes[static_cast<std::size_t>(k)] = static_cast<int>(idx);
        }
    }

    slimcv::calib3d::PoseGraphResult res;
    {
        nb::gil_scoped_release release;
        res = slimcv::calib3d::optimize_pose_graph(
            n_nodes, init_poses.data(), n_edges,
            edges_i.empty() ? nullptr : edges_i.data(),
            n_edges > 0 ? rel_poses.data() : nullptr,
            info_ptr, opts);
    }

    auto out_poses = b::alloc_c_array<double>({static_cast<Py_ssize_t>(n_nodes), Py_ssize_t{4}, Py_ssize_t{4}});
    auto out_scales = b::alloc_c_array<double>({static_cast<Py_ssize_t>(n_nodes)});
    if (!res.poses.empty()) {
        std::memcpy(out_poses.mutable_data(), res.poses.data(), res.poses.size() * sizeof(double));
    }
    if (!res.scales.empty()) {
        std::memcpy(out_scales.mutable_data(), res.scales.data(), res.scales.size() * sizeof(double));
    }

    PyPoseGraphResult out;
    out.poses = nb::cast<nb::object>(std::move(out_poses));
    out.scales = nb::cast<nb::object>(std::move(out_scales));
    out.initial_cost = res.initial_cost;
    out.final_cost = res.final_cost;
    out.iterations = res.iterations;
    out.converged = res.converged;
    return out;
}

nb::object project_points_omni_py(
    nb::handle pts3d_obj,
    nb::handle rvec_obj,
    nb::handle tvec_obj,
    nb::handle K_obj,
    double xi,
    nb::handle dist_obj,
    bool return_jacobian) {
    if (!std::isfinite(xi)) {
        throw nb::value_error("xi must be finite");
    }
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
            b::optional_gil_release release(n >= 1024);
            ok = slimcv::calib3d::project_points_omni(
                pts_raw.data(), static_cast<std::size_t>(n),
                R, t, K.data(), xi, dist, out_pts.mutable_data());
        }
        if (!ok) throw std::runtime_error("project_points_omni failed");
        return std::move(out_pts);
    }

    const Py_ssize_t jac_cols = static_cast<Py_ssize_t>(11 + dist.size());
    auto out_jac = b::alloc_c_array<double>({2 * n, jac_cols});
    bool ok = false;
    {
        b::optional_gil_release release(n >= 512);
        ok = slimcv::calib3d::project_points_omni(
            pts_raw.data(), static_cast<std::size_t>(n),
            R, t, K.data(), xi, dist, out_pts.mutable_data(),
            out_jac.mutable_data(), rvec);
    }
    if (!ok) throw std::runtime_error("project_points_omni failed");
    return nb::make_tuple(std::move(out_pts), std::move(out_jac));
}

b::array_t<double> undistort_points_omni_py(
    nb::handle pts_obj,
    nb::handle K_obj,
    double xi,
    nb::handle dist_obj,
    int max_iters,
    double tol) {
    if (!std::isfinite(xi)) {
        throw nb::value_error("xi must be finite");
    }
    if (max_iters <= 0) {
        throw nb::value_error("max_iters must be positive");
    }
    if (!std::isfinite(tol) || tol <= 0.0) {
        throw nb::value_error("tol must be positive and finite");
    }
    auto pts = b::as_c_array<double>(pts_obj);
    Py_ssize_t n = 0;
    if (pts.ndim() == 1 && pts.shape(0) == 2) {
        n = 1;
    } else if (pts.ndim() == 2 && pts.shape(1) == 2) {
        n = pts.shape(0);
    } else {
        throw nb::value_error("points_2d must have shape (N, 2) or (2,)");
    }

    auto K = require_mat_3x3(K_obj, "K");
    const auto dist = parse_dist_coeffs(dist_obj);

    auto out = b::alloc_c_array<double>({n, Py_ssize_t{2}});
    bool ok = false;
    {
        b::optional_gil_release release(n >= 1024);
        ok = slimcv::calib3d::undistort_points_omni(
            pts.data(), static_cast<std::size_t>(n),
            K.data(), xi, dist, out.mutable_data(), max_iters, tol);
    }
    if (!ok) throw std::runtime_error("undistort_points_omni failed");
    return out;
}

nb::dict calibrate_camera_omni_py(
    nb::handle obj_views_obj,
    nb::handle img_views_obj,
    nb::handle image_size_obj,
    nb::handle init_K_obj,
    double init_xi,
    std::size_t max_iters) {
    if (!std::isfinite(init_xi) || init_xi < 0.0) {
        throw nb::value_error("init_xi must be non-negative and finite");
    }
    if (max_iters == 0) {
        throw nb::value_error("max_iters must be at least 1");
    }
    if (!PySequence_Check(image_size_obj.ptr()) || nb::len(image_size_obj) != 2) {
        throw nb::value_error("image_size must be a (width, height) pair");
    }
    const Py_ssize_t w_sz = nb::cast<Py_ssize_t>(nb::steal<nb::object>(PySequence_GetItem(image_size_obj.ptr(), 0)));
    const Py_ssize_t h_sz = nb::cast<Py_ssize_t>(nb::steal<nb::object>(PySequence_GetItem(image_size_obj.ptr(), 1)));
    if (w_sz <= 0 || h_sz <= 0) {
        throw nb::value_error("image_size width and height must be positive");
    }

    if (!PySequence_Check(obj_views_obj.ptr()) || !PySequence_Check(img_views_obj.ptr())) {
        throw nb::type_error("object_points_list and image_points_list must be sequences of arrays");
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
        auto oa = b::as_c_array<double>(o_item);
        auto ia = b::as_c_array<double>(i_item);
        if (oa.ndim() != 2 || oa.shape(1) != 3 || ia.ndim() != 2 || ia.shape(1) != 2 ||
            oa.shape(0) != ia.shape(0) || oa.shape(0) < 4) {
            throw nb::value_error("each view must have matching (M, 3) object_points and (M, 2) image_points with M >= 4");
        }
        obj_ptrs[static_cast<std::size_t>(v)] = oa.data();
        img_ptrs[static_cast<std::size_t>(v)] = ia.data();
        counts[static_cast<std::size_t>(v)] = static_cast<std::size_t>(oa.shape(0));
        obj_hold.push_back(std::move(oa));
        img_hold.push_back(std::move(ia));
    }

    b::array_t<double, b::array::c_style> init_K_arr;
    slimcv::calib3d::CalibrateOmniOptions opts;
    opts.image_width = static_cast<std::size_t>(w_sz);
    opts.image_height = static_cast<std::size_t>(h_sz);
    opts.init_xi = init_xi;
    opts.max_iters = max_iters;
    if (!init_K_obj.is_none()) {
        init_K_arr = require_mat_3x3(init_K_obj, "init_K");
        opts.init_K = init_K_arr.data();
    }

    slimcv::calib3d::CalibrateOmniResult res;
    {
        nb::gil_scoped_release release;
        res = slimcv::calib3d::calibrate_camera_omni(obj_ptrs, img_ptrs, counts, opts);
    }

    auto K_out = b::alloc_c_array<double>({3, 3});
    std::copy_n(res.K.data(), 9, K_out.mutable_data());

    auto dist_out = b::alloc_c_array<double>({static_cast<Py_ssize_t>(res.dist_coeffs.size())});
    if (!res.dist_coeffs.empty()) {
        std::memcpy(dist_out.mutable_data(), res.dist_coeffs.data(), res.dist_coeffs.size() * sizeof(double));
    }

    auto rvecs_out = b::alloc_c_array<double>({n_views, Py_ssize_t{3}});
    auto tvecs_out = b::alloc_c_array<double>({n_views, Py_ssize_t{3}});
    for (Py_ssize_t v = 0; v < n_views; ++v) {
        std::copy_n(res.rvecs[static_cast<std::size_t>(v)].data(), 3, rvecs_out.mutable_data() + 3 * v);
        std::copy_n(res.tvecs[static_cast<std::size_t>(v)].data(), 3, tvecs_out.mutable_data() + 3 * v);
    }

    nb::dict d;
    d["K"] = std::move(K_out);
    d["xi"] = res.xi;
    d["dist_coeffs"] = std::move(dist_out);
    d["rvecs"] = std::move(rvecs_out);
    d["tvecs"] = std::move(tvecs_out);
    d["rmse"] = res.rmse;
    d["converged"] = res.converged;
    return d;
}

nb::tuple calibrate_hand_eye_py(
    nb::handle R_g2b_obj,
    nb::handle t_g2b_obj,
    nb::handle R_t2c_obj,
    nb::handle t_t2c_obj,
    const std::string& method_str) {
    const auto method = slimcv::calib3d::parse_hand_eye_method(method_str);

    auto Rg = b::as_c_array<double>(R_g2b_obj);
    auto Rc = b::as_c_array<double>(R_t2c_obj);
    if (Rg.ndim() != 3 || Rg.shape(1) != 3 || Rg.shape(2) != 3) {
        throw nb::value_error("R_gripper2base must have shape (N, 3, 3)");
    }
    if (Rc.ndim() != 3 || Rc.shape(1) != 3 || Rc.shape(2) != 3 || Rc.shape(0) != Rg.shape(0)) {
        throw nb::value_error("R_target2cam must have shape (N, 3, 3) matching R_gripper2base");
    }
    const Py_ssize_t n = Rg.shape(0);
    if (n < 3) {
        throw nb::value_error("calibrate_hand_eye requires at least 3 poses");
    }

    auto tg = b::as_c_array<double>(t_g2b_obj);
    auto tc = b::as_c_array<double>(t_t2c_obj);
    auto valid_t = [n](const b::array_t<double, b::array::c_style>& a) {
        if (a.shape(0) != n) return false;
        if (a.ndim() == 2 && a.shape(1) == 3) return true;
        if (a.ndim() == 3 && a.shape(1) == 3 && a.shape(2) == 1) return true;
        return false;
    };
    if (!valid_t(tg)) {
        throw nb::value_error("t_gripper2base must have shape (N, 3) or (N, 3, 1)");
    }
    if (!valid_t(tc)) {
        throw nb::value_error("t_target2cam must have shape (N, 3) or (N, 3, 1)");
    }

    slimcv::calib3d::HandEyeResult res;
    {
        nb::gil_scoped_release release;
        res = slimcv::calib3d::calibrate_hand_eye(
            static_cast<std::size_t>(n), Rg.data(), tg.data(), Rc.data(), tc.data(), method);
    }
    if (!res.success) {
        throw std::runtime_error("calibrate_hand_eye failed");
    }

    auto R_out = b::alloc_c_array<double>({3, 3});
    auto t_out = b::alloc_c_array<double>({3});
    std::copy_n(res.R.data(), 9, R_out.mutable_data());
    std::copy_n(res.t.data(), 3, t_out.mutable_data());
    return nb::make_tuple(std::move(R_out), std::move(t_out));
}

nb::tuple detect_charuco_corners_py(
    nb::handle image_obj,
    nb::handle marker_corners_obj,
    nb::handle marker_ids_obj,
    int squares_x,
    int squares_y,
    double square_length,
    double marker_length,
    int subpix_win) {
    auto raw_img = b::as_array(image_obj);
    if (raw_img.ndim() != 2 && raw_img.ndim() != 3) {
        throw nb::value_error("image must have shape (H, W) or (H, W, C)");
    }
    if (raw_img.dtype().kind() == 'c' || raw_img.dtype().itemsize() > 8) {
        throw nb::type_error("image must have real numeric dtype");
    }
    auto img_f64 = b::as_c_array<double>(raw_img);
    const std::size_t h = static_cast<std::size_t>(img_f64.shape(0));
    const std::size_t w = static_cast<std::size_t>(img_f64.shape(1));
    if (h == 0 || w == 0) {
        throw nb::value_error("image must be non-empty");
    }

    std::vector<double> gray(h * w);
    const double* p_img = img_f64.data();
    if (img_f64.ndim() == 2) {
        std::copy_n(p_img, h * w, gray.data());
    } else {
        const std::size_t ch = static_cast<std::size_t>(img_f64.shape(2));
        if (ch == 1) {
            std::copy_n(p_img, h * w, gray.data());
        } else if (ch == 3 || ch == 4) {
            for (std::size_t i = 0; i < h * w; ++i) {
                const double* px = p_img + i * ch;
                gray[i] = 0.2125 * px[0] + 0.7154 * px[1] + 0.0721 * px[2];
            }
        } else {
            throw nb::value_error("3D image must have 1, 3, or 4 channels");
        }
    }

    // Parse marker_corners: accept (M, 4, 2), (M, 1, 4, 2), or Python list of (4, 2) / (1, 4, 2)
    std::vector<double> mc_buf;
    std::size_t n_markers = 0;
    if (PyArray_Check(marker_corners_obj.ptr())) {
        auto mc = b::as_c_array<double>(marker_corners_obj);
        if (mc.ndim() == 3 && mc.shape(1) == 4 && mc.shape(2) == 2) {
            n_markers = static_cast<std::size_t>(mc.shape(0));
            mc_buf.assign(mc.data(), mc.data() + mc.size());
        } else if (mc.ndim() == 4 && mc.shape(1) == 1 && mc.shape(2) == 4 && mc.shape(3) == 2) {
            n_markers = static_cast<std::size_t>(mc.shape(0));
            mc_buf.assign(mc.data(), mc.data() + mc.size());
        } else if (mc.size() == 0) {
            n_markers = 0;
        } else {
            throw nb::value_error("marker_corners must have shape (M, 4, 2)");
        }
    } else {
        auto seq = b::snapshot_sequence_tuple(marker_corners_obj, "marker_corners must be an array or sequence");
        n_markers = seq.size();
        mc_buf.reserve(n_markers * 8);
        for (nb::handle item : seq) {
            auto ma = b::as_c_array<double>(item);
            if ((ma.ndim() == 2 && ma.shape(0) == 4 && ma.shape(1) == 2) ||
                (ma.ndim() == 3 && ma.shape(0) == 1 && ma.shape(1) == 4 && ma.shape(2) == 2)) {
                mc_buf.insert(mc_buf.end(), ma.data(), ma.data() + 8);
            } else {
                throw nb::value_error("each marker corner entry must have shape (4, 2)");
            }
        }
    }

    auto ids_raw = b::as_array(marker_ids_obj);
    if (ids_raw.size() > 0 && ids_raw.dtype().kind() != 'i' && ids_raw.dtype().kind() != 'u') {
        throw nb::type_error("marker_ids must have integer dtype");
    }
    auto ids_arr = b::as_c_array<std::int64_t>(ids_raw);
    if (static_cast<std::size_t>(ids_arr.size()) != n_markers) {
        throw nb::value_error("marker_ids length must match marker_corners count");
    }
    std::vector<int> mids(n_markers);
    for (std::size_t i = 0; i < n_markers; ++i) {
        mids[i] = static_cast<int>(ids_arr.data()[i]);
    }

    slimcv::calib3d::CharucoCornersResult res;
    {
        nb::gil_scoped_release release;
        res = slimcv::calib3d::detect_charuco_corners(
            gray.data(), h, w, n_markers,
            mc_buf.empty() ? nullptr : mc_buf.data(),
            mids.empty() ? nullptr : mids.data(),
            squares_x, squares_y, square_length, marker_length, subpix_win);
    }

    const Py_ssize_t k = static_cast<Py_ssize_t>(res.ids.size());
    auto corners_out = b::alloc_c_array<double>({k, Py_ssize_t{2}});
    auto ids_out = b::alloc_c_array<std::int32_t>({k});
    if (k > 0) {
        std::memcpy(corners_out.mutable_data(), res.corners.data(), res.corners.size() * sizeof(double));
        std::int32_t* idp = ids_out.mutable_data();
        for (Py_ssize_t i = 0; i < k; ++i) {
            idp[i] = static_cast<std::int32_t>(res.ids[static_cast<std::size_t>(i)]);
        }
    }
    return nb::make_tuple(std::move(corners_out), std::move(ids_out));
}

nb::tuple estimate_pose_charuco_board_py(
    nb::handle charuco_corners_obj,
    nb::handle charuco_ids_obj,
    int squares_x,
    int squares_y,
    double square_length,
    double marker_length,
    nb::handle K_obj,
    nb::handle dist_obj) {
    auto cc = b::as_c_array<double>(charuco_corners_obj);
    std::size_t n_corners = 0;
    if (cc.ndim() == 2 && cc.shape(1) == 2) {
        n_corners = static_cast<std::size_t>(cc.shape(0));
    } else if (cc.ndim() == 3 && cc.shape(1) == 1 && cc.shape(2) == 2) {
        n_corners = static_cast<std::size_t>(cc.shape(0));
    } else if (cc.size() == 0) {
        n_corners = 0;
    } else {
        throw nb::value_error("charuco_corners must have shape (N, 2)");
    }

    auto ids_raw = b::as_array(charuco_ids_obj);
    if (ids_raw.size() > 0 && ids_raw.dtype().kind() != 'i' && ids_raw.dtype().kind() != 'u') {
        throw nb::type_error("charuco_ids must have integer dtype");
    }
    auto ids_arr = b::as_c_array<std::int64_t>(ids_raw);
    if (static_cast<std::size_t>(ids_arr.size()) != n_corners) {
        throw nb::value_error("charuco_ids length must match charuco_corners count");
    }
    std::vector<int> cids(n_corners);
    for (std::size_t i = 0; i < n_corners; ++i) {
        cids[i] = static_cast<int>(ids_arr.data()[i]);
    }

    auto K = require_mat_3x3(K_obj, "K");
    const auto dist = parse_dist_coeffs(dist_obj);

    slimcv::calib3d::CharucoPoseResult res;
    {
        nb::gil_scoped_release release;
        res = slimcv::calib3d::estimate_pose_charuco_board(
            n_corners,
            n_corners > 0 ? cc.data() : nullptr,
            cids.empty() ? nullptr : cids.data(),
            squares_x, squares_y, square_length, marker_length,
            K.data(), dist);
    }

    auto rvec_out = b::alloc_c_array<double>({3});
    auto tvec_out = b::alloc_c_array<double>({3});
    std::copy_n(res.rvec.data(), 3, rvec_out.mutable_data());
    std::copy_n(res.tvec.data(), 3, tvec_out.mutable_data());

    auto inliers_out = b::alloc_c_array<bool>({static_cast<Py_ssize_t>(n_corners)});
    bool* mptr = inliers_out.mutable_data();
    for (std::size_t i = 0; i < n_corners; ++i) {
        mptr[i] = (res.inliers[i] != 0);
    }
    return nb::make_tuple(res.success, std::move(rvec_out), std::move(tvec_out), std::move(inliers_out));
}

}  // namespace

void bind_slam_calib3d(nanobind::module_& sub, nanobind::list& names) {
    nb::class_<PyPoseGraphResult>(sub, "PoseGraphResult")
        .def_ro("poses", &PyPoseGraphResult::poses)
        .def_ro("scales", &PyPoseGraphResult::scales)
        .def_ro("initial_cost", &PyPoseGraphResult::initial_cost)
        .def_ro("final_cost", &PyPoseGraphResult::final_cost)
        .def_ro("iterations", &PyPoseGraphResult::iterations)
        .def_ro("converged", &PyPoseGraphResult::converged)
        .def("__getitem__", [](const PyPoseGraphResult& self, const std::string& key) -> nb::object {
            if (key == "poses") return self.poses;
            if (key == "scales") return self.scales;
            if (key == "initial_cost") return nb::cast(self.initial_cost);
            if (key == "final_cost") return nb::cast(self.final_cost);
            if (key == "iterations") return nb::cast(self.iterations);
            if (key == "converged") return nb::cast(self.converged);
            throw nb::key_error(("Unknown PoseGraphResult field: " + key).c_str());
        })
        .def("__repr__", [](const PyPoseGraphResult& self) {
            return "<PoseGraphResult initial_cost=" + std::to_string(self.initial_cost) +
                   " final_cost=" + std::to_string(self.final_cost) +
                   " iterations=" + std::to_string(self.iterations) +
                   " converged=" + std::string(self.converged ? "True" : "False") + ">";
        });
    names.append("PoseGraphResult");

    sub.def("optimize_pose_graph", &optimize_pose_graph_py,
            "init_poses"_a, "edges"_a, "relative_poses"_a,
            "information"_a = nb::none(),
            "mode"_a = "se3",
            "fixed_nodes"_a = nb::none(),
            "loss"_a = "huber",
            "f_scale"_a = 1.0,
            "max_iters"_a = 50,
            "tol"_a = 1e-9);
    names.append("optimize_pose_graph");

    sub.def("project_points_omni", &project_points_omni_py,
            "points_3d"_a, "rvec"_a, "tvec"_a, "K"_a, "xi"_a,
            "dist_coeffs"_a = nb::none(),
            "return_jacobian"_a = false);
    names.append("project_points_omni");

    sub.def("undistort_points_omni", &undistort_points_omni_py,
            "points_2d"_a, "K"_a, "xi"_a,
            "dist_coeffs"_a = nb::none(),
            "max_iters"_a = 20,
            "tol"_a = 1e-12);
    names.append("undistort_points_omni");

    sub.def("calibrate_camera_omni", &calibrate_camera_omni_py,
            "object_points_list"_a, "image_points_list"_a, "image_size"_a,
            "init_K"_a = nb::none(),
            "init_xi"_a = 1.0,
            "max_iters"_a = 100);
    names.append("calibrate_camera_omni");

    sub.def("calibrate_hand_eye", &calibrate_hand_eye_py,
            "R_gripper2base"_a, "t_gripper2base"_a,
            "R_target2cam"_a, "t_target2cam"_a,
            "method"_a = "tsai");
    names.append("calibrate_hand_eye");

    sub.def("detect_charuco_corners", &detect_charuco_corners_py,
            "image"_a, "marker_corners"_a, "marker_ids"_a,
            "squares_x"_a, "squares_y"_a, "square_length"_a, "marker_length"_a,
            "subpix_win"_a = 3);
    names.append("detect_charuco_corners");

    sub.def("estimate_pose_charuco_board", &estimate_pose_charuco_board_py,
            "charuco_corners"_a, "charuco_ids"_a,
            "squares_x"_a, "squares_y"_a, "square_length"_a, "marker_length"_a,
            "K"_a, "dist_coeffs"_a = nb::none());
    names.append("estimate_pose_charuco_board");

    static PyMethodDef functions[] = {
        SLIMCV_EXPOSE_SIGNATURE(
            optimize_pose_graph,
            "init_poses, edges, relative_poses, information=None, mode='se3', fixed_nodes=None, "
            "loss='huber', f_scale=1.0, max_iters=50, tol=1e-9"),
        SLIMCV_EXPOSE_SIGNATURE(
            project_points_omni,
            "points_3d, rvec, tvec, K, xi, dist_coeffs=None, return_jacobian=False"),
        SLIMCV_EXPOSE_SIGNATURE(
            undistort_points_omni,
            "points_2d, K, xi, dist_coeffs=None, max_iters=20, tol=1e-12"),
        SLIMCV_EXPOSE_SIGNATURE(
            calibrate_camera_omni,
            "object_points_list, image_points_list, image_size, init_K=None, init_xi=1.0, max_iters=100"),
        SLIMCV_EXPOSE_SIGNATURE(
            calibrate_hand_eye,
            "R_gripper2base, t_gripper2base, R_target2cam, t_target2cam, method='tsai'"),
        SLIMCV_EXPOSE_SIGNATURE(
            detect_charuco_corners,
            "image, marker_corners, marker_ids, squares_x, squares_y, square_length, marker_length, subpix_win=3"),
        SLIMCV_EXPOSE_SIGNATURE(
            estimate_pose_charuco_board,
            "charuco_corners, charuco_ids, squares_x, squares_y, square_length, marker_length, K, dist_coeffs=None"),
    };
    for (auto& def : functions) {
        b::expose_signature(sub, def);
    }
}
