#include "wasm_ndarray.hpp"
#include "slimcv/calib3d_slam.hpp"
#include "slimcv/lie.hpp"

#include <emscripten/bind.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace slimcv::wasm::calib3d_slam_ext {
namespace {

std::string to_lower_ascii(std::string s) {
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

void require_3x3(const WasmInputView& v, const char* name) {
    if (v.shape.size() != 2 || v.shape[0] != 3 || v.shape[1] != 3 || v.n != 9) {
        throw std::invalid_argument(std::string(name) + " must have shape (3, 3)");
    }
}

std::vector<double> parse_optional_dist(
    std::uintptr_t ptr, int dt, const std::vector<double>& sh, bool has_dist) {
    if (!has_dist || ptr == 0 || sh.empty()) return {};
    const auto v = WasmInputView::from_wasm_heap(ptr, dt, sh);
    if (v.shape.size() > 2) {
        throw std::invalid_argument("dist_coeffs must be 1D");
    }
    return copy_cast_real<double>(v.ptr, v.n, v.dtype);
}

struct PoseGraphWasmResult {
    WasmArray poses;
    WasmArray scales;
    double initial_cost = 0.0;
    double final_cost = 0.0;
    int iterations = 0;
    bool converged = false;
};

struct CalibrateOmniWasmResult {
    WasmArray K;
    double xi = 1.0;
    WasmArray dist_coeffs;
    WasmArray rvecs;
    WasmArray tvecs;
    double rmse = 0.0;
    bool converged = false;
};

struct HandEyeWasmResult {
    WasmArray R;
    WasmArray t;
};

struct CharucoCornersWasmResult {
    WasmArray corners;
    WasmArray ids;
};

struct CharucoPoseWasmResult {
    bool success = false;
    WasmArray rvec;
    WasmArray tvec;
    WasmArray inliers;
};

PoseGraphWasmResult calib3d_optimize_pose_graph(
    std::uintptr_t init_ptr, int init_dt, const std::vector<double>& init_sh,
    std::uintptr_t edges_ptr, int edges_dt, const std::vector<double>& edges_sh,
    std::uintptr_t rel_ptr, int rel_dt, const std::vector<double>& rel_sh,
    std::uintptr_t info_ptr, int info_dt, const std::vector<double>& info_sh, bool has_info,
    const std::string& mode_str,
    std::uintptr_t fixed_ptr, int fixed_dt, const std::vector<double>& fixed_sh, bool has_fixed,
    const std::string& loss_str,
    double f_scale,
    int max_iters,
    double tol) {
    if (max_iters < 0) {
        throw std::invalid_argument("max_iters must be non-negative");
    }
    const auto mode = slimcv::calib3d::parse_pose_graph_mode(mode_str);
    const auto loss = slimcv::optimize::parse_robust_loss(to_lower_ascii(loss_str));
    if (!std::isfinite(f_scale) || f_scale <= 0.0) {
        throw std::invalid_argument("f_scale must be positive and finite");
    }
    if (!std::isfinite(tol) || tol < 0.0) {
        throw std::invalid_argument("tol must be non-negative and finite");
    }

    const auto iv = WasmInputView::from_wasm_heap(init_ptr, init_dt, init_sh);
    if (iv.shape.size() != 3 || iv.shape[0] < 1 || iv.shape[1] != 4 || iv.shape[2] != 4) {
        throw std::invalid_argument("init_poses must have shape (N, 4, 4) with N >= 1");
    }
    const std::size_t n_nodes = iv.shape[0];
    const auto init_poses = copy_cast_real<double>(iv.ptr, iv.n, iv.dtype);

    const auto ev = WasmInputView::from_wasm_heap(edges_ptr, edges_dt, edges_sh);
    if (ev.shape.size() != 2 || ev.shape[1] != 2) {
        throw std::invalid_argument("edges must have shape (E, 2)");
    }
    const std::size_t n_edges = ev.shape[0];
    const auto edges_d = copy_cast_real<double>(ev.ptr, ev.n, ev.dtype);
    std::vector<int> edges_i(n_edges * 2);
    for (std::size_t k = 0; k < n_edges * 2; ++k) {
        const auto idx = static_cast<std::ptrdiff_t>(std::llround(edges_d[k]));
        if (idx < 0 || static_cast<std::size_t>(idx) >= n_nodes) {
            throw std::invalid_argument("edges contains out-of-bounds node index");
        }
        edges_i[k] = static_cast<int>(idx);
    }

    const auto rv = WasmInputView::from_wasm_heap(rel_ptr, rel_dt, rel_sh);
    if (rv.shape.size() != 3 || rv.shape[0] != n_edges || rv.shape[1] != 4 || rv.shape[2] != 4) {
        throw std::invalid_argument("relative_poses must have shape (E, 4, 4)");
    }
    const auto rel_poses = copy_cast_real<double>(rv.ptr, rv.n, rv.dtype);

    const std::size_t dof = (mode == slimcv::calib3d::PoseGraphMode::sim3) ? 7 : 6;
    std::vector<double> info_vec;
    const double* info_raw = nullptr;
    if (has_info && info_ptr != 0 && !info_sh.empty()) {
        const auto infv = WasmInputView::from_wasm_heap(info_ptr, info_dt, info_sh);
        if (infv.shape.size() != 3 || infv.shape[0] != n_edges ||
            infv.shape[1] != dof || infv.shape[2] != dof) {
            throw std::invalid_argument("information has unexpected shape");
        }
        info_vec = copy_cast_real<double>(infv.ptr, infv.n, infv.dtype);
        info_raw = info_vec.data();
    }

    slimcv::calib3d::PoseGraphOptions opts;
    opts.mode = mode;
    opts.loss = loss;
    opts.f_scale = f_scale;
    opts.max_iters = static_cast<std::size_t>(max_iters);
    opts.tol = tol;

    if (!has_fixed) {
        opts.fix_first_if_empty = true;
    } else {
        opts.fix_first_if_empty = false;
        if (fixed_ptr != 0 && !fixed_sh.empty()) {
            const auto fv = WasmInputView::from_wasm_heap(fixed_ptr, fixed_dt, fixed_sh);
            const auto f_d = copy_cast_real<double>(fv.ptr, fv.n, fv.dtype);
            opts.fixed_nodes.resize(fv.n);
            for (std::size_t k = 0; k < fv.n; ++k) {
                const auto idx = static_cast<std::ptrdiff_t>(std::llround(f_d[k]));
                if (idx < 0 || static_cast<std::size_t>(idx) >= n_nodes) {
                    throw std::invalid_argument("fixed_nodes index out of bounds");
                }
                opts.fixed_nodes[k] = static_cast<int>(idx);
            }
        }
    }

    const auto res = slimcv::calib3d::optimize_pose_graph(
        n_nodes, init_poses.data(), n_edges,
        edges_i.empty() ? nullptr : edges_i.data(),
        rel_poses.empty() ? nullptr : rel_poses.data(),
        info_raw, opts);

    PoseGraphWasmResult out;
    out.poses = WasmArray::from_vector(res.poses, {n_nodes, std::size_t{4}, std::size_t{4}});
    out.scales = WasmArray::from_vector(res.scales, {n_nodes});
    out.initial_cost = res.initial_cost;
    out.final_cost = res.final_cost;
    out.iterations = static_cast<int>(res.iterations);
    out.converged = res.converged;
    return out;
}

std::vector<WasmArray> calib3d_project_points_omni(
    std::uintptr_t pts_ptr, int pts_dt, const std::vector<double>& pts_sh,
    std::uintptr_t rvec_ptr, int rvec_dt, const std::vector<double>& rvec_sh,
    std::uintptr_t tvec_ptr, int tvec_dt, const std::vector<double>& tvec_sh,
    std::uintptr_t k_ptr, int k_dt, const std::vector<double>& k_sh,
    double xi,
    std::uintptr_t dist_ptr, int dist_dt, const std::vector<double>& dist_sh, bool has_dist,
    bool return_jacobian) {
    if (!std::isfinite(xi)) {
        throw std::invalid_argument("xi must be finite");
    }
    const auto pv = WasmInputView::from_wasm_heap(pts_ptr, pts_dt, pts_sh);
    std::size_t n = 0;
    if (pv.shape.size() == 1 && pv.n == 3) {
        n = 1;
    } else if (pv.shape.size() == 2 && pv.shape[1] == 3) {
        n = pv.shape[0];
    } else {
        throw std::invalid_argument("points_3d must have shape (N, 3) or (3,)");
    }

    const auto rv = WasmInputView::from_wasm_heap(rvec_ptr, rvec_dt, rvec_sh);
    const auto r_vals = copy_cast_real<double>(rv.ptr, rv.n, rv.dtype);
    double R[9]{}, rvec[3]{};
    if (rv.shape.size() == 2 && rv.shape[0] == 3 && rv.shape[1] == 3) {
        std::copy_n(r_vals.data(), 9, R);
        slimcv::lie::so3_log(R, rvec);
    } else if (rv.n == 3 && rv.shape.size() <= 2) {
        std::copy_n(r_vals.data(), 3, rvec);
        slimcv::lie::so3_exp(rvec, R);
    } else {
        throw std::invalid_argument("rvec must have 3 elements or shape (3, 3)");
    }

    const auto tv = WasmInputView::from_wasm_heap(tvec_ptr, tvec_dt, tvec_sh);
    if (tv.n != 3 || tv.shape.size() > 2) {
        throw std::invalid_argument("tvec must have 3 elements");
    }
    const auto t_vals = copy_cast_real<double>(tv.ptr, tv.n, tv.dtype);

    const auto kv = WasmInputView::from_wasm_heap(k_ptr, k_dt, k_sh);
    require_3x3(kv, "K");
    const auto k_vals = copy_cast_real<double>(kv.ptr, kv.n, kv.dtype);
    const auto pts_vals = copy_cast_real<double>(pv.ptr, pv.n, pv.dtype);
    const auto dist = parse_optional_dist(dist_ptr, dist_dt, dist_sh, has_dist);

    WasmArray proj = WasmArray::create<double>({n, std::size_t{2}});
    std::vector<WasmArray> out;
    if (!return_jacobian) {
        if (!slimcv::calib3d::project_points_omni(
                pts_vals.data(), n, R, t_vals.data(), k_vals.data(), xi, dist,
                proj.mut_ptr<double>())) {
            throw std::runtime_error("project_points_omni failed");
        }
        out.push_back(std::move(proj));
        return out;
    }

    const std::size_t j_cols = 11 + dist.size();
    WasmArray jac = WasmArray::create<double>({2 * n, j_cols});
    if (!slimcv::calib3d::project_points_omni(
            pts_vals.data(), n, R, t_vals.data(), k_vals.data(), xi, dist,
            proj.mut_ptr<double>(), jac.mut_ptr<double>(), rvec)) {
        throw std::runtime_error("project_points_omni failed");
    }
    out.push_back(std::move(proj));
    out.push_back(std::move(jac));
    return out;
}

WasmArray calib3d_undistort_points_omni(
    std::uintptr_t pts_ptr, int pts_dt, const std::vector<double>& pts_sh,
    std::uintptr_t k_ptr, int k_dt, const std::vector<double>& k_sh,
    double xi,
    std::uintptr_t dist_ptr, int dist_dt, const std::vector<double>& dist_sh, bool has_dist,
    int max_iters, double tol) {
    if (!std::isfinite(xi)) {
        throw std::invalid_argument("xi must be finite");
    }
    if (max_iters <= 0) {
        throw std::invalid_argument("max_iters must be positive");
    }
    if (!std::isfinite(tol) || tol <= 0.0) {
        throw std::invalid_argument("tol must be positive and finite");
    }
    const auto pv = WasmInputView::from_wasm_heap(pts_ptr, pts_dt, pts_sh);
    std::size_t n = 0;
    if (pv.shape.size() == 1 && pv.n == 2) {
        n = 1;
    } else if (pv.shape.size() == 2 && pv.shape[1] == 2) {
        n = pv.shape[0];
    } else {
        throw std::invalid_argument("points_2d must have shape (N, 2) or (2,)");
    }
    const auto kv = WasmInputView::from_wasm_heap(k_ptr, k_dt, k_sh);
    require_3x3(kv, "K");

    const auto pts_vals = copy_cast_real<double>(pv.ptr, pv.n, pv.dtype);
    const auto k_vals = copy_cast_real<double>(kv.ptr, kv.n, kv.dtype);
    const auto dist = parse_optional_dist(dist_ptr, dist_dt, dist_sh, has_dist);

    WasmArray out = WasmArray::create<double>({n, std::size_t{2}});
    if (!slimcv::calib3d::undistort_points_omni(
            pts_vals.data(), n, k_vals.data(), xi, dist, out.mut_ptr<double>(), max_iters, tol)) {
        throw std::runtime_error("undistort_points_omni failed");
    }
    return out;
}

CalibrateOmniWasmResult calib3d_calibrate_camera_omni(
    std::uintptr_t obj_ptr, int obj_dt, const std::vector<double>& obj_sh,
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    std::uintptr_t cnt_ptr, int cnt_dt, const std::vector<double>& cnt_sh,
    int img_w, int img_h,
    std::uintptr_t init_k_ptr, int init_k_dt, const std::vector<double>& init_k_sh, bool has_init_k,
    double init_xi, int max_iters) {
    if (img_w <= 0 || img_h <= 0) {
        throw std::invalid_argument("image_size width and height must be positive");
    }
    if (!std::isfinite(init_xi) || init_xi < 0.0) {
        throw std::invalid_argument("init_xi must be non-negative and finite");
    }
    if (max_iters < 1) {
        throw std::invalid_argument("max_iters must be at least 1");
    }

    const auto ov = WasmInputView::from_wasm_heap(obj_ptr, obj_dt, obj_sh);
    const auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    const auto cv = WasmInputView::from_wasm_heap(cnt_ptr, cnt_dt, cnt_sh);
    if (ov.shape.size() != 2 || ov.shape[1] != 3 || iv.shape.size() != 2 || iv.shape[1] != 2 ||
        ov.shape[0] != iv.shape[0]) {
        throw std::invalid_argument("object_points and image_points shapes must match (N, 3) and (N, 2)");
    }

    const auto obj_vals = copy_cast_real<double>(ov.ptr, ov.n, ov.dtype);
    const auto img_vals = copy_cast_real<double>(iv.ptr, iv.n, iv.dtype);
    const auto cnt_vals = copy_cast_real<double>(cv.ptr, cv.n, cv.dtype);
    const std::size_t n_views = cv.n;
    if (n_views < 2) {
        throw std::invalid_argument("At least 2 views are required for omni calibration");
    }

    std::vector<const double*> obj_ptrs(n_views), img_ptrs(n_views);
    std::vector<std::size_t> counts(n_views);
    std::size_t offset = 0;
    for (std::size_t v = 0; v < n_views; ++v) {
        const auto c = static_cast<std::size_t>(std::llround(cnt_vals[v]));
        if (c < 4 || offset + c > ov.shape[0]) {
            throw std::invalid_argument("Invalid per-view point count");
        }
        obj_ptrs[v] = obj_vals.data() + offset * 3;
        img_ptrs[v] = img_vals.data() + offset * 2;
        counts[v] = c;
        offset += c;
    }

    slimcv::calib3d::CalibrateOmniOptions opts;
    opts.image_width = static_cast<std::size_t>(img_w);
    opts.image_height = static_cast<std::size_t>(img_h);
    opts.init_xi = init_xi;
    opts.max_iters = static_cast<std::size_t>(max_iters);

    std::vector<double> init_k_vec;
    if (has_init_k && init_k_ptr != 0 && !init_k_sh.empty()) {
        const auto kv = WasmInputView::from_wasm_heap(init_k_ptr, init_k_dt, init_k_sh);
        require_3x3(kv, "init_K");
        init_k_vec = copy_cast_real<double>(kv.ptr, kv.n, kv.dtype);
        opts.init_K = init_k_vec.data();
    }

    const auto res = slimcv::calib3d::calibrate_camera_omni(obj_ptrs, img_ptrs, counts, opts);

    CalibrateOmniWasmResult out;
    out.K = WasmArray::create<double>({std::size_t{3}, std::size_t{3}});
    std::copy_n(res.K.data(), 9, out.K.mut_ptr<double>());
    out.xi = res.xi;
    out.dist_coeffs = WasmArray::from_vector(res.dist_coeffs, {res.dist_coeffs.size()});
    out.rvecs = WasmArray::create<double>({n_views, std::size_t{3}});
    out.tvecs = WasmArray::create<double>({n_views, std::size_t{3}});
    for (std::size_t v = 0; v < n_views; ++v) {
        std::copy_n(res.rvecs[v].data(), 3, out.rvecs.mut_ptr<double>() + 3 * v);
        std::copy_n(res.tvecs[v].data(), 3, out.tvecs.mut_ptr<double>() + 3 * v);
    }
    out.rmse = res.rmse;
    out.converged = res.converged;
    return out;
}

HandEyeWasmResult calib3d_calibrate_hand_eye(
    std::uintptr_t rg_ptr, int rg_dt, const std::vector<double>& rg_sh,
    std::uintptr_t tg_ptr, int tg_dt, const std::vector<double>& tg_sh,
    std::uintptr_t rc_ptr, int rc_dt, const std::vector<double>& rc_sh,
    std::uintptr_t tc_ptr, int tc_dt, const std::vector<double>& tc_sh,
    const std::string& method_str) {
    const auto method = slimcv::calib3d::parse_hand_eye_method(method_str);
    const auto rgv = WasmInputView::from_wasm_heap(rg_ptr, rg_dt, rg_sh);
    const auto tgv = WasmInputView::from_wasm_heap(tg_ptr, tg_dt, tg_sh);
    const auto rcv = WasmInputView::from_wasm_heap(rc_ptr, rc_dt, rc_sh);
    const auto tcv = WasmInputView::from_wasm_heap(tc_ptr, tc_dt, tc_sh);

    if (rgv.shape.size() != 3 || rgv.shape[1] != 3 || rgv.shape[2] != 3 ||
        rcv.shape.size() != 3 || rcv.shape[1] != 3 || rcv.shape[2] != 3 ||
        rgv.shape[0] != rcv.shape[0] || rgv.shape[0] < 3) {
        throw std::invalid_argument("R_gripper2base and R_target2cam must have matching shape (N, 3, 3) with N >= 3");
    }
    const std::size_t n = rgv.shape[0];
    auto valid_t = [n](const WasmInputView& v) {
        return v.shape.size() >= 2 && v.shape[0] == n && v.shape[1] == 3 &&
               (v.shape.size() == 2 || (v.shape.size() == 3 && v.shape[2] == 1));
    };
    if (!valid_t(tgv) || !valid_t(tcv)) {
        throw std::invalid_argument("t_gripper2base and t_target2cam must have shape (N, 3) or (N, 3, 1)");
    }

    const auto rg = copy_cast_real<double>(rgv.ptr, rgv.n, rgv.dtype);
    const auto tg = copy_cast_real<double>(tgv.ptr, tgv.n, tgv.dtype);
    const auto rc = copy_cast_real<double>(rcv.ptr, rcv.n, rcv.dtype);
    const auto tc = copy_cast_real<double>(tcv.ptr, tcv.n, tcv.dtype);

    const auto res = slimcv::calib3d::calibrate_hand_eye(
        n, rg.data(), tg.data(), rc.data(), tc.data(), method);
    if (!res.success) {
        throw std::runtime_error("calibrate_hand_eye failed");
    }

    HandEyeWasmResult out;
    out.R = WasmArray::create<double>({std::size_t{3}, std::size_t{3}});
    out.t = WasmArray::create<double>({std::size_t{3}});
    std::copy_n(res.R.data(), 9, out.R.mut_ptr<double>());
    std::copy_n(res.t.data(), 3, out.t.mut_ptr<double>());
    return out;
}

CharucoCornersWasmResult calib3d_detect_charuco_corners(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    std::uintptr_t mc_ptr, int mc_dt, const std::vector<double>& mc_sh,
    std::uintptr_t mid_ptr, int mid_dt, const std::vector<double>& mid_sh,
    int squares_x, int squares_y, double square_length, double marker_length, int subpix_win) {
    const auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    if (iv.shape.size() != 2 && iv.shape.size() != 3) {
        throw std::invalid_argument("image must have shape (H, W) or (H, W, C)");
    }
    const std::size_t h = iv.shape[0];
    const std::size_t w = iv.shape[1];
    const std::size_t ch = (iv.shape.size() == 3) ? iv.shape[2] : 1;
    if (h == 0 || w == 0 || (ch != 1 && ch != 3 && ch != 4)) {
        throw std::invalid_argument("image must be non-empty with 1, 3, or 4 channels");
    }
    const auto img_vals = copy_cast_real<double>(iv.ptr, iv.n, iv.dtype);
    std::vector<double> gray(h * w);
    if (ch == 1) {
        std::copy_n(img_vals.data(), h * w, gray.data());
    } else {
        for (std::size_t i = 0; i < h * w; ++i) {
            const double* px = img_vals.data() + i * ch;
            gray[i] = 0.2125 * px[0] + 0.7154 * px[1] + 0.0721 * px[2];
        }
    }

    const auto mcv = WasmInputView::from_wasm_heap(mc_ptr, mc_dt, mc_sh);
    const auto midv = WasmInputView::from_wasm_heap(mid_ptr, mid_dt, mid_sh);
    std::size_t n_markers = 0;
    if (mcv.shape.size() == 3 && mcv.shape[1] == 4 && mcv.shape[2] == 2) {
        n_markers = mcv.shape[0];
    } else if (mcv.shape.size() == 4 && mcv.shape[1] == 1 && mcv.shape[2] == 4 && mcv.shape[3] == 2) {
        n_markers = mcv.shape[0];
    } else if (mcv.n == 0) {
        n_markers = 0;
    } else {
        throw std::invalid_argument("marker_corners must have shape (M, 4, 2)");
    }
    if (midv.n != n_markers) {
        throw std::invalid_argument("marker_ids length must match marker_corners count");
    }

    const auto mc_vals = copy_cast_real<double>(mcv.ptr, mcv.n, mcv.dtype);
    const auto mid_vals = copy_cast_real<double>(midv.ptr, midv.n, midv.dtype);
    std::vector<int> mids(n_markers);
    for (std::size_t i = 0; i < n_markers; ++i) {
        mids[i] = static_cast<int>(std::llround(mid_vals[i]));
    }

    const auto res = slimcv::calib3d::detect_charuco_corners(
        gray.data(), h, w, n_markers,
        mc_vals.empty() ? nullptr : mc_vals.data(),
        mids.empty() ? nullptr : mids.data(),
        squares_x, squares_y, square_length, marker_length, subpix_win);

    const std::size_t k = res.ids.size();
    CharucoCornersWasmResult out;
    out.corners = WasmArray::from_vector(res.corners, {k, std::size_t{2}});
    out.ids = WasmArray::create<std::int32_t>({k});
    if (k > 0) {
        auto* idp = out.ids.mut_ptr<std::int32_t>();
        for (std::size_t i = 0; i < k; ++i) idp[i] = static_cast<std::int32_t>(res.ids[i]);
    }
    return out;
}

CharucoPoseWasmResult calib3d_estimate_pose_charuco_board(
    std::uintptr_t cc_ptr, int cc_dt, const std::vector<double>& cc_sh,
    std::uintptr_t cid_ptr, int cid_dt, const std::vector<double>& cid_sh,
    int squares_x, int squares_y, double square_length, double marker_length,
    std::uintptr_t k_ptr, int k_dt, const std::vector<double>& k_sh,
    std::uintptr_t dist_ptr, int dist_dt, const std::vector<double>& dist_sh, bool has_dist) {
    const auto ccv = WasmInputView::from_wasm_heap(cc_ptr, cc_dt, cc_sh);
    const auto cidv = WasmInputView::from_wasm_heap(cid_ptr, cid_dt, cid_sh);
    const auto kv = WasmInputView::from_wasm_heap(k_ptr, k_dt, k_sh);
    require_3x3(kv, "K");

    std::size_t n_corners = 0;
    if (ccv.shape.size() == 2 && ccv.shape[1] == 2) {
        n_corners = ccv.shape[0];
    } else if (ccv.shape.size() == 3 && ccv.shape[1] == 1 && ccv.shape[2] == 2) {
        n_corners = ccv.shape[0];
    } else if (ccv.n == 0) {
        n_corners = 0;
    } else {
        throw std::invalid_argument("charuco_corners must have shape (N, 2)");
    }
    if (cidv.n != n_corners) {
        throw std::invalid_argument("charuco_ids length must match charuco_corners count");
    }

    const auto cc_vals = copy_cast_real<double>(ccv.ptr, ccv.n, ccv.dtype);
    const auto cid_vals = copy_cast_real<double>(cidv.ptr, cidv.n, cidv.dtype);
    std::vector<int> cids(n_corners);
    for (std::size_t i = 0; i < n_corners; ++i) {
        cids[i] = static_cast<int>(std::llround(cid_vals[i]));
    }
    const auto k_vals = copy_cast_real<double>(kv.ptr, kv.n, kv.dtype);
    const auto dist = parse_optional_dist(dist_ptr, dist_dt, dist_sh, has_dist);

    const auto res = slimcv::calib3d::estimate_pose_charuco_board(
        n_corners,
        cc_vals.empty() ? nullptr : cc_vals.data(),
        cids.empty() ? nullptr : cids.data(),
        squares_x, squares_y, square_length, marker_length,
        k_vals.data(), dist);

    CharucoPoseWasmResult out;
    out.success = res.success;
    out.rvec = WasmArray::create<double>({std::size_t{3}});
    out.tvec = WasmArray::create<double>({std::size_t{3}});
    std::copy_n(res.rvec.data(), 3, out.rvec.mut_ptr<double>());
    std::copy_n(res.tvec.data(), 3, out.tvec.mut_ptr<double>());
    out.inliers = WasmArray(WasmDType::Bool, {n_corners});
    auto* mptr = out.inliers.mut_ptr<std::uint8_t>();
    for (std::size_t i = 0; i < n_corners; ++i) {
        mptr[i] = res.inliers[i] ? 1 : 0;
    }
    return out;
}

}  // namespace
}  // namespace slimcv::wasm::calib3d_slam_ext

EMSCRIPTEN_BINDINGS(slimcv_calib3d_slam_ext) {
    using namespace emscripten;
    using namespace slimcv::wasm::calib3d_slam_ext;

    value_object<PoseGraphWasmResult>("calib3d_PoseGraphResult")
        .field("poses", &PoseGraphWasmResult::poses)
        .field("scales", &PoseGraphWasmResult::scales)
        .field("initial_cost", &PoseGraphWasmResult::initial_cost)
        .field("final_cost", &PoseGraphWasmResult::final_cost)
        .field("iterations", &PoseGraphWasmResult::iterations)
        .field("converged", &PoseGraphWasmResult::converged);

    value_object<CalibrateOmniWasmResult>("calib3d_CalibrateOmniResult")
        .field("K", &CalibrateOmniWasmResult::K)
        .field("xi", &CalibrateOmniWasmResult::xi)
        .field("dist_coeffs", &CalibrateOmniWasmResult::dist_coeffs)
        .field("rvecs", &CalibrateOmniWasmResult::rvecs)
        .field("tvecs", &CalibrateOmniWasmResult::tvecs)
        .field("rmse", &CalibrateOmniWasmResult::rmse)
        .field("converged", &CalibrateOmniWasmResult::converged);

    value_object<HandEyeWasmResult>("calib3d_HandEyeResult")
        .field("R", &HandEyeWasmResult::R)
        .field("t", &HandEyeWasmResult::t);

    value_object<CharucoCornersWasmResult>("calib3d_CharucoCornersResult")
        .field("corners", &CharucoCornersWasmResult::corners)
        .field("ids", &CharucoCornersWasmResult::ids);

    value_object<CharucoPoseWasmResult>("calib3d_CharucoPoseResult")
        .field("success", &CharucoPoseWasmResult::success)
        .field("rvec", &CharucoPoseWasmResult::rvec)
        .field("tvec", &CharucoPoseWasmResult::tvec)
        .field("inliers", &CharucoPoseWasmResult::inliers);

    function("calib3d_optimize_pose_graph", &calib3d_optimize_pose_graph);
    function("calib3d_project_points_omni", &calib3d_project_points_omni);
    function("calib3d_undistort_points_omni", &calib3d_undistort_points_omni);
    function("calib3d_calibrate_camera_omni", &calib3d_calibrate_camera_omni);
    function("calib3d_calibrate_hand_eye", &calib3d_calibrate_hand_eye);
    function("calib3d_detect_charuco_corners", &calib3d_detect_charuco_corners);
    function("calib3d_estimate_pose_charuco_board", &calib3d_estimate_pose_charuco_board);
}
