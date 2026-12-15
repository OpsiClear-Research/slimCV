#include "wasm_ndarray.hpp"
#include "slimcv/calib3d_sfm_vio.hpp"
#include "slimcv/lie.hpp"

#include <emscripten/bind.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace slimcv::wasm::calib3d_sfm_ext {
namespace {

void require_shape_2d(const WasmInputView& v, std::size_t rows, std::size_t cols, const char* name) {
    if (v.shape.size() != 2 || v.shape[0] != rows || v.shape[1] != cols || v.n != rows * cols) {
        throw std::invalid_argument(
            std::string(name) + " must have shape (" +
            std::to_string(rows) + ", " + std::to_string(cols) + ")");
    }
}

void parse_proj_3x3(const WasmInputView& v, double out[9], const char* name) {
    if (v.shape.size() != 2 || v.shape[0] != 3 || (v.shape[1] != 3 && v.shape[1] != 4)) {
        throw std::invalid_argument(std::string(name) + " must have shape (3, 3) or (3, 4)");
    }
    const auto vals = copy_cast_real<double>(v.ptr, v.n, v.dtype);
    const std::size_t cols = v.shape[1];
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            out[3 * r + c] = vals[r * cols + c];
        }
    }
}

void parse_vec3(const WasmInputView& v, double out[3], const char* name) {
    if (v.n != 3 || v.shape.size() > 2) {
        throw std::invalid_argument(std::string(name) + " must have 3 elements");
    }
    const auto vals = copy_cast_real<double>(v.ptr, v.n, v.dtype);
    std::copy_n(vals.data(), 3, out);
}

std::vector<double> parse_optional_dist(
    std::uintptr_t ptr, int dt, const std::vector<double>& sh, bool has_dist, std::size_t max_len) {
    if (!has_dist || ptr == 0 || sh.empty()) return {};
    const auto v = WasmInputView::from_wasm_heap(ptr, dt, sh);
    if (v.shape.size() > 2) {
        throw std::invalid_argument("dist_coeffs must be 1D");
    }
    if (v.n > max_len) {
        throw std::invalid_argument("dist_coeffs exceeds maximum supported length");
    }
    return copy_cast_real<double>(v.ptr, v.n, v.dtype);
}

std::vector<double> image_view_to_gray_f64(
    const WasmInputView& iv,
    std::size_t& h,
    std::size_t& w,
    const char* name) {
    if (iv.shape.size() != 2 && iv.shape.size() != 3) {
        throw std::invalid_argument(std::string(name) + " must have shape (H, W) or (H, W, C)");
    }
    h = iv.shape[0];
    w = iv.shape[1];
    const std::size_t ch = (iv.shape.size() == 3) ? iv.shape[2] : 1;
    if (h == 0 || w == 0 || (ch != 1 && ch != 3 && ch != 4)) {
        throw std::invalid_argument(std::string(name) + " has invalid dimensions or channel count");
    }
    const auto vals = copy_cast_real<double>(iv.ptr, iv.n, iv.dtype);
    const bool is_int = (iv.dtype != WasmDType::Float32 && iv.dtype != WasmDType::Float64);
    double max_v = 0.0;
    for (double x : vals) {
        if (std::isfinite(x) && x > max_v) max_v = x;
    }
    const double scale = (is_int || max_v > 1.5) ? (1.0 / 255.0) : 1.0;

    const std::size_t total = h * w;
    std::vector<double> out(total);
    if (ch == 1) {
        for (std::size_t i = 0; i < total; ++i) out[i] = vals[i] * scale;
    } else {
        for (std::size_t i = 0; i < total; ++i) {
            out[i] = (0.299 * vals[i * ch + 0] +
                      0.587 * vals[i * ch + 1] +
                      0.114 * vals[i * ch + 2]) * scale;
        }
    }
    return out;
}

struct CalibrateFisheyeWasmResult {
    double rms = 0.0;
    WasmArray camera_matrix;
    WasmArray dist_coeffs;
    WasmArray rvecs;
    WasmArray tvecs;
    bool converged = false;
};

struct CalibrateStereoWasmResult {
    double rms = 0.0;
    WasmArray K1;
    WasmArray D1;
    WasmArray K2;
    WasmArray D2;
    WasmArray R;
    WasmArray T;
    WasmArray E;
    WasmArray F;
    bool converged = false;
};

struct ImuStateWasmResult {
    WasmArray R;
    WasmArray p;
    WasmArray v;
};

struct ImuJacobiansWasmResult {
    WasmArray dR_dbg;
    WasmArray dv_dba;
    WasmArray dv_dbg;
    WasmArray dp_dba;
    WasmArray dp_dbg;
};

struct SfmWasmResult {
    WasmArray poses;
    WasmArray points3d;
    WasmArray camera_indices;
    WasmArray point_indices;
    WasmArray registered_views;
    double reproj_rmse = 0.0;
};

struct DirectAlignWasmResult {
    WasmArray T_01;
    double rmse = 0.0;
    int valid_pixels = 0;
};

WasmArray calib3d_project_points_fisheye(
    std::uintptr_t pts_ptr, int pts_dt, const std::vector<double>& pts_sh,
    std::uintptr_t rvec_ptr, int rvec_dt, const std::vector<double>& rvec_sh,
    std::uintptr_t tvec_ptr, int tvec_dt, const std::vector<double>& tvec_sh,
    std::uintptr_t k_ptr, int k_dt, const std::vector<double>& k_sh,
    std::uintptr_t d_ptr, int d_dt, const std::vector<double>& d_sh, bool has_d) {
    const auto pv = WasmInputView::from_wasm_heap(pts_ptr, pts_dt, pts_sh);
    std::size_t n = 0;
    if (pv.shape.size() == 1 && pv.n == 3) {
        n = 1;
    } else if (pv.shape.size() == 2 && pv.shape[1] == 3) {
        n = pv.shape[0];
    } else {
        throw std::invalid_argument("object_points must have shape (N, 3) or (3,)");
    }

    const auto rv = WasmInputView::from_wasm_heap(rvec_ptr, rvec_dt, rvec_sh);
    const auto r_vals = copy_cast_real<double>(rv.ptr, rv.n, rv.dtype);
    double R[9]{};
    if (rv.shape.size() == 2 && rv.shape[0] == 3 && rv.shape[1] == 3) {
        std::copy_n(r_vals.data(), 9, R);
    } else if (rv.n == 3 && rv.shape.size() <= 2) {
        slimcv::lie::so3_exp(r_vals.data(), R);
    } else {
        throw std::invalid_argument("rvec must have 3 elements or shape (3, 3)");
    }

    const auto tv = WasmInputView::from_wasm_heap(tvec_ptr, tvec_dt, tvec_sh);
    double t[3]{};
    parse_vec3(tv, t, "tvec");

    const auto kv = WasmInputView::from_wasm_heap(k_ptr, k_dt, k_sh);
    require_shape_2d(kv, 3, 3, "K");
    const auto k_vals = copy_cast_real<double>(kv.ptr, kv.n, kv.dtype);
    const auto pts_vals = copy_cast_real<double>(pv.ptr, pv.n, pv.dtype);
    const auto d_vals = parse_optional_dist(d_ptr, d_dt, d_sh, has_d, 4);

    WasmArray out = WasmArray::create<double>({n, std::size_t{2}});
    if (!slimcv::calib3d::project_points_fisheye_R(
            pts_vals.data(), n, R, t, k_vals.data(), d_vals, out.mut_ptr<double>())) {
        throw std::runtime_error("project_points_fisheye failed");
    }
    return out;
}

WasmArray calib3d_undistort_points_fisheye(
    std::uintptr_t pts_ptr, int pts_dt, const std::vector<double>& pts_sh,
    std::uintptr_t k_ptr, int k_dt, const std::vector<double>& k_sh,
    std::uintptr_t d_ptr, int d_dt, const std::vector<double>& d_sh, bool has_d,
    std::uintptr_t r_ptr, int r_dt, const std::vector<double>& r_sh, bool has_r,
    std::uintptr_t p_ptr, int p_dt, const std::vector<double>& p_sh, bool has_p,
    int max_iters) {
    if (max_iters <= 0) {
        throw std::invalid_argument("max_iters must be positive");
    }
    const auto pv = WasmInputView::from_wasm_heap(pts_ptr, pts_dt, pts_sh);
    if (pv.shape.size() != 2 || pv.shape[1] != 2) {
        throw std::invalid_argument("distorted must have shape (N, 2)");
    }
    const std::size_t n = pv.shape[0];
    const auto kv = WasmInputView::from_wasm_heap(k_ptr, k_dt, k_sh);
    require_shape_2d(kv, 3, 3, "K");

    const auto pts_vals = copy_cast_real<double>(pv.ptr, pv.n, pv.dtype);
    const auto k_vals = copy_cast_real<double>(kv.ptr, kv.n, kv.dtype);
    const auto d_vals = parse_optional_dist(d_ptr, d_dt, d_sh, has_d, 4);

    double R_buf[9]{}, P_buf[9]{};
    const double* R_ptr = nullptr;
    const double* P_ptr = nullptr;
    if (has_r && r_ptr != 0 && !r_sh.empty()) {
        const auto rv = WasmInputView::from_wasm_heap(r_ptr, r_dt, r_sh);
        require_shape_2d(rv, 3, 3, "R");
        const auto r_vals = copy_cast_real<double>(rv.ptr, rv.n, rv.dtype);
        std::copy_n(r_vals.data(), 9, R_buf);
        R_ptr = R_buf;
    }
    if (has_p && p_ptr != 0 && !p_sh.empty()) {
        const auto pnv = WasmInputView::from_wasm_heap(p_ptr, p_dt, p_sh);
        parse_proj_3x3(pnv, P_buf, "P");
        P_ptr = P_buf;
    }

    WasmArray out = WasmArray::create<double>({n, std::size_t{2}});
    if (!slimcv::calib3d::undistort_points_fisheye(
            pts_vals.data(), n, k_vals.data(), d_vals, out.mut_ptr<double>(),
            R_ptr, P_ptr, max_iters, 1e-12)) {
        throw std::runtime_error("undistort_points_fisheye failed");
    }
    return out;
}

CalibrateFisheyeWasmResult calib3d_calibrate_camera_fisheye(
    std::uintptr_t obj_ptr, int obj_dt, const std::vector<double>& obj_sh,
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    std::uintptr_t cnt_ptr, int cnt_dt, const std::vector<double>& cnt_sh,
    int img_w, int img_h,
    std::uintptr_t d_ptr, int d_dt, const std::vector<double>& d_sh, bool has_d,
    int flags) {
    if (img_w <= 0 || img_h <= 0) {
        throw std::invalid_argument("image_size width and height must be positive");
    }
    const auto ov = WasmInputView::from_wasm_heap(obj_ptr, obj_dt, obj_sh);
    const auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    const auto cv = WasmInputView::from_wasm_heap(cnt_ptr, cnt_dt, cnt_sh);
    if (ov.shape.size() != 2 || ov.shape[1] != 3 ||
        iv.shape.size() != 2 || iv.shape[1] != 2 ||
        ov.shape[0] != iv.shape[0]) {
        throw std::invalid_argument("object_points and image_points shapes must match (N, 3) and (N, 2)");
    }

    const auto obj_vals = copy_cast_real<double>(ov.ptr, ov.n, ov.dtype);
    const auto img_vals = copy_cast_real<double>(iv.ptr, iv.n, iv.dtype);
    const auto cnt_vals = copy_cast_real<double>(cv.ptr, cv.n, cv.dtype);
    const auto d_init = parse_optional_dist(d_ptr, d_dt, d_sh, has_d, 4);

    const std::size_t n_views = cv.n;
    if (n_views < 2) {
        throw std::invalid_argument("At least 2 views are required");
    }
    std::vector<const double*> obj_ptrs(n_views), img_ptrs(n_views);
    std::vector<std::size_t> counts(n_views);
    std::size_t off = 0;
    for (std::size_t v = 0; v < n_views; ++v) {
        const auto c = static_cast<std::size_t>(std::llround(cnt_vals[v]));
        if (c < 4 || off + c > ov.shape[0]) {
            throw std::invalid_argument("Invalid per-view point count");
        }
        obj_ptrs[v] = obj_vals.data() + off * 3;
        img_ptrs[v] = img_vals.data() + off * 2;
        counts[v] = c;
        off += c;
    }

    const auto res = slimcv::calib3d::calibrate_camera_fisheye(
        obj_ptrs, img_ptrs, counts,
        static_cast<std::size_t>(img_w), static_cast<std::size_t>(img_h),
        d_init, flags);

    CalibrateFisheyeWasmResult out;
    out.rms = res.rms;
    out.camera_matrix = WasmArray::create<double>({std::size_t{3}, std::size_t{3}});
    std::copy_n(res.camera_matrix.data(), 9, out.camera_matrix.mut_ptr<double>());
    out.dist_coeffs = WasmArray::from_vector(res.dist_coeffs, {res.dist_coeffs.size()});
    out.rvecs = WasmArray::create<double>({n_views, std::size_t{3}});
    out.tvecs = WasmArray::create<double>({n_views, std::size_t{3}});
    for (std::size_t v = 0; v < n_views; ++v) {
        std::copy_n(res.rvecs[v].data(), 3, out.rvecs.mut_ptr<double>() + 3 * v);
        std::copy_n(res.tvecs[v].data(), 3, out.tvecs.mut_ptr<double>() + 3 * v);
    }
    out.converged = res.converged;
    return out;
}

CalibrateStereoWasmResult calib3d_calibrate_stereo(
    std::uintptr_t obj_ptr, int obj_dt, const std::vector<double>& obj_sh,
    std::uintptr_t i1_ptr, int i1_dt, const std::vector<double>& i1_sh,
    std::uintptr_t i2_ptr, int i2_dt, const std::vector<double>& i2_sh,
    std::uintptr_t cnt_ptr, int cnt_dt, const std::vector<double>& cnt_sh,
    std::uintptr_t k1_ptr, int k1_dt, const std::vector<double>& k1_sh,
    std::uintptr_t d1_ptr, int d1_dt, const std::vector<double>& d1_sh, bool has_d1,
    std::uintptr_t k2_ptr, int k2_dt, const std::vector<double>& k2_sh,
    std::uintptr_t d2_ptr, int d2_dt, const std::vector<double>& d2_sh, bool has_d2,
    int img_w, int img_h, bool fix_intrinsics) {
    if (img_w <= 0 || img_h <= 0) {
        throw std::invalid_argument("image_size width and height must be positive");
    }
    const auto ov = WasmInputView::from_wasm_heap(obj_ptr, obj_dt, obj_sh);
    const auto i1v = WasmInputView::from_wasm_heap(i1_ptr, i1_dt, i1_sh);
    const auto i2v = WasmInputView::from_wasm_heap(i2_ptr, i2_dt, i2_sh);
    const auto cv = WasmInputView::from_wasm_heap(cnt_ptr, cnt_dt, cnt_sh);
    const auto k1v = WasmInputView::from_wasm_heap(k1_ptr, k1_dt, k1_sh);
    const auto k2v = WasmInputView::from_wasm_heap(k2_ptr, k2_dt, k2_sh);
    require_shape_2d(k1v, 3, 3, "K1");
    require_shape_2d(k2v, 3, 3, "K2");
    if (ov.shape.size() != 2 || ov.shape[1] != 3 ||
        i1v.shape.size() != 2 || i1v.shape[1] != 2 ||
        i2v.shape.size() != 2 || i2v.shape[1] != 2 ||
        ov.shape[0] != i1v.shape[0] || ov.shape[0] != i2v.shape[0]) {
        throw std::invalid_argument("point array shapes must match (N, 3) and (N, 2)");
    }

    const auto obj_vals = copy_cast_real<double>(ov.ptr, ov.n, ov.dtype);
    const auto i1_vals = copy_cast_real<double>(i1v.ptr, i1v.n, i1v.dtype);
    const auto i2_vals = copy_cast_real<double>(i2v.ptr, i2v.n, i2v.dtype);
    const auto cnt_vals = copy_cast_real<double>(cv.ptr, cv.n, cv.dtype);
    const auto k1_vals = copy_cast_real<double>(k1v.ptr, k1v.n, k1v.dtype);
    const auto k2_vals = copy_cast_real<double>(k2v.ptr, k2v.n, k2v.dtype);
    const auto d1_vals = parse_optional_dist(d1_ptr, d1_dt, d1_sh, has_d1, 8);
    const auto d2_vals = parse_optional_dist(d2_ptr, d2_dt, d2_sh, has_d2, 8);

    const std::size_t n_views = cv.n;
    if (n_views < 1) {
        throw std::invalid_argument("At least 1 view is required");
    }
    std::vector<const double*> obj_ptrs(n_views), i1_ptrs(n_views), i2_ptrs(n_views);
    std::vector<std::size_t> counts(n_views);
    std::size_t off = 0;
    for (std::size_t v = 0; v < n_views; ++v) {
        const auto c = static_cast<std::size_t>(std::llround(cnt_vals[v]));
        if (c < 4 || off + c > ov.shape[0]) {
            throw std::invalid_argument("Invalid per-view point count");
        }
        obj_ptrs[v] = obj_vals.data() + off * 3;
        i1_ptrs[v] = i1_vals.data() + off * 2;
        i2_ptrs[v] = i2_vals.data() + off * 2;
        counts[v] = c;
        off += c;
    }

    const auto res = slimcv::calib3d::calibrate_stereo(
        obj_ptrs, i1_ptrs, i2_ptrs, counts,
        k1_vals.data(), d1_vals, k2_vals.data(), d2_vals,
        static_cast<std::size_t>(img_w), static_cast<std::size_t>(img_h),
        fix_intrinsics);

    CalibrateStereoWasmResult out;
    out.rms = res.rms;
    out.K1 = WasmArray::create<double>({std::size_t{3}, std::size_t{3}});
    out.K2 = WasmArray::create<double>({std::size_t{3}, std::size_t{3}});
    out.R = WasmArray::create<double>({std::size_t{3}, std::size_t{3}});
    out.T = WasmArray::create<double>({std::size_t{3}});
    out.E = WasmArray::create<double>({std::size_t{3}, std::size_t{3}});
    out.F = WasmArray::create<double>({std::size_t{3}, std::size_t{3}});
    std::copy_n(res.K1.data(), 9, out.K1.mut_ptr<double>());
    std::copy_n(res.K2.data(), 9, out.K2.mut_ptr<double>());
    out.D1 = WasmArray::from_vector(res.D1, {res.D1.size()});
    out.D2 = WasmArray::from_vector(res.D2, {res.D2.size()});
    std::copy_n(res.R.data(), 9, out.R.mut_ptr<double>());
    std::copy_n(res.T.data(), 3, out.T.mut_ptr<double>());
    std::copy_n(res.E.data(), 9, out.E.mut_ptr<double>());
    std::copy_n(res.F.data(), 9, out.F.mut_ptr<double>());
    out.converged = res.converged;
    return out;
}

class WasmImuPreintegrator {
public:
    WasmImuPreintegrator(
        double gyro_noise,
        double accel_noise,
        double bias_walk_gyro,
        double bias_walk_accel,
        std::uintptr_t bg_ptr, int bg_dt, const std::vector<double>& bg_sh, bool has_bg,
        std::uintptr_t ba_ptr, int ba_dt, const std::vector<double>& ba_sh, bool has_ba,
        std::uintptr_t g_ptr, int g_dt, const std::vector<double>& g_sh, bool has_g) {
        double bg[3]{0.0, 0.0, 0.0};
        double ba[3]{0.0, 0.0, 0.0};
        double g[3]{0.0, 0.0, -9.81};
        if (has_bg && bg_ptr != 0 && !bg_sh.empty()) {
            parse_vec3(WasmInputView::from_wasm_heap(bg_ptr, bg_dt, bg_sh), bg, "bias_gyro");
        }
        if (has_ba && ba_ptr != 0 && !ba_sh.empty()) {
            parse_vec3(WasmInputView::from_wasm_heap(ba_ptr, ba_dt, ba_sh), ba, "bias_accel");
        }
        if (has_g && g_ptr != 0 && !g_sh.empty()) {
            parse_vec3(WasmInputView::from_wasm_heap(g_ptr, g_dt, g_sh), g, "gravity");
        }
        imu_ = slimcv::calib3d::ImuPreintegrator(
            gyro_noise, accel_noise, bias_walk_gyro, bias_walk_accel, bg, ba, g);
    }

    void integrate(
        std::uintptr_t g_ptr, int g_dt, const std::vector<double>& g_sh,
        std::uintptr_t a_ptr, int a_dt, const std::vector<double>& a_sh,
        double dt) {
        double gm[3]{}, am[3]{};
        parse_vec3(WasmInputView::from_wasm_heap(g_ptr, g_dt, g_sh), gm, "gyro");
        parse_vec3(WasmInputView::from_wasm_heap(a_ptr, a_dt, a_sh), am, "accel");
        imu_.integrate(gm, am, dt);
    }

    void integrate_batch(
        std::uintptr_t g_ptr, int g_dt, const std::vector<double>& g_sh,
        std::uintptr_t a_ptr, int a_dt, const std::vector<double>& a_sh,
        std::uintptr_t dt_ptr, int dt_dt, const std::vector<double>& dt_sh) {
        const auto gv = WasmInputView::from_wasm_heap(g_ptr, g_dt, g_sh);
        const auto av = WasmInputView::from_wasm_heap(a_ptr, a_dt, a_sh);
        const auto dtv = WasmInputView::from_wasm_heap(dt_ptr, dt_dt, dt_sh);
        if (gv.shape.size() != 2 || gv.shape[1] != 3 ||
            av.shape.size() != 2 || av.shape[1] != 3 ||
            gv.shape[0] != av.shape[0] || dtv.n != gv.shape[0]) {
            throw std::invalid_argument("gyros, accels, and dts must have matching count K");
        }
        const auto g_vals = copy_cast_real<double>(gv.ptr, gv.n, gv.dtype);
        const auto a_vals = copy_cast_real<double>(av.ptr, av.n, av.dtype);
        const auto dt_vals = copy_cast_real<double>(dtv.ptr, dtv.n, dtv.dtype);
        imu_.integrate_batch(g_vals.data(), a_vals.data(), dt_vals.data(), gv.shape[0]);
    }

    ImuStateWasmResult predict(
        std::uintptr_t R_ptr, int R_dt, const std::vector<double>& R_sh,
        std::uintptr_t p_ptr, int p_dt, const std::vector<double>& p_sh,
        std::uintptr_t v_ptr, int v_dt, const std::vector<double>& v_sh,
        std::uintptr_t dbg_ptr, int dbg_dt, const std::vector<double>& dbg_sh, bool has_dbg,
        std::uintptr_t dba_ptr, int dba_dt, const std::vector<double>& dba_sh, bool has_dba) const {
        const auto Rv = WasmInputView::from_wasm_heap(R_ptr, R_dt, R_sh);
        require_shape_2d(Rv, 3, 3, "R_i");
        const auto R_vals = copy_cast_real<double>(Rv.ptr, Rv.n, Rv.dtype);
        double p_i[3]{}, v_i[3]{}, dbg[3]{}, dba[3]{};
        parse_vec3(WasmInputView::from_wasm_heap(p_ptr, p_dt, p_sh), p_i, "p_i");
        parse_vec3(WasmInputView::from_wasm_heap(v_ptr, v_dt, v_sh), v_i, "v_i");
        const double* dbg_p = nullptr;
        const double* dba_p = nullptr;
        if (has_dbg && dbg_ptr != 0 && !dbg_sh.empty()) {
            parse_vec3(WasmInputView::from_wasm_heap(dbg_ptr, dbg_dt, dbg_sh), dbg, "dbg");
            dbg_p = dbg;
        }
        if (has_dba && dba_ptr != 0 && !dba_sh.empty()) {
            parse_vec3(WasmInputView::from_wasm_heap(dba_ptr, dba_dt, dba_sh), dba, "dba");
            dba_p = dba;
        }
        const auto st = imu_.predict(R_vals.data(), p_i, v_i, dbg_p, dba_p);
        ImuStateWasmResult out;
        out.R = WasmArray::create<double>({std::size_t{3}, std::size_t{3}});
        out.p = WasmArray::create<double>({std::size_t{3}});
        out.v = WasmArray::create<double>({std::size_t{3}});
        std::copy_n(st.R.data(), 9, out.R.mut_ptr<double>());
        std::copy_n(st.p.data(), 3, out.p.mut_ptr<double>());
        std::copy_n(st.v.data(), 3, out.v.mut_ptr<double>());
        return out;
    }

    WasmArray residual(
        std::uintptr_t Ri_ptr, int Ri_dt, const std::vector<double>& Ri_sh,
        std::uintptr_t pi_ptr, int pi_dt, const std::vector<double>& pi_sh,
        std::uintptr_t vi_ptr, int vi_dt, const std::vector<double>& vi_sh,
        std::uintptr_t Rj_ptr, int Rj_dt, const std::vector<double>& Rj_sh,
        std::uintptr_t pj_ptr, int pj_dt, const std::vector<double>& pj_sh,
        std::uintptr_t vj_ptr, int vj_dt, const std::vector<double>& vj_sh,
        std::uintptr_t dbg_ptr, int dbg_dt, const std::vector<double>& dbg_sh, bool has_dbg,
        std::uintptr_t dba_ptr, int dba_dt, const std::vector<double>& dba_sh, bool has_dba) const {
        const auto Riv = WasmInputView::from_wasm_heap(Ri_ptr, Ri_dt, Ri_sh);
        const auto Rjv = WasmInputView::from_wasm_heap(Rj_ptr, Rj_dt, Rj_sh);
        require_shape_2d(Riv, 3, 3, "R_i");
        require_shape_2d(Rjv, 3, 3, "R_j");
        const auto Ri_vals = copy_cast_real<double>(Riv.ptr, Riv.n, Riv.dtype);
        const auto Rj_vals = copy_cast_real<double>(Rjv.ptr, Rjv.n, Rjv.dtype);
        double p_i[3]{}, v_i[3]{}, p_j[3]{}, v_j[3]{}, dbg[3]{}, dba[3]{};
        parse_vec3(WasmInputView::from_wasm_heap(pi_ptr, pi_dt, pi_sh), p_i, "p_i");
        parse_vec3(WasmInputView::from_wasm_heap(vi_ptr, vi_dt, vi_sh), v_i, "v_i");
        parse_vec3(WasmInputView::from_wasm_heap(pj_ptr, pj_dt, pj_sh), p_j, "p_j");
        parse_vec3(WasmInputView::from_wasm_heap(vj_ptr, vj_dt, vj_sh), v_j, "v_j");
        const double* dbg_p = nullptr;
        const double* dba_p = nullptr;
        if (has_dbg && dbg_ptr != 0 && !dbg_sh.empty()) {
            parse_vec3(WasmInputView::from_wasm_heap(dbg_ptr, dbg_dt, dbg_sh), dbg, "dbg");
            dbg_p = dbg;
        }
        if (has_dba && dba_ptr != 0 && !dba_sh.empty()) {
            parse_vec3(WasmInputView::from_wasm_heap(dba_ptr, dba_dt, dba_sh), dba, "dba");
            dba_p = dba;
        }
        const auto r = imu_.residual(Ri_vals.data(), p_i, v_i, Rj_vals.data(), p_j, v_j, dbg_p, dba_p);
        WasmArray out = WasmArray::create<double>({std::size_t{9}});
        std::copy_n(r.data(), 9, out.mut_ptr<double>());
        return out;
    }

    ImuJacobiansWasmResult jacobians() const {
        const auto j = imu_.jacobians();
        auto make3x3 = [](const std::array<double, 9>& m) {
            WasmArray arr = WasmArray::create<double>({std::size_t{3}, std::size_t{3}});
            std::copy_n(m.data(), 9, arr.mut_ptr<double>());
            return arr;
        };
        ImuJacobiansWasmResult out;
        out.dR_dbg = make3x3(j.dR_dbg);
        out.dv_dba = make3x3(j.dv_dba);
        out.dv_dbg = make3x3(j.dv_dbg);
        out.dp_dba = make3x3(j.dp_dba);
        out.dp_dbg = make3x3(j.dp_dbg);
        return out;
    }

    void reset(
        std::uintptr_t bg_ptr, int bg_dt, const std::vector<double>& bg_sh, bool has_bg,
        std::uintptr_t ba_ptr, int ba_dt, const std::vector<double>& ba_sh, bool has_ba) {
        double bg[3]{}, ba[3]{};
        const double* bg_p = nullptr;
        const double* ba_p = nullptr;
        if (has_bg && bg_ptr != 0 && !bg_sh.empty()) {
            parse_vec3(WasmInputView::from_wasm_heap(bg_ptr, bg_dt, bg_sh), bg, "bias_gyro");
            bg_p = bg;
        }
        if (has_ba && ba_ptr != 0 && !ba_sh.empty()) {
            parse_vec3(WasmInputView::from_wasm_heap(ba_ptr, ba_dt, ba_sh), ba, "bias_accel");
            ba_p = ba;
        }
        imu_.reset(bg_p, ba_p);
    }

    WasmArray delta_R() const {
        WasmArray out = WasmArray::create<double>({std::size_t{3}, std::size_t{3}});
        std::copy_n(imu_.delta_R().data(), 9, out.mut_ptr<double>());
        return out;
    }
    WasmArray delta_p() const {
        WasmArray out = WasmArray::create<double>({std::size_t{3}});
        std::copy_n(imu_.delta_p().data(), 3, out.mut_ptr<double>());
        return out;
    }
    WasmArray delta_v() const {
        WasmArray out = WasmArray::create<double>({std::size_t{3}});
        std::copy_n(imu_.delta_v().data(), 3, out.mut_ptr<double>());
        return out;
    }
    double dt_sum() const noexcept { return imu_.dt_sum(); }
    WasmArray covariance() const {
        WasmArray out = WasmArray::create<double>({std::size_t{9}, std::size_t{9}});
        std::copy_n(imu_.covariance().data(), 81, out.mut_ptr<double>());
        return out;
    }

private:
    slimcv::calib3d::ImuPreintegrator imu_;
};

SfmWasmResult calib3d_reconstruct_sfm(
    std::uintptr_t k_ptr, int k_dt, const std::vector<double>& k_sh,
    std::uintptr_t kp_ptr, int kp_dt, const std::vector<double>& kp_sh,
    std::uintptr_t kcnt_ptr, int kcnt_dt, const std::vector<double>& kcnt_sh,
    std::uintptr_t pv_ptr, int pv_dt, const std::vector<double>& pv_sh,
    std::uintptr_t m_ptr, int m_dt, const std::vector<double>& m_sh,
    std::uintptr_t mcnt_ptr, int mcnt_dt, const std::vector<double>& mcnt_sh,
    double max_reproj_err, int min_inliers, int ba_iters) {
    if (min_inliers < 5) min_inliers = 5;
    if (ba_iters < 0) {
        throw std::invalid_argument("ba_iters must be non-negative");
    }
    const auto kv = WasmInputView::from_wasm_heap(k_ptr, k_dt, k_sh);
    require_shape_2d(kv, 3, 3, "K");
    const auto k_vals = copy_cast_real<double>(kv.ptr, kv.n, kv.dtype);

    const auto kpv = WasmInputView::from_wasm_heap(kp_ptr, kp_dt, kp_sh);
    const auto kcntv = WasmInputView::from_wasm_heap(kcnt_ptr, kcnt_dt, kcnt_sh);
    if (kpv.shape.size() != 2 || kpv.shape[1] != 2) {
        throw std::invalid_argument("keypoints must have shape (N_total, 2)");
    }
    const auto kp_vals = copy_cast_real<double>(kpv.ptr, kpv.n, kpv.dtype);
    const auto kcnt_vals = copy_cast_real<double>(kcntv.ptr, kcntv.n, kcntv.dtype);

    const std::size_t n_views = kcntv.n;
    std::vector<const double*> kp_ptrs(n_views);
    std::vector<std::size_t> kp_counts(n_views);
    std::size_t kp_off = 0;
    for (std::size_t v = 0; v < n_views; ++v) {
        const auto c = static_cast<std::size_t>(std::llround(kcnt_vals[v]));
        if (kp_off + c > kpv.shape[0]) {
            throw std::invalid_argument("keypoint count exceeds keypoints buffer");
        }
        kp_ptrs[v] = kp_vals.data() + kp_off * 2;
        kp_counts[v] = c;
        kp_off += c;
    }

    const auto pvv = WasmInputView::from_wasm_heap(pv_ptr, pv_dt, pv_sh);
    const auto mv = WasmInputView::from_wasm_heap(m_ptr, m_dt, m_sh);
    const auto mcntv = WasmInputView::from_wasm_heap(mcnt_ptr, mcnt_dt, mcnt_sh);
    const std::size_t n_pairs = mcntv.n;
    if (n_pairs > 0 && (pvv.shape.size() != 2 || pvv.shape[0] != n_pairs || pvv.shape[1] != 2 ||
                        mv.shape.size() != 2 || mv.shape[1] != 2)) {
        throw std::invalid_argument("pair_views and matches have unexpected shapes");
    }

    const auto pv_vals = copy_cast_real<double>(pvv.ptr, pvv.n, pvv.dtype);
    const auto m_vals = copy_cast_real<double>(mv.ptr, mv.n, mv.dtype);
    const auto mcnt_vals = copy_cast_real<double>(mcntv.ptr, mcntv.n, mcntv.dtype);

    std::vector<slimcv::calib3d::PairwiseMatch> pairs(n_pairs);
    std::size_t m_off = 0;
    for (std::size_t p = 0; p < n_pairs; ++p) {
        const auto vi = static_cast<std::ptrdiff_t>(std::llround(pv_vals[2 * p + 0]));
        const auto vj = static_cast<std::ptrdiff_t>(std::llround(pv_vals[2 * p + 1]));
        const auto mc = static_cast<std::size_t>(std::llround(mcnt_vals[p]));
        if (vi < 0 || vj < 0 || static_cast<std::size_t>(vi) >= n_views ||
            static_cast<std::size_t>(vj) >= n_views || m_off + mc > mv.shape[0]) {
            throw std::invalid_argument("pairwise match view index or count out of bounds");
        }
        pairs[p].view_i = static_cast<std::size_t>(vi);
        pairs[p].view_j = static_cast<std::size_t>(vj);
        pairs[p].matches.resize(mc * 2);
        for (std::size_t k = 0; k < mc * 2; ++k) {
            pairs[p].matches[k] = static_cast<std::int64_t>(std::llround(m_vals[m_off * 2 + k]));
        }
        m_off += mc;
    }

    const auto res = slimcv::calib3d::reconstruct_sfm(
        k_vals.data(), kp_ptrs, kp_counts, pairs,
        max_reproj_err, static_cast<std::size_t>(min_inliers), static_cast<std::size_t>(ba_iters));

    SfmWasmResult out;
    out.poses = WasmArray::from_vector(res.poses, {res.num_views, std::size_t{4}, std::size_t{4}});
    const std::size_t m_pts = res.points3d.size() / 3;
    out.points3d = WasmArray::from_vector(res.points3d, {m_pts, std::size_t{3}});

    const std::size_t n_obs = res.camera_indices.size();
    out.camera_indices = WasmArray::create<std::int32_t>({n_obs});
    out.point_indices = WasmArray::create<std::int32_t>({n_obs});
    if (n_obs > 0) {
        auto* cp = out.camera_indices.mut_ptr<std::int32_t>();
        auto* pp = out.point_indices.mut_ptr<std::int32_t>();
        for (std::size_t i = 0; i < n_obs; ++i) {
            cp[i] = static_cast<std::int32_t>(res.camera_indices[i]);
            pp[i] = static_cast<std::int32_t>(res.point_indices[i]);
        }
    }

    const std::size_t n_reg = res.registered_views.size();
    out.registered_views = WasmArray::create<std::int32_t>({n_reg});
    if (n_reg > 0) {
        auto* rp = out.registered_views.mut_ptr<std::int32_t>();
        for (std::size_t i = 0; i < n_reg; ++i) {
            rp[i] = static_cast<std::int32_t>(res.registered_views[i]);
        }
    }
    out.reproj_rmse = res.reproj_rmse;
    return out;
}

DirectAlignWasmResult calib3d_direct_align_se3(
    std::uintptr_t rgb0_ptr, int rgb0_dt, const std::vector<double>& rgb0_sh,
    std::uintptr_t d0_ptr, int d0_dt, const std::vector<double>& d0_sh,
    std::uintptr_t rgb1_ptr, int rgb1_dt, const std::vector<double>& rgb1_sh,
    std::uintptr_t d1_ptr, int d1_dt, const std::vector<double>& d1_sh,
    std::uintptr_t k_ptr, int k_dt, const std::vector<double>& k_sh,
    std::uintptr_t init_ptr, int init_dt, const std::vector<double>& init_sh, bool has_init,
    int max_iters, double min_depth, double max_depth) {
    if (max_iters < 0) {
        throw std::invalid_argument("max_iters must be non-negative");
    }
    const auto r0v = WasmInputView::from_wasm_heap(rgb0_ptr, rgb0_dt, rgb0_sh);
    const auto r1v = WasmInputView::from_wasm_heap(rgb1_ptr, rgb1_dt, rgb1_sh);
    std::size_t h0 = 0, w0 = 0, h1 = 0, w1 = 0;
    const auto g0 = image_view_to_gray_f64(r0v, h0, w0, "rgb0");
    const auto g1 = image_view_to_gray_f64(r1v, h1, w1, "rgb1");
    if (h0 != h1 || w0 != w1) {
        throw std::invalid_argument("rgb0 and rgb1 dimensions must match");
    }

    const auto d0v = WasmInputView::from_wasm_heap(d0_ptr, d0_dt, d0_sh);
    const auto d1v = WasmInputView::from_wasm_heap(d1_ptr, d1_dt, d1_sh);
    require_shape_2d(d0v, h0, w0, "depth0");
    require_shape_2d(d1v, h0, w0, "depth1");
    const auto d0_vals = copy_cast_real<double>(d0v.ptr, d0v.n, d0v.dtype);
    const auto d1_vals = copy_cast_real<double>(d1v.ptr, d1v.n, d1v.dtype);

    const auto kv = WasmInputView::from_wasm_heap(k_ptr, k_dt, k_sh);
    require_shape_2d(kv, 3, 3, "K");
    const auto k_vals = copy_cast_real<double>(kv.ptr, kv.n, kv.dtype);

    std::vector<double> init_vec;
    const double* init_p = nullptr;
    if (has_init && init_ptr != 0 && !init_sh.empty()) {
        const auto iv = WasmInputView::from_wasm_heap(init_ptr, init_dt, init_sh);
        require_shape_2d(iv, 4, 4, "init_T");
        init_vec = copy_cast_real<double>(iv.ptr, iv.n, iv.dtype);
        init_p = init_vec.data();
    }

    const auto res = slimcv::calib3d::direct_align_se3(
        g0.data(), d0_vals.data(), g1.data(), d1_vals.data(),
        h0, w0, k_vals.data(), init_p, static_cast<std::size_t>(max_iters),
        min_depth, max_depth);

    DirectAlignWasmResult out;
    out.T_01 = WasmArray::create<double>({std::size_t{4}, std::size_t{4}});
    std::copy_n(res.T_01.data(), 16, out.T_01.mut_ptr<double>());
    out.rmse = res.rmse;
    out.valid_pixels = static_cast<int>(res.valid_pixels);
    return out;
}

}  // namespace
}  // namespace slimcv::wasm::calib3d_sfm_ext

EMSCRIPTEN_BINDINGS(slimcv_calib3d_sfm_ext) {
    using namespace emscripten;
    using namespace slimcv::wasm::calib3d_sfm_ext;

    value_object<CalibrateFisheyeWasmResult>("calib3d_FisheyeCalibrateResult")
        .field("rms", &CalibrateFisheyeWasmResult::rms)
        .field("camera_matrix", &CalibrateFisheyeWasmResult::camera_matrix)
        .field("dist_coeffs", &CalibrateFisheyeWasmResult::dist_coeffs)
        .field("rvecs", &CalibrateFisheyeWasmResult::rvecs)
        .field("tvecs", &CalibrateFisheyeWasmResult::tvecs)
        .field("converged", &CalibrateFisheyeWasmResult::converged);

    value_object<CalibrateStereoWasmResult>("calib3d_StereoCalibrateResult")
        .field("rms", &CalibrateStereoWasmResult::rms)
        .field("K1", &CalibrateStereoWasmResult::K1)
        .field("D1", &CalibrateStereoWasmResult::D1)
        .field("K2", &CalibrateStereoWasmResult::K2)
        .field("D2", &CalibrateStereoWasmResult::D2)
        .field("R", &CalibrateStereoWasmResult::R)
        .field("T", &CalibrateStereoWasmResult::T)
        .field("E", &CalibrateStereoWasmResult::E)
        .field("F", &CalibrateStereoWasmResult::F)
        .field("converged", &CalibrateStereoWasmResult::converged);

    value_object<ImuStateWasmResult>("calib3d_ImuStateResult")
        .field("R", &ImuStateWasmResult::R)
        .field("p", &ImuStateWasmResult::p)
        .field("v", &ImuStateWasmResult::v);

    value_object<ImuJacobiansWasmResult>("calib3d_ImuJacobiansResult")
        .field("dR_dbg", &ImuJacobiansWasmResult::dR_dbg)
        .field("dv_dba", &ImuJacobiansWasmResult::dv_dba)
        .field("dv_dbg", &ImuJacobiansWasmResult::dv_dbg)
        .field("dp_dba", &ImuJacobiansWasmResult::dp_dba)
        .field("dp_dbg", &ImuJacobiansWasmResult::dp_dbg);

    value_object<SfmWasmResult>("calib3d_SfmResult")
        .field("poses", &SfmWasmResult::poses)
        .field("points3d", &SfmWasmResult::points3d)
        .field("camera_indices", &SfmWasmResult::camera_indices)
        .field("point_indices", &SfmWasmResult::point_indices)
        .field("registered_views", &SfmWasmResult::registered_views)
        .field("reproj_rmse", &SfmWasmResult::reproj_rmse);

    value_object<DirectAlignWasmResult>("calib3d_DirectAlignResult")
        .field("T_01", &DirectAlignWasmResult::T_01)
        .field("rmse", &DirectAlignWasmResult::rmse)
        .field("valid_pixels", &DirectAlignWasmResult::valid_pixels);

    class_<WasmImuPreintegrator>("calib3d_ImuPreintegrator")
        .constructor<double, double, double, double,
                     std::uintptr_t, int, const std::vector<double>&, bool,
                     std::uintptr_t, int, const std::vector<double>&, bool,
                     std::uintptr_t, int, const std::vector<double>&, bool>()
        .function("integrate", &WasmImuPreintegrator::integrate)
        .function("integrate_batch", &WasmImuPreintegrator::integrate_batch)
        .function("predict", &WasmImuPreintegrator::predict)
        .function("residual", &WasmImuPreintegrator::residual)
        .function("jacobians", &WasmImuPreintegrator::jacobians)
        .function("reset", &WasmImuPreintegrator::reset)
        .property("delta_R", &WasmImuPreintegrator::delta_R)
        .property("delta_p", &WasmImuPreintegrator::delta_p)
        .property("delta_v", &WasmImuPreintegrator::delta_v)
        .property("dt_sum", &WasmImuPreintegrator::dt_sum)
        .property("covariance", &WasmImuPreintegrator::covariance);

    function("calib3d_project_points_fisheye", &calib3d_project_points_fisheye);
    function("calib3d_undistort_points_fisheye", &calib3d_undistort_points_fisheye);
    function("calib3d_calibrate_camera_fisheye", &calib3d_calibrate_camera_fisheye);
    function("calib3d_calibrate_stereo", &calib3d_calibrate_stereo);
    function("calib3d_reconstruct_sfm", &calib3d_reconstruct_sfm);
    function("calib3d_direct_align_se3", &calib3d_direct_align_se3);
}
