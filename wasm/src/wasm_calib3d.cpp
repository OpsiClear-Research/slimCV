#include "wasm_ndarray.hpp"
#include "slimcv/calib3d.hpp"
#include "slimcv/lie.hpp"

#include <emscripten/bind.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace slimcv::wasm::calib3d {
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
    if (key == "msac") return slimcv::UsacScore::msac;
    if (key == "ransac") return slimcv::UsacScore::ransac;
    throw std::invalid_argument("Unsupported USAC method: " + method);
}

slimcv::UsacSampler parse_usac_sampler(const std::string& sampler) {
    const std::string key = to_lower_ascii(sampler);
    if (key == "prosac") return slimcv::UsacSampler::prosac;
    if (key == "uniform") return slimcv::UsacSampler::uniform;
    if (key == "napsac") return slimcv::UsacSampler::napsac;
    throw std::invalid_argument("Unsupported USAC sampler: " + sampler);
}

slimcv::UsacOptions make_usac_options(double threshold, double confidence, double max_iterations,
                                      const std::string& method, const std::string& sampler,
                                      double seed) {
    if (!std::isfinite(threshold) || threshold <= 0.0) {
        throw std::invalid_argument("threshold must be a finite positive number");
    }
    if (!std::isfinite(confidence) || confidence <= 0.0 || confidence >= 1.0) {
        throw std::invalid_argument("confidence must be strictly between 0 and 1");
    }
    if (!std::isfinite(max_iterations) || max_iterations < 1.0) {
        throw std::invalid_argument("max_iterations must be at least 1");
    }
    if (!std::isfinite(seed) || seed < 0.0) {
        throw std::invalid_argument("seed must be non-negative");
    }
    slimcv::UsacOptions opt;
    opt.threshold = threshold;
    opt.confidence = confidence;
    opt.max_iterations = static_cast<std::size_t>(max_iterations);
    opt.score = parse_usac_method(method);
    opt.sampler = parse_usac_sampler(sampler);
    opt.seed = static_cast<std::uint64_t>(seed);
    return opt;
}

void require_3x3(const WasmInputView& v, const char* name) {
    if (v.shape.size() != 2 || v.shape[0] != 3 || v.shape[1] != 3 || v.n != 9) {
        throw std::invalid_argument(std::string(name) + " must have shape (3, 3)");
    }
}

void parse_proj_3x3(const WasmInputView& v, double out[9], const char* name) {
    if (v.shape.size() != 2 || v.shape[0] != 3 || (v.shape[1] != 3 && v.shape[1] != 4)) {
        throw std::invalid_argument(std::string(name) + " must have shape (3, 3) or (3, 4)");
    }
    const auto vals = view_as_const<double>(v);
    const std::size_t cols = v.shape[1];
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            out[3 * r + c] = vals[r * cols + c];
        }
    }
}

void require_3x4(const WasmInputView& v, const char* name) {
    if (v.shape.size() != 2 || v.shape[0] != 3 || v.shape[1] != 4 || v.n != 12) {
        throw std::invalid_argument(std::string(name) + " must have shape (3, 4)");
    }
}

void require_nxk(const WasmInputView& v, std::size_t k, const char* name) {
    if (v.shape.size() != 2 || v.shape[1] != k || v.n != v.shape[0] * k) {
        throw std::invalid_argument(std::string(name) + " must have shape (N, " + std::to_string(k) + ")");
    }
}

std::vector<double> parse_optional_dist(std::uintptr_t ptr, int dt, const std::vector<double>& sh, bool has_dist) {
    if (!has_dist) return {};
    const auto v = WasmInputView::from_wasm_heap(ptr, dt, sh);
    if (v.shape.size() > 2) {
        throw std::invalid_argument("dist_coeffs must be 1D");
    }
    const auto vals = view_as_const<double>(v);
    return std::vector<double>(vals.begin(), vals.end());
}

slimcv::GaussianBorder parse_remap_border(const std::string& mode) {
    if (mode == "constant") return slimcv::GaussianBorder::constant;
    if (mode == "nearest" || mode == "edge") return slimcv::GaussianBorder::nearest;
    if (mode == "reflect" || mode == "grid-mirror") return slimcv::GaussianBorder::reflect;
    if (mode == "mirror") return slimcv::GaussianBorder::mirror;
    if (mode == "wrap") return slimcv::GaussianBorder::wrap;
    throw std::invalid_argument("Unsupported remap boundary mode: " + mode);
}

slimcv::RemapOrder parse_remap_order(int order) {
    if (order < 0 || order > 6) {
        throw std::invalid_argument("Remap order must be in 0..6");
    }
    return static_cast<slimcv::RemapOrder>(order);
}

template <class T, class Fn>
WasmArray lie_map_1(const WasmInputView& v, const std::vector<std::size_t>& single_in,
                    const std::vector<std::size_t>& single_out, std::size_t in_stride,
                    std::size_t out_stride, Fn fn) {
    const auto arr = view_as_const<T>(v);
    if (v.shape.size() == single_in.size()) {
        if (v.shape != single_in) {
            throw std::invalid_argument("Unexpected input shape for Lie operation");
        }
        WasmArray out = WasmArray::create<T>(single_out);
        fn(arr.data(), out.mut_ptr<T>());
        return out;
    }
    if (v.shape.size() == single_in.size() + 1) {
        for (std::size_t i = 0; i < single_in.size(); ++i) {
            if (v.shape[i + 1] != single_in[i]) {
                throw std::invalid_argument("Unexpected batched input shape for Lie operation");
            }
        }
        const std::size_t batch = v.shape[0];
        std::vector<std::size_t> out_sh{batch};
        out_sh.insert(out_sh.end(), single_out.begin(), single_out.end());
        WasmArray out = WasmArray::create<T>(out_sh);
        const T* src = arr.data();
        T* dst = out.mut_ptr<T>();
        for (std::size_t i = 0; i < batch; ++i) {
            fn(src + i * in_stride, dst + i * out_stride);
        }
        return out;
    }
    throw std::invalid_argument("Unexpected input ndim for Lie operation");
}

}  // namespace

std::vector<WasmArray> calib3d_project_points(
    std::uintptr_t pts_ptr, int pts_dt, const std::vector<double>& pts_sh,
    std::uintptr_t rvec_ptr, int rvec_dt, const std::vector<double>& rvec_sh,
    std::uintptr_t tvec_ptr, int tvec_dt, const std::vector<double>& tvec_sh,
    std::uintptr_t k_ptr, int k_dt, const std::vector<double>& k_sh,
    std::uintptr_t dist_ptr, int dist_dt, const std::vector<double>& dist_sh, bool has_dist,
    const std::string& model_str, bool return_jacobian) {
    const auto model = slimcv::calib3d::parse_distortion_model(model_str);
    const auto pv = WasmInputView::from_wasm_heap(pts_ptr, pts_dt, pts_sh);
    std::size_t n = 0;
    if (pv.shape.size() == 1 && pv.n == 3) {
        n = 1;
    } else if (pv.shape.size() == 2 && pv.shape[1] == 3 && pv.n == pv.shape[0] * 3) {
        n = pv.shape[0];
    } else {
        throw std::invalid_argument("points_3d must have shape (N, 3) or (3,)");
    }

    const auto rv = WasmInputView::from_wasm_heap(rvec_ptr, rvec_dt, rvec_sh);
    const auto r_vals = view_as_const<double>(rv);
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
    const auto t_vals = view_as_const<double>(tv);

    const auto kv = WasmInputView::from_wasm_heap(k_ptr, k_dt, k_sh);
    require_3x3(kv, "K");
    const auto k_vals = view_as_const<double>(kv);
    const auto pts_vals = view_as_const<double>(pv);
    const auto dist = parse_optional_dist(dist_ptr, dist_dt, dist_sh, has_dist);

    WasmArray proj = WasmArray::create<double>({n, std::size_t{2}});
    std::vector<WasmArray> out;
    if (!return_jacobian) {
        if (!slimcv::calib3d::project_points(
                pts_vals.data(), n, R, t_vals.data(), k_vals.data(), dist, model,
                proj.mut_ptr<double>())) {
            throw std::runtime_error("project_points failed");
        }
        out.push_back(std::move(proj));
        return out;
    }

    const std::size_t j_cols = 10 + dist.size();
    WasmArray jac = WasmArray::create<double>({2 * n, j_cols});
    if (!slimcv::calib3d::project_points(
            pts_vals.data(), n, R, t_vals.data(), k_vals.data(), dist, model,
            proj.mut_ptr<double>(), jac.mut_ptr<double>(), rvec)) {
        throw std::runtime_error("project_points failed");
    }
    out.push_back(std::move(proj));
    out.push_back(std::move(jac));
    return out;
}

WasmArray calib3d_undistort_points(
    std::uintptr_t pts_ptr, int pts_dt, const std::vector<double>& pts_sh,
    std::uintptr_t k_ptr, int k_dt, const std::vector<double>& k_sh,
    std::uintptr_t dist_ptr, int dist_dt, const std::vector<double>& dist_sh, bool has_dist,
    std::uintptr_t r_ptr, int r_dt, const std::vector<double>& r_sh, bool has_r,
    std::uintptr_t p_ptr, int p_dt, const std::vector<double>& p_sh, bool has_p,
    const std::string& model_str, int max_iters, double tol) {
    if (max_iters <= 0 || !std::isfinite(tol) || tol <= 0.0) {
        throw std::invalid_argument("max_iters and tol must be positive");
    }
    const auto model = slimcv::calib3d::parse_distortion_model(model_str);
    const auto pv = WasmInputView::from_wasm_heap(pts_ptr, pts_dt, pts_sh);
    require_nxk(pv, 2, "points");
    const auto kv = WasmInputView::from_wasm_heap(k_ptr, k_dt, k_sh);
    require_3x3(kv, "K");
    const auto pts_vals = view_as_const<double>(pv);
    const auto k_vals = view_as_const<double>(kv);
    const auto dist = parse_optional_dist(dist_ptr, dist_dt, dist_sh, has_dist);

    double R_buf[9]{}, P_buf[9]{};
    const double* R_ptr = nullptr;
    const double* P_ptr = nullptr;
    if (has_r) {
        const auto rv = WasmInputView::from_wasm_heap(r_ptr, r_dt, r_sh);
        require_3x3(rv, "R");
        const auto r_vals = view_as_const<double>(rv);
        std::copy_n(r_vals.data(), 9, R_buf);
        R_ptr = R_buf;
    }
    if (has_p) {
        const auto pnv = WasmInputView::from_wasm_heap(p_ptr, p_dt, p_sh);
        parse_proj_3x3(pnv, P_buf, "P");
        P_ptr = P_buf;
    }

    const std::size_t n = pv.shape[0];
    WasmArray out = WasmArray::create<double>({n, std::size_t{2}});
    if (!slimcv::calib3d::undistort_points(
            pts_vals.data(), n, k_vals.data(), dist, model, out.mut_ptr<double>(),
            R_ptr, P_ptr, max_iters, tol)) {
        throw std::runtime_error("undistort_points failed");
    }
    return out;
}

std::vector<WasmArray> calib3d_init_undistort_rectify_map(
    std::uintptr_t k_ptr, int k_dt, const std::vector<double>& k_sh,
    std::uintptr_t dist_ptr, int dist_dt, const std::vector<double>& dist_sh, bool has_dist,
    std::uintptr_t r_ptr, int r_dt, const std::vector<double>& r_sh, bool has_r,
    std::uintptr_t p_ptr, int p_dt, const std::vector<double>& p_sh, bool has_p,
    int height, int width, const std::string& model_str, const std::string& dtype_str) {
    if (height < 0 || width < 0) {
        throw std::invalid_argument("image_shape dimensions must be non-negative");
    }
    const auto model = slimcv::calib3d::parse_distortion_model(model_str);
    const auto kv = WasmInputView::from_wasm_heap(k_ptr, k_dt, k_sh);
    require_3x3(kv, "K");
    const auto k_vals = view_as_const<double>(kv);
    const auto dist = parse_optional_dist(dist_ptr, dist_dt, dist_sh, has_dist);

    double R_buf[9]{}, P_buf[9]{};
    const double* R_ptr = nullptr;
    const double* P_ptr = nullptr;
    if (has_r) {
        const auto rv = WasmInputView::from_wasm_heap(r_ptr, r_dt, r_sh);
        require_3x3(rv, "R");
        const auto r_vals = view_as_const<double>(rv);
        std::copy_n(r_vals.data(), 9, R_buf);
        R_ptr = R_buf;
    }
    if (has_p) {
        const auto pnv = WasmInputView::from_wasm_heap(p_ptr, p_dt, p_sh);
        parse_proj_3x3(pnv, P_buf, "P");
        P_ptr = P_buf;
    }

    const std::size_t h = static_cast<std::size_t>(height);
    const std::size_t w = static_cast<std::size_t>(width);
    const std::string dt = to_lower_ascii(dtype_str);
    std::vector<WasmArray> out;
    if (dt == "float32" || dt == "f4") {
        WasmArray my = WasmArray::create<float>({h, w});
        WasmArray mx = WasmArray::create<float>({h, w});
        if (!slimcv::calib3d::init_undistort_rectify_map_f32(
                k_vals.data(), dist, model, R_ptr, P_ptr, h, w,
                my.mut_ptr<float>(), mx.mut_ptr<float>())) {
            throw std::runtime_error("init_undistort_rectify_map failed");
        }
        out.push_back(std::move(my));
        out.push_back(std::move(mx));
    } else if (dt == "float64" || dt == "f8") {
        WasmArray my = WasmArray::create<double>({h, w});
        WasmArray mx = WasmArray::create<double>({h, w});
        if (!slimcv::calib3d::init_undistort_rectify_map(
                k_vals.data(), dist, model, R_ptr, P_ptr, h, w,
                my.mut_ptr<double>(), mx.mut_ptr<double>())) {
            throw std::runtime_error("init_undistort_rectify_map failed");
        }
        out.push_back(std::move(my));
        out.push_back(std::move(mx));
    } else {
        throw std::invalid_argument("dtype must be 'float32' or 'float64'");
    }
    return out;
}

WasmArray calib3d_undistort_image(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    std::uintptr_t k_ptr, int k_dt, const std::vector<double>& k_sh,
    std::uintptr_t dist_ptr, int dist_dt, const std::vector<double>& dist_sh, bool has_dist,
    std::uintptr_t nk_ptr, int nk_dt, const std::vector<double>& nk_sh, bool has_nk,
    const std::string& model_str, int order, const std::string& mode_str,
    double cval, bool prefilter) {
    const auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    if (iv.shape.size() != 2 && iv.shape.size() != 3) {
        throw std::invalid_argument("image must have shape (H, W) or (H, W, C)");
    }
    const std::size_t h = iv.shape[0];
    const std::size_t w = iv.shape[1];
    const std::size_t ch = (iv.shape.size() == 3) ? iv.shape[2] : 1;
    if (h == 0 || w == 0 || ch == 0) {
        throw std::invalid_argument("image must be non-empty");
    }

    const auto model = slimcv::calib3d::parse_distortion_model(model_str);
    slimcv::RemapOptions ropts;
    ropts.order = parse_remap_order(order);
    ropts.border = parse_remap_border(mode_str);
    ropts.cval = cval;
    ropts.prefilter = prefilter;

    const auto kv = WasmInputView::from_wasm_heap(k_ptr, k_dt, k_sh);
    require_3x3(kv, "K");
    const auto k_vals = view_as_const<double>(kv);
    const auto dist = parse_optional_dist(dist_ptr, dist_dt, dist_sh, has_dist);

    double nk_buf[9]{};
    const double* nk_ptr_eff = nullptr;
    if (has_nk) {
        const auto nkv = WasmInputView::from_wasm_heap(nk_ptr, nk_dt, nk_sh);
        require_3x3(nkv, "new_K");
        const auto nk_vals = view_as_const<double>(nkv);
        std::copy_n(nk_vals.data(), 9, nk_buf);
        nk_ptr_eff = nk_buf;
    }

    const bool native_img = (iv.dtype == WasmDType::UInt8 ||
                             iv.dtype == WasmDType::Float32 ||
                             iv.dtype == WasmDType::Float64);
    const WasmDType out_dt = native_img ? iv.dtype : WasmDType::Float64;
    WasmArray out(out_dt, iv.shape);
    std::vector<double> img_f64;
    const void* src_ptr = iv.ptr;
    slimcv::PixelType pt = to_pixel_type(out_dt);
    if (!native_img) {
        img_f64 = copy_cast_real<double>(iv.ptr, iv.n, iv.dtype);
        src_ptr = img_f64.data();
    }
    if (!slimcv::calib3d::undistort_image(
            src_ptr, out.bytes.data(), pt, h, w, ch,
            k_vals.data(), dist, model, nk_ptr_eff, ropts)) {
        throw std::runtime_error("undistort_image failed");
    }
    return out;
}

std::vector<WasmArray> calib3d_calibrate_camera(
    std::uintptr_t obj_ptr, int obj_dt, const std::vector<double>& obj_sh,
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    std::uintptr_t cnt_ptr, int cnt_dt, const std::vector<double>& cnt_sh,
    int img_h, int img_w, const std::string& model_str, int n_dist,
    bool fix_skew, int max_iters) {
    const auto ov = WasmInputView::from_wasm_heap(obj_ptr, obj_dt, obj_sh);
    const auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    const auto cv = WasmInputView::from_wasm_heap(cnt_ptr, cnt_dt, cnt_sh);
    require_nxk(ov, 3, "object_points");
    require_nxk(iv, 2, "image_points");
    if (ov.shape[0] != iv.shape[0]) {
        throw std::invalid_argument("object_points and image_points total point counts must match");
    }

    const auto obj_vals = view_as_const<double>(ov);
    const auto img_vals = view_as_const<double>(iv);
    const auto cnt_vals = view_as_const<double>(cv);
    const std::size_t n_views = cv.n;
    if (n_views < 2) {
        throw std::invalid_argument("At least 2 views are required for calibration");
    }

    std::vector<const double*> obj_ptrs(n_views), img_ptrs(n_views);
    std::vector<std::size_t> counts(n_views);
    std::size_t offset = 0;
    for (std::size_t v = 0; v < n_views; ++v) {
        const std::size_t c = static_cast<std::size_t>(cnt_vals[v]);
        if (c < 4 || offset + c > ov.shape[0]) {
            throw std::invalid_argument("Invalid per-view point count");
        }
        obj_ptrs[v] = obj_vals.data() + offset * 3;
        img_ptrs[v] = img_vals.data() + offset * 2;
        counts[v] = c;
        offset += c;
    }

    slimcv::calib3d::CalibrateOptions opts;
    opts.model = slimcv::calib3d::parse_distortion_model(model_str);
    opts.n_dist = static_cast<std::size_t>(std::max(0, n_dist));
    opts.fix_skew = fix_skew;
    opts.max_iters = static_cast<std::size_t>(std::max(1, max_iters));
    opts.image_height = static_cast<std::size_t>(std::max(0, img_h));
    opts.image_width = static_cast<std::size_t>(std::max(0, img_w));

    const auto res = slimcv::calib3d::calibrate_camera(obj_ptrs, img_ptrs, counts, opts);
    if (res.rvecs.size() != n_views || res.tvecs.size() != n_views) {
        throw std::runtime_error("calibrate_camera failed to initialize poses for all views");
    }

    WasmArray K_arr = WasmArray::create<double>({3, 3});
    std::copy_n(res.camera_matrix.data(), 9, K_arr.mut_ptr<double>());
    WasmArray dist_arr = WasmArray::from_vector(res.dist_coeffs, {res.dist_coeffs.size()});
    WasmArray rvecs_arr = WasmArray::create<double>({n_views, std::size_t{3}});
    WasmArray tvecs_arr = WasmArray::create<double>({n_views, std::size_t{3}});
    for (std::size_t v = 0; v < n_views; ++v) {
        std::copy_n(res.rvecs[v].data(), 3, rvecs_arr.mut_ptr<double>() + 3 * v);
        std::copy_n(res.tvecs[v].data(), 3, tvecs_arr.mut_ptr<double>() + 3 * v);
    }
    WasmArray meta = WasmArray::from_vector<double>({res.rms, res.converged ? 1.0 : 0.0}, {2});

    std::vector<WasmArray> out;
    out.push_back(std::move(K_arr));
    out.push_back(std::move(dist_arr));
    out.push_back(std::move(rvecs_arr));
    out.push_back(std::move(tvecs_arr));
    out.push_back(std::move(meta));
    return out;
}

std::vector<WasmArray> calib3d_find_essential_matrix_5pt(
    std::uintptr_t p1_ptr, int p1_dt, const std::vector<double>& p1_sh,
    std::uintptr_t p2_ptr, int p2_dt, const std::vector<double>& p2_sh,
    std::uintptr_t k1_ptr, int k1_dt, const std::vector<double>& k1_sh, bool has_k1,
    std::uintptr_t k2_ptr, int k2_dt, const std::vector<double>& k2_sh, bool has_k2,
    double threshold, double confidence, double max_iterations,
    const std::string& method, const std::string& sampler, double seed,
    bool return_all_candidates) {
    const auto p1v = WasmInputView::from_wasm_heap(p1_ptr, p1_dt, p1_sh);
    const auto p2v = WasmInputView::from_wasm_heap(p2_ptr, p2_dt, p2_sh);
    require_nxk(p1v, 2, "pts1");
    require_nxk(p2v, 2, "pts2");
    if (p1v.shape[0] != p2v.shape[0]) {
        throw std::invalid_argument("pts1 and pts2 must have the same number of points");
    }
    const std::size_t n = p1v.shape[0];
    const auto p1_vals = view_as_const<double>(p1v);
    const auto p2_vals = view_as_const<double>(p2v);

    double K1_buf[9]{}, K2_buf[9]{};
    const double* K1_ptr = nullptr;
    const double* K2_ptr = nullptr;
    if (has_k1) {
        const auto k1v = WasmInputView::from_wasm_heap(k1_ptr, k1_dt, k1_sh);
        require_3x3(k1v, "K1");
        std::copy_n(view_as_const<double>(k1v).data(), 9, K1_buf);
        K1_ptr = K1_buf;
    }
    if (has_k2) {
        const auto k2v = WasmInputView::from_wasm_heap(k2_ptr, k2_dt, k2_sh);
        require_3x3(k2v, "K2");
        std::copy_n(view_as_const<double>(k2v).data(), 9, K2_buf);
        K2_ptr = K2_buf;
    }

    std::vector<WasmArray> out;
    if (return_all_candidates) {
        if (n < 5) throw std::invalid_argument("At least 5 point pairs required");
        std::vector<double> u1(10), u2(10);
        if (K1_ptr != nullptr) {
            const double* K2_eff = K2_ptr ? K2_ptr : K1_ptr;
            std::vector<double> empty_dist;
            slimcv::calib3d::undistort_points(p1_vals.data(), 5, K1_ptr, empty_dist,
                                              slimcv::calib3d::DistortionModel::pinhole, u1.data());
            slimcv::calib3d::undistort_points(p2_vals.data(), 5, K2_eff, empty_dist,
                                              slimcv::calib3d::DistortionModel::pinhole, u2.data());
        } else {
            std::copy_n(p1_vals.data(), 10, u1.data());
            std::copy_n(p2_vals.data(), 10, u2.data());
        }
        const auto cands = slimcv::calib3d::essential_5pt_minimal(u1.data(), u2.data());
        WasmArray arr = WasmArray::create<double>({cands.size(), std::size_t{3}, std::size_t{3}});
        for (std::size_t i = 0; i < cands.size(); ++i) {
            std::copy_n(cands[i].data(), 9, arr.mut_ptr<double>() + 9 * i);
        }
        out.push_back(std::move(arr));
        return out;
    }

    const auto opt = make_usac_options(threshold, confidence, max_iterations, method, sampler, seed);
    const auto res = slimcv::calib3d::find_essential_matrix_5pt(
        p1_vals.data(), p2_vals.data(), n, K1_ptr, K2_ptr, opt);

    WasmArray E_arr = WasmArray::create<double>({3, 3});
    if (res.success && res.model.size() == 9) {
        std::copy_n(res.model.data(), 9, E_arr.mut_ptr<double>());
    } else {
        std::fill_n(E_arr.mut_ptr<double>(), 9, std::numeric_limits<double>::quiet_NaN());
    }
    WasmArray mask(WasmDType::Bool, {n});
    auto* mptr = mask.mut_ptr<std::uint8_t>();
    if (res.success && res.inliers.size() == n) {
        for (std::size_t i = 0; i < n; ++i) mptr[i] = res.inliers[i] ? 1 : 0;
    } else {
        std::fill_n(mptr, n, std::uint8_t{0});
    }
    out.push_back(std::move(E_arr));
    out.push_back(std::move(mask));
    return out;
}

std::vector<WasmArray> calib3d_find_fundamental_matrix_7pt(
    std::uintptr_t p1_ptr, int p1_dt, const std::vector<double>& p1_sh,
    std::uintptr_t p2_ptr, int p2_dt, const std::vector<double>& p2_sh,
    double threshold, double confidence, double max_iterations,
    const std::string& method, const std::string& sampler, double seed,
    bool return_all_candidates) {
    const auto p1v = WasmInputView::from_wasm_heap(p1_ptr, p1_dt, p1_sh);
    const auto p2v = WasmInputView::from_wasm_heap(p2_ptr, p2_dt, p2_sh);
    require_nxk(p1v, 2, "pts1");
    require_nxk(p2v, 2, "pts2");
    if (p1v.shape[0] != p2v.shape[0]) {
        throw std::invalid_argument("pts1 and pts2 must have the same number of points");
    }
    const std::size_t n = p1v.shape[0];
    const auto p1_vals = view_as_const<double>(p1v);
    const auto p2_vals = view_as_const<double>(p2v);

    std::vector<WasmArray> out;
    if (return_all_candidates) {
        if (n < 7) throw std::invalid_argument("At least 7 point pairs required");
        const auto cands = slimcv::calib3d::fundamental_7pt_minimal(p1_vals.data(), p2_vals.data());
        WasmArray arr = WasmArray::create<double>({cands.size(), std::size_t{3}, std::size_t{3}});
        for (std::size_t i = 0; i < cands.size(); ++i) {
            std::copy_n(cands[i].data(), 9, arr.mut_ptr<double>() + 9 * i);
        }
        out.push_back(std::move(arr));
        return out;
    }

    const auto opt = make_usac_options(threshold, confidence, max_iterations, method, sampler, seed);
    const auto res = slimcv::calib3d::find_fundamental_matrix_7pt(p1_vals.data(), p2_vals.data(), n, opt);

    WasmArray F_arr = WasmArray::create<double>({3, 3});
    if (res.success && res.model.size() == 9) {
        std::copy_n(res.model.data(), 9, F_arr.mut_ptr<double>());
    } else {
        std::fill_n(F_arr.mut_ptr<double>(), 9, std::numeric_limits<double>::quiet_NaN());
    }
    WasmArray mask(WasmDType::Bool, {n});
    auto* mptr = mask.mut_ptr<std::uint8_t>();
    if (res.success && res.inliers.size() == n) {
        for (std::size_t i = 0; i < n; ++i) mptr[i] = res.inliers[i] ? 1 : 0;
    } else {
        std::fill_n(mptr, n, std::uint8_t{0});
    }
    out.push_back(std::move(F_arr));
    out.push_back(std::move(mask));
    return out;
}

std::vector<WasmArray> calib3d_recover_pose(
    std::uintptr_t e_ptr, int e_dt, const std::vector<double>& e_sh,
    std::uintptr_t p1_ptr, int p1_dt, const std::vector<double>& p1_sh,
    std::uintptr_t p2_ptr, int p2_dt, const std::vector<double>& p2_sh,
    std::uintptr_t k1_ptr, int k1_dt, const std::vector<double>& k1_sh, bool has_k1,
    std::uintptr_t k2_ptr, int k2_dt, const std::vector<double>& k2_sh, bool has_k2,
    std::uintptr_t m_ptr, int m_dt, const std::vector<double>& m_sh, bool has_mask,
    double distance_thresh) {
    const auto ev = WasmInputView::from_wasm_heap(e_ptr, e_dt, e_sh);
    const auto p1v = WasmInputView::from_wasm_heap(p1_ptr, p1_dt, p1_sh);
    const auto p2v = WasmInputView::from_wasm_heap(p2_ptr, p2_dt, p2_sh);
    require_3x3(ev, "E");
    require_nxk(p1v, 2, "pts1");
    require_nxk(p2v, 2, "pts2");
    if (p1v.shape[0] != p2v.shape[0]) {
        throw std::invalid_argument("pts1 and pts2 must have matching lengths");
    }
    const std::size_t n = p1v.shape[0];

    double K1_buf[9]{}, K2_buf[9]{};
    const double* K1_ptr = nullptr;
    const double* K2_ptr = nullptr;
    if (has_k1) {
        const auto k1v = WasmInputView::from_wasm_heap(k1_ptr, k1_dt, k1_sh);
        require_3x3(k1v, "K1");
        std::copy_n(view_as_const<double>(k1v).data(), 9, K1_buf);
        K1_ptr = K1_buf;
    }
    if (has_k2) {
        const auto k2v = WasmInputView::from_wasm_heap(k2_ptr, k2_dt, k2_sh);
        require_3x3(k2v, "K2");
        std::copy_n(view_as_const<double>(k2v).data(), 9, K2_buf);
        K2_ptr = K2_buf;
    }

    std::vector<std::uint8_t> in_mask;
    const std::uint8_t* in_mask_ptr = nullptr;
    if (has_mask) {
        const auto mv = WasmInputView::from_wasm_heap(m_ptr, m_dt, m_sh);
        if (mv.n != n) throw std::invalid_argument("mask length must match N");
        const auto m_vals = view_as_const<double>(mv);
        in_mask.resize(n);
        for (std::size_t i = 0; i < n; ++i) in_mask[i] = (m_vals[i] != 0.0) ? 1 : 0;
        in_mask_ptr = in_mask.data();
    }

    const auto res = slimcv::calib3d::recover_pose(
        view_as_const<double>(ev).data(),
        view_as_const<double>(p1v).data(),
        view_as_const<double>(p2v).data(),
        n, K1_ptr, K2_ptr, in_mask_ptr, distance_thresh);
    if (!res.success) {
        throw std::runtime_error("recover_pose failed");
    }

    WasmArray cnt_arr = WasmArray::from_vector<double>({static_cast<double>(res.inlier_count)}, {1});
    WasmArray R_arr = WasmArray::create<double>({3, 3});
    WasmArray t_arr = WasmArray::create<double>({3});
    std::copy_n(res.R.data(), 9, R_arr.mut_ptr<double>());
    std::copy_n(res.t.data(), 3, t_arr.mut_ptr<double>());
    WasmArray mask_out(WasmDType::Bool, {n});
    auto* mptr = mask_out.mut_ptr<std::uint8_t>();
    for (std::size_t i = 0; i < n; ++i) mptr[i] = res.mask[i] ? 1 : 0;

    std::vector<WasmArray> out;
    out.push_back(std::move(cnt_arr));
    out.push_back(std::move(R_arr));
    out.push_back(std::move(t_arr));
    out.push_back(std::move(mask_out));
    return out;
}

std::vector<WasmArray> calib3d_solve_pnp_p3p(
    std::uintptr_t obj_ptr, int obj_dt, const std::vector<double>& obj_sh,
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    std::uintptr_t k_ptr, int k_dt, const std::vector<double>& k_sh,
    std::uintptr_t dist_ptr, int dist_dt, const std::vector<double>& dist_sh, bool has_dist,
    const std::string& model_str, bool use_ransac,
    double threshold, double confidence, double max_iterations,
    const std::string& method, const std::string& sampler, double seed,
    bool return_all_candidates) {
    const auto model = slimcv::calib3d::parse_distortion_model(model_str);
    const auto ov = WasmInputView::from_wasm_heap(obj_ptr, obj_dt, obj_sh);
    const auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    const auto kv = WasmInputView::from_wasm_heap(k_ptr, k_dt, k_sh);
    require_nxk(ov, 3, "object_points");
    require_nxk(iv, 2, "image_points");
    require_3x3(kv, "K");
    if (ov.shape[0] != iv.shape[0] || ov.shape[0] < 3) {
        throw std::invalid_argument("object_points and image_points must have matching length N >= 3");
    }
    const std::size_t n = ov.shape[0];
    const auto o_vals = view_as_const<double>(ov);
    const auto i_vals = view_as_const<double>(iv);
    const auto k_vals = view_as_const<double>(kv);
    const auto dist = parse_optional_dist(dist_ptr, dist_dt, dist_sh, has_dist);

    std::vector<WasmArray> out;
    if (return_all_candidates) {
        std::vector<double> norm_pts(6);
        slimcv::calib3d::undistort_points(i_vals.data(), 3, k_vals.data(), dist, model, norm_pts.data());
        const auto cands = slimcv::calib3d::pnp_p3p_minimal(o_vals.data(), norm_pts.data(), nullptr);
        WasmArray rvecs = WasmArray::create<double>({cands.size(), std::size_t{3}});
        WasmArray tvecs = WasmArray::create<double>({cands.size(), std::size_t{3}});
        for (std::size_t i = 0; i < cands.size(); ++i) {
            slimcv::lie::so3_log(cands[i].R.data(), rvecs.mut_ptr<double>() + 3 * i);
            std::copy_n(cands[i].t.data(), 3, tvecs.mut_ptr<double>() + 3 * i);
        }
        out.push_back(std::move(rvecs));
        out.push_back(std::move(tvecs));
        return out;
    }

    const auto opt = make_usac_options(threshold, confidence, max_iterations, method, sampler, seed);
    const auto res = slimcv::calib3d::solve_pnp_p3p(
        o_vals.data(), i_vals.data(), n, k_vals.data(), dist, model, use_ransac, opt);
    if (!res.success) {
        throw std::runtime_error("solve_pnp_p3p failed");
    }

    WasmArray rvec = WasmArray::create<double>({3});
    WasmArray tvec = WasmArray::create<double>({3});
    std::copy_n(res.rvec.data(), 3, rvec.mut_ptr<double>());
    std::copy_n(res.tvec.data(), 3, tvec.mut_ptr<double>());
    WasmArray mask(WasmDType::Bool, {n});
    auto* mptr = mask.mut_ptr<std::uint8_t>();
    for (std::size_t i = 0; i < n; ++i) mptr[i] = res.inliers[i] ? 1 : 0;

    out.push_back(std::move(rvec));
    out.push_back(std::move(tvec));
    out.push_back(std::move(mask));
    return out;
}

std::vector<WasmArray> calib3d_solve_pnp_sqpnp(
    std::uintptr_t obj_ptr, int obj_dt, const std::vector<double>& obj_sh,
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    std::uintptr_t k_ptr, int k_dt, const std::vector<double>& k_sh,
    std::uintptr_t dist_ptr, int dist_dt, const std::vector<double>& dist_sh, bool has_dist,
    std::uintptr_t w_ptr, int w_dt, const std::vector<double>& w_sh, bool has_weights,
    const std::string& model_str) {
    const auto model = slimcv::calib3d::parse_distortion_model(model_str);
    const auto ov = WasmInputView::from_wasm_heap(obj_ptr, obj_dt, obj_sh);
    const auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    const auto kv = WasmInputView::from_wasm_heap(k_ptr, k_dt, k_sh);
    require_nxk(ov, 3, "object_points");
    require_nxk(iv, 2, "image_points");
    require_3x3(kv, "K");
    if (ov.shape[0] != iv.shape[0] || ov.shape[0] < 3) {
        throw std::invalid_argument("object_points and image_points must have matching length N >= 3");
    }
    const std::size_t n = ov.shape[0];
    const auto dist = parse_optional_dist(dist_ptr, dist_dt, dist_sh, has_dist);

    std::vector<double> w_vec;
    const double* w_raw = nullptr;
    if (has_weights) {
        const auto wv = WasmInputView::from_wasm_heap(w_ptr, w_dt, w_sh);
        if (wv.n != n) throw std::invalid_argument("weights length must match N");
        const auto w_vals = view_as_const<double>(wv);
        w_vec.assign(w_vals.begin(), w_vals.end());
        w_raw = w_vec.data();
    }

    const auto res = slimcv::calib3d::solve_pnp_sqpnp(
        view_as_const<double>(ov).data(),
        view_as_const<double>(iv).data(),
        n, view_as_const<double>(kv).data(), dist, model, w_raw);
    if (!res.success) {
        throw std::runtime_error("solve_pnp_sqpnp failed");
    }

    WasmArray rvec = WasmArray::create<double>({3});
    WasmArray tvec = WasmArray::create<double>({3});
    std::copy_n(res.rvec.data(), 3, rvec.mut_ptr<double>());
    std::copy_n(res.tvec.data(), 3, tvec.mut_ptr<double>());
    std::vector<WasmArray> out;
    out.push_back(std::move(rvec));
    out.push_back(std::move(tvec));
    return out;
}

WasmArray calib3d_triangulate_points(
    std::uintptr_t p1m_ptr, int p1m_dt, const std::vector<double>& p1m_sh,
    std::uintptr_t p2m_ptr, int p2m_dt, const std::vector<double>& p2m_sh,
    std::uintptr_t pt1_ptr, int pt1_dt, const std::vector<double>& pt1_sh,
    std::uintptr_t pt2_ptr, int pt2_dt, const std::vector<double>& pt2_sh) {
    const auto p1m = WasmInputView::from_wasm_heap(p1m_ptr, p1m_dt, p1m_sh);
    const auto p2m = WasmInputView::from_wasm_heap(p2m_ptr, p2m_dt, p2m_sh);
    const auto pt1 = WasmInputView::from_wasm_heap(pt1_ptr, pt1_dt, pt1_sh);
    const auto pt2 = WasmInputView::from_wasm_heap(pt2_ptr, pt2_dt, pt2_sh);
    require_3x4(p1m, "P1");
    require_3x4(p2m, "P2");
    require_nxk(pt1, 2, "pts1");
    require_nxk(pt2, 2, "pts2");
    if (pt1.shape[0] != pt2.shape[0]) {
        throw std::invalid_argument("pts1 and pts2 must have matching lengths");
    }
    const std::size_t n = pt1.shape[0];
    WasmArray out = WasmArray::create<double>({n, std::size_t{3}});
    if (!slimcv::calib3d::triangulate_points(
            view_as_const<double>(p1m).data(),
            view_as_const<double>(p2m).data(),
            view_as_const<double>(pt1).data(),
            view_as_const<double>(pt2).data(),
            n, out.mut_ptr<double>())) {
        throw std::runtime_error("triangulate_points failed");
    }
    return out;
}

WasmArray calib3d_triangulate_points_nview(
    std::uintptr_t ps_ptr, int ps_dt, const std::vector<double>& ps_sh,
    std::uintptr_t pts_ptr, int pts_dt, const std::vector<double>& pts_sh,
    std::uintptr_t w_ptr, int w_dt, const std::vector<double>& w_sh, bool has_weights) {
    const auto psv = WasmInputView::from_wasm_heap(ps_ptr, ps_dt, ps_sh);
    const auto ptsv = WasmInputView::from_wasm_heap(pts_ptr, pts_dt, pts_sh);
    if (psv.shape.size() != 3 || psv.shape[1] != 3 || psv.shape[2] != 4 || psv.shape[0] < 2) {
        throw std::invalid_argument("Ps must have shape (M, 3, 4) with M >= 2");
    }
    const std::size_t m = psv.shape[0];
    if (ptsv.shape.size() != 3 || ptsv.shape[0] != m || ptsv.shape[2] != 2) {
        throw std::invalid_argument("points must have shape (M, N, 2)");
    }
    const std::size_t n = ptsv.shape[1];

    std::vector<double> w_vec;
    const double* w_raw = nullptr;
    if (has_weights) {
        const auto wv = WasmInputView::from_wasm_heap(w_ptr, w_dt, w_sh);
        if (wv.shape.size() != 2 || wv.shape[0] != m || wv.shape[1] != n) {
            throw std::invalid_argument("weights must have shape (M, N)");
        }
        const auto w_vals = view_as_const<double>(wv);
        w_vec.assign(w_vals.begin(), w_vals.end());
        w_raw = w_vec.data();
    }

    WasmArray out = WasmArray::create<double>({n, std::size_t{3}});
    if (!slimcv::calib3d::triangulate_points_nview(
            view_as_const<double>(psv).data(),
            view_as_const<double>(ptsv).data(),
            m, n, out.mut_ptr<double>(), w_raw)) {
        throw std::runtime_error("triangulate_points_nview failed");
    }
    return out;
}

WasmArray calib3d_so3_exp(std::uintptr_t ptr, int dt, const std::vector<double>& sh) {
    const auto v = WasmInputView::from_wasm_heap(ptr, dt, sh);
    if (v.dtype == WasmDType::Float32) {
        return lie_map_1<float>(v, {3}, {3, 3}, 3, 9, [](const float* s, float* d) {
            slimcv::lie::so3_exp(s, d);
        });
    }
    return lie_map_1<double>(v, {3}, {3, 3}, 3, 9, [](const double* s, double* d) {
        slimcv::lie::so3_exp(s, d);
    });
}

WasmArray calib3d_so3_log(std::uintptr_t ptr, int dt, const std::vector<double>& sh) {
    const auto v = WasmInputView::from_wasm_heap(ptr, dt, sh);
    if (v.dtype == WasmDType::Float32) {
        return lie_map_1<float>(v, {3, 3}, {3}, 9, 3, [](const float* s, float* d) {
            slimcv::lie::so3_log(s, d);
        });
    }
    return lie_map_1<double>(v, {3, 3}, {3}, 9, 3, [](const double* s, double* d) {
        slimcv::lie::so3_log(s, d);
    });
}

WasmArray calib3d_se3_exp(std::uintptr_t ptr, int dt, const std::vector<double>& sh) {
    const auto v = WasmInputView::from_wasm_heap(ptr, dt, sh);
    if (v.dtype == WasmDType::Float32) {
        return lie_map_1<float>(v, {6}, {4, 4}, 6, 16, [](const float* s, float* d) {
            slimcv::lie::se3_exp(s, d);
        });
    }
    return lie_map_1<double>(v, {6}, {4, 4}, 6, 16, [](const double* s, double* d) {
        slimcv::lie::se3_exp(s, d);
    });
}

WasmArray calib3d_se3_log(std::uintptr_t ptr, int dt, const std::vector<double>& sh) {
    const auto v = WasmInputView::from_wasm_heap(ptr, dt, sh);
    if (v.dtype == WasmDType::Float32) {
        return lie_map_1<float>(v, {4, 4}, {6}, 16, 6, [](const float* s, float* d) {
            slimcv::lie::se3_log(s, d);
        });
    }
    return lie_map_1<double>(v, {4, 4}, {6}, 16, 6, [](const double* s, double* d) {
        slimcv::lie::se3_log(s, d);
    });
}

}  // namespace slimcv::wasm::calib3d

EMSCRIPTEN_BINDINGS(slimcv_calib3d) {
    using namespace emscripten;
    using namespace slimcv::wasm::calib3d;

    function("calib3d_project_points", &calib3d_project_points);
    function("calib3d_undistort_points", &calib3d_undistort_points);
    function("calib3d_init_undistort_rectify_map", &calib3d_init_undistort_rectify_map);
    function("calib3d_undistort_image", &calib3d_undistort_image);
    function("calib3d_calibrate_camera", &calib3d_calibrate_camera);
    function("calib3d_find_essential_matrix_5pt", &calib3d_find_essential_matrix_5pt);
    function("calib3d_find_fundamental_matrix_7pt", &calib3d_find_fundamental_matrix_7pt);
    function("calib3d_recover_pose", &calib3d_recover_pose);
    function("calib3d_solve_pnp_p3p", &calib3d_solve_pnp_p3p);
    function("calib3d_solve_pnp_sqpnp", &calib3d_solve_pnp_sqpnp);
    function("calib3d_triangulate_points", &calib3d_triangulate_points);
    function("calib3d_triangulate_points_nview", &calib3d_triangulate_points_nview);
    function("calib3d_so3_exp", &calib3d_so3_exp);
    function("calib3d_so3_log", &calib3d_so3_log);
    function("calib3d_se3_exp", &calib3d_se3_exp);
    function("calib3d_se3_log", &calib3d_se3_log);
}
