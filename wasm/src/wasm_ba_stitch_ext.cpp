#include "wasm_ndarray.hpp"
#include "slimcv/calib3d_ba.hpp"
#include "slimcv/stitch_panorama.hpp"

#include <emscripten/bind.h>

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

namespace slimcv::wasm::ba_stitch_ext {

namespace {

std::string to_lower_ascii(std::string s) {
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

slimcv::GaussianBorder parse_remap_border(const std::string& mode) {
    const std::string key = to_lower_ascii(mode);
    if (key == "constant") return slimcv::GaussianBorder::constant;
    if (key == "nearest" || key == "edge") return slimcv::GaussianBorder::nearest;
    if (key == "reflect" || key == "grid-mirror") return slimcv::GaussianBorder::reflect;
    if (key == "mirror") return slimcv::GaussianBorder::mirror;
    if (key == "wrap") return slimcv::GaussianBorder::wrap;
    throw std::invalid_argument("Unsupported boundary mode: " + mode);
}

slimcv::RemapOrder parse_remap_order(const std::string& order) {
    const std::string key = to_lower_ascii(order);
    if (key == "nearest" || key == "0") return slimcv::RemapOrder::nearest;
    if (key == "linear" || key == "bilinear" || key == "1") return slimcv::RemapOrder::linear;
    if (key == "quadratic" || key == "2") return slimcv::RemapOrder::quadratic;
    if (key == "cubic" || key == "bicubic" || key == "3") return slimcv::RemapOrder::cubic;
    if (key == "quartic" || key == "4") return slimcv::RemapOrder::quartic;
    if (key == "quintic" || key == "5") return slimcv::RemapOrder::quintic;
    if (key == "lanczos" || key == "lanczos3" || key == "6") return slimcv::RemapOrder::lanczos;
    throw std::invalid_argument("Unsupported remap order: " + order);
}

struct BundleAdjustWasmResult {
    WasmArray rvecs;
    WasmArray tvecs;
    WasmArray K;
    WasmArray dist_coeffs;
    WasmArray points_3d;
    double initial_rmse = 0.0;
    double final_rmse = 0.0;
    int iterations = 0;
    bool converged = false;
};

BundleAdjustWasmResult calib3d_bundle_adjust(
    std::uintptr_t rvecs_ptr, int rvecs_dt, const std::vector<double>& rvecs_sh,
    std::uintptr_t tvecs_ptr, int tvecs_dt, const std::vector<double>& tvecs_sh,
    std::uintptr_t k_ptr, int k_dt, const std::vector<double>& k_sh,
    std::uintptr_t dist_ptr, int dist_dt, const std::vector<double>& dist_sh,
    std::uintptr_t pts_ptr, int pts_dt, const std::vector<double>& pts_sh,
    std::uintptr_t cam_idx_ptr, int cam_idx_dt, const std::vector<double>& cam_idx_sh,
    std::uintptr_t pt_idx_ptr, int pt_idx_dt, const std::vector<double>& pt_idx_sh,
    std::uintptr_t uv_ptr, int uv_dt, const std::vector<double>& uv_sh,
    const std::string& model_str,
    int fixed_cams,
    bool optimize_intrinsics,
    bool optimize_distortion,
    const std::string& loss_str,
    double f_scale,
    int max_iters) {
    if (max_iters < 0) {
        throw std::invalid_argument("max_iters must be non-negative");
    }
    const auto model = slimcv::calib3d::parse_distortion_model(model_str);
    const auto loss = slimcv::optimize::parse_robust_loss(to_lower_ascii(loss_str));

    const auto rv = WasmInputView::from_wasm_heap(rvecs_ptr, rvecs_dt, rvecs_sh);
    const auto tv = WasmInputView::from_wasm_heap(tvecs_ptr, tvecs_dt, tvecs_sh);
    if (rv.shape.size() != 2 || rv.shape[1] != 3 ||
        tv.shape.size() != 2 || tv.shape[1] != 3 || tv.shape[0] != rv.shape[0]) {
        throw std::invalid_argument("rvecs and tvecs must have matching shape (N_cams, 3)");
    }
    const std::size_t n_cams = rv.shape[0];
    const auto rvecs = copy_cast_real<double>(rv.ptr, rv.n, rv.dtype);
    const auto tvecs = copy_cast_real<double>(tv.ptr, tv.n, tv.dtype);

    const auto kv = WasmInputView::from_wasm_heap(k_ptr, k_dt, k_sh);
    const auto k_vals = copy_cast_real<double>(kv.ptr, kv.n, kv.dtype);
    double K_mat[9]{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    bool k_was_vec4 = false;
    if (kv.shape.size() == 2 && kv.shape[0] == 3 && kv.shape[1] == 3) {
        std::copy_n(k_vals.data(), 9, K_mat);
    } else if (kv.shape.size() == 1 && kv.shape[0] == 4) {
        k_was_vec4 = true;
        K_mat[0] = k_vals[0];
        K_mat[4] = k_vals[1];
        K_mat[2] = k_vals[2];
        K_mat[5] = k_vals[3];
    } else {
        throw std::invalid_argument("K must have shape (3, 3) or (4,)");
    }

    std::vector<double> dist_vec;
    if (dist_ptr == 0 || dist_sh.empty()) {
        if (optimize_distortion) {
            dist_vec.assign(model == slimcv::calib3d::DistortionModel::fisheye ? 4 : 5, 0.0);
        }
    } else {
        const auto dv = WasmInputView::from_wasm_heap(dist_ptr, dist_dt, dist_sh);
        if (dv.n == 0 && optimize_distortion) {
            dist_vec.assign(model == slimcv::calib3d::DistortionModel::fisheye ? 4 : 5, 0.0);
        } else {
            dist_vec = copy_cast_real<double>(dv.ptr, dv.n, dv.dtype);
        }
    }

    const auto pv = WasmInputView::from_wasm_heap(pts_ptr, pts_dt, pts_sh);
    if (pv.shape.size() != 2 || pv.shape[1] != 3) {
        throw std::invalid_argument("points_3d must have shape (N_pts, 3)");
    }
    const std::size_t n_pts = pv.shape[0];
    const auto pts3d = copy_cast_real<double>(pv.ptr, pv.n, pv.dtype);

    const auto civ = WasmInputView::from_wasm_heap(cam_idx_ptr, cam_idx_dt, cam_idx_sh);
    const auto piv = WasmInputView::from_wasm_heap(pt_idx_ptr, pt_idx_dt, pt_idx_sh);
    const auto uvv = WasmInputView::from_wasm_heap(uv_ptr, uv_dt, uv_sh);
    if (civ.shape.size() != 1 || piv.shape.size() != 1 || civ.shape[0] != piv.shape[0]) {
        throw std::invalid_argument("obs_cam_idx and obs_pt_idx must be 1D arrays of equal length");
    }
    const std::size_t n_obs = civ.shape[0];
    if (uvv.shape.size() != 2 || uvv.shape[0] != n_obs || uvv.shape[1] != 2) {
        throw std::invalid_argument("obs_uv must have shape (N_obs, 2)");
    }

    const auto cam_idx_d = copy_cast_real<double>(civ.ptr, civ.n, civ.dtype);
    const auto pt_idx_d = copy_cast_real<double>(piv.ptr, piv.n, piv.dtype);
    const auto obs_uv = copy_cast_real<double>(uvv.ptr, uvv.n, uvv.dtype);

    std::vector<int> obs_cam_idx(n_obs);
    std::vector<int> obs_pt_idx(n_obs);
    for (std::size_t k = 0; k < n_obs; ++k) {
        const auto c = static_cast<std::ptrdiff_t>(std::llround(cam_idx_d[k]));
        const auto p = static_cast<std::ptrdiff_t>(std::llround(pt_idx_d[k]));
        if (c < 0 || static_cast<std::size_t>(c) >= n_cams) {
            throw std::invalid_argument("obs_cam_idx out of bounds");
        }
        if (p < 0 || static_cast<std::size_t>(p) >= n_pts) {
            throw std::invalid_argument("obs_pt_idx out of bounds");
        }
        obs_cam_idx[k] = static_cast<int>(c);
        obs_pt_idx[k] = static_cast<int>(p);
    }

    slimcv::calib3d::BundleAdjustOptions opts;
    opts.model = model;
    opts.fixed_cams = fixed_cams;
    opts.optimize_intrinsics = optimize_intrinsics;
    opts.optimize_distortion = optimize_distortion;
    opts.loss = loss;
    opts.f_scale = f_scale;
    opts.max_iters = static_cast<std::size_t>(max_iters);

    const auto res = slimcv::calib3d::bundle_adjust(
        n_cams, n_pts, rvecs.data(), tvecs.data(), K_mat, dist_vec,
        pts3d.data(), n_obs, obs_cam_idx.data(), obs_pt_idx.data(), obs_uv.data(), opts);

    BundleAdjustWasmResult out;
    out.rvecs = WasmArray::from_vector(res.rvecs, {n_cams, std::size_t{3}});
    out.tvecs = WasmArray::from_vector(res.tvecs, {n_cams, std::size_t{3}});
    if (k_was_vec4) {
        out.K = WasmArray::from_vector<double>({res.K[0], res.K[4], res.K[2], res.K[5]}, {std::size_t{4}});
    } else {
        out.K = WasmArray::create<double>({std::size_t{3}, std::size_t{3}});
        std::copy_n(res.K.data(), 9, out.K.mut_ptr<double>());
    }
    out.dist_coeffs = WasmArray::from_vector(res.dist_coeffs, {res.dist_coeffs.size()});
    out.points_3d = WasmArray::from_vector(res.points_3d, {n_pts, std::size_t{3}});
    out.initial_rmse = res.initial_rmse;
    out.final_rmse = res.final_rmse;
    out.iterations = static_cast<int>(res.iterations);
    out.converged = res.converged;
    return out;
}

template <bool IsSpherical>
WasmArray warp_cyl_or_sph_wasm(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    double focal_length,
    bool has_center, double cx_in, double cy_in,
    const std::string& order_str,
    const std::string& mode_str,
    double cval) {
    if (!std::isfinite(focal_length) || focal_length <= 0.0) {
        throw std::invalid_argument("focal_length must be positive and finite");
    }
    const auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    if (iv.shape.size() != 2 && iv.shape.size() != 3) {
        throw std::invalid_argument("image must be 2D (H, W) or 3D (H, W, C)");
    }
    const std::size_t h = iv.shape[0];
    const std::size_t w = iv.shape[1];
    const std::size_t ch = (iv.shape.size() == 3) ? iv.shape[2] : 1;
    if (h == 0 || w == 0 || ch == 0) {
        throw std::invalid_argument("image dimensions and channels must be non-empty");
    }

    const double cx = has_center ? cx_in : 0.5 * static_cast<double>(w - 1);
    const double cy = has_center ? cy_in : 0.5 * static_cast<double>(h - 1);
    if (!std::isfinite(cx) || !std::isfinite(cy)) {
        throw std::invalid_argument("center coordinates must be finite");
    }

    slimcv::RemapOptions ropts;
    ropts.order = parse_remap_order(order_str);
    ropts.border = parse_remap_border(mode_str);
    ropts.cval = cval;

    const bool native_img = (iv.dtype == WasmDType::UInt8 ||
                             iv.dtype == WasmDType::Float32 ||
                             iv.dtype == WasmDType::Float64);
    const WasmDType out_dt = native_img ? iv.dtype : WasmDType::Float64;
    WasmArray out(out_dt, iv.shape);

    std::vector<double> img_f64;
    const void* src_ptr = iv.ptr;
    const slimcv::PixelType pt = to_pixel_type(out_dt);
    if (!native_img) {
        img_f64 = copy_cast_real<double>(iv.ptr, iv.n, iv.dtype);
        src_ptr = img_f64.data();
    }

    bool ok = false;
    if constexpr (IsSpherical) {
        ok = slimcv::spherical_warp_into(
            src_ptr, out.bytes.data(), pt, h, w, ch, focal_length, cx, cy, ropts);
    } else {
        ok = slimcv::cylindrical_warp_into(
            src_ptr, out.bytes.data(), pt, h, w, ch, focal_length, cx, cy, ropts);
    }
    if (!ok) {
        throw std::runtime_error(IsSpherical ? "spherical_warp failed" : "cylindrical_warp failed");
    }
    return out;
}

WasmArray transform_cylindrical_warp(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    double focal_length,
    bool has_center, double cx, double cy,
    const std::string& order_str,
    const std::string& mode_str,
    double cval) {
    return warp_cyl_or_sph_wasm<false>(
        img_ptr, img_dt, img_sh, focal_length, has_center, cx, cy, order_str, mode_str, cval);
}

WasmArray transform_spherical_warp(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    double focal_length,
    bool has_center, double cx, double cy,
    const std::string& order_str,
    const std::string& mode_str,
    double cval) {
    return warp_cyl_or_sph_wasm<true>(
        img_ptr, img_dt, img_sh, focal_length, has_center, cx, cy, order_str, mode_str, cval);
}

WasmArray transform_stitch_panorama(
    std::uintptr_t imgs_ptr, int imgs_dt, const std::vector<double>& imgs_sh,
    double focal_length,
    const std::string& projection_str,
    int blend_levels,
    bool gain_comp,
    const std::string& seam_method_str) {
    const auto sv = WasmInputView::from_wasm_heap(imgs_ptr, imgs_dt, imgs_sh);
    if (sv.shape.size() != 3 && sv.shape.size() != 4) {
        throw std::invalid_argument("stitch_panorama expects stacked (N, H, W) or (N, H, W, C) images");
    }
    const std::size_t n_imgs = sv.shape[0];
    const std::size_t h = sv.shape[1];
    const std::size_t w = sv.shape[2];
    const std::size_t ch = (sv.shape.size() == 4) ? sv.shape[3] : 1;
    if (n_imgs == 0 || h == 0 || w == 0 || ch == 0) {
        throw std::invalid_argument("stitch_panorama requires non-empty images");
    }

    slimcv::StitchPanoramaOptions opts;
    opts.focal_length = (focal_length > 0.0 && std::isfinite(focal_length)) ? focal_length : 0.0;
    opts.projection = slimcv::parse_panorama_projection(projection_str);
    opts.blend_levels = blend_levels;
    opts.gain_comp = gain_comp;
    opts.seam_method = slimcv::parse_panorama_seam_method(seam_method_str);

    const std::vector<double> all_f64 = copy_cast_real<double>(sv.ptr, sv.n, sv.dtype);
    double global_min = std::numeric_limits<double>::infinity();
    double global_max = -std::numeric_limits<double>::infinity();
    for (double v : all_f64) {
        if (!std::isfinite(v)) {
            throw std::invalid_argument("stitch_panorama images must contain only finite values");
        }
        if (v < global_min) global_min = v;
        if (v > global_max) global_max = v;
    }

    const std::size_t slice_elems = h * w * ch;
    std::vector<slimcv::StitchImageView> views(n_imgs);
    for (std::size_t i = 0; i < n_imgs; ++i) {
        views[i] = slimcv::StitchImageView{all_f64.data() + i * slice_elems, h, w, ch};
    }

    const auto res = slimcv::stitch_panorama(views, opts);
    if (!res.success) {
        throw std::runtime_error("stitch_panorama failed");
    }

    std::vector<std::size_t> out_sh = (sv.shape.size() == 4)
        ? std::vector<std::size_t>{res.height, res.width, res.channels}
        : std::vector<std::size_t>{res.height, res.width};

    const double lo = std::min(0.0, global_min);
    const double hi = std::max(0.0, global_max);

    if (sv.dtype == WasmDType::UInt8) {
        WasmArray out = WasmArray::create<std::uint8_t>(out_sh);
        auto* dst = out.mut_ptr<std::uint8_t>();
        for (std::size_t i = 0; i < res.image.size(); ++i) {
            dst[i] = static_cast<std::uint8_t>(std::clamp(std::llround(res.image[i]), 0LL, 255LL));
        }
        return out;
    }
    if (sv.dtype == WasmDType::Float32) {
        WasmArray out = WasmArray::create<float>(out_sh);
        auto* dst = out.mut_ptr<float>();
        for (std::size_t i = 0; i < res.image.size(); ++i) {
            dst[i] = static_cast<float>(std::clamp(res.image[i], lo, hi));
        }
        return out;
    }
    WasmArray out = WasmArray::create<double>(out_sh);
    auto* dst = out.mut_ptr<double>();
    for (std::size_t i = 0; i < res.image.size(); ++i) {
        dst[i] = std::clamp(res.image[i], lo, hi);
    }
    return out;
}

}  // namespace

}  // namespace slimcv::wasm::ba_stitch_ext

EMSCRIPTEN_BINDINGS(slimcv_ba_stitch_ext) {
    using namespace emscripten;
    using namespace slimcv::wasm::ba_stitch_ext;

    value_object<BundleAdjustWasmResult>("calib3d_BundleAdjustResult")
        .field("rvecs", &BundleAdjustWasmResult::rvecs)
        .field("tvecs", &BundleAdjustWasmResult::tvecs)
        .field("K", &BundleAdjustWasmResult::K)
        .field("dist_coeffs", &BundleAdjustWasmResult::dist_coeffs)
        .field("points_3d", &BundleAdjustWasmResult::points_3d)
        .field("initial_rmse", &BundleAdjustWasmResult::initial_rmse)
        .field("final_rmse", &BundleAdjustWasmResult::final_rmse)
        .field("iterations", &BundleAdjustWasmResult::iterations)
        .field("converged", &BundleAdjustWasmResult::converged);

    function("calib3d_bundle_adjust", &calib3d_bundle_adjust);
    function("transform_cylindrical_warp", &transform_cylindrical_warp);
    function("transform_spherical_warp", &transform_spherical_warp);
    function("transform_stitch_panorama", &transform_stitch_panorama);
}
