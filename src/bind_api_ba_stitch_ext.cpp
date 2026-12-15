#include "bind_api_common.hpp"
#include "bind_pixel_type.hpp"
#include "slimcv/calib3d_ba.hpp"
#include "slimcv/stitch_panorama.hpp"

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

b::array native_contiguous(nb::handle obj) {
    auto a = b::as_array(obj);
    b::check_array_storage_with_buffers(a);
    if (!b::is_native_byteorder(a.dtype())) {
        a = nb::cast<b::array>(a.attr("astype")(a.dtype().attr("newbyteorder")("=")));
    }
    return b::prepare_aligned_c_array(a, true, "unable to prepare contiguous array");
}

slimcv::GaussianBorder parse_remap_border(const std::string& mode) {
    const std::string key = to_lower_ascii(mode);
    if (key == "constant") return slimcv::GaussianBorder::constant;
    if (key == "nearest" || key == "edge") return slimcv::GaussianBorder::nearest;
    if (key == "reflect" || key == "grid-mirror") return slimcv::GaussianBorder::reflect;
    if (key == "mirror") return slimcv::GaussianBorder::mirror;
    if (key == "wrap") return slimcv::GaussianBorder::wrap;
    throw nb::value_error(("unsupported boundary mode: '" + mode + "'").c_str());
}

slimcv::RemapOrder parse_remap_order(nb::handle order_obj) {
    if (PyIndex_Check(order_obj.ptr()) &&
        (!PyArray_Check(order_obj.ptr()) || nb::borrow<b::array>(order_obj).ndim() == 0)) {
        const auto ord = PyNumber_AsSsize_t(order_obj.ptr(), PyExc_OverflowError);
        if (ord == -1 && PyErr_Occurred()) {
            throw nb::python_error();
        }
        if (ord < 0 || ord > 6) {
            throw nb::value_error("remap order must be in 0..6");
        }
        return static_cast<slimcv::RemapOrder>(ord);
    }
    if (PyUnicode_Check(order_obj.ptr())) {
        const std::string s = to_lower_ascii(nb::cast<std::string>(order_obj));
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

nb::dict bundle_adjust_py(
    nb::handle rvecs_obj,
    nb::handle tvecs_obj,
    nb::handle K_obj,
    nb::handle dist_coeffs_obj,
    nb::handle points_3d_obj,
    nb::handle obs_cam_idx_obj,
    nb::handle obs_pt_idx_obj,
    nb::handle obs_uv_obj,
    const std::string& model_str,
    int fixed_cams,
    bool optimize_intrinsics,
    bool optimize_distortion,
    const std::string& loss_str,
    double f_scale,
    std::size_t max_iters) {
    const auto model = slimcv::calib3d::parse_distortion_model(model_str);
    const auto loss = slimcv::optimize::parse_robust_loss(to_lower_ascii(loss_str));

    auto rvecs = b::as_c_array<double>(rvecs_obj);
    auto tvecs = b::as_c_array<double>(tvecs_obj);
    if (rvecs.ndim() != 2 || rvecs.shape(1) != 3) {
        throw nb::value_error("rvecs must have shape (N_cams, 3)");
    }
    if (tvecs.ndim() != 2 || tvecs.shape(1) != 3 || tvecs.shape(0) != rvecs.shape(0)) {
        throw nb::value_error("tvecs must have shape (N_cams, 3) matching rvecs");
    }
    const std::size_t n_cams = static_cast<std::size_t>(rvecs.shape(0));

    auto K_arr = b::as_c_array<double>(K_obj);
    double K_mat[9]{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    bool k_was_vec4 = false;
    if (K_arr.ndim() == 2 && K_arr.shape(0) == 3 && K_arr.shape(1) == 3) {
        std::copy_n(K_arr.data(), 9, K_mat);
    } else if (K_arr.ndim() == 1 && K_arr.shape(0) == 4) {
        k_was_vec4 = true;
        K_mat[0] = K_arr.data()[0];
        K_mat[4] = K_arr.data()[1];
        K_mat[2] = K_arr.data()[2];
        K_mat[5] = K_arr.data()[3];
    } else {
        throw nb::value_error("K must have shape (3, 3) or (4,) [fx, fy, cx, cy]");
    }

    std::vector<double> dist_vec;
    if (dist_coeffs_obj.is_none()) {
        if (optimize_distortion) {
            dist_vec.assign(model == slimcv::calib3d::DistortionModel::fisheye ? 4 : 5, 0.0);
        }
    } else {
        auto d_arr = b::as_c_array<double>(dist_coeffs_obj);
        if (d_arr.ndim() > 2 || (d_arr.ndim() == 2 && d_arr.shape(0) != 1 && d_arr.shape(1) != 1)) {
            throw nb::value_error("dist_coeffs must be 1D");
        }
        dist_vec.assign(d_arr.data(), d_arr.data() + d_arr.size());
    }

    auto pts3d = b::as_c_array<double>(points_3d_obj);
    if (pts3d.ndim() != 2 || pts3d.shape(1) != 3) {
        throw nb::value_error("points_3d must have shape (N_pts, 3)");
    }
    const std::size_t n_pts = static_cast<std::size_t>(pts3d.shape(0));

    auto cam_raw = b::as_array(obs_cam_idx_obj);
    auto pt_raw = b::as_array(obs_pt_idx_obj);
    if (cam_raw.dtype().kind() != 'i' && cam_raw.dtype().kind() != 'u') {
        throw nb::type_error("obs_cam_idx must have integer dtype");
    }
    if (pt_raw.dtype().kind() != 'i' && pt_raw.dtype().kind() != 'u') {
        throw nb::type_error("obs_pt_idx must have integer dtype");
    }
    auto cam_idx_arr = b::as_c_array<std::int64_t>(cam_raw);
    auto pt_idx_arr = b::as_c_array<std::int64_t>(pt_raw);
    auto uv_arr = b::as_c_array<double>(obs_uv_obj);

    if (cam_idx_arr.ndim() != 1 || pt_idx_arr.ndim() != 1 ||
        cam_idx_arr.shape(0) != pt_idx_arr.shape(0)) {
        throw nb::value_error("obs_cam_idx and obs_pt_idx must be 1D arrays of equal length");
    }
    const std::size_t n_obs = static_cast<std::size_t>(cam_idx_arr.shape(0));
    if (uv_arr.ndim() != 2 || uv_arr.shape(1) != 2 ||
        static_cast<std::size_t>(uv_arr.shape(0)) != n_obs) {
        throw nb::value_error("obs_uv must have shape (N_obs, 2)");
    }

    std::vector<int> obs_cam_idx(n_obs);
    std::vector<int> obs_pt_idx(n_obs);
    for (std::size_t k = 0; k < n_obs; ++k) {
        const std::int64_t c = cam_idx_arr.data()[k];
        const std::int64_t p = pt_idx_arr.data()[k];
        if (c < 0 || static_cast<std::size_t>(c) >= n_cams) {
            throw nb::value_error("obs_cam_idx out of bounds");
        }
        if (p < 0 || static_cast<std::size_t>(p) >= n_pts) {
            throw nb::value_error("obs_pt_idx out of bounds");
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
    opts.max_iters = max_iters;

    slimcv::calib3d::BundleAdjustResult res;
    {
        nb::gil_scoped_release release;
        res = slimcv::calib3d::bundle_adjust(
            n_cams, n_pts, rvecs.data(), tvecs.data(), K_mat, dist_vec,
            pts3d.data(), n_obs, obs_cam_idx.data(), obs_pt_idx.data(), uv_arr.data(), opts);
    }

    auto out_rvecs = b::alloc_c_array<double>({static_cast<Py_ssize_t>(n_cams), Py_ssize_t{3}});
    auto out_tvecs = b::alloc_c_array<double>({static_cast<Py_ssize_t>(n_cams), Py_ssize_t{3}});
    if (!res.rvecs.empty()) {
        std::memcpy(out_rvecs.mutable_data(), res.rvecs.data(), res.rvecs.size() * sizeof(double));
        std::memcpy(out_tvecs.mutable_data(), res.tvecs.data(), res.tvecs.size() * sizeof(double));
    }

    b::array out_K;
    if (k_was_vec4) {
        auto k4 = b::alloc_c_array<double>({Py_ssize_t{4}});
        double* kp = k4.mutable_data();
        kp[0] = res.K[0];
        kp[1] = res.K[4];
        kp[2] = res.K[2];
        kp[3] = res.K[5];
        out_K = k4;
    } else {
        auto k33 = b::alloc_c_array<double>({Py_ssize_t{3}, Py_ssize_t{3}});
        std::memcpy(k33.mutable_data(), res.K.data(), 9 * sizeof(double));
        out_K = k33;
    }

    auto out_dist = b::alloc_c_array<double>({static_cast<Py_ssize_t>(res.dist_coeffs.size())});
    if (!res.dist_coeffs.empty()) {
        std::memcpy(out_dist.mutable_data(), res.dist_coeffs.data(), res.dist_coeffs.size() * sizeof(double));
    }

    auto out_pts = b::alloc_c_array<double>({static_cast<Py_ssize_t>(n_pts), Py_ssize_t{3}});
    if (!res.points_3d.empty()) {
        std::memcpy(out_pts.mutable_data(), res.points_3d.data(), res.points_3d.size() * sizeof(double));
    }

    nb::dict d;
    d["rvecs"] = std::move(out_rvecs);
    d["tvecs"] = std::move(out_tvecs);
    d["K"] = std::move(out_K);
    d["dist_coeffs"] = std::move(out_dist);
    d["points_3d"] = std::move(out_pts);
    d["initial_rmse"] = res.initial_rmse;
    d["final_rmse"] = res.final_rmse;
    d["iterations"] = static_cast<std::size_t>(res.iterations);
    d["converged"] = res.converged;
    return d;
}

template <bool IsSpherical>
nb::object spherical_or_cylindrical_warp_py(
    nb::handle image_obj,
    double focal_length,
    nb::handle center_obj,
    nb::handle order_obj,
    const std::string& mode_str,
    double cval) {
    if (!std::isfinite(focal_length) || focal_length <= 0.0) {
        throw nb::value_error("focal_length must be positive and finite");
    }
    slimcv::RemapOptions ropts;
    ropts.order = parse_remap_order(order_obj);
    ropts.border = parse_remap_border(mode_str);
    ropts.cval = cval;

    auto img = native_contiguous(image_obj);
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

    const std::size_t h = static_cast<std::size_t>(img.shape(0));
    const std::size_t w = static_cast<std::size_t>(img.shape(1));
    const std::size_t ch = (img.ndim() == 3) ? static_cast<std::size_t>(img.shape(2)) : 1;
    if (h == 0 || w == 0 || ch == 0) {
        throw nb::value_error("image dimensions and channels must be non-empty");
    }

    double cx = 0.5 * static_cast<double>(w - 1);
    double cy = 0.5 * static_cast<double>(h - 1);
    if (!center_obj.is_none()) {
        auto c_arr = b::as_c_array<double>(center_obj);
        if (c_arr.size() != 2 || c_arr.ndim() > 2) {
            throw nb::value_error("center must have 2 elements (cx, cy)");
        }
        cx = c_arr.data()[0];
        cy = c_arr.data()[1];
        if (!std::isfinite(cx) || !std::isfinite(cy)) {
            throw nb::value_error("center coordinates must be finite");
        }
    }

    std::vector<Py_ssize_t> out_shape = (img.ndim() == 3)
        ? std::vector<Py_ssize_t>{img.shape(0), img.shape(1), img.shape(2)}
        : std::vector<Py_ssize_t>{img.shape(0), img.shape(1)};

    const auto pt = b::pixel_type(img.dtype());
    auto out = alloc_typed_array(out_shape, img.dtype().num());
    bool ok = false;
    {
        nb::gil_scoped_release release;
        if constexpr (IsSpherical) {
            ok = slimcv::spherical_warp_into(
                img.data(), out.mutable_data(), pt, h, w, ch, focal_length, cx, cy, ropts);
        } else {
            ok = slimcv::cylindrical_warp_into(
                img.data(), out.mutable_data(), pt, h, w, ch, focal_length, cx, cy, ropts);
        }
    }
    if (!ok) {
        throw std::runtime_error(IsSpherical ? "spherical_warp failed" : "cylindrical_warp failed");
    }
    if (was_f16) {
        auto np = nb::module_::import_("numpy");
        return out.attr("astype")(np.attr("float16"));
    }
    return out;
}

nb::object stitch_panorama_py(
    nb::handle images_obj,
    nb::handle focal_length_obj,
    const std::string& projection_str,
    int blend_levels,
    bool gain_comp,
    const std::string& seam_method_str) {
    slimcv::StitchPanoramaOptions opts;
    opts.projection = slimcv::parse_panorama_projection(projection_str);
    opts.seam_method = slimcv::parse_panorama_seam_method(seam_method_str);
    opts.blend_levels = blend_levels;
    opts.gain_comp = gain_comp;
    if (!focal_length_obj.is_none()) {
        opts.focal_length = nb::cast<double>(focal_length_obj);
        if (!std::isfinite(opts.focal_length) || opts.focal_length <= 0.0) {
            throw nb::value_error("focal_length must be positive and finite");
        }
    }
    if (blend_levels < 1) {
        throw nb::value_error("blend_levels must be at least 1");
    }

    std::vector<b::array> raw_imgs;
    if (PyArray_Check(images_obj.ptr())) {
        auto arr = native_contiguous(images_obj);
        if (arr.ndim() != 3 && arr.ndim() != 4) {
            throw nb::value_error("stacked images array must be 3D (N, H, W) or 4D (N, H, W, C)");
        }
        const Py_ssize_t n = arr.shape(0);
        raw_imgs.reserve(static_cast<std::size_t>(n));
        for (Py_ssize_t i = 0; i < n; ++i) {
            raw_imgs.push_back(native_contiguous(arr[i]));
        }
    } else {
        auto seq = b::snapshot_sequence_tuple(images_obj, "images must be a sequence of arrays");
        raw_imgs.reserve(seq.size());
        for (nb::handle item : seq) {
            raw_imgs.push_back(native_contiguous(item));
        }
    }

    if (raw_imgs.empty()) {
        throw nb::value_error("images must not be empty");
    }

    const int first_ndim = static_cast<int>(raw_imgs[0].ndim());
    const int first_typenum = raw_imgs[0].dtype().num();
    bool same_dtype = true;
    const std::size_t expected_ch = (first_ndim == 3) ? static_cast<std::size_t>(raw_imgs[0].shape(2)) : 1;

    std::vector<b::array_t<double, b::array::c_style>> f64_imgs;
    f64_imgs.reserve(raw_imgs.size());
    std::vector<slimcv::StitchImageView> views(raw_imgs.size());

    double global_min = std::numeric_limits<double>::infinity();
    double global_max = -std::numeric_limits<double>::infinity();

    for (std::size_t i = 0; i < raw_imgs.size(); ++i) {
        const auto& a = raw_imgs[i];
        if (a.ndim() != 2 && a.ndim() != 3) {
            throw nb::value_error("each image must have shape (H, W) or (H, W, C)");
        }
        if (!std::strchr("biuf", a.dtype().kind()) || a.dtype().itemsize() > 8) {
            throw nb::type_error("images must have real numeric dtype");
        }
        if (a.dtype().num() != first_typenum) {
            same_dtype = false;
        }
        const std::size_t ch = (a.ndim() == 3) ? static_cast<std::size_t>(a.shape(2)) : 1;
        if (ch != expected_ch || ch == 0) {
            throw nb::value_error("all images must have the same non-zero channel count");
        }
        const std::size_t h = static_cast<std::size_t>(a.shape(0));
        const std::size_t w = static_cast<std::size_t>(a.shape(1));
        if (h == 0 || w == 0) {
            throw nb::value_error("images must be non-empty");
        }

        auto f64 = b::as_c_array<double>(a);
        const double* ptr = f64.data();
        const std::size_t total = h * w * ch;
        for (std::size_t k = 0; k < total; ++k) {
            const double v = ptr[k];
            if (!std::isfinite(v)) {
                throw nb::value_error("images must contain only finite values");
            }
            if (v < global_min) global_min = v;
            if (v > global_max) global_max = v;
        }
        views[i] = slimcv::StitchImageView{ptr, h, w, ch};
        f64_imgs.push_back(std::move(f64));
    }

    slimcv::StitchPanoramaResult res;
    {
        nb::gil_scoped_release release;
        res = slimcv::stitch_panorama(views, opts);
    }
    if (!res.success) {
        throw std::runtime_error("stitch_panorama failed");
    }

    const bool out_3d = (first_ndim == 3);
    std::vector<Py_ssize_t> out_shape = out_3d
        ? std::vector<Py_ssize_t>{static_cast<Py_ssize_t>(res.height),
                                  static_cast<Py_ssize_t>(res.width),
                                  static_cast<Py_ssize_t>(res.channels)}
        : std::vector<Py_ssize_t>{static_cast<Py_ssize_t>(res.height),
                                  static_cast<Py_ssize_t>(res.width)};

    const int target_typenum = same_dtype ? first_typenum : NPY_DOUBLE;
    const double lo = std::min(0.0, global_min);
    const double hi = std::max(0.0, global_max);

    if (target_typenum == NPY_UBYTE) {
        auto out = b::alloc_c_array<std::uint8_t>(out_shape);
        std::uint8_t* dst = out.mutable_data();
        for (std::size_t i = 0; i < res.image.size(); ++i) {
            const double v = std::clamp(std::round(res.image[i]), 0.0, 255.0);
            dst[i] = static_cast<std::uint8_t>(v);
        }
        return out;
    }
    if (target_typenum == NPY_USHORT) {
        auto out = b::alloc_c_array<std::uint16_t>(out_shape);
        std::uint16_t* dst = out.mutable_data();
        for (std::size_t i = 0; i < res.image.size(); ++i) {
            const double v = std::clamp(std::round(res.image[i]), 0.0, 65535.0);
            dst[i] = static_cast<std::uint16_t>(v);
        }
        return out;
    }
    if (target_typenum == NPY_FLOAT || target_typenum == NPY_HALF) {
        auto out = b::alloc_c_array<float>(out_shape);
        float* dst = out.mutable_data();
        for (std::size_t i = 0; i < res.image.size(); ++i) {
            dst[i] = static_cast<float>(std::clamp(res.image[i], lo, hi));
        }
        if (target_typenum == NPY_HALF) {
            auto np = nb::module_::import_("numpy");
            return out.attr("astype")(np.attr("float16"));
        }
        return out;
    }
    if (target_typenum == NPY_DOUBLE) {
        auto out = b::alloc_c_array<double>(out_shape);
        double* dst = out.mutable_data();
        for (std::size_t i = 0; i < res.image.size(); ++i) {
            dst[i] = std::clamp(res.image[i], lo, hi);
        }
        return out;
    }

    // Fallback for other integer types: convert via float64 array and cast to input dtype.
    auto out_f64 = b::alloc_c_array<double>(out_shape);
    double* dst = out_f64.mutable_data();
    for (std::size_t i = 0; i < res.image.size(); ++i) {
        dst[i] = std::clamp(std::round(res.image[i]), lo, hi);
    }
    return out_f64.attr("astype")(raw_imgs[0].dtype());
}

}  // namespace

void bind_ba_calib3d(nanobind::module_& sub, nanobind::list& names) {
    sub.def("bundle_adjust", &bundle_adjust_py,
            "rvecs"_a, "tvecs"_a, "K"_a, "dist_coeffs"_a, "points_3d"_a,
            "obs_cam_idx"_a, "obs_pt_idx"_a, "obs_uv"_a,
            nb::kw_only(),
            "model"_a = "pinhole",
            "fixed_cams"_a = 1,
            "optimize_intrinsics"_a = false,
            "optimize_distortion"_a = false,
            "loss"_a = "huber",
            "f_scale"_a = 1.0,
            "max_iters"_a = 50);
    names.append("bundle_adjust");
}

void bind_stitch_transform(nanobind::module_& sub, nanobind::list& names) {
    sub.def("cylindrical_warp", &spherical_or_cylindrical_warp_py<false>,
            "image"_a, "focal_length"_a,
            nb::kw_only(),
            "center"_a = nb::none(),
            "order"_a = "linear",
            "mode"_a = "constant",
            "cval"_a = 0.0);
    names.append("cylindrical_warp");

    sub.def("spherical_warp", &spherical_or_cylindrical_warp_py<true>,
            "image"_a, "focal_length"_a,
            nb::kw_only(),
            "center"_a = nb::none(),
            "order"_a = "linear",
            "mode"_a = "constant",
            "cval"_a = 0.0);
    names.append("spherical_warp");

    sub.def("stitch_panorama", &stitch_panorama_py,
            "images"_a,
            nb::kw_only(),
            "focal_length"_a = nb::none(),
            "projection"_a = "cylindrical",
            "blend_levels"_a = 5,
            "gain_comp"_a = true,
            "seam_method"_a = "graphcut");
    names.append("stitch_panorama");
}
