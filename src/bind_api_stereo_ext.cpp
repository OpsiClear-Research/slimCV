#include "bind_api_common.hpp"
#include "slimcv/stereo.hpp"

#include <nanobind/stl/string.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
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

slimcv::StereoSgmMode parse_sgm_mode(const std::string& mode) {
    const std::string key = to_lower_ascii(mode);
    if (key == "sgm_8path" || key == "8path" || key == "sgm") {
        return slimcv::StereoSgmMode::sgm_8path;
    }
    if (key == "sgm_4path" || key == "4path" || key == "hh4") {
        return slimcv::StereoSgmMode::sgm_4path;
    }
    if (key == "sgm_5path" || key == "5path" || key == "hh") {
        return slimcv::StereoSgmMode::sgm_5path;
    }
    throw nb::value_error(("unsupported stereo_sgm mode: '" + mode + "'").c_str());
}

b::array_t<double, b::array::c_style> as_matrix_f64(
    nb::handle obj, Py_ssize_t rows, Py_ssize_t cols, const char* name) {
    auto arr = b::as_c_array<double>(obj);
    if (arr.ndim() != 2 || arr.shape(0) != rows || arr.shape(1) != cols) {
        throw nb::value_error(
            (std::string(name) + " must have shape (" +
             std::to_string(rows) + ", " + std::to_string(cols) + ")").c_str());
    }
    return arr;
}

std::vector<double> as_vec3_f64(nb::handle obj, const char* name) {
    auto arr = b::as_c_array<double>(obj);
    if (arr.size() != 3 || arr.ndim() > 2 ||
        (arr.ndim() == 2 && !(arr.shape(0) == 3 && arr.shape(1) == 1) &&
         !(arr.shape(0) == 1 && arr.shape(1) == 3))) {
        throw nb::value_error((std::string(name) + " must be a 3-element vector").c_str());
    }
    const double* p = arr.data();
    return {p[0], p[1], p[2]};
}

std::vector<double> as_dist_coeffs(nb::handle obj) {
    if (obj.is_none()) {
        return {};
    }
    auto arr = b::as_c_array<double>(obj);
    if (arr.size() == 0) {
        return {};
    }
    if (arr.ndim() > 2 || (arr.ndim() == 2 && arr.shape(0) != 1 && arr.shape(1) != 1)) {
        throw nb::value_error("distortion coefficients must be 1D or a row/column vector");
    }
    const std::size_t n = static_cast<std::size_t>(arr.size());
    if (n > 14) {
        throw nb::value_error("distortion coefficients length must be at most 14");
    }
    const double* p = arr.data();
    return std::vector<double>(p, p + n);
}

std::pair<int, int> parse_image_size(nb::handle size_obj) {
    auto seq = b::snapshot_sequence_tuple(size_obj, "image_size must be a (width, height) pair");
    if (seq.size() != 2) {
        throw nb::value_error("image_size must have exactly 2 elements (width, height)");
    }
    const int w = nb::cast<int>(seq[0]);
    const int h = nb::cast<int>(seq[1]);
    if (w <= 0 || h <= 0) {
        throw nb::value_error("image_size width and height must be positive");
    }
    return {w, h};
}

b::array_t<double, b::array::c_style> prepare_points_nx2(nb::handle obj, const char* name) {
    auto arr = b::as_c_array<double>(obj);
    if (arr.ndim() == 3 && arr.shape(1) == 1 && arr.shape(2) == 2) {
        return arr;
    }
    if (arr.ndim() == 2 && arr.shape(1) == 2) {
        return arr;
    }
    throw nb::value_error((std::string(name) + " must have shape (N, 2)").c_str());
}

std::vector<std::uint8_t> image_to_gray_u8(
    nb::handle obj, std::size_t& height, std::size_t& width, const char* name) {
    auto raw = b::as_array(obj, 2);
    if (raw.ndim() != 2 && raw.ndim() != 3) {
        throw nb::value_error((std::string(name) + " must be a 2D or 3D image").c_str());
    }
    const Py_ssize_t h = raw.shape(0);
    const Py_ssize_t w = raw.shape(1);
    const Py_ssize_t ch = (raw.ndim() == 3) ? raw.shape(2) : 1;
    if (ch != 1 && ch != 3 && ch != 4) {
        throw nb::value_error((std::string(name) + " must have 1, 3, or 4 channels").c_str());
    }
    const char kind = raw.dtype().kind();
    if (kind != 'u' && kind != 'i' && kind != 'f' && kind != 'b') {
        throw nb::type_error((std::string(name) + " must have a real numeric dtype").c_str());
    }

    height = static_cast<std::size_t>(h);
    width = static_cast<std::size_t>(w);
    const std::size_t total = height * width;
    std::vector<std::uint8_t> out(total);
    if (total == 0) return out;

    if (raw.dtype().num() == NPY_UBYTE) {
        auto u8 = b::as_c_array<std::uint8_t>(raw);
        const std::uint8_t* p = u8.data();
        if (ch == 1) {
            std::memcpy(out.data(), p, total);
        } else {
            const std::size_t stride = static_cast<std::size_t>(ch);
            for (std::size_t i = 0; i < total; ++i) {
                const std::uint32_t r = p[i * stride];
                const std::uint32_t g = p[i * stride + 1];
                const std::uint32_t bv = p[i * stride + 2];
                out[i] = static_cast<std::uint8_t>((77u * r + 150u * g + 29u * bv + 128u) >> 8);
            }
        }
        return out;
    }

    auto f64 = b::as_c_array<double>(raw);
    const double* p = f64.data();
    const std::size_t elems = total * static_cast<std::size_t>(ch);
    double min_v = p[0], max_v = p[0];
    for (std::size_t i = 1; i < elems; ++i) {
        if (std::isfinite(p[i])) {
            if (p[i] < min_v) min_v = p[i];
            if (p[i] > max_v) max_v = p[i];
        }
    }
    const double scale = (kind == 'f' && min_v >= 0.0 && max_v <= 1.0 && max_v > 0.0) ? 255.0 : 1.0;

    if (ch == 1) {
        for (std::size_t i = 0; i < total; ++i) {
            const double v = std::isfinite(p[i]) ? std::clamp(p[i] * scale, 0.0, 255.0) : 0.0;
            out[i] = static_cast<std::uint8_t>(std::llround(v));
        }
    } else {
        const std::size_t stride = static_cast<std::size_t>(ch);
        for (std::size_t i = 0; i < total; ++i) {
            const double gray = (0.299 * p[i * stride] + 0.587 * p[i * stride + 1] + 0.114 * p[i * stride + 2]) * scale;
            const double v = std::isfinite(gray) ? std::clamp(gray, 0.0, 255.0) : 0.0;
            out[i] = static_cast<std::uint8_t>(std::llround(v));
        }
    }
    return out;
}

nb::tuple stereo_rectify_py(
    nb::handle K1_obj,
    nb::handle dist1_obj,
    nb::handle K2_obj,
    nb::handle dist2_obj,
    nb::handle image_size_obj,
    nb::handle R_obj,
    nb::handle t_obj,
    int flags,
    double alpha) {
    auto K1 = as_matrix_f64(K1_obj, 3, 3, "K1");
    auto K2 = as_matrix_f64(K2_obj, 3, 3, "K2");
    auto R = as_matrix_f64(R_obj, 3, 3, "R");
    auto t = as_vec3_f64(t_obj, "t");
    auto dist1 = as_dist_coeffs(dist1_obj);
    auto dist2 = as_dist_coeffs(dist2_obj);
    const auto [w, h] = parse_image_size(image_size_obj);

    slimcv::StereoRectifyResult res;
    {
        const double* k1_p = K1.data();
        const double* k2_p = K2.data();
        const double* r_p = R.data();
        const double* d1_p = dist1.empty() ? nullptr : dist1.data();
        const double* d2_p = dist2.empty() ? nullptr : dist2.data();
        const double* t_p = t.data();
        nb::gil_scoped_release release;
        res = slimcv::stereo_rectify(
            k1_p, d1_p, dist1.size(),
            k2_p, d2_p, dist2.size(),
            w, h, r_p, t_p, flags, alpha);
    }

    if (!res.ok) {
        throw nb::value_error("stereo_rectify failed: invalid camera matrices, rotation, or baseline");
    }

    auto R1_arr = b::alloc_c_array<double>({3, 3});
    auto R2_arr = b::alloc_c_array<double>({3, 3});
    auto P1_arr = b::alloc_c_array<double>({3, 4});
    auto P2_arr = b::alloc_c_array<double>({3, 4});
    auto Q_arr = b::alloc_c_array<double>({4, 4});

    std::memcpy(R1_arr.mutable_data(), res.R1, sizeof(res.R1));
    std::memcpy(R2_arr.mutable_data(), res.R2, sizeof(res.R2));
    std::memcpy(P1_arr.mutable_data(), res.P1, sizeof(res.P1));
    std::memcpy(P2_arr.mutable_data(), res.P2, sizeof(res.P2));
    std::memcpy(Q_arr.mutable_data(), res.Q, sizeof(res.Q));

    return nb::make_tuple(
        std::move(R1_arr),
        std::move(R2_arr),
        std::move(P1_arr),
        std::move(P2_arr),
        std::move(Q_arr));
}

nb::tuple stereo_rectify_uncalibrated_py(
    nb::handle points1_obj,
    nb::handle points2_obj,
    nb::handle F_obj,
    nb::handle image_size_obj,
    double threshold) {
    auto pts1 = prepare_points_nx2(points1_obj, "points1");
    auto pts2 = prepare_points_nx2(points2_obj, "points2");
    if (pts1.shape(0) != pts2.shape(0)) {
        throw nb::value_error("points1 and points2 must have the same number of points");
    }
    auto F = as_matrix_f64(F_obj, 3, 3, "F");
    const auto [w, h] = parse_image_size(image_size_obj);
    if (!std::isfinite(threshold)) {
        throw nb::value_error("threshold must be finite");
    }

    const std::size_t n = static_cast<std::size_t>(pts1.shape(0));
    slimcv::StereoRectifyUncalibratedResult res;
    {
        const double* p1 = pts1.data();
        const double* p2 = pts2.data();
        const double* f_p = F.data();
        nb::gil_scoped_release release;
        res = slimcv::stereo_rectify_uncalibrated(p1, p2, n, f_p, w, h, threshold);
    }

    auto H1_arr = b::alloc_c_array<double>({3, 3});
    auto H2_arr = b::alloc_c_array<double>({3, 3});
    if (res.ok) {
        std::memcpy(H1_arr.mutable_data(), res.H1, sizeof(res.H1));
        std::memcpy(H2_arr.mutable_data(), res.H2, sizeof(res.H2));
    } else {
        const double eye[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        std::memcpy(H1_arr.mutable_data(), eye, sizeof(eye));
        std::memcpy(H2_arr.mutable_data(), eye, sizeof(eye));
    }
    return nb::make_tuple(res.ok, std::move(H1_arr), std::move(H2_arr));
}

b::array_t<double> stereo_bm_py(
    nb::handle left_obj,
    nb::handle right_obj,
    int num_disparities,
    int block_size,
    int min_disparity,
    int uniqueness_ratio,
    int speckle_window_size,
    int speckle_range,
    int prefilter_cap) {
    if (num_disparities <= 0) {
        throw nb::value_error("num_disparities must be positive");
    }
    if (block_size < 3 || (block_size % 2) == 0) {
        throw nb::value_error("block_size must be an odd integer >= 3");
    }
    if (uniqueness_ratio < 0 || speckle_window_size < 0 || speckle_range < 0 || prefilter_cap < 0) {
        throw nb::value_error("uniqueness_ratio, speckle parameters, and prefilter_cap must be non-negative");
    }

    std::size_t hl = 0, wl = 0, hr = 0, wr = 0;
    auto left_u8 = image_to_gray_u8(left_obj, hl, wl, "left");
    auto right_u8 = image_to_gray_u8(right_obj, hr, wr, "right");
    if (hl != hr || wl != wr) {
        throw nb::value_error("left and right images must have identical spatial dimensions");
    }

    slimcv::StereoBmOptions opt;
    opt.min_disparity = min_disparity;
    opt.num_disparities = num_disparities;
    opt.block_size = block_size;
    opt.uniqueness_ratio = uniqueness_ratio;
    opt.speckle_window_size = speckle_window_size;
    opt.speckle_range = speckle_range;
    opt.prefilter_cap = prefilter_cap;

    auto out = b::alloc_c_array<double>({static_cast<Py_ssize_t>(hl), static_cast<Py_ssize_t>(wl)});
    bool ok = false;
    {
        double* out_p = out.mutable_data();
        const std::uint8_t* lp = left_u8.data();
        const std::uint8_t* rp = right_u8.data();
        nb::gil_scoped_release release;
        ok = slimcv::stereo_bm_into(lp, rp, hl, wl, out_p, opt);
    }
    if (!ok) {
        throw nb::value_error("stereo_bm failed for given inputs or parameters");
    }
    return out;
}

b::array_t<double> stereo_sgm_py(
    nb::handle left_obj,
    nb::handle right_obj,
    int min_disparity,
    int num_disparities,
    int P1,
    int P2,
    int census_radius,
    const std::string& mode,
    int uniqueness_ratio,
    int disp12_max_diff,
    int speckle_window_size,
    int speckle_range) {
    if (num_disparities <= 0) {
        throw nb::value_error("num_disparities must be positive");
    }
    if (P1 < 0 || P2 < P1) {
        throw nb::value_error("P1 must be non-negative and P2 >= P1");
    }
    if (census_radius < 1) {
        throw nb::value_error("census_radius must be >= 1");
    }
    if (uniqueness_ratio < 0 || speckle_window_size < 0 || speckle_range < 0) {
        throw nb::value_error("uniqueness_ratio and speckle parameters must be non-negative");
    }
    const slimcv::StereoSgmMode sgm_mode = parse_sgm_mode(mode);

    std::size_t hl = 0, wl = 0, hr = 0, wr = 0;
    auto left_u8 = image_to_gray_u8(left_obj, hl, wl, "left");
    auto right_u8 = image_to_gray_u8(right_obj, hr, wr, "right");
    if (hl != hr || wl != wr) {
        throw nb::value_error("left and right images must have identical spatial dimensions");
    }

    slimcv::StereoSgmOptions opt;
    opt.min_disparity = min_disparity;
    opt.num_disparities = num_disparities;
    opt.P1 = P1;
    opt.P2 = P2;
    opt.census_radius = census_radius;
    opt.mode = sgm_mode;
    opt.uniqueness_ratio = uniqueness_ratio;
    opt.disp12_max_diff = disp12_max_diff;
    opt.speckle_window_size = speckle_window_size;
    opt.speckle_range = speckle_range;

    auto out = b::alloc_c_array<double>({static_cast<Py_ssize_t>(hl), static_cast<Py_ssize_t>(wl)});
    bool ok = false;
    {
        double* out_p = out.mutable_data();
        const std::uint8_t* lp = left_u8.data();
        const std::uint8_t* rp = right_u8.data();
        nb::gil_scoped_release release;
        ok = slimcv::stereo_sgm_into(lp, rp, hl, wl, out_p, opt);
    }
    if (!ok) {
        throw nb::value_error("stereo_sgm failed for given inputs or parameters");
    }
    return out;
}

b::array_t<double> filter_disparity_wls_py(
    nb::handle disparity_obj,
    nb::handle guide_obj,
    double lambda_reg,
    double sigma_color,
    int min_disparity) {
    if (!std::isfinite(lambda_reg) || lambda_reg < 0.0) {
        throw nb::value_error("lambda_reg must be finite and non-negative");
    }
    if (!std::isfinite(sigma_color) || sigma_color <= 0.0) {
        throw nb::value_error("sigma_color must be finite and positive");
    }

    auto disp = b::as_c_array<double>(disparity_obj);
    if (disp.ndim() != 2) {
        throw nb::value_error("disparity must be a 2D array");
    }
    auto guide_raw = b::as_array(guide_obj, 2);
    if (guide_raw.ndim() != 2 && guide_raw.ndim() != 3) {
        throw nb::value_error("guide must be a 2D or 3D array");
    }
    if (guide_raw.shape(0) != disp.shape(0) || guide_raw.shape(1) != disp.shape(1)) {
        throw nb::value_error("disparity and guide must have matching (H, W) shape");
    }
    const std::size_t h = static_cast<std::size_t>(disp.shape(0));
    const std::size_t w = static_cast<std::size_t>(disp.shape(1));
    const std::size_t g_ch = (guide_raw.ndim() == 3) ? static_cast<std::size_t>(guide_raw.shape(2)) : 1;
    if (g_ch == 0) {
        throw nb::value_error("guide must have at least 1 channel");
    }

    const char g_kind = guide_raw.dtype().kind();
    auto guide_f64 = b::as_c_array<double>(guide_raw);
    std::vector<double> guide_scaled;
    const double* guide_ptr = guide_f64.data();
    if (g_kind == 'f' && guide_f64.size() > 0) {
        const std::size_t n = static_cast<std::size_t>(guide_f64.size());
        double min_v = guide_ptr[0], max_v = guide_ptr[0];
        for (std::size_t i = 1; i < n; ++i) {
            if (std::isfinite(guide_ptr[i])) {
                if (guide_ptr[i] < min_v) min_v = guide_ptr[i];
                if (guide_ptr[i] > max_v) max_v = guide_ptr[i];
            }
        }
        if (min_v >= 0.0 && max_v <= 1.0 && max_v > 0.0) {
            guide_scaled.resize(n);
            for (std::size_t i = 0; i < n; ++i) {
                guide_scaled[i] = guide_ptr[i] * 255.0;
            }
            guide_ptr = guide_scaled.data();
        }
    }

    auto out = b::alloc_c_array<double>({disp.shape(0), disp.shape(1)});
    bool ok = false;
    {
        const double* dp = disp.data();
        double* op = out.mutable_data();
        nb::gil_scoped_release release;
        ok = slimcv::filter_disparity_wls_into(
            dp, guide_ptr, h, w, g_ch, op, lambda_reg, sigma_color, min_disparity);
    }
    if (!ok) {
        throw nb::value_error("filter_disparity_wls failed");
    }
    return out;
}

b::array_t<double> reproject_image_to_3d_py(
    nb::handle disparity_obj,
    nb::handle Q_obj,
    bool handle_missing_values,
    int min_disparity) {
    auto disp = b::as_c_array<double>(disparity_obj);
    if (disp.ndim() != 2) {
        throw nb::value_error("disparity must be a 2D array");
    }
    auto Q = as_matrix_f64(Q_obj, 4, 4, "Q");
    const std::size_t h = static_cast<std::size_t>(disp.shape(0));
    const std::size_t w = static_cast<std::size_t>(disp.shape(1));

    auto out = b::alloc_c_array<double>({disp.shape(0), disp.shape(1), 3});
    bool ok = false;
    {
        const double* dp = disp.data();
        const double* qp = Q.data();
        double* op = out.mutable_data();
        nb::gil_scoped_release release;
        ok = slimcv::reproject_image_to_3d_into(dp, h, w, qp, op, handle_missing_values, min_disparity);
    }
    if (!ok) {
        throw nb::value_error("reproject_image_to_3d failed (non-finite Q matrix)");
    }
    return out;
}

} // namespace

void bind_stereo_calib3d(nanobind::module_& sub, nanobind::list& names) {
    sub.def("stereo_rectify", &stereo_rectify_py,
            "K1"_a, "dist1"_a, "K2"_a, "dist2"_a, "image_size"_a, "R"_a, "t"_a,
            "flags"_a = slimcv::kCalibZeroDisparity, "alpha"_a = -1.0);
    names.append("stereo_rectify");

    sub.def("stereo_rectify_uncalibrated", &stereo_rectify_uncalibrated_py,
            "points1"_a, "points2"_a, "F"_a, "image_size"_a, "threshold"_a = 5.0);
    names.append("stereo_rectify_uncalibrated");

    sub.def("stereo_bm", &stereo_bm_py,
            "left"_a, "right"_a, "num_disparities"_a = 64, "block_size"_a = 11,
            "min_disparity"_a = 0, "uniqueness_ratio"_a = 15,
            "speckle_window_size"_a = 100, "speckle_range"_a = 2,
            "prefilter_cap"_a = 31);
    names.append("stereo_bm");

    sub.def("stereo_sgm", &stereo_sgm_py,
            "left"_a, "right"_a, "min_disparity"_a = 0, "num_disparities"_a = 64,
            "P1"_a = 10, "P2"_a = 120, "census_radius"_a = 2, "mode"_a = "sgm_8path",
            "uniqueness_ratio"_a = 10, "disp12_max_diff"_a = 1,
            "speckle_window_size"_a = 100, "speckle_range"_a = 2);
    names.append("stereo_sgm");

    sub.def("filter_disparity_wls", &filter_disparity_wls_py,
            "disparity"_a, "guide"_a, "lambda_reg"_a = 8000.0, "sigma_color"_a = 1.5,
            "min_disparity"_a = 0);
    names.append("filter_disparity_wls");

    sub.def("reproject_image_to_3d", &reproject_image_to_3d_py,
            "disparity"_a, "Q"_a, "handle_missing_values"_a = false, "min_disparity"_a = 0);
    names.append("reproject_image_to_3d");
}
