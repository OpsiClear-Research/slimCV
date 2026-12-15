#include "wasm_ndarray.hpp"
#include "slimcv/stereo.hpp"

#include <emscripten/bind.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace slimcv::wasm::stereo_ext {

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
    throw std::invalid_argument("Unsupported stereo_sgm mode: " + mode);
}

std::vector<double> read_matrix_f64(
    std::uintptr_t ptr, int dt, const std::vector<double>& sh,
    std::size_t rows, std::size_t cols, const char* name) {
    const auto v = WasmInputView::from_wasm_heap(ptr, dt, sh);
    if (v.shape.size() != 2 || v.shape[0] != rows || v.shape[1] != cols || v.n != rows * cols) {
        throw std::invalid_argument(std::string(name) + " has invalid matrix shape");
    }
    return copy_cast_real<double>(v.ptr, v.n, v.dtype);
}

std::vector<double> read_vec3_f64(
    std::uintptr_t ptr, int dt, const std::vector<double>& sh, const char* name) {
    const auto v = WasmInputView::from_wasm_heap(ptr, dt, sh);
    if (v.n != 3) {
        throw std::invalid_argument(std::string(name) + " must have 3 elements");
    }
    return copy_cast_real<double>(v.ptr, v.n, v.dtype);
}

std::vector<double> read_optional_dist(
    std::uintptr_t ptr, int dt, const std::vector<double>& sh) {
    if (ptr == 0 || sh.empty()) {
        return {};
    }
    const auto v = WasmInputView::from_wasm_heap(ptr, dt, sh);
    if (v.n == 0) {
        return {};
    }
    if (v.n > 14) {
        throw std::invalid_argument("distortion coefficients length must be at most 14");
    }
    return copy_cast_real<double>(v.ptr, v.n, v.dtype);
}

std::vector<std::uint8_t> read_gray_u8(
    std::uintptr_t ptr, int dt, const std::vector<double>& sh,
    std::size_t& height, std::size_t& width, const char* name) {
    const auto v = WasmInputView::from_wasm_heap(ptr, dt, sh);
    if (v.shape.size() != 2 && v.shape.size() != 3) {
        throw std::invalid_argument(std::string(name) + " must be 2D or 3D");
    }
    height = v.shape[0];
    width = v.shape[1];
    const std::size_t ch = (v.shape.size() == 3) ? v.shape[2] : 1;
    if (ch != 1 && ch != 3 && ch != 4) {
        throw std::invalid_argument(std::string(name) + " must have 1, 3, or 4 channels");
    }
    const std::size_t total = height * width;
    std::vector<std::uint8_t> out(total);
    if (total == 0) return out;

    if (v.dtype == WasmDType::UInt8) {
        const auto* p = static_cast<const std::uint8_t*>(v.ptr);
        if (ch == 1) {
            std::memcpy(out.data(), p, total);
        } else {
            for (std::size_t i = 0; i < total; ++i) {
                const std::uint32_t r = p[i * ch];
                const std::uint32_t g = p[i * ch + 1];
                const std::uint32_t b = p[i * ch + 2];
                out[i] = static_cast<std::uint8_t>((77u * r + 150u * g + 29u * b + 128u) >> 8);
            }
        }
        return out;
    }

    const auto f64 = view_as_const<double>(v);
    double min_v = f64[0], max_v = f64[0];
    for (std::size_t i = 1; i < v.n; ++i) {
        if (std::isfinite(f64[i])) {
            if (f64[i] < min_v) min_v = f64[i];
            if (f64[i] > max_v) max_v = f64[i];
        }
    }
    const bool is_float = (v.dtype == WasmDType::Float32 || v.dtype == WasmDType::Float64);
    const double scale = (is_float && min_v >= 0.0 && max_v <= 1.0 && max_v > 0.0) ? 255.0 : 1.0;

    if (ch == 1) {
        for (std::size_t i = 0; i < total; ++i) {
            const double val = std::isfinite(f64[i]) ? std::clamp(f64[i] * scale, 0.0, 255.0) : 0.0;
            out[i] = static_cast<std::uint8_t>(std::llround(val));
        }
    } else {
        for (std::size_t i = 0; i < total; ++i) {
            const double gray = (0.299 * f64[i * ch] + 0.587 * f64[i * ch + 1] + 0.114 * f64[i * ch + 2]) * scale;
            const double val = std::isfinite(gray) ? std::clamp(gray, 0.0, 255.0) : 0.0;
            out[i] = static_cast<std::uint8_t>(std::llround(val));
        }
    }
    return out;
}

struct StereoRectifyWasmResult {
    bool ok = false;
    WasmArray R1;
    WasmArray R2;
    WasmArray P1;
    WasmArray P2;
    WasmArray Q;
};

struct StereoRectifyUncalibWasmResult {
    bool ok = false;
    WasmArray H1;
    WasmArray H2;
};

StereoRectifyWasmResult calib3d_stereo_rectify(
    std::uintptr_t k1_ptr, int k1_dt, const std::vector<double>& k1_sh,
    std::uintptr_t d1_ptr, int d1_dt, const std::vector<double>& d1_sh,
    std::uintptr_t k2_ptr, int k2_dt, const std::vector<double>& k2_sh,
    std::uintptr_t d2_ptr, int d2_dt, const std::vector<double>& d2_sh,
    int image_width, int image_height,
    std::uintptr_t r_ptr, int r_dt, const std::vector<double>& r_sh,
    std::uintptr_t t_ptr, int t_dt, const std::vector<double>& t_sh,
    int flags, double alpha) {
    if (image_width <= 0 || image_height <= 0) {
        throw std::invalid_argument("image_width and image_height must be positive");
    }
    const auto K1 = read_matrix_f64(k1_ptr, k1_dt, k1_sh, 3, 3, "K1");
    const auto K2 = read_matrix_f64(k2_ptr, k2_dt, k2_sh, 3, 3, "K2");
    const auto R = read_matrix_f64(r_ptr, r_dt, r_sh, 3, 3, "R");
    const auto t = read_vec3_f64(t_ptr, t_dt, t_sh, "t");
    const auto dist1 = read_optional_dist(d1_ptr, d1_dt, d1_sh);
    const auto dist2 = read_optional_dist(d2_ptr, d2_dt, d2_sh);

    const auto res = slimcv::stereo_rectify(
        K1.data(), dist1.empty() ? nullptr : dist1.data(), dist1.size(),
        K2.data(), dist2.empty() ? nullptr : dist2.data(), dist2.size(),
        image_width, image_height, R.data(), t.data(), flags, alpha);

    StereoRectifyWasmResult out;
    out.ok = res.ok;
    out.R1 = WasmArray::create<double>({3, 3});
    out.R2 = WasmArray::create<double>({3, 3});
    out.P1 = WasmArray::create<double>({3, 4});
    out.P2 = WasmArray::create<double>({3, 4});
    out.Q = WasmArray::create<double>({4, 4});
    if (res.ok) {
        std::memcpy(out.R1.mut_ptr<double>(), res.R1, sizeof(res.R1));
        std::memcpy(out.R2.mut_ptr<double>(), res.R2, sizeof(res.R2));
        std::memcpy(out.P1.mut_ptr<double>(), res.P1, sizeof(res.P1));
        std::memcpy(out.P2.mut_ptr<double>(), res.P2, sizeof(res.P2));
        std::memcpy(out.Q.mut_ptr<double>(), res.Q, sizeof(res.Q));
    }
    return out;
}

StereoRectifyUncalibWasmResult calib3d_stereo_rectify_uncalibrated(
    std::uintptr_t p1_ptr, int p1_dt, const std::vector<double>& p1_sh,
    std::uintptr_t p2_ptr, int p2_dt, const std::vector<double>& p2_sh,
    std::uintptr_t f_ptr, int f_dt, const std::vector<double>& f_sh,
    int image_width, int image_height, double threshold) {
    if (image_width <= 0 || image_height <= 0 || !std::isfinite(threshold)) {
        throw std::invalid_argument("Invalid image dimensions or threshold");
    }
    const auto v1 = WasmInputView::from_wasm_heap(p1_ptr, p1_dt, p1_sh);
    const auto v2 = WasmInputView::from_wasm_heap(p2_ptr, p2_dt, p2_sh);
    if (v1.shape.size() != 2 || v1.shape[1] != 2 ||
        v2.shape.size() != 2 || v2.shape[1] != 2 ||
        v1.shape[0] != v2.shape[0] || v1.n != v2.n) {
        throw std::invalid_argument("points1 and points2 must have matching (N, 2) shape");
    }
    const auto pts1 = view_as_const<double>(v1);
    const auto pts2 = view_as_const<double>(v2);
    const auto F = read_matrix_f64(f_ptr, f_dt, f_sh, 3, 3, "F");

    const auto res = slimcv::stereo_rectify_uncalibrated(
        pts1.data(), pts2.data(), v1.shape[0], F.data(), image_width, image_height, threshold);

    StereoRectifyUncalibWasmResult out;
    out.ok = res.ok;
    out.H1 = WasmArray::create<double>({3, 3});
    out.H2 = WasmArray::create<double>({3, 3});
    if (res.ok) {
        std::memcpy(out.H1.mut_ptr<double>(), res.H1, sizeof(res.H1));
        std::memcpy(out.H2.mut_ptr<double>(), res.H2, sizeof(res.H2));
    } else {
        const double eye[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        std::memcpy(out.H1.mut_ptr<double>(), eye, sizeof(eye));
        std::memcpy(out.H2.mut_ptr<double>(), eye, sizeof(eye));
    }
    return out;
}

WasmArray calib3d_stereo_bm(
    std::uintptr_t l_ptr, int l_dt, const std::vector<double>& l_sh,
    std::uintptr_t r_ptr, int r_dt, const std::vector<double>& r_sh,
    int num_disparities, int block_size, int min_disparity,
    int uniqueness_ratio, int speckle_window_size, int speckle_range, int prefilter_cap) {
    std::size_t hl = 0, wl = 0, hr = 0, wr = 0;
    const auto left_u8 = read_gray_u8(l_ptr, l_dt, l_sh, hl, wl, "left");
    const auto right_u8 = read_gray_u8(r_ptr, r_dt, r_sh, hr, wr, "right");
    if (hl != hr || wl != wr) {
        throw std::invalid_argument("left and right images must have identical spatial dimensions");
    }

    slimcv::StereoBmOptions opt;
    opt.num_disparities = num_disparities;
    opt.block_size = block_size;
    opt.min_disparity = min_disparity;
    opt.uniqueness_ratio = uniqueness_ratio;
    opt.speckle_window_size = speckle_window_size;
    opt.speckle_range = speckle_range;
    opt.prefilter_cap = prefilter_cap;

    WasmArray out = WasmArray::create<double>({hl, wl});
    if (!slimcv::stereo_bm_into(left_u8.data(), right_u8.data(), hl, wl, out.mut_ptr<double>(), opt)) {
        throw std::invalid_argument("stereo_bm failed for given inputs or parameters");
    }
    return out;
}

WasmArray calib3d_stereo_sgm(
    std::uintptr_t l_ptr, int l_dt, const std::vector<double>& l_sh,
    std::uintptr_t r_ptr, int r_dt, const std::vector<double>& r_sh,
    int min_disparity, int num_disparities, int P1, int P2, int census_radius,
    const std::string& mode, int uniqueness_ratio, int disp12_max_diff,
    int speckle_window_size, int speckle_range) {
    const auto sgm_mode = parse_sgm_mode(mode);
    std::size_t hl = 0, wl = 0, hr = 0, wr = 0;
    const auto left_u8 = read_gray_u8(l_ptr, l_dt, l_sh, hl, wl, "left");
    const auto right_u8 = read_gray_u8(r_ptr, r_dt, r_sh, hr, wr, "right");
    if (hl != hr || wl != wr) {
        throw std::invalid_argument("left and right images must have identical spatial dimensions");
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

    WasmArray out = WasmArray::create<double>({hl, wl});
    if (!slimcv::stereo_sgm_into(left_u8.data(), right_u8.data(), hl, wl, out.mut_ptr<double>(), opt)) {
        throw std::invalid_argument("stereo_sgm failed for given inputs or parameters");
    }
    return out;
}

WasmArray calib3d_filter_disparity_wls(
    std::uintptr_t d_ptr, int d_dt, const std::vector<double>& d_sh,
    std::uintptr_t g_ptr, int g_dt, const std::vector<double>& g_sh,
    double lambda_reg, double sigma_color, int min_disparity) {
    const auto dv = WasmInputView::from_wasm_heap(d_ptr, d_dt, d_sh);
    const auto gv = WasmInputView::from_wasm_heap(g_ptr, g_dt, g_sh);
    if (dv.shape.size() != 2 || (gv.shape.size() != 2 && gv.shape.size() != 3)) {
        throw std::invalid_argument("filter_disparity_wls requires 2D disparity and 2D/3D guide");
    }
    if (dv.shape[0] != gv.shape[0] || dv.shape[1] != gv.shape[1]) {
        throw std::invalid_argument("disparity and guide spatial dimensions must match");
    }
    const std::size_t h = dv.shape[0];
    const std::size_t w = dv.shape[1];
    const std::size_t ch = (gv.shape.size() == 3) ? gv.shape[2] : 1;

    const auto disp_f64 = view_as_const<double>(dv);
    auto guide_f64 = copy_cast_real<double>(gv.ptr, gv.n, gv.dtype);
    const bool is_float = (gv.dtype == WasmDType::Float32 || gv.dtype == WasmDType::Float64);
    if (is_float && gv.n > 0) {
        double min_v = guide_f64[0], max_v = guide_f64[0];
        for (std::size_t i = 1; i < gv.n; ++i) {
            if (std::isfinite(guide_f64[i])) {
                if (guide_f64[i] < min_v) min_v = guide_f64[i];
                if (guide_f64[i] > max_v) max_v = guide_f64[i];
            }
        }
        if (min_v >= 0.0 && max_v <= 1.0 && max_v > 0.0) {
            for (double& x : guide_f64) x *= 255.0;
        }
    }

    WasmArray out = WasmArray::create<double>({h, w});
    if (!slimcv::filter_disparity_wls_into(
            disp_f64.data(), guide_f64.data(), h, w, ch, out.mut_ptr<double>(),
            lambda_reg, sigma_color, min_disparity)) {
        throw std::invalid_argument("filter_disparity_wls failed");
    }
    return out;
}

WasmArray calib3d_reproject_image_to_3d(
    std::uintptr_t d_ptr, int d_dt, const std::vector<double>& d_sh,
    std::uintptr_t q_ptr, int q_dt, const std::vector<double>& q_sh,
    bool handle_missing_values, int min_disparity) {
    const auto dv = WasmInputView::from_wasm_heap(d_ptr, d_dt, d_sh);
    if (dv.shape.size() != 2 || dv.n != dv.shape[0] * dv.shape[1]) {
        throw std::invalid_argument("disparity must be a 2D array");
    }
    const auto disp_f64 = view_as_const<double>(dv);
    const auto Q = read_matrix_f64(q_ptr, q_dt, q_sh, 4, 4, "Q");
    const std::size_t h = dv.shape[0];
    const std::size_t w = dv.shape[1];

    WasmArray out = WasmArray::create<double>({h, w, 3});
    if (!slimcv::reproject_image_to_3d_into(
            disp_f64.data(), h, w, Q.data(), out.mut_ptr<double>(), handle_missing_values, min_disparity)) {
        throw std::invalid_argument("reproject_image_to_3d failed");
    }
    return out;
}

} // namespace

} // namespace slimcv::wasm::stereo_ext

EMSCRIPTEN_BINDINGS(slimcv_stereo_ext) {
    using namespace emscripten;
    using namespace slimcv::wasm::stereo_ext;

    value_object<StereoRectifyWasmResult>("calib3d_StereoRectifyResult")
        .field("ok", &StereoRectifyWasmResult::ok)
        .field("R1", &StereoRectifyWasmResult::R1)
        .field("R2", &StereoRectifyWasmResult::R2)
        .field("P1", &StereoRectifyWasmResult::P1)
        .field("P2", &StereoRectifyWasmResult::P2)
        .field("Q", &StereoRectifyWasmResult::Q);

    value_object<StereoRectifyUncalibWasmResult>("calib3d_StereoRectifyUncalibratedResult")
        .field("ok", &StereoRectifyUncalibWasmResult::ok)
        .field("H1", &StereoRectifyUncalibWasmResult::H1)
        .field("H2", &StereoRectifyUncalibWasmResult::H2);

    function("calib3d_stereo_rectify", &calib3d_stereo_rectify);
    function("calib3d_stereo_rectify_uncalibrated", &calib3d_stereo_rectify_uncalibrated);
    function("calib3d_stereo_bm", &calib3d_stereo_bm);
    function("calib3d_stereo_sgm", &calib3d_stereo_sgm);
    function("calib3d_filter_disparity_wls", &calib3d_filter_disparity_wls);
    function("calib3d_reproject_image_to_3d", &calib3d_reproject_image_to_3d);
}
