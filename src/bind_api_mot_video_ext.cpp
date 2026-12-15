#include "bind_api_common.hpp"
#include "bind_pixel_type.hpp"
#include "slimcv/tracking_mot_video.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nb = nanobind;
namespace b = slimcv::bindings;
namespace tr = slimcv::tracking;
using namespace nb::literals;

namespace {

std::string to_lower_ascii(std::string s) {
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

void ensure_real_numeric_dtype(const b::array& arr, const char* name) {
    const char kind = arr.dtype().kind();
    if (kind != 'f' && kind != 'i' && kind != 'u' && kind != 'b') {
        throw nb::type_error((std::string(name) + " must have a real numeric dtype").c_str());
    }
}

b::array native_contiguous_real(nb::handle obj, const char* name) {
    auto a = b::as_array(obj);
    ensure_real_numeric_dtype(a, name);
    b::check_array_storage_with_buffers(a);
    if (!b::is_native_byteorder(a.dtype())) {
        a = nb::cast<b::array>(a.attr("astype")(a.dtype().attr("newbyteorder")("=")));
    }
    return b::prepare_aligned_c_array(a, true, "unable to prepare contiguous array");
}

slimcv::GaussianBorder parse_border_mode(const std::string& mode) {
    const std::string key = to_lower_ascii(mode);
    if (key == "constant") return slimcv::GaussianBorder::constant;
    if (key == "nearest" || key == "edge") return slimcv::GaussianBorder::nearest;
    if (key == "reflect" || key == "grid-mirror") return slimcv::GaussianBorder::reflect;
    if (key == "mirror") return slimcv::GaussianBorder::mirror;
    if (key == "wrap") return slimcv::GaussianBorder::wrap;
    throw nb::value_error(("unsupported border_mode: '" + mode + "'").c_str());
}

b::array_t<double> tracks_to_array(const std::vector<double>& flat) {
    const Py_ssize_t k = static_cast<Py_ssize_t>(flat.size() / 6);
    auto out = b::alloc_c_array<double>({k, Py_ssize_t{6}});
    if (!flat.empty()) {
        std::memcpy(out.mutable_data(), flat.data(), flat.size() * sizeof(double));
    }
    return out;
}

std::vector<float> frame_to_gray_f32(
    const b::array& frame,
    std::size_t expected_h,
    std::size_t expected_w,
    const char* name) {
    if (frame.ndim() != 2 && frame.ndim() != 3) {
        throw nb::value_error((std::string(name) + " frames must be 2D (H, W) or 3D (H, W, C)").c_str());
    }
    const auto h = static_cast<std::size_t>(frame.shape(0));
    const auto w = static_cast<std::size_t>(frame.shape(1));
    if (h != expected_h || w != expected_w) {
        throw nb::value_error((std::string(name) + " frames must all have identical spatial dimensions").c_str());
    }
    const std::size_t c = (frame.ndim() == 3) ? static_cast<std::size_t>(frame.shape(2)) : 1;
    if (c != 1 && c != 3 && c != 4) {
        throw nb::value_error((std::string(name) + " 3D frames must have 1, 3, or 4 channels").c_str());
    }

    auto f32 = b::as_c_array<float>(frame);
    const float* src = f32.data();
    const std::size_t n = h * w;
    std::vector<float> gray(n);

    if (c == 1) {
        for (std::size_t i = 0; i < n; ++i) {
            if (!std::isfinite(src[i])) {
                throw nb::value_error((std::string(name) + " must contain only finite values").c_str());
            }
            gray[i] = src[i];
        }
    } else {
        for (std::size_t i = 0; i < n; ++i) {
            const float r = src[i * c + 0];
            const float g = src[i * c + 1];
            const float bl = src[i * c + 2];
            if (!std::isfinite(r) || !std::isfinite(g) || !std::isfinite(bl)) {
                throw nb::value_error((std::string(name) + " must contain only finite values").c_str());
            }
            gray[i] = 0.299f * r + 0.587f * g + 0.114f * bl;
        }
    }
    return gray;
}

struct PreparedFrames {
    std::vector<b::array> frames;
    std::vector<std::vector<float>> gray_storage;
    std::vector<tr::GrayFrameView> gray_views;
    std::size_t height = 0;
    std::size_t width = 0;
    std::size_t channels = 1;
    int ndim_per_frame = 2;
    int common_typenum = NPY_DOUBLE;
    bool same_dtype = true;
};

PreparedFrames extract_frames(nb::handle frames_obj, const char* fn_name) {
    PreparedFrames out;
    if (PyArray_Check(frames_obj.ptr())) {
        auto arr = native_contiguous_real(frames_obj, "frames");
        if (arr.ndim() != 3 && arr.ndim() != 4) {
            throw nb::value_error((std::string(fn_name) + ": stacked frames must be 3D (T, H, W) or 4D (T, H, W, C)").c_str());
        }
        const Py_ssize_t t_cnt = arr.shape(0);
        if (t_cnt <= 0) {
            throw nb::value_error((std::string(fn_name) + ": frames must not be empty").c_str());
        }
        out.frames.reserve(static_cast<std::size_t>(t_cnt));
        for (Py_ssize_t i = 0; i < t_cnt; ++i) {
            out.frames.push_back(native_contiguous_real(arr[i], "frames"));
        }
    } else {
        auto seq = b::snapshot_sequence_tuple(frames_obj, "frames must be a stacked array or sequence of frames");
        if (seq.empty()) {
            throw nb::value_error((std::string(fn_name) + ": frames must not be empty").c_str());
        }
        out.frames.reserve(seq.size());
        for (nb::handle item : seq) {
            out.frames.push_back(native_contiguous_real(item, "frames"));
        }
    }

    const auto& first = out.frames[0];
    if (first.ndim() != 2 && first.ndim() != 3) {
        throw nb::value_error((std::string(fn_name) + ": each frame must be 2D (H, W) or 3D (H, W, C)").c_str());
    }
    out.height = static_cast<std::size_t>(first.shape(0));
    out.width = static_cast<std::size_t>(first.shape(1));
    if (out.height < 4 || out.width < 4) {
        throw nb::value_error((std::string(fn_name) + ": frame dimensions must be at least 4x4").c_str());
    }
    out.ndim_per_frame = static_cast<int>(first.ndim());
    out.channels = (first.ndim() == 3) ? static_cast<std::size_t>(first.shape(2)) : 1;
    out.common_typenum = first.dtype().num();

    out.gray_storage.resize(out.frames.size());
    out.gray_views.resize(out.frames.size());
    for (std::size_t t = 0; t < out.frames.size(); ++t) {
        const auto& f = out.frames[t];
        if (static_cast<int>(f.ndim()) != out.ndim_per_frame) {
            throw nb::value_error((std::string(fn_name) + ": all frames must have matching rank").c_str());
        }
        const std::size_t ch = (f.ndim() == 3) ? static_cast<std::size_t>(f.shape(2)) : 1;
        if (ch != out.channels) {
            throw nb::value_error((std::string(fn_name) + ": all frames must have matching channel count").c_str());
        }
        if (f.dtype().num() != out.common_typenum) {
            out.same_dtype = false;
        }
        out.gray_storage[t] = frame_to_gray_f32(f, out.height, out.width, fn_name);
        out.gray_views[t] = tr::GrayFrameView{out.gray_storage[t].data()};
    }

    return out;
}

void extract_flow_planes_f64(
    nb::handle flow_obj,
    std::size_t expected_h,
    std::size_t expected_w,
    std::vector<double>& dy_out,
    std::vector<double>& dx_out,
    const char* name) {
    auto arr = native_contiguous_real(flow_obj, name);
    if (arr.ndim() != 3) {
        throw nb::value_error((std::string(name) + " must have shape (2, H, W) or (H, W, 2)").c_str());
    }
    const auto d0 = static_cast<std::size_t>(arr.shape(0));
    const auto d1 = static_cast<std::size_t>(arr.shape(1));
    const auto d2 = static_cast<std::size_t>(arr.shape(2));

    const bool is_chw = (d0 == 2 && d1 == expected_h && d2 == expected_w);
    const bool is_hwc = (!is_chw && d0 == expected_h && d1 == expected_w && d2 == 2);
    if (!is_chw && !is_hwc) {
        throw nb::value_error((std::string(name) + " must have shape (2, H, W) or (H, W, 2) matching image").c_str());
    }

    auto f64 = b::as_c_array<double>(arr);
    const double* p = f64.data();
    const std::size_t n_px = expected_h * expected_w;
    dy_out.resize(n_px);
    dx_out.resize(n_px);

    if (is_chw) {
        for (std::size_t i = 0; i < n_px; ++i) {
            const double vy = p[i];
            const double vx = p[n_px + i];
            if (!std::isfinite(vy) || !std::isfinite(vx)) {
                throw nb::value_error((std::string(name) + " must contain only finite values").c_str());
            }
            dy_out[i] = vy;
            dx_out[i] = vx;
        }
    } else {
        for (std::size_t i = 0; i < n_px; ++i) {
            const double vy = p[2 * i + 0];
            const double vx = p[2 * i + 1];
            if (!std::isfinite(vy) || !std::isfinite(vx)) {
                throw nb::value_error((std::string(name) + " must contain only finite values").c_str());
            }
            dy_out[i] = vy;
            dx_out[i] = vx;
        }
    }
}

void extract_flow_planes_f32_planar(
    nb::handle flow_obj,
    std::size_t expected_h,
    std::size_t expected_w,
    std::vector<float>& planar_out,
    const char* name) {
    std::vector<double> dy, dx;
    extract_flow_planes_f64(flow_obj, expected_h, expected_w, dy, dx, name);
    const std::size_t n_px = expected_h * expected_w;
    planar_out.resize(2 * n_px);
    for (std::size_t i = 0; i < n_px; ++i) {
        planar_out[i] = static_cast<float>(dy[i]);
        planar_out[n_px + i] = static_cast<float>(dx[i]);
    }
}

b::array_t<double> estimate_camera_trajectory_py(
    nb::handle frames_obj,
    const std::string& motion_model,
    int max_corners,
    double ransac_thresh) {
    tr::CameraMotionModel model;
    try {
        model = tr::parse_camera_motion_model(motion_model);
    } catch (const std::invalid_argument& e) {
        throw nb::value_error(e.what());
    }
    if (max_corners < 1) {
        throw nb::value_error("max_corners must be positive");
    }
    if (!std::isfinite(ransac_thresh) || ransac_thresh <= 0.0) {
        throw nb::value_error("ransac_thresh must be positive and finite");
    }

    PreparedFrames pf = extract_frames(frames_obj, "estimate_camera_trajectory");
    std::vector<double> traj;
    try {
        nb::gil_scoped_release release;
        traj = tr::estimate_camera_trajectory(
            pf.gray_views, pf.height, pf.width, model, max_corners, ransac_thresh);
    } catch (const std::invalid_argument& e) {
        throw nb::value_error(e.what());
    }

    const Py_ssize_t n_t = static_cast<Py_ssize_t>(pf.frames.size());
    auto out = b::alloc_c_array<double>({n_t, Py_ssize_t{3}, Py_ssize_t{3}});
    std::memcpy(out.mutable_data(), traj.data(), traj.size() * sizeof(double));
    return out;
}

b::array_t<double> smooth_camera_trajectory_py(
    nb::handle transforms_obj,
    int radius,
    const std::string& mode_str,
    double sigma) {
    tr::TrajectorySmoothMode mode;
    try {
        mode = tr::parse_trajectory_smooth_mode(mode_str);
    } catch (const std::invalid_argument& e) {
        throw nb::value_error(e.what());
    }
    if (radius < 0) {
        throw nb::value_error("radius must be non-negative");
    }
    if (!std::isfinite(sigma) || sigma < 0.0) {
        throw nb::value_error("sigma must be finite and non-negative");
    }

    auto raw = native_contiguous_real(transforms_obj, "transforms");
    if (raw.ndim() != 3 || raw.shape(1) != 3 || raw.shape(2) != 3) {
        throw nb::value_error("transforms must have shape (T, 3, 3)");
    }
    const auto n_frames = static_cast<std::size_t>(raw.shape(0));
    auto f64 = b::as_c_array<double>(raw);

    std::vector<double> smoothed;
    try {
        const double* ptr = f64.data();
        nb::gil_scoped_release release;
        smoothed = tr::smooth_camera_trajectory(ptr, n_frames, radius, mode, sigma);
    } catch (const std::invalid_argument& e) {
        throw nb::value_error(e.what());
    }

    auto out = b::alloc_c_array<double>({raw.shape(0), Py_ssize_t{3}, Py_ssize_t{3}});
    if (!smoothed.empty()) {
        std::memcpy(out.mutable_data(), smoothed.data(), smoothed.size() * sizeof(double));
    }
    return out;
}

b::array stabilize_frame_sequence_py(
    nb::handle frames_obj,
    int radius,
    const std::string& motion_model_str,
    const std::string& border_mode_str,
    double crop_ratio) {
    tr::CameraMotionModel motion_model;
    try {
        motion_model = tr::parse_camera_motion_model(motion_model_str);
    } catch (const std::invalid_argument& e) {
        throw nb::value_error(e.what());
    }
    const auto border = parse_border_mode(border_mode_str);
    if (radius < 0) {
        throw nb::value_error("radius must be non-negative");
    }
    if (!std::isfinite(crop_ratio) || crop_ratio < 0.0 || crop_ratio >= 0.5) {
        throw nb::value_error("crop_ratio must be in [0.0, 0.5)");
    }

    PreparedFrames pf = extract_frames(frames_obj, "stabilize_frame_sequence");
    const std::size_t n_frames = pf.frames.size();
    const std::size_t h = pf.height;
    const std::size_t w = pf.width;
    const std::size_t c = pf.channels;

    const bool use_common = pf.same_dtype && pf.common_typenum != NPY_HALF;
    const int target_typenum = use_common ? pf.common_typenum : NPY_DOUBLE;

    std::vector<Py_ssize_t> out_shape = (pf.ndim_per_frame == 3)
        ? std::vector<Py_ssize_t>{static_cast<Py_ssize_t>(n_frames), static_cast<Py_ssize_t>(h),
                                  static_cast<Py_ssize_t>(w), static_cast<Py_ssize_t>(c)}
        : std::vector<Py_ssize_t>{static_cast<Py_ssize_t>(n_frames), static_cast<Py_ssize_t>(h),
                                  static_cast<Py_ssize_t>(w)};

    b::array out;
    if (target_typenum == NPY_DOUBLE) {
        out = b::alloc_c_array<double>(out_shape);
    } else {
        out = b::empty_c_array(pf.frames[0].dtype(), out_shape.data(), static_cast<int>(out_shape.size()));
    }
    const slimcv::PixelType pt = b::pixel_type(out.dtype());

    std::vector<b::array_t<double, b::array::c_style>> f64_holders;
    std::vector<const void*> src_ptrs(n_frames);
    std::vector<void*> dst_ptrs(n_frames);
    const std::size_t frame_bytes = h * w * c * static_cast<std::size_t>(out.dtype().itemsize());
    auto* dst_base = static_cast<std::uint8_t*>(out.mutable_data());

    if (use_common) {
        for (std::size_t t = 0; t < n_frames; ++t) {
            src_ptrs[t] = pf.frames[t].data();
            dst_ptrs[t] = dst_base + t * frame_bytes;
        }
    } else {
        f64_holders.reserve(n_frames);
        for (std::size_t t = 0; t < n_frames; ++t) {
            f64_holders.push_back(b::as_c_array<double>(pf.frames[t]));
            src_ptrs[t] = f64_holders.back().data();
            dst_ptrs[t] = dst_base + t * frame_bytes;
        }
    }

    bool ok = false;
    try {
        nb::gil_scoped_release release;
        ok = tr::stabilize_frame_sequence_into(
            src_ptrs, dst_ptrs, pf.gray_views, pt, h, w, c,
            radius, motion_model, border, crop_ratio);
    } catch (const std::invalid_argument& e) {
        throw nb::value_error(e.what());
    }
    if (!ok) {
        throw std::runtime_error("stabilize_frame_sequence execution failed");
    }
    if (pf.same_dtype && pf.common_typenum == NPY_HALF) {
        auto np = nb::module_::import_("numpy");
        return b::as_array(out.attr("astype")(np.attr("float16")));
    }
    return out;
}

b::array warp_flow_py(
    nb::handle image_obj,
    nb::handle flow_obj,
    const std::string& border_mode_str,
    double cval) {
    const auto border = parse_border_mode(border_mode_str);
    if (!std::isfinite(cval)) {
        throw nb::value_error("cval must be finite");
    }

    auto img = native_contiguous_real(image_obj, "image");
    if (img.ndim() != 2 && img.ndim() != 3) {
        throw nb::value_error("image must be 2D (H, W) or 3D (H, W, C)");
    }
    const auto h = static_cast<std::size_t>(img.shape(0));
    const auto w = static_cast<std::size_t>(img.shape(1));
    const auto c = (img.ndim() == 3) ? static_cast<std::size_t>(img.shape(2)) : 1;
    if (h == 0 || w == 0 || c == 0) {
        throw nb::value_error("image dimensions must be positive");
    }

    std::vector<double> dy, dx;
    extract_flow_planes_f64(flow_obj, h, w, dy, dx, "flow");

    std::vector<Py_ssize_t> out_shape(img.shape(), img.shape() + img.ndim());
    const bool is_f16 = (img.dtype().num() == NPY_HALF);

    b::array src_work = is_f16 ? b::array(b::as_c_array<float>(img)) : img;
    b::array out = b::empty_c_array(src_work.dtype(), out_shape.data(), static_cast<int>(out_shape.size()));
    const slimcv::PixelType pt = b::pixel_type(src_work.dtype());

    const void* src_ptr = src_work.data();
    void* dst_ptr = out.mutable_data();
    bool ok = false;
    try {
        b::optional_gil_release release(h * w >= 1024);
        ok = tr::warp_flow_into(src_ptr, dst_ptr, pt, h, w, c, dy.data(), dx.data(), border, cval);
    } catch (const std::invalid_argument& e) {
        throw nb::value_error(e.what());
    }
    if (!ok) {
        throw std::runtime_error("warp_flow execution failed");
    }

    if (is_f16) {
        auto np = nb::module_::import_("numpy");
        return b::as_array(out.attr("astype")(np.attr("float16")));
    }
    return out;
}

b::array interpolate_frame_flow_py(
    nb::handle frame0_obj,
    nb::handle frame1_obj,
    nb::object flow01_obj,
    nb::object flow10_obj,
    double t) {
    if (!std::isfinite(t) || t < 0.0 || t > 1.0) {
        throw nb::value_error("t must be finite and in [0, 1]");
    }

    auto f0_raw = native_contiguous_real(frame0_obj, "frame0");
    auto f1_raw = native_contiguous_real(frame1_obj, "frame1");
    if (f0_raw.ndim() != 2 && f0_raw.ndim() != 3) {
        throw nb::value_error("frame0 and frame1 must be 2D (H, W) or 3D (H, W, C)");
    }
    if (f0_raw.ndim() != f1_raw.ndim()) {
        throw nb::value_error("frame0 and frame1 must have identical shapes");
    }
    for (Py_ssize_t d = 0; d < f0_raw.ndim(); ++d) {
        if (f0_raw.shape(d) != f1_raw.shape(d)) {
            throw nb::value_error("frame0 and frame1 must have identical shapes");
        }
    }

    const auto h = static_cast<std::size_t>(f0_raw.shape(0));
    const auto w = static_cast<std::size_t>(f0_raw.shape(1));
    const auto c = (f0_raw.ndim() == 3) ? static_cast<std::size_t>(f0_raw.shape(2)) : 1;
    if (h < 2 || w < 2 || c == 0) {
        throw nb::value_error("frame dimensions must be at least 2x2 with channels >= 1");
    }

    std::vector<float> f01_planar, f10_planar;
    const float* f01_ptr = nullptr;
    const float* f10_ptr = nullptr;
    if (!flow01_obj.is_none()) {
        extract_flow_planes_f32_planar(flow01_obj, h, w, f01_planar, "flow01");
        f01_ptr = f01_planar.data();
    }
    if (!flow10_obj.is_none()) {
        extract_flow_planes_f32_planar(flow10_obj, h, w, f10_planar, "flow10");
        f10_ptr = f10_planar.data();
    }

    std::vector<float> gray0, gray1;
    const float* g0_ptr = nullptr;
    const float* g1_ptr = nullptr;
    if (!f01_ptr || !f10_ptr) {
        if (c != 1 && c != 3 && c != 4) {
            throw nb::value_error("automatic optical flow requires 1, 3, or 4 channels");
        }
        gray0 = frame_to_gray_f32(f0_raw, h, w, "frame0");
        gray1 = frame_to_gray_f32(f1_raw, h, w, "frame1");
        g0_ptr = gray0.data();
        g1_ptr = gray1.data();
    }

    auto f0_f64 = b::as_c_array<double>(f0_raw);
    auto f1_f64 = b::as_c_array<double>(f1_raw);
    const std::size_t total = h * w * c;
    std::vector<double> out_buf(total, 0.0);

    bool ok = false;
    try {
        const double* f0_ptr = f0_f64.data();
        const double* f1_ptr = f1_f64.data();
        nb::gil_scoped_release release;
        ok = tr::interpolate_frame_flow_f64(
            f0_ptr, f1_ptr,
            g0_ptr, g1_ptr, f01_ptr, f10_ptr,
            out_buf.data(), h, w, c, t);
    } catch (const std::invalid_argument& e) {
        throw nb::value_error(e.what());
    }
    if (!ok) {
        throw std::runtime_error("interpolate_frame_flow execution failed");
    }

    std::vector<Py_ssize_t> out_shape(f0_raw.shape(), f0_raw.shape() + f0_raw.ndim());
    const bool same_dtype = (f0_raw.dtype().num() == f1_raw.dtype().num());
    const int target_typenum = same_dtype ? f0_raw.dtype().num() : NPY_DOUBLE;

    if (target_typenum == NPY_UBYTE) {
        auto out = b::alloc_c_array<std::uint8_t>(out_shape);
        std::uint8_t* dst = out.mutable_data();
        for (std::size_t i = 0; i < total; ++i) {
            dst[i] = static_cast<std::uint8_t>(std::clamp(std::llround(out_buf[i]), 0LL, 255LL));
        }
        return out;
    }
    if (target_typenum == NPY_USHORT) {
        auto out = b::alloc_c_array<std::uint16_t>(out_shape);
        std::uint16_t* dst = out.mutable_data();
        for (std::size_t i = 0; i < total; ++i) {
            dst[i] = static_cast<std::uint16_t>(std::clamp(std::llround(out_buf[i]), 0LL, 65535LL));
        }
        return out;
    }
    if (target_typenum == NPY_FLOAT || target_typenum == NPY_HALF) {
        auto out = b::alloc_c_array<float>(out_shape);
        float* dst = out.mutable_data();
        for (std::size_t i = 0; i < total; ++i) {
            dst[i] = static_cast<float>(out_buf[i]);
        }
        if (target_typenum == NPY_HALF) {
            auto np = nb::module_::import_("numpy");
            return b::as_array(out.attr("astype")(np.attr("float16")));
        }
        return out;
    }
    if (target_typenum == NPY_DOUBLE) {
        auto out = b::alloc_c_array<double>(out_shape);
        std::memcpy(out.mutable_data(), out_buf.data(), total * sizeof(double));
        return out;
    }

    auto out_f64 = b::alloc_c_array<double>(out_shape);
    std::memcpy(out_f64.mutable_data(), out_buf.data(), total * sizeof(double));
    if (f0_raw.dtype().kind() == 'i' || f0_raw.dtype().kind() == 'u') {
        double* p = out_f64.mutable_data();
        for (std::size_t i = 0; i < total; ++i) {
            p[i] = std::round(p[i]);
        }
    }
    return b::as_array(out_f64.attr("astype")(f0_raw.dtype()));
}

} // namespace

void bind_mot_video_tracking(nb::module_& sub, nb::list& names) {
    nb::class_<tr::MultiObjectTracker>(sub, "MultiObjectTracker")
        .def(nb::new_([](int max_age, int min_hits, double iou_threshold,
                         double high_thresh, double low_thresh,
                         double appearance_weight, double gate_mahalanobis) {
            try {
                return std::make_unique<tr::MultiObjectTracker>(
                    max_age, min_hits, iou_threshold,
                    high_thresh, low_thresh, appearance_weight, gate_mahalanobis);
            } catch (const std::invalid_argument& e) {
                throw nb::value_error(e.what());
            }
        }),
        "max_age"_a = 30,
        "min_hits"_a = 3,
        "iou_threshold"_a = 0.3,
        "high_thresh"_a = 0.5,
        "low_thresh"_a = 0.1,
        "appearance_weight"_a = 0.0,
        "gate_mahalanobis"_a = 9.488)
        .def_prop_ro("frame_count", &tr::MultiObjectTracker::frame_count)
        .def_prop_ro("next_id", &tr::MultiObjectTracker::next_id)
        .def_prop_ro("max_age", &tr::MultiObjectTracker::max_age)
        .def_prop_ro("min_hits", &tr::MultiObjectTracker::min_hits)
        .def("reset", &tr::MultiObjectTracker::reset)
        .def("active_tracks", [](const tr::MultiObjectTracker& self) {
            return tracks_to_array(self.active_tracks());
        })
        .def("update", [](tr::MultiObjectTracker& self,
                          nb::handle detections_obj,
                          nb::object scores_obj,
                          nb::object embeddings_obj,
                          nb::object class_ids_obj) {
            auto det_raw = native_contiguous_real(detections_obj, "detections");
            if (det_raw.ndim() != 2 || det_raw.shape(1) != 4) {
                throw nb::value_error("detections must have shape (N, 4)");
            }
            const auto n_dets = static_cast<std::size_t>(det_raw.shape(0));
            auto det_f64 = b::as_c_array<double>(det_raw);

            b::array_t<double, b::array::c_style> scores_f64;
            const double* scores_ptr = nullptr;
            if (!scores_obj.is_none()) {
                auto sc_raw = native_contiguous_real(scores_obj, "scores");
                if (sc_raw.ndim() != 1 || static_cast<std::size_t>(sc_raw.shape(0)) != n_dets) {
                    throw nb::value_error("scores must have shape (N,) matching detections");
                }
                scores_f64 = b::as_c_array<double>(sc_raw);
                scores_ptr = scores_f64.data();
            }

            b::array_t<double, b::array::c_style> emb_f64;
            const double* emb_ptr = nullptr;
            std::size_t emb_dim = 0;
            if (!embeddings_obj.is_none()) {
                auto em_raw = native_contiguous_real(embeddings_obj, "embeddings");
                if (em_raw.ndim() != 2 ||
                    static_cast<std::size_t>(em_raw.shape(0)) != n_dets ||
                    em_raw.shape(1) <= 0) {
                    throw nb::value_error("embeddings must have shape (N, D) with D > 0");
                }
                emb_dim = static_cast<std::size_t>(em_raw.shape(1));
                emb_f64 = b::as_c_array<double>(em_raw);
                emb_ptr = emb_f64.data();
            }

            b::array_t<std::int64_t, b::array::c_style> cls_i64;
            const std::int64_t* cls_ptr = nullptr;
            if (!class_ids_obj.is_none()) {
                auto cl_raw = native_contiguous_real(class_ids_obj, "class_ids");
                if (cl_raw.ndim() != 1 || static_cast<std::size_t>(cl_raw.shape(0)) != n_dets) {
                    throw nb::value_error("class_ids must have shape (N,) matching detections");
                }
                cls_i64 = b::as_c_array<std::int64_t>(cl_raw);
                cls_ptr = cls_i64.data();
            }

            std::vector<double> res;
            try {
                const double* det_ptr = det_f64.data();
                b::optional_gil_release release(n_dets >= 64);
                res = self.update(det_ptr, n_dets, scores_ptr, emb_ptr, emb_dim, cls_ptr);
            } catch (const std::invalid_argument& e) {
                throw nb::value_error(e.what());
            }
            return tracks_to_array(res);
        },
        "detections"_a,
        "scores"_a = nb::none(),
        "embeddings"_a = nb::none(),
        "class_ids"_a = nb::none());
    names.append("MultiObjectTracker");

    sub.def("estimate_camera_trajectory", &estimate_camera_trajectory_py,
            "frames"_a,
            "motion_model"_a = "affine",
            "max_corners"_a = 300,
            "ransac_thresh"_a = 3.0);
    names.append("estimate_camera_trajectory");

    sub.def("smooth_camera_trajectory", &smooth_camera_trajectory_py,
            "transforms"_a,
            "radius"_a = 15,
            "mode"_a = "gaussian",
            "sigma"_a = 0.0);
    names.append("smooth_camera_trajectory");

    sub.def("stabilize_frame_sequence", &stabilize_frame_sequence_py,
            "frames"_a,
            "radius"_a = 15,
            "motion_model"_a = "affine",
            "border_mode"_a = "reflect",
            "crop_ratio"_a = 0.0);
    names.append("stabilize_frame_sequence");

    sub.def("warp_flow", &warp_flow_py,
            "image"_a,
            "flow"_a,
            "border_mode"_a = "nearest",
            "cval"_a = 0.0);
    names.append("warp_flow");

    sub.def("interpolate_frame_flow", &interpolate_frame_flow_py,
            "frame0"_a,
            "frame1"_a,
            "flow01"_a = nb::none(),
            "flow10"_a = nb::none(),
            "t"_a = 0.5);
    names.append("interpolate_frame_flow");

    static PyMethodDef mot_video_functions[] = {
        SLIMCV_EXPOSE_SIGNATURE(estimate_camera_trajectory, "frames, motion_model='affine', max_corners=300, ransac_thresh=3.0"),
        SLIMCV_EXPOSE_SIGNATURE(smooth_camera_trajectory, "transforms, radius=15, mode='gaussian', sigma=0.0"),
        SLIMCV_EXPOSE_SIGNATURE(stabilize_frame_sequence, "frames, radius=15, motion_model='affine', border_mode='reflect', crop_ratio=0.0"),
        SLIMCV_EXPOSE_SIGNATURE(warp_flow, "image, flow, border_mode='nearest', cval=0.0"),
        SLIMCV_EXPOSE_SIGNATURE(interpolate_frame_flow, "frame0, frame1, flow01=None, flow10=None, t=0.5"),
    };
    for (auto& def : mot_video_functions) {
        b::expose_signature(sub, def);
    }
}
