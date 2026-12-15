#include "bind_api_common.hpp"
#include "slimcv/optical_flow_fast.hpp"

#include <nanobind/stl/string.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace nb = nanobind;
namespace b = slimcv::bindings;
using namespace nb::literals;

namespace {

struct GrayImageF32 {
    std::size_t height = 0;
    std::size_t width = 0;
    std::vector<float> data;
};

GrayImageF32 to_gray_f32(nb::handle obj, const char* name) {
    auto arr = b::as_array(obj);
    b::check_array_storage_with_buffers(arr);
    if (!b::is_native_byteorder(arr.dtype())) {
        arr = nb::cast<b::array>(arr.attr("astype")(arr.dtype().attr("newbyteorder")("=")));
    }
    if (arr.ndim() != 2 && arr.ndim() != 3) {
        throw nb::value_error((std::string(name) + " must be a 2D (H, W) or 3D (H, W, C) image").c_str());
    }
    const Py_ssize_t h = arr.shape(0);
    const Py_ssize_t w = arr.shape(1);
    if (h < 2 || w < 2) {
        throw nb::value_error((std::string(name) + " must have height >= 2 and width >= 2").c_str());
    }
    const Py_ssize_t c = (arr.ndim() == 3) ? arr.shape(2) : 1;
    if (c != 1 && c != 3 && c != 4) {
        throw nb::value_error((std::string(name) + " 3D image must have 1, 3, or 4 channels").c_str());
    }

    auto f32 = b::as_c_array<float>(arr);
    const float* src = f32.data();
    const std::size_t hs = static_cast<std::size_t>(h);
    const std::size_t ws = static_cast<std::size_t>(w);
    const std::size_t cs = static_cast<std::size_t>(c);
    const std::size_t n = hs * ws;

    GrayImageF32 out;
    out.height = hs;
    out.width = ws;
    out.data.resize(n);

    if (cs == 1) {
        for (std::size_t i = 0; i < n; ++i) {
            if (!std::isfinite(src[i])) {
                throw nb::value_error((std::string(name) + " must contain only finite values").c_str());
            }
            out.data[i] = src[i];
        }
    } else {
        for (std::size_t i = 0; i < n; ++i) {
            const float r = src[i * cs + 0];
            const float g = src[i * cs + 1];
            const float bl = src[i * cs + 2];
            if (!std::isfinite(r) || !std::isfinite(g) || !std::isfinite(bl)) {
                throw nb::value_error((std::string(name) + " must contain only finite values").c_str());
            }
            out.data[i] = 0.299f * r + 0.587f * g + 0.114f * bl;
        }
    }
    return out;
}

std::pair<int, int> parse_win_size(nb::handle obj) {
    if (PyIndex_Check(obj.ptr()) &&
        (!PyArray_Check(obj.ptr()) || nb::borrow<b::array>(obj).ndim() == 0)) {
        const Py_ssize_t v = PyNumber_AsSsize_t(obj.ptr(), PyExc_OverflowError);
        if (v == -1 && PyErr_Occurred()) {
            throw nb::python_error();
        }
        if (v < 1 || v > 1024) {
            throw nb::value_error("win_size entries must be in 1..1024");
        }
        return {static_cast<int>(v), static_cast<int>(v)};
    }
    auto seq = b::snapshot_sequence_tuple(obj, "win_size must be a 2-tuple (width, height)");
    if (seq.size() != 2) {
        throw nb::value_error("win_size must have length 2");
    }
    int vals[2]{0, 0};
    for (std::size_t i = 0; i < 2; ++i) {
        if (!PyIndex_Check(seq[i].ptr())) {
            throw nb::value_error("win_size entries must be integers");
        }
        const Py_ssize_t v = PyNumber_AsSsize_t(seq[i].ptr(), PyExc_OverflowError);
        if (v == -1 && PyErr_Occurred()) {
            throw nb::python_error();
        }
        if (v < 1 || v > 1024) {
            throw nb::value_error("win_size entries must be in 1..1024");
        }
        vals[i] = static_cast<int>(v);
    }
    return {vals[0], vals[1]};
}

slimcv::DisPreset parse_dis_preset(const std::string& preset) {
    if (preset == "ultrafast") return slimcv::DisPreset::ultrafast;
    if (preset == "fast") return slimcv::DisPreset::fast;
    if (preset == "medium") return slimcv::DisPreset::medium;
    throw nb::value_error(("unsupported DIS preset: '" + preset + "'; expected 'ultrafast', 'fast', or 'medium'").c_str());
}

template<class T>
nb::tuple run_pyrlk_typed(
    const GrayImageF32& prev_img,
    const GrayImageF32& next_img,
    nb::handle prev_pts_obj,
    nb::handle next_pts_obj,
    const slimcv::PyrLkOptions& opts) {
    auto p_arr = b::as_c_array<T>(prev_pts_obj);
    if (p_arr.ndim() != 2 || p_arr.shape(1) != 2) {
        throw nb::value_error("prev_pts must have shape (N, 2)");
    }
    const Py_ssize_t n_pts_s = p_arr.shape(0);
    const std::size_t n_pts = static_cast<std::size_t>(n_pts_s);

    auto out_pts = b::alloc_c_array<T>({n_pts_s, Py_ssize_t{2}});
    auto out_status = b::alloc_c_array<bool>({n_pts_s});
    auto out_err = b::alloc_c_array<T>({n_pts_s});

    bool has_guess = false;
    if (!next_pts_obj.is_none()) {
        auto g_arr = b::as_c_array<T>(next_pts_obj);
        if (g_arr.ndim() != 2 || g_arr.shape(0) != n_pts_s || g_arr.shape(1) != 2) {
            throw nb::value_error("next_pts must have shape (N, 2) matching prev_pts");
        }
        std::copy_n(g_arr.data(), 2 * n_pts, out_pts.mutable_data());
        has_guess = true;
    }

    if (n_pts == 0) {
        return nb::make_tuple(out_pts, out_status, out_err);
    }

    std::vector<std::uint8_t> st_buf(n_pts, 0);
    const T* p_ptr = p_arr.data();
    T* out_ptr = out_pts.mutable_data();
    T* err_ptr = out_err.mutable_data();

    bool ok = false;
    {
        b::optional_gil_release release(prev_img.height * prev_img.width >= 1024 || n_pts >= 32);
        ok = slimcv::optical_flow_pyrlk_into<T>(
            prev_img.data.data(),
            next_img.data.data(),
            prev_img.height,
            prev_img.width,
            p_ptr,
            out_ptr,
            st_buf.data(),
            err_ptr,
            n_pts,
            has_guess,
            opts);
    }
    if (!ok) {
        throw nb::value_error("optical_flow_pyrlk execution failed");
    }

    bool* st_out = out_status.mutable_data();
    for (std::size_t i = 0; i < n_pts; ++i) {
        st_out[i] = (st_buf[i] != 0);
    }
    return nb::make_tuple(out_pts, out_status, out_err);
}

nb::tuple optical_flow_pyrlk_py(
    nb::handle prev_img_obj,
    nb::handle next_img_obj,
    nb::handle prev_pts_obj,
    nb::handle next_pts_obj,
    nb::handle win_size_obj,
    int max_level,
    int max_iters,
    double eps,
    double min_eig_threshold,
    nb::handle fb_threshold_obj) {
    auto prev_img = to_gray_f32(prev_img_obj, "prev_img");
    auto next_img = to_gray_f32(next_img_obj, "next_img");
    if (prev_img.height != next_img.height || prev_img.width != next_img.width) {
        throw nb::value_error("prev_img and next_img must have identical spatial dimensions");
    }

    const auto [win_w, win_h] = parse_win_size(win_size_obj);
    if (max_level < 0 || max_iters < 1) {
        throw nb::value_error("max_level must be >= 0 and max_iters must be >= 1");
    }
    if (!std::isfinite(eps) || eps < 0.0 || !std::isfinite(min_eig_threshold) || min_eig_threshold < 0.0) {
        throw nb::value_error("eps and min_eig_threshold must be finite and non-negative");
    }

    double fb_threshold = -1.0;
    if (!fb_threshold_obj.is_none()) {
        fb_threshold = nb::cast<double>(fb_threshold_obj);
        if (!std::isfinite(fb_threshold) || fb_threshold < 0.0) {
            throw nb::value_error("fb_threshold must be finite and non-negative");
        }
    }

    slimcv::PyrLkOptions opts;
    opts.win_w = win_w;
    opts.win_h = win_h;
    opts.max_level = max_level;
    opts.max_iters = max_iters;
    opts.eps = eps;
    opts.min_eig_threshold = min_eig_threshold;
    opts.fb_threshold = fb_threshold;

    auto pts_probe = b::as_array(prev_pts_obj);
    b::check_array_storage_with_buffers(pts_probe);
    const bool use_f32 = (pts_probe.dtype().num() == NPY_FLOAT);
    if (use_f32) {
        return run_pyrlk_typed<float>(prev_img, next_img, pts_probe, next_pts_obj, opts);
    }
    return run_pyrlk_typed<double>(prev_img, next_img, pts_probe, next_pts_obj, opts);
}

b::array optical_flow_dis_py(
    nb::handle prev_img_obj,
    nb::handle next_img_obj,
    const std::string& preset,
    nb::handle finest_scale_obj,
    int patch_size,
    nb::handle patch_stride_obj,
    int grad_descent_iters,
    int variational_refinement_iters,
    double alpha,
    double delta,
    double gamma) {
    auto prev_img = to_gray_f32(prev_img_obj, "prev_img");
    auto next_img = to_gray_f32(next_img_obj, "next_img");
    if (prev_img.height != next_img.height || prev_img.width != next_img.width) {
        throw nb::value_error("prev_img and next_img must have identical spatial dimensions");
    }

    slimcv::DisOptions opts;
    opts.preset = parse_dis_preset(preset);
    if (!finest_scale_obj.is_none()) {
        const int fs = nb::cast<int>(finest_scale_obj);
        if (fs < 0) {
            throw nb::value_error("finest_scale must be >= 0");
        }
        opts.finest_scale = fs;
    }
    if (patch_size < 2) {
        throw nb::value_error("patch_size must be >= 2");
    }
    opts.patch_size = patch_size;
    if (!patch_stride_obj.is_none()) {
        const int ps = nb::cast<int>(patch_stride_obj);
        if (ps < 1) {
            throw nb::value_error("patch_stride must be >= 1");
        }
        opts.patch_stride = ps;
    }
    if (grad_descent_iters < 0 || variational_refinement_iters < 0) {
        throw nb::value_error("iteration counts must be non-negative");
    }
    if (!std::isfinite(alpha) || alpha < 0.0 ||
        !std::isfinite(delta) || delta < 0.0 ||
        !std::isfinite(gamma) || gamma < 0.0) {
        throw nb::value_error("alpha, delta, and gamma must be finite and non-negative");
    }
    opts.grad_descent_iters = grad_descent_iters;
    opts.variational_refinement_iters = variational_refinement_iters;
    opts.alpha = alpha;
    opts.delta = delta;
    opts.gamma = gamma;

    const Py_ssize_t h_s = static_cast<Py_ssize_t>(prev_img.height);
    const Py_ssize_t w_s = static_cast<Py_ssize_t>(prev_img.width);
    auto out = b::alloc_c_array<float>({Py_ssize_t{2}, h_s, w_s});
    float* out_ptr = out.mutable_data();

    bool ok = false;
    {
        b::optional_gil_release release(prev_img.height * prev_img.width >= 1024);
        ok = slimcv::optical_flow_dis_into(
            prev_img.data.data(),
            next_img.data.data(),
            out_ptr,
            prev_img.height,
            prev_img.width,
            opts);
    }
    if (!ok) {
        throw nb::value_error("optical_flow_dis execution failed");
    }
    return out;
}

} // namespace

void bind_optical_flow_registration(nb::module_& sub, nb::list& names) {
    sub.def(
        "optical_flow_pyrlk",
        &optical_flow_pyrlk_py,
        "prev_img"_a,
        "next_img"_a,
        "prev_pts"_a,
        "next_pts"_a = nb::none(),
        nb::kw_only(),
        "win_size"_a = nb::make_tuple(21, 21),
        "max_level"_a = 3,
        "max_iters"_a = 30,
        "eps"_a = 0.01,
        "min_eig_threshold"_a = 1e-4,
        "fb_threshold"_a = nb::none());
    names.append("optical_flow_pyrlk");

    sub.def(
        "optical_flow_dis",
        &optical_flow_dis_py,
        "prev_img"_a,
        "next_img"_a,
        nb::kw_only(),
        "preset"_a = "fast",
        "finest_scale"_a = nb::none(),
        "patch_size"_a = 8,
        "patch_stride"_a = nb::none(),
        "grad_descent_iters"_a = 16,
        "variational_refinement_iters"_a = 5,
        "alpha"_a = 20.0,
        "delta"_a = 5.0,
        "gamma"_a = 10.0);
    names.append("optical_flow_dis");
}
