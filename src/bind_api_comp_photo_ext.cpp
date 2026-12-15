#include "bind_api_common.hpp"
#include "bind_pixel_type.hpp"
#include "slimcv/comp_photo.hpp"
#include "slimcv/convert.hpp"

#include <nanobind/stl/string.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

namespace b = nanobind;
namespace sb = slimcv::bindings;
using namespace b::literals;

namespace {

using Shape = std::vector<Py_ssize_t>;

sb::array native_contiguous(b::handle obj) {
    auto a = sb::as_array(obj);
    sb::check_array_storage_with_buffers(a);
    if (sb::has_object(a.dtype()) || a.dtype().kind() == 'c') {
        throw b::type_error("expected a real-valued numeric array");
    }
    if (!sb::is_native_byteorder(a.dtype())) {
        a = b::cast<sb::array>(a.attr("astype")(a.dtype().attr("newbyteorder")("=")));
    }
    return sb::prepare_aligned_c_array(a, true, "unable to prepare contiguous array");
}

void collect_image_stack(
    b::handle obj,
    const char* fn_name,
    std::vector<sb::array>& out_frames,
    std::size_t& h,
    std::size_t& w,
    std::size_t& c,
    bool& has_channel_dim,
    bool& all_f32) {
    out_frames.clear();
    all_f32 = true;

    if (PyArray_Check(obj.ptr())) {
        auto arr = native_contiguous(obj);
        if (arr.ndim() != 3 && arr.ndim() != 4) {
            throw b::value_error((std::string(fn_name) + " array input must have shape (N, H, W) or (N, H, W, C)").c_str());
        }
        const Py_ssize_t n = arr.shape(0);
        if (n <= 0) {
            throw b::value_error((std::string(fn_name) + " requires at least 1 frame").c_str());
        }
        has_channel_dim = (arr.ndim() == 4);
        h = static_cast<std::size_t>(arr.shape(1));
        w = static_cast<std::size_t>(arr.shape(2));
        c = has_channel_dim ? static_cast<std::size_t>(arr.shape(3)) : 1;
        if (h == 0 || w == 0 || c == 0) {
            throw b::value_error((std::string(fn_name) + " frame dimensions must be non-empty").c_str());
        }
        all_f32 = (arr.dtype().num() == NPY_FLOAT);
        out_frames.reserve(static_cast<std::size_t>(n));
        for (Py_ssize_t i = 0; i < n; ++i) {
            out_frames.push_back(native_contiguous(arr[i]));
        }
        return;
    }

    auto seq = sb::snapshot_sequence_tuple(obj, "expected a sequence of frames or a 3D/4D array");
    if (seq.empty()) {
        throw b::value_error((std::string(fn_name) + " requires at least 1 frame").c_str());
    }
    out_frames.reserve(seq.size());
    for (std::size_t i = 0; i < seq.size(); ++i) {
        auto f = native_contiguous(seq[i]);
        if (f.ndim() != 2 && f.ndim() != 3) {
            throw b::value_error((std::string(fn_name) + " frames must be 2D (H, W) or 3D (H, W, C)").c_str());
        }
        const bool f_has_c = (f.ndim() == 3);
        const std::size_t fh = static_cast<std::size_t>(f.shape(0));
        const std::size_t fw = static_cast<std::size_t>(f.shape(1));
        const std::size_t fc = f_has_c ? static_cast<std::size_t>(f.shape(2)) : 1;
        if (fh == 0 || fw == 0 || fc == 0) {
            throw b::value_error((std::string(fn_name) + " frame dimensions must be non-empty").c_str());
        }
        if (i == 0) {
            has_channel_dim = f_has_c;
            h = fh;
            w = fw;
            c = fc;
        } else if (f_has_c != has_channel_dim || fh != h || fw != w || fc != c) {
            throw b::value_error((std::string(fn_name) + " requires all frames to have identical shape").c_str());
        }
        if (f.dtype().num() != NPY_FLOAT) {
            all_f32 = false;
        }
        out_frames.push_back(std::move(f));
    }
}

std::optional<std::array<double, 2>> parse_optional_center(b::handle center_obj) {
    if (center_obj.is_none()) {
        return std::nullopt;
    }
    auto arr = sb::as_c_array<double>(center_obj);
    if (arr.size() != 2 || arr.ndim() > 2) {
        throw b::value_error("center must contain exactly 2 coordinates (cx, cy)");
    }
    const double cx = arr.data()[0];
    const double cy = arr.data()[1];
    if (!std::isfinite(cx) || !std::isfinite(cy)) {
        throw b::value_error("center coordinates must be finite");
    }
    return std::array<double, 2>{cx, cy};
}

sb::array to_unit_double_array(const sb::array& arr) {
    const int tnum = arr.dtype().num();
    const Shape shape{arr.shape(), arr.shape() + arr.ndim()};
    if (tnum == NPY_DOUBLE) {
        return sb::as_c_array<double>(arr);
    }
    if (tnum == NPY_UINT8 || tnum == NPY_UINT16) {
        auto out = sb::alloc_c_array<double>(shape);
        const std::size_t n = static_cast<std::size_t>(arr.size());
        double* dst = out.mutable_data();
        if (tnum == NPY_UINT8) {
            const auto* src = static_cast<const std::uint8_t*>(arr.data());
            constexpr double inv = 1.0 / 255.0;
            for (std::size_t i = 0; i < n; ++i) dst[i] = static_cast<double>(src[i]) * inv;
        } else {
            const auto* src = static_cast<const std::uint16_t*>(arr.data());
            constexpr double inv = 1.0 / 65535.0;
            for (std::size_t i = 0; i < n; ++i) dst[i] = static_cast<double>(src[i]) * inv;
        }
        return out;
    }
    return sb::as_c_array<double>(arr);
}

template <typename IntT>
b::object round_clamp_int_array(const double* src, const Shape& shape, double max_val) {
    auto out = sb::alloc_c_array<IntT>(shape);
    const std::size_t n = static_cast<std::size_t>(out.size());
    IntT* dst = out.mutable_data();
    for (std::size_t i = 0; i < n; ++i) {
        dst[i] = static_cast<IntT>(std::clamp(std::round(src[i]), 0.0, max_val));
    }
    return out;
}

// -----------------------------------------------------------------------------
// Restoration APIs
// -----------------------------------------------------------------------------

b::object focus_stack_py(b::handle images_obj, int kernel_size, int levels) {
    if (kernel_size < 1) {
        throw b::value_error("kernel_size must be >= 1");
    }
    if (levels < 1) {
        throw b::value_error("levels must be >= 1");
    }

    std::vector<sb::array> raw_frames;
    std::size_t h = 0, w = 0, c = 0;
    bool has_c = false;
    bool all_f32 = false;
    collect_image_stack(images_obj, "focus_stack", raw_frames, h, w, c, has_c, all_f32);
    (void)all_f32;

    const std::size_t n_frames = raw_frames.size();
    std::vector<sb::array_t<double, sb::array::c_style>> f64_frames;
    std::vector<const double*> ptrs(n_frames);
    f64_frames.reserve(n_frames);
    for (std::size_t k = 0; k < n_frames; ++k) {
        f64_frames.push_back(sb::as_c_array<double>(raw_frames[k]));
        ptrs[k] = f64_frames.back().data();
    }

    const Shape out_shape = has_c
        ? Shape{static_cast<Py_ssize_t>(h), static_cast<Py_ssize_t>(w), static_cast<Py_ssize_t>(c)}
        : Shape{static_cast<Py_ssize_t>(h), static_cast<Py_ssize_t>(w)};
    auto out = sb::alloc_c_array<double>(out_shape);
    bool ok = false;
    {
        sb::optional_gil_release release(n_frames * h * w >= 4096);
        ok = slimcv::focus_stack_into(ptrs, out.mutable_data(), h, w, c, kernel_size, levels);
    }
    if (!ok) {
        throw b::value_error("focus_stack execution failed");
    }
    return out;
}

b::object merge_burst_hdr_plus_py(b::handle frames_obj, int tile_size, double noise_sigma, double c_factor) {
    if (tile_size < 4) {
        throw b::value_error("tile_size must be >= 4");
    }
    if (!std::isfinite(noise_sigma) || noise_sigma < 0.0) {
        throw b::value_error("noise_sigma must be finite and >= 0");
    }
    if (!std::isfinite(c_factor) || c_factor < 0.0) {
        throw b::value_error("c_factor must be finite and >= 0");
    }

    std::vector<sb::array> raw_frames;
    std::size_t h = 0, w = 0, c = 0;
    bool has_c = false;
    bool all_f32 = false;
    collect_image_stack(frames_obj, "merge_burst_hdr_plus", raw_frames, h, w, c, has_c, all_f32);

    const std::size_t n_frames = raw_frames.size();
    std::vector<sb::array_t<double, sb::array::c_style>> f64_frames;
    std::vector<const double*> ptrs(n_frames);
    f64_frames.reserve(n_frames);
    for (std::size_t k = 0; k < n_frames; ++k) {
        f64_frames.push_back(sb::as_c_array<double>(raw_frames[k]));
        ptrs[k] = f64_frames.back().data();
    }

    const Shape out_shape = has_c
        ? Shape{static_cast<Py_ssize_t>(h), static_cast<Py_ssize_t>(w), static_cast<Py_ssize_t>(c)}
        : Shape{static_cast<Py_ssize_t>(h), static_cast<Py_ssize_t>(w)};

    if (all_f32) {
        std::vector<double> out_d(h * w * c);
        bool ok = false;
        {
            sb::optional_gil_release release(n_frames * h * w >= 4096);
            ok = slimcv::merge_burst_hdr_plus_into(
                ptrs, out_d.data(), h, w, c, tile_size, noise_sigma, c_factor);
        }
        if (!ok) {
            throw b::value_error("merge_burst_hdr_plus execution failed");
        }
        auto out = sb::alloc_c_array<float>(out_shape);
        float* dst = out.mutable_data();
        for (std::size_t i = 0; i < out_d.size(); ++i) {
            dst[i] = static_cast<float>(out_d[i]);
        }
        return out;
    }

    auto out = sb::alloc_c_array<double>(out_shape);
    bool ok = false;
    {
        sb::optional_gil_release release(n_frames * h * w >= 4096);
        ok = slimcv::merge_burst_hdr_plus_into(
            ptrs, out.mutable_data(), h, w, c, tile_size, noise_sigma, c_factor);
    }
    if (!ok) {
        throw b::value_error("merge_burst_hdr_plus execution failed");
    }
    return out;
}

b::object alpha_matting_closed_form_py(b::handle image_obj, b::handle trimap_obj, double eps, int win_radius) {
    if (!std::isfinite(eps) || eps <= 0.0) {
        throw b::value_error("eps must be finite and > 0");
    }
    if (win_radius < 1) {
        throw b::value_error("win_radius must be >= 1");
    }

    auto img = native_contiguous(image_obj);
    if (img.ndim() != 2 && img.ndim() != 3) {
        throw b::value_error("image must have shape (H, W) or (H, W, C)");
    }
    const std::size_t h = static_cast<std::size_t>(img.shape(0));
    const std::size_t w = static_cast<std::size_t>(img.shape(1));
    const std::size_t c = (img.ndim() == 3) ? static_cast<std::size_t>(img.shape(2)) : 1;
    if (h == 0 || w == 0 || c == 0) {
        throw b::value_error("image dimensions must be non-empty");
    }

    auto tri = native_contiguous(trimap_obj);
    if (tri.ndim() == 3 && tri.shape(2) == 1) {
        tri = b::cast<sb::array>(tri.attr("reshape")(b::make_tuple(tri.shape(0), tri.shape(1))));
    }
    if (tri.ndim() != 2 || static_cast<std::size_t>(tri.shape(0)) != h ||
        static_cast<std::size_t>(tri.shape(1)) != w) {
        throw b::value_error("trimap must have shape (H, W) matching image spatial dimensions");
    }

    const auto img_d = to_unit_double_array(img);
    const auto tri_d = to_unit_double_array(tri);

    auto out = sb::alloc_c_array<double>({static_cast<Py_ssize_t>(h), static_cast<Py_ssize_t>(w)});
    bool ok = false;
    {
        sb::optional_gil_release release(h * w >= 1024);
        ok = slimcv::alpha_matting_closed_form_into(
            static_cast<const double*>(img_d.data()),
            static_cast<const double*>(tri_d.data()),
            out.mutable_data(), h, w, c, eps, win_radius);
    }
    if (!ok) {
        throw b::value_error("alpha_matting_closed_form execution failed");
    }
    return out;
}

// -----------------------------------------------------------------------------
// Color APIs
// -----------------------------------------------------------------------------

b::object transfer_color_ot_py(
    b::handle source_obj,
    b::handle target_obj,
    int n_projections,
    int iterations,
    std::uint64_t seed) {
    if (n_projections < 1) {
        throw b::value_error("n_projections must be >= 1");
    }
    if (iterations < 1) {
        throw b::value_error("iterations must be >= 1");
    }

    auto src = native_contiguous(source_obj);
    auto tgt = native_contiguous(target_obj);
    if (src.ndim() != 3 || src.shape(2) != 3) {
        throw b::value_error("source must have shape (H, W, 3)");
    }
    if (tgt.ndim() != 3 || tgt.shape(2) != 3) {
        throw b::value_error("target must have shape (Hs, Ws, 3)");
    }
    const std::size_t sh = static_cast<std::size_t>(src.shape(0));
    const std::size_t sw = static_cast<std::size_t>(src.shape(1));
    const std::size_t th = static_cast<std::size_t>(tgt.shape(0));
    const std::size_t tw = static_cast<std::size_t>(tgt.shape(1));
    if (sh == 0 || sw == 0 || th == 0 || tw == 0) {
        throw b::value_error("source and target dimensions must be non-empty");
    }

    const int src_tnum = src.dtype().num();
    const Shape out_shape{static_cast<Py_ssize_t>(sh), static_cast<Py_ssize_t>(sw), 3};
    auto src_d = sb::as_c_array<double>(src);
    auto tgt_d = sb::as_c_array<double>(tgt);

    if (src_tnum == NPY_DOUBLE) {
        auto out = sb::alloc_c_array<double>(out_shape);
        bool ok = false;
        {
            sb::optional_gil_release release(sh * sw >= 1024);
            ok = slimcv::transfer_color_ot_into(
                src_d.data(), sh, sw, tgt_d.data(), th, tw, out.mutable_data(),
                n_projections, iterations, seed);
        }
        if (!ok) throw b::value_error("transfer_color_ot failed");
        return out;
    }

    std::vector<double> out_d(sh * sw * 3);
    bool ok = false;
    {
        sb::optional_gil_release release(sh * sw >= 1024);
        ok = slimcv::transfer_color_ot_into(
            src_d.data(), sh, sw, tgt_d.data(), th, tw, out_d.data(),
            n_projections, iterations, seed);
    }
    if (!ok) throw b::value_error("transfer_color_ot failed");

    if (src_tnum == NPY_UINT8) {
        return round_clamp_int_array<std::uint8_t>(out_d.data(), out_shape, 255.0);
    }
    if (src_tnum == NPY_UINT16) {
        return round_clamp_int_array<std::uint16_t>(out_d.data(), out_shape, 65535.0);
    }
    if (src_tnum == NPY_FLOAT) {
        auto out = sb::alloc_c_array<float>(out_shape);
        float* dst = out.mutable_data();
        for (std::size_t i = 0; i < out_d.size(); ++i) dst[i] = static_cast<float>(out_d[i]);
        return out;
    }
    auto out = sb::alloc_c_array<double>(out_shape);
    std::memcpy(out.mutable_data(), out_d.data(), out_d.size() * sizeof(double));
    return out;
}

b::object correct_vignetting_py(
    b::handle image_obj,
    double k1,
    double k2,
    double k3,
    b::handle center_obj,
    bool inv) {
    if (!std::isfinite(k1) || !std::isfinite(k2) || !std::isfinite(k3)) {
        throw b::value_error("k1, k2, and k3 must be finite");
    }
    const auto center = parse_optional_center(center_obj);

    auto img = native_contiguous(image_obj);
    if (img.ndim() != 2 && img.ndim() != 3) {
        throw b::value_error("image must have shape (H, W) or (H, W, C)");
    }
    const std::size_t h = static_cast<std::size_t>(img.shape(0));
    const std::size_t w = static_cast<std::size_t>(img.shape(1));
    const std::size_t c = (img.ndim() == 3) ? static_cast<std::size_t>(img.shape(2)) : 1;
    if (h == 0 || w == 0 || c == 0) {
        throw b::value_error("image dimensions must be non-empty");
    }

    const Shape out_shape = (img.ndim() == 3)
        ? Shape{static_cast<Py_ssize_t>(h), static_cast<Py_ssize_t>(w), static_cast<Py_ssize_t>(c)}
        : Shape{static_cast<Py_ssize_t>(h), static_cast<Py_ssize_t>(w)};
    const int tnum = img.dtype().num();

    if (tnum == NPY_FLOAT || tnum == NPY_HALF) {
        auto inf = sb::as_c_array<float>(img);
        auto out = sb::alloc_c_array<float>(out_shape);
        bool ok = false;
        {
            sb::optional_gil_release release(h * w >= 4096);
            ok = slimcv::correct_vignetting_into(
                inf.data(), out.mutable_data(), h, w, c, k1, k2, k3, center, inv);
        }
        if (!ok) throw b::value_error("correct_vignetting failed");
        return out;
    }

    auto ind = sb::as_c_array<double>(img);
    if (tnum == NPY_UINT8 || tnum == NPY_UINT16) {
        std::vector<double> out_d(h * w * c);
        bool ok = false;
        {
            sb::optional_gil_release release(h * w >= 4096);
            ok = slimcv::correct_vignetting_into(
                ind.data(), out_d.data(), h, w, c, k1, k2, k3, center, inv);
        }
        if (!ok) throw b::value_error("correct_vignetting failed");
        if (tnum == NPY_UINT8) {
            return round_clamp_int_array<std::uint8_t>(out_d.data(), out_shape, 255.0);
        }
        return round_clamp_int_array<std::uint16_t>(out_d.data(), out_shape, 65535.0);
    }

    auto out = sb::alloc_c_array<double>(out_shape);
    bool ok = false;
    {
        sb::optional_gil_release release(h * w >= 4096);
        ok = slimcv::correct_vignetting_into(
            ind.data(), out.mutable_data(), h, w, c, k1, k2, k3, center, inv);
    }
    if (!ok) throw b::value_error("correct_vignetting failed");
    return out;
}

b::object correct_chromatic_aberration_py(
    b::handle image_obj,
    double red_scale,
    double blue_scale,
    b::handle center_obj) {
    if (!std::isfinite(red_scale) || red_scale <= 0.0 ||
        !std::isfinite(blue_scale) || blue_scale <= 0.0) {
        throw b::value_error("red_scale and blue_scale must be finite and > 0");
    }
    const auto center = parse_optional_center(center_obj);

    auto img = native_contiguous(image_obj);
    if (img.ndim() != 3 || img.shape(2) < 3) {
        throw b::value_error("image must have shape (H, W, 3+)");
    }
    const std::size_t h = static_cast<std::size_t>(img.shape(0));
    const std::size_t w = static_cast<std::size_t>(img.shape(1));
    const std::size_t c = static_cast<std::size_t>(img.shape(2));
    if (h == 0 || w == 0) {
        throw b::value_error("image dimensions must be non-empty");
    }

    const Shape out_shape{static_cast<Py_ssize_t>(h), static_cast<Py_ssize_t>(w), static_cast<Py_ssize_t>(c)};
    const int tnum = img.dtype().num();

    if (tnum == NPY_FLOAT || tnum == NPY_HALF) {
        auto inf = sb::as_c_array<float>(img);
        auto out = sb::alloc_c_array<float>(out_shape);
        bool ok = false;
        {
            sb::optional_gil_release release(h * w >= 4096);
            ok = slimcv::correct_chromatic_aberration_into(
                inf.data(), out.mutable_data(), h, w, c, red_scale, blue_scale, center);
        }
        if (!ok) throw b::value_error("correct_chromatic_aberration failed");
        return out;
    }

    auto ind = sb::as_c_array<double>(img);
    if (tnum == NPY_UINT8 || tnum == NPY_UINT16) {
        std::vector<double> out_d(h * w * c);
        bool ok = false;
        {
            sb::optional_gil_release release(h * w >= 4096);
            ok = slimcv::correct_chromatic_aberration_into(
                ind.data(), out_d.data(), h, w, c, red_scale, blue_scale, center);
        }
        if (!ok) throw b::value_error("correct_chromatic_aberration failed");
        if (tnum == NPY_UINT8) {
            return round_clamp_int_array<std::uint8_t>(out_d.data(), out_shape, 255.0);
        }
        return round_clamp_int_array<std::uint16_t>(out_d.data(), out_shape, 65535.0);
    }

    auto out = sb::alloc_c_array<double>(out_shape);
    bool ok = false;
    {
        sb::optional_gil_release release(h * w >= 4096);
        ok = slimcv::correct_chromatic_aberration_into(
            ind.data(), out.mutable_data(), h, w, c, red_scale, blue_scale, center);
    }
    if (!ok) throw b::value_error("correct_chromatic_aberration failed");
    return out;
}

void append_all(b::module_& m, std::initializer_list<const char*> new_names) {
    if (!b::hasattr(m, "__all__")) {
        return;
    }
    auto all_list = b::cast<b::list>(m.attr("__all__"));
    for (const char* name : new_names) {
        b::str py_name(name);
        if (PySequence_Contains(all_list.ptr(), py_name.ptr()) == 0) {
            all_list.append(py_name);
        }
    }
}

} // namespace

namespace slimcv::bind_api {

void register_restoration_comp_photo_ext(nanobind::module_& m) {
    m.def("focus_stack", &focus_stack_py,
          "images"_a, "kernel_size"_a = 5, "levels"_a = 4,
          "Fuse a multi-focus stack into an all-in-focus image via Modified Laplacian/Tenengrad focus measure and Laplacian pyramid fusion.");

    m.def("merge_burst_hdr_plus", &merge_burst_hdr_plus_py,
          "frames"_a, "tile_size"_a = 16, "noise_sigma"_a = 0.02, "c_factor"_a = 8.0,
          "Align and merge a burst of frames using 2-level coarse-to-fine block matching and temporal 2D DFT Wiener shrinkage (HDR+).");

    m.def("alpha_matting_closed_form", &alpha_matting_closed_form_py,
          "image"_a, "trimap"_a, "eps"_a = 1e-7, "win_radius"_a = 1,
          "Estimate a soft alpha matte using Levin-Lischinski-Weiss closed-form matting with sparse Jacobi-preconditioned CG.");

    static PyMethodDef functions[] = {
        SLIMCV_EXPOSE_SIGNATURE(focus_stack, "images, kernel_size=5, levels=4"),
        SLIMCV_EXPOSE_SIGNATURE(merge_burst_hdr_plus, "frames, tile_size=16, noise_sigma=0.02, c_factor=8.0"),
        SLIMCV_EXPOSE_SIGNATURE(alpha_matting_closed_form, "image, trimap, eps=1e-7, win_radius=1"),
    };
    for (auto& def : functions) {
        sb::expose_signature(m, def);
    }

    append_all(m, {"focus_stack", "merge_burst_hdr_plus", "alpha_matting_closed_form"});
}

void register_color_comp_photo_ext(nanobind::module_& m) {
    m.def("transfer_color_ot", &transfer_color_ot_py,
          "source"_a, "target"_a, "n_projections"_a = 32, "iterations"_a = 10, "seed"_a = 0,
          "Transfer 3D color distribution from target to source using Sliced-Wasserstein iterative optimal transport.");

    m.def("correct_vignetting", &correct_vignetting_py,
          "image"_a, "k1"_a = -0.2, "k2"_a = 0.0, "k3"_a = 0.0, "center"_a = b::none(), "inv"_a = false,
          "Correct (or simulate when inv=True) radial lens vignetting using polynomial gain g(r) = 1 + k1*r^2 + k2*r^4 + k3*r^6.");

    m.def("correct_chromatic_aberration", &correct_chromatic_aberration_py,
          "image"_a, "red_scale"_a = 1.005, "blue_scale"_a = 0.995, "center"_a = b::none(),
          "Correct lateral chromatic aberration by radially warping R and B planes relative to G via bicubic interpolation.");

    static PyMethodDef functions[] = {
        SLIMCV_EXPOSE_SIGNATURE(transfer_color_ot, "source, target, n_projections=32, iterations=10, seed=0"),
        SLIMCV_EXPOSE_SIGNATURE(correct_vignetting, "image, k1=-0.2, k2=0.0, k3=0.0, center=None, inv=False"),
        SLIMCV_EXPOSE_SIGNATURE(correct_chromatic_aberration, "image, red_scale=1.005, blue_scale=0.995, center=None"),
    };
    for (auto& def : functions) {
        sb::expose_signature(m, def);
    }

    append_all(m, {"transfer_color_ot", "correct_vignetting", "correct_chromatic_aberration"});
}

} // namespace slimcv::bind_api
