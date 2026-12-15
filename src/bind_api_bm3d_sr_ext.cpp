#include "bind_api_common.hpp"
#include "slimcv/denoise_bm3d.hpp"
#include "slimcv/superres_btv.hpp"

#include <nanobind/stl/string.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <vector>

namespace nb = nanobind;
namespace b = slimcv::bindings;
using namespace nb::literals;

void bind_bm3d_sr_restoration(nanobind::module_& sub, nanobind::list& names);

namespace {

using Shape = std::vector<Py_ssize_t>;

std::string to_lower_ascii(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

b::array native_contiguous(nb::handle obj) {
    auto a = b::as_array(obj);
    b::check_array_storage_with_buffers(a);
    if (!b::is_native_byteorder(a.dtype())) {
        a = nb::cast<b::array>(a.attr("astype")(a.dtype().attr("newbyteorder")("=")));
    }
    return b::prepare_aligned_c_array(a, true, "unable to prepare contiguous array");
}

void validate_2d_or_3d(const b::array& arr, const char* name, std::size_t& h, std::size_t& w, std::size_t& c) {
    if (arr.dtype().kind() == 'c') {
        throw nb::value_error((std::string(name) + " must be a real-valued array").c_str());
    }
    if (arr.ndim() != 2 && arr.ndim() != 3) {
        throw nb::value_error((std::string(name) + " must be a 2D (H, W) or 3D (H, W, C) array").c_str());
    }
    h = static_cast<std::size_t>(arr.shape(0));
    w = static_cast<std::size_t>(arr.shape(1));
    c = (arr.ndim() == 3) ? static_cast<std::size_t>(arr.shape(2)) : 1;
    if (h == 0 || w == 0 || c == 0) {
        throw nb::value_error((std::string(name) + " dimensions must be non-empty").c_str());
    }
}

b::array_t<std::uint8_t> round_clamp_uint8(const double* src, const Shape& shape) {
    auto out = b::alloc_c_array<std::uint8_t>(shape);
    const std::size_t n = static_cast<std::size_t>(out.size());
    auto* dst = out.mutable_data();
    for (std::size_t i = 0; i < n; ++i) {
        const double v = std::clamp(std::round(src[i]), 0.0, 255.0);
        dst[i] = static_cast<std::uint8_t>(v);
    }
    return out;
}

slimcv::Bm3dStage parse_bm3d_stage(const std::string& stage_str) {
    const std::string s = to_lower_ascii(stage_str);
    if (s == "all") return slimcv::Bm3dStage::all;
    if (s == "hard") return slimcv::Bm3dStage::hard;
    throw nb::value_error(("unsupported BM3D stage: '" + stage_str + "'; expected 'all' or 'hard'").c_str());
}

std::vector<b::array> collect_frames(nb::handle frames_obj) {
    std::vector<b::array> frames;
    if (PyArray_Check(frames_obj.ptr())) {
        auto arr = native_contiguous(frames_obj);
        if (arr.dtype().kind() == 'c') {
            throw nb::value_error("frames must be real-valued");
        }
        if (arr.ndim() != 3 && arr.ndim() != 4) {
            throw nb::value_error("frames array input must be 3D (N, H, W) or 4D (N, H, W, C)");
        }
        const Py_ssize_t n = arr.shape(0);
        frames.reserve(static_cast<std::size_t>(n));
        for (Py_ssize_t i = 0; i < n; ++i) {
            frames.push_back(native_contiguous(arr[i]));
        }
        return frames;
    }
    auto seq = b::snapshot_sequence_tuple(frames_obj, "frames must be a sequence or 3D/4D array");
    frames.reserve(seq.size());
    for (nb::handle item : seq) {
        frames.push_back(native_contiguous(item));
    }
    return frames;
}

nb::object denoise_bm3d_py(
    nb::handle image_obj,
    double sigma,
    const std::string& stage_str,
    int patch_size,
    int search_window,
    int max_matches,
    int step) {
    const auto stage = parse_bm3d_stage(stage_str);
    if (!std::isfinite(sigma) || sigma < 0.0) {
        throw nb::value_error("sigma must be finite and >= 0");
    }
    if (patch_size < 2 || search_window < 1 || max_matches < 1 || step < 1) {
        throw nb::value_error("patch_size >= 2, search_window >= 1, max_matches >= 1, and step >= 1 are required");
    }

    auto img_arr = native_contiguous(image_obj);
    std::size_t h = 0, w = 0, c = 0;
    validate_2d_or_3d(img_arr, "image", h, w, c);

    const Shape out_shape = (img_arr.ndim() == 3)
        ? Shape{static_cast<Py_ssize_t>(h), static_cast<Py_ssize_t>(w), static_cast<Py_ssize_t>(c)}
        : Shape{static_cast<Py_ssize_t>(h), static_cast<Py_ssize_t>(w)};

    slimcv::Bm3dOptions opts;
    opts.stage = stage;
    opts.patch_size = static_cast<std::size_t>(patch_size);
    opts.search_window = static_cast<std::size_t>(search_window);
    opts.max_matches = static_cast<std::size_t>(max_matches);
    opts.step = static_cast<std::size_t>(step);

    if (img_arr.dtype().num() == NPY_FLOAT) {
        auto inf = b::as_c_array<float>(img_arr);
        auto out = b::alloc_c_array<float>(out_shape);
        bool ok = false;
        {
            nb::gil_scoped_release release;
            ok = slimcv::denoise_bm3d_into(inf.data(), out.mutable_data(), h, w, c, sigma, opts);
        }
        if (!ok) {
            throw nb::value_error("denoise_bm3d execution failed");
        }
        return out;
    }

    auto ind = b::as_c_array<double>(img_arr);
    if (img_arr.dtype().num() == NPY_UINT8) {
        std::vector<double> out_d(h * w * c);
        bool ok = false;
        {
            nb::gil_scoped_release release;
            ok = slimcv::denoise_bm3d_into(ind.data(), out_d.data(), h, w, c, sigma, opts);
        }
        if (!ok) {
            throw nb::value_error("denoise_bm3d execution failed");
        }
        return round_clamp_uint8(out_d.data(), out_shape);
    }

    auto out = b::alloc_c_array<double>(out_shape);
    bool ok = false;
    {
        nb::gil_scoped_release release;
        ok = slimcv::denoise_bm3d_into(ind.data(), out.mutable_data(), h, w, c, sigma, opts);
    }
    if (!ok) {
        throw nb::value_error("denoise_bm3d execution failed");
    }
    return out;
}

nb::object superres_btv_py(
    nb::handle frames_obj,
    int scale,
    nb::handle shifts_obj,
    double psf_sigma,
    double lam,
    double alpha,
    int p_radius,
    int max_iters) {
    if (scale < 1 || scale > 16) {
        throw nb::value_error("scale must be in [1, 16]");
    }
    if (!std::isfinite(psf_sigma) || psf_sigma < 0.0 ||
        !std::isfinite(lam) || lam < 0.0 ||
        !std::isfinite(alpha) || alpha <= 0.0 || alpha > 1.0 ||
        p_radius < 0 || p_radius > 8 ||
        max_iters < 0) {
        throw nb::value_error("invalid superres_btv parameters");
    }

    auto frames = collect_frames(frames_obj);
    const std::size_t n_frames = frames.size();
    if (n_frames == 0) {
        throw nb::value_error("superres_btv requires at least 1 frame");
    }

    std::size_t h = 0, w = 0, c = 0;
    validate_2d_or_3d(frames[0], "frames[0]", h, w, c);
    const Py_ssize_t ndim0 = frames[0].ndim();

    bool all_f32 = (frames[0].dtype().num() == NPY_FLOAT);
    bool all_u8 = (frames[0].dtype().num() == NPY_UINT8);
    for (std::size_t k = 1; k < n_frames; ++k) {
        std::size_t hk = 0, wk = 0, ck = 0;
        validate_2d_or_3d(frames[k], "frame", hk, wk, ck);
        if (hk != h || wk != w || ck != c || frames[k].ndim() != ndim0) {
            throw nb::value_error("all frames must have identical shape and rank");
        }
        if (frames[k].dtype().num() != NPY_FLOAT) all_f32 = false;
        if (frames[k].dtype().num() != NPY_UINT8) all_u8 = false;
    }

    std::vector<std::array<double, 2>> shifts_vec;
    std::vector<std::array<double, 6>> affine_vec;
    if (!shifts_obj.is_none()) {
        auto sh_arr = b::as_c_array<double>(native_contiguous(shifts_obj));
        if (sh_arr.ndim() == 2 &&
            static_cast<std::size_t>(sh_arr.shape(0)) == n_frames &&
            sh_arr.shape(1) == 2) {
            shifts_vec.resize(n_frames);
            for (std::size_t k = 0; k < n_frames; ++k) {
                shifts_vec[k] = {sh_arr.data()[k * 2 + 0], sh_arr.data()[k * 2 + 1]};
            }
        } else if (sh_arr.ndim() == 3 &&
                   static_cast<std::size_t>(sh_arr.shape(0)) == n_frames &&
                   sh_arr.shape(1) == 2 && sh_arr.shape(2) == 3) {
            affine_vec.resize(n_frames);
            for (std::size_t k = 0; k < n_frames; ++k) {
                for (std::size_t j = 0; j < 6; ++j) {
                    affine_vec[k][j] = sh_arr.data()[k * 6 + j];
                }
            }
        } else {
            throw nb::value_error("shifts must have shape (N, 2) or (N, 2, 3) matching frames count");
        }
    }

    const std::size_t hr_h = h * static_cast<std::size_t>(scale);
    const std::size_t hr_w = w * static_cast<std::size_t>(scale);
    const Shape out_shape = (ndim0 == 3)
        ? Shape{static_cast<Py_ssize_t>(hr_h), static_cast<Py_ssize_t>(hr_w), static_cast<Py_ssize_t>(c)}
        : Shape{static_cast<Py_ssize_t>(hr_h), static_cast<Py_ssize_t>(hr_w)};

    slimcv::SuperresBtvOptions opts;
    opts.scale = static_cast<std::size_t>(scale);
    opts.psf_sigma = psf_sigma;
    opts.lam = lam;
    opts.alpha = alpha;
    opts.p_radius = p_radius;
    opts.max_iters = max_iters;
    opts.shifts = shifts_vec;
    opts.affine_warps = affine_vec;

    if (all_f32) {
        std::vector<b::array_t<float, b::array::c_style>> typed_frames;
        std::vector<const float*> ptrs(n_frames);
        typed_frames.reserve(n_frames);
        for (std::size_t k = 0; k < n_frames; ++k) {
            typed_frames.push_back(b::as_c_array<float>(frames[k]));
            ptrs[k] = typed_frames.back().data();
        }
        auto out = b::alloc_c_array<float>(out_shape);
        bool ok = false;
        {
            nb::gil_scoped_release release;
            ok = slimcv::superres_btv_into(ptrs, h, w, c, out.mutable_data(), opts);
        }
        if (!ok) {
            throw nb::value_error("superres_btv execution failed");
        }
        return out;
    }

    std::vector<b::array_t<double, b::array::c_style>> typed_frames;
    std::vector<const double*> ptrs(n_frames);
    typed_frames.reserve(n_frames);
    for (std::size_t k = 0; k < n_frames; ++k) {
        typed_frames.push_back(b::as_c_array<double>(frames[k]));
        ptrs[k] = typed_frames.back().data();
    }

    if (all_u8) {
        std::vector<double> out_d(hr_h * hr_w * c);
        bool ok = false;
        {
            nb::gil_scoped_release release;
            ok = slimcv::superres_btv_into(ptrs, h, w, c, out_d.data(), opts);
        }
        if (!ok) {
            throw nb::value_error("superres_btv execution failed");
        }
        return round_clamp_uint8(out_d.data(), out_shape);
    }

    auto out = b::alloc_c_array<double>(out_shape);
    bool ok = false;
    {
        nb::gil_scoped_release release;
        ok = slimcv::superres_btv_into(ptrs, h, w, c, out.mutable_data(), opts);
    }
    if (!ok) {
        throw nb::value_error("superres_btv execution failed");
    }
    return out;
}

} // namespace

void bind_bm3d_sr_restoration(nanobind::module_& sub, nanobind::list& names) {
    sub.def("denoise_bm3d", &denoise_bm3d_py,
            "image"_a, "sigma"_a, nb::kw_only(),
            "stage"_a = "all", "patch_size"_a = 8, "search_window"_a = 25,
            "max_matches"_a = 16, "step"_a = 3);
    names.append("denoise_bm3d");

    sub.def("superres_btv", &superres_btv_py,
            "frames"_a, "scale"_a = 2, nb::kw_only(),
            "shifts"_a = nb::none(), "psf_sigma"_a = 0.8, "lam"_a = 0.05,
            "alpha"_a = 0.6, "p_radius"_a = 2, "max_iters"_a = 40);
    names.append("superres_btv");

    static PyMethodDef functions[] = {
        SLIMCV_EXPOSE_SIGNATURE(denoise_bm3d, "image, sigma, *, stage='all', patch_size=8, search_window=25, max_matches=16, step=3"),
        SLIMCV_EXPOSE_SIGNATURE(superres_btv, "frames, scale=2, *, shifts=None, psf_sigma=0.8, lam=0.05, alpha=0.6, p_radius=2, max_iters=40"),
    };
    for (auto& def : functions) {
        b::expose_signature(sub, def);
    }
}
