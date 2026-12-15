#include "bind_api_common.hpp"
#include "slimcv/deconvolve_admm.hpp"
#include "slimcv/inpaint_patchmatch.hpp"
#include "slimcv/level_set_narrow_band.hpp"

#include <nanobind/stl/string.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace nb = nanobind;
namespace b = slimcv::bindings;
using namespace nb::literals;

namespace {

slimcv::NarrowBandMethod parse_nb_method(const std::string& method) {
    if (method == "chan_vese") return slimcv::NarrowBandMethod::chan_vese;
    if (method == "gac") return slimcv::NarrowBandMethod::gac;
    throw nb::value_error(("unsupported level_set_narrow_band method: '" + method +
                           "' (expected 'chan_vese' or 'gac')").c_str());
}

std::vector<std::size_t> extract_shape(const b::array& arr, const char* name) {
    const Py_ssize_t ndim = arr.ndim();
    std::vector<std::size_t> out(static_cast<std::size_t>(ndim));
    for (Py_ssize_t d = 0; d < ndim; ++d) {
        const Py_ssize_t ext = arr.shape(d);
        if (ext <= 0) {
            throw nb::value_error((std::string(name) + " dimensions must be positive").c_str());
        }
        out[static_cast<std::size_t>(d)] = static_cast<std::size_t>(ext);
    }
    return out;
}

std::vector<Py_ssize_t> to_py_shape(const std::vector<std::size_t>& shape) {
    std::vector<Py_ssize_t> out(shape.size());
    for (std::size_t i = 0; i < shape.size(); ++i) {
        out[i] = static_cast<Py_ssize_t>(shape[i]);
    }
    return out;
}

nb::object make_output_float_or_double(
    const std::vector<double>& data,
    const std::vector<Py_ssize_t>& py_shape,
    bool out_f32) {
    if (out_f32) {
        auto out = b::alloc_c_array<float>(py_shape);
        float* dst = out.mutable_data();
        for (std::size_t i = 0; i < data.size(); ++i) {
            dst[i] = static_cast<float>(data[i]);
        }
        return out;
    }
    auto out = b::alloc_c_array<double>(py_shape);
    if (!data.empty()) {
        std::memcpy(out.mutable_data(), data.data(), data.size() * sizeof(double));
    }
    return out;
}

nb::tuple level_set_narrow_band_py(
    nb::handle image_obj,
    nb::handle init_phi_obj,
    const std::string& method_str,
    Py_ssize_t max_iters,
    double mu,
    double lambda1,
    double lambda2,
    double dt,
    Py_ssize_t reinit_interval,
    double tol) {
    if (max_iters < 0) {
        throw nb::value_error("max_iters must be non-negative");
    }
    if (reinit_interval < 0) {
        throw nb::value_error("reinit_interval must be non-negative");
    }

    auto img_arr = b::as_array(image_obj);
    if (img_arr.dtype().kind() == 'c') {
        throw nb::value_error("complex valued input is not supported");
    }
    const Py_ssize_t ndim = img_arr.ndim();
    if (ndim != 2 && ndim != 3) {
        throw nb::value_error("level_set_narrow_band requires a 2D or 3D image");
    }

    auto img_c = b::as_c_array<double>(img_arr);
    const std::vector<std::size_t> shape = extract_shape(img_c, "image");
    const std::vector<Py_ssize_t> py_shape = to_py_shape(shape);

    b::array_t<double, b::array::c_style> phi_c;
    const double* init_ptr = nullptr;
    if (!init_phi_obj.is_none()) {
        auto phi_arr = b::as_array(init_phi_obj);
        if (phi_arr.dtype().kind() == 'c') {
            throw nb::value_error("init_phi cannot be complex");
        }
        if (!b::shapes_equal(phi_arr, py_shape.data(), ndim)) {
            throw nb::value_error("init_phi shape must match image shape");
        }
        phi_c = b::as_c_array<double>(phi_arr);
        init_ptr = phi_c.data();
    }

    slimcv::NarrowBandLevelSetOptions opt;
    opt.method = parse_nb_method(method_str);
    opt.max_iters = static_cast<std::size_t>(max_iters);
    opt.mu = mu;
    opt.lambda1 = lambda1;
    opt.lambda2 = lambda2;
    opt.dt = dt;
    opt.reinit_interval = static_cast<std::size_t>(reinit_interval);
    opt.tol = tol;

    slimcv::NarrowBandLevelSetResult res;
    {
        nb::gil_scoped_release release;
        res = slimcv::level_set_narrow_band(img_c.data(), shape, init_ptr, opt);
    }

    auto mask_out = b::alloc_c_array<bool>(py_shape);
    bool* mask_dst = mask_out.mutable_data();
    for (std::size_t i = 0; i < res.mask.size(); ++i) {
        mask_dst[i] = (res.mask[i] != 0);
    }

    auto phi_out = b::alloc_c_array<double>(py_shape);
    if (!res.phi.empty()) {
        std::memcpy(phi_out.mutable_data(), res.phi.data(), res.phi.size() * sizeof(double));
    }

    return nb::make_tuple(std::move(mask_out), std::move(phi_out));
}

nb::object richardson_lucy_3d_py(
    nb::handle image_obj,
    nb::handle psf_obj,
    Py_ssize_t num_iter,
    bool accelerated,
    bool reflective_bc,
    bool clip,
    double eps) {
    if (num_iter < 0) {
        throw nb::value_error("num_iter must be non-negative");
    }

    auto img_arr = b::as_array(image_obj);
    auto psf_arr = b::as_array(psf_obj);
    if (img_arr.dtype().kind() == 'c' || psf_arr.dtype().kind() == 'c') {
        throw nb::value_error("complex valued input is not supported");
    }
    if ((img_arr.ndim() != 2 && img_arr.ndim() != 3) || psf_arr.ndim() != img_arr.ndim()) {
        throw nb::value_error("richardson_lucy_3d requires 2D or 3D image and matching-rank psf");
    }

    const bool out_f32 = (img_arr.dtype().num() == NPY_FLOAT);
    auto img_c = b::as_c_array<double>(img_arr);
    auto psf_c = b::as_c_array<double>(psf_arr);
    const std::vector<std::size_t> img_shape = extract_shape(img_c, "image");
    const std::vector<std::size_t> psf_shape = extract_shape(psf_c, "psf");

    slimcv::RichardsonLucy3DOptions opt;
    opt.num_iter = static_cast<std::size_t>(num_iter);
    opt.accelerated = accelerated;
    opt.reflective_bc = reflective_bc;
    opt.clip = clip;
    opt.eps = eps;

    std::vector<double> res;
    {
        nb::gil_scoped_release release;
        res = slimcv::richardson_lucy_3d(img_c.data(), img_shape, psf_c.data(), psf_shape, opt);
    }

    return make_output_float_or_double(res, to_py_shape(img_shape), out_f32);
}

nb::object deconvolve_tv_admm_py(
    nb::handle image_obj,
    nb::handle psf_obj,
    double lam,
    double rho,
    Py_ssize_t max_iters,
    double tol,
    bool isotropic) {
    if (max_iters < 0) {
        throw nb::value_error("max_iters must be non-negative");
    }

    auto img_arr = b::as_array(image_obj);
    auto psf_arr = b::as_array(psf_obj);
    if (img_arr.dtype().kind() == 'c' || psf_arr.dtype().kind() == 'c') {
        throw nb::value_error("complex valued input is not supported");
    }
    if ((img_arr.ndim() != 2 && img_arr.ndim() != 3) || psf_arr.ndim() != img_arr.ndim()) {
        throw nb::value_error("deconvolve_tv_admm requires 2D or 3D image and matching-rank psf");
    }

    const bool out_f32 = (img_arr.dtype().num() == NPY_FLOAT);
    auto img_c = b::as_c_array<double>(img_arr);
    auto psf_c = b::as_c_array<double>(psf_arr);
    const std::vector<std::size_t> img_shape = extract_shape(img_c, "image");
    const std::vector<std::size_t> psf_shape = extract_shape(psf_c, "psf");

    slimcv::DeconvolveTvAdmmOptions opt;
    opt.lam = lam;
    opt.rho = rho;
    opt.max_iters = static_cast<std::size_t>(max_iters);
    opt.tol = tol;
    opt.isotropic = isotropic;

    std::vector<double> res;
    {
        nb::gil_scoped_release release;
        res = slimcv::deconvolve_tv_admm(img_c.data(), img_shape, psf_c.data(), psf_shape, opt);
    }

    return make_output_float_or_double(res, to_py_shape(img_shape), out_f32);
}

nb::object inpaint_patchmatch_py(
    nb::handle image_obj,
    nb::handle mask_obj,
    Py_ssize_t patch_size,
    Py_ssize_t num_iters,
    Py_ssize_t pyramid_levels,
    std::uint64_t seed) {
    if (patch_size < 3 || (patch_size % 2) == 0) {
        throw nb::value_error("patch_size must be an odd integer >= 3");
    }
    if (num_iters < 1) {
        throw nb::value_error("num_iters must be >= 1");
    }
    if (pyramid_levels < 1) {
        throw nb::value_error("pyramid_levels must be >= 1");
    }

    auto img_arr = b::as_array(image_obj);
    if (img_arr.dtype().kind() == 'c') {
        throw nb::value_error("complex valued input is not supported");
    }
    const Py_ssize_t ndim = img_arr.ndim();
    if (ndim != 2 && ndim != 3) {
        throw nb::value_error("inpaint_patchmatch requires a 2D grayscale or 3D HxWxC image");
    }

    const int in_dt = img_arr.dtype().num();
    auto img_c = b::as_c_array<double>(img_arr);
    const std::vector<std::size_t> img_shape = extract_shape(img_c, "image");
    const std::size_t height = img_shape[0];
    const std::size_t width = img_shape[1];
    const std::size_t channels = (ndim == 3) ? img_shape[2] : 1;

    auto mask_arr = b::as_array(mask_obj);
    if (mask_arr.ndim() != 2 ||
        mask_arr.shape(0) != static_cast<Py_ssize_t>(height) ||
        mask_arr.shape(1) != static_cast<Py_ssize_t>(width)) {
        throw nb::value_error("mask must be a 2D array matching image spatial shape (H, W)");
    }

    std::vector<std::uint8_t> mask_u8(height * width, 0);
    {
        auto mask_c = b::as_c_array<double>(mask_arr);
        const double* mp = mask_c.data();
        for (std::size_t i = 0; i < mask_u8.size(); ++i) {
            mask_u8[i] = (mp[i] != 0.0) ? std::uint8_t{1} : std::uint8_t{0};
        }
    }

    slimcv::PatchMatchInpaintOptions opt;
    opt.patch_size = static_cast<std::size_t>(patch_size);
    opt.num_iters = static_cast<std::size_t>(num_iters);
    opt.pyramid_levels = static_cast<std::size_t>(pyramid_levels);
    opt.seed = seed;

    std::vector<double> res;
    {
        nb::gil_scoped_release release;
        res = slimcv::inpaint_patchmatch(img_c.data(), mask_u8.data(), height, width, channels, opt);
    }

    const std::vector<Py_ssize_t> py_shape = to_py_shape(img_shape);
    if (in_dt == NPY_UINT8) {
        auto out = b::alloc_c_array<std::uint8_t>(py_shape);
        std::uint8_t* dst = out.mutable_data();
        for (std::size_t i = 0; i < res.size(); ++i) {
            const double clamped = std::clamp(std::round(res[i]), 0.0, 255.0);
            dst[i] = static_cast<std::uint8_t>(clamped);
        }
        return out;
    }
    return make_output_float_or_double(res, py_shape, in_dt == NPY_FLOAT);
}

} // namespace

void bind_level_set_segmentation(nanobind::module_& sub, nanobind::list& names) {
    sub.def("level_set_narrow_band", &level_set_narrow_band_py,
            "image"_a, "init_phi"_a = nb::none(),
            nb::kw_only(),
            "method"_a = "chan_vese",
            "max_iters"_a = 200,
            "mu"_a = 0.2,
            "lambda1"_a = 1.0,
            "lambda2"_a = 1.0,
            "dt"_a = 0.5,
            "reinit_interval"_a = 10,
            "tol"_a = 1e-3);
    names.append("level_set_narrow_band");

    static PyMethodDef ls_functions[] = {
        SLIMCV_EXPOSE_SIGNATURE(level_set_narrow_band, "image, init_phi=None, *, method='chan_vese', max_iters=200, mu=0.2, lambda1=1.0, lambda2=1.0, dt=0.5, reinit_interval=10, tol=1e-3"),
    };
    for (auto& def : ls_functions) {
        b::expose_signature(sub, def);
    }
}

void bind_deconv_restoration(nanobind::module_& sub, nanobind::list& names) {
    sub.def("richardson_lucy_3d", &richardson_lucy_3d_py,
            "image"_a, "psf"_a,
            nb::kw_only(),
            "num_iter"_a = 30,
            "accelerated"_a = true,
            "reflective_bc"_a = true,
            "clip"_a = true,
            "eps"_a = 1e-12);
    names.append("richardson_lucy_3d");

    sub.def("deconvolve_tv_admm", &deconvolve_tv_admm_py,
            "image"_a, "psf"_a,
            nb::kw_only(),
            "lam"_a = 0.01,
            "rho"_a = 1.0,
            "max_iters"_a = 100,
            "tol"_a = 1e-4,
            "isotropic"_a = true);
    names.append("deconvolve_tv_admm");

    sub.def("inpaint_patchmatch", &inpaint_patchmatch_py,
            "image"_a, "mask"_a,
            nb::kw_only(),
            "patch_size"_a = 7,
            "num_iters"_a = 5,
            "pyramid_levels"_a = 3,
            "seed"_a = 42);
    names.append("inpaint_patchmatch");

    static PyMethodDef deconv_functions[] = {
        SLIMCV_EXPOSE_SIGNATURE(richardson_lucy_3d, "image, psf, *, num_iter=30, accelerated=True, reflective_bc=True, clip=True, eps=1e-12"),
        SLIMCV_EXPOSE_SIGNATURE(deconvolve_tv_admm, "image, psf, *, lam=0.01, rho=1.0, max_iters=100, tol=1e-4, isotropic=True"),
        SLIMCV_EXPOSE_SIGNATURE(inpaint_patchmatch, "image, mask, *, patch_size=7, num_iters=5, pyramid_levels=3, seed=42"),
    };
    for (auto& def : deconv_functions) {
        b::expose_signature(sub, def);
    }
}
