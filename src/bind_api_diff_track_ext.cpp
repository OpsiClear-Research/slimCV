#include "bind_api_common.hpp"
#include "bind_pixel_type.hpp"

#include "slimcv/anisotropic_diffusion.hpp"
#include "slimcv/convert.hpp"
#include "slimcv/tracking_corr.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

void bind_diffusion_filters(nanobind::module_& sub, nanobind::list& names);
void bind_corr_tracking(nanobind::module_& sub, nanobind::list& names);

namespace nb = nanobind;
namespace b = slimcv::bindings;
namespace tr = slimcv::tracking;
using namespace nb::literals;

namespace {

using Shape = std::vector<Py_ssize_t>;

Shape dimensions(const b::array& a) {
    return {a.shape(), a.shape() + a.ndim()};
}

b::array native_contiguous_real(nb::handle obj, const char* name) {
    auto a = b::as_array(obj);
    if (a.dtype().kind() == 'c') {
        throw nb::type_error((std::string(name) + " must have a real numeric dtype").c_str());
    }
    const char kind = a.dtype().kind();
    if (kind != 'f' && kind != 'i' && kind != 'u' && kind != 'b') {
        throw nb::type_error((std::string(name) + " must have a real numeric dtype").c_str());
    }
    b::check_array_storage_with_buffers(a);
    if (!b::is_native_byteorder(a.dtype())) {
        a = nb::cast<b::array>(a.attr("astype")(a.dtype().attr("newbyteorder")("=")));
    }
    return b::prepare_aligned_c_array(a, true, "unable to prepare contiguous array");
}

void validate_2d_or_3d(const b::array& a, const char* name, std::size_t& h, std::size_t& w, std::size_t& c) {
    if (a.ndim() != 2 && a.ndim() != 3) {
        throw nb::value_error((std::string(name) + " must be 2D (H, W) or 3D (H, W, C)").c_str());
    }
    if (a.shape(0) <= 0 || a.shape(1) <= 0) {
        throw nb::value_error((std::string(name) + " spatial dimensions must be positive").c_str());
    }
    h = static_cast<std::size_t>(a.shape(0));
    w = static_cast<std::size_t>(a.shape(1));
    c = (a.ndim() == 3) ? static_cast<std::size_t>(a.shape(2)) : std::size_t{1};
    if (c == 0) {
        throw nb::value_error((std::string(name) + " channel dimension must be positive").c_str());
    }
}

b::array to_normalized_f64(const b::array& arr) {
    if (arr.dtype().num() == NPY_DOUBLE && b::is_aligned_c(arr)) {
        return arr;
    }
    if (arr.dtype().kind() == 'f') {
        return b::as_c_array<double>(arr);
    }
    const Shape sh = dimensions(arr);
    auto out = b::alloc_c_array<double>(sh);
    const slimcv::PixelType src_pt = b::pixel_type(arr.dtype(), true);
    slimcv::convert_into(arr.data(), out.mutable_data(), static_cast<std::size_t>(arr.size()),
                         src_pt, slimcv::PixelType::float64);
    return out;
}

nb::object anisotropic_diffusion_py(
    nb::handle image,
    const std::string& method_str,
    double kappa,
    int num_iter,
    double tau,
    double sigma,
    double rho,
    const std::string& scheme_str) {
    slimcv::DiffusionMethod method;
    slimcv::DiffusionScheme scheme;
    try {
        method = slimcv::parse_diffusion_method(method_str);
        scheme = slimcv::parse_diffusion_scheme(scheme_str);
    } catch (const std::invalid_argument& e) {
        throw nb::value_error(e.what());
    }
    if (!std::isfinite(kappa) || kappa <= 0.0) {
        throw nb::value_error("kappa must be finite and > 0");
    }
    if (num_iter < 0) {
        throw nb::value_error("num_iter must be >= 0");
    }
    if (!std::isfinite(tau) || tau <= 0.0) {
        throw nb::value_error("tau must be finite and > 0");
    }
    if (!std::isfinite(sigma) || sigma < 0.0) {
        throw nb::value_error("sigma must be finite and >= 0");
    }
    if (!std::isfinite(rho) || rho < 0.0) {
        throw nb::value_error("rho must be finite and >= 0");
    }

    auto arr = native_contiguous_real(image, "image");
    std::size_t h = 0, w = 0, c = 0;
    validate_2d_or_3d(arr, "image", h, w, c);
    const Shape out_shape = dimensions(arr);
    const std::size_t total = static_cast<std::size_t>(arr.size());

    if (arr.dtype().num() == NPY_FLOAT) {
        auto sf = b::as_c_array<float>(arr);
        auto out = b::alloc_c_array<float>(out_shape);
        const float* sp = sf.data();
        float* dp = out.mutable_data();
        bool ok = false;
        {
            b::optional_gil_release release(total >= 4096);
            ok = slimcv::anisotropic_diffusion_into(sp, dp, h, w, c, method, kappa, num_iter, tau, sigma, rho, scheme);
        }
        if (!ok) {
            throw nb::value_error("anisotropic_diffusion failed (non-finite input or invalid parameters)");
        }
        return out;
    }

    auto sd = to_normalized_f64(arr);
    auto out = b::alloc_c_array<double>(out_shape);
    const auto* sp = static_cast<const double*>(sd.data());
    double* dp = out.mutable_data();
    bool ok = false;
    {
        b::optional_gil_release release(total >= 4096);
        ok = slimcv::anisotropic_diffusion_into(sp, dp, h, w, c, method, kappa, num_iter, tau, sigma, rho, scheme);
    }
    if (!ok) {
        throw nb::value_error("anisotropic_diffusion failed (non-finite input or invalid parameters)");
    }
    return out;
}

nb::object domain_transform_py(
    nb::handle image,
    double sigma_s,
    double sigma_r,
    int num_iter,
    const std::string& mode_str,
    nb::handle guide) {
    slimcv::DomainTransformMode mode;
    try {
        mode = slimcv::parse_domain_transform_mode(mode_str);
    } catch (const std::invalid_argument& e) {
        throw nb::value_error(e.what());
    }
    if (!std::isfinite(sigma_s) || sigma_s <= 0.0) {
        throw nb::value_error("sigma_s must be finite and > 0");
    }
    if (!std::isfinite(sigma_r) || sigma_r <= 0.0) {
        throw nb::value_error("sigma_r must be finite and > 0");
    }
    if (num_iter < 1) {
        throw nb::value_error("num_iter must be >= 1");
    }

    auto arr = native_contiguous_real(image, "image");
    std::size_t h = 0, w = 0, c = 0;
    validate_2d_or_3d(arr, "image", h, w, c);

    const bool has_guide = !guide.is_none();
    b::array g_arr;
    std::size_t gh = 0, gw = 0, gc = 0;
    if (has_guide) {
        g_arr = native_contiguous_real(guide, "guide");
        validate_2d_or_3d(g_arr, "guide", gh, gw, gc);
        if (gh != h || gw != w) {
            throw nb::value_error("guide and image spatial dimensions must match");
        }
    }

    const Shape out_shape = dimensions(arr);
    const std::size_t total = static_cast<std::size_t>(arr.size());
    const bool use_f32 = (arr.dtype().num() == NPY_FLOAT) &&
                         (!has_guide || g_arr.dtype().num() == NPY_FLOAT);

    if (use_f32) {
        auto sf = b::as_c_array<float>(arr);
        b::array_t<float, b::array::c_style> gf;
        const float* gp = nullptr;
        if (has_guide) {
            gf = b::as_c_array<float>(g_arr);
            gp = gf.data();
        }
        auto out = b::alloc_c_array<float>(out_shape);
        const float* sp = sf.data();
        float* dp = out.mutable_data();
        bool ok = false;
        {
            b::optional_gil_release release(total >= 4096);
            ok = slimcv::domain_transform_into(sp, dp, h, w, c, sigma_s, sigma_r, num_iter, mode, gp, gc);
        }
        if (!ok) {
            throw nb::value_error("domain_transform failed (non-finite input or invalid parameters)");
        }
        return out;
    }

    auto sd = to_normalized_f64(arr);
    b::array gd;
    const double* gp = nullptr;
    if (has_guide) {
        gd = to_normalized_f64(g_arr);
        gp = static_cast<const double*>(gd.data());
    }
    auto out = b::alloc_c_array<double>(out_shape);
    const auto* sp = static_cast<const double*>(sd.data());
    double* dp = out.mutable_data();
    bool ok = false;
    {
        b::optional_gil_release release(total >= 4096);
        ok = slimcv::domain_transform_into(sp, dp, h, w, c, sigma_s, sigma_r, num_iter, mode, gp, gc);
    }
    if (!ok) {
        throw nb::value_error("domain_transform failed (non-finite input or invalid parameters)");
    }
    return out;
}

b::array_t<double> vector_to_py_array(const std::vector<double>& data, const Shape& sh) {
    auto out = b::alloc_c_array<double>(sh);
    if (!data.empty()) {
        std::memcpy(out.mutable_data(), data.data(), data.size() * sizeof(double));
    }
    return out;
}

nb::dict steerable_pyramid_py(
    nb::handle image,
    int num_scales,
    int num_orientations,
    bool return_reconstructed) {
    if (num_scales < 1) {
        throw nb::value_error("num_scales must be >= 1");
    }
    if (num_orientations < 1) {
        throw nb::value_error("num_orientations must be >= 1");
    }

    auto arr = native_contiguous_real(image, "image");
    std::size_t h = 0, w = 0, c = 0;
    validate_2d_or_3d(arr, "image", h, w, c);
    const Shape out_shape = dimensions(arr);

    auto sd = to_normalized_f64(arr);
    const auto* sp = static_cast<const double*>(sd.data());
    const std::size_t total = static_cast<std::size_t>(sd.size());

    slimcv::SteerablePyramidResult res;
    try {
        b::optional_gil_release release(total >= 2048);
        res = slimcv::steerable_pyramid(sp, h, w, c, num_scales, num_orientations, return_reconstructed);
    } catch (const std::invalid_argument& e) {
        throw nb::value_error(e.what());
    }

    nb::dict out;
    out["highpass"] = vector_to_py_array(res.highpass, out_shape);
    nb::list scale_list;
    for (int s = 0; s < num_scales; ++s) {
        nb::list orient_list;
        for (int o = 0; o < num_orientations; ++o) {
            orient_list.append(vector_to_py_array(
                res.bands[static_cast<std::size_t>(s)][static_cast<std::size_t>(o)], out_shape));
        }
        scale_list.append(std::move(orient_list));
    }
    out["bands"] = std::move(scale_list);
    out["lowpass"] = vector_to_py_array(res.lowpass, out_shape);
    if (return_reconstructed) {
        out["reconstructed"] = vector_to_py_array(res.reconstructed, out_shape);
    }
    return out;
}

tr::BBox parse_bbox(nb::handle obj, const char* name) {
    auto seq = b::snapshot_sequence_tuple(obj, (std::string(name) + " must be a 4-element sequence (x, y, w, h)").c_str());
    if (seq.size() != 4) {
        throw nb::value_error((std::string(name) + " must have 4 elements (x, y, w, h)").c_str());
    }
    double vals[4]{};
    for (std::size_t i = 0; i < 4; ++i) {
        vals[i] = PyFloat_AsDouble(seq[i].ptr());
        if (PyErr_Occurred()) {
            throw nb::python_error();
        }
        if (!std::isfinite(vals[i])) {
            throw nb::value_error((std::string(name) + " entries must be finite").c_str());
        }
    }
    return {vals[0], vals[1], vals[2], vals[3]};
}

nb::tuple bbox_to_tuple(const tr::BBox& b) {
    return nb::make_tuple(nb::float_(b.x), nb::float_(b.y), nb::float_(b.w), nb::float_(b.h));
}

template <typename Tracker>
bool py_tracker_init(Tracker& self, nb::handle image, nb::handle bbox_obj) {
    auto arr = native_contiguous_real(image, "image");
    std::size_t h = 0, w = 0, c = 0;
    validate_2d_or_3d(arr, "image", h, w, c);
    const tr::BBox bbox = parse_bbox(bbox_obj, "bbox");
    const std::size_t total = h * w * c;

    if (arr.dtype().num() == NPY_UBYTE) {
        auto u8 = b::as_c_array<std::uint8_t>(arr);
        const auto* ptr = u8.data();
        b::optional_gil_release release(total >= 4096);
        return self.init(ptr, h, w, c, bbox);
    }
    if (arr.dtype().num() == NPY_FLOAT) {
        auto f32 = b::as_c_array<float>(arr);
        const auto* ptr = f32.data();
        b::optional_gil_release release(total >= 4096);
        return self.init(ptr, h, w, c, bbox);
    }
    auto f64 = to_normalized_f64(arr);
    const auto* ptr = static_cast<const double*>(f64.data());
    b::optional_gil_release release(total >= 4096);
    return self.init(ptr, h, w, c, bbox);
}

template <typename Tracker>
nb::tuple py_tracker_update(Tracker& self, nb::handle image) {
    auto arr = native_contiguous_real(image, "image");
    std::size_t h = 0, w = 0, c = 0;
    validate_2d_or_3d(arr, "image", h, w, c);
    const std::size_t total = h * w * c;

    tr::BBox out_bbox{};
    bool ok = false;
    if (arr.dtype().num() == NPY_UBYTE) {
        auto u8 = b::as_c_array<std::uint8_t>(arr);
        const auto* ptr = u8.data();
        b::optional_gil_release release(total >= 4096);
        ok = self.update(ptr, h, w, c, out_bbox);
    } else if (arr.dtype().num() == NPY_FLOAT) {
        auto f32 = b::as_c_array<float>(arr);
        const auto* ptr = f32.data();
        b::optional_gil_release release(total >= 4096);
        ok = self.update(ptr, h, w, c, out_bbox);
    } else {
        auto f64 = to_normalized_f64(arr);
        const auto* ptr = static_cast<const double*>(f64.data());
        b::optional_gil_release release(total >= 4096);
        ok = self.update(ptr, h, w, c, out_bbox);
    }
    return nb::make_tuple(nb::bool_(ok), bbox_to_tuple(out_bbox));
}

nb::tuple mean_shift_track_py(nb::handle prob_image, nb::handle window_obj, int max_iters, double eps) {
    auto arr = native_contiguous_real(prob_image, "prob_image");
    if (arr.ndim() != 2 || arr.shape(0) <= 0 || arr.shape(1) <= 0) {
        throw nb::value_error("prob_image must be a non-empty 2D (H, W) array");
    }
    const auto h = static_cast<std::size_t>(arr.shape(0));
    const auto w = static_cast<std::size_t>(arr.shape(1));
    const tr::BBox win = parse_bbox(window_obj, "window");

    tr::MeanShiftResult res;
    try {
        if (arr.dtype().num() == NPY_UBYTE) {
            auto u8 = b::as_c_array<std::uint8_t>(arr);
            const auto* ptr = u8.data();
            b::optional_gil_release release(h * w >= 4096);
            res = tr::mean_shift_track(ptr, h, w, win, max_iters, eps);
        } else if (arr.dtype().num() == NPY_FLOAT) {
            auto f32 = b::as_c_array<float>(arr);
            const auto* ptr = f32.data();
            b::optional_gil_release release(h * w >= 4096);
            res = tr::mean_shift_track(ptr, h, w, win, max_iters, eps);
        } else {
            auto f64 = b::as_c_array<double>(arr);
            const auto* ptr = f64.data();
            b::optional_gil_release release(h * w >= 4096);
            res = tr::mean_shift_track(ptr, h, w, win, max_iters, eps);
        }
    } catch (const std::invalid_argument& e) {
        throw nb::value_error(e.what());
    }
    return nb::make_tuple(bbox_to_tuple(res.window), nb::int_(res.iters));
}

nb::tuple camshift_py(nb::handle prob_image, nb::handle window_obj, int max_iters, double eps) {
    auto arr = native_contiguous_real(prob_image, "prob_image");
    if (arr.ndim() != 2 || arr.shape(0) <= 0 || arr.shape(1) <= 0) {
        throw nb::value_error("prob_image must be a non-empty 2D (H, W) array");
    }
    const auto h = static_cast<std::size_t>(arr.shape(0));
    const auto w = static_cast<std::size_t>(arr.shape(1));
    const tr::BBox win = parse_bbox(window_obj, "window");

    tr::CamShiftResult res;
    try {
        if (arr.dtype().num() == NPY_UBYTE) {
            auto u8 = b::as_c_array<std::uint8_t>(arr);
            const auto* ptr = u8.data();
            b::optional_gil_release release(h * w >= 4096);
            res = tr::camshift(ptr, h, w, win, max_iters, eps);
        } else if (arr.dtype().num() == NPY_FLOAT) {
            auto f32 = b::as_c_array<float>(arr);
            const auto* ptr = f32.data();
            b::optional_gil_release release(h * w >= 4096);
            res = tr::camshift(ptr, h, w, win, max_iters, eps);
        } else {
            auto f64 = b::as_c_array<double>(arr);
            const auto* ptr = f64.data();
            b::optional_gil_release release(h * w >= 4096);
            res = tr::camshift(ptr, h, w, win, max_iters, eps);
        }
    } catch (const std::invalid_argument& e) {
        throw nb::value_error(e.what());
    }

    auto rotated = nb::make_tuple(
        nb::make_tuple(nb::float_(res.ellipse.cx), nb::float_(res.ellipse.cy)),
        nb::make_tuple(nb::float_(res.ellipse.w), nb::float_(res.ellipse.h)),
        nb::float_(res.ellipse.angle_deg));
    return nb::make_tuple(std::move(rotated), bbox_to_tuple(res.window));
}

} // namespace

void bind_diffusion_filters(nanobind::module_& sub, nanobind::list& names) {
    sub.def("anisotropic_diffusion", &anisotropic_diffusion_py,
            "image"_a,
            nb::kw_only(),
            "method"_a = "pm_g2",
            "kappa"_a = 0.1,
            "num_iter"_a = 20,
            "tau"_a = 0.25,
            "sigma"_a = 1.0,
            "rho"_a = 4.0,
            "scheme"_a = "aos");
    names.append("anisotropic_diffusion");

    sub.def("domain_transform", &domain_transform_py,
            "image"_a,
            nb::kw_only(),
            "sigma_s"_a = 10.0,
            "sigma_r"_a = 0.2,
            "num_iter"_a = 3,
            "mode"_a = "rf",
            "guide"_a = nb::none());
    names.append("domain_transform");

    sub.def("steerable_pyramid", &steerable_pyramid_py,
            "image"_a,
            nb::kw_only(),
            "num_scales"_a = 3,
            "num_orientations"_a = 4,
            "return_reconstructed"_a = false);
    names.append("steerable_pyramid");

    static PyMethodDef filter_functions[] = {
        SLIMCV_EXPOSE_SIGNATURE(anisotropic_diffusion, "image, *, method='pm_g2', kappa=0.1, num_iter=20, tau=0.25, sigma=1.0, rho=4.0, scheme='aos'"),
        SLIMCV_EXPOSE_SIGNATURE(domain_transform, "image, *, sigma_s=10.0, sigma_r=0.2, num_iter=3, mode='rf', guide=None"),
        SLIMCV_EXPOSE_SIGNATURE(steerable_pyramid, "image, *, num_scales=3, num_orientations=4, return_reconstructed=False"),
    };
    for (auto& def : filter_functions) {
        b::expose_signature(sub, def);
    }
}

void bind_corr_tracking(nanobind::module_& sub, nanobind::list& names) {
    nb::class_<tr::TrackerMOSSE>(sub, "TrackerMOSSE")
        .def(nb::new_([]() {
            return std::make_unique<tr::TrackerMOSSE>();
        }))
        .def("init", [](tr::TrackerMOSSE& self, nb::handle image, nb::handle bbox) {
            return py_tracker_init(self, image, bbox);
        }, "image"_a, "bbox"_a)
        .def("update", [](tr::TrackerMOSSE& self, nb::handle image) {
            return py_tracker_update(self, image);
        }, "image"_a);
    names.append("TrackerMOSSE");

    nb::class_<tr::TrackerKCF>(sub, "TrackerKCF")
        .def(nb::new_([](const std::string& feature, double interp_factor, double sigma, double lam) {
            try {
                return std::make_unique<tr::TrackerKCF>(feature, interp_factor, sigma, lam);
            } catch (const std::invalid_argument& e) {
                throw nb::value_error(e.what());
            }
        }), "feature"_a = "hog", "interp_factor"_a = 0.012, "sigma"_a = 0.6, "lam"_a = 1e-4)
        .def("init", [](tr::TrackerKCF& self, nb::handle image, nb::handle bbox) {
            return py_tracker_init(self, image, bbox);
        }, "image"_a, "bbox"_a)
        .def("update", [](tr::TrackerKCF& self, nb::handle image) {
            return py_tracker_update(self, image);
        }, "image"_a);
    names.append("TrackerKCF");

    nb::class_<tr::TrackerCSRT>(sub, "TrackerCSRT")
        .def(nb::new_([](int num_hog_bins, double padding) {
            try {
                return std::make_unique<tr::TrackerCSRT>(num_hog_bins, padding);
            } catch (const std::invalid_argument& e) {
                throw nb::value_error(e.what());
            }
        }), "num_hog_bins"_a = 9, "padding"_a = 3.0)
        .def("init", [](tr::TrackerCSRT& self, nb::handle image, nb::handle bbox) {
            return py_tracker_init(self, image, bbox);
        }, "image"_a, "bbox"_a)
        .def("update", [](tr::TrackerCSRT& self, nb::handle image) {
            return py_tracker_update(self, image);
        }, "image"_a);
    names.append("TrackerCSRT");

    sub.def("mean_shift_track", &mean_shift_track_py,
            "prob_image"_a,
            "window"_a,
            nb::kw_only(),
            "max_iters"_a = 10,
            "eps"_a = 1.0);
    names.append("mean_shift_track");

    sub.def("camshift", &camshift_py,
            "prob_image"_a,
            "window"_a,
            nb::kw_only(),
            "max_iters"_a = 10,
            "eps"_a = 1.0);
    names.append("camshift");

    static PyMethodDef track_functions[] = {
        SLIMCV_EXPOSE_SIGNATURE(mean_shift_track, "prob_image, window, *, max_iters=10, eps=1.0"),
        SLIMCV_EXPOSE_SIGNATURE(camshift, "prob_image, window, *, max_iters=10, eps=1.0"),
    };
    for (auto& def : track_functions) {
        b::expose_signature(sub, def);
    }
}
