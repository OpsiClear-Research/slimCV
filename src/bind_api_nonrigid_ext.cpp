#include "bind_api_common.hpp"
#include "slimcv/registration_nonrigid.hpp"
#include "slimcv/remap.hpp"

#include <nanobind/stl/string.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace nb = nanobind;
namespace b = slimcv::bindings;
using namespace nb::literals;

namespace {

using Shape = std::vector<Py_ssize_t>;

struct ImageViewF64 {
    std::size_t h = 0;
    std::size_t w = 0;
    std::size_t c = 1;
    int ndim = 2;
    std::vector<double> data; // (h, w, c) row-major
    std::vector<double> gray; // (h, w) row-major
};

ImageViewF64 extract_finite_image(nb::handle obj, const char* name, std::size_t min_dim) {
    auto arr = b::as_array(obj);
    b::check_array_storage_with_buffers(arr);
    if (!b::is_native_byteorder(arr.dtype())) {
        arr = nb::cast<b::array>(arr.attr("astype")(arr.dtype().attr("newbyteorder")("=")));
    }
    if (arr.ndim() != 2 && arr.ndim() != 3) {
        throw nb::value_error((std::string(name) + " must be a 2D (H, W) or 3D (H, W, C) array").c_str());
    }
    const std::size_t h = static_cast<std::size_t>(arr.shape(0));
    const std::size_t w = static_cast<std::size_t>(arr.shape(1));
    const std::size_t c = (arr.ndim() == 3) ? static_cast<std::size_t>(arr.shape(2)) : 1;
    if (h < min_dim || w < min_dim || c == 0) {
        throw nb::value_error((std::string(name) + " dimensions are too small or empty").c_str());
    }

    auto f64 = b::as_c_array<double>(arr);
    const double* src = f64.data();
    const std::size_t total = h * w * c;
    for (std::size_t i = 0; i < total; ++i) {
        if (!std::isfinite(src[i])) {
            throw nb::value_error((std::string(name) + " must contain only finite values").c_str());
        }
    }

    ImageViewF64 out;
    out.h = h;
    out.w = w;
    out.c = c;
    out.ndim = static_cast<int>(arr.ndim());
    out.data.assign(src, src + total);
    const std::size_t n = h * w;
    out.gray.resize(n);
    if (c == 1) {
        std::memcpy(out.gray.data(), src, n * sizeof(double));
    } else if (c == 2) {
        for (std::size_t i = 0; i < n; ++i) {
            out.gray[i] = 0.5 * (src[i * 2 + 0] + src[i * 2 + 1]);
        }
    } else {
        for (std::size_t i = 0; i < n; ++i) {
            out.gray[i] = 0.299 * src[i * c + 0] + 0.587 * src[i * c + 1] + 0.114 * src[i * c + 2];
        }
    }
    return out;
}

b::array_t<double> make_2d_array(const std::vector<double>& buf, std::size_t h, std::size_t w) {
    auto arr = b::alloc_c_array<double>({static_cast<Py_ssize_t>(h), static_cast<Py_ssize_t>(w)});
    std::memcpy(arr.mutable_data(), buf.data(), h * w * sizeof(double));
    return arr;
}

b::array_t<double> make_flow_array(const std::vector<double>& buf, std::size_t h, std::size_t w) {
    auto arr = b::alloc_c_array<double>({2, static_cast<Py_ssize_t>(h), static_cast<Py_ssize_t>(w)});
    std::memcpy(arr.mutable_data(), buf.data(), 2 * h * w * sizeof(double));
    return arr;
}

b::array_t<double> warp_image_by_matrix(
    const ImageViewF64& mov,
    const std::array<double, 9>& M,
    std::size_t out_h,
    std::size_t out_w) {
    const Shape out_shape = (mov.ndim == 3)
        ? Shape{static_cast<Py_ssize_t>(out_h), static_cast<Py_ssize_t>(out_w), static_cast<Py_ssize_t>(mov.c)}
        : Shape{static_cast<Py_ssize_t>(out_h), static_cast<Py_ssize_t>(out_w)};
    auto out = b::alloc_c_array<double>(out_shape);
    std::vector<double> map_y(out_h * out_w);
    std::vector<double> map_x(out_h * out_w);
    for (std::size_t y = 0; y < out_h; ++y) {
        const double yd = static_cast<double>(y);
        for (std::size_t x = 0; x < out_w; ++x) {
            const double xd = static_cast<double>(x);
            const std::size_t i = y * out_w + x;
            map_x[i] = M[0] * xd + M[1] * yd + M[2];
            map_y[i] = M[3] * xd + M[4] * yd + M[5];
        }
    }
    slimcv::RemapOptions ropts;
    ropts.order = slimcv::RemapOrder::cubic;
    ropts.border = slimcv::GaussianBorder::constant;
    ropts.cval = 0.0;
    ropts.prefilter = true;
    {
        nb::gil_scoped_release release;
        slimcv::remap_2d_into(
            mov.data.data(), map_y.data(), map_x.data(), out.mutable_data(),
            slimcv::PixelType::float64, slimcv::PixelType::float64, slimcv::PixelType::float64,
            mov.h, mov.w, mov.c, out_h, out_w, ropts);
    }
    return out;
}

b::array_t<double> warp_image_by_flow(
    const ImageViewF64& img,
    const double* disp_y,
    const double* disp_x) {
    const Shape out_shape = (img.ndim == 3)
        ? Shape{static_cast<Py_ssize_t>(img.h), static_cast<Py_ssize_t>(img.w), static_cast<Py_ssize_t>(img.c)}
        : Shape{static_cast<Py_ssize_t>(img.h), static_cast<Py_ssize_t>(img.w)};
    auto out = b::alloc_c_array<double>(out_shape);
    const std::size_t n = img.h * img.w;
    std::vector<double> map_y(n), map_x(n);
    for (std::size_t y = 0; y < img.h; ++y) {
        const double yd = static_cast<double>(y);
        for (std::size_t x = 0; x < img.w; ++x) {
            const std::size_t i = y * img.w + x;
            map_y[i] = yd + disp_y[i];
            map_x[i] = static_cast<double>(x) + disp_x[i];
        }
    }
    slimcv::RemapOptions ropts;
    ropts.order = slimcv::RemapOrder::cubic;
    ropts.border = slimcv::GaussianBorder::nearest;
    ropts.prefilter = true;
    {
        nb::gil_scoped_release release;
        slimcv::remap_2d_into(
            img.data.data(), map_y.data(), map_x.data(), out.mutable_data(),
            slimcv::PixelType::float64, slimcv::PixelType::float64, slimcv::PixelType::float64,
            img.h, img.w, img.c, img.h, img.w, ropts);
    }
    return out;
}

nb::dict register_mattes_mi_py(
    nb::handle fixed_obj,
    nb::handle moving_obj,
    const std::string& transform_str,
    int num_bins,
    int levels,
    int max_iters,
    double tol) {
    const auto transform = slimcv::parse_mattes_transform(transform_str);
    if (num_bins < 6) {
        throw nb::value_error("num_bins must be >= 6");
    }
    if (levels < 1 || max_iters < 1) {
        throw nb::value_error("levels and max_iters must be >= 1");
    }
    if (!std::isfinite(tol) || tol <= 0.0) {
        throw nb::value_error("tol must be positive and finite");
    }

    const ImageViewF64 fixed = extract_finite_image(fixed_obj, "fixed", 2);
    const ImageViewF64 moving = extract_finite_image(moving_obj, "moving", 2);

    slimcv::MattesMiOptions opts;
    opts.transform = transform;
    opts.num_bins = num_bins;
    opts.levels = levels;
    opts.max_iters = max_iters;
    opts.tol = tol;

    slimcv::MattesMiResult res;
    bool ok = false;
    {
        nb::gil_scoped_release release;
        ok = slimcv::register_mattes_mi(
            fixed.gray.data(), fixed.h, fixed.w,
            moving.gray.data(), moving.h, moving.w,
            opts, res);
    }
    if (!ok) {
        throw nb::value_error("register_mattes_mi failed");
    }

    auto mat_arr = b::alloc_c_array<double>({3, 3});
    std::memcpy(mat_arr.mutable_data(), res.matrix.data(), 9 * sizeof(double));

    b::array_t<double> warped_arr = (moving.ndim == 2 && moving.c == 1)
        ? make_2d_array(res.warped, fixed.h, fixed.w)
        : warp_image_by_matrix(moving, res.matrix, fixed.h, fixed.w);

    nb::dict out;
    out["matrix"] = mat_arr;
    out["mi"] = nb::float_(res.mi);
    out["warped"] = warped_arr;
    out["converged"] = nb::bool_(res.converged);
    return out;
}

nb::tuple register_bspline_ffd_py(
    nb::handle fixed_obj,
    nb::handle moving_obj,
    int grid_spacing,
    const std::string& metric_str,
    double reg_weight,
    int levels,
    int max_iters) {
    const auto metric = slimcv::parse_nonrigid_metric(metric_str);
    if (grid_spacing < 2) {
        throw nb::value_error("grid_spacing must be >= 2");
    }
    if (!std::isfinite(reg_weight) || reg_weight < 0.0) {
        throw nb::value_error("reg_weight must be non-negative and finite");
    }
    if (levels < 1 || max_iters < 1) {
        throw nb::value_error("levels and max_iters must be >= 1");
    }

    const ImageViewF64 fixed = extract_finite_image(fixed_obj, "fixed", 4);
    const ImageViewF64 moving = extract_finite_image(moving_obj, "moving", 4);
    if (fixed.h != moving.h || fixed.w != moving.w) {
        throw nb::value_error("fixed and moving must have matching spatial dimensions");
    }

    slimcv::BsplineFfdOptions opts;
    opts.grid_spacing = grid_spacing;
    opts.metric = metric;
    opts.reg_weight = reg_weight;
    opts.levels = levels;
    opts.max_iters = max_iters;

    slimcv::NonrigidFieldResult res;
    bool ok = false;
    {
        nb::gil_scoped_release release;
        ok = slimcv::register_bspline_ffd(
            fixed.gray.data(), moving.gray.data(), fixed.h, fixed.w, opts, res);
    }
    if (!ok) {
        throw nb::value_error("register_bspline_ffd failed");
    }

    b::array_t<double> warped_arr = (moving.ndim == 2 && moving.c == 1)
        ? make_2d_array(res.warped, fixed.h, fixed.w)
        : warp_image_by_flow(moving, res.disp_y.data(), res.disp_x.data());

    return nb::make_tuple(
        warped_arr,
        make_2d_array(res.disp_y, fixed.h, fixed.w),
        make_2d_array(res.disp_x, fixed.h, fixed.w));
}

nb::tuple register_demons_py(
    nb::handle fixed_obj,
    nb::handle moving_obj,
    bool diffeomorphic,
    double sigma_fluid,
    double sigma_diff,
    int levels,
    int max_iters,
    double max_step) {
    if (!std::isfinite(sigma_fluid) || sigma_fluid < 0.0 ||
        !std::isfinite(sigma_diff) || sigma_diff < 0.0) {
        throw nb::value_error("sigma_fluid and sigma_diff must be non-negative and finite");
    }
    if (levels < 1 || max_iters < 1) {
        throw nb::value_error("levels and max_iters must be >= 1");
    }
    if (!std::isfinite(max_step) || max_step <= 0.0) {
        throw nb::value_error("max_step must be positive and finite");
    }

    const ImageViewF64 fixed = extract_finite_image(fixed_obj, "fixed", 4);
    const ImageViewF64 moving = extract_finite_image(moving_obj, "moving", 4);
    if (fixed.h != moving.h || fixed.w != moving.w) {
        throw nb::value_error("fixed and moving must have matching spatial dimensions");
    }

    slimcv::DemonsOptions opts;
    opts.diffeomorphic = diffeomorphic;
    opts.sigma_fluid = sigma_fluid;
    opts.sigma_diff = sigma_diff;
    opts.levels = levels;
    opts.max_iters = max_iters;
    opts.max_step = max_step;

    slimcv::NonrigidFieldResult res;
    bool ok = false;
    {
        nb::gil_scoped_release release;
        ok = slimcv::register_demons(
            fixed.gray.data(), moving.gray.data(), fixed.h, fixed.w, opts, res);
    }
    if (!ok) {
        throw nb::value_error("register_demons failed");
    }

    b::array_t<double> warped_arr = (moving.ndim == 2 && moving.c == 1)
        ? make_2d_array(res.warped, fixed.h, fixed.w)
        : warp_image_by_flow(moving, res.disp_y.data(), res.disp_x.data());

    return nb::make_tuple(
        warped_arr,
        make_2d_array(res.disp_y, fixed.h, fixed.w),
        make_2d_array(res.disp_x, fixed.h, fixed.w));
}

nb::dict register_syn_py(
    nb::handle fixed_obj,
    nb::handle moving_obj,
    double sigma_grad,
    double sigma_total,
    int levels,
    int max_iters,
    double step_size) {
    if (!std::isfinite(sigma_grad) || sigma_grad < 0.0 ||
        !std::isfinite(sigma_total) || sigma_total < 0.0) {
        throw nb::value_error("sigma_grad and sigma_total must be non-negative and finite");
    }
    if (levels < 1 || max_iters < 1) {
        throw nb::value_error("levels and max_iters must be >= 1");
    }
    if (!std::isfinite(step_size) || step_size <= 0.0) {
        throw nb::value_error("step_size must be positive and finite");
    }

    const ImageViewF64 fixed = extract_finite_image(fixed_obj, "fixed", 4);
    const ImageViewF64 moving = extract_finite_image(moving_obj, "moving", 4);
    if (fixed.h != moving.h || fixed.w != moving.w) {
        throw nb::value_error("fixed and moving must have matching spatial dimensions");
    }

    slimcv::SynOptions opts;
    opts.sigma_grad = sigma_grad;
    opts.sigma_total = sigma_total;
    opts.levels = levels;
    opts.max_iters = max_iters;
    opts.step_size = step_size;

    slimcv::SynResult res;
    bool ok = false;
    {
        nb::gil_scoped_release release;
        ok = slimcv::register_syn(
            fixed.gray.data(), moving.gray.data(), fixed.h, fixed.w, opts, res);
    }
    if (!ok) {
        throw nb::value_error("register_syn failed");
    }

    const std::size_t n = fixed.h * fixed.w;
    b::array_t<double> warped_moving_arr = (moving.ndim == 2 && moving.c == 1)
        ? make_2d_array(res.warped_moving, fixed.h, fixed.w)
        : warp_image_by_flow(moving, res.forward_flow.data(), res.forward_flow.data() + n);

    b::array_t<double> warped_fixed_arr = (fixed.ndim == 2 && fixed.c == 1)
        ? make_2d_array(res.warped_fixed, fixed.h, fixed.w)
        : warp_image_by_flow(fixed, res.inverse_flow.data(), res.inverse_flow.data() + n);

    nb::dict out;
    out["warped_moving"] = warped_moving_arr;
    out["warped_fixed"] = warped_fixed_arr;
    out["forward_flow"] = make_flow_array(res.forward_flow, fixed.h, fixed.w);
    out["inverse_flow"] = make_flow_array(res.inverse_flow, fixed.h, fixed.w);
    return out;
}

} // namespace

void bind_nonrigid_registration(nanobind::module_& sub, nanobind::list& names) {
    sub.def("register_mattes_mi", &register_mattes_mi_py,
            "fixed"_a, "moving"_a, nb::kw_only(),
            "transform"_a = "rigid", "num_bins"_a = 32, "levels"_a = 3,
            "max_iters"_a = 100, "tol"_a = 1e-6);
    names.append("register_mattes_mi");

    sub.def("register_bspline_ffd", &register_bspline_ffd_py,
            "fixed"_a, "moving"_a, nb::kw_only(),
            "grid_spacing"_a = 16, "metric"_a = "ssd", "reg_weight"_a = 0.01,
            "levels"_a = 3, "max_iters"_a = 60);
    names.append("register_bspline_ffd");

    sub.def("register_demons", &register_demons_py,
            "fixed"_a, "moving"_a, nb::kw_only(),
            "diffeomorphic"_a = true, "sigma_fluid"_a = 1.0, "sigma_diff"_a = 2.0,
            "levels"_a = 3, "max_iters"_a = 40, "max_step"_a = 2.0);
    names.append("register_demons");

    sub.def("register_syn", &register_syn_py,
            "fixed"_a, "moving"_a, nb::kw_only(),
            "sigma_grad"_a = 3.0, "sigma_total"_a = 0.5, "levels"_a = 3,
            "max_iters"_a = 30, "step_size"_a = 0.25);
    names.append("register_syn");

    static PyMethodDef functions[] = {
        SLIMCV_EXPOSE_SIGNATURE(register_mattes_mi, "fixed, moving, *, transform='rigid', num_bins=32, levels=3, max_iters=100, tol=1e-6"),
        SLIMCV_EXPOSE_SIGNATURE(register_bspline_ffd, "fixed, moving, *, grid_spacing=16, metric='ssd', reg_weight=0.01, levels=3, max_iters=60"),
        SLIMCV_EXPOSE_SIGNATURE(register_demons, "fixed, moving, *, diffeomorphic=True, sigma_fluid=1.0, sigma_diff=2.0, levels=3, max_iters=40, max_step=2.0"),
        SLIMCV_EXPOSE_SIGNATURE(register_syn, "fixed, moving, *, sigma_grad=3.0, sigma_total=0.5, levels=3, max_iters=30, step_size=0.25"),
    };
    for (auto& def : functions) {
        b::expose_signature(sub, def);
    }
}
