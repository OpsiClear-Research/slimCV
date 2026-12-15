#include "bind_api_common.hpp"
#include "bind_pixel_type.hpp"

#include "slimcv/fast_filters.hpp"

#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace nb = nanobind;
namespace b = slimcv::bindings;
using namespace nb::literals;

namespace {

using Shape = std::vector<Py_ssize_t>;

Shape dimensions(const b::array& a) {
    return {a.shape(), a.shape() + a.ndim()};
}

std::vector<std::size_t> size_shape(const b::array& a) {
    std::vector<std::size_t> out(static_cast<std::size_t>(a.ndim()));
    for (Py_ssize_t d = 0; d < a.ndim(); ++d) {
        out[static_cast<std::size_t>(d)] = static_cast<std::size_t>(a.shape(d));
    }
    return out;
}

b::array checked_array(nb::handle obj) {
    auto a = b::as_array(obj);
    b::check_array_storage_with_buffers(a);
    return a;
}

b::array native_contiguous(nb::handle obj) {
    auto a = checked_array(obj);
    if (!b::is_native_byteorder(a.dtype())) {
        auto nb_eq = a.dtype().attr("newbyteorder")("=");
        a = nb::cast<b::array>(a.attr("astype")(nb_eq));
    }
    return b::prepare_aligned_c_array(a, true, "unable to prepare contiguous array");
}

double parse_number(nb::handle h) {
    const double v = PyFloat_AsDouble(h.ptr());
    if (PyErr_Occurred()) {
        throw nb::python_error();
    }
    return v;
}

bool is_sequence_arg(nb::handle h) {
    return !PyUnicode_Check(h.ptr()) && PySequence_Check(h.ptr()) &&
           !(PyArray_Check(h.ptr()) && b::as_array(h).ndim() == 0);
}

slimcv::IirMethod parse_iir_method(const std::string& method) {
    if (method == "young_van_vliet" || method == "yvv") {
        return slimcv::IirMethod::young_van_vliet;
    }
    if (method == "deriche") {
        return slimcv::IirMethod::deriche;
    }
    throw nb::value_error(("unsupported IIR method: '" + method + "'").c_str());
}

std::vector<double> parse_sigmas(
    nb::handle sigma_obj,
    std::size_t ndim,
    nb::handle channel_axis) {
    if (ndim == 0) {
        throw nb::value_error("gaussian_iir requires at least a 1D array");
    }
    std::optional<Py_ssize_t> ca = b::resolve_channel_axis(channel_axis, static_cast<Py_ssize_t>(ndim));
    const std::size_t expected = ca.has_value() ? (ndim - 1) : ndim;

    std::vector<double> spatial;
    if (!is_sequence_arg(sigma_obj)) {
        const double s = parse_number(sigma_obj);
        if (!std::isfinite(s) || s < 0.0) {
            throw nb::value_error("sigma must be finite and non-negative");
        }
        spatial.assign(expected, s);
    } else {
        auto seq = b::snapshot_sequence_tuple(sigma_obj, "sigma must be a float or sequence of floats");
        if (seq.size() == ndim && ca.has_value()) {
            std::vector<double> full(ndim);
            for (std::size_t d = 0; d < ndim; ++d) {
                full[d] = parse_number(seq[d]);
                if (!std::isfinite(full[d]) || full[d] < 0.0) {
                    throw nb::value_error("sigma entries must be finite and non-negative");
                }
            }
            return full;
        }
        if (seq.size() != expected) {
            throw nb::value_error("sigma sequence length must match spatial dimensions");
        }
        spatial.resize(expected);
        for (std::size_t d = 0; d < expected; ++d) {
            spatial[d] = parse_number(seq[d]);
            if (!std::isfinite(spatial[d]) || spatial[d] < 0.0) {
                throw nb::value_error("sigma entries must be finite and non-negative");
            }
        }
    }

    if (ca.has_value()) {
        spatial.insert(spatial.begin() + *ca, 0.0);
    }
    return spatial;
}

nb::object gaussian_iir_py(
    nb::handle image,
    nb::handle sigma,
    int order,
    const std::string& method,
    nb::handle channel_axis,
    nb::handle out) {
    if (order < 0 || order > 2) {
        throw nb::value_error("gaussian_iir order must be 0, 1, or 2");
    }
    const auto iir_method = parse_iir_method(method);

    auto arr = native_contiguous(image);
    const auto ndim = static_cast<std::size_t>(arr.ndim());
    const auto shape = dimensions(arr);
    const auto sizes = size_shape(arr);
    const auto sigmas = parse_sigmas(sigma, ndim, channel_axis);

    const int src_num = arr.dtype().num();
    slimcv::PixelType src_pt = slimcv::PixelType::float64;
    if (src_num == NPY_UINT8) {
        src_pt = slimcv::PixelType::uint8;
    } else if (src_num == NPY_FLOAT) {
        src_pt = slimcv::PixelType::float32;
    } else if (src_num == NPY_DOUBLE) {
        src_pt = slimcv::PixelType::float64;
    } else {
        arr = b::as_c_array<double>(arr);
        src_pt = slimcv::PixelType::float64;
    }

    slimcv::PixelType dst_pt = src_pt;
    b::array target;
    bool direct_out = false;
    if (!out.is_none()) {
        target = b::validate_out_array(out, shape, NPY_NOTYPE);
        const int dst_num = target.dtype().num();
        if (dst_num == NPY_UINT8) {
            dst_pt = slimcv::PixelType::uint8;
            direct_out = true;
        } else if (dst_num == NPY_FLOAT) {
            dst_pt = slimcv::PixelType::float32;
            direct_out = true;
        } else if (dst_num == NPY_DOUBLE) {
            dst_pt = slimcv::PixelType::float64;
            direct_out = true;
        } else {
            dst_pt = slimcv::PixelType::float64;
        }
    }

    b::array result = direct_out
        ? target
        : (dst_pt == slimcv::PixelType::uint8
            ? b::array(b::alloc_c_array<std::uint8_t>(shape))
            : (dst_pt == slimcv::PixelType::float32
                ? b::array(b::alloc_c_array<float>(shape))
                : b::array(b::alloc_c_array<double>(shape))));

    const std::size_t count = static_cast<std::size_t>(arr.size());
    const void* src_ptr = arr.data();
    void* dst_ptr = result.mutable_data();

    bool ok = true;
    {
        b::optional_gil_release release(count >= 4096);
        ok = slimcv::gaussian_iir_into(src_ptr, dst_ptr, src_pt, dst_pt, sizes, sigmas, order, iir_method);
    }
    if (!ok) {
        throw nb::value_error("gaussian_iir failed due to invalid shape, sigma, or pixel type");
    }

    if (!out.is_none() && !direct_out) {
        if (PyArray_CopyInto(target.array_ptr(), result.array_ptr()) < 0) {
            throw nb::python_error();
        }
        return target;
    }
    return result;
}

nb::object guided_filter_py(
    nb::handle guide,
    nb::handle src,
    int radius,
    double eps,
    int subsample) {
    if (radius < 0) {
        throw nb::value_error("guided_filter radius must be non-negative");
    }
    if (!std::isfinite(eps) || eps < 0.0) {
        throw nb::value_error("guided_filter eps must be finite and non-negative");
    }
    if (subsample < 1) {
        throw nb::value_error("guided_filter subsample must be >= 1");
    }

    auto g_arr = native_contiguous(guide);
    auto s_arr = native_contiguous(src);

    if (g_arr.ndim() != 2 && g_arr.ndim() != 3) {
        throw nb::value_error("guided_filter guide must be 2D (H, W) or 3D (H, W, C)");
    }
    if (s_arr.ndim() != 2 && s_arr.ndim() != 3) {
        throw nb::value_error("guided_filter src must be 2D (H, W) or 3D (H, W, C)");
    }

    const Py_ssize_t h = g_arr.shape(0);
    const Py_ssize_t w = g_arr.shape(1);
    if (h <= 0 || w <= 0) {
        throw nb::value_error("guided_filter requires non-empty images");
    }
    if (s_arr.shape(0) != h || s_arr.shape(1) != w) {
        throw nb::value_error("guided_filter guide and src spatial dimensions must match");
    }

    const std::size_t g_ch = (g_arr.ndim() == 3) ? static_cast<std::size_t>(g_arr.shape(2)) : 1;
    const std::size_t s_ch = (s_arr.ndim() == 3) ? static_cast<std::size_t>(s_arr.shape(2)) : 1;
    if (g_ch != 1 && g_ch != 3) {
        throw nb::value_error("guided_filter supports 1 or 3 guide channels");
    }
    if (s_ch == 0) {
        throw nb::value_error("guided_filter src must have at least 1 channel");
    }

    const bool use_f32 = (g_arr.dtype().num() == NPY_FLOAT && s_arr.dtype().num() == NPY_FLOAT);
    const Shape out_shape = dimensions(s_arr);
    const std::size_t total = static_cast<std::size_t>(s_arr.size());

    bool ok = true;
    if (use_f32) {
        auto gf = b::as_c_array<float>(g_arr);
        auto sf = b::as_c_array<float>(s_arr);
        auto out = b::alloc_c_array<float>(out_shape);
        const float* gp = gf.data();
        const float* sp = sf.data();
        float* dp = out.mutable_data();
        {
            b::optional_gil_release release(total >= 4096);
            ok = slimcv::guided_filter_into(
                gp, sp, dp,
                static_cast<std::size_t>(h), static_cast<std::size_t>(w),
                g_ch, s_ch, radius, eps, subsample);
        }
        if (!ok) throw nb::value_error("guided_filter execution failed");
        return out;
    }

    auto gd = b::as_c_array<double>(g_arr);
    auto sd = b::as_c_array<double>(s_arr);
    auto out = b::alloc_c_array<double>(out_shape);
    const double* gp = gd.data();
    const double* sp = sd.data();
    double* dp = out.mutable_data();
    {
        b::optional_gil_release release(total >= 4096);
        ok = slimcv::guided_filter_into(
            gp, sp, dp,
            static_cast<std::size_t>(h), static_cast<std::size_t>(w),
            g_ch, s_ch, radius, eps, subsample);
    }
    if (!ok) throw nb::value_error("guided_filter execution failed");
    return out;
}

nb::object bilateral_grid_py(
    nb::handle image,
    double sigma_spatial,
    double sigma_range) {
    if (!std::isfinite(sigma_spatial) || sigma_spatial <= 0.0) {
        throw nb::value_error("bilateral_grid sigma_spatial must be finite and > 0");
    }
    if (!std::isfinite(sigma_range) || sigma_range <= 0.0) {
        throw nb::value_error("bilateral_grid sigma_range must be finite and > 0");
    }

    auto arr = native_contiguous(image);
    if (arr.ndim() != 2 && arr.ndim() != 3) {
        throw nb::value_error("bilateral_grid requires a 2D (H, W) or 3D (H, W, C) image");
    }
    const Py_ssize_t h = arr.shape(0);
    const Py_ssize_t w = arr.shape(1);
    const std::size_t ch = (arr.ndim() == 3) ? static_cast<std::size_t>(arr.shape(2)) : 1;
    if (h <= 0 || w <= 0 || ch == 0) {
        throw nb::value_error("bilateral_grid requires non-empty images");
    }

    const Shape out_shape = dimensions(arr);
    const std::size_t total = static_cast<std::size_t>(arr.size());
    const bool use_f32 = (arr.dtype().num() == NPY_FLOAT);

    bool ok = true;
    if (use_f32) {
        auto sf = b::as_c_array<float>(arr);
        auto out = b::alloc_c_array<float>(out_shape);
        const float* sp = sf.data();
        float* dp = out.mutable_data();
        {
            b::optional_gil_release release(total >= 4096);
            ok = slimcv::bilateral_grid_into(
                sp, dp, static_cast<std::size_t>(h), static_cast<std::size_t>(w), ch,
                sigma_spatial, sigma_range);
        }
        if (!ok) throw nb::value_error("bilateral_grid failed (invalid parameters or grid too large)");
        return out;
    }

    auto sd = b::as_c_array<double>(arr);
    auto out = b::alloc_c_array<double>(out_shape);
    const double* sp = sd.data();
    double* dp = out.mutable_data();
    {
        b::optional_gil_release release(total >= 4096);
        ok = slimcv::bilateral_grid_into(
            sp, dp, static_cast<std::size_t>(h), static_cast<std::size_t>(w), ch,
            sigma_spatial, sigma_range);
    }
    if (!ok) throw nb::value_error("bilateral_grid failed (invalid parameters or grid too large)");
    return out;
}

nb::object permutohedral_filter_py(
    nb::handle features,
    nb::handle values,
    double spatial_std) {
    if (!std::isfinite(spatial_std) || spatial_std <= 0.0) {
        throw nb::value_error("permutohedral_filter spatial_std must be finite and > 0");
    }

    auto f_arr = native_contiguous(features);
    auto v_arr = native_contiguous(values);

    std::size_t n_points = 0;
    std::size_t feat_dim = 0;
    std::size_t val_dim = 0;

    if (f_arr.ndim() == 1) {
        n_points = static_cast<std::size_t>(f_arr.shape(0));
        feat_dim = 1;
        if (v_arr.ndim() == 1) {
            if (v_arr.shape(0) != f_arr.shape(0)) {
                throw nb::value_error("features and values point counts must match");
            }
            val_dim = 1;
        } else if (v_arr.ndim() == 2) {
            if (v_arr.shape(0) != f_arr.shape(0)) {
                throw nb::value_error("features and values point counts must match");
            }
            val_dim = static_cast<std::size_t>(v_arr.shape(1));
        } else {
            throw nb::value_error("values must be 1D or 2D for 1D features");
        }
    } else if (f_arr.ndim() == 2) {
        n_points = static_cast<std::size_t>(f_arr.shape(0));
        feat_dim = static_cast<std::size_t>(f_arr.shape(1));
        if (v_arr.ndim() == 1) {
            if (v_arr.shape(0) != f_arr.shape(0)) {
                throw nb::value_error("features and values point counts must match");
            }
            val_dim = 1;
        } else if (v_arr.ndim() == 2) {
            if (v_arr.shape(0) != f_arr.shape(0)) {
                throw nb::value_error("features and values point counts must match");
            }
            val_dim = static_cast<std::size_t>(v_arr.shape(1));
        } else {
            throw nb::value_error("values must be 1D or 2D when features is 2D");
        }
    } else if (f_arr.ndim() == 3) {
        const Py_ssize_t h = f_arr.shape(0);
        const Py_ssize_t w = f_arr.shape(1);
        n_points = static_cast<std::size_t>(h) * static_cast<std::size_t>(w);
        feat_dim = static_cast<std::size_t>(f_arr.shape(2));
        if (v_arr.ndim() == 2) {
            if (v_arr.shape(0) != h || v_arr.shape(1) != w) {
                throw nb::value_error("features and values spatial dimensions must match");
            }
            val_dim = 1;
        } else if (v_arr.ndim() == 3) {
            if (v_arr.shape(0) != h || v_arr.shape(1) != w) {
                throw nb::value_error("features and values spatial dimensions must match");
            }
            val_dim = static_cast<std::size_t>(v_arr.shape(2));
        } else {
            throw nb::value_error("values must be 2D or 3D when features is 3D");
        }
    } else {
        throw nb::value_error("features must be 1D (N,), 2D (N, D), or 3D (H, W, D)");
    }

    if (feat_dim == 0 || val_dim == 0) {
        throw nb::value_error("feature_dim and value_dim must be positive");
    }

    const Shape out_shape = dimensions(v_arr);
    const std::size_t total = static_cast<std::size_t>(v_arr.size());
    const bool use_f32 = (f_arr.dtype().num() == NPY_FLOAT && v_arr.dtype().num() == NPY_FLOAT);

    bool ok = true;
    if (use_f32) {
        auto ff = b::as_c_array<float>(f_arr);
        auto vf = b::as_c_array<float>(v_arr);
        auto out = b::alloc_c_array<float>(out_shape);
        const float* fp = ff.data();
        const float* vp = vf.data();
        float* op = out.mutable_data();
        {
            b::optional_gil_release release(total >= 1024);
            ok = slimcv::permutohedral_filter_into(fp, feat_dim, vp, val_dim, op, n_points, spatial_std);
        }
        if (!ok) throw nb::value_error("permutohedral_filter execution failed");
        return out;
    }

    auto fd = b::as_c_array<double>(f_arr);
    auto vd = b::as_c_array<double>(v_arr);
    auto out = b::alloc_c_array<double>(out_shape);
    const double* fp = fd.data();
    const double* vp = vd.data();
    double* op = out.mutable_data();
    {
        b::optional_gil_release release(total >= 1024);
        ok = slimcv::permutohedral_filter_into(fp, feat_dim, vp, val_dim, op, n_points, spatial_std);
    }
    if (!ok) throw nb::value_error("permutohedral_filter execution failed");
    return out;
}

} // namespace

void bind_fast_filters(nanobind::module_& sub, nanobind::list& names) {
    sub.def("gaussian_iir", &gaussian_iir_py,
            "image"_a, "sigma"_a = 1.0, "order"_a = 0, "method"_a = "young_van_vliet",
            nb::kw_only(), "channel_axis"_a = nb::none(), "out"_a = nb::none());
    names.append("gaussian_iir");

    sub.def("guided_filter", &guided_filter_py,
            "guide"_a, "src"_a, "radius"_a = 4, "eps"_a = 1e-2,
            nb::kw_only(), "subsample"_a = 1);
    names.append("guided_filter");

    sub.def("bilateral_grid", &bilateral_grid_py,
            "image"_a, "sigma_spatial"_a = 4.0, "sigma_range"_a = 0.1);
    names.append("bilateral_grid");

    sub.def("permutohedral_filter", &permutohedral_filter_py,
            "features"_a, "values"_a, "spatial_std"_a = 1.0);
    names.append("permutohedral_filter");
}
