// Public orchestration for the SlimCV native API. Algorithm conventions follow
// scikit-image (BSD-3-Clause), see third_party/scikit-image-LICENSE.txt.
#include "bind_api_common.hpp"
#include "slimcv/rolling_ball.hpp"
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/vector.h>
#include <numpy/ufuncobject.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace nb = nanobind;
namespace b = slimcv::bindings;
using namespace nb::literals;

namespace {
using Obj = nb::object;
using Shape = std::vector<Py_ssize_t>;
auto np() { return nb::module_::import_("numpy"); }
auto core() { return nb::module_::import_("slimcv._core"); }
Shape shape(nb::handle a) { return nb::cast<Shape>(a.attr("shape")); }
[[noreturn]] void unsupported(const char* api) {
    PyErr_Format(PyExc_NotImplementedError, "%s does not support these inputs", api);
    throw nb::python_error();
}
Obj checked(Obj result, const char* api) {
    if (result.is_none())
        unsupported(api);
    return result;
}
void warn(PyObject* category, const char* msg) {
    if (PyErr_WarnEx(category, msg, 1) < 0)
        throw nb::python_error();
}

Obj float_image(Obj image) {
    auto a = b::as_array(image);
    if (a.dtype().kind() == 'f')
        return a.attr("astype")(a.itemsize() <= 4 ? "f" : "d", "copy"_a = false);
    return core().attr("util").attr("img_as_float")(image);
}
template <class F> Obj apply_channels(Obj image, Obj axis, F function) {
    if (axis.is_none())
        return function(image);
    auto n = np();
    auto planes = n.attr("moveaxis")(image, axis, 0);
    Obj out = n.attr("zeros_like")(image), dest = n.attr("moveaxis")(out, axis, 0);
    for (size_t i = 0; i < nb::len(planes); ++i)
        dest[i] = function(planes[i]);
    return out;
}
bool tv_private_buffer(nb::handle value, nb::handle plane) {
    if (!b::is_exact_ndarray(plane) || !b::is_exact_ndarray(value) || Py_REFCNT(value.ptr()) != 1)
        return false;
    const auto buffer = nb::borrow<b::array>(value), input = nb::borrow<b::array>(plane);
    const auto dtype = buffer.dtype();
    return buffer.owndata() && buffer.writeable() && b::is_aligned_c(buffer) &&
           (dtype.num() == NPY_FLOAT || dtype.num() == NPY_DOUBLE) && b::is_native_byteorder(dtype) &&
           !b::has_metadata(dtype) && dtype.is(input.dtype()) && b::shapes_equal(buffer, input);
}
bool tv_ufunc(nb::handle function, const char* name) {
    if (Py_TYPE(function.ptr()) != &PyUFunc_Type)
        return false;
    const auto* op = reinterpret_cast<const PyUFuncObject*>(function.ptr());
    return op->name && std::strcmp(op->name, name) == 0;
}
Obj denoise_tv_chambolle(Obj image, double weight, double eps, int iterations, Obj axis) {
    auto n = np();
    const Obj profile = n.attr("__version__");
    const auto version = nb::cast<std::string_view>(profile);
    const bool finite_profile = version == "1.24.4" || version.starts_with("2.");
    return apply_channels(float_image(image), axis, [&](Obj plane) -> Obj {
        auto dims = shape(plane), pdims = dims;
        pdims.insert(pdims.begin(), dims.size());
        auto p = n.attr("zeros")(pdims, plane.attr("dtype")), g = n.attr("zeros_like")(p);
        auto d = n.attr("zeros")(dims, plane.attr("dtype"));
        auto c = core();
        if (finite_profile) {
            try {
                auto result = c.attr("tv_chambolle_finite_run")(plane, p, g, d, weight, eps, iterations,
                                                                profile, n.attr("getbufsize")());
                return result[0];
            } catch (nb::python_error& err) {
                if (!err.matches(PyExc_NotImplementedError))
                    throw;
            }
        }
        if (dims.empty() || iterations <= 0 || weight == 0)
            unsupported("denoise_tv_chambolle");
        // Legacy set_numeric_ops and ndarray subclasses can override + and the
        // in-place denominator arithmetic. Keep their operands independent.
        const bool fixed_ops = b::is_exact_ndarray(plane) && !nb::hasattr(n, "set_numeric_ops");
        Obj add;
        if (fixed_ops && iterations > 2) {
            auto op = nb::getattr(n, "add", nb::none());
            if (tv_ufunc(op, "add"))
                add = std::move(op);
        }
        Obj out = plane, initial, previous;
        double tau = .5 / dims.size();
        for (int i = 0; i < iterations; ++i) {
            if (i) {
                c.attr("tv_chambolle_divergence_into")(p, d);
                // The first addition determines the result layout; never write
                // into the input alias or a result retained by a callback.
                if (i > 1 && add.is_valid() && tv_private_buffer(out, plane) && tv_private_buffer(d, plane))
                    add(plane, d, "out"_a = out);
                else
                    out = plane + d;
            }
            // Divergence overwrites every element on the next iteration. Its
            // last reader is square; sum consumes the squares before norm.
            const Obj square = n.attr("square");
            const bool reuse = tv_private_buffer(d, plane) && tv_ufunc(square, "square");
            auto energy = (reuse ? square(d, "out"_a = d) : square(d)).attr("sum")();
            c.attr("tv_chambolle_gradient_into")(out, g);
            auto norm = reuse && fixed_ops ? d : n.attr("empty_like")(d);
            c.attr("tv_chambolle_norm_into")(g, norm);
            energy += nb::float_(weight) * norm.attr("sum")();
            norm *= nb::float_(tau / weight);
            norm += nb::int_(1);
            c.attr("tv_chambolle_dual_into")(p, g, norm, tau);
            energy /= nb::float_(double(b::as_array(plane).size()));
            if (!i)
                initial = energy;
            else if (n.attr("abs")(previous - energy) < nb::float_(eps) * initial)
                break;
            previous = energy;
        }
        return out;
    });
}
Obj denoise_tv_bregman(Obj image, double weight, int iterations, double eps, bool iso, Obj axis) {
    auto n = np();
    image = float_image(image);
    if (!axis.is_none())
        image = n.attr("moveaxis")(image, axis, -1);
    image = n.attr("atleast_3d")(image);
    auto dims = shape(image);
    if (dims.size() != 3)
        unsupported("denoise_tv_bregman");
    Shape ext = {dims[0] + 2, dims[1] + 2, dims[2]};
    Obj out = n.attr("zeros")(ext, image.attr("dtype"));
    Obj run = core().attr("tv_bregman_run");
    if (axis.is_none())
        run(n.attr("ascontiguousarray")(image), weight, iterations, eps, iso, out);
    else {
        ext[2] = 1;
        auto workspace = n.attr("zeros")(ext, image.attr("dtype"));
        for (Py_ssize_t i = 0; i < dims[2]; ++i) {
            auto index = nb::make_tuple(nb::ellipsis(), nb::slice(i, i + 1));
            run(n.attr("ascontiguousarray")(image[index]), weight, iterations, eps, iso, workspace);
            out[index] = workspace;
        }
    }
    auto trim = nb::slice(1, -1, 1);
    out = n.attr("squeeze")(out[nb::make_tuple(trim, trim)]);
    return axis.is_none() ? out : n.attr("moveaxis")(out, -1, axis);
}
Obj kernel(const Shape& half, double height, Obj radii) {
    if (half.empty())
        throw nb::value_error("need at least one array to stack");
    auto n = np();
    nb::list axes;
    Shape dims;
    for (auto h : half) {
        if (h > INT_MAX)
            unsupported("kernel extent");
        auto axis = n.attr("arange")(-h, h + 1, "dtype"_a = "d");
        axes.append(axis);
        dims.push_back(nb::len(axis));
    }
    auto out = n.attr("empty")(dims, "d");
    auto c = core();
    bool ok;
    if (radii.is_none())
        ok = nb::cast<bool>(
            c.attr("ball_kernel_apply")(nb::tuple(axes), height, height * height, out, b::current_workers()));
    else
        ok = nb::cast<bool>(
            c.attr("ellipsoid_kernel_apply")(nb::tuple(axes), radii, height, out, b::current_workers()));
    if (!ok)
        unsupported("kernel geometry");
    return out;
}
Obj ball_kernel(double radius, int rank) {
    if (rank < 1 || rank > NPY_MAXDIMS || !std::isfinite(radius) || std::abs(radius) > INT_MAX)
        unsupported("ball_kernel");
    return kernel(Shape(rank, Py_ssize_t(std::ceil(radius))), radius, nb::none());
}
Obj ellipsoid_kernel(Shape dims, double intensity) {
    for (auto& d : dims)
        d = std::max<Py_ssize_t>(d / 2, 1);
    return kernel(dims, intensity, np().attr("array")(dims, "d"));
}
Obj rolling_ball(Obj image, double radius, Obj k, bool safe, Obj old, Obj workers) {
    auto n = np();
    auto a = b::as_array(image);
    if (a.dtype().kind() == 'c')
        throw nb::value_error("complex valued input is not supported");
    if (!old.is(nb::ellipsis())) {
        warn(PyExc_FutureWarning,
             "Parameter `num_threads` is deprecated since version 0.26 and will be removed in 0.28 (or later). "
             "To avoid this warning, please use the parameter `workers` instead. For more details, see the "
             "documentation of `rolling_ball`.");
        if (!workers.is(nb::ellipsis()))
            throw nb::value_error("Both deprecated parameter `num_threads` and new parameter `workers` are "
                                  "used. Use only the latter to avoid conflicting values.");
        workers = old;
    }
    const char* dtype = a.dtype().kind() == 'f' && a.itemsize() <= 4 ? "f" : "d";
    auto img = a.attr("astype")(dtype, "copy"_a = false);
    if (k.is_none())
        k = ball_kernel(radius, a.ndim());
    k = n.attr("ascontiguousarray")(k, dtype);
    Shape kdims = shape(k), center = kdims;
    for (auto& d : center)
        d /= 2;
    auto diff = k[nb::tuple(nb::cast(center))] - k;
    diff[n.attr("isposinf")(k)] = n.attr("inf");
    auto out = n.attr("zeros_like")(a, "dtype"_a = dtype).attr("reshape")(-1);
    Obj owner = out.attr("base");
    int count = workers.is_none() || workers.is(nb::ellipsis()) ? 0 : nb::cast<int>(workers);
    core().attr("rolling_ball_apply")(img, diff.attr("ravel")(), kdims, owner.is_none() ? out : owner, safe,
                                      count ? count : b::current_workers());
    return out.attr("reshape")(a.attr("shape")).attr("astype")(a.attr("dtype"), "copy"_a = false);
}
std::vector<double> parse_rb_sampling(nb::handle obj, std::size_t ndim) {
    if (obj.is_none()) return {};
    auto raw = b::as_c_array<double>(b::as_array(obj));
    if (raw.ndim() == 0) return std::vector<double>(ndim, raw.data()[0]);
    if (raw.ndim() != 1 || static_cast<std::size_t>(raw.size()) != ndim)
        throw nb::value_error("sampling must be a scalar or 1D sequence matching image.ndim");
    return {raw.data(), raw.data() + ndim};
}
Obj rolling_ball_parabolic(Obj image, double radius, Obj sampling_obj, bool light_background) {
    auto a = b::as_array(image);
    if (a.dtype().kind() == 'c')
        throw nb::value_error("complex valued input is not supported");
    if (a.ndim() == 0)
        throw nb::value_error("rolling_ball_parabolic requires at least 1 dimension");
    const auto py_shape = shape(a);
    std::vector<std::size_t> sizes(py_shape.begin(), py_shape.end());
    const auto sampling = parse_rb_sampling(sampling_obj, sizes.size());
    const bool use_f32 = a.dtype().kind() == 'f' && a.itemsize() <= 4;
    if (use_f32) {
        auto img = b::as_c_array<float>(a);
        auto out = b::alloc_c_array<float>(py_shape);
        {
            b::optional_gil_release release(img.size() >= 4096);
            slimcv::rolling_ball_parabolic_into(img.data(), out.mutable_data(), sizes, radius, sampling, light_background);
        }
        return out.attr("astype")(a.attr("dtype"), "copy"_a = false);
    }
    auto img = b::as_c_array<double>(a);
    auto out = b::alloc_c_array<double>(py_shape);
    {
        b::optional_gil_release release(img.size() >= 4096);
        slimcv::rolling_ball_parabolic_into(img.data(), out.mutable_data(), sizes, radius, sampling, light_background);
    }
    return out.attr("astype")(a.attr("dtype"), "copy"_a = false);
}
Obj rolling_ball_fast(Obj image, double radius, Obj shrink_obj, bool light_background, bool nansafe, Obj workers_obj) {
    auto a = b::as_array(image);
    if (a.dtype().kind() == 'c')
        throw nb::value_error("complex valued input is not supported");
    if (a.ndim() == 0)
        throw nb::value_error("rolling_ball_fast requires at least 1 dimension");
    const auto py_shape = shape(a);
    std::vector<std::size_t> sizes(py_shape.begin(), py_shape.end());
    const int shrink = shrink_obj.is_none() ? 0 : nb::cast<int>(shrink_obj);
    if (!shrink_obj.is_none() && shrink < 1)
        throw nb::value_error("shrink_factor must be >= 1 or None");
    const int worker_count = workers_obj.is_none() ? b::current_workers() : nb::cast<int>(workers_obj);
    const bool use_f32 = a.dtype().kind() == 'f' && a.itemsize() <= 4;
    if (use_f32) {
        auto img = b::as_c_array<float>(a);
        auto out = b::alloc_c_array<float>(py_shape);
        {
            b::optional_gil_release release(img.size() >= 4096);
            slimcv::rolling_ball_fast_into(img.data(), out.mutable_data(), sizes, radius, shrink,
                                           light_background, nansafe, worker_count);
        }
        return out.attr("astype")(a.attr("dtype"), "copy"_a = false);
    }
    auto img = b::as_c_array<double>(a);
    auto out = b::alloc_c_array<double>(py_shape);
    {
        b::optional_gil_release release(img.size() >= 4096);
        slimcv::rolling_ball_fast_into(img.data(), out.mutable_data(), sizes, radius, shrink,
                                       light_background, nansafe, worker_count);
    }
    return out.attr("astype")(a.attr("dtype"), "copy"_a = false);
}
Obj denoise_bilateral(Obj image, Obj window, Obj color_sigma, double spatial, int bins, const std::string& mode,
                      double cval, Obj axis) {
    auto n = np();
    auto dims = shape(image);
    if (mode != "constant" || bins < 4 || bins > 65536 || !(spatial >= .25 && spatial <= 4) ||
        (axis.is_none() ? dims.size() != 2
                        : (dims.size() != 3 || dims.back() != 3 || nb::cast<int>(axis) != -1)))
        unsupported("denoise_bilateral");
    int win = window.is_none() ? std::max(5, 2 * int(std::ceil(3 * spatial)) + 1) : nb::cast<int>(window);
    if (win < 5 || win > 25 || !(win % 2))
        unsupported("denoise_bilateral");
    auto hi = image.attr("max")();
    if (hi.equal(image.attr("min")()))
        return image;
    if (color_sigma.is_none())
        color_sigma = image.attr("std")();
    auto values = n.attr("linspace")(0, hi, bins, "endpoint"_a = false);
    auto color = n.attr("exp")(nb::float_(-.5) * (values * values / (color_sigma * color_sigma)),
                               "dtype"_a = image.attr("dtype"));
    auto points = n.attr("arange")(-(win + 1) / 2, win / 2 + 1);
    auto dist = n.attr("hypot")(points.attr("reshape")(-1, 1), points);
    auto space = n.attr("exp")(nb::float_(-.5) * (dist * dist / nb::float_(spatial * spatial)),
                               "dtype"_a = image.attr("dtype"));
    return n.attr("squeeze")(
        checked(core().attr("denoise_bilateral_constant")(n.attr("atleast_3d")(image), hi, win, cval, color,
                                                          space.attr("ravel")()),
                "denoise_bilateral"));
}
int spatial_rank(Obj image, Obj axis, const char* name) {
    int rank = int(shape(image).size());
    if (!axis.is_none() && nb::cast<int>(axis) != -1 && nb::cast<int>(axis) != rank - 1)
        unsupported(name);
    return rank - int(!axis.is_none());
}
Obj denoise_nl_means(Obj image, int patch, int distance, double h, bool fast, double sigma, bool preserve_range,
                     Obj axis) {
    if (!fast)
        unsupported("denoise_nl_means");
    return checked(core().attr("restoration_nl_means")(image, spatial_rank(image, axis, "denoise_nl_means"),
                                                       patch, distance, h, sigma, preserve_range),
                   "denoise_nl_means")
        .attr("squeeze")();
}
Obj denoise_wavelet(Obj image, Obj sigma, const std::string& wavelet, const std::string& mode, Obj levels,
                    bool ycbcr, const std::string& method, bool rescale_sigma, Obj axis) {
    int rank = spatial_rank(image, axis, "denoise_wavelet"), length = wavelet == "db2" ? 4 : 2;
    if ((rank != 1 && rank != 2) || ycbcr || (length == 2 && wavelet != "db1" && wavelet != "haar") ||
        (mode != "soft" && mode != "hard") || (method != "BayesShrink" && method != "VisuShrink"))
        unsupported("denoise_wavelet");
    auto dims = shape(image);
    auto extent = *std::min_element(dims.begin(), dims.begin() + rank) / (length - 1);
    int max = -1;
    for (; extent; extent /= 2)
        ++max;
    int count = levels.is_none() ? std::max(max - 3, 1) : nb::cast<int>(levels);
    if (count > max || count < 0)
        unsupported("denoise_wavelet");
    return checked(core().attr("restoration_wavelet")(image, rank, length, count,
                                                      sigma.is_none() ? 0. : nb::cast<double>(sigma),
                                                      sigma.is_none(), mode == "soft", method == "BayesShrink",
                                                      rescale_sigma),
                   "denoise_wavelet");
}
Obj estimate_sigma(Obj image, bool average, Obj axis) {
    auto result = checked(core().attr("restoration_estimate_sigma")(
                              image, spatial_rank(image, axis, "estimate_sigma"), !axis.is_none()),
                          "estimate_sigma");
    if (axis.is_none())
        return np().attr("float64")(result);
    if (average)
        return np().attr("mean")(result);
    nb::list list;
    for (auto x : result)
        list.append(np().attr("float64")(x));
    return list;
}
Obj inpaint_biharmonic(Obj image, Obj mask, bool split, Obj axis) {
    if (split || spatial_rank(image, axis, "inpaint_biharmonic") != 2)
        unsupported("inpaint_biharmonic");
    return checked(core().attr("restoration_inpaint")(image, mask), "inpaint_biharmonic");
}
Obj unwrap_phase(Obj image, bool wrap, Obj rng) {
    if (wrap || (!rng.is_none() && shape(image).size() != 1))
        unsupported("unwrap_phase");
    return checked(core().attr("restoration_unwrap")(image, rng.is_none()), "unwrap_phase");
}
Obj richardson_lucy(Obj image, Obj psf, int count, bool clip, Obj epsilon) {
    return checked(core().attr("restoration_richardson_lucy")(
                       image, psf, count, clip, epsilon.is_none() ? 0. : nb::cast<double>(epsilon)),
                   "richardson_lucy");
}
} // namespace
void bind_api_restoration_extra(nb::module_&);
void bind_api_restoration(nb::module_& m) {
    auto sub = m.def_submodule("restoration");
    auto deprecated = nb::ellipsis();
    sub.def("denoise_tv_chambolle", &denoise_tv_chambolle, "image"_a, "weight"_a = .1, "eps"_a = .0002,
            "max_num_iter"_a = 200, nb::kw_only(), "channel_axis"_a = nb::none());
    sub.def("denoise_tv_bregman", &denoise_tv_bregman, "image"_a, "weight"_a = 5., "max_num_iter"_a = 100,
            "eps"_a = .001, "isotropic"_a = true, nb::kw_only(), "channel_axis"_a = nb::none());
    sub.def("ball_kernel", &ball_kernel, "radius"_a, "ndim"_a);
    sub.def("ellipsoid_kernel", &ellipsoid_kernel, "shape"_a, "intensity"_a);
    sub.def("rolling_ball", &rolling_ball, "image"_a, nb::kw_only(), "radius"_a = 100, "kernel"_a = nb::none(),
            "nansafe"_a = false, "num_threads"_a.none().sig("<DEPRECATED>") = deprecated,
            "workers"_a.none().sig("None") = deprecated);
    sub.def("rolling_ball_parabolic", &rolling_ball_parabolic, "image"_a, nb::kw_only(),
            "radius"_a = 100.0, "sampling"_a = nb::none(), "light_background"_a = false);
    sub.def("rolling_ball_fast", &rolling_ball_fast, "image"_a, nb::kw_only(),
            "radius"_a = 100.0, "shrink_factor"_a = nb::none(), "light_background"_a = false,
            "nansafe"_a = false, "workers"_a = nb::none());
    sub.def("denoise_bilateral", &denoise_bilateral, "image"_a, "win_size"_a = nb::none(),
            "sigma_color"_a = nb::none(), "sigma_spatial"_a = 1, "bins"_a = 10000, "mode"_a = "constant",
            "cval"_a = 0, nb::kw_only(), "channel_axis"_a = nb::none());
    sub.def("denoise_nl_means", &denoise_nl_means, "image"_a, "patch_size"_a = 7, "patch_distance"_a = 11,
            "h"_a = .1, "fast_mode"_a = true, "sigma"_a = 0., nb::kw_only(), "preserve_range"_a = false,
            "channel_axis"_a = nb::none());
    sub.def("denoise_wavelet", &denoise_wavelet, "image"_a, "sigma"_a = nb::none(), "wavelet"_a = "db1",
            "mode"_a = "soft", "wavelet_levels"_a = nb::none(), "convert2ycbcr"_a = false,
            "method"_a = "BayesShrink", "rescale_sigma"_a = true, nb::kw_only(), "channel_axis"_a = nb::none());
    sub.def("estimate_sigma", &estimate_sigma, "image"_a, "average_sigmas"_a = false, nb::kw_only(),
            "channel_axis"_a = nb::none());
    sub.def("inpaint_biharmonic", &inpaint_biharmonic, "image"_a, "mask"_a, nb::kw_only(),
            "split_into_regions"_a = false, "channel_axis"_a = nb::none());
    sub.def("richardson_lucy", &richardson_lucy, "image"_a, "psf"_a, "num_iter"_a = 50, "clip"_a = true,
            "filter_epsilon"_a = nb::none());
    sub.def("unwrap_phase", &unwrap_phase, "image"_a, "wrap_around"_a = false, "rng"_a = nb::none());
    bind_api_restoration_extra(sub);
    nb::list names;
    for (const char* name : {
        "denoise_tv_chambolle", "denoise_tv_bregman", "ball_kernel", "ellipsoid_kernel", "rolling_ball",
        "rolling_ball_parabolic", "rolling_ball_fast",
        "denoise_bilateral", "calibrate_denoiser", "cycle_spin", "denoise_invariant", "denoise_nl_means",
        "denoise_wavelet", "estimate_sigma", "inpaint_biharmonic", "richardson_lucy", "unsupervised_wiener",
        "unwrap_phase", "wiener"}) {
        names.append(name);
    }
    bind_enhance_restoration(sub, names);
    bind_deconv_restoration(sub, names);
    bind_bm3d_sr_restoration(sub, names);
    sub.attr("__all__") = names;
    slimcv::bind_api::register_restoration_comp_photo_ext(sub);
}
