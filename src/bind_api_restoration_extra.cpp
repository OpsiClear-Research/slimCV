// Public orchestration for the SlimCV native API. Algorithm conventions follow
// scikit-image (BSD-3-Clause), see third_party/scikit-image-LICENSE.txt.
#include "bind_api_common.hpp"
#include <iterator>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <algorithm>
#include <cmath>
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

Obj working_dtype(Obj image) {
    auto a = b::as_array(image);
    return np().attr(a.dtype().kind() == 'f' && a.itemsize() <= 4 ? "float32" : "float64");
}
struct Spectrum {
    Obj image, transfer, regularizer;
};
Spectrum spectrum(Obj image, Obj psf, Obj reg, bool real, bool fuse) {
    auto c = core(), n = np();
    auto dims = shape(image);
    auto dtype = working_dtype(image);
    if (!real || dims.empty() || shape(psf).size() != dims.size() || b::as_array(image).dtype().kind() == 'c')
        unsupported("restoration.wiener");
    auto prepared = n.attr("ascontiguousarray")(image, dtype);
    if (reg.is_none()) {
        if (*std::min_element(dims.begin(), dims.end()) < 3)
            unsupported("restoration.wiener");
        if (!fuse)
            reg = c.attr("restoration_extra_laplacian")(dims, dtype.is(n.attr("float32")));
    } else if (b::as_array(reg).dtype().kind() == 'c')
        reg = n.attr("ascontiguousarray")(reg.attr("real"), dtype);
    else {
        reg = c.attr("restoration_extra_transfer")(n.attr("ascontiguousarray")(reg, working_dtype(reg)), dims);
        reg = n.attr("ascontiguousarray")(reg.attr("real"), dtype);
    }
    auto spread = n.attr("ascontiguousarray")(psf.attr("real"), dtype);
    auto sdims = dims;
    sdims.back() = sdims.back() / 2 + 1;
    auto transfer = shape(spread) == sdims
                        ? spread.attr("astype")(n.attr("result_type")(dtype, n.attr("complex64")))
                        : c.attr("restoration_extra_transfer")(spread, dims);
    return {prepared, transfer, reg};
}
Obj wiener(Obj image, Obj psf, double balance, Obj reg, bool real, bool clip) {
    auto s = spectrum(image, psf, reg, real, true);
    return checked(core().attr("restoration_extra_wiener")(s.image, s.transfer, s.regularizer, balance, clip),
                   "restoration.wiener");
}
Obj unsupervised_wiener(Obj image, Obj psf, Obj reg, Obj options, bool real, bool clip, Obj rng) {
    auto c = core(), n = np();
    if (options.is_none())
        options = nb::dict();
    Obj get = options.attr("get");
    int maximum = nb::cast<int>(get("max_num_iter", 200)), minimum = nb::cast<int>(get("min_num_iter", 30));
    int burn = nb::cast<int>(get("burnin", 15));
    double threshold = nb::cast<double>(get("threshold", 1e-4));
    if (shape(image).size() != 2 || burn < 0 || maximum <= burn + 1 || !get("callback").is_none())
        unsupported("unsupervised_wiener");
    auto s = spectrum(image, psf, reg, real, false);
    auto data = c.attr("restoration_extra_gibbs_forward")(s.image);
    auto power = n.attr("square")(s.transfer.attr("real")) + n.attr("square")(s.transfer.attr("imag"));
    auto reg_power = n.attr("square")(s.regularizer);
    auto generator = n.attr("random").attr("default_rng")(rng);
    auto dims = shape(data);
    dims.insert(dims.begin(), 2);
    auto normals = n.attr("empty")(dims, "d"), total = n.attr("zeros_like")(data);
    nb::list noise, prior;
    noise.append(1);
    prior.append(1);
    double size = b::as_array(image).size();
    int count = 0;
    Obj scalar = data.attr("real").attr("dtype").attr("type");
    for (int i = 0; i < maximum; ++i) {
        generator.attr("standard_normal")("out"_a = normals);
        count = i - burn;
        bool measure = i > minimum && threshold > 0;
        auto sample = c.attr("restoration_extra_gibbs_accumulate")(data, s.transfer, s.regularizer, power,
                                                                   reg_power, noise[i], prior[i], normals,
                                                                   total, std::max(0, count), measure);
        noise.append(generator.attr("gamma")(size / 2, nb::int_(2) / scalar(sample[0])));
        prior.append(generator.attr("gamma")((size - 1) / 2, nb::int_(2) / scalar(sample[1])));
        if (measure && nb::cast<double>(sample[2]) < threshold)
            break;
    }
    total /= nb::int_(count);
    auto result = c.attr("restoration_extra_gibbs_inverse")(total, image.attr("shape"));
    if (clip)
        n.attr("clip")(result, -1, 1, "out"_a = result);
    nb::dict chains;
    chains["noise"] = noise;
    chains["prior"] = prior;
    return nb::make_tuple(result, chains);
}
nb::tuple phase_mask(size_t phase, int rank, int stride) {
    nb::list items;
    Shape start(rank);
    for (int d = rank; d--;) {
        start[d] = phase % stride;
        phase /= stride;
    }
    for (auto s : start)
        items.append(nb::slice(nb::int_(s), nb::none(), nb::int_(stride)));
    return nb::tuple(items);
}
size_t phase_count(int rank, int stride) {
    if (rank < 1 || stride < 1)
        throw nb::value_error("stride and spatial rank must be positive");
    size_t count = 1;
    for (int d = 0; d < rank; ++d) {
        if (count > size_t(PY_SSIZE_T_MAX) / stride)
            throw nb::value_error("mask grid is too large");
        count *= stride;
    }
    return count;
}
Obj working_image(Obj image) {
    if (b::as_array(image).dtype().kind() != 'f')
        image = core().attr("util").attr("img_as_float")(image);
    return image.attr("astype")(working_dtype(image), "copy"_a = false);
}
bool dense_real(Obj value) {
    if (!PyArray_CheckExact(value.ptr()))
        return false;
    auto a = nb::borrow<b::array>(value);
    return a.size() > 0 && b::is_aligned_c(a) && b::is_native_byteorder(a.dtype()) &&
           !b::has_metadata(a.dtype()) && (a.dtype().num() == NPY_FLOAT || a.dtype().num() == NPY_DOUBLE);
}
Obj denoise_batch(Obj image, Obj fn, nb::dict kw, Obj interp, Obj jobs, int stride, bool masked, bool compact) {
    auto c = core();
    Obj r = c.attr("restoration");
    bool bregman = fn.is(r.attr("denoise_tv_bregman"));
    if (!bregman && !fn.is(r.attr("denoise_tv_chambolle")))
        return nb::none();
    if (!dense_real(image) || shape(image).size() != 2 || !kw.attr("get")("channel_axis").is_none())
        return nb::none();
    for (auto [key, value] : kw) {
        auto name = nb::cast<std::string>(key);
        if (name != "weight" && name != "eps" && name != "max_num_iter" && name != "channel_axis" &&
            !(bregman && name == "isotropic"))
            return nb::none();
    }
    auto dims = shape(image);
    if (bregman && std::min(dims[0], dims[1]) < 2)
        return nb::none();
    Obj get = kw.attr("get");
    double weight = nb::cast<double>(get("weight", bregman ? 5. : .1));
    double eps = nb::cast<double>(get("eps", bregman ? .001 : .0002));
    int iters = nb::cast<int>(get("max_num_iter", bregman ? 100 : 200));
    if (weight < std::ldexp(1., -20) || weight > std::ldexp(1., 20) || eps < 0 || eps > std::ldexp(1., 20) ||
        iters < 1 || iters > 20000)
        return nb::none();
    auto n = np();
    auto version = nb::cast<std::string>(n.attr("__version__"));
    bool modern = version.starts_with("2.");
    if (!bregman && !modern && version != "1.24.4")
        return nb::none();
    return c.attr("restoration_extra_denoise_batch")(image, interp, jobs, stride, masked, compact, bregman,
                                                     weight, eps, iters,
                                                     bregman ? nb::cast<bool>(get("isotropic", true)) : modern,
                                                     bregman ? 0 : nb::cast<int>(n.attr("getbufsize")()));
}
Obj masked(Obj image, Obj fn, int stride, Obj masks, nb::dict kwargs, Obj interp, Py_ssize_t phase = -1) {
    auto n = np();
    int rank = int(shape(image).size()) - !kwargs.attr("get")("channel_axis").is_none();
    size_t count = phase_count(rank, stride);
    bool generated = masks.is_none() || phase >= 0;
    bool packed = rank == 2 && shape(image).size() == 2 && stride <= 64 && dense_real(image) && generated;
    if (packed) {
        Obj jobs = phase < 0 ? nb::tuple() : nb::make_tuple(nb::make_tuple(phase / stride, phase % stride));
        auto batch = denoise_batch(image, fn, kwargs, interp, jobs, stride, true, false);
        if (!batch.is_none())
            return batch;
    }
    if (interp.is_none())
        interp = core().attr("restoration_extra_interpolate")(n.attr("ascontiguousarray")(image), rank);
    auto out = n.attr("zeros_like")(image);
    auto apply = [&](nb::handle mask) {
        auto input = image.attr("copy")();
        input[mask] = interp[mask];
        auto result = fn(input, **kwargs);
        out[mask] = result[mask];
    };
    if (packed) {
        size_t first = phase < 0 ? 0 : phase, last = phase < 0 ? count : first + 1;
        for (size_t i = first; i < last; ++i) {
            auto job = nb::make_tuple(i / stride, i % stride);
            auto input = core().attr("restoration_extra_phase_input")(image, interp, job, stride);
            auto result = fn(input, **kwargs);
            if (dense_real(result) && shape(result) == shape(out) &&
                result.attr("dtype").equal(out.attr("dtype")))
                core().attr("restoration_extra_phase_store")(result, out, job, stride, false);
            else {
                auto index = phase_mask(i, rank, stride);
                out[index] = result[index];
            }
        }
    } else if (masks.is_none())
        for (size_t i = 0; i < count; ++i)
            apply(phase_mask(i, rank, stride));
    else
        for (auto mask : masks)
            apply(mask);
    return out;
}
Obj denoise_invariant(Obj image, Obj function, int stride, Obj masks, Obj kwargs) {
    return masked(working_image(image), function, stride, masks,
                  kwargs.is_none() ? nb::dict() : nb::cast<nb::dict>(kwargs), nb::none());
}
Obj calibrate_denoiser(Obj image, Obj fn, nb::dict params, int stride, bool approximate, bool extra) {
    auto n = np(), builtins = nb::module_::import_("builtins");
    image = working_image(image);
    nb::list settings, losses;
    nb::dict interpolated;
    Obj product = nb::module_::import_("itertools").attr("product");
    for (auto parameter_values : product(*nb::tuple(params.attr("values")()))) {
        auto kw = nb::cast<nb::dict>(builtins.attr("dict")(builtins.attr("zip")(params, parameter_values)));
        settings.append(kw);
        int rank = int(shape(image).size()) - !kw.attr("get")("channel_axis").is_none();
        auto count = phase_count(rank, stride);
        Obj index = nb::ellipsis(), masks = nb::none();
        if (approximate) {
            index = phase_mask(count / 2, rank, stride);
            masks = nb::make_tuple(index);
        }
        auto key = nb::int_(rank);
        if (!interpolated.contains(key))
            interpolated[key] =
                core().attr("restoration_extra_interpolate")(n.attr("ascontiguousarray")(image), rank);
        auto result =
            masked(image, fn, stride, masks, kw, interpolated[key], approximate ? Py_ssize_t(count / 2) : -1);
        Obj values = result[index], squared = nb::none();
        if (rank == 2 && shape(image).size() == 2 && dense_real(image) && dense_real(values) &&
            image.attr("dtype").equal(values.attr("dtype"))) {
            size_t phase = approximate ? count / 2 : 0;
            squared = core().attr("restoration_extra_squared_error")(
                image, values, nb::make_tuple(phase / stride, phase % stride), approximate ? stride : 1,
                nb::cast<std::string>(n.attr("__version__")).starts_with("2."));
        }
        if (PyFloat_CheckExact(squared.ptr()))
            losses.append(n.attr("float64")(squared));
        else {
            if (squared.is_none())
                squared = n.attr("square")(image[index] - values);
            losses.append(n.attr("mean")(squared, "dtype"_a = "d"));
        }
    }
    auto result =
        nb::module_::import_("functools")
            .attr("partial")(core().attr("restoration").attr("denoise_invariant"), "denoise_function"_a = fn,
                             "stride"_a = stride,
                             "denoiser_kwargs"_a = settings[nb::cast<size_t>(n.attr("argmin")(losses))]);
    return extra ? Obj(nb::make_tuple(result, nb::make_tuple(settings, losses))) : result;
}
Shape shifts(Obj value, int rank, bool channels, int pad) {
    Shape out = nb::cast<bool>(np().attr("isscalar")(value))
                    ? Shape(rank - channels, nb::cast<Py_ssize_t>(value))
                    : nb::cast<Shape>(value);
    if (channels && std::ssize(out) == rank - 1)
        out.push_back(pad);
    if (std::ssize(out) != rank)
        throw nb::value_error("shift arguments should have length ndim");
    return out;
}
Obj cycle_spin(Obj image, Obj fn, Obj limits, Obj steps, Obj old, Obj options, Obj workers, Obj axis) {
    if (!old.is(nb::ellipsis())) {
        warn(PyExc_FutureWarning,
             "Parameter `num_workers` is deprecated since version 0.26 and will be removed in 0.28 (or later). "
             "To avoid this warning, please use the parameter `workers` instead. For more details, see the "
             "documentation of `cycle_spin`.");
        if (!workers.is(nb::ellipsis()))
            throw nb::value_error("Both deprecated parameter `num_workers` and new parameter `workers` are "
                                  "used. Use only the latter to avoid conflicting values.");
        workers = old;
    }
    if (!workers.is_none() && !workers.is(nb::ellipsis()) && nb::cast<int>(workers) < 1)
        unsupported("cycle_spin workers");
    auto n = np();
    auto dims = shape(image);
    int rank = int(dims.size());
    bool channels = !axis.is_none();
    if (channels)
        image = n.attr("moveaxis")(image, axis, -1);
    auto max = shifts(limits, rank, channels, 0), step = shifts(steps, rank, channels, 1);
    if (channels && max.back())
        throw nb::value_error("Multichannel cycle spinning should not have shifts along the last axis.");
    nb::list ranges;
    Shape axes;
    for (int d = 0; d < rank; ++d) {
        if (step[d] < 1)
            throw nb::value_error("shift_steps must all be >= 1");
        ranges.append(
            nb::module_::import_("builtins").attr("range")(0, nb::int_(max[d]) + nb::int_(1), step[d]));
        axes.push_back(d);
    }
    auto kwargs = options.is_none() ? nb::dict() : nb::cast<nb::dict>(options);
    auto product = nb::module_::import_("itertools").attr("product")(*nb::tuple(ranges));
    Obj tv = core().attr("restoration").attr("denoise_tv_chambolle");
    Obj bg = core().attr("restoration").attr("denoise_tv_bregman");
    if (rank == 2 && (fn.is(tv) || fn.is(bg)) && dims[0] > 0 && dims[1] > 0 && nb::len(Obj(ranges[0])) &&
        nb::len(Obj(ranges[1])) && nb::len(Obj(ranges[0])) <= 4096 / nb::len(Obj(ranges[1]))) {
        nb::list jobs;
        for (auto shift : product)
            jobs.append(nb::make_tuple(nb::cast<Py_ssize_t>(shift[0]) % dims[0],
                                       nb::cast<Py_ssize_t>(shift[1]) % dims[1]));
        auto batch = denoise_batch(working_image(image), fn, kwargs, nb::none(), jobs, 1, false, false);
        if (!batch.is_none()) {
            batch /= nb::int_(nb::len(jobs));
            return batch;
        }
        product = nb::module_::import_("itertools").attr("product")(*nb::tuple(ranges));
    }
    Obj mean = nb::none();
    size_t count = 0;
    for (auto shift : product) {
        Shape offsets = nb::cast<Shape>(shift), current_shape = shape(image);
        bool reduced = dense_real(image) && current_shape.size() == offsets.size();
        if (reduced)
            for (size_t d = 0; d < offsets.size(); ++d)
                offsets[d] %= current_shape[d];
        Obj roll = core().attr("restoration_extra_roll");
        Obj shifted = reduced ? roll(image, offsets) : n.attr("roll")(image, shift, axes);
        auto result = fn(shifted, **kwargs);
        bool compatible = dense_real(result) && shape(result) == current_shape &&
                          (mean.is_none() ||
                           (dense_real(mean) && b::as_array(mean).owndata() && shape(mean) == current_shape &&
                            mean.attr("dtype").equal(result.attr("dtype"))));
        if (reduced && compatible)
            mean = roll(result, offsets, mean, true);
        else {
            auto aligned = n.attr("roll")(result, -n.attr("array")(shift), axes);
            if (count)
                mean += aligned;
            else
                mean = aligned;
        }
        ++count;
    }
    if (!count)
        throw nb::index_error("list index out of range");
    mean /= nb::int_(count);
    return channels && nb::cast<int>(axis) != -1 ? n.attr("moveaxis")(mean, -1, axis) : mean;
}
} // namespace
void bind_api_restoration_extra(nb::module_& sub) {
    auto deprecated = nb::ellipsis();
    sub.def("calibrate_denoiser", &calibrate_denoiser, "image"_a, "denoise_function"_a, "denoise_parameters"_a,
            nb::kw_only(), "stride"_a = 4, "approximate_loss"_a = true, "extra_output"_a = false);
    sub.def("cycle_spin", &cycle_spin, "x"_a, "func"_a, "max_shifts"_a, "shift_steps"_a = 1,
            "num_workers"_a.none().sig("<DEPRECATED>") = deprecated, "func_kw"_a = nb::none(), nb::kw_only(),
            "workers"_a.none().sig("None") = deprecated, "channel_axis"_a = nb::none());
    sub.def("denoise_invariant", &denoise_invariant, "image"_a, "denoise_function"_a, nb::kw_only(),
            "stride"_a = 4, "masks"_a = nb::none(), "denoiser_kwargs"_a = nb::none());
    sub.def("unsupervised_wiener", &unsupervised_wiener, "image"_a, "psf"_a, "reg"_a = nb::none(),
            "user_params"_a = nb::none(), "is_real"_a = true, "clip"_a = true, nb::kw_only(),
            "rng"_a = nb::none());
    sub.def("wiener", &wiener, "image"_a, "psf"_a, "balance"_a, "reg"_a = nb::none(), "is_real"_a = true,
            "clip"_a = true);
}
