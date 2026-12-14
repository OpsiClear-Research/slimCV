// Public orchestration for the SlimCV native API. Algorithm conventions follow
// scikit-image (BSD-3-Clause), see third_party/scikit-image-LICENSE.txt.
#include "bind_api_common.hpp"
#include "bind_restoration_extra.hpp"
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
Shape shape(nb::handle value) {
    if (!b::is_exact_ndarray(value)) return nb::cast<Shape>(value.attr("shape"));
    const auto a = nb::borrow<b::array>(value);
    if (!a.ndim()) return {};
    return Shape(a.shape(), a.shape() + a.ndim());
}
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
    auto items = b::sized_tuple(rank);
    const auto step = nb::int_(stride);
    for (int d = rank; d--;) {
        b::tuple_set_item(items, d, nb::slice(nb::int_(phase % stride), nb::none(), step));
        phase /= stride;
    }
    return items;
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
bool dense_real(nb::handle value) {
    if (!b::is_exact_ndarray(value)) return false;
    const auto a = nb::borrow<b::array>(value);
    const auto dt = a.dtype();
    return (dt.num() == NPY_FLOAT || dt.num() == NPY_DOUBLE) && a.size() > 0 &&
           b::is_aligned_c(a) && b::is_native_byteorder(dt) && !b::has_metadata(dt);
}
Obj working_image(Obj image) {
    if (dense_real(image)) return image;
    if (b::as_array(image).dtype().kind() != 'f')
        image = core().attr("util").attr("img_as_float")(image);
    return image.attr("astype")(working_dtype(image), "copy"_a = false);
}

enum class TvKind { none, chambolle, bregman };
struct NativeDenoisers {
    Obj chambolle, bregman;
    TvKind classify(nb::handle fn) const {
        if (fn.is(chambolle)) return TvKind::chambolle;
        if (fn.is(bregman)) return TvKind::bregman;
        return TvKind::none;
    }
};

Obj denoise_batch(const Obj& image, TvKind kind, const nb::dict& kw, const Obj& interp,
                  std::vector<b::RestorationPhase> jobs, int stride, bool masked, bool compact,
                  b::RestorationBatchScratch* scratch = nullptr) {
    if (!PyDict_CheckExact(kw.ptr()) || !dense_real(image)) return nb::none();
    const auto source = nb::borrow<b::array>(image);
    const bool bregman = kind == TvKind::bregman;
    if (source.ndim() != 2 || (bregman && std::min(source.shape(0), source.shape(1)) < 2))
        return nb::none();
    double weight = bregman ? 5. : .1, eps = bregman ? .001 : .0002;
    int iters = bregman ? 100 : 200;
    bool isotropic = true;
    // Coercing user objects once instead of on every call changes callback
    // side effects and errors. Only fuse plain kwargs with built-in scalars.
    for (auto [key, value] : kw) {
        if (!PyUnicode_CheckExact(key.ptr())) return nb::none();
        const auto named = [&](const char* name) { return PyUnicode_CompareWithASCIIString(key.ptr(), name) == 0; };
        if (named("channel_axis")) {
            if (!value.is_none()) return nb::none();
        } else if (named("max_num_iter")) {
            if (!PyLong_CheckExact(value.ptr()) || !nb::try_cast(value, iters)) return nb::none();
        } else if (bregman && named("isotropic")) {
            if (!PyBool_Check(value.ptr())) return nb::none();
            isotropic = value.ptr() == Py_True;
        } else {
            const bool is_weight = named("weight");
            if ((!is_weight && !named("eps")) ||
                !(PyFloat_CheckExact(value.ptr()) || PyLong_CheckExact(value.ptr())) ||
                !nb::try_cast(value, is_weight ? weight : eps))
                return nb::none();
        }
    }
    if (!(weight >= std::ldexp(1., -20) && weight <= std::ldexp(1., 20) &&
          eps >= 0 && eps <= std::ldexp(1., 20)) || iters < 1 || iters > 20000)
        return nb::none();
    std::size_t buffer_elements = 0;
    bool profile = isotropic;
    if (!bregman) {
        const auto n = np();
        const auto version = nb::cast<std::string>(n.attr("__version__"));
        profile = version.starts_with("2.");
        if (!profile && version != "1.24.4") return nb::none();
        buffer_elements = nb::cast<std::size_t>(n.attr("getbufsize")());
    }
    return b::restoration_denoise_batch_impl(source, interp, std::move(jobs), std::size_t(stride),
        masked, compact, bregman, weight, eps, iters, profile, buffer_elements, scratch);
}

Obj call_denoiser(const Obj& fn, const Obj& input, const nb::dict& kwargs) {
    return PyDict_CheckExact(kwargs.ptr()) && PyDict_Size(kwargs.ptr()) == 0
        ? fn(input) : fn(input, **kwargs);
}

Obj masked(Obj image, Obj fn, TvKind kind, int stride, Obj masks, nb::dict kwargs, Obj interp,
           Py_ssize_t phase = -1, bool compact = false, b::RestorationBatchScratch* scratch = nullptr) {
    const auto dims = shape(image);
    const int rank = int(dims.size()) - !kwargs.attr("get")("channel_axis").is_none();
    const auto count = phase_count(rank, stride);
    const bool generated = masks.is_none() || phase >= 0;
    const bool packed = rank == 2 && dims.size() == 2 && stride <= 64 && dense_real(image) && generated;
    const bool compact_out = packed && compact && phase >= 0;
    if (packed && kind != TvKind::none) {
        std::vector<b::RestorationPhase> jobs;
        if (phase >= 0) jobs.push_back({std::size_t(phase / stride), std::size_t(phase % stride)});
        auto batch = denoise_batch(image, kind, kwargs, interp, std::move(jobs), stride, true, compact_out, scratch);
        if (!batch.is_none()) return batch;
    }
    auto n = np();
    if (interp.is_none())
        interp = core().attr("restoration_extra_interpolate")(n.attr("ascontiguousarray")(image), rank);
    if (packed) {
        const auto source = nb::borrow<b::array>(image);
        const auto interpolated = nb::cast<b::array>(interp);
        const auto first = phase < 0 ? 0 : size_t(phase), last = phase < 0 ? count : first + 1;
        // The complete generated grid writes every pixel exactly once. An
        // explicit calibration phase instead leaves all other pixels zero.
        b::array out;
        if (!compact_out)
            out = phase < 0 ? b::array(source.dtype(), dims) : nb::cast<b::array>(n.attr("zeros_like")(image));
        for (size_t i = first; i < last; ++i) {
            const b::RestorationPhase job{i / stride, i % stride};
            // Callbacks may mutate their input or keep it (or a view of it).
            // Always give each phase a fresh owning array.
            auto input = b::restoration_phase_input(source, interpolated, job, stride);
            auto result = call_denoiser(fn, input, kwargs);
            if (dense_real(result)) {
                const auto values = nb::borrow<b::array>(result);
                const auto& reference = compact_out ? source : out;
                if (b::shapes_equal(values, dims.data(), Py_ssize_t(dims.size())) &&
                    values.dtype().num() == reference.dtype().num()) {
                    if (compact_out) {
                        const auto py = Py_ssize_t(job[0]), px = Py_ssize_t(job[1]);
                        if (py >= dims[0] || px >= dims[1]) return result[phase_mask(i, rank, stride)];
                        out = b::array(values.dtype(), {1 + (dims[0] - 1 - py) / stride,
                                                       1 + (dims[1] - 1 - px) / stride});
                    }
                    b::restoration_phase_store(values, out, job, stride, compact_out);
                    continue;
                }
            }
            auto index = phase_mask(i, rank, stride);
            if (compact_out) return result[index];
            out[index] = result[index];
        }
        return out;
    }
    auto out = n.attr("zeros_like")(image);
    auto apply = [&](nb::handle mask) {
        auto input = image.attr("copy")();
        input[mask] = interp[mask];
        auto result = call_denoiser(fn, input, kwargs);
        out[mask] = result[mask];
    };
    if (masks.is_none())
        for (size_t i = 0; i < count; ++i)
            apply(phase_mask(i, rank, stride));
    else
        for (auto mask : masks)
            apply(mask);
    return out;
}
Obj calibrate_denoiser(Obj image, Obj fn, TvKind kind, nb::dict params, int stride, bool approximate, bool extra) {
    auto n = np(), builtins = nb::module_::import_("builtins");
    image = working_image(image);
    const auto dims = shape(image);
    const bool img_dense_2d = dims.size() == 2 && dense_real(image);
    const bool modern_numpy = nb::cast<std::string>(n.attr("__version__")).starts_with("2.");
    nb::list settings, losses;
    nb::dict interpolated;
    b::RestorationBatchScratch scratch;
    Obj product = nb::module_::import_("itertools").attr("product");
    for (auto parameter_values : product(*nb::tuple(params.attr("values")()))) {
        auto kw = nb::cast<nb::dict>(builtins.attr("dict")(builtins.attr("zip")(params, parameter_values)));
        settings.append(kw);
        int rank = int(dims.size()) - !kw.attr("get")("channel_axis").is_none();
        auto count = phase_count(rank, stride);
        Obj index = nb::ellipsis(), masks = nb::none();
        const size_t phase = approximate ? count / 2 : 0;
        if (approximate) {
            index = phase_mask(phase, rank, stride);
            masks = nb::make_tuple(index);
        }
        const bool fast_compact = approximate && rank == 2 && img_dense_2d && stride <= 64 &&
            Py_ssize_t(phase / stride) < dims[0] && Py_ssize_t(phase % stride) < dims[1];
        auto key = nb::make_tuple(nb::int_(rank), nb::bool_(fast_compact));
        if (!interpolated.contains(key)) {
            if (fast_compact)
                interpolated[key] = core().attr("restoration_extra_interpolate_phase")(
                    image, nb::make_tuple(phase / stride, phase % stride), stride);
            else
                interpolated[key] = core().attr("restoration_extra_interpolate")(
                    n.attr("ascontiguousarray")(image), rank);
        }
        auto result = masked(image, fn, kind, stride, masks, kw, interpolated[key],
                             approximate ? Py_ssize_t(phase) : -1, fast_compact, &scratch);
        Obj values = fast_compact ? result : result[index], squared = nb::none();
        if (rank == 2 && img_dense_2d && dense_real(values) &&
            image.attr("dtype").equal(values.attr("dtype"))) {
            squared = core().attr("restoration_extra_squared_error")(
                image, values, nb::make_tuple(phase / stride, phase % stride), approximate ? stride : 1,
                modern_numpy);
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
    Shape out = PyLong_CheckExact(value.ptr()) || nb::cast<bool>(np().attr("isscalar")(value))
                    ? Shape(rank - channels, nb::cast<Py_ssize_t>(value))
                    : nb::cast<Shape>(value);
    if (channels && std::ssize(out) == rank - 1)
        out.push_back(pad);
    if (std::ssize(out) != rank)
        throw nb::value_error("shift arguments should have length ndim");
    return out;
}
nb::tuple shift_tuple(const Shape& shift) {
    auto result = b::sized_tuple(Py_ssize_t(shift.size()));
    for (std::size_t d = 0; d < shift.size(); ++d)
        b::tuple_set_item(result, Py_ssize_t(d), nb::int_(shift[d]));
    return result;
}
bool advance_shift(Shape& shift, const Shape& limits, const Shape& steps) {
    for (auto d = shift.size(); d--;) {
        if (shift[d] <= limits[d] - steps[d]) {
            shift[d] += steps[d];
            return true;
        }
        shift[d] = 0;
    }
    return false;
}

bool matching_real(nb::handle value, const slimcv::RestorationShape& shape) {
    if (!dense_real(value)) return false;
    const auto a = nb::borrow<b::array>(value);
    return std::size_t(a.ndim()) == shape.size() && std::equal(shape.begin(), shape.end(), a.shape());
}

Obj cycle_spin(Obj image, Obj fn, TvKind kind, Obj limits, Obj steps, Obj old, Obj options, Obj workers, Obj axis) {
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
    for (const auto s : step)
        if (s < 1) throw nb::value_error("shift_steps must all be >= 1");
    auto kwargs = options.is_none() ? nb::dict() : nb::cast<nb::dict>(options);
    // Match the range length check made by itertools.product before calling
    // the user, even though the streaming iterator need not allocate tuples.
    for (int d = 0; d < rank; ++d) {
        if (max[d] == PY_SSIZE_T_MAX && step[d] == 1) {
            PyErr_SetString(PyExc_OverflowError, "Python int too large to convert to C ssize_t");
            throw nb::python_error();
        }
    }
    if (std::any_of(max.begin(), max.end(), [](auto m) { return m < 0; }))
        throw nb::index_error("list index out of range");

    if (kind != TvKind::none && rank == 2 && !channels && b::is_exact_ndarray(image) &&
        dims[0] > 0 && dims[1] > 0) {
        const auto rows = std::size_t(max[0] / step[0]) + 1;
        const auto cols = std::size_t(max[1] / step[1]) + 1;
        if (rows <= 4096 / cols) {
            std::vector<b::RestorationPhase> jobs;
            jobs.reserve(rows * cols);
            for (std::size_t row = 0; row < rows; ++row) {
                const auto y = row * std::size_t(step[0]) % std::size_t(dims[0]);
                for (std::size_t col = 0; col < cols; ++col)
                    jobs.push_back({y, col * std::size_t(step[1]) % std::size_t(dims[1])});
            }
            auto batch = denoise_batch(working_image(image), kind, kwargs, nb::none(), std::move(jobs),
                                       1, false, false);
            if (!batch.is_none()) {
                batch /= nb::int_(rows * cols);
                return batch;
            }
        }
    }

    Shape shift(rank, 0), axes(rank);
    for (int d = 0; d < rank; ++d) axes[d] = d;
    slimcv::RestorationShape current_shape(rank), offsets(rank);
    Obj mean = nb::none();
    size_t count = 0;
    do {
        // A callback may change the source between shifts. Snapshot its live
        // extents, not its data, and retain the unreduced shift for NumPy.
        const bool reduced = dense_real(image) && nb::borrow<b::array>(image).ndim() == rank;
        Obj index, shifted;
        if (reduced) {
            const auto source = nb::borrow<b::array>(image);
            if (!rank) throw nb::value_error("restoration requires an array with axes");
            for (int d = 0; d < rank; ++d) {
                current_shape[d] = std::size_t(source.shape(d));
                offsets[d] = std::size_t(shift[d]) % current_shape[d];
            }
            shifted = b::restoration_roll_array(source, current_shape, offsets, nb::none());
        } else {
            index = shift_tuple(shift);
            shifted = n.attr("roll")(image, index, axes);
        }
        auto result = call_denoiser(fn, shifted, kwargs);
        if (reduced && matching_real(result, current_shape) &&
            (mean.is_none() || (matching_real(mean, current_shape) && nb::borrow<b::array>(mean).owndata() &&
             nb::borrow<b::array>(mean).dtype().num() == nb::borrow<b::array>(result).dtype().num()))) {
            for (int d = 0; d < rank; ++d)
                if (offsets[d]) offsets[d] = current_shape[d] - offsets[d];
            mean = b::restoration_roll_array(nb::borrow<b::array>(result), current_shape, offsets, mean);
        } else {
            if (!index.is_valid()) index = shift_tuple(shift);
            auto aligned = n.attr("roll")(result, -n.attr("array")(index), axes);
            if (count) mean += aligned;
            else mean = aligned;
        }
        ++count;
    } while (advance_shift(shift, max, step));
    mean /= nb::int_(count);
    return channels && nb::cast<int>(axis) != -1 ? n.attr("moveaxis")(mean, -1, axis) : mean;
}
} // namespace
void bind_api_restoration_extra(nb::module_& sub) {
    auto deprecated = nb::ellipsis();
    // Compare with the registered objects, not replaceable module attributes.
    const NativeDenoisers tv{sub.attr("denoise_tv_chambolle"), sub.attr("denoise_tv_bregman")};
    sub.def("calibrate_denoiser", [tv](Obj image, Obj fn, nb::dict params, int stride, bool approximate, bool extra) {
        return calibrate_denoiser(image, fn, tv.classify(fn), params, stride, approximate, extra);
    }, "image"_a, "denoise_function"_a, "denoise_parameters"_a, nb::kw_only(),
       "stride"_a = 4, "approximate_loss"_a = true, "extra_output"_a = false);
    sub.def("cycle_spin", [tv](Obj image, Obj fn, Obj limits, Obj steps, Obj old, Obj options, Obj workers, Obj axis) {
        return cycle_spin(image, fn, tv.classify(fn), limits, steps, old, options, workers, axis);
    }, "x"_a, "func"_a, "max_shifts"_a, "shift_steps"_a = 1,
       "num_workers"_a.none().sig("<DEPRECATED>") = deprecated, "func_kw"_a = nb::none(), nb::kw_only(),
       "workers"_a.none().sig("None") = deprecated, "channel_axis"_a = nb::none());
    sub.def("denoise_invariant", [tv](Obj image, Obj fn, int stride, Obj masks, Obj kwargs) {
        return masked(working_image(image), fn, tv.classify(fn), stride, masks,
                      kwargs.is_none() ? nb::dict() : nb::cast<nb::dict>(kwargs), nb::none());
    }, "image"_a, "denoise_function"_a, nb::kw_only(),
       "stride"_a = 4, "masks"_a = nb::none(), "denoiser_kwargs"_a = nb::none());
    sub.def("unsupervised_wiener", &unsupervised_wiener, "image"_a, "psf"_a, "reg"_a = nb::none(),
            "user_params"_a = nb::none(), "is_real"_a = true, "clip"_a = true, nb::kw_only(),
            "rng"_a = nb::none());
    sub.def("wiener", &wiener, "image"_a, "psf"_a, "balance"_a, "reg"_a = nb::none(), "is_real"_a = true,
            "clip"_a = true);
}
