#include "slimcv/geometric_models.hpp"
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"

#include <algorithm>
#include <cfenv>
#include <cmath>
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>

namespace slimcv::detail {
bool ransac_finite_score(const double*, std::size_t, double, double*, bool*, std::size_t&);
}

namespace nb = nanobind;
namespace bindings = slimcv::bindings;
namespace {

bool real_buffer(const slimcv::bindings::array& input) {
    const auto dtype = input.dtype();
    if (!slimcv::bindings::is_exact_ndarray(input)
        || !bindings::is_c_contiguous(input)
        || reinterpret_cast<std::uintptr_t>(input.data()) % alignof(double)
        || (!dtype.is(slimcv::bindings::dtype::of<double>())
            && (dtype.kind() != 'f' || dtype.itemsize() != sizeof(double)
                || !bindings::is_native_byteorder(dtype) || bindings::has_metadata(dtype)))) {
        return false;
    }
    slimcv::bindings::check_array_storage(input);
    return true;
}

bool point_buffer(const slimcv::bindings::array& input) {
    return input.ndim() == 2 && input.shape(1) == 2 && real_buffer(input);
}

std::array<double, 2> pair_from_array(const slimcv::bindings::array& array) {
    if (array.ndim() != 1 || array.shape(0) != 2 || !real_buffer(array)) {
        throw nb::value_error("expected a contiguous float64 coordinate pair");
    }
    const auto* data = static_cast<const double*>(array.data());
    return {data[0], data[1]};
}

nb::object fit(const slimcv::bindings::array& data, bool ellipse) {
    if (!point_buffer(data)) return nb::none();
    const auto* points = static_cast<const double*>(data.data());
    const auto count = static_cast<std::size_t>(data.shape(0));
    if (ellipse) {
        slimcv::EllipseParameters model;
        bool success;
        {
            bindings::optional_gil_release release(count >= 4096);
            success = slimcv::fit_ellipse(points, count, model);
        }
        if (!success) return nb::none();
        return nb::make_tuple(model.center, model.axis_lengths, model.theta);
    }
    slimcv::CircleParameters model;
    bool success;
    {
        bindings::optional_gil_release release(count >= 4096);
        success = slimcv::fit_circle(points, count, model);
    }
    if (!success) return nb::none();
    return nb::make_tuple(model.center, model.radius);
}

nb::object residuals(const slimcv::bindings::array& data, const slimcv::bindings::array& center, double radius,
                     const nb::object& axis_lengths, double theta) {
    if (!point_buffer(data)) return nb::none();
    const auto origin = pair_from_array(center);
    const auto axes = axis_lengths.is_none() ? std::array<double, 2>{}
                                            : pair_from_array(slimcv::bindings::cast_array(axis_lengths));
    const Py_ssize_t shape[]{data.shape(0)};
    auto result = bindings::empty_c_array<double>(shape);
    // NumPy allocation can call GC and Python finalizers. Check again before
    // reading the buffer.
    if (!point_buffer(data) || data.shape(0) != result.shape(0)) return nb::none();
    const auto* points = static_cast<const double*>(data.data());
    const auto count = static_cast<std::size_t>(data.shape(0));
    auto* destination = result.mutable_data();
    const bool ellipse = !axis_lengths.is_none();
    bool success = true;
    {
        bindings::optional_gil_release release(count >= 4096);
        if (ellipse) success = slimcv::ellipse_residuals(points, count, {origin, axes, theta}, destination);
        else slimcv::circle_residuals(points, count, {origin, radius}, destination);
    }
    if (!success) return nb::none();
    return result;
}

nb::object predict(const slimcv::bindings::array& cosine, const slimcv::bindings::array& sine, const slimcv::bindings::array& center,
                   double radius, const nb::object& axis_lengths, double theta) {
    if (!real_buffer(cosine) || !real_buffer(sine) ||
        cosine.ndim() != sine.ndim() ||
        !std::equal(cosine.shape(), cosine.shape() + cosine.ndim(), sine.shape())) return nb::none();
    const auto origin = pair_from_array(center);
    const auto axes = axis_lengths.is_none() ? std::array<double, 2>{}
                                            : pair_from_array(slimcv::bindings::cast_array(axis_lengths));
    // NumPy 2 supports at most 64 input axes; the trailing output axis is extra.
    Py_ssize_t shape[bindings::numpy_max_rank + 1];
    const auto dimensions = cosine.ndim();
    std::copy_n(cosine.shape(), dimensions, shape);
    shape[dimensions] = 2;
    auto result = bindings::empty_c_array<double>(shape, static_cast<int>(dimensions + 1));
    if (!real_buffer(cosine) || !real_buffer(sine) ||
        cosine.ndim() != dimensions || sine.ndim() != dimensions ||
        !std::equal(shape, shape + dimensions, cosine.shape()) ||
        !std::equal(shape, shape + dimensions, sine.shape())) return nb::none();
    const auto* c = static_cast<const double*>(cosine.data());
    const auto* s = static_cast<const double*>(sine.data());
    const auto count = static_cast<std::size_t>(cosine.size());
    auto* destination = result.mutable_data();
    const bool ellipse = !axis_lengths.is_none();
    {
        bindings::optional_gil_release release(count >= 4096);
        if (ellipse) slimcv::predict_ellipse(c, s, count, {origin, axes, theta}, destination);
        else slimcv::predict_circle(c, s, count, {origin, radius}, destination);
    }
    return result;
}

bool truth(const nb::handle& value) {
    const int result = PyObject_IsTrue(value.ptr());
    if (result < 0) throw nb::python_error();
    return result != 0;
}

nb::tuple select(const nb::object& data, const nb::object& indices) {
    if (PyTuple_CheckExact(data.ptr())) {
        const auto arrays = nb::borrow<nb::tuple>(data);
        auto arguments = slimcv::bindings::sized_tuple(static_cast<Py_ssize_t>(arrays.size()));
        for (std::size_t i = 0; i < arrays.size(); ++i) {
            slimcv::bindings::tuple_set_item(arguments, static_cast<Py_ssize_t>(i), arrays[i][indices]);
        }
        return arguments;
    }
    // Keep the application's list live across callbacks, just as the public
    // reference loop does. Only a trial's selected arrays are snapshotted.
    nb::list arguments;
    for (const auto& array : data) arguments.append(array[indices]);
    return nb::tuple(arguments);
}

nb::tuple prepend(const nb::object& value, const nb::tuple& rest) {
    auto arguments = slimcv::bindings::sized_tuple(static_cast<Py_ssize_t>(rest.size()) + 1);
    slimcv::bindings::tuple_set_item(arguments, 0, value);
    for (std::size_t i = 0; i < rest.size(); ++i) {
        slimcv::bindings::tuple_set_item(arguments, static_cast<Py_ssize_t>(i) + 1, rest[i]);
    }
    return arguments;
}

bool finite_score(const nb::object& raw, double threshold, nb::object& residual,
                  nb::object& inliers, std::size_t& count) {
    if (!slimcv::bindings::is_exact_ndarray(raw)
        || Py_REFCNT(raw.ptr()) != 1) return false;
    const auto values = nb::borrow<slimcv::bindings::array>(raw);
    if (values.ndim() != 1 || values.shape(0) < 64 || !values.owndata()
        || !real_buffer(values)) return false;
    const Py_ssize_t shape[]{values.shape(0)};
    auto magnitudes = bindings::empty_c_array<double>(shape);
    auto mask = bindings::empty_c_array<bool>(shape);
    // The allocations may run finalizers. Recheck storage before reading it.
    if (values.ndim() != 1 || values.shape(0) != shape[0] || !values.owndata()
        || !real_buffer(values)) return false;
    if (!slimcv::detail::ransac_finite_score(
            static_cast<const double*>(values.data()), static_cast<std::size_t>(shape[0]),
            threshold, magnitudes.mutable_data(), mask.mutable_data(), count)) return false;
    // The skipped NumPy ufuncs clear these flags before the dot product.
    constexpr auto flags = FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW | FE_UNDERFLOW;
    if (std::fetestexcept(flags)) std::feclearexcept(flags);
    residual = std::move(magnitudes);
    inliers = std::move(mask);
    return true;
}

// Keep NumPy as the RNG and residual reduction provider. Python callbacks
// run in the reference order, including the draw before each validation.
nb::tuple ransac(const nb::object& data, const nb::object& model_class,
                 const nb::object& rng, nb::object indices, std::size_t samples,
                 std::size_t minimum, const nb::object& threshold, double trials,
                 double stop_samples, const nb::object& stop_residuals, double probability,
                 const nb::object& validate_data, const nb::object& validate_model,
                 const nb::object& warn, const nb::object& native_residuals,
                 const nb::module_& numpy, const nb::module_& builtins,
                 const nb::object& numpy_abs, const nb::object& numpy_count, bool fixed_compare) {
    const auto absolute = numpy.attr("abs");
    const auto count_nonzero = numpy.attr("count_nonzero");
    // NumPy 1.x can override ndarray rich comparisons via set_numeric_ops.
    const bool plain_score = !native_residuals.is_none() && fixed_compare
        && PyFloat_CheckExact(threshold.ptr());
    const double cutoff = plain_score ? PyFloat_AS_DOUBLE(threshold.ptr()) : 0;
    const bool fast_score = plain_score && std::isfinite(cutoff);
    const auto choice = rng.attr("choice");
    nb::object best = nb::none();
    auto best_count = std::size_t{0};
    auto best_error = nb::cast(std::numeric_limits<double>::infinity());
    for (std::size_t trial = 0; static_cast<double>(trial) < trials; ++trial) {
        const auto subset = select(data, indices);
        indices = choice(samples, minimum, nb::arg("replace") = false);
        if (!validate_data.is_none() && !truth(validate_data(*subset))) continue;
        const auto model = model_class.attr("from_estimate")(*subset);
        if (!truth(model)) continue;
        if (!validate_model.is_none() && !truth(validate_model(*prepend(model, subset)))) continue;

        nb::object residual, inliers;
        std::size_t count = 0;
        bool native = false;
        if (fast_score && reinterpret_cast<PyObject*>(Py_TYPE(model.ptr())) == model_class.ptr()) {
            const nb::object method = model.attr("residuals");
            const auto raw = method(*data);
            native = PyMethod_Check(method.ptr())
                && PyMethod_GET_FUNCTION(method.ptr()) == native_residuals.ptr()
                && absolute.ptr() == numpy_abs.ptr() && count_nonzero.ptr() == numpy_count.ptr()
                && finite_score(raw, cutoff, residual, inliers, count);
            if (!native) residual = absolute(raw);
        } else {
            residual = absolute(model.attr("residuals")(*data));
        }
        if (!native) {
            inliers = nb::steal<nb::object>(
                PyObject_RichCompare(residual.ptr(), threshold.ptr(), Py_LT));
            if (!inliers) throw nb::python_error();
        }
        const auto error = residual.attr("dot")(residual);
        if (!native) count = nb::cast<std::size_t>(count_nonzero(inliers));
        if (count > best_count || (count == best_count && error < best_error)) {
            best = inliers;
            best_count = count;
            best_error = error;
            trials = std::min(trials, slimcv::ransac_trial_limit(count, samples, minimum, probability));
            if (static_cast<double>(count) >= stop_samples || error <= stop_residuals) break;
        }
    }
    nb::object model = nb::none();
    if (!best.is_none() && truth(builtins.attr("any")(best))) {
        const auto subset = select(data, best);
        model = model_class.attr("from_estimate")(*subset);
        if (!validate_model.is_none() && !truth(validate_model(*prepend(model, subset)))) {
            warn("Estimated model is not valid. Try increasing max_trials.");
        }
    } else {
        warn("No inliers found. Model not fitted");
        best = nb::none();
    }
    return nb::make_tuple(nb::getattr(model, "model", model), best);
}

}  // namespace

void bind_geometric_models(nb::module_& module) {
    module.def("measure_geometric_fit", &fit, nb::arg("data").noconvert(), nb::arg("ellipse"));
    module.def("measure_geometric_residuals", &residuals, nb::arg("data"), nb::arg("center"),
               nb::arg("radius"), nb::arg("axis_lengths").none(), nb::arg("theta"));
    module.def("measure_geometric_predict", &predict, nb::arg("cosine"), nb::arg("sine"),
               nb::arg("center"), nb::arg("radius"), nb::arg("axis_lengths").none(), nb::arg("theta"));
    const auto numpy = nb::module_::import_("numpy");
    const auto builtins = nb::module_::import_("builtins");
    const nb::object numpy_abs = numpy.attr("abs");
    const nb::object numpy_count = numpy.attr("count_nonzero");
    const bool fixed_compare = !nb::hasattr(numpy, "set_numeric_ops");
    module.def("measure_ransac_loop", [numpy, builtins, numpy_abs, numpy_count, fixed_compare](
        const nb::object& data, const nb::object& model_class, const nb::object& rng,
        nb::object indices, std::size_t samples, std::size_t minimum, const nb::object& threshold,
        double trials, double stop_samples, const nb::object& stop_residuals, double probability,
        const nb::object& validate_data, const nb::object& validate_model, const nb::object& warn,
        const nb::object& native_residuals) {
        return ransac(data, model_class, rng, std::move(indices), samples, minimum, threshold,
                     trials, stop_samples, stop_residuals, probability, validate_data, validate_model,
                     warn, native_residuals, numpy, builtins, numpy_abs, numpy_count, fixed_compare);
    }, nb::arg("data"), nb::arg("model_class"), nb::arg("rng"), nb::arg("indices"),
       nb::arg("samples"), nb::arg("minimum"), nb::arg("threshold"), nb::arg("trials"),
       nb::arg("stop_samples"), nb::arg("stop_residuals"), nb::arg("probability"),
       nb::arg("validate_data").none(), nb::arg("validate_model").none(), nb::arg("warn"),
       nb::arg("native_residuals").none());
}
