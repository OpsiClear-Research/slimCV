#include "bind_api_common.hpp"
#include "slimcv/geometric_models.hpp"
#include <nanobind/stl/string.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace nb = nanobind;
namespace b = slimcv::bindings;
using namespace nb::literals;
using nb::object;

namespace {
nb::module_ np() {
    return nb::module_::import_("numpy");
}
nb::module_ core() {
    return nb::module_::import_("slimcv._core");
}
void deprecate(const char *msg) {
    if (PyErr_WarnEx(PyExc_FutureWarning, msg, 1) < 0)
        throw nb::python_error();
}
object checked_array(object value) {
    auto a = b::as_array(value);
    b::check_array_storage_with_buffers(a);
    return np().attr("asarray")(a);
}
struct FailedEstimation {
    std::string reason;
};

struct Line {
    object origin = nb::none(), direction = nb::none();
    Line() = default;
    Line(object o, object d)
        : origin(np().attr("array")(checked_array(o))), direction(np().attr("array")(checked_array(d))) {
        if (nb::len(origin) != nb::len(direction))
            throw nb::value_error("Direction vector should be same length as origin point.");
    }
    bool fit(object value) {
        auto a = b::as_array(checked_array(value));
        if (a.ndim() != 2 || a.shape(1) < 2)
            throw nb::value_error("Input data must be at least 2D.");
        if (a.shape(0) < 2)
            return false;
        if (a.shape(0) == 2) {
            auto fit = core().attr("line_model_nd_two_point")(a);
            if (!fit.is_none()) {
                origin = fit[0];
                direction = fit[1];
                return true;
            }
        }
        origin = a.attr("mean")("axis"_a = 0);
        auto centered = a - origin;
        if (a.shape(0) == 2) {
            direction = centered[1] - centered[0];
            auto norm = np().attr("linalg").attr("norm")(direction);
            if (!norm.equal(nb::int_(0)))
                direction = direction / norm;
        } else {
            auto svd = np().attr("linalg").attr("svd")(centered, "full_matrices"_a = false);
            direction = svd[2][0];
        }
        return true;
    }
    Line parameters(object params) const {
        if (!params.is_none()) {
            deprecate("The params argument is deprecated. Set origin and direction on the model.");
            if (nb::len(params) != 2)
                throw nb::value_error("Input `params` should be length 2");
            return Line(params[0], params[1]);
        }
        if (origin.is_none())
            throw nb::value_error("Specify params or initialize the line model before prediction.");
        return *this;
    }
    object predict(object x, int axis, object params) const {
        auto m = parameters(params);
        if (m.direction[axis].equal(nb::int_(0)))
            throw nb::value_error(("Line parallel to axis " + std::to_string(axis)).c_str());
        auto length = (checked_array(x) - m.origin[axis]) / m.direction[axis];
        return m.origin + np().attr("expand_dims")(length, -1) * m.direction;
    }
    object residuals(object data, object params) const {
        auto a = b::as_array(checked_array(data));
        if (a.ndim() != 2 || a.shape(1) < 2)
            throw nb::value_error("Input data must be at least 2D.");
        auto m = parameters(params);
        if (Py_ssize_t(nb::len(m.origin)) != a.shape(1))
            throw nb::value_error("origin and data have different dimensions");
        auto centered = a - m.origin;
        auto distance = np().attr("matmul")(centered, m.direction);
        return np().attr("linalg").attr("norm")(
            centered - np().attr("expand_dims")(distance, -1) * m.direction, "axis"_a = 1);
    }
};
std::array<double, 2> pair(object v) {
    auto a = b::as_c_array<double>(v);
    if (a.ndim() != 1 || a.size() != 2)
        throw nb::value_error("expected a pair of coordinates");
    return {a.data()[0], a.data()[1]};
}
object as_pair(std::array<double, 2> p) {
    return np().attr("array")(nb::make_tuple(p[0], p[1]));
}

struct Circle {
    object center = nb::none(), radius = nb::none();
    Circle() = default;
    Circle(object c, object r) : center(np().attr("array")(checked_array(c))), radius(r) {
        if (nb::len(center) != 2)
            throw nb::value_error("Center coordinates should be length 2");
    }
    bool fit(object data) {
        auto a = b::as_c_array<double>(data);
        if (a.ndim() != 2 || a.shape(1) != 2)
            throw nb::value_error("Input data must have shape (N, 2).");
        slimcv::CircleParameters model;
        if (!slimcv::fit_circle(a.data(), a.shape(0), model))
            return false;
        center = as_pair(model.center);
        radius = nb::float_(model.radius);
        return true;
    }
    slimcv::CircleParameters parameters(object p) const {
        if (!p.is_none()) {
            deprecate("The params argument is deprecated. Set center and radius on the model.");
            if (nb::len(p) != 3)
                throw nb::value_error("Input `params` should be length 3");
            return {{nb::cast<double>(p[0]), nb::cast<double>(p[1])}, nb::cast<double>(p[2])};
        }
        if (center.is_none())
            throw nb::value_error("Specify params or initialize the circle model before prediction.");
        return {pair(center), nb::cast<double>(radius)};
    }
    object residuals(object data) const {
        auto a = b::as_c_array<double>(data);
        if (a.ndim() != 2 || a.shape(1) != 2)
            throw nb::value_error("Input data must have shape (N, 2).");
        auto out = b::alloc_c_array<double>({a.shape(0)});
        slimcv::circle_residuals(a.data(), a.shape(0), parameters(nb::none()), out.mutable_data());
        return out;
    }
};
struct Ellipse {
    object center = nb::none(), axis_lengths = nb::none(), theta = nb::none();
    Ellipse() = default;
    Ellipse(object c, object axes, object angle)
        : center(np().attr("array")(checked_array(c))), axis_lengths(np().attr("array")(checked_array(axes))),
          theta(angle) {
        if (nb::len(center) != 2)
            throw nb::value_error("Center coordinates should be length 2");
        if (nb::len(axis_lengths) != 2)
            throw nb::value_error("Axis lengths should be length 2");
    }
    bool fit(object data) {
        auto a = b::as_c_array<double>(data);
        if (a.ndim() != 2 || a.shape(1) != 2)
            throw nb::value_error("Input data must have shape (N, 2).");
        slimcv::EllipseParameters model;
        if (!slimcv::fit_ellipse(a.data(), a.shape(0), model)) {
            // Equal axes have no distinguished orientation. Verify the circle
            // against every observation before accepting this singular conic.
            slimcv::CircleParameters circle;
            if (a.shape(0) < 5 || !slimcv::fit_circle(a.data(), a.shape(0), circle))
                return false;
            const double scale =
                std::max({std::abs(circle.center[0]), std::abs(circle.center[1]), circle.radius});
            const double tolerance = 64 * std::numeric_limits<double>::epsilon() * scale;
            for (Py_ssize_t i = 0; i < a.shape(0); ++i) {
                const double r =
                    std::hypot(a.data()[2 * i] - circle.center[0], a.data()[2 * i + 1] - circle.center[1]);
                if (std::abs(r - circle.radius) > tolerance)
                    return false;
            }
            model = {circle.center, {circle.radius, circle.radius}, 0};
        }
        center = as_pair(model.center);
        axis_lengths = as_pair(model.axis_lengths);
        theta = nb::float_(model.theta);
        return true;
    }
    slimcv::EllipseParameters parameters(object p) const {
        if (!p.is_none()) {
            deprecate("The params argument is deprecated. Set center, axis_lengths and theta on the model.");
            if (nb::len(p) != 5)
                throw nb::value_error("Input `params` should be length 5");
            return {{nb::cast<double>(p[0]), nb::cast<double>(p[1])},
                    {nb::cast<double>(p[2]), nb::cast<double>(p[3])},
                    nb::cast<double>(p[4])};
        }
        if (center.is_none())
            throw nb::value_error("Specify params or initialize the ellipse model before prediction.");
        return {pair(center), pair(axis_lengths), nb::cast<double>(theta)};
    }
    object residuals(object data) const {
        auto a = b::as_c_array<double>(data);
        if (a.ndim() != 2 || a.shape(1) != 2)
            throw nb::value_error("Input data must have shape (N, 2).");
        auto out = b::alloc_c_array<double>({a.shape(0)});
        if (!slimcv::ellipse_residuals(a.data(), a.shape(0), parameters(nb::none()), out.mutable_data()))
            throw nb::value_error("unable to compute ellipse residuals");
        return out;
    }
};

template <class Model> object predict_xy(const Model &model, object angles, object params) {
    auto values = b::as_c_array<double>(angles);
    auto cosines = b::as_c_array<double>(np().attr("cos")(values));
    auto sines = b::as_c_array<double>(np().attr("sin")(values));
    std::vector<Py_ssize_t> shape(values.shape(), values.shape() + values.ndim());
    shape.push_back(2);
    auto out = b::alloc_c_array<double>(shape);
    auto parameters = model.parameters(params);
    if constexpr (std::is_same_v<Model, Circle>)
        slimcv::predict_circle(cosines.data(), sines.data(), values.size(), parameters, out.mutable_data());
    else
        slimcv::predict_ellipse(cosines.data(), sines.data(), values.size(), parameters, out.mutable_data());
    return out;
}
template <class Model> void lifecycle(nb::class_<Model> &cls) {
    cls.def("__init__",
            [](Model *self) {
                deprecate("Constructing an empty model is deprecated. Use from_estimate or supply model "
                          "parameters.");
                new (self) Model();
            })
        .def_static(
            "from_estimate",
            [](object data) -> object {
                Model model;
                if (model.fit(data))
                    return nb::cast(std::move(model));
                return nb::cast(FailedEstimation{"The supplied points do not determine a model."});
            },
            "data"_a)
        .def(
            "estimate",
            [](Model &model, object data) {
                deprecate("estimate is deprecated. Use from_estimate.");
                return model.fit(data);
            },
            "data"_a);
}

object ransac(object data, object cls, Py_ssize_t minimum, object threshold, object valid_data,
              object valid_model, double trials, double stop_count, object stop_sum, double probability,
              object rng, object initial) {
    if (!PyList_Check(data.ptr()) && !PyTuple_Check(data.ptr()))
        data = nb::make_tuple(data);
    if (!nb::len(data))
        throw nb::value_error("at least one input array is required");
    auto samples = Py_ssize_t(nb::len(object(data[0])));
    if (minimum <= 0 || minimum > samples)
        throw nb::value_error(
            ("`min_samples` must be in range (0, " + std::to_string(samples) + "]").c_str());
    if (threshold < nb::int_(0))
        throw nb::value_error("`residual_threshold` must be greater than zero");
    if (trials < 0)
        throw nb::value_error("`max_trials` must be greater than zero");
    if (!(probability >= 0 && probability <= 1))
        throw nb::value_error("`stop_probability` must be in range [0, 1]");
    if (!initial.is_none() && Py_ssize_t(nb::len(initial)) != samples)
        throw nb::value_error("initial_inliers must have the same length as the data");
    auto generator = np().attr("random").attr("default_rng")(rng);
    if (initial.is_none())
        initial = generator.attr("choice")(samples, minimum, "replace"_a = false);
    if (!nb::hasattr(cls, "residuals"))
        throw nb::type_error("model_class must implement residuals");
    if (!nb::hasattr(cls, "from_estimate")) {
        if (!nb::hasattr(cls, "estimate"))
            throw nb::type_error("model_class must implement from_estimate or estimate");
        deprecate("The estimate method is deprecated. Implement from_estimate on the model class.");
        auto fit = nb::cpp_function([cls](nb::args args) -> object {
            auto model = cls();
            return nb::cast<bool>(model.attr("estimate")(*args)) ? model : object(nb::none());
        });
        cls = nb::module_::import_("types").attr("SimpleNamespace")("from_estimate"_a = fit);
    }
    return core().attr("measure_ransac_loop")(
        data, cls, generator, initial, samples, minimum, threshold, trials, stop_count, stop_sum, probability,
        valid_data, valid_model, nb::module_::import_("warnings").attr("warn"), nb::none());
}
} // namespace

void bind_measure_models(nb::module_ &sub) {
    auto typing = nb::module_::import_("typing");
    auto populate = nb::cpp_function([name = object(sub.attr("__name__"))](nb::dict ns) {
        ns["__module__"] = name;
        ns["from_estimate"] = nb::cpp_function([](nb::args) {});
        ns["residuals"] = nb::cpp_function([](nb::args) {});
    });
    sub.attr("RansacModelProtocol") = typing.attr("runtime_checkable")(nb::module_::import_("types").attr(
        "new_class")("RansacModelProtocol", nb::make_tuple(typing.attr("Protocol")), nb::dict(), populate));
    nb::class_<FailedEstimation>(sub, "FailedEstimation")
        .def_ro("reason", &FailedEstimation::reason)
        .def("__bool__", [](const FailedEstimation &) { return false; });
    auto line = nb::class_<Line>(sub, "LineModelND");
    lifecycle(line);
    line.def(nb::init<object, object>(), "origin"_a, "direction"_a)
        .def_rw("origin", &Line::origin)
        .def_rw("direction", &Line::direction)
        .def_prop_ro("params",
                     [](const Line &m) {
                         deprecate("params is deprecated");
                         return nb::make_tuple(m.origin, m.direction);
                     })
        .def("residuals", &Line::residuals, "data"_a, "params"_a = nb::none())
        .def("predict", &Line::predict, "x"_a, "axis"_a = 0, "params"_a = nb::none())
        .def(
            "predict_x",
            [](const Line &m, object y, object p) {
                return object(m.predict(y, 1, p)[nb::make_tuple(nb::ellipsis(), 0)]);
            },
            "y"_a, "params"_a = nb::none())
        .def(
            "predict_y",
            [](const Line &m, object x, object p) {
                return object(m.predict(x, 0, p)[nb::make_tuple(nb::ellipsis(), 1)]);
            },
            "x"_a, "params"_a = nb::none());
    auto circle = nb::class_<Circle>(sub, "CircleModel");
    lifecycle(circle);
    circle.def(nb::init<object, object>(), "center"_a, "radius"_a)
        .def_rw("center", &Circle::center)
        .def_rw("radius", &Circle::radius)
        .def_prop_ro("params",
                     [](const Circle &m) {
                         deprecate("params is deprecated");
                         return np().attr("append")(m.center, m.radius);
                     })
        .def("residuals", &Circle::residuals, "data"_a)
        .def("predict_xy", &predict_xy<Circle>, "t"_a, "params"_a = nb::none());
    auto ellipse = nb::class_<Ellipse>(sub, "EllipseModel");
    lifecycle(ellipse);
    ellipse.def(nb::init<object, object, object>(), "center"_a, "axis_lengths"_a, "theta"_a)
        .def_rw("center", &Ellipse::center)
        .def_rw("axis_lengths", &Ellipse::axis_lengths)
        .def_rw("theta", &Ellipse::theta)
        .def_prop_ro("params",
                     [](const Ellipse &m) {
                         deprecate("params is deprecated");
                         return np().attr("concatenate")(
                             nb::make_tuple(m.center, m.axis_lengths, np().attr("atleast_1d")(m.theta)));
                     })
        .def("residuals", &Ellipse::residuals, "data"_a)
        .def("predict_xy", &predict_xy<Ellipse>, "t"_a, "params"_a = nb::none());
    sub.def("ransac", &ransac, "data"_a, "model_class"_a, "min_samples"_a, "residual_threshold"_a,
            "is_data_valid"_a = nb::none(), "is_model_valid"_a = nb::none(), "max_trials"_a = 100,
            "stop_sample_num"_a = std::numeric_limits<double>::infinity(), "stop_residuals_sum"_a = 0,
            "stop_probability"_a = 1, "rng"_a = nb::none(), "initial_inliers"_a = nb::none());
}
