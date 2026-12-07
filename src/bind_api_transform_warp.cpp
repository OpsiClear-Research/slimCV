#include "bind_api_transform.hpp"
#include <nanobind/stl/array.h>

namespace transform_api {
namespace {
using Params = std::array<double, 9>;
constexpr double pi = std::numbers::pi;
Params matrix(Obj obj) {
    if (nb::hasattr(obj, "params"))
        obj = obj.attr("params");
    auto a = real_points(obj);
    if (a.ndim() != 2 || a.shape(0) != 3 || a.shape(1) != 3)
        throw nb::value_error("expected a 3 by 3 homogeneous matrix");
    Params h;
    std::copy_n(a.data(), 9, h.begin());
    return h;
}
Shape dimensions(array a, Obj shape) {
    if (a.ndim() != 2 && a.ndim() != 3)
        throw nb::value_error("expected a 2D image with optional channels");
    Shape result;
    if (shape.is_none())
        result = shape_of(a);
    else
        for (auto item : shape) {
            auto value = number(item);
            if (std::abs(value - std::nearbyint(value)) > 1e-3)
                throw nb::value_error("output_shape must contain integers");
            result.push_back(extent(std::nearbyint(value)));
        }
    if ((result.size() != 2 && !(a.ndim() == 3 && result.size() == 3 && result[2] == a.shape(2))) ||
        result[0] <= 0 || result[1] <= 0)
        throw nb::value_error("invalid warp output shape");
    result.resize(2);
    return result;
}
std::array<double, 2> center_of(Obj center, double x, double y) {
    if (center.is_none())
        return {x, y};
    auto a = real_points(center);
    if (a.ndim() != 1 || a.size() != 2)
        throw nb::value_error("center must have two coordinates");
    return {a.data()[0], a.data()[1]};
}

Obj sample(array a, Shape shape, int mapping, const Params& params, Obj order, const std::string& mode,
           Obj cval, bool clip, bool preserve) {
    int degree = order.is_none() ? (a.dtype().kind() == 'b' ? 0 : 1) : int(index(order));
    Obj mapped = nb::none();
    if (mapping == 0 && degree == 0 &&
        !(params[6] == 0 && params[7] == 0 && params[8] == 1 &&
          std::all_of(params.begin(), params.begin() + 6, [](double x) { return x == std::trunc(x); }))) {
        // Homogeneous points are column-major in the nearest-neighbor path.
        // Preserve its rounding at exact half-index ties.
        auto rows = shape[0], cols = shape[1];
        if (cols > PY_SSIZE_T_MAX / rows)
            throw nb::value_error("warp output too large");
        auto grid = alloc_c_array<double>({3, rows * cols}), h = alloc_c_array<double>({3, 3});
        for (Py_ssize_t c = 0; c < cols; ++c)
            for (Py_ssize_t r = 0; r < rows; ++r) {
                auto i = c * rows + r;
                *grid.mutable_data(0, i) = double(c);
                *grid.mutable_data(1, i) = double(r);
                *grid.mutable_data(2, i) = 1.;
            }
        std::copy(params.begin(), params.end(), h.mutable_data());
        Obj lhs = grid.attr("T"), rhs = h.attr("T");
        auto product = PyNumber_MatrixMultiply(lhs.ptr(), rhs.ptr());
        if (!product)
            throw nb::python_error();
        mapped = nb::steal<Obj>(product);
    }
    bool round = clip && mode == "constant" && a.dtype().num() == NPY_FLOAT &&
                 (PyFloat_CheckExact(cval.ptr()) || PyLong_CheckExact(cval.ptr()) ||
                  PyBool_Check(cval.ptr()) || as_array(cval).dtype().num() == NPY_FLOAT);
    auto result = require(core().attr("warp_sample")(a, shape, mapping, params, degree, border(mode),
                                                     number(cval), clip, preserve, false, mapped, round),
                          "warp");
    if (degree == 2)
        warn("Bi-quadratic interpolation behavior has changed due to a bug in the implementation of "
             "scikit-image. The new version now serves as a wrapper around SciPy's interpolation "
             "functions, which itself is not verified to be a correct implementation. Until skimage's "
             "implementation is fixed, we recommend to use bi-linear or bi-cubic interpolation instead.");
    return result;
}
} // namespace

void bind_warps(nb::module_& t) {
    t.def(
        "warp",
        [](Obj image, Obj inv, Obj args, Obj shape, Obj order, std::string mode, Obj cval, bool clip,
           bool preserve) {
            if (!args.is_none() && nb::len(args))
                throw nb::value_error("map_args require a callable coordinate map");
            auto a = input(image);
            return sample(a, dimensions(a, shape), 0, matrix(inv), order, mode, cval, clip, preserve);
        },
        "image"_a, "inverse_map"_a, "map_args"_a = nb::none(), "output_shape"_a = nb::none(),
        "order"_a = nb::none(), "mode"_a = "constant", "cval"_a = 0., "clip"_a = true,
        "preserve_range"_a = false);
    t.def(
        "warp_coords",
        [](Obj mapping, Shape shape, Obj type) {
            auto dt = dtype::from_args(type);
            if (dt.num() != NPY_FLOAT && dt.num() != NPY_DOUBLE)
                throw nb::value_error("expected floating coordinate dtype");
            return require(core().attr("warp_coordinates")(shape, matrix(mapping), dt.num() == NPY_FLOAT),
                           "warp_coords");
        },
        "coord_map"_a, "shape"_a, "dtype"_a = dtype::of<double>().attr("type"));
    t.def(
        "swirl",
        [](Obj image, Obj center, double strength, double radius, double rotation, Obj shape, Obj order,
           std::string mode, Obj cval, bool clip, bool preserve) {
            auto a = input(image);
            auto out = dimensions(a, shape);
            auto xy = center_of(center, a.shape(1) * .5, a.shape(0) * .5);
            if (!(radius > 0))
                throw nb::value_error("radius must be positive");
            return sample(a, out, 1, {xy[0], xy[1], rotation, strength, radius / 5 * std::log(2.)}, order,
                          mode, cval, clip, preserve);
        },
        "image"_a, "center"_a = nb::none(), "strength"_a = 1, "radius"_a = 100, "rotation"_a = 0,
        "output_shape"_a = nb::none(), "order"_a = nb::none(), "mode"_a = "reflect", "cval"_a = 0,
        "clip"_a = true, "preserve_range"_a = false);
    t.def(
        "rotate",
        [](Obj image, double angle, bool resize, Obj center, Obj order, std::string mode, Obj cval,
           bool clip, bool preserve) {
            auto a = input(image);
            auto shape = dimensions(a, nb::none());
            auto [x, y] = center_of(center, (shape[1] - 1) * .5, (shape[0] - 1) * .5);
            double c = std::cos(angle * (pi / 180)), s = std::sin(angle * (pi / 180));
            Params h{c, -s, x + (-c * x + s * y), s, c, y + (-s * x - c * y), 0, 0, 1};
            if (resize) {
                auto original = alloc_c_array<double>({3, 3});
                std::copy(h.begin(), h.end(), original.mutable_data());
                auto inv = real_points(linalg().attr("inv")(original));
                double xmin = INFINITY, xmax = -INFINITY, ymin = INFINITY, ymax = -INFINITY;
                for (double u : {0., double(shape[1] - 1)})
                    for (double v : {0., double(shape[0] - 1)}) {
                        double px = *inv.data(0, 0) * u + *inv.data(0, 1) * v + *inv.data(0, 2);
                        double py = *inv.data(1, 0) * u + *inv.data(1, 1) * v + *inv.data(1, 2);
                        xmin = std::min(xmin, px);
                        xmax = std::max(xmax, px);
                        ymin = std::min(ymin, py);
                        ymax = std::max(ymax, py);
                    }
                shape = {extent(std::nearbyint(ymax - ymin + 1)), extent(std::nearbyint(xmax - xmin + 1))};
                h[2] += c * xmin - s * ymin;
                h[5] += s * xmin + c * ymin;
            }
            return sample(a, shape, 0, h, order, mode, cval, clip, preserve);
        },
        "image"_a, "angle"_a, "resize"_a = false, "center"_a = nb::none(), "order"_a = nb::none(),
        "mode"_a = "constant", "cval"_a = 0, "clip"_a = true, "preserve_range"_a = false);
    t.def(
        "warp_polar",
        [](Obj image, Obj center, Obj radius, Obj out, std::string scaling, Obj axis, nb::kwargs options) {
            auto a = input(image);
            int ch = -1;
            if (axis.is_none() && a.ndim() != 2)
                throw nb::value_error(("Input array must be 2-dimensional when `channel_axis=None`, got " +
                                       std::to_string(a.ndim()))
                                          .c_str());
            if (!axis.is_none()) {
                if (a.ndim() != 3)
                    throw nb::value_error(
                        ("Input array must be 3-dimensional when `channel_axis` is specified, got " +
                         std::to_string(a.ndim()))
                            .c_str());
                if (PyTuple_Check(axis.ptr()) && nb::len(axis) == 1)
                    axis = axis[0];
                ch = int(normalize_axis(index(axis), 3));
                if (ch != 2)
                    a = nb::cast<array>(move_axis(a, ch, 2).attr("copy")("C"));
            }
            auto [row, col] = center_of(center, (a.shape(0) - 1) * .5, (a.shape(1) - 1) * .5);
            double r = radius.is_none() ? std::hypot(a.shape(0) * .5, a.shape(1) * .5) : number(radius);
            if (!(r > 0) || (r == 1 && scaling == "log"))
                throw nb::value_error("invalid polar radius");
            auto shape = out.is_none() ? Shape{360, extent(std::ceil(r))} : dimensions(a, out);
            if (scaling != "linear" && scaling != "log")
                throw nb::value_error("Scaling value must be in {'linear', 'log'}");
            auto get = [&](const char* key, Obj d) {
                return options.contains(key) ? Obj(options[key]) : d;
            };
            for (auto [key, value] : options) {
                auto k = nb::cast<std::string>(key);
                if (k != "mode" && k != "order" && k != "cval" && k != "clip" && k != "preserve_range")
                    throw nb::type_error("unexpected warp option");
            }
            auto result =
                sample(a, shape, scaling == "linear" ? 2 : 3,
                       {col, row, shape[0] / (2 * pi), shape[1] / (scaling == "log" ? std::log(r) : r)},
                       get("order", nb::none()), nb::cast<std::string>(get("mode", nb::str("constant"))),
                       get("cval", nb::float_(0.)), nb::cast<bool>(get("clip", nb::bool_(true))),
                       nb::cast<bool>(get("preserve_range", nb::bool_(false))));
            return ch >= 0 && ch != 2 ? Obj(move_axis(as_array(result), 2, ch)) : result;
        },
        "image"_a, "center"_a = nb::none(), nb::kw_only(), "radius"_a = nb::none(),
        "output_shape"_a = nb::none(), "scaling"_a = "linear", "channel_axis"_a = nb::none(), "kwargs"_a);
}
} // namespace transform_api
