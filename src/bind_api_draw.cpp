#include "bind_api_common.hpp"

#include "slimcv/bezier_curve.hpp"
#include "slimcv/circle_perimeter.hpp"
#include "slimcv/circle_perimeter_aa.hpp"
#include "slimcv/draw_ellipse_perimeter.hpp"
#include "slimcv/draw_ellipsoid.hpp"
#include "slimcv/draw_polygon.hpp"
#include "slimcv/draw_set_color.hpp"
#include "slimcv/ellipsoid_stats.hpp"
#include "slimcv/line_aa.hpp"
#include "slimcv/line_nd.hpp"
#include "slimcv/random_shapes.hpp"
#include "slimcv/polygon_perimeter.hpp"
#include "polygon.hpp"
#include <nanobind/stl/string.h>
#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstring>
#include <limits>
#include <numbers>
#if defined(__SSE2__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

namespace nb = nanobind;
namespace b = slimcv::bindings;
namespace d = slimcv::detail;
namespace {
using Int = std::intptr_t;
using Bounds = std::array<Int, 2>;
using namespace nb::literals;

Int index(nb::handle value) {
    const auto i = PyNumber_AsSsize_t(value.ptr(), PyExc_OverflowError);
    if (i == -1 && PyErr_Occurred()) throw nb::python_error();
    return i;
}

bool truth(nb::handle value) {
    const int result = PyObject_IsTrue(value.ptr());
    if (result < 0) throw nb::python_error();
    return result != 0;
}

Int coordinate(double x) {
    // Both subtraction of the bounds and addition of an inclusive endpoint
    // must remain representable after the floating-point geometry stages.
    if (!std::isfinite(x) || std::abs(x) > std::min(0x1p52, double(PY_SSIZE_T_MAX / 4)))
        throw nb::value_error("coordinate is outside the supported range");
    return static_cast<Int>(x);
}

b::array_t<double, b::array::c_style> real_vector(nb::handle value, bool allow_scalar = false) {
    auto a = b::as_c_array<double>(value);
    if (a.ndim() != 1 && !(allow_scalar && a.ndim() == 0))
        throw nb::value_error("expected a one-dimensional coordinate sequence");
    return a;
}

std::array<double, 2> real_pair(nb::handle value) {
    auto a = real_vector(value);
    if (a.size() != 2) throw nb::value_error("expected a coordinate pair");
    return {a.data()[0], a.data()[1]};
}

d::PerimeterShape clip_shape(nb::handle value) {
    if (value.is_none()) return std::nullopt;
    if (nb::len(value) < 2) throw nb::value_error("shape requires at least two dimensions");
    // ceil preserves the integer pixel < real bound comparison for float shapes.
    auto bound = [](nb::handle item) {
        const double x = PyFloat_AsDouble(item.ptr());
        if (PyErr_Occurred()) throw nb::python_error();
        return coordinate(std::ceil(x));
    };
    return Bounds{bound(value[0]), bound(value[1])};
}

struct Coordinates {
    b::array_t<Int> rows, cols;
    explicit Coordinates(Py_ssize_t count)
        : rows(b::alloc_c_array<Int>({count}, true)), cols(b::alloc_c_array<Int>({count}, true)) {}
    d::DrawCoordinatePair output() { return {rows.mutable_data(), cols.mutable_data(), 1, 1}; }
    nb::tuple pair() const { return nb::make_tuple(rows, cols); }
};

nb::tuple line(nb::handle r0, nb::handle c0, nb::handle r1, nb::handle c1) {
    const Int y0 = index(r0), x0 = index(c0), y1 = index(r1), x1 = index(c1);
    auto distance = [](Int a, Int b) {
        return std::uintptr_t(std::max(a, b)) - std::uintptr_t(std::min(a, b));
    };
    const auto steps = std::max(distance(y0, y1), distance(x0, x1));
    if (steps >= PY_SSIZE_T_MAX / sizeof(Int)) throw nb::value_error("line is too long");
    Coordinates coords(static_cast<Int>(steps + 1));
    d::draw_line_into(y0, x0, y1, x1, coords.output(), b::current_workers());
    auto view = [](const b::array& a) {
        auto owner = nb::steal<nb::object>(PyMemoryView_FromObject(a.ptr()));
        if (!owner.is_valid()) throw nb::python_error();
        return b::as_array(owner);
    };
    return nb::make_tuple(view(coords.rows), view(coords.cols));
}

nb::tuple line_aa(nb::handle r0, nb::handle c0, nb::handle r1, nb::handle c1) {
    const Int y0 = index(r0), x0 = index(c0), y1 = index(r1), x1 = index(c1);
    d::DrawLineAAGeometry plan;
    if (!d::draw_line_aa_prepare(y0, x0, y1, x1, plan))
        throw nb::value_error("line_aa coordinates exceed the rasterizer's integer range");
    const int workers = b::current_workers();
    const Int count = d::draw_line_aa_count(plan, workers);
    Coordinates coords(count);
    auto values = b::alloc_c_array<double>({count}, true);
    d::draw_line_aa_into(plan, coords.output(), values.mutable_data(), 1, workers);
    return nb::make_tuple(coords.rows, coords.cols, values);
}

nb::tuple circle_perimeter(nb::handle r, nb::handle c, nb::handle radius,
                           const std::string& method, nb::handle shape) {
    d::CirclePerimeterRequest request{index(r), index(c), index(radius)};
    if (method == "andres") request.method = d::CirclePerimeterMethod::andres;
    else if (method != "bresenham") throw nb::value_error("Wrong method");
    if (auto bounds = clip_shape(shape)) {
        request.clipped = true;
        request.height = (*bounds)[0];
        request.width = (*bounds)[1];
    }
    d::CirclePerimeter plan;
    if (!d::prepare_circle_perimeter(request, plan)) throw nb::value_error("circle geometry is too large");
    const int workers = b::current_workers();
    Coordinates coords(d::circle_perimeter_count(plan, workers));
    d::circle_perimeter_fill(plan, coords.output(), workers);
    return coords.pair();
}

nb::tuple circle_perimeter_aa(nb::handle r, nb::handle c, nb::handle radius, nb::handle shape) {
    d::CirclePerimeterAARequest request{index(r), index(c), index(radius)};
    if (auto bounds = clip_shape(shape)) {
        request.clipped = true;
        request.height = (*bounds)[0];
        request.width = (*bounds)[1];
    }
    d::CirclePerimeterAA plan;
    if (!d::prepare_circle_perimeter_aa(request, plan)) throw nb::value_error("circle geometry is too large");
    const int workers = b::current_workers();
    const Int count = d::circle_perimeter_aa_count(plan, workers);
    Coordinates coords(count);
    auto values = b::alloc_c_array<double>({count}, true);
    d::circle_perimeter_aa_fill(plan, coords.output(), values.mutable_data(), 1, workers);
    return nb::make_tuple(coords.rows, coords.cols, values);
}

nb::tuple bezier_curve(nb::handle r0, nb::handle c0, nb::handle r1, nb::handle c1,
                       nb::handle r2, nb::handle c2, double weight, nb::handle shape) {
    d::BezierCurveRequest q{index(r0), index(c0), index(r1), index(c1), index(r2), index(c2), weight};
    if (auto bounds = clip_shape(shape)) {
        q.clipped = true;
        q.height = double((*bounds)[0]);
        q.width = double((*bounds)[1]);
    }
    d::BezierCurve plan;
    if (!d::prepare_bezier_curve(q, plan)) throw nb::value_error("unsupported Bezier coordinates or weight");
    Coordinates coords(d::bezier_curve_count(plan));
    d::bezier_curve_fill(plan, coords.output(), b::current_workers());
    return coords.pair();
}

// Four monotone rational quadratic segments, in the same order as the
// scikit-image 0.26 rotated ellipse (third_party/scikit-image-LICENSE.txt).
void rotated_ellipse(const d::EllipsePerimeterRequest& q, d::EllipsePerimeter& out) {
    if (q.row_radius < 0 || q.column_radius < 0 || q.row_radius > 32768 || q.column_radius > 32768 ||
        !std::isfinite(q.orientation) || std::abs(double(q.row)) > 0x1p20 || std::abs(double(q.column)) > 0x1p20)
        throw nb::value_error("unsupported rotated ellipse geometry");
    const double rr = double(q.row_radius) * q.row_radius, cc = double(q.column_radius) * q.column_radius;
    const double sine = std::sin(q.orientation);
    double z = (cc - rr) * sine;
    const double dx = std::sqrt(cc - z * sine), dy = std::sqrt(rr + z * sine);
    if (!(dx > 0 && dy > 0)) throw nb::value_error("degenerate rotated ellipse bounds");
    z = z * (dx + 0.5) * (dy + 0.5) / (dx * dy);
    const Int r0 = coordinate(q.row - (dy + 0.5)), r1 = coordinate(q.row + (dy + 0.5));
    const Int c0 = coordinate(q.column - (dx + 0.5)), c1 = coordinate(q.column + (dx + 0.5));
    const double area = double(c1 - c0) * (r1 - r0);
    const double w = area == 0 ? 0 : (area - 4 * z * std::cos(q.orientation)) / (2 * area);
    const Int ic = coordinate(std::floor((c1 - c0) * w + 0.5));
    const Int ir = coordinate(std::floor((r1 - r0) * w + 0.5));
    auto segment = [&](Int a, Int b, Int c, Int d1, Int e, Int f, double weight) {
        d::BezierCurve plan;
        d::BezierCurveRequest req{a, b, c, d1, e, f, std::sqrt(std::max(0., weight)),
                                  q.clipped, q.height, q.width};
        if (!d::prepare_bezier_curve(req, plan)) throw nb::value_error("ellipse segment exceeds raster bounds");
        out.rows.insert(out.rows.end(), plan.rows.begin(), plan.rows.end());
        out.columns.insert(out.columns.end(), plan.columns.begin(), plan.columns.end());
    };
    segment(r0 + ir, c0, r0, c0, r0, c0 + ic, 1 - w);
    segment(r0 + ir, c0, r1, c0, r1, c1 - ic, w);
    segment(r1 - ir, c1, r1, c1, r1, c1 - ic, 1 - w);
    segment(r1 - ir, c1, r0, c1, r0, c0 + ic, w);
}

nb::tuple ellipse_perimeter(nb::handle r, nb::handle c, nb::handle r_radius, nb::handle c_radius,
                            double orientation, nb::handle shape) {
    d::EllipsePerimeterRequest q{index(r), index(c), index(r_radius), index(c_radius), orientation};
    if (q.row_radius || q.column_radius) {
        if (auto bounds = clip_shape(shape)) {
            q.clipped = true;
            q.height = double((*bounds)[0]);
            q.width = double((*bounds)[1]);
        }
    }
    d::EllipsePerimeter plan;
    if (!d::prepare_ellipse_perimeter(q, plan)) {
        if (orientation == 0) throw nb::value_error("unsupported ellipse perimeter geometry");
        rotated_ellipse(q, plan);
    }
    if (plan.scalar_result) {
        auto row = b::alloc_c_array<Int>({}), col = b::alloc_c_array<Int>({});
        *row.mutable_data() = q.row;
        *col.mutable_data() = q.column;
        return nb::make_tuple(row, col);
    }
    Coordinates coords(plan.rows.size());
    d::ellipse_perimeter_fill(plan, coords.output(), b::current_workers());
    return coords.pair();
}

struct Rectangle {
    std::vector<Int> first, stop; // half-open bounds, independently sorted on each axis
};

Rectangle rectangle_bounds(nb::handle start, nb::handle end, nb::handle extent) {
    if (end.is_none() && extent.is_none()) throw nb::value_error("Either `end` or `extent` must be given.");
    if (!end.is_none() && !extent.is_none()) throw nb::value_error("Cannot provide both `end` and `extent`.");
    auto a = b::as_array(start), other = b::as_array(end.is_none() ? extent : end);
    b::check_array_storage_with_buffers(a);
    b::check_array_storage_with_buffers(other);
    if (a.ndim() != 1 || other.ndim() > 1) throw nb::value_error("rectangle bounds must be vectors");
    auto first = real_vector(a);
    auto last = real_vector(end.is_none() ? a + other : nb::borrow<nb::object>(other), true);
    if (first.size() != last.size() && first.size() != 1 && last.size() != 1)
        throw nb::value_error("rectangle endpoints have incompatible dimensions");
    const auto rank = first.size() && last.size() ? std::max(first.size(), last.size()) : 0;
    Rectangle bounds;
    for (Int i = 0; i < rank; ++i) {
        const auto x = first.data()[first.size() == 1 ? 0 : i], y = last.data()[last.size() == 1 ? 0 : i];
        if (!std::isfinite(x) || !std::isfinite(y)) throw nb::value_error("rectangle bounds must be finite");
        bounds.first.push_back(coordinate(std::nearbyint(std::min(x, y))));
        bounds.stop.push_back(coordinate(std::nearbyint(std::max(x, y))) + !end.is_none());
    }
    return bounds;
}

nb::tuple rectangle(nb::handle start, nb::handle end, nb::handle extent, nb::handle shape) {
    auto bounds = rectangle_bounds(start, end, extent);
    const auto rank = bounds.first.size();
    if (rank > NPY_MAXDIMS) throw nb::value_error("too many rectangle dimensions");
    std::vector<std::size_t> lengths(rank);
    std::vector<Py_ssize_t> grid(rank);
    std::size_t count = 1;
    const auto shape_rank = shape.is_none() ? 0 : std::min(nb::len(start), nb::len(shape));
    if (!shape.is_none() && shape_rank < rank && shape_rank != 1) throw nb::value_error("shape has too few dimensions");
    for (std::size_t axis = 0; axis < rank; ++axis) {
        if (!shape.is_none()) {
            bounds.first[axis] = std::max<Int>(0, bounds.first[axis]);
            bounds.stop[axis] = std::min(index(shape[shape_rank == 1 ? 0 : axis]), bounds.stop[axis]);
        }
        grid[axis] = bounds.stop[axis] > bounds.first[axis] ? bounds.stop[axis] - bounds.first[axis] : 0;
        lengths[axis] = grid[axis];
        if (lengths[axis] && count > PY_SSIZE_T_MAX / sizeof(Int) / lengths[axis])
            throw nb::value_error("rectangle is too large");
        count *= lengths[axis];
    }
    if (rank > 1) std::swap(grid[0], grid[1]);
    nb::list arrays;
    std::vector<Int*> outputs;
    for (std::size_t axis = 0; axis < rank; ++axis) {
        auto a = b::alloc_c_array<Int>(grid, true);
        outputs.push_back(a.mutable_data());
        arrays.append(a);
    }
    d::draw_rectangle_into(bounds.first.data(), lengths.data(), rank, rank ? count : 0,
                           outputs.data(), b::current_workers());
    return nb::tuple(arrays);
}

nb::tuple raster_ellipse(double r, double c, double rr, double cc, double sine, double cosine,
                         Bounds first, Bounds last, d::PerimeterShape shape) {
    auto [top, left] = first;
    auto [bottom, right] = last;
    if (shape) {
        top = std::max<Int>(top, 0);
        left = std::max<Int>(left, 0);
        bottom = std::min(bottom, (*shape)[0] - 1);
        right = std::min(right, (*shape)[1] - 1);
    }
    const auto h = std::size_t(std::max<Int>(0, bottom - top + 1));
    const auto w = std::size_t(std::max<Int>(0, right - left + 1));
    if (w && h > PY_SSIZE_T_MAX / w) throw nb::value_error("ellipse grid is too large");
    d::DrawEllipseGrid grid{h, w, r - top, c - left, std::abs(rr), std::abs(cc), sine, cosine, top, left};
    const int workers = b::current_workers();
    std::vector<std::uint8_t> mask;
    std::vector<std::size_t> prefix;
    Py_ssize_t n = 0;
    if (rr != 0 && cc != 0 && h && w) {
        mask.resize(h * w);
        prefix.resize(h + 1);
        nb::gil_scoped_release release;
        if (!d::draw_ellipse_mask_into(grid, mask.data(), prefix.data(), workers))
            throw nb::value_error("unsupported ellipse geometry");
        n = static_cast<Py_ssize_t>(prefix.back());
    }
    auto pairs = b::alloc_c_array<Int>({n, 2}, true);
    auto* data = pairs.mutable_data();
    if (n) d::draw_ellipse_emit_into(grid, mask.data(), prefix.data(), {data, data + 1, 2, 2}, workers);
    const Py_ssize_t size[]{n}, stride[]{2 * sizeof(Int)};
    return nb::make_tuple(b::array_view(pairs, size, stride, data),
                          b::array_view(pairs, size, stride, n ? data + 1 : data));
}

nb::tuple ellipse_pixels(double r, double c, double rr, double cc, d::PerimeterShape shape, double rotation) {
    rotation = std::fmod(rotation, std::numbers::pi);
    if (rotation < 0) rotation += std::numbers::pi;
    const double sine = std::sin(rotation), cosine = std::cos(rotation);
    const double yr = std::abs(rr * cosine) + cc * sine, xr = rr * sine + std::abs(cc * cosine);
    return raster_ellipse(r, c, rr, cc, sine, cosine,
        {coordinate(std::ceil(r - yr)), coordinate(std::ceil(c - xr))},
        {coordinate(std::floor(r + yr)), coordinate(std::floor(c + xr))}, shape);
}

nb::tuple ellipse(nb::handle r, nb::handle c, nb::handle rr, nb::handle cc, nb::handle shape, nb::handle rotation) {
    // NumPy scalar trig and bounding-box arithmetic can round in float32
    // before the integer bounds are taken. Keep those dtypes at the boundary.
    auto center = b::as_array(nb::make_tuple(r, c));
    auto np = nb::module_::import_("numpy");
    auto angle = rotation % nb::float_(std::numbers::pi);
    auto sine = np.attr("sin")(angle), cosine = np.attr("cos")(angle);
    auto radii = b::as_array(nb::make_tuple(np.attr("absolute")(rr * cosine) + cc * sine,
                                            rr * sine + np.attr("absolute")(cc * cosine)));
    auto low = real_pair(center - radii), high = real_pair(center + radii);
    auto origin = real_pair(center), axes = real_pair(nb::make_tuple(rr, cc));
    auto reduced = angle % nb::float_(std::numbers::pi);
    if (nb::cast<double>(reduced) != nb::cast<double>(angle)) {
        sine = np.attr("sin")(reduced);
        cosine = np.attr("cos")(reduced);
    }
    return raster_ellipse(origin[0], origin[1], axes[0], axes[1], nb::cast<double>(sine), nb::cast<double>(cosine),
        {coordinate(std::ceil(low[0])), coordinate(std::ceil(low[1]))},
        {coordinate(std::floor(high[0])), coordinate(std::floor(high[1]))}, clip_shape(shape));
}

nb::object ellipsoid(double a, double b_axis, double c, nb::handle spacing, nb::handle levelset) {
    if (!(a > 0 && b_axis > 0 && c > 0)) throw nb::value_error("Parameters a, b, and c must all be > 0");
    auto steps = real_vector(spacing);
    if (steps.size() != 3) throw nb::value_error("spacing must contain three positive values");
    d::DrawEllipsoidPlan plan;
    if (!d::draw_ellipsoid_prepare({a, b_axis, c}, {steps.data()[0], steps.data()[1], steps.data()[2]}, plan))
        throw nb::value_error("invalid ellipsoid axes, spacing, or grid size");
    std::vector<Py_ssize_t> shape(plan.shape.begin(), plan.shape.end());
    const int workers = b::current_workers();
    if (truth(levelset)) {
        auto result = b::alloc_c_array<double>(shape);
        { nb::gil_scoped_release release; d::draw_ellipsoid_levelset_into(plan, result.mutable_data(), workers); }
        return result;
    }
    auto result = b::alloc_c_array<bool>(shape);
    { nb::gil_scoped_release release; d::draw_ellipsoid_bool_into(plan, reinterpret_cast<std::uint8_t*>(result.mutable_data()), workers); }
    return result;
}

template<typename T> nb::object numpy_scalar(T value) {
    auto* result = PyArray_Scalar(&value, b::dtype::of<T>().descr(), nullptr);
    if (!result) throw nb::python_error();
    return nb::steal<nb::object>(result);
}

nb::tuple ellipsoid_stats(nb::handle a, nb::handle b_axis, nb::handle c) {
    auto scalar_value = [](nb::handle value) {
        if (PyArray_Check(value.ptr())) {
            auto array = b::as_c_array<double>(value);
            if (array.size() != 1) throw nb::value_error("expected a single value for each semi-axis");
            return array.data()[0];
        }
        if (!PyNumber_Check(value.ptr())) throw nb::type_error("expected numeric semi-axes");
        const double x = PyFloat_AsDouble(value.ptr());
        if (PyErr_Occurred()) throw nb::python_error();
        return x;
    };
    auto radius = [&](nb::handle value) {
        const double x = scalar_value(value);
        if (!(x > 0)) throw nb::value_error("Parameters a, b, and c must all be > 0");
        return x;
    };
    const std::array axes{radius(a), radius(b_axis), radius(c)};
    auto numpy_operand = [](nb::handle v) { return PyArray_Check(v.ptr()) || PyArray_CheckScalar(v.ptr()); };
    if (!numpy_operand(a) && !numpy_operand(b_axis) && !numpy_operand(c)) {
        const auto stats = slimcv::ellipsoid_stats(axes[0], axes[1], axes[2]);
        if (!stats) throw nb::value_error("ellipsoid axes exceed the supported numerical range");
        return nb::make_tuple(stats->volume, numpy_scalar(stats->surface_area));
    }
    // NumPy scalar operands preserve their own precision in the volume and
    // squared reciprocals. The symmetric elliptic integral itself is C++.
    auto volume = nb::float_(4. / 3. * std::numbers::pi) * a * b_axis * c;
    auto reciprocal_square = [](nb::handle v) {
        auto square = nb::steal<nb::object>(PyNumber_Power(v.ptr(), nb::int_(2).ptr(), Py_None));
        if (!square.is_valid()) throw nb::python_error();
        return nb::int_(1) / square;
    };
    auto x = reciprocal_square(a), y = reciprocal_square(b_axis), z = reciprocal_square(c);
    auto precision = nb::cast<b::dtype>(nb::module_::import_("numpy").attr("result_type")(x, y, z));
    const bool single = precision.itemsize() <= 4;
    auto argument = [&](nb::handle v) {
        const double value = scalar_value(v);
        return single ? double(float(value)) : value;
    };
    auto integral = d::ellipsoid_carlson_rg(argument(x), argument(y), argument(z));
    if (!integral) throw nb::value_error("ellipsoid axes exceed the supported numerical range");
    return nb::make_tuple(volume, nb::int_(3) * volume * (single ? numpy_scalar(float(*integral)) : numpy_scalar(*integral)));
}

inline bool fast_polygon_coord_bits(double value) noexcept {
    std::uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    bits &= UINT64_C(0x7fffffffffffffff);
    return bits == 0 || (bits >= UINT64_C(0x37f0000000000000) && bits <= UINT64_C(0x4130000000000000));
}

bool extract_double_seq(nb::handle obj, double* buf, std::size_t cap,
                        const double*& data, std::size_t& count,
                        b::array_t<double, b::array::c_style>& owned) {
    PyObject* ptr = obj.ptr();
    if (PyList_CheckExact(ptr)) {
        const Py_ssize_t n = PyList_GET_SIZE(ptr);
        if (n >= 0 && static_cast<std::size_t>(n) <= cap) {
            bool ok = true;
            for (Py_ssize_t i = 0; i < n; ++i) {
                PyObject* item = PyList_GET_ITEM(ptr, i);
                if (PyLong_CheckExact(item)) {
                    const double v = PyLong_AsDouble(item);
                    if (v == -1.0 && PyErr_Occurred()) { PyErr_Clear(); ok = false; break; }
                    buf[i] = v;
                } else if (PyFloat_CheckExact(item)) {
                    buf[i] = PyFloat_AS_DOUBLE(item);
                } else {
                    ok = false;
                    break;
                }
            }
            if (ok) { data = buf; count = static_cast<std::size_t>(n); return true; }
        }
    } else if (PyTuple_CheckExact(ptr)) {
        const Py_ssize_t n = PyTuple_GET_SIZE(ptr);
        if (n >= 0 && static_cast<std::size_t>(n) <= cap) {
            bool ok = true;
            for (Py_ssize_t i = 0; i < n; ++i) {
                PyObject* item = PyTuple_GET_ITEM(ptr, i);
                if (PyLong_CheckExact(item)) {
                    const double v = PyLong_AsDouble(item);
                    if (v == -1.0 && PyErr_Occurred()) { PyErr_Clear(); ok = false; break; }
                    buf[i] = v;
                } else if (PyFloat_CheckExact(item)) {
                    buf[i] = PyFloat_AS_DOUBLE(item);
                } else {
                    ok = false;
                    break;
                }
            }
            if (ok) { data = buf; count = static_cast<std::size_t>(n); return true; }
        }
    } else if (PyArray_CheckExact(ptr)) {
        auto arr = nb::borrow<b::array>(obj);
        if (arr.ndim() == 1 && b::is_aligned_c(arr) &&
            arr.dtype().num() == NPY_DOUBLE && b::is_native_byteorder(arr.dtype())) {
            b::check_array_storage_with_buffers(arr);
            data = reinterpret_cast<const double*>(arr.data());
            count = static_cast<std::size_t>(arr.size());
            return false;
        }
    }
    owned = real_vector(obj, true);
    data = owned.data();
    count = static_cast<std::size_t>(owned.size());
    return false;
}

d::DrawPolygonPlan polygon_plan(const double* rows, const double* cols, std::size_t n,
                                d::PerimeterShape shape, int workers) {
    if (!n) throw nb::value_error("polygon must contain at least one vertex");
    auto bounds = [n](const double* v) {
        const auto [low, high] = std::minmax_element(v, v + n);
        return Bounds{coordinate(std::max(0., *low)), coordinate(std::ceil(*high))};
    };
    auto y = bounds(rows), x = bounds(cols);
    if (shape) {
        y[1] = std::min(y[1], (*shape)[0] - 1);
        x[1] = std::min(x[1], (*shape)[1] - 1);
    }
    d::DrawPolygonPlan plan;
    if (!d::draw_polygon_prepare({rows, cols, n}, {{y[0], x[0]}, {y[1], x[1]}}, plan, workers))
        throw nb::value_error("polygon exceeds supported coordinate or raster bounds");
    return plan;
}

nb::tuple polygon_pixels(const double* r, const double* c, std::size_t n, d::PerimeterShape shape) {
    const int workers = b::current_workers();
    if (workers == 1 && n >= 1 && n <= 8 && std::fegetround() == FE_TONEAREST) {
#if defined(__SSE2__) || defined(_M_X64)
        const unsigned saved_csr = _mm_getcsr();
        const bool sse_ok = (saved_csr & ((1u << 15) | (1u << 6) | (3u << 13))) == 0;
#else
        const bool sse_ok = true;
#endif
        if (sse_ok) {
            bool coords_ok = true;
            double min_r = r[0], max_r = r[0], min_c = c[0], max_c = c[0];
            for (std::size_t i = 0; i < n; ++i) {
                if (!fast_polygon_coord_bits(r[i]) || !fast_polygon_coord_bits(c[i])) {
                    coords_ok = false;
                    break;
                }
                if (r[i] < min_r) min_r = r[i];
                if (r[i] > max_r) max_r = r[i];
                if (c[i] < min_c) min_c = c[i];
                if (c[i] > max_c) max_c = c[i];
            }
            if (coords_ok) {
                const Int y0 = coordinate(std::max(0., min_r));
                Int y1 = coordinate(std::ceil(max_r));
                const Int x0 = coordinate(std::max(0., min_c));
                Int x1 = coordinate(std::ceil(max_c));
                if (shape) {
                    y1 = std::min(y1, (*shape)[0] - 1);
                    x1 = std::min(x1, (*shape)[1] - 1);
                }
                constexpr Int kLimit = 1 << 20;
                if (y0 >= 0 && y0 <= kLimit && y1 <= kLimit &&
                    x0 >= 0 && x0 <= kLimit && x1 <= kLimit) {
                    if (y1 < y0 || x1 < x0) {
                        return Coordinates(0).pair();
                    }
                    const std::size_t h = static_cast<std::size_t>(y1 - y0) + 1;
                    const std::size_t w = static_cast<std::size_t>(x1 - x0) + 1;
                    if (h <= 256 && w <= 256 && h * w <= 256) {
#if defined(__SSE2__) || defined(_M_X64)
                        if (saved_csr & 0x3fu) _mm_setcsr(saved_csr & ~0x3fu);
#endif
                        Int out_r[256], out_c[256];
                        std::size_t found = 0;
                        const d::PolygonView poly{c, r, n};
                        for (std::size_t row = 0; row < h; ++row) {
                            const Int ry = y0 + static_cast<Int>(row);
                            const double y = static_cast<double>(ry);
                            for (std::size_t col = 0; col < w; ++col) {
                                const Int cx = x0 + static_cast<Int>(col);
                                if (d::polygon_label(poly, static_cast<double>(cx), y) != 0) {
                                    out_r[found] = ry;
                                    out_c[found] = cx;
                                    ++found;
                                }
                            }
                        }
#if defined(__SSE2__) || defined(_M_X64)
                        _mm_setcsr(saved_csr);
#endif
                        Coordinates coords(static_cast<Py_ssize_t>(found));
                        if (found) {
                            std::memcpy(coords.rows.mutable_data(), out_r, found * sizeof(Int));
                            std::memcpy(coords.cols.mutable_data(), out_c, found * sizeof(Int));
                        }
                        return coords.pair();
                    }
                }
            }
        }
    }
    auto plan = polygon_plan(r, c, n, shape, workers);
    Coordinates coords(plan.count);
    d::draw_polygon_coords_into(plan, coords.rows.mutable_data(), coords.cols.mutable_data(), workers);
    return coords.pair();
}

nb::tuple polygon(nb::handle r, nb::handle c, nb::handle shape) {
    double r_buf[8], c_buf[8];
    const double *r_ptr = nullptr, *c_ptr = nullptr;
    std::size_t r_len = 0, c_len = 0;
    b::array_t<double, b::array::c_style> r_owned, c_owned;
    extract_double_seq(r, r_buf, 8, r_ptr, r_len, r_owned);
    extract_double_seq(c, c_buf, 8, c_ptr, c_len, c_owned);
    if (r_len != c_len) throw nb::value_error("polygon coordinate lengths must match");
    auto bounds = clip_shape(shape);
    return polygon_pixels(r_ptr, c_ptr, r_len, bounds);
}

b::array polygon2mask(nb::handle image_shape, nb::handle polygon) {
    if (nb::len(image_shape) != 2) throw nb::value_error("image_shape must have two dimensions");
    const Bounds dims{index(image_shape[0]), index(image_shape[1])};
    if (dims[0] < 0 || dims[1] < 0) throw nb::value_error("image_shape must be nonnegative");
    auto vertices = b::as_c_array<double>(polygon);
    if (vertices.ndim() != 2 || vertices.shape(1) != 2) throw nb::value_error("expected an (N, 2) polygon");
    std::vector<double> rows(vertices.shape(0)), cols(rows.size());
    for (std::size_t i = 0; i < rows.size(); ++i) {
        rows[i] = vertices.data()[2 * i];
        cols[i] = vertices.data()[2 * i + 1];
    }
    const int workers = b::current_workers();
    auto plan = polygon_plan(rows.data(), cols.data(), rows.size(), dims, workers);
    auto mask = b::alloc_c_array<bool>({dims[0], dims[1]}, true);
    d::draw_polygon_mask_into(plan, dims[0], dims[1], reinterpret_cast<std::uint8_t*>(mask.mutable_data()), workers);
    return mask;
}

nb::tuple perimeter(const std::vector<d::PerimeterVertex>& vertices, nb::handle shape, bool clip) {
    auto bounds = clip_shape(shape);
    if (clip && !bounds) throw nb::value_error("Must specify clipping shape");
    d::PerimeterCoordinates result;
    const auto status = d::polygon_perimeter(vertices, bounds, clip, result);
    if (status == d::PerimeterStatus::no_polygon) throw nb::index_error("list index out of range");
    if (status != d::PerimeterStatus::complete) throw nb::value_error("unsupported polygon perimeter geometry");
    Coordinates coords(result.rows.size());
    std::copy(result.rows.begin(), result.rows.end(), coords.rows.mutable_data());
    std::copy(result.columns.begin(), result.columns.end(), coords.cols.mutable_data());
    return coords.pair();
}

nb::tuple polygon_perimeter(nb::handle r, nb::handle c, nb::handle shape, nb::handle clip) {
    auto rows = real_vector(r), cols = real_vector(c);
    if (!rows.size() || !cols.size()) throw nb::value_error("zero-size array to reduction operation minimum which has no identity");
    if (rows.size() != cols.size()) throw nb::value_error("polygon coordinate lengths must match");
    std::vector<d::PerimeterVertex> vertices(rows.size());
    for (Int i = 0; i < rows.size(); ++i) vertices[i] = {rows.data()[i], cols.data()[i]};
    return perimeter(vertices, shape, truth(clip));
}

nb::tuple rectangle_perimeter(nb::handle start, nb::handle end, nb::handle extent, nb::handle shape, nb::handle clip) {
    auto bounds = rectangle_bounds(start, end, extent);
    if (bounds.first.size() != 2) throw nb::value_error("expected a two-dimensional rectangle");
    const double top = double(bounds.first[0] - 1), left = double(bounds.first[1] - 1);
    const double bottom = double(bounds.stop[0]), right = double(bounds.stop[1]);
    return perimeter({{top, left}, {top, right}, {bottom, right}, {bottom, left}, {top, left}}, shape, truth(clip));
}

nb::object checked(PyObject* o) {
    if (!o) throw nb::python_error();
    return nb::steal<nb::object>(o);
}

b::array numeric_array(nb::handle obj, bool allow_complex = false) {
    auto a = b::as_array(obj);
    b::check_array_storage_with_buffers(a);
    if (!std::strchr(allow_complex ? "biufc" : "biuf", a.dtype().kind())) throw nb::type_error("expected numeric input");
    return a;
}

std::optional<d::LineNDType> line_type(const b::array& a) {
    using Type = d::LineNDType;
    if (!b::is_native_byteorder(a.dtype())) return std::nullopt;
    switch (a.dtype().num()) {
        case NPY_HALF: return Type::float16;
        case NPY_FLOAT32: return Type::float32;
        case NPY_FLOAT64: return Type::float64;
        case NPY_INT8: return Type::int8;
        case NPY_UINT8: return Type::uint8;
        case NPY_INT64: return Type::int64;
        case NPY_UINT64: return Type::uint64;
        default: return std::nullopt;
    }
}

nb::object sampled_line(const b::array& a, const b::array& z, bool endpoint, bool integer) {
    auto type = line_type(a);
    if (!type || type != line_type(z) || a.ndim() != 1 || z.ndim() != 1) return {};
    auto vector = [&](const b::array& v) {
        return d::LineNDVector{v.data(), std::size_t(v.size()), v.strides(0), *type};
    };
    auto promotion = PyArray_GetNDArrayCVersion() >= 0x02000000
        ? d::LineNDScalarPromotion::weak_input : d::LineNDScalarPromotion::legacy_float64;
    d::LineNDPlan plan;
    if (!d::line_nd_prepare(vector(a), vector(z), endpoint, integer, plan, promotion)) return {};
    const auto dtype = integer ? b::dtype::of<Int>() : (*type == d::LineNDType::float16 || *type == d::LineNDType::float32)
        ? a.dtype() : b::dtype::of<double>();
    const Int dims = plan.dimensions, n = plan.points, item = dtype.itemsize();
    Int point_stride = n ? dims * item : 0, dim_stride = n ? item : 0;
    if (integer && n && (n == 1 || dims == 1)) {
        point_stride = item;
        dim_stride = n * item;
    }
    const std::array shape = integer ? Bounds{dims, n} : Bounds{n, dims};
    const std::array strides = integer ? Bounds{dim_stride, point_stride} : Bounds{point_stride, dim_stride};
    b::array base(dtype, shape, strides);
    d::LineNDFPEvents events;
    const int workers = b::current_workers();
    {
        nb::gil_scoped_release release;
        events = d::line_nd_into(plan, base.mutable_data(), point_stride, dim_stride, workers);
    }
    // Deliver exceptional arithmetic through the runtime's ufunc FP policy.
    if (events.divide_underflow || events.multiply_underflow) return {};
    if (integer) return nb::tuple(base);
    nb::object transposed = base.attr("T");
    return nb::tuple(transposed);
}

// Use ndarray arithmetic for the promoted and overflow-sensitive stages of
// linspace. In particular, the sample count uses the original integer dtype,
// while the actual interpolation uses the common floating-point dtype.
nb::tuple line_nd(nb::handle start, nb::handle stop, nb::handle endpoint_flag, nb::handle integer_flag) {
    auto a = numeric_array(start), z = numeric_array(stop);
    const bool endpoint = truth(endpoint_flag), integer = truth(integer_flag);
    if (a.ndim() > 1 || z.ndim() > 1) throw nb::value_error("expected coordinate vectors");
    auto sampled = sampled_line(a, z, endpoint, integer);
    if (sampled.is_valid()) return nb::borrow<nb::tuple>(sampled);
    auto distances = checked(PyNumber_Absolute((z - a).ptr()));
    auto max_dist = distances.attr("max")();
    const double n = std::ceil(nb::cast<double>(max_dist)) + endpoint;
    if (n < 0 || !std::isfinite(n) || n >= double(PY_SSIZE_T_MAX / sizeof(double)))
        throw nb::value_error("line_nd has an invalid sample count");
    const auto points = static_cast<Int>(n);
    auto dtype = nb::steal<b::dtype>(reinterpret_cast<PyObject*>(PyArray_PromoteTypes(a.dtype().descr(), z.dtype().descr())));
    if (!dtype.is_valid()) throw nb::python_error();
    if (dtype.kind() != 'f') dtype = b::dtype::of<double>();
    auto first = a.attr("astype")(dtype), last = z.attr("astype")(dtype);
    auto delta = last - first;
    auto samples = checked(PyArray_Arange(0, n, 1, dtype.num()));
    const bool scalar = !a.ndim() && !z.ndim();
    if (!scalar) samples = samples.attr("reshape")(points, 1);
    const Int divisor = points - endpoint;
    if (divisor > 0) {
        auto step = delta / nb::int_(divisor);
        auto zeros = checked(PyObject_RichCompare(step.ptr(), nb::int_(0).ptr(), Py_EQ));
        samples = truth(zeros.attr("any")()) ? (samples / nb::int_(divisor)) * delta : samples * step;
    } else {
        samples = samples * delta;
    }
    auto coords = samples + first;
    if (endpoint && points > 1) coords[points - 1] = last;
    coords = coords.attr("T");
    if (integer) {
        if (!a.ndim()) throw nb::type_error("len() of unsized object");
        for (Int dim = 0; dim < a.size(); ++dim) {
            nb::object row = coords[dim];
            const bool floor_ties = points > 1 && nb::cast<double>(row[0] % nb::int_(1)) == 0.5 &&
                                    nb::cast<double>(row[1] - row[0]) == 1.;
            coords[dim] = floor_ties ? nb::module_::import_("numpy").attr("floor")(row) : row.attr("round")();
        }
        coords = coords.attr("astype")(b::dtype::of<Int>());
    }
    return nb::tuple(coords);
}

void set_color(b::array image, nb::handle coords, nb::handle color, nb::handle alpha) {
    if (image.ndim() != 2 && image.ndim() != 3) throw nb::value_error("expected a 2-D or multichannel image");
    if (!image.writeable()) throw nb::value_error("image is read-only");
    b::check_array_storage_with_buffers(image);
    if (!std::strchr("biufc", image.dtype().kind())) throw nb::type_error("expected a numeric image");
    if (nb::len(coords) != 2) throw nb::value_error("expected row and column coordinates");
    auto rr = numeric_array(coords[0]), cc = numeric_array(coords[1]);
    std::vector<Py_ssize_t> coord_shape(rr.ndim());
    for (Int i = 0; i < rr.ndim(); ++i) coord_shape[i] = rr.shape(i);
    auto same_shape = [&](const b::array& array) {
        if (std::size_t(array.ndim()) != coord_shape.size()) return false;
        for (std::size_t i = 0; i < coord_shape.size(); ++i) if (array.shape(i) != coord_shape[i]) return false;
        return true;
    };
    if (!same_shape(cc)) throw nb::value_error("coordinate shapes must match");
    if (!std::strchr("iu", rr.dtype().kind()) || !std::strchr("iu", cc.dtype().kind()))
        throw nb::type_error("coordinates must be integers");
    auto col = numeric_array(color, true);
    const Int channels = image.ndim() == 2 ? 1 : image.shape(2);
    if ((col.ndim() ? col.shape(col.ndim() - 1) : 1) != channels)
        throw nb::value_error("Color shape must match last image dimension");
    auto opacity = numeric_array(alpha, true);
    if (opacity.ndim() && !same_shape(opacity))
        throw nb::value_error("alpha must be a scalar or match the coordinates");

    // Preserve NumPy promotion and snapshot all indexed pixels before the
    // scatter. Overlapping coordinates therefore use the original pixel value.
    nb::object weights = opacity;
    if (!opacity.ndim()) {
        b::array ones(rr.dtype(), coord_shape);
        ones.attr("fill")(1);
        weights = ones * alpha;
    }
    auto weight_array = b::as_array(weights);
    if (!same_shape(rr) || !same_shape(cc) || !same_shape(weight_array) ||
        (image.ndim() != 2 && image.ndim() != 3) || (image.ndim() == 2 ? 1 : image.shape(2)) != channels)
        throw nb::value_error("shape changed while preparing set_color arguments");
    if (rr.ndim() == 1 && col.ndim() <= 1 && b::is_native_byteorder(image.dtype()) &&
        (image.dtype().num() == NPY_FLOAT32 || image.dtype().num() == NPY_FLOAT64) &&
        rr.dtype().num() == NPY_INTP && cc.dtype().num() == NPY_INTP &&
        (weight_array.dtype().num() == NPY_FLOAT64 || weight_array.dtype().num() == NPY_INT64) &&
        (col.dtype().num() == NPY_FLOAT64 || col.dtype().num() == NPY_INT64)) {
        auto rows = b::as_c_array<Int>(rr), cols = b::as_c_array<Int>(cc);
        auto colors = b::as_c_array<double>(col), alphas = b::as_c_array<double>(weight_array);
        if (rows.size() != cols.size() || rows.size() != alphas.size() || colors.size() != channels)
            throw nb::value_error("shape changed while preparing set_color arguments");
        d::SetColorView view{image.mutable_data(), {std::size_t(image.shape(0)), std::size_t(image.shape(1)), std::size_t(channels)},
            {image.strides(0), image.strides(1), image.ndim() == 3 ? image.strides(2) : 0},
            rows.data(), cols.data(), std::size_t(rows.size()), colors.data(), alphas.data(),
            weight_array.dtype().num() == NPY_INT64 && col.dtype().num() == NPY_INT64,
            image.dtype().num() == NPY_FLOAT32};
        if (d::draw_set_color(view, b::current_workers())) return;
    }
    auto cmp = [](nb::handle a, Int limit, int op) {
        return checked(PyObject_RichCompare(a.ptr(), nb::int_(limit).ptr(), op));
    };
    auto valid = cmp(rr, 0, Py_GE) & cmp(rr, image.shape(0), Py_LT) &
                 cmp(cc, 0, Py_GE) & cmp(cc, image.shape(1), Py_LT);
    auto at = nb::make_tuple(rr[valid], cc[valid]);
    weights = weights[valid].attr("reshape")(-1, 1);
    nb::object target = image;
    if (image.ndim() == 2) target = image[nb::make_tuple(nb::ellipsis(), nb::none())];
    auto foreground = col * weights;
    auto background = target[at] * (nb::int_(1) - weights);
    target[at] = background + foreground;
}

struct Placement {
    nb::tuple pixels;
    Bounds rows, cols; // half-open label bounds
};

std::optional<Placement> place_shape(const std::string& name, Int row, Int col, Bounds size,
                                     Int lo, Int hi, const nb::object& rng) {
    auto choose = [&](Int limit) {
        limit = std::max<Int>(1, limit);
        const auto v = index(rng.attr("integers")(limit));
        if (v < 0 || v >= limit) throw nb::value_error("random generator returned an invalid size");
        return v;
    };
    if (name == "rectangle") {
        const Int dy = lo + choose(std::min(size[0] - row, hi) - lo) - 1;
        const Int dx = lo + choose(std::min(size[1] - col, hi) - lo) - 1;
        const double r[]{double(row), double(row + dy), double(row + dy), double(row)};
        const double c[]{double(col), double(col), double(col + dx), double(col + dx)};
        return Placement{polygon_pixels(r, c, 4, size), {row, row + dy + 1}, {col, col + dx + 1}};
    }
    if (lo == 1 || hi == 1) throw nb::value_error("size must be > 1 for circles, triangles and ellipses");
    if (name == "triangle") {
        const Int side = lo + choose(std::min({size[1] - col, row, hi}) - lo) - 1;
        const Int rise = static_cast<Int>(std::ceil(std::sqrt(0.75) * side));
        const double r[]{double(row), double(row - rise), double(row)};
        const double c[]{double(col), double(col + side / 2), double(col + side)};
        return Placement{polygon_pixels(r, c, 3, size), {row - rise, row + 1}, {col, col + side + 1}};
    }
    const Int margin = std::min({row, col, size[0] - row, size[1] - col});
    if (name == "circle") {
        const Int minimum = lo / 2, available = std::min(margin, hi / 2) - minimum;
        if (available < 0) return std::nullopt;
        const Int radius = minimum + choose(available);
        return Placement{ellipse_pixels(row, col, radius, radius, size, 0),
                         {row - radius + 1, row + radius}, {col - radius + 1, col + radius}};
    }
    const double minimum = lo / 2., maximum = std::min(double(margin), hi / 2.);
    if (maximum < minimum) return std::nullopt;
    auto uniform = rng.attr("uniform");
    const double ry = nb::cast<double>(uniform(minimum, maximum + 1));
    const double rx = nb::cast<double>(uniform(minimum, maximum + 1));
    const double angle = nb::cast<double>(uniform(-std::numbers::pi, std::numbers::pi));
    auto coords = ellipse_pixels(row, col, ry, rx, size, angle);
    auto limits = [](nb::handle coord) {
        auto v = b::as_c_array<Int>(coord);
        if (!v.size()) throw nb::value_error("ellipse contains no pixels");
        const auto [first, last] = std::minmax_element(v.data(), v.data() + v.size());
        return Bounds{*first, *last + 1};
    };
    return Placement{coords, limits(coords[0]), limits(coords[1])};
}

bool paint_shape(b::array_t<std::uint8_t>& image, std::vector<std::uint8_t>& occupied,
                 const nb::tuple& coords, const std::uint8_t* color, bool overlap) {
    const auto height = image.shape(0), width = image.shape(1), channels = image.shape(2);
    auto rows = nb::borrow<b::array>(coords[0]);
    auto cols = nb::borrow<b::array>(coords[1]);
    auto indices = [](const b::array& a) {
        const auto stride = a.size() < 2 ? 1 : std::size_t(a.strides(0)) / sizeof(Int);
        return slimcv::RandomShapeIndexView{static_cast<const Int*>(a.data()), stride};
    };
    const auto r = indices(rows), c = indices(cols);
    if (height <= 256 && width <= 256 && channels <= 8) {
        return slimcv::random_shape_paint_into(image.mutable_data(), image.size(), occupied.data(), occupied.size(),
            int(height), int(width), int(channels), r, c, rows.size(), color, channels, overlap);
    }
    auto offset = [&](Int i) { return r.data[i * r.stride] * width + c.data[i * c.stride]; };
    if (!overlap) {
        for (Int i = 0; i < rows.size(); ++i) if (occupied[offset(i)]) return false;
    }
    for (Int i = 0; i < rows.size(); ++i) {
        const auto pixel = offset(i);
        occupied[pixel] = 1;
        std::copy_n(color, channels, image.mutable_data() + pixel * channels);
    }
    return true;
}

nb::tuple random_shapes(nb::handle image_shape, int max_shapes, int min_shapes, int min_size,
                        nb::handle max_size, int num_channels, nb::handle shape, nb::handle intensity_range,
                        nb::handle overlap, int num_trials, nb::handle rng, nb::handle channel_axis) {
    if (nb::len(image_shape) != 2) throw nb::value_error("image_shape must contain height and width");
    const Bounds size{index(image_shape[0]), index(image_shape[1])};
    if (min_size <= 0 || min_size > std::min(size[0], size[1]))
        throw nb::value_error("Minimum dimension must be less than ncols and nrows");
    Int hi = max_size.is_none() ? 0 : index(max_size);
    if (!hi) hi = std::max(size[0], size[1]);
    if (hi < min_size || min_shapes < 0 || max_shapes < min_shapes || num_trials < 0)
        throw nb::value_error("invalid shape count, size or number of trials");
    const Int channels = channel_axis.is_none() ? 1 : num_channels;
    const bool allow_overlap = truth(overlap);
    const Int axis = channel_axis.is_none() ? 2 : b::normalize_axis(index(channel_axis), 3);
    if (channels < 1 || size[0] > PY_SSIZE_T_MAX / size[1] / channels)
        throw nb::value_error("invalid image size or channel count");
    static constexpr std::array names{"rectangle", "circle", "triangle", "ellipse"};
    std::string requested;
    if (!shape.is_none()) {
        if (!PyUnicode_Check(shape.ptr())) throw nb::type_error("shape must be a string");
        requested = nb::cast<std::string>(shape);
        if (std::find(names.begin(), names.end(), requested) == names.end())
            throw nb::value_error("unknown shape");
    }
    std::vector<Bounds> ranges(channels, {0, 254});
    if (!intensity_range.is_none()) {
        const auto n = nb::len(intensity_range);
        if (channels > 1 && n != 1 && n != std::size_t(channels))
            throw nb::value_error("expected one intensity range or one per channel");
        for (Int ch = 0; ch < channels; ++ch) {
            nb::object pair = channels == 1 ? nb::borrow<nb::object>(intensity_range)
                                            : nb::object(intensity_range[n == 1 ? 0 : ch]);
            if (nb::len(pair) != 2) throw nb::value_error("expected a pair of intensity bounds");
            ranges[ch] = {index(pair[0]), index(pair[1])};
            if (ranges[ch][0] < 0 || ranges[ch][1] > 255 || ranges[ch][0] > ranges[ch][1])
                throw nb::value_error("Intensity range must lie within (0, 255) interval");
        }
    }
    auto generator = nb::module_::import_("numpy.random").attr("default_rng")(rng);
    auto integers = generator.attr("integers");
    const Int count = index(integers(min_shapes, Int(max_shapes) + 1));
    if (count < min_shapes || count > max_shapes) throw nb::value_error("random generator returned an invalid shape count");
    if (count && channels > PY_SSIZE_T_MAX / count) throw nb::value_error("too many random colors");
    std::vector<std::uint8_t> colors(count * channels);
    for (Int ch = 0; ch < channels; ++ch) {
        auto samples = b::as_c_array<Int>(integers(ranges[ch][0], ranges[ch][1] + 1, count));
        if (samples.ndim() != 1 || samples.size() != count) throw nb::value_error("unexpected random color dimensions");
        for (Int i = 0; i < count; ++i) colors[i * channels + ch] = std::uint8_t(samples.data()[i]);
    }
    auto image = b::alloc_c_array<std::uint8_t>({size[0], size[1], channels});
    std::fill_n(image.mutable_data(), image.size(), std::uint8_t{255});
    std::vector<std::uint8_t> occupied(size[0] * size[1]);
    nb::list labels;
    for (Int i = 0; i < count; ++i) {
        const std::string name = shape.is_none() ? names.at(index(integers(names.size()))) : requested;
        bool placed = false;
        for (int trial = 0; trial < num_trials; ++trial) {
            const Int col = index(integers(std::max<Int>(1, size[1] - min_size)));
            const Int row = index(integers(std::max<Int>(1, size[0] - min_size)));
            if (row < 0 || row >= size[0] || col < 0 || col >= size[1])
                throw nb::value_error("random generator returned an invalid origin");
            auto candidate = place_shape(name, row, col, size, min_size, hi, generator);
            if (candidate && paint_shape(image, occupied, candidate->pixels, colors.data() + i * channels, allow_overlap)) {
                const auto& [pixels, y, x] = *candidate;
                auto interval = [](const Bounds& p) {
                    return nb::make_tuple(numpy_scalar(std::int64_t(p[0])), numpy_scalar(std::int64_t(p[1])));
                };
                labels.append(nb::make_tuple(name, nb::make_tuple(interval(y), interval(x))));
                placed = true;
                break;
            }
        }
        if (!placed && PyErr_WarnEx(PyExc_UserWarning,
                "Could not fit any shapes to image, consider reducing the minimum dimension", 1) < 0)
            throw nb::python_error();
    }
    nb::object result;
    if (channel_axis.is_none()) result = image.attr("squeeze")(2);
    else if (axis == 0) result = image.attr("transpose")(2, 0, 1);
    else if (axis == 1) result = image.attr("transpose")(0, 2, 1);
    else result = image.attr("view")();
    return nb::make_tuple(result, labels);
}
} // namespace

void bind_api_draw(nb::module_& m) {
    using namespace nb::literals;
    auto sub = m.def_submodule("draw");
    sub.attr("__file__") = nb::none();
    sub.def("bezier_curve", &bezier_curve, "r0"_a, "c0"_a, "r1"_a, "c1"_a, "r2"_a, "c2"_a, "weight"_a, "shape"_a = nb::none());
    sub.def("circle_perimeter", &circle_perimeter, "r"_a, "c"_a, "radius"_a, "method"_a = "bresenham", "shape"_a = nb::none());
    sub.def("circle_perimeter_aa", &circle_perimeter_aa, "r"_a, "c"_a, "radius"_a, "shape"_a = nb::none());
    sub.def("line", &line, "r0"_a, "c0"_a, "r1"_a, "c1"_a);
    sub.def("rectangle", &rectangle, "start"_a, "end"_a = nb::none(), "extent"_a = nb::none(), "shape"_a = nb::none());
    sub.def("disk", [](nb::handle center, nb::handle radius, nb::handle shape) {
        if (nb::len(center) != 2) throw nb::value_error("expected a center coordinate pair");
        return ellipse(center[0], center[1], radius, radius, shape, nb::float_(0.));
    }, "center"_a, "radius"_a, nb::kw_only(), "shape"_a = nb::none());
    sub.def("ellipse", &ellipse, "r"_a, "c"_a, "r_radius"_a, "c_radius"_a, "shape"_a = nb::none(), "rotation"_a = 0.0);
    sub.def("ellipse_perimeter", &ellipse_perimeter, "r"_a, "c"_a, "r_radius"_a, "c_radius"_a,
            "orientation"_a = 0, "shape"_a = nb::none());
    sub.def("ellipsoid", &ellipsoid, "a"_a, "b"_a, "c"_a, "spacing"_a = nb::make_tuple(1., 1., 1.), "levelset"_a = false);
    sub.def("ellipsoid_stats", &ellipsoid_stats, "a"_a, "b"_a, "c"_a);
    sub.def("polygon", &polygon, "r"_a, "c"_a, "shape"_a = nb::none());
    sub.def("polygon2mask", &polygon2mask, "image_shape"_a, "polygon"_a);
    sub.def("set_color", &set_color, "image"_a.noconvert(), "coords"_a, "color"_a, "alpha"_a = 1);
    sub.def("line_aa", &line_aa, "r0"_a, "c0"_a, "r1"_a, "c1"_a);
    sub.def("line_nd", &line_nd, "start"_a, "stop"_a, nb::kw_only(), "endpoint"_a = false, "integer"_a = true);
    sub.def("polygon_perimeter", &polygon_perimeter, "r"_a, "c"_a, "shape"_a = nb::none(), "clip"_a = false);
    sub.def("random_shapes", &random_shapes, "image_shape"_a, "max_shapes"_a, "min_shapes"_a = 1, "min_size"_a = 2,
            "max_size"_a = nb::none(), "num_channels"_a = 3, "shape"_a = nb::none(), "intensity_range"_a = nb::none(),
            "allow_overlap"_a = false, "num_trials"_a = 100, "rng"_a = nb::none(), nb::kw_only(), "channel_axis"_a.none() = -1);
    sub.def("rectangle_perimeter", &rectangle_perimeter, "start"_a, "end"_a = nb::none(), "extent"_a = nb::none(),
            "shape"_a = nb::none(), "clip"_a = false);
    sub.attr("__all__") = nb::make_tuple("bezier_curve", "circle_perimeter", "circle_perimeter_aa", "line", "rectangle",
        "disk", "ellipse", "ellipse_perimeter", "ellipsoid", "ellipsoid_stats", "polygon", "polygon2mask", "set_color",
        "line_aa", "line_nd", "polygon_perimeter", "random_shapes", "rectangle_perimeter");
}
