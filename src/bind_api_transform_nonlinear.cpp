#include "bind_api_transform_models.hpp"
#include "slimcv/piecewise_affine.hpp"
#include <map>

namespace transform_api {
namespace {
struct Fundamental {
    Obj params;
    std::string scaling = "rms";
};
struct Essential : Fundamental {};
struct Polynomial {
    Obj params;
};
struct Spline {
    Obj src = nb::none(), mappings = nb::none();
};
struct Mesh {
    Obj triangles = nb::none(), affines = nb::none();
};
struct Piecewise {
    Mesh forward, backward;
};

Obj essential_matrix(Obj rot, Obj tr, Obj h, Obj dim) {
    if (rot.is_none() && tr.is_none())
        return square(h, dim, true);
    if (rot.is_none() || tr.is_none())
        throw nb::value_error("Both rotation and translation required when one is specified.");
    if (!h.is_none())
        throw nb::value_error("Do not specify rotation or translation when matrix is specified.");
    if (!dim.is_none() && index(dim) != 2)
        throw nb::value_error("expected 2D transform");
    auto r = real_points(rot), t = real_points(tr);
    if (shape_of(r) != Shape{3, 3})
        throw nb::value_error("Invalid shape of rotation matrix");
    if (std::abs(number(linalg().attr("det")(r)) - 1) > 1e-6)
        throw nb::value_error("Rotation matrix must have unit determinant");
    if (t.size() != 3)
        throw nb::value_error("Invalid shape of translation vector");
    auto [x, y, z] = std::array<double, 3>{t.data()[0], t.data()[1], t.data()[2]};
    if (std::abs(std::hypot(x, y, z) - 1) > 1e-6)
        throw nb::value_error("Translation vector must have unit length");
    auto cross = alloc_c_array<double>({3, 3});
    std::array<double, 9> values{0, -z, y, z, 0, -x, -y, x, 0};
    std::copy(values.begin(), values.end(), cross.mutable_data());
    return product(cross, r);
}

template <class T> std::string fit(T& m, Obj src, Obj dst) {
    auto a = real_points(src), b = real_points(dst);
    paired(a, b, 2, 8);
    auto mode = m.scaling == "rms" ? 0 : m.scaling == "mrs" ? 1 : m.scaling == "raw" ? 2 : -1;
    if (mode < 0)
        throw nb::value_error("unknown coordinate scaling");
    auto eq = core().attr("epipolar_constraints")(a, b, mode);
    if (eq.is_none())
        return "Scaling failed for input points";
    auto svd = linalg().attr("svd")(eq[0], "full_matrices"_a = a.shape(0) < 9);
    Obj last = Obj(svd[2])[nb::int_(-1)];
    auto factors = linalg().attr("svd")(last.attr("reshape")(3, 3));
    m.params = require(core().attr("epipolar_matrix")(factors[0], factors[1], factors[2], eq[1], eq[2],
                                                      std::is_same_v<T, Essential>),
                       "epipolar fit");
    return {};
}

Obj poly_identity(Obj dim) {
    if (!dim.is_none() && index(dim) != 2)
        throw nb::value_error("Polynomial transforms are only implemented for 2D.");
    return as_array(nb::make_tuple(nb::make_tuple(0, 1, 0), nb::make_tuple(0, 0, 1)));
}
std::string polynomial_fit(Polynomial& m, Obj src, Obj dst, int order, Obj weights) {
    auto a = real_points(src), b = real_points(dst);
    paired(a, b, 2);
    if (!weights.is_none())
        weights = real_points(weights);
    auto equations = require(core().attr("polynomial_constraints")(a, b, order, weights), "polynomial fit");
    auto shape = shape_of(as_array(equations));
    auto svd = linalg().attr("svd")(equations, "full_matrices"_a = shape[0] < shape[1]);
    Obj v = Obj(svd[2])[nb::int_(-1)], last = v[nb::int_(-1)];
    if (number(last) == 0)
        return "Right singular vector has 0 final element";
    m.params = (-Obj(v[first(-1)]) / last).attr("reshape")(2, -1);
    return {};
}

std::string fit(Spline& m, Obj src, Obj dst) {
    auto a = real_points(src), b = real_points(dst);
    if (a.ndim() == 2 && b.ndim() == 2 && std::min(a.shape(0), b.shape(0)) < 3)
        throw nb::value_error("Need at least 3 points in in `src` and `dst`");
    paired(a, b, 2, 3);
    auto mappings = core().attr("thin_plate_spline_fit")(a, b);
    if (mappings.is_none())
        return "Unable to solve for spline mappings";
    m.src = input(src);
    m.mappings = mappings;
    return {};
}
Obj spline_apply(Spline& m, Obj coords) {
    if (m.mappings.is_none())
        throw nb::value_error(
            "Transformation is undefined, define it by calling `estimate` before applying it");
    auto a = real_points(coords);
    if (a.ndim() != 2 || a.shape(1) != 2)
        throw nb::value_error("Input `coords` must have shape (N, 2)");
    return require(core().attr("thin_plate_spline_apply")(real_points(m.src), real_points(m.mappings), a),
                   "thin plate spline");
}
double radial_basis(double r) {
    double square = r * r;
    return r == 0 ? 0 : square * std::log(square + 1e-8);
}
array radial_distance(Spline& m, Obj coords) {
    auto points = real_points(coords), src = real_points(m.src);
    if (points.ndim() != 2 || points.shape(1) != 2 || src.ndim() != 2 || src.shape(1) != 2)
        throw nb::value_error("Input `coords` must have shape (N, 2)");
    auto dist = alloc_c_array<double>({points.shape(0), src.shape(0)});
    for (Py_ssize_t i = 0; i < points.shape(0); ++i)
        for (Py_ssize_t j = 0; j < src.shape(0); ++j) {
            double x = *points.data(i, 0) - *src.data(j, 0), y = *points.data(i, 1) - *src.data(j, 1);
            *dist.mutable_data(i, j) = radial_basis(std::sqrt(x * x + y * y));
        }
    return dist;
}
Mesh mesh(const slimcv::PiecewiseAffineMesh& native) {
    auto triangles = alloc_c_array<double>({Py_ssize_t(native.triangles.size()), 3, 2});
    Obj cls = core().attr("transform").attr("AffineTransform");
    nb::list affines;
    for (size_t i = 0; i < native.triangles.size(); ++i) {
        std::copy_n(native.triangles[i].data(), 6, triangles.mutable_data(i, 0, 0));
        auto h = alloc_c_array<double>({3, 3});
        std::copy_n(native.matrices[i].data(), 9, h.mutable_data());
        affines.append(cls(h));
    }
    return {triangles, affines};
}
// The core deliberately rejects cocircular controls. For that case use the
// same incremental Delaunay construction, retaining the earlier diagonal on
// incircle ties. Fit the resulting simplices against the original coordinates.
bool fit_mesh(const double* src, const double* dst, Py_ssize_t n, slimcv::PiecewiseAffineMesh& mesh) {
    if (slimcv::piecewise_affine_fit(src, dst, n, mesh))
        return true;
    using Point = std::array<double, 2>;
    using Face = slimcv::PiecewiseSimplex;
    if (n < 3 || size_t(n) > slimcv::piecewise_affine_max_controls)
        return false;
    Point low{src[0], src[1]}, high = low;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < 2; ++j) {
            double value = src[2 * i + j];
            if (!std::isfinite(value) || std::abs(value) > 1e12)
                return false;
            low[j] = std::min(low[j], value);
            high[j] = std::max(high[j], value);
        }
    double span = std::max(high[0] - low[0], high[1] - low[1]);
    if (!span)
        return false;
    std::vector<Point> points;
    for (int i = 0; i < n; ++i) {
        Point p{(src[2 * i] - low[0]) / span, (src[2 * i + 1] - low[1]) / span};
        if (std::find(points.begin(), points.end(), p) != points.end())
            return false;
        points.push_back(p);
    }
    points.insert(points.end(), {{-64, -32}, {65, -32}, {.5, 64}});
    std::vector<Face> faces{{int(n), int(n + 1), int(n + 2)}};
    for (int i = 0; i < n; ++i) {
        std::map<std::pair<int, int>, int> edges;
        std::vector<Face> kept;
        auto relative = [&](int j) -> Point {
            return {points[j][0] - points[i][0], points[j][1] - points[i][1]};
        };
        auto cross = [](Point a, Point b) { return a[0] * b[1] - a[1] * b[0]; };
        auto norm = [](Point a) { return a[0] * a[0] + a[1] * a[1]; };
        for (auto f : faces) {
            auto a = relative(f[0]), b = relative(f[1]), c = relative(f[2]);
            if (norm(a) * cross(b, c) - norm(b) * cross(a, c) + norm(c) * cross(a, b) <=
                64 * std::numeric_limits<double>::epsilon()) {
                kept.push_back(f);
                continue;
            }
            for (int j = 0; j < 3; ++j)
                ++edges[std::minmax(f[j], f[(j + 1) % 3])];
        }
        for (auto [edge, count] : edges)
            if (count == 1) {
                auto [a, b] = edge;
                double area = cross(relative(a), relative(b));
                if (area != 0)
                    kept.push_back(area > 0 ? Face{a, b, i} : Face{b, a, i});
            }
        faces.swap(kept);
    }
    std::erase_if(faces, [&](Face f) { return *std::max_element(f.begin(), f.end()) >= n; });
    std::vector<bool> used(n, false);
    for (auto f : faces)
        for (int i : f)
            used[i] = true;
    return std::all_of(used.begin(), used.end(), [](bool v) { return v; }) &&
           slimcv::piecewise_affine_fit_mesh(src, dst, n, faces.data(), faces.size(), mesh);
}
std::string fit(Piecewise& m, Obj src, Obj dst) {
    auto a = real_points(src), b = real_points(dst);
    paired(a, b, 2, 3);
    slimcv::PiecewiseAffineMesh forward, backward;
    if (!fit_mesh(a.data(), b.data(), a.shape(0), forward) ||
        !fit_mesh(b.data(), a.data(), a.shape(0), backward))
        return "Controls do not determine an unambiguous planar triangulation";
    m = {mesh(forward), mesh(backward)};
    return {};
}
Obj piecewise_apply(Piecewise& m, Obj coords) {
    if (m.forward.triangles.is_none())
        throw nb::attribute_error("'NoneType' object has no attribute 'find_simplex'");
    nb::list matrices;
    for (auto tf : m.forward.affines)
        matrices.append(tf.attr("params"));
    auto a = input(coords);
    auto result = require(
        core().attr("piecewise_affine_apply")(m.forward.triangles, as_array(matrices), real_points(a)),
        "piecewise affine transform");
    if (a.flags() & array::c_style)
        return result;
    auto raw = PyArray_NewLikeArray(a.array_ptr(), NPY_KEEPORDER, PyArray_DescrFromType(NPY_DOUBLE), 0);
    if (!raw)
        throw nb::python_error();
    auto out = nb::steal<array>(raw);
    out[all()] = result;
    return out;
}

template <class T, class C> void fitting(C& cls, const char* name) {
    cls.def_static(
           "from_estimate",
           [name](Obj src, Obj dst) {
               T m{};
               auto reason = fit(m, src, dst);
               return reason.empty() ? nb::cast(std::move(m)) : failed(name, reason);
           },
           "src"_a, "dst"_a)
        .def(
            "estimate",
            [name](T& m, Obj src, Obj dst) {
                deprecated(name);
                return fit(m, src, dst).empty();
            },
            "src"_a, "dst"_a)
        .def(
            "_estimate",
            [](T& m, Obj src, Obj dst) -> Obj {
                auto reason = fit(m, src, dst);
                return reason.empty() ? Obj(nb::none()) : Obj(nb::str(reason.c_str()));
            },
            "src"_a, "dst"_a);
}

template <class T, class C> void epipolar(C& cls, const char* name) {
    fitting<T>(cls, name);
    cls.def_static(
           "identity", [](Obj dim) { return T{square(nb::none(), dim, true)}; },
           "dimensionality"_a = nb::none())
        .def_prop_ro("inverse", [](T& m) { return T{m.params.attr("T")}; });
}
} // namespace

void bind_non_linear(nb::module_& t) {
    auto f = nb::class_<Fundamental>(t, "FundamentalMatrixTransform");
    f.def(
         "__init__", [](Fundamental* m, Obj h, Obj dim) { new (m) Fundamental{square(h, dim, true)}; },
         "matrix"_a = nb::none(), nb::kw_only(), "dimensionality"_a = nb::none())
        .def_prop_ro("dimensionality",
                     [](Obj model) { return index(model.attr("matrix").attr("shape")[0]) - 1; })
        .def_rw("params", &Fundamental::params)
        .def_rw("scaling", &Fundamental::scaling)
        .def(
            "__call__",
            [](Fundamental& m, Obj p) {
                return require(core().attr("epipolar_lines")(real_points(p), real_points(m.params)),
                               "epipolar lines");
            },
            "coords"_a)
        .def(
            "residuals",
            [](Fundamental& m, Obj a, Obj b) {
                return require(core().attr("epipolar_residuals")(real_points(a), real_points(b),
                                                                 real_points(m.params)),
                               "epipolar residuals");
            },
            "src"_a, "dst"_a);
    epipolar<Fundamental>(f, "FundamentalMatrixTransform");
    auto e = nb::class_<Essential, Fundamental>(t, "EssentialMatrixTransform");
    e.def(
        "__init__",
        [](Essential* m, Obj rot, Obj tr, Obj h, Obj dim) {
            new (m) Essential{essential_matrix(rot, tr, h, dim)};
        },
        nb::kw_only(), "rotation"_a = nb::none(), "translation"_a = nb::none(), "matrix"_a = nb::none(),
        "dimensionality"_a = nb::none());
    epipolar<Essential>(e, "EssentialMatrixTransform");
    auto p = nb::class_<Polynomial>(t, "PolynomialTransform");
    p.def(
         "__init__",
         [](Polynomial* m, Obj params, Obj dim) {
             auto id = poly_identity(dim);
             auto a = input(params.is_none() ? id : params);
             if (a.ndim() != 2 || a.shape(0) != 2)
                 throw nb::value_error("Transformation parameters must be shape (2, N)");
             new (m) Polynomial{a.attr("copy")("K")};
         },
         "params"_a = nb::none(), nb::kw_only(), "dimensionality"_a = nb::none())
        .def_rw("params", &Polynomial::params)
        .def(
            "__call__",
            [](Polynomial& m, Obj p) {
                return require(core().attr("polynomial_apply")(real_points(p), real_points(m.params)),
                               "polynomial transform");
            },
            "coords"_a)
        .def_static(
            "identity", [](Obj dim) { return Polynomial{poly_identity(dim)}; },
            "dimensionality"_a = nb::none())
        .def_prop_ro("inverse",
                     [](Polynomial&) -> Obj {
                         PyErr_SetString(
                             PyExc_NotImplementedError,
                             "There is no explicit way to do the inverse polynomial transformation.");
                         throw nb::python_error();
                     })
        .def(
            "residuals", [](Obj m, Obj a, Obj b) { return residual(m(a), b); }, "src"_a, "dst"_a)
        .def_static(
            "from_estimate",
            [](Obj a, Obj b, int order, Obj w) {
                Polynomial m;
                auto reason = polynomial_fit(m, a, b, order, w);
                return reason.empty() ? nb::cast(std::move(m)) : failed("PolynomialTransform", reason);
            },
            "src"_a, "dst"_a, "order"_a = 2, "weights"_a = nb::none())
        .def(
            "estimate",
            [](Polynomial& m, Obj a, Obj b, int order, Obj w) {
                deprecated("PolynomialTransform");
                return polynomial_fit(m, a, b, order, w).empty();
            },
            "src"_a, "dst"_a, "order"_a = 2, "weights"_a = nb::none());
    p.def(
        "_estimate",
        [](Polynomial& m, Obj a, Obj b, int order, Obj w) -> Obj {
            auto reason = polynomial_fit(m, a, b, order, w);
            return reason.empty() ? Obj(nb::none()) : Obj(nb::str(reason.c_str()));
        },
        "src"_a, "dst"_a, "order"_a = 2, "weights"_a = nb::none());
    auto s = nb::class_<Spline>(t, "ThinPlateSplineTransform");
    s.def(nb::init<>())
        .def_rw("src", &Spline::src)
        .def_rw("_spline_mappings", &Spline::mappings)
        .def_static(
            "_radial_basis_kernel",
            [](Obj r) {
                auto input = real_points(r);
                auto out = alloc_c_array<double>(shape_of(input));
                std::transform(input.data(), input.data() + input.size(), out.mutable_data(), radial_basis);
                return out;
            },
            "r"_a)
        .def("_radial_distance", &radial_distance, "coords"_a)
        .def(
            "_spline_function",
            [](Spline& m, Obj coords, Obj radial) {
                if (m.mappings.is_none())
                    throw nb::value_error("Transformation is undefined");
                auto count = nb::len(m.src);
                Obj a = m.mappings[nb::slice(nb::int_(count), nb::none(), nb::none())];
                return Obj(a[0]) +
                       product(real_points(coords), a[nb::slice(nb::int_(1), nb::none(), nb::none())]) +
                       product(real_points(radial), m.mappings[first(count)]);
            },
            "coords"_a, "radial_dist"_a)
        .def("__call__", &spline_apply, "coords"_a)
        .def_prop_ro("inverse",
                     [](Spline&) -> Obj {
                         PyErr_SetString(PyExc_NotImplementedError, "Not supported");
                         throw nb::python_error();
                     })
        .def("__getstate__", [](Spline& m) { return nb::make_tuple(m.src, m.mappings); })
        .def("__setstate__", [](Spline* m, nb::tuple state) {
            if (state.size() != 2)
                throw nb::value_error("invalid spline state");
            new (m) Spline{state[0], state[1]};
        });
    fitting<Spline>(s, "ThinPlateSplineTransform");
    auto piece = nb::class_<Piecewise>(t, "PiecewiseAffineTransform");
    piece.def(nb::init<>())
        .def("__call__", &piecewise_apply, "coords"_a)
        .def_static(
            "identity", [](Obj) { return Piecewise{}; }, "dimensionality"_a = nb::none())
        .def(
            "residuals", [](Piecewise& m, Obj a, Obj b) { return residual(piecewise_apply(m, a), b); },
            "src"_a, "dst"_a)
        .def_prop_ro("affines", [](Piecewise& m) { return m.forward.affines; })
        .def_prop_ro("inverse_affines", [](Piecewise& m) { return m.backward.affines; })
        .def_prop_ro("inverse", [](Piecewise& m) {
            Piecewise out{m.backward, m.forward};
            if (!out.forward.affines.is_none()) {
                out.forward.affines = nb::list(out.forward.affines);
                out.backward.affines = nb::list(out.backward.affines);
            }
            return out;
        });
    piece
        .def("__getstate__",
             [](Piecewise& m) {
                 return nb::make_tuple(m.forward.triangles, m.forward.affines, m.backward.triangles,
                                       m.backward.affines);
             })
        .def("__setstate__", [](Piecewise* m, nb::tuple state) {
            if (state.size() != 4)
                throw nb::value_error("invalid piecewise transform state");
            new (m) Piecewise{{state[0], state[1]}, {state[2], state[3]}};
        });
    fitting<Piecewise>(piece, "PiecewiseAffineTransform");
}
} // namespace transform_api
