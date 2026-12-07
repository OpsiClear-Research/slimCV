// Geometric fitting algorithms adapted from scikit-image, Copyright 2009-2022
// the scikit-image team. See third_party/scikit-image-LICENSE.txt.
#include "bind_api_transform_models.hpp"

namespace transform_api {
namespace {
struct Projective {
    Obj params;
};
struct Affine : Projective {};
struct Euclidean : Projective {};
struct Similarity : Euclidean {};

Obj apply(Obj coords, Obj matrix) {
    auto pts = real_points(coords);
    Obj rows = pts.ndim() < 2 ? pts.attr("reshape")(1, pts.size()) : Obj(pts);
    auto result = core().attr("projective_apply_checked")(rows, real_points(matrix));
    if (nb::cast<bool>(result[1]))
        throw nb::value_error("unsupported projective arithmetic range");
    return result[0];
}

Obj implicit(Obj matrix, Obj scale, Obj rotation, Obj shear, Obj translation, Obj dim, bool affine) {
    if (scale.is_none() && rotation.is_none() && shear.is_none() && translation.is_none())
        return square(matrix, dim);
    if (!matrix.is_none())
        throw nb::value_error("Do not specify any implicit parameters when matrix is specified.");
    auto d = dim.is_none() ? 2 : index(dim);
    auto trans = real_points(translation.is_none() ? nb::float_(0.) : translation);
    auto rotations = real_points(rotation.is_none() ? nb::float_(0.) : rotation);
    auto scales = real_points(scale.is_none() ? nb::float_(1.) : scale);
    auto shears = real_points(shear.is_none() ? nb::float_(0.) : shear);
    if (dim.is_none() && !affine)
        d = std::max<Py_ssize_t>({2, trans.size(), scales.size(), rotations.size()});
    if (d < 2 || d >= INT_MAX || (affine && d != 2))
        throw nb::value_error("Implicit parameters only valid for 2D transforms");
    auto h = as_c_array<double>(eye(d + 1));
    if ((trans.size() != 1 && trans.size() != d) || (scales.size() != 1 && scales.size() != d) ||
        (!translation.is_none() && affine && trans.size() != 2))
        throw nb::value_error("invalid translation or scale dimensions");
    if (d == 2) {
        if (rotations.size() != 1 || (shears.size() != 1 && shears.size() != 2))
            throw nb::value_error("rotation must be scalar (2D rotation)");
        double c = std::cos(rotations.data()[0]), s = std::sin(rotations.data()[0]);
        double tx = std::tan(shears.data()[0]), ty = shears.size() == 2 ? std::tan(shears.data()[1]) : 0.;
        *h.mutable_data(0, 0) = c + ty * s;
        *h.mutable_data(0, 1) = -(tx * c + s);
        *h.mutable_data(1, 0) = s - ty * c;
        *h.mutable_data(1, 1) = c - tx * s;
    } else if (!rotation.is_none()) {
        if (d != 3 || rotations.size() != 3)
            throw nb::value_error("expected three Euler angles");
        for (int i = 0; i < 3; ++i) {
            auto r = as_c_array<double>(eye(4));
            int j = (i + 1) % 3, k = (i + 2) % 3;
            double c = std::cos(rotations.data()[i]), s = std::sin(rotations.data()[i]);
            *r.mutable_data(j, j) = *r.mutable_data(k, k) = c;
            *r.mutable_data(j, k) = -s;
            *r.mutable_data(k, j) = s;
            h = as_c_array<double>(product(h, r));
        }
    }
    for (int i = 0; i < d; ++i) {
        *h.mutable_data(i, d) = trans.data()[trans.size() == 1 ? 0 : i];
        for (int j = 0; j < d; ++j)
            *h.mutable_data(i, j) *= scales.data()[scales.size() == 1 ? 0 : j];
    }
    return h;
}

struct Normalized {
    Obj coords, matrix;
    bool valid;
};
Normalized normalize(array a) {
    auto d = a.shape(1);
    Obj mean = a.attr("mean")(0), diff = a - mean;
    double rms = std::sqrt(number((diff * diff).attr("mean")()));
    Obj h = eye(d + 1);
    if (!(rms > 0) || !std::isfinite(rms))
        return {nb::none(), h, false};
    h[nb::make_tuple(first(d), d)] = -mean;
    auto top = nb::make_tuple(first(d), all());
    h[top] = Obj(h[top]) / nb::float_(rms);
    return {apply(a, h), h, true};
}

std::string fit_linear(Projective& model, Obj src, Obj dst, Obj weights, bool affine) {
    auto a = input(src), b = input(dst);
    if (a.ndim() == 2 && b.ndim() == 2 && a.shape(0) > 1 && b.shape(0) > 1 && a.shape(0) != b.shape(0)) {
        PyErr_Format(PyExc_ValueError,
                     "operands could not be broadcast together with shapes (%zd,%zd) (%zd,1) (%zd,%zd) ",
                     a.shape(0), a.shape(1) + 1, b.shape(0), a.shape(0), a.shape(1) + 1);
        throw nb::python_error();
    }
    paired(a, b, 0, 0);
    auto fail = [&](const char* reason) {
        auto h = alloc_c_array<double>({a.shape(1) + 1, a.shape(1) + 1});
        std::fill_n(h.mutable_data(), h.size(), std::numeric_limits<double>::quiet_NaN());
        model.params = h;
        return std::string(reason);
    };
    auto x = normalize(a), y = normalize(b);
    if (!x.valid || !y.valid)
        return fail("Scaling generated NaN values");
    auto p = real_points(x.coords), q = real_points(y.coords);
    auto n = p.shape(0), d = p.shape(1), step = d + 1;
    auto columns = affine ? d * step + 1 : step * step;
    auto design = alloc_c_array<double>({n * d, columns});
    std::fill_n(design.mutable_data(), design.size(), 0.);
    for (Py_ssize_t j = 0; j < d; ++j)
        for (Py_ssize_t i = 0; i < n; ++i) {
            auto row = design.mutable_data(j * n + i, 0);
            std::copy_n(p.data(i, 0), d, row + j * step);
            row[j * step + d] = 1.;
            if (!affine)
                for (Py_ssize_t k = 0; k < d; ++k)
                    row[columns - step + k] = -*q.data(i, j) * *p.data(i, k);
            row[columns - 1] = *q.data(i, j);
        }
    if (!weights.is_none()) {
        auto w = real_points(weights);
        if (w.ndim() != 1 || w.size() != n)
            throw nb::value_error("expected one weight per control point");
        // Keep the NumPy scalar promotion and warning policy for fitting
        // weights. Negative confidences pass NaN to SVD, as in the reference.
        auto factors = real_points((w / w.attr("max")()).attr("__pow__")(.5));
        for (Py_ssize_t i = 0; i < n * d; ++i) {
            double factor = factors.data()[i % n];
            for (Py_ssize_t j = 0; j < columns; ++j)
                *design.mutable_data(i, j) *= factor;
        }
    }
    auto svd = linalg().attr("svd")(design, "full_matrices"_a = design.shape(0) < columns);
    auto v = real_points(Obj(svd[2])[nb::int_(-1)]);
    double last = v.data()[columns - 1];
    if (std::abs(last) <= 1e-8)
        return fail("Right singular vector has 0 final element");
    auto h = as_c_array<double>(eye(step));
    for (Py_ssize_t j = 0; j < columns - 1; ++j)
        h.mutable_data()[j] = -v.data()[j] / last;
    Obj result = product(product(linalg().attr("inv")(y.matrix), h), x.matrix);
    model.params = result / Obj(result[nb::make_tuple(d, d)]);
    return {};
}
std::string fit_rigid(Projective& model, Obj src, Obj dst, bool scale) {
    auto a = input(src), b = input(dst);
    paired(a, b);
    auto d = a.shape(1);
    Obj ma = a.attr("mean")(0), mb = b.attr("mean")(0);
    Obj x = a - ma, y = b - mb, cov = product(y.attr("T"), x) / nb::int_(a.shape(0));
    auto svd = linalg().attr("svd")(cov);
    Obj u = svd[0], s = svd[1], vh = svd[2];
    auto sv = real_points(s);
    double tol = sv.data()[0] * d * std::numeric_limits<double>::epsilon();
    auto rank = std::count_if(sv.data(), sv.data() + d, [&](double k) { return k > tol; });
    if (!rank) {
        auto h = alloc_c_array<double>({d + 1, d + 1});
        std::fill_n(h.mutable_data(), h.size(), std::numeric_limits<double>::quiet_NaN());
        model.params = h;
        return "Poor conditioning for estimation";
    }
    auto sign = alloc_c_array<double>({d});
    std::fill_n(sign.mutable_data(), d, 1.);
    double last = number(linalg().attr("det")(cov)) < 0 ? -1. : 1.;
    sign.mutable_data()[d - 1] =
        rank == d - 1 ? (number(linalg().attr("det")(u)) * number(linalg().attr("det")(vh)) > 0 ? 1. : -1.)
                      : last;
    Obj rot = product(u * sign, vh);
    sign.mutable_data()[d - 1] = last;
    double factor =
        scale ? number((nb::float_(1.) / x.attr("var")(0).attr("sum")()) * product(s, sign)) : 1.;
    auto h = eye(d + 1);
    h[nb::make_tuple(first(d), d)] = mb - nb::float_(factor) * product(rot, ma);
    h[nb::make_tuple(first(d), first(d))] = rot * nb::float_(factor);
    model.params = h;
    return {};
}

template <class T, class C> void methods(C& cls, const char* name) {
    constexpr bool rigid = std::is_base_of_v<Euclidean, T>;
    auto fit = [](T& m, Obj src, Obj dst, Obj weights) {
        if constexpr (rigid)
            return fit_rigid(m, src, dst, std::is_same_v<T, Similarity>);
        else
            return fit_linear(m, src, dst, weights, std::is_same_v<T, Affine>);
    };
    auto from = [=](Obj src, Obj dst, Obj weights) {
        T m{};
        auto reason = fit(m, src, dst, weights);
        return reason.empty() ? nb::cast(std::move(m)) : failed(name, reason);
    };
    auto estimate = [=](T& m, Obj src, Obj dst, Obj weights) {
        deprecated(name);
        return fit(m, src, dst, weights).empty();
    };
    if constexpr (rigid) {
        cls.def_static(
               "from_estimate", [=](Obj src, Obj dst) { return from(src, dst, nb::none()); }, "src"_a,
               "dst"_a)
            .def(
                "estimate", [=](T& m, Obj src, Obj dst) { return estimate(m, src, dst, nb::none()); },
                "src"_a, "dst"_a);
    } else {
        cls.def_static("from_estimate", from, "src"_a, "dst"_a, "weights"_a = nb::none())
            .def("estimate", estimate, "src"_a, "dst"_a, "weights"_a = nb::none());
    }
    cls.def("__getstate__", [](T& m) { return m.params; }).def("__setstate__", [](T* m, Obj state) {
        new (m) T{square(state, nb::none())};
    });
    cls.def_static(
           "identity", [](Obj d) { return T{square(nb::none(), d)}; }, "dimensionality"_a = nb::none())
        .def_prop_ro("inverse", [](const T& m) { return T{linalg().attr("inv")(m.params)}; });
}
double rotation(const Projective& m, bool affine) {
    auto h = real_points(m.params);
    if (h.ndim() != 2 || h.shape(0) != 3 || h.shape(1) != 3)
        throw nb::value_error("expected 2D transform");
    return std::atan2(*h.data(1, 0), *h.data(affine ? 0 : 1, affine ? 0 : 1));
}
double shear(const Affine& m) {
    auto r = rotation(m, true);
    auto h = real_points(m.params);
    return std::atan2(-*h.data(0, 1), *h.data(1, 1)) - r;
}
} // namespace

void bind_geometry(nb::module_& t) {
    // Share one exception identity across the geometric models.
    auto error = nb::steal<Obj>(
        PyErr_NewException("slimcv._core.util.FailedEstimationAccessError", PyExc_AttributeError, nullptr));
    if (!error.is_valid())
        throw nb::python_error();
    constexpr const char* hint =
        "You can check for a failed estimation by truth testing the returned object. For failed "
        "estimations, `bool(estimation_result)` will be `False`. E.g.\n\n    if not estimation_result:\n   "
        "     raise RuntimeError(f'Failed estimation: {estimation_result}')";
    nb::class_<Failure>(t, "_FailedEstimation")
        .def_ro("message", &Failure::message)
        .def("__bool__", [](Failure&) { return false; })
        .def("__str__", [](Failure& f) { return f.message; })
        .def("__repr__",
             [](Failure& f) {
                 return "FailedEstimation(" + nb::cast<std::string>(nb::repr(nb::str(f.message.c_str()))) +
                        ")";
             })
        .def("__getattr__",
             [error, hint](Failure& f, std::string name) {
                 PyErr_SetString(error.ptr(), ("FailedEstimation has no attribute '" + name + "'. " +
                                               f.message + "\n\nHint: " + hint)
                                                  .c_str());
                 throw nb::python_error();
             })
        .def("__call__", [error, hint](Failure& f, nb::args, nb::kwargs) {
            PyErr_SetString(
                error.ptr(),
                ("FailedEstimation is not callable. " + f.message + "\n\nHint: " + hint).c_str());
            throw nb::python_error();
        });
    t.attr("_failure_error") = error;
    auto p = nb::class_<Projective>(t, "ProjectiveTransform", nb::dynamic_attr());
    p.attr("scaling") = "rms";
    p.def(
         "__init__", [](Projective* self, Obj h, Obj d) { new (self) Projective{square(h, d)}; },
         "matrix"_a = nb::none(), nb::kw_only(), "dimensionality"_a = nb::none())
        .def_rw("params", &Projective::params)
        .def(
            "__call__", [](Projective& m, Obj coords) { return apply(coords, m.params); }, "coords"_a)
        .def(
            "residuals",
            [](Projective& m, Obj src, Obj dst) { return residual(apply(src, m.params), dst); }, "src"_a,
            "dst"_a)
        .def_prop_ro("dimensionality",
                     [](Projective& m) { return as_array(square(m.params, nb::none())).shape(0) - 1; })
        .def(
            "__array__",
            [](Projective& m, Obj dt, Obj copy) {
                return dt.is_none() ? (copy.is(nb::bool_(true)) ? m.params.attr("copy")() : m.params)
                                    : m.params.attr("astype")(dt);
            },
            "dtype"_a = nb::none(), "copy"_a = nb::none())
        .def("__add__", [](Obj self, Obj other) {
            if (!nb::isinstance<Projective>(other))
                throw nb::type_error("Cannot combine transformations of differing types.");
            Obj cls = self.type().is(other.type()) ? nb::borrow<Obj>(self.type())
                                                   : nb::borrow<Obj>(nb::type<Projective>());
            return cls(product(other.attr("params"), self.attr("params")));
        });
    methods<Projective>(p, "ProjectiveTransform");
    auto a = nb::class_<Affine, Projective>(t, "AffineTransform");
    a.def(
         "__init__",
         [](Affine* self, Obj h, Obj sc, Obj sh, Obj rot, Obj tr, Obj d) {
             new (self) Affine{implicit(h, sc, rot, sh, tr, d, true)};
         },
         "matrix"_a = nb::none(), nb::kw_only(), "scale"_a = nb::none(), "shear"_a = nb::none(),
         "rotation"_a = nb::none(), "translation"_a = nb::none(), "dimensionality"_a = nb::none())
        .def_prop_ro("rotation", [](Affine& m) { return rotation(m, true); })
        .def_prop_ro("shear", &shear)
        .def_prop_ro("scale", [](Affine& m) {
            auto d = as_array(square(m.params, nb::none())).shape(0) - 1;
            Obj ss = (m.params * m.params).attr("sum")(0);
            if (d == 2)
                ss[1] = number(ss[1]) / (1 + std::pow(std::tan(shear(m)), 2));
            return Obj(ss[first(d)]).attr("__pow__")(.5);
        });
    auto translation = [](Projective& m) {
        auto d = as_array(square(m.params, nb::none())).shape(0) - 1;
        return Obj(m.params[nb::make_tuple(first(d), d)]);
    };
    a.def_prop_ro("translation", translation);
    methods<Affine>(a, "AffineTransform");
    auto e = nb::class_<Euclidean, Projective>(t, "EuclideanTransform");
    e.def(
         "__init__",
         [](Euclidean* self, Obj h, Obj rot, Obj tr, Obj d) {
             new (self) Euclidean{implicit(h, nb::none(), rot, nb::none(), tr, d, false)};
         },
         "matrix"_a = nb::none(), nb::kw_only(), "rotation"_a = nb::none(), "translation"_a = nb::none(),
         "dimensionality"_a = nb::none())
        .def_prop_ro("translation", translation)
        .def_prop_ro("rotation", [](Euclidean& m) -> Obj {
            if (as_array(square(m.params, nb::none())).shape(0) == 4)
                return m.params[nb::make_tuple(first(3), first(3))];
            return nb::float_(rotation(m, false));
        });
    methods<Euclidean>(e, "EuclideanTransform");
    auto s = nb::class_<Similarity, Euclidean>(t, "SimilarityTransform");
    s.def(
         "__init__",
         [](Similarity* self, Obj h, Obj sc, Obj rot, Obj tr, Obj d) {
             new (self) Similarity{implicit(h, sc, rot, nb::none(), tr, d, false)};
         },
         "matrix"_a = nb::none(), nb::kw_only(), "scale"_a = nb::none(), "rotation"_a = nb::none(),
         "translation"_a = nb::none(), "dimensionality"_a = nb::none())
        .def_prop_ro("scale", [](Similarity& m) {
            return std::pow(number(linalg().attr("det")(m.params)),
                            1. / (as_array(square(m.params, nb::none())).shape(0) - 1));
        });
    methods<Similarity>(s, "SimilarityTransform");
    t.def(
        "matrix_transform",
        [](Obj coords, Obj matrix) { return apply(coords, square(matrix, nb::none())); }, "coords"_a,
        "matrix"_a.none());
    t.def(
        "estimate_transform",
        [](Obj type, Obj src, Obj dst, nb::args args, nb::kwargs kw) {
            auto name = nb::cast<std::string>(nb::str(type.attr("lower")()));
            const std::pair<const char*, const char*> models[] = {
                {"affine", "AffineTransform"},
                {"euclidean", "EuclideanTransform"},
                {"similarity", "SimilarityTransform"},
                {"projective", "ProjectiveTransform"},
                {"polynomial", "PolynomialTransform"},
                {"essential", "EssentialMatrixTransform"},
                {"fundamental", "FundamentalMatrixTransform"},
                {"piecewise-affine", "PiecewiseAffineTransform"}};
            for (auto [key, cls] : models) {
                if (name != key)
                    continue;
                bool rigid = name == "similarity" || name == "euclidean";
                bool linear = name == "affine" || name == "projective";
                if (rigid || linear) {
                    // These four models share two inherited fitting signatures.
                    // Preserve the declaring class in argument diagnostics.
                    auto method =
                        rigid ? "EuclideanTransform.from_estimate" : "ProjectiveTransform.from_estimate";
                    if (rigid && args.size()) {
                        PyErr_Format(PyExc_TypeError,
                                     "%s() takes 3 positional arguments but %zd were given", method,
                                     Py_ssize_t(args.size() + 3));
                        throw nb::python_error();
                    }
                    for (auto [arg, value] : kw) {
                        auto k = nb::cast<std::string>(arg);
                        if (rigid || k != "weights") {
                            PyErr_Format(PyExc_TypeError, "%s() got an unexpected keyword argument '%s'",
                                         method, k.c_str());
                            throw nb::python_error();
                        }
                    }
                    auto a = as_array(src);
                    if (a.ndim() < 2)
                        throw nb::index_error("tuple index out of range");
                    if (a.shape(1) < 2) {
                        PyErr_Format(PyExc_NotImplementedError,
                                     "Input for <class 'skimage.transform._geometric.%s'> should result in "
                                     "transform of >=2D",
                                     cls);
                        throw nb::python_error();
                    }
                }
                return core().attr("transform").attr(cls).attr("from_estimate")(src, dst, *args, **kw);
            }
            throw nb::value_error(("the transformation type '" + name + "' is not implemented").c_str());
        },
        "ttype"_a.none(), "src"_a.none(), "dst"_a.none(), "args"_a, "kwargs"_a);
}
} // namespace transform_api
