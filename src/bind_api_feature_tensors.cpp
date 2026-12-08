#include "bind_api_feature.hpp"
#include "border_index.hpp"
#include "hessian_det_detail.hpp"
#include "slimcv/gaussian_nd.hpp"

namespace slimcv::feature_api {
namespace {
struct Pass {
    int axis, mode;
    object kernel;
    bool derivative;
};

// The fused kernels have narrower floating-point domains. Use the same
// separable correlation order for exceptional values and arbitrary ranks.
template <class T> array correlate(array input, const Pass &pass, double cval) {
    auto a = sb::as_c_array<T>(input);
    auto w = sb::as_c_array<double>(pass.kernel);
    auto out = sb::empty_c_array<T>(a.shape(), int(a.ndim()));
    const auto *src = a.data();
    auto *dst = out.mutable_data();
    auto len = a.shape(pass.axis);
    Py_ssize_t stride = 1, radius = w.size() / 2;
    for (int i = pass.axis + 1; i < a.ndim(); ++i)
        stride *= a.shape(i);
    auto mode = static_cast<GaussianBorder>(pass.mode);
    bool symmetric = true, antisymmetric = true;
    for (Py_ssize_t j = 0; j < radius; ++j) {
        symmetric &= std::abs(w.data()[j] - w.data()[2 * radius - j]) <= 1e-15;
        antisymmetric &= std::abs(w.data()[j] + w.data()[2 * radius - j]) <= 1e-15;
    }
    for (Py_ssize_t i = 0; i < a.size(); ++i) {
        auto center = i / stride % len;
        auto sample = [&](Py_ssize_t offset) {
            auto k = detail::map_border_index(center + offset, len, mode);
            return k < 0 ? cval : double(src[i + (k - center) * stride]);
        };
        double sum = 0;
        if (symmetric || antisymmetric) {
            sum = src[i] * w.data()[radius];
            for (Py_ssize_t j = 0; j < radius; ++j) {
                auto l = sample(j - radius), r = sample(radius - j);
                sum += (symmetric ? l + r : l - r) * w.data()[j];
            }
        } else
            for (Py_ssize_t j = 0; j < w.size(); ++j)
                sum += sample(j - radius) * w.data()[j];
        dst[i] = T(sum);
    }
    return out;
}
array apply(array a, const std::vector<Pass> &plan, double cval) {
    if (plan.empty())
        return sb::as_array(a.attr("copy")());
    for (const auto &pass : plan)
        a = a.dtype().num() == NPY_FLOAT ? correlate<float>(a, pass, cval) : correlate<double>(a, pass, cval);
    return a;
}
std::vector<array> sobels(array a, const std::vector<int> &modes, double cval) {
    object d = np().attr("array")(nb::make_tuple(-1., 0., 1.)),
           s = np().attr("array")(nb::make_tuple(1., 2., 1.));
    std::vector<array> result;
    for (int i = 0; i < a.ndim(); ++i) {
        std::vector<Pass> plan{{i, modes[i], d, true}};
        for (int j = 0; j < a.ndim(); ++j)
            if (i != j)
                plan.push_back({j, modes[j], s, false});
        result.push_back(apply(a, plan, cval));
    }
    return result;
}
std::vector<int> borders(object mode, int rank) {
    std::vector<int> codes;
    for (auto v : axes(mode, rank))
        codes.push_back(border(v));
    return codes;
}
object hessian(object image, object sigma, object mode, double cval, std::string order, object derivatives) {
    auto a = native(image_array(image));
    if (a.dtype().kind() == 'c')
        floating(a);
    if (order == "xy" && a.ndim() > 2)
        throw nb::value_error("order='xy' is only supported for 2D images.");
    if (order != "rc" && order != "xy")
        throw nb::value_error(("unrecognized order: " + order).c_str());
    if (derivatives.is_none())
        warn("use_gaussian_derivatives currently defaults to False, but will change to True in a future "
             "version. Please specify this argument explicitly to maintain the current behavior",
             PyExc_FutureWarning);
    bool gaussian = truth(derivatives);
    if (PyUnicode_Check(sigma.ptr()))
        np().attr("less")(np().attr("asarray")(sigma), 0.);
    auto sigmas = axes(sigma, int(a.ndim()));
    double trunc = gaussian ? 8 : 4;
    for (auto &v : sigmas) {
        if (gaussian) {
            if (real(v) <= 1)
                trunc = 100;
            v = nb::float_(1 / std::sqrt(2.)) * v;
        } else if (real(v) < 0)
            throw nb::value_error("Sigma values less than zero are not valid");
    }
    auto modes = borders(mode, int(a.ndim()));
    list plans;
    std::vector<std::vector<Pass>> operations;
    for (int i = 0; i < (gaussian ? a.ndim() : 1); ++i) {
        list passes;
        operations.emplace_back();
        for (int j = 0; j < a.ndim(); ++j)
            if (real(sigmas[j]) > 1e-15) {
                bool derivative = gaussian && i == j;
                object w = weights(sigmas[j], trunc, derivative);
                passes.append(nb::make_tuple(j, w, modes[j], derivative));
                operations.back().push_back({j, modes[j], w, derivative});
            }
        plans.append(passes);
    }
    if (!gaussian && std::any_of(a.shape(), a.shape() + a.ndim(), [](auto n) { return n < 2; }))
        throw nb::value_error("Shape of array too small to calculate a numerical gradient, at least "
                              "(edge_order + 1) elements are required.");
    object result = (a.ndim() > 5 || (!gaussian && a.ndim() < 2))
                        ? object(nb::none())
                        : core().attr("hessian_matrix")(a, plans, cval, gaussian, order == "xy");
    if (!result.is_none())
        return result;
    a = floating(a);
    list fields;
    object gradient;
    if (!gaussian)
        gradient = np().attr("gradient")(apply(a, operations[0], cval));
    for (int i = 0; i < a.ndim(); ++i) {
        int axis = order == "xy" ? int(a.ndim()) - 1 - i : i;
        auto first = gaussian ? object(apply(a, operations[axis], cval)) : at(gradient, axis);
        for (int j = i; j < a.ndim(); ++j) {
            int other = order == "xy" ? int(a.ndim()) - 1 - j : j;
            fields.append(gaussian ? object(apply(sb::as_array(first), operations[other], cval))
                                   : np().attr("gradient")(first, "axis"_a = other));
        }
    }
    return fields;
}
object tensor(object image, object sigma, object mode, double cval, std::string order) {
    auto a = image_array(image);
    if (order == "xy" && a.ndim() > 2)
        throw nb::value_error("Only \"rc\" order is supported for dim > 2.");
    if (order != "rc" && order != "xy")
        throw nb::value_error(("order " + order + " is invalid. Must be either \"rc\" or \"xy\"").c_str());
    if (a.dtype().kind() == 'c')
        floating(a);
    if (a.dtype().char_() == 'g') {
        if (a.itemsize() == 8)
            throw std::runtime_error("array type dtype('float64') not supported");
        a = contiguous(a, NPY_DOUBLE);
    }
    if (PyArray_Check(sigma.ptr()) && !sb::as_array(sigma).ndim())
        throw nb::type_error("iteration over a 0-d array");
    axes(sigma, int(a.ndim()), "sigma must have as many elements as image has axes");
    a = native(sb::as_array(a.attr("squeeze")()));
    if (!a.size())
        throw nb::value_error("The parameter `image` cannot be an empty array");
    if (a.ndim() < 2 || a.ndim() > 5)
        throw nb::value_error("The parameter `image` must be a 2-or-3-or-4-or-5-dimensional array");
    auto sigmas = axes(sigma, int(a.ndim()));
    auto modes = borders(mode, int(a.ndim()));
    list kernels, active;
    std::vector<Pass> plan;
    for (int j = 0; j < a.ndim(); ++j) {
        if (real(sigmas[j]) < 0)
            throw nb::value_error("Sigma values less than zero are not valid");
        if (real(sigmas[j]) <= 1e-15)
            continue;
        auto v = sigmas[j];
        auto w = weights(v, 4);
        if (!PyLong_CheckExact(v.ptr()) && !PyFloat_CheckExact(v.ptr())) {
            auto dt = sb::as_array(np().attr("asarray")(v)).dtype();
            bool overflow = (dt.num() == NPY_HALF && real(v) > 255.9) ||
                            ((dt.kind() == 'i' || dt.kind() == 'u') &&
                             real(v) * real(v) > real(np().attr("iinfo")(dt).attr("max")));
            if (overflow)
                for (int k = 1; k < a.ndim() * (a.ndim() + 1) / 2; ++k)
                    weights(v, 4);
        }
        kernels.append(w);
        active.append(j);
        plan.push_back({j, modes[j], w, false});
    }
    auto result = core().attr("structure_tensor")(a, kernels, active, modes, cval, order == "xy");
    if (!result.is_none() && nb::cast<std::string>(np().attr("geterr")()["under"]) == "ignore")
        return result;
    auto gradients = sobels(floating(a), modes, cval);
    if (order == "xy")
        std::reverse(gradients.begin(), gradients.end());
    list fields;
    for (size_t i = 0; i < gradients.size(); ++i)
        for (size_t j = i; j < gradients.size(); ++j)
            fields.append(apply(sb::as_array(gradients[i] * gradients[j]), plan, cval));
    return fields;
}
object matrix(object fields) {
    auto a = image_array(at(fields, 0));
    auto shape = object(a.attr("shape")) + nb::make_tuple(a.ndim(), a.ndim());
    auto out = np().attr("zeros")(shape, a.dtype());
    int k = 0;
    for (int i = 0; i < a.ndim(); ++i)
        for (int j = i; j < a.ndim(); ++j) {
            auto field = at(fields, k++);
            out[nb::make_tuple(nb::ellipsis(), i, j)] = field;
            out[nb::make_tuple(nb::ellipsis(), j, i)] = field;
        }
    return out;
}
object eigen(object fields) {
    auto n = np();
    auto result =
        core().attr("symmetric_eigenvalues")(fields, nb::cast<std::string>(n.attr("__version__"))[0] == '1');
    if (!result.is_none())
        return result;
    if (nb::len(fields) == 3) {
        auto a = at(fields, 0), b = at(fields, 1), c = at(fields, 2);
        auto out = n.attr("empty")(nb::make_tuple(2) + object(a.attr("shape")), a.attr("dtype"));
        out[all()] = (a + c) / nb::int_(2);
        auto half = (a - c) / nb::int_(2);
        auto radius = n.attr("sqrt")(n.attr("square")(b) + n.attr("square")(half));
        out[0] = n.attr("add")(at(out, 0), radius, "out"_a = at(out, 0).attr("reshape")(a.attr("shape")));
        out[1] = at(out, 1) - radius;
        return out;
    }
    auto sorted = n.attr("linalg").attr("eigvalsh")(matrix(fields));
    return n.attr("moveaxis")(sorted[nb::make_tuple(nb::ellipsis(), reverse())], -1, 0);
}
object determinant(object image, object sigma, object approximate) {
    auto a = native(image_array(image));
    if (a.ndim() == 2 && truth(approximate)) {
        if (a.dtype().kind() == 'c')
            floating(a);
        if (!PyLong_CheckExact(sigma.ptr()) && !PyFloat_CheckExact(sigma.ptr()) &&
            !nb::isinstance(sigma, np().attr("float64"))) {
            std::string name =
                nb::cast<std::string>(nb::borrow<object>((PyObject *)Py_TYPE(sigma.ptr())).attr("__name__"));
            throw nb::type_error(
                ("Invalid call to pythranized function `_hessian_matrix_det(float64[:, :], " + name +
                 ")'\nCandidates are:\n\n    - _hessian_matrix_det(float64[:,:], float)\n    - "
                 "_hessian_matrix_det(float64[:,:], int)\n")
                    .c_str());
        }
        auto size = nb::int_(nb::float_(3 * real(sigma)));
        auto out = core().attr("hessian_det_approx")(a, size);
        if (!out.is_none())
            return out;
        auto integral = floating(a).attr("cumsum")(0, "dtype"_a = "float64").attr("cumsum")(1);
        auto ii = sb::as_c_array<double>(integral);
        auto result = sb::alloc_c_array<double>({a.shape(0), a.shape(1)});
        detail::evaluate_hessian_det_integral(ii.data(), result.mutable_data(), a.shape(0), a.shape(1),
                                              nb::cast<int64_t>(size));
        return result;
    }
    auto fields = hessian(a, sigma, nb::str("constant"), 0, "rc", nb::bool_(false));
    auto result = core().attr("hessian_det_fields")(fields);
    return result.is_none() ? np().attr("linalg").attr("det")(matrix(fields)) : result;
}
object layout(object image, object value) {
    auto out = np().attr("zeros_like")(image, "dtype"_a = value.attr("dtype"));
    out[nb::ellipsis()] = value;
    return out;
}
object response(object image, object sigma, int method, object param) {
    auto fields = tensor(image, sigma, nb::str("constant"), 0, "rc");
    if (nb::len(fields) != 3)
        throw nb::value_error("too many values to unpack (expected 3)");
    auto a = at(fields, 0), b = at(fields, 1), c = at(fields, 2);
    bool wide = nb::cast<sb::dtype>(np().attr("result_type")(a, param)).num() == NPY_DOUBLE;
    auto n = np();
    auto result = nb::cast<std::string>(n.attr("geterr")()["under"]) == "ignore"
                      ? core().attr("corner_response")(fields, method, real(param), wide)
                      : object(nb::none());
    if (result.is_none()) {
        if (method == 2)
            return ((a + c) - n.attr("sqrt")(n.attr("square")(a - c) + nb::int_(4) * n.attr("square")(b))) /
                   nb::int_(2);
        auto det = a * c - (b * b), tr = a + c;
        if (method == 0)
            return det - param * (tr * tr);
        if (method == 1)
            return nb::int_(2) * det / (tr + param);
        auto w = np().attr("zeros_like")(image, "dtype"_a = a.attr("dtype")), q = w.attr("copy")();
        auto mask = np().attr("not_equal")(tr, 0);
        w[mask] = det[mask] / tr[mask];
        auto trm = tr[mask];
        q[mask] = nb::int_(4) * det[mask] / (trm * trm);
        return nb::make_tuple(w, q);
    }
    if (method == 3)
        return nb::make_tuple(layout(image, at(result, 0)), layout(image, at(result, 1)));
    return result;
}
object kitchen(object image, object mode, double cval) {
    auto a = native(image_array(image));
    if (a.ndim() != 2) {
        if (a.ndim() > 2)
            throw nb::value_error("too many values to unpack (expected 2)");
        throw nb::value_error(
            ("not enough values to unpack (expected 2, got " + std::to_string(a.ndim()) + ")").c_str());
    }
    if (a.dtype().kind() == 'c')
        throw nb::value_error("complex valued input is not supported");
    if (a.dtype().char_() == 'g') {
        if (a.itemsize() == 8)
            throw std::runtime_error("array type dtype('float64') not supported");
        a = contiguous(a, NPY_DOUBLE);
    }
    auto modes = borders(mode, 2);
    object result = core().attr("kitchen_rosenfeld")(a, modes, cval);
    if (result.is_none()) {
        if (a.dtype().kind() == 'c')
            floating(a);
        auto f = contiguous(a, a.dtype().kind() == 'f' && a.itemsize() <= 4 ? NPY_FLOAT : NPY_DOUBLE);
        auto d = sobels(f, modes, cval), dx = sobels(d[1], modes, cval), dy = sobels(d[0], modes, cval);
        auto x = d[1], y = d[0];
        auto num = dx[1] * (y * y) + dy[0] * (x * x) - nb::int_(2) * dx[0] * x * y;
        auto den = x * x + y * y, mask = np().attr("not_equal")(den, 0);
        result = np().attr("zeros_like")(f);
        result[mask] = num[mask] / den[mask];
    }
    return layout(image, result);
}
} // namespace
object gaussian_laplace(array a, object scales) {
    int rank = int(a.ndim());
    auto sigmas = axes(scales, rank);
    object lap;
    for (int i = 0; i < rank; ++i) {
        std::vector<Pass> plan;
        for (int j = 0; j < rank; ++j)
            if (real(sigmas[j]) > 1e-15) {
                auto w = weights(sigmas[j], 4);
                if (i == j) {
                    int radius = int(nb::len(w) / 2);
                    auto x = np().attr("arange")(-radius, radius + 1);
                    object variance = sigmas[j] * sigmas[j];
                    auto inverse = np().attr("ones")(1) / variance;
                    auto q = at(inverse, 0);
                    w = (x * x * (q * q) - q) * w;
                }
                plan.push_back({j, 0, w, false});
            }
        auto v = apply(a, plan, 0);
        lap = i ? lap + v : object(v);
    }
    return lap;
}
std::vector<array> image_derivatives(array image, int mode, double cval) {
    return sobels(image, std::vector<int>(image.ndim(), mode), cval);
}
void bind_tensors(nb::module_ &f) {
    auto none = nb::none();
    f.def("hessian_matrix", &hessian, "image"_a, "sigma"_a = 1, "mode"_a = "constant", "cval"_a = 0,
          "order"_a = "rc", "use_gaussian_derivatives"_a = none);
    f.def("hessian_matrix_det", &determinant, "image"_a, "sigma"_a = 1, "approximate"_a = true);
    f.def("hessian_matrix_eigvals", &eigen, "H_elems"_a);
    f.def("structure_tensor_eigenvalues", &eigen, "A_elems"_a);
    f.def("structure_tensor", &tensor, "image"_a, "sigma"_a = 1, "mode"_a = "constant", "cval"_a = 0,
          "order"_a = "rc");
    f.def(
        "shape_index",
        [](object im, object sigma, object mode, double cval) {
            auto fields = hessian(im, sigma, mode, cval, "rc", nb::bool_(false));
            auto out = core().attr("shape_index")(fields);
            if (!out.is_none())
                return out;
            auto eig = eigen(fields);
            if (nb::len(eig) != 2)
                throw nb::value_error("too many values to unpack (expected 2)");
            auto a = at(eig, 0), b = at(eig, 1);
            auto state = np().attr("errstate")("divide"_a = "ignore", "invalid"_a = "ignore");
            state.attr("__enter__")();
            try {
                out = nb::float_(2 / std::acos(-1.)) * np().attr("arctan")((b + a) / (b - a));
            } catch (...) {
                state.attr("__exit__")(nb::none(), nb::none(), nb::none());
                throw;
            }
            state.attr("__exit__")(nb::none(), nb::none(), nb::none());
            return out;
        },
        "image"_a, "sigma"_a = 1, "mode"_a = "constant", "cval"_a = 0);
    f.def(
        "corner_harris",
        [](object im, std::string method, object k, object eps, object sigma) {
            return response(im, sigma, method == "k" ? 0 : 1, method == "k" ? k : eps);
        },
        "image"_a, "method"_a = "k", "k"_a = .05, "eps"_a = 1e-6, "sigma"_a = 1);
    f.def(
        "corner_shi_tomasi", [](object im, object sigma) { return response(im, sigma, 2, nb::int_(0)); },
        "image"_a, "sigma"_a = 1);
    f.def(
        "corner_foerstner", [](object im, object sigma) { return response(im, sigma, 3, nb::int_(0)); },
        "image"_a, "sigma"_a = 1);
    f.def("corner_kitchen_rosenfeld", &kitchen, "image"_a, "mode"_a = "constant", "cval"_a = 0);
}
} // namespace slimcv::feature_api
