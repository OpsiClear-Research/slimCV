#include "bind_api_feature.hpp"
#include <array>

namespace slimcv::feature_api {
namespace {
const std::array<std::string, 5> families = {"type-2-x", "type-2-y", "type-3-x", "type-3-y", "type-4"};
const char *kinds[] = {"two_x", "two_y", "three_x", "three_y", "four"};
int family(object name) {
    auto s = nb::cast<std::string>(name);
    auto i = std::find(families.begin(), families.end(), s);
    if (i == families.end())
        throw nb::value_error(
            ("The given feature type is unknown. Got " + s +
             " instead of one of ('type-2-x', 'type-2-y', 'type-3-x', 'type-3-y', 'type-4').")
                .c_str());
    return int(i - families.begin());
}
std::pair<list, list> selection(object types) {
    list selected, names;
    auto append = [&](const std::string &s) {
        auto name = nb::cast(s);
        names.append(name);
        selected.append(core().attr("_HaarKind").attr(kinds[family(name)]));
    };
    if (types.is_none())
        for (auto &s : families)
            append(s);
    else if (PyUnicode_Check(types.ptr()))
        append(nb::cast<std::string>(types));
    else
        for (auto v : types)
            append(nb::cast<std::string>(v));
    return {selected, names};
}
void dimensions(Py_ssize_t &w, Py_ssize_t &h) {
    if (w >= INT_MAX || h >= INT_MAX)
        throw std::overflow_error("Haar image dimensions exceed native coordinate representation");
    w = std::max<Py_ssize_t>(0, w);
    h = std::max<Py_ssize_t>(0, h);
}
object haar_coords(Py_ssize_t w, Py_ssize_t h, object types) {
    auto [selected, names] = selection(types);
    if (!nb::len(names))
        throw nb::value_error("not enough values to unpack (expected 2, got 0)");
    dimensions(w, h);
    return core().attr("haar_coordinates")(w, h, selected, nb::tuple(names));
}
object haar(object image, Py_ssize_t r, Py_ssize_t c, Py_ssize_t w, Py_ssize_t h, object types,
            object coords) {
    dimensions(w, h);
    if (!sb::is_exact_ndarray(image))
        throw nb::type_error("Haar integral image must be a plain NumPy ndarray");
    auto a = image_array(image);
    if (a.ndim() != 2)
        throw nb::value_error(
            ("Buffer has wrong number of dimensions (expected 2, got " + std::to_string(a.ndim()) + ")")
                .c_str());
    if (!sb::is_native_byteorder(a.dtype()))
        throw nb::value_error("Big-endian buffer not supported on little-endian compiler");
    if (a.dtype().kind() == 'f' && a.itemsize() != 4 && a.itemsize() != 8)
        throw nb::type_error("No matching signature found");
    auto view =
        sb::as_array(a[nb::make_tuple(nb::slice(nb::int_(r), nb::int_(r) + nb::int_(h), nb::none()),
                                      nb::slice(nb::int_(c), nb::int_(c) + nb::int_(w), nb::none()))]);
    if (!sb::is_aligned(view))
        view = sb::as_array(view.attr("copy")());
    if (coords.is_none()) {
        auto [selected, names] = selection(types);
        bool fits = false;
        for (auto v : names) {
            const int tx[] = {2, 1, 3, 1, 2}, ty[] = {1, 2, 1, 3, 2};
            int k = family(nb::borrow<object>(v));
            fits |= w >= tx[k] && h >= ty[k];
        }
        if (!fits)
            throw nb::value_error("need at least one array to concatenate");
        if (view.shape(0) != h || view.shape(1) != w)
            throw nb::value_error("Haar window lies outside the integral image ROI");
        return core().attr("haar_generated_values")(view, selected);
    }
    auto boxes = image_array(coords), names = image_array(types);
    if (nb::len(boxes) != nb::len(names))
        throw nb::value_error("Inconsistent size between feature coordinatesand feature types.");
    list selected, rows;
    for (Py_ssize_t i = 0; i < Py_ssize_t(nb::len(names)); ++i) {
        auto name = at(names, i);
        if (std::find(families.begin(), families.end(), nb::cast<std::string>(name)) == families.end())
            continue;
        int k = family(name);
        if (Py_ssize_t(nb::len(selected)) != i)
            throw nb::index_error("index is out of bounds for axis 0");
        selected.append(core().attr("_HaarKind").attr(kinds[k]));
        list rects;
        auto rect = at(boxes, i);
        int blocks = k == 4 ? 4 : k < 2 ? 2 : 3;
        if (nb::len(rect) < size_t(blocks))
            throw nb::value_error("Haar feature has too few rectangles");
        for (int j = 0; j < blocks; ++j) {
            auto box = at(rect, j), lo = at(box, 0), hi = at(box, 1);
            rects.append(nb::make_tuple(at(lo, 0), at(lo, 1), at(hi, 0), at(hi, 1)));
        }
        rows.append(rects);
    }
    if (!nb::len(rows))
        throw nb::value_error("not enough values to unpack (expected 2, got 0)");
    return core().attr("haar_selected_values")(view, selected, rows);
}
object draw_haar(object im, Py_ssize_t r, Py_ssize_t c, object, object, object coords, object pos, object neg,
                 double alpha, object count, object seed) {
    auto a = image_array(im);
    auto n = np(), cmod = core();
    if (PyArray_Check(coords.ptr()))
        image_array(coords);
    auto rng = n.attr("random").attr("default_rng")(seed);
    auto positive = n.attr("asarray")(pos, "float64"), negative = n.attr("asarray")(neg, "float64");
    auto bounded = [](object color) {
        if (!color.attr("shape").equal(nb::make_tuple(3)))
            return false;
        for (auto element : color) {
            double v = real(element);
            if (v != 0 && !(std::abs(v) >= std::ldexp(1., -24) && std::abs(v) <= 8))
                return false;
        }
        return true;
    };
    if ((alpha == 0 || alpha == 1 || (alpha >= .25 && alpha <= .75)) && bounded(positive) &&
        bounded(negative) && (count.is_none() || PyArray_Check(coords.ptr()))) {
        auto prep = cmod.attr("_prepare_haar_drawing")(a, r, c, coords);
        if (!prep.is_none()) {
            auto indices = count.is_none()
                               ? object(nb::none())
                               : rng.attr("choice")(nb::len(coords), "size"_a = count, "replace"_a = false);
            return cmod.attr("_draw_haar_prepared")(prep, indices, positive.attr("tolist")(),
                                                    negative.attr("tolist")(), alpha);
        }
    }
    object selected =
        count.is_none() ? coords : rng.attr("choice")(coords, "size"_a = count, "replace"_a = false);
    auto source = a.ndim() < 3 ? cmod.attr("color").attr("gray2rgb")(a) : n.attr("copy")(a);
    object out = floating(image_array(source));
    for (auto feature : selected) {
        int i = 0;
        for (auto rect : feature) {
            auto lo = at(rect, 0), hi = at(rect, 1);
            auto box = cmod.attr("draw").attr("rectangle")(
                nb::make_tuple(nb::int_(r) + at(lo, 0), nb::int_(c) + at(lo, 1)),
                nb::make_tuple(nb::int_(r) + at(hi, 0), nb::int_(c) + at(hi, 1)));
            auto index = nb::make_tuple(at(box, 0), at(box, 1));
            out[index] =
                nb::float_(1 - alpha) * out[index] + nb::float_(alpha) * (i++ % 2 ? positive : negative);
        }
    }
    return out;
}
void lbp_errors(int flags, const std::string &operation) {
    auto n = np();
    auto policy = n.attr("geterr")(), handler = n.attr("geterrcall")();
    constexpr const char *names[]{"divide", "over", "under", "invalid"};
    constexpr const char *labels[]{"divide by zero", "overflow", "underflow", "invalid value"};
    for (int i = 0; i < 4; ++i)
        if (flags & (1 << i)) {
            auto action = nb::cast<std::string>(policy[names[i]]);
            std::string message = std::string(labels[i]) + " encountered in " + operation;
            if (action == "warn")
                warn(message.c_str(), PyExc_RuntimeWarning);
            else if (action == "raise") {
                PyErr_SetString(PyExc_FloatingPointError, message.c_str());
                throw nb::python_error();
            } else if (action == "print")
                nb::print(("Warning: " + message).c_str());
            else if (action == "call" || action == "log") {
                if (handler.is_none()) {
                    std::string error = action == "call"
                                            ? std::string("python callback specified for ") + labels[i] +
                                                  " (in  " + operation + ") but no function found."
                                            : std::string("log specified for ") + labels[i] + " (in " +
                                                  operation + ") but no object with write method found.";
                    PyErr_SetString(PyExc_NameError, error.c_str());
                    throw nb::python_error();
                }
                if (action == "call")
                    handler(labels[i], flags);
                else
                    handler.attr("write")("Warning: " + message + "\n");
            }
        }
}
object draw_lbp(object im, object r, object c, object w, object h, object code, object greater, object less,
                object alpha) {
    auto n = np();
    auto g = n.attr("asarray")(greater, "float64"), l = n.attr("asarray")(less, "float64");
    auto a = image_array(im);
    bool bounded = sb::is_exact_ndarray(im) && !sb::has_metadata(a.dtype()) &&
                   sb::is_native_byteorder(a.dtype()) &&
                   (a.ndim() == 2 || (a.ndim() == 3 && a.shape(2) == 3)) && PyFloat_CheckExact(alpha.ptr()) &&
                   PyLong_CheckExact(code.ptr()) &&
                   (PyList_CheckExact(greater.ptr()) || PyTuple_CheckExact(greater.ptr())) &&
                   (PyList_CheckExact(less.ptr()) || PyTuple_CheckExact(less.ptr())) &&
                   g.attr("shape").equal(nb::make_tuple(3)) && l.attr("shape").equal(nb::make_tuple(3)) &&
                   (a.dtype().num() != NPY_FLOAT || (real(alpha) >= -1 && real(alpha) <= 2));
    for (auto value : {r, c, w, h})
        bounded = bounded && PyLong_CheckExact(value.ptr()) && real(value) >= -std::ldexp(1., 60) &&
                  real(value) < std::ldexp(1., 60);
    bool copied = bounded && a.ndim() == 3 && (a.dtype().num() == NPY_FLOAT || a.dtype().num() == NPY_DOUBLE);
    object out = copied ? n.attr("copy")(a) : core().attr("_lbp_prepare")(a);
    if (a.ndim() >= 3 && !copied) {
        auto copy =
            n.attr("empty_like")(a, "dtype"_a = out.attr("dtype"), "order"_a = "K", "subok"_a = false);
        core().attr("_lbp_assign")(copy, out);
        out = copy;
    }
    if (bounded && (image_array(out).itemsize() == 4 || image_array(out).itemsize() == 8)) {
        auto complement = nb::int_(1) - alpha;
        core().attr("_lbp_apply")(out, r, c, w, h, code & nb::int_(255), g, l, alpha, complement,
                                  nb::cast<int>(n.attr("result_type")(complement, out).attr("itemsize")) == 4,
                                  copied, nb::cpp_function(&lbp_errors));
        return out;
    }
    for (auto size : {h, w}) {
        auto kind = image_array(size).dtype().kind();
        if (kind != 'b' && kind != 'i' && kind != 'u') {
            auto offset = n.attr("ones")(1, "intp");
            n.attr("multiply")(offset, size, "out"_a = offset);
        }
    }
    auto binary = [&](object lhs, object rhs, bool add) {
        auto dtype = n.attr("result_type")(lhs, rhs);
        auto left = image_array(lhs), right = image_array(rhs);
        if (left.dtype().kind() != 'f')
            left = image_array(n.attr("asarray")(lhs, dtype));
        if (right.dtype().kind() != 'f')
            right = image_array(n.attr("asarray")(rhs, dtype));
        auto shape = n.attr("broadcast_shapes")(left.attr("shape"), right.attr("shape"));
        auto result = core().attr("_lbp_binary")(left, right, shape, dtype, add);
        lbp_errors(nb::cast<int>(at(result, 1)), add ? "add" : "multiply");
        return at(result, 0);
    };
    auto central_r = r + h, central_c = c + w;
    const int dy[]{-1, -1, -1, 0, 1, 1, 1, 0}, dx[]{-1, 0, 1, 1, 1, 0, -1, -1};
    for (int i = 0; i < 8; ++i) {
        auto y = central_r + nb::int_(dy[i]) * h, x = central_c + nb::int_(dx[i]) * w;
        auto color = truth(code & nb::int_(1 << (7 - i))) ? g : l;
        auto complement = nb::int_(1) - alpha;
        object patch = out[nb::make_tuple(nb::slice(y, y + h, nb::none()), nb::slice(x, x + w, nb::none()))];
        auto first = binary(complement, patch, false);
        auto second =
            (PyFloat_CheckExact(alpha.ptr()) || PyLong_CheckExact(alpha.ptr()) || PyBool_Check(alpha.ptr()) ||
             PyArray_Check(alpha.ptr()) || PyArray_CheckScalar(alpha.ptr()))
                ? binary(alpha, color, false)
                : alpha * color;
        auto result = binary(first, second, true);
        if (!result.attr("shape").equal(patch.attr("shape")))
            result = n.attr("broadcast_to")(result, patch.attr("shape"));
        core().attr("_lbp_assign")(patch, result);
    }
    return out;
}
object glcm(object image, object distances, object angles, object levels, bool symmetric, bool normed) {
    auto a = image_array(image), d = image_array(distances), t = image_array(angles);
    rank(a, 2);
    rank(d, 1, "distances");
    rank(t, 1, "angles");
    if (a.dtype().kind() == 'f')
        throw nb::value_error(
            "Float images are not supported by graycomatrix. Convert the image to an unsigned integer type.");
    if (levels.is_none() && a.dtype().num() != NPY_UINT8 && a.dtype().num() != NPY_INT8)
        throw nb::value_error("The levels argument is required for data types other than uint8. The "
                              "resulting matrix will be at least levels ** 2 in size.");
    if (a.dtype().kind() == 'i' && real(a.attr("min")()) < 0)
        throw nb::value_error("Negative-valued images are not supported.");
    if (levels.is_none())
        levels = nb::int_(256);
    if (real(a.attr("max")()) >= real(levels))
        throw nb::value_error(
            "The maximum grayscale value in the image should be smaller than the number of levels.");
    if (!sb::is_native_byteorder(a.dtype()))
        throw nb::value_error("Big-endian buffer not supported on little-endian compiler");
    if (!(a.flags() & NPY_ARRAY_C_CONTIGUOUS) && !truth(core().attr("graycomatrix_can_borrow")(a)))
        a = contiguous(a, a.dtype().num());
    if (!a.writeable())
        throw nb::value_error("buffer source array is read-only");
    return core().attr("graycomatrix_apply")(a, contiguous(d, NPY_DOUBLE), contiguous(t, NPY_DOUBLE), levels,
                                             symmetric, normed, sb::current_workers());
}
void policy(std::string op, int flags) {
    auto n = np();
    if (op == "log" || op == "sqrt")
        n.attr(op.c_str())(n.attr("array")(nb::make_tuple(-1.)));
    else {
        list a, b;
        if (flags & 2) {
            a.append(1.);
            b.append(0.);
        }
        if (flags & 4) {
            a.append(std::numeric_limits<double>::max());
            b.append(.5);
        }
        if (flags & 8) {
            a.append(std::numeric_limits<double>::min());
            b.append(std::numeric_limits<double>::max());
        }
        if (flags & 1) {
            a.append(0.);
            b.append(0.);
        }
        n.attr("divide")(a, b);
    }
}
} // namespace
void bind_texture(nb::module_ &f) {
    auto none = nb::none();
    f.def("graycomatrix", &glcm, "image"_a, "distances"_a, "angles"_a, "levels"_a = none,
          "symmetric"_a = false, "normed"_a = false);
    f.def(
        "graycoprops",
        [](object P, std::string prop) {
            auto a = image_array(P);
            rank(a, 4, "P");
            if (a.shape(0) != a.shape(1))
                throw nb::value_error("num_level and num_level2 must be equal.");
            bool borrow =
                a.dtype().num() == NPY_UINT32 && sb::is_native_byteorder(a.dtype()) &&
                !sb::has_metadata(a.dtype()) &&
                (((a.flags() & NPY_ARRAY_C_CONTIGUOUS) && truth(core().attr("graycomatrix_can_borrow")(a))) ||
                 ((a.flags() & NPY_ARRAY_F_CONTIGUOUS) && (a.flags() & NPY_ARRAY_OWNDATA) &&
                  (prop == "ASM" || prop == "energy" || prop == "correlation")));
            if (!borrow)
                a = sb::as_array(a.attr("astype")("float64"));
            return core().attr("graycoprops_apply")(a, prop, sb::current_workers(),
                                                    nb::cpp_function(&policy));
        },
        "P"_a, "prop"_a = "contrast");
    f.def("haar_like_feature_coord", &haar_coords, "width"_a, "height"_a, "feature_type"_a = none);
    f.def("haar_like_feature", &haar, "int_image"_a, "r"_a, "c"_a, "width"_a, "height"_a,
          "feature_type"_a = none, "feature_coord"_a = none);
    f.def("draw_haar_like_feature", &draw_haar, "image"_a, "r"_a, "c"_a, "width"_a, "height"_a,
          "feature_coord"_a, "color_positive_block"_a = nb::make_tuple(1., 0., 0.),
          "color_negative_block"_a = nb::make_tuple(0., 1., 0.), "alpha"_a = .5, "max_n_features"_a = none,
          "rng"_a = none);
    f.def("draw_multiblock_lbp", &draw_lbp, "image"_a, "r"_a, "c"_a, "width"_a, "height"_a, "lbp_code"_a = 0,
          "color_greater_block"_a = nb::make_tuple(1, 1, 1),
          "color_less_block"_a = nb::make_tuple(0, .69, .96), "alpha"_a = .5);
}
} // namespace slimcv::feature_api
