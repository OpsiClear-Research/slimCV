// Public orchestration for the SlimCV native API. Algorithm conventions follow
// scikit-image (BSD-3-Clause), see third_party/scikit-image-LICENSE.txt.
#include "bind_api_common.hpp"
#include "bind_pixel_type.hpp"
#include "slimcv/join_segmentations.hpp"
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <array>
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>

namespace slimcv::detail {
std::optional<JoinType> join_segmentations_into(const ComponentsView&, const ComponentsView&,
    const std::function<bool(JoinType, JoinType, std::uint64_t, std::uint64_t&, JoinParameters&)>& prepare,
    const std::function<void*(unsigned, JoinType, std::size_t)>& allocate);
}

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

struct ArrayMap {
    Obj keys, values, dense;
    int max_lines = 4;
    ArrayMap(Obj k, Obj v) : keys(k), values(v), dense(nb::none()) {}
    Obj size() const { return keys.attr("max")() + nb::int_(1); }
    Obj array(Obj dtype, Obj) const {
        auto output = np().attr("zeros")(size(), dtype.is_none() ? Obj(values.attr("dtype")) : dtype);
        return core().attr("consumer_dense_assign")(output, keys, values);
    }
    Obj lookup(Obj index) const {
        bool scalar = nb::cast<bool>(np().attr("isscalar")(index));
        if (PySlice_Check(index.ptr())) {
            Obj start = index.attr("start"), stop = index.attr("stop");
            index = core().attr("consumer_arange")(start.is_none() ? nb::int_(0) : start,
                                                   stop.is_none() ? size() : stop, index.attr("step"));
        } else
            index = np().attr("asarray")(index);
        if (scalar)
            index = index.attr("reshape")(1);
        if (b::as_array(index).dtype().num() == NPY_BOOL)
            index = core().attr("consumer_compact")(index)[0];
        auto out = core().attr("consumer_map")(index, keys, values);
        return scalar ? Obj(out[0]) : out;
    }
    std::string repr() const {
        return "ArrayMap(" + nb::cast<std::string>(nb::repr(keys)) + ", " +
               nb::cast<std::string>(nb::repr(values)) + ")";
    }
    std::string str() const {
        std::string result = "ArrayMap:";
        Py_ssize_t count = Py_ssize_t(nb::len(keys));
        auto append = [&](Py_ssize_t i) {
            result += "\n  " + nb::cast<std::string>(nb::str(Obj(keys[i]))) + " \xe2\x86\x92 " +
                      nb::cast<std::string>(nb::str(Obj(values[i])));
        };
        if (count <= max_lines + 1)
            for (Py_ssize_t i = 0; i < count; ++i)
                append(i);
        else {
            for (int i = 0; i < max_lines / 2; ++i)
                append(i);
            result += "\n  ...";
            for (Py_ssize_t i = count - (max_lines + 1) / 2; i < count; ++i)
                append(i);
        }
        return result;
    }
    void assign(Obj indices, Obj value) {
        if (dense.is_none())
            dense = array(nb::none(), nb::none());
        core().attr("consumer_scatter")(dense, indices, value);
        auto pair = core().attr("consumer_compact")(dense);
        keys = pair[0];
        values = pair[1];
    }
};
Obj relabel_sequential(Obj image, Py_ssize_t offset) {
    if (offset <= 0)
        throw nb::value_error("Offset must be strictly positive.");
    auto c = core();
    auto result = c.attr("components_relabel_sequential_fast")(image, offset);
    if (result.is_none()) {
        if (nb::cast<bool>(c.attr("consumer_min_negative")(image)))
            throw nb::value_error("Cannot relabel array that contains negative values.");
        std::string kind = nb::cast<std::string>(image.attr("dtype").attr("kind"));
        if (kind != "i" && kind != "u")
            throw nb::type_error("label_field must have an integer dtype");
        auto old = c.attr("consumer_unique")(image);
        bool zero = old[0].equal(nb::int_(0));
        auto last = nb::int_(offset) + nb::int_(nb::len(old)) - nb::int_(1 + int(zero));
        if (zero && nb::len(old) == 1)
            last = nb::int_(0);
        Obj dtype = image.attr("dtype"), required = np().attr("min_scalar_type")(last);
        if (dtype.attr("itemsize") < required.attr("itemsize") || last >= np().attr("iinfo")(dtype).attr("max"))
            dtype = required;
        auto values = c.attr("consumer_sequence")(nb::len(old), offset, zero, dtype);
        auto out = c.attr("consumer_empty")(image.attr("shape"), dtype);
        c.attr("consumer_map")(image, old, values, out, "relabel"_a = true);
        result = nb::make_tuple(out, old, values);
    }
    return nb::make_tuple(result[0], ArrayMap(result[1], result[2]), ArrayMap(result[2], result[1]));
}
Obj clear_border(Obj labels, Py_ssize_t buffer, Obj bg, Obj mask, Obj out) {
    auto c = core();
    auto dims = shape(labels);
    if (mask.is_none() && std::any_of(dims.begin(), dims.end(), [buffer](auto n) { return buffer >= n; }))
        throw nb::value_error("buffer size may not be greater than labels size");
    if (out.is_none() && mask.is_none() && bg.equal(nb::int_(0)) && buffer >= 0) {
        auto fast = c.attr("components_clear_border_fast")(labels, buffer);
        if (!fast.is_none())
            return fast;
    }
    if (out.is_none())
        out = c.attr("consumer_copy")(labels, nb::none(), false);
    Obj borders;
    if (mask.is_none()) {
        Shape starts, stops;
        for (auto n : dims) {
            auto tail = nb::slice(-nb::int_(buffer) - nb::int_(1), nb::none(), nb::none()).attr("indices")(n);
            auto head = nb::slice(nb::none(), nb::int_(buffer) + nb::int_(1), nb::none()).attr("indices")(n);
            starts.push_back(nb::cast<Py_ssize_t>(tail[0]));
            stops.push_back(nb::cast<Py_ssize_t>(head[1]));
        }
        borders = c.attr("consumer_border")(dims, stops, starts);
    } else {
        if (shape(mask) != dims)
            throw nb::type_error("exceptions must derive from BaseException");
        if (b::as_array(mask).dtype().num() != NPY_BOOL)
            throw nb::type_error("mask should be of type bool.");
        borders = np().attr("logical_not")(mask);
    }
    auto comp = c.attr("morphology").attr("label")(out, "background"_a = 0, "return_num"_a = true);
    return c.attr("consumer_clear")(c.attr("consumer_indices")(comp[0]), borders, comp[1], out, bg);
}
b::dtype ranked_dtype(const b::dtype& original, slimcv::JoinType type) {
    if ((original.kind() == 'i') == type.is_signed) return original;
    return b::dtype("u" + std::to_string(type.bytes));
}

Obj join_native(Obj left, Obj right, const Shape& dims, bool mappings, Obj& factor) {
    if (dims.empty() || !b::is_exact_ndarray(left) || !b::is_exact_ndarray(right)) return nb::none();
    const auto x = nb::borrow<b::array>(left), y = nb::borrow<b::array>(right);
    const auto eligible = [](const b::array& a) {
        const auto dt = a.dtype();
        // The original flattened-map adapter owns the read-only, swapped and
        // metadata-dependent protocols. Do not bypass its errors or descriptors.
        return a.size() && a.writeable() && PyTypeNum_ISINTEGER(dt.num()) &&
               b::is_native_byteorder(dt) && !b::has_metadata(dt);
    };
    if (!eligible(x) || !eligible(y)) return nb::none();
    const auto xd = x.dtype(), yd = y.dtype();
    const auto view = [](const b::array& a) {
        return slimcv::ComponentsView{a.data(), b::pixel_type(a.dtype()), false, false,
            {a.shape(), a.shape() + a.ndim()}, {a.strides(), a.strides() + a.ndim()}};
    };
    const auto xv = view(x), yv = view(y);
    const b::ViewRequirements requirements{.writeable = true, .match_strides = true, .match_data = true,
                                           .require_c_style = false, .require_aligned = false};
    const b::ValidatedView x_view(x, xd, "join input changed during allocation", requirements);
    const b::ValidatedView y_view(y, yd, "join input changed during allocation", requirements);
    b::dtype sum_dtype;
    std::array<b::array, 4> outputs;
    const auto n = np();
    const auto prepare = [&](slimcv::JoinType xt, slimcv::JoinType yt, std::uint64_t maximum,
                             std::uint64_t& multiplier, slimcv::JoinParameters& p) {
        nb::gil_scoped_acquire acquire;
        // Preserve the original NumPy scalar width, overflow warning, and
        // NumPy 1 vs 2 scalar/array promotion, without materializing relabels.
        factor = yd.attr("type")(nb::int_(maximum)) + n.attr("uint8")(1);
        if (factor <= nb::int_(0)) return false;
        const auto result_type = n.attr("result_type");
        const auto product = b::dtype::from_args(result_type(factor, b::array(ranked_dtype(xd, xt), 0)));
        sum_dtype = b::dtype::from_args(result_type(product, ranked_dtype(yd, yt)));
        const auto div = mappings ? b::dtype::from_args(result_type(b::array(sum_dtype, 0), factor)) : sum_dtype;
        if (!PyTypeNum_ISINTEGER(sum_dtype.num()) || !PyTypeNum_ISINTEGER(div.num())) return false;
        const auto type = [](const b::dtype& dt) -> slimcv::JoinType {
            return {static_cast<unsigned>(dt.itemsize()), dt.kind() == 'i'};
        };
        p = {type(product), type(sum_dtype), type(div), mappings};
        multiplier = nb::cast<std::uint64_t>(nb::int_(factor));
        return true;
    };
    const auto allocate = [&](unsigned field, slimcv::JoinType t, std::size_t size) -> void* {
        nb::gil_scoped_acquire acquire;
        const auto length = static_cast<Py_ssize_t>(size);
        if (field == 0) {
            outputs[0] = b::empty_c_array(sum_dtype, x_view.shape_data(), static_cast<int>(x_view.ndim()));
            x_view.validate();
            y_view.validate();
        } else {
            const auto dt = field == 1 ? ranked_dtype(sum_dtype, t) : field == 2 ? xd : yd;
            outputs[field] = b::empty_c_array(dt, &length, 1);
        }
        return outputs[field].mutable_data();
    };
    x_view.validate();
    y_view.validate();
    std::optional<slimcv::JoinType> result;
    {
        nb::gil_scoped_release release;
        result = slimcv::detail::join_segmentations_into(xv, yv, prepare, allocate);
    }
    if (!result) return nb::none();
    if (result->is_signed != (sum_dtype.kind() == 'i'))
        outputs[0].attr("dtype") = ranked_dtype(sum_dtype, *result);
    if (!mappings) return outputs[0];
    return nb::make_tuple(outputs[0], ArrayMap(outputs[1], outputs[2]), ArrayMap(outputs[1], outputs[3]));
}

Obj join_segmentations(Obj a, Obj b, bool mappings) {
    const auto dims = shape(a);
    if (dims != shape(b))
        throw nb::value_error(("Cannot join segmentations of different shape. s1.shape: " +
                               nb::cast<std::string>(nb::str(Obj(a.attr("shape")))) +
                               ", s2.shape: " + nb::cast<std::string>(nb::str(Obj(b.attr("shape")))))
                                  .c_str());
    Obj factor = nb::none();
    auto native = join_native(a, b, dims, mappings, factor);
    if (!native.is_none()) return native;
    auto x = relabel_sequential(a, 1), y = relabel_sequential(b, 1);
    if (factor.is_none()) factor = b.attr("max")() + np().attr("uint8")(1);
    const bool wrapped_factor = factor <= nb::int_(0);
    auto product = np().attr("result_type")(factor, x[0]);
    auto sum = np().attr("result_type")(product, y[0].attr("dtype"));
    auto encoded = wrapped_factor ? factor * Obj(x[0]) + Obj(y[0])
                                  : core().attr("join_encode")(x[0], y[0], nb::int_(factor), product, sum);
    auto joined = relabel_sequential(encoded, 1);
    if (!mappings)
        return joined[0];
    Obj keys = joined[2].attr("in_values"), vals = joined[2].attr("out_values");
    auto pair = wrapped_factor ? np().attr("divmod")(vals, factor)
                               : core().attr("join_divmod")(vals, nb::int_(factor), np().attr("result_type")(vals, factor));
    return nb::make_tuple(joined[0], ArrayMap(keys, x[2][pair[0]]), ArrayMap(keys, y[2][pair[1]]));
}
Obj checkerboard_level_set(Obj dims, long long size) {
    auto extents = nb::tuple(dims);
    if (size != 0)
        return core().attr("level_set_checkerboard")(extents, size, b::current_workers());
    auto n = np();
    auto parity = n.attr("bitwise_and")(n.attr("floor_divide")(n.attr("indices")(extents), size), 1);
    return n.attr("int8")(n.attr("bitwise_xor").attr("reduce")(parity, 0));
}
Obj disk_level_set(Shape dims, Obj center, Obj radius) {
    if (dims.empty())
        throw nb::value_error("min() arg is an empty sequence");
    if (center.is_none()) {
        Shape middle = dims;
        for (auto& n : middle)
            n /= 2;
        center = nb::tuple(nb::cast(middle));
    }
    if (radius.is_none())
        radius = nb::float_(*std::min_element(dims.begin(), dims.end()) * .375);
    Shape coords;
    if (nb::try_cast(center, coords)) {
        auto out = core().attr("level_set_disk")(nb::tuple(nb::cast(dims)), nb::tuple(nb::cast(coords)), radius,
                                                 b::current_workers());
        if (!out.is_none())
            return out;
    }
    auto grid = np().attr("indices")(dims).attr("T") - center;
    return np().attr("int8")(
        np().attr("less")(np().attr("sqrt")(np().attr("sum")(grid * grid, -1)).attr("T"), radius));
}
int mode_number(const std::string& mode) {
    return mode == "subpixel" ? 3 : mode == "outer" ? 2 : mode == "inner" ? 1 : 0;
}
struct Background {
    unsigned long long word;
    bool fits;
};
Background background(Obj value, b::array a) {
    if (!PyLong_Check(value.ptr()) && !PyFloat_Check(value.ptr()))
        return {0, false};
    if (PyFloat_Check(value.ptr()) && !std::isfinite(nb::cast<double>(value)))
        return {0, false};
    nb::int_ integer(value);
    auto kind = a.dtype().kind();
    Obj info = np().attr("iinfo")(kind == 'i' ? a.attr("dtype")
                                              : np().attr("dtype")("u" + std::to_string(a.itemsize())));
    bool fits = integer.equal(value) && integer >= info.attr("min") && integer <= info.attr("max");
    return {fits ? PyLong_AsUnsignedLongLongMask(integer.ptr()) : 0, fits};
}
Obj find_boundaries(Obj labels, int conn, const std::string& mode, Obj bg) {
    (void)labels.attr("dtype").ptr();
    if (!PyArray_CheckExact(labels.ptr()))
        unsupported("find_boundaries");
    auto a = b::as_array(labels);
    auto dims = shape(a);
    if (dims.empty() || dims.size() > 8 ||
        (!PyArray_ISINTEGER(reinterpret_cast<PyArrayObject*>(a.ptr())) && a.dtype().num() != NPY_BOOL))
        unsupported("find_boundaries");
    int selected = mode_number(mode);
    Obj out;
    if (selected == 3) {
        size_t count = 1;
        for (auto& n : dims) {
            if (n == 0)
                throw nb::value_error("negative dimensions are not allowed");
            if (n > (1 << 24) || size_t(2 * n - 1) > (1 << 24) / count)
                unsupported("find_boundaries output budget");
            n = 2 * n - 1;
            count *= n;
        }
        out = np().attr("empty")(dims, "?");
    } else {
        if (!a.size() || a.size() > (1 << 24))
            unsupported("find_boundaries");
        out = np().attr("empty_like")(a, "dtype"_a = "?");
    }
    auto [word, fits] = background(bg, a);
    if (!core()
             .attr("find_boundaries_into")(labels, out, std::clamp(conn, 1, int(dims.size())), selected, word,
                                           fits, 0)
             .is(nb::bool_(true)))
        unsupported("find_boundaries");
    return out;
}
Obj mark_boundaries(Obj image, Obj labels, Obj color, Obj outline, const std::string& mode, Obj bg) {
    auto c = core();
    auto workers = b::current_workers();
    int selected = mode_number(mode);
    auto input = b::as_array(image);
    if (input.dtype().kind() == 'c')
        throw nb::value_error("complex valued input is not supported");
    if (input.ndim() > 4 || input.dtype().num() == NPY_LONGDOUBLE)
        unsupported("mark_boundaries image");
    if (selected == 3) {
        int spatial = input.ndim() == 2 ? 2 : input.ndim() - 1;
        for (int d = 0; d < spatial; ++d)
            if (!input.shape(d)) {
                PyErr_SetString(PyExc_ZeroDivisionError, "division by zero");
                throw nb::python_error();
            }
    }
    auto out = c.attr("mark_boundaries_prepare")(input, selected == 3, true, workers);
    auto a = b::as_array(labels);
    auto [word, fits] = background(bg, a);
    if (a.dtype().kind() == 'f' && selected >= 2)
        throw nb::value_error("Invalid integer data type 'f'.");
    if (!PyArray_CheckExact(labels.ptr()) || !b::is_native_byteorder(a.dtype()))
        unsupported("mark label carrier/swapped partition");
    if (a.dtype().kind() == 'f' && selected == 1 && !bg.equal(nb::int_(0)))
        unsupported("mark float-inner nonzero background");
    if (a.itemsize() == 8 && selected == 2 && (!PyLong_Check(bg.ptr()) || !fits))
        unsupported("mark wide-outer scalar comparison metadata frontier");
    Obj mask;
    try {
        mask = c.attr("mark_boundaries_mask")(labels, selected, word, fits, workers);
    } catch (nb::python_error& e) {
        if (e.matches(PyExc_ValueError) && std::string(e.what()).find("frontier") != std::string::npos)
            unsupported("mark label comparison frontier");
        throw;
    }
    auto paint = [&](Obj region, Obj palette) {
        auto output_shape = shape(out), mask_shape = shape(region);
        if (mask_shape.size() >= output_shape.size() ||
            !std::equal(mask_shape.begin(), mask_shape.end(), output_shape.begin())) {
            // NumPy supplies the version-specific boolean indexing error.
            if (mask_shape == output_shape)
                unsupported("mark non-channel-bearing assignment");
            (void)out[region].ptr();
            throw nb::index_error("boundary mask does not match image shape");
        }
        auto values = c.attr("mark_boundaries_color")(palette, out.attr("dtype"));
        values = np().attr("require")(values, "dtype"_a = out.attr("dtype"),
                                      "requirements"_a = nb::make_tuple("C", "A"));
        c.attr("mark_boundaries_paint")(out, region, values);
    };
    if (!outline.is_none()) {
        if (shape(mask).size() != 2)
            throw nb::index_error("tuple index out of range");
        paint(c.attr("mark_boundaries_outline")(mask), outline);
    }
    paint(mask, color);
    return out;
}
Obj expand_labels(Obj image, double distance, Obj spacing) {
    auto labels = b::as_array(image);
    if (labels.ndim() < 1 || labels.ndim() > 4)
        throw nb::value_error("expand_labels requires a 1D to 4D label image");
    // Reject oversized views before materializing a strided label field.
    if (!labels.size() || labels.size() > 64 * 1024 * 1024 ||
        *std::max_element(labels.shape(), labels.shape() + labels.ndim()) > 65536)
        throw nb::value_error("expand_labels shape is outside the native domain");
    if (!b::is_aligned_c(labels))
        labels = b::prepare_aligned_c_array(labels, false);
    if (PyArray_Check(spacing.ptr()))
        b::check_array_storage_with_buffers(nb::borrow<b::array>(spacing));
    auto sampling = np().attr("broadcast_to")(spacing, labels.ndim()).attr("tolist")();
    return checked(core().attr("expand_labels_integer")(labels, distance, sampling), "expand_labels");
}
} // namespace
void bind_segmentation_algorithms(nb::module_&);
void bind_api_segmentation(nb::module_& m) {
    auto sub = m.def_submodule("segmentation");
    nb::class_<ArrayMap>(sub, "ArrayMap")
        .def(nb::init<Obj, Obj>(), "in_values"_a, "out_values"_a)
        .def_rw("in_values", &ArrayMap::keys)
        .def_rw("out_values", &ArrayMap::values)
        .def_prop_ro("dtype", [](ArrayMap& map) -> Obj { return map.values.attr("dtype"); })
        .def_rw("_max_str_lines", &ArrayMap::max_lines)
        .def("__str__", &ArrayMap::str)
        .def("__repr__", &ArrayMap::repr)
        .def("__len__", &ArrayMap::size)
        .def("__array__", &ArrayMap::array, "dtype"_a = nb::none(), "copy"_a = nb::none())
        .def("__getitem__", &ArrayMap::lookup)
        .def("__call__", &ArrayMap::lookup)
        .def("__setitem__", &ArrayMap::assign);
    sub.def("clear_border", &clear_border, "labels"_a, "buffer_size"_a = 0, "bgval"_a = 0,
            "mask"_a = nb::none(), nb::kw_only(), "out"_a = nb::none());
    sub.def("relabel_sequential", &relabel_sequential, "label_field"_a, "offset"_a = 1);
    sub.def("checkerboard_level_set", &checkerboard_level_set, "image_shape"_a, "square_size"_a = 5);
    sub.def("disk_level_set", &disk_level_set, "image_shape"_a, nb::kw_only(), "center"_a = nb::none(),
            "radius"_a = nb::none());
    sub.def("find_boundaries", &find_boundaries, "label_img"_a, "connectivity"_a = 1, "mode"_a = "thick",
            "background"_a = 0);
    sub.def("join_segmentations", &join_segmentations, "s1"_a, "s2"_a, "return_mapping"_a = false);
    sub.def("mark_boundaries", &mark_boundaries, "image"_a, "label_img"_a, "color"_a = nb::make_tuple(1, 1, 0),
            "outline_color"_a = nb::none(), "mode"_a = "outer", "background_label"_a = 0);
    sub.def("expand_labels", &expand_labels, "label_image"_a, "distance"_a = 1, "spacing"_a = 1);
    for (auto name : {"flood", "flood_fill"})
        sub.attr(name) = m.attr("morphology").attr(name);
    bind_segmentation_algorithms(sub);
    sub.attr("__all__") = nb::cast(std::vector<std::string>{"clear_border",
                                                            "relabel_sequential",
                                                            "checkerboard_level_set",
                                                            "disk_level_set",
                                                            "find_boundaries",
                                                            "join_segmentations",
                                                            "mark_boundaries",
                                                            "expand_labels",
                                                            "flood",
                                                            "flood_fill",
                                                            "active_contour",
                                                            "chan_vese",
                                                            "felzenszwalb",
                                                            "inverse_gaussian_gradient",
                                                            "morphological_chan_vese",
                                                            "morphological_geodesic_active_contour",
                                                            "quickshift",
                                                            "random_walker",
                                                            "slic",
                                                            "watershed"});
}
