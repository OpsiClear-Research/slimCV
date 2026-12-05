#include <slimcv/polygon_perimeter.hpp>

#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/array.h>

#include <cstring>
#include <type_traits>

namespace nb = nanobind;
namespace slimcv::bindings {
namespace {

using Int = std::intptr_t;
constexpr long long limit = 1LL << 26;

bool builtin_integer(nb::handle value, Int& output) {
    if (!PyLong_CheckExact(value.ptr())) return false;
    int overflow = 0;
    const auto integer = PyLong_AsLongLongAndOverflow(value.ptr(), &overflow);
    if (PyErr_Occurred()) throw nb::python_error();
    if (overflow || integer < -limit || integer > limit) return false;
    output = static_cast<Int>(integer);
    return true;
}

template<class T>
bool read_array(const slimcv::bindings::array& array, std::vector<double>& output) {
    const auto* data = static_cast<const char*>(array.data());
    const auto stride = array.strides(0);
    for (std::size_t i = 0; i < output.size(); ++i) {
        T value;
        std::memcpy(&value, data + static_cast<std::ptrdiff_t>(i) * stride, sizeof(T));
        if constexpr (std::is_integral_v<T>) {
            if constexpr (std::is_signed_v<T>) {
                if (value < -limit || value > limit) return false;
            } else if (value > static_cast<unsigned long long>(limit)) {
                return false;
            }
        }
        output[i] = static_cast<double>(value);
    }
    return true;
}

bool sequence(nb::handle value) {
    return PyTuple_CheckExact(value.ptr()) || PyList_CheckExact(value.ptr());
}

nb::handle sequence_item(nb::handle value, Py_ssize_t i) {
    return PyTuple_CheckExact(value.ptr()) ? PyTuple_GET_ITEM(value.ptr(), i) : PyList_GET_ITEM(value.ptr(), i);
}

} // namespace

bool read_perimeter_vector(nb::handle value, std::vector<double>& output, bool rectangle) {
    if (sequence(value)) {
        const auto n = PySequence_Size(value.ptr());
        if (rectangle ? n != 2 : n > 4096) return false;
        output.resize(static_cast<std::size_t>(n));
        for (Py_ssize_t i = 0; i < n; ++i) {
            const auto item = sequence_item(value, i);
            if (!rectangle && PyFloat_CheckExact(item.ptr())) {
                output[i] = PyFloat_AS_DOUBLE(item.ptr());
            } else {
                Int integer;
                if (!builtin_integer(item, integer)) return false;
                output[i] = static_cast<double>(integer);
            }
        }
        return true;
    }

    if (!slimcv::bindings::is_exact_ndarray(value)) return false;
    const auto array = nb::borrow<slimcv::bindings::array>(value);
    if (array.ndim() != 1 || !(array.flags() & slimcv::bindings::array::c_style) || !array.writeable()
        || (rectangle ? array.size() != 2 : array.size() > 4096)) return false;
    const auto dtype = array.dtype();
    if (slimcv::bindings::has_metadata(dtype) || !slimcv::bindings::is_native_byteorder(dtype)) return false;
    check_array_storage(array);
    output.resize(static_cast<std::size_t>(array.size()));
    const auto kind = dtype.kind();
    const auto bytes = dtype.itemsize();
    // Array extents use NumPy integer addition. Restrict to intp so every
    // accepted pair and sum represent the same values as the literal source.
    if (rectangle) return kind == 'i' && bytes == sizeof(Int) && read_array<Int>(array, output);
    if (kind == 'i') {
        if (bytes == 1) return read_array<std::int8_t>(array, output);
        if (bytes == 2) return read_array<std::int16_t>(array, output);
        if (bytes == 4) return read_array<std::int32_t>(array, output);
        if (bytes == 8) return read_array<std::int64_t>(array, output);
    } else if (kind == 'u') {
        if (bytes == 1) return read_array<std::uint8_t>(array, output);
        if (bytes == 2) return read_array<std::uint16_t>(array, output);
        if (bytes == 4) return read_array<std::uint32_t>(array, output);
        if (bytes == 8) return read_array<std::uint64_t>(array, output);
    } else if (kind == 'f') {
        if (bytes == 4 && dtype.char_() == 'f') return read_array<float>(array, output);
        if (bytes == 8 && dtype.char_() == 'd') return read_array<double>(array, output);
    }
    return false;
}

bool read_perimeter_shape(nb::handle value, detail::PerimeterShape& output) {
    if (value.is_none()) return true;
    if (!sequence(value) || PySequence_Size(value.ptr()) < 2) return false;
    std::array<Int, 2> shape;
    if (!builtin_integer(sequence_item(value, 0), shape[0]) || !builtin_integer(sequence_item(value, 1), shape[1]))
        return false;
    output = shape;
    return true;
}

nb::object perimeter_result(detail::PerimeterStatus status, const detail::PerimeterCoordinates& output) {
    if (status == detail::PerimeterStatus::outside_domain) return nb::none();
    if (status == detail::PerimeterStatus::no_polygon) throw nb::index_error("list index out of range");
    const auto count = static_cast<Py_ssize_t>(output.rows.size());
    const Py_ssize_t stride = count ? sizeof(Int) : 0;
    const std::array<Py_ssize_t, 1> shape{count}, strides{stride};
    slimcv::bindings::array rows(slimcv::bindings::dtype::of<Int>(), shape, strides);
    slimcv::bindings::array columns(slimcv::bindings::dtype::of<Int>(), shape, strides);
    if (count) {
        std::memcpy(rows.mutable_data(), output.rows.data(), count * sizeof(Int));
        std::memcpy(columns.mutable_data(), output.columns.data(), count * sizeof(Int));
    }
    return nb::make_tuple(rows, columns);
}

} // namespace slimcv::bindings

void bind_polygon_perimeter(nb::module_& module) {
    using namespace slimcv;
    module.def("polygon_perimeter", [](nb::handle r, nb::handle c, nb::handle dimensions, bool clip) -> nb::object {
        if (clip && dimensions.is_none()) throw nb::value_error("Must specify clipping shape");
        detail::PerimeterShape shape;
        std::vector<double> rows, columns;
        if (!bindings::read_perimeter_shape(dimensions, shape) ||
            !bindings::read_perimeter_vector(r, rows, false) || !bindings::read_perimeter_vector(c, columns, false))
            return nb::none();
        if (!clip && (rows.empty() || columns.empty()))
            throw nb::value_error("zero-size array to reduction operation minimum which has no identity");
        if (rows.size() != columns.size()) return nb::none();
        std::vector<detail::PerimeterVertex> vertices;
        vertices.reserve(rows.size());
        for (std::size_t i = 0; i < rows.size(); ++i) vertices.push_back({rows[i], columns[i]});
        detail::PerimeterCoordinates output;
        detail::PerimeterStatus status;
        {
            nb::gil_scoped_release release;
            status = detail::polygon_perimeter(vertices, shape, clip, output);
        }
        return bindings::perimeter_result(status, output);
    }, nb::arg("r"), nb::arg("c"), nb::arg("shape").none(), nb::arg("clip").noconvert());
}
