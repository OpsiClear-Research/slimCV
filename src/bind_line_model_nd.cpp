#include "slimcv/line_model_nd.hpp"
#include "bind_helpers.hpp"

#include <array>
#include <cstdint>
#include <cstring>

#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>

namespace nb = nanobind;
namespace {

bool packed_own_float64(const slimcv::bindings::array& data) {
    if (!data.owndata() || !(data.flags() & slimcv::bindings::array::c_style) ||
        reinterpret_cast<std::uintptr_t>(data.data()) % alignof(double) != 0)
        return false;
    const auto dtype = data.dtype();
    return dtype.is(slimcv::bindings::dtype::of<double>()) ||
           (dtype.equal(slimcv::bindings::dtype::of<double>()) && dtype.char_() == 'd' &&
            slimcv::bindings::is_native_byteorder(dtype) &&
            !slimcv::bindings::has_metadata(dtype));
}

template<std::size_t dimensions, auto predict>
nb::object bind_predict(nb::handle x, nb::handle origin, nb::handle direction, std::size_t axis) {
    const auto ndarray = &PyArray_Type;
    if (Py_TYPE(x.ptr()) != ndarray || Py_TYPE(origin.ptr()) != ndarray ||
        Py_TYPE(direction.ptr()) != ndarray || axis >= dimensions)
        return nb::none();
    const auto values = nb::borrow<slimcv::bindings::array>(x);
    const auto center = nb::borrow<slimcv::bindings::array>(origin);
    const auto vector = nb::borrow<slimcv::bindings::array>(direction);
    constexpr auto size = static_cast<Py_ssize_t>(dimensions);
    if (values.ndim() != 1 || values.size() < 128 || values.size() > 65536 ||
        center.ndim() != 1 || center.size() != size || vector.ndim() != 1 ||
        vector.size() != size || !packed_own_float64(values) ||
        !packed_own_float64(center) || !packed_own_float64(vector))
        return nb::none();

    const auto count = values.size();
    slimcv::bindings::array_t<double> output(slimcv::bindings::array::ShapeContainer{count, size});
    if (values.ndim() != 1 || values.size() != count ||
        center.ndim() != 1 || center.size() != size ||
        vector.ndim() != 1 || vector.size() != size ||
        !packed_own_float64(values) || !packed_own_float64(center) || !packed_own_float64(vector))
        return nb::none();
    const auto* values_ptr = static_cast<const double*>(values.data());
    const auto values_size = static_cast<std::size_t>(values.size());
    const auto* center_ptr = static_cast<const double*>(center.data());
    const auto* vector_ptr = static_cast<const double*>(vector.data());
    auto* result = output.mutable_data();
    bool done;
    {
        nb::gil_scoped_release release;
        done = predict(values_ptr, values_size, center_ptr, vector_ptr, axis, result);
    }
    if (!done)
        return nb::none();
    return output;
}

} // namespace

void bind_line_model_nd(nb::module_& module) {
    module.def("line_model_nd_two_point", [](nb::handle value) -> nb::object {
        if (Py_TYPE(value.ptr()) != &PyArray_Type) return nb::none();
        const auto data = nb::borrow<slimcv::bindings::array>(value);
        if (data.ndim() != 2 || data.shape(0) != 2 ||
            (data.shape(1) != 2 && data.shape(1) != 3) ||
            !packed_own_float64(data))
            return nb::none();

        std::array<double, 3> center, delta;
        const auto axes = data.shape(1);
        const auto* data_ptr = static_cast<const double*>(data.data());
        bool done;
        {
            nb::gil_scoped_release release;
            done = slimcv::line_model_nd_two_point(data_ptr, static_cast<std::size_t>(axes),
                                                      center.data(), delta.data());
        }
        if (!done) return nb::none();
        slimcv::bindings::array_t<double> origin(axes), direction(axes);
        const auto bytes = static_cast<std::size_t>(axes) * sizeof(double);
        std::memcpy(origin.mutable_data(), center.data(), bytes);
        std::memcpy(direction.mutable_data(), delta.data(), bytes);
        return nb::make_tuple(origin, direction);
    });
    module.def("line_model_nd_predict_2d", &bind_predict<2, slimcv::line_model_nd_predict_2d>,
               nb::arg("x"), nb::arg("origin"), nb::arg("direction"), nb::arg("axis").noconvert());
    module.def("line_model_nd_predict_3d", &bind_predict<3, slimcv::line_model_nd_predict_3d>,
               nb::arg("x"), nb::arg("origin"), nb::arg("direction"), nb::arg("axis").noconvert());
}
