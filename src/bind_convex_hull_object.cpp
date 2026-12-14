#include "slimcv/convex_hull_image.hpp"
#include "slimcv/convex_hull_object.hpp"
#include "bind_array_storage.hpp"

#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>

namespace nb = nanobind;

void bind_convex_hull_object(nb::module_& module) {
    module.def("convex_hull_object_binary", [](nb::handle value, int connectivity) -> nb::object {
        if (!PyArray_Check(value.ptr())) return nb::none();
        const auto image = nb::borrow<slimcv::bindings::array>(value);
        if (image.ndim() != 2 || !(image.flags() & slimcv::bindings::array::c_style) || image.itemsize() != 1)
            return nb::none();
        const auto kind = image.dtype().kind();
        if (kind != 'b' && kind != 'u') return nb::none();
        const auto rows = image.shape(0), cols = image.shape(1);
        const auto in_dtype = image.dtype();
        if (rows <= 0 || cols <= 0) return nb::none();
        try {
            slimcv::bindings::check_array_storage_with_buffers(image);
        } catch (const nanobind::builtin_exception& ) {
            return nb::none();
        }
        slimcv::bindings::array_t<bool> output(slimcv::bindings::array::ShapeContainer{rows, cols});
        const Py_ssize_t expected_shape[]{rows, cols};
        slimcv::bindings::revalidate_array(image, in_dtype, expected_shape, 2, true, false, false, true,
                                              "convex_hull_object input changed during allocation");
        const auto* input = static_cast<const std::uint8_t*>(image.data());
        auto* result = reinterpret_cast<std::uint8_t*>(output.mutable_data());
        bool supported;
        {
            nb::gil_scoped_release release;
            supported = slimcv::detail::hull_object_into(input, static_cast<std::size_t>(rows),
                static_cast<std::size_t>(cols), connectivity, kind != 'b', false, result);
        }
        if (!supported) return nb::none();
        return output;
    }, nb::arg("image"), nb::arg("connectivity").noconvert());
}
