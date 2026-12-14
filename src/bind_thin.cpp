#include "skeletonize_internal.hpp"
#include "bind_array_storage.hpp"

#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>

namespace nb = nanobind;

void bind_thin(nb::module_& module) {
    module.def("thin_binary", [](nb::handle value, std::size_t max_iterations, bool normalize) -> nb::object {
        if (!PyArray_Check(value.ptr()))
            return nb::none();
        const auto image = nb::borrow<slimcv::bindings::array>(value);
        if (image.ndim() != 2 || !(image.flags() & slimcv::bindings::array::c_style) ||
            image.itemsize() != 1 || image.shape(0) <= 0 || image.shape(1) <= 0)
            return nb::none();
        const auto in_dtype = image.dtype();
        const auto kind = in_dtype.kind();
        if (kind != 'b' && kind != 'u') return nb::none();
        try {
            slimcv::bindings::check_array_storage_with_buffers(image);
        } catch (const nanobind::builtin_exception& ) {
            return nb::none();
        }
        const auto rows = image.shape(0);
        const auto cols = image.shape(1);
        slimcv::bindings::array_t<bool> output(slimcv::bindings::array::ShapeContainer{rows, cols});
        const Py_ssize_t expected_shape[]{rows, cols};
        slimcv::bindings::revalidate_array(image, in_dtype, expected_shape, 2, true, false, false, true,
                                              "thin input changed during allocation");
        const auto* input = static_cast<const std::uint8_t*>(image.data());
        auto* result = static_cast<std::uint8_t*>(static_cast<void*>(output.mutable_data()));
        bool supported;
        {
            nb::gil_scoped_release release;
            supported = slimcv::detail::guo_hall_into(input, static_cast<std::size_t>(rows),
                static_cast<std::size_t>(cols), kind == 'b' && !normalize, max_iterations, result);
        }
        if (!supported) return nb::none();
        return output;
    }, nb::arg("image"), nb::arg("max_iterations").noconvert(), nb::arg("normalize") = false);
}
