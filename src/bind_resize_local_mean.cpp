#include "slimcv/resize_local_mean.hpp"
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"
#include "bind_pixel_type.hpp"

#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>

#include <cstdint>

namespace nb = nanobind;

void bind_resize_local_mean(nb::module_& module) {
    using slimcv::PixelType;
    module.def("resize_local_mean_bounded", [](const slimcv::bindings::array& image, int rows, int columns,
               bool preserve_range) -> nb::object {
        if (!slimcv::bindings::is_exact_ndarray(image) || image.ndim() != 2 ||
            !slimcv::bindings::is_aligned_c(image) || slimcv::bindings::has_metadata(image.dtype()) ||
            image.shape(0) < 16 || image.shape(0) > 2048 || image.shape(1) < 16 || image.shape(1) > 2048 ||
            rows < 1 || rows > image.shape(0) || columns < 1 || columns > image.shape(1))
            throw nb::value_error("resize_local_mean requires a bounded ordinary C-order plane");
        const auto dtype = image.dtype();
        PixelType type;
        try {
            type = slimcv::bindings::pixel_type(dtype);
        } catch (const nanobind::builtin_exception& ) {
            throw nb::value_error("resize_local_mean requires native uint8 or uint16");
        }
        if (type != PixelType::uint8 && type != PixelType::uint16)
            throw nb::value_error("resize_local_mean requires native uint8 or uint16");

        slimcv::bindings::check_array_storage(image);
        const auto height = int(image.shape(0)), width = int(image.shape(1));
        const Py_ssize_t in_shape[]{height, width};
        const Py_ssize_t out_shape[]{rows, columns};
        auto result = slimcv::bindings::empty_c_array<double>(out_shape);
        slimcv::bindings::revalidate_array(image, dtype, in_shape, 2, true, true, false, false,
                                              "resize_local_mean input changed during allocation");
        const auto* source = image.data();
        const auto source_count = std::size_t(image.size());
        auto* output = static_cast<double*>(result.mutable_data());
        const auto output_count = std::size_t(rows * columns);
        bool done;
        {
            nb::gil_scoped_release release;
            done = slimcv::resize_local_mean_into(source, type, source_count, height, width,
                output, output_count, rows, columns, preserve_range);
        }
        if (!done)
            return nb::none();
        return result.attr("view")();
    }, nb::arg("image").noconvert(), nb::arg("rows"), nb::arg("columns"), nb::arg("preserve_range"));
}
