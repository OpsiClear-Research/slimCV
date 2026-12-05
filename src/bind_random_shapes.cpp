#include "slimcv/random_shapes.hpp"
#include "bind_helpers.hpp"

#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>

#include <array>

namespace nb = nanobind;

namespace {

slimcv::RandomShapeIndexView index_view(const slimcv::bindings::array& values) {
    const auto size = values.size();
    const auto stride = size < 2 ? Py_ssize_t(sizeof(std::intptr_t)) : values.strides(0);
    if (stride != sizeof(std::intptr_t) && stride != 2 * sizeof(std::intptr_t))
        throw nb::value_error("random_shapes requires packed or interleaved coordinates");
    return {static_cast<const std::intptr_t*>(values.data()), std::size_t(stride) / sizeof(std::intptr_t)};
}

}  // namespace

void bind_random_shapes(nb::module_& module) {
    namespace bindings = slimcv::bindings;
    const auto ordinary = [](const slimcv::bindings::array& array, int ndim, const slimcv::bindings::dtype& dtype) {
        if (!bindings::is_exact_ndarray(array) || array.ndim() != ndim)
            return false;
        const auto descriptor = array.dtype();
        return descriptor.equal(dtype) && !bindings::has_metadata(descriptor) &&
            bindings::is_aligned(array);
    };
    module.def("random_shapes_paint", [ordinary](slimcv::bindings::array image, slimcv::bindings::array occupied, const slimcv::bindings::array& rows,
               const slimcv::bindings::array& columns, const slimcv::bindings::array& color, bool allow_overlap) {
        const auto bytes = slimcv::bindings::dtype::of<std::uint8_t>();
        const auto indices = slimcv::bindings::dtype::of<std::intptr_t>();
        if (!ordinary(image, 3, bytes) || !ordinary(occupied, 2, bytes) || !ordinary(color, 1, bytes) ||
            !(image.flags() & slimcv::bindings::array::c_style) || !(occupied.flags() & slimcv::bindings::array::c_style) ||
            !(color.flags() & slimcv::bindings::array::c_style) || !image.writeable() || !occupied.writeable() ||
            image.shape(0) < 1 || image.shape(0) > 256 || image.shape(1) < 1 || image.shape(1) > 256 ||
            image.shape(2) < 1 || image.shape(2) > 8 || occupied.shape(0) != image.shape(0) ||
            occupied.shape(1) != image.shape(1) || color.size() != image.shape(2) ||
            !ordinary(rows, 1, indices) || !ordinary(columns, 1, indices) || rows.size() != columns.size())
            throw nb::value_error("random_shapes requires ordinary packed paint buffers");
        const std::array<const slimcv::bindings::array*, 5> arrays{&image, &occupied, &rows, &columns, &color};
        for (const auto* value : arrays)
            bindings::check_array_storage(*value);
        if (bindings::spans_overlap(image, occupied) ||
            bindings::spans_overlap(image, rows) || bindings::spans_overlap(image, columns) ||
            bindings::spans_overlap(image, color) ||
            bindings::spans_overlap(occupied, rows) || bindings::spans_overlap(occupied, columns) ||
            bindings::spans_overlap(occupied, color))
            throw nb::value_error("random_shapes output buffers must be disjoint");
        const auto y = index_view(rows), x = index_view(columns);
        const auto count = std::size_t(rows.size());
        auto* pixels = static_cast<std::uint8_t*>(image.mutable_data());
        auto* mask = static_cast<std::uint8_t*>(occupied.mutable_data());
        const auto* channels = static_cast<const std::uint8_t*>(color.data());
        const auto pixel_count = std::size_t(image.size()), mask_count = std::size_t(occupied.size());
        const auto height = int(image.shape(0)), width = int(image.shape(1)), channel_count = int(image.shape(2));
        nb::gil_scoped_release release;
        return slimcv::random_shape_paint_into(pixels, pixel_count, mask, mask_count, height, width, channel_count,
            y, x, count, channels, std::size_t(channel_count), allow_overlap);
    }, nb::arg("image").noconvert(), nb::arg("occupied").noconvert(), nb::arg("rows").noconvert(),
       nb::arg("columns").noconvert(), nb::arg("color").noconvert(), nb::arg("allow_overlap"));
}
