#include <slimcv/regionprops_table.hpp>

#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/array.h>

#include <algorithm>

namespace nb = nanobind;

namespace {

nb::object default_table(const nb::handle& input) {
    if (!slimcv::bindings::is_exact_ndarray(input)) {
        return nb::none();
    }
    const auto image = nb::borrow<slimcv::bindings::array>(input);
    const auto dtype = image.dtype();
    if (image.ndim() != 2 || !(image.flags() & slimcv::bindings::array::c_style)
        || image.shape(0) < 1 || image.shape(1) < 1
        || image.shape(0) > Py_ssize_t(slimcv::regionprops_table_max_extent)
        || image.shape(1) > Py_ssize_t(slimcv::regionprops_table_max_extent)
        || dtype.kind() != 'i' || image.itemsize() != sizeof(std::int32_t)
        || !slimcv::bindings::is_native_byteorder(dtype) || slimcv::bindings::has_metadata(dtype)) {
        return nb::none();
    }
    try {
        slimcv::bindings::check_array_storage(image);
    } catch (const nanobind::builtin_exception& ) {
        return nb::none();
    }

    std::vector<slimcv::RegionPropsTableRow> rows;
    const auto* data = image.data();
    const auto height = std::size_t(image.shape(0)), width = std::size_t(image.shape(1));
    bool supported;
    {
        nb::gil_scoped_release release;
        supported = slimcv::regionprops_table_bounds(data, height, width, rows);
    }
    if (!supported) return nb::none();

    const auto count = Py_ssize_t(rows.size());
    const auto storage_rows = std::max(count, Py_ssize_t{1});
    slimcv::bindings::array_t<std::intptr_t> labels(storage_rows);
    slimcv::bindings::array_t<std::intptr_t> boxes(std::vector<Py_ssize_t>{storage_rows, 4});
    auto* label_values = labels.mutable_data();
    auto* box_values = boxes.mutable_data();
    for (std::size_t row = 0; row < rows.size(); ++row) {
        label_values[row] = rows[row].label;
        std::copy(rows[row].bbox.begin(), rows[row].bbox.end(), box_values + 4 * row);
    }
    if (rows.empty()) {
        // The upstream table constructs a synthetic one-pixel region before
        // returning empty column slices. Their backing values remain visible.
        label_values[0] = 1;
        std::array<std::intptr_t, 4> dummy{1, 1, 2, 2};
        std::copy(dummy.begin(), dummy.end(), box_values);
    }

    nb::dict result;
    const nb::slice visible(Py_ssize_t{0}, count, Py_ssize_t{1});
    if (rows.empty()) {
        result["label"] = labels[visible];
    } else {
        result["label"] = labels;
    }
    const std::array<const char*, 4> keys{"bbox-0", "bbox-1", "bbox-2", "bbox-3"};
    for (std::size_t column = 0; column < keys.size(); ++column) {
        result[keys[column]] = boxes[nb::make_tuple(visible, nb::int_(column))];
    }
    return result;
}

}  // namespace

void bind_regionprops_table(nb::module_& module) {
    module.def("regionprops_table_default", &default_table, nb::arg("label_image"));
}
