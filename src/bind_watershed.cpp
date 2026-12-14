#include "bind_numpy.hpp"
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"
#include <slimcv/watershed.hpp>

#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>

#include <algorithm>

namespace slimcv {
void watershed_u16_into(const std::uint16_t*, const void*, const std::uint8_t*,
                        std::size_t, const std::size_t*, std::size_t, double, bool, void*,
                        const WatershedNeighborhood*, bool, std::size_t);
}

namespace nb = nanobind;
namespace bindings = slimcv::bindings;
namespace {

constexpr bindings::ViewRequirements input_requirements{.allow_buffers = false};

bool real_dtype(const slimcv::bindings::dtype& dtype) {
    const auto bytes = dtype.itemsize();
    if (dtype.kind() == 'f')
        return dtype.char_() == 'e' || dtype.char_() == 'f' || dtype.char_() == 'd';
    return (dtype.kind() == 'b' || dtype.kind() == 'i' || dtype.kind() == 'u') &&
           (bytes == 1 || bytes == 2 || bytes == 4 || bytes == 8);
}

void check_storage(const slimcv::bindings::array& value) {
    if (!PyArray_CheckExact(value.ptr()))
        throw nb::type_error("watershed requires an exact ndarray");
    auto* array = reinterpret_cast<PyArrayObject*>(value.ptr());
    const auto dtype = value.dtype();
    if (!real_dtype(dtype) || PyDataType_METADATA(PyArray_DESCR(array)) || !PyArray_ISNOTSWAPPED(array))
        throw nb::type_error("watershed requires an untagged native fixed-width real dtype");
    if (!PyArray_ISCARRAY(array))
        throw nb::value_error("watershed requires writable aligned C-order storage");
    slimcv::bindings::check_array_storage(value);
}

slimcv::bindings::array cast_array(const slimcv::bindings::array& value, int type) {
    auto* result = PyArray_Cast(reinterpret_cast<PyArrayObject*>(value.ptr()), type);
    if (!result)
        throw nb::python_error();
    return nb::steal<slimcv::bindings::array>(result);
}

template<class T>
void apply(const double* values, const void* markers, const std::uint8_t* mask, std::size_t count,
           const std::vector<std::size_t>& shape, double compactness, bool line,
           const slimcv::WatershedNeighborhood* neighborhood, void* output,
           bool boolean_markers) {
    slimcv::watershed_into(values, static_cast<const T*>(markers), mask, count,
                              shape.data(), shape.size(), compactness, line,
                              static_cast<T*>(output), neighborhood, boolean_markers);
}

}  // namespace

void bind_watershed(nb::module_& module) {
    module.def("watershed_check_storage", &check_storage, nb::arg("array").noconvert());
    module.def("watershed", [](const slimcv::bindings::array& image, const slimcv::bindings::array& markers,
                               const nb::object& mask, double compactness, bool line,
                               const nb::object& padding, const nb::object& neighbors) {
        slimcv::WatershedNeighborhood neighborhood;
        if (padding.is_none() != neighbors.is_none())
            throw nb::value_error("watershed padding and offsets must be provided together");
        if (!padding.is_none()) {
            neighborhood.padding = nb::cast<std::vector<std::size_t>>(padding);
            neighborhood.offsets = nb::cast<std::vector<std::ptrdiff_t>>(neighbors);
        }

        check_storage(image);
        check_storage(markers);
        if (image.ndim() == 0 || !bindings::shapes_equal(image, markers))
            throw nb::value_error("watershed requires matching positive-rank image and marker shapes");
        const auto dtype = markers.dtype();
        const auto kind = dtype.kind();
        if (kind != 'i' && kind != 'u' && kind != 'b')
            throw nb::type_error("watershed requires integer or boolean marker labels");

        const bindings::ValidatedView input(image, image.dtype(),
            "watershed image changed during allocation", input_requirements);
        const bindings::ValidatedView seeds(markers, dtype,
            "watershed markers changed during allocation", input_requirements);
        const auto* dimensions = input.shape_data();
        const auto ndim = input.ndim();
        const std::vector<std::size_t> shape(dimensions, dimensions + ndim);
        const bool empty = image.size() == 0;
        slimcv::bindings::array mask_array = nb::steal<slimcv::bindings::array>(nullptr);
        if (!mask.is_none()) {
            if (!PyArray_CheckExact(mask.ptr()))
                throw nb::type_error("watershed mask requires an exact ndarray");
            mask_array = nb::borrow<slimcv::bindings::array>(mask);
            check_storage(mask_array);
            if (!bindings::shapes_equal(mask_array, dimensions, ndim))
                throw nb::value_error("watershed requires matching image and mask shapes");
            if (mask_array.dtype().kind() != 'b')
                mask_array = cast_array(mask_array, NPY_BOOL);
        }

        const bool uint16_image = input.dtype().num() == NPY_UINT16;
        const bool cast_image = !uint16_image && input.dtype().num() != NPY_DOUBLE;
        if (cast_image && mask_array) input.validate();
        const auto values = cast_image ? cast_array(image, NPY_DOUBLE) : image;

        auto output = bindings::empty_c_array(dtype, dimensions, int(ndim), empty);
        if (cast_image) {
            bindings::revalidate_array(values, slimcv::bindings::dtype::of<double>(), dimensions, ndim,
                true, true, false, false, "watershed image changed during allocation");
        } else {
            input.validate();
        }
        seeds.validate();
        if (mask_array) {
            bindings::revalidate_array(mask_array, slimcv::bindings::dtype::of<bool>(), dimensions, ndim,
                true, true, false, false,
                "watershed mask changed during allocation");
        }
        bindings::revalidate_array(output, dtype, dimensions, ndim, true, true, true, false,
            "watershed output changed during allocation");
        const auto* pixels = values.data();
        const auto* labels = seeds.data();
        const auto* active = mask_array ? static_cast<const std::uint8_t*>(mask_array.data()) : nullptr;
        auto* result = output.mutable_data();
        const auto count = static_cast<std::size_t>(values.size());
        const auto* custom = padding.is_none() ? nullptr : &neighborhood;
        if (uint16_image) {
            {
                nb::gil_scoped_release release;
                slimcv::watershed_u16_into(static_cast<const std::uint16_t*>(pixels), labels, active,
                    count, shape.data(), shape.size(), compactness, line, result, custom, kind == 'b',
                    static_cast<std::size_t>(dtype.itemsize()));
            }
            return output;
        }
        const auto run = [&](auto label) {
            nb::gil_scoped_release release;
            apply<decltype(label)>(static_cast<const double*>(pixels), labels, active, count, shape, compactness,
                                   line, custom, result, kind == 'b');
        };
        switch (dtype.itemsize()) {
        case 1:
            if (kind == 'i') run(std::int8_t{});
            else run(std::uint8_t{});
            break;
        case 2:
            if (kind == 'i') run(std::int16_t{});
            else run(std::uint16_t{});
            break;
        case 4:
            if (kind == 'i') run(std::int32_t{});
            else run(std::uint32_t{});
            break;
        case 8:
            if (kind == 'i') run(std::int64_t{});
            else run(std::uint64_t{});
            break;
        }
        return output;
    }, nb::arg("image").noconvert(), nb::arg("markers").noconvert(), nb::arg("mask") = nb::none(),
       nb::arg("compactness") = 0.0, nb::arg("watershed_line") = false,
       nb::arg("padding") = nb::none(), nb::arg("neighbors") = nb::none());
}
