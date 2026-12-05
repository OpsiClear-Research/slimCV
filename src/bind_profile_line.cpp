#include "resample_detail.hpp"
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"
#include "bind_pixel_type.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace nb = nanobind;
namespace {
template<class T> using Array = slimcv::bindings::array_t<T, slimcv::bindings::array::c_style>;

template<class T>
nb::object sample(const slimcv::bindings::array& image, const Array<double>& coordinates,
                  slimcv::PixelType type, int order,
                  slimcv::GaussianBorder border, double cval, int workers) {
    const auto height = image.shape(0), width = image.shape(1);
    const std::vector<Py_ssize_t> shape(coordinates.shape() + 1,
                                       coordinates.shape() + coordinates.ndim());
    slimcv::bindings::array_t<T> output(shape);
    // Allocation can run callbacks. Validate the actual prepared buffers once
    // here, then snapshot every shape/pointer before releasing the GIL.
    slimcv::bindings::check_array_storage_with_buffers(image);
    slimcv::bindings::check_array_storage(coordinates);
    constexpr auto itemsize = static_cast<Py_ssize_t>(sizeof(T));
    if (!slimcv::bindings::array_t<T, 0>::check_(image) ||
        !slimcv::bindings::is_native_byteorder(image) || image.ndim() != 2 ||
        image.shape(0) != height || image.shape(1) != width ||
        (height > 1 && image.strides(0) % itemsize) ||
        (width > 1 && image.strides(1) % itemsize) ||
        !Array<double>::check_(coordinates) || coordinates.ndim() != 3 ||
        coordinates.shape(0) != 2 ||
        !std::equal(shape.begin(), shape.end(), coordinates.shape() + 1) ||
        reinterpret_cast<std::uintptr_t>(image.data()) % alignof(T) ||
        reinterpret_cast<std::uintptr_t>(coordinates.data()) % alignof(double))
        throw nb::value_error("profile sampling inputs changed or are unaligned at allocation");
    const slimcv::detail::ProfileInput input{image.data(), type,
        std::size_t(height), std::size_t(width)};
    const auto row_stride = height > 1 ? image.strides(0) / itemsize : 0;
    const auto col_stride = width > 1 ? image.strides(1) / itemsize : 0;
    const auto* positions = coordinates.data();
    const auto count = std::size_t(output.size());
    auto* destination = output.mutable_data();
    bool accepted;
    {
        nb::gil_scoped_release release;
        accepted = slimcv::detail::profile_sample_strided(input, positions, count,
                    destination, order, border, cval, workers, row_stride, col_stride);
    }
    if (!accepted) return nb::none();
    return output;
}
}

void bind_profile_line(nb::module_& module) {
    module.def("profile_coordinates", [](const Array<double>& rows,
               const Array<double>& cols, Py_ssize_t width,
               double row_width, double col_width, int workers) -> nb::object {
        if (rows.ndim() != 1 || cols.ndim() != 1 || rows.size() != cols.size() ||
            rows.size() == 0 || width <= 0)
            throw nb::value_error("profile grid requires matching nonempty center lines and positive width");
        const auto length = rows.size();
        slimcv::bindings::array_t<double> output({Py_ssize_t(2), length, width});
        // Validate actual buffers after allocation, then keep fixed snapshots.
        slimcv::bindings::check_array_storage(rows);
        slimcv::bindings::check_array_storage(cols);
        if (!Array<double>::check_(rows) || !Array<double>::check_(cols) ||
            rows.ndim() != 1 || cols.ndim() != 1 || rows.size() != length || cols.size() != length ||
            reinterpret_cast<std::uintptr_t>(rows.data()) % alignof(double) ||
            reinterpret_cast<std::uintptr_t>(cols.data()) % alignof(double))
            throw nb::value_error("profile center lines changed or are unaligned at allocation");
        const auto* row_data = rows.data(); const auto* col_data = cols.data();
        auto* destination = output.mutable_data(); bool accepted;
        {
            nb::gil_scoped_release release;
            accepted = slimcv::detail::profile_coordinates_into(row_data, col_data,
                std::size_t(length), std::size_t(width), row_width, col_width, destination, workers);
        }
        if (!accepted) return nb::none();
        return output;
    }, nb::arg("rows").noconvert(), nb::arg("cols").noconvert(),
       nb::arg("width"), nb::arg("row_width"), nb::arg("col_width"), nb::arg("workers"));
    module.def("profile_sample", [](const slimcv::bindings::array& image,
               const Array<double>& coordinates, int order, const std::string& mode,
               double cval, int workers) -> nb::object {
        if (image.ndim() != 2 || image.shape(0) == 0 || image.shape(1) == 0)
            throw nb::value_error("profile sampling requires a nonempty two-dimensional image");
        if (coordinates.ndim() != 3 || coordinates.shape(0) != 2)
            throw nb::value_error("profile coordinates require shape (2, length, width)");
        if (order != 0 && order != 1)
            throw nb::value_error("profile sampling requires order zero or one");
        using slimcv::GaussianBorder;
        GaussianBorder border;
        if (mode == "reflect") border = GaussianBorder::reflect;
        else if (mode == "mirror") border = GaussianBorder::mirror;
        else if (mode == "nearest") border = GaussianBorder::nearest;
        else if (mode == "grid-constant") border = GaussianBorder::constant;
        else if (mode == "grid-wrap") border = GaussianBorder::wrap;
        else throw nb::value_error("unsupported profile sampling mode");
        using slimcv::PixelType;
        const auto dtype = image.dtype();
        if (dtype.char_() == 'g')
            throw nb::value_error("profile sampling requires prepared native bool, uint8, float32 or float64");
        PixelType type;
        try { type = slimcv::bindings::pixel_type(dtype); }
        catch (const nanobind::builtin_exception& ) {
            throw nb::value_error("profile sampling requires prepared native bool, uint8, float32 or float64");
        }
        switch (type) {
            case PixelType::boolean: return sample<bool>(image, coordinates, type, order, border, cval, workers);
            case PixelType::uint8: return sample<std::uint8_t>(image, coordinates, type, order, border, cval, workers);
            case PixelType::float32: return sample<float>(image, coordinates, type, order, border, cval, workers);
            case PixelType::float64: return sample<double>(image, coordinates, type, order, border, cval, workers);
            default: throw nb::value_error("profile sampling requires prepared native bool, uint8, float32 or float64");
        }
    }, nb::arg("image").noconvert(), nb::arg("coordinates").noconvert(),
       nb::arg("order"), nb::arg("mode"), nb::arg("cval"), nb::arg("workers"));
}
