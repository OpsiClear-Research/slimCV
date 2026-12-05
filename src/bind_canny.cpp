#include "slimcv/canny.hpp"
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"
#include "bind_pixel_type.hpp"

#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;

namespace {

bool exact_array(nb::handle value) {
    return slimcv::bindings::is_exact_ndarray(value);
}

bool native_dtype(const slimcv::bindings::dtype& dtype) {
    return slimcv::bindings::is_native_byteorder(dtype) && !slimcv::bindings::has_metadata(dtype);
}

bool bounded_array(const slimcv::bindings::array& value, bool writeable) {
    if (!(value.flags() & slimcv::bindings::array::c_style) || (writeable && !value.writeable()) ||
        reinterpret_cast<std::uintptr_t>(value.data()) % static_cast<std::size_t>(value.itemsize()) != 0)
        return false;
    try {
        slimcv::bindings::check_array_storage(value);
    } catch (const nanobind::builtin_exception& ) {
        return false;
    }
    return true;
}

// The dtype character distinguishes MSVC's eight-byte longdouble from float64.
bool image_type(const slimcv::bindings::dtype& dtype, slimcv::PixelType& type) {
    using slimcv::PixelType;
    if (!native_dtype(dtype) || dtype.char_() == 'g') return false;
    const auto kind = dtype.kind();
    if (kind != 'b' && kind != 'i' && kind != 'u' && kind != 'f') return false;
    try {
        type = slimcv::bindings::pixel_type(dtype);
    } catch (const nanobind::builtin_exception& ) {
        return false;
    }
    return type != PixelType::int64 && type != PixelType::uint64;
}

}  // namespace

void bind_canny(nb::module_& module) {
    module.def("canny_native", [](nb::handle input, nb::handle mask_value, nb::handle weights_value,
                                int border, double cval, double low, double high, bool quantiles,
                                bool wide_quantile, bool constant_bleed) -> nb::object {
        if (!exact_array(input) || (!mask_value.is_none() && !exact_array(mask_value)) ||
            !exact_array(weights_value)) return nb::none();
        const auto image = nb::borrow<slimcv::bindings::array>(input);
        const auto weights = nb::borrow<slimcv::bindings::array>(weights_value);
        slimcv::PixelType type{};
        if (image.ndim() != 2 || image.shape(0) <= 0 || image.shape(1) <= 0 ||
            !image_type(image.dtype(), type) || !bounded_array(image, true) ||
            weights.ndim() != 1 || weights.shape(0) < 0 ||
            weights.shape(0) > static_cast<Py_ssize_t>(2 * slimcv::canny_max_radius + 1) ||
            weights.dtype().char_() != 'd' || !native_dtype(weights.dtype()) || !bounded_array(weights, false))
            return nb::none();

        const auto rows = image.shape(0), cols = image.shape(1);
        if (static_cast<std::size_t>(rows) > slimcv::canny_max_pixels / static_cast<std::size_t>(cols))
            return nb::none();
        const auto* kernel = static_cast<const double*>(weights.data());
        const slimcv::CannyOptions options{
            weights.size() ? std::vector<double>(kernel, kernel + weights.size()) : std::vector<double>{},
            static_cast<slimcv::GaussianBorder>(border), cval, low, high, quantiles, wide_quantile, constant_bleed,
        };

        slimcv::bindings::array_t<bool> output(slimcv::bindings::array::ShapeContainer{rows, cols});
        // Allocation can run Python callbacks. Capture the live views after it.
        slimcv::PixelType current_type{};
        if (image.ndim() != 2 || image.shape(0) != rows || image.shape(1) != cols ||
            !image_type(image.dtype(), current_type) || type != current_type || !bounded_array(image, true))
            return nb::none();
        const std::uint8_t* mask = nullptr;
        if (!mask_value.is_none()) {
            const auto array = nb::borrow<slimcv::bindings::array>(mask_value);
            const auto dtype = array.dtype();
            if (array.ndim() != 2 || array.shape(0) != rows || array.shape(1) != cols ||
                dtype.char_() != '?' || !native_dtype(dtype) || !bounded_array(array, true)) return nb::none();
            mask = static_cast<const std::uint8_t*>(array.data());
        }
        const auto* values = image.data();
        auto* result = reinterpret_cast<std::uint8_t*>(output.mutable_data());
        bool accepted;
        {
            nb::gil_scoped_release release;
            accepted = slimcv::canny_into(values, type, mask, static_cast<std::size_t>(rows),
                                             static_cast<std::size_t>(cols), options, result);
        }
        if (!accepted) return nb::none();
        return output;
    }, nb::arg("input"), nb::arg("mask").none(), nb::arg("weights"), nb::arg("border"),
       nb::arg("cval"), nb::arg("low"), nb::arg("high"), nb::arg("quantiles"),
       nb::arg("wide_quantile"), nb::arg("constant_bleed"));
}
