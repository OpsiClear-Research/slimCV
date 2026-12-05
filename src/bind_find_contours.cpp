#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include "slimcv/find_contours.hpp"

#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"

#include <cstring>
#include <optional>
#include <type_traits>

namespace nb = nanobind;

namespace {

std::optional<bool> high_option(const nb::handle& option) {
    if (!PyUnicode_CheckExact(option.ptr())) {
        return std::nullopt;
    }
    if (PyUnicode_CompareWithASCIIString(option.ptr(), "low") == 0) {
        return false;
    }
    if (PyUnicode_CompareWithASCIIString(option.ptr(), "high") == 0) {
        return true;
    }
    return std::nullopt;
}

std::optional<double> scalar_level(const nb::handle& level) {
    if (level.is_none()) {
        return 0.0;
    }
    if (PyFloat_CheckExact(level.ptr())) {
        return PyFloat_AS_DOUBLE(level.ptr());
    }
    if (PyLong_CheckExact(level.ptr())) {
        int overflow = 0;
        const auto value = PyLong_AsLongLongAndOverflow(level.ptr(), &overflow);
        if (!overflow) {
            return static_cast<double>(value);
        }
    }
    return std::nullopt;
}

bool plain_array(const nb::handle& input) {
    return slimcv::bindings::is_exact_ndarray(input);
}

bool plain_dtype(const slimcv::bindings::dtype& dtype, const slimcv::bindings::dtype& expected) {
    return dtype.is(expected)
        || (dtype.num() == expected.num()
            && dtype.equal(expected)
            && slimcv::bindings::is_native_byteorder(dtype) && !slimcv::bindings::has_metadata(dtype));
}

bool has_storage(const slimcv::bindings::array& array) {
    try {
        slimcv::bindings::check_array_storage(array);
    } catch (const nanobind::builtin_exception& ) {
        return false;
    }
    return true;
}

template <class Pixel>
bool run(const slimcv::bindings::array& array, const std::uint8_t* mask, slimcv::ContourOptions options,
         slimcv::Contours& result) {
    const auto* data = static_cast<const Pixel*>(array.data());
    if (reinterpret_cast<std::uintptr_t>(data) % alignof(Pixel)) return false;
    const auto rows = std::size_t(array.shape(0)), columns = std::size_t(array.shape(1));
    nb::gil_scoped_release release;
    return slimcv::find_contours(data, mask, rows, columns, options, result);
}

nb::object find_contours(const nb::handle& input, const nb::handle& level, const nb::handle& connectivity,
                         const nb::handle& orientation, const nb::handle& mask) {
    const auto connected = high_option(connectivity);
    const auto value = scalar_level(level);
    if (!connected || !high_option(orientation) || !value || !plain_array(input)) {
        return nb::none();
    }
    const auto image = nb::borrow<slimcv::bindings::array>(input);
    if (image.ndim() != 2 || !(image.flags() & slimcv::bindings::array::c_style)
        || !slimcv::find_contours_shape_supported(std::size_t(image.shape(0)), std::size_t(image.shape(1)))
        || !has_storage(image)) {
        return nb::none();
    }

    const std::uint8_t* mask_data = nullptr;
    if (!mask.is_none()) {
        if (!plain_array(mask)) {
            return nb::none();
        }
        const auto array = nb::borrow<slimcv::bindings::array>(mask);
        if (array.ndim() != 2 || array.shape(0) != image.shape(0) || array.shape(1) != image.shape(1)
            || !(array.flags() & slimcv::bindings::array::c_style) || !plain_dtype(array.dtype(), slimcv::bindings::dtype::of<bool>())
            || !has_storage(array)) {
            return nb::none();
        }
        mask_data = static_cast<const std::uint8_t*>(array.data());
    }
    const auto dtype = image.dtype();
    const slimcv::ContourOptions options{*value, level.is_none(), *connected};
    slimcv::Contours result;
    // Both owners remain held by the call during the native reads.
    // Output arrays are allocated after the GIL is reacquired.
    bool supported = false;
    if (plain_dtype(dtype, slimcv::bindings::dtype::of<double>())) {
        supported = run<double>(image, mask_data, options, result);
    } else if (plain_dtype(dtype, slimcv::bindings::dtype::of<float>())) {
        supported = run<float>(image, mask_data, options, result);
    } else if (plain_dtype(dtype, slimcv::bindings::dtype::of<std::uint8_t>())) {
        supported = run<std::uint8_t>(image, mask_data, options, result);
    }
    if (!supported) {
        return nb::none();
    }

    static_assert(std::is_trivially_copyable_v<slimcv::ContourPoint>);
    static_assert(sizeof(slimcv::ContourPoint) == 2 * sizeof(double));
    static_assert(offsetof(slimcv::ContourPoint, column) == sizeof(double));
    nb::list output;
    for (const auto& contour : result) {
        auto array = slimcv::bindings::empty_c_array<double>({
            static_cast<Py_ssize_t>(contour.size()), 2});
        std::memcpy(array.mutable_data(), contour.data(), contour.size() * sizeof(slimcv::ContourPoint));
        output.append(array);
    }
    return output;
}

}  // namespace

void bind_find_contours(nb::module_& module) {
    module.def("find_contours_finite", &find_contours, nb::arg("image"), nb::arg("level"),
               nb::arg("fully_connected"), nb::arg("positive_orientation"), nb::arg("mask"));
}
