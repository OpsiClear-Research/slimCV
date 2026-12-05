#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include "skeletonize_internal.hpp"

#include "bind_helpers.hpp"

namespace nb = nanobind;
namespace bindings = slimcv::bindings;

namespace {

const char* noncanonical = "skeletonize requires canonical Boolean storage";

bool check_fallback_boolean_raw(const std::uint8_t* data,
                                Py_ssize_t rows, Py_ssize_t cols,
                                Py_ssize_t row_stride, Py_ssize_t col_stride) {
    // Layouts outside the native leaf still pass to the compatibility route.
    // Validate raw Boolean storage before offering it to the upstream Zhang LUT.
    for (Py_ssize_t row = 0; row < rows; ++row) {
        const std::uint8_t* row_ptr = data + row * row_stride;
        for (Py_ssize_t col = 0; col < cols; ++col) {
            if (*(row_ptr + col * col_stride) > 1) {
                return false;
            }
        }
    }
    return true;
}

nb::object skeletonize(const nb::handle& input, const nb::handle& method) {
    if (!bindings::is_exact_ndarray(input) || !(method.is_none() || (PyUnicode_CheckExact(method.ptr())
            && PyUnicode_CompareWithASCIIString(method.ptr(), "zhang") == 0))) {
        return nb::none();
    }
    const auto image = nb::borrow<slimcv::bindings::array>(input);
    if (image.ndim() != 2 || image.shape(0) == 0 || image.shape(1) == 0) {
        return nb::none();
    }
    const auto dtype = image.dtype();
    const bool boolean = dtype.kind() == 'b' && dtype.itemsize() == 1;
    if (!boolean && !(dtype.kind() == 'u' && dtype.itemsize() == 1)) {
        return nb::none();
    }
    try {
        bindings::check_array_storage(image);
    } catch (const nanobind::builtin_exception& ) {
        throw nb::value_error("skeletonize requires bounded input storage");
    }

    const auto rows_ssize = image.shape(0);
    const auto cols_ssize = image.shape(1);
    const auto rows = std::size_t(rows_ssize);
    const auto cols = std::size_t(cols_ssize);
    const auto row_stride = image.strides(0);
    const auto col_stride = image.strides(1);
    const auto* data = static_cast<const std::uint8_t*>(image.data());

    if (!(image.flags() & slimcv::bindings::array::c_style) || rows > 512 || cols > 512) {
        if (boolean) {
            bool valid;
            {
                nb::gil_scoped_release release;
                valid = check_fallback_boolean_raw(data, rows_ssize, cols_ssize, row_stride, col_stride);
            }
            if (!valid) {
                throw nb::value_error(noncanonical);
            }
        }
        return nb::none();
    }
    if (boolean && !image.writeable()) {
        throw nb::value_error("buffer source array is read-only");
    }
    const auto kind = boolean ? slimcv::SkeletonizeInput::boolean : slimcv::SkeletonizeInput::uint8;
    std::vector<std::uint8_t> padded;
    bool ok;
    {
        nb::gil_scoped_release release;
        ok = slimcv::detail::skeletonize_zhang_padded(data, rows, cols, kind, padded);
    }
    if (!ok) {
        throw nb::value_error(noncanonical);
    }

    auto output = bindings::empty_c_array<bool>({rows_ssize, cols_ssize});
    static_assert(sizeof(bool) == 1);
    auto* out_ptr = reinterpret_cast<std::uint8_t*>(output.mutable_data());
    {
        bindings::optional_gil_release release(rows * cols >= 4096);
        slimcv::detail::copy_skeletonize_zhang_rows(padded, rows, cols, out_ptr);
    }
    return output;
}

}  // namespace

void bind_skeletonize(nb::module_& module) {
    module.def("skeletonize_zhang", &skeletonize, nb::arg("image"), nb::arg("method").none());
}
