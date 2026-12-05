#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <slimcv/corner_moravec.hpp>

#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"

namespace nb = nanobind;

namespace {

bool byte_image(const slimcv::bindings::array& image) {
    const auto dtype = image.dtype();
    return image.ndim() == 2 && (image.flags() & slimcv::bindings::array::c_style)
        && image.itemsize() == 1 && dtype.kind() == 'u'
        && !slimcv::bindings::has_metadata(dtype);
}

nb::object make_response(const nb::handle& input, const nb::handle& radius) {
    if (!slimcv::bindings::is_exact_ndarray(input)
        || !PyLong_CheckExact(radius.ptr())) {
        return nb::none();
    }
    int overflow = 0;
    const long supplied = PyLong_AsLongAndOverflow(radius.ptr(), &overflow);
    if (overflow || supplied < 1 || supplied > slimcv::corner_moravec_max_window) {
        return nb::none();
    }
    const int window = static_cast<int>(supplied);
    const auto image = nb::borrow<slimcv::bindings::array>(input);
    if (!byte_image(image)) {
        return nb::none();
    }
    const auto rows = image.shape(0);
    const auto columns = image.shape(1);
    if (!slimcv::corner_moravec_shape_supported(std::size_t(rows), std::size_t(columns), window)) {
        return nb::none();
    }

    auto owner = slimcv::bindings::empty_c_array<double>({rows, columns});
    // NumPy allocated the output. Check the input's current descriptor and
    // contiguous backing before borrowing its bytes for the native scan.
    if (!byte_image(image) || image.shape(0) != rows || image.shape(1) != columns) {
        return nb::none();
    }
    try {
        slimcv::bindings::check_array_storage(image);
    } catch (const nanobind::builtin_exception& ) {
        return nb::none();
    }
    const auto* data = static_cast<const std::uint8_t*>(image.data());
    auto* output = owner.mutable_data();
    bool supported;
    {
        nb::gil_scoped_release release;
        supported = slimcv::corner_moravec_u8_into(data, std::size_t(rows), std::size_t(columns), window, output);
    }
    if (!supported) return nb::none();
    return owner;
}

}  // namespace

void bind_corner_moravec(nb::module_& module) {
    module.def("corner_moravec_u8", &make_response, nb::arg("image"), nb::arg("window_size"));
}
