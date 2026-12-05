#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <slimcv/corner_fast.hpp>

#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"

#include <cmath>

namespace nb = nanobind;

namespace {

enum class FastKind { none, u8, f32, f64 };

FastKind fast_kind(const slimcv::bindings::array& image) {
    if (!slimcv::bindings::is_exact_ndarray(image)
        || image.ndim() != 2
        || !slimcv::bindings::is_aligned_c(image)) {
        return FastKind::none;
    }
    const auto dtype = image.dtype();
    if (slimcv::bindings::has_metadata(dtype)) {
        return FastKind::none;
    }
    if (dtype.equal(slimcv::bindings::dtype::of<std::uint8_t>())) {
        return FastKind::u8;
    }
    if (dtype.equal(slimcv::bindings::dtype::of<float>())) {
        return image.writeable() ? FastKind::f32 : FastKind::none;
    }
    if (dtype.char_() == 'd' && dtype.equal(slimcv::bindings::dtype::of<double>())) {
        return image.writeable() ? FastKind::f64 : FastKind::none;
    }
    return FastKind::none;
}

template <typename OutputT, typename Fn>
nb::object run_fast(const slimcv::bindings::array& image, FastKind expected_kind,
    Py_ssize_t rows, Py_ssize_t columns, Fn&& fn) {
    auto owner = slimcv::bindings::empty_c_array<OutputT>({rows, columns});
    if (fast_kind(image) != expected_kind || image.shape(0) != rows
        || image.shape(1) != columns) {
        return nb::none();
    }
    try {
        slimcv::bindings::check_array_storage(image);
    } catch (const nanobind::builtin_exception& ) {
        return nb::none();
    }
    const void* input = image.data();
    auto* output = owner.mutable_data();
    bool done;
    {
        nb::gil_scoped_release release;
        done = fn(input, output);
    }
    if (!done) {
        return nb::none();
    }
    return owner;
}

nb::object make_fast_response(
    const nb::handle& input, const nb::handle& n_handle, const nb::handle& threshold_handle) {
    if (!nb::isinstance<slimcv::bindings::array>(input)
        || !PyLong_CheckExact(n_handle.ptr())
        || !PyFloat_CheckExact(threshold_handle.ptr())) {
        return nb::none();
    }
    int overflow = 0;
    const long supplied_n = PyLong_AsLongAndOverflow(n_handle.ptr(), &overflow);
    if (overflow || supplied_n < slimcv::corner_fast_min_n
        || supplied_n > slimcv::corner_fast_max_n) {
        return nb::none();
    }
    const double threshold = PyFloat_AS_DOUBLE(threshold_handle.ptr());
    if (!std::isfinite(threshold) || threshold < 0.0
        || threshold > slimcv::corner_fast_max_threshold) {
        return nb::none();
    }
    const auto image = nb::borrow<slimcv::bindings::array>(input);
    const FastKind kind = fast_kind(image);
    if (kind == FastKind::none) {
        return nb::none();
    }
    const auto rows = image.shape(0);
    const auto columns = image.shape(1);
    if (rows < 0 || columns < 0 || !slimcv::corner_fast_shape_supported(
            static_cast<std::size_t>(rows), static_cast<std::size_t>(columns))) {
        return nb::none();
    }
    const int n = static_cast<int>(supplied_n);
    const auto r = static_cast<std::size_t>(rows);
    const auto c = static_cast<std::size_t>(columns);
    if (kind == FastKind::u8) {
        return run_fast<double>(image, kind, rows, columns, [&](const void* in, double* out) {
            return slimcv::corner_fast_u8_into(
                static_cast<const std::uint8_t*>(in), r, c, n, threshold, out);
        });
    }
    if (kind == FastKind::f32) {
        return run_fast<float>(image, kind, rows, columns, [&](const void* in, float* out) {
            return slimcv::corner_fast_f32_into(
                static_cast<const float*>(in), r, c, n,
                static_cast<float>(threshold), out);
        });
    }
    return run_fast<double>(image, kind, rows, columns, [&](const void* in, double* out) {
        return slimcv::corner_fast_f64_into(
            static_cast<const double*>(in), r, c, n, threshold, out);
    });
}

}  // namespace

void bind_corner_fast(nb::module_& module) {
    module.def("corner_fast_apply", &make_fast_response,
        nb::arg("image"), nb::arg("n"), nb::arg("threshold"));
}
