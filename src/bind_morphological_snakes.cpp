#include "slimcv/morphological_snakes.hpp"
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"

#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cfenv>
#include <cstring>
#include <type_traits>

namespace nb = nanobind;

namespace {

void check_array(const slimcv::bindings::array& array) {
    if (!slimcv::bindings::is_exact_ndarray(array) ||
        !slimcv::bindings::is_aligned_c(array) || !array.writeable() ||
        !slimcv::bindings::is_native_byteorder(array) ||
        slimcv::bindings::has_metadata(array.dtype()))
        throw nb::value_error("morphological snakes require ordinary writable native C-order arrays");
    slimcv::bindings::check_array_storage(array);
}

std::vector<std::size_t> shape_of(const slimcv::bindings::array& array, Py_ssize_t minimum) {
    if ((array.ndim() != 2 && array.ndim() != 3) || array.size() > 8 * 1024 * 1024 ||
        std::any_of(array.shape(), array.shape() + array.ndim(),
                    [&](auto n) { return n < minimum; }))
        throw nb::value_error("unsupported morphological snakes shape");
    return {array.shape(), array.shape() + array.ndim()};
}

template<class T>
bool bounded_values(const T* data, std::size_t count) {
    using Bits = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
    const auto as_bits = [](T value) {
        Bits bits;
        std::memcpy(&bits, &value, sizeof(bits));
        return bits;
    };
    const auto minimum = as_bits(T(1e-12)), maximum = as_bits(T(1e12));
    for (std::size_t i = 0; i < count; ++i) {
        // Strip only the sign bit. Refusing signaling NaNs must not trigger
        // an arithmetic exception before the upstream policy handles them.
        Bits bits;
        std::memcpy(&bits, data + i, sizeof(bits));
        const auto magnitude = bits & (Bits(-1) >> 1);
        if (magnitude != 0 && (magnitude < minimum || magnitude > maximum))
            return false;
    }
    return true;
}

bool single_precision(const slimcv::bindings::array& image) {
    const auto code = image.dtype().char_();
    if (code != 'f' && code != 'd')
        throw nb::type_error("morphological snakes require float32 or float64 images");
    return code == 'f';
}

template<class F>
nb::object dispatch(const slimcv::bindings::array& image, F call) {
    const auto single = single_precision(image);
    if (single)
        return call(static_cast<const float*>(nullptr));
    return call(static_cast<const double*>(nullptr));
}

template<class F>
nb::object contour(const slimcv::bindings::array& image, const slimcv::bindings::array& initial, F call) {
    check_array(image);
    check_array(initial);
    const auto shape = shape_of(image, 2);
    if (shape != shape_of(initial, 2) || !initial.dtype().equal(slimcv::bindings::dtype::of<std::int8_t>()))
        throw nb::value_error("initial level set must be int8 and match image shape");
    slimcv::bindings::array_t<std::int8_t> output(std::vector<Py_ssize_t>(shape.begin(), shape.end()));
    auto* result = output.mutable_data();
    check_array(image);
    check_array(initial);
    if (shape != shape_of(image, 2) || shape != shape_of(initial, 2) ||
        initial.dtype().char_() != 'b')
        throw nb::value_error("initial level set or image changed during allocation");
    return dispatch(image, [&](auto* tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        const auto* data = static_cast<T*>(image.data());
        const auto* start = static_cast<const std::int8_t*>(initial.data());
        call(data, start, result, shape);
        return output;
    });
}

} // namespace

void bind_morphological_snakes(nb::module_& module) {
    module.def("morphological_snakes_supported", [](const slimcv::bindings::array& image) {
        check_array(image);
        const auto single = single_precision(image);
        if (std::fegetround() != FE_TONEAREST)
            return false;
        const auto count = static_cast<std::size_t>(image.size());
        const auto* data = image.data();
        nb::gil_scoped_release release;
        return single ? bounded_values(static_cast<const float*>(data), count)
                      : bounded_values(static_cast<const double*>(data), count);
    }, nb::arg("image").noconvert());

    module.def("inverse_gaussian_gradient", [](const slimcv::bindings::array& image, double alpha, double sigma) {
        check_array(image);
        const auto shape = shape_of(image, 1);
        return dispatch(image, [&](auto* tag) {
            using T = std::remove_cv_t<std::remove_pointer_t<decltype(tag)>>;
            slimcv::bindings::array_t<T> output(std::vector<Py_ssize_t>(shape.begin(), shape.end()));
            check_array(image);
            if (shape != shape_of(image, 1) || image.dtype().char_() != slimcv::bindings::dtype::of<T>().char_())
                throw nb::value_error("gradient image changed during allocation");
            const auto* data = static_cast<const T*>(image.data());
            auto* result = output.mutable_data();
            {
                nb::gil_scoped_release release;
                slimcv::inverse_gaussian_gradient_into(data, result, shape, alpha, sigma);
            }
            return output;
        });
    }, nb::arg("image").noconvert(), nb::arg("alpha"), nb::arg("sigma"));

    module.def("morphological_chan_vese",
        [](const slimcv::bindings::array& image, const slimcv::bindings::array& initial, std::size_t iterations,
           std::size_t smoothing, double lambda1, double lambda2, bool reverse) {
            return contour(image, initial, [&](auto* data, auto* start, auto* output, const auto& shape) {
                nb::gil_scoped_release release;
                slimcv::morphological_chan_vese_into(data, start, output, shape, iterations,
                    smoothing, lambda1, lambda2, reverse);
            });
        }, nb::arg("image").noconvert(), nb::arg("initial").noconvert(), nb::arg("iterations"),
           nb::arg("smoothing"), nb::arg("lambda1"), nb::arg("lambda2"), nb::arg("phase"));

    module.def("morphological_geodesic_active_contour",
        [](const slimcv::bindings::array& image, const slimcv::bindings::array& initial, std::size_t iterations,
           std::size_t smoothing, int balloon, double threshold, bool reverse) {
            return contour(image, initial, [&](auto* data, auto* start, auto* output, const auto& shape) {
                nb::gil_scoped_release release;
                slimcv::morphological_geodesic_active_contour_into(data, start, output, shape,
                    iterations, smoothing, threshold, balloon, reverse);
            });
        }, nb::arg("image").noconvert(), nb::arg("initial").noconvert(), nb::arg("iterations"),
           nb::arg("smoothing"), nb::arg("balloon"), nb::arg("threshold"), nb::arg("phase"));
}
