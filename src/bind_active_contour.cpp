#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/optional.h>
#include "slimcv/active_contour.hpp"

#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <optional>
#include <vector>

namespace nb = nanobind;

namespace {

using slimcv::ActiveContourBoundary;
using slimcv::ActiveContourOptions;

std::optional<ActiveContourBoundary> parse_boundary(const nb::handle& value) {
    if (!PyUnicode_CheckExact(value.ptr())) {
        return std::nullopt;
    }
    const auto equal = [&value](const char* label) {
        return PyUnicode_CompareWithASCIIString(value.ptr(), label) == 0;
    };
    if (equal("periodic")) return ActiveContourBoundary::periodic;
    if (equal("fixed") || equal("fixed-fixed")) return ActiveContourBoundary::fixed;
    if (equal("free") || equal("free-free")) return ActiveContourBoundary::free;
    if (equal("fixed-free")) return ActiveContourBoundary::fixed_free;
    if (equal("free-fixed")) return ActiveContourBoundary::free_fixed;
    return std::nullopt;
}

std::optional<double> scalar(const nb::handle& value) {
    if (PyFloat_CheckExact(value.ptr())) {
        return PyFloat_AS_DOUBLE(value.ptr());
    }
    if (PyLong_CheckExact(value.ptr())) {
        int overflow = 0;
        const auto integer = PyLong_AsLongLongAndOverflow(value.ptr(), &overflow);
        if (!overflow) {
            return static_cast<double>(integer);
        }
    }
    return std::nullopt;
}

bool exact_array(const nb::handle& value) {
    return slimcv::bindings::is_exact_ndarray(value);
}

bool available_storage(const slimcv::bindings::array& array) {
    if (!(array.flags() & slimcv::bindings::array::c_style) || !array.writeable()) {
        return false;
    }
    try {
        slimcv::bindings::check_array_storage(array);
    } catch (const nanobind::builtin_exception& ) {
        return false;
    }
    return true;
}

template<class T>
bool plain_dtype(const slimcv::bindings::array& array) {
    const auto dtype = array.dtype();
    const auto expected = slimcv::bindings::dtype::of<T>();
    return (dtype.is(expected)
            || (dtype.num() == expected.num()
                && dtype.equal(expected)
                && slimcv::bindings::is_native_byteorder(dtype) && !slimcv::bindings::has_metadata(dtype)))
           && reinterpret_cast<std::uintptr_t>(array.data()) % alignof(T) == 0;
}

template<class Pixel, class Work>
nb::object run(const slimcv::bindings::array& image, const slimcv::bindings::array& snake, std::size_t channels,
               ActiveContourOptions options) {
    const auto coordinates = [&snake](auto sample_type) {
        using Sample = decltype(sample_type);
        const auto* initial = static_cast<const Sample*>(snake.data());
        std::vector<Work> copy(std::size_t(snake.size()));
        std::transform(initial, initial + snake.size(), copy.begin(),
                       [](Sample coordinate) { return static_cast<Work>(coordinate); });
        return copy;
    };
    std::vector<Work> snake_copy;
    if (plain_dtype<double>(snake)) {
        snake_copy = coordinates(double{});
    } else if (plain_dtype<float>(snake)) {
        snake_copy = coordinates(float{});
    } else {
        return nb::none();
    }

    // Copy while holding the GIL. The solver and the Sobel worker pool only
    // access these snapshots while Python threads can run.
    const auto* pixels = static_cast<const Pixel*>(image.data());
    const std::vector<Pixel> image_copy(pixels, pixels + image.size());
    const auto rows = std::size_t(image.shape(0));
    const auto columns = std::size_t(image.shape(1));
    const auto points = std::size_t(snake.shape(0));
    std::vector<Work> fitted;
    bool supported;
    {
        nb::gil_scoped_release unlocked;
        supported = slimcv::active_contour(image_copy.data(), rows, columns, channels,
                                              snake_copy.data(), points, options, fitted);
    }
    if (!supported) {
        return nb::none();
    }
    auto output = slimcv::bindings::empty_c_array<Work>({static_cast<Py_ssize_t>(points), 2});
    std::memcpy(output.mutable_data(), fitted.data(), fitted.size() * sizeof(Work));
    return output;
}

nb::object active_contour(const nb::handle& image_object, const nb::handle& snake_object,
                          const nb::handle& alpha, const nb::handle& beta,
                          const nb::handle& w_line, const nb::handle& w_edge,
                          const nb::handle& gamma, const nb::handle& max_px_move,
                          const nb::handle& max_num_iter, const nb::handle& convergence,
                          const nb::handle& boundary_condition) {
    const auto a = scalar(alpha);
    const auto b = scalar(beta);
    const auto line = scalar(w_line);
    const auto edge = scalar(w_edge);
    const auto g = scalar(gamma);
    const auto move = scalar(max_px_move);
    const auto stop = scalar(convergence);
    const auto boundary = parse_boundary(boundary_condition);
    if (!a || !b || !line || !edge || !g || !move || !stop || !boundary
        || !PyLong_CheckExact(max_num_iter.ptr())
        || !exact_array(image_object) || !exact_array(snake_object)) {
        return nb::none();
    }
    const auto iterations = scalar(max_num_iter);
    if (!iterations || *iterations < 1 || *iterations > 10000) {
        return nb::none();
    }
    const auto image = nb::borrow<slimcv::bindings::array>(image_object);
    const auto snake = nb::borrow<slimcv::bindings::array>(snake_object);
    if ((image.ndim() != 2 && (image.ndim() != 3 || image.shape(2) != 3))
        || snake.ndim() != 2 || snake.shape(1) != 2) {
        return nb::none();
    }
    const std::size_t channels = image.ndim() == 3 ? 3 : 1;
    if (!slimcv::active_contour_shape_supported(std::size_t(image.shape(0)), std::size_t(image.shape(1)),
                                                 channels, std::size_t(snake.shape(0)))
        || !available_storage(image) || !available_storage(snake)) {
        return nb::none();
    }
    const ActiveContourOptions options{*a, *b, *line, *edge, *g, *move,
                                       static_cast<int>(*iterations), *stop, *boundary};
    if (plain_dtype<double>(image)) {
        return run<double, double>(image, snake, channels, options);
    }
    if (plain_dtype<float>(image)) {
        return run<float, float>(image, snake, channels, options);
    }
    if (plain_dtype<std::uint8_t>(image)) {
        return run<std::uint8_t, double>(image, snake, channels, options);
    }
    return nb::none();
}

}  // namespace

void bind_active_contour(nb::module_& module) {
    module.def("active_contour_finite", &active_contour, nb::arg("image"), nb::arg("snake"),
               nb::arg("alpha"), nb::arg("beta"), nb::arg("w_line"), nb::arg("w_edge"),
               nb::arg("gamma"), nb::arg("max_px_move"), nb::arg("max_num_iter"),
               nb::arg("convergence"), nb::arg("boundary_condition"));
}
