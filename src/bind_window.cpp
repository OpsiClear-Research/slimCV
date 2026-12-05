#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include "window_internal.hpp"
#include "bind_helpers.hpp"
#include "bind_array_storage.hpp"
#include <algorithm>
#include <cstdint>

namespace nb = nanobind;
namespace {
using Window = slimcv::bindings::array_t<double, slimcv::bindings::array::c_style>;
using Coordinates = slimcv::bindings::array_t<float, slimcv::bindings::array::c_style>;
}

void bind_window(nb::module_& module) {
    using namespace slimcv::bindings;
    module.def("window_sample", [](const Window& window, const Coordinates& coordinates,
                                    int order, int workers) {
        if (window.ndim() != 1 || window.size() == 0)
            throw nb::value_error("window samples must be a nonempty one-dimensional array");
        check_array_storage_with_buffers(window);
        check_array_storage_with_buffers(coordinates);
        const auto length = window.size();
        const auto rank = static_cast<int>(coordinates.ndim());
        auto output = empty_c_array<double>(coordinates.shape(), rank);
        // Allocation can run callbacks: recheck the prepared typed buffers at
        // that boundary. Public window construction supplies bounded arrays.
        if (window.ndim() != 1 || window.size() != length || !Window::check_(window) ||
            !Coordinates::check_(coordinates) || coordinates.ndim() != rank ||
            !std::equal(output.shape(), output.shape() + rank, coordinates.shape()) ||
            reinterpret_cast<std::uintptr_t>(window.data()) % alignof(double) ||
            reinterpret_cast<std::uintptr_t>(coordinates.data()) % alignof(float))
            throw nb::value_error("window inputs changed or are unaligned at allocation");
        check_array_storage_with_buffers(window);
        check_array_storage_with_buffers(coordinates);
        const auto* win_ptr = window.data();
        const auto* coord_ptr = coordinates.data();
        const auto coord_count = std::size_t(coordinates.size());
        auto* dst = output.mutable_data();
        const auto out_size = output.size();
        {
            optional_gil_release release(out_size >= 4096);
            slimcv::detail::window_sample(win_ptr, std::size_t(length), coord_ptr,
                coord_count, dst, order, workers);
        }
        return output;
    }, nb::arg("window").noconvert(), nb::arg("coordinates").noconvert(),
       nb::arg("order"), nb::arg("workers"));
}
