#include "slimcv/chan_vese.hpp"
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"

#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace nb = nanobind;
namespace {

template<class T>
void check_array(const slimcv::bindings::array& value) {
    const auto dtype = value.dtype();
    const auto expected = slimcv::bindings::dtype::of<T>();
    if (value.ndim() != 2 || !slimcv::bindings::is_native_byteorder(dtype) ||
        dtype.num() != expected.num() || !dtype.equal(expected) ||
        slimcv::bindings::has_metadata(dtype) ||
        !(value.flags() & slimcv::bindings::array::c_style) || !value.writeable() ||
        reinterpret_cast<std::uintptr_t>(value.data()) % alignof(T))
        throw nb::value_error("chan_vese requires exact writable aligned native C-order arrays");
    slimcv::bindings::check_array_storage(value);
}

template<class T>
nb::object evolve(const slimcv::bindings::array& image, const slimcv::bindings::array& level_set,
                  const slimcv::ChanVeseOptions& options) {
    check_array<T>(image);
    check_array<T>(level_set);
    const auto height = image.shape(0);
    const auto width = image.shape(1);
    if (height != level_set.shape(0) || width != level_set.shape(1))
        throw nb::value_error("chan_vese image and level set shapes must match");

    const auto* img_ptr = static_cast<const T*>(image.data());
    const auto* phi_ptr = static_cast<const T*>(level_set.data());
    const auto total = static_cast<std::size_t>(image.size());
    slimcv::ChanVeseResult<T> result;
    try {
        nb::gil_scoped_release release;
        result = slimcv::chan_vese(img_ptr, phi_ptr, total,
                                     static_cast<std::size_t>(height), static_cast<std::size_t>(width), options);
    } catch (const std::domain_error&) {
        return nb::none();
    }

    slimcv::bindings::array_t<bool> segmentation({height, width});
    std::copy(result.segmentation.begin(), result.segmentation.end(), segmentation.mutable_data());
    if (!options.extended_output)
        return segmentation;

    slimcv::bindings::array phi = level_set;
    if (!result.energies.empty()) {
        slimcv::bindings::array_t<T> updated({height, width});
        std::copy(result.level_set.begin(), result.level_set.end(), updated.mutable_data());
        phi = std::move(updated);
    }
    const auto scalar = slimcv::bindings::dtype::of<T>().attr("type");
    nb::list energies;
    for (const T value : result.energies)
        energies.append(scalar(value));
    return nb::make_tuple(segmentation, phi, energies);
}

}  // namespace

void bind_chan_vese(nb::module_& module) {
    module.def("chan_vese_evolve", [](const slimcv::bindings::array& image, const slimcv::bindings::array& level_set,
        double mu, double lambda1, double lambda2, double tol, std::size_t max_num_iter,
        double dt, bool extended_output, std::size_t reduction_buffer) -> nb::object {
        if (!slimcv::bindings::is_exact_ndarray(image) || !slimcv::bindings::is_exact_ndarray(level_set))
            throw nb::value_error("chan_vese requires exact NumPy arrays");
        const slimcv::ChanVeseOptions options{
            mu, lambda1, lambda2, tol, max_num_iter, dt, extended_output, reduction_buffer};
        if (image.dtype().num() == slimcv::bindings::dtype::of<float>().num())
            return evolve<float>(image, level_set, options);
        return evolve<double>(image, level_set, options);
    }, nb::arg("image").noconvert(), nb::arg("level_set").noconvert(),
       nb::arg("mu"), nb::arg("lambda1"), nb::arg("lambda2"), nb::arg("tol"), nb::arg("max_num_iter"),
       nb::arg("dt"), nb::arg("extended_output"), nb::arg("reduction_buffer"));
}
