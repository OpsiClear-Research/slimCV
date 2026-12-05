#include "slimcv/expand_labels.hpp"
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"

#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/array.h>

#include <array>
#include <cfenv>
#include <cstdint>
#include <cstring>
#include <vector>

namespace nb = nanobind;

namespace {

bool signaling_nan(double value) {
    std::uint64_t word;
    std::memcpy(&word, &value, sizeof(word));
    constexpr std::uint64_t exponent = UINT64_C(0x7ff0000000000000);
    constexpr std::uint64_t fraction = UINT64_C(0x000fffffffffffff);
    constexpr std::uint64_t quiet = UINT64_C(0x0008000000000000);
    return (word & exponent) == exponent && (word & fraction) && !(word & quiet);
}

template<class T>
slimcv::bindings::array expand(const slimcv::bindings::array& labels, std::size_t rank, const std::size_t* shape,
                 const std::vector<double>& sampling, double distance) {
    const auto dtype = labels.dtype();
    Py_ssize_t dims[3]{};
    for (std::size_t i = 0; i < rank; ++i) dims[i] = Py_ssize_t(shape[i]);
    auto result = slimcv::bindings::empty_c_array(dtype, dims, int(rank));
    slimcv::bindings::revalidate_array(labels, dtype, dims, Py_ssize_t(rank), true, true, false, false,
                                          "expand_labels input changed during allocation");
    const auto* input = static_cast<const T*>(labels.data());
    auto* output = static_cast<T*>(result.mutable_data());
    const auto input_count = std::size_t(labels.size()), output_count = std::size_t(result.size());
    {
        nb::gil_scoped_release release;
        slimcv::expand_labels_into(input, input_count, rank, shape, sampling.data(),
                                     distance, output, output_count);
    }
    return result;
}

}  // namespace

void bind_expand_labels(nb::module_& module) {
    module.def("expand_labels_integer", [](const slimcv::bindings::array& image, double distance,
               const std::vector<double>& sampling) -> nb::object {
        if (image.ndim() < 1 || image.ndim() > 3 ||
            sampling.size() != static_cast<std::size_t>(image.ndim()) ||
            !slimcv::bindings::is_aligned_c(image) ||
            !slimcv::bindings::is_native_byteorder(image))
            throw nb::value_error("expand_labels requires aligned native C-order labels and matching spacing");
        if (signaling_nan(distance) || std::fegetround() != FE_TONEAREST)
            return nb::none();

        slimcv::bindings::check_array_storage(image);
        const auto rank = static_cast<std::size_t>(image.ndim());
        std::array<std::size_t, 3> shape{};
        for (std::size_t axis = 0; axis < rank; ++axis)
            shape[axis] = static_cast<std::size_t>(image.shape(axis));
        const auto dtype = image.dtype();
        if (dtype.equal(slimcv::bindings::dtype::of<std::int8_t>()))
            return expand<std::int8_t>(image, rank, shape.data(), sampling, distance);
        if (dtype.equal(slimcv::bindings::dtype::of<std::uint8_t>()))
            return expand<std::uint8_t>(image, rank, shape.data(), sampling, distance);
        if (dtype.equal(slimcv::bindings::dtype::of<std::int16_t>()))
            return expand<std::int16_t>(image, rank, shape.data(), sampling, distance);
        if (dtype.equal(slimcv::bindings::dtype::of<std::uint16_t>()))
            return expand<std::uint16_t>(image, rank, shape.data(), sampling, distance);
        if (dtype.equal(slimcv::bindings::dtype::of<std::int32_t>()))
            return expand<std::int32_t>(image, rank, shape.data(), sampling, distance);
        if (dtype.equal(slimcv::bindings::dtype::of<std::uint32_t>()))
            return expand<std::uint32_t>(image, rank, shape.data(), sampling, distance);
        if (dtype.equal(slimcv::bindings::dtype::of<std::int64_t>()))
            return expand<std::int64_t>(image, rank, shape.data(), sampling, distance);
        if (dtype.equal(slimcv::bindings::dtype::of<std::uint64_t>()))
            return expand<std::uint64_t>(image, rank, shape.data(), sampling, distance);
        throw nb::type_error("expand_labels requires fixed-width integer labels");
    }, nb::arg("label_image").noconvert(), nb::arg("distance"), nb::arg("spacing"));
}
