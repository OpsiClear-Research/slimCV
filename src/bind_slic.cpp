#include "slimcv/slic.hpp"
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"

#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <array>
#include <cfenv>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <vector>

namespace nb = nanobind;

namespace {

enum class Input { unsupported, u8, f32, f64 };

Input admissible(const slimcv::bindings::array& image, unsigned spatial_rank) {
    if (!slimcv::bindings::is_exact_ndarray(image) || !(image.flags() & slimcv::bindings::array::c_style) ||
        !image.writeable() || image.size() <= 0 || image.size() > (1 << 26) ||
        spatial_rank < 1 || spatial_rank > 4 ||
        (image.ndim() != spatial_rank && image.ndim() != spatial_rank + 1) ||
        std::fegetround() != FE_TONEAREST)
        return Input::unsupported;
    for (Py_ssize_t axis = 0; axis < image.ndim(); ++axis)
        if (image.shape(axis) <= 0 || image.shape(axis) > (1 << 20))
            return Input::unsupported;
    const auto dtype = image.dtype();
    if (dtype.char_() == 'g' || slimcv::bindings::has_metadata(dtype) ||
        !slimcv::bindings::is_native_byteorder(dtype) ||
        reinterpret_cast<std::uintptr_t>(image.data()) % std::size_t(dtype.alignment()))
        return Input::unsupported;
    Input kind = Input::unsupported;
    if (dtype.equal(slimcv::bindings::dtype::of<std::uint8_t>()))
        kind = Input::u8;
    else if (dtype.equal(slimcv::bindings::dtype::of<float>()))
        kind = Input::f32;
    else if (dtype.equal(slimcv::bindings::dtype::of<double>()))
        kind = Input::f64;
    if (kind == Input::unsupported)
        return kind;

    const auto base = image.base();
    if (base && !base.is_none() &&
        (!slimcv::bindings::is_exact_ndarray(base) || !nb::borrow<slimcv::bindings::array>(base).owndata()))
        return Input::unsupported;
    slimcv::bindings::check_array_storage(image);
    return kind;
}

template<class T>
bool call(const slimcv::bindings::array& image, std::span<const std::size_t> shape, std::size_t channels,
          const slimcv::SlicOptions& options, slimcv::bindings::array_t<Py_ssize_t>& labels,
          bool prepared, bool planar) {
    const auto* input = static_cast<const T*>(image.data());
    const auto image_size = static_cast<std::size_t>(image.size());
    auto* output = labels.mutable_data();
    const auto label_size = static_cast<std::size_t>(labels.size());
    nb::gil_scoped_release release;
    if constexpr (!std::is_same_v<T, std::uint8_t>) {
        if (prepared)
            return slimcv::slic_prepared_into(input, image_size, shape, channels,
                                              options, output, label_size, planar);
    }
    return slimcv::slic_into(input, image_size, shape, channels, options, output, label_size);
}

}

void bind_slic(nb::module_& module) {
    module.def("slic_accept_image", [](const slimcv::bindings::array& image, unsigned rank) {
        return admissible(image, rank) != Input::unsupported;
    }, nb::arg("image").noconvert(), nb::arg("spatial_rank"));
    module.def("slic_grid", [](
        const slimcv::bindings::array& image, unsigned rank, std::size_t count, double compactness,
        std::size_t iterations, const std::vector<double>& spacing, bool connectivity,
        double min_size_factor, double max_size_factor, bool zero, Py_ssize_t start_label,
        bool prepared, bool planar) -> nb::object {
        const auto kind = admissible(image, rank);
        if (kind == Input::unsupported || (prepared && kind == Input::u8) ||
            (planar && (!prepared || image.ndim() != rank + 1)))
            return nb::none();
        const auto in_dtype = image.dtype();
        const auto in_ndim = image.ndim();
        Py_ssize_t in_shape[5]{};
        std::copy_n(image.shape(), in_ndim, in_shape);
        const void* in_data = image.data();
        // Earlier 2D callers pass the singleton-depth spacing as well.
        if (spacing.size() != rank && !(rank == 2 && spacing.size() == 3))
            throw nb::value_error("spacing must have one value per spatial dimension");
        slimcv::SlicOptions options{count, compactness, iterations, {}, connectivity,
                                    min_size_factor, max_size_factor, zero, start_label};
        std::copy_n(spacing.end() - rank, rank, options.spacing.begin());
        const auto* spatial = in_shape + planar;
        std::array<std::size_t, 4> extents;
        std::copy_n(spatial, rank, extents.begin());
        const std::span<const std::size_t> shape(extents.data(), rank);
        const auto channels = in_ndim == rank ? 1u : static_cast<std::size_t>(in_shape[planar ? 0 : rank]);
        // Keep the public result as a writable view with independent storage.
        const auto label_count = static_cast<std::size_t>(image.size()) / channels;
        std::unique_ptr<Py_ssize_t[]> storage(new Py_ssize_t[label_count]);
        nb::capsule owner(storage.get(), [](void* data) noexcept { delete[] static_cast<Py_ssize_t*>(data); });
        auto* const data = storage.release();
        slimcv::bindings::array_t<Py_ssize_t> labels(
            slimcv::bindings::array::ShapeContainer(spatial, spatial + rank), data, owner);
        PyArray_ENABLEFLAGS(labels.array_ptr(), NPY_ARRAY_WRITEABLE);
        slimcv::bindings::revalidate_array(
            image, in_dtype, in_shape, in_ndim, true, true, true, false,
            "SLIC input changed during allocation");
        if (image.data() != in_data || !slimcv::bindings::is_exact_ndarray(image) ||
            admissible(image, rank) != kind)
            throw nb::value_error("SLIC input changed during allocation");
        if (labels.mutable_data() != data || static_cast<std::size_t>(labels.size()) != label_count)
            throw nb::value_error("SLIC output changed during allocation");
        bool success = false;
        switch (kind) {
        case Input::u8:
            success = call<std::uint8_t>(image, shape, channels, options, labels, prepared, planar);
            break;
        case Input::f32:
            success = call<float>(image, shape, channels, options, labels, prepared, planar);
            break;
        case Input::f64:
            success = call<double>(image, shape, channels, options, labels, prepared, planar);
            break;
        case Input::unsupported:
            break;
        }
        if (!success)
            return nb::none();
        return labels;
    }, nb::arg("image").noconvert(), nb::arg("spatial_rank"), nb::arg("n_segments"),
       nb::arg("compactness"), nb::arg("max_num_iter"), nb::arg("spacing"),
       nb::arg("enforce_connectivity"), nb::arg("min_size_factor"), nb::arg("max_size_factor"),
       nb::arg("slic_zero"), nb::arg("start_label"), nb::arg("prepared") = false, nb::arg("planar") = false);
}
