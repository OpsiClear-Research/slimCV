#include "slimcv/local_extrema.hpp"

#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"
#include "bind_numpy.hpp"
#include "bind_pixel_type.hpp"
#include <nanobind/nanobind.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <span>

namespace slimcv::detail {
void standard_extrema_into(const void*, PixelType, std::span<const std::ptrdiff_t>, int,
                           bool minima, bool borders, std::uint8_t*, std::ptrdiff_t);
}

namespace nb = nanobind;
namespace {

using slimcv::LocalExtremaKind;
using slimcv::LocalExtremaNeighbors;

template<class T>
slimcv::bindings::array mask(const slimcv::bindings::array& image, LocalExtremaKind kind,
               LocalExtremaNeighbors neighbors, bool allow_borders) {
    const auto rows = image.shape(0);
    const auto columns = image.shape(1);
    const Py_ssize_t pad = allow_borders ? 1 : 0;
    const auto max = std::numeric_limits<Py_ssize_t>::max();
    if (rows > max - 2 * pad || columns > max - 2 * pad ||
        rows + 2 * pad > max / (columns + 2 * pad)) {
        throw nb::value_error("Local extrema mask size overflows");
    }
    const auto stride = columns + 2 * pad;
    const slimcv::bindings::ValidatedView image_view(
        image, slimcv::bindings::dtype::of<T>(), "Local extrema input changed during allocation");
    slimcv::bindings::array_t<std::uint8_t> flags({rows + 2 * pad, stride});
    const slimcv::bindings::ValidatedView flags_view(
        flags, slimcv::bindings::dtype::of<std::uint8_t>(), "Local extrema output changed during allocation",
        {.writeable = true, .allow_buffers = false});
    slimcv::bindings::ValidatedView::with_gil_released<const T, std::uint8_t>(
        [&](auto in_span, auto out_span) {
            auto* output = out_span.data();
            if (allow_borders) {
                std::fill_n(output, stride, std::uint8_t{3});
                std::fill_n(output + (rows + 1) * stride, stride, std::uint8_t{3});
                for (Py_ssize_t r = 1; r <= rows; ++r) {
                    output[r * stride] = 3;
                    output[r * stride + stride - 1] = 3;
                }
            }
            const auto offset = std::size_t(pad * (stride + 1));
            slimcv::local_extrema_2d_into(
                in_span.data(), in_span.size(), std::size_t(rows), std::size_t(columns),
                kind, neighbors, allow_borders, output + offset, out_span.size() - offset, std::size_t(stride));
        }, image_view, flags_view);
    return flags;
}

}  // namespace

void bind_local_extrema(nb::module_& module) {
    namespace b = slimcv::bindings;
    module.def("local_extrema_standard_mask", [](const b::array& image, bool minima, int conn, bool borders) {
        if (!image.ndim() || !image.size() || conn < 1 || conn > image.ndim())
            throw nb::value_error("invalid local extrema geometry");
        const auto type = b::pixel_type(image.dtype());
        const b::ValidatedView src(image, image.dtype(), "local extrema input changed during allocation");
        std::vector<std::ptrdiff_t> shape(image.shape(), image.shape() + image.ndim()), padded = shape;
        std::ptrdiff_t count = 1;
        for (auto& n : padded) {
            constexpr auto max = std::numeric_limits<std::ptrdiff_t>::max();
            if (!borders && n < 3) throw nb::value_error("local extrema interior is empty");
            if (borders && n > max - 2) throw nb::value_error("local extrema mask size overflows");
            n += 2 * int(borders);
            if (n > max / count) throw nb::value_error("local extrema mask size overflows");
            count *= n;
        }
        auto flags = b::empty_c_array<std::uint8_t>(padded.data(), static_cast<int>(padded.size()));
        const b::ValidatedView dst(flags, flags.dtype(), "local extrema output changed during allocation",
                                   {.writeable = true});
        b::ValidatedView::with_gil_released<const std::byte, std::uint8_t>([&](auto in, auto out) {
            slimcv::detail::standard_extrema_into(in.data(), type, shape, conn, minima, borders, out.data(), count);
        }, src, dst);
        return flags;
    }, nb::arg("image").noconvert(), nb::arg("minima"), nb::arg("connectivity"), nb::arg("allow_borders"));
    module.def("local_extrema_integer_mask",
        [](const slimcv::bindings::array& image, bool minima, int connectivity, bool allow_borders) -> slimcv::bindings::array {
            if (image.ndim() != 2 || image.shape(0) < 3 || image.shape(1) < 3 ||
                !slimcv::bindings::is_aligned_c(image) ||
                !slimcv::bindings::is_native_byteorder(image) ||
                (connectivity != 1 && connectivity != 2)) {
                throw nb::value_error("Local extrema require an aligned C-order 2D image and connectivity 1 or 2");
            }
            slimcv::bindings::check_array_storage_with_buffers(image);
            const auto kind = minima ? LocalExtremaKind::minima : LocalExtremaKind::maxima;
            const auto neighbors = connectivity == 1 ? LocalExtremaNeighbors::four : LocalExtremaNeighbors::eight;
            const auto dtype = image.dtype();
            if (dtype.equal(slimcv::bindings::dtype::of<std::uint8_t>())) return mask<std::uint8_t>(image, kind, neighbors, allow_borders);
            if (dtype.equal(slimcv::bindings::dtype::of<std::int8_t>())) return mask<std::int8_t>(image, kind, neighbors, allow_borders);
            if (dtype.equal(slimcv::bindings::dtype::of<std::uint16_t>())) return mask<std::uint16_t>(image, kind, neighbors, allow_borders);
            if (dtype.equal(slimcv::bindings::dtype::of<std::int16_t>())) return mask<std::int16_t>(image, kind, neighbors, allow_borders);
            if (dtype.equal(slimcv::bindings::dtype::of<std::uint32_t>())) return mask<std::uint32_t>(image, kind, neighbors, allow_borders);
            if (dtype.equal(slimcv::bindings::dtype::of<std::int32_t>())) return mask<std::int32_t>(image, kind, neighbors, allow_borders);
            if (dtype.equal(slimcv::bindings::dtype::of<std::uint64_t>())) return mask<std::uint64_t>(image, kind, neighbors, allow_borders);
            if (dtype.equal(slimcv::bindings::dtype::of<std::int64_t>())) return mask<std::int64_t>(image, kind, neighbors, allow_borders);
            throw nb::type_error("Local extrema require an integer dtype");
        }, nb::arg("image").noconvert(), nb::arg("minima"), nb::arg("connectivity"),
        nb::arg("allow_borders"));
}
