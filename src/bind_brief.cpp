#ifdef SLIMCV_PRIVATE_BRIEF_MODULE
#define SLIMCV_IMPORT_NUMPY_ARRAY
#endif

#include "slimcv/brief.hpp"
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"

#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>

namespace nb = nanobind;

namespace {

void check_buffer(const slimcv::bindings::array& value) {
    if (value.ndim() != 2 || !slimcv::bindings::is_aligned_c(value) ||
        !slimcv::bindings::is_native_byteorder(value))
        throw nb::type_error("BRIEF requires aligned contiguous 2D buffers");
    slimcv::bindings::check_array_storage(value);
}

template <typename Pixel>
void sample(const slimcv::bindings::array& image, const slimcv::bindings::array& keypoints, const slimcv::bindings::array& first,
            const slimcv::bindings::array& second, slimcv::bindings::array& descriptors) {
    const auto* pixels = static_cast<const Pixel*>(image.data());
    const auto rows = std::size_t(image.shape(0)), columns = std::size_t(image.shape(1));
    const auto* points = static_cast<const std::int64_t*>(keypoints.data());
    const auto point_count = std::size_t(keypoints.shape(0));
    const auto* first_offsets = static_cast<const std::int32_t*>(first.data());
    const auto* second_offsets = static_cast<const std::int32_t*>(second.data());
    const auto samples = std::size_t(first.shape(0));
    auto* output = static_cast<std::uint8_t*>(descriptors.mutable_data());
    nb::gil_scoped_release release;
    slimcv::brief_sample(pixels, rows, columns, points, point_count,
                           first_offsets, second_offsets, samples, output);
}

} // namespace

void bind_brief(nb::module_& module) {
    module.def("brief_sample", [](const slimcv::bindings::array& image, const slimcv::bindings::array& keypoints,
                                 const slimcv::bindings::array& first, const slimcv::bindings::array& second,
                                 slimcv::bindings::array& descriptors) {
        check_buffer(image);
        check_buffer(keypoints);
        check_buffer(first);
        check_buffer(second);
        check_buffer(descriptors);
        if (!descriptors.writeable())
            throw nb::value_error("BRIEF descriptors must be writable");
        if (keypoints.shape(1) != 2 || first.shape(1) != 2 || second.shape(1) != 2 ||
            first.shape(0) != second.shape(0) || descriptors.shape(0) != keypoints.shape(0) ||
            descriptors.shape(1) != first.shape(0) ||
            !keypoints.dtype().equal(slimcv::bindings::dtype::of<std::int64_t>()) ||
            !first.dtype().equal(slimcv::bindings::dtype::of<std::int32_t>()) ||
            !second.dtype().equal(slimcv::bindings::dtype::of<std::int32_t>()) ||
            !descriptors.dtype().equal(slimcv::bindings::dtype::of<bool>()))
            throw nb::type_error("invalid BRIEF keypoint, offset or descriptor buffers");
        for (const auto* input : {&image, &keypoints, &first, &second})
            if (slimcv::bindings::spans_overlap(descriptors, *input))
                throw nb::value_error("BRIEF descriptors overlap an input");
        if (image.dtype().equal(slimcv::bindings::dtype::of<float>()))
            sample<float>(image, keypoints, first, second, descriptors);
        else if (image.dtype().equal(slimcv::bindings::dtype::of<double>()))
            sample<double>(image, keypoints, first, second, descriptors);
        else
            throw nb::type_error("BRIEF requires a float32 or float64 image");
    }, nb::arg("image").noconvert(), nb::arg("keypoints").noconvert(),
       nb::arg("first").noconvert(), nb::arg("second").noconvert(),
       nb::arg("descriptors").noconvert());
}

#ifdef SLIMCV_PRIVATE_BRIEF_MODULE
NB_MODULE(_wave18_brief, module) {
    if (_import_array() < 0) throw nb::python_error();
    bind_brief(module);
}
#endif
