#include "slimcv/orb.hpp"
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"
#include "bind_pixel_type.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/array.h>
#include <algorithm>

namespace nb = nanobind;
namespace bindings = slimcv::bindings;
using slimcv::PixelType;

namespace slimcv {
OrbOctave orb_score_octave(const void*, bool, std::size_t, std::size_t, int, double, double,
                          const std::array<double, 9>&);
void orb_orient_octave(const void*, bool, std::size_t, std::size_t, const std::ptrdiff_t*,
                      std::size_t, void*);
} // namespace slimcv

namespace {

constexpr bindings::ViewRequirements input_requirements{.allow_buffers = false};

PixelType source_type(const slimcv::bindings::array& image) {
    return slimcv::bindings::pixel_type(image.dtype());
}

void require_contiguous(const slimcv::bindings::array& array, Py_ssize_t ndim) {
    slimcv::bindings::check_array_storage(array);
    if (array.ndim() != ndim || !slimcv::bindings::is_aligned_c(array))
        throw nb::value_error("ORB requires aligned contiguous arrays of the expected rank");
}

bool single_precision(const slimcv::bindings::array& image) {
    require_contiguous(image, 2);
    const auto type = source_type(image);
    if (type != PixelType::float32 && type != PixelType::float64)
        throw nb::type_error("ORB octave images require floating-point values");
    return type == PixelType::float32;
}

nb::object prepare(const slimcv::bindings::array& image) {
    require_contiguous(image, 2);
    const auto source = source_type(image);
    const auto dtype = source == PixelType::float32 ? slimcv::bindings::dtype::of<float>() : slimcv::bindings::dtype::of<double>();
    const bindings::ValidatedView input(image, image.dtype(),
        "ORB input changed during allocation", input_requirements);
    const auto* shape = input.shape_data();
    auto output = bindings::empty_c_array(dtype, shape, 2);
    input.validate();
    const auto* in = input.data();
    auto* out = output.mutable_data();
    const auto rows = std::size_t(shape[0]), cols = std::size_t(shape[1]);
    bool valid;
    {
        nb::gil_scoped_release release;
        valid = slimcv::orb_prepare(in, out, source, rows, cols);
    }
    if (!valid) return nb::none();
    return output;
}

slimcv::bindings::array reduce(const slimcv::bindings::array& image, Py_ssize_t rows, Py_ssize_t cols,
                 const std::vector<double>& weights, bool legacy_zoom) {
    const auto single = single_precision(image);
    const bindings::ValidatedView input(image, image.dtype(),
        "ORB reduce input changed during allocation", input_requirements);
    const auto* in_shape = input.shape_data();
    if (rows < 1 || cols < 1 || rows > in_shape[0] || cols > in_shape[1])
        throw nb::value_error("invalid ORB target shape");
    const Py_ssize_t out_shape[]{rows, cols};
    auto output = bindings::empty_c_array(input.dtype(), out_shape, 2);
    input.validate();
    const auto* in = input.data();
    auto* out = output.mutable_data();
    const auto src_rows = std::size_t(in_shape[0]), src_cols = std::size_t(in_shape[1]);
    const auto dst_rows = std::size_t(rows), dst_cols = std::size_t(cols);
    {
        nb::gil_scoped_release release;
        slimcv::orb_reduce(in, out, single, src_rows, src_cols, dst_rows, dst_cols, weights, legacy_zoom);
    }
    return output;
}

template<class T>
nb::tuple native_points(const slimcv::OrbOctave& octave, bool compute_orientations) {
    const auto count = Py_ssize_t(octave.points.size());
    slimcv::bindings::array_t<T> responses(count);
    nb::object orientations = nb::none();
    if (compute_orientations) orientations = slimcv::bindings::array_t<T>(count);
    const Py_ssize_t shape[]{count, 2};
    const auto dtype = octave.had_fast_peaks ? slimcv::bindings::dtype::of<Py_ssize_t>() : slimcv::bindings::dtype::of<T>();
    auto points = bindings::empty_c_array(dtype, shape, 2);
    if (!octave.had_fast_peaks)
        return nb::make_tuple(points, orientations, responses);
    auto* coords = static_cast<Py_ssize_t*>(points.mutable_data());
    auto* angles = compute_orientations
        ? static_cast<T*>(nb::borrow<slimcv::bindings::array>(orientations).mutable_data()) : nullptr;
    auto* scores = responses.mutable_data();
    for (std::size_t i = 0; i < octave.points.size(); ++i) {
        const auto& point = octave.points[i];
        coords[2 * i] = point.row;
        coords[2 * i + 1] = point.col;
        if (angles) angles[i] = T(point.orientation);
        scores[i] = T(point.response);
    }
    return nb::make_tuple(points, orientations, responses);
}

nb::tuple detect(const slimcv::bindings::array& image, int fast_n, double threshold, double k,
                 const std::array<double, 9>& weights, bool compute_orientations = true) {
    const auto single = single_precision(image);
    const auto* in = image.data();
    const auto rows = std::size_t(image.shape(0)), cols = std::size_t(image.shape(1));
    slimcv::OrbOctave octave;
    {
        nb::gil_scoped_release release;
        if (compute_orientations)
            octave = slimcv::orb_detect_octave(in, single, rows, cols, fast_n, threshold, k, weights);
        else
            octave = slimcv::orb_score_octave(in, single, rows, cols, fast_n, threshold, k, weights);
    }
    return single ? native_points<float>(octave, compute_orientations)
                  : native_points<double>(octave, compute_orientations);
}

slimcv::bindings::array orient(const slimcv::bindings::array& image, const slimcv::bindings::array& points) {
    const auto single = single_precision(image);
    require_contiguous(points, 2);
    if (points.shape(1) != 2 || !points.dtype().equal(slimcv::bindings::dtype::of<std::ptrdiff_t>()))
        throw nb::value_error("invalid ORB keypoint buffer");
    const bindings::ValidatedView input(image, image.dtype(),
        "ORB image changed during allocation", input_requirements);
    const bindings::ValidatedView keypoints(points, slimcv::bindings::dtype::of<std::ptrdiff_t>(),
        "ORB points changed during allocation", input_requirements);
    const auto* img_shape = input.shape_data();
    const Py_ssize_t out_shape[]{keypoints.shape_data()[0]};
    const auto count = std::size_t(out_shape[0]);
    auto angles = bindings::empty_c_array(
        single ? slimcv::bindings::dtype::of<float>() : slimcv::bindings::dtype::of<double>(), out_shape, 1);
    input.validate();
    keypoints.validate();
    const auto* in = input.data();
    const auto* coords = static_cast<const std::ptrdiff_t*>(keypoints.data());
    auto* out = angles.mutable_data();
    const auto rows = std::size_t(img_shape[0]), cols = std::size_t(img_shape[1]);
    {
        nb::gil_scoped_release release;
        slimcv::orb_orient_octave(in, single, rows, cols, coords, count, out);
    }
    return angles;
}

nb::tuple extract(const slimcv::bindings::array& image, const slimcv::bindings::array& coordinates, const slimcv::bindings::array& orientations) {
    const auto single = single_precision(image);
    require_contiguous(coordinates, 2);
    require_contiguous(orientations, 1);
    if (source_type(coordinates) != PixelType::float64 || coordinates.shape(1) != 2
            || orientations.shape(0) != coordinates.shape(0)
            || source_type(orientations) != (single ? PixelType::float32 : PixelType::float64))
        throw nb::value_error("invalid ORB keypoint buffers");
    const auto count = std::size_t(coordinates.shape(0));
    const auto* in = image.data();
    const auto* points = static_cast<const double*>(coordinates.data());
    const auto* angles = orientations.data();
    const auto rows = std::size_t(image.shape(0)), cols = std::size_t(image.shape(1));
    slimcv::OrbDescriptors result;
    {
        nb::gil_scoped_release release;
        result = slimcv::orb_extract_octave(in, single, rows, cols, points, angles, count);
    }
    constexpr auto size = Py_ssize_t(slimcv::orb_descriptor_size);
    slimcv::bindings::array_t<std::uint8_t> descriptors({Py_ssize_t(result.data.size() / size), size});
    slimcv::bindings::array_t<bool> mask(Py_ssize_t(result.mask.size()));
    std::copy(result.data.begin(), result.data.end(), descriptors.mutable_data());
    std::copy(result.mask.begin(), result.mask.end(), mask.mutable_data());
    return nb::make_tuple(descriptors, mask);
}

} // namespace

void bind_orb(nb::module_& module) {
    module.def("orb_image", &prepare, nb::arg("image").noconvert());
    module.def("orb_reduce", &reduce, nb::arg("image").noconvert(), nb::arg("rows"),
               nb::arg("cols"), nb::arg("weights"), nb::arg("legacy_zoom"));
    module.def("orb_detect_octave", &detect, nb::arg("image").noconvert(), nb::arg("fast_n"),
               nb::arg("threshold"), nb::arg("k"), nb::arg("weights"),
               nb::arg("compute_orientations") = true);
    module.def("orb_orient_octave", &orient, nb::arg("image").noconvert(),
               nb::arg("points").noconvert());
    module.def("orb_extract_octave", &extract, nb::arg("image").noconvert(),
               nb::arg("coordinates").noconvert(), nb::arg("orientations").noconvert());
}
