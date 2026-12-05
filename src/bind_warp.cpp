#include "slimcv/warp.hpp"
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"
#include "bind_pixel_type.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/array.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace nb = nanobind;
using namespace slimcv;

namespace {
bool is_dtype(const slimcv::bindings::dtype& dtype, const slimcv::bindings::dtype& expected) {
    return dtype.is(expected) ||
           (dtype.char_() == expected.char_() && dtype.equal(expected) &&
            bindings::is_native_byteorder(dtype));
}

nb::object sample(const slimcv::bindings::array& image, std::array<Py_ssize_t, 2> dimensions,
                  int mapping, const std::array<double, 9>& params, int order,
                  int border, double cval, bool clip, bool preserve_range,
                  bool legacy_reflect, const nb::object& mapped, bool round_clip_cval) {
    if (!slimcv::bindings::is_exact_ndarray(image) ||
        (image.ndim() != 2 && image.ndim() != 3) || image.size() == 0 ||
        !(image.flags() & slimcv::bindings::array::c_style) || !image.writeable() ||
        dimensions[0] <= 0 || dimensions[1] <= 0 || mapping < 0 || mapping > 3 ||
        border < 0 || border > 4 || order < 0 || order > 3 || !std::isfinite(cval))
        return nb::none();
    const auto dtype = image.dtype();
    if (bindings::has_metadata(dtype) || dtype.char_() == 'g') return nb::none();
    PixelType type;
    try {
        type = bindings::pixel_type(dtype);
    } catch (const nanobind::builtin_exception& ) {
        return nb::none();
    }
    if (type != PixelType::float64 && type != PixelType::float32 &&
        type != PixelType::uint8 && !(type == PixelType::boolean && order == 0))
        return nb::none();
    const auto channels = image.ndim() == 2 ? 1 : image.shape(2);
    // A SciPy spline prefilter for color images also traverses the band axis.
    if (image.ndim() == 3 && order > 1 && !(mapping == 0 && order == 3))
        return nb::none();
    const WarpShape source{std::size_t(image.shape(0)), std::size_t(image.shape(1)),
                           std::size_t(channels)};
    const WarpShape target{std::size_t(dimensions[0]), std::size_t(dimensions[1]), source.channels};
    slimcv::bindings::array homogeneous_array = nb::steal<slimcv::bindings::array>(nullptr);
    if (!mapped.is_none()) {
        if (mapping != 0 || order != 0 ||
            !slimcv::bindings::is_exact_ndarray(mapped))
            return nb::none();
        homogeneous_array = nb::borrow<slimcv::bindings::array>(mapped);
    }
    const Py_ssize_t shape[]{dimensions[0], dimensions[1], channels};
    const int rank = image.ndim() == 3 ? 3 : 2;
    const auto out_dtype = type == PixelType::uint8 && order != 0 ? slimcv::bindings::dtype::of<double>() : dtype;
    if (dimensions[0] > PY_SSIZE_T_MAX / out_dtype.itemsize() / dimensions[1] / channels)
        return nb::none();
    auto output = bindings::empty_c_array(out_dtype, shape, rank);
    const double* homogeneous = nullptr;
    if (!mapped.is_none()) {
        const auto& h = homogeneous_array;
        const auto descriptor = h.dtype();
        if (h.ndim() != 2 || h.shape(1) != 3 || h.shape(0) / dimensions[0] != dimensions[1] ||
            h.shape(0) % dimensions[0] || !(h.flags() & slimcv::bindings::array::c_style) ||
            bindings::has_metadata(descriptor) || !is_dtype(descriptor, slimcv::bindings::dtype::of<double>()) ||
            reinterpret_cast<std::uintptr_t>(h.data()) % alignof(double))
            return nb::none();
        try {
            bindings::check_array_storage(h);
        } catch (const nanobind::builtin_exception& ) {
            return nb::none();
        }
        homogeneous = static_cast<const double*>(h.data());
    }
    if (image.ndim() != rank || image.shape(0) != Py_ssize_t(source.rows) ||
        image.shape(1) != Py_ssize_t(source.cols) || (rank == 3 && image.shape(2) != channels) ||
        !image.dtype().is(dtype) || !(image.flags() & slimcv::bindings::array::c_style) || !image.writeable() ||
        reinterpret_cast<std::uintptr_t>(image.data()) % std::size_t(dtype.itemsize()))
        return nb::none();
    try {
        bindings::check_array_storage(image);
    } catch (const nanobind::builtin_exception& ) {
        return nb::none();
    }
    const auto* input_data = image.data();
    auto* out_data = output.mutable_data();
    bool done;
    {
        nb::gil_scoped_release release;
        done = warp_into(input_data, out_data, type, source, target,
                         {static_cast<WarpMapping>(mapping), params, homogeneous},
                         {order, static_cast<GaussianBorder>(border), cval, clip,
                          preserve_range, legacy_reflect, round_clip_cval});
    }
    return done ? nb::object(output) : nb::none();
}

nb::object coords(const std::vector<Py_ssize_t>& dimensions,
                  const std::array<double, 9>& matrix, bool single) {
    if ((dimensions.size() != 2 && dimensions.size() != 3) ||
        std::any_of(dimensions.begin(), dimensions.end(), [](auto n) { return n <= 0; }))
        return nb::none();
    const bool color = dimensions.size() == 3;
    const WarpShape shape{std::size_t(dimensions[0]), std::size_t(dimensions[1]),
                          color ? std::size_t(dimensions[2]) : 1};
    const Py_ssize_t output_shape[]{Py_ssize_t(dimensions.size()), dimensions[0],
                                     dimensions[1], color ? dimensions[2] : 1};
    auto output = bindings::empty_c_array(
        single ? slimcv::bindings::dtype::of<float>() : slimcv::bindings::dtype::of<double>(), output_shape,
        static_cast<int>(dimensions.size()) + 1);
    void* data = output.mutable_data();
    bool done;
    {
        nb::gil_scoped_release release;
        const WarpMap map{WarpMapping::matrix, matrix};
        if (single) done = warp_coords_into(static_cast<float*>(data), shape, color, map);
        else done = warp_coords_into(static_cast<double*>(data), shape, color, map);
    }
    return done ? nb::object(output) : nb::none();
}
}

void bind_warp(nb::module_& module) {
    module.def("warp_sample", &sample, nb::arg("image").noconvert(),
        nb::arg("shape"), nb::arg("mapping"), nb::arg("params"), nb::arg("order"),
        nb::arg("border"), nb::arg("cval"), nb::arg("clip"),
        nb::arg("preserve_range"), nb::arg("legacy_reflect"), nb::arg("mapped") = nb::none(),
        nb::arg("round_clip_cval") = true);
    module.def("warp_coordinates", &coords);
    module.def("warp_matrix_storage", [](const slimcv::bindings::array& matrix) {
        if (!slimcv::bindings::is_exact_ndarray(matrix) ||
            bindings::has_metadata(matrix.dtype())) return false;
        try {
            bindings::check_array_storage(matrix);
        } catch (const nanobind::builtin_exception& ) {
            return false;
        }
        return true;
    }, nb::arg("matrix").noconvert());
}
