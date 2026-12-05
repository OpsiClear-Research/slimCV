#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <slimcv/corner_orientations.hpp>

#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"

namespace nb = nanobind;

namespace {

enum class OrientImageKind { none, u8, f32, f64 };

bool plain_c_aligned_2d(const slimcv::bindings::array& array) {
    return slimcv::bindings::is_exact_ndarray(array)
        && array.ndim() == 2
        && slimcv::bindings::is_aligned_c(array)
        && !slimcv::bindings::has_metadata(array.dtype());
}

OrientImageKind image_kind(const slimcv::bindings::array& image) {
    if (!plain_c_aligned_2d(image)) {
        return OrientImageKind::none;
    }
    const auto dtype = image.dtype();
    if (dtype.equal(slimcv::bindings::dtype::of<std::uint8_t>())) {
        return OrientImageKind::u8;
    }
    if (dtype.equal(slimcv::bindings::dtype::of<float>())) {
        return image.writeable() ? OrientImageKind::f32 : OrientImageKind::none;
    }
    if (dtype.char_() == 'd' && dtype.equal(slimcv::bindings::dtype::of<double>())) {
        return image.writeable() ? OrientImageKind::f64 : OrientImageKind::none;
    }
    return OrientImageKind::none;
}

bool valid_corners(const slimcv::bindings::array& corners) {
    return plain_c_aligned_2d(corners)
        && corners.writeable()
        && corners.shape(1) == 2
        && corners.dtype().equal(slimcv::bindings::dtype::of<std::intptr_t>());
}

bool valid_mask(const slimcv::bindings::array& mask) {
    if (!plain_c_aligned_2d(mask) || mask.shape(0) != mask.shape(1)) {
        return false;
    }
    const auto dtype = mask.dtype();
    return dtype.equal(slimcv::bindings::dtype::of<std::uint8_t>())
        || dtype.equal(slimcv::bindings::dtype::of<bool>());
}

bool check_backing(const slimcv::bindings::array& array) {
    try {
        slimcv::bindings::check_array_storage(array);
    } catch (const nanobind::builtin_exception& ) {
        return false;
    }
    return true;
}

template <typename OutputT, typename Fn>
nb::object run_orientations(const slimcv::bindings::array& image, const slimcv::bindings::array& corners,
    const slimcv::bindings::array& mask, OrientImageKind expected_kind, Py_ssize_t rows,
    Py_ssize_t columns, Py_ssize_t num_corners, Py_ssize_t mask_extent,
    Fn&& fn) {
    auto owner = slimcv::bindings::empty_c_array<OutputT>({num_corners});
    if (image_kind(image) != expected_kind || !valid_corners(corners) || !valid_mask(mask)
        || image.shape(0) != rows || image.shape(1) != columns
        || corners.shape(0) != num_corners || mask.shape(0) != mask_extent) {
        return nb::none();
    }
    if (!check_backing(image) || !check_backing(corners) || !check_backing(mask)) {
        return nb::none();
    }
    const auto* image_ptr = image.data();
    const auto* corners_ptr = static_cast<const std::intptr_t*>(corners.data());
    const auto* mask_ptr = static_cast<const std::uint8_t*>(mask.data());
    auto* output = owner.mutable_data();
    bool done;
    {
        nb::gil_scoped_release release;
        done = fn(image_ptr, corners_ptr, mask_ptr, output);
    }
    if (!done) {
        return nb::none();
    }
    return owner;
}

nb::object make_orientations(const nb::handle& image_handle,
    const nb::handle& corners_handle, const nb::handle& mask_handle) {
    if (!nb::isinstance<slimcv::bindings::array>(image_handle)
        || !nb::isinstance<slimcv::bindings::array>(corners_handle)
        || !nb::isinstance<slimcv::bindings::array>(mask_handle)) {
        return nb::none();
    }
    const auto image = nb::borrow<slimcv::bindings::array>(image_handle);
    const auto corners = nb::borrow<slimcv::bindings::array>(corners_handle);
    const auto mask = nb::borrow<slimcv::bindings::array>(mask_handle);

    const OrientImageKind kind = image_kind(image);
    if (kind == OrientImageKind::none || !valid_corners(corners) || !valid_mask(mask)) {
        return nb::none();
    }

    const auto rows = image.shape(0);
    const auto columns = image.shape(1);
    const auto num_corners = corners.shape(0);
    const auto mask_extent = mask.shape(0);
    if (rows < 0 || columns < 0 || num_corners < 0 || mask_extent < 0
        || !slimcv::corner_orientations_shape_supported(
            static_cast<std::size_t>(rows), static_cast<std::size_t>(columns),
            static_cast<std::size_t>(num_corners), static_cast<std::size_t>(mask_extent))) {
        return nb::none();
    }

    const auto r = static_cast<std::size_t>(rows);
    const auto c = static_cast<std::size_t>(columns);
    const auto k = static_cast<std::size_t>(num_corners);
    const auto m = static_cast<std::size_t>(mask_extent);
    if (kind == OrientImageKind::u8) {
        return run_orientations<double>(image, corners, mask, kind, rows, columns,
            num_corners, mask_extent, [&](const void* pixels, const auto* corners_ptr,
                                          const auto* mask_ptr, double* out) {
                return slimcv::corner_orientations_u8_into(
                    static_cast<const std::uint8_t*>(pixels), r, c,
                    corners_ptr, k, mask_ptr, m, out);
            });
    }
    if (kind == OrientImageKind::f32) {
        return run_orientations<float>(image, corners, mask, kind, rows, columns,
            num_corners, mask_extent, [&](const void* pixels, const auto* corners_ptr,
                                          const auto* mask_ptr, float* out) {
                return slimcv::corner_orientations_f32_into(
                    static_cast<const float*>(pixels), r, c,
                    corners_ptr, k, mask_ptr, m, out);
            });
    }
    return run_orientations<double>(image, corners, mask, kind, rows, columns,
        num_corners, mask_extent, [&](const void* pixels, const auto* corners_ptr,
                                      const auto* mask_ptr, double* out) {
            return slimcv::corner_orientations_f64_into(
                static_cast<const double*>(pixels), r, c,
                corners_ptr, k, mask_ptr, m, out);
        });
}

}  // namespace

void bind_corner_orientations(nb::module_& module) {
    module.def("corner_orientations_apply", &make_orientations,
        nb::arg("image"), nb::arg("corners"), nb::arg("mask"));
}
