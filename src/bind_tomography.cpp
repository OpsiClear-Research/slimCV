#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <slimcv/tomography.hpp>

#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace nb = nanobind;
namespace {
using namespace slimcv;
constexpr int max_extent = 16384;

bool plain_array(const nb::handle& input) {
    return slimcv::bindings::is_exact_ndarray(input);
}

template<class T> bool descriptor(const slimcv::bindings::array& a) {
    const auto dtype = a.dtype();
    constexpr char code = std::is_same_v<T, double> ? 'd' : 'f';
    return dtype.char_() == code && dtype.equal(slimcv::bindings::dtype::of<T>())
        && bindings::is_native_byteorder(dtype) && !bindings::has_metadata(dtype)
        && bindings::is_aligned(a) && reinterpret_cast<std::uintptr_t>(a.data()) % alignof(T) == 0;
}

void storage(const slimcv::bindings::array& a) {
    bindings::check_array_storage(a);
}

bool layout(const slimcv::bindings::array& array, int ndim) {
    if (array.ndim() != ndim || !array.writeable() || !(array.flags() & slimcv::bindings::array::c_style)) return false;
    for (int axis = 0; axis < ndim; ++axis) {
        if (array.shape(axis) <= 0 || array.shape(axis) > max_extent) return false;
    }
    return true;
}

template<class T> bool valid(const slimcv::bindings::array& array, int ndim) {
    return layout(array, ndim) && descriptor<T>(array);
}

template<class T> const T* data(const slimcv::bindings::array& a) {
    return static_cast<const T*>(a.data());
}

template<class T> bool finite(const T* values, Py_ssize_t size) {
    // Keep the arithmetic away from overflow in the native domain. Exceptional
    // inputs retain upstream handling of nonfinite values and NumPy FP policy.
    constexpr auto bound = std::is_same_v<T, float> ? T(1e18) : T(1e140);
    return std::all_of(values, values + size, [bound](T value) { return std::abs(value) <= bound; });
}

template<class T>
nb::object forward(const slimcv::bindings::array& a, const slimcv::bindings::array& coordinates, bool circle) {
    if (!valid<T>(a, 2)) return nb::none();
    storage(a);
    const int rows = int(a.shape(0)), columns = int(a.shape(1));
    const int angles = int(coordinates.shape(1));
    const int size = radon_detector_size(rows, columns, circle);
    const bindings::ViewRequirements req{.writeable = true, .allow_buffers = false};
    const bindings::ValidatedView a_view(a, slimcv::bindings::dtype::of<T>(), "tomography input changed during allocation", req);
    const bindings::ValidatedView coord_view(coordinates, slimcv::bindings::dtype::of<double>(),
                                             "tomography coordinates changed during allocation", req);
    auto output = bindings::empty_c_array<T>({size, angles});
    const bindings::ValidatedView out_view(output, slimcv::bindings::dtype::of<T>(), "tomography output changed during allocation", req);
    bool warn = false;
    const bool admissible = bindings::ValidatedView::with_gil_released<const T, const double, T>(
        [&](auto in_span, auto coord_span, auto out_span) {
            const auto* input = in_span.data();
            const auto* values = coord_span.data();
            if (!finite(input, Py_ssize_t(in_span.size())) || !finite(values, Py_ssize_t(coord_span.size())))
                return false;
            std::vector<RadonRotation> rotations;
            rotations.reserve(angles);
            for (int k = 0; k < angles; ++k) {
                if (std::abs(values[k]) > 1 || std::abs(values[angles + k]) > 1
                    || std::abs(values[2 * angles + k]) > 2 * size
                    || std::abs(values[3 * angles + k]) > 2 * size) {
                    return false;
                }
                rotations.push_back({values[k], values[angles + k], values[2 * angles + k], values[3 * angles + k]});
            }
            warn = circle && radon_outside_circle(input, rows, columns);
            radon_into(input, rows, columns, rotations.data(), angles, circle, out_span.data());
            return true;
        }, a_view, coord_view, out_view);
    if (!admissible) return nb::none();
    return nb::make_tuple(std::move(output), warn);
}

template<class T>
nb::object inverse(const slimcv::bindings::array& a, const slimcv::bindings::array& coordinates, int size, TomographyFilter filter,
                   TomographyInterpolation interpolation, bool circle) {
    if (!valid<T>(a, 2)) return nb::none();
    storage(a);
    const int detectors = int(a.shape(0)), angles = int(a.shape(1));
    if (coordinates.shape(1) != angles || size < 1 || size > max_extent
        || (interpolation == TomographyInterpolation::cubic
            && radon_detector_size(detectors, detectors, !circle) < 4)) return nb::none();
    const bindings::ViewRequirements req{.writeable = true, .allow_buffers = false};
    const bindings::ValidatedView a_view(a, slimcv::bindings::dtype::of<T>(), "tomography input changed during allocation", req);
    const bindings::ValidatedView coord_view(coordinates, slimcv::bindings::dtype::of<double>(),
                                             "tomography coordinates changed during allocation", req);
    auto output = bindings::empty_c_array<T>({size, size});
    const bindings::ValidatedView out_view(output, slimcv::bindings::dtype::of<T>(), "tomography output changed during allocation", req);
    const bool admissible = bindings::ValidatedView::with_gil_released<const T, const double, T>(
        [&](auto in_span, auto coord_span, auto out_span) {
            const auto* input = in_span.data();
            const auto* values = coord_span.data();
            const bool ok = finite(input, Py_ssize_t(in_span.size())) && finite(values, Py_ssize_t(coord_span.size()));
            if (ok) {
                iradon_into(input, detectors, angles, values, values + angles, size, filter, interpolation, circle, out_span.data());
            }
            return ok;
        }, a_view, coord_view, out_view);
    if (!admissible) return nb::none();
    return output;
}

template<class T>
nb::object sart(const slimcv::bindings::array& a, const slimcv::bindings::array& theta, const slimcv::bindings::array& shifts,
                const nb::object& initial, const nb::object& clipping, double relaxation, bool weak_scalars) {
    if (!valid<T>(a, 2) || !valid<T>(theta, 1) || !valid<T>(shifts, 1)
        || a.shape(1) != theta.shape(0) || a.shape(1) != shifts.shape(0)
        || a.shape(0) < 4 || !(std::abs(relaxation) <= 1)) return nb::none();
    storage(a);
    storage(theta);
    storage(shifts);
    const int size = int(a.shape(0)), angles = int(a.shape(1));
    const bool has_clip = !clipping.is_none();
    const bool has_initial = !initial.is_none();
    if ((has_clip && !plain_array(clipping)) || (has_initial && !plain_array(initial))) return nb::none();
    slimcv::bindings::array clip = nb::steal<slimcv::bindings::array>(nullptr);
    slimcv::bindings::array image = nb::steal<slimcv::bindings::array>(nullptr);
    if (has_clip) {
        clip = nb::borrow<slimcv::bindings::array>(clipping);
        if (!valid<T>(clip, 1) || clip.shape(0) != 2) return nb::none();
        storage(clip);
    }
    if (has_initial) {
        image = nb::borrow<slimcv::bindings::array>(initial);
        if (!valid<T>(image, 2) || image.shape(0) != size || image.shape(1) != size) return nb::none();
        storage(image);
        if (bindings::spans_overlap(image, a) || bindings::spans_overlap(image, theta)
            || bindings::spans_overlap(image, shifts)
            || (has_clip && bindings::spans_overlap(image, clip))) return nb::none();
    } else {
        image = bindings::empty_c_array<T>({size, size});
    }
    slimcv::bindings::array_t<T> clipped = nb::steal<slimcv::bindings::array_t<T>>(nullptr);
    if (has_clip) {
        clipped = bindings::empty_c_array<T>({size, size});
    }
    const auto t_dtype = slimcv::bindings::dtype::of<T>();
    const bindings::ViewRequirements req{.writeable = true, .allow_buffers = false};
    const bindings::ValidatedView a_view(a, t_dtype, "tomography sinogram changed during allocation", req);
    const bindings::ValidatedView theta_view(theta, t_dtype, "tomography theta changed during allocation", req);
    const bindings::ValidatedView shifts_view(shifts, t_dtype, "tomography shifts changed during allocation", req);
    const bindings::ValidatedView image_view(image, t_dtype, "tomography image changed during allocation", req);
    auto run_sart = [&](const T* bounds, T* final_image) {
        return bindings::ValidatedView::with_gil_released<const T, const T, const T, T>(
            [&](auto in_span, auto theta_span, auto shifts_span, auto img_span) {
                const auto* input = in_span.data();
                const auto* angle_values = theta_span.data();
                const auto* shift_values = shifts_span.data();
                auto* estimate = img_span.data();
                bool ok = finite(input, Py_ssize_t(in_span.size()))
                    && (!has_initial || finite(estimate, Py_ssize_t(img_span.size())))
                    && (!has_clip || finite(bounds, 2))
                    && std::all_of(angle_values, angle_values + angles, [](T x) { return std::abs(x) <= T(360); })
                    && std::all_of(shift_values, shift_values + angles, [=](T x) { return std::abs(x) <= T(size); });
                if (ok) {
                    std::vector<T> sorted(angle_values, angle_values + angles);
                    std::sort(sorted.begin(), sorted.end());
                    ok = std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end();
                }
                if (ok) {
                    if (!has_initial) std::fill_n(estimate, std::size_t(size) * size, T(0));
                    iradon_sart_into(input, size, angles, angle_values, shift_values, T(relaxation), weak_scalars,
                                     estimate, bounds, final_image);
                }
                return ok;
            }, a_view, theta_view, shifts_view, image_view);
    };
    bool admissible;
    if (has_clip) {
        const Py_ssize_t img_shape[]{size, size};
        const Py_ssize_t clip_shape[]{2};
        bindings::revalidate_array(clip, t_dtype, clip_shape, 1, true, true, true, false, "tomography clip changed during allocation");
        bindings::revalidate_array(clipped, t_dtype, img_shape, 2, true, true, true, false, "tomography output changed during allocation");
        if (has_initial && (bindings::spans_overlap(image, a) || bindings::spans_overlap(image, theta)
            || bindings::spans_overlap(image, shifts) || bindings::spans_overlap(image, clip))) return nb::none();
        admissible = run_sart(data<T>(clip), clipped.mutable_data());
    } else {
        admissible = run_sart(nullptr, nullptr);
    }
    if (!admissible) return nb::none();
    if (has_clip) return clipped;
    return image;
}
}

void bind_tomography(nb::module_& module) {
    module.def("_tomography_storage", [](const nb::handle& input) {
        if (!plain_array(input)) throw nb::type_error("tomography requires an ordinary ndarray");
        storage(nb::borrow<slimcv::bindings::array>(input));
    });
    module.def("_tomography_radon", [](const nb::handle& input, const nb::handle& transform, bool circle) -> nb::object {
        if (!plain_array(input) || !plain_array(transform)) return nb::none();
        const auto a = nb::borrow<slimcv::bindings::array>(input);
        const auto coordinates = nb::borrow<slimcv::bindings::array>(transform);
        if (!valid<double>(coordinates, 2) || coordinates.shape(0) != 4) return nb::none();
        storage(coordinates);
        if (a.dtype().char_() == 'f') return forward<float>(a, coordinates, circle);
        return forward<double>(a, coordinates, circle);
    });
    module.def("_tomography_iradon", [](const nb::handle& input, const nb::handle& transform, int size,
                                        int filter, int interpolation, bool circle) -> nb::object {
        if (!plain_array(input) || !plain_array(transform)) return nb::none();
        const auto a = nb::borrow<slimcv::bindings::array>(input);
        const auto coordinates = nb::borrow<slimcv::bindings::array>(transform);
        if (!valid<double>(coordinates, 2) || coordinates.shape(0) != 2
            || filter < 0 || filter > int(TomographyFilter::none)
            || interpolation < 0 || interpolation > int(TomographyInterpolation::cubic)) return nb::none();
        storage(coordinates);
        const auto f = static_cast<TomographyFilter>(filter);
        const auto i = static_cast<TomographyInterpolation>(interpolation);
        if (a.dtype().char_() == 'f') return inverse<float>(a, coordinates, size, f, i, circle);
        return inverse<double>(a, coordinates, size, f, i, circle);
    });
    module.def("_tomography_sart", [](const nb::handle& input, const nb::handle& angles, const nb::handle& offset,
                                      const nb::object& initial, const nb::object& clipping, double relaxation,
                                      bool weak_scalars) -> nb::object {
        if (!plain_array(input) || !plain_array(angles) || !plain_array(offset)) return nb::none();
        const auto a = nb::borrow<slimcv::bindings::array>(input);
        const auto theta = nb::borrow<slimcv::bindings::array>(angles);
        const auto shifts = nb::borrow<slimcv::bindings::array>(offset);
        if (a.dtype().char_() == 'f') return sart<float>(a, theta, shifts, initial, clipping, relaxation, weak_scalars);
        return sart<double>(a, theta, shifts, initial, clipping, relaxation, weak_scalars);
    }, nb::arg("input"), nb::arg("angles"), nb::arg("offset"), nb::arg("initial").none(),
       nb::arg("clipping").none(), nb::arg("relaxation"), nb::arg("weak_scalars"));
}
