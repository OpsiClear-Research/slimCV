#pragma once

#include "bind_helpers.hpp"
#include "slimcv/runtime.hpp"

#include <nanobind/nanobind.h>

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace slimcv::bindings {

// Convert any array-like Python object to an ndarray (zero-copy when already ndarray).
inline array as_array(nanobind::handle obj, int min_ndim = 0) {
    array arr;
    if (is_exact_ndarray(obj) || PyArray_Check(obj.ptr())) {
        arr = nanobind::borrow<array>(obj);
    } else {
        PyObject* raw = PyArray_FROM_OTF(obj.ptr(), NPY_NOTYPE, NPY_ARRAY_ENSUREARRAY);
        if (!raw) throw nanobind::python_error();
        arr = nanobind::steal<array>(raw);
    }
    if (min_ndim > 0 && arr.ndim() < min_ndim) {
        throw nanobind::value_error(("expected array with at least " + std::to_string(min_ndim) + " dimensions").c_str());
    }
    return arr;
}

// Convert any array-like object to a C-contiguous, aligned, native-byteorder array of T
// (zero-copy borrow when the input already satisfies those requirements).
template <typename T>
inline array_t<T, array::c_style> as_c_array(
    nanobind::handle obj,
    bool allow_buffers = true,
    const char* error_message = "unable to convert input to contiguous typed array"
) {
    if (PyArray_Check(obj.ptr())) {
        const auto arr = nanobind::borrow<array>(obj);
        if (is_aligned_c(arr) &&
            arr.dtype().num() == dtype::num_of<T>() &&
            is_native_byteorder(arr.dtype())) {
            if (allow_buffers) check_array_storage_with_buffers(arr);
            else check_array_storage(arr);
            return nanobind::borrow<array_t<T, array::c_style>>(obj);
        }
        return prepare_aligned_typed_c_array<T>(arr, allow_buffers, error_message);
    }
    PyObject* raw = PyArray_FROM_OTF(
        obj.ptr(),
        dtype::num_of<T>(),
        NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED | NPY_ARRAY_FORCECAST | NPY_ARRAY_ENSUREARRAY);
    if (!raw) throw nanobind::python_error();
    auto res = nanobind::steal<array_t<T, array::c_style>>(raw);
    check_array_storage(res);
    return res;
}

template <typename T>
inline array_t<T> alloc_c_array(const std::vector<Py_ssize_t>& shape, bool zero_empty_strides = false) {
    return empty_c_array<T>(shape.data(), static_cast<int>(shape.size()), zero_empty_strides);
}

template <typename T>
inline array_t<T> alloc_c_array(std::initializer_list<Py_ssize_t> shape, bool zero_empty_strides = false) {
    return empty_c_array<T>(shape.begin(), static_cast<int>(shape.size()), zero_empty_strides);
}

inline array validate_out_array(
    nanobind::handle out,
    const std::vector<Py_ssize_t>& expected_shape,
    int expected_typenum
) {
    if (!PyArray_Check(out.ptr())) {
        throw nanobind::type_error("out must be a numpy.ndarray");
    }
    const auto arr = nanobind::borrow<array>(out);
    if ((arr.flags() & NPY_ARRAY_WRITEABLE) == 0) {
        throw nanobind::value_error("out array is read-only");
    }
    if (!shapes_equal(arr, expected_shape.data(), static_cast<Py_ssize_t>(expected_shape.size()))) {
        throw nanobind::value_error("out array has unexpected shape");
    }
    if (expected_typenum != NPY_NOTYPE &&
        (arr.dtype().num() != expected_typenum || !is_native_byteorder(arr.dtype()))) {
        throw nanobind::type_error("out array has unexpected dtype");
    }
    check_array_storage(arr);
    return arr;
}

inline Py_ssize_t normalize_axis(Py_ssize_t axis, Py_ssize_t ndim) {
    if (ndim <= 0) {
        throw nanobind::value_error("axis out of bounds for 0D array");
    }
    Py_ssize_t norm = axis < 0 ? axis + ndim : axis;
    if (norm < 0 || norm >= ndim) {
        throw nanobind::value_error("axis out of bounds for array dimension");
    }
    return norm;
}

inline std::optional<Py_ssize_t> resolve_channel_axis(nanobind::handle channel_axis, Py_ssize_t ndim) {
    if (channel_axis.is_none()) {
        return std::nullopt;
    }
    return normalize_axis(nanobind::cast<Py_ssize_t>(channel_axis), ndim);
}

inline int current_workers() {
    return slimcv::get_num_threads();
}

} // namespace slimcv::bindings

// Wave 1 native nanobind submodule registrars
void bind_api_util(nanobind::module_& m);
void bind_api_exposure(nanobind::module_& m);
void bind_api_registration(nanobind::module_& m);
void bind_api_draw(nanobind::module_& m);
void bind_api_data(nanobind::module_& m);
void bind_api_metrics(nanobind::module_& m);
void bind_api_color(nanobind::module_& m);

// Wave 2 native nanobind submodule registrars
void bind_api_morphology(nanobind::module_& m);
void bind_api_filters(nanobind::module_& m);
void bind_api_measure(nanobind::module_& m);

// Wave 3 native nanobind submodule registrars
void bind_api_transform(nanobind::module_& m);
void bind_api_feature(nanobind::module_& m);
void bind_api_segmentation(nanobind::module_& m);
void bind_api_restoration(nanobind::module_& m);
void bind_api_graph(nanobind::module_& m);
void bind_api_io(nanobind::module_& m);
void bind_api_future(nanobind::module_& m);
