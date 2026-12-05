#pragma once

#include <cstdint>
#include <limits>

#include "bind_numpy.hpp"

namespace slimcv::bindings {
namespace array_storage_detail {

inline Py_ssize_t itemsize(const PyArrayObject* raw) {
    return numpy_detail::descr_elsize(PyArray_DESCR(raw));
}

inline Py_ssize_t bounded_nbytes(const PyArrayObject* raw) {
    auto bytes = itemsize(raw);
    bool empty = false;
    const int nd = PyArray_NDIM(raw);
    const npy_intp* dims = PyArray_DIMS(raw);
    for (int axis = 0; axis < nd; ++axis) {
        if (dims[axis] < 0) return -1;
        empty |= dims[axis] == 0;
    }
    if (empty || bytes < 0) return bytes < 0 ? -1 : 0;
    for (int axis = 0; axis < nd; ++axis) {
        const auto extent = static_cast<Py_ssize_t>(dims[axis]);
        if (bytes > std::numeric_limits<Py_ssize_t>::max() / extent) return -1;
        bytes *= extent;
    }
    return bytes;
}

inline bool is_owned_contiguous(const PyArrayObject* raw) {
    PyObject* base = PyArray_BASE(raw);
    const int flags = PyArray_FLAGS(raw);
    return (!base || base == Py_None) &&
           (flags & NPY_ARRAY_OWNDATA) &&
           (flags & (NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_F_CONTIGUOUS));
}

} // namespace array_storage_detail

inline bool is_owned_contiguous_root(const array& value) {
    const auto* raw = value.array_ptr();
    if (!array_storage_detail::is_owned_contiguous(raw)) return false;
    const auto nbytes = array_storage_detail::bounded_nbytes(raw);
    const auto address = reinterpret_cast<std::uintptr_t>(PyArray_DATA(raw));
    return nbytes >= 0 && std::uintptr_t(nbytes) <=
           std::numeric_limits<std::uintptr_t>::max() - address;
}

void init_array_storage();
void release_array_storage() noexcept;
void check_array_storage_slow(const array& value, const char* context = "FFT");
void check_array_storage_with_buffers_slow(const array& value, const char* context = "FFT");

// Bounded ndarray chains and exact bytes roots.
inline void check_array_storage(const array& value) {
    if (is_owned_contiguous_root(value)) return;
    check_array_storage_slow(value, "FFT");
}

// Also accepts vetted contiguous bytearray, memoryview and mmap roots.
inline void check_array_storage_with_buffers(const array& value) {
    if (is_owned_contiguous_root(value)) return;
    check_array_storage_with_buffers_slow(value, "FFT");
}

// Both arrays must have passed storage validation.
bool spans_overlap(const array& a, const array& b);

inline bool is_exact_ndarray(nanobind::handle value) {
    return Py_TYPE(value.ptr()) == &PyArray_Type;
}

// Revalidate an array's layout, alignment, storage bounds, and shape after an
// allocation or Python callback before taking or reusing raw data pointers.
void revalidate_array(const array& arr,
                      const dtype& expected_dtype,
                      const Py_ssize_t* expected_shape,
                      Py_ssize_t expected_ndim,
                      bool require_c_style = true,
                      bool require_aligned = true,
                      bool require_writeable = false,
                      bool allow_buffers = true,
                      const char* message = "array metadata changed during allocation");

} // namespace slimcv::bindings
