#pragma once

#include "bind_array_storage.hpp"

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace slimcv::bindings {

inline constexpr int numpy_max_rank = 64;

inline bool is_c_contiguous(const array& arr) {
    return (arr.flags() & array::c_style) != 0;
}

inline bool is_aligned(const array& arr) {
    return (arr.flags() & NPY_ARRAY_ALIGNED) != 0;
}

inline bool is_aligned_c(const array& arr) {
    constexpr int flags = int(array::c_style) | int(NPY_ARRAY_ALIGNED);
    return (arr.flags() & flags) == flags;
}

inline bool has_object(const dtype& dt) {
    return (dt.flags() & 0x01u) != 0;
}

inline bool has_metadata(const dtype& dt) {
    return numpy_detail::descr_metadata(dt.descr()) != nullptr;
}

inline nanobind::handle dtype_typeobj(const dtype& dt) {
    return reinterpret_cast<PyObject*>(numpy_detail::descr_typeobj(dt.descr()));
}

inline bool is_native_byteorder(char order) {
    return numpy_detail::native_byteorder(order);
}

inline bool is_native_byteorder(const dtype& dt) {
    if (dt.num() == NPY_VOID)
        return nanobind::cast<bool>(dt.attr("isnative"));
    return is_native_byteorder(dt.byteorder());
}

inline bool is_native_byteorder(const array& arr) {
    return is_native_byteorder(arr.dtype());
}

enum class ArrayOrder { c = 0, fortran = 1, keep = 2 };

template <typename Array>
Array copy_array(const Array& arr, ArrayOrder order = ArrayOrder::c) {
    auto* result = PyArray_NewCopy(arr.array_ptr(), static_cast<NPY_ORDER>(order));
    if (!result) throw nanobind::python_error();
    return nanobind::steal<Array>(result);
}

inline bool shapes_equal(const array& a, const array& b) {
    const auto ndim = a.ndim();
    if (b.ndim() != ndim) return false;
    for (Py_ssize_t axis = 0; axis < ndim; ++axis) {
        if (a.shape(axis) != b.shape(axis)) return false;
    }
    return true;
}

inline bool shapes_equal(const array& a, const Py_ssize_t* shape, Py_ssize_t ndim) {
    if (a.ndim() != ndim) return false;
    for (Py_ssize_t axis = 0; axis < ndim; ++axis) {
        if (a.shape(axis) != shape[axis]) return false;
    }
    return true;
}

nanobind::tuple snapshot_sequence_tuple(nanobind::handle sequence, const char* type_error_msg);

struct ViewRequirements {
    bool writeable = false;
    bool allow_buffers = true;
    bool match_strides = false;
    bool match_data = false;
    bool require_c_style = true;
    bool require_aligned = true;
    bool require_native = true;
};

// Private binding view of aligned, C-contiguous, native primitive storage.
// Capture metadata under the GIL and borrow only for a synchronous native call.
class ValidatedView {
public:
    ValidatedView(const array& owner, const bindings::dtype& dt,
                  const char* message, ViewRequirements requirements = {});

    ValidatedView(const ValidatedView&) = delete;
    ValidatedView& operator=(const ValidatedView&) = delete;

    template<class... T, class Function, std::same_as<ValidatedView>... Views>
        requires (sizeof...(T) == sizeof...(Views) && std::invocable<Function, std::span<T>...>)
    static auto with_gil_released(Function&& invoke, const Views&... views) {
        auto spans = std::tuple{views.template borrow_span<T>()...};
        nanobind::gil_scoped_release release;
        return std::apply(std::forward<Function>(invoke), std::move(spans));
    }

    template<class... T, class Function, std::same_as<ValidatedView>... Views>
        requires (sizeof...(T) == sizeof...(Views) && std::invocable<Function, std::span<T>...>)
    static auto with_optional_gil_released(bool release_gil, Function&& invoke, const Views&... views) {
        auto spans = std::tuple{views.template borrow_span<T>()...};
        std::optional<nanobind::gil_scoped_release> release;
        if (release_gil) release.emplace();
        return std::apply(std::forward<Function>(invoke), std::move(spans));
    }

    void validate(const char* override_message = nullptr) const;
    const void* data() const { return owner_.data(); }
    void* mutable_data() const { return owner_.mutable_data(); }
    Py_ssize_t size() const { return owner_.size(); }
    const bindings::dtype& dtype() const { return dtype_; }
    Py_ssize_t itemsize() const { return dtype_.itemsize(); }
    Py_ssize_t ndim() const { return ndim_; }
    const Py_ssize_t* shape_data() const { return dimensions_.data(); }
    const Py_ssize_t* strides_data() const { return strides_.data(); }

private:
    std::size_t validate_bytes(bool write_access, std::size_t element_size,
                               const char* override_message = nullptr) const;

    template<class T>
    std::span<T> borrow_span() const {
        constexpr bool byte_view = std::same_as<std::remove_const_t<T>, std::byte>;
        const auto bytes = validate_bytes(!std::is_const_v<T>, byte_view ? 0 : sizeof(T));
        if constexpr (std::is_const_v<T>) {
            return {static_cast<T*>(owner_.data()), bytes / sizeof(T)};
        } else {
            return {static_cast<T*>(owner_.mutable_data()), bytes / sizeof(T)};
        }
    }

    const array owner_;
    const bindings::dtype dtype_;
    const Py_ssize_t ndim_;
    const char* const message_;
    const ViewRequirements requirements_;
    std::array<Py_ssize_t, numpy_max_rank> dimensions_;
    std::array<Py_ssize_t, numpy_max_rank> strides_;
    const void* data_identity_ = nullptr;
};

array try_prepare_aligned_c_array(
        nanobind::handle object,
        bool allow_buffers = true);

array prepare_aligned_c_array(
        nanobind::handle object,
        bool allow_buffers = true,
        const char* error_message = "unable to make array contiguous");

template <typename T, int EnsureFlags = array::c_style | array::forcecast>
inline array_t<T, array::c_style> prepare_aligned_typed_c_array(
        const array& input,
        bool allow_buffers = true,
        const char* error_message = "unable to prepare contiguous typed array") {
    if (allow_buffers) check_array_storage_with_buffers(input);
    else check_array_storage(input);
    auto ensured = array_t<T, EnsureFlags>::ensure(input);
    if (!ensured) throw nanobind::type_error(error_message);
    auto result = nanobind::steal<array_t<T, array::c_style>>(ensured.release());
    if (!is_aligned(result)) result = copy_array(result);
    return result;
}

class optional_gil_release {
public:
    explicit optional_gil_release(bool release) {
        if (release) guard_.emplace();
    }

    optional_gil_release(const optional_gil_release&) = delete;
    optional_gil_release& operator=(const optional_gil_release&) = delete;

private:
    std::optional<nanobind::gil_scoped_release> guard_;
};

array empty_array(const dtype& dt,
                  const Py_ssize_t* shape,
                  const Py_ssize_t* strides, int ndim);

// Match py::array's explicit C strides, including its handling of empty axes.
// A caller matching np.empty instead can request zero strides on empty arrays.
array empty_c_array(const dtype& dt,
                    const Py_ssize_t* shape, int ndim,
                    bool zero_empty_strides = false);

array empty_f_array(const dtype& dt,
                    const Py_ssize_t* shape, int ndim,
                    bool zero_empty_strides = false);

template <typename T>
array_t<T> empty_c_array(const Py_ssize_t* shape, int ndim,
                         bool zero_empty_strides = false) {
    auto result = empty_c_array(dtype::of<T>(), shape, ndim, zero_empty_strides);
    return nanobind::steal<array_t<T>>(result.release());
}

template <typename T, std::size_t Rank>
array_t<T> empty_c_array(const Py_ssize_t (&shape)[Rank]) {
    return empty_c_array<T>(shape, static_cast<int>(Rank));
}

namespace numpy_detail {
array wrap_array_view(const array& owner, const Py_ssize_t* shape,
                      const Py_ssize_t* strides, int ndim, const void* data);
}

// Wrap a strided view of an existing ndarray, keeping its dtype and retaining
// the base with the same flags as an owner-backed view.
template <std::size_t Rank>
array array_view(const array& owner,
                 const Py_ssize_t (&shape)[Rank],
                 const Py_ssize_t (&strides)[Rank], const void* data) {
    return numpy_detail::wrap_array_view(owner, shape, strides, static_cast<int>(Rank), data);
}

} // namespace slimcv::bindings
