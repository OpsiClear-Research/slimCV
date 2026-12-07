#pragma once

#ifndef NPY_NO_DEPRECATED_API
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#endif

#if !defined(PY_ARRAY_UNIQUE_SYMBOL) && !defined(SLIMCV_OWN_NUMPY_API)
#define PY_ARRAY_UNIQUE_SYMBOL slimcv_numpy_api
#endif
#if !defined(PY_UFUNC_UNIQUE_SYMBOL) && !defined(SLIMCV_OWN_NUMPY_API)
#define PY_UFUNC_UNIQUE_SYMBOL slimcv_ufunc_api
#endif

#if !defined(SLIMCV_IMPORT_NUMPY_ARRAY) && !defined(NO_IMPORT_ARRAY)
#define NO_IMPORT_ARRAY
#endif
#if !defined(SLIMCV_IMPORT_NUMPY_UFUNC) && !defined(NO_IMPORT_UFUNC)
#define NO_IMPORT_UFUNC
#endif

#include <nanobind/nanobind.h>
#include <numpy/arrayobject.h>

#include <array>
#include <bit>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

namespace slimcv::bindings {

namespace numpy_detail {

inline Py_ssize_t descr_elsize(const PyArray_Descr* descr) noexcept {
#ifdef NPY_2_0_API_VERSION
    return static_cast<Py_ssize_t>(PyDataType_ELSIZE(descr));
#else
    return static_cast<Py_ssize_t>(descr->elsize);
#endif
}

inline Py_ssize_t descr_alignment(const PyArray_Descr* descr) noexcept {
#ifdef NPY_2_0_API_VERSION
    return static_cast<Py_ssize_t>(PyDataType_ALIGNMENT(descr));
#else
    return static_cast<Py_ssize_t>(descr->alignment);
#endif
}

inline std::uint64_t descr_flags(const PyArray_Descr* descr) noexcept {
#ifdef NPY_2_0_API_VERSION
    return static_cast<std::uint64_t>(PyDataType_FLAGS(descr));
#else
    return static_cast<std::uint64_t>(static_cast<unsigned char>(descr->flags));
#endif
}

inline bool descr_has_fields(const PyArray_Descr* descr) noexcept {
#ifdef PyDataType_HASFIELDS
    return PyDataType_HASFIELDS(descr) != 0;
#elif defined(NPY_2_0_API_VERSION)
    return PyDataType_ISLEGACY(descr) && PyDataType_NAMES(descr) != nullptr;
#else
    return descr->names != nullptr;
#endif
}

inline PyObject* descr_metadata(const PyArray_Descr* descr) noexcept {
#ifdef NPY_2_0_API_VERSION
    return PyDataType_METADATA(descr);
#else
    return descr->metadata;
#endif
}

inline PyTypeObject* descr_typeobj(const PyArray_Descr* descr) noexcept {
#ifdef PyDataType_TYPEOBJ
    return PyDataType_TYPEOBJ(descr);
#else
    return descr->typeobj;
#endif
}

inline char descr_kind(const PyArray_Descr* descr) noexcept {
#ifdef PyDataType_KIND
    return PyDataType_KIND(descr);
#else
    return descr->kind;
#endif
}

inline char descr_type(const PyArray_Descr* descr) noexcept {
#ifdef PyDataType_TYPE
    return PyDataType_TYPE(descr);
#else
    return descr->type;
#endif
}

inline char descr_byteorder(const PyArray_Descr* descr) noexcept {
#ifdef PyDataType_BYTEORDER
    return PyDataType_BYTEORDER(descr);
#else
    return descr->byteorder;
#endif
}

inline int descr_typenum(const PyArray_Descr* descr) noexcept {
#ifdef PyDataType_TYPENUM
    return PyDataType_TYPENUM(descr);
#else
    return descr->type_num;
#endif
}

inline bool native_byteorder(char order) noexcept {
    return order == '=' || order == '|' ||
           (order == '<' && std::endian::native == std::endian::little) ||
           (order == '>' && std::endian::native == std::endian::big);
}

bool equiv_typenum(PyArray_Descr* descr, int typenum);
PyObject* ensure_typed(nanobind::handle input, int typenum, int flags);

inline PyArray_Descr* descr_from_object(PyObject* obj) {
    PyArray_Descr* descr = nullptr;
    if (!PyArray_DescrConverter(obj, &descr) || !descr)
        nanobind::detail::raise_python_or_cast_error();
    return descr;
}

template <typename T>
consteval int npy_typenum() {
    using U = std::remove_cv_t<T>;
    if constexpr (std::is_same_v<U, bool>) return NPY_BOOL;
    else if constexpr (std::is_same_v<U, float>) return NPY_FLOAT;
    else if constexpr (std::is_same_v<U, double>) return NPY_DOUBLE;
    else if constexpr (std::is_same_v<U, long double>) return NPY_LONGDOUBLE;
    else if constexpr (std::is_same_v<U, std::complex<float>>) return NPY_CFLOAT;
    else if constexpr (std::is_same_v<U, std::complex<double>>) return NPY_CDOUBLE;
    else if constexpr (std::is_same_v<U, PyObject*>) return NPY_OBJECT;
    else if constexpr (std::is_integral_v<U>) {
        if constexpr (sizeof(U) == 1) return std::is_signed_v<U> ? NPY_INT8 : NPY_UINT8;
        else if constexpr (sizeof(U) == 2) return std::is_signed_v<U> ? NPY_INT16 : NPY_UINT16;
        else if constexpr (sizeof(U) == 4) return std::is_signed_v<U> ? NPY_INT32 : NPY_UINT32;
        else if constexpr (sizeof(U) == 8) return std::is_signed_v<U> ? NPY_INT64 : NPY_UINT64;
        else static_assert(sizeof(U) == 0, "unsupported integral size for NumPy dtype");
    } else {
        static_assert(!std::is_same_v<U, U>, "unsupported C++ type for NumPy dtype");
    }
}

struct ShapeSpan {
    const Py_ssize_t* data = nullptr;
    Py_ssize_t size = 0;

    ShapeSpan() = default;
    ShapeSpan(std::span<const Py_ssize_t> values) noexcept
        : data(values.data()), size(static_cast<Py_ssize_t>(values.size())) {}
    ShapeSpan(const std::vector<Py_ssize_t>& values) noexcept
        : data(values.data()), size(static_cast<Py_ssize_t>(values.size())) {}
    // List-backed views are consumed by init_array within the calling expression.
    ShapeSpan(std::initializer_list<Py_ssize_t> values) noexcept
        : ShapeSpan(std::span<const Py_ssize_t>(values)) {}
    template <std::size_t N>
    ShapeSpan(const std::array<Py_ssize_t, N>& values) noexcept
        : data(values.data()), size(static_cast<Py_ssize_t>(N)) {}

    const Py_ssize_t* ptr() const noexcept { return data; }
};

} // namespace numpy_detail

class dtype : public nanobind::object {
public:
    constexpr static bool nb_typed = true;
    NB_OBJECT_DEFAULT(dtype, nanobind::object, "numpy.dtype", PyArray_DescrCheck)

    explicit dtype(const char* name)
        : dtype(nanobind::str(name)) {}

    explicit dtype(const std::string& name)
        : dtype(nanobind::str(name.data(), name.size())) {}

    explicit dtype(const nanobind::object& names,
                   const nanobind::object& formats,
                   const nanobind::object& offsets,
                   Py_ssize_t itemsize) {
        nanobind::dict spec;
        spec["names"] = names;
        spec["formats"] = formats;
        spec["offsets"] = offsets;
        spec["itemsize"] = nanobind::int_(itemsize);
        m_ptr = reinterpret_cast<PyObject*>(numpy_detail::descr_from_object(spec.ptr()));
    }

    static dtype from_args(nanobind::handle obj) {
        if (!obj.ptr())
            nanobind::detail::raise_type_error("invalid dtype argument");
        return nanobind::steal<dtype>(reinterpret_cast<PyObject*>(numpy_detail::descr_from_object(obj.ptr())));
    }

    template <typename T>
    static dtype of() {
        auto* descr = PyArray_DescrFromType(numpy_detail::npy_typenum<T>());
        if (!descr)
            nanobind::detail::raise_python_error();
        return nanobind::steal<dtype>(reinterpret_cast<PyObject*>(descr));
    }

    template <typename T>
    static constexpr int num_of() noexcept {
        return numpy_detail::npy_typenum<T>();
    }

    PyArray_Descr* descr() const noexcept {
        return reinterpret_cast<PyArray_Descr*>(m_ptr);
    }

    char kind() const noexcept { return numpy_detail::descr_kind(descr()); }
    char char_() const noexcept { return numpy_detail::descr_type(descr()); }
    char byteorder() const noexcept { return numpy_detail::descr_byteorder(descr()); }
    int num() const noexcept { return numpy_detail::descr_typenum(descr()); }
    Py_ssize_t itemsize() const noexcept { return numpy_detail::descr_elsize(descr()); }
    Py_ssize_t alignment() const noexcept { return numpy_detail::descr_alignment(descr()); }
    std::uint64_t flags() const noexcept { return numpy_detail::descr_flags(descr()); }
    bool has_fields() const noexcept { return numpy_detail::descr_has_fields(descr()); }

    bool equal(const dtype& other) const noexcept {
        return PyArray_EquivTypes(descr(), other.descr()) != 0;
    }

private:
    explicit dtype(const nanobind::str& name)
        : nanobind::object(reinterpret_cast<PyObject*>(numpy_detail::descr_from_object(name.ptr())),
                           nanobind::detail::steal_t{}) {}
};

class array : public nanobind::object {
public:
    constexpr static bool nb_typed = true;
    using ShapeContainer = std::vector<Py_ssize_t>;
    using StridesContainer = std::vector<Py_ssize_t>;

    enum Flags : int {
        c_style = NPY_ARRAY_C_CONTIGUOUS,
        f_style = NPY_ARRAY_F_CONTIGUOUS,
        forcecast = NPY_ARRAY_FORCECAST
    };

    NB_OBJECT_DEFAULT(array, nanobind::object, "numpy.ndarray", PyArray_Check)

    template <typename Int, std::enable_if_t<std::is_integral_v<Int>, int> = 0>
    array(const bindings::dtype& dt, Int count) {
        const Py_ssize_t dim = static_cast<Py_ssize_t>(count);
        init_array(dt, &dim, 1, nullptr, 0, nullptr, {});
    }

    array(const bindings::dtype& dt, const numpy_detail::ShapeSpan& shape) {
        init_array(dt, shape.ptr(), shape.size, nullptr, 0, nullptr, {});
    }

    array(const bindings::dtype& dt, const numpy_detail::ShapeSpan& shape,
          const numpy_detail::ShapeSpan& strides, const void* ptr = nullptr,
          nanobind::handle base = {}) {
        init_array(dt, shape.ptr(), shape.size, strides.ptr(), strides.size, ptr, base);
    }

    array(const bindings::dtype& dt, const numpy_detail::ShapeSpan& shape,
          const void* ptr, nanobind::handle base = {}) {
        init_array(dt, shape.ptr(), shape.size, nullptr, 0, ptr, base);
    }

    PyArrayObject* array_ptr() const noexcept {
        return reinterpret_cast<PyArrayObject*>(m_ptr);
    }

    const void* data() const noexcept { return PyArray_DATA(array_ptr()); }
    void* mutable_data() const noexcept { return PyArray_DATA(array_ptr()); }

    template <typename... Ix>
    const void* data(Ix... index) const noexcept {
        return static_cast<const unsigned char*>(data()) + byte_offset(index...);
    }

    template <typename... Ix>
    void* mutable_data(Ix... index) const noexcept {
        return static_cast<unsigned char*>(mutable_data()) + byte_offset(index...);
    }

    Py_ssize_t ndim() const noexcept { return static_cast<Py_ssize_t>(PyArray_NDIM(array_ptr())); }
    const Py_ssize_t* shape() const noexcept {
        return reinterpret_cast<const Py_ssize_t*>(PyArray_DIMS(array_ptr()));
    }
    Py_ssize_t shape(Py_ssize_t axis) const noexcept {
        return static_cast<Py_ssize_t>(PyArray_DIM(array_ptr(), static_cast<int>(axis)));
    }
    const Py_ssize_t* strides() const noexcept {
        return reinterpret_cast<const Py_ssize_t*>(PyArray_STRIDES(array_ptr()));
    }
    Py_ssize_t strides(Py_ssize_t axis) const noexcept {
        return static_cast<Py_ssize_t>(PyArray_STRIDE(array_ptr(), static_cast<int>(axis)));
    }
    Py_ssize_t size() const noexcept { return static_cast<Py_ssize_t>(PyArray_SIZE(array_ptr())); }
    Py_ssize_t nbytes() const noexcept { return static_cast<Py_ssize_t>(PyArray_NBYTES(array_ptr())); }
    Py_ssize_t itemsize() const noexcept {
        return numpy_detail::descr_elsize(PyArray_DESCR(array_ptr()));
    }
    bindings::dtype dtype() const {
        return nanobind::borrow<bindings::dtype>(reinterpret_cast<PyObject*>(PyArray_DESCR(array_ptr())));
    }
    int flags() const noexcept { return PyArray_FLAGS(array_ptr()); }
    bool writeable() const noexcept { return PyArray_CHKFLAGS(array_ptr(), NPY_ARRAY_WRITEABLE) != 0; }
    bool owndata() const noexcept { return PyArray_CHKFLAGS(array_ptr(), NPY_ARRAY_OWNDATA) != 0; }
    nanobind::object base() const {
        return nanobind::borrow<nanobind::object>(PyArray_BASE(array_ptr()));
    }

    array squeeze() const {
        PyObject* result = PyArray_Squeeze(array_ptr());
        if (!result)
            nanobind::detail::raise_python_error();
        return nanobind::steal<array>(result);
    }

    static array ensure(nanobind::handle h, int extra_flags = 0) {
        if (!h.ptr())
            return {};
        PyObject* result = PyArray_FromAny(
            h.ptr(), nullptr, 0, 0, extra_flags | NPY_ARRAY_ENSUREARRAY, nullptr);
        if (!result) {
            PyErr_Clear();
            return {};
        }
        return nanobind::steal<array>(result);
    }

protected:
    template <typename... Ix>
    std::ptrdiff_t byte_offset(Ix... index) const noexcept {
        std::ptrdiff_t offset = 0;
        Py_ssize_t axis = 0;
        ((offset += static_cast<std::ptrdiff_t>(index) * static_cast<std::ptrdiff_t>(strides(axis++))), ...);
        return offset;
    }

    void init_array(const bindings::dtype& dt, const Py_ssize_t* shape_data,
                    Py_ssize_t shape_count, const Py_ssize_t* stride_data,
                    Py_ssize_t stride_count, const void* ptr, nanobind::handle base);
};

template <typename T, int ExtraFlags = array::forcecast>
class array_t : public array {
public:
    constexpr static bool nb_typed = true;
    static constexpr auto Name = nanobind::detail::const_name("numpy.ndarray");

    array_t() = default;
    array_t(nanobind::handle h, nanobind::detail::borrow_t)
        : array(h, nanobind::detail::borrow_t{}) {}
    array_t(nanobind::handle h, nanobind::detail::steal_t)
        : array(h, nanobind::detail::steal_t{}) {}

    template <typename Int, std::enable_if_t<std::is_integral_v<Int>, int> = 0>
    explicit array_t(Int count)
        : array(bindings::dtype::of<T>(), static_cast<Py_ssize_t>(count)) {}

    array_t(const numpy_detail::ShapeSpan& shape)
        : array(bindings::dtype::of<T>(), shape) {}

    array_t(const numpy_detail::ShapeSpan& shape, const numpy_detail::ShapeSpan& strides,
            const T* ptr = nullptr, nanobind::handle base = {})
        : array(bindings::dtype::of<T>(), shape, strides, ptr, base) {}

    array_t(const numpy_detail::ShapeSpan& shape, const T* ptr, nanobind::handle base = {})
        : array(bindings::dtype::of<T>(), shape, ptr, base) {}

    const T* data() const noexcept { return static_cast<const T*>(array::data()); }
    T* mutable_data() const noexcept { return static_cast<T*>(array::mutable_data()); }

    template <typename... Ix>
    const T* data(Ix... index) const noexcept {
        return static_cast<const T*>(array::data(index...));
    }

    template <typename... Ix>
    T* mutable_data(Ix... index) const noexcept {
        return static_cast<T*>(array::mutable_data(index...));
    }

    static bool check_(nanobind::handle h) {
        if (!h.ptr() || !PyArray_Check(h.ptr()))
            return false;
        auto* arr = reinterpret_cast<PyArrayObject*>(h.ptr());
        constexpr int order_mask = ExtraFlags & (array::c_style | array::f_style);
        if constexpr (order_mask != 0) {
            if ((PyArray_FLAGS(arr) & order_mask) == 0)
                return false;
        }
        auto* descr = PyArray_DESCR(arr);
        constexpr int typenum = numpy_detail::npy_typenum<T>();
        if (numpy_detail::descr_typenum(descr) == typenum &&
            numpy_detail::native_byteorder(numpy_detail::descr_byteorder(descr)) &&
            !numpy_detail::descr_has_fields(descr))
            return true;
        return numpy_detail::equiv_typenum(descr, typenum);
    }

    static array_t ensure(nanobind::handle h) {
        return nanobind::steal<array_t>(
            numpy_detail::ensure_typed(h, numpy_detail::npy_typenum<T>(), ExtraFlags));
    }
};

inline nanobind::tuple sized_tuple(Py_ssize_t size) {
    PyObject* raw = PyTuple_New(size);
    if (!raw)
        nanobind::detail::raise_python_error();
    return nanobind::steal<nanobind::tuple>(raw);
}

inline void tuple_set_item(nanobind::tuple& t, Py_ssize_t index, nanobind::handle value) {
    PyTuple_SET_ITEM(t.ptr(), index, value.inc_ref().ptr());
}

inline nanobind::list sized_list(Py_ssize_t size) {
    PyObject* raw = PyList_New(size);
    if (!raw)
        nanobind::detail::raise_python_error();
    return nanobind::steal<nanobind::list>(raw);
}

inline void list_set_item(nanobind::list& l, Py_ssize_t index, nanobind::handle value) {
    PyList_SET_ITEM(l.ptr(), index, value.inc_ref().ptr());
}

inline array cast_array(nanobind::handle h) {
    if (!h.ptr() || h.is_none())
        throw nanobind::cast_error();
    if (PyArray_Check(h.ptr()))
        return nanobind::borrow<array>(h);
    PyObject* result = PyArray_FromAny(
        h.ptr(), nullptr, 0, 0, NPY_ARRAY_ENSUREARRAY, nullptr);
    if (!result)
        nanobind::detail::raise_python_or_cast_error();
    return nanobind::steal<array>(result);
}

} // namespace slimcv::bindings

namespace nanobind::detail {

template <> struct has_arg_defaults<nanobind::object> : std::true_type {};
template <> struct has_arg_defaults<nanobind::handle> : std::true_type {};

template <>
struct type_caster<slimcv::bindings::dtype> {
    NB_TYPE_CASTER(slimcv::bindings::dtype, slimcv::bindings::dtype::Name)

    type_caster() : value() {}

    bool from_python(handle src, uint32_t flags, cleanup_list*) noexcept {
        if (!src.ptr() || src.is_none())
            return false;
        if (Value::check_(src)) {
            value = borrow<Value>(src);
            return true;
        }
        if (!(flags & cast_flags::convert))
            return false;
        PyArray_Descr* descr = nullptr;
        if (!PyArray_DescrConverter(src.ptr(), &descr) || !descr) {
            PyErr_Clear();
            return false;
        }
        value = steal<Value>(reinterpret_cast<PyObject*>(descr));
        return true;
    }

    static handle from_cpp(Value&& src, rv_policy, cleanup_list*) noexcept {
        return src.release();
    }

    static handle from_cpp(const Value& src, rv_policy, cleanup_list*) noexcept {
        return src.inc_ref();
    }
};

template <>
struct type_caster<slimcv::bindings::array> {
    NB_TYPE_CASTER(slimcv::bindings::array, slimcv::bindings::array::Name)

    type_caster() : value() {}

    bool from_python(handle src, uint32_t, cleanup_list*) noexcept {
        if (!src.ptr() || !Value::check_(src))
            return false;
        value = borrow<Value>(src);
        return true;
    }

    static handle from_cpp(Value&& src, rv_policy, cleanup_list*) noexcept {
        return src.release();
    }

    static handle from_cpp(const Value& src, rv_policy, cleanup_list*) noexcept {
        return src.inc_ref();
    }
};

template <typename T, int ExtraFlags>
struct type_caster<slimcv::bindings::array_t<T, ExtraFlags>> {
    using Array = slimcv::bindings::array_t<T, ExtraFlags>;
    NB_TYPE_CASTER(Array, Array::Name)

    type_caster() : value() {}

    bool from_python(handle src, uint32_t flags, cleanup_list*) noexcept {
        if (!src.ptr() || src.is_none())
            return false;
        if (Value::check_(src)) {
            value = borrow<Value>(src);
            return true;
        }
        if (!(flags & cast_flags::convert))
            return false;
        value = Value::ensure(src);
        return static_cast<bool>(value);
    }

    static handle from_cpp(Value&& src, rv_policy, cleanup_list*) noexcept {
        return src.release();
    }

    static handle from_cpp(const Value& src, rv_policy, cleanup_list*) noexcept {
        return src.inc_ref();
    }
};

} // namespace nanobind::detail
