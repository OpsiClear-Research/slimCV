#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <string>

namespace nb = nanobind;
namespace bindings = slimcv::bindings;

namespace {
namespace storage = slimcv::bindings::array_storage_detail;
constexpr auto address_limit = std::numeric_limits<std::uintptr_t>::max();

PyObject* g_mmap_type = nullptr;

PyObject* mmap_type() {
    if (!g_mmap_type) {
        nb::object mod = nb::module_::import_("mmap");
        nb::object cls = mod.attr("mmap");
        g_mmap_type = cls.release().ptr();
    }
    return g_mmap_type;
}

bool is_ndarray(PyObject* object) {
    return PyArray_Check(object);
}

bool trusted_buffer_owner(PyObject* object) {
    return PyBytes_CheckExact(object) || PyByteArray_CheckExact(object) ||
           PyMemoryView_Check(object) || is_ndarray(object) ||
           reinterpret_cast<PyObject*>(Py_TYPE(object)) == mmap_type();
}

struct BufferLease {
    Py_buffer view{};
    ~BufferLease() {
        if (view.obj) PyBuffer_Release(&view);
    }
};

struct Span {
    std::uintptr_t begin, end;
};

[[noreturn]] void throw_context(const char* context, const char* suffix) {
    const char* prefix = (context && *context) ? context : "FFT";
    throw nb::value_error((std::string(prefix) + suffix).c_str());
}

Span array_span(const PyArrayObject* raw, const char* context) {
    const int nd = PyArray_NDIM(raw);
    const npy_intp* dims = PyArray_DIMS(raw);
    const npy_intp* strides = PyArray_STRIDES(raw);
    bool empty = false;
    for (int axis = 0; axis < nd; ++axis) {
        if (dims[axis] < 0)
            throw nb::value_error((std::string("negative ") + (context && *context ? context : "FFT") + " extent").c_str());
        empty |= dims[axis] == 0;
    }
    if (empty) return {};
    std::uintptr_t low = 0, high = 0;
    for (int axis = 0; axis < nd; ++axis) {
        const auto stride = strides[axis];
        const auto magnitude = stride < 0 ? std::uintptr_t(-(stride + 1)) + 1 : std::uintptr_t(stride);
        auto& extent = stride < 0 ? low : high;
        const auto count = std::uintptr_t(dims[axis] - 1);
        if (count && magnitude > (address_limit - extent) / count)
            throw_context(context, " extent overflows");
        extent += count * magnitude;
    }
    const auto data = reinterpret_cast<std::uintptr_t>(PyArray_DATA(raw));
    const auto bytes = storage::itemsize(raw);
    if (low > data || high > address_limit - data ||
        bytes < 0 || std::uintptr_t(bytes) > address_limit - data - high)
        throw_context(context, " escapes owner allocation");
    return {data - low, data + high + std::uintptr_t(bytes)};
}

bool is_owned_dense_layout(const PyArrayObject* raw, Py_ssize_t bytes) {
    if (storage::is_owned_contiguous(raw)) return true;
    PyObject* base = PyArray_BASE(raw);
    if ((base && base != Py_None) ||
        !(PyArray_FLAGS(raw) & NPY_ARRAY_OWNDATA) || bytes < 0) {
        return false;
    }
    if (bytes == 0) return true;
    const auto elem = storage::itemsize(raw);
    const int nd = PyArray_NDIM(raw);
    const npy_intp* dims = PyArray_DIMS(raw);
    const npy_intp* strides = PyArray_STRIDES(raw);
    if (elem <= 0 || nd < 0 || nd > 64) return false;
    std::pair<Py_ssize_t, Py_ssize_t> axes[64];
    std::size_t n = 0;
    for (int i = 0; i < nd; ++i) {
        if (dims[i] > 1) {
            if (strides[i] <= 0) return false;
            axes[n++] = {strides[i], dims[i]};
        }
    }
    std::sort(axes, axes + n);
    Py_ssize_t expected = elem;
    for (std::size_t i = 0; i < n; ++i) {
        if (axes[i].first != expected) return false;
        if (axes[i].second > std::numeric_limits<Py_ssize_t>::max() / expected) return false;
        expected *= axes[i].second;
    }
    return expected == bytes;
}

void check_storage_slow(PyObject* input, bool allow_buffers, const char* context, unsigned buffer_depth = 0) {
    if (buffer_depth == 64) throw nb::value_error("Array storage owner cycle");
    PyObject* chain[64];
    std::size_t count = 0;
    PyObject* current = input;
    PyObject* buffer_root = nullptr;
    while (count < std::size(chain)) {
        if (std::find(chain, chain + count, current) != chain + count) {
            if (allow_buffers) throw nb::value_error("Array storage owner cycle");
            throw_context(context, " owner cycle");
        }
        chain[count++] = current;
        PyObject* base = PyArray_BASE(reinterpret_cast<const PyArrayObject*>(current));
        if (!base || base == Py_None) break;
        if (is_ndarray(base)) {
            current = base;
            continue;
        }
        if (!PyBytes_CheckExact(base) && (!allow_buffers || !trusted_buffer_owner(base)))
            throw_context(context, " requires ndarray-backed storage");
        buffer_root = base;
        break;
    }
    std::uintptr_t root;
    Py_ssize_t bytes;
    BufferLease lease;
    if (!buffer_root) {
        const auto* raw = reinterpret_cast<const PyArrayObject*>(current);
        bytes = storage::bounded_nbytes(raw);
        if (!is_owned_dense_layout(raw, bytes))
            throw_context(context, " requires bounded contiguous root");
        root = reinterpret_cast<std::uintptr_t>(PyArray_DATA(raw));
        if (bytes < 0 && allow_buffers) throw nb::value_error("Invalid array owner size");
    } else if (PyBytes_CheckExact(buffer_root)) {
        root = reinterpret_cast<std::uintptr_t>(PyBytes_AS_STRING(buffer_root));
        bytes = PyBytes_GET_SIZE(buffer_root);
        if (bytes < 0 && allow_buffers) throw nb::value_error("Invalid bytes owner size");
    } else if (PyByteArray_CheckExact(buffer_root)) {
        root = reinterpret_cast<std::uintptr_t>(PyByteArray_AS_STRING(buffer_root));
        bytes = PyByteArray_GET_SIZE(buffer_root);
        if (bytes < 0) throw nb::value_error("Invalid bytearray owner size");
    } else {
        if (PyObject_GetBuffer(buffer_root, &lease.view, PyBUF_FULL_RO) != 0) {
            PyErr_Clear();
            throw_context(context, " requires ndarray-backed storage");
        }
        PyObject* exporter = nullptr;
        if (PyMemoryView_Check(buffer_root)) {
            if (!PyBuffer_IsContiguous(&lease.view, 'A') || lease.view.len < 0)
                throw_context(context, " requires contiguous buffer storage");
            exporter = PyMemoryView_GET_BUFFER(buffer_root)->obj;
            const bool cython_slice = exporter &&
                (Py_TYPE(exporter)->tp_flags & Py_TPFLAGS_HEAPTYPE) == 0 &&
                Py_TYPE(exporter)->tp_name &&
                std::strstr(Py_TYPE(exporter)->tp_name, "_memoryviewslice") != nullptr;
            if (exporter && !trusted_buffer_owner(exporter) && !cython_slice)
                throw_context(context, " requires ndarray-backed storage");
        }
        root = reinterpret_cast<std::uintptr_t>(lease.view.buf);
        bytes = lease.view.len;
        if (bytes < 0) throw nb::value_error("Invalid buffer owner size");
        if (bytes && exporter && is_ndarray(exporter)) {
            check_storage_slow(exporter, true, context, buffer_depth + 1);
            const auto owner = array_span(reinterpret_cast<const PyArrayObject*>(exporter), context);
            if (root < owner.begin || root > owner.end ||
                std::uintptr_t(bytes) > owner.end - root)
                throw_context(context, " escapes owner allocation");
        }
    }

    if (bytes < 0 || std::uintptr_t(bytes) > address_limit - root)
        throw_context(context, " root overflows");
    const auto end = root + std::uintptr_t(bytes);
    for (std::size_t i = 0; i < count; ++i) {
        const auto span = array_span(reinterpret_cast<const PyArrayObject*>(chain[i]), context);
        if (span.end && (span.begin < root || span.end > end))
            throw_context(context, " escapes owner allocation");
    }
}
} // namespace

namespace slimcv::bindings {

void init_array_storage() {
    mmap_type();
}

void release_array_storage() noexcept {
    Py_CLEAR(g_mmap_type);
}

void check_array_storage_slow(const array& value, const char* context) {
    check_storage_slow(value.ptr(), false, context);
}

void check_array_storage_with_buffers_slow(const array& value, const char* context) {
    check_storage_slow(value.ptr(), true, context);
}

bool spans_overlap(const array& a, const array& b) {
    const auto first = array_span(a.array_ptr(), "FFT");
    const auto second = array_span(b.array_ptr(), "FFT");
    return first.begin < first.end && second.begin < second.end &&
           first.begin < second.end && second.begin < first.end;
}

void revalidate_array(const array& arr,
                      const dtype& expected_dtype,
                      const Py_ssize_t* expected_shape,
                      Py_ssize_t expected_ndim,
                      bool require_c_style,
                      bool require_aligned,
                      bool require_writeable,
                      bool allow_buffers,
                      const char* message) {
    if (!shapes_equal(arr, expected_shape, expected_ndim))
        throw nb::value_error(message);
    if (PyArray_DESCR(arr.array_ptr()) != expected_dtype.descr() && !arr.dtype().equal(expected_dtype))
        throw nb::value_error(message);
    const int flags = arr.flags();
    if (require_c_style && !(flags & array::c_style))
        throw nb::value_error(message);
    if (require_aligned && !(flags & NPY_ARRAY_ALIGNED))
        throw nb::value_error(message);
    if (require_writeable && !(flags & NPY_ARRAY_WRITEABLE))
        throw nb::value_error(message);
    if (allow_buffers) check_array_storage_with_buffers(arr);
    else check_array_storage(arr);
}

bool numpy_detail::equiv_typenum(PyArray_Descr* descr, int typenum) {
    auto* expected = PyArray_DescrFromType(typenum);
    if (!expected) nb::detail::raise_python_error();
    const auto owned = nb::steal<dtype>(reinterpret_cast<PyObject*>(expected));
    return PyArray_EquivTypes(descr, owned.descr()) != 0;
}

PyObject* numpy_detail::ensure_typed(nb::handle input, int typenum, int flags) {
    if (!input.ptr()) return nullptr;
    auto* descr = PyArray_DescrFromType(typenum);
    if (!descr) nb::detail::raise_python_error();
    const auto owned = nb::steal<dtype>(reinterpret_cast<PyObject*>(descr));
    auto* result = PyArray_FromAny(input.ptr(), reinterpret_cast<PyArray_Descr*>(owned.inc_ref().ptr()),
                                  0, 0, flags | NPY_ARRAY_ENSUREARRAY, nullptr);
    if (!result) PyErr_Clear();
    return result;
}

nb::tuple snapshot_sequence_tuple(nb::handle sequence, const char* type_error_msg) {
    if (PyTuple_CheckExact(sequence.ptr())) return nb::borrow<nb::tuple>(sequence);
    auto* raw = PySequence_Tuple(sequence.ptr());
    if (!raw) [[unlikely]] {
        if (PyErr_ExceptionMatches(PyExc_TypeError)) PyErr_SetString(PyExc_TypeError, type_error_msg);
        throw nb::python_error();
    }
    return nb::steal<nb::tuple>(raw);
}

ValidatedView::ValidatedView(const array& owner, const bindings::dtype& dt,
                             const char* message, ViewRequirements requirements)
    : owner_(owner), dtype_(dt), ndim_(owner.ndim()), message_(message),
      requirements_(requirements) {
    if (ndim_ < 0 || ndim_ > numpy_max_rank) [[unlikely]] throw nb::value_error(message_);
    if (ndim_ != 0) {
        std::copy_n(owner_.shape(), ndim_, dimensions_.begin());
        if (requirements_.match_strides) {
            std::copy_n(owner_.strides(), ndim_, strides_.begin());
        }
    }
    if (requirements_.match_data) data_identity_ = owner_.data();
}

void ValidatedView::validate(const char* override_message) const {
    (void)validate_bytes(requirements_.writeable, 0, override_message);
}

std::size_t ValidatedView::validate_bytes(bool write_access, std::size_t element_size,
                                          const char* override_message) const {
    const char* const msg = override_message ? override_message : message_;
    const auto dt = owner_.dtype();
    if ((!dt.is(dtype_) &&
         (dt.kind() != dtype_.kind() || dt.itemsize() != dtype_.itemsize() ||
          !PyArray_EquivTypes(dt.descr(), dtype_.descr()))) ||
        (requirements_.require_native && !is_native_byteorder(dt.byteorder())) ||
        (element_size != 0 && static_cast<std::size_t>(dt.itemsize()) != element_size)) [[unlikely]] {
        throw nb::value_error(msg);
    }
    revalidate_array(owner_, dt, dimensions_.data(), ndim_,
                     requirements_.require_c_style, requirements_.require_aligned, false,
                     requirements_.allow_buffers, msg);
    if ((requirements_.match_strides && ndim_ != 0 &&
         !std::equal(strides_.begin(), strides_.begin() + ndim_, owner_.strides())) ||
        (requirements_.match_data && data_identity_ != owner_.data())) [[unlikely]] {
        throw nb::value_error(msg);
    }
    if ((write_access || requirements_.writeable) && (!requirements_.writeable || !owner_.writeable())) [[unlikely]] {
        throw nb::value_error("array is not writeable");
    }
    const auto bytes = array_storage_detail::bounded_nbytes(owner_.array_ptr());
    if (bytes < 0) [[unlikely]] throw nb::value_error(msg);
    return static_cast<std::size_t>(bytes);
}

array try_prepare_aligned_c_array(nb::handle object, bool allow_buffers) {
    auto arr = array::ensure(object);
    if (!arr) return {};
    if (allow_buffers) check_array_storage_with_buffers(arr);
    else check_array_storage(arr);
    if (!is_c_contiguous(arr)) {
        arr = array::ensure(arr, array::c_style);
        if (!arr) return {};
    }
    if (!is_aligned(arr)) arr = copy_array(arr);
    return arr;
}

array prepare_aligned_c_array(nb::handle object, bool allow_buffers, const char* error_message) {
    auto arr = try_prepare_aligned_c_array(object, allow_buffers);
    if (!arr) throw nb::type_error(error_message);
    return arr;
}

array empty_array(const dtype& dt,
                  const Py_ssize_t* shape,
                  const Py_ssize_t* strides, int ndim) {
    npy_intp dimensions[numpy_max_rank];
    const auto* numpy_shape = reinterpret_cast<const npy_intp*>(shape);
    if (ndim > 0 && ndim <= numpy_max_rank) {
        for (int axis = 0; axis < ndim; ++axis)
            dimensions[axis] = shape[axis];
        numpy_shape = dimensions;
    }
    auto* result = PyArray_NewFromDescr(
        &PyArray_Type, reinterpret_cast<PyArray_Descr*>(dt.inc_ref().ptr()),
        ndim, numpy_shape, reinterpret_cast<const npy_intp*>(strides), nullptr, 0, nullptr);
    if (!result) throw nb::python_error();
    return nb::steal<array>(result);
}

array empty_c_array(const dtype& dt,
                    const Py_ssize_t* shape, int ndim,
                    bool zero_empty_strides) {
    if (zero_empty_strides || ndim <= 0 || ndim > numpy_max_rank)
        return empty_array(dt, shape, nullptr, ndim);

    Py_ssize_t strides[numpy_max_rank];
    strides[ndim - 1] = dt.itemsize();
    for (int axis = ndim - 1; axis > 0; --axis) {
        const auto extent = shape[axis];
        if (extent < 0 || (extent != 0 &&
            strides[axis] > std::numeric_limits<Py_ssize_t>::max() / extent))
            return empty_array(dt, shape, nullptr, ndim);
        strides[axis - 1] = strides[axis] * extent;
    }
    return empty_array(dt, shape, strides, ndim);
}

array empty_f_array(const dtype& dt,
                    const Py_ssize_t* shape, int ndim,
                    bool zero_empty_strides) {
    if (ndim <= 0 || ndim > numpy_max_rank)
        return empty_array(dt, shape, nullptr, ndim);

    Py_ssize_t strides[numpy_max_rank];
    for (int axis = 0; axis < ndim; ++axis) {
        if (zero_empty_strides && shape[axis] == 0) {
            for (int d = 0; d < ndim; ++d) strides[d] = 0;
            return empty_array(dt, shape, strides, ndim);
        }
    }
    strides[0] = dt.itemsize();
    for (int axis = 1; axis < ndim; ++axis) {
        const auto extent = shape[axis - 1];
        if (extent < 0 || (extent != 0 &&
            strides[axis - 1] > std::numeric_limits<Py_ssize_t>::max() / extent))
            return empty_array(dt, shape, nullptr, ndim);
        strides[axis] = strides[axis - 1] * extent;
    }
    return empty_array(dt, shape, strides, ndim);
}

void array::init_array(const bindings::dtype& dt, const Py_ssize_t* shape_data,
                Py_ssize_t shape_count, const Py_ssize_t* stride_data,
                Py_ssize_t stride_count, const void* ptr, nanobind::handle base) {
    if (!dt.ptr())
        nanobind::detail::raise_type_error("invalid NumPy dtype");
    if (stride_data && stride_count != shape_count)
        nanobind::detail::raise("array strides rank must match shape rank");
    const bool view_with_base = base.ptr() != nullptr;
    void* data_arg = view_with_base ? const_cast<void*>(ptr) : nullptr;
    int flags_arg = 0;
    PyObject* arr = PyArray_NewFromDescr(
        &PyArray_Type,
        reinterpret_cast<PyArray_Descr*>(dt.inc_ref().ptr()),
        static_cast<int>(shape_count),
        reinterpret_cast<const npy_intp*>(shape_data),
        reinterpret_cast<const npy_intp*>(stride_data),
        data_arg,
        flags_arg,
        nullptr);
    if (!arr)
        nanobind::detail::raise_python_error();
    nanobind::object owner = nanobind::steal(arr);
    if (view_with_base) {
        if (PyArray_SetBaseObject(reinterpret_cast<PyArrayObject*>(arr), base.inc_ref().ptr()) < 0)
            nanobind::detail::raise_python_error();
    } else if (ptr) {
        const auto bytes = PyArray_NBYTES(reinterpret_cast<PyArrayObject*>(arr));
        if (bytes > 0)
            std::memcpy(PyArray_DATA(reinterpret_cast<PyArrayObject*>(arr)), ptr, static_cast<std::size_t>(bytes));
    }
    m_ptr = owner.release().ptr();
}

array numpy_detail::wrap_array_view(const array& owner, const Py_ssize_t* shape,
                                   const Py_ssize_t* strides, int ndim, const void* data) {
    auto dt = owner.dtype();
    auto* raw = PyArray_NewFromDescr(
        &PyArray_Type, reinterpret_cast<PyArray_Descr*>(dt.release().ptr()),
        ndim,
        reinterpret_cast<const npy_intp*>(shape),
        reinterpret_cast<const npy_intp*>(strides), const_cast<void*>(data),
        owner.flags() & ~NPY_ARRAY_OWNDATA, nullptr);
    if (!raw) throw nanobind::python_error();
    auto result = nanobind::steal<array>(raw);
    if (PyArray_SetBaseObject(result.array_ptr(), owner.inc_ref().ptr()) < 0)
        throw nanobind::python_error();
    return result;
}

} // namespace slimcv::bindings
