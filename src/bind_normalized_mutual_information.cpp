#include "slimcv/normalized_mutual_information.hpp"
#include "bind_helpers.hpp"
#include "bind_pixel_type.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/optional.h>
#include <algorithm>
#include <cstring>
#include <limits>
#include <optional>

namespace nb = nanobind;
namespace bindings = slimcv::bindings;
namespace {
// Use the ndarray C base link, never an overridable Python .base property.
// Keep owners/export leases alive across the released-GIL numerical region.
struct Intake {
    struct Lease {
        Py_buffer value{};
        ~Lease() { if (value.obj) PyBuffer_Release(&value); }
    } lease;
    struct Stamp {
        slimcv::bindings::array array;
        void* data;
        PyObject* base;
        PyArray_Descr* dtype;
        int flags;
        std::vector<Py_ssize_t> shape, strides;
    };
    std::vector<Stamp> stamps;
    std::vector<nb::object> owners;
    std::optional<slimcv::bindings::array> exporter_array;
    std::uintptr_t allocation = 0;
    std::size_t allocation_bytes = 0;

    static void check_span_within(std::uintptr_t ptr, std::size_t bytes, const slimcv::bindings::array& owner) {
        if (!bytes) return;
        const auto* raw = owner.array_ptr();
        std::uintptr_t low = 0, high = 0;
        const auto limit = std::numeric_limits<std::uintptr_t>::max();
        for (int axis = 0; axis < PyArray_NDIM(raw); ++axis) {
            if (PyArray_DIM(raw, axis) <= 0)
                throw nb::value_error("NMI array byte extent escapes its current owner allocation");
            const auto stride = PyArray_STRIDE(raw, axis);
            const auto step = stride < 0 ? std::uintptr_t(-(stride + 1)) + 1 : std::uintptr_t(stride);
            const auto count = std::uintptr_t(PyArray_DIM(raw, axis) - 1);
            auto& extent = stride < 0 ? low : high;
            if (count && step > (limit - extent) / count)
                throw nb::value_error("NMI byte extent overflows");
            extent += count * step;
        }
        const auto data = reinterpret_cast<std::uintptr_t>(PyArray_DATA(raw));
        const auto itemsize = std::size_t(owner.itemsize());
        if (low > data || high > limit - data || itemsize > limit - data - high)
            throw nb::value_error("NMI array byte extent escapes its current owner allocation");
        const auto begin = data - low;
        const auto end = data + high + itemsize;
        if (bytes > limit - ptr || ptr < begin || ptr > end || bytes > end - ptr)
            throw nb::value_error("NMI array byte extent escapes its current owner allocation");
    }

    Intake(const slimcv::bindings::array& image, const nb::object& mmap_type) {
        nb::object current = image;
        for (unsigned depth = 0; depth < 64; ++depth) {
            if (std::any_of(owners.begin(), owners.end(), [&](const auto& owner) { return owner.ptr() == current.ptr(); }))
                throw nb::value_error("NMI array owner cycle");
            owners.push_back(current);
            if (!nb::isinstance<slimcv::bindings::array>(current)) {
                const bool trusted = PyBytes_CheckExact(current.ptr()) || PyByteArray_CheckExact(current.ptr()) ||
                    PyMemoryView_Check(current.ptr()) || Py_TYPE(current.ptr()) == reinterpret_cast<PyTypeObject*>(mmap_type.ptr());
                if (!trusted) throw nb::value_error("NMI requires bounded ndarray or builtin-buffer storage");
                if (PyMemoryView_Check(current.ptr())) {
                    if (PyObject_GetBuffer(current.ptr(), &lease.value, PyBUF_FULL_RO) < 0)
                        throw nb::python_error();
                    if (!PyBuffer_IsContiguous(&lease.value, 'A') || lease.value.len < 0)
                        throw nb::value_error("NMI requires contiguous buffer storage");
                    PyObject* exporter = PyMemoryView_GET_BUFFER(current.ptr())->obj;
                    for (unsigned mv_depth = 0; exporter && PyMemoryView_Check(exporter); ++mv_depth) {
                        if (mv_depth == 64) throw nb::value_error("NMI array owner chain exceeds bound");
                        exporter = PyMemoryView_GET_BUFFER(exporter)->obj;
                    }
                    if (exporter) {
                        if (nb::isinstance<slimcv::bindings::array>(exporter)) {
                            exporter_array = nb::borrow<slimcv::bindings::array>(exporter);
                            bindings::check_array_storage_with_buffers(*exporter_array);
                        } else {
                            const bool cython_slice =
                                (Py_TYPE(exporter)->tp_flags & Py_TPFLAGS_HEAPTYPE) == 0 &&
                                Py_TYPE(exporter)->tp_name &&
                                std::strstr(Py_TYPE(exporter)->tp_name, "_memoryviewslice") != nullptr;
                            const bool trusted_exporter = PyBytes_CheckExact(exporter) ||
                                PyByteArray_CheckExact(exporter) ||
                                Py_TYPE(exporter) == reinterpret_cast<PyTypeObject*>(mmap_type.ptr()) ||
                                cython_slice;
                            if (!trusted_exporter)
                                throw nb::value_error("NMI requires bounded ndarray or builtin-buffer storage");
                        }
                    }
                } else {
                    if (PyObject_GetBuffer(current.ptr(), &lease.value, PyBUF_SIMPLE) < 0)
                        throw nb::python_error();
                    if (lease.value.len < 0) throw nb::value_error("NMI invalid buffer extent");
                }
                allocation = reinterpret_cast<std::uintptr_t>(lease.value.buf);
                allocation_bytes = std::size_t(lease.value.len);
                validate(); return;
            }
            auto array = nb::borrow<slimcv::bindings::array>(current);
            const auto* raw = array.array_ptr();
            Stamp stamp{array, PyArray_DATA(raw), PyArray_BASE(raw), PyArray_DESCR(raw), PyArray_FLAGS(raw), {}, {}};
            for (Py_ssize_t axis = 0; axis < array.ndim(); ++axis) {
                stamp.shape.push_back(array.shape(axis)); stamp.strides.push_back(array.strides(axis));
            }
            stamps.push_back(std::move(stamp));
            if (PyArray_BASE(raw)) { current = nb::borrow<nb::object>(PyArray_BASE(raw)); continue; }
            if (!(array.flags() & NPY_ARRAY_OWNDATA) ||
                    !(array.flags() & (slimcv::bindings::array::c_style | slimcv::bindings::array::f_style)))
                throw nb::value_error("NMI requires an owned contiguous root allocation");
            if (array.nbytes() < 0) throw nb::value_error("NMI invalid root extent");
            allocation = reinterpret_cast<std::uintptr_t>(PyArray_DATA(raw));
            allocation_bytes = std::size_t(array.nbytes());
            validate(); return;
        }
        throw nb::value_error("NMI array owner chain exceeds bound");
    }

    void validate() const {
        if (exporter_array) {
            bindings::check_array_storage_with_buffers(*exporter_array);
            check_span_within(allocation, allocation_bytes, *exporter_array);
        }
        for (const auto& stamp : stamps) {
            const auto* raw = stamp.array.array_ptr();
            if (PyArray_DATA(raw) != stamp.data || PyArray_BASE(raw) != stamp.base || PyArray_DESCR(raw) != stamp.dtype ||
                    PyArray_FLAGS(raw) != stamp.flags || !bindings::shapes_equal(stamp.array, stamp.shape.data(), Py_ssize_t(stamp.shape.size())))
                throw nb::value_error("NMI array metadata changed during admission");
            for (Py_ssize_t axis = 0; axis < stamp.array.ndim(); ++axis)
                if (stamp.array.strides(axis) != stamp.strides[std::size_t(axis)])
                    throw nb::value_error("NMI array metadata changed during admission");
            if (stamp.array.size() == 0) continue;
            std::size_t negative = 0, positive = 0;
            const auto limit = std::numeric_limits<std::uintptr_t>::max();
            for (std::size_t axis = 0; axis < stamp.shape.size(); ++axis) {
                if (stamp.shape[axis] < 0) throw nb::value_error("NMI negative array extent");
                const auto stride = stamp.strides[axis];
                const auto step = stride < 0 ? std::size_t(-(stride + 1)) + 1 : std::size_t(stride);
                const auto count = std::size_t(stamp.shape[axis] - 1);
                auto& extent = stride < 0 ? negative : positive;
                if (count && step > (limit - extent) / count) throw nb::value_error("NMI byte extent overflows");
                extent += count * step;
            }
            const auto pointer = reinterpret_cast<std::uintptr_t>(stamp.data);
            const auto itemsize = std::size_t(stamp.array.itemsize());
            if (negative > pointer || positive > limit - pointer || itemsize > limit - pointer - positive ||
                    allocation_bytes > limit - allocation || pointer - negative < allocation ||
                    pointer + positive + itemsize > allocation + allocation_bytes)
                throw nb::value_error("NMI array byte extent escapes its current owner allocation");
        }
    }
};

slimcv::MetricImageView view(const slimcv::bindings::array& image) {
    slimcv::MetricImageView result; result.data = image.data();
    result.half = image.dtype().kind() == 'f' && image.itemsize() == 2;
    result.type = result.half ? slimcv::PixelType::uint16 : bindings::pixel_type(image.dtype(), false);
    result.swap = !bindings::is_native_byteorder(image.dtype()) && image.itemsize() > 1;
    for (Py_ssize_t axis = 0; axis < image.ndim(); ++axis) {
        result.shape.push_back(std::size_t(image.shape(axis)));
        result.strides.push_back(std::ptrdiff_t(image.strides(axis)));
    }
    return result;
}
}
void bind_normalized_mutual_information(nb::module_& module) {
    const nb::object mmap_type = nb::module_::import_("mmap").attr("mmap");
    module.def("nmi_validate_inputs", [mmap_type](slimcv::bindings::array a, slimcv::bindings::array b, const std::vector<double>&) {
        Intake first(a, mmap_type), second(b, mmap_type);
        first.validate(); second.validate(); return true;
    }, nb::arg("image0").noconvert(), nb::arg("image1").noconvert(), nb::arg("metadata") = std::vector<double>{});
    module.def("nmi_prepare", [mmap_type](slimcv::bindings::array a, slimcv::bindings::array b) {
        Intake first_owner(a, mmap_type), second_owner(b, mmap_type);
        const auto first = view(a), second = view(b);
        slimcv::NmiPreparation result;
        first_owner.validate(); second_owner.validate();
        { nb::gil_scoped_release release; result = slimcv::nmi_prepare(first, second); }
        return nb::make_tuple(result.admitted, result.samples, result.bounds);
    }, nb::arg("image0").noconvert(), nb::arg("image1").noconvert());
    module.def("nmi_statistics", [mmap_type](slimcv::bindings::array a, slimcv::bindings::array b,
            const std::vector<double>& edges0, const std::vector<double>& edges1,
            const std::vector<double>& widths0, const std::vector<double>& widths1, bool diagnostics) -> nb::object {
        Intake first_owner(a, mmap_type), second_owner(b, mmap_type);
        const auto first = view(a), second = view(b);
        slimcv::NmiStatistics result;
        first_owner.validate(); second_owner.validate();
        { nb::gil_scoped_release release;
          result = slimcv::nmi_statistics(first, second, edges0, edges1, widths0, widths1); }
        if (!diagnostics) return result.admitted ? nb::cast(result.entropy) : nb::none();
        nb::dict output;
        output["admitted"] = result.admitted; output["entropy"] = result.entropy;
        const Py_ssize_t shape[]{Py_ssize_t(result.bins[0]), Py_ssize_t(result.bins[1])};
        auto counts = bindings::empty_c_array<std::uint64_t>(shape);
        if (!result.counts.empty()) std::memcpy(counts.mutable_data(), result.counts.data(), result.counts.size() * sizeof(std::uint64_t));
        else std::memset(counts.mutable_data(), 0, std::size_t(counts.nbytes()));
        output["counts"] = std::move(counts);
        return output;
    }, nb::arg("image0").noconvert(), nb::arg("image1").noconvert(), nb::arg("edges0"), nb::arg("edges1"),
       nb::arg("widths0"), nb::arg("widths1"), nb::arg("diagnostics") = false);
}
