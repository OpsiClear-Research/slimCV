#include "compare_images.hpp"
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/array.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <vector>

namespace nb = nanobind;
namespace bindings = slimcv::bindings;
namespace {
template<class T> using Array = slimcv::bindings::array_t<T, slimcv::bindings::array::c_style>;

slimcv::PixelType input_type(const slimcv::bindings::array& image) {
    if (Array<float>::check_(image)) return slimcv::PixelType::float32;
    if (Array<double>::check_(image)) return slimcv::PixelType::float64;
    throw nb::type_error("comparison requires prepared native contiguous float32/64 inputs");
}

// Keep the ultimate owner alive across allocation and the GIL-free diff.
// Opaque exporters keep the existing NumPy preparation path.
nb::handle row_owner(const bindings::array& image, nb::handle mmap_type) {
    auto* owner = image.ptr();
    for (unsigned depth = 0; depth < 64; ++depth) {
        if (PyArray_Check(owner)) {
            const auto* array = reinterpret_cast<PyArrayObject*>(owner);
            auto* base = PyArray_BASE(array);
            if (!base || base == Py_None)
                return (PyArray_FLAGS(array) & NPY_ARRAY_OWNDATA) ? owner : nullptr;
            owner = base;
        } else if (PyMemoryView_Check(owner) && PyMemoryView_GET_BASE(owner)) {
            owner = PyMemoryView_GET_BASE(owner);
        } else {
            const bool buffer = PyBytes_CheckExact(owner) || PyByteArray_CheckExact(owner) ||
                Py_TYPE(owner) == reinterpret_cast<PyTypeObject*>(mmap_type.ptr());
            return buffer ? owner : nullptr;
        }
    }
    throw nb::value_error("comparison storage owner chain is too deep");
}

class PinnedRowOwner {
    const nb::object root_;
    Py_buffer buffer_{};
    const void* data_ = nullptr;
    Py_ssize_t bytes_ = 0;
public:
    explicit PinnedRowOwner(nb::handle root) : root_(nb::borrow<nb::object>(root)) {
        if (PyArray_Check(root.ptr())) {
            const auto* array = reinterpret_cast<PyArrayObject*>(root.ptr());
            data_ = PyArray_DATA(array);
            bytes_ = bindings::array_storage_detail::bounded_nbytes(array);
        } else if (PyObject_GetBuffer(root.ptr(), &buffer_, PyBUF_SIMPLE) < 0) {
            throw nb::python_error();
        }
    }
    PinnedRowOwner(const PinnedRowOwner&) = delete;
    ~PinnedRowOwner() { if (buffer_.obj) PyBuffer_Release(&buffer_); }

    bool unchanged(nb::handle root) const {
        if (!root_.is(root)) return false;
        if (buffer_.obj) return true; // The buffer export holds its allocation fixed.
        const auto* array = reinterpret_cast<PyArrayObject*>(root.ptr());
        return PyArray_DATA(array) == data_ && bindings::array_storage_detail::bounded_nbytes(array) == bytes_;
    }
};

nb::object diff_rows(const bindings::array& first, const bindings::array& second, int workers, nb::handle mmap_type) {
    const auto first_dtype = first.dtype(), second_dtype = second.dtype();
    const int type = first_dtype.num();
    if (!bindings::is_exact_ndarray(first) || !bindings::is_exact_ndarray(second) ||
        (type != NPY_FLOAT && type != NPY_DOUBLE) || second_dtype.num() != type ||
        first_dtype.has_fields() || second_dtype.has_fields() ||
        bindings::has_metadata(first_dtype) || bindings::has_metadata(second_dtype) ||
        !bindings::is_native_byteorder(first_dtype) || !bindings::is_native_byteorder(second_dtype) ||
        !bindings::is_aligned_c(first) || !bindings::is_aligned(second) ||
        first.ndim() != 2 || !bindings::shapes_equal(first, second) ||
        first.shape(0) <= 1 || first.shape(1) <= 1)
        return nb::borrow<nb::object>(Py_NotImplemented);

    const Py_ssize_t shape[]{first.shape(0), first.shape(1)};
    const auto width = first.itemsize();
    if (shape[1] > std::numeric_limits<Py_ssize_t>::max() / width / shape[0])
        throw nb::value_error("comparison byte extent overflows");
    const auto pitch = shape[1] * width, second_pitch = second.strides(0);
    if (first.strides(0) != pitch || first.strides(1) != width || second.strides(1) != width ||
        (second_pitch != -pitch && !(second_pitch == pitch && bindings::is_c_contiguous(second))))
        return nb::borrow<nb::object>(Py_NotImplemented);

    const auto first_owner = row_owner(first, mmap_type), second_owner = row_owner(second, mmap_type);
    if (!first_owner || !second_owner) return nb::borrow<nb::object>(Py_NotImplemented);
    const PinnedRowOwner first_root(first_owner), second_root(second_owner);
    bindings::check_array_storage_with_buffers(first);
    bindings::check_array_storage_with_buffers(second);
    constexpr auto changed = "comparison input changed during allocation";
    const bindings::ValidatedView a(first, first_dtype, changed, {.match_strides=true, .match_data=true});
    const bindings::ValidatedView b(second, second_dtype, changed,
        {.match_strides=true, .match_data=true, .require_c_style=false});
    const auto output_dtype = type == NPY_FLOAT ? bindings::dtype::of<float>() : bindings::dtype::of<double>();
    auto output = bindings::empty_c_array(output_dtype, shape, 2);
    // validate() checks the signed span against the live allocation through
    // the entire base chain, including the low address of a reversed view.
    a.validate();
    b.validate();
    if (!first_root.unchanged(row_owner(first, mmap_type)) || !second_root.unchanged(row_owner(second, mmap_type)) ||
        !first.dtype().is(first_dtype) || !second.dtype().is(second_dtype))
        throw nb::value_error(changed);
    bindings::revalidate_array(output, output_dtype, shape, 2, true, true, true);
    if (!output.owndata() || bindings::spans_overlap(first, output) || bindings::spans_overlap(second, output))
        throw nb::value_error("comparison requires an independent output");
    const auto pixel_type = type == NPY_FLOAT ? slimcv::PixelType::float32 : slimcv::PixelType::float64;
    const auto* first_data = first.data();
    const auto* second_data = second.data();
    auto* destination = output.mutable_data();
    bool accepted;
    {
        nb::gil_scoped_release release;
        accepted = slimcv::detail::compare_images_diff_rows_into(first_data, second_data, destination,
            pixel_type, std::size_t(shape[0]), std::size_t(shape[1]), second_pitch, workers);
    }
    if (!accepted) return nb::none();
    return output;
}
}

void bind_compare_images(nb::module_& module) {
    const nb::object mmap_type = nb::module_::import_("mmap").attr("mmap");
    module.def("_compare_images_diff_rows", [mmap_type](const bindings::array& first,
            const bindings::array& second, int workers) {
        return diff_rows(first, second, workers, mmap_type);
    }, nb::arg("first").noconvert(), nb::arg("second").noconvert(), nb::arg("workers"));
    module.def("compare_images", [](const slimcv::bindings::array& first, const slimcv::bindings::array& second,
               int method, const std::array<std::size_t, 6>& grid, int workers) -> nb::object {
        using namespace slimcv;
        if (method<0 || method>2) throw nb::value_error("unknown comparison method");
        const auto first_type=input_type(first), second_type=input_type(second);
        const std::vector<Py_ssize_t> shape(first.shape(), first.shape()+first.ndim());
        const auto count=std::size_t(first.size());
        if (second.ndim()!=first.ndim() || !std::equal(shape.begin(),shape.end(),second.shape()))
            throw nb::value_error("comparison input shapes differ");
        if (method==2 && (shape.size()!=2 || grid[0]!=std::size_t(shape[0]) || grid[1]!=std::size_t(shape[1]) ||
            (grid[4] && grid[2]>grid[0]/grid[4]) || (grid[5] && grid[3]>grid[1]/grid[5])))
            throw nb::value_error("comparison checker grid does not fit the input");
        const auto output_type=method==2?first_type:
            (first_type==PixelType::float64 || second_type==PixelType::float64?PixelType::float64:PixelType::float32);
        slimcv::bindings::array output(output_type==PixelType::float32?slimcv::bindings::dtype::of<float>():slimcv::bindings::dtype::of<double>(),shape);
        // Validate the actual two prepared buffers once, after the last allocation.
        bindings::check_array_storage(first);
        bindings::check_array_storage(second);
        if (input_type(first)!=first_type || input_type(second)!=second_type ||
            first.ndim()!=Py_ssize_t(shape.size()) || second.ndim()!=Py_ssize_t(shape.size()) ||
            !std::equal(shape.begin(),shape.end(),first.shape()) || !std::equal(shape.begin(),shape.end(),second.shape()) ||
            reinterpret_cast<std::uintptr_t>(first.data())%(first_type==PixelType::float32?alignof(float):alignof(double)) ||
            reinterpret_cast<std::uintptr_t>(second.data())%(second_type==PixelType::float32?alignof(float):alignof(double)))
            throw nb::value_error("comparison input changed or is unaligned at allocation");
        const detail::CompareInput a{first.data(),first_type},b{second.data(),second_type};
        const detail::CompareGrid tiles{grid[0],grid[1],grid[2],grid[3],grid[4],grid[5]};
        auto* destination=output.mutable_data();
        bool accepted;
        {
            nb::gil_scoped_release release;
            accepted=detail::compare_images_into(a,b,destination,count,static_cast<detail::CompareMethod>(method),tiles,workers);
        }
        if (!accepted) return nb::none();
        return output;
    },nb::arg("first").noconvert(),nb::arg("second").noconvert(),nb::arg("method"),nb::arg("grid"),nb::arg("workers"));
}
