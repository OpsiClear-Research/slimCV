#include "slimcv/rank.hpp"
#include "slimcv/runtime.hpp"
#include "bind_array_storage.hpp"
#include "bind_pixel_type.hpp"
#include "bind_helpers.hpp"
#include "half.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/array.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>
namespace nb = nanobind;
namespace {
using namespace slimcv::bindings;

bool ready_input(const slimcv::bindings::array& a,const slimcv::bindings::dtype& dtype) {
    return is_aligned_c(a) && is_native_byteorder(dtype) && is_exact_ndarray(a);
}
bool shares_memory(const nb::module_& numpy,const slimcv::bindings::array& a,const slimcv::bindings::array& b) {
    // Shift/parameter hooks can change layout after buffer admission.
    // Array subclasses can also override the NumPy operation.
    if(!is_c_contiguous(a) || !is_c_contiguous(b) ||
       !is_exact_ndarray(a) || !is_exact_ndarray(b))return nb::cast<bool>(numpy.attr("shares_memory")(a,b));
    check_array_storage_with_buffers(a);
    check_array_storage_with_buffers(b);
    return spans_overlap(a,b);
}
struct ArraySnapshot {
    int ndim = 0;
    // Four spatial axes and a contiguous pixel-vector axis.
    Py_ssize_t shape[5]{};
    Py_ssize_t strides[5]{};
    slimcv::bindings::dtype dtype;
    const void* data = nullptr;
    Py_ssize_t nbytes = 0;
    Py_ssize_t itemsize = 0;
};
ArraySnapshot snapshot_array(const slimcv::bindings::array& a) {
    ArraySnapshot s;
    s.ndim = int(a.ndim());
    if (s.ndim > int(std::size(s.shape))) throw nb::value_error("rank buffer changed");
    for (int i = 0; i < s.ndim; ++i) {
        s.shape[i] = a.shape(i);
        s.strides[i] = a.strides(i);
    }
    s.dtype = a.dtype();
    s.data = a.data();
    s.nbytes = a.nbytes();
    s.itemsize = a.itemsize();
    return s;
}
void verify_snapshot(const slimcv::bindings::array& a, const ArraySnapshot& s, bool check_data = true,
                     bool allow_dtype_reinterpret = false, const char* msg = "rank buffer changed") {
    if (allow_dtype_reinterpret) {
        if (!is_c_contiguous(a) || !a.writeable() || !is_native_byteorder(a.dtype()) || a.nbytes() != s.nbytes)
            throw nb::value_error(msg);
        if (check_data && a.data() != s.data)
            throw nb::value_error(msg);
        check_array_storage_with_buffers(a);
        return;
    }
    if (int(a.ndim()) != s.ndim || !a.dtype().is(s.dtype) || a.nbytes() != s.nbytes || a.itemsize() != s.itemsize)
        throw nb::value_error(msg);
    for (int i = 0; i < s.ndim; ++i) {
        if (a.shape(i) != s.shape[i] || (check_data && a.strides(i) != s.strides[i]))
            throw nb::value_error(msg);
    }
    if (check_data && a.data() != s.data)
        throw nb::value_error(msg);
}
void ensure_aligned_input(slimcv::bindings::array& a) {
    if(a.itemsize()>1 && !is_aligned(a))
        a=copy_array(a);
}
bool ensure_aligned_snapshot_input(slimcv::bindings::array& a, const ArraySnapshot& snap) {
    if (snap.itemsize <= 1) return false;
    if (reinterpret_cast<std::uintptr_t>(a.data()) % std::size_t(snap.itemsize) == 0 && is_aligned(a))
        return false;
    if (a.itemsize() == snap.itemsize && int(a.ndim()) == snap.ndim) {
        a = copy_array(a);
        return true;
    }
    auto copied = empty_c_array(snap.dtype, snap.shape, snap.ndim);
    verify_snapshot(a, snap, true, true);
    if (snap.nbytes) std::memcpy(copied.mutable_data(), a.data(), std::size_t(snap.nbytes));
    a = std::move(copied);
    return true;
}
array stage_aligned_output(const array& output, slimcv::RankView& view,
                           const ArraySnapshot& snap, bool allow_dtype_reinterpret) {
    verify_snapshot(output, snap, true, allow_dtype_reinterpret);
    if (snap.itemsize <= 1 ||
        (reinterpret_cast<std::uintptr_t>(output.data()) % std::size_t(snap.itemsize) == 0 &&
         is_aligned(output)))
        return {};
    if (snap.ndim > numpy_max_rank) throw nb::value_error("rank output rank exceeds maximum");
    auto staged = empty_c_array(snap.dtype, snap.shape, snap.ndim);
    verify_snapshot(output, snap, true, allow_dtype_reinterpret);
    check_array_storage_with_buffers(output);
    if (output.nbytes()) std::memcpy(staged.mutable_data(), output.data(), std::size_t(output.nbytes()));
    view.output = staged.mutable_data();
    for (int axis = 0; axis < staged.ndim() - 1; ++axis)
        view.output_strides[axis + (staged.ndim() == 3 ? 1 : 0)] = staged.strides(axis);
    return staged;
}

void copy_staged_output(const array& output, const array& staged) {
    if (!staged) return;
    if (output.nbytes() != staged.nbytes() || !output.writeable() || !is_c_contiguous(output))
        throw nb::value_error("rank output changed during execution");
    check_array_storage_with_buffers(output);
    if (output.nbytes()) std::memcpy(output.mutable_data(), staged.data(), std::size_t(output.nbytes()));
}

enum class RankProtocol { standard, captured, nd };

struct RankBuffers {
    array& image;
    const array& footprint;
    const array& output;
    const int rank;
    const bool allow_dtype_reinterpret;
    const bool nd;
    const int output_rank;
    const bool has_mask;
    const dtype output_dtype;
    array mask;
    ArraySnapshot image_snap, footprint_snap, mask_snap, output_snap;

    RankBuffers(array& image, const array& footprint, nb::handle mask_object,
                const array& output, int rank, RankProtocol protocol, const char* dtype_error)
        : image(image), footprint(footprint), output(output), rank(rank),
          allow_dtype_reinterpret(protocol == RankProtocol::captured), nd(protocol == RankProtocol::nd),
          output_rank(nd && output.ndim() == rank ? rank : rank + 1), has_mask(!mask_object.is_none()),
          output_dtype(output.dtype()) {
        const auto kind = output_dtype.kind();
        const auto width = output_dtype.itemsize();
        if (output.ndim() != output_rank ||
            !((kind == 'u' && (width == 1 || width == 2)) || kind == 'b' ||
              (kind == 'f' && (width == 4 || width == 8))))
            throw nb::type_error("Function call with ambiguous argument types");
        buffer(image);
        buffer(footprint);
        if (!allow_dtype_reinterpret && !nd) mask = image;
        if (has_mask) {
            mask = cast_array(mask_object);
            buffer(mask);
        }
        buffer(output, true);
        if (image.dtype().kind() != 'u' || (image.itemsize() != 1 && image.itemsize() != 2) ||
            footprint.dtype().kind() != 'u' || footprint.itemsize() != 1 ||
            (has_mask && (mask.dtype().kind() != 'u' || mask.itemsize() != 1)))
            throw nb::type_error(dtype_error);

        // Capture the buffer layouts before Python's argument conversion hooks.
        image_snap = snapshot_array(image);
        footprint_snap = snapshot_array(footprint);
        if (has_mask) mask_snap = snapshot_array(mask);
        output_snap = snapshot_array(output);
    }

    void set_geometry(slimcv::RankView& view, std::size_t bins) const {
        view.uint16 = image.itemsize() == 2;
        view.bins = bins;
        view.output_type = pixel_type(output_dtype);
        const int skip = 3 - rank;
        view.shape[0] = view.footprint_shape[0] = 1;
        for (int axis = 0; axis < rank; ++axis) {
            view.shape[axis + skip] = std::size_t(image.shape(axis));
            view.footprint_shape[axis + skip] = std::size_t(footprint.shape(axis));
            view.output_strides[axis + skip] = output.strides(axis);
        }
    }

    void revalidate(bool image_copied = false, slimcv::RankView* view = nullptr) const {
        recheck(image, image_snap, false, image_copied);
        if (image_copied && !is_aligned(image)) throw nb::value_error("rank image unaligned");
        recheck(footprint, footprint_snap);
        if (has_mask) {
            recheck(mask, mask_snap);
            if (view) view->mask = static_cast<const std::uint8_t*>(mask.data());
        }
        recheck(output, output_snap, true);
    }

    void set_pointers(slimcv::RankView& view, bool output_staged = false) const {
        view.image = image.data();
        view.footprint = static_cast<const std::uint8_t*>(footprint.data());
        if (!output_staged) view.output = output.mutable_data();
    }

    array prepare(slimcv::RankView& view, bool keep_original) {
        bool image_copied = false;
        array staged;
        if (!keep_original) {
            if (allow_dtype_reinterpret) {
                image_copied = ensure_aligned_snapshot_input(image, image_snap);
            } else {
                const auto* previous = image.data();
                ensure_aligned_input(image);
                image_copied = image.data() != previous;
            }
            if (image_copied) image_snap = snapshot_array(image);
            staged = stage_aligned_output(output, view, output_snap, allow_dtype_reinterpret);
        }
        revalidate(image_copied, &view);
        set_pointers(view, bool(staged));
        return staged;
    }

private:
    void buffer(const array& value, bool writing = false) const {
        const int ndim = writing ? output_rank : rank;
        if (value.ndim() != ndim)
            throw nb::value_error(("Buffer has wrong number of dimensions (expected " + std::to_string(ndim) +
                                   ", got " + std::to_string(value.ndim()) + ")").c_str());
        // The ND kernel reads const C-order inputs and certifies strided stores.
        // Preserve the original Cython-style requirements on the legacy paths.
        if ((!nd || !writing) && !is_c_contiguous(value)) throw nb::value_error("ndarray is not C-contiguous");
        if ((!nd || writing) && !value.writeable()) throw nb::value_error("buffer source array is read-only");
        if (!is_native_byteorder(value.dtype())) throw nb::value_error("Big-endian buffer not supported on little-endian compiler");
        check_array_storage_with_buffers(value);
    }

    void recheck(const array& value, const ArraySnapshot& snapshot, bool writing = false, bool copied = false) const {
        if (!allow_dtype_reinterpret) buffer(value, writing);
        verify_snapshot(value, snapshot, allow_dtype_reinterpret || !copied,
                        allow_dtype_reinterpret && !copied);
    }
};

void set_rank_center(slimcv::RankView& view, int rank, const std::array<int, 3>& shifts) {
    const int skip = 3 - rank;
    for (int axis = 0; axis < rank; ++axis)
        view.center[axis + skip] = std::ptrdiff_t(view.footprint_shape[axis + skip] / 2) +
                                   (rank == 2 ? shifts[1 - axis] : shifts[axis]);
    if (rank == 2) {
        const auto cy = view.center[1], cx = view.center[2];
        const auto rows = view.footprint_shape[1], cols = view.footprint_shape[2];
        std::string error;
        if (cy < 0) error = "centre_r " + std::to_string(cy) + " < 0";
        else if (cx < 0) error = "centre_c " + std::to_string(cx) + " < 0";
        else if (std::size_t(cy) >= rows) error = "centre_r " + std::to_string(cy) + " >= srows " + std::to_string(rows);
        else if (std::size_t(cx) >= cols) error = "centre_c " + std::to_string(cx) + " >= scols " + std::to_string(cols);
        if (!error.empty()) {
            PyErr_SetString(PyExc_AssertionError, error.c_str());
            throw nb::python_error();
        }
    } else {
        for (int axis = 0; axis < 3; ++axis) {
            if (view.center[axis] < 0 || std::size_t(view.center[axis]) >= view.footprint_shape[axis])
                throw nb::value_error((std::string("half footprint + shift_") + char('x' + axis) +
                                       " must be between 0 and footprint").c_str());
        }
    }
}

int shift(nb::handle value) {
        if(!PyNumber_Check(value.ptr()))throw nb::type_error("an integer is required");
        const auto integer=nb::steal<nb::object>(PyNumber_Long(value.ptr()));
        if(!integer)throw nb::python_error();
        const auto number=PyLong_AsLongLong(integer.ptr());
        if(PyErr_Occurred()){PyErr_Clear();PyErr_SetString(PyExc_OverflowError,"Python int too large to convert to C long");throw nb::python_error();}
        if(number<-128 || number>127){PyErr_SetString(PyExc_OverflowError,"value too large to convert to signed char");throw nb::python_error();}
        return int(number);
}
int decisions_shift(nb::handle value) {
    // The pinned Cython signed-char converter accepts nb_int, not the modern
    // PyNumber_Long fallback to an __index__-only provider. Native Python ints
    // (including subclasses) are read directly without invoking overrides.
    nb::object integer;
    if(PyLong_Check(value.ptr()))integer=nb::borrow<nb::object>(value);
    else {
        const auto* methods=Py_TYPE(value.ptr())->tp_as_number;
        if(!methods || !methods->nb_int)throw nb::type_error("an integer is required");
        integer=nb::steal<nb::object>(PyNumber_Long(value.ptr()));
        if(!integer)throw nb::python_error();
    }
    const auto number=PyLong_AsLongLong(integer.ptr());
    if(PyErr_Occurred()){PyErr_Clear();PyErr_SetString(PyExc_OverflowError,"Python int too large to convert to C long");throw nb::python_error();}
    if(number<-128 || number>127){PyErr_SetString(PyExc_OverflowError,"value too large to convert to signed char");throw nb::python_error();}
    return int(number);
}

double percentile_parameter(nb::handle value) {
    const auto result = PyFloat_AsDouble(value.ptr());
    if (PyErr_Occurred()) throw nb::python_error();
    return result;
}

std::ptrdiff_t bilateral_radius(nb::handle value) {
    const auto integer = nb::steal<nb::object>(PyNumber_Index(value.ptr()));
    if (!integer) throw nb::python_error();
    const auto result = PyLong_AsSsize_t(integer.ptr());
    if (PyErr_Occurred()) throw nb::python_error();
    return std::ptrdiff_t(result);
}

void run_rank_nd(array& image, const array& footprint, nb::handle mask, const array& output,
                 const std::vector<nb::object>& requested_shifts, std::size_t bins, int operation,
                 nb::handle lower = {}, nb::handle upper = {}) {
    const int rank = int(image.ndim());
    if (rank < 1 || rank > 4 || requested_shifts.size() != std::size_t(rank))
        throw nb::type_error("Function call with ambiguous argument types");
    RankBuffers buffers(image, footprint, mask, output, rank, RankProtocol::nd,
                        "rank requires prepared unsigned buffers");

    std::array<int, 3> shifts{};
    const int shifted_axes = std::min(rank, operation >= 16 && operation <= 28 ? 2 : 3);
    for (int i = 0; i < shifted_axes; ++i)
        shifts[i] = operation >= 29 ? decisions_shift(requested_shifts[i]) : shift(requested_shifts[i]);
    double p0 = 0., p1 = 1.;
    std::ptrdiff_t s0 = 0, s1 = 0;
    if (operation >= 17 && operation <= 25) {
        p0 = percentile_parameter(lower);
        p1 = percentile_parameter(upper);
    } else if (operation >= 26 && operation <= 28) {
        s0 = bilateral_radius(lower);
        s1 = bilateral_radius(upper);
    }

    // Conversion hooks can change any participating array, including the
    // vector axis of a 4D destination. Check before borrowing any pointers.
    buffers.revalidate();
    if (buffers.has_mask && !shapes_equal(buffers.mask, image))
        throw nb::value_error("rank mask shape must match image");
    if (!std::equal(image.shape(), image.shape() + rank, output.shape()))
        throw nb::value_error("rank output shape must match image");
    const auto depth = output.ndim() == rank ? Py_ssize_t{1} : output.shape(rank);
    if (depth < 1 || (operation == 16 ? output.ndim() == rank : depth != 1) ||
        (depth > 1 && output.strides(rank) != output.itemsize()))
        throw nb::value_error("invalid rank output pixel depth or stride");

    std::array<std::size_t, 4> shape{}, footprint_shape{};
    std::array<std::ptrdiff_t, 4> strides{};
    for (int i = 0; i < rank; ++i) {
        shape[i] = std::size_t(image.shape(i));
        footprint_shape[i] = std::size_t(footprint.shape(i));
        strides[i] = output.strides(i);
    }
    const auto spatial = [rank](const auto& values) { return std::span(values).first(rank); };
    const auto op = static_cast<slimcv::RankOperation>(operation);
    const auto center = slimcv::rank_nd_center(spatial(footprint_shape), op, shifts[0], shifts[1], shifts[2]);
    const slimcv::RankNDView view{
        image.data(), buffers.has_mask ? static_cast<const std::uint8_t*>(buffers.mask.data()) : nullptr,
        static_cast<const std::uint8_t*>(footprint.data()), output.mutable_data(),
        spatial(shape), spatial(footprint_shape), spatial(center), spatial(strides),
        pixel_type(buffers.output_snap.dtype), bins, image.itemsize() == 2, std::size_t(depth)
    };
    nb::gil_scoped_release release;
    slimcv::rank_nd_into(view, op, p0, p1, s0, s1);
}

template<class T> bool signaling(T value) {
    using U=std::conditional_t<sizeof(T)==4,std::uint32_t,std::uint64_t>;U word;std::memcpy(&word,&value,sizeof(T));
    if constexpr(sizeof(T)==4)return (word&0x7f800000)==0x7f800000 && (word&0x007fffff) && !(word&0x00400000);
    else return (word&0x7ff0000000000000ULL)==0x7ff0000000000000ULL && (word&0x000fffffffffffffULL) && !(word&0x0008000000000000ULL);
}
template<class T> void positive(const void* source,std::uint8_t* target,std::size_t begin,std::size_t count) {
    const auto* data=static_cast<const T*>(source);for(auto i=begin;i<count;++i)target[i]=data[i]>T(0) ? 255:0;
}
}
void bind_rank(nb::module_& module) {
    module.attr("rank_histogram_capabilities")=nb::int_(slimcv::rank_histogram_capabilities());
    module.attr("rank_alias_capabilities")=nb::int_(slimcv::rank_alias_capabilities());
    module.attr("rank_alias_interface")="rank-alias-v1";
    module.attr("rank_statistics_interface")="rank-statistics-v1";
    module.attr("rank_statistics_capabilities")=nb::int_(slimcv::rank_statistics_capabilities());
    module.attr("rank_vector_interface")="rank-vector-v1";
    module.attr("rank_vector_capabilities")=nb::int_(slimcv::rank_vector_capabilities());
    module.attr("rank_percentile_interface")="rank-percentile-v1";
    module.attr("rank_percentile_capabilities")=nb::int_(slimcv::rank_percentile_capabilities());
    module.attr("rank_bilateral_interface")="rank-bilateral-v1";
    module.attr("rank_bilateral_capabilities")=nb::int_(slimcv::rank_bilateral_capabilities());
    module.attr("rank_decisions_interface")="rank-decisions-v1";
    module.attr("rank_decisions_capabilities")=nb::int_(slimcv::rank_decisions_capabilities());
    const auto numpy=nb::module_::import_("numpy");
    module.def("rank_convert",[numpy](slimcv::bindings::array image) {
        check_array_storage_with_buffers(image);
        auto dtype=image.dtype();
        const auto kind=dtype.kind();
        const bool half=kind=='f' && image.itemsize()==2;
        auto input=image;
        if(!ready_input(image,dtype) || (kind!='b' && kind!='i' && kind!='u' && kind!='f')) {
            dtype=slimcv::bindings::dtype::from_args(nb::borrow<nb::object>(dtype_typeobj(dtype)));
            input=nb::cast<slimcv::bindings::array>(numpy.attr("require")(image,nb::arg("dtype")=dtype,nb::arg("requirements")=nb::make_tuple("C","A")));
        }
        check_array_storage_with_buffers(input);
        if(!is_aligned_c(input) || !is_native_byteorder(input.dtype()) || input.ndim()>numpy_max_rank)
            throw nb::value_error("rank_convert requires aligned contiguous native input");
        const auto in_ndim=input.ndim();
        const auto in_dtype=input.dtype();
        Py_ssize_t in_shape[numpy_max_rank]{};
        std::copy_n(input.shape(),in_ndim,in_shape);
        auto result=empty_c_array<std::uint8_t>(in_shape,int(in_ndim));
        revalidate_array(input,in_dtype,in_shape,in_ndim,true,true,false,true,"rank_convert input changed during allocation");
        slimcv::ConversionInfo info;slimcv::RankHalfConversion half_info;
        const auto source_type=half ? slimcv::PixelType::uint16:pixel_type(in_dtype);
        const auto* in_ptr=input.data();
        const auto in_count=std::size_t(input.size());
        auto* out_ptr=result.mutable_data();
        const auto in_kind=in_dtype.kind();
        const auto in_itemsize=in_dtype.itemsize();
        {
            nb::gil_scoped_release release;
            if(half)half_info=slimcv::rank_half_u8(static_cast<const std::uint16_t*>(in_ptr),out_ptr,in_count);
            else info=slimcv::convert_into(in_ptr,out_ptr,in_count,source_type,slimcv::PixelType::uint8);
        }
        if(info.nan_to_integer && in_kind=='f') {
            if(in_itemsize==4){const auto* p=static_cast<const float*>(in_ptr);for(std::size_t i=0;i<in_count;++i)half_info.invalid_multiply|=signaling(p[i]);}
            else if(in_itemsize==8){const auto* p=static_cast<const double*>(in_ptr);for(std::size_t i=0;i<in_count;++i)half_info.invalid_multiply|=signaling(p[i]);}
        }
        nb::object maximum=in_kind=='u' ? nb::object(nb::int_(info.maximum_unsigned)):nb::object(nb::int_(info.maximum_signed));
        return nb::make_tuple(result,info.downcast_without_scaling,maximum,info.nan_to_integer || half_info.nan,info.floating_overflow || half_info.overflow,info.floating_underflow,info.invalid_float_cast,half_info.invalid_multiply);
    });
    module.def("rank_positive",[numpy](slimcv::bindings::array image) {
        check_array_storage_with_buffers(image);
        auto dtype=image.dtype();
        auto input=image;
        if(!ready_input(image,dtype)) {
            dtype=slimcv::bindings::dtype::from_args(dtype.attr("newbyteorder")("="));
            input=nb::cast<slimcv::bindings::array>(numpy.attr("require")(image,nb::arg("dtype")=dtype,nb::arg("requirements")=nb::make_tuple("C","A")));
        }
        check_array_storage_with_buffers(input);
        if(!is_aligned_c(input) || !is_native_byteorder(input.dtype()) || input.ndim()>numpy_max_rank)
            throw nb::value_error("rank_positive requires aligned contiguous native input");
        const auto in_ndim=input.ndim();
        const auto in_dtype=input.dtype();
        Py_ssize_t in_shape[numpy_max_rank]{};
        std::copy_n(input.shape(),in_ndim,in_shape);
        auto result=empty_c_array<std::uint8_t>(in_shape,int(in_ndim));
        revalidate_array(input,in_dtype,in_shape,in_ndim,true,true,false,true,"rank_positive input changed during allocation");
        const auto* in_ptr=input.data();
        const auto n=std::size_t(input.size());
        auto* out=result.mutable_data();
        const auto kind=in_dtype.kind();const auto width=in_dtype.itemsize();
        // Dtype dispatch copies a Python dtype reference: finish it before
        // releasing the GIL, even though the subsequent comparison is native.
        const auto type=(kind=='f' || kind=='c' || kind=='m' || kind=='M')
            ? slimcv::PixelType::int64:pixel_type(in_dtype);
        bool invalid=false;
        {
            nb::gil_scoped_release release;std::size_t consumed=0;
            if(kind=='b' || (kind=='u' && width==1)) {
#ifdef SLIMCV_AVX2
                if(slimcv::has_avx2())consumed=slimcv::simd::rank_positive(in_ptr,out,n,slimcv::PixelType::uint8);
#endif
            }
            if(kind=='c') {
                for(std::size_t i=0;i<n;++i) {
                    if(width==8){const auto* p=static_cast<const float*>(in_ptr)+2*i;invalid|=std::isnan(p[0]) || std::isnan(p[1]);out[i]=(!std::isnan(p[0]) && !std::isnan(p[1]) && (p[0]>0 || (p[0]==0 && p[1]>0))) ? 255:0;}
                    else if(width>16){const auto* p=static_cast<const long double*>(in_ptr)+2*i;invalid|=std::isnan(p[0]) || std::isnan(p[1]);out[i]=(!std::isnan(p[0]) && !std::isnan(p[1]) && (p[0]>0 || (p[0]==0 && p[1]>0))) ? 255:0;}
                    else{const auto* p=static_cast<const double*>(in_ptr)+2*i;invalid|=std::isnan(p[0]) || std::isnan(p[1]);out[i]=(!std::isnan(p[0]) && !std::isnan(p[1]) && (p[0]>0 || (p[0]==0 && p[1]>0))) ? 255:0;}
                }
            } else if(kind=='f') {
                for(std::size_t i=0;i<n;++i) {
                    if(width>8){const auto value=static_cast<const long double*>(in_ptr)[i];out[i]=!std::isnan(value) && value>0 ? 255:0;continue;}
                    double value;
                    if(width==2){const auto word=static_cast<const std::uint16_t*>(in_ptr)[i];value=slimcv::detail::decode_half(word);invalid|=(word&0x7c00)==0x7c00 && (word&0x03ff) && !(word&0x0200);}
                    else if(width==4){const float f=static_cast<const float*>(in_ptr)[i];std::uint32_t word;std::memcpy(&word,&f,4);invalid|=(word&0x7f800000)==0x7f800000 && (word&0x007fffff) && !(word&0x00400000);value=f;}
                    else{value=static_cast<const double*>(in_ptr)[i];std::uint64_t word;std::memcpy(&word,&value,8);invalid|=(word&0x7ff0000000000000ULL)==0x7ff0000000000000ULL && (word&0x000fffffffffffffULL) && !(word&0x0008000000000000ULL);}
                    out[i]=!std::isnan(value) && value>0 ? 255:0;
                }
            } else {
                switch(type) {
                    #define POS(tag,T) case slimcv::PixelType::tag:positive<T>(in_ptr,out,consumed,n);break;
                    POS(boolean,std::uint8_t) POS(uint8,std::uint8_t) POS(int8,std::int8_t)
                    POS(uint16,std::uint16_t) POS(int16,std::int16_t) POS(uint32,std::uint32_t) POS(int32,std::int32_t) POS(uint64,std::uint64_t) POS(int64,std::int64_t)
                    #undef POS
                    default:break;
                }
            }
        }
        return nb::make_tuple(result,invalid);
    });
    module.def("rank_bins",[](slimcv::bindings::array image) {
        const auto dtype=image.dtype();
        if(dtype.kind()!='u' || image.itemsize()!=2 || !is_native_byteorder(dtype)
            || !is_c_contiguous(image))
            throw nb::type_error("rank bins requires a native contiguous uint16 array");
        check_array_storage_with_buffers(image);
        if(reinterpret_cast<std::uintptr_t>(image.data())%alignof(std::uint16_t))
            image=copy_array(image);
        const auto* data=static_cast<const std::uint16_t*>(image.data());
        const auto count=std::size_t(image.size());
        std::uint16_t maximum=0;
        {nb::gil_scoped_release release;maximum=slimcv::rank_max_u16(data,count);}
        return std::size_t(std::max(std::uint16_t{3},maximum))+1;
    });
    module.def("rank_noise_footprint",[](nb::object footprint,std::vector<nb::object> requested_shifts) {
        const auto rank=requested_shifts.size();if(rank!=2 && rank!=3)throw nb::value_error("invalid noise footprint rank");
        // This is an object/index provider stage, before dtype conversion and
        // shift-to-signed-char admission. Preserve NumPy's checked indexing,
        // including bool/vector keys and the original 3D x/y ordering quirk.
        const auto shape=footprint.attr("shape");
        auto indices = slimcv::bindings::sized_tuple(static_cast<Py_ssize_t>(rank));
        for(std::size_t axis=0;axis<rank;++axis) {
            const auto extent=nb::cast<Py_ssize_t>(shape[nb::int_(axis)]);
            const auto center=nb::int_(extent/2);
            auto value=nb::steal<nb::object>(PyNumber_Add(center.ptr(),requested_shifts[axis==0 ? 1:axis==1 ? 0:2].ptr()));
            if(!value)throw nb::python_error();
            slimcv::bindings::tuple_set_item(indices, static_cast<Py_ssize_t>(axis), value);
        }
        nb::object copy;
        if(nb::isinstance<slimcv::bindings::array>(footprint)){
            const auto array=nb::borrow<slimcv::bindings::array>(footprint);
            check_array_storage_with_buffers(array);
            if(is_exact_ndarray(array))copy=copy_array(array);
        }
        if(!copy)copy=footprint.attr("copy")();
        const auto zero=nb::int_(0);
        if(PyObject_SetItem(copy.ptr(),indices.ptr(),zero.ptr())<0)throw nb::python_error();
        return copy;
    });
    const auto run_rank=[numpy](slimcv::bindings::array image,slimcv::bindings::array footprint,nb::object mask_object,slimcv::bindings::array output,std::vector<nb::object> requested_shifts,std::size_t bins,int operation,int mode,nb::handle p0={},nb::handle p1={}) {
        if(mode==0 && (operation<0 || operation>12 || !(slimcv::rank_histogram_capabilities() & (std::uint32_t{1}<<operation))))throw nb::value_error("invalid rank operation");
        if(mode==1 && (operation<13 || operation>15))throw nb::value_error("invalid rank statistics operation");
        if(mode==3 && (operation<17 || operation>25))throw nb::value_error("invalid rank percentile operation");
        if (image.ndim() != 2 && (image.ndim() != 3 || mode >= 2))
            return run_rank_nd(image, footprint, mask_object, output, requested_shifts, bins, operation, p0, p1);
        const int rank=int(requested_shifts.size());
        if(image.ndim()!=rank)throw nb::type_error("Function call with ambiguous argument types");
        RankBuffers buffers(image, footprint, mask_object, output, rank, RankProtocol::standard,
                            "rank requires prepared unsigned buffers");
        std::array<int,3> shifts{};
        for(int axis=0;axis<rank;++axis)shifts[axis]=shift(requested_shifts[axis]);
        double lower=0.,upper=1.;
        if(mode==3) {
            // Match Cython argument conversion, including NumPy scalar and
            // array __float__ warning/error behavior; do not normalize via
            // Python float(), and finish both before center validation/GIL.
            lower=percentile_parameter(p0);
            upper=percentile_parameter(p1);
        }
        buffers.revalidate();
        slimcv::RankView view;
        buffers.set_pointers(view);
        buffers.set_geometry(view, bins);
        set_rank_center(view, rank, shifts);
        // These invalid buffers are undefined upstream: reject rather than
        // reproduce unchecked Cython reads/writes outside an allocation.
        if(output.shape(rank)<1)throw nb::value_error("rank output pixel depth must be positive");
        for(int axis=0;axis<rank;++axis)if(output.shape(axis)<image.shape(axis))throw nb::value_error("rank output is smaller than image");
        if(buffers.has_mask) {
            if(buffers.mask.size()<image.size())throw nb::value_error("rank mask storage is smaller than image");
            view.mask=static_cast<const std::uint8_t*>(buffers.mask.data());
        }
        view.serial_alias=shares_memory(numpy,image,output) || (buffers.has_mask && shares_memory(numpy,buffers.mask,output));
        const auto depth=std::size_t(output.shape(rank));
        if(operation>=9 && shares_memory(numpy,footprint,output))throw nb::value_error("overlapping buffers are outside rank-histogram-v3 parity");
        const bool feedback_operation=operation>=5 && operation<=8;
        const auto original_aliases=feedback_operation ? slimcv::rank_aliases(view):slimcv::RankAliases{};
        const bool keep_original=feedback_operation && (original_aliases.image_output ||
            original_aliases.mask_output || shares_memory(numpy,footprint,output));
        // Feedback uses byte-safe loads and stores through the live aliases.
        const auto staged_out = buffers.prepare(view, keep_original);
        {nb::gil_scoped_release release;
            const auto op=static_cast<slimcv::RankOperation>(operation);
            if(mode==3)slimcv::rank_percentile_into(view,op,lower,upper);
            else if(mode==1)slimcv::rank_statistics_into(view,op);
            else if(mode==2)slimcv::rank_windowed_histogram_into(view,depth);
            else if(feedback_operation)slimcv::rank_filter_into(view,op,original_aliases);
            else slimcv::rank_filter_into(view,op);
        }
        copy_staged_output(output, staged_out);
    };
    module.def("rank_run",[run_rank](slimcv::bindings::array a,slimcv::bindings::array f,nb::object m,slimcv::bindings::array o,std::vector<nb::object> s,std::size_t b,int op){run_rank(a,f,m,o,s,b,op,0);
    }, nb::arg("image"), nb::arg("footprint"), nb::arg("mask").none(), nb::arg("output"), nb::arg("shifts"), nb::arg("bins"), nb::arg("operation"));
    module.def("rank_statistics_run",[run_rank](slimcv::bindings::array a,slimcv::bindings::array f,nb::object m,slimcv::bindings::array o,std::vector<nb::object> s,std::size_t b,int op){run_rank(a,f,m,o,s,b,op,1);
    }, nb::arg("image"), nb::arg("footprint"), nb::arg("mask").none(), nb::arg("output"), nb::arg("shifts"), nb::arg("bins"), nb::arg("operation"));
    module.def("rank_windowed_histogram_run",[run_rank](slimcv::bindings::array a,slimcv::bindings::array f,nb::object m,slimcv::bindings::array o,std::vector<nb::object> s,std::size_t b){run_rank(a,f,m,o,s,b,16,2);
    }, nb::arg("image"), nb::arg("footprint"), nb::arg("mask").none(), nb::arg("output"), nb::arg("shifts"), nb::arg("bins"));
    module.def("rank_percentile_run",[run_rank](slimcv::bindings::array a,slimcv::bindings::array f,nb::object m,slimcv::bindings::array o,std::vector<nb::object> s,std::size_t b,int op,nb::object p0,nb::object p1){run_rank(a,f,m,o,s,b,op,3,p0,p1);
    }, nb::arg("image"), nb::arg("footprint"), nb::arg("mask").none(), nb::arg("output"), nb::arg("shifts"), nb::arg("bins"),
       nb::arg("operation"), nb::arg("p0"), nb::arg("p1"));
    module.def("rank_decisions_run",[](slimcv::bindings::array image,slimcv::bindings::array footprint,nb::object mask_object,slimcv::bindings::array output,std::vector<nb::object> requested_shifts,std::size_t bins,int operation) {
        if(operation!=29 && operation!=30)throw nb::value_error("invalid rank decisions operation");
        if (image.ndim() != 2 && image.ndim() != 3)
            return run_rank_nd(image, footprint, mask_object, output, requested_shifts, bins, operation);
        const int rank=int(requested_shifts.size());
        if(image.ndim()!=rank)throw nb::type_error("Function call with ambiguous argument types");
        RankBuffers buffers(image, footprint, mask_object, output, rank, RankProtocol::captured,
                            "rank decisions requires prepared unsigned buffers");
        const bool tight_output=output.shape(rank)==1 &&
            std::equal(image.shape(),image.shape()+rank,output.shape());
        const bool overlaps_output=tight_output &&
            (spans_overlap(image,output) || spans_overlap(footprint,output) ||
             (buffers.has_mask && buffers.mask.size()==image.size() && spans_overlap(buffers.mask,output)));
        slimcv::RankView view;
        buffers.set_geometry(view, bins);
        const int skip = 3 - rank;
        std::array<Py_ssize_t,3> output_shape{};
        std::copy_n(output.shape(), rank, output_shape.begin());
        const auto depth = output.shape(rank), mask_size = buffers.has_mask ? buffers.mask.size() : Py_ssize_t{0};
        std::array<int,3> shifts{};
        for(int axis=0;axis<rank;++axis)shifts[axis]=decisions_shift(requested_shifts[axis]);
        buffers.revalidate();
        set_rank_center(view, rank, shifts);
        if(depth<1)throw nb::value_error("rank output pixel depth must be positive");
        for(int axis=0;axis<rank;++axis)if(output_shape[axis]<Py_ssize_t(view.shape[axis+skip]))throw nb::value_error("rank output is smaller than image");
        if(buffers.has_mask && std::size_t(mask_size)<view.shape[0]*view.shape[1]*view.shape[2])throw nb::value_error("rank mask storage is smaller than image");
        if(overlaps_output)throw nb::value_error("overlapping buffers are outside rank-decisions-v1 parity");
        const auto staged_out = buffers.prepare(view, false);
        {nb::gil_scoped_release release;slimcv::rank_decisions_into(view,static_cast<slimcv::RankOperation>(operation));}
        copy_staged_output(output, staged_out);
    }, nb::arg("image"), nb::arg("footprint"), nb::arg("mask").none(), nb::arg("output"), nb::arg("shifts"), nb::arg("bins"), nb::arg("operation"));
    module.def("rank_bilateral_run",[](slimcv::bindings::array image,slimcv::bindings::array footprint,nb::object mask_object,slimcv::bindings::array output,std::vector<nb::object> requested_shifts,std::size_t bins,int operation,nb::object s0,nb::object s1) {
        if(operation<26 || operation>28)throw nb::value_error("invalid rank bilateral operation");
        if (image.ndim() != 2)
            return run_rank_nd(image, footprint, mask_object, output, requested_shifts, bins, operation, s0, s1);
        if(requested_shifts.size()!=2)throw nb::type_error("Function call with ambiguous argument types");
        RankBuffers buffers(image, footprint, mask_object, output, 2, RankProtocol::captured,
                            "rank bilateral requires prepared unsigned buffers");
        // Image/output and mask/output feedback are supported by the kernel.
        const bool footprint_alias=output.shape(2)==1 &&
            std::equal(image.shape(),image.shape()+2,output.shape()) &&
            spans_overlap(footprint,output);
        slimcv::RankView view;
        buffers.set_geometry(view, bins);
        const auto output_rows=output.shape(0),output_cols=output.shape(1),depth=output.shape(2);
        const auto mask_size = buffers.has_mask ? buffers.mask.size() : Py_ssize_t{0};
        const auto sx=shift(requested_shifts[0]),sy=shift(requested_shifts[1]);
        const auto lower=bilateral_radius(s0),upper=bilateral_radius(s1);
        buffers.revalidate();
        set_rank_center(view, 2, {sx, sy, 0});
        // Undefined upstream extents remain safely rejected before writes.
        if(depth<1)throw nb::value_error("rank output pixel depth must be positive");
        if(output_rows<Py_ssize_t(view.shape[1]) || output_cols<Py_ssize_t(view.shape[2]))throw nb::value_error("rank output is smaller than image");
        if(buffers.has_mask && std::size_t(mask_size)<view.shape[1]*view.shape[2])throw nb::value_error("rank mask storage is smaller than image");
        if(footprint_alias)throw nb::value_error("rank bilateral footprint/output alias is outside defined coverage");
        buffers.set_pointers(view);
        if (buffers.has_mask) view.mask = static_cast<const std::uint8_t*>(buffers.mask.data());
        const auto feedback = slimcv::rank_aliases(view);
        const auto staged_out = buffers.prepare(view, feedback.image_output || feedback.mask_output);
        {nb::gil_scoped_release release;slimcv::rank_bilateral_into(view,static_cast<slimcv::RankOperation>(operation),lower,upper);}
        copy_staged_output(output, staged_out);
    }, nb::arg("image"), nb::arg("footprint"), nb::arg("mask").none(), nb::arg("output"), nb::arg("shifts"), nb::arg("bins"),
       nb::arg("operation"), nb::arg("s0"), nb::arg("s1"));
}
