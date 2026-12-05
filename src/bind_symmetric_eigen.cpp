#include "slimcv/symmetric_eigen.hpp"
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <cstdint>
#include <utility>
#include <vector>
#include <algorithm>

namespace nb = nanobind;
namespace {

template<class T>
slimcv::bindings::array prepare_field(const slimcv::bindings::array& input) {
    using namespace slimcv::bindings;
    check_array_storage_with_buffers(input);
    auto array=slimcv::bindings::array_t<T,slimcv::bindings::array::c_style|slimcv::bindings::array::forcecast>::ensure(input);
    if(array && (!is_aligned(array) || reinterpret_cast<std::uintptr_t>(array.data())%alignof(T)))
        array=copy_array(array);
    return array;
}

} // namespace

void bind_symmetric_eigen(nb::module_& m) {
    using namespace slimcv::bindings;
    const auto np = nb::module_::import_("numpy");
    const nb::object array_type = np.attr("ndarray"), memmap_type = np.attr("memmap");
    const nb::object float32_type = np.attr("float32"), float64_type = np.attr("float64");
    m.def("symmetric_eigenvalues",[np,array_type,memmap_type,float32_type,float64_type](nb::object elements,bool legacy_scalars)->nb::object {
        const auto array_like=[&](nb::handle x){const auto t=x.type();return t.is(array_type) || t.is(memmap_type);};
        const auto field_like=[&](nb::handle x){const auto t=x.type();return array_like(x) || t.is(float32_type) || t.is(float64_type);};
        const auto check_field=[&](nb::handle value){
            if(array_like(value))check_array_storage_with_buffers(nb::borrow<slimcv::bindings::array>(value));
        };
        if(!PyList_CheckExact(elements.ptr()) && !PyTuple_CheckExact(elements.ptr()) && !array_like(elements))return nb::none();
        if(array_like(elements) && nb::borrow<slimcv::bindings::array>(elements).ndim()==0)return nb::none();
        check_field(elements);
        auto sequence=nb::borrow<nb::sequence>(elements);const auto length=nb::len(sequence);
        if(!length)return nb::none();
        const auto original_first=sequence[0];if(!field_like(original_first))return nb::none();
        check_field(original_first);
        const auto first=slimcv::bindings::array::ensure(original_first);if(!first)return nb::none();
        const auto scalar_type=dtype_typeobj(first.dtype());
        if(!scalar_type.is(float32_type) && !scalar_type.is(float64_type))return nb::none();
        const bool single=first.itemsize()==4,pair=length==3;
        const auto dimension=pair ? std::size_t(2) : std::size_t(first.ndim());
        if(!dimension || dimension>64 || length<dimension*(dimension+1)/2)return nb::none();
        if(!pair && first.ndim()>30){
            // NumPy's supported rank differs between major releases. Probe
            // metadata only, matching the reference's intermediate matrix.
            const auto rank = first.ndim() + 2;
            auto probe = sized_tuple(rank);
            for (Py_ssize_t i = 0; i < rank; ++i)
                tuple_set_item(probe, i, nb::int_(0));
            try{np.attr("empty")(probe);}
            catch(nb::python_error& error){if(error.matches(PyExc_ValueError)){error.restore();PyErr_Clear();return nb::none();}throw;}
        }
        const auto count=dimension*(dimension+1)/2;
        constexpr auto input_changed="symmetric_eigen input changed during allocation";
        const ValidatedView input(first,first.dtype(),input_changed,
            {.require_c_style=false,.require_aligned=false,.require_native=false});
        const auto* dimensions=input.shape_data();
        const std::vector<Py_ssize_t> shape(dimensions,dimensions+input.ndim());
        auto target_shape = sized_tuple(input.ndim());
        for (Py_ssize_t i = 0; i < input.ndim(); ++i)
            tuple_set_item(target_shape, i, nb::int_(shape[i]));
        std::vector<slimcv::bindings::array> raw;raw.reserve(count);bool middle_scalar=false;
        for(std::size_t field=0;field<count;++field){
            const auto original=sequence[Py_ssize_t(field)];if(!field_like(original))return nb::none();
            if(field==1)middle_scalar=!array_like(original);
            check_field(original);
            auto array=slimcv::bindings::array::ensure(original);if(!array || array.dtype().kind()!='f' || !dtype_typeobj(array.dtype()).is(scalar_type))return nb::none();
            if(!shapes_equal(array,dimensions,input.ndim())){
                try{array=slimcv::bindings::array::ensure(np.attr("broadcast_to")(array,target_shape));}
                catch(nb::python_error& error){if(error.matches(PyExc_ValueError) || error.matches(PyExc_TypeError)){error.restore();PyErr_Clear();return nb::none();}throw;}
                if(!array)return nb::none();
            }
            raw.push_back(std::move(array));
        }
        const auto& first_dtype=input.dtype();
        slimcv::PairPrecision precision=slimcv::PairPrecision::native;
        if(pair && single && input.ndim()==0 && legacy_scalars)
            precision=middle_scalar ? slimcv::PairPrecision::wide_scalar : slimcv::PairPrecision::wide_scalar_narrow_square;
        const auto field_dtype=single ? slimcv::bindings::dtype::of<float>() : slimcv::bindings::dtype::of<double>();
        slimcv::bindings::dtype dtype=(pair || !single) ? first_dtype : field_dtype;
        if(!is_native_byteorder(dtype))dtype=nb::borrow<slimcv::bindings::dtype>(dtype.attr("newbyteorder")("="));
        auto out_shape=shape;
        if(pair)out_shape.insert(out_shape.begin(),Py_ssize_t(dimension));else out_shape.push_back(Py_ssize_t(dimension));
        auto output=empty_c_array(dtype,out_shape.data(),int(out_shape.size()));
        std::vector<slimcv::bindings::array> prepared;prepared.reserve(count);
        const auto prepare=single ? &prepare_field<float> : &prepare_field<double>;
        for(const auto& field:raw){
            auto array=prepare(field);
            if(!array)return nb::none();
            prepared.push_back(std::move(array));
        }
        input.validate();
        revalidate_array(output,dtype,out_shape.data(),Py_ssize_t(out_shape.size()),true,true,true,true,"symmetric_eigen output changed during allocation");
        std::vector<const void*> fields;fields.reserve(count);
        for(const auto& field:prepared){
            revalidate_array(field,field_dtype,dimensions,input.ndim(),true,true,false,true,"symmetric_eigen field changed during allocation");
            fields.push_back(field.data());
        }
        auto* out_ptr=output.mutable_data();
        const auto total=std::size_t(input.size());
        bool supported;
        {nb::gil_scoped_release release;supported=slimcv::symmetric_eigenvalues_into(fields.data(),out_ptr,total,dimension,single,pair,precision,!pair);}
        if(!supported)return nb::none();
        if(pair && !is_native_byteorder(first))return output.attr("astype")(first.dtype(),nb::arg("copy")=false);
        if(pair)return output;
        // Preserve NumPy's reversed-last-axis/transposed view without a
        // second full output copy; the solver writes ascending AoS data.
        auto leading_shape=shape;leading_shape.insert(leading_shape.begin(),Py_ssize_t(dimension));
        const auto last_stride=output.strides(output.ndim()-1);
        std::vector<Py_ssize_t> strides{-last_stride};
        for(Py_ssize_t axis=0;axis<input.ndim();++axis)strides.push_back(output.strides(axis));
        const auto* start=static_cast<const char*>(output.data());
        if(total != 0)start+=(dimension-1)*std::size_t(last_stride);
        auto view = slimcv::bindings::array(dtype, leading_shape, strides, start, output);
        PyArray_ENABLEFLAGS(view.array_ptr(), NPY_ARRAY_WRITEABLE);
        return view;
    });
}
