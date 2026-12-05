#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include "slimcv/corner_response.hpp"
#include "bind_helpers.hpp"
#include <array>
#include <utility>
namespace nb = nanobind;
namespace bindings=slimcv::bindings;
void bind_corner_response(nb::module_& module){
    module.def("corner_response",[](nb::list fields,int method,double parameter,bool wide)->nb::object{
        if(fields.size()!=3 || method<0 || method>3)throw nb::value_error("invalid corner response plan");
        auto first=slimcv::bindings::array::ensure(fields[0]);
        if(!first || first.dtype().kind()!='f' || (first.itemsize()!=4 && first.itemsize()!=8))return nb::none();
        const bool single=first.itemsize()==4;
        if(!single)wide=false;
        const auto first_dtype=first.dtype();
        std::array<slimcv::bindings::array,3> prepared;
        for(std::size_t f=0;f<3;++f){
            auto field=bindings::try_prepare_aligned_c_array(fields[Py_ssize_t(f)],false);
            if(!field || field.ndim()!=first.ndim() || !field.dtype().equal(first_dtype) || !bindings::is_native_byteorder(field.dtype()))
                return nb::none();
            if(!bindings::shapes_equal(field,first))return nb::none();
            prepared[f]=std::move(field);
        }
        const auto dtype=single && !wide ? slimcv::bindings::dtype::of<float>() : slimcv::bindings::dtype::of<double>();
        const auto rank = static_cast<int>(first.ndim());
        const auto count = std::size_t(first.size());
        auto output = bindings::empty_c_array(dtype, first.shape(), rank);
        nb::object second;
        void* extra = nullptr;
        if (method == 3) {
            auto array = bindings::empty_c_array(dtype, output.shape(), rank);
            extra = array.mutable_data();
            second = std::move(array);
        }
        std::array<const void*,3> pointers;
        for(std::size_t f=0;f<3;++f){
            bindings::revalidate_array(prepared[f],first_dtype,output.shape(),rank,true,true,false,false,"corner response field changed during allocation");
            pointers[f]=prepared[f].data();
        }
        auto* out_ptr=output.mutable_data();
        bool valid;
        {nb::gil_scoped_release release;valid=slimcv::corner_response_into(pointers.data(),out_ptr,extra,count,single,static_cast<slimcv::CornerResponse>(method),parameter,wide);}
        if(!valid)return nb::none();
        if(method==3)return nb::make_tuple(std::move(output),std::move(second));
        return output;
    });
}
