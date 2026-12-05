#include "map_array.hpp"
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace nb = nanobind;
namespace {
bool integer(const slimcv::bindings::array& array) {
    const auto kind=array.dtype().kind();const auto width=array.itemsize();
    return (kind=='i'||kind=='u') && (width==1||width==2||width==4||width==8);
}
bool numeric(const slimcv::bindings::array& array) {
    const auto kind=array.dtype().kind();const auto width=array.itemsize();
    return integer(array)||(kind=='b'&&width==1)||(kind=='f'&&(width==4||width==8))
        ||(kind=='c'&&(width==8||width==16));
}
template<class T>std::vector<std::uint64_t> words(const slimcv::bindings::array& array) {
    std::vector<std::uint64_t> output(std::size_t(array.size()));
    const auto* data=static_cast<const char*>(array.data());const auto stride=array.strides(0);
    for(std::size_t i=0;i<output.size();++i) {
        T value;std::memcpy(&value,data+std::ptrdiff_t(i)*stride,sizeof(T));output[i]=std::uint64_t(value);
    }
    return output;
}
std::vector<std::uint64_t> words(const slimcv::bindings::array& array) {
    if(array.dtype().kind()=='i')switch(array.itemsize()) {
        case 1:return words<std::int8_t>(array);case 2:return words<std::int16_t>(array);
        case 4:return words<std::int32_t>(array);case 8:return words<std::int64_t>(array);
    }
    else switch(array.itemsize()) {
        case 1:return words<std::uint8_t>(array);case 2:return words<std::uint16_t>(array);
        case 4:return words<std::uint32_t>(array);case 8:return words<std::uint64_t>(array);
    }
    throw nb::type_error("Function call with ambiguous argument types");
}
}

void bind_map_array(nb::module_& module) {
    module.def("map_array_apply",[](const slimcv::bindings::array& indices,const slimcv::bindings::array& output,
               const slimcv::bindings::array& keys,const slimcv::bindings::array& values,int workers) {
        // The complete literal Python prelude has finished before this boundary.
        // Match fused dtype admission first, then source argument buffer order.
        if(!integer(indices)||!integer(keys)||!numeric(output)||!numeric(values))
            throw nb::type_error("Function call with ambiguous argument types");
        for(const auto* array:{&indices,&output,&keys,&values}) {
            if(array->ndim()!=1)throw nb::value_error(("Buffer has wrong number of dimensions (expected 1, got "+std::to_string(array->ndim())+")").c_str());
            if(!array->writeable())throw nb::value_error("buffer source array is read-only");
            if(!slimcv::bindings::is_native_byteorder(array->dtype()))
                throw nb::value_error("Big-endian buffer not supported on little-endian compiler");
            slimcv::bindings::check_array_storage(*array);
        }
        if(indices.size()!=output.size()||values.size()<keys.size())
            throw nb::value_error("prepared map buffers have incompatible lengths");
        if(!indices.dtype().equal(keys.dtype())||!output.dtype().equal(values.dtype()))
            throw nb::type_error("Function call with ambiguous argument types");
        if(workers<1||workers>1024)throw nb::value_error("map worker snapshot outside [1,1024]");
        const auto stride=output.strides(0),width=output.itemsize();
        if(output.size()>1 && stride>-width && stride<width)
            throw nb::value_error("overlapping map output elements are outside native coverage");
        if (indices.dtype().num() == NPY_UINT8 && output.dtype().num() == NPY_UINT16 &&
            indices.strides(0) == 1 && stride == width) {
            const std::span<const std::uint8_t> input{
                static_cast<const std::uint8_t*>(indices.data()), std::size_t(indices.size())};
            const auto* key_data = static_cast<const std::uint8_t*>(keys.data());
            const auto* value_data = values.data();
            auto* destination = output.mutable_data();
            const auto key_stride = keys.strides(0), value_stride = values.strides(0);
            const auto key_count = std::size_t(keys.size());
            {
                nb::gil_scoped_release release;
                slimcv::detail::map_array_u8_u16_into(input, key_data, key_stride,
                    value_data, value_stride, key_count, destination, workers);
            }
            return output;
        }
        const auto input=words(indices),mapping=words(keys);
        const slimcv::detail::MapArrayInput plan{input.data(),input.size(),mapping.data(),values.data(),
            mapping.size(),std::size_t(width),unsigned(indices.itemsize()*8),values.strides(0)};
        const slimcv::detail::MapArrayOutput target{const_cast<void*>(output.data()),stride};
        {
            nb::gil_scoped_release release;
            slimcv::detail::map_array_into(plan,target,workers);
        }
        return output;
    },nb::arg("indices").noconvert(),nb::arg("output").noconvert(),nb::arg("keys").noconvert(),
       nb::arg("values").noconvert(),nb::arg("workers"));
}
