#include "slimcv/footprint_dense.hpp"
#include "bind_helpers.hpp"
#include "bind_array_storage.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <limits>
#include <array>
#include <algorithm>
#include <cstdint>
#include <cstring>
namespace nb = nanobind;

void bind_footprint_dense(nb::module_& module) {
    using namespace slimcv::bindings;
    module.def("footprint_rectangle_numeric_into",[](slimcv::bindings::array output) {
        check_array_storage(output);
        if(!(output.flags()&slimcv::bindings::array::c_style) || !output.writeable())
            throw nb::value_error("rectangle output must be writable C-contiguous");
        const auto dtype=output.dtype();const auto kind=dtype.kind();
        const auto itemsize=std::size_t(dtype.itemsize());
        std::array<unsigned char,16> one{};
        auto component=itemsize;
        if(kind=='b' && itemsize==1)one[0]=1;
        else if((kind=='i' || kind=='u') && (itemsize==1 || itemsize==2 || itemsize==4 || itemsize==8)) {
            switch(itemsize) {
                case 1:{const std::uint8_t value=1;std::memcpy(one.data(),&value,1);break;}
                case 2:{const std::uint16_t value=1;std::memcpy(one.data(),&value,2);break;}
                case 4:{const std::uint32_t value=1;std::memcpy(one.data(),&value,4);break;}
                default:{const std::uint64_t value=1;std::memcpy(one.data(),&value,8);break;}
            }
        } else if((kind=='f' && (itemsize==2 || itemsize==4 || itemsize==8)) ||
                  (kind=='c' && (itemsize==8 || itemsize==16))) {
            component=kind=='c' ? itemsize/2:itemsize;
            if(component==2){const std::uint16_t value=0x3c00;std::memcpy(one.data(),&value,2);}
            else if(component==4){const float value=1;std::memcpy(one.data(),&value,4);}
            else{const double value=1;std::memcpy(one.data(),&value,8);}
        } else throw nb::type_error("ordinary numeric rectangle dtype required");
        if(!is_native_byteorder(dtype)) {
            for(std::size_t offset=0;offset<itemsize;offset+=component)
                std::reverse(one.begin()+offset,one.begin()+offset+component);
        }
        // Atoms live on this call's stack, disjoint from the owned output.
        // No Python scalar conversions, dtype caches, or geometry changes.
        auto* data=output.mutable_data();const auto count=std::size_t(output.size());
        {optional_gil_release release(count>=4096);
         slimcv::footprint_dense_into(data,count,itemsize,one.data(),one.data(),
             nullptr,0,slimcv::DenseFootprint::rectangle,0.);}
    });
    module.def("footprint_dense_into",[](slimcv::bindings::array output,
        slimcv::bindings::array_t<double,slimcv::bindings::array::c_style> axis,int kind,double limit,
        slimcv::bindings::array zero,slimcv::bindings::array one) {
        if(kind<0 || kind>3)throw nb::value_error("invalid dense footprint kind");
        if(!(output.flags()&slimcv::bindings::array::c_style) || !output.writeable())
            throw nb::value_error("dense footprint output must be writable C-contiguous");
        if(has_object(output.dtype()))
            throw nb::type_error("dense footprint atoms cannot contain Python references");
        if(axis.ndim()!=1)throw nb::value_error("dense footprint axis must be one-dimensional");
        for(const auto& atom:{zero,one})
            if(atom.size()!=1 || !nb::cast<bool>(atom.dtype().attr("__eq__")(output.dtype())) || !(atom.flags()&slimcv::bindings::array::c_style))
                throw nb::value_error("dense footprint atoms must match output dtype");
        if(kind!=0) {
            const auto dimensions=kind==3 ? 3:2;
            if(output.ndim()!=dimensions)throw nb::value_error("dense footprint output rank mismatch");
            for(Py_ssize_t d=0;d<output.ndim();++d)
                if(output.shape(d)!=axis.size())throw nb::value_error("dense footprint output shape mismatch");
        }
        // Reject overlapping buffers before releasing the GIL. No dtype may
        // expose Python references to the byte-writing C++ kernel.
        check_array_storage(output);
        check_array_storage(axis);
        check_array_storage(zero);
        check_array_storage(one);
        if (!is_aligned(axis)) throw nb::value_error("dense footprint axis must be aligned");
        if (spans_overlap(output, axis) || spans_overlap(output, zero) || spans_overlap(output, one))
            throw nb::value_error("disjoint dense footprint buffers required");
        const auto itemsize=std::size_t(output.itemsize());
        auto* data=output.mutable_data();const auto count=std::size_t(output.size());
        const auto* zero_data=zero.data();const auto* one_data=one.data();
        const auto* axis_data=axis.data();const auto axis_size=std::size_t(axis.size());
        optional_gil_release release(count>=4096);
        slimcv::footprint_dense_into(data,count,
            itemsize,zero_data,one_data,axis_data,
            axis_size,static_cast<slimcv::DenseFootprint>(kind),limit);
    },nb::arg("output"),nb::arg("axis").noconvert(),nb::arg("kind"),nb::arg("limit"),
      nb::arg("zero"),nb::arg("one"));
}
