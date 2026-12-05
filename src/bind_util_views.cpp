#include "slimcv/array_views.hpp"
#include "slimcv/slice_along_axes.hpp"
#include "bind_array_storage.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/pair.h>
#include <limits>
#include <cstdint>
namespace nb = nanobind;
namespace {
slimcv::CropView view(const slimcv::bindings::array& a){
    return {a.data(),{a.shape(),a.shape()+a.ndim()},{a.strides(),a.strides()+a.ndim()},std::size_t(a.itemsize())};
}
nb::tuple metadata(const slimcv::CropView& a){return nb::make_tuple(a.shape,a.strides);}
std::pair<std::uintptr_t,std::uintptr_t> bounds(const slimcv::bindings::array& a) {
    if(!a.size())return {0,0};
    auto low=reinterpret_cast<std::uintptr_t>(a.data()),high=low;
    const auto maximum=std::numeric_limits<std::uintptr_t>::max();
    for(Py_ssize_t i=0;i<a.ndim();++i) {
        auto stride=a.strides(i);auto count=std::uintptr_t(a.shape(i)-1);
        auto magnitude=stride<0?std::uintptr_t(-(stride+1))+1:std::uintptr_t(stride);
        if(magnitude&&count>maximum/magnitude)throw nb::value_error("slice storage span overflow");
        auto distance=count*magnitude;
        if(stride<0){if(distance>low)throw nb::value_error("slice storage span overflow");low-=distance;}
        else {if(distance>maximum-high)throw nb::value_error("slice storage span overflow");high+=distance;}
    }
    if(std::size_t(a.itemsize())>maximum-high)throw nb::value_error("slice storage span overflow");
    return {low,high+std::size_t(a.itemsize())};
}
}
// Geometry is native; NumPy's as_strided is an explicit metadata/base-chain
// provider in the Python boundary. No payload read/copy or dtype conversion.
void bind_util_views(nb::module_& m) {
    m.def("util_view_as_blocks",[](slimcv::bindings::array a,const std::vector<std::ptrdiff_t>& block){return metadata(slimcv::view_as_blocks(view(a),block));},nb::arg("array").noconvert(),nb::arg("block"));
    m.def("util_view_as_windows",[](slimcv::bindings::array a,const std::vector<std::ptrdiff_t>& window,const std::vector<std::ptrdiff_t>& step){return metadata(slimcv::view_as_windows(view(a),window,step));},nb::arg("array").noconvert(),nb::arg("window"),nb::arg("step"));
    m.def("util_slice_view",[](slimcv::bindings::array a,nb::tuple supplied)->nb::object {
        if(supplied.size()!=std::size_t(a.ndim()))throw nb::value_error("slice rank mismatch");
        std::vector<slimcv::SliceAlongAxesPair> pairs;std::vector<std::ptrdiff_t> axes;
        for(Py_ssize_t i=0;i<a.ndim();++i) {
            Py_ssize_t start,stop,step,length;
            if(!PySlice_Check(supplied[i].ptr()))throw nb::type_error("slice requires basic slices");
            if(PySlice_GetIndicesEx(supplied[i].ptr(),a.shape(i),&start,&stop,&step,&length)<0)throw nb::python_error();
            if(step!=1)throw nb::value_error("slice requires step one");
            pairs.push_back({start,stop});axes.push_back(i);
        }
        const auto result = slimcv::slice_along_axes(view(a), pairs, &axes, false);
        auto index = slimcv::bindings::sized_tuple(static_cast<Py_ssize_t>(pairs.size()));
        for (std::size_t i = 0; i < pairs.size(); ++i) {
            const auto& axis = result.plan.axes[i];
            slimcv::bindings::tuple_set_item(index, static_cast<Py_ssize_t>(i),
                nb::slice(axis.start, axis.stop, std::ptrdiff_t{1}));
        }
        auto* out=PyObject_GetItem(a.ptr(),index.ptr());if(!out)throw nb::python_error();return nb::steal<nb::object>(out);
    },nb::arg("array").noconvert(),nb::arg("slices").noconvert());
    m.def("util_slice_copy_into",[](slimcv::bindings::array input,slimcv::bindings::array output) {
        if(!output.writeable()||!output.owndata()||!(output.flags()&slimcv::bindings::array::c_style))throw nb::value_error("slice output must be owning writable C storage");
        if(!input.owndata())slimcv::bindings::check_array_storage_with_buffers(input);
        slimcv::bindings::check_array_storage(output);
        if(!input.itemsize()||nb::cast<bool>(input.dtype().attr("hasobject"))||PyObject_RichCompareBool(input.dtype().ptr(),output.dtype().ptr(),Py_EQ)!=1)throw nb::type_error("slice copy requires matching POD dtype");
        if(input.ndim()!=output.ndim())throw nb::value_error("slice output shape mismatch");
        std::vector<slimcv::CropSlice> all;
        for(Py_ssize_t i=0;i<input.ndim();++i){if(input.shape(i)!=output.shape(i))throw nb::value_error("slice output shape mismatch");all.push_back({0,input.shape(i)});}
        const auto source=bounds(input),target=bounds(output);
        if(source.first<target.second&&target.first<source.second)throw nb::value_error("slice output overlaps input");
        const auto input_view=view(input);
        auto* output_data=output.mutable_data();
        const std::vector<std::ptrdiff_t> output_strides(output.strides(),output.strides()+output.ndim());
        nb::gil_scoped_release release;
        slimcv::crop_copy_into(input_view,all,output_data,output_strides);
    },nb::arg("input").noconvert(),nb::arg("output").noconvert());
}
