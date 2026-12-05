#include "slimcv/crop.hpp"
#include "bind_array_storage.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/pair.h>
#include <algorithm>
#include <limits>
#include <cstdint>
namespace nb = nanobind;
namespace {
slimcv::CropView view(const slimcv::bindings::array& a) {
    return {a.data(),{a.shape(),a.shape()+a.ndim()},{a.strides(),a.strides()+a.ndim()},std::size_t(a.itemsize())};
}
// Conservative byte intervals suffice: shipping outputs are owning and dense.
std::pair<std::uintptr_t,std::uintptr_t> bounds(const slimcv::bindings::array& a) {
    if(!a.size())return {0,0};
    auto low=reinterpret_cast<std::uintptr_t>(a.data()),high=low;
    const auto maximum=std::numeric_limits<std::uintptr_t>::max();
    for(Py_ssize_t i=0;i<a.ndim();++i) {
        const auto stride=a.strides(i);const auto count=std::uintptr_t(a.shape(i)-1);
        const auto step=stride<0?std::uintptr_t(-(stride+1))+1:std::uintptr_t(stride);
        if(step && count>maximum/step)throw nb::value_error("crop storage span overflow");
        const auto distance=count*step;
        if(stride<0){if(distance>low)throw nb::value_error("crop storage span overflow");low-=distance;}
        else {if(distance>maximum-high)throw nb::value_error("crop storage span overflow");high+=distance;}
    }
    if(std::size_t(a.itemsize())>maximum-high)throw nb::value_error("crop storage span overflow");
    return {low,high+std::size_t(a.itemsize())};
}
std::vector<slimcv::CropSlice> slices(const slimcv::bindings::array& a,const nb::tuple& supplied) {
    if(supplied.size()!=std::size_t(a.ndim()))throw nb::value_error("crop slice rank mismatch");
    std::vector<slimcv::CropSlice> result;result.reserve(supplied.size());
    for(auto value:supplied) {
        Py_ssize_t start,stop,step;
        if(!PySlice_Check(value.ptr()))throw nb::type_error("crop requires basic slices");
        if(PySlice_Unpack(value.ptr(),&start,&stop,&step)<0)throw nb::python_error();
        if(step!=1)throw nb::value_error("crop requires step-one slices");
        result.push_back({start,stop});
    }
    return result;
}
}
void bind_crop(nb::module_& m) {
    m.def("crop_view",[](slimcv::bindings::array a,nb::tuple supplied)->nb::object {
        const auto prepared=slices(a,supplied);
        const auto plan = slimcv::crop_view(view(a), prepared);
        auto index = slimcv::bindings::sized_tuple(static_cast<Py_ssize_t>(plan.axes.size()));
        for (std::size_t i = 0; i < plan.axes.size(); ++i) {
            const auto& axis = plan.axes[i];
            slimcv::bindings::tuple_set_item(index, static_cast<Py_ssize_t>(i),
                nb::slice(axis.start, axis.stop, std::ptrdiff_t{1}));
        }
        auto* result=PyObject_GetItem(a.ptr(),index.ptr());if(!result)throw nb::python_error();return nb::steal<nb::object>(result);
    },nb::arg("array").noconvert(),nb::arg("slices").noconvert());
    m.def("crop_copy_into",[](slimcv::bindings::array input,slimcv::bindings::array output) {
        if(!output.writeable())throw nb::value_error("crop output is read-only");
        if(input.itemsize()==0)throw nb::type_error("crop requires nonzero itemsize");
        if(input.dtype().has_fields()||nb::cast<bool>(input.dtype().attr("hasobject"))||PyObject_RichCompareBool(input.dtype().ptr(),output.dtype().ptr(),Py_EQ)!=1)throw nb::type_error("crop requires matching POD dtype");
        if(input.ndim()!=output.ndim())throw nb::value_error("crop output shape mismatch");
        std::vector<slimcv::CropSlice> all;
        for(Py_ssize_t i=0;i<input.ndim();++i){if(input.shape(i)!=output.shape(i))throw nb::value_error("crop output shape mismatch");all.push_back({0,input.shape(i)});}
        if(!output.owndata())throw nb::value_error("crop output must own its storage");
        if(!input.owndata())slimcv::bindings::check_array_storage_with_buffers(input);
        if(output.size()) {
            std::vector<std::pair<Py_ssize_t,Py_ssize_t>> axes;
            for(Py_ssize_t i=0;i<output.ndim();++i)if(output.shape(i)>1)axes.push_back({output.strides(i),output.shape(i)});
            std::sort(axes.begin(),axes.end());auto expected=output.itemsize();
            for(const auto& axis:axes) {
                if(axis.first!=expected)throw nb::value_error("crop output must have dense positive strides");
                if(axis.second>std::numeric_limits<Py_ssize_t>::max()/expected)throw nb::value_error("crop output span overflow");
                expected*=axis.second;
            }
        }
        const auto source=bounds(input),target=bounds(output);
        if(source.first<target.second && target.first<source.second)throw nb::value_error("crop output overlaps input");
        // Shipping output comes from empty_like: dtype/layout allocation only.
        const auto input_view=view(input);
        auto* output_data=output.mutable_data();
        const std::vector<std::ptrdiff_t> output_strides(output.strides(),output.strides()+output.ndim());
        nb::gil_scoped_release release;
        slimcv::crop_copy_into(input_view,all,output_data,output_strides);
    },nb::arg("input").noconvert(),nb::arg("output").noconvert());
}
