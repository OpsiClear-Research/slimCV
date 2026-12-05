#include "slimcv/structure_tensor.hpp"
#include "bind_numeric.hpp"
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"
#include <cstring>
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <vector>

namespace nb = nanobind;
void bind_structure_tensor(nb::module_& module){
    module.def("structure_tensor",[](slimcv::bindings::array image,nb::list kernels,const std::vector<std::size_t>& axes,
        const std::vector<int>& modes,double cval,bool xy)->nb::object{
        if(!slimcv::bindings::is_native_byteorder(image.dtype()))throw nb::type_error("native byte order required");
        const auto type=slimcv::bindings::real_pixel_type(image.dtype());
        if(image.ndim()<2 || image.ndim()>5 || modes.size()!=std::size_t(image.ndim()) || axes.size()!=std::size_t(kernels.size()))throw nb::value_error("invalid structure tensor plan");
        slimcv::bindings::check_array_storage_with_buffers(image);
        auto input=slimcv::bindings::array::ensure(image,slimcv::bindings::array::c_style);
        if(!input)throw nb::type_error("unable to make structure tensor input contiguous");
        if(!slimcv::bindings::is_aligned(input))input=slimcv::bindings::copy_array(input);
        const auto in_dtype=input.dtype();
        std::vector<std::size_t> shape;std::vector<Py_ssize_t> dimensions;
        for(Py_ssize_t axis=0;axis<input.ndim();++axis){shape.push_back(std::size_t(input.shape(axis)));dimensions.push_back(input.shape(axis));}
        std::vector<slimcv::GaussianBorder> borders;
        for(auto mode:modes)borders.push_back(static_cast<slimcv::GaussianBorder>(mode));
        std::vector<slimcv::GaussianPass> smoothing;
        for(std::size_t i=0;i<axes.size();++i){
            if(axes[i]>=shape.size())throw nb::value_error("invalid structure tensor smoothing axis");
            auto coefficients = slimcv::bindings::array::ensure(kernels[i]);
            if (!coefficients) throw nb::value_error("one-dimensional smoothing coefficients required");
            slimcv::bindings::check_array_storage_with_buffers(coefficients);
            auto weights=slimcv::bindings::array_t<double,slimcv::bindings::array::c_style|slimcv::bindings::array::forcecast>::ensure(coefficients);
            if(!weights || weights.ndim()!=1)throw nb::value_error("one-dimensional smoothing coefficients required");
            slimcv::GaussianPass pass;pass.axis=axes[i];pass.border=borders[axes[i]];pass.cval=cval;
            pass.weights.resize(std::size_t(weights.size()));
            if (weights.size()) std::memcpy(pass.weights.data(), weights.data(), std::size_t(weights.nbytes()));
            smoothing.push_back(std::move(pass));
        }
        nb::list result;std::vector<slimcv::bindings::array> storage;std::vector<void*> output;
        const auto dtype=type==slimcv::PixelType::float32 ? slimcv::bindings::dtype::of<float>() : slimcv::bindings::dtype::of<double>();
        for(std::size_t field=0;field<shape.size()*(shape.size()+1)/2;++field){
            storage.emplace_back(dtype,dimensions);output.push_back(storage.back().mutable_data());result.append(storage.back());
        }
        slimcv::bindings::revalidate_array(input,in_dtype,dimensions.data(),Py_ssize_t(dimensions.size()),true,true,false,true,"structure_tensor input changed during allocation");
        const auto* in_ptr=input.data();
        bool supported;
        {nb::gil_scoped_release release;supported=slimcv::structure_tensor_into(in_ptr,type,output.data(),shape,smoothing,borders,cval,xy);}
        return supported ? nb::object(result) : nb::none();
    });
}
