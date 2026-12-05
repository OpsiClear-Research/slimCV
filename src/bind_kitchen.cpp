#include "slimcv/kitchen.hpp"
#include "bind_numeric.hpp"
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/array.h>
#include <array>
#include <vector>
namespace nb = nanobind;
void bind_kitchen(nb::module_& module){
    module.def("kitchen_rosenfeld",[](slimcv::bindings::array image,const std::vector<int>& modes,double cval)->nb::object{
        if(image.ndim()!=2 || modes.size()!=2 || !slimcv::bindings::is_native_byteorder(image.dtype()))throw nb::value_error("invalid Kitchen-Rosenfeld input plan");
        const auto in_dtype=image.dtype();
        const auto type=slimcv::bindings::real_pixel_type(in_dtype);
        slimcv::bindings::check_array_storage_with_buffers(image);
        auto input=slimcv::bindings::array::ensure(image,slimcv::bindings::array::c_style);
        if(!input)throw nb::type_error("unable to make Kitchen-Rosenfeld input contiguous");
        if(!slimcv::bindings::is_aligned(input))input=slimcv::bindings::copy_array(input);
        const auto dtype=type==slimcv::PixelType::float32 ? slimcv::bindings::dtype::of<float>() : slimcv::bindings::dtype::of<double>();
        const slimcv::bindings::ValidatedView input_view(input,in_dtype,"Kitchen-Rosenfeld input changed during allocation");
        const Py_ssize_t out_shape[]{input.shape(0),input.shape(1)};
        auto output=slimcv::bindings::empty_c_array(dtype,out_shape,2);
        if(input_view.ndim()!=2)throw nb::value_error("Kitchen-Rosenfeld input changed during allocation");
        input_view.validate();
        const auto* in_ptr=input_view.data();auto* out_ptr=output.mutable_data();
        const auto rows=std::size_t(out_shape[0]),cols=std::size_t(out_shape[1]);
        const std::array<slimcv::GaussianBorder,2> borders{static_cast<slimcv::GaussianBorder>(modes[0]),static_cast<slimcv::GaussianBorder>(modes[1])};
        bool valid;
        {nb::gil_scoped_release release;valid=slimcv::kitchen_rosenfeld_into(in_ptr,out_ptr,type,rows,cols,borders,cval);}
        return valid ? nb::object(output) : nb::none();
    });
}
