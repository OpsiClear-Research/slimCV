#include "bind_numpy.hpp"
#include "slimcv/hessian.hpp"
#include "bind_numeric.hpp"
#include "bind_helpers.hpp"
#include "bind_array_storage.hpp"
#include <cstring>
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <vector>
namespace nb = nanobind;
void bind_hessian(nb::module_& module){
 module.def("hessian_matrix",[](slimcv::bindings::array image,nb::list specifications,double cval,bool gaussian,bool xy)->nb::object{
  const auto dtype_in=image.dtype();
  if(!slimcv::bindings::is_native_byteorder(dtype_in) || image.ndim()<1 || image.ndim()>5)throw nb::value_error("invalid Hessian input plan");
  const auto type=slimcv::bindings::real_pixel_type(dtype_in);
  slimcv::bindings::check_array_storage_with_buffers(image);
  auto input=slimcv::bindings::array::ensure(image,NPY_ARRAY_CARRAY_RO);
  if(!input)throw nb::value_error("contiguous aligned Hessian input required");
  const auto in_dtype=input.dtype();
  std::vector<std::size_t> shape;std::vector<Py_ssize_t> dimensions;
  for(Py_ssize_t axis=0;axis<input.ndim();++axis){shape.push_back(std::size_t(input.shape(axis)));dimensions.push_back(input.shape(axis));}
  std::vector<std::vector<slimcv::HessianPass>> plans;
  for(auto list:specifications){std::vector<slimcv::HessianPass> passes;
   for(auto entry:nb::cast<nb::list>(list)){const auto tuple=nb::cast<nb::tuple>(entry);if(tuple.size()!=4)throw nb::value_error("invalid Hessian pass tuple");
    auto coefficients = slimcv::bindings::array::ensure(tuple[1]);
    if (!coefficients) throw nb::value_error("one-dimensional Hessian coefficients required");
    slimcv::bindings::check_array_storage_with_buffers(coefficients);
    auto weights=slimcv::bindings::array_t<double,slimcv::bindings::array::c_style|slimcv::bindings::array::forcecast>::ensure(coefficients);if(!weights || weights.ndim()!=1)throw nb::value_error("one-dimensional Hessian coefficients required");
    slimcv::HessianPass p;p.filter.axis=nb::cast<std::size_t>(tuple[0]);p.filter.weights.resize(std::size_t(weights.size()));
    if (weights.size()) std::memcpy(p.filter.weights.data(), weights.data(), std::size_t(weights.nbytes()));
    p.filter.border=static_cast<slimcv::GaussianBorder>(nb::cast<int>(tuple[2]));p.filter.cval=cval;p.derivative=nb::cast<bool>(tuple[3]);passes.push_back(std::move(p));
   }plans.push_back(std::move(passes));
  }
  const auto dtype=type==slimcv::PixelType::float32 ? slimcv::bindings::dtype::of<float>() : slimcv::bindings::dtype::of<double>();
  nb::list result;std::vector<slimcv::bindings::array> storage;std::vector<void*> output;
  for(std::size_t field=0;field<shape.size()*(shape.size()+1)/2;++field){storage.emplace_back(dtype,dimensions);output.push_back(storage.back().mutable_data());result.append(storage.back());}
  slimcv::bindings::revalidate_array(input,in_dtype,dimensions.data(),Py_ssize_t(dimensions.size()),true,true,false,true,"Hessian input changed during allocation");
  const auto* in_ptr=input.data();
  bool valid;{nb::gil_scoped_release release;valid=slimcv::hessian_matrix_into(in_ptr,type,output.data(),shape,plans,gaussian,xy);}
  return valid ? nb::object(result) : nb::none();
 });
}
