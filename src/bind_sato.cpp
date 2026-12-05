#include "slimcv/sato.hpp"
#include "bind_helpers.hpp"
#include "bind_numeric.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/optional.h>
#include <algorithm>
#include <vector>
namespace nb = nanobind;
namespace bindings=slimcv::bindings;
void bind_sato(nb::module_& module){
 module.def("ridge_prepare",[](slimcv::bindings::array image,bool negative){
  if(!bindings::is_native_byteorder(image.dtype()))throw nb::value_error("native ridge input required");
  bindings::check_array_storage_with_buffers(image);
  const auto type=bindings::real_pixel_type(image.dtype());
  auto input=bindings::prepare_aligned_c_array(image,true,"native ridge input required");
  if(!negative && (type==slimcv::PixelType::float32 || type==slimcv::PixelType::float64))return input;
  const auto dtype=type==slimcv::PixelType::float32 || type==slimcv::PixelType::float64 ? input.dtype() : slimcv::bindings::dtype::of<double>();
  const bindings::ValidatedView values(input,input.dtype(),"ridge input changed during allocation");
  auto output=bindings::empty_c_array(dtype,values.shape_data(),int(values.ndim()));
  values.validate();
  const auto* in_ptr=values.data();auto* out_ptr=output.mutable_data();const auto count=values.size();
  {nb::gil_scoped_release release;slimcv::ridge_prepare_into(in_ptr,type,out_ptr,count,dtype.itemsize()==4,negative);}
  return output;
 });
 module.def("sato_accumulate",[](nb::list fields,nb::object previous,slimcv::bindings::dtype dtype,double factor,bool value_single)->nb::object{
  std::vector<slimcv::bindings::array> storage;storage.reserve(fields.size());
  Py_ssize_t shape[bindings::numpy_max_rank]{};int rank=0;slimcv::bindings::dtype field_dtype;
  for(auto entry:fields){
   auto a=bindings::try_prepare_aligned_c_array(entry,true);
   if(!a || !bindings::is_native_byteorder(a.dtype()) || a.dtype().kind()!='f' || (a.itemsize()!=4 && a.itemsize()!=8) || a.ndim()<2 || a.ndim()>3)
    throw nb::value_error("native Sato Hessian fields required");
   if(storage.empty()){
    rank=int(a.ndim());
    std::copy_n(a.shape(),rank,shape);
    field_dtype=a.dtype();
   } else if(!a.dtype().is(field_dtype) || !bindings::shapes_equal(a,shape,rank)){
    throw nb::value_error("homogeneous Sato Hessian fields required");
   }
   storage.push_back(std::move(a));
  }
  const auto n=std::size_t(rank);
  if(n<2 || fields.size()!=n*(n+1)/2 || !bindings::is_native_byteorder(dtype) || dtype.kind()!='f' || (dtype.itemsize()!=4 && dtype.itemsize()!=8))
   throw nb::value_error("invalid Sato output plan");
  std::optional<bindings::ValidatedView> prior;
  bool previous_single=true;
  if(!previous.is_none()){
   auto array=bindings::try_prepare_aligned_c_array(previous,true);
   if(!array || !bindings::is_native_byteorder(array.dtype()) || array.dtype().kind()!='f' || (array.itemsize()!=4 && array.itemsize()!=8) || !bindings::shapes_equal(array,shape,rank))
    throw nb::value_error("invalid Sato previous output");
   prior.emplace(array,array.dtype(),"Sato previous output changed during allocation");
   previous_single=prior->itemsize()==4;
  }
  auto output=bindings::empty_c_array(dtype,shape,rank);
  std::vector<const void*> data;data.reserve(storage.size());
  for(const auto& s:storage){
   bindings::revalidate_array(s,field_dtype,shape,rank,true,true,false,true,"Sato field changed during allocation");
   data.push_back(s.data());
  }
  const void* old=nullptr;
  if(prior){
   prior->validate();
   old=prior->data();
  }
  auto* out_ptr=output.mutable_data();const auto out_size=output.size();
  bool valid;
  {nb::gil_scoped_release release;valid=slimcv::sato_accumulate_into(data.data(),old,out_ptr,out_size,n,field_dtype.itemsize()==4,previous_single,dtype.itemsize()==4,value_single,factor);}
  return valid ? nb::object(std::move(output)) : nb::none();
 }, nb::arg("fields"), nb::arg("previous").none(), nb::arg("dtype"), nb::arg("factor"), nb::arg("value_single"));
}
