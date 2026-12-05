#include "slimcv/meijering.hpp"
#include "bind_helpers.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <algorithm>
#include <vector>
namespace nb = nanobind;
namespace bindings=slimcv::bindings;
void bind_meijering(nb::module_& module){
 module.def("meijering_accumulate",[](nb::list fields,nb::object previous,slimcv::bindings::dtype dtype,double alpha)->nb::object{
  std::vector<slimcv::bindings::array> storage;storage.reserve(fields.size());
  Py_ssize_t shape[bindings::numpy_max_rank]{};int rank=0;slimcv::bindings::dtype field_dtype;
  for(auto entry:fields){
   auto a=bindings::try_prepare_aligned_c_array(entry,false);
   if(!a || !bindings::is_native_byteorder(a.dtype()) || a.dtype().kind()!='f' || (a.itemsize()!=4 && a.itemsize()!=8) || a.ndim()<1 || a.ndim()>5)
    throw nb::value_error("native Meijering Hessian fields required");
   if(storage.empty()){
    rank=int(a.ndim());
    std::copy_n(a.shape(),rank,shape);
    field_dtype=a.dtype();
   } else if(!a.dtype().is(field_dtype) || !bindings::shapes_equal(a,shape,rank)){
    throw nb::value_error("homogeneous Meijering fields required");
   }
   storage.push_back(std::move(a));
  }
  const auto n=std::size_t(rank);
  if(!n || fields.size()!=n*(n+1)/2 || dtype.kind()!='f' || dtype.itemsize()!=field_dtype.itemsize() || !bindings::is_native_byteorder(dtype))
   throw nb::value_error("invalid Meijering output plan");
  auto prior=nb::steal<slimcv::bindings::array>(nullptr);
  if(!previous.is_none()){
   prior=bindings::try_prepare_aligned_c_array(previous,false);
   if(!prior || prior.dtype().kind()!='f' || prior.itemsize()!=dtype.itemsize() || !bindings::is_native_byteorder(prior.dtype()) || !bindings::shapes_equal(prior,shape,rank))
    throw nb::value_error("invalid Meijering previous output");
  }
  auto output=bindings::empty_c_array(dtype,shape,rank);
  std::vector<const void*> data;data.reserve(storage.size());
  for(const auto& s:storage){
   bindings::revalidate_array(s,field_dtype,shape,rank,true,true,false,false,"Meijering field changed during allocation");
   data.push_back(s.data());
  }
  const void* old=nullptr;
  if(!previous.is_none()){
   bindings::revalidate_array(prior,prior.dtype(),shape,rank,true,true,false,false,"Meijering previous output changed during allocation");
   old=prior.data();
  }
  auto* out_ptr=output.mutable_data();const auto out_size=output.size();
  bool valid;
  {nb::gil_scoped_release release;valid=slimcv::meijering_accumulate_into(data.data(),old,out_ptr,out_size,n,dtype.itemsize()==4,alpha);}
  return valid ? nb::object(std::move(output)) : nb::none();
 }, nb::arg("fields"), nb::arg("previous").none(), nb::arg("dtype"), nb::arg("alpha"));
}
