#include "slimcv/hessian_det.hpp"
#include "bind_helpers.hpp"
#include "bind_numeric.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <algorithm>
#include <vector>
namespace nb = nanobind;
namespace bindings=slimcv::bindings;
void bind_hessian_det(nb::module_& module){
 module.def("hessian_det_approx",[](slimcv::bindings::array image,std::int64_t size)->nb::object{
  if(image.ndim()!=2 || !bindings::is_native_byteorder(image.dtype()))throw nb::value_error("native 2D approximate Hessian input required");
  bindings::check_array_storage_with_buffers(image);
  const auto type=bindings::real_pixel_type(image.dtype());
  auto input=bindings::prepare_aligned_c_array(image,true,"native 2D approximate Hessian input required");
  const auto input_dtype=input.dtype();
  const Py_ssize_t out_shape[]{input.shape(0),input.shape(1)};
  auto result=bindings::empty_c_array<double>(out_shape);
  bindings::revalidate_array(input,input_dtype,out_shape,2,true,true,false,true,"Hessian input changed during allocation");
  const auto* in_ptr=input.data();auto* out_ptr=result.mutable_data();
  bool valid;
  {nb::gil_scoped_release release;valid=slimcv::hessian_det_approx_into(in_ptr,type,out_ptr,out_shape[0],out_shape[1],size);}
  return valid ? nb::object(std::move(result)) : nb::none();
 });
 module.def("hessian_det_fields",[](nb::list fields)->nb::object{
  if(fields.size()==0)throw nb::value_error("Hessian fields required");
  std::vector<slimcv::bindings::array> arrays;arrays.reserve(fields.size());
  slimcv::bindings::dtype dtype;Py_ssize_t shape[bindings::numpy_max_rank]{};int rank=0;
  for(auto entry:fields){
   auto a=bindings::try_prepare_aligned_c_array(entry,true);
   if(!a || a.ndim()<2 || a.ndim()>5 || a.dtype().kind()!='f' || (a.itemsize()!=4 && a.itemsize()!=8) || !bindings::is_native_byteorder(a.dtype()))
    throw nb::value_error("invalid Hessian fields");
   if(arrays.empty()){
    dtype=a.dtype();rank=int(a.ndim());
    std::copy_n(a.shape(),rank,shape);
   } else if(!a.dtype().is(dtype) || !bindings::shapes_equal(a,shape,rank)){
    throw nb::value_error("homogeneous Hessian fields required");
   }
   arrays.push_back(std::move(a));
  }
  const auto n=std::size_t(rank);
  if(fields.size()!=n*(n+1)/2)throw nb::value_error("Hessian field count mismatch");
  auto result=bindings::empty_c_array(dtype,shape,rank);
  std::vector<const void*> data;data.reserve(arrays.size());
  for(const auto& a:arrays){
   bindings::revalidate_array(a,dtype,shape,rank,true,true,false,true,"Hessian field changed during allocation");
   data.push_back(a.data());
  }
  auto* out_ptr=result.mutable_data();const auto out_size=result.size();
  bool valid;
  {nb::gil_scoped_release release;valid=slimcv::hessian_det_from_fields_into(data.data(),out_ptr,out_size,n,dtype.itemsize()==4);}
  return valid ? nb::object(std::move(result)) : nb::none();
 });
}
