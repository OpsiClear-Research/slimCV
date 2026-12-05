#include "slimcv/shape_index.hpp"
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"
#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <vector>
namespace nb = nanobind;
void bind_shape_index(nb::module_& module){
 module.def("shape_index",[](nb::list fields)->nb::object{
  if(fields.size()!=3)throw nb::value_error("three Hessian fields required");
  std::vector<slimcv::bindings::array> storage;storage.reserve(3);std::vector<const void*> data;
  slimcv::bindings::dtype dtype = nb::steal<slimcv::bindings::dtype>(nullptr);
  Py_ssize_t shape[2]{};
  for(auto field:fields){auto array=slimcv::bindings::array::ensure(field);
   if (array) {
    slimcv::bindings::check_array_storage(array);
    array=slimcv::bindings::array::ensure(array,slimcv::bindings::array::c_style);
   }

   if(!array || array.ndim()!=2 || array.dtype().kind()!='f' || !slimcv::bindings::is_native_byteorder(array.dtype()) || (array.itemsize()!=4 && array.itemsize()!=8))throw nb::value_error("invalid shape index Hessian fields");
   if(storage.empty()){dtype=array.dtype();shape[0]=array.shape(0);shape[1]=array.shape(1);}
   else if(!array.dtype().is(dtype) || array.shape(0)!=shape[0] || array.shape(1)!=shape[1])throw nb::value_error("homogeneous shape index Hessian fields required");
   if(!slimcv::bindings::is_aligned(array))array=slimcv::bindings::copy_array(array);
   storage.push_back(std::move(array));
  }
  auto output=slimcv::bindings::empty_c_array(dtype,shape,2);
  for(const auto& item:storage){
   slimcv::bindings::revalidate_array(item,dtype,shape,2,true,true,false,false,"shape_index field changed during allocation");
   data.push_back(item.data());
  }
  auto* out_ptr=output.mutable_data();
  const auto out_size=std::size_t(output.size());
  const bool single=dtype.itemsize()==4;
  bool valid;
  {nb::gil_scoped_release release;valid=slimcv::shape_index_from_hessian_into(data.data(),out_ptr,out_size,single);}
  return valid ? nb::object(output) : nb::none();
 });
}
