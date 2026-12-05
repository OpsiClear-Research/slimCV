#include "bind_numpy.hpp"
#include "slimcv/frangi.hpp"
#include "frangi_exp.hpp"
#include "frangi_detail.hpp"
#include "execution.hpp"
#include <numpy/ufuncobject.h>
#include "bind_helpers.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <algorithm>
#include <atomic>
#include <memory>
#include <vector>
namespace nb = nanobind;
namespace bindings=slimcv::bindings;
namespace {
void find_numpy_loop(const nb::object& owner,int type,const char* error,
                     PyUFuncGenericFunction& function,void*& data){
 const auto* u=reinterpret_cast<PyUFuncObject*>(owner.ptr());
 if(u->nargs==2)for(int i=0;i<u->ntypes;++i)if(u->types[2*i]==type && u->types[2*i+1]==type){
  function=u->functions[i];data=u->data ? u->data[i] : nullptr;break;
 }
 if(!function)throw std::runtime_error(error);
}

struct NumpyFrangiFloatExp {
 nb::object owner;
 PyUFuncGenericFunction function=nullptr;void* data=nullptr;
 slimcv::FrangiFloatExpProvider provider;
 bool required=false;
 NumpyFrangiFloatExp():owner(nb::module_::import_("numpy").attr("exp")){
  if(!PyObject_TypeCheck(owner.ptr(),&PyUFunc_Type))throw std::runtime_error("native float exponential loop unavailable");
  find_numpy_loop(owner,NPY_FLOAT,"native float exponential loop unavailable",function,data);
  provider={&evaluate,this};
  // Probe the active loop rather than guessing from CPU feature names or
  // environment overrides. Near-one rounding controls ridge-Hessian's finish.
  std::vector<float> inputs(1028),outputs(1028);
  for(std::size_t i=0;i<1025;++i)inputs[i]=-2e-6f+2e-6f*(float(i)/1024.f);
  inputs[1025]=-3e-8f;inputs[1026]=-2.98e-8f;inputs[1027]=-2.97e-8f;
  evaluate(inputs.data(),outputs.data(),inputs.size(),this);
  for(std::size_t i=0;i<inputs.size();++i)if(outputs[i]!=slimcv::detail::frangi_exp(inputs[i])){required=true;break;}
 }
 static void evaluate(const float* input,float* output,std::size_t count,void* context){
  const auto& self=*static_cast<const NumpyFrangiFloatExp*>(context);
  char* args[]={reinterpret_cast<char*>(const_cast<float*>(input)),reinterpret_cast<char*>(output)};
  const npy_intp dimensions[]={npy_intp(count)},steps[]={sizeof(float),sizeof(float)};
  self.function(args,dimensions,steps,self.data);
 }
};
struct NumpyFrangiExp {
 nb::object owner;
 PyUFuncGenericFunction function=nullptr;void* data=nullptr;
 slimcv::FrangiExpProvider provider;
 NumpyFrangiExp():owner(nb::module_::import_("numpy").attr("exp")){
  if(!PyObject_TypeCheck(owner.ptr(),&PyUFunc_Type))throw std::runtime_error("native exponential loop unavailable");
  find_numpy_loop(owner,NPY_DOUBLE,"native double exponential loop unavailable",function,data);
  provider={&evaluate,this};
 }
 static void evaluate(const double* input,double* output,std::size_t count,void* context){
  const auto& self=*static_cast<const NumpyFrangiExp*>(context);
  char* args[]={reinterpret_cast<char*>(const_cast<double*>(input)),reinterpret_cast<char*>(output)};
  const npy_intp dimensions[]={npy_intp(count)},steps[]={sizeof(double),sizeof(double)};
  self.function(args,dimensions,steps,self.data);
 }
};
struct NumpyFrangiEigen {
 nb::object owner;
 PyUFuncGenericFunction function=nullptr;void* data=nullptr;
 slimcv::FrangiEigenProvider provider;
 NumpyFrangiEigen():owner(nb::module_::import_("numpy.linalg._umath_linalg").attr("eigvalsh_lo")){
  if(!PyObject_TypeCheck(owner.ptr(),&PyUFunc_Type) || nb::cast<std::string>(owner.attr("signature"))!="(m,m)->(m)")throw std::runtime_error("native symmetric LAPACK loop unavailable");
  find_numpy_loop(owner,NPY_DOUBLE,"native double symmetric LAPACK loop unavailable",function,data);
  provider={&evaluate,this};
 }
 static bool evaluate(const void* const* fields,void* output,std::size_t count,std::size_t n,bool single,void* context){
  const auto& self=*static_cast<const NumpyFrangiEigen*>(context);std::atomic<bool> valid{true};
  slimcv::detail::partition(count,slimcv::detail::active_workers(count*n*n*n),[&](auto begin,auto end,auto){
   const auto capacity=std::min(std::size_t(1024),end-begin);std::vector<double> matrices(capacity*n*n),values(capacity*n);
   for(auto position=begin;position<end;){const auto length=std::min(capacity,end-position);
    for(std::size_t i=0;i<length;++i){std::size_t f=0;for(std::size_t r=0;r<n;++r)for(std::size_t c=r;c<n;++c){
     const double v=single ? double(static_cast<const float*>(fields[f])[position+i]) : static_cast<const double*>(fields[f])[position+i];++f;
     if(!std::isfinite(v)){valid.store(false,std::memory_order_relaxed);return;}
     matrices[i*n*n+r*n+c]=matrices[i*n*n+c*n+r]=v;
    }}
    char* args[]={reinterpret_cast<char*>(matrices.data()),reinterpret_cast<char*>(values.data())};
    const npy_intp dimensions[]={npy_intp(length),npy_intp(n)};
    const npy_intp steps[]={npy_intp(n*n*sizeof(double)),npy_intp(n*sizeof(double)),npy_intp(n*sizeof(double)),npy_intp(sizeof(double)),npy_intp(sizeof(double))};
    self.function(args,dimensions,steps,self.data);
    for(std::size_t i=0;i<length;++i)for(std::size_t d=0;d<n;++d){const auto v=values[i*n+n-1-d];if(!std::isfinite(v)){valid.store(false,std::memory_order_relaxed);return;}
     if(single)static_cast<float*>(output)[d*count+position+i]=float(v);else static_cast<double*>(output)[d*count+position+i]=v;}
    position+=length;
   }
  });return valid.load(std::memory_order_relaxed);
 }
};

void portable_exp(const float* input,float* output,std::size_t size,void*){
 for(std::size_t i=0;i<size;++i)output[i]=slimcv::detail::frangi_exp(input[i]);
}

void cpp_exp(const float* input,float* output,std::size_t size,void*){
 slimcv::detail::frangi_exp_values_into(input,output,size);
}

template<class T>
slimcv::bindings::array_t<T> run_exp_values(const slimcv::bindings::array& raw,
                             void (*evaluate)(const T*,T*,std::size_t,void*),
                             void* context=nullptr) {
 auto values=bindings::prepare_aligned_typed_c_array<T>(raw);
 const bindings::ValidatedView view(values,slimcv::bindings::dtype::of<T>(),"Frangi input changed during allocation");
 auto output=bindings::empty_c_array<T>(view.shape_data(),int(view.ndim()));
 view.validate();
 const auto* input=static_cast<const T*>(view.data());
 auto* result=output.mutable_data();
 const auto size=std::size_t(view.size());
 {nb::gil_scoped_release release;evaluate(input,result,size,context);}
 return output;
}
}
void bind_frangi(nb::module_& module){
 auto eigen=std::make_shared<NumpyFrangiEigen>();
 auto exponential=std::make_shared<NumpyFrangiExp>();
 auto float_exponential=std::make_shared<NumpyFrangiFloatExp>();
 module.def("frangi_float_exp_uses_numpy",[float_exponential](){return float_exponential->required;});
 module.def("frangi_has_fma",&slimcv::detail::frangi_fma_available);
 module.def("frangi_exp_values_portable",[](slimcv::bindings::array raw){
  return run_exp_values(raw,&portable_exp);
 });
 module.def("frangi_exp_values_double",[exponential](slimcv::bindings::array raw){
  return run_exp_values(raw,exponential->provider.evaluate,exponential->provider.context);
 });
 module.def("frangi_exp_values_cpp",[](slimcv::bindings::array raw){
  return run_exp_values(raw,&cpp_exp);
 });
 module.def("frangi_exp_values",[float_exponential](slimcv::bindings::array raw){
  if(float_exponential->required)
   return run_exp_values(raw,float_exponential->provider.evaluate,float_exponential->provider.context);
  return run_exp_values(raw,&cpp_exp);
 });
 module.def("frangi_accumulate",[eigen,exponential,float_exponential](nb::list fields,nb::object previous,slimcv::bindings::dtype dtype,double alpha_den,double beta_den,nb::object gamma_den,bool alpha_single,bool beta_single,bool gamma_single,bool gamma_compute_single)->nb::object{
  std::vector<slimcv::bindings::array> storage;storage.reserve(fields.size());
  Py_ssize_t shape[bindings::numpy_max_rank]{};int rank=0;slimcv::bindings::dtype field_dtype;
  for(auto entry:fields){
   auto a=bindings::try_prepare_aligned_c_array(entry,true);
   if(!a || !bindings::is_native_byteorder(a.dtype()) || a.dtype().kind()!='f' || (a.itemsize()!=4 && a.itemsize()!=8) || a.ndim()<2 || a.ndim()>3)
    throw nb::value_error("native Frangi Hessian fields required");
   if(storage.empty()){
    rank=int(a.ndim());
    std::copy_n(a.shape(),rank,shape);
    field_dtype=a.dtype();
   } else if(!a.dtype().is(field_dtype) || !bindings::shapes_equal(a,shape,rank)){
    throw nb::value_error("homogeneous Frangi fields required");
   }
   storage.push_back(std::move(a));
  }
  const auto n=std::size_t(rank);
  if(n<2 || fields.size()!=n*(n+1)/2 || dtype.kind()!='f' || dtype.itemsize()!=field_dtype.itemsize() || !bindings::is_native_byteorder(dtype))
   throw nb::value_error("invalid Frangi output plan");
  std::optional<bindings::ValidatedView> prior;
  if(!previous.is_none()){
   auto array=bindings::try_prepare_aligned_c_array(previous,true);
   if(!array || array.dtype().kind()!='f' || array.itemsize()!=dtype.itemsize() || !bindings::is_native_byteorder(array.dtype()) || !bindings::shapes_equal(array,shape,rank))
    throw nb::value_error("invalid Frangi previous output");
   prior.emplace(array,array.dtype(),"Frangi previous output changed during allocation");
  }
  slimcv::FrangiParameters p;p.alpha_den=alpha_den;p.beta_den=beta_den;p.alpha_single=alpha_single;p.beta_single=beta_single;p.gamma_single=gamma_single;p.gamma_compute_single=gamma_compute_single;p.automatic_gamma=gamma_den.is_none();if(!p.automatic_gamma)p.gamma_den=nb::cast<double>(gamma_den);
  if(n==3)p.eigen_provider=&eigen->provider;
  if(dtype.itemsize()==8)p.exp_provider=&exponential->provider;
  else if(float_exponential->required)p.float_exp_provider=&float_exponential->provider;
  auto output=bindings::empty_c_array(dtype,shape,rank);
  std::vector<const void*> data;data.reserve(storage.size());
  for(const auto& s:storage){
   bindings::revalidate_array(s,field_dtype,shape,rank,true,true,false,true,"Frangi field changed during allocation");
   data.push_back(s.data());
  }
  const void* old=nullptr;
  if(prior){
   prior->validate();
   old=prior->data();
  }
  auto* out_ptr=output.mutable_data();const auto out_size=output.size();
  bool valid;
  {nb::gil_scoped_release release;valid=slimcv::frangi_accumulate_into(data.data(),old,out_ptr,out_size,n,dtype.itemsize()==4,p);}
  return valid ? nb::object(nb::make_tuple(std::move(output),p.gamma_den)) : nb::none();
 });
 module.def("ridge_hessian_finish",[](slimcv::bindings::array output){
  bindings::check_array_storage_with_buffers(output);
  if(output.dtype().kind()!='f' || (output.itemsize()!=4 && output.itemsize()!=8) || !bindings::is_native_byteorder(output.dtype()) || !output.writeable() || !bindings::is_aligned(output))
   throw nb::value_error("writable native ridge Hessian response required");
  std::vector<std::pair<Py_ssize_t,Py_ssize_t>> axes;
  for(Py_ssize_t axis=0;axis<output.ndim();++axis)if(output.shape(axis)>1)axes.emplace_back(output.strides(axis),output.shape(axis));
  std::sort(axes.begin(),axes.end());Py_ssize_t stride=output.itemsize();
  for(const auto& axis:axes){if(axis.first!=stride)throw nb::value_error("dense ridge Hessian response required");stride*=axis.second;}
  const bool single=output.itemsize()==4;
  auto* out_ptr=output.mutable_data();const auto out_size=output.size();
  {nb::gil_scoped_release release;slimcv::ridge_hessian_finish_into(out_ptr,out_size,single);}
  return output;
 });
}
