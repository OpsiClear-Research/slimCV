#include "slimcv/meijering.hpp"
#include "slimcv/symmetric_eigen.hpp"
#include "slimcv/runtime.hpp"
#include "execution.hpp"
#include "meijering_detail.hpp"
#include "structure_tensor_detail.hpp"
#include "symmetric_eigen_detail.hpp"
#include <algorithm>
#include <atomic>
#include <cfenv>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>
namespace slimcv::detail {
std::unique_ptr<void,void(*)(void*)> acquire_ridge_scratch(std::size_t,bool);
}
namespace slimcv { namespace {
struct WorkerEnv {
 std::fenv_t saved;
 int* flags;
 bool held;

 WorkerEnv(bool non_primary,const std::fenv_t* mode,int* out)
     : flags(out), held(out && non_primary && std::feholdexcept(&saved)==0){
  if(held)std::fesetenv(mode);
 }
 ~WorkerEnv(){
  if(flags)*flags|=std::fetestexcept(FE_ALL_EXCEPT);
  if(held)std::fesetenv(&saved);
 }
};

template<class T,class Dimension> bool project_ordered(const T* eigen,std::size_t count,Dimension n,T coefficient,T& selected){
 T largest=-1;
 for(std::size_t r=0;r<n;++r){T projected=0;
  for(std::size_t c=0;c<n;++c)projected=T(projected+T((r==c ? T(1) : coefficient)*eigen[c*count]));
  if(!std::isfinite(projected))return false;
  const auto magnitude=std::abs(projected);if(magnitude>largest){selected=projected;largest=magnitude;}
 }
 return true;
}
template<class T> bool project(const T* eigen,std::size_t count,std::size_t n,T coefficient,
                              T max_peak,T relative_error,T& selected){
 T peak=0;
 for(std::size_t c=0;c<n;++c)peak=std::max(peak,std::abs(eigen[c*count]));
 if(peak<T(16)*std::numeric_limits<T>::min() || peak>max_peak)
  return project_ordered(eigen,count,n,coefficient,selected);

 T total=0;
 for(std::size_t c=0;c<n;++c)total+=eigen[c*count];
 const T diagonal=T(1)-coefficient,shift=coefficient*total;
 T largest=-1,positive=0,negative=0;
 for(std::size_t r=0;r<n;++r){
  const T projected=diagonal*eigen[r*count]+shift;
  if(!std::isfinite(projected))return false;
  const T magnitude=std::abs(projected);
  if(magnitude>largest){selected=projected;largest=magnitude;}
  positive=std::max(positive,projected);
  negative=std::max(negative,-projected);
 }
 // A rounding-level change in an opposite-sign tie can change which
 // response survives clipping. Keep the ordered projection in that case.
 const T error=relative_error*peak;
 if(largest<=error || (positive>0 && negative>0 && std::abs(positive-negative)<=error))
  return project_ordered(eigen,count,n,coefficient,selected);
 return true;
}
template<class T> void normalize(T* output,const T* old,std::size_t count,std::size_t blocks,int workers,double maximum,
                                const std::fenv_t* held_mode=nullptr,int* worker_flags=nullptr){
 const T divisor=T(maximum);
 detail::partition(blocks,workers,[&](auto first,auto last,auto id){
  WorkerEnv worker_env(id!=0,held_mode,worker_flags ? worker_flags+id : nullptr);
  auto begin=first*4;const auto end=std::min(count,last*4);
#ifdef SLIMCV_AVX2
  if(has_avx2())begin+=simd::meijering_normalize(output+begin,old ? old+begin : nullptr,end-begin,sizeof(T)==4,divisor);
#endif
  for(;begin<end;++begin){const T normalized=divisor>T(0) ? T(output[begin]/divisor) : output[begin];const T prior=old ? old[begin] : T(0);output[begin]=normalized>=prior ? normalized : prior;}
 });
}
template<class T> bool run(const void* const* fields,const void* previous,void* destination,std::size_t count,std::size_t n,double alpha){
 auto* output=static_cast<T*>(destination);const auto* old=static_cast<const T*>(previous);
 if(old){std::size_t checked=0;bool valid=true;
#ifdef SLIMCV_AVX2
  if(has_avx2())checked=simd::structure_validate(old,count,sizeof(T)==4,double(std::numeric_limits<T>::max()),valid);
#endif
  if(!valid)return false;
  for(;checked<count;++checked)if(!std::isfinite(old[checked]))return false;
 }
 if(n==2){
  const auto blocks=(count+7)/8;
  const auto norm_blocks=(count+3)/4;
  const auto requested_workers=detail::active_workers(count*4);
  const auto workers=static_cast<int>(std::min(blocks,static_cast<std::size_t>(requested_workers)));
  const auto norm_workers=static_cast<int>(std::min(norm_blocks,static_cast<std::size_t>(requested_workers)));
  std::vector<int> worker_flags(static_cast<std::size_t>(norm_workers),0);
  std::fenv_t saved;
  if(std::feholdexcept(&saved)==0){
   std::fenv_t held_mode;
   std::fegetenv(&held_mode);
   const T coefficient=T(alpha);
   if(!std::isfinite(coefficient)){
    std::fesetenv(&saved);
    return false;
   }
   int merged=std::fetestexcept(FE_ALL_EXCEPT);
   std::feclearexcept(FE_ALL_EXCEPT);
   std::atomic<bool> valid{true};
   std::atomic<double> maximum{0.};
   detail::partition(blocks,workers,[&](auto first,auto last,auto id){
    WorkerEnv worker_env(id!=0,&held_mode,&worker_flags[id]);
    alignas(32) T eigen[2 * detail::eigen2_block_size];
    double local_max=0.;
    const auto end=std::min(count,last*8);
    for(std::size_t offset=first*8;offset<end;offset+=detail::eigen2_block_size){
     if(!valid.load(std::memory_order_relaxed))return;
     const auto chunk=std::min(detail::eigen2_block_size,end-offset);
     if(!detail::symmetric_eigen2_block(fields,offset,chunk,eigen,sizeof(T)==4)){
      valid.store(false,std::memory_order_relaxed);
      return;
     }
     std::size_t done=0;
     bool supported=true;
#ifdef SLIMCV_AVX2
     if(has_avx2())done=simd::meijering_response(eigen,output+offset,chunk,2,0,chunk,sizeof(T)==4,alpha,local_max,supported);
#endif
     if(!supported){
      valid.store(false,std::memory_order_relaxed);
      return;
     }
     for(std::size_t j=done;j<chunk;++j){
      T selected=0;
      if(!project_ordered(eigen+j,chunk,std::integral_constant<std::size_t,2>{},coefficient,selected)){
       valid.store(false,std::memory_order_relaxed);
       return;
      }
      output[offset+j]=std::max(selected,T(0));
      local_max=std::max(local_max,double(output[offset+j]));
     }
    }
    auto current=maximum.load(std::memory_order_relaxed);
    while(current<local_max && !maximum.compare_exchange_weak(current,local_max,std::memory_order_relaxed)){}
   });
   if(!valid.load(std::memory_order_relaxed)){
    std::fesetenv(&saved);
    return false;
   }
   std::feclearexcept(FE_ALL_EXCEPT);
   normalize(output,old,count,norm_blocks,norm_workers,maximum.load(std::memory_order_relaxed),&held_mode,worker_flags.data());
   for(int flags:worker_flags)merged|=flags;
   std::feclearexcept(FE_ALL_EXCEPT);
   if(merged)std::feraiseexcept(merged);
   std::feupdateenv(&saved);
   return true;
  }
 }
 auto workspace=detail::acquire_ridge_scratch(n*count,sizeof(T)==4);
 auto* eigen=static_cast<T*>(workspace.get());
 if(!symmetric_eigenvalues_into(fields,eigen,count,n,sizeof(T)==4))return false;
 const T coefficient=T(alpha);if(!std::isfinite(coefficient))return false;
 const T scale=std::max(T(1),std::abs(coefficient));
 const T max_peak=n>2 ? std::numeric_limits<T>::max()/(T(16)*T(n))/scale : T(0);
 const T relative_error=n>2 ? (T(16)*T(n)*std::numeric_limits<T>::epsilon())*scale : T(0);
 const auto blocks=(count+3)/4;const auto workers=std::min(detail::active_workers(count*n*n),int(std::min(blocks,std::size_t(std::numeric_limits<int>::max()))));
 std::atomic<bool> valid{true};std::atomic<double> maximum{0.};
 detail::partition(blocks,workers,[&](auto first,auto last,auto){
  auto begin=first*4;const auto end=std::min(count,last*4);double local_max=0.;bool supported=true;
#ifdef SLIMCV_AVX2
  if(n<=2 && has_avx2())begin+=simd::meijering_response(eigen,output,count,n,begin,end,sizeof(T)==4,alpha,local_max,supported);
#endif
  if(!supported){valid.store(false,std::memory_order_relaxed);return;}
  const auto tail=[&](auto projection){
   for(;begin<end;++begin){T selected=0;
    if(!projection(eigen+begin,selected))return false;
    output[begin]=std::max(selected,T(0));local_max=std::max(local_max,double(output[begin]));
   }
   return true;
  };
  const bool tail_valid=n<=2 ? tail([&](const T* point,T& selected){
   return project_ordered(point,count,n,coefficient,selected);
  }) : tail([&](const T* point,T& selected){
   return project(point,count,n,coefficient,max_peak,relative_error,selected);
  });
  if(!tail_valid){valid.store(false,std::memory_order_relaxed);return;}
  auto current=maximum.load(std::memory_order_relaxed);
  while(current<local_max && !maximum.compare_exchange_weak(current,local_max,std::memory_order_relaxed)){}
 });
 if(!valid.load(std::memory_order_relaxed))return false;
 normalize(output,old,count,blocks,workers,maximum.load(std::memory_order_relaxed));
 return true;
}
}}
namespace slimcv {
bool meijering_accumulate_into(const void* const* fields,const void* previous,void* output,std::size_t count,std::size_t n,bool single,double alpha){
 if(n<1 || n>5)throw std::invalid_argument("Meijering dimension must be 1..5");
 if(count>std::size_t(std::numeric_limits<std::ptrdiff_t>::max())/(n*n*sizeof(double)))throw std::overflow_error("Meijering dimensions overflow");
 if(!count)return true;
 if(!fields || !output)throw std::invalid_argument("nonnull Meijering fields/output required");
 for(std::size_t f=0;f<n*(n+1)/2;++f)if(!fields[f])throw std::invalid_argument("nonnull Meijering component required");
 if(!std::isfinite(alpha))return false;
 return single ? run<float>(fields,previous,output,count,n,alpha) : run<double>(fields,previous,output,count,n,alpha);
}
}
