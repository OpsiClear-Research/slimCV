#include "slimcv/sato.hpp"
#include "slimcv/gaussian_nd.hpp"
#include "slimcv/symmetric_eigen.hpp"
#include "slimcv/runtime.hpp"
#include "execution.hpp"
#include "sato_detail.hpp"
#include "symmetric_eigen_detail.hpp"
#include <algorithm>
#include <atomic>
#include <cfenv>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>
namespace slimcv::detail {
std::unique_ptr<void,void(*)(void*)> acquire_ridge_scratch(std::size_t,bool);
}
#ifdef SLIMCV_AVX2
namespace slimcv::simd {
std::size_t sato_2d_response(const void* const*,const void*,void*,std::size_t,std::size_t,
 bool,bool,bool,bool,double,double,bool&);
}
#endif
namespace slimcv { namespace {
struct WorkerEnv {
 std::fenv_t saved;
 int& flags;
 bool held;

 WorkerEnv(bool non_primary,const std::fenv_t& mode,int& out)
     : flags(out), held(non_primary && std::feholdexcept(&saved)==0){
  if(held)std::fesetenv(&mode);
 }
 ~WorkerEnv(){
  flags=std::fetestexcept(FE_ALL_EXCEPT);
  if(held)std::fesetenv(&saved);
 }
};

bool finish_response(bool valid,const std::fenv_t& saved,const std::vector<int>& worker_flags){
 if(!valid){
  std::fesetenv(&saved);
  return false;
 }
 int merged=0;
 for(int flags:worker_flags)merged|=flags;
 std::feclearexcept(FE_ALL_EXCEPT);
 if(merged)std::feraiseexcept(merged);
 std::feupdateenv(&saved);
 return true;
}

template<class T> void negate(T* data,std::size_t count){
 detail::partition(count,detail::active_workers(count),[&](auto begin,auto end,auto){
#ifdef SLIMCV_AVX2
  if(has_avx2())begin+=simd::sato_negate(data+begin,end-begin,sizeof(T)==4);
#endif
  for(;begin<end;++begin)data[begin]=-data[begin];
 });
}
template<class T,std::size_t n> bool response(const void* const* fields,const void* previous,void* output,std::size_t count,
 bool previous_single,bool output_single,bool value_single,double factor){
 if constexpr (n == 2) {
  const auto blocks = (count + 7) / 8;
  const auto workers = detail::active_workers(count * 8);
  const double limit = detail::eigen_limit<T>(2, true);
  std::vector<int> worker_flags(static_cast<std::size_t>(workers), 0);
  std::fenv_t saved, held_mode;
  const bool held = std::feholdexcept(&saved) == 0;
  if (held) std::fegetenv(&held_mode);
  std::atomic<bool> valid{true};
  const auto* f0 = static_cast<const T*>(fields[0]);
  const auto* f1 = static_cast<const T*>(fields[1]);
  const auto* f2 = static_cast<const T*>(fields[2]);
  detail::partition(blocks, workers, [&](auto first, auto last, auto id) {
   WorkerEnv worker_env(held && id != 0, held_mode, worker_flags[id]);
   if (first == last) return;
   auto begin = first * 8;
   const auto end = std::min(count, last * 8);
   bool supported = true;
#ifdef SLIMCV_AVX2
   if (has_avx2())
    begin += simd::sato_2d_response(fields, previous, output, begin, end, sizeof(T) == 4,
                                    previous_single, output_single, value_single, factor, limit, supported);
#endif
   if (!supported) {
    valid.store(false, std::memory_order_relaxed);
    return;
   }
   for (; begin < end; ++begin) {
    const T a = f0[begin], b = f1[begin], c = f2[begin];
    if (!std::isfinite(a) || !std::isfinite(b) || !std::isfinite(c) ||
        std::abs(double(a)) > limit || std::abs(double(b)) > limit || std::abs(double(c)) > limit) {
     valid.store(false, std::memory_order_relaxed);
     return;
    }
    const T mean = T(T(a + c) / T(2)), half = T(T(a - c) / T(2));
    const T upper = T(mean + std::sqrt(T(T(b * b) + T(half * half))));
    const T value = std::max(T(0), upper);
    const double scaled = value_single ? double(float(value) * float(factor)) : double(value) * factor;
    const double prior = previous ? (previous_single ? double(static_cast<const float*>(previous)[begin])
                                                     : static_cast<const double*>(previous)[begin]) : 0.;
    const double result = scaled >= prior ? scaled : prior;
    if (!std::isfinite(scaled) || !std::isfinite(prior) ||
        (output_single && std::abs(result) > std::numeric_limits<float>::max())) {
     valid.store(false, std::memory_order_relaxed);
     return;
    }
    if (output_single) static_cast<float*>(output)[begin] = float(result);
    else static_cast<double*>(output)[begin] = result;
   }
  });
  const bool ok = valid.load(std::memory_order_relaxed);
  return held ? finish_response(ok, saved, worker_flags) : ok;
 } else {
  auto workspace=detail::acquire_ridge_scratch(n*count,sizeof(T)==4);
  auto* eigen=static_cast<T*>(workspace.get());
  if(!symmetric_eigenvalues_into(fields,eigen,count,n,sizeof(T)==4))return false;
  std::atomic<bool> valid{true};
  const auto workers=detail::active_workers(count*8);
  std::vector<int> worker_flags(static_cast<std::size_t>(workers),0);
  std::fenv_t saved,held_mode;
  const bool held=std::feholdexcept(&saved)==0;
  if(held)std::fegetenv(&held_mode);
  detail::partition((count+7)/8,workers,[&](auto first,auto last,auto id){
   WorkerEnv worker_env(held && id!=0,held_mode,worker_flags[id]);
   if(first==last)return;
   auto begin=first*8;const auto end=std::min(count,last*8);bool supported=true;
#ifdef SLIMCV_AVX2
   if(has_avx2())begin+=simd::sato_response(eigen+begin,n==3 ? eigen+count+begin : nullptr,
      previous ? (previous_single ? static_cast<const void*>(static_cast<const float*>(previous)+begin) : static_cast<const void*>(static_cast<const double*>(previous)+begin)) : nullptr,
      output_single ? static_cast<void*>(static_cast<float*>(output)+begin) : static_cast<void*>(static_cast<double*>(output)+begin),
      end-begin,sizeof(T)==4,previous_single,output_single,value_single,factor,supported);
#endif
   if(!supported){valid.store(false,std::memory_order_relaxed);return;}
   for(;begin<end;++begin){
    T value=std::max(T(0),eigen[begin]);
    if constexpr(n==3)value=std::sqrt(T(value*std::max(T(0),eigen[count+begin])));
    const double scaled=value_single ? double(float(value)*float(factor)) : double(value)*factor;
    const double prior=previous ? (previous_single ? double(static_cast<const float*>(previous)[begin]) : static_cast<const double*>(previous)[begin]) : 0.;
    const double result=scaled>=prior ? scaled : prior;
    if(!std::isfinite(scaled) || !std::isfinite(prior) || (output_single && std::abs(result)>std::numeric_limits<float>::max())){valid.store(false,std::memory_order_relaxed);return;}
    if(output_single)static_cast<float*>(output)[begin]=float(result);else static_cast<double*>(output)[begin]=result;
   }
  });
  const bool supported=valid.load(std::memory_order_relaxed);
  return held ? finish_response(supported,saved,worker_flags) : supported;
 }
}
}}
namespace slimcv {
void ridge_prepare_into(const void* source,PixelType type,void* output,std::size_t count,bool single,bool negative){
 gaussian_nd_into(source,output,type,single ? PixelType::float32 : PixelType::float64,{count},{},true);
 if(negative){if(single)negate(static_cast<float*>(output),count);else negate(static_cast<double*>(output),count);}
}
bool sato_accumulate_into(const void* const* fields,const void* previous,void* output,std::size_t count,std::size_t n,
 bool single,bool previous_single,bool output_single,bool value_single,double factor){
 if(n<2 || n>3 || (!single && value_single) || (output_single && !value_single) || (previous && !previous_single && output_single))throw std::invalid_argument("invalid Sato dimensions or precision");
 if(count>std::size_t(std::numeric_limits<std::ptrdiff_t>::max())/(n*sizeof(double)))throw std::overflow_error("Sato dimensions overflow");
 if(!count)return true;
 if(!fields || !output)throw std::invalid_argument("nonnull Sato fields/output required");
 for(std::size_t f=0;f<n*(n+1)/2;++f)if(!fields[f])throw std::invalid_argument("nonnull Sato component required");
 if(!std::isfinite(factor))return false;
 if(n==2)return single ? response<float,2>(fields,previous,output,count,previous_single,output_single,value_single,factor)
                       : response<double,2>(fields,previous,output,count,previous_single,output_single,value_single,factor);
 return single ? response<float,3>(fields,previous,output,count,previous_single,output_single,value_single,factor)
               : response<double,3>(fields,previous,output,count,previous_single,output_single,value_single,factor);
}
}
