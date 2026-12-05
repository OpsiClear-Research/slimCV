#include "slimcv/shape_index.hpp"
#include "slimcv/runtime.hpp"
#include "slimcv/symmetric_eigen.hpp"
#include "shape_index_detail.hpp"
#include "symmetric_eigen_detail.hpp"
#include "execution.hpp"
#include <algorithm>
#include <atomic>
#include <cfenv>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>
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

template<class T> bool run(const void* const* fields,void* destination,std::size_t count){
 constexpr bool single=sizeof(T)==4;
 auto* output=static_cast<T*>(destination);
 const T factor=T(2/0x1.921fb54442d18p+1);
 const auto blocks=(count+7)/8;
 const auto workers=detail::active_workers(count*4);
 std::atomic<bool> valid{true};
 const auto response=[&](const T* upper,const T* lower,T* out,std::size_t length){
  std::size_t done=0;
  bool supported=true;
#ifdef SLIMCV_AVX2
  if(has_avx2())done=simd::shape_index_response(upper,lower,out,length,single,supported);
#endif
  if(!supported)return false;
  for(std::size_t j=done;j<length;++j){
   const T numerator=T(lower[j]+upper[j]), denominator=T(lower[j]-upper[j]);
   const T ratio=T(numerator/denominator);
   if(std::isinf(ratio) && denominator!=T(0))return false;
   out[j]=T(factor*T(std::atan(ratio)));
  }
  return true;
 };

 // A failed later eigensolve must discard exceptions from earlier responses.
 std::vector<int> worker_flags(static_cast<std::size_t>(workers),0);
 std::fenv_t saved;
 const bool held=std::feholdexcept(&saved)==0;
 if(held){
  std::fenv_t held_mode;
  std::fegetenv(&held_mode);
  detail::partition(blocks,workers,[&](auto block_begin,auto block_end,auto id){
   WorkerEnv worker_env(id!=0,held_mode,worker_flags[id]);
   alignas(32) T eigen[2 * detail::eigen2_block_size];
   const auto end=std::min(count,block_end*8);
   for(std::size_t offset=block_begin*8;offset<end;offset+=detail::eigen2_block_size){
    if(!valid.load(std::memory_order_relaxed))return;
    const auto chunk=std::min(detail::eigen2_block_size,end-offset);
    if(!detail::symmetric_eigen2_block(fields,offset,chunk,eigen,single)
        || !response(eigen,eigen+chunk,output+offset,chunk)){
     valid.store(false,std::memory_order_relaxed);
     return;
    }
   }
  });
  if(!valid.load(std::memory_order_relaxed)){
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

 std::unique_ptr<T[]> eigen(new T[2*count]);
 if(!symmetric_eigenvalues_into(fields,eigen.get(),count,2,single))return false;
 detail::partition(blocks,workers,[&](auto block_begin,auto block_end,auto){
  const auto begin=block_begin*8;
  const auto end=std::min(count,block_end*8);
  if(!response(eigen.get()+begin,eigen.get()+count+begin,output+begin,end-begin))
   valid.store(false,std::memory_order_relaxed);
 });
 return valid.load(std::memory_order_relaxed);
}
}}
namespace slimcv {
bool shape_index_from_hessian_into(const void* const* fields,void* output,std::size_t count,bool single){
 if(count>std::size_t(std::numeric_limits<std::ptrdiff_t>::max())/(2*(single ? sizeof(float) : sizeof(double))))throw std::overflow_error("shape index dimensions overflow");
 if(!count)return true;
 if(!fields || !output)throw std::invalid_argument("nonnull shape index buffers required");
 for (std::size_t i = 0; i < 3; ++i) if (!fields[i]) throw std::invalid_argument("nonnull eigenvalue component required");
 return single ? run<float>(fields,output,count) : run<double>(fields,output,count);
}
}
