#include "frangi_detail.hpp"
#include "frangi_exp.hpp"
#include "simd_math.hpp"
#include <immintrin.h>
#include <algorithm>
#include <limits>
namespace slimcv::simd {
void frangi_exp_float8(const float*,float*);
namespace {
template<bool Single> struct V;
template<> struct V<true>{using T=float;using R=__m256;static constexpr std::size_t lanes=8;
 static R load(const float* p){return _mm256_loadu_ps(p);}static void store(float* p,R v){_mm256_storeu_ps(p,v);}static R c(double v){return _mm256_set1_ps(float(v));}
 static R add(R a,R b){return _mm256_add_ps(a,b);}static R sub(R a,R b){return _mm256_sub_ps(a,b);}static R mul(R a,R b){return _mm256_mul_ps(a,b);}static R div(R a,R b){return _mm256_div_ps(a,b);}static R root(R a){return _mm256_sqrt_ps(a);}static R abs(R a){return _mm256_andnot_ps(c(-0.),a);}static R gt(R a,R b){return _mm256_cmp_ps(a,b,_CMP_GT_OQ);}static R blend(R a,R b,R m){return _mm256_blendv_ps(a,b,m);}static R max(R a,R b){return _mm256_max_ps(a,b);}
};
template<> struct V<false>{using T=double;using R=__m256d;static constexpr std::size_t lanes=4;
 static R load(const double* p){return _mm256_loadu_pd(p);}static void store(double* p,R v){_mm256_storeu_pd(p,v);}static R c(double v){return _mm256_set1_pd(v);}
 static R add(R a,R b){return _mm256_add_pd(a,b);}static R sub(R a,R b){return _mm256_sub_pd(a,b);}static R mul(R a,R b){return _mm256_mul_pd(a,b);}static R div(R a,R b){return _mm256_div_pd(a,b);}static R root(R a){return _mm256_sqrt_pd(a);}static R abs(R a){return _mm256_andnot_pd(c(-0.),a);}static R gt(R a,R b){return _mm256_cmp_pd(a,b,_CMP_GT_OQ);}static R blend(R a,R b,R m){return _mm256_blendv_pd(a,b,m);}static R max(R a,R b){return _mm256_max_pd(a,b);}
};
inline bool finite(__m256 value){
 return _mm256_movemask_ps(_mm256_cmp_ps(V<true>::abs(value),V<true>::c(std::numeric_limits<float>::max()),_CMP_LE_OQ))==255;
}
inline bool finite(__m256d value){
 return _mm256_movemask_pd(_mm256_cmp_pd(V<false>::abs(value),V<false>::c(std::numeric_limits<double>::max()),_CMP_LE_OQ))==15;
}
inline double horizontal_max(__m256 value){
 const auto hi=_mm_max_ps(_mm256_castps256_ps128(value),_mm256_extractf128_ps(value,1));
 const auto halves=_mm_max_ps(hi,_mm_movehl_ps(hi,hi));
 return _mm_cvtss_f32(_mm_max_ss(halves,_mm_shuffle_ps(halves,halves,_MM_SHUFFLE(1,1,1,1))));
}
inline double horizontal_max(__m256d value){
 const auto halves=_mm_max_pd(_mm256_castpd256_pd128(value),_mm256_extractf128_pd(value,1));
 return _mm_cvtsd_f64(_mm_max_sd(halves,_mm_unpackhi_pd(halves,halves)));
}
template<bool Single> typename V<Single>::R exp_argument_sq(typename V<Single>::R squared,double denominator,bool narrow){
 using M=V<Single>;
 const auto numerator=M::sub(M::c(-0.),squared);
 if constexpr(Single){
  if(!narrow){
   const auto den=_mm256_set1_pd(denominator);
   const auto lo=_mm256_cvtpd_ps(_mm256_div_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(numerator)),den));
   const auto hi=_mm256_cvtpd_ps(_mm256_div_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(numerator,1)),den));
   return _mm256_insertf128_ps(_mm256_castps128_ps256(lo),hi,1);
  }
 }
 return M::div(numerator,M::c(denominator));
}
template<bool Single> typename V<Single>::R vec_exp(typename V<Single>::R exponent,bool use_fma){
 if constexpr(Single){
  if(use_fma){
   alignas(32) float in[8],out[8];
   _mm256_store_ps(in,exponent);
   frangi_exp_float8(in,out);
   return _mm256_load_ps(out);
  }
  return math::exp8(exponent);
 }else{
  (void)use_fma;
  return math::exp4(exponent);
 }
}
template<bool Single,std::size_t n> std::size_t prepare(const void* source,void* a,void* b,void* s,std::size_t count,std::size_t begin,std::size_t end,const FrangiParameters* fixed,double& maximum,bool& valid){
 using M=V<Single>;using T=typename M::T;using R=typename M::R;
 auto i=begin;const auto* input=static_cast<const T*>(source);
 auto max_norm_sq=M::c(0);
 for(;i+M::lanes<=end;i+=M::lanes){R v[3];for(std::size_t d=0;d<n;++d)v[d]=M::load(input+d*count+i);
  auto swap=[&](int x,int y){const auto mask=M::gt(M::abs(v[x]),M::abs(v[y]));const auto left=v[x],right=v[y];v[x]=M::blend(left,right,mask);v[y]=M::blend(right,left,mask);};
  swap(0,1);if constexpr(n==3){swap(1,2);swap(0,1);}
  const auto v0_sq=M::mul(v[0],v[0]);
  auto sum=M::add(v0_sq,M::mul(v[1],v[1]));
  if constexpr(n==3)sum=M::add(sum,M::mul(v[2],v[2]));
  const auto second=M::max(v[1],M::c(1e-10));
  auto ra_sq=M::c(0),rb_sq=M::c(0);
  if constexpr(n==3){
   const auto third=M::max(v[2],M::c(1e-10));
   const auto ra=M::div(second,third);
   ra_sq=M::mul(ra,ra);
   rb_sq=M::div(v0_sq,M::mul(second,third));
  }else{
   const auto rb=M::div(M::abs(v[0]),second);
   rb_sq=M::mul(rb,rb);
  }
  auto norm_out=sum;
  if(fixed){
   if constexpr(n==3)ra_sq=exp_argument_sq<Single>(ra_sq,fixed->alpha_den,fixed->alpha_single);
   rb_sq=exp_argument_sq<Single>(rb_sq,fixed->beta_den,fixed->beta_single);
   norm_out=exp_argument_sq<Single>(sum,fixed->gamma_den,fixed->gamma_single);
  }
  if(!finite(norm_out) || !finite(rb_sq) || (n==3 && !finite(ra_sq))){valid=false;return i-begin;}
  if(!fixed)max_norm_sq=M::max(max_norm_sq,sum);
  if constexpr(n==3)M::store(static_cast<T*>(a)+(i-begin),ra_sq);
  M::store(static_cast<T*>(b)+i,rb_sq);M::store(static_cast<T*>(s)+i,norm_out);
 }
 if(!fixed)maximum=std::max(maximum,horizontal_max(max_norm_sq));
 return i-begin;
}
template<bool Single> std::size_t response(const void* a,const void* b,const void* s,const void* previous,void* output,std::size_t count,bool pair,const FrangiParameters& p,bool prepared_arguments,bool& valid){
 using M=V<Single>;using T=typename M::T;using R=typename M::R;std::size_t i=0;
 const bool use_fma=Single && detail::frangi_fma_available();
 for(;i+M::lanes<=count;i+=M::lanes){
  auto exponential=[&](const void* input,double den,bool narrow){
   const auto value=M::load(static_cast<const T*>(input)+i);
   const auto exponent=prepared_arguments ? value : exp_argument_sq<Single>(value,den,narrow);
   if(!finite(exponent)){valid=false;return M::c(0);}
   return vec_exp<Single>(exponent,use_fma);
  };
  const R plate=pair ? M::c(1) : M::sub(M::c(1),exponential(a,p.alpha_den,p.alpha_single));
  auto value=M::mul(plate,exponential(b,p.beta_den,p.beta_single));
  value=M::mul(value,M::sub(M::c(1),exponential(s,p.gamma_den,p.gamma_single)));
  const auto prior=previous ? M::load(static_cast<const T*>(previous)+i) : M::c(0);
  if(!finite(prior) || !finite(value))valid=false;
  if(!valid)return i;
  M::store(static_cast<T*>(output)+i,M::max(prior,value));
 }return i;
}
template<bool Single> std::size_t fused_2d(const void* const* fields,const void* previous,void* output,std::size_t begin,std::size_t end,const FrangiParameters& p,double limit,bool& valid){
 using M=V<Single>;using T=typename M::T;
 const auto* f0=static_cast<const T*>(fields[0]);
 const auto* f1=static_cast<const T*>(fields[1]);
 const auto* f2=static_cast<const T*>(fields[2]);
 const auto* prev=static_cast<const T*>(previous);
 auto* out=static_cast<T*>(output);
 const auto bound=M::c(limit),half=M::c(.5),floor_val=M::c(1e-10),one=M::c(1),zero=M::c(0);
 const bool use_fma=Single && detail::frangi_fma_available();
 auto i=begin;
 for(;i+M::lanes<=end;i+=M::lanes){
  const auto a=M::load(f0+i),b=M::load(f1+i),c=M::load(f2+i);
  const auto mx=M::max(M::max(M::abs(a),M::abs(b)),M::abs(c));
  if constexpr(Single){
   if(_mm256_movemask_ps(_mm256_cmp_ps(mx,bound,_CMP_LE_OQ))!=255){valid=false;return i-begin;}
  }else{
   if(_mm256_movemask_pd(_mm256_cmp_pd(mx,bound,_CMP_LE_OQ))!=15){valid=false;return i-begin;}
  }
  const auto mean=M::mul(M::add(a,c),half);
  const auto diff=M::mul(M::sub(a,c),half);
  const auto root=M::root(M::add(M::mul(b,b),M::mul(diff,diff)));
  auto v0=M::add(mean,root),v1=M::sub(mean,root);
  const auto swap_mask=M::gt(M::abs(v0),M::abs(v1));
  const auto l0=M::blend(v0,v1,swap_mask),l1=M::blend(v1,v0,swap_mask);
  const auto sum=M::add(M::mul(l0,l0),M::mul(l1,l1));
  const auto second=M::max(l1,floor_val);
  const auto rb=M::div(M::abs(l0),second);
  const auto rb_sq=M::mul(rb,rb);
  const auto arg_b=exp_argument_sq<Single>(rb_sq,p.beta_den,p.beta_single);
  const auto arg_s=exp_argument_sq<Single>(sum,p.gamma_den,p.gamma_single);
  if(!finite(arg_b) || !finite(arg_s)){valid=false;return i-begin;}
  const auto eb=vec_exp<Single>(arg_b,use_fma);
  const auto es=vec_exp<Single>(arg_s,use_fma);
  const auto value=M::mul(eb,M::sub(one,es));
  const auto prior=prev ? M::load(prev+i) : zero;
  if(!finite(value) || !finite(prior)){valid=false;return i-begin;}
  M::store(out+i,M::max(prior,value));
 }
 return i-begin;
}
}
std::size_t frangi_2d_fused(const void* const* fields,const void* previous,void* output,std::size_t begin,std::size_t end,bool single,const FrangiParameters& p,double limit,bool& valid){
 return single ? fused_2d<true>(fields,previous,output,begin,end,p,limit,valid)
               : fused_2d<false>(fields,previous,output,begin,end,p,limit,valid);
}
std::size_t frangi_exp_arguments(float* values,std::size_t count,double denominator,bool narrow,bool& valid){
 std::size_t i=0;for(;i+8<=count;i+=8){const auto v=_mm256_loadu_ps(values+i);
  const auto x=exp_argument_sq<true>(v,denominator,narrow);
  if(!finite(x)){valid=false;return i;}
  _mm256_storeu_ps(values+i,x);
 }return i;
}
std::size_t frangi_combine(const float* plate,const float* blob,const float* structure,const float* previous,float* output,std::size_t count,bool& valid){
 std::size_t i=0;for(;i+8<=count;i+=8){const auto one=_mm256_set1_ps(1.f);
  const auto a=plate ? _mm256_sub_ps(one,_mm256_loadu_ps(plate+i)) : one;
  const auto v=_mm256_mul_ps(_mm256_mul_ps(a,_mm256_loadu_ps(blob+i)),_mm256_sub_ps(one,_mm256_loadu_ps(structure+i)));
  const auto old=previous ? _mm256_loadu_ps(previous+i) : _mm256_setzero_ps();
  if(!finite(v) || !finite(old)){valid=false;return i;}
  _mm256_storeu_ps(output+i,_mm256_max_ps(old,v));
 }return i;
}
std::size_t frangi_exp_arguments(double* values,std::size_t count,double denominator,bool& valid){
 std::size_t i=0;for(;i+4<=count;i+=4){const auto v=_mm256_loadu_pd(values+i);
  const auto x=exp_argument_sq<false>(v,denominator,false);
  if(!finite(x)){valid=false;return i;}
  _mm256_storeu_pd(values+i,x);
 }return i;
}
std::size_t frangi_combine(const double* plate,const double* blob,const double* structure,const double* previous,double* output,std::size_t count,bool& valid){
 std::size_t i=0;for(;i+4<=count;i+=4){const auto one=_mm256_set1_pd(1.);
  const auto a=plate ? _mm256_sub_pd(one,_mm256_loadu_pd(plate+i)) : one;
  const auto v=_mm256_mul_pd(_mm256_mul_pd(a,_mm256_loadu_pd(blob+i)),_mm256_sub_pd(one,_mm256_loadu_pd(structure+i)));
  const auto old=previous ? _mm256_loadu_pd(previous+i) : _mm256_setzero_pd();
  if(!finite(v) || !finite(old)){valid=false;return i;}
  _mm256_storeu_pd(output+i,_mm256_max_pd(old,v));
 }return i;
}
std::size_t frangi_prepare(const void* e,void* a,void* b,void* s,std::size_t count,std::size_t n,std::size_t begin,std::size_t end,bool single,const FrangiParameters* fixed,double& maximum,bool& valid){
 if(single)return n==2 ? prepare<true,2>(e,a,b,s,count,begin,end,fixed,maximum,valid)
                       : prepare<true,3>(e,a,b,s,count,begin,end,fixed,maximum,valid);
 return n==2 ? prepare<false,2>(e,a,b,s,count,begin,end,fixed,maximum,valid)
             : prepare<false,3>(e,a,b,s,count,begin,end,fixed,maximum,valid);
}
std::size_t frangi_prepare(const void* e,void* a,void* b,void* s,std::size_t count,std::size_t n,std::size_t begin,std::size_t end,bool single,double& maximum,bool& valid){
 void* plate=nullptr;
 if(n==3)plate=single ? static_cast<void*>(static_cast<float*>(a)+begin)
                      : static_cast<void*>(static_cast<double*>(a)+begin);
 return frangi_prepare(e,plate,b,s,count,n,begin,end,single,nullptr,maximum,valid);
}
std::size_t frangi_response(const void* a,const void* b,const void* s,const void* previous,void* output,std::size_t count,bool single,bool pair,const FrangiParameters& p,bool prepared_arguments,bool& valid){
 return single ? response<true>(a,b,s,previous,output,count,pair,p,prepared_arguments,valid)
               : response<false>(a,b,s,previous,output,count,pair,p,prepared_arguments,valid);
}
std::size_t frangi_response(const void* a,const void* b,const void* s,const void* previous,void* output,std::size_t count,bool single,bool pair,const FrangiParameters& p,bool& valid){
 return frangi_response(a,b,s,previous,output,count,single,pair,p,false,valid);
}
std::size_t ridge_hessian_finish(void* output,std::size_t count,bool single){std::size_t i=0;
 if(single){auto* p=static_cast<float*>(output);for(;i+8<=count;i+=8){const auto v=_mm256_loadu_ps(p+i);_mm256_storeu_ps(p+i,_mm256_blendv_ps(v,_mm256_set1_ps(1),_mm256_cmp_ps(v,_mm256_setzero_ps(),_CMP_LE_OQ)));}}
 else{auto* p=static_cast<double*>(output);for(;i+4<=count;i+=4){const auto v=_mm256_loadu_pd(p+i);_mm256_storeu_pd(p+i,_mm256_blendv_pd(v,_mm256_set1_pd(1),_mm256_cmp_pd(v,_mm256_setzero_pd(),_CMP_LE_OQ)));}}
 return i;
}
}
