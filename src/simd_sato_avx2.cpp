#include "sato_detail.hpp"
#include <immintrin.h>
#include <limits>
namespace slimcv::simd {
std::size_t sato_negate(void* data,std::size_t count,bool single){
 std::size_t i=0;
 if(single){const auto sign=_mm256_set1_ps(-0.f);auto* p=static_cast<float*>(data);for(;i+8<=count;i+=8)_mm256_storeu_ps(p+i,_mm256_xor_ps(_mm256_loadu_ps(p+i),sign));}
 else{const auto sign=_mm256_set1_pd(-0.);auto* p=static_cast<double*>(data);for(;i+4<=count;i+=4)_mm256_storeu_pd(p+i,_mm256_xor_pd(_mm256_loadu_pd(p+i),sign));}
 return i;
}
std::size_t sato_response(const void* first,const void* second,const void* previous,void* output,std::size_t count,
 bool single,bool previous_single,bool output_single,bool value_single,double factor,bool& valid){
 std::size_t i=0;
 if(single && value_single && output_single && (!previous || previous_single)){
  const auto zero_f=_mm256_setzero_ps(),sign_f=_mm256_set1_ps(-0.f),weight_f=_mm256_set1_ps(float(factor));
  const auto max_f=_mm256_set1_ps(std::numeric_limits<float>::max());
  const auto* f0=static_cast<const float*>(first);
  const auto* f1=static_cast<const float*>(second);
  const auto* prev=static_cast<const float*>(previous);
  auto* out=static_cast<float*>(output);
  for(;i+8<=count;i+=8){
   auto root=_mm256_max_ps(_mm256_loadu_ps(f0+i),zero_f);
   if(f1)root=_mm256_sqrt_ps(_mm256_mul_ps(root,_mm256_max_ps(_mm256_loadu_ps(f1+i),zero_f)));
   const auto value=_mm256_mul_ps(root,weight_f);
   const auto prior=prev ? _mm256_loadu_ps(prev+i) : zero_f;
   const auto safe=_mm256_and_ps(_mm256_cmp_ps(_mm256_andnot_ps(sign_f,value),max_f,_CMP_LE_OQ),
                                 _mm256_cmp_ps(_mm256_andnot_ps(sign_f,prior),max_f,_CMP_LE_OQ));
   if(_mm256_movemask_ps(safe)!=255){valid=false;return i;}
   _mm256_storeu_ps(out+i,_mm256_max_ps(prior,value));
  }
 }
 const auto zero=_mm256_setzero_pd(),sign=_mm256_set1_pd(-0.),weight=_mm256_set1_pd(factor);
 const auto maximum=_mm256_set1_pd(output_single ? double(std::numeric_limits<float>::max()) : std::numeric_limits<double>::max());
 for(;i+4<=count;i+=4){__m256d value;
  if(single){auto root=_mm_max_ps(_mm_loadu_ps(static_cast<const float*>(first)+i),_mm_setzero_ps());
   if(second)root=_mm_sqrt_ps(_mm_mul_ps(root,_mm_max_ps(_mm_loadu_ps(static_cast<const float*>(second)+i),_mm_setzero_ps())));
   value=value_single ? _mm256_cvtps_pd(_mm_mul_ps(root,_mm_set1_ps(float(factor)))) : _mm256_mul_pd(_mm256_cvtps_pd(root),weight);
  }else{auto root=_mm256_max_pd(_mm256_loadu_pd(static_cast<const double*>(first)+i),zero);
   if(second)root=_mm256_sqrt_pd(_mm256_mul_pd(root,_mm256_max_pd(_mm256_loadu_pd(static_cast<const double*>(second)+i),zero)));
   value=_mm256_mul_pd(root,weight);
  }
  const auto prior=!previous ? zero : previous_single ? _mm256_cvtps_pd(_mm_loadu_ps(static_cast<const float*>(previous)+i)) : _mm256_loadu_pd(static_cast<const double*>(previous)+i);
  const auto safe=_mm256_and_pd(_mm256_cmp_pd(_mm256_andnot_pd(sign,value),maximum,_CMP_LE_OQ),_mm256_cmp_pd(_mm256_andnot_pd(sign,prior),maximum,_CMP_LE_OQ));
  if(_mm256_movemask_pd(safe)!=15){valid=false;return i;}
  const auto result=_mm256_max_pd(prior,value);
  if(output_single)_mm_storeu_ps(static_cast<float*>(output)+i,_mm256_cvtpd_ps(result));else _mm256_storeu_pd(static_cast<double*>(output)+i,result);
 }return i;
}
std::size_t sato_2d_response(const void* const* fields,const void* previous,void* output,std::size_t begin,std::size_t end,
 bool single,bool previous_single,bool output_single,bool value_single,double factor,double limit,bool& valid){
 auto i=begin;
 if(single && value_single && output_single && (!previous || previous_single)){
  const auto zero=_mm256_setzero_ps(),sign=_mm256_set1_ps(-0.f),half=_mm256_set1_ps(.5f);
  const auto bound=_mm256_set1_ps(float(limit)),weight=_mm256_set1_ps(float(factor));
  const auto max_f=_mm256_set1_ps(std::numeric_limits<float>::max());
  const auto* f0=static_cast<const float*>(fields[0]);
  const auto* f1=static_cast<const float*>(fields[1]);
  const auto* f2=static_cast<const float*>(fields[2]);
  const auto* prev=static_cast<const float*>(previous);
  auto* out=static_cast<float*>(output);
  for(;i+8<=end;i+=8){
   const auto a=_mm256_loadu_ps(f0+i),b=_mm256_loadu_ps(f1+i),c=_mm256_loadu_ps(f2+i);
  const auto in_bounds=_mm256_and_ps(_mm256_and_ps(
   _mm256_cmp_ps(_mm256_andnot_ps(sign,a),bound,_CMP_LE_OQ),
   _mm256_cmp_ps(_mm256_andnot_ps(sign,b),bound,_CMP_LE_OQ)),
   _mm256_cmp_ps(_mm256_andnot_ps(sign,c),bound,_CMP_LE_OQ));
  if(_mm256_movemask_ps(in_bounds)!=255){valid=false;return i-begin;}
   const auto mean=_mm256_mul_ps(_mm256_add_ps(a,c),half);
   const auto diff=_mm256_mul_ps(_mm256_sub_ps(a,c),half);
   const auto upper=_mm256_add_ps(mean,_mm256_sqrt_ps(_mm256_add_ps(_mm256_mul_ps(b,b),_mm256_mul_ps(diff,diff))));
   const auto value=_mm256_mul_ps(_mm256_max_ps(upper,zero),weight);
   const auto prior=prev ? _mm256_loadu_ps(prev+i) : zero;
   const auto safe=_mm256_and_ps(_mm256_cmp_ps(_mm256_andnot_ps(sign,value),max_f,_CMP_LE_OQ),
                                 _mm256_cmp_ps(_mm256_andnot_ps(sign,prior),max_f,_CMP_LE_OQ));
   if(_mm256_movemask_ps(safe)!=255){valid=false;return i-begin;}
   _mm256_storeu_ps(out+i,_mm256_max_ps(prior,value));
  }
  return i-begin;
 }
 const auto zero=_mm256_setzero_pd(),sign=_mm256_set1_pd(-0.),half=_mm256_set1_pd(.5);
 const auto bound=_mm256_set1_pd(limit),weight=_mm256_set1_pd(factor);
 const auto maximum=_mm256_set1_pd(output_single ? double(std::numeric_limits<float>::max()) : std::numeric_limits<double>::max());
 for(;i+4<=end;i+=4){
  __m256d value;
  if(single){
   const auto sign_s=_mm_set1_ps(-0.f),half_s=_mm_set1_ps(.5f),bound_s=_mm_set1_ps(float(limit));
   const auto a=_mm_loadu_ps(static_cast<const float*>(fields[0])+i);
   const auto b=_mm_loadu_ps(static_cast<const float*>(fields[1])+i);
   const auto c=_mm_loadu_ps(static_cast<const float*>(fields[2])+i);
  const auto in_bounds=_mm_and_ps(_mm_and_ps(
   _mm_cmple_ps(_mm_andnot_ps(sign_s,a),bound_s),
   _mm_cmple_ps(_mm_andnot_ps(sign_s,b),bound_s)),
   _mm_cmple_ps(_mm_andnot_ps(sign_s,c),bound_s));
  if(_mm_movemask_ps(in_bounds)!=15){valid=false;return i-begin;}
   const auto mean=_mm_mul_ps(_mm_add_ps(a,c),half_s);
   const auto diff=_mm_mul_ps(_mm_sub_ps(a,c),half_s);
   const auto upper=_mm_add_ps(mean,_mm_sqrt_ps(_mm_add_ps(_mm_mul_ps(b,b),_mm_mul_ps(diff,diff))));
   const auto clamped=_mm_max_ps(upper,_mm_setzero_ps());
   value=value_single ? _mm256_cvtps_pd(_mm_mul_ps(clamped,_mm_set1_ps(float(factor)))) : _mm256_mul_pd(_mm256_cvtps_pd(clamped),weight);
  }else{
   const auto a=_mm256_loadu_pd(static_cast<const double*>(fields[0])+i);
   const auto b=_mm256_loadu_pd(static_cast<const double*>(fields[1])+i);
   const auto c=_mm256_loadu_pd(static_cast<const double*>(fields[2])+i);
  const auto in_bounds=_mm256_and_pd(_mm256_and_pd(
   _mm256_cmp_pd(_mm256_andnot_pd(sign,a),bound,_CMP_LE_OQ),
   _mm256_cmp_pd(_mm256_andnot_pd(sign,b),bound,_CMP_LE_OQ)),
   _mm256_cmp_pd(_mm256_andnot_pd(sign,c),bound,_CMP_LE_OQ));
  if(_mm256_movemask_pd(in_bounds)!=15){valid=false;return i-begin;}
   const auto mean=_mm256_mul_pd(_mm256_add_pd(a,c),half);
   const auto diff=_mm256_mul_pd(_mm256_sub_pd(a,c),half);
   const auto upper=_mm256_add_pd(mean,_mm256_sqrt_pd(_mm256_add_pd(_mm256_mul_pd(b,b),_mm256_mul_pd(diff,diff))));
   value=_mm256_mul_pd(_mm256_max_pd(upper,zero),weight);
  }
  const auto prior=!previous ? zero : previous_single ? _mm256_cvtps_pd(_mm_loadu_ps(static_cast<const float*>(previous)+i)) : _mm256_loadu_pd(static_cast<const double*>(previous)+i);
  const auto safe=_mm256_and_pd(_mm256_cmp_pd(_mm256_andnot_pd(sign,value),maximum,_CMP_LE_OQ),_mm256_cmp_pd(_mm256_andnot_pd(sign,prior),maximum,_CMP_LE_OQ));
  if(_mm256_movemask_pd(safe)!=15){valid=false;return i-begin;}
  const auto result=_mm256_max_pd(prior,value);
  if(output_single)_mm_storeu_ps(static_cast<float*>(output)+i,_mm256_cvtpd_ps(result));else _mm256_storeu_pd(static_cast<double*>(output)+i,result);
 }
 return i-begin;
}
}
