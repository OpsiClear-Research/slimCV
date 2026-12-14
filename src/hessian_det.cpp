#include "slimcv/hessian_det.hpp"
#include "slimcv/gaussian_nd.hpp"
#include "slimcv/integral.hpp"
#include "slimcv/runtime.hpp"
#include "hessian_det_detail.hpp"
#include "structure_tensor_detail.hpp"
#include "execution.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>
namespace slimcv { namespace {
std::size_t hessian_integral_count(std::size_t height, std::size_t width) {
 const auto limit = std::size_t(std::numeric_limits<std::ptrdiff_t>::max()) / sizeof(double);
 if (height > limit || width > limit || (height && width > limit / height))
  throw std::overflow_error("approximate Hessian shape overflow");
 return height * width;
}

template<class T> bool fields(const void* const* input,T* output,std::size_t count,std::size_t n){
 std::atomic<bool> valid{true};
 detail::partition((count+3)/4,detail::active_workers(count*n*n*n),[&](auto first,auto last,auto){
  auto begin=first*4;const auto end=std::min(count,last*4);bool supported=true;
#ifdef SLIMCV_AVX2
  if(has_avx2())begin+=simd::hessian_det_fields(input,output,begin,end,n,sizeof(T)==4,supported);
#endif
  if(!supported){valid.store(false,std::memory_order_relaxed);return;}
  for(auto i=begin;i<end;++i){
   if(n==2){
    const auto a00=double(static_cast<const T*>(input[0])[i]);
    const auto a01=double(static_cast<const T*>(input[1])[i]);
    const auto a11=double(static_cast<const T*>(input[2])[i]);
    if(!std::isfinite(a00) || !std::isfinite(a01) || !std::isfinite(a11)){valid.store(false,std::memory_order_relaxed);return;}
    const auto mx=std::max({std::abs(a00),std::abs(a01),std::abs(a11)});
    if(mx==0. || (mx>=1e-140 && mx<=1e140)){
     const double det=(a00*a11-a01*a01)+0.;
     const T value=T(det);
     if(!std::isfinite(value)){valid.store(false,std::memory_order_relaxed);return;}
     output[i]=value;continue;
    }
   }else if(n==3){
    const auto a00=double(static_cast<const T*>(input[0])[i]);
    const auto a01=double(static_cast<const T*>(input[1])[i]);
    const auto a02=double(static_cast<const T*>(input[2])[i]);
    const auto a11=double(static_cast<const T*>(input[3])[i]);
    const auto a12=double(static_cast<const T*>(input[4])[i]);
    const auto a22=double(static_cast<const T*>(input[5])[i]);
    if(!std::isfinite(a00) || !std::isfinite(a01) || !std::isfinite(a02) ||
       !std::isfinite(a11) || !std::isfinite(a12) || !std::isfinite(a22)){valid.store(false,std::memory_order_relaxed);return;}
    const auto mx=std::max({std::abs(a00),std::abs(a01),std::abs(a02),std::abs(a11),std::abs(a12),std::abs(a22)});
    if(mx==0. || (mx>=1e-95 && mx<=1e95)){
     const double det=(a00*(a11*a22-a12*a12)-a01*(a01*a22-a02*a12)+a02*(a01*a12-a02*a11))+0.;
     const T value=T(det);
     if(!std::isfinite(value)){valid.store(false,std::memory_order_relaxed);return;}
     output[i]=value;continue;
    }
   }
   double a[25],sign=1.,logdet=0.;std::size_t field=0;bool singular=false;
   for(std::size_t r=0;r<n;++r)for(std::size_t c=r;c<n;++c){const auto v=double(static_cast<const T*>(input[field++])[i]);
    if(!std::isfinite(v)){valid.store(false,std::memory_order_relaxed);return;}a[r*n+c]=a[c*n+r]=v;}
   for(std::size_t k=0;k<n;++k){
    auto pivot=k;for(auto r=k+1;r<n;++r)if(std::abs(a[r*n+k])>std::abs(a[pivot*n+k]))pivot=r;
    if(a[pivot*n+k]==0.){singular=true;break;}
    if(pivot!=k){for(std::size_t c=0;c<n;++c)std::swap(a[k*n+c],a[pivot*n+c]);sign=-sign;}
    const auto diagonal=a[k*n+k];if(diagonal<0.)sign=-sign;logdet+=std::log(std::abs(diagonal));
    for(auto r=k+1;r<n;++r){
     const auto factor=std::abs(diagonal)>=std::numeric_limits<double>::min() ? a[r*n+k]*(1./diagonal) : a[r*n+k]/diagonal;
     for(auto c=k+1;c<n;++c)a[r*n+c]=a[r*n+c]-factor*a[k*n+c];
    }
   }
   const auto result=singular ? 0. : sign*std::exp(logdet);const T value=T(result);
   if(!std::isfinite(value)){valid.store(false,std::memory_order_relaxed);return;}output[i]=value;
  }
 });return valid.load(std::memory_order_relaxed);
}
}}
namespace slimcv {
bool detail::prepare_hessian_det_integral(const void* input, PixelType type, double* scratch,
                                          double* integral, std::size_t height, std::size_t width) {
 const auto count = hessian_integral_count(height, width);
 if (!count) return true;
 if (!input || !integral) throw std::invalid_argument("nonnull approximate Hessian buffers required");

 const std::vector<std::size_t> shape{height, width};
 if (type == PixelType::float32 || type == PixelType::float64) {
  integral_image_into(input, integral, type, PixelType::float64, shape);
 } else {
  std::unique_ptr<double[]> temporary;
  if (!scratch) {
   temporary.reset(new double[count]);
   scratch = temporary.get();
  }
  gaussian_nd_into(input, scratch, type, PixelType::float64, shape, {}, false);
  integral_image_into(scratch, integral, PixelType::float64, PixelType::float64, shape);
 }
 std::size_t checked=0;bool valid=true;
#ifdef SLIMCV_AVX2
 if(has_avx2())checked=simd::structure_validate(integral,count,false,1e140,valid);
#endif
 if(!valid)return false;
 for(;checked<count;++checked)if(!std::isfinite(integral[checked]) || std::abs(integral[checked])>1e140)return false;
 return true;
}

void detail::evaluate_hessian_det_integral(const double* integral, double* output,
                                           std::size_t height, std::size_t width, std::int64_t size) {
 if (size < -3000 || size > 3000) throw std::invalid_argument("approximate Hessian size outside supported range");
 const auto count = hessian_integral_count(height, width);
 if (!count) return;
 if (!integral || !output) throw std::invalid_argument("nonnull approximate Hessian buffers required");
 if (!size) {
  std::fill(output, output + count, std::numeric_limits<double>::quiet_NaN());
  return;
 }
 detail::DetBox boxes[8];detail::det_boxes(std::ptrdiff_t(size),boxes);const double weight=1./double(size)/double(size);
 // An interior SIMD span uses contiguous loads; clipped edge coordinates are
 // evaluated separately, preserving the upstream start-before-end clipping.
 std::ptrdiff_t left=0,right=std::ptrdiff_t(width);
 for(const auto& b:boxes){left=std::max({left,-b.column,-b.column-b.columns});right=std::min({right,std::ptrdiff_t(width)-b.column,std::ptrdiff_t(width)-b.column-b.columns});}
 detail::partition(height,detail::active_workers(count*16),[&](auto begin,auto end,auto){
  for(auto r=begin;r<end;++r){std::size_t c=0;const auto first=std::size_t(std::clamp(left,std::ptrdiff_t(0),std::ptrdiff_t(width)));
   // Row clipping and multiplication are invariant across every output column,
   // including scalar borders and lines shorter than one SIMD block.
   const double* top[8];const double* bottom[8];
   for(int j=0;j<8;++j){const auto row=std::clamp(std::ptrdiff_t(r)+boxes[j].row,std::ptrdiff_t(0),std::ptrdiff_t(height)-1),last=std::clamp(row+boxes[j].rows,std::ptrdiff_t(0),std::ptrdiff_t(height)-1);top[j]=integral+row*width;bottom[j]=integral+last*width;}
   auto scalar=[&](std::size_t column){double values[8];for(int j=0;j<8;++j){
     const auto x=std::clamp(std::ptrdiff_t(column)+boxes[j].column,std::ptrdiff_t(0),std::ptrdiff_t(width)-1),y=std::clamp(x+boxes[j].columns,std::ptrdiff_t(0),std::ptrdiff_t(width)-1);
     values[j]=std::max(0.,((top[j][x]+bottom[j][y])-top[j][y])-bottom[j][x]);
    }output[r*width+column]=detail::det_box_response(values,weight);};
   for(;c<first;++c)scalar(c);
#ifdef SLIMCV_AVX2
   if(has_avx2() && right>std::ptrdiff_t(c))c+=simd::hessian_det_boxes(top,bottom,output+r*width,c,std::size_t(right),boxes,weight);
#endif
   for(;c<width;++c)scalar(c);
  }
 });
}

bool hessian_det_approx_into(const void* input, PixelType type, double* output,
                             std::size_t height, std::size_t width, std::int64_t size) {
 if (size < -3000 || size > 3000) throw std::invalid_argument("approximate Hessian size outside supported range");
 const auto count = hessian_integral_count(height, width);
 if (!count) return true;
 if (!input || !output) throw std::invalid_argument("nonnull approximate Hessian buffers required");

 std::unique_ptr<double[]> integral(new double[count]);
 if (!detail::prepare_hessian_det_integral(input, type, output, integral.get(), height, width))
  return false;
 detail::evaluate_hessian_det_integral(integral.get(), output, height, width, size);
 return true;
}
bool hessian_det_from_fields_into(const void* const* input,void* output,std::size_t count,std::size_t n,bool single){
 if(n<2 || n>5)throw std::invalid_argument("determinant dimensions must be 2..5");
 if(count>std::size_t(std::numeric_limits<std::ptrdiff_t>::max())/(n*n*sizeof(double)))throw std::overflow_error("determinant shape overflow");
 if(!count)return true;
 if(!input || !output)throw std::invalid_argument("nonnull determinant buffers required");
 for(std::size_t f=0;f<n*(n+1)/2;++f)if(!input[f])throw std::invalid_argument("nonnull determinant field required");
 return single ? fields(input,static_cast<float*>(output),count,n) : fields(input,static_cast<double*>(output),count,n);
}
}
