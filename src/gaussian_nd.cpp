#include "slimcv/gaussian_nd.hpp"
#include "separable_stencil.hpp"
#include "slimcv/runtime.hpp"
#include "execution.hpp"
#include "simd.hpp"
#include "simd_gaussian_nd_avx2.hpp"
#include "resize_gaussian.hpp"
#include "resize_cast.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>
#ifdef SLIMCV_AVX2
namespace slimcv::simd {
std::size_t gaussian_rows(const void* const*,const void* const*,const void*,void*,
    std::size_t,std::size_t,const double*,double,double,bool,bool,bool);
}
#endif
namespace slimcv {
namespace {
std::size_t elements(const std::size_t* shape,std::size_t ndim,std::size_t bytes) {
    for(std::size_t d=0;d<ndim;++d)if(!shape[d])return 0;
    std::size_t count=1;const auto limit=std::size_t(std::numeric_limits<std::ptrdiff_t>::max())/bytes;
    for(std::size_t d=0;d<ndim;++d) {const auto length=shape[d];if(length>limit/count)throw std::overflow_error("Gaussian dimensions overflow");count*=length;}
    return count;
}
std::size_t elements(const std::vector<std::size_t>& shape,std::size_t bytes) {
    return elements(shape.data(),shape.size(),bytes);
}
template<class T,bool Boolean=false> void prepare(const T* input,double* output,std::size_t count,bool preserve,int workers) {
#ifdef SLIMCV_AVX2
    const bool vectorized=has_avx2();
#endif
    detail::partition(count,workers,[&](auto begin,auto end,auto) {
#ifdef SLIMCV_AVX2
        if(vectorized)begin+=simd::gaussian_prepare(input+begin,output+begin,end-begin,
            Boolean ? PixelType::boolean : sizeof(T)==1 ? (std::is_signed_v<T> ? PixelType::int8 : PixelType::uint8) :
            sizeof(T)==2 ? (std::is_signed_v<T> ? PixelType::int16 : PixelType::uint16) :
            sizeof(T)==4 ? (std::is_signed_v<T> ? PixelType::int32 : PixelType::uint32) :
            std::is_signed_v<T> ? PixelType::int64 : PixelType::uint64,preserve);
#endif
        for(auto i=begin;i<end;++i) {
            if constexpr(Boolean)output[i]=input[i]!=0 ? 1.0 : 0.0;
            else if(preserve)output[i]=double(input[i]);
            else {const auto value=double(input[i])*(1.0/double(std::numeric_limits<T>::max()));output[i]=std::is_signed_v<T> ? std::max(value,-1.0) : value;}
        }
    });
}
struct EdgeTap {
    std::uint16_t left, right;
};

// The coordinates are shared by every contiguous row and worker. Leave wide
// radii, overlapping edges and short row batches on the existing traversal.
void row_edge_taps_into(std::size_t length,std::size_t radius,GaussianBorder border,EdgeTap* taps) {
    std::size_t idx=0;
    for(std::size_t edge=0;edge<2*radius;++edge) {
        const auto x=std::ptrdiff_t(edge<radius ? edge : length-2*radius+edge);
        for(std::size_t j=0;j<radius;++j) {
            const auto distance=std::ptrdiff_t(radius-j);
            const auto [lo,hi]=detail::border_pair(x,distance,length,border);
            taps[idx++]={static_cast<std::uint16_t>(lo),static_cast<std::uint16_t>(hi)};
        }
    }
}
template<class Input,class Output> void convolve_impl(const Input* input,Output* output,
    const std::size_t* shape,std::size_t ndim,std::size_t axis,const double* weights,std::size_t wlen,
    GaussianBorder border_mode,double cval,std::size_t count,int workers) {
    const auto [length,stride]=detail::axis_layout(shape,ndim,axis);
    const auto radius=wlen/2;
    const auto center_weight=weights[radius];
#ifdef SLIMCV_AVX2
    const bool vectorized=has_avx2();
#else
    constexpr bool vectorized=false;
#endif
    EdgeTap small_taps[256];
    std::vector<EdgeTap> heap_taps;
    const EdgeTap* edge_taps_ptr=nullptr;
    if constexpr(std::is_floating_point_v<Input> && std::is_floating_point_v<Output>) {
        if(stride==1 && radius>=4 && radius<=64 && 2*radius<length &&
           !(vectorized && border_mode==GaussianBorder::nearest && (radius%4==0)) &&
           length-1<=std::numeric_limits<std::uint16_t>::max() && count/length>=16 &&
           (border_mode==GaussianBorder::nearest || border_mode==GaussianBorder::wrap)) {
            const std::size_t tap_count=2*radius*radius;
            EdgeTap* dst_taps=small_taps;
            if(tap_count>256) {heap_taps.resize(tap_count);dst_taps=heap_taps.data();}
            row_edge_taps_into(length,radius,border_mode,dst_taps);
            edge_taps_ptr=dst_taps;
        }
    }
    detail::partition(count,workers,[&](auto begin,auto end,auto) {
        const void* left_buf[64];
        const void* right_buf[64];
        std::vector<const void*> left_heap,right_heap;
        const void** left=left_buf;
        const void** right=right_buf;
        if(radius>64){left_heap.resize(radius);right_heap.resize(radius);left=left_heap.data();right=right_heap.data();}
        while(begin<end) {
            const auto coordinate=(begin/stride)%length;
            const auto block=begin/(stride*length)*(stride*length);
            auto scalar=[&](std::size_t position) {
                const auto x=(position/stride)%length,inner=position%stride;
                const auto samples=[&](std::size_t j) {
                    const auto distance=std::ptrdiff_t(radius-j);
                    const auto [lo,hi]=detail::border_pair(std::ptrdiff_t(x),distance,length,border_mode);
                    const double a=lo<0 ? cval : double(input[block+std::size_t(lo)*stride+inner]);
                    const double b=hi<0 ? cval : double(input[block+std::size_t(hi)*stride+inner]);
                    return std::pair{a,b};
                };
                const auto sum=detail::folded_point(double(input[position]),center_weight,weights,radius,samples);
                if constexpr(std::is_integral_v<Output>)output[position]=detail::resize_raw_cast<Output>(sum);
                else output[position]=Output(sum);
            };
            if(stride==1) {
                auto stop=std::min(end,block+length),position=begin;
                const auto inside_begin=block+std::min(radius,length);
                const auto inside_end=block+(length>radius ? length-radius : 0);
                const auto cached_edge=[&](std::size_t x,std::size_t edge) {
                    const auto* row=input+block;
                    const auto* taps=edge_taps_ptr+edge*radius;
                    const auto samples=[&](std::size_t j) {
                        return std::pair{double(row[taps[j].left]),double(row[taps[j].right])};
                    };
                    const auto sum=detail::folded_point(double(row[x]),center_weight,weights,radius,samples);
                    output[block+x]=Output(sum);
                };
                if constexpr(std::is_floating_point_v<Input> && std::is_floating_point_v<Output>) {
#ifdef SLIMCV_AVX2
                    if(vectorized && border_mode==GaussianBorder::nearest && radius>=4 && 2*radius<length &&
                       position<inside_begin && stop-position>=4) {
                        const auto edge_stop=std::min(stop,inside_begin);
                        if(edge_stop-position>=4)
                            position+=simd::gaussian_nearest_edge_left(
                                input+block,output+block,position-block,edge_stop-position,
                                radius,weights,center_weight,
                                std::is_same_v<Input,float>,std::is_same_v<Output,float>);
                    }
#endif
                }
                if(!edge_taps_ptr) {
                    for(;position<stop && position<inside_begin;++position)scalar(position);
                } else {
                    for(;position<stop && position<inside_begin;++position)
                        cached_edge(position-block,position-block);
                }
                const auto vector_end=std::min(stop,inside_end);
                if(position<vector_end) {
                    for(std::size_t j=0;j<radius;++j) {
                        left[j]=input+position-(radius-j);right[j]=input+position+(radius-j);
                    }
#ifdef SLIMCV_AVX2
                    if(vectorized) {
                        if constexpr(std::is_integral_v<Output>)position+=simd::gaussian_raw_rows(left,right,input+position,output+position,vector_end-position,
                            radius,weights,center_weight,cval,
                            sizeof(Output)==1 ? (std::is_signed_v<Output> ? PixelType::int8 : PixelType::uint8) :
                            sizeof(Output)==2 ? (std::is_signed_v<Output> ? PixelType::int16 : PixelType::uint16) :
                            sizeof(Output)==4 ? (std::is_signed_v<Output> ? PixelType::int32 : PixelType::uint32) :
                            std::is_signed_v<Output> ? PixelType::int64 : PixelType::uint64);
                        else position+=simd::gaussian_rows(left,right,input+position,output+position,vector_end-position,
                            radius,weights,center_weight,cval,std::is_same_v<Input,float>,std::is_same_v<Output,float>,true);
                    }
#endif
                    for(;position<vector_end;++position)scalar(position);
                }
                if constexpr(std::is_floating_point_v<Input> && std::is_floating_point_v<Output>) {
#ifdef SLIMCV_AVX2
                    if(vectorized && border_mode==GaussianBorder::nearest && radius>=4 && 2*radius<length &&
                       position>=inside_end && stop-position>=4) {
                        position+=simd::gaussian_nearest_edge_right(
                            input+block,output+block,length,position-block,stop-position,
                            radius,weights,center_weight,
                            std::is_same_v<Input,float>,std::is_same_v<Output,float>);
                    }
#endif
                }
                if(!edge_taps_ptr) {
                    for(;position<stop;++position)scalar(position);
                } else {
                    for(;position<stop;++position)
                        cached_edge(position-block,position-inside_end+radius);
                }
                begin=stop;
            } else {
                const auto inner=begin%stride;
                // Away from the boundary, every neighbor is a fixed linear
                // offset. Span adjacent axis coordinates too: channel-last
                // images otherwise expose only three pixels per SIMD call.
                const bool interior=coordinate>=radius && radius<length-coordinate;
                const auto span=interior ? std::min(end,block+(length-radius)*stride)-begin : std::min(end-begin,stride-inner);
                for(std::size_t j=0;j<radius;++j) {
                    if(interior) {
                        const auto distance=(radius-j)*stride;
                        left[j]=input+begin-distance;right[j]=input+begin+distance;
                    } else {
                        const auto distance=std::ptrdiff_t(radius-j);
                        const auto [lo,hi]=detail::border_pair(std::ptrdiff_t(coordinate),distance,length,border_mode);
                        left[j]=lo<0 ? nullptr : input+block+std::size_t(lo)*stride+inner;
                        right[j]=hi<0 ? nullptr : input+block+std::size_t(hi)*stride+inner;
                    }
                }
                std::size_t done=0;
#ifdef SLIMCV_AVX2
                if(vectorized) {
                    if constexpr(std::is_integral_v<Output>)done=simd::gaussian_raw_rows(left,right,input+begin,output+begin,span,radius,
                        weights,center_weight,cval,
                        sizeof(Output)==1 ? (std::is_signed_v<Output> ? PixelType::int8 : PixelType::uint8) :
                        sizeof(Output)==2 ? (std::is_signed_v<Output> ? PixelType::int16 : PixelType::uint16) :
                        sizeof(Output)==4 ? (std::is_signed_v<Output> ? PixelType::int32 : PixelType::uint32) :
                        std::is_signed_v<Output> ? PixelType::int64 : PixelType::uint64);
                    else done=simd::gaussian_rows(left,right,input+begin,output+begin,span,radius,
                        weights,center_weight,cval,std::is_same_v<Input,float>,std::is_same_v<Output,float>,
                        interior || border_mode!=GaussianBorder::constant);
                }
#endif
                for(auto i=done;i<span;++i)scalar(begin+i);
                begin+=span;
            }
        }
    });
}
template<class Input,class Output> void convolve(const Input* input,Output* output,
    const std::vector<std::size_t>& shape,const GaussianPass& pass,std::size_t count,int workers) {
    convolve_impl(input,output,shape.data(),shape.size(),pass.axis,pass.weights.data(),pass.weights.size(),pass.border,pass.cval,count,workers);
}
#if defined(_MSC_VER)
#define SLIMCV_GAUSSIAN_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#define SLIMCV_GAUSSIAN_NOINLINE __attribute__((noinline))
#else
#define SLIMCV_GAUSSIAN_NOINLINE
#endif

template<class Input,class Output> void filter_uniform_with_workspace(
    const Input* input,Output* output,const std::size_t* dims,std::size_t ndim,
    const double* weights,std::size_t wlen,GaussianBorder border,double cval,
    std::size_t count,int workers,Output* workspace) {
    detail::run_pass_chain(input,output,workspace,ndim,[&](std::size_t axis,const auto* current,Output* destination) {
        convolve_impl(current,destination,dims,ndim,axis,weights,wlen,border,cval,count,workers);
        return true;
    });
}
template<class Input,class Output> SLIMCV_GAUSSIAN_NOINLINE ConversionInfo filter_uniform_small(
    const Input* input,Output* output,const std::size_t* dims,std::size_t ndim,
    const double* weights,std::size_t wlen,GaussianBorder border,double cval,
    std::size_t count,int workers) {
    alignas(32) Output stack_ws[1024];
    filter_uniform_with_workspace(input,output,dims,ndim,weights,wlen,border,cval,count,workers,stack_ws);
    return {};
}
template<class Input,class Output> ConversionInfo filter_uniform(const Input* input,Output* output,PixelType source,PixelType target,
    const std::size_t* dims,std::size_t ndim,const double* weights,std::size_t wlen,GaussianBorder border,double cval,
    std::size_t count,int workers) {
    if(!ndim || !wlen)return convert_into(input,output,count,source,target);
    if(ndim==1) {
        convolve_impl(input,output,dims,ndim,0,weights,wlen,border,cval,count,workers);
        return {};
    }
    if(count<=1024)return filter_uniform_small(input,output,dims,ndim,weights,wlen,border,cval,count,workers);
    std::unique_ptr<Output[]> heap_ws(new Output[count]);
    filter_uniform_with_workspace(input,output,dims,ndim,weights,wlen,border,cval,count,workers,heap_ws.get());
    return {};
}
SLIMCV_GAUSSIAN_NOINLINE void prepare_integer_buffer(const void* input,double* destination,std::size_t count,
    PixelType source,bool preserve,int workers) {
#define PREPARE(tag,type) case PixelType::tag:prepare(static_cast<const type*>(input),destination,count,preserve,workers);break;
    switch(source) {
    case PixelType::boolean:prepare<std::uint8_t,true>(static_cast<const std::uint8_t*>(input),destination,count,preserve,workers);break;
    PREPARE(uint8,std::uint8_t) PREPARE(int8,std::int8_t) PREPARE(uint16,std::uint16_t) PREPARE(int16,std::int16_t)
    PREPARE(uint32,std::uint32_t) PREPARE(int32,std::int32_t) PREPARE(uint64,std::uint64_t) PREPARE(int64,std::int64_t)
    default:throw std::invalid_argument("unsupported Gaussian input");
    }
#undef PREPARE
}
SLIMCV_GAUSSIAN_NOINLINE ConversionInfo gaussian_nd_uniform_integer(
    const void* input,void* output,PixelType source,PixelType target,
    const std::size_t* dims,std::size_t ndim,const double* weights,std::size_t wlen,
    GaussianBorder border,double cval,bool preserve,bool has_passes,std::size_t count,int workers) {
    const bool direct_out=!has_passes && target==PixelType::float64;
    if(direct_out) {
        prepare_integer_buffer(input,static_cast<double*>(output),count,source,preserve,workers);
        return {};
    }
    if(has_passes && target==PixelType::float64 && ndim>=2 && (ndim%2)==0) {
        auto* out_f64=static_cast<double*>(output);
        prepare_integer_buffer(input,out_f64,count,source,preserve,workers);
        return filter_uniform(static_cast<const double*>(out_f64),out_f64,PixelType::float64,target,dims,ndim,weights,wlen,border,cval,count,workers);
    }
    alignas(32) double stack_prep[1024];
    std::unique_ptr<double[]> heap_prep;
    double* destination=stack_prep;
    if(count>1024) {
        heap_prep.reset(new double[count]);
        destination=heap_prep.get();
    }
    prepare_integer_buffer(input,destination,count,source,preserve,workers);
    if(target==PixelType::float32)
        return filter_uniform(static_cast<const double*>(destination),static_cast<float*>(output),PixelType::float64,target,dims,ndim,weights,wlen,border,cval,count,workers);
    return filter_uniform(static_cast<const double*>(destination),static_cast<double*>(output),PixelType::float64,target,dims,ndim,weights,wlen,border,cval,count,workers);
}
template<class Input,class Output> ConversionInfo filter(const Input* input,Output* output,PixelType source,PixelType target,
    const std::vector<std::size_t>& shape,const std::vector<GaussianPass>& passes,std::size_t count,int workers,
    Output* workspace=nullptr) {
    if(passes.empty())return convert_into(input,output,count,source,target);
    std::unique_ptr<Output[]> temporary(!workspace && passes.size()>1 ? new Output[count] : nullptr);
    if(!workspace)workspace=temporary.get();
    detail::run_pass_chain(input,output,workspace,passes.size(),[&](std::size_t index,const auto* current,Output* destination) {
        convolve(current,destination,shape,passes[index],count,workers);
        return true;
    });
    return {};
}
}
ConversionInfo gaussian_nd_into(const void* input,void* output,PixelType source,PixelType target,
    const std::vector<std::size_t>& shape,const std::vector<GaussianPass>& passes,bool preserve) {
    if(target!=PixelType::float32 && target!=PixelType::float64)throw std::invalid_argument("floating Gaussian output required");
    const auto count=elements(shape,std::max(sizeof(double),std::max(pixel_size(source),pixel_size(target))));
    for(const auto& pass:passes) {
        if(pass.axis>=shape.size() || pass.weights.empty() || pass.weights.size()%2==0 || int(pass.border)<0 || int(pass.border)>4)
            throw std::invalid_argument("invalid Gaussian pass");
        for(std::size_t j=0;j<pass.weights.size()/2;++j)
            if(std::abs(pass.weights[j]-pass.weights[pass.weights.size()-1-j])>std::numeric_limits<double>::epsilon())
                throw std::invalid_argument("symmetric Gaussian coefficients required");
    }
    if(!count)return {};
    if(!input || !output)throw std::invalid_argument("nonnull Gaussian storage required");
    const auto workers=detail::active_workers(count);
    std::unique_ptr<double[]> prepared;
    if(source!=PixelType::float32 && source!=PixelType::float64) {
        if(!passes.empty() || target!=PixelType::float64)prepared.reset(new double[count]);
        auto* destination=prepared ? prepared.get() : static_cast<double*>(output);
#define PREPARE(tag,type) case PixelType::tag:prepare(static_cast<const type*>(input),destination,count,preserve,workers);break;
        switch(source) {
        case PixelType::boolean:prepare<std::uint8_t,true>(static_cast<const std::uint8_t*>(input),destination,count,preserve,workers);break;
        PREPARE(uint8,std::uint8_t) PREPARE(int8,std::int8_t) PREPARE(uint16,std::uint16_t) PREPARE(int16,std::int16_t)
        PREPARE(uint32,std::uint32_t) PREPARE(int32,std::int32_t) PREPARE(uint64,std::uint64_t) PREPARE(int64,std::int64_t)
        default:throw std::invalid_argument("unsupported Gaussian input");
        }
#undef PREPARE
        if(!prepared)return {};
        input=prepared.get();source=PixelType::float64;
    }
    if(source==PixelType::float32) {
        if(target==PixelType::float32)return filter(static_cast<const float*>(input),static_cast<float*>(output),source,target,shape,passes,count,workers);
        return filter(static_cast<const float*>(input),static_cast<double*>(output),source,target,shape,passes,count,workers);
    }
    if(target==PixelType::float32)return filter(static_cast<const double*>(input),static_cast<float*>(output),source,target,shape,passes,count,workers);
    return filter(static_cast<const double*>(input),static_cast<double*>(output),source,target,shape,passes,count,workers);
}
ConversionInfo gaussian_nd_uniform_into(const void* input,void* output,PixelType source,PixelType target,
    const std::size_t* dims,std::size_t ndim,const double* weights,std::size_t wlen,
    GaussianBorder border,double cval,bool preserve) {
    if(target!=PixelType::float32 && target!=PixelType::float64)throw std::invalid_argument("floating Gaussian output required");
    const auto count=elements(dims,ndim,std::max(sizeof(double),std::max(pixel_size(source),pixel_size(target))));
    const bool has_passes=ndim>0 && wlen>0;
    if(has_passes) {
        if(!weights || wlen%2==0 || int(border)<0 || int(border)>4)
            throw std::invalid_argument("invalid Gaussian pass");
        for(std::size_t j=0;j<wlen/2;++j)
            if(std::abs(weights[j]-weights[wlen-1-j])>std::numeric_limits<double>::epsilon())
                throw std::invalid_argument("symmetric Gaussian coefficients required");
    }
    if(!count)return {};
    if(!input || !output)throw std::invalid_argument("nonnull Gaussian storage required");
    const auto workers=detail::active_workers(count);
    if(source!=PixelType::float32 && source!=PixelType::float64) {
        return gaussian_nd_uniform_integer(input,output,source,target,dims,ndim,weights,wlen,border,cval,preserve,has_passes,count,workers);
    }
    if(source==PixelType::float32) {
        if(target==PixelType::float32)return filter_uniform(static_cast<const float*>(input),static_cast<float*>(output),source,target,dims,ndim,weights,wlen,border,cval,count,workers);
        return filter_uniform(static_cast<const float*>(input),static_cast<double*>(output),source,target,dims,ndim,weights,wlen,border,cval,count,workers);
    }
    if(target==PixelType::float32)return filter_uniform(static_cast<const double*>(input),static_cast<float*>(output),source,target,dims,ndim,weights,wlen,border,cval,count,workers);
    return filter_uniform(static_cast<const double*>(input),static_cast<double*>(output),source,target,dims,ndim,weights,wlen,border,cval,count,workers);
}
namespace detail {
// Internal same-type path for generated, validated flow passes and disjoint buffers.
template<class T>
void gaussian_nd_with_workspace(const T* input,T* output,T* workspace,
    const std::vector<std::size_t>& shape,const std::vector<GaussianPass>& passes) {
    constexpr auto type=std::is_same_v<T,float> ? PixelType::float32 : PixelType::float64;
    const auto count=elements(shape,sizeof(double));
    filter(input,output,type,type,shape,passes,count,active_workers(count),workspace);
}
template void gaussian_nd_with_workspace(const float*,float*,float*,
    const std::vector<std::size_t>&,const std::vector<GaussianPass>&);
template void gaussian_nd_with_workspace(const double*,double*,double*,
    const std::vector<std::size_t>&,const std::vector<GaussianPass>&);

void gaussian_raw_into(const void* input,void* output,PixelType type,
                       const std::vector<std::size_t>& shape,const std::vector<GaussianPass>& passes) {
    if(type==PixelType::float32 || type==PixelType::float64) {
        gaussian_nd_into(input,output,type,type,shape,passes,true);return;
    }
    if(type==PixelType::boolean)throw std::invalid_argument("boolean raw Gaussian is not supported");
    const auto count=elements(shape,sizeof(double));
    for(const auto& pass:passes) {
        if(pass.axis>=shape.size() || pass.weights.empty() || pass.weights.size()%2==0 || int(pass.border)<0 || int(pass.border)>4)
            throw std::invalid_argument("invalid Gaussian pass");
        for(std::size_t j=0;j<pass.weights.size()/2;++j)
            if(std::abs(pass.weights[j]-pass.weights[pass.weights.size()-1-j])>std::numeric_limits<double>::epsilon())
                throw std::invalid_argument("symmetric Gaussian coefficients required");
    }
    if(!count)return;
    if(!input || !output || input==output)throw std::invalid_argument("disjoint nonnull raw Gaussian storage required");
    if(passes.empty()) {
        std::memcpy(output,input,count*pixel_size(type));
        return;
    }
    const auto workers=active_workers(count);
    switch(type) {
        #define RAW(tag,T) case PixelType::tag:filter(static_cast<const T*>(input),static_cast<T*>(output),type,type,shape,passes,count,workers);break;
        RAW(uint8,std::uint8_t) RAW(int8,std::int8_t) RAW(uint16,std::uint16_t) RAW(int16,std::int16_t)
        RAW(uint32,std::uint32_t) RAW(int32,std::int32_t) RAW(uint64,std::uint64_t) RAW(int64,std::int64_t)
        #undef RAW
        default:throw std::invalid_argument("unsupported raw Gaussian type");
    }
}
} // namespace detail
namespace {
template<class T> void difference(const T* first,const T* second,T* output,std::size_t count) {
#ifdef SLIMCV_AVX2
    const bool vectorized=has_avx2();
#endif
    detail::partition(count,detail::active_workers(count),[&](std::size_t begin,std::size_t end,auto) {
#ifdef SLIMCV_AVX2
        if(vectorized)begin+=simd::gaussian_difference(first+begin,second+begin,output+begin,end-begin,std::is_same_v<T,float>);
#endif
        for(auto i=begin;i<end;++i)output[i]=T(first[i]-second[i]);
    });
}
template<class Input,class Output> void sharpen(const Input* image,const Input* blur,Output* output,std::size_t count,
    double amount,bool wide,bool clip,double lower) {
#ifdef SLIMCV_AVX2
    const bool vectorized=has_avx2();
#endif
    detail::partition(count,detail::active_workers(count),[&](std::size_t begin,std::size_t end,auto) {
#ifdef SLIMCV_AVX2
        if(vectorized)begin+=simd::gaussian_unsharp(image+begin,blur+begin,output+begin,end-begin,
            std::is_same_v<Input,float>,std::is_same_v<Output,float>,amount,wide,clip,lower);
#endif
        for(auto i=begin;i<end;++i) {
            const Input delta=Input(image[i]-blur[i]);
            if(wide || std::is_same_v<Input,double>) {
                double value=double(image[i])+double(delta)*amount;
                if(clip)value=value<lower ? lower : value>1. ? 1. : value;
                output[i]=Output(value);
            } else {
                Input value=Input(image[i]+Input(delta*Input(amount)));
                if(clip)value=value<Input(lower) ? Input(lower) : value>Input(1) ? Input(1) : value;
                output[i]=Output(value);
            }
        }
    });
}
}
void gaussian_difference_into(const void* first,const void* second,void* output,std::size_t count,PixelType type) {
    if(type!=PixelType::float32 && type!=PixelType::float64)throw std::invalid_argument("floating difference buffers required");
    if(count>std::size_t(std::numeric_limits<std::ptrdiff_t>::max())/pixel_size(type))throw std::overflow_error("difference size overflow");
    if(!count)return;
    if(!first || !second || !output)throw std::invalid_argument("nonnull difference storage required");
    if(type==PixelType::float32)difference(static_cast<const float*>(first),static_cast<const float*>(second),static_cast<float*>(output),count);
    else difference(static_cast<const double*>(first),static_cast<const double*>(second),static_cast<double*>(output),count);
}
void gaussian_unsharp_into(const void* image,const void* blur,void* output,std::size_t count,PixelType source,PixelType target,
    double amount,bool wide,bool clip,double lower) {
    if((source!=PixelType::float32 && source!=PixelType::float64) || (target!=PixelType::float32 && target!=PixelType::float64))throw std::invalid_argument("floating unsharp buffers required");
    if(count>std::size_t(std::numeric_limits<std::ptrdiff_t>::max())/std::max(pixel_size(source),pixel_size(target)))throw std::overflow_error("unsharp size overflow");
    if(!count)return;
    if(!image || !blur || !output)throw std::invalid_argument("nonnull unsharp storage required");
    if(source==PixelType::float32) {
        if(target==PixelType::float32)sharpen(static_cast<const float*>(image),static_cast<const float*>(blur),static_cast<float*>(output),count,amount,wide,clip,lower);
        else sharpen(static_cast<const float*>(image),static_cast<const float*>(blur),static_cast<double*>(output),count,amount,wide,clip,lower);
    } else {
        if(target==PixelType::float32)sharpen(static_cast<const double*>(image),static_cast<const double*>(blur),static_cast<float*>(output),count,amount,wide,clip,lower);
        else sharpen(static_cast<const double*>(image),static_cast<const double*>(blur),static_cast<double*>(output),count,amount,wide,clip,lower);
    }
}

}
