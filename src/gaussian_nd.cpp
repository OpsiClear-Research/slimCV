#include "slimcv/gaussian_nd.hpp"
#include "slimcv/pipeline_resources.hpp"
#include "checked_math.hpp"
#include "compare_images.hpp"
#include "gaussian_volume.hpp"
#include "separable_stencil.hpp"
#include "slimcv/runtime.hpp"
#include "execution.hpp"
#include "pipeline_fp.hpp"
#include "simd.hpp"
#include "simd_gaussian_nd_avx2.hpp"
#include "resize_gaussian.hpp"
#include "resize_cast.hpp"
#include <algorithm>
#include <atomic>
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
    GaussianBorder border_mode,double cval,std::size_t count,int workers,std::size_t offset=0) {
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
        begin+=offset;
        end+=offset;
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
    std::size_t count,int workers,Output* workspace,std::size_t offset=0,std::size_t trailing=0) {
    detail::run_pass_chain(input,output,workspace,ndim-trailing,[&](std::size_t axis,const auto* current,Output* destination) {
        convolve_impl(current,destination,dims,ndim,axis,weights,wlen,border,cval,count,workers,offset);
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
    // The prepared volume is disjoint from the result; it needs no second
    // full-size temporary for the spatial passes.
    if(ndim==3 && has_passes && pipeline::resource::active() &&
       detail::gaussian_volume_into(destination,static_cast<double*>(output),dims,weights,wlen,border,cval,workers))
        return {};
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

constexpr std::size_t volume_max_radius=64;
struct VolumeLayout {
    std::size_t across,lines,rows,planes,padded,worker_stride;
    int workers;
};

// Roll a small batch of new rows through each Z ring, retaining the 2r
// rows still needed by Y. Share source taps between adjacent planes only
// when both rings fit within the space of one plane and the worker budget.
VolumeLayout volume_layout(const std::size_t* dims,std::size_t radius,std::size_t bytes,int requested,
                           GaussianBorder border=GaussianBorder::nearest,bool vectorized=false) noexcept {
    const auto depth=dims[0],height=dims[1],width=dims[2];
    if(!radius || radius>volume_max_radius || height*width<4)return {};
    const auto target=128*1024/bytes;
    const auto min_rows=std::min(height,4*radius);
    const auto max_cols=std::max(4*radius,target/std::min(height,4*radius+1));
    const auto across=1+(width-1)/max_cols;
    const auto cols=1+(width-1)/across;
    const auto pitch=cols+(across>1 ? 2*radius : 0);
    const auto lines=depth*across*height;
    const auto work_cap=std::max<std::size_t>(1,depth*height*width/(16*1024));
    const auto team=std::min({std::size_t(requested),lines/min_rows,work_cap});
    // A wrapped strip can revisit its first 2r rows at the opposite face.
    const auto refill=std::max<std::size_t>(border==GaussianBorder::wrap ? 2*radius+2 : 2,16*1024/bytes/pitch);
    const auto rows=std::min({height,1+(lines-1)/team+2*radius,2*radius+refill});
    const std::size_t planes=vectorized && across==1 && depth/team>=2 &&
                             2*rows<=height && 2*rows*pitch<=target ? 2 : 1;
    const std::size_t padded=vectorized && height>1 && pitch>=4 ? 2 : 1;
    const auto alignment=64/bytes;
    const auto stride=(planes*rows*pitch+padded*(cols+2*radius)+alignment-1)/alignment*alignment;
    return {across,lines,rows,planes,padded,stride,int(team)};
}

// Only the virtual coordinates outside each axis need mapping. The compiled
// tables are independent of precision, coefficients, cval and worker count.
struct VolumeBorders {
    std::size_t shape[3],radius;
    GaussianBorder border;
    std::vector<std::ptrdiff_t> halo;

    VolumeBorders(const std::size_t* dims,std::size_t r,GaussianBorder mode)
        :shape{dims[0],dims[1],dims[2]},radius(r),border(mode),halo(6*r) {
        for(std::size_t axis=0;axis<3;++axis) {
            auto* edge=halo.data()+axis*2*r;
            detail::fill_border_map({edge,r},-std::ptrdiff_t(r),shape[axis],mode);
            detail::fill_border_map({edge+r,r},std::ptrdiff_t(shape[axis]),shape[axis],mode);
        }
    }
    // Coordinates are biased by radius so the leftmost virtual tap is zero.
    std::ptrdiff_t map(std::size_t axis,std::size_t coordinate) const noexcept {
        if(coordinate<radius)return halo[axis*2*radius+coordinate];
        if(coordinate-radius<shape[axis])return std::ptrdiff_t(coordinate-radius);
        return halo[axis*2*radius+coordinate-shape[axis]];
    }
};

template<class T> struct VolumeWindow {
    // The first window uses (left, right+1); the next uses (left+1, right).
    const void* left[volume_max_radius+1];
    const void* right[volume_max_radius+1];

    void linear(const T* center,std::size_t radius,std::size_t stride,bool paired=false) {
        for(std::size_t j=0;j<radius;++j) {
            const auto offset=(radius-j)*stride;
            left[j]=center-offset;
            right[j+1]=center+offset;
        }
        if(paired) {
            left[radius]=center;
            right[0]=center+(radius+1)*stride;
        }
    }
    template<class F> void mapped(std::size_t center,std::size_t radius,F sample,bool paired=false) {
        for(std::size_t j=0;j<radius;++j) {
            left[j]=sample(center+j);
            right[j+1]=sample(center+2*radius-j);
        }
        if(paired) {
            left[radius]=sample(center+radius);
            right[0]=sample(center+2*radius+1);
        }
    }

    void convolve(const T* center,T* destination,std::size_t count,std::size_t r,
                  const double* weights,double cval,[[maybe_unused]] bool vectorized,
                  [[maybe_unused]] bool interior,T* adjacent=nullptr) const {
        std::size_t done=0;
#ifdef SLIMCV_AVX2
        constexpr bool single=std::is_same_v<T,float>;
        if(vectorized) {
            if(adjacent)done=simd::gaussian_rows_pair(left,right,destination,adjacent,count,r,weights,single);
            else done=simd::gaussian_rows(left,right+1,center,destination,count,
                r,weights,weights[r],cval,single,single,interior);
        }
#endif
        const auto tail=[&](const T* src,T* dst,const void* const* lo,const void* const* hi) {
            for(auto i=done;i<count;++i) {
                const auto value=[&](const void* p) {return p ? double(static_cast<const T*>(p)[i]) : cval;};
                const auto pair=[&](std::size_t j) {return std::pair{value(lo[j]),value(hi[j])};};
                dst[i]=T(detail::folded_point(double(src[i]),weights[r],weights,r,pair));
            }
        };
        tail(center,destination,left,right+1);
        if(adjacent)tail(static_cast<const T*>(right[r]),adjacent,left+1,right);
    }
};

// Round Y to the pixel type in a padded row. X then sees a single linear
// window, including on short rows and at reflected or overlapping edges.
template<class T> struct TensorRows {
    static constexpr std::size_t capacity=512;
    const std::size_t height,width,r,across;
    const double* weights;
    const bool vectorized=has_avx2();
    std::ptrdiff_t y_edge[2*volume_max_radius],x_edge[2*volume_max_radius];

    TensorRows(std::size_t h,std::size_t w,std::size_t radius,const double* kernel,GaussianBorder border)
        :height(h),width(w),r(radius),across(1+(w-1)/capacity),weights(kernel) {
        const auto edges=[&](std::ptrdiff_t* map,std::size_t length) {
            detail::fill_border_map({map,r},-std::ptrdiff_t(r),length,border);
            detail::fill_border_map({map+r,r},std::ptrdiff_t(length),length,border);
        };
        edges(y_edge,height);
        edges(x_edge,width);
    }

    // Pair only within one image. Adjacent nine-tap windows share eight
    // widened rows, but each Y result still rounds to T before its X pass.
    template<bool Pair=false>
    bool run(const T* input,T* output,std::size_t rows,int workers) const {
        constexpr std::size_t step=Pair ? 2 : 1,pitch=capacity+2*volume_max_radius;
        const auto jobs=(rows+Pair)/step;
        std::atomic<bool> accepted{true};
        // A split strip is at least half a row buffer wide, so all internal
        // halos come directly from the same contiguous Y convolution.
        const auto base=width/across,extra=width%across;
        detail::partition(jobs*across,workers,[&](auto begin,auto end,auto) {
            if constexpr(Pair) {
                if(!pipeline::resource::standard_fp()) {
                    accepted.store(false,std::memory_order_relaxed);
                    return;
                }
            }
            alignas(64) T padded[step*pitch];
            auto* first=padded+volume_max_radius;
            VolumeWindow<T> vertical,horizontal[step];
            for(std::size_t i=0;i<step;++i)horizontal[i].linear(first+i*pitch,r,1);
            auto tile=begin%across,line=begin/across*step,y=line%height;
            for(;begin<end;++begin) {
                const bool paired=Pair && line+1<rows;
                const auto x=tile*base+std::min(tile,extra),cols=base+(tile<extra);
                const auto left=tile ? r : 0,right=tile+1<across ? r : 0;
                const auto* center=input+line*width+x-left;
                if(y>=r && y+r+paired<height)vertical.linear(center,r,width,paired);
                else vertical.mapped(y,r,[&](std::size_t coord) {
                    const auto index=coord<r ? std::size_t(y_edge[coord]) :
                        coord<height+r ? coord-r : std::size_t(y_edge[coord-height]);
                    return center-y*width+index*width;
                },paired);
                vertical.convolve(center,first-left,left+cols+right,r,weights,0.,vectorized,true,
                                  paired ? first+pitch-left : nullptr);
                for(std::size_t i=0;i<=std::size_t(paired);++i) {
                    auto* row=first+i*pitch;
                    if(!left)for(std::size_t j=0;j<r;++j)(row-r)[j]=row[x_edge[j]];
                    if(!right)for(std::size_t j=0;j<r;++j)row[cols+j]=row[std::size_t(x_edge[r+j])-x];
                    auto* dst=output+(line+i)*width+x;
                    horizontal[i].convolve(row,dst,cols,r,weights,0.,vectorized,true);
                    // Reordered SIMD lanes can select different NaN payloads.
                    // Every tap participates, so a nonfinite input or Y result
                    // reaches X. Check the hot output, not a serial input scan.
                    if constexpr(Pair) {
                        // Integer exponent tests (also in the tail) don't raise
                        // a denormal-operand flag on exact subnormal results.
                        constexpr auto type=std::is_same_v<T,float> ? PixelType::float32 : PixelType::float64;
                        if(!simd::compare_finite(dst,cols,type)) {
                            accepted.store(false,std::memory_order_relaxed);
                            return;
                        }
                    }
                }
                if(++tile==across) {
                    tile=0;
                    line+=step;
                    y+=step;
                    if(y>=height)y=0;
                }
            }
        });
        if constexpr(Pair)return accepted.load(std::memory_order_relaxed);
        return true;
    }
};

template<class T> struct VolumeFilter {
    const T* input;
    T* output;
    const VolumeBorders& plan;
    const VolumeLayout& layout;
    const double* weights;
    double cval;
    bool vectorized;

    void span(const VolumeWindow<T>& taps,const T* center,T* destination,
              std::size_t count,bool interior,T* adjacent=nullptr) const {
        taps.convolve(center,destination,count,plan.radius,weights,cval,vectorized,interior,adjacent);
    }

    void strip(std::size_t z,std::size_t tile,std::size_t y,std::size_t stop,bool paired_z,T* scratch) const {
        const auto& [depth,height,width]=plan.shape;
        const auto r=plan.radius,plane=height*width;
        const bool wrap=plan.border==GaussianBorder::wrap;
        const bool constant=plan.border==GaussianBorder::constant;
        const auto base=width/layout.across,extra=width%layout.across;
        const auto x0=tile*base+std::min(tile,extra),cols=base+(tile<extra);
        const bool split_wrap=wrap && layout.across>1;
        const auto left=(x0 || split_wrap) ? r : 0;
        const auto right=(x0+cols<width || split_wrap) ? r : 0;
        const auto pitch=left+cols+right;
        const auto origin=x0<left ? width-left : x0-left;
        const auto contiguous=std::min(pitch,width-origin);
        const auto ring_size=layout.rows*pitch,row_stride=cols+2*r;
        auto* padded=scratch+layout.planes*ring_size+r;

        VolumeWindow<T> axial,horizontal[2];
        const bool z_inside=z>=r && z+r+paired_z<depth;
        const auto load=[&](std::size_t offset,T* dst,std::size_t count) {
            const auto* center=input+z*plane+offset;
            if(z_inside)axial.linear(center,r,plane,paired_z);
            else axial.mapped(z,r,[&](std::size_t coord) {
                const auto index=plan.map(0,coord);
                return index<0 ? nullptr : input+std::size_t(index)*plane+offset;
            },paired_z);
            span(axial,center,dst,count,z_inside,paired_z ? dst+ring_size : nullptr);
        };

        // Constant padding is a double even for float32 data. Evaluate only
        // those X edge pixels separately rather than rounding cval to T.
        const auto x_begin=constant && !left ? std::min(r,cols) : 0;
        const auto x_end=constant && !right ? std::max(x_begin,cols-std::min(r,cols)) : cols;
        if(x_begin<x_end)for(std::size_t i=0;i<layout.padded;++i)
            horizontal[i].linear(padded+i*row_stride+x_begin,r,1);
        const auto finish=[&](std::size_t i,T* dst) {
            auto* row=padded+i*row_stride;
            if(!constant) {
                if(!left)for(std::size_t j=0;j<r;++j)(row-r)[j]=row[plan.map(2,j)];
                if(!right)for(std::size_t j=0;j<r;++j)row[cols+j]=row[std::size_t(plan.map(2,width+r+j))-x0];
            } else {
                const auto boundary=[&](std::size_t x) {
                    const auto pair=[&](std::size_t j) {
                        const auto d=r-j;
                        return std::pair{x+left<d ? cval : double((row-d)[x]),
                                         x+d>=cols+right ? cval : double(row[x+d])};
                    };
                    dst[x]=T(detail::folded_point(double(row[x]),weights[r],weights,r,pair));
                };
                for(std::size_t x=0;x<x_begin;++x)boundary(x);
                for(auto x=x_end;x<cols;++x)boundary(x);
            }
            if(x_begin<x_end)span(horizontal[i],row+x_begin,dst+x_begin,x_end-x_begin,true);
        };

        // A wrapped traversal longer than the physical height repeats its
        // prefix. Pin just that prefix, so no Z row is filtered twice.
        const bool whole_wrap=wrap && layout.rows==height && stop-y+2*r>=height;
        const bool wrap_rows=wrap && !whole_wrap;
        const auto pinned=wrap_rows && stop-y+2*r>height ? stop-y+2*r-height : 0;
        const auto capacity=layout.rows-pinned;
        const auto first=whole_wrap ? r : wrap_rows ? y : std::max(y,r);
        const auto limit=whole_wrap ? height+r : wrap_rows ? stop+2*r-pinned : std::min(height,stop+r)+r;
        const auto slot=[&](std::size_t coord) {
            auto pos=coord-first;
            if(pinned && pos>=height)pos-=height;
            return pos<layout.rows ? pos : pinned+(pos-layout.rows)%capacity;
        };
        auto next=first;
        while(y<stop) {
            const auto through=std::min(limit,(wrap_rows ? y : std::max(y,r))+capacity);
            while(next<through) {
                const auto start=slot(next),source_y=std::size_t(plan.map(1,next));
                const auto n=std::min({through-next,layout.rows-start,height-source_y});
                auto* dst=scratch+start*pitch;
                if(layout.across==1)load(source_y*width,dst,n*width);
                else for(std::size_t k=0;k<n;++k) {
                    const auto offset=(source_y+k)*width;
                    load(offset+origin,dst,contiguous);
                    if(contiguous<pitch)load(offset,dst+contiguous,pitch-contiguous);
                    dst+=pitch;
                }
                next+=n;
            }
            // The next fill replaces only rows whose last Y consumer ran.
            const auto end=next==limit ? stop : next-2*r;
            for(std::size_t p=0;p<=std::size_t(paired_z);++p) {
                const auto* ring=scratch+p*ring_size;
                auto* base_out=output+(z+p)*plane+x0;
                for(auto line=y;line<end;) {
                    const bool paired_y=layout.padded==2 && line+1<end &&
                                        (!constant || (line>=r && line+r+1<height));
                    const auto index=slot(line+r);
                    const auto* center=ring+index*pitch;
                    const bool edge=!wrap_rows && (line<r || line+r+paired_y>=height);
                    // The last refill may stop mid-ring: its successor is
                    // the pinned prefix, not the next physical slot.
                    const bool linear=!edge && index>=pinned+r && index+r+paired_y<layout.rows &&
                                      (!pinned || line+2*r+paired_y<limit);
                    if(linear)axial.linear(center,r,pitch,paired_y);
                    else axial.mapped(line,r,[&](std::size_t coord) -> const T* {
                        if(edge) {
                            const auto mapped=plan.map(1,coord);
                            if(mapped<0)return nullptr;
                            coord=std::size_t(mapped)+r;
                        }
                        return ring+slot(coord)*pitch;
                    },paired_y);
                    span(axial,center,padded-left,pitch,linear,paired_y ? padded+row_stride-left : nullptr);
                    auto* dst=base_out+line*width;
                    finish(0,dst);
                    if(paired_y)finish(1,dst+width);
                    line+=1+paired_y;
                }
            }
            y=end;
        }
    }

    void run() const {
        std::size_t cells;
        if(!detail::try_multiply(layout.worker_stride,std::size_t(layout.workers),
            std::size_t(std::numeric_limits<std::ptrdiff_t>::max())/sizeof(T),cells))
            throw std::overflow_error("Gaussian volume workspace overflow");
        std::unique_ptr<T[]> workspace(new T[cells]);
        const auto height=plan.shape[1],r=plan.radius;
        detail::partition(layout.lines,layout.workers,[&](auto begin,auto end,auto id) {
            auto* scratch=workspace.get()+id*layout.worker_stride;
            while(begin<end) {
                const auto block=begin/height,y=begin%height,n=std::min(height-y,end-begin);
                const auto z=block/layout.across;
                // Never cross a team seam or feed a constant sentinel to
                // the paired kernel. Partial planes keep their own halos.
                const bool paired=layout.planes==2 && !y && end-begin>=2*height &&
                    (plan.border!=GaussianBorder::constant || (z>=r && z+r+1<plan.shape[0]));
                strip(z,block%layout.across,y,y+n,paired,scratch);
                begin+=paired ? 2*height : n;
            }
        });
    }
};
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
#ifdef SLIMCV_AVX2
    // Unlike the SDK's 2D image kernel, ND folds even the borders and tails.
    // Stream two padded rows instead of materializing the whole first pass.
    // A constant halo is double precision; a split wrap needs distant columns.
    if(ndim==2 && source==PixelType::float32 && target==source && wlen==9 && dims[1]>=64 &&
       border!=GaussianBorder::constant && (border!=GaussianBorder::wrap || dims[1]<=TensorRows<float>::capacity) &&
       has_avx2()) {
        // Pairing can bring another worker's halo onto the caller. If the
        // stream is rejected, only the generic traversal may add sticky flags.
        pipeline::fp::Environment entry;
        if(entry.save()) {
            const TensorRows<float> rows(dims[0],dims[1],wlen/2,weights,border);
            if(rows.run<true>(static_cast<const float*>(input),static_cast<float*>(output),dims[0],workers))return {};
            entry.restore();
        }
    }
#endif
    // Stay outside filter_uniform: integer preparation may reuse its output
    // as the source, whereas a streaming volume needs disjoint storage.
    if(ndim==3 && has_passes && source==target && pipeline::resource::active()) {
        const auto volume=[&](auto* dst) {
            using T=std::remove_pointer_t<decltype(dst)>;
            return detail::gaussian_volume_into(static_cast<const T*>(input),dst,dims,weights,wlen,border,cval,workers);
        };
        if(source==PixelType::float32 ? volume(static_cast<float*>(output)) : volume(static_cast<double*>(output)))return {};
    }
    if(source==PixelType::float32) {
        if(target==PixelType::float32)return filter_uniform(static_cast<const float*>(input),static_cast<float*>(output),source,target,dims,ndim,weights,wlen,border,cval,count,workers);
        return filter_uniform(static_cast<const float*>(input),static_cast<double*>(output),source,target,dims,ndim,weights,wlen,border,cval,count,workers);
    }
    if(target==PixelType::float32)return filter_uniform(static_cast<const double*>(input),static_cast<float*>(output),source,target,dims,ndim,weights,wlen,border,cval,count,workers);
    return filter_uniform(static_cast<const double*>(input),static_cast<double*>(output),source,target,dims,ndim,weights,wlen,border,cval,count,workers);
}
namespace detail {
int gaussian_volume_workers(const std::size_t* dims,std::size_t radius,
                            std::size_t pixel_bytes,int requested) noexcept {
    return volume_layout(dims,radius,pixel_bytes,requested).workers;
}

template<class T>
bool gaussian_volume_into(const T* input,T* output,const std::size_t* dims,const double* weights,
                          std::size_t wlen,GaussianBorder border,double cval,int workers) {
    const auto radius=wlen/2;
    const bool vectorized=has_avx2();
    const auto layout=volume_layout(dims,radius,sizeof(T),WorkerScope::constrain(workers),border,vectorized);
    if(!layout.workers)return false;
    const auto execute=[&](const VolumeBorders& plan) {
        VolumeFilter<T>{input,output,plan,layout,weights,cval,vectorized}.run();
    };
    namespace resource=pipeline::resource;
    if(!resource::active())execute(VolumeBorders(dims,radius,border));
    else {
        auto plan=resource::get<VolumeBorders>([&](const VolumeBorders& p) {
            return p.radius==radius && p.border==border && std::equal(dims,dims+3,p.shape);
        },[&] {return VolumeBorders(dims,radius,border);},[](const VolumeBorders& p) {
            return sizeof(p)+p.halo.capacity()*sizeof(std::ptrdiff_t);
        });
        execute(*plan);
    }
    return true;
}
template bool gaussian_volume_into(const float*,float*,const std::size_t*,const double*,std::size_t,GaussianBorder,double,int);
template bool gaussian_volume_into(const double*,double*,const std::size_t*,const double*,std::size_t,GaussianBorder,double,int);

template<class T>
void gaussian_uniform_workspace(const T* input,T* output,T* workspace,
                                std::span<const std::size_t> shape,const double* weights,
                                std::size_t wlen,GaussianBorder border,int workers) {
    const auto rank=shape.size(),height=shape[rank-2],width=shape.back(),radius=wlen/2;
    const auto stride=axis_layout(shape.data(),rank,0).second,count=shape.front()*stride;
    workers=WorkerScope::constrain(workers);
    const int pass_workers=count>=parallel_min ? workers : 1;
    if(radius>volume_max_radius || height*width==1) {
        filter_uniform_with_workspace(input,output,shape.data(),rank,weights,wlen,border,0.,
                                      count,pass_workers,workspace);
        return;
    }
    const TensorRows<T> rows(height,width,radius,weights,border);
    // The first pass reads the full input, but all later axes stay in their
    // leading slice. Small tensors can run the chain in one team without a
    // barrier per axis. Large tensors can split even a single wide slice.
    const auto team=pass_workers>1 ? 1 : int(std::min({std::size_t(workers),shape.front(),
                                                     std::max<std::size_t>(1,count/8192)}));
    partition(shape.front(),team,[&](auto begin,auto end,auto) {
        const auto first=begin*stride,n=(end-begin)*stride;
        // Leave the last two passes to the row filter, so the prefix must
        // finish in the workspace, not the final destination.
        filter_uniform_with_workspace(input,workspace,shape.data(),rank,weights,wlen,border,0.,
                                      n,pass_workers,output,first,2);
        rows.run(workspace+first,output+first,n/width,pass_workers);
    });
}
template void gaussian_uniform_workspace(const float*,float*,float*,std::span<const std::size_t>,
                                         const double*,std::size_t,GaussianBorder,int);
template void gaussian_uniform_workspace(const double*,double*,double*,std::span<const std::size_t>,
                                         const double*,std::size_t,GaussianBorder,int);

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
