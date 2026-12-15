// Grid coordinates and accumulation follow SciPy v1.18.1 ni_interpolation.c.
// Copyright (C) 2003-2005 Peter J. Verveer, SciPy Developers; BSD-3-Clause.
// See third_party/scipy-ndimage-LICENSE.txt. Axis plans, bounded per-worker
// scratch and SIMD traversal are implemented in this repository.
#include "resample_detail.hpp"
#include "execution.hpp"
#include "resize_cast.hpp"
#include "slimcv/pipeline_resources.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>

#ifdef SLIMCV_AVX2
namespace slimcv::simd {
std::size_t zoom_grid_sample_typed(const void*,void*,const detail::ZoomPlan&,
                                  std::size_t,std::size_t,PixelType,PixelType,std::ptrdiff_t*);
void zoom_separable_slice(const double* const*,const double*,int,double*,float*,std::size_t,double);
void zoom_separable_rows4(const double*,std::size_t,const std::ptrdiff_t*,const double*,int,
                          std::size_t,double*,float*,double);
}
#endif

namespace slimcv::detail {
namespace {
constexpr auto limit=std::size_t(std::numeric_limits<std::ptrdiff_t>::max())/sizeof(double);
std::size_t size(const std::vector<std::size_t>& shape) {
    std::size_t result=1;
    for(auto length:shape) {
        if(length>limit || (length && result>limit/length))
            throw std::overflow_error("zoom dimensions overflow");
        result*=length;
    }
    return result;
}
std::vector<std::size_t> strides(const std::vector<std::size_t>& shape) {
    std::vector<std::size_t> result(shape.size());std::size_t step=1;
    for(auto axis=shape.size();axis-->0;) {result[axis]=step;step*=shape[axis];}
    return result;
}
void validate_border(GaussianBorder border) {
    switch(border) {
        case GaussianBorder::reflect:case GaussianBorder::constant:
        case GaussianBorder::nearest:case GaussianBorder::mirror:
        case GaussianBorder::wrap:return;
    }
    throw std::invalid_argument("unsupported zoom boundary mode");
}
// Fractional-coordinate mapping preserves ndimage's reflection convention.
// Grid-constant coordinates stay unmodified; outside taps become cval.
double map_coordinate(double coordinate,std::ptrdiff_t length,GaussianBorder border) {
    if(border==GaussianBorder::constant)return coordinate;
    if(length<=1)return 0.;
    if(coordinate<0) {
        switch(border) {
            case GaussianBorder::mirror: {
                const auto period=2*length-2;
                coordinate=period*std::ptrdiff_t(-coordinate/period)+coordinate;
                return coordinate<=1-length ? coordinate+period : -coordinate;
            }
            case GaussianBorder::reflect: {
                const auto period=2*length;
                if(coordinate < -period)coordinate=period*std::ptrdiff_t(-coordinate/period)+coordinate;
                return coordinate < -length ? coordinate+period : (coordinate > -1e-15 ? 1e-15 : -coordinate)-1;
            }
            case GaussianBorder::wrap:
                return coordinate+length*(std::ptrdiff_t((-1-coordinate)/length)+1);
            case GaussianBorder::nearest:return 0.;
            default:break;
        }
    } else if(coordinate>length-1) {
        switch(border) {
            case GaussianBorder::mirror: {
                const auto period=2*length-2;
                coordinate-=period*std::ptrdiff_t(coordinate/period);
                return coordinate>=length ? period-coordinate : coordinate;
            }
            case GaussianBorder::reflect: {
                const auto period=2*length;
                coordinate-=period*std::ptrdiff_t(coordinate/period);
                return coordinate>=length ? period-coordinate-1 : coordinate;
            }
            case GaussianBorder::wrap:return coordinate-length*std::ptrdiff_t(coordinate/length);
            case GaussianBorder::nearest:return double(length-1);
            default:break;
        }
    }
    return coordinate;
}
struct ZoomGeometry {
    std::vector<std::vector<ZoomPoint>> axes;
    std::vector<std::size_t> output_strides;
    std::vector<std::uint8_t> footprint;
    std::size_t count=0,corners=1;
    int order=1;

    ZoomPlan view(double cval) const {
        return {axes,output_strides,footprint,count,corners,order,cval};
    }
};
struct CachedZoom {
    ZoomGeometry geometry;
    std::vector<std::size_t> input;
    std::size_t padding;
    GaussianBorder border;
};
// The sampler receives contiguous storage, including any spline padding.
// Shapes determine all element strides, independently of pixel type.
struct ZoomGrid {
    const std::vector<std::size_t>& input;
    const std::vector<std::size_t>& output;
    std::size_t input_count,output_count,padding;
    int order;
    GaussianBorder border;

    ZoomGeometry build() const;
    std::shared_ptr<const CachedZoom> cached() const;
};
ZoomGeometry ZoomGrid::build() const {
    ZoomGeometry plan;plan.count=output_count;plan.output_strides=strides(output);
    plan.order=order;plan.axes.resize(input.size());
    auto source_stride=input_count;
    const auto taps=std::size_t(order+1);
    for(std::size_t axis=0;axis<input.size();++axis) {
        if(plan.corners>limit/taps)throw std::overflow_error("zoom footprint overflow");
        plan.corners*=taps;
        source_stride/=input[axis];
        auto& points=plan.axes[axis];points.resize(output[axis]);
        const double scale=double(input[axis]-2*padding)/double(output[axis]);
        for(std::size_t i=0;i<points.size();++i) {
            double coordinate=(double(i)+.5)*scale-.5+double(padding);
            if(border!=GaussianBorder::constant && border!=GaussianBorder::nearest)
                coordinate=map_coordinate(coordinate,std::ptrdiff_t(input[axis]),border);
            auto& point=points[i];point.weights=spline_weights(coordinate,order);
            const auto start=std::ptrdiff_t(std::floor(coordinate+(order&1 ? 0. : .5)))-order/2;
            for(std::size_t tap=0;tap<taps;++tap) {
                auto index=start+std::ptrdiff_t(tap);
                if(border==GaussianBorder::constant && (index<0 || std::size_t(index)>=input[axis]))
                    point.offsets[tap]=-1;
                else {
                    index=std::ptrdiff_t(map_coordinate(double(index),std::ptrdiff_t(input[axis]),border));
                    point.offsets[tap]=index*std::ptrdiff_t(source_stride);
                }
            }
        }
    }
    if(plan.corners>limit/input.size())throw std::overflow_error("zoom footprint overflow");
    plan.footprint.resize(plan.corners*input.size());
    const auto rank=input.size();
    constexpr std::size_t incremental_threshold=16;
    if(plan.corners<=incremental_threshold) {
        for(std::size_t corner=0;corner<plan.corners;++corner) {
            auto remainder=corner;
            for(auto axis=rank;axis-->0;) {
                plan.footprint[corner*rank+axis]=std::uint8_t(remainder%taps);remainder/=taps;
            }
        }
    } else {
        // The last axis changes fastest, preserving the corner order used by
        // both the scalar accumulator and the SIMD row kernels.
        auto* digits=plan.footprint.data()+rank;
        for(std::size_t corner=1;corner<plan.corners;++corner,digits+=rank) {
            std::copy_n(digits-rank,rank,digits);
            for(auto axis=rank;axis-->0;) {
                if(++digits[axis]<taps)break;
                digits[axis]=0;
            }
        }
    }
    return plan;
}
std::shared_ptr<const CachedZoom> ZoomGrid::cached() const {
    namespace resource=pipeline::resource;
    if(!resource::active() || !resource::standard_fp())return {};

    // Bypass oversized tables before allocating a cache entry. The footprint
    // has rank * taps^rank bytes even when every output axis is short.
    auto remaining=resource::Store::max_bytes-sizeof(CachedZoom);
    std::size_t corners=1;
    const auto taps=std::size_t(order+1);
    for(auto length:output) {
        if(length>remaining/sizeof(ZoomPoint))return {};
        remaining-=length*sizeof(ZoomPoint);
        if(corners>remaining/taps)return {};
        corners*=taps;
    }
    const auto per_axis=sizeof(std::vector<ZoomPoint>)+2*sizeof(std::size_t)+corners;
    if(output.size()>remaining/per_axis)return {};

    return resource::get_fp<CachedZoom>([&](const CachedZoom& entry) {
        if(entry.geometry.order!=order || entry.border!=border ||
           entry.padding!=padding || entry.input!=input)return false;
        for(std::size_t axis=0;axis<output.size();++axis)
            if(entry.geometry.axes[axis].size()!=output[axis])return false;
        return true;
    },[&] {
        return CachedZoom{build(),input,padding,border};
    },[](const CachedZoom& entry) {
        const auto& g=entry.geometry;
        auto bytes=sizeof(entry)+(entry.input.capacity()+g.output_strides.capacity())*sizeof(std::size_t)
                  +g.axes.capacity()*sizeof(std::vector<ZoomPoint>)+g.footprint.capacity();
        for(const auto& points:g.axes)bytes+=points.capacity()*sizeof(ZoomPoint);
        return bytes;
    });
}
template<class Input> double sample(const Input* input,const ZoomPlan& plan,
              const ZoomPoint* const* points) {
    double total=0.;const auto rank=plan.axes.size();
    for(std::size_t corner=0;corner<plan.corners;++corner) {
        const auto* taps=plan.footprint.data()+corner*rank;
        std::ptrdiff_t index=0;bool outside=false;
        for(std::size_t axis=0;axis<rank;++axis) {
            const auto offset=points[axis]->offsets[taps[axis]];
            outside|=offset<0;
            // Never include a sentinel in a pointer offset or pointer sum.
            if(offset>=0)index+=offset;
        }
        double coefficient=outside ? plan.cval : double(input[index]);
        if(plan.order)for(std::size_t axis=0;axis<rank;++axis)
            coefficient*=points[axis]->weights[taps[axis]];
        total+=coefficient;
    }
    return total;
}
template<class Input> void pad_into(const Input* input,std::span<double> output,const std::vector<std::size_t>& shape,
              const std::vector<std::size_t>& padded,std::size_t padding,
              GaussianBorder border,double cval) {
    const auto source_strides=strides(shape),target_strides=strides(padded);
    const auto count=output.size();
    partition(count,active_workers(count),[&](std::size_t begin,std::size_t end,std::size_t) {
        for(auto i=begin;i<end;++i) {
            std::size_t index=0;bool outside=false;
            for(std::size_t axis=0;axis<shape.size();++axis) {
                const auto coordinate=std::ptrdiff_t((i/target_strides[axis])%padded[axis])-std::ptrdiff_t(padding);
                outside|=coordinate<0 || coordinate>=std::ptrdiff_t(shape[axis]);
                const auto clamped=std::size_t(std::clamp(coordinate,std::ptrdiff_t{0},std::ptrdiff_t(shape[axis]-1)));
                index+=clamped*source_strides[axis];
            }
            output[i]=outside && border==GaussianBorder::constant ? double(Input(cval)) : double(input[index]);
        }
    });
}
template<class Input,class Output,bool Boolean=false> void sample_into(const Input* input,Output* output,
                        PixelType source,PixelType target,const ZoomPlan& plan,const ZoomOptions& options) {
    const auto threads=active_workers(plan.count);
    const auto rank=plan.axes.size();
    const auto width=plan.axes.back().size();
    std::array<const ZoomPoint*,64> local;
    std::vector<const ZoomPoint*> scratch;
    if(threads>1 || rank>local.size())scratch.resize(std::size_t(threads)*rank);
    (void)source;(void)target;(void)options;
    #ifdef SLIMCV_AVX2
    const bool vectorized=options.allow_simd && has_avx2();
    const auto outer_corners=plan.corners/std::size_t(plan.order+1);
    std::vector<std::ptrdiff_t> row_offsets;
    if(vectorized && width>=2 && rank<=64 && outer_corners>128) {
        if(outer_corners>row_offsets.max_size()/std::size_t(threads))
            throw std::length_error("zoom row scratch exceeds addressable storage");
        row_offsets.resize(std::size_t(threads)*outer_corners);
    }
    #endif
    partition(plan.count,threads,[&](std::size_t begin,std::size_t end,std::size_t worker) {
        #ifdef SLIMCV_AVX2
        if(vectorized) {
            std::array<std::ptrdiff_t,128> local_offsets;
            auto* offsets=row_offsets.empty() ? local_offsets.data() : row_offsets.data()+worker*outer_corners;
            begin=simd::zoom_grid_sample_typed(input,output,plan,begin,end,source,target,offsets);
        }
        #endif
        auto* points=scratch.empty() ? local.data() : scratch.data()+worker*rank;
        for(auto column=begin%width;begin<end;column=0) {
            const auto row_end=begin+std::min(width-column,end-begin);
            for(std::size_t axis=0;axis+1<rank;++axis)
                points[axis]=&plan.axes[axis][(begin/plan.output_strides[axis])%plan.axes[axis].size()];
            for(;begin<row_end;++begin,++column) {
                points[rank-1]=&plan.axes.back()[column];
                output[begin]=resize_sample_cast<Output,Boolean>(sample(input,plan,points));
            }
        }
    });
}
struct AxisTable {
    std::vector<std::ptrdiff_t> indices;
    std::vector<double> weights;
};

AxisTable build_axis_table(std::size_t src_len,std::size_t dst_len,std::size_t padding,
                           int order,GaussianBorder border) {
    AxisTable table;
    table.indices.resize(dst_len*6);
    table.weights.resize(dst_len*6);
    const auto taps=std::size_t(order+1);
    const double scale=double(src_len-2*padding)/double(dst_len);
    for(std::size_t i=0;i<dst_len;++i) {
        double coordinate=(double(i)+.5)*scale-.5+double(padding);
        if(border!=GaussianBorder::constant && border!=GaussianBorder::nearest)
            coordinate=map_coordinate(coordinate,std::ptrdiff_t(src_len),border);
        const auto w=spline_weights(coordinate,order);
        std::copy_n(w.data(),6,table.weights.data()+i*6);
        const auto start=std::ptrdiff_t(std::floor(coordinate+(order&1 ? 0. : .5)))-order/2;
        for(std::size_t tap=0;tap<taps;++tap) {
            auto index=start+std::ptrdiff_t(tap);
            if(border==GaussianBorder::constant && (index<0 || std::size_t(index)>=src_len))
                table.indices[i*6+tap]=-1;
            else
                table.indices[i*6+tap]=std::ptrdiff_t(map_coordinate(double(index),std::ptrdiff_t(src_len),border));
        }
    }
    return table;
}

template<class DstType>
void resample_axis(const double* src,DstType* dst,std::size_t outer,std::size_t src_len,
                   std::size_t dst_len,std::size_t inner,const AxisTable& table,
                   int taps,double cval,[[maybe_unused]] bool allow_simd) {
    const auto total_work=outer*dst_len*inner*std::size_t(taps);
    const int workers=active_workers(total_work);
#ifdef SLIMCV_AVX2
    const bool vectorized=allow_simd && has_avx2();
#endif
    if(inner==1) {
        partition(outer,workers,[&](std::size_t begin,std::size_t end,std::size_t) {
            auto o=begin;
#ifdef SLIMCV_AVX2
            if(vectorized) {
                for(;o+4<=end;o+=4) {
                    if constexpr(std::is_same_v<DstType,double>)
                        simd::zoom_separable_rows4(src+o*src_len,src_len,table.indices.data(),
                            table.weights.data(),taps,dst_len,dst+o*dst_len,nullptr,cval);
                    else
                        simd::zoom_separable_rows4(src+o*src_len,src_len,table.indices.data(),
                            table.weights.data(),taps,dst_len,nullptr,dst+o*dst_len,cval);
                }
            }
#endif
            for(;o<end;++o) {
                const double* srow=src+o*src_len;
                DstType* drow=dst+o*dst_len;
                for(std::size_t i=0;i<dst_len;++i) {
                    const auto* idx=table.indices.data()+i*6;
                    const auto* w=table.weights.data()+i*6;
                    double total=0.;
                    for(int t=0;t<taps;++t) {
                        const auto k=idx[t];
                        total+=(k<0 ? cval : srow[k])*w[t];
                    }
                    drow[i]=static_cast<DstType>(total);
                }
            }
        });
        return;
    }
    const auto slices_count=outer*dst_len;
    partition(slices_count,workers,[&](std::size_t begin,std::size_t end,std::size_t) {
        for(auto work_idx=begin;work_idx<end;++work_idx) {
            const auto o=work_idx/dst_len,i=work_idx%dst_len;
            const auto* idx=table.indices.data()+i*6;
            const auto* w=table.weights.data()+i*6;
            const double* slices[6]{};
            for(int t=0;t<taps;++t)
                slices[t]=idx[t]<0 ? nullptr : src+(o*src_len+std::size_t(idx[t]))*inner;
            DstType* dst_slice=dst+work_idx*inner;
#ifdef SLIMCV_AVX2
            if(vectorized && inner>=4) {
                if constexpr(std::is_same_v<DstType,double>)
                    simd::zoom_separable_slice(slices,w,taps,dst_slice,nullptr,inner,cval);
                else
                    simd::zoom_separable_slice(slices,w,taps,nullptr,dst_slice,inner,cval);
                continue;
            }
#endif
            for(std::size_t u=0;u<inner;++u) {
                double total=0.;
                for(int t=0;t<taps;++t)total+=(slices[t] ? slices[t][u] : cval)*w[t];
                dst_slice[u]=static_cast<DstType>(total);
            }
        }
    });
}

template<class T>
void separable_zoom(std::vector<double>& coefficients,T* output,
                    const std::vector<std::size_t>& source_shape,
                    const std::vector<std::size_t>& output_shape,
                    std::size_t source_count,std::size_t padding,
                    const ZoomOptions& options) {
    const auto rank=source_shape.size();
    std::vector<std::size_t> axis_order(rank);
    for(std::size_t d=0;d<rank;++d)axis_order[d]=d;
    std::sort(axis_order.begin(),axis_order.end(),[&](std::size_t a,std::size_t b) {
        const double ra=double(output_shape[a])/double(source_shape[a]);
        const double rb=double(output_shape[b])/double(source_shape[b]);
        if(ra!=rb)return ra<rb;
        return a>b;
    });
    auto cur_shape=source_shape;
    auto cur_count=source_count;
    std::vector<double> scratch;
    const double* src_ptr=coefficients.data();
    const int taps=options.order+1;
    for(std::size_t pass=0;pass<rank;++pass) {
        const auto d=axis_order[pass];
        const auto src_len=cur_shape[d],dst_len=output_shape[d];
        std::size_t outer=1,inner=1;
        for(std::size_t j=0;j<d;++j)outer*=cur_shape[j];
        for(std::size_t j=d+1;j<rank;++j)inner*=cur_shape[j];
        auto next_shape=cur_shape;
        next_shape[d]=dst_len;
        const auto next_count=size(next_shape);
        const auto table=build_axis_table(src_len,dst_len,padding,options.order,options.border);
        if(pass+1==rank) {
            resample_axis<T>(src_ptr,output,outer,src_len,dst_len,inner,table,taps,options.cval,options.allow_simd);
        } else {
            double* dst_ptr=nullptr;
            if(src_ptr==coefficients.data()) {
                scratch.resize(next_count);
                dst_ptr=scratch.data();
            } else {
                coefficients.resize(next_count);
                dst_ptr=coefficients.data();
            }
            resample_axis<double>(src_ptr,dst_ptr,outer,src_len,dst_len,inner,table,taps,options.cval,options.allow_simd);
            src_ptr=dst_ptr;
        }
        cur_shape=std::move(next_shape);
        cur_count=next_count;
        (void)cur_count;
    }
}

template<class T,bool Boolean=false> void zoom(const T* input,T* output,PixelType type,
               const std::vector<std::size_t>& input_shape,
               const std::vector<std::size_t>& output_shape,const ZoomOptions& options) {
    if(input_shape.empty() || input_shape.size()!=output_shape.size())
        throw std::invalid_argument("matching nonzero zoom ranks required");
    if(options.order<0 || options.order>5)throw std::invalid_argument("spline order must be 0 through 5");
    if constexpr(!std::is_floating_point_v<T>) {
        if(options.order!=0)throw std::invalid_argument("integer zoom storage requires nearest interpolation");
    }
    validate_border(options.border);
    const auto input_count=size(input_shape),output_count=size(output_shape);
    if(options.identity_copy && input_shape!=output_shape)
        throw std::invalid_argument("identity zoom requires equal shapes");
    if(!output_count)return;
    if(!input_count || !input || !output)throw std::invalid_argument("nonnull nonempty zoom input/output required");
    if(options.identity_copy) {
        if(input!=output)std::memcpy(output,input,input_count*sizeof(T));
        return;
    }
    if(input==output)throw std::invalid_argument("zoom output must not alias input");
    const std::size_t padding=options.order>1 &&
        (options.border==GaussianBorder::nearest || options.border==GaussianBorder::constant) ? 12 : 0;
    std::vector<std::size_t> padded;
    if(padding) {
        padded=input_shape;
        for(auto& length:padded) {
            if(length>limit-2*padding)throw std::overflow_error("zoom padding overflow");
            length+=2*padding;
        }
    }
    const auto& source_shape=padding ? padded : input_shape;
    const auto source_count=padding ? size(padded) : input_count;
    std::vector<double> coefficients;
    if(options.order>1) {
        coefficients.resize(source_count);
        if(padding) {
            pad_into(input,coefficients,input_shape,source_shape,padding,options.border,options.cval);
        } else {
            // Promotion happens before the spline recurrence. The native
            // float32 pad constant above rounds in its original storage type.
            partition(input_count,active_workers(input_count),[&](std::size_t begin,std::size_t end,std::size_t) {
                for(auto i=begin;i<end;++i)coefficients[i]=double(input[i]);
            });
        }
        spline_filter_into(coefficients.data(),coefficients.data(),source_shape,options.order,
                           options.border,options.legacy_reflect,options.allow_simd);
        if constexpr(std::is_floating_point_v<T>) {
            if(input_shape.size()>=3) {
                separable_zoom<T>(coefficients,output,source_shape,output_shape,source_count,padding,options);
                return;
            }
        }
    }
    const ZoomGrid grid{source_shape,output_shape,source_count,output_count,padding,options.order,options.border};
    const auto apply=[&](const ZoomGeometry& geometry) {
        const auto plan=geometry.view(options.cval);
        if(options.order>1)sample_into<double,T,Boolean>(coefficients.data(),output,PixelType::float64,type,plan,options);
        else sample_into<T,T,Boolean>(input,output,type,type,plan,options);
    };
    if(auto cached=grid.cached())apply(cached->geometry);
    else apply(grid.build());
}
} // namespace
void zoom_typed_into(const void* input,void* output,PixelType type,
                     const std::vector<std::size_t>& shape,const std::vector<std::size_t>& target,
                     const ZoomOptions& options) {
    switch(type) {
        case PixelType::boolean:zoom<std::uint8_t,true>(static_cast<const std::uint8_t*>(input),static_cast<std::uint8_t*>(output),type,shape,target,options);break;
        #define ZOOM(tag,T) case PixelType::tag:zoom(static_cast<const T*>(input),static_cast<T*>(output),type,shape,target,options);break;
        ZOOM(uint8,std::uint8_t) ZOOM(int8,std::int8_t) ZOOM(uint16,std::uint16_t) ZOOM(int16,std::int16_t)
        ZOOM(uint32,std::uint32_t) ZOOM(int32,std::int32_t) ZOOM(uint64,std::uint64_t) ZOOM(int64,std::int64_t)
        ZOOM(float32,float) ZOOM(float64,double)
        #undef ZOOM
        default:throw std::invalid_argument("unsupported zoom storage type");
    }
}
void zoom_into(const double* input,double* output,const std::vector<std::size_t>& shape,
               const std::vector<std::size_t>& target,const ZoomOptions& options) {
    zoom_typed_into(input,output,PixelType::float64,shape,target,options);
}
} // namespace slimcv::detail

#include <cfenv>
#include <type_traits>

namespace slimcv::detail {
namespace {
template<class T>bool profile_finite(const T* input,std::size_t count,std::ptrdiff_t stride=1){
    if constexpr(std::is_floating_point_v<T>){
        using Word=std::conditional_t<sizeof(T)==4,std::uint32_t,std::uint64_t>;
        constexpr Word mask=sizeof(T)==4?Word(0x7f800000u):Word(UINT64_C(0x7ff0000000000000));
        for(std::size_t i=0;i<count;++i){Word bits;std::memcpy(&bits,input+std::ptrdiff_t(i)*stride,sizeof(T));if((bits&mask)==mask)return false;}
    }
    return true;
}
struct ProfileAxis {
    std::ptrdiff_t stride;
    bool reversed;
};
ProfileAxis profile_axis(std::ptrdiff_t stride,std::size_t extent,std::size_t& remaining){
    if(extent==1)return {0,false};
    const auto magnitude=stride<0 ? std::size_t(-(stride+1))+1 : std::size_t(stride);
    if(magnitude>remaining/(extent-1))throw std::overflow_error("profile stride extent overflow");
    remaining-=magnitude*(extent-1);
    return {std::ptrdiff_t(magnitude),stride<0};
}
bool profile_point(ZoomPoint& point,double coordinate,std::size_t length,
                   ProfileAxis axis,int order,GaussianBorder border){
    // Bound before floor/integer conversion; huge/unrepresentable source
    // coordinates are outside the assessed ordinary profile domain.
    const auto bound=double(std::numeric_limits<std::ptrdiff_t>::max()/4);
    if(!std::isfinite(coordinate)||coordinate<=-bound||coordinate>=bound)return false;
    if(border!=GaussianBorder::constant&&border!=GaussianBorder::nearest)
        coordinate=map_coordinate(coordinate,std::ptrdiff_t(length),border);
    const auto start=std::ptrdiff_t(std::floor(coordinate+(order?0.:.5)));
    if(order)point.weights=spline_weights(coordinate,order);
    for(int tap=0;tap<=order;++tap){
        auto index=start+tap;
        if(border==GaussianBorder::constant&&(index<0||std::size_t(index)>=length))point.offsets[tap]=-1;
        else{
            index=std::ptrdiff_t(map_coordinate(double(index),std::ptrdiff_t(length),border));
            if(axis.reversed)index=std::ptrdiff_t(length-1)-index;
            point.offsets[tap]=index*axis.stride;
        }
    }
    return true;
}
template<class T,bool Boolean=false>bool profile(const ProfileInput& input,const double* coordinates,
                std::size_t count,T* output,int order,GaussianBorder border,double cval,int workers,
                ProfileAxis row,ProfileAxis col){
    // Bias negative-stride views to their lowest address, keeping -1 free as
    // the constant-border sentinel in both the scalar and SIMD samplers.
    const auto bias=(row.reversed ? std::ptrdiff_t(input.height-1)*row.stride : 0)
                   +(col.reversed ? std::ptrdiff_t(input.width-1)*col.stride : 0);
    const auto* data=static_cast<const T*>(input.data)-bias;
    if constexpr(std::is_floating_point_v<T>){
        if((input.width==1||col.stride==1)&&(input.height==1||row.stride==std::ptrdiff_t(input.width))){
            if(!profile_finite(data,input.height*input.width))return false;
        } else {
            for(std::size_t i=0;i<input.height;++i)
                if(!profile_finite(data+std::ptrdiff_t(i)*row.stride,input.width,col.stride))return false;
        }
    }
    if(!std::isfinite(cval)||std::fegetround()!=FE_TONEAREST)return false;
    const int team=count>=parallel_min?workers:1;const bool vectorized=has_avx2();
    std::vector<ZoomGeometry> plans(static_cast<std::size_t>(team));
    std::vector<std::vector<const ZoomPoint*>> points(static_cast<std::size_t>(team),std::vector<const ZoomPoint*>(2));
    std::vector<unsigned char> refused(static_cast<std::size_t>(team),0);
    for(auto& plan:plans){
        plan.axes.assign(2,std::vector<ZoomPoint>(4));plan.output_strides={1,1};
        plan.count=4;plan.corners=order?4:1;plan.order=order;
        plan.footprint=order?std::vector<std::uint8_t>{0,0,0,1,1,0,1,1}:std::vector<std::uint8_t>{0,0};
    }
    partition(count,team,[&](auto begin,auto end,auto worker){
        std::fenv_t saved;if(std::feholdexcept(&saved)){refused[worker]=1;return;}
        auto& geometry=plans[worker];const auto plan=geometry.view(cval);
        auto& current=points[worker];bool accepted=std::fegetround()==FE_TONEAREST;
        for(auto i=begin;i<end&&accepted;){
            const auto lanes=std::min(std::size_t(4),end-i);
            for(std::size_t lane=0;lane<lanes;++lane){
                accepted&=profile_point(geometry.axes[0][lane],coordinates[i+lane],input.height,row,order,border);
                accepted&=profile_point(geometry.axes[1][lane],coordinates[count+i+lane],input.width,col,order,border);
            }
            if(!accepted)break;
            std::size_t done=0;
#ifdef SLIMCV_AVX2
            if(vectorized)done=simd::zoom_sample_typed(data,output+i,plan,0,lanes,input.type,input.type);
#else
            (void)vectorized;
#endif
            for(;done<lanes;++done){
                current[0]=&plan.axes[0][done];current[1]=&plan.axes[1][done];
                output[i+done]=resize_sample_cast<T,Boolean>(sample(data,plan,current.data()));
            }
            i+=lanes;
        }
        refused[worker]=!accepted||std::fetestexcept(FE_INVALID|FE_DIVBYZERO|FE_OVERFLOW|FE_UNDERFLOW);
        std::fesetenv(&saved);
    });
    for(auto value:refused)if(value)return false;
    return true;
}
}
bool profile_sample(const ProfileInput& input,const double* coordinates,std::size_t count,
                    void* output,int order,GaussianBorder border,double cval,int workers){
    const auto row_stride=input.width<=limit ? std::ptrdiff_t(input.width) : 0;
    return profile_sample_strided(input,coordinates,count,output,order,border,cval,workers,row_stride,1);
}
bool profile_sample_strided(const ProfileInput& input,const double* coordinates,std::size_t count,
                    void* output,int order,GaussianBorder border,double cval,int workers,
                    std::ptrdiff_t row_stride,std::ptrdiff_t col_stride){
    if(order!=0&&order!=1)throw std::invalid_argument("profile sampling supports order0 or1");
    if(workers<1||workers>1024)throw std::invalid_argument("profile worker snapshot outside [1,1024]");
#ifndef _OPENMP
    if(workers!=1)throw std::invalid_argument("this build has no OpenMP support");
#endif
    validate_border(border);
    if(!input.height||!input.width)throw std::invalid_argument("profile spatial axes must be nonempty");
    size({input.height,input.width});
    if(count>limit/2)throw std::overflow_error("profile coordinate extent overflow");
    if(!count)return true;
    if(!input.data||!coordinates||!output)throw std::invalid_argument("nonnull prepared profile buffers required");
    auto remaining=limit;
    const auto row=profile_axis(row_stride,input.height,remaining);
    const auto col=profile_axis(col_stride,input.width,remaining);
    switch(input.type){
        case PixelType::boolean:return profile<std::uint8_t,true>(input,coordinates,count,static_cast<std::uint8_t*>(output),order,border,cval,workers,row,col);
#define PROFILE(tag,T) case PixelType::tag:return profile<T>(input,coordinates,count,static_cast<T*>(output),order,border,cval,workers,row,col);
        PROFILE(uint8,std::uint8_t) PROFILE(float32,float) PROFILE(float64,double)
#undef PROFILE
        default:throw std::invalid_argument("unsupported prepared profile storage type");
    }
}
bool profile_coordinates_into(const double* rows,const double* cols,std::size_t length,
    std::size_t width,double row_width,double col_width,double* output,int workers){
    if(workers<1||workers>1024)throw std::invalid_argument("profile worker snapshot outside [1,1024]");
#ifndef _OPENMP
    if(workers!=1)throw std::invalid_argument("this build has no OpenMP support");
#endif
    if(!length||!width)throw std::invalid_argument("profile grid dimensions must be positive");
    const auto count=size({2,length,width});
    if(!rows||!cols||!output)throw std::invalid_argument("nonnull prepared profile grid buffers required");
    if(width>UINT64_C(9007199254740992)||std::fegetround()!=FE_TONEAREST||
       !profile_finite(rows,length)||!profile_finite(cols,length)||
       !profile_finite(&row_width,1)||!profile_finite(&col_width,1))return false;
    const int team=count>=parallel_min?workers:1;const bool vectorized=has_avx2();
    std::vector<unsigned char> refused(static_cast<std::size_t>(team),0);
    partition(length,team,[&](auto begin,auto end,auto worker){
        std::fenv_t saved;if(std::feholdexcept(&saved)){refused[worker]=1;return;}
        if(std::fegetround()!=FE_TONEAREST){refused[worker]=1;std::fesetenv(&saved);return;}
        for(int axis=0;axis<2;++axis){
            const auto* centers=axis?cols:rows;const auto radius=axis?col_width:row_width;
            auto i=begin;
#ifdef SLIMCV_AVX2
            if(vectorized&&width==1)i+=simd::profile_coordinate_single(centers+begin,radius,end-begin,output+axis*length+begin);
#else
            (void)vectorized;
#endif
            for(;i<end;++i){
                const double start=centers[i]-radius,stop=centers[i]+radius,delta=stop-start;
                const double div=double(width-1);double step=0.;
                if(width>1)step=delta/div;
                auto* destination=output+(std::size_t(axis)*length+i)*width;
                std::size_t j=0;
#ifdef SLIMCV_AVX2
                if(vectorized&&width>1)j=simd::profile_coordinate_row(start,delta,step,width,destination);
#endif
                for(;j<width;++j){
                    double value=double(j);
                    if(width==1)value*=delta;
                    else if(step==0.){value/=div;value*=delta;}
                    else value*=step;
                    destination[j]=value+start;
                }
                if(width>1)destination[width-1]=stop;
            }
        }
        refused[worker]=std::fetestexcept(FE_INVALID|FE_DIVBYZERO|FE_OVERFLOW|FE_UNDERFLOW)!=0;
        std::fesetenv(&saved);
    });
    for(auto value:refused)if(value)return false;
    return true;
}

}
