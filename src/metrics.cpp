#include "slimcv/metrics.hpp"
#include "slimcv/runtime.hpp"
#include "execution.hpp"
#include "half.hpp"
#include "numpy_pairwise.hpp"
#include "resize_range.hpp"
#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>

#ifdef SLIMCV_AVX2
namespace slimcv::simd {
// Internal speculative range leaf; no installed SDK surface is added.
bool metric_swapped_f32_range(const unsigned char*,std::size_t,MetricRawRange&);
}
#endif

namespace slimcv {
namespace {
template<class T> T read(const unsigned char* data,bool swap) {
    T result;
    if(swap && sizeof(T)>1) {unsigned char bytes[sizeof(T)];for(std::size_t i=0;i<sizeof(T);++i)bytes[i]=data[sizeof(T)-1-i];std::memcpy(&result,bytes,sizeof(T));}
    else std::memcpy(&result,data,sizeof(T));
    return result;
}
template<class T> T work_read(const MetricImageView& view,std::ptrdiff_t offset) {
    if constexpr(std::is_same_v<T,float>) {
        const auto* data=static_cast<const unsigned char*>(view.data)+offset;
        if(view.half)return detail::decode_half(read<std::uint16_t>(data,view.swap));
        if(view.type==PixelType::float32)return read<float>(data,view.swap);
    }
    return T(detail::metric_read(view,offset));
}
template<class T> bool signaling(T value) {
    using U=std::conditional_t<sizeof(T)==4,std::uint32_t,std::uint64_t>;
    U bits;std::memcpy(&bits,&value,sizeof(T));
    constexpr U fraction=[](){if constexpr(sizeof(T)==4)return U(0x007fffff);else return U(0x000fffffffffffffULL);}();
    constexpr U exponent=[](){if constexpr(sizeof(T)==4)return U(0x7f800000);else return U(0x7ff0000000000000ULL);}();
    constexpr U quiet=[](){if constexpr(sizeof(T)==4)return U(0x00400000);else return U(0x0008000000000000ULL);}();
    return (bits&exponent)==exponent && (bits&fraction)!=0 && (bits&quiet)==0;
}
std::size_t count(const MetricImageView& view) {
    const auto bytes=pixel_size(view.type);
    if(view.half && view.type!=PixelType::uint16)throw std::invalid_argument("half metric storage must be uint16");
    if(view.shape.size()!=view.strides.size())throw std::invalid_argument("one metric stride per axis required");
    if(std::find(view.shape.begin(),view.shape.end(),0)!=view.shape.end())return 0;
    std::size_t n=1;for(auto length:view.shape) {if(length>std::size_t(std::numeric_limits<std::ptrdiff_t>::max())/bytes/n)throw std::overflow_error("metric dimensions overflow");n*=length;}
    if(n && !view.data)throw std::invalid_argument("nonnull metric input required");
    return n;
}
std::ptrdiff_t offset(const MetricImageView& view,std::size_t index) {
    std::ptrdiff_t result=0;
    for(std::size_t axis=view.shape.size();axis-->0;){result+=std::ptrdiff_t(index%view.shape[axis])*view.strides[axis];index/=view.shape[axis];}
    return result;
}
unsigned status() {const auto value=std::fetestexcept(FE_OVERFLOW|FE_UNDERFLOW|FE_INVALID);return (value&FE_OVERFLOW ? 1u:0u)|(value&FE_UNDERFLOW ? 2u:0u)|(value&FE_INVALID ? 4u:0u);}
template<class T> MetricSums merge(const MetricSums& a,const MetricSums& b,bool flags) {
    MetricSums result=a;
    if(flags)std::feclearexcept(FE_ALL_EXCEPT);
    result.error=a.error+b.error;
    result.error_reduce_flags|=b.error_reduce_flags;if(flags)result.error_reduce_flags|=status();
    if(flags)std::feclearexcept(FE_ALL_EXCEPT);
    result.energy=a.energy+b.energy;
    result.energy_reduce_flags|=b.energy_reduce_flags;if(flags)result.energy_reduce_flags|=status();
    if(flags)std::feclearexcept(FE_ALL_EXCEPT);
    result.mean=double(T(T(a.mean)+T(b.mean)));
    result.mean_reduce_flags|=b.mean_reduce_flags;if(flags)result.mean_reduce_flags|=status();
    result.subtract_flags|=b.subtract_flags;result.square_flags|=b.square_flags;result.energy_flags|=b.energy_flags;
    result.cast0_flags|=b.cast0_flags;result.cast1_flags|=b.cast1_flags;
    result.nonfinite|=b.nonfinite;result.nan|=b.nan;result.range_signaling|=b.range_signaling;
    if(!result.valid && b.valid){result.low=b.low;result.high=b.high;result.valid=true;}
    else if(b.valid){if(b.low<result.low)result.low=b.low;if(b.high>result.high)result.high=b.high;}
    return result;
}
template<class T> MetricSums leaf(const MetricImageView& a,const MetricImageView& b,std::size_t begin,std::size_t n,MetricNormalization mode,bool flags) {
    alignas(32) double error[128],energy[128],values[128];T precise[128];MetricSums result;
    const bool need_energy=mode==MetricNormalization::euclidean,need_mean=mode==MetricNormalization::mean,need_range=mode==MetricNormalization::min_max;
    if(!flags) {
        std::size_t done=0;
        while(done<n) {
            const auto index=begin+done;
            const auto width=a.shape.empty() ? std::size_t{1}:a.shape.back();
            const auto span=std::min(n-done,width-index%width);
            const auto first=offset(a,index),second=offset(b,index);
            const auto step0=a.shape.empty() ? 0:a.strides.back(),step1=b.shape.empty() ? 0:b.strides.back();
            std::size_t i=0;
#ifdef SLIMCV_AVX2
            if(has_avx2())i=simd::metric_values(a,b,first,second,step0,step1,span,std::is_same_v<T,float>,mode,error+done,energy+done,values+done);
#endif
            for(;i<span;++i) {
                const T x=work_read<T>(a,first+std::ptrdiff_t(i)*step0),y=work_read<T>(b,second+std::ptrdiff_t(i)*step1);
                const T delta=T(x-y);error[done+i]=double(T(delta*delta));
                if(need_energy)energy[done+i]=double(T(x*x));
                values[done+i]=double(x);
            }
            done+=span;
        }
    } else {
        T second[128],difference[128];
        std::feclearexcept(FE_ALL_EXCEPT);
        for(std::size_t i=0;i<n;++i)precise[i]=work_read<T>(a,offset(a,begin+i));
        if constexpr(std::is_same_v<T,double>)result.cast0_flags=status();
        std::feclearexcept(FE_ALL_EXCEPT);
        for(std::size_t i=0;i<n;++i)second[i]=work_read<T>(b,offset(b,begin+i));
        if constexpr(std::is_same_v<T,double>)result.cast1_flags=status();
        for(std::size_t i=0;i<n;++i){values[i]=double(precise[i]);if(need_range)result.range_signaling|=signaling(precise[i]);}
        std::feclearexcept(FE_ALL_EXCEPT);
        for(std::size_t i=0;i<n;++i)difference[i]=T(precise[i]-second[i]);
        result.subtract_flags=status();std::feclearexcept(FE_ALL_EXCEPT);
        for(std::size_t i=0;i<n;++i)error[i]=double(T(difference[i]*difference[i]));
        result.square_flags=status();
        if(need_energy) {
            std::feclearexcept(FE_ALL_EXCEPT);for(std::size_t i=0;i<n;++i)energy[i]=double(T(precise[i]*precise[i]));result.energy_flags=status();
        }
    }
    bool classified=false;
#ifdef SLIMCV_AVX2
    if(!flags && has_avx2())classified=simd::metric_leaf_classify(error,energy,values,n,mode,result);
#endif
    for(std::size_t i=0;!classified && i<n;++i) {
        const auto value=values[i];result.nonfinite|=!std::isfinite(error[i]) || !std::isfinite(value);
        if(need_energy)result.nonfinite|=!std::isfinite(energy[i]);
        if(need_range) {
            if(std::isnan(value)){result.nan=true;continue;}
            if(!result.valid){result.low=result.high=value;result.valid=true;}
            else {if(value<result.low)result.low=value;if(value>result.high)result.high=value;}
        }
    }
    if(flags)std::feclearexcept(FE_ALL_EXCEPT);
    result.error=detail::pairwise_sum<double>(n,[&](auto i){return error[i];});if(flags)result.error_reduce_flags|=status();
    if(need_energy) {if(flags)std::feclearexcept(FE_ALL_EXCEPT);result.energy=detail::pairwise_sum<double>(n,[&](auto i){return energy[i];});if(flags)result.energy_reduce_flags|=status();}
    if(need_mean) {if(flags)std::feclearexcept(FE_ALL_EXCEPT);result.mean=double(detail::pairwise_sum<T>(n,[&](auto i){return flags ? precise[i]:T(values[i]);}));if(flags)result.mean_reduce_flags|=status();}
    return result;
}
template<class T> MetricSums tree(const MetricImageView& a,const MetricImageView& b,std::size_t begin,std::size_t n,MetricNormalization mode,bool flags) {
    if(n<=128)return leaf<T>(a,b,begin,n,mode,flags);
    auto half=n/2;half-=half%8;
    return merge<T>(tree<T>(a,b,begin,half,mode,flags),tree<T>(a,b,begin+half,n-half,mode,flags),flags);
}
template<class T> MetricSums run(const MetricImageView& a,const MetricImageView& b,std::size_t n,MetricNormalization mode,bool flags) {
    const auto workers=detail::active_workers(n);
    if(workers==1)return tree<T>(a,b,0,n,mode,flags);
    struct Node {std::size_t begin,n,left=0,right=0;MetricSums value;};
    std::vector<Node> nodes;std::vector<std::size_t> leaves;
    auto build=[&](auto&& self,std::size_t begin,std::size_t length,int budget)->std::size_t {
        const auto id=nodes.size();nodes.push_back({begin,length,0,0,{}});
        if(budget>1 && length>=8192) {
            auto half=length/2;half-=half%8;
            const auto left=self(self,begin,half,budget/2),right=self(self,begin+half,length-half,budget-budget/2);
            nodes[id].left=left;nodes[id].right=right;
        } else leaves.push_back(id);
        return id;
    };
    build(build,0,n,workers);
    detail::partition(leaves.size(),std::min(workers,int(leaves.size())),[&](auto begin,auto end,auto){for(auto i=begin;i<end;++i){auto& node=nodes[leaves[i]];node.value=tree<T>(a,b,node.begin,node.n,mode,flags);}});
    for(std::size_t i=nodes.size();i-->0;)if(nodes[i].left)nodes[i].value=merge<T>(nodes[nodes[i].left].value,nodes[nodes[i].right].value,flags);
    return nodes[0].value;
}
// NumPy before 2.3 reduces each iterator buffer pairwise, then combines
// those buffers in order. Preserve that ordering independently of workers.
template<class T> MetricSums buffered_run(const MetricImageView& a,const MetricImageView& b,std::size_t n,MetricNormalization mode,bool flags,std::size_t block) {
    if(!block || n<=block)return run<T>(a,b,n,mode,flags);
    const auto chunks=1+(n-1)/block;
    std::vector<MetricSums> partial(chunks);
    detail::partition(chunks,int(std::min(std::size_t(detail::active_workers(n)),chunks)),[&](auto begin,auto end,auto){
        for(auto i=begin;i<end;++i)partial[i]=tree<T>(a,b,i*block,std::min(block,n-i*block),mode,flags);
    });
    MetricSums result;
    for(const auto& value:partial)result=merge<T>(result,value,flags);
    return result;
}
template<class T,bool Boolean=false,bool Half=false> MetricRawRange raw_range(const MetricImageView& view,std::size_t n) {
    T low{},high{};double low_half=0,high_half=0;bool valid=false;MetricRawRange result;
    auto lengths=view.shape;
    // Repeated broadcast values cannot change min/max or NaN presence.
    for(std::size_t axis=0;axis<lengths.size();++axis)if(view.strides[axis]==0){n/=lengths[axis];lengths[axis]=1;}
    if constexpr(!Half) {
        // Dense layouts (including F-order and reversals) can scan physical
        // storage without allocating a normalized image. The swapped-f32
        // leaf rejects zero ties and exceptional values before any FP work.
        auto dense=[&](bool fortran) {
            std::size_t stride=sizeof(T);
            for(std::size_t i=0;i<lengths.size();++i) {
                const auto axis=fortran ? i:lengths.size()-1-i;
                const auto step=view.strides[axis];
                const auto magnitude=step<0 ? std::uint64_t(-(step+1))+1:std::uint64_t(step);
                if(lengths[axis]>1 && magnitude!=stride)return false;
                stride*=lengths[axis];
            }
            return true;
        };
        if((!view.swap || std::is_same_v<T,float>) && (dense(false) || dense(true))) {
            std::ptrdiff_t first=0;
            for(std::size_t axis=0;axis<lengths.size();++axis)if(view.strides[axis]<0)first+=std::ptrdiff_t(lengths[axis]-1)*view.strides[axis];
            const auto* data=static_cast<const unsigned char*>(view.data)+first;
#ifdef SLIMCV_AVX2
            if constexpr(std::is_same_v<T,float>)
                if(view.swap && n>=8 && has_avx2() && simd::metric_swapped_f32_range(data,n,result))return result;
#endif
            if(!view.swap && std::uintptr_t(data)%alignof(T)==0) {
                const auto info=detail::resize_range_into(data,n,view.type,&low,&high);
                result.has_nan=info.has_nan;
                std::memcpy(&result.low,&low,sizeof(T));std::memcpy(&result.high,&high,sizeof(T));return result;
            }
        }
    }
    // Exceptional layouts advance an odometer: no per-pixel division and no
    // full-image temporary for stepped, broadcast, unaligned or endian data.
    std::vector<std::size_t> index(lengths.size());std::ptrdiff_t position=0;
    for(std::size_t i=0;i<n;++i) {
        if(i)for(auto axis=lengths.size();axis-->0;) {
            if(index[axis]+1<lengths[axis]){++index[axis];position+=view.strides[axis];break;}
            position-=std::ptrdiff_t(lengths[axis]-1)*view.strides[axis];index[axis]=0;
        }
        T value=read<T>(static_cast<const unsigned char*>(view.data)+position,view.swap);
        if constexpr(Boolean)value=T(value!=0);
        if constexpr(Half) {
            const double decoded=detail::decode_half(value);if(std::isnan(decoded)){result.has_nan=true;continue;}
            if(!valid){low=high=value;low_half=high_half=decoded;valid=true;}
            else {if(decoded<low_half){low=value;low_half=decoded;}if(decoded>high_half){high=value;high_half=decoded;}}
        } else {
            if constexpr(std::is_floating_point_v<T>)if(std::isnan(value)){result.has_nan=true;continue;}
            if(!valid){low=high=value;valid=true;}else {if(value<low)low=value;if(value>high)high=value;}
        }
    }
    std::memcpy(&result.low,&low,sizeof(T));std::memcpy(&result.high,&high,sizeof(T));return result;
}
}
namespace detail {
double metric_read(const MetricImageView& view,std::ptrdiff_t byte_offset) {
    const auto* source=static_cast<const unsigned char*>(view.data)+byte_offset;
    if(view.half) {
        const auto half=read<std::uint16_t>(source,view.swap);
        if((half&0x7c00)==0x7c00 && (half&0x03ff)) {
            const std::uint64_t bits=(std::uint64_t(half&0x8000)<<48)|0x7ff0000000000000ULL|(std::uint64_t(half&0x03ff)<<42);
            double result;std::memcpy(&result,&bits,8);return result;
        }
        return decode_half(half);
    }
    switch(view.type) {
        case PixelType::boolean:return read<std::uint8_t>(source,false)!=0 ? 1.:0.;
        #define READ(tag,T) case PixelType::tag:return double(read<T>(source,view.swap));
        READ(uint8,std::uint8_t) READ(int8,std::int8_t) READ(uint16,std::uint16_t) READ(int16,std::int16_t)
        READ(uint32,std::uint32_t) READ(int32,std::int32_t) READ(uint64,std::uint64_t) READ(int64,std::int64_t)
        READ(float32,float) READ(float64,double)
        #undef READ
        default:throw std::invalid_argument("unsupported metric type");
    }
}
}
MetricSums metric_sums(const MetricImageView& a,const MetricImageView& b,bool single,MetricNormalization mode,bool capture_underflow,bool scalar_power_double,std::size_t reduction_block) {
    const auto n=count(a);count(b);if(a.shape!=b.shape)throw std::invalid_argument("metric shapes must match");
    if(int(mode)<0 || int(mode)>3)throw std::invalid_argument("invalid metric normalization");
    if(!n)return {};
    auto result=single ? buffered_run<float>(a,b,n,mode,false,reduction_block):buffered_run<double>(a,b,n,mode,false,reduction_block);
    if(capture_underflow || result.nonfinite || !std::isfinite(result.error) || !std::isfinite(result.energy) || !std::isfinite(result.mean))
        result=single ? buffered_run<float>(a,b,n,mode,true,reduction_block):buffered_run<double>(a,b,n,mode,true,reduction_block);
    if(scalar_power_double && single && a.shape.empty()) {
        // NumPy1.x promotes a 0-D float32 scalar ** Python-int operation to
        // double after the float32 subtraction. Array products and the
        // Euclidean denominator's multiplication retain float32 precision.
        const float x=work_read<float>(a,0),y=work_read<float>(b,0),delta=float(x-y);
        result.error=double(delta)*double(delta);result.square_flags=0;result.error_reduce_flags=0;
    }
    if(mode==MetricNormalization::mean && result.mean==0) {
        // NumPy's outer reduction starts with +0, even when every tree leaf
        // is -0. Keep exact scalar denominator signs on all compilers.
        const std::uint64_t zero=0;std::memcpy(&result.mean,&zero,sizeof(double));
    }
    return result;
}
unsigned metric_stage_into(const MetricImageView& a,const MetricImageView& b,const MetricImageView& output,int operation,bool single) {
    const auto n=count(a);count(b);count(output);
    if(a.shape!=b.shape || a.shape!=output.shape)throw std::invalid_argument("metric stage shapes must match");
    if(operation<0 || operation>3)throw std::invalid_argument("invalid metric stage");
    if(output.swap || output.half || output.type!=(single ? PixelType::float32:PixelType::float64))throw std::invalid_argument("native floating metric stage output required");
    const auto workers=detail::active_workers(n);std::vector<unsigned> flags(std::size_t(workers),0);
    detail::partition(n,workers,[&](auto begin,auto end,auto worker){
        std::feclearexcept(FE_ALL_EXCEPT);
        for(auto done=begin;done<end;) {
            const auto width=a.shape.empty() ? std::size_t{1}:a.shape.back();
            const auto span=std::min(end-done,width-done%width);
            const auto first=offset(a,done),second=offset(b,done),dest=offset(output,done);
            const auto step0=a.shape.empty() ? 0:a.strides.back(),step1=b.shape.empty() ? 0:b.strides.back();
            const auto step_out=output.shape.empty() ? 0:output.strides.back();
            auto* target=static_cast<unsigned char*>(const_cast<void*>(output.data))+dest;
            std::size_t i=0;
#ifdef SLIMCV_AVX2
            if(has_avx2() && step_out==std::ptrdiff_t(single ? sizeof(float):sizeof(double)))
                i=simd::metric_stage_values(a,b,first,second,step0,step1,span,single,operation,target);
#endif
            for(;i<span;++i) {
                if(single) {
                    const float x=work_read<float>(a,first+std::ptrdiff_t(i)*step0);
                    const float value=operation==0 ? x:operation==1 ? float(x-work_read<float>(b,second+std::ptrdiff_t(i)*step1)):float(x*x);
                    std::memcpy(target+std::ptrdiff_t(i)*step_out,&value,sizeof(value));
                } else {
                    const double x=work_read<double>(a,first+std::ptrdiff_t(i)*step0);
                    const double value=operation==0 ? x:operation==1 ? x-work_read<double>(b,second+std::ptrdiff_t(i)*step1):x*x;
                    std::memcpy(target+std::ptrdiff_t(i)*step_out,&value,sizeof(value));
                }
            }
            done+=span;
        }
        flags[worker]=status();
    });
    unsigned result=0;for(auto value:flags)result|=value;return result;
}
MetricRawRange metric_raw_range(const MetricImageView& view) {
    const auto n=count(view);if(!n)throw std::invalid_argument("empty metric range");
    if(view.half)return raw_range<std::uint16_t,false,true>(view,n);
    switch(view.type) {
        case PixelType::boolean:return raw_range<std::uint8_t,true>(view,n);
        #define RANGE(tag,T) case PixelType::tag:return raw_range<T>(view,n);
        RANGE(uint8,std::uint8_t) RANGE(int8,std::int8_t) RANGE(uint16,std::uint16_t) RANGE(int16,std::int16_t)
        RANGE(uint32,std::uint32_t) RANGE(int32,std::int32_t) RANGE(uint64,std::uint64_t) RANGE(int64,std::int64_t)
        RANGE(float32,float) RANGE(float64,double)
        #undef RANGE
        default:throw std::invalid_argument("unsupported metric range type");
    }
}
}
