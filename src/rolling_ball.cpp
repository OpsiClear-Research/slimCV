#include <slimcv/rolling_ball.hpp>
#include <slimcv/rolling_ball_kernels.hpp>
#include <slimcv/distance_transform.hpp>
#include "slimcv/runtime.hpp"
#include "execution.hpp"
#include "half.hpp"
#include <cfenv>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#if defined(__clang__)
#pragma STDC FENV_ACCESS ON
#endif
namespace slimcv {
#ifdef SLIMCV_AVX2
namespace simd {
std::size_t rolling_ball_scan_row_f32(
    const float* padded, const float* difference, std::size_t base, std::size_t width,
    const detail::RollingBallActiveRow* active_rows, std::size_t active_count,
    bool safe, unsigned char* out);
std::size_t rolling_ball_scan_row_f64(
    const double* padded, const double* difference, std::size_t base, std::size_t width,
    const detail::RollingBallActiveRow* active_rows, std::size_t active_count,
    bool safe, unsigned char* out);
}
#endif
namespace {
constexpr std::size_t rank_limit=32;
std::size_t product(const std::vector<std::ptrdiff_t>& shape,bool positive=false) {
    std::size_t n=1;
    for(auto size:shape) {
        if(size<0||(positive&&size==0))throw std::invalid_argument("rolling_ball requires positive kernel/nonnegative image extents");
        if(size&&n>std::size_t(std::numeric_limits<std::ptrdiff_t>::max())/std::size_t(size))
            throw std::overflow_error("rolling_ball shape product overflow");
        n*=std::size_t(size);
    }
    return n;
}
std::size_t offset(std::size_t i,const std::vector<std::ptrdiff_t>& shape,
                   const std::array<std::size_t,rank_limit>& stride) {
    std::size_t result=0;
    for(auto a=shape.size();a-->0;){result+=(i%std::size_t(shape[a]))*stride[a];i/=std::size_t(shape[a]);}
    return result;
}
int workers_snapshot(int requested) {
    const int n=requested==0?get_num_threads():requested;
    if(n<1||n>1024)throw std::invalid_argument("rolling_ball workers must be in [1,1024] or0");
    return n;
}
}
namespace detail {
template<class T> static void scan_difference(
    const T* input,const RollingBallGeometry& g,const T* difference,bool safe,int requested,
    void* output,std::vector<T>* owned) {
    static_assert(std::is_same_v<T,float>||std::is_same_v<T,double>);
    const auto ndim=g.shape.size();
    if(ndim==0||ndim>rank_limit||g.strides.size()!=ndim||g.kernel_shape.size()!=ndim)
        throw std::invalid_argument("rolling_ball requires same-rank image/kernel");
    const auto n=product(g.shape),k=product(g.kernel_shape,true);
    const int workers=workers_snapshot(requested);
    if((n&&!input)||!difference)throw std::invalid_argument("rolling_ball null storage");
    if(!n)return;
    if(owned){owned->resize(n);output=owned->data();}
    if(!output)throw std::invalid_argument("rolling_ball null output storage");
    auto* out=static_cast<unsigned char*>(output);
    std::vector<std::ptrdiff_t> padded_shape(ndim);
    for(std::size_t a=0;a<ndim;++a) {
        const auto padding=g.kernel_shape[a]/2;
        if(padding>(std::numeric_limits<std::ptrdiff_t>::max()-g.shape[a])/2)
            throw std::overflow_error("rolling_ball padded extent overflow");
        padded_shape[a]=g.shape[a]+2*padding;
    }
    const auto padded_count=product(padded_shape,true);
    std::vector<T> padded(padded_count,std::numeric_limits<T>::infinity());
    std::array<std::size_t,rank_limit> strides{};
    std::size_t step=1;
    for(auto a=ndim;a-->0;){strides[a]=step;step*=std::size_t(padded_shape[a]);}
    std::size_t origin=0;
    for(std::size_t a=0;a<ndim;++a)origin+=std::size_t(g.kernel_shape[a]/2)*strides[a];
    // One rolling coordinate vector; no allocation/division per copied pixel.
    std::array<std::ptrdiff_t,rank_limit> coordinate{};
    std::ptrdiff_t source=0;std::size_t target=origin;
    bool all_finite=true;
    for(std::size_t i=0;i<n;++i) {
        T value;std::memcpy(&value,reinterpret_cast<const char*>(input)+source,sizeof(T));
        padded[target]=value;
        all_finite&=std::isfinite(value);
        if(i+1==n)break;
        for(auto a=ndim;a-->0;) {
            if(++coordinate[a]<g.shape[a]){source+=g.strides[a];target+=strides[a];break;}
            source-=(coordinate[a]-1)*g.strides[a];
            target-=std::size_t(coordinate[a]-1)*strides[a];coordinate[a]=0;
        }
    }
    const auto last=std::size_t(g.kernel_shape.back()),rows=k/last;
    std::vector<RollingBallActiveRow> active_rows;
    active_rows.reserve(rows);
    const T inf=std::numeric_limits<T>::infinity();
    for(std::size_t r=0;r<rows;++r) {
        const auto roff=offset(r*last,g.kernel_shape,strides);
        const auto koff=r*last;
        if(all_finite) {
            std::size_t j_first=0,j_last=last;
            while(j_first<j_last && difference[koff+j_first]==inf)++j_first;
            while(j_last>j_first && difference[koff+j_last-1]==inf)--j_last;
            if(j_first<j_last)active_rows.push_back({roff,koff,j_first,j_last});
        } else {
            active_rows.push_back({roff,koff,0,last});
        }
    }
    // Compare pixel-tap work against the threshold without multiplying.
    // Source order within each output is never reassociated.
    const auto width=ndim==1?std::size_t{1}:std::size_t(g.shape.back());
    const auto output_rows=n/width;
    const int team=n>(detail::parallel_min-1)/k
        ? int(std::min(output_rows,std::size_t(workers))):1;
    const bool vectorized=has_avx2();
    (void)vectorized;
    detail::partition(output_rows,team,[&](auto begin,auto end,auto){
        for(auto row=begin;row<end;++row) {
            const auto first=row*width;
            auto base=offset(first,g.shape,strides);
            std::size_t col=0;
#ifdef SLIMCV_AVX2
            if(vectorized && !active_rows.empty() && width>=(std::is_same_v<T,float>?std::size_t{8}:std::size_t{4})) {
                if constexpr(std::is_same_v<T,float>) {
                    col=simd::rolling_ball_scan_row_f32(
                        padded.data(),difference,base,width,
                        active_rows.data(),active_rows.size(),safe,out+first*sizeof(T));
                } else {
                    col=simd::rolling_ball_scan_row_f64(
                        padded.data(),difference,base,width,
                        active_rows.data(),active_rows.size(),safe,out+first*sizeof(T));
                }
            }
#endif
            base+=col;
            for(auto i=first+col;i<first+width;++i,++base) {
                T minimum=inf;
                for(const auto& ar:active_rows) {
                    const auto start=base+ar.row_off,kernel=ar.kernel_off;
                    for(std::size_t j=ar.j_first;j<ar.j_last;++j) {
                        const T value=padded[start+j]+difference[kernel+j];
                        if(minimum>value||(safe&&std::isnan(value)))minimum=value;
                    }
                    // NaN-safe source finishes the whole contiguous kernel row.
                    if(safe&&std::isnan(minimum))break;
                }
                std::memcpy(out+i*sizeof(T),&minimum,sizeof(T));
            }
        }
    });
}
template<class T> void rolling_ball_from_difference_into(
    const T* input,const RollingBallGeometry& g,const T* difference,bool safe,int workers,void* out) {
    scan_difference<T>(input,g,difference,safe,workers,out,nullptr);
}
template void rolling_ball_from_difference_into(const float*,const RollingBallGeometry&,const float*,bool,int,void*);
template void rolling_ball_from_difference_into(const double*,const RollingBallGeometry&,const double*,bool,int,void*);

template<class T> std::vector<T> rolling_ball_from_difference(
    const T* input,const RollingBallGeometry& g,const T* difference,bool safe,int workers) {
    std::vector<T> out;
    scan_difference(input,g,difference,safe,workers,nullptr,&out);
    return out;
}
template std::vector<float> rolling_ball_from_difference(const float*,const RollingBallGeometry&,const float*,bool,int);
template std::vector<double> rolling_ball_from_difference(const double*,const RollingBallGeometry&,const double*,bool,int);
}
template<class T> std::vector<T> rolling_ball(const T* input,const RollingBallGeometry& supplied,
    const T* custom,double radius,bool safe,int requested) {
    RollingBallGeometry g=supplied;const auto ndim=g.shape.size();
    if(ndim==0||ndim>rank_limit)throw std::invalid_argument("rolling_ball rank outside[1,32]");
    if(g.strides.size()!=ndim)throw std::invalid_argument("rolling_ball stride rank mismatch");
    const auto input_count=product(g.shape);
    if(input_count&&!input)throw std::invalid_argument("rolling_ball null input storage");
    const int workers=workers_snapshot(requested);std::vector<T> generated;
    if(!custom) {
        if(!std::isfinite(radius))throw std::invalid_argument("rolling_ball finite radius required");
        const double ceiling=std::ceil(radius);
        if(ceiling<0||ceiling>double(std::numeric_limits<std::ptrdiff_t>::max()/2-1))
            throw std::invalid_argument("rolling_ball nonempty finite ball required");
        const auto side=std::ptrdiff_t(2*ceiling+1);g.kernel_shape.assign(ndim,side);
        const auto count=product(g.kernel_shape,true);
        std::vector<double> axis(std::size_t(side),0.),kernel(count);
        for(std::ptrdiff_t i=0;i<side;++i)axis[std::size_t(i)]=double(i)-ceiling;
        std::vector<detail::RollingAxis> axes(ndim,{axis.data(),axis.size(),1.});
        if(!detail::ball_kernel_into({axes.data(),ndim,count},radius,radius*radius,kernel.data(),workers))
            throw std::domain_error("rolling_ball ball primitive refused arithmetic environment");
        generated.resize(count);
        for(std::size_t i=0;i<count;++i)generated[i]=static_cast<T>(kernel[i]);
        custom=generated.data();
    }
    if(g.kernel_shape.size()!=ndim)throw std::invalid_argument("rolling_ball kernel rank mismatch");
    const auto k=product(g.kernel_shape,true);std::size_t center=0;
    for(auto size:g.kernel_shape)center=center*std::size_t(size)+std::size_t(size/2);
    std::vector<T> difference(k);const T height=custom[center];
    for(std::size_t i=0;i<k;++i) {
        const T v=height-custom[i];
        difference[i]=custom[i]==std::numeric_limits<T>::infinity()?std::numeric_limits<T>::infinity():v;
    }
    return detail::rolling_ball_from_difference(input,g,difference.data(),safe,workers);
}
template std::vector<float> rolling_ball(const float*,const RollingBallGeometry&,const float*,double,bool,int);
template std::vector<double> rolling_ball(const double*,const RollingBallGeometry&,const double*,double,bool,int);
namespace {
std::size_t storage_width(RollingBallStorage view) {
    if(view.half&&view.type!=PixelType::uint16)throw std::invalid_argument("rolling_ball half requires uint16 storage");
    switch(view.type) {
    case PixelType::boolean:case PixelType::uint8:case PixelType::int8:return 1;
    case PixelType::uint16:case PixelType::int16:return 2;
    case PixelType::uint32:case PixelType::int32:case PixelType::float32:return 4;
    case PixelType::uint64:case PixelType::int64:case PixelType::float64:return 8;
    }
    throw std::invalid_argument("rolling_ball invalid storage dtype");
}
template<class T>T storage_read(const unsigned char* p,bool swap) {
    T value;
    if(swap&&sizeof(T)>1) {
        std::array<unsigned char,sizeof(T)> bytes;
        for(std::size_t i=0;i<sizeof(T);++i)bytes[i]=p[sizeof(T)-1-i];
        std::memcpy(&value,bytes.data(),sizeof(T));
    }else std::memcpy(&value,p,sizeof(T));
    return value;
}
template<class T>void storage_write(unsigned char* p,T value,bool swap) {
    std::array<unsigned char,sizeof(T)> bytes;std::memcpy(bytes.data(),&value,sizeof(T));
    for(std::size_t i=0;i<sizeof(T);++i)p[i]=bytes[swap?sizeof(T)-1-i:i];
}
template<class Work>Work read_number(const unsigned char* p,RollingBallStorage v) {
    if(v.half)return Work(detail::decode_half(storage_read<std::uint16_t>(p,v.swap)));
    switch(v.type) {
    case PixelType::boolean:return Work(storage_read<std::uint8_t>(p,false)!=0);
    case PixelType::uint8:return Work(storage_read<std::uint8_t>(p,false));
    case PixelType::int8:return Work(storage_read<std::int8_t>(p,false));
    case PixelType::uint16:return Work(storage_read<std::uint16_t>(p,v.swap));
    case PixelType::int16:return Work(storage_read<std::int16_t>(p,v.swap));
    case PixelType::uint32:return Work(storage_read<std::uint32_t>(p,v.swap));
    case PixelType::int32:return Work(storage_read<std::int32_t>(p,v.swap));
    case PixelType::uint64:return Work(storage_read<std::uint64_t>(p,v.swap));
    case PixelType::int64:return Work(storage_read<std::int64_t>(p,v.swap));
    case PixelType::float32:return Work(storage_read<float>(p,v.swap));
    case PixelType::float64:return Work(storage_read<double>(p,v.swap));
    }
    throw std::invalid_argument("rolling_ball invalid storage dtype");
}
void storage_span(const RollingBallGeometry& g,std::size_t width) {
    const auto limit=std::size_t(std::numeric_limits<std::ptrdiff_t>::max());
    std::size_t negative=0,positive=width-1;
    for(std::size_t a=0;a<g.shape.size();++a) {
        if(g.shape[a]<=1)continue;
        const auto stride=g.strides[a];
        if(stride==std::numeric_limits<std::ptrdiff_t>::min())throw std::overflow_error("rolling_ball stride span overflow");
        const auto magnitude=std::size_t(stride<0?-stride:stride),steps=std::size_t(g.shape[a]-1);
        auto& span=stride<0?negative:positive;
        if(magnitude>(limit-span)/steps)throw std::overflow_error("rolling_ball stride span overflow");
        span+=magnitude*steps;
    }
}
template<class Work>std::vector<Work> storage_image(RollingBallStorage v,const RollingBallGeometry& g,std::size_t n) {
    const auto width=storage_width(v);storage_span(g,width);
    if(n&&!v.data)throw std::invalid_argument("rolling_ball null image storage");
    std::vector<Work> values(n);std::array<std::ptrdiff_t,rank_limit> coordinate{};std::ptrdiff_t source=0;
    for(std::size_t i=0;i<n;++i) {
        values[i]=read_number<Work>(static_cast<const unsigned char*>(v.data)+source,v);
        if(i+1==n)break;
        for(auto a=g.shape.size();a-->0;) {
            if(++coordinate[a]<g.shape[a]){source+=g.strides[a];break;}
            source-=(coordinate[a]-1)*g.strides[a];coordinate[a]=0;
        }
    }
    return values;
}
template<class Integer,class Work>void integer_result(unsigned char* p,Work value,bool swap) {
    // Avoid undefined C++ float->integer casts. Do not invent NumPy's separate
    // architecture-dependent invalid/overflow word or warning policy.
    const double number=double(value),truncated=std::trunc(number);
    constexpr int digits=std::numeric_limits<Integer>::digits;
    const double upper=std::ldexp(1.,digits),lower=std::is_signed_v<Integer>?-upper:0.;
    if(!std::isfinite(number)||truncated<lower||truncated>=upper)
        throw std::domain_error("rolling_ball integer result outside finite representable cast domain");
    storage_write(p,static_cast<Integer>(truncated),swap);
}
template<class Work>RollingBallResult storage_operation(RollingBallStorage v,const RollingBallGeometry& supplied,
    RollingBallStorage custom,double radius,bool safe,int workers) {
    RollingBallGeometry g=supplied;const auto n=product(g.shape),width=storage_width(v);
    auto values=storage_image<Work>(v,g,n);std::vector<Work> kernel;
    if(custom.data) {
        if(g.kernel_shape.size()!=g.shape.size())throw std::invalid_argument("rolling_ball kernel rank mismatch");
        const auto k=product(g.kernel_shape,true),size=storage_width(custom);
        if(k>std::size_t(std::numeric_limits<std::ptrdiff_t>::max())/size)throw std::overflow_error("rolling_ball kernel bytes overflow");
        kernel.resize(k);for(std::size_t i=0;i<k;++i)kernel[i]=read_number<Work>(static_cast<const unsigned char*>(custom.data)+i*size,custom);
    }
    std::size_t step=sizeof(Work);
    for(auto a=g.shape.size();a-->0;) {
        if(step>std::size_t(std::numeric_limits<std::ptrdiff_t>::max()))throw std::overflow_error("rolling_ball converted stride overflow");
        g.strides[a]=std::ptrdiff_t(step);
        if(g.shape[a]&&step>std::size_t(std::numeric_limits<std::ptrdiff_t>::max())/std::size_t(g.shape[a]))throw std::overflow_error("rolling_ball converted bytes overflow");
        step*=std::size_t(g.shape[a]);
    }
    auto background=rolling_ball(values.data(),g,kernel.empty()?nullptr:kernel.data(),radius,safe,workers);
    if(n>std::size_t(std::numeric_limits<std::ptrdiff_t>::max())/width)throw std::overflow_error("rolling_ball result bytes overflow");
    RollingBallResult result;result.shape=g.shape;result.type=v.type;result.half=v.half;result.swap=v.swap;result.captured_workers=workers;result.bytes.resize(n*width);
    if(v.half&&std::fegetround()!=FE_TONEAREST)throw std::domain_error("rolling_ball half result requires nearest rounding");
    for(std::size_t i=0;i<n;++i) {
        auto* p=result.bytes.data()+i*width;const auto value=background[i];
        if(v.half){storage_write(p,detail::encode_half(float(value)),v.swap);continue;}
        switch(v.type) {
        case PixelType::boolean:storage_write(p,std::uint8_t(value!=Work(0)),false);break;
        case PixelType::uint8:integer_result<std::uint8_t>(p,value,false);break;
        case PixelType::int8:integer_result<std::int8_t>(p,value,false);break;
        case PixelType::uint16:integer_result<std::uint16_t>(p,value,v.swap);break;
        case PixelType::int16:integer_result<std::int16_t>(p,value,v.swap);break;
        case PixelType::uint32:integer_result<std::uint32_t>(p,value,v.swap);break;
        case PixelType::int32:integer_result<std::int32_t>(p,value,v.swap);break;
        case PixelType::uint64:integer_result<std::uint64_t>(p,value,v.swap);break;
        case PixelType::int64:integer_result<std::int64_t>(p,value,v.swap);break;
        case PixelType::float32:storage_write(p,float(value),v.swap);break;
        case PixelType::float64:storage_write(p,double(value),v.swap);break;
        }
    }
    return result;
}
} // namespace
RollingBallResult rolling_ball(RollingBallStorage input,const RollingBallGeometry& g,
    RollingBallStorage custom,double radius,bool safe,int requested) {
    if(g.shape.empty()||g.shape.size()>rank_limit||g.strides.size()!=g.shape.size())throw std::invalid_argument("rolling_ball rank/stride mismatch");
    storage_width(input);storage_width(custom);product(g.shape);
    const int workers=workers_snapshot(requested);
    if(input.half||input.type==PixelType::float32)return storage_operation<float>(input,g,custom,radius,safe,workers);
    return storage_operation<double>(input,g,custom,radius,safe,workers);
}

namespace {

std::size_t checked_shape_count(std::span<const std::size_t> shape,const char* caller) {
    if(shape.empty()||shape.size()>rank_limit)
        throw std::invalid_argument(std::string(caller)+" rank outside [1,32]");
    std::size_t count=1;
    for(std::size_t s:shape) {
        if(s==0)return 0;
        if(count>std::numeric_limits<std::size_t>::max()/s)
            throw std::overflow_error(std::string(caller)+" shape product overflow");
        count*=s;
    }
    return count;
}

template<class T>
RollingBallGeometry contiguous_geometry(std::span<const std::size_t> shape) {
    RollingBallGeometry g;
    const std::size_t ndim=shape.size();
    g.shape.resize(ndim);
    g.strides.resize(ndim);
    std::ptrdiff_t step=static_cast<std::ptrdiff_t>(sizeof(T));
    for(std::size_t d=ndim;d-->0;) {
        g.shape[d]=static_cast<std::ptrdiff_t>(shape[d]);
        g.strides[d]=step;
        step*=g.shape[d];
    }
    return g;
}

} // namespace

template<class T>
void rolling_ball_parabolic_into(
    const T* input,
    T* output,
    std::span<const std::size_t> shape,
    double radius,
    std::span<const double> sampling,
    bool light_background) {
    static_assert(std::is_same_v<T,float>||std::is_same_v<T,double>);
    const std::size_t count=checked_shape_count(shape,"rolling_ball_parabolic_into");
    if(!std::isfinite(radius)||radius<0.0)
        throw std::invalid_argument("rolling_ball_parabolic_into requires finite non-negative radius");
    if(!sampling.empty()&&sampling.size()!=shape.size())
        throw std::invalid_argument("rolling_ball_parabolic_into sampling length must match shape rank");
    for(double s:sampling) {
        if(!std::isfinite(s)||s<0.0)
            throw std::invalid_argument("rolling_ball_parabolic_into sampling must be finite and non-negative");
    }
    if(count==0)return;
    if(!input||!output)
        throw std::invalid_argument("rolling_ball_parabolic_into requires valid input/output buffers");
    if(radius==0.0) {
        if(input!=output)std::copy_n(input,count,output);
        return;
    }
    const double weight_scale=1.0/(2.0*radius);
    std::vector<T> tmp(count);
    parabolic_envelope_nd_into<T>(input,tmp.data(),shape,sampling,!light_background,weight_scale);
    parabolic_envelope_nd_into<T>(tmp.data(),output,shape,sampling,light_background,weight_scale);
}

template void rolling_ball_parabolic_into<float>(
    const float*,float*,std::span<const std::size_t>,double,std::span<const double>,bool);
template void rolling_ball_parabolic_into<double>(
    const double*,double*,std::span<const std::size_t>,double,std::span<const double>,bool);

template<class T>
void rolling_ball_fast_into(
    const T* input,
    T* output,
    std::span<const std::size_t> shape,
    double radius,
    int shrink_factor,
    bool light_background,
    bool nansafe,
    int workers) {
    static_assert(std::is_same_v<T,float>||std::is_same_v<T,double>);
    const std::size_t count=checked_shape_count(shape,"rolling_ball_fast_into");
    if(!std::isfinite(radius)||radius<0.0)
        throw std::invalid_argument("rolling_ball_fast_into requires finite non-negative radius");
    if(shrink_factor<0)
        throw std::invalid_argument("rolling_ball_fast_into shrink_factor must be >= 0");
    workers_snapshot(workers);
    if(count==0)return;
    if(!input||!output)
        throw std::invalid_argument("rolling_ball_fast_into requires valid input/output buffers");
    if(radius==0.0) {
        if(input!=output)std::copy_n(input,count,output);
        return;
    }

    const int shrink=shrink_factor>0
        ? shrink_factor
        : (radius<=10.0?1:(radius<=30.0?2:(radius<=100.0?4:8)));
    const std::size_t ndim=shape.size();

    if(shrink==1) {
        const auto g=contiguous_geometry<T>(shape);
        if(!light_background) {
            auto bg=rolling_ball(input,g,static_cast<const T*>(nullptr),radius,nansafe,workers);
            std::copy_n(bg.data(),count,output);
        } else {
            std::vector<T> neg(count);
            for(std::size_t i=0;i<count;++i)neg[i]=-input[i];
            auto bg=rolling_ball(neg.data(),g,static_cast<const T*>(nullptr),radius,nansafe,workers);
            for(std::size_t i=0;i<count;++i)output[i]=-bg[i];
        }
        return;
    }

    const std::size_t su=static_cast<std::size_t>(shrink);
    std::vector<std::size_t> coarse_shape(ndim);
    std::size_t coarse_count=1;
    for(std::size_t d=0;d<ndim;++d) {
        coarse_shape[d]=(shape[d]+su-1)/su;
        coarse_count*=coarse_shape[d];
    }
    std::vector<std::size_t> coarse_strides(ndim,1);
    for(std::size_t d=ndim;d-->1;) {
        coarse_strides[d-1]=coarse_strides[d]*coarse_shape[d];
    }

    std::vector<T> coarse_in(coarse_count,T(0));
    std::vector<std::uint8_t> seen(coarse_count,0);
    std::vector<std::size_t> coord(ndim,0);
    std::size_t cidx=0;
    for(std::size_t i=0;i<count;++i) {
        const T val=light_background?-input[i]:input[i];
        if(!seen[cidx]) {
            seen[cidx]=1;
            coarse_in[cidx]=val;
        } else {
            const T cur=coarse_in[cidx];
            if(cur>val||(nansafe&&std::isnan(val))) {
                if(!(nansafe&&std::isnan(cur)))coarse_in[cidx]=val;
            }
        }
        if(i+1==count)break;
        for(std::size_t d=ndim;d-->0;) {
            const std::size_t prev_c=coord[d]/su;
            if(++coord[d]<shape[d]) {
                const std::size_t next_c=coord[d]/su;
                if(next_c!=prev_c)cidx+=coarse_strides[d];
                break;
            }
            cidx-=prev_c*coarse_strides[d];
            coord[d]=0;
        }
    }

    const T inv_shrink=static_cast<T>(1.0/static_cast<double>(shrink));
    for(std::size_t i=0;i<coarse_count;++i)coarse_in[i]*=inv_shrink;

    const auto cg=contiguous_geometry<T>(coarse_shape);
    auto cur=rolling_ball(
        coarse_in.data(),cg,static_cast<const T*>(nullptr),
        radius/static_cast<double>(shrink),nansafe,workers);
    const T scale_back=static_cast<T>(light_background?-double(shrink):double(shrink));
    for(std::size_t i=0;i<coarse_count;++i)cur[i]*=scale_back;

    // Separable ND multilinear upsampling from coarse_shape to shape.
    std::vector<std::size_t> cur_shape=coarse_shape;
    std::size_t cur_count=coarse_count;
    for(std::size_t axis=ndim;axis-->0;) {
        const std::size_t clen=cur_shape[axis];
        const std::size_t flen=shape[axis];
        if(clen==flen)continue;

        std::vector<std::size_t> next_shape=cur_shape;
        next_shape[axis]=flen;
        const std::size_t next_count=(cur_count/clen)*flen;
        std::vector<T> next_buf(next_count);

        std::vector<double> centers(clen);
        for(std::size_t c=0;c<clen;++c) {
            const std::size_t lo=c*su;
            const std::size_t hi=std::min(flen,(c+1)*su)-1;
            centers[c]=0.5*static_cast<double>(lo+hi);
        }
        std::vector<std::size_t> c0(flen),c1(flen);
        std::vector<double> wt(flen);
        std::size_t cursor=0;
        for(std::size_t x=0;x<flen;++x) {
            const double dx=static_cast<double>(x);
            if(clen==1||dx<=centers[0]) {
                c0[x]=0;c1[x]=0;wt[x]=0.0;
            } else if(dx>=centers[clen-1]) {
                c0[x]=clen-1;c1[x]=clen-1;wt[x]=0.0;
            } else {
                while(cursor+1<clen && centers[cursor+1]<dx)++cursor;
                c0[x]=cursor;
                c1[x]=cursor+1;
                const double denom=centers[cursor+1]-centers[cursor];
                wt[x]=denom>0.0?(dx-centers[cursor])/denom:0.0;
            }
        }

        std::size_t stride=1;
        for(std::size_t e=axis+1;e<ndim;++e)stride*=cur_shape[e];
        const std::size_t in_span=clen*stride;
        const std::size_t out_span=flen*stride;
        const std::size_t lines=cur_count/clen;
        for(std::size_t line=0;line<lines;++line) {
            const std::size_t block=line/stride;
            const std::size_t rem=line%stride;
            const std::size_t in_base=block*in_span+rem;
            const std::size_t out_base=block*out_span+rem;
            for(std::size_t x=0;x<flen;++x) {
                const double a=static_cast<double>(cur[in_base+c0[x]*stride]);
                const double b=static_cast<double>(cur[in_base+c1[x]*stride]);
                next_buf[out_base+x*stride]=static_cast<T>((1.0-wt[x])*a+wt[x]*b);
            }
        }
        cur=std::move(next_buf);
        cur_shape=std::move(next_shape);
        cur_count=next_count;
    }

    std::copy_n(cur.data(),count,output);
}

template void rolling_ball_fast_into<float>(
    const float*,float*,std::span<const std::size_t>,double,int,bool,bool,int);
template void rolling_ball_fast_into<double>(
    const double*,double*,std::span<const std::size_t>,double,int,bool,bool,int);

}
