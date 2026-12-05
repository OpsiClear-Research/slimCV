#include "slimcv/local_threshold.hpp"
#include "border_index.hpp"
#include "slimcv/gaussian_nd.hpp"
#include "checked_math.hpp"
#include "slimcv/runtime.hpp"
#include "local_threshold_detail.hpp"
#include "execution.hpp"
#include "simd.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>

namespace slimcv {
namespace {
std::size_t multiply(std::size_t a,std::size_t b) {
    const auto limit=std::size_t(std::numeric_limits<std::ptrdiff_t>::max())/sizeof(double);
    std::size_t out;
    if (!slimcv::detail::try_multiply(a, b, limit, out)) throw std::overflow_error("local threshold shape is too large");
    return out;
}
std::vector<std::size_t> strides(const std::vector<std::size_t>& shape) {
    std::vector<std::size_t> result(shape.size(),1);
    for(std::size_t i=shape.size();i-->1;)result[i-1]=multiply(result[i],shape[i]);
    return result;
}
std::size_t reflection(std::ptrdiff_t index,std::size_t length) {
    if(length<=1)return 0;
    return static_cast<std::size_t>(detail::map_border_index(index,length,GaussianBorder::mirror));
}
void prefix_pair(double* sums,double* squares,const std::vector<std::size_t>& shape,std::size_t count) {
    const auto pitch=strides(shape);
    const auto workers=detail::active_workers(count);
    const bool vectorized=has_avx2();
    for(std::size_t axis=0;axis<shape.size();++axis) {
        const auto length=shape[axis],inner=pitch[axis],outer=count/(length*inner);
        const auto chunks=(inner+7)/8;
        detail::partition(outer*chunks,workers,[&](auto begin,auto end,auto) {
            for(auto block=begin;block<end;++block) {
                const auto column=(block%chunks)*8;
                const auto offset=(block/chunks)*length*inner+column;
                const auto lanes=std::min(std::size_t(8),inner-column);
                std::size_t done=0;
#ifdef SLIMCV_AVX2
                if(vectorized && lanes>=4)done=simd::local_prefix_columns(sums+offset,squares+offset,length,inner,lanes);
#else
                (void)vectorized;
#endif
                if(done<lanes)for(std::size_t row=1;row<length;++row) {
                    const auto current=offset+row*inner,previous=current-inner;
                    for(auto lane=done;lane<lanes;++lane) {
                        sums[current+lane]+=sums[previous+lane];
                        squares[current+lane]+=squares[previous+lane];
                    }
                }
            }
        });
    }
}

template<class F,class Output> void finish_row(const double* const* mean_views,const double* const* square_views,
    const int* signs,std::size_t corners,Output* output,std::size_t width,std::size_t area,
    LocalThreshold method,const LocalThresholdParameters& parameters) {
    std::size_t x=0;
#ifdef SLIMCV_AVX2
    if(has_avx2())x=simd::local_threshold_rows(mean_views,square_views,signs,corners,
        output,width,area,std::is_same_v<F,float>,std::is_same_v<Output,double>,method,parameters);
#endif
    for(;x<width;++x) {
        double sum=signs[0]>0 ? mean_views[0][x] : -mean_views[0][x];
        double square=signs[0]>0 ? square_views[0][x] : -square_views[0][x];
        for(std::size_t corner=1;corner<corners;++corner) {
            sum+=signs[corner]>0 ? mean_views[corner][x] : -mean_views[corner][x];
            square+=signs[corner]>0 ? square_views[corner][x] : -square_views[corner][x];
        }
        const F mean=detail::local_divide<F>(sum,area,parameters.divide_double);
        const F mean_square=detail::local_divide<F>(square,area,parameters.divide_double);
        const F variance=F(mean_square-F(mean*mean));
        const F sd=std::sqrt(std::isnan(variance) ? variance : std::max(F(0),variance));
        output[x]=Output(detail::local_formula(mean,sd,method,parameters));
    }
}

template<class F,class Output> void finish(const double* sums,const double* squares,Output* output,
    const std::vector<std::size_t>& shape,const std::vector<std::size_t>& padded_shape,
    const std::vector<std::size_t>& window,std::size_t count,std::size_t area,
    LocalThreshold method,const LocalThresholdParameters& parameters) {
    const auto dims=shape.size(),corners=std::size_t(1)<<dims;
    const auto pitch=strides(padded_shape);
    std::vector<std::size_t> offsets(corners);std::vector<int> signs(corners);
    for(std::size_t mask=0;mask<corners;++mask) {
        std::size_t bits=0;
        for(std::size_t axis=0;axis<dims;++axis) {
            if(mask & (std::size_t(1)<<(dims-axis-1))) {offsets[mask]+=window[axis]*pitch[axis];++bits;}
        }
        signs[mask]=dims%2==bits%2 ? 1 : -1;
    }
    const auto width=shape.back(),rows=count/width;
    detail::partition(rows,detail::active_workers(count),[&](auto begin,auto end,auto) {
        std::vector<const double*> mean_views(corners),square_views(corners);
        for(auto row=begin;row<end;++row) {
            auto remainder=row;std::size_t base=0;
            for(std::size_t axis=dims-1;axis-->0;) {
                base+=(remainder%shape[axis])*pitch[axis];remainder/=shape[axis];
            }
            for(std::size_t corner=0;corner<corners;++corner) {
                mean_views[corner]=sums+base+offsets[corner];
                square_views[corner]=squares+base+offsets[corner];
            }
            finish_row<F>(mean_views.data(),square_views.data(),signs.data(),corners,
                output+row*width,width,area,method,parameters);
        }
    });
}

template<class Input,bool Boolean,class F,class Output>
void stream_2d(const Input* input,Output* output,const std::vector<std::size_t>& shape,
    const std::vector<std::size_t>& window,const std::vector<std::vector<std::size_t>>& maps,
    std::size_t area,int workers,LocalThreshold method,const LocalThresholdParameters& parameters) {
    const auto height=shape[0],width=shape[1],pitch=maps[1].size(),depth=window[0]+1;
    const auto ring_size=multiply(depth,pitch);
    std::unique_ptr<double[]> sums(new double[ring_size]),squares(new double[ring_size]);
    std::vector<double> columns(pitch),square_columns(pitch);
    const auto advance=[&](std::size_t r) {
        const auto* source=input+maps[0][r];
        auto* sum=sums.get()+(r%depth)*pitch;
        auto* square=squares.get()+(r%depth)*pitch;
        for(std::size_t x=0;x<pitch;++x) {
            const auto raw=source[maps[1][x]];
            const F value=Boolean ? F(raw!=0) : F(raw);
            const double v=double(value),v2=double(F(value*value));
            columns[x]=r ? v+columns[x] : v;
            square_columns[x]=r ? v2+square_columns[x] : v2;
        }
        sum[0]=columns[0];square[0]=square_columns[0];
        for(std::size_t x=1;x<pitch;++x) {
            sum[x]=columns[x]+sum[x-1];
            square[x]=square_columns[x]+square[x-1];
        }
    };
    const auto finish_at=[&](std::size_t row,const double* top,const double* top_square) {
        const auto bottom=((row+window[0])%depth)*pitch;
        const double* const mean_views[]{top,top+window[1],sums.get()+bottom,sums.get()+bottom+window[1]};
        const double* const square_views[]{top_square,top_square+window[1],squares.get()+bottom,squares.get()+bottom+window[1]};
        const int signs[]{1,-1,-1,1};
        finish_row<F>(mean_views,square_views,signs,4,output+row*width,width,area,method,parameters);
    };

    for(std::size_t r=0;r<window[0];++r)advance(r);
#ifdef _OPENMP
    if(workers>1) {
        const auto tile=std::min({depth,height,std::size_t(32)});
        // Save the upper corners that advancing a tile would overwrite.
        // Lower corners remain in the ring until the entire tile is done.
        const auto saved_size=multiply(tile-1,pitch);
        std::unique_ptr<double[]> saved(new double[saved_size]),saved_squares(new double[saved_size]);
        detail::partition(height,workers,[&](auto,auto,auto) {
            for(std::size_t first=0;first<height;first+=tile) {
                const auto length=std::min(tile,height-first);
                #pragma omp master
                {
                    for(std::size_t i=0;i+1<length;++i) {
                        const auto offset=((first+i)%depth)*pitch;
                        std::copy_n(sums.get()+offset,pitch,saved.get()+i*pitch);
                        std::copy_n(squares.get()+offset,pitch,saved_squares.get()+i*pitch);
                    }
                    for(std::size_t i=0;i<length;++i)advance(first+i+window[0]);
                }
                #pragma omp barrier
                const auto limit=static_cast<std::ptrdiff_t>(length);
                #pragma omp for schedule(static)
                for(std::ptrdiff_t i=0;i<limit;++i) {
                    const auto row=first+std::size_t(i);
                    const auto offset=(row%depth)*pitch;
                    const bool copied=i+1<limit;
                    finish_at(row,copied ? saved.get()+std::size_t(i)*pitch : sums.get()+offset,
                        copied ? saved_squares.get()+std::size_t(i)*pitch : squares.get()+offset);
                }
            }
        });
        return;
    }
#else
    (void)workers;
#endif
    for(std::size_t row=0;row<height;++row) {
        advance(row+window[0]);
        const auto offset=(row%depth)*pitch;
        finish_at(row,sums.get()+offset,squares.get()+offset);
    }
}

template<class Input,bool Boolean=false> void execute(const Input* input,void* output,
    const std::vector<std::size_t>& shape,const std::vector<std::size_t>& window,
    LocalThreshold method,const LocalThresholdParameters& parameters) {
    using F=std::conditional_t<std::is_same_v<Input,float>,float,double>;
    const auto dims=shape.size();auto padded=shape;
    std::size_t count=1,padded_count=1,area=1;
    const auto source_pitch=strides(shape);
    std::vector<std::vector<std::size_t>> maps(dims);
    for(std::size_t axis=0;axis<dims;++axis) {
        if(window[axis]>std::size_t(std::numeric_limits<std::ptrdiff_t>::max())-shape[axis])throw std::overflow_error("padded shape overflow");
        padded[axis]+=window[axis];
        count=multiply(count,shape[axis]);padded_count=multiply(padded_count,padded[axis]);area=multiply(area,window[axis]);
        maps[axis].resize(padded[axis]);
        for(std::size_t i=0;i<padded[axis];++i)
            maps[axis][i]=reflection(std::ptrdiff_t(i)-std::ptrdiff_t(window[axis]/2+1),shape[axis])*source_pitch[axis];
    }
    const bool wide_output=!std::is_same_v<F,float> || parameters.k_double ||
        (method==LocalThreshold::sauvola && parameters.r_double);
    if(dims==2) {
        const auto in_address=reinterpret_cast<std::uintptr_t>(input);
        const auto out_address=reinterpret_cast<std::uintptr_t>(output);
        const bool overlaps=in_address<=out_address ? out_address-in_address<count*sizeof(Input) :
            in_address-out_address<count*(wide_output ? sizeof(double) : sizeof(float));
        // The full prefix path consumes all input before writing overlapping output.
        if(!overlaps) {
            const int workers=detail::active_workers(count);
            if(wide_output)stream_2d<Input,Boolean,F>(input,static_cast<double*>(output),shape,window,maps,area,workers,method,parameters);
            else stream_2d<Input,Boolean,F>(input,static_cast<float*>(output),shape,window,maps,area,workers,method,parameters);
            return;
        }
    }
    std::unique_ptr<double[]> sums(new double[padded_count]),squares(new double[padded_count]);
    const auto width=padded.back(),rows=padded_count/width;
    detail::partition(rows,detail::active_workers(padded_count),[&](auto begin,auto end,auto) {
        for(auto row=begin;row<end;++row) {
            auto remainder=row;std::size_t source=0;
            for(std::size_t axis=dims-1;axis-->0;) {source+=maps[axis][remainder%padded[axis]];remainder/=padded[axis];}
            for(std::size_t x=0;x<width;++x) {
                const auto raw=input[source+maps.back()[x]];
                const F value=Boolean ? F(raw!=0) : F(raw);
                sums[row*width+x]=double(value);squares[row*width+x]=double(F(value*value));
            }
        }
    });
    prefix_pair(sums.get(),squares.get(),padded,padded_count);
    if constexpr(std::is_same_v<F,float>) {
        if(wide_output)finish<F>(sums.get(),squares.get(),static_cast<double*>(output),shape,padded,window,count,area,method,parameters);
        else finish<F>(sums.get(),squares.get(),static_cast<float*>(output),shape,padded,window,count,area,method,parameters);
    } else finish<F>(sums.get(),squares.get(),static_cast<double*>(output),shape,padded,window,count,area,method,parameters);
}
}
void local_threshold_into(const void* input,void* output,PixelType type,const std::vector<std::size_t>& shape,
    const std::vector<std::size_t>& window,LocalThreshold method,const LocalThresholdParameters& parameters) {
    if(!input || !output || shape.empty() || shape.size()!=window.size() || shape.size()>=sizeof(std::size_t)*8)
        throw std::invalid_argument("nonempty matching shape/window and nonnull buffers required");
    if(method!=LocalThreshold::niblack && method!=LocalThreshold::sauvola)throw std::invalid_argument("invalid local threshold method");
    auto p=parameters;
    if(method==LocalThreshold::sauvola && std::isnan(p.r)) {
        p.r=(type==PixelType::float32 || type==PixelType::float64) ? 1. :
            type==PixelType::boolean ? .5 : std::ldexp(1.,int(pixel_size(type)*8)-1)-.5;
    }
    if(!std::isfinite(p.k) || (method==LocalThreshold::sauvola && (!std::isfinite(p.r) || p.r==0)))
        throw std::invalid_argument("finite scalar parameters and nonzero r required");
    for(std::size_t axis=0;axis<shape.size();++axis)
        if(!shape[axis] || !window[axis] || window[axis]%2==0)throw std::invalid_argument("positive shape and odd windows required");
    if(type==PixelType::boolean) {execute<std::uint8_t,true>(static_cast<const std::uint8_t*>(input),output,shape,window,method,p);return;}
#define LOCAL_CASE(tag,ctype) case PixelType::tag:execute(static_cast<const ctype*>(input),output,shape,window,method,p);return;
    switch(type) {
    LOCAL_CASE(uint8,std::uint8_t) LOCAL_CASE(int8,std::int8_t)
    LOCAL_CASE(uint16,std::uint16_t) LOCAL_CASE(int16,std::int16_t)
    LOCAL_CASE(uint32,std::uint32_t) LOCAL_CASE(int32,std::int32_t)
    LOCAL_CASE(uint64,std::uint64_t) LOCAL_CASE(int64,std::int64_t)
    LOCAL_CASE(float32,float) LOCAL_CASE(float64,double)
    default:throw std::invalid_argument("unsupported local threshold input type");
    }
#undef LOCAL_CASE
}
}
