#include "slimcv/adaptive.hpp"
#include "border_index.hpp"
#include "slimcv/runtime.hpp"
#include "execution.hpp"
#include "numpy_pairwise.hpp"
#include "separable_stencil.hpp"
#include "simd.hpp"
#include "uniform_filter.hpp"
#include <atomic>
#include <cfenv>
#if defined(__SSE2__) || defined(_M_X64) || defined(_M_IX86_FP)
#include <xmmintrin.h>
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>

namespace slimcv { namespace {
std::size_t checked_product(std::size_t a,std::size_t b) {
    if(b && a>std::size_t(std::numeric_limits<std::ptrdiff_t>::max())/sizeof(double)/b)throw std::overflow_error("adaptive dimensions overflow");
    return a*b;
}
std::vector<std::size_t> strides(const std::vector<std::size_t>& shape) {
    std::vector<std::size_t> out(shape.size(),1);
    for(auto i=shape.size();i-->1;)out[i-1]=checked_product(out[i],shape[i]);
    return out;
}
// Only the new single-axis primitive enables capture; old adaptive calls
// instantiate the disabled scope and retain their arithmetic/state behavior.
bool uniform_environment() {
    if(std::fegetround()!=FE_TONEAREST)return false;
#if defined(__SSE2__) || defined(_M_X64) || defined(_M_IX86_FP)
    if(_mm_getcsr()&0x8040)return false;
#endif
    return true;
}
template<bool Enabled> class MeanCapture {
    std::fenv_t saved_;std::atomic<bool>* refused_;bool active_=false,ready_=true;
public:
    explicit MeanCapture(std::atomic<bool>* refused):refused_(refused) {
        if constexpr(Enabled){active_=std::feholdexcept(&saved_)==0;ready_=active_&&uniform_environment();if(!ready_)refused_->store(true);}
    }
    bool ready()const{return ready_;}
    ~MeanCapture(){if constexpr(Enabled)if(active_){if(std::fetestexcept(FE_INVALID|FE_DIVBYZERO|FE_OVERFLOW|FE_UNDERFLOW))refused_->store(true);std::fesetenv(&saved_);}}
};

template<class T,bool Guard=false> void mean_axis(const T* input,T* output,std::size_t count,std::span<const std::size_t> shape,
    std::size_t axis,std::size_t window,GaussianBorder border,double cval,int workers,std::atomic<bool>* refused=nullptr) {
    const auto [length,step]=detail::axis_layout(shape.data(),shape.size(),axis);
    if(window>std::size_t(std::numeric_limits<std::ptrdiff_t>::max())-length)throw std::overflow_error("adaptive window overflow");
    const auto padded=length+window-1,lines=count/length,groups=(lines+3)/4;
    std::vector<std::ptrdiff_t> mapping(padded);
    detail::fill_border_map(mapping,-std::ptrdiff_t(window/2),length,border);
    if(axis==0) {
        // Independent first-axis lines already occupy adjacent memory lanes.
        // Stream them directly instead of packing and scattering full lines.
        detail::partition(groups,std::min(workers,int(std::min(groups,std::size_t(std::numeric_limits<int>::max())))),[&](auto begin,auto end,auto) {
            MeanCapture<Guard> capture(refused);if(!capture.ready())return;
            auto column=begin*4;const auto stop=std::min(end*4,lines);
#ifdef SLIMCV_AVX2
            if(has_avx2())column=simd::adaptive_mean_columns(input,output,length,step,window,mapping.data(),column,stop,cval,std::is_same_v<T,float>);
#endif
            for(;column<stop;++column) {
                auto load=[&](std::ptrdiff_t row){return row<0 ? cval : double(input[std::size_t(row)*step+column]);};
                double total=0;for(std::size_t k=0;k<window;++k)total+=load(mapping[k]);
                output[column]=T(total/double(window));
                for(std::size_t x=1;x<length;++x){total+=load(mapping[x+window-1])-load(mapping[x-1]);output[x*step+column]=T(total/double(window));}
            }
        });return;
    }
    const auto team=groups<std::size_t(workers) ? int(groups) : workers;
    const auto capacity=std::min(std::size_t(4),lines);
    detail::partition(groups,team,[&](auto begin,auto end,auto) {
        std::vector<double> buffer(checked_product(padded,capacity)),result(checked_product(length,capacity));
        MeanCapture<Guard> capture(refused);if(!capture.ready())return;
        for(auto group=begin;group<end;++group) {
            const auto first=group*4,lanes=std::min(std::size_t(4),lines-first);
            std::size_t base[4]{};
            for(std::size_t lane=0;lane<lanes;++lane){const auto line=first+lane;base[lane]=(line/step)*length*step+line%step;}
            for(std::size_t x=0;x<padded;++x)for(std::size_t lane=0;lane<lanes;++lane)
                buffer[x*lanes+lane]=mapping[x]<0 ? cval : double(input[base[lane]+std::size_t(mapping[x])*step]);
            bool done=false;
#ifdef SLIMCV_AVX2
            if(has_avx2() && lanes==4){simd::adaptive_mean4(buffer.data(),result.data(),length,window);done=true;}
#endif
            if(!done)for(std::size_t lane=0;lane<lanes;++lane) {
                double total=0;for(std::size_t x=0;x<window;++x)total+=buffer[x*lanes+lane];
                result[lane]=total/double(window);
                for(std::size_t x=1;x<length;++x){total+=buffer[(x+window-1)*lanes+lane]-buffer[(x-1)*lanes+lane];result[x*lanes+lane]=total/double(window);}
            }
            for(std::size_t x=0;x<length;++x)for(std::size_t lane=0;lane<lanes;++lane)output[base[lane]+x*step]=T(result[x*lanes+lane]);
        }
    });
}
template<class T> void median(const T* input,T* output,std::size_t count,const std::vector<std::size_t>& shape,
    const std::vector<std::size_t>& window,GaussianBorder border,double cval,int workers,bool zero_strides) {
    std::size_t area=1;std::vector<std::size_t> padded(shape.size());
    for(std::size_t d=0;d<shape.size();++d){area=checked_product(area,window[d]);if(window[d]>std::size_t(std::numeric_limits<std::ptrdiff_t>::max())-shape[d])throw std::overflow_error("adaptive padding overflow");padded[d]=shape[d]+window[d]-1;}
    if(area==1){std::copy_n(input,count,output);return;}
    if(count==1){output[0]=border==GaussianBorder::constant ? T(cval) : input[0];return;}
    if(zero_strides) {
        // SciPy's zero-stride offset table has sentinel=max_size*0+1.
        // Mapped coordinate 1 consequently selects cval even in nonconstant
        // modes. Interior coordinates share the table at the window center.
        const auto ip=strides(shape);std::vector<std::vector<std::size_t>> valid(shape.size());
        for(std::size_t d=0;d<shape.size();++d){valid[d].resize(shape[d]);for(std::size_t x=0;x<shape[d];++x){const auto radius=window[d]/2;const auto representative=window[d]>=shape[d] || x<radius || x>=shape[d]-radius ? x : radius;for(std::size_t k=0;k<window[d];++k){const auto coordinate=detail::map_border_index(std::ptrdiff_t(representative)+std::ptrdiff_t(k)-std::ptrdiff_t(radius),shape[d],border);valid[d][x]+=coordinate>=0 && coordinate!=1;}}}
        const double value=input[0];
        detail::partition(count,workers,[&](auto begin,auto end,auto){for(auto i=begin;i<end;++i){auto remainder=i;std::size_t good=1;for(std::size_t d=0;d<shape.size();++d){good*=valid[d][remainder/ip[d]];remainder%=ip[d];}const bool select_value=value<cval ? area/2<good : area/2>=area-good;output[i]=T(select_value ? value : cval);}});
        return;
    }
    const auto pp=strides(padded),ip=strides(shape);
    std::size_t padded_count=1;for(auto n:padded)padded_count=checked_product(padded_count,n);
    std::vector<T> storage(padded_count);
    detail::partition(padded_count,workers,[&](auto begin,auto end,auto) {
        for(auto i=begin;i<end;++i) {
            auto remainder=i;std::size_t position=0;bool constant=false;
            for(std::size_t d=0;d<shape.size();++d){const auto coordinate=remainder/pp[d];remainder%=pp[d];const auto x=detail::map_border_index(std::ptrdiff_t(coordinate)-std::ptrdiff_t(window[d]/2),shape[d],border);if(x<0){constant=true;break;}position+=std::size_t(x)*ip[d];}
            storage[i]=constant ? T(cval) : input[position];
        }
    });
    std::vector<std::size_t> offsets(area);
    for(std::size_t tap=0;tap<area;++tap){auto remainder=tap;for(auto d=shape.size();d-->0;){offsets[tap]+=(remainder%window[d])*pp[d];remainder/=window[d];}}
    if(shape.size()==2 && window[0]==3 && window[1]==3) {
        detail::partition(shape[0],workers,[&](auto begin,auto end,auto) {
            for(auto row=begin;row<end;++row){std::size_t done=0;
#ifdef SLIMCV_AVX2
                if(has_avx2())done=simd::adaptive_median9(storage.data()+row*pp[0],output+row*shape[1],shape[1],pp[0],std::is_same_v<T,float>);
#endif
                for(auto x=done;x<shape[1];++x){T values[9];for(std::size_t k=0;k<9;++k)values[k]=storage[row*pp[0]+x+offsets[k]];std::nth_element(values,values+4,values+9);output[row*shape[1]+x]=values[4];}
            }
        });return;
    }
    detail::partition(count,workers,[&](auto begin,auto end,auto) {
        std::vector<T> values(area);
        for(auto i=begin;i<end;++i){auto remainder=i;std::size_t base=0;for(std::size_t d=0;d<shape.size();++d){base+=(remainder/ip[d])*pp[d];remainder%=ip[d];}for(std::size_t tap=0;tap<area;++tap)values[tap]=storage[base+offsets[tap]];std::nth_element(values.begin(),values.begin()+std::ptrdiff_t(area/2),values.end());output[i]=values[area/2];}
    });
}
template<class T> void run(const T* input,T* output,std::size_t count,const std::vector<std::size_t>& shape,
    const std::vector<std::size_t>& window,const std::vector<GaussianBorder>& modes,AdaptiveMethod method,double cval,bool zero_strides) {
    const auto workers=detail::active_workers(count);
    if(method==AdaptiveMethod::median){median(input,output,count,shape,window,modes.empty()?GaussianBorder::reflect:modes[0],cval,workers,zero_strides);return;}
    const auto active=std::count_if(window.begin(),window.end(),[](auto w){return w>1;});
    if(!active){std::copy_n(input,count,output);return;}
    std::vector<T> scratch;
    if(active>1)scratch.resize(count);
    std::size_t axis=0;
    detail::run_pass_chain(input,output,scratch.data(),std::size_t(active),
        [&](std::size_t,const T* current,T* destination){
            while(window[axis]<=1)++axis;
            mean_axis(current,destination,count,shape,axis,window[axis],modes[axis],cval,workers);
            ++axis;
            return true;
        });
}
template<class T,class U> void offset(const T* input,U* output,std::size_t count,double value) {
    const U scalar=U(value);
    detail::partition(count,detail::active_workers(count),[&](auto begin,auto end,auto) {
#ifdef SLIMCV_AVX2
        if(has_avx2())begin+=simd::adaptive_offset(input+begin,output+begin,end-begin,std::is_same_v<T,float>,std::is_same_v<U,float>,value);
#endif
        for(auto i=begin;i<end;++i)output[i]=U(U(input[i])-scalar);
    });
}
}}
namespace slimcv {
void adaptive_filter_into(const void* input,void* output,PixelType type,const std::vector<std::size_t>& shape,
    const std::vector<std::size_t>& window,const std::vector<GaussianBorder>& modes,AdaptiveMethod method,double cval,bool zero_strides) {
    if(shape.size()!=window.size() || shape.size()!=modes.size())throw std::invalid_argument("adaptive rank mismatch");
    if(type!=PixelType::float32 && type!=PixelType::float64)throw std::invalid_argument("adaptive floating input required");
    if(method!=AdaptiveMethod::mean && method!=AdaptiveMethod::median)throw std::invalid_argument("unknown adaptive method");
    for(std::size_t d=0;d<shape.size();++d)if(!window[d] || unsigned(modes[d])>4)throw std::invalid_argument("invalid adaptive window or mode");
    if(method==AdaptiveMethod::median)for(std::size_t d=0;d<shape.size();++d)if(window[d]%2==0 || (std::any_of(window.begin(),window.end(),[](auto w){return w>1;}) && modes[d]!=modes[0]))throw std::invalid_argument("median requires odd windows and one border mode");
    if(std::find(shape.begin(),shape.end(),0)!=shape.end())return;
    std::size_t count=1;for(auto n:shape)count=checked_product(count,n);
    if(!count)return;
    if(!input || !output)throw std::invalid_argument("nonnull adaptive buffers required");
    if(type==PixelType::float32)run(static_cast<const float*>(input),static_cast<float*>(output),count,shape,window,modes,method,cval,zero_strides);
    else run(static_cast<const double*>(input),static_cast<double*>(output),count,shape,window,modes,method,cval,zero_strides);
}
void adaptive_offset_into(const void* input,void* output,std::size_t count,PixelType source,PixelType target,double value) {
    if((source!=PixelType::float32 && source!=PixelType::float64)||(target!=PixelType::float32 && target!=PixelType::float64))throw std::invalid_argument("adaptive floating offset required");
    if(!count)return;
    if(!input || !output)throw std::invalid_argument("nonnull adaptive offset buffers required");
    checked_product(count,1);
    if(source==PixelType::float32){if(target==PixelType::float32)offset(static_cast<const float*>(input),static_cast<float*>(output),count,value);else offset(static_cast<const float*>(input),static_cast<double*>(output),count,value);}
    else {if(target==PixelType::float32)offset(static_cast<const double*>(input),static_cast<float*>(output),count,value);else offset(static_cast<const double*>(input),static_cast<double*>(output),count,value);}
}
}

namespace slimcv::detail {
namespace {
template<class T> bool uniform_input(const T* input,std::size_t count) {
    using Word=std::conditional_t<sizeof(T)==4,std::uint32_t,std::uint64_t>;
    constexpr Word sign=sizeof(T)==4?Word(0x80000000u):Word(UINT64_C(0x8000000000000000));
    constexpr Word exponent=sizeof(T)==4?Word(0x7f800000u):Word(UINT64_C(0x7ff0000000000000));
    constexpr Word extreme=sizeof(T)==4?Word(0x7e7fffffu):Word(UINT64_C(0x7fcfffffffffffff));
    for(std::size_t i=0;i<count;++i){Word bits;std::memcpy(&bits,input+i,sizeof(T));bits&=~sign;
        if((bits&exponent)==exponent||(!(bits&exponent)&&bits)||bits>=extreme)return false;}
    return true;
}
template<class T> bool uniform(const void* input,void* output,std::size_t count,
    std::span<const std::size_t> shape,std::size_t axis,std::size_t window,int workers) {
    if(!uniform_environment()||!uniform_input(static_cast<const T*>(input),count))return false;
    std::atomic<bool> refused{false};
    mean_axis<T,true>(static_cast<const T*>(input),static_cast<T*>(output),count,shape,axis,window,
                      GaussianBorder::reflect,0.,count>=parallel_min?workers:1,&refused);
    return !refused.load();
}

// scikit-image 0.26.0 measure.blur_effect: convolve accumulates the six
// nonzero taps in C order in double, then rounds to the image dtype *before*
// the maximum with a NumPy float64 epsilon. A separable Sobel changes words.
template<bool Vertical, class Sum, class T>
inline Sum blur_edge(const T* top, std::size_t pitch) {
    const auto* bottom = top + 2 * pitch;
    double value = -.25 * top[0];
    if constexpr (Vertical) {
        value -= .5 * top[1];
        value -= .25 * top[2];
        value += .25 * bottom[0];
        value += .5 * bottom[1];
    } else {
        const auto* middle = top + pitch;
        value += .25 * top[2];
        value -= .5 * middle[0];
        value += .5 * middle[2];
        value -= .25 * bottom[0];
    }
    value += .25 * bottom[2];
    return std::max(Sum(std::numeric_limits<double>::epsilon()), Sum(std::abs(T(value))));
}

template<bool Vertical, class T, class Sum>
std::array<Sum, 2> blur_block(const T* input, const T* filtered, std::size_t cols,
                              std::size_t first, std::size_t count, Sum* terms) {
    const auto width = cols - 3;
    auto* delta = terms + count;
    // The first stencil of the crop starts at (1, 1); no reflected Sobel
    // samples or discarded border gradients are needed.
    auto row = (first / width + 1) * cols + 1;
    auto x = first % width;
    for (std::size_t i = 0; i < count; row += cols, x = 0) {
        const auto run = std::min(width - x, count - i);
        const auto* src = input + row + x;
        const auto* mean = filtered + row + x;
        for (std::size_t j = 0; j < run; ++j) {
            const Sum sharp = blur_edge<Vertical, Sum>(src + j, cols);
            const Sum smooth = blur_edge<Vertical, Sum>(mean + j, cols);
            terms[i + j] = sharp;
            delta[i + j] = std::max(Sum(0), sharp - smooth);
        }
        i += run;
    }
    return {pairwise_sum<Sum>(count, [terms](auto i) { return terms[i]; }),
            pairwise_sum<Sum>(count, [delta](auto i) { return delta[i]; })};
}
}

template<class T, class Sum>
bool blur_effect_2d(const T* input, std::size_t rows, std::size_t cols, std::size_t window,
                    std::size_t block, Sum* scores) {
    const auto count = checked_product(rows, cols);
    if (window > 100000 || !uniform_environment() || !uniform_input(input, count)) return false;
    const std::size_t shape[]{rows, cols};
    const auto crop = (rows - 3) * (cols - 3);
    const auto blocks = 1 + (crop - 1) / block;
    const int workers = active_workers(count);
    const int team = int(std::min(blocks, std::size_t(workers)));
    // Reuse one typed mean plane for both axes. Only the current NumPy span
    // of sharp and delta terms is live per worker, not two gradient images.
    auto filtered = std::make_unique_for_overwrite<T[]>(count);
    auto scratch = std::make_unique_for_overwrite<Sum[]>(2 * block * team);
    auto partial = team > 1 ? std::make_unique_for_overwrite<std::array<Sum, 2>[]>(blocks) : nullptr;
    std::atomic<bool> refused{false};
    {
        MeanCapture<true> caller(&refused);
        if (!caller.ready()) return false;
        for (std::size_t axis = 0; axis < 2; ++axis) {
            mean_axis<T, true>(input, filtered.get(), count, shape, axis, window,
                               GaussianBorder::reflect, 0., workers, &refused);
            if (refused.load()) return false;
            Sum m1 = 0, m2 = 0;
            partition(blocks, team, [&](auto begin, auto end, auto worker) {
                MeanCapture<true> capture(&refused);
                if (!capture.ready()) return;
                auto* terms = scratch.get() + worker * 2 * block;
                for (auto k = begin; k < end; ++k) {
                    const auto first = k * block, n = std::min(block, crop - first);
                    const auto sums = axis == 0
                        ? blur_block<true>(input, filtered.get(), cols, first, n, terms)
                        : blur_block<false>(input, filtered.get(), cols, first, n, terms);
                    if (team > 1) partial[k] = sums;
                    else { m1 += sums[0]; m2 += sums[1]; }
                }
            });
            if (refused.load()) return false;
            // Keep the provider's order even if the team size changes.
            if (team > 1) {
                for (std::size_t k = 0; k < blocks; ++k) {
                    m1 += partial[k][0];
                    m2 += partial[k][1];
                }
            }
            scores[axis] = std::abs(m1 - m2) / m1;
        }
    }
    return !refused.load();
}
template bool blur_effect_2d(const float*, std::size_t, std::size_t, std::size_t, std::size_t, float*);
template bool blur_effect_2d(const float*, std::size_t, std::size_t, std::size_t, std::size_t, double*);
template bool blur_effect_2d(const double*, std::size_t, std::size_t, std::size_t, std::size_t, double*);

template<class T>
bool uniform_filter_axes_into(const T* input, T* output, T* scratch, std::size_t count,
                              std::span<const std::size_t> shape, std::size_t window, int workers) {
    if (window > 100000) return false;
    return run_pass_chain(input, output, scratch, shape.size(),
        [&](std::size_t axis, const T* src, T* dst) {
            return uniform<T>(src, dst, count, shape, axis, window, workers);
        });
}
template bool uniform_filter_axes_into(const float*, float*, float*, std::size_t,
                                       std::span<const std::size_t>, std::size_t, int);
template bool uniform_filter_axes_into(const double*, double*, double*, std::size_t,
                                       std::span<const std::size_t>, std::size_t, int);

bool uniform_filter1d_into(const void* input,void* output,PixelType type,
    const std::vector<std::size_t>& shape,std::size_t axis,std::size_t window,int workers) {
    if(shape.empty()||shape.size()>4||axis>=shape.size()||!window)throw std::invalid_argument("uniform filter shape, axis or window invalid");
    if(workers<1||workers>1024)throw std::invalid_argument("uniform worker snapshot outside [1,1024]");
#ifndef _OPENMP
    if(workers!=1)throw std::invalid_argument("this build has no OpenMP support");
#endif
    if(type!=PixelType::float32&&type!=PixelType::float64)throw std::invalid_argument("uniform float32/64 input required");
    std::size_t count=1;for(auto n:shape){if(!n)throw std::invalid_argument("uniform axes must be nonempty");count=checked_product(count,n);}
    if(!input||!output)throw std::invalid_argument("nonnull prepared uniform buffers required");
    if(window>100000)return false;
    return type==PixelType::float32?uniform<float>(input,output,count,shape,axis,window,workers)
                                  :uniform<double>(input,output,count,shape,axis,window,workers);
}
}
