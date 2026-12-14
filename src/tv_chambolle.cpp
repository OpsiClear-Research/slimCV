#include "slimcv/tv_chambolle.hpp"
#include "tv_denoise_internal.hpp"
#include "slimcv/runtime.hpp"
#include "execution.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>
#include <type_traits>

#if defined(SLIMCV_AVX2) && (defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__))
#include <immintrin.h>
#define SLIMCV_TV_ROW_AVX2
#endif

namespace slimcv {
namespace detail {
// Finite reductions retain the profile's exact ordering and discard FP status.
std::uint64_t tv_finite_square_sum(TvReductionInput input, void* output, TvReductionPlan plan);
std::uint64_t tv_finite_sum(TvReductionInput input, TvReductionPlan plan);
template<class T> void tv_finite_add(const void* input, const T* d, T* out, std::size_t n);
template<class T> void tv_finite_scale_norm(T* norm, T coefficient, std::size_t n);
}
namespace {
struct Layout {
    std::size_t rank=0,n=0,bytes=0;
    std::array<std::size_t,4> shape{},steps{};
    std::array<std::ptrdiff_t,4> strides{};
    std::uintptr_t low=0,high=0;
    bool contiguous=true;
};
std::size_t width(TvScalarType t) {
    if(t==TvScalarType::float32)return sizeof(float);
    if(t==TvScalarType::float64)return sizeof(double);
    throw std::invalid_argument("TV requires native float32 or float64");
}
std::size_t magnitude(std::ptrdiff_t x) {
    return x<0 ? std::size_t(-(x+1))+1:std::size_t(x);
}
Layout layout(const void* data,TvScalarType type,const std::vector<std::size_t>& shape,
              const std::vector<std::ptrdiff_t>* strides,bool writable,bool planes) {
    Layout r;r.rank=shape.size();r.bytes=width(type);
    if(!r.rank || r.rank>4)throw std::invalid_argument("TV spatial rank must be in [1,4]");
    if(strides && strides->size()!=r.rank)throw std::invalid_argument("one TV byte stride per spatial axis required");
    const auto limit=std::size_t(std::numeric_limits<std::ptrdiff_t>::max());
    r.n=1;
    for(std::size_t a=r.rank;a-->0;) {
        r.shape[a]=shape[a];r.steps[a]=r.n;
        if(shape[a] && r.n>limit/r.bytes/shape[a])throw std::overflow_error("TV spatial extent overflow");
        r.strides[a]=strides ? (*strides)[a]:std::ptrdiff_t(r.n*r.bytes);
        if(shape[a]>1 && (r.n>limit/r.bytes || r.strides[a]!=std::ptrdiff_t(r.n*r.bytes)))r.contiguous=false;
        r.n*=shape[a];
    }
    if(planes && r.n>limit/r.bytes/r.rank)throw std::overflow_error("TV plane extent overflow");
    if(!r.n)return r;
    if(!data)throw std::invalid_argument("nonnull TV data required for nonempty shape");
    std::size_t below=0,above=0;
    if(planes)above=r.n*r.rank*r.bytes-r.bytes;
    else for(std::size_t a=0;a<r.rank;++a) {
        const auto stride=magnitude(r.strides[a]);
        if(r.shape[a]>1 && stride>limit/(r.shape[a]-1))throw std::overflow_error("TV byte stride extent overflow");
        const auto distance=stride*(r.shape[a]-1);auto& side=r.strides[a]<0 ? below:above;
        if(distance>limit-side)throw std::overflow_error("TV byte stride sum overflow");
        side+=distance;
    }
    const auto address=reinterpret_cast<std::uintptr_t>(data);
    if(address<below || above>std::numeric_limits<std::uintptr_t>::max()-address || r.bytes>std::numeric_limits<std::uintptr_t>::max()-address-above)
        throw std::overflow_error("TV address interval overflow");
    r.low=address-below;r.high=address+above+r.bytes;
    if(writable && !planes) {
        std::array<std::pair<std::size_t,std::size_t>,4> axes{};std::size_t used=0;
        for(std::size_t a=0;a<r.rank;++a)if(r.shape[a]>1)axes[used++]={magnitude(r.strides[a]),r.shape[a]};
        for(std::size_t i=1;i<used;++i) {
            const auto axis=axes[i];
            std::size_t j=i;
            while(j>0 && axis<axes[j-1]) {
                axes[j]=axes[j-1];
                --j;
            }
            axes[j]=axis;
        }
        std::size_t occupied=r.bytes;
        for(std::size_t i=0;i<used;++i) {
            if(axes[i].first<occupied)throw std::invalid_argument("TV output must not overlap itself");
            const auto extra=axes[i].first*(axes[i].second-1);
            if(extra>limit-occupied)throw std::overflow_error("TV output extent overflow");
            occupied+=extra;
        }
    }
    return r;
}
void compatible(const Layout& a,const Layout& b,TvScalarType t0,TvScalarType t1) {
    if(a.rank!=b.rank || a.shape!=b.shape || t0!=t1)throw std::invalid_argument("TV stage shape and dtype must match");
}
void disjoint(const Layout& a,const Layout& b) {
    if(a.n && b.n && a.low<b.high && b.low<a.high)throw std::invalid_argument("TV stage buffers must be disjoint");
}
std::ptrdiff_t offset(const Layout& r,std::size_t i) {
    if(r.contiguous)return std::ptrdiff_t(i*r.bytes);
    std::ptrdiff_t result=0;
    for(std::size_t a=0;a<r.rank;++a)result+=std::ptrdiff_t((i/r.steps[a])%r.shape[a])*r.strides[a];
    return result;
}
// Logical address transport only; arithmetic and the axis/element visitation
// order below remain unchanged. Carry never forms a one-past stride product.
struct InputCursor {
    const Layout& layout;
    std::array<std::size_t,4> coordinate{};
    std::ptrdiff_t byte;
    InputCursor(const Layout& value,std::size_t index):layout(value),byte(offset(value,index)) {
        for(std::size_t a=0;a<layout.rank;++a)
            coordinate[a]=(index/layout.steps[a])%layout.shape[a];
    }
    void advance() {
        for(std::size_t a=layout.rank;a-->0;) {
            if(coordinate[a]+1<layout.shape[a]) {
                ++coordinate[a];byte+=layout.strides[a];return;
            }
            byte-=std::ptrdiff_t(coordinate[a])*layout.strides[a];coordinate[a]=0;
        }
    }
};
template<class T> T read(const void* p,std::ptrdiff_t byte) {T x;std::memcpy(&x,static_cast<const unsigned char*>(p)+byte,sizeof(T));return x;}
template<class T> void write(void* p,std::ptrdiff_t byte,T x) {std::memcpy(static_cast<unsigned char*>(p)+byte,&x,sizeof(T));}
template<class T> void divergence_range(const TvConstPlanes& p,const TvView& d,const Layout& r,const Layout& out,
    std::size_t begin,std::size_t end,[[maybe_unused]] bool vectorized) {
    std::size_t i=begin;
#ifdef SLIMCV_AVX2
    if(out.contiguous && vectorized)i+=simd::tv_divergence(p.data,static_cast<unsigned char*>(d.data)+begin*sizeof(T),r.n,r.rank,begin,end-begin,r.shape.data(),r.steps.data(),std::is_same_v<T,float>);
#endif
    for(;i<end;++i) {
        T value=T(0);
        for(std::size_t a=0;a<r.rank;++a)value=T(value+read<T>(p.data,std::ptrdiff_t((a*r.n+i)*sizeof(T))));
        value=T(-value);
        for(std::size_t a=0;a<r.rank;++a)if((i/r.steps[a])%r.shape[a])
            value=T(value+read<T>(p.data,std::ptrdiff_t((a*r.n+i-r.steps[a])*sizeof(T))));
        write<T>(d.data,offset(out,i),value);
    }
}
template<class T> void divergence(const TvConstPlanes& p,const TvView& d,const Layout& r,const Layout& out) {
    const bool vectorized=has_avx2();
    detail::partition(r.n,detail::active_workers(r.n),[&](std::size_t begin,std::size_t end,std::size_t){
        divergence_range<T>(p,d,r,out,begin,end,vectorized);
    });
}
template<class T> void gradient_range(const TvConstView& out,const TvPlanes& g,const Layout& r,const Layout& input,
    std::size_t begin,std::size_t end,[[maybe_unused]] bool vectorized) {
    for(std::size_t a=0;a<r.rank;++a) {
        std::size_t i=begin;
        while(i<end) {
            const auto position=(i/r.steps[a])%r.shape[a];
            if(position+1==r.shape[a]) {
                const auto stop=std::min(end,i+r.steps[a]-i%r.steps[a]);
                for(;i<stop;++i)write<T>(g.data,std::ptrdiff_t((a*r.n+i)*sizeof(T)),T(0));
                continue;
            }
            const auto stop=std::min(end,i+(r.shape[a]-position-1)*r.steps[a]-i%r.steps[a]);
#ifdef SLIMCV_AVX2
            if(vectorized) {
                const auto* first=static_cast<const unsigned char*>(out.data)+i*sizeof(T);
                auto* destination=static_cast<unsigned char*>(g.data)+(a*r.n+i)*sizeof(T);
                i+=simd::tv_gradient(first,destination,r.steps[a],stop-i,std::is_same_v<T,float>);
            }
#endif
            if(!input.contiguous && i<stop) {
                InputCursor left_cursor(input,i),right_cursor(input,i+r.steps[a]);
                for(;i<stop;++i) {
                    const T left=read<T>(out.data,left_cursor.byte),right=read<T>(out.data,right_cursor.byte);
                    write<T>(g.data,std::ptrdiff_t((a*r.n+i)*sizeof(T)),T(right-left));
                    if(i+1<stop){left_cursor.advance();right_cursor.advance();}
                }
            } else {
                for(;i<stop;++i) {
                    const T left=read<T>(out.data,offset(input,i)),right=read<T>(out.data,offset(input,i+r.steps[a]));
                    write<T>(g.data,std::ptrdiff_t((a*r.n+i)*sizeof(T)),T(right-left));
                }
            }
        }
    }
}
template<class T> void gradient(const TvConstView& out,const TvPlanes& g,const Layout& r,const Layout& input) {
    const bool vectorized=r.n>1 && input.contiguous && has_avx2();
    detail::partition(r.n,detail::active_workers(r.n),[&](std::size_t begin,std::size_t end,std::size_t){
        gradient_range<T>(out,g,r,input,begin,end,vectorized);
    });
}
template<class T> void norm_range(const TvConstPlanes& g,const TvView& output,const Layout& r,const Layout& out,
    std::size_t begin,std::size_t end,[[maybe_unused]] bool vectorized) {
    std::size_t i=begin;
#ifdef SLIMCV_AVX2
    if(out.contiguous && vectorized)i+=simd::tv_norm(static_cast<const unsigned char*>(g.data)+begin*sizeof(T),static_cast<unsigned char*>(output.data)+begin*sizeof(T),r.n,r.rank,end-begin,std::is_same_v<T,float>);
#endif
    for(;i<end;++i) {
        T value=T(0);
        for(std::size_t a=0;a<r.rank;++a) {const T x=read<T>(g.data,std::ptrdiff_t((a*r.n+i)*sizeof(T)));const T squared=T(x*x);value=T(value+squared);}
        write<T>(output.data,offset(out,i),T(std::sqrt(value)));
    }
}
template<class T> void norm(const TvConstPlanes& g,const TvView& output,const Layout& r,const Layout& out) {
    const bool vectorized=has_avx2();
    detail::partition(r.n,detail::active_workers(r.n),[&](std::size_t begin,std::size_t end,std::size_t){
        norm_range<T>(g,output,r,out,begin,end,vectorized);
    });
}
template<class T> void dual(const TvPlanes& p,const TvConstPlanes& g,const TvConstView& denominator,double tau_work,const Layout& r,const Layout& denom) {
    const T tau=T(tau_work);
    detail::partition(r.n,detail::active_workers(r.n),[&](std::size_t begin,std::size_t end,std::size_t){
        std::size_t i=begin;
#ifdef SLIMCV_AVX2
        if(denom.contiguous && has_avx2())i+=simd::tv_dual(p.data,g.data,static_cast<const unsigned char*>(denominator.data)+begin*sizeof(T),r.n,r.rank,begin,end-begin,double(tau),std::is_same_v<T,float>);
#endif
        for(;i<end;++i) {
            const T divisor=read<T>(denominator.data,offset(denom,i));
            for(std::size_t a=0;a<r.rank;++a) {
                const auto byte=std::ptrdiff_t((a*r.n+i)*sizeof(T));const T product=T(tau*read<T>(g.data,byte));
                const T difference=T(read<T>(p.data,byte)-product);write<T>(p.data,byte,T(difference/divisor));
            }
        }
    });
}

template<class T> using ScalarBits = std::conditional_t<sizeof(T)==4,std::uint32_t,std::uint64_t>;
template<class T> std::uint64_t bits(T value) {
    ScalarBits<T> raw=0;
    std::memcpy(&raw,&value,sizeof(raw));
    return std::uint64_t(raw);
}
template<class T> T scalar(std::uint64_t raw) {
    const auto narrowed=ScalarBits<T>(raw);
    T value{};
    std::memcpy(&value,&narrowed,sizeof(value));
    return value;
}

#ifdef SLIMCV_TV_ROW_AVX2
#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(push)
#pragma warning(disable: 4752)
#define TV_ROW_INLINE __forceinline
#define TV_ROW_ENTRY __declspec(noinline)
#else
#define TV_ROW_INLINE __attribute__((target("avx2"), always_inline)) inline
#define TV_ROW_ENTRY __attribute__((target("avx2"), noinline))
#endif

template<class T> struct RowVector;
template<> struct RowVector<float> {
    static constexpr std::size_t lanes=8;
    static TV_ROW_INLINE auto load(const void* p) {return _mm256_loadu_ps(static_cast<const float*>(p));}
    static TV_ROW_INLINE void store(float* p,__m256 v) {_mm256_storeu_ps(p,v);}
    static TV_ROW_INLINE auto zero() {return _mm256_setzero_ps();}
    static TV_ROW_INLINE auto set(float x) {return _mm256_set1_ps(x);}
    static TV_ROW_INLINE auto add(__m256 a,__m256 b) {return _mm256_add_ps(a,b);}
    static TV_ROW_INLINE auto sub(__m256 a,__m256 b) {return _mm256_sub_ps(a,b);}
    static TV_ROW_INLINE auto mul(__m256 a,__m256 b) {return _mm256_mul_ps(a,b);}
    static TV_ROW_INLINE auto div(__m256 a,__m256 b) {return _mm256_div_ps(a,b);}
    static TV_ROW_INLINE auto neg(__m256 a) {return _mm256_xor_ps(a,_mm256_set1_ps(-0.0f));}
    static TV_ROW_INLINE auto root(__m256 a) {return _mm256_sqrt_ps(a);}
};
template<> struct RowVector<double> {
    static constexpr std::size_t lanes=4;
    static TV_ROW_INLINE auto load(const void* p) {return _mm256_loadu_pd(static_cast<const double*>(p));}
    static TV_ROW_INLINE void store(double* p,__m256d v) {_mm256_storeu_pd(p,v);}
    static TV_ROW_INLINE auto zero() {return _mm256_setzero_pd();}
    static TV_ROW_INLINE auto set(double x) {return _mm256_set1_pd(x);}
    static TV_ROW_INLINE auto add(__m256d a,__m256d b) {return _mm256_add_pd(a,b);}
    static TV_ROW_INLINE auto sub(__m256d a,__m256d b) {return _mm256_sub_pd(a,b);}
    static TV_ROW_INLINE auto mul(__m256d a,__m256d b) {return _mm256_mul_pd(a,b);}
    static TV_ROW_INLINE auto div(__m256d a,__m256d b) {return _mm256_div_pd(a,b);}
    static TV_ROW_INLINE auto neg(__m256d a) {return _mm256_xor_pd(a,_mm256_set1_pd(-0.0));}
    static TV_ROW_INLINE auto root(__m256d a) {return _mm256_sqrt_pd(a);}
};

template<class T>
TV_ROW_ENTRY std::size_t primal_row_avx2(const unsigned char* source,const T* py,const T* px,
    const T* above,T* d,T* out,std::size_t cols) {
    using V=RowVector<T>;
    std::size_t x=1;
    for(;x+V::lanes<=cols;x+=V::lanes) {
        auto value=V::neg(V::add(V::add(V::zero(),V::load(py+x)),V::load(px+x)));
        if(above)value=V::add(value,V::load(above+x));
        value=V::add(value,V::load(px+x-1));
        V::store(d+x,value);
        V::store(out+x,V::add(V::load(source+x*sizeof(T)),value));
    }
    return x;
}

template<bool UpdateDual,class T>
TV_ROW_ENTRY std::size_t gradient_norm_row_avx2(const unsigned char* row,const unsigned char* below,
    T* gy,T* gx,T* norm,std::size_t cols,T coefficient,bool first) {
    using V=RowVector<T>;
    std::size_t x=0;
    for(;x+V::lanes<cols;x+=V::lanes) {
        const auto byte=x*sizeof(T);
        const auto center=V::load(row+byte);
        const auto dy=below?V::sub(V::load(below+byte),center):V::zero();
        const auto dx=V::sub(V::load(row+byte+sizeof(T)),center);
        const auto length=V::root(V::add(V::add(V::zero(),V::mul(dy,dy)),V::mul(dx,dx)));
        V::store(norm+x,length);
        if constexpr(UpdateDual) {
            const auto divisor=V::add(V::mul(length,V::set(coefficient)),V::set(T(1)));
            const auto tau=V::set(T(0.25));
            const auto py=first?V::zero():V::load(gy+x);
            const auto px=first?V::zero():V::load(gx+x);
            V::store(gy+x,V::div(V::sub(py,V::mul(tau,dy)),divisor));
            V::store(gx+x,V::div(V::sub(px,V::mul(tau,dx)),divisor));
        } else {
            V::store(gy+x,dy);
            V::store(gx+x,dx);
        }
    }
    return x;
}
template<class T>
TV_ROW_ENTRY std::size_t scale_norm_dual_avx2(T* p,const T* g,T* norm,
    std::size_t n,std::size_t rank,std::size_t begin,std::size_t end,T coeff,T tau) {
    using V=RowVector<T>;
    const auto vcoeff=V::set(coeff);
    const auto vone=V::set(T(1));
    const auto vtau=V::set(tau);
    std::size_t i=begin;
    for(;i+V::lanes<=end;i+=V::lanes) {
        const auto divisor=V::add(V::mul(V::load(norm+i),vcoeff),vone);
        V::store(norm+i,divisor);
        for(std::size_t a=0;a<rank;++a) {
            const auto idx=a*n+i;
            const auto prod=V::mul(vtau,V::load(g+idx));
            const auto diff=V::sub(V::load(p+idx),prod);
            V::store(p+idx,V::div(diff,divisor));
        }
    }
    return i;
}

#undef TV_ROW_INLINE
#undef TV_ROW_ENTRY
#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(pop)
#endif
#endif

template<class T>
void primal_row(const unsigned char* source,const T* py,const T* px,const T* above,
    T* d,T* out,std::size_t cols,[[maybe_unused]] bool vectorized) {
    const auto update=[&](std::size_t x,bool left) {
        T value=-T(T(T(0)+py[x])+px[x]);
        if(above)value=T(value+above[x]);
        if(left)value=T(value+px[x-1]);
        d[x]=value;
        out[x]=T(read<T>(source,x*sizeof(T))+value);
    };
    update(0,false);
    std::size_t x=1;
#ifdef SLIMCV_TV_ROW_AVX2
    if(vectorized)x=primal_row_avx2(source,py,px,above,d,out,cols);
#endif
    for(;x<cols;++x)update(x,true);
}

template<bool UpdateDual=false,class T>
void gradient_norm_row(const unsigned char* row,const unsigned char* below,
    T* gy,T* gx,T* norm,std::size_t cols,[[maybe_unused]] bool vectorized,
    T coefficient=T(0),bool first=false) {
    std::size_t x=0;
#ifdef SLIMCV_TV_ROW_AVX2
    if(vectorized)x=gradient_norm_row_avx2<UpdateDual>(row,below,gy,gx,norm,cols,coefficient,first);
#endif
    for(;x<cols;++x) {
        const auto byte=x*sizeof(T);
        const T center=read<T>(row,byte);
        const T dy=below?T(read<T>(below,byte)-center):T(0);
        const T dx=x+1<cols?T(read<T>(row,byte+sizeof(T))-center):T(0);
        const T length=T(std::sqrt(T(T(T(0)+T(dy*dy))+T(dx*dx))));
        norm[x]=length;
        if constexpr(UpdateDual) {
            const T divisor=T(T(length*coefficient)+T(1));
            gy[x]=T(T((first?T(0):gy[x])-T(T(0.25)*dy))/divisor);
            gx[x]=T(T((first?T(0):gx[x])-T(T(0.25)*dx))/divisor);
        } else {
            gy[x]=dy;
            gx[x]=dx;
        }
    }
}

template<class T>
void finite_stencil_2d(const TvConstView& input,const TvDenoiseWorkspace& w,
    const Layout& r,bool update,std::size_t block,bool vectorized) {
    const auto rows=r.shape[0],cols=r.shape[1];
    const auto block_rows=std::max(std::size_t(1),block/cols);
    const auto* source=static_cast<const unsigned char*>(input.data);
    const auto* p=static_cast<const T*>(w.p.data);
    auto* d=static_cast<T*>(w.d.data);
    auto* out=static_cast<T*>(w.out.data);
    auto* g=static_cast<T*>(w.g.data);
    auto* norm=static_cast<T*>(w.norm.data);
    const auto* values=update?reinterpret_cast<const unsigned char*>(out):source;
    std::size_t written=0;
    for(std::size_t begin=0;begin<rows;) {
        const auto end=std::min(begin+block_rows,rows);
        if(update) {
            const auto needed=std::min(end+1,rows);
            // The next output row is the forward gradient halo. Keep both
            // dual planes intact until all primal and gradient rows finish.
            for(;written<needed;++written) {
                const auto i=written*cols;
                primal_row(source+i*sizeof(T),p+i,p+r.n+i,written?p+i-cols:nullptr,
                    d+i,out+i,cols,vectorized);
            }
        }
        for(auto y=begin;y<end;++y) {
            const auto i=y*cols;
            const auto* row=values+i*sizeof(T);
            gradient_norm_row(row,y+1<rows?row+cols*sizeof(T):nullptr,
                g+i,g+r.n+i,norm+i,cols,vectorized);
        }
        begin=end;
    }
}

// A block can consume its gradients as soon as the forward output halo
// has been written. The dual planes remain read-only until every block finishes.
template<class T>
void finite_stencil(const TvConstView& input,const TvDenoiseWorkspace& w,
    const Layout& r,bool update,std::size_t block,bool vectorized) {
    const auto* source=static_cast<const unsigned char*>(input.data);
    const auto* d=static_cast<const T*>(w.d.data);
    auto* out=static_cast<T*>(w.out.data);
    const auto& values=update?w.out_read:input;
    std::size_t written=0;
    for(std::size_t begin=0;begin<r.n;) {
        const auto end=std::min(begin+block,r.n);
        if(update) {
            const auto needed=std::min(end+r.steps[0],r.n);
            divergence_range<T>(w.p_read,w.d,r,r,written,needed,vectorized);
            detail::tv_finite_add(source+written*sizeof(T),d+written,out+written,needed-written);
            written=needed;
        }
        gradient_range<T>(values,w.g,r,r,begin,end,vectorized);
        norm_range<T>(w.g_read,w.norm,r,r,begin,end,vectorized);
        begin=end;
    }
}
template<class T>
void scale_norm_dual(T* p,const T* g,T* norm_data,T coeff,T tau,std::size_t n,std::size_t rank) {
    [[maybe_unused]] const bool vectorized=has_avx2();
    detail::partition(n,detail::active_workers(n),[&](std::size_t begin,std::size_t end,std::size_t){
        std::size_t i=begin;
#ifdef SLIMCV_TV_ROW_AVX2
        if(vectorized)i=scale_norm_dual_avx2(p,g,norm_data,n,rank,begin,end,coeff,tau);
#endif
        for(;i<end;++i) {
            const T divisor=T(T(norm_data[i]*coeff)+T(1));
            norm_data[i]=divisor;
            for(std::size_t a=0;a<rank;++a) {
                const auto idx=a*n+i;
                const T product=T(tau*g[idx]);
                const T difference=T(p[idx]-product);
                p[idx]=T(difference/divisor);
            }
        }
    });
}

template<class T,class Energy>
struct Convergence {
    Energy weight,eps,size,initial=0,previous=0;

    Energy total(std::uint64_t squared_sum,std::uint64_t norm_sum) const {
        const Energy weighted=Energy(weight*Energy(scalar<T>(norm_sum)));
        return Energy(Energy(scalar<T>(squared_sum))+weighted);
    }
    bool stop(std::size_t iteration,Energy energy,std::uint64_t squared_sum,
              std::uint64_t norm_sum,TvDenoiseTrace* trace) {
        energy=Energy(energy/size);
        Energy difference=0,threshold=0;bool stopped=false;
        if(!iteration)initial=previous=energy;
        else {
            difference=std::abs(Energy(previous-energy));
            threshold=Energy(eps*initial);
            stopped=difference<threshold;
            if(!stopped)previous=energy;
        }
        if(trace)trace[iteration]={squared_sum,norm_sum,bits(energy),bits(difference),bits(threshold),sizeof(Energy)==4,stopped};
        return stopped;
    }
};

// Batch callers only consume the final primal. Once row y+1 is available,
// no later divergence reads the old dual at y: update it directly from the
// gradient, retaining only the unscaled norm for the ordered energy reduction.
template<class T,class Energy>
const T* batch_rows(const T* input,std::size_t rows,std::size_t cols,T* work,T* output,
                    const TvDenoiseParameters& parameters,int workers) {
    const auto n=rows*cols;
    auto* py=work;
    auto* px=py+n;
    auto* d=px+n;
    auto* norm=d+n;
    const auto type=sizeof(T)==4?TvReductionType::float32:TvReductionType::float64;
    const T coefficient=T(0.25/parameters.weight);
    Convergence<T,Energy> energy{Energy(parameters.weight),Energy(parameters.eps),Energy(double(n))};
    const bool vectorized=has_avx2();
    const auto primal=[&](std::size_t y) {
        const auto i=y*cols;
        primal_row(reinterpret_cast<const unsigned char*>(input+i),py+i,px+i,y?py+i-cols:nullptr,
                   d+i,output+i,cols,vectorized);
    };
    for(std::size_t iteration=0;iteration<parameters.max_iterations;++iteration) {
        const auto* values=iteration?output:input;
        const auto dual_row=[&](std::size_t y) {
            const auto i=y*cols;
            const auto* row=reinterpret_cast<const unsigned char*>(values+i);
            gradient_norm_row<true>(row,y+1<rows?row+cols*sizeof(T):nullptr,
                                    py+i,px+i,norm+i,cols,vectorized,coefficient,!iteration);
        };
        if(workers==1) {
            if(iteration)primal(0);
            for(std::size_t y=0;y<rows;++y) {
                if(iteration && y+1<rows)primal(y+1);
                dual_row(y);
            }
        } else {
            // A single large job can use the team. The barrier between passes
            // keeps every row's halo valid even at a partition boundary.
            if(iteration)detail::partition(rows,workers,[&](auto begin,auto end,auto) {
                for(auto y=begin;y<end;++y)primal(y);
            });
            detail::partition(rows,workers,[&](auto begin,auto end,auto) {
                for(auto y=begin;y<end;++y)dual_row(y);
            });
        }
        const auto squared_sum=iteration?detail::tv_finite_square_sum({d,n,type},nullptr,parameters.reduction):0;
        const auto norm_sum=detail::tv_finite_sum({norm,n,type},parameters.reduction);
        if(energy.stop(iteration,energy.total(squared_sum,norm_sum),squared_sum,norm_sum,nullptr))break;
    }
    return parameters.max_iterations==1?input:output;
}

template<class T,class Energy>
TvDenoiseResult run_finite(const TvConstView& input,const TvDenoiseWorkspace& w,
    const TvDenoiseParameters& parameters,TvDenoiseTrace* trace,
    const Layout& source,const Layout& contiguous) {
    const auto type=sizeof(T)==4?TvReductionType::float32:TvReductionType::float64;
    const auto n=source.n;
    const auto* d=static_cast<const T*>(w.d.data);
    auto* out=static_cast<T*>(w.out.data);
    auto* norm_data=static_cast<T*>(w.norm.data);
    const double tau=1.0/(2.0*double(source.rank));
    const T norm_coefficient=T(tau/parameters.weight);
    Convergence<T,Energy> convergence{Energy(parameters.weight),Energy(parameters.eps),Energy(double(n))};
    constexpr std::size_t block=2048;
    const bool blocked=source.contiguous && n>block && contiguous.steps[0]<=block &&
        detail::active_workers(n)==1;
    const bool fused_rows=blocked && source.rank==2 && source.shape[1]>=16;
    const bool vectorized=blocked && has_avx2();
    for(std::size_t iteration=0;iteration<parameters.max_iterations;++iteration) {
        if(fused_rows) {
            finite_stencil_2d<T>(input,w,contiguous,iteration!=0,block,vectorized);
        } else if(blocked) {
            finite_stencil<T>(input,w,contiguous,iteration!=0,block,vectorized);
        } else if(iteration) {
            divergence<T>(w.p_read,w.d,contiguous,contiguous);
            if(source.contiguous)detail::tv_finite_add(input.data,d,out,n);
            else detail::partition(n,detail::active_workers(n),[&](std::size_t begin,std::size_t end,std::size_t){
                if(begin==end)return;
                InputCursor cursor(source,begin);
                for(std::size_t i=begin;i<end;++i) {
                    out[i]=T(read<T>(input.data,cursor.byte)+d[i]);
                    if(i+1<end)cursor.advance();
                }
            });
        }
        // The direct binding releases its guard-only squared extent before
        // running. SDK callers still receive their materialized workspace.
        // On iteration 0, d is certified all +0.0, so its square sum is +0.0.
        const auto squared_sum=(!iteration && !w.squared.data)
            ? std::uint64_t{0}
            : detail::tv_finite_square_sum({d,n,type},w.squared.data,parameters.reduction);
        if(!blocked) {
            gradient<T>(iteration?w.out_read:input,w.g,contiguous,iteration?contiguous:source);
            norm<T>(w.g_read,w.norm,contiguous,contiguous);
        }
        const auto norm_sum=detail::tv_finite_sum({norm_data,n,type},parameters.reduction);
        const Energy energy=convergence.total(squared_sum,norm_sum);
        scale_norm_dual<T>(static_cast<T*>(w.p.data),static_cast<const T*>(w.g.data),
            norm_data,norm_coefficient,T(tau),n,source.rank);
        if(convergence.stop(iteration,energy,squared_sum,norm_sum,trace))return {iteration+1,false};
    }
    return {parameters.max_iterations,parameters.max_iterations==1};
}
}

namespace detail {
template<class T>
const T* tv_chambolle_batch_2d(const T* input,std::size_t rows,std::size_t cols,T* work,T* output,
                              const TvDenoiseParameters& parameters,int workers) {
    if constexpr(std::is_same_v<T,float>) {
        if(parameters.reduction.profile!=TvReductionProfile::numpy_1244_buffered)
            return batch_rows<T,float>(input,rows,cols,work,output,parameters,workers);
    }
    return batch_rows<T,double>(input,rows,cols,work,output,parameters,workers);
}
template const float* tv_chambolle_batch_2d(const float*,std::size_t,std::size_t,float*,float*,
                                            const TvDenoiseParameters&,int);
template const double* tv_chambolle_batch_2d(const double*,std::size_t,std::size_t,double*,double*,
                                             const TvDenoiseParameters&,int);

TvDenoiseResult tv_chambolle_run_validated(const TvConstView& input,
    const TvDenoiseWorkspace& workspace,const TvDenoiseParameters& parameters,
    TvDenoiseTrace* trace) {
    // The finite guard already certified the shared shape, dtype, C layout,
    // aliases and disjointness. Derive the two traversal layouts once.
    const auto source=layout(input.data,input.type,input.shape,&input.strides,false,false);
    const auto contiguous=layout(workspace.p.data,input.type,input.shape,nullptr,true,true);
    if(input.type==TvScalarType::float64)
        return run_finite<double,double>(input,workspace,parameters,trace,source,contiguous);
    if(parameters.reduction.profile==TvReductionProfile::numpy_1244_buffered)
        return run_finite<float,double>(input,workspace,parameters,trace,source,contiguous);
    return run_finite<float,float>(input,workspace,parameters,trace,source,contiguous);
}
} // namespace detail

std::uint32_t tv_chambolle_capabilities() noexcept {return 0x3f;}
void tv_chambolle_divergence_into(const TvConstPlanes& p,const TvView& d) {
    const auto a=layout(p.data,p.type,p.shape,nullptr,false,true),b=layout(d.data,d.type,d.shape,&d.strides,true,false);compatible(a,b,p.type,d.type);disjoint(a,b);
    if(p.type==TvScalarType::float32)divergence<float>(p,d,a,b);else divergence<double>(p,d,a,b);
}
void tv_chambolle_gradient_into(const TvConstView& out,const TvPlanes& g) {
    const auto a=layout(out.data,out.type,out.shape,&out.strides,false,false),b=layout(g.data,g.type,g.shape,nullptr,true,true);compatible(a,b,out.type,g.type);disjoint(a,b);
    if(out.type==TvScalarType::float32)gradient<float>(out,g,b,a);else gradient<double>(out,g,b,a);
}
void tv_chambolle_norm_into(const TvConstPlanes& g,const TvView& norm_out) {
    const auto a=layout(g.data,g.type,g.shape,nullptr,false,true),b=layout(norm_out.data,norm_out.type,norm_out.shape,&norm_out.strides,true,false);compatible(a,b,g.type,norm_out.type);disjoint(a,b);
    if(g.type==TvScalarType::float32)norm<float>(g,norm_out,a,b);else norm<double>(g,norm_out,a,b);
}
void tv_chambolle_dual_into(const TvPlanes& p,const TvConstPlanes& g,const TvConstView& denominator,double tau_work) {
    const auto a=layout(p.data,p.type,p.shape,nullptr,true,true),b=layout(g.data,g.type,g.shape,nullptr,false,true),c=layout(denominator.data,denominator.type,denominator.shape,&denominator.strides,false,false);
    compatible(a,b,p.type,g.type);compatible(a,c,p.type,denominator.type);disjoint(a,b);disjoint(a,c);disjoint(b,c);
    if(p.type==TvScalarType::float32)dual<float>(p,g,denominator,tau_work,a,c);else dual<double>(p,g,denominator,tau_work,a,c);
}
}
