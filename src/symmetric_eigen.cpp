#include "slimcv/symmetric_eigen.hpp"
#include "symmetric_eigen_detail.hpp"
#include "execution.hpp"
#include <array>
#include <atomic>
#include <exception>
#include <new>
#include <memory>
#include <stdexcept>
#include <vector>
#include <type_traits>

namespace slimcv::detail {
namespace {
template<class T> bool eigen2_block_impl(const void* const* fields, std::size_t offset, std::size_t chunk,
                                        T* eigen) {
    const void* shifted[3] = {
        static_cast<const T*>(fields[0]) + offset,
        static_cast<const T*>(fields[1]) + offset,
        static_cast<const T*>(fields[2]) + offset
    };
    bool valid = true;
    std::size_t i = 0;
#ifdef SLIMCV_AVX2
    if (has_avx2())
        i = simd::symmetric_eigenvalues(shifted, eigen, chunk, 2, 0, chunk,
                                       std::is_same_v<T, float>, true, false, valid);
#endif
    if (!valid) return false;
    const auto limit = detail::eigen_limit<T>(2, true);
    for (; i < chunk; ++i) {
        const auto a = static_cast<const T*>(shifted[0])[i];
        const auto b = static_cast<const T*>(shifted[1])[i];
        const auto c = static_cast<const T*>(shifted[2])[i];
        if (!std::isfinite(double(a)) || std::abs(double(a)) > limit ||
            !std::isfinite(double(b)) || std::abs(double(b)) > limit ||
            !std::isfinite(double(c)) || std::abs(double(c)) > limit)
            return false;
        const T mean = T(T(a + c) / T(2));
        const T half = T(T(a - c) / T(2));
        const T root = std::sqrt(T(T(b * b) + T(half * half)));
        eigen[i] = T(mean + root);
        eigen[chunk + i] = T(mean - root);
    }
    return true;
}

template<class T> struct RidgeScratch {
    std::unique_ptr<T[]> storage;
    std::size_t capacity=0;
    bool in_use=false;
};

template<class T> auto& ridge_scratch() {
    static thread_local RidgeScratch<T> scratch;
    return scratch;
}

template<class T> void release_ridge_scratch(void* pointer) {
    auto& scratch=ridge_scratch<T>();
    if(pointer==scratch.storage.get())scratch.in_use=false;
    else delete[] static_cast<T*>(pointer);
}

template<class T> std::unique_ptr<void,void(*)(void*)> lease_ridge_scratch(std::size_t elements) {
    // Reuse workspace across scale calls on the caller's thread. A provider
    // can reenter a ridge kernel; give nested calls independent storage.
    constexpr std::size_t max_cached=16*1024*1024/sizeof(T);
    auto& scratch=ridge_scratch<T>();
    if(scratch.in_use || elements>max_cached)
        return {new T[elements],release_ridge_scratch<T>};
    if(elements>scratch.capacity){
        scratch.storage.reset(new T[elements]);
        scratch.capacity=elements;
    }
    scratch.in_use=true;
    return {scratch.storage.get(),release_ridge_scratch<T>};
}
}

bool symmetric_eigen2_block(const void* const* fields, std::size_t offset, std::size_t chunk,
                            void* eigen_buffer, bool single) {
    if (!chunk) return true;
    return single ? eigen2_block_impl(fields, offset, chunk, static_cast<float*>(eigen_buffer))
                  : eigen2_block_impl(fields, offset, chunk, static_cast<double*>(eigen_buffer));
}

std::unique_ptr<void,void(*)(void*)> acquire_ridge_scratch(std::size_t elements,bool single) {
    return single ? lease_ridge_scratch<float>(elements) : lease_ridge_scratch<double>(elements);
}
}

namespace slimcv { namespace {
template<class T> bool execute(const void* const* fields,T* output,std::size_t count,std::size_t n,
    bool pair,PairPrecision precision,bool interleaved) {
    const auto limit=detail::eigen_limit<T>(n,pair);std::atomic<bool> supported{true};
    const auto factor=std::max(std::size_t(4),n*n*n);
    const auto work=count>std::numeric_limits<std::size_t>::max()/factor ? std::numeric_limits<std::size_t>::max() : count*factor;
    const auto blocks=(count+7)/8;
    const auto workers=std::min(detail::active_workers(work),int(std::min(blocks,std::size_t(std::numeric_limits<int>::max()))));
    const auto stride=n*n+n;
    std::vector<double> large_scratch(n>5 ? std::size_t(workers)*stride : 0);
#ifdef SLIMCV_AVX2
    const bool vectorized=has_avx2() && precision==PairPrecision::native;
    const bool simd_allocates=vectorized && n>5;
    std::vector<std::exception_ptr> allocation_errors(simd_allocates ? std::size_t(workers) : 0);
#endif
    detail::partition(blocks,workers,[&](auto block_begin,auto block_end,auto id){
        const auto begin=block_begin*8,end=std::min(count,block_end*8);
        bool valid=true;std::size_t i=begin;
#ifdef SLIMCV_AVX2
        if(vectorized){
            try {
                i=simd::symmetric_eigenvalues(fields,output,count,n,begin,end,std::is_same_v<T,float>,pair,interleaved,valid);
            } catch (const std::bad_alloc&) {
                allocation_errors[id]=std::current_exception();
                return;
            }
        }
#endif
        if(!valid){supported.store(false,std::memory_order_relaxed);return;}
        if(i==end)return;
        std::array<double,25> small_matrix;
        std::array<double,5> small_values;
        auto* matrix=n>5 ? large_scratch.data()+id*stride : small_matrix.data();
        auto* values=n>5 ? matrix+n*n : small_values.data();
        for(;i<end;++i){
            double scale=0.;
            for(std::size_t field=0;field<n*(n+1)/2;++field){const auto x=double(static_cast<const T*>(fields[field])[i]);
                if(!std::isfinite(x) || std::abs(x)>limit){supported.store(false,std::memory_order_relaxed);return;}
                scale=std::max(scale,std::abs(x));
            }
            if(n==1){output[i]=static_cast<const T*>(fields[0])[i];continue;}
            if(pair && n==2){
                const auto upper=interleaved ? 2*i+1 : i,lower=interleaved ? 2*i : count+i;
                const auto a=static_cast<const T*>(fields[0])[i],b=static_cast<const T*>(fields[1])[i],c=static_cast<const T*>(fields[2])[i];
                const T mean=T(T(a+c)/T(2));
                if constexpr(std::is_same_v<T,float>){
                    if(precision!=PairPrecision::native){
                        const auto diff=double(T(a-c))/2;
                        const auto square=precision==PairPrecision::wide_scalar ? double(b)*double(b) : double(T(b*b));
                        const auto root=std::sqrt(square+diff*diff);
                        output[upper]=T(double(mean)+root);output[lower]=T(double(mean)-root);continue;
                    }
                }
                const T half=T(T(a-c)/T(2));const T root=std::sqrt(T(T(b*b)+T(half*half)));
                output[upper]=T(mean+root);output[lower]=T(mean-root);continue;
            }
            bool diagonal=true;
            std::size_t field=0;
            for(std::size_t r=0;r<n;++r)for(std::size_t c=r;c<n;++c){
                const auto x=double(static_cast<const T*>(fields[field++])[i]);
                matrix[r*n+c]=matrix[c*n+r]=x;
                if(r!=c && x!=0.)diagonal=false;
            }
            if(diagonal){
                scale=1.;
                for(std::size_t d=0;d<n;++d){
                    const auto x=matrix[d*n+d];
                    values[d]=d>=32 && x==0. ? 0. : x;
                }
                detail::eigen_sort_descending(values,n);
            }else if(n==3){
                for(std::size_t j=0;j<9;++j){
                    const auto x=matrix[j];
                    matrix[j]=x/scale;
                    if(x!=0. && matrix[j]==0.){supported.store(false,std::memory_order_relaxed);return;}
                }
                const double a00=matrix[0],a01=matrix[1],a02=matrix[2],a11=matrix[4],a12=matrix[5],a22=matrix[8];
                const double p1=a01*a01+a02*a02+a12*a12;
                const double q=(a00+a11+a22)*(1./3.);
                const double d0=a00-q,d1=a11-q,d2=a22-q;
                const double p=std::sqrt((d0*d0+d1*d1+d2*d2+2.*p1)*(1./6.));
                bool solved=false;
                if(p>1e-3){
                    const double invp=1./p;
                    const double b00=d0*invp,b11=d1*invp,b22=d2*invp,b01=a01*invp,b02=a02*invp,b12=a12*invp;
                    const double r=0.5*(b00*(b11*b22-b12*b12)-b01*(b01*b22-b12*b02)+b02*(b01*b12-b11*b02));
                    if(std::abs(r)<=0.99){
                        const double phi=std::acos(r)*(1./3.);
                        const double c=std::cos(phi);
                        const double s=std::sqrt(std::max(0.,1.-c*c));
                        const double e0=q+2.*p*c;
                        const double e2=q-p*(c+1.73205080756887729353*s);
                        const double e1=3.*q-e0-e2;
                        values[0]=e0;values[1]=e1;values[2]=e2;
                        solved=true;
                    }
                }
                if(!solved && !detail::eigen_jacobi(matrix,values,3)){supported.store(false,std::memory_order_relaxed);return;}
            }else{
                for(std::size_t j=0;j<n*n;++j){
                    const auto x=matrix[j];
                    matrix[j]=x/scale;
                    if(x!=0. && matrix[j]==0.){supported.store(false,std::memory_order_relaxed);return;}
                }
                if(!detail::eigen_jacobi(matrix,values,n)){supported.store(false,std::memory_order_relaxed);return;}
            }
            for(std::size_t d=0;d<n;++d)output[interleaved ? i*n+n-1-d : d*count+i]=T(values[d]*scale);
        }
    });
#ifdef SLIMCV_AVX2
    for(const auto& error:allocation_errors)if(error)std::rethrow_exception(error);
#endif
    return supported.load(std::memory_order_relaxed);
}
}}
namespace slimcv {
bool symmetric_eigenvalues_into(const void* const* fields,void* output,std::size_t count,std::size_t dimension,
    bool single,bool pair,PairPrecision precision,bool interleaved) {
    if(!dimension || dimension>64 || unsigned(precision)>unsigned(PairPrecision::wide_scalar_narrow_square))throw std::invalid_argument("invalid symmetric eigenvalue dimensions or precision");
    if(count>std::size_t(std::numeric_limits<std::ptrdiff_t>::max())/(dimension*(single ? sizeof(float) : sizeof(double))))throw std::overflow_error("symmetric eigenvalue dimensions overflow");
    if(!count)return true;
    if(!fields || !output)throw std::invalid_argument("nonnull eigenvalue buffers required");
    for(std::size_t i=0;i<dimension*(dimension+1)/2;++i)if(!fields[i])throw std::invalid_argument("nonnull eigenvalue component required");
    return single ? execute(fields,static_cast<float*>(output),count,dimension,pair,precision,interleaved)
                  : execute(fields,static_cast<double*>(output),count,dimension,pair,precision,interleaved);
}
}
