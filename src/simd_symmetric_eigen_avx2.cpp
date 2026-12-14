#include "symmetric_eigen_detail.hpp"
#include <immintrin.h>
#include <vector>
#include <type_traits>

namespace slimcv::simd { namespace {
__m256d absolute(__m256d value){return _mm256_andnot_pd(_mm256_set1_pd(-0.),value);}
__m256 absolute(__m256 value){return _mm256_andnot_ps(_mm256_set1_ps(-0.f),value);}
template<class T> __m256d load(const void* field,std::size_t i) {
    if constexpr(std::is_same_v<T,float>)return _mm256_cvtps_pd(_mm_loadu_ps(static_cast<const float*>(field)+i));
    else return _mm256_loadu_pd(static_cast<const double*>(field)+i);
}
template<class T> void store(T* destination,__m256d value) {
    if constexpr(std::is_same_v<T,float>)_mm_storeu_ps(destination,_mm256_cvtpd_ps(value));
    else _mm256_storeu_pd(destination,value);
}
struct alignas(32) Lanes {__m256d value;double output[4];};
template<class T> std::size_t run(const void* const* fields,T* output,std::size_t count,std::size_t n,
    std::size_t begin,std::size_t end,bool pair,bool interleaved,bool& supported) {
    auto i=begin;const auto limit=detail::eigen_limit<T>(n,pair);
    if constexpr(std::is_same_v<T,float>){
        if(pair && n==2){
            const auto bound=_mm256_set1_ps(float(limit)),half=_mm256_set1_ps(.5f);
            for(;i+8<=end;i+=8){
                const auto a=_mm256_loadu_ps(static_cast<const float*>(fields[0])+i),b=_mm256_loadu_ps(static_cast<const float*>(fields[1])+i),c=_mm256_loadu_ps(static_cast<const float*>(fields[2])+i);
                auto finite=_mm256_and_ps(_mm256_cmp_ps(absolute(a),bound,_CMP_LE_OQ),_mm256_cmp_ps(absolute(b),bound,_CMP_LE_OQ));
                finite=_mm256_and_ps(finite,_mm256_cmp_ps(absolute(c),bound,_CMP_LE_OQ));
                if(_mm256_movemask_ps(finite)!=255){supported=false;return i;}
                const auto mean=_mm256_mul_ps(_mm256_add_ps(a,c),half),difference=_mm256_mul_ps(_mm256_sub_ps(a,c),half);
                const auto root=_mm256_sqrt_ps(_mm256_add_ps(_mm256_mul_ps(b,b),_mm256_mul_ps(difference,difference)));
                const auto upper=_mm256_add_ps(mean,root),lower=_mm256_sub_ps(mean,root);
                if(interleaved){const auto lo=_mm256_unpacklo_ps(lower,upper),hi=_mm256_unpackhi_ps(lower,upper);
                    _mm256_storeu_ps(output+2*i,_mm256_permute2f128_ps(lo,hi,0x20));_mm256_storeu_ps(output+2*i+8,_mm256_permute2f128_ps(lo,hi,0x31));
                }else{_mm256_storeu_ps(output+i,upper);_mm256_storeu_ps(output+count+i,lower);}
            }
            return i;
        }
    }
    if(pair && n==2){
        const auto bound=_mm256_set1_pd(limit),half=_mm256_set1_pd(.5);
        for(;i+4<=end;i+=4){const auto a=load<T>(fields[0],i),b=load<T>(fields[1],i),c=load<T>(fields[2],i);
            auto finite=_mm256_and_pd(_mm256_cmp_pd(absolute(a),bound,_CMP_LE_OQ),_mm256_cmp_pd(absolute(b),bound,_CMP_LE_OQ));
            finite=_mm256_and_pd(finite,_mm256_cmp_pd(absolute(c),bound,_CMP_LE_OQ));
            if(_mm256_movemask_pd(finite)!=15){supported=false;return i;}
            const auto mean=_mm256_mul_pd(_mm256_add_pd(a,c),half),difference=_mm256_mul_pd(_mm256_sub_pd(a,c),half);
            const auto root=_mm256_sqrt_pd(_mm256_add_pd(_mm256_mul_pd(b,b),_mm256_mul_pd(difference,difference)));
            const auto upper=_mm256_add_pd(mean,root),lower=_mm256_sub_pd(mean,root);
            if(interleaved){const auto lo=_mm256_unpacklo_pd(lower,upper),hi=_mm256_unpackhi_pd(lower,upper);
                store(output+2*i,_mm256_permute2f128_pd(lo,hi,0x20));store(output+2*i+4,_mm256_permute2f128_pd(lo,hi,0x31));
            }else{store(output+i,upper);store(output+count+i,lower);}
        }
        return i;
    }
    const auto one=_mm256_set1_pd(1.),two=_mm256_set1_pd(2.),zero=_mm256_setzero_pd();
    const auto bound=_mm256_set1_pd(limit),inverse_tolerance=_mm256_set1_pd(1./detail::eigen_tolerance);
    if(end-begin<4)return i;
    if(n==1){
        for(;i+4<=end;i+=4){
            const auto x=load<T>(fields[0],i);
            if(_mm256_movemask_pd(_mm256_cmp_pd(absolute(x),bound,_CMP_LE_OQ))!=15){supported=false;return i;}
            store(output+i,x);
        }
        return i;
    }
    const auto signbit=_mm256_set1_pd(-0.);
    Lanes small_matrix[25],small_values[5];
    std::vector<Lanes> heap_matrix,heap_values;
    Lanes* matrix=small_matrix;
    Lanes* values=small_values;
    if(n>5){
        heap_matrix.resize(n*n);heap_values.resize(n);
        matrix=heap_matrix.data();values=heap_values.data();
    }
    const auto rotation_mask=[&](std::size_t p,std::size_t q){
        const auto local_scale=_mm256_max_pd(absolute(matrix[p*n+p].value),absolute(matrix[q*n+q].value));
        const auto off=absolute(matrix[p*n+q].value);
        return _mm256_cmp_pd(_mm256_mul_pd(off,inverse_tolerance),local_scale,_CMP_GT_OQ);
    };
    for(;i+4<=end;i+=4){
        auto scale=zero;
        auto diagonal=_mm256_castsi256_pd(_mm256_set1_epi64x(-1));
        std::size_t field=0;
        for(std::size_t r=0;r<n;++r)for(std::size_t c=r;c<n;++c){const auto x=load<T>(fields[field++],i);
            if(_mm256_movemask_pd(_mm256_cmp_pd(absolute(x),bound,_CMP_LE_OQ))!=15){supported=false;return i;}
            matrix[r*n+c].value=matrix[c*n+r].value=x;scale=_mm256_max_pd(scale,absolute(x));
            if(r!=c)diagonal=_mm256_and_pd(diagonal,_mm256_cmp_pd(x,zero,_CMP_EQ_OQ));
        }
        scale=_mm256_blendv_pd(scale,one,diagonal);
        if(_mm256_movemask_pd(diagonal)!=15){
            for(std::size_t k=0;k<n*n;++k){
                auto& x=matrix[k];
                const auto normalized=_mm256_div_pd(x.value,scale);
                const auto lost=_mm256_and_pd(_mm256_cmp_pd(x.value,zero,_CMP_NEQ_OQ),
                                              _mm256_cmp_pd(normalized,zero,_CMP_EQ_OQ));
                if(_mm256_movemask_pd(lost)){supported=false;return i;}
                x.value=normalized;
            }
        }
        bool cardano_done=false;
        if(n==3 && _mm256_movemask_pd(diagonal)==0){
            const auto a00=matrix[0].value,a01=matrix[1].value,a02=matrix[2].value;
            const auto a11=matrix[4].value,a12=matrix[5].value,a22=matrix[8].value;
            const auto p1=_mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(a01,a01),_mm256_mul_pd(a02,a02)),_mm256_mul_pd(a12,a12));
            const auto q=_mm256_mul_pd(_mm256_add_pd(_mm256_add_pd(a00,a11),a22),_mm256_set1_pd(1./3.));
            const auto d0=_mm256_sub_pd(a00,q),d1=_mm256_sub_pd(a11,q),d2=_mm256_sub_pd(a22,q);
            const auto p2=_mm256_add_pd(_mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(d0,d0),_mm256_mul_pd(d1,d1)),_mm256_mul_pd(d2,d2)),_mm256_mul_pd(two,p1));
            const auto p=_mm256_sqrt_pd(_mm256_mul_pd(p2,_mm256_set1_pd(1./6.)));
            if(_mm256_movemask_pd(_mm256_cmp_pd(p,_mm256_set1_pd(1e-3),_CMP_GT_OQ))==15){
                const auto invp=_mm256_div_pd(one,p);
                const auto b00=_mm256_mul_pd(d0,invp),b11=_mm256_mul_pd(d1,invp),b22=_mm256_mul_pd(d2,invp);
                const auto b01=_mm256_mul_pd(a01,invp),b02=_mm256_mul_pd(a02,invp),b12=_mm256_mul_pd(a12,invp);
                const auto det=_mm256_add_pd(
                    _mm256_sub_pd(
                        _mm256_mul_pd(b00,_mm256_sub_pd(_mm256_mul_pd(b11,b22),_mm256_mul_pd(b12,b12))),
                        _mm256_mul_pd(b01,_mm256_sub_pd(_mm256_mul_pd(b01,b22),_mm256_mul_pd(b12,b02)))),
                    _mm256_mul_pd(b02,_mm256_sub_pd(_mm256_mul_pd(b01,b12),_mm256_mul_pd(b11,b02))));
                const auto r=_mm256_mul_pd(_mm256_set1_pd(.5),det);
                if(_mm256_movemask_pd(_mm256_cmp_pd(absolute(r),_mm256_set1_pd(0.99),_CMP_LE_OQ))==15){
                    alignas(32) double rv[4],cv[4];
                    _mm256_store_pd(rv,r);
                    for(int lane=0;lane<4;++lane)cv[lane]=std::cos(std::acos(rv[lane])*(1./3.));
                    const auto c=_mm256_load_pd(cv);
                    const auto s=_mm256_sqrt_pd(_mm256_max_pd(zero,_mm256_sub_pd(one,_mm256_mul_pd(c,c))));
                    const auto e0=_mm256_add_pd(q,_mm256_mul_pd(_mm256_mul_pd(two,p),c));
                    const auto e2=_mm256_sub_pd(q,_mm256_mul_pd(p,_mm256_add_pd(c,_mm256_mul_pd(_mm256_set1_pd(1.73205080756887729353),s))));
                    const auto e1=_mm256_sub_pd(_mm256_sub_pd(_mm256_mul_pd(_mm256_set1_pd(3.),q),e0),e2);
                    values[0].value=e0;values[1].value=e1;values[2].value=e2;
                    cardano_done=true;
                }
            }
        }
        if(!cardano_done){
            if(n>32){
                for(std::size_t d=32;d<n;++d){
                    const auto value=matrix[d*n+d].value;
                    const auto clear=_mm256_and_pd(diagonal,_mm256_cmp_pd(value,zero,_CMP_EQ_OQ));
                    matrix[d*n+d].value=_mm256_blendv_pd(value,zero,clear);
                }
            }
            bool converged=false;
            for(int sweep=0;sweep<48 && !converged;++sweep){
                for(std::size_t p=0;p<n;++p)for(std::size_t q=p+1;q<n;++q){
                    const auto off=matrix[p*n+q].value;const auto active=rotation_mask(p,q);
                    if(!_mm256_movemask_pd(active))continue;
                    const auto denominator=_mm256_blendv_pd(one,_mm256_mul_pd(two,off),active);
                    const auto theta=_mm256_div_pd(_mm256_sub_pd(matrix[q*n+q].value,matrix[p*n+p].value),denominator);
                    const auto sign=_mm256_or_pd(one,_mm256_and_pd(theta,signbit));
                    auto t=_mm256_div_pd(sign,_mm256_add_pd(absolute(theta),_mm256_sqrt_pd(_mm256_add_pd(one,_mm256_mul_pd(theta,theta)))));
                    t=_mm256_and_pd(t,active);
                    const auto c=_mm256_div_pd(one,_mm256_sqrt_pd(_mm256_add_pd(one,_mm256_mul_pd(t,t)))),s=_mm256_mul_pd(t,c);
                    const auto shift=_mm256_mul_pd(t,off);
                    // Inactive lanes must retain their original values: adding a
                    // zero shift can change the sign of a zero eigenvalue.
                    matrix[p*n+p].value=_mm256_blendv_pd(matrix[p*n+p].value,_mm256_sub_pd(matrix[p*n+p].value,shift),active);
                    matrix[q*n+q].value=_mm256_blendv_pd(matrix[q*n+q].value,_mm256_add_pd(matrix[q*n+q].value,shift),active);
                    matrix[p*n+q].value=matrix[q*n+p].value=_mm256_blendv_pd(off,zero,active);
                    for(std::size_t k=0;k<n;++k)if(k!=p && k!=q){const auto a=matrix[k*n+p].value,b=matrix[k*n+q].value;
                        matrix[k*n+p].value=matrix[p*n+k].value=_mm256_blendv_pd(a,_mm256_sub_pd(_mm256_mul_pd(c,a),_mm256_mul_pd(s,b)),active);
                        matrix[k*n+q].value=matrix[q*n+k].value=_mm256_blendv_pd(b,_mm256_add_pd(_mm256_mul_pd(s,a),_mm256_mul_pd(c,b)),active);
                    }
                }
                converged=true;
                for(std::size_t p=0;p<n && converged;++p)for(std::size_t q=p+1;q<n;++q){
                    if(_mm256_movemask_pd(rotation_mask(p,q))){
                        converged=false;
                        break;
                    }
                }
            }
            if(!converged){supported=false;return i;}
            if(n>21){
                // LAPACK's high-dimension tie ordering depends on scalar pivot
                // positions. Keep the cubic rotations vectorized, sorting only
                // the small final diagonal separately in each lane.
                for(std::size_t d=0;d<n;++d)_mm256_store_pd(values[d].output,matrix[d*n+d].value);
                for(std::size_t lane=0;lane<4;++lane){
                    double ordered[64];for(std::size_t d=0;d<n;++d)ordered[d]=values[d].output[lane];
                    detail::eigen_sort_descending(ordered,n);
                    for(std::size_t d=0;d<n;++d)values[d].output[lane]=ordered[d];
                }
                for(std::size_t d=0;d<n;++d)values[d].value=_mm256_load_pd(values[d].output);
            }else{
                for(std::size_t d=0;d<n;++d)values[d].value=matrix[(n-1-d)*n+n-1-d].value;
                for(std::size_t pass=0;pass<n;++pass)for(std::size_t a=0;a+1<n-pass;++a){
                    const auto x=values[a].value,y=values[a+1].value;
                    const auto swap=_mm256_cmp_pd(x,y,_CMP_LT_OQ);
                    values[a].value=_mm256_blendv_pd(x,y,swap);
                    values[a+1].value=_mm256_blendv_pd(y,x,swap);
                }
            }
        }
        if(interleaved){
            for(std::size_t d=0;d<n;++d)_mm256_store_pd(values[d].output,_mm256_mul_pd(values[d].value,scale));
            for(std::size_t lane=0;lane<4;++lane)for(std::size_t d=0;d<n;++d)output[(i+lane)*n+n-1-d]=T(values[d].output[lane]);
        }else for(std::size_t d=0;d<n;++d)store(output+d*count+i,_mm256_mul_pd(values[d].value,scale));
    }
    return i;
}
}}
namespace slimcv::simd {
std::size_t symmetric_eigenvalues(const void* const* fields,void* output,std::size_t count,std::size_t dimension,
    std::size_t begin,std::size_t end,bool single,bool pair,bool interleaved,bool& supported) {
    return single ? run(fields,static_cast<float*>(output),count,dimension,begin,end,pair,interleaved,supported)
                  : run(fields,static_cast<double*>(output),count,dimension,begin,end,pair,interleaved,supported);
}
}
