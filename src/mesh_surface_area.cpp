#include "mesh_surface_area.hpp"
#include "execution.hpp"
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <type_traits>
#include <vector>

namespace slimcv::detail {
namespace {
template<class T>T checked(T value,bool& accepted){
    using Word=std::conditional_t<sizeof(T)==4,std::uint32_t,std::uint64_t>;
    Word word;std::memcpy(&word,&value,sizeof(word));
    constexpr Word sign=Word(1)<<(sizeof(T)*8-1);
    constexpr Word exponent=sizeof(T)==4?Word(0x7f800000u):Word(UINT64_C(0x7ff0000000000000));
    const auto magnitude=word&~sign;
    accepted&=magnitude==0||((magnitude&exponent)!=0&&(magnitude&exponent)!=exponent);
    return value;
}
template<class T>T face_norm(const T* v0,const T* v1,const T* v2,bool& accepted){
    T a[3],b[3],cross[3],squares[3];
    for(std::size_t j=0;j<3;++j){
        const auto first=checked(v0[j],accepted);
        a[j]=checked(T(first-checked(v1[j],accepted)),accepted);
        b[j]=checked(T(first-checked(v2[j],accepted)),accepted);
    }
    for(std::size_t j=0;j<3;++j){
        const auto k=(j+1)%3,l=(j+2)%3;
        const auto first=checked(T(a[k]*b[l]),accepted),second=checked(T(a[l]*b[k]),accepted);
        cross[j]=checked(T(first-second),accepted);
        squares[j]=checked(T(cross[j]*cross[j]),accepted);
    }
    const auto sum=checked(T(checked(T(squares[0]+squares[1]),accepted)+squares[2]),accepted);
    return checked(T(std::sqrt(sum)),accepted);
}
void check_workers(int workers) {
    if(workers<1||workers>1024)throw std::invalid_argument("mesh worker snapshot outside [1,1024]");
#ifndef _OPENMP
    if(workers!=1)throw std::invalid_argument("this build has no OpenMP support");
#endif
}

template<class T, class Compute>
ColocScalar reduce_norms(std::size_t faces, ColocType type, ColocReductionPlan plan, int workers, Compute compute) {
    // The frozen engineering envelope requires (F+16)*u < 1/4.
    if constexpr (std::numeric_limits<std::size_t>::digits >= std::numeric_limits<T>::digits - 2) {
        constexpr auto frontier = (UINT64_C(1) << (std::numeric_limits<T>::digits - 2)) - 16;
        if (faces >= static_cast<std::size_t>(frontier))
            throw ColocProviderRequired("mesh reduction length is a provider frontier");
    }
    if(!coloc_fp_supported())throw ColocProviderRequired("mesh floating environment is a provider frontier");
    const auto team=faces>=parallel_min?workers:1;
    auto norms = faces ? std::make_unique_for_overwrite<T[]>(faces) : nullptr;
    std::vector<unsigned char> refused(static_cast<std::size_t>(team),0);
    partition(faces,team,[&](auto begin,auto end,auto worker){
        std::fenv_t saved;
        if(!coloc_fp_supported()||std::feholdexcept(&saved)){refused[worker]=1;return;}
        bool accepted=true;
        compute(begin,end,norms.get(),accepted);
        const auto flags=std::fetestexcept(FE_INVALID|FE_DIVBYZERO|FE_OVERFLOW|FE_UNDERFLOW);
        refused[worker]=!accepted||flags;
        std::fesetenv(&saved);
    });
    for(auto value:refused)if(value)throw ColocProviderRequired("mesh exceptional face arithmetic is a provider frontier");
    const std::ptrdiff_t step=sizeof(T);
    const ColocView view{norms.get(),norms.get(),faces*sizeof(T),{&faces,1},{&step,1},type,false};
    auto result=coloc_sum(view,plan);T sum;std::memcpy(&sum,&result.bits,sizeof(T));
    bool accepted=true;checked(sum,accepted);
    if(result.fp_status||!accepted)throw ColocProviderRequired("mesh exceptional reduction is a provider frontier");
    return result;
}

template<class T>ColocScalar area(const MeshAreaInput& input,ColocReductionPlan plan,int workers){
    const auto limit=std::size_t(std::numeric_limits<std::ptrdiff_t>::max());
    if(input.vertices_per_face>limit/(3*sizeof(T))||
       (input.faces&&input.faces>limit/(input.vertices_per_face*3*sizeof(T))))
        throw std::overflow_error("mesh gathered extent overflow");
    const auto stride=input.vertices_per_face*3;
    const auto* data=static_cast<const T*>(input.data);
#ifdef SLIMCV_AVX2
    const bool vectorized=has_avx2();
#endif
    return reduce_norms<T>(input.faces,input.type,plan,workers,[&](auto begin,auto end,T* out,bool& accepted) {
#ifdef SLIMCV_AVX2
        if(vectorized && begin<end)
            begin+=simd::mesh_face_norms(data+begin*stride,input.type,end-begin,stride,out+begin,accepted);
#endif
        for(auto i=begin;i<end;++i) {
            const auto* v=data+i*stride;
            out[i]=face_norm(v,v+3,v+6,accepted);
        }
    });
}

using Indices = bool (*)(const unsigned char*, const IndexedMeshAreaInput&, std::size_t (&)[3]);

template<class I>
bool face_indices(const unsigned char* row, const IndexedMeshAreaInput& in, std::size_t (&triangle)[3]) {
    for (std::size_t j = 0; j < in.vertices_per_face; ++j) {
        I index;
        std::memcpy(&index, row + static_cast<std::ptrdiff_t>(j) * in.index_stride, sizeof(I));
        if constexpr (sizeof(I) > 1) {
            if (in.swapped_indices) {
                auto* bytes = reinterpret_cast<unsigned char*>(&index);
                std::reverse(bytes, bytes + sizeof(I));
            }
        }
        std::uint64_t normalized;
        if constexpr (std::is_signed_v<I>) {
            const auto value = static_cast<std::int64_t>(index);
            normalized = static_cast<std::uint64_t>(value < 0 ? value + static_cast<std::int64_t>(in.vertex_count) : value);
        } else {
            normalized = index;
        }
        // Replay NumPy indexing on refusal. This also preserves its exact
        // intp cast and error text for unsigned/wider-than-intp indices.
        if (normalized >= in.vertex_count) return false;
        if (j < 3) triangle[j] = static_cast<std::size_t>(normalized);
    }
    return true;
}

template<class T>
ColocScalar indexed_area(const IndexedMeshAreaInput& in, Indices read, ColocReductionPlan plan, int workers) {
    const auto limit = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
    if (in.vertex_count > limit / (3 * sizeof(T)) || in.faces > limit / sizeof(T))
        throw std::overflow_error("mesh indexed extent overflow");
    if (plan.profile != ColocProfile::numpy_1244 && plan.profile != ColocProfile::numpy_254)
        throw std::invalid_argument("unknown colocalization NumPy profile");
    if (!plan.buffer_elements)
        throw std::invalid_argument("colocalization reduction buffer must be positive");
    // The frozen engineering envelope requires (F+16)*u < 1/4.
    if constexpr (std::numeric_limits<std::size_t>::digits >= std::numeric_limits<T>::digits - 2) {
        constexpr auto frontier = (UINT64_C(1) << (std::numeric_limits<T>::digits - 2)) - 16;
        if (in.faces >= static_cast<std::size_t>(frontier))
            throw ColocProviderRequired("mesh reduction length is a provider frontier");
    }
    if (!coloc_fp_supported())
        throw ColocProviderRequired("mesh floating environment is a provider frontier");

    ColocScalar result{};
    result.type = in.type;
    if (!in.faces) return result;

    const auto* vertices = static_cast<const T*>(in.vertices);
    const auto* indices = static_cast<const unsigned char*>(in.indices);
    const auto team = in.faces >= parallel_min ? workers : 1;
#ifdef SLIMCV_AVX2
    const bool vectorized = has_avx2();
#endif
    std::vector<T> thread_sums(static_cast<std::size_t>(team), T(0));
    std::vector<unsigned char> refused(static_cast<std::size_t>(team), 0);

    partition(in.faces, team, [&](auto begin, auto end, auto worker) {
        std::fenv_t saved;
        if (!coloc_fp_supported() || std::feholdexcept(&saved)) {
            refused[worker] = 1;
            return;
        }
        bool accepted = true;
        // O(1) per-thread binary-tree pairwise summation stack (64 slots cover 2^64 faces).
        std::array<T, 64> stack{};
        std::uint64_t count = 0;
        const auto push_sum = [&](T value) {
            std::size_t slot = 0;
            for (std::uint64_t m = count; m & 1ULL; m >>= 1, ++slot) {
                value = checked(T(stack[slot] + value), accepted);
            }
            stack[slot] = value;
            ++count;
        };

        constexpr std::size_t batch = 64;
        T gathered[batch * 9];
        T norms_buf[batch];
        for (auto i = begin; i < end;) {
            const auto n_batch = std::min(batch, end - i);
            for (std::size_t k = 0; k < n_batch; ++k) {
                std::size_t v[3];
                if (!read(indices + static_cast<std::ptrdiff_t>(i + k) * in.face_stride, in, v)) {
                    accepted = false;
                    break;
                }
                T* dst = gathered + k * 9;
                const T* v0 = vertices + 3 * v[0];
                const T* v1 = vertices + 3 * v[1];
                const T* v2 = vertices + 3 * v[2];
                dst[0] = v0[0]; dst[1] = v0[1]; dst[2] = v0[2];
                dst[3] = v1[0]; dst[4] = v1[1]; dst[5] = v1[2];
                dst[6] = v2[0]; dst[7] = v2[1]; dst[8] = v2[2];
            }
            if (!accepted) break;
            std::size_t done = 0;
#ifdef SLIMCV_AVX2
            if (vectorized)
                done = simd::mesh_face_norms(gathered, in.type, n_batch, 9, norms_buf, accepted);
#endif
            for (std::size_t k = done; k < n_batch; ++k) {
                const T* g = gathered + k * 9;
                norms_buf[k] = face_norm(g, g + 3, g + 6, accepted);
            }
            if (!accepted) break;
            for (std::size_t k = 0; k < n_batch; ++k) push_sum(norms_buf[k]);
            i += n_batch;
        }
        T partial = T(0);
        if (accepted) {
            std::uint64_t m = count;
            for (std::size_t slot = 0; m != 0; m >>= 1, ++slot) {
                if (m & 1ULL) partial = checked(T(partial + stack[slot]), accepted);
            }
            thread_sums[worker] = partial;
        }
        const auto flags = std::fetestexcept(FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW | FE_UNDERFLOW);
        refused[worker] = !accepted || flags;
        std::fesetenv(&saved);
    });

    for (auto value : refused) {
        if (value) throw ColocProviderRequired("mesh exceptional face arithmetic is a provider frontier");
    }

    std::fenv_t saved;
    if (!coloc_fp_supported() || std::feholdexcept(&saved))
        throw ColocProviderRequired("mesh floating environment is a provider frontier");
    T total = T(0);
    bool accepted = true;
    for (int w = 0; w < team; ++w) {
        total = checked(T(total + thread_sums[static_cast<std::size_t>(w)]), accepted);
    }
    const auto flags = std::fetestexcept(FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW | FE_UNDERFLOW);
    std::fesetenv(&saved);
    if (!accepted || flags)
        throw ColocProviderRequired("mesh exceptional reduction is a provider frontier");
    std::memcpy(&result.bits, &total, sizeof(T));
    return result;
}
} // namespace

ColocScalar mesh_surface_area(const MeshAreaInput& input,ColocReductionPlan plan,int workers){
    check_workers(workers);
    if(input.vertices_per_face<3||(input.faces&&!input.data))throw std::invalid_argument("invalid prepared mesh shape or buffer");
    if(input.type==ColocType::float32)return area<float>(input,plan,workers);
    if(input.type==ColocType::float64)return area<double>(input,plan,workers);
    throw std::invalid_argument("prepared mesh requires float32 or float64");
}

ColocScalar mesh_surface_area_indexed(const IndexedMeshAreaInput& input, ColocReductionPlan plan, int workers) {
    check_workers(workers);
    if (input.vertices_per_face < 3 || (input.vertex_count && !input.vertices) || (input.faces && !input.indices))
        throw std::invalid_argument("invalid indexed mesh shape or buffer");
    const auto valid_stride = [](std::size_t n, std::ptrdiff_t stride) {
        constexpr auto limit = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
        const auto magnitude = stride < 0 ? static_cast<std::size_t>(-(stride + 1)) + 1 : static_cast<std::size_t>(stride);
        return n <= limit && (!magnitude || n == 0 || n - 1 <= limit / magnitude);
    };
    if (input.faces && (!valid_stride(input.faces, input.face_stride) ||
                        !valid_stride(input.vertices_per_face, input.index_stride)))
        throw std::overflow_error("mesh index stride overflow");
    Indices read;
    switch (input.index_bytes) {
    case 1: read = input.signed_indices ? face_indices<std::int8_t> : face_indices<std::uint8_t>; break;
    case 2: read = input.signed_indices ? face_indices<std::int16_t> : face_indices<std::uint16_t>; break;
    case 4: read = input.signed_indices ? face_indices<std::int32_t> : face_indices<std::uint32_t>; break;
    case 8: read = input.signed_indices ? face_indices<std::int64_t> : face_indices<std::uint64_t>; break;
    default: throw std::invalid_argument("unsupported mesh index size");
    }
    if (input.type == ColocType::float32) return indexed_area<float>(input, read, plan, workers);
    if (input.type == ColocType::float64) return indexed_area<double>(input, read, plan, workers);
    throw std::invalid_argument("indexed mesh requires float32 or float64");
}
}
