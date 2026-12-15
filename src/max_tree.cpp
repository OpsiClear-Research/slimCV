#include "slimcv/max_tree.hpp"
#include "max_tree_stages.hpp"
#include "slimcv/runtime.hpp"
#include "execution.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <type_traits>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__SSE__) || defined(_M_X64) || defined(_M_IX86)
#include <xmmintrin.h>
#endif

namespace slimcv {
#ifdef SLIMCV_AVX2
namespace simd {
void max_tree_copy(const void*,void*,std::size_t);
void max_tree_invert(const void*,void*,std::size_t,MaxTreeType);
}
#endif
namespace {
struct Span { std::uintptr_t begin,end; };
struct GuardEnvironment {
    std::fenv_t saved{},held{}; bool valid=false,stored=false;
#if defined(__SSE__) || defined(_M_X64) || defined(_M_IX86)
    unsigned csr=_mm_getcsr();
#endif
    GuardEnvironment() noexcept { stored=std::fegetenv(&saved)==0; valid=stored && std::feholdexcept(&held)==0; }
    ~GuardEnvironment() noexcept {
        if(stored)std::fesetenv(&saved);
#if defined(__SSE__) || defined(_M_X64) || defined(_M_IX86)
        _mm_setcsr(csr);
#endif
    }
};
bool fp_profile() {
    if(std::fegetround()!=FE_TONEAREST)return false;
#if defined(__SSE__) || defined(_M_X64) || defined(_M_IX86)
    if(_mm_getcsr() & ((1u<<15)|(1u<<6)|(3u<<13)))return false;
#endif
    return true;
}
bool multiply(std::size_t a,std::size_t b,std::size_t& result) {
    if(a && b>std::numeric_limits<std::size_t>::max()/a)return false;
    result=a*b;return true;
}
bool add_span(const void* pointer,std::size_t count,std::size_t expected,
              std::size_t width,std::array<Span,14>& spans,std::size_t& used) {
    if(!pointer || count!=expected || count>std::size_t(std::numeric_limits<std::ptrdiff_t>::max())/width)return false;
    auto begin=reinterpret_cast<std::uintptr_t>(pointer);auto bytes=count*width;
    if(begin%width || bytes>std::numeric_limits<std::uintptr_t>::max()-begin)return false;
    Span next{begin,begin+bytes};
    for(std::size_t k=0;k<used;++k)if(next.begin<spans[k].end && spans[k].begin<next.end)return false;
    if(used==spans.size())return false;
    spans[used++]=next;return true;
}
bool closing(MaxTreeOperation op) { return op==MaxTreeOperation::area_closing || op==MaxTreeOperation::diameter_closing; }
bool diameter(MaxTreeOperation op) { return op==MaxTreeOperation::diameter_opening || op==MaxTreeOperation::diameter_closing; }
bool filtered(MaxTreeOperation op) { return op!=MaxTreeOperation::tree && op!=MaxTreeOperation::local_maxima; }
bool provided_tree(MaxTreeProvided p) { return p.parent.data || p.traverser.data || p.parent.elements || p.traverser.elements; }

template<class T> T inverse(T value) {
    if constexpr(std::is_floating_point_v<T>)return T(T(1)-value);
    else if constexpr(std::is_unsigned_v<T>)return T(std::numeric_limits<T>::max()-value);
    else return T(T(-1)-value);
}
template<class T> const char* typed_guard(const MaxTreeImageND& image,const MaxTreeParameters& parameters,MaxTreeProvided p) {
    const auto* values=static_cast<const T*>(image.data);
    if constexpr(std::is_floating_point_v<T>)
        for(std::size_t i=0;i<image.elements;++i)if(!std::isfinite(values[i]))return "max-tree input must be finite";
    if(!provided_tree(p))return nullptr;
    const bool inverted=closing(parameters.operation);
    auto value=[&](std::int64_t pixel) {return inverted?inverse(values[pixel]):values[pixel];};
    auto less=[&](std::int64_t left,std::int64_t right) {
        T a=value(left),b=value(right);return a<b || (!(b<a) && left<right);
    };
    for(std::size_t i=0;i<image.elements;++i) {
        const auto pixel=p.traverser.data[i];
        if(pixel<0 || std::uint64_t(pixel)>=image.elements)return "provided traverser index is out of bounds";
        if(i && !less(p.traverser.data[i-1],pixel))return "provided traverser must be the stable intensity permutation";
    }
    const auto root=p.traverser.data[0];
    if(p.parent.data[root]!=root)return "provided tree must have a self root";
    for(std::size_t i=0;i<image.elements;++i) {
        const auto q=p.parent.data[i];
        if(q<0 || std::uint64_t(q)>=image.elements)return "provided parent index is out of bounds";
        if(std::int64_t(i)!=root && !less(q,std::int64_t(i)))return "provided parent must precede its child";
        if(value(std::int64_t(i))<value(q))return "provided parent intensity exceeds child intensity";
    }
    return nullptr;
}

template<class F> int independent(std::size_t n,int requested,F body) {
    const int workers=n>=detail::parallel_min?requested:1;std::atomic<int> team{1};
    detail::partition(n,workers,[&](std::size_t begin,std::size_t end,std::size_t id) {
#ifdef _OPENMP
        if(id==0)team.store(omp_get_num_threads());
#else
        (void)id;
#endif
        body(begin,end);
    });
    return team.load();
}
template<class T> void invert_range(const T* source,T* output,std::size_t n,MaxTreeType type,bool vectorized,bool binary) {
    if constexpr(std::is_same_v<T,std::uint8_t>) {
        if(binary) {
            for(std::size_t i=0;i<n;++i)output[i]=!source[i];
            return;
        }
    }
#ifdef SLIMCV_AVX2
    if(vectorized){simd::max_tree_invert(source,output,n,type);return;}
#else
    (void)vectorized;(void)type;
#endif
    for(std::size_t i=0;i<n;++i)output[i]=inverse(source[i]);
}
std::array<std::int64_t,4> coordinates(std::size_t pixel,const MaxTreeImageND& image) {
    std::array<std::int64_t,4> result{};
    for(std::size_t k=image.shape.size()-1;k>0;--k){result[k]=std::int64_t(pixel%image.shape[k]);pixel/=image.shape[k];}
    result[0]=std::int64_t(pixel);
    return result;
}
template<class I> void advance_point(std::array<I,4>& point,std::span<const std::size_t> shape) {
    for(std::size_t d=shape.size();d-->0;) {
        if(++point[d]<static_cast<I>(shape[d]))break;
        point[d]=0;
    }
}
struct FastDiv31 {
    std::uint64_t mult;
    std::uint32_t divisor;
    unsigned shift;
    explicit FastDiv31(std::size_t d) noexcept : divisor(static_cast<std::uint32_t>(d)) {
        const unsigned l=static_cast<unsigned>(std::bit_width(divisor-1u));
        shift=31u+l;
        mult=((std::uint64_t{1}<<shift)+divisor-1u)/divisor;
    }
    std::uint32_t div(std::uint32_t x) const noexcept {
        return static_cast<std::uint32_t>((std::uint64_t{x}*mult)>>shift);
    }
};
// Two bits per axis encode which faces a step would cross. Offsets that
// coincide on short axes must remain distinct: their valid faces differ.
struct Neighbor {std::int32_t flat;std::uint8_t faces,distance;};
struct Neighborhood {std::array<Neighbor,80> neighbors{};std::size_t size=0;};
Neighborhood neighborhood(const MaxTreeImageND& image,int connectivity) {
    Neighborhood result;
    std::array<int,4> radius{};
    for(std::size_t d=0;d<image.shape.size();++d)radius[d]=image.shape[d]>1;
    // C-order footprint, then stable ascending squared distance.
    for(int a=-radius[0];a<=radius[0];++a)for(int b=-radius[1];b<=radius[1];++b)
        for(int c=-radius[2];c<=radius[2];++c)for(int d=-radius[3];d<=radius[3];++d) {
            const int distance=a*a+b*b+c*c+d*d;
            if(!distance || distance>connectivity)continue;
            const std::array<int,4> delta{{a,b,c,d}};
            std::int64_t offset=0;
            unsigned faces=0;
            for(std::size_t k=0;k<image.shape.size();++k) {
                offset=offset*std::int64_t(image.shape[k])+delta[k];
                if(delta[k])faces|=1u<<(2*k+(delta[k]>0));
            }
            Neighbor next{std::int32_t(offset),std::uint8_t(faces),std::uint8_t(distance)};
            auto position=result.size++;
            while(position && result.neighbors[position-1].distance>distance){result.neighbors[position]=result.neighbors[position-1];--position;}
            result.neighbors[position]=next;
        }
    return result;
}
template<bool CountSteps=false> std::int64_t representative(std::int64_t* roots,std::int64_t cursor,
                                                         std::size_t* steps=nullptr) noexcept {
    while(roots[cursor]!=roots[roots[cursor]]) {
        if constexpr(CountSteps)++*steps;
        roots[cursor]=roots[roots[cursor]];
        cursor=roots[cursor];
    }
    return roots[cursor];
}

template<class T> auto radix_key(T value) noexcept {
    if constexpr(std::is_same_v<T,float>) {
        std::uint32_t bits{};
        std::memcpy(&bits,&value,sizeof(bits));
        if(bits==0x80000000u)bits=0u;
        const std::uint32_t mask=(bits&0x80000000u)?0xFFFFFFFFu:0x80000000u;
        return bits^mask;
    } else if constexpr(std::is_same_v<T,double>) {
        std::uint64_t bits{};
        std::memcpy(&bits,&value,sizeof(bits));
        constexpr std::uint64_t sign=std::uint64_t{1}<<63;
        if(bits==sign)bits=0u;
        const std::uint64_t mask=(bits&sign)?~std::uint64_t{0}:sign;
        return bits^mask;
    } else {
        using U=std::make_unsigned_t<T>;
        constexpr U sign_bit=std::is_signed_v<T>?U(U{1}<<(std::numeric_limits<U>::digits-1)):U{0};
        return static_cast<U>(static_cast<U>(value)^sign_bit);
    }
}

template<class T> std::size_t build_tree(const T* values,const MaxTreeImageND& image,int connectivity,
                                        const MaxTreeWorkspace& w,std::size_t compact_limit) {
    const auto n=image.elements;auto* parent=w.parent.data;auto* roots=w.roots.data;
    auto* order=w.traverser.data;auto* scratch=w.sort_scratch.data ? w.sort_scratch.data : roots;
    const auto constant_tree=[&] {
        std::fill_n(parent,n,std::int64_t{0});
        for(std::size_t i=0;i<n;++i)order[i]=std::int64_t(i);
        return std::size_t{1};
    };
    constexpr std::size_t passes=sizeof(T);
    if constexpr(passes==1) {
        // Ascending source indices make equal-value placement exactly stable.
        std::array<std::size_t,256> next{};
        for(std::size_t i=0;i<n;++i)++next[radix_key(values[i])];
        if(next[radix_key(values[0])]==n)return constant_tree();
        std::size_t prefix=0;
        for(auto& count:next){const auto frequency=count;count=prefix;prefix+=frequency;}
        for(std::size_t i=0;i<n;++i)order[next[radix_key(values[i])]++]=std::int64_t(i);
    } else {
        std::array<std::array<std::size_t,256>,passes> hist{};
        for(std::size_t i=0;i<n;++i) {
            const auto key=radix_key(values[i]);
            for(std::size_t p=0;p<passes;++p)++hist[p][static_cast<std::size_t>((key>>(p*8))&0xFFu)];
        }
        const auto first_key=radix_key(values[0]);
        std::array<std::size_t,passes> active{};
        std::size_t active_count=0;
        for(std::size_t p=0;p<passes;++p) {
            const auto first_bin=static_cast<std::size_t>((first_key>>(p*8))&0xFFu);
            if(hist[p][first_bin]!=n) {
                active[active_count++]=p;
                std::size_t prefix=0;
                for(std::size_t bin=0;bin<256;++bin) {
                    const auto count=hist[p][bin];
                    hist[p][bin]=prefix;
                    prefix+=count;
                }
            }
        }
        if(active_count==0)return constant_tree();
        std::int64_t* dst=(active_count&1u)?order:scratch;
        const unsigned shift0=static_cast<unsigned>(active[0]*8);
        auto& off0=hist[active[0]];
        for(std::size_t i=0;i<n;++i) {
            dst[off0[static_cast<std::size_t>((radix_key(values[i])>>shift0)&0xFFu)]++]=std::int64_t(i);
        }
        std::int64_t* src=dst;
        dst=(dst==order)?scratch:order;
        for(std::size_t a=1;a<active_count;++a) {
            const unsigned shift=static_cast<unsigned>(active[a]*8);
            auto& off=hist[active[a]];
            for(std::size_t i=0;i<n;++i) {
                const auto pixel=src[i];
                dst[off[static_cast<std::size_t>((radix_key(values[std::size_t(pixel)])>>shift)&0xFFu)]++]=pixel;
            }
            std::swap(src,dst);
        }
    }
    const auto neighbors=neighborhood(image,connectivity);
    std::unique_ptr<std::uint8_t[]> rank_storage(new std::uint8_t[n]);
    auto* const rank=rank_storage.get();
    std::unique_ptr<std::int64_t[]> owned_lowest;
    std::int64_t* lowest=w.sort_scratch.data;
    if(!lowest) {
        owned_lowest=std::make_unique_for_overwrite<std::int64_t[]>(n);
        lowest=owned_lowest.get();
    }
    const auto unite_neighbor=[&](std::int64_t p,std::int64_t& zp,std::int64_t q) {
        if(parent[q]<0)return;
        // Advance as well as shorten the path; union-by-rank guarantees
        // worst-case O(N alpha(N)) while lowest[root] preserves exact ties.
        const auto zq=representative(roots,q);
        if(zq!=zp) {
            parent[lowest[zq]]=p;
            if(rank[zp]<rank[zq]) {
                roots[zp]=zq;
                lowest[zq]=p;
                zp=zq;
            } else {
                roots[zq]=zp;
                if(rank[zp]==rank[zq])++rank[zp];
            }
        }
    };
    const auto relax_interior=[&](std::int64_t p) {
        lowest[p]=p;rank[p]=0;
        std::int64_t zp=p;
        for(std::size_t k=0;k<neighbors.size;++k)
            unite_neighbor(p,zp,p+neighbors.neighbors[k].flat);
    };
    const auto tree_rank=image.shape.size();
    const auto relax_boundary=[&](std::int64_t p,const std::array<std::int64_t,4>& position) {
        lowest[p]=p;rank[p]=0;
        std::int64_t zp=p;
        unsigned faces=0;
        for(std::size_t d=0;d<tree_rank;++d) {
            if(!position[d])faces|=1u<<(2*d);
            if(std::size_t(position[d]+1)==image.shape[d])faces|=2u<<(2*d);
        }
        for(std::size_t k=0;k<neighbors.size;++k) {
            const auto& neighbor=neighbors.neighbors[k];
            if(faces&neighbor.faces)continue;
            unite_neighbor(p,zp,p+neighbor.flat);
        }
    };
    if(tree_rank==1) {
        for(std::size_t index=n;index-->0;) {
            const auto p=order[index];parent[p]=roots[p]=p;
            if(p>0 && std::size_t(p+1)<n)relax_interior(p);
            else relax_boundary(p,{{p}});
        }
    } else if(n<=std::size_t(std::numeric_limits<std::int32_t>::max())) {
        if(tree_rank==2) {
            const auto s0=static_cast<std::uint32_t>(image.shape[0]);
            const auto s1=static_cast<std::uint32_t>(image.shape[1]);
            const FastDiv31 div1(image.shape[1]);
            for(std::size_t index=n;index-->0;) {
                const auto p=order[index];parent[p]=roots[p]=p;
                const auto p32=static_cast<std::uint32_t>(p);
                const auto r0=div1.div(p32);
                const auto r1=p32-r0*div1.divisor;
                if(r0>0 && r0+1u<s0 && r1>0 && r1+1u<s1) relax_interior(p);
                else relax_boundary(p,{{std::int64_t(r0),std::int64_t(r1),0}});
            }
        } else if(tree_rank==3) {
            const auto s0=static_cast<std::uint32_t>(image.shape[0]);
            const auto s1=static_cast<std::uint32_t>(image.shape[1]);
            const auto s2=static_cast<std::uint32_t>(image.shape[2]);
            const FastDiv31 div1(image.shape[1]),div2(image.shape[2]);
            for(std::size_t index=n;index-->0;) {
                const auto p=order[index];parent[p]=roots[p]=p;
                const auto p32=static_cast<std::uint32_t>(p);
                const auto t=div2.div(p32);
                const auto r2=p32-t*div2.divisor;
                const auto r0=div1.div(t);
                const auto r1=t-r0*div1.divisor;
                if(r0>0 && r0+1u<s0 && r1>0 && r1+1u<s1 && r2>0 && r2+1u<s2) relax_interior(p);
                else relax_boundary(p,{{std::int64_t(r0),std::int64_t(r1),std::int64_t(r2)}});
            }
        } else {
            const FastDiv31 div1(image.shape[1]),div2(image.shape[2]),div3(image.shape[3]);
            for(std::size_t index=n;index-->0;) {
                const auto p=order[index];parent[p]=roots[p]=p;
                const auto p32=static_cast<std::uint32_t>(p);
                const auto t2=div3.div(p32),r3=p32-t2*div3.divisor;
                const auto t1=div2.div(t2),r2=t2-t1*div2.divisor;
                const auto r0=div1.div(t1),r1=t1-r0*div1.divisor;
                if(r0>0 && r0+1u<image.shape[0] && r1>0 && r1+1u<div1.divisor &&
                   r2>0 && r2+1u<div2.divisor && r3>0 && r3+1u<div3.divisor)relax_interior(p);
                else relax_boundary(p,{{r0,r1,r2,r3}});
            }
        }
    } else {
        for(std::size_t index=n;index-->0;) {
            const auto p=order[index];parent[p]=roots[p]=p;
            const auto position=coordinates(std::size_t(p),image);
            bool interior=true;
            for(std::size_t k=0;k<tree_rank;++k)interior=interior && position[k]>0 && std::size_t(position[k]+1)<image.shape[k];
            if(interior) relax_interior(p);
            else relax_boundary(p,position);
        }
    }
    std::size_t canonical=0;
    for(std::size_t i=0;i<n;++i) {
        const auto p=order[i],q=parent[p];
        if(values[q]==values[parent[q]])parent[p]=parent[q];
        if(compact_limit && canonical<=compact_limit) {
            const auto representative=parent[p];
            // Reuse the now-dead union forest for the compact node IDs. A
            // noncanonical leaf carries the complement of its parent's ID.
            roots[p]=representative==p || values[p]!=values[representative]
                ? std::int64_t(canonical++) : ~roots[representative];
        }
    }
    return canonical;
}

struct OwnedAttributes {
    std::unique_ptr<double[]> attribute;
    std::unique_ptr<std::int64_t[]> low,high;
    void allocate(MaxTreeWorkspace& work,const MaxTreeImageND& image,bool extent) {
        const auto n=image.elements;
        attribute=std::make_unique_for_overwrite<double[]>(n);
        work.attribute={attribute.get(),n};
        if(extent) {
            const auto count=n*image.shape.size();
            low=std::make_unique_for_overwrite<std::int64_t[]>(count);
            high=std::make_unique_for_overwrite<std::int64_t[]>(count);
            work.minimum_coordinates={low.get(),count};
            work.maximum_coordinates={high.get(),count};
        }
    }
};

void prepare_attributes(const MaxTreeImageND& image,const MaxTreeWorkspace& work,bool extent,
                        std::size_t begin,std::size_t end) {
    std::fill_n(work.attribute.data+begin,end-begin,1.0);
    if(!extent || begin==end)return;
    const auto rank=image.shape.size(), count=end-begin;
    auto point=coordinates(begin,image);
    auto* low=work.minimum_coordinates.data+begin*rank;
    auto* high=work.maximum_coordinates.data+begin*rank;
    for(std::size_t i=0;i<count;++i) {
        for(std::size_t d=0;d<rank;++d)low[d]=high[d]=point[d];
        low+=rank;high+=rank;
        advance_point(point,image.shape);
    }
}

template<class T> void compact_filter(const T* values,const MaxTreeImageND& image,const std::int64_t* parent,
    const std::int64_t* nodes,std::size_t canonical,bool extent,double threshold,T* result,int workers) {
    auto vertices=std::make_unique_for_overwrite<std::size_t[]>(canonical);
    const auto node=[&](std::size_t p) {
        const auto id=nodes[p];
        if(id>=0)vertices[id]=p;
        return static_cast<std::size_t>(id>=0 ? id : ~id);
    };
    const auto emit=[&](auto attribute) {
        for(std::size_t i=0;i<canonical;++i) {
            const auto p=vertices[i];
            result[p]=attribute(i)<threshold ? (i ? result[parent[p]] : T{0}) : values[p];
        }
    };
    if(!extent) {
        // All partial counts fit exactly in double on the compact route.
        std::vector<std::size_t> areas(canonical);
        for(std::size_t p=0;p<image.elements;++p)++areas[node(p)];
        for(auto i=canonical;i-->1;)areas[nodes[parent[vertices[i]]]]+=areas[i];
        emit([&](auto i) {return double(areas[i]);});
    } else {
        struct Bounds {std::int32_t lo=INT32_MAX,hi=0;};
        const auto rank=image.shape.size();
        std::vector<Bounds> boxes(canonical*rank);
        std::array<std::int32_t,4> point{};
        for(std::size_t p=0;p<image.elements;++p) {
            auto* box=boxes.data()+node(p)*rank;
            for(std::size_t d=0;d<rank;++d) {
                box[d].lo=std::min(box[d].lo,point[d]);
                box[d].hi=std::max(box[d].hi,point[d]);
            }
            advance_point(point,image.shape);
        }
        for(auto i=canonical;i-->1;) {
            auto* into=boxes.data()+std::size_t(nodes[parent[vertices[i]]])*rank;
            const auto* from=boxes.data()+i*rank;
            for(std::size_t d=0;d<rank;++d) {
                into[d].lo=std::min(into[d].lo,from[d].lo);
                into[d].hi=std::max(into[d].hi,from[d].hi);
            }
        }
        emit([&](auto i) {
            const auto* box=boxes.data()+i*rank;
            std::int32_t longest=0;
            for(std::size_t d=0;d<rank;++d)longest=std::max(longest,box[d].hi-box[d].lo);
            return double(longest)+1.0;
        });
    }
    independent(image.elements,workers,[&](auto begin,auto end) {
        for(auto p=begin;p<end;++p)if(nodes[p]<0)result[p]=result[vertices[~nodes[p]]];
    });
}

template<class T> MaxTreeResult process(const MaxTreeImageND& image,const MaxTreeParameters& parameters,
    const MaxTreeWorkspace& w,MaxTreeBuffer output,MaxTreeProvided supplied,int workers,bool binding,bool binary) {
    const auto n=image.elements,rank=image.shape.size();const auto op=parameters.operation;
    const bool reuse=provided_tree(supplied),inverted=closing(op),extent=diameter(op),filter=filtered(op);
    const bool deferred_attributes=binding && !reuse && filter;
    const auto compact_limit=deferred_attributes && (extent || std::bit_width(n)<=53) ? n/4 : 0;
    const bool vectorized=has_avx2();const auto* input=static_cast<const T*>(image.data);
    auto owned_inverse=binding && inverted ? std::make_unique_for_overwrite<T[]>(n) : nullptr;
    auto* inverted_image=owned_inverse ? owned_inverse.get() : static_cast<T*>(w.inverted.data);
    auto* maxima=static_cast<std::uint64_t*>(output.data);
    const int team=independent(n,workers,[&](std::size_t begin,std::size_t end) {
        const auto count=end-begin;
        if(inverted)invert_range(input+begin,inverted_image+begin,count,image.type,vectorized,binary);
        if(!reuse)std::fill_n(w.parent.data+begin,count,std::int64_t(-1));
        if(op==MaxTreeOperation::local_maxima)std::fill_n(maxima+begin,count,std::uint64_t(1));
        if(filter && !deferred_attributes)prepare_attributes(image,w,extent,begin,end);
    });
    const auto* values=inverted?inverted_image:input;
    const auto canonical=reuse ? 0 : build_tree(values,image,parameters.connectivity,w,compact_limit);
    const auto* parent=reuse?supplied.parent.data:w.parent.data;
    const auto* order=reuse?supplied.traverser.data:w.traverser.data;
    if(op==MaxTreeOperation::tree)return {false,team};
    const auto root=order[0];
    if(op==MaxTreeOperation::local_maxima) {
        if(!reuse && canonical==1)return {false,team};
        std::uint64_t label=1;
        for(std::size_t i=n;i-->0;) {
            auto p=order[i];if(p==root)continue;auto q=parent[p];
            if(values[p]!=values[q]){maxima[q]=0;if(maxima[p]>0)maxima[p]=label++;}
        }
        for(std::size_t i=0;i<n;++i) {
            auto p=order[i];if(p!=root && values[p]==values[parent[p]])maxima[p]=maxima[parent[p]];
        }
        return {reuse,team};
    }
    auto* result=static_cast<T*>(output.data);
    if(compact_limit && canonical==1) {
        const double attribute=extent
            ? double(*std::max_element(image.shape.begin(),image.shape.end())) : double(n);
        const T value=attribute<parameters.threshold ? T(0) : values[root];
        independent(n,workers,[&](auto begin,auto end) {
            std::fill_n(result+begin,end-begin,value);
        });
    } else if(compact_limit && canonical<=compact_limit) {
        compact_filter(values,image,parent,w.roots.data,canonical,extent,parameters.threshold,result,workers);
    } else {
        auto work=w;
        OwnedAttributes owned;
        if(deferred_attributes) {
            owned.allocate(work,image,extent);
            independent(n,workers,[&](auto begin,auto end) {prepare_attributes(image,work,extent,begin,end);});
        }
        auto* attribute=work.attribute.data;
        if(!extent) {
            for(std::size_t i=n;i-->1;) {
                const auto p=order[i],q=parent[p];
                attribute[q]=attribute[q]+attribute[p];
            }
        } else {
            auto* min_c=work.minimum_coordinates.data;
            auto* max_c=work.maximum_coordinates.data;
            for(std::size_t i=n;i-->1;) {
                const auto p=order[i],q=parent[p];
                std::int64_t longest=0;
                for(std::size_t d=0;d<rank;++d) {
                    const auto qi=std::size_t(q)*rank+d,pi=std::size_t(p)*rank+d;
                    min_c[qi]=std::min(min_c[qi],min_c[pi]);
                    max_c[qi]=std::max(max_c[qi],max_c[pi]);
                    longest=std::max(longest,max_c[qi]-min_c[qi]);
                }
                attribute[q]=double(longest)+1.0;
            }
        }
        result[root]=attribute[root]<parameters.threshold?T(0):values[root];
        for(std::size_t i=1;i<n;++i) {
            const auto p=order[i],q=parent[p];
            result[p]=(values[p]==values[q] || attribute[p]<parameters.threshold)?result[q]:values[p];
        }
    }
    if(inverted)independent(n,workers,[&](std::size_t begin,std::size_t end) {
        invert_range(result+begin,result+begin,end-begin,image.type,vectorized,binary);
    });
    return {reuse,team};
}

#define MAX_TREE_TYPES(F) \
    F(u8,std::uint8_t) F(u16,std::uint16_t) F(u32,std::uint32_t) F(u64,std::uint64_t) \
    F(i8,std::int8_t) F(i16,std::int16_t) F(i32,std::int32_t) F(i64,std::int64_t) F(f32,float) F(f64,double)
}

static const char* tree_ineligibility(const MaxTreeImageND& image,const MaxTreeParameters& p,
    const MaxTreeWorkspace& w,MaxTreeBuffer output,MaxTreeProvided provided,bool binding) noexcept {
    GuardEnvironment environment;
    if(!environment.valid || !fp_profile())return "max-tree requires nearest gradual floating point";
    const auto rank=image.shape.size();
    if(rank<1 || rank>4)return "max-tree prepared rank must be in 1..4";
    std::array<Span,14> spans{};std::size_t used=0;
    if(!add_span(image.shape.data(),rank,rank,sizeof(std::size_t),spans,used))return "max-tree shape span is invalid";
    std::size_t n=1,coordinates_count=0;
    for(auto length:image.shape) {
        if(!length || length>std::size_t(INT32_MAX))return "max-tree shape must have positive int32 dimensions";
        if(!multiply(n,length,n))return "max-tree shape product overflows";
    }
    if(n!=image.elements || n>std::size_t(std::numeric_limits<std::int64_t>::max()))return "max-tree input element count is invalid";
    if(diameter(p.operation) && (!multiply(n,rank,coordinates_count) ||
       coordinates_count>std::size_t(std::numeric_limits<std::ptrdiff_t>::max())/8))
        return "max-tree coordinate workspace size overflows";
    const bool reuse=provided_tree(provided);
    if(!reuse) {
        if(p.connectivity<1 || std::size_t(p.connectivity)>rank)return "max-tree connectivity must be in 1..rank";
        std::size_t largest_offset=0,stride=n;
        int remaining=p.connectivity;
        for(auto length:image.shape) {
            stride/=length;
            if(length==1)continue;
            if(stride>std::size_t(INT32_MAX)-largest_offset)return "max-tree raveled neighborhood overflows source int32";
            largest_offset+=stride;
            if(!--remaining)break;
        }
    }
    if(int(p.operation)<0 || int(p.operation)>int(MaxTreeOperation::diameter_closing))return "max-tree operation is invalid";
    std::size_t width=0;
    switch(image.type) {
#define WIDTH(name,type) case MaxTreeType::name:width=sizeof(type);break;
        MAX_TREE_TYPES(WIDTH)
#undef WIDTH
        default:return "max-tree dtype is unsupported";
    }
    if(!add_span(image.data,image.elements,n,width,spans,used))return "max-tree input span is invalid";
    if(reuse) {
        if(p.operation==MaxTreeOperation::tree)return "max-tree builder does not accept a provided tree";
        if(!add_span(provided.parent.data,provided.parent.elements,n,8,spans,used) ||
           !add_span(provided.traverser.data,provided.traverser.elements,n,8,spans,used))return "provided max-tree spans are invalid or overlap";
    } else {
        if(!add_span(w.parent.data,w.parent.elements,n,8,spans,used) ||
           !add_span(w.traverser.data,w.traverser.elements,n,8,spans,used) ||
           (!binding && !add_span(w.roots.data,w.roots.elements,n,8,spans,used)))
            return "max-tree index workspace spans are invalid or overlap";
        // Binding-owned sorts borrow the union forest before any nodes are
        // inserted. The SDK still validates its caller-owned scratch spans.
        if(!binding && (width!=1 || w.sort_scratch.data || w.sort_scratch.elements) &&
           !add_span(w.sort_scratch.data,w.sort_scratch.elements,n,8,spans,used))
            return "max-tree index workspace spans are invalid or overlap";
    }
    if(p.operation==MaxTreeOperation::tree) {
        if(output.data || output.elements)return "max-tree builder output must be empty";
    } else if(!add_span(output.data,output.elements,n,p.operation==MaxTreeOperation::local_maxima?8:width,spans,used))return "max-tree output span is invalid or overlaps";
    if(!binding && closing(p.operation) && !add_span(w.inverted.data,w.inverted.elements,n,width,spans,used))return "max-tree inverted workspace is invalid or overlaps";
    if(!binding && filtered(p.operation) &&
       !add_span(w.attribute.data,w.attribute.elements,n,8,spans,used))return "max-tree attribute workspace is invalid or overlaps";
    if(!binding && diameter(p.operation))
        for(auto buffer:{w.minimum_coordinates,w.maximum_coordinates})
            if(!add_span(buffer.data,buffer.elements,coordinates_count,8,spans,used))return "max-tree coordinate workspace is invalid or overlaps";
    switch(image.type) {
#define GUARD(name,type) case MaxTreeType::name:return typed_guard<type>(image,p,provided);
        MAX_TREE_TYPES(GUARD)
#undef GUARD
        default:return "max-tree dtype is unsupported";
    }
}
static MaxTreeImageND image_view(const MaxTreeImage& image) noexcept {
    // Reject out-of-range legacy ranks without constructing an invalid span.
    const auto rank=image.rank<=image.shape.size() ? image.rank : 0;
    return {image.data,image.type,image.elements,{image.shape.data(),rank}};
}
const char* max_tree_ineligibility(const MaxTreeImage& image,const MaxTreeParameters& p,
    const MaxTreeWorkspace& w,MaxTreeBuffer output,MaxTreeProvided provided) noexcept {
    return max_tree_ineligibility(image_view(image),p,w,output,provided);
}
const char* max_tree_ineligibility(const MaxTreeImageND& image,const MaxTreeParameters& p,
    const MaxTreeWorkspace& w,MaxTreeBuffer output,MaxTreeProvided provided) noexcept {
    return tree_ineligibility(image,p,w,output,provided,false);
}

static MaxTreeResult run_tree(const MaxTreeImageND& image,const MaxTreeParameters& p,
    const MaxTreeWorkspace& w,MaxTreeBuffer output,MaxTreeProvided provided,bool binding,bool binary) {
    const int workers=get_num_threads();
    switch(image.type) {
#define RUN(name,type) case MaxTreeType::name:return process<type>(image,p,w,output,provided,workers,binding,binary);
        MAX_TREE_TYPES(RUN)
#undef RUN
        default:throw std::invalid_argument("max-tree dtype is unsupported");
    }
}

MaxTreeResult max_tree_into(const MaxTreeImage& image,const MaxTreeParameters& p,
    const MaxTreeWorkspace& w,MaxTreeBuffer output,MaxTreeProvided provided) {
    return max_tree_into(image_view(image),p,w,output,provided);
}
MaxTreeResult max_tree_into(const MaxTreeImageND& image,const MaxTreeParameters& p,
    const MaxTreeWorkspace& w,MaxTreeBuffer output,MaxTreeProvided provided) {
    if(const auto* reason=max_tree_ineligibility(image,p,w,output,provided))throw std::invalid_argument(reason);
    return run_tree(image,p,w,output,provided,false,false);
}

namespace detail {
MaxTreeResult max_tree_binding_into(const MaxTreeImageND& image,const MaxTreeParameters& p,
    MaxTreeSpan<std::int64_t> parent,MaxTreeSpan<std::int64_t> traverser,
    MaxTreeBuffer output,MaxTreeProvided provided,bool binary,const char*& unsupported) {
    MaxTreeWorkspace w{};
    w.parent=parent;w.traverser=traverser;
    unsupported=tree_ineligibility(image,p,w,output,provided,true);
    if(unsupported)return {};
    const bool reuse=provided_tree(provided);
    auto roots=reuse ? nullptr : std::make_unique_for_overwrite<std::int64_t[]>(image.elements);
    if(roots)w.roots={roots.get(),image.elements};
    OwnedAttributes attributes;
    if(reuse && filtered(p.operation))attributes.allocate(w,image,diameter(p.operation));
    return run_tree(image,p,w,output,provided,true,binary);
}
} // namespace detail
#undef MAX_TREE_TYPES
#ifdef SLIMCV_MAX_TREE_ROOT_WORK_TESTS
// Private native test builds only. Ordinary kernels instantiate CountSteps=false;
// a production build has neither this symbol nor a root-work counter.
std::int64_t max_tree_test_representative(std::int64_t* roots,std::int64_t cursor,
                                         std::size_t& steps) noexcept {
    return representative<true>(roots,cursor,&steps);
}
#endif
} // namespace slimcv
