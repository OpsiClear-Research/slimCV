#include "slimcv/join_segmentations.hpp"
#include "execution.hpp"
#include <algorithm>
#include <cstring>
#include <cstdlib>
#include <functional>
#include <optional>
#include <unordered_map>
#include <stdexcept>
#if defined(__SSE2__) && !defined(SLIMCV_JOIN_SCALAR)
#include <emmintrin.h>
#endif

namespace slimcv { namespace {
std::uint64_t mask(JoinType t) { return t.bytes==8 ? ~std::uint64_t(0) : (std::uint64_t(1)<<(8*t.bytes))-1; }
void check(JoinType t) {
    if((t.bytes!=1 && t.bytes!=2 && t.bytes!=4 && t.bytes!=8) || (t.floating && t.bytes!=8))
        throw std::invalid_argument("join stage dtype unsupported");
}
std::uint64_t read(const void* p, std::size_t i, JoinType t) {
    std::uint64_t x=0;std::memcpy(&x,static_cast<const char*>(p)+i*t.bytes,t.bytes);
    if(t.is_signed && t.bytes<8 && (x & (std::uint64_t(1)<<(t.bytes*8-1)))) x|=~mask(t);
    return x;
}
void write(void* p,std::size_t i,JoinType t,std::uint64_t x) {
    std::memcpy(static_cast<char*>(p)+i*t.bytes,&x,t.bytes);
}
double number(std::uint64_t x,JoinType t) { return t.is_signed ? double(std::int64_t(x)) : double(x); }
std::uint64_t extend(std::uint64_t x,JoinType t) {
    x&=mask(t);if(t.is_signed && t.bytes<8 && (x&(std::uint64_t(1)<<(t.bytes*8-1))))x|=~mask(t);return x;
}
} // namespace
void join_encode(const void* left,JoinType lt,const void* right,JoinType rt,std::size_t n,
                 std::uint64_t factor,JoinType mt,JoinType et,void* output) {
    check(lt);check(rt);check(mt);check(et);
    if(lt.floating || rt.floating || (mt.floating && !et.floating))throw std::invalid_argument("join stage dtype unsupported");
    const auto workers=detail::active_workers(n);
#if defined(__SSE2__) && !defined(SLIMCV_JOIN_SCALAR)
    bool vectorized=lt.bytes==2 && rt.bytes==2 && mt.bytes==2 && et.bytes==2 && !mt.floating && !et.floating;
    if(vectorized){
#ifdef _MSC_VER
        char* value=nullptr;
        std::size_t length=0;
        vectorized=_dupenv_s(&value,&length,"SLIMCV_DISABLE_SIMD")!=0 || !value;
        std::free(value);
#else
        vectorized=std::getenv("SLIMCV_DISABLE_SIMD")==nullptr;
#endif
    }
#endif
    detail::partition(n,workers,[&](std::size_t first,std::size_t last,std::size_t){
        auto i=first;
#if defined(__SSE2__) && !defined(SLIMCV_JOIN_SCALAR)
        // Eight independent 16-bit multiply/add lanes; the two wraps match
        // scalar modulo arithmetic even when intermediate values are negative.
        if(vectorized) {
            const auto multiplier=_mm_set1_epi16(static_cast<short>(factor));
            for(;last-i>=8;i+=8) {
                const auto a=_mm_loadu_si128(reinterpret_cast<const __m128i*>(static_cast<const char*>(left)+i*2));
                const auto b=_mm_loadu_si128(reinterpret_cast<const __m128i*>(static_cast<const char*>(right)+i*2));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(static_cast<char*>(output)+i*2),_mm_add_epi16(_mm_mullo_epi16(a,multiplier),b));
            }
        }
#endif
        for(;i<last;++i) {
            const auto a=read(left,i,lt),b=read(right,i,rt);
            if(mt.floating) {
                const double product=double(factor)*number(a,lt);
                static_cast<double*>(output)[i]=product+number(b,rt);
            } else {
                const auto product=extend(factor*a,mt);
                if(et.floating)static_cast<double*>(output)[i]=number(product,mt)+number(b,rt);
                else write(output,i,et,product+b);
            }
        }
    });
}
void join_divmod(const void* labels,JoinType lt,std::size_t n,std::uint64_t factor,
                 JoinType dt,void* quotient,void* remainder) {
    check(lt);check(dt);
    if(!factor || lt.floating || dt.floating)throw std::invalid_argument("join integer divmod requires positive factor");
    const auto workers=detail::active_workers(n);
    detail::partition(n,workers,[&](std::size_t first,std::size_t last,std::size_t){
        for(auto i=first;i<last;++i) {
            const auto raw=read(labels,i,lt);
            // join's relabel gate rejects negative encoded integers first.
            write(quotient,i,dt,raw/factor);write(remainder,i,dt,raw%factor);
        }
    });
}
namespace {
JoinType source_type(PixelType type) {
    switch(type) {
        case PixelType::int8:return {1,true};case PixelType::uint8:return {1,false};
        case PixelType::int16:return {2,true};case PixelType::uint16:return {2,false};
        case PixelType::int32:return {4,true};case PixelType::uint32:return {4,false};
        case PixelType::int64:return {8,true};case PixelType::uint64:return {8,false};
        default:throw std::invalid_argument("join source must have an integer dtype");
    }
}
std::size_t count(const ComponentsView& view) {
    if(view.shape.size()!=view.strides.size() || view.swap || view.half)throw std::invalid_argument("join source requires native integer view");
    std::size_t n=1;for(auto extent:view.shape) {
        if(!extent)throw std::invalid_argument("zero-size array to reduction operation minimum which has no identity");
        if(extent>std::size_t(PTRDIFF_MAX)/8/n)throw std::overflow_error("join dimensions overflow");
        n*=extent;
    }
    if(!view.data)throw std::invalid_argument("join source data is null");
    return n;
}
// Visit both logical C-order rows without making widened copies of either
// image. The final signed byte strides can be negative or zero.
template<class Visit>
void visit_labels(const ComponentsView& left,JoinType lt,const ComponentsView& right,
                  JoinType rt,std::size_t n,Visit visit) {
    const auto rank=left.shape.size();
    const auto width=rank?left.shape.back():1;
    const auto sx=rank?left.strides.back():0,sy=rank?right.strides.back():0;
    for(std::size_t base=0;base<n;base+=width) {
        auto row=base/width;std::ptrdiff_t ox=0,oy=0;
        for(auto d=rank?rank-1:0;d-->0;) {
            const auto pos=static_cast<std::ptrdiff_t>(row%left.shape[d]);row/=left.shape[d];
            ox+=pos*left.strides[d];oy+=pos*right.strides[d];
        }
        const auto* x=static_cast<const char*>(left.data)+ox;
        const auto* y=static_cast<const char*>(right.data)+oy;
        for(std::size_t i=0;i<width;++i)
            visit(base+i,read(x+std::ptrdiff_t(i)*sx,0,lt),read(y+std::ptrdiff_t(i)*sy,0,rt));
    }
}
JoinArray array(JoinType type,std::vector<std::size_t> shape,std::size_t n) {return {type,std::move(shape),std::vector<std::uint8_t>(n*type.bytes)};}

struct Ranks {
    std::vector<std::uint64_t> keys;
    std::vector<std::uint32_t> dense;
    std::unordered_map<std::uint64_t,std::size_t> sparse;
    std::size_t first=0;
    bool identity=false;

    Ranks(JoinType type,std::size_t n) {
        if(type.bytes==1 || (type.bytes==2 && n>=4096))
            dense.resize(std::size_t{1}<<(8*type.bytes));
    }
    void insert(std::uint64_t key,JoinType type) {
        if(type.is_signed && std::int64_t(key)<0)
            throw std::invalid_argument("Cannot relabel array that contains negative values.");
        if(!dense.empty()) {
            auto& slot=dense[static_cast<std::size_t>(key)];
            if(slot)return;
            slot=1;
        } else if(!sparse.try_emplace(key,0).second)return;
        keys.push_back(key);
    }
    JoinType finish(JoinType type) {
        if(!std::is_sorted(keys.begin(),keys.end()))std::sort(keys.begin(),keys.end());
        first=std::size_t(keys.front()!=0);
        identity=keys.front()==first && keys.back()==first+keys.size()-1;
        if(!identity)for(std::size_t i=0;i<keys.size();++i) {
            if(dense.empty())sparse.at(keys[i])=first+i;
            else dense[static_cast<std::size_t>(keys[i])]=static_cast<std::uint32_t>(first+i+1);
        }
        // With offset 1, nonnegative labels cannot gain width. At exactly
        // the signed maximum relabel_sequential selects the unsigned dtype.
        if(type.is_signed && first+keys.size()-1==(mask(type)>>1))type.is_signed=false;
        return type;
    }
    std::uint64_t id(std::uint64_t key) const {
        if(identity) {
            if(key>=first && key<=keys.back())return key;
            throw std::invalid_argument("join input changed during preparation");
        }
        if(dense.empty())return sparse.at(key);
        const auto slot=dense[static_cast<std::size_t>(key)&(dense.size()-1)];
        if(!slot)throw std::invalid_argument("join input changed during preparation");
        return slot-1;
    }
    std::uint64_t original(std::uint64_t index,std::uint64_t index_mask) const {
        // map_array casts the contiguous backward keys to the division dtype.
        // If that narrows them, the last matching key wins.
        const std::uint64_t last=first+keys.size()-1;
        index&=index_mask;
        if(index>last)return 0;
        index+=(last-index)&~index_mask;
        return index<first?0:keys[static_cast<std::size_t>(index-first)];
    }
};

void check_plan(const JoinParameters& p) {
    check(p.product_type);check(p.sum_type);check(p.division_type);
    if(p.product_type.floating || p.sum_type.floating || p.division_type.floating)
        throw std::invalid_argument("join SDK floating promotion is outside integer coverage");
}

template<class Prepare,class Allocate>
std::optional<JoinType> join_ranked(const ComponentsView& left,JoinType lt,
    const ComponentsView& right,JoinType rt,std::size_t n,const Prepare& prepare,const Allocate& allocate) {
    Ranks a(lt,n),b(rt,n);
    visit_labels(left,lt,right,rt,n,[&](auto,auto x,auto y){a.insert(x,lt);b.insert(y,rt);});
    const auto first_type=a.finish(lt),second_type=b.finish(rt);
    JoinParameters p{};std::uint64_t factor;
    if(!prepare(first_type,second_type,b.keys.back(),factor,p))return std::nullopt;
    Ranks encoded(p.sum_type,n);
    auto* joined=allocate(0,p.sum_type,n);
    visit_labels(left,lt,right,rt,n,[&](auto i,auto x,auto y) {
        const auto product=extend(factor*a.id(x),p.product_type);
        const auto key=extend(product+b.id(y),p.sum_type);
        encoded.insert(key,p.sum_type);
        write(joined,i,p.sum_type,key);
    });
    const auto joined_type=encoded.finish(p.sum_type);
    // The encoded image is already in the final allocation. Its rank has
    // the same element width, even at the signed-to-unsigned cutoff.
    if(!encoded.identity)detail::partition(n,detail::active_workers(n),[&](auto begin,auto end,auto) {
        for(auto i=begin;i<end;++i)write(joined,i,joined_type,encoded.id(read(joined,i,p.sum_type)));
    });
    if(p.return_mapping) {
        if(p.division_type.bytes<p.sum_type.bytes || (p.sum_type.bytes==p.division_type.bytes &&
           !p.sum_type.is_signed && p.division_type.is_signed))
            throw std::invalid_argument("join division promotion cannot narrow encoded dtype");
        const auto size=encoded.keys.size();
        const auto bits=mask(p.division_type);
        auto* keys=allocate(1,joined_type,size);
        for(std::size_t i=0;i<size;++i)write(keys,i,joined_type,encoded.first+i);
        auto* first=allocate(2,lt,size);
        for(std::size_t i=0;i<size;++i)write(first,i,lt,a.original(encoded.keys[i]/factor,bits));
        auto* second=allocate(3,rt,size);
        for(std::size_t i=0;i<size;++i)write(second,i,rt,b.original(encoded.keys[i]%factor,bits));
    }
    return joined_type;
}
} // namespace

namespace detail {
// Let the Python adapter choose NumPy's version-dependent scalar promotion
// after ranking, and write into its owning ndarray allocations directly.
std::optional<JoinType> join_segmentations_into(const ComponentsView& left,const ComponentsView& right,
    const std::function<bool(JoinType,JoinType,std::uint64_t,std::uint64_t&,JoinParameters&)>& prepare,
    const std::function<void*(unsigned,JoinType,std::size_t)>& allocate) {
    if(left.shape!=right.shape)throw std::invalid_argument("Cannot join segmentations of different shape.");
    const auto lt=source_type(left.type),rt=source_type(right.type);
    const auto n=count(left);count(right);
    return join_ranked(left,lt,right,rt,n,prepare,allocate);
}
}

JoinResult join_segmentations(const ComponentsView& left,const ComponentsView& right,const JoinParameters& p) {
    if(left.shape!=right.shape)throw std::invalid_argument("Cannot join segmentations of different shape.");
    auto lt=source_type(left.type),rt=source_type(right.type);const auto n=count(left);count(right);
    check_plan(p);
    JoinResult out{};
    const auto prepare=[&](JoinType,JoinType,std::uint64_t maximum,std::uint64_t& factor,JoinParameters& plan) {
        auto factor_type=rt;if(rt.bytes==1 && rt.is_signed)factor_type={2,true};
        factor=extend(maximum+1,factor_type);
        if(!factor || (factor_type.is_signed && std::int64_t(factor)<=0))
            throw std::invalid_argument("join SDK nonpositive/overflowed original factor unsupported");
        plan=p;
        return true;
    };
    JoinArray* fields[]{&out.joined,&out.keys,&out.first_values,&out.second_values};
    const auto allocate=[&](unsigned field,JoinType type,std::size_t size)->void* {
        auto& result=*fields[field];
        result=array(type,field==0?left.shape:std::vector<std::size_t>{size},size);
        return result.data.data();
    };
    out.joined.type=*join_ranked(left,lt,right,rt,n,prepare,allocate);
    out.has_mapping=p.return_mapping;
    return out;
}
}
