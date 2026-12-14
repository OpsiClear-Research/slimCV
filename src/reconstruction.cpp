#include "slimcv/reconstruction.hpp"
#include "checked_math.hpp"
#include "slimcv/runtime.hpp"
#include "execution.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <xmmintrin.h>
#endif

namespace slimcv {
#ifdef SLIMCV_AVX2
namespace detail {
bool reconstruction_order_u8(const std::uint8_t*,const std::uint8_t*,std::size_t,bool);
bool reconstruction_order_u16(const std::uint16_t*,const std::uint16_t*,std::size_t,bool);
void reconstruction_copy_u8_f64(const std::uint8_t*,double*,std::size_t);
void reconstruction_copy_u16_f64(const std::uint16_t*,double*,std::size_t);
}
#endif
namespace {
constexpr auto absent=std::numeric_limits<std::size_t>::max();
std::size_t mul(std::size_t a,std::size_t b) {
    std::size_t out;
    if (!slimcv::detail::try_multiply(a, b, std::size_t(std::numeric_limits<std::ptrdiff_t>::max()), out)) throw std::overflow_error("reconstruction dimensions overflow");
    return out;
}
std::size_t add(std::size_t a,std::size_t b) {
    const auto limit=std::size_t(std::numeric_limits<std::ptrdiff_t>::max());
    std::size_t out;
    if (!slimcv::detail::try_add(a, b, limit, out))
        throw std::overflow_error("reconstruction dimensions overflow");
    return out;
}
std::size_t width(ReconstructionType t) {
    switch(t) {
    case ReconstructionType::boolean:case ReconstructionType::uint8:case ReconstructionType::int8:return 1;
    case ReconstructionType::uint16:case ReconstructionType::int16:case ReconstructionType::float16:return 2;
    case ReconstructionType::uint32:case ReconstructionType::int32:case ReconstructionType::float32:return 4;
    case ReconstructionType::uint64:case ReconstructionType::int64:case ReconstructionType::float64:return 8;
    }
    throw std::invalid_argument("invalid reconstruction dtype");
}
struct Range {std::uintptr_t begin=0,end=0;};
Range range(const void* p,std::size_t bytes) {
    if(!bytes)return {};
    auto a=reinterpret_cast<std::uintptr_t>(p);
    if(!p || a>std::numeric_limits<std::uintptr_t>::max()-bytes)throw std::invalid_argument("invalid reconstruction span");
    return {a,a+bytes};
}
bool overlap(Range a,Range b){return a.begin<a.end && b.begin<b.end && a.begin<b.end && b.begin<a.end;}
template<class T> Range span(ReconstructionSpan<T> a,std::size_t used) {
    if(a.size<used)throw std::invalid_argument("reconstruction workspace too small");
    if(used && reinterpret_cast<std::uintptr_t>(a.data)%alignof(T))throw std::invalid_argument("unaligned reconstruction workspace");
    return range(a.data,mul(used,sizeof(T)));
}
std::size_t elements(const ReconstructionView& v) {
    if(v.shape.size!=v.strides.size)throw std::invalid_argument("reconstruction shape/strides rank mismatch");
    span(v.shape,v.shape.size);span(v.strides,v.strides.size);
    std::size_t n=1;
    for(std::size_t d=0;d<v.shape.size;++d) {
        if(!v.shape.data[d])throw std::invalid_argument("reconstruction requires nonempty input");
        n=mul(n,v.shape.data[d]);
    }
    return n;
}
Range extent(const ReconstructionView& v) {
    elements(v);const auto item=width(v.type);std::size_t lo=0,hi=0;
    for(std::size_t d=0;d<v.shape.size;++d) {
        auto stride=v.strides.data[d];auto count=v.shape.data[d]-1;
        if(!count)continue;
        if(stride==std::numeric_limits<std::ptrdiff_t>::min())throw std::overflow_error("reconstruction strides overflow");
        auto step=mul(count,std::size_t(stride<0 ? -stride : stride));
        if(stride<0)lo=add(lo,step);else hi=add(hi,step);
    }
    auto p=reinterpret_cast<std::uintptr_t>(v.data);auto backing=range(v.allocation,v.allocation_bytes);
    if(!v.data || p<lo || p>std::numeric_limits<std::uintptr_t>::max()-hi-item)throw std::invalid_argument("invalid reconstruction byte extent");
    Range r{p-lo,p+hi+item};
    if(r.begin<backing.begin || r.end>backing.end)throw std::invalid_argument("reconstruction view outside allocation");
    return r;
}
const unsigned char* address(const ReconstructionView& v,std::size_t index) {
    std::ptrdiff_t offset=0;
    for(std::size_t d=v.shape.size;d-->0;) {auto c=index%v.shape.data[d];index/=v.shape.data[d];offset+=std::ptrdiff_t(c)*v.strides.data[d];}
    return static_cast<const unsigned char*>(v.data)+offset;
}
std::uint64_t bits(const ReconstructionView& v,std::size_t i) {
    const auto* p=address(v,i);auto n=width(v.type);std::uint64_t u=0;
    if(n==1)u=*p;
    else if(n==2){std::uint16_t x;std::memcpy(&x,p,2);u=x;}
    else if(n==4){std::uint32_t x;std::memcpy(&x,p,4);u=x;}
    else std::memcpy(&u,p,8);
    if(v.swapped && n>1) {auto x=u;u=0;for(std::size_t k=0;k<n;++k){u=(u<<8)|(x&255);x>>=8;}}
    return u;
}
struct Number {bool integral=true,signed_value=false;unsigned integer_bits=0,float_bits=0;std::uint64_t u=0;std::int64_t s=0;double f=0;};
Number number(const ReconstructionView& v,std::size_t i) {
    auto u=bits(v,i);Number n;
    switch(v.type) {
    case ReconstructionType::boolean:n.u=u!=0;n.integer_bits=1;break;
    case ReconstructionType::uint8:n.u=u;n.integer_bits=8;break;
    case ReconstructionType::uint16:n.u=u;n.integer_bits=16;break;
    case ReconstructionType::uint32:n.u=u;n.integer_bits=32;break;
    case ReconstructionType::uint64:n.u=u;n.integer_bits=64;break;
    case ReconstructionType::int8:n.s=static_cast<std::int8_t>(u);n.signed_value=true;n.integer_bits=7;break;
    case ReconstructionType::int16:n.s=static_cast<std::int16_t>(u);n.signed_value=true;n.integer_bits=15;break;
    case ReconstructionType::int32:n.s=static_cast<std::int32_t>(u);n.signed_value=true;n.integer_bits=31;break;
    case ReconstructionType::int64:std::memcpy(&n.s,&u,8);n.signed_value=true;n.integer_bits=63;break;
    case ReconstructionType::float16: {
        n.integral=false;n.float_bits=16;auto e=(u>>10)&31,frac=u&1023;
        n.f=e==31 ? (frac ? std::numeric_limits<double>::quiet_NaN() : std::numeric_limits<double>::infinity()) : e ? std::ldexp(double(1024+frac),int(e)-25) : std::ldexp(double(frac),-24);
        if(u&32768)n.f=-n.f;
        break;
    }
    case ReconstructionType::float32:{std::uint32_t x=std::uint32_t(u);float f;std::memcpy(&f,&x,4);n.integral=false;n.float_bits=32;n.f=f;break;}
    case ReconstructionType::float64:n.integral=false;n.float_bits=64;std::memcpy(&n.f,&u,8);break;
    }
    return n;
}
template<class T> T cast(const Number& n){return n.integral ? (n.signed_value ? T(n.s) : T(n.u)) : T(n.f);}
bool greater(const Number& a,const Number& b) {
    if(a.integral && b.integral) {
        if(a.signed_value && b.signed_value)return a.s>b.s;
        if(!a.signed_value && !b.signed_value)return a.u>b.u;
        if(a.signed_value)return a.s>=0 && std::uint64_t(a.s)>b.u;
        return b.s<0 || a.u>std::uint64_t(b.s);
    }
    unsigned p=std::max(a.float_bits,b.float_bits),integer=std::max(a.integer_bits,b.integer_bits);
    if(p==16 && integer>11)p=32;
    if(p<=32 && integer>24)p=64;
    return p<=32 ? cast<float>(a)>cast<float>(b) : cast<double>(a)>cast<double>(b);
}
bool contiguous(const ReconstructionView& v) {
    if(v.swapped)return false;
    auto step=width(v.type);
    for(std::size_t d=v.shape.size;d-->0;){if(v.shape.data[d]>1 && v.strides.data[d]!=std::ptrdiff_t(step))return false;step=mul(step,v.shape.data[d]);}
    return true;
}
template<class T> T contiguous_value(const ReconstructionView& view,std::size_t i) {
    T value;
    std::memcpy(&value,static_cast<const unsigned char*>(view.data)+i*sizeof(T),sizeof(T));
    return value;
}
template<class T> bool ordered_floats(const ReconstructionView& seed,const ReconstructionView& mask,
                                      std::size_t size,bool erosion) {
    for(std::size_t i=0;i<size;++i) {
        const T a=contiguous_value<T>(seed,i),b=contiguous_value<T>(mask,i);
        // The source rejects a strict violation. Either operand may be NaN.
        if(erosion ? b>a : a>b)return false;
    }
    return true;
}
template<class UInt> bool has_negative_zero(const ReconstructionView& view,std::size_t size) {
    constexpr UInt negative_zero=UInt{1}<<(std::numeric_limits<UInt>::digits-1);
    for(std::size_t i=0;i<size;++i)
        if(contiguous_value<UInt>(view,i)==negative_zero)return true;
    return false;
}
[[noreturn]] void reject_order(bool erosion) {
    throw std::invalid_argument(erosion
        ? "Intensity of seed image must be greater than that of the mask image for reconstruction by erosion."
        : "Intensity of seed image must be less than that of the mask image for reconstruction by dilation.");
}
bool byte_type(ReconstructionType t){return t==ReconstructionType::uint8 || t==ReconstructionType::boolean;}
struct Environment {
    fenv_t saved{};
    Environment(){if(std::fegetenv(&saved))throw std::domain_error("reconstruction FP environment unavailable");}
    ~Environment(){std::fesetenv(&saved);}
    void check() {
        if(std::fegetround()!=FE_TONEAREST)throw std::domain_error("reconstruction requires nearest rounding");
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
        if(_mm_getcsr()&((1u<<15)|(1u<<6)))throw std::domain_error("reconstruction requires gradual underflow");
#endif
        if(std::feholdexcept(&saved))throw std::domain_error("reconstruction FP environment unavailable");
    }
};
template<class T> T canonical(T v,ReconstructionZero z) {
    if(v!=T(0) || !z.supplied)return v;
    using U=typename std::conditional<sizeof(T)==4,std::uint32_t,std::uint64_t>::type;
    U u=z.negative ? U(1)<<(sizeof(T)*8-1) : U(0);T out;std::memcpy(&out,&u,sizeof(T));return out;
}
template<class T> std::uint64_t key(T v,bool erosion) {
    using U=typename std::conditional<sizeof(T)==4,std::uint32_t,std::uint64_t>::type;
    U u;std::memcpy(&u,&v,sizeof(T));const U sign=U(1)<<(sizeof(T)*8-1);u=(u&sign) ? ~u : u^sign;
    if(erosion)u=~u;
    return u;
}
template<class T,class Mapping> struct Queue {
    // A bucket head has no predecessor, but is still active.
    static constexpr std::size_t bucket_head=absent-1;
    T* out;Mapping map;std::size_t* nodes;std::size_t* prev;std::size_t* heads;
    std::size_t count,head_count;std::uint64_t last=0;ReconstructionQueue kind;bool erosion;
    T value(std::size_t n)const{return out[map.padded(n)];}
    std::uint64_t priority(std::size_t n)const{return key(value(n),erosion);}
    std::size_t bucket(std::size_t n)const {
        if(kind==ReconstructionQueue::bucket8 || kind==ReconstructionQueue::bucket16) {
            auto u=std::size_t(value(n));return erosion ? head_count-1-u : u;
        }
        return static_cast<std::size_t>(std::bit_width(last^priority(n)));
    }
    bool better(std::size_t a,std::size_t b)const {auto x=priority(a),y=priority(b);return x>y || (x==y && a<b);}
    void exchange(std::size_t a,std::size_t b){std::swap(nodes[a],nodes[b]);prev[nodes[a]]=a;prev[nodes[b]]=b;}
    void down(std::size_t i){for(;;){auto c=2*i+1;if(c>=count)return;if(c+1<count && better(nodes[c+1],nodes[c]))++c;if(!better(nodes[c],nodes[i]))return;exchange(i,c);i=c;}}
    void link(std::size_t n) {
        const auto b=bucket(n);
        nodes[n]=heads[b];
        prev[n]=bucket_head;
        if(heads[b]!=absent)prev[heads[b]]=n;
        heads[b]=n;
    }
    void unlink(std::size_t n,std::size_t b) {
        const auto previous=prev[n],next=nodes[n];
        if(previous==bucket_head)heads[b]=next;
        else nodes[previous]=next;
        if(next!=absent)prev[next]=previous;
        nodes[n]=prev[n]=absent;
    }
    void insert(std::size_t n){link(n);++count;}
    void initialize_sparse(std::size_t size,std::uint64_t highest_priority) {
        count=0;
        last=highest_priority;
        std::fill_n(heads,head_count,absent);
        std::fill_n(prev,size,absent);
    }
    void initialize(std::size_t size) {
        count=size;
        if(kind==ReconstructionQueue::indexed_heap){for(std::size_t i=0;i<count;++i){nodes[i]=i;prev[i]=i;}for(auto i=count/2;i-->0;)down(i);return;}
        std::fill(heads,heads+head_count,absent);
        for(std::size_t i=0;i<count;++i)last=std::max(last,(kind==ReconstructionQueue::bucket8 || kind==ReconstructionQueue::bucket16) ? std::uint64_t(bucket(i)) : priority(i));
        for(std::size_t i=0;i<count;++i)link(i);
    }
    std::size_t pop() {
        if(kind==ReconstructionQueue::indexed_heap){auto n=nodes[0];--count;prev[n]=absent;if(count){nodes[0]=nodes[count];prev[nodes[0]]=0;down(0);}return n;}
        std::size_t b=0;
        if(kind==ReconstructionQueue::bucket8 || kind==ReconstructionQueue::bucket16){b=std::size_t(last);while(heads[b]==absent)--b;last=b;}
        else if(heads[0]==absent) {
            b=1;while(heads[b]==absent)++b;
            std::uint64_t next_last=0;for(auto n=heads[b];n!=absent;n=nodes[n])next_last=std::max(next_last,priority(n));
            auto n=heads[b];heads[b]=absent;last=next_last;
            while(n!=absent){auto following=nodes[n];link(n);n=following;}b=0;
        }
        const auto n=heads[b];
        unlink(n,b);
        --count;
        return n;
    }
    void raise(std::size_t n,std::size_t padded,T v) {
        if(kind==ReconstructionQueue::indexed_heap){auto i=prev[n];out[padded]=v;while(i && better(nodes[i],nodes[(i-1)/2])){auto p=(i-1)/2;exchange(i,p);i=p;}return;}
        if(prev[n]==absent)++count;
        else unlink(n,bucket(n)); // The old value identifies the bucket to unlink from.
        out[padded]=v;
        link(n);
    }
};
}

bool reconstruction_ordered(const ReconstructionView& seed,const ReconstructionView& mask,ReconstructionMethod method) {
    Environment environment;environment.check();auto n=elements(seed);elements(mask);extent(seed);extent(mask);
    if(seed.shape.size!=mask.shape.size)throw std::invalid_argument("reconstruction seed/mask shape mismatch");
    for(std::size_t d=0;d<seed.shape.size;++d)if(seed.shape.data[d]!=mask.shape.data[d])throw std::invalid_argument("reconstruction seed/mask shape mismatch");
    if(method!=ReconstructionMethod::dilation && method!=ReconstructionMethod::erosion)throw std::invalid_argument("invalid reconstruction method");
    if(seed.type==mask.type && (seed.type==ReconstructionType::float32 || seed.type==ReconstructionType::float64)
       && contiguous(seed) && contiguous(mask)) {
        const bool erosion=method==ReconstructionMethod::erosion;
        return seed.type==ReconstructionType::float32 ? ordered_floats<float>(seed,mask,n,erosion)
                                                      : ordered_floats<double>(seed,mask,n,erosion);
    }
    for(std::size_t i=0;i<n;++i){auto a=number(seed,i),b=number(mask,i);if(method==ReconstructionMethod::dilation ? greater(a,b) : greater(b,a))return false;}
    return true;
}

bool reconstruction_negative_zero(const ReconstructionView& seed,const ReconstructionView& mask) {
    Environment environment;environment.check();
    for(const auto* v:{&seed,&mask}) {
        const auto n=elements(*v);extent(*v);
        if(v->type!=ReconstructionType::float16 && v->type!=ReconstructionType::float32 && v->type!=ReconstructionType::float64)continue;
        if(seed.type==mask.type && v->type!=ReconstructionType::float16 && contiguous(*v)) {
            if(v->type==ReconstructionType::float32 ? has_negative_zero<std::uint32_t>(*v,n)
                                                    : has_negative_zero<std::uint64_t>(*v,n))return true;
            continue;
        }
        for(std::size_t i=0;i<n;++i){auto x=number(*v,i).f;if(x==0 && std::signbit(x))return true;}
    }
    return false;
}

ReconstructionRequirements reconstruction_requirements(const ReconstructionView& seed,const ReconstructionView& mask,const ReconstructionFootprint& f,ReconstructionQueue requested) {
    auto n=elements(seed);elements(mask);elements(f.values);extent(seed);extent(mask);extent(f.values);
    if(seed.shape.size!=mask.shape.size || seed.shape.size!=f.values.shape.size || f.values.type!=ReconstructionType::boolean || f.offset.size!=seed.shape.size)throw std::invalid_argument("reconstruction rank/footprint mismatch");
    span(f.offset,f.offset.size);std::size_t padded=1,neighbors=1;
    for(std::size_t d=0;d<seed.shape.size;++d) {
        if(seed.shape.data[d]!=mask.shape.data[d])throw std::invalid_argument("reconstruction seed/mask shape mismatch");
        if(f.offset.data[d]>=f.values.shape.data[d])throw std::invalid_argument("reconstruction offset outside footprint");
        padded=mul(padded,add(seed.shape.data[d],f.values.shape.data[d]-1));neighbors=mul(neighbors,f.values.shape.data[d]);
    }
    ReconstructionRequirements r;r.samples=n;r.padded_samples=padded;r.neighbor_capacity=neighbors;
    r.output_type=(mask.type==ReconstructionType::float16 || mask.type==ReconstructionType::float32) ? ReconstructionType::float32 : ReconstructionType::float64;
    r.output_bytes=mul(padded,width(r.output_type));r.mask_bytes=mul(n,width(r.output_type));
    const bool b8=byte_type(seed.type) && byte_type(mask.type),b16=seed.type==ReconstructionType::uint16 && mask.type==ReconstructionType::uint16;
    if(requested==ReconstructionQueue::automatic)requested=b8 ? ReconstructionQueue::bucket8 : b16 && n>=4096 ? ReconstructionQueue::bucket16 : r.output_type==ReconstructionType::float32 ? ReconstructionQueue::radix32 : ReconstructionQueue::radix64;
    if((requested==ReconstructionQueue::bucket8 && !b8) || (requested==ReconstructionQueue::bucket16 && !b16) || (requested==ReconstructionQueue::radix32 && r.output_type!=ReconstructionType::float32) || (requested==ReconstructionQueue::radix64 && r.output_type!=ReconstructionType::float64))throw std::invalid_argument("incompatible reconstruction queue");
    switch(requested){case ReconstructionQueue::bucket8:r.bucket_heads=256;break;case ReconstructionQueue::bucket16:r.bucket_heads=65536;break;case ReconstructionQueue::radix32:r.bucket_heads=33;break;case ReconstructionQueue::radix64:r.bucket_heads=65;break;case ReconstructionQueue::indexed_heap:break;default:throw std::invalid_argument("invalid reconstruction queue");}
    r.queue=requested;return r;
}

namespace detail {
bool reconstruction_centered_grid(const ReconstructionFootprint& f) {
    const auto rank=f.values.shape.size;
    if(rank==0 || rank>3)return false;
    for(std::size_t d=0;d<rank;++d)
        if(f.values.shape.data[d]!=3 || f.offset.data[d]!=1)return false;
    return true;
}
}
namespace {
struct Grid {
    std::size_t columns, rows, depth, pitch, plane, first;
    std::size_t row_start(std::size_t z,std::size_t y) const {
        return first+z*plane+y*pitch;
    }
};

struct ArrayMap {
    const std::size_t* to;
    const std::size_t* from;
    std::size_t padded(std::size_t i) const {return to[i];}
    std::size_t logical(std::size_t p) const {return from[p];}
};

struct LineMap {
    std::size_t columns;
    std::size_t padded(std::size_t i) const {return i+1;}
    std::size_t logical(std::size_t p) const {return p && p<=columns ? p-1 : absent;}
};

template<bool Volume> struct GridMap {
    Grid grid;
    std::size_t padded(std::size_t i) const {
        const auto row=i/grid.columns;
        const auto z=Volume ? row/grid.rows : 0;
        return i+2*row+(2*z+1)*grid.pitch+grid.plane+1;
    }
    std::size_t logical(std::size_t p) const {
        const auto row=p/grid.pitch, x=p-row*grid.pitch;
        if(x==0 || x>grid.columns)return absent;
        if constexpr(Volume) {
            const auto z=row/(grid.rows+2), y=row-z*(grid.rows+2);
            if(z==0 || z>grid.depth || y==0 || y>grid.rows)return absent;
            return ((z-1)*grid.rows+y-1)*grid.columns+x-1;
        } else {
            if(row==0 || row>grid.rows)return absent;
            return (row-1)*grid.columns+x-1;
        }
    }
};

template<class F> void grid_rows(const Grid& grid,bool reverse,F visit) {
    for(std::size_t dz=0;dz<grid.depth;++dz) {
        const auto z=reverse ? grid.depth-1-dz : dz;
        for(std::size_t dy=0;dy<grid.rows;++dy) {
            const auto y=reverse ? grid.rows-1-dy : dy;
            visit((z*grid.rows+y)*grid.columns,grid.row_start(z,y));
        }
    }
}

// With "weaker" ordering propagation priority, max spreads and min clips.
template<class T,class Mapping,class Compare>
void prepare_grid_neighbors(Queue<T,Mapping>& queue,const T* bounds,const Grid& grid,
                            const std::ptrdiff_t* offsets,std::size_t neighbors,
                            std::size_t size,Compare weaker) {
    T strongest_seed=queue.out[grid.row_start(0,0)],weakest_mask=bounds[0];
    bool equal=true;
    grid_rows(grid,false,[&](std::size_t first,std::size_t padded) {
        const auto* row=queue.out+padded;
        const auto* mask=bounds+first;
        for(std::size_t x=0;x<grid.columns;++x) {
            equal &= row[x]==mask[x];
            strongest_seed=std::max(strongest_seed,row[x],weaker);
            weakest_mask=std::min(weakest_mask,mask[x],weaker);
        }
    });
    if(equal)return;
    if(!weaker(weakest_mask,strongest_seed)) {
        grid_rows(grid,false,[&](std::size_t,std::size_t padded) {
            std::fill_n(queue.out+padded,grid.columns,strongest_seed);
        });
        return;
    }

    // For a standard symmetric footprint the first half of the offsets
    // precede the pixel, and the second half follow it. The halo is the
    // weakest seed value, so reading it cannot strengthen any interior pixel.
    const auto half=neighbors/2;
    for(bool reverse:{false,true}) {
        const auto* moves=offsets+(reverse ? half : 0);
        grid_rows(grid,reverse,[&](std::size_t first,std::size_t padded) {
            auto* row=queue.out+padded;
            const auto* mask=bounds+first;
            for(std::size_t j=0;j<grid.columns;++j) {
                const auto x=reverse ? grid.columns-1-j : j;
                auto* pixel=row+x;
                T value=*pixel;
                for(std::size_t k=0;k<half;++k)value=std::max(value,pixel[moves[k]],weaker);
                *pixel=std::min(value,mask[x],weaker);
            }
        });
    }

    const std::uint64_t highest=(queue.kind==ReconstructionQueue::bucket8 || queue.kind==ReconstructionQueue::bucket16)
        ? std::uint64_t(queue.erosion ? queue.head_count-1-std::size_t(strongest_seed) : std::size_t(strongest_seed))
        : key(strongest_seed,queue.erosion);
    queue.initialize_sparse(size,highest);
    grid_rows(grid,false,[&](std::size_t first,std::size_t padded) {
        for(std::size_t x=0;x<grid.columns;++x) {
            const auto p=std::ptrdiff_t(padded+x);
            const T current=queue.out[p];
            for(std::size_t k=0;k<neighbors;++k) {
                const auto dest=p+offsets[k];
                if(!weaker(queue.out[dest],current))continue;
                const auto other=queue.map.logical(std::size_t(dest));
                if(other!=absent && weaker(queue.out[dest],bounds[other])) {
                    queue.insert(first+x);
                    break;
                }
            }
        }
    });
}

template<class T,class Mapping>
void flood(Queue<T,Mapping> queue,const T* bounds,const std::ptrdiff_t* offsets,
           std::size_t neighbors,std::size_t size,T pad,const Grid* vincent) {
    const bool erosion=queue.erosion;
    if(vincent) {
        if(erosion)prepare_grid_neighbors(queue,bounds,*vincent,offsets,neighbors,size,std::greater<T>{});
        else prepare_grid_neighbors(queue,bounds,*vincent,offsets,neighbors,size,std::less<T>{});
    } else {
        queue.initialize(size);
    }
    const auto floor=key(pad,erosion);
    auto* out=queue.out;
    while(queue.count) {
        const auto p=std::ptrdiff_t(queue.map.padded(queue.pop()));
        const T current=out[p];
        if(key(current,erosion)==floor)break;
        for(std::size_t k=0;k<neighbors;++k) {
            const auto dest=std::size_t(p+offsets[k]);
            if(erosion ? current>=out[dest] : current<=out[dest])continue;
            const auto other=queue.map.logical(dest);
            if(other==absent)continue;
            const T candidate=erosion ? std::max(current,bounds[other]) : std::min(current,bounds[other]);
            if(erosion ? candidate<out[dest] : candidate>out[dest])queue.raise(other,dest,candidate);
        }
    }
}

template<class T> ReconstructionInfo execute(const ReconstructionView& seed,const ReconstructionView& mask,const ReconstructionFootprint& f,ReconstructionMethod method,const ReconstructionBuffers& b,ReconstructionZero z,const ReconstructionRequirements& r,int limit,bool automatic,bool centered_grid,bool use_maps) {
    Environment environment;environment.check();const bool erosion=method==ReconstructionMethod::erosion;
    std::array<Range,8> writable={span(b.output,r.output_bytes),span(b.mask,r.mask_bytes),
        span(b.to_padded,use_maps ? r.samples : 0),span(b.from_padded,use_maps ? r.padded_samples : 0),
        span(b.queue,r.samples),span(b.position,r.samples),span(b.heads,r.bucket_heads),span(b.neighbors,r.neighbor_capacity)};
    if(reinterpret_cast<std::uintptr_t>(b.output.data)%alignof(T) || reinterpret_cast<std::uintptr_t>(b.mask.data)%alignof(T))throw std::invalid_argument("unaligned reconstruction floating workspace");
    // Descriptor fields are read again after workspace stores begin.
    std::array<Range,14> readonly={range(&seed,sizeof(seed)),range(&mask,sizeof(mask)),range(&f,sizeof(f)),range(&b,sizeof(b)),extent(seed),extent(mask),extent(f.values),span(seed.shape,seed.shape.size),span(seed.strides,seed.strides.size),span(mask.shape,mask.shape.size),span(mask.strides,mask.strides.size),span(f.values.shape,f.values.shape.size),span(f.values.strides,f.values.strides.size),span(f.offset,f.offset.size)};
    for(std::size_t i=0;i<writable.size();++i){for(auto a:readonly)if(overlap(writable[i],a))throw std::invalid_argument("reconstruction workspace/input overlap");for(std::size_t j=0;j<i;++j)if(overlap(writable[i],writable[j]))throw std::invalid_argument("reconstruction workspace overlap");}
    bool integer_fast=false;
    bool order_simd=false;
#ifdef SLIMCV_AVX2
    if constexpr(std::is_same_v<T,double>) {
        if(has_avx2() && seed.type==mask.type && contiguous(seed) && contiguous(mask)) {
            bool ordered=true;
            if(seed.type==ReconstructionType::uint8) {
                integer_fast=true;
                ordered=detail::reconstruction_order_u8(static_cast<const std::uint8_t*>(seed.data),
                    static_cast<const std::uint8_t*>(mask.data),r.samples,erosion);
            } else if(seed.type==ReconstructionType::uint16 && reinterpret_cast<std::uintptr_t>(seed.data)%2==0
                      && reinterpret_cast<std::uintptr_t>(mask.data)%2==0) {
                integer_fast=true;
                ordered=detail::reconstruction_order_u16(static_cast<const std::uint16_t*>(seed.data),
                    static_cast<const std::uint16_t*>(mask.data),r.samples,erosion);
            }
            if(!ordered)reject_order(erosion);
            order_simd=integer_fast && r.samples>=(seed.type==ReconstructionType::uint8 ? 32u : 16u);
        }
    }
#endif
    const bool native_floats=seed.type==r.output_type && mask.type==r.output_type && contiguous(seed) && contiguous(mask);
    bool negative_zero=false;T pad=0;
    auto record_seed_and_zeros=[&](std::size_t i,T x,T y) {
        negative_zero|=(x==T(0) && std::signbit(x)) || (y==T(0) && std::signbit(y));
        x=canonical(x,z);
        if(!i || (erosion ? x>pad : x<pad))pad=x;
    };
    if(native_floats)for(std::size_t i=0;i<r.samples;++i) {
        // Both inputs already have the exact output precision.
        const T x=contiguous_value<T>(seed,i),y=contiguous_value<T>(mask,i);
        if(!std::isfinite(x) || !std::isfinite(y))throw std::domain_error("nonfinite reconstruction input requires source provider");
        if(erosion ? y>x : x>y)reject_order(erosion);
        record_seed_and_zeros(i,x,y);
    } else if(!integer_fast)for(std::size_t i=0;i<r.samples;++i) {
        const auto a=number(seed,i),c=number(mask,i);
        if((!a.integral && !std::isfinite(a.f)) || (!c.integral && !std::isfinite(c.f)))throw std::domain_error("nonfinite reconstruction input requires source provider");
        if(erosion ? greater(c,a) : greater(a,c))reject_order(erosion);
        T x=cast<T>(a),y=cast<T>(c);
        if(!std::isfinite(x) || !std::isfinite(y))throw std::domain_error("reconstruction conversion exceeds finite output domain");
        record_seed_and_zeros(i,x,y);
    }
    if(integer_fast) {
        for(std::size_t i=0;i<r.samples;++i) {T x=seed.type==ReconstructionType::uint8 ? T(static_cast<const std::uint8_t*>(seed.data)[i]) : T(static_cast<const std::uint16_t*>(seed.data)[i]);if(!i || (erosion ? x>pad : x<pad))pad=x;}
    }
    if(!negative_zero && z.supplied && z.negative)throw std::invalid_argument("negative zero representative is not present");
    if(std::fetestexcept(FE_INVALID|FE_DIVBYZERO|FE_OVERFLOW|FE_UNDERFLOW))throw std::domain_error("reconstruction conversion requires FP provider");
    if(negative_zero && !z.supplied)throw std::domain_error("reconstruction signed zero requires source representative");
    // ALL guards above precede the first numerical/workspace store.
    const auto rank = seed.shape.size;
    auto* out=reinterpret_cast<T*>(b.output.data);auto* bounds=reinterpret_cast<T*>(b.mask.data);
    std::size_t neighbors=0,max_distance=0;
    for(std::size_t i=0;i<r.neighbor_capacity;++i) {
        if(!bits(f.values,i))continue;
        auto index=i;std::ptrdiff_t delta=0;std::size_t stride=1,distance=0;
        for(std::size_t d=rank;d-->0;) {
            const auto c=index%f.values.shape.data[d];index/=f.values.shape.data[d];
            const auto off=std::ptrdiff_t(c)-std::ptrdiff_t(f.offset.data[d]);
            distance+=off!=0;
            delta+=off*std::ptrdiff_t(stride);
            stride=mul(stride,seed.shape.data[d]+f.values.shape.data[d]-1);
        }
        if(distance)b.neighbors.data[neighbors++]=delta;
        max_distance=std::max(max_distance,distance);
    }
    const int team=r.padded_samples>=16384 ? std::min(limit,int(std::min<std::size_t>(r.padded_samples,32768))) : 1;
    const bool direct_copy=!negative_zero && native_floats;
    const auto columns = rank == 0 ? std::size_t(1) : seed.shape.data[rank - 1];
    Grid grid{};
    if(centered_grid) {
        const auto rows=rank==1 ? 1 : seed.shape.data[rank-2],pitch=columns+2;
        const auto plane=rank==3 ? (rows+2)*pitch : 0;
        grid={columns,rows,rank==3 ? seed.shape.data[0] : 1,pitch,plane,
              rank==1 ? 1 : plane+pitch+1};
    }
    std::atomic<bool> simd_copy_ran{false};
    auto copy_span = [&](std::size_t first, std::size_t interior, std::size_t len) {
        auto* destination = out + interior;
        auto* boundary = bounds + first;
        if (direct_copy) {
            std::memcpy(destination, static_cast<const unsigned char*>(seed.data) + first * sizeof(T), len * sizeof(T));
            std::memcpy(boundary, static_cast<const unsigned char*>(mask.data) + first * sizeof(T), len * sizeof(T));
            return;
        }
#ifdef SLIMCV_AVX2
        if constexpr (std::is_same_v<T, double>) {
            if (seed.type == ReconstructionType::uint8) {
                detail::reconstruction_copy_u8_f64(static_cast<const std::uint8_t*>(seed.data) + first, destination, len);
                detail::reconstruction_copy_u8_f64(static_cast<const std::uint8_t*>(mask.data) + first, boundary, len);
            } else {
                detail::reconstruction_copy_u16_f64(static_cast<const std::uint16_t*>(seed.data) + first, destination, len);
                detail::reconstruction_copy_u16_f64(static_cast<const std::uint16_t*>(mask.data) + first, boundary, len);
            }
            // The caller reaches this branch only through the AVX2 integer path.
            if (!order_simd && len >= 8) simd_copy_ran.store(true, std::memory_order_relaxed);
        }
#endif
    };
    int actual = 1;
    if (rank == 0) {
        if(use_maps)b.to_padded.data[0]=b.from_padded.data[0]=0;
        if (integer_fast || direct_copy) copy_span(0, 0, 1);
    } else {
        const auto left_pad = f.offset.data[rank - 1];
        const auto padded_columns = columns + f.values.shape.data[rank - 1] - 1;
        const auto padded_rows = r.padded_samples / padded_columns;
        const auto right_pad = padded_columns - left_pad - columns;
        auto fill_halo = [&](std::size_t pr_base, std::size_t interior) {
            std::fill_n(out + pr_base, left_pad, pad);
            if(use_maps)std::fill_n(b.from_padded.data + pr_base, left_pad, absent);
            std::fill_n(out + interior + columns, right_pad, pad);
            if(use_maps)std::fill_n(b.from_padded.data + interior + columns, right_pad, absent);
        };
        auto init_span = [&](std::size_t first, std::size_t interior, std::size_t len) {
            if(use_maps)for (std::size_t col = 0; col < len; ++col) {
                b.to_padded.data[first + col] = interior + col;
                b.from_padded.data[interior + col] = first + col;
            }
            if (integer_fast || direct_copy) copy_span(first, interior, len);
        };
        auto init_row = [&](std::size_t pr) {
            const std::size_t pr_base = pr * padded_columns;
            auto rem = pr;
            std::size_t lr = 0, row_stride = 1;
            for (std::size_t d = rank - 1; d-- > 0;) {
                const auto pdim = seed.shape.data[d] + f.values.shape.data[d] - 1;
                const auto pc = rem % pdim;
                rem /= pdim;
                const auto offset = f.offset.data[d];
                if (pc < offset || pc >= offset + seed.shape.data[d]) {
                    std::fill_n(out + pr_base, padded_columns, pad);
                    if(use_maps)std::fill_n(b.from_padded.data + pr_base, padded_columns, absent);
                    return;
                }
                lr += (pc - offset) * row_stride;
                row_stride *= seed.shape.data[d];
            }

            const std::size_t first = lr * columns;
            const std::size_t interior = pr_base + left_pad;
            fill_halo(pr_base, interior);
            init_span(first, interior, columns);
        };
        const auto capture_team = [&](std::size_t worker) {
#ifdef _OPENMP
            if(worker==0)actual=omp_get_num_threads();
#else
            (void)worker;
#endif
        };
        if(padded_rows==1) {
            fill_halo(0,left_pad);
            detail::partition(columns,team,[&](auto begin,auto end,auto worker) {
                capture_team(worker);
                if(begin<end)init_span(begin,left_pad+begin,end-begin);
            });
        } else {
            detail::partition(padded_rows,team,[&](auto begin,auto end,auto worker) {
                capture_team(worker);
                for(auto pr=begin;pr<end;++pr)init_row(pr);
            });
        }
    }
    // Potentially rounding conversions stay on the checked caller thread.
    // Worker stages perform only index stores, bit copies, and exact small-
    // unsigned-to-double conversions; stale worker FP modes cannot affect bits.
    if(!integer_fast && !direct_copy) {
        const auto convert_span = [&](std::size_t first,std::size_t interior,std::size_t count) {
            for(std::size_t x=0;x<count;++x) {
                const auto i=first+x;
                const T a=native_floats ? contiguous_value<T>(seed,i) : cast<T>(number(seed,i));
                const T c=native_floats ? contiguous_value<T>(mask,i) : cast<T>(number(mask,i));
                out[interior+x]=canonical(a,z);
                bounds[i]=canonical(c,z);
            }
        };
        if(use_maps)for(std::size_t i=0;i<r.samples;++i)convert_span(i,b.to_padded.data[i],1);
        else grid_rows(grid,false,[&](auto first,auto padded) {convert_span(first,padded,columns);});
    }
    const bool vincent_dtype=native_floats || integer_fast ||
        (std::is_same_v<T,double> && seed.type==mask.type &&
         (byte_type(seed.type) || seed.type==ReconstructionType::uint16) &&
         contiguous(seed) && contiguous(mask));
    const auto standard_count=rank==1 ? 2u : rank==2 ? (max_distance==2 ? 8u : 4u) :
        (max_distance==3 ? 26u : max_distance==2 ? 18u : 6u);
    const auto* vincent=automatic && vincent_dtype && centered_grid && neighbors==standard_count ? &grid : nullptr;
    const auto run = [&](auto mapping) {
        Queue<T,decltype(mapping)> q{out,mapping,b.queue.data,b.position.data,b.heads.data,
                                     0,r.bucket_heads,0,r.queue,erosion};
        flood(q,bounds,b.neighbors.data,neighbors,r.samples,pad,vincent);
    };
    if(use_maps)run(ArrayMap{b.to_padded.data,b.from_padded.data});
    else if(rank==1)run(LineMap{columns});
    else if(rank==3)run(GridMap<true>{grid});
    else run(GridMap<false>{grid});
    const bool simd_used=order_simd || simd_copy_ran.load(std::memory_order_relaxed);
    return {r.queue,actual,simd_used,false};
}

ReconstructionInfo reconstruct(const ReconstructionView& seed,const ReconstructionView& mask,
    const ReconstructionFootprint& f,ReconstructionMethod method,const ReconstructionBuffers& buffers,
    ReconstructionZero zero,ReconstructionQueue requested,bool binding) {
    if(method!=ReconstructionMethod::dilation && method!=ReconstructionMethod::erosion)throw std::invalid_argument("invalid reconstruction method");
    const int limit=get_num_threads();const auto r=reconstruction_requirements(seed,mask,f,requested);
    const bool automatic=requested==ReconstructionQueue::automatic;
    const bool centered=detail::reconstruction_centered_grid(f),use_maps=!binding || !centered;
    return r.output_type==ReconstructionType::float32
        ? execute<float>(seed,mask,f,method,buffers,zero,r,limit,automatic,centered,use_maps)
        : execute<double>(seed,mask,f,method,buffers,zero,r,limit,automatic,centered,use_maps);
}
}

ReconstructionInfo reconstruction_into(const ReconstructionView& seed,const ReconstructionView& mask,const ReconstructionFootprint& f,ReconstructionMethod method,const ReconstructionBuffers& buffers,ReconstructionZero zero,ReconstructionQueue requested) {
    return reconstruct(seed,mask,f,method,buffers,zero,requested,false);
}

// The Python result exposes the padded image, not the SDK's index maps.
namespace detail {
ReconstructionInfo reconstruction_binding_into(const ReconstructionView& seed,const ReconstructionView& mask,
    const ReconstructionFootprint& f,ReconstructionMethod method,const ReconstructionBuffers& buffers,
    ReconstructionZero zero,ReconstructionQueue requested) {
    return reconstruct(seed,mask,f,method,buffers,zero,requested,true);
}
} // namespace detail
}
