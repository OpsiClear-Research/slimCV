#include "slimcv/hysteresis.hpp"
#include "execution.hpp"
#include "simd.hpp"
#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>

#ifdef SLIMCV_AVX2
namespace slimcv::simd {
std::uint64_t hysteresis_pack64(const std::uint8_t* input);
bool hysteresis_compare64(const void*,const void*,const void*,PixelType,bool,std::uint64_t&,std::uint64_t&);
}
#endif

namespace slimcv { namespace {
#if defined(_WIN32) || (defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
constexpr bool little_endian = true;
#else
constexpr bool little_endian = false;
#endif

std::size_t extent(const std::vector<std::size_t>& shape) {
    if(std::find(shape.begin(),shape.end(),0)!=shape.end())return 0;
    std::size_t n=1;for(auto d:shape){if(d>std::size_t(std::numeric_limits<std::ptrdiff_t>::max())/sizeof(std::size_t)/n)throw std::overflow_error("hysteresis dimensions overflow");n*=d;}return n;
}
std::vector<std::size_t> pitches(const std::vector<std::size_t>& shape) {
    std::vector<std::size_t> out(shape.size(),1);for(auto d=shape.size();d-->1;)out[d-1]=out[d]*shape[d];return out;
}
std::ptrdiff_t linear(const HysteresisView& v,const std::vector<std::size_t>& shape) {
    if(std::all_of(v.strides.begin(),v.strides.end(),[](auto s){return s==0;}))return 0;
    std::ptrdiff_t expected=1;for(auto d=shape.size();d-->0;){if(shape[d]>1 && v.strides[d]!=expected)return -1;expected*=std::ptrdiff_t(shape[d]);}return 1;
}
std::ptrdiff_t offset(std::size_t i,const HysteresisView& v,const std::vector<std::size_t>& shape,std::ptrdiff_t step) {
    if(step>=0)return std::ptrdiff_t(i)*step;
    std::ptrdiff_t out=0;for(auto d=shape.size();d-->0;){out+=std::ptrdiff_t(i%shape[d])*v.strides[d];i/=shape[d];}return out;
}
template<class T> T value(const HysteresisView& view,std::ptrdiff_t i) {
    const auto x=static_cast<const T*>(view.data)[i];
    if constexpr(std::is_same_v<T,std::uint8_t>)return view.type==PixelType::boolean ? T(x!=0) : x;
    else return x;
}
template<class T> T minimum_value(T x, T y) {
    if constexpr (std::is_floating_point_v<T>) {
        if (std::isnan(x)) return x;
        if (std::isnan(y)) return y;
    }
    return x < y ? x : y;
}
template<class T> void map(const HysteresisView& a,const HysteresisView& b,void* output,const std::vector<std::size_t>& shape,bool minimum) {
    const auto n=extent(shape);if(!n)return;
    const auto ap=linear(a,shape),bp=linear(b,shape);
    const bool flat=ap>=0 && bp>=0;
    std::size_t inner=shape.size();while(inner && shape[inner-1]==1)--inner;
    const auto width=inner ? shape[inner-1] : n;
    const auto as=flat ? ap : a.strides[inner-1],bs=flat ? bp : b.strides[inner-1];
    detail::partition(n,detail::active_workers(n),[&](auto begin,auto end,auto) {
        for(auto position=begin;position<end;) {
            const auto length=flat ? end-position : std::min(end-position,width-position%width);
            const auto ai=offset(position,a,shape,ap),bi=offset(position,b,shape,bp);std::size_t done=0;
#ifdef SLIMCV_AVX2
            if(as>=0 && as<=1 && bs>=0 && bs<=1 && has_avx2())done=simd::hysteresis_map(static_cast<const T*>(a.data)+ai,
                static_cast<const T*>(b.data)+bi,static_cast<unsigned char*>(output)+position*(minimum ? sizeof(T) : 1),length,a.type,as,bs,minimum);
#endif
        for(auto k=done;k<length;++k) {
            const auto i=position+k;
            const auto x=value<T>(a,ai+std::ptrdiff_t(k)*as),y=value<T>(b,bi+std::ptrdiff_t(k)*bs);
            if(minimum) static_cast<T*>(output)[i]=minimum_value(x,y);
            else static_cast<std::uint8_t*>(output)[i]=x>y;
        }
        position+=length;
        }
    });
}
void dispatch(const HysteresisView& a,const HysteresisView& b,void* out,const std::vector<std::size_t>& shape,bool minimum) {
    if(a.strides.size()!=shape.size() || b.strides.size()!=shape.size())throw std::invalid_argument("hysteresis view rank mismatch");
    if(extent(shape) && (!a.data || !b.data || !out))throw std::invalid_argument("nonnull hysteresis buffers required");
    if(a.type!=b.type) {
        if(minimum || !((a.type==PixelType::int64 && b.type==PixelType::uint64) || (a.type==PixelType::uint64 && b.type==PixelType::int64)))throw std::invalid_argument("unsupported mixed hysteresis comparison");
        const auto n=extent(shape);const auto ap=linear(a,shape),bp=linear(b,shape);
        detail::partition(n,detail::active_workers(n),[&](auto begin,auto end,auto){for(auto i=begin;i<end;++i){
            const auto ai=offset(i,a,shape,ap),bi=offset(i,b,shape,bp);bool result;
            if(a.type==PixelType::int64){const auto x=value<std::int64_t>(a,ai);const auto y=value<std::uint64_t>(b,bi);result=x>=0 && std::uint64_t(x)>y;}
            else {const auto x=value<std::uint64_t>(a,ai);const auto y=value<std::int64_t>(b,bi);result=y<0 || x>std::uint64_t(y);}
            static_cast<std::uint8_t*>(out)[i]=result;
        }});return;
    }
    switch(a.type) {
#define MAP(tag,T) case PixelType::tag:map<T>(a,b,out,shape,minimum);return;
    MAP(boolean,std::uint8_t) MAP(uint8,std::uint8_t) MAP(int8,std::int8_t) MAP(uint16,std::uint16_t) MAP(int16,std::int16_t)
    MAP(uint32,std::uint32_t) MAP(int32,std::int32_t) MAP(uint64,std::uint64_t) MAP(int64,std::int64_t) MAP(float32,float) MAP(float64,double)
#undef MAP
    }
    throw std::invalid_argument("unsupported hysteresis dtype");
}
std::uint64_t pack_mask(const std::uint8_t* input, std::size_t length) {
    std::uint64_t bits = 0;
    std::size_t i = 0;
    if constexpr (little_endian) {
        constexpr std::uint64_t high = 0x8080808080808080;
        for (; i + 8 <= length; i += 8) {
            std::uint64_t bytes;
            std::memcpy(&bytes, input + i, 8);
            // Set the high bit for nonzero bytes without a carry between lanes.
            const auto nonzero = (((bytes & ~high) + ~high) | bytes) & high;
            bits |= (((nonzero >> 7) * 0x0102040810204080) >> 56) << i;
        }
    }
    for (; i < length; ++i) bits |= std::uint64_t(input[i] != 0) << i;
    return bits;
}

void unpack_mask(std::uint8_t* output, std::size_t length, std::uint64_t bits) {
    std::size_t i = 0;
    if constexpr (little_endian) {
        for (; i + 8 <= length; i += 8) {
            auto bytes = bits & 0xff;
            bytes = (bytes | (bytes << 28)) & 0x0000000f0000000f;
            bytes = (bytes | (bytes << 14)) & 0x0003000300030003;
            bytes = (bytes | (bytes << 7)) & 0x0101010101010101;
            std::memcpy(output + i, &bytes, 8);
            bits >>= 8;
        }
    }
    for (; i < length; ++i, bits >>= 1) output[i] = std::uint8_t(bits & 1);
}

std::uint64_t flood_word(std::uint64_t seeds, std::uint64_t weak) {
    auto reached = (seeds | (seeds << 1) | (seeds >> 1)) & weak;
    if (reached == seeds || reached == weak) return reached;
    // Double the propagation distance while keeping every intermediate bit weak.
    auto to_high = weak & (weak << 1);
    auto to_low = weak & (weak >> 1);
    for (unsigned shift = 2; shift < 64; shift *= 2) {
        reached |= ((reached << shift) & to_high) | ((reached >> shift) & to_low);
        to_high &= to_high << shift;
        to_low &= to_low >> shift;
    }
    return reached;
}

struct MaskWord { std::uint64_t weak, strong; };

std::uint64_t low_bits(std::size_t length) {
    return length==64 ? UINT64_MAX : (UINT64_C(1)<<length)-1;
}

struct MaskState {
    bool seed=false, unseeded=false, background=false, all_weak=true;
    void add(MaskWord bits,std::size_t length) {
        seed |= (bits.weak & bits.strong)!=0;
        unseeded |= (bits.weak & ~bits.strong)!=0;
        background |= (bits.strong & ~bits.weak)!=0;
        all_weak &= bits.weak==low_bits(length);
    }
    void merge(const MaskState& other) {
        seed |= other.seed;
        unseeded |= other.unseeded;
        background |= other.background;
        all_weak &= other.all_weak;
    }
    bool needs_flood() const { return seed && unseeded && !all_weak; }
    std::uint64_t trivial(MaskWord bits) const {
        return (seed ? bits.weak : 0) | (background ? ~bits.weak : 0);
    }
};

bool vectorize_masks() {
#ifdef SLIMCV_AVX2
    return has_avx2();
#else
    return false;
#endif
}

struct ByteMasks {
    const std::uint8_t* weak;
    const std::uint8_t* strong;
    bool vectorized;
    MaskWord operator()(std::size_t i,std::size_t length) const {
#ifdef SLIMCV_AVX2
        if(vectorized && length==64)return {simd::hysteresis_pack64(weak+i),simd::hysteresis_pack64(strong+i)};
#endif
        return {pack_mask(weak+i,length),pack_mask(strong+i,length)};
    }
};

// Packed inputs outside the row flood use one continuous bitstream per mask.
struct PackedMasks {
    const MaskWord* words;
    MaskWord operator()(std::size_t i,std::size_t length) const {
        const auto word=i/64, shift=i%64;
        auto bits=words[word];
        if(shift) {
            bits.weak >>= shift;
            bits.strong >>= shift;
            if(length>64-shift) {
                bits.weak |= words[word+1].weak << (64-shift);
                bits.strong |= words[word+1].strong << (64-shift);
            }
        }
        const auto mask=low_bits(length);
        return {bits.weak & mask,bits.strong & mask};
    }
};

void flood_2d(MaskWord* masks,std::uint8_t* output,std::size_t rows,std::size_t width) {
    const auto words=(width+63)/64;
    MaskState state;
    for(std::size_t r=0;r<rows;++r)for(std::size_t w=0;w<words;++w)
        state.add(masks[r*words+w],std::min<std::size_t>(64,width-w*64));
    if(state.needs_flood()) {
        const auto groups=(words+63)/64;
        auto pending=std::make_unique_for_overwrite<std::uint64_t[]>(rows*words);
        std::vector<std::uint64_t> dirty(rows*groups,0);
        auto queue=std::make_unique_for_overwrite<std::size_t[]>(rows);
        std::vector<std::uint8_t> queued(rows,0);
        std::size_t head=0,tail=0,count=0;
        const auto enqueue=[&](std::size_t row) {
            if(queued[row])return;
            queued[row]=1;
            queue[tail]=row;
            if(++tail==rows)tail=0;
            ++count;
        };
        for(std::size_t r=0;r<rows;++r)for(std::size_t w=0;w<words;++w) {
            const auto k=r*words+w;
            pending[k]=masks[k].strong &= masks[k].weak;
            if(pending[k]) {
                dirty[r*groups+w/64] |= UINT64_C(1)<<(w%64);
                enqueue(r);
            }
        }
        while(count) {
            const auto row=queue[head];
            if(++head==rows)head=0;
            --count;
            queued[row]=0;
            for(std::size_t g=0;g<groups;++g) {
                auto& active=dirty[row*groups+g];
                while(active) {
                    const auto word=g*64+std::countr_zero(active);
                    active &= active-1;
                    const auto k=row*words+word;
                    auto& bits=masks[k];
                    const auto reached=flood_word(bits.strong,bits.weak);
                    const auto fresh=pending[k] | (reached ^ bits.strong);
                    bits.strong=reached;
                    pending[k]=0;
                    const auto spread=[&](std::size_t dy,std::size_t dx,std::uint64_t seeds) {
                        const auto target=dy*words+dx;
                        auto& dest=masks[target];
                        const auto added=seeds & dest.weak & ~dest.strong;
                        if(!added)return;
                        dest.strong |= added;
                        pending[target] |= added;
                        dirty[dy*groups+dx/64] |= UINT64_C(1)<<(dx%64);
                        // This pass will visit later dirty groups of the same row.
                        if(dy!=row || dx/64<g)enqueue(dy);
                    };
                    if(word)spread(row,word-1,fresh<<63);
                    if(word+1<words)spread(row,word+1,fresh>>63);
                    if(row)spread(row-1,word,fresh);
                    if(row+1<rows)spread(row+1,word,fresh);
                }
            }
        }
    }
    for(std::size_t r=0;r<rows;++r)for(std::size_t w=0;w<words;++w) {
        const auto word=masks[r*words+w];
        const auto result=state.needs_flood()
            ? word.strong | (state.background ? ~word.weak : 0) : state.trivial(word);
        unpack_mask(output+r*width+w*64,std::min<std::size_t>(64,width-w*64),result);
    }
}

template<class Index> struct TileRun { Index begin,end,parent; };

template<class Index,class Masks>
void flood_tiles(const Masks& masks,std::uint8_t* output,const std::vector<std::size_t>& shape,
                 std::size_t n,std::size_t width,int workers) {
    const auto rows=n/width, strips=std::min(rows,static_cast<std::size_t>(workers));
    const int team=static_cast<int>(strips);
    const auto row_bound=[=](std::size_t strip) {
        return strip*(rows/strips)+std::min(strip,rows%strips);
    };
    const auto words=[&](std::size_t row,auto visit) {
        for(std::size_t x=0;x<width;x+=64) {
            const auto length=std::min<std::size_t>(64,width-x);
            visit(x,length,masks(row*width+x,length));
        }
    };
    std::vector<Index> offsets(strips+1);
    std::vector<MaskState> statistics(strips);
    detail::partition(strips,team,[&](auto first,auto last,auto) {
        for(auto strip=first;strip<last;++strip) {
            const auto end=row_bound(strip+1);
            Index count=0;
            MaskState state;
            for(auto row=row_bound(strip);row<end;++row) {
                std::uint64_t carry=0;
                words(row,[&](auto,auto length,MaskWord bits) {
                    state.add(bits,length);
                    count+=static_cast<Index>(std::popcount(bits.weak & ~((bits.weak<<1)|carry)));
                    carry=bits.weak>>63;
                });
            }
            offsets[strip+1]=count;
            statistics[strip]=state;
        }
    });
    MaskState state;
    for(const auto& s:statistics)state.merge(s);
    if(!state.needs_flood()) {
        detail::partition(rows,team,[&](auto begin,auto end,auto) {
            for(auto row=begin;row<end;++row)words(row,[&](auto x,auto length,MaskWord bits) {
                unpack_mask(output+row*width+x,length,state.trivial(bits));
            });
        });
        return;
    }
    for(std::size_t i=1;i<=strips;++i)offsets[i]+=offsets[i-1];
    const auto run_count=offsets.back();
    auto runs=std::make_unique_for_overwrite<TileRun<Index>[]>(run_count);
    auto seeded=std::make_unique_for_overwrite<std::uint8_t[]>(run_count);
    auto row_starts=std::make_unique_for_overwrite<Index[]>(rows+1);
    row_starts[rows]=run_count;

    std::vector<std::pair<std::size_t,std::size_t>> axes;
    std::size_t stride=1;
    for(auto d=shape.size();d>1;) {
        --d;
        const auto length=shape[d-1];
        if(length>1)axes.emplace_back(stride,length);
        stride*=length;
    }
    const auto root=[&](Index id) {
        while(runs[id].parent!=id) {
            runs[id].parent=runs[runs[id].parent].parent;
            id=runs[id].parent;
        }
        return id;
    };
    const auto connect=[&](std::size_t row,std::size_t other,Index end) {
        const auto shift=static_cast<Index>((row-other)*width);
        auto i=row_starts[row],j=row_starts[other];
        const auto previous_end=row_starts[other+1];
        while(i<end && j<previous_end) {
            const auto stop=runs[j].end+shift;
            if(stop<=runs[i].begin)++j;
            else if(runs[i].end<=runs[j].begin+shift)++i;
            else {
                const auto a=root(i),b=root(j);
                runs[std::max(a,b)].parent=std::min(a,b);
                const auto advance=runs[i].end<=stop;
                j+=stop<=runs[i].end;
                i+=advance;
            }
        }
    };
    detail::partition(strips,team,[&](auto first,auto last,auto) {
        for(auto strip=first;strip<last;++strip) {
            auto next=offsets[strip];
            const auto begin=row_bound(strip),end=row_bound(strip+1);
            for(auto row=begin;row<end;++row) {
                row_starts[row]=next;
                const auto base=row*width;
                std::size_t start=0;
                bool carry=false,has_seed=false;
                const auto finish=[&](std::size_t stop) {
                    runs[next]={static_cast<Index>(base+start),static_cast<Index>(base+stop),next};
                    seeded[next++]=has_seed;
                    carry=false;
                };
                words(row,[&](auto x,auto,MaskWord bits) {
                    if(carry && !(bits.weak&1))finish(x);
                    while(bits.weak) {
                        const auto left=std::countr_zero(bits.weak);
                        const auto right=left+std::countr_one(bits.weak>>left);
                        if(!carry){start=x+left;has_seed=false;}
                        const auto interval=low_bits(right) & ~low_bits(left);
                        has_seed |= (bits.strong & interval)!=0;
                        if(right==64){carry=true;break;}
                        finish(x+right);
                        bits.weak &= ~low_bits(right);
                    }
                });
                if(carry)finish(width);
                if(next!=row_starts[row])for(const auto& [distance,length]:axes)
                    if(row/distance%length && row-distance>=begin)connect(row,row-distance,next);
            }
        }
    });
    for(std::size_t strip=1;strip<strips;++strip) {
        const auto begin=row_bound(strip),end=row_bound(strip+1);
        for(const auto& [distance,length]:axes)
            for(auto row=begin;row<begin+std::min(distance,end-begin);++row)
                if(row/distance%length)connect(row,row-distance,row_starts[row+1]);
    }
    for(Index id=0;id<run_count;++id) {
        const auto parent=runs[id].parent;
        if(parent!=id)runs[id].parent=runs[parent].parent;
        seeded[runs[id].parent] |= seeded[id];
    }
    detail::partition(rows,team,[&](auto first,auto last,auto) {
        auto position=first*width;
        for(auto id=row_starts[first];id<row_starts[last];++id) {
            const auto run=runs[id];
            std::memset(output+position,state.background,run.begin-position);
            std::memset(output+run.begin,seeded[run.parent],run.end-run.begin);
            position=run.end;
        }
        std::memset(output+position,state.background,last*width-position);
    });
}

template<class Masks> void tiled(const Masks& masks,std::uint8_t* output,
    const std::vector<std::size_t>& shape,std::size_t n,std::size_t width,int workers) {
    if(n<std::size_t(INT32_MAX))flood_tiles<std::uint32_t>(masks,output,shape,n,width,workers);
    else flood_tiles<std::size_t>(masks,output,shape,n,width,workers);
}

template<class T> bool pack_comparisons(const T* input,std::size_t length,T weak,T strong,
    [[maybe_unused]] PixelType type,[[maybe_unused]] bool reject_signaling,
    [[maybe_unused]] bool vectorized,MaskWord& out) {
    out={0,0};
#ifdef SLIMCV_AVX2
    if(length==64 && vectorized)
        return simd::hysteresis_compare64(input,&weak,&strong,type,reject_signaling,out.weak,out.strong);
#endif
    if constexpr(std::is_floating_point_v<T>) {
        if(reject_signaling) {
            using U=std::conditional_t<sizeof(T)==4,std::uint32_t,std::uint64_t>;
            constexpr U inf=std::bit_cast<U>(std::numeric_limits<T>::infinity());
            constexpr U quiet_bit=(inf & (U{}-inf))>>1; // Below the low exponent bit.
            const bool weak_ordered=!std::isnan(weak),strong_ordered=!std::isnan(strong);
            for(std::size_t i=0;i<length;++i) {
                const T x=input[i];
                const auto magnitude=std::bit_cast<U>(x)&(std::numeric_limits<U>::max()>>1);
                if(magnitude>inf) {
                    if(!(magnitude & quiet_bit))return false;
                    continue;
                }
                out.weak |= std::uint64_t(weak_ordered && x>weak)<<i;
                out.strong |= std::uint64_t(strong_ordered && x>strong)<<i;
            }
            return true;
        }
    }
    for(std::size_t i=0;i<length;++i) {
        T x=input[i];
        if constexpr(std::is_same_v<T,std::uint8_t>)if(type==PixelType::boolean)x=T(x!=0);
        out.weak |= std::uint64_t(x>weak)<<i;
        out.strong |= std::uint64_t(x>strong)<<i;
    }
    return true;
}

template<class T> bool packed_threshold(const T* image,std::uint8_t* output,PixelType type,
    const std::vector<std::size_t>& shape,std::size_t n,T weak,T strong,bool reject_signaling) {
    const auto width=shape.empty() ? n : shape.back();
    const auto workers=detail::active_workers(n);
    const bool row_flood=workers==1 && shape.size()==2 && width>=16;
    const auto row_words=(width+63)/64;
    const auto total=row_flood ? (n/width)*row_words : (n+63)/64;
    auto masks=std::make_unique_for_overwrite<MaskWord[]>(total);
    const bool vectorized=vectorize_masks();
    std::atomic<bool> rejected{false};
    detail::partition(total,workers,[&](auto begin,auto end,auto) {
        for(auto word=begin;word<end;++word) {
            const auto column=(row_flood ? word%row_words : word)*64;
            const auto i=row_flood ? word/row_words*width+column : column;
            const auto length=std::min<std::size_t>(64,(row_flood ? width : n)-column);
            if(!pack_comparisons(image+i,length,weak,strong,type,reject_signaling,vectorized,masks[word])) {
                rejected.store(true,std::memory_order_relaxed);
                return;
            }
        }
    });
    if(rejected.load(std::memory_order_relaxed))return false;
    if(row_flood)flood_2d(masks.get(),output,n/width,width);
    else tiled(PackedMasks{masks.get()},output,shape,n,width,workers);
    return true;
}

struct Run { std::uint32_t row_begin, left, right; };
struct WideRun { std::size_t row_begin, left, right; };

template<class Span>
void flood_runs(const std::uint8_t* weak,const std::uint8_t* strong,std::uint8_t* out,
    std::size_t n,const std::vector<std::size_t>& shape,const std::vector<std::size_t>& pitch,bool background) {
    const auto width = shape.back();
    std::vector<Span> queue;
    if (background) {
        for (std::size_t i = 0; i < n; ++i) out[i] = !weak[i];
    } else {
        std::fill_n(out, n, std::uint8_t(0));
    }
    auto discover=[&](std::size_t seed,std::size_t row_begin) {
        auto left=seed,right=seed+1;const auto row_end=row_begin+width;
        while(left>row_begin && weak[left-1] && !out[left-1])--left;
        while(right<row_end && weak[right] && !out[right])++right;
        std::fill(out+left,out+right,std::uint8_t(1));
        using Index = decltype(Span::row_begin);
        queue.push_back({Index(row_begin), Index(left - row_begin), Index(right - row_begin)});
        return right;
    };
    auto flood_seed = [&](std::size_t seed, std::size_t seed_row) {
        if (!strong[seed] || out[seed] || !weak[seed]) return;
        queue.clear();
        discover(seed, seed_row);
        for(std::size_t head=0;head<queue.size();++head) {
            // discover may reallocate the queue; keep this run by value.
            const auto run = queue[head];
            auto scan = [&](std::size_t adjacent_row) {
                const auto end = adjacent_row + run.right;
                for (auto i = adjacent_row + run.left; i < end;) {
                    if(weak[i] && !out[i])i=discover(i,adjacent_row);
                    else ++i;
                }
            };
            for (std::size_t d = 0; d + 1 < shape.size(); ++d) {
                const auto coordinate = run.row_begin / pitch[d] % shape[d];
                if (coordinate) scan(run.row_begin - pitch[d]);
                if (coordinate + 1 < shape[d]) scan(run.row_begin + pitch[d]);
            }
        }
    };
    for (std::size_t row = 0; row < n; row += width) {
        const auto end = row + width;
        auto seed = row;
        // A word load skips sparse seed blocks and supports noncanonical mask bytes.
        for (; end - seed >= sizeof(std::uint64_t); seed += sizeof(std::uint64_t)) {
            std::uint64_t block;
            std::memcpy(&block, strong + seed, sizeof(block));
            if (block) {
                for (std::size_t lane = 0; lane < sizeof(block); ++lane) flood_seed(seed + lane, row);
            }
        }
        for (; seed < end; ++seed) flood_seed(seed, row);
    }
}
}
void hysteresis_minimum_into(const HysteresisView& a,const HysteresisView& b,void* out,const std::vector<std::size_t>& shape){dispatch(a,b,out,shape,true);}
void hysteresis_greater_into(const HysteresisView& a,const HysteresisView& b,std::uint8_t* out,const std::vector<std::size_t>& shape){dispatch(a,b,out,shape,false);}
void hysteresis_connect_into(const std::uint8_t* weak,const std::uint8_t* strong,std::uint8_t* out,const std::vector<std::size_t>& shape) {
    const auto n=extent(shape);if(!n)return;
    if(!weak || !strong || !out)throw std::invalid_argument("nonnull hysteresis masks required");
    const auto workers=detail::active_workers(n);
    const auto width=shape.empty() ? n : shape.back();
    const ByteMasks bytes{weak,strong,vectorize_masks()};
    if(workers==1 && shape.size()==2 && width>=16) {
        const auto rows=shape[0],words=(width+63)/64;
        auto packed=std::make_unique_for_overwrite<MaskWord[]>(rows*words);
        for(std::size_t row=0;row<rows;++row)for(std::size_t w=0;w<words;++w)
            packed[row*words+w]=bytes(row*width+w*64,std::min<std::size_t>(64,width-w*64));
        flood_2d(packed.get(),out,rows,width);
        return;
    }
    if(workers>1) {
        tiled(bytes,out,shape,n,width,workers);
        return;
    }
    MaskState state;
    for(std::size_t i=0;i<n;++i)state.add({weak[i]!=0,strong[i]!=0},1);
    if(!state.needs_flood()) {
        for(std::size_t i=0;i<n;++i)out[i]=weak[i] ? state.seed : state.background;
        return;
    }
    const auto pitch=pitches(shape);
    if(n<std::size_t(INT32_MAX))flood_runs<Run>(weak,strong,out,n,shape,pitch,state.background);
    else flood_runs<WideRun>(weak,strong,out,n,shape,pitch,state.background);
}
void hysteresis_threshold_into(const void* image,const void* low,const void* high,std::uint8_t* out,PixelType type,
    const std::vector<std::size_t>& shape,bool low_scalar,bool high_scalar) {
    const auto n=extent(shape);if(!n)return;
    if (!image || !low || !high || !out) throw std::invalid_argument("nonnull hysteresis buffers required");
    const HysteresisView a{image, type, {}}, l{low, type, {}}, h{high, type, {}};
    auto run = [&](auto sample) {
        using T = decltype(sample);
        if(low_scalar && high_scalar) {
            const T lo=value<T>(l,0),hi=value<T>(h,0);
            packed_threshold(static_cast<const T*>(image),out,type,shape,n,minimum_value(lo,hi),hi,false);
            return;
        }
        std::vector<std::uint8_t> weak(n), strong(n);
#ifdef SLIMCV_AVX2
        const bool vectorized = has_avx2();
#endif
        detail::partition(n, detail::active_workers(n), [&](auto begin, auto end, auto) {
#ifdef SLIMCV_AVX2
            if (vectorized) {
                // Keep the existing SIMD comparison semantics while sharing a
                // cache-sized scratch buffer between the two mask calculations.
                T clipped[256];
                constexpr std::size_t lanes = 32 / sizeof(T);
                while (end - begin >= lanes) {
                    const auto* x = static_cast<const T*>(image) + begin;
                    const auto* lo = static_cast<const T*>(low) + (low_scalar ? 0 : begin);
                    const auto* hi = static_cast<const T*>(high) + (high_scalar ? 0 : begin);
                    const auto length = std::min<std::size_t>(end - begin, 256);
                    const auto done = simd::hysteresis_map(lo, hi, clipped, length, type,
                                                          !low_scalar, !high_scalar, true);
                    simd::hysteresis_map(x, clipped, weak.data() + begin, done, type, 1, 1, false);
                    simd::hysteresis_map(x, hi, strong.data() + begin, done, type, 1, !high_scalar, false);
                    begin += done;
                }
            }
#endif
            for (auto i = begin; i < end; ++i) {
                const T x = value<T>(a, i);
                const T lo = value<T>(l, low_scalar ? 0 : i);
                const T hi = value<T>(h, high_scalar ? 0 : i);
                weak[i] = x > minimum_value(lo, hi);
                strong[i] = x > hi;
            }
        });
        hysteresis_connect_into(weak.data(), strong.data(), out, shape);
    };
    switch(type) {
#define RUN(tag,T) case PixelType::tag:run(T{});return;
    RUN(boolean,std::uint8_t) RUN(uint8,std::uint8_t) RUN(int8,std::int8_t) RUN(uint16,std::uint16_t) RUN(int16,std::int16_t)
    RUN(uint32,std::uint32_t) RUN(int32,std::int32_t) RUN(uint64,std::uint64_t) RUN(int64,std::int64_t) RUN(float32,float) RUN(float64,double)
#undef RUN
    }
    throw std::invalid_argument("unsupported hysteresis dtype");
}
}

// Binding-local entry, with promotion and the scalar clip already resolved.
bool slimcv_hysteresis_packed_scalar(const void* image,double weak,double strong,std::uint8_t* output,
    const std::vector<std::size_t>& shape,char kind,std::size_t bytes) {
    using namespace slimcv;
    const auto n=extent(shape);
    const auto run=[&](auto sample,PixelType type) {
        using T=decltype(sample);
        return packed_threshold(static_cast<const T*>(image),output,type,shape,n,
                                static_cast<T>(weak),static_cast<T>(strong),true);
    };
    if(kind=='f')return bytes==4 ? run(float{},PixelType::float32) : run(double{},PixelType::float64);
    if(kind=='i')switch(bytes) {
        case 1:return run(std::int8_t{},PixelType::int8);
        case 2:return run(std::int16_t{},PixelType::int16);
        case 4:return run(std::int32_t{},PixelType::int32);
        default:return run(std::int64_t{},PixelType::int64);
    }
    switch(bytes) {
        case 1:return run(std::uint8_t{},PixelType::uint8);
        case 2:return run(std::uint16_t{},PixelType::uint16);
        case 4:return run(std::uint32_t{},PixelType::uint32);
        default:return run(std::uint64_t{},PixelType::uint64);
    }
}
