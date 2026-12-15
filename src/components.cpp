#include "slimcv/components.hpp"
#include "slimcv/runtime.hpp"
#include "components_simd.hpp"
#include "execution.hpp"
#include "half.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>

namespace slimcv {
#ifdef SLIMCV_AVX2
namespace simd {
std::size_t components_float_prefix(const void*,std::size_t,PixelType,bool binary);
std::size_t components_canonical_bool_prefix(const std::uint8_t*,std::size_t);
}
#endif
namespace {
std::size_t count_of(const std::vector<std::size_t>& shape) {
    if(std::find(shape.begin(),shape.end(),0)!=shape.end())return 0;
    std::size_t count=1;
    for(auto length:shape) {
        if(length>std::size_t(std::numeric_limits<std::ptrdiff_t>::max())/sizeof(std::intptr_t)/count)
            throw std::overflow_error("component dimensions overflow");
        count*=length;
    }
    return count;
}
template<class T> T read(const char* data,bool swap) {
    std::array<unsigned char,sizeof(T)> bytes;std::memcpy(bytes.data(),data,sizeof(T));
    if(swap)std::reverse(bytes.begin(),bytes.end());
    T result;std::memcpy(&result,bytes.data(),sizeof(T));return result;
}
template<class T> std::intptr_t index_value(T value,bool& invalid) {
    if constexpr(std::is_floating_point_v<T>) {
        using Bits=std::conditional_t<sizeof(T)==4,std::uint32_t,std::uint64_t>;
        Bits bits;std::memcpy(&bits,&value,sizeof(T));
        constexpr Bits exponent=[] {
            if constexpr(sizeof(T)==4)return Bits{0x7f800000u};
            else return Bits{0x7ff0000000000000ULL};
        }();
        if((bits&exponent)==exponent){invalid=true;return std::numeric_limits<std::intptr_t>::min();}
        const double wide=double(value);
        constexpr double limit=sizeof(std::intptr_t)==8 ? 0x1p63 : 0x1p31;
        if(wide < -limit || wide>=limit) {
            invalid=true;return std::numeric_limits<std::intptr_t>::min();
        }
        return static_cast<std::intptr_t>(wide);
    } else {
        using U=std::make_unsigned_t<std::intptr_t>;const U bits=static_cast<U>(value);
        std::intptr_t result;std::memcpy(&result,&bits,sizeof(result));return result;
    }
}
using IndexConverter=std::intptr_t(*)(const char*,bool,bool&);
using ContiguousConverter=void(*)(const ComponentsView&,std::intptr_t*,std::size_t,std::size_t,int,bool&);

template<class T,bool Half>
std::intptr_t convert_index(const char* data,bool swap,bool& invalid) {
    const auto word=read<T>(data,swap);
    if constexpr(Half) {
        if((word&0x7c00)==0x7c00) {
            invalid=true;
            return std::numeric_limits<std::intptr_t>::min();
        }
        return index_value(detail::decode_half(word),invalid);
    } else return index_value(word,invalid);
}

template<class T,bool Half>
void convert_contiguous(const ComponentsView& view,std::intptr_t* output,
                        std::size_t begin,std::size_t end,int workers,bool& invalid) {
    const auto* input=static_cast<const char*>(view.data);
#ifdef SLIMCV_AVX2
    if constexpr(!Half)if((workers!=1 || end-begin>=4) && has_avx2())
        begin+=simd::components_prepare_index(input+begin*sizeof(T),output+begin,end-begin,view.type,view.swap);
#else
    (void)workers;
#endif
    for(auto i=begin;i<end;++i)output[i]=convert_index<T,Half>(input+i*sizeof(T),view.swap,invalid);
}

ComponentsConversionInfo prepare_index(const ComponentsView& view,std::intptr_t* output,
    std::size_t count,std::size_t bytes,IndexConverter convert,ContiguousConverter convert_range) {
    const auto workers=detail::active_workers(count);
    const auto* input=static_cast<const char*>(view.data);
    std::size_t stride=1;
    bool contiguous=true;
    for(auto axis=view.shape.size();axis-->0;) {
        if(view.shape[axis]>1 && view.strides[axis]!=std::ptrdiff_t(stride*bytes))contiguous=false;
        stride*=view.shape[axis];
    }
    ComponentsConversionInfo info;
    if(contiguous && workers==1) {
        convert_range(view,output,0,count,workers,info.invalid_cast);
        return info;
    }

    struct alignas(64) Flag {bool invalid=false;};
    std::vector<Flag> flags(std::size_t(workers),Flag{});
    if(contiguous) {
        detail::partition(count,workers,[&](std::size_t begin,std::size_t end,std::size_t id) {
            convert_range(view,output,begin,end,workers,flags[id].invalid);
        });
    } else {
        std::vector<std::size_t> cstrides(view.shape.size());
        stride=1;
        for(auto axis=view.shape.size();axis-->0;) {
            cstrides[axis]=stride;
            stride*=view.shape[axis];
        }
        // Preallocate odometers outside OpenMP; no allocation in a team.
        std::vector<std::vector<std::size_t>> coordinates(
            std::size_t(workers),std::vector<std::size_t>(view.shape.size()));
        detail::partition(count,workers,[&](std::size_t begin,std::size_t end,std::size_t id) {
            auto& position=coordinates[id];
            auto& invalid=flags[id].invalid;
            std::ptrdiff_t offset=0;
            for(std::size_t axis=0;axis<view.shape.size();++axis) {
                position[axis]=(begin/cstrides[axis])%view.shape[axis];
                offset+=std::ptrdiff_t(position[axis])*view.strides[axis];
            }
            for(auto i=begin;i<end;++i) {
                output[i]=convert(input+offset,view.swap,invalid);
                for(auto axis=view.shape.size();axis-->0;) {
                    if(position[axis]+1<view.shape[axis]) {
                        ++position[axis];
                        offset+=view.strides[axis];
                        break;
                    }
                    offset-=std::ptrdiff_t(view.shape[axis]-1)*view.strides[axis];
                    position[axis]=0;
                }
            }
        });
    }
    for(const auto& flag:flags)info.invalid_cast|=flag.invalid;
    return info;
}

template<class T,bool Half=false>
ComponentsConversionInfo prepare(const ComponentsView& view,std::intptr_t* output,std::size_t count) {
    return prepare_index(view,output,count,sizeof(T),convert_index<T,Half>,convert_contiguous<T,Half>);
}

struct Mask {std::uint64_t low=0,high=0;};
void set(Mask& mask,std::size_t bit) {if(bit<64)mask.low|=std::uint64_t{1}<<bit;else mask.high|=std::uint64_t{1}<<(bit-64);}
bool contains(Mask available,Mask wanted) {return (available.low&wanted.low)==wanted.low && (available.high&wanted.high)==wanted.high;}
struct Neighbor {std::ptrdiff_t row_delta;Mask required;std::size_t margin;};
struct RowPlan {
    std::size_t rows=1,width=1,reach=0;
    std::vector<std::size_t> axes,strides;
    std::vector<Neighbor> neighbors;
};
RowPlan row_plan(const std::vector<std::size_t>& shape,int connectivity) {
    RowPlan plan;
    // A trailing singleton has no neighbors. Use the innermost varying
    // axis for contiguous runs without permuting axes or changing rank.
    auto last=shape.size()-1;
    while(last && shape[last]==1)--last;
    plan.width=shape[last];
    for(auto axis=last;axis-->0;)if(shape[axis]>1) {
        plan.axes.push_back(axis);
        plan.strides.push_back(plan.rows);
        plan.rows*=shape[axis];
    }
    if(plan.axes.size()>64)throw std::invalid_argument("component rank exceeds native mask capacity");
    const auto visit=[&](auto& self,std::size_t axis,int cost,std::ptrdiff_t delta,Mask required) -> void {
        if(axis==plan.axes.size()) {
            if(delta<0) {
                plan.neighbors.push_back({delta,required,std::size_t(cost<connectivity)});
                plan.reach=std::max(plan.reach,std::size_t(-delta));
            }
            return;
        }
        self(self,axis+1,cost,delta,required);
        if(cost==connectivity)return;
        auto previous=required;set(previous,2*axis);
        self(self,axis+1,cost+1,delta-std::ptrdiff_t(plan.strides[axis]),previous);
        auto next=required;set(next,2*axis+1);
        self(self,axis+1,cost+1,delta+std::ptrdiff_t(plan.strides[axis]),next);
    };
    visit(visit,0,0,0,{});return plan;
}
Mask available(std::size_t row,const std::vector<std::size_t>& shape,const RowPlan& plan) {
    Mask result;
    for(std::size_t i=0;i<plan.axes.size();++i) {
        const auto coordinate=(row/plan.strides[i])%shape[plan.axes[i]];
        if(coordinate)set(result,2*i);
        if(coordinate+1<shape[plan.axes[i]])set(result,2*i+1);
    }
    return result;
}
template<class T> std::size_t equal_prefix(const T* input,std::size_t count,T value,bool vectorized) {
    // Multivalued images mostly have single-pixel runs. Test those before
    // paying for an out-of-line SIMD scan; keep vector scans for long runs.
    if(!count || input[0]!=value)return 0;
    if(count==1 || input[1]!=value)return 1;
    if(count==2 || input[2]!=value)return 2;
    if(count==3 || input[3]!=value)return 3;
    std::size_t n=4;
#ifdef SLIMCV_AVX2
    if(vectorized && count>4 && count>=32/sizeof(T) && input[4]==value)
        n=simd::components_equal_prefix(input,count,&value,sizeof(T));
#else
    (void)vectorized;
#endif
    while(n<count && input[n]==value)++n;
    return n;
}
template<class T> void fill(T* output,std::size_t count,T value,bool vectorized) {
    if(count==1){*output=value;return;}
    std::size_t n=0;
#ifdef SLIMCV_AVX2
    if(vectorized && count>=32/sizeof(T))n=simd::components_fill(output,count,&value,sizeof(T));
#else
    (void)vectorized;
#endif
    std::fill(output+n,output+count,value);
}
template<class Index> Index root(Index* forest,Index node) {
    while(forest[std::size_t(node)]!=node) {
        forest[std::size_t(node)]=forest[std::size_t(forest[std::size_t(node)])];node=forest[std::size_t(node)];
    }
    return node;
}
template<class Index> void unite(Index* forest,std::uint8_t* rank,Index first,Index second) {
    first=root(forest,first);second=root(forest,second);
    if(first==second)return;
    if(rank[std::size_t(first)]<rank[std::size_t(second)])std::swap(first,second);
    forest[std::size_t(second)]=first;
    if(rank[std::size_t(first)]==rank[std::size_t(second)])++rank[std::size_t(first)];
}
template<class Index> Index canonical(Index* forest,Index node,std::size_t& count) {
    auto end=node;
    while(forest[std::size_t(end)]>0 && forest[std::size_t(end)]!=end)end=forest[std::size_t(end)];
    Index number;
    if(forest[std::size_t(end)]<0)number=-forest[std::size_t(end)];
    else {number=Index(++count);forest[std::size_t(end)]=-number;}
    while(node!=end && forest[std::size_t(node)]>0) {
        const auto next=forest[std::size_t(node)];forest[std::size_t(node)]=-number;node=next;
    }
    return number;
}
#if defined(_MSC_VER)
#define SLIMCV_COMPONENTS_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#define SLIMCV_COMPONENTS_NOINLINE __attribute__((noinline))
#else
#define SLIMCV_COMPONENTS_NOINLINE
#endif

template<class Index>
SLIMCV_COMPONENTS_NOINLINE std::size_t finish_label_2d(std::int32_t* forest,Index* output,std::size_t count) {
    std::size_t number=0;
    std::int32_t previous_id=0,previous_label=0;
    for(std::size_t i=0;i<count;++i) {
        const auto id=std::int32_t(output[i]);
        if(id!=previous_id) {
            previous_id=id;
            previous_label=id ? canonical(forest,id,number) : std::int32_t{0};
        }
        output[i]=Index(previous_label);
    }
    return number;
}

template<class Index>
SLIMCV_COMPONENTS_NOINLINE std::size_t finish_label_runs(Index* forest,Index* output,std::size_t count,bool vectorized) {
    std::size_t number=0,i=0;
    while(i<count) {
        const auto id=output[i];const auto length=equal_prefix(output+i,count-i,id,vectorized);
        if(id) {const auto final=canonical(forest,id,number);if(final!=id)fill(output+i,length,final,vectorized);}
        i+=length;
    }
    return number;
}

template<class Index>
SLIMCV_COMPONENTS_NOINLINE std::size_t finish_label_binary_2d(
    const std::uint8_t* masks,std::int32_t* forest,Index* output,std::size_t rows,
    std::size_t width,std::size_t columns) {
    std::size_t number=0;
    // Visit pixels in C order so a block whose first pixel lies in its
    // bottom row does not take an ID before intervening top-row pixels.
    for(std::size_t y=0;y<rows;++y) {
        const auto* row=masks+(y/2)*columns;
        auto* ids=output+y*width;
        const auto shift=2*(y%2);
        for(std::size_t x=0;x<width;x+=2) {
            const auto bits=(row[x/2]>>shift)&3;
            const auto block=(y/2)*columns+x/2;
            const auto id=bits ? Index(canonical(forest,std::int32_t(block+1),number)) : Index{0};
            ids[x]=(bits&1) ? id : Index{0};
            if(x+1<width)ids[x+1]=(bits&2) ? id : Index{0};
        }
    }
    return number;
}
#undef SLIMCV_COMPONENTS_NOINLINE

template<class Input,class Index> std::size_t label_2d(const Input* input,Index* output,
    std::size_t rows,std::size_t width,Input background,bool has_background,bool diagonal,bool vectorized) {
    const auto count=rows*width;
    std::unique_ptr<std::int32_t[]> storage(new std::int32_t[count+1]);
    std::unique_ptr<std::uint8_t[]> rank_storage(new std::uint8_t[count+1]);
    auto* const forest=storage.get();
    auto* const rank=rank_storage.get();
    forest[0]=0;rank[0]=0;
    auto* ids=output;
    auto* keys=input;
    for(std::size_t y=0;y<rows;++y,ids+=width,keys+=width) {
        const auto* previous_keys=y ? keys-width : nullptr;
        const auto* previous_ids=y ? ids-width : nullptr;
        for(std::size_t x=0;x<width;) {
            const auto value=keys[x];
            const auto length=equal_prefix(keys+x,width-x,value,vectorized);
            const auto end=x+length;
            if(has_background && value==background) {
                fill(ids+x,length,Index{0},vectorized);
            } else {
                const auto id=std::int32_t(ids-output+x+1);
                forest[id]=id;rank[id]=0;
                fill(ids+x,length,Index(id),vectorized);
                if(previous_keys) {
                    auto left=x-std::size_t(diagonal && x>0);
                    const auto right=end+std::size_t(diagonal && end<width);
                    while(left<right) {
                        if(previous_keys[left]!=value) {
                            ++left;
                            continue;
                        }
                        const auto previous=std::int32_t(previous_ids[left]);
                        unite(forest,rank,id,previous);
                        left+=equal_prefix(previous_ids+left,right-left,Index(previous),vectorized);
                    }
                }
            }
            x=end;
        }
    }
    return finish_label_2d(forest,output,count);
}

template<class Input,class Index>
std::size_t label_binary_2d(const Input* input,Index* output,std::size_t rows,
                            std::size_t width,Input background) {
    const auto columns=(width+1)/2;
    const auto count=((rows+1)/2)*columns;
    std::unique_ptr<std::uint8_t[]> masks(new std::uint8_t[count]);
    std::unique_ptr<std::int32_t[]> parents(new std::int32_t[count+1]);
    std::unique_ptr<std::uint8_t[]> rank_storage(new std::uint8_t[count+1]);
    auto* forest=parents.get();
    auto* rank=rank_storage.get();
    // Under 8-connectivity all foreground pixels in a 2x2 block are
    // connected. Only blocks with touching edge or corner pixels unite.
    for(std::size_t y=0;y<rows;y+=2) {
        const auto* top=input+y*width;
        const auto* bottom=y+1<rows ? top+width : nullptr;
        const auto first=(y/2)*columns;
        for(std::size_t x=0;x<width;x+=2) {
            const auto block=first+x/2;
            const auto mask=unsigned(top[x]!=background) |
                (unsigned(x+1<width && top[x+1]!=background)<<1) |
                (unsigned(bottom && bottom[x]!=background)<<2) |
                (unsigned(bottom && x+1<width && bottom[x+1]!=background)<<3);
            masks[block]=std::uint8_t(mask);
            if(!mask)continue;
            const auto id=std::int32_t(block+1);
            forest[id]=id;rank[id]=0;
            if(x && (mask&5) && (masks[block-1]&10))unite(forest,rank,id,id-1);
            if(y && (mask&3)) {
                const auto above=block-columns;
                const auto up=std::int32_t(above+1);
                if(masks[above]&12)unite(forest,rank,id,up);
                if(x && (mask&1) && (masks[above-1]&8))unite(forest,rank,id,up-1);
                if(x+2<width && (mask&2) && (masks[above+1]&4))unite(forest,rank,id,up+1);
            }
        }
    }
    return finish_label_binary_2d(masks.get(),forest,output,rows,width,columns);
}

void pack_bool_row_scalar(const std::uint8_t* row, std::uint64_t* words,
                          std::size_t width, bool invert) {
    for (std::size_t x = 0; x < width;) {
        const auto length = std::min<std::size_t>(64, width - x);
        std::uint64_t word = 0;
        for (std::size_t bit = 0; bit < length; ++bit)
            word |= std::uint64_t((row[x + bit] != 0) != invert) << bit;
        *words++ = word;
        x += length;
    }
}

template<class Index> struct BoolRun {
    Index begin, end;
};

template<class Index>
void connect_bool_rows(const BoolRun<Index>* runs, Index* parents, std::uint8_t* rank, Index* min_run,
                       Index previous, Index previous_end, Index current, Index end, Index shift, Index margin) {
    while (previous < previous_end && current < end) {
        const auto above = runs[previous];
        const auto here = runs[current];
        const auto above_end = above.end + shift;
        if (above_end + margin <= here.begin) {
            ++previous;
        } else if (here.end + margin <= above.begin + shift) {
            ++current;
        } else {
            auto a = root(parents, previous), b = root(parents, current);
            if (a != b) {
                const auto m = std::min(min_run[a], min_run[b]);
                if (rank[a] < rank[b]) std::swap(a, b);
                parents[b] = a;
                min_run[a] = m;
                if (rank[a] == rank[b]) ++rank[a];
            }
            // Equal ends can advance both: the next run in either row
            // starts at least one column past this shared end.
            previous += above_end <= here.end;
            current += here.end <= above_end;
        }
    }
}

template<class Index> struct BoolRuns {
    std::unique_ptr<BoolRun<Index>[]> runs;
    std::unique_ptr<Index[]> parents, row_starts;
    Index next;
};

template<class Index>
BoolRuns<Index> build_bool_runs(const std::uint8_t* input, const std::vector<std::size_t>& shape,
                               const RowPlan& plan, bool invert, int workers) {
    const auto rows = plan.rows, width = plan.width;
    const auto row_words = (width + 63) / 64;
    // Repack short rows instead of allocating one word per short row.
    std::unique_ptr<std::uint64_t[]> packed;
    if (width >= 32) packed = std::make_unique_for_overwrite<std::uint64_t[]>(rows * row_words);
    auto pack_row = pack_bool_row_scalar;
#ifdef SLIMCV_AVX2
    if (has_avx2()) pack_row = simd::components_pack_bool_row;
#endif
    const auto strips = std::min(rows, static_cast<std::size_t>(workers));
    const auto row_bound = [=](std::size_t strip) {
        return strip * (rows / strips) + std::min(strip, rows % strips);
    };
    std::vector<Index> strip_starts(strips + 1);
    strip_starts[0] = 1;
    detail::partition(strips, static_cast<int>(strips), [&](auto first, auto last, auto) {
        for (auto strip = first; strip < last; ++strip) {
            Index count = 0;
            const auto end = row_bound(strip + 1);
            for (auto y = row_bound(strip); y < end; ++y) {
                std::uint64_t short_row;
                auto* row = packed ? packed.get() + y * row_words : &short_row;
                pack_row(input + y * width, row, width, invert);
                std::uint64_t previous = 0;
                for (std::size_t w = 0; w < row_words; ++w) {
                    const auto bits = row[w];
                    count += static_cast<Index>(std::popcount(bits & ~((bits << 1) | previous)));
                    previous = bits >> 63;
                }
            }
            strip_starts[strip + 1] = count;
        }
    });
    for (std::size_t i = 1; i <= strips; ++i) strip_starts[i] += strip_starts[i - 1];
    const auto run_end = strip_starts.back();
    BoolRuns<Index> result{std::make_unique_for_overwrite<BoolRun<Index>[]>(run_end),
                          std::make_unique_for_overwrite<Index[]>(run_end),
                          std::make_unique_for_overwrite<Index[]>(rows + 1), run_end};
    auto dsu = std::make_unique_for_overwrite<Index[]>(run_end);
    auto rank = std::make_unique_for_overwrite<std::uint8_t[]>(run_end);
    auto min_run = std::make_unique_for_overwrite<Index[]>(run_end);
    result.row_starts[rows] = run_end;
    const auto connect_predecessors = [&](std::size_t y, Index current, Index end,
                                          std::size_t strip_start, bool seam) {
        if (current == end) return;
        const auto connect = [&](std::size_t previous, bool diagonal) {
            if ((previous < strip_start) != seam) return;
            connect_bool_rows(result.runs.get(), dsu.get(), rank.get(), min_run.get(),
                              result.row_starts[previous], result.row_starts[previous + 1], current, end,
                              static_cast<Index>((y - previous) * width), static_cast<Index>(diagonal));
        };
        if (plan.axes.size() == 1) {
            if (y) connect(y - 1, plan.neighbors.front().margin != 0);
            return;
        }
        const auto mask = available(y, shape, plan);
        for (const auto& neighbor : plan.neighbors)
            if (contains(mask, neighbor.required))
                connect(y - std::size_t(-neighbor.row_delta), neighbor.margin != 0);
    };
    detail::partition(strips, static_cast<int>(strips), [&](auto first, auto last, auto) {
        for (auto strip = first; strip < last; ++strip) {
            auto next = strip_starts[strip];
            const auto begin = row_bound(strip), end_row = row_bound(strip + 1);
            for (auto y = begin; y < end_row; ++y) {
                std::uint64_t short_row;
                const auto offset = y * width;
                if (!packed) pack_row(input + offset, &short_row, width, invert);
                const auto* row = packed ? packed.get() + y * row_words : &short_row;
                const auto current = next;
                result.row_starts[y] = current;
                for (std::size_t w = 0; w < row_words; ++w) {
                    auto bits = row[w];
                    while (bits) {
                        const auto start = std::countr_zero(bits);
                        const auto left = w * 64 + start;
                        auto end = start + std::countr_one(bits >> start);
                        while (end == 64 && w + 1 < row_words) {
                            bits = row[++w];
                            end = std::countr_one(bits);
                        }
                        result.runs[next] = {static_cast<Index>(offset + left),
                                             static_cast<Index>(offset + w * 64 + end)};
                        dsu[next] = next;
                        min_run[next] = next;
                        rank[next] = 0;
                        ++next;
                        if (end == 64) break;
                        bits &= UINT64_MAX << end;
                    }
                }
                connect_predecessors(y, current, next, begin, false);
            }
        }
    });
    // A predecessor may lie several strips back, across a plane or volume.
    for (std::size_t strip = 1; strip < strips; ++strip) {
        const auto begin = row_bound(strip);
        const auto end = begin + std::min(plan.reach, row_bound(strip + 1) - begin);
        for (auto y = begin; y < end; ++y)
            connect_predecessors(y, result.row_starts[y], result.row_starts[y + 1], begin, true);
    }
    for (Index id = 1; id < run_end; ++id)
        result.parents[id] = min_run[root(dsu.get(), id)];
    return result;
}

template<class Run>
decltype(auto) with_bool_run_index(std::size_t count, Run run) {
    if (count < static_cast<std::size_t>(UINT32_MAX)) return run(std::uint32_t{});
    return run(std::size_t{});
}

template<class Index> std::vector<Index> bool_run_sizes(BoolRuns<Index>& built) {
    std::vector<Index> sizes(built.next, 0);
    for (Index id = 1; id < built.next; ++id) {
        const auto parent = built.parents[id];
        const auto representative = parent == id ? id : built.parents[parent];
        built.parents[id] = representative;
        sizes[representative] += built.runs[id].end - built.runs[id].begin;
    }
    return sizes;
}

template<class Index, class Select, class Write>
void write_bool_runs(const BoolRuns<Index>& built, std::uint8_t* output, std::size_t rows,
                     std::size_t width, int workers, int background, Select selected, Write write) {
    detail::partition(rows, workers, [&](auto first, auto last, auto) {
        auto cursor = first * width;
        for (auto id = built.row_starts[first]; id < built.row_starts[last]; ++id) {
            if (!selected(id)) continue;
            const auto [begin, end] = built.runs[id];
            std::memset(output + cursor, background, begin - cursor);
            write(begin, end);
            cursor = end;
        }
        std::memset(output + cursor, background, last * width - cursor);
    });
}

template<class RunIndex, class Index>
std::size_t label_bool_runs(const std::uint8_t* input, Index* output, const std::vector<std::size_t>& shape,
                            const RowPlan& plan, bool invert, int workers) {
    const auto rows = plan.rows, width = plan.width;
    auto built = build_bool_runs<RunIndex>(input, shape, plan, invert, workers);
    RunIndex count = 0;
    for (RunIndex id = 1; id < built.next; ++id) {
        // Every union keeps the first C-order run as its root. A smaller
        // parent already holds the final label when this run is visited.
        const auto parent = built.parents[id];
        built.parents[id] = parent == id ? ++count : built.parents[parent];
    }
    const bool vectorized = has_avx2();
    detail::partition(rows, static_cast<int>(std::min(rows, static_cast<std::size_t>(workers))),
        [&](auto begin, auto end, auto) {
            auto cursor = begin * width;
            for (auto id = built.row_starts[begin]; id < built.row_starts[end]; ++id) {
                const auto [left, right] = built.runs[id];
                if (left != cursor) fill(output + cursor, left - cursor, Index{0}, vectorized);
                fill(output + left, right - left, Index(built.parents[id]), vectorized);
                cursor = right;
            }
            if (cursor != end * width) fill(output + cursor, end * width - cursor, Index{0}, vectorized);
        });
    return count;
}

template<class Input,class Index> std::size_t label(const Input* input,Index* output,const std::vector<std::size_t>& shape,
    Input background,int connectivity,bool has_background=true) {
    if(shape.empty() || connectivity<1 || std::size_t(connectivity)>shape.size())throw std::invalid_argument("invalid component rank or connectivity");
    const auto count=count_of(shape);if(!count)return 0;
    if(!input || !output)throw std::invalid_argument("nonnull component input/output required");
    if(count>=std::size_t(std::numeric_limits<Index>::max()))throw std::overflow_error("component index capacity exceeded");
    const bool vectorized=has_avx2();const auto workers=detail::active_workers(count);
    if(shape.size()==2 && workers==1 && count<std::size_t(std::numeric_limits<std::int32_t>::max()))
        return label_2d(input,output,shape[0],shape[1],background,has_background,connectivity==2,vectorized);
    const auto plan=row_plan(shape,connectivity);
    const auto rows=plan.rows,width=plan.width;
    struct Interval {std::size_t begin=0,end=0;};std::vector<Interval> intervals(std::size_t(workers),Interval{});
    // Only foreground run starts enter the forest. Each is initialized
    // before its first union, so background and interior slots need no fill.
    std::unique_ptr<Index[]> storage(new Index[count+1]);
    std::unique_ptr<std::uint8_t[]> rank_storage(new std::uint8_t[count+1]);
    auto* const forest=storage.get();
    auto* const rank=rank_storage.get();
    const auto is_background=[&](Input value){return has_background && value==background;};
    auto connect=[&](std::size_t row,std::size_t first,std::size_t last,Input value,Index id,
                     const Neighbor& neighbor) {
        const auto other=std::size_t(std::ptrdiff_t(row)+neighbor.row_delta);
        const auto left=first>neighbor.margin ? first-neighbor.margin : 0;
        const auto right=std::min(width,last+neighbor.margin);
        const auto* keys=input+other*width;
        const auto* previous_ids=output+other*width;
        for(auto x=left;x<right;) {
            if(keys[x]!=value) {
                ++x;
                continue;
            }
            const auto previous=previous_ids[x];
            if(previous)unite(forest,rank,id,previous);
            x+=equal_prefix(previous_ids+x,right-x,previous,vectorized);
        }
    };
    if(rows==1) {
        detail::partition(count,workers,[&](std::size_t begin,std::size_t end,std::size_t worker) {
            intervals[worker]={begin,end};auto i=begin;
            while(i<end) {
                const auto value=input[i];const auto length=equal_prefix(input+i,end-i,value,vectorized);
                if(is_background(value))fill(output+i,length,Index{0},vectorized);
                else {const auto id=Index(i+1);forest[std::size_t(id)]=id;rank[std::size_t(id)]=0;fill(output+i,length,id,vectorized);}
                i+=length;
            }
        });
        for(const auto& interval:intervals)
            if(interval.begin && interval.begin<interval.end && !is_background(input[interval.begin]) && input[interval.begin]==input[interval.begin-1])
                unite(forest,rank,output[interval.begin],output[interval.begin-1]);
    } else {
    // Whole rows belong to one worker. Local union operations never touch
    // another worker's roots; all cross-tile equivalences wait for the join.
    detail::partition(rows,workers,[&](std::size_t begin,std::size_t end,std::size_t worker) {
        intervals[worker]={begin,end};
        for(auto row=begin;row<end;++row) {
            const auto mask=available(row,shape,plan);
            // All runs in this row share the same predecessor rows.
            std::array<const Neighbor*,13> nearby;
            std::size_t nearby_count=0;
            const bool small_plan=plan.neighbors.size()<=nearby.size();
            const auto precedes=[&](const Neighbor& neighbor) {
                return contains(mask,neighbor.required) &&
                    std::ptrdiff_t(row)+neighbor.row_delta>=std::ptrdiff_t(begin);
            };
            if(small_plan)for(const auto& neighbor:plan.neighbors)
                if(precedes(neighbor))nearby[nearby_count++]=&neighbor;
            std::size_t x=0;
            while(x<width) {
                const auto value=input[row*width+x];const auto length=equal_prefix(input+row*width+x,width-x,value,vectorized);
                if(is_background(value))fill(output+row*width+x,length,Index{0},vectorized);
                else {
                    const auto id=Index(row*width+x+1);forest[std::size_t(id)]=id;rank[std::size_t(id)]=0;
                    fill(output+row*width+x,length,id,vectorized);
                    if(small_plan) {
                        for(std::size_t j=0;j<nearby_count;++j)connect(row,x,x+length,value,id,*nearby[j]);
                    } else {
                        for(const auto& neighbor:plan.neighbors)
                            if(precedes(neighbor))connect(row,x,x+length,value,id,neighbor);
                    }
                }
                x+=length;
            }
        }
    });
    for(const auto& interval:intervals)if(interval.begin) {
        // Only rows whose backward neighborhood crosses this tile's start
        // participate. Reconciliation is serial and cannot race local unions.
        for(const auto& neighbor:plan.neighbors) {
            const auto end=std::min(interval.end,interval.begin+std::size_t(-neighbor.row_delta));
            for(auto row=interval.begin;row<end;++row) {
                const auto mask=available(row,shape,plan);if(!contains(mask,neighbor.required))continue;
                std::size_t x=0;
                while(x<width) {
                    const auto value=input[row*width+x];const auto length=equal_prefix(input+row*width+x,width-x,value,vectorized);
                    if(!is_background(value))connect(row,x,x+length,value,output[row*width+x],neighbor);
                    x+=length;
                }
            }
        }
    }
    }
    return finish_label_runs(forest,output,count,vectorized);
}
}
ComponentsConversionInfo components_prepare_index_into(const ComponentsView& view,std::intptr_t* output) {
    if(view.shape.size()!=view.strides.size())throw std::invalid_argument("one component stride per dimension required");
    const auto count=count_of(view.shape);if(!count)return {};
    if(!view.data || !output)throw std::invalid_argument("nonnull component preparation storage required");
    if(view.half)return prepare<std::uint16_t,true>(view,output,count);
    switch(view.type) {
        #define PREP(tag,T) case PixelType::tag:return prepare<T>(view,output,count);
        PREP(uint8,std::uint8_t) PREP(int8,std::int8_t) PREP(uint16,std::uint16_t) PREP(int16,std::int16_t)
        PREP(uint32,std::uint32_t) PREP(int32,std::int32_t) PREP(uint64,std::uint64_t) PREP(int64,std::int64_t)
        PREP(float32,float) PREP(float64,double)
        #undef PREP
        default:throw std::invalid_argument("real non-boolean component input required");
    }
}
void components_prepare_bool_into(const ComponentsView& view,std::uint8_t* output) {
    if(view.type!=PixelType::boolean || view.half || view.shape.size()!=view.strides.size())throw std::invalid_argument("boolean component input required");
    const auto count=count_of(view.shape);if(!count)return;
    if(!view.data || !output)throw std::invalid_argument("nonnull component preparation storage required");
    const auto workers=detail::active_workers(count);
    std::vector<std::size_t> cstrides(view.shape.size());std::size_t stride=1;
#ifdef SLIMCV_AVX2
    bool contiguous=true;
#endif
    for(auto axis=view.shape.size();axis-->0;) {
        cstrides[axis]=stride;
#ifdef SLIMCV_AVX2
        if(view.shape[axis]>1 && view.strides[axis]!=std::ptrdiff_t(stride))contiguous=false;
#endif
        stride*=view.shape[axis];
    }
    std::vector<std::vector<std::size_t>> coordinates(std::size_t(workers),std::vector<std::size_t>(view.shape.size()));
    detail::partition(count,workers,[&](std::size_t begin,std::size_t end,std::size_t id) {
#ifdef SLIMCV_AVX2
        if(contiguous && has_avx2())begin+=simd::components_prepare_bool(static_cast<const std::uint8_t*>(view.data)+begin,output+begin,end-begin);
#endif
        auto& position=coordinates[id];std::ptrdiff_t offset=0;
        for(std::size_t axis=0;axis<view.shape.size();++axis){position[axis]=(begin/cstrides[axis])%view.shape[axis];offset+=std::ptrdiff_t(position[axis])*view.strides[axis];}
        for(auto i=begin;i<end;++i) {
            output[i]=*(static_cast<const std::uint8_t*>(view.data)+offset)!=0;
            for(auto axis=view.shape.size();axis-->0;) {
                if(position[axis]+1<view.shape[axis]){++position[axis];offset+=view.strides[axis];break;}
                offset-=std::ptrdiff_t(view.shape[axis]-1)*view.strides[axis];position[axis]=0;
            }
        }
    });
}
std::size_t components_label_index_into(const std::intptr_t* input,std::intptr_t* output,const std::vector<std::size_t>& shape,std::intptr_t background,int connectivity) {
    if(shape.empty() || shape.size()>4)throw std::invalid_argument("non-boolean component rank must be 1-4");
    return label(input,output,shape,background,connectivity);
}
namespace {
template<class T> std::size_t label_dense_integer(const void* input,std::intptr_t* output,
    const std::vector<std::size_t>& shape,std::int64_t background,int connectivity) {
    const auto key=static_cast<T>(background);
    // Compare full-width keys even on wasm32, while preserving the signed
    // index interpretation of unsigned pointer-sized backgrounds.
    const bool has_background=static_cast<std::int64_t>(key)==background ||
        (sizeof(T)==sizeof(std::intptr_t) && static_cast<std::intptr_t>(key)==background);
    const auto* source=static_cast<const T*>(input);
    if(background==0 && shape.size()==2 && connectivity==2) {
        const auto count=count_of(shape);
        if(count && source && output && count<std::size_t(INT32_MAX) && detail::active_workers(count)==1 &&
           std::all_of(source,source+count,[](T value){return value==0 || value==1;}))
            return label_binary_2d(source,output,shape[0],shape[1],T{0});
    }
    return label(source,output,shape,key,connectivity,has_background);
}
}
std::size_t components_label_dense_integer_into(const void* input,std::intptr_t* output,
    const std::vector<std::size_t>& shape,std::int64_t background,int connectivity,PixelType type) {
    if(shape.empty() || shape.size()>4)throw std::invalid_argument("non-boolean component rank must be 1-4");
    switch(type) {
        #define LABEL(tag,T) case PixelType::tag: \
            return label_dense_integer<T>(input,output,shape,background,connectivity);
        LABEL(int8,std::int8_t) LABEL(uint8,std::uint8_t)
        LABEL(int16,std::int16_t) LABEL(uint16,std::uint16_t)
        LABEL(int32,std::int32_t) LABEL(uint32,std::uint32_t)
        LABEL(int64,std::int64_t) LABEL(uint64,std::uint64_t)
        #undef LABEL
        default:break;
    }
    throw std::invalid_argument("unsupported dense component input dtype");
}
namespace {
template<class F> decltype(auto) integer_width(std::size_t bytes,F visit) {
    switch(bytes) {
        case 1:return visit(std::uint8_t{});
        case 2:return visit(std::uint16_t{});
        case 4:return visit(std::uint32_t{});
        case 8:return visit(std::uint64_t{});
        default:throw std::invalid_argument("unsupported component integer width");
    }
}
}

bool components_canonical_bool(const std::uint8_t* input,std::size_t count) {
    std::size_t i=0;
#ifdef SLIMCV_AVX2
    if(count>=32 && has_avx2())i=simd::components_canonical_bool_prefix(input,count);
#endif
    for(;i<count;++i)if(input[i]>1)return false;
    return true;
}

namespace {
std::size_t label_bool(const std::uint8_t* input, void* output, bool wide,
                       const std::vector<std::size_t>& shape, std::uint8_t background,
                       int connectivity, bool dense) {
    if (background > 1) throw std::invalid_argument("boolean component background must be 0 or 1");
    if (!shape.empty() && shape.size() <= 4 &&
        connectivity >= 1 && static_cast<std::size_t>(connectivity) <= shape.size()) {
        const auto count = count_of(shape);
        if (count && (wide || count < std::size_t(INT32_MAX))) {
            if (!input || !output) throw std::invalid_argument("nonnull component input/output required");
            // Prepared keys are normally canonical. Preserve literal byte
            // comparisons for callers that supply other prepared keys.
            if (dense || components_canonical_bool(input, count)) {
                const auto plan = row_plan(shape, connectivity);
                const auto workers = detail::active_workers(count);
                return with_bool_run_index(count,[&](auto word) {
                    using RunIndex=decltype(word);
                    if (wide) return label_bool_runs<RunIndex>(input, static_cast<std::intptr_t*>(output),
                        shape, plan, background == 1, workers);
                    return label_bool_runs<RunIndex>(input, static_cast<std::int32_t*>(output),
                        shape, plan, background == 1, workers);
                });
            }
        }
    }
    if (wide) return label(input, static_cast<std::intptr_t*>(output), shape, background, connectivity);
    return label(input, static_cast<std::int32_t*>(output), shape, background, connectivity);
}
}

std::size_t components_label_bool_into(const std::uint8_t* input, void* output, bool wide,
    const std::vector<std::size_t>& shape, std::uint8_t background, int connectivity) {
    return label_bool(input, output, wide, shape, background, connectivity, false);
}

std::size_t components_label_dense_bool(const std::uint8_t* input, void* output, bool wide,
    const std::vector<std::size_t>& shape, std::uint8_t background, int connectivity) {
    return label_bool(input, output, wide, shape, background, connectivity, true);
}

namespace {
template<class Float,class Word> std::size_t float_prefix(const Float* input,std::size_t count,
    const Word one,PixelType type,bool binary) {
    std::size_t i=0;
#ifdef SLIMCV_AVX2
    if(has_avx2())i=simd::components_float_prefix(input,count,type,binary);
#else
    (void)type;
#endif
    constexpr Word sign=Word{1}<<(sizeof(Word)*8-1);
    for(;i<count;++i) {
        const auto bits=read<Word>(reinterpret_cast<const char*>(input+i),false);
        const auto magnitude=bits&~sign;
        if(binary ? magnitude!=0 && bits!=one : magnitude>=one)break;
    }
    return i;
}
}

bool components_label_dense_float(const void* input,std::intptr_t* output,
    const std::vector<std::size_t>& shape,PixelType type,std::size_t& number) {
    const auto count=count_of(shape);
    if(!count || count>=std::size_t(INT32_MAX) || detail::active_workers(count)!=1)return false;
    if(type==PixelType::float32) {
        const auto* source=static_cast<const float*>(input);
        if(float_prefix(source,count,std::uint32_t{0x3f800000},type,true)!=count)return false;
        number=label_binary_2d(source,output,shape[0],shape[1],0.0f);
    } else {
        const auto* source=static_cast<const double*>(input);
        if(float_prefix(source,count,std::uint64_t{0x3ff0000000000000ULL},type,true)!=count)return false;
        number=label_binary_2d(source,output,shape[0],shape[1],0.0);
    }
    return true;
}

namespace {
std::uint64_t hash_relabel_key(std::uint64_t x) {
    x ^= x >> 30;
    x *= UINT64_C(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x *= UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31);
}
}

// Binding-only kernels. The binding admits native C-order arrays and allocates
// disjoint outputs with the public API's dtype and shape.
std::vector<std::uint64_t> components_relabel_sequential_fast(const void* input,std::size_t count,
    std::size_t bytes,bool signed_input,std::unordered_map<std::uint64_t,std::uint64_t>& mapping) {
    (void)mapping;
    std::vector<std::uint64_t> keys;
    if(bytes==1) {
        std::array<std::uint8_t,256> present{};
        const auto* source=static_cast<const std::uint8_t*>(input);
        for(std::size_t i=0;i<count;++i)present[source[i]]=1;
        const std::size_t limit=signed_input ? 128 : 256;
        for(std::size_t key=limit;key<present.size();++key)if(present[key])return {};
        for(std::size_t key=0;key<limit;++key)if(present[key])keys.push_back(key);
        return keys;
    }
    if(bytes==2) {
        std::vector<std::uint8_t> present(65536,0);
        const auto* source=static_cast<const char*>(input);
        if(signed_input) {
            for(std::size_t i=0;i<count;++i) {
                const auto key=read<std::uint16_t>(source+i*2,false);
                if(key>32767u)return {};
                present[key]=1;
            }
            for(std::size_t key=0;key<32768;++key)if(present[key])keys.push_back(key);
        } else {
            for(std::size_t i=0;i<count;++i)present[read<std::uint16_t>(source+i*2,false)]=1;
            for(std::size_t key=0;key<65536;++key)if(present[key])keys.push_back(key);
        }
        return keys;
    }
    const bool admitted=integer_width(bytes,[&](auto tag) {
        using T=decltype(tag);
        const auto* source=static_cast<const char*>(input);
        T max_key=0;
        for(std::size_t i=0;i<count;++i) {
            const auto key=read<T>(source+i*sizeof(T),false);
            if(signed_input && key>T(std::numeric_limits<std::make_signed_t<T>>::max()))return false;
            if(key>max_key)max_key=key;
        }
        if(std::uint64_t(max_key)<=16u*1024u*1024u && std::uint64_t(max_key)<=std::uint64_t(count)*4u+65536u) {
            std::vector<std::uint8_t> present(std::size_t(max_key)+1,0);
            if(count) {
                auto last=read<T>(source,false);
                present[std::size_t(last)]=1;
                for(std::size_t i=1;i<count;++i) {
                    const auto key=read<T>(source+i*sizeof(T),false);
                    if(key!=last) {
                        last=key;
                        present[std::size_t(key)]=1;
                    }
                }
            }
            for(std::size_t k=0;k<present.size();++k)if(present[k])keys.push_back(k);
            return true;
        }
        constexpr std::uint64_t empty=UINT64_MAX;
        std::size_t cap=64;
        std::vector<std::uint64_t> table(cap,empty);
        std::size_t used=0;
        bool has_empty=false;
        const auto insert=[&](std::uint64_t key) {
            if(key==empty) {
                if(!has_empty){has_empty=true;keys.push_back(key);}
                return;
            }
            if((used+1)*2>cap) {
                const auto new_cap=cap*2;
                std::vector<std::uint64_t> next_table(new_cap,empty);
                const auto mask=new_cap-1;
                for(const auto existing:table) {
                    if(existing==empty)continue;
                    auto slot=std::size_t(hash_relabel_key(existing))&mask;
                    while(next_table[slot]!=empty)slot=(slot+1)&mask;
                    next_table[slot]=existing;
                }
                table.swap(next_table);
                cap=new_cap;
            }
            const auto mask=cap-1;
            auto slot=std::size_t(hash_relabel_key(key))&mask;
            while(true) {
                if(table[slot]==key)return;
                if(table[slot]==empty) {
                    table[slot]=key;
                    ++used;
                    keys.push_back(key);
                    return;
                }
                slot=(slot+1)&mask;
            }
        };
        if(count) {
            auto last=read<T>(source,false);
            insert(std::uint64_t(last));
            for(std::size_t i=1;i<count;++i) {
                const auto key=read<T>(source+i*sizeof(T),false);
                if(key!=last) {
                    last=key;
                    insert(std::uint64_t(key));
                }
            }
        }
        std::sort(keys.begin(),keys.end());
        return true;
    });
    if(!admitted)return {};
    return keys;
}

void components_relabel_write_fast(const void* input,std::size_t count,std::size_t bytes,
    const std::vector<std::uint64_t>& keys,std::uint64_t offset,
    std::unordered_map<std::uint64_t,std::uint64_t>& mapping,void* old_keys,
    void* new_values,void* output,std::size_t output_bytes) {
    (void)mapping;
    integer_width(bytes,[&](auto input_tag) {
        using Input=decltype(input_tag);
        const auto* source=static_cast<const char*>(input);
        auto* old=static_cast<char*>(old_keys);
        integer_width(output_bytes,[&](auto output_tag) {
            using Output=decltype(output_tag);
            auto* values=static_cast<char*>(new_values);
            auto* result=static_cast<char*>(output);
            if constexpr(sizeof(Input)==1) {
                std::array<Output,256> lookup{};
                for(std::size_t k=0;k<keys.size();++k) {
                    const auto key=Input(keys[k]);
                    const auto value=key ? Output(offset++) : Output{0};
                    lookup[key]=value;
                    old[k]=static_cast<char>(key);
                    std::memcpy(values+k*sizeof(Output),&value,sizeof(Output));
                }
                const auto* keys_in=static_cast<const std::uint8_t*>(input);
                detail::partition(count,detail::active_workers(count),[&](auto begin,auto end,auto) {
                    for(auto i=begin;i<end;++i) {
                        const auto value=lookup[keys_in[i]];
                        std::memcpy(result+i*sizeof(Output),&value,sizeof(Output));
                    }
                });
            } else if constexpr(sizeof(Input)==2) {
                std::vector<Output> lookup(65536,Output{0});
                for(std::size_t k=0;k<keys.size();++k) {
                    const auto key=Input(keys[k]);
                    const auto value=key ? Output(offset++) : Output{0};
                    lookup[key]=value;
                    std::memcpy(old+k*sizeof(Input),&key,sizeof(Input));
                    std::memcpy(values+k*sizeof(Output),&value,sizeof(Output));
                }
                detail::partition(count,detail::active_workers(count),[&](auto begin,auto end,auto) {
                    for(auto i=begin;i<end;++i) {
                        const auto value=lookup[read<Input>(source+i*sizeof(Input),false)];
                        std::memcpy(result+i*sizeof(Output),&value,sizeof(Output));
                    }
                });
            } else if(!keys.empty() && keys.back()<=16u*1024u*1024u && keys.back()<=std::uint64_t(count)*4u+65536u) {
                std::vector<Output> lookup(std::size_t(keys.back())+1,Output{0});
                for(std::size_t k=0;k<keys.size();++k) {
                    const auto key=keys[k];
                    const auto value=key ? Output(offset++) : Output{0};
                    lookup[std::size_t(key)]=value;
                    const auto old_value=Input(key);
                    std::memcpy(old+k*sizeof(Input),&old_value,sizeof(Input));
                    std::memcpy(values+k*sizeof(Output),&value,sizeof(Output));
                }
                const auto lut_size=lookup.size();
                detail::partition(count,detail::active_workers(count),[&](auto begin,auto end,auto) {
                    if(begin>=end)return;
                    auto last_key=read<Input>(source+begin*sizeof(Input),false);
                    auto last_val=std::uint64_t(last_key)<lut_size ? lookup[std::size_t(last_key)] : Output{0};
                    std::memcpy(result+begin*sizeof(Output),&last_val,sizeof(Output));
                    for(auto i=begin+1;i<end;++i) {
                        const auto key=read<Input>(source+i*sizeof(Input),false);
                        if(key!=last_key) {
                            last_key=key;
                            last_val=std::uint64_t(key)<lut_size ? lookup[std::size_t(key)] : Output{0};
                        }
                        std::memcpy(result+i*sizeof(Output),&last_val,sizeof(Output));
                    }
                });
            } else {
                constexpr std::uint64_t empty=UINT64_MAX;
                const auto cap=std::bit_ceil(std::max<std::size_t>(64,keys.size()*2+1));
            const auto mask=cap-1;
            struct Slot {std::uint64_t key; Output val;};
            std::vector<Slot> table(cap,Slot{empty,Output{0}});
            bool has_empty=false;
            Output empty_val{0};
            for(std::size_t k=0;k<keys.size();++k) {
                const auto key=keys[k];
                const auto new_value=key ? Output(offset++) : Output{0};
                const auto old_value=Input(key);
                std::memcpy(old+k*sizeof(Input),&old_value,sizeof(Input));
                std::memcpy(values+k*sizeof(Output),&new_value,sizeof(Output));
                if(key==empty) {
                    has_empty=true;
                    empty_val=new_value;
                } else {
                    auto slot=std::size_t(hash_relabel_key(key))&mask;
                    while(table[slot].key!=empty)slot=(slot+1)&mask;
                    table[slot]={key,new_value};
                }
            }
            const auto find_val=[&](std::uint64_t key) -> Output {
                if(key==empty)return has_empty ? empty_val : Output{0};
                auto slot=std::size_t(hash_relabel_key(key))&mask;
                while(true) {
                    if(table[slot].key==key)return table[slot].val;
                    if(table[slot].key==empty)return Output{0};
                    slot=(slot+1)&mask;
                }
            };
            detail::partition(count,detail::active_workers(count),[&](auto begin,auto end,auto) {
                if(begin>=end)return;
                auto last_key=read<Input>(source+begin*sizeof(Input),false);
                auto last_val=find_val(std::uint64_t(last_key));
                std::memcpy(result+begin*sizeof(Output),&last_val,sizeof(Output));
                for(auto i=begin+1;i<end;++i) {
                    const auto key=read<Input>(source+i*sizeof(Input),false);
                    if(key!=last_key) {
                        last_key=key;
                        last_val=find_val(std::uint64_t(key));
                    }
                    std::memcpy(result+i*sizeof(Output),&last_val,sizeof(Output));
                }
            });
            }
        });
    });
}

namespace {
template<class Word,class Key>
void clear_border_runs(const void* input,void* output,std::size_t rows,std::size_t width,
                       std::size_t border,const Key& key) {
    const auto count=rows*width;
    if(border>=rows || border>=width || border>=rows-border || border>=width-border) {
        std::memset(output,0,count*sizeof(Word));
        return;
    }
    std::memcpy(output,input,count*sizeof(Word));
    auto* words=static_cast<char*>(output);
    const auto present=[&](std::size_t i){return read<Word>(words+i*sizeof(Word),false)!=0;};
    // A cleared nonzero key always has a zero output word. Background
    // belongs to a single label even when its pixels are disconnected.
    struct Run {std::size_t row,left,right;};
    std::vector<Run> pending;
    bool clear_background=false;
    const auto seed=[&](std::size_t row,std::size_t col) {
        const auto value=key(row*width+col);
        if(!value) {
            clear_background=true;
            return;
        }
        if(!present(row*width+col))return;
        const auto enqueue=[&](std::size_t y,std::size_t x) {
            const auto base=y*width;
            const auto matches=[&](std::size_t i){return present(base+i) && key(base+i)==value;};
            auto left=x,right=x+1;
            while(left && matches(left-1))--left;
            while(right<width && matches(right))++right;
            std::memset(words+(base+left)*sizeof(Word),0,(right-left)*sizeof(Word));
            pending.push_back({y,left,right});
            return right;
        };
        enqueue(row,col);
        while(!pending.empty()) {
            const auto run=pending.back();
            pending.pop_back();
            const auto left=run.left-std::size_t(run.left>0);
            const auto right=run.right+std::size_t(run.right<width);
            const auto scan=[&](std::size_t y) {
                const auto base=y*width;
                for(auto x=left;x<right;) {
                    if(present(base+x) && key(base+x)==value)x=enqueue(y,x);
                    else ++x;
                }
            };
            if(run.row)scan(run.row-1);
            if(run.row+1<rows)scan(run.row+1);
        }
    };
    for(std::size_t y=0;y<rows;++y) {
        if(y<border || y>=rows-border) {
            for(std::size_t x=0;x<width;++x)seed(y,x);
        } else {
            for(std::size_t x=0;x<border;++x) {
                seed(y,x);
                seed(y,width-1-x);
            }
        }
    }
    if constexpr(!std::is_unsigned_v<std::invoke_result_t<Key,std::size_t>>) {
        if(clear_background)
            for(std::size_t i=0;i<count;++i)if(!key(i))std::memset(words+i*sizeof(Word),0,sizeof(Word));
    }
}

template<class Float,class Word>
bool clear_border_float(const ComponentsView& view,void* output,std::size_t count,std::size_t border) {
    const auto* input=static_cast<const Float*>(view.data);
    // All values truncate to the same background label in this case.
    constexpr Word one=[] {
        if constexpr(sizeof(Word)==4)return Word{0x3f800000u};
        else return Word{0x3ff0000000000000ULL};
    }();
    const auto prefix=float_prefix(input,count,one,view.type,false);
    if(prefix==count) {
        std::memset(output,0,count*sizeof(Float));
        return true;
    }
    std::unique_ptr<std::intptr_t[]> keys(new std::intptr_t[count]);
    std::fill_n(keys.get(),prefix,0);
    std::size_t i=prefix;
#ifdef SLIMCV_AVX2
    if(has_avx2())i+=simd::components_prepare_index(input+i,keys.get()+i,count-i,view.type,false);
#endif
    for(;i<count;++i) {
        bool invalid=false;
        keys[i]=index_value(input[i],invalid);
        if(invalid)return false; // Compatibility path observes NumPy's cast policy.
    }
    clear_border_runs<Word>(view.data,output,
        view.shape[0],view.shape[1],border,[&](std::size_t j){return keys[j];});
    return true;
}
}

bool components_clear_border_fast(const ComponentsView& view,void* output,
    std::size_t bytes,std::size_t border) {
    if(view.type==PixelType::float32)
        return clear_border_float<float,std::uint32_t>(view,output,count_of(view.shape),border);
    if(view.type==PixelType::float64)
        return clear_border_float<double,std::uint64_t>(view,output,count_of(view.shape),border);
    integer_width(bytes,[&](auto tag) {
        using T=decltype(tag);
        const auto* input=static_cast<const T*>(view.data);
        if(view.type==PixelType::boolean)
            clear_border_runs<T>(input,output,view.shape[0],view.shape[1],border,
                [&](std::size_t i){return unsigned(input[i]!=0);});
        else
            clear_border_runs<T>(input,output,view.shape[0],view.shape[1],border,
                [&](std::size_t i){return input[i];});
    });
    return true;
}

void components_filter_bool_into(const std::uint8_t* input, std::uint8_t* output,
    const std::vector<std::size_t>& shape, bool holes, double threshold, int connectivity) {
    const auto count = count_of(shape);
    if (!count) return;
    if (!input || !output) throw std::invalid_argument("nonnull component input/output required");
    if (!(threshold >= 1)) {
        if (holes) {
            for (std::size_t i = 0; i < count; ++i) output[i] = input[i] != 0;
        } else if (input != output) {
            std::memcpy(output, input, count);
        }
        return;
    }
    if (threshold >= double(count) || connectivity == 0) {
        std::memset(output, holes, count);
        return;
    }
    if (connectivity < 1 || std::size_t(connectivity) > shape.size())
        throw std::invalid_argument("invalid component rank or connectivity");

    const auto plan = row_plan(shape, connectivity);
    const auto workers = static_cast<int>(std::min(plan.rows, std::size_t(detail::active_workers(count))));
    with_bool_run_index(count, [&](auto word) {
        // All source runs are recorded before any output writes. Inverting
        // foreground at pack time also avoids allocating a complement.
        auto built = build_bool_runs<decltype(word)>(input, shape, plan, holes, workers);
        const auto sizes = bool_run_sizes(built);
        write_bool_runs(built, output, plan.rows, plan.width, workers, holes,
            [&](auto id) { return double(sizes[built.parents[id]]) > threshold; },
            [&](auto begin, auto end) {
                if (holes) std::memset(output + begin, 0, end - begin);
                else if (input != output) std::memcpy(output + begin, input + begin, end - begin);
            });
    });
}

bool components_remove_small_objects_fast(const ComponentsView& view,void* output,
    std::size_t bytes,double threshold,int connectivity) {
    if(view.type==PixelType::boolean) {
        components_filter_bool_into(static_cast<const std::uint8_t*>(view.data),
            static_cast<std::uint8_t*>(output),view.shape,false,threshold,connectivity);
        return false;
    }
    const auto count=count_of(view.shape);
    if(!count)return false;
    if(threshold==0) {
        std::memcpy(output,view.data,count*bytes);
        return false;
    }
    const bool signed_input=view.type==PixelType::int8 || view.type==PixelType::int16 ||
                            view.type==PixelType::int32 || view.type==PixelType::int64;
    const auto negative=[] {
        throw std::invalid_argument("Negative value labels are not supported. Try relabeling the input with `scipy.ndimage.label` or `skimage.morphology.label`.");
    };
    return integer_width(bytes,[&](auto tag) {
        using T=decltype(tag);
        const auto* keys=static_cast<const T*>(view.data);
        auto* target=static_cast<T*>(output);
        if constexpr(sizeof(T)==1) {
            std::array<std::size_t,256> sizes{};
            for(std::size_t i=0;i<count;++i)++sizes[keys[i]];
            if(signed_input && std::any_of(sizes.begin()+128,sizes.end(),[](auto n){return n!=0;}))
                negative();
            std::array<T,256> lookup{};
            for(std::size_t i=1;i<sizes.size();++i)if(!(double(sizes[i])<=threshold))lookup[i]=T(i);
            for(std::size_t i=0;i<count;++i)target[i]=lookup[keys[i]];
            return sizes[1] && sizes[0]+sizes[1]==count;
        } else {
            const auto maximum=*std::max_element(keys,keys+count);
            if(signed_input && maximum>T(std::numeric_limits<std::make_signed_t<T>>::max()))negative();
            if(maximum<=16*1024*1024 && maximum<=count+1024) {
                std::vector<std::size_t> sizes(std::size_t(maximum)+1);
                for(std::size_t i=0;i<count;++i)++sizes[keys[i]];
                for(std::size_t i=0;i<count;++i)
                    target[i]=double(sizes[keys[i]])<=threshold ? T{0} : keys[i];
            } else {
                std::unordered_map<T,std::size_t> sizes;
                for(std::size_t i=0;i<count;++i)++sizes[keys[i]];
                for(std::size_t i=0;i<count;++i)
                    target[i]=double(sizes.at(keys[i]))<=threshold ? T{0} : keys[i];
            }
            return maximum==1;
        }
    });
}

}
