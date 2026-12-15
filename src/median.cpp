#include "slimcv/median.hpp"
#include "border_index.hpp"
#include "execution.hpp"
#include "simd.hpp"
#include "median_ties.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <utility>
namespace slimcv { namespace {
std::size_t product(const std::vector<std::size_t>& shape) {
    std::size_t n=1;const auto limit=std::size_t(std::numeric_limits<std::ptrdiff_t>::max())/sizeof(double);
    for(auto d:shape){if(d>limit || (d && n>limit/d))throw std::overflow_error("median dimensions overflow");n*=d;}return n;
}
std::vector<std::size_t> pitches(const std::vector<std::size_t>& shape) {
    std::vector<std::size_t> p(shape.size(),1);for(auto d=shape.size();d-->1;)p[d-1]=p[d]*shape[d];return p;
}
std::int32_t truncate32(double x) {
    return x>=-2147483648. && x<2147483648. ? std::int32_t(x) : std::numeric_limits<std::int32_t>::min();
}
std::int64_t truncate64(double x) {
    return x>=-9223372036854775808. && x<9223372036854775808. ? std::int64_t(x) : std::numeric_limits<std::int64_t>::min();
}
template<class T> T cast(double x) {
    if constexpr(std::is_floating_point_v<T>)return T(x);
    else {
        using U=std::make_unsigned_t<T>;U bits;
        if constexpr(sizeof(T)<4)bits=U(std::uint32_t(truncate32(x)));
        else if constexpr(sizeof(T)==4 && std::is_signed_v<T>)bits=U(truncate32(x));
        else if constexpr(sizeof(T)==4)bits=U(truncate64(x));
        else if constexpr(std::is_signed_v<T>)bits=U(truncate64(x));
        else bits=x>=9223372036854775808. ? U(truncate64(x-9223372036854775808.))+U(1ULL<<63) : U(truncate64(x));
        T result;std::memcpy(&result,&bits,sizeof(T));return result;
    }
}
template<class T> void save(void* output,std::size_t i,double value) {
    if constexpr(std::is_unsigned_v<T>)static_cast<T*>(output)[i]=value>-1 ? cast<T>(value) : T(T(0)-cast<T>(-value));
    else static_cast<T*>(output)[i]=cast<T>(value);
}
void write(void* output,std::size_t i,double value,PixelType type) {
    switch(type){
#define SAVE(tag,T) case PixelType::tag:save<T>(output,i,value);return;
    SAVE(boolean,std::uint8_t) SAVE(uint8,std::uint8_t) SAVE(int8,std::int8_t)
    SAVE(uint16,std::uint16_t) SAVE(int16,std::int16_t) SAVE(uint32,std::uint32_t) SAVE(int32,std::int32_t)
    SAVE(uint64,std::uint64_t) SAVE(int64,std::int64_t) SAVE(float32,float) SAVE(float64,double)
#undef SAVE
    }
}
template<class T> void heapsort_range(T* values,std::ptrdiff_t low,std::ptrdiff_t high) {
    const std::size_t n=std::size_t(high-low+1);
    T* base=values+low;
    auto sift=[&](std::size_t root,std::size_t end) {
        while(2*root+1<end) {
            std::size_t child=2*root+1;
            if(child+1<end && base[child]<base[child+1])++child;
            if(!(base[root]<base[child]))break;
            std::swap(base[root],base[child]);
            root=child;
        }
    };
    for(std::size_t start=n/2;start-->0;)sift(start,n);
    for(std::size_t end=n;end>1;--end){std::swap(base[0],base[end-1]);sift(0,end-1);}
}

template<class T> T select(T* values,std::size_t count,std::size_t rank,bool exact_hoare) {
    if(!exact_hoare) {
        std::nth_element(values,values+std::ptrdiff_t(rank),values+std::ptrdiff_t(count));
        return values[rank];
    }
    if(count<=64) {
        // Hoare's first-pivot partition preserves the comparison/tie order used
        // by SciPy's N-D selector on small footprints with NaN or -0.0.
        std::ptrdiff_t low=0,high=std::ptrdiff_t(count)-1;
        while(low<high){const auto pivot=values[low];auto left=low-1,right=high+1;
            for(;;){do --right;while(values[right]>pivot);do ++left;while(values[left]<pivot);
                if(left>=right)break;
                std::swap(values[left],values[right]);}
            if(rank<=std::size_t(right))high=right;else low=right+1;
        }return values[rank];
    }
    std::ptrdiff_t low=0,high=std::ptrdiff_t(count)-1;
    std::size_t depth_limit=2*std::bit_width(count);
    while(low<high) {
        if(depth_limit==0) {
            heapsort_range(values,low,high);
            return values[rank];
        }
        --depth_limit;
        const auto mid=low+(high-low)/2;
        if(values[mid]<values[low])std::swap(values[mid],values[low]);
        if(values[high]<values[low])std::swap(values[high],values[low]);
        if(values[high]<values[mid])std::swap(values[high],values[mid]);
        const auto pivot=values[mid];
        auto left=low-1,right=high+1;
        for(;;) {
            do --right;while(values[right]>pivot);
            do ++left;while(values[left]<pivot);
            if(left>=right)break;
            std::swap(values[left],values[right]);
        }
        if(rank<=std::size_t(right))high=right;else low=right+1;
    }
    return values[rank];
}
template<class T> class RankWindow {
    using Index=std::uint32_t;
    std::vector<T> values;
    std::vector<Index> lower,upper;
    std::vector<std::int32_t> position;
    bool better(Index a,Index b,bool maximum) const {
        return maximum ? values[a]>values[b] : values[a]<values[b];
    }
    void repair(std::vector<Index>& heap,Index i,bool maximum) {
        const auto length=Index(heap.size());
        const auto item=heap[i];
        // Keep the changed item in a register. Each hop moves one heap entry
        // and updates its location; the replacement is stored only once.
        const auto move=[&](Index from){
            heap[i]=heap[from];
            position[heap[i]]=maximum ? -std::int32_t(i)-1 : std::int32_t(i)+1;
            i=from;
        };
        if(i && better(item,heap[(i-1)/2],maximum)) {
            do {const auto parent=(i-1)/2;if(!better(item,heap[parent],maximum))break;move(parent);}while(i);
        } else {
            while(2*i+1<length){auto child=2*i+1;
                if(child+1<length && better(heap[child+1],heap[child],maximum))++child;
                if(!better(heap[child],item,maximum))break;
                move(child);
            }
        }
        heap[i]=item;
        position[item]=maximum ? -std::int32_t(i)-1 : std::int32_t(i)+1;
    }
public:
    template<class Load> RankWindow(std::size_t count,std::size_t rank,Load load):values(count),position(count) {
        for(std::size_t i=0;i<count;++i)values[i]=load(i);
        std::vector<Index> indices(count);std::iota(indices.begin(),indices.end(),Index(0));
        std::nth_element(indices.begin(),indices.begin()+rank,indices.end(),[&](auto a,auto b){return values[a]<values[b];});
        lower.assign(indices.begin(),indices.begin()+rank+1);upper.assign(indices.begin()+rank+1,indices.end());
        std::make_heap(lower.begin(),lower.end(),[&](auto a,auto b){return values[a]<values[b];});
        std::make_heap(upper.begin(),upper.end(),[&](auto a,auto b){return values[a]>values[b];});
        for(std::size_t i=0;i<lower.size();++i)position[lower[i]]=-std::int32_t(i)-1;
        for(std::size_t i=0;i<upper.size();++i)position[upper[i]]=std::int32_t(i)+1;
    }
    void replace(std::size_t slot,T value) {
        values[slot]=value;const auto p=position[slot];
        if(p<0)repair(lower,Index(-p-1),true);else repair(upper,Index(p-1),false);
        if(!upper.empty() && values[lower[0]]>values[upper[0]]) {
            const auto a=lower[0],b=upper[0];lower[0]=b;upper[0]=a;
            position[a]=1;position[b]=-1;
            repair(lower,0,true);repair(upper,0,false);
        }
    }
    T value() const {return values[lower[0]];}
};
template<class W,class Read> void sliding_rank(Read read_at,std::size_t n,std::size_t window,std::size_t rank,
    int workers,GaussianBorder border,W constant,void* output,PixelType target) {
    const auto store=[&](std::size_t i,W value) {
        if constexpr(std::is_same_v<W,std::int64_t>)static_cast<std::int64_t*>(output)[i]=value;
        else if(target==PixelType::float32)static_cast<float*>(output)[i]=float(value);
        else if(target==PixelType::float64)static_cast<double*>(output)[i]=double(value);
        else write(output,i,double(value),target);
    };
    const auto left=window/2,right=window-left-1;
    detail::partition(n,workers,[&](auto begin,auto end,auto){
        if(begin==end)return;
        RankWindow<W> state(window,rank,[&](auto k){
            const auto x=detail::map_border_index(std::ptrdiff_t(begin)+std::ptrdiff_t(k)-std::ptrdiff_t(left),n,border);
            return x<0 ? constant : read_at(std::size_t(x));
        });
        store(begin,state.value());
        std::uint32_t slot=0;const auto width=std::uint32_t(window);
        auto i=begin+1;const auto interior_end=std::min(end,n>right ? n-right : std::size_t(0));
        for(;i<interior_end;++i){
            state.replace(slot,read_at(i+right));
            if(++slot==width)slot=0;
            store(i,state.value());
        }
        for(;i<end;++i){
            const auto x=detail::map_border_index(std::ptrdiff_t(i)+std::ptrdiff_t(right),n,border);
            state.replace(slot,x<0 ? constant : read_at(std::size_t(x)));
            if(++slot==width)slot=0;
            store(i,state.value());
        }
    });
}

template<class T> T later_maximum(T current,T previous) {
    // State the zero representative explicitly; scalar min/max lowering can
    // otherwise pick a different zero operand from the SIMD comparison/blend.
    if(current==T(0) && previous==T(0))return std::copysign(T(0),current);
    return current>=previous ? current : previous;
}

template<class T> void pair_span(const T* current,const T* previous,T* output,std::size_t count,
                                double constant,bool vectorize) {
    if(!previous) {
        // NI compares in double before converting the output. Rounding the
        // constant to float first could change a signed-zero representative.
        for(std::size_t i=0;i<count;++i)output[i]=T(later_maximum(double(current[i]),constant));
        return;
    }
    std::size_t i=0;
#ifdef SLIMCV_AVX2
    if(vectorize) {
        // Morphology keeps its first sample on equality. Reversing the two
        // pointers gives the later representative required by separable max.
        const void* pointers[]={current,previous};
        constexpr auto type=std::is_same_v<T,float> ? PixelType::float32 : PixelType::float64;
        i=simd::morphology_line(pointers,2,output,count,type,false,0.,false);
    }
#else
    (void)vectorize;
#endif
    for(;i<count;++i)output[i]=later_maximum(current[i],previous[i]);
}

template<class T> void pair_max_into(const T* input,T* output,std::size_t n,
    std::size_t length,std::size_t inner,int workers,GaussianBorder border,double constant) {
    const auto before=detail::map_border_index(-1,length,border);
#ifdef SLIMCV_AVX2
    const bool vectorize=has_avx2();
#else
    const bool vectorize=false;
#endif
    detail::partition(n,workers,[&](auto begin,auto end,auto){
        for(auto position=begin;position<end;) {
            if(inner==1) {
                const auto x=position%length;
                if(!x) {
                    const double previous=before<0 ? constant : double(input[position+std::size_t(before)]);
                    output[position]=T(later_maximum(double(input[position]),previous));
                    ++position;continue;
                }
                const auto count=std::min(end-position,length-x);
                pair_span(input+position,input+position-1,output+position,count,constant,vectorize);
                position+=count;
            } else {
                const auto plane=position/inner,offset=position%inner;
                const auto x=plane%length,count=std::min(end-position,inner-offset);
                const auto* previous=x ? input+position-inner : before<0 ? nullptr : input+position+std::size_t(before)*inner;
                pair_span(input+position,previous,output+position,count,constant,vectorize);
                position+=count;
            }
        }
    });
}

void byte_median(const std::uint8_t* input,void* output,PixelType target,
    const std::vector<std::size_t>& shape,const std::vector<std::size_t>& window,
    std::size_t rank,GaussianBorder border,std::uint8_t constant,int workers) {
    const auto rows=shape[0],cols=shape[1],height=window[0],width=window[1];
    std::vector<std::ptrdiff_t> column(cols+width-1);
    for(std::size_t c=0;c<column.size();++c)
        column[c]=detail::map_border_index(std::ptrdiff_t(c)-std::ptrdiff_t(width/2),cols,border);
    const auto sample=[constant](const std::uint8_t* line,std::ptrdiff_t x) {
        return line && x>=0 ? line[x] : constant;
    };
    if(height>=7 && height<=65535) {
        // Perreault-Hebert O(1) column histograms with tiled L2-resident columns
        // and lazy 16-bin fine updates.
        const std::size_t tile_w=std::min<std::size_t>(cols,256);
        detail::partition(rows,workers,[&](auto begin,auto end,auto) {
            if(begin==end)return;
            std::vector<std::uint16_t> col_coarse,col_fine;
            for(std::size_t col_start=0;col_start<cols;col_start+=tile_w) {
                const auto col_end=std::min(cols,col_start+tile_w);
                const auto tile_cols=col_end-col_start;
                const auto num_cols=tile_cols+width-1;
                col_coarse.assign(num_cols*16,0);
                col_fine.assign(16*num_cols*16,0);
                for(std::size_t y=0;y<height;++y) {
                    const auto row=detail::map_border_index(std::ptrdiff_t(begin+y)-std::ptrdiff_t(height/2),rows,border);
                    const auto* line=row<0 ? nullptr : input+std::size_t(row)*cols;
                    for(std::size_t k=0;k<num_cols;++k) {
                        const auto v=sample(line,column[col_start+k]);
                        ++col_coarse[k*16+(v>>4)];
                        ++col_fine[(std::size_t(v>>4)*num_cols+k)*16+(v&15)];
                    }
                }
                for(auto r=begin;r<end;++r) {
                    std::array<std::size_t,16> win_coarse{};
                    for(std::size_t k=0;k<width;++k) {
                        const auto* cc=col_coarse.data()+k*16;
                        for(unsigned g=0;g<16;++g)win_coarse[g]+=cc[g];
                    }
                    std::array<std::size_t,256> win_fine{};
                    std::array<std::ptrdiff_t,16> fine_col;
                    fine_col.fill(-1);
                    for(std::size_t j=0;j<tile_cols;++j) {
                        auto remaining=rank;
                        unsigned group=0;
                        while(remaining>=win_coarse[group])remaining-=win_coarse[group++];
                        auto* wf=win_fine.data()+group*16;
                        const auto* cf_base=col_fine.data()+std::size_t(group)*num_cols*16;
                        const auto prev_j=fine_col[group];
                        if(prev_j>=0 && prev_j+1==std::ptrdiff_t(j)) {
                            const auto* sub_col=cf_base+(j-1)*16;
                            const auto* add_col=cf_base+(j+width-1)*16;
                            for(unsigned b=0;b<16;++b)wf[b]=wf[b]+add_col[b]-sub_col[b];
                        } else if(prev_j>=0 && std::size_t(std::ptrdiff_t(j)-prev_j)<width/2) {
                            for(auto s=std::size_t(prev_j);s<j;++s) {
                                const auto* sub_col=cf_base+s*16;
                                const auto* add_col=cf_base+(s+width)*16;
                                for(unsigned b=0;b<16;++b)wf[b]=wf[b]+add_col[b]-sub_col[b];
                            }
                        } else {
                            for(unsigned b=0;b<16;++b)wf[b]=0;
                            for(std::size_t k=j;k<j+width;++k) {
                                const auto* col_p=cf_base+k*16;
                                for(unsigned b=0;b<16;++b)wf[b]+=col_p[b];
                            }
                        }
                        fine_col[group]=std::ptrdiff_t(j);
                        unsigned b=0;
                        while(remaining>=wf[b])remaining-=wf[b++];
                        const unsigned v=(group<<4)|b;
                        const auto c=col_start+j;
                        if(target==PixelType::uint8)static_cast<std::uint8_t*>(output)[r*cols+c]=std::uint8_t(v);
                        else write(output,r*cols+c,double(v),target);
                        if(j+1<tile_cols) {
                            const auto* sub_c=col_coarse.data()+j*16;
                            const auto* add_c=col_coarse.data()+(j+width)*16;
                            for(unsigned g=0;g<16;++g)win_coarse[g]=win_coarse[g]+add_c[g]-sub_c[g];
                        }
                    }
                    if(r+1<end) {
                        const auto out_row=detail::map_border_index(std::ptrdiff_t(r)-std::ptrdiff_t(height/2),rows,border);
                        const auto in_row=detail::map_border_index(std::ptrdiff_t(r+height)-std::ptrdiff_t(height/2),rows,border);
                        if(out_row!=in_row) {
                            const auto* out_line=out_row<0 ? nullptr : input+std::size_t(out_row)*cols;
                            const auto* in_line=in_row<0 ? nullptr : input+std::size_t(in_row)*cols;
                            for(std::size_t k=0;k<num_cols;++k) {
                                const auto cx=column[col_start+k];
                                const auto lv=sample(out_line,cx),ev=sample(in_line,cx);
                                if(lv!=ev) {
                                    --col_coarse[k*16+(lv>>4)];
                                    --col_fine[(std::size_t(lv>>4)*num_cols+k)*16+(lv&15)];
                                    ++col_coarse[k*16+(ev>>4)];
                                    ++col_fine[(std::size_t(ev>>4)*num_cols+k)*16+(ev&15)];
                                }
                            }
                        }
                    }
                }
            }
        });
        return;
    }
    detail::partition(rows,workers,[&](auto begin,auto end,auto) {
        std::vector<const std::uint8_t*> lines(height);
        for(auto r=begin;r<end;++r) {
            for(std::size_t y=0;y<height;++y) {
                const auto row=detail::map_border_index(std::ptrdiff_t(r+y)-std::ptrdiff_t(height/2),rows,border);
                lines[y]=row<0 ? nullptr : input+std::size_t(row)*cols;
            }
            std::array<std::size_t,16> coarse{};
            std::array<std::size_t,256> fine{};
            for(const auto* line:lines)for(std::size_t c=0;c<width;++c) {
                const auto v=sample(line,column[c]);
                ++coarse[v>>4];++fine[v];
            }
            for(std::size_t c=0;c<cols;++c) {
                auto remaining=rank;
                unsigned group=0;
                while(remaining>=coarse[group])remaining-=coarse[group++];
                unsigned v=group<<4;
                while(remaining>=fine[v])remaining-=fine[v++];
                if(target==PixelType::uint8)static_cast<std::uint8_t*>(output)[r*cols+c]=std::uint8_t(v);
                else write(output,r*cols+c,double(v),target);
                if(c+1==cols)break;
                for(const auto* line:lines) {
                    const auto leaving=sample(line,column[c]),entering=sample(line,column[c+width]);
                    --coarse[leaving>>4];--fine[leaving];
                    ++coarse[entering>>4];++fine[entering];
                }
            }
        }
    });
}

double read_double_at(const void* p,std::size_t i,PixelType type) {
    switch(type) {
    case PixelType::int8: return double(static_cast<const std::int8_t*>(p)[i]);
    case PixelType::uint16: return double(static_cast<const std::uint16_t*>(p)[i]);
    case PixelType::int16: return double(static_cast<const std::int16_t*>(p)[i]);
    case PixelType::uint32: return double(static_cast<const std::uint32_t*>(p)[i]);
    case PixelType::int32: return double(static_cast<const std::int32_t*>(p)[i]);
    case PixelType::uint64: return double(static_cast<const std::uint64_t*>(p)[i]);
    case PixelType::int64: return double(static_cast<const std::int64_t*>(p)[i]);
    default: return 0.0;
    }
}
double cast_source_double(double x,PixelType type) {
    switch(type) {
    case PixelType::boolean:
    case PixelType::uint8: return double(cast<std::uint8_t>(x));
    case PixelType::float32: return double(cast<float>(x));
    case PixelType::int8: return double(cast<std::int8_t>(x));
    case PixelType::uint16: return double(cast<std::uint16_t>(x));
    case PixelType::int16: return double(cast<std::int16_t>(x));
    case PixelType::uint32: return double(cast<std::uint32_t>(x));
    case PixelType::int32: return double(cast<std::int32_t>(x));
    case PixelType::uint64: return double(cast<std::uint64_t>(x));
    case PixelType::int64: return double(cast<std::int64_t>(x));
    default: return x;
    }
}

std::size_t median_pair_axis(const std::vector<std::size_t>& shape,
    const std::vector<std::size_t>& window,const std::vector<std::vector<std::size_t>>& coordinates,
    bool nd_rank,bool source_cval) {
    if(nd_rank || source_cval || coordinates.size()!=2)return shape.size();
    auto axis=shape.size();
    for(std::size_t d=0;d<window.size();++d) {
        if(window[d]==1)continue;
        if(window[d]!=2 || axis!=shape.size())return shape.size();
        axis=d;
    }
    // NI line buffers do not use the zero-stride coordinate sentinel.
    if(axis<shape.size() && coordinates[0][axis]==0 && coordinates[1][axis]==1)return axis;
    return shape.size();
}

struct MedianPadding {
    std::vector<std::size_t> shape;
    std::size_t count;
    std::vector<std::size_t> input_pitches;
};

MedianPadding median_padding(const std::vector<std::size_t>& shape,
                             const std::vector<std::size_t>& window) {
    auto padded=shape;
    for(std::size_t d=0;d<shape.size();++d) {
        if(window[d]-1>std::size_t(std::numeric_limits<std::ptrdiff_t>::max())-shape[d])
            throw std::overflow_error("median padding overflow");
        padded[d]+=window[d]-1;
    }
    const auto count=product(padded);
    return {std::move(padded),count,pitches(shape)};
}

template<class T,class W> W read_median_value(const void* input,std::size_t i,PixelType source) {
    if constexpr(std::is_void_v<T>)return read_double_at(input,i,source);
    else return W(static_cast<const T*>(input)[i]);
}

template<class T,class W> void pad_median_row(const void* input,PixelType source,std::size_t base,W* dst,
    std::size_t width,const std::vector<std::ptrdiff_t>& before,const std::vector<std::ptrdiff_t>& after,
    W constant) {
    const auto read=[&](std::size_t i){return read_median_value<T,W>(input,base+i,source);};
    for(std::size_t x=0;x<before.size();++x)dst[x]=before[x]<0 ? constant : read(std::size_t(before[x]));
    dst+=before.size();
    if constexpr(std::is_same_v<T,W>)std::copy_n(static_cast<const T*>(input)+base,width,dst);
    else for(std::size_t x=0;x<width;++x)dst[x]=read(x);
    for(std::size_t x=0;x<after.size();++x)dst[width+x]=after[x]<0 ? constant : read(std::size_t(after[x]));
}

template<class W> using MedianReader=W(*)(const void*,std::size_t,PixelType);
template<class W> using MedianRowLoader=void(*)(const void*,PixelType,std::size_t,W*,std::size_t,
    const std::vector<std::ptrdiff_t>&,const std::vector<std::ptrdiff_t>&,W);

template<class W> MedianInfo run_nd(const void* input,PixelType source,void* output,PixelType target,
    const std::vector<std::size_t>& shape,const std::vector<std::size_t>& window,
    const std::vector<std::vector<std::size_t>>& coordinates,std::size_t rank,GaussianBorder border,
    W constant,bool nd_rank,bool zero_strides,bool source_cval,[[maybe_unused]] bool unordered,[[maybe_unused]] bool negative_zero,
    std::size_t n,int workers,const MedianPadding& padding,MedianReader<W> read_at,
    MedianRowLoader<W> load_row,const W* singleton=nullptr) {
    const auto& ip=padding.input_pitches;
    const auto select_window=[&](W* values) {
        // Dense two-tap footprints use NI's separable maximum, whose
        // deque replaces an equal value with the later sample. Sparse
        // extrema and general rank selection retain their own order.
        return coordinates.size()==2 && !nd_rank && !source_cval && values[1]==values[0]
            ? values[1] : select(values,coordinates.size(),rank,unordered || negative_zero);
    };
    const auto store=[&](std::size_t i,W value) {
        if constexpr(std::is_same_v<W,std::int64_t>)static_cast<std::int64_t*>(output)[i]=value;
        else write(output,i,nd_rank ? cast_source_double(double(value),source) : double(value),target);
    };
    if(zero_strides) {
        detail::partition(n,workers,[&](auto begin,auto end,auto) {
            std::vector<W> values(coordinates.size());
            std::vector<std::size_t> representative(shape.size());
            for(auto position=begin;position<end;++position) {
                auto index=position;
                for(std::size_t d=0;d<shape.size();++d) {
                    const auto x=index/ip[d],radius=window[d]/2,tail=window[d]-radius-1;
                    index%=ip[d];
                    representative[d]=window[d]>=shape[d] || x<radius || x>=shape[d]-tail ? x : radius;
                }
                for(std::size_t t=0;t<coordinates.size();++t) {
                    bool missing=false;
                    for(std::size_t d=0;d<shape.size();++d) {
                        const auto c=detail::map_border_index(std::ptrdiff_t(representative[d])+std::ptrdiff_t(coordinates[t][d])-std::ptrdiff_t(window[d]/2),shape[d],border);
                        if(c<0 || c==1){missing=true;break;}
                    }
                    values[t]=missing ? constant : singleton ? *singleton : read_at(input,0,source);
                }
                store(position,select_window(values.data()));
            }
        });
        return {};
    }
#ifdef SLIMCV_AVX2
    const bool vectorize=!unordered && !negative_zero && coordinates.size()<=32;
#endif
    const auto pp=pitches(padding.shape);
    std::vector<W> padded(padding.count);
    const auto width=padding.shape.back(),left=window.back()/2,right=window.back()-left-1;
    std::vector<std::ptrdiff_t> before(left),after(right);
    for(std::size_t x=0;x<left;++x)before[x]=detail::map_border_index(std::ptrdiff_t(x)-std::ptrdiff_t(left),shape.back(),border);
    for(std::size_t x=0;x<right;++x)after[x]=detail::map_border_index(std::ptrdiff_t(shape.back()+x),shape.back(),border);
    detail::partition(padding.count/width,workers,[&](auto begin,auto end,auto){
        for(auto row=begin;row<end;++row){auto remainder=row*width;std::size_t base=0;bool missing=false;
            for(std::size_t d=0;d+1<shape.size();++d){const auto x=detail::map_border_index(std::ptrdiff_t(remainder/pp[d])-std::ptrdiff_t(window[d]/2),shape[d],border);remainder%=pp[d];if(x<0){missing=true;break;}base+=std::size_t(x)*ip[d];}
            auto* dst=padded.data()+row*width;
            if(missing){std::fill_n(dst,width,constant);continue;}
            load_row(input,source,base,dst,shape.back(),before,after,constant);
        }
    });
    std::vector<std::size_t> offsets(coordinates.size(),0);
    for(std::size_t t=0;t<coordinates.size();++t)for(std::size_t d=0;d<shape.size();++d)offsets[t]+=coordinates[t][d]*pp[d];
    detail::partition(n,workers,[&](auto begin,auto end,auto){
        std::vector<W> values(coordinates.size()),selected(std::min(std::size_t(1024),end-begin));
        for(auto position=begin;position<end;){const auto span=std::min({end-position,shape.back()-position%shape.back(),selected.size()});
            auto remainder=position;std::size_t base=0;for(std::size_t d=0;d<shape.size();++d){base+=(remainder/ip[d])*pp[d];remainder%=ip[d];}
            std::size_t done=0;
#ifdef SLIMCV_AVX2
            if constexpr(sizeof(W)==8)if(vectorize && has_avx2())done=simd::median_small(padded.data()+base,selected.data(),span,offsets.data(),offsets.size(),rank,std::is_same_v<W,std::int64_t>);
#endif
            for(auto k=done;k<span;++k){
                for(std::size_t t=0;t<offsets.size();++t)values[t]=padded[base+k+offsets[t]];
                selected[k]=select_window(values.data());
            }
            for(std::size_t k=0;k<span;++k)store(position+k,selected[k]);
            position+=span;
        }
    });return {};
}

template<class T,class W> MedianInfo run(const T* input,void* output,PixelType target,
    const std::vector<std::size_t>& shape,const std::vector<std::size_t>& window,
    const std::vector<std::vector<std::size_t>>& coordinates,std::size_t rank,GaussianBorder border,
    double cval,std::int64_t integer_cval,bool nd_rank,bool fast_1d,bool zero_strides,bool source_cval,bool dense_line) {
    const auto n=product(shape);if(!n)return {};
    if(!input || !output)throw std::invalid_argument("nonnull median buffers required");
    W constant;
    if constexpr(std::is_same_v<W,std::int64_t>)constant=integer_cval;
    else constant=static_cast<W>(source_cval ? double(cast<T>(cval)) : cval);
    const auto pair_axis=median_pair_axis(shape,window,coordinates,nd_rank,source_cval);
    if(pair_axis<shape.size())zero_strides=false;
    bool unordered=false,negative_zero=false;
    if constexpr(std::is_floating_point_v<T>){
        for(std::size_t i=0;i<(zero_strides && !fast_1d ? 1:n);++i){unordered|=std::isnan(input[i]);negative_zero|=input[i]==0 && std::signbit(input[i]);}
    }
    if constexpr(std::is_floating_point_v<W>){if(border==GaussianBorder::constant){unordered|=std::isnan(constant);negative_zero|=constant==0 && std::signbit(constant);}}
    if(fast_1d && unordered)return {true};
    if(fast_1d && negative_zero) {
        // Numeric order alone cannot choose the sign of tied zeros. Replay
        // the upstream mediator history serially so worker caps do not change
        // the selected representation. Oversized reference windows have
        // undefined boundary reads and remain explicit compatibility cases.
        if(shape.size()!=1 || !rank || rank+1>=window[0] || window[0]>std::size_t(std::numeric_limits<std::int32_t>::max()))return {true};
        const auto left=window[0]/2,tail=(window[0]-1)/2;
        if(n==1 && tail>1) {
            write(output,0,double(border==GaussianBorder::constant ? constant : W(input[0])),target);
            return {};
        }
        const bool safe=border==GaussianBorder::reflect ? n>left : border==GaussianBorder::mirror ? n>left+1 :
            border==GaussianBorder::wrap ? n>=tail+(window[0]%2==0 ? 2 : 0) : n>=tail;
        if(!safe)return {true};
        detail::median_tie_line<T,W>(input,n,window[0],rank,border,constant,
            [&](auto i,W value){write(output,i,double(value),target);});
        return {};
    }
    const auto workers=detail::active_workers(n);
    if constexpr(std::is_floating_point_v<T>) {
        constexpr auto type=std::is_same_v<T,float> ? PixelType::float32 : PixelType::float64;
        if(pair_axis<shape.size() && rank==1 && target==type && !unordered) {
            pair_max_into(input,static_cast<T*>(output),n,shape[pair_axis],pitches(shape)[pair_axis],workers,border,double(constant));
            return {};
        }
    }
    if constexpr(std::is_same_v<W,float>) {
        // The entry point uses float working storage only for a dense line.
        sliding_rank([&](std::size_t i){return input[i];},n,window[0],rank,workers,border,constant,output,target);
        return {};
    } else {
        if constexpr(!std::is_same_v<T,float>) {
            if(dense_line) {
                sliding_rank([&](std::size_t i){return W(input[i]);},n,window[0],rank,workers,border,constant,output,target);
                return {};
            }
        }
        const auto padding=median_padding(shape,window);
        if constexpr(std::is_same_v<T,std::uint8_t>) {
            double integral_cval;
            if(!zero_strides && shape.size()==2 && !fast_1d && !negative_zero && coordinates.size()>=25 &&
               coordinates.size()==window[0]*window[1] &&
               (border!=GaussianBorder::constant ||
                (std::isfinite(cval) && cval>=0 && cval<=255 && std::modf(cval,&integral_cval)==0))) {
                bool dense=true;
                for(std::size_t t=0;t<coordinates.size();++t)
                    if(coordinates[t][0]!=t/window[1] || coordinates[t][1]!=t%window[1]){dense=false;break;}
                if(dense) {
                    byte_median(input,output,target,shape,window,rank,border,
                        border==GaussianBorder::constant ? std::uint8_t(constant) : 0,workers);
                    return {};
                }
            }
        }
        constexpr auto source=std::is_same_v<T,float> ? PixelType::float32 :
            std::is_same_v<T,double> ? PixelType::float64 :
            std::is_same_v<T,std::uint8_t> ? PixelType::uint8 : PixelType::int64;
        return run_nd(input,source,output,target,shape,window,coordinates,rank,border,constant,
            nd_rank,zero_strides,source_cval,unordered,negative_zero,n,workers,padding,
            read_median_value<T,W>,pad_median_row<T,W>);
    }
}

MedianInfo run_cold_int_double(const void* input,PixelType source,void* output,PixelType target,
    const std::vector<std::size_t>& shape,const std::vector<std::size_t>& window,
    const std::vector<std::vector<std::size_t>>& coordinates,std::size_t rank,GaussianBorder border,
    double cval,bool nd_rank,bool fast_1d,bool zero_strides,bool source_cval,bool dense_line) {
    const auto n=product(shape);if(!n)return {};
    if(!input || !output)throw std::invalid_argument("nonnull median buffers required");
    const double constant=source_cval ? cast_source_double(cval,source) : cval;
    if(median_pair_axis(shape,window,coordinates,nd_rank,source_cval)<shape.size())zero_strides=false;
    const bool negative_zero=(border==GaussianBorder::constant) && (constant==0 && std::signbit(constant));
    if(fast_1d && negative_zero) {
        if(shape.size()!=1 || !rank || rank+1>=window[0] || window[0]>std::size_t(std::numeric_limits<std::int32_t>::max()))return {true};
        const auto left=window[0]/2,tail=(window[0]-1)/2;
        if(n==1 && tail>1) {
            write(output,0,border==GaussianBorder::constant ? constant : read_double_at(input,0,source),target);
            return {};
        }
        const bool safe=border==GaussianBorder::reflect ? n>left : border==GaussianBorder::mirror ? n>left+1 :
            border==GaussianBorder::wrap ? n>=tail+(window[0]%2==0 ? 2 : 0) : n>=tail;
        if(!safe)return {true};
        std::vector<double> tmp(n);
        for(std::size_t i=0;i<n;++i)tmp[i]=read_double_at(input,i,source);
        detail::median_tie_line<double,double>(tmp.data(),n,window[0],rank,border,constant,
            [&](auto i,double value){write(output,i,value,target);});
        return {};
    }
    const auto workers=detail::active_workers(n);
    if(dense_line) {
        const auto read_at=[&](std::size_t i){return read_double_at(input,i,source);};
        sliding_rank(read_at,n,window[0],rank,workers,border,constant,output,target);
        return {};
    }
    const auto padding=median_padding(shape,window);
    // Convert the zero-stride sample on the caller, before partitioning.
    const double singleton=zero_strides ? read_double_at(input,0,source) : 0.;
    return run_nd(input,source,output,target,shape,window,coordinates,rank,border,constant,
        nd_rank,zero_strides,source_cval,false,negative_zero,n,workers,padding,
        read_double_at,pad_median_row<void,double>,&singleton);
}
}}
namespace slimcv {
MedianInfo median_filter_into(const void* input,void* output,PixelType source,PixelType target,
    const std::vector<std::size_t>& shape,const std::vector<std::size_t>& window,
    const std::vector<std::vector<std::size_t>>& coordinates,std::size_t rank,GaussianBorder border,
    double cval,std::int64_t integer_cval,bool nd_rank,bool fast_1d,bool zero_strides,bool source_cval) {
    if(shape.empty() || shape.size()!=window.size() || coordinates.empty() || rank>=coordinates.size() || unsigned(border)>4)throw std::invalid_argument("invalid median geometry");
    product(shape);product(window);for(auto w:window)if(!w)throw std::invalid_argument("empty median window");
    for(const auto& c:coordinates){if(c.size()!=shape.size())throw std::invalid_argument("median coordinate rank mismatch");for(std::size_t d=0;d<c.size();++d)if(c[d]>=window[d])throw std::invalid_argument("median coordinate outside window");}
    bool dense_line=fast_1d && shape.size()==1 && coordinates.size()==window[0] && coordinates.size()>9 && window[0]<=std::size_t(std::numeric_limits<std::int32_t>::max());
    if(dense_line)for(std::size_t t=0;t<coordinates.size();++t)if(coordinates[t][0]!=t){dense_line=false;break;}
    if(dense_line && source==PixelType::float32)return run<float,float>(static_cast<const float*>(input),output,target,shape,window,coordinates,rank,border,cval,integer_cval,nd_rank,fast_1d,zero_strides,source_cval,dense_line);
    if(fast_1d && source==PixelType::int64){if(target!=source)throw std::invalid_argument("exact int64 median target required");return run<std::int64_t,std::int64_t>(static_cast<const std::int64_t*>(input),output,target,shape,window,coordinates,rank,border,cval,integer_cval,false,true,false,false,dense_line);}
    switch(source){
    case PixelType::boolean:
    case PixelType::uint8: return run<std::uint8_t,double>(static_cast<const std::uint8_t*>(input),output,target,shape,window,coordinates,rank,border,cval,integer_cval,nd_rank,fast_1d,zero_strides,source_cval,dense_line);
    case PixelType::float32: return run<float,double>(static_cast<const float*>(input),output,target,shape,window,coordinates,rank,border,cval,integer_cval,nd_rank,fast_1d,zero_strides,source_cval,dense_line);
    case PixelType::float64: return run<double,double>(static_cast<const double*>(input),output,target,shape,window,coordinates,rank,border,cval,integer_cval,nd_rank,fast_1d,zero_strides,source_cval,dense_line);
    case PixelType::int8: case PixelType::uint16: case PixelType::int16:
    case PixelType::uint32: case PixelType::int32: case PixelType::uint64: case PixelType::int64:
        return run_cold_int_double(input,source,output,target,shape,window,coordinates,rank,border,cval,nd_rank,fast_1d,zero_strides,source_cval,dense_line);
    }
    throw std::invalid_argument("unsupported median input");
}
}
