#include "slimcv/flood_fill.hpp"
#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>
namespace slimcv { namespace {
using I=std::ptrdiff_t;
I multiply(I a,I b) {
    if(a<0||b<0||(b&&a>std::numeric_limits<I>::max()/b))
        throw std::overflow_error("flood shape overflow");
    return a*b;
}
I product(const std::vector<I>& s){I n=1;for(auto v:s)n=multiply(n,v);return n;}
std::vector<I> coordinates(I k,const std::vector<I>& s,bool f=false){
    std::vector<I> c(s.size());for(std::size_t j=0;j<s.size();++j){
        auto a=f?j:s.size()-1-j;c[a]=k%s[a];k/=s[a];}return c;
}
I offset(const std::vector<I>& c,const std::vector<I>& strides){I v=0;
    for(std::size_t a=0;a<c.size();++a)v+=c[a]*strides[a];
    return v;}
template<class T>T load(const T* p,I bytes){T v;std::memcpy(&v,reinterpret_cast<const char*>(p)+bytes,sizeof(T));return v;}
// The existing crop traversal uses the same C-order odometer. Keep one index
// per traversal and update the two offsets only on axis advance/carry.
void advance(std::vector<I>& index,const std::vector<I>& shape,
             const std::vector<I>& input_strides,const std::vector<I>& mask_strides,
             I& input_offset,I& mask_offset){
    for(std::size_t a=shape.size();a-->0;){
        if(++index[a]<shape[a]){input_offset+=input_strides[a];mask_offset+=mask_strides[a];return;}
        index[a]=0;input_offset-=(shape[a]-1)*input_strides[a];mask_offset-=(shape[a]-1)*mask_strides[a];
    }
}
void validate(const FloodGeometry& g){
    auto n=g.shape.size();if(!n||g.strides.size()!=n||g.seed.size()!=n||g.footprint_shape.size()!=n)
        throw std::invalid_argument("flood rank mismatch");
    product(g.shape);
    if(product(g.footprint_shape)!=I(g.footprint.size()))throw std::invalid_argument("flood footprint size mismatch");
    for(std::size_t a=0;a<n;++a){if(g.footprint_shape[a]%2!=1)throw std::invalid_argument("flood footprint must be odd");
        if(g.shape[a]&& (g.seed[a]<0||g.seed[a]>=g.shape[a]))throw std::out_of_range("flood seed out of range");}
}

// The footprint shape bounds the sum of magnitudes by half its product.
// Two unsigned words therefore hold the exact sum of squared offsets.
std::pair<std::size_t,std::size_t> squared_distance(const std::vector<I>& offsets) {
    constexpr auto shift=std::numeric_limits<std::size_t>::digits/2;
    constexpr auto mask=(std::size_t{1}<<shift)-1;
    std::size_t high=0,low=0;
    for(auto offset:offsets){
        const auto magnitude=std::size_t(offset<0 ? -offset : offset);
        const auto upper=magnitude>>shift,lower=magnitude&mask;
        const auto cross=2*upper*lower;
        const auto square=lower*lower,part=cross<<shift;
        const auto next=square+part;
        high+=upper*upper+(cross>>shift)+(next<square);
        low+=next;
        high+=low<next;
    }
    return {high,low};
}

std::vector<std::vector<I>> neighborhood(const FloodGeometry& g, std::vector<I>& padding) {
    std::vector<std::vector<I>> neighbors;
    for(I k=0;k<I(g.footprint.size());++k)if(g.footprint[k]){
        auto c=coordinates(k,g.footprint_shape);
        for(std::size_t a=0;a<c.size();++a){
            c[a]-=g.footprint_shape[a]/2;
            padding[a]=std::max(padding[a],c[a]<0?-c[a]:c[a]);
        }
        neighbors.push_back(std::move(c));
    }
    if(neighbors.empty())throw std::invalid_argument("flood empty footprint");
    // Upstream stable squared-distance order, then unconditionally drops first
    // offset (also when an explicit footprint omits its logical center).
    std::stable_sort(neighbors.begin(),neighbors.end(),[](const auto& a,const auto& b){
        return squared_distance(a)<squared_distance(b);
    });
    neighbors.erase(neighbors.begin());
    return neighbors;
}

I padded_layout(const FloodGeometry& g, const std::vector<I>& padding, std::vector<I>& strides) {
    I count=1;
    for(std::size_t j=0;j<g.shape.size();++j){
        const auto a=g.fortran?j:g.shape.size()-1-j;
        if(padding[a]>(std::numeric_limits<I>::max()-g.shape[a])/2)
            throw std::overflow_error("flood shape overflow");
        strides[a]=count;
        count=multiply(count,g.shape[a]+2*padding[a]);
    }
    return count;
}

template<class T>
bool contiguous(const FloodGeometry& g, I count, bool fortran) {
    if(count>std::numeric_limits<I>::max()/I(sizeof(T)))return false;
    I stride=sizeof(T);
    for(std::size_t j=0;j<g.shape.size();++j){
        const auto a=fortran?j:g.shape.size()-1-j;
        if(g.shape[a]>1 && g.strides[a]!=stride)return false;
        stride*=g.shape[a];
    }
    return true;
}

template<class T>
void fill_contiguous(T* image,const FloodGeometry& g,I count,bool fortran,T value,bool tol,T low,T high) {
    std::vector<I> padding(g.shape.size()),strides(g.shape.size());
    const auto neighbors=neighborhood(g,padding);
    (void)padded_layout(g,padding,strides);
    // Discard impossible offsets before flattening, so each step fits in the image extent.
    std::vector<const std::vector<I>*> directions;
    std::vector<I> steps;
    for(const auto& direction:neighbors){
        bool possible=true;
        for(std::size_t a=0;a<g.shape.size();++a)
            possible &= -g.shape[a]<direction[a] && direction[a]<g.shape[a];
        if(!possible)continue;
        I step=0;
        for(std::size_t a=0;a<g.shape.size();++a)
            if(direction[a])step+=direction[a]*(g.strides[a]/I(sizeof(T)));
        directions.push_back(&direction);
        steps.push_back(step);
    }
    I seed=0;
    for(std::size_t a=0;a<g.shape.size();++a)
        if(g.seed[a])seed+=g.seed[a]*(g.strides[a]/I(sizeof(T)));
    const T original=load(image,seed*I(sizeof(T)));
    std::vector<std::uint8_t> visited(static_cast<std::size_t>(count));
    std::vector<I> queue{seed},position(g.shape.size());
    visited[seed]=1;
    for(std::size_t head=0;head<queue.size();++head){
        auto remaining=queue[head];
        for(std::size_t j=0;j<g.shape.size();++j){
            const auto a=fortran?j:g.shape.size()-1-j;
            position[a]=remaining%g.shape[a];
            remaining/=g.shape[a];
        }
        for(std::size_t k=0;k<steps.size();++k){
            const auto& direction=*directions[k];
            std::size_t a=0;
            for(;a<g.shape.size();++a)
                if(direction[a]<-position[a] || direction[a]>=g.shape[a]-position[a])break;
            if(a!=g.shape.size())continue;
            const auto next=queue[head]+steps[k];
            if(visited[next])continue;
            const T v=load(image,next*I(sizeof(T)));
            if(tol?(v>=low&&v<=high):(v==original)){
                visited[next]=1;
                queue.push_back(next);
            }
        }
    }
    for(const auto next:queue)
        std::memcpy(reinterpret_cast<char*>(image)+next*I(sizeof(T)),&value,sizeof(T));
}
}
template<class T>FloodMask flood(const T* image,const FloodGeometry& g,bool tolerance,T low,T high){
    validate(g);FloodMask out;out.shape=g.shape;out.padding.assign(g.shape.size(),0);
    if(!product(g.shape))return out;
    const auto neighbors=neighborhood(g,out.padding);
    out.strides.resize(g.shape.size());
    const I count=padded_layout(g,out.padding,out.strides);
    out.origin=offset(out.padding,out.strides);out.storage.assign(std::size_t(count),2);
    auto logical=product(g.shape);
    // One padded typed copy permits constant-address neighbor reads. Border
    // payload is never read: flags2 is checked before any working-image load.
    std::vector<T> working(static_cast<std::size_t>(count));
    const auto axis=g.fortran?std::size_t(0):g.shape.size()-1;
    if(g.strides[axis]==I(sizeof(T))&&out.strides[axis]==1){
        // Only private byte-copy/flag initialization changes order. Copy each
        // contiguous C/F line once; the ordered queue below is unchanged.
        const auto width=g.shape[axis],lines=logical/width;
        std::vector<I> index(g.shape.size(),0);I input_offset=0,mask_offset=out.origin;
        for(I line=0;line<lines;++line){
            std::fill_n(out.storage.data()+mask_offset,std::size_t(width),std::uint8_t(0));
            std::memcpy(working.data()+mask_offset,reinterpret_cast<const char*>(image)+input_offset,
                        std::size_t(width)*sizeof(T));
            if(line+1<lines)for(std::size_t a=g.shape.size();a-->0;){
                if(a==axis)continue;
                if(++index[a]<g.shape[a]){input_offset+=g.strides[a];mask_offset+=out.strides[a];break;}
                index[a]=0;
                input_offset-=(g.shape[a]-1)*g.strides[a];
                mask_offset-=(g.shape[a]-1)*out.strides[a];
            }
        }
    }else{
        std::vector<I> index(g.shape.size(),0);I input_offset=0,mask_offset=out.origin;
        for(I k=0;k<logical;++k){
            out.storage[mask_offset]=0;
            std::memcpy(working.data()+mask_offset,reinterpret_cast<const char*>(image)+input_offset,sizeof(T));
            advance(index,g.shape,g.strides,out.strides,input_offset,mask_offset);
        }
    }
    std::vector<I> steps;for(const auto& c:neighbors)steps.push_back(offset(c,out.strides));
    auto seed=out.origin+offset(g.seed,out.strides);T value=load(image,offset(g.seed,g.strides));
    std::vector<I> queue{seed};out.storage[seed]=1;
    for(std::size_t head=0;head<queue.size();++head)for(auto step:steps){
        I next=queue[head]+step;if(next<0||next>=count||out.storage[next])continue;
        T v=working[next];
        if(tolerance?(v>=low&&v<=high):(v==value)){out.storage[next]=1;queue.push_back(next);}
    }
    return out;
}
template<class T>std::vector<T> flood_fill(const T* image,const FloodGeometry& g,T value,bool tol,T low,T high){
    auto mask=flood(image,g,tol,low,high);auto n=product(g.shape);std::vector<T> out(std::size_t(n),T{});
    std::vector<I> index(g.shape.size(),0);I input_offset=0,mask_offset=mask.origin;
    for(I k=0;k<n;++k){
        out[k]=mask.storage[mask_offset]==1?value:load(image,input_offset);
        advance(index,g.shape,g.strides,mask.strides,input_offset,mask_offset);
    }
    return out;
}
template<class T>void flood_fill_into(T* image,const FloodGeometry& g,T value,bool tol,T low,T high){
    validate(g);
    const auto n=product(g.shape);
    if(!n)return;
    if(contiguous<T>(g,n,g.fortran)){
        fill_contiguous(image,g,n,g.fortran,value,tol,low,high);
        return;
    }
    if(contiguous<T>(g,n,!g.fortran)){
        fill_contiguous(image,g,n,!g.fortran,value,tol,low,high);
        return;
    }
    auto mask=flood(image,g,tol,low,high);
    std::vector<I> index(g.shape.size(),0);I input_offset=0,mask_offset=mask.origin;
    for(I k=0;k<n;++k){
        if(mask.storage[mask_offset]==1)std::memcpy(reinterpret_cast<char*>(image)+input_offset,&value,sizeof(T));
        advance(index,g.shape,g.strides,mask.strides,input_offset,mask_offset);
    }
}
#define INSTANTIATE(T) template FloodMask flood(const T*,const FloodGeometry&,bool,T,T); \
 template std::vector<T> flood_fill(const T*,const FloodGeometry&,T,bool,T,T); \
 template void flood_fill_into(T*,const FloodGeometry&,T,bool,T,T);
INSTANTIATE(std::uint8_t) INSTANTIATE(std::uint16_t) INSTANTIATE(std::uint32_t) INSTANTIATE(std::uint64_t)
INSTANTIATE(std::int8_t) INSTANTIATE(std::int16_t) INSTANTIATE(std::int32_t) INSTANTIATE(std::int64_t)
INSTANTIATE(float) INSTANTIATE(double)
#undef INSTANTIATE
}
