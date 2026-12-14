#include "slimcv/rank.hpp"
#include "slimcv/runtime.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

using namespace slimcv;
namespace {
using R=RankOperation;
using Index=std::array<std::ptrdiff_t,4>;
using Shape=std::span<const std::size_t>;
void require(bool value,const char* message) {if(!value)throw std::runtime_error(message);}

Index coordinates(std::size_t i,Shape shape) {
    Index result{};
    for(auto d=shape.size();d--;) {result[d]=std::ptrdiff_t(i%shape[d]);i/=shape[d];}
    return result;
}

// Literal bin scans, independent of the moving histogram and its block sums.
double reference(R op,const std::vector<std::int64_t>& h,std::int64_t g,std::size_t channel) {
    using I=std::int64_t;
    const I last=I(h.size())-1,n=std::accumulate(h.begin(),h.end(),I{0});
    if(op==R::noise_filter) {
        auto nearest=std::min(g,last-g);
        for(I i=0;i<=last;++i)if(h[i])nearest=std::min(nearest,std::abs(i-g));
        return double(nearest);
    }
    if(!n)return 0.;
    const auto quantile=[&](double target,bool strict,bool reverse=false) {
        I count=0;
        for(I k=0;k<=last;++k) {
            const I i=reverse ? last-k:k;
            count+=h[i];
            if(strict ? double(count)>target:double(count)>=target)return i;
        }
        return I{0};
    };
    const I lo=quantile(0.,true),hi=quantile(0.,true,true);
    I sum=0;
    for(I i=lo;i<=hi;++i)sum+=i*h[i];
    if(op==R::minimum)return double(lo);
    if(op==R::maximum)return double(hi);
    if(op==R::mean)return double(sum)/double(n);
    if(op==R::sum)return double(sum);
    if(op==R::pop)return double(n);
    if(op==R::gradient)return double(hi-lo);
    if(op==R::median)return double(quantile(.5*double(n),true));
    if(op==R::modal || op==R::majority)return double(std::max_element(h.begin(),h.end())-h.begin());
    if(op==R::entropy || op==R::geometric_mean) {
        double total=0.;
        for(I i=lo;i<=hi;++i)if(h[i]) {
            const double p=double(h[i])/double(n);
            if(op==R::entropy)total-=p*std::log(p)/0.6931471805599453;
            else total+=double(h[i])*std::log(double(i+1));
        }
        return op==R::entropy ? total:std::round(std::exp(total/double(n))-1.);
    }
    if(op==R::autolevel)return hi>lo ? double(last*(g-lo)/(hi-lo)):0.;
    if(op==R::equalize)return double(last*std::accumulate(h.begin(),h.begin()+g+1,I{0}))/double(n);
    if(op==R::enhance_contrast)return double(hi-g<g-lo ? hi:lo);
    if(op==R::threshold)return double(g*n>sum);
    if(op==R::subtract_mean)return (double(g)-double(sum)/double(n))*.5+double(h.size()/2)-1.;
    if(op==R::windowed_histogram)return double(h[channel])*(1./double(n));
    if(op==R::otsu) {
        I count=h[0],moment=0,threshold=0;
        double best=0.;
        for(I i=1;i<=last;++i)if(h[i]) {
            count+=h[i];
            if(count==n)break;
            moment+=i*h[i];
            const auto t=double((n-count)*moment-(sum-moment)*count);
            const auto score=t*t/double(count*(n-count));
            if(score>best){best=score;threshold=i;}
        }
        return double(threshold);
    }
    // p0 = 1/4 and p1 = 3/4 exercise whole-bin membership and CDF ties.
    const I low=quantile(.25*double(n),true),high=quantile(.25*double(n),true,true);
    if(op==R::percentile)return double(low);
    if(op==R::autolevel_percentile)return double(high>low ? last*(std::clamp(g,low,high)-low)/(high-low):high-low);
    if(op==R::enhance_contrast_percentile)return double(high-g<g-low ? high:low);
    if(op==R::gradient_percentile)return double(quantile(.25*double(n),false,true)-quantile(.25*double(n),false));
    if(op==R::threshold_percentile)return g>=quantile(.25*double(n),false) ? double(last):0.;
    I cumulative=0,selected=0,weighted=0;
    for(I i=lo;i<=hi;++i) {
        cumulative+=h[i];
        const bool in=int(op)>=26 ? i-g<91 && g-i<37:4*cumulative>=n && 4*cumulative<=3*n;
        if(in){selected+=h[i];weighted+=i*h[i];}
    }
    if(!selected)return 0.;
    if(op==R::mean_bilateral || op==R::mean_percentile)return double(weighted/selected);
    if(op==R::sum_bilateral || op==R::sum_percentile)return double(weighted);
    if(op==R::pop_bilateral || op==R::pop_percentile)return double(selected);
    if(op==R::subtract_mean_percentile)return double(g-weighted/selected)*.5+double(h.size()/2);
    throw std::runtime_error("uncovered rank operation");
}

template<class T> void replay(std::size_t rank) {
    const std::array<std::size_t,4> dims{3,2,3,4},fp_dims{3,5,2,5};
    const auto shape=Shape(dims).last(rank),window=Shape(fp_dims).last(rank);
    const auto volume=[](Shape s){return std::accumulate(s.begin(),s.end(),std::size_t{1},std::multiplies<>{});};
    const std::size_t bins=sizeof(T)==2 ? 513:256;
    std::vector<T> image(volume(shape));
    std::vector<std::uint8_t> mask(image.size()),fp(volume(window));
    for(std::size_t i=0;i<image.size();++i) {
        image[i]=T(i%4 ? (i*53+7*i*i+11)%bins:(i/4)%6);
        mask[i]=i%7==3 ? 0:255;
    }
    for(std::size_t i=0;i<fp.size();++i)fp[i]=std::uint8_t(i%7!=3 && i%5!=4);
    const auto original=fp;
    std::vector<std::int64_t> counts(bins);
    for(int code=0;code<=30;++code) {
        const auto op=static_cast<R>(code);
        const auto center=rank_nd_center(window,op,-1,0,1);
        const std::size_t depth=op==R::windowed_histogram ? 7:1;
        // The first spatial axis varies fastest in this unaligned destination.
        Index strides{};
        auto bytes=depth*sizeof(double)+3;
        for(std::size_t d=0;d<rank;++d){strides[d]=std::ptrdiff_t(bytes);bytes*=shape[d];}
        std::vector<unsigned char> out(bytes+2,0xa5),expected(out);
        RankNDView v{image.data(),mask.data(),fp.data(),out.data()+1,shape,window,
            std::span(center).first(rank),std::span(strides).first(rank),PixelType::float64,bins,sizeof(T)==2,depth};
        rank_nd_into(v,op,.25,.75,91,37);
        for(std::size_t i=0;i<image.size();++i) {
            const auto at=coordinates(i,shape);
            std::fill(counts.begin(),counts.end(),0);
            for(std::size_t j=0;j<fp.size();++j)if(fp[j]) {
                const auto delta=coordinates(j,window);
                std::size_t index=0,d=0;
                for(;d<rank;++d) {
                    const auto x=std::size_t(at[d]+delta[d]-center[d]);
                    if(x>=shape[d])break;
                    index=index*shape[d]+x;
                }
                if(d==rank && mask[index] && (op!=R::noise_filter || index!=i))++counts[image[index]];
            }
            const auto offset=std::inner_product(at.begin(),at.end(),strides.begin(),std::ptrdiff_t{1});
            for(std::size_t b=0;b<depth;++b) {
                const auto value=reference(op,counts,image[i],b);
                std::memcpy(expected.data()+offset+b*sizeof(double),&value,sizeof(value));
            }
        }
        if(out!=expected || fp!=original)throw std::runtime_error("rank "+std::to_string(rank)+" failed for operation "+std::to_string(code));
    }
}

void shifts() {
    const std::array<std::size_t,4> dims{9,9,9,9};
    const auto check=[&](std::size_t n,R op,Index expected) {
        const auto center=rank_nd_center(Shape(dims).first(n),op,1,-1,2);
        require(std::equal(center.begin(),center.begin()+n,expected.begin()),"incorrect rank shift axes");
    };
    check(1,R::mean,{5});check(2,R::sum,{3,5});check(3,R::noise_filter,{5,3,6});
    for(auto op:{R::windowed_histogram,R::percentile,R::mean_bilateral})check(3,op,{4,3,5});
    check(4,R::otsu,{4,5,3,6});
    for(auto shift:{std::numeric_limits<std::ptrdiff_t>::min(),std::numeric_limits<std::ptrdiff_t>::max()}) {
        bool rejected=false;
        try{rank_nd_center(dims,R::median,shift,0,0);}catch(const std::invalid_argument&){rejected=true;}
        require(rejected,"accepted overflowing shift");
    }
}

void guards() {
    std::array<std::uint16_t,5> image{0,0,0,0,510};
    std::array<std::uint8_t,3> fp{1,1,1};
    std::array<std::uint8_t,64> output;output.fill(0xa5);
    const auto before=output;
    const auto original=image;
    const std::array<std::size_t,1> shape{5},window{3};
    const std::array<std::ptrdiff_t,1> one{1},zero{0},huge{std::numeric_limits<std::ptrdiff_t>::max()};
    const RankNDView base{image.data(),nullptr,fp.data(),output.data(),shape,window,one,one,PixelType::uint8,511,true};
    const auto reject=[&](RankNDView v,R op=R::sum,double p0=0.,double p1=1.,std::ptrdiff_t radius=0) {
        bool caught=false;
        try{rank_nd_into(v,op,p0,p1,radius,1);}catch(const std::invalid_argument&){caught=true;}catch(const std::overflow_error&){caught=true;}
        require(caught && before==output && original==image,"invalid rank storage or domain was not rejected prewrite");
    };
    reject(base,R::subtract_mean);reject(base,R::subtract_mean_percentile);
    reject(base,R::mean_percentile,.75,.25);reject(base,R::percentile,std::numeric_limits<double>::quiet_NaN());
    reject(base,R::sum_bilateral,0.,1.,std::numeric_limits<std::ptrdiff_t>::min());
    reject(base,static_cast<R>(31));
    auto v=base;v.bins=510;reject(v);
    v=base;v.output_depth=0;reject(v,R::windowed_histogram);
    v.output_depth=512;reject(v,R::windowed_histogram);
    v.output_depth=2;reject(v,R::windowed_histogram);reject(v);
    v=base;v.output_type=PixelType::int32;reject(v);
    v=base;v.output_strides=huge;reject(v);
    v=base;v.output_strides=zero;reject(v);
    v=base;v.center=huge;reject(v);
    v=base;v.footprint_shape={};reject(v);
    v=base;v.output=image.data();reject(v);
    v=base;v.mask=output.data()+1;reject(v);
    v=base;v.footprint=output.data()+2;reject(v);
    const std::array<std::size_t,2> big{std::size_t(huge[0]),2},small{1,1};
    const std::array<std::ptrdiff_t,2> origin{0,0},steps{2,1};
    v=base;v.shape=big;v.footprint_shape=small;v.center=origin;v.output_strides=steps;reject(v);
    v.shape=small;v.footprint_shape=big;reject(v);
    // An input fitting entirely in a stride gap is disjoint. Also exercise
    // unaligned u16 reads and output bytes at both ends of that gap.
    const std::array<std::size_t,1> singleton{1};
    const std::array<std::ptrdiff_t,1> gap{12};
    std::memcpy(output.data()+1,image.data(),sizeof(image));
    v=base;v.image=output.data()+1;v.footprint_shape=singleton;v.center=zero;v.output_strides=gap;
    rank_nd_into(v,R::maximum);
    for(std::size_t i=0;i<image.size();++i)require(output[i*12]==std::uint8_t(image[i]),"incorrect hole-separated output");
    require(!std::memcmp(output.data()+1,image.data(),sizeof(image)),"rank output crossed a stride gap");
}

void workers() {
    constexpr std::size_t slab=4*47*467,n=3*slab;
    const std::array<std::size_t,4> shape{3,4,47,467},window{3,1,1,3};
    const Index strides{slab*2,47*467*2,467*2,2},center{1,0,0,1};
    const std::array<std::uint8_t,9> fp{0,1,0,1,1,1,0,1,0};
    std::vector<std::uint8_t> image(n);
    for(std::size_t i=0;i<n;++i)image[i]=std::uint8_t(i*73+i/11);
    std::vector<std::uint16_t> out(n);
    RankNDView v{image.data(),nullptr,fp.data(),out.data(),shape,window,center,strides,PixelType::uint16};
#ifdef _OPENMP
    set_num_threads(4);
#endif
    rank_nd_into(v,R::sum);
    for(std::size_t i=0;i<n;++i) {
        unsigned sum=image[i];
        if(i>=slab)sum+=image[i-slab];
        if(i+slab<n)sum+=image[i+slab];
        if(i%467)sum+=image[i-1];
        if(i%467!=466)sum+=image[i+1];
        require(out[i]==sum,"rank-four worker lost a slab or crossed a row boundary");
    }
    const std::array<std::size_t,1> line{n};
    v.shape=line;v.footprint_shape=Shape(window).last(1);v.footprint=fp.data()+3;
    v.center=std::span(center).last(1);v.output_strides=std::span(strides).last(1);
    rank_nd_into(v,R::sum);
    for(std::size_t i=0;i<n;++i) {
        const auto sum=image[i]+(i ? image[i-1]:0)+(i+1<n ? image[i+1]:0);
        require(out[i]==sum,"rank-one worker clipped a partition boundary");
    }
    set_num_threads(1);
}
} // namespace

int main() {
    shifts();guards();
    for(std::size_t rank=1;rank<=4;++rank){replay<std::uint8_t>(rank);replay<std::uint16_t>(rank);}
    workers();
    std::cout<<"N-D rank neighborhood, storage and worker checks passed\n";
}
