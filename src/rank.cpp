#include "slimcv/rank.hpp"
#include "slimcv/runtime.hpp"
#include "execution.hpp"
#include "half.hpp"
#ifdef SLIMCV_AVX2
#include "rank_simd.hpp"
#endif
#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>
namespace slimcv {
#ifdef SLIMCV_AVX2
namespace simd {
std::size_t rank_histogram_normalized_i32(const std::int32_t*,void*,std::size_t,double,bool);
std::size_t rank_equalize_3x3_u8(const std::uint8_t*,const std::uint8_t*,std::ptrdiff_t,
                               std::uint8_t*,std::size_t,const std::uint8_t*);
}
#endif
namespace {
unsigned first(std::uint64_t word) {
    assert(word != 0);
    return unsigned(std::countr_zero(word));
}
unsigned last(std::uint64_t word) {
    assert(word != 0);
    return unsigned(std::bit_width(word) - 1);
}
struct Run {std::ptrdiff_t plane,row,col;std::size_t count;};
struct Plan {std::vector<Run> initial,enter[3],leave[3];};
Plan plan(const RankView& v) {
    Plan result;
    const auto& f=v.footprint_shape;
    const auto active=[&](std::ptrdiff_t p,std::ptrdiff_t r,std::ptrdiff_t c){return p>=0 && r>=0 && c>=0 && std::size_t(p)<f[0] && std::size_t(r)<f[1] && std::size_t(c)<f[2] && v.footprint[(std::size_t(p)*f[1]+std::size_t(r))*f[2]+std::size_t(c)]!=0;};
    const auto append=[](std::vector<Run>& runs,std::ptrdiff_t p,std::ptrdiff_t r,std::ptrdiff_t c){
        if(!runs.empty() && runs.back().plane==p && runs.back().row==r && runs.back().col+std::ptrdiff_t(runs.back().count)==c)++runs.back().count;
        else runs.push_back({p,r,c,1});
    };
    for(std::size_t p=0;p<f[0];++p)for(std::size_t r=0;r<f[1];++r)for(std::size_t c=0;c<f[2];++c) {
        if(!active(p,r,c))continue;
        const auto pp=std::ptrdiff_t(p)-v.center[0],rr=std::ptrdiff_t(r)-v.center[1],cc=std::ptrdiff_t(c)-v.center[2];
        append(result.initial,pp,rr,cc);
        for(int axis=1;axis<3;++axis) {
            if(!active(std::ptrdiff_t(p),std::ptrdiff_t(r)+(axis==1),std::ptrdiff_t(c)+(axis==2)))append(result.enter[axis],pp,rr,cc);
            if(!active(std::ptrdiff_t(p),std::ptrdiff_t(r)-(axis==1),std::ptrdiff_t(c)-(axis==2)))append(result.leave[axis],pp,rr,cc);
        }
    }
    return result;
}
// The numerator is at most 255 * 255, even when the center is outside
// the window's range. With a 16-bit shift, the product fits in uint32_t
// and rounding the reciprocal down misses by at most one.
constexpr unsigned autolevel_shift=16;
constexpr auto autolevel_multipliers=[] {
    std::array<std::uint32_t,256> mul{};
    for(unsigned span=1;span<mul.size();++span)
        mul[span]=(std::uint32_t{1}<<autolevel_shift)/span;
    return mul;
}();

std::int64_t autolevel_byte(std::int64_t delta,unsigned span) {
    const auto numerator=255u*std::uint32_t(delta<0 ? -delta:delta);
    const auto estimate=(numerator*autolevel_multipliers[span])>>autolevel_shift;
    const auto quotient=std::int64_t(estimate+(numerator-estimate*span>=span));
    return delta<0 ? -quotient:quotient;
}

struct Histogram {
    std::size_t limit;
    std::vector<std::int64_t> counts;
    std::vector<std::uint64_t> bits,summary;
    // Allocated only for equalize: bounded 64-bin block sums avoid scanning
    // every occupied uint16 bin for each center. Old operations pay no update.
    std::vector<std::int64_t> prefix_blocks;
    // Percentile mean/sum need whole-bin weighted prefixes. Existing
    // operations allocate/update none of these additional blocks.
    std::vector<std::int64_t> weighted_blocks;
    std::uint64_t root=0;
    std::int64_t sum=0,pop=0;
    explicit Histogram(std::size_t bins,bool extrema,bool prefix=false,bool weighted=false,bool counts_only=false):limit(bins),counts(extrema ? bins:0),bits(extrema && !counts_only ? (bins+63)/64:0),summary(extrema && !counts_only ? (bins+4095)/4096:0),prefix_blocks(prefix ? (bins+63)/64:0),weighted_blocks(weighted ? (bins+63)/64:0){}
    template<bool Prefix,bool CountsOnly=false> void add(std::uint32_t value,std::int64_t count) {
        pop+=count;
        // Opcode16 queries only counts/pop. Keep its full-bin counters and
        // existing bounds check, without maintaining unused extrema or sums.
        if constexpr(CountsOnly) {
            static_assert(!Prefix);
            if(value>=limit)throw std::invalid_argument("aliased rank image exceeded histogram bounds");
            counts[value]+=count;
            return;
        }
        sum+=std::int64_t(value)*count;
        if(value>=limit)throw std::invalid_argument("aliased rank image exceeded histogram bounds");
        if(counts.empty())return;
        const auto before=counts[value];counts[value]+=count;
        if constexpr(Prefix){prefix_blocks[value/64]+=count;if(!weighted_blocks.empty())weighted_blocks[value/64]+=std::int64_t(value)*count;}
        if((before==0)==(counts[value]==0))return;
        const auto word=value/64,group=word/64;const auto old=bits[word];
        if(counts[value])bits[word]|=std::uint64_t{1}<<(value%64);else bits[word]&=~(std::uint64_t{1}<<(value%64));
        if(bool(old)==bool(bits[word]))return;
        if(bits[word])summary[group]|=std::uint64_t{1}<<(word%64);else summary[group]&=~(std::uint64_t{1}<<(word%64));
        if(summary[group])root|=std::uint64_t{1}<<group;else root&=~(std::uint64_t{1}<<group);
    }
    double equalize(std::uint32_t center)const {
        if(!pop)return 0.;
        std::int64_t cumulative=0;
        const auto block=center/64;
#ifdef SLIMCV_AVX2
        if(has_avx2()) {
            cumulative=simd::rank_count_prefix(prefix_blocks.data(),block);
            cumulative+=simd::rank_count_prefix(counts.data()+block*64,center%64+1);
        } else
#endif
        {
            for(std::size_t i=0;i<block;++i)cumulative+=prefix_blocks[i];
            for(std::size_t i=block*64;i<=center;++i)cumulative+=counts[i];
        }
        // Cython multiplies integers before converting for division.
        return double(std::int64_t(limit-1)*cumulative)/double(pop);
    }
    std::int64_t four_blocks(const std::vector<std::int64_t>& blocks,std::size_t start)const {
#ifdef SLIMCV_AVX2
        if(has_avx2())return simd::rank_count_prefix(blocks.data()+start,4);
#endif
        return blocks[start]+blocks[start+1]+blocks[start+2]+blocks[start+3];
    }
    std::size_t crossing(double target,bool strict,bool reverse=false)const {
        if(!pop)return 0;
        if(target<=0)return strict ? std::size_t(integer(reverse ? RankOperation::maximum:RankOperation::minimum)):(reverse ? limit-1:0);
        // The original strict scans retain their initialized0 on no crossing.
        if(target>=double(pop))return strict ? 0:std::size_t(integer(reverse ? RankOperation::minimum:RankOperation::maximum));
        const auto hit=[&](std::int64_t value){return strict ? double(value)>target:double(value)>=target;};
        std::int64_t cumulative=0;
        if(!reverse) {
            std::size_t block=0;
            while(block<prefix_blocks.size()) {
                if(block+4<=prefix_blocks.size()) {
                    const auto chunk=four_blocks(prefix_blocks,block);
                    if(!hit(cumulative+chunk)){cumulative+=chunk;block+=4;continue;}
                }
                const auto next=cumulative+prefix_blocks[block];
                if(hit(next))for(auto i=block*64;i<std::min(limit,(block+1)*64);++i){cumulative+=counts[i];if(hit(cumulative))return i;}
                cumulative=next;++block;
            }
        } else {
            auto block=prefix_blocks.size();
            while(block) {
                if(block>=4) {
                    const auto chunk=four_blocks(prefix_blocks,block-4);
                    if(!hit(cumulative+chunk)){cumulative+=chunk;block-=4;continue;}
                }
                --block;const auto next=cumulative+prefix_blocks[block];
                if(hit(next))for(auto i=std::min(limit,(block+1)*64);i>block*64;){--i;cumulative+=counts[i];if(hit(cumulative))return i;}
                cumulative=next;
            }
        }
        return 0;
    }
    struct Aggregate {std::int64_t count=0,weighted=0;};
    Aggregate range(std::size_t lo,std::size_t hi)const {
        Aggregate result;
        const auto edge=[&](std::size_t begin,std::size_t end) {
#ifdef SLIMCV_AVX2
            if(has_avx2()) {
                simd::rank_weighted_prefix(counts.data()+begin,end-begin,begin,result.count,result.weighted);
                return;
            }
#endif
            for(auto i=begin;i<end;++i){result.count+=counts[i];result.weighted+=counts[i]*std::int64_t(i);}
        };
        const auto first=std::min(hi,((lo+63)/64)*64);
        edge(lo,first);lo=first;
        const auto blocks=(hi-lo)/64;
#ifdef SLIMCV_AVX2
        if(has_avx2()) {
            result.count+=simd::rank_count_prefix(prefix_blocks.data()+lo/64,blocks);
            result.weighted+=simd::rank_count_prefix(weighted_blocks.data()+lo/64,blocks);
        } else
#endif
        for(std::size_t b=lo/64;b<lo/64+blocks;++b){result.count+=prefix_blocks[b];result.weighted+=weighted_blocks[b];}
        lo+=blocks*64;edge(lo,hi);return result;
    }
    std::int64_t bilateral(RankOperation op,std::int64_t center,std::ptrdiff_t s0,std::ptrdiff_t s1)const {
        // Upstream returns before evaluating either possibly extreme radius.
        if(!pop)return 0;
        // Clip the strict predicate without forming center +/- signed radius.
        // Every subtraction below is first bounded to the histogram domain.
        const auto last=std::int64_t(limit-1);
        const auto lo=s1>center ? std::size_t{0} : s1<=center-last ? limit:std::size_t(center-s1+1);
        const auto hi=s0<=-center ? std::size_t{0} : s0>=std::int64_t(limit)-center ? limit:std::size_t(center+s0);
        if(lo>=hi)return 0;
        const auto values=range(lo,hi);
        if(op==RankOperation::pop_bilateral)return values.count;
        // Feedback histograms can contain a zero selected count and a nonzero
        // signed weighted sum. Cython's guard still writes zero in that case.
        return values.count ? (op==RankOperation::mean_bilateral ? values.weighted/values.count:values.weighted):0;
    }
    Aggregate membership_prefix(double target,bool inclusive)const {
        if(target<0 || (!inclusive && target==0))return {};
        if(inclusive && target>=double(pop))return {pop,weighted_blocks.empty() ? 0:sum};
        const auto take=[&](std::int64_t value){return inclusive ? double(value)<=target:double(value)<target;};
        Aggregate result;std::size_t block=0;
        while(block<prefix_blocks.size()) {
            if(block+4<=prefix_blocks.size()) {
                const auto chunk=four_blocks(prefix_blocks,block);
                if(take(result.count+chunk)){result.count+=chunk;if(!weighted_blocks.empty())result.weighted+=four_blocks(weighted_blocks,block);block+=4;continue;}
            }
            if(take(result.count+prefix_blocks[block])) {
                result.count+=prefix_blocks[block];if(!weighted_blocks.empty())result.weighted+=weighted_blocks[block];++block;continue;
            }
            for(auto i=block*64;i<std::min(limit,(block+1)*64);++i) {
                if(!take(result.count+counts[i]))return result;
                result.count+=counts[i];if(!weighted_blocks.empty())result.weighted+=counts[i]*std::int64_t(i);
            }
            ++block;
        }
        return result;
    }
    Aggregate selected(double p0,double p1)const {
        if(!pop)return {};
        if(p0==0 && p1==1)return {pop,sum};
        const auto lower=membership_prefix(p0*double(pop),false),upper=membership_prefix(p1*double(pop),true);
        return {upper.count-lower.count,upper.weighted-lower.weighted};
    }
    std::int64_t percentile_integer(RankOperation op,std::int64_t center,double p0,double p1)const {
        if(!pop)return 0;
        if(op==RankOperation::percentile)return p0==1 ? integer(RankOperation::maximum):std::int64_t(crossing(p0*double(pop),true));
        if(op==RankOperation::threshold_percentile)return std::int64_t(limit-1)*(center>=std::int64_t(crossing(p0*double(pop),false)));
        if(op==RankOperation::mean_percentile || op==RankOperation::pop_percentile || op==RankOperation::sum_percentile) {
            const auto values=selected(p0,p1);
            if(op==RankOperation::pop_percentile)return values.count;
            return values.count ? (op==RankOperation::mean_percentile ? values.weighted/values.count:values.weighted):0;
        }
        const bool strict=op!=RankOperation::gradient_percentile;
        const auto low=std::int64_t(crossing(p0*double(pop),strict)),high=std::int64_t(crossing((1.-p1)*double(pop),strict,true));
        if(op==RankOperation::gradient_percentile)return high-low;
        if(op==RankOperation::autolevel_percentile) {
            if(high<=low)return high-low;
            const auto delta=std::clamp(center,low,high)-low;
            if(limit==256)return autolevel_byte(delta,unsigned(high-low));
            return std::int64_t(limit-1)*delta/(high-low);
        }
        return high-center<center-low ? high:low;
    }
    template<class F> void occupied(F visit)const {
        auto groups=root;
        while(groups) {
            const auto group=first(groups);groups&=groups-1;
            auto words=summary[group];
            while(words) {
                const auto word=group*64+first(words);words&=words-1;
                auto values=bits[word];
                while(values) {
                    const auto index=word*64+first(values);values&=values-1;
                    if(!visit(index,counts[index]))return;
                }
            }
        }
    }
    std::int64_t majority()const {
        if(!pop)return 0;
        std::int64_t votes=counts[0],candidate=0;
#ifdef SLIMCV_AVX2
        if(has_avx2()) {
            std::uint32_t indices[4];std::size_t n=0;
            occupied([&](std::size_t index,std::int64_t){
                if(!index)return true;
                indices[n++]=std::uint32_t(index);
                if(n==4){simd::rank_majority4(counts.data(),indices,votes,candidate);n=0;}
                return true;
            });
            for(std::size_t i=0;i<n;++i)if(counts[indices[i]]>votes){votes=counts[indices[i]];candidate=indices[i];}
            return candidate;
        }
#endif
        // Independent source decision; do not alias modal's signed-feedback
        // admission or its initialization/tie semantics into this operation.
        occupied([&](std::size_t index,std::int64_t count){if(index && count>votes){votes=count;candidate=std::int64_t(index);}return true;});
        return candidate;
    }
    std::int64_t otsu()const {
        if(!pop)return 0;
        std::int64_t q1=counts[0],mu1=0,candidate=0;double best=0.;
        const auto score=[&](std::size_t index,std::int64_t q,std::int64_t moment){
            if(q==pop)return false; // source breaks before updating mu1
            q1=q;mu1=moment;
            const auto mu2=sum-mu1;
            const double remaining=double(pop)-double(q1);
            // In pinned Cython mu2*q1 is an INT64 product BEFORE promotion.
            // Preserve this expression tree and ascending FP evaluation order.
            const double t=remaining*double(mu1)-double(mu2*q1);
            const double sigma=(t*t)/(double(q1)*remaining);
            if(sigma>best){best=sigma;candidate=std::int64_t(index);}
            return true;
        };
#ifdef SLIMCV_AVX2
        if(has_avx2()) {
            std::uint32_t indices[4];std::size_t n=0;bool stopped=false;
            occupied([&](std::size_t index,std::int64_t){
                if(!index)return true;
                indices[n++]=std::uint32_t(index);
                if(n==4) {
                    std::int64_t q[4],moment[4];
                    simd::rank_decision_prefix4(counts.data(),indices,q1,mu1,q,moment);
                    for(std::size_t lane=0;lane<4;++lane)if(!score(indices[lane],q[lane],moment[lane])){stopped=true;return false;}
                    n=0;
                }
                return true;
            });
            if(!stopped)for(std::size_t i=0;i<n;++i){const auto index=indices[i];const auto count=counts[index];if(!score(index,q1+count,mu1+std::int64_t(index)*count))break;}
            return candidate;
        }
#endif
        occupied([&](std::size_t index,std::int64_t count){return !index || score(index,q1+count,mu1+std::int64_t(index)*count);});
        return candidate;
    }
    double entropy()const {
        double result=0.;
        if(pop)occupied([&](std::size_t,std::int64_t count){
            const double p=double(count)/double(pop);
            // Pinned Cython uses natural C log, ascending bins, this literal
            // and this operation order. Do not reassociate or use log2.
            if(p>0)result-=p*std::log(p)/0.6931471805599453;
            return true;
        });
        return result;
    }
    std::int64_t geometric_mean(const std::vector<double>& logarithms)const {
        if(!pop)return 0;
        double total=0.;
        occupied([&](std::size_t index,std::int64_t count){total+=double(count)*logarithms[index];return true;});
        const double value=std::exp(total/double(pop))-1.;
        // interpolation.pxd's round: ties away from zero, then C truncation.
        return std::int64_t(value>0 ? value+.5:value-.5);
    }
    std::int64_t noise(std::uint32_t center)const {
        if(counts[center])return 0;
        std::size_t lower=0,upper=limit-1;
        const auto word=center/64,group=word/64,bit=center%64;
        auto below=bit ? bits[word]&((std::uint64_t{1}<<bit)-1):0;
        if(below)lower=word*64+last(below);
        else {
            auto words=word%64 ? summary[group]&((std::uint64_t{1}<<(word%64))-1):0;
            auto g=group;
            if(!words) {
                const auto groups=group ? root&((std::uint64_t{1}<<group)-1):0;
                if(groups){g=last(groups);words=summary[g];}
            }
            if(words){const auto w=g*64+last(words);lower=w*64+last(bits[w]);}
        }
        auto above=bit==63 ? 0:bits[word]&(~std::uint64_t{0}<<(bit+1));
        if(above)upper=word*64+first(above);
        else {
            auto words=word%64==63 ? 0:summary[group]&(~std::uint64_t{0}<<(word%64+1));
            auto g=group;
            if(!words) {
                const auto groups=group==63 ? 0:root&(~std::uint64_t{0}<<(group+1));
                if(groups){g=first(groups);words=summary[g];}
            }
            if(words){const auto w=g*64+first(words);upper=w*64+first(bits[w]);}
        }
        return std::int64_t(std::min(std::size_t(center)-lower,upper-std::size_t(center)));
    }
    bool median(std::int64_t& selected)const {
        selected=0;
        if(!pop)return true;
        if(!prefix_blocks.empty()) {
            const std::int64_t target=pop/2;
            std::int64_t cumulative=0;
            std::size_t block=0;
            while(block<prefix_blocks.size()) {
                if(block+4<=prefix_blocks.size()) {
                    const auto chunk=four_blocks(prefix_blocks,block);
                    if(cumulative+chunk<=target){cumulative+=chunk;block+=4;continue;}
                }
                const auto next=cumulative+prefix_blocks[block];
                if(next>target) {
                    const auto stop=std::min(limit,(block+1)*64);
                    for(auto i=block*64;i<stop;++i) {
                        cumulative+=counts[i];
                        if(cumulative>target){selected=std::int64_t(i);return true;}
                    }
                }
                cumulative=next;++block;
            }
            return false;
        }
        double remaining=double(pop)/2.;bool store=false;
        // Feedback counts may be negative: the CDF is not monotone. Visit
        // occupied bins in order and retain the first crossing, or no store.
        occupied([&](std::size_t index,std::int64_t count){remaining-=double(count);if(remaining<0){selected=std::int64_t(index);store=true;return false;}return true;});
        return store;
    }
    std::int64_t integer(RankOperation op)const {
        if(op==RankOperation::pop)return pop;
        if(!pop)return 0.;
        if(op==RankOperation::sum)return sum;
        if(!root)return 0.;
        if(op==RankOperation::gradient)return integer(RankOperation::maximum)-integer(RankOperation::minimum);
        if(op==RankOperation::median) {
            std::int64_t selected;median(selected);
            return selected;
        }
        if(op==RankOperation::modal) {
            std::int64_t maximum=0,selected=0;
            occupied([&](std::size_t index,std::int64_t count){if(count>maximum){maximum=count;selected=std::int64_t(index);}return true;});
            return selected;
        }
        const auto group=op==RankOperation::minimum ? first(root):last(root);
        const auto word=group*64+(op==RankOperation::minimum ? first(summary[group]):last(summary[group]));
        return std::int64_t(word*64+(op==RankOperation::minimum ? first(bits[word]):last(bits[word])));
    }
};
template<class T,bool Prefix,bool CountsOnly>
void update_samples(Histogram& hist,const void* image,const std::uint8_t* mask,std::size_t index,
                    std::size_t n,int sign,bool live_words) {
    const auto read=[](const unsigned char* p){T value;std::memcpy(&value,p,sizeof(T));return value;};
    const auto* data=static_cast<const unsigned char*>(image)+index*sizeof(T);
    if(!mask && hist.counts.empty() && !live_words) {
        std::uint64_t sum=0;
#ifdef SLIMCV_AVX2
        if(n>=32/sizeof(T) && has_avx2())sum=simd::rank_sum(data,n,sizeof(T)==2);
        else
#endif
        for(std::size_t i=0;i<n;++i)sum+=read(data+i*sizeof(T));
        hist.pop+=std::int64_t(n)*sign;hist.sum+=std::int64_t(sum)*sign;return;
    }
    std::size_t i=0;
#ifdef SLIMCV_AVX2
    constexpr auto width=32/sizeof(T);
    if(!mask && n>=width && has_avx2()) {
        for(;i+width<=n;i+=width) {
            std::uint32_t value;
            if(simd::rank_uniform(data+i*sizeof(T),sizeof(T)==2,value))hist.add<Prefix,CountsOnly>(value,std::int64_t(width)*sign);
            else for(std::size_t j=0;j<width;++j)hist.add<Prefix,CountsOnly>(read(data+(i+j)*sizeof(T)),sign);
        }
    }
#endif
    for(;i<n;++i)if(!mask || mask[index+i])hist.add<Prefix,CountsOnly>(read(data+i*sizeof(T)),sign);
}
template<class T,bool Prefix,bool CountsOnly=false> void update(Histogram& hist,const RankView& v,const std::vector<Run>& runs,std::ptrdiff_t p,std::ptrdiff_t r,std::ptrdiff_t c,int sign,int row_adjust=0,int col_adjust=0) {
    for(const auto& run:runs) {
        const auto pp=p+run.plane,rr=r+run.row+row_adjust,cc=c+run.col+col_adjust;
        if(pp<0 || rr<0 || std::size_t(pp)>=v.shape[0] || std::size_t(rr)>=v.shape[1])continue;
        const auto lo=std::max(std::ptrdiff_t{0},-cc),hi=std::min(std::ptrdiff_t(run.count),std::ptrdiff_t(v.shape[2])-cc);
        if(lo>=hi)continue;
        const auto index=(std::size_t(pp)*v.shape[1]+std::size_t(rr))*v.shape[2]+std::size_t(cc+lo);
        update_samples<T,Prefix,CountsOnly>(hist,v.image,v.mask,index,std::size_t(hi-lo),sign,v.uint16 && v.serial_alias);
    }
}
template<class T,class Value> void store(unsigned char* out,Value value) {
    T result;
    if constexpr(std::is_integral_v<T> && std::is_floating_point_v<Value>)result=T(std::int64_t(value));else result=T(value);
    std::memcpy(out,&result,sizeof(result));
}
// Geometry and traversal order do not affect the histogram queries. In
// particular, share the original integer CDF, rounding and raw store rules.
struct HistogramQuery {
    RankOperation op;
    const std::vector<double>& logarithms;
    std::size_t depth;
    bool domain_only;
    double p0,p1;
    std::ptrdiff_t s0,s1;

    Histogram histogram(std::size_t bins,bool prefix,bool counts_only) const {
        const bool weighted=op==RankOperation::mean_percentile || op==RankOperation::subtract_mean_percentile || op==RankOperation::sum_percentile || (int(op)>=26 && int(op)<=28);
        const bool counts=op!=RankOperation::mean && op!=RankOperation::sum && op!=RankOperation::pop && op!=RankOperation::threshold && op!=RankOperation::subtract_mean;
        return Histogram(bins,counts,prefix,weighted,counts_only);
    }

    template<class T,class View>
    void write(const Histogram& hist,const View& v,unsigned char* out,std::size_t index) const {
        const auto emit=[&](auto value){
            if(domain_only) {
                const double truncated=std::trunc(double(value));
                const double maximum=v.output_type==PixelType::uint16 ? 65535.:255.;
                if(!std::isfinite(truncated) || truncated<0 || truncated>maximum)
                    throw std::invalid_argument(op==RankOperation::subtract_mean_percentile ?
                        "subtract_mean_percentile unsigned conversion outside defined coverage":
                        "subtract_mean unsigned conversion outside defined coverage");
                return;
            }
            switch(v.output_type) {
                case PixelType::boolean:case PixelType::uint8:store<std::uint8_t>(out,value);break;
                case PixelType::uint16:store<std::uint16_t>(out,value);break;
                case PixelType::float32:store<float>(out,value);break;
                case PixelType::float64:store<double>(out,value);break;
                default:break;
            }
        };
        if(op==RankOperation::windowed_histogram) {
            const double scale=hist.pop ? 1./double(hist.pop):0.;
            const auto emit_vector=[&](auto tag) {
                using O=decltype(tag);
                std::size_t i=0;
#ifdef SLIMCV_AVX2
                if constexpr(std::is_floating_point_v<O>)
                    if(has_avx2() && hist.pop<=std::numeric_limits<std::int32_t>::max())
                        i=simd::rank_histogram_normalized(hist.counts.data(),out,depth,scale,sizeof(O)==4);
#endif
                for(;i<depth;++i)store<O>(out+i*sizeof(O),double(hist.counts[i])*scale);
            };
            switch(v.output_type) {
                case PixelType::boolean:case PixelType::uint8:emit_vector(std::uint8_t{});break;
                case PixelType::uint16:emit_vector(std::uint16_t{});break;
                case PixelType::float32:emit_vector(float{});break;
                case PixelType::float64:emit_vector(double{});break;
                default:break;
            }
            return;
        }
        if(op==RankOperation::mean)emit(hist.pop ? double(hist.sum)/double(hist.pop):0.);
        else if(op==RankOperation::entropy)emit(hist.entropy());
        else if(op==RankOperation::geometric_mean)emit(hist.geometric_mean(logarithms));
        else if(op==RankOperation::median){std::int64_t selected;if(hist.median(selected))emit(selected);}
        else if(op==RankOperation::otsu)emit(hist.otsu());
        else if(op==RankOperation::majority)emit(hist.majority());
        else if(int(op)>=9) {
            // Radius hooks may change uint16 pixels after bins/buffers were
            // captured. A zero bilateral population never indexes those bins.
            const bool bilateral=int(op)>=26 && int(op)<=28;
            if(bilateral && !hist.pop){emit(std::int64_t{0});return;}
            T pixel;
            std::memcpy(&pixel,static_cast<const unsigned char*>(v.image)+index*sizeof(T),sizeof(T));
            // Bilateral uses g only in a clipped interval comparison,
            // never as hist[g]. A masked center may exceed captured bins.
            if(pixel>=v.bins && !bilateral)throw std::invalid_argument("rank center exceeded histogram bounds");
            if(bilateral)emit(hist.bilateral(op,pixel,s0,s1));
            else if(int(op)>=17) {
                if(op==RankOperation::subtract_mean_percentile) {
                    const auto values=hist.selected(p0,p1);
                    emit(values.count ? double(std::int64_t(pixel)-values.weighted/values.count)*.5+double(v.bins/2):0.);
                } else emit(hist.percentile_integer(op,pixel,p0,p1));
            }
            else if(op==RankOperation::threshold)emit(hist.pop && double(pixel)>double(hist.sum)/double(hist.pop) ? std::int64_t{1}:std::int64_t{0});
            else if(op==RankOperation::noise_filter)emit(hist.noise(pixel));
            else if(op==RankOperation::subtract_mean)emit(hist.pop ? ((double(pixel)-double(hist.sum)/double(hist.pop))/2.+double(v.bins/2))-1.:0.);
            else if(op==RankOperation::equalize)emit(hist.equalize(pixel));
            else {
                const auto low=hist.integer(RankOperation::minimum),high=hist.integer(RankOperation::maximum),g=std::int64_t(pixel);
                if(op==RankOperation::autolevel) {
                    // Signed integer division truncates toward zero even
                    // for floating outputs. Integer stores wrap separately.
                    if(high<=low)emit(std::int64_t{0});
                    else if(v.bins==256)emit(autolevel_byte(g-low,unsigned(high-low)));
                    else emit(std::int64_t(v.bins-1)*(g-low)/(high-low));
                } else emit(hist.pop ? (high-g<g-low ? high:low):std::int64_t{0});
            }
        }
        else emit(hist.integer(op));
    }
};
template<class T,bool Prefix=false,bool CountsOnly=false> void process(const RankView& v,RankOperation op,const Plan& prepared,std::size_t begin,std::size_t end,const std::vector<double>& logarithms={},std::size_t depth=0,bool domain_only=false,double p0=0.,double p1=1.,std::ptrdiff_t s0=0,std::ptrdiff_t s1=0) {
    const HistogramQuery query{op,logarithms,depth,domain_only,p0,p1,s0,s1};
    while(begin<end) {
        const auto p=begin/v.shape[1],start=begin%v.shape[1],finish=std::min(v.shape[1],start+end-begin);
        auto hist=query.histogram(v.bins,Prefix,CountsOnly);
        auto r=std::ptrdiff_t(start),c=std::ptrdiff_t{0};
        update<T,Prefix,CountsOnly>(hist,v,prepared.initial,p,r,c,1);
        const auto write=[&](){
            auto* out=static_cast<unsigned char*>(v.output)+std::ptrdiff_t(p)*v.output_strides[0]+r*v.output_strides[1]+c*v.output_strides[2];
            query.write<T>(hist,v,out,(p*v.shape[1]+std::size_t(r))*v.shape[2]+std::size_t(c));
        };
        write();bool east=true;
        while(true) {
            if(east)for(c=1;c<std::ptrdiff_t(v.shape[2]);++c) {
                update<T,Prefix,CountsOnly>(hist,v,prepared.enter[2],p,r,c,1);update<T,Prefix,CountsOnly>(hist,v,prepared.leave[2],p,r,c,-1,0,-1);write();
            }
            else for(c=std::ptrdiff_t(v.shape[2])-2;c>=0;--c) {
                update<T,Prefix,CountsOnly>(hist,v,prepared.leave[2],p,r,c,1);update<T,Prefix,CountsOnly>(hist,v,prepared.enter[2],p,r,c,-1,0,1);write();
            }
            c=east ? std::ptrdiff_t(v.shape[2])-1:0;
            if(++r>=std::ptrdiff_t(finish))break;
            update<T,Prefix,CountsOnly>(hist,v,prepared.enter[1],p,r,c,1);update<T,Prefix,CountsOnly>(hist,v,prepared.leave[1],p,r,c,-1,-1,0);write();east=!east;
        }
        begin=p*v.shape[1]+finish;
    }
}
}
namespace {
void validate(const RankView& view,RankOperation operation) {
    if(int(operation)<0 || int(operation)>12)throw std::invalid_argument("invalid rank operation");
    for(int axis=0;axis<3;++axis)if(!view.shape[axis] || !view.footprint_shape[axis] || view.center[axis]<0 || std::size_t(view.center[axis])>=view.footprint_shape[axis])throw std::invalid_argument("invalid rank dimensions or center");
    if(!view.image || !view.output || !view.footprint || view.bins<1 || view.bins>65536)throw std::invalid_argument("invalid rank buffers or bins");
    std::size_t pixels=1,footprint_pixels=1,span=0;
    const auto bound=std::size_t(std::numeric_limits<std::ptrdiff_t>::max());
    const auto itemsize=pixel_size(view.output_type);
    if(view.output_type!=PixelType::boolean && view.output_type!=PixelType::uint8 && view.output_type!=PixelType::uint16 && view.output_type!=PixelType::float32 && view.output_type!=PixelType::float64)throw std::invalid_argument("invalid rank output type");
    for(int axis=0;axis<3;++axis) {
        if(view.shape[axis]>bound/pixels || view.footprint_shape[axis]>bound/footprint_pixels)throw std::overflow_error("rank dimensions overflow");
        pixels*=view.shape[axis];footprint_pixels*=view.footprint_shape[axis];
        if(view.shape[axis]>1) {
            if(view.output_strides[axis]<=0 || std::size_t(view.output_strides[axis])>(bound-span)/(view.shape[axis]-1))throw std::overflow_error("rank output strides overflow");
            span+=(view.shape[axis]-1)*std::size_t(view.output_strides[axis]);
        }
    }
    if(pixels>bound/(view.uint16 ? 2:1) || span>bound-itemsize)throw std::overflow_error("rank buffer size overflow");
}
// Test exact destination element bytes against a contiguous read buffer.
// Bounding intervals cheaply reject the common disjoint case; row intervals
// avoid scanning each pixel for ordinary contiguous/pixel-vector output.
bool overlaps(const RankView& v,const void* input,std::size_t bytes,std::size_t pixel_bytes=0) {
    if(!input || !bytes)return false;
    const auto base=reinterpret_cast<std::uintptr_t>(v.output),low=reinterpret_cast<std::uintptr_t>(input);
    const auto maximum=std::numeric_limits<std::uintptr_t>::max();
    if(bytes>maximum-low)throw std::overflow_error("rank pointer range overflow");
    const auto high=low+bytes,item=pixel_bytes ? pixel_bytes:pixel_size(v.output_type);
    std::size_t span=item;
    for(int axis=0;axis<3;++axis)span+=(v.shape[axis]-1)*std::size_t(v.output_strides[axis]);
    if(span>maximum-base)throw std::overflow_error("rank pointer range overflow");
    if(base>=high || base+span<=low)return false;
    for(std::size_t p=0;p<v.shape[0];++p)for(std::size_t r=0;r<v.shape[1];++r) {
        const auto row=base+p*std::size_t(v.output_strides[0])+r*std::size_t(v.output_strides[1]);
        if(v.shape[2]==1 || std::size_t(v.output_strides[2])==item) {
            if(row<high && row+v.shape[2]*item>low)return true;
        } else {
            const auto step=std::size_t(v.output_strides[2]);
            // First possible store whose end is after low. This remains exact
            // for disjoint strided views sharing a bounding address interval.
            const auto c=low>=row+item ? (low-row-item)/step+1:0;
            if(c<v.shape[2] && row+c*step<high)return true;
        }
    }
    return false;
}
RankAliases aliases(const RankView& v) {
    const auto pixels=v.shape[0]*v.shape[1]*v.shape[2];
    return {overlaps(v,v.image,pixels*(v.uint16 ? 2:1)),overlaps(v,v.mask,pixels)};
}
// A sufficient injectivity certificate for arbitrary positive SDK strides.
// Uncertified layouts remain valid, but their stores must run serially.
bool independent_stores(const RankView& v,std::size_t pixel_bytes=0) {
    std::array<int,3> axes{0,1,2};
    std::sort(axes.begin(),axes.end(),[&](int a,int b){return v.output_strides[a]<v.output_strides[b];});
    auto span=pixel_bytes ? pixel_bytes:pixel_size(v.output_type);
    for(const auto axis:axes)if(v.shape[axis]>1) {
        const auto stride=std::size_t(v.output_strides[axis]);
        if(stride<span)return false;
        span+=(v.shape[axis]-1)*stride;
    }
    return true;
}
// The cursor tracks the count and optional weight strictly below its bin.
// Updates preserve that prefix even if the current bin becomes empty.
struct QuantileCursor {
    unsigned bin=0;
    std::uint32_t below=0;
    std::int64_t weight=0;

    template<bool Weighted>
    void seek(const std::uint32_t* counts,const std::uint64_t* bits,std::uint32_t rank) {
        if(below>rank) {
            unsigned block=bin/64;
            auto word=bits[block]&((std::uint64_t{1}<<(bin%64))-1);
            do {
                while(!word)word=bits[--block];
                const auto offset=last(word);
                word^=std::uint64_t{1}<<offset;
                bin=block*64+offset;
                below-=counts[bin];
                if constexpr(Weighted)weight-=std::int64_t(bin)*counts[bin];
            } while(below>rank);
        } else if(below+counts[bin]<=rank) {
            unsigned block=bin/64;
            auto word=bits[block]&(~std::uint64_t{1}<<(bin%64));
            do {
                below+=counts[bin];
                if constexpr(Weighted)weight+=std::int64_t(bin)*counts[bin];
                while(!word)word=bits[++block];
                bin=block*64+first(word);
                word&=word-1;
            } while(below+counts[bin]<=rank);
        }
    }
};

template<bool Sum, bool TrackBits, unsigned BlockSize, class BlockCount, bool TrackWeights,
         std::size_t Cursors, bool CursorWeights>
struct ByteHistogramState {
    static constexpr bool blocks = BlockSize != 0;
    static constexpr bool bins_needed = TrackBits || blocks;
    std::array<std::uint32_t, bins_needed ? 256 : 0> counts{};
    std::array<std::uint64_t, TrackBits ? 4 : 0> bits{};
    std::array<BlockCount, blocks ? 256 / (blocks ? BlockSize : 1) : 0> populations{};
    std::array<std::int64_t, TrackWeights ? 4 : 0> weights{};
    std::array<QuantileCursor, Cursors> cursors{};
    std::uint32_t pop = 0;
    std::int64_t sum = 0;

    template<bool Add> void update(unsigned value) {
        constexpr int delta = Add ? 1 : -1;
        if constexpr (Sum) sum += std::int64_t(value) * delta;
        if constexpr (bins_needed) counts[value] += delta;
        if constexpr (TrackBits) {
            const auto bit = std::uint64_t{1} << (value % 64);
            if constexpr (Add) bits[value / 64] |= bit;
            else if (!counts[value]) bits[value / 64] &= ~bit;
        }
        if constexpr (blocks) populations[value / BlockSize] += delta;
        if constexpr (TrackWeights) weights[value / 64] += std::int64_t(value) * delta;
        for (auto& cursor : cursors) {
            const auto change = delta * int(value < cursor.bin);
            cursor.below += change;
            if constexpr (CursorWeights) cursor.weight += std::int64_t(value) * change;
        }
    }
};

template<RankOperation Op, bool WideEqualize>
struct ByteHistogramTraits {
    using R=RankOperation;
    static constexpr bool selected=Op==R::mean_percentile || Op==R::pop_percentile ||
        Op==R::sum_percentile || Op==R::subtract_mean_percentile;
    static constexpr bool bilateral=Op==R::mean_bilateral || Op==R::sum_bilateral || Op==R::pop_bilateral;
    static constexpr bool weighted=(selected && Op!=R::pop_percentile) || Op==R::mean_bilateral || Op==R::sum_bilateral;
    static constexpr bool two_cursors=selected || Op==R::gradient_percentile ||
        Op==R::autolevel_percentile || Op==R::enhance_contrast_percentile;
    static constexpr bool quantile=two_cursors || Op==R::median || Op==R::percentile || Op==R::threshold_percentile;
    static constexpr bool sum_needed=(selected && weighted) || Op==R::sum || Op==R::mean ||
        Op==R::threshold || Op==R::subtract_mean || Op==R::otsu;
    static constexpr bool occupied=!quantile && !bilateral && Op!=R::equalize && !(
        Op==R::mean || Op==R::sum || Op==R::pop || Op==R::threshold || Op==R::subtract_mean);
    static constexpr unsigned block_size=Op==R::equalize ? 16:64;
    static constexpr bool blocks=Op==R::equalize || bilateral;
    using BlockCount=std::conditional_t<Op==R::equalize && !WideEqualize,std::uint16_t,std::uint32_t>;

    using State = ByteHistogramState<sum_needed, occupied || quantile, blocks ? block_size : 0,
        BlockCount, bilateral && weighted, two_cursors ? 2 : quantile ? 1 : 0, selected && weighted>;
};

template<RankOperation Op, bool WideEqualize = false>
struct ByteHistogram : ByteHistogramTraits<Op, WideEqualize>::State {
    using Traits = ByteHistogramTraits<Op, WideEqualize>;
    using State = typename Traits::State;
    using R = RankOperation;
    using State::bits;
    using State::counts;
    using State::cursors;
    using State::populations;
    using State::sum;
    using State::weights;
    static constexpr bool selected = Traits::selected;
    static constexpr bool bilateral = Traits::bilateral;
    static constexpr bool weighted = Traits::weighted;
    static constexpr bool two_cursors = Traits::two_cursors;
    static constexpr bool quantile = Traits::quantile;
    static constexpr unsigned block_size = Traits::block_size;

    template<class F> void visit(F use) const {
        for(unsigned block=0;block<4;++block) {
            auto word=bits[block];
            while(word) {
                const auto bin=block*64+first(word);
                if(!use(bin,counts[bin]))return;
                word&=word-1;
            }
        }
    }
    unsigned minimum() const {
        for(unsigned block=0;block<4;++block)if(bits[block])return block*64+first(bits[block]);
        return 0;
    }
    unsigned maximum() const {
        for(unsigned block=4;block--;)if(bits[block])return block*64+last(bits[block]);
        return 0;
    }
    std::int64_t noise(unsigned g) const {
        if(counts[g])return 0;
        const unsigned block=g/64;
        const auto split=~std::uint64_t{0}<<(g%64);
        unsigned lower=0,upper=255;
        if(const auto word=bits[block]&~split)lower=block*64+last(word);
        else for(auto b=block;b--;)if(bits[b]){lower=b*64+last(bits[b]);break;}
        if(const auto word=bits[block]&split)upper=block*64+first(word);
        else for(auto b=block+1;b<4;++b)if(bits[b]){upper=b*64+first(bits[b]);break;}
        return std::min(g-lower,upper-g);
    }
    Histogram::Aggregate prefix(unsigned end) const {
        Histogram::Aggregate result;
        const auto blocks_end=end/block_size;
        for(unsigned block=0;block<blocks_end;++block) {
            result.count+=populations[block];
            if constexpr(weighted)result.weighted+=weights[block];
        }
        for(unsigned bin=blocks_end*block_size;bin<end;++bin) {
            result.count+=counts[bin];
            if constexpr(weighted)result.weighted+=std::int64_t(bin)*counts[bin];
        }
        return result;
    }
    // Negative ranks encode the constant zero result of a scan with no
    // crossing. Inclusive membership takes all bins through a CDF tie.
    static std::array<std::int64_t,2> ranks(std::uint32_t pop,double p0,double p1) {
        if constexpr(Op==R::median)return {pop/2,0};
        else if constexpr(Op==R::percentile)return {p0==1 ? std::int64_t(pop)-1:std::int64_t(p0*pop),0};
        else if constexpr(Op==R::threshold_percentile)return {std::int64_t(std::ceil(p0*pop))-1,0};
        else if constexpr(selected)return {std::int64_t(std::ceil(p0*pop))-1,std::int64_t(p1*pop)};
        else if constexpr(Op==R::gradient_percentile)
            return {std::int64_t(std::ceil(p0*pop))-1,pop-std::int64_t(std::ceil((1.-p1)*pop))};
        else if constexpr(two_cursors)
            return {std::int64_t(p0*pop),std::int64_t(pop)-1-std::int64_t((1.-p1)*pop)};
        else return {};
    }
    std::int64_t crossing(unsigned cursor,std::int64_t rank,std::uint32_t population) {
        if(rank<0)return 0;
        if(rank>=population)return Op==R::gradient_percentile && cursor==1 ? 255:0;
        if(rank==0)return minimum();
        if(rank==population-1)return maximum();
        cursors[cursor].template seek<false>(counts.data(),bits.data(),std::uint32_t(rank));
        return cursors[cursor].bin;
    }
    Histogram::Aggregate membership(unsigned cursor,std::int64_t rank,std::uint32_t population) {
        if(rank<=0)return {};
        if(rank>=population)return {population,sum};
        if(rank==population-1) {
            const auto bin=maximum();
            const auto count=counts[bin];
            if constexpr(weighted)return {population-count,sum-std::int64_t(bin)*count};
            else return {population-count,0};
        }
        auto& current=cursors[cursor];
        current.template seek<weighted>(counts.data(),bits.data(),std::uint32_t(rank));
        return {current.below,current.weight};
    }

    template<bool Interior>
    auto value(std::uint32_t population,std::int64_t g,const std::array<std::int64_t,2>& rank,
               const std::vector<double>& logarithms,std::ptrdiff_t s0,std::ptrdiff_t s1,
               double* entropy_terms) {
        if constexpr(Op==R::mean || Op==R::subtract_mean) {
            if constexpr(!Interior)if(!population)return 0.;
            const double mean=double(sum)/double(population);
            if constexpr(Op==R::mean)return mean;
            else return ((double(g)-mean)/2.+128.)-1.;
        } else if constexpr(Op==R::equalize) {
            if constexpr(!Interior)if(!population)return 0.;
            return double(255*prefix(unsigned(g)+1).count)/double(population);
        } else if constexpr(Op==R::entropy || Op==R::geometric_mean) {
            double result=0.;
            if constexpr(!Interior)if(!population)return result;
            visit([&](unsigned bin,std::uint32_t count) {
                if constexpr(Op==R::entropy) {
                    if constexpr(Interior) {
                        if(entropy_terms) {
                            auto& term=entropy_terms[count];
                            if(term>0.) {
                                const double p=double(count)/double(population);
                                term=p*std::log(p)/0.6931471805599453;
                            }
                            result-=term;
                            return true;
                        }
                    }
                    const double p=double(count)/double(population);
                    result-=p*std::log(p)/0.6931471805599453;
                } else result+=double(count)*logarithms[bin];
                return true;
            });
            if constexpr(Op==R::geometric_mean) {
                const double mean=std::exp(result/double(population))-1.;
                return double(std::int64_t(mean>0 ? mean+.5:mean-.5));
            } else return result;
        } else if constexpr(selected || bilateral) {
            Histogram::Aggregate lo,hi;
            if(Interior || population) {
                if constexpr(selected) {
                    lo=membership(0,rank[0],population);
                    hi=membership(1,rank[1],population);
                } else {
                    const auto left=s1>g ? 0:s1<=g-255 ? 256:unsigned(g-s1+1);
                    const auto right=s0<=-g ? 0:s0>=256-g ? 256:unsigned(g+s0);
                    if(left<right){lo=prefix(left);hi=prefix(right);}
                }
            }
            const auto count=hi.count-lo.count,weight=hi.weighted-lo.weighted;
            if constexpr(Op==R::pop_percentile || Op==R::pop_bilateral)return count;
            else if constexpr(Op==R::subtract_mean_percentile)return count ? double(g-weight/count)*.5+128.:0.;
            else if constexpr(Op==R::mean_percentile || Op==R::mean_bilateral)return count ? weight/count:0;
            else return count ? weight:0;
        } else if constexpr(Op==R::noise_filter) {
            return noise(unsigned(g));
        } else {
            if constexpr(!Interior)if(!population)return std::int64_t{0};
            if constexpr(Op==R::pop)return std::int64_t(population);
            else if constexpr(Op==R::sum)return sum;
            else if constexpr(Op==R::threshold)return std::int64_t(double(g)>double(sum)/double(population));
            else if constexpr(Op==R::threshold_percentile)return std::int64_t(255)*(g>=crossing(0,rank[0],population));
            else if constexpr(Op==R::median || Op==R::percentile)return crossing(0,rank[0],population);
            else if constexpr(Op==R::minimum)return std::int64_t(minimum());
            else if constexpr(Op==R::maximum)return std::int64_t(maximum());
            else if constexpr(Op==R::modal || Op==R::majority) {
                std::int64_t mode=0;std::uint32_t votes=0;
                visit([&](unsigned bin,std::uint32_t count){if(count>votes){votes=count;mode=bin;}return true;});
                return mode;
            } else if constexpr(Op==R::otsu) {
                std::int64_t q=counts[0],moment=0,result=0;double best=0.;
                visit([&](unsigned bin,std::uint32_t count) {
                    if(!bin)return true;
                    q+=count;
                    if(q==population)return false;
                    moment+=std::int64_t(bin)*count;
                    const double remaining=double(population)-double(q);
                    const double t=remaining*double(moment)-double((sum-moment)*q);
                    const double score=(t*t)/(double(q)*remaining);
                    if(score>best){best=score;result=bin;}
                    return true;
                });
                return result;
            } else {
                std::int64_t lo,hi;
                if constexpr(quantile){lo=crossing(0,rank[0],population);hi=crossing(1,rank[1],population);}
                else {lo=minimum();hi=maximum();}
                if constexpr(Op==R::gradient || Op==R::gradient_percentile)return hi-lo;
                else if constexpr(Op==R::autolevel)return hi>lo ? autolevel_byte(g-lo,unsigned(hi-lo)):0;
                else if constexpr(Op==R::autolevel_percentile)
                    return hi>lo ? autolevel_byte(std::clamp(g,lo,hi)-lo,unsigned(hi-lo)):hi-lo;
                else return hi-g<g-lo ? hi:lo;
            }
        }
    }
};

struct ByteVectorHistogram {
    std::uint32_t pop=0;
    const std::size_t depth;
    alignas(64) std::int32_t counts[256];

    explicit ByteVectorHistogram(std::size_t depth):depth(depth) {
        std::fill_n(counts,depth,0);
    }
    template<bool Add> void update(unsigned value) {
        if(value<depth)counts[value]+=Add ? 1:-1;
    }
    static std::array<std::int64_t,2> ranks(std::uint32_t,double,double) {return {};}
};

struct BytePlan {
    std::vector<std::ptrdiff_t> enter,leave;
    std::vector<std::uint8_t> equalize_lut;
    std::uint32_t population=0;
    std::size_t depth=0;
};
BytePlan byte_plan(const RankView& v,const Plan& prepared,RankOperation op,std::size_t depth=0) {
    BytePlan result;
    if(v.uint16 || v.mask || v.serial_alias ||
       (depth ? depth>256:v.bins!=256) ||
       v.shape[0]!=1 || v.footprint_shape[0]!=1 ||
       (!depth && (v.footprint_shape[1]>v.shape[1] || v.footprint_shape[2]>v.shape[2])) ||
       v.footprint_shape[1]*v.footprint_shape[2]>std::size_t(std::numeric_limits<std::int32_t>::max()) ||
       !independent_stores(v))return result;
    const auto pixels=v.shape[1]*v.shape[2],footprint=v.footprint_shape[1]*v.footprint_shape[2];
    const auto width=pixel_size(v.output_type)*std::max(std::size_t{1},depth);
    if(overlaps(v,v.image,pixels,width) || overlaps(v,v.footprint,footprint,width))return result;
    for(const auto& run:prepared.initial)result.population+=std::uint32_t(run.count);
    if(!result.population)return result;
    result.depth=depth;
    if(op==RankOperation::equalize && v.output_type==PixelType::uint8) {
        result.equalize_lut.resize(std::size_t(result.population)+1);
        for(std::size_t count=0;count<result.equalize_lut.size();++count)
            result.equalize_lut[count]=std::uint8_t(double(255*std::uint64_t(count))/double(result.population));
    }
    if(v.footprint_shape[1]>v.shape[1] || v.footprint_shape[2]>v.shape[2])return result;
    const auto stride=std::ptrdiff_t(v.shape[2]);
    // Each horizontal run contributes one entering and one leaving endpoint.
    // Express both relative to the new center for an eastward step.
    for(const auto& run:prepared.enter[2])result.enter.push_back(run.row*stride+run.col);
    for(const auto& run:prepared.leave[2])result.leave.push_back(run.row*stride+run.col-1);
    return result;
}

// Keep the clipped-footprint walk shared by operators with the same histogram
// layout. Interior endpoint updates stay inline and retain their op ordering.
template<bool Add, bool TrackBins, class State>
#if defined(_MSC_VER)
__declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
void update_byte_clipped(State& hist, const std::uint8_t* image, std::ptrdiff_t rows,
    std::ptrdiff_t cols, const std::vector<Run>& runs, std::ptrdiff_t r, std::ptrdiff_t c,
    int dy, int dx) {
    for (const auto& run : runs) {
        const auto row = r + run.row + dy, col = c + run.col + dx;
        if (row < 0 || row >= rows) continue;
        const auto lo = std::max(std::ptrdiff_t{0}, -col);
        const auto hi = std::min(std::ptrdiff_t(run.count), cols - col);
        if (lo >= hi) continue;
        const auto count = std::uint32_t(hi - lo);
        hist.pop += Add ? count : -count;
        if constexpr (TrackBins)
            for (auto i = lo; i < hi; ++i) hist.template update<Add>(image[row * cols + (col + i)]);
    }
}

template<bool Vector,RankOperation Op,bool WideEqualize>
auto make_byte_hist(std::size_t depth) {
    if constexpr(Vector)return ByteVectorHistogram(depth);
    else return ByteHistogram<Op,WideEqualize>{};
}

template<class T>
void write_byte_bins(unsigned char* out,const std::int32_t* counts,std::size_t begin,
                     std::size_t depth,double scale) {
    for(auto i=begin;i<depth;++i)store<T>(out+i*sizeof(T),double(counts[i])*scale);
}

struct ErasedOutput {
    PixelType type;

    template<class Value> void write(unsigned char* out,Value value) const {
        if(type==PixelType::uint16)store<std::uint16_t>(out,value);
        else if(type==PixelType::float32)store<float>(out,value);
        else store<double>(out,value);
    }

    void write_bins(unsigned char* out,const std::int32_t* counts,std::size_t begin,
                    std::size_t depth,double scale) const {
        if(type==PixelType::uint16)write_byte_bins<std::uint16_t>(out,counts,begin,depth,scale);
        else if(type==PixelType::float32)write_byte_bins<float>(out,counts,begin,depth,scale);
        else write_byte_bins<double>(out,counts,begin,depth,scale);
    }
};

template<RankOperation Op,class O,bool WideEqualize=false,bool Constant=false>
void process_bytes(const RankView& v,const Plan& prepared,const BytePlan& fast,std::size_t begin,std::size_t end,
                   const std::vector<double>& logarithms,double p0,double p1,std::ptrdiff_t s0,std::ptrdiff_t s1,
                   RankOperation operation=Op) {
    if(begin==end)return;
    using R=RankOperation;
    auto hist=make_byte_hist<(Op==R::windowed_histogram),Op,WideEqualize>(fast.depth);
    const auto* image=static_cast<const std::uint8_t*>(v.image);
    const auto rows=std::ptrdiff_t(v.shape[1]),cols=std::ptrdiff_t(v.shape[2]);
    const auto top=v.center[1],bottom=rows-std::ptrdiff_t(v.footprint_shape[1])+top+1;
    const auto left=v.center[2],right=cols-std::ptrdiff_t(v.footprint_shape[2])+left;
    const auto fixed=hist.ranks(fast.population,p0,p1);
    const double inv_pop=(Op==R::windowed_histogram) ? 1./double(fast.population):0.;
    constexpr bool erased=std::is_same_v<O,ErasedOutput>;
    const ErasedOutput output{v.output_type};
#ifdef SLIMCV_AVX2
    const bool simd_vector=(Op==R::windowed_histogram) && erased &&
        output.type!=PixelType::uint16 && fast.depth>=4 && has_avx2();
#endif
    const auto* const enter=fast.enter.data();
    const auto* const leave=fast.leave.data();
    const auto* const equalize_lut=fast.equalize_lut.empty() ? nullptr:fast.equalize_lut.data();
    // Compute each term on its first actual use on this worker. This keeps
    // unused counts from setting floating-point status flags.
    std::vector<double> entropy_terms;
    if constexpr(Op==R::entropy)
        if(fast.population<=65536 && right>left &&
           std::ptrdiff_t(begin)<bottom && std::ptrdiff_t(end)>top)
            entropy_terms.resize(std::size_t(fast.population)+1,1.);
    const auto endpoints=fast.enter.size();
    auto r=std::ptrdiff_t(begin),c=std::ptrdiff_t{0};
    auto& state = [&]() -> auto& {
        if constexpr (Op == R::windowed_histogram) return hist;
        else return static_cast<typename std::decay_t<decltype(hist)>::State&>(hist);
    }();
    const auto clipped = [&]<bool Add>(std::bool_constant<Add>, const std::vector<Run>& runs, int dy, int dx) {
        update_byte_clipped<Add, Op != R::pop && !Constant>(
            state, image, rows, cols, runs, r, c, dy, dx);
    };
    constexpr std::true_type add{};
    constexpr std::false_type remove{};
    const auto emit_out=[&](unsigned char* dst,auto value) {
        if constexpr(erased)output.write(dst,value);
        else store<O>(dst,value);
    };
    const auto write=[&]<bool Interior>(std::bool_constant<Interior>,std::uint32_t population,const auto& ranks) {
        auto* out=static_cast<unsigned char*>(v.output)+r*v.output_strides[1]+c*v.output_strides[2];
        if constexpr(Op==R::windowed_histogram) {
            const double scale=Interior ? inv_pop:population ? 1./double(population):0.;
            std::size_t i=0;
#ifdef SLIMCV_AVX2
            if constexpr(erased)
                if(simd_vector)i=simd::rank_histogram_normalized_i32(hist.counts,out,fast.depth,scale,output.type==PixelType::float32);
#endif
            if constexpr(erased)output.write_bins(out,hist.counts,i,fast.depth,scale);
            else write_byte_bins<O>(out,hist.counts,i,fast.depth,scale);
        } else if constexpr(Constant) {
            // These endpoint ranks apply to every nonempty clipped window.
            emit_out(out,population ? 255:0);
        } else if constexpr(erased && Op==R::sum) {
            if (operation==R::sum) {
                emit_out(out,population ? hist.sum : std::int64_t{0});
            } else if (!population) {
                emit_out(out,0.);
            } else {
                const auto g=image[r*cols+c];
                const double mean=double(hist.sum)/double(population);
                if (operation==R::mean) emit_out(out,mean);
                else if (operation==R::threshold) emit_out(out,std::int64_t(double(g)>mean));
                else emit_out(out,((double(g)-mean)/2.+128.)-1.);
            }
        } else {
            const auto g=image[r*cols+c];
            if constexpr(Interior && Op==R::equalize && std::is_same_v<O,std::uint8_t>) {
                if(equalize_lut) {
                    store<O>(out,equalize_lut[hist.prefix(unsigned(g)+1).count]);
                    return;
                }
            }
            emit_out(out,hist.template value<Interior>(population,g,ranks,logarithms,s0,s1,
                entropy_terms.empty() ? nullptr:entropy_terms.data()));
        }
    };
    const auto edge=[&](){write(remove,hist.pop,hist.ranks(hist.pop,p0,p1));};
    const auto sweep=[&](auto east) {
        constexpr int step=east.value ? 1:-1;
        const auto stop=east ? cols:-1;
        const auto first=east ? left+1:right-1,last=east ? right:left;
        const auto* entering=east ? enter:leave;
        const auto* leaving=east ? leave:enter;
        const auto depart=[&] {clipped(remove,east ? prepared.leave[2]:prepared.enter[2],0,-step);};
        const auto arrive=[&] {clipped(add,east ? prepared.enter[2]:prepared.leave[2],0,0);};
        const auto move=[&]() {
            // Remove first for signed counts so they only represent one window.
            if constexpr(Op==R::windowed_histogram){depart();arrive();}
            else {arrive();depart();}
            edge();
        };
        c+=step;
        if(r>=top && r<bottom && right>left) {
            for(;c!=first;c+=step)move();
            for(;east ? c<=last:c>=last;c+=step) {
                if constexpr(Op!=R::pop && !Constant) {
                    const auto* center=image+r*cols+c+(east ? 0:1);
                    for(std::size_t i=0;i<endpoints;++i) {
                        if constexpr(Op==R::windowed_histogram) {
                            hist.template update<false>(center[leaving[i]]);
                            hist.template update<true>(center[entering[i]]);
                        } else {
                            hist.template update<true>(center[entering[i]]);
                            hist.template update<false>(center[leaving[i]]);
                        }
                    }
                }
                write(add,fast.population,fixed);
            }
        }
        for(;c!=stop;c+=step)move();
        c-=step;
    };
    clipped(add,prepared.initial,0,0);
    for(bool east=true;;east=!east) {
        edge();
        if(east)sweep(add);else sweep(remove);
        if(++r>=std::ptrdiff_t(end))break;
        if constexpr(Op==R::windowed_histogram)clipped(remove,prepared.leave[1],-1,0);
        clipped(add,prepared.enter[1],0,0);
        if constexpr(Op!=R::windowed_histogram)clipped(remove,prepared.leave[1],-1,0);
    }
}
struct FullCounts {
    std::uint32_t pop=0;
    alignas(64) std::int32_t counts[256]{};
    template<bool Add> void update(unsigned value) { counts[value]+=Add ? 1:-1; }
};
template<class O>
void windowed_histogram_bytes(const RankView& v,const Plan& prepared,const BytePlan& fast,
                              std::size_t begin,std::size_t end) {
    if(begin==end)return;
    const auto* image=static_cast<const std::uint8_t*>(v.image);
    const auto rows=std::ptrdiff_t(v.shape[1]),cols=std::ptrdiff_t(v.shape[2]);
    const auto top=v.center[1],bottom=rows-std::ptrdiff_t(v.footprint_shape[1])+top+1;
    const auto left=v.center[2],right=cols-std::ptrdiff_t(v.footprint_shape[2])+left;
    const auto depth=fast.depth;
    const auto col_stride=v.output_strides[2];
    const auto* const enter=fast.enter.data();
    const auto* const leave=fast.leave.data();
    const auto endpoints=fast.enter.size();
    const bool has_interior=!fast.enter.empty() && right>=left && bottom>top;
    const bool is_3x3=has_interior && v.footprint_shape[1]==3 && v.footprint_shape[2]==3 &&
        fast.population==9 && v.center[1]==1 && v.center[2]==1;
    const double inv_pop=1./double(fast.population);
    std::vector<O> lut(std::size_t(fast.population)+1);
    for(std::size_t k=0;k<=fast.population;++k) {
        const double val=double(k)*inv_pop;
        if constexpr(std::is_integral_v<O>)lut[k]=O(std::int64_t(val));
        else lut[k]=O(val);
    }
    const auto* const lut_ptr=lut.data();
#ifdef SLIMCV_AVX2
    const bool simd_border=std::is_floating_point_v<O> && depth>=4 && has_avx2();
#endif
    FullCounts col0{};
    update_byte_clipped<true,true>(col0,image,rows,cols,prepared.initial,std::ptrdiff_t(begin),0,0,0);
    FullCounts cur{};
    alignas(64) O scaled[256]{};
    const auto emit_border=[&](unsigned char* dst,const std::int32_t* cnt,std::uint32_t pop) {
        const double scale=pop ? 1./double(pop):0.;
        std::size_t i=0;
#ifdef SLIMCV_AVX2
        if constexpr(std::is_floating_point_v<O>)
            if(simd_border)i=simd::rank_histogram_normalized_i32(cnt,dst,depth,scale,sizeof(O)==4);
#endif
        write_byte_bins<O>(dst,cnt,i,depth,scale);
    };
    for(auto r=std::ptrdiff_t(begin);r<std::ptrdiff_t(end);++r) {
        cur.pop=col0.pop;
        std::memcpy(cur.counts,col0.counts,sizeof(cur.counts));
        auto* row_out=static_cast<unsigned char*>(v.output)+r*v.output_strides[1];
        if(has_interior && r>=top && r<bottom) {
            if(left==0) {
                for(std::size_t b=0;b<depth;++b)scaled[b]=lut_ptr[cur.counts[b]];
                std::memcpy(row_out,scaled,depth*sizeof(O));
            } else {
                emit_border(row_out,cur.counts,cur.pop);
                for(std::ptrdiff_t c=1;c<left;++c) {
                    update_byte_clipped<false,true>(cur,image,rows,cols,prepared.leave[2],r,c,0,-1);
                    update_byte_clipped<true,true>(cur,image,rows,cols,prepared.enter[2],r,c,0,0);
                    emit_border(row_out+c*col_stride,cur.counts,cur.pop);
                }
                update_byte_clipped<false,true>(cur,image,rows,cols,prepared.leave[2],r,left,0,-1);
                update_byte_clipped<true,true>(cur,image,rows,cols,prepared.enter[2],r,left,0,0);
                for(std::size_t b=0;b<depth;++b)scaled[b]=lut_ptr[cur.counts[b]];
                std::memcpy(row_out+left*col_stride,scaled,depth*sizeof(O));
            }
            if(is_3x3) {
                const auto* top_row=image+(r-1)*cols;
                const auto* mid_row=image+r*cols;
                const auto* bot_row=image+(r+1)*cols;
                for(auto c=left+1;c<=right;++c) {
                    const auto l0=top_row[c-2],l1=mid_row[c-2],l2=bot_row[c-2];
                    scaled[l0]=lut_ptr[--cur.counts[l0]];
                    scaled[l1]=lut_ptr[--cur.counts[l1]];
                    scaled[l2]=lut_ptr[--cur.counts[l2]];
                    const auto e0=top_row[c+1],e1=mid_row[c+1],e2=bot_row[c+1];
                    scaled[e0]=lut_ptr[++cur.counts[e0]];
                    scaled[e1]=lut_ptr[++cur.counts[e1]];
                    scaled[e2]=lut_ptr[++cur.counts[e2]];
                    std::memcpy(row_out+c*col_stride,scaled,depth*sizeof(O));
                }
            } else {
                for(auto c=left+1;c<=right;++c) {
                    const auto* center=image+r*cols+c;
                    for(std::size_t i=0;i<endpoints;++i) {
                        const auto lv=center[leave[i]];
                        scaled[lv]=lut_ptr[--cur.counts[lv]];
                    }
                    for(std::size_t i=0;i<endpoints;++i) {
                        const auto ev=center[enter[i]];
                        scaled[ev]=lut_ptr[++cur.counts[ev]];
                    }
                    std::memcpy(row_out+c*col_stride,scaled,depth*sizeof(O));
                }
            }
            for(auto c=right+1;c<cols;++c) {
                update_byte_clipped<false,true>(cur,image,rows,cols,prepared.leave[2],r,c,0,-1);
                update_byte_clipped<true,true>(cur,image,rows,cols,prepared.enter[2],r,c,0,0);
                emit_border(row_out+c*col_stride,cur.counts,cur.pop);
            }
        } else {
            emit_border(row_out,cur.counts,cur.pop);
            for(std::ptrdiff_t c=1;c<cols;++c) {
                update_byte_clipped<false,true>(cur,image,rows,cols,prepared.leave[2],r,c,0,-1);
                update_byte_clipped<true,true>(cur,image,rows,cols,prepared.enter[2],r,c,0,0);
                emit_border(row_out+c*col_stride,cur.counts,cur.pop);
            }
        }
        if(r+1<std::ptrdiff_t(end)) {
            update_byte_clipped<false,true>(col0,image,rows,cols,prepared.leave[1],r+1,0,-1,0);
            update_byte_clipped<true,true>(col0,image,rows,cols,prepared.enter[1],r+1,0,0,0);
        }
    }
}
void windowed_histogram_byte_dispatch(const RankView& v,const Plan& prepared,const BytePlan& fast,
                                      std::size_t begin,std::size_t end) {
    switch(v.output_type) {
        case PixelType::boolean:case PixelType::uint8:
            return windowed_histogram_bytes<std::uint8_t>(v,prepared,fast,begin,end);
        case PixelType::uint16:
            return windowed_histogram_bytes<std::uint16_t>(v,prepared,fast,begin,end);
        case PixelType::float32:
            return windowed_histogram_bytes<float>(v,prepared,fast,begin,end);
        case PixelType::float64:
            return windowed_histogram_bytes<double>(v,prepared,fast,begin,end);
        default:break;
    }
}

template<class O>
void byte_dispatch_output(const RankView& v,RankOperation op,const Plan& prepared,const BytePlan& fast,
                   std::size_t begin,std::size_t end,const std::vector<double>& logs={},
                   double p0=0.,double p1=1.,std::ptrdiff_t s0=0,std::ptrdiff_t s1=0) {
    switch(op) {
#define BYTE_CASE(name) case RankOperation::name: return process_bytes<RankOperation::name,O>(v,prepared,fast,begin,end,logs,p0,p1,s0,s1);
        BYTE_CASE(minimum) BYTE_CASE(maximum) BYTE_CASE(pop)
        BYTE_CASE(gradient) BYTE_CASE(median) BYTE_CASE(entropy) BYTE_CASE(autolevel)
        BYTE_CASE(enhance_contrast) BYTE_CASE(geometric_mean)
        BYTE_CASE(noise_filter) BYTE_CASE(autolevel_percentile)
        BYTE_CASE(enhance_contrast_percentile) BYTE_CASE(mean_percentile)
        BYTE_CASE(pop_percentile) BYTE_CASE(subtract_mean_percentile)
        BYTE_CASE(sum_percentile) BYTE_CASE(percentile) BYTE_CASE(mean_bilateral)
        BYTE_CASE(pop_bilateral) BYTE_CASE(sum_bilateral) BYTE_CASE(otsu)
        BYTE_CASE(windowed_histogram)
#undef BYTE_CASE
        case RankOperation::sum: case RankOperation::mean:
        case RankOperation::subtract_mean: case RankOperation::threshold:
            if constexpr(std::is_same_v<O,ErasedOutput>) {
                using State=typename ByteHistogram<RankOperation::sum>::State;
                static_assert(std::is_same_v<State,typename ByteHistogram<RankOperation::mean>::State> &&
                              std::is_same_v<State,typename ByteHistogram<RankOperation::subtract_mean>::State> &&
                              std::is_same_v<State,typename ByteHistogram<RankOperation::threshold>::State>);
                return process_bytes<RankOperation::sum,O>(v,prepared,fast,begin,end,logs,p0,p1,s0,s1,op);
            } else {
                if(op==RankOperation::sum) return process_bytes<RankOperation::sum,O>(v,prepared,fast,begin,end,logs,p0,p1,s0,s1);
                if(op==RankOperation::mean) return process_bytes<RankOperation::mean,O>(v,prepared,fast,begin,end,logs,p0,p1,s0,s1);
                if(op==RankOperation::threshold) return process_bytes<RankOperation::threshold,O>(v,prepared,fast,begin,end,logs,p0,p1,s0,s1);
                return process_bytes<RankOperation::subtract_mean,O>(v,prepared,fast,begin,end,logs,p0,p1,s0,s1);
            }
        case RankOperation::modal: case RankOperation::majority:
            return process_bytes<RankOperation::modal,O>(v,prepared,fast,begin,end,logs,p0,p1,s0,s1);
        case RankOperation::gradient_percentile: {
            constexpr auto gradient=RankOperation::gradient_percentile;
            const auto fixed=ByteHistogram<gradient>::ranks(fast.population,p0,p1);
            if(fixed[0]<0 && fixed[1]>=fast.population)
                return process_bytes<RankOperation::pop,O,false,true>(v,prepared,fast,begin,end,logs,p0,p1,s0,s1);
            return process_bytes<gradient,O>(v,prepared,fast,begin,end,logs,p0,p1,s0,s1);
        }
        case RankOperation::threshold_percentile: {
            constexpr auto threshold=RankOperation::threshold_percentile;
            const auto fixed=ByteHistogram<threshold>::ranks(fast.population,p0,p1);
            if(fixed[0]<0)
                return process_bytes<RankOperation::pop,O,false,true>(v,prepared,fast,begin,end,logs,p0,p1,s0,s1);
            return process_bytes<threshold,O>(v,prepared,fast,begin,end,logs,p0,p1,s0,s1);
        }
        case RankOperation::equalize:
            if(fast.population>std::numeric_limits<std::uint16_t>::max())
                return process_bytes<RankOperation::equalize,O,true>(v,prepared,fast,begin,end,logs,p0,p1,s0,s1);
            return process_bytes<RankOperation::equalize,O>(v,prepared,fast,begin,end,logs,p0,p1,s0,s1);
    }
}

void byte_dispatch(const RankView& v,RankOperation op,const Plan& prepared,const BytePlan& fast,
                   std::size_t begin,std::size_t end,const std::vector<double>& logs={},
                   double p0=0.,double p1=1.,std::ptrdiff_t s0=0,std::ptrdiff_t s1=0) {
    switch(v.output_type) {
        case PixelType::boolean:case PixelType::uint8:
            return byte_dispatch_output<std::uint8_t>(v,op,prepared,fast,begin,end,logs,p0,p1,s0,s1);
        case PixelType::uint16:
        case PixelType::float32:
        case PixelType::float64:
            return byte_dispatch_output<ErasedOutput>(v,op,prepared,fast,begin,end,logs,p0,p1,s0,s1);
        default:break;
    }
}

template<class Value>
void write_contiguous_rank(unsigned char* out,PixelType type,Value value) {
    if(type==PixelType::uint8)store<std::uint8_t>(out,value);
    else ErasedOutput{type}.write(out,value);
}

std::uint8_t rank_3x3_scalar(std::uint8_t* samples,std::size_t count,RankOperation operation) {
    using R=RankOperation;
    auto* const end=samples+count;
    if(operation==R::median) {
        auto* const median=samples+count/2;
        std::nth_element(samples,median,end);
        return *median;
    }
    if(operation==R::minimum)return *std::min_element(samples,end);
    if(operation==R::maximum)return *std::max_element(samples,end);
    const auto [minimum,maximum]=std::minmax_element(samples,end);
    return std::uint8_t(*maximum-*minimum);
}

void rank_3x3_bytes(const RankView& v,RankOperation operation,std::ptrdiff_t itemsize,
                    std::size_t begin,std::size_t end) {
    const auto* image=static_cast<const std::uint8_t*>(v.image);
    const auto rows=std::ptrdiff_t(v.shape[1]),cols=std::ptrdiff_t(v.shape[2]);
#ifdef SLIMCV_AVX2
    const bool vectorize=cols>=34 && has_avx2();
#endif
    for(auto r=std::ptrdiff_t(begin);r<std::ptrdiff_t(end);++r) {
        const auto y0=std::max(std::ptrdiff_t{0},r-1),y1=std::min(rows,r+2);
        auto* out=static_cast<unsigned char*>(v.output)+r*v.output_strides[1];
        const auto scalar=[&](std::ptrdiff_t c) {
            const auto x0=std::max(std::ptrdiff_t{0},c-1),x1=std::min(cols,c+2);
            std::uint8_t samples[9];
            std::size_t count=0;
            for(auto y=y0;y<y1;++y)
                for(auto x=x0;x<x1;++x)samples[count++]=image[y*cols+x];
            write_contiguous_rank(out+c*itemsize,v.output_type,
                                  rank_3x3_scalar(samples,count,operation));
        };
        scalar(0);
        std::ptrdiff_t c=1;
#ifdef SLIMCV_AVX2
        if(vectorize && r>0 && r<rows-1)
            c+=std::ptrdiff_t(simd::rank_3x3_u8(image+y0*cols,cols,out+itemsize,
                                              std::size_t(cols-2),operation,v.output_type,
                                              std::size_t(itemsize)));
#endif
        for(;c<cols;++c)scalar(c);
    }
}

void rank_rect_sum_mean_u8(const RankView& v,bool mean,std::ptrdiff_t itemsize,
                           std::size_t begin,std::size_t end) {
    if(begin==end)return;
    const auto* image=static_cast<const std::uint8_t*>(v.image);
    const auto rows=std::ptrdiff_t(v.shape[1]),cols=std::ptrdiff_t(v.shape[2]);
    const auto height=std::ptrdiff_t(v.footprint_shape[1]),width=std::ptrdiff_t(v.footprint_shape[2]);
    const auto cy=v.center[1],cx=v.center[2];
    std::vector<std::uint64_t> columns(v.shape[2]);
    const auto add_row=[&](std::ptrdiff_t y) {
        const auto* row=image+y*cols;
        for(std::ptrdiff_t x=0;x<cols;++x)columns[x]+=row[x];
    };
    auto top=std::ptrdiff_t(begin)-cy;
    auto bottom=top+height;
    for(auto y=std::max(std::ptrdiff_t{0},top);y<std::min(rows,bottom);++y)add_row(y);

    for(auto r=std::ptrdiff_t(begin);r<std::ptrdiff_t(end);++r,++top,++bottom) {
        const auto clipped_height=std::min(rows,bottom)-std::max(std::ptrdiff_t{0},top);
        auto* out=static_cast<unsigned char*>(v.output)+r*v.output_strides[1];
        auto left=-cx, right=width-cx-1;
        std::uint64_t sum=0;
        for(std::ptrdiff_t x=0;x<right;++x)sum+=columns[x];
        for(std::ptrdiff_t c=0;c<cols;++c,++left,++right) {
            if(left>0)sum-=columns[left-1];
            if(right<cols)sum+=columns[right];
            if(mean) {
                const auto clipped_width=std::min(cols,right+1)-std::max(std::ptrdiff_t{0},left);
                write_contiguous_rank(out+c*itemsize,v.output_type,
                                      double(sum)/double(clipped_height*clipped_width));
            } else {
                write_contiguous_rank(out+c*itemsize,v.output_type,sum);
            }
        }
        if(r+1==std::ptrdiff_t(end))break;
        if(top>=0) {
            const auto* row=image+top*cols;
            for(std::ptrdiff_t x=0;x<cols;++x)columns[x]-=row[x];
        }
        if(bottom<rows)add_row(bottom);
    }
}

#ifdef SLIMCV_AVX2
void equalize_3x3_bytes(const RankView& v,const std::uint8_t* lut,std::size_t begin,std::size_t end) {
    const auto* image=static_cast<const std::uint8_t*>(v.image);
    const auto rows=std::ptrdiff_t(v.shape[1]),cols=std::ptrdiff_t(v.shape[2]);
    const auto left=v.center[2],right=cols-3+left+1;
    for(auto r=std::ptrdiff_t(begin);r<std::ptrdiff_t(end);++r) {
        const auto top=r-v.center[1],bottom=top+3;
        const auto y0=std::max(std::ptrdiff_t{0},top),y1=std::min(rows,bottom);
        const auto* row=image+r*cols;
        auto* out=static_cast<std::uint8_t*>(v.output)+r*v.output_strides[1];
        const auto scalar=[&](std::ptrdiff_t first,std::ptrdiff_t last) {
            for(auto c=first;c<last;++c) {
                const auto x0=std::max(std::ptrdiff_t{0},c-left),x1=std::min(cols,c-left+3);
                unsigned count=0;
                for(auto y=y0;y<y1;++y)for(auto x=x0;x<x1;++x)count+=image[y*cols+x]<=row[c];
                const auto population=(x1-x0)*(y1-y0);
                out[c]=population==9 ? lut[count]:std::uint8_t(double(255*count)/double(population));
            }
        };
        if(top>=0 && bottom<=rows) {
            scalar(0,left);
            const auto done=simd::rank_equalize_3x3_u8(image+top*cols,row+left,cols,out+left,right-left,lut);
            scalar(left+std::ptrdiff_t(done),cols);
        } else scalar(0,cols);
    }
}
#endif

template<class T> inline T read_rank_px(const unsigned char* image,std::size_t idx) {
    if constexpr(std::is_same_v<T,std::uint8_t>)return image[idx];
    else {
        std::uint16_t v;
        std::memcpy(&v,image+2*idx,2);
        return v;
    }
}

bool is_rectangular_2d(const RankView& v) {
    if(v.shape[0]!=1 || v.footprint_shape[0]!=1 || v.mask || v.serial_alias || !independent_stores(v))return false;
    const auto h=v.footprint_shape[1],w=v.footprint_shape[2];
    if(h<2 || w<2 || h>65535)return false;
    if(h>std::size_t(std::numeric_limits<std::int32_t>::max())/w)return false;
    const auto pixels=v.shape[1]*v.shape[2],fp=h*w;
    if(overlaps(v,v.image,pixels*(v.uint16 ? 2:1)) || overlaps(v,v.footprint,fp))return false;
    for(std::size_t i=0;i<fp;++i)if(v.footprint[i]==0)return false;
    return true;
}

bool validate_rect_bins(const RankView& v) {
    const std::size_t max_bins=v.uint16 ? 65536u:256u;
    if(v.bins>=max_bins)return true;
    const auto* image=static_cast<const unsigned char*>(v.image);
    const auto pixels=v.shape[1]*v.shape[2];
    for(std::size_t i=0;i<pixels;++i) {
        const std::uint16_t val=v.uint16 ? read_rank_px<std::uint16_t>(image,i) : image[i];
        if(val>=v.bins)throw std::invalid_argument("rank image exceeded histogram bounds");
    }
    return true;
}

template<class T>
void rect_sum_mean_typed(const RankView& v,RankOperation op,std::size_t begin,std::size_t end) {
    if(begin==end)return;
    const auto* image=static_cast<const unsigned char*>(v.image);
    const auto rows=std::ptrdiff_t(v.shape[1]),cols=std::ptrdiff_t(v.shape[2]);
    const auto height=std::ptrdiff_t(v.footprint_shape[1]),width=std::ptrdiff_t(v.footprint_shape[2]);
    const auto cy=v.center[1],cx=v.center[2];
    const auto col_stride=v.output_strides[2];
    std::vector<std::uint64_t> columns(v.shape[2],0);
    const auto add_row=[&](std::ptrdiff_t y) {
        const auto base=std::size_t(y*cols);
        for(std::ptrdiff_t x=0;x<cols;++x)columns[std::size_t(x)]+=read_rank_px<T>(image,base+std::size_t(x));
    };
    auto top=std::ptrdiff_t(begin)-cy;
    auto bottom=top+height;
    for(auto y=std::max(std::ptrdiff_t{0},top);y<std::min(rows,bottom);++y)add_row(y);

    using R=RankOperation;
    for(auto r=std::ptrdiff_t(begin);r<std::ptrdiff_t(end);++r,++top,++bottom) {
        const auto clipped_h=std::max(std::ptrdiff_t{0},std::min(rows,bottom)-std::max(std::ptrdiff_t{0},top));
        auto* row_out=static_cast<unsigned char*>(v.output)+r*v.output_strides[1];
        auto left=-cx,right=width-cx-1;
        std::uint64_t sum=0;
        for(std::ptrdiff_t x=0;x<std::min(cols,right);++x)sum+=columns[std::size_t(x)];
        for(std::ptrdiff_t c=0;c<cols;++c,++left,++right) {
            if(left>0 && left-1<cols)sum-=columns[std::size_t(left-1)];
            if(right>=0 && right<cols)sum+=columns[std::size_t(right)];
            const auto clipped_w=clipped_h ? std::max(std::ptrdiff_t{0},std::min(cols,right+1)-std::max(std::ptrdiff_t{0},left)):0;
            const auto pop=clipped_h*clipped_w;
            auto* dst=row_out+c*col_stride;
            if(op==R::sum) {
                write_contiguous_rank(dst,v.output_type,pop ? sum:std::uint64_t{0});
            } else if(op==R::mean) {
                write_contiguous_rank(dst,v.output_type,pop ? double(sum)/double(pop):0.);
            } else if(op==R::threshold) {
                const auto g=read_rank_px<T>(image,std::size_t(r*cols+c));
                write_contiguous_rank(dst,v.output_type,(pop && double(g)>double(sum)/double(pop)) ? std::int64_t{1}:std::int64_t{0});
            } else {
                const auto g=read_rank_px<T>(image,std::size_t(r*cols+c));
                const double val=pop ? ((double(g)-double(sum)/double(pop))/2.+double(v.bins/2))-1.:0.;
                write_contiguous_rank(dst,v.output_type,val);
            }
        }
        if(r+1==std::ptrdiff_t(end))break;
        if(top>=0 && top<rows) {
            const auto base=std::size_t(top*cols);
            for(std::ptrdiff_t x=0;x<cols;++x)columns[std::size_t(x)]-=read_rank_px<T>(image,base+std::size_t(x));
        }
        if(bottom>=0 && bottom<rows)add_row(bottom);
    }
}

bool supports_perreault_hebert(const RankView& v,RankOperation op,int workers) {
    using R=RankOperation;
    const bool op_ok=op==R::median || op==R::percentile || op==R::threshold_percentile ||
        op==R::minimum || op==R::maximum || op==R::gradient || op==R::autolevel || op==R::enhance_contrast ||
        op==R::gradient_percentile || op==R::autolevel_percentile || op==R::enhance_contrast_percentile ||
        op==R::equalize;
    if(!op_ok)return false;
    const auto h=v.footprint_shape[1],w=v.footprint_shape[2];
    if(h<(v.uint16 ? std::size_t{15}:std::size_t{7}))return false;
    if(!v.uint16)return true;
    const std::size_t num_groups=(v.bins+255)/256;
    const std::size_t col_bytes=num_groups*256*sizeof(std::uint16_t);
    const std::size_t budget=std::size_t{64}*1024*1024/std::size_t(std::max(1,workers));
    const std::size_t tile_w=std::min<std::size_t>(v.shape[2],32);
    const std::size_t needed_cols=std::min(v.shape[2],tile_w+w-1);
    return needed_cols<=budget/std::max<std::size_t>(1,col_bytes);
}

template<class T>
void rect_perreault_hebert(const RankView& v,RankOperation op,std::size_t begin,std::size_t end,
                           double p0,double p1) {
    if(begin==end)return;
    using R=RankOperation;
    const auto* image=static_cast<const unsigned char*>(v.image);
    const auto rows=std::ptrdiff_t(v.shape[1]),cols=std::ptrdiff_t(v.shape[2]);
    const auto h=std::ptrdiff_t(v.footprint_shape[1]),w=std::ptrdiff_t(v.footprint_shape[2]);
    const auto cy=v.center[1],cx=v.center[2];
    const auto col_stride=v.output_strides[2];
    constexpr unsigned fine_size=std::is_same_v<T,std::uint8_t> ? 16u:256u;
    constexpr unsigned shift=std::is_same_v<T,std::uint8_t> ? 4u:8u;
    constexpr unsigned mask=fine_size-1u;
    const std::size_t num_groups=std::is_same_v<T,std::uint8_t> ? 16u:((v.bins+255u)/256u);
    const std::size_t tile_w=std::min<std::size_t>(v.shape[2],std::is_same_v<T,std::uint8_t> ? std::max<std::size_t>(256,v.footprint_shape[2]):32u);

    std::vector<std::uint16_t> col_coarse,col_fine;
    std::vector<std::uint32_t> win_coarse(num_groups),win_fine(num_groups*fine_size);
    std::vector<std::ptrdiff_t> fine_c(num_groups);

    for(std::ptrdiff_t col_start=0;col_start<cols;col_start+=std::ptrdiff_t(tile_w)) {
        const auto col_end=std::min(cols,col_start+std::ptrdiff_t(tile_w));
        const auto x_lo=std::max<std::ptrdiff_t>(0,col_start-cx);
        const auto x_hi=std::min<std::ptrdiff_t>(cols,col_end-cx+w-1);
        const auto num_cols=std::size_t(std::max<std::ptrdiff_t>(0,x_hi-x_lo));
        if(num_cols==0) {
            for(auto r=std::ptrdiff_t(begin);r<std::ptrdiff_t(end);++r) {
                auto* row_out=static_cast<unsigned char*>(v.output)+r*v.output_strides[1];
                for(auto c=col_start;c<col_end;++c)write_contiguous_rank(row_out+c*col_stride,v.output_type,std::int64_t{0});
            }
            continue;
        }
        col_coarse.assign(num_cols*num_groups,0);
        col_fine.assign(num_groups*num_cols*fine_size,0);
        const auto y0=std::max<std::ptrdiff_t>(0,std::ptrdiff_t(begin)-cy);
        const auto y1=std::min<std::ptrdiff_t>(rows,std::ptrdiff_t(begin)-cy+h);
        for(auto y=y0;y<y1;++y) {
            const auto base=std::size_t(y*cols+x_lo);
            for(std::size_t k=0;k<num_cols;++k) {
                const auto val=read_rank_px<T>(image,base+k);
                const std::size_t g=val>>shift;
                ++col_coarse[k*num_groups+g];
                ++col_fine[(g*num_cols+k)*fine_size+(val&mask)];
            }
        }
        for(auto r=std::ptrdiff_t(begin);r<std::ptrdiff_t(end);++r) {
            const auto top=r-cy,bottom=top+h;
            const auto clipped_h=std::max<std::ptrdiff_t>(0,std::min(rows,bottom)-std::max<std::ptrdiff_t>(0,top));
            auto* row_out=static_cast<unsigned char*>(v.output)+r*v.output_strides[1];
            if(clipped_h==0) {
                for(auto c=col_start;c<col_end;++c)write_contiguous_rank(row_out+c*col_stride,v.output_type,std::int64_t{0});
            } else {
                std::fill(win_coarse.begin(),win_coarse.end(),0u);
                const auto init_lx=std::max<std::ptrdiff_t>(0,col_start-cx);
                const auto init_rx=std::min<std::ptrdiff_t>(cols,col_start-cx+w);
                for(auto x=init_lx;x<init_rx;++x) {
                    const auto* cc=col_coarse.data()+std::size_t(x-x_lo)*num_groups;
                    for(std::size_t g=0;g<num_groups;++g)win_coarse[g]+=cc[g];
                }
                std::fill(fine_c.begin(),fine_c.end(),-1);
                for(auto c=col_start;c<col_end;++c) {
                    const auto lx=std::max<std::ptrdiff_t>(0,c-cx);
                    const auto rx=std::min<std::ptrdiff_t>(cols,c-cx+w);
                    const std::uint32_t pop=std::uint32_t(clipped_h*std::max<std::ptrdiff_t>(0,rx-lx));
                    const auto sync_group=[&](std::size_t g) {
                        auto* wf=win_fine.data()+g*fine_size;
                        const auto* cf_base=col_fine.data()+g*num_cols*fine_size;
                        const auto prev=fine_c[g];
                        if(prev==c)return wf;
                        if(prev>=0 && c-prev<w/2) {
                            for(auto s=prev;s<c;++s) {
                                const auto sub_x=s-cx,add_x=s-cx+w;
                                if(sub_x>=0 && sub_x<cols) {
                                    const auto* sub_col=cf_base+std::size_t(sub_x-x_lo)*fine_size;
                                    for(unsigned b=0;b<fine_size;++b)wf[b]-=sub_col[b];
                                }
                                if(add_x>=0 && add_x<cols) {
                                    const auto* add_col=cf_base+std::size_t(add_x-x_lo)*fine_size;
                                    for(unsigned b=0;b<fine_size;++b)wf[b]+=add_col[b];
                                }
                            }
                        } else {
                            std::fill_n(wf,fine_size,0u);
                            for(auto x=lx;x<rx;++x) {
                                const auto* col_p=cf_base+std::size_t(x-x_lo)*fine_size;
                                for(unsigned b=0;b<fine_size;++b)wf[b]+=col_p[b];
                            }
                        }
                        fine_c[g]=c;
                        return wf;
                    };
                    const auto find_min=[&]()->std::int64_t {
                        for(std::size_t g=0;g<num_groups;++g)if(win_coarse[g]) {
                            const auto* wf=sync_group(g);
                            for(unsigned b=0;b<fine_size;++b)if(wf[b])return std::int64_t((g<<shift)|b);
                        }
                        return 0;
                    };
                    const auto find_max=[&]()->std::int64_t {
                        for(std::size_t g=num_groups;g-->0;)if(win_coarse[g]) {
                            const auto* wf=sync_group(g);
                            for(unsigned b=fine_size;b-->0;)if(wf[b])return std::int64_t((g<<shift)|b);
                        }
                        return 0;
                    };
                    const auto crossing=[&](double target,bool strict,bool reverse)->std::int64_t {
                        if(!pop)return 0;
                        if(target<=0)return strict ? (reverse ? find_max():find_min()):std::int64_t(reverse ? v.bins-1:0);
                        if(target>=double(pop))return strict ? 0:(reverse ? find_min():find_max());
                        const auto hit=[&](std::uint32_t val){return strict ? double(val)>target:double(val)>=target;};
                        std::uint32_t cum=0;
                        if(!reverse) {
                            for(std::size_t g=0;g<num_groups;++g) {
                                const std::uint32_t next=cum+win_coarse[g];
                                if(hit(next)) {
                                    const auto* wf=sync_group(g);
                                    for(unsigned b=0;b<fine_size;++b){cum+=wf[b];if(hit(cum))return std::int64_t((g<<shift)|b);}
                                }
                                cum=next;
                            }
                        } else {
                            for(std::size_t g=num_groups;g-->0;) {
                                const std::uint32_t next=cum+win_coarse[g];
                                if(hit(next)) {
                                    const auto* wf=sync_group(g);
                                    for(unsigned b=fine_size;b-->0;){cum+=wf[b];if(hit(cum))return std::int64_t((g<<shift)|b);}
                                }
                                cum=next;
                            }
                        }
                        return 0;
                    };
                    auto* dst=row_out+c*col_stride;
                    if(!pop) {
                        write_contiguous_rank(dst,v.output_type,std::int64_t{0});
                    } else if(op==R::median) {
                        std::uint32_t rem=pop/2;
                        std::size_t g=0;
                        while(rem>=win_coarse[g])rem-=win_coarse[g++];
                        const auto* wf=sync_group(g);
                        unsigned b=0;
                        while(rem>=wf[b])rem-=wf[b++];
                        write_contiguous_rank(dst,v.output_type,std::int64_t((g<<shift)|b));
                    } else if(op==R::percentile) {
                        const auto val=p0==1 ? find_max():crossing(p0*double(pop),true,false);
                        write_contiguous_rank(dst,v.output_type,val);
                    } else if(op==R::threshold_percentile) {
                        const auto g=read_rank_px<T>(image,std::size_t(r*cols+c));
                        write_contiguous_rank(dst,v.output_type,std::int64_t(v.bins-1)*(std::int64_t(g)>=crossing(p0*double(pop),false,false)));
                    } else if(op==R::minimum) {
                        write_contiguous_rank(dst,v.output_type,find_min());
                    } else if(op==R::maximum) {
                        write_contiguous_rank(dst,v.output_type,find_max());
                    } else if(op==R::gradient) {
                        write_contiguous_rank(dst,v.output_type,find_max()-find_min());
                    } else if(op==R::autolevel) {
                        const auto g=std::int64_t(read_rank_px<T>(image,std::size_t(r*cols+c)));
                        const auto lo=find_min(),hi=find_max();
                        std::int64_t out_v=0;
                        if(hi>lo)out_v=(v.bins==256) ? autolevel_byte(g-lo,unsigned(hi-lo)):std::int64_t(v.bins-1)*(g-lo)/(hi-lo);
                        write_contiguous_rank(dst,v.output_type,out_v);
                    } else if(op==R::enhance_contrast) {
                        const auto g=std::int64_t(read_rank_px<T>(image,std::size_t(r*cols+c)));
                        const auto lo=find_min(),hi=find_max();
                        write_contiguous_rank(dst,v.output_type,hi-g<g-lo ? hi:lo);
                    } else if(op==R::equalize) {
                        const auto g=read_rank_px<T>(image,std::size_t(r*cols+c));
                        const std::size_t grp=g>>shift;
                        const unsigned fine=g&mask;
                        std::int64_t cum=0;
                        for(std::size_t k=0;k<grp;++k)cum+=win_coarse[k];
                        const auto* wf=sync_group(grp);
                        for(unsigned b=0;b<=fine;++b)cum+=wf[b];
                        write_contiguous_rank(dst,v.output_type,double(std::int64_t(v.bins-1)*cum)/double(pop));
                    } else {
                        const bool strict=op!=R::gradient_percentile;
                        const auto lo=crossing(p0*double(pop),strict,false),hi=crossing((1.-p1)*double(pop),strict,true);
                        if(op==R::gradient_percentile) {
                            write_contiguous_rank(dst,v.output_type,hi-lo);
                        } else if(op==R::autolevel_percentile) {
                            const auto g=std::int64_t(read_rank_px<T>(image,std::size_t(r*cols+c)));
                            std::int64_t out_v=hi-lo;
                            if(hi>lo) {
                                const auto delta=std::clamp(g,lo,hi)-lo;
                                out_v=(v.bins==256) ? autolevel_byte(delta,unsigned(hi-lo)):std::int64_t(v.bins-1)*delta/(hi-lo);
                            }
                            write_contiguous_rank(dst,v.output_type,out_v);
                        } else {
                            const auto g=std::int64_t(read_rank_px<T>(image,std::size_t(r*cols+c)));
                            write_contiguous_rank(dst,v.output_type,hi-g<g-lo ? hi:lo);
                        }
                    }
                    if(c+1<col_end) {
                        const auto sub_x=c-cx,add_x=c-cx+w;
                        if(sub_x>=0 && sub_x<cols) {
                            const auto* sub_c=col_coarse.data()+std::size_t(sub_x-x_lo)*num_groups;
                            for(std::size_t g=0;g<num_groups;++g)win_coarse[g]-=sub_c[g];
                        }
                        if(add_x>=0 && add_x<cols) {
                            const auto* add_c=col_coarse.data()+std::size_t(add_x-x_lo)*num_groups;
                            for(std::size_t g=0;g<num_groups;++g)win_coarse[g]+=add_c[g];
                        }
                    }
                }
            }
            if(r+1<std::ptrdiff_t(end)) {
                const auto out_y=r-cy,in_y=r-cy+h;
                if(out_y>=0 && out_y<rows) {
                    const auto base=std::size_t(out_y*cols+x_lo);
                    for(std::size_t k=0;k<num_cols;++k) {
                        const auto val=read_rank_px<T>(image,base+k);
                        const std::size_t g=val>>shift;
                        --col_coarse[k*num_groups+g];
                        --col_fine[(g*num_cols+k)*fine_size+(val&mask)];
                    }
                }
                if(in_y>=0 && in_y<rows) {
                    const auto base=std::size_t(in_y*cols+x_lo);
                    for(std::size_t k=0;k<num_cols;++k) {
                        const auto val=read_rank_px<T>(image,base+k);
                        const std::size_t g=val>>shift;
                        ++col_coarse[k*num_groups+g];
                        ++col_fine[(g*num_cols+k)*fine_size+(val&mask)];
                    }
                }
            }
        }
    }
}

void run(const RankView& view,RankOperation operation) {
    const auto prepared=plan(view);const auto rows=view.shape[0]*view.shape[1];
    const auto fast=byte_plan(view,prepared,operation);
    const auto workers=view.serial_alias || !independent_stores(view) ? 1:detail::active_workers(rows*view.shape[2]);
    using R=RankOperation;
    const auto itemsize=std::ptrdiff_t(pixel_size(view.output_type));
    const auto height=view.footprint_shape[1],width=view.footprint_shape[2];
    // A populated byte plan certifies disjoint buffers and independent stores.
    const bool contiguous=fast.population && view.output_type!=PixelType::boolean &&
        view.output_strides[2]==itemsize;
    const bool rank_3x3=contiguous && height==3 && width==3 && fast.population==9 &&
        view.center[1]==1 && view.center[2]==1 &&
        (operation==R::median || operation==R::minimum || operation==R::maximum || operation==R::gradient);
    // The 2x2 histogram sweep already updates just two endpoints per direction.
    const bool rect_sum_mean=contiguous && (operation==R::sum || operation==R::mean) &&
        height>=2 && width>=2 && fast.population>4 && fast.population==height*width;
    const bool rect_2d=!rank_3x3 && !rect_sum_mean && is_rectangular_2d(view);
    const bool rect_sum_any=rect_2d && (operation==R::sum || operation==R::mean || operation==R::threshold);
    const bool rect_ph=rect_2d && !rect_sum_any && supports_perreault_hebert(view,operation,workers);
    if(rect_sum_any || rect_ph)validate_rect_bins(view);
#ifdef SLIMCV_AVX2
    const bool simd_equalize=fast.population==9 && !fast.equalize_lut.empty() &&
        view.footprint_shape[1]==3 && view.footprint_shape[2]==3 &&
        view.shape[2]>=34 && view.output_strides[2]==1 && has_avx2();
#endif
    const auto run=[&](auto begin,auto end){
#ifdef SLIMCV_AVX2
        if(simd_equalize)return equalize_3x3_bytes(view,fast.equalize_lut.data(),begin,end);
#endif
        if(rank_3x3)return rank_3x3_bytes(view,operation,itemsize,begin,end);
        if(rect_sum_mean)return rank_rect_sum_mean_u8(view,operation==R::mean,itemsize,begin,end);
        if(rect_sum_any) {
            if(view.uint16)return rect_sum_mean_typed<std::uint16_t>(view,operation,begin,end);
            return rect_sum_mean_typed<std::uint8_t>(view,operation,begin,end);
        }
        if(rect_ph) {
            if(view.uint16)return rect_perreault_hebert<std::uint16_t>(view,operation,begin,end,0.,1.);
            return rect_perreault_hebert<std::uint8_t>(view,operation,begin,end,0.,1.);
        }
        if(fast.population)return byte_dispatch(view,operation,prepared,fast,begin,end);
        if(operation==RankOperation::equalize || (operation==RankOperation::median && !view.serial_alias)) {
            if(view.uint16)process<std::uint16_t,true>(view,operation,prepared,begin,end);else process<std::uint8_t,true>(view,operation,prepared,begin,end);
        } else {
            if(view.uint16)process<std::uint16_t>(view,operation,prepared,begin,end);else process<std::uint8_t>(view,operation,prepared,begin,end);
        }
    };
    if(workers==1){run(std::size_t{0},rows);return;}
    // C++ exceptions must leave an OpenMP team through the calling thread.
    std::vector<std::exception_ptr> failures(std::size_t(workers),std::exception_ptr{});
    detail::partition(rows,workers,[&](auto begin,auto end,auto id){try{run(begin,end);}catch(...){failures[id]=std::current_exception();}});
    for(const auto& failure:failures)if(failure)std::rethrow_exception(failure);
}
template<class View>
std::vector<double> prepare_bins(const View& v,RankOperation op,std::size_t pixels,const std::uint8_t* mask=nullptr) {
    std::vector<double> logarithms(op==RankOperation::geometric_mean ? v.bins:0,0.);
    if(logarithms.empty() && v.bins>=(v.uint16 ? 65536u:256u))return logarithms;
    // Cache log only for globally occupied values; each output still accumulates
    // in ascending-bin order. No reassociation/incremental floating reduction.
    std::vector<std::uint8_t> seen(logarithms.empty() ? 0:v.bins,0);
    const auto* image=static_cast<const unsigned char*>(v.image);
    for(std::size_t i=0;i<pixels;++i)if(!mask || mask[i]) {
        std::uint16_t value;
        if(v.uint16)std::memcpy(&value,image+2*i,2);else value=image[i];
        if(value>=v.bins)throw std::invalid_argument("rank image exceeded histogram bounds");
        if(!seen.empty())seen[value]=1;
    }
    for(std::size_t i=0;i<seen.size();++i)if(seen[i])logarithms[i]=std::log(double(i+1));
    return logarithms;
}
// Statistics/vectors are a separate admission surface. Validate every read
// value and every accessed output byte before any worker can write.
std::vector<double> statistics_validate(const RankView& v,RankOperation op,std::size_t depth) {
    validate(v,RankOperation::minimum);
    const auto item=pixel_size(v.output_type),bound=std::size_t(std::numeric_limits<std::ptrdiff_t>::max());
    if(depth && (v.shape[0]!=1 || depth>v.bins || depth>bound/item))throw std::invalid_argument("invalid rank vector depth or dimensions");
    const auto width=depth ? item*depth:item;
    std::size_t span=width;
    for(int axis=0;axis<3;++axis){const auto extent=v.shape[axis]-1,step=std::size_t(v.output_strides[axis]);if(extent && step>(bound-span)/extent)throw std::overflow_error("rank vector output strides overflow");span+=extent*step;}
    if(!independent_stores(v,width))throw std::invalid_argument("rank statistics output stores overlap");
    const auto pixels=v.shape[0]*v.shape[1]*v.shape[2],fp=v.footprint_shape[0]*v.footprint_shape[1]*v.footprint_shape[2];
    if(fp>std::size_t(std::numeric_limits<std::int64_t>::max())/(v.uint16 ? 65535:255))throw std::overflow_error("rank statistics population sum overflow");
    if(v.serial_alias || overlaps(v,v.image,pixels*(v.uint16 ? 2:1),width) || overlaps(v,v.mask,pixels,width) || overlaps(v,v.footprint,fp,width))throw std::invalid_argument("overlapping buffers are outside rank-statistics-v1 parity");
    return prepare_bins(v,op,pixels);
}
void statistics_run(const RankView& view,RankOperation operation,std::size_t depth) {
    const auto logarithms=statistics_validate(view,operation,depth);const auto prepared=plan(view);
    const auto fast=byte_plan(view,prepared,operation,depth);
    const auto rows=view.shape[0]*view.shape[1];
    const auto workers=detail::active_workers(rows*view.shape[2]);
    const bool rect_sub_mean=!depth && operation==RankOperation::subtract_mean && is_rectangular_2d(view);
    const auto invoke=[&](std::size_t begin,std::size_t end,bool check){
        if(!check && rect_sub_mean) {
            if(view.uint16)return rect_sum_mean_typed<std::uint16_t>(view,operation,begin,end);
            return rect_sum_mean_typed<std::uint8_t>(view,operation,begin,end);
        }
        if(!check && fast.population) {
            if(operation==RankOperation::windowed_histogram && fast.population<=65536)
                return windowed_histogram_byte_dispatch(view,prepared,fast,begin,end);
            return byte_dispatch(view,operation,prepared,fast,begin,end,logarithms);
        }
        if(operation==RankOperation::windowed_histogram) {
            if(view.uint16)process<std::uint16_t,false,true>(view,operation,prepared,begin,end,logarithms,depth,check);
            else process<std::uint8_t,false,true>(view,operation,prepared,begin,end,logarithms,depth,check);
        } else {
            if(view.uint16)process<std::uint16_t>(view,operation,prepared,begin,end,logarithms,depth,check);
            else process<std::uint8_t>(view,operation,prepared,begin,end,logarithms,depth,check);
        }
    };
    // C floating-to-unsigned conversion outside the target range is undefined
    // upstream. Certify all values first, preserving output on rejected calls.
    const bool integral=view.output_type==PixelType::boolean || view.output_type==PixelType::uint8 || view.output_type==PixelType::uint16;
    // An even capacity gives extrema in [-.5, bins-1.5], so truncation
    // certifies the entire target domain without another raster traversal.
    const bool bounded_integral=!(view.bins&1) && (view.output_type==PixelType::uint16 || view.bins<=256);
    if(operation==RankOperation::subtract_mean && integral && !bounded_integral)invoke(0,rows,true);
    if(workers==1){invoke(0,rows,false);return;}
    std::vector<std::exception_ptr> failures(std::size_t(workers),std::exception_ptr{});
    detail::partition(rows,workers,[&](auto begin,auto end,auto id){try{invoke(begin,end,false);}catch(...){failures[id]=std::current_exception();}});
    for(const auto& failure:failures)if(failure)std::rethrow_exception(failure);
}
void percentile_run(const RankView& view,RankOperation operation,double p0,double p1) {
    if(view.shape[0]!=1 || view.footprint_shape[0]!=1 || view.center[0]!=0)throw std::invalid_argument("rank percentile requires 2D input");
    statistics_validate(view,operation,0);
    const auto fp=view.footprint_shape[1]*view.footprint_shape[2];
    // Original C population is double and integer weighted sums must also
    // remain defined during enter-before-leave rolling updates.
    if(fp>(std::uint64_t{1}<<52) || fp>std::size_t(std::numeric_limits<std::int64_t>::max())/(2*(view.uint16 ? 65535:255)))throw std::overflow_error("rank percentile population or sum outside defined coverage");
    const auto prepared=plan(view);const auto rows=view.shape[1];
    const auto fast=byte_plan(view,prepared,operation);
    const auto workers=detail::active_workers(rows*view.shape[2]);
    const bool rect_ph=is_rectangular_2d(view) && supports_perreault_hebert(view,operation,workers);
    const auto invoke=[&](std::size_t begin,std::size_t end,bool check){
        if(!check && rect_ph) {
            if(view.uint16)return rect_perreault_hebert<std::uint16_t>(view,operation,begin,end,p0,p1);
            return rect_perreault_hebert<std::uint8_t>(view,operation,begin,end,p0,p1);
        }
        if(!check && fast.population)return byte_dispatch(view,operation,prepared,fast,begin,end,{},p0,p1);
        if(view.uint16)process<std::uint16_t,true>(view,operation,prepared,begin,end,{},0,check,p0,p1);
        else process<std::uint8_t,true>(view,operation,prepared,begin,end,{},0,check,p0,p1);
    };
    // This family has no ordinary subtract_mean -1 offset. Its full u16
    // result domain is defined; narrow destinations need exact certification.
    if(operation==RankOperation::subtract_mean_percentile && view.bins>256 && (view.output_type==PixelType::boolean || view.output_type==PixelType::uint8))invoke(0,rows,true);
    if(workers==1){invoke(0,rows,false);return;}
    std::vector<std::exception_ptr> failures(std::size_t(workers),std::exception_ptr{});
    detail::partition(rows,workers,[&](auto begin,auto end,auto id){try{invoke(begin,end,false);}catch(...){failures[id]=std::current_exception();}});
    for(const auto& failure:failures)if(failure)std::rethrow_exception(failure);
}
}
std::uint32_t rank_percentile_capabilities() noexcept {return 0x3fe0000u;}
std::uint32_t rank_bilateral_capabilities() noexcept {return 0x1c000000u;}
std::uint32_t rank_decisions_capabilities() noexcept {return 0x60000000u;}
void rank_decisions_into(const RankView& view,RankOperation op) {
    if(op!=RankOperation::otsu && op!=RankOperation::majority)throw std::invalid_argument("invalid rank decisions operation");
    validate(view,RankOperation::minimum);
    const auto pixels=view.shape[0]*view.shape[1]*view.shape[2];
    const auto footprint_pixels=view.footprint_shape[0]*view.footprint_shape[1]*view.footprint_shape[2];
    if(overlaps(view,view.image,pixels*(view.uint16 ? 2:1)) || overlaps(view,view.mask,pixels) || overlaps(view,view.footprint,footprint_pixels))throw std::invalid_argument("overlapping buffers are outside rank-decisions-v1 parity");
    const auto prepared=plan(view);std::uint64_t population=0;
    for(const auto& run:prepared.initial)population+=run.count;
    const auto maximum=std::uint64_t(std::numeric_limits<std::int64_t>::max());
    const auto largest=std::uint64_t(std::min(view.bins-1,view.uint16 ? std::size_t{65535}:std::size_t{255}));
    const auto population_bound=std::min(population,std::uint64_t(pixels));
    // Source moment sums and mu2*q1 are signed integers; population itself
    // must also remain exact in the source float64 counter. The quadratic
    // bound is conservative and prewrite, never invented numerical wrapping.
    if(population_bound>(std::uint64_t{1}<<52) || (population_bound && largest && population_bound>maximum/largest/population_bound))throw std::overflow_error("rank decisions moment products outside defined coverage");
    if(population && view.bins<(view.uint16 ? 65536u:256u)) {
        const auto* data=static_cast<const unsigned char*>(view.image);
        // Masked-out centers are not histogram indices. In particular a
        // zero footprint/mask remains valid after safe shift-hook mutations.
        for(std::size_t i=0;i<pixels;++i)if(!view.mask || view.mask[i]) {
            std::uint16_t value;if(view.uint16)std::memcpy(&value,data+2*i,2);else value=data[i];
            if(value>=view.bins)throw std::invalid_argument("rank decisions image exceeded histogram bounds");
        }
    }
    const auto rows=view.shape[0]*view.shape[1];
    const auto fast=byte_plan(view,prepared,op);
    const auto invoke=[&](std::size_t begin,std::size_t end){
        if(fast.population)return byte_dispatch(view,op,prepared,fast,begin,end);
        if(view.uint16)process<std::uint16_t>(view,op,prepared,begin,end);else process<std::uint8_t>(view,op,prepared,begin,end);
    };
    const auto workers=independent_stores(view) ? detail::active_workers(pixels):1;
    if(workers==1){invoke(0,rows);return;}
    std::vector<std::exception_ptr> failures(std::size_t(workers),std::exception_ptr{});
    detail::partition(rows,workers,[&](auto begin,auto end,auto id){try{invoke(begin,end);}catch(...){failures[id]=std::current_exception();}});
    for(const auto& failure:failures)if(failure)std::rethrow_exception(failure);
}
void rank_bilateral_into(const RankView& view,RankOperation op,std::ptrdiff_t s0,std::ptrdiff_t s1) {
    if(int(op)<26 || int(op)>28)throw std::invalid_argument("invalid rank bilateral operation");
    validate(view,RankOperation::minimum);
    if(view.shape[0]!=1 || view.footprint_shape[0]!=1 || view.center[0]!=0)throw std::invalid_argument("rank bilateral requires 2D input");
    const auto pixels=view.shape[1]*view.shape[2],fp=view.footprint_shape[1]*view.footprint_shape[2];
    if(overlaps(view,view.footprint,fp))throw std::invalid_argument("rank bilateral footprint/output alias is outside defined coverage");
    const auto feedback=aliases(view);
    bool zero=true;for(std::size_t i=0;i<fp && zero;++i)zero=view.footprint[i]==0;
    if(!zero && view.mask){zero=true;for(std::size_t i=0;i<pixels && zero;++i)zero=view.mask[i]==0;}
    const auto maximum=std::numeric_limits<std::ptrdiff_t>::max();
    if(!zero && (s0<std::ptrdiff_t(view.bins-1)-maximum || s1>maximum-std::ptrdiff_t(view.bins-1)))throw std::invalid_argument("rank bilateral radius arithmetic outside defined coverage");
    if(feedback.image_output) {
        const bool whole=view.output_type==(view.uint16 ? PixelType::uint16:PixelType::uint8) || (!view.uint16 && view.output_type==PixelType::boolean);
        if(!whole || (view.uint16 && (reinterpret_cast<std::uintptr_t>(view.output)%2!=reinterpret_cast<std::uintptr_t>(view.image)%2)))throw std::invalid_argument("rank bilateral mixed-type image feedback is outside defined coverage");
        if(view.uint16)for(int axis=0;axis<3;++axis)if(view.shape[axis]>1 && view.output_strides[axis]%2)throw std::invalid_argument("rank bilateral mixed-byte image feedback is outside defined coverage");
        if(!zero && view.bins!=(view.uint16 ? 65536u:256u))throw std::invalid_argument("rank bilateral image feedback requires full histogram bounds");
    }
    if(feedback.mask_output && view.output_type!=PixelType::uint8 && view.output_type!=PixelType::boolean)throw std::invalid_argument("rank bilateral mixed-type mask feedback is outside defined coverage");
    // L1 counts can grow under enter-before-leave feedback. Bound all update
    // events, including partial SIMD lane sums, before modifying any output.
    const auto magnitude=std::uint64_t(view.uint16 ? 65535:255);
    const auto limit=std::min(std::uint64_t{1}<<50,std::uint64_t(std::numeric_limits<std::int64_t>::max())/(4*magnitude));
    if(fp>limit || pixels>limit/fp)throw std::overflow_error("rank bilateral signed histogram outside defined coverage");
    if(!zero && view.bins<(view.uint16 ? 65536u:256u)) {
        const auto* data=static_cast<const unsigned char*>(view.image);
        // A disjoint mask permanently excludes its zero pixels from every
        // histogram read. Mask/output feedback can re-enable them, so retain
        // the full-value certificate for that existing alias admission.
        for(std::size_t i=0;i<pixels;++i)if(!view.mask || view.mask[i] || feedback.mask_output){std::uint16_t value;if(view.uint16)std::memcpy(&value,data+2*i,2);else value=data[i];if(value>=view.bins)throw std::invalid_argument("rank image exceeded histogram bounds");}
    }
    const auto prepared=plan(view);const auto rows=view.shape[1];
    const auto fast=byte_plan(view,prepared,op);
    const auto invoke=[&](std::size_t begin,std::size_t end){
        if(fast.population)return byte_dispatch(view,op,prepared,fast,begin,end,{},0.,1.,s0,s1);
        if(view.uint16)process<std::uint16_t,true>(view,op,prepared,begin,end,{},0,false,0.,1.,s0,s1);
        else process<std::uint8_t,true>(view,op,prepared,begin,end,{},0,false,0.,1.,s0,s1);
    };
    const auto workers=feedback.image_output || feedback.mask_output || !independent_stores(view) ? 1:detail::active_workers(pixels);
    if(workers==1){invoke(0,rows);return;}
    std::vector<std::exception_ptr> failures(std::size_t(workers),std::exception_ptr{});
    detail::partition(rows,workers,[&](auto begin,auto end,auto id){try{invoke(begin,end);}catch(...){failures[id]=std::current_exception();}});
    for(const auto& failure:failures)if(failure)std::rethrow_exception(failure);
}
namespace {
void validate_percentiles(RankOperation op,double p0,double p1) {
    const bool single=op==RankOperation::percentile || op==RankOperation::threshold_percentile;
    if(!std::isfinite(p0) || !std::isfinite(p1) || p0<0 || p0>1 || p1<0 || p1>1 || (!single && p0>p1))throw std::invalid_argument("rank percentile parameters outside defined coverage");
}

// Left-pad shorter ranks with singleton axes, never flatten spatial axes.
// The footprint bounds discard offsets unreachable from any image center.
using Coordinates=std::array<std::ptrdiff_t,4>;
struct NDLayout {
    std::array<std::size_t,4> shape{1,1,1,1},footprint_step{};
    Coordinates input_step{},output_step{},lower{},upper{};
    std::size_t pixels=1,footprint_size=1,origin=0;
};

NDLayout nd_layout(const RankNDView& v,RankOperation op) {
    const auto rank=v.shape.size();
    if(!rank || rank>4 || v.footprint_shape.size()!=rank || v.center.size()!=rank || v.output_strides.size()!=rank)
        throw std::invalid_argument("rank image, footprint, center and strides must have matching rank 1..4");
    if(!v.image || !v.output || !v.footprint || !v.bins || v.bins>65536)
        throw std::invalid_argument("invalid rank buffers or bins");
    if(v.output_type!=PixelType::boolean && v.output_type!=PixelType::uint8 && v.output_type!=PixelType::uint16 &&
       v.output_type!=PixelType::float32 && v.output_type!=PixelType::float64)
        throw std::invalid_argument("invalid rank output type");
    if(!v.output_depth || v.output_depth>v.bins || (op!=RankOperation::windowed_histogram && v.output_depth!=1))
        throw std::invalid_argument("invalid rank vector depth");
    const auto width=pixel_size(v.output_type)*v.output_depth;
    constexpr auto bound=std::size_t(std::numeric_limits<std::ptrdiff_t>::max());
    NDLayout g;
    for(auto i=rank;i--;) {
        const auto axis=4-rank+i,n=v.shape[i],f=v.footprint_shape[i];
        const auto center=v.center[i];
        if(!n || !f || center<0 || std::size_t(center)>=f)
            throw std::invalid_argument("invalid rank dimensions or center");
        if(n>bound/g.pixels || f>bound/g.footprint_size || n>bound-(f-1))
            throw std::overflow_error("rank dimensions overflow");
        g.shape[axis]=n;
        g.input_step[axis]=std::ptrdiff_t(g.pixels);
        g.output_step[axis]=n>1 ? v.output_strides[i]:0;
        g.footprint_step[axis]=g.footprint_size;
        g.origin+=std::size_t(center)*g.footprint_size;
        g.lower[axis]=std::max(-center,1-std::ptrdiff_t(n));
        g.upper[axis]=std::min(std::ptrdiff_t(f-1)-center,std::ptrdiff_t(n-1));
        g.pixels*=n;
        g.footprint_size*=f;
    }
    const auto input_width=v.uint16 ? 2u:1u;
    if(g.pixels>bound/input_width)throw std::overflow_error("rank buffer size overflow");

    // Certify injective stores, including transposed, padded or unaligned
    // outputs. A stride separates entire blocks of all smaller strides.
    std::array<int,4> axes{0,1,2,3};
    std::sort(axes.begin(),axes.end(),[&](int a,int b){return g.output_step[a]<g.output_step[b];});
    auto span=width;
    for(auto d:axes)if(g.shape[d]>1) {
        if(g.output_step[d]<std::ptrdiff_t(span))throw std::invalid_argument("rank output stores overlap");
        const auto stride=std::size_t(g.output_step[d]),extent=g.shape[d]-1;
        if(stride>(bound-span)/extent)throw std::overflow_error("rank output strides overflow");
        span+=extent*stride;
    }
    const auto base=reinterpret_cast<std::uintptr_t>(v.output);
    const auto maximum=std::numeric_limits<std::uintptr_t>::max();
    if(span>maximum-base)throw std::overflow_error("rank pointer range overflow");
    const auto disjoint=[&](const void* data,std::size_t bytes) {
        const auto low=reinterpret_cast<std::uintptr_t>(data);
        if(bytes>maximum-low)throw std::overflow_error("rank pointer range overflow");
        const auto high=low+bytes;
        if(base>=high || base+span<=low)return;
        // Find the last store starting below high. The block certificate
        // makes this greedy descent exact even if the input lies in a gap.
        auto dst=base;
        for(auto it=axes.rbegin();it!=axes.rend();++it)if(g.shape[*it]>1) {
            const auto stride=std::size_t(g.output_step[*it]);
            dst+=std::min(g.shape[*it]-1,std::size_t((high-1-dst)/stride))*stride;
        }
        if(dst+width>low)throw std::invalid_argument("overlapping buffers are outside rank N-D coverage");
    };
    disjoint(v.image,g.pixels*input_width);
    if(v.mask)disjoint(v.mask,g.pixels);
    disjoint(v.footprint,g.footprint_size);
    return g;
}

struct NDRun {Coordinates offset;std::size_t count;};
struct NDPlan {
    std::vector<NDRun> initial;
    std::array<std::vector<NDRun>,4> enter,leave;
    std::size_t population=0;
};

NDPlan nd_plan(const RankNDView& v,const NDLayout& g,RankOperation op) {
    NDPlan plan;
    const auto omit=op==RankOperation::noise_filter ? g.origin:g.footprint_size;
    const auto active=[&](std::size_t i){return i!=omit && v.footprint[i]!=0;};
    auto delta=g.lower;
    auto index=g.origin;
    for(int d=0;d<4;++d)index-=std::size_t(-delta[d])*g.footprint_step[d];
    const auto append=[&](std::vector<NDRun>& runs) {
        if(!runs.empty()) {
            auto& prev=runs.back();
            if(prev.offset[0]==delta[0] && prev.offset[1]==delta[1] && prev.offset[2]==delta[2] &&
               prev.offset[3]+std::ptrdiff_t(prev.count)==delta[3]) {
                ++prev.count;
                return;
            }
        }
        runs.push_back({delta,1});
    };
    for(;;) {
        if(active(index)) {
            ++plan.population;
            append(plan.initial);
            for(int d=0;d<4;++d)if(g.shape[d]>1) {
                if(delta[d]==g.lower[d] || !active(index-g.footprint_step[d]))append(plan.leave[d]);
                if(delta[d]==g.upper[d] || !active(index+g.footprint_step[d]))append(plan.enter[d]);
            }
        }
        int d=3;
        for(;d>=0 && delta[d]==g.upper[d];--d) {
            index-=std::size_t(delta[d]-g.lower[d])*g.footprint_step[d];
            delta[d]=g.lower[d];
        }
        if(d<0)break;
        ++delta[d];
        index+=g.footprint_step[d];
    }
    return plan;
}

template<class T,bool Prefix,bool CountsOnly>
void nd_scan(const RankNDView& v,const NDLayout& g,const NDPlan& plan,const HistogramQuery& query,
             Histogram& hist,std::size_t begin,std::size_t end) {
    if(begin==end)return;
    // Reflected mixed-radix order: a worker can start at any traversal
    // index, then move exactly one cell per step, even across volumes.
    Coordinates pos{},direction{};
    std::ptrdiff_t pixel=0,byte=0;
    auto code=begin;
    for(int d=3;d>=0;--d) {
        const auto digit=code%g.shape[d];
        code/=g.shape[d];
        direction[d]=(code&1) ? -1:1;
        pos[d]=std::ptrdiff_t((code&1) ? g.shape[d]-1-digit:digit);
        pixel+=pos[d]*g.input_step[d];
        byte+=pos[d]*g.output_step[d];
    }
    const auto update_runs=[&](const std::vector<NDRun>& runs,int sign) {
        for(const auto& run:runs) {
            const auto t=std::size_t(pos[0]+run.offset[0]),p=std::size_t(pos[1]+run.offset[1]);
            const auto r=std::size_t(pos[2]+run.offset[2]);
            if(t>=g.shape[0] || p>=g.shape[1] || r>=g.shape[2])continue;
            const auto c=pos[3]+run.offset[3];
            const auto skip=std::max(std::ptrdiff_t{0},-c);
            if(std::size_t(skip)>=run.count || c>=std::ptrdiff_t(g.shape[3]))continue;
            const auto x=std::size_t(c+skip);
            const auto n=std::min(run.count-std::size_t(skip),g.shape[3]-x);
            const auto index=((t*g.shape[1]+p)*g.shape[2]+r)*g.shape[3]+x;
            update_samples<T,Prefix,CountsOnly>(hist,v.image,v.mask,index,n,sign,false);
        }
    };
    update_runs(plan.initial,1);
    for(;;) {
        query.write<T>(hist,v,static_cast<unsigned char*>(v.output)+byte,std::size_t(pixel));
        if(++begin==end)break;
        for(int d=3;d>=0;--d) {
            const auto step=direction[d],next=pos[d]+step;
            if(std::size_t(next)>=g.shape[d]){direction[d]=-step;continue;}
            // Disjoint reads let us subtract first, so no intermediate
            // counter or weighted sum ever exceeds a full neighborhood.
            update_runs(step>0 ? plan.leave[d]:plan.enter[d],-1);
            pos[d]=next;
            pixel+=step*g.input_step[d];
            byte+=step*g.output_step[d];
            update_runs(step>0 ? plan.enter[d]:plan.leave[d],1);
            break;
        }
    }
}

template<class T>
void nd_run(const RankNDView& v,const NDLayout& g,const NDPlan& plan,const HistogramQuery& query) {
    using R=RankOperation;
    const auto op=query.op;
    const bool prefix=op==R::equalize || op==R::median || (int(op)>=17 && int(op)<=28);
    const bool counts_only=op==R::windowed_histogram;
    const auto scan=[&](Histogram& hist,const HistogramQuery& q,std::size_t begin,std::size_t end) {
        if(prefix)nd_scan<T,true,false>(v,g,plan,q,hist,begin,end);
        else if(counts_only)nd_scan<T,false,true>(v,g,plan,q,hist,begin,end);
        else nd_scan<T,false,false>(v,g,plan,q,hist,begin,end);
    };
    const bool narrow=v.output_type==PixelType::uint8 || v.output_type==PixelType::boolean;
    const bool integral=narrow || v.output_type==PixelType::uint16;
    if((op==R::subtract_mean && integral && ((v.bins&1) || (narrow && v.bins>256))) ||
       (op==R::subtract_mean_percentile && narrow && v.bins>256)) {
        auto check=query;
        check.domain_only=true;
        auto hist=query.histogram(v.bins,prefix,counts_only);
        scan(hist,check,0,g.pixels);
    }
    const auto workers=detail::active_workers(g.pixels);
    if(workers==1) {
        auto hist=query.histogram(v.bins,prefix,counts_only);
        return scan(hist,query,0,g.pixels);
    }
    // Allocate every worker's state before the first write.
    std::vector<Histogram> states;
    states.reserve(std::size_t(workers));
    for(int i=0;i<workers;++i)states.push_back(query.histogram(v.bins,prefix,counts_only));
    std::vector<std::exception_ptr> failures(std::size_t(workers),std::exception_ptr{});
    detail::partition(g.pixels,workers,[&](auto begin,auto end,auto id){
        try{scan(states[id],query,begin,end);}catch(...){failures[id]=std::current_exception();}
    });
    for(const auto& failure:failures)if(failure)std::rethrow_exception(failure);
}
} // namespace

std::array<std::ptrdiff_t,4> rank_nd_center(std::span<const std::size_t> shape,RankOperation op,
                                           std::ptrdiff_t x,std::ptrdiff_t y,std::ptrdiff_t z) {
    const auto rank=shape.size();
    if(!rank || rank>4 || int(op)<0 || int(op)>30)throw std::invalid_argument("invalid rank dimensions or operation");
    Coordinates center{};
    if(rank==1)center[0]=x;
    else if(rank==2)center={y,x,0,0};
    else if(rank==3)center=int(op)>=16 && int(op)<=28 ? Coordinates{0,y,x,0}:Coordinates{x,y,z,0};
    else center={0,x,y,z};
    for(std::size_t d=0;d<rank;++d) {
        if(shape[d]>std::size_t(std::numeric_limits<std::ptrdiff_t>::max()))throw std::overflow_error("rank dimensions overflow");
        const auto half=std::ptrdiff_t(shape[d]/2);
        if(center[d]<-half || center[d]>=std::ptrdiff_t(shape[d])-half)
            throw std::invalid_argument("half footprint + shift must be between 0 and footprint");
        center[d]+=half;
    }
    return center;
}

void rank_nd_into(const RankNDView& v,RankOperation op,double p0,double p1,std::ptrdiff_t s0,std::ptrdiff_t s1) {
    if(int(op)<0 || int(op)>30)throw std::invalid_argument("invalid rank operation");
    if(int(op)>=17 && int(op)<=25)validate_percentiles(op,p0,p1);
    const auto g=nd_layout(v,op);
    const auto plan=nd_plan(v,g,op);
    const auto population=std::uint64_t(std::min(g.pixels,plan.population));
    const auto maximum=std::uint64_t(std::numeric_limits<std::int64_t>::max());
    const auto largest=std::uint64_t(v.bins-1);
    if(population>(std::uint64_t{1}<<52) || (largest && population>maximum/largest))
        throw std::overflow_error("rank population or sum outside defined coverage");
    if(op==RankOperation::otsu && largest && population && population>maximum/largest/population)
        throw std::overflow_error("rank decisions moment products outside defined coverage");
    const auto limit=std::numeric_limits<std::ptrdiff_t>::max();
    if(int(op)>=26 && int(op)<=28 && population &&
       (s0<std::ptrdiff_t(largest)-limit || s1>limit-std::ptrdiff_t(largest)) &&
       (!v.mask || std::any_of(v.mask,v.mask+g.pixels,[](auto value){return value!=0;})))
        throw std::invalid_argument("rank bilateral radius arithmetic outside defined coverage");
    // Decisions and bilateral never index a bin using a masked center.
    const bool masked=int(op)>=26;
    const auto logs=prepare_bins(v,op,masked && !population ? 0:g.pixels,masked ? v.mask:nullptr);
    const HistogramQuery query{op,logs,v.output_depth,false,p0,p1,s0,s1};
    if(v.uint16)nd_run<std::uint16_t>(v,g,plan,query);
    else nd_run<std::uint8_t>(v,g,plan,query);
}

void rank_percentile_into(const RankView& view,RankOperation op,double p0,double p1) {
    if(int(op)<17 || int(op)>25)throw std::invalid_argument("invalid rank percentile operation");
    validate_percentiles(op,p0,p1);
    percentile_run(view,op,p0,p1);
}
std::uint32_t rank_statistics_capabilities() noexcept {return 0xe000u;}
std::uint32_t rank_vector_capabilities() noexcept {return 0x10000u;}
void rank_statistics_into(const RankView& view,RankOperation op) {
    if(int(op)<13 || int(op)>15)throw std::invalid_argument("invalid rank statistics operation");
    statistics_run(view,op,0);
}
void rank_windowed_histogram_into(const RankView& view,std::size_t depth) {
    if(!depth)throw std::invalid_argument("rank output pixel depth must be positive");
    statistics_run(view,RankOperation::windowed_histogram,depth);
}
RankAliases rank_aliases(const RankView& view) {
    validate(view,RankOperation::minimum);return aliases(view);
}
void rank_filter_into(const RankView& view,RankOperation operation) {
    // Preserve the old admission contract for existing SDK callers.
    if(int(operation)>=5 && view.serial_alias)throw std::invalid_argument("overlapping buffers are outside rank-histogram-v2 parity");
    validate(view,operation);run(view,operation);
}
void rank_filter_into(const RankView& view,RankOperation operation,RankAliases requested) {
    validate(view,operation);
    const auto actual=aliases(view);
    if(requested.image_output!=actual.image_output || requested.mask_output!=actual.mask_output)throw std::invalid_argument("rank alias descriptor does not match accessed buffers");
    const bool feedback=actual.image_output || actual.mask_output;
    if(feedback && (int(operation)<5 || int(operation)>8))throw std::invalid_argument("overlapping buffers are outside rank alias capability");
    const auto footprint_pixels=view.footprint_shape[0]*view.footprint_shape[1]*view.footprint_shape[2];
    if(overlaps(view,view.footprint,footprint_pixels))throw std::invalid_argument("rank footprint/output alias is outside defined coverage");
    if(feedback) {
        bool zero=true;
        for(std::size_t i=0;i<footprint_pixels && zero;++i)zero=view.footprint[i]==0;
        if(!zero && view.mask) {
            zero=true;
            const auto pixels=view.shape[0]*view.shape[1]*view.shape[2];
            for(std::size_t i=0;i<pixels && zero;++i)zero=view.mask[i]==0;
        }
        const bool integral=view.output_type==PixelType::uint8 || view.output_type==PixelType::boolean || view.output_type==PixelType::uint16;
        if(operation==RankOperation::entropy && integral && !zero)throw std::invalid_argument("integral entropy feedback is outside defined coverage");
        if(actual.image_output && view.uint16) {
            if(!integral)throw std::invalid_argument("uint16 image/float output feedback is outside defined coverage");
            bool whole_words=view.output_type==PixelType::uint16 &&
                (reinterpret_cast<std::uintptr_t>(view.output)%2==reinterpret_cast<std::uintptr_t>(view.image)%2);
            for(int axis=0;axis<3;++axis)if(view.shape[axis]>1 && view.output_strides[axis]%2)whole_words=false;
            if(!whole_words && view.bins!=65536 && !zero)throw std::invalid_argument("uint16 mixed-byte feedback requires full histogram bounds");
        }
    }
    auto prepared=view;prepared.serial_alias=feedback;
    run(prepared,operation);
}
std::uint32_t rank_alias_capabilities() noexcept {return 0x1e0u;}
std::uint32_t rank_histogram_capabilities() noexcept {return 0x1fffu;}
std::uint16_t rank_max_u16(const std::uint16_t* data,std::size_t count) {
#ifdef SLIMCV_AVX2
    if(has_avx2())return simd::rank_max_u16(data,count);
#endif
    std::uint16_t result=0;for(std::size_t i=0;i<count;++i){std::uint16_t value;std::memcpy(&value,reinterpret_cast<const unsigned char*>(data)+2*i,2);result=std::max(result,value);}return result;
}
RankHalfConversion rank_half_u8(const std::uint16_t* source,std::uint8_t* output,std::size_t count) {
    if(!count)throw std::invalid_argument("zero-size array to reduction operation minimum which has no identity");
    const auto workers=detail::active_workers(count);
    struct Bounds {float low=0,high=0;bool nan=false;};
    std::vector<Bounds> bounds(std::size_t(workers),Bounds{});
    const auto read=[&](std::size_t i){std::uint16_t word;std::memcpy(&word,reinterpret_cast<const unsigned char*>(source)+2*i,2);return word;};
    detail::partition(count,workers,[&](auto begin,auto end,auto id){
        auto& result=bounds[id];
        for(auto i=begin;i<end;++i){const auto value=detail::decode_half(read(i));if(std::isnan(value))result.nan=true;else{result.low=std::min(result.low,value);result.high=std::max(result.high,value);}}
    });
    Bounds range;for(const auto& part:bounds){range.nan|=part.nan;range.low=std::min(range.low,part.low);range.high=std::max(range.high,part.high);}
    if(!range.nan && (range.low<-1 || range.high>1))throw std::invalid_argument("Images of type float must be between -1 and 1.");
    std::vector<RankHalfConversion> statuses(std::size_t(workers),RankHalfConversion{});
    detail::partition(count,workers,[&](auto begin,auto end,auto id){
        auto& info=statuses[id];
        for(auto i=begin;i<end;++i) {
            const auto bits=read(i);const float value=detail::decode_half(bits);
            if(std::isnan(value)){info.nan=true;info.invalid_multiply|=(bits&0x0200)==0;output[i]=0;continue;}
            const auto half=detail::encode_half(value*255.f);const auto product=detail::decode_half(half);
            info.overflow|=std::isfinite(value) && std::isinf(product);
            // All integers through255 are exactly representable as half.
            // Explicit ties-to-even avoids depending on host rounding mode.
            if(product<=0)output[i]=0;
            else if(product>=255)output[i]=255;
            else {auto low=int(product);const auto fraction=product-float(low);if(fraction>.5f || (fraction==.5f && (low&1)))++low;output[i]=std::uint8_t(low);}
        }
    });
    RankHalfConversion info;for(const auto& part:statuses){info.nan|=part.nan;info.invalid_multiply|=part.invalid_multiply;info.overflow|=part.overflow;}return info;
}
}
