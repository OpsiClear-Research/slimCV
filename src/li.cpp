#include "slimcv/li.hpp"
#include "slimcv/image.hpp"
#include "execution.hpp"
#include "numpy_pairwise.hpp"
#include "simd.hpp"
#include "simd_li_avx2.hpp"
#include "li_detail.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace slimcv {
namespace {
template<class T> bool constant_input(const T* input,std::size_t n) {
#ifdef SLIMCV_AVX2
    if(has_avx2()) {
        if constexpr(std::is_same_v<T,std::uint8_t>)return simd::uniform(input,n);
        else return simd::li_uniform(input,n,std::is_same_v<T,float>);
    }
#endif
    return std::all_of(input,input+n,[first=input[0]](T value){return value==first;});
}
template<class T> T pairwise(const T* values,std::size_t n) {
#ifdef SLIMCV_AVX2
    if(has_avx2())return T(simd::li_pairwise_sum(values,n,std::is_same_v<T,float>));
#endif
    return detail::pairwise_sum<T>(n, [values](std::size_t i) { return values[i]; });
}
template<class T> T sum(const T* values,std::size_t n,int workers) {
    if(workers==1 || n<8192)return pairwise(values,n);
    // Cut the original reduction tree into a fixed frontier, then combine
    // its nodes in the same order. This also works with OpenMP2/MSVC and with
    // dynamically reduced teams; worker count cannot change rounding.
    struct Node {const T* data;std::size_t count,left=0,right=0;T value=0;};
    std::vector<Node> nodes;std::vector<std::size_t> leaves;
    auto build=[&](auto&& self,const T* data,std::size_t count,int budget)->std::size_t {
        const auto id=nodes.size();nodes.push_back({data,count,0,0,0});
        if(budget>1 && count>=8192) {
            auto half=count/2;half-=half%8;
            const auto left=self(self,data,half,budget/2),right=self(self,data+half,count-half,budget-budget/2);
            nodes[id].left=left;nodes[id].right=right;
        } else leaves.push_back(id);
        return id;
    };
    build(build,values,n,workers);
    detail::partition(leaves.size(),std::min(workers,int(leaves.size())),[&](auto begin,auto end,auto){for(auto i=begin;i<end;++i){auto& node=nodes[leaves[i]];node.value=pairwise(node.data,node.count);}});
    for(std::size_t i=nodes.size();i-- >0;)if(nodes[i].left)nodes[i].value=T(nodes[nodes[i].left].value+nodes[nodes[i].right].value);
    return nodes[0].value;
}
template<class T> T mean(const T* values,std::size_t n,int workers,std::size_t block=0) {
    if(!n)return std::numeric_limits<T>::quiet_NaN();
    T total=0;
    if(block && n>block) {
        const auto chunks=n/block+(n%block!=0);
        if(workers==1 && chunks<=1024) {
            T partial[1024];
            for(std::size_t i=0;i<chunks;++i)partial[i]=pairwise(values+i*block,std::min(block,n-i*block));
            for(std::size_t i=0;i<chunks;++i)total=T(total+partial[i]);
        } else {
            std::vector<T> partial(chunks);
            detail::partition(chunks,std::min(workers,int(chunks)),[&](auto begin,auto end,auto){for(auto i=begin;i<end;++i)partial[i]=pairwise(values+i*block,std::min(block,n-i*block));});
            for(const auto value:partial)total=T(total+value);
        }
    } else total=sum(values,n,workers);
    return T(double(total)/double(n));
}
template<class T> detail::LiScan scan(const T* input,std::size_t n,T first) {
    detail::LiScan result;
    std::size_t i=0;
#ifdef SLIMCV_AVX2
    if(has_avx2())i=simd::li_scan(input,n,std::is_same_v<T,float>,double(first),result);
#endif
    for(;i<n;++i) {
        const auto value=input[i];if(std::isnan(value))continue;
        ++result.valid;result.constant=result.constant && value==first;
        if(!std::isfinite(value))continue;
        ++result.finite;result.low=std::min(result.low,double(value));result.high=std::max(result.high,double(value));
    }
    return result;
}
template<class T> void shift(const T* input,T* output,std::size_t n,T low) {
    std::size_t i=0;
#ifdef SLIMCV_AVX2
    if(has_avx2())i=simd::li_shift(input,output,n,std::is_same_v<T,float>,double(low));
#endif
    for(;i<n;++i)output[i]=T(input[i]-low);
}
template<class T> std::size_t low_count(const T* input,std::size_t n,T pivot) {
    std::size_t i=0,count=0;
#ifdef SLIMCV_AVX2
    if(has_avx2())i=simd::li_count(input,n,std::is_same_v<T,float>,double(pivot),count);
#endif
    for (; i < n; ++i) {
        count += input[i] <= pivot;
    }
    return count;
}
template<class T> std::size_t compact(const T* input,std::size_t n,T pivot,T* low,T* high,std::size_t low_cap,std::size_t high_cap) {
    std::size_t i=0,left=0,right=0;
#ifdef SLIMCV_AVX2
    if(has_avx2())i=simd::li_partition(input,n,std::is_same_v<T,float>,double(pivot),low,high,low_cap,high_cap,left,right);
#else
    (void)low_cap;(void)high_cap;
#endif
    for(;i<n;++i) {const auto value=input[i];if(value<=pivot)low[left++]=value;else high[right++]=value;}
    return left;
}
template<class T> std::size_t partition_values(const std::vector<T>& values,T pivot,std::vector<T>& low,std::vector<T>& high,int workers) {
    const auto n=values.size();
    if(workers==1)return compact(values.data(),n,pivot,low.data(),high.data(),low.size(),high.size());
    struct Segment {std::size_t begin=0,end=0,left=0,low=0,high=0;};
    std::vector<Segment> segments(std::size_t(workers),Segment{});
    detail::partition(n,workers,[&](auto begin,auto end,auto id){segments[id]={begin,end,low_count(values.data()+begin,end-begin,pivot),0,0};});
    std::size_t left=0,right=0;
    for(auto& segment:segments) {segment.low=left;segment.high=right;left+=segment.left;right+=segment.end-segment.begin-segment.left;}
    // Process the recorded segments even if the second OpenMP team is smaller.
    detail::partition(segments.size(),workers,[&](auto begin,auto end,auto){
        for(auto j=begin;j<end;++j) {
            const auto& s=segments[j];if(s.begin==s.end)continue;
            compact(values.data()+s.begin,s.end-s.begin,pivot,low.data()+s.low,high.data()+s.high,s.left,s.end-s.begin-s.left);
        }
    });
    return left;
}
template<class T> void build_prefix_suffix(const std::vector<T>& sorted,int workers,
    std::vector<double>& prefix_sum,std::vector<double>& suffix_sum) {
    const auto n=sorted.size();
    prefix_sum.resize(n+1);
    suffix_sum.resize(n+1);
    prefix_sum[0]=0.;
    suffix_sum[n]=0.;
    if(!n)return;
    if(workers==1 || n<8192) {
        double sf=0.,cf=0.;
        for(std::size_t i=0;i<n;++i) {
            const double x=double(sorted[i]);
            const double t=sf+x;
            cf+=(std::abs(sf)>=std::abs(x)) ? ((sf-t)+x) : ((x-t)+sf);
            sf=t;
            prefix_sum[i+1]=sf+cf;
        }
        double sb=0.,cb=0.;
        for(std::size_t i=n;i-->0;) {
            const double x=double(sorted[i]);
            const double t=sb+x;
            cb+=(std::abs(sb)>=std::abs(x)) ? ((sb-t)+x) : ((x-t)+sb);
            sb=t;
            suffix_sum[i]=sb+cb;
        }
        return;
    }
    struct Chunk {std::size_t begin=0,end=0;double fwd=0.,bwd=0.;};
    std::vector<Chunk> chunks{static_cast<std::size_t>(workers)};
    detail::partition(n,workers,[&](auto begin,auto end,auto id){
        chunks[id].begin=begin;chunks[id].end=end;
        double sf=0.,cf=0.;
        for(auto i=begin;i<end;++i) {
            const double x=double(sorted[i]);
            const double t=sf+x;
            cf+=(std::abs(sf)>=std::abs(x)) ? ((sf-t)+x) : ((x-t)+sf);
            sf=t;
            prefix_sum[i+1]=sf+cf;
        }
        chunks[id].fwd=sf+cf;
        double sb=0.,cb=0.;
        for(auto i=end;i-->begin;) {
            const double x=double(sorted[i]);
            const double t=sb+x;
            cb+=(std::abs(sb)>=std::abs(x)) ? ((sb-t)+x) : ((x-t)+sb);
            sb=t;
            suffix_sum[i]=sb+cb;
        }
        chunks[id].bwd=sb+cb;
    });
    std::vector<double> fwd_off(std::size_t(workers),0.),bwd_off(std::size_t(workers),0.);
    double acc=0.;
    for(int id=0;id<workers;++id){fwd_off[std::size_t(id)]=acc;acc+=chunks[std::size_t(id)].fwd;}
    acc=0.;
    for(int id=workers;id-->0;){bwd_off[std::size_t(id)]=acc;acc+=chunks[std::size_t(id)].bwd;}
    detail::partition(std::size_t(workers),workers,[&](auto begin,auto end,auto){
        for(auto id=begin;id<end;++id) {
            const auto b=chunks[id].begin,e=chunks[id].end;
            const double fo=fwd_off[id],bo=bwd_off[id];
            if(fo!=0.)for(auto i=b+1;i<=e;++i)prefix_sum[i]+=fo;
            if(bo!=0.)for(auto i=b;i<e;++i)suffix_sum[i]+=bo;
        }
    });
}

template<class T> double prepare_sorted(const std::vector<T>& values,int workers,
    std::vector<T>& sorted_out,std::vector<double>& prefix_sum,std::vector<double>& suffix_sum) {
    const auto n=values.size();
    if(n<=1) {
        sorted_out=values;
        build_prefix_suffix(sorted_out,1,prefix_sum,suffix_sum);
        return std::numeric_limits<double>::quiet_NaN();
    }
    if(n<=4096) {
        sorted_out=values;
        std::sort(sorted_out.begin(),sorted_out.end());
        T spacing=std::numeric_limits<T>::infinity();
        bool found=false;
        for(std::size_t i=1;i<n;++i) {
            if(sorted_out[i]!=sorted_out[i-1]) {
                spacing=std::min(spacing,T(sorted_out[i]-sorted_out[i-1]));
                found=true;
            }
        }
        build_prefix_suffix(sorted_out,1,prefix_sum,suffix_sum);
        return found ? double(spacing) : std::numeric_limits<double>::quiet_NaN();
    }
    using Key=std::conditional_t<sizeof(T)==4,std::uint32_t,std::uint64_t>;
    std::vector<Key> keys(n),scratch(n);
    std::vector<std::pair<Key,Key>> minmax(std::size_t(workers),{std::numeric_limits<Key>::max(),Key(0)});
    detail::partition(n,workers,[&](auto begin,auto end,auto id){
        Key lo=std::numeric_limits<Key>::max(),hi=0;
        for(auto i=begin;i<end;++i){
            Key bits;std::memcpy(&bits,&values[i],sizeof(T));
            const Key k=values[i]==0 ? Key(0) : bits;
            keys[i]=k;
            if(k<lo)lo=k;
            if(k>hi)hi=k;
        }
        minmax[id]={lo,hi};
    });
    Key min_key=std::numeric_limits<Key>::max(),max_key=0;
    for(const auto& mm:minmax){
        if(mm.first<min_key)min_key=mm.first;
        if(mm.second>max_key)max_key=mm.second;
    }
    if(min_key>=max_key) {
        sorted_out.assign(n,values[0]==0 ? T(0) : values[0]);
        build_prefix_suffix(sorted_out,workers,prefix_sum,suffix_sum);
        return std::numeric_limits<double>::quiet_NaN();
    }
    const Key diff=min_key^max_key;
    const unsigned diff_msb=unsigned(sizeof(Key)*8-1-std::countl_zero(diff));
    const unsigned shift=diff_msb>=10 ? diff_msb-10u : 0u;

    struct Segment {std::size_t begin=0,end=0;};
    constexpr std::size_t num_buckets=2048;
    std::vector<Segment> segments(std::size_t(workers),Segment{});
    std::vector<std::array<std::size_t,num_buckets>> counts{std::size_t(workers)};
    for(auto& c:counts)c.fill(0);
    detail::partition(n,workers,[&](auto begin,auto end,auto id){
        segments[id]={begin,end};
        auto& c=counts[id];
        for(auto i=begin;i<end;++i)++c[(keys[i]>>shift)&2047u];
    });
    std::array<std::size_t,num_buckets+1> bucket_offsets{};
    std::size_t position=0;
    for(std::size_t b=0;b<num_buckets;++b){
        bucket_offsets[b]=position;
        for(auto& c:counts){const auto len=c[b];c[b]=position;position+=len;}
    }
    bucket_offsets[num_buckets]=position;
    detail::partition(segments.size(),workers,[&](auto begin,auto end,auto){
        for(auto id=begin;id<end;++id){
            auto next=counts[id];
            for(auto i=segments[id].begin;i<segments[id].end;++i){
                const auto k=keys[i];
                scratch[next[(k>>shift)&2047u]++]=k;
            }
        }
    });

    struct BucketSummary {bool present=false,has_spacing=false;T first=0,last=0,spacing=0;};
    std::array<BucketSummary,num_buckets> summaries{};
    auto process_bucket=[&](std::size_t b_start,std::size_t b_end,unsigned cur_shift)->BucketSummary {
        BucketSummary res{};
        if(b_start>=b_end)return res;
        res.present=true;
        if(cur_shift==0 || b_end-b_start==1){
            T val;std::memcpy(&val,&scratch[b_start],sizeof(T));
            res.first=val;res.last=val;
            return res;
        }
        auto sort_small=[](Key* ptr,std::size_t len,BucketSummary& out){
            std::sort(ptr,ptr+len);
            T prev;std::memcpy(&prev,&ptr[0],sizeof(T));
            out.first=prev;
            T sp=std::numeric_limits<T>::infinity();
            bool has_sp=false;
            Key prev_k=ptr[0];
            for(std::size_t i=1;i<len;++i){
                if(ptr[i]==prev_k)continue;
                T cur;std::memcpy(&cur,&ptr[i],sizeof(T));
                sp=std::min(sp,T(cur-prev));
                has_sp=true;
                prev=cur;prev_k=ptr[i];
            }
            out.last=prev;
            out.has_spacing=has_sp;
            out.spacing=sp;
        };
        const std::size_t len=b_end-b_start;
        if(len<=1024){
            sort_small(scratch.data()+b_start,len,res);
            return res;
        }
        // Recurse one 11-bit MSD level into keys[b_start..b_end) for skewed large buckets.
        Key lo=scratch[b_start],hi=scratch[b_start];
        for(std::size_t i=b_start+1;i<b_end;++i){
            const auto k=scratch[i];
            if(k<lo)lo=k;
            if(k>hi)hi=k;
        }
        if(lo>=hi){
            T val;std::memcpy(&val,&lo,sizeof(T));
            res.first=val;res.last=val;
            return res;
        }
        const unsigned sub_msb=unsigned(sizeof(Key)*8-1-std::countl_zero(lo^hi));
        const unsigned sub_shift=sub_msb>=10 ? sub_msb-10u : 0u;
        std::array<std::size_t,num_buckets> sub_cnt{};
        for(std::size_t i=b_start;i<b_end;++i)++sub_cnt[(scratch[i]>>sub_shift)&2047u];
        std::array<std::size_t,num_buckets+1> sub_off{};
        std::size_t pos=b_start;
        for(std::size_t sb=0;sb<num_buckets;++sb){sub_off[sb]=pos;const auto l=sub_cnt[sb];sub_cnt[sb]=pos;pos+=l;}
        sub_off[num_buckets]=pos;
        for(std::size_t i=b_start;i<b_end;++i){
            const auto k=scratch[i];
            keys[sub_cnt[(k>>sub_shift)&2047u]++]=k;
        }
        bool first_sub=true,has_sp=false;
        T prev_last=0,sp=std::numeric_limits<T>::infinity();
        for(std::size_t sb=0;sb<num_buckets;++sb){
            const auto s0=sub_off[sb],s1=sub_off[sb+1];
            if(s0>=s1)continue;
            BucketSummary sub_res{};
            if(sub_shift==0 || s1-s0==1){
                T val;std::memcpy(&val,&keys[s0],sizeof(T));
                sub_res.first=val;sub_res.last=val;
            } else {
                sort_small(keys.data()+s0,s1-s0,sub_res);
            }
            if(first_sub){res.first=sub_res.first;first_sub=false;}
            else{sp=std::min(sp,T(sub_res.first-prev_last));has_sp=true;}
            if(sub_res.has_spacing){sp=std::min(sp,sub_res.spacing);has_sp=true;}
            prev_last=sub_res.last;
        }
        std::copy_n(keys.data()+b_start,len,scratch.data()+b_start);
        res.last=prev_last;
        res.has_spacing=has_sp;
        res.spacing=sp;
        return res;
    };

    if(workers==1){
        for(std::size_t b=0;b<num_buckets;++b)
            summaries[b]=process_bucket(bucket_offsets[b],bucket_offsets[b+1],shift);
    } else {
        std::atomic<std::size_t> cursor{0};
        detail::partition(std::size_t(workers),workers,[&](auto,auto,auto){
            for(std::size_t b;(b=cursor.fetch_add(1,std::memory_order_relaxed))<num_buckets;)
                summaries[b]=process_bucket(bucket_offsets[b],bucket_offsets[b+1],shift);
        });
    }

    sorted_out.resize(n);
    detail::partition(n,workers,[&](auto begin,auto end,auto){
        for(auto i=begin;i<end;++i)std::memcpy(&sorted_out[i],&scratch[i],sizeof(T));
    });
    build_prefix_suffix(sorted_out,workers,prefix_sum,suffix_sum);

    T spacing=std::numeric_limits<T>::infinity(),previous=0;bool found=false,first=true;
    for(const auto& s:summaries){
        if(!s.present)continue;
        if(!first){spacing=std::min(spacing,T(s.first-previous));found=true;}
        if(s.has_spacing){spacing=std::min(spacing,s.spacing);found=true;}
        previous=s.last;first=false;
    }
    return found ? double(spacing) : std::numeric_limits<double>::quiet_NaN();
}
struct ActiveLogPair {
    detail::LiLogPairFn fn = nullptr;
    double (*match_log)(double, bool, void*) = nullptr;
};
thread_local ActiveLogPair tls_log_pair{};

template<class T> void log_pair(T a,T b,const LiMath* math,T& out_a,T& out_b) {
    if(math && math->log) {
        if(tls_log_pair.fn && math->log==tls_log_pair.match_log) {
            double oa=0,ob=0;
            tls_log_pair.fn(double(a),double(b),std::is_same_v<T,float>,math->context,oa,ob);
            out_a=T(oa);out_b=T(ob);
            return;
        }
        out_a=T(math->log(double(a),std::is_same_v<T,float>,math->context));
        out_b=T(math->log(double(b),std::is_same_v<T,float>,math->context));
        return;
    }
    out_a=std::log(a);out_b=std::log(b);
}
template<class T> struct SortedCache {
    std::once_flag once;
    double spacing=std::numeric_limits<double>::quiet_NaN();
    std::vector<T> sorted;
    std::vector<double> prefix_sum,suffix_sum;
    void ensure(const std::vector<T>& values) {
        std::call_once(once,[&]{
            spacing=prepare_sorted(values,detail::active_workers(values.size()),sorted,prefix_sum,suffix_sum);
        });
    }
};
template<class T> LiResult floating_run(const std::vector<T>& values,SortedCache<T>& cache,
    T low,double tolerance,bool has_guess,double guess,const LiMath* math) {
    const auto n=values.size();
    const bool use_legacy=(n<=4096) || std::is_same_v<T,float>;
    if(!use_legacy) {
        cache.ensure(values);
        T next=has_guess ? T(guess) : T(cache.prefix_sum[n]/double(n));
        if(!std::isfinite(next))return {0,false,32};
        LiResult result;
        if(math && math->iteration)math->iteration(double(T(next+low)),false,math->context);
        bool first=true;T current=0;std::size_t iterations=0;
        while((first ? std::abs(double(next)+2*tolerance) : double(std::abs(T(next-current))))>tolerance) {
            first=false;current=next;
            const auto it=std::upper_bound(cache.sorted.begin(),cache.sorted.end(),current);
            const auto left=std::size_t(it-cache.sorted.begin()),right=n-left;
            const T mean_back=left ? T(cache.prefix_sum[left]/double(left)) : std::numeric_limits<T>::quiet_NaN();
            const T mean_fore=right ? T(cache.suffix_sum[left]/double(right)) : std::numeric_limits<T>::quiet_NaN();
            if(!right)result.status|=1;
            if(!std::isfinite(mean_back) || (!std::isfinite(mean_fore) && right))return {0,false,32};
            if(mean_back==0)break;
            T log_back=0,log_fore=0;
            log_pair(mean_back,mean_fore,math,log_back,log_fore);
            const auto numerator=T(mean_back-mean_fore),denominator=T(log_back-log_fore);
            next=T(numerator/denominator);result.updated=true;
            if(math && math->iteration)math->iteration(double(T(next+low)),true,math->context);
            if(math && math->poll && ((++iterations%1024)==0 || n>=8192))math->poll(math->context);
        }
        result.value=double(T(next+low));return result;
    }
    const int workers=detail::active_workers(n);
    const auto block=math ? math->reduction_block : 0;
    T next=has_guess ? T(guess) : mean(values.data(),n,workers,block);
    if(!std::isfinite(next))return {0,false,32};
    LiResult result;std::vector<T> back(n+8),fore(n+8);
    if(math && math->iteration)math->iteration(double(T(next+low)),false,math->context);
    bool first=true;T current=0;std::size_t iterations=0;
    while((first ? std::abs(double(next)+2*tolerance) : double(std::abs(T(next-current))))>tolerance) {
        first=false;current=next;
        const auto left=partition_values(values,current,back,fore,workers),right=n-left;
        const auto mean_fore=mean(fore.data(),right,workers,block),mean_back=mean(back.data(),left,workers,block);
        if(!right)result.status|=1;
        if(!std::isfinite(mean_back) || (!std::isfinite(mean_fore) && right))return {0,false,32};
        if(mean_back==0)break;
        T log_back=0,log_fore=0;
        log_pair(mean_back,mean_fore,math,log_back,log_fore);
        const auto numerator=T(mean_back-mean_fore),denominator=T(log_back-log_fore);
        next=T(numerator/denominator);result.updated=true;
        if(math && math->iteration)math->iteration(double(T(next+low)),true,math->context);
        if(math && math->poll && ((++iterations%1024)==0 || n>=8192))math->poll(math->context);
    }
    result.value=double(T(next+low));return result;
}
}
struct LiImage::Impl {
    PixelType type;LiKind kind=LiKind::ready;double early=0,low=0,high=0;
    std::size_t count=0;
    std::array<double,257> histogram_count{},histogram_sum{};
    double initial=0;
    std::vector<float> single;
    std::vector<double> wide;
    mutable SortedCache<float> single_cache;
    mutable SortedCache<double> wide_cache;
    template<class T> void prepare(const T* input,std::size_t n,std::vector<T>& values) {
        if(!std::isnan(input[0]) && constant_input(input,n)){kind=LiKind::constant;early=double(input[0]);return;}
        std::size_t first=0;while(first<n && std::isnan(input[first]))++first;
        if(first==n){kind=LiKind::empty;return;}
        const auto stats=scan(input,n,input[first]);
        if(stats.constant){kind=LiKind::constant;early=double(input[first]);return;}
        if(!stats.finite){kind=LiKind::infinities;return;}
        low=stats.low;high=double(T(T(stats.high)-T(low)));count=stats.finite;
        if(!std::isfinite(high)){kind=LiKind::unsupported;return;}
        values.resize(count);
        if(stats.finite==n)detail::partition(n,detail::active_workers(n),[&](auto begin,auto end,auto){shift(input+begin,values.data()+begin,end-begin,T(low));});
        else {std::size_t j=0;for(std::size_t i=0;i<n;++i)if(std::isfinite(input[i]))values[j++]=T(input[i]-T(low));}
    }
};
LiImage::LiImage(const void* source,std::size_t n,PixelType type):impl_(new Impl) {
    auto& s=*impl_;s.type=type;
    if(n>std::size_t(std::numeric_limits<std::ptrdiff_t>::max())/sizeof(double))throw std::overflow_error("Li image dimensions overflow");
    if(n && !source)throw std::invalid_argument("nonnull Li input required");
    if(!n){s.kind=LiKind::empty;return;}
    if(type==PixelType::boolean) {
        const auto* values=static_cast<const unsigned char*>(source);const bool first=values[0]!=0;
        s.kind=LiKind::constant;s.early=first;
        for(std::size_t i=1;i<n;++i)if((values[i]!=0)!=first){s.kind=LiKind::boolean_error;break;}
    } else if(type==PixelType::uint8 || type==PixelType::uint16) {
        std::vector<std::uint8_t> packed;
        const auto* values=static_cast<const std::uint8_t*>(source);
        if(type==PixelType::uint16) {
            // This bounded partition has exactly the existing byte histogram.
            // Check the sample bound before touching caller storage. No uint16
            // value outside 0..255 is admitted, including constant inputs.
            if(n>2147483647){s.kind=LiKind::unsupported;return;}
            const auto* wide=static_cast<const unsigned char*>(source);
            packed.resize(n);
            for(std::size_t i=0;i<n;++i) {
                std::uint16_t value;std::memcpy(&value,wide+i*sizeof(value),sizeof(value));
                if(value>255){s.kind=LiKind::unsupported;return;}
                packed[i]=std::uint8_t(value);
            }
            values=packed.data();s.type=PixelType::uint8;
        }
        if(constant_input(values,n)){s.kind=LiKind::constant;s.early=double(values[0]);return;}
        const auto counts=histogram_u8(values,1,n);
        std::size_t low=0,high=255;while(!counts[low])++low;while(!counts[high])--high;
        if(low==high){s.kind=LiKind::constant;s.early=double(low);return;}
        s.low=double(low);s.high=double(high-low);s.count=n;
        double sum=0;
        for(std::size_t i=low;i<=high;++i) {
            const auto at=i-low;const double weight=float(counts[i]);
            s.histogram_count[at+1]=s.histogram_count[at]+weight;
            s.histogram_sum[at+1]=s.histogram_sum[at]+weight*double(at);
            sum+=double(counts[i])*double(at);
        }
        s.initial=sum/double(n);
    } else if(type==PixelType::float32)s.prepare(static_cast<const float*>(source),n,s.single);
    else if(type==PixelType::float64)s.prepare(static_cast<const double*>(source),n,s.wide);
    else throw std::invalid_argument("Li input types are boolean, uint8, float32 and float64");
}
LiImage::~LiImage()=default;
LiKind LiImage::kind()const{return impl_->kind;}
double LiImage::value()const{return impl_->early;}
double LiImage::minimum()const{return impl_->low;}
double LiImage::maximum()const{return impl_->high;}
double LiImage::spacing()const {
    const auto& s=*impl_;
    if(s.kind!=LiKind::ready)throw std::invalid_argument("Li spacing requires prepared finite input");
    if(s.type==PixelType::uint8)return 1.;
    if(s.type==PixelType::float32){s.single_cache.ensure(s.single);return s.single_cache.spacing;}
    s.wide_cache.ensure(s.wide);return s.wide_cache.spacing;
}
LiResult LiImage::run(double tolerance,bool has_guess,double guess,const LiMath* math)const {
    const auto& s=*impl_;
    if(s.kind!=LiKind::ready)throw std::invalid_argument("Li iteration requires prepared finite input");
    if(tolerance<0)throw std::invalid_argument("Li tolerance must be nonnegative");
    if(s.type==PixelType::float32)return floating_run(s.single,s.single_cache,float(s.low),tolerance,has_guess,guess,math);
    if(s.type==PixelType::float64)return floating_run(s.wide,s.wide_cache,s.low,tolerance,has_guess,guess,math);
    double next=has_guess ? guess : s.initial,current=-2*tolerance;LiResult result;
    const auto bins=std::size_t(s.high)+1;
    std::size_t iterations=0;
    if(math && math->iteration)math->iteration(next+s.low,false,math->context);
    while(std::abs(next-current)>tolerance) {
        current=next;
        const auto split=current<0 ? std::size_t(0) : current>=s.high ? bins : std::size_t(std::floor(current))+1;
        const auto back_weight=s.histogram_count[split],fore_weight=s.histogram_count[bins]-back_weight;
        const auto mean_back=s.histogram_sum[split]/back_weight;
        const auto mean_fore=(s.histogram_sum[bins]-s.histogram_sum[split])/fore_weight;
        if(mean_back==0)break;
        double log_back=0,log_fore=0;
        log_pair(mean_back,mean_fore,math,log_back,log_fore);
        next=(mean_back-mean_fore)/(log_back-log_fore);result.updated=true;
        if(math && math->iteration)math->iteration(next+s.low,true,math->context);
        if(math && math->poll && (++iterations%1024)==0)math->poll(math->context);
    }
    result.value=next+s.low;return result;
}
namespace {
template<class T> LiDirectResult direct_floating(const T* input,std::size_t n,const LiMath* math) {
    bool has_valid=false,all_equal=true;
    T first_valid=0;
    std::size_t finite_count=0;
    double low_d=std::numeric_limits<double>::infinity(),high_d=-std::numeric_limits<double>::infinity();
    for(std::size_t i=0;i<n;++i) {
        const T v=input[i];
        if(std::isnan(v))continue;
        if(!has_valid){first_valid=v;has_valid=true;}
        else if(v!=first_valid)all_equal=false;
        if(!std::isfinite(v))continue;
        ++finite_count;
        low_d=std::min(low_d,double(v));
        high_d=std::max(high_d,double(v));
    }
    if(!has_valid)return {LiKind::empty,0.0,false,0u,false};
    if(all_equal)return {LiKind::constant,double(first_valid),false,0u,false};
    if(!finite_count)return {LiKind::infinities,0.0,false,0u,false};
    const T low=T(low_d);
    const double high_shifted=double(T(T(high_d)-low));
    if(!std::isfinite(high_shifted))return {LiKind::unsupported,0.0,false,0u,false};
    alignas(32) T values[1024];
    if(finite_count==n) {
        for(std::size_t i=0;i<n;++i)values[i]=T(input[i]-low);
    } else {
        std::size_t j=0;
        for(std::size_t i=0;i<n;++i)if(std::isfinite(input[i]))values[j++]=T(input[i]-low);
    }
    if(finite_count<=1)return {LiKind::ready,0.0,false,0u,true};
    T sorted[1024];
    std::copy_n(values,finite_count,sorted);
    std::sort(sorted,sorted+finite_count);
    T spacing=std::numeric_limits<T>::infinity();
    bool found=false;
    for(std::size_t i=1;i<finite_count;++i) {
        if(sorted[i]!=sorted[i-1]) {
            spacing=std::min(spacing,T(sorted[i]-sorted[i-1]));
            found=true;
        }
    }
    if(!found)return {LiKind::ready,0.0,false,0u,true};
    const double sp=double(spacing);
    if constexpr(std::is_same_v<T,float>) {
        if(sp<2.0*static_cast<double>(std::numeric_limits<float>::min()))
            return {LiKind::ready,sp,false,128u,false};
    }
    const double tolerance=sp*0.5;
    const auto block=math ? math->reduction_block : 0;
    T next=mean(values,finite_count,1,block);
    if(!std::isfinite(next))return {LiKind::ready,0.0,false,32u,false};
    alignas(32) T back[1024+8],fore[1024+8];
    if(math && math->iteration)math->iteration(double(T(next+low)),false,math->context);
    LiDirectResult res;
    bool first=true;T current=0;std::size_t iterations=0;
    while((first ? std::abs(double(next)+2*tolerance) : double(std::abs(T(next-current))))>tolerance) {
        first=false;current=next;
        const auto left=compact(values,finite_count,current,back,fore,1024+8,1024+8),right=finite_count-left;
        const auto mean_fore=mean(fore,right,1,block),mean_back=mean(back,left,1,block);
        if(!right)res.status|=1;
        if(!std::isfinite(mean_back) || (!std::isfinite(mean_fore) && right))return {LiKind::ready,0.0,false,32u,false};
        if(mean_back==0)break;
        T log_back=0,log_fore=0;
        log_pair(mean_back,mean_fore,math,log_back,log_fore);
        const auto numerator=T(mean_back-mean_fore),denominator=T(log_back-log_fore);
        next=T(numerator/denominator);res.updated=true;
        if(math && math->iteration)math->iteration(double(T(next+low)),true,math->context);
        if(math && math->poll && (++iterations%1024)==0)math->poll(math->context);
    }
    res.value=double(T(next+low));
    return res;
}
} // namespace
LiDirectResult threshold_li_direct(const void* source,std::size_t n,PixelType type,const LiMath* math) {
    if(n>1024)throw std::invalid_argument("threshold_li_direct requires n <= 1024");
    if(n && !source)throw std::invalid_argument("nonnull Li input required");
    if(!n)return {LiKind::empty,0.0,false,0u,false};
    if(type==PixelType::boolean) {
        const auto* values=static_cast<const unsigned char*>(source);
        const bool first=values[0]!=0;
        for(std::size_t i=1;i<n;++i)if((values[i]!=0)!=first)return {LiKind::boolean_error,0.0,false,0u,false};
        return {LiKind::constant,double(first),false,0u,false};
    }
    if(type==PixelType::uint8) {
        const auto* values=static_cast<const std::uint8_t*>(source);
        std::uint16_t counts[256]{};
        std::uint8_t low=255,high=0;
        for(std::size_t i=0;i<n;++i) {
            const auto v=values[i];
            ++counts[v];
            if(v<low)low=v;
            if(v>high)high=v;
        }
        if(low==high)return {LiKind::constant,double(low),false,0u,false};
        const std::size_t bins=std::size_t(high-low)+1;
        double h_count[257],h_sum[257];
        h_count[0]=0.0;h_sum[0]=0.0;
        double total_sum=0.0;
        for(std::size_t i=low;i<=high;++i) {
            const auto at=i-low;
            const double weight=float(counts[i]);
            h_count[at+1]=h_count[at]+weight;
            h_sum[at+1]=h_sum[at]+weight*double(at);
            total_sum+=double(counts[i])*double(at);
        }
        const double high_shifted=double(high-low);
        double next=total_sum/double(n);
        constexpr double tolerance=0.5;
        double current=-2.0*tolerance;
        LiDirectResult res;
        std::size_t iterations=0;
        if(math && math->iteration)math->iteration(next+double(low),false,math->context);
        while(std::abs(next-current)>tolerance) {
            current=next;
            const auto split=current<0 ? std::size_t(0)
                : current>=high_shifted ? bins : std::size_t(std::floor(current))+1;
            const auto back_weight=h_count[split],fore_weight=h_count[bins]-back_weight;
            const auto mean_back=h_sum[split]/back_weight;
            const auto mean_fore=(h_sum[bins]-h_sum[split])/fore_weight;
            if(mean_back==0)break;
            double log_back=0,log_fore=0;
            log_pair(mean_back,mean_fore,math,log_back,log_fore);
            next=(mean_back-mean_fore)/(log_back-log_fore);
            res.updated=true;
            if(math && math->iteration)math->iteration(next+double(low),true,math->context);
            if(math && math->poll && (++iterations%1024)==0)math->poll(math->context);
        }
        res.value=next+double(low);
        return res;
    }
    if(type==PixelType::float32 || type==PixelType::float64) {
#ifdef SLIMCV_AVX2
        if(has_avx2()) {
            const auto pair_fn=(math && math->log && math->log==tls_log_pair.match_log) ? tls_log_pair.fn : nullptr;
            return simd::li_direct_floating_avx2(source,n,type==PixelType::float32,math,pair_fn);
        }
#endif
        if(type==PixelType::float32)return direct_floating(static_cast<const float*>(source),n,math);
        return direct_floating(static_cast<const double*>(source),n,math);
    }
    throw std::invalid_argument("Li input types are boolean, uint8, float32 and float64");
}
namespace detail {
LiResult li_run_with_log_pair(const LiImage& image, double tolerance, bool has_guess, double guess,
                              const LiMath* math, LiLogPairFn pair_fn) {
    struct Scope {
        ActiveLogPair prev;
        explicit Scope(ActiveLogPair next) : prev(tls_log_pair) { tls_log_pair = next; }
        ~Scope() { tls_log_pair = prev; }
    } scope({pair_fn, math ? math->log : nullptr});
    return image.run(tolerance, has_guess, guess, math);
}
LiDirectResult threshold_li_direct_with_log_pair(const void* source, std::size_t n, PixelType type,
                                                 const LiMath* math, LiLogPairFn pair_fn) {
    struct Scope {
        ActiveLogPair prev;
        explicit Scope(ActiveLogPair next) : prev(tls_log_pair) { tls_log_pair = next; }
        ~Scope() { tls_log_pair = prev; }
    } scope({pair_fn, math ? math->log : nullptr});
    return threshold_li_direct(source, n, type, math);
}
} // namespace detail
}
