#include "slimcv/threshold.hpp"
#include "slimcv/runtime.hpp"
#include "execution.hpp"
#include "simd.hpp"
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace slimcv {
namespace {
// Invert one rounded addition over nonnegative binary32 values. The bit
// patterns are ordered as unsigned integers, including the upper bound.
float required_prefix(float term,float target) {
    if(term>=target)return 0.f;
    std::uint32_t target_bits;
    std::memcpy(&target_bits,&target,sizeof(target_bits));
    const std::uint32_t prev_bits=target_bits-1;
    float prev;
    std::memcpy(&prev,&prev_bits,sizeof(prev));
    const double raw=0.5*(double(prev)+double(target))-double(term);
    float x=raw<=0.0 ? 0.f : static_cast<float>(raw);
    std::uint32_t bits;
    std::memcpy(&bits,&x,sizeof(bits));
    if(x+term>=target) {
        while(bits>0) {
            const std::uint32_t below_bits=bits-1;
            float below;
            std::memcpy(&below,&below_bits,sizeof(below));
            if(below+term>=target){bits=below_bits;x=below;}
            else break;
        }
    } else {
        while(bits<target_bits) {
            ++bits;
            std::memcpy(&x,&bits,sizeof(x));
            if(x+term>=target)break;
        }
    }
    return x;
}

template<class Row,class Index>
std::vector<std::size_t> interval_multiotsu(const std::vector<float>& lut,
    const std::vector<float>& tail,std::size_t classes,std::size_t n,Row row,Index index,int workers) {
    const auto steps=classes-2;
    const auto segment=[&](std::size_t left,std::size_t right) {
        const auto start=index(left)+1;
        return lut[row(start)+index(right)-start];
    };
    std::vector<float> final(n,0.f);
    // The scorer adds the tail immediately after the first interval. Fix
    // the last threshold so every state starts with that same tail score.
    const auto span=n>steps+1 ? n-1-steps : std::size_t(0);
    const auto pairs=(span+1)/2;
    const int dp_workers=(workers>1 && span>=16 && steps>=2) ? int(std::min(std::size_t(workers),pairs)) : 1;
    detail::partition(pairs,dp_workers,[&](std::size_t begin,std::size_t end,std::size_t) {
        std::vector<float> previous(n),next(n);
        const auto eval_last=[&](std::size_t last) {
            const auto suffix=tail[index(last)+1];
            for(std::size_t i=0;i<=last-steps;++i)previous[i]=lut[index(i)]+suffix;
            for(std::size_t step=1;step<steps;++step) {
                const auto stop=last-(steps-step)+1;
                std::fill(next.begin()+step,next.begin()+stop,0.f);
                for(auto left=step-1;left+1<stop;++left) {
                    const auto start=index(left)+1;
                    const auto* intervals=lut.data()+row(start);
                    const auto prefix=previous[left];
                    for(auto end_i=left+1;end_i<stop;++end_i)
                        next[end_i]=std::max(next[end_i],prefix+intervals[index(end_i)-start]);
                }
                previous.swap(next);
            }
            float best_last=0.f;
            for(auto left=steps-1;left<last;++left)
                best_last=std::max(best_last,previous[left]+segment(left,last));
            final[last]=best_last;
        };
        for(auto p=begin;p<end;++p) {
            const auto lo=steps+p;
            const auto hi=n-2-p;
            eval_last(lo);
            if(hi>lo)eval_last(hi);
        }
    });
    float best=0;
    for(auto last=steps;last+1<n;++last)best=std::max(best,final[last]);
    if(!(best>0))return {};

    // Rounded addition is monotone, but a smaller prefix can tie after a
    // later addition. Recover the earliest path using the minimum prefix
    // that can still reach the winning score at each state.
    std::vector<float> required(steps*n);
    std::vector<std::size_t> result;
    for(auto last=steps;last+1<n;++last) {
        if(final[last]!=best)continue;
        for(auto left=steps-1;left<last;++left)
            required[(steps-1)*n+left]=required_prefix(segment(left,last),best);
        for(auto step=steps-1;step>0;--step) {
            for(auto left=step-1;left<last-(steps-step);++left) {
                float minimum=best;
                for(auto end=left+1;end<=last-(steps-step);++end)
                    minimum=std::min(minimum,required_prefix(segment(left,end),required[step*n+end]));
                required[(step-1)*n+left]=minimum;
            }
        }
        std::vector<std::size_t> indices;
        const auto suffix=tail[index(last)+1];
        std::size_t i=0;
        while(lut[index(i)]+suffix<required[i])++i;
        float prefix=lut[index(i)]+suffix;
        indices.push_back(i);
        for(std::size_t step=1;step<steps;++step) {
            auto end=i+1;
            while(prefix+segment(i,end)<required[step*n+end])++end;
            prefix+=segment(i,end);
            indices.push_back(end);
            i=end;
        }
        indices.push_back(last);
        if(result.empty() || indices<result)result.swap(indices);
        if(result.back()==steps)break; // [0, ..., steps] is globally earliest.
    }
    for(auto& i:result)i=index(i);
    return result;
}
}

// Float32 cumulative moments, objective ordering and first-maximum tie policy
// follow scikit-image 0.26.0's BSD-licensed _multiotsu.pyx. In particular, its
// first moment starts at prob[0], and the [0,0] score is deliberately zero.
std::vector<std::size_t> threshold_multiotsu(const float* prob,std::size_t n,std::size_t classes) {
    if(!prob || n<classes || classes<2 || classes>16 || n>4096)
        throw std::invalid_argument("multi-Otsu requires 2..16 classes and at most 4096 bins");
    // Two classes need only prefix and suffix scores, rather than the whole
    // triangular table. Keep the same prefix rounding and zero [0,0] score.
    std::vector<float> mass(n),moment(n),first(n,0);
    mass[0]=moment[0]=prob[0];
    for(std::size_t i=1;i<n;++i) {
        mass[i]=mass[i-1]+prob[i];
        moment[i]=moment[i-1]+float(i)*prob[i];
        if(mass[i]>0)first[i]=(moment[i]*moment[i])/mass[i];
    }
    if(classes==2) {
        std::vector<float> scores(n-1);std::size_t done=0;
#ifdef SLIMCV_AVX2
        if(has_avx2())done=simd::multiotsu_two_scores(mass.data(),moment.data(),first.data(),
            scores.data(),n-1,mass.back(),moment.back());
#endif
        for(std::size_t j=done;j+1<n;++j) {
            const float w=mass.back()-mass[j],s=moment.back()-moment[j];
            scores[j]=first[j]+(w>0 ? (s*s)/w : 0);
        }
        float best=0;std::size_t index=0;
        for(std::size_t j=0;j+1<n;++j)if(scores[j]>best) {best=scores[j];index=j;}
        if(!(best>0))return {};
        return {index};
    }
    std::vector<float> lut(n*(n+1)/2,0),tail(n);
    std::copy(first.begin(),first.end(),lut.begin());
    const auto row=[n](std::size_t i){return i*(2*n-i+1)/2;};
    const int workers=detail::active_workers(n*n);
    detail::partition(n-1,workers,[&](std::size_t begin,std::size_t end,std::size_t) {
        for(std::size_t i=begin+1;i<=end;++i) {
            auto* out=lut.data()+row(i);
            for(std::size_t j=i;j<n;++j) {
                const float w=mass[j]-mass[i-1],s=moment[j]-moment[i-1];
                out[j-i]=w>0 ? (s*s)/w : 0;
            }
        }
    });
    for(std::size_t i=0;i<n;++i)tail[i]=lut[row(i)+n-1-i];
    const bool inexact_already_set=std::fetestexcept(FE_INEXACT)!=0;
    if(classes>=4 && n>=24 && std::numeric_limits<float>::is_iec559 &&
       std::all_of(lut.begin(),lut.end(),[&](float score) {
           if(!std::isfinite(score) || score>std::numeric_limits<float>::max()/32.f)return false;
           // The search skips some sums. With a clear inexact flag, use it
           // only if all combinations of these scores add exactly.
           float integer;
           return inexact_already_set || (score<=0x1p20f && std::modf(score,&integer)==0.f);
       })) {
        // Reconstruction probes synthetic sums. Keep their floating-point
        // status out of the caller's environment.
        std::fenv_t environment;
        if(std::feholdexcept(&environment)==0) {
            try {
                // A zero bin with unchanged moments gives identical scores
                // on either side of its cutoff. A solution uses at most
                // classes-1 ordered cutoffs from any run, and the earliest
                // score-equivalent solution uses the first such cutoffs.
                // Keep cutoff zero separate for the special [0,0] score.
                std::vector<std::size_t> cutoffs;
                std::size_t run=0;
                for(std::size_t i=1;i+1<n;++i) {
                    if(i==1 || prob[i]!=0 || mass[i]!=mass[i-1] || moment[i]!=moment[i-1])
                        run=0;
                    if(++run>=classes) {
                        if(cutoffs.empty())
                            for(std::size_t j=0;j<i;++j)cutoffs.push_back(j);
                    } else if(!cutoffs.empty()) {
                        cutoffs.push_back(i);
                    }
                }
                auto indices=cutoffs.empty()?
                    interval_multiotsu(lut,tail,classes,n,row,[](std::size_t i){return i;},workers):
                    interval_multiotsu(lut,tail,classes,cutoffs.size()+1,row,
                        [&](std::size_t i){return cutoffs[i];},workers);
                std::fesetenv(&environment);
                return indices;
            } catch(...) {
                std::fesetenv(&environment);
                throw;
            }
        }
    }
    struct Result {float score=0;std::vector<std::size_t> indices;};
    std::vector<Result> results(std::size_t(workers),Result{0,std::vector<std::size_t>(classes-1,0)});
    detail::partition(n-classes+1,workers,[&](std::size_t begin,std::size_t end,std::size_t id) {
        auto& best=results[id];std::vector<std::size_t> current(classes-1);
        std::vector<float> scores(n),fixed(classes-2);
        const auto consider=[&](std::size_t j,float score) {
            if(score>best.score) {best.score=score;current.back()=j;best.indices=current;}
        };
        const auto visit=[&](auto&& self,std::size_t depth,std::size_t start)->void {
            if(depth==classes-2) {
                const float first=lut[current[0]];
                const auto prev=current[depth-1];
                for(std::size_t k=0;k+1<depth;++k)
                    fixed[k]=lut[row(current[k]+1)+current[k+1]-current[k]-1];
                const auto* middle=lut.data()+row(prev+1);
                const auto count=n-1-start;
                std::size_t done=0;
#ifdef SLIMCV_AVX2
                if(has_avx2())done=simd::multiotsu_scores(first,tail.data()+start+1,middle,
                    fixed.data(),depth-1,scores.data(),count);
#endif
                for(std::size_t k=done;k<count;++k) {
                    float score=first+tail[start+k+1];
                    for(std::size_t a=0;a+1<depth;++a)score+=fixed[a];
                    scores[k]=score+middle[k];
                }
                for(std::size_t k=0;k<count;++k)consider(start+k,scores[k]);
                return;
            }
            const auto stop=n-classes+depth+1;
            for(std::size_t j=start;j<stop;++j) {current[depth]=j;self(self,depth+1,j+1);}
        };
        for(std::size_t i=begin;i<end;++i) {current[0]=i;visit(visit,1,i+1);}
    });
    // Partitions and local traversal are lexicographic: strict comparison
    // preserves upstream's first representative even when workers vary.
    Result best=results[0];
    for(std::size_t i=1;i<results.size();++i)if(results[i].score>best.score)best=results[i];
    if(!(best.score>0))return {};
    return best.indices;
}
}
