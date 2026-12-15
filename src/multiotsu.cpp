#include "slimcv/threshold.hpp"
#include "slimcv/runtime.hpp"
#include "execution.hpp"
#include "simd.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace slimcv {
namespace {
bool small_exact_budget(std::size_t n,std::size_t classes,std::size_t limit) {
    if(n>256)return false;
    const std::size_t total=n-1,pick=std::min(classes-1,total-(classes-1));
    std::size_t comb=1;
    for(std::size_t i=1;i<=pick;++i) {
        if(comb>limit/((total-pick+i)/i+1)) {
            // Check exact multiplication via quotient/remainder to avoid overflow.
            const std::size_t num=total-pick+i;
            if(comb>std::numeric_limits<std::size_t>::max()/num)return false;
        }
        comb=(comb*(total-pick+i))/i;
        if(comb>limit)return false;
    }
    return true;
}

template<class Eval>
void smawk_step(std::span<const std::size_t> rows,std::span<const std::size_t> cols,
                Eval& eval,std::vector<std::size_t>& argmax) {
    const std::size_t m=rows.size();
    if(m==0)return;
    if(cols.size()==1) {
        const std::size_t c0=cols[0];
        for(std::size_t r:rows)argmax[r]=c0;
        return;
    }
    std::vector<std::size_t> reduced;
    reduced.reserve(std::min(m,cols.size()));
    for(std::size_t c:cols) {
        while(!reduced.empty()) {
            const std::size_t r=rows[reduced.size()-1];
            const std::size_t c1=reduced.back();
            if(eval(r,c1)<eval(r,c))reduced.pop_back();
            else break;
        }
        if(reduced.size()<m)reduced.push_back(c);
    }
    std::vector<std::size_t> odd_rows;
    odd_rows.reserve(m/2);
    for(std::size_t i=1;i<m;i+=2)odd_rows.push_back(rows[i]);
    smawk_step(odd_rows,reduced,eval,argmax);
    std::size_t pos=0;
    for(std::size_t i=0;i<m;i+=2) {
        const std::size_t r=rows[i];
        const std::size_t lo_col=(i==0) ? reduced[0] : argmax[rows[i-1]];
        while(pos+1<reduced.size() && reduced[pos]<lo_col)++pos;
        std::size_t hi_pos=reduced.size()-1;
        if(i+1<m) {
            const std::size_t hi_col=argmax[rows[i+1]];
            hi_pos=pos;
            while(hi_pos+1<reduced.size() && reduced[hi_pos]<hi_col)++hi_pos;
        }
        double best_val=eval(r,reduced[pos]);
        std::size_t best_col=reduced[pos];
        for(std::size_t p=pos+1;p<=hi_pos;++p) {
            const double v=eval(r,reduced[p]);
            if(v>best_val){best_val=v;best_col=reduced[p];}
        }
        argmax[r]=best_col;
    }
}

std::vector<std::size_t> smawk_multiotsu(const float* prob,std::size_t n,std::size_t classes,
                                         const std::vector<float>& mass,
                                         const std::vector<float>& moment,
                                         const std::vector<float>& first) {
    if(!(mass.back()>0.f))return {};
    std::vector<double> mass_d(n),moment_d(n),first_d(n,0.0);
    mass_d[0]=moment_d[0]=double(prob[0]);
    for(std::size_t i=1;i<n;++i) {
        const double p=double(prob[i]);
        mass_d[i]=mass_d[i-1]+p;
        moment_d[i]=moment_d[i-1]+double(i)*p;
        if(mass_d[i]>0.0)first_d[i]=(moment_d[i]*moment_d[i])/mass_d[i];
    }
    const auto segment_d=[&](std::size_t i,std::size_t j)->double {
        const double w=mass_d[j]-mass_d[i];
        if(!(w>0.0))return 0.0;
        const double s=moment_d[j]-moment_d[i];
        return (s*s)/w;
    };
    const std::size_t K=classes-1;
    const std::size_t span=n-K+1;
    std::vector<double> dp_prev(n,0.0),dp_cur(n,0.0);
    for(std::size_t j=0;j<span;++j)dp_prev[j]=first_d[j];
    std::vector<std::size_t> parent((K-1)*span,0);
    std::vector<std::size_t> rows(span),cols(span),argmax(n,0);
    for(std::size_t k=1;k<K;++k) {
        for(std::size_t idx=0;idx<span;++idx) {
            rows[idx]=k+idx;
            cols[idx]=(k-1)+idx;
        }
        const auto eval=[&](std::size_t r,std::size_t c)->double {
            if(c>=r)return -std::numeric_limits<double>::infinity();
            return dp_prev[c]+segment_d(c,r);
        };
        smawk_step(rows,cols,eval,argmax);
        for(std::size_t idx=0;idx<span;++idx) {
            const std::size_t r=rows[idx];
            const std::size_t c=argmax[r];
            parent[(k-1)*span+idx]=c;
            dp_cur[r]=eval(r,c);
        }
        dp_prev.swap(dp_cur);
    }
    double best_val=-std::numeric_limits<double>::infinity();
    std::size_t best_last=K-1;
    for(std::size_t j=K-1;j<n-1;++j) {
        const double total=dp_prev[j]+segment_d(j,n-1);
        if(total>best_val){best_val=total;best_last=j;}
    }
    if(!(best_val>0.0))return {};
    std::vector<std::size_t> result(K);
    result[K-1]=best_last;
    for(std::size_t k=K-1;k-->0;) {
        result[k]=parent[k*span+(result[k+1]-(k+1))];
    }
    float score_f32=first[result[0]];
    for(std::size_t k=0;k+1<K;++k) {
        const float w=mass[result[k+1]]-mass[result[k]];
        const float s=moment[result[k+1]]-moment[result[k]];
        if(w>0.f)score_f32+=(s*s)/w;
    }
    const float w_tail=mass[n-1]-mass[result[K-1]];
    const float s_tail=moment[n-1]-moment[result[K-1]];
    if(w_tail>0.f)score_f32+=(s_tail*s_tail)/w_tail;
    if(!(score_f32>0.f))return {};
    return result;
}
}

// Float32 cumulative moments, objective ordering and first-maximum tie policy
// follow scikit-image 0.26.0's BSD-licensed _multiotsu.pyx. In particular, its
// first moment starts at prob[0], and the [0,0] score is deliberately zero.
std::vector<std::size_t> threshold_multiotsu(const float* prob,std::size_t n,std::size_t classes) {
    if(!prob || n<classes || classes<2)
        throw std::invalid_argument("multi-Otsu requires at least 2 classes and at least as many bins as classes");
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
    if(!small_exact_budget(n,classes,100000)) {
        return smawk_multiotsu(prob,n,classes,mass,moment,first);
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
                const float first_s=lut[current[0]];
                const auto prev=current[depth-1];
                for(std::size_t k=0;k+1<depth;++k)
                    fixed[k]=lut[row(current[k]+1)+current[k+1]-current[k]-1];
                const auto* middle=lut.data()+row(prev+1);
                const auto count=n-1-start;
                std::size_t done=0;
#ifdef SLIMCV_AVX2
                if(has_avx2())done=simd::multiotsu_scores(first_s,tail.data()+start+1,middle,
                    fixed.data(),depth-1,scores.data(),count);
#endif
                for(std::size_t k=done;k<count;++k) {
                    float score=first_s+tail[start+k+1];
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
