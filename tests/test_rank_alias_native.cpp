#include "slimcv/rank.hpp"
#include "slimcv/image.hpp"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
std::uint64_t hash(const std::vector<std::uint8_t>& bytes) {
    std::uint64_t result=14695981039346656037ull;
    for(auto byte:bytes){result^=byte;result*=1099511628211ull;}
    return result;
}
// Sealed0.26 safe population-drift anchors, independently replayed in the
// accompanying Python contract before the original was invoked.
const std::uint64_t expected[4][2]={
    {1039442944648922692ull, 15203337413541299381ull},
    {14705214769023751416ull, 14473765702329981551ull},
    {13092704029666740513ull, 17034498599818728572ull},
    {3170940303037936604ull, 7285866218590421460ull}
};
std::vector<std::uint8_t> drift(int operation,bool volume,int workers) {
    const std::size_t planes=volume ? 2:1,count=planes*49,item=operation==8 ? 8:1;
    std::vector<std::uint8_t> owner(item*(count+1)+32,0x5a),image(count),footprint((volume ? 3:1)*9,1);
    for(std::size_t i=0;i<count;++i){owner[i]=0;image[i]=std::uint8_t((i*7+3)%23);}
    owner[0]=owner[1]=owner[7]=1;
    slimcv::RankView view;view.image=image.data();view.mask=owner.data();view.output=owner.data()+item;view.footprint=footprint.data();
    view.shape={planes,7,7};view.footprint_shape={volume ? 3u:1u,3,3};view.center={volume ? 1:0,1,1};
    view.output_strides={std::ptrdiff_t(49*item),std::ptrdiff_t(7*item),std::ptrdiff_t(item)};
    view.output_type=operation==8 ? slimcv::PixelType::float64:slimcv::PixelType::uint8;
    const auto aliases=slimcv::rank_aliases(view);assert(!aliases.image_output && aliases.mask_output);
    slimcv::set_num_threads(workers);
    slimcv::rank_filter_into(view,slimcv::RankOperation(operation),aliases);
    assert(hash(owner)==expected[operation-5][volume ? 1:0]);
    return owner;
}
void admission() {
    std::vector<std::uint8_t> owner(128,0x5a);std::uint8_t footprint=1;
    slimcv::RankView view;view.image=owner.data()+4;view.output=owner.data();view.footprint=&footprint;
    view.shape={1,1,2};view.footprint_shape={1,1,1};view.output_strides={16,16,8};
    owner[4]=3;owner[5]=7;
    auto alias=slimcv::rank_aliases(view);assert(!alias.image_output && !alias.mask_output);
    slimcv::rank_filter_into(view,slimcv::RankOperation::median,alias);
    assert(owner[0]==3 && owner[8]==7);
    bool rejected=false;try{slimcv::rank_filter_into(view,slimcv::RankOperation::median,{true,false});}catch(const std::invalid_argument&){rejected=true;}assert(rejected);
    view.output=owner.data()+4;alias=slimcv::rank_aliases(view);assert(alias.image_output);
    const auto before=owner;
    rejected=false;try{slimcv::rank_filter_into(view,slimcv::RankOperation::entropy,alias);}catch(const std::invalid_argument&){rejected=true;}assert(rejected && owner==before);
    view.serial_alias=true;
    rejected=false;try{slimcv::rank_filter_into(view,slimcv::RankOperation::median);}catch(const std::invalid_argument&){rejected=true;}assert(rejected && owner==before);
}
void word_feedback_prewrite() {
    for(bool odd_base:{false,true})for(bool odd_stride:{false,true}) {
        if(!odd_base && !odd_stride)continue;
        std::vector<std::uint8_t> owner(64,0);std::uint8_t footprint=1;
        for(std::size_t i=0;i<4;++i){std::uint16_t value=std::uint16_t(i+1);std::memcpy(owner.data()+2*i,&value,2);}
        slimcv::RankView v;v.image=owner.data();v.output=owner.data()+(odd_base ? 1:0);v.footprint=&footprint;v.uint16=true;v.bins=5;
        v.shape={1,1,4};v.footprint_shape={1,1,1};v.output_type=slimcv::PixelType::uint16;v.output_strides={16,16,odd_stride ? 3:2};
        const auto before=owner;const auto alias=slimcv::rank_aliases(v);assert(alias.image_output);
        for(int op=5;op<=7;++op){bool rejected=false;try{slimcv::rank_filter_into(v,slimcv::RankOperation(op),alias);}catch(const std::invalid_argument&){rejected=true;}assert(rejected && owner==before);}
        // The all-zero footprint remains an invariant and needs no bin bound.
        footprint=0;slimcv::rank_filter_into(v,slimcv::RankOperation::median,alias);
    }
}
void self_overlapping_stores() {
    constexpr std::size_t rows=513,cols=519;
    std::vector<std::uint8_t> image(rows*cols),one(rows+cols-1,99),four(one),expected(one);
    for(std::size_t i=0;i<image.size();++i)image[i]=std::uint8_t((i*17)%251);
    for(std::size_t r=0;r<rows;++r)for(std::size_t n=0;n<cols;++n){const auto c=r%2 ? cols-1-n:n;expected[r+c]=image[r*cols+c];}
    std::uint8_t footprint=1;slimcv::RankView v;v.image=image.data();v.footprint=&footprint;v.shape={1,rows,cols};v.footprint_shape={1,1,1};v.output_strides={1,1,1};
    v.output=one.data();slimcv::set_num_threads(1);slimcv::rank_filter_into(v,slimcv::RankOperation::median,slimcv::rank_aliases(v));
#ifdef _OPENMP
    slimcv::set_num_threads(4);
#endif
    v.output=four.data();slimcv::rank_filter_into(v,slimcv::RankOperation::median,slimcv::rank_aliases(v));
    assert(one==expected && four==expected);
    // The legacy two-argument ABI must also avoid parallel write races.
    std::fill(four.begin(),four.end(),99);slimcv::rank_filter_into(v,slimcv::RankOperation::median);assert(four==expected);
}
}
int main() {
    assert(slimcv::rank_histogram_capabilities()==8191);
    assert(slimcv::rank_alias_capabilities()==0x1e0);
    for(int op=5;op<=8;++op)for(bool volume:{false,true}) {
        const auto one=drift(op,volume,1);
#ifdef _OPENMP
        const auto four=drift(op,volume,4);assert(one==four);
#endif
    }
    admission();word_feedback_prewrite();self_overlapping_stores();
    std::cout<<"rank alias native: signed feedback, no-store, exact descriptor and bounds admission passed\n";
}
