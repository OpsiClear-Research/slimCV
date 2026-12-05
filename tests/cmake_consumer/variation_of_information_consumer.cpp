#include <slimcv/variation_of_information.hpp>
#include <slimcv/image.hpp>
#include "fixtures/variation_of_information_saved_v1_slimcv.hpp"
#include <cstdint>
#include <cstring>
#include <iostream>

int main() {
    if(slimcv::get_num_threads()!=1)return 2;
    unsigned checked=0;
    for(int budget:{1,4}) {
        slimcv::set_num_threads(budget);
        // End-to-end image counts+entropy, all-ignored status, and supplied CSR.
        for(auto index:{3u,4u,6u}) {
            const auto& test=vi_saved[index];slimcv::VariationInformation result;
            bool accepted;
            if(test.supplied) {
                const std::int64_t columns[]={1,0,1,2},rows[]={0,2,4};
                accepted=slimcv::variation_of_information({test.data.data(),columns,rows,2,3,4},result);
            }else {
                slimcv::detail::LabelPairInput input;
                input.truth=test.truth.data();input.test=test.test.data();input.count=test.truth.size();
                input.ignored_truth_labels=test.ignored.data();input.ignored_count=test.ignored.size();
                accepted=slimcv::variation_of_information(input,result);
            }
            if(!accepted||result.captured_workers!=budget)return 3;
            for(unsigned i=0;i<2;++i){std::uint64_t word;std::memcpy(&word,&result.values[i],8);if(word!=test.words[i])return 4;}
            if(result.normalization_fp_status!=(index==4?1u:0u))return 5;
            ++checked;
        }
    }
    slimcv::set_num_threads(1);
    std::cout<<"SDK VI complete controls="<<checked<<" workers=1,4 restored="<<slimcv::get_num_threads()
        <<" available="<<slimcv::has_avx2()<<" originals=0 timing=0\n";
}
