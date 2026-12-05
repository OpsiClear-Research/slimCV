#include "cmake_consumer/join_segmentations_consumer.hpp"
#include <iostream>
int main(){
    if(slimcv::get_num_threads()!=1)throw std::runtime_error("join SDK default worker budget must be1");
    const auto one=slimcv_test::join_segmentations_consumer(1);
    const auto four=slimcv_test::join_segmentations_consumer(4);
    std::cout<<"join native checks "<<one<<" "<<four<<"\n";
}
