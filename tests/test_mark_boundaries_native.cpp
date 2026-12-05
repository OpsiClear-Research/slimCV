#include "cmake_consumer/mark_boundaries_consumer.hpp"
#include <slimcv/image.hpp>
#include <iostream>
#include <cfenv>
#include <stdexcept>
#ifdef MARK_WRAP_GETTER
std::size_t snapshots=0;
extern "C" int __real__ZN9slimcv15get_num_threadsEv();
extern "C" int __wrap__ZN9slimcv15get_num_threadsEv(){++snapshots;return __real__ZN9slimcv15get_num_threadsEv();}
#endif
int main(){try{
    slimcv::set_num_threads(1);if(slimcv::get_num_threads()!=1)throw std::runtime_error("mark defaultglobal1");
    std::size_t checked=0;for(int workers:{1,4}){slimcv::set_num_threads(workers);checked+=slimcv_test::mark_boundaries_consumer(workers);if(slimcv::get_num_threads()!=workers)throw std::runtime_error("mark global state changed");}
    auto c=slimcv_test::mark_saved_cases().front();slimcv_test::MarkStorage image(c.image,c.image_bytes),labels(c.labels,c.label_bytes);slimcv::set_num_threads(1);
#ifdef MARK_WRAP_GETTER
    snapshots=0;
#endif
    auto out=slimcv::mark_boundaries(image.view,labels.view,c.parameters);slimcv_test::mark_compare(out,c);
#ifdef MARK_WRAP_GETTER
    if(snapshots!=1)throw std::runtime_error("mark composition must snapshot exactlyonce");
    snapshots=0;out=slimcv::mark_boundaries(image.view,labels.view,c.parameters,4);if(snapshots)throw std::runtime_error("mark positive worker budget resnapshotted");
#endif
    if(slimcv::get_num_threads()!=1)throw std::runtime_error("mark restoredefault1");
    std::cout<<"PASS complete mark operation saved="<<checked<<" profiles=2 workers=1,4 default1 owning_lifetime=true\n";
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;} }
