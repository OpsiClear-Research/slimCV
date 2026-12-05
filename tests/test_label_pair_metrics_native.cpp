#include "label_pair_metrics_native_controls.hpp"
#include <iostream>
int main(){std::cout<<"label-pair native controls="<<label_pair_controls::run()<<"; originals=5; workers=1"
#ifdef _OPENMP
    ",4"
#endif
    "; restored=1; available="<<slimcv::has_avx2()<<'\n';std::cout<<"density controls="<<label_pair_controls::density()<<'\n';}
