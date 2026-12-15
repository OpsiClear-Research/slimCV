#pragma once
#include "slimcv/gabor.hpp"
#include <complex>

namespace slimcv::detail {
void gabor_exponents_into(std::complex<double>* output, std::size_t height,
                          std::size_t width, const GaborParameters& parameters);
}

namespace slimcv::simd {
std::size_t gabor_kernel_accurate_row(void*,bool,std::size_t,std::size_t,double,const GaborParameters&);
}
