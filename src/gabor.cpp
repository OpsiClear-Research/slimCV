#include "slimcv/gabor.hpp"
#include "execution.hpp"
#include "simd.hpp"
#include "gabor_math_detail.hpp"
#include <cmath>
#include <limits>
#include <stdexcept>

namespace slimcv {
namespace {
void validate_kernel(const void* output,std::size_t height,std::size_t width,const GaborParameters& p) {
    const auto limit=std::size_t(std::numeric_limits<std::ptrdiff_t>::max())/(2*sizeof(double));
    if(!output || !height || !width || height%2!=1 || width%2!=1 || width>limit || height>limit/width)
        throw std::invalid_argument("nonempty odd Gabor dimensions and a valid output buffer required");
    if(!std::isfinite(p.cosine) || !std::isfinite(p.sine) ||
       !std::isfinite(p.sigma_x_squared) || !std::isfinite(p.sigma_y_squared) ||
       p.sigma_x_squared<=0 || p.sigma_y_squared<=0 ||
       !std::isfinite(p.angular_frequency) || !std::isfinite(p.offset) || !std::isfinite(p.normalization))
        throw std::invalid_argument("finite Gabor parameters and positive squared sigmas required");
}

std::complex<double> kernel_exponent(double x,double y,const GaborParameters& p) {
    const auto rx=x*p.cosine+y*p.sine;
    const auto ry=-x*p.sine+y*p.cosine;
    return {-0.5*(rx*rx/p.sigma_x_squared+ry*ry/p.sigma_y_squared),
            p.angular_frequency*rx+p.offset};
}

void kernel_into(void* output,bool single,std::size_t height,std::size_t width,
                 const GaborParameters& p,[[maybe_unused]] bool accurate) {
    validate_kernel(output,height,width,p);
    const auto compute_row=[&](std::size_t row) {
        const auto y=double(row)-double(height/2);std::size_t x=0;
#ifdef SLIMCV_AVX2
        if(has_avx2())x=accurate ? simd::gabor_kernel_accurate_row(output,single,row*width,width,y,p)
                               : simd::gabor_kernel_row(output,single,row*width,width,y,p);
#endif
        for(;x<width;++x){
            const auto z=kernel_exponent(double(x)-double(width/2),y,p);
            const auto magnitude=std::exp(z.real());
            const auto phase=z.imag();
            const auto i=2*(row*width+x);
            if(single){auto* out=static_cast<float*>(output);
                out[i]=float(magnitude*std::cos(phase))*float(p.normalization);
                out[i+1]=float(magnitude*std::sin(phase))*float(p.normalization);
            }else{auto* out=static_cast<double*>(output);
                out[i]=magnitude*std::cos(phase)*p.normalization;
                out[i+1]=magnitude*std::sin(phase)*p.normalization;
            }
        }
    };
    const auto workers=detail::active_workers(height*width);
    if(p.offset==0.0) {
        const auto half_rows=height/2;
        const auto mirror_row=[&](std::size_t row) {
            const auto mrow=height-1-row;
            if(single) {
                auto* out=static_cast<float*>(output);
                for(std::size_t x=0;x<width;++x) {
                    const auto src=2*(row*width+x),dst=2*(mrow*width+(width-1-x));
                    out[dst]=out[src];
                    out[dst+1]=out[src+1]==0.f ? out[src+1] : -out[src+1];
                }
            } else {
                auto* out=static_cast<double*>(output);
                for(std::size_t x=0;x<width;++x) {
                    const auto src=2*(row*width+x),dst=2*(mrow*width+(width-1-x));
                    out[dst]=out[src];
                    out[dst+1]=out[src+1]==0.0 ? out[src+1] : -out[src+1];
                }
            }
        };
        detail::partition(half_rows,workers,[&](auto begin,auto end,auto){
            for(auto row=begin;row<end;++row) {
                compute_row(row);
                mirror_row(row);
            }
        });
        compute_row(half_rows);
        return;
    }
    detail::partition(height,workers,[&](auto begin,auto end,auto){
        for(auto row=begin;row<end;++row)compute_row(row);
    });
}
}

void detail::gabor_exponents_into(std::complex<double>* output,std::size_t height,
                                  std::size_t width,const GaborParameters& p) {
    validate_kernel(output,height,width,p);
    detail::partition(height,detail::active_workers(height*width),[&](auto begin,auto end,auto){
        for(auto row=begin;row<end;++row) {
            const auto y=double(row)-double(height/2);
            auto* dst=output+row*width;
            for(std::size_t x=0;x<width;++x)
                dst[x]=kernel_exponent(double(x)-double(width/2),y,p);
        }
    });
}

void gabor_kernel_into(void* output,bool single,std::size_t height,std::size_t width,const GaborParameters& p) {
    kernel_into(output,single,height,width,p,false);
}
void gabor_kernel_accurate_into(void* output,bool single,std::size_t height,std::size_t width,const GaborParameters& p) {
    kernel_into(output,single,height,width,p,true);
}
}
