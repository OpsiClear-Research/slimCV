#include "slimcv/runtime.hpp"
#include <cstddef>
#include <cstdlib>

namespace slimcv::detail {
[[maybe_unused]] static bool fft_baseline_simd_enabled() {
    static const bool enabled = [] {
#ifdef _MSC_VER
        char* value = nullptr;
        std::size_t length = 0;
        const bool disabled = _dupenv_s(&value, &length, "SLIMCV_DISABLE_SIMD") == 0 && value != nullptr;
        std::free(value);
        return !disabled;
#else
        return std::getenv("SLIMCV_DISABLE_SIMD") == nullptr;
#endif
    }();
    return enabled;
}
}

#define POCKETFFT_NAMESPACE pocketfft_scalar
#define POCKETFFT_SIMD_ENABLED() ::slimcv::detail::fft_baseline_simd_enabled()
#define FFT_LEAF fft_scalar
#include "fft_impl.hpp"

namespace slimcv::detail {
FftLayout fft_layout(const std::vector<std::size_t>& shape, const std::vector<std::size_t>& axes,
                     std::size_t item, int workers, FftLayoutKind kind) {
    if (shape.empty() || axes.empty()) throw std::invalid_argument("FFT shape/axes must be nonempty");
    if (workers < 1 || workers > 1024) throw std::invalid_argument("FFT worker snapshot outside [1,1024]");
#ifndef _OPENMP
    if (workers != 1) throw std::invalid_argument("this build has no OpenMP support");
#endif
    std::vector<bool> used(shape.size());
    FftLayout layout;
    const auto limit = std::size_t(std::numeric_limits<std::ptrdiff_t>::max()) / (2 * item);
    std::size_t count = 1;
    for (auto size : shape) {
        if (!size || count > limit / size) throw std::invalid_argument("FFT shape extent overflow or zero");
        count *= size;
    }
    for (auto axis : axes) {
        if (axis >= shape.size() || used[axis]) throw std::invalid_argument("FFT axes invalid or repeated");
        used[axis] = true;
        layout.transform_size *= shape[axis];
    }

    if (kind != FftLayoutKind::complex_only) {
        layout.real.resize(shape.size());
        auto stride = item;
        for (auto i = shape.size(); i-- > 0;) {
            layout.real[i] = std::ptrdiff_t(stride);
            stride *= shape[i];
        }
    }

    layout.complex.resize(shape.size());
    auto stride = 2 * item;
    const auto packed_axis = kind == FftLayoutKind::packed_real ? axes.back() : shape.size();
    for (auto i = shape.size(); i-- > 0;) {
        layout.complex[i] = std::ptrdiff_t(stride);
        stride *= i == packed_axis ? shape[i] / 2 + 1 : shape[i];
    }
    return layout;
}

#ifdef SLIMCV_AVX2
namespace fft_avx2 {
void r2c_full(const std::vector<std::size_t>&,const std::vector<std::size_t>&,const float*,std::complex<float>*,bool,int);
void r2c_full(const std::vector<std::size_t>&,const std::vector<std::size_t>&,const double*,std::complex<double>*,bool,int);
void r2c(const std::vector<std::size_t>&,const std::vector<std::size_t>&,const float*,std::complex<float>*,int);
void c2r(const std::vector<std::size_t>&,const std::vector<std::size_t>&,const std::complex<float>*,float*,int);
void c2c(const std::vector<std::size_t>&,const std::vector<std::size_t>&,const std::complex<float>*,std::complex<float>*,bool,int);
void r2c(const std::vector<std::size_t>&,const std::vector<std::size_t>&,const double*,std::complex<double>*,int);
void c2r(const std::vector<std::size_t>&,const std::vector<std::size_t>&,const std::complex<double>*,double*,int);
void c2c(const std::vector<std::size_t>&,const std::vector<std::size_t>&,const std::complex<double>*,std::complex<double>*,bool,int);
}
#endif
void fft_r2c(const std::vector<std::size_t>& shape,const std::vector<std::size_t>& axes,const float* input,std::complex<float>* output,int workers) {
#ifdef SLIMCV_AVX2
    if (has_avx2()) { fft_avx2::r2c(shape,axes,input,output,workers); return; }
#endif
    fft_scalar::r2c(shape,axes,input,output,workers);
}
void fft_c2r(const std::vector<std::size_t>& shape,const std::vector<std::size_t>& axes,const std::complex<float>* input,float* output,int workers) {
#ifdef SLIMCV_AVX2
    if (has_avx2()) { fft_avx2::c2r(shape,axes,input,output,workers); return; }
#endif
    fft_scalar::c2r(shape,axes,input,output,workers);
}
void fft_c2c(const std::vector<std::size_t>& shape,const std::vector<std::size_t>& axes,const std::complex<float>* input,std::complex<float>* output,bool forward,int workers) {
#ifdef SLIMCV_AVX2
    if (has_avx2()) { fft_avx2::c2c(shape,axes,input,output,forward,workers); return; }
#endif
    fft_scalar::c2c(shape,axes,input,output,forward,workers);
}
void fft_r2c(const std::vector<std::size_t>& shape,const std::vector<std::size_t>& axes,const double* input,std::complex<double>* output,int workers) {
#ifdef SLIMCV_AVX2
    if (has_avx2()) { fft_avx2::r2c(shape,axes,input,output,workers); return; }
#endif
    fft_scalar::r2c(shape,axes,input,output,workers);
}
void fft_c2r(const std::vector<std::size_t>& shape,const std::vector<std::size_t>& axes,const std::complex<double>* input,double* output,int workers) {
#ifdef SLIMCV_AVX2
    if (has_avx2()) { fft_avx2::c2r(shape,axes,input,output,workers); return; }
#endif
    fft_scalar::c2r(shape,axes,input,output,workers);
}
void fft_c2c(const std::vector<std::size_t>& shape,const std::vector<std::size_t>& axes,const std::complex<double>* input,std::complex<double>* output,bool forward,int workers) {
#ifdef SLIMCV_AVX2
    if (has_avx2()) { fft_avx2::c2c(shape,axes,input,output,forward,workers); return; }
#endif
    fft_scalar::c2c(shape,axes,input,output,forward,workers);
}
void fft_r2c_full(const std::vector<std::size_t>& shape,const std::vector<std::size_t>& axes,const float* input,std::complex<float>* output,bool forward,int workers) {
#ifdef SLIMCV_AVX2
    if (has_avx2()) { fft_avx2::r2c_full(shape,axes,input,output,forward,workers); return; }
#endif
    fft_scalar::r2c_full(shape,axes,input,output,forward,workers);
}
void fft_r2c_full(const std::vector<std::size_t>& shape,const std::vector<std::size_t>& axes,const double* input,std::complex<double>* output,bool forward,int workers) {
#ifdef SLIMCV_AVX2
    if (has_avx2()) { fft_avx2::r2c_full(shape,axes,input,output,forward,workers); return; }
#endif
    fft_scalar::r2c_full(shape,axes,input,output,forward,workers);
}
}
