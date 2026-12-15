#include "slimcv/fft.hpp"
#include "slimcv/runtime.hpp"
#include "execution.hpp"
#include <algorithm>
#include <cmath>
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
void dct(const std::vector<std::size_t>&,const std::vector<std::size_t>&,int,bool,bool,const float*,float*,int);
void dct(const std::vector<std::size_t>&,const std::vector<std::size_t>&,int,bool,bool,const double*,double*,int);
void dst(const std::vector<std::size_t>&,const std::vector<std::size_t>&,int,bool,bool,const float*,float*,int);
void dst(const std::vector<std::size_t>&,const std::vector<std::size_t>&,int,bool,bool,const double*,double*,int);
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
void fft_dct(const std::vector<std::size_t>& shape,const std::vector<std::size_t>& axes,int type,bool ortho,bool inverse,const float* input,float* output,int workers) {
#ifdef SLIMCV_AVX2
    if (has_avx2()) { fft_avx2::dct(shape,axes,type,ortho,inverse,input,output,workers); return; }
#endif
    fft_scalar::dct(shape,axes,type,ortho,inverse,input,output,workers);
}
void fft_dct(const std::vector<std::size_t>& shape,const std::vector<std::size_t>& axes,int type,bool ortho,bool inverse,const double* input,double* output,int workers) {
#ifdef SLIMCV_AVX2
    if (has_avx2()) { fft_avx2::dct(shape,axes,type,ortho,inverse,input,output,workers); return; }
#endif
    fft_scalar::dct(shape,axes,type,ortho,inverse,input,output,workers);
}
void fft_dst(const std::vector<std::size_t>& shape,const std::vector<std::size_t>& axes,int type,bool ortho,bool inverse,const float* input,float* output,int workers) {
#ifdef SLIMCV_AVX2
    if (has_avx2()) { fft_avx2::dst(shape,axes,type,ortho,inverse,input,output,workers); return; }
#endif
    fft_scalar::dst(shape,axes,type,ortho,inverse,input,output,workers);
}
void fft_dst(const std::vector<std::size_t>& shape,const std::vector<std::size_t>& axes,int type,bool ortho,bool inverse,const double* input,double* output,int workers) {
#ifdef SLIMCV_AVX2
    if (has_avx2()) { fft_avx2::dst(shape,axes,type,ortho,inverse,input,output,workers); return; }
#endif
    fft_scalar::dst(shape,axes,type,ortho,inverse,input,output,workers);
}
std::size_t fft_next_fast_len(std::size_t target, bool real) {
    if (target == 0) return 0;
    return real ? pocketfft_scalar::detail::util::good_size_real(target)
                : pocketfft_scalar::detail::util::good_size_cmplx(target);
}
}

namespace slimcv {
namespace {

std::vector<std::size_t> resolve_axes(std::span<const std::size_t> shape, std::span<const std::size_t> axes) {
    if (axes.empty()) {
        std::vector<std::size_t> all(shape.size());
        for (std::size_t i = 0; i < shape.size(); ++i) all[i] = i;
        return all;
    }
    return std::vector<std::size_t>(axes.begin(), axes.end());
}

std::size_t total_elements(std::span<const std::size_t> shape) {
    std::size_t n = 1;
    for (auto d : shape) n *= d;
    return n;
}

std::size_t transform_elements(std::span<const std::size_t> shape, const std::vector<std::size_t>& axes) {
    std::size_t n = 1;
    for (auto ax : axes) {
        if (ax >= shape.size()) throw std::invalid_argument("FFT axis out of range");
        n *= shape[ax];
    }
    return n;
}

template <class T>
void scale_complex_buffer(std::complex<T>* ptr, std::size_t count, T factor, int workers) {
    if (factor == T(1) || count == 0) return;
    detail::partition(count, workers, [&](std::size_t b, std::size_t e, int) {
        for (std::size_t i = b; i < e; ++i) ptr[i] *= factor;
    });
}

template <class T>
void scale_real_buffer(T* ptr, std::size_t count, T factor, int workers) {
    if (factor == T(1) || count == 0) return;
    detail::partition(count, workers, [&](std::size_t b, std::size_t e, int) {
        for (std::size_t i = b; i < e; ++i) ptr[i] *= factor;
    });
}

template <class T>
void dcst_public(const T* input, T* output, std::span<const std::size_t> shape,
                 std::span<const std::size_t> axes, int type, DctNorm norm, bool cosine, bool inverse) {
    const auto s = std::vector<std::size_t>(shape.begin(), shape.end());
    const auto ax = resolve_axes(shape, axes);
    const int workers = detail::active_workers(total_elements(shape));
    const bool ortho = (norm == DctNorm::ortho);
    if (cosine) detail::fft_dct(s, ax, type, ortho, inverse, input, output, workers);
    else detail::fft_dst(s, ax, type, ortho, inverse, input, output, workers);
    if (norm == DctNorm::forward) {
        long double prod = 1.0L;
        for (auto a : ax) {
            const auto n = s[a];
            prod *= (type == 1) ? static_cast<long double>(cosine ? 2 * (n - 1) : 2 * (n + 1))
                                : static_cast<long double>(2 * n);
        }
        const T factor = inverse ? static_cast<T>(prod) : static_cast<T>(1.0L / prod);
        scale_real_buffer(output, total_elements(shape), factor, workers);
    }
}

}  // namespace

std::size_t next_fast_len(std::size_t target, bool real) {
    return detail::fft_next_fast_len(target, real);
}

void fftn_into(const std::complex<float>* input, std::complex<float>* output,
               std::span<const std::size_t> shape, std::span<const std::size_t> axes,
               bool norm_ortho, bool forward_norm) {
    const std::vector<std::size_t> s(shape.begin(), shape.end());
    const auto ax = resolve_axes(shape, axes);
    const std::size_t total = total_elements(shape);
    const int workers = detail::active_workers(total);
    detail::fft_c2c(s, ax, input, output, true, workers);
    const std::size_t tcount = transform_elements(shape, ax);
    if (norm_ortho) scale_complex_buffer(output, total, static_cast<float>(1.0 / std::sqrt(double(tcount))), workers);
    else if (forward_norm) scale_complex_buffer(output, total, static_cast<float>(1.0 / double(tcount)), workers);
}

void fftn_into(const std::complex<double>* input, std::complex<double>* output,
               std::span<const std::size_t> shape, std::span<const std::size_t> axes,
               bool norm_ortho, bool forward_norm) {
    const std::vector<std::size_t> s(shape.begin(), shape.end());
    const auto ax = resolve_axes(shape, axes);
    const std::size_t total = total_elements(shape);
    const int workers = detail::active_workers(total);
    detail::fft_c2c(s, ax, input, output, true, workers);
    const std::size_t tcount = transform_elements(shape, ax);
    if (norm_ortho) scale_complex_buffer(output, total, 1.0 / std::sqrt(double(tcount)), workers);
    else if (forward_norm) scale_complex_buffer(output, total, 1.0 / double(tcount), workers);
}

void ifftn_into(const std::complex<float>* input, std::complex<float>* output,
                std::span<const std::size_t> shape, std::span<const std::size_t> axes,
                bool norm_ortho, bool forward_norm) {
    const std::vector<std::size_t> s(shape.begin(), shape.end());
    const auto ax = resolve_axes(shape, axes);
    const std::size_t total = total_elements(shape);
    const int workers = detail::active_workers(total);
    detail::fft_c2c(s, ax, input, output, false, workers);
    const std::size_t tcount = transform_elements(shape, ax);
    if (norm_ortho) scale_complex_buffer(output, total, static_cast<float>(std::sqrt(double(tcount))), workers);
    else if (forward_norm) scale_complex_buffer(output, total, static_cast<float>(tcount), workers);
}

void ifftn_into(const std::complex<double>* input, std::complex<double>* output,
                std::span<const std::size_t> shape, std::span<const std::size_t> axes,
                bool norm_ortho, bool forward_norm) {
    const std::vector<std::size_t> s(shape.begin(), shape.end());
    const auto ax = resolve_axes(shape, axes);
    const std::size_t total = total_elements(shape);
    const int workers = detail::active_workers(total);
    detail::fft_c2c(s, ax, input, output, false, workers);
    const std::size_t tcount = transform_elements(shape, ax);
    if (norm_ortho) scale_complex_buffer(output, total, std::sqrt(double(tcount)), workers);
    else if (forward_norm) scale_complex_buffer(output, total, static_cast<double>(tcount), workers);
}

void rfftn_into(const float* input, std::complex<float>* output,
                std::span<const std::size_t> shape, std::span<const std::size_t> axes,
                bool norm_ortho, bool forward_norm) {
    const std::vector<std::size_t> s(shape.begin(), shape.end());
    const auto ax = resolve_axes(shape, axes);
    const std::size_t total = total_elements(shape);
    const int workers = detail::active_workers(total);
    detail::fft_r2c(s, ax, input, output, workers);
    const std::size_t tcount = transform_elements(shape, ax);
    const std::size_t out_count = (total / shape[ax.back()]) * (shape[ax.back()] / 2 + 1);
    if (norm_ortho) scale_complex_buffer(output, out_count, static_cast<float>(1.0 / std::sqrt(double(tcount))), workers);
    else if (forward_norm) scale_complex_buffer(output, out_count, static_cast<float>(1.0 / double(tcount)), workers);
}

void rfftn_into(const double* input, std::complex<double>* output,
                std::span<const std::size_t> shape, std::span<const std::size_t> axes,
                bool norm_ortho, bool forward_norm) {
    const std::vector<std::size_t> s(shape.begin(), shape.end());
    const auto ax = resolve_axes(shape, axes);
    const std::size_t total = total_elements(shape);
    const int workers = detail::active_workers(total);
    detail::fft_r2c(s, ax, input, output, workers);
    const std::size_t tcount = transform_elements(shape, ax);
    const std::size_t out_count = (total / shape[ax.back()]) * (shape[ax.back()] / 2 + 1);
    if (norm_ortho) scale_complex_buffer(output, out_count, 1.0 / std::sqrt(double(tcount)), workers);
    else if (forward_norm) scale_complex_buffer(output, out_count, 1.0 / double(tcount), workers);
}

void irfftn_into(const std::complex<float>* input, float* output,
                 std::span<const std::size_t> shape, std::span<const std::size_t> axes,
                 bool norm_ortho, bool forward_norm) {
    const std::vector<std::size_t> s(shape.begin(), shape.end());
    const auto ax = resolve_axes(shape, axes);
    const std::size_t total = total_elements(shape);
    const int workers = detail::active_workers(total);
    detail::fft_c2r(s, ax, input, output, workers);
    const std::size_t tcount = transform_elements(shape, ax);
    if (norm_ortho) scale_real_buffer(output, total, static_cast<float>(std::sqrt(double(tcount))), workers);
    else if (forward_norm) scale_real_buffer(output, total, static_cast<float>(tcount), workers);
}

void irfftn_into(const std::complex<double>* input, double* output,
                 std::span<const std::size_t> shape, std::span<const std::size_t> axes,
                 bool norm_ortho, bool forward_norm) {
    const std::vector<std::size_t> s(shape.begin(), shape.end());
    const auto ax = resolve_axes(shape, axes);
    const std::size_t total = total_elements(shape);
    const int workers = detail::active_workers(total);
    detail::fft_c2r(s, ax, input, output, workers);
    const std::size_t tcount = transform_elements(shape, ax);
    if (norm_ortho) scale_real_buffer(output, total, std::sqrt(double(tcount)), workers);
    else if (forward_norm) scale_real_buffer(output, total, static_cast<double>(tcount), workers);
}

void dctn_into(const float* input, float* output, std::span<const std::size_t> shape,
               std::span<const std::size_t> axes, int type, DctNorm norm) {
    dcst_public(input, output, shape, axes, type, norm, true, false);
}
void dctn_into(const double* input, double* output, std::span<const std::size_t> shape,
               std::span<const std::size_t> axes, int type, DctNorm norm) {
    dcst_public(input, output, shape, axes, type, norm, true, false);
}
void idctn_into(const float* input, float* output, std::span<const std::size_t> shape,
                std::span<const std::size_t> axes, int type, DctNorm norm) {
    dcst_public(input, output, shape, axes, type, norm, true, true);
}
void idctn_into(const double* input, double* output, std::span<const std::size_t> shape,
                std::span<const std::size_t> axes, int type, DctNorm norm) {
    dcst_public(input, output, shape, axes, type, norm, true, true);
}
void dstn_into(const float* input, float* output, std::span<const std::size_t> shape,
               std::span<const std::size_t> axes, int type, DctNorm norm) {
    dcst_public(input, output, shape, axes, type, norm, false, false);
}
void dstn_into(const double* input, double* output, std::span<const std::size_t> shape,
               std::span<const std::size_t> axes, int type, DctNorm norm) {
    dcst_public(input, output, shape, axes, type, norm, false, false);
}
void idstn_into(const float* input, float* output, std::span<const std::size_t> shape,
                std::span<const std::size_t> axes, int type, DctNorm norm) {
    dcst_public(input, output, shape, axes, type, norm, false, true);
}
void idstn_into(const double* input, double* output, std::span<const std::size_t> shape,
                std::span<const std::size_t> axes, int type, DctNorm norm) {
    dcst_public(input, output, shape, axes, type, norm, false, true);
}

}  // namespace slimcv
