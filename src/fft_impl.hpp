// Included once per scalar/AVX2 TU, with distinct header and leaf namespaces.
#include "fft_internal.hpp"
#include <exception>
#include <limits>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#define SLIMCV_POCKETFFT_OPENMP 1
#else
#define POCKETFFT_NO_MULTITHREADING 1
#endif
#define POCKETFFT_CACHE_SIZE 16
#define pocketfft POCKETFFT_NAMESPACE
#include "../third_party/pocketfft/pocketfft_openmp.h"
#undef pocketfft

namespace slimcv::detail {
enum class FftLayoutKind { packed_real, full_real, complex_only };

struct FftLayout {
    std::vector<std::ptrdiff_t> real, complex;
    std::size_t transform_size = 1;
};

FftLayout fft_layout(const std::vector<std::size_t>& shape, const std::vector<std::size_t>& axes,
                     std::size_t item, int workers, FftLayoutKind kind);
}

namespace slimcv::detail::FFT_LEAF {
template<class T> void r2c(const std::vector<std::size_t>& shape, const std::vector<std::size_t>& axes,
                          const T* input, std::complex<T>* output, int workers) {
    auto l=fft_layout(shape,axes,sizeof(T),workers,FftLayoutKind::packed_real);
    if (!input || !output) throw std::invalid_argument("FFT null buffer");
    POCKETFFT_NAMESPACE::r2c(shape,l.real,l.complex,axes,true,input,output,T(1),std::size_t(workers));
}
template<class T> void c2r(const std::vector<std::size_t>& shape, const std::vector<std::size_t>& axes,
                          const std::complex<T>* input, T* output, int workers) {
    auto l=fft_layout(shape,axes,sizeof(T),workers,FftLayoutKind::packed_real);
    if (!input || !output) throw std::invalid_argument("FFT null buffer");
    const auto scale=T(1.L/static_cast<long double>(l.transform_size));
    POCKETFFT_NAMESPACE::c2r(shape,l.complex,l.real,axes,false,input,output,scale,std::size_t(workers));
}
template<class T> void c2c(const std::vector<std::size_t>& shape, const std::vector<std::size_t>& axes,
                          const std::complex<T>* input, std::complex<T>* output, bool forward, int workers) {
    auto l=fft_layout(shape,axes,sizeof(T),workers,FftLayoutKind::complex_only);
    if (!input || !output) throw std::invalid_argument("FFT null buffer");
    const auto scale=forward ? T(1) : T(1.L/static_cast<long double>(l.transform_size));
    POCKETFFT_NAMESPACE::c2c(shape,l.complex,l.complex,axes,forward,input,output,scale,std::size_t(workers));
}
template<class T> void r2c_full(const std::vector<std::size_t>& shape, const std::vector<std::size_t>& axes,
                               const T* input, std::complex<T>* output, bool forward, int workers) {
    auto l=fft_layout(shape,axes,sizeof(T),workers,FftLayoutKind::full_real);
    if (!input || !output) throw std::invalid_argument("FFT null buffer");
    const auto scale=forward ? T(1) : T(1.L/static_cast<long double>(l.transform_size));
    POCKETFFT_NAMESPACE::r2c(shape,l.real,l.complex,axes,forward,input,output,scale,std::size_t(workers));
    if (shape.size() == 2 && axes.back() == 1) {
        const auto rows = shape[0], cols = shape[1];
        const auto interior = (cols - 1) / 2;
        for (std::size_t row = 0; row < rows; ++row) {
            const auto reflected = axes.size() == 2 && row != 0 ? rows - row : row;
            const auto* src = output + row * cols;
            auto* dst = output + reflected * cols;
            // Boundary columns may alias another row's source. Keep the
            // same row order and conjugate each boundary even at self-pairs.
            dst[0] = std::conj(src[0]);
            std::size_t col = 1;
            for (; col + 3 <= interior; col += 4) {
                dst[cols - col] = std::conj(src[col]);
                dst[cols - col - 1] = std::conj(src[col + 1]);
                dst[cols - col - 2] = std::conj(src[col + 2]);
                dst[cols - col - 3] = std::conj(src[col + 3]);
            }
            for (; col <= interior; ++col) dst[cols - col] = std::conj(src[col]);
            if (cols % 2 == 0) dst[cols / 2] = std::conj(src[cols / 2]);
        }
        return;
    }
    // SciPy c2c_sym_internal: preserve its complete serial iteration order,
    // including self-conjugate/boundary planes and every transformed axis.
    POCKETFFT_NAMESPACE::detail::ndarr<std::complex<T>> values(output,shape,l.complex);
    POCKETFFT_NAMESPACE::detail::rev_iter iter(values,axes);
    while (iter.remaining()>0) {
        auto value=values[iter.ofs()];
        values[iter.rev_ofs()]=std::conj(value);
        iter.advance();
    }
}
}
