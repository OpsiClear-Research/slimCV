// Included once per scalar/AVX2 TU, with distinct header and leaf namespaces.
#include "fft_internal.hpp"
#include <algorithm>
#include <cmath>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>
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

#if defined(POCKETFFT_AVX2_TILES) && !defined(POCKETFFT_NO_VECTORS)
namespace pf = POCKETFFT_NAMESPACE::detail;

// Cache the final prime radix in dot-product order, avoiding modular
// indexing and gathers. The real inverse can also split off leading
// radix-3 stages. Keep FFTPACK's summation groups (complex pairs, real
// quartets) and derive every twiddle from the original transform length.
template<class T> class PrimeInverse {
    using Vec = pf::vtype_t<T>;
    using Complex = pf::cmplx<Vec>;
    using Weight = pf::cmplx<T>;
    std::size_t n, radix;
    pf::arr<Weight> weights;

    static std::size_t last_radix(std::size_t length) {
        while (length % 3 == 0) length /= 3;
        return length;
    }

public:
    static std::shared_ptr<PrimeInverse> get(std::size_t length, bool real) {
        // Bound the double table to 25 KiB. PocketFFT already has real
        // butterflies through radix 5 and complex butterflies through 11.
        if (length > 80 || length % 2 == 0) return {};
        const auto p = real ? last_radix(length) : length;
        if (p <= (real ? 5 : 11) || pf::util::largest_prime_factor(p) != p) return {};
        return pf::get_plan<PrimeInverse>(length);
    }

    explicit PrimeInverse(std::size_t length) : n(length), radix(last_radix(n)) {
        std::size_t count = (radix / 2) * (radix / 2);
        for (auto width = n; width > radix; width /= 3) count += width / 3 - 1;
        weights.resize(count);
        pf::sincos_2pibyn<T> root(n);
        auto* w = weights.data();
        for (auto width = n; width > radix; width /= 3)
            for (std::size_t j = 1; j <= width / 6; ++j) {
                *w++ = root[j * (n / width)];
                *w++ = root[2 * j * (n / width)];
            }
        for (std::size_t k = 1; k <= radix / 2; ++k)
            for (std::size_t j = 1; j <= radix / 2; ++j) *w++ = root[(k * j % radix) * (n / radix)];
    }

    std::size_t length() const { return n; }

    void inverse_complex(Complex* line, Complex* work) const {
        const auto pairs = n / 2;
        const auto dc = line[0];
        auto total = dc;
        auto* sum = work;
        auto* diff = work + pairs;
        for (std::size_t j = 0; j < pairs; ++j) {
            sum[j] = line[j + 1] + line[n - 1 - j];
            diff[j] = line[j + 1] - line[n - 1 - j];
            total += sum[j];
        }
        line[0] = total;
        // Opposite outputs share the cosine sum and differ only by
        // the sign of i times the sine-weighted differences.
        const auto* w = weights.data();
        for (std::size_t k = 1; k <= pairs; ++k, w += pairs) {
            auto even = dc + sum[0] * w[0].r + sum[1] * w[1].r;
            Complex odd{-w[0].i * diff[0].i - w[1].i * diff[1].i,
                         w[0].i * diff[0].r + w[1].i * diff[1].r};
            std::size_t j = 2;
            for (; j + 2 <= pairs; j += 2) {
                even += sum[j] * w[j].r + sum[j + 1] * w[j + 1].r;
                odd.r -= diff[j].i * w[j].i + diff[j + 1].i * w[j + 1].i;
                odd.i += diff[j].r * w[j].i + diff[j + 1].r * w[j + 1].i;
            }
            if (j < pairs) {
                even += sum[j] * w[j].r;
                odd.r -= diff[j].i * w[j].i;
                odd.i += diff[j].r * w[j].i;
            }
            line[k] = even + odd;
            line[n - k] = even - odd;
        }
    }

    Vec* inverse_real(Vec* line, Vec* work, T scale) const {
        const auto* w = weights.data();
        std::size_t groups = 1;
        for (auto width = n; width > radix; width /= 3) {
            split_three(line, work, w, width / 3);
            std::swap(line, work);
            w += width / 3 - 1;
            groups *= 3;
        }
        // Unroll the two small odd radices that lack real butterflies.
        // Write the groups interleaved so the transpose needs no reorder.
        for (std::size_t g = 0; g < groups; ++g, line += radix) {
            if (radix == 7) real_leaf<7>(line, work + g, scale, w, groups);
            else if (radix == 11) real_leaf<11>(line, work + g, scale, w, groups);
            else real_leaf(line, work + g, scale, w, groups);
        }
        return work;
    }

private:
    // Split each packed spectrum of length 3h into three of length h.
    // The bins on either side of frequency h contribute as conjugate pairs.
    void split_three(const Vec* in, Vec* out, const Weight* w, std::size_t h) const {
        constexpr auto sin120 = T(0.8660254037844386467637231707529362L);
        for (std::size_t k = 0; k < n / 3; k += h) {
            const auto* src = in + 3 * k;
            auto* a = out + k;
            auto* b = a + n / 3;
            auto* c = b + n / 3;
            const auto pair = T(2) * src[2 * h - 1];
            const auto mid = src[0] + T(-0.5) * pair;
            const auto rot = T(2) * sin120 * src[2 * h];
            a[0] = src[0] + pair;
            b[0] = mid - rot;
            c[0] = mid + rot;
            for (std::size_t j = 1; j < h; j += 2) {
                const auto* hi = src + 2 * h + j;
                const auto* lo = src + 2 * h - j - 2;
                const auto sr = hi[0] + lo[0], si = hi[1] - lo[1];
                const auto re = src[j] + T(-0.5) * sr, im = src[j + 1] + T(-0.5) * si;
                const auto dr = sin120 * (hi[0] - lo[0]), di = sin120 * (hi[1] + lo[1]);
                a[j] = src[j] + sr;
                a[j + 1] = src[j + 1] + si;
                const auto store = [j](Vec* dst, Weight z, Vec r, Vec i) {
                    dst[j] = z.r * r - z.i * i;
                    dst[j + 1] = z.r * i + z.i * r;
                };
                store(b, w[j - 1], re - di, im + dr);
                store(c, w[j], re + di, im - dr);
            }
        }
    }

    template<std::size_t Fixed = 0>
    void real_leaf(Vec* packed, Vec* out, T scale, const Weight* w, std::size_t groups) const {
        const auto size = Fixed ? Fixed : radix;
        const auto pairs = size / 2;
        const auto dc = packed[0];
        auto* bins = packed + 1;
        auto total = dc;
        for (std::size_t j = 0; j < pairs; ++j) {
            bins[2 * j] *= T(2);
            bins[2 * j + 1] *= T(2);
            total += bins[2 * j];
        }
        out[0] = total * scale;
        for (std::size_t k = 1; k <= pairs; ++k, w += pairs) {
            const auto re = [&](std::size_t j) { return w[j].r * bins[2 * j]; };
            const auto im = [&](std::size_t j) { return w[j].i * bins[2 * j + 1]; };
            auto even = dc + re(0) + re(1);
            auto odd = im(0) + im(1);
            std::size_t j = 2;
            for (; j + 4 <= pairs; j += 4) {
                even += re(j) + re(j + 1) + re(j + 2) + re(j + 3);
                odd += im(j) + im(j + 1) + im(j + 2) + im(j + 3);
            }
            if (j + 2 <= pairs) {
                even += re(j) + re(j + 1);
                odd += im(j) + im(j + 1);
                j += 2;
            }
            if (j < pairs) {
                even += re(j);
                odd += im(j);
            }
            out[k * groups] = (even - odd) * scale;
            out[(size - k) * groups] = (even + odd) * scale;
        }
    }
};

// Transform adjacent columns together. Transpose the registers directly into
// FFTPACK's real-inverse layout, so no interleaved complex image is written
// and then unpacked again. Reuse one plane across all leading batch axes.
template<class T>
void c2r_planes(const std::complex<T>* input, T* output, std::size_t batches,
                std::size_t rows, std::size_t cols, T scale) {
    using Tile = pf::avx2_tile<T>;
    using Vec = pf::vtype_t<T>;
    using Reg = typename Tile::reg;
    constexpr auto lanes = pf::VLEN<T>::val;
    const auto bins = cols / 2 + 1;
    // An odd number of cache lines spreads the column stores across sets.
    const auto stride = 2 * (bins | 1);
    const auto blocks = (rows + lanes - 1) / lanes;
    const auto complex_prime = PrimeInverse<T>::get(rows, false);
    const auto real_prime = PrimeInverse<T>::get(cols, true);
    const auto vertical = complex_prime ? nullptr : pf::get_plan<pf::pocketfft_c<T>>(rows);
    const auto horizontal = real_prime ? nullptr : pf::get_plan<pf::pocketfft_r<T>>(cols);
    const auto column_work = complex_prime ? rows - 1 : vertical->scratch_size();
    const auto row_work = real_prime ? cols : horizontal->scratch_size();
    const auto scratch = std::max(2 * (rows + column_work), row_work);
    pf::fft_workspace storage(blocks * stride, scratch, sizeof(Vec), 1);
    auto* plane = reinterpret_cast<Vec*>(storage.data());
    auto* column = reinterpret_cast<pf::cmplx<Vec>*>(storage.scratch());
    for (std::size_t batch = 0; batch < batches; ++batch) {
        // Anchor a partial last tile at the end of the axis. Overlapping
        // lanes produce identical values; every load and store stays in
        // the current plane, with no scalar transforms or inactive lanes.
        for (std::size_t tile = 0; tile < bins; tile += lanes) {
            const auto x = std::min(tile, bins - lanes);
            for (std::size_t y = 0; y < rows; ++y) {
                const auto* data = reinterpret_cast<const T*>(input + y * bins + x);
                const auto lo = Tile::load(data), hi = Tile::load(data + lanes);
                // Deinterleave within 128-bit halves; undo the middle-quarter
                // swap after the column transform, during the transpose.
                if constexpr (std::is_same_v<T, double>) {
                    column[y].Set(Vec(_mm256_unpacklo_pd(lo, hi)), Vec(_mm256_unpackhi_pd(lo, hi)));
                } else {
                    column[y].Set(Vec(_mm256_shuffle_ps(lo, hi, 0x88)), Vec(_mm256_shuffle_ps(lo, hi, 0xdd)));
                }
            }
            if (complex_prime) complex_prime->inverse_complex(column, column + rows);
            else vertical->exec(column, T(1), false, column + rows);
            for (std::size_t block = 0; block < blocks; ++block) {
                const auto* src = column + std::min(block * lanes, rows - lanes);
                Reg re[lanes], im[lanes];
                for (std::size_t j = 0; j < lanes; ++j) {
                    re[j] = pf::native_reg<T>(src[j].r);
                    im[j] = pf::native_reg<T>(src[j].i);
                }
                Tile::transpose(re);
                Tile::transpose(im);
                constexpr auto quarter = lanes / 4;
                for (std::size_t j = quarter; j < 2 * quarter; ++j) {
                    std::swap(re[j], re[j + quarter]);
                    std::swap(im[j], im[j + quarter]);
                }
                auto* dst = plane + block * stride + 2 * x;
                for (std::size_t j = 0; j < lanes; ++j) {
                    dst[2 * j] = Vec(re[j]);
                    dst[2 * j + 1] = Vec(im[j]);
                }
            }
        }
        // Consume the most recently written blocks first.
        for (std::size_t block = blocks; block-- > 0;) {
            auto* line = plane + block * stride;
            auto* work = reinterpret_cast<Vec*>(storage.scratch());
            // Start at the DC imaginary slot, overwriting it with real DC.
            // The plan excludes imaginary Nyquist when even.
            line[1] = line[0];
            ++line;
            if (real_prime) line = real_prime->inverse_real(line, work, scale);
            else horizontal->exec(line, scale, false, work);
            const auto y = std::min(block * lanes, rows - lanes);
            auto* dst = output + y * cols;
            for (std::size_t x = 0; x < cols; x += lanes) {
                const auto i = std::min(x, cols - lanes);
                const auto* src = line + i;
                Reg tile[lanes];
                for (std::size_t j = 0; j < lanes; ++j) tile[j] = pf::native_reg<T>(src[j]);
                Tile::transpose(tile);
                for (std::size_t j = 0; j < lanes; ++j) Tile::store(dst + j * cols + i, tile[j]);
            }
        }
        input += rows * bins;
        output += rows * cols;
    }
}
#endif

template<class T> void c2r(const std::vector<std::size_t>& shape, const std::vector<std::size_t>& axes,
                          const std::complex<T>* input, T* output, int workers) {
    auto l=fft_layout(shape,axes,sizeof(T),workers,FftLayoutKind::packed_real);
    if (!input || !output) throw std::invalid_argument("FFT null buffer");
    const auto scale=T(1.L/static_cast<long double>(l.transform_size));
#if defined(POCKETFFT_AVX2_TILES) && !defined(POCKETFFT_NO_VECTORS)
    if (workers == 1 && axes.size() == 2 && axes[0] + 2 == shape.size() && axes[1] + 1 == shape.size()
        && pf::fft_simd_enabled()) {
        constexpr auto lanes = pf::VLEN<T>::val;
        const auto rows = shape[axes[0]], cols = shape.back(), bins = cols / 2 + 1;
        if (rows >= lanes && bins >= lanes) {
            const auto total = pf::util::prod(shape);
            const auto batches = total / l.transform_size;
            // A per-plane inverse must not overwrite a later plane's input.
            const std::less_equal<const void*> before;
            if (before(output + total, input) || before(input + batches * rows * bins, output)) {
                c2r_planes(input, output, batches, rows, cols, scale);
                return;
            }
        }
    }
#endif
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

template<class T> long double dcst_norm_product(const std::vector<std::size_t>& shape,
                                                 const std::vector<std::size_t>& axes,
                                                 int type, bool cosine) {
    long double prod = 1.0L;
    for (auto ax : axes) {
        const auto n = shape[ax];
        if (type == 1) {
            if (cosine && n < 2) throw std::invalid_argument("DCT-I requires axis length >= 2");
            prod *= cosine ? static_cast<long double>(2 * (n - 1)) : static_cast<long double>(2 * (n + 1));
        } else {
            prod *= static_cast<long double>(2 * n);
        }
    }
    return prod;
}

template<class T> void dct(const std::vector<std::size_t>& shape, const std::vector<std::size_t>& axes,
                           int type, bool ortho, bool inverse, const T* input, T* output, int workers) {
    if (type < 1 || type > 4) throw std::invalid_argument("DCT type must be in [1, 4]");
    auto l = fft_layout(shape, axes, sizeof(T), workers, FftLayoutKind::full_real);
    if (!input || !output) throw std::invalid_argument("DCT null buffer");
    const long double prod = dcst_norm_product<T>(shape, axes, type, true);
    int actual_type = type;
    if (inverse) {
        if (type == 2) actual_type = 3;
        else if (type == 3) actual_type = 2;
    }
    T fct = T(1);
    if (ortho) fct = static_cast<T>(1.0L / std::sqrt(prod));
    else if (inverse) fct = static_cast<T>(1.0L / prod);
    POCKETFFT_NAMESPACE::dct(shape, l.real, l.real, axes, actual_type, input, output, fct, ortho, std::size_t(workers));
}

template<class T> void dst(const std::vector<std::size_t>& shape, const std::vector<std::size_t>& axes,
                           int type, bool ortho, bool inverse, const T* input, T* output, int workers) {
    if (type < 1 || type > 4) throw std::invalid_argument("DST type must be in [1, 4]");
    auto l = fft_layout(shape, axes, sizeof(T), workers, FftLayoutKind::full_real);
    if (!input || !output) throw std::invalid_argument("DST null buffer");
    const long double prod = dcst_norm_product<T>(shape, axes, type, false);
    int actual_type = type;
    if (inverse) {
        if (type == 2) actual_type = 3;
        else if (type == 3) actual_type = 2;
    }
    T fct = T(1);
    if (ortho) fct = static_cast<T>(1.0L / std::sqrt(prod));
    else if (inverse) fct = static_cast<T>(1.0L / prod);
    POCKETFFT_NAMESPACE::dst(shape, l.real, l.real, axes, actual_type, input, output, fct, ortho, std::size_t(workers));
}
}
