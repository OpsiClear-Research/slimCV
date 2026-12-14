#include <slimcv/draw_haar_like_feature.hpp>
#include "execution.hpp"
#include "slimcv/runtime.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <type_traits>

#if defined(SLIMCV_AVX2) && (defined(_M_X64) || defined(__x86_64__))
#include <immintrin.h>
#define SLIMCV_DRAW_HAAR_SIMD
#if defined(_MSC_VER) && !defined(__clang__)
#define SLIMCV_DRAW_HAAR_AVX2 __declspec(noinline)
#elif defined(__clang__)
#define SLIMCV_DRAW_HAAR_AVX2 __attribute__((target("avx2"), noinline))
#else
#define SLIMCV_DRAW_HAAR_AVX2 __attribute__((target("avx2"), optimize("fp-contract=off"), noinline))
#endif
#endif
namespace slimcv {
namespace {

struct Interval {
    std::size_t start, stop;
};

// The draw rectangle's source bounds are inclusive and order independent.
// NumPy gathers all values of one rectangle before scattering. A wrapped
// index that occurs twice must therefore receive one blend, not two.
std::array<Interval,2> intervals(std::int64_t first, std::int64_t last, std::size_t dimension) {
    if (first > last) std::swap(first, last);
    const auto size = static_cast<std::int64_t>(dimension);
    if (first >= 0)
        return {{{static_cast<std::size_t>(first),static_cast<std::size_t>(last+1)}, {0,0}}};
    if (last < 0)
        return {{{static_cast<std::size_t>(first+size),static_cast<std::size_t>(last+size+1)}, {0,0}}};
    const auto wrapped = static_cast<std::size_t>(first+size);
    const auto stop = static_cast<std::size_t>(last+1);
    if (wrapped <= stop) return {{{0,dimension}, {0,0}}};
    return {{{0,stop}, {wrapped,dimension}}};
}

#ifdef SLIMCV_DRAW_HAAR_SIMD
#if defined(_MSC_VER) && !defined(__clang__)
#pragma float_control(precise, on, push)
#pragma fp_contract(off)
#endif

SLIMCV_DRAW_HAAR_AVX2
std::size_t blend_rgb_row_avx2(double* pixel, std::size_t cols, double fade,
                               double b0, double b1, double b2) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const auto vfade = _mm256_set1_pd(fade);
    const auto vb0 = _mm256_setr_pd(b0, b1, b2, b0);
    const auto vb1 = _mm256_setr_pd(b1, b2, b0, b1);
    const auto vb2 = _mm256_setr_pd(b2, b0, b1, b2);
    std::size_t c = 0;
    for (; c + 4 <= cols; c += 4, pixel += 12) {
        const auto p0 = _mm256_add_pd(_mm256_mul_pd(vfade, _mm256_loadu_pd(pixel)), vb0);
        const auto p1 = _mm256_add_pd(_mm256_mul_pd(vfade, _mm256_loadu_pd(pixel + 4)), vb1);
        const auto p2 = _mm256_add_pd(_mm256_mul_pd(vfade, _mm256_loadu_pd(pixel + 8)), vb2);
        _mm256_storeu_pd(pixel, p0);
        _mm256_storeu_pd(pixel + 4, p1);
        _mm256_storeu_pd(pixel + 8, p2);
    }
    return c;
}

SLIMCV_DRAW_HAAR_AVX2
std::size_t blend_rgb_row_avx2(float* pixel, std::size_t cols, float fade,
                               double b0, double b1, double b2) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const auto vfade = _mm_set1_ps(fade);
    const auto vb0 = _mm256_setr_pd(b0, b1, b2, b0);
    const auto vb1 = _mm256_setr_pd(b1, b2, b0, b1);
    const auto vb2 = _mm256_setr_pd(b2, b0, b1, b2);
    std::size_t c = 0;
    for (; c + 4 <= cols; c += 4, pixel += 12) {
        const auto bg0 = _mm_mul_ps(vfade, _mm_loadu_ps(pixel));
        const auto bg1 = _mm_mul_ps(vfade, _mm_loadu_ps(pixel + 4));
        const auto bg2 = _mm_mul_ps(vfade, _mm_loadu_ps(pixel + 8));
        _mm_storeu_ps(pixel, _mm256_cvtpd_ps(_mm256_add_pd(_mm256_cvtps_pd(bg0), vb0)));
        _mm_storeu_ps(pixel + 4, _mm256_cvtpd_ps(_mm256_add_pd(_mm256_cvtps_pd(bg1), vb1)));
        _mm_storeu_ps(pixel + 8, _mm256_cvtpd_ps(_mm256_add_pd(_mm256_cvtps_pd(bg2), vb2)));
    }
    return c;
}

#if defined(_MSC_VER) && !defined(__clang__)
#pragma float_control(pop)
#endif
#endif

template<class Out>
void draw_feature(Out* output, std::size_t rows, std::size_t columns, const HaarFeature& feature,
                  const std::array<double,3>& positive, const std::array<double,3>& negative,
                  double alpha, bool vectorized) {
    const auto fade = static_cast<Out>(1.0 - alpha);
    bool positive_block = false;
#ifndef SLIMCV_DRAW_HAAR_SIMD
    (void)vectorized;
#endif
    for (const auto& rect : feature) {
        const auto& color = positive_block ? positive : negative;
        positive_block = !positive_block;
        const double b0 = alpha * color[0];
        const double b1 = alpha * color[1];
        const double b2 = alpha * color[2];
        const auto rows_in_rect = intervals(rect.row_start, rect.row_end, rows);
        const auto columns_in_rect = intervals(rect.column_start, rect.column_end, columns);
        for (auto rr : rows_in_rect) {
            if (rr.start >= rr.stop) continue;
            const std::size_t rect_rows = rr.stop - rr.start;
            for (auto cc : columns_in_rect) {
                if (cc.start >= cc.stop) continue;
                const std::size_t rect_cols = cc.stop - cc.start;
                const int workers = detail::active_workers(rect_rows * rect_cols * 3);
                detail::partition(rect_rows, workers, [&](std::size_t rb, std::size_t re, std::size_t) {
                    for (std::size_t r = rr.start + rb; r < rr.start + re; ++r) {
                        auto* pixel = output + (r * columns + cc.start) * 3;
                        std::size_t c = 0;
#ifdef SLIMCV_DRAW_HAAR_SIMD
                        if (vectorized && rect_cols >= 4)
                            c = blend_rgb_row_avx2(pixel, rect_cols, fade, b0, b1, b2);
#endif
                        pixel += c * 3;
                        for (; c < rect_cols; ++c, pixel += 3) {
                            // NumPy rounds the float32 image product before promoting
                            // it to float64 for the addition and final assignment.
                            const Out bg0 = fade * pixel[0];
                            const Out bg1 = fade * pixel[1];
                            const Out bg2 = fade * pixel[2];
                            pixel[0] = static_cast<Out>(static_cast<double>(bg0) + b0);
                            pixel[1] = static_cast<Out>(static_cast<double>(bg1) + b1);
                            pixel[2] = static_cast<Out>(static_cast<double>(bg2) + b2);
                        }
                    }
                });
            }
        }
    }
}

template<class In, class Out>
void render(const In* input, Out* output, std::size_t rows, std::size_t columns, std::size_t channels,
            double multiplier, bool boolean, const HaarFeatures& features,
            const std::vector<std::size_t>* selection, const std::array<double,3>& positive,
            const std::array<double,3>& negative, double alpha) {
    const auto count = rows * columns;
    const int workers = detail::active_workers(count * 3);
    if constexpr (std::is_same_v<In, Out>) {
        if (channels == 3) {
            detail::partition(count, workers, [&](std::size_t begin, std::size_t end, std::size_t) {
                std::copy_n(input + begin * 3, (end - begin) * 3, output + begin * 3);
            });
        } else {
            detail::partition(count, workers, [&](std::size_t begin, std::size_t end, std::size_t) {
                const auto* src = input + begin;
                auto* dst = output + begin * 3;
                const auto n = end - begin;
                for (std::size_t i = 0; i < n; ++i, dst += 3) {
                    const Out v = src[i];
                    dst[0] = v;
                    dst[1] = v;
                    dst[2] = v;
                }
            });
        }
    } else {
        std::array<Out, 256> lut;
        if (boolean) {
            lut[0] = static_cast<Out>(0.0 * multiplier);
            const auto one = static_cast<Out>(1.0 * multiplier);
            std::fill(lut.begin() + 1, lut.end(), one);
        } else {
            for (std::size_t v = 0; v < 256; ++v)
                lut[v] = static_cast<Out>(static_cast<double>(v) * multiplier);
        }
        if (channels == 1) {
            detail::partition(count, workers, [&](std::size_t begin, std::size_t end, std::size_t) {
                const auto* src = input + begin;
                auto* dst = output + begin * 3;
                const auto n = end - begin;
                for (std::size_t i = 0; i < n; ++i, dst += 3) {
                    const Out v = lut[src[i]];
                    dst[0] = v;
                    dst[1] = v;
                    dst[2] = v;
                }
            });
        } else {
            detail::partition(count, workers, [&](std::size_t begin, std::size_t end, std::size_t) {
                const auto* src = input + begin * 3;
                auto* dst = output + begin * 3;
                const auto n = (end - begin) * 3;
                for (std::size_t i = 0; i < n; ++i)
                    dst[i] = lut[src[i]];
            });
        }
    }
#ifdef SLIMCV_DRAW_HAAR_SIMD
    const bool vectorized = has_avx2();
#else
    const bool vectorized = false;
#endif
    if (selection) {
        for (auto index : *selection)
            draw_feature(output, rows, columns, features[index], positive, negative, alpha, vectorized);
    } else {
        for (const auto& feature : features)
            draw_feature(output, rows, columns, feature, positive, negative, alpha, vectorized);
    }
}

}

namespace detail {
bool haar_coordinates_in_bounds(std::size_t rows, std::size_t columns, const HaarFeatures& features) {
    if (rows>static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())
        || columns>static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()))
        return false;
    const auto height=static_cast<std::int64_t>(rows);
    const auto width=static_cast<std::int64_t>(columns);
    for (const auto& feature : features) for (const auto& rect : feature)
        if (rect.row_start < -height || rect.row_start >= height
            || rect.row_end < -height || rect.row_end >= height
            || rect.column_start < -width || rect.column_start >= width
            || rect.column_end < -width || rect.column_end >= width)
            return false;
    return true;
}
}

bool draw_haar_like_feature_into(const void* input, std::size_t input_elements, PixelType type,
                                std::size_t rows, std::size_t columns, std::size_t channels,
                                void* output, std::size_t output_elements,
                                const HaarFeatures& features, const std::vector<std::size_t>* selection,
                                const std::array<double,3>& positive, const std::array<double,3>& negative,
                                double alpha) {
    if (!input || !output || !rows || !columns || (channels!=1 && channels!=3)
        || rows>std::numeric_limits<std::size_t>::max()/3/columns
        || input_elements!=rows*columns*channels || output_elements!=rows*columns*3
        || !detail::haar_coordinates_in_bounds(rows,columns,features))
        return false;
    if (selection && std::any_of(selection->begin(),selection->end(),
                                [&](std::size_t index){return index>=features.size();}))
        return false;
    switch (type) {
    case PixelType::boolean:
    case PixelType::uint8:
        render(static_cast<const std::uint8_t*>(input),static_cast<double*>(output),rows,columns,channels,
               type==PixelType::boolean ? 1.0 : 1.0/255.0,type==PixelType::boolean,
               features,selection,positive,negative,alpha);
        return true;
    case PixelType::float32:
        render(static_cast<const float*>(input),static_cast<float*>(output),rows,columns,channels,1,false,
               features,selection,positive,negative,alpha);
        return true;
    case PixelType::float64:
        render(static_cast<const double*>(input),static_cast<double*>(output),rows,columns,channels,1,false,
               features,selection,positive,negative,alpha);
        return true;
    default:
        return false;
    }
}
}
