#include "simd.hpp"
#include "image_gaussian.hpp"
#include "simd_math.hpp"
#include <immintrin.h>
#include <bit>
#include <cmath>
#include <cstring>
#include <type_traits>
#include <algorithm>
#include <array>
#include <limits>
#include <iterator>
#include <utility>
#include <vector>

namespace slimcv::simd {
std::ptrdiff_t felzenszwalb_rgb_cost_row(const double* a, const double* b,
                                       double* out, std::ptrdiff_t cols) {
    const auto squared_difference = [](const double* first, const double* second) {
        const auto difference = _mm256_sub_pd(_mm256_loadu_pd(first), _mm256_loadu_pd(second));
        return _mm256_mul_pd(difference, difference);
    };
    const auto end = cols - cols % 4;
    for (std::ptrdiff_t x = 0; x < end; x += 4, a += 12, b += 12) {
        // Three contiguous vectors hold the squared differences of four RGB
        // pixels. Assemble channels before adding in scalar channel order.
        const auto first = squared_difference(a, b);
        const auto middle = squared_difference(a + 4, b + 4);
        const auto last = squared_difference(a + 8, b + 8);
        const auto r = _mm256_blend_pd(_mm256_blend_pd(
            _mm256_permute4x64_pd(first, _MM_SHUFFLE(0, 0, 3, 0)),
            _mm256_permute4x64_pd(middle, _MM_SHUFFLE(0, 2, 0, 0)), 0x4),
            _mm256_permute4x64_pd(last, _MM_SHUFFLE(1, 0, 0, 0)), 0x8);
        const auto g = _mm256_blend_pd(_mm256_blend_pd(
            _mm256_permute4x64_pd(first, _MM_SHUFFLE(0, 0, 0, 1)),
            _mm256_permute4x64_pd(middle, _MM_SHUFFLE(0, 3, 0, 0)), 0x6),
            _mm256_permute4x64_pd(last, _MM_SHUFFLE(2, 0, 0, 0)), 0x8);
        const auto blue = _mm256_blend_pd(_mm256_blend_pd(
            _mm256_permute4x64_pd(first, _MM_SHUFFLE(0, 0, 0, 2)),
            _mm256_permute4x64_pd(middle, _MM_SHUFFLE(0, 0, 1, 0)), 0x2),
            _mm256_permute4x64_pd(last, _MM_SHUFFLE(3, 0, 0, 0)), 0xc);
        const auto sum = _mm256_add_pd(_mm256_add_pd(r, g), blue);
        _mm256_storeu_pd(out + x, _mm256_sqrt_pd(sum));
    }
    return end;
}

std::ptrdiff_t felzenszwalb_gray_cost_row(const double* a, const double* b,
                                         double* out, std::ptrdiff_t cols, bool paired) {
    const auto squared_difference = [](const double* first, const double* second) {
        const auto delta = _mm256_sub_pd(_mm256_loadu_pd(first), _mm256_loadu_pd(second));
        return _mm256_mul_pd(delta, delta);
    };
    const auto end = cols - cols % 4;
    if (paired) {
        for (std::ptrdiff_t x = 0; x < end; x += 4, a += 8, b += 8) {
            const auto first = squared_difference(a, b);
            const auto second = squared_difference(a + 4, b + 4);
            const auto sums = _mm256_permute4x64_pd(_mm256_hadd_pd(first, second),
                                                    _MM_SHUFFLE(3, 1, 2, 0));
            _mm256_storeu_pd(out + x, _mm256_sqrt_pd(sums));
        }
    } else {
        for (std::ptrdiff_t x = 0; x < end; x += 4)
            _mm256_storeu_pd(out + x, _mm256_sqrt_pd(squared_difference(a + x, b + x)));
    }
    return end;
}

namespace {
template<int Channels, bool Scale>
std::ptrdiff_t slic_assign_float_row(const float* image, const float* center, const float* x_distances,
                                     float* distances, std::int32_t* nearest, std::ptrdiff_t length,
                                     std::ptrdiff_t channels, std::ptrdiff_t pixels, std::int32_t label,
                                     float color_scale, float spatial_yz,
                                     float spatial_weight, bool& change) {
    const auto yz = _mm256_set1_ps(spatial_yz);
    const auto weight = _mm256_set1_ps(spatial_weight);
    const auto scale = _mm256_set1_ps(color_scale);
    const auto labels = _mm256_set1_epi32(label);
    const auto c0 = _mm256_set1_ps(center[0]);
    const auto c1 = Channels == 3 ? _mm256_set1_ps(center[1]) : _mm256_setzero_ps();
    const auto c2 = Channels == 3 ? _mm256_set1_ps(center[2]) : _mm256_setzero_ps();
    std::ptrdiff_t x = 0;
    int changed = 0;
    for (; x + 8 <= length; x += 8) {
        const auto d0 = _mm256_sub_ps(_mm256_loadu_ps(image + x), c0);
        auto color = _mm256_mul_ps(d0, d0);
        if constexpr (Channels == 3) {
            const auto d1 = _mm256_sub_ps(_mm256_loadu_ps(image + pixels + x), c1);
            const auto d2 = _mm256_sub_ps(_mm256_loadu_ps(image + 2 * pixels + x), c2);
            color = _mm256_add_ps(_mm256_add_ps(color, _mm256_mul_ps(d1, d1)), _mm256_mul_ps(d2, d2));
        } else if constexpr (Channels == 0) {
            for (std::ptrdiff_t c = 1; c < channels; ++c) {
                const auto delta = _mm256_sub_ps(_mm256_loadu_ps(image + c * pixels + x),
                                                      _mm256_set1_ps(center[c]));
                color = _mm256_add_ps(color, _mm256_mul_ps(delta, delta));
            }
        }
        if constexpr (Scale)
            color = _mm256_div_ps(color, scale);
        const auto space = _mm256_add_ps(yz, _mm256_loadu_ps(x_distances + x));
        const auto distance = _mm256_add_ps(_mm256_mul_ps(space, weight), color);
        const auto previous = _mm256_loadu_ps(distances + x);
        const auto mask = _mm256_cmp_ps(previous, distance, _CMP_GT_OQ);
        const int winners = _mm256_movemask_ps(mask);
        if (winners) {
            _mm256_storeu_ps(distances + x, _mm256_blendv_ps(previous, distance, mask));
            const auto prior_labels = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(nearest + x));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(nearest + x),
                                _mm256_blendv_epi8(prior_labels, labels, _mm256_castps_si256(mask)));
            changed |= winners;
        }
    }
    change |= changed != 0;
    return x;
}

template<int Channels, bool Scale>
std::ptrdiff_t slic_assign_double_row(const double* image, const double* center, const double* x_distances,
                                      double* distances, std::int32_t* nearest, std::ptrdiff_t length,
                                      std::ptrdiff_t channels, std::ptrdiff_t pixels, std::int32_t label,
                                      double color_scale, double spatial_yz,
                                      double spatial_weight, bool& change) {
    const auto yz = _mm256_set1_pd(spatial_yz);
    const auto weight = _mm256_set1_pd(spatial_weight);
    const auto scale = _mm256_set1_pd(color_scale);
    const auto labels = _mm_set1_epi32(label);
    const auto label_lanes = _mm256_setr_epi32(0, 2, 4, 6, 0, 0, 0, 0);
    const auto c0 = _mm256_set1_pd(center[0]);
    const auto c1 = Channels == 3 ? _mm256_set1_pd(center[1]) : _mm256_setzero_pd();
    const auto c2 = Channels == 3 ? _mm256_set1_pd(center[2]) : _mm256_setzero_pd();
    std::ptrdiff_t x = 0;
    int changed = 0;
    for (; x + 4 <= length; x += 4) {
        const auto d0 = _mm256_sub_pd(_mm256_loadu_pd(image + x), c0);
        auto color = _mm256_mul_pd(d0, d0);
        if constexpr (Channels == 3) {
            const auto d1 = _mm256_sub_pd(_mm256_loadu_pd(image + pixels + x), c1);
            const auto d2 = _mm256_sub_pd(_mm256_loadu_pd(image + 2 * pixels + x), c2);
            color = _mm256_add_pd(_mm256_add_pd(color, _mm256_mul_pd(d1, d1)), _mm256_mul_pd(d2, d2));
        } else if constexpr (Channels == 0) {
            for (std::ptrdiff_t c = 1; c < channels; ++c) {
                const auto delta = _mm256_sub_pd(_mm256_loadu_pd(image + c * pixels + x),
                                                      _mm256_set1_pd(center[c]));
                color = _mm256_add_pd(color, _mm256_mul_pd(delta, delta));
            }
        }
        if constexpr (Scale)
            color = _mm256_div_pd(color, scale);
        const auto space = _mm256_add_pd(yz, _mm256_loadu_pd(x_distances + x));
        const auto distance = _mm256_add_pd(_mm256_mul_pd(space, weight), color);
        const auto previous = _mm256_loadu_pd(distances + x);
        const auto mask = _mm256_cmp_pd(previous, distance, _CMP_GT_OQ);
        const int winners = _mm256_movemask_pd(mask);
        if (winners) {
            const auto label_mask = _mm256_permutevar8x32_epi32(_mm256_castpd_si256(mask), label_lanes);
            _mm256_storeu_pd(distances + x, _mm256_blendv_pd(previous, distance, mask));
            const auto prior_labels = _mm_loadu_si128(reinterpret_cast<const __m128i*>(nearest + x));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(nearest + x),
                             _mm_blendv_epi8(prior_labels, labels, _mm256_castsi256_si128(label_mask)));
            changed |= winners;
        }
    }
    change |= changed != 0;
    return x;
}
// Accumulate across features with one lane per feature. Processing pixels in
// raster order keeps every cluster's floating-point additions in scalar order.
template<class T>
bool accumulate_slic_rgb(const T* image, const std::int32_t* nearest, T* centers,
                         std::ptrdiff_t* members, std::ptrdiff_t depth, std::ptrdiff_t height,
                         std::ptrdiff_t width, std::int32_t start) {
    const auto pixels = depth * height * width;
    const T* green = image + pixels;
    const T* blue = green + pixels;
    std::ptrdiff_t offset = 0;
    for (std::ptrdiff_t z = 0; z < depth; ++z) {
        for (std::ptrdiff_t y = 0; y < height; ++y) {
            for (std::ptrdiff_t x = 0; x < width; ++x, ++offset) {
                const auto k = nearest[offset] - start;
                if (k < 0)
                    return false;
                ++members[k];
                T* center = centers + std::ptrdiff_t(k) * 8;
                if constexpr (std::is_same_v<T, float>) {
                    const auto values = _mm256_setr_ps(T(z), T(y), T(x), image[offset],
                                                       green[offset], blue[offset], 0, 0);
                    _mm256_storeu_ps(center, _mm256_add_ps(_mm256_loadu_ps(center), values));
                } else {
                    const auto values = _mm256_setr_pd(T(z), T(y), T(x), image[offset]);
                    const auto colors = _mm_setr_pd(green[offset], blue[offset]);
                    _mm256_storeu_pd(center, _mm256_add_pd(_mm256_loadu_pd(center), values));
                    _mm_storeu_pd(center + 4, _mm_add_pd(_mm_loadu_pd(center + 4), colors));
                }
            }
        }
    }
    return true;
}
} // namespace

std::ptrdiff_t slic_assign_row(const float* image, const float* center, const float* x_distances,
                               float* distances, std::int32_t* nearest, std::ptrdiff_t length,
                               std::ptrdiff_t channels, std::ptrdiff_t pixels, std::int32_t label,
                               float color_scale, float spatial_yz, float spatial_weight, bool& change) {
    const auto assign = color_scale == float(1)
        ? (channels == 3 ? slic_assign_float_row<3, false> :
           channels == 1 ? slic_assign_float_row<1, false> : slic_assign_float_row<0, false>)
        : slic_assign_float_row<0, true>;
    return assign(image, center, x_distances, distances, nearest, length, channels, pixels, label,
                  color_scale, spatial_yz, spatial_weight, change);
}

bool slic_accumulate_rgb(const float* image, const std::int32_t* nearest, float* centers,
                         std::ptrdiff_t* members, std::ptrdiff_t depth, std::ptrdiff_t height,
                         std::ptrdiff_t width, std::int32_t start) {
    return accumulate_slic_rgb(image, nearest, centers, members, depth, height, width, start);
}

std::ptrdiff_t slic_assign_row(const double* image, const double* center, const double* x_distances,
                               double* distances, std::int32_t* nearest, std::ptrdiff_t length,
                               std::ptrdiff_t channels, std::ptrdiff_t pixels, std::int32_t label,
                               double color_scale, double spatial_yz, double spatial_weight, bool& change) {
    const auto assign = color_scale == double(1)
        ? (channels == 3 ? slic_assign_double_row<3, false> :
           channels == 1 ? slic_assign_double_row<1, false> : slic_assign_double_row<0, false>)
        : slic_assign_double_row<0, true>;
    return assign(image, center, x_distances, distances, nearest, length, channels, pixels, label,
                  color_scale, spatial_yz, spatial_weight, change);
}

bool slic_accumulate_rgb(const double* image, const std::int32_t* nearest, double* centers,
                         std::ptrdiff_t* members, std::ptrdiff_t depth, std::ptrdiff_t height,
                         std::ptrdiff_t width, std::int32_t start) {
    return accumulate_slic_rgb(image, nearest, centers, members, depth, height, width, start);
}

void slic_assign_four_rgb(const double* image, const double* centers, double* x_distances,
                          std::int32_t* nearest, std::ptrdiff_t height, std::ptrdiff_t width,
                          double sx, double sy, double spatial_weight, std::int32_t start) {
    const auto pixels = height * width;
    const auto weight = _mm256_set1_pd(spatial_weight);
    const auto label_lanes = _mm256_setr_epi32(0, 2, 4, 6, 0, 0, 0, 0);
    for (std::ptrdiff_t k = 0; k < 4; ++k) {
        const double cx = centers[k * 8 + 2];
        for (std::ptrdiff_t x = 0; x < width; ++x) {
            const double dx = sx * (cx - static_cast<double>(x));
            x_distances[k * width + x] = dx * dx;
        }
    }
    for (std::ptrdiff_t y = 0; y < height; ++y) {
        __m256d y_distances[4];
        for (std::ptrdiff_t k = 0; k < 4; ++k) {
            const double dy = sy * (centers[k * 8 + 1] - static_cast<double>(y));
            y_distances[k] = _mm256_set1_pd(dy * dy);
        }
        for (std::ptrdiff_t x = 0; x < width; x += 4) {
            const auto offset = y * width + x;
            const auto red = _mm256_loadu_pd(image + offset);
            const auto green = _mm256_loadu_pd(image + pixels + offset);
            const auto blue = _mm256_loadu_pd(image + 2 * pixels + offset);
            const auto score = [&](std::ptrdiff_t k) {
                const double* center = centers + k * 8 + 3;
                const auto r = _mm256_sub_pd(red, _mm256_set1_pd(center[0]));
                const auto g = _mm256_sub_pd(green, _mm256_set1_pd(center[1]));
                const auto b = _mm256_sub_pd(blue, _mm256_set1_pd(center[2]));
                const auto color = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(r, r),
                                                              _mm256_mul_pd(g, g)),
                                                  _mm256_mul_pd(b, b));
                const auto space = _mm256_add_pd(y_distances[k], _mm256_loadu_pd(x_distances + k * width + x));
                return _mm256_add_pd(_mm256_mul_pd(space, weight), color);
            };
            auto best = score(0);
            auto labels = _mm256_castsi256_pd(_mm256_set1_epi64x(start));
            const auto consider = [&](std::int32_t k) {
                const auto distance = score(k);
                const auto wins = _mm256_cmp_pd(best, distance, _CMP_GT_OQ);
                best = _mm256_blendv_pd(best, distance, wins);
                labels = _mm256_blendv_pd(labels, _mm256_castsi256_pd(_mm256_set1_epi64x(start + k)), wins);
            };
            consider(1);
            consider(2);
            consider(3);
            const auto packed = _mm256_permutevar8x32_epi32(_mm256_castpd_si256(labels), label_lanes);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(nearest + offset), _mm256_castsi256_si128(packed));
        }
    }
}

bool gaussian_fold_safe(const double* input,std::size_t count) {
    const double limit = std::numeric_limits<double>::max()/4;
    std::int64_t limit_bits;
    std::memcpy(&limit_bits,&limit,sizeof(limit_bits));
    constexpr auto magnitude = std::numeric_limits<std::int64_t>::max();
    const auto max_value = _mm256_set1_epi64x(limit_bits);
    const auto mask = _mm256_set1_epi64x(magnitude);
    std::size_t i = 0;
    for (; i+4 <= count; i += 4) {
        const auto bits = _mm256_castpd_si256(_mm256_loadu_pd(input+i));
        const auto too_large = _mm256_cmpgt_epi64(_mm256_and_si256(bits,mask),max_value);
        if (_mm256_movemask_pd(_mm256_castsi256_pd(too_large))) return false;
    }
    for (; i < count; ++i) {
        std::int64_t bits;
        std::memcpy(&bits,input+i,sizeof(bits));
        if ((bits & magnitude) > limit_bits) return false;
    }
    return true;
}
namespace {
template<int Mode>
bool gamma_simple_f32(const float* p, float* out, std::size_t n, float gain) {
    const auto zero = _mm256_setzero_ps();
    const auto g = _mm256_set1_ps(gain);
    auto neg = zero;
    std::size_t i = 0;
    for (; i+8 <= n; i += 8) {
        const auto a = _mm256_loadu_ps(p+i);
        neg = _mm256_or_ps(neg,_mm256_cmp_ps(a,zero,_CMP_LT_OQ));
        __m256 result;
        if constexpr (Mode == 0) result = g;
        else if constexpr (Mode == 1) result = _mm256_mul_ps(a,g);
        else if constexpr (Mode == 2) result = _mm256_mul_ps(_mm256_mul_ps(a,a),g);
        else result = _mm256_mul_ps(_mm256_sqrt_ps(a),g);
        _mm256_storeu_ps(out+i,result);
    }
    bool negative = _mm256_movemask_ps(neg) != 0;
    for (; i < n; ++i) {
        negative = negative || p[i] < 0.0f;
        if constexpr (Mode == 0) out[i] = gain;
        else if constexpr (Mode == 1) out[i] = p[i]*gain;
        else if constexpr (Mode == 2) out[i] = (p[i]*p[i])*gain;
        else out[i] = std::sqrt(p[i])*gain;
    }
    return negative;
}
template<int Mode>
bool gamma_simple_f64(const double* p, double* out, std::size_t n, double gain) {
    const auto zero = _mm256_setzero_pd();
    const auto g = _mm256_set1_pd(gain);
    auto neg = zero;
    std::size_t i = 0;
    for (; i+4 <= n; i += 4) {
        const auto a = _mm256_loadu_pd(p+i);
        neg = _mm256_or_pd(neg,_mm256_cmp_pd(a,zero,_CMP_LT_OQ));
        __m256d result;
        if constexpr (Mode == 0) result = g;
        else if constexpr (Mode == 1) result = _mm256_mul_pd(a,g);
        else if constexpr (Mode == 2) result = _mm256_mul_pd(_mm256_mul_pd(a,a),g);
        else result = _mm256_mul_pd(_mm256_sqrt_pd(a),g);
        _mm256_storeu_pd(out+i,result);
    }
    bool negative = _mm256_movemask_pd(neg) != 0;
    for (; i < n; ++i) {
        negative = negative || p[i] < 0.0;
        if constexpr (Mode == 0) out[i] = gain;
        else if constexpr (Mode == 1) out[i] = p[i]*gain;
        else if constexpr (Mode == 2) out[i] = (p[i]*p[i])*gain;
        else out[i] = std::sqrt(p[i])*gain;
    }
    return negative;
}
}
bool gamma_simple(const float* p, float* out, std::size_t n, double exponent, double gain) {
    const float g = float(gain);
    if (exponent == 0) return gamma_simple_f32<0>(p,out,n,g);
    if (exponent == 1) return gamma_simple_f32<1>(p,out,n,g);
    if (exponent == 2) return gamma_simple_f32<2>(p,out,n,g);
    return gamma_simple_f32<3>(p,out,n,g);
}
bool gamma_simple(const double* p, double* out, std::size_t n, double exponent, double gain) {
    if (exponent == 0) return gamma_simple_f64<0>(p,out,n,gain);
    if (exponent == 1) return gamma_simple_f64<1>(p,out,n,gain);
    if (exponent == 2) return gamma_simple_f64<2>(p,out,n,gain);
    return gamma_simple_f64<3>(p,out,n,gain);
}
void lookup(const std::uint8_t* p, double* out, std::size_t n, const double* table) {
    std::size_t i = 0;
    for (; i+4 <= n; i += 4) {
        std::uint32_t packed;
        std::memcpy(&packed,p+i,sizeof(packed));
        const auto indices = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(static_cast<int>(packed)));
        _mm256_storeu_pd(out+i,_mm256_i32gather_pd(table,indices,8));
    }
    for (; i < n; ++i) out[i] = table[p[i]];
}
void lookup(const std::uint8_t* p, std::uint8_t* out, std::size_t n, const std::int32_t* table) {
    if (n < 64) {
        for (std::size_t i = 0; i < n; ++i) out[i] = static_cast<std::uint8_t>(table[p[i]]);
        return;
    }
    std::uint8_t lut[256];
    for (std::size_t k = 0; k < 256; ++k) lut[k] = static_cast<std::uint8_t>(table[k]);
    std::size_t i = 0;
    for (; i+4 <= n; i += 4) {
        const auto v0 = lut[p[i]];
        const auto v1 = lut[p[i+1]];
        const auto v2 = lut[p[i+2]];
        const auto v3 = lut[p[i+3]];
        out[i] = v0;
        out[i+1] = v1;
        out[i+2] = v2;
        out[i+3] = v3;
    }
    for (; i < n; ++i) out[i] = lut[p[i]];
}
void gray2rgb(const float* p, float* out, std::size_t n) {
    std::size_t i = 0;
    for (; i+8 <= n; i += 8) {
        const auto a = _mm256_loadu_ps(p+i);
        _mm256_storeu_ps(out+3*i,_mm256_permutevar8x32_ps(a,_mm256_setr_epi32(0,0,0,1,1,1,2,2)));
        _mm256_storeu_ps(out+3*i+8,_mm256_permutevar8x32_ps(a,_mm256_setr_epi32(2,3,3,3,4,4,4,5)));
        _mm256_storeu_ps(out+3*i+16,_mm256_permutevar8x32_ps(a,_mm256_setr_epi32(5,5,6,6,6,7,7,7)));
    }
    for (; i < n; ++i) out[3*i] = out[3*i+1] = out[3*i+2] = p[i];
}
void gray2rgb(const double* p, double* out, std::size_t n) {
    std::size_t i = 0;
    for (; i+4 <= n; i += 4) {
        const auto a = _mm256_loadu_pd(p+i);
        _mm256_storeu_pd(out+3*i,_mm256_permute4x64_pd(a,_MM_SHUFFLE(1,0,0,0)));
        _mm256_storeu_pd(out+3*i+4,_mm256_permute4x64_pd(a,_MM_SHUFFLE(2,2,1,1)));
        _mm256_storeu_pd(out+3*i+8,_mm256_permute4x64_pd(a,_MM_SHUFFLE(3,3,3,2)));
    }
    for (; i < n; ++i) out[3*i] = out[3*i+1] = out[3*i+2] = p[i];
}
void gray2rgb(const std::uint8_t* p, std::uint8_t* out, std::size_t n) {
    std::size_t i = 0;
    for (; i+16 <= n; i += 16) {
        const auto a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p+i));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out+3*i),_mm_shuffle_epi8(a,_mm_setr_epi8(0,0,0,1,1,1,2,2,2,3,3,3,4,4,4,5)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out+3*i+16),_mm_shuffle_epi8(a,_mm_setr_epi8(5,5,6,6,6,7,7,7,8,8,8,9,9,9,10,10)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out+3*i+32),_mm_shuffle_epi8(a,_mm_setr_epi8(10,11,11,11,12,12,12,13,13,13,14,14,14,15,15,15)));
    }
    for (; i < n; ++i) out[3*i] = out[3*i+1] = out[3*i+2] = p[i];
}
void invert(const float* p, float* out, std::size_t n, bool signed_float) {
    std::size_t i = 0;
    if (signed_float) {
        const auto sign = _mm256_set1_ps(-0.0f);
        for (; i+8 <= n; i += 8)
            _mm256_storeu_ps(out+i,_mm256_xor_ps(_mm256_loadu_ps(p+i),sign));
        for (; i < n; ++i) out[i] = -p[i];
    } else {
        const auto one = _mm256_set1_ps(1.0f);
        for (; i+8 <= n; i += 8)
            _mm256_storeu_ps(out+i,_mm256_sub_ps(one,_mm256_loadu_ps(p+i)));
        for (; i < n; ++i) out[i] = 1.0f-p[i];
    }
}
void invert(const double* p, double* out, std::size_t n, bool signed_float) {
    std::size_t i = 0;
    if (signed_float) {
        const auto sign = _mm256_set1_pd(-0.0);
        for (; i+4 <= n; i += 4)
            _mm256_storeu_pd(out+i,_mm256_xor_pd(_mm256_loadu_pd(p+i),sign));
        for (; i < n; ++i) out[i] = -p[i];
    } else {
        const auto one = _mm256_set1_pd(1.0);
        for (; i+4 <= n; i += 4)
            _mm256_storeu_pd(out+i,_mm256_sub_pd(one,_mm256_loadu_pd(p+i)));
        for (; i < n; ++i) out[i] = 1.0-p[i];
    }
}
void invert(const std::uint8_t* p, std::uint8_t* out, std::size_t n, bool) {
    std::size_t i = 0;
    for (; i+32 <= n; i += 32) _mm256_storeu_si256(reinterpret_cast<__m256i*>(out+i),
        _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p+i)),_mm256_set1_epi8(-1)));
    for (; i < n; ++i) out[i] = std::uint8_t(255-p[i]);
}
bool uniform(const std::uint8_t* p, std::size_t n) {
    const auto value = _mm256_set1_epi8(static_cast<char>(p[0]));
    std::size_t i = 0;
    for (; i+32 <= n; i += 32)
        if (_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p+i)),value)) != -1) return false;
    for (; i < n; ++i) if (p[i] != p[0]) return false;
    return true;
}
void otsu_scores(const float* left, const float* right, const double* left_sum,
                 const double* right_sum, double* scores, std::size_t n) {
    std::size_t i = 0;
    for (; i+4 <= n; i += 4) {
        const auto l = _mm_loadu_ps(left+i), r = _mm_loadu_ps(right+i);
        const auto mean_l = _mm256_div_pd(_mm256_loadu_pd(left_sum+i),_mm256_cvtps_pd(l));
        const auto mean_r = _mm256_div_pd(_mm256_loadu_pd(right_sum+i),_mm256_cvtps_pd(r));
        const auto delta = _mm256_sub_pd(mean_l,mean_r);
        _mm256_storeu_pd(scores+i,_mm256_mul_pd(_mm256_cvtps_pd(_mm_mul_ps(l,r)),_mm256_mul_pd(delta,delta)));
    }
    for (; i < n; ++i) {
        const double delta = left_sum[i]/left[i]-right_sum[i]/right[i];
        scores[i] = double(left[i]*right[i])*(delta*delta);
    }
}
void gray(const std::uint8_t* p, double* out, std::size_t n) {
    std::size_t i = 0;
    const auto red = _mm_setr_epi8(0,3,6,9,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
    const auto green = _mm_setr_epi8(1,4,7,10,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
    const auto blue = _mm_setr_epi8(2,5,8,11,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
    constexpr double scale = 1.0/255.0;
    // Six remaining pixels ensure that the 16-byte load stays in bounds.
    for (; i+6 <= n; i += 4) {
        const auto packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p+3*i));
        const auto r = _mm256_cvtepi32_pd(_mm_cvtepu8_epi32(_mm_shuffle_epi8(packed,red)));
        const auto g = _mm256_cvtepi32_pd(_mm_cvtepu8_epi32(_mm_shuffle_epi8(packed,green)));
        const auto b = _mm256_cvtepi32_pd(_mm_cvtepu8_epi32(_mm_shuffle_epi8(packed,blue)));
        _mm256_storeu_pd(out+i,_mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(r,_mm256_set1_pd(0.2125*scale)),
            _mm256_mul_pd(g,_mm256_set1_pd(0.7154*scale))),_mm256_mul_pd(b,_mm256_set1_pd(0.0721*scale))));
    }
    for (; i < n; ++i) out[i] = double(p[3*i])*(0.2125*scale)+double(p[3*i+1])*(0.7154*scale)+double(p[3*i+2])*(0.0721*scale);
}
static inline void gray8(const float* p, float* out) {
    const auto a = _mm256_loadu_ps(p), b = _mm256_loadu_ps(p+8), c = _mm256_loadu_ps(p+16);
    // Each lane sees all three channels across a, b, c. Select first, then restore pixel order.
    const auto red = _mm256_permutevar8x32_ps(_mm256_blend_ps(_mm256_blend_ps(a,b,0x92),c,0x24),
        _mm256_setr_epi32(0,3,6,1,4,7,2,5));
    const auto green = _mm256_permutevar8x32_ps(_mm256_blend_ps(_mm256_blend_ps(a,b,0x24),c,0x49),
        _mm256_setr_epi32(1,4,7,2,5,0,3,6));
    const auto blue = _mm256_permutevar8x32_ps(_mm256_blend_ps(_mm256_blend_ps(a,b,0x49),c,0x92),
        _mm256_setr_epi32(2,5,0,3,6,1,4,7));
    _mm256_storeu_ps(out, _mm256_add_ps(_mm256_add_ps(
        _mm256_mul_ps(red,_mm256_set1_ps(0.2125f)), _mm256_mul_ps(green,_mm256_set1_ps(0.7154f))),
        _mm256_mul_ps(blue,_mm256_set1_ps(0.0721f))));
}
void gray(const float* p, float* out, std::size_t n) {
    std::size_t i = 0;
    for (; i+8 <= n; i += 8) gray8(p+3*i,out+i);
    for (; i < n; ++i) out[i] = p[3*i]*0.2125f+p[3*i+1]*0.7154f+p[3*i+2]*0.0721f;
}
void dense_gray(const float* p, float* out, std::size_t n) {
    const auto last = n-8;
    for (std::size_t i = 0; i < last; i += 8) gray8(p+3*i,out+i);
    gray8(p+3*last,out+last);
}
void gray(const double* p, double* out, std::size_t n) {
    std::size_t i = 0;
    for (; i+4 <= n; i += 4) {
        const auto a = _mm256_loadu_pd(p+3*i), v = _mm256_loadu_pd(p+3*i+4), c = _mm256_loadu_pd(p+3*i+8);
        const auto r = _mm256_blend_pd(_mm256_blend_pd(_mm256_permute4x64_pd(a,_MM_SHUFFLE(0,0,3,0)),
            _mm256_permute4x64_pd(v,_MM_SHUFFLE(0,2,0,0)),0x4),_mm256_permute4x64_pd(c,_MM_SHUFFLE(1,0,0,0)),0x8);
        const auto g = _mm256_blend_pd(_mm256_blend_pd(_mm256_permute4x64_pd(a,_MM_SHUFFLE(0,0,0,1)),
            _mm256_permute4x64_pd(v,_MM_SHUFFLE(0,3,0,0)),0x6),_mm256_permute4x64_pd(c,_MM_SHUFFLE(2,0,0,0)),0x8);
        const auto b = _mm256_blend_pd(_mm256_blend_pd(_mm256_permute4x64_pd(a,_MM_SHUFFLE(0,0,0,2)),
            _mm256_permute4x64_pd(v,_MM_SHUFFLE(0,0,1,0)),0x2),_mm256_permute4x64_pd(c,_MM_SHUFFLE(3,0,0,0)),0xc);
        _mm256_storeu_pd(out+i, _mm256_add_pd(_mm256_add_pd(
            _mm256_mul_pd(r,_mm256_set1_pd(0.2125)), _mm256_mul_pd(g,_mm256_set1_pd(0.7154))),
            _mm256_mul_pd(b,_mm256_set1_pd(0.0721))));
    }
    for (; i < n; ++i) out[i] = p[3*i]*0.2125+p[3*i+1]*0.7154+p[3*i+2]*0.0721;
}
namespace {
__m256d load4(const double* p) { return _mm256_loadu_pd(p); }
__m256d load4(const float* p) { return _mm256_cvtps_pd(_mm_loadu_ps(p)); }
__m256d load4(const std::uint8_t* p) {
    std::uint32_t bytes;
    std::memcpy(&bytes,p,sizeof(bytes));
    return _mm256_cvtepi32_pd(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(static_cast<int>(bytes))));
}
void store4(double* p, __m256d v) { _mm256_storeu_pd(p,v); }
void store4(float* p, __m256d v) { _mm_storeu_ps(p,_mm256_cvtpd_ps(v)); }
template<class Sources, class Output>
void convolve_impl(Sources sources, Output* out, std::size_t n,
                   const double* kernel, std::size_t taps, bool symmetric) {
    const auto middle = taps/2;
    const auto vector_rows = [&](auto symmetry) {
        constexpr bool Symmetric = decltype(symmetry)::value;
        const auto end = Symmetric ? middle : taps;
        std::size_t x = 0;
        if constexpr (Symmetric && (std::is_same_v<Sources,const float* const*> ||
                                    std::is_same_v<Sources,const double* const*>)) {
            if (taps == 9 && n >= 16) {
                const auto w0 = _mm256_set1_pd(kernel[0]), w1 = _mm256_set1_pd(kernel[1]);
                const auto w2 = _mm256_set1_pd(kernel[2]), w3 = _mm256_set1_pd(kernel[3]);
                const auto wc = _mm256_set1_pd(kernel[4]);
                // Keep the initial +0 and outer-to-inner pair order in each independent sum.
                const auto center = [&](std::size_t i) {
                    return _mm256_add_pd(_mm256_setzero_pd(),_mm256_mul_pd(load4(sources[4]+i),wc));
                };
                for (; x+16 <= n; x += 16) {
                    auto a = center(x), b = center(x+4), c = center(x+8), d = center(x+12);
                    const auto add_pair = [&](std::size_t k, __m256d weight) {
                        const auto* left = sources[k]+x;
                        const auto* right = sources[8-k]+x;
                        const auto term = [&](std::size_t i) {
                            return _mm256_mul_pd(_mm256_add_pd(load4(left+i),load4(right+i)),weight);
                        };
                        a = _mm256_add_pd(a,term(0));
                        b = _mm256_add_pd(b,term(4));
                        c = _mm256_add_pd(c,term(8));
                        d = _mm256_add_pd(d,term(12));
                    };
                    add_pair(0,w0); add_pair(1,w1); add_pair(2,w2); add_pair(3,w3);
                    // Register allocation can reverse which NaN payload wins.
                    // Leave this block and the remainder to the original loop.
                    const auto unordered = _mm256_or_pd(_mm256_cmp_pd(a,b,_CMP_UNORD_Q),
                                                        _mm256_cmp_pd(c,d,_CMP_UNORD_Q));
                    if (_mm256_movemask_pd(unordered)) break;
                    store4(out+x,a); store4(out+x+4,b); store4(out+x+8,c); store4(out+x+12,d);
                }
            }
        }
        for (; x+8 <= n; x += 8) {
            auto a = _mm256_setzero_pd(), b = _mm256_setzero_pd();
            if constexpr (Symmetric) {
                const auto weight = _mm256_set1_pd(kernel[middle]);
                a = _mm256_add_pd(a,_mm256_mul_pd(load4(sources[middle]+x),weight));
                b = _mm256_add_pd(b,_mm256_mul_pd(load4(sources[middle]+x+4),weight));
            }
            for (std::size_t k = 0; k < end; ++k) {
                const auto weight = _mm256_set1_pd(kernel[k]);
                auto first = load4(sources[k]+x), second = load4(sources[k]+x+4);
                if constexpr (Symmetric) {
                    const auto* mirror = sources[taps-1-k]+x;
                    first = _mm256_add_pd(first,load4(mirror));
                    second = _mm256_add_pd(second,load4(mirror+4));
                }
                a = _mm256_add_pd(a,_mm256_mul_pd(first,weight));
                b = _mm256_add_pd(b,_mm256_mul_pd(second,weight));
            }
            store4(out+x,a); store4(out+x+4,b);
        }
        return x;
    };
    std::size_t x = 0;
    if (n >= 8) {
        x = symmetric ? vector_rows(std::true_type{}) : vector_rows(std::false_type{});
    }
    for (; x < n; ++x) {
        double sum = 0;
        for (std::size_t k = 0; k < taps; ++k) sum += double(sources[k][x])*kernel[k];
        out[x] = Output(sum);
    }
}

template<class Input, class Output>
void convolve_auto(const Input* const* sources, Output* out, std::size_t n,
                   const double* kernel, std::size_t taps) {
    const auto middle = taps/2;
    bool symmetric = n >= 8 && taps%2 != 0 &&
        std::equal(kernel,kernel+middle,std::make_reverse_iterator(kernel+taps));
    if constexpr (std::is_same_v<Input,double>) {
        if (symmetric) {
            const std::size_t vec_n = n-(n%8);
            for (std::size_t k = 0; k < taps; ++k) {
                if (!gaussian_fold_safe(sources[k],vec_n)) {
                    symmetric = false;
                    break;
                }
            }
        }
    }
    convolve_impl(sources,out,n,kernel,taps,symmetric);
}

template<class Input, class Output>
void convolve_scaled(const Input* const* sources, Output* out, std::size_t n,
                     const double* kernel, std::size_t taps, double scale) {
    if (scale == 1.0) {
        convolve_auto(sources,out,n,kernel,taps);
        return;
    }
    std::vector<double> scaled(taps);
    std::transform(kernel,kernel+taps,scaled.begin(),[scale](double v) { return v*scale; });
    convolve_auto(sources,out,n,scaled.data(),taps);
}
}
void convolve(const double* const* p, double* out, std::size_t n, const double* k, std::size_t taps, double scale) { convolve_scaled(p,out,n,k,taps,scale); }
void convolve(const float* const* p, float* out, std::size_t n, const double* k, std::size_t taps, double scale) { convolve_scaled(p,out,n,k,taps,scale); }
void convolve(const std::uint8_t* const* p, double* out, std::size_t n, const double* k, std::size_t taps, double scale) { convolve_scaled(p,out,n,k,taps,scale); }
void convolve_known(const double* const* p, double* out, std::size_t n, const double* k, std::size_t taps, bool symmetric) { convolve_impl(p,out,n,k,taps,symmetric); }
void convolve_known(const float* const* p, float* out, std::size_t n, const double* k, std::size_t taps, bool symmetric) { convolve_impl(p,out,n,k,taps,symmetric); }
void convolve_known(const std::uint8_t* const* p, double* out, std::size_t n, const double* k, std::size_t taps, bool symmetric) { convolve_impl(p,out,n,k,taps,symmetric); }

void convolve_padded(const float* row, float* out, std::size_t n, const double* kernel, std::size_t taps) {
    // Adjacent windows need no pointer table. Keep the SDK border's tap order.
    struct Windows {
        const float* start;
        const float* operator[](std::size_t k) const { return start+k; }
    };
    convolve_impl(Windows{row},out,n,kernel,taps,false);
}

namespace {
struct Gaussian8 {
    __m256d lo, hi;

    static Gaussian8 load(const double* p) { return {load4(p),load4(p+4)}; }

    void add(const double* left, Gaussian8 right, __m256d weight) {
        const auto a = _mm256_add_pd(load4(left),right.lo);
        const auto b = _mm256_add_pd(load4(left+4),right.hi);
        lo = _mm256_add_pd(lo,_mm256_mul_pd(a,weight));
        hi = _mm256_add_pd(hi,_mm256_mul_pd(b,weight));
    }
};

// Consume the entering row in registers as the outermost tap, retaining
// the widened values for the next windows. Classify on that same load.
struct GaussianRefill {
    // Adjacent windows can share both exception reductions.
    struct Row {
        const float* input;
        double* row;
    };
    Row first, second{};
    __m256i largest = _mm256_setzero_si256();
#ifdef _MSC_VER
    // MSVC can fold away an initial +0 in one unrolled loop but retain it
    // in another, even with /fp:strict. Replay on -0 in either pass's
    // input. Its bit pattern is the unique minimum signed 32-bit integer.
    __m128i lowest = _mm_setzero_si128();

    void observe(__m128 v) {
        lowest = _mm_min_epi32(lowest,_mm_castps_si128(v));
    }

    bool negative_zero() const {
        const auto zero = _mm_set1_epi32(std::numeric_limits<std::int32_t>::min());
        return _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(lowest,zero))) != 0;
    }
#endif

    Gaussian8 widen8(__m128 lo, __m128 hi, double* a, double* b) {
        const auto v = _mm256_set_m128(hi,lo);
        const auto bits = _mm256_and_si256(_mm256_castps_si256(v),_mm256_set1_epi32(0x7fffffff));
        largest = _mm256_max_epi32(largest,bits);
#ifdef _MSC_VER
        observe(lo);
        observe(hi);
#endif
        const Gaussian8 pair{_mm256_cvtps_pd(lo),_mm256_cvtps_pd(hi)};
        _mm256_store_pd(a,pair.lo);
        _mm256_store_pd(b,pair.hi);
        return pair;
    }

    Gaussian8 next(std::size_t x) {
        const auto v = _mm256_loadu_ps(first.input+x);
        return widen8(_mm256_castps256_ps128(v),_mm256_extractf128_ps(v,1),first.row+x,first.row+x+4);
    }

    // Classify the two entering rows together. Only keep the four columns
    // being folded live alongside the weights and the shared interior taps.
    Gaussian8 next_pair(std::size_t x) {
        return widen8(_mm_loadu_ps(first.input+x),_mm_loadu_ps(second.input+x),first.row+x,second.row+x);
    }

    bool finish(std::size_t x, std::size_t width) {
        const auto special = _mm256_cmpgt_epi32(largest,_mm256_set1_epi32(0x7f7fffff));
        if (_mm256_movemask_ps(_mm256_castsi256_ps(special))) return false;
        for (; x < width; ++x) {
            const auto widen = [&](const Row& src) {
                const auto v = src.input[x];
                if (!std::isfinite(v)) return false;
#ifdef _MSC_VER
                observe(_mm_set_ss(v));
#endif
                src.row[x] = v;
                return true;
            };
            if (!widen(first) || (second.input && !widen(second))) return false;
        }
#ifdef _MSC_VER
        if (negative_zero()) return false;
#endif
        return true;
    }
};

// The vertical pass still rounds to float. Re-widen that rounded value
// once for all of the shifted horizontal loads, including the borders.
void gaussian_store(double* out, __m256d v, [[maybe_unused]] GaussianRefill* refill) {
    const auto rounded = _mm256_cvtpd_ps(v);
#ifdef _MSC_VER
    refill->observe(rounded);
#endif
    _mm256_store_pd(out,_mm256_cvtps_pd(rounded));
}
void gaussian_store(float* out, __m256d v, GaussianRefill*) { store4(out,v); }

template<class Sources, class Output>
void gaussian_folded(Sources src, Output* out, std::size_t n, const double* kernel,
                     std::size_t r, GaussianRefill* refill = nullptr) {
    const auto wc = _mm256_set1_pd(kernel[r]), w0 = _mm256_set1_pd(kernel[0]);
    const auto* center = src[r];
    if constexpr (std::is_same_v<Output,float>) {
        // Columns of the rounded row: advancing four lanes turns the old
        // center and three right taps into the next four left taps. Each
        // shifted vector is loaded once, with no lane permutations.
        if (r == 4) {
            if (!n) return;
            const auto w1 = _mm256_set1_pd(kernel[1]), w2 = _mm256_set1_pd(kernel[2]);
            const auto w3 = _mm256_set1_pd(kernel[3]);
            auto l0 = load4(src[0]), l1 = load4(src[1]), l2 = load4(src[2]), l3 = load4(src[3]);
            auto mid = load4(center);
            const auto step = [&](std::size_t x) {
                auto sum = _mm256_add_pd(_mm256_setzero_pd(),_mm256_mul_pd(mid,wc));
                const auto next = load4(src[8]+x);
                sum = _mm256_add_pd(sum,_mm256_mul_pd(_mm256_add_pd(l0,next),w0));
                const auto r1 = load4(src[7]+x);
                sum = _mm256_add_pd(sum,_mm256_mul_pd(_mm256_add_pd(l1,r1),w1));
                const auto r2 = load4(src[6]+x);
                sum = _mm256_add_pd(sum,_mm256_mul_pd(_mm256_add_pd(l2,r2),w2));
                const auto r3 = load4(src[5]+x);
                sum = _mm256_add_pd(sum,_mm256_mul_pd(_mm256_add_pd(l3,r3),w3));
                store4(out+x,sum);
                l0 = mid; l1 = r3; l2 = r2; l3 = r1; mid = next;
            };
            for (std::size_t x = 0; x < n; x += 8) {
                step(x);
                step(x+4);
            }
            return;
        }
    }
    const auto start = [&](std::size_t x) {
        Gaussian8 sum{_mm256_add_pd(_mm256_setzero_pd(),_mm256_mul_pd(load4(center+x),wc)),
                      _mm256_add_pd(_mm256_setzero_pd(),_mm256_mul_pd(load4(center+x+4),wc))};
        if constexpr (std::is_same_v<Output,double>) sum.add(src[0]+x,refill->next(x),w0);
        else sum.add(src[0]+x,Gaussian8::load(src[2*r]+x),w0);
        return sum;
    };
    const auto add = [&](Gaussian8& sum, std::size_t x, std::size_t k, __m256d weight) {
        sum.add(src[k]+x,Gaussian8::load(src[2*r-k]+x),weight);
    };
    const auto store = [&](std::size_t x, Gaussian8 sum) {
        gaussian_store(out+x,sum.lo,refill);
        gaussian_store(out+x+4,sum.hi,refill);
    };
    const auto fixed = [&]<std::size_t... I>(std::index_sequence<I...>) {
        // start consumes the center and outer pair. Unroll the remaining
        // pairs outside-in across four independent chains, then two.
        const __m256d weights[] = {_mm256_set1_pd(kernel[I+1])...};
        std::size_t x = 0;
        for (; x+16 <= n; x += 16) {
            auto a = start(x), b = start(x+8);
            ((add(a,x,I+1,weights[I]),add(b,x+8,I+1,weights[I])),...);
            store(x,a);
            store(x+8,b);
        }
        if (x < n) {
            auto a = start(x);
            (add(a,x,I+1,weights[I]),...);
            store(x,a);
        }
    };
    if (r == 4) return fixed(std::make_index_sequence<3>{});
    if (r == 2) return fixed(std::make_index_sequence<1>{});
    if (r == 8) return fixed(std::make_index_sequence<7>{});
    for (std::size_t x = 0; x < n; x += 8) {
        auto a = start(x);
        for (std::size_t k = 1; k < r; ++k) add(a,x,k,_mm256_set1_pd(kernel[k]));
        store(x,a);
    }
}

// The two radius-four windows span rows 0..8 and 1..9. Once both sums
// have consumed a group, its rows 0 and 1 can hold the rounded results.
void gaussian_vertical_pair(double* const* src, std::size_t n, const double* kernel, GaussianRefill& refill) {
    const auto w0 = _mm256_set1_pd(kernel[0]), w1 = _mm256_set1_pd(kernel[1]);
    const auto w2 = _mm256_set1_pd(kernel[2]), w3 = _mm256_set1_pd(kernel[3]);
    const auto wc = _mm256_set1_pd(kernel[4]);
    const auto center = [&](const __m256d v) {
        return _mm256_add_pd(_mm256_setzero_pd(),_mm256_mul_pd(v,wc));
    };
    const auto add = [](__m256d sum, __m256d left, __m256d right, __m256d weight) {
        return _mm256_add_pd(sum,_mm256_mul_pd(_mm256_add_pd(left,right),weight));
    };
    const auto fold = [&](std::size_t x, __m256d row8, __m256d row9) {
        const auto row4 = load4(src[4]+x), row5 = load4(src[5]+x);
        auto a = center(row4), b = center(row5);
        a = add(a,load4(src[0]+x),row8,w0);
        const auto row1 = load4(src[1]+x);
        b = add(b,row1,row9,w0);
        const auto row7 = load4(src[7]+x);
        a = add(a,row1,row7,w1);
        const auto row2 = load4(src[2]+x);
        b = add(b,row2,row8,w1);
        const auto row6 = load4(src[6]+x);
        a = add(a,row2,row6,w2);
        const auto row3 = load4(src[3]+x);
        b = add(b,row3,row7,w2);
        a = add(a,row3,row5,w3);
        b = add(b,row4,row6,w3);
        gaussian_store(src[0]+x,a,&refill);
        gaussian_store(src[1]+x,b,&refill);
    };
    for (std::size_t x = 0; x < n; x += 4) {
        const auto rows = refill.next_pair(x);
        fold(x,rows.lo,rows.hi);
    }
}

template<class Sources, class Output>
void gaussian_ordered(Sources src, Output* out, std::size_t begin, std::size_t end,
                      const double* kernel, std::size_t taps, GaussianRefill* refill = nullptr) {
    const auto run = [&]<std::size_t... K>(std::index_sequence<K...>) {
        // Neither four-pixel nor scalar tails may fold symmetric taps.
        const auto ordered = [&](auto add) {
            if constexpr (sizeof...(K)) (add(K),...);
            else for (std::size_t k = 0; k < taps; ++k) add(k);
        };
        std::size_t x = begin;
        for (; x+4 <= end; x += 4) {
            auto value = _mm256_setzero_pd();
            ordered([&](std::size_t k) {
                value = _mm256_add_pd(value,_mm256_mul_pd(load4(src[k]+x),_mm256_set1_pd(kernel[k])));
            });
            gaussian_store(out+x,value,refill);
        }
        for (; x < end; ++x) {
            double sum = 0;
            ordered([&](std::size_t k) { sum += src[k][x]*kernel[k]; });
            const auto rounded = float(sum);
#ifdef _MSC_VER
            if constexpr (std::is_same_v<Output,double>) refill->observe(_mm_set_ss(rounded));
#endif
            out[x] = rounded;
        }
    };
    if (taps == 9) return run(std::make_index_sequence<9>{});
    if (taps == 5) return run(std::make_index_sequence<5>{});
    if (taps == 17) return run(std::make_index_sequence<17>{});
    run(std::index_sequence<>{});
}
} // namespace

bool gaussian_band(const float* image, float* result, std::size_t h, std::size_t w, std::size_t first,
                   std::size_t rows, const double* kernel, std::size_t r, Border border) {
    constexpr auto max_r = detail::gaussian_local_radius;
    constexpr std::size_t capacity = 264, cells = 9*capacity, band_rows = 64;
    constexpr std::size_t seam = 8, pair_pitch = capacity+seam;
    const auto taps = 2*r+1;
    const bool paired = r == 4;
    const auto slot_count = taps+paired;
    const auto groups = [](std::size_t n) { return n-n%8; };
    const auto pitch = groups(std::min(capacity,cells/taps));
    // Ten padded slots for pairs, or a dense ring and one padded output
    // for other radii. Reusing the retiring pair frees space for the seam.
    static_assert(cells+capacity+2*max_r <= 10*pair_pitch);
    alignas(64) double ring[10*pair_pitch], saved[band_rows][seam];
    double* slots[2*(2*max_r+1)];
    const auto vertical = [&](double** window) { return paired ? window[0] : ring+cells+max_r; };
    struct Columns {
        const double* base;
        const double* operator[](std::size_t k) const { return base+k; }
    };

    // Traverse neighboring strips while the same source and destination
    // pages are hot, rather than revisiting an entire frame per strip.
    const auto band = w <= pitch ? rows : band_rows;
    for (std::size_t begin = 0; begin < rows; begin += band) {
        const auto end = std::min(begin+band,rows);
        for (std::size_t start = 0;;) {
            // At radius four the overlap is exactly one vertical group.
            // Carry its rounded values; only widen and filter fresh columns.
            const auto skip = paired && start ? seam : 0;
            const auto width = std::min(w-start,pitch), fresh = width-skip;
            const auto full = groups(fresh), inside = groups(width-2*r);
            const bool last = width == w-start;
            auto* base = paired ? ring+r+skip : ring;
            for (std::size_t k = 0; k < slot_count; ++k)
                slots[k] = slots[k+slot_count] = base+k*(paired ? pair_pitch : pitch);
            const auto source = [&](std::size_t i) {
                const auto y = std::ptrdiff_t(first+i)-std::ptrdiff_t(r);
                const auto index = std::size_t(y) < h ? std::size_t(y) : detail::gaussian_boundary(y,h,border);
                return image+index*w+start+skip;
            };
            for (std::size_t k = 0; k < 2*r; ++k) {
                GaussianRefill refill{{source(begin+k),slots[k]}};
                for (std::size_t x = 0; x < full; x += 8) refill.next(x);
                if (!refill.finish(full,fresh)) return false;
            }
            const auto finish_row = [&](std::size_t i, double** window, GaussianRefill& refill) {
                auto* row = vertical(window);
                if (full != fresh) {
                    gaussian_ordered(window,row,full,fresh,kernel,taps,&refill);
#ifdef _MSC_VER
                    if (refill.negative_zero()) return false;
#endif
                }
                if (paired) {
                    row -= skip;
                    if (start) std::memcpy(row,saved[i-begin],sizeof(saved[0]));
                    if (!last) std::memcpy(saved[i-begin],row+inside,sizeof(saved[0]));
                }
                auto* dst = result+i*w+start;
                gaussian_folded(Columns{row},dst+r,inside,kernel,r);
                if (!start) {
                    for (std::size_t k = 0; k < r; ++k)
                        row[-1-std::ptrdiff_t(k)] = row[border == Border::nearest ? 0 : k];
                    gaussian_ordered(Columns{row-r},dst,0,r,kernel,taps);
                }
                if (last) {
                    for (std::size_t k = 0; k < r; ++k)
                        row[width+k] = row[width-1-(border == Border::nearest ? 0 : k)];
                    gaussian_ordered(Columns{row-r},dst,r+inside,width,kernel,taps);
                }
                return true;
            };
            std::size_t head = 0;
            auto i = begin;
            if (paired) {
                for (; i+1 < end; i += 2) {
                    auto* window = slots+head;
                    GaussianRefill refill{{source(i+8),window[8]},{source(i+9),window[9]}};
                    gaussian_vertical_pair(window,full,kernel,refill);
                    if (!refill.finish(full,fresh) || !finish_row(i,window,refill) ||
                        !finish_row(i+1,window+1,refill)) return false;
                    head += 2;
                    if (head == slot_count) head = 0;
                }
            }
            for (; i < end; ++i) {
                auto* window = slots+head;
                if (++head == slot_count) head = 0;
                GaussianRefill refill{{source(i+2*r),window[2*r]}};
                gaussian_folded(window,vertical(window),full,kernel,r,&refill);
                if (!refill.finish(full,fresh) || !finish_row(i,window,refill)) return false;
            }
            if (last) break;
            start += inside;
        }
    }
    return true;
}

namespace {
// Signed comparison words for two rows, four columns of each per 128-bit lane.
struct MaskRowPair {
    __m256i words;

    void store8(std::uint8_t* dst, std::size_t w) const {
        const auto bytes = _mm_packs_epi16(_mm256_castsi256_si128(words),_mm256_extracti128_si256(words,1));
        const auto rows = _mm_abs_epi8(_mm_shuffle_epi32(bytes,_MM_SHUFFLE(3,1,2,0)));
        _mm_storel_epi64(reinterpret_cast<__m128i*>(dst),rows);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(dst+w),_mm_srli_si128(rows,8));
    }

    void store16(std::uint8_t* dst, std::size_t w, MaskRowPair next) const {
        // Pack adjacent windows together, then gather the four dwords of each row.
        const auto bytes = _mm256_abs_epi8(_mm256_packs_epi16(words,next.words));
        const auto rows = _mm256_permutevar8x32_epi32(bytes,_mm256_setr_epi32(0,4,2,6,1,5,3,7));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst),_mm256_castsi256_si128(rows));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst+w),_mm256_extracti128_si256(rows,1));
    }
};

template<bool Dual = false, class Output, class Project>
std::size_t gradient_groups(const float* image, Output* result, std::size_t h, std::size_t w,
                            std::size_t first, std::size_t rows, double outer, double center, Project project,
                            EdgeMask other = {}) {
    constexpr bool preserve_payload = std::is_same_v<Output,float>;
    constexpr std::size_t count = Dual ? 2 : 1;
    struct Window { __m256 l, r; };
    struct Filter { __m256 q, k; Output* dst; };
    struct Tap { __m256 diff, weighted[count]; };
    struct Response { __m256 value[count]; };
    Filter filters[count]{{_mm256_set1_ps(float(outer)),_mm256_set1_ps(float(center)),result}};
    if constexpr (Dual)
        filters[1] = {_mm256_set1_ps(float(other.outer)),_mm256_set1_ps(float(other.center)),other.dst};

    // A horizontal difference is the center term of one derivative and
    // serves as a weighted outer term two rows apart. Keep both forms.
    const auto horizontal = [&](const Window& row) {
        Tap tap;
        tap.diff = _mm256_sub_ps(row.r,row.l);
        for (std::size_t f = 0; f < count; ++f)
            tap.weighted[f] = _mm256_mul_ps(tap.diff,filters[f].q);
        return tap;
    };
    const auto emit = [&](const Window& top, const Window& bot, const Tap& a, const Tap& b, const Tap& c, Output* dst) {
        const auto ly = _mm256_sub_ps(bot.l,top.l), ry = _mm256_sub_ps(bot.r,top.r);
        // In each lane, L[1,2] and R[1,2] are the four center columns.
        const auto center_y = _mm256_shuffle_ps(ly,ry,_MM_SHUFFLE(2,1,2,1));
        Response out;
        for (std::size_t f = 0; f < count; ++f) {
            const auto sum = [&](const __m256 l, const __m256 m, const __m256 r) {
                return _mm256_add_ps(_mm256_add_ps(l,_mm256_mul_ps(m,filters[f].k)),r);
            };
            const auto dx = sum(a.weighted[f],b.diff,c.weighted[f]);
            const auto q = filters[f].q;
            const auto dy = sum(_mm256_mul_ps(ly,q),center_y,_mm256_mul_ps(ry,q));
            const auto square = _mm256_add_ps(_mm256_mul_ps(dx,dx),_mm256_mul_ps(dy,dy));
            if constexpr (preserve_payload) {
                _mm256_storeu_ps(dst,project(square));
                out.value[f] = center_y;
            } else if constexpr (Dual) out.value[f] = project(square,f);
            else out.value[f] = project(square);
        }
        return out;
    };

    std::size_t i = 0;
    const auto groups = [&](auto count_rows) {
        constexpr auto n = decltype(count_rows)::value;
        for (; i+n <= rows; i += n) {
            const auto y = first+i;
            const auto* mid = image+y*w;
            const auto* top = y ? mid-w : mid;
            const auto* halo = mid+(y+n < h ? n : n-1)*w;
            auto* dst = result+i*w;
            auto unordered = _mm256_setzero_ps();
            const auto group = [&](std::size_t x, auto load, auto save) {
                auto a = load(top+x), b = load(mid+x);
                auto ax = horizontal(a), bx = horizontal(b);
                const auto pair = [&](std::size_t r) {
                    const auto c = load(mid+(r+1)*w+x);
                    const auto cx = horizontal(c);
                    const auto ac = emit(a,c,ax,bx,cx,dst+r*w+x);
                    const auto d = load((r+2 == n ? halo : mid+(r+2)*w)+x);
                    const auto dx = horizontal(d);
                    const auto bd = emit(b,d,bx,cx,dx,dst+(r+1)*w+x);
                    if constexpr (preserve_payload) {
                        // The center differences cover every sample, including both halos.
                        unordered = _mm256_or_ps(unordered,_mm256_cmp_ps(ac.value[0],bd.value[0],_CMP_UNORD_Q));
                    } else {
                        for (std::size_t f = 0; f < count; ++f)
                            save(f,r/2,MaskRowPair{_mm256_packs_epi32(_mm256_castps_si256(ac.value[f]),
                                                                        _mm256_castps_si256(bd.value[f]))});
                    }
                    a = c; b = d; ax = cx; bx = dx;
                };
                pair(0);
                if constexpr (n >= 4) pair(2);
                if constexpr (n == 8) { pair(4); pair(6); }
            };
            const auto single = [&](std::size_t x, auto load) {
                if constexpr (preserve_payload) group(x,load,nullptr);
                else group(x,load,[&](std::size_t f, std::size_t j, MaskRowPair mask) {
                    mask.store8(filters[f].dst+(i+2*j)*w+x,w);
                });
            };
            single(0,[](const float* p) {
                const auto c = _mm256_loadu_ps(p);
                return Window{_mm256_permutevar8x32_ps(c,_mm256_setr_epi32(0,0,1,2,3,4,5,6)),_mm256_loadu_ps(p+1)};
            });
            const auto interior = [](const float* p) {
                return Window{_mm256_loadu_ps(p-1),_mm256_loadu_ps(p+1)};
            };
            std::size_t x = 8;
            if constexpr (!preserve_payload) {
                for (; x+16 < w; x += 16) {
                    MaskRowPair left[count][n/2];
                    group(x,interior,[&](std::size_t f, std::size_t j, MaskRowPair mask) { left[f][j] = mask; });
                    // Pack and retire each pair as soon as its right half is ready.
                    group(x+8,interior,[&](std::size_t f, std::size_t j, MaskRowPair mask) {
                        left[f][j].store16(filters[f].dst+(i+2*j)*w+x,w,mask);
                    });
                }
            }
            for (; x < w-8; x += 8) single(x,interior);
            // Overlap the last vector rather than read a partial window.
            single(w-8,[](const float* p) {
                const auto c = _mm256_loadu_ps(p);
                return Window{_mm256_loadu_ps(p-1),_mm256_permutevar8x32_ps(c,_mm256_setr_epi32(1,2,3,4,5,6,7,7))};
            });
            // Recompute from this group with the SDK's original scalar border
            // and SIMD interior to preserve its NaN payload selection.
            if constexpr (preserve_payload)
                if (_mm256_movemask_ps(unordered)) return false;
        }
        return true;
    };
    // Eight single-mask outputs need just ten source rows instead of
    // twelve. With two filters, use the registers for their independent taps.
    if constexpr (!preserve_payload && !Dual) groups(std::integral_constant<std::size_t,8>{});
    if constexpr (!Dual)
        if (!groups(std::integral_constant<std::size_t,4>{})) return i;
    if (i+2 <= rows) groups(std::integral_constant<std::size_t,2>{});
    return i;
}

void edge_greater4(std::uint8_t* out, __m256d value, double threshold) {
    const auto cmp = _mm256_cmp_pd(value,_mm256_set1_pd(threshold),_CMP_GT_OQ);
    const auto bits = static_cast<std::uint32_t>(_mm256_movemask_pd(cmp));
    // Four copies spaced seven bits apart place lane i in bit 8*i.
    const std::uint32_t bytes = (bits * 0x204081u) & 0x01010101u;
    std::memcpy(out,&bytes,sizeof(bytes));
}

// For a strict comparison, round the parameter *down* to the float grid.
// Truncate before conversion so the cutoff itself raises no rounding flags.
// A nonzero magnitude is at least sqrt(denorm_min)/sqrt(2), hence normal.
float magnitude_cutoff(double t) {
    if (!std::isfinite(t)) return static_cast<float>(t);
    if (t < 0) return -1;
    if (t < std::numeric_limits<float>::min()) return 0;
    if (t >= std::numeric_limits<float>::max()) return std::numeric_limits<float>::max();
    constexpr auto low = (std::uint64_t{1} << 29)-1;
    return static_cast<float>(std::bit_cast<double>(std::bit_cast<std::uint64_t>(t) & ~low));
}

// Pull the strict comparison back through the two separately rounded
// operations, not through an unrounded RMS. For a positive normal cutoff,
// the next binary32 rounding boundary is halfway to its successor. Neither
// inverse boundary can tie a float: a midpoint has 25 significant bits and
// the (odd) significand of float(sqrt(2)) has 24. Both products are exact
// in binary64, including when the final square is subnormal in binary32.
float squared_cutoff(double threshold) {
    const auto t = magnitude_cutoff(threshold);
    if (!std::isfinite(t) || t <= 0) return t;
    const auto midpoint = [](double v) {
        constexpr auto half = std::uint64_t{1} << 28;
        const auto floor = std::bit_cast<std::uint64_t>(v) & ~(2*half-1);
        return std::bit_cast<double>(floor | half);
    };
    const double root = midpoint(midpoint(t) * float(std::sqrt(2.0)));
    const double square = root * root;
    if (square < std::numeric_limits<float>::min())
        return std::bit_cast<float>(static_cast<std::uint32_t>(square * 0x1p149));
    return magnitude_cutoff(square);
}

void edge_greater8(std::uint8_t* out, __m256 value, __m256 cutoff) {
    const auto mask = _mm256_castps_si256(_mm256_cmp_ps(value,cutoff,_CMP_GT_OQ));
    const auto words = _mm_packs_epi32(_mm256_castsi256_si128(mask),_mm256_extracti128_si256(mask,1));
    const auto bytes = _mm_sub_epi8(_mm_setzero_si128(),_mm_packs_epi16(words,words));
    _mm_storel_epi64(reinterpret_cast<__m128i*>(out),bytes);
}

// Interior pixels only. Keep the six unweighted differences live for both
// filters. Each still has its own tap order, rounded RMS and strict comparison.
template<bool paired = false, class Output>
std::size_t edges_float(const float* t, const float* m, const float* b, Output* out, std::size_t x,
                        std::size_t end, double outer, double center, int axis, double threshold = 0,
                        EdgeMask other = {}) {
    if (x+8 > end) return x;
    constexpr bool compare = std::is_same_v<Output,std::uint8_t>;
    const auto q = _mm256_set1_ps(float(outer)), k = _mm256_set1_ps(float(center));
    const auto q2 = _mm256_set1_ps(float(other.outer)), k2 = _mm256_set1_ps(float(other.center));
    const auto cutoff = _mm256_set1_ps(compare ? magnitude_cutoff(threshold) : 0);
    const auto cutoff2 = _mm256_set1_ps(paired ? magnitude_cutoff(other.threshold) : 0);
    const auto divisor = _mm256_set1_ps(axis == -1 ? float(std::sqrt(2.0)) : 1.0f);
    for (; x+8 <= end; x += 8) {
        const auto tl = _mm256_loadu_ps(t+x-1), tr = _mm256_loadu_ps(t+x+1);
        const auto bl = _mm256_loadu_ps(b+x-1), br = _mm256_loadu_ps(b+x+1);
        const auto tx = _mm256_sub_ps(tr,tl), bx = _mm256_sub_ps(br,bl);
        const auto mx = _mm256_sub_ps(_mm256_loadu_ps(m+x+1),_mm256_loadu_ps(m+x-1));
        const auto ly = _mm256_sub_ps(bl,tl), ry = _mm256_sub_ps(br,tr);
        const auto my = _mm256_sub_ps(_mm256_loadu_ps(b+x),_mm256_loadu_ps(t+x));
        const auto value = [&](__m256 a, __m256 c) {
            const auto weighted = [=](__m256 u, __m256 v, __m256 z) {
                return _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(u,a),_mm256_mul_ps(v,c)),_mm256_mul_ps(z,a));
            };
            const auto dx = weighted(tx,mx,bx), dy = weighted(ly,my,ry);
            return axis == 0 ? dy : axis == 1 ? dx :
                _mm256_div_ps(_mm256_sqrt_ps(_mm256_add_ps(_mm256_mul_ps(dx,dx),_mm256_mul_ps(dy,dy))),divisor);
        };
        if constexpr (!compare) _mm256_storeu_ps(out+x,value(q,k));
        else {
            edge_greater8(out+x,value(q,k),cutoff);
            if constexpr (paired) edge_greater8(other.dst+x,value(q2,k2),cutoff2);
        }
    }
    return x;
}
__m256d edge_load(const double* p) { return load4(p); }
__m256d edge_load(const std::uint8_t* p) { return load4(p); }
template<bool paired = false, class T, class Output>
std::size_t edges_double(const T* t, const T* m, const T* b, Output* out, std::size_t x,
                         std::size_t end, double outer, double center, int axis, double threshold = 0,
                         EdgeMask other = {}) {
    const auto q = _mm256_set1_pd(outer), k = _mm256_set1_pd(center);
    const auto q2 = _mm256_set1_pd(other.outer), k2 = _mm256_set1_pd(other.center);
    for (; x+4 <= end; x += 4) {
        const auto tl = edge_load(t+x-1), tr = edge_load(t+x+1);
        const auto bl = edge_load(b+x-1), br = edge_load(b+x+1);
        const auto tx = _mm256_sub_pd(tr,tl), bx = _mm256_sub_pd(br,bl);
        const auto mx = _mm256_sub_pd(edge_load(m+x+1),edge_load(m+x-1));
        const auto ly = _mm256_sub_pd(bl,tl), ry = _mm256_sub_pd(br,tr);
        const auto my = _mm256_sub_pd(edge_load(b+x),edge_load(t+x));
        const auto value = [&](__m256d a, __m256d c) {
            const auto weighted = [=](__m256d u, __m256d v, __m256d z) {
                return _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(u,a),_mm256_mul_pd(v,c)),_mm256_mul_pd(z,a));
            };
            const auto dx = weighted(tx,mx,bx), dy = weighted(ly,my,ry);
            constexpr double scale = std::is_same_v<T,std::uint8_t> ? 255.0 : 1.0;
            return axis == 0 ? _mm256_div_pd(dy,_mm256_set1_pd(scale)) :
                axis == 1 ? _mm256_div_pd(dx,_mm256_set1_pd(scale)) :
                _mm256_div_pd(_mm256_sqrt_pd(_mm256_add_pd(_mm256_mul_pd(dx,dx),_mm256_mul_pd(dy,dy))),_mm256_set1_pd(std::sqrt(2.0)*scale));
        };
        if constexpr (std::is_same_v<Output,double>) _mm256_storeu_pd(out+x,value(q,k));
        else {
            edge_greater4(out+x,value(q,k),threshold);
            if constexpr (paired) edge_greater4(other.dst+x,value(q2,k2),other.threshold);
        }
    }
    return x;
}
}
std::size_t gradient_pairs(const float* image, float* result, std::size_t h, std::size_t w,
                           std::size_t first, std::size_t rows, double outer, double center) {
    const auto divisor = _mm256_set1_ps(float(std::sqrt(2.0)));
    return gradient_groups(image,result,h,w,first,rows,outer,center,[=](__m256 square) {
        return _mm256_div_ps(_mm256_sqrt_ps(square),divisor);
    });
}

std::size_t gradient_mask_pairs(const float* image, std::size_t h, std::size_t w,
                                std::size_t first, std::size_t rows, EdgeMask mask) {
    const auto cutoff = _mm256_set1_ps(squared_cutoff(mask.threshold));
    return gradient_groups(image,mask.dst,h,w,first,rows,mask.outer,mask.center,
                           [=](__m256 square) { return _mm256_cmp_ps(square,cutoff,_CMP_GT_OQ); });
}

std::size_t gradient_mask_pairs(const float* image, std::size_t h, std::size_t w,
                                std::size_t first, std::size_t rows, EdgeMask a, EdgeMask b) {
    const __m256 cutoff[]{_mm256_set1_ps(squared_cutoff(a.threshold)),_mm256_set1_ps(squared_cutoff(b.threshold))};
    return gradient_groups<true>(image,a.dst,h,w,first,rows,a.outer,a.center,
        [&](const __m256 square, std::size_t f) { return _mm256_cmp_ps(square,cutoff[f],_CMP_GT_OQ); },b);
}

std::size_t gradient(const float* t, const float* m, const float* b, float* out, std::size_t w, double outer, double center, int axis) { return edges_float(t,m,b,out,1,w-1,outer,center,axis); }
std::size_t gradient(const double* t, const double* m, const double* b, double* out, std::size_t w, double outer, double center, int axis) { return edges_double(t,m,b,out,1,w-1,outer,center,axis); }
std::size_t gradient(const std::uint8_t* t, const std::uint8_t* m, const std::uint8_t* b, double* out, std::size_t w, double outer, double center, int axis) { return edges_double(t,m,b,out,1,w-1,outer,center,axis); }
std::size_t gradient_greater(const float* t, const float* m, const float* b, std::size_t first,
                             std::size_t last, EdgeMask a, EdgeMask second) {
    if (second.dst) return edges_float<true>(t,m,b,a.dst,first,last,a.outer,a.center,-1,a.threshold,second);
    return edges_float(t,m,b,a.dst,first,last,a.outer,a.center,-1,a.threshold);
}
std::size_t gradient_greater(const double* t, const double* m, const double* b, std::size_t first,
                             std::size_t last, EdgeMask a, EdgeMask second) {
    if (second.dst) return edges_double<true>(t,m,b,a.dst,first,last,a.outer,a.center,-1,a.threshold,second);
    return edges_double(t,m,b,a.dst,first,last,a.outer,a.center,-1,a.threshold);
}
namespace {
template<class T> double sum_impl(const T* p, std::size_t n) {
    auto a = _mm256_setzero_pd(), b = _mm256_setzero_pd();
    std::size_t i = 0;
    for (; i+8 <= n; i += 8) { a = _mm256_add_pd(a,load4(p+i)); b = _mm256_add_pd(b,load4(p+i+4)); }
    double lanes[4];
    _mm256_storeu_pd(lanes,_mm256_add_pd(a,b));
    double total = (lanes[0]+lanes[1])+(lanes[2]+lanes[3]);
    for (; i < n; ++i) total += double(p[i]);
    return total;
}
}
double sum(const float* p, std::size_t n) { return sum_impl(p,n); }
double sum(const double* p, std::size_t n) { return sum_impl(p,n); }
double sum(const std::uint8_t* p, std::size_t n) { return sum_impl(p,n); }
namespace {
// Float operations round at the same expression boundaries as NumPy ufuncs.
__m256d round_for_float(__m256d value, float) { return _mm256_cvtps_pd(_mm256_cvtpd_ps(value)); }
__m256d round_for_float(__m256d value, double) { return value; }
template<class T> bool exposure_impl(const T* p, T* out, std::size_t n, int transform,
                                      double parameter, double gain, bool inverse) {
    bool negative = false;
    const auto one = _mm256_set1_pd(1);
    const auto gain_vector = _mm256_set1_pd(double(T(gain)));
    const auto parameter_vector = _mm256_set1_pd(double(T(parameter)));
    auto rounded = [](auto value) { return round_for_float(value,T{}); };
    std::size_t i = 0;
    for (; i+4 <= n; i += 4) {
        const auto value = load4(p+i);
        negative = negative || _mm256_movemask_pd(_mm256_cmp_pd(value,_mm256_setzero_pd(),_CMP_LT_OQ)) != 0;
        __m256d corrected;
        if (transform == 0) {
            // Special values use pow so e.g. NaN**0 and signed zero agree.
            const auto regular = _mm256_and_pd(_mm256_cmp_pd(value,_mm256_setzero_pd(),_CMP_GT_OQ),
                                               _mm256_cmp_pd(value,_mm256_set1_pd(INFINITY),_CMP_LT_OQ));
            if (_mm256_movemask_pd(regular) == 15) {
                corrected = rounded(math::exp2_4(_mm256_mul_pd(math::log2_4(value),parameter_vector)));
            } else {
                double lanes[4]; _mm256_storeu_pd(lanes,value);
                for (auto& v : lanes) v = double(std::pow(T(v),T(parameter)));
                corrected = _mm256_loadu_pd(lanes);
            }
            corrected = rounded(_mm256_mul_pd(corrected,gain_vector));
        } else if (transform == 1) {
            corrected = inverse ? rounded(_mm256_sub_pd(rounded(math::exp2_4(value)),one))
                                : rounded(math::log2_4(rounded(_mm256_add_pd(one,value))));
            corrected = rounded(_mm256_mul_pd(corrected,gain_vector));
        } else {
            const auto exponent = rounded(_mm256_mul_pd(gain_vector,rounded(_mm256_sub_pd(parameter_vector,value))));
            corrected = rounded(_mm256_div_pd(one,rounded(_mm256_add_pd(one,rounded(math::exp4(exponent))))));
            if (inverse) corrected = rounded(_mm256_sub_pd(one,corrected));
        }
        store4(out+i,corrected);
    }
    for (; i < n; ++i) {
        negative = negative || p[i] < T(0);
        if (transform == 0) out[i] = T(std::pow(p[i],T(parameter)))*T(gain);
        else if (transform == 1) out[i] = T(inverse ? T(std::pow(T(2),p[i])-T(1)) : std::log2(T(1)+p[i]))*T(gain);
        else {
            const T exponent = T(gain)*T(T(parameter)-p[i]);
            const T corrected = T(1)/T(T(1)+std::exp(exponent));
            out[i] = inverse ? T(1)-corrected : corrected;
        }
    }
    return negative;
}
}
bool exposure(const float* p, float* out, std::size_t n, int kind, double parameter, double gain, bool inverse) {
    if (kind != 2) return exposure_impl(p,out,n,kind,parameter,gain,inverse);
    bool negative = false;
    const auto one = _mm256_set1_ps(1);
    std::size_t i = 0;
    for (; i+8 <= n; i += 8) {
        const auto value = _mm256_loadu_ps(p+i);
        negative = negative || _mm256_movemask_ps(_mm256_cmp_ps(value,_mm256_setzero_ps(),_CMP_LT_OQ)) != 0;
        const auto exponent = _mm256_mul_ps(_mm256_set1_ps(float(gain)),_mm256_sub_ps(_mm256_set1_ps(float(parameter)),value));
        auto corrected = _mm256_div_ps(one,_mm256_add_ps(one,math::exp8(exponent)));
        if (inverse) corrected = _mm256_sub_ps(one,corrected);
        _mm256_storeu_ps(out+i,corrected);
    }
    const bool tail_negative = exposure_impl(p+i,out+i,n-i,kind,parameter,gain,inverse);
    return negative || tail_negative;
}
bool exposure(const double* p, double* out, std::size_t n, int kind, double parameter, double gain, bool inverse) {
    return exposure_impl(p,out,n,kind,parameter,gain,inverse);
}
namespace {
void bounds_double(const double* p, std::size_t n, double& low, double& high) {
    const double inf = std::numeric_limits<double>::infinity();
    auto l = _mm256_set1_pd(inf), h = _mm256_set1_pd(-inf);
    auto unord = _mm256_setzero_pd();
    std::size_t i = 0;
    for (; i+4 <= n; i += 4) {
        const auto a = _mm256_loadu_pd(p+i);
        unord = _mm256_or_pd(unord,_mm256_cmp_pd(a,a,_CMP_UNORD_Q));
        l = _mm256_min_pd(a,l); h = _mm256_max_pd(a,h);
    }
    alignas(32) double lows[4], highs[4];
    _mm256_store_pd(lows,l); _mm256_store_pd(highs,h);
    low = *std::min_element(lows,lows+4); high = *std::max_element(highs,highs+4);
    bool nan = _mm256_movemask_pd(unord) != 0;
    for (; i < n; ++i) {
        nan = nan || std::isnan(p[i]);
        low = std::min(low,p[i]); high = std::max(high,p[i]);
    }
    if (nan) low = high = std::numeric_limits<double>::quiet_NaN();
}
void bounds_float(const float* p, std::size_t n, double& low, double& high) {
    const float inf = std::numeric_limits<float>::infinity();
    auto l = _mm256_set1_ps(inf), h = _mm256_set1_ps(-inf);
    auto unord = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i+8 <= n; i += 8) {
        const auto a = _mm256_loadu_ps(p+i);
        unord = _mm256_or_ps(unord,_mm256_cmp_ps(a,a,_CMP_UNORD_Q));
        l = _mm256_min_ps(a,l); h = _mm256_max_ps(a,h);
    }
    alignas(32) float lows[8], highs[8];
    _mm256_store_ps(lows,l); _mm256_store_ps(highs,h);
    float f_low = *std::min_element(lows,lows+8);
    float f_high = *std::max_element(highs,highs+8);
    bool nan = _mm256_movemask_ps(unord) != 0;
    for (; i < n; ++i) {
        nan = nan || std::isnan(p[i]);
        f_low = std::min(f_low,p[i]); f_high = std::max(f_high,p[i]);
    }
    if (nan) low = high = std::numeric_limits<double>::quiet_NaN();
    else { low = double(f_low); high = double(f_high); }
}
void bounds_u8(const std::uint8_t* p, std::size_t n, double& low, double& high) {
    if (n == 0) {
        low = std::numeric_limits<double>::infinity();
        high = -std::numeric_limits<double>::infinity();
        return;
    }
    std::uint8_t min_v = 255, max_v = 0;
    std::size_t i = 0;
    if (n >= 32) {
        auto lo = _mm256_set1_epi8(static_cast<char>(0xff));
        auto hi = _mm256_setzero_si256();
        for (; i+32 <= n; i += 32) {
            const auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p+i));
            lo = _mm256_min_epu8(lo,v);
            hi = _mm256_max_epu8(hi,v);
        }
        auto lo128 = _mm_min_epu8(_mm256_castsi256_si128(lo),_mm256_extracti128_si256(lo,1));
        auto hi128 = _mm_max_epu8(_mm256_castsi256_si128(hi),_mm256_extracti128_si256(hi,1));
        lo128 = _mm_min_epu8(lo128,_mm_srli_si128(lo128,8));
        hi128 = _mm_max_epu8(hi128,_mm_srli_si128(hi128,8));
        lo128 = _mm_min_epu8(lo128,_mm_srli_si128(lo128,4));
        hi128 = _mm_max_epu8(hi128,_mm_srli_si128(hi128,4));
        lo128 = _mm_min_epu8(lo128,_mm_srli_si128(lo128,2));
        hi128 = _mm_max_epu8(hi128,_mm_srli_si128(hi128,2));
        lo128 = _mm_min_epu8(lo128,_mm_srli_si128(lo128,1));
        hi128 = _mm_max_epu8(hi128,_mm_srli_si128(hi128,1));
        min_v = static_cast<std::uint8_t>(_mm_cvtsi128_si32(lo128)&0xff);
        max_v = static_cast<std::uint8_t>(_mm_cvtsi128_si32(hi128)&0xff);
    }
    for (; i < n; ++i) {
        min_v = std::min(min_v,p[i]);
        max_v = std::max(max_v,p[i]);
    }
    low = double(min_v);
    high = double(max_v);
}
template<class T> void rescale_double(const T* p, double* out, std::size_t n,
                                      double imin, double imax, double omin, double omax) {
    std::size_t i = 0;
    if (std::isnan(imin) || std::isnan(imax) || std::isnan(omin) || std::isnan(omax)) {
        std::fill(out,out+n,std::numeric_limits<double>::quiet_NaN()); return;
    }
    const auto lo = _mm256_set1_pd(imin), hi = _mm256_set1_pd(imax);
    const auto outlo = _mm256_set1_pd(omin), outhi = _mm256_set1_pd(omax);
    for (; i+4 <= n; i += 4) {
        const auto original = load4(p+i);
        auto value = _mm256_min_pd(_mm256_max_pd(original,lo),hi);
        if (imin != imax) value = _mm256_add_pd(_mm256_mul_pd(
            _mm256_div_pd(_mm256_sub_pd(value,lo),_mm256_set1_pd(imax-imin)),_mm256_set1_pd(omax-omin)),outlo);
        else value = _mm256_min_pd(_mm256_max_pd(value,outlo),outhi);
        value = _mm256_blendv_pd(value,original,_mm256_cmp_pd(original,original,_CMP_UNORD_Q));
        _mm256_storeu_pd(out+i,value);
    }
    for (; i < n; ++i) {
        double value = std::min(std::max(double(p[i]),imin),imax);
        out[i] = imin != imax ? ((value-imin)/(imax-imin))*(omax-omin)+omin : std::min(std::max(value,omin),omax);
    }
}
}
void bounds(const float* p, std::size_t n, double& low, double& high) { bounds_float(p,n,low,high); }
void bounds(const double* p, std::size_t n, double& low, double& high) { bounds_double(p,n,low,high); }
void bounds(const std::uint8_t* p, std::size_t n, double& low, double& high) { bounds_u8(p,n,low,high); }
void rescale(const double* p, double* out, std::size_t n, double a, double b, double c, double d) { rescale_double(p,out,n,a,b,c,d); }
void rescale(const std::uint8_t* p, double* out, std::size_t n, double a, double b, double c, double d) { rescale_double(p,out,n,a,b,c,d); }
void rescale(const float* p, float* out, std::size_t n, double imin, double imax, double omin, double omax) {
    if (std::isnan(imin) || std::isnan(imax) || std::isnan(omin) || std::isnan(omax)) {
        std::fill(out,out+n,std::numeric_limits<float>::quiet_NaN()); return;
    }
    const auto lo = _mm256_set1_ps(float(imin)), hi = _mm256_set1_ps(float(imax));
    const auto outlo = _mm256_set1_ps(float(omin)), outhi = _mm256_set1_ps(float(omax));
    std::size_t i = 0;
    for (; i+8 <= n; i += 8) {
        const auto original = _mm256_loadu_ps(p+i);
        auto value = _mm256_min_ps(_mm256_max_ps(original,lo),hi);
        if (imin != imax) value = _mm256_add_ps(_mm256_mul_ps(
            _mm256_div_ps(_mm256_sub_ps(value,lo),_mm256_set1_ps(float(imax-imin))),_mm256_set1_ps(float(omax-omin))),outlo);
        else value = _mm256_min_ps(_mm256_max_ps(value,outlo),outhi);
        value = _mm256_blendv_ps(value,original,_mm256_cmp_ps(original,original,_CMP_UNORD_Q));
        _mm256_storeu_ps(out+i,value);
    }
    for (; i < n; ++i) {
        const float value = std::min(std::max(p[i],float(imin)),float(imax));
        out[i] = imin != imax ? ((value-float(imin))/float(imax-imin))*float(omax-omin)+float(omin) : std::min(std::max(value,float(omin)),float(omax));
    }
}

#ifdef SLIMCV_AVX2
namespace {

using Index = std::ptrdiff_t;

template<class T>
void quickshift_add_weight(T& density, T& neighbor, double weight) {
    density = static_cast<T>(density + weight);
    neighbor = static_cast<T>(neighbor + weight);
}

unsigned first_lane(unsigned mask) {
    unsigned lane = (mask & 0xfu) ? 0 : 4;
    if (!(mask & (3u << lane))) lane += 2;
    return lane + !(mask & (1u << lane));
}

__m256d finish_exp(__m256d x, __m256d normal, __m256d result) {
    if (_mm256_movemask_pd(normal) == 15) return result;
    alignas(32) double arguments[4], weights[4];
    _mm256_store_pd(arguments, x);
    _mm256_store_pd(weights, result);
    for (int lane = 0; lane < 4; ++lane)
        if (!(arguments[lane] >= -700)) weights[lane] = std::exp(arguments[lane]);
    return _mm256_load_pd(weights);
}

// For n = round(x / (log(2) / 16)), reduce to r in [-log(2)/32, log(2)/32].
// The table holds the rounded 2**(k/16) and the relative rounding error,
// where k = n modulo 16. Reconstruct with head + head * (tail + expm1(r)).
__m256d exp_pd(__m256d x) {
    alignas(32) static constexpr double heads[] = {
        0x1p+0, 0x1.0b5586cf9890fp+0, 0x1.172b83c7d517bp+0, 0x1.2387a6e756238p+0,
        0x1.306fe0a31b715p+0, 0x1.3dea64c123422p+0, 0x1.4bfdad5362a27p+0, 0x1.5ab07dd485429p+0,
        0x1.6a09e667f3bcdp+0, 0x1.7a11473eb0187p+0, 0x1.8ace5422aa0dbp+0, 0x1.9c49182a3f090p+0,
        0x1.ae89f995ad3adp+0, 0x1.c199bdd85529cp+0, 0x1.d5818dcfba487p+0, 0x1.ea4afa2a490dap+0,
    };
    alignas(32) static constexpr double tails[] = {
        0x0p+0, 0x1.79aa65d837b6dp-54, -0x1.01b15eaa59348p-55, 0x1.68efde3a8a894p-54,
        0x1.34d754db0abb6p-55, 0x1.59f48a72a4c6dp-55, 0x1.690cebb7aafb0p-56, 0x1.063e1e21c5409p-54,
        -0x1.3b3efbf5e2228p-54, -0x1.b32dcb94da51dp-56, 0x1.db72fc1f0eab4p-55, 0x1.1affc2b91ce27p-56,
        0x1.c1a7792cb3387p-55, 0x1.36eae30af0cb3p-56, 0x1.4a385a63d07a7p-56, -0x1.ff7128fd391f0p-55,
    };

    // Leave the underflow range and -infinity to the scalar library.
    const auto normal = _mm256_cmp_pd(x, _mm256_set1_pd(-700), _CMP_GE_OQ);
    const auto reduced_input = _mm256_and_pd(x, normal);
    const auto n = _mm256_round_pd(_mm256_mul_pd(reduced_input, _mm256_set1_pd(0x1.71547652b82fep+4)),
                                   _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const auto k = _mm256_cvtepi32_epi64(_mm256_cvttpd_epi32(n));
    const auto index = _mm256_and_si256(k, _mm256_set1_epi64x(15));
    const auto head = _mm256_i64gather_pd(heads, index, 8);
    const auto tail = _mm256_i64gather_pd(tails, index, 8);
    const auto r = _mm256_sub_pd(
        _mm256_sub_pd(reduced_input, _mm256_mul_pd(n, _mm256_set1_pd(0x1.62e42fefa0000p-5))),
        _mm256_mul_pd(n, _mm256_set1_pd(0x1.cf79abc9e3b3ap-44)));

    // Degree-five minimax fit to (exp(r) - 1 - r) / r**2 on the reduced
    // interval. Its absolute approximation error is below 8.1e-17.
    auto p = _mm256_set1_pd(0x1.a01b65093a453p-13);
    p = _mm256_add_pd(_mm256_set1_pd(0x1.6c17ed4cc84ebp-10), _mm256_mul_pd(p, r));
    p = _mm256_add_pd(_mm256_set1_pd(0x1.11111110abadcp-7), _mm256_mul_pd(p, r));
    p = _mm256_add_pd(_mm256_set1_pd(0x1.55555554e9467p-5), _mm256_mul_pd(p, r));
    p = _mm256_add_pd(_mm256_set1_pd(0x1.5555555555557p-3), _mm256_mul_pd(p, r));
    p = _mm256_add_pd(_mm256_set1_pd(0x1.0000000000001p-1), _mm256_mul_pd(p, r));
    const auto expm1 = _mm256_add_pd(r, _mm256_mul_pd(_mm256_mul_pd(r, r), p));
    const auto value = _mm256_add_pd(head, _mm256_mul_pd(head, _mm256_add_pd(tail, expm1)));
    const auto adjust = _mm256_slli_epi64(_mm256_and_si256(k, _mm256_set1_epi64x(-16)), 48);
    const auto result = _mm256_castsi256_pd(_mm256_add_epi64(_mm256_castpd_si256(value), adjust));

    return finish_exp(x, normal, result);
}

void exp_ps(__m256 x, double* weights) {
    // The float32 reference promotes each exponent and adds its weight in
    // double precision before storing density back to float.
    _mm256_store_pd(weights, exp_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(x))));
    _mm256_store_pd(weights + 4, exp_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(x, 1))));
}

template<class T> struct Vector;

template<> struct Vector<double> {
    using Pack = __m256d;
    static constexpr Index width = 4;
    static Pack load(const double* p) { return _mm256_loadu_pd(p); }
    static Pack set(double value) { return _mm256_set1_pd(value); }
    static Pack add(Pack a, Pack b) { return _mm256_add_pd(a, b); }
    static Pack sub(Pack a, Pack b) { return _mm256_sub_pd(a, b); }
    static Pack mul(Pack a, Pack b) { return _mm256_mul_pd(a, b); }
    static Pack minimum(Pack a, Pack b) { return _mm256_min_pd(a, b); }
    static Pack minimum(Pack x) {
        x = minimum(x, _mm256_permute2f128_pd(x, x, 1));
        return minimum(x, _mm256_permute_pd(x, 5));
    }
    static Pack eligible(Pack x, Pack best, Pack densities, Pack density) {
        return _mm256_and_pd(_mm256_cmp_pd(x, best, _CMP_LT_OQ),
                             _mm256_cmp_pd(densities, density, _CMP_GT_OQ));
    }
    static Pack select(Pack best, Pack x, Pack mask) {
        return _mm256_blendv_pd(best, x, mask);
    }
    static unsigned mask(Pack x) { return _mm256_movemask_pd(x); }
    static unsigned matches(Pack x, Pack best, Pack eligible) {
        return _mm256_movemask_pd(_mm256_and_pd(_mm256_cmp_pd(x, best, _CMP_EQ_OQ), eligible));
    }
    static double first(Pack x) { return _mm256_cvtsd_f64(x); }
};

template<> struct Vector<float> {
    using Pack = __m256;
    static constexpr Index width = 8;
    static Pack load(const float* p) { return _mm256_loadu_ps(p); }
    static Pack set(float value) { return _mm256_set1_ps(value); }
    static Pack add(Pack a, Pack b) { return _mm256_add_ps(a, b); }
    static Pack sub(Pack a, Pack b) { return _mm256_sub_ps(a, b); }
    static Pack mul(Pack a, Pack b) { return _mm256_mul_ps(a, b); }
    static Pack minimum(Pack a, Pack b) { return _mm256_min_ps(a, b); }
    static Pack minimum(Pack x) {
        x = minimum(x, _mm256_permute2f128_ps(x, x, 1));
        x = minimum(x, _mm256_permute_ps(x, 0x4e));
        return minimum(x, _mm256_permute_ps(x, 0xb1));
    }
    static Pack eligible(Pack x, Pack best, Pack densities, Pack density) {
        return _mm256_and_ps(_mm256_cmp_ps(x, best, _CMP_LT_OQ),
                             _mm256_cmp_ps(densities, density, _CMP_GT_OQ));
    }
    static Pack select(Pack best, Pack x, Pack mask) {
        return _mm256_blendv_ps(best, x, mask);
    }
    static unsigned mask(Pack x) { return _mm256_movemask_ps(x); }
    static unsigned matches(Pack x, Pack best, Pack eligible) {
        return _mm256_movemask_ps(_mm256_and_ps(_mm256_cmp_ps(x, best, _CMP_EQ_OQ), eligible));
    }
    static float first(Pack x) { return _mm256_cvtss_f32(x); }
};

template<class T, Index fixed_channels>
typename Vector<T>::Pack distances(
        const T* a, const T* b, T row_squared, const T* col_squared,
        Index pixels, Index channels) {
    using V = Vector<T>;
    auto result = V::set(0);
    const auto count = fixed_channels ? fixed_channels : channels;
    for (Index channel = 0; channel < count; ++channel) {
        const auto difference = V::sub(V::set(a[channel * pixels]), V::load(b + channel * pixels));
        result = V::add(result, V::mul(difference, difference));
    }
    return V::add(V::add(result, V::set(row_squared)), V::load(col_squared));
}

// Absolute error is below 2e-14 for x <= 0, including range reduction and
// polynomial evaluation. The density pass checks ordering with this bound.
inline __m256d density_exp(__m256d x) {
    const auto normal = _mm256_cmp_pd(x, _mm256_set1_pd(-700), _CMP_GE_OQ);
    const auto input = _mm256_and_pd(x, normal);
    const auto n = _mm256_round_pd(_mm256_mul_pd(input, _mm256_set1_pd(0x1.71547652b82fep+0)),
                                   _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const auto r = _mm256_sub_pd(
        _mm256_sub_pd(input, _mm256_mul_pd(n, _mm256_set1_pd(0x1.62e42fefa0000p-1))),
        _mm256_mul_pd(n, _mm256_set1_pd(0x1.cf79abc9e3b3ap-40)));
    const auto r2 = _mm256_mul_pd(r, r);
    const auto r4 = _mm256_mul_pd(r2, r2);
    const auto r8 = _mm256_mul_pd(r4, r4);
    // Evaluate the degree-eleven Taylor polynomial for exp(r) in groups
    // on |r| <= log(2)/2. The truncation error is below 1e-14.
    const auto pair = [r] (double a, double b) {
        return _mm256_add_pd(_mm256_set1_pd(a), _mm256_mul_pd(r, _mm256_set1_pd(b)));
    };
    const auto a = _mm256_add_pd(pair(1.0 / 2, 1.0 / 6),
                                _mm256_mul_pd(r2, pair(1.0 / 24, 1.0 / 120)));
    const auto b = _mm256_add_pd(pair(1.0 / 720, 1.0 / 5040),
                                _mm256_mul_pd(r2, pair(1.0 / 40320, 1.0 / 362880)));
    const auto c = pair(1.0 / 3628800, 1.0 / 39916800);
    const auto p = _mm256_add_pd(a, _mm256_add_pd(_mm256_mul_pd(r4, b), _mm256_mul_pd(r8, c)));
    const auto value = _mm256_add_pd(_mm256_set1_pd(1), _mm256_add_pd(r, _mm256_mul_pd(r2, p)));
    const auto scale = _mm256_slli_epi64(_mm256_cvtepi32_epi64(_mm256_cvttpd_epi32(n)), 52);
    const auto result = _mm256_castsi256_pd(_mm256_add_epi64(_mm256_castpd_si256(value), scale));
    return finish_exp(x, normal, result);
}

// Factor the Gaussian into spatial and color terms. With normalized color
// and |inverse| <= 1/16, the degree-seven Taylor remainder is < 7e-15.
// Separating the rounded spatial and color exponents costs O(epsilon) in
// absolute weight: the sensitivity |x| * exp(x) for x <= 0 is at most 1/e.
inline __m256d factored_density_weight(
        double center, const double* values, const double* spatial, double inverse) {
    const auto delta = _mm256_sub_pd(_mm256_set1_pd(center), _mm256_loadu_pd(values));
    const auto r = _mm256_mul_pd(_mm256_mul_pd(delta, delta), _mm256_set1_pd(inverse));
    const auto r2 = _mm256_mul_pd(r, r);
    const auto r4 = _mm256_mul_pd(r2, r2);
    constexpr double c3 = 1.0 / 6, c4 = 1.0 / 24, c5 = 1.0 / 120;
    constexpr double c6 = 1.0 / 720, c7 = 1.0 / 5040;
    const auto a = _mm256_add_pd(_mm256_set1_pd(0.5), _mm256_mul_pd(r, _mm256_set1_pd(c3)));
    const auto b = _mm256_add_pd(_mm256_set1_pd(c4), _mm256_mul_pd(r, _mm256_set1_pd(c5)));
    const auto c = _mm256_add_pd(_mm256_set1_pd(c6), _mm256_mul_pd(r, _mm256_set1_pd(c7)));
    const auto p = _mm256_add_pd(a, _mm256_add_pd(_mm256_mul_pd(r2, b), _mm256_mul_pd(r4, c)));
    const auto color = _mm256_add_pd(_mm256_set1_pd(1), _mm256_add_pd(r, _mm256_mul_pd(r2, p)));
    return _mm256_mul_pd(_mm256_loadu_pd(spatial), color);
}

inline void add_density_lanes(__m256 x, float& density, float* neighbors) {
    alignas(32) float arguments[8];
    alignas(32) double weights[8];
    _mm256_store_ps(arguments, x);
    exp_ps(x, weights);
    for (Index lane = 0; lane < 8; ++lane) {
        double weight = weights[lane];
        auto& neighbor = neighbors[lane];
        // Recompute with the scalar library when an adjacent weight
        // could change either rounded sum and therefore a density tie.
        if (arguments[lane] < 0 && arguments[lane] >= -700) {
            std::uint64_t bits;
            std::memcpy(&bits, &weight, sizeof(bits));
            const auto low_bits = bits - 1, high_bits = bits + 1;
            double low, high;
            std::memcpy(&low, &low_bits, sizeof(low));
            std::memcpy(&high, &high_bits, sizeof(high));
            if (static_cast<float>(density + low) != static_cast<float>(density + high) ||
                static_cast<float>(neighbor + low) != static_cast<float>(neighbor + high)) {
                weight = std::exp(static_cast<double>(arguments[lane]));
            }
        }
        quickshift_add_weight(density, neighbor, weight);
    }
}

template<Index fixed_channels, bool factored>
Index density_row_double(const double* a, const double* b, double& density, double* neighbors,
                         double row_squared, const double* col_squared, Index count,
                         Index pixels, Index channels, double inverse, const double* spatial_weights) {
    const auto weights_at = [&](Index offset) {
        if constexpr (factored) {
            return factored_density_weight(*a, b + offset, spatial_weights + offset, inverse);
        } else {
            const auto d = distances<double, fixed_channels>(
                a, b + offset, row_squared, col_squared + offset, pixels, channels);
            return density_exp(_mm256_mul_pd(d, _mm256_set1_pd(inverse)));
        }
    };
    constexpr Index width = Vector<double>::width;
    auto sum = _mm256_setzero_pd();
    Index i = 0;
    for (; i + width <= count; i += width) {
        const auto weight = weights_at(i);
        _mm256_storeu_pd(neighbors + i, _mm256_add_pd(_mm256_loadu_pd(neighbors + i), weight));
        sum = _mm256_add_pd(sum, weight);
    }
    if (i == 0) return i;
    const auto halves = _mm_add_pd(_mm256_castpd256_pd128(sum), _mm256_extractf128_pd(sum, 1));
    density += _mm_cvtsd_f64(_mm_add_sd(halves, _mm_unpackhi_pd(halves, halves)));
    // Reuse a full in-bounds load for the tail and accumulate only
    // the lanes to the right of the last processed block.
    if (i < count) {
        const auto start = count - width;
        alignas(32) double weights[width];
        _mm256_store_pd(weights, weights_at(start));
        for (; i < count; ++i) quickshift_add_weight(density, neighbors[i], weights[i - start]);
    }
    return i;
}

} // namespace

template<class T, Index fixed_channels>
Index quickshift_density_row(
        const T* a, const T* b, T& density, T* neighbors, T row_squared,
        const T* col_squared, Index count, Index pixels, Index channels, T inverse,
        const double* spatial_weights) {
    if constexpr (std::is_same_v<T, double>) {
        if constexpr (fixed_channels == 1) {
            if (spatial_weights) {
                return density_row_double<1, true>(
                    a, b, density, neighbors, row_squared, col_squared, count, pixels, channels,
                    inverse, spatial_weights);
            }
        }
        return density_row_double<fixed_channels, false>(
            a, b, density, neighbors, row_squared, col_squared, count, pixels, channels,
            inverse, spatial_weights);
    } else {
        using V = Vector<T>;
        Index i = 0;
        T center = density;
        for (; i + V::width <= count; i += V::width) {
            const auto x = V::mul(distances<T, fixed_channels>(
                a, b + i, row_squared, col_squared + i, pixels, channels), V::set(inverse));
            add_density_lanes(x, center, neighbors + i);
        }
        density = center;
        return i;
    }
}

template<class T, Index fixed_channels>
Index quickshift_parent_row(
        const T* a, const T* b, const T* neighbors, T density, T row_squared,
        const T* col_squared, Index count, Index pixels, Index channels, Index start,
        T& closest, Index& parent) {
    using V = Vector<T>;
    const auto center_density = V::set(density);
    auto best = V::set(closest);
    Index i = 0;
    for (; i + V::width <= count; i += V::width) {
        const auto neighbor_densities = V::load(neighbors + i);
        const auto spatial = V::add(V::set(row_squared), V::load(col_squared + i));
        const auto possible = V::eligible(spatial, best, neighbor_densities, center_density);
        if (!V::mask(possible)) continue;
        const auto d = distances<T, fixed_channels>(a, b + i, row_squared, col_squared + i, pixels, channels);
        const auto valid = V::eligible(d, best, neighbor_densities, center_density);
        if (!V::mask(valid)) continue;
        best = V::minimum(V::select(best, d, valid));
        const auto choice = V::matches(d, best, valid);
        parent = start + i + first_lane(choice);
    }
    closest = V::first(best);
    return i;
}

template Index quickshift_density_row<float, 0>(
    const float*, const float*, float&, float*, float, const float*, Index, Index, Index, float, const double*);
template Index quickshift_parent_row<float, 0>(
    const float*, const float*, const float*, float, float, const float*,
    Index, Index, Index, Index, float&, Index&);
template Index quickshift_density_row<float, 1>(
    const float*, const float*, float&, float*, float, const float*, Index, Index, Index, float, const double*);
template Index quickshift_parent_row<float, 1>(
    const float*, const float*, const float*, float, float, const float*,
    Index, Index, Index, Index, float&, Index&);
template Index quickshift_density_row<float, 3>(
    const float*, const float*, float&, float*, float, const float*, Index, Index, Index, float, const double*);
template Index quickshift_parent_row<float, 3>(
    const float*, const float*, const float*, float, float, const float*,
    Index, Index, Index, Index, float&, Index&);
template Index quickshift_density_row<double, 0>(
    const double*, const double*, double&, double*, double, const double*, Index, Index, Index, double, const double*);
template Index quickshift_parent_row<double, 0>(
    const double*, const double*, const double*, double, double, const double*,
    Index, Index, Index, Index, double&, Index&);
template Index quickshift_density_row<double, 1>(
    const double*, const double*, double&, double*, double, const double*, Index, Index, Index, double, const double*);
template Index quickshift_parent_row<double, 1>(
    const double*, const double*, const double*, double, double, const double*,
    Index, Index, Index, Index, double&, Index&);
template Index quickshift_density_row<double, 3>(
    const double*, const double*, double&, double*, double, const double*, Index, Index, Index, double, const double*);
template Index quickshift_parent_row<double, 3>(
    const double*, const double*, const double*, double, double, const double*,
    Index, Index, Index, Index, double&, Index&);
#endif
} // namespace slimcv::simd
