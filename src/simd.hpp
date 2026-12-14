#pragma once
#include <cstddef>
#include <cstdint>
#include "slimcv/convert.hpp"
namespace slimcv::detail { struct ColorSpec; }
namespace slimcv::detail { struct LiScan; }
namespace slimcv { struct PerceptualInfo; }
namespace slimcv { struct GaborParameters; }
namespace slimcv::detail { struct PerceptualSpec; }
namespace slimcv::detail { struct StainSpec; }
namespace slimcv {
enum class Border;
enum class DistanceMetric;
struct DistanceParameters;
enum class LocalThreshold;
struct LocalThresholdParameters;
}
namespace slimcv::simd {
std::size_t gabor_kernel_row(void*,bool,std::size_t,std::size_t,double,const GaborParameters&);
std::size_t hysteresis_map(const void*,const void*,void*,std::size_t,PixelType,std::ptrdiff_t,std::ptrdiff_t,bool);
std::size_t li_scan(const void*,std::size_t,bool,double,detail::LiScan&);
std::size_t li_shift(const void*,void*,std::size_t,bool,double);
double li_sum(const void*,std::size_t,bool);
std::size_t li_count(const void*,std::size_t,bool,double,std::size_t&);
std::size_t li_partition(const void*,std::size_t,bool,double,void*,void*,std::size_t,std::size_t,std::size_t&,std::size_t&);
std::size_t label_lookup(const std::uint64_t*,std::uint64_t*,std::size_t,std::uint64_t,const std::uint64_t*);
bool contrast_finite(const void*,std::size_t,bool);
unsigned char contrast_truth(const unsigned char*,std::size_t);
std::size_t contrast_widen16(const void*,std::int32_t*,std::size_t,bool,bool);
bool contrast_select(void*,void*,std::size_t,PixelType,const std::size_t*,std::size_t);
// A contiguous span with positive or negative element-size byte stride.
double downscale_sum(const void*,std::size_t,std::ptrdiff_t,PixelType,bool,bool,double,bool&);
std::size_t downscale_linear(const void*,void*,std::size_t,PixelType,bool,bool,double,bool&);
std::size_t downscale_row(const void*,void*,std::size_t,std::size_t,std::ptrdiff_t,std::ptrdiff_t,
    std::size_t,std::size_t,std::size_t,std::size_t,std::size_t,PixelType,bool,bool,double,double,bool&);
std::size_t integrate_add(const double*,double*,std::size_t);
std::size_t gaussian_difference(const void*,const void*,void*,std::size_t,bool);
std::size_t gaussian_unsharp(const void*,const void*,void*,std::size_t,bool,bool,double,bool,bool,double);
std::size_t integral_prefix_u64(const std::uint64_t*,std::uint64_t*,std::size_t);
std::size_t integral_strided_prefix_u64(const void*,std::uint64_t*,std::size_t,std::ptrdiff_t,bool);
std::size_t integral_offset_u64(std::uint64_t*,std::size_t,std::uint64_t);
std::size_t integral_cast_u64(const void*,std::uint64_t*,std::size_t,PixelType);
std::size_t integral_add(const void*,void*,std::size_t,PixelType);
std::size_t gaussian_prepare(const void*,double*,std::size_t,PixelType,bool);
std::size_t gaussian_rows(const void* const*,const void* const*,const void*,void*,std::size_t,std::size_t,const double*,double,double,bool,bool);
std::size_t farid_row(const void* const*,const std::ptrdiff_t*,const double*,std::size_t,void*,PixelType,std::size_t,std::size_t,std::size_t,double,bool,bool);
std::size_t farid_finish(float*,std::size_t,double);
std::size_t farid_finish(double*,std::size_t,double);
std::size_t laplace_nd(const float* const*,const float* const*,const float*,float*,std::size_t,std::size_t,std::size_t,std::size_t,std::size_t);
std::size_t laplace_nd(const double* const*,const double* const*,const double*,double*,std::size_t,std::size_t,std::size_t,std::size_t,std::size_t);
std::size_t laplace_nd(const std::uint8_t* const*,const std::uint8_t* const*,const std::uint8_t*,double*,std::size_t,std::size_t,std::size_t,std::size_t,std::size_t);
std::size_t edge_mask(float*,const unsigned char*,std::size_t,std::ptrdiff_t);
std::size_t edge_mask(double*,const unsigned char*,std::size_t,std::ptrdiff_t);
std::size_t edge_half(const std::uint16_t*,float*,std::size_t);
std::size_t edge_swap(const unsigned char*,unsigned char*,std::size_t,std::size_t);
std::size_t small_edge_column(const float*,float*,std::size_t,std::size_t,std::size_t,int);
std::size_t small_edge_column(const double*,double*,std::size_t,std::size_t,std::size_t,int);
std::size_t small_edge_column(const std::uint8_t*,double*,std::size_t,std::size_t,std::size_t,int);
std::size_t small_edge(const float*,const float*,const float*,float*,std::size_t,std::size_t,std::size_t,int);
std::size_t small_edge(const double*,const double*,const double*,double*,std::size_t,std::size_t,std::size_t,int);
std::size_t small_edge(const std::uint8_t*,const std::uint8_t*,const std::uint8_t*,double*,std::size_t,std::size_t,std::size_t,int);
#ifdef SLIMCV_AVX2
std::size_t histogram_keys(const void*,std::uint64_t*,std::size_t,PixelType,std::size_t);
bool rank_uniform_bits(const void*,std::size_t,std::size_t);
std::size_t rank_dense_labels(const void*,void*,std::size_t,std::uint64_t,const std::size_t*,PixelType);
std::size_t histogram_lookup(const std::uint64_t*,void*,std::size_t,std::uint64_t,const double*,PixelType,std::size_t);
std::size_t gray_expand_mapped(const unsigned char*,const unsigned char*,unsigned char*,std::size_t,std::size_t,int,std::ptrdiff_t,std::ptrdiff_t,const std::size_t*);
std::size_t gray_expand(const unsigned char*,const unsigned char*,unsigned char*,std::size_t,std::size_t,int,std::ptrdiff_t,std::ptrdiff_t,std::size_t);
std::size_t rgba_composite(const void*,void*,std::size_t,PixelType,const double*,std::ptrdiff_t,std::ptrdiff_t);
std::size_t local_prefix_columns(double*,double*,std::size_t,std::size_t,std::size_t);
std::size_t local_threshold_rows(const double* const*,const double* const*,const int*,std::size_t,void*,std::size_t,std::size_t,bool,bool,LocalThreshold,const LocalThresholdParameters&);
std::size_t threshold_logs(const float*,float*,std::size_t);
// First two plateau-aware peaks; count saturates at three.
std::size_t minimum_histogram_peaks(const float*,std::size_t,std::size_t*);
std::size_t histogram_edges(const float*,std::size_t,const float*,std::size_t,std::uint64_t*);
std::size_t histogram_edges(const double*,std::size_t,const double*,std::size_t,std::uint64_t*);
std::size_t metric_distance(const void*,const void*,void*,std::size_t,PixelType,PixelType,DistanceMetric,
    const DistanceParameters&,bool,bool,std::ptrdiff_t,std::ptrdiff_t,std::ptrdiff_t,std::ptrdiff_t,bool,bool);
void distance_svml_angles(const double*,const double*,double*);
std::size_t delta_e76(const void*,const void*,float*,std::size_t,PixelType,PixelType,std::ptrdiff_t,std::ptrdiff_t,std::ptrdiff_t,std::ptrdiff_t);
std::size_t delta_e76(const void*,const void*,double*,std::size_t,PixelType,PixelType,std::ptrdiff_t,std::ptrdiff_t,std::ptrdiff_t,std::ptrdiff_t);
std::size_t stain_transform(const void*,double*,std::size_t,PixelType,const detail::StainSpec&,std::ptrdiff_t,std::ptrdiff_t);
bool boolean_pack(const std::uint8_t*,std::uint64_t*,std::size_t,std::size_t);
std::size_t boolean_unpack(const std::uint64_t*,std::uint8_t*,std::size_t);
std::size_t boolean_combine(const std::uint64_t*,const std::uint64_t*,std::uint64_t*,std::size_t,bool);
std::size_t boolean_shift_reduce(std::uint64_t*,std::size_t,std::size_t,bool);
bool morphology_has_nan(const void*, std::size_t, PixelType);
std::size_t morphology_difference(const void*,const void*,void*,std::size_t,PixelType,bool&,bool&);
std::size_t morphology_line(const void* const*, std::size_t, void*, std::size_t, PixelType, bool, double, bool);
std::size_t perceptual_transform(const void*, void*, std::size_t, PixelType, const detail::PerceptualSpec&,
                                std::ptrdiff_t, std::ptrdiff_t, PerceptualInfo&);
std::size_t color_transform(const void*, void*, std::size_t, PixelType, const detail::ColorSpec&,
                           std::ptrdiff_t pixel_stride, std::ptrdiff_t channel_stride);
void gray(const float*, float*, std::size_t);
// At least eight RGB pixels; input and output must be disjoint.
void dense_gray(const float*, float*, std::size_t);
void gray(const double*, double*, std::size_t);
void gray(const std::uint8_t*, double*, std::size_t);
void convolve(const float* const*, float*, std::size_t, const double*, std::size_t, double);
void convolve(const double* const*, double*, std::size_t, const double*, std::size_t, double);
void convolve(const std::uint8_t* const*, double*, std::size_t, const double*, std::size_t, double);
void convolve_known(const float* const*, float*, std::size_t, const double*, std::size_t, bool);
void convolve_padded(const float*, float*, std::size_t, const double*, std::size_t);
// Disjoint output starts at row first. Replay the band on false (nonfinite input).
bool gaussian_band(const float*, float*, std::size_t h, std::size_t w, std::size_t first,
                   std::size_t rows, const double* kernel, std::size_t radius, Border);
// Magnitudes for width > 8; returns the number of complete rows before the SDK fallback.
std::size_t gradient_pairs(const float*, float*, std::size_t h, std::size_t w, std::size_t first,
                           std::size_t rows, double outer, double center);
std::size_t gradient(const float*, const float*, const float*, float*, std::size_t, double, double, int);
std::size_t gradient(const double*, const double*, const double*, double*, std::size_t, double, double, int);
std::size_t gradient(const std::uint8_t*, const std::uint8_t*, const std::uint8_t*, double*, std::size_t, double, double, int);
struct EdgeMask {
    std::uint8_t* dst;
    double outer, center, threshold;
};
// Full-width float masks, width > 8, standard FP with inexact already set.
std::size_t gradient_mask_pairs(const float*, std::size_t h, std::size_t w,
                                std::size_t first, std::size_t rows, EdgeMask);
std::size_t gradient_mask_pairs(const float*, std::size_t h, std::size_t w,
                                std::size_t first, std::size_t rows, EdgeMask, EdgeMask);
std::size_t gradient_greater(const float*, const float*, const float*, std::size_t, std::size_t, EdgeMask, EdgeMask);
std::size_t gradient_greater(const double*, const double*, const double*, std::size_t, std::size_t, EdgeMask, EdgeMask);
void gray2rgb(const float*, float*, std::size_t);
void gray2rgb(const double*, double*, std::size_t);
void gray2rgb(const std::uint8_t*, std::uint8_t*, std::size_t);
void invert(const float*, float*, std::size_t, bool);
void invert(const double*, double*, std::size_t, bool);
void invert(const std::uint8_t*, std::uint8_t*, std::size_t, bool);
double sum(const float*, std::size_t);
double sum(const double*, std::size_t);
double sum(const std::uint8_t*, std::size_t);
void otsu_scores(const float*, const float*, const double*, const double*, double*, std::size_t);
std::size_t clahe_quantize(const std::uint16_t*,std::uint16_t*,std::size_t,std::uint16_t,std::uint16_t,std::size_t);
std::size_t clahe_line(const std::uint16_t*,std::uint16_t*,std::size_t,const std::int32_t* const*,const double*,std::size_t,std::size_t,std::size_t);
std::size_t multiotsu_scores(float,const float*,const float*,const float*,std::size_t,float*,std::size_t);
std::size_t multiotsu_two_scores(const float*,const float*,const float*,float*,std::size_t,float,float);
bool uniform(const std::uint8_t*, std::size_t);
bool li_uniform(const void*,std::size_t,bool);
std::size_t median_small(const void*,void*,std::size_t,const std::size_t*,std::size_t,std::size_t,bool);
std::size_t sparse_product(const void*,void*,std::size_t,const void*,bool);
std::size_t sparse_add(const void*,void*,std::size_t,bool);
void adaptive_mean4(const double*,double*,std::size_t,std::size_t);
std::size_t adaptive_mean_columns(const void*,void*,std::size_t,std::size_t,std::size_t,const std::ptrdiff_t*,std::size_t,std::size_t,double,bool);
std::size_t adaptive_median9(const void*,void*,std::size_t,std::size_t,bool);
std::size_t adaptive_offset(const void*,void*,std::size_t,bool,bool,double);
void lookup(const std::uint8_t*, std::uint8_t*, std::size_t, const std::int32_t*);
void lookup(const std::uint8_t*, double*, std::size_t, const double*);
void bounds(const float*, std::size_t, double&, double&);
void bounds(const double*, std::size_t, double&, double&);
void bounds(const std::uint8_t*, std::size_t, double&, double&);
void bounds(const std::uint16_t*, std::size_t, double&, double&);
void bounds(const std::int16_t*, std::size_t, double&, double&);
std::uint32_t maximum(const std::uint32_t*, std::size_t);
std::int32_t maximum(const std::int32_t*, std::size_t);
std::uint64_t maximum(const std::uint64_t*, std::size_t);
std::int64_t maximum(const std::int64_t*, std::size_t);
void rescale(const float*, float*, std::size_t, double, double, double, double);
void rescale(const double*, double*, std::size_t, double, double, double, double);
void rescale(const std::uint8_t*, double*, std::size_t, double, double, double, double);
bool gamma_simple(const float*, float*, std::size_t, double, double);
bool gamma_simple(const double*, double*, std::size_t, double, double);
bool exposure(const float*, float*, std::size_t, int, double, double, bool);
bool exposure(const double*, double*, std::size_t, int, double, double, bool);
std::size_t convert_f64_to_bool_avx2(const double*, unsigned char*, std::size_t) noexcept;
std::size_t convert(const void*, void*, std::size_t, PixelType, PixelType, bool, ConversionInfo&);
#endif
}
