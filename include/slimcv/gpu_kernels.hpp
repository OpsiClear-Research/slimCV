#pragma once

#include "pipeline_image.hpp"
#include <cstddef>
#include <cstdint>

namespace slimcv::pipeline::backend {

enum class RemapInterp : int { nearest = 0, bilinear = 1 };
enum class RemapBorder : int { constant = 0, reflect = 1, nearest = 2 };
enum class StripFilterMode : int { box = 0, iir_yvv = 1 };
enum class KnnMetric : int { l2 = 0, l2_sq = 1, hamming = 2 };

// 1) 2D coordinate remapping (nearest/bilinear, f32/f64/u8, constant/reflect/nearest borders).
bool cuda_remap_2d(
    const void* src, const void* map_y, const void* map_x, void* dst,
    DType src_dtype, DType map_dtype, DType dst_dtype,
    std::size_t src_h, std::size_t src_w, std::size_t channels,
    std::size_t dst_h, std::size_t dst_w,
    RemapInterp interp, RemapBorder border, double cval = 0.0);

// 2) Separable 2D box mean or Young-van-Vliet recursive IIR Gaussian strip filter (f32/f64).
bool cuda_box_iir_strip(
    const void* src, void* dst,
    DType dtype,
    std::size_t height, std::size_t width,
    StripFilterMode mode,
    int radius,
    double sigma = 0.0);

// 3) 1D Felzenszwalb-Huttenlocher lower/upper parabolic envelope along an arbitrary strided axis.
bool cuda_parabolic_line(
    const void* src, void* dst,
    DType dtype,
    std::size_t outer, std::size_t line_len, std::size_t inner,
    double scale = 1.0, bool lower_envelope = true);

// 4) Semi-Global Matching dynamic programming cost aggregation pass along (dx, dy).
bool cuda_sgm_pass(
    const std::uint16_t* cost, std::uint32_t* agg,
    std::size_t height, std::size_t width, std::size_t disp_count,
    int dx, int dy,
    std::uint16_t p1, std::uint16_t p2);

// 5) Tiled shared-memory L2 / L2^2 (float32) and __popc Hamming (uint8) k-NN matcher.
bool cuda_tiled_knn_l2_popcnt(
    const void* queries, std::size_t n_queries,
    const void* database, std::size_t n_db,
    std::size_t dim, std::size_t k,
    KnnMetric metric,
    std::int64_t* out_indices,
    double* out_distances);

// 6) 2D Poisson Red-Black Gauss-Seidel relaxation with optional coarse-to-fine prolongation.
bool cuda_gmg_rb_smooth(
    void* u_fine, const void* rhs_fine,
    DType dtype,
    std::size_t h, std::size_t w,
    double alpha, double inv_h2,
    double inv_h2_end_r, double inv_h2_end_c,
    bool dirichlet_bc, int sweeps,
    const void* u_coarse = nullptr, std::size_t hc = 0, std::size_t wc = 0);

// =============================================================================
// Vulkan Compute High-Level Kernel Equivalents
// =============================================================================

// 1) 2D coordinate remapping (nearest/bilinear, f32/f64/u8, constant/reflect/nearest borders).
bool vulkan_remap_2d(
    const void* src, const void* map_y, const void* map_x, void* dst,
    DType src_dtype, DType map_dtype, DType dst_dtype,
    std::size_t src_h, std::size_t src_w, std::size_t channels,
    std::size_t dst_h, std::size_t dst_w,
    RemapInterp interp, RemapBorder border, double cval = 0.0);

// 2) 1D Felzenszwalb-Huttenlocher lower/upper parabolic envelope along an arbitrary strided axis.
bool vulkan_parabolic_line(
    const void* src, void* dst,
    DType dtype,
    std::size_t outer, std::size_t line_len, std::size_t inner,
    double scale = 1.0, bool lower_envelope = true);

// 3) Semi-Global Matching dynamic programming cost aggregation pass along (dx, dy).
bool vulkan_sgm_pass(
    const std::uint16_t* cost, std::uint32_t* agg,
    std::size_t height, std::size_t width, std::size_t disp_count,
    int dx, int dy,
    std::uint16_t p1, std::uint16_t p2);

// 4) Tiled shared-memory L2 / L2^2 (float32) and OpBitCount Hamming (uint8) k-NN matcher.
bool vulkan_tiled_knn_l2_popcnt(
    const void* queries, std::size_t n_queries,
    const void* database, std::size_t n_db,
    std::size_t dim, std::size_t k,
    KnnMetric metric,
    std::int64_t* out_indices,
    double* out_distances);

// 5) 2D Poisson Red-Black Gauss-Seidel relaxation with optional coarse-to-fine prolongation.
bool vulkan_gmg_rb_smooth(
    void* u_fine, const void* rhs_fine,
    DType dtype,
    std::size_t h, std::size_t w,
    double alpha, double inv_h2,
    double inv_h2_end_r, double inv_h2_end_c,
    bool dirichlet_bc, int sweeps,
    const void* u_coarse = nullptr, std::size_t hc = 0, std::size_t wc = 0);

} // namespace slimcv::pipeline::backend
