#pragma once

#include "slimcv/gpu_dispatch.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

namespace slimcv::gpu_heavy {

// -----------------------------------------------------------------------------
// 1. Guided Filter & Bilateral Grid Slicing
// -----------------------------------------------------------------------------

// Full O(N) / Fast Subsampled Guided Filter (He et al. 2013 / 2015) on GPU.
// guide: (height, width, guide_channels), guide_channels in {1, 3}.
// src:   (height, width, src_channels), src_channels >= 1.
// dst:   (height, width, src_channels), disjoint from guide and src.
// Matches CPU guided_filter_into within 1e-5 (f32) / 1e-9 (f64).
bool gpu_guided_filter_box_ab(
    const void* guide,
    const void* src,
    void* dst,
    std::size_t height,
    std::size_t width,
    std::size_t guide_channels,
    std::size_t src_channels,
    int radius,
    double eps,
    int subsample,
    bool is_f64,
    slimcv::gpu::GpuBackend backend);

// Paris-Durand 3D bilateral grid separable [1,4,6,4,1]/16 blur + trilinear slicing.
// grid_a: (gh * gw * gr * (channels + 1)) double array (splatted homogeneous grid).
// range_val: (height * width) double array.
// src, dst: (height * width * channels) float or double arrays (is_f64).
// Matches CPU bilateral_grid_into within 1e-5 (f32) / 1e-9 (f64).
bool gpu_bilateral_grid_slice(
    const double* grid_a,
    const double* range_val,
    const void* src,
    void* dst,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    std::size_t gh,
    std::size_t gw,
    std::size_t gr,
    double sigma_spatial,
    double sigma_range,
    double i_min,
    bool is_f64,
    slimcv::gpu::GpuBackend backend);

// -----------------------------------------------------------------------------
// 2. Optical Flow: DIS Coarse-to-Fine Patch Search & PyrLK Point Batch Refine
// -----------------------------------------------------------------------------

// Dense Inverse Search (DIS) single-scale inverse-compositional patch search
// and weighted pixel flow aggregation on GPU.
// img0, img0_dx, img0_dy, img1, init_u, init_v, out_u, out_v: height * width float arrays.
// Matches CPU DIS scale search within 1e-4 px.
bool gpu_optical_flow_dis_search(
    const float* img0,
    const float* img0_dx,
    const float* img0_dy,
    const float* img1,
    std::size_t height,
    std::size_t width,
    const float* init_u,
    const float* init_v,
    float* out_u,
    float* out_v,
    int patch_size,
    int patch_stride,
    int grad_descent_iters,
    slimcv::gpu::GpuBackend backend);

// Pyramid level descriptor for batched multi-level PyrLK tracking on GPU.
struct PyrLkLevelDesc {
    std::size_t offset = 0; // element offset into flattened pyramid image/grad arrays
    std::size_t height = 0;
    std::size_t width = 0;
};

// Batched multi-level inverse-compositional PyrLK point tracking on GPU.
// prev_pyr, next_pyr, prev_dx_pyr, prev_dy_pyr: flattened pyramid levels (float).
// levels: array of `num_levels` descriptors ordered 0 (finest) .. num_levels-1 (coarsest).
// prev_pts, init_pts, out_pts: 2 * num_pts elements (float if !pts_is_f64, double if pts_is_f64).
// status: num_pts uint8_t elements (in/out when skip_inactive is true).
// err: optional num_pts elements (float/double matching pts_is_f64), or nullptr.
// Matches CPU PyrLK within 1e-4 px.
bool gpu_pyrlk_patch_refine(
    const float* prev_pyr,
    const float* next_pyr,
    const float* prev_dx_pyr,
    const float* prev_dy_pyr,
    const PyrLkLevelDesc* levels,
    std::size_t num_levels,
    const void* prev_pts,
    const void* init_pts,
    void* out_pts,
    std::uint8_t* status,
    void* err,
    std::size_t num_pts,
    int win_w,
    int win_h,
    int max_iters,
    double eps,
    double min_eig_threshold,
    bool skip_inactive,
    bool pts_is_f64,
    slimcv::gpu::GpuBackend backend);

// -----------------------------------------------------------------------------
// 3. TSDF Sparse-Block Projective Integration
// -----------------------------------------------------------------------------

// Shared CPU and device layout, with offsets in floats.
struct TsdfVoxel {
    float tsdf = 1.0f;
    float depth_weight = 0.0f;
    float r = 0.0f;
    float g = 0.0f;
    float b = 0.0f;
    float color_weight = 0.0f;
};
inline constexpr int kTsdfVoxelStride = 6;
static_assert(std::is_standard_layout_v<TsdfVoxel> && std::is_trivially_copyable_v<TsdfVoxel>);
static_assert(sizeof(TsdfVoxel) == kTsdfVoxelStride * sizeof(float) &&
              offsetof(TsdfVoxel, tsdf) == 0 &&
              offsetof(TsdfVoxel, depth_weight) == sizeof(float) &&
              offsetof(TsdfVoxel, r) == 2 * sizeof(float) &&
              offsetof(TsdfVoxel, g) == 3 * sizeof(float) &&
              offsetof(TsdfVoxel, b) == 4 * sizeof(float) &&
              offsetof(TsdfVoxel, color_weight) == 5 * sizeof(float));

// Projective TSDF + optional RGB fusion over `num_blocks` visible allocated blocks.
// block_coords: num_blocks * 3 int32_t {bx, by, bz}.
// block_voxels: exactly num_blocks * (block_size^3) voxels in/out.
// Only finite RGB triplets at accepted depth samples contribute to color_weight.
// depth: height * width double array.
// rgb: optional height * width * 3 double array (nullptr if no color).
// K: 9-element row-major intrinsics; inv_pose: 16-element row-major world-to-cam matrix.
// Matches CPU TSDFVolume::integrate within 1e-5.
bool gpu_tsdf_integrate_blocks(
    const std::int32_t* block_coords,
    std::span<TsdfVoxel> block_voxels,
    std::size_t num_blocks,
    int block_size,
    double voxel_size,
    double sdf_trunc,
    const double* depth,
    const double* rgb,
    std::size_t height,
    std::size_t width,
    const double K[9],
    const double inv_pose[16],
    double depth_scale,
    double depth_trunc,
    slimcv::gpu::GpuBackend backend);

// -----------------------------------------------------------------------------
// 4. PatchMatch MVS Batch Homography-Induced ZNCC Evaluation
// -----------------------------------------------------------------------------

// Candidate tuple for batch MVS photometric cost evaluation.
struct MvsCandInput {
    std::uint32_t u = 0;
    std::uint32_t v = 0;
    double depth = 1.0;
    double nx = 0.0;
    double ny = 0.0;
    double nz = -1.0;
};

// Source view descriptor for batch MVS photometric cost evaluation.
struct MvsSrcViewDesc {
    std::size_t img_offset = 0; // element offset in flattened src_imgs
    std::size_t height = 0;
    std::size_t width = 0;
    double K[9]{};
    double R_sr[9]{};
    double t_sr[3]{};
};

// Batch homography-induced bilateral ZNCC photometric cost evaluation across
// `num_cands` (u, v, depth, normal) candidates and `num_src_views` source views.
// Matches CPU eval_photometric_cost within 1e-5.
bool gpu_patchmatch_mvs_eval(
    const double* ref_img,
    std::size_t ref_h,
    std::size_t ref_w,
    const double ref_K_inv[9],
    const double* src_imgs_flat,
    std::size_t src_imgs_total_elems,
    const MvsSrcViewDesc* src_views,
    std::size_t num_src_views,
    int window_radius,
    std::size_t top_k,
    const MvsCandInput* cands,
    double* out_costs,
    std::size_t num_cands,
    slimcv::gpu::GpuBackend backend);

} // namespace slimcv::gpu_heavy
