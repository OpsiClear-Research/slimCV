#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace slimcv {

/**
 * Configuration options for pyramidal inverse-compositional Lucas-Kanade optical flow.
 */
struct PyrLkOptions {
    int win_w = 21;
    int win_h = 21;
    int max_level = 3;
    int max_iters = 30;
    double eps = 0.01;
    double min_eig_threshold = 1e-4;
    double fb_threshold = -1.0; // < 0 disables forward-backward consistency gating
};

/**
 * Preset speed/accuracy profiles for Dense Inverse Search (DIS) optical flow.
 */
enum class DisPreset {
    ultrafast,
    fast,
    medium,
};

/**
 * Configuration options for Dense Inverse Search (DIS) optical flow (Kroeger et al. 2016).
 */
struct DisOptions {
    DisPreset preset = DisPreset::fast;
    int finest_scale = -1; // < 0 selects preset default
    int patch_size = 8;
    int patch_stride = -1; // < 0 selects preset default
    int grad_descent_iters = 16;
    int variational_refinement_iters = 5;
    double alpha = 20.0;
    double delta = 5.0;
    double gamma = 10.0;
};

/**
 * Track sparse 2D feature points from prev_img to next_img using pyramidal
 * inverse-compositional Lucas-Kanade with Scharr template derivatives.
 *
 * Points use (x, y) = (col, row) coordinates. Template coordinate systems are
 * preserved when has_initial_guess is true by reading initial estimates from next_pts.
 */
template<class T>
bool optical_flow_pyrlk_into(
    const float* prev_img,
    const float* next_img,
    std::size_t height,
    std::size_t width,
    const T* prev_pts,
    T* next_pts,
    std::uint8_t* status,
    T* err,
    std::size_t num_pts,
    bool has_initial_guess,
    const PyrLkOptions& options = {});

/**
 * Compute dense optical flow from prev_img to next_img using Dense Inverse Search (DIS).
 *
 * Output buffer `flow` has length 2 * height * width in SlimCV's registration layout:
 * flow[0 .. H*W - 1] = v (row displacement dy),
 * flow[H*W .. 2*H*W - 1] = u (col displacement dx).
 */
bool optical_flow_dis_into(
    const float* prev_img,
    const float* next_img,
    float* flow,
    std::size_t height,
    std::size_t width,
    const DisOptions& options = {});

namespace detail {

struct PyramidLevelF32 {
    std::size_t height = 0;
    std::size_t width = 0;
    std::vector<float> img;
};

std::vector<PyramidLevelF32> build_gaussian_pyramid_f32(
    const float* src,
    std::size_t height,
    std::size_t width,
    int max_level,
    std::size_t min_dim);

void compute_scharr_f32(
    const float* src,
    std::size_t height,
    std::size_t width,
    float* dx,
    float* dy);

float sample_bilinear_f32(
    const float* img,
    std::size_t height,
    std::size_t width,
    float x,
    float y);

} // namespace detail

#if defined(SLIMCV_AVX2) && !defined(__EMSCRIPTEN__)
namespace simd {

void dis_patch_template_stats_avx2(
    const float* tpl_dx,
    const float* tpl_dy,
    int patch_size,
    float& sum_tx,
    float& sum_ty,
    float& sum_txx,
    float& sum_txy,
    float& sum_tyy);

void dis_patch_bilinear_grad_stats_avx2(
    const float* img1,
    std::size_t height,
    std::size_t width,
    const float* tpl,
    const float* tpl_dx,
    const float* tpl_dy,
    int patch_size,
    float x0,
    float y0,
    float& out_sum_d,
    float& out_sum_dx,
    float& out_sum_dy,
    float& out_sum_d2);

float lk_patch_grad_dot_avx2(
    const float* tpl,
    const float* tpl_dx,
    const float* tpl_dy,
    const float* warped,
    std::size_t count,
    float& out_bx,
    float& out_by);

} // namespace simd
#endif

} // namespace slimcv
