#ifndef SLIMCV_C_H
#define SLIMCV_C_H

#include <stddef.h>
#include <stdint.h>

#define SLIMCV_C_API_VERSION 1

#if defined(_WIN32)
#  if defined(SLIMCV_C_SHARED)
#    if defined(SLIMCV_C_EXPORTS)
#      define SLIMCV_C_API __declspec(dllexport)
#    else
#      define SLIMCV_C_API __declspec(dllimport)
#    endif
#  elif defined(SLIMCV_C_EXPORTS)
#    define SLIMCV_C_API __declspec(dllexport)
#  else
#    define SLIMCV_C_API
#  endif
#elif defined(__GNUC__) || defined(__clang__)
#  define SLIMCV_C_API __attribute__((visibility("default")))
#else
#  define SLIMCV_C_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* -------------------------------------------------------------------------- */
/* Error handling & versioning                                                */
/* -------------------------------------------------------------------------- */

typedef enum slimcv_status_t {
    SLIMCV_OK = 0,
    SLIMCV_ERR_NULL = 1,
    SLIMCV_ERR_INVALID_ARG = 2,
    SLIMCV_ERR_RUNTIME = 3,
    SLIMCV_ERR_OOM = 4
} slimcv_status_t;

SLIMCV_C_API const char* slimcv_last_error(void);
SLIMCV_C_API const char* slimcv_abi_version(void);

/* -------------------------------------------------------------------------- */
/* Array view & border enums                                                  */
/* -------------------------------------------------------------------------- */

typedef enum slimcv_c_dtype_t {
    SLIMCV_DTYPE_U8 = 1,
    SLIMCV_DTYPE_I32 = 6,
    SLIMCV_DTYPE_F32 = 9,
    SLIMCV_DTYPE_F64 = 10
} slimcv_c_dtype_t;

typedef enum slimcv_border_mode_t {
    SLIMCV_BORDER_REFLECT = 0,
    SLIMCV_BORDER_CONSTANT = 1,
    SLIMCV_BORDER_NEAREST = 2,
    SLIMCV_BORDER_MIRROR = 3,
    SLIMCV_BORDER_WRAP = 4
} slimcv_border_mode_t;

typedef struct slimcv_array_view_t {
    void* data;
    size_t rows;
    size_t cols;
    size_t channels;
    slimcv_c_dtype_t dtype;
} slimcv_array_view_t;

/* -------------------------------------------------------------------------- */
/* Core array / image operations                                              */
/* -------------------------------------------------------------------------- */

SLIMCV_C_API slimcv_status_t slimcv_rgb2gray_f64(
    const double* rgb,
    double* gray,
    size_t height,
    size_t width);

SLIMCV_C_API slimcv_status_t slimcv_gaussian_f64(
    const double* src,
    double* dst,
    size_t height,
    size_t width,
    double sigma,
    int reflect_border);

SLIMCV_C_API slimcv_status_t slimcv_sobel_f64(
    const double* src,
    double* dst,
    size_t height,
    size_t width);

SLIMCV_C_API slimcv_status_t slimcv_resize_f64(
    const double* src,
    size_t src_h,
    size_t src_w,
    double* dst,
    size_t dst_h,
    size_t dst_w,
    size_t channels);

SLIMCV_C_API slimcv_status_t slimcv_remap_f32(
    const float* src,
    size_t src_h,
    size_t src_w,
    size_t channels,
    const float* map_y,
    const float* map_x,
    float* dst,
    size_t dst_h,
    size_t dst_w,
    int interp_bilinear,
    int border_mode,
    float cval);

SLIMCV_C_API slimcv_status_t slimcv_distance_transform_edt_f64(
    const uint8_t* mask,
    double* dist,
    size_t height,
    size_t width);

SLIMCV_C_API slimcv_status_t slimcv_stereo_sgm_u8(
    const uint8_t* left,
    const uint8_t* right,
    float* disp,
    size_t height,
    size_t width,
    int min_disp,
    int num_disp,
    int block_size,
    int p1,
    int p2);

SLIMCV_C_API slimcv_status_t slimcv_solve_pnp_sqpnp(
    const double* object_pts,
    const double* image_pts,
    size_t n_pts,
    const double K[9],
    const double* dist,
    size_t dist_len,
    double rvec_out[3],
    double tvec_out[3]);

/* -------------------------------------------------------------------------- */
/* Opaque handle: Image Pipeline                                              */
/* -------------------------------------------------------------------------- */

typedef struct slimcv_pipeline_t slimcv_pipeline_t;

typedef enum slimcv_pipeline_opcode_t {
    SLIMCV_OP_RGB2GRAY = 0,
    SLIMCV_OP_GAUSSIAN = 1,
    SLIMCV_OP_SOBEL = 2,
    SLIMCV_OP_SCALE = 3,
    SLIMCV_OP_ADD = 4,
    SLIMCV_OP_CLAMP = 5,
    SLIMCV_OP_BOX_FILTER = 6,
    SLIMCV_OP_IIR_GAUSSIAN = 7
} slimcv_pipeline_opcode_t;

typedef struct slimcv_pipeline_op_t {
    slimcv_pipeline_opcode_t op;
    double parameter;
    int border_reflect;
} slimcv_pipeline_op_t;

SLIMCV_C_API slimcv_pipeline_t* slimcv_pipeline_create(void);
SLIMCV_C_API void slimcv_pipeline_destroy(slimcv_pipeline_t* pipe);

SLIMCV_C_API slimcv_status_t slimcv_pipeline_run_rgb_sobel_f64(
    slimcv_pipeline_t* pipe,
    const double* rgb,
    double* dst,
    size_t height,
    size_t width,
    double gaussian_sigma);

SLIMCV_C_API slimcv_status_t slimcv_pipeline_run(
    slimcv_pipeline_t* pipe,
    const slimcv_array_view_t* src,
    const slimcv_pipeline_op_t* ops,
    size_t num_ops,
    void* dst,
    size_t dst_bytes);

/* -------------------------------------------------------------------------- */
/* Opaque handle: Sparse TSDF Volume                                          */
/* -------------------------------------------------------------------------- */

typedef struct slimcv_tsdf_t slimcv_tsdf_t;

SLIMCV_C_API slimcv_tsdf_t* slimcv_tsdf_create(
    double voxel_size,
    double sdf_trunc,
    int block_size);

SLIMCV_C_API void slimcv_tsdf_destroy(slimcv_tsdf_t* vol);

SLIMCV_C_API slimcv_status_t slimcv_tsdf_integrate(
    slimcv_tsdf_t* vol,
    const double* depth,
    size_t height,
    size_t width,
    const double K[9],
    const double pose[16],
    const double* rgb,
    double depth_scale,
    double depth_trunc);

SLIMCV_C_API slimcv_status_t slimcv_tsdf_num_blocks(
    const slimcv_tsdf_t* vol,
    size_t* out_blocks);

/* -------------------------------------------------------------------------- */
/* Opaque handle: Multi-Object Tracker                                        */
/* -------------------------------------------------------------------------- */

typedef struct slimcv_mot_t slimcv_mot_t;

SLIMCV_C_API slimcv_mot_t* slimcv_mot_create(
    int max_age,
    int min_hits,
    double iou_threshold,
    double high_thresh,
    double low_thresh);

SLIMCV_C_API void slimcv_mot_destroy(slimcv_mot_t* mot);

SLIMCV_C_API slimcv_status_t slimcv_mot_update(
    slimcv_mot_t* mot,
    const double* detections,
    size_t n_dets,
    const double* scores,
    double* tracks_out,
    size_t max_tracks,
    size_t* out_count);

#ifdef __cplusplus
}
#endif

#endif /* SLIMCV_C_H */
