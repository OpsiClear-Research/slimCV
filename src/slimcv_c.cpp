#include "slimcv/slimcv_c.h"

#include "slimcv/calib3d.hpp"
#include "slimcv/convert.hpp"
#include "slimcv/distance_transform.hpp"
#include "slimcv/gaussian_nd.hpp"
#include "slimcv/image.hpp"
#include "slimcv/pipeline_image.hpp"
#include "slimcv/remap.hpp"
#include "slimcv/stereo.hpp"
#include "slimcv/tracking_mot_video.hpp"
#include "slimcv/vision3d_tsdf.hpp"
#include "slimcv/windowed_resample.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <limits>
#include <new>
#include <span>
#include <stdexcept>
#include <vector>

struct slimcv_pipeline_t {
    slimcv::pipeline::ImageEngine engine;
};

struct slimcv_tsdf_t {
    slimcv::vision3d::TSDFVolume volume;

    slimcv_tsdf_t(double voxel_size, double sdf_trunc, int block_size)
        : volume(voxel_size, sdf_trunc, block_size) {}
};

struct slimcv_mot_t {
    slimcv::tracking::MultiObjectTracker tracker;

    slimcv_mot_t(
        int max_age,
        int min_hits,
        double iou_threshold,
        double high_thresh,
        double low_thresh)
        : tracker(max_age, min_hits, iou_threshold, high_thresh, low_thresh) {}
};

namespace {

thread_local char g_last_error[512] = "";

void clear_error() noexcept {
    g_last_error[0] = '\0';
}

slimcv_status_t set_error(slimcv_status_t code, const char* msg) noexcept {
    std::snprintf(g_last_error, sizeof(g_last_error), "%s", msg ? msg : "unknown error");
    return code;
}

template <class Fn>
slimcv_status_t guard_call(Fn&& fn) noexcept {
    clear_error();
    try {
        return fn();
    } catch (const std::bad_alloc&) {
        return set_error(SLIMCV_ERR_OOM, "out of memory");
    } catch (const std::invalid_argument& e) {
        return set_error(SLIMCV_ERR_INVALID_ARG, e.what());
    } catch (const std::domain_error& e) {
        return set_error(SLIMCV_ERR_INVALID_ARG, e.what());
    } catch (const std::length_error& e) {
        return set_error(SLIMCV_ERR_INVALID_ARG, e.what());
    } catch (const std::out_of_range& e) {
        return set_error(SLIMCV_ERR_INVALID_ARG, e.what());
    } catch (const std::overflow_error& e) {
        return set_error(SLIMCV_ERR_INVALID_ARG, e.what());
    } catch (const std::exception& e) {
        return set_error(SLIMCV_ERR_RUNTIME, e.what());
    } catch (...) {
        return set_error(SLIMCV_ERR_RUNTIME, "unknown C++ exception");
    }
}

slimcv::GaussianBorder to_gaussian_border(int border_mode) {
    switch (border_mode) {
    case SLIMCV_BORDER_REFLECT: return slimcv::GaussianBorder::reflect;
    case SLIMCV_BORDER_CONSTANT: return slimcv::GaussianBorder::constant;
    case SLIMCV_BORDER_NEAREST: return slimcv::GaussianBorder::nearest;
    case SLIMCV_BORDER_MIRROR: return slimcv::GaussianBorder::mirror;
    case SLIMCV_BORDER_WRAP: return slimcv::GaussianBorder::wrap;
    default:
        throw std::invalid_argument("invalid border_mode");
    }
}

slimcv::pipeline::DType to_pipeline_dtype(slimcv_c_dtype_t dtype) {
    switch (dtype) {
    case SLIMCV_DTYPE_U8: return slimcv::pipeline::DType::u8;
    case SLIMCV_DTYPE_F32: return slimcv::pipeline::DType::f32;
    case SLIMCV_DTYPE_F64: return slimcv::pipeline::DType::f64;
    case SLIMCV_DTYPE_I32:
        throw std::invalid_argument("pipeline does not support SLIMCV_DTYPE_I32");
    default:
        throw std::invalid_argument("invalid slimcv_c_dtype_t");
    }
}

slimcv::pipeline::Transform to_pipeline_transform(const slimcv_pipeline_op_t& op) {
    const slimcv::Border border =
        op.border_reflect ? slimcv::Border::reflect : slimcv::Border::nearest;
    slimcv::pipeline::Transform t{};
    t.border = border;
    t.parameter = op.parameter;
    switch (op.op) {
    case SLIMCV_OP_RGB2GRAY:
        t.op = slimcv::pipeline::Op::rgb2gray;
        t.parameter = 0.0;
        return t;
    case SLIMCV_OP_GAUSSIAN:
        t.op = slimcv::pipeline::Op::gaussian;
        return t;
    case SLIMCV_OP_SOBEL:
        t.op = slimcv::pipeline::Op::sobel;
        t.parameter = 0.0;
        return t;
    case SLIMCV_OP_SCALE:
        t.op = slimcv::pipeline::Op::scale;
        return t;
    case SLIMCV_OP_ADD:
        t.op = slimcv::pipeline::Op::add;
        return t;
    case SLIMCV_OP_CLAMP:
        t.op = slimcv::pipeline::Op::clamp;
        t.parameter = 0.0;
        return t;
    case SLIMCV_OP_BOX_FILTER:
        t.op = slimcv::pipeline::Op::box_filter;
        return t;
    case SLIMCV_OP_IIR_GAUSSIAN:
        t.op = slimcv::pipeline::Op::iir_gaussian;
        return t;
    default:
        throw std::invalid_argument("invalid slimcv_pipeline_opcode_t");
    }
}

} // namespace

extern "C" {

const char* slimcv_last_error(void) {
    return g_last_error;
}

const char* slimcv_abi_version(void) {
    return "1.0.0";
}

slimcv_status_t slimcv_rgb2gray_f64(
    const double* rgb,
    double* gray,
    size_t height,
    size_t width) {
    return guard_call([&]() -> slimcv_status_t {
        if (!rgb || !gray) {
            return set_error(SLIMCV_ERR_NULL, "slimcv_rgb2gray_f64: null pointer argument");
        }
        slimcv::rgb2gray_into(rgb, gray, height, width);
        return SLIMCV_OK;
    });
}

slimcv_status_t slimcv_gaussian_f64(
    const double* src,
    double* dst,
    size_t height,
    size_t width,
    double sigma,
    int reflect_border) {
    return guard_call([&]() -> slimcv_status_t {
        if (!src || !dst) {
            return set_error(SLIMCV_ERR_NULL, "slimcv_gaussian_f64: null pointer argument");
        }
        const slimcv::Border border =
            reflect_border ? slimcv::Border::reflect : slimcv::Border::nearest;
        slimcv::gaussian_into(src, dst, height, width, sigma, border);
        return SLIMCV_OK;
    });
}

slimcv_status_t slimcv_sobel_f64(
    const double* src,
    double* dst,
    size_t height,
    size_t width) {
    return guard_call([&]() -> slimcv_status_t {
        if (!src || !dst) {
            return set_error(SLIMCV_ERR_NULL, "slimcv_sobel_f64: null pointer argument");
        }
        slimcv::sobel_into(src, dst, height, width);
        return SLIMCV_OK;
    });
}

slimcv_status_t slimcv_resize_f64(
    const double* src,
    size_t src_h,
    size_t src_w,
    double* dst,
    size_t dst_h,
    size_t dst_w,
    size_t channels) {
    return guard_call([&]() -> slimcv_status_t {
        if (!src || !dst) {
            return set_error(SLIMCV_ERR_NULL, "slimcv_resize_f64: null pointer argument");
        }
        slimcv::WindowedResampleOptions opts;
        opts.kernel = slimcv::ResampleKernel::bilinear;
        opts.premultiply_alpha = false;
        slimcv::windowed_resample_into(
            src, dst, slimcv::PixelType::float64,
            src_h, src_w, dst_h, dst_w, channels, opts);
        return SLIMCV_OK;
    });
}

slimcv_status_t slimcv_remap_f32(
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
    float cval) {
    return guard_call([&]() -> slimcv_status_t {
        if (!src || !map_y || !map_x || !dst) {
            return set_error(SLIMCV_ERR_NULL, "slimcv_remap_f32: null pointer argument");
        }
        slimcv::RemapOptions opts;
        opts.order = interp_bilinear ? slimcv::RemapOrder::linear : slimcv::RemapOrder::nearest;
        opts.border = to_gaussian_border(border_mode);
        opts.cval = static_cast<double>(cval);
        opts.prefilter = false;
        const bool ok = slimcv::remap_2d_into(
            src, map_y, map_x, dst,
            slimcv::PixelType::float32,
            slimcv::PixelType::float32,
            slimcv::PixelType::float32,
            src_h, src_w, channels, dst_h, dst_w, opts);
        if (!ok) {
            return set_error(SLIMCV_ERR_INVALID_ARG, "slimcv_remap_f32: invalid geometry or arguments");
        }
        return SLIMCV_OK;
    });
}

slimcv_status_t slimcv_distance_transform_edt_f64(
    const uint8_t* mask,
    double* dist,
    size_t height,
    size_t width) {
    return guard_call([&]() -> slimcv_status_t {
        if (!mask || !dist) {
            return set_error(SLIMCV_ERR_NULL, "slimcv_distance_transform_edt_f64: null pointer argument");
        }
        if (height == 0 || width == 0) {
            return set_error(SLIMCV_ERR_INVALID_ARG, "slimcv_distance_transform_edt_f64: height and width must be positive");
        }
        const std::array<std::size_t, 2> shape{height, width};
        slimcv::distance_transform_edt_into(mask, shape, {}, dist);
        return SLIMCV_OK;
    });
}

slimcv_status_t slimcv_stereo_sgm_u8(
    const uint8_t* left,
    const uint8_t* right,
    float* disp,
    size_t height,
    size_t width,
    int min_disp,
    int num_disp,
    int block_size,
    int p1,
    int p2) {
    return guard_call([&]() -> slimcv_status_t {
        if (!left || !right || !disp) {
            return set_error(SLIMCV_ERR_NULL, "slimcv_stereo_sgm_u8: null pointer argument");
        }
        if (height == 0 || width == 0) {
            return set_error(SLIMCV_ERR_INVALID_ARG, "slimcv_stereo_sgm_u8: height and width must be positive");
        }
        if (num_disp <= 0 || block_size < 1 || p1 < 0 || p2 < p1) {
            return set_error(SLIMCV_ERR_INVALID_ARG, "slimcv_stereo_sgm_u8: invalid SGM parameters");
        }
        if (height > (std::numeric_limits<std::size_t>::max)() / width) {
            return set_error(SLIMCV_ERR_INVALID_ARG, "slimcv_stereo_sgm_u8: image dimensions overflow");
        }
        slimcv::StereoSgmOptions opts;
        opts.min_disparity = min_disp;
        opts.num_disparities = num_disp;
        opts.P1 = p1;
        opts.P2 = p2;
        opts.census_radius = (block_size >= 3) ? (block_size / 2) : 1;

        const std::size_t n = height * width;
        std::vector<double> tmp(n);
        if (!slimcv::stereo_sgm_into(left, right, height, width, tmp.data(), opts)) {
            return set_error(SLIMCV_ERR_INVALID_ARG, "slimcv_stereo_sgm_u8: stereo_sgm_into rejected inputs");
        }
        for (std::size_t i = 0; i < n; ++i) {
            disp[i] = static_cast<float>(tmp[i]);
        }
        return SLIMCV_OK;
    });
}

slimcv_status_t slimcv_solve_pnp_sqpnp(
    const double* object_pts,
    const double* image_pts,
    size_t n_pts,
    const double K[9],
    const double* dist,
    size_t dist_len,
    double rvec_out[3],
    double tvec_out[3]) {
    return guard_call([&]() -> slimcv_status_t {
        if (!object_pts || !image_pts || !K || !rvec_out || !tvec_out) {
            return set_error(SLIMCV_ERR_NULL, "slimcv_solve_pnp_sqpnp: null pointer argument");
        }
        if (dist_len > 0 && !dist) {
            return set_error(SLIMCV_ERR_NULL, "slimcv_solve_pnp_sqpnp: null dist pointer with nonzero dist_len");
        }
        if (n_pts < 3) {
            return set_error(SLIMCV_ERR_INVALID_ARG, "slimcv_solve_pnp_sqpnp: requires at least 3 points");
        }
        const std::span<const double> dist_span =
            (dist_len > 0) ? std::span<const double>(dist, dist_len) : std::span<const double>{};
        const slimcv::calib3d::PnpResult res = slimcv::calib3d::solve_pnp_sqpnp(
            object_pts, image_pts, n_pts, K, dist_span);
        if (!res.success) {
            return set_error(SLIMCV_ERR_RUNTIME, "slimcv_solve_pnp_sqpnp: solver failed to converge");
        }
        for (int i = 0; i < 3; ++i) {
            rvec_out[i] = res.rvec[static_cast<std::size_t>(i)];
            tvec_out[i] = res.tvec[static_cast<std::size_t>(i)];
        }
        return SLIMCV_OK;
    });
}

slimcv_pipeline_t* slimcv_pipeline_create(void) {
    clear_error();
    try {
        return new slimcv_pipeline_t();
    } catch (const std::bad_alloc&) {
        set_error(SLIMCV_ERR_OOM, "out of memory creating slimcv_pipeline_t");
        return nullptr;
    } catch (const std::exception& e) {
        set_error(SLIMCV_ERR_RUNTIME, e.what());
        return nullptr;
    } catch (...) {
        set_error(SLIMCV_ERR_RUNTIME, "unknown error creating slimcv_pipeline_t");
        return nullptr;
    }
}

void slimcv_pipeline_destroy(slimcv_pipeline_t* pipe) {
    delete pipe;
}

slimcv_status_t slimcv_pipeline_run_rgb_sobel_f64(
    slimcv_pipeline_t* pipe,
    const double* rgb,
    double* dst,
    size_t height,
    size_t width,
    double gaussian_sigma) {
    return guard_call([&]() -> slimcv_status_t {
        if (!pipe || !rgb || !dst) {
            return set_error(SLIMCV_ERR_NULL, "slimcv_pipeline_run_rgb_sobel_f64: null pointer argument");
        }
        if (!std::isfinite(gaussian_sigma) || gaussian_sigma < 0.0) {
            return set_error(SLIMCV_ERR_INVALID_ARG, "slimcv_pipeline_run_rgb_sobel_f64: sigma must be finite and non-negative");
        }
        const slimcv::pipeline::View view{
            rgb, height, width, 3, slimcv::pipeline::DType::f64
        };
        std::vector<slimcv::pipeline::Transform> ops;
        ops.push_back(slimcv::pipeline::Transform{slimcv::pipeline::Op::rgb2gray});
        if (gaussian_sigma > 0.0) {
            slimcv::pipeline::Transform g{};
            g.op = slimcv::pipeline::Op::gaussian;
            g.parameter = gaussian_sigma;
            g.border = slimcv::Border::reflect;
            ops.push_back(g);
        }
        ops.push_back(slimcv::pipeline::Transform{slimcv::pipeline::Op::sobel});
        pipe->engine.run_into(view, ops, dst);
        return SLIMCV_OK;
    });
}

slimcv_status_t slimcv_pipeline_run(
    slimcv_pipeline_t* pipe,
    const slimcv_array_view_t* src,
    const slimcv_pipeline_op_t* ops,
    size_t num_ops,
    void* dst,
    size_t dst_bytes) {
    return guard_call([&]() -> slimcv_status_t {
        if (!pipe || !src || !dst || !src->data) {
            return set_error(SLIMCV_ERR_NULL, "slimcv_pipeline_run: null pointer argument");
        }
        if (num_ops > 0 && !ops) {
            return set_error(SLIMCV_ERR_NULL, "slimcv_pipeline_run: null ops array with nonzero num_ops");
        }
        const slimcv::pipeline::View view{
            src->data, src->rows, src->cols, src->channels, to_pipeline_dtype(src->dtype)
        };
        std::vector<slimcv::pipeline::Transform> transforms;
        transforms.reserve(num_ops);
        for (size_t i = 0; i < num_ops; ++i) {
            transforms.push_back(to_pipeline_transform(ops[i]));
        }
        const slimcv::pipeline::View out_spec =
            slimcv::pipeline::ImageEngine::output_spec(view, transforms);
        const std::size_t required = slimcv::pipeline::ImageEngine::byte_size(out_spec);
        if (dst_bytes < required) {
            return set_error(SLIMCV_ERR_INVALID_ARG, "slimcv_pipeline_run: dst_bytes smaller than required output size");
        }
        pipe->engine.run_into(view, transforms, dst);
        return SLIMCV_OK;
    });
}

slimcv_tsdf_t* slimcv_tsdf_create(
    double voxel_size,
    double sdf_trunc,
    int block_size) {
    clear_error();
    try {
        return new slimcv_tsdf_t(voxel_size, sdf_trunc, block_size);
    } catch (const std::bad_alloc&) {
        set_error(SLIMCV_ERR_OOM, "out of memory creating slimcv_tsdf_t");
        return nullptr;
    } catch (const std::invalid_argument& e) {
        set_error(SLIMCV_ERR_INVALID_ARG, e.what());
        return nullptr;
    } catch (const std::exception& e) {
        set_error(SLIMCV_ERR_RUNTIME, e.what());
        return nullptr;
    } catch (...) {
        set_error(SLIMCV_ERR_RUNTIME, "unknown error creating slimcv_tsdf_t");
        return nullptr;
    }
}

void slimcv_tsdf_destroy(slimcv_tsdf_t* vol) {
    delete vol;
}

slimcv_status_t slimcv_tsdf_integrate(
    slimcv_tsdf_t* vol,
    const double* depth,
    size_t height,
    size_t width,
    const double K[9],
    const double pose[16],
    const double* rgb,
    double depth_scale,
    double depth_trunc) {
    return guard_call([&]() -> slimcv_status_t {
        if (!vol || !depth || !K || !pose) {
            return set_error(SLIMCV_ERR_NULL, "slimcv_tsdf_integrate: null pointer argument");
        }
        vol->volume.integrate(depth, height, width, K, pose, rgb, depth_scale, depth_trunc);
        return SLIMCV_OK;
    });
}

slimcv_status_t slimcv_tsdf_num_blocks(
    const slimcv_tsdf_t* vol,
    size_t* out_blocks) {
    return guard_call([&]() -> slimcv_status_t {
        if (!vol || !out_blocks) {
            return set_error(SLIMCV_ERR_NULL, "slimcv_tsdf_num_blocks: null pointer argument");
        }
        *out_blocks = vol->volume.num_blocks();
        return SLIMCV_OK;
    });
}

slimcv_mot_t* slimcv_mot_create(
    int max_age,
    int min_hits,
    double iou_threshold,
    double high_thresh,
    double low_thresh) {
    clear_error();
    try {
        return new slimcv_mot_t(max_age, min_hits, iou_threshold, high_thresh, low_thresh);
    } catch (const std::bad_alloc&) {
        set_error(SLIMCV_ERR_OOM, "out of memory creating slimcv_mot_t");
        return nullptr;
    } catch (const std::invalid_argument& e) {
        set_error(SLIMCV_ERR_INVALID_ARG, e.what());
        return nullptr;
    } catch (const std::exception& e) {
        set_error(SLIMCV_ERR_RUNTIME, e.what());
        return nullptr;
    } catch (...) {
        set_error(SLIMCV_ERR_RUNTIME, "unknown error creating slimcv_mot_t");
        return nullptr;
    }
}

void slimcv_mot_destroy(slimcv_mot_t* mot) {
    delete mot;
}

slimcv_status_t slimcv_mot_update(
    slimcv_mot_t* mot,
    const double* detections,
    size_t n_dets,
    const double* scores,
    double* tracks_out,
    size_t max_tracks,
    size_t* out_count) {
    return guard_call([&]() -> slimcv_status_t {
        if (!mot || !out_count) {
            return set_error(SLIMCV_ERR_NULL, "slimcv_mot_update: null pointer argument");
        }
        if (n_dets > 0 && !detections) {
            return set_error(SLIMCV_ERR_NULL, "slimcv_mot_update: null detections with nonzero n_dets");
        }
        if (max_tracks > 0 && !tracks_out) {
            return set_error(SLIMCV_ERR_NULL, "slimcv_mot_update: null tracks_out with nonzero max_tracks");
        }
        const std::vector<double> tracks = mot->tracker.update(detections, n_dets, scores);
        const std::size_t total = tracks.size() / 6;
        *out_count = total;
        const std::size_t to_copy = std::min(total, max_tracks);
        if (to_copy > 0) {
            std::copy_n(tracks.data(), to_copy * 6, tracks_out);
        }
        return SLIMCV_OK;
    });
}

} /* extern "C" */
