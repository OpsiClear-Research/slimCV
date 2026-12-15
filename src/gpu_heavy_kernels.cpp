#include "slimcv/gpu_heavy_kernels.hpp"
#include "checked_math.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

#if !defined(__EMSCRIPTEN__)

#include "pipeline_vulkan_detail.hpp"

#if defined(SLIMCV_PIPELINE_CUDA) && SLIMCV_PIPELINE_CUDA
#ifndef CUDA_API_PER_THREAD_DEFAULT_STREAM
#define CUDA_API_PER_THREAD_DEFAULT_STREAM 1
#endif
#include <cuda.h>
#include <nvrtc.h>
#include <cfenv>
#if defined(__SSE__) || defined(_M_X64)
#include <xmmintrin.h>
#endif
#endif

#endif // !defined(__EMSCRIPTEN__)

namespace slimcv::gpu_heavy {
namespace {

#if !defined(__EMSCRIPTEN__) && ((defined(SLIMCV_PIPELINE_CUDA) && SLIMCV_PIPELINE_CUDA) || \
                                 !defined(SLIMCV_PIPELINE_VULKAN) || SLIMCV_PIPELINE_VULKAN)

inline std::vector<std::int32_t> make_dis_patch_starts(std::size_t dim, int patch_size, int stride) {
    const std::size_t ps = static_cast<std::size_t>(patch_size);
    const std::size_t st = static_cast<std::size_t>(stride);
    std::vector<std::int32_t> starts;
    if (dim <= ps) {
        starts.push_back(0);
        return starts;
    }
    const std::size_t limit = dim - ps;
    for (std::size_t p = 0; p < limit; p += st) {
        starts.push_back(static_cast<std::int32_t>(p));
    }
    if (starts.empty() || starts.back() != static_cast<std::int32_t>(limit)) {
        starts.push_back(static_cast<std::int32_t>(limit));
    }
    return starts;
}

// =============================================================================
// CUDA NVRTC Backend
// =============================================================================
#if defined(SLIMCV_PIPELINE_CUDA) && SLIMCV_PIPELINE_CUDA

bool cuda_supported_fp() noexcept {
    if (std::fegetround() != FE_TONEAREST) return false;
#if defined(__SSE__) || defined(_M_X64)
    if (_mm_getcsr() & 0xe040) return false;
#elif defined(__aarch64__)
    std::uint64_t fpcr = 0;
    __asm__ volatile("mrs %0, fpcr" : "=r"(fpcr));
    if (fpcr & (1ULL << 24)) return false;
#endif
    return true;
}

struct ScopedCuMem {
    CUdeviceptr ptr{};
    ~ScopedCuMem() { reset(); }
    ScopedCuMem() = default;
    ScopedCuMem(const ScopedCuMem&) = delete;
    ScopedCuMem& operator=(const ScopedCuMem&) = delete;

    void reset() noexcept {
        if (ptr) {
            cuMemFree(ptr);
            ptr = 0;
        }
    }
    bool alloc(std::size_t bytes) noexcept {
        reset();
        const std::size_t sz = std::max<std::size_t>(bytes, 16);
        return cuMemAlloc(&ptr, sz) == CUDA_SUCCESS;
    }
    bool upload(const void* src, std::size_t bytes, CUstream stream) noexcept {
        if (bytes == 0) return true;
        return cuMemcpyHtoDAsync(ptr, src, bytes, stream) == CUDA_SUCCESS;
    }
    bool download(void* dst, std::size_t bytes, CUstream stream) const noexcept {
        if (bytes == 0) return true;
        return cuMemcpyDtoHAsync(dst, ptr, bytes, stream) == CUDA_SUCCESS;
    }
};

struct ScopedCuStream {
    CUstream stream{};
    ~ScopedCuStream() {
        if (stream) cuStreamDestroy(stream);
    }
    bool create() noexcept {
        return cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING) == CUDA_SUCCESS;
    }
};

struct CuContextGuard {
    bool active = false;
    bool pushed = false;

    static bool uncaptured() noexcept {
        CUstreamCaptureStatus status{};
        return cuStreamIsCapturing(CU_STREAM_PER_THREAD, &status) == CUDA_SUCCESS &&
               status == CU_STREAM_CAPTURE_STATUS_NONE;
    }

    explicit CuContextGuard(CUcontext ctx) noexcept {
        CUcontext prev{};
        if (!ctx || cuCtxGetCurrent(&prev) != CUDA_SUCCESS) return;
        if (prev != ctx) {
            if ((prev && !uncaptured()) || cuCtxPushCurrent(ctx) != CUDA_SUCCESS) return;
            pushed = true;
        }
        active = true;
    }
    ~CuContextGuard() {
        CUcontext prev{};
        if (pushed) cuCtxPopCurrent(&prev);
    }
    CuContextGuard(const CuContextGuard&) = delete;
    CuContextGuard& operator=(const CuContextGuard&) = delete;
};

constexpr const char kHeavyCudaSrc0[] = R"CUDA(
__device__ __forceinline__ double load_f32_f64(const void* p, int idx, int is_f64) {
    return is_f64 ? static_cast<const double*>(p)[idx]
                  : static_cast<double>(static_cast<const float*>(p)[idx]);
}

__device__ __forceinline__ void store_f32_f64(void* p, int idx, int is_f64, double v) {
    if (is_f64) static_cast<double*>(p)[idx] = v;
    else static_cast<float*>(p)[idx] = static_cast<float>(v);
}

__device__ __forceinline__ float sample_bilinear_f32_dev(
    const float* img, int h, int w, float x, float y) {
    const float max_x = static_cast<float>(w - 1);
    const float max_y = static_cast<float>(h - 1);
    const float cx = x < 0.0f ? 0.0f : (x > max_x ? max_x : x);
    const float cy = y < 0.0f ? 0.0f : (y > max_y ? max_y : y);
    const int x0 = static_cast<int>(cx);
    const int y0 = static_cast<int>(cy);
    const int x1 = (x0 + 1 < w) ? (x0 + 1) : x0;
    const int y1 = (y0 + 1 < h) ? (y0 + 1) : y0;
    const float fx = cx - static_cast<float>(x0);
    const float fy = cy - static_cast<float>(y0);
    const float i00 = img[y0 * w + x0];
    const float i10 = img[y0 * w + x1];
    const float i01 = img[y1 * w + x0];
    const float i11 = img[y1 * w + x1];
    const float a = i00 * (1.0f - fx) + i10 * fx;
    const float b = i01 * (1.0f - fx) + i11 * fx;
    return a * (1.0f - fy) + b * fy;
}

__device__ __forceinline__ double sample_bilinear_f64_dev(
    const double* img, int h, int w, double u, double v) {
    int x0 = static_cast<int>(floor(u));
    int y0 = static_cast<int>(floor(v));
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x0 >= w) x0 = w - 1;
    if (y0 >= h) y0 = h - 1;
    const int x1 = (x0 + 1 < w) ? (x0 + 1) : x0;
    const int y1 = (y0 + 1 < h) ? (y0 + 1) : y0;
    const double fx = u - static_cast<double>(x0);
    const double fy = v - static_cast<double>(y0);
    const double i00 = img[y0 * w + x0];
    const double i10 = img[y0 * w + x1];
    const double i01 = img[y1 * w + x0];
    const double i11 = img[y1 * w + x1];
    const double i0 = i00 + (i10 - i00) * fx;
    const double i1 = i01 + (i11 - i01) * fx;
    return i0 + (i1 - i0) * fy;
}

__device__ __forceinline__ bool is_finite_d(double x) {
    return (__double_as_longlong(x) & 0x7ff0000000000000LL) != 0x7ff0000000000000LL;
}

__device__ __forceinline__ bool is_finite_f(float x) {
    return (__float_as_int(x) & 0x7f800000) != 0x7f800000;
}

// -----------------------------------------------------------------------------
// 1. Guided Filter Kernels
// -----------------------------------------------------------------------------
extern "C" __global__ void gf_prepare_guide_kernel(
    const void* guide, double* planes,
    int full_h, int full_w, int sub_h, int sub_w,
    int guide_ch, int subsample, int is_f64) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = sub_h * sub_w;
    if (idx >= n) return;
    const int y = idx / sub_w;
    const int x = idx % sub_w;

    double g[3] = {0.0, 0.0, 0.0};
    if (subsample > 1) {
        const double sy = static_cast<double>(full_h) / static_cast<double>(sub_h);
        const double sx = static_cast<double>(full_w) / static_cast<double>(sub_w);
        double fy = (static_cast<double>(y) + 0.5) * sy - 0.5;
        double fx = (static_cast<double>(x) + 0.5) * sx - 0.5;
        if (fy < 0.0) fy = 0.0;
        if (fy > static_cast<double>(full_h - 1)) fy = static_cast<double>(full_h - 1);
        if (fx < 0.0) fx = 0.0;
        if (fx > static_cast<double>(full_w - 1)) fx = static_cast<double>(full_w - 1);
        const int iy0 = static_cast<int>(floor(fy));
        const int ix0 = static_cast<int>(floor(fx));
        const int iy1 = (iy0 + 1 < full_h) ? (iy0 + 1) : iy0;
        const int ix1 = (ix0 + 1 < full_w) ? (ix0 + 1) : ix0;
        const double wy1 = fy - static_cast<double>(iy0);
        const double wx1 = fx - static_cast<double>(ix0);
        const double wy0 = 1.0 - wy1;
        const double wx0 = 1.0 - wx1;
        const double w00 = wy0 * wx0, w01 = wy0 * wx1, w10 = wy1 * wx0, w11 = wy1 * wx1;
        for (int m = 0; m < guide_ch; ++m) {
            const double v00 = load_f32_f64(guide, (iy0 * full_w + ix0) * guide_ch + m, is_f64);
            const double v01 = load_f32_f64(guide, (iy0 * full_w + ix1) * guide_ch + m, is_f64);
            const double v10 = load_f32_f64(guide, (iy1 * full_w + ix0) * guide_ch + m, is_f64);
            const double v11 = load_f32_f64(guide, (iy1 * full_w + ix1) * guide_ch + m, is_f64);
            g[m] = w00 * v00 + w01 * v01 + w10 * v10 + w11 * v11;
        }
    } else {
        for (int m = 0; m < guide_ch; ++m) {
            g[m] = load_f32_f64(guide, idx * guide_ch + m, is_f64);
        }
    }

    for (int m = 0; m < guide_ch; ++m) {
        planes[m * n + idx] = g[m];
    }
    if (guide_ch == 1) {
        planes[n + idx] = g[0] * g[0];
    } else {
        planes[3 * n + idx] = g[0] * g[0];
        planes[4 * n + idx] = g[0] * g[1];
        planes[5 * n + idx] = g[0] * g[2];
        planes[6 * n + idx] = g[1] * g[1];
        planes[7 * n + idx] = g[1] * g[2];
        planes[8 * n + idx] = g[2] * g[2];
    }
}

extern "C" __global__ void gf_prepare_src_kernel(
    const void* src, const double* I_planes, double* p_planes,
    int full_h, int full_w, int sub_h, int sub_w,
    int guide_ch, int src_ch, int sc_idx, int subsample, int is_f64) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = sub_h * sub_w;
    if (idx >= n) return;
    const int y = idx / sub_w;
    const int x = idx % sub_w;

    double pval = 0.0;
    if (subsample > 1) {
        const double sy = static_cast<double>(full_h) / static_cast<double>(sub_h);
        const double sx = static_cast<double>(full_w) / static_cast<double>(sub_w);
        double fy = (static_cast<double>(y) + 0.5) * sy - 0.5;
        double fx = (static_cast<double>(x) + 0.5) * sx - 0.5;
        if (fy < 0.0) fy = 0.0;
        if (fy > static_cast<double>(full_h - 1)) fy = static_cast<double>(full_h - 1);
        if (fx < 0.0) fx = 0.0;
        if (fx > static_cast<double>(full_w - 1)) fx = static_cast<double>(full_w - 1);
        const int iy0 = static_cast<int>(floor(fy));
        const int ix0 = static_cast<int>(floor(fx));
        const int iy1 = (iy0 + 1 < full_h) ? (iy0 + 1) : iy0;
        const int ix1 = (ix0 + 1 < full_w) ? (ix0 + 1) : ix0;
        const double wy1 = fy - static_cast<double>(iy0);
        const double wx1 = fx - static_cast<double>(ix0);
        const double wy0 = 1.0 - wy1;
        const double wx0 = 1.0 - wx1;
        const double v00 = load_f32_f64(src, (iy0 * full_w + ix0) * src_ch + sc_idx, is_f64);
        const double v01 = load_f32_f64(src, (iy0 * full_w + ix1) * src_ch + sc_idx, is_f64);
        const double v10 = load_f32_f64(src, (iy1 * full_w + ix0) * src_ch + sc_idx, is_f64);
        const double v11 = load_f32_f64(src, (iy1 * full_w + ix1) * src_ch + sc_idx, is_f64);
        pval = (wy0 * wx0) * v00 + (wy0 * wx1) * v01 + (wy1 * wx0) * v10 + (wy1 * wx1) * v11;
    } else {
        pval = load_f32_f64(src, idx * src_ch + sc_idx, is_f64);
    }

    p_planes[idx] = pval;
    for (int m = 0; m < guide_ch; ++m) {
        p_planes[(1 + m) * n + idx] = I_planes[m * n + idx] * pval;
    }
}

extern "C" __global__ void gf_box_mean_h_kernel(
    const double* src, double* dst, int n_planes, int h, int w, int r) {
    const int total_rows = n_planes * h;
    if (r <= 32) {
        const int gid = blockIdx.x * blockDim.x + threadIdx.x;
        const int total = total_rows * w;
        if (gid >= total) return;
        const int x = gid % w;
        const int row = gid / w;
        const double* rptr = src + row * w;
        const int lo = (x > r) ? (x - r) : 0;
        const int hi = (x + r + 1 < w) ? (x + r + 1) : w;
        double sum = 0.0;
        for (int k = lo; k < hi; ++k) sum += rptr[k];
        dst[gid] = sum / static_cast<double>(hi - lo);
    } else {
        const int row = blockIdx.x * blockDim.x + threadIdx.x;
        if (row >= total_rows) return;
        const double* rptr = src + row * w;
        double* optr = dst + row * w;
        const int init_hi = (r + 1 < w) ? (r + 1) : w;
        double sum = 0.0;
        for (int k = 0; k < init_hi; ++k) sum += rptr[k];
        optr[0] = sum / static_cast<double>(init_hi);
        for (int x = 1; x < w; ++x) {
            const int enter = x + r;
            const int leave = x - 1 - r;
            if (enter < w) sum += rptr[enter];
            if (leave >= 0) sum -= rptr[leave];
            const int lo = (x > r) ? (x - r) : 0;
            const int hi = (x + r + 1 < w) ? (x + r + 1) : w;
            optr[x] = sum / static_cast<double>(hi - lo);
        }
    }
}

extern "C" __global__ void gf_box_mean_v_kernel(
    const double* src, double* dst, int n_planes, int h, int w, int r) {
    const int n = h * w;
    if (r <= 32) {
        const int gid = blockIdx.x * blockDim.x + threadIdx.x;
        const int total = n_planes * n;
        if (gid >= total) return;
        const int p = gid / n;
        const int rem = gid % n;
        const int y = rem / w;
        const int x = rem % w;
        const double* base = src + p * n + x;
        const int lo = (y > r) ? (y - r) : 0;
        const int hi = (y + r + 1 < h) ? (y + r + 1) : h;
        double sum = 0.0;
        for (int k = lo; k < hi; ++k) sum += base[k * w];
        dst[gid] = sum / static_cast<double>(hi - lo);
    } else {
        const int col_id = blockIdx.x * blockDim.x + threadIdx.x;
        const int total_cols = n_planes * w;
        if (col_id >= total_cols) return;
        const int p = col_id / w;
        const int x = col_id % w;
        const double* sbase = src + p * n + x;
        double* dbase = dst + p * n + x;
        const int init_hi = (r + 1 < h) ? (r + 1) : h;
        double sum = 0.0;
        for (int k = 0; k < init_hi; ++k) sum += sbase[k * w];
        dbase[0] = sum / static_cast<double>(init_hi);
        for (int y = 1; y < h; ++y) {
            const int enter = y + r;
            const int leave = y - 1 - r;
            if (enter < h) sum += sbase[enter * w];
            if (leave >= 0) sum -= sbase[leave * w];
            const int lo = (y > r) ? (y - r) : 0;
            const int hi = (y + r + 1 < h) ? (y + r + 1) : h;
            dbase[y * w] = sum / static_cast<double>(hi - lo);
        }
    }
}

extern "C" __global__ void gf_solve_inv_cov_kernel(
    const double* mean_planes, double* inv_cov, int n, int guide_ch, double eps) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (guide_ch == 1) {
        const double m0 = mean_planes[i];
        const double m00 = mean_planes[n + i];
        double v = m00 - m0 * m0;
        if (v < 0.0) v = 0.0;
        v += eps;
        inv_cov[i] = (v > 1e-30) ? (1.0 / v) : 0.0;
    } else {
        const double m0 = mean_planes[0 * n + i];
        const double m1 = mean_planes[1 * n + i];
        const double m2 = mean_planes[2 * n + i];
        double s00 = mean_planes[3 * n + i] - m0 * m0;
        const double s01 = mean_planes[4 * n + i] - m0 * m1;
        const double s02 = mean_planes[5 * n + i] - m0 * m2;
        double s11 = mean_planes[6 * n + i] - m1 * m1;
        const double s12 = mean_planes[7 * n + i] - m1 * m2;
        double s22 = mean_planes[8 * n + i] - m2 * m2;
        if (s00 < 0.0) s00 = 0.0;
        if (s11 < 0.0) s11 = 0.0;
        if (s22 < 0.0) s22 = 0.0;
        s00 += eps; s11 += eps; s22 += eps;
        const double c00 = s11 * s22 - s12 * s12;
        const double c01 = s02 * s12 - s01 * s22;
        const double c02 = s01 * s12 - s02 * s11;
        const double c11 = s00 * s22 - s02 * s02;
        const double c12 = s01 * s02 - s00 * s12;
        const double c22 = s00 * s11 - s01 * s01;
        const double det = s00 * c00 + s01 * c01 + s02 * c02;
        if (fabs(det) > 1e-30) {
            const double inv_det = 1.0 / det;
            inv_cov[0 * n + i] = c00 * inv_det;
            inv_cov[1 * n + i] = c01 * inv_det;
            inv_cov[2 * n + i] = c02 * inv_det;
            inv_cov[3 * n + i] = c11 * inv_det;
            inv_cov[4 * n + i] = c12 * inv_det;
            inv_cov[5 * n + i] = c22 * inv_det;
        } else {
            for (int k = 0; k < 6; ++k) inv_cov[k * n + i] = 0.0;
        }
    }
}

extern "C" __global__ void gf_solve_ab_kernel(
    const double* mean_I, const double* inv_cov, const double* mean_p_ip,
    double* ab_planes, int n, int guide_ch) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double mp = mean_p_ip[i];
    if (guide_ch == 1) {
        const double m0 = mean_I[i];
        const double cov0 = mean_p_ip[n + i] - m0 * mp;
        const double a0 = cov0 * inv_cov[i];
        ab_planes[i] = a0;
        ab_planes[n + i] = mp - a0 * m0;
    } else {
        const double m0 = mean_I[0 * n + i];
        const double m1 = mean_I[1 * n + i];
        const double m2 = mean_I[2 * n + i];
        const double c0 = mean_p_ip[1 * n + i] - m0 * mp;
        const double c1 = mean_p_ip[2 * n + i] - m1 * mp;
        const double c2 = mean_p_ip[3 * n + i] - m2 * mp;
        const double iv0 = inv_cov[0 * n + i], iv1 = inv_cov[1 * n + i], iv2 = inv_cov[2 * n + i];
        const double iv3 = inv_cov[3 * n + i], iv4 = inv_cov[4 * n + i], iv5 = inv_cov[5 * n + i];
        const double a0 = iv0 * c0 + iv1 * c1 + iv2 * c2;
        const double a1 = iv1 * c0 + iv3 * c1 + iv4 * c2;
        const double a2 = iv2 * c0 + iv4 * c1 + iv5 * c2;
        ab_planes[0 * n + i] = a0;
        ab_planes[1 * n + i] = a1;
        ab_planes[2 * n + i] = a2;
        ab_planes[3 * n + i] = mp - (a0 * m0 + a1 * m1 + a2 * m2);
    }
}

extern "C" __global__ void gf_reconstruct_kernel(
    const double* mean_ab, const void* guide, void* dst,
    int full_h, int full_w, int sub_h, int sub_w,
    int guide_ch, int src_ch, int sc_idx, int subsample, int is_f64) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int full_n = full_h * full_w;
    if (i >= full_n) return;
    const int sub_n = sub_h * sub_w;

    double fa[3] = {0.0, 0.0, 0.0};
    double fb = 0.0;
    if (subsample > 1) {
        const int y = i / full_w;
        const int x = i % full_w;
        const double sy = static_cast<double>(sub_h) / static_cast<double>(full_h);
        const double sx = static_cast<double>(sub_w) / static_cast<double>(full_w);
        double fy = (static_cast<double>(y) + 0.5) * sy - 0.5;
        double fx = (static_cast<double>(x) + 0.5) * sx - 0.5;
        if (fy < 0.0) fy = 0.0;
        if (fy > static_cast<double>(sub_h - 1)) fy = static_cast<double>(sub_h - 1);
        if (fx < 0.0) fx = 0.0;
        if (fx > static_cast<double>(sub_w - 1)) fx = static_cast<double>(sub_w - 1);
        const int iy0 = static_cast<int>(floor(fy));
        const int ix0 = static_cast<int>(floor(fx));
        const int iy1 = (iy0 + 1 < sub_h) ? (iy0 + 1) : iy0;
        const int ix1 = (ix0 + 1 < sub_w) ? (ix0 + 1) : ix0;
        const double wy1 = fy - static_cast<double>(iy0);
        const double wx1 = fx - static_cast<double>(ix0);
        const double wy0 = 1.0 - wy1;
        const double wx0 = 1.0 - wx1;
        const double w00 = wy0 * wx0, w01 = wy0 * wx1, w10 = wy1 * wx0, w11 = wy1 * wx1;
        const int p00 = iy0 * sub_w + ix0;
        const int p01 = iy0 * sub_w + ix1;
        const int p10 = iy1 * sub_w + ix0;
        const int p11 = iy1 * sub_w + ix1;
        for (int m = 0; m < guide_ch; ++m) {
            const double* mp = mean_ab + m * sub_n;
            fa[m] = w00 * mp[p00] + w01 * mp[p01] + w10 * mp[p10] + w11 * mp[p11];
        }
        const double* bp = mean_ab + guide_ch * sub_n;
        fb = w00 * bp[p00] + w01 * bp[p01] + w10 * bp[p10] + w11 * bp[p11];
    } else {
        for (int m = 0; m < guide_ch; ++m) fa[m] = mean_ab[m * sub_n + i];
        fb = mean_ab[guide_ch * sub_n + i];
    }

    double q = fb;
    for (int m = 0; m < guide_ch; ++m) {
        q += fa[m] * load_f32_f64(guide, i * guide_ch + m, is_f64);
    }
    store_f32_f64(dst, i * src_ch + sc_idx, is_f64, q);
}
)CUDA";

constexpr const char kHeavyCudaSrc1[] = R"CUDA(
// -----------------------------------------------------------------------------
// 2. Bilateral Grid 3D Blur + Trilinear Slicing Kernels
// -----------------------------------------------------------------------------
extern "C" __global__ void bg_blur_axis_kernel(
    const double* src, double* dst,
    int gh, int gw, int gr, int stride_dim, int axis) {
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = gh * gw * gr * stride_dim;
    if (gid >= total) return;

    const int d = gid % stride_dim;
    const int cell = gid / stride_dim;
    const int r = cell % gr;
    const int yx = cell / gr;
    const int x = yx % gw;
    const int y = yx / gw;

    const int col_stride = gr * stride_dim;
    const int row_stride = gw * col_stride;
    const int coord = (axis == 0) ? r : ((axis == 1) ? x : y);
    const int dim_len = (axis == 0) ? gr : ((axis == 1) ? gw : gh);
    const int step = (axis == 0) ? stride_dim : ((axis == 1) ? col_stride : row_stride);

    double acc = 6.0 * src[gid];
    if (coord >= 2) acc += src[gid - 2 * step];
    if (coord >= 1) acc += 4.0 * src[gid - step];
    if (coord + 1 < dim_len) acc += 4.0 * src[gid + step];
    if (coord + 2 < dim_len) acc += src[gid + 2 * step];
    dst[gid] = acc * (1.0 / 16.0);
}

extern "C" __global__ void bg_slice_kernel(
    const double* grid_b, const double* range_val, const void* src, void* dst,
    int height, int width, int channels, int gw, int gr,
    double sigma_spatial, double sigma_range, double i_min, int is_f64) {
    const int pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= height * width) return;

    const int y = pix / width;
    const int x = pix % width;
    const int stride_dim = channels + 1;
    const int col_stride = gr * stride_dim;
    const int row_stride = gw * col_stride;

    const double fy = static_cast<double>(y) / sigma_spatial + 2.0;
    const int iy0 = static_cast<int>(floor(fy));
    const double ty = fy - static_cast<double>(iy0);
    const double wy[2] = {1.0 - ty, ty};

    const double fx = static_cast<double>(x) / sigma_spatial + 2.0;
    const int ix0 = static_cast<int>(floor(fx));
    const double tx = fx - static_cast<double>(ix0);
    const double wx[2] = {1.0 - tx, tx};

    const double fr = (range_val[pix] - i_min) / sigma_range + 2.0;
    const int ir0 = static_cast<int>(floor(fr));
    const double tr = fr - static_cast<double>(ir0);
    const double wr[2] = {1.0 - tr, tr};

    double weight = 0.0;
    for (int dy = 0; dy < 2; ++dy) {
        const int oy = (iy0 + dy) * row_stride;
        for (int dx = 0; dx < 2; ++dx) {
            const int oxy = oy + (ix0 + dx) * col_stride;
            const double wxy = wy[dy] * wx[dx];
            for (int dr = 0; dr < 2; ++dr) {
                const double w = wxy * wr[dr];
                weight += grid_b[oxy + (ir0 + dr) * stride_dim + channels] * w;
            }
        }
    }

    const int base_pix = pix * channels;
    if (weight > 1e-12) {
        const double inv_w = 1.0 / weight;
        for (int c = 0; c < channels; ++c) {
            double acc = 0.0;
            for (int dy = 0; dy < 2; ++dy) {
                const int oy = (iy0 + dy) * row_stride;
                for (int dx = 0; dx < 2; ++dx) {
                    const int oxy = oy + (ix0 + dx) * col_stride;
                    const double wxy = wy[dy] * wx[dx];
                    for (int dr = 0; dr < 2; ++dr) {
                        const double w = wxy * wr[dr];
                        acc += grid_b[oxy + (ir0 + dr) * stride_dim + c] * w;
                    }
                }
            }
            store_f32_f64(dst, base_pix + c, is_f64, acc * inv_w);
        }
    } else {
        for (int c = 0; c < channels; ++c) {
            store_f32_f64(dst, base_pix + c, is_f64, load_f32_f64(src, base_pix + c, is_f64));
        }
    }
}

// -----------------------------------------------------------------------------
// 3. DIS Optical Flow Search & Aggregation Kernels
// -----------------------------------------------------------------------------
extern "C" __global__ void dis_patch_search_kernel(
    const float* img0, const float* img0_dx, const float* img0_dy, const float* img1,
    const float* init_u, const float* init_v,
    const int* y_starts, const int* x_starts,
    float* patch_results,
    int h, int w, int ps, int ny, int nx, int iters) {
    const int pid = blockIdx.x * blockDim.x + threadIdx.x;
    if (pid >= ny * nx) return;

    const int py = pid / nx;
    const int px = pid % nx;
    const int y0 = y_starts[py];
    const int x0 = x_starts[px];
    const float inv_n = 1.0f / static_cast<float>(ps * ps);

    float sum_tx = 0.0f, sum_ty = 0.0f;
    float sum_txx = 0.0f, sum_txy = 0.0f, sum_tyy = 0.0f;
    for (int r = 0; r < ps; ++r) {
        const int row_off = (y0 + r) * w + x0;
        for (int c = 0; c < ps; ++c) {
            const float tx = img0_dx[row_off + c];
            const float ty = img0_dy[row_off + c];
            sum_tx += tx;
            sum_ty += ty;
            sum_txx += tx * tx;
            sum_txy += tx * ty;
            sum_tyy += ty * ty;
        }
    }

    const float hxx = sum_txx - sum_tx * sum_tx * inv_n;
    const float hxy = sum_txy - sum_tx * sum_ty * inv_n;
    const float hyy = sum_tyy - sum_ty * sum_ty * inv_n;
    const float hess_det = hxx * hyy - hxy * hxy;

    const int cy = (y0 + ps / 2 < h) ? (y0 + ps / 2) : (h - 1);
    const int cx = (x0 + ps / 2 < w) ? (x0 + ps / 2) : (w - 1);
    const float iu = init_u[cy * w + cx];
    const float iv = init_v[cy * w + cx];
    float u_p = iu;
    float v_p = iv;
    float best_u = iu;
    float best_v = iv;
    float best_ssd = 1e38f;
    bool have_best = false;
    float best_sum_d = 0.0f;

    const bool well_conditioned = (hess_det > 1e-6f * (hxx + hyy + 1.0f));
    const float inv_det = well_conditioned ? (1.0f / hess_det) : 0.0f;
    const float max_drift = static_cast<float>(2 * ps);

    auto eval_stats = [&](float ox, float oy, float& sd, float& sdx, float& sdy, float& sd2) {
        sd = 0.0f; sdx = 0.0f; sdy = 0.0f; sd2 = 0.0f;
        for (int r = 0; r < ps; ++r) {
            const float sy = oy + static_cast<float>(r);
            const int row_off = (y0 + r) * w + x0;
            for (int c = 0; c < ps; ++c) {
                const float sx = ox + static_cast<float>(c);
                const float warped = sample_bilinear_f32_dev(img1, h, w, sx, sy);
                const int idx = row_off + c;
                const float d = warped - img0[idx];
                sd += d;
                sdx += img0_dx[idx] * d;
                sdy += img0_dy[idx] * d;
                sd2 += d * d;
            }
        }
    };

    if (well_conditioned && iters > 0) {
        for (int it = 0; it < iters; ++it) {
            float sum_d = 0.0f, sum_dx = 0.0f, sum_dy = 0.0f, sum_d2 = 0.0f;
            eval_stats(static_cast<float>(x0) + u_p, static_cast<float>(y0) + v_p,
                       sum_d, sum_dx, sum_dy, sum_d2);
            float ssd = sum_d2 - sum_d * sum_d * inv_n;
            if (ssd < 0.0f) ssd = 0.0f;
            if (!have_best || ssd < best_ssd) {
                have_best = true;
                best_ssd = ssd;
                best_u = u_p;
                best_v = v_p;
                best_sum_d = sum_d;
            }
            const float bx = (sum_tx * sum_d) * inv_n - sum_dx;
            const float by = (sum_ty * sum_d) * inv_n - sum_dy;
            const float du = (hyy * bx - hxy * by) * inv_det;
            const float dv = (hxx * by - hxy * bx) * inv_det;
            if (du != du || dv != dv || fabsf(du) > 1e30f || fabsf(dv) > 1e30f) break;
            u_p += du;
            v_p += dv;
            if (fabsf(u_p - iu) > max_drift || fabsf(v_p - iv) > max_drift) {
                u_p = best_u;
                v_p = best_v;
                break;
            }
            if (du * du + dv * dv < 1e-4f) break;
        }
        if (u_p != best_u || v_p != best_v) {
            float sum_d = 0.0f, sum_dx = 0.0f, sum_dy = 0.0f, sum_d2 = 0.0f;
            eval_stats(static_cast<float>(x0) + u_p, static_cast<float>(y0) + v_p,
                       sum_d, sum_dx, sum_dy, sum_d2);
            float ssd = sum_d2 - sum_d * sum_d * inv_n;
            if (ssd < 0.0f) ssd = 0.0f;
            if (!have_best || ssd < best_ssd) {
                best_u = u_p;
                best_v = v_p;
                best_sum_d = sum_d;
            }
        }
    } else {
        float sum_d = 0.0f, sum_dx = 0.0f, sum_dy = 0.0f, sum_d2 = 0.0f;
        eval_stats(static_cast<float>(x0) + best_u, static_cast<float>(y0) + best_v,
                   sum_d, sum_dx, sum_dy, sum_d2);
        best_sum_d = sum_d;
    }

    patch_results[pid * 3 + 0] = best_u;
    patch_results[pid * 3 + 1] = best_v;
    patch_results[pid * 3 + 2] = best_sum_d * inv_n;
}

extern "C" __global__ void dis_aggregate_kernel(
    const float* img0, const float* img1,
    const float* init_u, const float* init_v,
    const int* y_starts, const int* x_starts,
    const float* patch_results,
    float* out_u, float* out_v,
    int h, int w, int ps, int stride, int ny, int nx) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= h * w) return;
    const int y = idx / w;
    const int x = idx % w;

    int py_lo = (y - ps + 1) / stride;
    if (py_lo < 0) py_lo = 0;
    int py_hi = y / stride + 1;
    if (py_hi >= ny) py_hi = ny - 1;

    int px_lo = (x - ps + 1) / stride;
    if (px_lo < 0) px_lo = 0;
    int px_hi = x / stride + 1;
    if (px_hi >= nx) px_hi = nx - 1;

    const float i0_val = img0[idx];
    float nu = 0.0f, nv = 0.0f, den = 0.0f;

    for (int py = py_lo; py <= py_hi; ++py) {
        const int y0 = y_starts[py];
        if (y < y0 || y >= y0 + ps) continue;
        for (int px = px_lo; px <= px_hi; ++px) {
            const int x0 = x_starts[px];
            if (x < x0 || x >= x0 + ps) continue;
            const int pid = py * nx + px;
            const float bu = patch_results[pid * 3 + 0];
            const float bv = patch_results[pid * 3 + 1];
            const float md = patch_results[pid * 3 + 2];
            const float warped = sample_bilinear_f32_dev(img1, h, w,
                static_cast<float>(x) + bu, static_cast<float>(y) + bv);
            const float diff = fabsf(warped - i0_val - md);
            const float wgt = 1.0f / (diff > 1.0f ? diff : 1.0f);
            nu += wgt * bu;
            nv += wgt * bv;
            den += wgt;
        }
    }

    if (den > 0.0f) {
        out_u[idx] = nu / den;
        out_v[idx] = nv / den;
    } else {
        out_u[idx] = init_u[idx];
        out_v[idx] = init_v[idx];
    }
}
)CUDA";

constexpr const char kHeavyCudaSrc2[] = R"CUDA(
// -----------------------------------------------------------------------------
// 4. PyrLK Cooperative (<=1024 window) & Scalar (>1024 window) Kernels
// -----------------------------------------------------------------------------
extern "C" __global__ void pyrlk_refine_coop_kernel(
    const float* prev_pyr, const float* next_pyr,
    const float* prev_dx_pyr, const float* prev_dy_pyr,
    const unsigned int* level_meta,
    const void* prev_pts, const void* init_pts, void* out_pts,
    unsigned char* status, void* err,
    int num_pts, int num_levels, int win_w, int win_h, int max_iters,
    double eps_sq, double min_eig, int skip_inactive, int pts_is_f64, int has_err) {
    const int i = blockIdx.x;
    if (i >= num_pts) return;
    const int tid = threadIdx.x;

    extern __shared__ double smem_d[];
    const int win_area = win_w * win_h;
    double* s_red = smem_d;
    float* s_tpl = reinterpret_cast<float*>(smem_d + blockDim.x * 3);
    float* s_dx = s_tpl + win_area;
    float* s_dy = s_dx + win_area;

    if (skip_inactive && !status[i]) return;

    const double half_w = 0.5 * static_cast<double>(win_w - 1);
    const double half_h = 0.5 * static_cast<double>(win_h - 1);
    const double px0 = load_f32_f64(prev_pts, 2 * i, pts_is_f64);
    const double py0 = load_f32_f64(prev_pts, 2 * i + 1, pts_is_f64);
    const double ix0 = load_f32_f64(init_pts, 2 * i, pts_is_f64);
    const double iy0 = load_f32_f64(init_pts, 2 * i + 1, pts_is_f64);
    const int h0 = static_cast<int>(level_meta[1]);
    const int w0 = static_cast<int>(level_meta[2]);

    if (!is_finite_d(px0) || !is_finite_d(py0) ||
        !is_finite_d(ix0) || !is_finite_d(iy0) ||
        px0 < -half_w || px0 > static_cast<double>(w0 - 1) + half_w ||
        py0 < -half_h || py0 > static_cast<double>(h0 - 1) + half_h) {
        if (tid == 0) {
            status[i] = 0;
            store_f32_f64(out_pts, 2 * i, pts_is_f64, px0);
            store_f32_f64(out_pts, 2 * i + 1, pts_is_f64, py0);
            if (has_err) store_f32_f64(err, i, pts_is_f64, 0.0);
        }
        return;
    }

    const int coarsest = num_levels - 1;
    double scale = 1.0;
    for (int k = 0; k < coarsest; ++k) scale *= 0.5;
    double u = ix0 * scale;
    double v = iy0 * scale;
    bool ok = true;
    double final_l1 = 0.0;

    __shared__ int s_ctrl[2]; // [0]: flow_cmd (0=continue, 1=break_level, 2=abort_ok_false), [1]: active_lvl
    __shared__ double s_uv[3]; // u, v, inv_det

    for (int l = coarsest; l >= 0; --l) {
        if (l < coarsest) {
            u *= 2.0;
            v *= 2.0;
        }
        const unsigned int off = level_meta[l * 3 + 0];
        const int hl = static_cast<int>(level_meta[l * 3 + 1]);
        const int wl = static_cast<int>(level_meta[l * 3 + 2]);

        double scale_l = 1.0;
        for (int k = 0; k < l; ++k) scale_l *= 0.5;
        const float u0_f = static_cast<float>(px0 * scale_l);
        const float v0_f = static_cast<float>(py0 * scale_l);

        double lgxx = 0.0, lgxy = 0.0, lgyy = 0.0;
        for (int k = tid; k < win_area; k += blockDim.x) {
            const int r = k / win_w;
            const int c = k % win_w;
            const float sx = u0_f + (static_cast<float>(c) - static_cast<float>(half_w));
            const float sy = v0_f + (static_cast<float>(r) - static_cast<float>(half_h));
            const float tv = sample_bilinear_f32_dev(prev_pyr + off, hl, wl, sx, sy);
            const float tx = sample_bilinear_f32_dev(prev_dx_pyr + off, hl, wl, sx, sy);
            const float ty = sample_bilinear_f32_dev(prev_dy_pyr + off, hl, wl, sx, sy);
            s_tpl[k] = tv;
            s_dx[k] = tx;
            s_dy[k] = ty;
            lgxx += static_cast<double>(tx) * static_cast<double>(tx);
            lgxy += static_cast<double>(tx) * static_cast<double>(ty);
            lgyy += static_cast<double>(ty) * static_cast<double>(ty);
        }
        s_red[tid * 3 + 0] = lgxx;
        s_red[tid * 3 + 1] = lgxy;
        s_red[tid * 3 + 2] = lgyy;
        __syncthreads();

        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) {
                s_red[tid * 3 + 0] += s_red[(tid + s) * 3 + 0];
                s_red[tid * 3 + 1] += s_red[(tid + s) * 3 + 1];
                s_red[tid * 3 + 2] += s_red[(tid + s) * 3 + 2];
            }
            __syncthreads();
        }

        const double gxx = s_red[0];
        const double gxy = s_red[1];
        const double gyy = s_red[2];

        if (tid == 0) {
            const double tr = gxx + gyy;
            const double diff = gxx - gyy;
            const double disc = sqrt(diff * diff + 4.0 * gxy * gxy);
            const double lambda_min = 0.5 * (tr - disc) / static_cast<double>(win_area);
            const double det = gxx * gyy - gxy * gxy;
            s_ctrl[0] = 0;
            if (l == 0) {
                if (!is_finite_d(lambda_min) || lambda_min < min_eig || det <= 1e-20) {
                    s_ctrl[0] = 2;
                }
            } else {
                if (!is_finite_d(lambda_min) || lambda_min < 1e-10 || det <= 1e-20) {
                    s_ctrl[0] = 1;
                }
            }
            s_uv[0] = u;
            s_uv[1] = v;
            s_uv[2] = (s_ctrl[0] == 0) ? (1.0 / det) : 0.0;
        }
        __syncthreads();

        if (s_ctrl[0] == 2) {
            ok = false;
            break;
        }
        if (s_ctrl[0] == 1) {
            continue;
        }

        const double inv_det = s_uv[2];
        const double min_x_lim = -static_cast<double>(win_w);
        const double max_x_lim = static_cast<double>(wl - 1) + static_cast<double>(win_w);
        const double min_y_lim = -static_cast<double>(win_h);
        const double max_y_lim = static_cast<double>(hl - 1) + static_cast<double>(win_h);

        for (int it = 0; it < max_iters; ++it) {
            const float uf = static_cast<float>(s_uv[0]);
            const float vf = static_cast<float>(s_uv[1]);
            float lbx = 0.0f, lby = 0.0f;
            for (int k = tid; k < win_area; k += blockDim.x) {
                const int r = k / win_w;
                const int c = k % win_w;
                const float sx = uf + (static_cast<float>(c) - static_cast<float>(half_w));
                const float sy = vf + (static_cast<float>(r) - static_cast<float>(half_h));
                const float wv = sample_bilinear_f32_dev(next_pyr + off, hl, wl, sx, sy);
                const float d = s_tpl[k] - wv;
                lbx += s_dx[k] * d;
                lby += s_dy[k] * d;
            }
            s_red[tid * 3 + 0] = static_cast<double>(lbx);
            s_red[tid * 3 + 1] = static_cast<double>(lby);
            __syncthreads();

            for (int s = blockDim.x / 2; s > 0; s >>= 1) {
                if (tid < s) {
                    s_red[tid * 3 + 0] += s_red[(tid + s) * 3 + 0];
                    s_red[tid * 3 + 1] += s_red[(tid + s) * 3 + 1];
                }
                __syncthreads();
            }

            if (tid == 0) {
                const double bx = s_red[0];
                const double by = s_red[1];
                const double du = (gyy * bx - gxy * by) * inv_det;
                const double dv = (gxx * by - gxy * bx) * inv_det;
                s_ctrl[0] = 0;
                if (!is_finite_d(du) || !is_finite_d(dv)) {
                    s_ctrl[0] = 2;
                } else {
                    s_uv[0] += du;
                    s_uv[1] += dv;
                    if (s_uv[0] < min_x_lim || s_uv[0] > max_x_lim ||
                        s_uv[1] < min_y_lim || s_uv[1] > max_y_lim) {
                        s_ctrl[0] = 2;
                    } else if (du * du + dv * dv < eps_sq) {
                        s_ctrl[0] = 1;
                    }
                }
            }
            __syncthreads();
            if (s_ctrl[0] != 0) break;
        }

        u = s_uv[0];
        v = s_uv[1];
        if (s_ctrl[0] == 2) {
            ok = false;
            break;
        }

        if (l == 0) {
            if (u < -half_w || u > static_cast<double>(w0 - 1) + half_w ||
                v < -half_h || v > static_cast<double>(h0 - 1) + half_h) {
                ok = false;
                break;
            }
            if (has_err) {
                const float uf = static_cast<float>(u);
                const float vf = static_cast<float>(v);
                double ll1 = 0.0;
                for (int k = tid; k < win_area; k += blockDim.x) {
                    const int r = k / win_w;
                    const int c = k % win_w;
                    const float sx = uf + (static_cast<float>(c) - static_cast<float>(half_w));
                    const float sy = vf + (static_cast<float>(r) - static_cast<float>(half_h));
                    const float wv = sample_bilinear_f32_dev(next_pyr + off, hl, wl, sx, sy);
                    ll1 += fabs(static_cast<double>(s_tpl[k] - wv));
                }
                s_red[tid * 3 + 0] = ll1;
                __syncthreads();
                for (int s = blockDim.x / 2; s > 0; s >>= 1) {
                    if (tid < s) s_red[tid * 3 + 0] += s_red[(tid + s) * 3 + 0];
                    __syncthreads();
                }
                if (tid == 0) final_l1 = s_red[0] / static_cast<double>(win_area);
            }
        }
    }

    if (tid == 0) {
        status[i] = ok ? 1 : 0;
        store_f32_f64(out_pts, 2 * i, pts_is_f64, u);
        store_f32_f64(out_pts, 2 * i + 1, pts_is_f64, v);
        if (has_err) store_f32_f64(err, i, pts_is_f64, ok ? final_l1 : 0.0);
    }
}
)CUDA";

constexpr const char kHeavyCudaSrc3[] = R"CUDA(
extern "C" __global__ void pyrlk_refine_scalar_kernel(
    const float* prev_pyr, const float* next_pyr,
    const float* prev_dx_pyr, const float* prev_dy_pyr,
    const unsigned int* level_meta,
    const void* prev_pts, const void* init_pts, void* out_pts,
    unsigned char* status, void* err,
    int num_pts, int num_levels, int win_w, int win_h, int max_iters,
    double eps_sq, double min_eig, int skip_inactive, int pts_is_f64, int has_err) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_pts) return;
    if (skip_inactive && !status[i]) return;

    const int win_area = win_w * win_h;
    const double half_w = 0.5 * static_cast<double>(win_w - 1);
    const double half_h = 0.5 * static_cast<double>(win_h - 1);
    const double px0 = load_f32_f64(prev_pts, 2 * i, pts_is_f64);
    const double py0 = load_f32_f64(prev_pts, 2 * i + 1, pts_is_f64);
    const double ix0 = load_f32_f64(init_pts, 2 * i, pts_is_f64);
    const double iy0 = load_f32_f64(init_pts, 2 * i + 1, pts_is_f64);
    const int h0 = static_cast<int>(level_meta[1]);
    const int w0 = static_cast<int>(level_meta[2]);

    if (!is_finite_d(px0) || !is_finite_d(py0) ||
        !is_finite_d(ix0) || !is_finite_d(iy0) ||
        px0 < -half_w || px0 > static_cast<double>(w0 - 1) + half_w ||
        py0 < -half_h || py0 > static_cast<double>(h0 - 1) + half_h) {
        status[i] = 0;
        store_f32_f64(out_pts, 2 * i, pts_is_f64, px0);
        store_f32_f64(out_pts, 2 * i + 1, pts_is_f64, py0);
        if (has_err) store_f32_f64(err, i, pts_is_f64, 0.0);
        return;
    }

    const int coarsest = num_levels - 1;
    double scale = 1.0;
    for (int k = 0; k < coarsest; ++k) scale *= 0.5;
    double u = ix0 * scale;
    double v = iy0 * scale;
    bool ok = true;
    double final_l1 = 0.0;

    for (int l = coarsest; l >= 0; --l) {
        if (l < coarsest) {
            u *= 2.0;
            v *= 2.0;
        }
        const unsigned int off = level_meta[l * 3 + 0];
        const int hl = static_cast<int>(level_meta[l * 3 + 1]);
        const int wl = static_cast<int>(level_meta[l * 3 + 2]);
        double scale_l = 1.0;
        for (int k = 0; k < l; ++k) scale_l *= 0.5;
        const float u0_f = static_cast<float>(px0 * scale_l);
        const float v0_f = static_cast<float>(py0 * scale_l);

        double gxx = 0.0, gxy = 0.0, gyy = 0.0;
        for (int r = 0; r < win_h; ++r) {
            const float sy = v0_f + (static_cast<float>(r) - static_cast<float>(half_h));
            for (int c = 0; c < win_w; ++c) {
                const float sx = u0_f + (static_cast<float>(c) - static_cast<float>(half_w));
                const float tx = sample_bilinear_f32_dev(prev_dx_pyr + off, hl, wl, sx, sy);
                const float ty = sample_bilinear_f32_dev(prev_dy_pyr + off, hl, wl, sx, sy);
                gxx += static_cast<double>(tx) * static_cast<double>(tx);
                gxy += static_cast<double>(tx) * static_cast<double>(ty);
                gyy += static_cast<double>(ty) * static_cast<double>(ty);
            }
        }
        const double tr = gxx + gyy;
        const double diff = gxx - gyy;
        const double disc = sqrt(diff * diff + 4.0 * gxy * gxy);
        const double lambda_min = 0.5 * (tr - disc) / static_cast<double>(win_area);
        const double det = gxx * gyy - gxy * gxy;
        if (l == 0) {
            if (!is_finite_d(lambda_min) || lambda_min < min_eig || det <= 1e-20) {
                ok = false;
                break;
            }
        } else {
            if (!is_finite_d(lambda_min) || lambda_min < 1e-10 || det <= 1e-20) {
                continue;
            }
        }

        const double inv_det = 1.0 / det;
        const double min_x_lim = -static_cast<double>(win_w);
        const double max_x_lim = static_cast<double>(wl - 1) + static_cast<double>(win_w);
        const double min_y_lim = -static_cast<double>(win_h);
        const double max_y_lim = static_cast<double>(hl - 1) + static_cast<double>(win_h);

        for (int it = 0; it < max_iters; ++it) {
            const float uf = static_cast<float>(u);
            const float vf = static_cast<float>(v);
            float bx_f = 0.0f, by_f = 0.0f;
            for (int r = 0; r < win_h; ++r) {
                const float sy0 = v0_f + (static_cast<float>(r) - static_cast<float>(half_h));
                const float sy1 = vf + (static_cast<float>(r) - static_cast<float>(half_h));
                for (int c = 0; c < win_w; ++c) {
                    const float sx0 = u0_f + (static_cast<float>(c) - static_cast<float>(half_w));
                    const float sx1 = uf + (static_cast<float>(c) - static_cast<float>(half_w));
                    const float tv = sample_bilinear_f32_dev(prev_pyr + off, hl, wl, sx0, sy0);
                    const float tx = sample_bilinear_f32_dev(prev_dx_pyr + off, hl, wl, sx0, sy0);
                    const float ty = sample_bilinear_f32_dev(prev_dy_pyr + off, hl, wl, sx0, sy0);
                    const float wv = sample_bilinear_f32_dev(next_pyr + off, hl, wl, sx1, sy1);
                    const float d = tv - wv;
                    bx_f += tx * d;
                    by_f += ty * d;
                }
            }
            const double bx = static_cast<double>(bx_f);
            const double by = static_cast<double>(by_f);
            const double du = (gyy * bx - gxy * by) * inv_det;
            const double dv = (gxx * by - gxy * bx) * inv_det;
            if (!is_finite_d(du) || !is_finite_d(dv)) { ok = false; break; }
            u += du;
            v += dv;
            if (u < min_x_lim || u > max_x_lim || v < min_y_lim || v > max_y_lim) {
                ok = false;
                break;
            }
            if (du * du + dv * dv < eps_sq) break;
        }
        if (!ok) break;
        if (l == 0) {
            if (u < -half_w || u > static_cast<double>(w0 - 1) + half_w ||
                v < -half_h || v > static_cast<double>(h0 - 1) + half_h) {
                ok = false;
                break;
            }
            if (has_err) {
                const float uf = static_cast<float>(u);
                const float vf = static_cast<float>(v);
                double l1 = 0.0;
                for (int r = 0; r < win_h; ++r) {
                    const float sy0 = v0_f + (static_cast<float>(r) - static_cast<float>(half_h));
                    const float sy1 = vf + (static_cast<float>(r) - static_cast<float>(half_h));
                    for (int c = 0; c < win_w; ++c) {
                        const float sx0 = u0_f + (static_cast<float>(c) - static_cast<float>(half_w));
                        const float sx1 = uf + (static_cast<float>(c) - static_cast<float>(half_w));
                        const float tv = sample_bilinear_f32_dev(prev_pyr + off, hl, wl, sx0, sy0);
                        const float wv = sample_bilinear_f32_dev(next_pyr + off, hl, wl, sx1, sy1);
                        l1 += fabs(static_cast<double>(tv - wv));
                    }
                }
                final_l1 = l1 / static_cast<double>(win_area);
            }
        }
    }

    status[i] = ok ? 1 : 0;
    store_f32_f64(out_pts, 2 * i, pts_is_f64, u);
    store_f32_f64(out_pts, 2 * i + 1, pts_is_f64, v);
    if (has_err) store_f32_f64(err, i, pts_is_f64, ok ? final_l1 : 0.0);
}
)CUDA";

constexpr const char kHeavyCudaSrc4[] = R"CUDA(
// -----------------------------------------------------------------------------
// 5. TSDF Sparse-Block Integration Kernel
// -----------------------------------------------------------------------------
extern "C" __global__ void tsdf_integrate_kernel(
    const int* block_coords, float* block_voxels,
    const double* depth, const double* rgb, const double* params_f64,
    int num_blocks, int bs, int width, int height, int has_rgb) {
    const int vox_per_block = bs * bs * bs;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= num_blocks * vox_per_block) return;

    const int bi = gid / vox_per_block;
    const int idx = gid % vox_per_block;
    const int lz = idx / (bs * bs);
    const int rem = idx % (bs * bs);
    const int ly = rem / bs;
    const int lx = rem % bs;

    const long long vx = static_cast<long long>(block_coords[bi * 3 + 0]) * bs + lx;
    const long long vy = static_cast<long long>(block_coords[bi * 3 + 1]) * bs + ly;
    const long long vz = static_cast<long long>(block_coords[bi * 3 + 2]) * bs + lz;

    const double vs = params_f64[17];
    const double wx = (static_cast<double>(vx) + 0.5) * vs;
    const double wy = (static_cast<double>(vy) + 0.5) * vs;
    const double wz = (static_cast<double>(vz) + 0.5) * vs;

    const double pz = params_f64[6] * wx + params_f64[7] * wy + params_f64[8] * wz + params_f64[11];
    const double max_z_bound = params_f64[22];
    if (pz <= 0.0 || pz > max_z_bound) return;

    const double px = params_f64[0] * wx + params_f64[1] * wy + params_f64[2] * wz + params_f64[9];
    const double py = params_f64[3] * wx + params_f64[4] * wy + params_f64[5] * wz + params_f64[10];
    const double fx = params_f64[12], skew = params_f64[13], cx = params_f64[14];
    const double fy = params_f64[15], cy = params_f64[16];

    const double uf = (fx * px + skew * py) / pz + cx;
    const double vf = (fy * py) / pz + cy;
    const int u = static_cast<int>(floor(uf + 0.5));
    const int v = static_cast<int>(floor(vf + 0.5));
    if (u < 0 || u >= width || v < 0 || v >= height) return;

    const int pix = v * width + u;
    const double z_meas = depth[pix] * params_f64[20]; // inv_scale
    const double depth_trunc = params_f64[21];
    if (!is_finite_d(z_meas) || z_meas <= 0.0 || z_meas > depth_trunc) return;

    const double trunc = params_f64[18];
    const double sdf = z_meas - pz;
    if (sdf < -trunc) return;

    const double inv_trunc = params_f64[19];
    double ratio = sdf * inv_trunc;
    if (ratio > 1.0) ratio = 1.0;
    const float tsdf_new = static_cast<float>(ratio);

    float* cell = block_voxels + gid * TSDF_VOXEL_STRIDE;
    const float w_old = cell[1];
    const float w_new = w_old + 1.0f;
    cell[0] = (cell[0] * w_old + tsdf_new) / w_new;
    if (has_rgb) {
        const float r_in = static_cast<float>(rgb[pix * 3 + 0]);
        const float g_in = static_cast<float>(rgb[pix * 3 + 1]);
        const float b_in = static_cast<float>(rgb[pix * 3 + 2]);
        if (is_finite_f(r_in) && is_finite_f(g_in) && is_finite_f(b_in)) {
            const float cw_old = cell[5];
            const float cw_new = cw_old + 1.0f;
            cell[2] = (cell[2] * cw_old + r_in) / cw_new;
            cell[3] = (cell[3] * cw_old + g_in) / cw_new;
            cell[4] = (cell[4] * cw_old + b_in) / cw_new;
            cell[5] = cw_new;
        }
    }
    cell[1] = w_new;
}

// -----------------------------------------------------------------------------
// 6. PatchMatch MVS Batch Homography ZNCC Kernel
// -----------------------------------------------------------------------------
extern "C" __global__ void mvs_eval_cost_kernel(
    const double* ref_img, const double* ref_K_inv,
    const double* src_imgs, const int* src_meta_i32, const double* src_mats_f64,
    const double* cands, double* out_costs,
    int ref_h, int ref_w, int num_src, int win_r, int top_k, int num_cands) {
    const int cid = blockIdx.x * blockDim.x + threadIdx.x;
    if (cid >= num_cands) return;

    const int u = static_cast<int>(cands[cid * 6 + 0] + 0.5);
    const int v = static_cast<int>(cands[cid * 6 + 1] + 0.5);
    const double depth = cands[cid * 6 + 2];
    const double nx = cands[cid * 6 + 3];
    const double ny = cands[cid * 6 + 4];
    const double nz = cands[cid * 6 + 5];

    const double ud = static_cast<double>(u);
    const double vd = static_cast<double>(v);
    const double rcx = ref_K_inv[0] * ud + ref_K_inv[1] * vd + ref_K_inv[2];
    const double rcy = ref_K_inv[3] * ud + ref_K_inv[4] * vd + ref_K_inv[5];
    const double rcz = ref_K_inv[6] * ud + ref_K_inv[7] * vd + ref_K_inv[8];
    const double c0 = (nx * rcx + ny * rcy + nz * rcz) * depth;
    if (c0 >= -1e-9 || !is_finite_d(c0)) {
        out_costs[cid] = 2.0;
        return;
    }
    const double inv_c0 = 1.0 / c0;

    const int x_lo = (u - win_r > 0) ? (u - win_r) : 0;
    const int x_hi = (u + win_r < ref_w - 1) ? (u + win_r) : (ref_w - 1);
    const int y_lo = (v - win_r > 0) ? (v - win_r) : 0;
    const int y_hi = (v + win_r < ref_h - 1) ? (v + win_r) : (ref_h - 1);

    const double sigma_s = (0.75 * static_cast<double>(win_r) > 1.0)
        ? (0.75 * static_cast<double>(win_r)) : 1.0;
    const double inv_2s2 = 0.5 / (sigma_s * sigma_s);
    const double inv_2c2 = 0.5 / (0.1 * 0.1);
    const double i_center = ref_img[v * ref_w + u];

    double w_sum = 0.0;
    for (int py = y_lo; py <= y_hi; ++py) {
        const double dy = static_cast<double>(py - v);
        for (int px = x_lo; px <= x_hi; ++px) {
            const double dx = static_cast<double>(px - u);
            const double dc = ref_img[py * ref_w + px] - i_center;
            w_sum += exp(-(dx * dx + dy * dy) * inv_2s2 - (dc * dc) * inv_2c2);
        }
    }
    const double inv_w_norm = (w_sum > 0.0) ? (1.0 / w_sum) : 1.0;

    double view_costs[32];
    for (int si = 0; si < num_src; ++si) {
        const int s_off = src_meta_i32[si * 3 + 0];
        const int s_h = src_meta_i32[si * 3 + 1];
        const int s_w = src_meta_i32[si * 3 + 2];
        const double* Ks = src_mats_f64 + si * 21;
        const double* Rs = Ks + 9;
        const double* ts = Rs + 9;

        double M[9];
        M[0] = Rs[0] + ts[0] * nx * inv_c0;
        M[1] = Rs[1] + ts[0] * ny * inv_c0;
        M[2] = Rs[2] + ts[0] * nz * inv_c0;
        M[3] = Rs[3] + ts[1] * nx * inv_c0;
        M[4] = Rs[4] + ts[1] * ny * inv_c0;
        M[5] = Rs[5] + ts[1] * nz * inv_c0;
        M[6] = Rs[6] + ts[2] * nx * inv_c0;
        M[7] = Rs[7] + ts[2] * ny * inv_c0;
        M[8] = Rs[8] + ts[2] * nz * inv_c0;

        double MK[9];
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                MK[r * 3 + c] = M[r * 3 + 0] * ref_K_inv[0 * 3 + c]
                              + M[r * 3 + 1] * ref_K_inv[1 * 3 + c]
                              + M[r * 3 + 2] * ref_K_inv[2 * 3 + c];
            }
        }
        double H[9];
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                H[r * 3 + c] = Ks[r * 3 + 0] * MK[0 * 3 + c]
                             + Ks[r * 3 + 1] * MK[1 * 3 + c]
                             + Ks[r * 3 + 2] * MK[2 * 3 + c];
            }
        }

        const double max_u = static_cast<double>(s_w - 1);
        const double max_v = static_cast<double>(s_h - 1);
        double w_valid = 0.0, sum_r = 0.0, sum_s = 0.0;
        double sum_rr = 0.0, sum_ss = 0.0, sum_rs = 0.0, sum_abs = 0.0;

        for (int py = y_lo; py <= y_hi; ++py) {
            const double dy = static_cast<double>(py - v);
            const double pyd = static_cast<double>(py);
            for (int px = x_lo; px <= x_hi; ++px) {
                const double pxd = static_cast<double>(px);
                const double pz = H[6] * pxd + H[7] * pyd + H[8];
                if (pz <= 1e-6) continue;
                const double inv_pz = 1.0 / pz;
                const double us = (H[0] * pxd + H[1] * pyd + H[2]) * inv_pz;
                const double vs = (H[3] * pxd + H[4] * pyd + H[5]) * inv_pz;
                if (us < -1e-9 || us > max_u + 1e-9 || vs < -1e-9 || vs > max_v + 1e-9) continue;
                const double uc = us < 0.0 ? 0.0 : (us > max_u ? max_u : us);
                const double vc = vs < 0.0 ? 0.0 : (vs > max_v ? max_v : vs);

                const double ir = ref_img[py * ref_w + px];
                const double dc = ir - i_center;
                const double dx = static_cast<double>(px - u);
                const double w = exp(-(dx * dx + dy * dy) * inv_2s2 - (dc * dc) * inv_2c2) * inv_w_norm;
                const double is_val = sample_bilinear_f64_dev(src_imgs + s_off, s_h, s_w, uc, vc);

                w_valid += w;
                sum_r += w * ir;
                sum_s += w * is_val;
                sum_rr += w * ir * ir;
                sum_ss += w * is_val * is_val;
                sum_rs += w * ir * is_val;
                sum_abs += w * fabs(ir - is_val);
            }
        }

        if (w_valid < 0.5) {
            view_costs[si] = 2.0;
        } else {
            const double inv_wv = 1.0 / w_valid;
            const double mu_r = sum_r * inv_wv;
            const double mu_s = sum_s * inv_wv;
            double var_r = sum_rr * inv_wv - mu_r * mu_r;
            double var_s = sum_ss * inv_wv - mu_s * mu_s;
            if (var_r < 0.0) var_r = 0.0;
            if (var_s < 0.0) var_s = 0.0;
            const double cov_rs = sum_rs * inv_wv - mu_r * mu_s;
            if (var_r > 1e-8 && var_s > 1e-8) {
                double zncc = cov_rs / sqrt(var_r * var_s);
                if (zncc < -1.0) zncc = -1.0;
                if (zncc > 1.0) zncc = 1.0;
                view_costs[si] = 1.0 - zncc;
            } else {
                view_costs[si] = 1.0 + 0.1 * (sum_abs * inv_wv);
            }
        }
    }

    for (int i = 0; i < top_k; ++i) {
        int best_j = i;
        for (int j = i + 1; j < num_src; ++j) {
            if (view_costs[j] < view_costs[best_j]) best_j = j;
        }
        if (best_j != i) {
            const double tmp = view_costs[i];
            view_costs[i] = view_costs[best_j];
            view_costs[best_j] = tmp;
        }
    }
    double sum_k = 0.0;
    for (int i = 0; i < top_k; ++i) sum_k += view_costs[i];
    out_costs[cid] = sum_k / static_cast<double>(top_k);
}
)CUDA";

inline std::string build_heavy_cuda_src() {
    std::string s;
    s.reserve(sizeof(kHeavyCudaSrc0) + sizeof(kHeavyCudaSrc1) + sizeof(kHeavyCudaSrc2) +
              sizeof(kHeavyCudaSrc3) + sizeof(kHeavyCudaSrc4));
    s.append(kHeavyCudaSrc0);
    s.append(kHeavyCudaSrc1);
    s.append(kHeavyCudaSrc2);
    s.append(kHeavyCudaSrc3);
    s.append(kHeavyCudaSrc4);
    return s;
}

struct HeavyCudaRuntime {
    CUdevice dev{};
    CUcontext ctx{};
    int arch = 0;
    CUmodule mod{};
    CUfunction gf_prepare_guide{};
    CUfunction gf_prepare_src{};
    CUfunction gf_box_mean_h{};
    CUfunction gf_box_mean_v{};
    CUfunction gf_solve_inv_cov{};
    CUfunction gf_solve_ab{};
    CUfunction gf_reconstruct{};
    CUfunction bg_blur_axis{};
    CUfunction bg_slice{};
    CUfunction dis_patch_search{};
    CUfunction dis_aggregate{};
    CUfunction pyrlk_refine_coop{};
    CUfunction pyrlk_refine_scalar{};
    CUfunction tsdf_integrate{};
    CUfunction mvs_eval_cost{};
    std::once_flag init_once;
    bool ready = false;

    static HeavyCudaRuntime& instance() {
        static HeavyCudaRuntime inst;
        return inst;
    }

    HeavyCudaRuntime() noexcept {
        int major = 0, minor = 0;
        if (cuInit(0) != CUDA_SUCCESS || cuDeviceGet(&dev, 0) != CUDA_SUCCESS ||
            cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev) != CUDA_SUCCESS ||
            cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev) != CUDA_SUCCESS) {
            return;
        }
        if (cuDevicePrimaryCtxRetain(&ctx, dev) != CUDA_SUCCESS) return;
        arch = 10 * major + minor;
    }

    ~HeavyCudaRuntime() {
        if (mod && ctx) {
            CuContextGuard guard(ctx);
            if (guard.active) cuModuleUnload(mod);
        }
        if (ctx) cuDevicePrimaryCtxRelease(dev);
    }

    bool ensure_ready(const CuContextGuard& guard) {
        if (!guard.active || !CuContextGuard::uncaptured()) return false;
        std::call_once(init_once, [this] {
            int count = 0;
            if (nvrtcGetNumSupportedArchs(&count) != NVRTC_SUCCESS || count <= 0) return;
            auto archs = std::make_unique_for_overwrite<int[]>(static_cast<std::size_t>(count));
            if (nvrtcGetSupportedArchs(archs.get()) != NVRTC_SUCCESS) return;
            int best_arch = 0;
            for (int i = 0; i < count; ++i) {
                if (archs[i] <= arch) best_arch = std::max(best_arch, archs[i]);
            }
            if (best_arch <= 0) return;

            const bool native = (best_arch == arch);
            const std::string target = (native ? "--gpu-architecture=sm_" : "--gpu-architecture=compute_")
                                     + std::to_string(best_arch);
            const std::string tsdf_stride = "-DTSDF_VOXEL_STRIDE=" + std::to_string(kTsdfVoxelStride);
            const char* options[] = {
                target.c_str(), tsdf_stride.c_str(), "--std=c++14", "--fmad=false", "--ftz=false",
                "--prec-div=true", "--prec-sqrt=true"
            };

            const std::string full_src = build_heavy_cuda_src();
            nvrtcProgram prog{};
            if (nvrtcCreateProgram(&prog, full_src.c_str(), "slimcv_heavy.cu", 0, nullptr, nullptr) != NVRTC_SUCCESS) {
                return;
            }
            struct ProgGuard {
                nvrtcProgram p;
                ~ProgGuard() { if (p) nvrtcDestroyProgram(&p); }
            } prog_guard{prog};

            if (nvrtcCompileProgram(prog, static_cast<int>(std::size(options)), options) != NVRTC_SUCCESS) {
                return;
            }
            std::size_t bin_sz = 0;
            if ((native ? nvrtcGetCUBINSize : nvrtcGetPTXSize)(prog, &bin_sz) != NVRTC_SUCCESS || bin_sz == 0) {
                return;
            }
            auto bin = std::make_unique_for_overwrite<char[]>(bin_sz);
            if ((native ? nvrtcGetCUBIN : nvrtcGetPTX)(prog, bin.get()) != NVRTC_SUCCESS) {
                return;
            }

            CUmodule cand{};
            if (cuModuleLoadData(&cand, bin.get()) != CUDA_SUCCESS) return;
            if (cuModuleGetFunction(&gf_prepare_guide, cand, "gf_prepare_guide_kernel") != CUDA_SUCCESS ||
                cuModuleGetFunction(&gf_prepare_src, cand, "gf_prepare_src_kernel") != CUDA_SUCCESS ||
                cuModuleGetFunction(&gf_box_mean_h, cand, "gf_box_mean_h_kernel") != CUDA_SUCCESS ||
                cuModuleGetFunction(&gf_box_mean_v, cand, "gf_box_mean_v_kernel") != CUDA_SUCCESS ||
                cuModuleGetFunction(&gf_solve_inv_cov, cand, "gf_solve_inv_cov_kernel") != CUDA_SUCCESS ||
                cuModuleGetFunction(&gf_solve_ab, cand, "gf_solve_ab_kernel") != CUDA_SUCCESS ||
                cuModuleGetFunction(&gf_reconstruct, cand, "gf_reconstruct_kernel") != CUDA_SUCCESS ||
                cuModuleGetFunction(&bg_blur_axis, cand, "bg_blur_axis_kernel") != CUDA_SUCCESS ||
                cuModuleGetFunction(&bg_slice, cand, "bg_slice_kernel") != CUDA_SUCCESS ||
                cuModuleGetFunction(&dis_patch_search, cand, "dis_patch_search_kernel") != CUDA_SUCCESS ||
                cuModuleGetFunction(&dis_aggregate, cand, "dis_aggregate_kernel") != CUDA_SUCCESS ||
                cuModuleGetFunction(&pyrlk_refine_coop, cand, "pyrlk_refine_coop_kernel") != CUDA_SUCCESS ||
                cuModuleGetFunction(&pyrlk_refine_scalar, cand, "pyrlk_refine_scalar_kernel") != CUDA_SUCCESS ||
                cuModuleGetFunction(&tsdf_integrate, cand, "tsdf_integrate_kernel") != CUDA_SUCCESS ||
                cuModuleGetFunction(&mvs_eval_cost, cand, "mvs_eval_cost_kernel") != CUDA_SUCCESS) {
                cuModuleUnload(cand);
                return;
            }
            mod = cand;
            ready = true;
        });
        return ready;
    }
};

template <class... Args>
bool cu_launch(CUstream stream, CUfunction fn, unsigned gx, unsigned bx, unsigned shared, const Args&... args) noexcept {
    void* params[] = {const_cast<Args*>(&args)...};
    return cuLaunchKernel(fn, gx, 1, 1, bx, 1, 1, shared, stream, params, nullptr) == CUDA_SUCCESS;
}

bool cuda_guided_filter_box_ab(
    const void* guide, const void* src, void* dst,
    std::size_t height, std::size_t width,
    std::size_t guide_channels, std::size_t src_channels,
    int radius, double eps, int subsample, bool is_f64) {
    if (!cuda_supported_fp()) return false;
    constexpr std::size_t kIntMax = static_cast<std::size_t>(std::numeric_limits<int>::max());
    if (height > kIntMax || width > kIntMax || guide_channels > 3 || src_channels > kIntMax) return false;

    const std::size_t full_n = height * width;
    const std::size_t sub_h = (subsample > 1)
        ? std::max<std::size_t>(1, (height + static_cast<std::size_t>(subsample) - 1) / static_cast<std::size_t>(subsample))
        : height;
    const std::size_t sub_w = (subsample > 1)
        ? std::max<std::size_t>(1, (width + static_cast<std::size_t>(subsample) - 1) / static_cast<std::size_t>(subsample))
        : width;
    const std::size_t sub_n = sub_h * sub_w;
    const int r_work = (subsample > 1) ? std::max(1, (radius + subsample / 2) / subsample) : radius;

    const std::size_t elem_sz = is_f64 ? sizeof(double) : sizeof(float);
    const std::size_t guide_planes_cnt = guide_channels + (guide_channels == 1 ? 1u : 6u);
    const std::size_t inv_cov_cnt = (guide_channels == 1) ? 1u : 6u;
    const std::size_t src_planes_cnt = 1u + guide_channels;
    const std::size_t max_box_planes = std::max(guide_planes_cnt, src_planes_cnt);

    std::size_t guide_bytes = 0, src_bytes = 0, dst_bytes = 0;
    if (!slimcv::detail::try_multiply(full_n * guide_channels, elem_sz, std::numeric_limits<std::size_t>::max(), guide_bytes) ||
        !slimcv::detail::try_multiply(full_n * src_channels, elem_sz, std::numeric_limits<std::size_t>::max(), src_bytes) ||
        !slimcv::detail::try_multiply(full_n * src_channels, elem_sz, std::numeric_limits<std::size_t>::max(), dst_bytes)) {
        return false;
    }

    auto& rt = HeavyCudaRuntime::instance();
    CuContextGuard guard(rt.ctx);
    if (!rt.ensure_ready(guard)) return false;
    ScopedCuStream sc;
    if (!sc.create()) return false;

    ScopedCuMem d_guide, d_src, d_dst, d_guide_planes, d_mean_I, d_inv_cov, d_p_planes, d_mean_p, d_tmp;
    if (!d_guide.alloc(guide_bytes) || !d_src.alloc(src_bytes) || !d_dst.alloc(dst_bytes) ||
        !d_guide_planes.alloc(guide_planes_cnt * sub_n * sizeof(double)) ||
        !d_mean_I.alloc(guide_planes_cnt * sub_n * sizeof(double)) ||
        !d_inv_cov.alloc(inv_cov_cnt * sub_n * sizeof(double)) ||
        !d_p_planes.alloc(src_planes_cnt * sub_n * sizeof(double)) ||
        !d_mean_p.alloc(src_planes_cnt * sub_n * sizeof(double)) ||
        !d_tmp.alloc(max_box_planes * sub_n * sizeof(double))) {
        return false;
    }

    if (!d_guide.upload(guide, guide_bytes, sc.stream) ||
        !d_src.upload(src, src_bytes, sc.stream)) {
        return false;
    }

    const int i_fh = static_cast<int>(height), i_fw = static_cast<int>(width);
    const int i_sh = static_cast<int>(sub_h), i_sw = static_cast<int>(sub_w);
    const int i_gch = static_cast<int>(guide_channels), i_sch = static_cast<int>(src_channels);
    const int i_sub = subsample, i_f64 = is_f64 ? 1 : 0;
    const int i_sub_n = static_cast<int>(sub_n);

    constexpr unsigned kBlk = 256;
    const unsigned grid_sub = static_cast<unsigned>((sub_n + kBlk - 1) / kBlk);
    const unsigned grid_full = static_cast<unsigned>((full_n + kBlk - 1) / kBlk);

    if (!cu_launch(sc.stream, rt.gf_prepare_guide, grid_sub, kBlk, 0,
                   d_guide.ptr, d_guide_planes.ptr, i_fh, i_fw, i_sh, i_sw, i_gch, i_sub, i_f64)) {
        cuStreamSynchronize(sc.stream);
        return false;
    }

    auto run_box = [&](CUdeviceptr buf_in, CUdeviceptr buf_out, int n_planes) -> bool {
        const unsigned gh = (r_work <= 32)
            ? static_cast<unsigned>((static_cast<std::size_t>(n_planes) * sub_n + kBlk - 1) / kBlk)
            : static_cast<unsigned>((static_cast<std::size_t>(n_planes) * sub_h + kBlk - 1) / kBlk);
        const unsigned gv = (r_work <= 32)
            ? static_cast<unsigned>((static_cast<std::size_t>(n_planes) * sub_n + kBlk - 1) / kBlk)
            : static_cast<unsigned>((static_cast<std::size_t>(n_planes) * sub_w + kBlk - 1) / kBlk);
        return cu_launch(sc.stream, rt.gf_box_mean_h, gh, kBlk, 0, buf_in, d_tmp.ptr, n_planes, i_sh, i_sw, r_work) &&
               cu_launch(sc.stream, rt.gf_box_mean_v, gv, kBlk, 0, d_tmp.ptr, buf_out, n_planes, i_sh, i_sw, r_work);
    };

    if (!run_box(d_guide_planes.ptr, d_mean_I.ptr, static_cast<int>(guide_planes_cnt)) ||
        !cu_launch(sc.stream, rt.gf_solve_inv_cov, grid_sub, kBlk, 0,
                   d_mean_I.ptr, d_inv_cov.ptr, i_sub_n, i_gch, eps)) {
        cuStreamSynchronize(sc.stream);
        return false;
    }

    for (std::size_t sc_idx = 0; sc_idx < src_channels; ++sc_idx) {
        const int i_sc_idx = static_cast<int>(sc_idx);
        if (!cu_launch(sc.stream, rt.gf_prepare_src, grid_sub, kBlk, 0,
                       d_src.ptr, d_guide_planes.ptr, d_p_planes.ptr,
                       i_fh, i_fw, i_sh, i_sw, i_gch, i_sch, i_sc_idx, i_sub, i_f64) ||
            !run_box(d_p_planes.ptr, d_mean_p.ptr, static_cast<int>(src_planes_cnt)) ||
            !cu_launch(sc.stream, rt.gf_solve_ab, grid_sub, kBlk, 0,
                       d_mean_I.ptr, d_inv_cov.ptr, d_mean_p.ptr, d_p_planes.ptr, i_sub_n, i_gch) ||
            !run_box(d_p_planes.ptr, d_mean_p.ptr, static_cast<int>(src_planes_cnt)) ||
            !cu_launch(sc.stream, rt.gf_reconstruct, grid_full, kBlk, 0,
                       d_mean_p.ptr, d_guide.ptr, d_dst.ptr,
                       i_fh, i_fw, i_sh, i_sw, i_gch, i_sch, i_sc_idx, i_sub, i_f64)) {
            cuStreamSynchronize(sc.stream);
            return false;
        }
    }

    if (!d_dst.download(dst, dst_bytes, sc.stream) ||
        cuStreamSynchronize(sc.stream) != CUDA_SUCCESS) {
        return false;
    }
    return true;
}

bool cuda_bilateral_grid_slice(
    const double* grid_a, const double* range_val, const void* src, void* dst,
    std::size_t height, std::size_t width, std::size_t channels,
    std::size_t gh, std::size_t gw, std::size_t gr,
    double sigma_spatial, double sigma_range, double i_min, bool is_f64) {
    if (!cuda_supported_fp()) return false;
    constexpr std::size_t kIntMax = static_cast<std::size_t>(std::numeric_limits<int>::max());
    const std::size_t stride_dim = channels + 1;
    std::size_t grid_elems = 0, n_pix = 0;
    if (!slimcv::detail::try_multiply(gh * gw * gr, stride_dim, kIntMax, grid_elems) ||
        !slimcv::detail::try_multiply(height, width, kIntMax, n_pix) ||
        n_pix * channels > kIntMax) {
        return false;
    }

    const std::size_t grid_bytes = grid_elems * sizeof(double);
    const std::size_t range_bytes = n_pix * sizeof(double);
    const std::size_t img_bytes = n_pix * channels * (is_f64 ? sizeof(double) : sizeof(float));

    auto& rt = HeavyCudaRuntime::instance();
    CuContextGuard guard(rt.ctx);
    if (!rt.ensure_ready(guard)) return false;
    ScopedCuStream sc;
    if (!sc.create()) return false;

    ScopedCuMem d_ga, d_gb, d_rng, d_src, d_dst;
    if (!d_ga.alloc(grid_bytes) || !d_gb.alloc(grid_bytes) ||
        !d_rng.alloc(range_bytes) || !d_src.alloc(img_bytes) || !d_dst.alloc(img_bytes)) {
        return false;
    }
    if (!d_ga.upload(grid_a, grid_bytes, sc.stream) ||
        !d_rng.upload(range_val, range_bytes, sc.stream) ||
        !d_src.upload(src, img_bytes, sc.stream)) {
        return false;
    }

    constexpr unsigned kBlk = 256;
    const unsigned grid_g = static_cast<unsigned>((grid_elems + kBlk - 1) / kBlk);
    const unsigned grid_p = static_cast<unsigned>((n_pix + kBlk - 1) / kBlk);
    const int i_gh = static_cast<int>(gh), i_gw = static_cast<int>(gw), i_gr = static_cast<int>(gr);
    const int i_sd = static_cast<int>(stride_dim);
    const int i_h = static_cast<int>(height), i_w = static_cast<int>(width), i_c = static_cast<int>(channels);
    const int i_f64 = is_f64 ? 1 : 0;

    if (!cu_launch(sc.stream, rt.bg_blur_axis, grid_g, kBlk, 0, d_ga.ptr, d_gb.ptr, i_gh, i_gw, i_gr, i_sd, 0) ||
        !cu_launch(sc.stream, rt.bg_blur_axis, grid_g, kBlk, 0, d_gb.ptr, d_ga.ptr, i_gh, i_gw, i_gr, i_sd, 1) ||
        !cu_launch(sc.stream, rt.bg_blur_axis, grid_g, kBlk, 0, d_ga.ptr, d_gb.ptr, i_gh, i_gw, i_gr, i_sd, 2) ||
        !cu_launch(sc.stream, rt.bg_slice, grid_p, kBlk, 0,
                   d_gb.ptr, d_rng.ptr, d_src.ptr, d_dst.ptr,
                   i_h, i_w, i_c, i_gw, i_gr, sigma_spatial, sigma_range, i_min, i_f64)) {
        cuStreamSynchronize(sc.stream);
        return false;
    }
    if (!d_dst.download(dst, img_bytes, sc.stream) ||
        cuStreamSynchronize(sc.stream) != CUDA_SUCCESS) {
        return false;
    }
    return true;
}

bool cuda_optical_flow_dis_search(
    const float* img0, const float* img0_dx, const float* img0_dy, const float* img1,
    std::size_t height, std::size_t width,
    const float* init_u, const float* init_v,
    float* out_u, float* out_v,
    int patch_size, int patch_stride, int grad_descent_iters) {
    if (!cuda_supported_fp()) return false;
    constexpr std::size_t kIntMax = static_cast<std::size_t>(std::numeric_limits<int>::max());
    std::size_t ns = 0;
    if (!slimcv::detail::try_multiply(height, width, kIntMax, ns)) return false;

    const auto y_starts = make_dis_patch_starts(height, patch_size, patch_stride);
    const auto x_starts = make_dis_patch_starts(width, patch_size, patch_stride);
    const std::size_t ny = y_starts.size(), nx = x_starts.size();
    const std::size_t npatches = ny * nx;
    const std::size_t img_bytes = ns * sizeof(float);

    auto& rt = HeavyCudaRuntime::instance();
    CuContextGuard guard(rt.ctx);
    if (!rt.ensure_ready(guard)) return false;
    ScopedCuStream sc;
    if (!sc.create()) return false;

    ScopedCuMem d_i0, d_dx, d_dy, d_i1, d_iu, d_iv, d_ys, d_xs, d_pr, d_ou, d_ov;
    if (!d_i0.alloc(img_bytes) || !d_dx.alloc(img_bytes) || !d_dy.alloc(img_bytes) ||
        !d_i1.alloc(img_bytes) || !d_iu.alloc(img_bytes) || !d_iv.alloc(img_bytes) ||
        !d_ys.alloc(ny * sizeof(int)) || !d_xs.alloc(nx * sizeof(int)) ||
        !d_pr.alloc(npatches * 3 * sizeof(float)) ||
        !d_ou.alloc(img_bytes) || !d_ov.alloc(img_bytes)) {
        return false;
    }
    if (!d_i0.upload(img0, img_bytes, sc.stream) ||
        !d_dx.upload(img0_dx, img_bytes, sc.stream) ||
        !d_dy.upload(img0_dy, img_bytes, sc.stream) ||
        !d_i1.upload(img1, img_bytes, sc.stream) ||
        !d_iu.upload(init_u, img_bytes, sc.stream) ||
        !d_iv.upload(init_v, img_bytes, sc.stream) ||
        !d_ys.upload(y_starts.data(), ny * sizeof(int), sc.stream) ||
        !d_xs.upload(x_starts.data(), nx * sizeof(int), sc.stream)) {
        return false;
    }

    constexpr unsigned kBlk = 64;
    const unsigned grid_p = static_cast<unsigned>((npatches + kBlk - 1) / kBlk);
    const unsigned grid_px = static_cast<unsigned>((ns + kBlk - 1) / kBlk);
    const int i_h = static_cast<int>(height), i_w = static_cast<int>(width);
    const int i_ny = static_cast<int>(ny), i_nx = static_cast<int>(nx);

    if (!cu_launch(sc.stream, rt.dis_patch_search, grid_p, kBlk, 0,
                   d_i0.ptr, d_dx.ptr, d_dy.ptr, d_i1.ptr, d_iu.ptr, d_iv.ptr,
                   d_ys.ptr, d_xs.ptr, d_pr.ptr,
                   i_h, i_w, patch_size, i_ny, i_nx, grad_descent_iters) ||
        !cu_launch(sc.stream, rt.dis_aggregate, grid_px, kBlk, 0,
                   d_i0.ptr, d_i1.ptr, d_iu.ptr, d_iv.ptr,
                   d_ys.ptr, d_xs.ptr, d_pr.ptr, d_ou.ptr, d_ov.ptr,
                   i_h, i_w, patch_size, patch_stride, i_ny, i_nx)) {
        cuStreamSynchronize(sc.stream);
        return false;
    }
    if (!d_ou.download(out_u, img_bytes, sc.stream) ||
        !d_ov.download(out_v, img_bytes, sc.stream) ||
        cuStreamSynchronize(sc.stream) != CUDA_SUCCESS) {
        return false;
    }
    return true;
}

bool cuda_pyrlk_patch_refine(
    const float* prev_pyr, const float* next_pyr,
    const float* prev_dx_pyr, const float* prev_dy_pyr,
    const PyrLkLevelDesc* levels, std::size_t num_levels,
    const void* prev_pts, const void* init_pts, void* out_pts,
    std::uint8_t* status, void* err,
    std::size_t num_pts, int win_w, int win_h, int max_iters,
    double eps, double min_eig_threshold,
    bool skip_inactive, bool pts_is_f64) {
    if (!cuda_supported_fp()) return false;
    constexpr std::size_t kIntMax = static_cast<std::size_t>(std::numeric_limits<int>::max());
    if (num_pts > kIntMax || num_levels > kIntMax) return false;

    std::size_t total_pyr_elems = 0;
    std::vector<std::uint32_t> meta(num_levels * 3);
    for (std::size_t l = 0; l < num_levels; ++l) {
        if (levels[l].offset > std::numeric_limits<std::uint32_t>::max() ||
            levels[l].height > kIntMax || levels[l].width > kIntMax) {
            return false;
        }
        meta[l * 3 + 0] = static_cast<std::uint32_t>(levels[l].offset);
        meta[l * 3 + 1] = static_cast<std::uint32_t>(levels[l].height);
        meta[l * 3 + 2] = static_cast<std::uint32_t>(levels[l].width);
        total_pyr_elems = std::max(total_pyr_elems, levels[l].offset + levels[l].height * levels[l].width);
    }

    const std::size_t pyr_bytes = total_pyr_elems * sizeof(float);
    const std::size_t pt_sz = pts_is_f64 ? sizeof(double) : sizeof(float);
    const std::size_t pts_bytes = num_pts * 2 * pt_sz;
    const std::size_t st_bytes = num_pts * sizeof(std::uint8_t);
    const std::size_t err_bytes = err ? (num_pts * pt_sz) : 16;

    auto& rt = HeavyCudaRuntime::instance();
    CuContextGuard guard(rt.ctx);
    if (!rt.ensure_ready(guard)) return false;
    ScopedCuStream sc;
    if (!sc.create()) return false;

    ScopedCuMem d_pp, d_np, d_dx, d_dy, d_meta, d_ppts, d_ipts, d_opts, d_st, d_err;
    if (!d_pp.alloc(pyr_bytes) || !d_np.alloc(pyr_bytes) ||
        !d_dx.alloc(pyr_bytes) || !d_dy.alloc(pyr_bytes) ||
        !d_meta.alloc(meta.size() * sizeof(std::uint32_t)) ||
        !d_ppts.alloc(pts_bytes) || !d_ipts.alloc(pts_bytes) ||
        !d_opts.alloc(pts_bytes) || !d_st.alloc(st_bytes) || !d_err.alloc(err_bytes)) {
        return false;
    }

    if (!d_pp.upload(prev_pyr, pyr_bytes, sc.stream) ||
        !d_np.upload(next_pyr, pyr_bytes, sc.stream) ||
        !d_dx.upload(prev_dx_pyr, pyr_bytes, sc.stream) ||
        !d_dy.upload(prev_dy_pyr, pyr_bytes, sc.stream) ||
        !d_meta.upload(meta.data(), meta.size() * sizeof(std::uint32_t), sc.stream) ||
        !d_ppts.upload(prev_pts, pts_bytes, sc.stream) ||
        !d_ipts.upload(init_pts, pts_bytes, sc.stream)) {
        return false;
    }
    if (skip_inactive) {
        if (!d_st.upload(status, st_bytes, sc.stream)) return false;
    }
    if (skip_inactive) {
        // Inactive points keep existing out_pts/err untouched on CPU; pre-populate out_pts/err.
        if (!d_opts.upload(out_pts, pts_bytes, sc.stream)) return false;
        if (err && !d_err.upload(err, err_bytes, sc.stream)) return false;
    }

    const int win_area = win_w * win_h;
    const int i_npts = static_cast<int>(num_pts);
    const int i_nlvl = static_cast<int>(num_levels);
    const int i_skip = skip_inactive ? 1 : 0;
    const int i_f64 = pts_is_f64 ? 1 : 0;
    const int i_herr = err ? 1 : 0;
    const double eps_sq = eps * eps;

    bool launched = false;
    if (win_area <= 1024) {
        constexpr unsigned kBlk = 64;
        const unsigned shared = static_cast<unsigned>(
            static_cast<std::size_t>(win_area) * 3 * sizeof(float) +
            kBlk * 3 * sizeof(double));
        launched = cu_launch(sc.stream, rt.pyrlk_refine_coop, static_cast<unsigned>(num_pts), kBlk, shared,
                             d_pp.ptr, d_np.ptr, d_dx.ptr, d_dy.ptr, d_meta.ptr,
                             d_ppts.ptr, d_ipts.ptr, d_opts.ptr, d_st.ptr, d_err.ptr,
                             i_npts, i_nlvl, win_w, win_h, max_iters,
                             eps_sq, min_eig_threshold, i_skip, i_f64, i_herr);
    } else {
        constexpr unsigned kBlk = 64;
        const unsigned gx = static_cast<unsigned>((num_pts + kBlk - 1) / kBlk);
        launched = cu_launch(sc.stream, rt.pyrlk_refine_scalar, gx, kBlk, 0,
                             d_pp.ptr, d_np.ptr, d_dx.ptr, d_dy.ptr, d_meta.ptr,
                             d_ppts.ptr, d_ipts.ptr, d_opts.ptr, d_st.ptr, d_err.ptr,
                             i_npts, i_nlvl, win_w, win_h, max_iters,
                             eps_sq, min_eig_threshold, i_skip, i_f64, i_herr);
    }
    if (!launched) {
        cuStreamSynchronize(sc.stream);
        return false;
    }

    if (!d_opts.download(out_pts, pts_bytes, sc.stream) ||
        !d_st.download(status, st_bytes, sc.stream) ||
        (err && !d_err.download(err, err_bytes, sc.stream)) ||
        cuStreamSynchronize(sc.stream) != CUDA_SUCCESS) {
        return false;
    }
    return true;
}

bool cuda_tsdf_integrate_blocks(
    const std::int32_t* block_coords, std::span<TsdfVoxel> block_voxels,
    std::size_t num_blocks, int block_size, double voxel_size, double sdf_trunc,
    const double* depth, const double* rgb,
    std::size_t height, std::size_t width,
    const double K[9], const double inv_pose[16],
    double depth_scale, double depth_trunc) {
    if (!cuda_supported_fp()) return false;
    constexpr std::size_t kIntMax = static_cast<std::size_t>(std::numeric_limits<int>::max());
    std::size_t npix = 0;
    if (!slimcv::detail::try_multiply(height, width, rgb ? kIntMax / 3 : kIntMax, npix)) {
        return false;
    }

    const double params_f64[23] = {
        inv_pose[0], inv_pose[1], inv_pose[2],
        inv_pose[4], inv_pose[5], inv_pose[6],
        inv_pose[8], inv_pose[9], inv_pose[10],
        inv_pose[3], inv_pose[7], inv_pose[11],
        K[0], K[1], K[2], K[4], K[5],
        voxel_size, sdf_trunc, 1.0 / sdf_trunc,
        1.0 / depth_scale, depth_trunc, depth_trunc + sdf_trunc
    };

    const std::size_t coords_bytes = num_blocks * 3 * sizeof(std::int32_t);
    const std::size_t vox_bytes = block_voxels.size_bytes();
    const std::size_t depth_bytes = npix * sizeof(double);
    const std::size_t rgb_bytes = rgb ? (npix * 3 * sizeof(double)) : 16;

    auto& rt = HeavyCudaRuntime::instance();
    CuContextGuard guard(rt.ctx);
    if (!rt.ensure_ready(guard)) return false;
    ScopedCuStream sc;
    if (!sc.create()) return false;

    ScopedCuMem d_coords, d_vox, d_depth, d_rgb, d_params;
    if (!d_coords.alloc(coords_bytes) || !d_vox.alloc(vox_bytes) ||
        !d_depth.alloc(depth_bytes) || !d_rgb.alloc(rgb_bytes) ||
        !d_params.alloc(sizeof(params_f64))) {
        return false;
    }
    if (!d_coords.upload(block_coords, coords_bytes, sc.stream) ||
        !d_vox.upload(block_voxels.data(), vox_bytes, sc.stream) ||
        !d_depth.upload(depth, depth_bytes, sc.stream) ||
        (rgb && !d_rgb.upload(rgb, rgb_bytes, sc.stream)) ||
        !d_params.upload(params_f64, sizeof(params_f64), sc.stream)) {
        return false;
    }

    constexpr unsigned kBlk = 256;
    const unsigned gx = static_cast<unsigned>((block_voxels.size() + kBlk - 1) / kBlk);
    const int i_nb = static_cast<int>(num_blocks);
    const int i_w = static_cast<int>(width), i_h = static_cast<int>(height);
    const int i_hrgb = rgb ? 1 : 0;

    if (!cu_launch(sc.stream, rt.tsdf_integrate, gx, kBlk, 0,
                   d_coords.ptr, d_vox.ptr, d_depth.ptr, d_rgb.ptr, d_params.ptr,
                   i_nb, block_size, i_w, i_h, i_hrgb)) {
        cuStreamSynchronize(sc.stream);
        return false;
    }
    if (!d_vox.download(block_voxels.data(), vox_bytes, sc.stream) ||
        cuStreamSynchronize(sc.stream) != CUDA_SUCCESS) {
        return false;
    }
    return true;
}

bool cuda_patchmatch_mvs_eval(
    const double* ref_img, std::size_t ref_h, std::size_t ref_w, const double ref_K_inv[9],
    const double* src_imgs_flat, std::size_t src_imgs_total_elems,
    const MvsSrcViewDesc* src_views, std::size_t num_src_views,
    int window_radius, std::size_t top_k,
    const MvsCandInput* cands, double* out_costs, std::size_t num_cands) {
    if (!cuda_supported_fp()) return false;
    if (num_src_views > 32) return false;
    constexpr std::size_t kIntMax = static_cast<std::size_t>(std::numeric_limits<int>::max());
    if (ref_h > kIntMax || ref_w > kIntMax || num_cands > kIntMax || src_imgs_total_elems > kIntMax) {
        return false;
    }

    std::vector<int> src_meta(num_src_views * 3);
    std::vector<double> src_mats(num_src_views * 21);
    for (std::size_t i = 0; i < num_src_views; ++i) {
        if (src_views[i].img_offset > kIntMax || src_views[i].height > kIntMax || src_views[i].width > kIntMax) {
            return false;
        }
        src_meta[i * 3 + 0] = static_cast<int>(src_views[i].img_offset);
        src_meta[i * 3 + 1] = static_cast<int>(src_views[i].height);
        src_meta[i * 3 + 2] = static_cast<int>(src_views[i].width);
        std::memcpy(src_mats.data() + i * 21, src_views[i].K, 9 * sizeof(double));
        std::memcpy(src_mats.data() + i * 21 + 9, src_views[i].R_sr, 9 * sizeof(double));
        std::memcpy(src_mats.data() + i * 21 + 18, src_views[i].t_sr, 3 * sizeof(double));
    }

    std::vector<double> cands_packed(num_cands * 6);
    for (std::size_t i = 0; i < num_cands; ++i) {
        cands_packed[i * 6 + 0] = static_cast<double>(cands[i].u);
        cands_packed[i * 6 + 1] = static_cast<double>(cands[i].v);
        cands_packed[i * 6 + 2] = cands[i].depth;
        cands_packed[i * 6 + 3] = cands[i].nx;
        cands_packed[i * 6 + 4] = cands[i].ny;
        cands_packed[i * 6 + 5] = cands[i].nz;
    }

    auto& rt = HeavyCudaRuntime::instance();
    CuContextGuard guard(rt.ctx);
    if (!rt.ensure_ready(guard)) return false;
    ScopedCuStream sc;
    if (!sc.create()) return false;

    const std::size_t ref_bytes = ref_h * ref_w * sizeof(double);
    const std::size_t src_bytes = src_imgs_total_elems * sizeof(double);
    const std::size_t cands_bytes = num_cands * 6 * sizeof(double);
    const std::size_t out_bytes = num_cands * sizeof(double);

    ScopedCuMem d_ref, d_kinv, d_srcs, d_smeta, d_smats, d_cands, d_out;
    if (!d_ref.alloc(ref_bytes) || !d_kinv.alloc(9 * sizeof(double)) ||
        !d_srcs.alloc(src_bytes) || !d_smeta.alloc(src_meta.size() * sizeof(int)) ||
        !d_smats.alloc(src_mats.size() * sizeof(double)) ||
        !d_cands.alloc(cands_bytes) || !d_out.alloc(out_bytes)) {
        return false;
    }
    if (!d_ref.upload(ref_img, ref_bytes, sc.stream) ||
        !d_kinv.upload(ref_K_inv, 9 * sizeof(double), sc.stream) ||
        !d_srcs.upload(src_imgs_flat, src_bytes, sc.stream) ||
        !d_smeta.upload(src_meta.data(), src_meta.size() * sizeof(int), sc.stream) ||
        !d_smats.upload(src_mats.data(), src_mats.size() * sizeof(double), sc.stream) ||
        !d_cands.upload(cands_packed.data(), cands_bytes, sc.stream)) {
        return false;
    }

    constexpr unsigned kBlk = 64;
    const unsigned gx = static_cast<unsigned>((num_cands + kBlk - 1) / kBlk);
    const int i_rh = static_cast<int>(ref_h), i_rw = static_cast<int>(ref_w);
    const int i_ns = static_cast<int>(num_src_views);
    const int i_tk = static_cast<int>(std::min(top_k, num_src_views));
    const int i_nc = static_cast<int>(num_cands);

    if (!cu_launch(sc.stream, rt.mvs_eval_cost, gx, kBlk, 0,
                   d_ref.ptr, d_kinv.ptr, d_srcs.ptr, d_smeta.ptr, d_smats.ptr,
                   d_cands.ptr, d_out.ptr, i_rh, i_rw, i_ns, window_radius, i_tk, i_nc)) {
        cuStreamSynchronize(sc.stream);
        return false;
    }
    if (!d_out.download(out_costs, out_bytes, sc.stream) ||
        cuStreamSynchronize(sc.stream) != CUDA_SUCCESS) {
        return false;
    }
    return true;
}

#endif // defined(SLIMCV_PIPELINE_CUDA) && SLIMCV_PIPELINE_CUDA

// =============================================================================
// Vulkan SPIR-V 1.3 Compute Backend
// =============================================================================
#if !defined(SLIMCV_PIPELINE_VULKAN) || SLIMCV_PIPELINE_VULKAN

struct SpvBuilder {
    static constexpr std::uint32_t OpExtInstImport = 11;
    static constexpr std::uint32_t OpExtInst = 12;
    static constexpr std::uint32_t OpMemoryModel = 14;
    static constexpr std::uint32_t OpEntryPoint = 15;
    static constexpr std::uint32_t OpExecutionMode = 16;
    static constexpr std::uint32_t OpCapability = 17;
    static constexpr std::uint32_t OpTypeVoid = 19;
    static constexpr std::uint32_t OpTypeBool = 20;
    static constexpr std::uint32_t OpTypeInt = 21;
    static constexpr std::uint32_t OpTypeFloat = 22;
    static constexpr std::uint32_t OpTypeVector = 23;
    static constexpr std::uint32_t OpTypeArray = 28;
    static constexpr std::uint32_t OpTypeRuntimeArray = 29;
    static constexpr std::uint32_t OpTypeStruct = 30;
    static constexpr std::uint32_t OpTypePointer = 32;
    static constexpr std::uint32_t OpTypeFunction = 33;
    static constexpr std::uint32_t OpConstantTrue = 41;
    static constexpr std::uint32_t OpConstantFalse = 42;
    static constexpr std::uint32_t OpConstant = 43;
    static constexpr std::uint32_t OpFunction = 54;
    static constexpr std::uint32_t OpFunctionEnd = 56;
    static constexpr std::uint32_t OpVariable = 59;
    static constexpr std::uint32_t OpLoad = 61;
    static constexpr std::uint32_t OpStore = 62;
    static constexpr std::uint32_t OpAccessChain = 65;
    static constexpr std::uint32_t OpDecorate = 71;
    static constexpr std::uint32_t OpMemberDecorate = 72;
    static constexpr std::uint32_t OpCompositeExtract = 81;
    static constexpr std::uint32_t OpConvertFToS = 110;
    static constexpr std::uint32_t OpConvertSToF = 111;
    static constexpr std::uint32_t OpConvertUToF = 112;
    static constexpr std::uint32_t OpFConvert = 115;
    static constexpr std::uint32_t OpBitcast = 124;
    static constexpr std::uint32_t OpSNegate = 126;
    static constexpr std::uint32_t OpFNegate = 127;
    static constexpr std::uint32_t OpIAdd = 128;
    static constexpr std::uint32_t OpFAdd = 129;
    static constexpr std::uint32_t OpISub = 130;
    static constexpr std::uint32_t OpFSub = 131;
    static constexpr std::uint32_t OpIMul = 132;
    static constexpr std::uint32_t OpFMul = 133;
    static constexpr std::uint32_t OpUDiv = 134;
    static constexpr std::uint32_t OpSDiv = 135;
    static constexpr std::uint32_t OpFDiv = 136;
    static constexpr std::uint32_t OpUMod = 137;
    static constexpr std::uint32_t OpSRem = 138;
    static constexpr std::uint32_t OpLogicalOr = 166;
    static constexpr std::uint32_t OpLogicalAnd = 167;
    static constexpr std::uint32_t OpLogicalNot = 168;
    static constexpr std::uint32_t OpSelect = 169;
    static constexpr std::uint32_t OpIEqual = 170;
    static constexpr std::uint32_t OpINotEqual = 171;
    static constexpr std::uint32_t OpUGreaterThan = 172;
    static constexpr std::uint32_t OpSGreaterThan = 173;
    static constexpr std::uint32_t OpSGreaterThanEqual = 175;
    static constexpr std::uint32_t OpULessThan = 176;
    static constexpr std::uint32_t OpSLessThan = 177;
    static constexpr std::uint32_t OpSLessThanEqual = 179;
    static constexpr std::uint32_t OpFOrdEqual = 180;
    static constexpr std::uint32_t OpFOrdNotEqual = 182;
    static constexpr std::uint32_t OpFOrdLessThan = 184;
    static constexpr std::uint32_t OpFOrdGreaterThan = 186;
    static constexpr std::uint32_t OpFOrdLessThanEqual = 188;
    static constexpr std::uint32_t OpFOrdGreaterThanEqual = 190;
    static constexpr std::uint32_t OpBitwiseAnd = 199;
    static constexpr std::uint32_t OpLoopMerge = 246;
    static constexpr std::uint32_t OpSelectionMerge = 247;
    static constexpr std::uint32_t OpLabel = 248;
    static constexpr std::uint32_t OpBranch = 249;
    static constexpr std::uint32_t OpBranchConditional = 250;
    static constexpr std::uint32_t OpReturn = 253;

    // GLSL.std.450 opcodes
    static constexpr std::uint32_t GLSL_FAbs = 4;
    static constexpr std::uint32_t GLSL_Floor = 8;
    static constexpr std::uint32_t GLSL_Exp = 27;
    static constexpr std::uint32_t GLSL_Sqrt = 31;
    static constexpr std::uint32_t GLSL_FMin = 37;
    static constexpr std::uint32_t GLSL_SMin = 39;
    static constexpr std::uint32_t GLSL_FMax = 40;
    static constexpr std::uint32_t GLSL_SMax = 42;
    static constexpr std::uint32_t GLSL_FClamp = 43;
    static constexpr std::uint32_t GLSL_SClamp = 45;

    static constexpr std::uint32_t SC_Input = 1;
    static constexpr std::uint32_t SC_Function = 7;
    static constexpr std::uint32_t SC_PushConstant = 9;
    static constexpr std::uint32_t SC_StorageBuffer = 12;

    std::uint32_t next_id = 1;
    std::vector<std::uint32_t> caps, ext, mem, entry, exec_mode, dec, types, globals, code;
    std::vector<std::uint32_t> fn_vars;
    std::size_t fn_vars_insert_pos = 0;
    bool block_terminated = false;

    std::uint32_t id() { return next_id++; }

    static void push_inst(std::vector<std::uint32_t>& dst, std::uint32_t op,
                          std::initializer_list<std::uint32_t> args) {
        dst.push_back((static_cast<std::uint32_t>(args.size() + 1) << 16) | op);
        dst.insert(dst.end(), args.begin(), args.end());
    }
    static void push_str(std::vector<std::uint32_t>& dst, const char* s) {
        const std::size_t len = std::strlen(s) + 1;
        const std::size_t words = (len + 3) / 4;
        for (std::size_t w = 0; w < words; ++w) {
            std::uint32_t val = 0;
            for (std::size_t b = 0; b < 4; ++b) {
                const std::size_t idx = w * 4 + b;
                if (idx < len) val |= static_cast<std::uint32_t>(static_cast<unsigned char>(s[idx])) << (b * 8);
            }
            dst.push_back(val);
        }
    }

    std::uint32_t glsl_ext = 0;
    std::uint32_t ty_void = 0, ty_bool = 0, ty_u32 = 0, ty_i32 = 0, ty_f32 = 0, ty_f64 = 0, ty_uvec2 = 0, ty_uvec3 = 0;
    std::uint32_t ty_fn_void = 0;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> u32_consts, i32_consts, f32_consts;
    std::vector<std::pair<std::uint64_t, std::uint32_t>> f64_consts;
    std::vector<std::pair<std::uint64_t, std::uint32_t>> ptr_cache;
    std::uint32_t c_true = 0, c_false = 0;

    void init_header(std::uint32_t lx, std::uint32_t ly, std::uint32_t lz,
                     std::uint32_t main_fn, std::initializer_list<std::uint32_t> interfaces,
                     bool float64 = false) {
        push_inst(caps, OpCapability, {1}); // Shader
        if (float64) push_inst(caps, OpCapability, {10}); // Float64
        glsl_ext = id();
        const std::uint32_t str_words = static_cast<std::uint32_t>((std::strlen("GLSL.std.450") + 4) / 4);
        ext.push_back(((2u + str_words) << 16) | OpExtInstImport);
        ext.push_back(glsl_ext);
        push_str(ext, "GLSL.std.450");
        push_inst(mem, OpMemoryModel, {0, 1}); // Logical, GLSL450

        const std::uint32_t name_words = static_cast<std::uint32_t>((std::strlen("main") + 4) / 4);
        entry.push_back(((3u + name_words + static_cast<std::uint32_t>(interfaces.size())) << 16) | OpEntryPoint);
        entry.push_back(5); // GLCompute
        entry.push_back(main_fn);
        push_str(entry, "main");
        for (auto v : interfaces) entry.push_back(v);

        push_inst(exec_mode, OpExecutionMode, {main_fn, 17, lx, ly, lz});
    }

    std::uint32_t t_void() { if (!ty_void) { ty_void = id(); push_inst(types, OpTypeVoid, {ty_void}); } return ty_void; }
    std::uint32_t t_bool() { if (!ty_bool) { ty_bool = id(); push_inst(types, OpTypeBool, {ty_bool}); } return ty_bool; }
    std::uint32_t t_u32() { if (!ty_u32) { ty_u32 = id(); push_inst(types, OpTypeInt, {ty_u32, 32, 0}); } return ty_u32; }
    std::uint32_t t_i32() { if (!ty_i32) { ty_i32 = id(); push_inst(types, OpTypeInt, {ty_i32, 32, 1}); } return ty_i32; }
    std::uint32_t t_f32() { if (!ty_f32) { ty_f32 = id(); push_inst(types, OpTypeFloat, {ty_f32, 32}); } return ty_f32; }
    std::uint32_t t_f64() { if (!ty_f64) { ty_f64 = id(); push_inst(types, OpTypeFloat, {ty_f64, 64}); } return ty_f64; }
    std::uint32_t t_uvec2() { if (!ty_uvec2) { ty_uvec2 = id(); push_inst(types, OpTypeVector, {ty_uvec2, t_u32(), 2}); } return ty_uvec2; }
    std::uint32_t t_uvec3() { if (!ty_uvec3) { ty_uvec3 = id(); push_inst(types, OpTypeVector, {ty_uvec3, t_u32(), 3}); } return ty_uvec3; }
    std::uint32_t t_fn_void() { if (!ty_fn_void) { ty_fn_void = id(); push_inst(types, OpTypeFunction, {ty_fn_void, t_void()}); } return ty_fn_void; }

    std::uint32_t t_ptr(std::uint32_t sc, std::uint32_t elem) {
        const std::uint64_t key = (static_cast<std::uint64_t>(sc) << 32) | elem;
        for (auto [k, pid] : ptr_cache) if (k == key) return pid;
        const auto r = id();
        push_inst(types, OpTypePointer, {r, sc, elem});
        ptr_cache.push_back({key, r});
        return r;
    }
    std::uint32_t t_rarray(std::uint32_t elem, std::uint32_t stride) {
        const auto r = id();
        push_inst(types, OpTypeRuntimeArray, {r, elem});
        push_inst(dec, OpDecorate, {r, 6, stride}); // ArrayStride
        return r;
    }
    std::uint32_t t_array(std::uint32_t elem, std::uint32_t len_const) {
        const auto r = id();
        push_inst(types, OpTypeArray, {r, elem, len_const});
        return r;
    }

    std::uint32_t c_u32(std::uint32_t v) {
        for (auto [k, cid] : u32_consts) if (k == v) return cid;
        const auto r = id(); push_inst(types, OpConstant, {t_u32(), r, v});
        u32_consts.push_back({v, r}); return r;
    }
    std::uint32_t c_i32(std::int32_t v) {
        const auto u = static_cast<std::uint32_t>(v);
        for (auto [k, cid] : i32_consts) if (k == u) return cid;
        const auto r = id(); push_inst(types, OpConstant, {t_i32(), r, u});
        i32_consts.push_back({u, r}); return r;
    }
    std::uint32_t c_f32(float v) {
        const auto u = std::bit_cast<std::uint32_t>(v);
        for (auto [k, cid] : f32_consts) if (k == u) return cid;
        const auto r = id(); push_inst(types, OpConstant, {t_f32(), r, u});
        f32_consts.push_back({u, r}); return r;
    }
    std::uint32_t c_f64(double v) {
        const auto u = std::bit_cast<std::uint64_t>(v);
        for (auto [k, cid] : f64_consts) if (k == u) return cid;
        const auto r = id();
        const auto lo = static_cast<std::uint32_t>(u & 0xFFFFFFFFull);
        const auto hi = static_cast<std::uint32_t>(u >> 32);
        push_inst(types, OpConstant, {t_f64(), r, lo, hi});
        f64_consts.push_back({u, r}); return r;
    }
    std::uint32_t c_b(bool v) {
        if (v) { if (!c_true) { c_true = id(); push_inst(types, OpConstantTrue, {t_bool(), c_true}); } return c_true; }
        if (!c_false) { c_false = id(); push_inst(types, OpConstantFalse, {t_bool(), c_false}); } return c_false;
    }

    std::uint32_t make_ssbo(std::uint32_t binding, std::uint32_t elem_ty, bool readonly, std::uint32_t stride) {
        const auto arr = t_rarray(elem_ty, stride);
        const auto st = id();
        push_inst(types, OpTypeStruct, {st, arr});
        push_inst(dec, OpDecorate, {st, 2}); // Block
        push_inst(dec, OpMemberDecorate, {st, 0, 35, 0}); // Offset 0
        if (readonly) push_inst(dec, OpMemberDecorate, {st, 0, 24}); // NonWritable
        const auto ptr = t_ptr(SC_StorageBuffer, st);
        const auto var = id();
        push_inst(globals, OpVariable, {ptr, var, SC_StorageBuffer});
        push_inst(dec, OpDecorate, {var, 34, 0}); // DescriptorSet 0
        push_inst(dec, OpDecorate, {var, 33, binding}); // Binding
        return var;
    }

    std::uint32_t make_pc(std::initializer_list<std::pair<std::uint32_t, std::uint32_t>> members) {
        const auto pc_struct = id();
        const std::uint32_t wc = static_cast<std::uint32_t>(2u + members.size());
        types.push_back((wc << 16) | OpTypeStruct);
        types.push_back(pc_struct);
        for (auto [ty, off] : members) { (void)off; types.push_back(ty); }
        push_inst(dec, OpDecorate, {pc_struct, 2});
        std::uint32_t idx = 0;
        for (auto [ty, off] : members) {
            (void)ty;
            push_inst(dec, OpMemberDecorate, {pc_struct, idx++, 35, off});
        }
        const auto pc_var = id();
        push_inst(globals, OpVariable, {t_ptr(SC_PushConstant, pc_struct), pc_var, SC_PushConstant});
        return pc_var;
    }

    std::uint32_t make_builtin(std::uint32_t builtin_id) {
        const auto ptr = t_ptr(SC_Input, t_uvec3());
        const auto var = id();
        push_inst(globals, OpVariable, {ptr, var, SC_Input});
        push_inst(dec, OpDecorate, {var, 11, builtin_id});
        return var;
    }

    std::uint32_t make_fn_var(std::uint32_t ty) {
        const auto r = id();
        push_inst(fn_vars, OpVariable, {t_ptr(SC_Function, ty), r, SC_Function});
        return r;
    }

    std::uint32_t op(std::uint32_t opcode, std::uint32_t res_ty, std::initializer_list<std::uint32_t> args) {
        const auto r = id();
        code.push_back(((3u + static_cast<std::uint32_t>(args.size())) << 16) | opcode);
        code.push_back(res_ty);
        code.push_back(r);
        code.insert(code.end(), args.begin(), args.end());
        return r;
    }

    std::uint32_t ext_op(std::uint32_t res_ty, std::uint32_t ext_opcode, std::initializer_list<std::uint32_t> args) {
        const auto r = id();
        code.push_back(((5u + static_cast<std::uint32_t>(args.size())) << 16) | OpExtInst);
        code.push_back(res_ty);
        code.push_back(r);
        code.push_back(glsl_ext);
        code.push_back(ext_opcode);
        code.insert(code.end(), args.begin(), args.end());
        return r;
    }

    std::uint32_t load(std::uint32_t ty, std::uint32_t var) { return op(OpLoad, ty, {var}); }
    void store(std::uint32_t var, std::uint32_t val) { push_inst(code, OpStore, {var, val}); }

    std::uint32_t load_pc(std::uint32_t pc_var, std::uint32_t member_idx, std::uint32_t ty) {
        const auto p = op(OpAccessChain, t_ptr(SC_PushConstant, ty), {pc_var, c_i32(static_cast<std::int32_t>(member_idx))});
        return op(OpLoad, ty, {p});
    }

    std::uint32_t load_ssbo(std::uint32_t ssbo, std::uint32_t ty, std::uint32_t idx) {
        const auto p = op(OpAccessChain, t_ptr(SC_StorageBuffer, ty), {ssbo, c_i32(0), idx});
        return op(OpLoad, ty, {p});
    }

    void store_ssbo(std::uint32_t ssbo, std::uint32_t ty, std::uint32_t idx, std::uint32_t val) {
        const auto p = op(OpAccessChain, t_ptr(SC_StorageBuffer, ty), {ssbo, c_i32(0), idx});
        push_inst(code, OpStore, {p, val});
    }

    void ret() {
        push_inst(code, OpReturn, {});
        block_terminated = true;
    }

    void label(std::uint32_t lbl) {
        push_inst(code, OpLabel, {lbl});
        block_terminated = false;
    }

    void branch(std::uint32_t lbl) {
        if (!block_terminated) {
            push_inst(code, OpBranch, {lbl});
            block_terminated = true;
        }
    }

    template <class Fn>
    void if_then(std::uint32_t cond, Fn&& body) {
        const auto l_then = id(), l_merge = id();
        push_inst(code, OpSelectionMerge, {l_merge, 0});
        push_inst(code, OpBranchConditional, {cond, l_then, l_merge});
        label(l_then);
        body();
        branch(l_merge);
        label(l_merge);
    }

    template <class FnThen, class FnElse>
    void if_else(std::uint32_t cond, FnThen&& then_fn, FnElse&& else_fn) {
        const auto l_then = id(), l_else = id(), l_merge = id();
        push_inst(code, OpSelectionMerge, {l_merge, 0});
        push_inst(code, OpBranchConditional, {cond, l_then, l_else});
        label(l_then);
        then_fn();
        branch(l_merge);
        label(l_else);
        else_fn();
        branch(l_merge);
        label(l_merge);
    }

    template <class CondFn, class StepFn, class BodyFn>
    void for_loop(CondFn&& cond_fn, StepFn&& step_fn, BodyFn&& body_fn) {
        const auto l_hdr = id(), l_body = id(), l_cont = id(), l_end = id();
        branch(l_hdr);
        label(l_hdr);
        const auto cond = cond_fn();
        push_inst(code, OpLoopMerge, {l_end, l_cont, 0});
        push_inst(code, OpBranchConditional, {cond, l_body, l_end});
        label(l_body);
        body_fn(l_cont, l_end);
        branch(l_cont);
        label(l_cont);
        step_fn();
        branch(l_hdr);
        label(l_end);
    }

    void begin_main(std::uint32_t main_fn) {
        push_inst(code, OpFunction, {t_void(), main_fn, 0, t_fn_void()});
        push_inst(code, OpLabel, {id()});
        fn_vars_insert_pos = code.size();
        block_terminated = false;
    }

    std::vector<std::uint32_t> finish_with_vars(std::uint32_t main_fn) {
        // Splice fn_vars right after the first OpLabel of main_fn.
        std::vector<std::uint32_t> full_code;
        full_code.reserve(code.size() + fn_vars.size() + 4);
        full_code.insert(full_code.end(), code.begin(), code.begin() + static_cast<std::ptrdiff_t>(fn_vars_insert_pos));
        full_code.insert(full_code.end(), fn_vars.begin(), fn_vars.end());
        full_code.insert(full_code.end(), code.begin() + static_cast<std::ptrdiff_t>(fn_vars_insert_pos), code.end());
        push_inst(full_code, OpFunctionEnd, {});
        (void)main_fn;

        std::vector<std::uint32_t> spv;
        spv.reserve(64 + caps.size() + ext.size() + mem.size() + entry.size() + exec_mode.size() +
                    dec.size() + types.size() + globals.size() + full_code.size());
        spv.push_back(0x07230203u);
        spv.push_back(0x00010300u);
        spv.push_back(0x00000000u);
        spv.push_back(next_id);
        spv.push_back(0x00000000u);
        auto append = [&](const std::vector<std::uint32_t>& v) { spv.insert(spv.end(), v.begin(), v.end()); };
        append(caps); append(ext); append(mem); append(entry); append(exec_mode);
        append(dec); append(types); append(globals); append(full_code);
        return spv;
    }
};

std::uint32_t emit_is_finite_f64_spv(SpvBuilder& b, std::uint32_t dval) {
    const auto u2 = b.op(SpvBuilder::OpBitcast, b.t_uvec2(), {dval});
    const auto hi = b.op(SpvBuilder::OpCompositeExtract, b.t_u32(), {u2, 1});
    const auto abs_hi = b.op(SpvBuilder::OpBitwiseAnd, b.t_u32(), {hi, b.c_u32(0x7FFFFFFFu)});
    return b.op(SpvBuilder::OpULessThan, b.t_bool(), {abs_hi, b.c_u32(0x7FF00000u)});
}

std::uint32_t emit_is_finite_f32_spv(SpvBuilder& b, std::uint32_t fval) {
    const auto bits = b.op(SpvBuilder::OpBitcast, b.t_u32(), {fval});
    const auto abs_bits = b.op(SpvBuilder::OpBitwiseAnd, b.t_u32(), {bits, b.c_u32(0x7FFFFFFFu)});
    return b.op(SpvBuilder::OpULessThan, b.t_bool(), {abs_bits, b.c_u32(0x7F800000u)});
}

std::uint32_t emit_load_as_f64(SpvBuilder& b, std::uint32_t ssbo, std::uint32_t idx, bool is_f64) {
    if (is_f64) return b.load_ssbo(ssbo, b.t_f64(), idx);
    const auto f = b.load_ssbo(ssbo, b.t_f32(), idx);
    return b.op(SpvBuilder::OpFConvert, b.t_f64(), {f});
}

void emit_store_from_f64(SpvBuilder& b, std::uint32_t ssbo, std::uint32_t idx, std::uint32_t val, bool is_f64) {
    if (is_f64) {
        b.store_ssbo(ssbo, b.t_f64(), idx, val);
    } else {
        const auto f = b.op(SpvBuilder::OpFConvert, b.t_f32(), {val});
        b.store_ssbo(ssbo, b.t_f32(), idx, f);
    }
}

std::uint32_t emit_sample_bilinear_f32_spv(
    SpvBuilder& b, std::uint32_t ssbo, std::uint32_t base_off,
    std::uint32_t h_i32, std::uint32_t w_i32,
    std::uint32_t x_f32, std::uint32_t y_f32) {
    const auto w_m1 = b.op(SpvBuilder::OpISub, b.t_i32(), {w_i32, b.c_i32(1)});
    const auto h_m1 = b.op(SpvBuilder::OpISub, b.t_i32(), {h_i32, b.c_i32(1)});
    const auto max_x = b.op(SpvBuilder::OpConvertSToF, b.t_f32(), {w_m1});
    const auto max_y = b.op(SpvBuilder::OpConvertSToF, b.t_f32(), {h_m1});
    const auto cx = b.ext_op(b.t_f32(), SpvBuilder::GLSL_FClamp, {x_f32, b.c_f32(0.0f), max_x});
    const auto cy = b.ext_op(b.t_f32(), SpvBuilder::GLSL_FClamp, {y_f32, b.c_f32(0.0f), max_y});
    const auto x0 = b.op(SpvBuilder::OpConvertFToS, b.t_i32(), {cx});
    const auto y0 = b.op(SpvBuilder::OpConvertFToS, b.t_i32(), {cy});
    const auto x0_p1 = b.op(SpvBuilder::OpIAdd, b.t_i32(), {x0, b.c_i32(1)});
    const auto y0_p1 = b.op(SpvBuilder::OpIAdd, b.t_i32(), {y0, b.c_i32(1)});
    const auto x1 = b.ext_op(b.t_i32(), SpvBuilder::GLSL_SMin, {x0_p1, w_m1});
    const auto y1 = b.ext_op(b.t_i32(), SpvBuilder::GLSL_SMin, {y0_p1, h_m1});
    const auto fx = b.op(SpvBuilder::OpFSub, b.t_f32(), {cx, b.op(SpvBuilder::OpConvertSToF, b.t_f32(), {x0})});
    const auto fy = b.op(SpvBuilder::OpFSub, b.t_f32(), {cy, b.op(SpvBuilder::OpConvertSToF, b.t_f32(), {y0})});
    const auto omfx = b.op(SpvBuilder::OpFSub, b.t_f32(), {b.c_f32(1.0f), fx});
    const auto omfy = b.op(SpvBuilder::OpFSub, b.t_f32(), {b.c_f32(1.0f), fy});

    const auto r0 = b.op(SpvBuilder::OpIAdd, b.t_i32(), {base_off, b.op(SpvBuilder::OpIMul, b.t_i32(), {y0, w_i32})});
    const auto r1 = b.op(SpvBuilder::OpIAdd, b.t_i32(), {base_off, b.op(SpvBuilder::OpIMul, b.t_i32(), {y1, w_i32})});
    const auto i00 = b.load_ssbo(ssbo, b.t_f32(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {r0, x0}));
    const auto i10 = b.load_ssbo(ssbo, b.t_f32(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {r0, x1}));
    const auto i01 = b.load_ssbo(ssbo, b.t_f32(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {r1, x0}));
    const auto i11 = b.load_ssbo(ssbo, b.t_f32(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {r1, x1}));

    const auto a = b.op(SpvBuilder::OpFAdd, b.t_f32(),
                        {b.op(SpvBuilder::OpFMul, b.t_f32(), {i00, omfx}),
                         b.op(SpvBuilder::OpFMul, b.t_f32(), {i10, fx})});
    const auto bv = b.op(SpvBuilder::OpFAdd, b.t_f32(),
                         {b.op(SpvBuilder::OpFMul, b.t_f32(), {i01, omfx}),
                          b.op(SpvBuilder::OpFMul, b.t_f32(), {i11, fx})});
    return b.op(SpvBuilder::OpFAdd, b.t_f32(),
                {b.op(SpvBuilder::OpFMul, b.t_f32(), {a, omfy}),
                 b.op(SpvBuilder::OpFMul, b.t_f32(), {bv, fy})});
}

std::uint32_t emit_sample_bilinear_f64_spv(
    SpvBuilder& b, std::uint32_t ssbo, std::uint32_t base_off,
    std::uint32_t h_i32, std::uint32_t w_i32,
    std::uint32_t u_f64, std::uint32_t v_f64) {
    const auto w_m1 = b.op(SpvBuilder::OpISub, b.t_i32(), {w_i32, b.c_i32(1)});
    const auto h_m1 = b.op(SpvBuilder::OpISub, b.t_i32(), {h_i32, b.c_i32(1)});
    const auto x0_nonneg = b.op(SpvBuilder::OpFOrdGreaterThanEqual, b.t_bool(), {u_f64, b.c_f64(0.0)});
    const auto y0_nonneg = b.op(SpvBuilder::OpFOrdGreaterThanEqual, b.t_bool(), {v_f64, b.c_f64(0.0)});
    const auto x0 = b.op(SpvBuilder::OpSelect, b.t_i32(), {
        x0_nonneg,
        b.ext_op(b.t_i32(), SpvBuilder::GLSL_SMin, {b.op(SpvBuilder::OpConvertFToS, b.t_i32(), {u_f64}), w_m1}),
        b.c_i32(0)
    });
    const auto y0 = b.op(SpvBuilder::OpSelect, b.t_i32(), {
        y0_nonneg,
        b.ext_op(b.t_i32(), SpvBuilder::GLSL_SMin, {b.op(SpvBuilder::OpConvertFToS, b.t_i32(), {v_f64}), h_m1}),
        b.c_i32(0)
    });
    const auto x1 = b.ext_op(b.t_i32(), SpvBuilder::GLSL_SMin, {b.op(SpvBuilder::OpIAdd, b.t_i32(), {x0, b.c_i32(1)}), w_m1});
    const auto y1 = b.ext_op(b.t_i32(), SpvBuilder::GLSL_SMin, {b.op(SpvBuilder::OpIAdd, b.t_i32(), {y0, b.c_i32(1)}), h_m1});
    const auto fx = b.op(SpvBuilder::OpFSub, b.t_f64(), {u_f64, b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {x0})});
    const auto fy = b.op(SpvBuilder::OpFSub, b.t_f64(), {v_f64, b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {y0})});

    const auto r0 = b.op(SpvBuilder::OpIAdd, b.t_i32(), {base_off, b.op(SpvBuilder::OpIMul, b.t_i32(), {y0, w_i32})});
    const auto r1 = b.op(SpvBuilder::OpIAdd, b.t_i32(), {base_off, b.op(SpvBuilder::OpIMul, b.t_i32(), {y1, w_i32})});
    const auto i00 = b.load_ssbo(ssbo, b.t_f64(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {r0, x0}));
    const auto i10 = b.load_ssbo(ssbo, b.t_f64(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {r0, x1}));
    const auto i01 = b.load_ssbo(ssbo, b.t_f64(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {r1, x0}));
    const auto i11 = b.load_ssbo(ssbo, b.t_f64(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {r1, x1}));

    const auto i0 = b.op(SpvBuilder::OpFAdd, b.t_f64(),
                         {i00, b.op(SpvBuilder::OpFMul, b.t_f64(), {b.op(SpvBuilder::OpFSub, b.t_f64(), {i10, i00}), fx})});
    const auto i1 = b.op(SpvBuilder::OpFAdd, b.t_f64(),
                         {i01, b.op(SpvBuilder::OpFMul, b.t_f64(), {b.op(SpvBuilder::OpFSub, b.t_f64(), {i11, i01}), fx})});
    return b.op(SpvBuilder::OpFAdd, b.t_f64(),
                {i0, b.op(SpvBuilder::OpFMul, b.t_f64(), {b.op(SpvBuilder::OpFSub, b.t_f64(), {i1, i0}), fy})});
}

// -----------------------------------------------------------------------------
// Vulkan SPIR-V Generators: 1. Guided Filter
// -----------------------------------------------------------------------------
std::vector<std::uint32_t> emit_gf_prep_guide_spv(bool is_f64) {
    SpvBuilder b;
    const auto main_fn = b.id();
    const auto v_gid = b.make_builtin(28);
    const auto ssbo_guide = b.make_ssbo(0, is_f64 ? b.t_f64() : b.t_f32(), true, is_f64 ? 8 : 4);
    const auto ssbo_planes = b.make_ssbo(1, b.t_f64(), false, 8);
    // PC: { int full_h, full_w, sub_h, sub_w, guide_ch, subsample }
    const auto pc = b.make_pc({
        {b.t_i32(), 0}, {b.t_i32(), 4}, {b.t_i32(), 8}, {b.t_i32(), 12}, {b.t_i32(), 16}, {b.t_i32(), 20}
    });
    b.init_header(256, 1, 1, main_fn, {v_gid}, true);
    b.begin_main(main_fn);

    const auto var_m = b.make_fn_var(b.t_i32());
    const auto var_g0 = b.make_fn_var(b.t_f64());
    const auto var_g1 = b.make_fn_var(b.t_f64());
    const auto var_g2 = b.make_fn_var(b.t_f64());

    const auto gid_vec = b.load(b.t_uvec3(), v_gid);
    const auto idx = b.op(SpvBuilder::OpBitcast, b.t_i32(), {b.op(SpvBuilder::OpCompositeExtract, b.t_u32(), {gid_vec, 0})});
    const auto fh = b.load_pc(pc, 0, b.t_i32());
    const auto fw = b.load_pc(pc, 1, b.t_i32());
    const auto sh = b.load_pc(pc, 2, b.t_i32());
    const auto sw = b.load_pc(pc, 3, b.t_i32());
    const auto gch = b.load_pc(pc, 4, b.t_i32());
    const auto sub = b.load_pc(pc, 5, b.t_i32());
    const auto n = b.op(SpvBuilder::OpIMul, b.t_i32(), {sh, sw});

    const auto in_bounds = b.op(SpvBuilder::OpSLessThan, b.t_bool(), {idx, n});
    b.if_then(in_bounds, [&] {
        const auto is_sub = b.op(SpvBuilder::OpSGreaterThan, b.t_bool(), {sub, b.c_i32(1)});
        b.if_else(is_sub, [&] {
            const auto y = b.op(SpvBuilder::OpSDiv, b.t_i32(), {idx, sw});
            const auto x = b.op(SpvBuilder::OpSRem, b.t_i32(), {idx, sw});
            const auto sy = b.op(SpvBuilder::OpFDiv, b.t_f64(),
                {b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {fh}), b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {sh})});
            const auto sx = b.op(SpvBuilder::OpFDiv, b.t_f64(),
                {b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {fw}), b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {sw})});
            const auto max_fh = b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {b.op(SpvBuilder::OpISub, b.t_i32(), {fh, b.c_i32(1)})});
            const auto max_fw = b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {b.op(SpvBuilder::OpISub, b.t_i32(), {fw, b.c_i32(1)})});
            const auto fy_raw = b.op(SpvBuilder::OpFSub, b.t_f64(),
                {b.op(SpvBuilder::OpFMul, b.t_f64(), {b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {y}), b.c_f64(0.5)}), sy}), b.c_f64(0.5)});
            const auto fx_raw = b.op(SpvBuilder::OpFSub, b.t_f64(),
                {b.op(SpvBuilder::OpFMul, b.t_f64(), {b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {x}), b.c_f64(0.5)}), sx}), b.c_f64(0.5)});
            const auto fy = b.ext_op(b.t_f64(), SpvBuilder::GLSL_FClamp, {fy_raw, b.c_f64(0.0), max_fh});
            const auto fx = b.ext_op(b.t_f64(), SpvBuilder::GLSL_FClamp, {fx_raw, b.c_f64(0.0), max_fw});
            const auto iy0 = b.op(SpvBuilder::OpConvertFToS, b.t_i32(), {b.ext_op(b.t_f64(), SpvBuilder::GLSL_Floor, {fy})});
            const auto ix0 = b.op(SpvBuilder::OpConvertFToS, b.t_i32(), {b.ext_op(b.t_f64(), SpvBuilder::GLSL_Floor, {fx})});
            const auto iy1 = b.ext_op(b.t_i32(), SpvBuilder::GLSL_SMin, {b.op(SpvBuilder::OpIAdd, b.t_i32(), {iy0, b.c_i32(1)}), b.op(SpvBuilder::OpISub, b.t_i32(), {fh, b.c_i32(1)})});
            const auto ix1 = b.ext_op(b.t_i32(), SpvBuilder::GLSL_SMin, {b.op(SpvBuilder::OpIAdd, b.t_i32(), {ix0, b.c_i32(1)}), b.op(SpvBuilder::OpISub, b.t_i32(), {fw, b.c_i32(1)})});
            const auto wy1 = b.op(SpvBuilder::OpFSub, b.t_f64(), {fy, b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {iy0})});
            const auto wx1 = b.op(SpvBuilder::OpFSub, b.t_f64(), {fx, b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {ix0})});
            const auto wy0 = b.op(SpvBuilder::OpFSub, b.t_f64(), {b.c_f64(1.0), wy1});
            const auto wx0 = b.op(SpvBuilder::OpFSub, b.t_f64(), {b.c_f64(1.0), wx1});
            const auto w00 = b.op(SpvBuilder::OpFMul, b.t_f64(), {wy0, wx0});
            const auto w01 = b.op(SpvBuilder::OpFMul, b.t_f64(), {wy0, wx1});
            const auto w10 = b.op(SpvBuilder::OpFMul, b.t_f64(), {wy1, wx0});
            const auto w11 = b.op(SpvBuilder::OpFMul, b.t_f64(), {wy1, wx1});
            const auto p00 = b.op(SpvBuilder::OpIMul, b.t_i32(), {b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {iy0, fw}), ix0}), gch});
            const auto p01 = b.op(SpvBuilder::OpIMul, b.t_i32(), {b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {iy0, fw}), ix1}), gch});
            const auto p10 = b.op(SpvBuilder::OpIMul, b.t_i32(), {b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {iy1, fw}), ix0}), gch});
            const auto p11 = b.op(SpvBuilder::OpIMul, b.t_i32(), {b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {iy1, fw}), ix1}), gch});

            b.store(var_m, b.c_i32(0));
            b.for_loop(
                [&] { return b.op(SpvBuilder::OpSLessThan, b.t_bool(), {b.load(b.t_i32(), var_m), gch}); },
                [&] { b.store(var_m, b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.load(b.t_i32(), var_m), b.c_i32(1)})); },
                [&](std::uint32_t, std::uint32_t) {
                    const auto m = b.load(b.t_i32(), var_m);
                    const auto v00 = emit_load_as_f64(b, ssbo_guide, b.op(SpvBuilder::OpIAdd, b.t_i32(), {p00, m}), is_f64);
                    const auto v01 = emit_load_as_f64(b, ssbo_guide, b.op(SpvBuilder::OpIAdd, b.t_i32(), {p01, m}), is_f64);
                    const auto v10 = emit_load_as_f64(b, ssbo_guide, b.op(SpvBuilder::OpIAdd, b.t_i32(), {p10, m}), is_f64);
                    const auto v11 = emit_load_as_f64(b, ssbo_guide, b.op(SpvBuilder::OpIAdd, b.t_i32(), {p11, m}), is_f64);
                    const auto val = b.op(SpvBuilder::OpFAdd, b.t_f64(), {
                        b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.op(SpvBuilder::OpFMul, b.t_f64(), {w00, v00}), b.op(SpvBuilder::OpFMul, b.t_f64(), {w01, v01})}),
                        b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.op(SpvBuilder::OpFMul, b.t_f64(), {w10, v10}), b.op(SpvBuilder::OpFMul, b.t_f64(), {w11, v11})})
                    });
                    b.store_ssbo(ssbo_planes, b.t_f64(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {m, n}), idx}), val);
                    b.if_else(b.op(SpvBuilder::OpIEqual, b.t_bool(), {m, b.c_i32(0)}),
                        [&] { b.store(var_g0, val); },
                        [&] {
                            b.if_else(b.op(SpvBuilder::OpIEqual, b.t_bool(), {m, b.c_i32(1)}),
                                [&] { b.store(var_g1, val); },
                                [&] { b.store(var_g2, val); });
                        });
                });
        }, [&] {
            const auto base = b.op(SpvBuilder::OpIMul, b.t_i32(), {idx, gch});
            b.store(var_m, b.c_i32(0));
            b.for_loop(
                [&] { return b.op(SpvBuilder::OpSLessThan, b.t_bool(), {b.load(b.t_i32(), var_m), gch}); },
                [&] { b.store(var_m, b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.load(b.t_i32(), var_m), b.c_i32(1)})); },
                [&](std::uint32_t, std::uint32_t) {
                    const auto m = b.load(b.t_i32(), var_m);
                    const auto val = emit_load_as_f64(b, ssbo_guide, b.op(SpvBuilder::OpIAdd, b.t_i32(), {base, m}), is_f64);
                    b.store_ssbo(ssbo_planes, b.t_f64(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {m, n}), idx}), val);
                    b.if_else(b.op(SpvBuilder::OpIEqual, b.t_bool(), {m, b.c_i32(0)}),
                        [&] { b.store(var_g0, val); },
                        [&] {
                            b.if_else(b.op(SpvBuilder::OpIEqual, b.t_bool(), {m, b.c_i32(1)}),
                                [&] { b.store(var_g1, val); },
                                [&] { b.store(var_g2, val); });
                        });
                });
        });

        const auto g0 = b.load(b.t_f64(), var_g0);
        b.if_else(b.op(SpvBuilder::OpIEqual, b.t_bool(), {gch, b.c_i32(1)}), [&] {
            b.store_ssbo(ssbo_planes, b.t_f64(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {n, idx}),
                         b.op(SpvBuilder::OpFMul, b.t_f64(), {g0, g0}));
        }, [&] {
            const auto g1 = b.load(b.t_f64(), var_g1);
            const auto g2 = b.load(b.t_f64(), var_g2);
            auto st = [&](int p, std::uint32_t a, std::uint32_t av) {
                b.store_ssbo(ssbo_planes, b.t_f64(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {b.c_i32(p), n}), idx}),
                             b.op(SpvBuilder::OpFMul, b.t_f64(), {a, av}));
            };
            st(3, g0, g0); st(4, g0, g1); st(5, g0, g2);
            st(6, g1, g1); st(7, g1, g2); st(8, g2, g2);
        });
    });

    b.ret();
    return b.finish_with_vars(main_fn);
}

std::vector<std::uint32_t> emit_gf_prep_src_spv(bool is_f64) {
    SpvBuilder b;
    const auto main_fn = b.id();
    const auto v_gid = b.make_builtin(28);
    const auto ssbo_src = b.make_ssbo(0, is_f64 ? b.t_f64() : b.t_f32(), true, is_f64 ? 8 : 4);
    const auto ssbo_I = b.make_ssbo(1, b.t_f64(), true, 8);
    const auto ssbo_p = b.make_ssbo(2, b.t_f64(), false, 8);
    // PC: { int full_h, full_w, sub_h, sub_w, guide_ch, src_ch, sc_idx, subsample }
    const auto pc = b.make_pc({
        {b.t_i32(), 0}, {b.t_i32(), 4}, {b.t_i32(), 8}, {b.t_i32(), 12},
        {b.t_i32(), 16}, {b.t_i32(), 20}, {b.t_i32(), 24}, {b.t_i32(), 28}
    });
    b.init_header(256, 1, 1, main_fn, {v_gid}, true);
    b.begin_main(main_fn);

    const auto var_pval = b.make_fn_var(b.t_f64());
    const auto var_m = b.make_fn_var(b.t_i32());

    const auto gid_vec = b.load(b.t_uvec3(), v_gid);
    const auto idx = b.op(SpvBuilder::OpBitcast, b.t_i32(), {b.op(SpvBuilder::OpCompositeExtract, b.t_u32(), {gid_vec, 0})});
    const auto fh = b.load_pc(pc, 0, b.t_i32());
    const auto fw = b.load_pc(pc, 1, b.t_i32());
    const auto sh = b.load_pc(pc, 2, b.t_i32());
    const auto sw = b.load_pc(pc, 3, b.t_i32());
    const auto gch = b.load_pc(pc, 4, b.t_i32());
    const auto sch = b.load_pc(pc, 5, b.t_i32());
    const auto sc_idx = b.load_pc(pc, 6, b.t_i32());
    const auto sub = b.load_pc(pc, 7, b.t_i32());
    const auto n = b.op(SpvBuilder::OpIMul, b.t_i32(), {sh, sw});

    b.if_then(b.op(SpvBuilder::OpSLessThan, b.t_bool(), {idx, n}), [&] {
        b.if_else(b.op(SpvBuilder::OpSGreaterThan, b.t_bool(), {sub, b.c_i32(1)}), [&] {
            const auto y = b.op(SpvBuilder::OpSDiv, b.t_i32(), {idx, sw});
            const auto x = b.op(SpvBuilder::OpSRem, b.t_i32(), {idx, sw});
            const auto sy = b.op(SpvBuilder::OpFDiv, b.t_f64(),
                {b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {fh}), b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {sh})});
            const auto sx = b.op(SpvBuilder::OpFDiv, b.t_f64(),
                {b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {fw}), b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {sw})});
            const auto max_fh = b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {b.op(SpvBuilder::OpISub, b.t_i32(), {fh, b.c_i32(1)})});
            const auto max_fw = b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {b.op(SpvBuilder::OpISub, b.t_i32(), {fw, b.c_i32(1)})});
            const auto fy_raw = b.op(SpvBuilder::OpFSub, b.t_f64(),
                {b.op(SpvBuilder::OpFMul, b.t_f64(), {b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {y}), b.c_f64(0.5)}), sy}), b.c_f64(0.5)});
            const auto fx_raw = b.op(SpvBuilder::OpFSub, b.t_f64(),
                {b.op(SpvBuilder::OpFMul, b.t_f64(), {b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {x}), b.c_f64(0.5)}), sx}), b.c_f64(0.5)});
            const auto fy = b.ext_op(b.t_f64(), SpvBuilder::GLSL_FClamp, {fy_raw, b.c_f64(0.0), max_fh});
            const auto fx = b.ext_op(b.t_f64(), SpvBuilder::GLSL_FClamp, {fx_raw, b.c_f64(0.0), max_fw});
            const auto iy0 = b.op(SpvBuilder::OpConvertFToS, b.t_i32(), {b.ext_op(b.t_f64(), SpvBuilder::GLSL_Floor, {fy})});
            const auto ix0 = b.op(SpvBuilder::OpConvertFToS, b.t_i32(), {b.ext_op(b.t_f64(), SpvBuilder::GLSL_Floor, {fx})});
            const auto iy1 = b.ext_op(b.t_i32(), SpvBuilder::GLSL_SMin, {b.op(SpvBuilder::OpIAdd, b.t_i32(), {iy0, b.c_i32(1)}), b.op(SpvBuilder::OpISub, b.t_i32(), {fh, b.c_i32(1)})});
            const auto ix1 = b.ext_op(b.t_i32(), SpvBuilder::GLSL_SMin, {b.op(SpvBuilder::OpIAdd, b.t_i32(), {ix0, b.c_i32(1)}), b.op(SpvBuilder::OpISub, b.t_i32(), {fw, b.c_i32(1)})});
            const auto wy1 = b.op(SpvBuilder::OpFSub, b.t_f64(), {fy, b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {iy0})});
            const auto wx1 = b.op(SpvBuilder::OpFSub, b.t_f64(), {fx, b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {ix0})});
            const auto wy0 = b.op(SpvBuilder::OpFSub, b.t_f64(), {b.c_f64(1.0), wy1});
            const auto wx0 = b.op(SpvBuilder::OpFSub, b.t_f64(), {b.c_f64(1.0), wx1});
            const auto p00 = b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {iy0, fw}), ix0}), sch}), sc_idx});
            const auto p01 = b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {iy0, fw}), ix1}), sch}), sc_idx});
            const auto p10 = b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {iy1, fw}), ix0}), sch}), sc_idx});
            const auto p11 = b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {iy1, fw}), ix1}), sch}), sc_idx});
            const auto v00 = emit_load_as_f64(b, ssbo_src, p00, is_f64);
            const auto v01 = emit_load_as_f64(b, ssbo_src, p01, is_f64);
            const auto v10 = emit_load_as_f64(b, ssbo_src, p10, is_f64);
            const auto v11 = emit_load_as_f64(b, ssbo_src, p11, is_f64);
            const auto val = b.op(SpvBuilder::OpFAdd, b.t_f64(), {
                b.op(SpvBuilder::OpFAdd, b.t_f64(), {
                    b.op(SpvBuilder::OpFMul, b.t_f64(), {b.op(SpvBuilder::OpFMul, b.t_f64(), {wy0, wx0}), v00}),
                    b.op(SpvBuilder::OpFMul, b.t_f64(), {b.op(SpvBuilder::OpFMul, b.t_f64(), {wy0, wx1}), v01})}),
                b.op(SpvBuilder::OpFAdd, b.t_f64(), {
                    b.op(SpvBuilder::OpFMul, b.t_f64(), {b.op(SpvBuilder::OpFMul, b.t_f64(), {wy1, wx0}), v10}),
                    b.op(SpvBuilder::OpFMul, b.t_f64(), {b.op(SpvBuilder::OpFMul, b.t_f64(), {wy1, wx1}), v11})})
            });
            b.store(var_pval, val);
        }, [&] {
            const auto s_idx = b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {idx, sch}), sc_idx});
            b.store(var_pval, emit_load_as_f64(b, ssbo_src, s_idx, is_f64));
        });

        const auto pval = b.load(b.t_f64(), var_pval);
        b.store_ssbo(ssbo_p, b.t_f64(), idx, pval);
        b.store(var_m, b.c_i32(0));
        b.for_loop(
            [&] { return b.op(SpvBuilder::OpSLessThan, b.t_bool(), {b.load(b.t_i32(), var_m), gch}); },
            [&] { b.store(var_m, b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.load(b.t_i32(), var_m), b.c_i32(1)})); },
            [&](std::uint32_t, std::uint32_t) {
                const auto m = b.load(b.t_i32(), var_m);
                const auto im = b.load_ssbo(ssbo_I, b.t_f64(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {m, n}), idx}));
                const auto mp1 = b.op(SpvBuilder::OpIAdd, b.t_i32(), {m, b.c_i32(1)});
                b.store_ssbo(ssbo_p, b.t_f64(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {mp1, n}), idx}),
                             b.op(SpvBuilder::OpFMul, b.t_f64(), {im, pval}));
            });
    });

    b.ret();
    return b.finish_with_vars(main_fn);
}

std::vector<std::uint32_t> emit_gf_box_1d_spv(bool vertical, bool line_mode) {
    SpvBuilder b;
    const auto main_fn = b.id();
    const auto v_gid = b.make_builtin(28);
    const auto ssbo_src = b.make_ssbo(0, b.t_f64(), true, 8);
    const auto ssbo_dst = b.make_ssbo(1, b.t_f64(), false, 8);
    // PC: { int n_planes, h, w, r }
    const auto pc = b.make_pc({
        {b.t_i32(), 0}, {b.t_i32(), 4}, {b.t_i32(), 8}, {b.t_i32(), 12}
    });
    b.init_header(256, 1, 1, main_fn, {v_gid}, true);
    b.begin_main(main_fn);

    const auto var_k = b.make_fn_var(b.t_i32());
    const auto var_sum = b.make_fn_var(b.t_f64());

    const auto gid_vec = b.load(b.t_uvec3(), v_gid);
    const auto gid = b.op(SpvBuilder::OpBitcast, b.t_i32(), {b.op(SpvBuilder::OpCompositeExtract, b.t_u32(), {gid_vec, 0})});
    const auto np = b.load_pc(pc, 0, b.t_i32());
    const auto h = b.load_pc(pc, 1, b.t_i32());
    const auto w = b.load_pc(pc, 2, b.t_i32());
    const auto r = b.load_pc(pc, 3, b.t_i32());
    const auto n = b.op(SpvBuilder::OpIMul, b.t_i32(), {h, w});

    if (!line_mode) {
        const auto total = b.op(SpvBuilder::OpIMul, b.t_i32(), {np, n});
        b.if_then(b.op(SpvBuilder::OpSLessThan, b.t_bool(), {gid, total}), [&] {
            if (!vertical) {
                const auto x = b.op(SpvBuilder::OpSRem, b.t_i32(), {gid, w});
                const auto row = b.op(SpvBuilder::OpSDiv, b.t_i32(), {gid, w});
                const auto row_base = b.op(SpvBuilder::OpIMul, b.t_i32(), {row, w});
                const auto lo = b.ext_op(b.t_i32(), SpvBuilder::GLSL_SMax, {b.c_i32(0), b.op(SpvBuilder::OpISub, b.t_i32(), {x, r})});
                const auto hi = b.ext_op(b.t_i32(), SpvBuilder::GLSL_SMin, {w, b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIAdd, b.t_i32(), {x, r}), b.c_i32(1)})});
                b.store(var_sum, b.c_f64(0.0));
                b.store(var_k, lo);
                b.for_loop(
                    [&] { return b.op(SpvBuilder::OpSLessThan, b.t_bool(), {b.load(b.t_i32(), var_k), hi}); },
                    [&] { b.store(var_k, b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.load(b.t_i32(), var_k), b.c_i32(1)})); },
                    [&](std::uint32_t, std::uint32_t) {
                        const auto v = b.load_ssbo(ssbo_src, b.t_f64(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {row_base, b.load(b.t_i32(), var_k)}));
                        b.store(var_sum, b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.load(b.t_f64(), var_sum), v}));
                    });
                const auto cnt = b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {b.op(SpvBuilder::OpISub, b.t_i32(), {hi, lo})});
                b.store_ssbo(ssbo_dst, b.t_f64(), gid, b.op(SpvBuilder::OpFDiv, b.t_f64(), {b.load(b.t_f64(), var_sum), cnt}));
            } else {
                const auto p = b.op(SpvBuilder::OpSDiv, b.t_i32(), {gid, n});
                const auto rem = b.op(SpvBuilder::OpSRem, b.t_i32(), {gid, n});
                const auto y = b.op(SpvBuilder::OpSDiv, b.t_i32(), {rem, w});
                const auto x = b.op(SpvBuilder::OpSRem, b.t_i32(), {rem, w});
                const auto col_base = b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {p, n}), x});
                const auto lo = b.ext_op(b.t_i32(), SpvBuilder::GLSL_SMax, {b.c_i32(0), b.op(SpvBuilder::OpISub, b.t_i32(), {y, r})});
                const auto hi = b.ext_op(b.t_i32(), SpvBuilder::GLSL_SMin, {h, b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIAdd, b.t_i32(), {y, r}), b.c_i32(1)})});
                b.store(var_sum, b.c_f64(0.0));
                b.store(var_k, lo);
                b.for_loop(
                    [&] { return b.op(SpvBuilder::OpSLessThan, b.t_bool(), {b.load(b.t_i32(), var_k), hi}); },
                    [&] { b.store(var_k, b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.load(b.t_i32(), var_k), b.c_i32(1)})); },
                    [&](std::uint32_t, std::uint32_t) {
                        const auto k = b.load(b.t_i32(), var_k);
                        const auto v = b.load_ssbo(ssbo_src, b.t_f64(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {col_base, b.op(SpvBuilder::OpIMul, b.t_i32(), {k, w})}));
                        b.store(var_sum, b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.load(b.t_f64(), var_sum), v}));
                    });
                const auto cnt = b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {b.op(SpvBuilder::OpISub, b.t_i32(), {hi, lo})});
                b.store_ssbo(ssbo_dst, b.t_f64(), gid, b.op(SpvBuilder::OpFDiv, b.t_f64(), {b.load(b.t_f64(), var_sum), cnt}));
            }
        });
    } else {
        const auto len = vertical ? h : w;
        const auto stride = vertical ? w : b.c_i32(1);
        const auto n_lines = b.op(SpvBuilder::OpIMul, b.t_i32(), {np, vertical ? w : h});
        b.if_then(b.op(SpvBuilder::OpSLessThan, b.t_bool(), {gid, n_lines}), [&] {
            std::uint32_t base = 0;
            if (!vertical) {
                base = b.op(SpvBuilder::OpIMul, b.t_i32(), {gid, w});
            } else {
                const auto p = b.op(SpvBuilder::OpSDiv, b.t_i32(), {gid, w});
                const auto x = b.op(SpvBuilder::OpSRem, b.t_i32(), {gid, w});
                base = b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {p, n}), x});
            }
            const auto init_hi = b.ext_op(b.t_i32(), SpvBuilder::GLSL_SMin, {len, b.op(SpvBuilder::OpIAdd, b.t_i32(), {r, b.c_i32(1)})});
            b.store(var_sum, b.c_f64(0.0));
            b.store(var_k, b.c_i32(0));
            b.for_loop(
                [&] { return b.op(SpvBuilder::OpSLessThan, b.t_bool(), {b.load(b.t_i32(), var_k), init_hi}); },
                [&] { b.store(var_k, b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.load(b.t_i32(), var_k), b.c_i32(1)})); },
                [&](std::uint32_t, std::uint32_t) {
                    const auto k = b.load(b.t_i32(), var_k);
                    const auto v = b.load_ssbo(ssbo_src, b.t_f64(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {base, b.op(SpvBuilder::OpIMul, b.t_i32(), {k, stride})}));
                    b.store(var_sum, b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.load(b.t_f64(), var_sum), v}));
                });
            b.store_ssbo(ssbo_dst, b.t_f64(), base,
                         b.op(SpvBuilder::OpFDiv, b.t_f64(), {b.load(b.t_f64(), var_sum), b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {init_hi})}));

            b.store(var_k, b.c_i32(1));
            b.for_loop(
                [&] { return b.op(SpvBuilder::OpSLessThan, b.t_bool(), {b.load(b.t_i32(), var_k), len}); },
                [&] { b.store(var_k, b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.load(b.t_i32(), var_k), b.c_i32(1)})); },
                [&](std::uint32_t, std::uint32_t) {
                    const auto pos = b.load(b.t_i32(), var_k);
                    const auto enter = b.op(SpvBuilder::OpIAdd, b.t_i32(), {pos, r});
                    const auto leave = b.op(SpvBuilder::OpISub, b.t_i32(), {b.op(SpvBuilder::OpISub, b.t_i32(), {pos, b.c_i32(1)}), r});
                    b.if_then(b.op(SpvBuilder::OpSLessThan, b.t_bool(), {enter, len}), [&] {
                        const auto v = b.load_ssbo(ssbo_src, b.t_f64(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {base, b.op(SpvBuilder::OpIMul, b.t_i32(), {enter, stride})}));
                        b.store(var_sum, b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.load(b.t_f64(), var_sum), v}));
                    });
                    b.if_then(b.op(SpvBuilder::OpSGreaterThanEqual, b.t_bool(), {leave, b.c_i32(0)}), [&] {
                        const auto v = b.load_ssbo(ssbo_src, b.t_f64(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {base, b.op(SpvBuilder::OpIMul, b.t_i32(), {leave, stride})}));
                        b.store(var_sum, b.op(SpvBuilder::OpFSub, b.t_f64(), {b.load(b.t_f64(), var_sum), v}));
                    });
                    const auto lo = b.ext_op(b.t_i32(), SpvBuilder::GLSL_SMax, {b.c_i32(0), b.op(SpvBuilder::OpISub, b.t_i32(), {pos, r})});
                    const auto hi = b.ext_op(b.t_i32(), SpvBuilder::GLSL_SMin, {len, b.op(SpvBuilder::OpIAdd, b.t_i32(), {enter, b.c_i32(1)})});
                    const auto cnt = b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {b.op(SpvBuilder::OpISub, b.t_i32(), {hi, lo})});
                    b.store_ssbo(ssbo_dst, b.t_f64(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {base, b.op(SpvBuilder::OpIMul, b.t_i32(), {pos, stride})}),
                                 b.op(SpvBuilder::OpFDiv, b.t_f64(), {b.load(b.t_f64(), var_sum), cnt}));
                });
        });
    }

    b.ret();
    return b.finish_with_vars(main_fn);
}

std::vector<std::uint32_t> emit_gf_solve_inv_cov_spv() {
    SpvBuilder b;
    const auto main_fn = b.id();
    const auto v_gid = b.make_builtin(28);
    const auto ssbo_mean = b.make_ssbo(0, b.t_f64(), true, 8);
    const auto ssbo_inv = b.make_ssbo(1, b.t_f64(), false, 8);
    // PC: { double eps; int n, guide_ch }
    const auto pc = b.make_pc({{b.t_f64(), 0}, {b.t_i32(), 8}, {b.t_i32(), 12}});
    b.init_header(256, 1, 1, main_fn, {v_gid}, true);
    b.begin_main(main_fn);

    const auto var_k = b.make_fn_var(b.t_i32());

    const auto gid_vec = b.load(b.t_uvec3(), v_gid);
    const auto i = b.op(SpvBuilder::OpBitcast, b.t_i32(), {b.op(SpvBuilder::OpCompositeExtract, b.t_u32(), {gid_vec, 0})});
    const auto eps = b.load_pc(pc, 0, b.t_f64());
    const auto n = b.load_pc(pc, 1, b.t_i32());
    const auto gch = b.load_pc(pc, 2, b.t_i32());

    b.if_then(b.op(SpvBuilder::OpSLessThan, b.t_bool(), {i, n}), [&] {
        auto ld = [&](int p) {
            return b.load_ssbo(ssbo_mean, b.t_f64(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {b.c_i32(p), n}), i}));
        };
        b.if_else(b.op(SpvBuilder::OpIEqual, b.t_bool(), {gch, b.c_i32(1)}), [&] {
            const auto m0 = ld(0), m00 = ld(1);
            const auto raw_v = b.op(SpvBuilder::OpFSub, b.t_f64(), {m00, b.op(SpvBuilder::OpFMul, b.t_f64(), {m0, m0})});
            const auto v = b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.ext_op(b.t_f64(), SpvBuilder::GLSL_FMax, {raw_v, b.c_f64(0.0)}), eps});
            const auto ok = b.op(SpvBuilder::OpFOrdGreaterThan, b.t_bool(), {v, b.c_f64(1e-30)});
            const auto inv = b.op(SpvBuilder::OpSelect, b.t_f64(), {ok, b.op(SpvBuilder::OpFDiv, b.t_f64(), {b.c_f64(1.0), v}), b.c_f64(0.0)});
            b.store_ssbo(ssbo_inv, b.t_f64(), i, inv);
        }, [&] {
            const auto m0 = ld(0), m1 = ld(1), m2 = ld(2);
            const auto s00_r = b.op(SpvBuilder::OpFSub, b.t_f64(), {ld(3), b.op(SpvBuilder::OpFMul, b.t_f64(), {m0, m0})});
            const auto s00 = b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.ext_op(b.t_f64(), SpvBuilder::GLSL_FMax, {s00_r, b.c_f64(0.0)}), eps});
            const auto s01 = b.op(SpvBuilder::OpFSub, b.t_f64(), {ld(4), b.op(SpvBuilder::OpFMul, b.t_f64(), {m0, m1})});
            const auto s02 = b.op(SpvBuilder::OpFSub, b.t_f64(), {ld(5), b.op(SpvBuilder::OpFMul, b.t_f64(), {m0, m2})});
            const auto s11_r = b.op(SpvBuilder::OpFSub, b.t_f64(), {ld(6), b.op(SpvBuilder::OpFMul, b.t_f64(), {m1, m1})});
            const auto s11 = b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.ext_op(b.t_f64(), SpvBuilder::GLSL_FMax, {s11_r, b.c_f64(0.0)}), eps});
            const auto s12 = b.op(SpvBuilder::OpFSub, b.t_f64(), {ld(7), b.op(SpvBuilder::OpFMul, b.t_f64(), {m1, m2})});
            const auto s22_r = b.op(SpvBuilder::OpFSub, b.t_f64(), {ld(8), b.op(SpvBuilder::OpFMul, b.t_f64(), {m2, m2})});
            const auto s22 = b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.ext_op(b.t_f64(), SpvBuilder::GLSL_FMax, {s22_r, b.c_f64(0.0)}), eps});

            auto sub2 = [&](std::uint32_t a, std::uint32_t bv, std::uint32_t c, std::uint32_t d) {
                return b.op(SpvBuilder::OpFSub, b.t_f64(), {b.op(SpvBuilder::OpFMul, b.t_f64(), {a, bv}), b.op(SpvBuilder::OpFMul, b.t_f64(), {c, d})});
            };
            const auto c00 = sub2(s11, s22, s12, s12);
            const auto c01 = sub2(s02, s12, s01, s22);
            const auto c02 = sub2(s01, s12, s02, s11);
            const auto c11 = sub2(s00, s22, s02, s02);
            const auto c12 = sub2(s01, s02, s00, s12);
            const auto c22 = sub2(s00, s11, s01, s01);
            const auto det = b.op(SpvBuilder::OpFAdd, b.t_f64(), {
                b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.op(SpvBuilder::OpFMul, b.t_f64(), {s00, c00}), b.op(SpvBuilder::OpFMul, b.t_f64(), {s01, c01})}),
                b.op(SpvBuilder::OpFMul, b.t_f64(), {s02, c02})
            });
            const auto abs_det = b.ext_op(b.t_f64(), SpvBuilder::GLSL_FAbs, {det});
            b.if_else(b.op(SpvBuilder::OpFOrdGreaterThan, b.t_bool(), {abs_det, b.c_f64(1e-30)}), [&] {
                const auto idet = b.op(SpvBuilder::OpFDiv, b.t_f64(), {b.c_f64(1.0), det});
                auto st = [&](int k, std::uint32_t v) {
                    b.store_ssbo(ssbo_inv, b.t_f64(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {b.c_i32(k), n}), i}),
                                 b.op(SpvBuilder::OpFMul, b.t_f64(), {v, idet}));
                };
                st(0, c00); st(1, c01); st(2, c02); st(3, c11); st(4, c12); st(5, c22);
            }, [&] {
                b.store(var_k, b.c_i32(0));
                b.for_loop(
                    [&] { return b.op(SpvBuilder::OpSLessThan, b.t_bool(), {b.load(b.t_i32(), var_k), b.c_i32(6)}); },
                    [&] { b.store(var_k, b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.load(b.t_i32(), var_k), b.c_i32(1)})); },
                    [&](std::uint32_t, std::uint32_t) {
                        const auto k = b.load(b.t_i32(), var_k);
                        b.store_ssbo(ssbo_inv, b.t_f64(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {k, n}), i}), b.c_f64(0.0));
                    });
            });
        });
    });

    b.ret();
    return b.finish_with_vars(main_fn);
}

std::vector<std::uint32_t> emit_gf_solve_ab_spv() {
    SpvBuilder b;
    const auto main_fn = b.id();
    const auto v_gid = b.make_builtin(28);
    const auto ssbo_mean_I = b.make_ssbo(0, b.t_f64(), true, 8);
    const auto ssbo_inv = b.make_ssbo(1, b.t_f64(), true, 8);
    const auto ssbo_mean_p = b.make_ssbo(2, b.t_f64(), true, 8);
    const auto ssbo_ab = b.make_ssbo(3, b.t_f64(), false, 8);
    const auto pc = b.make_pc({{b.t_i32(), 0}, {b.t_i32(), 4}});
    b.init_header(256, 1, 1, main_fn, {v_gid}, true);
    b.begin_main(main_fn);

    const auto gid_vec = b.load(b.t_uvec3(), v_gid);
    const auto i = b.op(SpvBuilder::OpBitcast, b.t_i32(), {b.op(SpvBuilder::OpCompositeExtract, b.t_u32(), {gid_vec, 0})});
    const auto n = b.load_pc(pc, 0, b.t_i32());
    const auto gch = b.load_pc(pc, 1, b.t_i32());

    b.if_then(b.op(SpvBuilder::OpSLessThan, b.t_bool(), {i, n}), [&] {
        const auto mp = b.load_ssbo(ssbo_mean_p, b.t_f64(), i);
        auto ld_I = [&](int m) {
            return b.load_ssbo(ssbo_mean_I, b.t_f64(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {b.c_i32(m), n}), i}));
        };
        auto ld_p = [&](int m) {
            return b.load_ssbo(ssbo_mean_p, b.t_f64(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {b.c_i32(m), n}), i}));
        };
        auto ld_iv = [&](int k) {
            return b.load_ssbo(ssbo_inv, b.t_f64(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {b.c_i32(k), n}), i}));
        };
        auto st_ab = [&](int k, std::uint32_t v) {
            b.store_ssbo(ssbo_ab, b.t_f64(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {b.c_i32(k), n}), i}), v);
        };

        b.if_else(b.op(SpvBuilder::OpIEqual, b.t_bool(), {gch, b.c_i32(1)}), [&] {
            const auto m0 = ld_I(0);
            const auto cov0 = b.op(SpvBuilder::OpFSub, b.t_f64(), {ld_p(1), b.op(SpvBuilder::OpFMul, b.t_f64(), {m0, mp})});
            const auto a0 = b.op(SpvBuilder::OpFMul, b.t_f64(), {cov0, ld_iv(0)});
            const auto bv = b.op(SpvBuilder::OpFSub, b.t_f64(), {mp, b.op(SpvBuilder::OpFMul, b.t_f64(), {a0, m0})});
            st_ab(0, a0);
            st_ab(1, bv);
        }, [&] {
            const auto m0 = ld_I(0), m1 = ld_I(1), m2 = ld_I(2);
            const auto c0 = b.op(SpvBuilder::OpFSub, b.t_f64(), {ld_p(1), b.op(SpvBuilder::OpFMul, b.t_f64(), {m0, mp})});
            const auto c1 = b.op(SpvBuilder::OpFSub, b.t_f64(), {ld_p(2), b.op(SpvBuilder::OpFMul, b.t_f64(), {m1, mp})});
            const auto c2 = b.op(SpvBuilder::OpFSub, b.t_f64(), {ld_p(3), b.op(SpvBuilder::OpFMul, b.t_f64(), {m2, mp})});
            const auto iv0 = ld_iv(0), iv1 = ld_iv(1), iv2 = ld_iv(2), iv3 = ld_iv(3), iv4 = ld_iv(4), iv5 = ld_iv(5);
            auto dot3 = [&](std::uint32_t x0, std::uint32_t x1, std::uint32_t x2,
                            std::uint32_t y0, std::uint32_t y1, std::uint32_t y2) {
                return b.op(SpvBuilder::OpFAdd, b.t_f64(), {
                    b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.op(SpvBuilder::OpFMul, b.t_f64(), {x0, y0}), b.op(SpvBuilder::OpFMul, b.t_f64(), {x1, y1})}),
                    b.op(SpvBuilder::OpFMul, b.t_f64(), {x2, y2})
                });
            };
            const auto a0 = dot3(iv0, iv1, iv2, c0, c1, c2);
            const auto a1 = dot3(iv1, iv3, iv4, c0, c1, c2);
            const auto a2 = dot3(iv2, iv4, iv5, c0, c1, c2);
            const auto bv = b.op(SpvBuilder::OpFSub, b.t_f64(), {mp, dot3(a0, a1, a2, m0, m1, m2)});
            st_ab(0, a0); st_ab(1, a1); st_ab(2, a2); st_ab(3, bv);
        });
    });

    b.ret();
    return b.finish_with_vars(main_fn);
}

std::vector<std::uint32_t> emit_gf_reconstruct_spv(bool is_f64) {
    SpvBuilder b;
    const auto main_fn = b.id();
    const auto v_gid = b.make_builtin(28);
    const auto ssbo_mean_ab = b.make_ssbo(0, b.t_f64(), true, 8);
    const auto ssbo_guide = b.make_ssbo(1, is_f64 ? b.t_f64() : b.t_f32(), true, is_f64 ? 8 : 4);
    const auto ssbo_dst = b.make_ssbo(2, is_f64 ? b.t_f64() : b.t_f32(), false, is_f64 ? 8 : 4);
    // PC: { int full_h, full_w, sub_h, sub_w, guide_ch, src_ch, sc_idx, subsample }
    const auto pc = b.make_pc({
        {b.t_i32(), 0}, {b.t_i32(), 4}, {b.t_i32(), 8}, {b.t_i32(), 12},
        {b.t_i32(), 16}, {b.t_i32(), 20}, {b.t_i32(), 24}, {b.t_i32(), 28}
    });
    b.init_header(256, 1, 1, main_fn, {v_gid}, true);
    b.begin_main(main_fn);

    const auto var_q = b.make_fn_var(b.t_f64());
    const auto var_m = b.make_fn_var(b.t_i32());

    const auto gid_vec = b.load(b.t_uvec3(), v_gid);
    const auto i = b.op(SpvBuilder::OpBitcast, b.t_i32(), {b.op(SpvBuilder::OpCompositeExtract, b.t_u32(), {gid_vec, 0})});
    const auto fh = b.load_pc(pc, 0, b.t_i32());
    const auto fw = b.load_pc(pc, 1, b.t_i32());
    const auto sh = b.load_pc(pc, 2, b.t_i32());
    const auto sw = b.load_pc(pc, 3, b.t_i32());
    const auto gch = b.load_pc(pc, 4, b.t_i32());
    const auto sch = b.load_pc(pc, 5, b.t_i32());
    const auto sc_idx = b.load_pc(pc, 6, b.t_i32());
    const auto sub = b.load_pc(pc, 7, b.t_i32());
    const auto full_n = b.op(SpvBuilder::OpIMul, b.t_i32(), {fh, fw});
    const auto sub_n = b.op(SpvBuilder::OpIMul, b.t_i32(), {sh, sw});

    b.if_then(b.op(SpvBuilder::OpSLessThan, b.t_bool(), {i, full_n}), [&] {
        b.if_else(b.op(SpvBuilder::OpSGreaterThan, b.t_bool(), {sub, b.c_i32(1)}), [&] {
            const auto y = b.op(SpvBuilder::OpSDiv, b.t_i32(), {i, fw});
            const auto x = b.op(SpvBuilder::OpSRem, b.t_i32(), {i, fw});
            const auto sy = b.op(SpvBuilder::OpFDiv, b.t_f64(),
                {b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {sh}), b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {fh})});
            const auto sx = b.op(SpvBuilder::OpFDiv, b.t_f64(),
                {b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {sw}), b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {fw})});
            const auto max_sh = b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {b.op(SpvBuilder::OpISub, b.t_i32(), {sh, b.c_i32(1)})});
            const auto max_sw = b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {b.op(SpvBuilder::OpISub, b.t_i32(), {sw, b.c_i32(1)})});
            const auto fy_raw = b.op(SpvBuilder::OpFSub, b.t_f64(),
                {b.op(SpvBuilder::OpFMul, b.t_f64(), {b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {y}), b.c_f64(0.5)}), sy}), b.c_f64(0.5)});
            const auto fx_raw = b.op(SpvBuilder::OpFSub, b.t_f64(),
                {b.op(SpvBuilder::OpFMul, b.t_f64(), {b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {x}), b.c_f64(0.5)}), sx}), b.c_f64(0.5)});
            const auto fy = b.ext_op(b.t_f64(), SpvBuilder::GLSL_FClamp, {fy_raw, b.c_f64(0.0), max_sh});
            const auto fx = b.ext_op(b.t_f64(), SpvBuilder::GLSL_FClamp, {fx_raw, b.c_f64(0.0), max_sw});
            const auto iy0 = b.op(SpvBuilder::OpConvertFToS, b.t_i32(), {b.ext_op(b.t_f64(), SpvBuilder::GLSL_Floor, {fy})});
            const auto ix0 = b.op(SpvBuilder::OpConvertFToS, b.t_i32(), {b.ext_op(b.t_f64(), SpvBuilder::GLSL_Floor, {fx})});
            const auto iy1 = b.ext_op(b.t_i32(), SpvBuilder::GLSL_SMin, {b.op(SpvBuilder::OpIAdd, b.t_i32(), {iy0, b.c_i32(1)}), b.op(SpvBuilder::OpISub, b.t_i32(), {sh, b.c_i32(1)})});
            const auto ix1 = b.ext_op(b.t_i32(), SpvBuilder::GLSL_SMin, {b.op(SpvBuilder::OpIAdd, b.t_i32(), {ix0, b.c_i32(1)}), b.op(SpvBuilder::OpISub, b.t_i32(), {sw, b.c_i32(1)})});
            const auto wy1 = b.op(SpvBuilder::OpFSub, b.t_f64(), {fy, b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {iy0})});
            const auto wx1 = b.op(SpvBuilder::OpFSub, b.t_f64(), {fx, b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {ix0})});
            const auto wy0 = b.op(SpvBuilder::OpFSub, b.t_f64(), {b.c_f64(1.0), wy1});
            const auto wx0 = b.op(SpvBuilder::OpFSub, b.t_f64(), {b.c_f64(1.0), wx1});
            const auto w00 = b.op(SpvBuilder::OpFMul, b.t_f64(), {wy0, wx0});
            const auto w01 = b.op(SpvBuilder::OpFMul, b.t_f64(), {wy0, wx1});
            const auto w10 = b.op(SpvBuilder::OpFMul, b.t_f64(), {wy1, wx0});
            const auto w11 = b.op(SpvBuilder::OpFMul, b.t_f64(), {wy1, wx1});
            const auto p00 = b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {iy0, sw}), ix0});
            const auto p01 = b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {iy0, sw}), ix1});
            const auto p10 = b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {iy1, sw}), ix0});
            const auto p11 = b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {iy1, sw}), ix1});

            auto interp = [&](std::uint32_t plane) {
                const auto off = b.op(SpvBuilder::OpIMul, b.t_i32(), {plane, sub_n});
                const auto v00 = b.load_ssbo(ssbo_mean_ab, b.t_f64(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {off, p00}));
                const auto v01 = b.load_ssbo(ssbo_mean_ab, b.t_f64(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {off, p01}));
                const auto v10 = b.load_ssbo(ssbo_mean_ab, b.t_f64(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {off, p10}));
                const auto v11 = b.load_ssbo(ssbo_mean_ab, b.t_f64(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {off, p11}));
                return b.op(SpvBuilder::OpFAdd, b.t_f64(), {
                    b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.op(SpvBuilder::OpFMul, b.t_f64(), {w00, v00}), b.op(SpvBuilder::OpFMul, b.t_f64(), {w01, v01})}),
                    b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.op(SpvBuilder::OpFMul, b.t_f64(), {w10, v10}), b.op(SpvBuilder::OpFMul, b.t_f64(), {w11, v11})})
                });
            };
            b.store(var_q, interp(gch));
            b.store(var_m, b.c_i32(0));
            b.for_loop(
                [&] { return b.op(SpvBuilder::OpSLessThan, b.t_bool(), {b.load(b.t_i32(), var_m), gch}); },
                [&] { b.store(var_m, b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.load(b.t_i32(), var_m), b.c_i32(1)})); },
                [&](std::uint32_t, std::uint32_t) {
                    const auto m = b.load(b.t_i32(), var_m);
                    const auto am = interp(m);
                    const auto gm = emit_load_as_f64(b, ssbo_guide, b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {i, gch}), m}), is_f64);
                    b.store(var_q, b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.load(b.t_f64(), var_q), b.op(SpvBuilder::OpFMul, b.t_f64(), {am, gm})}));
                });
        }, [&] {
            b.store(var_q, b.load_ssbo(ssbo_mean_ab, b.t_f64(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {gch, sub_n}), i})));
            b.store(var_m, b.c_i32(0));
            b.for_loop(
                [&] { return b.op(SpvBuilder::OpSLessThan, b.t_bool(), {b.load(b.t_i32(), var_m), gch}); },
                [&] { b.store(var_m, b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.load(b.t_i32(), var_m), b.c_i32(1)})); },
                [&](std::uint32_t, std::uint32_t) {
                    const auto m = b.load(b.t_i32(), var_m);
                    const auto am = b.load_ssbo(ssbo_mean_ab, b.t_f64(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {m, sub_n}), i}));
                    const auto gm = emit_load_as_f64(b, ssbo_guide, b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {i, gch}), m}), is_f64);
                    b.store(var_q, b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.load(b.t_f64(), var_q), b.op(SpvBuilder::OpFMul, b.t_f64(), {am, gm})}));
                });
        });
        const auto dst_idx = b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {i, sch}), sc_idx});
        emit_store_from_f64(b, ssbo_dst, dst_idx, b.load(b.t_f64(), var_q), is_f64);
    });

    b.ret();
    return b.finish_with_vars(main_fn);
}

// -----------------------------------------------------------------------------
// Vulkan SPIR-V Generators: 2. Bilateral Grid
// -----------------------------------------------------------------------------
std::vector<std::uint32_t> emit_bg_blur_axis_spv() {
    SpvBuilder b;
    const auto main_fn = b.id();
    const auto v_gid = b.make_builtin(28);
    const auto ssbo_src = b.make_ssbo(0, b.t_f64(), true, 8);
    const auto ssbo_dst = b.make_ssbo(1, b.t_f64(), false, 8);
    // PC: { int gh, gw, gr, stride_dim, axis }
    const auto pc = b.make_pc({
        {b.t_i32(), 0}, {b.t_i32(), 4}, {b.t_i32(), 8}, {b.t_i32(), 12}, {b.t_i32(), 16}
    });
    b.init_header(256, 1, 1, main_fn, {v_gid}, true);
    b.begin_main(main_fn);

    const auto var_acc = b.make_fn_var(b.t_f64());

    const auto gid_vec = b.load(b.t_uvec3(), v_gid);
    const auto gid = b.op(SpvBuilder::OpBitcast, b.t_i32(), {b.op(SpvBuilder::OpCompositeExtract, b.t_u32(), {gid_vec, 0})});
    const auto gh = b.load_pc(pc, 0, b.t_i32());
    const auto gw = b.load_pc(pc, 1, b.t_i32());
    const auto gr = b.load_pc(pc, 2, b.t_i32());
    const auto sd = b.load_pc(pc, 3, b.t_i32());
    const auto axis = b.load_pc(pc, 4, b.t_i32());

    const auto col_stride = b.op(SpvBuilder::OpIMul, b.t_i32(), {gr, sd});
    const auto row_stride = b.op(SpvBuilder::OpIMul, b.t_i32(), {gw, col_stride});
    const auto total = b.op(SpvBuilder::OpIMul, b.t_i32(), {gh, row_stride});

    b.if_then(b.op(SpvBuilder::OpSLessThan, b.t_bool(), {gid, total}), [&] {
        const auto cell = b.op(SpvBuilder::OpSDiv, b.t_i32(), {gid, sd});
        const auto r = b.op(SpvBuilder::OpSRem, b.t_i32(), {cell, gr});
        const auto yx = b.op(SpvBuilder::OpSDiv, b.t_i32(), {cell, gr});
        const auto x = b.op(SpvBuilder::OpSRem, b.t_i32(), {yx, gw});
        const auto y = b.op(SpvBuilder::OpSDiv, b.t_i32(), {yx, gw});

        const auto is_r = b.op(SpvBuilder::OpIEqual, b.t_bool(), {axis, b.c_i32(0)});
        const auto is_x = b.op(SpvBuilder::OpIEqual, b.t_bool(), {axis, b.c_i32(1)});
        const auto coord = b.op(SpvBuilder::OpSelect, b.t_i32(), {is_r, r, b.op(SpvBuilder::OpSelect, b.t_i32(), {is_x, x, y})});
        const auto dim_len = b.op(SpvBuilder::OpSelect, b.t_i32(), {is_r, gr, b.op(SpvBuilder::OpSelect, b.t_i32(), {is_x, gw, gh})});
        const auto step = b.op(SpvBuilder::OpSelect, b.t_i32(), {is_r, sd, b.op(SpvBuilder::OpSelect, b.t_i32(), {is_x, col_stride, row_stride})});

        const auto c0 = b.load_ssbo(ssbo_src, b.t_f64(), gid);
        b.store(var_acc, b.op(SpvBuilder::OpFMul, b.t_f64(), {b.c_f64(6.0), c0}));
        b.if_then(b.op(SpvBuilder::OpSGreaterThanEqual, b.t_bool(), {coord, b.c_i32(2)}), [&] {
            const auto v = b.load_ssbo(ssbo_src, b.t_f64(), b.op(SpvBuilder::OpISub, b.t_i32(), {gid, b.op(SpvBuilder::OpIMul, b.t_i32(), {b.c_i32(2), step})}));
            b.store(var_acc, b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.load(b.t_f64(), var_acc), v}));
        });
        b.if_then(b.op(SpvBuilder::OpSGreaterThanEqual, b.t_bool(), {coord, b.c_i32(1)}), [&] {
            const auto v = b.load_ssbo(ssbo_src, b.t_f64(), b.op(SpvBuilder::OpISub, b.t_i32(), {gid, step}));
            b.store(var_acc, b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.load(b.t_f64(), var_acc), b.op(SpvBuilder::OpFMul, b.t_f64(), {b.c_f64(4.0), v})}));
        });
        b.if_then(b.op(SpvBuilder::OpSLessThan, b.t_bool(), {b.op(SpvBuilder::OpIAdd, b.t_i32(), {coord, b.c_i32(1)}), dim_len}), [&] {
            const auto v = b.load_ssbo(ssbo_src, b.t_f64(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {gid, step}));
            b.store(var_acc, b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.load(b.t_f64(), var_acc), b.op(SpvBuilder::OpFMul, b.t_f64(), {b.c_f64(4.0), v})}));
        });
        b.if_then(b.op(SpvBuilder::OpSLessThan, b.t_bool(), {b.op(SpvBuilder::OpIAdd, b.t_i32(), {coord, b.c_i32(2)}), dim_len}), [&] {
            const auto v = b.load_ssbo(ssbo_src, b.t_f64(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {gid, b.op(SpvBuilder::OpIMul, b.t_i32(), {b.c_i32(2), step})}));
            b.store(var_acc, b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.load(b.t_f64(), var_acc), v}));
        });
        b.store_ssbo(ssbo_dst, b.t_f64(), gid, b.op(SpvBuilder::OpFMul, b.t_f64(), {b.load(b.t_f64(), var_acc), b.c_f64(1.0 / 16.0)}));
    });

    b.ret();
    return b.finish_with_vars(main_fn);
}

std::vector<std::uint32_t> emit_bg_slice_spv(bool is_f64) {
    SpvBuilder b;
    const auto main_fn = b.id();
    const auto v_gid = b.make_builtin(28);
    const auto ssbo_grid = b.make_ssbo(0, b.t_f64(), true, 8);
    const auto ssbo_rng = b.make_ssbo(1, b.t_f64(), true, 8);
    const auto ssbo_src = b.make_ssbo(2, is_f64 ? b.t_f64() : b.t_f32(), true, is_f64 ? 8 : 4);
    const auto ssbo_dst = b.make_ssbo(3, is_f64 ? b.t_f64() : b.t_f32(), false, is_f64 ? 8 : 4);
    // PC: { double sigma_s, sigma_r, i_min; int h, w, ch, gw, gr }
    const auto pc = b.make_pc({
        {b.t_f64(), 0}, {b.t_f64(), 8}, {b.t_f64(), 16},
        {b.t_i32(), 24}, {b.t_i32(), 28}, {b.t_i32(), 32}, {b.t_i32(), 36}, {b.t_i32(), 40}
    });
    b.init_header(256, 1, 1, main_fn, {v_gid}, true);
    b.begin_main(main_fn);

    const auto var_wgt = b.make_fn_var(b.t_f64());
    const auto var_acc = b.make_fn_var(b.t_f64());
    const auto var_c = b.make_fn_var(b.t_i32());
    const auto var_dy = b.make_fn_var(b.t_i32());
    const auto var_dx = b.make_fn_var(b.t_i32());
    const auto var_dr = b.make_fn_var(b.t_i32());

    const auto gid_vec = b.load(b.t_uvec3(), v_gid);
    const auto pix = b.op(SpvBuilder::OpBitcast, b.t_i32(), {b.op(SpvBuilder::OpCompositeExtract, b.t_u32(), {gid_vec, 0})});
    const auto sig_s = b.load_pc(pc, 0, b.t_f64());
    const auto sig_r = b.load_pc(pc, 1, b.t_f64());
    const auto i_min = b.load_pc(pc, 2, b.t_f64());
    const auto h = b.load_pc(pc, 3, b.t_i32());
    const auto w = b.load_pc(pc, 4, b.t_i32());
    const auto ch = b.load_pc(pc, 5, b.t_i32());
    const auto gw = b.load_pc(pc, 6, b.t_i32());
    const auto gr = b.load_pc(pc, 7, b.t_i32());

    b.if_then(b.op(SpvBuilder::OpSLessThan, b.t_bool(), {pix, b.op(SpvBuilder::OpIMul, b.t_i32(), {h, w})}), [&] {
        const auto y = b.op(SpvBuilder::OpSDiv, b.t_i32(), {pix, w});
        const auto x = b.op(SpvBuilder::OpSRem, b.t_i32(), {pix, w});
        const auto sd = b.op(SpvBuilder::OpIAdd, b.t_i32(), {ch, b.c_i32(1)});
        const auto col_stride = b.op(SpvBuilder::OpIMul, b.t_i32(), {gr, sd});
        const auto row_stride = b.op(SpvBuilder::OpIMul, b.t_i32(), {gw, col_stride});

        const auto fy = b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.op(SpvBuilder::OpFDiv, b.t_f64(), {b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {y}), sig_s}), b.c_f64(2.0)});
        const auto fx = b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.op(SpvBuilder::OpFDiv, b.t_f64(), {b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {x}), sig_s}), b.c_f64(2.0)});
        const auto fr = b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.op(SpvBuilder::OpFDiv, b.t_f64(), {b.op(SpvBuilder::OpFSub, b.t_f64(), {b.load_ssbo(ssbo_rng, b.t_f64(), pix), i_min}), sig_r}), b.c_f64(2.0)});

        const auto iy0 = b.op(SpvBuilder::OpConvertFToS, b.t_i32(), {b.ext_op(b.t_f64(), SpvBuilder::GLSL_Floor, {fy})});
        const auto ix0 = b.op(SpvBuilder::OpConvertFToS, b.t_i32(), {b.ext_op(b.t_f64(), SpvBuilder::GLSL_Floor, {fx})});
        const auto ir0 = b.op(SpvBuilder::OpConvertFToS, b.t_i32(), {b.ext_op(b.t_f64(), SpvBuilder::GLSL_Floor, {fr})});
        const auto ty = b.op(SpvBuilder::OpFSub, b.t_f64(), {fy, b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {iy0})});
        const auto tx = b.op(SpvBuilder::OpFSub, b.t_f64(), {fx, b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {ix0})});
        const auto tr = b.op(SpvBuilder::OpFSub, b.t_f64(), {fr, b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {ir0})});

        auto trilinear_eval = [&](std::uint32_t chan_off) {
            b.store(var_acc, b.c_f64(0.0));
            b.store(var_dy, b.c_i32(0));
            b.for_loop(
                [&] { return b.op(SpvBuilder::OpSLessThan, b.t_bool(), {b.load(b.t_i32(), var_dy), b.c_i32(2)}); },
                [&] { b.store(var_dy, b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.load(b.t_i32(), var_dy), b.c_i32(1)})); },
                [&](std::uint32_t, std::uint32_t) {
                    const auto dy = b.load(b.t_i32(), var_dy);
                    const auto wy = b.op(SpvBuilder::OpSelect, b.t_f64(), {b.op(SpvBuilder::OpIEqual, b.t_bool(), {dy, b.c_i32(0)}), b.op(SpvBuilder::OpFSub, b.t_f64(), {b.c_f64(1.0), ty}), ty});
                    const auto oy = b.op(SpvBuilder::OpIMul, b.t_i32(), {b.op(SpvBuilder::OpIAdd, b.t_i32(), {iy0, dy}), row_stride});
                    b.store(var_dx, b.c_i32(0));
                    b.for_loop(
                        [&] { return b.op(SpvBuilder::OpSLessThan, b.t_bool(), {b.load(b.t_i32(), var_dx), b.c_i32(2)}); },
                        [&] { b.store(var_dx, b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.load(b.t_i32(), var_dx), b.c_i32(1)})); },
                        [&](std::uint32_t, std::uint32_t) {
                            const auto dx = b.load(b.t_i32(), var_dx);
                            const auto wx = b.op(SpvBuilder::OpSelect, b.t_f64(), {b.op(SpvBuilder::OpIEqual, b.t_bool(), {dx, b.c_i32(0)}), b.op(SpvBuilder::OpFSub, b.t_f64(), {b.c_f64(1.0), tx}), tx});
                            const auto wxy = b.op(SpvBuilder::OpFMul, b.t_f64(), {wy, wx});
                            const auto oxy = b.op(SpvBuilder::OpIAdd, b.t_i32(), {oy, b.op(SpvBuilder::OpIMul, b.t_i32(), {b.op(SpvBuilder::OpIAdd, b.t_i32(), {ix0, dx}), col_stride})});
                            b.store(var_dr, b.c_i32(0));
                            b.for_loop(
                                [&] { return b.op(SpvBuilder::OpSLessThan, b.t_bool(), {b.load(b.t_i32(), var_dr), b.c_i32(2)}); },
                                [&] { b.store(var_dr, b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.load(b.t_i32(), var_dr), b.c_i32(1)})); },
                                [&](std::uint32_t, std::uint32_t) {
                                    const auto dr = b.load(b.t_i32(), var_dr);
                                    const auto wr = b.op(SpvBuilder::OpSelect, b.t_f64(), {b.op(SpvBuilder::OpIEqual, b.t_bool(), {dr, b.c_i32(0)}), b.op(SpvBuilder::OpFSub, b.t_f64(), {b.c_f64(1.0), tr}), tr});
                                    const auto wt = b.op(SpvBuilder::OpFMul, b.t_f64(), {wxy, wr});
                                    const auto idx = b.op(SpvBuilder::OpIAdd, b.t_i32(), {
                                        b.op(SpvBuilder::OpIAdd, b.t_i32(), {oxy, b.op(SpvBuilder::OpIMul, b.t_i32(), {b.op(SpvBuilder::OpIAdd, b.t_i32(), {ir0, dr}), sd})}),
                                        chan_off
                                    });
                                    const auto cv = b.load_ssbo(ssbo_grid, b.t_f64(), idx);
                                    b.store(var_acc, b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.load(b.t_f64(), var_acc), b.op(SpvBuilder::OpFMul, b.t_f64(), {cv, wt})}));
                                });
                        });
                });
            return b.load(b.t_f64(), var_acc);
        };

        b.store(var_wgt, trilinear_eval(ch));
        const auto wgt = b.load(b.t_f64(), var_wgt);
        const auto base_pix = b.op(SpvBuilder::OpIMul, b.t_i32(), {pix, ch});
        b.if_else(b.op(SpvBuilder::OpFOrdGreaterThan, b.t_bool(), {wgt, b.c_f64(1e-12)}), [&] {
            const auto inv_w = b.op(SpvBuilder::OpFDiv, b.t_f64(), {b.c_f64(1.0), wgt});
            b.store(var_c, b.c_i32(0));
            b.for_loop(
                [&] { return b.op(SpvBuilder::OpSLessThan, b.t_bool(), {b.load(b.t_i32(), var_c), ch}); },
                [&] { b.store(var_c, b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.load(b.t_i32(), var_c), b.c_i32(1)})); },
                [&](std::uint32_t, std::uint32_t) {
                    const auto c = b.load(b.t_i32(), var_c);
                    const auto v = b.op(SpvBuilder::OpFMul, b.t_f64(), {trilinear_eval(c), inv_w});
                    emit_store_from_f64(b, ssbo_dst, b.op(SpvBuilder::OpIAdd, b.t_i32(), {base_pix, c}), v, is_f64);
                });
        }, [&] {
            b.store(var_c, b.c_i32(0));
            b.for_loop(
                [&] { return b.op(SpvBuilder::OpSLessThan, b.t_bool(), {b.load(b.t_i32(), var_c), ch}); },
                [&] { b.store(var_c, b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.load(b.t_i32(), var_c), b.c_i32(1)})); },
                [&](std::uint32_t, std::uint32_t) {
                    const auto c = b.load(b.t_i32(), var_c);
                    const auto p = b.op(SpvBuilder::OpIAdd, b.t_i32(), {base_pix, c});
                    emit_store_from_f64(b, ssbo_dst, p, emit_load_as_f64(b, ssbo_src, p, is_f64), is_f64);
                });
        });
    });

    b.ret();
    return b.finish_with_vars(main_fn);
}

// -----------------------------------------------------------------------------
// Vulkan SPIR-V Generators: 3. DIS Optical Flow
// -----------------------------------------------------------------------------
std::vector<std::uint32_t> emit_dis_patch_search_spv() {
    SpvBuilder b;
    const auto main_fn = b.id();
    const auto v_gid = b.make_builtin(28);
    const auto s_img0 = b.make_ssbo(0, b.t_f32(), true, 4);
    const auto s_dx = b.make_ssbo(1, b.t_f32(), true, 4);
    const auto s_dy = b.make_ssbo(2, b.t_f32(), true, 4);
    const auto s_img1 = b.make_ssbo(3, b.t_f32(), true, 4);
    const auto s_iu = b.make_ssbo(4, b.t_f32(), true, 4);
    const auto s_iv = b.make_ssbo(5, b.t_f32(), true, 4);
    const auto s_ys = b.make_ssbo(6, b.t_i32(), true, 4);
    const auto s_xs = b.make_ssbo(7, b.t_i32(), true, 4);
    const auto s_out = b.make_ssbo(8, b.t_f32(), false, 4);
    // PC: { int h, w, ps, ny, nx, iters }
    const auto pc = b.make_pc({
        {b.t_i32(), 0}, {b.t_i32(), 4}, {b.t_i32(), 8}, {b.t_i32(), 12}, {b.t_i32(), 16}, {b.t_i32(), 20}
    });
    b.init_header(64, 1, 1, main_fn, {v_gid}, false);
    b.begin_main(main_fn);

    const auto v_r = b.make_fn_var(b.t_i32());
    const auto v_c = b.make_fn_var(b.t_i32());
    const auto v_it = b.make_fn_var(b.t_i32());
    const auto v_stx = b.make_fn_var(b.t_f32());
    const auto v_sty = b.make_fn_var(b.t_f32());
    const auto v_stxx = b.make_fn_var(b.t_f32());
    const auto v_stxy = b.make_fn_var(b.t_f32());
    const auto v_styy = b.make_fn_var(b.t_f32());
    const auto v_sd = b.make_fn_var(b.t_f32());
    const auto v_sdx = b.make_fn_var(b.t_f32());
    const auto v_sdy = b.make_fn_var(b.t_f32());
    const auto v_sd2 = b.make_fn_var(b.t_f32());
    const auto v_up = b.make_fn_var(b.t_f32());
    const auto v_vp = b.make_fn_var(b.t_f32());
    const auto v_bu = b.make_fn_var(b.t_f32());
    const auto v_bv = b.make_fn_var(b.t_f32());
    const auto v_bssd = b.make_fn_var(b.t_f32());
    const auto v_bsumd = b.make_fn_var(b.t_f32());
    const auto v_have = b.make_fn_var(b.t_i32());

    const auto gid_vec = b.load(b.t_uvec3(), v_gid);
    const auto pid = b.op(SpvBuilder::OpBitcast, b.t_i32(), {b.op(SpvBuilder::OpCompositeExtract, b.t_u32(), {gid_vec, 0})});
    const auto h = b.load_pc(pc, 0, b.t_i32());
    const auto w = b.load_pc(pc, 1, b.t_i32());
    const auto ps = b.load_pc(pc, 2, b.t_i32());
    const auto ny = b.load_pc(pc, 3, b.t_i32());
    const auto nx = b.load_pc(pc, 4, b.t_i32());
    const auto iters = b.load_pc(pc, 5, b.t_i32());

    b.if_then(b.op(SpvBuilder::OpSLessThan, b.t_bool(), {pid, b.op(SpvBuilder::OpIMul, b.t_i32(), {ny, nx})}), [&] {
        const auto py = b.op(SpvBuilder::OpSDiv, b.t_i32(), {pid, nx});
        const auto px = b.op(SpvBuilder::OpSRem, b.t_i32(), {pid, nx});
        const auto y0 = b.load_ssbo(s_ys, b.t_i32(), py);
        const auto x0 = b.load_ssbo(s_xs, b.t_i32(), px);
        const auto inv_n = b.op(SpvBuilder::OpFDiv, b.t_f32(), {b.c_f32(1.0f), b.op(SpvBuilder::OpConvertSToF, b.t_f32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {ps, ps})})});

        b.store(v_stx, b.c_f32(0.0f));
        b.store(v_sty, b.c_f32(0.0f));
        b.store(v_stxx, b.c_f32(0.0f));
        b.store(v_stxy, b.c_f32(0.0f));
        b.store(v_styy, b.c_f32(0.0f));
        b.store(v_r, b.c_i32(0));
        b.for_loop(
            [&] { return b.op(SpvBuilder::OpSLessThan, b.t_bool(), {b.load(b.t_i32(), v_r), ps}); },
            [&] { b.store(v_r, b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.load(b.t_i32(), v_r), b.c_i32(1)})); },
            [&](std::uint32_t, std::uint32_t) {
                const auto row_off = b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {b.op(SpvBuilder::OpIAdd, b.t_i32(), {y0, b.load(b.t_i32(), v_r)}), w}), x0});
                b.store(v_c, b.c_i32(0));
                b.for_loop(
                    [&] { return b.op(SpvBuilder::OpSLessThan, b.t_bool(), {b.load(b.t_i32(), v_c), ps}); },
                    [&] { b.store(v_c, b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.load(b.t_i32(), v_c), b.c_i32(1)})); },
                    [&](std::uint32_t, std::uint32_t) {
                        const auto idx = b.op(SpvBuilder::OpIAdd, b.t_i32(), {row_off, b.load(b.t_i32(), v_c)});
                        const auto tx = b.load_ssbo(s_dx, b.t_f32(), idx);
                        const auto ty = b.load_ssbo(s_dy, b.t_f32(), idx);
                        b.store(v_stx, b.op(SpvBuilder::OpFAdd, b.t_f32(), {b.load(b.t_f32(), v_stx), tx}));
                        b.store(v_sty, b.op(SpvBuilder::OpFAdd, b.t_f32(), {b.load(b.t_f32(), v_sty), ty}));
                        b.store(v_stxx, b.op(SpvBuilder::OpFAdd, b.t_f32(), {b.load(b.t_f32(), v_stxx), b.op(SpvBuilder::OpFMul, b.t_f32(), {tx, tx})}));
                        b.store(v_stxy, b.op(SpvBuilder::OpFAdd, b.t_f32(), {b.load(b.t_f32(), v_stxy), b.op(SpvBuilder::OpFMul, b.t_f32(), {tx, ty})}));
                        b.store(v_styy, b.op(SpvBuilder::OpFAdd, b.t_f32(), {b.load(b.t_f32(), v_styy), b.op(SpvBuilder::OpFMul, b.t_f32(), {ty, ty})}));
                    });
            });

        const auto stx = b.load(b.t_f32(), v_stx);
        const auto sty = b.load(b.t_f32(), v_sty);
        const auto hxx = b.op(SpvBuilder::OpFSub, b.t_f32(), {b.load(b.t_f32(), v_stxx), b.op(SpvBuilder::OpFMul, b.t_f32(), {b.op(SpvBuilder::OpFMul, b.t_f32(), {stx, stx}), inv_n})});
        const auto hxy = b.op(SpvBuilder::OpFSub, b.t_f32(), {b.load(b.t_f32(), v_stxy), b.op(SpvBuilder::OpFMul, b.t_f32(), {b.op(SpvBuilder::OpFMul, b.t_f32(), {stx, sty}), inv_n})});
        const auto hyy = b.op(SpvBuilder::OpFSub, b.t_f32(), {b.load(b.t_f32(), v_styy), b.op(SpvBuilder::OpFMul, b.t_f32(), {b.op(SpvBuilder::OpFMul, b.t_f32(), {sty, sty}), inv_n})});
        const auto hdet = b.op(SpvBuilder::OpFSub, b.t_f32(), {b.op(SpvBuilder::OpFMul, b.t_f32(), {hxx, hyy}), b.op(SpvBuilder::OpFMul, b.t_f32(), {hxy, hxy})});

        const auto cy = b.ext_op(b.t_i32(), SpvBuilder::GLSL_SMin, {b.op(SpvBuilder::OpISub, b.t_i32(), {h, b.c_i32(1)}), b.op(SpvBuilder::OpIAdd, b.t_i32(), {y0, b.op(SpvBuilder::OpSDiv, b.t_i32(), {ps, b.c_i32(2)})})});
        const auto cx = b.ext_op(b.t_i32(), SpvBuilder::GLSL_SMin, {b.op(SpvBuilder::OpISub, b.t_i32(), {w, b.c_i32(1)}), b.op(SpvBuilder::OpIAdd, b.t_i32(), {x0, b.op(SpvBuilder::OpSDiv, b.t_i32(), {ps, b.c_i32(2)})})});
        const auto cidx = b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {cy, w}), cx});
        const auto iu = b.load_ssbo(s_iu, b.t_f32(), cidx);
        const auto iv = b.load_ssbo(s_iv, b.t_f32(), cidx);
        b.store(v_up, iu); b.store(v_vp, iv);
        b.store(v_bu, iu); b.store(v_bv, iv);
        b.store(v_bssd, b.c_f32(1e38f));
        b.store(v_bsumd, b.c_f32(0.0f));
        b.store(v_have, b.c_i32(0));

        const auto eval_patch = [&](std::uint32_t ox, std::uint32_t oy) {
            b.store(v_sd, b.c_f32(0.0f));
            b.store(v_sdx, b.c_f32(0.0f));
            b.store(v_sdy, b.c_f32(0.0f));
            b.store(v_sd2, b.c_f32(0.0f));
            b.store(v_r, b.c_i32(0));
            b.for_loop(
                [&] { return b.op(SpvBuilder::OpSLessThan, b.t_bool(), {b.load(b.t_i32(), v_r), ps}); },
                [&] { b.store(v_r, b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.load(b.t_i32(), v_r), b.c_i32(1)})); },
                [&](std::uint32_t, std::uint32_t) {
                    const auto r = b.load(b.t_i32(), v_r);
                    const auto sy = b.op(SpvBuilder::OpFAdd, b.t_f32(), {oy, b.op(SpvBuilder::OpConvertSToF, b.t_f32(), {r})});
                    const auto row_off = b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {b.op(SpvBuilder::OpIAdd, b.t_i32(), {y0, r}), w}), x0});
                    b.store(v_c, b.c_i32(0));
                    b.for_loop(
                        [&] { return b.op(SpvBuilder::OpSLessThan, b.t_bool(), {b.load(b.t_i32(), v_c), ps}); },
                        [&] { b.store(v_c, b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.load(b.t_i32(), v_c), b.c_i32(1)})); },
                        [&](std::uint32_t, std::uint32_t) {
                            const auto c = b.load(b.t_i32(), v_c);
                            const auto sx = b.op(SpvBuilder::OpFAdd, b.t_f32(), {ox, b.op(SpvBuilder::OpConvertSToF, b.t_f32(), {c})});
                            const auto warped = emit_sample_bilinear_f32_spv(b, s_img1, b.c_i32(0), h, w, sx, sy);
                            const auto idx = b.op(SpvBuilder::OpIAdd, b.t_i32(), {row_off, c});
                            const auto d = b.op(SpvBuilder::OpFSub, b.t_f32(), {warped, b.load_ssbo(s_img0, b.t_f32(), idx)});
                            b.store(v_sd, b.op(SpvBuilder::OpFAdd, b.t_f32(), {b.load(b.t_f32(), v_sd), d}));
                            b.store(v_sdx, b.op(SpvBuilder::OpFAdd, b.t_f32(), {b.load(b.t_f32(), v_sdx), b.op(SpvBuilder::OpFMul, b.t_f32(), {b.load_ssbo(s_dx, b.t_f32(), idx), d})}));
                            b.store(v_sdy, b.op(SpvBuilder::OpFAdd, b.t_f32(), {b.load(b.t_f32(), v_sdy), b.op(SpvBuilder::OpFMul, b.t_f32(), {b.load_ssbo(s_dy, b.t_f32(), idx), d})}));
                            b.store(v_sd2, b.op(SpvBuilder::OpFAdd, b.t_f32(), {b.load(b.t_f32(), v_sd2), b.op(SpvBuilder::OpFMul, b.t_f32(), {d, d})}));
                        });
                });
        };

        const auto thresh = b.op(SpvBuilder::OpFMul, b.t_f32(), {b.c_f32(1e-6f), b.op(SpvBuilder::OpFAdd, b.t_f32(), {b.op(SpvBuilder::OpFAdd, b.t_f32(), {hxx, hyy}), b.c_f32(1.0f)})});
        const auto well = b.op(SpvBuilder::OpLogicalAnd, b.t_bool(), {
            b.op(SpvBuilder::OpFOrdGreaterThan, b.t_bool(), {hdet, thresh}),
            b.op(SpvBuilder::OpSGreaterThan, b.t_bool(), {iters, b.c_i32(0)})
        });
        const auto x0_f = b.op(SpvBuilder::OpConvertSToF, b.t_f32(), {x0});
        const auto y0_f = b.op(SpvBuilder::OpConvertSToF, b.t_f32(), {y0});
        const auto max_drift = b.op(SpvBuilder::OpConvertSToF, b.t_f32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {b.c_i32(2), ps})});

        b.if_else(well, [&] {
            const auto inv_det = b.op(SpvBuilder::OpFDiv, b.t_f32(), {b.c_f32(1.0f), hdet});
            b.store(v_it, b.c_i32(0));
            b.for_loop(
                [&] { return b.op(SpvBuilder::OpSLessThan, b.t_bool(), {b.load(b.t_i32(), v_it), iters}); },
                [&] { b.store(v_it, b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.load(b.t_i32(), v_it), b.c_i32(1)})); },
                [&](std::uint32_t, std::uint32_t l_end) {
                    const auto up = b.load(b.t_f32(), v_up);
                    const auto vp = b.load(b.t_f32(), v_vp);
                    eval_patch(b.op(SpvBuilder::OpFAdd, b.t_f32(), {x0_f, up}), b.op(SpvBuilder::OpFAdd, b.t_f32(), {y0_f, vp}));
                    const auto sd = b.load(b.t_f32(), v_sd);
                    const auto sdx = b.load(b.t_f32(), v_sdx);
                    const auto sdy = b.load(b.t_f32(), v_sdy);
                    const auto sd2 = b.load(b.t_f32(), v_sd2);
                    const auto ssd = b.ext_op(b.t_f32(), SpvBuilder::GLSL_FMax, {b.c_f32(0.0f), b.op(SpvBuilder::OpFSub, b.t_f32(), {sd2, b.op(SpvBuilder::OpFMul, b.t_f32(), {b.op(SpvBuilder::OpFMul, b.t_f32(), {sd, sd}), inv_n})})});
                    const auto better = b.op(SpvBuilder::OpLogicalOr, b.t_bool(), {
                        b.op(SpvBuilder::OpIEqual, b.t_bool(), {b.load(b.t_i32(), v_have), b.c_i32(0)}),
                        b.op(SpvBuilder::OpFOrdLessThan, b.t_bool(), {ssd, b.load(b.t_f32(), v_bssd)})
                    });
                    b.if_then(better, [&] {
                        b.store(v_have, b.c_i32(1));
                        b.store(v_bssd, ssd);
                        b.store(v_bu, up);
                        b.store(v_bv, vp);
                        b.store(v_bsumd, sd);
                    });

                    const auto bx = b.op(SpvBuilder::OpFSub, b.t_f32(), {b.op(SpvBuilder::OpFMul, b.t_f32(), {b.op(SpvBuilder::OpFMul, b.t_f32(), {stx, sd}), inv_n}), sdx});
                    const auto by = b.op(SpvBuilder::OpFSub, b.t_f32(), {b.op(SpvBuilder::OpFMul, b.t_f32(), {b.op(SpvBuilder::OpFMul, b.t_f32(), {sty, sd}), inv_n}), sdy});
                    const auto du = b.op(SpvBuilder::OpFMul, b.t_f32(), {b.op(SpvBuilder::OpFSub, b.t_f32(), {b.op(SpvBuilder::OpFMul, b.t_f32(), {hyy, bx}), b.op(SpvBuilder::OpFMul, b.t_f32(), {hxy, by})}), inv_det});
                    const auto dv = b.op(SpvBuilder::OpFMul, b.t_f32(), {b.op(SpvBuilder::OpFSub, b.t_f32(), {b.op(SpvBuilder::OpFMul, b.t_f32(), {hxx, by}), b.op(SpvBuilder::OpFMul, b.t_f32(), {hxy, bx})}), inv_det});
                    const auto ok_d = b.op(SpvBuilder::OpLogicalAnd, b.t_bool(), {emit_is_finite_f32_spv(b, du), emit_is_finite_f32_spv(b, dv)});
                    b.if_then(b.op(SpvBuilder::OpLogicalNot, b.t_bool(), {ok_d}), [&] {
                        b.branch(l_end);
                    });

                    const auto nup = b.op(SpvBuilder::OpFAdd, b.t_f32(), {up, du});
                    const auto nvp = b.op(SpvBuilder::OpFAdd, b.t_f32(), {vp, dv});
                    b.store(v_up, nup); b.store(v_vp, nvp);
                    const auto dr_u = b.ext_op(b.t_f32(), SpvBuilder::GLSL_FAbs, {b.op(SpvBuilder::OpFSub, b.t_f32(), {nup, iu})});
                    const auto dr_v = b.ext_op(b.t_f32(), SpvBuilder::GLSL_FAbs, {b.op(SpvBuilder::OpFSub, b.t_f32(), {nvp, iv})});
                    const auto out_drift = b.op(SpvBuilder::OpLogicalOr, b.t_bool(), {
                        b.op(SpvBuilder::OpFOrdGreaterThan, b.t_bool(), {dr_u, max_drift}),
                        b.op(SpvBuilder::OpFOrdGreaterThan, b.t_bool(), {dr_v, max_drift})
                    });
                    b.if_then(out_drift, [&] {
                        b.store(v_up, b.load(b.t_f32(), v_bu));
                        b.store(v_vp, b.load(b.t_f32(), v_bv));
                        b.branch(l_end);
                    });

                    const auto step2 = b.op(SpvBuilder::OpFAdd, b.t_f32(), {b.op(SpvBuilder::OpFMul, b.t_f32(), {du, du}), b.op(SpvBuilder::OpFMul, b.t_f32(), {dv, dv})});
                    b.if_then(b.op(SpvBuilder::OpFOrdLessThan, b.t_bool(), {step2, b.c_f32(1e-4f)}), [&] {
                        b.branch(l_end);
                    });
                });

            const auto upf = b.load(b.t_f32(), v_up);
            const auto vpf = b.load(b.t_f32(), v_vp);
            const auto moved = b.op(SpvBuilder::OpLogicalOr, b.t_bool(), {
                b.op(SpvBuilder::OpFOrdNotEqual, b.t_bool(), {upf, b.load(b.t_f32(), v_bu)}),
                b.op(SpvBuilder::OpFOrdNotEqual, b.t_bool(), {vpf, b.load(b.t_f32(), v_bv)})
            });
            b.if_then(moved, [&] {
                eval_patch(b.op(SpvBuilder::OpFAdd, b.t_f32(), {x0_f, upf}), b.op(SpvBuilder::OpFAdd, b.t_f32(), {y0_f, vpf}));
                const auto sd = b.load(b.t_f32(), v_sd);
                const auto sd2 = b.load(b.t_f32(), v_sd2);
                const auto ssd = b.ext_op(b.t_f32(), SpvBuilder::GLSL_FMax, {b.c_f32(0.0f), b.op(SpvBuilder::OpFSub, b.t_f32(), {sd2, b.op(SpvBuilder::OpFMul, b.t_f32(), {b.op(SpvBuilder::OpFMul, b.t_f32(), {sd, sd}), inv_n})})});
                const auto better = b.op(SpvBuilder::OpLogicalOr, b.t_bool(), {
                    b.op(SpvBuilder::OpIEqual, b.t_bool(), {b.load(b.t_i32(), v_have), b.c_i32(0)}),
                    b.op(SpvBuilder::OpFOrdLessThan, b.t_bool(), {ssd, b.load(b.t_f32(), v_bssd)})
                });
                b.if_then(better, [&] {
                    b.store(v_bu, upf);
                    b.store(v_bv, vpf);
                    b.store(v_bsumd, sd);
                });
            });
        }, [&] {
            eval_patch(b.op(SpvBuilder::OpFAdd, b.t_f32(), {x0_f, b.load(b.t_f32(), v_bu)}), b.op(SpvBuilder::OpFAdd, b.t_f32(), {y0_f, b.load(b.t_f32(), v_bv)}));
            b.store(v_bsumd, b.load(b.t_f32(), v_sd));
        });

        const auto o0 = b.op(SpvBuilder::OpIMul, b.t_i32(), {pid, b.c_i32(3)});
        b.store_ssbo(s_out, b.t_f32(), o0, b.load(b.t_f32(), v_bu));
        b.store_ssbo(s_out, b.t_f32(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {o0, b.c_i32(1)}), b.load(b.t_f32(), v_bv));
        b.store_ssbo(s_out, b.t_f32(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {o0, b.c_i32(2)}), b.op(SpvBuilder::OpFMul, b.t_f32(), {b.load(b.t_f32(), v_bsumd), inv_n}));
    });

    b.ret();
    return b.finish_with_vars(main_fn);
}

std::vector<std::uint32_t> emit_dis_aggregate_spv() {
    SpvBuilder b;
    const auto main_fn = b.id();
    const auto v_gid = b.make_builtin(28);
    const auto s_img0 = b.make_ssbo(0, b.t_f32(), true, 4);
    const auto s_img1 = b.make_ssbo(1, b.t_f32(), true, 4);
    const auto s_iu = b.make_ssbo(2, b.t_f32(), true, 4);
    const auto s_iv = b.make_ssbo(3, b.t_f32(), true, 4);
    const auto s_ys = b.make_ssbo(4, b.t_i32(), true, 4);
    const auto s_xs = b.make_ssbo(5, b.t_i32(), true, 4);
    const auto s_pr = b.make_ssbo(6, b.t_f32(), true, 4);
    const auto s_ou = b.make_ssbo(7, b.t_f32(), false, 4);
    const auto s_ov = b.make_ssbo(8, b.t_f32(), false, 4);
    // PC: { int h, w, ps, stride, ny, nx }
    const auto pc = b.make_pc({
        {b.t_i32(), 0}, {b.t_i32(), 4}, {b.t_i32(), 8}, {b.t_i32(), 12}, {b.t_i32(), 16}, {b.t_i32(), 20}
    });
    b.init_header(64, 1, 1, main_fn, {v_gid}, false);
    b.begin_main(main_fn);

    const auto v_py = b.make_fn_var(b.t_i32());
    const auto v_px = b.make_fn_var(b.t_i32());
    const auto v_nu = b.make_fn_var(b.t_f32());
    const auto v_nv = b.make_fn_var(b.t_f32());
    const auto v_den = b.make_fn_var(b.t_f32());

    const auto gid_vec = b.load(b.t_uvec3(), v_gid);
    const auto idx = b.op(SpvBuilder::OpBitcast, b.t_i32(), {b.op(SpvBuilder::OpCompositeExtract, b.t_u32(), {gid_vec, 0})});
    const auto h = b.load_pc(pc, 0, b.t_i32());
    const auto w = b.load_pc(pc, 1, b.t_i32());
    const auto ps = b.load_pc(pc, 2, b.t_i32());
    const auto stride = b.load_pc(pc, 3, b.t_i32());
    const auto ny = b.load_pc(pc, 4, b.t_i32());
    const auto nx = b.load_pc(pc, 5, b.t_i32());

    b.if_then(b.op(SpvBuilder::OpSLessThan, b.t_bool(), {idx, b.op(SpvBuilder::OpIMul, b.t_i32(), {h, w})}), [&] {
        const auto y = b.op(SpvBuilder::OpSDiv, b.t_i32(), {idx, w});
        const auto x = b.op(SpvBuilder::OpSRem, b.t_i32(), {idx, w});
        const auto py_lo = b.ext_op(b.t_i32(), SpvBuilder::GLSL_SMax, {b.c_i32(0), b.op(SpvBuilder::OpSDiv, b.t_i32(), {b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpISub, b.t_i32(), {y, ps}), b.c_i32(1)}), stride})});
        const auto py_hi = b.ext_op(b.t_i32(), SpvBuilder::GLSL_SMin, {b.op(SpvBuilder::OpISub, b.t_i32(), {ny, b.c_i32(1)}), b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpSDiv, b.t_i32(), {y, stride}), b.c_i32(1)})});
        const auto px_lo = b.ext_op(b.t_i32(), SpvBuilder::GLSL_SMax, {b.c_i32(0), b.op(SpvBuilder::OpSDiv, b.t_i32(), {b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpISub, b.t_i32(), {x, ps}), b.c_i32(1)}), stride})});
        const auto px_hi = b.ext_op(b.t_i32(), SpvBuilder::GLSL_SMin, {b.op(SpvBuilder::OpISub, b.t_i32(), {nx, b.c_i32(1)}), b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpSDiv, b.t_i32(), {x, stride}), b.c_i32(1)})});

        const auto i0_v = b.load_ssbo(s_img0, b.t_f32(), idx);
        const auto xf = b.op(SpvBuilder::OpConvertSToF, b.t_f32(), {x});
        const auto yf = b.op(SpvBuilder::OpConvertSToF, b.t_f32(), {y});
        b.store(v_nu, b.c_f32(0.0f));
        b.store(v_nv, b.c_f32(0.0f));
        b.store(v_den, b.c_f32(0.0f));

        b.store(v_py, py_lo);
        b.for_loop(
            [&] { return b.op(SpvBuilder::OpSLessThanEqual, b.t_bool(), {b.load(b.t_i32(), v_py), py_hi}); },
            [&] { b.store(v_py, b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.load(b.t_i32(), v_py), b.c_i32(1)})); },
            [&](std::uint32_t, std::uint32_t) {
                const auto py = b.load(b.t_i32(), v_py);
                const auto y0 = b.load_ssbo(s_ys, b.t_i32(), py);
                const auto ok_y = b.op(SpvBuilder::OpLogicalAnd, b.t_bool(), {
                    b.op(SpvBuilder::OpSGreaterThanEqual, b.t_bool(), {y, y0}),
                    b.op(SpvBuilder::OpSLessThan, b.t_bool(), {y, b.op(SpvBuilder::OpIAdd, b.t_i32(), {y0, ps})})
                });
                b.if_then(ok_y, [&] {
                    b.store(v_px, px_lo);
                    b.for_loop(
                        [&] { return b.op(SpvBuilder::OpSLessThanEqual, b.t_bool(), {b.load(b.t_i32(), v_px), px_hi}); },
                        [&] { b.store(v_px, b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.load(b.t_i32(), v_px), b.c_i32(1)})); },
                        [&](std::uint32_t, std::uint32_t) {
                            const auto px = b.load(b.t_i32(), v_px);
                            const auto x0 = b.load_ssbo(s_xs, b.t_i32(), px);
                            const auto ok_x = b.op(SpvBuilder::OpLogicalAnd, b.t_bool(), {
                                b.op(SpvBuilder::OpSGreaterThanEqual, b.t_bool(), {x, x0}),
                                b.op(SpvBuilder::OpSLessThan, b.t_bool(), {x, b.op(SpvBuilder::OpIAdd, b.t_i32(), {x0, ps})})
                            });
                            b.if_then(ok_x, [&] {
                                const auto pid = b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {py, nx}), px});
                                const auto o = b.op(SpvBuilder::OpIMul, b.t_i32(), {pid, b.c_i32(3)});
                                const auto bu = b.load_ssbo(s_pr, b.t_f32(), o);
                                const auto bv = b.load_ssbo(s_pr, b.t_f32(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {o, b.c_i32(1)}));
                                const auto md = b.load_ssbo(s_pr, b.t_f32(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {o, b.c_i32(2)}));
                                const auto warped = emit_sample_bilinear_f32_spv(b, s_img1, b.c_i32(0), h, w,
                                    b.op(SpvBuilder::OpFAdd, b.t_f32(), {xf, bu}),
                                    b.op(SpvBuilder::OpFAdd, b.t_f32(), {yf, bv}));
                                const auto diff = b.ext_op(b.t_f32(), SpvBuilder::GLSL_FAbs, {b.op(SpvBuilder::OpFSub, b.t_f32(), {b.op(SpvBuilder::OpFSub, b.t_f32(), {warped, i0_v}), md})});
                                const auto wgt = b.op(SpvBuilder::OpFDiv, b.t_f32(), {b.c_f32(1.0f), b.ext_op(b.t_f32(), SpvBuilder::GLSL_FMax, {b.c_f32(1.0f), diff})});
                                b.store(v_nu, b.op(SpvBuilder::OpFAdd, b.t_f32(), {b.load(b.t_f32(), v_nu), b.op(SpvBuilder::OpFMul, b.t_f32(), {wgt, bu})}));
                                b.store(v_nv, b.op(SpvBuilder::OpFAdd, b.t_f32(), {b.load(b.t_f32(), v_nv), b.op(SpvBuilder::OpFMul, b.t_f32(), {wgt, bv})}));
                                b.store(v_den, b.op(SpvBuilder::OpFAdd, b.t_f32(), {b.load(b.t_f32(), v_den), wgt}));
                            });
                        });
                });
            });

        const auto den = b.load(b.t_f32(), v_den);
        b.if_else(b.op(SpvBuilder::OpFOrdGreaterThan, b.t_bool(), {den, b.c_f32(0.0f)}), [&] {
            b.store_ssbo(s_ou, b.t_f32(), idx, b.op(SpvBuilder::OpFDiv, b.t_f32(), {b.load(b.t_f32(), v_nu), den}));
            b.store_ssbo(s_ov, b.t_f32(), idx, b.op(SpvBuilder::OpFDiv, b.t_f32(), {b.load(b.t_f32(), v_nv), den}));
        }, [&] {
            b.store_ssbo(s_ou, b.t_f32(), idx, b.load_ssbo(s_iu, b.t_f32(), idx));
            b.store_ssbo(s_ov, b.t_f32(), idx, b.load_ssbo(s_iv, b.t_f32(), idx));
        });
    });

    b.ret();
    return b.finish_with_vars(main_fn);
}

// -----------------------------------------------------------------------------
// Vulkan SPIR-V Generators: 4. PyrLK Multi-Level Patch Refine
// -----------------------------------------------------------------------------
std::vector<std::uint32_t> emit_pyrlk_refine_spv(bool pts_is_f64, bool has_err) {
    SpvBuilder b;
    const auto main_fn = b.id();
    const auto v_gid = b.make_builtin(28);
    const auto s_pp = b.make_ssbo(0, b.t_f32(), true, 4);
    const auto s_np = b.make_ssbo(1, b.t_f32(), true, 4);
    const auto s_dx = b.make_ssbo(2, b.t_f32(), true, 4);
    const auto s_dy = b.make_ssbo(3, b.t_f32(), true, 4);
    const auto s_meta = b.make_ssbo(4, b.t_i32(), true, 4);
    const auto pts_ty = pts_is_f64 ? b.t_f64() : b.t_f32();
    const auto pts_st = pts_is_f64 ? 8u : 4u;
    const auto s_ppts = b.make_ssbo(5, pts_ty, true, pts_st);
    const auto s_ipts = b.make_ssbo(6, pts_ty, true, pts_st);
    const auto s_opts = b.make_ssbo(7, pts_ty, false, pts_st);
    const auto s_st = b.make_ssbo(8, b.t_u32(), false, 4);
    const auto s_err = b.make_ssbo(9, pts_ty, false, pts_st);
    // PC: { double eps_sq, min_eig; int num_pts, num_levels, win_w, win_h, max_iters, skip_inactive }
    const auto pc = b.make_pc({
        {b.t_f64(), 0}, {b.t_f64(), 8},
        {b.t_i32(), 16}, {b.t_i32(), 20}, {b.t_i32(), 24}, {b.t_i32(), 28},
        {b.t_i32(), 32}, {b.t_i32(), 36}
    });
    b.init_header(64, 1, 1, main_fn, {v_gid}, true);
    b.begin_main(main_fn);

    const auto v_u = b.make_fn_var(b.t_f64());
    const auto v_v = b.make_fn_var(b.t_f64());
    const auto v_ok = b.make_fn_var(b.t_i32());
    const auto v_l1 = b.make_fn_var(b.t_f64());
    const auto v_l = b.make_fn_var(b.t_i32());
    const auto v_k = b.make_fn_var(b.t_i32());
    const auto v_scale = b.make_fn_var(b.t_f64());
    const auto v_r = b.make_fn_var(b.t_i32());
    const auto v_c = b.make_fn_var(b.t_i32());
    const auto v_it = b.make_fn_var(b.t_i32());
    const auto v_gxx = b.make_fn_var(b.t_f64());
    const auto v_gxy = b.make_fn_var(b.t_f64());
    const auto v_gyy = b.make_fn_var(b.t_f64());
    const auto v_bx = b.make_fn_var(b.t_f32());
    const auto v_by = b.make_fn_var(b.t_f32());
    const auto v_suml1 = b.make_fn_var(b.t_f64());

    const auto gid_vec = b.load(b.t_uvec3(), v_gid);
    const auto i = b.op(SpvBuilder::OpBitcast, b.t_i32(), {b.op(SpvBuilder::OpCompositeExtract, b.t_u32(), {gid_vec, 0})});
    const auto eps_sq = b.load_pc(pc, 0, b.t_f64());
    const auto min_eig = b.load_pc(pc, 1, b.t_f64());
    const auto num_pts = b.load_pc(pc, 2, b.t_i32());
    const auto num_lvl = b.load_pc(pc, 3, b.t_i32());
    const auto win_w = b.load_pc(pc, 4, b.t_i32());
    const auto win_h = b.load_pc(pc, 5, b.t_i32());
    const auto max_it = b.load_pc(pc, 6, b.t_i32());
    const auto skip_in = b.load_pc(pc, 7, b.t_i32());

    b.if_then(b.op(SpvBuilder::OpSLessThan, b.t_bool(), {i, num_pts}), [&] {
        const auto active = b.op(SpvBuilder::OpLogicalOr, b.t_bool(), {
            b.op(SpvBuilder::OpIEqual, b.t_bool(), {skip_in, b.c_i32(0)}),
            b.op(SpvBuilder::OpINotEqual, b.t_bool(), {b.load_ssbo(s_st, b.t_u32(), i), b.c_u32(0)})
        });
        b.if_then(active, [&] {
            const auto i2 = b.op(SpvBuilder::OpIMul, b.t_i32(), {i, b.c_i32(2)});
            const auto i2p1 = b.op(SpvBuilder::OpIAdd, b.t_i32(), {i2, b.c_i32(1)});
            const auto px0 = emit_load_as_f64(b, s_ppts, i2, pts_is_f64);
            const auto py0 = emit_load_as_f64(b, s_ppts, i2p1, pts_is_f64);
            const auto ix0 = emit_load_as_f64(b, s_ipts, i2, pts_is_f64);
            const auto iy0 = emit_load_as_f64(b, s_ipts, i2p1, pts_is_f64);
            const auto h0 = b.load_ssbo(s_meta, b.t_i32(), b.c_i32(1));
            const auto w0 = b.load_ssbo(s_meta, b.t_i32(), b.c_i32(2));
            const auto win_area = b.op(SpvBuilder::OpIMul, b.t_i32(), {win_w, win_h});
            const auto half_w = b.op(SpvBuilder::OpFMul, b.t_f64(), {b.c_f64(0.5), b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {b.op(SpvBuilder::OpISub, b.t_i32(), {win_w, b.c_i32(1)})})});
            const auto half_h = b.op(SpvBuilder::OpFMul, b.t_f64(), {b.c_f64(0.5), b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {b.op(SpvBuilder::OpISub, b.t_i32(), {win_h, b.c_i32(1)})})});
            const auto half_wf = b.op(SpvBuilder::OpFConvert, b.t_f32(), {half_w});
            const auto half_hf = b.op(SpvBuilder::OpFConvert, b.t_f32(), {half_h});

            const auto max_w0 = b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {b.op(SpvBuilder::OpISub, b.t_i32(), {w0, b.c_i32(1)})}), half_w});
            const auto max_h0 = b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {b.op(SpvBuilder::OpISub, b.t_i32(), {h0, b.c_i32(1)})}), half_h});
            const auto fin = b.op(SpvBuilder::OpLogicalAnd, b.t_bool(), {
                b.op(SpvBuilder::OpLogicalAnd, b.t_bool(), {emit_is_finite_f64_spv(b, px0), emit_is_finite_f64_spv(b, py0)}),
                b.op(SpvBuilder::OpLogicalAnd, b.t_bool(), {emit_is_finite_f64_spv(b, ix0), emit_is_finite_f64_spv(b, iy0)})
            });
            const auto in_r = b.op(SpvBuilder::OpLogicalAnd, b.t_bool(), {
                b.op(SpvBuilder::OpLogicalAnd, b.t_bool(), {
                    b.op(SpvBuilder::OpFOrdGreaterThanEqual, b.t_bool(), {px0, b.op(SpvBuilder::OpFNegate, b.t_f64(), {half_w})}),
                    b.op(SpvBuilder::OpFOrdLessThanEqual, b.t_bool(), {px0, max_w0})
                }),
                b.op(SpvBuilder::OpLogicalAnd, b.t_bool(), {
                    b.op(SpvBuilder::OpFOrdGreaterThanEqual, b.t_bool(), {py0, b.op(SpvBuilder::OpFNegate, b.t_f64(), {half_h})}),
                    b.op(SpvBuilder::OpFOrdLessThanEqual, b.t_bool(), {py0, max_h0})
                })
            });
            const auto valid0 = b.op(SpvBuilder::OpLogicalAnd, b.t_bool(), {fin, in_r});
            b.if_else(b.op(SpvBuilder::OpLogicalNot, b.t_bool(), {valid0}), [&] {
                b.store_ssbo(s_st, b.t_u32(), i, b.c_u32(0));
                emit_store_from_f64(b, s_opts, i2, px0, pts_is_f64);
                emit_store_from_f64(b, s_opts, i2p1, py0, pts_is_f64);
                if (has_err) emit_store_from_f64(b, s_err, i, b.c_f64(0.0), pts_is_f64);
            }, [&] {
                const auto coarsest = b.op(SpvBuilder::OpISub, b.t_i32(), {num_lvl, b.c_i32(1)});
                b.store(v_scale, b.c_f64(1.0));
                b.store(v_k, b.c_i32(0));
                b.for_loop(
                    [&] { return b.op(SpvBuilder::OpSLessThan, b.t_bool(), {b.load(b.t_i32(), v_k), coarsest}); },
                    [&] { b.store(v_k, b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.load(b.t_i32(), v_k), b.c_i32(1)})); },
                    [&](std::uint32_t, std::uint32_t) {
                        b.store(v_scale, b.op(SpvBuilder::OpFMul, b.t_f64(), {b.load(b.t_f64(), v_scale), b.c_f64(0.5)}));
                    });
                const auto cs = b.load(b.t_f64(), v_scale);
                b.store(v_u, b.op(SpvBuilder::OpFMul, b.t_f64(), {ix0, cs}));
                b.store(v_v, b.op(SpvBuilder::OpFMul, b.t_f64(), {iy0, cs}));
                b.store(v_ok, b.c_i32(1));
                b.store(v_l1, b.c_f64(0.0));
                b.store(v_l, coarsest);

                b.for_loop(
                    [&] { return b.op(SpvBuilder::OpSGreaterThanEqual, b.t_bool(), {b.load(b.t_i32(), v_l), b.c_i32(0)}); },
                    [&] { b.store(v_l, b.op(SpvBuilder::OpISub, b.t_i32(), {b.load(b.t_i32(), v_l), b.c_i32(1)})); },
                    [&](std::uint32_t l_cont, std::uint32_t l_end) {
                        const auto l = b.load(b.t_i32(), v_l);
                        b.if_then(b.op(SpvBuilder::OpSLessThan, b.t_bool(), {l, coarsest}), [&] {
                            b.store(v_u, b.op(SpvBuilder::OpFMul, b.t_f64(), {b.load(b.t_f64(), v_u), b.c_f64(2.0)}));
                            b.store(v_v, b.op(SpvBuilder::OpFMul, b.t_f64(), {b.load(b.t_f64(), v_v), b.c_f64(2.0)}));
                        });
                        const auto m3 = b.op(SpvBuilder::OpIMul, b.t_i32(), {l, b.c_i32(3)});
                        const auto off = b.load_ssbo(s_meta, b.t_i32(), m3);
                        const auto hl = b.load_ssbo(s_meta, b.t_i32(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {m3, b.c_i32(1)}));
                        const auto wl = b.load_ssbo(s_meta, b.t_i32(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {m3, b.c_i32(2)}));

                        b.store(v_scale, b.c_f64(1.0));
                        b.store(v_k, b.c_i32(0));
                        b.for_loop(
                            [&] { return b.op(SpvBuilder::OpSLessThan, b.t_bool(), {b.load(b.t_i32(), v_k), l}); },
                            [&] { b.store(v_k, b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.load(b.t_i32(), v_k), b.c_i32(1)})); },
                            [&](std::uint32_t, std::uint32_t) {
                                b.store(v_scale, b.op(SpvBuilder::OpFMul, b.t_f64(), {b.load(b.t_f64(), v_scale), b.c_f64(0.5)}));
                            });
                        const auto sl = b.load(b.t_f64(), v_scale);
                        const auto u0_f = b.op(SpvBuilder::OpFConvert, b.t_f32(), {b.op(SpvBuilder::OpFMul, b.t_f64(), {px0, sl})});
                        const auto v0_f = b.op(SpvBuilder::OpFConvert, b.t_f32(), {b.op(SpvBuilder::OpFMul, b.t_f64(), {py0, sl})});

                        b.store(v_gxx, b.c_f64(0.0)); b.store(v_gxy, b.c_f64(0.0)); b.store(v_gyy, b.c_f64(0.0));
                        b.store(v_r, b.c_i32(0));
                        b.for_loop(
                            [&] { return b.op(SpvBuilder::OpSLessThan, b.t_bool(), {b.load(b.t_i32(), v_r), win_h}); },
                            [&] { b.store(v_r, b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.load(b.t_i32(), v_r), b.c_i32(1)})); },
                            [&](std::uint32_t, std::uint32_t) {
                                const auto sy = b.op(SpvBuilder::OpFAdd, b.t_f32(), {v0_f, b.op(SpvBuilder::OpFSub, b.t_f32(), {b.op(SpvBuilder::OpConvertSToF, b.t_f32(), {b.load(b.t_i32(), v_r)}), half_hf})});
                                b.store(v_c, b.c_i32(0));
                                b.for_loop(
                                    [&] { return b.op(SpvBuilder::OpSLessThan, b.t_bool(), {b.load(b.t_i32(), v_c), win_w}); },
                                    [&] { b.store(v_c, b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.load(b.t_i32(), v_c), b.c_i32(1)})); },
                                    [&](std::uint32_t, std::uint32_t) {
                                        const auto sx = b.op(SpvBuilder::OpFAdd, b.t_f32(), {u0_f, b.op(SpvBuilder::OpFSub, b.t_f32(), {b.op(SpvBuilder::OpConvertSToF, b.t_f32(), {b.load(b.t_i32(), v_c)}), half_wf})});
                                        const auto tx = b.op(SpvBuilder::OpFConvert, b.t_f64(), {emit_sample_bilinear_f32_spv(b, s_dx, off, hl, wl, sx, sy)});
                                        const auto ty = b.op(SpvBuilder::OpFConvert, b.t_f64(), {emit_sample_bilinear_f32_spv(b, s_dy, off, hl, wl, sx, sy)});
                                        b.store(v_gxx, b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.load(b.t_f64(), v_gxx), b.op(SpvBuilder::OpFMul, b.t_f64(), {tx, tx})}));
                                        b.store(v_gxy, b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.load(b.t_f64(), v_gxy), b.op(SpvBuilder::OpFMul, b.t_f64(), {tx, ty})}));
                                        b.store(v_gyy, b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.load(b.t_f64(), v_gyy), b.op(SpvBuilder::OpFMul, b.t_f64(), {ty, ty})}));
                                    });
                            });

                        const auto gxx = b.load(b.t_f64(), v_gxx);
                        const auto gxy = b.load(b.t_f64(), v_gxy);
                        const auto gyy = b.load(b.t_f64(), v_gyy);
                        const auto tr = b.op(SpvBuilder::OpFAdd, b.t_f64(), {gxx, gyy});
                        const auto df = b.op(SpvBuilder::OpFSub, b.t_f64(), {gxx, gyy});
                        const auto disc = b.ext_op(b.t_f64(), SpvBuilder::GLSL_Sqrt, {
                            b.op(SpvBuilder::OpFAdd, b.t_f64(), {
                                b.op(SpvBuilder::OpFMul, b.t_f64(), {df, df}),
                                b.op(SpvBuilder::OpFMul, b.t_f64(), {b.c_f64(4.0), b.op(SpvBuilder::OpFMul, b.t_f64(), {gxy, gxy})})
                            })
                        });
                        const auto lmin = b.op(SpvBuilder::OpFDiv, b.t_f64(), {
                            b.op(SpvBuilder::OpFMul, b.t_f64(), {b.c_f64(0.5), b.op(SpvBuilder::OpFSub, b.t_f64(), {tr, disc})}),
                            b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {win_area})
                        });
                        const auto det = b.op(SpvBuilder::OpFSub, b.t_f64(), {b.op(SpvBuilder::OpFMul, b.t_f64(), {gxx, gyy}), b.op(SpvBuilder::OpFMul, b.t_f64(), {gxy, gxy})});
                        const auto eig_th = b.op(SpvBuilder::OpSelect, b.t_f64(), {b.op(SpvBuilder::OpIEqual, b.t_bool(), {l, b.c_i32(0)}), min_eig, b.c_f64(1e-10)});
                        const auto bad_eig = b.op(SpvBuilder::OpLogicalOr, b.t_bool(), {
                            b.op(SpvBuilder::OpLogicalNot, b.t_bool(), {emit_is_finite_f64_spv(b, lmin)}),
                            b.op(SpvBuilder::OpLogicalOr, b.t_bool(), {
                                b.op(SpvBuilder::OpFOrdLessThan, b.t_bool(), {lmin, eig_th}),
                                b.op(SpvBuilder::OpFOrdLessThanEqual, b.t_bool(), {det, b.c_f64(1e-20)})
                            })
                        });
                        b.if_then(bad_eig, [&] {
                            b.if_else(b.op(SpvBuilder::OpIEqual, b.t_bool(), {l, b.c_i32(0)}), [&] {
                                b.store(v_ok, b.c_i32(0));
                                b.branch(l_end);
                            }, [&] {
                                b.branch(l_cont);
                            });
                        });

                        const auto inv_det = b.op(SpvBuilder::OpFDiv, b.t_f64(), {b.c_f64(1.0), det});
                        const auto ww_f = b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {win_w});
                        const auto wh_f = b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {win_h});
                        const auto min_x = b.op(SpvBuilder::OpFNegate, b.t_f64(), {ww_f});
                        const auto min_y = b.op(SpvBuilder::OpFNegate, b.t_f64(), {wh_f});
                        const auto max_x = b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {b.op(SpvBuilder::OpISub, b.t_i32(), {wl, b.c_i32(1)})}), ww_f});
                        const auto max_y = b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {b.op(SpvBuilder::OpISub, b.t_i32(), {hl, b.c_i32(1)})}), wh_f});

                        b.store(v_it, b.c_i32(0));
                        b.for_loop(
                            [&] { return b.op(SpvBuilder::OpSLessThan, b.t_bool(), {b.load(b.t_i32(), v_it), max_it}); },
                            [&] { b.store(v_it, b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.load(b.t_i32(), v_it), b.c_i32(1)})); },
                            [&](std::uint32_t, std::uint32_t it_end) {
                                const auto uf = b.op(SpvBuilder::OpFConvert, b.t_f32(), {b.load(b.t_f64(), v_u)});
                                const auto vf = b.op(SpvBuilder::OpFConvert, b.t_f32(), {b.load(b.t_f64(), v_v)});
                                b.store(v_bx, b.c_f32(0.0f)); b.store(v_by, b.c_f32(0.0f));
                                b.store(v_r, b.c_i32(0));
                                b.for_loop(
                                    [&] { return b.op(SpvBuilder::OpSLessThan, b.t_bool(), {b.load(b.t_i32(), v_r), win_h}); },
                                    [&] { b.store(v_r, b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.load(b.t_i32(), v_r), b.c_i32(1)})); },
                                    [&](std::uint32_t, std::uint32_t) {
                                        const auto roff = b.op(SpvBuilder::OpFSub, b.t_f32(), {b.op(SpvBuilder::OpConvertSToF, b.t_f32(), {b.load(b.t_i32(), v_r)}), half_hf});
                                        const auto sy0 = b.op(SpvBuilder::OpFAdd, b.t_f32(), {v0_f, roff});
                                        const auto sy1 = b.op(SpvBuilder::OpFAdd, b.t_f32(), {vf, roff});
                                        b.store(v_c, b.c_i32(0));
                                        b.for_loop(
                                            [&] { return b.op(SpvBuilder::OpSLessThan, b.t_bool(), {b.load(b.t_i32(), v_c), win_w}); },
                                            [&] { b.store(v_c, b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.load(b.t_i32(), v_c), b.c_i32(1)})); },
                                            [&](std::uint32_t, std::uint32_t) {
                                                const auto coff = b.op(SpvBuilder::OpFSub, b.t_f32(), {b.op(SpvBuilder::OpConvertSToF, b.t_f32(), {b.load(b.t_i32(), v_c)}), half_wf});
                                                const auto sx0 = b.op(SpvBuilder::OpFAdd, b.t_f32(), {u0_f, coff});
                                                const auto sx1 = b.op(SpvBuilder::OpFAdd, b.t_f32(), {uf, coff});
                                                const auto tv = emit_sample_bilinear_f32_spv(b, s_pp, off, hl, wl, sx0, sy0);
                                                const auto tx = emit_sample_bilinear_f32_spv(b, s_dx, off, hl, wl, sx0, sy0);
                                                const auto ty = emit_sample_bilinear_f32_spv(b, s_dy, off, hl, wl, sx0, sy0);
                                                const auto wv = emit_sample_bilinear_f32_spv(b, s_np, off, hl, wl, sx1, sy1);
                                                const auto d = b.op(SpvBuilder::OpFSub, b.t_f32(), {tv, wv});
                                                b.store(v_bx, b.op(SpvBuilder::OpFAdd, b.t_f32(), {b.load(b.t_f32(), v_bx), b.op(SpvBuilder::OpFMul, b.t_f32(), {tx, d})}));
                                                b.store(v_by, b.op(SpvBuilder::OpFAdd, b.t_f32(), {b.load(b.t_f32(), v_by), b.op(SpvBuilder::OpFMul, b.t_f32(), {ty, d})}));
                                            });
                                    });
                                const auto bx = b.op(SpvBuilder::OpFConvert, b.t_f64(), {b.load(b.t_f32(), v_bx)});
                                const auto by = b.op(SpvBuilder::OpFConvert, b.t_f64(), {b.load(b.t_f32(), v_by)});
                                const auto du = b.op(SpvBuilder::OpFMul, b.t_f64(), {b.op(SpvBuilder::OpFSub, b.t_f64(), {b.op(SpvBuilder::OpFMul, b.t_f64(), {gyy, bx}), b.op(SpvBuilder::OpFMul, b.t_f64(), {gxy, by})}), inv_det});
                                const auto dv = b.op(SpvBuilder::OpFMul, b.t_f64(), {b.op(SpvBuilder::OpFSub, b.t_f64(), {b.op(SpvBuilder::OpFMul, b.t_f64(), {gxx, by}), b.op(SpvBuilder::OpFMul, b.t_f64(), {gxy, bx})}), inv_det});
                                const auto fin_d = b.op(SpvBuilder::OpLogicalAnd, b.t_bool(), {emit_is_finite_f64_spv(b, du), emit_is_finite_f64_spv(b, dv)});
                                b.if_then(b.op(SpvBuilder::OpLogicalNot, b.t_bool(), {fin_d}), [&] {
                                    b.store(v_ok, b.c_i32(0));
                                    b.branch(it_end);
                                });
                                const auto nu = b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.load(b.t_f64(), v_u), du});
                                const auto nv = b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.load(b.t_f64(), v_v), dv});
                                b.store(v_u, nu); b.store(v_v, nv);
                                const auto oob = b.op(SpvBuilder::OpLogicalOr, b.t_bool(), {
                                    b.op(SpvBuilder::OpLogicalOr, b.t_bool(), {
                                        b.op(SpvBuilder::OpFOrdLessThan, b.t_bool(), {nu, min_x}),
                                        b.op(SpvBuilder::OpFOrdGreaterThan, b.t_bool(), {nu, max_x})
                                    }),
                                    b.op(SpvBuilder::OpLogicalOr, b.t_bool(), {
                                        b.op(SpvBuilder::OpFOrdLessThan, b.t_bool(), {nv, min_y}),
                                        b.op(SpvBuilder::OpFOrdGreaterThan, b.t_bool(), {nv, max_y})
                                    })
                                });
                                b.if_then(oob, [&] {
                                    b.store(v_ok, b.c_i32(0));
                                    b.branch(it_end);
                                });
                                const auto d2 = b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.op(SpvBuilder::OpFMul, b.t_f64(), {du, du}), b.op(SpvBuilder::OpFMul, b.t_f64(), {dv, dv})});
                                b.if_then(b.op(SpvBuilder::OpFOrdLessThan, b.t_bool(), {d2, eps_sq}), [&] {
                                    b.branch(it_end);
                                });
                            });

                        b.if_then(b.op(SpvBuilder::OpIEqual, b.t_bool(), {b.load(b.t_i32(), v_ok), b.c_i32(0)}), [&] {
                            b.branch(l_end);
                        });
                        b.if_then(b.op(SpvBuilder::OpIEqual, b.t_bool(), {l, b.c_i32(0)}), [&] {
                            const auto uf_d = b.load(b.t_f64(), v_u);
                            const auto vf_d = b.load(b.t_f64(), v_v);
                            const auto oob0 = b.op(SpvBuilder::OpLogicalOr, b.t_bool(), {
                                b.op(SpvBuilder::OpLogicalOr, b.t_bool(), {
                                    b.op(SpvBuilder::OpFOrdLessThan, b.t_bool(), {uf_d, b.op(SpvBuilder::OpFNegate, b.t_f64(), {half_w})}),
                                    b.op(SpvBuilder::OpFOrdGreaterThan, b.t_bool(), {uf_d, max_w0})
                                }),
                                b.op(SpvBuilder::OpLogicalOr, b.t_bool(), {
                                    b.op(SpvBuilder::OpFOrdLessThan, b.t_bool(), {vf_d, b.op(SpvBuilder::OpFNegate, b.t_f64(), {half_h})}),
                                    b.op(SpvBuilder::OpFOrdGreaterThan, b.t_bool(), {vf_d, max_h0})
                                })
                            });
                            b.if_then(oob0, [&] {
                                b.store(v_ok, b.c_i32(0));
                                b.branch(l_end);
                            });
                            if (has_err) {
                                const auto uf = b.op(SpvBuilder::OpFConvert, b.t_f32(), {uf_d});
                                const auto vf = b.op(SpvBuilder::OpFConvert, b.t_f32(), {vf_d});
                                b.store(v_suml1, b.c_f64(0.0));
                                b.store(v_r, b.c_i32(0));
                                b.for_loop(
                                    [&] { return b.op(SpvBuilder::OpSLessThan, b.t_bool(), {b.load(b.t_i32(), v_r), win_h}); },
                                    [&] { b.store(v_r, b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.load(b.t_i32(), v_r), b.c_i32(1)})); },
                                    [&](std::uint32_t, std::uint32_t) {
                                        const auto roff = b.op(SpvBuilder::OpFSub, b.t_f32(), {b.op(SpvBuilder::OpConvertSToF, b.t_f32(), {b.load(b.t_i32(), v_r)}), half_hf});
                                        const auto sy0 = b.op(SpvBuilder::OpFAdd, b.t_f32(), {v0_f, roff});
                                        const auto sy1 = b.op(SpvBuilder::OpFAdd, b.t_f32(), {vf, roff});
                                        b.store(v_c, b.c_i32(0));
                                        b.for_loop(
                                            [&] { return b.op(SpvBuilder::OpSLessThan, b.t_bool(), {b.load(b.t_i32(), v_c), win_w}); },
                                            [&] { b.store(v_c, b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.load(b.t_i32(), v_c), b.c_i32(1)})); },
                                            [&](std::uint32_t, std::uint32_t) {
                                                const auto coff = b.op(SpvBuilder::OpFSub, b.t_f32(), {b.op(SpvBuilder::OpConvertSToF, b.t_f32(), {b.load(b.t_i32(), v_c)}), half_wf});
                                                const auto sx0 = b.op(SpvBuilder::OpFAdd, b.t_f32(), {u0_f, coff});
                                                const auto sx1 = b.op(SpvBuilder::OpFAdd, b.t_f32(), {uf, coff});
                                                const auto tv = emit_sample_bilinear_f32_spv(b, s_pp, off, hl, wl, sx0, sy0);
                                                const auto wv = emit_sample_bilinear_f32_spv(b, s_np, off, hl, wl, sx1, sy1);
                                                const auto diff = b.ext_op(b.t_f64(), SpvBuilder::GLSL_FAbs, {b.op(SpvBuilder::OpFConvert, b.t_f64(), {b.op(SpvBuilder::OpFSub, b.t_f32(), {tv, wv})})});
                                                b.store(v_suml1, b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.load(b.t_f64(), v_suml1), diff}));
                                            });
                                    });
                                b.store(v_l1, b.op(SpvBuilder::OpFDiv, b.t_f64(), {b.load(b.t_f64(), v_suml1), b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {win_area})}));
                            }
                        });
                    });

                const auto is_ok = b.op(SpvBuilder::OpINotEqual, b.t_bool(), {b.load(b.t_i32(), v_ok), b.c_i32(0)});
                b.store_ssbo(s_st, b.t_u32(), i, b.op(SpvBuilder::OpSelect, b.t_u32(), {is_ok, b.c_u32(1), b.c_u32(0)}));
                emit_store_from_f64(b, s_opts, i2, b.load(b.t_f64(), v_u), pts_is_f64);
                emit_store_from_f64(b, s_opts, i2p1, b.load(b.t_f64(), v_v), pts_is_f64);
                if (has_err) {
                    const auto ev = b.op(SpvBuilder::OpSelect, b.t_f64(), {is_ok, b.load(b.t_f64(), v_l1), b.c_f64(0.0)});
                    emit_store_from_f64(b, s_err, i, ev, pts_is_f64);
                }
            });
        });
    });

    b.ret();
    return b.finish_with_vars(main_fn);
}

// -----------------------------------------------------------------------------
// Vulkan SPIR-V Generators: 5. TSDF Sparse-Block Projective Integration
// -----------------------------------------------------------------------------
std::vector<std::uint32_t> emit_tsdf_integrate_spv(bool has_rgb) {
    SpvBuilder b;
    const auto main_fn = b.id();
    const auto v_gid = b.make_builtin(28);
    const auto s_pf64 = b.make_ssbo(0, b.t_f64(), true, 8);
    const auto s_coords = b.make_ssbo(1, b.t_i32(), true, 4);
    const auto s_vox = b.make_ssbo(2, b.t_f32(), false, 4);
    const auto s_depth = b.make_ssbo(3, b.t_f64(), true, 8);
    const auto s_rgb = b.make_ssbo(4, b.t_f64(), true, 8);
    // PC: { int num_blocks, bs, width, height }
    const auto pc = b.make_pc({
        {b.t_i32(), 0}, {b.t_i32(), 4}, {b.t_i32(), 8}, {b.t_i32(), 12}
    });
    b.init_header(256, 1, 1, main_fn, {v_gid}, true);
    b.begin_main(main_fn);

    const auto gid_vec = b.load(b.t_uvec3(), v_gid);
    const auto gid = b.op(SpvBuilder::OpBitcast, b.t_i32(), {b.op(SpvBuilder::OpCompositeExtract, b.t_u32(), {gid_vec, 0})});
    const auto n_blk = b.load_pc(pc, 0, b.t_i32());
    const auto bs = b.load_pc(pc, 1, b.t_i32());
    const auto width = b.load_pc(pc, 2, b.t_i32());
    const auto height = b.load_pc(pc, 3, b.t_i32());

    const auto bs2 = b.op(SpvBuilder::OpIMul, b.t_i32(), {bs, bs});
    const auto vpb = b.op(SpvBuilder::OpIMul, b.t_i32(), {bs2, bs});
    const auto total_vox = b.op(SpvBuilder::OpIMul, b.t_i32(), {n_blk, vpb});

    b.if_then(b.op(SpvBuilder::OpSLessThan, b.t_bool(), {gid, total_vox}), [&] {
        const auto bi = b.op(SpvBuilder::OpSDiv, b.t_i32(), {gid, vpb});
        const auto idx = b.op(SpvBuilder::OpSRem, b.t_i32(), {gid, vpb});
        const auto lz = b.op(SpvBuilder::OpSDiv, b.t_i32(), {idx, bs2});
        const auto rem = b.op(SpvBuilder::OpSRem, b.t_i32(), {idx, bs2});
        const auto ly = b.op(SpvBuilder::OpSDiv, b.t_i32(), {rem, bs});
        const auto lx = b.op(SpvBuilder::OpSRem, b.t_i32(), {rem, bs});

        const auto bi3 = b.op(SpvBuilder::OpIMul, b.t_i32(), {bi, b.c_i32(3)});
        const auto vx = b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {b.load_ssbo(s_coords, b.t_i32(), bi3), bs}), lx});
        const auto vy = b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {b.load_ssbo(s_coords, b.t_i32(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {bi3, b.c_i32(1)})), bs}), ly});
        const auto vz = b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {b.load_ssbo(s_coords, b.t_i32(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {bi3, b.c_i32(2)})), bs}), lz});

        auto p64 = [&](int k) { return b.load_ssbo(s_pf64, b.t_f64(), b.c_i32(k)); };
        const auto vs = p64(17);
        const auto wx = b.op(SpvBuilder::OpFMul, b.t_f64(), {b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {vx}), b.c_f64(0.5)}), vs});
        const auto wy = b.op(SpvBuilder::OpFMul, b.t_f64(), {b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {vy}), b.c_f64(0.5)}), vs});
        const auto wz = b.op(SpvBuilder::OpFMul, b.t_f64(), {b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {vz}), b.c_f64(0.5)}), vs});

        auto dot3 = [&](int a, int bv, int c, int t) {
            return b.op(SpvBuilder::OpFAdd, b.t_f64(), {
                b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.op(SpvBuilder::OpFMul, b.t_f64(), {p64(a), wx}), b.op(SpvBuilder::OpFMul, b.t_f64(), {p64(bv), wy})}),
                b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.op(SpvBuilder::OpFMul, b.t_f64(), {p64(c), wz}), p64(t)})
            });
        };
        const auto pz = dot3(6, 7, 8, 11);
        const auto max_zb = p64(22);
        const auto pz_ok = b.op(SpvBuilder::OpLogicalAnd, b.t_bool(), {
            b.op(SpvBuilder::OpFOrdGreaterThan, b.t_bool(), {pz, b.c_f64(0.0)}),
            b.op(SpvBuilder::OpFOrdLessThanEqual, b.t_bool(), {pz, max_zb})
        });
        b.if_then(pz_ok, [&] {
            const auto px = dot3(0, 1, 2, 9);
            const auto py = dot3(3, 4, 5, 10);
            const auto uf = b.op(SpvBuilder::OpFAdd, b.t_f64(), {
                b.op(SpvBuilder::OpFDiv, b.t_f64(), {b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.op(SpvBuilder::OpFMul, b.t_f64(), {p64(12), px}), b.op(SpvBuilder::OpFMul, b.t_f64(), {p64(13), py})}), pz}),
                p64(14)
            });
            const auto vf = b.op(SpvBuilder::OpFAdd, b.t_f64(), {
                b.op(SpvBuilder::OpFDiv, b.t_f64(), {b.op(SpvBuilder::OpFMul, b.t_f64(), {p64(15), py}), pz}),
                p64(16)
            });
            const auto ufp = b.op(SpvBuilder::OpFAdd, b.t_f64(), {uf, b.c_f64(0.5)});
            const auto vfp = b.op(SpvBuilder::OpFAdd, b.t_f64(), {vf, b.c_f64(0.5)});
            const auto w_f = b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {width});
            const auto h_f = b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {height});
            const auto in_img = b.op(SpvBuilder::OpLogicalAnd, b.t_bool(), {
                b.op(SpvBuilder::OpLogicalAnd, b.t_bool(), {
                    b.op(SpvBuilder::OpFOrdGreaterThanEqual, b.t_bool(), {ufp, b.c_f64(0.0)}),
                    b.op(SpvBuilder::OpFOrdLessThan, b.t_bool(), {ufp, w_f})
                }),
                b.op(SpvBuilder::OpLogicalAnd, b.t_bool(), {
                    b.op(SpvBuilder::OpFOrdGreaterThanEqual, b.t_bool(), {vfp, b.c_f64(0.0)}),
                    b.op(SpvBuilder::OpFOrdLessThan, b.t_bool(), {vfp, h_f})
                })
            });
            b.if_then(in_img, [&] {
                const auto u = b.ext_op(b.t_i32(), SpvBuilder::GLSL_SClamp, {
                    b.op(SpvBuilder::OpConvertFToS, b.t_i32(), {ufp}),
                    b.c_i32(0), b.op(SpvBuilder::OpISub, b.t_i32(), {width, b.c_i32(1)})
                });
                const auto v = b.ext_op(b.t_i32(), SpvBuilder::GLSL_SClamp, {
                    b.op(SpvBuilder::OpConvertFToS, b.t_i32(), {vfp}),
                    b.c_i32(0), b.op(SpvBuilder::OpISub, b.t_i32(), {height, b.c_i32(1)})
                });
                const auto pix = b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {v, width}), u});
                const auto z_meas = b.op(SpvBuilder::OpFMul, b.t_f64(), {b.load_ssbo(s_depth, b.t_f64(), pix), p64(20)});
                const auto z_ok = b.op(SpvBuilder::OpLogicalAnd, b.t_bool(), {
                    emit_is_finite_f64_spv(b, z_meas),
                    b.op(SpvBuilder::OpLogicalAnd, b.t_bool(), {
                        b.op(SpvBuilder::OpFOrdGreaterThan, b.t_bool(), {z_meas, b.c_f64(0.0)}),
                        b.op(SpvBuilder::OpFOrdLessThanEqual, b.t_bool(), {z_meas, p64(21)})
                    })
                });
                b.if_then(z_ok, [&] {
                    const auto sdf = b.op(SpvBuilder::OpFSub, b.t_f64(), {z_meas, pz});
                    const auto neg_trunc = b.op(SpvBuilder::OpFNegate, b.t_f64(), {p64(18)});
                    b.if_then(b.op(SpvBuilder::OpFOrdGreaterThanEqual, b.t_bool(), {sdf, neg_trunc}), [&] {
                        const auto ratio = b.ext_op(b.t_f64(), SpvBuilder::GLSL_FMin, {b.c_f64(1.0), b.op(SpvBuilder::OpFMul, b.t_f64(), {sdf, p64(19)})});
                        const auto tsdf_new = b.op(SpvBuilder::OpFConvert, b.t_f32(), {ratio});
                        const auto vbase = b.op(SpvBuilder::OpIMul, b.t_i32(), {gid, b.c_i32(kTsdfVoxelStride)});
                        const auto i_w = b.op(SpvBuilder::OpIAdd, b.t_i32(), {vbase, b.c_i32(1)});
                        const auto w_old = b.load_ssbo(s_vox, b.t_f32(), i_w);
                        const auto w_new = b.op(SpvBuilder::OpFAdd, b.t_f32(), {w_old, b.c_f32(1.0f)});
                        const auto t_old = b.load_ssbo(s_vox, b.t_f32(), vbase);
                        const auto t_upd = b.op(SpvBuilder::OpFDiv, b.t_f32(), {
                            b.op(SpvBuilder::OpFAdd, b.t_f32(), {b.op(SpvBuilder::OpFMul, b.t_f32(), {t_old, w_old}), tsdf_new}),
                            w_new
                        });
                        b.store_ssbo(s_vox, b.t_f32(), vbase, t_upd);
                        if (has_rgb) {
                            const auto p3 = b.op(SpvBuilder::OpIMul, b.t_i32(), {pix, b.c_i32(3)});
                            const auto r_in = b.op(SpvBuilder::OpFConvert, b.t_f32(), {b.load_ssbo(s_rgb, b.t_f64(), p3)});
                            const auto g_in = b.op(SpvBuilder::OpFConvert, b.t_f32(), {b.load_ssbo(s_rgb, b.t_f64(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {p3, b.c_i32(1)}))});
                            const auto b_in = b.op(SpvBuilder::OpFConvert, b.t_f32(), {b.load_ssbo(s_rgb, b.t_f64(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {p3, b.c_i32(2)}))});
                            const auto rgb_ok = b.op(SpvBuilder::OpLogicalAnd, b.t_bool(), {
                                emit_is_finite_f32_spv(b, r_in),
                                b.op(SpvBuilder::OpLogicalAnd, b.t_bool(), {emit_is_finite_f32_spv(b, g_in), emit_is_finite_f32_spv(b, b_in)})
                            });
                            b.if_then(rgb_ok, [&] {
                                const auto i_cw = b.op(SpvBuilder::OpIAdd, b.t_i32(), {vbase, b.c_i32(5)});
                                const auto cw_old = b.load_ssbo(s_vox, b.t_f32(), i_cw);
                                const auto cw_new = b.op(SpvBuilder::OpFAdd, b.t_f32(), {cw_old, b.c_f32(1.0f)});
                                auto upd_c = [&](int off_c, std::uint32_t cin) {
                                    const auto idx_c = b.op(SpvBuilder::OpIAdd, b.t_i32(), {vbase, b.c_i32(off_c)});
                                    const auto cold = b.load_ssbo(s_vox, b.t_f32(), idx_c);
                                    const auto cupd = b.op(SpvBuilder::OpFDiv, b.t_f32(), {
                                        b.op(SpvBuilder::OpFAdd, b.t_f32(), {b.op(SpvBuilder::OpFMul, b.t_f32(), {cold, cw_old}), cin}),
                                        cw_new
                                    });
                                    b.store_ssbo(s_vox, b.t_f32(), idx_c, cupd);
                                };
                                upd_c(2, r_in); upd_c(3, g_in); upd_c(4, b_in);
                                b.store_ssbo(s_vox, b.t_f32(), i_cw, cw_new);
                            });
                        }
                        b.store_ssbo(s_vox, b.t_f32(), i_w, w_new);
                    });
                });
            });
        });
    });

    b.ret();
    return b.finish_with_vars(main_fn);
}

// -----------------------------------------------------------------------------
// Vulkan SPIR-V Generators: 6. PatchMatch MVS Batch Homography ZNCC
// -----------------------------------------------------------------------------
std::vector<std::uint32_t> emit_mvs_eval_spv() {
    SpvBuilder b;
    const auto main_fn = b.id();
    const auto v_gid = b.make_builtin(28);
    const auto s_ref = b.make_ssbo(0, b.t_f64(), true, 8);
    const auto s_kinv = b.make_ssbo(1, b.t_f64(), true, 8);
    const auto s_srcs = b.make_ssbo(2, b.t_f64(), true, 8);
    const auto s_smeta = b.make_ssbo(3, b.t_i32(), true, 4);
    const auto s_smats = b.make_ssbo(4, b.t_f64(), true, 8);
    const auto s_cands = b.make_ssbo(5, b.t_f64(), true, 8);
    const auto s_out = b.make_ssbo(6, b.t_f64(), false, 8);
    // PC: { int ref_h, ref_w, num_src, win_r, top_k, num_cands }
    const auto pc = b.make_pc({
        {b.t_i32(), 0}, {b.t_i32(), 4}, {b.t_i32(), 8}, {b.t_i32(), 12}, {b.t_i32(), 16}, {b.t_i32(), 20}
    });
    b.init_header(64, 1, 1, main_fn, {v_gid}, true);
    b.begin_main(main_fn);

    const auto arr_vc_ty = b.t_array(b.t_f64(), b.c_u32(32));
    const auto v_vc = b.make_fn_var(arr_vc_ty);
    const auto arr_h_ty = b.t_array(b.t_f64(), b.c_u32(9));
    const auto v_M = b.make_fn_var(arr_h_ty);
    const auto v_MK = b.make_fn_var(arr_h_ty);
    const auto v_H = b.make_fn_var(arr_h_ty);

    const auto v_py = b.make_fn_var(b.t_i32());
    const auto v_px = b.make_fn_var(b.t_i32());
    const auto v_si = b.make_fn_var(b.t_i32());
    const auto v_r = b.make_fn_var(b.t_i32());
    const auto v_c = b.make_fn_var(b.t_i32());
    const auto v_j = b.make_fn_var(b.t_i32());
    const auto v_bestj = b.make_fn_var(b.t_i32());

    const auto v_wsum = b.make_fn_var(b.t_f64());
    const auto v_wval = b.make_fn_var(b.t_f64());
    const auto v_sr = b.make_fn_var(b.t_f64());
    const auto v_ss = b.make_fn_var(b.t_f64());
    const auto v_srr = b.make_fn_var(b.t_f64());
    const auto v_sss = b.make_fn_var(b.t_f64());
    const auto v_srs = b.make_fn_var(b.t_f64());
    const auto v_sabs = b.make_fn_var(b.t_f64());
    const auto v_sumk = b.make_fn_var(b.t_f64());

    const auto p_f64_fn = b.t_ptr(SpvBuilder::SC_Function, b.t_f64());
    auto ld_arr = [&](std::uint32_t arr, std::uint32_t idx) {
        const auto p = b.op(SpvBuilder::OpAccessChain, p_f64_fn, {arr, idx});
        return b.load(b.t_f64(), p);
    };
    auto st_arr = [&](std::uint32_t arr, std::uint32_t idx, std::uint32_t val) {
        const auto p = b.op(SpvBuilder::OpAccessChain, p_f64_fn, {arr, idx});
        b.store(p, val);
    };

    const auto gid_vec = b.load(b.t_uvec3(), v_gid);
    const auto cid = b.op(SpvBuilder::OpBitcast, b.t_i32(), {b.op(SpvBuilder::OpCompositeExtract, b.t_u32(), {gid_vec, 0})});
    const auto ref_h = b.load_pc(pc, 0, b.t_i32());
    const auto ref_w = b.load_pc(pc, 1, b.t_i32());
    const auto num_src = b.load_pc(pc, 2, b.t_i32());
    const auto win_r = b.load_pc(pc, 3, b.t_i32());
    const auto top_k = b.load_pc(pc, 4, b.t_i32());
    const auto num_cands = b.load_pc(pc, 5, b.t_i32());

    b.if_then(b.op(SpvBuilder::OpSLessThan, b.t_bool(), {cid, num_cands}), [&] {
        const auto c6 = b.op(SpvBuilder::OpIMul, b.t_i32(), {cid, b.c_i32(6)});
        const auto ud = b.load_ssbo(s_cands, b.t_f64(), c6);
        const auto vd = b.load_ssbo(s_cands, b.t_f64(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {c6, b.c_i32(1)}));
        const auto depth = b.load_ssbo(s_cands, b.t_f64(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {c6, b.c_i32(2)}));
        const auto nx = b.load_ssbo(s_cands, b.t_f64(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {c6, b.c_i32(3)}));
        const auto ny = b.load_ssbo(s_cands, b.t_f64(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {c6, b.c_i32(4)}));
        const auto nz = b.load_ssbo(s_cands, b.t_f64(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {c6, b.c_i32(5)}));

        const auto u = b.op(SpvBuilder::OpConvertFToS, b.t_i32(), {b.op(SpvBuilder::OpFAdd, b.t_f64(), {ud, b.c_f64(0.5)})});
        const auto v = b.op(SpvBuilder::OpConvertFToS, b.t_i32(), {b.op(SpvBuilder::OpFAdd, b.t_f64(), {vd, b.c_f64(0.5)})});
        const auto uf = b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {u});
        const auto vf = b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {v});

        auto kinv = [&](int k) { return b.load_ssbo(s_kinv, b.t_f64(), b.c_i32(k)); };
        const auto rcx = b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.op(SpvBuilder::OpFMul, b.t_f64(), {kinv(0), uf}), b.op(SpvBuilder::OpFMul, b.t_f64(), {kinv(1), vf})}), kinv(2)});
        const auto rcy = b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.op(SpvBuilder::OpFMul, b.t_f64(), {kinv(3), uf}), b.op(SpvBuilder::OpFMul, b.t_f64(), {kinv(4), vf})}), kinv(5)});
        const auto rcz = b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.op(SpvBuilder::OpFMul, b.t_f64(), {kinv(6), uf}), b.op(SpvBuilder::OpFMul, b.t_f64(), {kinv(7), vf})}), kinv(8)});
        const auto c0 = b.op(SpvBuilder::OpFMul, b.t_f64(), {
            b.op(SpvBuilder::OpFAdd, b.t_f64(), {
                b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.op(SpvBuilder::OpFMul, b.t_f64(), {nx, rcx}), b.op(SpvBuilder::OpFMul, b.t_f64(), {ny, rcy})}),
                b.op(SpvBuilder::OpFMul, b.t_f64(), {nz, rcz})
            }),
            depth
        });

        const auto c0_bad = b.op(SpvBuilder::OpLogicalOr, b.t_bool(), {
            b.op(SpvBuilder::OpFOrdGreaterThanEqual, b.t_bool(), {c0, b.c_f64(-1e-9)}),
            b.op(SpvBuilder::OpLogicalNot, b.t_bool(), {emit_is_finite_f64_spv(b, c0)})
        });
        b.if_else(c0_bad, [&] {
            b.store_ssbo(s_out, b.t_f64(), cid, b.c_f64(2.0));
        }, [&] {
            const auto inv_c0 = b.op(SpvBuilder::OpFDiv, b.t_f64(), {b.c_f64(1.0), c0});
            const auto x_lo = b.ext_op(b.t_i32(), SpvBuilder::GLSL_SMax, {b.c_i32(0), b.op(SpvBuilder::OpISub, b.t_i32(), {u, win_r})});
            const auto x_hi = b.ext_op(b.t_i32(), SpvBuilder::GLSL_SMin, {b.op(SpvBuilder::OpISub, b.t_i32(), {ref_w, b.c_i32(1)}), b.op(SpvBuilder::OpIAdd, b.t_i32(), {u, win_r})});
            const auto y_lo = b.ext_op(b.t_i32(), SpvBuilder::GLSL_SMax, {b.c_i32(0), b.op(SpvBuilder::OpISub, b.t_i32(), {v, win_r})});
            const auto y_hi = b.ext_op(b.t_i32(), SpvBuilder::GLSL_SMin, {b.op(SpvBuilder::OpISub, b.t_i32(), {ref_h, b.c_i32(1)}), b.op(SpvBuilder::OpIAdd, b.t_i32(), {v, win_r})});

            const auto sig_s = b.ext_op(b.t_f64(), SpvBuilder::GLSL_FMax, {b.c_f64(1.0), b.op(SpvBuilder::OpFMul, b.t_f64(), {b.c_f64(0.75), b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {win_r})})});
            const auto inv_2s2 = b.op(SpvBuilder::OpFDiv, b.t_f64(), {b.c_f64(0.5), b.op(SpvBuilder::OpFMul, b.t_f64(), {sig_s, sig_s})});
            const auto inv_2c2 = b.c_f64(0.5 / (0.1 * 0.1));
            const auto i_center = b.load_ssbo(s_ref, b.t_f64(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {v, ref_w}), u}));

            auto eval_wt = [&](std::uint32_t px, std::uint32_t py, std::uint32_t ir) {
                const auto dx = b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {b.op(SpvBuilder::OpISub, b.t_i32(), {px, u})});
                const auto dy = b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {b.op(SpvBuilder::OpISub, b.t_i32(), {py, v})});
                const auto dc = b.op(SpvBuilder::OpFSub, b.t_f64(), {ir, i_center});
                const auto arg = b.op(SpvBuilder::OpFSub, b.t_f64(), {
                    b.op(SpvBuilder::OpFNegate, b.t_f64(), {b.op(SpvBuilder::OpFMul, b.t_f64(), {b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.op(SpvBuilder::OpFMul, b.t_f64(), {dx, dx}), b.op(SpvBuilder::OpFMul, b.t_f64(), {dy, dy})}), inv_2s2})}),
                    b.op(SpvBuilder::OpFMul, b.t_f64(), {b.op(SpvBuilder::OpFMul, b.t_f64(), {dc, dc}), inv_2c2})
                });
                // Pure f64 exp(arg) for arg <= 0 (range reduction + degree-13 Taylor + 2^k scaling).
                const auto is_tiny = b.op(SpvBuilder::OpFOrdLessThanEqual, b.t_bool(), {arg, b.c_f64(-43.0)});
                const auto a_lo = b.ext_op(b.t_f64(), SpvBuilder::GLSL_FMax, {arg, b.c_f64(-43.0)});
                const auto a = b.ext_op(b.t_f64(), SpvBuilder::GLSL_FMin, {a_lo, b.c_f64(0.0)});
                const auto x_sub = b.op(SpvBuilder::OpFSub, b.t_f64(), {
                    b.op(SpvBuilder::OpFMul, b.t_f64(), {a, b.c_f64(1.4426950408889634)}),
                    b.c_f64(0.5)
                });
                const auto k_raw = b.op(SpvBuilder::OpConvertFToS, b.t_i32(), {x_sub});
                const auto k_clamped = b.ext_op(b.t_i32(), SpvBuilder::GLSL_SClamp, {k_raw, b.c_i32(-63), b.c_i32(0)});
                const auto k_f = b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {k_clamped});
                const auto ln2_hi = b.c_f64(std::bit_cast<double>(0x3fe62e42fefa3800ull));
                const auto ln2_lo = b.c_f64(5.4979230187083712e-14);
                const auto r0 = b.op(SpvBuilder::OpFSub, b.t_f64(), {a, b.op(SpvBuilder::OpFMul, b.t_f64(), {k_f, ln2_hi})});
                const auto r = b.op(SpvBuilder::OpFSub, b.t_f64(), {r0, b.op(SpvBuilder::OpFMul, b.t_f64(), {k_f, ln2_lo})});
                auto horner = [&](std::uint32_t acc, double c) {
                    return b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.c_f64(c), b.op(SpvBuilder::OpFMul, b.t_f64(), {acc, r})});
                };
                std::uint32_t poly = b.c_f64(1.6059043836821614e-10);
                poly = horner(poly, 2.08767569878681e-09);
                poly = horner(poly, 2.505210838544172e-08);
                poly = horner(poly, 2.755731922398589e-07);
                poly = horner(poly, 2.7557319223985893e-06);
                poly = horner(poly, 2.48015873015873e-05);
                poly = horner(poly, 1.9841269841269841e-04);
                poly = horner(poly, 1.3888888888888889e-03);
                poly = horner(poly, 8.3333333333333332e-03);
                poly = horner(poly, 4.1666666666666664e-02);
                poly = horner(poly, 1.6666666666666666e-01);
                poly = horner(poly, 0.5);
                poly = horner(poly, 1.0);
                poly = horner(poly, 1.0);
                const auto neg_k = b.op(SpvBuilder::OpSNegate, b.t_i32(), {k_clamped});
                std::uint32_t scaled = poly;
                const std::pair<std::int32_t, double> pow2_bits[] = {
                    {1, 0.5}, {2, 0.25}, {4, 0.0625}, {8, 0.00390625},
                    {16, 1.52587890625e-05}, {32, 2.3283064365386963e-10}
                };
                for (auto [mask, mult] : pow2_bits) {
                    const auto bit = b.op(SpvBuilder::OpBitwiseAnd, b.t_i32(), {neg_k, b.c_i32(mask)});
                    const auto has_bit = b.op(SpvBuilder::OpINotEqual, b.t_bool(), {bit, b.c_i32(0)});
                    const auto prod = b.op(SpvBuilder::OpFMul, b.t_f64(), {scaled, b.c_f64(mult)});
                    scaled = b.op(SpvBuilder::OpSelect, b.t_f64(), {has_bit, prod, scaled});
                }
                return b.op(SpvBuilder::OpSelect, b.t_f64(), {is_tiny, b.c_f64(0.0), scaled});
            };

            b.store(v_wsum, b.c_f64(0.0));
            b.store(v_py, y_lo);
            b.for_loop(
                [&] { return b.op(SpvBuilder::OpSLessThanEqual, b.t_bool(), {b.load(b.t_i32(), v_py), y_hi}); },
                [&] { b.store(v_py, b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.load(b.t_i32(), v_py), b.c_i32(1)})); },
                [&](std::uint32_t, std::uint32_t) {
                    const auto py = b.load(b.t_i32(), v_py);
                    b.store(v_px, x_lo);
                    b.for_loop(
                        [&] { return b.op(SpvBuilder::OpSLessThanEqual, b.t_bool(), {b.load(b.t_i32(), v_px), x_hi}); },
                        [&] { b.store(v_px, b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.load(b.t_i32(), v_px), b.c_i32(1)})); },
                        [&](std::uint32_t, std::uint32_t) {
                            const auto px = b.load(b.t_i32(), v_px);
                            const auto ir = b.load_ssbo(s_ref, b.t_f64(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {py, ref_w}), px}));
                            const auto wt = eval_wt(px, py, ir);
                            b.store(v_wsum, b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.load(b.t_f64(), v_wsum), wt}));
                        });
                });
            const auto wsum = b.load(b.t_f64(), v_wsum);
            const auto inv_wn = b.op(SpvBuilder::OpSelect, b.t_f64(), {
                b.op(SpvBuilder::OpFOrdGreaterThan, b.t_bool(), {wsum, b.c_f64(0.0)}),
                b.op(SpvBuilder::OpFDiv, b.t_f64(), {b.c_f64(1.0), wsum}),
                b.c_f64(1.0)
            });

            b.store(v_si, b.c_i32(0));
            b.for_loop(
                [&] { return b.op(SpvBuilder::OpSLessThan, b.t_bool(), {b.load(b.t_i32(), v_si), num_src}); },
                [&] { b.store(v_si, b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.load(b.t_i32(), v_si), b.c_i32(1)})); },
                [&](std::uint32_t, std::uint32_t) {
                    const auto si = b.load(b.t_i32(), v_si);
                    const auto si3 = b.op(SpvBuilder::OpIMul, b.t_i32(), {si, b.c_i32(3)});
                    const auto s_off = b.load_ssbo(s_smeta, b.t_i32(), si3);
                    const auto s_h = b.load_ssbo(s_smeta, b.t_i32(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {si3, b.c_i32(1)}));
                    const auto s_w = b.load_ssbo(s_smeta, b.t_i32(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {si3, b.c_i32(2)}));
                    const auto mbase = b.op(SpvBuilder::OpIMul, b.t_i32(), {si, b.c_i32(21)});
                    const auto tbase = b.op(SpvBuilder::OpIAdd, b.t_i32(), {mbase, b.c_i32(18)});

                    const auto tx = b.load_ssbo(s_smats, b.t_f64(), tbase);
                    const auto ty = b.load_ssbo(s_smats, b.t_f64(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {tbase, b.c_i32(1)}));
                    const auto tz = b.load_ssbo(s_smats, b.t_f64(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {tbase, b.c_i32(2)}));

                    // M[r*3 + c] = Rs[r*3 + c] + t[r] * n[c] * inv_c0
                    b.store(v_r, b.c_i32(0));
                    b.for_loop(
                        [&] { return b.op(SpvBuilder::OpSLessThan, b.t_bool(), {b.load(b.t_i32(), v_r), b.c_i32(3)}); },
                        [&] { b.store(v_r, b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.load(b.t_i32(), v_r), b.c_i32(1)})); },
                        [&](std::uint32_t, std::uint32_t) {
                            const auto r = b.load(b.t_i32(), v_r);
                            const auto tr_v = b.op(SpvBuilder::OpSelect, b.t_f64(), {
                                b.op(SpvBuilder::OpIEqual, b.t_bool(), {r, b.c_i32(0)}), tx,
                                b.op(SpvBuilder::OpSelect, b.t_f64(), {b.op(SpvBuilder::OpIEqual, b.t_bool(), {r, b.c_i32(1)}), ty, tz})
                            });
                            b.store(v_c, b.c_i32(0));
                            b.for_loop(
                                [&] { return b.op(SpvBuilder::OpSLessThan, b.t_bool(), {b.load(b.t_i32(), v_c), b.c_i32(3)}); },
                                [&] { b.store(v_c, b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.load(b.t_i32(), v_c), b.c_i32(1)})); },
                                [&](std::uint32_t, std::uint32_t) {
                                    const auto c = b.load(b.t_i32(), v_c);
                                    const auto nc_v = b.op(SpvBuilder::OpSelect, b.t_f64(), {
                                        b.op(SpvBuilder::OpIEqual, b.t_bool(), {c, b.c_i32(0)}), nx,
                                        b.op(SpvBuilder::OpSelect, b.t_f64(), {b.op(SpvBuilder::OpIEqual, b.t_bool(), {c, b.c_i32(1)}), ny, nz})
                                    });
                                    const auto rc = b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {r, b.c_i32(3)}), c});
                                    const auto rs_v = b.load_ssbo(s_smats, b.t_f64(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIAdd, b.t_i32(), {mbase, b.c_i32(9)}), rc}));
                                    const auto m_v = b.op(SpvBuilder::OpFAdd, b.t_f64(), {rs_v, b.op(SpvBuilder::OpFMul, b.t_f64(), {b.op(SpvBuilder::OpFMul, b.t_f64(), {tr_v, nc_v}), inv_c0})});
                                    st_arr(v_M, rc, m_v);
                                });
                        });

                    // MK = M * ref_K_inv; H = Ks * MK
                    b.store(v_r, b.c_i32(0));
                    b.for_loop(
                        [&] { return b.op(SpvBuilder::OpSLessThan, b.t_bool(), {b.load(b.t_i32(), v_r), b.c_i32(3)}); },
                        [&] { b.store(v_r, b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.load(b.t_i32(), v_r), b.c_i32(1)})); },
                        [&](std::uint32_t, std::uint32_t) {
                            const auto r = b.load(b.t_i32(), v_r);
                            const auto r3 = b.op(SpvBuilder::OpIMul, b.t_i32(), {r, b.c_i32(3)});
                            b.store(v_c, b.c_i32(0));
                            b.for_loop(
                                [&] { return b.op(SpvBuilder::OpSLessThan, b.t_bool(), {b.load(b.t_i32(), v_c), b.c_i32(3)}); },
                                [&] { b.store(v_c, b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.load(b.t_i32(), v_c), b.c_i32(1)})); },
                                [&](std::uint32_t, std::uint32_t) {
                                    const auto c = b.load(b.t_i32(), v_c);
                                    const auto acc = b.op(SpvBuilder::OpFAdd, b.t_f64(), {
                                        b.op(SpvBuilder::OpFAdd, b.t_f64(), {
                                            b.op(SpvBuilder::OpFMul, b.t_f64(), {ld_arr(v_M, r3), b.load_ssbo(s_kinv, b.t_f64(), c)}),
                                            b.op(SpvBuilder::OpFMul, b.t_f64(), {ld_arr(v_M, b.op(SpvBuilder::OpIAdd, b.t_i32(), {r3, b.c_i32(1)})), b.load_ssbo(s_kinv, b.t_f64(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {c, b.c_i32(3)}))})
                                        }),
                                        b.op(SpvBuilder::OpFMul, b.t_f64(), {ld_arr(v_M, b.op(SpvBuilder::OpIAdd, b.t_i32(), {r3, b.c_i32(2)})), b.load_ssbo(s_kinv, b.t_f64(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {c, b.c_i32(6)}))})
                                    });
                                    st_arr(v_MK, b.op(SpvBuilder::OpIAdd, b.t_i32(), {r3, c}), acc);
                                });
                        });

                    b.store(v_r, b.c_i32(0));
                    b.for_loop(
                        [&] { return b.op(SpvBuilder::OpSLessThan, b.t_bool(), {b.load(b.t_i32(), v_r), b.c_i32(3)}); },
                        [&] { b.store(v_r, b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.load(b.t_i32(), v_r), b.c_i32(1)})); },
                        [&](std::uint32_t, std::uint32_t) {
                            const auto r = b.load(b.t_i32(), v_r);
                            const auto r3 = b.op(SpvBuilder::OpIMul, b.t_i32(), {r, b.c_i32(3)});
                            const auto kr = b.op(SpvBuilder::OpIAdd, b.t_i32(), {mbase, r3});
                            b.store(v_c, b.c_i32(0));
                            b.for_loop(
                                [&] { return b.op(SpvBuilder::OpSLessThan, b.t_bool(), {b.load(b.t_i32(), v_c), b.c_i32(3)}); },
                                [&] { b.store(v_c, b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.load(b.t_i32(), v_c), b.c_i32(1)})); },
                                [&](std::uint32_t, std::uint32_t) {
                                    const auto c = b.load(b.t_i32(), v_c);
                                    const auto acc = b.op(SpvBuilder::OpFAdd, b.t_f64(), {
                                        b.op(SpvBuilder::OpFAdd, b.t_f64(), {
                                            b.op(SpvBuilder::OpFMul, b.t_f64(), {b.load_ssbo(s_smats, b.t_f64(), kr), ld_arr(v_MK, c)}),
                                            b.op(SpvBuilder::OpFMul, b.t_f64(), {b.load_ssbo(s_smats, b.t_f64(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {kr, b.c_i32(1)})), ld_arr(v_MK, b.op(SpvBuilder::OpIAdd, b.t_i32(), {c, b.c_i32(3)}))})
                                        }),
                                        b.op(SpvBuilder::OpFMul, b.t_f64(), {b.load_ssbo(s_smats, b.t_f64(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {kr, b.c_i32(2)})), ld_arr(v_MK, b.op(SpvBuilder::OpIAdd, b.t_i32(), {c, b.c_i32(6)}))})
                                    });
                                    st_arr(v_H, b.op(SpvBuilder::OpIAdd, b.t_i32(), {r3, c}), acc);
                                });
                        });

                    const auto h0 = ld_arr(v_H, b.c_i32(0)), h1 = ld_arr(v_H, b.c_i32(1)), h2 = ld_arr(v_H, b.c_i32(2));
                    const auto h3 = ld_arr(v_H, b.c_i32(3)), h4 = ld_arr(v_H, b.c_i32(4)), h5 = ld_arr(v_H, b.c_i32(5));
                    const auto h6 = ld_arr(v_H, b.c_i32(6)), h7 = ld_arr(v_H, b.c_i32(7)), h8 = ld_arr(v_H, b.c_i32(8));
                    const auto max_u = b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {b.op(SpvBuilder::OpISub, b.t_i32(), {s_w, b.c_i32(1)})});
                    const auto max_v = b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {b.op(SpvBuilder::OpISub, b.t_i32(), {s_h, b.c_i32(1)})});

                    b.store(v_wval, b.c_f64(0.0)); b.store(v_sr, b.c_f64(0.0)); b.store(v_ss, b.c_f64(0.0));
                    b.store(v_srr, b.c_f64(0.0)); b.store(v_sss, b.c_f64(0.0)); b.store(v_srs, b.c_f64(0.0)); b.store(v_sabs, b.c_f64(0.0));

                    b.store(v_py, y_lo);
                    b.for_loop(
                        [&] { return b.op(SpvBuilder::OpSLessThanEqual, b.t_bool(), {b.load(b.t_i32(), v_py), y_hi}); },
                        [&] { b.store(v_py, b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.load(b.t_i32(), v_py), b.c_i32(1)})); },
                        [&](std::uint32_t, std::uint32_t) {
                            const auto py = b.load(b.t_i32(), v_py);
                            const auto pyd = b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {py});
                            b.store(v_px, x_lo);
                            b.for_loop(
                                [&] { return b.op(SpvBuilder::OpSLessThanEqual, b.t_bool(), {b.load(b.t_i32(), v_px), x_hi}); },
                                [&] { b.store(v_px, b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.load(b.t_i32(), v_px), b.c_i32(1)})); },
                                [&](std::uint32_t px_cont, std::uint32_t) {
                                    const auto px = b.load(b.t_i32(), v_px);
                                    const auto pxd = b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {px});
                                    const auto pz = b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.op(SpvBuilder::OpFMul, b.t_f64(), {h6, pxd}), b.op(SpvBuilder::OpFMul, b.t_f64(), {h7, pyd})}), h8});
                                    b.if_then(b.op(SpvBuilder::OpFOrdLessThanEqual, b.t_bool(), {pz, b.c_f64(1e-6)}), [&] { b.branch(px_cont); });
                                    const auto ipz = b.op(SpvBuilder::OpFDiv, b.t_f64(), {b.c_f64(1.0), pz});
                                    const auto us = b.op(SpvBuilder::OpFMul, b.t_f64(), {b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.op(SpvBuilder::OpFMul, b.t_f64(), {h0, pxd}), b.op(SpvBuilder::OpFMul, b.t_f64(), {h1, pyd})}), h2}), ipz});
                                    const auto vs = b.op(SpvBuilder::OpFMul, b.t_f64(), {b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.op(SpvBuilder::OpFMul, b.t_f64(), {h3, pxd}), b.op(SpvBuilder::OpFMul, b.t_f64(), {h4, pyd})}), h5}), ipz});
                                    const auto max_u_hi = b.op(SpvBuilder::OpFAdd, b.t_f64(), {max_u, b.c_f64(1e-9)});
                                    const auto max_v_hi = b.op(SpvBuilder::OpFAdd, b.t_f64(), {max_v, b.c_f64(1e-9)});
                                    const auto oob = b.op(SpvBuilder::OpLogicalOr, b.t_bool(), {
                                        b.op(SpvBuilder::OpLogicalOr, b.t_bool(), {b.op(SpvBuilder::OpFOrdLessThan, b.t_bool(), {us, b.c_f64(-1e-9)}), b.op(SpvBuilder::OpFOrdGreaterThan, b.t_bool(), {us, max_u_hi})}),
                                        b.op(SpvBuilder::OpLogicalOr, b.t_bool(), {b.op(SpvBuilder::OpFOrdLessThan, b.t_bool(), {vs, b.c_f64(-1e-9)}), b.op(SpvBuilder::OpFOrdGreaterThan, b.t_bool(), {vs, max_v_hi})})
                                    });
                                    b.if_then(oob, [&] { b.branch(px_cont); });
                                    const auto uc = b.ext_op(b.t_f64(), SpvBuilder::GLSL_FClamp, {us, b.c_f64(0.0), max_u});
                                    const auto vc = b.ext_op(b.t_f64(), SpvBuilder::GLSL_FClamp, {vs, b.c_f64(0.0), max_v});

                                    const auto ir = b.load_ssbo(s_ref, b.t_f64(), b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {py, ref_w}), px}));
                                    const auto wt = b.op(SpvBuilder::OpFMul, b.t_f64(), {eval_wt(px, py, ir), inv_wn});
                                    const auto is_v = emit_sample_bilinear_f64_spv(b, s_srcs, s_off, s_h, s_w, uc, vc);
                                    b.store(v_wval, b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.load(b.t_f64(), v_wval), wt}));
                                    b.store(v_sr, b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.load(b.t_f64(), v_sr), b.op(SpvBuilder::OpFMul, b.t_f64(), {wt, ir})}));
                                    b.store(v_ss, b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.load(b.t_f64(), v_ss), b.op(SpvBuilder::OpFMul, b.t_f64(), {wt, is_v})}));
                                    b.store(v_srr, b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.load(b.t_f64(), v_srr), b.op(SpvBuilder::OpFMul, b.t_f64(), {b.op(SpvBuilder::OpFMul, b.t_f64(), {wt, ir}), ir})}));
                                    b.store(v_sss, b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.load(b.t_f64(), v_sss), b.op(SpvBuilder::OpFMul, b.t_f64(), {b.op(SpvBuilder::OpFMul, b.t_f64(), {wt, is_v}), is_v})}));
                                    b.store(v_srs, b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.load(b.t_f64(), v_srs), b.op(SpvBuilder::OpFMul, b.t_f64(), {b.op(SpvBuilder::OpFMul, b.t_f64(), {wt, ir}), is_v})}));
                                    const auto df_rs = b.ext_op(b.t_f64(), SpvBuilder::GLSL_FAbs, {b.op(SpvBuilder::OpFSub, b.t_f64(), {ir, is_v})});
                                    b.store(v_sabs, b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.load(b.t_f64(), v_sabs), b.op(SpvBuilder::OpFMul, b.t_f64(), {wt, df_rs})}));
                                });
                        });

                    const auto wval = b.load(b.t_f64(), v_wval);
                    b.if_else(b.op(SpvBuilder::OpFOrdLessThan, b.t_bool(), {wval, b.c_f64(0.5)}), [&] {
                        st_arr(v_vc, si, b.c_f64(2.0));
                    }, [&] {
                        const auto inv_wv = b.op(SpvBuilder::OpFDiv, b.t_f64(), {b.c_f64(1.0), wval});
                        const auto mur = b.op(SpvBuilder::OpFMul, b.t_f64(), {b.load(b.t_f64(), v_sr), inv_wv});
                        const auto mus = b.op(SpvBuilder::OpFMul, b.t_f64(), {b.load(b.t_f64(), v_ss), inv_wv});
                        const auto vr = b.ext_op(b.t_f64(), SpvBuilder::GLSL_FMax, {b.c_f64(0.0), b.op(SpvBuilder::OpFSub, b.t_f64(), {b.op(SpvBuilder::OpFMul, b.t_f64(), {b.load(b.t_f64(), v_srr), inv_wv}), b.op(SpvBuilder::OpFMul, b.t_f64(), {mur, mur})})});
                        const auto vs_v = b.ext_op(b.t_f64(), SpvBuilder::GLSL_FMax, {b.c_f64(0.0), b.op(SpvBuilder::OpFSub, b.t_f64(), {b.op(SpvBuilder::OpFMul, b.t_f64(), {b.load(b.t_f64(), v_sss), inv_wv}), b.op(SpvBuilder::OpFMul, b.t_f64(), {mus, mus})})});
                        const auto cov = b.op(SpvBuilder::OpFSub, b.t_f64(), {b.op(SpvBuilder::OpFMul, b.t_f64(), {b.load(b.t_f64(), v_srs), inv_wv}), b.op(SpvBuilder::OpFMul, b.t_f64(), {mur, mus})});
                        const auto ok_v = b.op(SpvBuilder::OpLogicalAnd, b.t_bool(), {
                            b.op(SpvBuilder::OpFOrdGreaterThan, b.t_bool(), {vr, b.c_f64(1e-8)}),
                            b.op(SpvBuilder::OpFOrdGreaterThan, b.t_bool(), {vs_v, b.c_f64(1e-8)})
                        });
                        b.if_else(ok_v, [&] {
                            const auto zncc = b.ext_op(b.t_f64(), SpvBuilder::GLSL_FClamp, {
                                b.op(SpvBuilder::OpFDiv, b.t_f64(), {cov, b.ext_op(b.t_f64(), SpvBuilder::GLSL_Sqrt, {b.op(SpvBuilder::OpFMul, b.t_f64(), {vr, vs_v})})}),
                                b.c_f64(-1.0), b.c_f64(1.0)
                            });
                            st_arr(v_vc, si, b.op(SpvBuilder::OpFSub, b.t_f64(), {b.c_f64(1.0), zncc}));
                        }, [&] {
                            st_arr(v_vc, si, b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.c_f64(1.0), b.op(SpvBuilder::OpFMul, b.t_f64(), {b.c_f64(0.1), b.op(SpvBuilder::OpFMul, b.t_f64(), {b.load(b.t_f64(), v_sabs), inv_wv})})}));
                        });
                    });
                });

            b.store(v_sumk, b.c_f64(0.0));
            b.store(v_si, b.c_i32(0));
            b.for_loop(
                [&] { return b.op(SpvBuilder::OpSLessThan, b.t_bool(), {b.load(b.t_i32(), v_si), top_k}); },
                [&] { b.store(v_si, b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.load(b.t_i32(), v_si), b.c_i32(1)})); },
                [&](std::uint32_t, std::uint32_t) {
                    const auto ii = b.load(b.t_i32(), v_si);
                    b.store(v_bestj, ii);
                    b.store(v_j, b.op(SpvBuilder::OpIAdd, b.t_i32(), {ii, b.c_i32(1)}));
                    b.for_loop(
                        [&] { return b.op(SpvBuilder::OpSLessThan, b.t_bool(), {b.load(b.t_i32(), v_j), num_src}); },
                        [&] { b.store(v_j, b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.load(b.t_i32(), v_j), b.c_i32(1)})); },
                        [&](std::uint32_t, std::uint32_t) {
                            const auto jj = b.load(b.t_i32(), v_j);
                            const auto bj = b.load(b.t_i32(), v_bestj);
                            b.if_then(b.op(SpvBuilder::OpFOrdLessThan, b.t_bool(), {ld_arr(v_vc, jj), ld_arr(v_vc, bj)}), [&] {
                                b.store(v_bestj, jj);
                            });
                        });
                    const auto bj = b.load(b.t_i32(), v_bestj);
                    const auto v_best = ld_arr(v_vc, bj);
                    b.if_then(b.op(SpvBuilder::OpINotEqual, b.t_bool(), {bj, ii}), [&] {
                        const auto tmp = ld_arr(v_vc, ii);
                        st_arr(v_vc, ii, v_best);
                        st_arr(v_vc, bj, tmp);
                    });
                    b.store(v_sumk, b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.load(b.t_f64(), v_sumk), v_best}));
                });
            b.store_ssbo(s_out, b.t_f64(), cid, b.op(SpvBuilder::OpFDiv, b.t_f64(), {b.load(b.t_f64(), v_sumk), b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {top_k})}));
        });
    });

    b.ret();
    return b.finish_with_vars(main_fn);
}

// -----------------------------------------------------------------------------
// Vulkan Dispatch Wrappers
// -----------------------------------------------------------------------------
bool vk_guided_filter_box_ab(
    const void* guide, const void* src, void* dst,
    std::size_t height, std::size_t width,
    std::size_t guide_channels, std::size_t src_channels,
    int radius, double eps, int subsample, bool is_f64) {
    using namespace slimcv::pipeline::backend;
    constexpr std::size_t kIntMax = static_cast<std::size_t>(std::numeric_limits<int>::max());
    if (height > kIntMax || width > kIntMax || guide_channels > 3 || src_channels > kIntMax) return false;

    const std::size_t full_n = height * width;
    const std::size_t sub_h = (subsample > 1)
        ? std::max<std::size_t>(1, (height + static_cast<std::size_t>(subsample) - 1) / static_cast<std::size_t>(subsample))
        : height;
    const std::size_t sub_w = (subsample > 1)
        ? std::max<std::size_t>(1, (width + static_cast<std::size_t>(subsample) - 1) / static_cast<std::size_t>(subsample))
        : width;
    const std::size_t sub_n = sub_h * sub_w;
    const int r_work = (subsample > 1) ? std::max(1, (radius + subsample / 2) / subsample) : radius;

    const std::size_t elem_sz = is_f64 ? sizeof(double) : sizeof(float);
    const std::size_t guide_planes_cnt = guide_channels + (guide_channels == 1 ? 1u : 6u);
    const std::size_t inv_cov_cnt = (guide_channels == 1) ? 1u : 6u;
    const std::size_t src_planes_cnt = 1u + guide_channels;

    const std::size_t guide_bytes = full_n * guide_channels * elem_sz;
    const std::size_t src_bytes = full_n * src_channels * elem_sz;
    const std::size_t dst_bytes = full_n * src_channels * elem_sz;

    static const std::vector<std::uint32_t> spv_prep_g_f32 = emit_gf_prep_guide_spv(false);
    static const std::vector<std::uint32_t> spv_prep_g_f64 = emit_gf_prep_guide_spv(true);
    static const std::vector<std::uint32_t> spv_prep_s_f32 = emit_gf_prep_src_spv(false);
    static const std::vector<std::uint32_t> spv_prep_s_f64 = emit_gf_prep_src_spv(true);
    static const std::vector<std::uint32_t> spv_box_h_px = emit_gf_box_1d_spv(false, false);
    static const std::vector<std::uint32_t> spv_box_h_ln = emit_gf_box_1d_spv(false, true);
    static const std::vector<std::uint32_t> spv_box_v_px = emit_gf_box_1d_spv(true, false);
    static const std::vector<std::uint32_t> spv_box_v_ln = emit_gf_box_1d_spv(true, true);
    static const std::vector<std::uint32_t> spv_inv_cov = emit_gf_solve_inv_cov_spv();
    static const std::vector<std::uint32_t> spv_solve_ab = emit_gf_solve_ab_spv();
    static const std::vector<std::uint32_t> spv_rec_f32 = emit_gf_reconstruct_spv(false);
    static const std::vector<std::uint32_t> spv_rec_f64 = emit_gf_reconstruct_spv(true);

    const std::uint32_t gx_sub = static_cast<std::uint32_t>((sub_n + 255) / 256);
    const std::uint32_t gx_full = static_cast<std::uint32_t>((full_n + 255) / 256);
    if (gx_sub > 65535u || gx_full > 65535u) return false;

    std::vector<double> guide_planes(guide_planes_cnt * sub_n);
    std::vector<double> mean_I(guide_planes_cnt * sub_n);
    std::vector<double> inv_cov(inv_cov_cnt * sub_n);
    std::vector<double> p_planes(src_planes_cnt * sub_n);
    std::vector<double> mean_p(src_planes_cnt * sub_n);
    std::vector<double> tmp(std::max(guide_planes_cnt, src_planes_cnt) * sub_n);

    {
        struct { std::int32_t fh, fw, sh, sw, gch, sub; } pc{
            static_cast<std::int32_t>(height), static_cast<std::int32_t>(width),
            static_cast<std::int32_t>(sub_h), static_cast<std::int32_t>(sub_w),
            static_cast<std::int32_t>(guide_channels), subsample
        };
        const VulkanBufBinding b[] = {
            {guide, nullptr, guide_bytes},
            {nullptr, guide_planes.data(), guide_planes.size() * sizeof(double)},
        };
        if (!vulkan_dispatch_spv(is_f64 ? spv_prep_g_f64 : spv_prep_g_f32, b, &pc, sizeof(pc), gx_sub, 1, 1, true)) {
            return false;
        }
    }

    auto vk_box = [&](const double* in, double* out, std::size_t n_planes) -> bool {
        const std::size_t tot = n_planes * sub_n;
        const std::uint32_t gx = (r_work <= 32)
            ? static_cast<std::uint32_t>((tot + 255) / 256)
            : static_cast<std::uint32_t>((n_planes * sub_h + 255) / 256);
        const std::uint32_t gv = (r_work <= 32)
            ? static_cast<std::uint32_t>((tot + 255) / 256)
            : static_cast<std::uint32_t>((n_planes * sub_w + 255) / 256);
        if (gx > 65535u || gv > 65535u) return false;
        struct { std::int32_t np, h, w, r; } pc{
            static_cast<std::int32_t>(n_planes), static_cast<std::int32_t>(sub_h),
            static_cast<std::int32_t>(sub_w), r_work
        };
        const VulkanBufBinding b1[] = {
            {in, nullptr, tot * sizeof(double)},
            {nullptr, tmp.data(), tot * sizeof(double)},
        };
        if (!vulkan_dispatch_spv(r_work <= 32 ? spv_box_h_px : spv_box_h_ln, b1, &pc, sizeof(pc), gx, 1, 1, true)) {
            return false;
        }
        const VulkanBufBinding b2[] = {
            {tmp.data(), nullptr, tot * sizeof(double)},
            {nullptr, out, tot * sizeof(double)},
        };
        return vulkan_dispatch_spv(r_work <= 32 ? spv_box_v_px : spv_box_v_ln, b2, &pc, sizeof(pc), gv, 1, 1, true);
    };

    if (!vk_box(guide_planes.data(), mean_I.data(), guide_planes_cnt)) return false;
    {
        struct { double eps; std::int32_t n, gch; } pc{
            eps, static_cast<std::int32_t>(sub_n), static_cast<std::int32_t>(guide_channels)
        };
        const VulkanBufBinding b[] = {
            {mean_I.data(), nullptr, mean_I.size() * sizeof(double)},
            {nullptr, inv_cov.data(), inv_cov.size() * sizeof(double)},
        };
        if (!vulkan_dispatch_spv(spv_inv_cov, b, &pc, sizeof(pc), gx_sub, 1, 1, true)) return false;
    }

    // Reconstruct writes individual channels into dst without clobbering sibling channels.
    std::vector<std::byte> dst_stage(dst_bytes);
    if (src_channels > 1) std::memcpy(dst_stage.data(), dst, dst_bytes);

    for (std::size_t sc_idx = 0; sc_idx < src_channels; ++sc_idx) {
        {
            struct { std::int32_t fh, fw, sh, sw, gch, sch, sc_idx, sub; } pc{
                static_cast<std::int32_t>(height), static_cast<std::int32_t>(width),
                static_cast<std::int32_t>(sub_h), static_cast<std::int32_t>(sub_w),
                static_cast<std::int32_t>(guide_channels), static_cast<std::int32_t>(src_channels),
                static_cast<std::int32_t>(sc_idx), subsample
            };
            const VulkanBufBinding b[] = {
                {src, nullptr, src_bytes},
                {guide_planes.data(), nullptr, guide_channels * sub_n * sizeof(double)},
                {nullptr, p_planes.data(), p_planes.size() * sizeof(double)},
            };
            if (!vulkan_dispatch_spv(is_f64 ? spv_prep_s_f64 : spv_prep_s_f32, b, &pc, sizeof(pc), gx_sub, 1, 1, true)) {
                return false;
            }
        }
        if (!vk_box(p_planes.data(), mean_p.data(), src_planes_cnt)) return false;
        {
            struct { std::int32_t n, gch; } pc{
                static_cast<std::int32_t>(sub_n), static_cast<std::int32_t>(guide_channels)
            };
            const VulkanBufBinding b[] = {
                {mean_I.data(), nullptr, guide_channels * sub_n * sizeof(double)},
                {inv_cov.data(), nullptr, inv_cov.size() * sizeof(double)},
                {mean_p.data(), nullptr, mean_p.size() * sizeof(double)},
                {nullptr, p_planes.data(), p_planes.size() * sizeof(double)},
            };
            if (!vulkan_dispatch_spv(spv_solve_ab, b, &pc, sizeof(pc), gx_sub, 1, 1, true)) return false;
        }
        if (!vk_box(p_planes.data(), mean_p.data(), src_planes_cnt)) return false;
        {
            struct { std::int32_t fh, fw, sh, sw, gch, sch, sc_idx, sub; } pc{
                static_cast<std::int32_t>(height), static_cast<std::int32_t>(width),
                static_cast<std::int32_t>(sub_h), static_cast<std::int32_t>(sub_w),
                static_cast<std::int32_t>(guide_channels), static_cast<std::int32_t>(src_channels),
                static_cast<std::int32_t>(sc_idx), subsample
            };
            const VulkanBufBinding b[] = {
                {mean_p.data(), nullptr, mean_p.size() * sizeof(double)},
                {guide, nullptr, guide_bytes},
                {dst_stage.data(), dst_stage.data(), dst_bytes},
            };
            if (!vulkan_dispatch_spv(is_f64 ? spv_rec_f64 : spv_rec_f32, b, &pc, sizeof(pc), gx_full, 1, 1, true)) {
                return false;
            }
        }
    }
    std::memcpy(dst, dst_stage.data(), dst_bytes);
    return true;
}

bool vk_bilateral_grid_slice(
    const double* grid_a, const double* range_val, const void* src, void* dst,
    std::size_t height, std::size_t width, std::size_t channels,
    std::size_t gh, std::size_t gw, std::size_t gr,
    double sigma_spatial, double sigma_range, double i_min, bool is_f64) {
    using namespace slimcv::pipeline::backend;
    constexpr std::size_t kIntMax = static_cast<std::size_t>(std::numeric_limits<int>::max());
    const std::size_t stride_dim = channels + 1;
    std::size_t grid_elems = 0, n_pix = 0;
    if (!slimcv::detail::try_multiply(gh * gw * gr, stride_dim, kIntMax, grid_elems) ||
        !slimcv::detail::try_multiply(height, width, kIntMax, n_pix) ||
        n_pix * channels > kIntMax) {
        return false;
    }

    const std::uint32_t gx_g = static_cast<std::uint32_t>((grid_elems + 255) / 256);
    const std::uint32_t gx_p = static_cast<std::uint32_t>((n_pix + 255) / 256);
    if (gx_g > 65535u || gx_p > 65535u) return false;

    static const std::vector<std::uint32_t> spv_blur = emit_bg_blur_axis_spv();
    static const std::vector<std::uint32_t> spv_slice_f32 = emit_bg_slice_spv(false);
    static const std::vector<std::uint32_t> spv_slice_f64 = emit_bg_slice_spv(true);

    std::vector<double> buf_a(grid_elems), buf_b(grid_elems);
    const std::size_t grid_bytes = grid_elems * sizeof(double);

    for (int axis = 0; axis < 3; ++axis) {
        struct { std::int32_t gh, gw, gr, sd, axis; } pc{
            static_cast<std::int32_t>(gh), static_cast<std::int32_t>(gw),
            static_cast<std::int32_t>(gr), static_cast<std::int32_t>(stride_dim), axis
        };
        const double* in_p = (axis == 0) ? grid_a : ((axis == 1) ? buf_b.data() : buf_a.data());
        double* out_p = (axis == 1) ? buf_a.data() : buf_b.data();
        const VulkanBufBinding b[] = {
            {in_p, nullptr, grid_bytes},
            {nullptr, out_p, grid_bytes},
        };
        if (!vulkan_dispatch_spv(spv_blur, b, &pc, sizeof(pc), gx_g, 1, 1, true)) return false;
    }

    const std::size_t img_bytes = n_pix * channels * (is_f64 ? sizeof(double) : sizeof(float));
    struct { double sig_s, sig_r, i_min; std::int32_t h, w, ch, gw, gr; } pc{
        sigma_spatial, sigma_range, i_min,
        static_cast<std::int32_t>(height), static_cast<std::int32_t>(width),
        static_cast<std::int32_t>(channels), static_cast<std::int32_t>(gw),
        static_cast<std::int32_t>(gr)
    };
    const VulkanBufBinding b[] = {
        {buf_b.data(), nullptr, grid_bytes},
        {range_val, nullptr, n_pix * sizeof(double)},
        {src, nullptr, img_bytes},
        {nullptr, dst, img_bytes},
    };
    return vulkan_dispatch_spv(is_f64 ? spv_slice_f64 : spv_slice_f32, b, &pc, sizeof(pc), gx_p, 1, 1, true);
}

bool vk_optical_flow_dis_search(
    const float* img0, const float* img0_dx, const float* img0_dy, const float* img1,
    std::size_t height, std::size_t width,
    const float* init_u, const float* init_v,
    float* out_u, float* out_v,
    int patch_size, int patch_stride, int grad_descent_iters) {
    using namespace slimcv::pipeline::backend;
    constexpr std::size_t kIntMax = static_cast<std::size_t>(std::numeric_limits<int>::max());
    std::size_t ns = 0;
    if (!slimcv::detail::try_multiply(height, width, kIntMax, ns)) return false;

    const auto y_starts = make_dis_patch_starts(height, patch_size, patch_stride);
    const auto x_starts = make_dis_patch_starts(width, patch_size, patch_stride);
    const std::size_t npatches = y_starts.size() * x_starts.size();
    const std::uint32_t gx_p = static_cast<std::uint32_t>((npatches + 63) / 64);
    const std::uint32_t gx_px = static_cast<std::uint32_t>((ns + 63) / 64);
    if (gx_p > 65535u || gx_px > 65535u) return false;

    static const std::vector<std::uint32_t> spv_search = emit_dis_patch_search_spv();
    static const std::vector<std::uint32_t> spv_agg = emit_dis_aggregate_spv();

    std::vector<float> patch_results(npatches * 3);
    const std::size_t img_bytes = ns * sizeof(float);

    {
        struct { std::int32_t h, w, ps, ny, nx, iters; } pc{
            static_cast<std::int32_t>(height), static_cast<std::int32_t>(width),
            patch_size, static_cast<std::int32_t>(y_starts.size()),
            static_cast<std::int32_t>(x_starts.size()), grad_descent_iters
        };
        const VulkanBufBinding b[] = {
            {img0, nullptr, img_bytes},
            {img0_dx, nullptr, img_bytes},
            {img0_dy, nullptr, img_bytes},
            {img1, nullptr, img_bytes},
            {init_u, nullptr, img_bytes},
            {init_v, nullptr, img_bytes},
            {y_starts.data(), nullptr, y_starts.size() * sizeof(std::int32_t)},
            {x_starts.data(), nullptr, x_starts.size() * sizeof(std::int32_t)},
            {nullptr, patch_results.data(), patch_results.size() * sizeof(float)},
        };
        if (!vulkan_dispatch_spv(spv_search, b, &pc, sizeof(pc), gx_p, 1, 1, false)) return false;
    }
    {
        struct { std::int32_t h, w, ps, stride, ny, nx; } pc{
            static_cast<std::int32_t>(height), static_cast<std::int32_t>(width),
            patch_size, patch_stride, static_cast<std::int32_t>(y_starts.size()),
            static_cast<std::int32_t>(x_starts.size())
        };
        const VulkanBufBinding b[] = {
            {img0, nullptr, img_bytes},
            {img1, nullptr, img_bytes},
            {init_u, nullptr, img_bytes},
            {init_v, nullptr, img_bytes},
            {y_starts.data(), nullptr, y_starts.size() * sizeof(std::int32_t)},
            {x_starts.data(), nullptr, x_starts.size() * sizeof(std::int32_t)},
            {patch_results.data(), nullptr, patch_results.size() * sizeof(float)},
            {nullptr, out_u, img_bytes},
            {nullptr, out_v, img_bytes},
        };
        return vulkan_dispatch_spv(spv_agg, b, &pc, sizeof(pc), gx_px, 1, 1, false);
    }
}

bool vk_pyrlk_patch_refine(
    const float* prev_pyr, const float* next_pyr,
    const float* prev_dx_pyr, const float* prev_dy_pyr,
    const PyrLkLevelDesc* levels, std::size_t num_levels,
    const void* prev_pts, const void* init_pts, void* out_pts,
    std::uint8_t* status, void* err,
    std::size_t num_pts, int win_w, int win_h, int max_iters,
    double eps, double min_eig_threshold,
    bool skip_inactive, bool pts_is_f64) {
    using namespace slimcv::pipeline::backend;
    constexpr std::size_t kIntMax = static_cast<std::size_t>(std::numeric_limits<int>::max());
    if (num_pts > kIntMax || num_levels > kIntMax) return false;
    const std::uint32_t gx = static_cast<std::uint32_t>((num_pts + 63) / 64);
    if (gx > 65535u) return false;

    std::size_t total_pyr_elems = 0;
    std::vector<std::int32_t> meta(num_levels * 3);
    for (std::size_t l = 0; l < num_levels; ++l) {
        if (levels[l].offset > kIntMax || levels[l].height > kIntMax || levels[l].width > kIntMax) return false;
        meta[l * 3 + 0] = static_cast<std::int32_t>(levels[l].offset);
        meta[l * 3 + 1] = static_cast<std::int32_t>(levels[l].height);
        meta[l * 3 + 2] = static_cast<std::int32_t>(levels[l].width);
        total_pyr_elems = std::max(total_pyr_elems, levels[l].offset + levels[l].height * levels[l].width);
    }

    static const std::vector<std::uint32_t> spv_f32_noerr = emit_pyrlk_refine_spv(false, false);
    static const std::vector<std::uint32_t> spv_f32_err = emit_pyrlk_refine_spv(false, true);
    static const std::vector<std::uint32_t> spv_f64_noerr = emit_pyrlk_refine_spv(true, false);
    static const std::vector<std::uint32_t> spv_f64_err = emit_pyrlk_refine_spv(true, true);
    const auto& spv = pts_is_f64 ? (err ? spv_f64_err : spv_f64_noerr)
                                 : (err ? spv_f32_err : spv_f32_noerr);

    const std::size_t pyr_bytes = total_pyr_elems * sizeof(float);
    const std::size_t pt_sz = pts_is_f64 ? sizeof(double) : sizeof(float);
    const std::size_t pts_bytes = num_pts * 2 * pt_sz;

    std::vector<std::uint32_t> st_u32(num_pts, 1u);
    if (skip_inactive) {
        for (std::size_t i = 0; i < num_pts; ++i) st_u32[i] = status[i] ? 1u : 0u;
    }
    std::uint64_t dummy_err = 0;
    const std::size_t err_bytes = err ? (num_pts * pt_sz) : 8;

    struct {
        double eps_sq, min_eig;
        std::int32_t num_pts, num_levels, win_w, win_h, max_iters, skip_inactive;
    } pc{
        eps * eps, min_eig_threshold,
        static_cast<std::int32_t>(num_pts), static_cast<std::int32_t>(num_levels),
        win_w, win_h, max_iters, skip_inactive ? 1 : 0
    };

    const VulkanBufBinding b[] = {
        {prev_pyr, nullptr, pyr_bytes},
        {next_pyr, nullptr, pyr_bytes},
        {prev_dx_pyr, nullptr, pyr_bytes},
        {prev_dy_pyr, nullptr, pyr_bytes},
        {meta.data(), nullptr, meta.size() * sizeof(std::int32_t)},
        {prev_pts, nullptr, pts_bytes},
        {init_pts, nullptr, pts_bytes},
        {skip_inactive ? out_pts : nullptr, out_pts, pts_bytes},
        {skip_inactive ? st_u32.data() : nullptr, st_u32.data(), st_u32.size() * sizeof(std::uint32_t)},
        {skip_inactive ? (err ? err : &dummy_err) : nullptr, err ? err : nullptr, err_bytes},
    };
    if (!vulkan_dispatch_spv(spv, b, &pc, sizeof(pc), gx, 1, 1, true)) return false;
    for (std::size_t i = 0; i < num_pts; ++i) {
        status[i] = st_u32[i] ? 1 : 0;
    }
    return true;
}

bool vk_tsdf_integrate_blocks(
    const std::int32_t* block_coords, std::span<TsdfVoxel> block_voxels,
    std::size_t num_blocks, int block_size, double voxel_size, double sdf_trunc,
    const double* depth, const double* rgb,
    std::size_t height, std::size_t width,
    const double K[9], const double inv_pose[16],
    double depth_scale, double depth_trunc) {
    using namespace slimcv::pipeline::backend;
    constexpr std::size_t kIntMax = static_cast<std::size_t>(std::numeric_limits<int>::max());
    std::size_t npix = 0;
    if (!slimcv::detail::try_multiply(height, width, rgb ? kIntMax / 3 : kIntMax, npix)) {
        return false;
    }
    const std::uint32_t gx = static_cast<std::uint32_t>((block_voxels.size() + 255) / 256);
    if (gx > 65535u) return false;

    static const std::vector<std::uint32_t> spv_no_rgb = emit_tsdf_integrate_spv(false);
    static const std::vector<std::uint32_t> spv_rgb = emit_tsdf_integrate_spv(true);

    const double params_f64[23] = {
        inv_pose[0], inv_pose[1], inv_pose[2],
        inv_pose[4], inv_pose[5], inv_pose[6],
        inv_pose[8], inv_pose[9], inv_pose[10],
        inv_pose[3], inv_pose[7], inv_pose[11],
        K[0], K[1], K[2], K[4], K[5],
        voxel_size, sdf_trunc, 1.0 / sdf_trunc,
        1.0 / depth_scale, depth_trunc, depth_trunc + sdf_trunc
    };
    double dummy_rgb = 0.0;
    struct { std::int32_t nb, bs, w, h; } pc{
        static_cast<std::int32_t>(num_blocks), block_size,
        static_cast<std::int32_t>(width), static_cast<std::int32_t>(height)
    };
    const VulkanBufBinding b[] = {
        {params_f64, nullptr, sizeof(params_f64)},
        {block_coords, nullptr, num_blocks * 3 * sizeof(std::int32_t)},
        {block_voxels.data(), block_voxels.data(), block_voxels.size_bytes()},
        {depth, nullptr, npix * sizeof(double)},
        {rgb ? rgb : &dummy_rgb, nullptr, rgb ? (npix * 3 * sizeof(double)) : sizeof(double)},
    };
    return vulkan_dispatch_spv(rgb ? spv_rgb : spv_no_rgb, b, &pc, sizeof(pc), gx, 1, 1, true);
}

bool vk_patchmatch_mvs_eval(
    const double* ref_img, std::size_t ref_h, std::size_t ref_w, const double ref_K_inv[9],
    const double* src_imgs_flat, std::size_t src_imgs_total_elems,
    const MvsSrcViewDesc* src_views, std::size_t num_src_views,
    int window_radius, std::size_t top_k,
    const MvsCandInput* cands, double* out_costs, std::size_t num_cands) {
    using namespace slimcv::pipeline::backend;
    if (num_src_views > 32) return false;
    constexpr std::size_t kIntMax = static_cast<std::size_t>(std::numeric_limits<int>::max());
    if (ref_h > kIntMax || ref_w > kIntMax || num_cands > kIntMax || src_imgs_total_elems > kIntMax) {
        return false;
    }
    const std::uint32_t gx = static_cast<std::uint32_t>((num_cands + 63) / 64);
    if (gx > 65535u) return false;

    std::vector<std::int32_t> src_meta(num_src_views * 3);
    std::vector<double> src_mats(num_src_views * 21);
    for (std::size_t i = 0; i < num_src_views; ++i) {
        if (src_views[i].img_offset > kIntMax || src_views[i].height > kIntMax || src_views[i].width > kIntMax) {
            return false;
        }
        src_meta[i * 3 + 0] = static_cast<std::int32_t>(src_views[i].img_offset);
        src_meta[i * 3 + 1] = static_cast<std::int32_t>(src_views[i].height);
        src_meta[i * 3 + 2] = static_cast<std::int32_t>(src_views[i].width);
        std::memcpy(src_mats.data() + i * 21, src_views[i].K, 9 * sizeof(double));
        std::memcpy(src_mats.data() + i * 21 + 9, src_views[i].R_sr, 9 * sizeof(double));
        std::memcpy(src_mats.data() + i * 21 + 18, src_views[i].t_sr, 3 * sizeof(double));
    }
    std::vector<double> cands_packed(num_cands * 6);
    for (std::size_t i = 0; i < num_cands; ++i) {
        cands_packed[i * 6 + 0] = static_cast<double>(cands[i].u);
        cands_packed[i * 6 + 1] = static_cast<double>(cands[i].v);
        cands_packed[i * 6 + 2] = cands[i].depth;
        cands_packed[i * 6 + 3] = cands[i].nx;
        cands_packed[i * 6 + 4] = cands[i].ny;
        cands_packed[i * 6 + 5] = cands[i].nz;
    }

    static const std::vector<std::uint32_t> spv_mvs = emit_mvs_eval_spv();
    struct { std::int32_t rh, rw, num_src, win_r, top_k, num_cands; } pc{
        static_cast<std::int32_t>(ref_h), static_cast<std::int32_t>(ref_w),
        static_cast<std::int32_t>(num_src_views), window_radius,
        static_cast<std::int32_t>(std::min(top_k, num_src_views)),
        static_cast<std::int32_t>(num_cands)
    };
    const VulkanBufBinding b[] = {
        {ref_img, nullptr, ref_h * ref_w * sizeof(double)},
        {ref_K_inv, nullptr, 9 * sizeof(double)},
        {src_imgs_flat, nullptr, src_imgs_total_elems * sizeof(double)},
        {src_meta.data(), nullptr, src_meta.size() * sizeof(std::int32_t)},
        {src_mats.data(), nullptr, src_mats.size() * sizeof(double)},
        {cands_packed.data(), nullptr, cands_packed.size() * sizeof(double)},
        {nullptr, out_costs, num_cands * sizeof(double)},
    };
    return vulkan_dispatch_spv(spv_mvs, b, &pc, sizeof(pc), gx, 1, 1, true);
}

#endif // !defined(SLIMCV_PIPELINE_VULKAN) || SLIMCV_PIPELINE_VULKAN

#endif // Native CUDA or Vulkan backend

} // namespace

// =============================================================================
// Public API Entrypoints
// =============================================================================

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
    slimcv::gpu::GpuBackend backend) {
#if defined(__EMSCRIPTEN__)
    (void)guide; (void)src; (void)dst; (void)height; (void)width;
    (void)guide_channels; (void)src_channels; (void)radius; (void)eps;
    (void)subsample; (void)is_f64; (void)backend;
    return false;
#else
    if (!guide || !src || !dst || height == 0 || width == 0) return false;
    if (guide_channels != 1 && guide_channels != 3) return false;
    if (src_channels == 0 || radius <= 0 || !std::isfinite(eps) || eps < 0.0 || subsample < 1) {
        return false;
    }
    if (backend == slimcv::gpu::GpuBackend::cpu) return false;
    (void)is_f64;

    if (backend == slimcv::gpu::GpuBackend::cuda) {
#if defined(SLIMCV_PIPELINE_CUDA) && SLIMCV_PIPELINE_CUDA
        return cuda_guided_filter_box_ab(
            guide, src, dst, height, width, guide_channels, src_channels,
            radius, eps, subsample, is_f64);
#else
        return false;
#endif
    }
    if (backend == slimcv::gpu::GpuBackend::vulkan) {
#if !defined(SLIMCV_PIPELINE_VULKAN) || SLIMCV_PIPELINE_VULKAN
        return vk_guided_filter_box_ab(
            guide, src, dst, height, width, guide_channels, src_channels,
            radius, eps, subsample, is_f64);
#else
        return false;
#endif
    }
    return false;
#endif
}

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
    slimcv::gpu::GpuBackend backend) {
#if defined(__EMSCRIPTEN__)
    (void)grid_a; (void)range_val; (void)src; (void)dst;
    (void)height; (void)width; (void)channels; (void)gh; (void)gw; (void)gr;
    (void)sigma_spatial; (void)sigma_range; (void)i_min; (void)is_f64; (void)backend;
    return false;
#else
    if (!grid_a || !range_val || !src || !dst || height == 0 || width == 0 || channels == 0) {
        return false;
    }
    if (gh == 0 || gw == 0 || gr == 0 || !std::isfinite(sigma_spatial) || sigma_spatial <= 0.0 ||
        !std::isfinite(sigma_range) || sigma_range <= 0.0 || !std::isfinite(i_min)) {
        return false;
    }
    if (backend == slimcv::gpu::GpuBackend::cpu) return false;
    (void)is_f64;

    if (backend == slimcv::gpu::GpuBackend::cuda) {
#if defined(SLIMCV_PIPELINE_CUDA) && SLIMCV_PIPELINE_CUDA
        return cuda_bilateral_grid_slice(
            grid_a, range_val, src, dst, height, width, channels,
            gh, gw, gr, sigma_spatial, sigma_range, i_min, is_f64);
#else
        return false;
#endif
    }
    if (backend == slimcv::gpu::GpuBackend::vulkan) {
#if !defined(SLIMCV_PIPELINE_VULKAN) || SLIMCV_PIPELINE_VULKAN
        return vk_bilateral_grid_slice(
            grid_a, range_val, src, dst, height, width, channels,
            gh, gw, gr, sigma_spatial, sigma_range, i_min, is_f64);
#else
        return false;
#endif
    }
    return false;
#endif
}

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
    slimcv::gpu::GpuBackend backend) {
#if defined(__EMSCRIPTEN__)
    (void)img0; (void)img0_dx; (void)img0_dy; (void)img1;
    (void)height; (void)width; (void)init_u; (void)init_v;
    (void)out_u; (void)out_v; (void)patch_size; (void)patch_stride;
    (void)grad_descent_iters; (void)backend;
    return false;
#else
    if (!img0 || !img0_dx || !img0_dy || !img1 || !init_u || !init_v || !out_u || !out_v) {
        return false;
    }
    if (height < 2 || width < 2 || patch_size < 2 || patch_stride < 1 || grad_descent_iters < 0) {
        return false;
    }
    if (backend == slimcv::gpu::GpuBackend::cpu) return false;

    if (backend == slimcv::gpu::GpuBackend::cuda) {
#if defined(SLIMCV_PIPELINE_CUDA) && SLIMCV_PIPELINE_CUDA
        return cuda_optical_flow_dis_search(
            img0, img0_dx, img0_dy, img1, height, width,
            init_u, init_v, out_u, out_v, patch_size, patch_stride, grad_descent_iters);
#else
        return false;
#endif
    }
    if (backend == slimcv::gpu::GpuBackend::vulkan) {
#if !defined(SLIMCV_PIPELINE_VULKAN) || SLIMCV_PIPELINE_VULKAN
        return vk_optical_flow_dis_search(
            img0, img0_dx, img0_dy, img1, height, width,
            init_u, init_v, out_u, out_v, patch_size, patch_stride, grad_descent_iters);
#else
        return false;
#endif
    }
    return false;
#endif
}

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
    slimcv::gpu::GpuBackend backend) {
#if defined(__EMSCRIPTEN__)
    (void)prev_pyr; (void)next_pyr; (void)prev_dx_pyr; (void)prev_dy_pyr;
    (void)levels; (void)num_levels; (void)prev_pts; (void)init_pts;
    (void)out_pts; (void)status; (void)err; (void)num_pts;
    (void)win_w; (void)win_h; (void)max_iters; (void)eps;
    (void)min_eig_threshold; (void)skip_inactive; (void)pts_is_f64; (void)backend;
    return false;
#else
    if (num_pts == 0) return true;
    if (!prev_pyr || !next_pyr || !prev_dx_pyr || !prev_dy_pyr || !levels || num_levels == 0 ||
        !prev_pts || !init_pts || !out_pts || !status) {
        return false;
    }
    if (win_w < 1 || win_h < 1 || max_iters < 1 || !std::isfinite(eps) || eps < 0.0 ||
        !std::isfinite(min_eig_threshold) || min_eig_threshold < 0.0) {
        return false;
    }
    if (backend == slimcv::gpu::GpuBackend::cpu) return false;
    (void)err; (void)skip_inactive; (void)pts_is_f64;

    if (backend == slimcv::gpu::GpuBackend::cuda) {
#if defined(SLIMCV_PIPELINE_CUDA) && SLIMCV_PIPELINE_CUDA
        return cuda_pyrlk_patch_refine(
            prev_pyr, next_pyr, prev_dx_pyr, prev_dy_pyr, levels, num_levels,
            prev_pts, init_pts, out_pts, status, err, num_pts,
            win_w, win_h, max_iters, eps, min_eig_threshold, skip_inactive, pts_is_f64);
#else
        return false;
#endif
    }
    if (backend == slimcv::gpu::GpuBackend::vulkan) {
#if !defined(SLIMCV_PIPELINE_VULKAN) || SLIMCV_PIPELINE_VULKAN
        return vk_pyrlk_patch_refine(
            prev_pyr, next_pyr, prev_dx_pyr, prev_dy_pyr, levels, num_levels,
            prev_pts, init_pts, out_pts, status, err, num_pts,
            win_w, win_h, max_iters, eps, min_eig_threshold, skip_inactive, pts_is_f64);
#else
        return false;
#endif
    }
    return false;
#endif
}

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
    slimcv::gpu::GpuBackend backend) {
#if defined(__EMSCRIPTEN__)
    (void)block_coords; (void)block_voxels; (void)num_blocks; (void)block_size;
    (void)voxel_size; (void)sdf_trunc; (void)depth; (void)rgb;
    (void)height; (void)width; (void)K; (void)inv_pose;
    (void)depth_scale; (void)depth_trunc; (void)backend;
    return false;
#else
    if (num_blocks == 0 || height == 0 || width == 0) return true;
    if (!block_coords || !depth || !K || !inv_pose) return false;
    if (block_size < 1 || block_size > 128 || voxel_size <= 0.0 || sdf_trunc <= 0.0 ||
        depth_scale <= 0.0 || depth_trunc <= 0.0) {
        return false;
    }
    constexpr std::size_t kMaxVoxels = std::numeric_limits<int>::max() / kTsdfVoxelStride;
    const auto bs = static_cast<std::size_t>(block_size);
    std::size_t total_vox = 0;
    if (!slimcv::detail::try_multiply(num_blocks, bs * bs * bs, kMaxVoxels, total_vox) ||
        block_voxels.size() != total_vox) {
        return false;
    }
    if (backend == slimcv::gpu::GpuBackend::cpu) return false;
    (void)rgb;

    if (backend == slimcv::gpu::GpuBackend::cuda) {
#if defined(SLIMCV_PIPELINE_CUDA) && SLIMCV_PIPELINE_CUDA
        return cuda_tsdf_integrate_blocks(
            block_coords, block_voxels, num_blocks, block_size, voxel_size, sdf_trunc,
            depth, rgb, height, width, K, inv_pose, depth_scale, depth_trunc);
#else
        return false;
#endif
    }
    if (backend == slimcv::gpu::GpuBackend::vulkan) {
#if !defined(SLIMCV_PIPELINE_VULKAN) || SLIMCV_PIPELINE_VULKAN
        return vk_tsdf_integrate_blocks(
            block_coords, block_voxels, num_blocks, block_size, voxel_size, sdf_trunc,
            depth, rgb, height, width, K, inv_pose, depth_scale, depth_trunc);
#else
        return false;
#endif
    }
    return false;
#endif
}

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
    slimcv::gpu::GpuBackend backend) {
#if defined(__EMSCRIPTEN__)
    (void)ref_img; (void)ref_h; (void)ref_w; (void)ref_K_inv;
    (void)src_imgs_flat; (void)src_imgs_total_elems; (void)src_views; (void)num_src_views;
    (void)window_radius; (void)top_k; (void)cands; (void)out_costs; (void)num_cands;
    (void)backend;
    return false;
#else
    if (num_cands == 0) return true;
    if (!ref_img || !ref_K_inv || !src_imgs_flat || !src_views || !cands || !out_costs) {
        return false;
    }
    if (ref_h == 0 || ref_w == 0 || num_src_views == 0 || window_radius < 1 || top_k == 0) {
        return false;
    }
    if (backend == slimcv::gpu::GpuBackend::cpu) return false;
    (void)src_imgs_total_elems;

    if (backend == slimcv::gpu::GpuBackend::cuda) {
#if defined(SLIMCV_PIPELINE_CUDA) && SLIMCV_PIPELINE_CUDA
        return cuda_patchmatch_mvs_eval(
            ref_img, ref_h, ref_w, ref_K_inv,
            src_imgs_flat, src_imgs_total_elems, src_views, num_src_views,
            window_radius, top_k, cands, out_costs, num_cands);
#else
        return false;
#endif
    }
    if (backend == slimcv::gpu::GpuBackend::vulkan) {
#if !defined(SLIMCV_PIPELINE_VULKAN) || SLIMCV_PIPELINE_VULKAN
        return vk_patchmatch_mvs_eval(
            ref_img, ref_h, ref_w, ref_K_inv,
            src_imgs_flat, src_imgs_total_elems, src_views, num_src_views,
            window_radius, top_k, cands, out_costs, num_cands);
#else
        return false;
#endif
    }
    return false;
#endif
}

} // namespace slimcv::gpu_heavy
