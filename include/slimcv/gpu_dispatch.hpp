#pragma once

#include <cstddef>
#include <cstdlib>
#include <cstring>

namespace slimcv::pipeline::backend {
bool gpu_available();
bool vulkan_available();
} // namespace slimcv::pipeline::backend

namespace slimcv::gpu {

enum class CudaDispatchMode { automatic, cpu, cuda, vulkan };
enum class GpuBackend { cpu, cuda, vulkan };

inline CudaDispatchMode read_backend_env_mode() noexcept {
#if !defined(__EMSCRIPTEN__)
#ifdef _MSC_VER
    char value[32];
    std::size_t length = 0;
    if (getenv_s(&length, value, sizeof(value), "SLIMCV_PIPELINE_BACKEND") != 0 || length <= 1) {
        return CudaDispatchMode::automatic;
    }
#else
    const char* value = std::getenv("SLIMCV_PIPELINE_BACKEND");
    if (!value || !*value) {
        return CudaDispatchMode::automatic;
    }
#endif
    if (std::strcmp(value, "cpu") == 0) {
        return CudaDispatchMode::cpu;
    }
    if (std::strcmp(value, "cuda") == 0) {
        return CudaDispatchMode::cuda;
    }
    if (std::strcmp(value, "vulkan") == 0) {
        return CudaDispatchMode::vulkan;
    }
    return CudaDispatchMode::automatic;
#else
    return CudaDispatchMode::cpu;
#endif
}

inline CudaDispatchMode requested_cuda_dispatch_mode() noexcept {
#if !defined(__EMSCRIPTEN__) && defined(SLIMCV_PIPELINE_CUDA) && SLIMCV_PIPELINE_CUDA
    return read_backend_env_mode();
#else
    return CudaDispatchMode::cpu;
#endif
}

inline bool should_use_cuda(std::size_t work_units, std::size_t auto_threshold = 262144) {
#if !defined(__EMSCRIPTEN__) && defined(SLIMCV_PIPELINE_CUDA) && SLIMCV_PIPELINE_CUDA
    const auto mode = requested_cuda_dispatch_mode();
    if (mode == CudaDispatchMode::cpu || mode == CudaDispatchMode::vulkan) {
        return false;
    }
    if (mode == CudaDispatchMode::automatic && work_units < auto_threshold) {
        return false;
    }
    return slimcv::pipeline::backend::gpu_available();
#else
    (void)work_units;
    (void)auto_threshold;
    return false;
#endif
}

inline bool should_use_vulkan(std::size_t work_units, std::size_t auto_threshold = 262144) {
#if !defined(__EMSCRIPTEN__) && defined(SLIMCV_PIPELINE_VULKAN) && SLIMCV_PIPELINE_VULKAN
    const auto mode = read_backend_env_mode();
    if (mode == CudaDispatchMode::cpu || mode == CudaDispatchMode::cuda) {
        return false;
    }
    if (mode == CudaDispatchMode::automatic && work_units < auto_threshold) {
        return false;
    }
    return slimcv::pipeline::backend::vulkan_available();
#else
    (void)work_units;
    (void)auto_threshold;
    return false;
#endif
}

inline GpuBackend select_gpu_backend(std::size_t work_units, std::size_t auto_threshold = 262144) {
#if defined(__EMSCRIPTEN__)
    (void)work_units;
    (void)auto_threshold;
    return GpuBackend::cpu;
#else
    const auto mode = read_backend_env_mode();
    if (mode == CudaDispatchMode::cpu) {
        return GpuBackend::cpu;
    }
    if (mode == CudaDispatchMode::cuda) {
        return should_use_cuda(work_units, 0) ? GpuBackend::cuda : GpuBackend::cpu;
    }
    if (mode == CudaDispatchMode::vulkan) {
        return should_use_vulkan(work_units, 0) ? GpuBackend::vulkan : GpuBackend::cpu;
    }
    if (work_units < auto_threshold) {
        return GpuBackend::cpu;
    }
    if (should_use_cuda(work_units, auto_threshold)) {
        return GpuBackend::cuda;
    }
    if (should_use_vulkan(work_units, auto_threshold)) {
        return GpuBackend::vulkan;
    }
    return GpuBackend::cpu;
#endif
}

} // namespace slimcv::gpu
