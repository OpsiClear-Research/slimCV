#include <slimcv/gpu_dispatch.hpp>
#include <slimcv/pipeline_gpu.hpp>

#include <cassert>
#include <cstdlib>
#include <stdexcept>

static_assert(SLIMCV_PIPELINE_CUDA == 0 || SLIMCV_PIPELINE_CUDA == 1);
static_assert(SLIMCV_PIPELINE_VULKAN == 0 || SLIMCV_PIPELINE_VULKAN == 1);
#ifdef SLIMCV_EXPECT_CUDA
static_assert(SLIMCV_PIPELINE_CUDA == SLIMCV_EXPECT_CUDA);
#endif
#ifdef SLIMCV_EXPECT_VULKAN
static_assert(SLIMCV_PIPELINE_VULKAN == SLIMCV_EXPECT_VULKAN);
#endif

static void request(const char* backend) {
#ifdef _WIN32
    const int status = _putenv_s("SLIMCV_PIPELINE_BACKEND", backend);
#else
    const int status = setenv("SLIMCV_PIPELINE_BACKEND", backend, 1);
#endif
    if (status != 0) throw std::runtime_error("cannot set backend preference");
}

int main() {
    using namespace slimcv::gpu;
    namespace backend = slimcv::pipeline::backend;

    request("cuda");
    // A CUDA-enabled header must honor the preference even on a host without a GPU.
    assert(requested_cuda_dispatch_mode() == (SLIMCV_PIPELINE_CUDA ? CudaDispatchMode::cuda : CudaDispatchMode::cpu));
    const bool cuda = backend::gpu_available();
    assert(!cuda || SLIMCV_PIPELINE_CUDA);
    assert(should_use_cuda(1, 2) == cuda && !should_use_vulkan(1, 2));
    assert(select_gpu_backend(1, 2) == (cuda ? GpuBackend::cuda : GpuBackend::cpu));

    request("vulkan");
    const bool vulkan = backend::vulkan_available();
    assert(!vulkan || SLIMCV_PIPELINE_VULKAN);
    assert(should_use_vulkan(1, 2) == vulkan && !should_use_cuda(1, 2));
    assert(select_gpu_backend(1, 2) == (vulkan ? GpuBackend::vulkan : GpuBackend::cpu));

    request("auto");
    assert(select_gpu_backend(1, 2) == GpuBackend::cpu);
    const auto expected = cuda ? GpuBackend::cuda : vulkan ? GpuBackend::vulkan : GpuBackend::cpu;
    assert(select_gpu_backend(2, 2) == expected);

    request("cpu");
    assert(select_gpu_backend(2, 2) == GpuBackend::cpu);
}
