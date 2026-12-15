#pragma once

#include "pipeline_cost_detail.hpp"
#include <span>

namespace slimcv::pipeline::backend {

using GpuBranches = std::span<const std::span<const Transform>>;

// Internal ImageEngine submissions: the engine has validated every nonempty
// branch, including all output buffers and their pairwise disjointness.
// Pricing does not initialize CUDA or construct coefficient tables.
cost::DeviceCost gpu_cost(View input, GpuBranches branches);
struct GpuGroupStats {
    std::size_t payload = 0, transfer = 0, prefix = 0, launches = 0;
};
bool gpu_run_group(View input, GpuBranches branches, std::span<void* const> outputs, int& workers, GpuGroupStats& stats);

enum class RequestedBackend { automatic, cpu, cuda, vulkan };
RequestedBackend requested_gpu_backend() noexcept;

} // namespace slimcv::pipeline::backend
