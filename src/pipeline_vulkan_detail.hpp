#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace slimcv::pipeline::backend {

struct VulkanBufBinding {
    const void* upload = nullptr;
    void* download = nullptr;
    std::size_t bytes = 0;
};

// Dispatches a single compute SPIR-V shader against Vulkan storage buffer bindings
// (descriptor set 0, bindings 0..bindings.size()-1) and optional push constants.
// Caches VkShaderModule/VkDescriptorSetLayout/VkPipelineLayout/VkPipeline internally.
bool vulkan_dispatch_spv(
    const std::vector<std::uint32_t>& spv,
    std::span<const VulkanBufBinding> bindings,
    const void* push_data,
    std::size_t push_bytes,
    std::uint32_t gx,
    std::uint32_t gy = 1,
    std::uint32_t gz = 1,
    bool require_f64 = false);

} // namespace slimcv::pipeline::backend
