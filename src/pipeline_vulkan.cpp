#include "slimcv/pipeline_gpu.hpp"
#include "pipeline_gpu_detail.hpp"
#include "pipeline_vulkan_detail.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(__EMSCRIPTEN__)
#define SLIMCV_PIPELINE_VULKAN 0
#elif !defined(SLIMCV_PIPELINE_VULKAN)
#define SLIMCV_PIPELINE_VULKAN 1
#endif

#if SLIMCV_PIPELINE_VULKAN

#include "image_gaussian.hpp"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#define SLIMCV_VKAPI __stdcall
#else
#include <dlfcn.h>
#define SLIMCV_VKAPI
#endif

namespace slimcv::pipeline::backend {
namespace {

using VkFlags = std::uint32_t;
using VkBool32 = std::uint32_t;
using VkDeviceSize = std::uint64_t;
using VkResult = std::int32_t;

constexpr VkResult VK_SUCCESS = 0;
constexpr std::uint64_t VK_WHOLE_SIZE = ~std::uint64_t{0};

constexpr std::uint32_t VK_MAKE_VERSION(std::uint32_t maj, std::uint32_t min, std::uint32_t patch) {
    return (maj << 22) | (min << 12) | patch;
}

struct VkInstance_T;
struct VkPhysicalDevice_T;
struct VkDevice_T;
struct VkQueue_T;
struct VkCommandBuffer_T;

using VkInstance = VkInstance_T*;
using VkPhysicalDevice = VkPhysicalDevice_T*;
using VkDevice = VkDevice_T*;
using VkQueue = VkQueue_T*;
using VkCommandBuffer = VkCommandBuffer_T*;

using VkShaderModule = std::uint64_t;
using VkDescriptorSetLayout = std::uint64_t;
using VkPipelineLayout = std::uint64_t;
using VkPipelineCache = std::uint64_t;
using VkPipeline = std::uint64_t;
using VkDescriptorPool = std::uint64_t;
using VkDescriptorSet = std::uint64_t;
using VkBuffer = std::uint64_t;
using VkDeviceMemory = std::uint64_t;
using VkCommandPool = std::uint64_t;
using VkFence = std::uint64_t;

using PFN_vkVoidFunction = void(SLIMCV_VKAPI*)();

enum VkStructureType : std::uint32_t {
    VK_STRUCTURE_TYPE_APPLICATION_INFO = 0,
    VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO = 1,
    VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO = 2,
    VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO = 3,
    VK_STRUCTURE_TYPE_SUBMIT_INFO = 4,
    VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO = 5,
    VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO = 12,
    VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO = 16,
    VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO = 18,
    VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO = 29,
    VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO = 30,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO = 32,
    VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO = 33,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO = 34,
    VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET = 35,
    VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO = 39,
    VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO = 40,
    VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO = 42,
    VK_STRUCTURE_TYPE_MEMORY_BARRIER = 46,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 = 1000059000,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 = 1000059001,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES = 1000197000,
};

constexpr VkFlags VK_QUEUE_COMPUTE_BIT = 0x00000002;
constexpr VkFlags VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT = 0x00000001;
constexpr VkFlags VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT = 0x00000002;
constexpr VkFlags VK_MEMORY_PROPERTY_HOST_COHERENT_BIT = 0x00000004;
constexpr VkFlags VK_BUFFER_USAGE_STORAGE_BUFFER_BIT = 0x00000020;
constexpr VkFlags VK_SHADER_STAGE_COMPUTE_BIT = 0x00000020;
constexpr std::uint32_t VK_DESCRIPTOR_TYPE_STORAGE_BUFFER = 7;
constexpr std::uint32_t VK_PIPELINE_BIND_POINT_COMPUTE = 1;
constexpr VkFlags VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT = 0x00000002;
constexpr VkFlags VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT = 0x00000001;
constexpr VkFlags VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT = 0x00000800;
constexpr VkFlags VK_ACCESS_SHADER_READ_BIT = 0x00000020;
constexpr VkFlags VK_ACCESS_SHADER_WRITE_BIT = 0x00000040;
constexpr std::uint32_t VK_SHARING_MODE_EXCLUSIVE = 0;

struct VkApplicationInfo {
    VkStructureType sType;
    const void* pNext;
    const char* pApplicationName;
    std::uint32_t applicationVersion;
    const char* pEngineName;
    std::uint32_t engineVersion;
    std::uint32_t apiVersion;
};

struct VkInstanceCreateInfo {
    VkStructureType sType;
    const void* pNext;
    VkFlags flags;
    const VkApplicationInfo* pApplicationInfo;
    std::uint32_t enabledLayerCount;
    const char* const* ppEnabledLayerNames;
    std::uint32_t enabledExtensionCount;
    const char* const* ppEnabledExtensionNames;
};

struct VkPhysicalDeviceFeatures {
    VkBool32 fields[55]; // index 39 is shaderFloat64
};

struct VkPhysicalDeviceFeatures2 {
    VkStructureType sType;
    void* pNext;
    VkPhysicalDeviceFeatures features;
};

// Vulkan 1.0 VkPhysicalDeviceLimits through maxComputeWorkGroupSize. Keep
// VkDeviceSize fields typed so both the limits and their members are aligned.
struct VkPhysicalDeviceLimitsPrefix {
    std::uint32_t imageDimensionsAndLayers[5], maxTexelBufferElements, maxUniformBufferRange, maxStorageBufferRange;
    std::uint32_t maxPushConstantsSize, maxMemoryAllocationCount, maxSamplerAllocationCount;
    VkDeviceSize bufferImageGranularity, sparseAddressSpaceSize;
    std::uint32_t descriptorLimits[16], vertexLimits[5], tessellationLimits[8], geometryLimits[5], fragmentLimits[4];
    std::uint32_t maxComputeSharedMemorySize, maxComputeWorkGroupCount[3];
    std::uint32_t maxComputeWorkGroupInvocations, maxComputeWorkGroupSize[3];
};

struct VkPhysicalDeviceProperties {
    std::uint32_t apiVersion;
    std::uint32_t driverVersion;
    std::uint32_t vendorID;
    std::uint32_t deviceID;
    std::uint32_t deviceType;
    char deviceName[256];
    std::uint8_t pipelineCacheUUID[16];
    VkPhysicalDeviceLimitsPrefix limits;
    std::uint8_t remaining_limits_and_sparse[608 - sizeof(VkPhysicalDeviceLimitsPrefix)];
};

struct VkPhysicalDeviceProperties2 {
    VkStructureType sType;
    void* pNext;
    VkPhysicalDeviceProperties properties;
};

struct VkPhysicalDeviceFloatControlsProperties {
    VkStructureType sType;
    void* pNext;
    std::uint32_t denormBehaviorIndependence;
    std::uint32_t roundingModeIndependence;
    VkBool32 shaderSignedZeroInfNanPreserveFloat16;
    VkBool32 shaderSignedZeroInfNanPreserveFloat32;
    VkBool32 shaderSignedZeroInfNanPreserveFloat64;
    VkBool32 shaderDenormPreserveFloat16;
    VkBool32 shaderDenormPreserveFloat32;
    VkBool32 shaderDenormPreserveFloat64;
    VkBool32 shaderDenormFlushToZeroFloat16;
    VkBool32 shaderDenormFlushToZeroFloat32;
    VkBool32 shaderDenormFlushToZeroFloat64;
    VkBool32 shaderRoundingModeRTEFloat16;
    VkBool32 shaderRoundingModeRTEFloat32;
    VkBool32 shaderRoundingModeRTEFloat64;
    VkBool32 shaderRoundingModeRTZFloat16;
    VkBool32 shaderRoundingModeRTZFloat32;
    VkBool32 shaderRoundingModeRTZFloat64;
};

struct VkExtensionProperties {
    char extensionName[256];
    std::uint32_t specVersion;
};

struct VkExtent3D {
    std::uint32_t width, height, depth;
};

struct VkQueueFamilyProperties {
    VkFlags queueFlags;
    std::uint32_t queueCount;
    std::uint32_t timestampValidBits;
    VkExtent3D minImageTransferGranularity;
};

struct VkMemoryType {
    VkFlags propertyFlags;
    std::uint32_t heapIndex;
};

struct VkMemoryHeap {
    VkDeviceSize size;
    VkFlags flags;
};

struct VkPhysicalDeviceMemoryProperties {
    std::uint32_t memoryTypeCount;
    VkMemoryType memoryTypes[32];
    std::uint32_t memoryHeapCount;
    VkMemoryHeap memoryHeaps[16];
};

struct VkDeviceQueueCreateInfo {
    VkStructureType sType;
    const void* pNext;
    VkFlags flags;
    std::uint32_t queueFamilyIndex;
    std::uint32_t queueCount;
    const float* pQueuePriorities;
};

struct VkDeviceCreateInfo {
    VkStructureType sType;
    const void* pNext;
    VkFlags flags;
    std::uint32_t queueCreateInfoCount;
    const VkDeviceQueueCreateInfo* pQueueCreateInfos;
    std::uint32_t enabledLayerCount;
    const char* const* ppEnabledLayerNames;
    std::uint32_t enabledExtensionCount;
    const char* const* ppEnabledExtensionNames;
    const VkPhysicalDeviceFeatures* pEnabledFeatures;
};

struct VkShaderModuleCreateInfo {
    VkStructureType sType;
    const void* pNext;
    VkFlags flags;
    std::size_t codeSize;
    const std::uint32_t* pCode;
};

struct VkDescriptorSetLayoutBinding {
    std::uint32_t binding;
    std::uint32_t descriptorType;
    std::uint32_t descriptorCount;
    VkFlags stageFlags;
    const void* pImmutableSamplers;
};

struct VkDescriptorSetLayoutCreateInfo {
    VkStructureType sType;
    const void* pNext;
    VkFlags flags;
    std::uint32_t bindingCount;
    const VkDescriptorSetLayoutBinding* pBindings;
};

struct VkPushConstantRange {
    VkFlags stageFlags;
    std::uint32_t offset;
    std::uint32_t size;
};

struct VkPipelineLayoutCreateInfo {
    VkStructureType sType;
    const void* pNext;
    VkFlags flags;
    std::uint32_t setLayoutCount;
    const VkDescriptorSetLayout* pSetLayouts;
    std::uint32_t pushConstantRangeCount;
    const VkPushConstantRange* pPushConstantRanges;
};

struct VkPipelineShaderStageCreateInfo {
    VkStructureType sType;
    const void* pNext;
    VkFlags flags;
    VkFlags stage;
    VkShaderModule module;
    const char* pName;
    const void* pSpecializationInfo;
};

struct VkComputePipelineCreateInfo {
    VkStructureType sType;
    const void* pNext;
    VkFlags flags;
    VkPipelineShaderStageCreateInfo stage;
    VkPipelineLayout layout;
    VkPipeline basePipelineHandle;
    std::int32_t basePipelineIndex;
};

struct VkDescriptorPoolSize {
    std::uint32_t type;
    std::uint32_t descriptorCount;
};

struct VkDescriptorPoolCreateInfo {
    VkStructureType sType;
    const void* pNext;
    VkFlags flags;
    std::uint32_t maxSets;
    std::uint32_t poolSizeCount;
    const VkDescriptorPoolSize* pPoolSizes;
};

struct VkDescriptorSetAllocateInfo {
    VkStructureType sType;
    const void* pNext;
    VkDescriptorPool descriptorPool;
    std::uint32_t descriptorSetCount;
    const VkDescriptorSetLayout* pSetLayouts;
};

struct VkDescriptorBufferInfo {
    VkBuffer buffer;
    VkDeviceSize offset;
    VkDeviceSize range;
};

struct VkWriteDescriptorSet {
    VkStructureType sType;
    const void* pNext;
    VkDescriptorSet dstSet;
    std::uint32_t dstBinding;
    std::uint32_t dstArrayElement;
    std::uint32_t descriptorCount;
    std::uint32_t descriptorType;
    const void* pImageInfo;
    const VkDescriptorBufferInfo* pBufferInfo;
    const void* pTexelBufferView;
};

struct VkBufferCreateInfo {
    VkStructureType sType;
    const void* pNext;
    VkFlags flags;
    VkDeviceSize size;
    VkFlags usage;
    std::uint32_t sharingMode;
    std::uint32_t queueFamilyIndexCount;
    const std::uint32_t* pQueueFamilyIndices;
};

struct VkMemoryRequirements {
    VkDeviceSize size;
    VkDeviceSize alignment;
    std::uint32_t memoryTypeBits;
};

struct VkMemoryAllocateInfo {
    VkStructureType sType;
    const void* pNext;
    VkDeviceSize allocationSize;
    std::uint32_t memoryTypeIndex;
};

struct VkCommandPoolCreateInfo {
    VkStructureType sType;
    const void* pNext;
    VkFlags flags;
    std::uint32_t queueFamilyIndex;
};

struct VkCommandBufferAllocateInfo {
    VkStructureType sType;
    const void* pNext;
    VkCommandPool commandPool;
    std::uint32_t level;
    std::uint32_t commandBufferCount;
};

struct VkCommandBufferBeginInfo {
    VkStructureType sType;
    const void* pNext;
    VkFlags flags;
    const void* pInheritanceInfo;
};

struct VkMemoryBarrier {
    VkStructureType sType;
    const void* pNext;
    VkFlags srcAccessMask;
    VkFlags dstAccessMask;
};

struct VkSubmitInfo {
    VkStructureType sType;
    const void* pNext;
    std::uint32_t waitSemaphoreCount;
    const std::uint64_t* pWaitSemaphores;
    const VkFlags* pWaitDstStageMask;
    std::uint32_t commandBufferCount;
    const VkCommandBuffer* pCommandBuffers;
    std::uint32_t signalSemaphoreCount;
    const std::uint64_t* pSignalSemaphores;
};

using PFN_vkGetInstanceProcAddr = PFN_vkVoidFunction(SLIMCV_VKAPI*)(VkInstance, const char*);
using PFN_vkGetDeviceProcAddr = PFN_vkVoidFunction(SLIMCV_VKAPI*)(VkDevice, const char*);
using PFN_vkCreateInstance = VkResult(SLIMCV_VKAPI*)(const VkInstanceCreateInfo*, const void*, VkInstance*);
using PFN_vkDestroyInstance = void(SLIMCV_VKAPI*)(VkInstance, const void*);
using PFN_vkEnumeratePhysicalDevices = VkResult(SLIMCV_VKAPI*)(VkInstance, std::uint32_t*, VkPhysicalDevice*);
using PFN_vkGetPhysicalDeviceProperties = void(SLIMCV_VKAPI*)(VkPhysicalDevice, VkPhysicalDeviceProperties*);
using PFN_vkGetPhysicalDeviceProperties2 = void(SLIMCV_VKAPI*)(VkPhysicalDevice, VkPhysicalDeviceProperties2*);
using PFN_vkGetPhysicalDeviceFeatures2 = void(SLIMCV_VKAPI*)(VkPhysicalDevice, VkPhysicalDeviceFeatures2*);
using PFN_vkGetPhysicalDeviceMemoryProperties = void(SLIMCV_VKAPI*)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties*);
using PFN_vkGetPhysicalDeviceQueueFamilyProperties = void(SLIMCV_VKAPI*)(VkPhysicalDevice, std::uint32_t*, VkQueueFamilyProperties*);
using PFN_vkEnumerateDeviceExtensionProperties = VkResult(SLIMCV_VKAPI*)(VkPhysicalDevice, const char*, std::uint32_t*, VkExtensionProperties*);
using PFN_vkCreateDevice = VkResult(SLIMCV_VKAPI*)(VkPhysicalDevice, const VkDeviceCreateInfo*, const void*, VkDevice*);
using PFN_vkDestroyDevice = void(SLIMCV_VKAPI*)(VkDevice, const void*);
using PFN_vkGetDeviceQueue = void(SLIMCV_VKAPI*)(VkDevice, std::uint32_t, std::uint32_t, VkQueue*);
using PFN_vkCreateShaderModule = VkResult(SLIMCV_VKAPI*)(VkDevice, const VkShaderModuleCreateInfo*, const void*, VkShaderModule*);
using PFN_vkDestroyShaderModule = void(SLIMCV_VKAPI*)(VkDevice, VkShaderModule, const void*);
using PFN_vkCreateDescriptorSetLayout = VkResult(SLIMCV_VKAPI*)(VkDevice, const VkDescriptorSetLayoutCreateInfo*, const void*, VkDescriptorSetLayout*);
using PFN_vkDestroyDescriptorSetLayout = void(SLIMCV_VKAPI*)(VkDevice, VkDescriptorSetLayout, const void*);
using PFN_vkCreatePipelineLayout = VkResult(SLIMCV_VKAPI*)(VkDevice, const VkPipelineLayoutCreateInfo*, const void*, VkPipelineLayout*);
using PFN_vkDestroyPipelineLayout = void(SLIMCV_VKAPI*)(VkDevice, VkPipelineLayout, const void*);
using PFN_vkCreateComputePipelines = VkResult(SLIMCV_VKAPI*)(VkDevice, VkPipelineCache, std::uint32_t, const VkComputePipelineCreateInfo*, const void*, VkPipeline*);
using PFN_vkDestroyPipeline = void(SLIMCV_VKAPI*)(VkDevice, VkPipeline, const void*);
using PFN_vkCreateDescriptorPool = VkResult(SLIMCV_VKAPI*)(VkDevice, const VkDescriptorPoolCreateInfo*, const void*, VkDescriptorPool*);
using PFN_vkDestroyDescriptorPool = void(SLIMCV_VKAPI*)(VkDevice, VkDescriptorPool, const void*);
using PFN_vkAllocateDescriptorSets = VkResult(SLIMCV_VKAPI*)(VkDevice, const VkDescriptorSetAllocateInfo*, VkDescriptorSet*);
using PFN_vkUpdateDescriptorSets = void(SLIMCV_VKAPI*)(VkDevice, std::uint32_t, const VkWriteDescriptorSet*, std::uint32_t, const void*);
using PFN_vkCreateBuffer = VkResult(SLIMCV_VKAPI*)(VkDevice, const VkBufferCreateInfo*, const void*, VkBuffer*);
using PFN_vkDestroyBuffer = void(SLIMCV_VKAPI*)(VkDevice, VkBuffer, const void*);
using PFN_vkGetBufferMemoryRequirements = void(SLIMCV_VKAPI*)(VkDevice, VkBuffer, VkMemoryRequirements*);
using PFN_vkAllocateMemory = VkResult(SLIMCV_VKAPI*)(VkDevice, const VkMemoryAllocateInfo*, const void*, VkDeviceMemory*);
using PFN_vkFreeMemory = void(SLIMCV_VKAPI*)(VkDevice, VkDeviceMemory, const void*);
using PFN_vkBindBufferMemory = VkResult(SLIMCV_VKAPI*)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize);
using PFN_vkMapMemory = VkResult(SLIMCV_VKAPI*)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void**);
using PFN_vkUnmapMemory = void(SLIMCV_VKAPI*)(VkDevice, VkDeviceMemory);
using PFN_vkCreateCommandPool = VkResult(SLIMCV_VKAPI*)(VkDevice, const VkCommandPoolCreateInfo*, const void*, VkCommandPool*);
using PFN_vkDestroyCommandPool = void(SLIMCV_VKAPI*)(VkDevice, VkCommandPool, const void*);
using PFN_vkAllocateCommandBuffers = VkResult(SLIMCV_VKAPI*)(VkDevice, const VkCommandBufferAllocateInfo*, VkCommandBuffer*);
using PFN_vkFreeCommandBuffers = void(SLIMCV_VKAPI*)(VkDevice, VkCommandPool, std::uint32_t, const VkCommandBuffer*);
using PFN_vkBeginCommandBuffer = VkResult(SLIMCV_VKAPI*)(VkCommandBuffer, const VkCommandBufferBeginInfo*);
using PFN_vkEndCommandBuffer = VkResult(SLIMCV_VKAPI*)(VkCommandBuffer);
using PFN_vkCmdBindPipeline = void(SLIMCV_VKAPI*)(VkCommandBuffer, std::uint32_t, VkPipeline);
using PFN_vkCmdBindDescriptorSets = void(SLIMCV_VKAPI*)(VkCommandBuffer, std::uint32_t, VkPipelineLayout, std::uint32_t, std::uint32_t, const VkDescriptorSet*, std::uint32_t, const std::uint32_t*);
using PFN_vkCmdPushConstants = void(SLIMCV_VKAPI*)(VkCommandBuffer, VkPipelineLayout, VkFlags, std::uint32_t, std::uint32_t, const void*);
using PFN_vkCmdPipelineBarrier = void(SLIMCV_VKAPI*)(VkCommandBuffer, VkFlags, VkFlags, VkFlags, std::uint32_t, const VkMemoryBarrier*, std::uint32_t, const void*, std::uint32_t, const void*);
using PFN_vkCmdDispatch = void(SLIMCV_VKAPI*)(VkCommandBuffer, std::uint32_t, std::uint32_t, std::uint32_t);
using PFN_vkQueueSubmit = VkResult(SLIMCV_VKAPI*)(VkQueue, std::uint32_t, const VkSubmitInfo*, VkFence);
using PFN_vkQueueWaitIdle = VkResult(SLIMCV_VKAPI*)(VkQueue);

// =============================================================================
// Minimal Structural SPIR-V 1.3 Compute Shader Emitter
// =============================================================================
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
    static constexpr std::uint32_t OpConstantComposite = 44;
    static constexpr std::uint32_t OpFunction = 54;
    static constexpr std::uint32_t OpFunctionEnd = 56;
    static constexpr std::uint32_t OpVariable = 59;
    static constexpr std::uint32_t OpLoad = 61;
    static constexpr std::uint32_t OpStore = 62;
    static constexpr std::uint32_t OpAccessChain = 65;
    static constexpr std::uint32_t OpDecorate = 71;
    static constexpr std::uint32_t OpMemberDecorate = 72;
    static constexpr std::uint32_t OpCompositeExtract = 81;
    static constexpr std::uint32_t OpConvertFToU = 109;
    static constexpr std::uint32_t OpConvertFToS = 110;
    static constexpr std::uint32_t OpConvertSToF = 111;
    static constexpr std::uint32_t OpConvertUToF = 112;
    static constexpr std::uint32_t OpFConvert = 115;
    static constexpr std::uint32_t OpBitcast = 124;
    static constexpr std::uint32_t OpFNegate = 127;
    static constexpr std::uint32_t OpIAdd = 128;
    static constexpr std::uint32_t OpFAdd = 129;
    static constexpr std::uint32_t OpISub = 130;
    static constexpr std::uint32_t OpFSub = 131;
    static constexpr std::uint32_t OpIMul = 132;
    static constexpr std::uint32_t OpFMul = 133;
    static constexpr std::uint32_t OpSDiv = 135;
    static constexpr std::uint32_t OpFDiv = 136;
    static constexpr std::uint32_t OpSRem = 138;
    static constexpr std::uint32_t OpFRem = 140;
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
    static constexpr std::uint32_t OpFUnordNotEqual = 183;
    static constexpr std::uint32_t OpFOrdLessThan = 184;
    static constexpr std::uint32_t OpFOrdGreaterThan = 186;
    static constexpr std::uint32_t OpFOrdLessThanEqual = 188;
    static constexpr std::uint32_t OpFOrdGreaterThanEqual = 190;
    static constexpr std::uint32_t OpShiftRightLogical = 194;
    static constexpr std::uint32_t OpShiftLeftLogical = 196;
    static constexpr std::uint32_t OpBitwiseOr = 197;
    static constexpr std::uint32_t OpBitwiseAnd = 199;
    static constexpr std::uint32_t OpControlBarrier = 224;
    static constexpr std::uint32_t OpAtomicOr = 241;
    static constexpr std::uint32_t OpLoopMerge = 246;
    static constexpr std::uint32_t OpSelectionMerge = 247;
    static constexpr std::uint32_t OpLabel = 248;
    static constexpr std::uint32_t OpBranch = 249;
    static constexpr std::uint32_t OpBranchConditional = 250;
    static constexpr std::uint32_t OpReturn = 253;

    static constexpr std::uint32_t SC_Input = 1;
    static constexpr std::uint32_t SC_Workgroup = 4;
    static constexpr std::uint32_t SC_Function = 7;
    static constexpr std::uint32_t SC_PushConstant = 9;
    static constexpr std::uint32_t SC_StorageBuffer = 12;

    std::uint32_t next_id = 1;
    std::vector<std::uint32_t> caps, ext, mem, entry, exec_mode, dec, types, globals, code;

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

        push_inst(exec_mode, OpExecutionMode, {main_fn, 17, lx, ly, lz}); // LocalSize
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
        const auto r = id(); push_inst(types, OpTypePointer, {r, sc, elem}); return r;
    }
    std::uint32_t t_rarray(std::uint32_t elem, std::uint32_t stride) {
        const auto r = id(); push_inst(types, OpTypeRuntimeArray, {r, elem});
        push_inst(dec, OpDecorate, {r, 6, stride}); // ArrayStride
        return r;
    }
    std::uint32_t t_array(std::uint32_t elem, std::uint32_t len_const) {
        const auto r = id(); push_inst(types, OpTypeArray, {r, elem, len_const}); return r;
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

    std::uint32_t make_ssbo(std::uint32_t binding, std::uint32_t elem_ty, bool readonly, std::uint32_t stride = 4) {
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

    std::uint32_t make_builtin(std::uint32_t builtin_id) {
        const auto ptr = t_ptr(SC_Input, t_uvec3());
        const auto var = id();
        push_inst(globals, OpVariable, {ptr, var, SC_Input});
        push_inst(dec, OpDecorate, {var, 11, builtin_id}); // BuiltIn
        return var;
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

    std::vector<std::uint32_t> finish() const {
        std::vector<std::uint32_t> spv;
        spv.reserve(64 + caps.size() + ext.size() + mem.size() + entry.size() + exec_mode.size() +
                    dec.size() + types.size() + globals.size() + code.size());
        spv.push_back(0x07230203u); // Magic
        spv.push_back(0x00010300u); // SPIR-V 1.3
        spv.push_back(0x00000000u); // Generator
        spv.push_back(next_id);     // Bound
        spv.push_back(0x00000000u); // Schema
        auto append = [&](const std::vector<std::uint32_t>& v) { spv.insert(spv.end(), v.begin(), v.end()); };
        append(caps); append(ext); append(mem); append(entry); append(exec_mode);
        append(dec); append(types); append(globals); append(code);
        return spv;
    }
};

// Emit NaN check on an f32 SSA value and set ssbo_flag[0] |= 1.
void emit_flag_nan_f32(SpvBuilder& b, std::uint32_t ssbo_flag, std::uint32_t p_u32_ssbo, std::uint32_t fval) {
    const auto bits = b.op(SpvBuilder::OpBitcast, b.t_u32(), {fval});
    const auto abs_bits = b.op(SpvBuilder::OpBitwiseAnd, b.t_u32(), {bits, b.c_u32(0x7FFFFFFFu)});
    const auto is_nan = b.op(SpvBuilder::OpUGreaterThan, b.t_bool(), {abs_bits, b.c_u32(0x7F800000u)});
    const auto l_nan = b.id(), l_nan_end = b.id();
    SpvBuilder::push_inst(b.code, SpvBuilder::OpSelectionMerge, {l_nan_end, 0});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {is_nan, l_nan, l_nan_end});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_nan});
    const auto fptr = b.op(SpvBuilder::OpAccessChain, p_u32_ssbo, {ssbo_flag, b.c_i32(0), b.c_i32(0)});
    b.op(SpvBuilder::OpAtomicOr, b.t_u32(), {fptr, b.c_u32(1), b.c_u32(0), b.c_u32(1)});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {l_nan_end});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_nan_end});
}

// Emit NaN check on an f64 SSA value and set ssbo_flag[0] |= 1.
void emit_flag_nan_f64(SpvBuilder& b, std::uint32_t ssbo_flag, std::uint32_t p_u32_ssbo, std::uint32_t dval) {
    const auto u2 = b.op(SpvBuilder::OpBitcast, b.t_uvec2(), {dval});
    const auto lo = b.op(SpvBuilder::OpCompositeExtract, b.t_u32(), {u2, 0});
    const auto hi = b.op(SpvBuilder::OpCompositeExtract, b.t_u32(), {u2, 1});
    const auto abs_hi = b.op(SpvBuilder::OpBitwiseAnd, b.t_u32(), {hi, b.c_u32(0x7FFFFFFFu)});
    const auto gt = b.op(SpvBuilder::OpUGreaterThan, b.t_bool(), {abs_hi, b.c_u32(0x7FF00000u)});
    const auto eq = b.op(SpvBuilder::OpIEqual, b.t_bool(), {abs_hi, b.c_u32(0x7FF00000u)});
    const auto lo_nz = b.op(SpvBuilder::OpINotEqual, b.t_bool(), {lo, b.c_u32(0)});
    const auto is_nan = b.op(SpvBuilder::OpLogicalOr, b.t_bool(),
                             {gt, b.op(SpvBuilder::OpLogicalAnd, b.t_bool(), {eq, lo_nz})});
    const auto l_nan = b.id(), l_nan_end = b.id();
    SpvBuilder::push_inst(b.code, SpvBuilder::OpSelectionMerge, {l_nan_end, 0});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {is_nan, l_nan, l_nan_end});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_nan});
    const auto fptr = b.op(SpvBuilder::OpAccessChain, p_u32_ssbo, {ssbo_flag, b.c_i32(0), b.c_i32(0)});
    b.op(SpvBuilder::OpAtomicOr, b.t_u32(), {fptr, b.c_u32(1), b.c_u32(0), b.c_u32(1)});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {l_nan_end});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_nan_end});
}

std::uint32_t emit_is_nan_f64(SpvBuilder& b, std::uint32_t dval) {
    const auto u2 = b.op(SpvBuilder::OpBitcast, b.t_uvec2(), {dval});
    const auto lo = b.op(SpvBuilder::OpCompositeExtract, b.t_u32(), {u2, 0});
    const auto hi = b.op(SpvBuilder::OpCompositeExtract, b.t_u32(), {u2, 1});
    const auto abs_hi = b.op(SpvBuilder::OpBitwiseAnd, b.t_u32(), {hi, b.c_u32(0x7FFFFFFFu)});
    const auto gt = b.op(SpvBuilder::OpUGreaterThan, b.t_bool(), {abs_hi, b.c_u32(0x7FF00000u)});
    const auto eq = b.op(SpvBuilder::OpIEqual, b.t_bool(), {abs_hi, b.c_u32(0x7FF00000u)});
    const auto lo_nz = b.op(SpvBuilder::OpINotEqual, b.t_bool(), {lo, b.c_u32(0)});
    return b.op(SpvBuilder::OpLogicalOr, b.t_bool(),
                {gt, b.op(SpvBuilder::OpLogicalAnd, b.t_bool(), {eq, lo_nz})});
}

std::uint32_t emit_is_nan_f32(SpvBuilder& b, std::uint32_t fval) {
    const auto bits = b.op(SpvBuilder::OpBitcast, b.t_u32(), {fval});
    const auto abs_bits = b.op(SpvBuilder::OpBitwiseAnd, b.t_u32(), {bits, b.c_u32(0x7FFFFFFFu)});
    return b.op(SpvBuilder::OpUGreaterThan, b.t_bool(), {abs_bits, b.c_u32(0x7F800000u)});
}

std::uint32_t emit_is_finite_f32(SpvBuilder& b, std::uint32_t fval) {
    const auto bits = b.op(SpvBuilder::OpBitcast, b.t_u32(), {fval});
    const auto abs_bits = b.op(SpvBuilder::OpBitwiseAnd, b.t_u32(), {bits, b.c_u32(0x7FFFFFFFu)});
    return b.op(SpvBuilder::OpULessThan, b.t_bool(), {abs_bits, b.c_u32(0x7F800000u)});
}

std::uint32_t emit_is_finite_f64(SpvBuilder& b, std::uint32_t dval) {
    const auto u2 = b.op(SpvBuilder::OpBitcast, b.t_uvec2(), {dval});
    const auto hi = b.op(SpvBuilder::OpCompositeExtract, b.t_u32(), {u2, 1});
    const auto abs_hi = b.op(SpvBuilder::OpBitwiseAnd, b.t_u32(), {hi, b.c_u32(0x7FFFFFFFu)});
    return b.op(SpvBuilder::OpULessThan, b.t_bool(), {abs_hi, b.c_u32(0x7FF00000u)});
}

std::uint32_t emit_map_bound_i32(SpvBuilder& b, std::uint32_t coord, std::uint32_t n,
                                 std::uint32_t nm1, std::uint32_t period, std::uint32_t pm1,
                                 std::uint32_t use_refl) {
    const auto m_clamp = b.ext_op(b.t_i32(), 45, {coord, b.c_i32(0), nm1}); // SClamp
    const auto is_neg = b.op(SpvBuilder::OpSLessThan, b.t_bool(), {coord, b.c_i32(0)});
    const auto u = b.op(SpvBuilder::OpSelect, b.t_i32(),
                        {is_neg, b.op(SpvBuilder::OpISub, b.t_i32(), {b.c_i32(-1), coord}), coord});
    const auto rem = b.op(SpvBuilder::OpSRem, b.t_i32(), {u, period});
    const auto in_n = b.op(SpvBuilder::OpSLessThan, b.t_bool(), {rem, n});
    const auto m_refl = b.op(SpvBuilder::OpSelect, b.t_i32(),
                             {in_n, rem, b.op(SpvBuilder::OpISub, b.t_i32(), {pm1, rem})});
    return b.op(SpvBuilder::OpSelect, b.t_i32(), {use_refl, m_refl, m_clamp});
}

// Load a pixel from a u32-backed SSBO (f32 bitcast, packed byte, or u32 word).
std::uint32_t emit_load_u32_ssbo(SpvBuilder& b, std::uint32_t ssbo, std::uint32_t p_u32_ssbo,
                                 std::uint32_t idx, DType dtype, bool packed_bytes) {
    if (dtype == DType::f32) {
        const auto ptr = b.op(SpvBuilder::OpAccessChain, p_u32_ssbo, {ssbo, b.c_i32(0), idx});
        const auto raw = b.op(SpvBuilder::OpLoad, b.t_u32(), {ptr});
        return b.op(SpvBuilder::OpBitcast, b.t_f32(), {raw});
    }
    std::uint32_t val = 0;
    if (packed_bytes) {
        const auto word_idx = b.op(SpvBuilder::OpShiftRightLogical, b.t_u32(), {idx, b.c_u32(2)});
        const auto ptr = b.op(SpvBuilder::OpAccessChain, p_u32_ssbo, {ssbo, b.c_i32(0), word_idx});
        const auto word = b.op(SpvBuilder::OpLoad, b.t_u32(), {ptr});
        const auto lane = b.op(SpvBuilder::OpBitwiseAnd, b.t_u32(), {idx, b.c_u32(3)});
        const auto shift = b.op(SpvBuilder::OpShiftLeftLogical, b.t_u32(), {lane, b.c_u32(3)});
        const auto shifted = b.op(SpvBuilder::OpShiftRightLogical, b.t_u32(), {word, shift});
        val = b.op(SpvBuilder::OpBitwiseAnd, b.t_u32(), {shifted, b.c_u32(0xFFu)});
    } else {
        const auto ptr = b.op(SpvBuilder::OpAccessChain, p_u32_ssbo, {ssbo, b.c_i32(0), idx});
        const auto word = b.op(SpvBuilder::OpLoad, b.t_u32(), {ptr});
        val = b.op(SpvBuilder::OpBitwiseAnd, b.t_u32(), {word, b.c_u32(0xFFu)});
    }
    if (dtype == DType::boolean) {
        const auto nz = b.op(SpvBuilder::OpINotEqual, b.t_bool(), {val, b.c_u32(0)});
        val = b.op(SpvBuilder::OpSelect, b.t_u32(), {nz, b.c_u32(1), b.c_u32(0)});
    }
    return val;
}

std::uint32_t emit_make_pc(SpvBuilder& b, std::initializer_list<std::pair<std::uint32_t, std::uint32_t>> members) {
    const auto pc_struct = b.id();
    const std::uint32_t wc = static_cast<std::uint32_t>(2u + members.size());
    b.types.push_back((wc << 16) | SpvBuilder::OpTypeStruct);
    b.types.push_back(pc_struct);
    for (auto [ty, off] : members) b.types.push_back(ty);
    SpvBuilder::push_inst(b.dec, SpvBuilder::OpDecorate, {pc_struct, 2});
    std::uint32_t idx = 0;
    for (auto [ty, off] : members) {
        (void)ty;
        SpvBuilder::push_inst(b.dec, SpvBuilder::OpMemberDecorate, {pc_struct, idx++, 35, off});
    }
    const auto pc_var = b.id();
    SpvBuilder::push_inst(b.globals, SpvBuilder::OpVariable,
                          {b.t_ptr(SpvBuilder::SC_PushConstant, pc_struct), pc_var, SpvBuilder::SC_PushConstant});
    return pc_var;
}

struct DispatchGrid {
    std::uint32_t x, y;

    // Large linear workloads span several rows of 256-thread groups. The
    // usual single-row dispatch needs no extra shader arithmetic.
    std::uint32_t linear_id(SpvBuilder& b, std::uint32_t v_gid) const {
        const auto gid = b.op(SpvBuilder::OpLoad, b.t_uvec3(), {v_gid});
        const auto col = b.op(SpvBuilder::OpCompositeExtract, b.t_u32(), {gid, 0});
        if (y == 1) return col;
        const auto row = b.op(SpvBuilder::OpCompositeExtract, b.t_u32(), {gid, 1});
        const auto base = b.op(SpvBuilder::OpIMul, b.t_u32(), {row, b.c_u32(x * 256u)});
        return b.op(SpvBuilder::OpIAdd, b.t_u32(), {base, col});
    }
};

std::uint32_t emit_greater(SpvBuilder& b, std::uint32_t value, DType type, double threshold) {
    constexpr float inf = std::numeric_limits<float>::infinity();
    if (std::isnan(threshold) || threshold == inf) return b.c_b(false);
    if (type == DType::f64)
        return b.op(SpvBuilder::OpFOrdGreaterThan, b.t_bool(), {value, b.c_f64(threshold)});
    if (type != DType::f32) {
        if (threshold < 0.0) return b.c_b(true);
        if (threshold >= (type == DType::boolean ? 1.0 : 255.0)) return b.c_b(false);
        return b.op(SpvBuilder::OpUGreaterThan, b.t_bool(),
                    {value, b.c_u32(static_cast<std::uint32_t>(threshold))});
    }

    // x > threshold iff x > the greatest binary32 value <= threshold.
    // Compare IEEE magnitudes to preserve subnormals even on FTZ devices.
    constexpr double max_f32 = std::numeric_limits<float>::max();
    float cut = threshold < -max_f32 ? -inf : static_cast<float>(std::min(threshold, max_f32));
    if (cut > threshold) cut = std::nextafter(cut, -inf);
    const auto limit = b.c_u32(std::bit_cast<std::uint32_t>(std::abs(cut)));
    const auto bits = b.op(SpvBuilder::OpBitcast, b.t_u32(), {value});
    const auto positive = b.op(SpvBuilder::OpULessThan, b.t_bool(), {bits, b.c_u32(0x7f800001u)}); // +0 through +inf
    if (threshold < 0.0) {
        const auto magnitude = b.op(SpvBuilder::OpBitwiseAnd, b.t_u32(), {bits, b.c_u32(0x7fffffffu)});
        const auto nearer_zero = b.op(SpvBuilder::OpULessThan, b.t_bool(), {magnitude, limit});
        return b.op(SpvBuilder::OpLogicalOr, b.t_bool(), {positive, nearer_zero});
    }
    const auto above = b.op(SpvBuilder::OpUGreaterThan, b.t_bool(), {bits, limit});
    return b.op(SpvBuilder::OpLogicalAnd, b.t_bool(), {positive, above});
}

// Emit a pointwise SPIR-V 1.3 shader supporting u8/f32/f64/boolean input,
// an inline chain of pointwise transforms, NaN detection, and workgroup mask packing.
std::vector<std::uint32_t> emit_pointwise_spv(DType in_dtype, DType out_dtype,
                                              std::span<const Transform> ops, bool pack_mask,
                                              bool packed_bytes_in, DispatchGrid grid) {
    const bool use_f64 = (in_dtype == DType::f64 || out_dtype == DType::f64);
    SpvBuilder b;
    const auto main_fn = b.id();
    const auto v_gid = b.make_builtin(28); // GlobalInvocationId
    const auto v_lid = b.make_builtin(27); // LocalInvocationId
    const auto ssbo_src = (in_dtype == DType::f64)
        ? b.make_ssbo(0, b.t_f64(), true, 8)
        : b.make_ssbo(0, b.t_u32(), true, 4);
    const auto ssbo_dst = b.make_ssbo(1, b.t_u32(), false);
    const auto ssbo_flag = b.make_ssbo(2, b.t_u32(), false);

    // Push constant: { uint pixels }
    const auto pc_var = emit_make_pc(b, {{b.t_u32(), 0}});

    // Shared memory s_bits[256] (workgroup mask packing decoupled from hardware warp width)
    const auto wg_arr_ty = b.t_array(b.t_u32(), b.c_u32(256));
    const auto s_bits = b.id();
    SpvBuilder::push_inst(b.globals, SpvBuilder::OpVariable, {b.t_ptr(SpvBuilder::SC_Workgroup, wg_arr_ty), s_bits, SpvBuilder::SC_Workgroup});

    b.init_header(256, 1, 1, main_fn, {v_gid, v_lid}, use_f64);

    const auto p_u32_ssbo = b.t_ptr(SpvBuilder::SC_StorageBuffer, b.t_u32());
    const auto p_f64_ssbo = use_f64 ? b.t_ptr(SpvBuilder::SC_StorageBuffer, b.t_f64()) : 0u;
    const auto p_u32_pc = b.t_ptr(SpvBuilder::SC_PushConstant, b.t_u32());
    const auto p_u32_wg = b.t_ptr(SpvBuilder::SC_Workgroup, b.t_u32());
    const auto p_f32_fn = b.t_ptr(SpvBuilder::SC_Function, b.t_f32());
    const auto p_u32_fn = b.t_ptr(SpvBuilder::SC_Function, b.t_u32());

    SpvBuilder::push_inst(b.code, SpvBuilder::OpFunction, {b.t_void(), main_fn, 0, b.t_fn_void()});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {b.id()});
    const auto var_fval = b.op(SpvBuilder::OpVariable, p_f32_fn, {SpvBuilder::SC_Function});
    const auto var_uval = b.op(SpvBuilder::OpVariable, p_u32_fn, {SpvBuilder::SC_Function});
    const auto var_k = b.op(SpvBuilder::OpVariable, p_u32_fn, {SpvBuilder::SC_Function});
    const auto var_acc = b.op(SpvBuilder::OpVariable, p_u32_fn, {SpvBuilder::SC_Function});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_fval, b.c_f32(0.0f)});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_uval, b.c_u32(0)});

    const auto i = grid.linear_id(b, v_gid);
    const auto lid_vec = b.op(SpvBuilder::OpLoad, b.t_uvec3(), {v_lid});
    const auto lid = b.op(SpvBuilder::OpCompositeExtract, b.t_u32(), {lid_vec, 0});

    const auto pc_ptr = b.op(SpvBuilder::OpAccessChain, p_u32_pc, {pc_var, b.c_i32(0)});
    const auto pixels = b.op(SpvBuilder::OpLoad, b.t_u32(), {pc_ptr});
    const auto valid = b.op(SpvBuilder::OpULessThan, b.t_bool(), {i, pixels});

    const auto lbl_then = b.id(), lbl_merge = b.id();
    SpvBuilder::push_inst(b.code, SpvBuilder::OpSelectionMerge, {lbl_merge, 0});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {valid, lbl_then, lbl_merge});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lbl_then});

    DType cur = in_dtype;
    std::uint32_t cur_val = 0;
    if (in_dtype == DType::f64) {
        const auto ptr = b.op(SpvBuilder::OpAccessChain, p_f64_ssbo, {ssbo_src, b.c_i32(0), i});
        cur_val = b.op(SpvBuilder::OpLoad, b.t_f64(), {ptr});
    } else {
        cur_val = emit_load_u32_ssbo(b, ssbo_src, p_u32_ssbo, i, in_dtype, packed_bytes_in);
    }

    for (const auto& t : ops) {
        switch (t.op) {
        case Op::cast_f32:
            if (cur == DType::u8) {
                cur_val = b.op(SpvBuilder::OpConvertUToF, b.t_f32(), {cur_val});
                cur = DType::f32;
            } else if (cur == DType::f64) {
                cur_val = b.op(SpvBuilder::OpFConvert, b.t_f32(), {cur_val});
                cur = DType::f32;
            }
            break;
        case Op::scale:
            cur_val = b.op(SpvBuilder::OpFMul, b.t_f32(), {cur_val, b.c_f32(static_cast<float>(t.parameter))});
            break;
        case Op::add:
            cur_val = b.op(SpvBuilder::OpFAdd, b.t_f32(), {cur_val, b.c_f32(static_cast<float>(t.parameter))});
            break;
        case Op::clamp:
            cur_val = b.ext_op(b.t_f32(), 43, {cur_val, b.c_f32(0.0f), b.c_f32(1.0f)}); // FClamp
            break;
        case Op::invert:
            if (cur == DType::u8) {
                cur_val = b.op(SpvBuilder::OpISub, b.t_u32(), {b.c_u32(255), cur_val});
            } else if (cur == DType::boolean) {
                const auto is_z = b.op(SpvBuilder::OpIEqual, b.t_bool(), {cur_val, b.c_u32(0)});
                cur_val = b.op(SpvBuilder::OpSelect, b.t_u32(), {is_z, b.c_u32(1), b.c_u32(0)});
            } else {
                cur_val = b.op(SpvBuilder::OpFSub, b.t_f32(), {b.c_f32(1.0f), cur_val});
            }
            break;
        case Op::greater: {
            const auto cmp = emit_greater(b, cur_val, cur, t.parameter);
            cur_val = b.op(SpvBuilder::OpSelect, b.t_u32(), {cmp, b.c_u32(1), b.c_u32(0)});
            cur = DType::boolean;
            break;
        }
        case Op::gaussian:
            // Zero-radius u8->f32 normalization or f32 identity
            if (cur == DType::u8) {
                cur_val = b.op(SpvBuilder::OpConvertUToF, b.t_f32(), {cur_val});
                cur_val = b.op(SpvBuilder::OpFMul, b.t_f32(), {cur_val, b.c_f32(1.0f / 255.0f)});
                cur = DType::f32;
            }
            break;
        default: break;
        }
    }

    if (out_dtype == DType::f32) {
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_fval, cur_val});
        emit_flag_nan_f32(b, ssbo_flag, p_u32_ssbo, cur_val);
        const auto bits = b.op(SpvBuilder::OpBitcast, b.t_u32(), {cur_val});
        const auto dptr = b.op(SpvBuilder::OpAccessChain, p_u32_ssbo, {ssbo_dst, b.c_i32(0), i});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {dptr, bits});
    } else {
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_uval, cur_val});
        if (!pack_mask) {
            const auto dptr = b.op(SpvBuilder::OpAccessChain, p_u32_ssbo, {ssbo_dst, b.c_i32(0), i});
            SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {dptr, cur_val});
        }
    }

    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lbl_merge});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lbl_merge});

    if (out_dtype == DType::boolean && pack_mask) {
        const auto uv = b.op(SpvBuilder::OpLoad, b.t_u32(), {var_uval});
        const auto nz = b.op(SpvBuilder::OpINotEqual, b.t_bool(), {uv, b.c_u32(0)});
        const auto active = b.op(SpvBuilder::OpLogicalAnd, b.t_bool(), {valid, nz});
        const auto bit_pos = b.op(SpvBuilder::OpBitwiseAnd, b.t_u32(), {lid, b.c_u32(31)});
        const auto shifted_bit = b.op(SpvBuilder::OpShiftLeftLogical, b.t_u32(), {b.c_u32(1), bit_pos});
        const auto masked_bit = b.op(SpvBuilder::OpSelect, b.t_u32(), {active, shifted_bit, b.c_u32(0)});
        const auto sptr = b.op(SpvBuilder::OpAccessChain, p_u32_wg, {s_bits, lid});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {sptr, masked_bit});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpControlBarrier, {b.c_u32(2), b.c_u32(2), b.c_u32(0x108)});

        const auto wgid = b.op(SpvBuilder::OpShiftRightLogical, b.t_u32(), {i, b.c_u32(8)});
        auto is_packer = b.op(SpvBuilder::OpULessThan, b.t_bool(), {lid, b.c_u32(8)});
        if (grid.y > 1) {
            // Entire padding groups participate in the barrier but own no words.
            const auto first = b.op(SpvBuilder::OpISub, b.t_u32(), {i, lid});
            const auto in_range = b.op(SpvBuilder::OpULessThan, b.t_bool(), {first, pixels});
            is_packer = b.op(SpvBuilder::OpLogicalAnd, b.t_bool(), {is_packer, in_range});
        }
        const auto l_pack = b.id(), l_pack_end = b.id();
        SpvBuilder::push_inst(b.code, SpvBuilder::OpSelectionMerge, {l_pack_end, 0});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {is_packer, l_pack, l_pack_end});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_pack});

        const auto base_k = b.op(SpvBuilder::OpShiftLeftLogical, b.t_u32(), {lid, b.c_u32(5)});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_k, b.c_u32(0)});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_acc, b.c_u32(0)});
        const auto l_hdr = b.id(), l_body = b.id(), l_cont = b.id(), l_loop_end = b.id();
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {l_hdr});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_hdr});
        const auto k_val = b.op(SpvBuilder::OpLoad, b.t_u32(), {var_k});
        const auto k_cond = b.op(SpvBuilder::OpULessThan, b.t_bool(), {k_val, b.c_u32(32)});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLoopMerge, {l_loop_end, l_cont, 0});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {k_cond, l_body, l_loop_end});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_body});
        const auto idx_k = b.op(SpvBuilder::OpIAdd, b.t_u32(), {base_k, k_val});
        const auto sk_ptr = b.op(SpvBuilder::OpAccessChain, p_u32_wg, {s_bits, idx_k});
        const auto sk = b.op(SpvBuilder::OpLoad, b.t_u32(), {sk_ptr});
        const auto old_acc = b.op(SpvBuilder::OpLoad, b.t_u32(), {var_acc});
        const auto new_acc = b.op(SpvBuilder::OpBitwiseOr, b.t_u32(), {old_acc, sk});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_acc, new_acc});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {l_cont});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_cont});
        const auto next_k = b.op(SpvBuilder::OpIAdd, b.t_u32(), {k_val, b.c_u32(1)});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_k, next_k});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {l_hdr});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_loop_end});

        const auto wg8 = b.op(SpvBuilder::OpIMul, b.t_u32(), {wgid, b.c_u32(8)});
        const auto out_w = b.op(SpvBuilder::OpIAdd, b.t_u32(), {wg8, lid});
        const auto final_w = b.op(SpvBuilder::OpLoad, b.t_u32(), {var_acc});
        const auto dptr = b.op(SpvBuilder::OpAccessChain, p_u32_ssbo, {ssbo_dst, b.c_i32(0), out_w});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {dptr, final_w});

        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {l_pack_end});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_pack_end});
    }

    SpvBuilder::push_inst(b.code, SpvBuilder::OpReturn, {});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpFunctionEnd, {});
    return b.finish();
}

// Emit a SPIR-V 1.3 f32 rgb2gray shader.
std::vector<std::uint32_t> emit_rgb2gray_f32_spv(DispatchGrid grid) {
    SpvBuilder b;
    const auto main_fn = b.id();
    const auto v_gid = b.make_builtin(28);
    const auto ssbo_src = b.make_ssbo(0, b.t_f32(), true);
    const auto ssbo_dst = b.make_ssbo(1, b.t_f32(), false);
    const auto ssbo_flag = b.make_ssbo(2, b.t_u32(), false);

    const auto pc_struct = b.id();
    SpvBuilder::push_inst(b.types, SpvBuilder::OpTypeStruct, {pc_struct, b.t_u32()});
    SpvBuilder::push_inst(b.dec, SpvBuilder::OpDecorate, {pc_struct, 2});
    SpvBuilder::push_inst(b.dec, SpvBuilder::OpMemberDecorate, {pc_struct, 0, 35, 0});
    const auto pc_var = b.id();
    SpvBuilder::push_inst(b.globals, SpvBuilder::OpVariable, {b.t_ptr(SpvBuilder::SC_PushConstant, pc_struct), pc_var, SpvBuilder::SC_PushConstant});

    b.init_header(256, 1, 1, main_fn, {v_gid});

    const auto p_f32_ssbo = b.t_ptr(SpvBuilder::SC_StorageBuffer, b.t_f32());
    const auto p_u32_ssbo = b.t_ptr(SpvBuilder::SC_StorageBuffer, b.t_u32());
    const auto p_u32_pc = b.t_ptr(SpvBuilder::SC_PushConstant, b.t_u32());

    SpvBuilder::push_inst(b.code, SpvBuilder::OpFunction, {b.t_void(), main_fn, 0, b.t_fn_void()});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {b.id()});

    const auto i = grid.linear_id(b, v_gid);
    const auto pc_ptr = b.op(SpvBuilder::OpAccessChain, p_u32_pc, {pc_var, b.c_i32(0)});
    const auto pixels = b.op(SpvBuilder::OpLoad, b.t_u32(), {pc_ptr});
    const auto valid = b.op(SpvBuilder::OpULessThan, b.t_bool(), {i, pixels});

    const auto l_then = b.id(), l_end = b.id();
    SpvBuilder::push_inst(b.code, SpvBuilder::OpSelectionMerge, {l_end, 0});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {valid, l_then, l_end});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_then});

    const auto b3 = b.op(SpvBuilder::OpIMul, b.t_u32(), {i, b.c_u32(3)});
    const auto r = b.op(SpvBuilder::OpLoad, b.t_f32(), {b.op(SpvBuilder::OpAccessChain, p_f32_ssbo, {ssbo_src, b.c_i32(0), b3})});
    const auto g = b.op(SpvBuilder::OpLoad, b.t_f32(), {b.op(SpvBuilder::OpAccessChain, p_f32_ssbo, {ssbo_src, b.c_i32(0), b.op(SpvBuilder::OpIAdd, b.t_u32(), {b3, b.c_u32(1)})})});
    const auto bl = b.op(SpvBuilder::OpLoad, b.t_f32(), {b.op(SpvBuilder::OpAccessChain, p_f32_ssbo, {ssbo_src, b.c_i32(0), b.op(SpvBuilder::OpIAdd, b.t_u32(), {b3, b.c_u32(2)})})});
    const auto wr = b.op(SpvBuilder::OpFMul, b.t_f32(), {r, b.c_f32(static_cast<float>(0.2125))});
    const auto wg = b.op(SpvBuilder::OpFMul, b.t_f32(), {g, b.c_f32(static_cast<float>(0.7154))});
    const auto wb = b.op(SpvBuilder::OpFMul, b.t_f32(), {bl, b.c_f32(static_cast<float>(0.0721))});
    const auto sum = b.op(SpvBuilder::OpFAdd, b.t_f32(), {b.op(SpvBuilder::OpFAdd, b.t_f32(), {wr, wg}), wb});

    const auto sum_bits = b.op(SpvBuilder::OpBitcast, b.t_u32(), {sum});
    const auto is_nan = b.op(SpvBuilder::OpUGreaterThan, b.t_bool(),
                             {b.op(SpvBuilder::OpBitwiseAnd, b.t_u32(), {sum_bits, b.c_u32(0x7FFFFFFFu)}),
                              b.c_u32(0x7F800000u)});
    const auto l_nan = b.id(), l_nan_end = b.id();
    SpvBuilder::push_inst(b.code, SpvBuilder::OpSelectionMerge, {l_nan_end, 0});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {is_nan, l_nan, l_nan_end});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_nan});
    const auto fptr = b.op(SpvBuilder::OpAccessChain, p_u32_ssbo, {ssbo_flag, b.c_i32(0), b.c_i32(0)});
    b.op(SpvBuilder::OpAtomicOr, b.t_u32(), {fptr, b.c_u32(1), b.c_u32(0), b.c_u32(1)});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {l_nan_end});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_nan_end});

    const auto dptr = b.op(SpvBuilder::OpAccessChain, p_f32_ssbo, {ssbo_dst, b.c_i32(0), i});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {dptr, sum});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {l_end});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_end});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpReturn, {});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpFunctionEnd, {});
    return b.finish();
}

// Emit a SPIR-V 1.3 2D gradient (Sobel/Prewitt/Scharr) f32 shader.
std::vector<std::uint32_t> emit_gradient_2d_f32_spv() {
    SpvBuilder b;
    const auto main_fn = b.id();
    const auto v_gid = b.make_builtin(28);
    const auto ssbo_src = b.make_ssbo(0, b.t_f32(), true);
    const auto ssbo_dst = b.make_ssbo(1, b.t_f32(), false);
    const auto ssbo_flag = b.make_ssbo(2, b.t_u32(), false);

    // Push constant: { int h, int w, float smooth_a, float smooth_b }
    const auto pc_struct = b.id();
    SpvBuilder::push_inst(b.types, SpvBuilder::OpTypeStruct, {pc_struct, b.t_i32(), b.t_i32(), b.t_f32(), b.t_f32()});
    SpvBuilder::push_inst(b.dec, SpvBuilder::OpDecorate, {pc_struct, 2});
    SpvBuilder::push_inst(b.dec, SpvBuilder::OpMemberDecorate, {pc_struct, 0, 35, 0});
    SpvBuilder::push_inst(b.dec, SpvBuilder::OpMemberDecorate, {pc_struct, 1, 35, 4});
    SpvBuilder::push_inst(b.dec, SpvBuilder::OpMemberDecorate, {pc_struct, 2, 35, 8});
    SpvBuilder::push_inst(b.dec, SpvBuilder::OpMemberDecorate, {pc_struct, 3, 35, 12});
    const auto pc_var = b.id();
    SpvBuilder::push_inst(b.globals, SpvBuilder::OpVariable, {b.t_ptr(SpvBuilder::SC_PushConstant, pc_struct), pc_var, SpvBuilder::SC_PushConstant});

    b.init_header(16, 16, 1, main_fn, {v_gid});

    const auto p_f32_ssbo = b.t_ptr(SpvBuilder::SC_StorageBuffer, b.t_f32());
    const auto p_u32_ssbo = b.t_ptr(SpvBuilder::SC_StorageBuffer, b.t_u32());
    const auto p_i32_pc = b.t_ptr(SpvBuilder::SC_PushConstant, b.t_i32());
    const auto p_f32_pc = b.t_ptr(SpvBuilder::SC_PushConstant, b.t_f32());

    SpvBuilder::push_inst(b.code, SpvBuilder::OpFunction, {b.t_void(), main_fn, 0, b.t_fn_void()});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {b.id()});

    const auto gid = b.op(SpvBuilder::OpLoad, b.t_uvec3(), {v_gid});
    const auto x = b.op(SpvBuilder::OpBitcast, b.t_i32(), {b.op(SpvBuilder::OpCompositeExtract, b.t_u32(), {gid, 0})});
    const auto y = b.op(SpvBuilder::OpBitcast, b.t_i32(), {b.op(SpvBuilder::OpCompositeExtract, b.t_u32(), {gid, 1})});
    const auto h = b.op(SpvBuilder::OpLoad, b.t_i32(), {b.op(SpvBuilder::OpAccessChain, p_i32_pc, {pc_var, b.c_i32(0)})});
    const auto w = b.op(SpvBuilder::OpLoad, b.t_i32(), {b.op(SpvBuilder::OpAccessChain, p_i32_pc, {pc_var, b.c_i32(1)})});
    const auto sa = b.op(SpvBuilder::OpLoad, b.t_f32(), {b.op(SpvBuilder::OpAccessChain, p_f32_pc, {pc_var, b.c_i32(2)})});
    const auto sb = b.op(SpvBuilder::OpLoad, b.t_f32(), {b.op(SpvBuilder::OpAccessChain, p_f32_pc, {pc_var, b.c_i32(3)})});

    const auto vx = b.op(SpvBuilder::OpSLessThan, b.t_bool(), {x, w});
    const auto vy = b.op(SpvBuilder::OpSLessThan, b.t_bool(), {y, h});
    const auto valid = b.op(SpvBuilder::OpLogicalAnd, b.t_bool(), {vx, vy});

    const auto l_then = b.id(), l_end = b.id();
    SpvBuilder::push_inst(b.code, SpvBuilder::OpSelectionMerge, {l_end, 0});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {valid, l_then, l_end});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_then});

    const auto wm1 = b.op(SpvBuilder::OpISub, b.t_i32(), {w, b.c_i32(1)});
    const auto hm1 = b.op(SpvBuilder::OpISub, b.t_i32(), {h, b.c_i32(1)});
    const auto xm = b.ext_op(b.t_i32(), 45, {b.op(SpvBuilder::OpISub, b.t_i32(), {x, b.c_i32(1)}), b.c_i32(0), wm1}); // SClamp
    const auto xp = b.ext_op(b.t_i32(), 45, {b.op(SpvBuilder::OpIAdd, b.t_i32(), {x, b.c_i32(1)}), b.c_i32(0), wm1});
    const auto ym = b.ext_op(b.t_i32(), 45, {b.op(SpvBuilder::OpISub, b.t_i32(), {y, b.c_i32(1)}), b.c_i32(0), hm1});
    const auto yp = b.ext_op(b.t_i32(), 45, {b.op(SpvBuilder::OpIAdd, b.t_i32(), {y, b.c_i32(1)}), b.c_i32(0), hm1});

    auto sample = [&](std::uint32_t yy, std::uint32_t xx) {
        const auto row = b.op(SpvBuilder::OpIMul, b.t_i32(), {yy, w});
        const auto idx = b.op(SpvBuilder::OpIAdd, b.t_i32(), {row, xx});
        return b.op(SpvBuilder::OpLoad, b.t_f32(), {b.op(SpvBuilder::OpAccessChain, p_f32_ssbo, {ssbo_src, b.c_i32(0), idx})});
    };
    const auto tl = sample(ym, xm), tc = sample(ym, x), tr = sample(ym, xp);
    const auto ml = sample(y, xm), mr = sample(y, xp);
    const auto bl = sample(yp, xm), bc = sample(yp, x), br = sample(yp, xp);

    const auto dx0 = b.op(SpvBuilder::OpFMul, b.t_f32(), {b.op(SpvBuilder::OpFSub, b.t_f32(), {tr, tl}), sa});
    const auto dx1 = b.op(SpvBuilder::OpFMul, b.t_f32(), {b.op(SpvBuilder::OpFSub, b.t_f32(), {mr, ml}), sb});
    const auto dx2 = b.op(SpvBuilder::OpFMul, b.t_f32(), {b.op(SpvBuilder::OpFSub, b.t_f32(), {br, bl}), sa});
    const auto dx = b.op(SpvBuilder::OpFAdd, b.t_f32(), {b.op(SpvBuilder::OpFAdd, b.t_f32(), {dx0, dx1}), dx2});

    const auto dy0 = b.op(SpvBuilder::OpFMul, b.t_f32(), {b.op(SpvBuilder::OpFSub, b.t_f32(), {bl, tl}), sa});
    const auto dy1 = b.op(SpvBuilder::OpFMul, b.t_f32(), {b.op(SpvBuilder::OpFSub, b.t_f32(), {bc, tc}), sb});
    const auto dy2 = b.op(SpvBuilder::OpFMul, b.t_f32(), {b.op(SpvBuilder::OpFSub, b.t_f32(), {br, tr}), sa});
    const auto dy = b.op(SpvBuilder::OpFAdd, b.t_f32(), {b.op(SpvBuilder::OpFAdd, b.t_f32(), {dy0, dy1}), dy2});

    const auto sq = b.op(SpvBuilder::OpFAdd, b.t_f32(),
                         {b.op(SpvBuilder::OpFMul, b.t_f32(), {dx, dx}),
                          b.op(SpvBuilder::OpFMul, b.t_f32(), {dy, dy})});
    const auto mag = b.op(SpvBuilder::OpFDiv, b.t_f32(),
                          {b.ext_op(b.t_f32(), 31, {sq}), b.c_f32(1.4142135623730951f)}); // Sqrt

    const auto mag_bits = b.op(SpvBuilder::OpBitcast, b.t_u32(), {mag});
    const auto is_nan = b.op(SpvBuilder::OpUGreaterThan, b.t_bool(),
                             {b.op(SpvBuilder::OpBitwiseAnd, b.t_u32(), {mag_bits, b.c_u32(0x7FFFFFFFu)}),
                              b.c_u32(0x7F800000u)});
    const auto l_nan = b.id(), l_nan_end = b.id();
    SpvBuilder::push_inst(b.code, SpvBuilder::OpSelectionMerge, {l_nan_end, 0});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {is_nan, l_nan, l_nan_end});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_nan});
    const auto fptr = b.op(SpvBuilder::OpAccessChain, p_u32_ssbo, {ssbo_flag, b.c_i32(0), b.c_i32(0)});
    b.op(SpvBuilder::OpAtomicOr, b.t_u32(), {fptr, b.c_u32(1), b.c_u32(0), b.c_u32(1)});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {l_nan_end});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_nan_end});

    const auto out_idx = b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {y, w}), x});
    const auto dptr = b.op(SpvBuilder::OpAccessChain, p_f32_ssbo, {ssbo_dst, b.c_i32(0), out_idx});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {dptr, mag});

    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {l_end});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_end});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpReturn, {});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpFunctionEnd, {});
    return b.finish();
}

// Emit a SPIR-V 1.3 1D separable fast Gaussian f32 shader (axis=0 vertical or axis=1 horizontal).
std::vector<std::uint32_t> emit_gaussian_1d_f32_spv() {
    SpvBuilder b;
    const auto main_fn = b.id();
    const auto v_gid = b.make_builtin(28);
    const auto ssbo_src = b.make_ssbo(0, b.t_f32(), true);
    const auto ssbo_dst = b.make_ssbo(1, b.t_f32(), false);
    const auto ssbo_w = b.make_ssbo(2, b.t_f32(), true);
    const auto ssbo_flag = b.make_ssbo(3, b.t_u32(), false);

    // Push constant: { int h, int w, int axis, int radius, int reflect }
    const auto pc_struct = b.id();
    SpvBuilder::push_inst(b.types, SpvBuilder::OpTypeStruct, {pc_struct, b.t_i32(), b.t_i32(), b.t_i32(), b.t_i32(), b.t_i32()});
    SpvBuilder::push_inst(b.dec, SpvBuilder::OpDecorate, {pc_struct, 2});
    for (std::uint32_t m = 0; m < 5; ++m)
        SpvBuilder::push_inst(b.dec, SpvBuilder::OpMemberDecorate, {pc_struct, m, 35, m * 4});
    const auto pc_var = b.id();
    SpvBuilder::push_inst(b.globals, SpvBuilder::OpVariable, {b.t_ptr(SpvBuilder::SC_PushConstant, pc_struct), pc_var, SpvBuilder::SC_PushConstant});

    b.init_header(16, 16, 1, main_fn, {v_gid});

    const auto p_f32_ssbo = b.t_ptr(SpvBuilder::SC_StorageBuffer, b.t_f32());
    const auto p_u32_ssbo = b.t_ptr(SpvBuilder::SC_StorageBuffer, b.t_u32());
    const auto p_i32_pc = b.t_ptr(SpvBuilder::SC_PushConstant, b.t_i32());
    const auto p_f32_fn = b.t_ptr(SpvBuilder::SC_Function, b.t_f32());
    const auto p_i32_fn = b.t_ptr(SpvBuilder::SC_Function, b.t_i32());

    SpvBuilder::push_inst(b.code, SpvBuilder::OpFunction, {b.t_void(), main_fn, 0, b.t_fn_void()});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {b.id()});
    const auto var_k = b.op(SpvBuilder::OpVariable, p_i32_fn, {SpvBuilder::SC_Function});
    const auto var_sum = b.op(SpvBuilder::OpVariable, p_f32_fn, {SpvBuilder::SC_Function});

    const auto gid = b.op(SpvBuilder::OpLoad, b.t_uvec3(), {v_gid});
    const auto x = b.op(SpvBuilder::OpBitcast, b.t_i32(), {b.op(SpvBuilder::OpCompositeExtract, b.t_u32(), {gid, 0})});
    const auto y = b.op(SpvBuilder::OpBitcast, b.t_i32(), {b.op(SpvBuilder::OpCompositeExtract, b.t_u32(), {gid, 1})});
    const auto h = b.op(SpvBuilder::OpLoad, b.t_i32(), {b.op(SpvBuilder::OpAccessChain, p_i32_pc, {pc_var, b.c_i32(0)})});
    const auto w = b.op(SpvBuilder::OpLoad, b.t_i32(), {b.op(SpvBuilder::OpAccessChain, p_i32_pc, {pc_var, b.c_i32(1)})});
    const auto axis = b.op(SpvBuilder::OpLoad, b.t_i32(), {b.op(SpvBuilder::OpAccessChain, p_i32_pc, {pc_var, b.c_i32(2)})});
    const auto radius = b.op(SpvBuilder::OpLoad, b.t_i32(), {b.op(SpvBuilder::OpAccessChain, p_i32_pc, {pc_var, b.c_i32(3)})});
    const auto refl = b.op(SpvBuilder::OpLoad, b.t_i32(), {b.op(SpvBuilder::OpAccessChain, p_i32_pc, {pc_var, b.c_i32(4)})});

    const auto valid = b.op(SpvBuilder::OpLogicalAnd, b.t_bool(),
                            {b.op(SpvBuilder::OpSLessThan, b.t_bool(), {x, w}),
                             b.op(SpvBuilder::OpSLessThan, b.t_bool(), {y, h})});
    const auto l_then = b.id(), l_end = b.id();
    SpvBuilder::push_inst(b.code, SpvBuilder::OpSelectionMerge, {l_end, 0});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {valid, l_then, l_end});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_then});

    const auto is_ax0 = b.op(SpvBuilder::OpIEqual, b.t_bool(), {axis, b.c_i32(0)});
    const auto n = b.op(SpvBuilder::OpSelect, b.t_i32(), {is_ax0, h, w});
    const auto pos = b.op(SpvBuilder::OpSelect, b.t_i32(), {is_ax0, y, x});
    const auto stride = b.op(SpvBuilder::OpSelect, b.t_i32(), {is_ax0, w, b.c_i32(1)});
    const auto base = b.op(SpvBuilder::OpSelect, b.t_i32(), {is_ax0, x, b.op(SpvBuilder::OpIMul, b.t_i32(), {y, w})});
    const auto period = b.op(SpvBuilder::OpIMul, b.t_i32(), {n, b.c_i32(2)});
    const auto nm1 = b.op(SpvBuilder::OpISub, b.t_i32(), {n, b.c_i32(1)});
    const auto pm1 = b.op(SpvBuilder::OpISub, b.t_i32(), {period, b.c_i32(1)});
    const auto use_refl = b.op(SpvBuilder::OpINotEqual, b.t_bool(), {refl, b.c_i32(0)});

    auto map_bound = [&](std::uint32_t coord) {
        const auto m_clamp = b.ext_op(b.t_i32(), 45, {coord, b.c_i32(0), nm1}); // SClamp
        const auto is_neg = b.op(SpvBuilder::OpSLessThan, b.t_bool(), {coord, b.c_i32(0)});
        const auto u = b.op(SpvBuilder::OpSelect, b.t_i32(),
                            {is_neg, b.op(SpvBuilder::OpISub, b.t_i32(), {b.c_i32(-1), coord}), coord});
        const auto rem = b.op(SpvBuilder::OpSRem, b.t_i32(), {u, period});
        const auto in_n = b.op(SpvBuilder::OpSLessThan, b.t_bool(), {rem, n});
        const auto m_refl = b.op(SpvBuilder::OpSelect, b.t_i32(),
                                 {in_n, rem, b.op(SpvBuilder::OpISub, b.t_i32(), {pm1, rem})});
        return b.op(SpvBuilder::OpSelect, b.t_i32(), {use_refl, m_refl, m_clamp});
    };

    const auto center_idx = b.op(SpvBuilder::OpIAdd, b.t_i32(), {base, b.op(SpvBuilder::OpIMul, b.t_i32(), {pos, stride})});
    const auto center_v = b.op(SpvBuilder::OpLoad, b.t_f32(), {b.op(SpvBuilder::OpAccessChain, p_f32_ssbo, {ssbo_src, b.c_i32(0), center_idx})});
    const auto w0 = b.op(SpvBuilder::OpLoad, b.t_f32(), {b.op(SpvBuilder::OpAccessChain, p_f32_ssbo, {ssbo_w, b.c_i32(0), b.c_i32(0)})});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_sum, b.op(SpvBuilder::OpFMul, b.t_f32(), {center_v, w0})});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_k, b.c_i32(1)});

    const auto l_hdr = b.id(), l_body = b.id(), l_cont = b.id(), l_loop_end = b.id();
    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {l_hdr});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_hdr});
    const auto k = b.op(SpvBuilder::OpLoad, b.t_i32(), {var_k});
    const auto k_cond = b.op(SpvBuilder::OpSLessThanEqual, b.t_bool(), {k, radius});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLoopMerge, {l_loop_end, l_cont, 0});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {k_cond, l_body, l_loop_end});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_body});

    const auto i0 = map_bound(b.op(SpvBuilder::OpISub, b.t_i32(), {pos, k}));
    const auto i1 = map_bound(b.op(SpvBuilder::OpIAdd, b.t_i32(), {pos, k}));
    const auto v0 = b.op(SpvBuilder::OpLoad, b.t_f32(), {b.op(SpvBuilder::OpAccessChain, p_f32_ssbo, {ssbo_src, b.c_i32(0), b.op(SpvBuilder::OpIAdd, b.t_i32(), {base, b.op(SpvBuilder::OpIMul, b.t_i32(), {i0, stride})})})});
    const auto v1 = b.op(SpvBuilder::OpLoad, b.t_f32(), {b.op(SpvBuilder::OpAccessChain, p_f32_ssbo, {ssbo_src, b.c_i32(0), b.op(SpvBuilder::OpIAdd, b.t_i32(), {base, b.op(SpvBuilder::OpIMul, b.t_i32(), {i1, stride})})})});
    const auto wk = b.op(SpvBuilder::OpLoad, b.t_f32(), {b.op(SpvBuilder::OpAccessChain, p_f32_ssbo, {ssbo_w, b.c_i32(0), k})});
    const auto term = b.op(SpvBuilder::OpFAdd, b.t_f32(),
                           {b.op(SpvBuilder::OpFMul, b.t_f32(), {v0, wk}),
                            b.op(SpvBuilder::OpFMul, b.t_f32(), {v1, wk})});
    const auto cur_s = b.op(SpvBuilder::OpLoad, b.t_f32(), {var_sum});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_sum, b.op(SpvBuilder::OpFAdd, b.t_f32(), {cur_s, term})});

    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {l_cont});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_cont});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_k, b.op(SpvBuilder::OpIAdd, b.t_i32(), {k, b.c_i32(1)})});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {l_hdr});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_loop_end});

    const auto final_s = b.op(SpvBuilder::OpLoad, b.t_f32(), {var_sum});
    const auto final_bits = b.op(SpvBuilder::OpBitcast, b.t_u32(), {final_s});
    const auto is_nan = b.op(SpvBuilder::OpUGreaterThan, b.t_bool(),
                             {b.op(SpvBuilder::OpBitwiseAnd, b.t_u32(), {final_bits, b.c_u32(0x7FFFFFFFu)}),
                              b.c_u32(0x7F800000u)});
    const auto l_nan = b.id(), l_nan_end = b.id();
    SpvBuilder::push_inst(b.code, SpvBuilder::OpSelectionMerge, {l_nan_end, 0});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {is_nan, l_nan, l_nan_end});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_nan});
    const auto fptr = b.op(SpvBuilder::OpAccessChain, p_u32_ssbo, {ssbo_flag, b.c_i32(0), b.c_i32(0)});
    b.op(SpvBuilder::OpAtomicOr, b.t_u32(), {fptr, b.c_u32(1), b.c_u32(0), b.c_u32(1)});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {l_nan_end});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_nan_end});

    const auto out_idx = b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {y, w}), x});
    const auto dptr = b.op(SpvBuilder::OpAccessChain, p_f32_ssbo, {ssbo_dst, b.c_i32(0), out_idx});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {dptr, final_s});

    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {l_end});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_end});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpReturn, {});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpFunctionEnd, {});
    return b.finish();
}

// Compute Young-van-Vliet 3rd-order IIR coefficients + Triggs-Sdika 3x3 M matrix on host.
void make_vk_yvv_params(double sigma, double out_params[14]) noexcept {
    const std::complex<double> d0(1.41650, 1.00829);
    const double d2 = 1.86543;
    const std::complex<double> l0 = std::log(d0);
    const double l2 = std::log(d2);
    const double target_var = sigma * sigma;
    double u = 2.0 / sigma;
    for (int iter = 0; iter < 14; ++iter) {
        const std::complex<double> p0 = std::exp(-u * l0);
        const double p2 = std::exp(-u * l2);
        const std::complex<double> om0 = 1.0 - p0;
        const double om2 = 1.0 - p2;
        const double var = 2.0 * (2.0 * p0 / (om0 * om0)).real() + (2.0 * p2 / (om2 * om2));
        const double dvar = 2.0 * (-l0 * p0 * 2.0 * (1.0 + p0) / (om0 * om0 * om0)).real() +
                            (-l2 * p2 * 2.0 * (1.0 + p2) / (om2 * om2 * om2));
        if (std::abs(dvar) <= 1e-30) break;
        const double step = (var - target_var) / dvar;
        u -= step;
        if (u <= 1e-12) u = 1e-12;
        if (std::abs(step) <= 1e-13 * u) break;
    }
    const std::complex<double> p0 = std::exp(-u * l0);
    const std::complex<double> p1 = std::conj(p0);
    const double p2 = std::exp(-u * l2);
    const double a1 = (p0 + p1 + p2).real();
    const double a2 = -(p0 * p1 + p0 * p2 + p1 * p2).real();
    const double a3 = (p0 * p1 * p2).real();
    const double B = 1.0 - (a1 + a2 + a3);
    const double A_shift[3][3] = {{a1, a2, a3}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}};
    const double a[3] = {a1, a2, a3};
    double K[9][9]{}, rhs[9]{};
    for (int c = 0; c < 3; ++c) {
        K[c][c] = 1.0;
        for (int k = 0; k < 3; ++k)
            for (int j = 0; j < 3; ++j) K[c][k * 3 + j] -= a[k] * A_shift[j][c];
        rhs[c] = (c == 0) ? B : 0.0;
        K[3 + c][3 + c] = 1.0;
        for (int j = 0; j < 3; ++j) K[3 + c][j] -= A_shift[j][c];
        K[6 + c][6 + c] = 1.0;
        for (int j = 0; j < 3; ++j) K[6 + c][3 + j] -= A_shift[j][c];
    }
    for (int col = 0; col < 9; ++col) {
        int piv = col;
        double best = std::abs(K[col][col]);
        for (int row = col + 1; row < 9; ++row) {
            const double val = std::abs(K[row][col]);
            if (val > best) { best = val; piv = row; }
        }
        if (best <= 1e-30) break;
        if (piv != col) {
            for (int c = col; c < 9; ++c) std::swap(K[col][c], K[piv][c]);
            std::swap(rhs[col], rhs[piv]);
        }
        const double inv = 1.0 / K[col][col];
        for (int row = col + 1; row < 9; ++row) {
            const double factor = K[row][col] * inv;
            if (factor == 0.0) continue;
            for (int c = col; c < 9; ++c) K[row][c] -= factor * K[col][c];
            rhs[row] -= factor * rhs[col];
        }
    }
    double M[9]{};
    for (int row = 8; row >= 0; --row) {
        double sum = rhs[row];
        for (int c = row + 1; c < 9; ++c) sum -= K[row][c] * M[c];
        M[row] = std::abs(K[row][row]) > 1e-30 ? (sum / K[row][row]) : 0.0;
    }
    out_params[0] = a1; out_params[1] = a2; out_params[2] = a3; out_params[3] = B;
    for (int i = 0; i < 9; ++i) out_params[4 + i] = M[i];
    out_params[13] = sigma;
}

// Emit 2D per-pixel separable box filter shader (radius <= 128).
std::vector<std::uint32_t> emit_box_1d_f32_spv(bool use_f64) {
    SpvBuilder b;
    const auto main_fn = b.id();
    const auto v_gid = b.make_builtin(28);
    const auto ssbo_src = b.make_ssbo(0, b.t_f32(), true);
    const auto ssbo_dst = b.make_ssbo(1, b.t_f32(), false);
    const auto ssbo_flag = b.make_ssbo(2, b.t_u32(), false);
    // Push constant: { int h, int w, int axis, int radius, int reflect }
    const auto pc_var = emit_make_pc(b, {
        {b.t_i32(), 0}, {b.t_i32(), 4}, {b.t_i32(), 8}, {b.t_i32(), 12}, {b.t_i32(), 16}
    });
    b.init_header(16, 16, 1, main_fn, {v_gid}, use_f64);

    const auto p_f32_ssbo = b.t_ptr(SpvBuilder::SC_StorageBuffer, b.t_f32());
    const auto p_u32_ssbo = b.t_ptr(SpvBuilder::SC_StorageBuffer, b.t_u32());
    const auto p_i32_pc = b.t_ptr(SpvBuilder::SC_PushConstant, b.t_i32());
    const auto acc_ty = use_f64 ? b.t_f64() : b.t_f32();
    const auto p_acc_fn = b.t_ptr(SpvBuilder::SC_Function, acc_ty);
    const auto p_i32_fn = b.t_ptr(SpvBuilder::SC_Function, b.t_i32());

    SpvBuilder::push_inst(b.code, SpvBuilder::OpFunction, {b.t_void(), main_fn, 0, b.t_fn_void()});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {b.id()});
    const auto var_k = b.op(SpvBuilder::OpVariable, p_i32_fn, {SpvBuilder::SC_Function});
    const auto var_sum = b.op(SpvBuilder::OpVariable, p_acc_fn, {SpvBuilder::SC_Function});

    const auto gid = b.op(SpvBuilder::OpLoad, b.t_uvec3(), {v_gid});
    const auto x = b.op(SpvBuilder::OpBitcast, b.t_i32(), {b.op(SpvBuilder::OpCompositeExtract, b.t_u32(), {gid, 0})});
    const auto y = b.op(SpvBuilder::OpBitcast, b.t_i32(), {b.op(SpvBuilder::OpCompositeExtract, b.t_u32(), {gid, 1})});
    const auto h = b.op(SpvBuilder::OpLoad, b.t_i32(), {b.op(SpvBuilder::OpAccessChain, p_i32_pc, {pc_var, b.c_i32(0)})});
    const auto w = b.op(SpvBuilder::OpLoad, b.t_i32(), {b.op(SpvBuilder::OpAccessChain, p_i32_pc, {pc_var, b.c_i32(1)})});
    const auto axis = b.op(SpvBuilder::OpLoad, b.t_i32(), {b.op(SpvBuilder::OpAccessChain, p_i32_pc, {pc_var, b.c_i32(2)})});
    const auto radius = b.op(SpvBuilder::OpLoad, b.t_i32(), {b.op(SpvBuilder::OpAccessChain, p_i32_pc, {pc_var, b.c_i32(3)})});
    const auto refl = b.op(SpvBuilder::OpLoad, b.t_i32(), {b.op(SpvBuilder::OpAccessChain, p_i32_pc, {pc_var, b.c_i32(4)})});

    const auto valid = b.op(SpvBuilder::OpLogicalAnd, b.t_bool(),
                            {b.op(SpvBuilder::OpSLessThan, b.t_bool(), {x, w}),
                             b.op(SpvBuilder::OpSLessThan, b.t_bool(), {y, h})});
    const auto l_then = b.id(), l_end = b.id();
    SpvBuilder::push_inst(b.code, SpvBuilder::OpSelectionMerge, {l_end, 0});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {valid, l_then, l_end});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_then});

    const auto is_ax0 = b.op(SpvBuilder::OpIEqual, b.t_bool(), {axis, b.c_i32(0)});
    const auto n = b.op(SpvBuilder::OpSelect, b.t_i32(), {is_ax0, h, w});
    const auto pos = b.op(SpvBuilder::OpSelect, b.t_i32(), {is_ax0, y, x});
    const auto stride = b.op(SpvBuilder::OpSelect, b.t_i32(), {is_ax0, w, b.c_i32(1)});
    const auto base = b.op(SpvBuilder::OpSelect, b.t_i32(), {is_ax0, x, b.op(SpvBuilder::OpIMul, b.t_i32(), {y, w})});
    const auto period = b.op(SpvBuilder::OpIMul, b.t_i32(), {n, b.c_i32(2)});
    const auto nm1 = b.op(SpvBuilder::OpISub, b.t_i32(), {n, b.c_i32(1)});
    const auto pm1 = b.op(SpvBuilder::OpISub, b.t_i32(), {period, b.c_i32(1)});
    const auto use_refl = b.op(SpvBuilder::OpINotEqual, b.t_bool(), {refl, b.c_i32(0)});

    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_sum, use_f64 ? b.c_f64(0.0) : b.c_f32(0.0f)});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_k, b.op(SpvBuilder::OpISub, b.t_i32(), {b.c_i32(0), radius})});

    const auto l_hdr = b.id(), l_body = b.id(), l_cont = b.id(), l_loop_end = b.id();
    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {l_hdr});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_hdr});
    const auto k = b.op(SpvBuilder::OpLoad, b.t_i32(), {var_k});
    const auto k_cond = b.op(SpvBuilder::OpSLessThanEqual, b.t_bool(), {k, radius});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLoopMerge, {l_loop_end, l_cont, 0});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {k_cond, l_body, l_loop_end});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_body});

    const auto mapped = emit_map_bound_i32(b, b.op(SpvBuilder::OpIAdd, b.t_i32(), {pos, k}),
                                           n, nm1, period, pm1, use_refl);
    const auto sidx = b.op(SpvBuilder::OpIAdd, b.t_i32(), {base, b.op(SpvBuilder::OpIMul, b.t_i32(), {mapped, stride})});
    std::uint32_t sample_v = b.op(SpvBuilder::OpLoad, b.t_f32(),
                                  {b.op(SpvBuilder::OpAccessChain, p_f32_ssbo, {ssbo_src, b.c_i32(0), sidx})});
    if (use_f64) sample_v = b.op(SpvBuilder::OpFConvert, b.t_f64(), {sample_v});
    const auto cur_s = b.op(SpvBuilder::OpLoad, acc_ty, {var_sum});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_sum, b.op(SpvBuilder::OpFAdd, acc_ty, {cur_s, sample_v})});

    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {l_cont});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_cont});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_k, b.op(SpvBuilder::OpIAdd, b.t_i32(), {k, b.c_i32(1)})});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {l_hdr});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_loop_end});

    const auto win_i = b.op(SpvBuilder::OpIAdd, b.t_i32(),
                            {b.op(SpvBuilder::OpIMul, b.t_i32(), {radius, b.c_i32(2)}), b.c_i32(1)});
    const auto win_f = b.op(SpvBuilder::OpConvertSToF, acc_ty, {win_i});
    const auto avg = b.op(SpvBuilder::OpFDiv, acc_ty, {b.op(SpvBuilder::OpLoad, acc_ty, {var_sum}), win_f});
    const auto out_f32 = use_f64 ? b.op(SpvBuilder::OpFConvert, b.t_f32(), {avg}) : avg;
    emit_flag_nan_f32(b, ssbo_flag, p_u32_ssbo, out_f32);
    const auto out_idx = b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {y, w}), x});
    const auto dptr = b.op(SpvBuilder::OpAccessChain, p_f32_ssbo, {ssbo_dst, b.c_i32(0), out_idx});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {dptr, out_f32});

    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {l_end});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_end});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpReturn, {});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpFunctionEnd, {});
    return b.finish();
}

// Emit 1D per-line sliding-window box filter shader for large radii (radius > 128).
std::vector<std::uint32_t> emit_box_1d_line_f32_spv(bool use_f64, DispatchGrid grid) {
    SpvBuilder b;
    const auto main_fn = b.id();
    const auto v_gid = b.make_builtin(28);
    const auto ssbo_src = b.make_ssbo(0, b.t_f32(), true);
    const auto ssbo_dst = b.make_ssbo(1, b.t_f32(), false);
    const auto ssbo_flag = b.make_ssbo(2, b.t_u32(), false);
    const auto pc_var = emit_make_pc(b, {
        {b.t_i32(), 0}, {b.t_i32(), 4}, {b.t_i32(), 8}, {b.t_i32(), 12}, {b.t_i32(), 16}
    });
    b.init_header(256, 1, 1, main_fn, {v_gid}, use_f64);

    const auto p_f32_ssbo = b.t_ptr(SpvBuilder::SC_StorageBuffer, b.t_f32());
    const auto p_u32_ssbo = b.t_ptr(SpvBuilder::SC_StorageBuffer, b.t_u32());
    const auto p_i32_pc = b.t_ptr(SpvBuilder::SC_PushConstant, b.t_i32());
    const auto acc_ty = use_f64 ? b.t_f64() : b.t_f32();
    const auto p_acc_fn = b.t_ptr(SpvBuilder::SC_Function, acc_ty);
    const auto p_i32_fn = b.t_ptr(SpvBuilder::SC_Function, b.t_i32());
    const auto p_bool_fn = b.t_ptr(SpvBuilder::SC_Function, b.t_bool());

    SpvBuilder::push_inst(b.code, SpvBuilder::OpFunction, {b.t_void(), main_fn, 0, b.t_fn_void()});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {b.id()});
    const auto var_pos = b.op(SpvBuilder::OpVariable, p_i32_fn, {SpvBuilder::SC_Function});
    const auto var_k = b.op(SpvBuilder::OpVariable, p_i32_fn, {SpvBuilder::SC_Function});
    const auto var_sum = b.op(SpvBuilder::OpVariable, p_acc_fn, {SpvBuilder::SC_Function});
    const auto var_fin = b.op(SpvBuilder::OpVariable, p_bool_fn, {SpvBuilder::SC_Function});

    const auto line = b.op(SpvBuilder::OpBitcast, b.t_i32(), {grid.linear_id(b, v_gid)});
    const auto h = b.op(SpvBuilder::OpLoad, b.t_i32(), {b.op(SpvBuilder::OpAccessChain, p_i32_pc, {pc_var, b.c_i32(0)})});
    const auto w = b.op(SpvBuilder::OpLoad, b.t_i32(), {b.op(SpvBuilder::OpAccessChain, p_i32_pc, {pc_var, b.c_i32(1)})});
    const auto axis = b.op(SpvBuilder::OpLoad, b.t_i32(), {b.op(SpvBuilder::OpAccessChain, p_i32_pc, {pc_var, b.c_i32(2)})});
    const auto radius = b.op(SpvBuilder::OpLoad, b.t_i32(), {b.op(SpvBuilder::OpAccessChain, p_i32_pc, {pc_var, b.c_i32(3)})});
    const auto refl = b.op(SpvBuilder::OpLoad, b.t_i32(), {b.op(SpvBuilder::OpAccessChain, p_i32_pc, {pc_var, b.c_i32(4)})});

    const auto is_ax0 = b.op(SpvBuilder::OpIEqual, b.t_bool(), {axis, b.c_i32(0)});
    const auto n_lines = b.op(SpvBuilder::OpSelect, b.t_i32(), {is_ax0, w, h});
    const auto n = b.op(SpvBuilder::OpSelect, b.t_i32(), {is_ax0, h, w});
    const auto stride = b.op(SpvBuilder::OpSelect, b.t_i32(), {is_ax0, w, b.c_i32(1)});
    const auto line_stride = b.op(SpvBuilder::OpSelect, b.t_i32(), {is_ax0, b.c_i32(1), w});

    const auto valid = b.op(SpvBuilder::OpSLessThan, b.t_bool(), {line, n_lines});
    const auto l_then = b.id(), l_end = b.id();
    SpvBuilder::push_inst(b.code, SpvBuilder::OpSelectionMerge, {l_end, 0});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {valid, l_then, l_end});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_then});

    const auto base = b.op(SpvBuilder::OpIMul, b.t_i32(), {line, line_stride});
    const auto period = b.op(SpvBuilder::OpIMul, b.t_i32(), {n, b.c_i32(2)});
    const auto nm1 = b.op(SpvBuilder::OpISub, b.t_i32(), {n, b.c_i32(1)});
    const auto pm1 = b.op(SpvBuilder::OpISub, b.t_i32(), {period, b.c_i32(1)});
    const auto use_refl = b.op(SpvBuilder::OpINotEqual, b.t_bool(), {refl, b.c_i32(0)});
    const auto win_i = b.op(SpvBuilder::OpIAdd, b.t_i32(),
                            {b.op(SpvBuilder::OpIMul, b.t_i32(), {radius, b.c_i32(2)}), b.c_i32(1)});
    const auto win_f = b.op(SpvBuilder::OpConvertSToF, acc_ty, {win_i});

    auto read_sample = [&](std::uint32_t coord) {
        const auto m = emit_map_bound_i32(b, coord, n, nm1, period, pm1, use_refl);
        const auto idx = b.op(SpvBuilder::OpIAdd, b.t_i32(), {base, b.op(SpvBuilder::OpIMul, b.t_i32(), {m, stride})});
        std::uint32_t v = b.op(SpvBuilder::OpLoad, b.t_f32(),
                               {b.op(SpvBuilder::OpAccessChain, p_f32_ssbo, {ssbo_src, b.c_i32(0), idx})});
        if (use_f64) v = b.op(SpvBuilder::OpFConvert, b.t_f64(), {v});
        return v;
    };

    // Check line finiteness first
    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_fin, b.c_b(true)});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_pos, b.c_i32(0)});
    {
        const auto lh = b.id(), lb = b.id(), lc = b.id(), le = b.id();
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lh});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lh});
        const auto p = b.op(SpvBuilder::OpLoad, b.t_i32(), {var_pos});
        const auto cond = b.op(SpvBuilder::OpSLessThan, b.t_bool(), {p, n});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLoopMerge, {le, lc, 0});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {cond, lb, le});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lb});
        const auto idx = b.op(SpvBuilder::OpIAdd, b.t_i32(), {base, b.op(SpvBuilder::OpIMul, b.t_i32(), {p, stride})});
        const auto fv = b.op(SpvBuilder::OpLoad, b.t_f32(),
                             {b.op(SpvBuilder::OpAccessChain, p_f32_ssbo, {ssbo_src, b.c_i32(0), idx})});
        const auto fin = emit_is_finite_f32(b, fv);
        const auto old_fin = b.op(SpvBuilder::OpLoad, b.t_bool(), {var_fin});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_fin, b.op(SpvBuilder::OpLogicalAnd, b.t_bool(), {old_fin, fin})});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lc});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lc});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_pos, b.op(SpvBuilder::OpIAdd, b.t_i32(), {p, b.c_i32(1)})});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lh});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {le});
    }

    const auto is_fin = b.op(SpvBuilder::OpLoad, b.t_bool(), {var_fin});
    const auto l_fast = b.id(), l_slow = b.id(), l_done = b.id();
    SpvBuilder::push_inst(b.code, SpvBuilder::OpSelectionMerge, {l_done, 0});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {is_fin, l_fast, l_slow});

    // Finite O(n) sliding window path
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_fast});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_sum, use_f64 ? b.c_f64(0.0) : b.c_f32(0.0f)});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_k, b.op(SpvBuilder::OpISub, b.t_i32(), {b.c_i32(0), radius})});
    {
        const auto lh = b.id(), lb = b.id(), lc = b.id(), le = b.id();
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lh});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lh});
        const auto k = b.op(SpvBuilder::OpLoad, b.t_i32(), {var_k});
        const auto cond = b.op(SpvBuilder::OpSLessThanEqual, b.t_bool(), {k, radius});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLoopMerge, {le, lc, 0});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {cond, lb, le});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lb});
        const auto sv = read_sample(k);
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore,
                              {var_sum, b.op(SpvBuilder::OpFAdd, acc_ty, {b.op(SpvBuilder::OpLoad, acc_ty, {var_sum}), sv})});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lc});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lc});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_k, b.op(SpvBuilder::OpIAdd, b.t_i32(), {k, b.c_i32(1)})});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lh});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {le});
    }
    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_pos, b.c_i32(0)});
    {
        const auto lh = b.id(), lb = b.id(), lc = b.id(), le = b.id();
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lh});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lh});
        const auto p = b.op(SpvBuilder::OpLoad, b.t_i32(), {var_pos});
        const auto cond = b.op(SpvBuilder::OpSLessThan, b.t_bool(), {p, n});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLoopMerge, {le, lc, 0});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {cond, lb, le});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lb});
        const auto cur_s = b.op(SpvBuilder::OpLoad, acc_ty, {var_sum});
        const auto avg = b.op(SpvBuilder::OpFDiv, acc_ty, {cur_s, win_f});
        const auto out_f32 = use_f64 ? b.op(SpvBuilder::OpFConvert, b.t_f32(), {avg}) : avg;
        emit_flag_nan_f32(b, ssbo_flag, p_u32_ssbo, out_f32);
        const auto out_idx = b.op(SpvBuilder::OpIAdd, b.t_i32(), {base, b.op(SpvBuilder::OpIMul, b.t_i32(), {p, stride})});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore,
                              {b.op(SpvBuilder::OpAccessChain, p_f32_ssbo, {ssbo_dst, b.c_i32(0), out_idx}), out_f32});
        const auto np = b.op(SpvBuilder::OpIAdd, b.t_i32(), {p, b.c_i32(1)});
        const auto has_next = b.op(SpvBuilder::OpSLessThan, b.t_bool(), {np, n});
        const auto l_upd = b.id(), l_upd_end = b.id();
        SpvBuilder::push_inst(b.code, SpvBuilder::OpSelectionMerge, {l_upd_end, 0});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {has_next, l_upd, l_upd_end});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_upd});
        const auto v_add = read_sample(b.op(SpvBuilder::OpIAdd, b.t_i32(), {np, radius}));
        const auto v_sub = read_sample(b.op(SpvBuilder::OpISub, b.t_i32(), {p, radius}));
        const auto next_s = b.op(SpvBuilder::OpFSub, acc_ty, {b.op(SpvBuilder::OpFAdd, acc_ty, {cur_s, v_add}), v_sub});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_sum, next_s});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {l_upd_end});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_upd_end});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lc});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lc});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_pos, np});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lh});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {le});
    }
    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {l_done});

    // Non-finite fallback path
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_slow});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_pos, b.c_i32(0)});
    {
        const auto lh = b.id(), lb = b.id(), lc = b.id(), le = b.id();
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lh});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lh});
        const auto p = b.op(SpvBuilder::OpLoad, b.t_i32(), {var_pos});
        const auto cond = b.op(SpvBuilder::OpSLessThan, b.t_bool(), {p, n});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLoopMerge, {le, lc, 0});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {cond, lb, le});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lb});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_sum, use_f64 ? b.c_f64(0.0) : b.c_f32(0.0f)});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_k, b.op(SpvBuilder::OpISub, b.t_i32(), {b.c_i32(0), radius})});
        {
            const auto kh = b.id(), kb = b.id(), kc = b.id(), ke = b.id();
            SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {kh});
            SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {kh});
            const auto k = b.op(SpvBuilder::OpLoad, b.t_i32(), {var_k});
            const auto kcond = b.op(SpvBuilder::OpSLessThanEqual, b.t_bool(), {k, radius});
            SpvBuilder::push_inst(b.code, SpvBuilder::OpLoopMerge, {ke, kc, 0});
            SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {kcond, kb, ke});
            SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {kb});
            const auto sv = read_sample(b.op(SpvBuilder::OpIAdd, b.t_i32(), {p, k}));
            SpvBuilder::push_inst(b.code, SpvBuilder::OpStore,
                                  {var_sum, b.op(SpvBuilder::OpFAdd, acc_ty, {b.op(SpvBuilder::OpLoad, acc_ty, {var_sum}), sv})});
            SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {kc});
            SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {kc});
            SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_k, b.op(SpvBuilder::OpIAdd, b.t_i32(), {k, b.c_i32(1)})});
            SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {kh});
            SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {ke});
        }
        const auto avg = b.op(SpvBuilder::OpFDiv, acc_ty, {b.op(SpvBuilder::OpLoad, acc_ty, {var_sum}), win_f});
        const auto out_f32 = use_f64 ? b.op(SpvBuilder::OpFConvert, b.t_f32(), {avg}) : avg;
        emit_flag_nan_f32(b, ssbo_flag, p_u32_ssbo, out_f32);
        const auto out_idx = b.op(SpvBuilder::OpIAdd, b.t_i32(), {base, b.op(SpvBuilder::OpIMul, b.t_i32(), {p, stride})});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore,
                              {b.op(SpvBuilder::OpAccessChain, p_f32_ssbo, {ssbo_dst, b.c_i32(0), out_idx}), out_f32});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lc});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lc});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_pos, b.op(SpvBuilder::OpIAdd, b.t_i32(), {p, b.c_i32(1)})});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lh});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {le});
    }
    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {l_done});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_done});

    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {l_end});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_end});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpReturn, {});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpFunctionEnd, {});
    return b.finish();
}

// Emit 1D Young-van-Vliet 3rd-order recursive IIR Gaussian shader (requires Float64).
std::vector<std::uint32_t> emit_iir_yvv_1d_f32_spv(DispatchGrid grid) {
    SpvBuilder b;
    const auto main_fn = b.id();
    const auto v_gid = b.make_builtin(28);
    const auto ssbo_src = b.make_ssbo(0, b.t_f32(), true, 4);
    const auto ssbo_dst = b.make_ssbo(1, b.t_f32(), false, 4);
    const auto ssbo_scratch = b.make_ssbo(2, b.t_f64(), false, 8);
    const auto ssbo_params = b.make_ssbo(3, b.t_f64(), true, 8);
    const auto ssbo_flag = b.make_ssbo(4, b.t_u32(), false, 4);
    const auto pc_var = emit_make_pc(b, {{b.t_i32(), 0}, {b.t_i32(), 4}, {b.t_i32(), 8}});
    b.init_header(256, 1, 1, main_fn, {v_gid}, true);

    const auto p_f32_ssbo = b.t_ptr(SpvBuilder::SC_StorageBuffer, b.t_f32());
    const auto p_f64_ssbo = b.t_ptr(SpvBuilder::SC_StorageBuffer, b.t_f64());
    const auto p_u32_ssbo = b.t_ptr(SpvBuilder::SC_StorageBuffer, b.t_u32());
    const auto p_i32_pc = b.t_ptr(SpvBuilder::SC_PushConstant, b.t_i32());
    const auto p_i32_fn = b.t_ptr(SpvBuilder::SC_Function, b.t_i32());
    const auto p_f64_fn = b.t_ptr(SpvBuilder::SC_Function, b.t_f64());

    SpvBuilder::push_inst(b.code, SpvBuilder::OpFunction, {b.t_void(), main_fn, 0, b.t_fn_void()});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {b.id()});
    const auto var_i = b.op(SpvBuilder::OpVariable, p_i32_fn, {SpvBuilder::SC_Function});
    const auto var_mean = b.op(SpvBuilder::OpVariable, p_f64_fn, {SpvBuilder::SC_Function});
    const auto var_p1 = b.op(SpvBuilder::OpVariable, p_f64_fn, {SpvBuilder::SC_Function});
    const auto var_p2 = b.op(SpvBuilder::OpVariable, p_f64_fn, {SpvBuilder::SC_Function});
    const auto var_p3 = b.op(SpvBuilder::OpVariable, p_f64_fn, {SpvBuilder::SC_Function});
    const auto var_a0 = b.op(SpvBuilder::OpVariable, p_f64_fn, {SpvBuilder::SC_Function});
    const auto var_a1 = b.op(SpvBuilder::OpVariable, p_f64_fn, {SpvBuilder::SC_Function});
    const auto var_a2 = b.op(SpvBuilder::OpVariable, p_f64_fn, {SpvBuilder::SC_Function});

    const auto idx = b.op(SpvBuilder::OpBitcast, b.t_i32(), {grid.linear_id(b, v_gid)});
    const auto h = b.op(SpvBuilder::OpLoad, b.t_i32(), {b.op(SpvBuilder::OpAccessChain, p_i32_pc, {pc_var, b.c_i32(0)})});
    const auto w = b.op(SpvBuilder::OpLoad, b.t_i32(), {b.op(SpvBuilder::OpAccessChain, p_i32_pc, {pc_var, b.c_i32(1)})});
    const auto axis = b.op(SpvBuilder::OpLoad, b.t_i32(), {b.op(SpvBuilder::OpAccessChain, p_i32_pc, {pc_var, b.c_i32(2)})});

    const auto is_ax0 = b.op(SpvBuilder::OpIEqual, b.t_bool(), {axis, b.c_i32(0)});
    const auto n_lines = b.op(SpvBuilder::OpSelect, b.t_i32(), {is_ax0, w, h});
    const auto n = b.op(SpvBuilder::OpSelect, b.t_i32(), {is_ax0, h, w});
    const auto stride = b.op(SpvBuilder::OpSelect, b.t_i32(), {is_ax0, w, b.c_i32(1)});
    const auto line_stride = b.op(SpvBuilder::OpSelect, b.t_i32(), {is_ax0, b.c_i32(1), w});

    const auto valid = b.op(SpvBuilder::OpLogicalAnd, b.t_bool(),
                            {b.op(SpvBuilder::OpSLessThan, b.t_bool(), {idx, n_lines}),
                             b.op(SpvBuilder::OpSGreaterThan, b.t_bool(), {n, b.c_i32(0)})});
    const auto l_then = b.id(), l_end = b.id();
    SpvBuilder::push_inst(b.code, SpvBuilder::OpSelectionMerge, {l_end, 0});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {valid, l_then, l_end});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_then});

    const auto base = b.op(SpvBuilder::OpIMul, b.t_i32(), {idx, line_stride});
    auto read_src = [&](std::uint32_t pos) {
        const auto sidx = b.op(SpvBuilder::OpIAdd, b.t_i32(), {base, b.op(SpvBuilder::OpIMul, b.t_i32(), {pos, stride})});
        const auto fv = b.op(SpvBuilder::OpLoad, b.t_f32(),
                             {b.op(SpvBuilder::OpAccessChain, p_f32_ssbo, {ssbo_src, b.c_i32(0), sidx})});
        return b.op(SpvBuilder::OpFConvert, b.t_f64(), {fv});
    };
    auto write_dst = [&](std::uint32_t pos, std::uint32_t dval) {
        const auto fv = b.op(SpvBuilder::OpFConvert, b.t_f32(), {dval});
        emit_flag_nan_f32(b, ssbo_flag, p_u32_ssbo, fv);
        const auto sidx = b.op(SpvBuilder::OpIAdd, b.t_i32(), {base, b.op(SpvBuilder::OpIMul, b.t_i32(), {pos, stride})});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore,
                              {b.op(SpvBuilder::OpAccessChain, p_f32_ssbo, {ssbo_dst, b.c_i32(0), sidx}), fv});
    };
    auto load_param = [&](int k) {
        return b.op(SpvBuilder::OpLoad, b.t_f64(),
                    {b.op(SpvBuilder::OpAccessChain, p_f64_ssbo, {ssbo_params, b.c_i32(0), b.c_i32(k)})});
    };

    const auto is_n1 = b.op(SpvBuilder::OpIEqual, b.t_bool(), {n, b.c_i32(1)});
    const auto l_n1 = b.id(), l_n2 = b.id(), l_n_end = b.id();
    SpvBuilder::push_inst(b.code, SpvBuilder::OpSelectionMerge, {l_n_end, 0});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {is_n1, l_n1, l_n2});

    // n == 1
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_n1});
    write_dst(b.c_i32(0), read_src(b.c_i32(0)));
    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {l_n_end});

    // n >= 2
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_n2});
    const auto w_off = b.op(SpvBuilder::OpIMul, b.t_i32(),
                            {idx, b.op(SpvBuilder::OpIMul, b.t_i32(), {n, b.c_i32(2)})});
    const auto wr_off = b.op(SpvBuilder::OpIAdd, b.t_i32(), {w_off, n});
    const auto a1 = load_param(0), a2 = load_param(1), a3 = load_param(2), B = load_param(3);
    const auto sigma = load_param(13);
    const auto nf = b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {n});
    const auto large_sigma = b.op(SpvBuilder::OpFOrdGreaterThan, b.t_bool(),
                                  {b.op(SpvBuilder::OpFMul, b.t_f64(), {b.c_f64(3.0), sigma}), nf});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_mean, b.c_f64(0.0)});
    {
        const auto l_ls = b.id(), l_ls_end = b.id();
        SpvBuilder::push_inst(b.code, SpvBuilder::OpSelectionMerge, {l_ls_end, 0});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {large_sigma, l_ls, l_ls_end});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_ls});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_i, b.c_i32(0)});
        const auto lh = b.id(), lb = b.id(), lc = b.id(), le = b.id();
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lh});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lh});
        const auto iv = b.op(SpvBuilder::OpLoad, b.t_i32(), {var_i});
        const auto cond = b.op(SpvBuilder::OpSLessThan, b.t_bool(), {iv, n});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLoopMerge, {le, lc, 0});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {cond, lb, le});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lb});
        const auto sv = read_src(iv);
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore,
                              {var_mean, b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.op(SpvBuilder::OpLoad, b.t_f64(), {var_mean}), sv})});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lc});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lc});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_i, b.op(SpvBuilder::OpIAdd, b.t_i32(), {iv, b.c_i32(1)})});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lh});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {le});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore,
                              {var_mean, b.op(SpvBuilder::OpFDiv, b.t_f64(), {b.op(SpvBuilder::OpLoad, b.t_f64(), {var_mean}), nf})});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {l_ls_end});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_ls_end});
    }
    const auto mean_v = b.op(SpvBuilder::OpLoad, b.t_f64(), {var_mean});
    const auto nm1 = b.op(SpvBuilder::OpISub, b.t_i32(), {n, b.c_i32(1)});
    const auto init_v = b.op(SpvBuilder::OpSelect, b.t_f64(), {large_sigma, mean_v, read_src(nm1)});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_p1, init_v});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_p2, init_v});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_p3, init_v});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_a0, b.c_f64(0.0)});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_a1, b.c_f64(0.0)});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_a2, b.c_f64(0.0)});

    auto eval_step = [&](std::uint32_t x_val) {
        const auto p1 = b.op(SpvBuilder::OpLoad, b.t_f64(), {var_p1});
        const auto p2 = b.op(SpvBuilder::OpLoad, b.t_f64(), {var_p2});
        const auto p3 = b.op(SpvBuilder::OpLoad, b.t_f64(), {var_p3});
        const auto t0 = b.op(SpvBuilder::OpFMul, b.t_f64(), {B, x_val});
        const auto t1 = b.op(SpvBuilder::OpFMul, b.t_f64(), {a1, p1});
        const auto t2 = b.op(SpvBuilder::OpFMul, b.t_f64(), {a2, p2});
        const auto t3 = b.op(SpvBuilder::OpFMul, b.t_f64(), {a3, p3});
        const auto val = b.op(SpvBuilder::OpFAdd, b.t_f64(),
                              {b.op(SpvBuilder::OpFAdd, b.t_f64(), {t0, t1}),
                               b.op(SpvBuilder::OpFAdd, b.t_f64(), {t2, t3})});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_p3, p2});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_p2, p1});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_p1, val});
        return val;
    };

    // Pass 1: anticausal pre-pass i = n - 1 .. 0
    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_i, nm1});
    {
        const auto lh = b.id(), lb = b.id(), lc = b.id(), le = b.id();
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lh});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lh});
        const auto iv = b.op(SpvBuilder::OpLoad, b.t_i32(), {var_i});
        const auto cond = b.op(SpvBuilder::OpSGreaterThanEqual, b.t_bool(), {iv, b.c_i32(0)});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLoopMerge, {le, lc, 0});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {cond, lb, le});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lb});
        const auto val = eval_step(read_src(iv));
        const auto is0 = b.op(SpvBuilder::OpIEqual, b.t_bool(), {iv, b.c_i32(0)});
        const auto is1 = b.op(SpvBuilder::OpIEqual, b.t_bool(), {iv, b.c_i32(1)});
        const auto is2 = b.op(SpvBuilder::OpIEqual, b.t_bool(), {iv, b.c_i32(2)});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore,
                              {var_a0, b.op(SpvBuilder::OpSelect, b.t_f64(), {is0, val, b.op(SpvBuilder::OpLoad, b.t_f64(), {var_a0})})});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore,
                              {var_a1, b.op(SpvBuilder::OpSelect, b.t_f64(), {is1, val, b.op(SpvBuilder::OpLoad, b.t_f64(), {var_a1})})});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore,
                              {var_a2, b.op(SpvBuilder::OpSelect, b.t_f64(), {is2, val, b.op(SpvBuilder::OpLoad, b.t_f64(), {var_a2})})});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lc});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lc});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_i, b.op(SpvBuilder::OpISub, b.t_i32(), {iv, b.c_i32(1)})});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lh});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {le});
    }

    const auto anti0 = b.op(SpvBuilder::OpLoad, b.t_f64(), {var_a0});
    const auto anti1 = b.op(SpvBuilder::OpLoad, b.t_f64(), {var_a1});
    const auto anti2 = b.op(SpvBuilder::OpLoad, b.t_f64(), {var_a2});
    const auto gt2 = b.op(SpvBuilder::OpSGreaterThan, b.t_bool(), {n, b.c_i32(2)});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_p1, anti0});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_p2, anti1});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_p3, b.op(SpvBuilder::OpSelect, b.t_f64(), {gt2, anti2, anti1})});

    // Pass 2: causal forward -> w[i]
    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_i, b.c_i32(0)});
    {
        const auto lh = b.id(), lb = b.id(), lc = b.id(), le = b.id();
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lh});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lh});
        const auto iv = b.op(SpvBuilder::OpLoad, b.t_i32(), {var_i});
        const auto cond = b.op(SpvBuilder::OpSLessThan, b.t_bool(), {iv, n});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLoopMerge, {le, lc, 0});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {cond, lb, le});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lb});
        const auto val = eval_step(read_src(iv));
        const auto sidx = b.op(SpvBuilder::OpIAdd, b.t_i32(), {w_off, iv});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore,
                              {b.op(SpvBuilder::OpAccessChain, p_f64_ssbo, {ssbo_scratch, b.c_i32(0), sidx}), val});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lc});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lc});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_i, b.op(SpvBuilder::OpIAdd, b.t_i32(), {iv, b.c_i32(1)})});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lh});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {le});
    }

    // Pass 3: causal reversed -> w_right[i]
    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_i, b.c_i32(0)});
    {
        const auto lh = b.id(), lb = b.id(), lc = b.id(), le = b.id();
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lh});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lh});
        const auto iv = b.op(SpvBuilder::OpLoad, b.t_i32(), {var_i});
        const auto cond = b.op(SpvBuilder::OpSLessThan, b.t_bool(), {iv, n});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLoopMerge, {le, lc, 0});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {cond, lb, le});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lb});
        const auto rev_pos = b.op(SpvBuilder::OpISub, b.t_i32(), {nm1, iv});
        const auto val = eval_step(read_src(rev_pos));
        const auto sidx = b.op(SpvBuilder::OpIAdd, b.t_i32(), {wr_off, iv});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore,
                              {b.op(SpvBuilder::OpAccessChain, p_f64_ssbo, {ssbo_scratch, b.c_i32(0), sidx}), val});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lc});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lc});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_i, b.op(SpvBuilder::OpIAdd, b.t_i32(), {iv, b.c_i32(1)})});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lh});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {le});
    }

    // Triggs-Sdika boundary initialization
    auto read_wr = [&](std::uint32_t pos) {
        return b.op(SpvBuilder::OpLoad, b.t_f64(),
                    {b.op(SpvBuilder::OpAccessChain, p_f64_ssbo, {ssbo_scratch, b.c_i32(0), b.op(SpvBuilder::OpIAdd, b.t_i32(), {wr_off, pos})})});
    };
    auto read_w = [&](std::uint32_t pos) {
        return b.op(SpvBuilder::OpLoad, b.t_f64(),
                    {b.op(SpvBuilder::OpAccessChain, p_f64_ssbo, {ssbo_scratch, b.c_i32(0), b.op(SpvBuilder::OpIAdd, b.t_i32(), {w_off, pos})})});
    };
    const auto u_plus = b.op(SpvBuilder::OpSelect, b.t_f64(), {large_sigma, mean_v, read_src(b.c_i32(0))});
    const auto nm2 = b.op(SpvBuilder::OpISub, b.t_i32(), {n, b.c_i32(2)});
    const auto nm3 = b.op(SpvBuilder::OpISub, b.t_i32(), {n, b.c_i32(3)});
    const auto s0 = b.op(SpvBuilder::OpFSub, b.t_f64(), {read_wr(nm1), u_plus});
    const auto s1 = b.op(SpvBuilder::OpFSub, b.t_f64(), {read_wr(nm2), u_plus});
    const auto ge3 = b.op(SpvBuilder::OpSGreaterThanEqual, b.t_bool(), {n, b.c_i32(3)});
    const auto s2_src = b.op(SpvBuilder::OpSelect, b.t_f64(),
                             {ge3, read_wr(b.op(SpvBuilder::OpSelect, b.t_i32(), {ge3, nm3, b.c_i32(0)})), read_w(nm1)});
    const auto s2 = b.op(SpvBuilder::OpFSub, b.t_f64(), {s2_src, u_plus});

    auto m_row = [&](int r) {
        const auto m0 = b.op(SpvBuilder::OpFMul, b.t_f64(), {load_param(4 + r * 3 + 0), s0});
        const auto m1 = b.op(SpvBuilder::OpFMul, b.t_f64(), {load_param(4 + r * 3 + 1), s1});
        const auto m2 = b.op(SpvBuilder::OpFMul, b.t_f64(), {load_param(4 + r * 3 + 2), s2});
        return b.op(SpvBuilder::OpFAdd, b.t_f64(),
                    {b.op(SpvBuilder::OpFAdd, b.t_f64(), {m0, m1}),
                     b.op(SpvBuilder::OpFAdd, b.t_f64(), {m2, u_plus})});
    };
    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_p1, m_row(0)});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_p2, m_row(1)});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_p3, m_row(2)});

    // Pass 4: anticausal warmup on w_right[n-2 .. 0]
    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_i, nm2});
    {
        const auto lh = b.id(), lb = b.id(), lc = b.id(), le = b.id();
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lh});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lh});
        const auto iv = b.op(SpvBuilder::OpLoad, b.t_i32(), {var_i});
        const auto cond = b.op(SpvBuilder::OpSGreaterThanEqual, b.t_bool(), {iv, b.c_i32(0)});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLoopMerge, {le, lc, 0});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {cond, lb, le});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lb});
        (void)eval_step(read_wr(iv));
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lc});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lc});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_i, b.op(SpvBuilder::OpISub, b.t_i32(), {iv, b.c_i32(1)})});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lh});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {le});
    }

    // Pass 5: anticausal output on w[n-1 .. 0]
    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_i, nm1});
    {
        const auto lh = b.id(), lb = b.id(), lc = b.id(), le = b.id();
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lh});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lh});
        const auto iv = b.op(SpvBuilder::OpLoad, b.t_i32(), {var_i});
        const auto cond = b.op(SpvBuilder::OpSGreaterThanEqual, b.t_bool(), {iv, b.c_i32(0)});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLoopMerge, {le, lc, 0});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {cond, lb, le});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lb});
        const auto val = eval_step(read_w(iv));
        write_dst(iv, val);
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lc});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lc});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_i, b.op(SpvBuilder::OpISub, b.t_i32(), {iv, b.c_i32(1)})});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lh});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {le});
    }

    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {l_n_end});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_n_end});

    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {l_end});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_end});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpReturn, {});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpFunctionEnd, {});
    return b.finish();
}

// Emit 2D remap shader (nearest/bilinear, border nearest/reflect, u8/f32 image, f32/f64 maps).
std::vector<std::uint32_t> emit_remap_2d_spv(DType img_dtype, DType map_dtype, int order,
                                             bool reflect, bool packed_bytes_in, bool use_f64) {
    SpvBuilder b;
    const auto main_fn = b.id();
    const auto v_gid = b.make_builtin(28);
    const auto ssbo_src = b.make_ssbo(0, b.t_u32(), true, 4);
    const auto ssbo_my = (map_dtype == DType::f64) ? b.make_ssbo(1, b.t_f64(), true, 8) : b.make_ssbo(1, b.t_u32(), true, 4);
    const auto ssbo_mx = (map_dtype == DType::f64) ? b.make_ssbo(2, b.t_f64(), true, 8) : b.make_ssbo(2, b.t_u32(), true, 4);
    const auto ssbo_dst = b.make_ssbo(3, b.t_u32(), false, 4);
    const auto ssbo_flag = b.make_ssbo(4, b.t_u32(), false, 4);

    // Push constant: { int h, int w, [int pad0, int pad1, double cval] | [float cval] }
    const auto pc_var = use_f64
        ? emit_make_pc(b, {{b.t_i32(), 0}, {b.t_i32(), 4}, {b.t_i32(), 8}, {b.t_i32(), 12}, {b.t_f64(), 16}})
        : emit_make_pc(b, {{b.t_i32(), 0}, {b.t_i32(), 4}, {b.t_f32(), 8}});
    b.init_header(16, 16, 1, main_fn, {v_gid}, use_f64);

    const auto p_u32_ssbo = b.t_ptr(SpvBuilder::SC_StorageBuffer, b.t_u32());
    const auto p_f64_ssbo = use_f64 ? b.t_ptr(SpvBuilder::SC_StorageBuffer, b.t_f64()) : 0u;
    const auto p_i32_pc = b.t_ptr(SpvBuilder::SC_PushConstant, b.t_i32());
    const auto fty = use_f64 ? b.t_f64() : b.t_f32();
    const auto p_fty_pc = b.t_ptr(SpvBuilder::SC_PushConstant, fty);
    const auto p_fty_fn = b.t_ptr(SpvBuilder::SC_Function, fty);
    auto c_flt = [&](double v) { return use_f64 ? b.c_f64(v) : b.c_f32(static_cast<float>(v)); };

    SpvBuilder::push_inst(b.code, SpvBuilder::OpFunction, {b.t_void(), main_fn, 0, b.t_fn_void()});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {b.id()});
    const auto var_out = b.op(SpvBuilder::OpVariable, p_fty_fn, {SpvBuilder::SC_Function});
    const auto var_r = b.op(SpvBuilder::OpVariable, p_fty_fn, {SpvBuilder::SC_Function});

    const auto gid = b.op(SpvBuilder::OpLoad, b.t_uvec3(), {v_gid});
    const auto x = b.op(SpvBuilder::OpBitcast, b.t_i32(), {b.op(SpvBuilder::OpCompositeExtract, b.t_u32(), {gid, 0})});
    const auto y = b.op(SpvBuilder::OpBitcast, b.t_i32(), {b.op(SpvBuilder::OpCompositeExtract, b.t_u32(), {gid, 1})});
    const auto h = b.op(SpvBuilder::OpLoad, b.t_i32(), {b.op(SpvBuilder::OpAccessChain, p_i32_pc, {pc_var, b.c_i32(0)})});
    const auto w = b.op(SpvBuilder::OpLoad, b.t_i32(), {b.op(SpvBuilder::OpAccessChain, p_i32_pc, {pc_var, b.c_i32(1)})});
    const auto cval = b.op(SpvBuilder::OpLoad, fty,
                           {b.op(SpvBuilder::OpAccessChain, p_fty_pc, {pc_var, b.c_i32(use_f64 ? 4 : 2)})});

    const auto valid = b.op(SpvBuilder::OpLogicalAnd, b.t_bool(),
                            {b.op(SpvBuilder::OpSLessThan, b.t_bool(), {x, w}),
                             b.op(SpvBuilder::OpSLessThan, b.t_bool(), {y, h})});
    const auto l_then = b.id(), l_end = b.id();
    SpvBuilder::push_inst(b.code, SpvBuilder::OpSelectionMerge, {l_end, 0});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {valid, l_then, l_end});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_then});

    const auto idx_i = b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {y, w}), x});
    const auto idx = b.op(SpvBuilder::OpBitcast, b.t_u32(), {idx_i});

    auto load_map = [&](std::uint32_t ssbo) {
        if (map_dtype == DType::f64) {
            return b.op(SpvBuilder::OpLoad, b.t_f64(),
                        {b.op(SpvBuilder::OpAccessChain, p_f64_ssbo, {ssbo, b.c_i32(0), idx})});
        }
        const auto f = emit_load_u32_ssbo(b, ssbo, p_u32_ssbo, idx, DType::f32, false);
        return use_f64 ? b.op(SpvBuilder::OpFConvert, b.t_f64(), {f}) : f;
    };
    const auto raw_y = load_map(ssbo_my);
    const auto raw_x = load_map(ssbo_mx);
    const auto fin_y = use_f64 ? emit_is_finite_f64(b, raw_y) : emit_is_finite_f32(b, raw_y);
    const auto fin_x = use_f64 ? emit_is_finite_f64(b, raw_x) : emit_is_finite_f32(b, raw_x);
    const auto coords_fin = b.op(SpvBuilder::OpLogicalAnd, b.t_bool(), {fin_y, fin_x});

    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_out, cval});
    const auto l_work = b.id(), l_write = b.id();
    SpvBuilder::push_inst(b.code, SpvBuilder::OpSelectionMerge, {l_write, 0});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {coords_fin, l_work, l_write});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_work});

    auto extend_coord = [&](std::uint32_t c, std::uint32_t len_i) {
        const auto len_f = b.op(SpvBuilder::OpConvertSToF, fty, {len_i});
        const auto len_m1 = b.op(SpvBuilder::OpFSub, fty, {len_f, c_flt(1.0)});
        const auto le1 = b.op(SpvBuilder::OpSLessThanEqual, b.t_bool(), {len_i, b.c_i32(1)});
        if (!reflect) {
            const auto clamped = b.ext_op(fty, 43, {c, c_flt(0.0), len_m1}); // FClamp
            return b.op(SpvBuilder::OpSelect, fty, {le1, c_flt(0.0), clamped});
        }
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_r, c});
        const auto in_range = b.op(SpvBuilder::OpLogicalAnd, b.t_bool(),
                                   {b.op(SpvBuilder::OpFOrdGreaterThanEqual, b.t_bool(), {c, c_flt(0.0)}),
                                    b.op(SpvBuilder::OpFOrdLessThanEqual, b.t_bool(), {c, len_m1})});
        const auto l_out_r = b.id(), l_ext_end = b.id();
        const auto not_simple = b.op(SpvBuilder::OpLogicalAnd, b.t_bool(),
                                     {b.op(SpvBuilder::OpLogicalNot, b.t_bool(), {le1}),
                                      b.op(SpvBuilder::OpLogicalNot, b.t_bool(), {in_range})});
        const auto l_le1 = b.id(), l_chk = b.id();
        SpvBuilder::push_inst(b.code, SpvBuilder::OpSelectionMerge, {l_ext_end, 0});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {le1, l_le1, l_chk});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_le1});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_r, c_flt(0.0)});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {l_ext_end});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_chk});
        const auto l_chk_end = b.id();
        SpvBuilder::push_inst(b.code, SpvBuilder::OpSelectionMerge, {l_chk_end, 0});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {not_simple, l_out_r, l_chk_end});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_out_r});
        const auto period = b.op(SpvBuilder::OpFMul, fty, {len_f, c_flt(2.0)});
        const auto is_neg = b.op(SpvBuilder::OpFOrdLessThan, b.t_bool(), {c, c_flt(0.0)});
        const auto l_neg = b.id(), l_pos = b.id(), l_np_end = b.id();
        SpvBuilder::push_inst(b.code, SpvBuilder::OpSelectionMerge, {l_np_end, 0});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {is_neg, l_neg, l_pos});
        // Negative branch
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_neg});
        const auto neg_period = b.op(SpvBuilder::OpFNegate, fty, {period});
        const auto lt_np = b.op(SpvBuilder::OpFOrdLessThan, b.t_bool(), {c, neg_period});
        const auto c_mod = b.op(SpvBuilder::OpFRem, fty, {c, period});
        const auto cn = b.op(SpvBuilder::OpSelect, fty, {lt_np, c_mod, c});
        const auto neg_len = b.op(SpvBuilder::OpFNegate, fty, {len_f});
        const auto lt_nl = b.op(SpvBuilder::OpFOrdLessThan, b.t_bool(), {cn, neg_len});
        const auto wrapped_n = b.op(SpvBuilder::OpFAdd, fty, {cn, period});
        const auto gt_eps = b.op(SpvBuilder::OpFOrdGreaterThan, b.t_bool(), {cn, c_flt(-1e-15)});
        const auto neg_cn = b.op(SpvBuilder::OpFNegate, fty, {cn});
        const auto refl_n = b.op(SpvBuilder::OpFSub, fty,
                                 {b.op(SpvBuilder::OpSelect, fty, {gt_eps, c_flt(1e-15), neg_cn}), c_flt(1.0)});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore,
                              {var_r, b.op(SpvBuilder::OpSelect, fty, {lt_nl, wrapped_n, refl_n})});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {l_np_end});
        // Positive branch
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_pos});
        const auto cp = b.op(SpvBuilder::OpFRem, fty, {c, period});
        const auto ge_l = b.op(SpvBuilder::OpFOrdGreaterThanEqual, b.t_bool(), {cp, len_f});
        const auto refl_p = b.op(SpvBuilder::OpFSub, fty, {b.op(SpvBuilder::OpFSub, fty, {period, cp}), c_flt(1.0)});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore,
                              {var_r, b.op(SpvBuilder::OpSelect, fty, {ge_l, refl_p, cp})});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {l_np_end});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_np_end});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {l_chk_end});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_chk_end});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {l_ext_end});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_ext_end});
        return b.op(SpvBuilder::OpLoad, fty, {var_r});
    };

    const auto cy = extend_coord(raw_y, h);
    const auto cx = extend_coord(raw_x, w);
    const auto hm1 = b.op(SpvBuilder::OpISub, b.t_i32(), {h, b.c_i32(1)});
    const auto wm1 = b.op(SpvBuilder::OpISub, b.t_i32(), {w, b.c_i32(1)});
    const auto per_y = b.op(SpvBuilder::OpIMul, b.t_i32(), {h, b.c_i32(2)});
    const auto per_x = b.op(SpvBuilder::OpIMul, b.t_i32(), {w, b.c_i32(2)});
    const auto pmy = b.op(SpvBuilder::OpISub, b.t_i32(), {per_y, b.c_i32(1)});
    const auto pmx = b.op(SpvBuilder::OpISub, b.t_i32(), {per_x, b.c_i32(1)});
    const auto use_refl_b = b.c_b(reflect);

    auto sample_src = [&](std::uint32_t yy, std::uint32_t xx) {
        const auto sidx = b.op(SpvBuilder::OpBitcast, b.t_u32(),
                               {b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {yy, w}), xx})});
        const auto raw = emit_load_u32_ssbo(b, ssbo_src, p_u32_ssbo, sidx, img_dtype, packed_bytes_in);
        if (img_dtype == DType::f32) return use_f64 ? b.op(SpvBuilder::OpFConvert, b.t_f64(), {raw}) : raw;
        return b.op(SpvBuilder::OpConvertUToF, fty, {raw});
    };

    std::uint32_t res_val = 0;
    if (order == 0) {
        const auto fy = b.ext_op(fty, 8, {b.op(SpvBuilder::OpFAdd, fty, {cy, c_flt(0.5)})}); // Floor
        const auto fx = b.ext_op(fty, 8, {b.op(SpvBuilder::OpFAdd, fty, {cx, c_flt(0.5)})});
        const auto iy_raw = b.op(SpvBuilder::OpConvertFToS, b.t_i32(), {fy});
        const auto ix_raw = b.op(SpvBuilder::OpConvertFToS, b.t_i32(), {fx});
        const auto iy_s = b.op(SpvBuilder::OpSelect, b.t_i32(),
                               {b.op(SpvBuilder::OpFOrdLessThan, b.t_bool(), {fy, c_flt(0.0)}), b.c_i32(-1), iy_raw});
        const auto ix_s = b.op(SpvBuilder::OpSelect, b.t_i32(),
                               {b.op(SpvBuilder::OpFOrdLessThan, b.t_bool(), {fx, c_flt(0.0)}), b.c_i32(-1), ix_raw});
        const auto iy = emit_map_bound_i32(b, iy_s, h, hm1, per_y, pmy, use_refl_b);
        const auto ix = emit_map_bound_i32(b, ix_s, w, wm1, per_x, pmx, use_refl_b);
        res_val = sample_src(iy, ix);
    } else {
        const auto fy = b.ext_op(fty, 8, {cy});
        const auto fx = b.ext_op(fty, 8, {cx});
        const auto dy = b.op(SpvBuilder::OpFSub, fty, {cy, fy});
        const auto dx = b.op(SpvBuilder::OpFSub, fty, {cx, fx});
        const auto omy = b.op(SpvBuilder::OpFSub, fty, {c_flt(1.0), dy});
        const auto omx = b.op(SpvBuilder::OpFSub, fty, {c_flt(1.0), dx});
        const auto iy_raw = b.op(SpvBuilder::OpConvertFToS, b.t_i32(), {fy});
        const auto ix_raw = b.op(SpvBuilder::OpConvertFToS, b.t_i32(), {fx});
        const auto iy = b.op(SpvBuilder::OpSelect, b.t_i32(),
                             {b.op(SpvBuilder::OpFOrdLessThan, b.t_bool(), {fy, c_flt(0.0)}), b.c_i32(-1), iy_raw});
        const auto ix = b.op(SpvBuilder::OpSelect, b.t_i32(),
                             {b.op(SpvBuilder::OpFOrdLessThan, b.t_bool(), {fx, c_flt(0.0)}), b.c_i32(-1), ix_raw});
        const auto my0 = emit_map_bound_i32(b, iy, h, hm1, per_y, pmy, use_refl_b);
        const auto my1 = emit_map_bound_i32(b, b.op(SpvBuilder::OpIAdd, b.t_i32(), {iy, b.c_i32(1)}), h, hm1, per_y, pmy, use_refl_b);
        const auto mx0 = emit_map_bound_i32(b, ix, w, wm1, per_x, pmx, use_refl_b);
        const auto mx1 = emit_map_bound_i32(b, b.op(SpvBuilder::OpIAdd, b.t_i32(), {ix, b.c_i32(1)}), w, wm1, per_x, pmx, use_refl_b);
        const auto v00 = sample_src(my0, mx0), v01 = sample_src(my0, mx1);
        const auto v10 = sample_src(my1, mx0), v11 = sample_src(my1, mx1);
        const auto top = b.op(SpvBuilder::OpFAdd, fty,
                              {b.op(SpvBuilder::OpFMul, fty, {omx, v00}),
                               b.op(SpvBuilder::OpFMul, fty, {dx, v01})});
        const auto bot = b.op(SpvBuilder::OpFAdd, fty,
                              {b.op(SpvBuilder::OpFMul, fty, {omx, v10}),
                               b.op(SpvBuilder::OpFMul, fty, {dx, v11})});
        res_val = b.op(SpvBuilder::OpFAdd, fty,
                       {b.op(SpvBuilder::OpFMul, fty, {omy, top}),
                        b.op(SpvBuilder::OpFMul, fty, {dy, bot})});
    }
    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_out, res_val});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {l_write});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_write});

    const auto final_v = b.op(SpvBuilder::OpLoad, fty, {var_out});
    const auto dptr = b.op(SpvBuilder::OpAccessChain, p_u32_ssbo, {ssbo_dst, b.c_i32(0), idx});
    if (img_dtype == DType::f32) {
        const auto f32v = use_f64 ? b.op(SpvBuilder::OpFConvert, b.t_f32(), {final_v}) : final_v;
        emit_flag_nan_f32(b, ssbo_flag, p_u32_ssbo, f32v);
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {dptr, b.op(SpvBuilder::OpBitcast, b.t_u32(), {f32v})});
    } else {
        const auto rounded = b.ext_op(fty, 2, {final_v}); // RoundEven
        const auto clamped = b.ext_op(fty, 43, {rounded, c_flt(0.0), c_flt(255.0)}); // FClamp
        const auto is_nan = use_f64 ? emit_is_nan_f64(b, final_v) : emit_is_nan_f32(b, final_v);
        const auto uv = b.op(SpvBuilder::OpSelect, b.t_u32(),
                             {is_nan, b.c_u32(0), b.op(SpvBuilder::OpConvertFToU, b.t_u32(), {clamped})});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {dptr, uv});
    }

    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {l_end});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_end});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpReturn, {});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpFunctionEnd, {});
    return b.finish();
}

// Emit 1D Felzenszwalb-Huttenlocher lower/upper parabolic envelope shader (requires Float64).
std::vector<std::uint32_t> emit_parabolic_1d_f32_spv(DispatchGrid grid) {
    SpvBuilder b;
    const auto main_fn = b.id();
    const auto v_gid = b.make_builtin(28);
    const auto ssbo_src = b.make_ssbo(0, b.t_f32(), true, 4);
    const auto ssbo_dst = b.make_ssbo(1, b.t_f32(), false, 4);
    const auto ssbo_v = b.make_ssbo(2, b.t_i32(), false, 4);
    const auto ssbo_z = b.make_ssbo(3, b.t_f64(), false, 8);
    const auto ssbo_flag = b.make_ssbo(4, b.t_u32(), false, 4);
    // Push constant: { int outer, int line_len, int inner, int lower_env, double scale }
    const auto pc_var = emit_make_pc(b, {
        {b.t_i32(), 0}, {b.t_i32(), 4}, {b.t_i32(), 8}, {b.t_i32(), 12}, {b.t_f64(), 16}
    });
    b.init_header(256, 1, 1, main_fn, {v_gid}, true);

    const auto p_f32_ssbo = b.t_ptr(SpvBuilder::SC_StorageBuffer, b.t_f32());
    const auto p_i32_ssbo = b.t_ptr(SpvBuilder::SC_StorageBuffer, b.t_i32());
    const auto p_f64_ssbo = b.t_ptr(SpvBuilder::SC_StorageBuffer, b.t_f64());
    const auto p_u32_ssbo = b.t_ptr(SpvBuilder::SC_StorageBuffer, b.t_u32());
    const auto p_i32_pc = b.t_ptr(SpvBuilder::SC_PushConstant, b.t_i32());
    const auto p_f64_pc = b.t_ptr(SpvBuilder::SC_PushConstant, b.t_f64());
    const auto p_i32_fn = b.t_ptr(SpvBuilder::SC_Function, b.t_i32());
    const auto p_f64_fn = b.t_ptr(SpvBuilder::SC_Function, b.t_f64());
    const auto p_bool_fn = b.t_ptr(SpvBuilder::SC_Function, b.t_bool());

    SpvBuilder::push_inst(b.code, SpvBuilder::OpFunction, {b.t_void(), main_fn, 0, b.t_fn_void()});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {b.id()});
    const auto var_q = b.op(SpvBuilder::OpVariable, p_i32_fn, {SpvBuilder::SC_Function});
    const auto var_k = b.op(SpvBuilder::OpVariable, p_i32_fn, {SpvBuilder::SC_Function});
    const auto var_idx = b.op(SpvBuilder::OpVariable, p_i32_fn, {SpvBuilder::SC_Function});
    const auto var_s = b.op(SpvBuilder::OpVariable, p_f64_fn, {SpvBuilder::SC_Function});
    const auto var_best = b.op(SpvBuilder::OpVariable, p_f64_fn, {SpvBuilder::SC_Function});
    const auto var_nan = b.op(SpvBuilder::OpVariable, p_bool_fn, {SpvBuilder::SC_Function});
    const auto var_ninf = b.op(SpvBuilder::OpVariable, p_bool_fn, {SpvBuilder::SC_Function});
    const auto var_hull = b.op(SpvBuilder::OpVariable, p_bool_fn, {SpvBuilder::SC_Function});
    const auto var_brk = b.op(SpvBuilder::OpVariable, p_bool_fn, {SpvBuilder::SC_Function});

    const auto line = b.op(SpvBuilder::OpBitcast, b.t_i32(), {grid.linear_id(b, v_gid)});
    const auto outer = b.op(SpvBuilder::OpLoad, b.t_i32(), {b.op(SpvBuilder::OpAccessChain, p_i32_pc, {pc_var, b.c_i32(0)})});
    const auto line_len = b.op(SpvBuilder::OpLoad, b.t_i32(), {b.op(SpvBuilder::OpAccessChain, p_i32_pc, {pc_var, b.c_i32(1)})});
    const auto inner = b.op(SpvBuilder::OpLoad, b.t_i32(), {b.op(SpvBuilder::OpAccessChain, p_i32_pc, {pc_var, b.c_i32(2)})});
    const auto lower_env = b.op(SpvBuilder::OpLoad, b.t_i32(), {b.op(SpvBuilder::OpAccessChain, p_i32_pc, {pc_var, b.c_i32(3)})});
    const auto scale = b.op(SpvBuilder::OpLoad, b.t_f64(), {b.op(SpvBuilder::OpAccessChain, p_f64_pc, {pc_var, b.c_i32(4)})});

    const auto num_lines = b.op(SpvBuilder::OpIMul, b.t_i32(), {outer, inner});
    const auto valid = b.op(SpvBuilder::OpLogicalAnd, b.t_bool(),
                            {b.op(SpvBuilder::OpSLessThan, b.t_bool(), {line, num_lines}),
                             b.op(SpvBuilder::OpSGreaterThan, b.t_bool(), {line_len, b.c_i32(0)})});
    const auto l_then = b.id(), l_end = b.id();
    SpvBuilder::push_inst(b.code, SpvBuilder::OpSelectionMerge, {l_end, 0});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {valid, l_then, l_end});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_then});

    const auto l_blk = b.op(SpvBuilder::OpSRem, b.t_i32(), {line, inner});
    const auto l_div = b.op(SpvBuilder::OpSDiv, b.t_i32(), {line, inner});
    const auto span = b.op(SpvBuilder::OpIMul, b.t_i32(), {line_len, inner});
    const auto base = b.op(SpvBuilder::OpIAdd, b.t_i32(), {b.op(SpvBuilder::OpIMul, b.t_i32(), {l_div, span}), l_blk});
    const auto is_lower = b.op(SpvBuilder::OpINotEqual, b.t_bool(), {lower_env, b.c_i32(0)});
    const auto pinf = b.c_f64(std::numeric_limits<double>::infinity());
    const auto ninf = b.c_f64(-std::numeric_limits<double>::infinity());

    auto read_f = [&](std::uint32_t q) {
        const auto sidx = b.op(SpvBuilder::OpIAdd, b.t_i32(), {base, b.op(SpvBuilder::OpIMul, b.t_i32(), {q, inner})});
        const auto fv = b.op(SpvBuilder::OpLoad, b.t_f32(),
                             {b.op(SpvBuilder::OpAccessChain, p_f32_ssbo, {ssbo_src, b.c_i32(0), sidx})});
        const auto dv = b.op(SpvBuilder::OpFConvert, b.t_f64(), {fv});
        return b.op(SpvBuilder::OpSelect, b.t_f64(), {is_lower, dv, b.op(SpvBuilder::OpFNegate, b.t_f64(), {dv})});
    };
    auto write_out = [&](std::uint32_t q, std::uint32_t dv) {
        const auto rv = b.op(SpvBuilder::OpSelect, b.t_f64(), {is_lower, dv, b.op(SpvBuilder::OpFNegate, b.t_f64(), {dv})});
        const auto fv = b.op(SpvBuilder::OpFConvert, b.t_f32(), {rv});
        emit_flag_nan_f32(b, ssbo_flag, p_u32_ssbo, fv);
        const auto sidx = b.op(SpvBuilder::OpIAdd, b.t_i32(), {base, b.op(SpvBuilder::OpIMul, b.t_i32(), {q, inner})});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore,
                              {b.op(SpvBuilder::OpAccessChain, p_f32_ssbo, {ssbo_dst, b.c_i32(0), sidx}), fv});
    };

    // Scan for NaN or -inf
    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_nan, b.c_b(false)});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_ninf, b.c_b(false)});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_q, b.c_i32(0)});
    {
        const auto lh = b.id(), lb = b.id(), lc = b.id(), le = b.id();
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lh});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lh});
        const auto q = b.op(SpvBuilder::OpLoad, b.t_i32(), {var_q});
        const auto not_nan = b.op(SpvBuilder::OpLogicalNot, b.t_bool(), {b.op(SpvBuilder::OpLoad, b.t_bool(), {var_nan})});
        const auto cond = b.op(SpvBuilder::OpLogicalAnd, b.t_bool(),
                               {b.op(SpvBuilder::OpSLessThan, b.t_bool(), {q, line_len}), not_nan});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLoopMerge, {le, lc, 0});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {cond, lb, le});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lb});
        const auto fq = read_f(q);
        const auto q_nan = emit_is_nan_f64(b, fq);
        const auto q_ninf = b.op(SpvBuilder::OpFOrdEqual, b.t_bool(), {fq, ninf});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore,
                              {var_nan, b.op(SpvBuilder::OpLogicalOr, b.t_bool(), {b.op(SpvBuilder::OpLoad, b.t_bool(), {var_nan}), q_nan})});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore,
                              {var_ninf, b.op(SpvBuilder::OpLogicalOr, b.t_bool(), {b.op(SpvBuilder::OpLoad, b.t_bool(), {var_ninf}), q_ninf})});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lc});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lc});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_q, b.op(SpvBuilder::OpIAdd, b.t_i32(), {q, b.c_i32(1)})});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lh});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {le});
    }

    const auto has_nan = b.op(SpvBuilder::OpLoad, b.t_bool(), {var_nan});
    const auto l_nan = b.id(), l_chk_ninf = b.id(), l_parab_end = b.id();
    SpvBuilder::push_inst(b.code, SpvBuilder::OpSelectionMerge, {l_parab_end, 0});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {has_nan, l_nan, l_chk_ninf});

    // Case 1: has_nan -> flag & fill NaN
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_nan});
    {
        const auto fptr = b.op(SpvBuilder::OpAccessChain, p_u32_ssbo, {ssbo_flag, b.c_i32(0), b.c_i32(0)});
        b.op(SpvBuilder::OpAtomicOr, b.t_u32(), {fptr, b.c_u32(1), b.c_u32(0), b.c_u32(1)});
        const auto qnan = b.c_f32(std::numeric_limits<float>::quiet_NaN());
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_q, b.c_i32(0)});
        const auto lh = b.id(), lb = b.id(), lc = b.id(), le = b.id();
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lh});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lh});
        const auto q = b.op(SpvBuilder::OpLoad, b.t_i32(), {var_q});
        const auto cond = b.op(SpvBuilder::OpSLessThan, b.t_bool(), {q, line_len});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLoopMerge, {le, lc, 0});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {cond, lb, le});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lb});
        const auto sidx = b.op(SpvBuilder::OpIAdd, b.t_i32(), {base, b.op(SpvBuilder::OpIMul, b.t_i32(), {q, inner})});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore,
                              {b.op(SpvBuilder::OpAccessChain, p_f32_ssbo, {ssbo_dst, b.c_i32(0), sidx}), qnan});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lc});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lc});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_q, b.op(SpvBuilder::OpIAdd, b.t_i32(), {q, b.c_i32(1)})});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lh});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {le});
    }
    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {l_parab_end});

    // Case 2+: check has_neginf
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_chk_ninf});
    const auto has_ninf = b.op(SpvBuilder::OpLoad, b.t_bool(), {var_ninf});
    const auto l_ninf = b.id(), l_chk_scale = b.id(), l_ninf_end = b.id();
    SpvBuilder::push_inst(b.code, SpvBuilder::OpSelectionMerge, {l_ninf_end, 0});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {has_ninf, l_ninf, l_chk_scale});

    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_ninf});
    {
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_q, b.c_i32(0)});
        const auto lh = b.id(), lb = b.id(), lc = b.id(), le = b.id();
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lh});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lh});
        const auto q = b.op(SpvBuilder::OpLoad, b.t_i32(), {var_q});
        const auto cond = b.op(SpvBuilder::OpSLessThan, b.t_bool(), {q, line_len});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLoopMerge, {le, lc, 0});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {cond, lb, le});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lb});
        write_out(q, ninf);
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lc});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lc});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_q, b.op(SpvBuilder::OpIAdd, b.t_i32(), {q, b.c_i32(1)})});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lh});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {le});
    }
    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {l_ninf_end});

    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_chk_scale});
    const auto is_s0 = b.op(SpvBuilder::OpFOrdEqual, b.t_bool(), {scale, b.c_f64(0.0)});
    const auto l_s0 = b.id(), l_hull = b.id(), l_s0_end = b.id();
    SpvBuilder::push_inst(b.code, SpvBuilder::OpSelectionMerge, {l_s0_end, 0});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {is_s0, l_s0, l_hull});

    // scale == 0.0
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_s0});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_best, pinf});
    {
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_q, b.c_i32(0)});
        const auto lh = b.id(), lb = b.id(), lc = b.id(), le = b.id();
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lh});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lh});
        const auto q = b.op(SpvBuilder::OpLoad, b.t_i32(), {var_q});
        const auto cond = b.op(SpvBuilder::OpSLessThan, b.t_bool(), {q, line_len});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLoopMerge, {le, lc, 0});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {cond, lb, le});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lb});
        const auto fq = read_f(q);
        const auto old_b = b.op(SpvBuilder::OpLoad, b.t_f64(), {var_best});
        const auto lt = b.op(SpvBuilder::OpFOrdLessThan, b.t_bool(), {fq, old_b});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_best, b.op(SpvBuilder::OpSelect, b.t_f64(), {lt, fq, old_b})});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lc});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lc});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_q, b.op(SpvBuilder::OpIAdd, b.t_i32(), {q, b.c_i32(1)})});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lh});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {le});
    }
    {
        const auto best_v = b.op(SpvBuilder::OpLoad, b.t_f64(), {var_best});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_q, b.c_i32(0)});
        const auto lh = b.id(), lb = b.id(), lc = b.id(), le = b.id();
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lh});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lh});
        const auto q = b.op(SpvBuilder::OpLoad, b.t_i32(), {var_q});
        const auto cond = b.op(SpvBuilder::OpSLessThan, b.t_bool(), {q, line_len});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLoopMerge, {le, lc, 0});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {cond, lb, le});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lb});
        write_out(q, best_v);
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lc});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lc});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_q, b.op(SpvBuilder::OpIAdd, b.t_i32(), {q, b.c_i32(1)})});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lh});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {le});
    }
    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {l_s0_end});

    // General Felzenszwalb-Huttenlocher hull path
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_hull});
    const auto v_base = b.op(SpvBuilder::OpIMul, b.t_i32(), {line, line_len});
    const auto z_base = b.op(SpvBuilder::OpIMul, b.t_i32(),
                             {line, b.op(SpvBuilder::OpIAdd, b.t_i32(), {line_len, b.c_i32(1)})});
    auto load_v = [&](std::uint32_t i) {
        return b.op(SpvBuilder::OpLoad, b.t_i32(),
                    {b.op(SpvBuilder::OpAccessChain, p_i32_ssbo, {ssbo_v, b.c_i32(0), b.op(SpvBuilder::OpIAdd, b.t_i32(), {v_base, i})})});
    };
    auto store_v = [&](std::uint32_t i, std::uint32_t val) {
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore,
                              {b.op(SpvBuilder::OpAccessChain, p_i32_ssbo, {ssbo_v, b.c_i32(0), b.op(SpvBuilder::OpIAdd, b.t_i32(), {v_base, i})}), val});
    };
    auto load_z = [&](std::uint32_t i) {
        return b.op(SpvBuilder::OpLoad, b.t_f64(),
                    {b.op(SpvBuilder::OpAccessChain, p_f64_ssbo, {ssbo_z, b.c_i32(0), b.op(SpvBuilder::OpIAdd, b.t_i32(), {z_base, i})})});
    };
    auto store_z = [&](std::uint32_t i, std::uint32_t val) {
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore,
                              {b.op(SpvBuilder::OpAccessChain, p_f64_ssbo, {ssbo_z, b.c_i32(0), b.op(SpvBuilder::OpIAdd, b.t_i32(), {z_base, i})}), val});
    };

    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_k, b.c_i32(0)});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_hull, b.c_b(false)});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_q, b.c_i32(0)});
    {
        const auto lh = b.id(), lb = b.id(), lc = b.id(), le = b.id();
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lh});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lh});
        const auto q = b.op(SpvBuilder::OpLoad, b.t_i32(), {var_q});
        const auto cond = b.op(SpvBuilder::OpSLessThan, b.t_bool(), {q, line_len});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLoopMerge, {le, lc, 0});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {cond, lb, le});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lb});

        const auto fq = read_f(q);
        const auto not_pinf = b.op(SpvBuilder::OpFOrdNotEqual, b.t_bool(), {fq, pinf});
        const auto l_skip = b.id(), l_not_pinf = b.id();
        SpvBuilder::push_inst(b.code, SpvBuilder::OpSelectionMerge, {l_skip, 0});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {not_pinf, l_not_pinf, l_skip});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_not_pinf});

        const auto hull_now = b.op(SpvBuilder::OpLoad, b.t_bool(), {var_hull});
        const auto l_first = b.id(), l_ins = b.id(), l_hull_m = b.id();
        SpvBuilder::push_inst(b.code, SpvBuilder::OpSelectionMerge, {l_hull_m, 0});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {hull_now, l_ins, l_first});

        // !has_hull
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_first});
        store_v(b.c_i32(0), q);
        store_z(b.c_i32(0), ninf);
        store_z(b.c_i32(1), pinf);
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_hull, b.c_b(true)});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_k, b.c_i32(0)});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {l_hull_m});

        // has_hull
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_ins});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_s, b.c_f64(0.0)});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_brk, b.c_b(false)});
        {
            const auto wh = b.id(), wb = b.id(), wc = b.id(), we = b.id();
            SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {wh});
            SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {wh});
            const auto go = b.op(SpvBuilder::OpLogicalNot, b.t_bool(), {b.op(SpvBuilder::OpLoad, b.t_bool(), {var_brk})});
            SpvBuilder::push_inst(b.code, SpvBuilder::OpLoopMerge, {we, wc, 0});
            SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {go, wb, we});
            SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {wb});

            const auto kv = b.op(SpvBuilder::OpLoad, b.t_i32(), {var_k});
            const auto pv = load_v(kv);
            const auto fp = read_f(pv);
            const auto dp = b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {pv});
            const auto dq = b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {q});
            const auto sum_qp = b.op(SpvBuilder::OpFAdd, b.t_f64(), {dq, dp});
            const auto num = b.op(SpvBuilder::OpFSub, b.t_f64(), {fq, fp});
            const auto den = b.op(SpvBuilder::OpFMul, b.t_f64(), {scale, b.op(SpvBuilder::OpFSub, b.t_f64(), {dq, dp})});
            const auto sv = b.op(SpvBuilder::OpFMul, b.t_f64(),
                                 {b.c_f64(0.5), b.op(SpvBuilder::OpFAdd, b.t_f64(), {sum_qp, b.op(SpvBuilder::OpFDiv, b.t_f64(), {num, den})})});
            SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_s, sv});
            const auto zk = load_z(kv);
            const auto stop = b.op(SpvBuilder::OpLogicalOr, b.t_bool(),
                                   {b.op(SpvBuilder::OpFOrdGreaterThan, b.t_bool(), {sv, zk}),
                                    b.op(SpvBuilder::OpIEqual, b.t_bool(), {kv, b.c_i32(0)})});
            SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_brk, stop});
            const auto next_k = b.op(SpvBuilder::OpSelect, b.t_i32(),
                                     {stop, kv, b.op(SpvBuilder::OpISub, b.t_i32(), {kv, b.c_i32(1)})});
            SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_k, next_k});

            SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {wc});
            SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {wc});
            SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {wh});
            SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {we});
        }
        const auto kv = b.op(SpvBuilder::OpLoad, b.t_i32(), {var_k});
        const auto sv = b.op(SpvBuilder::OpLoad, b.t_f64(), {var_s});
        const auto s_le_zk = b.op(SpvBuilder::OpFOrdLessThanEqual, b.t_bool(), {sv, load_z(kv)});
        const auto l_rst = b.id(), l_push = b.id(), l_ins_end = b.id();
        SpvBuilder::push_inst(b.code, SpvBuilder::OpSelectionMerge, {l_ins_end, 0});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {s_le_zk, l_rst, l_push});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_rst});
        store_v(b.c_i32(0), q);
        store_z(b.c_i32(0), ninf);
        store_z(b.c_i32(1), pinf);
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {l_ins_end});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_push});
        const auto kp1 = b.op(SpvBuilder::OpIAdd, b.t_i32(), {kv, b.c_i32(1)});
        const auto kp2 = b.op(SpvBuilder::OpIAdd, b.t_i32(), {kv, b.c_i32(2)});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_k, kp1});
        store_v(kp1, q);
        store_z(kp1, sv);
        store_z(kp2, pinf);
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {l_ins_end});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_ins_end});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {l_hull_m});

        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_hull_m});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {l_skip});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_skip});

        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lc});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lc});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_q, b.op(SpvBuilder::OpIAdd, b.t_i32(), {q, b.c_i32(1)})});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lh});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {le});
    }

    const auto has_hull = b.op(SpvBuilder::OpLoad, b.t_bool(), {var_hull});
    const auto l_eval = b.id(), l_nohull = b.id(), l_eval_end = b.id();
    SpvBuilder::push_inst(b.code, SpvBuilder::OpSelectionMerge, {l_eval_end, 0});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {has_hull, l_eval, l_nohull});

    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_nohull});
    {
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_q, b.c_i32(0)});
        const auto lh = b.id(), lb = b.id(), lc = b.id(), le = b.id();
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lh});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lh});
        const auto q = b.op(SpvBuilder::OpLoad, b.t_i32(), {var_q});
        const auto cond = b.op(SpvBuilder::OpSLessThan, b.t_bool(), {q, line_len});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLoopMerge, {le, lc, 0});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {cond, lb, le});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lb});
        write_out(q, pinf);
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lc});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lc});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_q, b.op(SpvBuilder::OpIAdd, b.t_i32(), {q, b.c_i32(1)})});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lh});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {le});
    }
    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {l_eval_end});

    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_eval});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_idx, b.c_i32(0)});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_q, b.c_i32(0)});
    {
        // line_len > 0. Test at the back edge so a divergent exit cannot
        // enter the nested z lookup with an empty SIMD execution mask.
        const auto lh = b.id(), lb = b.id(), lc = b.id(), le = b.id();
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lh});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lh});
        const auto q = b.op(SpvBuilder::OpLoad, b.t_i32(), {var_q});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLoopMerge, {le, lc, 0});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lb});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lb});
        const auto dq = b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {q});
        {
            const auto wh = b.id(), wb = b.id(), wc = b.id(), we = b.id();
            SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {wh});
            SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {wh});
            const auto iv = b.op(SpvBuilder::OpLoad, b.t_i32(), {var_idx});
            const auto zv = load_z(b.op(SpvBuilder::OpIAdd, b.t_i32(), {iv, b.c_i32(1)}));
            const auto wcond = b.op(SpvBuilder::OpFOrdLessThan, b.t_bool(), {zv, dq});
            SpvBuilder::push_inst(b.code, SpvBuilder::OpLoopMerge, {we, wc, 0});
            SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {wcond, wb, we});
            SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {wb});
            SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {wc});
            SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {wc});
            SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_idx, b.op(SpvBuilder::OpIAdd, b.t_i32(), {iv, b.c_i32(1)})});
            SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {wh});
            SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {we});
        }
        const auto pv = load_v(b.op(SpvBuilder::OpLoad, b.t_i32(), {var_idx}));
        const auto diff = b.op(SpvBuilder::OpFSub, b.t_f64(), {dq, b.op(SpvBuilder::OpConvertSToF, b.t_f64(), {pv})});
        const auto val = b.op(SpvBuilder::OpFAdd, b.t_f64(),
                              {read_f(pv), b.op(SpvBuilder::OpFMul, b.t_f64(),
                                                {scale, b.op(SpvBuilder::OpFMul, b.t_f64(), {diff, diff})})});
        write_out(q, val);
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lc});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lc});
        const auto next_q = b.op(SpvBuilder::OpIAdd, b.t_i32(), {q, b.c_i32(1)});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_q, next_q});
        const auto more = b.op(SpvBuilder::OpSLessThan, b.t_bool(), {next_q, line_len});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {more, lh, le});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {le});
    }
    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {l_eval_end});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_eval_end});

    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {l_s0_end});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_s0_end});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {l_ninf_end});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_ninf_end});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {l_parab_end});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_parab_end});

    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {l_end});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_end});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpReturn, {});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpFunctionEnd, {});
    return b.finish();
}

// Emit 1D cumulative inclusive sum shader -> f64 (requires Float64).
std::vector<std::uint32_t> emit_integral_1d_spv(DType in_dtype, bool packed_bytes_in, DispatchGrid grid) {
    SpvBuilder b;
    const auto main_fn = b.id();
    const auto v_gid = b.make_builtin(28);
    const auto ssbo_src = (in_dtype == DType::f64)
        ? b.make_ssbo(0, b.t_f64(), true, 8)
        : b.make_ssbo(0, b.t_u32(), true, 4);
    const auto ssbo_dst = b.make_ssbo(1, b.t_f64(), false, 8);
    const auto ssbo_flag = b.make_ssbo(2, b.t_u32(), false, 4);
    const auto pc_var = emit_make_pc(b, {{b.t_i32(), 0}, {b.t_i32(), 4}, {b.t_i32(), 8}});
    b.init_header(256, 1, 1, main_fn, {v_gid}, true);

    const auto p_u32_ssbo = b.t_ptr(SpvBuilder::SC_StorageBuffer, b.t_u32());
    const auto p_f64_ssbo = b.t_ptr(SpvBuilder::SC_StorageBuffer, b.t_f64());
    const auto p_i32_pc = b.t_ptr(SpvBuilder::SC_PushConstant, b.t_i32());
    const auto p_i32_fn = b.t_ptr(SpvBuilder::SC_Function, b.t_i32());
    const auto p_f64_fn = b.t_ptr(SpvBuilder::SC_Function, b.t_f64());

    SpvBuilder::push_inst(b.code, SpvBuilder::OpFunction, {b.t_void(), main_fn, 0, b.t_fn_void()});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {b.id()});
    const auto var_q = b.op(SpvBuilder::OpVariable, p_i32_fn, {SpvBuilder::SC_Function});
    const auto var_sum = b.op(SpvBuilder::OpVariable, p_f64_fn, {SpvBuilder::SC_Function});

    const auto line = b.op(SpvBuilder::OpBitcast, b.t_i32(), {grid.linear_id(b, v_gid)});
    const auto outer = b.op(SpvBuilder::OpLoad, b.t_i32(), {b.op(SpvBuilder::OpAccessChain, p_i32_pc, {pc_var, b.c_i32(0)})});
    const auto line_len = b.op(SpvBuilder::OpLoad, b.t_i32(), {b.op(SpvBuilder::OpAccessChain, p_i32_pc, {pc_var, b.c_i32(1)})});
    const auto inner = b.op(SpvBuilder::OpLoad, b.t_i32(), {b.op(SpvBuilder::OpAccessChain, p_i32_pc, {pc_var, b.c_i32(2)})});

    const auto num_lines = b.op(SpvBuilder::OpIMul, b.t_i32(), {outer, inner});
    const auto valid = b.op(SpvBuilder::OpLogicalAnd, b.t_bool(),
                            {b.op(SpvBuilder::OpSLessThan, b.t_bool(), {line, num_lines}),
                             b.op(SpvBuilder::OpSGreaterThan, b.t_bool(), {line_len, b.c_i32(0)})});
    const auto l_then = b.id(), l_end = b.id();
    SpvBuilder::push_inst(b.code, SpvBuilder::OpSelectionMerge, {l_end, 0});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {valid, l_then, l_end});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_then});

    const auto base = b.op(SpvBuilder::OpIAdd, b.t_i32(),
                           {b.op(SpvBuilder::OpIMul, b.t_i32(),
                                 {b.op(SpvBuilder::OpSDiv, b.t_i32(), {line, inner}),
                                  b.op(SpvBuilder::OpIMul, b.t_i32(), {line_len, inner})}),
                            b.op(SpvBuilder::OpSRem, b.t_i32(), {line, inner})});

    auto read_as_f64 = [&](std::uint32_t q) {
        const auto sidx_i = b.op(SpvBuilder::OpIAdd, b.t_i32(), {base, b.op(SpvBuilder::OpIMul, b.t_i32(), {q, inner})});
        const auto sidx = b.op(SpvBuilder::OpBitcast, b.t_u32(), {sidx_i});
        if (in_dtype == DType::f64) {
            return b.op(SpvBuilder::OpLoad, b.t_f64(),
                        {b.op(SpvBuilder::OpAccessChain, p_f64_ssbo, {ssbo_src, b.c_i32(0), sidx})});
        }
        const auto v = emit_load_u32_ssbo(b, ssbo_src, p_u32_ssbo, sidx, in_dtype, packed_bytes_in);
        if (in_dtype == DType::f32) return b.op(SpvBuilder::OpFConvert, b.t_f64(), {v});
        return b.op(SpvBuilder::OpConvertUToF, b.t_f64(), {v});
    };
    auto write_f64 = [&](std::uint32_t q, std::uint32_t dv) {
        emit_flag_nan_f64(b, ssbo_flag, p_u32_ssbo, dv);
        const auto sidx = b.op(SpvBuilder::OpIAdd, b.t_i32(), {base, b.op(SpvBuilder::OpIMul, b.t_i32(), {q, inner})});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore,
                              {b.op(SpvBuilder::OpAccessChain, p_f64_ssbo, {ssbo_dst, b.c_i32(0), sidx}), dv});
    };

    const auto init_s = read_as_f64(b.c_i32(0));
    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_sum, init_s});
    write_f64(b.c_i32(0), init_s);
    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_q, b.c_i32(1)});

    const auto lh = b.id(), lb = b.id(), lc = b.id(), le = b.id();
    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lh});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lh});
    const auto q = b.op(SpvBuilder::OpLoad, b.t_i32(), {var_q});
    const auto cond = b.op(SpvBuilder::OpSLessThan, b.t_bool(), {q, line_len});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLoopMerge, {le, lc, 0});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {cond, lb, le});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lb});
    const auto next_s = b.op(SpvBuilder::OpFAdd, b.t_f64(), {b.op(SpvBuilder::OpLoad, b.t_f64(), {var_sum}), read_as_f64(q)});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_sum, next_s});
    write_f64(q, next_s);
    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lc});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {lc});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpStore, {var_q, b.op(SpvBuilder::OpIAdd, b.t_i32(), {q, b.c_i32(1)})});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {lh});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {le});

    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {l_end});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_end});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpReturn, {});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpFunctionEnd, {});
    return b.finish();
}

// Emit 1D binary_pointwise shader (sub, mul, div, min, max).
std::vector<std::uint32_t> emit_binary_pointwise_spv(DType in_dtype, DType aux_dtype, DType out_dtype,
                                                     BinaryOp bop, bool packed_bytes_in, bool use_f64, DispatchGrid grid) {
    SpvBuilder b;
    const auto main_fn = b.id();
    const auto v_gid = b.make_builtin(28);
    const auto ssbo_src = (in_dtype == DType::f64)
        ? b.make_ssbo(0, b.t_f64(), true, 8)
        : b.make_ssbo(0, b.t_u32(), true, 4);
    const auto ssbo_aux = (aux_dtype == DType::f64)
        ? b.make_ssbo(1, b.t_f64(), true, 8)
        : b.make_ssbo(1, b.t_u32(), true, 4);
    const auto ssbo_dst = (out_dtype == DType::f64)
        ? b.make_ssbo(2, b.t_f64(), false, 8)
        : b.make_ssbo(2, b.t_u32(), false, 4);
    const auto ssbo_flag = b.make_ssbo(3, b.t_u32(), false, 4);
    const auto pc_var = emit_make_pc(b, {{b.t_u32(), 0}});
    b.init_header(256, 1, 1, main_fn, {v_gid}, use_f64);

    const auto p_u32_ssbo = b.t_ptr(SpvBuilder::SC_StorageBuffer, b.t_u32());
    const auto p_f64_ssbo = use_f64 ? b.t_ptr(SpvBuilder::SC_StorageBuffer, b.t_f64()) : 0u;
    const auto p_u32_pc = b.t_ptr(SpvBuilder::SC_PushConstant, b.t_u32());
    const auto wty = use_f64 ? b.t_f64() : b.t_f32();

    SpvBuilder::push_inst(b.code, SpvBuilder::OpFunction, {b.t_void(), main_fn, 0, b.t_fn_void()});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {b.id()});

    const auto i = grid.linear_id(b, v_gid);
    const auto pixels = b.op(SpvBuilder::OpLoad, b.t_u32(), {b.op(SpvBuilder::OpAccessChain, p_u32_pc, {pc_var, b.c_i32(0)})});
    const auto valid = b.op(SpvBuilder::OpULessThan, b.t_bool(), {i, pixels});

    const auto l_then = b.id(), l_end = b.id();
    SpvBuilder::push_inst(b.code, SpvBuilder::OpSelectionMerge, {l_end, 0});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranchConditional, {valid, l_then, l_end});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_then});

    auto load_operand = [&](std::uint32_t ssbo, DType dt, bool packed) {
        if (dt == DType::f64) {
            return b.op(SpvBuilder::OpLoad, b.t_f64(),
                        {b.op(SpvBuilder::OpAccessChain, p_f64_ssbo, {ssbo, b.c_i32(0), i})});
        }
        const auto v = emit_load_u32_ssbo(b, ssbo, p_u32_ssbo, i, dt, packed);
        if (dt == DType::f32) return use_f64 ? b.op(SpvBuilder::OpFConvert, b.t_f64(), {v}) : v;
        return b.op(SpvBuilder::OpConvertUToF, wty, {v});
    };

    const auto va = load_operand(ssbo_src, in_dtype, packed_bytes_in);
    const auto vb = load_operand(ssbo_aux, aux_dtype, true);

    std::uint32_t res = 0;
    if (bop == BinaryOp::sub) res = b.op(SpvBuilder::OpFSub, wty, {va, vb});
    else if (bop == BinaryOp::mul) res = b.op(SpvBuilder::OpFMul, wty, {va, vb});
    else if (bop == BinaryOp::div) res = b.op(SpvBuilder::OpFDiv, wty, {va, vb});
    else {
        const auto na = use_f64 ? emit_is_nan_f64(b, va) : emit_is_nan_f32(b, va);
        const auto nb = use_f64 ? emit_is_nan_f64(b, vb) : emit_is_nan_f32(b, vb);
        const auto any_nan = b.op(SpvBuilder::OpLogicalOr, b.t_bool(), {na, nb});
        const auto cmp = (bop == BinaryOp::min)
            ? b.op(SpvBuilder::OpFOrdLessThan, b.t_bool(), {va, vb})
            : b.op(SpvBuilder::OpFOrdGreaterThan, b.t_bool(), {va, vb});
        const auto chosen = b.op(SpvBuilder::OpSelect, wty, {cmp, va, vb});
        const auto qnan = use_f64 ? b.c_f64(std::numeric_limits<double>::quiet_NaN())
                                  : b.c_f32(std::numeric_limits<float>::quiet_NaN());
        res = b.op(SpvBuilder::OpSelect, wty, {any_nan, qnan, chosen});
    }

    if (out_dtype == DType::f64) {
        emit_flag_nan_f64(b, ssbo_flag, p_u32_ssbo, res);
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore,
                              {b.op(SpvBuilder::OpAccessChain, p_f64_ssbo, {ssbo_dst, b.c_i32(0), i}), res});
    } else {
        const auto f32v = use_f64 ? b.op(SpvBuilder::OpFConvert, b.t_f32(), {res}) : res;
        emit_flag_nan_f32(b, ssbo_flag, p_u32_ssbo, f32v);
        const auto bits = b.op(SpvBuilder::OpBitcast, b.t_u32(), {f32v});
        SpvBuilder::push_inst(b.code, SpvBuilder::OpStore,
                              {b.op(SpvBuilder::OpAccessChain, p_u32_ssbo, {ssbo_dst, b.c_i32(0), i}), bits});
    }

    SpvBuilder::push_inst(b.code, SpvBuilder::OpBranch, {l_end});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpLabel, {l_end});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpReturn, {});
    SpvBuilder::push_inst(b.code, SpvBuilder::OpFunctionEnd, {});
    return b.finish();
}

// =============================================================================
// Vulkan Runtime State & Dynamic Loader
// =============================================================================
struct PipelineCacheKey {
    std::uint64_t spv_hash = 0;
    std::size_t spv_size = 0;
    std::size_t bindings = 0;
    std::size_t push_bytes = 0;
    bool operator==(const PipelineCacheKey&) const = default;
};

struct PipelineCacheKeyHash {
    std::size_t operator()(const PipelineCacheKey& k) const noexcept {
        std::uint64_t h = k.spv_hash;
        auto mix = [&](std::uint64_t v) {
            h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        };
        mix(static_cast<std::uint64_t>(k.spv_size));
        mix(static_cast<std::uint64_t>(k.bindings));
        mix(static_cast<std::uint64_t>(k.push_bytes));
        return static_cast<std::size_t>(h);
    }
};

struct CachedPipelineEntry {
    VkShaderModule mod = 0;
    VkDescriptorSetLayout dsl = 0;
    VkPipelineLayout pl = 0;
    VkPipeline pipe = 0;
    std::vector<std::uint32_t> spv;
};

inline std::uint64_t hash_spv_words(const std::vector<std::uint32_t>& spv) noexcept {
    std::uint64_t h = 14695981039346656037ull;
    for (std::uint32_t w : spv) {
        h ^= static_cast<std::uint64_t>(w);
        h *= 1099511628211ull;
    }
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ull;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebull;
    h ^= h >> 31;
    return h;
}

struct VulkanDevice {
#ifdef _WIN32
    HMODULE lib = nullptr;
#else
    void* lib = nullptr;
#endif
    VkInstance instance = nullptr;
    VkPhysicalDevice phys = nullptr;
    VkDevice device = nullptr;
    VkQueue queue = nullptr;
    std::uint32_t queue_family = 0;
    VkCommandPool cmd_pool = 0;

    std::string device_name;
    std::uint32_t api_version = 0;
    bool has_float64 = false;
    bool has_float_controls = false;
    bool denorm_preserve_f32 = false;
    bool rte_f32 = false;
    VkPhysicalDeviceMemoryProperties mem_props{};
    VkPhysicalDeviceLimitsPrefix limits{};

    bool fits_grid(std::size_t x, std::size_t y, std::size_t z = 1) const noexcept {
        const auto& max = limits.maxComputeWorkGroupCount;
        return x <= max[0] && y <= max[1] && z <= max[2];
    }

    PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr = nullptr;
    PFN_vkGetDeviceProcAddr vkGetDeviceProcAddr = nullptr;
    PFN_vkCreateInstance vkCreateInstance = nullptr;
    PFN_vkDestroyInstance vkDestroyInstance = nullptr;
    PFN_vkEnumeratePhysicalDevices vkEnumeratePhysicalDevices = nullptr;
    PFN_vkGetPhysicalDeviceProperties vkGetPhysicalDeviceProperties = nullptr;
    PFN_vkGetPhysicalDeviceProperties2 vkGetPhysicalDeviceProperties2 = nullptr;
    PFN_vkGetPhysicalDeviceFeatures2 vkGetPhysicalDeviceFeatures2 = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties vkGetPhysicalDeviceMemoryProperties = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties vkGetPhysicalDeviceQueueFamilyProperties = nullptr;
    PFN_vkEnumerateDeviceExtensionProperties vkEnumerateDeviceExtensionProperties = nullptr;
    PFN_vkCreateDevice vkCreateDevice = nullptr;
    PFN_vkDestroyDevice vkDestroyDevice = nullptr;
    PFN_vkGetDeviceQueue vkGetDeviceQueue = nullptr;
    PFN_vkCreateShaderModule vkCreateShaderModule = nullptr;
    PFN_vkDestroyShaderModule vkDestroyShaderModule = nullptr;
    PFN_vkCreateDescriptorSetLayout vkCreateDescriptorSetLayout = nullptr;
    PFN_vkDestroyDescriptorSetLayout vkDestroyDescriptorSetLayout = nullptr;
    PFN_vkCreatePipelineLayout vkCreatePipelineLayout = nullptr;
    PFN_vkDestroyPipelineLayout vkDestroyPipelineLayout = nullptr;
    PFN_vkCreateComputePipelines vkCreateComputePipelines = nullptr;
    PFN_vkDestroyPipeline vkDestroyPipeline = nullptr;
    PFN_vkCreateDescriptorPool vkCreateDescriptorPool = nullptr;
    PFN_vkDestroyDescriptorPool vkDestroyDescriptorPool = nullptr;
    PFN_vkAllocateDescriptorSets vkAllocateDescriptorSets = nullptr;
    PFN_vkUpdateDescriptorSets vkUpdateDescriptorSets = nullptr;
    PFN_vkCreateBuffer vkCreateBuffer = nullptr;
    PFN_vkDestroyBuffer vkDestroyBuffer = nullptr;
    PFN_vkGetBufferMemoryRequirements vkGetBufferMemoryRequirements = nullptr;
    PFN_vkAllocateMemory vkAllocateMemory = nullptr;
    PFN_vkFreeMemory vkFreeMemory = nullptr;
    PFN_vkBindBufferMemory vkBindBufferMemory = nullptr;
    PFN_vkMapMemory vkMapMemory = nullptr;
    PFN_vkUnmapMemory vkUnmapMemory = nullptr;
    PFN_vkCreateCommandPool vkCreateCommandPool = nullptr;
    PFN_vkDestroyCommandPool vkDestroyCommandPool = nullptr;
    PFN_vkAllocateCommandBuffers vkAllocateCommandBuffers = nullptr;
    PFN_vkFreeCommandBuffers vkFreeCommandBuffers = nullptr;
    PFN_vkBeginCommandBuffer vkBeginCommandBuffer = nullptr;
    PFN_vkEndCommandBuffer vkEndCommandBuffer = nullptr;
    PFN_vkCmdBindPipeline vkCmdBindPipeline = nullptr;
    PFN_vkCmdBindDescriptorSets vkCmdBindDescriptorSets = nullptr;
    PFN_vkCmdPushConstants vkCmdPushConstants = nullptr;
    PFN_vkCmdPipelineBarrier vkCmdPipelineBarrier = nullptr;
    PFN_vkCmdDispatch vkCmdDispatch = nullptr;
    PFN_vkQueueSubmit vkQueueSubmit = nullptr;
    PFN_vkQueueWaitIdle vkQueueWaitIdle = nullptr;

    std::once_flag init_once;
    std::mutex exec_mutex;
    bool ready = false;
    std::unordered_map<PipelineCacheKey, std::vector<CachedPipelineEntry>, PipelineCacheKeyHash> pipeline_cache;

    template <class Fn>
    bool load_iproc(Fn& fn, const char* name) {
        fn = reinterpret_cast<Fn>(vkGetInstanceProcAddr(instance, name));
        return fn != nullptr;
    }
    template <class Fn>
    bool load_dproc(Fn& fn, const char* name) {
        fn = reinterpret_cast<Fn>(vkGetDeviceProcAddr(device, name));
        return fn != nullptr;
    }

    bool available() {
        std::call_once(init_once, [this] { init(); });
        return ready;
    }

    std::uint32_t find_memory_type(std::uint32_t type_bits, VkFlags props) const noexcept {
        for (std::uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
            if ((type_bits & (1u << i)) && ((mem_props.memoryTypes[i].propertyFlags & props) == props))
                return i;
        }
        return ~std::uint32_t{0};
    }

    ~VulkanDevice() {
        if (device) {
            for (auto& kv : pipeline_cache) {
                for (auto& e : kv.second) {
                    if (e.pipe && vkDestroyPipeline) vkDestroyPipeline(device, e.pipe, nullptr);
                    if (e.pl && vkDestroyPipelineLayout) vkDestroyPipelineLayout(device, e.pl, nullptr);
                    if (e.dsl && vkDestroyDescriptorSetLayout) vkDestroyDescriptorSetLayout(device, e.dsl, nullptr);
                    if (e.mod && vkDestroyShaderModule) vkDestroyShaderModule(device, e.mod, nullptr);
                }
            }
            pipeline_cache.clear();
            if (cmd_pool && vkDestroyCommandPool) vkDestroyCommandPool(device, cmd_pool, nullptr);
            if (vkDestroyDevice) vkDestroyDevice(device, nullptr);
        }
        if (instance && vkDestroyInstance) vkDestroyInstance(instance, nullptr);
        // Leave vulkan-1.dll / libvulkan.so.1 mapped until process exit to avoid
        // ICD teardown races during C++ static destruction.
    }

private:
    void init() {
#ifdef _WIN32
        lib = LoadLibraryA("vulkan-1.dll");
        if (!lib) return;
        vkGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
            GetProcAddress(lib, "vkGetInstanceProcAddr"));
#else
        lib = dlopen("libvulkan.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!lib) lib = dlopen("libvulkan.so", RTLD_LAZY | RTLD_LOCAL);
        if (!lib) return;
        vkGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
            dlsym(lib, "vkGetInstanceProcAddr"));
#endif
        if (!vkGetInstanceProcAddr) return;
        vkCreateInstance = reinterpret_cast<PFN_vkCreateInstance>(
            vkGetInstanceProcAddr(nullptr, "vkCreateInstance"));
        if (!vkCreateInstance) return;

        const VkApplicationInfo app{
            VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr,
            "slimcv", VK_MAKE_VERSION(0, 1, 0),
            "slimcv", VK_MAKE_VERSION(0, 1, 0),
            VK_MAKE_VERSION(1, 1, 0)
        };
        const VkInstanceCreateInfo ici{
            VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &app, 0, nullptr, 0, nullptr
        };
        if (vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS || !instance) return;

        if (!load_iproc(vkDestroyInstance, "vkDestroyInstance") ||
            !load_iproc(vkEnumeratePhysicalDevices, "vkEnumeratePhysicalDevices") ||
            !load_iproc(vkGetPhysicalDeviceProperties, "vkGetPhysicalDeviceProperties") ||
            !load_iproc(vkGetPhysicalDeviceProperties2, "vkGetPhysicalDeviceProperties2") ||
            !load_iproc(vkGetPhysicalDeviceFeatures2, "vkGetPhysicalDeviceFeatures2") ||
            !load_iproc(vkGetPhysicalDeviceMemoryProperties, "vkGetPhysicalDeviceMemoryProperties") ||
            !load_iproc(vkGetPhysicalDeviceQueueFamilyProperties, "vkGetPhysicalDeviceQueueFamilyProperties") ||
            !load_iproc(vkEnumerateDeviceExtensionProperties, "vkEnumerateDeviceExtensionProperties") ||
            !load_iproc(vkCreateDevice, "vkCreateDevice") ||
            !load_iproc(vkGetDeviceProcAddr, "vkGetDeviceProcAddr")) {
            return;
        }

        std::uint32_t dev_count = 0;
        if (vkEnumeratePhysicalDevices(instance, &dev_count, nullptr) != VK_SUCCESS || !dev_count) return;
        std::vector<VkPhysicalDevice> devs(dev_count);
        if (vkEnumeratePhysicalDevices(instance, &dev_count, devs.data()) != VK_SUCCESS || !dev_count) return;

        int best_score = -1;
        std::uint32_t best_qfam = 0;
        VkPhysicalDeviceProperties best_props{};
        for (auto d : devs) {
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(d, &props);
            // Native shaders use either 256x1 or 16x16 workgroups.
            if (props.limits.maxComputeWorkGroupInvocations < 256 ||
                props.limits.maxComputeWorkGroupSize[0] < 256 ||
                props.limits.maxComputeWorkGroupSize[1] < 16) continue;
            std::uint32_t qcount = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(d, &qcount, nullptr);
            if (!qcount) continue;
            std::vector<VkQueueFamilyProperties> qprops(qcount);
            vkGetPhysicalDeviceQueueFamilyProperties(d, &qcount, qprops.data());
            std::uint32_t chosen_q = ~std::uint32_t{0};
            for (std::uint32_t qi = 0; qi < qcount; ++qi) {
                if ((qprops[qi].queueFlags & VK_QUEUE_COMPUTE_BIT) && qprops[qi].queueCount > 0) {
                    chosen_q = qi;
                    break;
                }
            }
            if (chosen_q == ~std::uint32_t{0}) continue;
            // Prefer discrete GPU (deviceType == 2), then integrated (1), else any compute device
            const int score = props.deviceType == 2 ? 100 : props.deviceType == 1 ? 50 : 10;
            if (score > best_score) {
                best_score = score;
                phys = d;
                best_qfam = chosen_q;
                best_props = props;
            }
        }
        if (!phys) return;

        queue_family = best_qfam;
        api_version = best_props.apiVersion;
        limits = best_props.limits;
        device_name = best_props.deviceName;
        vkGetPhysicalDeviceMemoryProperties(phys, &mem_props);

        VkPhysicalDeviceFeatures2 feats2{};
        feats2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        vkGetPhysicalDeviceFeatures2(phys, &feats2);
        has_float64 = feats2.features.fields[39] != 0;

        std::uint32_t ext_count = 0;
        bool ext_float_controls = false;
        if (vkEnumerateDeviceExtensionProperties(phys, nullptr, &ext_count, nullptr) == VK_SUCCESS && ext_count) {
            std::vector<VkExtensionProperties> exts(ext_count);
            if (vkEnumerateDeviceExtensionProperties(phys, nullptr, &ext_count, exts.data()) == VK_SUCCESS) {
                for (const auto& e : exts) {
                    if (std::strcmp(e.extensionName, "VK_KHR_shader_float_controls") == 0) {
                        ext_float_controls = true;
                        break;
                    }
                }
            }
        }
        if (ext_float_controls || api_version >= VK_MAKE_VERSION(1, 2, 0)) {
            VkPhysicalDeviceFloatControlsProperties fcp{};
            fcp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES;
            VkPhysicalDeviceProperties2 props2{};
            props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            props2.pNext = &fcp;
            vkGetPhysicalDeviceProperties2(phys, &props2);
            has_float_controls = true;
            denorm_preserve_f32 = fcp.shaderDenormPreserveFloat32 != 0;
            rte_f32 = fcp.shaderRoundingModeRTEFloat32 != 0;
        }

        const float priority = 1.0f;
        const VkDeviceQueueCreateInfo qci{
            VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, queue_family, 1, &priority
        };
        VkPhysicalDeviceFeatures enabled_features{};
        if (has_float64) enabled_features.fields[39] = 1;
        const VkDeviceCreateInfo dci{
            VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, nullptr, 0, 1, &qci, 0, nullptr, 0, nullptr,
            has_float64 ? &enabled_features : nullptr
        };
        if (vkCreateDevice(phys, &dci, nullptr, &device) != VK_SUCCESS || !device) return;

        if (!load_dproc(vkDestroyDevice, "vkDestroyDevice") ||
            !load_dproc(vkGetDeviceQueue, "vkGetDeviceQueue") ||
            !load_dproc(vkCreateShaderModule, "vkCreateShaderModule") ||
            !load_dproc(vkDestroyShaderModule, "vkDestroyShaderModule") ||
            !load_dproc(vkCreateDescriptorSetLayout, "vkCreateDescriptorSetLayout") ||
            !load_dproc(vkDestroyDescriptorSetLayout, "vkDestroyDescriptorSetLayout") ||
            !load_dproc(vkCreatePipelineLayout, "vkCreatePipelineLayout") ||
            !load_dproc(vkDestroyPipelineLayout, "vkDestroyPipelineLayout") ||
            !load_dproc(vkCreateComputePipelines, "vkCreateComputePipelines") ||
            !load_dproc(vkDestroyPipeline, "vkDestroyPipeline") ||
            !load_dproc(vkCreateDescriptorPool, "vkCreateDescriptorPool") ||
            !load_dproc(vkDestroyDescriptorPool, "vkDestroyDescriptorPool") ||
            !load_dproc(vkAllocateDescriptorSets, "vkAllocateDescriptorSets") ||
            !load_dproc(vkUpdateDescriptorSets, "vkUpdateDescriptorSets") ||
            !load_dproc(vkCreateBuffer, "vkCreateBuffer") ||
            !load_dproc(vkDestroyBuffer, "vkDestroyBuffer") ||
            !load_dproc(vkGetBufferMemoryRequirements, "vkGetBufferMemoryRequirements") ||
            !load_dproc(vkAllocateMemory, "vkAllocateMemory") ||
            !load_dproc(vkFreeMemory, "vkFreeMemory") ||
            !load_dproc(vkBindBufferMemory, "vkBindBufferMemory") ||
            !load_dproc(vkMapMemory, "vkMapMemory") ||
            !load_dproc(vkUnmapMemory, "vkUnmapMemory") ||
            !load_dproc(vkCreateCommandPool, "vkCreateCommandPool") ||
            !load_dproc(vkDestroyCommandPool, "vkDestroyCommandPool") ||
            !load_dproc(vkAllocateCommandBuffers, "vkAllocateCommandBuffers") ||
            !load_dproc(vkFreeCommandBuffers, "vkFreeCommandBuffers") ||
            !load_dproc(vkBeginCommandBuffer, "vkBeginCommandBuffer") ||
            !load_dproc(vkEndCommandBuffer, "vkEndCommandBuffer") ||
            !load_dproc(vkCmdBindPipeline, "vkCmdBindPipeline") ||
            !load_dproc(vkCmdBindDescriptorSets, "vkCmdBindDescriptorSets") ||
            !load_dproc(vkCmdPushConstants, "vkCmdPushConstants") ||
            !load_dproc(vkCmdPipelineBarrier, "vkCmdPipelineBarrier") ||
            !load_dproc(vkCmdDispatch, "vkCmdDispatch") ||
            !load_dproc(vkQueueSubmit, "vkQueueSubmit") ||
            !load_dproc(vkQueueWaitIdle, "vkQueueWaitIdle")) {
            return;
        }

        vkGetDeviceQueue(device, queue_family, 0, &queue);
        const VkCommandPoolCreateInfo cpci{
            VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
            VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, queue_family
        };
        if (vkCreateCommandPool(device, &cpci, nullptr, &cmd_pool) != VK_SUCCESS || !cmd_pool) return;
        ready = true;
    }
};

VulkanDevice& vk_device() {
#ifdef _WIN32
    // Keep the Vulkan instance/device alive until OS process teardown to avoid
    // NVIDIA ICD thread-teardown races during DLL_PROCESS_DETACH of _core.pyd.
    static VulkanDevice* instance = new VulkanDevice();
    return *instance;
#else
    static VulkanDevice instance;
    return instance;
#endif
}

struct ScopedBuffer {
    VulkanDevice& dev;
    VkBuffer buf = 0;
    VkDeviceMemory mem = 0;
    VkDeviceSize size = 0;

    explicit ScopedBuffer(VulkanDevice& d) : dev(d) {}
    ScopedBuffer(const ScopedBuffer&) = delete;
    ScopedBuffer& operator=(const ScopedBuffer&) = delete;
    ~ScopedBuffer() {
        if (buf) dev.vkDestroyBuffer(dev.device, buf, nullptr);
        if (mem) dev.vkFreeMemory(dev.device, mem, nullptr);
    }

    bool create(VkDeviceSize bytes) {
        size = std::max<VkDeviceSize>(bytes, 16);
        // All of our storage descriptors bind the whole buffer.
        if (size > dev.limits.maxStorageBufferRange) return false;
        const VkBufferCreateInfo bci{
            VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr
        };
        if (dev.vkCreateBuffer(dev.device, &bci, nullptr, &buf) != VK_SUCCESS) return false;
        VkMemoryRequirements req{};
        dev.vkGetBufferMemoryRequirements(dev.device, buf, &req);
        std::uint32_t mtype = dev.find_memory_type(
            req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (mtype == ~std::uint32_t{0}) return false;
        const VkMemoryAllocateInfo mai{
            VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size, mtype
        };
        if (dev.vkAllocateMemory(dev.device, &mai, nullptr, &mem) != VK_SUCCESS) return false;
        return dev.vkBindBufferMemory(dev.device, buf, mem, 0) == VK_SUCCESS;
    }

    bool upload(const void* src, std::size_t n) {
        void* mapped = nullptr;
        if (dev.vkMapMemory(dev.device, mem, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS) return false;
        if (n) std::memcpy(mapped, src, n);
        dev.vkUnmapMemory(dev.device, mem);
        return true;
    }
    bool zero(std::size_t n) {
        void* mapped = nullptr;
        if (dev.vkMapMemory(dev.device, mem, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS) return false;
        if (n) std::memset(mapped, 0, n);
        dev.vkUnmapMemory(dev.device, mem);
        return true;
    }
    bool download(void* dst, std::size_t n) {
        void* mapped = nullptr;
        if (dev.vkMapMemory(dev.device, mem, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS) return false;
        if (n) std::memcpy(dst, mapped, n);
        dev.vkUnmapMemory(dev.device, mem);
        return true;
    }
};

struct ScopedPipeline {
    VulkanDevice& dev;
    VkShaderModule mod = 0;
    VkDescriptorSetLayout dsl = 0;
    VkPipelineLayout pl = 0;
    VkPipeline pipe = 0;

    explicit ScopedPipeline(VulkanDevice& d) : dev(d) {}
    ScopedPipeline(const ScopedPipeline&) = delete;
    ScopedPipeline& operator=(const ScopedPipeline&) = delete;
    ~ScopedPipeline() {
        if (pipe) dev.vkDestroyPipeline(dev.device, pipe, nullptr);
        if (pl) dev.vkDestroyPipelineLayout(dev.device, pl, nullptr);
        if (dsl) dev.vkDestroyDescriptorSetLayout(dev.device, dsl, nullptr);
        if (mod) dev.vkDestroyShaderModule(dev.device, mod, nullptr);
    }

    bool build(std::span<const std::uint32_t> spv, std::uint32_t bindings, std::uint32_t push_bytes) {
        const VkShaderModuleCreateInfo smci{
            VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, spv.size_bytes(), spv.data()
        };
        if (dev.vkCreateShaderModule(dev.device, &smci, nullptr, &mod) != VK_SUCCESS) return false;
        std::vector<VkDescriptorSetLayoutBinding> b(bindings);
        for (std::uint32_t i = 0; i < bindings; ++i) {
            b[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        }
        const VkDescriptorSetLayoutCreateInfo dslci{
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, bindings, b.data()
        };
        if (dev.vkCreateDescriptorSetLayout(dev.device, &dslci, nullptr, &dsl) != VK_SUCCESS) return false;
        const VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes};
        const VkPipelineLayoutCreateInfo plci{
            VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl,
            push_bytes ? 1u : 0u, push_bytes ? &pcr : nullptr
        };
        if (dev.vkCreatePipelineLayout(dev.device, &plci, nullptr, &pl) != VK_SUCCESS) return false;
        const VkComputePipelineCreateInfo cpci{
            VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
             VK_SHADER_STAGE_COMPUTE_BIT, mod, "main", nullptr},
            pl, 0, -1
        };
        return dev.vkCreateComputePipelines(dev.device, 0, 1, &cpci, nullptr, &pipe) == VK_SUCCESS;
    }
};

std::size_t dtype_bytes(DType t) noexcept {
    return t == DType::f32 ? sizeof(float) : t == DType::f64 ? sizeof(double) : 1;
}

bool vulkan_chain_supported(const VulkanDevice& dev, View input, std::span<const Transform> ops, View& out_spec) {
    if (ops.empty() || !input.valid_shape() || !input.data) return false;
    try {
        out_spec = ImageEngine::output_spec(input, ops);
    } catch (...) {
        return false;
    }
    const std::size_t rank = input.rank();
    if (rank > 2) return false;
    const std::size_t max_pixels = static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) / 4;
    if (input.height > max_pixels / input.width) return false;
    const auto pixels = input.height * input.width;
    const auto max_bytes = dev.limits.maxStorageBufferRange;
    if (pixels > max_bytes / std::max(sizeof(std::uint32_t), input.channels * dtype_bytes(input.dtype))) return false;
    const bool tiled = dev.fits_grid((input.width + 15) / 16, (input.height + 15) / 16);

    DType cur = input.dtype;
    if (cur == DType::f64) return false;
    bool used_integral = false;

    for (const auto& t : ops) {
        switch (t.op) {
        case Op::rgb2gray:
            if (cur != DType::f32) return false;
            break;
        case Op::gaussian:
            if (t.precision == GaussianPrecision::precise) return false;
            if (cur != DType::f32 || rank != 2 || !tiled) return false;
            break;
        case Op::sobel:
        case Op::prewitt:
        case Op::scharr:
            if (cur != DType::f32 || rank != 2 || !tiled) return false;
            break;
        case Op::cast_f32:
            if (cur == DType::f64 && !used_integral) return false;
            if (cur != DType::u8 && cur != DType::f32 && cur != DType::f64) return false;
            cur = DType::f32;
            break;
        case Op::cast_f64:
            return false;
        case Op::scale:
        case Op::add:
        case Op::clamp:
            if (cur != DType::f32) return false;
            break;
        case Op::invert:
            if (cur != DType::u8 && cur != DType::f32 && cur != DType::boolean) return false;
            break;
        case Op::greater:
            if (cur == DType::f64 && !used_integral) return false;
            if (cur != DType::u8 && cur != DType::f32 && cur != DType::boolean && cur != DType::f64) return false;
            cur = DType::boolean;
            break;
        case Op::box_filter:
            if (cur != DType::f32 || rank > 2) return false;
            if (t.parameter >= 1.0 && t.parameter < 129.0 && !tiled) return false;
            break;
        case Op::iir_gaussian:
            if (cur != DType::f32 || rank > 2) return false;
            if (t.parameter > 0.0 && (t.parameter < 0.5 || !dev.has_float64 ||
                                      pixels > max_bytes / (2 * sizeof(double)))) return false;
            break;
        case Op::remap:
            if (rank != 2 || !tiled || (cur != DType::f32 && cur != DType::u8)) return false;
            if (t.aux_order != 0 && t.aux_order != 1) return false;
            if (t.aux_dtype != DType::f32 && (!dev.has_float64 || t.aux_dtype != DType::f64)) return false;
            if (pixels > max_bytes / dtype_bytes(t.aux_dtype)) return false;
            break;
        case Op::parabolic_envelope:
            if (cur != DType::f32 || rank > 2 || !dev.has_float64) return false;
            if (pixels + std::max(input.height, input.width) > max_bytes / sizeof(double)) return false;
            break;
        case Op::integral:
            if (rank > 2 || !dev.has_float64 || pixels > max_bytes / sizeof(double)) return false;
            if (cur != DType::u8 && cur != DType::f32 && cur != DType::boolean && cur != DType::f64) return false;
            cur = DType::f64;
            used_integral = true;
            break;
        case Op::binary_pointwise: {
            if (cur != DType::f32 && !(cur == DType::u8 && dev.has_float64)) return false;
            const bool need_f64 = (cur == DType::u8 || t.aux_dtype == DType::f64);
            if (need_f64 && (!dev.has_float64 || pixels > max_bytes / sizeof(double))) return false;
            if (need_f64) cur = DType::f64;
            break;
        }
        default:
            return false;
        }
    }
    return cur != DType::f64 || used_integral || out_spec.dtype == DType::f64;
}

bool disjoint_output(View input, std::span<const Transform> ops, View out_spec, const void* output) {
    if (!output) return false;
    const auto dst = reinterpret_cast<std::uintptr_t>(output);
    const auto align = dtype_bytes(out_spec.dtype);
    const auto pixels = input.height * input.width;
    const auto out_bytes = out_spec.height * out_spec.width * out_spec.channels * align;
    const auto in_bytes = pixels * input.channels * dtype_bytes(input.dtype);
    if (dst % align != 0 || out_bytes - 1 > std::numeric_limits<std::uintptr_t>::max() - dst) return false;
    const auto sep = [](std::uintptr_t a, std::size_t n, std::uintptr_t b, std::size_t m) {
        return a < b ? b - a >= n : a - b >= m;
    };
    if (!sep(dst, out_bytes, reinterpret_cast<std::uintptr_t>(input.data), in_bytes) ||
        !sep(dst, out_bytes, reinterpret_cast<std::uintptr_t>(ops.data()), ops.size_bytes())) {
        return false;
    }
    for (const auto& t : ops) {
        if (t.op == Op::remap) {
            const auto mb = pixels * dtype_bytes(t.aux_dtype);
            if (!sep(dst, out_bytes, reinterpret_cast<std::uintptr_t>(t.aux_a), mb) ||
                !sep(dst, out_bytes, reinterpret_cast<std::uintptr_t>(t.aux_b), mb))
                return false;
        } else if (t.op == Op::binary_pointwise) {
            const auto ab = pixels * dtype_bytes(t.aux_dtype);
            if (!sep(dst, out_bytes, reinterpret_cast<std::uintptr_t>(t.aux_a), ab))
                return false;
        }
    }
    return true;
}

} // namespace

// FORMAL_PIN_START:VULKAN_DISPATCH_BOUNDS
inline std::size_t vulkan_dispatch_groups_1d(std::size_t pixels) noexcept {
    return (pixels + 255u) / 256u;
}
inline std::size_t vulkan_packed_mask_bytes(std::size_t pixels) noexcept {
    return vulkan_dispatch_groups_1d(pixels) * 8u * sizeof(std::uint32_t);
}
// FORMAL_PIN_END:VULKAN_DISPATCH_BOUNDS

bool vulkan_available() { return vk_device().available(); }

std::string vulkan_name() {
    auto& d = vk_device();
    return d.available() ? d.device_name : std::string{};
}

bool vulkan_supports(View input, std::span<const Transform> ops) {
    auto& dev = vk_device();
    if (!dev.available()) return false;
    View out_spec;
    return vulkan_chain_supported(dev, input, ops, out_spec);
}

bool vulkan_run(View input, std::span<const Transform> ops, void* output) {
    auto& dev = vk_device();
    if (!dev.available()) return false;
    View out_spec;
    if (!vulkan_chain_supported(dev, input, ops, out_spec)) return false;
    if (!disjoint_output(input, ops, out_spec, output)) return false;

    const std::size_t pixels = input.height * input.width;
    const std::size_t in_bytes = pixels * input.channels * dtype_bytes(input.dtype);

    struct StageDesc {
        enum Kind {
            pointwise, rgb2gray, gradient, gaussian_h, gaussian_v,
            box_h, box_v, iir_h, iir_v, remap, parabolic_h, parabolic_v,
            integral_col, integral_row, binary_pointwise
        } kind = pointwise;
        DispatchGrid grid{};
        DType in_type = DType::f32;
        DType out_type = DType::f32;
        DType aux_type = DType::f32;
        BinaryOp binary_op = BinaryOp::sub;
        std::size_t first = 0, count = 0;
        int radius = 0;
        int reflect = 0;
        int aux_order = 1;
        float smooth_a = 0.0f, smooth_b = 0.0f;
        double param = 0.0;
        std::vector<float> weights{};
        std::vector<double> dparams{};
        const void* aux_ptr_a = nullptr;
        const void* aux_ptr_b = nullptr;
        std::size_t aux_buf_a = std::dynamic_extent;
        std::size_t aux_buf_b = std::dynamic_extent;
        bool pack_mask = false;
        bool packed_bytes_in = false;
    };

    std::vector<StageDesc> stages;
    DType cur = input.dtype;
    bool needs_f64_slot = (out_spec.dtype == DType::f64);
    std::size_t max_scratch_bytes = 0;
    std::size_t max_v_bytes = 0;

    auto is_standalone_op = [](Op op) {
        return op == Op::rgb2gray || op == Op::sobel || op == Op::prewitt || op == Op::scharr ||
               op == Op::gaussian || op == Op::box_filter || op == Op::iir_gaussian ||
               op == Op::remap || op == Op::parabolic_envelope || op == Op::integral ||
               op == Op::binary_pointwise;
    };

    for (std::size_t idx = 0; idx < ops.size();) {
        const auto& t = ops[idx];
        if (t.op == Op::rgb2gray) {
            StageDesc st{};
            st.kind = StageDesc::rgb2gray;
            st.in_type = DType::f32;
            st.out_type = DType::f32;
            st.first = idx;
            st.count = 1;
            stages.push_back(std::move(st));
            cur = DType::f32;
            ++idx;
        } else if (t.op == Op::sobel || t.op == Op::prewitt || t.op == Op::scharr) {
            const float a = t.op == Op::sobel ? 0.25f : t.op == Op::prewitt ? (1.0f / 3.0f) : (3.0f / 16.0f);
            const float b = t.op == Op::sobel ? 0.50f : t.op == Op::prewitt ? (1.0f / 3.0f) : (10.0f / 16.0f);
            StageDesc st{};
            st.kind = StageDesc::gradient;
            st.in_type = DType::f32;
            st.out_type = DType::f32;
            st.first = idx;
            st.count = 1;
            st.smooth_a = a;
            st.smooth_b = b;
            stages.push_back(std::move(st));
            cur = DType::f32;
            ++idx;
        } else if (t.op == Op::gaussian) {
            const int r = t.parameter <= 1e-15 ? 0 : static_cast<int>(std::floor(t.parameter * t.truncate + 0.5));
            if (r > 0) {
                std::vector<double> w_d(static_cast<std::size_t>(r) + 1);
                slimcv::detail::gaussian_half_kernel(w_d.data(), r, t.parameter);
                std::vector<float> w_f(w_d.size());
                for (std::size_t k = 0; k < w_d.size(); ++k) w_f[k] = static_cast<float>(w_d[k]);
                StageDesc s0{};
                s0.kind = StageDesc::gaussian_h;
                s0.in_type = DType::f32;
                s0.out_type = DType::f32;
                s0.first = idx;
                s0.count = 1;
                s0.radius = r;
                s0.reflect = (t.border == Border::reflect);
                s0.weights = w_f;
                StageDesc s1{};
                s1.kind = StageDesc::gaussian_v;
                s1.in_type = DType::f32;
                s1.out_type = DType::f32;
                s1.first = idx;
                s1.count = 1;
                s1.radius = r;
                s1.reflect = (t.border == Border::reflect);
                s1.weights = std::move(w_f);
                stages.push_back(std::move(s0));
                stages.push_back(std::move(s1));
            }
            cur = DType::f32;
            ++idx;
        } else if (t.op == Op::box_filter) {
            const int r = static_cast<int>(std::floor(t.parameter));
            if (r > 0) {
                if (input.height > 1) {
                    StageDesc sv{};
                    sv.kind = StageDesc::box_v;
                    sv.in_type = DType::f32;
                    sv.out_type = DType::f32;
                    sv.first = idx;
                    sv.count = 1;
                    sv.radius = r;
                    sv.reflect = (t.border == Border::reflect);
                    stages.push_back(std::move(sv));
                }
                if (input.width > 1 || input.height == 1) {
                    StageDesc sh{};
                    sh.kind = StageDesc::box_h;
                    sh.in_type = DType::f32;
                    sh.out_type = DType::f32;
                    sh.first = idx;
                    sh.count = 1;
                    sh.radius = r;
                    sh.reflect = (t.border == Border::reflect);
                    stages.push_back(std::move(sh));
                }
            }
            cur = DType::f32;
            ++idx;
        } else if (t.op == Op::iir_gaussian) {
            if (t.parameter > 0.0) {
                std::vector<double> params(14);
                make_vk_yvv_params(t.parameter, params.data());
                max_scratch_bytes = std::max(max_scratch_bytes, 2u * pixels * sizeof(double));
                if (input.width > 1 || input.height == 1) {
                    StageDesc sh{};
                    sh.kind = StageDesc::iir_h;
                    sh.in_type = DType::f32;
                    sh.out_type = DType::f32;
                    sh.first = idx;
                    sh.count = 1;
                    sh.dparams = params;
                    stages.push_back(std::move(sh));
                }
                if (input.height > 1) {
                    StageDesc sv{};
                    sv.kind = StageDesc::iir_v;
                    sv.in_type = DType::f32;
                    sv.out_type = DType::f32;
                    sv.first = idx;
                    sv.count = 1;
                    sv.dparams = std::move(params);
                    stages.push_back(std::move(sv));
                }
            }
            cur = DType::f32;
            ++idx;
        } else if (t.op == Op::remap) {
            StageDesc st{};
            st.kind = StageDesc::remap;
            st.in_type = cur;
            st.out_type = cur;
            st.aux_type = t.aux_dtype;
            st.first = idx;
            st.count = 1;
            st.reflect = (t.border == Border::reflect);
            st.aux_order = t.aux_order;
            st.param = t.aux_cval;
            st.aux_ptr_a = t.aux_a;
            st.aux_ptr_b = t.aux_b;
            stages.push_back(std::move(st));
            ++idx;
        } else if (t.op == Op::parabolic_envelope) {
            const std::size_t max_lines = std::max(input.height, input.width);
            max_v_bytes = std::max(max_v_bytes, pixels * sizeof(std::int32_t));
            max_scratch_bytes = std::max(max_scratch_bytes, (pixels + max_lines) * sizeof(double));
            if (input.width > 1 || input.height == 1) {
                StageDesc sh{};
                sh.kind = StageDesc::parabolic_h;
                sh.in_type = DType::f32;
                sh.out_type = DType::f32;
                sh.first = idx;
                sh.count = 1;
                sh.aux_order = t.aux_order;
                sh.param = t.parameter;
                stages.push_back(std::move(sh));
            }
            if (input.height > 1) {
                StageDesc sv{};
                sv.kind = StageDesc::parabolic_v;
                sv.in_type = DType::f32;
                sv.out_type = DType::f32;
                sv.first = idx;
                sv.count = 1;
                sv.aux_order = t.aux_order;
                sv.param = t.parameter;
                stages.push_back(std::move(sv));
            }
            cur = DType::f32;
            ++idx;
        } else if (t.op == Op::integral) {
            needs_f64_slot = true;
            if (input.height > 1) {
                StageDesc sc{};
                sc.kind = StageDesc::integral_col;
                sc.in_type = cur;
                sc.out_type = DType::f64;
                sc.first = idx;
                sc.count = 1;
                stages.push_back(std::move(sc));
                cur = DType::f64;
            }
            if (input.width > 1 || input.height == 1) {
                StageDesc sr{};
                sr.kind = StageDesc::integral_row;
                sr.in_type = cur;
                sr.out_type = DType::f64;
                sr.first = idx;
                sr.count = 1;
                stages.push_back(std::move(sr));
                cur = DType::f64;
            }
            ++idx;
        } else if (t.op == Op::binary_pointwise) {
            const DType stage_out = (cur == DType::u8 || t.aux_dtype == DType::f64) ? DType::f64 : cur;
            if (stage_out == DType::f64 || t.aux_dtype == DType::f64) needs_f64_slot = true;
            StageDesc st{};
            st.kind = StageDesc::binary_pointwise;
            st.in_type = cur;
            st.out_type = stage_out;
            st.aux_type = t.aux_dtype;
            st.binary_op = t.binary_op;
            st.first = idx;
            st.count = 1;
            st.aux_ptr_a = t.aux_a;
            stages.push_back(std::move(st));
            cur = stage_out;
            ++idx;
        } else {
            const std::size_t start = idx;
            const DType stage_in = cur;
            if (stage_in == DType::f64) needs_f64_slot = true;
            while (idx < ops.size() && !is_standalone_op(ops[idx].op)) {
                if (ops[idx].op == Op::cast_f32) cur = DType::f32;
                else if (ops[idx].op == Op::greater) cur = DType::boolean;
                ++idx;
            }
            StageDesc st{};
            st.kind = StageDesc::pointwise;
            st.in_type = stage_in;
            st.out_type = cur;
            st.first = start;
            st.count = idx - start;
            stages.push_back(std::move(st));
        }
    }

    if (stages.empty()) {
        std::memcpy(output, input.data, in_bytes);
        return true;
    }

    for (std::size_t i = 0; i < stages.size(); ++i) {
        stages[i].packed_bytes_in = (i == 0);
    }

    // Enable workgroup mask packing when the final stage outputs boolean and packing saves bytes.
    const std::size_t groups_1d = vulkan_dispatch_groups_1d(pixels);
    const std::size_t packed_bytes = vulkan_packed_mask_bytes(pixels);
    if (stages.back().kind == StageDesc::pointwise && stages.back().out_type == DType::boolean &&
        packed_bytes < pixels) {
        stages.back().pack_mask = true;
    }

    std::lock_guard lock(dev.exec_mutex);

    const std::size_t min_f64 = needs_f64_slot ? pixels * sizeof(double) : 0u;
    const std::size_t slot_bytes = std::max({in_bytes, pixels * sizeof(std::uint32_t), packed_bytes, min_f64});
    ScopedBuffer buf_a(dev), buf_b(dev), buf_flag(dev);
    if (!buf_a.create(slot_bytes) || !buf_b.create(slot_bytes) || !buf_flag.create(16)) return false;
    if (!buf_a.upload(input.data, in_bytes) || !buf_flag.zero(16)) return false;

    ScopedBuffer buf_scratch(dev), buf_v(dev);
    if (max_scratch_bytes && !buf_scratch.create(max_scratch_bytes)) return false;
    if (max_v_bytes && !buf_v.create(max_v_bytes)) return false;

    std::vector<std::unique_ptr<ScopedBuffer>> aux_bufs;
    auto push_aux = [&](const void* src, std::size_t nbytes) -> std::size_t {
        auto b = std::make_unique<ScopedBuffer>(dev);
        if (!b->create(nbytes) || !b->upload(src, nbytes)) return std::dynamic_extent;
        aux_bufs.push_back(std::move(b));
        return aux_bufs.size() - 1;
    };

    for (auto& s : stages) {
        if (!s.weights.empty()) {
            s.aux_buf_a = push_aux(s.weights.data(), s.weights.size() * sizeof(float));
            if (s.aux_buf_a == std::dynamic_extent) return false;
        } else if (!s.dparams.empty()) {
            s.aux_buf_a = push_aux(s.dparams.data(), s.dparams.size() * sizeof(double));
            if (s.aux_buf_a == std::dynamic_extent) return false;
        } else if (s.kind == StageDesc::remap) {
            const std::size_t map_bytes = pixels * dtype_bytes(s.aux_type);
            s.aux_buf_a = push_aux(s.aux_ptr_a, map_bytes);
            s.aux_buf_b = push_aux(s.aux_ptr_b, map_bytes);
            if (s.aux_buf_a == std::dynamic_extent || s.aux_buf_b == std::dynamic_extent) return false;
        } else if (s.kind == StageDesc::binary_pointwise) {
            const std::size_t abytes = pixels * dtype_bytes(s.aux_type);
            s.aux_buf_a = push_aux(s.aux_ptr_a, abytes);
            if (s.aux_buf_a == std::dynamic_extent) return false;
        }
    }

    const auto linear_grid = [&](std::size_t groups) -> DispatchGrid {
        const auto max_x = dev.limits.maxComputeWorkGroupCount[0];
        if (groups <= max_x) return {static_cast<std::uint32_t>(groups), 1};
        // Balance rows to leave fewer than 'rows' padding groups. Even the
        // largest accepted image needs <= 33 rows at Vulkan's minimum 65535.
        const auto rows = (groups - 1) / max_x + 1;
        return {static_cast<std::uint32_t>((groups + rows - 1) / rows), static_cast<std::uint32_t>(rows)};
    };
    const auto pixel_grid = linear_grid(groups_1d);
    const auto line_grid = [&](bool horizontal) {
        return linear_grid(vulkan_dispatch_groups_1d(horizontal ? input.height : input.width));
    };
    const DispatchGrid tile_grid{static_cast<std::uint32_t>((input.width + 15) / 16),
                                 static_cast<std::uint32_t>((input.height + 15) / 16)};

    std::vector<std::unique_ptr<ScopedPipeline>> pipes;
    pipes.reserve(stages.size());
    for (auto& s : stages) {
        auto p = std::make_unique<ScopedPipeline>(dev);
        std::vector<std::uint32_t> spv;
        std::uint32_t bindings = 3, push_bytes = 4;
        switch (s.kind) {
        case StageDesc::pointwise:
            s.grid = pixel_grid;
            spv = emit_pointwise_spv(s.in_type, s.out_type, ops.subspan(s.first, s.count),
                                     s.pack_mask, s.packed_bytes_in, s.grid);
            bindings = 3; push_bytes = 4;
            break;
        case StageDesc::rgb2gray:
            s.grid = pixel_grid;
            spv = emit_rgb2gray_f32_spv(s.grid);
            bindings = 3; push_bytes = 4;
            break;
        case StageDesc::gradient:
            s.grid = tile_grid;
            spv = emit_gradient_2d_f32_spv();
            bindings = 3; push_bytes = 16;
            break;
        case StageDesc::gaussian_h:
        case StageDesc::gaussian_v:
            s.grid = tile_grid;
            spv = emit_gaussian_1d_f32_spv();
            bindings = 4; push_bytes = 20;
            break;
        case StageDesc::box_h:
        case StageDesc::box_v:
            s.grid = s.radius > 128 ? line_grid(s.kind == StageDesc::box_h) : tile_grid;
            spv = (s.radius > 128) ? emit_box_1d_line_f32_spv(dev.has_float64, s.grid)
                                   : emit_box_1d_f32_spv(dev.has_float64);
            bindings = 3; push_bytes = 20;
            break;
        case StageDesc::iir_h:
        case StageDesc::iir_v:
            s.grid = line_grid(s.kind == StageDesc::iir_h);
            spv = emit_iir_yvv_1d_f32_spv(s.grid);
            bindings = 5; push_bytes = 12;
            break;
        case StageDesc::remap: {
            const bool use_f64 = dev.has_float64 || (s.aux_type == DType::f64);
            s.grid = tile_grid;
            spv = emit_remap_2d_spv(s.in_type, s.aux_type, s.aux_order, s.reflect != 0,
                                    s.packed_bytes_in, use_f64);
            bindings = 5; push_bytes = use_f64 ? 24u : 12u;
            break;
        }
        case StageDesc::parabolic_h:
        case StageDesc::parabolic_v:
            s.grid = line_grid(s.kind == StageDesc::parabolic_h);
            spv = emit_parabolic_1d_f32_spv(s.grid);
            bindings = 5; push_bytes = 24;
            break;
        case StageDesc::integral_col:
        case StageDesc::integral_row:
            s.grid = line_grid(s.kind == StageDesc::integral_row);
            spv = emit_integral_1d_spv(s.in_type, s.packed_bytes_in, s.grid);
            bindings = 3; push_bytes = 12;
            break;
        case StageDesc::binary_pointwise: {
            const bool use_f64 = dev.has_float64 &&
                (s.out_type == DType::f64 || s.in_type == DType::f64 || s.aux_type == DType::f64 ||
                 s.in_type == DType::u8 || s.aux_type == DType::u8);
            s.grid = pixel_grid;
            spv = emit_binary_pointwise_spv(s.in_type, s.aux_type, s.out_type, s.binary_op,
                                            s.packed_bytes_in, use_f64, s.grid);
            bindings = 4; push_bytes = 4;
            break;
        }
        }
        if (!p->build(spv, bindings, push_bytes)) return false;
        pipes.push_back(std::move(p));
    }

    // Allocate descriptor pool and one descriptor set per stage.
    const VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, static_cast<std::uint32_t>(stages.size() * 5)};
    const VkDescriptorPoolCreateInfo dpci{
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0,
        static_cast<std::uint32_t>(stages.size()), 1, &pool_size
    };
    VkDescriptorPool dpool = 0;
    if (dev.vkCreateDescriptorPool(dev.device, &dpci, nullptr, &dpool) != VK_SUCCESS) return false;
    struct PoolGuard {
        VulkanDevice& d; VkDescriptorPool p;
        ~PoolGuard() { if (p) d.vkDestroyDescriptorPool(d.device, p, nullptr); }
    } pool_guard{dev, dpool};

    std::vector<VkDescriptorSet> dsets(stages.size(), 0);
    for (std::size_t i = 0; i < stages.size(); ++i) {
        const VkDescriptorSetAllocateInfo dsai{
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dpool, 1, &pipes[i]->dsl
        };
        if (dev.vkAllocateDescriptorSets(dev.device, &dsai, &dsets[i]) != VK_SUCCESS) return false;
    }

    VkCommandBuffer cmd = nullptr;
    const VkCommandBufferAllocateInfo cbai{
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, dev.cmd_pool, 0, 1
    };
    if (dev.vkAllocateCommandBuffers(dev.device, &cbai, &cmd) != VK_SUCCESS) return false;
    struct CmdGuard {
        VulkanDevice& d; VkCommandBuffer c;
        ~CmdGuard() { if (c) d.vkFreeCommandBuffers(d.device, d.cmd_pool, 1, &c); }
    } cmd_guard{dev, cmd};

    const VkCommandBufferBeginInfo cbbi{
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr
    };
    if (dev.vkBeginCommandBuffer(cmd, &cbbi) != VK_SUCCESS) return false;

    for (std::size_t i = 0; i < stages.size(); ++i) {
        const auto& s = stages[i];
        VkBuffer src_b = (i % 2 == 0) ? buf_a.buf : buf_b.buf;
        VkBuffer dst_b = (i % 2 == 0) ? buf_b.buf : buf_a.buf;

        std::array<VkDescriptorBufferInfo, 5> infos{};
        std::array<VkWriteDescriptorSet, 5> writes{};
        std::uint32_t nb = 0;
        auto add_bind = [&](VkBuffer b) {
            infos[nb] = {b, 0, VK_WHOLE_SIZE};
            writes[nb] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets[i], nb, 0, 1,
                          VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &infos[nb], nullptr};
            ++nb;
        };

        if (s.kind == StageDesc::remap) {
            add_bind(src_b);
            add_bind(aux_bufs[s.aux_buf_a]->buf);
            add_bind(aux_bufs[s.aux_buf_b]->buf);
            add_bind(dst_b);
            add_bind(buf_flag.buf);
        } else if (s.kind == StageDesc::binary_pointwise) {
            add_bind(src_b);
            add_bind(aux_bufs[s.aux_buf_a]->buf);
            add_bind(dst_b);
            add_bind(buf_flag.buf);
        } else if (s.kind == StageDesc::iir_h || s.kind == StageDesc::iir_v) {
            add_bind(src_b);
            add_bind(dst_b);
            add_bind(buf_scratch.buf);
            add_bind(aux_bufs[s.aux_buf_a]->buf);
            add_bind(buf_flag.buf);
        } else if (s.kind == StageDesc::parabolic_h || s.kind == StageDesc::parabolic_v) {
            add_bind(src_b);
            add_bind(dst_b);
            add_bind(buf_v.buf);
            add_bind(buf_scratch.buf);
            add_bind(buf_flag.buf);
        } else {
            add_bind(src_b);
            add_bind(dst_b);
            if (s.kind == StageDesc::gaussian_h || s.kind == StageDesc::gaussian_v)
                add_bind(aux_bufs[s.aux_buf_a]->buf);
            add_bind(buf_flag.buf);
        }
        dev.vkUpdateDescriptorSets(dev.device, nb, writes.data(), 0, nullptr);

        dev.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes[i]->pipe);
        dev.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes[i]->pl, 0, 1, &dsets[i], 0, nullptr);

        if (s.kind == StageDesc::pointwise || s.kind == StageDesc::rgb2gray ||
            s.kind == StageDesc::binary_pointwise) {
            const std::uint32_t pc = static_cast<std::uint32_t>(pixels);
            dev.vkCmdPushConstants(cmd, pipes[i]->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &pc);
        } else if (s.kind == StageDesc::gradient) {
            struct { std::int32_t h, w; float a, b; } pc{
                static_cast<std::int32_t>(input.height), static_cast<std::int32_t>(input.width),
                s.smooth_a, s.smooth_b
            };
            dev.vkCmdPushConstants(cmd, pipes[i]->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, &pc);
        } else if (s.kind == StageDesc::gaussian_h || s.kind == StageDesc::gaussian_v) {
            struct { std::int32_t h, w, axis, radius, reflect; } pc{
                static_cast<std::int32_t>(input.height), static_cast<std::int32_t>(input.width),
                s.kind == StageDesc::gaussian_h ? 1 : 0, s.radius, s.reflect
            };
            dev.vkCmdPushConstants(cmd, pipes[i]->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 20, &pc);
        } else if (s.kind == StageDesc::box_h || s.kind == StageDesc::box_v) {
            const int axis = (s.kind == StageDesc::box_h) ? 1 : 0;
            struct { std::int32_t h, w, axis, radius, reflect; } pc{
                static_cast<std::int32_t>(input.height), static_cast<std::int32_t>(input.width),
                axis, s.radius, s.reflect
            };
            dev.vkCmdPushConstants(cmd, pipes[i]->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 20, &pc);
        } else if (s.kind == StageDesc::iir_h || s.kind == StageDesc::iir_v) {
            const int axis = (s.kind == StageDesc::iir_h) ? 1 : 0;
            struct { std::int32_t h, w, axis; } pc{
                static_cast<std::int32_t>(input.height), static_cast<std::int32_t>(input.width), axis
            };
            dev.vkCmdPushConstants(cmd, pipes[i]->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 12, &pc);
        } else if (s.kind == StageDesc::remap) {
            const bool use_f64 = dev.has_float64 || (s.aux_type == DType::f64);
            if (use_f64) {
                struct { std::int32_t h, w, pad0, pad1; double cval; } pc{
                    static_cast<std::int32_t>(input.height), static_cast<std::int32_t>(input.width),
                    0, 0, s.param
                };
                dev.vkCmdPushConstants(cmd, pipes[i]->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 24, &pc);
            } else {
                struct { std::int32_t h, w; float cval; } pc{
                    static_cast<std::int32_t>(input.height), static_cast<std::int32_t>(input.width),
                    static_cast<float>(s.param)
                };
                dev.vkCmdPushConstants(cmd, pipes[i]->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 12, &pc);
            }
        } else if (s.kind == StageDesc::parabolic_h || s.kind == StageDesc::parabolic_v) {
            const bool horiz = (s.kind == StageDesc::parabolic_h);
            const std::int32_t outer = horiz ? static_cast<std::int32_t>(input.height) : 1;
            const std::int32_t line_len = horiz ? static_cast<std::int32_t>(input.width) : static_cast<std::int32_t>(input.height);
            const std::int32_t inner = horiz ? 1 : static_cast<std::int32_t>(input.width);
            struct { std::int32_t outer, line_len, inner, lower_env; double scale; } pc{
                outer, line_len, inner, s.aux_order != 0 ? 1 : 0, s.param
            };
            dev.vkCmdPushConstants(cmd, pipes[i]->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 24, &pc);
        } else if (s.kind == StageDesc::integral_col || s.kind == StageDesc::integral_row) {
            const bool is_col = (s.kind == StageDesc::integral_col);
            const std::int32_t outer = is_col ? 1 : static_cast<std::int32_t>(input.height);
            const std::int32_t line_len = is_col ? static_cast<std::int32_t>(input.height) : static_cast<std::int32_t>(input.width);
            const std::int32_t inner = is_col ? static_cast<std::int32_t>(input.width) : 1;
            struct { std::int32_t outer, line_len, inner; } pc{outer, line_len, inner};
            dev.vkCmdPushConstants(cmd, pipes[i]->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 12, &pc);
        }

        dev.vkCmdDispatch(cmd, s.grid.x, s.grid.y, 1);
        if (i + 1 < stages.size()) {
            const VkMemoryBarrier mb{
                VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT
            };
            dev.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        }
    }

    if (dev.vkEndCommandBuffer(cmd) != VK_SUCCESS) return false;
    const VkSubmitInfo si{
        VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr
    };
    if (dev.vkQueueSubmit(dev.queue, 1, &si, 0) != VK_SUCCESS) return false;
    if (dev.vkQueueWaitIdle(dev.queue) != VK_SUCCESS) return false;

    std::uint32_t nan_flag = 0;
    if (!buf_flag.download(&nan_flag, sizeof(nan_flag))) return false;
    if (nan_flag != 0) return false;

    ScopedBuffer& final_buf = (stages.size() % 2 == 1) ? buf_b : buf_a;
    if (out_spec.dtype == DType::f64) {
        return final_buf.download(output, pixels * sizeof(double));
    }
    if (out_spec.dtype == DType::f32) {
        return final_buf.download(output, pixels * sizeof(float));
    }
    if (stages.back().pack_mask) {
        std::vector<std::uint32_t> words(groups_1d * 8);
        if (!final_buf.download(words.data(), words.size() * sizeof(std::uint32_t))) return false;
        auto* dst = static_cast<unsigned char*>(output);
        for (std::size_t i = 0; i < pixels; ++i) {
            dst[i] = static_cast<unsigned char>((words[i >> 5] >> (i & 31u)) & 1u);
        }
        return true;
    }
    std::vector<std::uint32_t> words(pixels);
    if (!final_buf.download(words.data(), pixels * sizeof(std::uint32_t))) return false;
    auto* dst = static_cast<unsigned char*>(output);
    for (std::size_t i = 0; i < pixels; ++i) {
        dst[i] = static_cast<unsigned char>(words[i]);
    }
    return true;
}

bool vulkan_dispatch_spv(
    const std::vector<std::uint32_t>& spv,
    std::span<const VulkanBufBinding> bindings,
    const void* push_data,
    std::size_t push_bytes,
    std::uint32_t gx,
    std::uint32_t gy,
    std::uint32_t gz,
    bool require_f64) {
    if (spv.empty() || gx == 0 || gy == 0 || gz == 0) return false;
    if (push_bytes > 0 && !push_data) return false;
    if (bindings.size() > 64u) return false;

    auto& dev = vk_device();
    if (!dev.available() || !dev.fits_grid(gx, gy, gz) || push_bytes > dev.limits.maxPushConstantsSize) return false;
    if (require_f64 && !dev.has_float64) return false;

    std::lock_guard lock(dev.exec_mutex);

    const PipelineCacheKey key{
        hash_spv_words(spv), spv.size(), bindings.size(), push_bytes
    };
    const CachedPipelineEntry* cached = nullptr;
    auto& bucket = dev.pipeline_cache[key];
    for (const auto& e : bucket) {
        if (e.spv == spv) {
            cached = &e;
            break;
        }
    }
    if (!cached) {
        ScopedPipeline sp(dev);
        if (!sp.build(spv, static_cast<std::uint32_t>(bindings.size()),
                      static_cast<std::uint32_t>(push_bytes))) {
            return false;
        }
        CachedPipelineEntry entry;
        entry.mod = sp.mod;
        entry.dsl = sp.dsl;
        entry.pl = sp.pl;
        entry.pipe = sp.pipe;
        entry.spv = spv;
        sp.mod = 0;
        sp.dsl = 0;
        sp.pl = 0;
        sp.pipe = 0;
        bucket.push_back(std::move(entry));
        cached = &bucket.back();
    }

    std::vector<std::unique_ptr<ScopedBuffer>> bufs;
    bufs.reserve(bindings.size());
    for (const auto& b : bindings) {
        auto buf = std::make_unique<ScopedBuffer>(dev);
        if (!buf->create(b.bytes)) return false;
        if (b.upload && b.bytes > 0) {
            if (!buf->upload(b.upload, b.bytes)) return false;
        }
        bufs.push_back(std::move(buf));
    }

    VkDescriptorPool dpool = 0;
    VkDescriptorSet dset = 0;
    struct PoolGuard {
        VulkanDevice& d; VkDescriptorPool p;
        ~PoolGuard() { if (p) d.vkDestroyDescriptorPool(d.device, p, nullptr); }
    } pool_guard{dev, 0};

    if (!bindings.empty()) {
        const VkDescriptorPoolSize pool_size{
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, static_cast<std::uint32_t>(bindings.size())
        };
        const VkDescriptorPoolCreateInfo dpci{
            VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 1, &pool_size
        };
        if (dev.vkCreateDescriptorPool(dev.device, &dpci, nullptr, &dpool) != VK_SUCCESS) return false;
        pool_guard.p = dpool;

        const VkDescriptorSetAllocateInfo dsai{
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dpool, 1, &cached->dsl
        };
        if (dev.vkAllocateDescriptorSets(dev.device, &dsai, &dset) != VK_SUCCESS) return false;

        std::vector<VkDescriptorBufferInfo> infos(bindings.size());
        std::vector<VkWriteDescriptorSet> writes(bindings.size());
        for (std::size_t i = 0; i < bindings.size(); ++i) {
            infos[i] = {bufs[i]->buf, 0, VK_WHOLE_SIZE};
            writes[i] = {
                VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset,
                static_cast<std::uint32_t>(i), 0, 1,
                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &infos[i], nullptr
            };
        }
        dev.vkUpdateDescriptorSets(dev.device, static_cast<std::uint32_t>(writes.size()),
                                   writes.data(), 0, nullptr);
    }

    VkCommandBuffer cmd = nullptr;
    const VkCommandBufferAllocateInfo cbai{
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, dev.cmd_pool, 0, 1
    };
    if (dev.vkAllocateCommandBuffers(dev.device, &cbai, &cmd) != VK_SUCCESS) return false;
    struct CmdGuard {
        VulkanDevice& d; VkCommandBuffer c;
        ~CmdGuard() { if (c) d.vkFreeCommandBuffers(d.device, d.cmd_pool, 1, &c); }
    } cmd_guard{dev, cmd};

    const VkCommandBufferBeginInfo cbbi{
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr
    };
    if (dev.vkBeginCommandBuffer(cmd, &cbbi) != VK_SUCCESS) return false;

    dev.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cached->pipe);
    if (!bindings.empty()) {
        dev.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cached->pl, 0, 1, &dset, 0, nullptr);
    }
    if (push_bytes > 0) {
        dev.vkCmdPushConstants(cmd, cached->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                               static_cast<std::uint32_t>(push_bytes), push_data);
    }
    dev.vkCmdDispatch(cmd, gx, gy, gz);

    if (dev.vkEndCommandBuffer(cmd) != VK_SUCCESS) return false;
    const VkSubmitInfo si{
        VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr
    };
    if (dev.vkQueueSubmit(dev.queue, 1, &si, 0) != VK_SUCCESS) return false;
    if (dev.vkQueueWaitIdle(dev.queue) != VK_SUCCESS) return false;

    for (std::size_t i = 0; i < bindings.size(); ++i) {
        if (bindings[i].download && bindings[i].bytes > 0) {
            if (!bufs[i]->download(bindings[i].download, bindings[i].bytes)) return false;
        }
    }
    return true;
}

} // namespace slimcv::pipeline::backend

#else
namespace slimcv::pipeline::backend {
bool vulkan_available() { return false; }
std::string vulkan_name() { return {}; }
bool vulkan_supports(View, std::span<const Transform>) { return false; }
bool vulkan_run(View, std::span<const Transform>, void*) { return false; }
bool vulkan_dispatch_spv(const std::vector<std::uint32_t>&, std::span<const VulkanBufBinding>,
                         const void*, std::size_t, std::uint32_t, std::uint32_t,
                         std::uint32_t, bool) { return false; }
} // namespace slimcv::pipeline::backend
#endif
