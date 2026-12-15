#pragma once

#include "image_layout_stats.hpp"
#include "pipeline_image.hpp"
#include <utility>

namespace slimcv::pipeline {

enum class BackendKind { cpu, cuda, vulkan };

// Immutable, owning CUDA image on the first visible device. Copies share the
// allocation; a run never overwrites a live image, even across calling threads.
// All operations complete before returning. Unlike automatic dispatch,
// explicit device operations throw instead of falling back or losing NaN bits.
class DeviceImage {
public:
    static DeviceImage upload(View input);
    View layout() const; // shape and dtype only; data is null
    int device() const;
    [[nodiscard]] DeviceImage run(std::span<const Transform> ops) const;
    // Reorder the last two spatial axes of every plane, never the channels.
    // A crop is nonempty, in bounds and precedes the optional orientation.
    // Both are bitwise operations, including for floating NaN payloads.
    [[nodiscard]] DeviceImage orient(DihedralOp orientation) const;
    [[nodiscard]] DeviceImage crop(std::size_t top, std::size_t left, std::size_t height, std::size_t width,
                                   DihedralOp orientation = DihedralOp::identity) const;
    [[nodiscard]] Image download() const;
    // Supply exactly byte_size(layout()) writable, naturally aligned host bytes.
    void download_into(std::span<std::byte> output) const;

private:
    struct Storage;
    std::shared_ptr<Storage> storage_;
    explicit DeviceImage(std::shared_ptr<Storage> storage) : storage_(std::move(storage)) {}
    const Storage& storage() const;
};

} // namespace slimcv::pipeline

namespace slimcv::pipeline::backend {

// The dependency-free build reports no device. Availability includes loading
// the kernels on the first visible CUDA device; its name is empty otherwise.
bool gpu_available();
std::string gpu_name();

// Eligibility is structural: execution can still decline, e.g. if a floating
// result would lose a NaN payload. Supply disjoint storage for output_spec().
// A false result never publishes any bytes; the caller can use the CPU path.
bool gpu_supports(View input, std::span<const Transform> ops);
// If supplied, workers passes the caller's cap and receives the actual number
// of publication workers on success. Unbudgeted callers publish serially.
bool gpu_run(View input, std::span<const Transform> ops, void* output, int* workers = nullptr);

using slimcv::pipeline::BackendKind;
BackendKind active_gpu_backend();
bool vulkan_available();
std::string vulkan_name();
bool vulkan_supports(View input, std::span<const Transform> ops);
bool vulkan_run(View input, std::span<const Transform> ops, void* output);

} // namespace slimcv::pipeline::backend
