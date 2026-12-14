#pragma once

#include "pipeline_image.hpp"
#include <cstddef>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace slimcv::pipeline {

// Array adapters can explicitly reinterpret an intermediate's final spatial
// extent of three as channels. Native image chains never infer channels.
View as_rgb(View spatial);

// Independent native chains in one effect-free region. Copies retain the
// compiled chains and engine profiles, never the caller's views or adapters.
class ImageBatch {
public:
    ImageBatch() = default;
    // An optional common prefix precedes all appends and requires source 0.
    void set_prefix(std::span<const Transform>, ImageEngine&);
    void append(std::size_t source_index, std::span<const Transform>, ImageEngine&);

    std::size_t size() const noexcept;
    std::size_t source_index(std::size_t i) const;
    std::span<const Transform> ops(std::size_t i) const; // includes the prefix

    // The caller pins all inputs until return. Outputs follow append order,
    // even when multiple chains read the same source or views overlap.
    std::vector<Image> run(std::span<const View> inputs) const;
    // One aligned buffer per output_spec. Writes must be disjoint from each
    // other, every source and both descriptor arrays for the entire call.
    void run_into(std::span<const View> inputs, std::span<void* const> outputs) const;
    std::string explain() const;

private:
    struct Program;
    std::shared_ptr<Program> program_;
    Program& edit();
};

} // namespace slimcv::pipeline
