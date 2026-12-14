#pragma once

#include "bind_numpy.hpp"
#include <slimcv/restoration_extra.hpp>

#include <array>
#include <cstddef>
#include <memory>
#include <vector>

namespace slimcv::bindings {
using RestorationPhase = std::array<std::size_t, 2>;

// Owned by a single calibration search or batch, never exposed to a callback.
struct RestorationBatchScratch {
    std::unique_ptr<std::byte[]> storage;
    std::size_t capacity = 0;
};

nanobind::object restoration_denoise_batch_impl(
    const array& image, const nanobind::object& interpolation,
    std::vector<RestorationPhase> jobs, std::size_t stride,
    bool masked, bool compact, bool bregman, double weight, double eps,
    int iterations, bool profile_or_isotropic, std::size_t buffer_elements,
    RestorationBatchScratch* reusable);

array restoration_phase_input(const array& image, const array& interp,
                              RestorationPhase phase, std::size_t stride);
void restoration_phase_store(const array& denoised, array& output,
                             RestorationPhase phase, std::size_t stride, bool compact);
array restoration_roll_array(const array& input, const RestorationShape& shape,
                             const RestorationShape& shift, nanobind::handle accumulator);
} // namespace slimcv::bindings
