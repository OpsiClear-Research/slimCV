#pragma once

#include "slimcv/tv_denoise.hpp"

namespace slimcv::detail {
// Source-local checked entry, intentionally absent from the installed SDK.
// Exactly one complete prewrite eligibility check precedes the unchanged loop.
// A returned reason has the same immutable text as tv_denoise_ineligibility;
// neither numerical storage nor result is modified on rejection. Accepted work
// assigns result after the loop. Exceptions after acceptance propagate normally.
// The internal caller owns a separate result object (as both current callers do).
const char* tv_denoise_try_finite_into(const TvConstView& input,
    const TvDenoiseWorkspace& workspace, const TvDenoiseParameters& parameters,
    TvDenoiseResult& result, TvDenoiseTrace* trace = nullptr,
    std::size_t trace_capacity = 0);

// The finite guard has already validated the zeroed materialized workspaces.
TvDenoiseResult tv_chambolle_run_validated(const TvConstView& input,
    const TvDenoiseWorkspace& workspace, const TvDenoiseParameters& parameters,
    TvDenoiseTrace* trace);

// Private restoration batches admit the dense source once. Rolls preserve its
// bounds; interpolated phases are convex combinations or separately checked.
bool tv_batch_eligible(const TvConstView& input, const TvDenoiseParameters& parameters) noexcept;

// work has four dense planes disjoint from input and output. No gradient or
// dual state escapes the job. Returns input for the one-iteration alias case.
template<class T>
const T* tv_chambolle_batch_2d(const T* input, std::size_t rows, std::size_t cols,
    T* work, T* output, const TvDenoiseParameters& parameters, int workers);
} // namespace slimcv::detail
