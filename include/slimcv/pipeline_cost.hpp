#pragma once

#include "pipeline_ir.hpp"
#include <cstddef>
#include <string>
#include <string_view>

namespace slimcv::pipeline {

struct HardwareProfile {
    int logical_cores = 1, physical_cores = 1;
    bool physical_cores_detected = false;
    std::size_t l1d_bytes = 0, l2_bytes = 0, l3_bytes = 0, cache_line_bytes = 64;
    bool l1d_detected = false, l2_detected = false;
    std::string_view simd = "scalar";
    std::size_t vector_bytes = sizeof(float);

    // Single-worker streaming traffic (read + write) and effective FP32
    // arithmetic, in decimal GB/s and Gop/s. Defaults are estimates, not
    // measurements. Startup is a warm two-worker fork/join in nanoseconds.
    std::size_t stream_bytes = 0;
    double bandwidth_gbps = 4, vector_gops = 1, parallel_startup_ns = 30000;
    bool bandwidth_measured = false, vector_measured = false, parallel_measured = false;
};

// Immutable snapshots. A caller restricted to one worker never starts a team.
const HardwareProfile& hardware_profile();
std::string hardware_report(); // JSON, including measurement provenance
std::string hardware_key();    // stable across runs, independent of timings
std::size_t cache_target_bytes(); // per-worker tile working set, no calibration

// A scheduling hint only; cannot lift the effective worker cap or authorize
// parallelism for an ordered operation. Alignment is guaranteed bytes, 1 if unknown.
int preferred_workers(OperatorInfo info, std::size_t pixels, int limit, std::size_t alignment = 1);

} // namespace slimcv::pipeline
