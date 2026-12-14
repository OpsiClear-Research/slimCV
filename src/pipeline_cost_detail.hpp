#pragma once

#include "slimcv/pipeline_cost.hpp"
#include "slimcv/worker_scope.hpp"
#include <array>
#include <atomic>

namespace slimcv::pipeline::cost {
// Two workers, each reading and writing a float at the SDK cutoff.
inline constexpr auto short_stream_bytes = 4 * slimcv::detail::parallel_min * sizeof(float);

// Use cheap concurrency/cache hints or the latest completed calibration.
// Planning never starts or waits for a topology walk, fingerprint or probe.
const HardwareProfile& planning_profile();

// Constrain a captured worker budget without launching a team.
int team_limit(int limit);

// Extra information available for one contiguous image pass. Arithmetic
// uses the input lane width; in-place stores need no new cache lines.
struct Stream {
    std::size_t lane_bytes = 0, write_allocate = 0;
};
int initial_workers(OperatorInfo info, std::size_t pixels, int limit, std::size_t alignment, Stream stream);

// Whole SDK stencil: the caller has bounded the team by sites or rows.
// Without calibration, keep this decision independent of hardware discovery.
int sdk_stencil_workers(OperatorInfo info, std::size_t pixels, int limit, std::size_t alignment);

// One upload per group. Distinguish the logical payload from the bytes
// actually crossing the link (including padded ballots). Publication writes
// full host pixels even for packed masks. Reusable weights are not endpoints.
struct DeviceTraffic {
    std::size_t upload, payload = 0, download = 0, result = 0, outputs = 0;
    DType widest = DType::boolean;
    bool add(DType output, std::size_t bytes, std::size_t transferred);
};
struct DeviceCost {
    std::size_t payload = 0, transfer = 0, bucket = 0;
    double prior_us = 0;
    explicit operator bool() const { return payload != 0; }
};
DeviceCost device_cost(DType input, const DeviceTraffic& traffic, double operations, std::size_t launches);

// Only warm, successful end-to-end submissions train the first visible
// device. Separate input/output types and compute- vs transfer-heavy calls.
class DeviceHistory {
    std::array<std::atomic<float>, 4*4*2*2> factors_{};
public:
    double estimate(const DeviceCost& work) const;
    bool probe(const DeviceCost& work, double cpu_us, std::size_t samples) const;
    void observe(const DeviceCost& work, double warm_us);
};
} // namespace slimcv::pipeline::cost
