#pragma once

#include "runtime.hpp"
#include <algorithm>
#include <climits>
#include <cstddef>
#include <stdexcept>

namespace slimcv::detail {

// Limit scheduling on this calling thread without changing the process setting.
class WorkerScope {
public:
    explicit WorkerScope(int cap) : previous_(cap_) {
        if (cap < 1) throw std::invalid_argument("worker cap must be positive");
        cap_ = std::min(previous_, cap);
    }
    ~WorkerScope() { cap_ = previous_; }

    WorkerScope(const WorkerScope&) = delete;
    WorkerScope& operator=(const WorkerScope&) = delete;
    WorkerScope(WorkerScope&&) = delete;
    WorkerScope& operator=(WorkerScope&&) = delete;

    // An explicit team request may already reflect a snapshot of the process setting.
    static int constrain(int requested) noexcept {
        return requested <= 1 ? requested : std::min(requested, cap_);
    }

private:
    inline static thread_local int cap_ = INT_MAX;
    const int previous_;
};

inline int worker_limit() {
    return WorkerScope::constrain(get_num_threads());
}

inline constexpr std::size_t parallel_min = 256 * 1024;

inline int active_workers(std::size_t count) {
    return count >= parallel_min ? worker_limit() : 1;
}

} // namespace slimcv::detail
