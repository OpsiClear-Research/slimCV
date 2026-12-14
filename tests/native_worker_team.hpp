#pragma once

#include <stdexcept>
#include <string>
#include <string_view>

#ifdef _OPENMP
#include <algorithm>
#include <omp.h>
#endif

namespace native_test {

inline int available_workers(int requested) {
#ifdef _OPENMP
    int limit = std::min(requested, omp_get_num_procs());
#if _OPENMP >= 200805
    limit = std::min(limit, omp_get_thread_limit());
#endif
    return limit;
#else
    (void)requested;
    return 1;
#endif
}

inline bool matches_worker_team(int actual, int requested) {
#ifdef _OPENMP
    int limit = requested;
    // OpenMP 2 runtimes expose dynamic teams without a thread-limit query.
#if _OPENMP >= 200805
    limit = std::min(limit, omp_get_thread_limit());
#endif
    if (omp_get_dynamic()) {
        return actual >= 1 && actual <= limit;
    }
    return actual == limit;
#else
    return requested == 1 && actual == 1;
#endif
}

// Samples belong to the requested schedule even if the runtime shrank a
// dynamic team. The public workers field must still report the real team.
inline int image_team(const std::string& report) {
    constexpr std::string_view workers = " workers=", requested = " requested_team=";
    const auto used = report.find(workers), slot = report.find(requested);
    if (used == std::string::npos) throw std::runtime_error("missing image worker count");
    const int actual = std::stoi(report.substr(used + workers.size()));
    const int team = slot == std::string::npos ? actual : std::stoi(report.substr(slot + requested.size()));
    if (team < 1 || team > available_workers(team) || !matches_worker_team(actual, team))
        throw std::runtime_error("invalid image worker team");
    return team;
}

} // namespace native_test
