#include "slimcv/worker_scope.hpp"
#include <barrier>
#include <stdexcept>
#include <thread>
#include <type_traits>

namespace {
using slimcv::get_num_threads;
using slimcv::set_num_threads;
using slimcv::detail::WorkerScope;
using slimcv::detail::active_workers;
using slimcv::detail::parallel_min;
using slimcv::detail::worker_limit;

static_assert(!std::is_copy_constructible_v<WorkerScope> && !std::is_copy_assignable_v<WorkerScope>);
static_assert(!std::is_move_constructible_v<WorkerScope> && !std::is_move_assignable_v<WorkerScope>);

#ifdef _OPENMP
constexpr int global = 4;
constexpr int capped = 2;
#else
constexpr int global = 1;
constexpr int capped = 1;
#endif

bool limits_match(int expected) {
    return get_num_threads() == global && worker_limit() == expected
        && active_workers(parallel_min - 1) == 1 && active_workers(parallel_min) == expected;
}

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void nested_scopes() {
    WorkerScope outer(2);
    require(limits_match(capped), "outer scope did not cap workers");
    {
        WorkerScope wider(8);
        require(limits_match(capped), "inner scope widened the outer cap");
        require(WorkerScope::constrain(8) == 2 && WorkerScope::constrain(1) == 1,
                "explicit request did not respect the narrower team size");
    }
    struct Unwind {};
    try {
        WorkerScope serial(1);
        require(limits_match(1), "serial scope changed the process setting or failed to cap workers");
        require(WorkerScope::constrain(8) == 1, "explicit team bypassed the serial scope");
        throw Unwind{};
    } catch (const Unwind&) {}
    require(limits_match(capped), "unwinding did not restore the outer cap");
    for (int cap : {0, -1}) {
        try {
            WorkerScope invalid(cap);
            throw std::runtime_error("accepted a nonpositive cap");
        } catch (const std::invalid_argument&) {}
        require(limits_match(capped), "invalid scope changed the outer cap");
    }
#ifdef _OPENMP
    set_num_threads(1);
    require(worker_limit() == 1 && active_workers(parallel_min) == 1, "ignored lower global setting");
    set_num_threads(global);
    require(limits_match(capped), "lost cap after global setting changed");
#endif
}

void concurrent_callers() {
    WorkerScope outer(2);
    std::barrier both_active(2);
    bool independent = false;
    std::thread other([&] {
        const bool fresh = limits_match(global);
        {
            WorkerScope serial(1);
            both_active.arrive_and_wait();
            independent = fresh && limits_match(1);
            both_active.arrive_and_wait();
        }
        independent = independent && limits_match(global);
    });
    both_active.arrive_and_wait();
    const bool unaffected = limits_match(capped);
    both_active.arrive_and_wait();
    other.join();
    require(independent && unaffected && limits_match(capped), "worker scopes leaked between callers");
}
} // namespace

int main() {
    const int original = get_num_threads();
    set_num_threads(global);
    require(limits_match(global), "unexpected unscoped scheduling");
    nested_scopes();
    require(limits_match(global), "outer scope did not restore scheduling");
    require(WorkerScope::constrain(8) == 8, "unscoped request reread the process setting or retained a cap");
    concurrent_callers();
    require(limits_match(global), "concurrent scopes did not restore scheduling");
    set_num_threads(original);
}
