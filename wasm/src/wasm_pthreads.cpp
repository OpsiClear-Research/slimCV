#include "wasm_execution.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <mutex>
#include <thread>
#include <vector>

#ifdef __EMSCRIPTEN__
#include <emscripten/threading.h>
#endif

namespace slimcv::detail {

namespace {

#ifdef __EMSCRIPTEN_PTHREADS__
// Pool holds 3 background pthreads; the calling thread executes worker_id 0,
// yielding up to 4 concurrent threads within -sPTHREAD_POOL_SIZE=4 without
// risking dynamic pthread spawn deadlocks on the main thread.
constexpr int kMaxTeamSize = 4;
constexpr int kPoolWorkers = kMaxTeamSize - 1;
constexpr int kSpinIterations = 2500;

inline void cpu_relax() noexcept {
#if defined(__has_builtin)
#if __has_builtin(__builtin_wasm_pause)
    __builtin_wasm_pause();
#else
    asm volatile("" ::: "memory");
#endif
#else
    asm volatile("" ::: "memory");
#endif
}

inline void futex_wait_u32(std::atomic<std::uint32_t>& word, std::uint32_t expected) noexcept {
    static_assert(sizeof(std::atomic<std::uint32_t>) == sizeof(std::uint32_t),
                  "std::atomic<uint32_t> must match 32-bit futex word size");
#ifdef __EMSCRIPTEN__
    emscripten_futex_wait(&word, expected, std::numeric_limits<double>::infinity());
#else
    (void)word;
    (void)expected;
    std::this_thread::yield();
#endif
}

inline void futex_wake_u32(std::atomic<std::uint32_t>& word, int count) noexcept {
#ifdef __EMSCRIPTEN__
    emscripten_futex_wake(&word, count);
#else
    (void)word;
    (void)count;
#endif
}

thread_local bool g_in_pool_worker = false;

class PthreadPool {
public:
    ~PthreadPool() {
        shutdown();
    }

    void ensure_started() {
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (started_ && !stopping_.load(std::memory_order_acquire)) {
            return;
        }
        if (stopping_.load(std::memory_order_acquire)) {
            return;
        }
        workers_.reserve(kPoolWorkers);
        const std::uint32_t init_gen = generation_.load(std::memory_order_acquire) & ~1u;
        try {
            for (int i = 0; i < kPoolWorkers; ++i) {
                workers_.emplace_back([this, slot = static_cast<std::size_t>(i + 1), init_gen]() {
                    worker_loop(slot, init_gen);
                });
            }
            started_ = true;
        } catch (...) {
            stopping_.store(true, std::memory_order_release);
            generation_.fetch_add(2u, std::memory_order_seq_cst);
            futex_wake_u32(generation_, std::numeric_limits<int>::max());
            for (auto& t : workers_) {
                if (t.joinable()) t.join();
            }
            workers_.clear();
            stopping_.store(false, std::memory_order_release);
            started_ = false;
        }
    }

    void dispatch(std::size_t length, int team, PartitionThunk thunk, void* ctx) {
        std::unique_lock<std::mutex> call_lock(dispatch_mutex_);
        ensure_started();
        if (!started_ || stopping_.load(std::memory_order_acquire) ||
            workers_.size() < static_cast<std::size_t>(kPoolWorkers)) {
            call_lock.unlock();
            thunk(ctx, std::size_t{0}, length, std::size_t{0});
            return;
        }

        std::exception_ptr worker_error = nullptr;
        const std::size_t total_workers = static_cast<std::size_t>(team);
        const std::size_t block = length / total_workers;
        const std::size_t extra = length % total_workers;

        const std::uint32_t cur_gen = generation_.load(std::memory_order_relaxed);
        generation_.store(cur_gen + 1u, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        active_thunk_.store(thunk, std::memory_order_relaxed);
        active_ctx_.store(ctx, std::memory_order_relaxed);
        active_length_.store(length, std::memory_order_relaxed);
        active_team_.store(total_workers, std::memory_order_relaxed);
        active_error_.store(&worker_error, std::memory_order_relaxed);
        active_remaining_.store(static_cast<std::uint32_t>(total_workers - 1), std::memory_order_relaxed);
        generation_.store(cur_gen + 2u, std::memory_order_seq_cst);

        if (job_waiters_.load(std::memory_order_seq_cst) > 0) {
            futex_wake_u32(generation_, std::numeric_limits<int>::max());
        }

        std::exception_ptr main_error = nullptr;
        const std::size_t begin0 = 0;
        const std::size_t end0 = block + (std::size_t{0} < extra ? 1 : 0);
        try {
            struct ScopedInWorker {
                bool prev;
                ScopedInWorker() noexcept : prev(g_in_pool_worker) { g_in_pool_worker = true; }
                ~ScopedInWorker() { g_in_pool_worker = prev; }
            } in_worker_guard;
            thunk(ctx, begin0, end0, std::size_t{0});
        } catch (...) {
            main_error = std::current_exception();
        }

        if (active_remaining_.load(std::memory_order_acquire) != 0u) {
            for (int spin = 0; spin < kSpinIterations; ++spin) {
                if (active_remaining_.load(std::memory_order_acquire) == 0u) {
                    break;
                }
                cpu_relax();
            }
            if (active_remaining_.load(std::memory_order_acquire) != 0u) {
                dispatcher_sleeping_.store(true, std::memory_order_seq_cst);
                std::uint32_t rem = 0;
                while ((rem = active_remaining_.load(std::memory_order_acquire)) != 0u) {
                    futex_wait_u32(active_remaining_, rem);
                }
                dispatcher_sleeping_.store(false, std::memory_order_relaxed);
            }
        }
        active_thunk_.store(nullptr, std::memory_order_relaxed);
        active_ctx_.store(nullptr, std::memory_order_relaxed);
        active_error_.store(nullptr, std::memory_order_relaxed);

        if (main_error) {
            std::rethrow_exception(main_error);
        }
        if (worker_error) {
            std::rethrow_exception(worker_error);
        }
    }

    void shutdown() {
        std::vector<std::thread> to_join;
        {
            std::lock_guard<std::mutex> state_lock(state_mutex_);
            if (!started_) {
                return;
            }
            stopping_.store(true, std::memory_order_release);
            generation_.fetch_add(2u, std::memory_order_seq_cst);
            futex_wake_u32(generation_, std::numeric_limits<int>::max());
            to_join.swap(workers_);
            started_ = false;
        }
        for (auto& t : to_join) {
            if (t.joinable()) {
                t.join();
            }
        }
        {
            std::lock_guard<std::mutex> state_lock(state_mutex_);
            stopping_.store(false, std::memory_order_release);
        }
    }

private:
    void worker_loop(std::size_t worker_id, std::uint32_t seen_gen) {
        g_in_pool_worker = true;
        while (true) {
            std::uint32_t gen = generation_.load(std::memory_order_acquire);
            if ((gen == seen_gen || (gen & 1u) != 0u) &&
                !stopping_.load(std::memory_order_acquire)) {
                for (int spin = 0; spin < kSpinIterations; ++spin) {
                    cpu_relax();
                    gen = generation_.load(std::memory_order_acquire);
                    if ((gen != seen_gen && (gen & 1u) == 0u) ||
                        stopping_.load(std::memory_order_acquire)) {
                        break;
                    }
                }
            }

            if ((gen == seen_gen || (gen & 1u) != 0u) &&
                !stopping_.load(std::memory_order_acquire)) {
                const std::uint32_t expected = generation_.load(std::memory_order_seq_cst);
                if ((expected == seen_gen || (expected & 1u) != 0u) &&
                    !stopping_.load(std::memory_order_acquire)) {
                    job_waiters_.fetch_add(1, std::memory_order_seq_cst);
                    if (!stopping_.load(std::memory_order_acquire) &&
                        generation_.load(std::memory_order_acquire) == expected) {
                        futex_wait_u32(generation_, expected);
                    }
                    job_waiters_.fetch_sub(1, std::memory_order_relaxed);
                }
                gen = generation_.load(std::memory_order_acquire);
            }

            if (stopping_.load(std::memory_order_acquire)) {
                break;
            }
            if (gen == seen_gen || (gen & 1u) != 0u) {
                continue;
            }

            const PartitionThunk thunk = active_thunk_.load(std::memory_order_relaxed);
            void* const ctx = active_ctx_.load(std::memory_order_relaxed);
            const std::size_t length = active_length_.load(std::memory_order_relaxed);
            const std::size_t team = active_team_.load(std::memory_order_relaxed);
            std::exception_ptr* const error_slot = active_error_.load(std::memory_order_relaxed);
            std::atomic_thread_fence(std::memory_order_acquire);
            if (generation_.load(std::memory_order_relaxed) != gen) {
                continue;
            }

            seen_gen = gen;
            if (thunk != nullptr && worker_id < team) {
                const std::size_t block = length / team;
                const std::size_t extra = length % team;
                const std::size_t begin = block * worker_id + std::min(worker_id, extra);
                const std::size_t end = begin + block + (worker_id < extra ? 1 : 0);
                try {
                    thunk(ctx, begin, end, worker_id);
                } catch (...) {
                    std::lock_guard<std::mutex> err_lock(error_mutex_);
                    if (error_slot && !*error_slot) {
                        *error_slot = std::current_exception();
                    }
                }
                if (active_remaining_.fetch_sub(1u, std::memory_order_seq_cst) == 1u) {
                    if (dispatcher_sleeping_.load(std::memory_order_seq_cst)) {
                        futex_wake_u32(active_remaining_, 1);
                    }
                }
            }
        }
    }

    std::mutex dispatch_mutex_;
    std::mutex state_mutex_;
    std::mutex error_mutex_;
    std::vector<std::thread> workers_;
    bool started_ = false;
    std::atomic<bool> stopping_{false};
    std::atomic<std::uint32_t> generation_{0};
    std::atomic<int> job_waiters_{0};
    std::atomic<bool> dispatcher_sleeping_{false};
    std::atomic<PartitionThunk> active_thunk_{nullptr};
    std::atomic<void*> active_ctx_{nullptr};
    std::atomic<std::size_t> active_length_{0};
    std::atomic<std::size_t> active_team_{1};
    std::atomic<std::uint32_t> active_remaining_{0};
    std::atomic<std::exception_ptr*> active_error_{nullptr};
};

PthreadPool& global_pool() {
    static PthreadPool pool;
    return pool;
}

std::atomic<std::uint32_t> g_dispatch_count{0};
std::atomic<int> g_pool_workers_active{0};
#endif

} // namespace

void wasm_parallel_partition_raw(std::size_t length, int threads, PartitionThunk thunk, void* ctx) {
#ifdef __EMSCRIPTEN_PTHREADS__
    if (g_in_pool_worker || threads <= 1 || length <= 1) {
        thunk(ctx, std::size_t{0}, length, std::size_t{0});
        return;
    }
    threads = WorkerScope::constrain(threads);
    const int team = static_cast<int>(std::min<std::size_t>(
        static_cast<std::size_t>(std::min(threads, kMaxTeamSize)),
        length));
    if (team <= 1) {
        thunk(ctx, std::size_t{0}, length, std::size_t{0});
        return;
    }
    g_dispatch_count.fetch_add(1, std::memory_order_relaxed);
    g_pool_workers_active.store(kPoolWorkers, std::memory_order_relaxed);
    global_pool().dispatch(length, team, thunk, ctx);
#else
    (void)threads;
    thunk(ctx, std::size_t{0}, length, std::size_t{0});
#endif
}

} // namespace slimcv::detail

extern "C" {
void slimcv_wasm_shutdown_pool() {
#ifdef __EMSCRIPTEN_PTHREADS__
    slimcv::detail::global_pool().shutdown();
    slimcv::detail::g_pool_workers_active.store(0, std::memory_order_relaxed);
#endif
}

int slimcv_wasm_pool_workers_active() {
#ifdef __EMSCRIPTEN_PTHREADS__
    return slimcv::detail::g_pool_workers_active.load(std::memory_order_relaxed);
#else
    return 0;
#endif
}

std::uint32_t slimcv_wasm_parallel_dispatch_count() {
#ifdef __EMSCRIPTEN_PTHREADS__
    return slimcv::detail::g_dispatch_count.load(std::memory_order_relaxed);
#else
    return 0;
#endif
}
}
