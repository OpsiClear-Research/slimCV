#pragma once

#if !defined(__EMSCRIPTEN__)
#include <cfenv>
#include <stdexcept>
#if defined(__SSE2__) || defined(_M_X64) || defined(_M_IX86_FP)
#include <xmmintrin.h>
#endif
#endif

namespace slimcv::pipeline::fp {
#if !defined(__EMSCRIPTEN__)

// fenv_t carries the platform's arithmetic environment. Preserve the complete
// SIMD control word too: not all C runtimes expose FTZ/DAZ through fenv_t.
struct Environment {
    std::fenv_t env;
#if defined(__SSE2__) || defined(_M_X64) || defined(_M_IX86_FP)
    unsigned csr;
#endif

    bool save() noexcept {
#if defined(__SSE2__) || defined(_M_X64) || defined(_M_IX86_FP)
        csr = _mm_getcsr();
#endif
        return std::fegetenv(&env) == 0;
    }
    void restore() const noexcept {
        std::fesetenv(&env);
#if defined(__SSE2__) || defined(_M_X64) || defined(_M_IX86_FP)
        _mm_setcsr(csr);
#endif
    }
};

#endif
#if defined(_OPENMP) && !defined(__EMSCRIPTEN__)
// Opt in at the pipeline boundary. The same hook covers tile teams, batches
// and the SDK kernels' own partitions on whole-frame schedules.
class Controls {
    friend class Scope;
    inline static thread_local const Controls* active_ = nullptr;
    const Controls* previous_;
    Environment caller_;
    mutable int workers_ = 1;
public:
    explicit Controls(bool enabled = true) : previous_(active_) {
        if (enabled) {
            if (!caller_.save()) throw std::runtime_error("cannot capture pipeline floating-point controls");
            active_ = this;
        }
    }
    ~Controls() { active_ = previous_; }
    Controls(const Controls&) = delete;
    Controls& operator=(const Controls&) = delete;
    static const Controls* current() noexcept { return active_; }
    // Only the primary thread records the largest nonempty team it used.
    void observe(int workers) const noexcept { if (workers > workers_) workers_ = workers; }
    int workers(int) const noexcept { return workers_; }
};

class Scope {
    Environment previous_;
    bool restore_;
public:
    explicit Scope(const Controls* controls) noexcept
        : restore_(controls && controls != Controls::current() && previous_.save()) {
        // The caller already has the requested controls. Leave its own sticky
        // flags intact; restore each reused worker's original state on exit.
        if (restore_) controls->caller_.restore();
    }
    ~Scope() { if (restore_) previous_.restore(); }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
};

#else
// WebAssembly has fixed rounding; other non-OpenMP builds run on the caller.
struct Controls {
    explicit Controls(bool = true) noexcept {}
    int workers(int requested) const noexcept { return requested; }
};
#endif
} // namespace slimcv::pipeline::fp
