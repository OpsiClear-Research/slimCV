#include <slimcv/pipeline_resources.hpp>
#include <barrier>
#include <cassert>
#include <cfenv>
#include <memory>
#include <thread>
#include <type_traits>

namespace {
using namespace slimcv::pipeline::resource;

static_assert(!std::is_copy_constructible_v<Scope> && !std::is_move_constructible_v<Scope>);

struct Geometry { int key; };
struct Gain { int key; };

// Account for a virtual buffer so exercising the budget does not allocate MiBs.
template<class T = Geometry>
std::shared_ptr<const T> plan(int key, std::size_t bytes = 1) {
    return get<T>([=](const T& p) { return p.key == key; },
                  [=] { return T{key}; }, [=](const T&) { return bytes; });
}

void isolation_and_unwind() {
    Store first, second;
    Scope outer(first);
    auto a = plan(3);
    auto b = plan<Gain>(3);
    assert(static_cast<const void*>(a.get()) != b.get());
    struct Failure {};
    try {
        Scope nested(second);
        assert(plan(3) != a);
        get<Geometry>([](const auto&) { return false; }, []() -> Geometry { throw Failure{}; },
                      [](const auto&) { return 1; });
        assert(false);
    } catch (const Failure&) {}
    assert(plan(3) == a && plan<Gain>(3) == b);
    assert(first.report() == "resources hits=2 misses=2 retained_bytes=2");
    Scope retry(second);
    assert(plan(4)->key == 4);
}

void retention() {
    Store store;
    Scope scope(store);
    constexpr auto half = Store::max_bytes / 2;
    auto a = plan(1, half);
    auto b = plan<Gain>(2, half);
    assert(plan(1, half) == a); // promote a over b, even across resource types
    auto c = plan(3, half);
    assert(plan(4, Store::max_bytes + 1) != plan(4, Store::max_bytes + 1));
    assert(plan(1, half) == a && plan(3, half) == c);
    assert(b->key == 2 && plan<Gain>(2, half) != b); // eviction cannot invalidate a caller

    std::weak_ptr<const Geometry> oldest = plan(5);
    for (std::size_t i = 0; i < Store::max_keys; ++i) plan(6 + static_cast<int>(i));
    assert(oldest.expired());
}

void reentrant_lookup() {
    Store store;
    Scope scope(store);
    std::shared_ptr<const Geometry> nested;
    auto result = get<Geometry>([&](const Geometry& p) {
        assert(plan<Gain>(2)->key == 2);
        return p.key == 1;
    }, [&] {
        nested = plan(1);
        return Geometry{1};
    }, [](const auto&) { return 1; });
    assert(result == nested && plan(1) == nested);
}

void churning_matcher() {
    Store store;
    Scope scope(store);
    plan(0);
    constexpr int ring = Store::max_keys + 1;
    std::size_t calls = 0;
    auto result = get<Geometry>([&](const Geometry& p) {
        ++calls;
        assert(calls <= 2 * Store::max_keys);
        plan((p.key + 1) % ring); // each visited candidate adds a new one
        return p.key == ring;
    }, [] { return Geometry{ring}; }, [](const auto&) { return 1; });
    assert(result->key == ring && calls > 0);
}

void concurrent_publication() {
    Store store;
    Scope scope(store);
    std::barrier builders(2);
    auto run = [&] {
        return get<Geometry>([](const auto& p) { return p.key == 7; }, [&] {
            builders.arrive_and_wait();
            return Geometry{7};
        }, [](const auto&) { return 42; });
    };
    std::shared_ptr<const Geometry> other;
    std::thread worker([&] {
        assert(!active());
        Scope concurrent(store);
        other = run();
    });
    auto here = run();
    worker.join();
    assert(here == other && plan(7, 42) == here);
    assert(store.report() == "resources hits=1 misses=2 retained_bytes=42");
}

void floating_replay() {
    std::fenv_t saved;
    assert(std::feholdexcept(&saved) == 0);
    Store store;
    Scope scope(store);
    auto load = [] {
        return get_fp<Geometry>([](const Geometry& p) { return p.key == 1; }, [] {
            std::feraiseexcept(FE_INEXACT);
            return Geometry{1};
        }, [](const auto&) { return 1; });
    };
    // A flag already set on entry can also be raised by the builder.
    std::feraiseexcept(FE_INVALID | FE_INEXACT);
    auto first = load();
    assert(std::fetestexcept(FE_ALL_EXCEPT) == (FE_INVALID | FE_INEXACT));
    std::feclearexcept(FE_ALL_EXCEPT);
    std::feraiseexcept(FE_DIVBYZERO);
    assert(load() == first);
    assert(std::fetestexcept(FE_ALL_EXCEPT) == (FE_DIVBYZERO | FE_INEXACT));
    std::feclearexcept(FE_INEXACT);
    struct Failure {};
    try {
        get_fp<Geometry>([](const Geometry&) { return false; }, []() -> Geometry {
            std::feraiseexcept(FE_INVALID);
            throw Failure{};
        }, [](const auto&) { return 1; });
        assert(false);
    } catch (const Failure&) {}
    assert(std::fetestexcept(FE_ALL_EXCEPT) == (FE_DIVBYZERO | FE_INVALID));
    assert(std::fesetenv(&saved) == 0);
}

void floating_environment() {
    const int rounding = std::fegetround();
    assert(std::fesetround(FE_DOWNWARD) == 0);
    assert(!standard_fp() && std::fegetround() == FE_DOWNWARD);
    assert(std::fesetround(FE_TONEAREST) == 0);
#if (defined(__SSE2__) || defined(_M_X64) || defined(_M_IX86_FP)) && !defined(_M_ARM64EC)
    const auto saved = _mm_getcsr();
    constexpr unsigned normal = 0x1f80u;
    _mm_setcsr(normal);
    assert(standard_fp());
    for (auto bit : {1u << 6, 1u << 13, 1u << 15}) {
        _mm_setcsr(normal | bit);
        assert(!standard_fp() && _mm_getcsr() == (normal | bit));
    }
    _mm_setcsr(normal & ~(1u << 12)); // unmask inexact
    assert(!standard_fp());
    _mm_setcsr(saved);
#endif
    assert(std::fesetround(rounding) == 0);
}
} // namespace

int main() {
    isolation_and_unwind();
    assert(!active() && plan(0) != plan(0));
    retention();
    reentrant_lookup();
    churning_matcher();
    concurrent_publication();
    floating_environment();
    floating_replay();
}
