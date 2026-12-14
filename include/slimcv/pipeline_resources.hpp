#pragma once

#include <algorithm>
#include <array>
#include <cfenv>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>
#if defined(_M_ARM64) || defined(_M_ARM64EC)
#include <float.h>
#elif defined(__SSE2__) || defined(_M_X64) || defined(_M_IX86_FP)
#include <xmmintrin.h>
#endif

namespace slimcv::pipeline::resource {

// Replaying sticky flags cannot reproduce a trap. Require masked exceptions,
// round-to-nearest and gradual underflow on both the x87 and SIMD units.
inline bool standard_fp() noexcept {
#if defined(__FAST_MATH__) || defined(_M_FP_FAST)
    return false;
#elif defined(__wasm__)
    return true;
#else
    if (std::fegetround() != FE_TONEAREST) return false;
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
    unsigned short control87;
    __asm__ volatile("fnstcw %0" : "=m"(control87));
    if ((control87 & 0x3fu) != 0x3fu) return false;
#endif
#if defined(_M_ARM64) || defined(_M_ARM64EC)
    unsigned control;
    return !_controlfp_s(&control, 0, 0) && (control & _MCW_DN) == _DN_SAVE
        && (control & _MCW_EM) == _MCW_EM;
#elif defined(__SSE2__) || defined(_M_X64) || defined(_M_IX86_FP)
    return (_mm_getcsr() & 0xffc0u) == 0x1f80u; // ignore only sticky flags
#elif defined(__aarch64__)
    std::uint64_t fpcr;
    __asm__ volatile("mrs %0, fpcr" : "=r"(fpcr));
    return (fpcr & ((1u << 24) | 0x9f00u | 1u)) == 0; // FZ, trap enables, FIZ
#elif defined(__GLIBC__) && defined(__USE_GNU)
    return fegetexcept() == 0;
#else
    return false;
#endif
#endif
}

class Store {
public:
    static constexpr std::size_t max_bytes = 8 * 1024 * 1024;
    static constexpr std::size_t max_keys = 16;

    std::string report() const {
        std::lock_guard lock(mutex_);
        return "resources hits=" + std::to_string(hits_) + " misses=" + std::to_string(misses_)
            + " retained_bytes=" + std::to_string(retained_);
    }

private:
    template<class> inline static char type_tag_; // unique address per T, without RTTI
    struct Entry {
        const void* type;
        std::shared_ptr<const void> value;
        std::size_t bytes;
        std::uint64_t added, used;
    };
    mutable std::mutex mutex_;
    std::vector<Entry> entries_; // insertion order, independent of LRU promotion
    std::size_t retained_ = 0, hits_ = 0, misses_ = 0;
    std::uint64_t clock_ = 0;

    void insert(Entry entry, std::unique_lock<std::mutex>& lock) {
        std::array<std::shared_ptr<const void>, max_keys> retired;
        std::size_t count = 0;
        while (entries_.size() == max_keys || retained_ > max_bytes - entry.bytes) {
            auto oldest = std::min_element(entries_.begin(), entries_.end(),
                [](const Entry& a, const Entry& b) { return a.used < b.used; });
            retained_ -= oldest->bytes;
            retired[count++] = std::move(oldest->value);
            entries_.erase(oldest);
        }
        entries_.push_back(std::move(entry));
        retained_ += entries_.back().bytes;
        lock.unlock(); // release evicted resources outside the lock
    }

    template<class T, class Match, class Build, class Size>
    friend std::shared_ptr<const T> get(Match, Build, Size);
};

namespace detail {
inline thread_local Store* current = nullptr;
} // namespace detail

class Scope {
public:
    explicit Scope(Store& store) noexcept : previous_(std::exchange(detail::current, &store)) {}
    ~Scope() { detail::current = previous_; }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
private:
    Store* const previous_;
};

inline bool active() noexcept { return detail::current != nullptr; }

// T owns immutable, parameter-only data. Charge all owned storage, including
// spare capacity. Callers can skip this path entirely when !active().
template<class T, class Match, class Build, class Size>
std::shared_ptr<const T> get(Match match, Build build, Size bytes) {
    if (!active()) return std::make_shared<const T>(build());
    auto& store = *detail::current;
    const auto type = &Store::type_tag_<T>;
    std::shared_ptr<const T> fresh;
    std::unique_lock lock(store.mutex_);
    // Pin only the current candidate. An insertion-id snapshot bounds each
    // scan even if every call to match publishes another candidate.
    auto find = [&](std::uint64_t seen, std::uint64_t through) -> std::shared_ptr<const T> {
        while (seen < through) {
            std::shared_ptr<const T> candidate;
            for (const auto& entry : store.entries_) {
                if (entry.added > through) break;
                if (entry.added <= seen || entry.type != type) continue;
                seen = entry.added;
                candidate = std::static_pointer_cast<const T>(entry.value);
                break;
            }
            if (!candidate) break;
            lock.unlock();
            if (match(*candidate)) {
                lock.lock();
                for (auto& entry : store.entries_) {
                    if (entry.added == seen) {
                        entry.used = ++store.clock_;
                        break;
                    }
                }
                return candidate;
            }
            candidate.reset(); // the matcher may have evicted the last other owner
            lock.lock();
        }
        return {};
    };

    const auto snapshot = store.clock_;
    if (auto hit = find(0, snapshot)) {
        ++store.hits_;
        return hit;
    }
    ++store.misses_;
    lock.unlock();
    fresh = std::make_shared<const T>(build());
    const std::size_t charge = bytes(*fresh);
    if (charge > Store::max_bytes) return fresh;

    // Prefer a concurrent winner. If publication races even this second
    // scan, use the local result rather than risk retaining duplicate keys.
    lock.lock();
    const auto publication = store.clock_;
    if (auto winner = find(snapshot, publication)) return winner;
    if (store.entries_.empty() || store.entries_.back().added <= publication) {
        const auto id = ++store.clock_;
        store.insert({type, fresh, charge, id, id}, lock);
    }
    return fresh;
}

namespace detail {
struct Flags {
    std::fexcept_t state{};
    int mask = std::fetestexcept(FE_ALL_EXCEPT);

    Flags() noexcept {
        if (mask && std::fegetexceptflag(&state, mask)) mask = -1;
    }
    void replay() const noexcept {
        if (mask > 0) std::fesetexceptflag(&state, mask);
    }
};

struct IsolateFlags {
    Flags prior;
    bool ready = prior.mask >= 0 && (!prior.mask || !std::feclearexcept(prior.mask));
    ~IsolateFlags() { prior.replay(); }
};

template<class T> struct Floating {
    T value;
    Flags generated;
};
} // namespace detail

// For builders admitted by standard_fp(). Only the builder's flags belong
// to the resource, not flags already sticky on the calling thread.
template<class T, class Match, class Build, class Size>
std::shared_ptr<const T> get_fp(Match match, Build build, Size bytes) {
#if defined(__wasm__)
    return get<T>(std::move(match), std::move(build), std::move(bytes));
#else
    using Entry = detail::Floating<T>;
    bool built = false;
    auto entry = get<Entry>([&](const Entry& e) { return match(e.value); }, [&] {
        built = true;
        detail::IsolateFlags isolate;
        Entry e{build(), {}};
        if (!isolate.ready) e.generated.mask = -1;
        return e;
    }, [&](const Entry& e) -> std::size_t {
        return e.generated.mask < 0 ? Store::max_bytes + 1 : bytes(e.value);
    });
    if (!built) entry->generated.replay();
    const auto* value = std::addressof(entry->value);
    return {std::move(entry), value};
#endif
}

} // namespace slimcv::pipeline::resource
