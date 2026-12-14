#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <utility>

namespace slimcv::graph_rag {

// All scalar/SIMD word and vertex widths share one retention budget per worker.
// Take the lease before allocating so even a nested call during growth stays local.
struct FrontierLease {
    inline static thread_local bool busy = false;
    inline static thread_local std::size_t retained = 0;
    const bool outer = !std::exchange(busy, true);

    FrontierLease() = default;
    FrontierLease(const FrontierLease&) = delete;
    FrontierLease& operator=(const FrontierLease&) = delete;
    ~FrontierLease() {
        if (outer) busy = false;
    }
};

template<class Word, class Vertex, std::size_t WaveCount, std::size_t MaskCount>
class FrontierWorkspace {
    struct Buffers {
        std::unique_ptr<Word[]> waves;
        std::unique_ptr<Vertex[]> active;
        std::unique_ptr<std::uint64_t[]> masks;
        std::size_t bytes = 0;
    };

    FrontierLease lease_;
    Buffers local_;

public:
    Word* waves;
    Vertex* active;
    std::uint64_t* masks;

    explicit FrontierWorkspace(std::size_t nodes) {
        constexpr std::size_t limit = 4 * 1024 * 1024;
        const std::size_t words = (nodes + 63) / 64;
        // Use a wide byte count even on wasm32. The typed allocations below
        // check their own byte sizes for graphs too large to retain.
        const auto bytes = std::uint64_t{nodes} * (WaveCount * sizeof(Word) + sizeof(Vertex))
                         + std::uint64_t{words} * MaskCount * sizeof(std::uint64_t);
        Buffers* buffers = &local_;
        if (lease_.outer && bytes <= limit) {
            thread_local Buffers cached;
            if (bytes <= limit - (FrontierLease::retained - cached.bytes)) buffers = &cached;
        }
        if (bytes > buffers->bytes) {
            const auto previous = buffers->bytes;
            *buffers = {std::make_unique_for_overwrite<Word[]>(WaveCount * nodes),
                        std::make_unique_for_overwrite<Vertex[]>(nodes),
                        std::make_unique_for_overwrite<std::uint64_t[]>(MaskCount * words),
                        static_cast<std::size_t>(bytes)};
            if (buffers != &local_) FrontierLease::retained += buffers->bytes - previous;
        }
        waves = buffers->waves.get();
        active = buffers->active.get();
        masks = buffers->masks.get();
        // The active prefix is always overwritten. Reset all other live ranges
        // independently of the preceding graph's size or final frontier.
        std::memset(waves, 0, WaveCount * nodes * sizeof(Word));
        std::memset(masks, 0, MaskCount * words * sizeof(std::uint64_t));
    }
};

} // namespace slimcv::graph_rag
