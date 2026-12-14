#pragma once

#include <algorithm>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>

namespace slimcv::pipeline {

// The process-wide cache is memory-only unless a private native file is
// selected here or by SLIMCV_TUNING_PATH at first use. A path change flushes
// pending updates and reloads the file; "" starts a fresh memory-only cache.
// Paths are UTF-8. An inaccessible environment path leaves tuning in memory;
// flush_tuning reports that error as well as commit failures. Normal process
// exit flushes best effort. A forked child reloads the selected file on use.
void set_tuning_path(const std::string& path);
void flush_tuning();
std::string tuning_report();

// Changes after each successful set_tuning_path, including a reload or reset.
// Sample before loading or publishing a choice and tag the saved marker with
// that value. Reading it never initializes the cache or performs I/O.
std::size_t tuning_generation() noexcept;

// Portable ASCII transport, including for browser storage. Import validates
// the entire snapshot (including hardware and build) before merging and
// throws std::invalid_argument for incompatible or malformed data.
std::string export_tuning();
void import_tuning(const std::string& snapshot);

// A choice is only a scheduling hint among already legal candidates. Use a
// stable, namespaced key covering the complete guard and candidate ordering.
// Invalid keys (empty or >4096 bytes), counts outside 1..65535 and out-of-range
// choices are ignored. Keys may contain arbitrary bytes.
std::optional<std::size_t> load_choice(std::string_view key, std::size_t count);
void save_choice(std::string_view key, std::size_t choice, std::size_t count);

namespace scheduler {
// One dispatch to start the team or fault in pages, then three warm calls.
// Use elapsed times in the caller's units; zero is valid on coarse clocks.
struct WarmWindow {
    static constexpr std::size_t group = 4;
    struct Reading { double median = -1, score = -1; };
    double older = 0, previous = 0;

    Reading observe(std::size_t samples, double elapsed, bool require_gain) {
        const auto a = older, b = previous;
        older = b;
        previous = elapsed;
        if (samples < group) return {};
        const auto [lo, hi] = std::minmax(a, b);
        const auto median = std::clamp(elapsed, lo, hi);
        if (!require_gain) return {median, median};
        // A short parallel stream must beat serial by more than its noise.
        // For three observations the smaller gap is the median absolute
        // deviation. Bound its influence; one stalled wakeup isn't a veto.
        const auto spread = (std::min)(median - (std::min)(lo, elapsed), (std::max)(hi, elapsed) - median);
        return {median, median + std::clamp(spread, median/16, median/4)};
    }
};
} // namespace scheduler

} // namespace slimcv::pipeline
