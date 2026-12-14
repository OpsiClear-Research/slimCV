// Flood and heap ordering from scikit-image 0.26.0 _watershed_cy.pyx,
// heap_watershed.pxi and heap_general.pxi, BSD-3-Clause. See
// third_party/scikit-image-LICENSE.txt.
#include <slimcv/watershed.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <bitset>
#include <cmath>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <unordered_set>

#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace slimcv {
namespace {

using Index = std::ptrdiff_t;

// Keep queue code shared even when a caller supplies a known label helper.
#ifdef _MSC_VER
#define WATERSHED_INLINE __forceinline
#define WATERSHED_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) && !defined(__clang__)
#define WATERSHED_INLINE inline
#define WATERSHED_NOINLINE __attribute__((noipa))
#else
#define WATERSHED_INLINE inline
#define WATERSHED_NOINLINE __attribute__((noinline))
#endif

template<class Position, bool TrackSource, class Priority = double>
struct Item {
    Priority priority;
    std::uint32_t age;
    Position index;
    Position source;
};

template<class Position, class Priority>
struct Item<Position, false, Priority> {
    Priority priority;
    std::uint32_t age;
    Position index;
};

constexpr auto sign_bit = UINT64_C(1) << 63;
static_assert(sizeof(double) == sizeof(std::uint64_t));

std::uint64_t order_key(double value) {
    std::uint64_t bits = 0;
    if (value != 0)
        std::memcpy(&bits, &value, sizeof(bits));
    return bits ^ ((UINT64_C(0) - (bits >> 63)) | sign_bit);
}

template<class Position, bool TrackSource, bool Ordered>
class FloodHeap {
public:
    using Entry = Item<Position, TrackSource, std::conditional_t<Ordered, std::uint64_t, double>>;

    explicit FloodHeap(std::size_t capacity)
        : items_(new Entry[capacity]), capacity_(capacity) {}

    bool empty() const {
        if constexpr (UsePlateauQueue)
            return size_ == 0 && plateau_.empty();
        return size_ == 0;
    }

    static double value(const Entry& item) {
        if constexpr (Ordered) {
            const auto key = item.priority;
            const auto bits = key ^ (((key >> 63) - 1) | sign_bit);
            double decoded;
            std::memcpy(&decoded, &bits, sizeof(decoded));
            return decoded;
        } else {
            return item.priority;
        }
    }

    WATERSHED_INLINE void push(double value, std::uint32_t age, Position index, Position source) {
        const auto priority = [&] {
            if constexpr (Ordered)
                return order_key(value);
            else
                return value;
        }();
        const auto item = [&] {
            if constexpr (TrackSource)
                return Entry{priority, age, index, source};
            else
                return Entry{priority, age, index};
        }();
        if constexpr (UsePlateauQueue) {
            // A clamped neighbor has the priority just popped. Its age is
            // newer than every queued entry at that priority, so append it.
            if (priority == plateau_priority_) {
                plateau_.push_back(item);
                return;
            }
        }
        if (size_ == capacity_)
            grow();
        auto child = size_++;
        auto* items = items_.get();
        while (child) {
            const auto parent = (child - 1) / arity;
            if (!smaller(item, items[parent]))
                break;
            items[child] = items[parent];
            child = parent;
        }
        items[child] = item;
    }

    WATERSHED_INLINE Entry pop() {
        auto* items = items_.get();
        if constexpr (UsePlateauQueue) {
            if (!plateau_.empty() && (size_ == 0 || smaller(plateau_.front(), items[0]))) {
                const Entry result = plateau_.front();
                plateau_.pop_front();
                return result;
            }
        }
        const Entry result = items[0];
        if constexpr (UsePlateauQueue)
            plateau_priority_ = result.priority;
        if (--size_ == 0)
            return result;
        const Entry last = items[size_];

        std::size_t parent = 0;
        for (auto left = 1u + arity * parent; left < size_; left = 1u + arity * parent) {
            if constexpr (Ordered) {
                if (size_ - left >= arity) {
                    const auto first = left + smaller(items[left + 1], items[left]);
                    const auto second = left + 2 + smaller(items[left + 3], items[left + 2]);
                    const auto best = smaller(items[second], items[first]) ? second : first;
                    if (!smaller(items[best], last))
                        break;
                    items[parent] = items[best];
                    parent = best;
                    continue;
                }
            }
            // Start with the displaced entry to preserve the binary heap's
            // behavior when floating-point comparisons are unordered.
            const Entry* next = &last;
            for (auto child = left, end = left + std::min(arity, size_ - left); child < end; ++child)
                if (smaller(items[child], *next))
                    next = items + child;
            if (next == &last)
                break;
            items[parent] = *next;
            parent = static_cast<std::size_t>(next - items);
        }
        items[parent] = last;
        return result;
    }

private:
    static constexpr std::size_t arity = Ordered ? 4 : 2;
    static constexpr bool UsePlateauQueue = Ordered && !TrackSource;

    static WATERSHED_INLINE bool smaller(const Entry& a, const Entry& b) {
        if constexpr (Ordered)
            return (a.priority < b.priority) | ((a.priority == b.priority) & (a.age < b.age));
        else
            return a.priority < b.priority || (a.priority == b.priority && a.age < b.age);
    }

    void grow() {
        const auto capacity = capacity_ ? 2 * capacity_ : 1024;
        std::unique_ptr<Entry[]> next(new Entry[capacity]);
        if (size_)
            std::copy_n(items_.get(), size_, next.get());
        items_ = std::move(next);
        capacity_ = capacity;
    }

    std::conditional_t<UsePlateauQueue, std::deque<Entry>, std::array<Entry, 0>> plateau_;
    std::uint64_t plateau_priority_ = 0;  // No finite elevation maps to zero.
    std::unique_ptr<Entry[]> items_;
    std::size_t size_ = 0;
    std::size_t capacity_ = 0;
};

template<class Position, bool TrackSource>
struct BucketItem {
    Position index;
    Position source;
};

template<class Position>
struct BucketItem<Position, false> {
    Position index;
};

template<class Position, bool TrackSource>
class FloodBuckets {
public:
    using Entry = BucketItem<Position, TrackSource>;

    bool empty() {
        while (priority_ < buckets_.size() && head_ == buckets_[priority_].size()) {
            buckets_[priority_].clear();
            ++priority_;
            head_ = 0;
        }
        return priority_ == buckets_.size();
    }

    double value(const Entry&) const { return static_cast<double>(priority_); }

    void push(double value, std::uint32_t, Position index, Position source) {
        const auto priority = static_cast<unsigned>(value);
        priority_ = std::min(priority_, priority);
        if constexpr (TrackSource)
            buckets_[priority].push_back({index, source});
        else
            buckets_[priority].push_back({index});
    }

    Entry pop() { return buckets_[priority_][head_++]; }

private:
    std::array<std::vector<Entry>, 256> buckets_;
    unsigned priority_ = 256;
    std::size_t head_ = 0;
};

template<class Position, bool TrackSource>
class FloodRadix16 {
public:
    using Entry = BucketItem<Position, TrackSource>;

    bool empty() const { return current_.empty() && !occupied_; }
    double value(const Entry&) const { return last_; }

    void push(double value, std::uint32_t, Position index, Position source) {
        const auto priority = static_cast<std::uint16_t>(value);
        if constexpr (TrackSource) insert(priority, {index, source});
        else insert(priority, {index});
    }

    Entry pop() {
        if (current_.empty()) {
            const auto level = std::countr_zero(occupied_);
            occupied_ &= occupied_ - 1;
            auto& bucket = buckets_[level];
            last_ = std::numeric_limits<std::uint16_t>::max();
            for (const auto& pending : bucket) last_ = std::min(last_, pending.priority);
            // Redistribution only moves down the radix levels. Preserve
            // arrival order: each priority always occupies a single bucket.
            for (const auto& pending : bucket) insert(pending.priority, pending.entry);
            bucket.clear();
        }
        const auto result = current_.front();
        current_.pop_front();
        return result;
    }

private:
    void insert(std::uint16_t priority, Entry entry) {
        if (priority == last_) {
            current_.push_back(entry);
        } else {
            const auto level = std::bit_width(static_cast<unsigned>(priority ^ last_)) - 1;
            buckets_[level].push_back({entry, priority});
            occupied_ |= 1u << level;
        }
    }

    struct Pending { Entry entry; std::uint16_t priority; };
    std::array<std::vector<Pending>, 16> buckets_;
    std::deque<Entry> current_;
    unsigned occupied_ = 0;
    std::uint16_t last_ = 0;
};

template<class Position>
double distance(Position a, Position b, const std::vector<Index>& strides) {
    double squared = 0;
    for (const auto wide_stride : strides) {
        const auto stride = static_cast<Position>(wide_stride);
        const double delta = static_cast<double>(a / stride - b / stride);
        squared += delta * delta;
        a %= stride;
        b %= stride;
    }
    return std::sqrt(squared);
}

// Bias the signed 32-bit age into unsigned comparison order. Unsigned wrap
// preserves the stock conversion when the insertion counter crosses INT_MAX.
constexpr std::uint32_t seed_age = UINT32_C(0x80000000);

WATERSHED_INLINE unsigned first_active_neighbor(unsigned bits) {
#if defined(_MSC_VER)
    unsigned long lane;
    _BitScanForward(&lane, bits);
    return static_cast<unsigned>(lane);
#else
    return static_cast<unsigned>(__builtin_ctz(bits));
#endif
}

enum class FloodMode { plain, line, compact };

template<class Position>
struct LabelExpansion {
    void* labels;
    std::uint8_t* mask;
    const std::vector<Index>& offsets;
    Position axis2_width;
    Position* pending;
    std::size_t* pending_lanes;
};

// Return the four lane bits for default 2-D connectivity, or the number of
// positions written to pending in offset order. The caller drains one batch
// before popping the next queue entry.
template<class Position>
using ExpandLabels = std::size_t (*)(const LabelExpansion<Position>&, Position, Position);

template<class T, class Position, FloodMode Mode>
std::size_t expand_labels(const LabelExpansion<Position>& expansion, Position index, Position source) {
    auto* labels = static_cast<T*>(expansion.labels);
    auto* mask = expansion.mask;
    if constexpr (Mode != FloodMode::plain) {
        const bool visited = Mode == FloodMode::compact ? !mask[index] : labels[index] != 0;
        if (visited && index != source)
            return 0;
    }
    const auto label = labels[source];
    const auto claim = [&](Position next) {
        labels[next] = label;
        mask[next] = 0;
    };
    if constexpr (Mode == FloodMode::compact) {
        claim(index);
    } else if constexpr (Mode == FloodMode::line) {
        if (mask[index]) {
            for (const auto offset : expansion.offsets) {
                const auto next = index + offset;
                if (mask[next] && labels[next] && labels[next] != label) {
                    mask[index] = 0;
                    break;
                }
            }
            if (mask[index])
                labels[index] = label;
        }
        // An unlabelled watershed line pixel can still propagate.
    }

    if (const auto width = expansion.axis2_width) {
        // Padding keeps these four reads in bounds, including at image edges.
        const auto* active = mask + index;
        if constexpr (Mode == FloodMode::line) {
            const auto* adjacent_labels = labels + index;
            return unsigned(active[-width] && !adjacent_labels[-width]) |
                   (unsigned(active[-1] && !adjacent_labels[-1]) << 1) |
                   (unsigned(active[1] && !adjacent_labels[1]) << 2) |
                   (unsigned(active[width] && !adjacent_labels[width]) << 3);
        } else {
            const unsigned bits = unsigned(active[-width]) | (unsigned(active[-1]) << 1) |
                                  (unsigned(active[1]) << 2) | (unsigned(active[width]) << 3);
            if constexpr (Mode == FloodMode::plain) {
                if (bits & 1) claim(index - width);
                if (bits & 2) claim(index - 1);
                if (bits & 4) claim(index + 1);
                if (bits & 8) claim(index + width);
            }
            return bits;
        }
    }

    std::size_t count = 0;
    for (std::size_t lane = 0; lane < expansion.offsets.size(); ++lane) {
        const auto next = static_cast<Position>(index + expansion.offsets[lane]);
        if (mask[next] && (Mode != FloodMode::line || !labels[next])) {
            if constexpr (Mode == FloodMode::plain)
                claim(next);
            expansion.pending[count] = next;
            if constexpr (Mode == FloodMode::compact)
                expansion.pending_lanes[count] = lane;
            ++count;
        }
    }
    return count;
}

template<class Position, FloodMode Mode, bool StopOnAgeWrap = false, class Queue>
WATERSHED_NOINLINE bool flood_queue(const double* image, const LabelExpansion<Position>& expansion,
                                   ExpandLabels<Position> expand, const std::vector<Index>& strides,
                                   const std::vector<Index>& neighbor_deltas, double compactness,
                                   const std::vector<Position>& row_indices,
                                   const std::vector<Index>& seeds, Queue& queue) {
    for (const auto p : seeds) {
        const auto seed = static_cast<Position>(p);
        queue.push(image[p], seed_age, seed, seed);
    }

    const auto axis2_width = expansion.axis2_width;
    const Position axis2_offsets[] = {-axis2_width, -1, 1, axis2_width};
    constexpr int row_steps[] = {-1, 0, 0, 1};
    constexpr int column_steps[] = {0, -1, 1, 0};
    [[maybe_unused]] const std::size_t rank = strides.size();
    [[maybe_unused]] const bool use_deltas = Mode == FloodMode::compact && !axis2_width && !neighbor_deltas.empty();
    [[maybe_unused]] std::vector<Index> base_delta(use_deltas ? rank : 0);
    std::uint32_t age = seed_age + 1;
    while (!queue.empty()) {
        const auto item = queue.pop();
        const auto source = [&] {
            if constexpr (Mode == FloodMode::plain)
                return item.index;
            else
                return item.source;
        }();
        const auto neighbors = expand(expansion, item.index, source);
        if (!neighbors)
            continue;

        const auto current_value = queue.value(item);
        Position row_delta{};
        Position column_delta{};
        if constexpr (Mode == FloodMode::compact) {
            if (axis2_width) {
                row_delta = row_indices[item.index] - row_indices[source];
                column_delta = item.index - source - row_delta * axis2_width;
            } else if (use_deltas) {
                Position a = item.index;
                Position b = source;
                for (std::size_t d = 0; d < rank; ++d) {
                    const auto stride = static_cast<Position>(strides[d]);
                    base_delta[d] = static_cast<Index>(a / stride - b / stride);
                    a %= stride;
                    b %= stride;
                }
            }
        }
        const auto visit = [&](Position next, std::size_t lane) {
            double value = image[next];
            if constexpr (Mode == FloodMode::compact) {
                double separation;
                if (axis2_width) {
                    const double dy = static_cast<double>(row_delta + row_steps[lane]);
                    const double dx = static_cast<double>(column_delta + column_steps[lane]);
                    separation = std::sqrt(dy * dy + dx * dx);
                } else if (use_deltas) {
                    double squared = 0;
                    const Index* nd = neighbor_deltas.data() + lane * rank;
                    for (std::size_t d = 0; d < rank; ++d) {
                        const double delta = static_cast<double>(base_delta[d] + nd[d]);
                        squared += delta * delta;
                    }
                    separation = std::sqrt(squared);
                } else {
                    separation = distance(next, source, strides);
                }
                value += compactness * separation;
            }
            if (value < current_value)
                value = current_value;
            if constexpr (StopOnAgeWrap)
                if (age == std::numeric_limits<std::uint32_t>::max()) return false;
            queue.push(value, ++age, next, source);
            return true;
        };
        if (axis2_width) {
            auto bits = static_cast<unsigned>(neighbors);
            while (bits) {
                const auto lane = first_active_neighbor(bits);
                if (!visit(item.index + axis2_offsets[lane], lane)) return false;
                bits &= bits - 1;
            }
        } else {
            for (std::size_t j = 0; j < neighbors; ++j) {
                if (!visit(expansion.pending[j], Mode == FloodMode::compact ? expansion.pending_lanes[j] : std::size_t{0}))
                    return false;
            }
        }
    }
    return true;
}

template<class Position, FloodMode Mode>
WATERSHED_NOINLINE bool run_watershed_mode(const double* elevations, void* labels,
                                          std::uint8_t* active, const std::vector<Index>& offsets,
                                          const std::vector<Index>& strides,
                                          const std::vector<Index>& neighbor_deltas, double compactness,
                                          Position axis2_width, std::size_t width, std::size_t count,
                                          std::size_t padded_count, const std::vector<Index>& seeds,
                                          bool ordered, bool byte_range, bool uint16_image,
                                          ExpandLabels<Position> expand) {
    std::unique_ptr<Position[]> pending;
    std::unique_ptr<std::size_t[]> pending_lanes;
    if (!axis2_width && !offsets.empty()) {
        pending = std::make_unique_for_overwrite<Position[]>(offsets.size());
        if constexpr (Mode == FloodMode::compact)
            pending_lanes = std::make_unique_for_overwrite<std::size_t[]>(offsets.size());
    }
    const LabelExpansion<Position> expansion{labels, active, offsets, axis2_width,
                                             pending.get(), pending_lanes.get()};

    std::vector<Position> row_indices;
    if constexpr (Mode == FloodMode::compact) {
        if (axis2_width) {
            row_indices.resize(padded_count);
            const auto stride = static_cast<std::size_t>(axis2_width);
            const auto height = count / width;
            for (std::size_t y = 1; y <= height; ++y)
                std::fill_n(row_indices.data() + y * stride + 1, width, static_cast<Position>(y));
        }
    }
    const auto capacity = std::max(seeds.size(), std::min(count, std::size_t(1024)));
    if constexpr (Mode != FloodMode::compact) {
        if (ordered && byte_range) {
            FloodBuckets<Position, Mode == FloodMode::line> buckets;
            return flood_queue<Position, Mode>(elevations, expansion, expand, strides, neighbor_deltas,
                                               compactness, row_indices, seeds, buckets);
        }
        if (ordered && uint16_image) {
            FloodRadix16<Position, Mode == FloodMode::line> radix;
            return flood_queue<Position, Mode, Mode == FloodMode::line>(
                elevations, expansion, expand, strides, neighbor_deltas, compactness, row_indices, seeds, radix);
        }
    }
    if (ordered) {
        FloodHeap<Position, Mode != FloodMode::plain, true> heap(capacity);
        return flood_queue<Position, Mode>(elevations, expansion, expand, strides, neighbor_deltas,
                                           compactness, row_indices, seeds, heap);
    } else {
        FloodHeap<Position, Mode != FloodMode::plain, false> heap(capacity);
        return flood_queue<Position, Mode>(elevations, expansion, expand, strides, neighbor_deltas,
                                           compactness, row_indices, seeds, heap);
    }
}

#undef WATERSHED_NOINLINE
#undef WATERSHED_INLINE

}  // namespace

template<class T>
static void watershed_unsigned_into(const void* image, const unsigned char* markers, const std::uint8_t* mask,
                                    std::size_t count, const std::size_t* shape, std::size_t rank,
                                    double compactness, bool watershed_line, unsigned char* output,
                                    const WatershedNeighborhood* neighborhood, bool boolean_markers,
                                    bool uint16_image) {
    static_assert(std::is_unsigned_v<T>);
    if (std::find(shape, shape + rank, 0) != shape + rank) {
        if (count)
            throw std::invalid_argument("watershed count disagrees with empty shape");
        return;
    }

    const auto max = static_cast<std::size_t>(std::numeric_limits<Index>::max());
    std::vector<Index> strides(rank);
    std::vector<Index> row_advances(rank);
    std::size_t padded_count = 1;
    std::size_t original_count = 1;
    Index first = 0;
    for (auto axis = rank; axis-- > 0;) {
        const auto padding = neighborhood ? neighborhood->padding[axis] : 1;
        if (shape[axis] > max || padding > (max - shape[axis]) / 2 ||
            shape[axis] + 2 * padding > max / padded_count)
            throw std::invalid_argument("watershed padded dimensions are too large");
        strides[axis] = static_cast<Index>(padded_count);
        first += static_cast<Index>(padding * padded_count);
        row_advances[axis] = static_cast<Index>(2 * padding * padded_count);
        original_count *= shape[axis];
        padded_count *= shape[axis] + 2 * padding;
    }
    if (count != original_count || !image || !markers || !output)
        throw std::invalid_argument("watershed buffers do not match shape");

    std::vector<Index> axis_offsets;
    if (!neighborhood) {
        for (const auto stride : strides)
            axis_offsets.push_back(-stride);
        axis_offsets.insert(axis_offsets.end(), strides.rbegin(), strides.rend());
    }
    const auto& offsets = neighborhood ? neighborhood->offsets : axis_offsets;
    for (const auto offset : offsets) {
        if (offset < -first || offset > first)
            throw std::invalid_argument("watershed offsets exceed padded storage");
    }

    std::unique_ptr<double[]> elevations(new double[padded_count]);
    std::unique_ptr<T[]> labels(new T[padded_count]);
    std::vector<std::uint8_t> active(padded_count);
    // Walk row starts with an odometer, skipping padding rather than dividing
    // each pixel index to recover coordinates.
    std::vector<std::size_t> coordinates(rank, 0);
    const auto width = shape[rank - 1];
    auto visit_rows = [&](const auto& visit) {
        Index row = first;
        for (std::size_t start = 0; start < count; start += width) {
            visit(start, row);
            if (start + width == count)
                break;
            row += static_cast<Index>(width) + row_advances.back();
            for (auto axis = rank - 1; axis-- > 0;) {
                if (++coordinates[axis] < shape[axis])
                    break;
                coordinates[axis] = 0;
                row += row_advances[axis];
            }
        }
    };

    bool finite = true;
    bool byte_range = compactness == 0;
    std::vector<Index> seeds;
    const auto prepare = [&](const auto* values) {
        visit_rows([&](std::size_t start, Index row) {
            for (std::size_t column = 0; column < width; ++column) {
                const auto i = start + column;
                const auto p = row + static_cast<Index>(column);
                const double value = values[i];
                elevations[p] = value;
                finite &= std::isfinite(value);
                if (byte_range && !(value >= 0 && value <= 255 && value == static_cast<unsigned>(value)))
                    byte_range = false;
                const bool included = !mask || mask[i];
                T marker;
                std::memcpy(&marker, markers + i * sizeof(T), sizeof(T));
                active[p] = included && ((watershed_line && !(compactness > 0)) || !marker);
                labels[p] = included ? (boolean_markers ? T(marker != 0) : marker) : T(0);
                if (included && marker)
                    seeds.push_back(p);
            }
        });
    };
    if (uint16_image) prepare(static_cast<const std::uint16_t*>(image));
    else prepare(static_cast<const double*>(image));
    // All seeds have the same age. The stock binary heap's layout breaks
    // equal seed priorities, and NaNs are unordered under its comparator.
    // Later entries have a total order until the signed insertion age wraps.
    const auto max_pushes_per_pixel = (compactness > 0 || watershed_line)
        ? std::max(std::size_t(1), offsets.size()) : 1;
    bool ordered = finite && std::isfinite(compactness) &&
        count <= (seed_age - 2) / max_pushes_per_pixel;
    if (ordered && seeds.size() > 1) {
        if (byte_range) {
            std::bitset<256> seen;
            for (const auto p : seeds) {
                const auto key = static_cast<unsigned>(elevations[p]);
                if (seen.test(key)) {
                    ordered = false;
                    break;
                }
                seen.set(key);
            }
        } else {
            std::unordered_set<std::uint64_t> seen;
            for (const auto p : seeds) {
                if (!seen.insert(order_key(elevations[p])).second) {
                    ordered = false;
                    break;
                }
            }
        }
    }

    std::vector<Index> neighbor_deltas;
    if (compactness > 0 && (neighborhood || rank != 2) && !offsets.empty()) {
        neighbor_deltas.resize(offsets.size() * rank);
        bool valid_deltas = true;
        for (std::size_t k = 0; k < offsets.size() && valid_deltas; ++k) {
            Index u = first + offsets[k];
            for (std::size_t d = 0; d < rank; ++d) {
                const auto pad = static_cast<Index>(neighborhood ? neighborhood->padding[d] : 1);
                const auto coord = u / strides[d];
                u %= strides[d];
                if (coord < 0 || coord > 2 * pad) {
                    valid_deltas = false;
                    break;
                }
                neighbor_deltas[k * rank + d] = coord - pad;
            }
        }
        if (!valid_deltas) neighbor_deltas.clear();
    }

    const auto dispatch = [&](auto position) {
        using Position = decltype(position);
        const auto axis2_width = static_cast<Position>(!neighborhood && rank == 2 ? strides[0] : 0);
        const auto run = [&]<FloodMode Mode>() {
            return run_watershed_mode<Position, Mode>(
                elevations.get(), labels.get(), active.data(), offsets, strides, neighbor_deltas,
                compactness, axis2_width, width, count, padded_count, seeds, ordered, byte_range, uint16_image,
                expand_labels<T, Position, Mode>);
        };
        if (compactness > 0) return run.template operator()<FloodMode::compact>();
        if (watershed_line) return run.template operator()<FloodMode::line>();
        return run.template operator()<FloodMode::plain>();
    };
    const auto flood = [&] {
        return padded_count <= static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())
            ? dispatch(std::int32_t{}) : dispatch(Index{});
    };
    if (!flood()) {
        // A line pixel can forward duplicate queue entries even after being
        // excluded. If that exceeds the FIFO age range, replay from the
        // original markers using the reference heap.
        ordered = false;
        seeds.clear();
        std::fill(coordinates.begin(), coordinates.end(), 0);
        prepare(static_cast<const std::uint16_t*>(image));
        flood();
    }

    std::fill(coordinates.begin(), coordinates.end(), 0);
    visit_rows([&](std::size_t start, Index row) {
        std::memcpy(output + start * sizeof(T), labels.get() + row, width * sizeof(T));
    });
}

template<class T>
void watershed_into(const double* image, const T* markers, const std::uint8_t* mask,
                    std::size_t count, const std::size_t* shape, std::size_t rank,
                    double compactness, bool watershed_line, T* output,
                    const WatershedNeighborhood* neighborhood, bool boolean_markers) {
    if (!rank || !shape || (neighborhood && neighborhood->padding.size() != rank) ||
        (boolean_markers && !std::is_same_v<T, std::uint8_t>))
        throw std::invalid_argument("invalid watershed dimensions or marker type");

    // Marker values are copied or compared for equality and zero. Transfer
    // their bytes at the boundary so signed labels keep their bit patterns.
    using U = std::make_unsigned_t<T>;
    watershed_unsigned_into<U>(image, reinterpret_cast<const unsigned char*>(markers), mask,
                               count, shape, rank, compactness, watershed_line,
                               reinterpret_cast<unsigned char*>(output), neighborhood, boolean_markers, false);
}

// Binding-only entry: widen uint16 samples as they are copied into the padded image.
void watershed_u16_into(const std::uint16_t* image, const void* markers, const std::uint8_t* mask,
                        std::size_t count, const std::size_t* shape, std::size_t rank,
                        double compactness, bool line, void* output, const WatershedNeighborhood* neighborhood,
                        bool boolean_markers, std::size_t marker_bytes) {
    if (!rank || !shape || (neighborhood && neighborhood->padding.size() != rank))
        throw std::invalid_argument("invalid watershed dimensions or marker type");
    const auto run = [&](auto marker) {
        watershed_unsigned_into<decltype(marker)>(image, static_cast<const unsigned char*>(markers), mask,
            count, shape, rank, compactness, line, static_cast<unsigned char*>(output),
            neighborhood, boolean_markers, true);
    };
    switch (marker_bytes) {
    case 1: run(std::uint8_t{}); break;
    case 2: run(std::uint16_t{}); break;
    case 4: run(std::uint32_t{}); break;
    case 8: run(std::uint64_t{}); break;
    }
}

#define INSTANTIATE(T) \
    template void watershed_into<T>(const double*, const T*, const std::uint8_t*, \
                                    std::size_t, const std::size_t*, std::size_t, \
                                    double, bool, T*, const WatershedNeighborhood*, bool)
INSTANTIATE(std::int8_t);
INSTANTIATE(std::uint8_t);
INSTANTIATE(std::int16_t);
INSTANTIATE(std::uint16_t);
INSTANTIATE(std::int32_t);
INSTANTIATE(std::uint32_t);
INSTANTIATE(std::int64_t);
INSTANTIATE(std::uint64_t);
#undef INSTANTIATE

}  // namespace slimcv
