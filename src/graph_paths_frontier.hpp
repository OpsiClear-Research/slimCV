#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#if defined(_MSC_VER)
#ifndef SLIMCV_NOINLINE
#define SLIMCV_NOINLINE __declspec(noinline)
#endif
#ifndef SLIMCV_FORCEINLINE
#define SLIMCV_FORCEINLINE __forceinline
#endif
#elif defined(__GNUC__) || defined(__clang__)
#ifndef SLIMCV_NOINLINE
#define SLIMCV_NOINLINE __attribute__((noinline))
#endif
#ifndef SLIMCV_FORCEINLINE
#define SLIMCV_FORCEINLINE __attribute__((always_inline)) inline
#endif
#else
#ifndef SLIMCV_NOINLINE
#define SLIMCV_NOINLINE
#endif
#ifndef SLIMCV_FORCEINLINE
#define SLIMCV_FORCEINLINE inline
#endif
#endif

namespace slimcv::detail {

inline constexpr double kFrontierInfinity = std::numeric_limits<double>::infinity();
inline constexpr std::uint32_t kFrontierAbsent = (std::numeric_limits<std::uint32_t>::max)();
inline constexpr std::int32_t kFrontierMaxSlots = (std::numeric_limits<std::int32_t>::max)() / 2;

// 8-ary cache-line-aligned tournament tree parameterized by a TU-local
// SelectBest8 policy so scalar and /arch:AVX2 TUs remain ODR-safe.
// Equal priorities choose the leftmost slot; extraction moves the last slot
// into the vacancy, preserving scikit-image traceback and callback order.
template<class SelectBest8>
class TournamentTree {
public:
    TournamentTree(std::int32_t size, std::uint32_t* external_slots = nullptr,
                   SelectBest8 selector = {})
        : selector_(selector) {
        if (!external_slots) {
            owned_slots_.assign(static_cast<std::size_t>(size), kFrontierAbsent);
            slots_ = owned_slots_.data();
        } else {
            slots_ = external_slots;
        }
        const auto expected = std::min<std::int32_t>(size / 128, 4096);
        while (capacity_ < static_cast<std::size_t>(expected)) {
            capacity_ = next_capacity(capacity_);
        }
        first_leaf_ = first_leaf_for(capacity_);
        nodes_.reserve(capacity_);
        tree_.resize(block_count());
        rebuild();
    }

    bool empty() const { return nodes_.empty(); }
    const std::vector<std::int32_t>& nodes() const { return nodes_; }

    void reset_slots(std::vector<std::int32_t> slots) {
        if (slots.empty()) return;
        if (slots.size() > static_cast<std::size_t>(kFrontierMaxSlots)) {
            throw std::invalid_argument("too many retained graph frontier slots");
        }
        while (slots.size() > capacity_) {
            capacity_ = next_capacity(capacity_);
        }
        first_leaf_ = first_leaf_for(capacity_);
        // Retain prior slot indices without clearing priorities or cross
        // references so repeated searches reproduce scikit-image extraction order.
        nodes_ = std::move(slots);
        nodes_.reserve(capacity_);
        tree_.resize(block_count());
        rebuild();
    }

    std::vector<std::int32_t> remaining_slots() { return std::move(nodes_); }

    bool push_checked(double value, std::int32_t node) {
        auto position = slots_[node];
        if (position == kFrontierAbsent) {
            if (nodes_.size() == capacity_) grow();
            position = static_cast<std::uint32_t>(nodes_.size());
            slots_[node] = position;
            nodes_.push_back(node);
        } else if (!(value < priority(first_leaf_ + position))) {
            return false;
        }
        sift_up(first_leaf_ + position, position, value);
        return true;
    }

    SLIMCV_FORCEINLINE void push_tentative(double value, std::int32_t node) {
        auto position = slots_[node];
        if (position == kFrontierAbsent) {
            if (nodes_.size() == capacity_) grow();
            position = static_cast<std::uint32_t>(nodes_.size());
            slots_[node] = position;
            nodes_.push_back(node);
        }
        sift_up(first_leaf_ + position, position, value);
    }

    void push_replace(double value, std::int32_t node) {
        auto position = slots_[node];
        if (position == kFrontierAbsent) {
            if (nodes_.size() == capacity_) grow();
            position = static_cast<std::uint32_t>(nodes_.size());
            slots_[node] = position;
            nodes_.push_back(node);
        }
        const auto leaf = first_leaf_ + position;
        priority(leaf) = value;
        propagate(leaf);
    }

    SLIMCV_FORCEINLINE std::pair<std::int32_t, double> pop() {
        const auto position = winners_[0];
        const auto leaf = first_leaf_ + position;
        const auto node = nodes_[position];
        const auto value = priority(leaf);
        const auto last_pos = nodes_.size() - 1;
        const auto last = first_leaf_ + last_pos;
        const auto moved = nodes_.back();
        nodes_[position] = moved;
        if (node >= 0 && slots_[node] == position) slots_[node] = kFrontierAbsent;
        if (position < last_pos && moved >= 0) {
            slots_[moved] = static_cast<std::uint32_t>(position);
        }
        nodes_.pop_back();
        priority(leaf) = priority(last);
        priority(last) = kFrontierInfinity;
        propagate(leaf);
        const auto last_parent = parent_of(last);
        if (parent_of(leaf) != last_parent && winners_[last_parent] == last - first_leaf_) {
            propagate(last);
        }
        return {node, value};
    }

private:
    struct alignas(64) TreeBlock {
        std::array<double, 8> values;
        TreeBlock() { values.fill(kFrontierInfinity); }
    };

    static std::size_t next_capacity(std::size_t cap) {
        if (cap < 256) return 256;
        if (cap < 1024) return 1024;
        if (cap < 4096) return 4096;
        return cap * 8;
    }

    static std::size_t first_leaf_for(std::size_t cap) {
        if (cap <= 64) return 9;
        if (cap <= 512) return 73;
        if (cap <= 4096) return 585;
        std::size_t pow8 = 4096;
        while (pow8 < cap) pow8 *= 8;
        return (pow8 - 1) / 7;
    }

    static SLIMCV_FORCEINLINE std::size_t parent_of(std::size_t child) {
        return (child - 1) >> 3;
    }

    SLIMCV_FORCEINLINE double& priority(std::size_t index) {
        index += 7;
        return tree_[index >> 3].values[index & 7];
    }

    std::size_t block_count() const { return (first_leaf_ + capacity_ + 14) / 8; }

    SLIMCV_FORCEINLINE void sift_up(std::size_t leaf, std::uint32_t position, double value) {
        priority(leaf) = value;
        for (auto parent = parent_of(leaf);; parent = parent_of(parent)) {
            const double parent_priority = priority(parent);
            if (!(value < parent_priority ||
                  (value == parent_priority && position < winners_[parent]))) {
                break;
            }
            winners_[parent] = position;
            priority(parent) = value;
            if (parent == 0) break;
        }
    }

    SLIMCV_FORCEINLINE void propagate(std::size_t leaf) {
        auto parent = parent_of(leaf);
        auto best = selector_(tree_[parent + 1].values.data());
        auto child = 8 * parent + 1 + best.offset;
        const auto position = static_cast<std::uint32_t>(child - first_leaf_);
        if (position == winners_[parent] && best.value == priority(parent)) return;
        winners_[parent] = position;
        priority(parent) = best.value;
        while (parent != 0) {
            parent = parent_of(parent);
            best = selector_(tree_[parent + 1].values.data());
            child = 8 * parent + 1 + best.offset;
            const auto winner = winners_[child];
            if (winner == winners_[parent] && best.value == priority(parent)) return;
            winners_[parent] = winner;
            priority(parent) = best.value;
        }
    }

    void rebuild() {
        winners_.resize(first_leaf_);
        const std::size_t limit = first_leaf_ + capacity_;
        for (auto parent = first_leaf_; parent != 0;) {
            --parent;
            if (8 * parent + 1 >= limit) {
                winners_[parent] = 0;
                priority(parent) = kFrontierInfinity;
                continue;
            }
            const auto best = selector_(tree_[parent + 1].values.data());
            const auto child = 8 * parent + 1 + best.offset;
            winners_[parent] = child < first_leaf_
                ? winners_[child]
                : static_cast<std::uint32_t>(child - first_leaf_);
            priority(parent) = best.value;
        }
    }

    SLIMCV_NOINLINE void grow() {
        if (capacity_ > (std::numeric_limits<std::size_t>::max)() / 8) {
            throw std::length_error("graph frontier is too large");
        }
        const auto old_capacity = capacity_;
        const auto old_first_leaf = first_leaf_;
        capacity_ = next_capacity(capacity_);
        first_leaf_ = first_leaf_for(capacity_);
        nodes_.reserve(capacity_);
        tree_.resize(block_count());
        if (first_leaf_ != old_first_leaf) {
            for (std::size_t i = 0; i < old_capacity; ++i) {
                priority(first_leaf_ + i) = priority(old_first_leaf + i);
            }
        }
        rebuild();
    }

    SelectBest8 selector_;
    std::uint32_t* slots_ = nullptr;
    std::vector<std::uint32_t> owned_slots_;
    std::vector<std::uint32_t> winners_;
    std::vector<std::int32_t> nodes_;
    std::size_t capacity_ = 64;
    std::size_t first_leaf_ = 9;
    std::vector<TreeBlock> tree_;
};

// 64-byte-aligned 8-ary SoA indexed min-heap with dummy slots [0..6], root at 7,
// children of i at c0 = (i - 6) << 3 (always 64B aligned), parent at (c >> 3) + 6,
// and an 8-element +infinity sentinel tail [end_..end_+7].
// External slot[node] encoding: 0 = unvisited, 1 = settled, >= 7 = live heap index.
template<class SelectBest8>
class IndexedHeap8 {
public:
    void init(std::size_t initial_cap, std::vector<double>& keys_buf,
              std::vector<std::uint32_t>& nodes_buf, std::uint32_t* slots,
              SelectBest8 selector = {}) {
        keys_buf_ = &keys_buf;
        nodes_buf_ = &nodes_buf;
        slots_ = slots;
        selector_ = selector;
        if (initial_cap < 256) initial_cap = 256;
        if (keys_buf_->size() < initial_cap + 22) {
            keys_buf_->resize(initial_cap + 22);
        }
        pad_ = align_pad(keys_buf_->data());
        keys_ = keys_buf_->data() + pad_;
        cap_ = initial_cap;
        end_ = 7;
        limit_ = 7 + cap_;
        std::fill_n(keys_ + 7, cap_ + 8, kFrontierInfinity);
        if (nodes_buf_->size() < 7 + cap_) {
            nodes_buf_->resize(7 + cap_);
        }
        nodes_ = nodes_buf_->data();
    }

    bool empty() const { return end_ == 7; }
    std::size_t size() const { return end_ - 7; }
    double top_key() const { return keys_[7]; }
    std::uint32_t top_node() const { return nodes_[7]; }
    std::size_t end() const { return end_; }
    std::uint32_t node_at(std::size_t idx) const { return nodes_[idx]; }

    SLIMCV_FORCEINLINE void push_or_decrease(double dist, std::uint32_t node) {
        std::size_t pos = slots_[node];
        if (pos < 7) {
            if (end_ == limit_) [[unlikely]] grow();
            pos = end_++;
        }
        while (pos > 7) {
            const std::size_t parent = (pos >> 3) + 6;
            const double pkey = keys_[parent];
            if (!(dist < pkey)) break;
            const std::uint32_t pnode = nodes_[parent];
            keys_[pos] = pkey;
            nodes_[pos] = pnode;
            slots_[pnode] = static_cast<std::uint32_t>(pos);
            pos = parent;
        }
        keys_[pos] = dist;
        nodes_[pos] = node;
        slots_[node] = static_cast<std::uint32_t>(pos);
    }

    SLIMCV_FORCEINLINE void pop_settle() {
        const std::uint32_t popped = nodes_[7];
        slots_[popped] = 1u;
        --end_;
        const double last_key = keys_[end_];
        const std::uint32_t last_node = nodes_[end_];
        keys_[end_] = kFrontierInfinity;
        if (end_ > 7) {
            std::size_t pos = 7;
            for (;;) {
                const std::size_t c0 = (pos - 6) << 3;
                if (c0 >= end_) break;
                const auto best = selector_(keys_ + c0);
                if (!(best.value < last_key)) break;
                const std::size_t child = c0 + best.offset;
                const std::uint32_t cnode = nodes_[child];
                keys_[pos] = best.value;
                nodes_[pos] = cnode;
                slots_[cnode] = static_cast<std::uint32_t>(pos);
                pos = child;
            }
            keys_[pos] = last_key;
            nodes_[pos] = last_node;
            slots_[last_node] = static_cast<std::uint32_t>(pos);
        }
    }

private:
    static std::size_t align_pad(const double* ptr) {
        const std::uintptr_t raw = reinterpret_cast<std::uintptr_t>(ptr);
        const std::uintptr_t aligned = (raw + 63u) & ~std::uintptr_t{63};
        return static_cast<std::size_t>((aligned - raw) / sizeof(double));
    }

    SLIMCV_NOINLINE void grow() {
        if (cap_ > (keys_buf_->max_size() - 22) / 2
            || cap_ > ((std::numeric_limits<std::uint32_t>::max)() - 7) / 2) {
            throw std::length_error("graph frontier is too large");
        }
        const std::size_t new_cap = cap_ * 2;
        if (keys_buf_->size() >= pad_ + 7 + new_cap + 8) {
            std::fill_n(keys_ + limit_ + 8, new_cap - cap_, kFrontierInfinity);
        } else {
            std::vector<double> next_keys(new_cap + 22, kFrontierInfinity);
            const std::size_t new_pad = align_pad(next_keys.data());
            std::memcpy(next_keys.data() + new_pad + 7, keys_ + 7, (end_ - 7) * sizeof(double));
            keys_buf_->swap(next_keys);
            pad_ = new_pad;
            keys_ = keys_buf_->data() + pad_;
        }
        cap_ = new_cap;
        limit_ = 7 + cap_;
        if (nodes_buf_->size() < 7 + cap_) {
            nodes_buf_->resize(7 + cap_);
        }
        nodes_ = nodes_buf_->data();
    }

    SelectBest8 selector_;
    std::vector<double>* keys_buf_ = nullptr;
    std::vector<std::uint32_t>* nodes_buf_ = nullptr;
    double* keys_ = nullptr;
    std::uint32_t* nodes_ = nullptr;
    std::uint32_t* slots_ = nullptr;
    std::size_t pad_ = 0;
    std::size_t cap_ = 0;
    std::size_t end_ = 7;
    std::size_t limit_ = 7;
};

} // namespace slimcv::detail
