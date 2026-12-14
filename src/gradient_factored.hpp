#pragma once

#include "gradient_nd_detail.hpp"
#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <utility>

namespace slimcv::detail::factored {
using std::size_t;

struct Scalar {
    static constexpr size_t lanes = 1;
    template<class T> static double load(const T* p) { return *p; }
    template<class T> static void store(T* p, double x) { *p = T(x); }
    static double add(double a, double b) { return a + b; }
    static float add(float a, float b) { return a + b; }
    static double sub(double a, double b) { return a - b; }
    static double mul(double a, double b) { return a * b; }
    static float square(double x) {
        const auto f = float(x);
        return f * f;
    }
    static void finish(float* p, float sum, float divisor) { *p = std::sqrt(sum) / divisor; }
};

template<class V, class F>
inline void blocks(size_t count, const F& f) {
    // Each pass reads from disjoint rows. Overlap its last vector rather
    // than peeling the same one or two halo columns on every row.
    if constexpr (V::lanes > 1) {
        if (count >= V::lanes) {
            for (size_t x = 0; x < count - V::lanes; x += V::lanes) f(V{}, x);
            f(V{}, count - V::lanes);
            return;
        }
    }
    for (size_t x = 0; x < count; ++x) f(Scalar{}, x);
}

struct Taps {
    using Storage = double;
    double side, center;
    float divisor;

    template<class V> static auto sample(V v, const float* p) { return v.load(p); }
    template<class V, class D> static auto square(V v, D x) { return v.square(x); }

    template<class V, class D>
    auto smooth(V v, D a, D b, D c) const {
        return v.add(v.mul(v.add(a, c), side), v.mul(b, center));
    }
};

// A row holds the derivatives of the axes already processed, followed by
// their joint smoothing. Keep only three such rows and one Y pass per worker.
// The extra columns are real neighbours at strip cuts, reflected only at X edges.
template<size_t Rank, class V, class Kernel>
struct Strip {
    // Bound the scratch plus the active input rows to a small L1 working set.
    static constexpr size_t width = Rank == 3 ? 256 : 128;
    static constexpr size_t pitch = width + 2 * V::lanes;
    using Storage = typename Kernel::Storage;
    struct Row { Storage ch[Rank - 1][pitch]; };
    alignas(32) Row ring[3];
    alignas(32) Storage mixed[Rank][pitch];

    void run(const float* const* planes, float* dst, size_t rows, size_t cols,
             size_t y0, size_t y1, size_t x0, size_t n, const Kernel& taps) {
        const auto left = x0 ? x0 - 1 : 0;
        const auto span = n + (x0 != 0) + (x0 + n < cols);
        const auto start = x0 ? 0 : V::lanes;
        const auto halo = x0 ? 0 : V::lanes - 1;
        const auto outer = [&](size_t y, const auto& emit) {
            const auto base = y * cols + left;
            blocks<V>(span, [&](auto v, size_t x) {
                // Share the three depth loads between smoothing and differencing.
                const auto depth = [&](size_t i) {
                    const auto a = taps.sample(v, planes[i] + base + x);
                    const auto b = taps.sample(v, planes[i+1] + base + x);
                    const auto c = taps.sample(v, planes[i+2] + base + x);
                    struct Pair { decltype(a) smooth, diff; };
                    return Pair{taps.smooth(v, a, b, c), v.sub(c, a)};
                };
                const auto a = depth(0);
                if constexpr (Rank == 4) {
                    const auto b = depth(3), c = depth(6);
                    emit(v, x, 0, v.sub(c.smooth, a.smooth));
                    emit(v, x, 1, taps.smooth(v, a.diff, b.diff, c.diff));
                    emit(v, x, 2, taps.smooth(v, a.smooth, b.smooth, c.smooth));
                } else {
                    emit(v, x, 0, a.diff);
                    emit(v, x, 1, a.smooth);
                }
            });
        };

        auto* prev = &ring[0];
        auto* cur = &ring[1];
        auto* next = &ring[2];
        const auto prime = [&](size_t y, Row& row) {
            outer(y, [&](auto v, size_t x, size_t d, auto value) { v.store(row.ch[d] + x, value); });
        };
        if (y0) prime(y0 - 1, *prev);
        prime(y0, *cur);
        for (auto y = y0; y < y1; ++y) {
            const auto& top = y ? *prev : *cur;
            const auto mix = [&](auto v, size_t x, size_t d, auto c) {
                const auto a = v.load(top.ch[d] + x);
                const auto b = v.load(cur->ch[d] + x);
                const auto s = taps.smooth(v, a, b, c);
                if (d == Rank - 2) {
                    v.store(mixed[d] + start + x, v.sub(c, a));
                    v.store(mixed[d+1] + start + x, s);
                } else v.store(mixed[d] + start + x, s);
            };
            if (y + 1 < rows) {
                // Feed the new depth results directly into Y, retaining them
                // in the ring for the two following rows.
                outer(y + 1, [&](auto v, size_t x, size_t d, auto c) {
                    v.store(next->ch[d] + x, c);
                    mix(v, x, d, c);
                });
            } else {
                blocks<V>(span, [&](auto v, size_t x) {
                    for (size_t d = 0; d < Rank - 1; ++d) mix(v, x, d, v.load(cur->ch[d] + x));
                });
            }
            for (auto& channel : mixed) {
                if (!x0) channel[halo] = channel[halo+1];
                if (x0 + n == cols) channel[halo+n+1] = channel[halo+n];
            }

            // The exact contractions end here. Round each response to f32
            // before its square and preserve the SDK's axis order and division.
            auto* out = dst + y * cols + x0;
            blocks<V>(n, [&](auto v, size_t x) {
                const auto component = [&](size_t d) {
                    const auto* p = mixed[d] + halo + x;
                    return taps.square(v, taps.smooth(v, v.load(p), v.load(p+1), v.load(p+2)));
                };
                auto sum = v.add(component(0), component(1));
                if constexpr (Rank == 4) sum = v.add(sum, component(2));
                const auto* p = mixed[Rank-1] + halo + x;
                const auto dx = v.sub(v.load(p+2), v.load(p));
                sum = v.add(sum, taps.square(v, dx));
                v.finish(out + x, sum, taps.divisor);
            });
            std::swap(prev, cur);
            std::swap(cur, next);
        }
    }
};

template<size_t Rank, class V, class Kernel>
void apply(const float* src, float* dst, std::span<const size_t> shape, const Kernel& taps,
           size_t begin, size_t end) {
    const auto depth = shape[Rank-3], rows = shape[Rank-2], cols = shape[Rank-1];
    const auto area = rows * cols;
    Strip<Rank, V, Kernel> strip;
    while (begin < end) {
        const auto plane = begin / area, z = plane % depth;
        const auto y = (begin % area) / cols, x = begin % cols;
        const auto full = x ? 0 : std::min(rows - y, (end - begin) / cols);
        const auto height = full ? full : 1;
        const auto width = full ? cols : std::min(cols - x, end - begin);
        const float* planes[Rank == 4 ? 9 : 3];
        const auto group = [&](size_t i, size_t p) {
            const auto* center = src + p * area;
            planes[i] = z ? center - area : center;
            planes[i+1] = center;
            planes[i+2] = z + 1 < depth ? center + area : center;
        };
        if constexpr (Rank == 4) {
            group(0, plane < depth ? plane : plane - depth);
            group(3, plane);
            group(6, plane + depth < shape[0] * depth ? plane + depth : plane);
        } else group(0, plane);
        for (auto i = x; i < x + width;) {
            const auto remaining = x + width - i;
            auto n = std::min(strip.width, remaining);
            // Balance the final two strips instead of streaming a narrow
            // scalar remainder through every row of the plane.
            if (remaining > strip.width && remaining < 2 * strip.width)
                n = (remaining + 2 * V::lanes - 1) / (2 * V::lanes) * V::lanes;
            strip.run(planes, dst + plane * area, rows, cols, y, y + height, i, n, taps);
            i += n;
        }
        begin += height * width;
    }
}

struct Range {
    std::uint32_t low = UINT32_MAX, high = 0, quantum = UINT32_MAX;

    bool exact(size_t shift) const {
        if (!high) return true;
        const auto lo = (low + 1u) >> 23, hi = high >> 23;
        // In units of 2^(emin-23), every input has magnitude < 2^(24+emax-emin).
        // The integer tap L1 norm is 2 * 2^shift, bounding every partial product
        // and sum in both orders. If this fits 53 bits, even cancellation is exact.
        // The dyadic denominators can be folded into each smooth: even the
        // smallest input quantum scaled by 2^-shift is normal in double.
        return lo && hi != 255 && 25 + hi + shift <= 53 + lo;
    }
};

template<class V>
Range range(const float* src, size_t count, bool sobel3) {
    // Integer inspection avoids touching signalling NaNs. Subtracting one
    // maps both zeros to UINT32_MAX so they never lower the nonzero minimum.
    Range r;
    size_t i = 0;
    if constexpr (V::lanes > 1) i = V::range(src, count, r, sobel3);
    for (; i < count; ++i) {
        const auto mag = std::bit_cast<std::uint32_t>(src[i]) & 0x7fffffffu;
        r.low = std::min(r.low, mag - 1u);
        r.high = std::max(r.high, mag);
    }
    return r;
}

template<class V>
bool try_apply(const float* src, float* dst, std::span<const size_t> shape, EdgeFilter filter, int workers) {
    size_t count = 1;
    for (auto extent : shape) count *= extent;
    const bool scharr = filter == EdgeFilter::scharr;
    const bool sobel3 = !scharr && shape.size() == 3 && V::lanes > 1;
    const auto shift = (scharr ? 4u : 2u) * (shape.size() - 1);
    workers = gradient_nd_workers(count, shape.size(), shape.size(), workers);
    const auto run = [&](size_t begin, size_t end, const Range& bounds) {
        const Taps taps{scharr ? 3./16 : .25, scharr ? 10./16 : .5,
                        float(std::sqrt(double(shape.size())))};
        if constexpr (V::lanes > 1) {
            if (sobel3 && V::integer_sobel(src, dst, shape, taps.divisor, begin, end, bounds)) return;
        }
        if (shape.size() == 4) apply<4, V>(src, dst, shape, taps, begin, end);
        else apply<3, V>(src, dst, shape, taps, begin, end);
    };
#if defined(_OPENMP) && !defined(__EMSCRIPTEN__)
    // The range scan is a streaming pass. Require a full grain per worker
    // before paying for the extra barrier; smaller scans stay serial.
    if (workers > 1 && count / size_t(workers) >= parallel_min) {
        std::atomic<std::uint32_t> low{UINT32_MAX}, high{0}, quantum{UINT32_MAX};
        const auto bounds = [&] {
            return Range{low.load(std::memory_order_relaxed), high.load(std::memory_order_relaxed),
                         quantum.load(std::memory_order_relaxed)};
        };
        partition_gradient_rows(count, shape.back(), workers, [&](size_t begin, size_t end, size_t) {
            const auto local = range<V>(src + begin, end - begin, sobel3);
            const auto lower = [](auto& key, std::uint32_t value) {
                auto old = key.load(std::memory_order_relaxed);
                while (old > value && !key.compare_exchange_weak(old, value, std::memory_order_relaxed)) {}
            };
            lower(low, local.low);
            if (sobel3) lower(quantum, local.quantum);
            auto hi = high.load(std::memory_order_relaxed);
            while (hi < local.high && !high.compare_exchange_weak(hi, local.high, std::memory_order_relaxed)) {}
            #pragma omp barrier
            const auto all = bounds();
            if (all.exact(shift)) run(begin, end, all);
        });
        return bounds().exact(shift);
    }
#endif
    const auto all = range<V>(src, count, sobel3);
    if (!all.exact(shift)) return false;
    partition_gradient_rows(count, shape.back(), workers, [&](size_t begin, size_t end, size_t) {
        run(begin, end, all);
    });
    return true;
}
} // namespace slimcv::detail::factored
