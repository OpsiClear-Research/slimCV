#pragma once

#include "execution.hpp"
#include "slimcv/pipeline_resources.hpp"
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <span>
#include <vector>

namespace slimcv::detail {

struct ButterworthAxis {
    std::ptrdiff_t length, stride, bins, bin_stride;
    bool operator==(const ButterworthAxis&) const = default;
};

struct ButterworthOptions {
    // Only the positive finite cutoff/order fast path gets here, so equality
    // is exact. The transformed axes are all axes except the normalized channel.
    double cutoff, order;
    std::ptrdiff_t padding;
    int channel, input_type;
    char byteorder;
    bool real, high, squared;
    bool operator==(const ButterworthOptions&) const = default;
};

template<class T> struct ButterworthPlan {
    ButterworthOptions options;
    std::vector<ButterworthAxis> layout;
    std::vector<double> axis_f2;
    std::vector<T> gains;

    std::size_t bytes() const {
        return sizeof(*this) + layout.capacity() * sizeof(ButterworthAxis) +
               axis_f2.capacity() * sizeof(double) + gains.capacity() * sizeof(T);
    }
};

// The FFT has already validated positive, addressable dimensions and produced
// a fresh, packed C-order spectrum. Only its input-independent gains may persist.
template<class T>
void apply_butterworth_mask(std::complex<T>* spec, std::size_t total,
                            std::span<const ButterworthAxis> layout, const ButterworthOptions& options) {
    namespace resource = slimcv::pipeline::resource;
    const int ndim = int(layout.size());
    const int channel = options.channel;
    const bool last_transformed = channel != ndim - 1;
    const std::size_t last_len = std::size_t(layout.back().bins);
    const int team = active_workers(total);

    // Concatenate the transformed axes in order, omitting the channel axis.
    auto make_terms = [&] {
        std::size_t count = 0;
        for (int ax = 0; ax < ndim; ++ax)
            if (ax != channel) count += std::size_t(layout[ax].bins);
        std::vector<double> terms;
        terms.reserve(count);
        for (int ax = 0; ax < ndim; ++ax) {
            if (ax == channel) continue;
            const auto d = layout[ax].length;
            const double denom = double(d) * options.cutoff;
            const auto pos_max = (d - 1) / 2;
            for (std::ptrdiff_t k = 0; k < layout[ax].bins; ++k) {
                const auto sk = (k <= pos_max) ? k : (k - d);
                const double f = double(sk) / denom;
                terms.push_back(f * f);
            }
        }
        return terms;
    };

    const double ord = options.order;
    const int int_ord = (ord <= 16.0 && ord == double(int(ord))) ? int(ord) : 0;
    auto gain = [&](double distance) -> T {
        const T dist = T(distance);
        T q;
        if (int_ord == 1) q = dist;
        else if (int_ord == 2) q = dist * dist;
        else if (int_ord == 3) q = dist * dist * dist;
        else if (int_ord == 4) { const T d2 = dist * dist; q = d2 * d2; }
        else if (int_ord > 0) {
            T base = dist, acc = T(1);
            int p = int_ord;
            while (p) { if (p & 1) acc *= base; base *= base; p >>= 1; }
            q = acc;
        } else {
            q = std::pow(dist, T(ord));
        }
        T m = T(1) / (T(1) + q);
        if (options.high) m *= q;
        if (!options.squared) m = std::sqrt(m);
        return m;
    };

    // Preserve the eager sum order: outer axes in reverse, then the last
    // frequency. A compact table visits each transformed bin just once.
    auto generate = [&](std::span<const double> terms, bool compact, std::size_t begin,
                        std::size_t end, auto emit) {
        const std::size_t last_offset = terms.size() - (last_transformed ? last_len : 0);
        for (std::size_t row = begin; row < end; ++row) {
            double outer_dist = 0.;
            std::size_t rem = row, offset = last_offset;
            for (int ax = ndim - 2; ax >= 0; --ax) {
                if (compact && ax == channel) continue;
                const auto width = std::size_t(layout[ax].bins);
                if (ax != channel) {
                    offset -= width;
                    outer_dist += terms[offset + rem % width];
                }
                rem /= width;
            }
            if (last_transformed) {
                for (std::size_t x = 0; x < last_len; ++x)
                    emit(row * last_len + x, 1, gain(outer_dist + terms[last_offset + x]));
            } else {
                emit(row * last_len, last_len, gain(outer_dist));
            }
        }
    };
    auto multiply = [&](std::size_t first, std::size_t width, T m) {
        for (std::size_t i = first; i < first + width; ++i)
            spec[i] = {spec[i].real() * m, spec[i].imag() * m};
    };
    auto stream = [&](std::span<const double> terms) {
        partition(total / last_len, team, [&](std::size_t begin, std::size_t end, std::size_t) {
            generate(terms, false, begin, end, multiply);
        });
    };
    if (!resource::active() || !resource::standard_fp()) return stream(make_terms());

    using Plan = ButterworthPlan<T>;
    const std::size_t channels = channel < 0 ? 1 : std::size_t(layout[channel].bins);
    const std::size_t bins = total / channels;
    // Keep one mask below a quarter of the plan budget. With multiple workers
    // only cache the serial axis terms: each worker still evaluates gains in
    // its own FP environment, just as in the eager path.
    const bool dense = team == 1 && bins <= resource::Store::max_bytes / 4 / sizeof(T);
    auto plan = resource::get_fp<Plan>(
        [&](const Plan& p) {
            return p.options == options && p.gains.size() == (dense ? bins : 0) &&
                   std::equal(layout.begin(), layout.end(), p.layout.begin(), p.layout.end());
        },
        [&] {
            Plan p{options, {layout.begin(), layout.end()}, {}, {}};
            if (dense) {
                p.gains.reserve(bins);
                generate(make_terms(), true, 0, last_transformed ? bins / last_len : bins,
                         [&](std::size_t, std::size_t, T m) { p.gains.push_back(m); });
            } else {
                p.axis_f2 = make_terms();
            }
            return p;
        },
        [](const Plan& p) { return p.bytes(); });
    if (!dense) return stream(plan->axis_f2);

    // Broadcast the compact gains across channels, including a channel axis
    // between transformed axes. With no channel there is one contiguous block.
    std::size_t block = 1;
    for (int ax = channel + 1; ax < ndim; ++ax) block *= std::size_t(layout[ax].bins);
    std::size_t pos = 0;
    for (std::size_t base = 0; base < bins; base += block) {
        if (block == 1) {
            multiply(pos, channels, plan->gains[base]);
            pos += channels;
        } else {
            for (std::size_t c = 0; c < channels; ++c)
                for (std::size_t x = 0; x < block; ++x)
                    multiply(pos++, 1, plan->gains[base + x]);
        }
    }
}

} // namespace slimcv::detail
