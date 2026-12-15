#include "slimcv/contours_snic.hpp"
#include "slimcv/regular_grid.hpp"
#include "slimcv/runtime.hpp"
#include "graph_paths_frontier.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace slimcv {
namespace {

struct BestChild {
    double value;
    std::uint32_t offset;
};

inline BestChild best_child_8_scalar(const double* v) {
    const unsigned a = v[0] <= v[1] ? 0u : 1u;
    const unsigned b = v[2] <= v[3] ? 2u : 3u;
    const unsigned c = v[4] <= v[5] ? 4u : 5u;
    const unsigned d = v[6] <= v[7] ? 6u : 7u;
    const unsigned ab = v[a] <= v[b] ? a : b;
    const unsigned cd = v[c] <= v[d] ? c : d;
    const unsigned best = v[ab] <= v[cd] ? ab : cd;
    return {v[best], best};
}

struct ScalarSelect8 {
    BestChild operator()(const double* values) const {
        return best_child_8_scalar(values);
    }
};

using SnicHeap = slimcv::detail::IndexedHeap8<ScalarSelect8>;

struct SnicGrid {
    std::size_t rank = 2;
    std::size_t depth = 1;
    std::size_t height = 1;
    std::size_t width = 1;
    std::size_t plane = 1;
    std::size_t pixels = 1;
    std::size_t channels = 1;
    std::array<double, 3> spacing{1.0, 1.0, 1.0};
};

SnicGrid build_grid(std::span<const std::size_t> spatial_shape,
                    std::size_t channels,
                    const SnicOptions& options,
                    std::size_t image_size,
                    std::size_t output_size) {
    if (spatial_shape.empty() || spatial_shape.size() > 3 || channels == 0 || channels > (1u << 20)) {
        throw std::invalid_argument("SNIC requires 1 to 3 spatial axes and positive channel count");
    }
    if (options.n_segments == 0 || options.n_segments > (1u << 26) ||
        options.start_label < 0 || options.start_label > 1) {
        throw std::invalid_argument("invalid SNIC segment count or start_label");
    }
    std::size_t count = channels;
    for (std::size_t ext : spatial_shape) {
        if (ext == 0 || ext > (1u << 20) || count > (1u << 26) / ext) {
            throw std::invalid_argument("SNIC requires bounded non-empty spatial dimensions");
        }
        count *= ext;
    }
    const std::size_t pixels = count / channels;
    if (image_size != count || output_size != pixels) {
        throw std::invalid_argument("SNIC image or output size does not match shape");
    }

    SnicGrid g;
    g.rank = spatial_shape.size();
    g.channels = channels;
    g.pixels = pixels;
    if (g.rank == 1) {
        g.width = spatial_shape[0];
        g.spacing[2] = options.spacing[0];
    } else if (g.rank == 2) {
        g.height = spatial_shape[0];
        g.width = spatial_shape[1];
        g.spacing[1] = options.spacing[0];
        g.spacing[2] = options.spacing[1];
    } else {
        g.depth = spatial_shape[0];
        g.height = spatial_shape[1];
        g.width = spatial_shape[2];
        g.spacing[0] = options.spacing[0];
        g.spacing[1] = options.spacing[1];
        g.spacing[2] = options.spacing[2];
    }
    g.plane = g.height * g.width;
    return g;
}

inline double srgb_to_linear(double c) {
    return c > 0.04045 ? std::pow((c + 0.055) / 1.055, 2.4) : (c / 12.92);
}

inline double lab_f(double t) {
    return t > 0.008856 ? std::cbrt(t) : (7.787 * t + 16.0 / 116.0);
}

void convert_rgb_to_lab_inplace(double* rgb, std::size_t pixels, const std::uint8_t* mask) {
    constexpr double kRefX = 0.95047;
    constexpr double kRefY = 1.00000;
    constexpr double kRefZ = 1.08883;
    for (std::size_t p = 0; p < pixels; ++p) {
        if (mask && mask[p] == 0) {
            continue;
        }
        double* px = rgb + p * 3;
        const double r = srgb_to_linear(px[0]);
        const double g = srgb_to_linear(px[1]);
        const double b = srgb_to_linear(px[2]);

        const double x = (0.412453 * r + 0.357580 * g + 0.180423 * b) / kRefX;
        const double y = (0.212671 * r + 0.715160 * g + 0.072169 * b) / kRefY;
        const double z = (0.019334 * r + 0.119193 * g + 0.950227 * b) / kRefZ;

        const double fx = lab_f(x);
        const double fy = lab_f(y);
        const double fz = lab_f(z);

        px[0] = 116.0 * fy - 16.0;
        px[1] = 500.0 * (fx - fy);
        px[2] = 200.0 * (fy - fz);
    }
}

std::vector<std::uint32_t> place_grid_seeds(const SnicGrid& g, std::size_t n_segments) {
    std::array<std::int64_t, 3> shape{
        static_cast<std::int64_t>(g.depth),
        static_cast<std::int64_t>(g.height),
        static_cast<std::int64_t>(g.width)};
    std::array<detail::RegularGridSlice, 3> slices{};
    const std::size_t first = (g.rank == 1) ? 2 : (g.rank == 2 ? 1 : 0);
    const std::size_t grid_rank = (g.rank == 2) ? 3 : g.rank;
    const std::size_t grid_first = 3 - grid_rank;
    if (!detail::regular_grid_slices_i64(shape.data() + grid_first, grid_rank,
                                         static_cast<std::uint64_t>(n_segments),
                                         slices.data() + grid_first)) {
        throw std::invalid_argument("invalid SNIC grid");
    }
    (void)first;
    std::vector<std::uint32_t> seeds;
    for (std::size_t z = static_cast<std::size_t>(slices[0].start); z < g.depth;
         z += static_cast<std::size_t>(slices[0].step)) {
        for (std::size_t y = static_cast<std::size_t>(slices[1].start); y < g.height;
             y += static_cast<std::size_t>(slices[1].step)) {
            for (std::size_t x = static_cast<std::size_t>(slices[2].start); x < g.width;
                 x += static_cast<std::size_t>(slices[2].step)) {
                seeds.push_back(static_cast<std::uint32_t>(z * g.plane + y * g.width + x));
            }
        }
    }
    return seeds;
}

std::vector<std::uint32_t> place_masked_seeds(
    const SnicGrid& g,
    const std::uint8_t* mask,
    std::size_t n_segments,
    std::size_t active_count) {
    std::vector<std::uint32_t> active;
    active.reserve(active_count);
    for (std::size_t p = 0; p < g.pixels; ++p) {
        if (mask[p] != 0) {
            active.push_back(static_cast<std::uint32_t>(p));
        }
    }
    const std::size_t k_count = std::min(n_segments, active_count);
    std::vector<std::uint32_t> seeds;
    seeds.reserve(k_count);

    if (k_count == active_count) {
        return active;
    }

    // Evenly spaced initial centroids from active coordinates, followed by 5 deterministic
    // spatial Lloyd k-means iterations and snapping to distinct active pixels.
    std::vector<double> cz(k_count), cy(k_count), cx(k_count);
    for (std::size_t k = 0; k < k_count; ++k) {
        const std::size_t idx = ((2 * k + 1) * active_count) / (2 * k_count);
        const std::size_t p = active[std::min(idx, active_count - 1)];
        const std::size_t pz = p / g.plane;
        const std::size_t rem = p - pz * g.plane;
        cz[k] = static_cast<double>(pz);
        cy[k] = static_cast<double>(rem / g.width);
        cx[k] = static_cast<double>(rem % g.width);
    }

    if (k_count > 1) {
        const std::size_t max_samples = std::min(active_count, std::max<std::size_t>(10000, 64 * k_count));
        const std::size_t step = std::max<std::size_t>(1, active_count / max_samples);
        std::vector<double> sz(k_count), sy(k_count), sx(k_count);
        std::vector<std::size_t> sc(k_count);

        for (int iter = 0; iter < 5; ++iter) {
            std::fill(sz.begin(), sz.end(), 0.0);
            std::fill(sy.begin(), sy.end(), 0.0);
            std::fill(sx.begin(), sx.end(), 0.0);
            std::fill(sc.begin(), sc.end(), 0);

            for (std::size_t i = 0; i < active_count; i += step) {
                const std::size_t p = active[i];
                const std::size_t pz = p / g.plane;
                const std::size_t rem = p - pz * g.plane;
                const double fz = static_cast<double>(pz);
                const double fy = static_cast<double>(rem / g.width);
                const double fx = static_cast<double>(rem % g.width);

                std::size_t best_k = 0;
                double best_d = std::numeric_limits<double>::infinity();
                for (std::size_t k = 0; k < k_count; ++k) {
                    const double dz = fz - cz[k];
                    const double dy = fy - cy[k];
                    const double dx = fx - cx[k];
                    const double d = dz * dz + dy * dy + dx * dx;
                    if (d < best_d) {
                        best_d = d;
                        best_k = k;
                    }
                }
                sz[best_k] += fz;
                sy[best_k] += fy;
                sx[best_k] += fx;
                ++sc[best_k];
            }
            for (std::size_t k = 0; k < k_count; ++k) {
                if (sc[k] > 0) {
                    const double inv = 1.0 / static_cast<double>(sc[k]);
                    cz[k] = sz[k] * inv;
                    cy[k] = sy[k] * inv;
                    cx[k] = sx[k] * inv;
                }
            }
        }
    }

    std::vector<std::uint8_t> taken(g.pixels, 0);
    for (std::size_t k = 0; k < k_count; ++k) {
        const std::size_t gz = std::min(g.depth - 1, static_cast<std::size_t>(std::max<long long>(0LL, std::llround(cz[k]))));
        const std::size_t gy = std::min(g.height - 1, static_cast<std::size_t>(std::max<long long>(0LL, std::llround(cy[k]))));
        const std::size_t gx = std::min(g.width - 1, static_cast<std::size_t>(std::max<long long>(0LL, std::llround(cx[k]))));
        const std::uint32_t rounded = static_cast<std::uint32_t>(gz * g.plane + gy * g.width + gx);
        if (mask[rounded] != 0 && !taken[rounded]) {
            taken[rounded] = 1;
            seeds.push_back(rounded);
            continue;
        }
        std::uint32_t best_p = active[0];
        double best_d = std::numeric_limits<double>::infinity();
        for (std::uint32_t p : active) {
            if (taken[p]) {
                continue;
            }
            const std::size_t pz = p / g.plane;
            const std::size_t rem = p - pz * g.plane;
            const double dz = static_cast<double>(pz) - cz[k];
            const double dy = static_cast<double>(rem / g.width) - cy[k];
            const double dx = static_cast<double>(rem % g.width) - cx[k];
            const double d = dz * dz + dy * dy + dx * dx;
            if (d < best_d) {
                best_d = d;
                best_p = p;
            }
        }
        taken[best_p] = 1;
        seeds.push_back(best_p);
    }
    return seeds;
}

bool run_snic(const double* features, const SnicGrid& g, const SnicOptions& options,
              const std::uint8_t* mask, std::ptrdiff_t* output) {
    if (!std::isfinite(options.compactness) || options.compactness <= 0.0) {
        return false;
    }
    for (std::size_t a = 0; a < 3; ++a) {
        if (!std::isfinite(g.spacing[a]) || g.spacing[a] <= 0.0) {
            return false;
        }
    }

    const std::ptrdiff_t missing = options.start_label - 1;
    std::fill_n(output, g.pixels, missing);

    std::size_t active_count = g.pixels;
    if (mask) {
        active_count = 0;
        for (std::size_t p = 0; p < g.pixels; ++p) {
            if (mask[p] != 0) {
                ++active_count;
            }
        }
        if (active_count == 0) {
            return false;
        }
    }

    const std::vector<std::uint32_t> seeds = mask
        ? place_masked_seeds(g, mask, options.n_segments, active_count)
        : place_grid_seeds(g, options.n_segments);
    const std::size_t k_init = seeds.size();
    if (k_init == 0) {
        return false;
    }

    const double side = std::max(
        1.0,
        std::pow(static_cast<double>(active_count) / static_cast<double>(k_init),
                 1.0 / static_cast<double>(g.rank)));
    const double spatial_norm = 1.0 / (side * side);
    const double color_norm = 1.0 / (options.compactness * options.compactness);

    std::vector<double> sum_z(k_init, 0.0);
    std::vector<double> sum_y(k_init, 0.0);
    std::vector<double> sum_x(k_init, 0.0);
    std::vector<double> sum_col(k_init * g.channels, 0.0);
    std::vector<std::size_t> counts(k_init, 0);
    std::vector<double> mean_col(g.channels, 0.0);

    std::vector<double> best_dist(g.pixels, detail::kFrontierInfinity);
    std::vector<std::uint32_t> best_k(g.pixels, 0);
    std::vector<std::uint32_t> slots(g.pixels, 0);
    std::vector<double> keys_buf;
    std::vector<std::uint32_t> nodes_buf;

    const std::size_t init_cap = std::max<std::size_t>(256, std::min<std::size_t>(g.pixels / 8, 8192));
    SnicHeap heap;
    heap.init(init_cap, keys_buf, nodes_buf, slots.data(), ScalarSelect8{});

    for (std::size_t k = 0; k < k_init; ++k) {
        const std::uint32_t p = seeds[k];
        best_dist[p] = 0.0;
        best_k[p] = static_cast<std::uint32_t>(k);
        heap.push_or_decrease(0.0, p);
    }

    const double sz_w = g.spacing[0];
    const double sy_w = g.spacing[1];
    const double sx_w = g.spacing[2];
    const std::size_t C = g.channels;

    const auto relax_neighbor = [&](std::size_t q_sz, std::size_t qz, std::size_t qy, std::size_t qx,
                                    double cz, double cy, double cx, std::uint32_t k) {
        if (output[q_sz] != missing) {
            return;
        }
        if (mask && mask[q_sz] == 0) {
            return;
        }
        const double dz = sz_w * (static_cast<double>(qz) - cz);
        const double dy = sy_w * (static_cast<double>(qy) - cy);
        const double dx = sx_w * (static_cast<double>(qx) - cx);
        const double ds2 = dz * dz + dy * dy + dx * dx;

        const double* qcol = features + q_sz * C;
        double dc2 = 0.0;
        for (std::size_t c = 0; c < C; ++c) {
            const double diff = qcol[c] - mean_col[c];
            dc2 += diff * diff;
        }
        const double dist = ds2 * spatial_norm + dc2 * color_norm;
        if (dist < best_dist[q_sz]) {
            best_dist[q_sz] = dist;
            best_k[q_sz] = k;
            heap.push_or_decrease(dist, static_cast<std::uint32_t>(q_sz));
        }
    };

    std::size_t scan_cursor = 0;
    for (;;) {
        while (!heap.empty()) {
            const std::uint32_t p = heap.top_node();
            heap.pop_settle();

            const std::uint32_t k = best_k[p];
            output[p] = static_cast<std::ptrdiff_t>(k) + options.start_label;

            const std::size_t pz = static_cast<std::size_t>(p) / g.plane;
            const std::size_t rem = static_cast<std::size_t>(p) - pz * g.plane;
            const std::size_t py = rem / g.width;
            const std::size_t px = rem - py * g.width;

            const std::size_t cnt = ++counts[k];
            const double inv_cnt = 1.0 / static_cast<double>(cnt);
            const double cz = (sum_z[k] += static_cast<double>(pz)) * inv_cnt;
            const double cy = (sum_y[k] += static_cast<double>(py)) * inv_cnt;
            const double cx = (sum_x[k] += static_cast<double>(px)) * inv_cnt;

            const double* pcol = features + static_cast<std::size_t>(p) * C;
            double* kcol = sum_col.data() + static_cast<std::size_t>(k) * C;
            for (std::size_t c = 0; c < C; ++c) {
                kcol[c] += pcol[c];
                mean_col[c] = kcol[c] * inv_cnt;
            }

            if (px > 0) {
                relax_neighbor(static_cast<std::size_t>(p) - 1, pz, py, px - 1, cz, cy, cx, k);
            }
            if (px + 1 < g.width) {
                relax_neighbor(static_cast<std::size_t>(p) + 1, pz, py, px + 1, cz, cy, cx, k);
            }
            if (py > 0) {
                relax_neighbor(static_cast<std::size_t>(p) - g.width, pz, py - 1, px, cz, cy, cx, k);
            }
            if (py + 1 < g.height) {
                relax_neighbor(static_cast<std::size_t>(p) + g.width, pz, py + 1, px, cz, cy, cx, k);
            }
            if (pz > 0) {
                relax_neighbor(static_cast<std::size_t>(p) - g.plane, pz - 1, py, px, cz, cy, cx, k);
            }
            if (pz + 1 < g.depth) {
                relax_neighbor(static_cast<std::size_t>(p) + g.plane, pz + 1, py, px, cz, cy, cx, k);
            }
        }

        if (!mask) {
            break;
        }
        // Guarantee disconnected mask components also receive connected superpixels.
        while (scan_cursor < g.pixels && (mask[scan_cursor] == 0 || output[scan_cursor] != missing)) {
            ++scan_cursor;
        }
        if (scan_cursor == g.pixels) {
            break;
        }
        const std::uint32_t new_k = static_cast<std::uint32_t>(counts.size());
        sum_z.push_back(0.0);
        sum_y.push_back(0.0);
        sum_x.push_back(0.0);
        counts.push_back(0);
        sum_col.insert(sum_col.end(), C, 0.0);
        best_dist[scan_cursor] = 0.0;
        best_k[scan_cursor] = new_k;
        heap.push_or_decrease(0.0, static_cast<std::uint32_t>(scan_cursor));
    }

    return true;
}

template<class T>
double to_unit_double(T v) {
    if constexpr (std::is_same_v<T, std::uint8_t>) {
        return static_cast<double>(v) * (1.0 / 255.0);
    } else {
        return static_cast<double>(v);
    }
}

}  // namespace

template<class T>
bool snic_into(const T* image, std::size_t image_size,
               std::span<const std::size_t> spatial_shape, std::size_t channels,
               const SnicOptions& options, const std::uint8_t* mask,
               std::ptrdiff_t* output, std::size_t output_size) {
    if (!image || !output) {
        throw std::invalid_argument("SNIC requires non-null image and output pointers");
    }
    const SnicGrid g = build_grid(spatial_shape, channels, options, image_size, output_size);
    if (options.convert2lab && channels != 3) {
        throw std::invalid_argument("Lab conversion requires 3 channels");
    }

    double low = std::numeric_limits<double>::infinity();
    double high = -std::numeric_limits<double>::infinity();
    bool any_active = false;
    for (std::size_t p = 0; p < g.pixels; ++p) {
        if (mask && mask[p] == 0) {
            continue;
        }
        any_active = true;
        const T* px = image + p * channels;
        for (std::size_t c = 0; c < channels; ++c) {
            const double val = to_unit_double(px[c]);
            if (!std::isfinite(val)) {
                return false;
            }
            low = std::min(low, val);
            high = std::max(high, val);
        }
    }
    if (!any_active) {
        std::fill_n(output, g.pixels, options.start_label - 1);
        return false;
    }

    const double span = high - low;
    if (!std::isfinite(span)) {
        return false;
    }

    std::vector<double> features(image_size, 0.0);
    if (span != 0.0) {
        const double inv_span = 1.0 / span;
        for (std::size_t p = 0; p < g.pixels; ++p) {
            if (mask && mask[p] == 0) {
                continue;
            }
            const T* src = image + p * channels;
            double* dst = features.data() + p * channels;
            for (std::size_t c = 0; c < channels; ++c) {
                dst[c] = (to_unit_double(src[c]) - low) * inv_span;
            }
        }
    }
    if (options.convert2lab) {
        convert_rgb_to_lab_inplace(features.data(), g.pixels, mask);
    }
    return run_snic(features.data(), g, options, mask, output);
}

template<class T>
bool snic_prepared_into(const T* features, std::size_t image_size,
                        std::span<const std::size_t> spatial_shape, std::size_t channels,
                        const SnicOptions& options, const std::uint8_t* mask,
                        std::ptrdiff_t* output, std::size_t output_size,
                        bool planar) {
    if (!features || !output) {
        throw std::invalid_argument("SNIC requires non-null feature and output pointers");
    }
    const SnicGrid g = build_grid(spatial_shape, channels, options, image_size, output_size);

    std::vector<double> buf(image_size, 0.0);
    for (std::size_t p = 0; p < g.pixels; ++p) {
        if (mask && mask[p] == 0) {
            continue;
        }
        double* dst = buf.data() + p * channels;
        for (std::size_t c = 0; c < channels; ++c) {
            const std::size_t src_idx = planar ? (c * g.pixels + p) : (p * channels + c);
            const double val = static_cast<double>(features[src_idx]);
            if (!std::isfinite(val)) {
                return false;
            }
            dst[c] = val;
        }
    }
    return run_snic(buf.data(), g, options, mask, output);
}

template bool snic_into(const std::uint8_t*, std::size_t,
    std::span<const std::size_t>, std::size_t, const SnicOptions&,
    const std::uint8_t*, std::ptrdiff_t*, std::size_t);
template bool snic_into(const float*, std::size_t,
    std::span<const std::size_t>, std::size_t, const SnicOptions&,
    const std::uint8_t*, std::ptrdiff_t*, std::size_t);
template bool snic_into(const double*, std::size_t,
    std::span<const std::size_t>, std::size_t, const SnicOptions&,
    const std::uint8_t*, std::ptrdiff_t*, std::size_t);
template bool snic_prepared_into(const float*, std::size_t,
    std::span<const std::size_t>, std::size_t, const SnicOptions&,
    const std::uint8_t*, std::ptrdiff_t*, std::size_t, bool);
template bool snic_prepared_into(const double*, std::size_t,
    std::span<const std::size_t>, std::size_t, const SnicOptions&,
    const std::uint8_t*, std::ptrdiff_t*, std::size_t, bool);

}  // namespace slimcv
