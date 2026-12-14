// SLIC iteration and connectivity adapted from scikit-image 0.26.0
// src/skimage/segmentation/_slic.pyx (BSD-3-Clause).
// Copyright 2009-2022 the scikit-image team.
// See https://github.com/scikit-image/scikit-image/blob/v0.26.0/LICENSE.txt
#include "slimcv/slic.hpp"
#include "slimcv/runtime.hpp"
#include "slimcv/regular_grid.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace slimcv {
#ifdef SLIMCV_AVX2
namespace simd {
#define SLIC_SIMD_DECL(T) \
    std::ptrdiff_t slic_assign_row(const T* image, const T* center, const T* x_distances, \
                                  T* distances, std::int32_t* nearest, std::ptrdiff_t length, \
                                  std::ptrdiff_t channels, std::ptrdiff_t pixels, std::int32_t label, \
                                  T color_scale, T spatial_yz, T spatial_weight, bool& change); \
    bool slic_accumulate_rgb(const T* image, const std::int32_t* nearest, T* centers, \
                             std::ptrdiff_t* members, std::ptrdiff_t depth, std::ptrdiff_t height, \
                             std::ptrdiff_t width, std::int32_t start);
SLIC_SIMD_DECL(float)
SLIC_SIMD_DECL(double)
#undef SLIC_SIMD_DECL
void slic_assign_four_rgb(const double* image, const double* centers, double* x_distances,
                          std::int32_t* nearest, std::ptrdiff_t height, std::ptrdiff_t width,
                          double sx, double sy, double spatial_weight, std::int32_t start);
}
#endif
namespace {

using Index = std::ptrdiff_t;
using Label = std::int32_t;
using Point = std::array<std::int32_t, 4>;

struct Volume {
    Point shape{1, 1, 1, 1};
    std::array<double, 4> spacing{1., 1., 1., 1.};
    std::size_t grid_rank;
    Index plane;
    Index pixels;
    Index channels;
};

template<class T>
Volume image_layout(const T* image, std::size_t image_size,
                    std::span<const std::size_t> shape, std::size_t channels,
                    const SlicOptions& options, const Index* output, std::size_t output_size) {
    if (shape.empty() || shape.size() > 4 || !channels || channels > (1u << 20))
        throw std::invalid_argument("SLIC requires 1 to 4 spatial axes and a positive channel count");
    Volume volume{};
    // Keep the original singleton-depth grid for 2D, including its rounding.
    volume.grid_rank = shape.size() == 2 ? 3 : shape.size();
    std::size_t count = channels;
    for (std::size_t i = 0; i < shape.size(); ++i) {
        const auto extent = shape[i];
        if (!extent || extent > (1u << 20) || count > (1u << 26) / extent)
            throw std::invalid_argument("SLIC requires a bounded nonempty image");
        count *= extent;
        const auto axis = 4 - shape.size() + i;
        volume.shape[axis] = static_cast<std::int32_t>(extent);
        volume.spacing[axis] = options.spacing[i];
    }
    if (!image || !output || image_size != count || output_size != count / channels)
        throw std::invalid_argument("SLIC image or label storage does not match the shape");
    const auto src = reinterpret_cast<std::uintptr_t>(image);
    const auto dst = reinterpret_cast<std::uintptr_t>(output);
    if (src % alignof(T) || dst % alignof(Index) ||
        (src <= dst ? dst - src < count * sizeof(T) : src - dst < output_size * sizeof(Index)))
        throw std::invalid_argument("SLIC requires aligned and disjoint buffers");
    volume.plane = volume.shape[2] * volume.shape[3];
    volume.pixels = static_cast<Index>(output_size);
    volume.channels = static_cast<Index>(channels);
    return volume;
}

std::array<RegularGridSlice, 4> grid(const Volume& volume, std::size_t points) {
    std::array<std::int64_t, 4> shape;
    std::copy(volume.shape.begin(), volume.shape.end(), shape.begin());
    std::array<RegularGridSlice, 4> result{};
    const auto first = shape.size() - volume.grid_rank;
    if (!detail::regular_grid_slices_i64(shape.data() + first, volume.grid_rank,
                                         points, result.data() + first))
        throw std::invalid_argument("invalid SLIC grid");
    return result;
}

struct Grid {
    Point start;
    Point step;
    Index count;
};

Grid initial_grid(const Volume& volume, std::size_t points) {
    const auto slices = grid(volume, points);
    Grid result{{}, {}, 1};
    for (std::size_t axis = 0; axis < slices.size(); ++axis) {
        const auto start = static_cast<std::int32_t>(slices[axis].start);
        const auto step = static_cast<std::int32_t>(slices[axis].step);
        result.start[axis] = start;
        result.step[axis] = step;
        result.count *= (volume.shape[axis] - start + step - 1) / step;
    }
    return result;
}

// The trailing three coordinates share the established row/SIMD kernels.
// Rank 4 adds an outer loop to the same grid, never a separate segmentation.
template<Index Rank, class Visit>
bool visit_grid(const Point& shape, const Point& start, const Point& step, Visit visit) {
    Index offset = 0;
    for (auto a = start[0]; a < (Rank == 4 ? shape[0] : 1); a += step[0])
        for (auto z = start[1]; z < shape[1]; z += step[1])
            for (auto y = start[2]; y < shape[2]; y += step[2])
                for (auto x = start[3]; x < shape[3]; x += step[3], ++offset)
                    if (!visit(offset, Point{a, z, y, x}))
                        return false;
    return true;
}

constexpr Point unit_step{1, 1, 1, 1};

void connect_2d(const Volume& volume, const Label* labels, Index* output,
                Index min_size, Index max_size, Index start) {
    using Offset = std::int32_t;
    struct Pixel {
        Offset offset;
        Offset column;
    };
    const auto width = static_cast<Offset>(volume.shape[3]);
    const auto pixels = static_cast<Offset>(volume.pixels);
    const Index missing = start - 1;
    std::fill_n(output, pixels, missing);
    const auto limit = static_cast<std::size_t>(max_size);
    std::vector<Pixel> queue;
    queue.reserve(limit);
    Index next_label = start;
    Offset origin = 0;
    while (origin < pixels) {
        for (Offset x = 0; x < width; ++x, ++origin) {
            const Label label = labels[origin];
            if (label == missing || output[origin] != missing)
                continue;
            Index adjacent = next_label;
            output[origin] = next_label;
            queue.clear();
            queue.push_back({origin, x});
            const auto visit = [&](Offset offset, Offset column) {
                const Index previous = output[offset];
                if (labels[offset] == label && previous == missing) {
                    output[offset] = next_label;
                    queue.push_back({offset, column});
                    return queue.size() == limit;
                }
                if (previous != missing && previous != next_label)
                    adjacent = previous;
                return false;
            };
            for (std::size_t visited = 0; visited < queue.size() && queue.size() < limit; ++visited) {
                const auto [offset, column] = queue[visited];
                if ((column + 1 < width && visit(offset + 1, column + 1)) ||
                    (column > 0 && visit(offset - 1, column - 1)) ||
                    (offset + width < pixels && visit(offset + width, column)))
                    break;
                if (offset >= width)
                    visit(offset - width, column);
            }
            if (queue.size() < static_cast<std::size_t>(min_size)) {
                for (const auto& point : queue)
                    output[point.offset] = adjacent;
            } else {
                ++next_label;
            }
        }
    }
}

template<Index Rank>
void connect(const Volume& volume, const Label* labels, Index* output,
             Index min_size, Index max_size, Index start) {
    struct QueuePoint {
        Point coordinate;
        Index offset;
    };
    const Index missing = start - 1;
    std::fill_n(output, volume.pixels, missing);
    const std::array<Index, 4> strides{
        volume.plane * volume.shape[1], volume.plane, volume.shape[3], 1};
    const auto limit = static_cast<std::size_t>(max_size);
    std::vector<QueuePoint> queue;
    queue.reserve(limit);
    Index next_label = start;
    visit_grid<Rank>(volume.shape, {}, unit_step, [&](Index origin, Point coordinate) {
        const Index label = labels[origin];
        if (label == missing || output[origin] != missing)
            return true;
        output[origin] = next_label;
        Index adjacent = next_label;
        queue.clear();
        queue.push_back({coordinate, origin});
        for (std::size_t visited = 0; visited < queue.size() && queue.size() < limit; ++visited) {
            const auto point = queue[visited];
            // Search +X, -X, +Y, -Y, ... in order, including across the outer axis.
            for (Index axis = 3; axis >= 4 - Rank && queue.size() < limit; --axis) {
                for (int delta : {1, -1}) {
                    const auto position = point.coordinate[axis] + delta;
                    if (position < 0 || position >= volume.shape[axis])
                        continue;
                    const Index offset = point.offset + delta * strides[axis];
                    const Index previous = output[offset];
                    if (labels[offset] == label && previous == missing) {
                        output[offset] = next_label;
                        queue.push_back({point.coordinate, offset});
                        queue.back().coordinate[axis] = position;
                        if (queue.size() == limit)
                            break;
                    } else if (previous != missing && previous != next_label) {
                        adjacent = previous;
                    }
                }
            }
        }
        if (queue.size() < std::size_t(min_size)) {
            for (const auto& point : queue)
                output[point.offset] = adjacent;
        } else {
            ++next_label;
        }
        return true;
    });
}

template<class T>
T square(T value) {
    return value * value;
}

template<class T>
T color_distance(const T* values, const T* center, Index channels, Index plane_size) {
    T result = 0;
    for (Index c = 0; c < channels; ++c)
        result += square(values[c * plane_size] - center[c]);
    return result;
}

template<class T, Index FixedChannels, Index Rank = 3>
bool cluster(const T* image, const Volume& volume, const Grid& seeds,
             const SlicOptions& options, Label* nearest) {
    const auto [outer, depth, height, width] = volume.shape;
    const Index channels = FixedChannels ? FixedChannels : volume.channels;
    const Index features = Rank + channels;
    const Index center_stride = FixedChannels == 3 ? 8 : features;  // SIMD centroid layout.
    const auto windows = grid(volume, seeds.count);
    const Index window_z = 2 * windows[1].step;
    const Index window_y = 2 * windows[2].step;
    const Index window_x = 2 * windows[3].step;
    const T sz = static_cast<T>(volume.spacing[1]);
    const T sy = static_cast<T>(volume.spacing[2]);
    const T sx = static_cast<T>(volume.spacing[3]);
    const float step = static_cast<float>(*std::max_element(seeds.step.begin(), seeds.step.end()));
    const T spatial_weight = static_cast<T>(1.0 / (step * step));
    const T initial_distance = std::is_same_v<T, float>
        ? std::numeric_limits<T>::infinity() : std::numeric_limits<T>::max();
    const auto start = static_cast<Label>(options.start_label);
    const Label missing = start - 1;
#ifdef SLIMCV_AVX2
    const bool vectorized = has_avx2();
    const bool try_full_window = Rank == 3 && std::is_same_v<T, double> && FixedChannels == 3 &&
        vectorized && !options.slic_zero && depth == 1 && seeds.count == 4 && width % 4 == 0;
#else
    constexpr bool try_full_window = false;
#endif

    std::vector<T> centers(seeds.count * center_stride);
    std::vector<Index> members(seeds.count);
    std::vector<T> previous_centers;
    std::vector<Index> previous_members;
    std::vector<T> maximum_color(options.slic_zero ? seeds.count : 0, T(1));
    std::unique_ptr<T[]> distances(new T[volume.pixels]);
    std::vector<T> x_distances(try_full_window ? 4 * width : width);
    std::vector<T> y_distances(height);
    visit_grid<Rank>(volume.shape, seeds.start, seeds.step, [&](Index seed, Point position) {
        for (Index d = 0; d < Rank; ++d)
            centers[seed * center_stride + d] = static_cast<T>(position[4 - Rank + d]);
        return true;
    });
    std::fill_n(nearest, volume.pixels, missing);
    for (std::size_t iteration = 0; iteration < options.max_num_iter; ++iteration) {
        bool change = false;
#ifdef SLIMCV_AVX2
        if constexpr (Rank == 3 && std::is_same_v<T, double> && FixedChannels == 3) {
            if (try_full_window) {
                // Reuse each pixel vector across seeds when all four search
                // windows cover the plane and every seed is active.
                bool full_window = true;
                for (Index k = 0; k < seeds.count; ++k) {
                    const T* center = centers.data() + k * center_stride;
                    const T cy = center[1], cx = center[2];
                    full_window &= (!iteration || members[k] != 0) &&
                        cy <= T(window_y) && cy + T(window_y) + T(1) >= T(height) &&
                        cx <= T(window_x) && cx + T(window_x) + T(1) >= T(width);
                }
                if (full_window) {
                    simd::slic_assign_four_rgb(image, centers.data(), x_distances.data(), nearest,
                                              height, width, sx, sy, spatial_weight, start);
                    change = true;
                }
            }
        }
#endif
        if (!change) {
            std::fill_n(distances.get(), volume.pixels, initial_distance);
            for (Index k = 0; k < seeds.count; ++k) {
                if (iteration && !members[k])
                    continue;
                const T* centroid = centers.data() + k * center_stride;
                const T* center = centroid + (Rank - 3);
                const T cz = center[0];
                const T cy = center[1];
                const T cx = center[2];
                const Index z_min = static_cast<Index>(std::max(cz - T(window_z), T(0)));
                const Index y_min = static_cast<Index>(std::max(cy - T(window_y), T(0)));
                const Index x_min = static_cast<Index>(std::max(cx - T(window_x), T(0)));
                const Index z_max = static_cast<Index>(std::min(cz + T(window_z) + T(1), T(depth)));
                const Index y_max = static_cast<Index>(std::min(cy + T(window_y) + T(1), T(height)));
                const Index x_max = static_cast<Index>(std::min(cx + T(window_x) + T(1), T(width)));
                const T color_scale = options.slic_zero ? maximum_color[k] : T(1);
                for (Index x = x_min; x < x_max; ++x)
                    x_distances[x] = square(sx * (cx - T(x)));
                for (Index y = y_min; y < y_max; ++y)
                    y_distances[y] = square(sy * (cy - T(y)));
                const Label label = static_cast<Label>(k) + start;
                const auto assign_rows = [&](auto scaled, Index base, T outer_distance) {
                    constexpr bool Scale = decltype(scaled)::value;
                    for (Index z = z_min; z < z_max; ++z) {
                        T dz = square(sz * (cz - T(z)));
                        if constexpr (Rank == 4)
                            dz += outer_distance;
                        for (Index y = y_min; y < y_max; ++y) {
                            const T spatial_yz = dz + y_distances[y];
                            Index offset = base + z * volume.plane + y * width + x_min;
                            Index x = x_min;
#ifdef SLIMCV_AVX2
                            if (vectorized && x_max - x_min >= Index(32 / sizeof(T))) {
                                const Index consumed = simd::slic_assign_row(
                                    image + offset, center + 3, x_distances.data() + x_min,
                                    distances.get() + offset, nearest + offset, x_max - x_min,
                                    channels, volume.pixels, label, color_scale, spatial_yz,
                                    spatial_weight, change);
                                offset += consumed;
                                x += consumed;
                            }
#endif
                            for (; x < x_max; ++x, ++offset) {
                                T color = color_distance(image + offset, center + 3, channels, volume.pixels);
                                if constexpr (Scale)
                                    color /= color_scale;
                                const T distance = (spatial_yz + x_distances[x]) * spatial_weight + color;
                                if (distances[offset] > distance) {
                                    nearest[offset] = label;
                                    distances[offset] = distance;
                                    change = true;
                                }
                            }
                        }
                    }
                };
                const auto assign = [&](auto scaled) {
                    if constexpr (Rank == 4) {
                        const T window = T(2 * windows[0].step);
                        const T ca = centroid[0];
                        const T spacing = T(volume.spacing[0]);
                        const Index begin = static_cast<Index>(std::max(ca - window, T(0)));
                        const Index end = static_cast<Index>(std::min(ca + window + T(1), T(outer)));
                        for (Index a = begin; a < end; ++a)
                            assign_rows(scaled, a * depth * volume.plane, square(spacing * (ca - T(a))));
                    } else {
                        assign_rows(scaled, 0, T(0));
                    }
                };
                if (color_scale == T(1))
                    assign(std::false_type{});
                else
                    assign(std::true_type{});
            }
        }
        if (!change)
            break;

        if (iteration + 1 == options.max_num_iter)
            return std::find(nearest, nearest + volume.pixels, missing) == nearest + volume.pixels;

        if (iteration) {
            if (previous_centers.empty()) {
                previous_centers.resize(centers.size());
                previous_members.resize(members.size());
            }
            centers.swap(previous_centers);
            members.swap(previous_members);
        }
        std::fill(members.begin(), members.end(), 0);
        std::fill(centers.begin(), centers.end(), T(0));
        bool accumulated = false;
#ifdef SLIMCV_AVX2
        if constexpr (Rank == 3 && FixedChannels == 3) {
            if (vectorized) {
                if (!simd::slic_accumulate_rgb(image, nearest, centers.data(), members.data(),
                                              depth, height, width, start))
                    return false;
                accumulated = true;
            }
        }
#endif
        if (!accumulated) {
            const auto accumulate = [&](Index offset, Point position) {
                if (nearest[offset] == missing)
                    return false;
                const Index k = nearest[offset] - start;
                ++members[k];
                T* center = centers.data() + k * center_stride;
                for (Index d = 0; d < Rank; ++d)
                    center[d] += static_cast<T>(position[4 - Rank + d]);
                for (Index c = 0; c < channels; ++c)
                    center[c + Rank] += image[c * volume.pixels + offset];
                return true;
            };
            if (!visit_grid<Rank>(volume.shape, {}, unit_step, accumulate))
                return false;
        }
        bool fixed = iteration != 0;
        for (Index k = 0; k < seeds.count; ++k) {
            if (fixed && (members[k] != 0) != (previous_members[k] != 0))
                fixed = false;
            if (!members[k])
                continue;
            T* center = centers.data() + k * center_stride;
            for (Index c = 0; c < features; ++c)
                center[c] /= static_cast<T>(members[k]);
            if (fixed && !std::equal(center, center + features,
                                    previous_centers.data() + k * center_stride))
                fixed = false;
        }
        if (options.slic_zero)
            for (Index p = 0; p < volume.pixels; ++p) {
                const Index k = nearest[p] - start;
                const T color = color_distance(image + p, centers.data() + k * center_stride + Rank,
                                               channels, volume.pixels);
                if (maximum_color[k] < color) {
                    maximum_color[k] = color;
                    fixed = false;
                }
            }
        // With identical active centers and color scales, assignment takes
        // the same path, distances and tie order. Every winning label is
        // written identically and pixels with no winner retain their label.
        // Thus the current labels are already fixed without a second image.
        if (fixed)
            break;
    }
    return true;
}

template<class T>
bool run_slic(const T* image, const Volume& volume, const SlicOptions& options, Index* output) {
    if (!options.n_segments || options.n_segments > (1u << 26) ||
        options.start_label < 0 || options.start_label > 1)
        throw std::invalid_argument("invalid SLIC segment count or start label");
    for (double spacing : volume.spacing)
        if (spacing < 1. / 1024 || spacing > 1024. || !std::isfinite(spacing))
            return false;
    const auto seeds = initial_grid(volume, options.n_segments);
    if (!seeds.count)
        return false;

    Index min_size = 0;
    Index max_size = 0;
    if (options.enforce_connectivity) {
        const double nominal = double(volume.pixels) / double(seeds.count);
        const double min = options.min_size_factor * nominal;
        const double max = options.max_size_factor * nominal;
        if (!std::isfinite(min) || !std::isfinite(max) || min < 0 || max < 1)
            return false;
        min_size = static_cast<Index>(std::min(min, double(volume.pixels) + 1));
        max_size = static_cast<Index>(std::min(max, double(volume.pixels)));
    }
    std::unique_ptr<Label[]> nearest(new Label[volume.pixels]);
    const bool ok = volume.shape[0] > 1 ? cluster<T, 0, 4>(image, volume, seeds, options, nearest.get()) :
                    volume.channels == 1 ? cluster<T, 1>(image, volume, seeds, options, nearest.get()) :
                    volume.channels == 3 ? cluster<T, 3>(image, volume, seeds, options, nearest.get()) :
                                           cluster<T, 0>(image, volume, seeds, options, nearest.get());
    if (!ok)
        return false;
    if (!options.enforce_connectivity)
        std::copy_n(nearest.get(), volume.pixels, output);
    else if (volume.shape[0] > 1)
        connect<4>(volume, nearest.get(), output, min_size, max_size, options.start_label);
    else if (volume.shape[1] > 1)
        connect<3>(volume, nearest.get(), output, min_size, max_size, options.start_label);
    else
        connect_2d(volume, nearest.get(), output, min_size, max_size, options.start_label);
    return true;
}

template<class T>
using Working = std::conditional_t<std::is_same_v<T, float>, float, double>;

template<class T>
Working<T> pixel(T value) {
    if constexpr (std::is_same_v<T, std::uint8_t>)
        return double(value) * (1. / 255.);
    else
        return value;
}

}

template<class T>
bool slic_into(const T* image, std::size_t image_size,
               std::span<const std::size_t> shape, std::size_t channels,
               const SlicOptions& options, std::ptrdiff_t* output, std::size_t output_size) {
    const Volume volume = image_layout(image, image_size, shape, channels, options, output, output_size);
    using F = Working<T>;
    if (!(options.compactness >= 1. / 1024 && options.compactness <= 1024.))
        return false;
    T minimum = image[0], maximum = image[0];
    for (std::size_t i = 0; i < image_size; ++i) {
        const T value = image[i];
        if constexpr (std::is_floating_point_v<T>)
            if (!std::isfinite(value))
                return false;
        minimum = std::min(minimum, value);
        maximum = std::max(maximum, value);
    }
    const F low = pixel(minimum);
    const F span = pixel(maximum) - low;
    if (!std::isfinite(span))
        return false;
    const F inverse_compactness = static_cast<F>(1. / options.compactness);
    std::vector<F> features(image_size);
    if (span != F(0)) {
        if constexpr (std::is_same_v<T, std::uint8_t>) {
            std::array<double, 256> lut;
            for (int v = 0; v < 256; ++v)
                lut[static_cast<std::size_t>(v)] =
                    ((pixel(static_cast<std::uint8_t>(v)) - low) / span) * inverse_compactness;
            for (Index c = 0; c < volume.channels; ++c)
                for (Index p = 0; p < volume.pixels; ++p)
                    features[c * volume.pixels + p] = lut[image[p * volume.channels + c]];
        } else {
            for (Index c = 0; c < volume.channels; ++c)
                for (Index p = 0; p < volume.pixels; ++p)
                    features[c * volume.pixels + p] =
                        ((pixel(image[p * volume.channels + c]) - low) / span) * inverse_compactness;
        }
    }
    return run_slic(features.data(), volume, options, output);
}

template<class T>
bool slic_prepared_into(const T* features, std::size_t image_size,
                        std::span<const std::size_t> shape, std::size_t channels,
                        const SlicOptions& options, std::ptrdiff_t* output,
                        std::size_t output_size, bool planar) {
    const Volume volume = image_layout(features, image_size, shape, channels, options, output, output_size);
    if (planar || channels == 1) {
        // This bound also keeps large float32 centroid sums finite.
        for (std::size_t i = 0; i < image_size; ++i)
            if (!(std::abs(features[i]) <= T(1 << 20)))
                return false;
        return run_slic(features, volume, options, output);
    }
    std::unique_ptr<T[]> planes(new T[image_size]);
    for (Index c = 0; c < volume.channels; ++c)
        for (Index p = 0; p < volume.pixels; ++p) {
            const T value = features[p * volume.channels + c];
            if (!(std::abs(value) <= T(1 << 20)))
                return false;
            planes[c * volume.pixels + p] = value;
        }
    return run_slic(planes.get(), volume, options, output);
}

template<class T>
bool slic_into(const T* image, std::size_t image_size,
               const std::array<std::size_t, 4>& shape, const SlicOptions& options,
               std::ptrdiff_t* output, std::size_t output_size) {
    return slic_into(image, image_size, std::span(shape).first(3), shape[3],
                     options, output, output_size);
}

template<class T>
bool slic_prepared_into(const T* features, std::size_t image_size,
                        const std::array<std::size_t, 4>& shape, const SlicOptions& options,
                        std::ptrdiff_t* output, std::size_t output_size) {
    return slic_prepared_into(features, image_size, std::span(shape).first(3), shape[3],
                              options, output, output_size);
}

template bool slic_into(const std::uint8_t*, std::size_t, std::span<const std::size_t>, std::size_t,
                        const SlicOptions&, std::ptrdiff_t*, std::size_t);
template bool slic_into(const float*, std::size_t, std::span<const std::size_t>, std::size_t,
                        const SlicOptions&, std::ptrdiff_t*, std::size_t);
template bool slic_into(const double*, std::size_t, std::span<const std::size_t>, std::size_t,
                        const SlicOptions&, std::ptrdiff_t*, std::size_t);
template bool slic_prepared_into(const float*, std::size_t, std::span<const std::size_t>, std::size_t,
                                 const SlicOptions&, std::ptrdiff_t*, std::size_t, bool);
template bool slic_prepared_into(const double*, std::size_t, std::span<const std::size_t>, std::size_t,
                                 const SlicOptions&, std::ptrdiff_t*, std::size_t, bool);

template bool slic_into(const std::uint8_t*, std::size_t, const std::array<std::size_t, 4>&,
                        const SlicOptions&, std::ptrdiff_t*, std::size_t);
template bool slic_into(const float*, std::size_t, const std::array<std::size_t, 4>&,
                        const SlicOptions&, std::ptrdiff_t*, std::size_t);
template bool slic_into(const double*, std::size_t, const std::array<std::size_t, 4>&,
                        const SlicOptions&, std::ptrdiff_t*, std::size_t);
template bool slic_prepared_into(const float*, std::size_t, const std::array<std::size_t, 4>&,
                                 const SlicOptions&, std::ptrdiff_t*, std::size_t);
template bool slic_prepared_into(const double*, std::size_t, const std::array<std::size_t, 4>&,
                                 const SlicOptions&, std::ptrdiff_t*, std::size_t);

}
