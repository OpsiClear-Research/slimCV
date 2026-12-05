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
using Point = std::array<Index, 3>;

struct Volume {
    Point shape;
    Index plane;
    Index pixels;
    Index channels;
};

Volume image_layout(const void* image, std::size_t image_size,
                    const std::array<std::size_t, 4>& shape,
                    const Index* output, std::size_t output_size) {
    std::size_t count = 1;
    for (auto extent : shape) {
        if (!extent || extent > (1u << 20) || count > (1u << 26) / extent)
            throw std::invalid_argument("SLIC requires a bounded nonempty image");
        count *= extent;
    }
    if (!image || !output || image_size != count || output_size != count / shape[3])
        throw std::invalid_argument("SLIC image or label storage does not match the shape");
    return {{Index(shape[0]), Index(shape[1]), Index(shape[2])},
            Index(shape[1] * shape[2]), Index(output_size), Index(shape[3])};
}

std::array<RegularGridSlice, 3> grid(const Volume& volume, std::size_t points) {
    const std::array<std::int64_t, 3> shape{
        volume.shape[0], volume.shape[1], volume.shape[2]};
    std::array<RegularGridSlice, 3> result{};
    if (!detail::regular_grid_slices_i64(shape.data(), shape.size(), points, result.data()))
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
        const Index start = slices[axis].start;
        const Index step = slices[axis].step;
        result.start[axis] = start;
        result.step[axis] = step;
        result.count *= (volume.shape[axis] - start + step - 1) / step;
    }
    return result;
}

struct QueuePoint {
    Point coordinate;
    Index offset;
};

void connect_2d(const Volume& volume, const Label* labels, Index* output,
                Index min_size, Index max_size, Index start) {
    using Offset = std::int32_t;
    struct Pixel {
        Offset offset;
        Offset column;
    };
    const auto width = static_cast<Offset>(volume.shape[2]);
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

void connect(const Volume& volume, const Label* labels, Index* output,
             Index min_size, Index max_size, Index start) {
    const Index missing = start - 1;
    std::fill_n(output, volume.pixels, missing);
    const auto [depth, height, width] = volume.shape;
    constexpr Point deltas[] = {{0, 0, 1}, {0, 0, -1}, {0, 1, 0},
                                {0, -1, 0}, {1, 0, 0}, {-1, 0, 0}};
    std::vector<QueuePoint> queue;
    queue.reserve(std::min(max_size, volume.pixels));
    Index next_label = start;
    Index origin = 0;
    for (Index z = 0; z < depth; ++z) {
        for (Index y = 0; y < height; ++y) {
            for (Index x = 0; x < width; ++x, ++origin) {
                const Index label = labels[origin];
                if (label == missing || output[origin] != missing)
                    continue;
                output[origin] = next_label;
                Index adjacent = next_label;
                queue.clear();
                queue.push_back({{z, y, x}, origin});
                for (std::size_t visited = 0;
                     visited < queue.size() && queue.size() < std::size_t(max_size);
                     ++visited) {
                    const QueuePoint point = queue[visited];
                    for (const auto& delta : deltas) {
                        const Index nz = point.coordinate[0] + delta[0];
                        const Index ny = point.coordinate[1] + delta[1];
                        const Index nx = point.coordinate[2] + delta[2];
                        if (nz < 0 || nz >= depth || ny < 0 || ny >= height || nx < 0 || nx >= width)
                            continue;
                        const Index offset = point.offset + delta[0] * volume.plane +
                                             delta[1] * width + delta[2];
                        const Index previous = output[offset];
                        if (labels[offset] == label && previous == missing) {
                            output[offset] = next_label;
                            queue.push_back({{nz, ny, nx}, offset});
                            if (queue.size() == std::size_t(max_size))
                                break;
                        } else if (previous != missing && previous != next_label) {
                            adjacent = previous;
                        }
                    }
                }
                if (queue.size() < std::size_t(min_size)) {
                    for (const auto& point : queue)
                        output[point.offset] = adjacent;
                } else {
                    ++next_label;
                }
            }
        }
    }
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

template<class T, Index FixedChannels>
bool cluster(const T* image, const Volume& volume, const Grid& seeds,
             const SlicOptions& options, Label* nearest) {
    const auto [depth, height, width] = volume.shape;
    const Index channels = FixedChannels ? FixedChannels : volume.channels;
    const Index features = 3 + channels;
    const Index center_stride = FixedChannels == 3 ? 8 : features;  // SIMD centroid layout.
    const auto [z0, y0, x0] = seeds.start;
    const auto [seed_z, seed_y, seed_x] = seeds.step;
    const auto windows = grid(volume, seeds.count);
    const Index window_z = 2 * windows[0].step;
    const Index window_y = 2 * windows[1].step;
    const Index window_x = 2 * windows[2].step;
    const T sz = static_cast<T>(options.spacing[0]);
    const T sy = static_cast<T>(options.spacing[1]);
    const T sx = static_cast<T>(options.spacing[2]);
    const float step = static_cast<float>(std::max({seed_z, seed_y, seed_x}));
    const T spatial_weight = static_cast<T>(1.0 / (step * step));
    const T initial_distance = std::is_same_v<T, float>
        ? std::numeric_limits<T>::infinity() : std::numeric_limits<T>::max();
    const auto start = static_cast<Label>(options.start_label);
    const Label missing = start - 1;
#ifdef SLIMCV_AVX2
    const bool vectorized = has_avx2();
    const bool try_full_window = std::is_same_v<T, double> && FixedChannels == 3 &&
        vectorized && !options.slic_zero && depth == 1 && seeds.count == 4 && width % 4 == 0;
#else
    constexpr bool try_full_window = false;
#endif

    std::vector<T> centers(seeds.count * center_stride);
    std::vector<Index> members(seeds.count);
    std::vector<T> previous_centers;
    std::vector<Index> previous_members;
    std::vector<T> maximum_color(seeds.count, T(1));
    std::unique_ptr<T[]> distances(new T[volume.pixels]);
    std::vector<T> x_distances(try_full_window ? 4 * width : width);
    std::vector<T> y_distances(height);
    Index seed = 0;
    for (Index z = z0; z < depth; z += seed_z)
        for (Index y = y0; y < height; y += seed_y)
            for (Index x = x0; x < width; x += seed_x, ++seed) {
                centers[seed * center_stride] = static_cast<T>(z);
                centers[seed * center_stride + 1] = static_cast<T>(y);
                centers[seed * center_stride + 2] = static_cast<T>(x);
            }
    std::fill_n(nearest, volume.pixels, missing);
    for (std::size_t iteration = 0; iteration < options.max_num_iter; ++iteration) {
        bool change = false;
#ifdef SLIMCV_AVX2
        if constexpr (std::is_same_v<T, double> && FixedChannels == 3) {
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
                const T* center = centers.data() + k * center_stride;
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
                const auto assign = [&](auto scaled) {
                    constexpr bool Scale = decltype(scaled)::value;
                    for (Index z = z_min; z < z_max; ++z) {
                        const T dz = square(sz * (cz - T(z)));
                        for (Index y = y_min; y < y_max; ++y) {
                            const T spatial_yz = dz + y_distances[y];
                            Index offset = z * volume.plane + y * width + x_min;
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
        if constexpr (FixedChannels == 3) {
            if (vectorized) {
                if (!simd::slic_accumulate_rgb(image, nearest, centers.data(), members.data(),
                                              depth, height, width, start))
                    return false;
                accumulated = true;
            }
        }
#endif
        if (!accumulated) {
            Index offset = 0;
            for (Index z = 0; z < depth; ++z)
                for (Index y = 0; y < height; ++y)
                    for (Index x = 0; x < width; ++x, ++offset) {
                        if (nearest[offset] == missing)
                            return false;
                        const Index k = nearest[offset] - start;
                        ++members[k];
                        T* center = centers.data() + k * center_stride;
                        center[0] += static_cast<T>(z);
                        center[1] += static_cast<T>(y);
                        center[2] += static_cast<T>(x);
                        for (Index c = 0; c < channels; ++c)
                            center[c + 3] += image[c * volume.pixels + offset];
                    }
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
                const T color = color_distance(image + p, centers.data() + k * center_stride + 3,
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
    for (double spacing : options.spacing)
        if (spacing < 1. / 1024 || spacing > 1024. || !std::isfinite(spacing))
            return false;
    const auto seeds = initial_grid(volume, options.n_segments);
    if (!seeds.count)
        return false;

    Index min_size = 0;
    Index max_size = 0;
    std::unique_ptr<Label[]> nearest(new Label[volume.pixels]);
    if (options.enforce_connectivity) {
        const double nominal = double(volume.pixels) / double(seeds.count);
        const double min = options.min_size_factor * nominal;
        const double max = options.max_size_factor * nominal;
        if (!std::isfinite(min) || !std::isfinite(max) || min < 0 || max < 1)
            return false;
        min_size = static_cast<Index>(std::min(min, double(volume.pixels) + 1));
        max_size = static_cast<Index>(std::min(max, double(volume.pixels)));
    }
    const bool ok = volume.channels == 1 ? cluster<T, 1>(image, volume, seeds, options, nearest.get()) :
                    volume.channels == 3 ? cluster<T, 3>(image, volume, seeds, options, nearest.get()) :
                                           cluster<T, 0>(image, volume, seeds, options, nearest.get());
    if (!ok)
        return false;
    if (!options.enforce_connectivity)
        std::copy_n(nearest.get(), volume.pixels, output);
    else if (volume.shape[0] == 1)
        connect_2d(volume, nearest.get(), output, min_size, max_size, options.start_label);
    else
        connect(volume, nearest.get(), output, min_size, max_size, options.start_label);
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
               const std::array<std::size_t, 4>& shape, const SlicOptions& options,
               std::ptrdiff_t* output, std::size_t output_size) {
    const Volume volume = image_layout(image, image_size, shape, output, output_size);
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
    if (span != F(0))
        for (Index c = 0; c < volume.channels; ++c)
            for (Index p = 0; p < volume.pixels; ++p)
                features[c * volume.pixels + p] =
                    ((pixel(image[p * volume.channels + c]) - low) / span) * inverse_compactness;
    return run_slic(features.data(), volume, options, output);
}

template<class T>
bool slic_planar_into(const T* features, std::size_t image_size,
                      const std::array<std::size_t, 4>& shape, const SlicOptions& options,
                      std::ptrdiff_t* output, std::size_t output_size) {
    const Volume volume = image_layout(features, image_size, shape, output, output_size);
    // This bound also keeps large float32 centroid sums finite.
    for (std::size_t i = 0; i < image_size; ++i)
        if (!(std::abs(features[i]) <= T(1 << 20)))
            return false;
    return run_slic(features, volume, options, output);
}

template<class T>
bool slic_prepared_into(const T* features, std::size_t image_size,
                        const std::array<std::size_t, 4>& shape, const SlicOptions& options,
                        std::ptrdiff_t* output, std::size_t output_size) {
    if (shape[3] == 1)
        return slic_planar_into(features, image_size, shape, options, output, output_size);
    const Volume volume = image_layout(features, image_size, shape, output, output_size);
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

template bool slic_planar_into(const float*, std::size_t, const std::array<std::size_t, 4>&,
                              const SlicOptions&, std::ptrdiff_t*, std::size_t);
template bool slic_planar_into(const double*, std::size_t, const std::array<std::size_t, 4>&,
                              const SlicOptions&, std::ptrdiff_t*, std::size_t);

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
