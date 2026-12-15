#include "slimcv/hough_circle.hpp"
#include "slimcv/circle_perimeter.hpp"
#include "execution.hpp"

#include <algorithm>
#include <cfenv>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace slimcv {
namespace {

#ifdef _MSC_VER
#define HOUGH_CIRCLE_RESTRICT __restrict
#else
#define HOUGH_CIRCLE_RESTRICT __restrict__
#endif

template<class VoteCount>
void add_mask_row(VoteCount* HOUGH_CIRCLE_RESTRICT counts_row,
                  const std::uint8_t* HOUGH_CIRCLE_RESTRICT mask_row, int width) {
    for (int col = 0; col < width; ++col)
        counts_row[col] += mask_row[col];
}

template<class T>
std::uintptr_t span_end(const T* data, std::size_t count) {
    const auto begin = reinterpret_cast<std::uintptr_t>(data);
    if (!data || begin % alignof(T) || count > (std::numeric_limits<std::uintptr_t>::max() - begin) / sizeof(T))
        throw std::invalid_argument("invalid hough_circle buffer span");
    return begin + count * sizeof(T);
}

template<class VoteCount>
void accumulate_and_store_radius(
    int height, int width, int pad, std::size_t pitch,
    int out_height, int out_width, bool full_output, bool dense,
    const std::uint8_t* mask, const std::vector<int>& nonzero,
    const std::vector<std::size_t>& row_offsets,
    int radius, const std::intptr_t* rows, const std::intptr_t* columns,
    const int* shifts, std::size_t taps, const double* values, double* layer) {
    const int counts_height = height + 2 * pad;
    const std::size_t counts_size = static_cast<std::size_t>(counts_height) * pitch;
    std::vector<VoteCount> counts(counts_size, VoteCount{0});
    const int first_center = pad * static_cast<int>(pitch) + pad;
    const std::size_t total_work = dense
        ? static_cast<std::size_t>(height) * static_cast<std::size_t>(width) * taps
        : nonzero.size() * taps;
    const int workers = detail::active_workers(total_work);

    if (dense) {
        detail::partition(static_cast<std::size_t>(counts_height), workers,
            [&](std::size_t r_begin, std::size_t r_end, std::size_t) {
                for (std::size_t out_r = r_begin; out_r < r_end; ++out_r) {
                    VoteCount* dst_base = counts.data() + out_r * pitch + pad;
                    for (std::size_t k = 0; k < taps; ++k) {
                        const std::ptrdiff_t src_r = static_cast<std::ptrdiff_t>(out_r) - pad - rows[k];
                        if (src_r >= 0 && src_r < height) {
                            add_mask_row(dst_base + columns[k],
                                         mask + static_cast<std::size_t>(src_r) * static_cast<std::size_t>(width),
                                         width);
                        }
                    }
                }
            });
    } else if (workers <= 1) {
        for (int index : nonzero) {
            auto* center = counts.data() + index;
            for (std::size_t k = 0; k < taps; ++k)
                ++center[shifts[k]];
        }
    } else {
        detail::partition(static_cast<std::size_t>(counts_height), workers,
            [&](std::size_t r_begin, std::size_t r_end, std::size_t) {
                const int out_r0 = static_cast<int>(r_begin);
                const int out_r1 = static_cast<int>(r_end);
                const int img_r0 = std::max(0, out_r0 - pad - radius);
                const int img_r1 = std::min(height, out_r1 - pad + radius);
                const int safe_r0 = out_r0 - pad + radius;
                const int safe_r1 = out_r1 - pad - radius;
                for (int img_r = img_r0; img_r < img_r1; ++img_r) {
                    const std::size_t p_begin = row_offsets[static_cast<std::size_t>(img_r)];
                    const std::size_t p_end = row_offsets[static_cast<std::size_t>(img_r + 1)];
                    if (p_begin == p_end) continue;
                    if (img_r >= safe_r0 && img_r < safe_r1) {
                        for (std::size_t p = p_begin; p < p_end; ++p) {
                            auto* center = counts.data() + nonzero[p];
                            for (std::size_t k = 0; k < taps; ++k)
                                ++center[shifts[k]];
                        }
                    } else {
                        for (std::size_t k = 0; k < taps; ++k) {
                            const int target_row = pad + img_r + static_cast<int>(rows[k]);
                            if (target_row >= out_r0 && target_row < out_r1) {
                                const int shift = shifts[k];
                                for (std::size_t p = p_begin; p < p_end; ++p)
                                    ++counts[static_cast<std::size_t>(nonzero[p] + shift)];
                            }
                        }
                    }
                }
            });
    }
    (void)first_center;

    const int crop = full_output ? 0 : pad;
    const std::size_t plane_work = static_cast<std::size_t>(out_height) * static_cast<std::size_t>(out_width);
    detail::partition(static_cast<std::size_t>(out_height), detail::active_workers(plane_work),
        [&](std::size_t r_begin, std::size_t r_end, std::size_t) {
            for (std::size_t row = r_begin; row < r_end; ++row) {
                const auto* source = counts.data() + (row + static_cast<std::size_t>(crop)) * pitch
                                     + static_cast<std::size_t>(crop);
                auto* dest = layer + row * static_cast<std::size_t>(out_width);
                for (int col = 0; col < out_width; ++col)
                    dest[col] = values[source[col]];
            }
        });
}

}  // namespace

std::optional<HoughCirclePlane> hough_circle_plane(int height, int width,
    const std::vector<int>& radii, bool full_output) {
    if (height < 1 || width < 1 || radii.empty())
        return std::nullopt;
    int max_radius = 0;
    const int radius_limit = std::numeric_limits<int>::max() / 16;
    for (int radius : radii) {
        if (radius < 0 || radius > radius_limit)
            return std::nullopt;
        max_radius = std::max(max_radius, radius);
    }
    if (height > std::numeric_limits<int>::max() - 2 * max_radius ||
        width > std::numeric_limits<int>::max() - 2 * max_radius)
        return std::nullopt;
    const int pad = full_output ? max_radius : 0;
    HoughCirclePlane plane{height + 2 * pad, width + 2 * pad, pad};
    const std::size_t max_elems = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()) / sizeof(double);
    if (static_cast<std::size_t>(plane.height) > max_elems / static_cast<std::size_t>(plane.width))
        return std::nullopt;
    const std::size_t area = static_cast<std::size_t>(plane.height) * static_cast<std::size_t>(plane.width);
    if (radii.size() > max_elems / area)
        return std::nullopt;
    return plane;
}

void hough_circle_into(const std::uint8_t* image, std::size_t image_count, int height, int width,
    const std::vector<int>& radii, bool normalize, bool full_output, double* output, std::size_t output_count) {
    const auto plane = hough_circle_plane(height, width, radii, full_output);
    if (!plane || image_count != std::size_t(height) * width ||
        output_count != std::size_t(plane->height) * plane->width * radii.size() || std::fegetround() != FE_TONEAREST)
        throw std::invalid_argument("hough_circle shape, counts, controls or round mode are outside the bounded domain");
    const auto image_end = span_end(image, image_count);
    const auto radii_end = span_end(radii.data(), radii.size());
    const auto output_end = span_end(output, output_count);
    const auto output_begin = reinterpret_cast<std::uintptr_t>(output);
    if ((output_begin < image_end && reinterpret_cast<std::uintptr_t>(image) < output_end) ||
        (output_begin < radii_end && reinterpret_cast<std::uintptr_t>(radii.data()) < output_end))
        throw std::invalid_argument("hough_circle output overlaps an input");

    // A halo also handles clipped votes without a bounds check on each tap.
    const int pad = *std::max_element(radii.begin(), radii.end());
    const std::size_t pitch = static_cast<std::size_t>(width) + 2 * static_cast<std::size_t>(pad);
    const std::size_t area = static_cast<std::size_t>(plane->height) * static_cast<std::size_t>(plane->width);
    std::size_t foreground = 0;
    for (std::size_t p = 0; p < image_count; ++p)
        foreground += image[p] != 0;
    if (!foreground) {
        std::fill_n(output, output_count, 0.0);
        return;
    }

    const int first_center = pad * static_cast<int>(pitch) + pad;
    const auto mask_span = std::size_t(height - 1) * pitch + std::size_t(width);
    // For dense masks, compare against the padded span.
    const bool dense = foreground > mask_span / 2;
    std::vector<std::uint8_t> mask(dense ? image_count : 0);
    std::vector<int> nonzero;
    std::vector<std::size_t> row_offsets;
    if (dense) {
        for (std::size_t p = 0; p < image_count; ++p)
            mask[p] = image[p] != 0 ? 1 : 0;
    } else {
        nonzero.reserve(foreground);
        row_offsets.resize(static_cast<std::size_t>(height) + 1);
        for (int row = 0; row < height; ++row) {
            row_offsets[static_cast<std::size_t>(row)] = nonzero.size();
            const auto* image_row = image + static_cast<std::size_t>(row) * static_cast<std::size_t>(width);
            const int origin = first_center + row * static_cast<int>(pitch);
            for (int col = 0; col < width; ++col) {
                if (image_row[col])
                    nonzero.push_back(origin + col);
            }
        }
        row_offsets[static_cast<std::size_t>(height)] = nonzero.size();
    }

    const std::size_t max_taps = 8 * (static_cast<std::size_t>(pad) + 1);
    std::vector<const double*> completed(static_cast<std::size_t>(pad) + 1, nullptr);
    std::vector<std::intptr_t> rows(max_taps), columns(max_taps);
    std::vector<int> shifts(max_taps);
    std::vector<double> values(max_taps + 1);
    for (std::size_t i = 0; i < radii.size(); ++i) {
        const int radius = radii[i];
        auto* layer = output + i * area;
        if (completed[static_cast<std::size_t>(radius)]) {
            std::copy_n(completed[static_cast<std::size_t>(radius)], area, layer);
            continue;
        }
        completed[static_cast<std::size_t>(radius)] = layer;

        detail::CirclePerimeter circle;
        if (!detail::prepare_circle_perimeter({0, 0, radius}, circle))
            throw std::logic_error("bounded hough_circle perimeter was refused");
        const auto taps = detail::circle_perimeter_count(circle, 1);
        detail::circle_perimeter_fill(circle, {rows.data(), columns.data(), 1, 1}, 1);
        for (std::size_t k = 0; k < taps; ++k)
            shifts[k] = int(rows[k]) * static_cast<int>(pitch) + int(columns[k]);
        const double increment = normalize ? 1.0 / double(taps) : 1.0;
        // Each tap contributes at most once to any cell. Repeated addition
        // gives each count the same rounding as the floating-point vote loop.
        values[0] = 0.0;
        for (std::size_t k = 0; k < taps; ++k)
            values[k + 1] = values[k] + increment;
        if (radius == 0) {
            if (full_output && !dense) {
                std::fill_n(layer, area, 0.0);
                for (int center : nonzero) layer[center] = values[taps];
            } else if (full_output) {
                std::fill_n(layer, area, 0.0);
                for (int row = 0; row < height; ++row) {
                    const auto* src = mask.data() + static_cast<std::size_t>(row) * static_cast<std::size_t>(width);
                    auto* dst = layer + static_cast<std::size_t>(row + pad) * static_cast<std::size_t>(plane->width) + pad;
                    for (int col = 0; col < width; ++col)
                        dst[col] = src[col] ? values[taps] : 0.0;
                }
            } else {
                for (std::size_t p = 0; p < image_count; ++p)
                    layer[p] = image[p] ? values[taps] : 0.0;
            }
            continue;
        }
        if (taps <= static_cast<std::size_t>(std::numeric_limits<std::uint16_t>::max())) {
            accumulate_and_store_radius<std::uint16_t>(
                height, width, pad, pitch, plane->height, plane->width, full_output, dense,
                mask.data(), nonzero, row_offsets, radius, rows.data(), columns.data(),
                shifts.data(), taps, values.data(), layer);
        } else {
            accumulate_and_store_radius<std::uint32_t>(
                height, width, pad, pitch, plane->height, plane->width, full_output, dense,
                mask.data(), nonzero, row_offsets, radius, rows.data(), columns.data(),
                shifts.data(), taps, values.data(), layer);
        }
    }
}

}  // namespace slimcv
