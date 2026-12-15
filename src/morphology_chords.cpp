#include "slimcv/morphology_chords.hpp"
#include "border_index.hpp"
#include "execution.hpp"
#include "morphology_detail.hpp"
#include "slimcv/runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace slimcv {
namespace {

inline std::size_t floor_log2_sz(std::size_t x) noexcept {
    std::size_t r = 0;
    while ((std::size_t{1} << (r + 1)) <= x) {
        ++r;
    }
    return r;
}

template <typename T>
bool array_has_nan(const T* data, std::size_t n) noexcept {
    if constexpr (std::is_floating_point_v<T>) {
        for (std::size_t i = 0; i < n; ++i) {
            if (std::isnan(data[i])) {
                return true;
            }
        }
    } else {
        (void)data;
        (void)n;
    }
    return false;
}

template <typename T, bool IsBool = false>
void compute_cval_policy(
    MorphologyMode& mode,
    double& cval,
    bool erode,
    T& fill_out,
    bool& cval_forces_all,
    bool& cval_is_identity) {
    cval_forces_all = false;
    cval_is_identity = false;

    if (mode == MorphologyMode::ignore) {
        mode = erode ? MorphologyMode::maximum : MorphologyMode::minimum;
    }
    if (mode == MorphologyMode::maximum || mode == MorphologyMode::minimum) {
        const bool is_max = (mode == MorphologyMode::maximum);
        if constexpr (std::is_floating_point_v<T>) {
            cval = is_max ? std::numeric_limits<double>::infinity()
                          : -std::numeric_limits<double>::infinity();
        } else if constexpr (IsBool) {
            cval = is_max ? 1.0 : 0.0;
        } else {
            cval = is_max ? static_cast<double>(std::numeric_limits<T>::max())
                          : static_cast<double>(std::numeric_limits<T>::lowest());
        }
        mode = MorphologyMode::constant;
    }

    if (mode != MorphologyMode::constant) {
        fill_out = T(0);
        return;
    }

    if constexpr (std::is_floating_point_v<T>) {
        fill_out = static_cast<T>(cval);
        if (erode && cval == std::numeric_limits<double>::infinity()) {
            cval_is_identity = true;
        } else if (!erode && cval == -std::numeric_limits<double>::infinity()) {
            cval_is_identity = true;
        } else if (erode && cval == -std::numeric_limits<double>::infinity()) {
            cval_forces_all = true;
        } else if (!erode && cval == std::numeric_limits<double>::infinity()) {
            cval_forces_all = true;
        }
    } else if constexpr (IsBool) {
        fill_out = T(cval != 0.0 ? 1 : 0);
        if (erode && fill_out != 0) {
            cval_is_identity = true;
        } else if (!erode && fill_out == 0) {
            cval_is_identity = true;
        } else {
            cval_forces_all = true;
        }
    } else {
        const double minimum = static_cast<double>(std::numeric_limits<T>::lowest());
        const double maximum = static_cast<double>(std::numeric_limits<T>::max());
        const bool below = cval < minimum;
        const bool above = (sizeof(T) == 8)
            ? (cval >= std::ldexp(1.0, int(sizeof(T) * 8) - (std::is_signed_v<T> ? 1 : 0)))
            : (cval > maximum);
        fill_out = detail::morphology_cast<T>(cval);
        if ((erode && below) || (!erode && above)) {
            cval_forces_all = true;
        } else if ((erode && above) || (!erode && below)) {
            cval_is_identity = true;
        }
    }
}

template <typename T>
inline T ext_val(T a, T b, bool erode) noexcept {
    if constexpr (std::is_same_v<T, bool>) {
        return erode ? (a && b) : (a || b);
    } else {
        return erode ? (b < a ? b : a) : (b > a ? b : a);
    }
}

void build_strides(const std::vector<std::size_t>& shape, std::vector<std::size_t>& strides) {
    const std::size_t ndim = shape.size();
    strides.resize(ndim);
    strides[ndim - 1] = 1;
    for (std::size_t d = ndim - 1; d > 0; --d) {
        strides[d - 1] = strides[d] * shape[d];
    }
}

// NaN-preserving stencil fallback matching bind_api_morphology.cpp nan_stencil
// when floating-point inputs or cval contain NaN.
template <typename T>
void chord_nan_fallback(
    const T* src,
    T* dst,
    const std::vector<std::size_t>& shape,
    const ChordPlan& plan,
    bool erode,
    MorphologyMode mode,
    double cval) {
    const std::size_t ndim = shape.size();
    const std::size_t width = shape[ndim - 1];
    std::vector<std::size_t> strides;
    build_strides(shape, strides);
    const std::size_t total = shape[0] * strides[0];
    const std::size_t num_rows = total / width;

    double fill = cval;
    if (mode == MorphologyMode::maximum || (mode == MorphologyMode::ignore && erode)) {
        fill = std::numeric_limits<double>::infinity();
    } else if (mode == MorphologyMode::minimum || (mode == MorphologyMode::ignore && !erode)) {
        fill = -std::numeric_limits<double>::infinity();
    }
    if (mode == MorphologyMode::maximum || mode == MorphologyMode::minimum || mode == MorphologyMode::ignore) {
        mode = MorphologyMode::constant;
    }

    // Reconstruct lexicographic offset list from chords
    std::vector<std::ptrdiff_t> offsets;
    for (const auto& ch : plan.chords) {
        for (std::size_t k = 0; k < ch.length; ++k) {
            for (std::size_t d = 0; d + 1 < ndim; ++d) {
                offsets.push_back(plan.slice_offsets[ch.slice_idx * (ndim - 1) + d]);
            }
            offsets.push_back(ch.x_start + static_cast<std::ptrdiff_t>(k));
        }
    }
    const std::size_t pts = offsets.size() / ndim;
    const int workers = detail::active_workers(total);
    detail::partition(num_rows, workers, [&](std::size_t r_begin, std::size_t r_end, std::size_t) {
        std::vector<std::size_t> coords(ndim, 0);
        for (std::size_t row = r_begin; row < r_end; ++row) {
            std::size_t rem = row * width;
            for (std::size_t d = 0; d + 1 < ndim; ++d) {
                coords[d] = rem / strides[d];
                rem %= strides[d];
            }
            for (std::size_t x = 0; x < width; ++x) {
                double best = 0.0;
                for (std::size_t j = 0; j < pts; ++j) {
                    std::size_t idx = 0;
                    bool valid = true;
                    for (std::size_t d = 0; d + 1 < ndim; ++d) {
                        const auto mapped = detail::map_border_index(
                            static_cast<std::ptrdiff_t>(coords[d]) + offsets[j * ndim + d],
                            shape[d], mode);
                        if (mapped < 0) {
                            valid = false;
                            break;
                        }
                        idx += static_cast<std::size_t>(mapped) * strides[d];
                    }
                    if (valid) {
                        const auto mx = detail::map_border_index(
                            static_cast<std::ptrdiff_t>(x) + offsets[j * ndim + (ndim - 1)],
                            width, mode);
                        if (mx < 0) {
                            valid = false;
                        } else {
                            idx += static_cast<std::size_t>(mx);
                        }
                    }
                    const double v = valid ? static_cast<double>(src[idx]) : fill;
                    if (j == 0 || (erode ? v < best : v > best)) {
                        best = v;
                    }
                }
                dst[row * width + x] = static_cast<T>(best);
            }
        }
    });
}

template <typename T, bool IsBool = false>
void chord_morphology_typed(
    const T* src,
    T* dst,
    const std::vector<std::size_t>& shape,
    const ChordPlan& plan,
    bool erode,
    MorphologyMode mode,
    double cval) {
    const std::size_t ndim = shape.size();
    const std::size_t width = shape[ndim - 1];
    std::vector<std::size_t> strides;
    build_strides(shape, strides);
    const std::size_t total = shape[0] * strides[0];
    if (total == 0) {
        return;
    }

    if constexpr (std::is_floating_point_v<T>) {
        if ((mode == MorphologyMode::constant && std::isnan(cval)) || array_has_nan(src, total)) {
            chord_nan_fallback(src, dst, shape, plan, erode, mode, cval);
            return;
        }
    }

    MorphologyMode actual_mode = mode;
    T fill = T(0);
    bool cval_forces_all = false;
    bool cval_is_identity = false;
    compute_cval_policy<T, IsBool>(actual_mode, cval, erode, fill, cval_forces_all, cval_is_identity);

    const std::size_t num_rows = total / width;
    const std::size_t left_pad = static_cast<std::size_t>(std::max<std::ptrdiff_t>(0, -plan.min_x));
    const std::size_t right_pad = static_cast<std::size_t>(std::max<std::ptrdiff_t>(0, plan.max_x));
    const std::size_t pad_width = left_pad + width + right_pad;
    const std::size_t max_log = floor_log2_sz(plan.max_length);

    // Group chords by slice_idx so each active slice lists its horizontal chords
    const std::size_t num_slices = (ndim == 1) ? 1 : (plan.slice_offsets.size() / (ndim - 1));
    std::vector<std::size_t> slice_chord_begin(num_slices + 1, 0);
    for (const auto& ch : plan.chords) {
        ++slice_chord_begin[ch.slice_idx + 1];
    }
    for (std::size_t s = 0; s < num_slices; ++s) {
        slice_chord_begin[s + 1] += slice_chord_begin[s];
    }
    std::vector<HorizontalChord> sorted_chords(plan.chords.size());
    {
        std::vector<std::size_t> cursor = slice_chord_begin;
        for (const auto& ch : plan.chords) {
            sorted_chords[cursor[ch.slice_idx]++] = ch;
        }
    }

    // Precompute log2 and shift for every chord
    struct PreparedChord {
        std::size_t p0;
        std::size_t level;
        std::size_t shift;
    };
    std::vector<PreparedChord> prep_chords(sorted_chords.size());
    for (std::size_t i = 0; i < sorted_chords.size(); ++i) {
        const auto& ch = sorted_chords[i];
        const std::size_t b = floor_log2_sz(ch.length);
        prep_chords[i] = {
            static_cast<std::size_t>(static_cast<std::ptrdiff_t>(left_pad) + ch.x_start),
            b,
            ch.length - (std::size_t{1} << b)
        };
    }

    const std::size_t workload = total * std::min<std::size_t>(plan.chords.size(), 16);
    const int workers = detail::active_workers(workload);

    detail::partition(num_rows, workers, [&](std::size_t r_begin, std::size_t r_end, std::size_t) {
        if (r_begin >= r_end) {
            return;
        }
        // Row sparse table storage: (max_log + 1) * pad_width
        std::vector<T> table((max_log + 1) * pad_width);
        std::vector<std::size_t> out_coords(ndim, 0);
        std::vector<std::uint8_t> initialized;
        std::vector<std::uint8_t> has_const;
        std::vector<std::uint8_t> forced;

        struct RowRef {
            std::size_t r_in;
            std::size_t r_out;
            std::size_t slice_idx;
        };
        std::vector<RowRef> refs;

        const std::size_t band_cap = (num_slices <= 256) ? 64 : 16;
        for (std::size_t b_start = r_begin; b_start < r_end; b_start += band_cap) {
            const std::size_t b_end = std::min(r_end, b_start + band_cap);
            const std::size_t b_count = b_end - b_start;

            initialized.assign(b_count, 0);
            has_const.assign(b_count, 0);
            forced.assign(b_count, 0);
            refs.clear();
            refs.reserve(b_count * std::min<std::size_t>(num_slices, 64));

            for (std::size_t r_out = b_start; r_out < b_end; ++r_out) {
                const std::size_t local_r = r_out - b_start;
                if (ndim > 2) {
                    std::size_t rem = r_out * width;
                    for (std::size_t d = 0; d + 1 < ndim; ++d) {
                        out_coords[d] = rem / strides[d];
                        rem %= strides[d];
                    }
                } else if (ndim == 2) {
                    out_coords[0] = r_out;
                }

                for (std::size_t s = 0; s < num_slices; ++s) {
                    if (ndim == 1) {
                        refs.push_back({0, r_out, 0});
                        continue;
                    }
                    std::size_t r_in = 0;
                    bool valid = true;
                    const std::ptrdiff_t* soff = plan.slice_offsets.data() + s * (ndim - 1);
                    for (std::size_t d = 0; d + 1 < ndim; ++d) {
                        const auto mapped = detail::map_border_index(
                            static_cast<std::ptrdiff_t>(out_coords[d]) + soff[d],
                            shape[d], actual_mode);
                        if (mapped < 0) {
                            valid = false;
                            break;
                        }
                        // Compute row index in [0, num_rows)
                        r_in += static_cast<std::size_t>(mapped) * (strides[d] / width);
                    }
                    if (!valid) {
                        if (cval_forces_all) {
                            forced[local_r] = 1;
                            break;
                        }
                        if (!cval_is_identity) {
                            has_const[local_r] = 1;
                        }
                    } else {
                        refs.push_back({r_in, r_out, s});
                    }
                }
            }

            // Initialize rows that are forced or have out-of-bounds constant contribution
            for (std::size_t r_out = b_start; r_out < b_end; ++r_out) {
                const std::size_t local_r = r_out - b_start;
                if (forced[local_r] || has_const[local_r]) {
                    std::fill_n(dst + r_out * width, width, fill);
                    initialized[local_r] = 1;
                }
            }

            std::sort(refs.begin(), refs.end(), [](const RowRef& a, const RowRef& b) {
                return a.r_in < b.r_in;
            });

            std::size_t idx = 0;
            while (idx < refs.size()) {
                const std::size_t r_in = refs[idx].r_in;
                std::size_t group_end = idx + 1;
                while (group_end < refs.size() && refs[group_end].r_in == r_in) {
                    ++group_end;
                }

                // Skip building the row sparse table if all target output rows are forced
                bool any_needed = false;
                for (std::size_t g = idx; g < group_end; ++g) {
                    if (!forced[refs[g].r_out - b_start]) {
                        any_needed = true;
                        break;
                    }
                }
                if (!any_needed) {
                    idx = group_end;
                    continue;
                }

                // Build padded row T_0
                T* row0 = table.data();
                const T* src_row = src + r_in * width;
                for (std::size_t px = 0; px < left_pad; ++px) {
                    const auto mx = detail::map_border_index(
                        static_cast<std::ptrdiff_t>(px) - static_cast<std::ptrdiff_t>(left_pad),
                        width, actual_mode);
                    row0[px] = (mx < 0) ? fill : src_row[mx];
                }
                std::memcpy(row0 + left_pad, src_row, width * sizeof(T));
                for (std::size_t px = left_pad + width; px < pad_width; ++px) {
                    const auto mx = detail::map_border_index(
                        static_cast<std::ptrdiff_t>(px) - static_cast<std::ptrdiff_t>(left_pad),
                        width, actual_mode);
                    row0[px] = (mx < 0) ? fill : src_row[mx];
                }

                // Build sparse table levels 1 .. max_log
                for (std::size_t k = 1; k <= max_log; ++k) {
                    const std::size_t half = std::size_t{1} << (k - 1);
                    const std::size_t len_k = pad_width - (std::size_t{1} << k) + 1;
                    const T* prev = table.data() + (k - 1) * pad_width;
                    T* curr = table.data() + k * pad_width;
                    for (std::size_t x = 0; x < len_k; ++x) {
                        curr[x] = ext_val(prev[x], prev[x + half], erode);
                    }
                }

                // Apply every (r_out, slice_idx) referencing r_in
                for (std::size_t g = idx; g < group_end; ++g) {
                    const std::size_t r_out = refs[g].r_out;
                    const std::size_t local_r = r_out - b_start;
                    if (forced[local_r]) {
                        continue;
                    }
                    T* out_row = dst + r_out * width;
                    const std::size_t c_begin = slice_chord_begin[refs[g].slice_idx];
                    const std::size_t c_end = slice_chord_begin[refs[g].slice_idx + 1];
                    for (std::size_t ci = c_begin; ci < c_end; ++ci) {
                        const auto& pc = prep_chords[ci];
                        const T* lvl = table.data() + pc.level * pad_width;
                        const T* a_ptr = lvl + pc.p0;
                        const T* b_ptr = a_ptr + pc.shift;
                        if (!initialized[local_r]) {
                            if (pc.shift == 0) {
                                std::memcpy(out_row, a_ptr, width * sizeof(T));
                            } else {
                                for (std::size_t x = 0; x < width; ++x) {
                                    out_row[x] = ext_val(a_ptr[x], b_ptr[x], erode);
                                }
                            }
                            initialized[local_r] = 1;
                        } else {
                            if (pc.shift == 0) {
                                for (std::size_t x = 0; x < width; ++x) {
                                    out_row[x] = ext_val(out_row[x], a_ptr[x], erode);
                                }
                            } else {
                                for (std::size_t x = 0; x < width; ++x) {
                                    const T v = ext_val(a_ptr[x], b_ptr[x], erode);
                                    out_row[x] = ext_val(out_row[x], v, erode);
                                }
                            }
                        }
                    }
                }
                idx = group_end;
            }

            // If all slices for a row were out-of-bounds with identity cval, fill with cval
            for (std::size_t r_out = b_start; r_out < b_end; ++r_out) {
                const std::size_t local_r = r_out - b_start;
                if (!initialized[local_r]) {
                    std::fill_n(dst + r_out * width, width, fill);
                }
            }
        }
    });
}

struct WeightedOffset {
    std::vector<std::ptrdiff_t> coords;
    double weight;
};

template <typename T, bool IsBool = false>
void nonflat_morphology_typed(
    const T* src,
    T* dst,
    const std::vector<std::size_t>& shape,
    const std::vector<std::ptrdiff_t>& flat_offsets,
    const std::vector<double>& weights,
    bool erode,
    MorphologyMode mode,
    double cval) {
    const std::size_t ndim = shape.size();
    const std::size_t width = shape[ndim - 1];
    std::vector<std::size_t> strides;
    build_strides(shape, strides);
    const std::size_t total = shape[0] * strides[0];
    if (total == 0) {
        return;
    }

    MorphologyMode actual_mode = mode;
    double fill = cval;
    if (actual_mode == MorphologyMode::ignore) {
        actual_mode = erode ? MorphologyMode::maximum : MorphologyMode::minimum;
    }
    if (actual_mode == MorphologyMode::maximum) {
        fill = std::numeric_limits<double>::infinity();
        actual_mode = MorphologyMode::constant;
    } else if (actual_mode == MorphologyMode::minimum) {
        fill = -std::numeric_limits<double>::infinity();
        actual_mode = MorphologyMode::constant;
    }

    const std::size_t num_rows = total / width;
    const std::size_t pts = weights.size();

    // Compute x bounds for interior fast path
    std::ptrdiff_t min_dx = 0;
    std::ptrdiff_t max_dx = 0;
    for (std::size_t k = 0; k < pts; ++k) {
        const std::ptrdiff_t dx = erode ? flat_offsets[k * ndim + (ndim - 1)]
                                        : -flat_offsets[k * ndim + (ndim - 1)];
        min_dx = std::min(min_dx, dx);
        max_dx = std::max(max_dx, dx);
    }
    const std::size_t left = std::min(width, static_cast<std::size_t>(std::max<std::ptrdiff_t>(0, -min_dx)));
    const std::size_t right = (max_dx > static_cast<std::ptrdiff_t>(width))
        ? 0
        : std::min(width, static_cast<std::size_t>(std::max<std::ptrdiff_t>(0, static_cast<std::ptrdiff_t>(width) - max_dx)));

    const int workers = detail::active_workers(total * std::min<std::size_t>(pts, 16));
    detail::partition(num_rows, workers, [&](std::size_t r_begin, std::size_t r_end, std::size_t) {
        std::vector<std::size_t> coords(ndim, 0);
        std::vector<const T*> row_ptrs(pts, nullptr);
        std::vector<std::ptrdiff_t> dx_list(pts, 0);
        for (std::size_t k = 0; k < pts; ++k) {
            dx_list[k] = erode ? flat_offsets[k * ndim + (ndim - 1)]
                               : -flat_offsets[k * ndim + (ndim - 1)];
        }

        for (std::size_t row = r_begin; row < r_end; ++row) {
            if (ndim > 2) {
                std::size_t rem = row * width;
                for (std::size_t d = 0; d + 1 < ndim; ++d) {
                    coords[d] = rem / strides[d];
                    rem %= strides[d];
                }
            } else if (ndim == 2) {
                coords[0] = row;
            }

            for (std::size_t k = 0; k < pts; ++k) {
                std::size_t base = 0;
                bool valid = true;
                for (std::size_t d = 0; d + 1 < ndim; ++d) {
                    const std::ptrdiff_t delta = erode ? flat_offsets[k * ndim + d]
                                                       : -flat_offsets[k * ndim + d];
                    const auto mapped = detail::map_border_index(
                        static_cast<std::ptrdiff_t>(coords[d]) + delta,
                        shape[d], actual_mode);
                    if (mapped < 0) {
                        valid = false;
                        break;
                    }
                    base += static_cast<std::size_t>(mapped) * strides[d];
                }
                row_ptrs[k] = valid ? (src + base) : nullptr;
            }

            T* out_row = dst + row * width;

            const auto eval_border = [&](std::size_t x) {
                double best = 0.0;
                for (std::size_t k = 0; k < pts; ++k) {
                    double base_v = fill;
                    if (row_ptrs[k] != nullptr) {
                        const auto mx = detail::map_border_index(
                            static_cast<std::ptrdiff_t>(x) + dx_list[k],
                            width, actual_mode);
                        if (mx >= 0) {
                            base_v = static_cast<double>(row_ptrs[k][mx]);
                        }
                    }
                    const double v = erode ? (base_v - weights[k]) : (base_v + weights[k]);
                    if (k == 0 || (erode ? v < best : v > best)) {
                        best = v;
                    }
                }
                if constexpr (IsBool) {
                    out_row[x] = static_cast<T>(best != 0.0 ? 1 : 0);
                } else {
                    out_row[x] = detail::morphology_cast<T>(best);
                }
            };

            if (left >= right) {
                for (std::size_t x = 0; x < width; ++x) {
                    eval_border(x);
                }
                continue;
            }

            for (std::size_t x = 0; x < left; ++x) {
                eval_border(x);
            }

            // Interior columns: dx is guaranteed in-bounds [0, width)
            for (std::size_t x = left; x < right; ++x) {
                double best = 0.0;
                for (std::size_t k = 0; k < pts; ++k) {
                    const double base_v = (row_ptrs[k] != nullptr)
                        ? static_cast<double>(row_ptrs[k][static_cast<std::ptrdiff_t>(x) + dx_list[k]])
                        : fill;
                    const double v = erode ? (base_v - weights[k]) : (base_v + weights[k]);
                    if (k == 0 || (erode ? v < best : v > best)) {
                        best = v;
                    }
                }
                if constexpr (IsBool) {
                    out_row[x] = static_cast<T>(best != 0.0 ? 1 : 0);
                } else {
                    out_row[x] = detail::morphology_cast<T>(best);
                }
            }

            for (std::size_t x = right; x < width; ++x) {
                eval_border(x);
            }
        }
    });
}

} // namespace

ChordPlan decompose_footprint_chords(
    const std::uint8_t* footprint,
    const std::vector<std::size_t>& fp_shape,
    bool binary_origin) {
    if (fp_shape.empty()) {
        throw std::invalid_argument("footprint must have at least 1 dimension");
    }
    const std::size_t ndim = fp_shape.size();
    std::size_t total = 1;
    for (std::size_t d = 0; d < ndim; ++d) {
        if (fp_shape[d] == 0) {
            throw std::invalid_argument("All-zero footprint is not supported.");
        }
        if (total > std::numeric_limits<std::size_t>::max() / fp_shape[d]) {
            throw std::overflow_error("footprint shape overflows");
        }
        total *= fp_shape[d];
    }
    if (!footprint) {
        throw std::invalid_argument("footprint pointer must be nonnull");
    }

    std::vector<std::size_t> center(ndim);
    for (std::size_t d = 0; d < ndim; ++d) {
        center[d] = binary_origin ? (fp_shape[d] / 2) : ((fp_shape[d] - 1) / 2);
    }

    const std::size_t width = fp_shape[ndim - 1];
    const std::size_t num_slices = total / width;

    ChordPlan plan;
    plan.ndim = ndim;
    plan.min_x = std::numeric_limits<std::ptrdiff_t>::max();
    plan.max_x = std::numeric_limits<std::ptrdiff_t>::min();

    std::vector<std::size_t> slice_pos(ndim > 1 ? ndim - 1 : 0, 0);
    std::size_t active_slices = 0;

    for (std::size_t s = 0; s < num_slices; ++s) {
        const std::uint8_t* row = footprint + s * width;
        bool slice_added = false;
        std::size_t current_slice_idx = 0;

        std::size_t x = 0;
        while (x < width) {
            if (row[x] == 0) {
                ++x;
                continue;
            }
            const std::size_t run_start = x;
            while (x < width && row[x] != 0) {
                ++x;
            }
            const std::size_t run_len = x - run_start;
            if (!slice_added) {
                current_slice_idx = active_slices++;
                for (std::size_t d = 0; d + 1 < ndim; ++d) {
                    plan.slice_offsets.push_back(
                        static_cast<std::ptrdiff_t>(slice_pos[d]) -
                        static_cast<std::ptrdiff_t>(center[d]));
                }
                slice_added = true;
            }
            const std::ptrdiff_t x_off =
                static_cast<std::ptrdiff_t>(run_start) -
                static_cast<std::ptrdiff_t>(center[ndim - 1]);
            plan.chords.push_back({x_off, run_len, current_slice_idx});
            plan.min_x = std::min(plan.min_x, x_off);
            plan.max_x = std::max(plan.max_x, x_off + static_cast<std::ptrdiff_t>(run_len) - 1);
            plan.max_length = std::max(plan.max_length, run_len);
        }

        for (std::size_t d = ndim - 1; d-- > 0;) {
            if (++slice_pos[d] < fp_shape[d]) {
                break;
            }
            slice_pos[d] = 0;
        }
    }

    if (plan.chords.empty()) {
        throw std::invalid_argument("All-zero footprint is not supported.");
    }
    return plan;
}

void chord_morphology_into(
    const void* input,
    void* output,
    PixelType dtype,
    const std::vector<std::size_t>& shape,
    const std::uint8_t* footprint,
    const std::vector<std::size_t>& fp_shape,
    bool erode,
    MorphologyMode mode,
    double cval) {
    if (shape.empty()) {
        throw std::invalid_argument("morphology requires a non-scalar image");
    }
    if (fp_shape.size() != shape.size()) {
        throw std::invalid_argument("footprint and image must have the same rank");
    }

    const ChordPlan plan = decompose_footprint_chords(footprint, fp_shape, false);

    std::size_t n = 1;
    const std::size_t elem_size = pixel_size(dtype);
    const std::size_t limit = std::size_t(std::numeric_limits<std::ptrdiff_t>::max()) / 8;
    for (std::size_t sz : shape) {
        if (sz > limit || (sz > 0 && n > limit / sz)) {
            throw std::overflow_error("image shape overflows");
        }
        n *= sz;
    }
    if (n == 0) {
        return;
    }
    if (!input || !output) {
        throw std::invalid_argument("input and output must be nonnull");
    }

    const std::size_t bytes = n * elem_size;
    const auto src_addr = reinterpret_cast<std::uintptr_t>(input);
    const auto dst_addr = reinterpret_cast<std::uintptr_t>(output);
    const bool overlap = (src_addr <= dst_addr ? dst_addr - src_addr : src_addr - dst_addr) < bytes;
    std::unique_ptr<std::uint64_t[]> copy_buf;
    if (overlap) {
        copy_buf.reset(new std::uint64_t[(bytes + sizeof(std::uint64_t) - 1) / sizeof(std::uint64_t)]);
        std::memcpy(copy_buf.get(), input, bytes);
        input = copy_buf.get();
    }

    switch (dtype) {
        case PixelType::boolean: {
            std::vector<std::uint8_t> norm(n);
            const auto* raw = static_cast<const std::uint8_t*>(input);
            for (std::size_t i = 0; i < n; ++i) {
                norm[i] = raw[i] ? 1 : 0;
            }
            chord_morphology_typed<std::uint8_t, true>(
                norm.data(),
                static_cast<std::uint8_t*>(output),
                shape, plan, erode, mode, cval);
            return;
        }
        case PixelType::uint8:
            chord_morphology_typed(static_cast<const std::uint8_t*>(input), static_cast<std::uint8_t*>(output), shape, plan, erode, mode, cval);
            return;
        case PixelType::int8:
            chord_morphology_typed(static_cast<const std::int8_t*>(input), static_cast<std::int8_t*>(output), shape, plan, erode, mode, cval);
            return;
        case PixelType::uint16:
            chord_morphology_typed(static_cast<const std::uint16_t*>(input), static_cast<std::uint16_t*>(output), shape, plan, erode, mode, cval);
            return;
        case PixelType::int16:
            chord_morphology_typed(static_cast<const std::int16_t*>(input), static_cast<std::int16_t*>(output), shape, plan, erode, mode, cval);
            return;
        case PixelType::uint32:
            chord_morphology_typed(static_cast<const std::uint32_t*>(input), static_cast<std::uint32_t*>(output), shape, plan, erode, mode, cval);
            return;
        case PixelType::int32:
            chord_morphology_typed(static_cast<const std::int32_t*>(input), static_cast<std::int32_t*>(output), shape, plan, erode, mode, cval);
            return;
        case PixelType::uint64:
            chord_morphology_typed(static_cast<const std::uint64_t*>(input), static_cast<std::uint64_t*>(output), shape, plan, erode, mode, cval);
            return;
        case PixelType::int64:
            chord_morphology_typed(static_cast<const std::int64_t*>(input), static_cast<std::int64_t*>(output), shape, plan, erode, mode, cval);
            return;
        case PixelType::float32:
            chord_morphology_typed(static_cast<const float*>(input), static_cast<float*>(output), shape, plan, erode, mode, cval);
            return;
        case PixelType::float64:
            chord_morphology_typed(static_cast<const double*>(input), static_cast<double*>(output), shape, plan, erode, mode, cval);
            return;
    }
    throw std::invalid_argument("unsupported morphology dtype");
}

void hit_or_miss_into(
    const std::uint8_t* input,
    std::uint8_t* output,
    const std::vector<std::size_t>& shape,
    const std::uint8_t* s1,
    const std::vector<std::size_t>& s1_shape,
    const std::uint8_t* s2,
    const std::vector<std::size_t>& s2_shape) {
    if (shape.empty()) {
        throw std::invalid_argument("hit_or_miss requires a non-scalar image");
    }
    const std::size_t ndim = shape.size();
    if (s1_shape.size() != ndim) {
        throw std::invalid_argument("structure1 and image must have the same rank");
    }

    std::size_t n = 1;
    for (std::size_t sz : shape) {
        if (sz > std::numeric_limits<std::size_t>::max() / std::max<std::size_t>(1, n)) {
            throw std::overflow_error("image shape overflows");
        }
        n *= sz;
    }

    std::size_t s1_n = 1;
    for (std::size_t sz : s1_shape) {
        if (sz == 0) {
            s1_n = 0;
            break;
        }
        s1_n *= sz;
    }
    if (s1_n > 0 && !s1) {
        throw std::invalid_argument("structure1 pointer must be nonnull");
    }

    std::vector<std::uint8_t> s2_complement;
    std::vector<std::size_t> s2_actual_shape;
    const std::uint8_t* s2_ptr = s2;
    if (!s2) {
        s2_actual_shape = s1_shape;
        s2_complement.resize(s1_n);
        for (std::size_t i = 0; i < s1_n; ++i) {
            s2_complement[i] = (s1[i] == 0) ? 1 : 0;
        }
        s2_ptr = s2_complement.data();
    } else {
        if (s2_shape.size() != ndim) {
            throw std::invalid_argument("structure2 and image must have the same rank");
        }
        s2_actual_shape = s2_shape;
    }

    if (n == 0) {
        return;
    }
    if (!input || !output) {
        throw std::invalid_argument("input and output must be nonnull");
    }

    // Helper to check if a structure has any nonzero entries
    auto has_nonzero = [](const std::uint8_t* p, const std::vector<std::size_t>& sh) -> bool {
        std::size_t cnt = 1;
        for (std::size_t v : sh) cnt *= v;
        for (std::size_t i = 0; i < cnt; ++i) {
            if (p[i] != 0) return true;
        }
        return false;
    };

    const bool s1_active = (s1_n > 0) && has_nonzero(s1, s1_shape);
    std::size_t s2_n = 1;
    for (std::size_t v : s2_actual_shape) s2_n *= v;
    const bool s2_active = (s2_n > 0) && has_nonzero(s2_ptr, s2_actual_shape);

    if (!s1_active && !s2_active) {
        std::fill_n(output, n, std::uint8_t{1});
        return;
    }

    // Check overlap of active offsets between s1 and s2
    if (s1_active && s2_active) {
        auto extract_offsets = [&](const std::uint8_t* p, const std::vector<std::size_t>& sh) {
            std::size_t cnt = 1;
            for (std::size_t v : sh) cnt *= v;
            std::vector<std::vector<std::ptrdiff_t>> coords;
            std::vector<std::size_t> pos(ndim, 0);
            for (std::size_t i = 0; i < cnt; ++i) {
                if (p[i] != 0) {
                    std::vector<std::ptrdiff_t> off(ndim);
                    for (std::size_t d = 0; d < ndim; ++d) {
                        off[d] = static_cast<std::ptrdiff_t>(pos[d]) - static_cast<std::ptrdiff_t>(sh[d] / 2);
                    }
                    coords.push_back(std::move(off));
                }
                for (std::size_t d = ndim; d-- > 0;) {
                    if (++pos[d] < sh[d]) break;
                    pos[d] = 0;
                }
            }
            return coords;
        };
        auto off1 = extract_offsets(s1, s1_shape);
        auto off2 = extract_offsets(s2_ptr, s2_actual_shape);
        std::sort(off2.begin(), off2.end());
        for (const auto& o : off1) {
            if (std::binary_search(off2.begin(), off2.end(), o)) {
                std::fill_n(output, n, std::uint8_t{0});
                return;
            }
        }
    }

    std::vector<std::uint8_t> norm_in(n);
    for (std::size_t i = 0; i < n; ++i) {
        norm_in[i] = input[i] ? 1 : 0;
    }

    if (!s2_active) {
        const ChordPlan p1 = decompose_footprint_chords(s1, s1_shape, true);
        chord_morphology_typed<std::uint8_t, true>(
            norm_in.data(), output,
            shape, p1, true, MorphologyMode::constant, 0.0);
        return;
    }

    std::vector<std::uint8_t> inv_in(n);
    for (std::size_t i = 0; i < n; ++i) {
        inv_in[i] = norm_in[i] ? 0 : 1;
    }

    if (!s1_active) {
        const ChordPlan p2 = decompose_footprint_chords(s2_ptr, s2_actual_shape, true);
        chord_morphology_typed<std::uint8_t, true>(
            inv_in.data(), output,
            shape, p2, true, MorphologyMode::constant, 1.0);
        return;
    }

    std::vector<std::uint8_t> hit(n);
    std::vector<std::uint8_t> miss(n);
    const ChordPlan p1 = decompose_footprint_chords(s1, s1_shape, true);
    const ChordPlan p2 = decompose_footprint_chords(s2_ptr, s2_actual_shape, true);
    chord_morphology_typed<std::uint8_t, true>(
        norm_in.data(), hit.data(),
        shape, p1, true, MorphologyMode::constant, 0.0);
    chord_morphology_typed<std::uint8_t, true>(
        inv_in.data(), miss.data(),
        shape, p2, true, MorphologyMode::constant, 1.0);

    for (std::size_t i = 0; i < n; ++i) {
        output[i] = (hit[i] && miss[i]) ? 1 : 0;
    }
}

void nonflat_morphology_into(
    const void* input,
    void* output,
    PixelType dtype,
    const std::vector<std::size_t>& shape,
    const double* structuring_element,
    const std::vector<std::size_t>& se_shape,
    bool erode,
    MorphologyMode mode,
    double cval) {
    if (shape.empty()) {
        throw std::invalid_argument("nonflat morphology requires a non-scalar image");
    }
    const std::size_t ndim = shape.size();
    if (se_shape.size() != ndim) {
        throw std::invalid_argument("structuring_element and image must have the same rank");
    }

    std::size_t se_n = 1;
    for (std::size_t sz : se_shape) {
        if (sz == 0) {
            throw std::invalid_argument("All-don't-care structuring_element is not supported.");
        }
        if (se_n > std::numeric_limits<std::size_t>::max() / sz) {
            throw std::overflow_error("structuring_element shape overflows");
        }
        se_n *= sz;
    }
    if (!structuring_element) {
        throw std::invalid_argument("structuring_element pointer must be nonnull");
    }

    std::vector<std::ptrdiff_t> flat_offsets;
    std::vector<double> weights;
    std::vector<std::size_t> pos(ndim, 0);
    for (std::size_t i = 0; i < se_n; ++i) {
        const double w = structuring_element[i];
        // -inf or NaN entries are don't-care
        if (!std::isnan(w) && w != -std::numeric_limits<double>::infinity()) {
            for (std::size_t d = 0; d < ndim; ++d) {
                flat_offsets.push_back(
                    static_cast<std::ptrdiff_t>(pos[d]) - static_cast<std::ptrdiff_t>(se_shape[d] / 2));
            }
            weights.push_back(w);
        }
        for (std::size_t d = ndim; d-- > 0;) {
            if (++pos[d] < se_shape[d]) break;
            pos[d] = 0;
        }
    }
    if (weights.empty()) {
        throw std::invalid_argument("All-don't-care structuring_element is not supported.");
    }

    std::size_t n = 1;
    const std::size_t elem_size = pixel_size(dtype);
    const std::size_t limit = std::size_t(std::numeric_limits<std::ptrdiff_t>::max()) / 8;
    for (std::size_t sz : shape) {
        if (sz > limit || (sz > 0 && n > limit / sz)) {
            throw std::overflow_error("image shape overflows");
        }
        n *= sz;
    }
    if (n == 0) {
        return;
    }
    if (!input || !output) {
        throw std::invalid_argument("input and output must be nonnull");
    }

    const std::size_t bytes = n * elem_size;
    const auto src_addr = reinterpret_cast<std::uintptr_t>(input);
    const auto dst_addr = reinterpret_cast<std::uintptr_t>(output);
    const bool overlap = (src_addr <= dst_addr ? dst_addr - src_addr : src_addr - dst_addr) < bytes;
    std::unique_ptr<std::uint64_t[]> copy_buf;
    if (overlap) {
        copy_buf.reset(new std::uint64_t[(bytes + sizeof(std::uint64_t) - 1) / sizeof(std::uint64_t)]);
        std::memcpy(copy_buf.get(), input, bytes);
        input = copy_buf.get();
    }

    switch (dtype) {
        case PixelType::boolean:
            nonflat_morphology_typed<std::uint8_t, true>(static_cast<const std::uint8_t*>(input), static_cast<std::uint8_t*>(output), shape, flat_offsets, weights, erode, mode, cval);
            return;
        case PixelType::uint8:
            nonflat_morphology_typed(static_cast<const std::uint8_t*>(input), static_cast<std::uint8_t*>(output), shape, flat_offsets, weights, erode, mode, cval);
            return;
        case PixelType::int8:
            nonflat_morphology_typed(static_cast<const std::int8_t*>(input), static_cast<std::int8_t*>(output), shape, flat_offsets, weights, erode, mode, cval);
            return;
        case PixelType::uint16:
            nonflat_morphology_typed(static_cast<const std::uint16_t*>(input), static_cast<std::uint16_t*>(output), shape, flat_offsets, weights, erode, mode, cval);
            return;
        case PixelType::int16:
            nonflat_morphology_typed(static_cast<const std::int16_t*>(input), static_cast<std::int16_t*>(output), shape, flat_offsets, weights, erode, mode, cval);
            return;
        case PixelType::uint32:
            nonflat_morphology_typed(static_cast<const std::uint32_t*>(input), static_cast<std::uint32_t*>(output), shape, flat_offsets, weights, erode, mode, cval);
            return;
        case PixelType::int32:
            nonflat_morphology_typed(static_cast<const std::int32_t*>(input), static_cast<std::int32_t*>(output), shape, flat_offsets, weights, erode, mode, cval);
            return;
        case PixelType::uint64:
            nonflat_morphology_typed(static_cast<const std::uint64_t*>(input), static_cast<std::uint64_t*>(output), shape, flat_offsets, weights, erode, mode, cval);
            return;
        case PixelType::int64:
            nonflat_morphology_typed(static_cast<const std::int64_t*>(input), static_cast<std::int64_t*>(output), shape, flat_offsets, weights, erode, mode, cval);
            return;
        case PixelType::float32:
            nonflat_morphology_typed(static_cast<const float*>(input), static_cast<float*>(output), shape, flat_offsets, weights, erode, mode, cval);
            return;
        case PixelType::float64:
            nonflat_morphology_typed(static_cast<const double*>(input), static_cast<double*>(output), shape, flat_offsets, weights, erode, mode, cval);
            return;
    }
    throw std::invalid_argument("unsupported morphology dtype");
}

} // namespace slimcv
