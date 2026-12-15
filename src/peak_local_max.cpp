#include "slimcv/peak_local_max.hpp"
#include "numpy_pairwise.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace slimcv {
namespace {

struct Box {
    int top, bottom, left, right;
    std::size_t area() const {
        return std::size_t(bottom - top) * std::size_t(right - left);
    }
};

struct Cell { int row, column; double key; };

std::size_t offset(int row, int column, int width) {
    return std::size_t(row) * std::size_t(width) + std::size_t(column);
}

int distance_power(int row, int column, PeakNorm norm) {
    row = std::abs(row);
    column = std::abs(column);
    switch (norm) {
        case PeakNorm::manhattan: return row + column;
        case PeakNorm::euclidean: return row * row + column * column;
        default: return (std::max)(row, column);
    }
}

std::vector<Cell> suppress(const std::vector<Cell>& ordered, const Box& box,
                          int radius, PeakNorm norm, double p, bool inclusive, std::size_t count) {
    if (ordered.empty() || !count)
        return {};
    if (!inclusive && radius == 1) {
        const auto size = static_cast<std::ptrdiff_t>((std::min)(count, ordered.size()));
        return {ordered.begin(), ordered.begin() + size};
    }

    const int limit = distance_power(radius, 0, norm) + (inclusive ? 1 : 0);
    const double powered_radius = norm == PeakNorm::minkowski ? std::pow(radius, p) : 0;
    const auto rejects = [=](int row, int column) {
        if (norm != PeakNorm::minkowski)
            return distance_power(row, column, norm) < limit;
        row = std::abs(row);
        // At large p a second nonzero term can round away at the boundary.
        if (row == radius || column == radius)
            return inclusive && (row == 0 || column == 0);
        const double distance = std::pow(row, p) + std::pow(column, p);
        return inclusive ? distance <= powered_radius : distance < powered_radius;
    };
    std::vector<int> reach(std::size_t(1 + 2 * radius));
    for (int row = -radius; row <= radius; ++row) {
        int column = radius;
        while (column >= 0 && !rejects(row, column))
            --column;
        reach[std::size_t(row + radius)] = column;
    }
    const int width = box.right - box.left;
    std::vector<std::uint8_t> blocked(box.area());
    std::vector<Cell> result;
    result.reserve((std::min)(count, ordered.size()));
    for (const auto cell : ordered) {
        if (blocked[offset(cell.row - box.top, cell.column - box.left, width)])
            continue;
        result.push_back(cell);
        if (result.size() == count)
            break;
        for (int row = (std::max)(box.top, cell.row - radius);
             row < (std::min)(box.bottom, cell.row + radius + 1); ++row) {
            const int extent = reach[std::size_t(row - cell.row + radius)];
            if (extent < 0)
                continue;
            const auto first = offset(row - box.top, (std::max)(0, cell.column - box.left - extent), width);
            const auto last = offset(row - box.top, (std::min)(width, cell.column - box.left + extent + 1), width);
            std::fill(blocked.data() + first, blocked.data() + last, std::uint8_t{1});
        }
    }
    return result;
}

template<class T>
double sort_intensity(T value) {
    if constexpr (std::is_same_v<T, std::uint8_t>)
        return static_cast<std::uint8_t>(-int(value));
    else
        return -value;
}

void sort_cells(std::vector<Cell>& cells,
                std::size_t count = (std::numeric_limits<std::size_t>::max)()) {
    const auto less = [](const Cell& a, const Cell& b) {
        if (a.key != b.key)
            return a.key < b.key;
        return a.row == b.row ? a.column < b.column : a.row < b.row;
    };
    if (count < cells.size()) {
        std::partial_sort(cells.begin(), cells.begin() + count, cells.end(), less);
        cells.resize(count);
    } else {
        std::sort(cells.begin(), cells.end(), less);
    }
}

template<class T>
bool is_interior_maximum_3x3(const T* center, std::ptrdiff_t width, T value) {
    const auto* above = center - width;
    const auto* below = center + width;
    return center[-1] <= value && center[1] <= value &&
           above[-1] <= value && above[0] <= value && above[1] <= value &&
           below[-1] <= value && below[0] <= value && below[1] <= value;
}

template<class Get, class T>
bool is_maximum(Get at, const Box& box, int radius, int row, int column, T value) {
    const int left = (std::max)(box.left, column - radius);
    const int right = (std::min)(box.right, column + radius + 1);
    for (int c = left; c < right; ++c)
        if (at(row, c) > value)
            return false;
    const int top = (std::max)(box.top, row - radius);
    const int bottom = (std::min)(box.bottom, row + radius + 1);
    for (int r = top; r < bottom; ++r) {
        if (r == row)
            continue;
        for (int c = left; c < right; ++c)
            if (at(r, c) > value)
                return false;
    }
    return true;
}

template<class Get, class T>
bool is_maximum_counted(Get at, const Box& box, int radius, int row, int column, T value,
                        std::size_t& neighbor_checks) {
    const int left = (std::max)(box.left, column - radius);
    const int right = (std::min)(box.right, column + radius + 1);
    for (int c = left; c < right; ++c) {
        if (c == column)
            continue;
        ++neighbor_checks;
        if (at(row, c) > value)
            return false;
    }
    const int top = (std::max)(box.top, row - radius);
    const int bottom = (std::min)(box.bottom, row + radius + 1);
    for (int r = top; r < bottom; ++r) {
        if (r == row)
            continue;
        for (int c = left; c < right; ++c) {
            ++neighbor_checks;
            if (at(r, c) > value)
                return false;
        }
    }
    return true;
}

template<class T>
void scan_unlabeled_van_herk(const T* image, int height, int width, const Box& inside,
                             int radius, double threshold, int start_r, int start_c,
                             std::vector<Cell>& cells) {
    const int win = 2 * radius + 1;
    const int in_width = inside.right - inside.left;
    const int padded_w = width + 2 * radius;
    const int padded_h = height + 2 * radius;
    const int b_start = (start_r / win) * win;
    if (b_start >= inside.bottom)
        return;

    std::vector<T> line(static_cast<std::size_t>(padded_w));
    std::vector<T> hpref(line.size()), hsuff(line.size());
    const auto horizontal_max_row = [&](int src_r, T* out) {
        for (int idx = 0; idx < padded_w; ++idx)
            line[idx] = image[offset(src_r, std::clamp(idx - radius, 0, width - 1), width)];

        for (int hb = 0; hb < padded_w; hb += win) {
            const int hlen = (std::min)(win, padded_w - hb);
            hpref[hb] = line[hb];
            for (int k = 1; k < hlen; ++k)
                hpref[hb + k] = (std::max)(hpref[hb + k - 1], line[hb + k]);
            hsuff[hb + hlen - 1] = line[hb + hlen - 1];
            for (int k = hlen - 2; k >= 0; --k)
                hsuff[hb + k] = (std::max)(hsuff[hb + k + 1], line[hb + k]);
        }

        // Padded windows start at c and end at c + win - 1.
        for (int c = inside.left; c < inside.right; ++c) {
            const T end_max = hpref[c + win - 1];
            out[c - inside.left] = c % win == 0 ? end_max : (std::max)(hsuff[c], end_max);
        }
    };

    const auto block_size = std::size_t(win) * std::size_t(in_width);
    std::vector<T> prev_suff(block_size), suff(block_size), pref(block_size);
    std::vector<T> prev_horiz(static_cast<std::size_t>(in_width));
    int last_src_r = -1;
    for (int b = b_start; b < padded_h; b += win) {
        if (b > b_start && b - win + 1 >= inside.bottom)
            break;
        const int blk_len = (std::min)(win, padded_h - b);
        for (int k = 0; k < blk_len; ++k) {
            const int src_r = std::clamp(b + k - radius, 0, height - 1);
            if (src_r != last_src_r) {
                horizontal_max_row(src_r, prev_horiz.data());
                last_src_r = src_r;
            }
            std::copy_n(prev_horiz.data(), in_width, suff.data() + std::size_t(k) * in_width);
        }

        std::copy_n(suff.data(), in_width, pref.data());
        for (int k = 1; k < blk_len; ++k) {
            const auto pos = std::size_t(k) * in_width;
            for (int j = 0; j < in_width; ++j)
                pref[pos + j] = (std::max)(pref[pos - in_width + j], suff[pos + j]);
        }
        for (int k = blk_len - 2; k >= 0; --k) {
            const auto pos = std::size_t(k) * in_width;
            for (int j = 0; j < in_width; ++j)
                suff[pos + j] = (std::max)(suff[pos + in_width + j], suff[pos + j]);
        }

        // Finish windows that started in the previous block before emitting row b.
        if (b > b_start) {
            for (int rem = 1; rem < win && rem - 1 < blk_len; ++rem) {
                const int r = b - win + rem;
                if (r >= inside.bottom)
                    break;
                if (r < start_r)
                    continue;
                const int c_begin = r == start_r ? start_c : inside.left;
                const T* sp = prev_suff.data() + std::size_t(rem) * in_width;
                const T* pp = pref.data() + std::size_t(rem - 1) * in_width;
                for (int c = c_begin; c < inside.right; ++c) {
                    const int j = c - inside.left;
                    const T value = image[offset(r, c, width)];
                    if (value > threshold && value >= (std::max)(sp[j], pp[j]))
                        cells.push_back({r, c, sort_intensity(value)});
                }
            }
        }

        if (blk_len == win && b >= start_r && b < inside.bottom) {
            const int c_begin = b == start_r ? start_c : inside.left;
            const T* pp = pref.data() + std::size_t(win - 1) * in_width;
            for (int c = c_begin; c < inside.right; ++c) {
                const T value = image[offset(b, c, width)];
                if (value > threshold && value >= pp[c - inside.left])
                    cells.push_back({b, c, sort_intensity(value)});
            }
        }
        std::swap(prev_suff, suff);
    }
}

struct LabelView {
    const std::int32_t* narrow;
    const std::int64_t* wide;

    std::int64_t operator[](std::size_t i) const { return narrow ? narrow[i] : wide[i]; }
};

constexpr auto unset = (std::numeric_limits<int>::max)();

std::vector<Box> label_boxes(LabelView labels, int width, const Box& inside) {
    std::vector<Box> boxes(1);
    for (int r = inside.top; r < inside.bottom; ++r) {
        for (int c = inside.left; c < inside.right; ++c) {
            const auto label = labels[offset(r, c, width)];
            if (label < 0 || label > 65535)
                throw std::overflow_error("unsupported peak label value");
            if (!label)
                continue;
            const auto index = static_cast<std::size_t>(label);
            if (index >= boxes.size())
                boxes.resize(index + 1, {unset, 0, unset, 0});
            auto& box = boxes[index];
            box = {(std::min)(box.top, r), (std::max)(box.bottom, r + 1),
                   (std::min)(box.left, c), (std::max)(box.right, c + 1)};
        }
    }
    return boxes;
}

template<class T, class Label>
bool scan_label(const T* image, const Label* labels, int width, const Box& box,
                std::size_t id, double threshold, int radius, std::vector<Cell>& cells) {
    const auto member = [=](int r, int c) {
        return labels[offset(r, c, width)] == static_cast<Label>(id);
    };
    const auto at = [=](int r, int c) {
        return member(r, c) ? image[offset(r, c, width)] : (std::numeric_limits<T>::lowest)();
    };
    bool trivial = true;
    for (int r = box.top; r < box.bottom; ++r) {
        for (int c = box.left; c < box.right; ++c) {
            const auto value = at(r, c);
            const bool above = value > threshold;
            if (!above && (!trivial || !member(r, c)))
                continue;
            if (box.area() == 1 || is_maximum(at, box, radius, r, c, value)) {
                if (above)
                    cells.push_back({r, c, sort_intensity(value)});
            } else if (trivial && member(r, c)) {
                trivial = false;
            }
        }
    }
    return trivial;
}

using LabelScanner = bool(*)(const void*, LabelView, int, const Box&, std::size_t, double, int,
                             std::vector<Cell>&);

template<class T>
bool scan_label_type(const void* input, LabelView labels, int width, const Box& box,
                     std::size_t id, double threshold, int radius, std::vector<Cell>& cells) {
    const auto* image = static_cast<const T*>(input);
    if (labels.narrow)
        return scan_label(image, labels.narrow, width, box, id, threshold, radius, cells);
    return scan_label(image, labels.wide, width, box, id, threshold, radius, cells);
}

std::vector<Cell> detect_labeled(const void* image, PeakLabels view, int width, const Box& inside,
                                double threshold, const LocalPeakOptions& options, LabelScanner scan) {
    const auto* narrow = std::get_if<const std::int32_t*>(&view);
    const LabelView labels = narrow ? LabelView{*narrow, nullptr}
                                   : LabelView{nullptr, std::get<const std::int64_t*>(view)};
    if (!labels.narrow && !labels.wide)
        throw std::invalid_argument("null peak labels");
    const auto boxes = label_boxes(labels, width, inside);
    std::size_t work_left = 8 * inside.area() + 65536;
    const auto norm = options.suppress_connected ? PeakNorm::chebyshev : options.norm;
    std::vector<Cell> merged;
    for (std::size_t id = 1; id < boxes.size(); ++id) {
        const auto& box = boxes[id];
        if (box.top == unset)
            continue;
        if (box.area() > work_left)
            throw std::overflow_error("overlapping peak label bounds exceed native work budget");
        work_left -= box.area();
        std::vector<Cell> cells;
        const bool trivial = scan(image, labels, width, box, id, threshold, options.min_distance, cells);
        if (trivial && box.area() > 1) {
            const auto member = [&](int r, int c) {
                return labels[offset(r, c, width)] == static_cast<std::int64_t>(id);
            };
            // binary_opening with SciPy's default four-connected cross.
            const auto eroded = [&](int r, int c) {
                return r > box.top && r + 1 < box.bottom && c > box.left && c + 1 < box.right &&
                    member(r, c) && member(r - 1, c) && member(r + 1, c) &&
                    member(r, c - 1) && member(r, c + 1);
            };
            cells.erase(std::remove_if(cells.begin(), cells.end(), [&](Cell cell) {
                const int r = cell.row, c = cell.column;
                return !member(r, c) || eroded(r, c) || eroded(r - 1, c) ||
                    eroded(r + 1, c) || eroded(r, c - 1) || eroded(r, c + 1);
            }), cells.end());
        }
        sort_cells(cells);
        const auto kept = suppress(cells, box, options.min_distance, norm, options.minkowski_p, false,
                                   options.max_peaks_per_label);
        merged.insert(merged.end(), kept.begin(), kept.end());
    }
    return merged;
}

template<class T>
std::pair<T, T> intensity_range(const T* image, std::size_t size) {
    T low = image[0], high = image[0];
    for (std::size_t i = 0; i < size; ++i) {
        const T value = image[i];
        if constexpr (std::is_floating_point_v<T>) {
            if (!std::isfinite(value))
                throw std::overflow_error("nonfinite peak image");
        }
        low = (std::min)(value, low);
        high = (std::max)(value, high);
    }
    return {low, high};
}

template<class T>
double peak_threshold(T low, T high, const LocalPeakOptions& options) {
    const double absolute = options.threshold_abs.value_or(low);
    if (!options.threshold_rel)
        return std::is_same_v<T, float> ? double(static_cast<float>(absolute)) : absolute;
    const double relative = *options.threshold_rel;
    double product;
    if constexpr (std::is_same_v<T, float>) {
        if (options.wide_relative_product)
            product = relative * high;
        else
            product = static_cast<float>(relative) * high;
        if (std::isfinite(product))
            return static_cast<float>((std::max)(absolute, product));
    } else {
        product = relative * high;
        if (std::isfinite(product))
            return (std::max)(absolute, product);
    }
    throw std::overflow_error("nonfinite relative peak threshold");
}

void check_extent(int height, int width) {
    if (height <= 0 || width <= 0 || height > 65536 || width > 65536 ||
        std::size_t(height) * std::size_t(width) > 16777216)
        throw std::invalid_argument("unsupported peak image extent");
}

// Two-by-two partial-pivot LU, with the single-precision normal equations
// promoted to double as in np.linalg.solve.
template<class T>
bool solve(T aa, T bb, T cc, T yy, T xx, std::array<T, 2>& estimate) {
    double a = aa, b = bb, c = bb, d = cc, y = yy, x = xx;
    if (std::abs(c) > std::abs(a)) {
        std::swap(a, c);
        std::swap(b, d);
        std::swap(y, x);
    }
    if (a == 0)
        return false;
    c /= a;
    d -= c * b;
    if (d == 0)
        return false;
    x = (x - c * y) / d;
    y = (y - b * x) / a;
    estimate = {static_cast<T>(y), static_cast<T>(x)};
    return true;
}

template<class T>
struct CornerSample {
    T xx, xy, yy;
    int row, column;
};

template<class T>
std::array<T, 2> refine(const std::vector<CornerSample<T>>& samples, double critical_dot,
                         double critical_edge) {
    using Sample = CornerSample<T>;
    auto total = [&](auto member) {
        return detail::pairwise_sum<T>(samples.size(), [&](std::size_t i) { return samples[i].*member; });
    };
    auto moment = [&](auto member, auto coordinate) {
        return detail::pairwise_sum<double>(samples.size(), [&](std::size_t i) {
            return double(samples[i].*member) * (samples[i].*coordinate);
        });
    };
    const auto xx = total(&Sample::xx), xy = total(&Sample::xy), yy = total(&Sample::yy);
    const auto xx_y = moment(&Sample::xx, &Sample::row), xx_x = moment(&Sample::xx, &Sample::column);
    const auto xy_y = moment(&Sample::xy, &Sample::row), xy_x = moment(&Sample::xy, &Sample::column);
    const auto yy_y = moment(&Sample::yy, &Sample::row), yy_x = moment(&Sample::yy, &Sample::column);
    const auto nan = (std::numeric_limits<T>::quiet_NaN)();
    std::array<T, 2> dot{}, edge{};
    if (!solve(xx, -xy, yy, T(xx_y - xy_x), T(yy_x - xy_y), dot) ||
        !solve(yy, xy, xx, T(yy_y + xy_x), T(xx_x + xy_y), edge))
        return {nan, nan};

    const double var_dot = detail::pairwise_sum<double>(samples.size(), [&](std::size_t i) {
        const auto& [gx, gxy, gy, y, x] = samples[i];
        const double ry = y - double(dot[0]), rx = x - double(dot[1]);
        return gx * (ry * ry) - (T(2) * gxy) * (rx * ry) + gy * (rx * rx);
    });
    const double var_edge = detail::pairwise_sum<double>(samples.size(), [&](std::size_t i) {
        const auto& [gx, gxy, gy, y, x] = samples[i];
        const double ry = y - double(edge[0]), rx = x - double(edge[1]);
        return gy * (ry * ry) + (T(2) * gxy) * (rx * ry) + gx * (rx * rx);
    });
    constexpr auto epsilon = (std::numeric_limits<double>::epsilon)();
    if (var_dot < epsilon && var_edge < epsilon)
        return {nan, nan};
    const double ratio = var_dot == 0 ? (std::numeric_limits<double>::infinity)() : var_edge / var_dot;
    return ratio > critical_dot ? dot : ratio < critical_edge ? edge : std::array<T, 2>{nan, nan};
}

void validate_local_peak(const void* image, int height, int width, const LocalPeakOptions& options) {
    check_extent(height, width);
    const int radius = options.min_distance;
    if (!image || radius < 1 || radius > 8 || options.border[0] < 0 || options.border[1] < 0 ||
        (options.norm == PeakNorm::minkowski && !(options.minkowski_p >= 1 && options.minkowski_p <= 32)) ||
        (options.threshold_abs && !std::isfinite(*options.threshold_abs)) ||
        (options.threshold_rel && !std::isfinite(*options.threshold_rel)))
        throw std::invalid_argument("invalid local peak parameters");
}

void order_unlabeled(std::vector<Cell>& cells, const Box& inside, const LocalPeakOptions& options) {
    const auto radius = options.min_distance;
    if (radius == 1) {
        sort_cells(cells, options.suppress_connected ? cells.size() : options.max_peaks);
    } else {
        sort_cells(cells);
        cells = suppress(cells, inside, radius, options.suppress_connected ? PeakNorm::chebyshev : options.norm,
                         options.minkowski_p, false, options.suppress_connected ? cells.size() : options.max_peaks);
    }
}

void order_merged(std::vector<Cell>& cells, const Box& inside, const LocalPeakOptions& options) {
    sort_cells(cells);
    cells.erase(std::unique(cells.begin(), cells.end(), [](Cell a, Cell b) {
        return a.row == b.row && a.column == b.column;
    }), cells.end());
    cells = suppress(cells, inside, options.min_distance, options.norm, options.minkowski_p, false, options.max_peaks);
}

std::vector<PeakCoordinate> pack_peaks(std::vector<Cell>& cells, const Box& inside, const LocalPeakOptions& options) {
    if (options.suppress_connected) {
        // The original tree rejects subsequent indices including duplicates.
        cells = suppress(cells, inside, options.min_distance, options.norm, options.minkowski_p, true, options.max_peaks);
    }
    std::vector<PeakCoordinate> result;
    result.reserve(cells.size());
    for (auto cell : cells)
        result.push_back({cell.row, cell.column});
    return result;
}

void validate_corner(const void* image, int height, int width, const PeakCoordinate* corners,
                     std::size_t count, int window_size, double critical_dot, double critical_edge, const void* output) {
    check_extent(height, width);
    if (!image || (count && (!corners || !output)) || window_size < 3 || window_size > 31 ||
        !std::isfinite(critical_dot) || !std::isfinite(critical_edge) || critical_dot < critical_edge)
        throw std::invalid_argument("invalid corner refinement parameters");
}

}  // namespace

template<class T>
std::vector<PeakCoordinate> peak_local_max(const T* image, int height, int width,
                                         const LocalPeakOptions& options, PeakLabels labels) {
    validate_local_peak(image, height, width, options);
    const int radius = options.min_distance;
    const Box full{0, height, 0, width};
    const auto [low, high] = intensity_range(image, full.area());
    const double threshold = peak_threshold(low, high, options);
    const Box inside{options.border[0], height - options.border[0], options.border[1], width - options.border[1]};
    if (inside.top >= inside.bottom || inside.left >= inside.right || !options.max_peaks)
        return {};
    const auto at = [=](int r, int c) { return image[offset(r, c, width)]; };
    std::vector<Cell> cells;
    if (std::holds_alternative<std::monostate>(labels)) {
        if ((low == high && full.area() > 1) || high <= threshold)
            return {};
        const int win = 2 * radius + 1;
        const int in_height = inside.bottom - inside.top;
        const bool van_herk_eligible = radius >= 2 && in_height > win;
        const std::size_t check_budget = std::size_t(4) * full.area();
        std::size_t neighbor_checks = 0;
        bool switched = false;
        for (int r = inside.top; r < inside.bottom && !switched; ++r) {
            for (int c = inside.left; c < inside.right; ++c) {
                const auto value = at(r, c);
                if (value <= threshold)
                    continue;
                const bool interior = radius == 1 && r > 0 && r + 1 < height && c > 0 && c + 1 < width;
                if (van_herk_eligible && neighbor_checks >= check_budget && inside.bottom - r >= 4 * win) {
                    scan_unlabeled_van_herk(image, height, width, inside, radius, threshold, r, c, cells);
                    switched = true;
                    break;
                }
                const bool maximum = interior
                    ? is_interior_maximum_3x3(image + offset(r, c, width), width, value)
                    : van_herk_eligible ? is_maximum_counted(at, full, radius, r, c, value, neighbor_checks)
                                        : is_maximum(at, full, radius, r, c, value);
                if (maximum)
                    cells.push_back({r, c, sort_intensity(value)});
            }
        }
        order_unlabeled(cells, inside, options);
    } else {
        cells = detect_labeled(image, labels, width, inside, threshold, options, scan_label_type<T>);
        if (!options.suppress_connected && cells.size() > options.max_peaks) {
            // Global ordering uses image values, including cells from holes in a label box.
            for (auto& cell : cells)
                cell.key = sort_intensity(at(cell.row, cell.column));
            order_merged(cells, inside, options);
        }
    }
    return pack_peaks(cells, inside, options);
}

template<class Input, class T>
void corner_subpix_into(const Input* image, int height, int width, const PeakCoordinate* corners,
    std::size_t count, int window_size, double critical_dot, double critical_edge, T* output) {
    validate_corner(image, height, width, corners, count, window_size, critical_dot, critical_edge, output);
    if (!count)
        return;
    const auto [low, high] = intensity_range(image, std::size_t(height) * std::size_t(width));
    if (low < -1.0e10 || high > 1.0e10)
        throw std::overflow_error("corner image intensity outside native range");
    const int extent = (window_size - 1) / 2;
    const auto at = [=](int r, int c) {
        return r < 0 || r >= height || c < 0 || c >= width ? T(0) : T(image[offset(r, c, width)]);
    };
    std::vector<CornerSample<T>> samples;
    const auto side = std::size_t(2 * extent + 1);
    samples.reserve(side * side);
    for (std::size_t i = 0; i < count; ++i) {
        const auto [row, column] = corners[i];
        if (row < 1 || row >= height - 1 || column < 1 || column >= width - 1)
            throw std::overflow_error("non-interior corner requires original slicing semantics");
        samples.clear();
        for (int y = -extent; y <= extent; ++y) {
            for (int x = -extent; x <= extent; ++x) {
                const int r = int(row) + y, c = int(column) + x;
                const auto dx = [&](int q) { return T(double(at(q, c + 1)) - at(q, c - 1)); };
                const auto dy = [&](int q) { return T(double(at(r + 1, q)) - at(r - 1, q)); };
                const T gx = T(2.0 * dx(r) + (double(dx(r - 1)) + dx(r + 1)));
                const T gy = T(2.0 * dy(c) + (double(dy(c - 1)) + dy(c + 1)));
                samples.push_back({gx * gx, gx * gy, gy * gy, y, x});
            }
        }
        const auto result = refine(samples, critical_dot, critical_edge);
        output[2 * i] = T(double(row + extent) + double(result[0])) - T(extent);
        output[2 * i + 1] = T(double(column + extent) + double(result[1])) - T(extent);
    }
}

template std::vector<PeakCoordinate> peak_local_max(const float*, int, int, const LocalPeakOptions&, PeakLabels);
template std::vector<PeakCoordinate> peak_local_max(const double*, int, int, const LocalPeakOptions&, PeakLabels);
template std::vector<PeakCoordinate> peak_local_max(const std::uint8_t*, int, int, const LocalPeakOptions&, PeakLabels);

template void corner_subpix_into(const float*, int, int, const PeakCoordinate*, std::size_t, int, double, double, float*);
template void corner_subpix_into(const double*, int, int, const PeakCoordinate*, std::size_t, int, double, double, double*);
template void corner_subpix_into(const std::uint8_t*, int, int, const PeakCoordinate*, std::size_t, int, double, double, double*);

}  // namespace slimcv
