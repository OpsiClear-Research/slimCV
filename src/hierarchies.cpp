#include "slimcv/hierarchies.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace slimcv {
namespace {

std::size_t checked_numel(std::span<const std::size_t> shape, const char* caller) {
    if (shape.empty() || shape.size() > 4) {
        throw std::invalid_argument(std::string(caller) + " requires rank in 1..4");
    }
    std::size_t n = 1;
    for (std::size_t d : shape) {
        if (d == 0 || d > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
            throw std::invalid_argument(std::string(caller) + " requires positive int32 dimensions");
        }
        if (n > std::numeric_limits<std::size_t>::max() / d) {
            throw std::overflow_error(std::string(caller) + " element count overflows");
        }
        n *= d;
    }
    return n;
}

template <class T>
T invert_order_value(T v) noexcept {
    if constexpr (std::is_floating_point_v<T>) {
        return -v;
    } else {
        using U = std::make_unsigned_t<T>;
        return static_cast<T>(static_cast<U>(~static_cast<U>(v)));
    }
}

template <class T>
void fill_inverted_and_double(
    const T* src,
    std::size_t n,
    T* inv_out,
    double* dbl_out,
    bool invert_dbl) {
    for (std::size_t i = 0; i < n; ++i) {
        const T v = src[i];
        if constexpr (std::is_floating_point_v<T>) {
            if (!std::isfinite(v)) {
                throw std::invalid_argument("component tree input must be finite");
            }
        }
        if (inv_out) {
            inv_out[i] = invert_order_value(v);
        }
        if (dbl_out) {
            dbl_out[i] = invert_dbl ? static_cast<double>(invert_order_value(v)) : static_cast<double>(v);
        }
    }
}

std::vector<std::uint8_t> build_inverted_buffer(
    const void* data,
    MaxTreeType type,
    std::size_t n,
    std::vector<double>* dbl_out) {
    std::vector<std::uint8_t> buf;
    if (dbl_out) {
        dbl_out->resize(n);
    }
    double* dptr = dbl_out ? dbl_out->data() : nullptr;

    switch (type) {
#define INV_CASE(code, T)                                                                 \
    case MaxTreeType::code: {                                                             \
        buf.resize(n * sizeof(T));                                                        \
        fill_inverted_and_double(static_cast<const T*>(data), n,                          \
                                 reinterpret_cast<T*>(buf.data()), dptr, true);           \
        break;                                                                            \
    }
        INV_CASE(u8, std::uint8_t)
        INV_CASE(u16, std::uint16_t)
        INV_CASE(u32, std::uint32_t)
        INV_CASE(u64, std::uint64_t)
        INV_CASE(i8, std::int8_t)
        INV_CASE(i16, std::int16_t)
        INV_CASE(i32, std::int32_t)
        INV_CASE(i64, std::int64_t)
        INV_CASE(f32, float)
        INV_CASE(f64, double)
#undef INV_CASE
        default:
            throw std::invalid_argument("unsupported MaxTreeType");
    }
    return buf;
}

void extract_double_values(
    const void* data,
    MaxTreeType type,
    std::size_t n,
    std::vector<double>& dbl_out) {
    dbl_out.resize(n);
    switch (type) {
#define DBL_CASE(code, T)                                                                 \
    case MaxTreeType::code:                                                               \
        fill_inverted_and_double(static_cast<const T*>(data), n,                          \
                                 static_cast<T*>(nullptr), dbl_out.data(), false);        \
        break;
        DBL_CASE(u8, std::uint8_t)
        DBL_CASE(u16, std::uint16_t)
        DBL_CASE(u32, std::uint32_t)
        DBL_CASE(u64, std::uint64_t)
        DBL_CASE(i8, std::int8_t)
        DBL_CASE(i16, std::int16_t)
        DBL_CASE(i32, std::int32_t)
        DBL_CASE(i64, std::int64_t)
        DBL_CASE(f32, float)
        DBL_CASE(f64, double)
#undef DBL_CASE
        default:
            throw std::invalid_argument("unsupported MaxTreeType");
    }
}

ComponentTreeResult run_max_tree_raw(
    const void* data,
    MaxTreeType type,
    std::span<const std::size_t> shape,
    int connectivity) {
    const std::size_t n = checked_numel(shape, "component_tree");
    ComponentTreeResult res;
    res.parent.resize(n);
    res.traverser.resize(n);
    res.shape.assign(shape.begin(), shape.end());

    std::vector<std::int64_t> roots(n);
    std::vector<std::int64_t> scratch(n);

    MaxTreeImageND img{data, type, n, shape};
    MaxTreeParameters params{MaxTreeOperation::tree, connectivity, 0.0};
    MaxTreeWorkspace ws{};
    ws.parent = {res.parent.data(), n};
    ws.traverser = {res.traverser.data(), n};
    ws.roots = {roots.data(), n};
    ws.sort_scratch = {scratch.data(), n};

    max_tree_into(img, params, ws, {nullptr, 0});
    return res;
}

struct DisjointSet {
    std::vector<std::int64_t> parent;
    std::vector<std::uint8_t> rank;

    explicit DisjointSet(std::size_t n) : parent(n), rank(n, 0) {
        std::iota(parent.begin(), parent.end(), std::int64_t{0});
    }

    std::int64_t find(std::int64_t x) noexcept {
        std::int64_t root = x;
        while (parent[static_cast<std::size_t>(root)] != root) {
            root = parent[static_cast<std::size_t>(root)];
        }
        while (parent[static_cast<std::size_t>(x)] != root) {
            const std::int64_t next = parent[static_cast<std::size_t>(x)];
            parent[static_cast<std::size_t>(x)] = root;
            x = next;
        }
        return root;
    }

    std::int64_t unite(std::int64_t a, std::int64_t b) noexcept {
        if (a == b) return a;
        if (rank[static_cast<std::size_t>(a)] < rank[static_cast<std::size_t>(b)]) {
            std::swap(a, b);
        }
        parent[static_cast<std::size_t>(b)] = a;
        if (rank[static_cast<std::size_t>(a)] == rank[static_cast<std::size_t>(b)]) {
            ++rank[static_cast<std::size_t>(a)];
        }
        return a;
    }
};

struct WeightedEdge {
    std::size_t u = 0;
    std::size_t v = 0;
    double w = 0.0;
};

template <class NeighborFn>
std::vector<std::int64_t> cousty_watershed_cuts_impl(
    std::size_t n_nodes,
    NeighborFn&& for_each_neighbor) {
    if (n_nodes == 0) {
        return {};
    }
    if (n_nodes == 1) {
        return {1};
    }

    std::vector<double> f_minus(n_nodes, std::numeric_limits<double>::infinity());
    for (std::size_t u = 0; u < n_nodes; ++u) {
        double mn = std::numeric_limits<double>::infinity();
        for_each_neighbor(u, [&](std::size_t, double w) {
            if (w < mn) mn = w;
        });
        f_minus[u] = std::isfinite(mn) ? mn : 0.0;
    }

    std::vector<std::int64_t> labels(n_nodes, 0);
    std::vector<std::uint8_t> in_stream(n_nodes, 0);
    std::vector<std::size_t> stream;
    std::vector<std::size_t> bfs;
    std::int64_t next_label = 1;

    for (std::size_t start = 0; start < n_nodes; ++start) {
        if (labels[start] != 0) {
            continue;
        }
        stream.clear();
        bfs.clear();
        stream.push_back(start);
        bfs.push_back(start);
        in_stream[start] = 1;

        std::size_t bfs_head = 0;
        std::int64_t found_label = 0;

        while (bfs_head < bfs.size() && found_label == 0) {
            const std::size_t y = bfs[bfs_head++];
            const double fy = f_minus[y];
            bool descended = false;

            for_each_neighbor(y, [&](std::size_t z, double w) {
                if (found_label != 0 || descended || w != fy) {
                    return;
                }
                if (labels[z] > 0) {
                    found_label = labels[z];
                    return;
                }
                if (f_minus[z] < fy) {
                    bfs.clear();
                    bfs_head = 0;
                    if (!in_stream[z]) {
                        in_stream[z] = 1;
                        stream.push_back(z);
                    }
                    bfs.push_back(z);
                    descended = true;
                    return;
                }
                if (!in_stream[z]) {
                    in_stream[z] = 1;
                    stream.push_back(z);
                    bfs.push_back(z);
                }
            });
        }

        const std::int64_t lab = (found_label > 0) ? found_label : next_label++;
        for (std::size_t v : stream) {
            labels[v] = lab;
            in_stream[v] = 0;
        }
    }

    return labels;
}

std::vector<double> compute_color_gradient_2d(
    const double* img,
    std::size_t height,
    std::size_t width,
    std::size_t channels) {
    const std::size_t n = height * width;
    std::vector<double> grad(n, 0.0);
    for (std::size_t r = 0; r < height; ++r) {
        const std::size_t rm = (r > 0) ? (r - 1) : 0;
        const std::size_t rp = (r + 1 < height) ? (r + 1) : (height - 1);
        const double dy_scale = (rp > rm) ? (1.0 / static_cast<double>(rp - rm)) : 1.0;
        for (std::size_t c = 0; c < width; ++c) {
            const std::size_t cm = (c > 0) ? (c - 1) : 0;
            const std::size_t cp = (c + 1 < width) ? (c + 1) : (width - 1);
            const double dx_scale = (cp > cm) ? (1.0 / static_cast<double>(cp - cm)) : 1.0;
            double sum_sq = 0.0;
            for (std::size_t ch = 0; ch < channels; ++ch) {
                const double gx = (img[(r * width + cp) * channels + ch] -
                                   img[(r * width + cm) * channels + ch]) * dx_scale;
                const double gy = (img[(rp * width + c) * channels + ch] -
                                   img[(rm * width + c) * channels + ch]) * dy_scale;
                sum_sq += gx * gx + gy * gy;
            }
            grad[r * width + c] = std::sqrt(sum_sq);
        }
    }
    return grad;
}

struct CanonicalTreeView {
    std::size_t n_pixels = 0;
    std::size_t n_nodes = 0;
    std::vector<std::int64_t> pixel_to_node;
    std::vector<std::int64_t> rep_pixel;
    std::vector<std::int64_t> parent_node;
    std::vector<double> level;
    std::vector<std::size_t> area;
    std::vector<std::size_t> child_ptr;
    std::vector<std::int64_t> children;
};

CanonicalTreeView build_canonical_tree(
    const ComponentTreeResult& tree,
    const std::vector<double>& vals) {
    const std::size_t n = vals.size();
    CanonicalTreeView cv;
    cv.n_pixels = n;
    cv.pixel_to_node.assign(n, -1);

    const std::int64_t root = tree.traverser[0];
    std::size_t count = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const std::int64_t p = tree.traverser[i];
        const std::int64_t q = tree.parent[static_cast<std::size_t>(p)];
        if (p == root || vals[static_cast<std::size_t>(p)] != vals[static_cast<std::size_t>(q)]) {
            cv.pixel_to_node[static_cast<std::size_t>(p)] = static_cast<std::int64_t>(count++);
            cv.rep_pixel.push_back(p);
            cv.level.push_back(vals[static_cast<std::size_t>(p)]);
        } else {
            cv.pixel_to_node[static_cast<std::size_t>(p)] =
                cv.pixel_to_node[static_cast<std::size_t>(q)];
        }
    }

    cv.n_nodes = count;
    cv.parent_node.resize(count, 0);
    cv.area.assign(count, 0);
    for (std::size_t i = 0; i < n; ++i) {
        ++cv.area[static_cast<std::size_t>(cv.pixel_to_node[i])];
    }

    std::vector<std::size_t> child_deg(count, 0);
    for (std::size_t c = 1; c < count; ++c) {
        const std::int64_t rep = cv.rep_pixel[c];
        const std::int64_t p_pix = tree.parent[static_cast<std::size_t>(rep)];
        const std::int64_t pc = cv.pixel_to_node[static_cast<std::size_t>(p_pix)];
        cv.parent_node[c] = pc;
        ++child_deg[static_cast<std::size_t>(pc)];
    }

    for (std::size_t c = count; c-- > 1;) {
        const auto pc = static_cast<std::size_t>(cv.parent_node[c]);
        cv.area[pc] += cv.area[c];
    }

    cv.child_ptr.assign(count + 1, 0);
    for (std::size_t c = 0; c < count; ++c) {
        cv.child_ptr[c + 1] = cv.child_ptr[c] + child_deg[c];
    }
    cv.children.resize(cv.child_ptr[count]);
    std::vector<std::size_t> write_pos = cv.child_ptr;
    for (std::size_t c = 1; c < count; ++c) {
        const auto pc = static_cast<std::size_t>(cv.parent_node[c]);
        cv.children[write_pos[pc]++] = static_cast<std::int64_t>(c);
    }

    return cv;
}

void detect_mser_from_tree(
    const CanonicalTreeView& cv,
    std::size_t width,
    double delta,
    std::int64_t min_area,
    std::int64_t max_area,
    double max_variation,
    double min_diversity,
    std::vector<MserRegion>& out_regions) {
    const std::size_t count = cv.n_nodes;
    const std::size_t n = cv.n_pixels;
    if (count <= 1) {
        return;
    }

    // Group pixels by canonical flat zone, then build Euler tour in dfs_pixels
    std::vector<std::size_t> fz_count(count, 0);
    for (std::size_t p = 0; p < n; ++p) {
        ++fz_count[static_cast<std::size_t>(cv.pixel_to_node[p])];
    }
    std::vector<std::size_t> fz_ptr(count + 1, 0);
    for (std::size_t c = 0; c < count; ++c) {
        fz_ptr[c + 1] = fz_ptr[c] + fz_count[c];
    }
    std::vector<std::size_t> fz_pixels(n);
    std::vector<std::size_t> fz_pos = fz_ptr;
    for (std::size_t p = 0; p < n; ++p) {
        const auto c = static_cast<std::size_t>(cv.pixel_to_node[p]);
        fz_pixels[fz_pos[c]++] = p;
    }

    // Iterative DFS for Euler tour (tin/tout) and single-pass variation computation
    std::vector<std::size_t> dfs_pixels;
    dfs_pixels.reserve(n);
    std::vector<std::size_t> tin(count, 0);
    std::vector<std::size_t> tout(count, 0);
    std::vector<double> variation(count, std::numeric_limits<double>::infinity());

    struct Frame {
        std::size_t node;
        std::size_t next_child;
    };
    std::vector<Frame> stack;
    std::vector<std::size_t> path;
    stack.reserve(count);
    path.reserve(count);

    stack.push_back({0, cv.child_ptr[0]});
    while (!stack.empty()) {
        auto& top = stack.back();
        const std::size_t c = top.node;
        if (top.next_child == cv.child_ptr[c]) {
            // Pre-order entry
            tin[c] = dfs_pixels.size();
            for (std::size_t k = fz_ptr[c]; k < fz_ptr[c + 1]; ++k) {
                dfs_pixels.push_back(fz_pixels[k]);
            }
            path.push_back(c);

            if (c != 0) {
                const auto area_c = static_cast<std::int64_t>(cv.area[c]);
                if (area_c >= min_area && area_c <= max_area) {
                    const double target = cv.level[c] - delta;
                    auto it = std::lower_bound(
                        path.begin(), path.end(), target,
                        [&](std::size_t node_idx, double val) {
                            return cv.level[node_idx] < val;
                        });
                    const std::size_t anc = (it != path.end()) ? *it : c;
                    variation[c] = static_cast<double>(cv.area[anc] - cv.area[c]) /
                                   static_cast<double>(cv.area[c]);
                }
            }
        }
        if (top.next_child < cv.child_ptr[c + 1]) {
            const auto child = static_cast<std::size_t>(cv.children[top.next_child++]);
            stack.push_back({child, cv.child_ptr[child]});
        } else {
            tout[c] = dfs_pixels.size();
            path.pop_back();
            stack.pop_back();
        }
    }

    auto in_area_range = [&](std::size_t c) noexcept {
        const auto a = static_cast<std::int64_t>(cv.area[c]);
        return a >= min_area && a <= max_area;
    };

    // Candidate local minima of variation along branches
    std::vector<std::size_t> candidates;
    for (std::size_t c = 1; c < count; ++c) {
        if (!in_area_range(c) || !(variation[c] <= max_variation)) {
            continue;
        }
        const auto p = static_cast<std::size_t>(cv.parent_node[c]);
        if (p != 0 && in_area_range(p) && variation[c] > variation[p]) {
            continue;
        }
        bool child_better = false;
        for (std::size_t k = cv.child_ptr[c]; k < cv.child_ptr[c + 1]; ++k) {
            const auto ch = static_cast<std::size_t>(cv.children[k]);
            if (in_area_range(ch) && variation[ch] < variation[c]) {
                child_better = true;
                break;
            }
        }
        if (!child_better) {
            candidates.push_back(c);
        }
    }

    std::sort(candidates.begin(), candidates.end(), [&](std::size_t a, std::size_t b) {
        if (variation[a] != variation[b]) return variation[a] < variation[b];
        if (cv.area[a] != cv.area[b]) return cv.area[a] > cv.area[b];
        return a < b;
    });

    std::vector<std::size_t> accepted;
    for (std::size_t c : candidates) {
        bool suppressed = false;
        for (std::size_t a : accepted) {
            const bool nested = (tin[a] <= tin[c] && tout[c] <= tout[a]) ||
                                (tin[c] <= tin[a] && tout[a] <= tout[c]);
            if (!nested) continue;
            const std::size_t big = std::max(cv.area[a], cv.area[c]);
            const std::size_t small = std::min(cv.area[a], cv.area[c]);
            const double div = static_cast<double>(big - small) / static_cast<double>(big);
            if (div < min_diversity) {
                suppressed = true;
                break;
            }
        }
        if (!suppressed) {
            accepted.push_back(c);
        }
    }

    for (std::size_t c : accepted) {
        MserRegion reg;
        reg.area = static_cast<std::int64_t>(cv.area[c]);
        reg.variation = variation[c];
        reg.coords.reserve(cv.area[c]);
        std::int64_t min_r = std::numeric_limits<std::int64_t>::max();
        std::int64_t min_c = std::numeric_limits<std::int64_t>::max();
        std::int64_t max_r = 0;
        std::int64_t max_c = 0;
        for (std::size_t idx = tin[c]; idx < tout[c]; ++idx) {
            const std::size_t p = dfs_pixels[idx];
            const auto r = static_cast<std::int64_t>(p / width);
            const auto col = static_cast<std::int64_t>(p % width);
            reg.coords.push_back({r, col});
            min_r = std::min(min_r, r);
            min_c = std::min(min_c, col);
            max_r = std::max(max_r, r);
            max_c = std::max(max_c, col);
        }
        reg.bbox = {min_r, min_c, max_r + 1, max_c + 1};
        out_regions.push_back(std::move(reg));
    }
}

} // namespace

ComponentTreeResult min_tree_nd(
    const void* data,
    MaxTreeType type,
    std::span<const std::size_t> shape,
    int connectivity) {
    if (!data) {
        throw std::invalid_argument("min_tree_nd requires non-null input");
    }
    const std::size_t n = checked_numel(shape, "min_tree_nd");
    auto inv_buf = build_inverted_buffer(data, type, n, nullptr);
    return run_max_tree_raw(inv_buf.data(), type, shape, connectivity);
}

TreeOfShapesResult tree_of_shapes_2d(
    const double* data,
    std::size_t height,
    std::size_t width) {
    if (!data || height == 0 || width == 0) {
        throw std::invalid_argument("tree_of_shapes_2d requires a non-empty 2D image");
    }
    if (height > std::numeric_limits<std::size_t>::max() / width) {
        throw std::overflow_error("tree_of_shapes_2d image size overflows");
    }
    const std::size_t n = height * width;
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(data[i])) {
            throw std::invalid_argument("tree_of_shapes_2d input must be finite");
        }
    }

    // Compute exterior boundary median v_inf
    std::vector<double> border;
    border.reserve(2 * height + 2 * width);
    for (std::size_t c = 0; c < width; ++c) {
        border.push_back(data[c]);
        if (height > 1) {
            border.push_back(data[(height - 1) * width + c]);
        }
    }
    for (std::size_t r = 1; r + 1 < height; ++r) {
        border.push_back(data[r * width]);
        if (width > 1) {
            border.push_back(data[r * width + (width - 1)]);
        }
    }
    std::sort(border.begin(), border.end());
    const double v_inf = (border.size() % 2 == 1)
        ? border[border.size() / 2]
        : 0.5 * (border[border.size() / 2 - 1] + border[border.size() / 2]);

    const std::size_t h_imm = 2 * height + 1;
    const std::size_t w_imm = 2 * width + 1;
    const std::size_t n_imm = h_imm * w_imm;

    std::vector<double> lower(n_imm, v_inf);
    std::vector<double> upper(n_imm, v_inf);

    for (std::size_t y = 0; y < height; ++y) {
        const std::size_t ir = 2 * y + 1;
        for (std::size_t x = 0; x < width; ++x) {
            const std::size_t ic = 2 * x + 1;
            const double val = data[y * width + x];
            lower[ir * w_imm + ic] = val;
            upper[ir * w_imm + ic] = val;
        }
    }
    for (std::size_t y = 0; y < height; ++y) {
        const std::size_t ir = 2 * y + 1;
        for (std::size_t x = 1; x < width; ++x) {
            const std::size_t ic = 2 * x;
            const double a = data[y * width + (x - 1)];
            const double b = data[y * width + x];
            lower[ir * w_imm + ic] = std::min(a, b);
            upper[ir * w_imm + ic] = std::max(a, b);
        }
    }
    for (std::size_t y = 1; y < height; ++y) {
        const std::size_t ir = 2 * y;
        for (std::size_t x = 0; x < width; ++x) {
            const std::size_t ic = 2 * x + 1;
            const double a = data[(y - 1) * width + x];
            const double b = data[y * width + x];
            lower[ir * w_imm + ic] = std::min(a, b);
            upper[ir * w_imm + ic] = std::max(a, b);
        }
    }
    for (std::size_t y = 1; y < height; ++y) {
        const std::size_t ir = 2 * y;
        for (std::size_t x = 1; x < width; ++x) {
            const std::size_t ic = 2 * x;
            const double a = data[(y - 1) * width + (x - 1)];
            const double b = data[(y - 1) * width + x];
            const double c = data[y * width + (x - 1)];
            const double d = data[y * width + x];
            lower[ir * w_imm + ic] = std::min({a, b, c, d});
            upper[ir * w_imm + ic] = std::max({a, b, c, d});
        }
    }

    // Wavefront sorting on immersed grid
    struct HeapItem {
        double val;
        std::size_t idx;
    };
    struct AboveCmp {
        bool operator()(const HeapItem& a, const HeapItem& b) const noexcept {
            return a.val > b.val || (a.val == b.val && a.idx > b.idx);
        }
    };
    struct BelowCmp {
        bool operator()(const HeapItem& a, const HeapItem& b) const noexcept {
            return a.val < b.val || (a.val == b.val && a.idx > b.idx);
        }
    };

    std::priority_queue<HeapItem, std::vector<HeapItem>, AboveCmp> q_above;
    std::priority_queue<HeapItem, std::vector<HeapItem>, BelowCmp> q_below;
    std::vector<std::size_t> q_current;
    std::size_t q_head = 0;

    std::vector<std::uint8_t> enqueued(n_imm, 0);
    std::vector<double> u_val(n_imm, v_inf);

    TreeOfShapesResult res;
    res.immersed_shape = {h_imm, w_imm};
    res.traverser.reserve(n_imm);

    double cur_level = v_inf;
    enqueued[0] = 1;
    q_current.push_back(0);

    while (res.traverser.size() < n_imm) {
        if (q_head >= q_current.size()) {
            q_current.clear();
            q_head = 0;

            while (!q_above.empty() && q_above.top().val <= cur_level) {
                q_current.push_back(q_above.top().idx);
                q_above.pop();
            }
            while (!q_below.empty() && q_below.top().val >= cur_level) {
                q_current.push_back(q_below.top().idx);
                q_below.pop();
            }

            if (q_current.empty()) {
                const double d_above = q_above.empty()
                    ? std::numeric_limits<double>::infinity()
                    : (q_above.top().val - cur_level);
                const double d_below = q_below.empty()
                    ? std::numeric_limits<double>::infinity()
                    : (cur_level - q_below.top().val);
                if (d_above <= d_below) {
                    cur_level = q_above.top().val;
                    while (!q_above.empty() && q_above.top().val <= cur_level) {
                        q_current.push_back(q_above.top().idx);
                        q_above.pop();
                    }
                } else {
                    cur_level = q_below.top().val;
                    while (!q_below.empty() && q_below.top().val >= cur_level) {
                        q_current.push_back(q_below.top().idx);
                        q_below.pop();
                    }
                }
            }
        }

        const std::size_t p = q_current[q_head++];
        u_val[p] = cur_level;
        res.traverser.push_back(static_cast<std::int64_t>(p));

        const std::size_t r = p / w_imm;
        const std::size_t c = p % w_imm;
        auto push_nbr = [&](std::size_t nb) {
            if (enqueued[nb]) return;
            enqueued[nb] = 1;
            if (upper[nb] < cur_level) {
                q_below.push({upper[nb], nb});
            } else if (lower[nb] > cur_level) {
                q_above.push({lower[nb], nb});
            } else {
                q_current.push_back(nb);
            }
        };
        if (c > 0) push_nbr(p - 1);
        if (c + 1 < w_imm) push_nbr(p + 1);
        if (r > 0) push_nbr(p - w_imm);
        if (r + 1 < h_imm) push_nbr(p + w_imm);
    }

    // Union-Find tree construction in reverse traverser order
    res.parent.assign(n_imm, -1);
    std::vector<std::int64_t> zpar(n_imm, -1);
    auto find_z = [&](std::int64_t x) noexcept {
        std::int64_t root = x;
        while (zpar[static_cast<std::size_t>(root)] != root) {
            root = zpar[static_cast<std::size_t>(root)];
        }
        while (zpar[static_cast<std::size_t>(x)] != root) {
            const std::int64_t next = zpar[static_cast<std::size_t>(x)];
            zpar[static_cast<std::size_t>(x)] = root;
            x = next;
        }
        return root;
    };

    for (std::size_t i = n_imm; i-- > 0;) {
        const std::int64_t p = res.traverser[i];
        const auto pu = static_cast<std::size_t>(p);
        res.parent[pu] = p;
        zpar[pu] = p;
        const std::size_t r = pu / w_imm;
        const std::size_t c = pu % w_imm;

        auto unite_nbr = [&](std::size_t q) {
            if (res.parent[q] < 0) return;
            const std::int64_t zq = find_z(static_cast<std::int64_t>(q));
            if (zq != p) {
                res.parent[static_cast<std::size_t>(zq)] = p;
                zpar[static_cast<std::size_t>(zq)] = p;
            }
        };
        if (c > 0) unite_nbr(pu - 1);
        if (c + 1 < w_imm) unite_nbr(pu + 1);
        if (r > 0) unite_nbr(pu - w_imm);
        if (r + 1 < h_imm) unite_nbr(pu + w_imm);
    }

    // Canonicalize flat zones along forward traverser order
    for (std::size_t i = 0; i < n_imm; ++i) {
        const auto p = static_cast<std::size_t>(res.traverser[i]);
        const auto q = static_cast<std::size_t>(res.parent[p]);
        const auto pq = static_cast<std::size_t>(res.parent[q]);
        if (u_val[q] == u_val[pq]) {
            res.parent[p] = res.parent[q];
        }
    }

    return res;
}

AlphaTreeResult alpha_tree_2d(
    const double* data,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    AlphaMetric metric) {
    if (!data || height == 0 || width == 0 || channels == 0) {
        throw std::invalid_argument("alpha_tree_2d requires a non-empty image");
    }
    if (height > std::numeric_limits<std::size_t>::max() / width) {
        throw std::overflow_error("alpha_tree_2d image size overflows");
    }
    const std::size_t n = height * width;
    for (std::size_t i = 0; i < n * channels; ++i) {
        if (!std::isfinite(data[i])) {
            throw std::invalid_argument("alpha_tree_2d image must be finite");
        }
    }

    if (n == 1) {
        AlphaTreeResult single;
        single.parent = {0};
        single.alt = {0.0};
        single.node_attr = {1.0};
        return single;
    }

    auto edge_weight = [&](std::size_t u, std::size_t v) noexcept -> double {
        const double* pu = data + u * channels;
        const double* pv = data + v * channels;
        if (metric == AlphaMetric::l1) {
            double s = 0.0;
            for (std::size_t ch = 0; ch < channels; ++ch) {
                s += std::abs(pu[ch] - pv[ch]);
            }
            return s;
        }
        if (metric == AlphaMetric::linf) {
            double mx = 0.0;
            for (std::size_t ch = 0; ch < channels; ++ch) {
                mx = std::max(mx, std::abs(pu[ch] - pv[ch]));
            }
            return mx;
        }
        double s2 = 0.0;
        for (std::size_t ch = 0; ch < channels; ++ch) {
            const double d = pu[ch] - pv[ch];
            s2 += d * d;
        }
        return std::sqrt(s2);
    };

    std::vector<WeightedEdge> edges;
    edges.reserve((height - 1) * width + height * (width - 1));
    for (std::size_t r = 0; r < height; ++r) {
        for (std::size_t c = 0; c < width; ++c) {
            const std::size_t u = r * width + c;
            if (c + 1 < width) {
                edges.push_back({u, u + 1, edge_weight(u, u + 1)});
            }
            if (r + 1 < height) {
                edges.push_back({u, u + width, edge_weight(u, u + width)});
            }
        }
    }

    std::sort(edges.begin(), edges.end(), [](const WeightedEdge& a, const WeightedEdge& b) {
        if (a.w != b.w) return a.w < b.w;
        if (a.u != b.u) return a.u < b.u;
        return a.v < b.v;
    });

    const std::size_t bpt_count = 2 * n - 1;
    std::vector<std::int64_t> bpt_parent(bpt_count, 0);
    std::vector<double> bpt_alt(bpt_count, 0.0);
    std::vector<double> bpt_area(bpt_count, 1.0);

    DisjointSet uf(n);
    std::vector<std::int64_t> comp_node(n);
    std::iota(comp_node.begin(), comp_node.end(), std::int64_t{0});

    std::size_t next_node = n;
    for (const auto& e : edges) {
        const std::int64_t ru = uf.find(static_cast<std::int64_t>(e.u));
        const std::int64_t rv = uf.find(static_cast<std::int64_t>(e.v));
        if (ru == rv) continue;
        const std::int64_t nu = comp_node[static_cast<std::size_t>(ru)];
        const std::int64_t nv = comp_node[static_cast<std::size_t>(rv)];
        const auto k = static_cast<std::int64_t>(next_node++);
        bpt_parent[static_cast<std::size_t>(nu)] = k;
        bpt_parent[static_cast<std::size_t>(nv)] = k;
        bpt_alt[static_cast<std::size_t>(k)] = e.w;
        bpt_area[static_cast<std::size_t>(k)] =
            bpt_area[static_cast<std::size_t>(nu)] + bpt_area[static_cast<std::size_t>(nv)];
        const std::int64_t merged = uf.unite(ru, rv);
        comp_node[static_cast<std::size_t>(merged)] = k;
    }
    const std::size_t bpt_root = bpt_count - 1;
    bpt_parent[bpt_root] = static_cast<std::int64_t>(bpt_root);

    // Contract equal-altitude internal nodes while preserving all N leaves (0..N-1)
    std::vector<std::int64_t> canon(bpt_count, 0);
    std::iota(canon.begin(), canon.begin() + static_cast<std::ptrdiff_t>(n), std::int64_t{0});
    canon[bpt_root] = static_cast<std::int64_t>(bpt_root);
    for (std::size_t k = bpt_root; k-- > n;) {
        const auto p = static_cast<std::size_t>(bpt_parent[k]);
        if (bpt_alt[k] < bpt_alt[p]) {
            canon[k] = static_cast<std::int64_t>(k);
        } else {
            canon[k] = canon[p];
        }
    }

    std::vector<std::int64_t> remap(bpt_count, -1);
    std::iota(remap.begin(), remap.begin() + static_cast<std::ptrdiff_t>(n), std::int64_t{0});
    std::size_t m = n;
    for (std::size_t k = n; k < bpt_count; ++k) {
        if (canon[k] == static_cast<std::int64_t>(k)) {
            remap[k] = static_cast<std::int64_t>(m++);
        }
    }

    AlphaTreeResult res;
    res.parent.resize(m);
    res.alt.resize(m);
    res.node_attr.resize(m);

    for (std::size_t i = 0; i < n; ++i) {
        const auto p = static_cast<std::size_t>(bpt_parent[i]);
        res.parent[i] = remap[static_cast<std::size_t>(canon[p])];
        res.alt[i] = 0.0;
        res.node_attr[i] = 1.0;
    }
    for (std::size_t k = n; k < bpt_count; ++k) {
        if (canon[k] != static_cast<std::int64_t>(k)) continue;
        const auto nk = static_cast<std::size_t>(remap[k]);
        const auto p = static_cast<std::size_t>(bpt_parent[k]);
        res.parent[nk] = (k == bpt_root) ? static_cast<std::int64_t>(nk)
                                         : remap[static_cast<std::size_t>(canon[p])];
        res.alt[nk] = bpt_alt[k];
        res.node_attr[nk] = bpt_area[k];
    }

    return res;
}

std::vector<std::int64_t> watershed_cuts_nd(
    const double* data,
    std::span<const std::size_t> shape,
    int connectivity) {
    if (!data) {
        throw std::invalid_argument("watershed_cuts_nd requires non-null input");
    }
    const std::size_t n = checked_numel(shape, "watershed_cuts_nd");
    const std::size_t rank = shape.size();
    if (connectivity < 1 || static_cast<std::size_t>(connectivity) > rank) {
        throw std::invalid_argument("watershed_cuts_nd connectivity must be in 1..rank");
    }
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(data[i])) {
            throw std::invalid_argument("watershed_cuts_nd input must be finite");
        }
    }

    std::array<std::size_t, 4> strides{};
    strides[rank - 1] = 1;
    for (std::size_t d = rank; d-- > 1;) {
        strides[d - 1] = strides[d] * shape[d];
    }

    struct Step {
        std::array<int, 4> delta{};
        std::ptrdiff_t flat = 0;
    };
    std::vector<Step> steps;
    std::array<int, 4> rad{};
    for (std::size_t d = 0; d < rank; ++d) {
        rad[d] = (shape[d] > 1) ? 1 : 0;
    }
    for (int a = -rad[0]; a <= rad[0]; ++a) {
        for (int b = -rad[1]; b <= rad[1]; ++b) {
            for (int c = -rad[2]; c <= rad[2]; ++c) {
                for (int d = -rad[3]; d <= rad[3]; ++d) {
                    const int dist2 = a * a + b * b + c * c + d * d;
                    if (dist2 == 0 || dist2 > connectivity) continue;
                    Step s;
                    s.delta = {a, b, c, d};
                    for (std::size_t k = 0; k < rank; ++k) {
                        s.flat += static_cast<std::ptrdiff_t>(s.delta[k]) *
                                  static_cast<std::ptrdiff_t>(strides[k]);
                    }
                    steps.push_back(s);
                }
            }
        }
    }

    if (steps.empty()) {
        return std::vector<std::int64_t>(n, 1);
    }

    return cousty_watershed_cuts_impl(n, [&](std::size_t u, auto&& emit) {
        std::array<std::size_t, 4> pos{};
        std::size_t rem = u;
        for (std::size_t d = rank; d-- > 0;) {
            pos[d] = rem % shape[d];
            rem /= shape[d];
        }
        const double vu = data[u];
        for (const auto& s : steps) {
            bool inside = true;
            for (std::size_t d = 0; d < rank; ++d) {
                const auto next_c = static_cast<std::ptrdiff_t>(pos[d]) + s.delta[d];
                if (next_c < 0 || next_c >= static_cast<std::ptrdiff_t>(shape[d])) {
                    inside = false;
                    break;
                }
            }
            if (inside) {
                const auto v = static_cast<std::size_t>(static_cast<std::ptrdiff_t>(u) + s.flat);
                emit(v, 0.5 * (vu + data[v]));
            }
        }
    });
}

std::vector<std::int64_t> watershed_cuts_edges_2d(
    std::size_t height,
    std::size_t width,
    const double* right_weights,
    bool right_compact,
    const double* down_weights,
    bool down_compact) {
    (void)down_compact;
    if (height == 0 || width == 0) {
        return {};
    }
    if (height > std::numeric_limits<std::size_t>::max() / width) {
        throw std::overflow_error("watershed_cuts_edges_2d grid size overflows");
    }
    const std::size_t n = height * width;
    if (n == 1) {
        return {1};
    }
    if ((width > 1 && !right_weights) || (height > 1 && !down_weights)) {
        throw std::invalid_argument("watershed_cuts_edges_2d requires non-null edge weights");
    }

    const std::size_t right_stride = right_compact ? (width - 1) : width;
    if (width > 1) {
        for (std::size_t r = 0; r < height; ++r) {
            for (std::size_t c = 0; c + 1 < width; ++c) {
                if (!std::isfinite(right_weights[r * right_stride + c])) {
                    throw std::invalid_argument("edge weights must be finite");
                }
            }
        }
    }
    if (height > 1) {
        for (std::size_t r = 0; r + 1 < height; ++r) {
            for (std::size_t c = 0; c < width; ++c) {
                if (!std::isfinite(down_weights[r * width + c])) {
                    throw std::invalid_argument("edge weights must be finite");
                }
            }
        }
    }

    return cousty_watershed_cuts_impl(n, [&](std::size_t u, auto&& emit) {
        const std::size_t r = u / width;
        const std::size_t c = u % width;
        if (c > 0) emit(u - 1, right_weights[r * right_stride + (c - 1)]);
        if (c + 1 < width) emit(u + 1, right_weights[r * right_stride + c]);
        if (r > 0) emit(u - width, down_weights[(r - 1) * width + c]);
        if (r + 1 < height) emit(u + width, down_weights[r * width + c]);
    });
}

std::vector<double> extinction_values_nd(
    const void* data,
    MaxTreeType type,
    std::span<const std::size_t> shape,
    HierarchyAttribute attribute,
    int connectivity,
    ExtremaKind extrema) {
    if (!data) {
        throw std::invalid_argument("extinction_values_nd requires non-null input");
    }
    const std::size_t n = checked_numel(shape, "extinction_values_nd");
    std::vector<double> vals;
    ComponentTreeResult tree;

    if (extrema == ExtremaKind::maxima) {
        extract_double_values(data, type, n, vals);
        tree = run_max_tree_raw(data, type, shape, connectivity);
    } else {
        auto inv_buf = build_inverted_buffer(data, type, n, &vals);
        tree = run_max_tree_raw(inv_buf.data(), type, shape, connectivity);
    }

    const auto cv = build_canonical_tree(tree, vals);
    const std::size_t count = cv.n_nodes;
    std::vector<double> vol(count, 0.0);
    std::vector<double> max_val = cv.level;
    std::vector<std::size_t> best_leaf(count, 0);
    std::vector<std::uint8_t> is_leaf(count, 0);
    std::vector<double> leaf_ext(count, 0.0);

    for (std::size_t c = count; c-- > 0;) {
        const std::size_t beg = cv.child_ptr[c];
        const std::size_t end = cv.child_ptr[c + 1];
        if (beg == end) {
            is_leaf[c] = 1;
            best_leaf[c] = c;
            continue;
        }

        std::size_t best_ch = static_cast<std::size_t>(cv.children[beg]);
        double best_attr = -1.0;

        auto child_attr = [&](std::size_t ch) noexcept -> double {
            if (attribute == HierarchyAttribute::area) {
                return static_cast<double>(cv.area[ch]);
            }
            if (attribute == HierarchyAttribute::volume) {
                return vol[ch] + static_cast<double>(cv.area[ch]) * (cv.level[ch] - cv.level[c]);
            }
            return max_val[ch] - cv.level[c];
        };

        for (std::size_t k = beg; k < end; ++k) {
            const auto ch = static_cast<std::size_t>(cv.children[k]);
            max_val[c] = std::max(max_val[c], max_val[ch]);
            vol[c] += vol[ch] + static_cast<double>(cv.area[ch]) * (cv.level[ch] - cv.level[c]);
            const double a = child_attr(ch);
            if (a > best_attr || (a == best_attr && cv.rep_pixel[ch] < cv.rep_pixel[best_ch])) {
                best_attr = a;
                best_ch = ch;
            }
        }

        for (std::size_t k = beg; k < end; ++k) {
            const auto ch = static_cast<std::size_t>(cv.children[k]);
            if (ch != best_ch) {
                leaf_ext[best_leaf[ch]] = child_attr(ch);
            }
        }
        best_leaf[c] = best_leaf[best_ch];
    }

    if (attribute == HierarchyAttribute::area) {
        leaf_ext[best_leaf[0]] = static_cast<double>(n);
    } else if (attribute == HierarchyAttribute::volume) {
        leaf_ext[best_leaf[0]] = vol[0];
    } else {
        leaf_ext[best_leaf[0]] = max_val[0] - cv.level[0];
    }

    std::vector<double> out(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        const auto c = static_cast<std::size_t>(cv.pixel_to_node[i]);
        if (is_leaf[c]) {
            out[i] = leaf_ext[c];
        }
    }
    return out;
}

HierarchicalWatershedResult hierarchical_watershed_2d(
    const double* gradient,
    std::size_t height,
    std::size_t width,
    HierarchyAttribute method,
    const std::int64_t* markers) {
    if (!gradient || height == 0 || width == 0) {
        throw std::invalid_argument("hierarchical_watershed_2d requires a non-empty 2D gradient");
    }
    if (height > std::numeric_limits<std::size_t>::max() / width) {
        throw std::overflow_error("hierarchical_watershed_2d size overflows");
    }
    const std::size_t n = height * width;
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(gradient[i])) {
            throw std::invalid_argument("hierarchical_watershed_2d gradient must be finite");
        }
    }

    HierarchicalWatershedResult res;
    std::size_t k_basins = 0;

    if (!markers) {
        std::array<std::size_t, 2> shape{height, width};
        res.labels = watershed_cuts_nd(gradient, shape, 1);
        for (std::int64_t lab : res.labels) {
            k_basins = std::max(k_basins, static_cast<std::size_t>(lab));
        }
    } else {
        // Seeded MSF via Kruskal
        std::vector<WeightedEdge> edges;
        edges.reserve((height - 1) * width + height * (width - 1));
        for (std::size_t r = 0; r < height; ++r) {
            for (std::size_t c = 0; c < width; ++c) {
                const std::size_t u = r * width + c;
                if (c + 1 < width) {
                    edges.push_back({u, u + 1, 0.5 * (gradient[u] + gradient[u + 1])});
                }
                if (r + 1 < height) {
                    edges.push_back({u, u + width, 0.5 * (gradient[u] + gradient[u + width])});
                }
            }
        }
        std::sort(edges.begin(), edges.end(), [](const WeightedEdge& a, const WeightedEdge& b) {
            if (a.w != b.w) return a.w < b.w;
            if (a.u != b.u) return a.u < b.u;
            return a.v < b.v;
        });

        DisjointSet uf(n);
        std::vector<std::int64_t> seed_label(n, 0);
        for (std::size_t i = 0; i < n; ++i) {
            if (markers[i] < 0) {
                throw std::invalid_argument("hierarchical_watershed_2d markers must be non-negative");
            }
            seed_label[i] = markers[i];
        }
        for (const auto& e : edges) {
            const std::int64_t ru = uf.find(static_cast<std::int64_t>(e.u));
            const std::int64_t rv = uf.find(static_cast<std::int64_t>(e.v));
            if (ru == rv) continue;
            const std::int64_t su = seed_label[static_cast<std::size_t>(ru)];
            const std::int64_t sv = seed_label[static_cast<std::size_t>(rv)];
            if (su > 0 && sv > 0 && su != sv) continue;
            const std::int64_t merged = uf.unite(ru, rv);
            seed_label[static_cast<std::size_t>(merged)] = (su > 0) ? su : sv;
        }

        // Map unique positive root labels densely to 1..K
        std::vector<std::int64_t> root_to_dense(n, 0);
        res.labels.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            const auto r = static_cast<std::size_t>(uf.find(static_cast<std::int64_t>(i)));
            if (root_to_dense[r] == 0) {
                root_to_dense[r] = static_cast<std::int64_t>(++k_basins);
            }
            res.labels[i] = root_to_dense[r];
        }
    }

    if (k_basins <= 1) {
        res.parent.assign(n + 1, static_cast<std::int64_t>(n));
        res.alt.assign(n + 1, 0.0);
        return res;
    }

    // Collect basin statistics and inter-basin RAG edges
    std::vector<double> area(k_basins, 0.0);
    std::vector<double> min_val(k_basins, std::numeric_limits<double>::infinity());
    for (std::size_t i = 0; i < n; ++i) {
        const auto b = static_cast<std::size_t>(res.labels[i] - 1);
        area[b] += 1.0;
        min_val[b] = std::min(min_val[b], gradient[i]);
    }
    std::vector<double> vol(k_basins, 0.0);
    std::vector<double> last_w = min_val;

    std::vector<WeightedEdge> rag_edges;
    rag_edges.reserve(n);
    for (std::size_t r = 0; r < height; ++r) {
        for (std::size_t c = 0; c < width; ++c) {
            const std::size_t u = r * width + c;
            const auto bu = static_cast<std::size_t>(res.labels[u] - 1);
            if (c + 1 < width) {
                const auto bv = static_cast<std::size_t>(res.labels[u + 1] - 1);
                if (bu != bv) {
                    const std::size_t a = std::min(bu, bv);
                    const std::size_t b = std::max(bu, bv);
                    rag_edges.push_back({a, b, 0.5 * (gradient[u] + gradient[u + 1])});
                }
            }
            if (r + 1 < height) {
                const auto bv = static_cast<std::size_t>(res.labels[u + width] - 1);
                if (bu != bv) {
                    const std::size_t a = std::min(bu, bv);
                    const std::size_t b = std::max(bu, bv);
                    rag_edges.push_back({a, b, 0.5 * (gradient[u] + gradient[u + width])});
                }
            }
        }
    }

    std::sort(rag_edges.begin(), rag_edges.end(), [](const WeightedEdge& a, const WeightedEdge& b) {
        if (a.w != b.w) return a.w < b.w;
        if (a.u != b.u) return a.u < b.u;
        return a.v < b.v;
    });

    // Flooding MST over K basins -> compute extinction merge weights
    DisjointSet flood_uf(k_basins);
    std::vector<WeightedEdge> hier_edges;
    hier_edges.reserve(k_basins - 1);

    for (const auto& e : rag_edges) {
        const std::int64_t ru = flood_uf.find(static_cast<std::int64_t>(e.u));
        const std::int64_t rv = flood_uf.find(static_cast<std::int64_t>(e.v));
        if (ru == rv) continue;

        const auto su = static_cast<std::size_t>(ru);
        const auto sv = static_cast<std::size_t>(rv);

        vol[su] += std::max(0.0, e.w - last_w[su]) * area[su];
        vol[sv] += std::max(0.0, e.w - last_w[sv]) * area[sv];
        last_w[su] = e.w;
        last_w[sv] = e.w;

        double attr_u = 0.0;
        double attr_v = 0.0;
        if (method == HierarchyAttribute::area) {
            attr_u = area[su];
            attr_v = area[sv];
        } else if (method == HierarchyAttribute::volume) {
            attr_u = vol[su];
            attr_v = vol[sv];
        } else {
            attr_u = std::max(0.0, e.w - min_val[su]);
            attr_v = std::max(0.0, e.w - min_val[sv]);
        }

        const bool u_survives = (attr_u > attr_v) ||
            (attr_u == attr_v && (min_val[su] < min_val[sv] ||
                                  (min_val[su] == min_val[sv] && area[su] >= area[sv])));
        const double ext_val = u_survives ? attr_v : attr_u;
        hier_edges.push_back({e.u, e.v, ext_val});

        const auto merged = static_cast<std::size_t>(flood_uf.unite(ru, rv));
        area[merged] = area[su] + area[sv];
        min_val[merged] = std::min(min_val[su], min_val[sv]);
        vol[merged] = vol[su] + vol[sv];
        last_w[merged] = e.w;
    }

    // Build Kruskal BPT over K basins sorted by hierarchy extinction weight
    std::sort(hier_edges.begin(), hier_edges.end(), [](const WeightedEdge& a, const WeightedEdge& b) {
        if (a.w != b.w) return a.w < b.w;
        if (a.u != b.u) return a.u < b.u;
        return a.v < b.v;
    });

    const std::size_t total_nodes = n + 2 * k_basins - 1;
    res.parent.assign(total_nodes, 0);
    res.alt.assign(total_nodes, 0.0);

    for (std::size_t i = 0; i < n; ++i) {
        res.parent[i] = static_cast<std::int64_t>(n + static_cast<std::size_t>(res.labels[i] - 1));
    }

    DisjointSet hier_uf(k_basins);
    std::vector<std::int64_t> comp_node(k_basins);
    for (std::size_t b = 0; b < k_basins; ++b) {
        comp_node[b] = static_cast<std::int64_t>(n + b);
    }

    std::size_t next_node = n + k_basins;
    for (const auto& e : hier_edges) {
        const std::int64_t ru = hier_uf.find(static_cast<std::int64_t>(e.u));
        const std::int64_t rv = hier_uf.find(static_cast<std::int64_t>(e.v));
        if (ru == rv) continue;
        const std::int64_t nu = comp_node[static_cast<std::size_t>(ru)];
        const std::int64_t nv = comp_node[static_cast<std::size_t>(rv)];
        const auto k = static_cast<std::int64_t>(next_node++);
        res.parent[static_cast<std::size_t>(nu)] = k;
        res.parent[static_cast<std::size_t>(nv)] = k;
        res.alt[static_cast<std::size_t>(k)] = e.w;
        const std::int64_t merged = hier_uf.unite(ru, rv);
        comp_node[static_cast<std::size_t>(merged)] = k;
    }
    res.parent[total_nodes - 1] = static_cast<std::int64_t>(total_nodes - 1);

    return res;
}

std::vector<double> ultrametric_contour_map_2d(
    const double* image_or_grad,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    HierarchyAttribute method) {
    if (!image_or_grad || height == 0 || width == 0 || channels == 0) {
        throw std::invalid_argument("ultrametric_contour_map_2d requires non-empty input");
    }
    if (height > std::numeric_limits<std::size_t>::max() / width) {
        throw std::overflow_error("ultrametric_contour_map_2d size overflows");
    }
    const std::size_t n = height * width;
    for (std::size_t i = 0; i < n * channels; ++i) {
        if (!std::isfinite(image_or_grad[i])) {
            throw std::invalid_argument("ultrametric_contour_map_2d input must be finite");
        }
    }

    std::vector<double> grad_owned;
    const double* grad_ptr = image_or_grad;
    if (channels > 1) {
        grad_owned = compute_color_gradient_2d(image_or_grad, height, width, channels);
        grad_ptr = grad_owned.data();
    }

    const auto hw = hierarchical_watershed_2d(grad_ptr, height, width, method, nullptr);

    const std::size_t uh = 2 * height - 1;
    const std::size_t uw = 2 * width - 1;
    std::vector<double> ucm(uh * uw, 0.0);

    const std::size_t total_nodes = hw.parent.size();
    if (total_nodes <= n + 1) {
        return ucm;
    }

    // Binary lifting LCA on the basin-and-merge subtree [n, total_nodes)
    const std::size_t m = total_nodes - n;
    std::vector<std::size_t> depth(m, 0);
    for (std::size_t i = m - 1; i-- > 0;) {
        const auto p = static_cast<std::size_t>(hw.parent[n + i]) - n;
        depth[i] = depth[p] + 1;
    }

    std::size_t log_m = 1;
    while ((std::size_t{1} << log_m) < m) {
        ++log_m;
    }
    std::vector<std::size_t> up(log_m * m, m - 1);
    for (std::size_t i = 0; i < m; ++i) {
        up[i] = static_cast<std::size_t>(hw.parent[n + i]) - n;
    }
    for (std::size_t k = 1; k < log_m; ++k) {
        for (std::size_t i = 0; i < m; ++i) {
            up[k * m + i] = up[(k - 1) * m + up[(k - 1) * m + i]];
        }
    }

    auto lca_alt = [&](std::size_t u, std::size_t v) noexcept -> double {
        if (u == v) return 0.0;
        if (depth[u] < depth[v]) std::swap(u, v);
        std::size_t diff = depth[u] - depth[v];
        for (std::size_t k = 0; diff > 0; ++k, diff >>= 1) {
            if (diff & 1u) {
                u = up[k * m + u];
            }
        }
        if (u == v) return hw.alt[n + u];
        for (std::size_t k = log_m; k-- > 0;) {
            if (up[k * m + u] != up[k * m + v]) {
                u = up[k * m + u];
                v = up[k * m + v];
            }
        }
        return hw.alt[n + up[u]];
    };

    for (std::size_t r = 0; r < height; ++r) {
        for (std::size_t c = 0; c < width; ++c) {
            const std::size_t p = r * width + c;
            const auto bp = static_cast<std::size_t>(hw.labels[p] - 1);
            if (c + 1 < width) {
                const auto bq = static_cast<std::size_t>(hw.labels[p + 1] - 1);
                ucm[(2 * r) * uw + (2 * c + 1)] = lca_alt(bp, bq);
            }
            if (r + 1 < height) {
                const auto bq = static_cast<std::size_t>(hw.labels[p + width] - 1);
                ucm[(2 * r + 1) * uw + (2 * c)] = lca_alt(bp, bq);
            }
        }
    }

    for (std::size_t r = 0; r + 1 < height; ++r) {
        for (std::size_t c = 0; c + 1 < width; ++c) {
            const double e1 = ucm[(2 * r) * uw + (2 * c + 1)];
            const double e2 = ucm[(2 * r + 2) * uw + (2 * c + 1)];
            const double e3 = ucm[(2 * r + 1) * uw + (2 * c)];
            const double e4 = ucm[(2 * r + 1) * uw + (2 * c + 2)];
            ucm[(2 * r + 1) * uw + (2 * c + 1)] = std::max({e1, e2, e3, e4});
        }
    }

    return ucm;
}

MserResult mser_2d(
    const void* data,
    MaxTreeType type,
    std::size_t height,
    std::size_t width,
    double delta,
    std::int64_t min_area,
    std::int64_t max_area,
    double max_variation,
    double min_diversity) {
    if (!data || height == 0 || width == 0) {
        throw std::invalid_argument("mser_2d requires a non-empty 2D image");
    }
    if (!std::isfinite(delta) || delta <= 0.0) {
        throw std::invalid_argument("mser_2d delta must be finite and > 0");
    }
    if (min_area < 1 || max_area < min_area) {
        throw std::invalid_argument("mser_2d requires 1 <= min_area <= max_area");
    }
    if (!std::isfinite(max_variation) || max_variation < 0.0) {
        throw std::invalid_argument("mser_2d max_variation must be finite and >= 0");
    }
    if (!std::isfinite(min_diversity) || min_diversity < 0.0 || min_diversity > 1.0) {
        throw std::invalid_argument("mser_2d min_diversity must be in [0, 1]");
    }

    const std::array<std::size_t, 2> shape{height, width};
    const std::size_t n = height * width;

    MserResult result;

    // Bright regions via max-tree
    {
        std::vector<double> vals;
        extract_double_values(data, type, n, vals);
        const auto max_t = run_max_tree_raw(data, type, shape, 1);
        const auto cv = build_canonical_tree(max_t, vals);
        detect_mser_from_tree(
            cv, width, delta, min_area, max_area, max_variation, min_diversity, result.regions);
    }

    // Dark regions via inverted max-tree (min-tree)
    {
        std::vector<double> inv_vals;
        auto inv_buf = build_inverted_buffer(data, type, n, &inv_vals);
        const auto min_t = run_max_tree_raw(inv_buf.data(), type, shape, 1);
        const auto cv = build_canonical_tree(min_t, inv_vals);
        detect_mser_from_tree(
            cv, width, delta, min_area, max_area, max_variation, min_diversity, result.regions);
    }

    return result;
}

} // namespace slimcv
