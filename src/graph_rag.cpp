#include "slimcv/graph_rag.hpp"
#include "execution.hpp"
#include "graph_rag_internal.hpp"
#include "graph_rag_workspace.hpp"
#include "numpy_pairwise.hpp"
#include "simd_graph_rag_avx2.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <tuple>
#include <type_traits>

namespace slimcv::graph_rag {
#ifdef SLIMCV_AVX2
void central_msbfs_batches_avx2(std::size_t nodes, const std::uint32_t* offsets,
    const std::uint32_t* neighbors, const std::size_t* batches, const std::uint32_t* sources,
    std::size_t begin, std::size_t end, std::uint64_t* totals);
bool skyline_cholesky_avx2(std::size_t nodes,
                           const std::size_t* sky_first,
                           const std::size_t* sky_offsets,
                           double* sky,
                           double* inv_diag);
void skyline_solve_avx2(std::size_t nodes,
                        const std::size_t* sky_first,
                        const std::size_t* sky_offsets,
                        const double* sky,
                        const double* inv_diag,
                        const double* x,
                        double* y);
#endif
namespace {

unsigned ctz64(std::uint64_t x) {
    return static_cast<unsigned>(std::countr_zero(x));
}

unsigned popcount64(std::uint64_t x) {
    return static_cast<unsigned>(std::popcount(x));
}

template<class Vertex>
void central_msbfs_batches_scalar(
    std::size_t nodes,
    const std::uint32_t* offsets,
    const Vertex* neighbors,
    const std::size_t* batch_offsets,
    const Vertex* batch_sources,
    std::size_t batch_begin,
    std::size_t batch_end,
    std::uint64_t* local_totals) {
    const std::size_t n_words = (nodes + 63) / 64;
    FrontierWorkspace<Word512, Vertex, 3, 1> workspace(nodes);
    Word512* const seen = workspace.waves;
    Word512* cur = seen + nodes;
    Word512* next = cur + nodes;
    Vertex* const active_arr = workspace.active;
    auto* const touched_bits = workspace.masks;

    for (std::size_t batch = batch_begin; batch < batch_end; ++batch) {
        if (batch > batch_begin) {
            std::fill_n(seen, nodes, Word512{});
        }
        std::size_t active_count = 0;
        const std::size_t b_start = batch_offsets[batch];
        const std::size_t b_end = batch_offsets[batch + 1];
        for (std::size_t s = 0; s < b_end - b_start; ++s) {
            const Vertex v = batch_sources[b_start + s];
            const std::uint64_t bit = std::uint64_t{1} << (s & 63);
            seen[v].w[s >> 6] |= bit;
            cur[v].w[s >> 6] = bit;
            active_arr[active_count++] = v;
        }

        for (std::uint64_t level = 1; active_count != 0; ++level) {
            for (std::size_t ai = 0; ai < active_count; ++ai) {
                const Vertex u = active_arr[ai];
                const Word512 wave = cur[u];
                cur[u] = Word512{};
                const std::uint32_t row_end = offsets[u + 1];
                for (std::uint32_t k = offsets[u]; k < row_end; ++k) {
                    const Vertex v = neighbors[k];
                    Word512& n = next[v];
                    for (std::size_t j = 0; j < 8; ++j) {
                        n.w[j] |= wave.w[j];
                    }
                    touched_bits[v >> 6] |= (std::uint64_t{1} << (v & 63));
                }
            }
            active_count = 0;
            for (std::size_t w = 0; w < n_words; ++w) {
                std::uint64_t tb = touched_bits[w];
                if (!tb) continue;
                touched_bits[w] = 0;
                while (tb) {
                    const unsigned bit = ctz64(tb);
                    tb &= tb - 1;
                    const std::size_t v = (w << 6) + bit;
                    const Word512 nxt = next[v];
                    Word512& sn = seen[v];
                    Word512 diff{};
                    std::uint64_t any = 0;
                    for (std::size_t j = 0; j < 8; ++j) {
                        diff.w[j] = nxt.w[j] & ~sn.w[j];
                        any |= diff.w[j];
                    }
                    next[v] = diff;
                    if (any) {
                        std::uint64_t pop = 0;
                        for (std::size_t j = 0; j < 8; ++j) {
                            sn.w[j] |= diff.w[j];
                            pop += popcount64(diff.w[j]);
                        }
                        active_arr[active_count++] = static_cast<Vertex>(v);
                        local_totals[v] += level * pop;
                    }
                }
            }
            std::swap(cur, next);
        }
    }
}

struct AdjacencyFootprint {
    std::array<std::ptrdiff_t, 13> offsets{};
    std::size_t size = 0;
    bool prepared = false;
};

void prepare_footprint(AdjacencyFootprint& footprint, int depth, int conn,
                       std::ptrdiff_t plane_stride, std::ptrdiff_t row_stride,
                       int zlo, int zhi, int ylo, int yhi, int xlo, int xhi) {
    auto& offsets = footprint.offsets;
    auto last_offset = offsets.begin();
    // Keep the earliest footprint position when reflection
    // makes several offsets point to the same forward voxel.
    for (int dz = -depth; dz <= depth; ++dz) {
        for (int dy = -1; dy <= 1; ++dy) {
            const auto base = std::clamp(dz, zlo, zhi) * plane_stride +
                              std::clamp(dy, ylo, yhi) * row_stride;
            if (base < 0) continue;
            for (int dx = -1; dx <= 1; ++dx) {
                if (std::abs(dz) + std::abs(dy) + std::abs(dx) > conn) continue;
                const auto offset = base + std::clamp(dx, xlo, xhi);
                if (offset > 0 && std::find(offsets.begin(), last_offset, offset) == last_offset) {
                    *last_offset++ = offset;
                }
            }
        }
    }
    footprint.size = static_cast<std::size_t>(last_offset - offsets.begin());
    footprint.prepared = true;
}

struct AdjacencyTable {
    std::array<std::array<std::array<AdjacencyFootprint, 3>, 4>, 4> entries;
    int depth;
    int conn;
    std::ptrdiff_t plane_stride;
    std::ptrdiff_t row_stride;

    const AdjacencyFootprint& get(int zlo, int zhi, int ylo, int yhi,
                                  int xlo, int xhi, int x_face) {
        auto& fp = entries[2 * zhi - zlo][2 * yhi - ylo][x_face];
        if (!fp.prepared) {
            prepare_footprint(fp, depth, conn, plane_stride, row_stride,
                              zlo, zhi, ylo, yhi, xlo, xhi);
        }
        return fp;
    }
};

// A radius-one reflect or nearest footprint has identical boundary samples.
// The footprint order matches C-order ndimage traversal.
template<class LabelT, class Visit>
void neighborhoods(const LabelT* labels, const std::vector<std::size_t>& shape,
                   int connectivity, Visit visit) {
    if (shape.empty() || shape.size() > 3) {
        throw std::invalid_argument("RAG shape must have one to three axes");
    }
    std::array<std::size_t, 3> extents{1, 1, 1};
    std::copy(shape.rbegin(), shape.rend(), extents.rbegin());
    const auto [planes, height, width] = extents;
    if (!planes || !height || !width) {
        return;
    }
    if (height > std::numeric_limits<std::size_t>::max() / width ||
        planes > std::numeric_limits<std::size_t>::max() / (height * width)) {
        throw std::invalid_argument("RAG shape overflows");
    }
    const auto plane_size = height * width;
    connectivity = std::max(1, connectivity);
    std::vector<std::array<int, 3>> offsets;
    const int dz_max = shape.size() == 3 ? 1 : 0;
    const int dy_max = shape.size() >= 2 ? 1 : 0;
    for (int dz = -dz_max; dz <= dz_max; ++dz) {
        for (int dy = -dy_max; dy <= dy_max; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                const int distance = std::abs(dz) + std::abs(dy) + std::abs(dx);
                if (distance && distance <= connectivity) {
                    offsets.push_back({dz, dy, dx});
                }
            }
        }
    }
    for (std::size_t z = 0, i = 0; z < planes; ++z) {
        const std::array<std::size_t, 3> base{
            (z - (z != 0)) * plane_size, z * plane_size,
            (z + (z + 1 < planes)) * plane_size};
        for (std::size_t y = 0; y < height; ++y) {
            const std::array<std::size_t, 3> row{
                (y - (y != 0)) * width, y * width, (y + (y + 1 < height)) * width};
            std::array<std::size_t, 26> starts{};
            std::size_t n = 0;
            for (const auto& off : offsets) {
                starts[n++] = base[static_cast<std::size_t>(1 + off[0])] +
                              row[static_cast<std::size_t>(1 + off[1])];
            }
            for (std::size_t x = 0; x < width; ++x, ++i) {
                const std::array<std::size_t, 3> cols{
                    x - (x != 0), x, x + (x + 1 < width)};
                visit(i, labels[i], [&](auto neighbor) {
                    for (std::size_t j = 0; j < n; ++j) {
                        neighbor(labels[starts[j] + cols[static_cast<std::size_t>(1 + offsets[j][2])]]);
                    }
                });
            }
        }
    }
}

std::size_t root(std::vector<std::size_t>& parents, std::size_t node) {
    while (parents[node] != node) {
        parents[node] = parents[parents[node]];
        node = parents[node];
    }
    return node;
}

using BoundarySink = bool (*)(void* ctx, const BoundarySample* samples, std::size_t count);

template<class LabelT>
void visit_boundary(const LabelT* labels, const std::vector<std::size_t>& shape,
                    int connectivity, BoundarySink lower_sink, void* lower_ctx,
                    BoundarySink upper_sink, void* upper_ctx) {
    BoundarySample low_buf[256];
    BoundarySample high_buf[256];
    std::size_t low_n = 0;
    std::size_t high_n = 0;
    bool aborted = false;
    auto emit = [&](std::size_t i, LabelT center, LabelT low, LabelT high) {
        if (low != center) {
            low_buf[low_n++] = BoundarySample{{static_cast<Label>(low), static_cast<Label>(center)}, i};
            if (low_n == 256) {
                if (!lower_sink(lower_ctx, low_buf, 256)) {
                    aborted = true;
                    return;
                }
                low_n = 0;
            }
        }
        if (high != center) {
            high_buf[high_n++] = BoundarySample{{static_cast<Label>(center), static_cast<Label>(high)}, i};
            if (high_n == 256) {
                if (!upper_sink(upper_ctx, high_buf, 256)) {
                    aborted = true;
                    return;
                }
                high_n = 0;
            }
        }
    };
    if (shape.size() == 2 && shape[0] && shape[1] &&
        shape[0] <= std::numeric_limits<std::size_t>::max() / shape[1]) {
        const auto height = shape[0];
        const auto width = shape[1];
        const auto scan = [&](auto diagonal) {
            for (std::size_t y = 0; y < height && !aborted; ++y) {
                const auto* current = labels + y * width;
                const auto* above = y > 0 ? current - width : current;
                const auto* below = y + 1 < height ? current + width : current;
                auto vertical = [&](std::size_t x) {
                    return std::minmax(current[x], above[x]);
                };
                auto extrema = [&](std::size_t x) {
                    const auto bounds = vertical(x);
                    return std::make_pair(std::min(bounds.first, below[x]),
                                          std::max(bounds.second, below[x]));
                };
                auto middle = extrema(0);
                auto previous = middle;
                for (std::size_t x = 0; x < width; ++x) {
                    const auto right = x + (x + 1 < width);
                    const auto next = extrema(right);
                    const auto left = x - (x > 0);
                    auto low = middle.first;
                    auto high = middle.second;
                    if constexpr (decltype(diagonal)::value) {
                        low = std::min(low, std::min(previous.first, next.first));
                        high = std::max(high, std::max(previous.second, next.second));
                    } else {
                        low = std::min(low, std::min(current[left], current[right]));
                        high = std::max(high, std::max(current[left], current[right]));
                    }
                    emit(y * width + x, current[x], low, high);
                    if (aborted) break;
                    previous = middle;
                    middle = next;
                }
            }
        };
        if (connectivity >= 2) scan(std::true_type{});
        else scan(std::false_type{});
        if (!aborted && low_n) aborted = !lower_sink(lower_ctx, low_buf, low_n);
        if (!aborted && high_n) upper_sink(upper_ctx, high_buf, high_n);
        return;
    }
    neighborhoods(labels, shape, connectivity, [&](std::size_t i, LabelT center, auto visit) {
        if (aborted) return;
        LabelT low = center;
        LabelT high = center;
        visit([&](LabelT neighbor) {
            low = std::min(low, neighbor);
            high = std::max(high, neighbor);
        });
        emit(i, center, low, high);
    });
    if (!aborted && low_n) aborted = !lower_sink(lower_ctx, low_buf, low_n);
    if (!aborted && high_n) upper_sink(upper_ctx, high_buf, high_n);
}

std::size_t edge_slot(const Edge& key, const std::vector<std::size_t>& table,
                      const std::vector<BoundaryEdge>& edges) {
    auto hash = static_cast<std::uint64_t>(edge_hash(key));
    hash = (hash ^ (hash >> 30)) * 0xbf58476d1ce4e5b9ULL;
    hash = (hash ^ (hash >> 27)) * 0x94d049bb133111ebULL;
    std::size_t slot = (hash ^ (hash >> 31)) & (table.size() - 1);
    while (table[slot]) {
        if (edge_equal(edges[table[slot] - 1].edge, key)) break;
        slot = (slot + 1) & (table.size() - 1);
    }
    return slot;
}

std::size_t find_or_insert_edge(const Edge& key, std::vector<std::size_t>& table,
                                std::vector<BoundaryEdge>& edges,
                                std::vector<double>* abs_sums, bool& inserted) {
    if (edges.size() == table.size() / 2) {
        table.assign(table.size() * 2, 0);
        for (std::size_t n = 0; n < edges.size(); ++n) {
            table[edge_slot(edges[n].edge, table, edges)] = n + 1;
        }
    }
    const auto slot = edge_slot(key, table, edges);
    if (!table[slot]) {
        edges.push_back({key, 0, 0.0});
        if (abs_sums) abs_sums->push_back(0.0);
        table[slot] = edges.size();
        inserted = true;
        return edges.size() - 1;
    }
    inserted = false;
    return table[slot] - 1;
}

void sort_boundary_edges(std::vector<BoundaryEdge>& edges) {
    std::sort(edges.begin(), edges.end(), [](const auto& a, const auto& b) {
        return std::tie(a.edge.first, a.edge.second) < std::tie(b.edge.first, b.edge.second);
    });
}

struct BoundaryExactContext {
    const void* values;
    bool is_float32;
    double limit;
    bool inexact = false;
    std::vector<BoundaryEdge> edges;
    std::vector<double> abs_sums;
    std::vector<std::size_t> table;

    BoundaryExactContext(const void* values_ptr, bool f32)
        : values(values_ptr), is_float32(f32),
          limit(f32 ? 0x1p16 : 0x1p45), table(64, 0) {}
};

bool boundary_exact_sink(void* ctx_ptr, const BoundarySample* samples, std::size_t count) {
    auto* ctx = static_cast<BoundaryExactContext*>(ctx_ptr);
    for (std::size_t i = 0; i < count; ++i) {
        const auto& sample = samples[i];
        const double value = ctx->is_float32
            ? static_cast<double>(static_cast<const float*>(ctx->values)[sample.pixel])
            : static_cast<const double*>(ctx->values)[sample.pixel];
        const double abs_val = std::abs(value);
        if (!(abs_val < ctx->limit) || std::trunc(256.0 * value) != 256.0 * value) {
            ctx->inexact = true;
            return false;
        }
        bool inserted = false;
        const auto idx = find_or_insert_edge(sample.edge, ctx->table, ctx->edges, &ctx->abs_sums, inserted);
        ctx->abs_sums[idx] += abs_val;
        if (ctx->abs_sums[idx] >= ctx->limit) {
            ctx->inexact = true;
            return false;
        }
        auto& edge = ctx->edges[idx];
        edge.total = edge.count ? edge.total + value : value;
        ++edge.count;
    }
    return true;
}

bool finish_boundary_exact(BoundaryExactContext& ctx, std::vector<BoundaryEdge>& result) {
    if (ctx.inexact) return false;
    sort_boundary_edges(ctx.edges);
    if (result.empty()) {
        result = std::move(ctx.edges);
    } else {
        result.insert(result.end(), ctx.edges.begin(), ctx.edges.end());
    }
    return true;
}

struct LegacyBoundaryContext {
    const double* values;
    bool single_precision;
    std::vector<BoundaryEdge> edges;
    std::vector<std::size_t> table;
    std::vector<BoundarySample> upper;

    LegacyBoundaryContext(const double* v, bool sp)
        : values(v), single_precision(sp), table(64, 0) {}

    void accumulate(const BoundarySample& sample) {
        bool inserted = false;
        const auto idx = find_or_insert_edge(sample.edge, table, edges, nullptr, inserted);
        auto& weight = edges[idx];
        const double value = values[sample.pixel];
        const double total = weight.count ? weight.total + value : value;
        ++weight.count;
        weight.total = single_precision ? static_cast<double>(static_cast<float>(total)) : total;
    }
};

bool legacy_boundary_lo_sink(void* ctx_ptr, const BoundarySample* samples, std::size_t count) {
    auto* ctx = static_cast<LegacyBoundaryContext*>(ctx_ptr);
    for (std::size_t i = 0; i < count; ++i) ctx->accumulate(samples[i]);
    return true;
}

bool legacy_boundary_hi_sink(void* ctx_ptr, const BoundarySample* samples, std::size_t count) {
    auto* ctx = static_cast<LegacyBoundaryContext*>(ctx_ptr);
    ctx->upper.insert(ctx->upper.end(), samples, samples + count);
    return true;
}

void copy_boundary_value(const void* values, void* output, std::size_t pixel,
                         std::size_t pos, std::size_t elem_size) {
    std::memmove(static_cast<std::byte*>(output) + pos * elem_size,
                static_cast<const std::byte*>(values) + pixel * elem_size, elem_size);
}

bool count_samples_sink(void* ctx, const BoundarySample*, std::size_t count) {
    *static_cast<std::size_t*>(ctx) += count;
    return true;
}

struct WriteBoundaryState {
    const void* values;
    void* low;
    void* high;
    void* output;
    std::size_t cursor;
    std::size_t end;
    std::size_t elem_size;
    bool wide;
};

bool write_boundary_chunk(void* ctx, const BoundarySample* samples, std::size_t count) {
    auto* state = static_cast<WriteBoundaryState*>(ctx);
    if (count > state->end - state->cursor) {
        throw std::invalid_argument("RAG boundary samples changed");
    }
    const auto base = state->cursor;
    if (state->wide) {
        auto* first = static_cast<std::int64_t*>(state->low) + base;
        auto* second = static_cast<std::int64_t*>(state->high) + base;
        for (std::size_t i = 0; i < count; ++i) {
            first[i] = static_cast<std::int64_t>(samples[i].edge.first);
            second[i] = static_cast<std::int64_t>(samples[i].edge.second);
        }
    } else {
        auto* first = static_cast<std::int32_t*>(state->low) + base;
        auto* second = static_cast<std::int32_t*>(state->high) + base;
        for (std::size_t i = 0; i < count; ++i) {
            first[i] = static_cast<std::int32_t>(samples[i].edge.first);
            second[i] = static_cast<std::int32_t>(samples[i].edge.second);
        }
    }
    for (std::size_t i = 0; i < count; ++i) {
        copy_boundary_value(state->values, state->output, samples[i].pixel, base + i,
                            state->elem_size);
    }
    state->cursor += count;
    return true;
}

struct BoundaryExtractContext {
    BoundaryExtract out;
    std::vector<BoundaryEdge> edges;
    std::vector<std::size_t> table;
    Label max_high = 0;
    bool has_samples = false;

    BoundaryExtractContext() : table(64, 0) {}

    void record(const BoundarySample* samples, std::size_t count,
                std::vector<Label>& first, std::vector<Label>& second,
                std::vector<std::size_t>& pixels) {
        const auto old = first.size();
        first.resize(old + count);
        second.resize(old + count);
        pixels.resize(old + count);
        for (std::size_t i = 0; i < count; ++i) {
            const auto& sample = samples[i];
            first[old + i] = sample.edge.first;
            second[old + i] = sample.edge.second;
            pixels[old + i] = sample.pixel;
            if (sample.edge.second < 0 || sample.edge.first < 0) {
                throw std::invalid_argument("RAG label cannot be negative");
            }
            if (!has_samples || sample.edge.second > max_high) {
                max_high = sample.edge.second;
                has_samples = true;
            }
            bool inserted = false;
            const auto idx = find_or_insert_edge(sample.edge, table, edges, nullptr, inserted);
            ++edges[idx].count;
        }
    }
};

bool extract_lo_sink(void* ctx_ptr, const BoundarySample* samples, std::size_t count) {
    auto* ctx = static_cast<BoundaryExtractContext*>(ctx_ptr);
    ctx->record(samples, count, ctx->out.lo_first, ctx->out.lo_second, ctx->out.lo_pixels);
    return true;
}

bool extract_hi_sink(void* ctx_ptr, const BoundarySample* samples, std::size_t count) {
    auto* ctx = static_cast<BoundaryExtractContext*>(ctx_ptr);
    ctx->record(samples, count, ctx->out.hi_first, ctx->out.hi_second, ctx->out.hi_pixels);
    return true;
}

BoundaryExtract finish_boundary_extract(BoundaryExtractContext& ctx) {
    sort_boundary_edges(ctx.edges);
    ctx.out.edge_first.resize(ctx.edges.size());
    ctx.out.edge_second.resize(ctx.edges.size());
    ctx.out.edge_counts.resize(ctx.edges.size());
    for (std::size_t i = 0; i < ctx.edges.size(); ++i) {
        ctx.out.edge_first[i] = ctx.edges[i].edge.first;
        ctx.out.edge_second[i] = ctx.edges[i].edge.second;
        ctx.out.edge_counts[i] = ctx.edges[i].count;
    }
    ctx.out.extent = ctx.has_samples ? static_cast<std::size_t>(ctx.max_high) + 1 : 0;
    return std::move(ctx.out);
}

struct CsrCountContext {
    std::vector<std::size_t> lo_counts;
    std::vector<std::size_t> hi_counts;
    std::size_t total = 0;
    std::size_t label_bound = std::size_t{1} << 24;
    Label max_high = 0;
    bool has_samples = false;

    void record(const BoundarySample* samples, std::size_t count, std::vector<std::size_t>& target) {
        for (std::size_t i = 0; i < count; ++i) {
            const auto& s = samples[i];
            if (s.edge.first < 0 || s.edge.second < 0) {
                throw std::invalid_argument("RAG label cannot be negative");
            }
            if (static_cast<std::uint64_t>(s.edge.first) >= label_bound ||
                static_cast<std::uint64_t>(s.edge.second) >= label_bound) {
                throw std::invalid_argument("RAG label exceeds CSR extent bound");
            }
            const auto row = static_cast<std::size_t>(s.edge.first);
            if (row >= target.size()) {
                const auto cap = std::min(label_bound,
                                          std::max(row + 1, std::max(lo_counts.size(), hi_counts.size()) * 2));
                lo_counts.resize(cap, 0);
                hi_counts.resize(cap, 0);
            }
            ++target[row];
            ++total;
            if (!has_samples || s.edge.second > max_high) {
                max_high = s.edge.second;
                has_samples = true;
            }
        }
    }
};

bool csr_count_lo_sink(void* ctx_ptr, const BoundarySample* samples, std::size_t count) {
    auto* ctx = static_cast<CsrCountContext*>(ctx_ptr);
    ctx->record(samples, count, ctx->lo_counts);
    return true;
}

bool csr_count_hi_sink(void* ctx_ptr, const BoundarySample* samples, std::size_t count) {
    auto* ctx = static_cast<CsrCountContext*>(ctx_ptr);
    ctx->record(samples, count, ctx->hi_counts);
    return true;
}

struct CsrFillState {
    const void* values;
    std::size_t* cursors;
    const std::size_t* bounds;
    std::size_t extent;
    void* indices_out;
    void* data_out;
    std::size_t elem_size;
    bool wide;

    template<class IndexT>
    bool write_typed(const BoundarySample* samples, std::size_t count) {
        auto* idx = static_cast<IndexT*>(indices_out);
        for (std::size_t i = 0; i < count; ++i) {
            const auto& s = samples[i];
            if (s.edge.first < 0 || s.edge.second < 0 ||
                static_cast<std::uint64_t>(s.edge.first) >= extent ||
                static_cast<std::uint64_t>(s.edge.second) >= extent) {
                throw std::invalid_argument("RAG boundary samples changed");
            }
            const auto row = static_cast<std::size_t>(s.edge.first);
            const auto pos = cursors[row]++;
            if (pos >= bounds[row]) {
                throw std::invalid_argument("RAG boundary samples changed");
            }
            idx[pos] = static_cast<IndexT>(s.edge.second);
            copy_boundary_value(values, data_out, s.pixel, pos, elem_size);
        }
        return true;
    }

    bool write(const BoundarySample* samples, std::size_t count) {
        return wide ? write_typed<std::int64_t>(samples, count)
                    : write_typed<std::int32_t>(samples, count);
    }
};

template<class LabelT>
void write_boundary_values_erased(const LabelT* labels, const void* values,
    const std::vector<std::size_t>& shape, int connectivity, std::array<std::size_t, 2> counts,
    void* low, void* high, void* output, std::size_t elem_size, bool wide) {
    WriteBoundaryState lower_state{values, low, high, output, 0, counts[0], elem_size, wide};
    WriteBoundaryState upper_state{values, low, high, output, counts[0], counts[0] + counts[1], elem_size, wide};
    visit_boundary<LabelT>(labels, shape, connectivity,
                           &write_boundary_chunk, &lower_state,
                           &write_boundary_chunk, &upper_state);
    if (lower_state.cursor != counts[0] || upper_state.cursor != counts[0] + counts[1]) {
        throw std::invalid_argument("RAG boundary samples changed");
    }
}

bool csr_fill_sink(void* ctx_ptr, const BoundarySample* samples, std::size_t count) {
    return static_cast<CsrFillState*>(ctx_ptr)->write(samples, count);
}

struct CsrExtractSinkState {
    BoundaryCsrSamples* state;
    bool is_hi;
};

bool csr_extract_sink(void* ctx_ptr, const BoundarySample* samples, std::size_t count) {
    auto* ctx = static_cast<CsrExtractSinkState*>(ctx_ptr);
    for (std::size_t i = 0; i < count; ++i) {
        if (!record_csr_sample(samples[i].edge.first, samples[i].edge.second,
                               samples[i].pixel, ctx->is_hi, *ctx->state)) {
            return false;
        }
    }
    return true;
}

BoundaryCsrLayout build_csr_layout(const std::vector<std::size_t>& lo_counts,
                                   const std::vector<std::size_t>& hi_counts,
                                   Label max_high, bool has_samples, std::size_t total) {
    BoundaryCsrLayout out;
    out.total = total;
    if (!has_samples) return out;
    out.extent = static_cast<std::size_t>(max_high) + 1;
    out.indptr.resize(out.extent + 1, 0);
    out.lo_cursor.resize(out.extent, 0);
    out.hi_cursor.resize(out.extent, 0);
    std::size_t running = 0;
    for (std::size_t r = 0; r < out.extent; ++r) {
        const std::size_t lo_c = r < lo_counts.size() ? lo_counts[r] : 0;
        const std::size_t hi_c = r < hi_counts.size() ? hi_counts[r] : 0;
        out.lo_cursor[r] = running;
        out.hi_cursor[r] = running + lo_c;
        running += lo_c + hi_c;
        out.indptr[r + 1] = running;
    }
    return out;
}

bool append_samples_sink(void* ctx_ptr, const BoundarySample* samples, std::size_t count) {
    auto* out = static_cast<std::vector<BoundarySample>*>(ctx_ptr);
    out->insert(out->end(), samples, samples + count);
    return true;
}

template<class IndexT, class ValueT>
void scatter_strip_typed(const BoundaryCsrSamples& strip,
                         std::vector<std::size_t>& lo_cur,
                         std::vector<std::size_t>& hi_cur,
                         const ValueT* values, IndexT* indices_out, ValueT* data_out) {
    if (strip.compact) {
        for (const auto& s : strip.lo_compact) {
            const auto pos = lo_cur[s.first]++;
            indices_out[pos] = static_cast<IndexT>(s.second);
            data_out[pos] = values[s.pixel];
        }
        for (const auto& s : strip.hi_compact) {
            const auto pos = hi_cur[s.first]++;
            indices_out[pos] = static_cast<IndexT>(s.second);
            data_out[pos] = values[s.pixel];
        }
    } else {
        for (const auto& s : strip.lo_samples) {
            const auto pos = lo_cur[static_cast<std::size_t>(s.edge.first)]++;
            indices_out[pos] = static_cast<IndexT>(s.edge.second);
            data_out[pos] = values[s.pixel];
        }
        for (const auto& s : strip.hi_samples) {
            const auto pos = hi_cur[static_cast<std::size_t>(s.edge.first)]++;
            indices_out[pos] = static_cast<IndexT>(s.edge.second);
            data_out[pos] = values[s.pixel];
        }
    }
}

template<class IndexT>
void scatter_strips_index(BoundaryCsrStrips& strips, const void* values,
                          std::size_t elem_size, void* indptr_out,
                          void* indices_out, void* data_out) {
    auto* ptr = static_cast<IndexT*>(indptr_out);
    for (std::size_t i = 0; i <= strips.layout.extent; ++i) {
        ptr[i] = static_cast<IndexT>(strips.layout.indptr[i]);
    }
    auto* idx_out = static_cast<IndexT*>(indices_out);
    auto scatter_typed = [&](auto* out_ptr, const auto* src_ptr) {
        const std::size_t n_strips = strips.strips.size();
        if (n_strips > 1 && strips.layout.lo_cursor.empty()) {
            detail::partition(n_strips, static_cast<int>(n_strips),
                              [&](std::size_t begin, std::size_t end, std::size_t) {
                for (std::size_t t = begin; t < end; ++t) {
                    scatter_strip_typed(strips.strips[t], strips.strips[t].lo_counts,
                                        strips.strips[t].hi_counts, src_ptr, idx_out, out_ptr);
                }
            });
        } else {
            for (std::size_t t = 0; t < n_strips; ++t) {
                scatter_strip_typed(strips.strips[t], strips.layout.lo_cursor,
                                    strips.layout.hi_cursor, src_ptr, idx_out, out_ptr);
            }
        }
    };
    if (elem_size == 8) {
        scatter_typed(static_cast<std::uint64_t*>(data_out), static_cast<const std::uint64_t*>(values));
    } else if (elem_size == 4) {
        scatter_typed(static_cast<std::uint32_t*>(data_out), static_cast<const std::uint32_t*>(values));
    } else if (elem_size == 2) {
        scatter_typed(static_cast<std::uint16_t*>(data_out), static_cast<const std::uint16_t*>(values));
    } else if (elem_size == 1) {
        scatter_typed(static_cast<std::uint8_t*>(data_out), static_cast<const std::uint8_t*>(values));
    } else {
        throw std::invalid_argument("Unsupported RAG boundary element size");
    }
}

} // namespace

template<class LabelT>
std::vector<Edge> adjacency(const LabelT* labels, const std::vector<std::size_t>& shape,
                            int connectivity) {
    if (shape.empty() || shape.size() > 3) {
        throw std::invalid_argument("RAG shape must have one to three axes");
    }
    std::array<std::size_t, 3> extents{1, 1, 1};
    std::copy(shape.rbegin(), shape.rend(), extents.rbegin());
    const auto [planes, height, width] = extents;
    if (!planes || !height || !width) return {};
    using Offset = std::ptrdiff_t;
    constexpr auto limit = static_cast<std::size_t>(std::numeric_limits<Offset>::max());
    if (height > limit / width || planes > limit / (height * width)) {
        throw std::invalid_argument("RAG shape overflows");
    }
    if (shape.size() == 1) {
        EdgeSet edge_set;
        for (std::size_t x = 1; x < width; ++x) edge_set.add(labels[x - 1], labels[x]);
        return std::move(edge_set.edges);
    }
    const auto row_stride = static_cast<Offset>(width);
    const auto plane_stride = static_cast<Offset>(height * width);
    const auto conn = std::max(1, connectivity);
    const int depth = shape.size() == 3 ? 1 : 0;
    const bool use_avx2 = has_avx2();
    (void)use_avx2;
    const bool is_2d = shape.size() == 2;
    const bool diagonal = conn >= 2;

    auto scan_range = [&](std::size_t z_begin, std::size_t z_end,
                          std::size_t y_begin, std::size_t y_end, EdgeSet& edge_set) {
        AdjacencyTable footprints{{}, depth, conn, plane_stride, row_stride};
        for (std::size_t z = z_begin; z < z_end; ++z) {
            const int zlo = z == 0 ? 0 : -1;
            const int zhi = z + 1 == planes ? 0 : 1;
            for (std::size_t y = y_begin; y < y_end; ++y) {
                const int ylo = y == 0 ? 0 : -1;
                const int yhi = y + 1 == height ? 0 : 1;
                const auto* row = labels + (z * height + y) * width;
                const auto scan = [&](std::size_t first, std::size_t end, int xlo, int xhi, int x_face) {
                    const auto& footprint = footprints.get(zlo, zhi, ylo, yhi, xlo, xhi, x_face);
                    for (auto x = first; x < end; ++x) {
                        const auto* pixel = row + x;
                        for (std::size_t i = 0; i < footprint.size; ++i) {
                            edge_set.add(*pixel, pixel[footprint.offsets[i]]);
                        }
                    }
                };
                scan(0, 1, 0, width > 1 ? 1 : 0, 0);
                if (width > 2) {
                    if (is_2d && y + 1 < height) {
                        const auto* below = row + width;
#ifdef SLIMCV_AVX2
                        if (use_avx2) {
                            adjacency_scan_row_avx2(row, below, width, diagonal, edge_set);
                        } else
#endif
                        {
                            const std::size_t x_limit = width - 1;
                            for (std::size_t x = 1; x < x_limit; ++x) {
                                const auto c = row[x];
                                if (diagonal) {
                                    if (!(c == row[x + 1] && c == below[x - 1] &&
                                          c == below[x] && c == below[x + 1])) {
                                        edge_set.add(c, row[x + 1]);
                                        edge_set.add(c, below[x - 1]);
                                        edge_set.add(c, below[x]);
                                        edge_set.add(c, below[x + 1]);
                                    }
                                } else {
                                    if (!(c == row[x + 1] && c == below[x])) {
                                        edge_set.add(c, row[x + 1]);
                                        edge_set.add(c, below[x]);
                                    }
                                }
                            }
                        }
                    } else {
                        scan(1, width - 1, -1, 1, 1);
                    }
                }
                if (width > 1) scan(width - 1, width, -1, 0, 2);
            }
        }
    };

    if (is_2d && height >= 2) {
        const int workers = std::min<int>(
            detail::active_workers(4 * height * width),
            static_cast<int>(height));
        if (workers > 1) {
            std::vector<EdgeSet> strip_sets(static_cast<std::size_t>(workers));
            detail::partition(height, workers, [&](std::size_t y_begin, std::size_t y_end, std::size_t tid) {
                if (y_begin < y_end) {
                    scan_range(0, 1, y_begin, y_end, strip_sets[tid]);
                }
            });
            EdgeSet merged = std::move(strip_sets[0]);
            for (int t = 1; t < workers; ++t) {
                for (const auto& edge : strip_sets[static_cast<std::size_t>(t)].edges) {
                    merged.add(edge.first, edge.second);
                }
            }
            return std::move(merged.edges);
        }
    }

    EdgeSet edge_set;
    scan_range(0, planes, 0, height, edge_set);
    return std::move(edge_set.edges);
}

template<class LabelT, class PixelT>
std::vector<RegionColor> region_colors(const LabelT* labels, const PixelT* rgb,
                                       std::size_t size, std::size_t label_count) {
    std::vector<RegionColor> regions(label_count);
    for (std::size_t i = 0; i < label_count; ++i) regions[i].label = static_cast<Label>(i);
    constexpr bool integer = std::is_same_v<PixelT, std::uint8_t>;
    if constexpr (integer) {
        const int workers = detail::active_workers(3 * size);
        if (workers > 1 && label_count > 0 && size >= 4 * label_count * static_cast<std::size_t>(workers)) {
            std::vector<std::vector<std::size_t>> t_counts(static_cast<std::size_t>(workers));
            std::vector<std::vector<std::array<std::uint64_t, 3>>> t_totals(static_cast<std::size_t>(workers));
            std::vector<std::uint8_t> t_bad(static_cast<std::size_t>(workers), 0);
            detail::partition(size, workers, [&](std::size_t begin, std::size_t end, std::size_t tid) {
                auto& counts = t_counts[tid];
                auto& totals = t_totals[tid];
                counts.assign(label_count, 0);
                totals.assign(label_count, {0, 0, 0});
                for (std::size_t i = begin; i < end; ++i) {
                    const auto label = static_cast<std::size_t>(labels[i]);
                    if (label >= label_count) {
                        t_bad[tid] = 1;
                        return;
                    }
                    ++counts[label];
                    const PixelT* p = rgb + 3 * i;
                    auto& dst = totals[label];
                    dst[0] += p[0];
                    dst[1] += p[1];
                    dst[2] += p[2];
                }
            });
            for (int t = 0; t < workers; ++t) {
                if (t_bad[static_cast<std::size_t>(t)]) {
                    throw std::invalid_argument("RAG label out of range");
                }
            }
            for (std::size_t i = 0; i < label_count; ++i) {
                std::size_t c = 0;
                std::uint64_t s0 = 0, s1 = 0, s2 = 0;
                for (int t = 0; t < workers; ++t) {
                    const auto idx = static_cast<std::size_t>(t);
                    if (t_counts[idx].empty()) continue;
                    c += t_counts[idx][i];
                    s0 += t_totals[idx][i][0];
                    s1 += t_totals[idx][i][1];
                    s2 += t_totals[idx][i][2];
                }
                regions[i].count = c;
                regions[i].total[0] = static_cast<double>(s0);
                regions[i].total[1] = static_cast<double>(s1);
                regions[i].total[2] = static_cast<double>(s2);
            }
            return regions;
        }
    }
    std::vector<std::array<std::uint64_t, 3>> integers(integer ? label_count : 0);
    for (std::size_t i = 0; i < size; ++i) {
        const auto label = static_cast<std::size_t>(labels[i]);
        if (label >= label_count) throw std::invalid_argument("RAG label out of range");
        ++regions[label].count;
        const PixelT* p = rgb + 3 * i;
        if constexpr (integer) {
            auto& dst = integers[label];
            dst[0] += p[0];
            dst[1] += p[1];
            dst[2] += p[2];
        } else {
            auto& dst = regions[label].total;
            dst[0] += p[0];
            dst[1] += p[1];
            dst[2] += p[2];
        }
    }
    if constexpr (integer) {
        for (std::size_t i = 0; i < label_count; ++i) {
            regions[i].total[0] = static_cast<double>(integers[i][0]);
            regions[i].total[1] = static_cast<double>(integers[i][1]);
            regions[i].total[2] = static_cast<double>(integers[i][2]);
        }
    }
    return regions;
}

template<class LabelT, class EdgeT>
bool boundary_exact(const LabelT* labels, const EdgeT* values,
                    const std::vector<std::size_t>& shape, int connectivity,
                    std::vector<BoundaryEdge>& result) {
    BoundaryExactContext ctx(values, std::is_same_v<EdgeT, float>);
    visit_boundary<LabelT>(labels, shape, connectivity,
                           &boundary_exact_sink, &ctx,
                           &boundary_exact_sink, &ctx);
    return finish_boundary_exact(ctx, result);
}

template<class LabelT>
BoundaryCsrStrips extract_boundary_csr_strips(const LabelT* labels,
                                              const std::vector<std::size_t>& shape,
                                              int connectivity, std::size_t slots_hint) {
    BoundaryCsrStrips result;
    const bool is_2d = shape.size() == 2 && shape[0] && shape[1] &&
                       shape[0] <= std::numeric_limits<std::size_t>::max() / shape[1];
    std::size_t total_pixels = 0;
    if (is_2d) {
        total_pixels = shape[0] * shape[1];
    } else {
        total_pixels = 1;
        for (const auto dim : shape) {
            if (dim && total_pixels > std::numeric_limits<std::size_t>::max() / dim) {
                total_pixels = std::numeric_limits<std::size_t>::max();
                break;
            }
            total_pixels *= dim;
        }
    }
    const bool use_compact = total_pixels <= std::numeric_limits<std::uint32_t>::max();
    const auto work = 4 * std::min(total_pixels, std::numeric_limits<std::size_t>::max() / 4);
    const std::size_t bounded_pixels = std::min(total_pixels, std::size_t{1} << 24);
    const std::size_t prop_bound = slots_hint > 0
        ? std::min(slots_hint, std::size_t{1} << 28)
        : std::min<std::size_t>(std::size_t{1} << 24, std::max<std::size_t>(65536, 4 * bounded_pixels));
    const std::size_t count_cap = slots_hint > 0
        ? std::min(prop_bound, std::clamp(work, std::size_t{1} << 16, std::size_t{1} << 24))
        : 0;
    auto init_state = [&](BoundaryCsrSamples& state, std::size_t strip_pixels) {
        state.compact = use_compact;
        state.label_bound = prop_bound;
        if (count_cap > 0) {
            state.lo_counts.assign(count_cap, 0);
            state.hi_counts.assign(count_cap, 0);
        }
        const std::size_t est = std::min<std::size_t>(strip_pixels / 16, 65536);
        if (use_compact) {
            state.lo_compact.reserve(est);
            state.hi_compact.reserve(est);
        } else {
            state.lo_samples.reserve(est);
            state.hi_samples.reserve(est);
        }
    };

    if (is_2d) {
        const std::size_t height = shape[0];
        const std::size_t width = shape[1];
        const bool diagonal = connectivity >= 2;
#ifdef SLIMCV_AVX2
        const bool use_avx2 = has_avx2();
#endif

        const int workers = static_cast<int>(
            std::min(height, static_cast<std::size_t>(detail::active_workers(work))));
        result.strips.resize(static_cast<std::size_t>(workers));

        auto scan_strip = [&](std::size_t y_begin, std::size_t y_end, BoundaryCsrSamples& state) {
            init_state(state, (y_end - y_begin) * width);
            auto scan_pixel = [&](const LabelT* above, const LabelT* current, const LabelT* below,
                                  std::size_t y_offset, std::size_t x) -> bool {
                const std::size_t left = x - (x > 0);
                const std::size_t right = x + (x + 1 < width);
                const auto min3 = [](LabelT a, LabelT b, LabelT c) {
                    return std::min(a, std::min(b, c));
                };
                const auto max3 = [](LabelT a, LabelT b, LabelT c) {
                    return std::max(a, std::max(b, c));
                };
                LabelT low = min3(current[x], above[x], below[x]);
                LabelT high = max3(current[x], above[x], below[x]);
                if (diagonal) {
                    low = std::min(low, std::min(min3(current[left], above[left], below[left]),
                                                 min3(current[right], above[right], below[right])));
                    high = std::max(high, std::max(max3(current[left], above[left], below[left]),
                                                   max3(current[right], above[right], below[right])));
                } else {
                    low = std::min(low, std::min(current[left], current[right]));
                    high = std::max(high, std::max(current[left], current[right]));
                }
                const LabelT center = current[x];
                if (low != center) {
                    if (!record_csr_sample(static_cast<std::int64_t>(low),
                                           static_cast<std::int64_t>(center),
                                           y_offset + x, false, state)) {
                        return false;
                    }
                }
                if (high != center) {
                    if (!record_csr_sample(static_cast<std::int64_t>(center),
                                           static_cast<std::int64_t>(high),
                                           y_offset + x, true, state)) {
                        return false;
                    }
                }
                return true;
            };

            for (std::size_t y = y_begin; y < y_end; ++y) {
                const std::size_t y_offset = y * width;
                const LabelT* current = labels + y_offset;
                const LabelT* above = y > 0 ? current - width : current;
                const LabelT* below = y + 1 < height ? current + width : current;
                if (y == 0 || y + 1 == height) {
                    for (std::size_t x = 0; x < width; ++x) {
                        if (!scan_pixel(above, current, below, y_offset, x)) return;
                    }
                    continue;
                }
                if (!scan_pixel(above, current, below, y_offset, 0)) return;
                if (width > 2) {
#ifdef SLIMCV_AVX2
                    if (use_avx2) {
                        if (!boundary_csr_interior_row_avx2(above, current, below, width,
                                                            y_offset, diagonal, state)) {
                            return;
                        }
                    } else
#endif
                    {
                        const std::size_t limit = width - 1;
                        for (std::size_t x = 1; x < limit; ++x) {
                            const LabelT c = current[x];
                            if (c == current[x - 1] && c == current[x + 1] &&
                                c == above[x] && c == below[x] &&
                                (!diagonal || (c == above[x - 1] && c == above[x + 1] &&
                                               c == below[x - 1] && c == below[x + 1]))) {
                                continue;
                            }
                            if (!scan_pixel(above, current, below, y_offset, x)) return;
                        }
                    }
                }
                if (width > 1) {
                    if (!scan_pixel(above, current, below, y_offset, width - 1)) return;
                }
            }
        };

        if (workers > 1) {
            detail::partition(height, workers, [&](std::size_t y_begin, std::size_t y_end, std::size_t tid) {
                if (y_begin < y_end) {
                    scan_strip(y_begin, y_end, result.strips[tid]);
                }
            });
        } else {
            scan_strip(0, height, result.strips[0]);
        }
    } else {
        result.strips.resize(1);
        init_state(result.strips[0], total_pixels);
        CsrExtractSinkState lo_sink{&result.strips[0], false};
        CsrExtractSinkState hi_sink{&result.strips[0], true};
        visit_boundary<LabelT>(labels, shape, connectivity,
                               &csr_extract_sink, &lo_sink,
                               &csr_extract_sink, &hi_sink);
    }

    std::size_t total = 0;
    Label max_high = 0;
    bool has_samples = false;
    for (const auto& st : result.strips) {
        if (st.has_negative) throw std::invalid_argument("RAG label cannot be negative");
        if (st.overflows_max) throw std::invalid_argument("RAG label exceeds CSR extent bound");
        if (st.exceeds_bound) {
            result.exceeds_bound = true;
            result.layout.extent = (std::size_t{1} << 28) + 1;
            return result;
        }
        total += st.compact ? (st.lo_compact.size() + st.hi_compact.size())
                            : (st.lo_samples.size() + st.hi_samples.size());
        if (st.has_samples) {
            if (!has_samples || st.max_high > max_high) {
                max_high = st.max_high;
                has_samples = true;
            }
        }
    }

    if (result.strips.size() == 1) {
        const auto& st = result.strips[0];
        result.layout = build_csr_layout(st.lo_counts, st.hi_counts, max_high, has_samples, total);
        return result;
    }

    result.layout.total = total;
    if (!has_samples) return result;
    if (max_high == std::numeric_limits<Label>::max() ||
        static_cast<std::uint64_t>(max_high) >= (std::size_t{1} << 28)) {
        throw std::invalid_argument("RAG label exceeds CSR extent bound");
    }
    const std::size_t extent = static_cast<std::size_t>(max_high) + 1;
    result.layout.extent = extent;
    result.layout.indptr.resize(extent + 1, 0);

    const std::size_t n_strips = result.strips.size();
    const bool use_parallel_cursors = extent <= (std::size_t{1} << 22);
    if (use_parallel_cursors) {
        std::size_t running = 0;
        for (std::size_t r = 0; r < extent; ++r) {
            for (std::size_t t = 0; t < n_strips; ++t) {
                auto& lc = result.strips[t].lo_counts;
                if (r < lc.size()) {
                    const std::size_t c = lc[r];
                    lc[r] = running;
                    running += c;
                }
            }
            for (std::size_t t = 0; t < n_strips; ++t) {
                auto& hc = result.strips[t].hi_counts;
                if (r < hc.size()) {
                    const std::size_t c = hc[r];
                    hc[r] = running;
                    running += c;
                }
            }
            result.layout.indptr[r + 1] = running;
        }
    } else {
        result.layout.lo_cursor.resize(extent, 0);
        result.layout.hi_cursor.resize(extent, 0);
        std::size_t running = 0;
        for (std::size_t r = 0; r < extent; ++r) {
            std::size_t lo_c = 0;
            std::size_t hi_c = 0;
            for (std::size_t t = 0; t < n_strips; ++t) {
                const auto& st = result.strips[t];
                lo_c += r < st.lo_counts.size() ? st.lo_counts[r] : 0;
                hi_c += r < st.hi_counts.size() ? st.hi_counts[r] : 0;
            }
            result.layout.lo_cursor[r] = running;
            result.layout.hi_cursor[r] = running + lo_c;
            running += lo_c + hi_c;
            result.layout.indptr[r + 1] = running;
        }
    }
    return result;
}

void scatter_boundary_csr_strips(BoundaryCsrStrips& strips, const void* values,
                                 std::size_t elem_size, bool wide,
                                 void* indptr_out, void* indices_out, void* data_out) {
    if (wide) {
        scatter_strips_index<std::int64_t>(strips, values, elem_size, indptr_out, indices_out, data_out);
    } else {
        scatter_strips_index<std::int32_t>(strips, values, elem_size, indptr_out, indices_out, data_out);
    }
}

template<class LabelT>
std::array<std::size_t, 2> boundary_sample_counts(const LabelT* labels,
    const std::vector<std::size_t>& shape, int connectivity) {
    std::array<std::size_t, 2> counts{};
    visit_boundary<LabelT>(labels, shape, connectivity,
                           &count_samples_sink, &counts[0],
                           &count_samples_sink, &counts[1]);
    return counts;
}

template<class LabelT, class EdgeT>
void write_boundary_values(const LabelT* labels, const EdgeT* values,
    const std::vector<std::size_t>& shape, int connectivity, std::array<std::size_t, 2> counts,
    void* low, void* high, EdgeT* output, bool wide) {
    write_boundary_values_erased<LabelT>(labels, values, shape, connectivity, counts,
                                         low, high, output, sizeof(EdgeT), wide);
}

template<class LabelT>
BoundaryExtract extract_boundary_values(const LabelT* labels,
                                        const std::vector<std::size_t>& shape,
                                        int connectivity) {
    BoundaryExtractContext ctx;
    visit_boundary<LabelT>(labels, shape, connectivity,
                           &extract_lo_sink, &ctx,
                           &extract_hi_sink, &ctx);
    return finish_boundary_extract(ctx);
}

template<class LabelT>
BoundaryCsrLayout boundary_csr_counts(const LabelT* labels,
                                      const std::vector<std::size_t>& shape,
                                      int connectivity) {
    std::size_t total_pixels = shape.empty() ? 0 : 1;
    for (const auto dim : shape) {
        if (dim && total_pixels > std::numeric_limits<std::size_t>::max() / dim) {
            total_pixels = std::numeric_limits<std::size_t>::max();
            break;
        }
        total_pixels *= dim;
    }
    const std::size_t bounded_pixels = std::min(total_pixels, std::size_t{1} << 24);
    CsrCountContext ctx;
    ctx.label_bound = std::min<std::size_t>(std::size_t{1} << 24,
                                            std::max<std::size_t>(65536, 4 * bounded_pixels));
    visit_boundary<LabelT>(labels, shape, connectivity,
                           &csr_count_lo_sink, &ctx,
                           &csr_count_hi_sink, &ctx);
    if (ctx.has_samples &&
        (ctx.max_high == std::numeric_limits<Label>::max() ||
         static_cast<std::uint64_t>(ctx.max_high) >= ctx.label_bound)) {
        throw std::invalid_argument("RAG label exceeds CSR extent bound");
    }
    return build_csr_layout(ctx.lo_counts, ctx.hi_counts, ctx.max_high, ctx.has_samples, ctx.total);
}

template<class LabelT>
void fill_boundary_csr(const LabelT* labels, const void* values,
                       const std::vector<std::size_t>& shape, int connectivity,
                       BoundaryCsrLayout& layout, std::size_t elem_size, bool wide,
                       void* indices_out, void* data_out) {
    if (elem_size != 1 && elem_size != 2 && elem_size != 4 && elem_size != 8) {
        throw std::invalid_argument("Unsupported RAG boundary element size");
    }
    std::vector<std::size_t> lo_cur = layout.lo_cursor;
    std::vector<std::size_t> hi_cur = layout.hi_cursor;
    CsrFillState lo_state{values, lo_cur.data(), layout.hi_cursor.data(),
                          layout.extent, indices_out, data_out, elem_size, wide};
    const auto* hi_bounds = layout.extent ? layout.indptr.data() + 1 : nullptr;
    CsrFillState hi_state{values, hi_cur.data(), hi_bounds,
                          layout.extent, indices_out, data_out, elem_size, wide};
    visit_boundary<LabelT>(labels, shape, connectivity,
                           &csr_fill_sink, &lo_state,
                           &csr_fill_sink, &hi_state);
    for (std::size_t r = 0; r < layout.extent; ++r) {
        if (lo_cur[r] != layout.hi_cursor[r] || hi_cur[r] != layout.indptr[r + 1]) {
            throw std::invalid_argument("RAG boundary samples changed");
        }
    }
}

template<class LabelT>
BoundaryCsrExtracted boundary_csr_extract(const LabelT* labels,
                                          const std::vector<std::size_t>& shape,
                                          int connectivity) {
    BoundaryCsrStrips strips = extract_boundary_csr_strips(labels, shape, connectivity, 0);
    if (strips.exceeds_bound) {
        throw std::invalid_argument("RAG label exceeds CSR extent bound");
    }
    BoundaryCsrExtracted out;
    out.layout = std::move(strips.layout);
    for (auto& st : strips.strips) {
        if (st.compact) {
            for (const auto& s : st.lo_compact) {
                out.lo_samples.push_back(BoundarySample{{static_cast<Label>(s.first), static_cast<Label>(s.second)}, s.pixel});
            }
            for (const auto& s : st.hi_compact) {
                out.hi_samples.push_back(BoundarySample{{static_cast<Label>(s.first), static_cast<Label>(s.second)}, s.pixel});
            }
        } else {
            out.lo_samples.insert(out.lo_samples.end(), st.lo_samples.begin(), st.lo_samples.end());
            out.hi_samples.insert(out.hi_samples.end(), st.hi_samples.begin(), st.hi_samples.end());
        }
    }
    if (out.layout.lo_cursor.empty() && out.layout.extent > 0) {
        out.layout.lo_cursor.assign(
            out.layout.indptr.begin(),
            out.layout.indptr.begin() + static_cast<std::ptrdiff_t>(out.layout.extent));
        out.layout.hi_cursor = out.layout.lo_cursor;
        for (const auto& s : out.lo_samples) {
            ++out.layout.hi_cursor[static_cast<std::size_t>(s.edge.first)];
        }
    }
    return out;
}

std::vector<BoundaryEdge> boundary(const Label* labels, const double* values,
                                  const std::vector<std::size_t>& shape,
                                  int connectivity, bool single_precision) {
    LegacyBoundaryContext ctx(values, single_precision);
    visit_boundary<Label>(labels, shape, connectivity,
                          &legacy_boundary_lo_sink, &ctx,
                          &legacy_boundary_hi_sink, &ctx);
    for (const auto& sample : ctx.upper) {
        ctx.accumulate(sample);
    }
    sort_boundary_edges(ctx.edges);
    return std::move(ctx.edges);
}

std::vector<BoundarySample> boundary_samples(const Label* labels,
                                            const std::vector<std::size_t>& shape,
                                            int connectivity) {
    std::vector<BoundarySample> lower, upper;
    visit_boundary<Label>(labels, shape, connectivity,
                          &append_samples_sink, &lower,
                          &append_samples_sink, &upper);
    lower.insert(lower.end(), upper.begin(), upper.end());
    return lower;
}

namespace {

class CsrOffsets {
public:
    explicit CsrOffsets(const SparseIndices& offsets) {
        if (const auto* narrow = std::get_if<0>(&offsets)) {
            narrow_ = *narrow;
        } else {
            wide_ = std::get<1>(offsets);
        }
    }

    std::size_t size() const { return narrow_.size() + wide_.size(); }

    Label operator[](std::size_t i) const {
        return narrow_.empty() ? wide_[i] : narrow_[i];
    }

private:
    std::span<const std::int32_t> narrow_;
    std::span<const std::int64_t> wide_;
};

// SciPy's CSR sort compares columns only. Equal columns must undergo the
// same swaps as the reference introsort: even a stable sort changes FP sums.
template<class Entry>
void sort_boundary_row(std::vector<Entry>& row) {
    if (row.size() < 2) return;
    const auto less = [](const Entry& a, const Entry& b) { return a.first < b.first; };
    const auto sort_heap = [&](std::size_t lo, std::size_t hi) {
        // Match the reference heap's right-child choice on equal columns.
        auto* base = row.data() + lo;
        const auto adjust = [&](std::size_t top, std::size_t n, Entry value) {
            auto hole = top;
            while (hole < n / 2) {
                auto child = 2 * hole + 1;
                if (child + 1 < n && !less(base[child + 1], base[child])) ++child;
                base[hole] = base[child];
                hole = child;
            }
            while (hole > top && less(base[(hole - 1) / 2], value)) {
                base[hole] = base[(hole - 1) / 2];
                hole = (hole - 1) / 2;
            }
            base[hole] = value;
        };
        auto n = hi - lo;
        for (auto i = n / 2; i-- > 0;) adjust(i, n, base[i]);
        while (--n) {
            const Entry last = base[n];
            base[n] = base[0];
            adjust(0, n, last);
        }
    };
    const auto partition = [&](auto& self, std::size_t lo, std::size_t hi, unsigned depth) -> void {
        while (hi - lo > 16) {
            if (!depth--) { sort_heap(lo, hi); return; }
            const auto a = lo + 1, b = lo + (hi - lo) / 2, c = hi - 1;
            const auto mid = less(row[a], row[b])
                ? (less(row[b], row[c]) ? b : less(row[a], row[c]) ? c : a)
                : (less(row[a], row[c]) ? a : less(row[b], row[c]) ? c : b);
            std::swap(row[lo], row[mid]);
            const auto pivot = row[lo].first;
            auto left = lo + 1, right = hi;
            for (;;) {
                while (row[left].first < pivot) ++left;
                do { --right; } while (pivot < row[right].first);
                if (left >= right) break;
                std::swap(row[left++], row[right]);
            }
            self(self, left, hi, depth);
            hi = left;
        }
    };
    partition(partition, 0, row.size(), 2 * static_cast<unsigned>(std::bit_width(row.size()) - 1));
    for (std::size_t i = 1; i < row.size(); ++i) {
        const Entry value = row[i];
        auto j = i;
        while (j && less(value, row[j - 1])) { row[j] = row[j - 1]; --j; }
        row[j] = value;
    }
}

template<class IndexT, class ValueT>
std::vector<BoundaryEdge> collapse_boundary_csr_impl(const CsrOffsets& offsets,
    std::span<const IndexT> columns, std::span<const ValueT> values, bool sort_samples) {
    if (offsets.size() == 0 || columns.size() != values.size() ||
        !std::in_range<Label>(values.size()) || !std::in_range<Label>(offsets.size() - 1)) {
        throw std::invalid_argument("invalid RAG boundary CSR shape");
    }
    const auto rows = offsets.size() - 1;
    const auto entries = static_cast<Label>(values.size());
    if (offsets[0] != 0 || offsets[rows] != entries) {
        throw std::invalid_argument("invalid RAG boundary offsets");
    }
    bool sorted = true;
    for (std::size_t r = 0; r < rows; ++r) {
        const auto first = offsets[r], last = offsets[r + 1];
        if (last < first || last > entries)
            throw std::invalid_argument("invalid RAG boundary offsets");
        if (sort_samples && sorted && last > first)
            sorted = std::is_sorted(columns.data() + first, columns.data() + last);
    }
    // sort_indices skips the entire operation on an already sorted matrix.
    // Otherwise even a row consisting entirely of duplicate columns is sorted.
    std::vector<std::pair<IndexT, ValueT>> scratch;
    std::vector<BoundaryEdge> edges;
    edges.reserve(rows > values.size() / 4 ? values.size() : 4 * rows);
    std::size_t begin = 0;
    for (std::size_t row = 0; row < rows; ++row) {
        const auto end = static_cast<std::size_t>(offsets[row + 1]);
        if (!sorted) {
            scratch.clear();
            scratch.reserve(end - begin);
            for (auto i = begin; i < end; ++i) scratch.emplace_back(columns[i], values[i]);
            sort_boundary_row(scratch);
        }
        const auto column = [&](std::size_t j) { return sorted ? columns[j] : scratch[j - begin].first; };
        const auto value = [&](std::size_t j) { return sorted ? values[j] : scratch[j - begin].second; };
        auto j = begin;
        while (j < end) {
            const Label col = column(j);
            if (col < 0 || col >= static_cast<Label>(rows)) {
                throw std::invalid_argument("invalid RAG boundary entry");
            }
            ValueT total = value(j);
            const auto first = j++;
            while (j < end) {
                const Label next_col = column(j);
                if (next_col < col) {
                    throw std::invalid_argument("unsorted RAG boundary indices");
                }
                if (next_col != col) break;
                total += value(j++);
            }
            const auto count = j - first;
            const auto mean = static_cast<ValueT>(
                static_cast<double>(total) / static_cast<double>(count));
            edges.push_back({{static_cast<Label>(row), col}, count, static_cast<double>(mean)});
        }
        begin = end;
    }
    return edges;
}

std::size_t label_width(LabelKind kind) {
    switch (kind) {
        case LabelKind::u8: return 1;
        case LabelKind::i16:
        case LabelKind::u16: return 2;
        case LabelKind::i32: return 4;
        case LabelKind::i64: return 8;
    }
    throw std::invalid_argument("unsupported RAG label dtype");
}

template<class T>
T load_value(const std::byte* data) {
    T value;
    std::memcpy(&value, data, sizeof(T));
    return value;
}

Label load_label(LabelKind kind, const std::byte* data) {
    switch (kind) {
        case LabelKind::i32: return load_value<std::int32_t>(data);
        case LabelKind::i64: return load_value<std::int64_t>(data);
        case LabelKind::u8: return load_value<std::uint8_t>(data);
        case LabelKind::i16: return load_value<std::int16_t>(data);
        case LabelKind::u16: return load_value<std::uint16_t>(data);
    }
    throw std::invalid_argument("unsupported RAG label dtype");
}

std::size_t checked_label(Label label, std::size_t slots, const char* message) {
    if (label < 0 || std::cmp_greater_equal(label, slots)) [[unlikely]] {
        throw std::out_of_range(message);
    }
    return static_cast<std::size_t>(label);
}

template<std::size_t Width>
void gather_elements(LabelKind kind, const std::byte* labels, std::size_t stride,
                     const std::byte* mapping, std::byte* output, std::size_t size,
                     std::size_t slots) {
    for (std::size_t i = 0; i < size; ++i) {
        const auto id = checked_label(load_label(kind, labels + i * stride), slots,
                                      "RAG label out of range");
        std::memcpy(output + i * Width, mapping + id * Width, Width);
    }
}

template<class UInt>
void scatter_elements(std::span<std::byte> output, std::span<const std::size_t> indices, Label value) {
    const auto encoded = static_cast<UInt>(value);
    const auto slots = output.size() / sizeof(UInt);
    for (const auto index : indices) {
        if (index >= slots) [[unlikely]] throw std::out_of_range("RAG label out of range");
        std::memcpy(output.data() + index * sizeof(UInt), &encoded, sizeof(UInt));
    }
}

struct CentroidMoment {
    std::uint64_t count = 0, row = 0, column = 0;
};

template<class VisitLabel>
void accumulate_centroid_moments(VisitLabel visit_label, std::size_t height,
    std::size_t width, std::span<CentroidMoment> moments) {
    if (width == 0) return;
    for (std::size_t y = 0, i = 0; y < height; ++y) {
        for (std::size_t x = 0; x < width; ++x, ++i) {
            auto& moment = moments[visit_label(i)];
            ++moment.count;
            moment.row += y;
            moment.column += x;
        }
    }
}

std::vector<std::array<Label, 2>> centroid_positions(std::span<const CentroidMoment> moments) {
    std::vector<std::array<Label, 2>> results;
    for (std::size_t id = 1; id < moments.size(); ++id) {
        const auto& [count, row, column] = moments[id];
        if (count) {
            results.push_back({static_cast<Label>(row / count), static_cast<Label>(column / count)});
        }
    }
    return results;
}

template<class LabelT>
void accumulate_mapped_centroids(const std::byte* labels, std::span<const Label> mapping,
    std::size_t height, std::size_t width, std::span<CentroidMoment> moments,
    std::span<Label> output) {
    accumulate_centroid_moments([&](std::size_t i) {
        const auto label = checked_label(load_value<LabelT>(labels + i * sizeof(LabelT)),
                                         mapping.size(), "RAG label out of range");
        const auto mapped = mapping[label];
        const auto id = checked_label(mapped, moments.size(), "RAG centroid label out of range");
        if (!output.empty()) output[i] = mapped;
        return id;
    }, height, width, moments);
}

} // namespace

std::vector<BoundaryEdge> collapse_boundary_csr(const SparseIndices& offsets,
    const SparseIndices& columns, const BoundaryValues& values) {
    const CsrOffsets row_offsets(offsets);
    return std::visit([&](auto cols, auto vals) {
        return collapse_boundary_csr_impl(row_offsets, cols, vals, false);
    }, columns, values);
}

std::vector<BoundaryEdge> sort_collapse_boundary_csr(const SparseIndices& offsets,
    const SparseIndices& columns, const BoundaryValues& values) {
    const CsrOffsets row_offsets(offsets);
    return std::visit([&](auto cols, auto vals) {
        return collapse_boundary_csr_impl(row_offsets, cols, vals, true);
    }, columns, values);
}

void gather_labels(LabelKind kind, std::span<const std::byte> labels,
    std::span<const std::byte> mapping, std::span<std::byte> output, std::size_t element_size) {
    const auto stride = label_width(kind);
    const auto size = labels.size() / stride;
    if (element_size == 0 || labels.size() % stride != 0 ||
        mapping.size() % element_size != 0 || output.size() % element_size != 0 ||
        size != output.size() / element_size) {
        throw std::invalid_argument("invalid RAG gather buffers");
    }
    const auto slots = mapping.size() / element_size;
    const auto* ids = labels.data();
    const auto* src = mapping.data();
    auto* dst = output.data();
    switch (element_size) {
        case 1: return gather_elements<1>(kind, ids, stride, src, dst, size, slots);
        case 2: return gather_elements<2>(kind, ids, stride, src, dst, size, slots);
        case 4: return gather_elements<4>(kind, ids, stride, src, dst, size, slots);
        case 8: return gather_elements<8>(kind, ids, stride, src, dst, size, slots);
    }
    throw std::invalid_argument("unsupported RAG mapping itemsize");
}

std::vector<std::array<Label, 2>> mapped_centroids(LabelKind kind,
    std::span<const std::byte> labels, std::span<const Label> mapping,
    std::size_t height, std::size_t width, std::size_t slots, std::span<Label> output) {
    const auto stride = label_width(kind);
    const auto count = labels.size() / stride;
    if ((width != 0 && height > count / width) || height * width != count ||
        labels.size() % stride != 0 || (!output.empty() && output.size() != count)) {
        throw std::invalid_argument("invalid RAG centroid buffers");
    }
    const auto* ids = labels.data();
    std::vector<CentroidMoment> moments(slots);
    switch (kind) {
        case LabelKind::u8:
            accumulate_mapped_centroids<std::uint8_t>(ids, mapping, height, width, moments, output);
            break;
        case LabelKind::i16:
            accumulate_mapped_centroids<std::int16_t>(ids, mapping, height, width, moments, output);
            break;
        case LabelKind::u16:
            accumulate_mapped_centroids<std::uint16_t>(ids, mapping, height, width, moments, output);
            break;
        case LabelKind::i32:
            accumulate_mapped_centroids<std::int32_t>(ids, mapping, height, width, moments, output);
            break;
        case LabelKind::i64:
            accumulate_mapped_centroids<std::int64_t>(ids, mapping, height, width, moments, output);
            break;
    }
    return centroid_positions(moments);
}

bool fits_integer_dtype(Label value, bool is_unsigned, std::size_t width) {
    switch (width) {
        case 1: return is_unsigned ? std::in_range<std::uint8_t>(value) : std::in_range<std::int8_t>(value);
        case 2: return is_unsigned ? std::in_range<std::uint16_t>(value) : std::in_range<std::int16_t>(value);
        case 4: return is_unsigned ? std::in_range<std::uint32_t>(value) : std::in_range<std::int32_t>(value);
        case 8: return !is_unsigned || value >= 0;
    }
    return false;
}

void scatter_ncut(std::span<std::byte> output, std::size_t width,
    std::span<const std::size_t> indices, Label value) {
    switch (width) {
        case 1: return scatter_elements<std::uint8_t>(output, indices, value);
        case 2: return scatter_elements<std::uint16_t>(output, indices, value);
        case 4: return scatter_elements<std::uint32_t>(output, indices, value);
        case 8: return scatter_elements<std::uint64_t>(output, indices, value);
    }
    throw std::invalid_argument("unsupported RAG mapping itemsize");
}

bool extract_induced_csc(std::span<const std::int32_t> offsets,
    std::span<const std::int32_t> rows, std::span<const double> values,
    std::span<const std::int32_t> order, std::vector<std::int32_t>& out_offsets,
    std::vector<std::int32_t>& out_rows, std::vector<double>& out_values) {
    if (offsets.empty() || rows.size() != values.size() || !std::in_range<std::int32_t>(rows.size()) ||
        offsets.front() != 0 || !std::cmp_equal(offsets.back(), rows.size()) ||
        order.size() >= static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("invalid RAG induced CSC buffers");
    }
    const auto nodes = offsets.size() - 1;
    if (!std::in_range<std::int32_t>(nodes) || order.size() > nodes) {
        throw std::invalid_argument("invalid RAG induced CSC order");
    }
    std::vector<std::int32_t> mapping(nodes, -1);
    for (std::size_t i = 0; i < order.size(); ++i) {
        const auto original = checked_label(order[i], nodes, "RAG induced CSC node out of range");
        if (mapping[original] >= 0) throw std::invalid_argument("duplicate RAG induced CSC node");
        mapping[original] = static_cast<std::int32_t>(i);
    }
    out_offsets.assign(order.size() + 1, 0);
    std::size_t remaining_entries = rows.size();
    for (const auto original : order) {
        const auto begin = offsets[original];
        const auto end = offsets[original + 1];
        if (begin < 0 || end < begin || end > offsets.back() ||
            static_cast<std::size_t>(end - begin) > remaining_entries) {
            throw std::invalid_argument("invalid RAG induced CSC offsets");
        }
        remaining_entries -= static_cast<std::size_t>(end - begin);
        for (auto k = begin; k < end; ++k) {
            const auto row = checked_label(rows[k], nodes, "RAG induced CSC row out of range");
            const auto col = mapping[row];
            if (col >= 0) ++out_offsets[col + 1];
        }
    }
    std::partial_sum(out_offsets.begin(), out_offsets.end(), out_offsets.begin());
    out_rows.resize(out_offsets.back());
    out_values.resize(out_offsets.back());
    auto cursor = out_offsets;
    bool nonzero = false;
    for (std::size_t row = 0; row < order.size(); ++row) {
        const auto original = order[row];
        for (auto k = offsets[original]; k < offsets[original + 1]; ++k) {
            const auto col = mapping[rows[k]];
            if (col < 0) continue;
            const auto position = cursor[col]++;
            out_rows[position] = static_cast<std::int32_t>(row);
            out_values[position] = values[k];
            nonzero |= rows[k] != original && values[k] != 0.0;
        }
    }
    return nonzero;
}

#if defined(_MSC_VER) && !defined(__clang__)
#pragma float_control(precise, on, push)
#pragma fp_contract(off)
#elif defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize ("fp-contract=off")
#endif
double sequential_dot3(double d0, double d1, double d2) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    return (d0 * d0 + d1 * d1) + d2 * d2;
}
#if defined(_MSC_VER) && !defined(__clang__)
#pragma float_control(pop)
#elif defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

std::vector<std::array<Label, 2>> centroids(const Label* labels, std::size_t height,
                                           std::size_t width, std::size_t label_count) {
    std::vector<CentroidMoment> moments(label_count);
    accumulate_centroid_moments([&](std::size_t i) {
        const auto label = labels[i];
        if (label < 0 || std::cmp_greater_equal(label, label_count)) {
            throw std::invalid_argument("RAG centroid label out of range");
        }
        return static_cast<std::size_t>(label);
    }, height, width, moments);
    return centroid_positions(moments);
}

std::vector<Label> components(std::size_t node_count, const std::vector<Edge>& edges) {
    std::vector<std::size_t> parents(node_count);
    std::iota(parents.begin(), parents.end(), std::size_t{0});
    for (const auto& edge : edges) {
        const auto a = static_cast<std::size_t>(edge.first);
        const auto b = static_cast<std::size_t>(edge.second);
        if (a >= node_count || b >= node_count) {
            throw std::invalid_argument("RAG endpoint out of range");
        }
        const auto first = root(parents, a);
        const auto second = root(parents, b);
        parents[std::max(first, second)] = std::min(first, second);
    }
    std::vector<Label> numbered(node_count);
    Label next = 0;
    for (std::size_t i = 0; i < node_count; ++i) {
        // Every union links the larger root to the smaller one. The direct
        // parent already has its final component number in this forward pass.
        const auto parent = parents[i];
        numbered[i] = parent == i ? next++ : numbered[parent];
    }
    return numbered;
}

std::vector<std::size_t> component_order(const std::vector<Label>& components) {
    std::vector<std::size_t> offsets(components.size() + 1);
    for (auto component : components) {
        ++offsets[static_cast<std::size_t>(component) + 1];
    }
    std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
    std::vector<std::size_t> order(components.size());
    for (std::size_t i = 0; i < components.size(); ++i) {
        order[offsets[static_cast<std::size_t>(components[i])]++] = i;
    }
    return order;
}

namespace {
int distance_workers(std::size_t nodes, std::size_t work_per_source) {
    const auto max = std::numeric_limits<std::size_t>::max();
    return detail::active_workers(nodes && work_per_source > max / nodes ? max : nodes * work_per_source);
}

// A flat 4-ary min heap and one distance row are reused for all of a
// worker's sources. Nonnegative lengths also make DBL_MAX a valid sentinel:
// a path of exactly DBL_MAX cannot improve another distance.
template<class Distance, class Vertex, class Visit>
void dijkstra_rows(std::size_t nodes, int workers, Visit visit, double* totals, std::size_t sum_block = 0) {
    detail::partition(nodes, workers, [&](auto begin, auto end, auto) {
        if (begin == end) return;
        using Candidate = std::pair<Distance, Vertex>;
        std::vector<Candidate> heap;
        std::vector<Distance> distances(nodes);
        const auto push = [&](Candidate item) {
            auto i = heap.size();
            heap.push_back(item);
            while (i && item < heap[(i - 1) / 4]) {
                heap[i] = heap[(i - 1) / 4];
                i = (i - 1) / 4;
            }
            heap[i] = item;
        };
        const auto pop = [&] {
            const auto first = heap.front(), last = heap.back();
            heap.pop_back();
            if (!heap.empty()) {
                std::size_t i = 0;
                while (4 * i + 1 < heap.size()) {
                    auto child = 4 * i + 1;
                    const auto stop = std::min(child + 4, heap.size());
                    for (auto k = child + 1; k < stop; ++k)
                        if (heap[k] < heap[child]) child = k;
                    if (last <= heap[child]) break;
                    heap[i] = heap[child];
                    i = child;
                }
                heap[i] = last;
            }
            return first;
        };
        for (auto s = begin; s < end; ++s) {
            std::fill(distances.begin(), distances.end(), std::numeric_limits<Distance>::max());
            distances[s] = 0;
            push({0, static_cast<Vertex>(s)});
            Distance sum = 0;
            while (!heap.empty()) {
                const auto [d, u] = pop();
                if (d != distances[u]) continue;
                if constexpr (std::is_integral_v<Distance>) sum += d;
                visit(u, [&](Vertex v, Distance length) {
                    const auto next = d + length;
                    if (next < distances[v]) {
                        distances[v] = next;
                        push({next, v});
                    }
                });
            }
            if constexpr (std::is_floating_point_v<Distance>) {
                for (std::size_t i = 0; i < nodes;) {
                    const auto n = sum_block ? std::min(nodes - i, sum_block) : nodes;
                    sum += detail::pairwise_sum<double>(n, [&](std::size_t k) { return distances[i + k]; });
                    i += n;
                }
            }
            totals[s] = static_cast<double>(sum);
        }
    });
}

constexpr std::uint64_t exact_sum_limit = std::uint64_t{1} << 53;

std::vector<std::int32_t> csr_order(std::size_t nodes, const std::int32_t* rows,
    const std::int32_t* columns, const double* weights, std::size_t entries) {
    std::vector<std::int32_t> order(entries);
    std::iota(order.begin(), order.end(), std::int32_t{0});
    for (std::size_t u = 0; u < nodes; ++u)
        std::sort(order.begin() + rows[u], order.begin() + rows[u + 1], [&](auto a, auto b) {
            return columns[a] != columns[b] ? columns[a] < columns[b] : weights[a] < weights[b];
        });
    return order;
}

template<class Vertex>
bool integral_distances(std::size_t nodes, const std::int32_t* rows,
                        const std::int32_t* columns, const double* weights,
                        std::size_t entries, double* totals, bool allow_unsorted) {
    using Distance = std::uint64_t;
    const double unit = weights[0];
    const double max_weight = static_cast<double>(exact_sum_limit / nodes / nodes);
    if (!(unit > 0 && unit <= max_weight) || unit != std::floor(unit)) return false;
    std::vector<std::uint32_t> offsets(nodes + 1);
    std::vector<Vertex> neighbors;
    std::vector<Distance> lengths;
    bool uniform = true;
    {
        std::vector<std::size_t> incoming_offsets(nodes + 1);
        bool canonical = true;
        for (std::size_t i = 0; i < nodes; ++i) {
            if (rows[i] < 0 || rows[i] > rows[i + 1] ||
                static_cast<std::size_t>(rows[i + 1]) > entries) return false;
            for (auto k = rows[i]; k < rows[i + 1]; ++k) {
                const auto j = static_cast<std::size_t>(columns[k]);
                const auto weight = weights[k];
                if (j >= nodes || !(weight > 0 && weight <= max_weight) ||
                    weight != std::floor(weight)) {
                    return false;
                }
                if (k > rows[i] && columns[k - 1] >= columns[k]) {
                    if (!allow_unsorted) return false;
                    canonical = false;
                }
                uniform = uniform && weight == unit;
                if (i != j) ++incoming_offsets[j + 1];
            }
        }
        const auto order = canonical ? std::vector<std::int32_t>{}
            : csr_order(nodes, rows, columns, weights, entries);
        const auto entry = [&](std::int32_t k) { return canonical ? k : order[k]; };
        std::partial_sum(incoming_offsets.begin(), incoming_offsets.end(), incoming_offsets.begin());
        std::vector<Vertex> incoming(incoming_offsets.back());
        std::vector<Distance> incoming_lengths(uniform ? 0 : incoming.size());
        auto cursors = incoming_offsets;
        for (std::size_t u = 0; u < nodes; ++u) {
            for (auto k = rows[u]; k < rows[u + 1]; ++k) {
                const auto v = static_cast<std::size_t>(columns[entry(k)]);
                if (u == v) continue;
                const auto slot = cursors[v]++;
                incoming[slot] = static_cast<Vertex>(u);
                if (!uniform) incoming_lengths[slot] = static_cast<Distance>(weights[entry(k)]);
            }
        }
        // The transpose and input have sorted rows. Merge both streams,
        // retaining the cheaper arc when both directions are present.
        neighbors.reserve(entries);
        if (!uniform) lengths.reserve(entries);
        const auto absent = static_cast<Vertex>(nodes);
        constexpr auto infinity = std::numeric_limits<Distance>::max();
        for (std::size_t u = 0; u < nodes; ++u) {
            auto out = rows[u];
            auto in = incoming_offsets[u];
            while (out < rows[u + 1] || in < incoming_offsets[u + 1]) {
                const auto a = out < rows[u + 1] ? static_cast<Vertex>(columns[entry(out)]) : absent;
                const auto b = in < incoming_offsets[u + 1] ? incoming[in] : absent;
                const auto v = std::min(a, b);
                if (u != v) {
                    neighbors.push_back(v);
                    if (!uniform) lengths.push_back(std::min(
                        a == v ? static_cast<Distance>(weights[entry(out)]) : infinity,
                        b == v ? incoming_lengths[in] : infinity));
                }
                out += a == v;
                in += b == v;
                if (!canonical) {
                    while (out < rows[u + 1] && static_cast<Vertex>(columns[entry(out)]) == v) ++out;
                    while (in < incoming_offsets[u + 1] && incoming[in] == v) ++in;
                }
            }
            // entries <= INT32_MAX, so even the full transpose fits a uint32 offset.
            offsets[u + 1] = static_cast<std::uint32_t>(neighbors.size());
        }
    }
    // Rerooting needs only two passes for a tree. The first pass also
    // establishes connectivity for the two general shortest-path kernels.
    const auto unseen = static_cast<Vertex>(nodes);
    const bool tree = neighbors.size() == 2 * (nodes - 1);
    std::vector<Vertex> order, parent(nodes, unseen);
    std::vector<double> parent_weight(tree && !uniform ? nodes : 0);
    order.reserve(nodes);
    std::size_t first = 0, component_seed = 0;
    for (;;) {
        parent[component_seed] = static_cast<Vertex>(component_seed);
        order.push_back(static_cast<Vertex>(component_seed));
        for (auto i = first; i < order.size(); ++i) {
            const auto u = order[i];
            for (auto k = offsets[u]; k < offsets[u + 1]; ++k) {
                const auto v = neighbors[k];
                if (parent[v] == unseen) {
                    parent[v] = u;
                    if (tree && !uniform) parent_weight[v] = static_cast<double>(lengths[k]);
                    order.push_back(v);
                }
            }
        }
        const auto missing = nodes - (order.size() - first);
        if (!missing) break;
        if (!allow_unsorted) return false; // The SDK only returns connected totals.
        // All finite distances sum to <= 2^53. Adding them to DBL_MAX
        // leaves DBL_MAX unchanged; two unreachable vertices overflow.
        const double sum = missing == 1 ? std::numeric_limits<double>::max()
                                        : std::numeric_limits<double>::infinity();
        for (auto i = first; i < order.size(); ++i) totals[order[i]] = sum;
        first = order.size();
        if (first == nodes) return true;
        while (parent[component_seed] != unseen) ++component_seed;
    }
    if (tree) {
        std::vector<std::size_t> subtree(nodes, 1);
        totals[0] = 0.0;
        for (std::size_t i = nodes - 1; i > 0; --i) {
            const auto u = order[i];
            subtree[parent[u]] += subtree[u];
            totals[0] += static_cast<double>(subtree[u]) * (uniform ? unit : parent_weight[u]);
        }
        for (std::size_t i = 1; i < nodes; ++i) {
            const auto u = order[i];
            totals[u] = totals[parent[u]] +
                (static_cast<double>(nodes) - 2.0 * static_cast<double>(subtree[u])) *
                (uniform ? unit : parent_weight[u]);
        }
        return true;
    }

    const int workers = distance_workers(nodes, neighbors.size());
    if (uniform) {
        const bool use_avx2 = has_avx2();
        (void)use_avx2;
        const std::size_t batch_cap = (use_avx2 && nodes <= 8192) ? 256 : 512;
        const std::size_t num_batches = (nodes + batch_cap - 1) / batch_cap;
        std::vector<Vertex> batch_sources;
        batch_sources.reserve(nodes);
        std::vector<std::size_t> batch_offsets;
        batch_offsets.reserve(num_batches + 1);
        batch_offsets.push_back(0);
        {
            std::vector<std::uint8_t> assigned(nodes, 0);
            std::vector<std::uint32_t> stamp(nodes, 0);
            std::vector<Vertex> queue;
            queue.reserve(nodes);
            std::uint32_t gen = 0;
            std::size_t next_seed = 0;
            while (batch_sources.size() < nodes) {
                while (assigned[next_seed]) ++next_seed;
                ++gen;
                queue.clear();
                const auto seed = static_cast<Vertex>(next_seed);
                assigned[seed] = 1;
                stamp[seed] = gen;
                queue.push_back(seed);
                batch_sources.push_back(seed);
                std::size_t in_batch = 1;
                for (std::size_t qi = 0; qi < queue.size() && in_batch < batch_cap; ++qi) {
                    const auto u = queue[qi];
                    for (auto k = offsets[u]; k < offsets[u + 1]; ++k) {
                        const auto v = neighbors[k];
                        if (stamp[v] != gen) {
                            stamp[v] = gen;
                            queue.push_back(v);
                            if (!assigned[v]) {
                                assigned[v] = 1;
                                batch_sources.push_back(v);
                                if (++in_batch == batch_cap) break;
                            }
                        }
                    }
                }
                batch_offsets.push_back(batch_sources.size());
            }
        }

        const std::size_t actual_batches = batch_offsets.size() - 1;
        const int uniform_workers = std::min<int>(workers, static_cast<int>(actual_batches));
        std::vector<std::vector<std::uint64_t>> thread_totals(static_cast<std::size_t>(uniform_workers));
        detail::partition(actual_batches, uniform_workers, [&](auto begin, auto end, auto id) {
            if (begin == end) return;
            auto& local_totals = thread_totals[id];
            local_totals.assign(nodes, 0);
#ifdef SLIMCV_AVX2
            if (use_avx2) {
                central_msbfs_batches_avx2(
                    nodes, offsets.data(), neighbors.data(),
                    batch_offsets.data(), batch_sources.data(),
                    begin, end, local_totals.data());
            } else
#endif
            {
                central_msbfs_batches_scalar(
                    nodes, offsets.data(), neighbors.data(),
                    batch_offsets.data(), batch_sources.data(),
                    begin, end, local_totals.data());
            }
        });
        for (std::size_t v = 0; v < nodes; ++v) {
            std::uint64_t sum = 0;
            for (int t = 0; t < uniform_workers; ++t) {
                const auto& loc = thread_totals[static_cast<std::size_t>(t)];
                if (!loc.empty()) sum += loc[v];
            }
            totals[v] = static_cast<double>(sum) * unit;
        }
        return true;
    }

    dijkstra_rows<Distance, Vertex>(nodes, workers, [&](Vertex u, auto relax) {
        for (auto k = offsets[u]; k < offsets[u + 1]; ++k) relax(neighbors[k], lengths[k]);
    }, totals);
    return true;
}

bool try_integral_distances(std::size_t nodes, const std::int32_t* rows, const std::int32_t* columns,
                            const double* weights, std::size_t entries, double* totals, bool allow_unsorted) {
    if (nodes < 2 || !entries || (!allow_unsorted && entries < nodes - 1) || nodes > exact_sum_limit / nodes ||
        entries > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) ||
        rows[0] != 0 || std::cmp_not_equal(rows[nodes], entries)) return false;
    // The sentinel is nodes, not nodes-1.
    if (nodes <= std::numeric_limits<std::uint16_t>::max())
        return integral_distances<std::uint16_t>(nodes, rows, columns, weights, entries, totals, allow_unsorted);
    return integral_distances<std::uint32_t>(nodes, rows, columns, weights, entries, totals, allow_unsorted);
}
} // namespace

bool central_distances_into(std::size_t nodes, const std::int32_t* rows,
                            const std::int32_t* columns, const double* weights,
                            std::size_t entries, double* totals) {
    return try_integral_distances(nodes, rows, columns, weights, entries, totals, false);
}

bool weighted_distance_sums(std::span<const std::int32_t> rows, std::span<const std::int32_t> columns,
                            std::span<const double> weights, std::span<double> totals, std::size_t block) {
    const auto nodes = totals.size();
    if (rows.size() != nodes + 1 || rows.front() != 0 || std::cmp_not_equal(rows.back(), columns.size()) ||
        columns.size() != weights.size() || !std::is_sorted(rows.begin(), rows.end()) ||
        !std::in_range<std::int32_t>(nodes))
        throw std::invalid_argument("invalid CSR arrays");
    if (columns.empty()) {
        const double sum = nodes < 2 ? 0.0 : nodes == 2 ? std::numeric_limits<double>::max()
                                                       : std::numeric_limits<double>::infinity();
        std::fill(totals.begin(), totals.end(), sum);
        return true;
    }
    if (try_integral_distances(nodes, rows.data(), columns.data(), weights.data(),
                              weights.size(), totals.data(), true)) return true;
    bool canonical = true;
    for (std::size_t u = 0; u < nodes; ++u) {
        std::int32_t prev = -1;
        for (auto k = rows[u]; k < rows[u + 1]; ++k) {
            if (columns[k] < 0 || std::cmp_greater_equal(columns[k], nodes))
                throw std::invalid_argument("CSR column out of bounds");
            if (!(weights[k] >= 0.0)) return false;
            canonical &= columns[k] > prev;
            prev = columns[k];
        }
    }
    // Search canonical input in place. For unsorted rows or duplicates, the
    // indirection gives the cheapest reverse arc first, without changing CSR.
    const auto order = canonical ? std::vector<std::int32_t>{}
        : csr_order(nodes, rows.data(), columns.data(), weights.data(), columns.size());
    const auto missing_reverse = [&](std::int32_t u, std::int32_t k) {
        const auto v = columns[k];
        if (u == v) return false;
        const auto begin = rows[v], end = rows[v + 1];
        if (canonical) {
            const auto pos = std::lower_bound(columns.begin() + begin, columns.begin() + end, u);
            return pos == columns.begin() + end || *pos != u || weights[pos - columns.begin()] > weights[k];
        }
        const auto pos = std::lower_bound(order.begin() + begin, order.begin() + end, u,
            [&](auto j, auto target) { return columns[j] < target; });
        return pos == order.begin() + end || columns[*pos] != u || weights[*pos] > weights[k];
    };
    std::vector<std::int32_t> extra_offsets;
    for (std::int32_t u = 0; std::cmp_less(u, nodes); ++u)
        for (auto k = rows[u]; k < rows[u + 1]; ++k)
            if (missing_reverse(u, k)) {
                if (extra_offsets.empty()) extra_offsets.resize(nodes + 1);
                ++extra_offsets[columns[k] + 1];
            }
    using Arc = std::pair<std::int32_t, double>;
    std::vector<Arc> extra;
    if (!extra_offsets.empty()) {
        std::partial_sum(extra_offsets.begin(), extra_offsets.end(), extra_offsets.begin());
        extra.resize(static_cast<std::size_t>(extra_offsets.back()));
        auto cursor = extra_offsets;
        for (std::int32_t u = 0; std::cmp_less(u, nodes); ++u)
            for (auto k = rows[u]; k < rows[u + 1]; ++k)
                if (missing_reverse(u, k)) extra[cursor[columns[k]]++] = {u, weights[k]};
    }
    const int workers = distance_workers(nodes, std::max(nodes, columns.size()));
    dijkstra_rows<double, std::int32_t>(nodes, workers, [&](auto u, auto relax) {
        for (auto k = rows[u]; k < rows[u + 1]; ++k) relax(columns[k], weights[k]);
        if (!extra.empty())
            for (auto k = extra_offsets[u]; k < extra_offsets[u + 1]; ++k)
                relax(extra[k].first, extra[k].second);
    }, totals.data(), block);
    return true;
}

std::vector<double> central_distances(std::size_t nodes, const std::int32_t* rows,
                                      const std::int32_t* columns,
                                      const double* weights, std::size_t entries) {
    if (nodes < 2 || entries < nodes - 1 || nodes > exact_sum_limit / nodes) return {};
    std::vector<double> totals(nodes);
    if (!central_distances_into(nodes, rows, columns, weights, entries, totals.data())) return {};
    return totals;
}

namespace {

SpectralCut spectral_cut_with_order(const double* eigenvector, const double* degrees,
                                    std::size_t nodes, const std::int32_t* columns,
                                    const std::int32_t* rows, const double* weights,
                                    std::size_t cuts, bool symmetric,
                                    const std::size_t* precomputed_order,
                                    bool skip_csc_check) {
    SpectralCut best{std::vector<std::uint8_t>(nodes), std::numeric_limits<double>::infinity()};
    if (!nodes || !cuts || (!skip_csc_check && !valid_csc(nodes, columns, rows)) ||
        std::any_of(eigenvector, eigenvector + nodes, [](double value) { return std::isnan(value); })) {
        return best;
    }
    const auto extrema = std::minmax_element(eigenvector, eigenvector + nodes);
    const auto low = *extrema.first;
    const auto high = *extrema.second;
    if ((low == high) || (std::isfinite(low) && std::isfinite(high) &&
                          (high - low) <= 1e-8 + 1e-5 * std::abs(high))) {
        return best;
    }
    const double step = (high - low) / static_cast<double>(cuts);
    const auto threshold_at = [&](std::size_t candidate) {
        return low + (step == 0.0 ?
            static_cast<double>(candidate) / static_cast<double>(cuts) * (high - low) :
            static_cast<double>(candidate) * step);
    };
    std::vector<std::uint8_t> mask(nodes);
    std::vector<double> a, b;
    a.reserve(nodes);
    b.reserve(nodes);
    const auto exact_cost = [&]() {
        a.clear();
        b.clear();
        for (std::size_t i = 0; i < nodes; ++i) {
            (mask[i] ? a : b).push_back(degrees[i]);
        }
        if (a.empty() || b.empty()) {
            return std::numeric_limits<double>::infinity();
        }
        double crossing = 0.0;
        for (std::size_t i = 0; i < nodes; ++i) {
            for (auto k = columns[i]; k < columns[i + 1]; ++k) {
                if (mask[rows[k]] != mask[i]) {
                    crossing += weights[k];
                }
            }
        }
        crossing *= 0.5;
        return crossing / detail::pairwise_sum<double>(a.size(), [&](std::size_t i) { return a[i]; }) +
               crossing / detail::pairwise_sum<double>(b.size(), [&](std::size_t i) { return b[i]; });
    };

    double degree_total = 0.0;
    double weight_total = 0.0;
    bool sweepable = cuts > 2 && std::isfinite(step);
    for (std::size_t i = 0; sweepable && i < nodes; ++i) {
        sweepable = std::isfinite(eigenvector[i]) && degrees[i] > 0;
        degree_total += degrees[i];
        for (auto k = columns[i]; k < columns[i + 1]; ++k) {
            sweepable = sweepable && weights[k] >= 0;
            weight_total += weights[k];
        }
    }
    if (!sweepable || !std::isfinite(degree_total) || !std::isfinite(weight_total)) {
        for (std::size_t candidate = 0; candidate < cuts; ++candidate) {
            const auto threshold = threshold_at(candidate);
            for (std::size_t i = 0; i < nodes; ++i) {
                mask[i] = eigenvector[i] > threshold;
            }
            const auto cost = exact_cost();
            if (cost < best.cost) {
                best = {mask, cost};
            }
        }
        return best;
    }

    std::vector<std::size_t> owned_order;
    const std::size_t* order = precomputed_order;
    if (!order) {
        owned_order.resize(nodes);
        std::iota(owned_order.begin(), owned_order.end(), std::size_t{0});
        std::sort(owned_order.begin(), owned_order.end(), [&](auto first, auto second) {
            return eigenvector[first] < eigenvector[second];
        });
        order = owned_order.data();
    }
    // Retain both incidences so each directed entry contributes exactly once
    // when an endpoint moves, even for asymmetric matrices.
    using Arc = std::pair<std::size_t, double>;
    std::vector<std::size_t> incoming_offsets;
    std::vector<Arc> incoming;
    std::size_t entries = static_cast<std::size_t>(columns[nodes]);
    if (!symmetric) {
        incoming_offsets.resize(nodes + 1);
        for (std::size_t i = 0; i < nodes; ++i) {
            for (auto k = columns[i]; k < columns[i + 1]; ++k) {
                const auto j = static_cast<std::size_t>(rows[k]);
                if (i != j) {
                    ++incoming_offsets[j + 1];
                }
            }
        }
        std::partial_sum(incoming_offsets.begin(), incoming_offsets.end(), incoming_offsets.begin());
        entries = incoming_offsets.back();
        incoming.resize(entries);
        auto next_incoming = incoming_offsets;
        for (std::size_t i = 0; i < nodes; ++i) {
            for (auto k = columns[i]; k < columns[i + 1]; ++k) {
                const auto j = static_cast<std::size_t>(rows[k]);
                if (i != j) {
                    incoming[next_incoming[j]++] = {i, weights[k]};
                }
            }
        }
    }

    // Bound the difference between incremental sums and the ordered cost.
    // Each edge is added once and subtracted once during the sweep.
    constexpr double epsilon = std::numeric_limits<double>::epsilon();
    const double degree_error = 8 * epsilon * (nodes + 1) * degree_total;
    const double crossing_error = 8 * epsilon * (entries + 1) * weight_total;
    struct Candidate {
        std::size_t moved;
        double lower;
    };
    std::vector<Candidate> candidates;
    double best_upper = std::numeric_limits<double>::infinity();
    std::fill(mask.begin(), mask.end(), std::uint8_t{1});
    std::size_t moved = 0;
    double crossing = 0.0, sum_b = 0.0;
    for (std::size_t candidate = 0; candidate < cuts && moved < nodes; ++candidate) {
        const auto threshold = threshold_at(candidate);
        const auto previous = moved;
        while (moved < nodes && eigenvector[order[moved]] <= threshold) {
            const auto i = order[moved++];
            mask[i] = 0;
            sum_b += degrees[i];
            for (auto k = columns[i]; k < columns[i + 1]; ++k) {
                const auto j = static_cast<std::size_t>(rows[k]);
                if (i != j) {
                    const double delta = mask[j] ? weights[k] : -weights[k];
                    crossing += symmetric ? 2 * delta : delta;
                }
            }
            if (!symmetric) {
                for (auto entry = incoming_offsets[i]; entry < incoming_offsets[i + 1]; ++entry) {
                    const auto [j, weight] = incoming[entry];
                    crossing += mask[j] ? weight : -weight;
                }
            }
        }
        if (moved == previous || moved == nodes) {
            continue;
        }
        const double sum_a = degree_total - sum_b;
        const double low_crossing = 0.5 * std::max(0.0, crossing - crossing_error);
        const double high_crossing = 0.5 * (crossing + crossing_error);
        const double lower = (low_crossing / (sum_a + degree_error) +
                              low_crossing / (sum_b + degree_error)) * (1 - 8 * epsilon);
        if (lower <= best_upper) {
            candidates.push_back({moved, lower});
            if (std::min(sum_a, sum_b) > degree_error) {
                const auto upper = (high_crossing / (sum_a - degree_error) +
                                    high_crossing / (sum_b - degree_error)) * (1 + 8 * epsilon);
                best_upper = std::min(best_upper, upper);
            }
        }
    }

    // Re-evaluate contenders in threshold order to preserve strict ties and
    // the exact cost used by the Python caller to decide whether to recurse.
    std::fill(mask.begin(), mask.end(), std::uint8_t{1});
    moved = 0;
    for (const auto& candidate : candidates) {
        if (candidate.lower > best_upper || candidate.lower >= best.cost) {
            continue;
        }
        while (moved < candidate.moved) {
            mask[order[moved++]] = 0;
        }
        const auto cost = exact_cost();
        if (cost < best.cost) {
            best = {mask, cost};
        }
        if (best.cost == 0.0) {
            break;
        }
    }
    return best;
}
} // namespace

SpectralCut spectral_cut(const double* eigenvector, const double* degrees,
                         std::size_t nodes, const std::int32_t* columns,
                         const std::int32_t* rows, const double* weights,
                         std::size_t cuts, bool symmetric) {
    return spectral_cut_with_order(eigenvector, degrees, nodes, columns, rows, weights,
                                   cuts, symmetric, nullptr, false);
}

namespace {

bool symmetric_tridiag_ql(std::size_t n, double* a, double* d, double* e) {
    for (std::size_t i = n - 1; i > 0; --i) {
        const std::size_t l = i - 1;
        double h = 0.0;
        double scale = 0.0;
        if (l > 0) {
            for (std::size_t k = 0; k <= l; ++k) {
                scale += std::abs(a[i * n + k]);
            }
            if (scale == 0.0) {
                e[i] = a[i * n + l];
            } else {
                for (std::size_t k = 0; k <= l; ++k) {
                    a[i * n + k] /= scale;
                    h += a[i * n + k] * a[i * n + k];
                }
                double f = a[i * n + l];
                double g = f >= 0.0 ? -std::sqrt(h) : std::sqrt(h);
                e[i] = scale * g;
                h -= f * g;
                a[i * n + l] = f - g;
                f = 0.0;
                for (std::size_t j = 0; j <= l; ++j) {
                    a[j * n + i] = a[i * n + j] / h;
                    g = 0.0;
                    for (std::size_t k = 0; k <= j; ++k) {
                        g += a[j * n + k] * a[i * n + k];
                    }
                    for (std::size_t k = j + 1; k <= l; ++k) {
                        g += a[k * n + j] * a[i * n + k];
                    }
                    e[j] = g / h;
                    f += e[j] * a[i * n + j];
                }
                const double hh = f / (h + h);
                for (std::size_t j = 0; j <= l; ++j) {
                    f = a[i * n + j];
                    g = e[j] - hh * f;
                    e[j] = g;
                    for (std::size_t k = 0; k <= j; ++k) {
                        a[j * n + k] -= f * e[k] + g * a[i * n + k];
                    }
                }
            }
        } else {
            e[i] = a[i * n + l];
        }
        d[i] = h;
    }
    d[0] = 0.0;
    e[0] = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        if (d[i] != 0.0) {
            for (std::size_t j = 0; j < i; ++j) {
                double g = 0.0;
                for (std::size_t k = 0; k < i; ++k) {
                    g += a[i * n + k] * a[k * n + j];
                }
                for (std::size_t k = 0; k < i; ++k) {
                    a[k * n + j] -= g * a[k * n + i];
                }
            }
        }
        d[i] = a[i * n + i];
        a[i * n + i] = 1.0;
        for (std::size_t j = 0; j < i; ++j) {
            a[j * n + i] = a[i * n + j] = 0.0;
        }
    }

    for (std::size_t i = 1; i < n; ++i) {
        e[i - 1] = e[i];
    }
    e[n - 1] = 0.0;

    constexpr double eps = std::numeric_limits<double>::epsilon();
    for (std::size_t l = 0; l < n; ++l) {
        int iter = 0;
        for (;;) {
            std::size_t m = l;
            for (; m + 1 < n; ++m) {
                const double dd = std::abs(d[m]) + std::abs(d[m + 1]);
                if (!std::isfinite(dd) || !std::isfinite(e[m])) return false;
                if (std::abs(e[m]) <= eps * dd) break;
            }
            if (m == l) break;
            if (++iter > 60) return false;
            double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            double r = std::hypot(g, 1.0);
            if (!std::isfinite(g) || !std::isfinite(r)) return false;
            g = d[m] - d[l] + e[l] / (g + std::copysign(r, g));
            double s = 1.0;
            double c = 1.0;
            double p = 0.0;
            bool underflow = false;
            for (std::size_t i = m; i > l;) {
                --i;
                const double f = s * e[i];
                const double b = c * e[i];
                r = std::hypot(f, g);
                e[i + 1] = r;
                if (r == 0.0) {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    underflow = true;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
                for (std::size_t k = 0; k < n; ++k) {
                    const double z_next = a[k * n + i + 1];
                    const double z_curr = a[k * n + i];
                    a[k * n + i + 1] = s * z_curr + c * z_next;
                    a[k * n + i] = c * z_curr - s * z_next;
                }
            }
            if (underflow) continue;
            d[l] -= p;
            e[l] = g;
            e[m] = 0.0;
        }
    }
    return true;
}

double dot_scalar(std::size_t n, const double* a, const double* b) {
    double s = 0.0;
    for (std::size_t i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

void axpy_scalar(std::size_t n, double alpha, const double* x, double* y) {
    for (std::size_t i = 0; i < n; ++i) y[i] += alpha * x[i];
}

void cgs_dot4_scalar(std::size_t n, const double* w, const double* const* vecs,
                     std::size_t count, double* dots) {
    std::size_t b = 0;
    for (; b + 4 <= count; b += 4) {
        const double* const v0 = vecs[b];
        const double* const v1 = vecs[b + 1];
        const double* const v2 = vecs[b + 2];
        const double* const v3 = vecs[b + 3];
        double d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const double wi = w[i];
            d0 += wi * v0[i];
            d1 += wi * v1[i];
            d2 += wi * v2[i];
            d3 += wi * v3[i];
        }
        dots[b] = d0;
        dots[b + 1] = d1;
        dots[b + 2] = d2;
        dots[b + 3] = d3;
    }
    for (; b < count; ++b) {
        dots[b] = dot_scalar(n, w, vecs[b]);
    }
}

double cgs_axpy4_scalar(std::size_t n, double* w, const double* const* vecs,
                         const double* coeffs, std::size_t count) {
    if (count == 0) {
        return dot_scalar(n, w, w);
    }
    std::size_t b = 0;
    for (; b + 4 <= count; b += 4) {
        const double* const v0 = vecs[b];
        const double* const v1 = vecs[b + 1];
        const double* const v2 = vecs[b + 2];
        const double* const v3 = vecs[b + 3];
        const double s0 = coeffs[b];
        const double s1 = coeffs[b + 1];
        const double s2 = coeffs[b + 2];
        const double s3 = coeffs[b + 3];
        if (b + 4 == count) {
            double sum = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                const double wi = w[i] - (s0 * v0[i] + s1 * v1[i] + s2 * v2[i] + s3 * v3[i]);
                w[i] = wi;
                sum += wi * wi;
            }
            return sum;
        }
        for (std::size_t i = 0; i < n; ++i) {
            w[i] -= s0 * v0[i] + s1 * v1[i] + s2 * v2[i] + s3 * v3[i];
        }
    }
    for (; b + 1 < count; ++b) {
        axpy_scalar(n, -coeffs[b], vecs[b], w);
    }
    const double alpha = -coeffs[b];
    const double* const x = vecs[b];
    double sum = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double yi = w[i] + alpha * x[i];
        w[i] = yi;
        sum += yi * yi;
    }
    return sum;
}

std::vector<std::size_t> sort_perm_by_values(std::size_t n, const double* values, bool descending = false) {
    std::vector<std::size_t> perm(n);
    std::iota(perm.begin(), perm.end(), std::size_t{0});
    if (descending) {
        std::sort(perm.begin(), perm.end(), [values](std::size_t lhs, std::size_t rhs) {
            return values[lhs] > values[rhs];
        });
    } else {
        std::sort(perm.begin(), perm.end(), [values](std::size_t lhs, std::size_t rhs) {
            return values[lhs] < values[rhs];
        });
    }
    return perm;
}

enum class RitzStatus { continue_krylov, converged, abort };

struct LanczosConfig {
    std::size_t ncv;
    std::size_t max_keep;
    std::size_t max_restarts;
    bool descending;
    bool allow_small_invariant;
    bool early_checkpoints;
};

template<class OrthoFn, class AxpyFn, class ApplyFn, class CheckRitzFn>
bool thick_restart_lanczos(std::size_t nodes, const double* v0, const double* v1,
                           const LanczosConfig& cfg,
                           OrthoFn&& ortho_dgks, AxpyFn&& axpy,
                           ApplyFn&& apply_op, CheckRitzFn&& check_ritz) {
    const std::size_t ncv = cfg.ncv;
    if (nodes > std::vector<double>().max_size() / ncv) return false;
    std::vector<double> q(ncv * nodes, 0.0);
    auto q_ptr = [&](std::size_t idx) { return q.data() + idx * nodes; };
    std::copy(v0, v0 + nodes, q_ptr(0));
    std::vector<const double*> basis(ncv + 1);
    std::vector<double> coeffs(ncv + 1), corr(ncv + 1);
    basis[0] = v1;
    const double q0_norm2 = ortho_dgks(q_ptr(0), basis.data(), 1, coeffs.data(), corr.data());
    const double q0_norm = std::sqrt(q0_norm2);
    if (!(q0_norm > 1e-14)) return false;
    const double inv_q0 = 1.0 / q0_norm;
    for (std::size_t i = 0; i < nodes; ++i) q_ptr(0)[i] *= inv_q0;

    std::vector<double> next_q(cfg.max_keep * nodes, 0.0);
    std::vector<double> h(ncv * ncv, 0.0);
    std::vector<double> z(ncv * ncv, 0.0);
    std::vector<double> d(ncv, 0.0), e(ncv, 0.0), w(nodes, 0.0);
    std::size_t keep = 0;

    for (std::size_t restart = 0; restart < cfg.max_restarts; ++restart) {
        std::size_t m = ncv;
        bool invariant = false;
        double beta = 0.0;
        std::vector<std::size_t> perm_restart;
        for (std::size_t k = keep; k < ncv; ++k) {
            apply_op(q_ptr(k), w.data());
            basis[k + 1] = q_ptr(k);
            const double w_norm2 = ortho_dgks(w.data(), basis.data(), k + 2,
                                              coeffs.data(), corr.data());
            h[k * ncv + k] = coeffs[1 + k];
            if (k == keep) {
                for (std::size_t j = 0; j < keep; ++j) {
                    h[j * ncv + k] = h[k * ncv + j] = coeffs[1 + j];
                }
            }
            beta = std::sqrt(w_norm2);
            if (!(beta > 1e-14)) {
                if (!cfg.allow_small_invariant && k + 1 < nodes - 1) return false;
                m = k + 1;
                invariant = true;
            } else if (k + 1 < ncv) {
                const double inv_beta = 1.0 / beta;
                double* next = q_ptr(k + 1);
                for (std::size_t i = 0; i < nodes; ++i) next[i] = w[i] * inv_beta;
                h[(k + 1) * ncv + k] = h[k * ncv + (k + 1)] = beta;
            }

            const std::size_t m_cur = k + 1;
            const bool at_end = invariant || (m_cur == ncv);
            const bool at_early = cfg.early_checkpoints && !at_end &&
                (m_cur == 10 || m_cur == 16 || m_cur == 24);
            if (at_end || at_early) {
                if (m_cur < 2) {
                    if (at_end) return false;
                } else {
                    for (std::size_t i = 0; i < m_cur; ++i) {
                        for (std::size_t j = 0; j < m_cur; ++j) {
                            z[i * m_cur + j] = h[i * ncv + j];
                        }
                    }
                    bool ql_ok = symmetric_tridiag_ql(m_cur, z.data(), d.data(), e.data());
                    for (std::size_t i = 0; ql_ok && i < m_cur; ++i) {
                        if (!std::isfinite(d[i])) ql_ok = false;
                    }
                    if (!ql_ok) {
                        if (at_end) return false;
                    } else {
                        auto perm = sort_perm_by_values(m_cur, d.data(), cfg.descending);
                        const auto status = check_ritz(m_cur, invariant, at_end, beta,
                                                       d.data(), z.data(), perm, q_ptr);
                        if (status == RitzStatus::converged) return true;
                        if (status == RitzStatus::abort) return false;
                        if (at_end) perm_restart = std::move(perm);
                    }
                }
            }
            if (at_end) break;
        }
        if (restart + 1 == cfg.max_restarts) break;

        const std::size_t new_keep = std::min<std::size_t>(cfg.max_keep, m - 2);
        std::fill(next_q.begin(), next_q.begin() + new_keep * nodes, 0.0);
        for (std::size_t j = 0; j < new_keep; ++j) {
            const std::size_t col = perm_restart[j];
            double* dst = next_q.data() + j * nodes;
            for (std::size_t i = 0; i < m; ++i) {
                axpy(z[i * m + col], q_ptr(i), dst);
            }
        }
        std::copy(next_q.begin(), next_q.begin() + new_keep * nodes, q.begin());
        for (std::size_t j = 0; j < new_keep; ++j) {
            double* qj = q_ptr(j);
            const double nrm2 = ortho_dgks(qj, basis.data(), j + 1, coeffs.data(), corr.data());
            const double nrm = std::sqrt(nrm2);
            if (!(nrm > 1e-14)) return false;
            const double inv = 1.0 / nrm;
            for (std::size_t i = 0; i < nodes; ++i) qj[i] *= inv;
            basis[j + 1] = qj;
        }
        const double inv_beta = 1.0 / beta;
        double* qk = q_ptr(new_keep);
        for (std::size_t i = 0; i < nodes; ++i) qk[i] = w[i] * inv_beta;
        const double qk_norm2 = ortho_dgks(qk, basis.data(), new_keep + 1,
                                           coeffs.data(), corr.data());
        const double qk_norm = std::sqrt(qk_norm2);
        if (!(qk_norm > 1e-14)) return false;
        const double inv_qk = 1.0 / qk_norm;
        for (std::size_t i = 0; i < nodes; ++i) qk[i] *= inv_qk;

        std::fill(h.begin(), h.end(), 0.0);
        for (std::size_t j = 0; j < new_keep; ++j) {
            h[j * ncv + j] = d[perm_restart[j]];
            const double rho = beta * z[(m - 1) * m + perm_restart[j]];
            h[j * ncv + new_keep] = h[new_keep * ncv + j] = rho;
        }
        keep = new_keep;
    }
    return false;
}

void build_sym_offdiag_adj(std::size_t nodes, const std::int32_t* lap_offsets,
                           const std::int32_t* lap_indices, const double* lap_values,
                           std::vector<std::uint32_t>& adj_off,
                           std::vector<std::uint32_t>& adj_idx) {
    std::vector<std::uint32_t> in_off(nodes + 1, 0);
    bool sorted_cols = true;
    for (std::size_t col = 0; col < nodes; ++col) {
        std::int32_t prev = -1;
        for (auto k = lap_offsets[col]; k < lap_offsets[col + 1]; ++k) {
            const auto row = lap_indices[k];
            if (row <= prev) sorted_cols = false;
            prev = row;
            if (static_cast<std::size_t>(row) != col && lap_values[k] != 0.0) {
                ++in_off[static_cast<std::size_t>(row) + 1];
            }
        }
    }
    std::partial_sum(in_off.begin(), in_off.end(), in_off.begin());
    std::vector<std::uint32_t> in_idx(in_off.back());
    {
        auto cursors = in_off;
        for (std::size_t col = 0; col < nodes; ++col) {
            for (auto k = lap_offsets[col]; k < lap_offsets[col + 1]; ++k) {
                const auto row = static_cast<std::size_t>(lap_indices[k]);
                if (row != col && lap_values[k] != 0.0) {
                    in_idx[cursors[row]++] = static_cast<std::uint32_t>(col);
                }
            }
        }
    }
    adj_off.assign(nodes + 1, 0);
    adj_idx.clear();
    adj_idx.reserve(in_idx.size());
    if (sorted_cols) {
        const auto sentinel = static_cast<std::uint32_t>(nodes);
        for (std::size_t u = 0; u < nodes; ++u) {
            auto out_k = lap_offsets[u];
            const auto out_end = lap_offsets[u + 1];
            auto in_k = in_off[u];
            const auto in_end = in_off[u + 1];
            while (out_k < out_end || in_k < in_end) {
                while (out_k < out_end &&
                       (static_cast<std::size_t>(lap_indices[out_k]) == u ||
                        lap_values[out_k] == 0.0)) {
                    ++out_k;
                }
                const auto a = out_k < out_end ? static_cast<std::uint32_t>(lap_indices[out_k]) : sentinel;
                const auto b = in_k < in_end ? in_idx[in_k] : sentinel;
                const auto v = std::min(a, b);
                if (v == sentinel) break;
                adj_idx.push_back(v);
                if (a == v) ++out_k;
                if (b == v) ++in_k;
            }
            adj_off[u + 1] = static_cast<std::uint32_t>(adj_idx.size());
        }
    } else {
        std::vector<std::uint32_t> seen(nodes, static_cast<std::uint32_t>(nodes));
        for (std::size_t u = 0; u < nodes; ++u) {
            const auto tag = static_cast<std::uint32_t>(u);
            for (auto k = lap_offsets[u]; k < lap_offsets[u + 1]; ++k) {
                const auto v = static_cast<std::uint32_t>(lap_indices[k]);
                if (v != tag && lap_values[k] != 0.0 && seen[v] != tag) {
                    seen[v] = tag;
                    adj_idx.push_back(v);
                }
            }
            for (auto k = in_off[u]; k < in_off[u + 1]; ++k) {
                const auto v = in_idx[k];
                if (seen[v] != tag) {
                    seen[v] = tag;
                    adj_idx.push_back(v);
                }
            }
            adj_off[u + 1] = static_cast<std::uint32_t>(adj_idx.size());
        }
    }
}

bool eval_v2_cut(const double* v2, const double* degrees, std::size_t nodes,
                 const std::int32_t* w_offsets, const std::int32_t* w_indices,
                 const double* w_weights, std::size_t cuts, SpectralCut& out,
                 double threshold = std::numeric_limits<double>::infinity()) {
    std::vector<std::size_t> order;
    const std::size_t* order_ptr = nullptr;
    if (nodes > 0 && cuts > 2 &&
        !std::any_of(v2, v2 + nodes, [](double value) { return std::isnan(value); })) {
        order.resize(nodes);
        std::iota(order.begin(), order.end(), std::size_t{0});
        std::sort(order.begin(), order.end(), [&](auto first, auto second) {
            return v2[first] < v2[second];
        });
        order_ptr = order.data();
    }
    auto cut_pos = spectral_cut_with_order(
        v2, degrees, nodes, w_offsets, w_indices, w_weights, cuts, true, order_ptr, true);
    std::vector<double> neg_v2(nodes);
    for (std::size_t i = 0; i < nodes; ++i) neg_v2[i] = -v2[i];
    if (order_ptr) {
        std::reverse(order.begin(), order.end());
    }
    auto cut_neg = spectral_cut_with_order(
        neg_v2.data(), degrees, nodes, w_offsets, w_indices, w_weights, cuts, true, order_ptr, true);
    // Orientation cannot affect the recursion if neither sign passes the
    // threshold. No eigensolver fallback is needed to distinguish the masks.
    if (cut_pos.cost < threshold || cut_neg.cost < threshold) {
        if (cut_pos.cost != cut_neg.cost) return false;
        for (std::size_t i = 0; i < nodes; ++i) {
            if (cut_pos.mask[i] == cut_neg.mask[i]) return false;
        }
    }
    out = std::move(cut_pos);
    return true;
}

bool is_symmetric_csc(std::size_t nodes, const std::int32_t* offsets,
                      const std::int32_t* indices, const double* values) {
    std::vector<std::int32_t> row_counts(nodes, 0);
    std::vector<std::int32_t> col_counts(nodes, 0);
    bool sorted = true;
    for (std::size_t col = 0; col < nodes; ++col) {
        std::int32_t prev = -1;
        for (auto k = offsets[col]; k < offsets[col + 1]; ++k) {
            const auto row = indices[k];
            if (row <= prev) sorted = false;
            prev = row;
            if (values[k] == 0.0) continue;
            if (static_cast<std::size_t>(row) != col) {
                ++col_counts[col];
                ++row_counts[static_cast<std::size_t>(row)];
            }
        }
    }
    if (col_counts != row_counts) return false;
    if (sorted) {
        std::vector<std::int32_t> in_off(nodes + 1, 0);
        for (std::size_t i = 0; i < nodes; ++i) in_off[i + 1] = in_off[i] + row_counts[i];
        std::vector<std::int32_t> in_idx(in_off.back());
        std::vector<double> in_val(in_off.back());
        auto cur = in_off;
        for (std::size_t col = 0; col < nodes; ++col) {
            for (auto k = offsets[col]; k < offsets[col + 1]; ++k) {
                const auto row = static_cast<std::size_t>(indices[k]);
                if (row != col && values[k] != 0.0) {
                    const auto pos = cur[row]++;
                    in_idx[pos] = static_cast<std::int32_t>(col);
                    in_val[pos] = values[k];
                }
            }
        }
        for (std::size_t u = 0; u < nodes; ++u) {
            auto p = in_off[u];
            const auto p_end = in_off[u + 1];
            for (auto k = offsets[u]; k < offsets[u + 1]; ++k) {
                const auto v = indices[k];
                if (static_cast<std::size_t>(v) == u || values[k] == 0.0) continue;
                if (p >= p_end || in_idx[p] != v) return false;
                const double a = values[k];
                const double b = in_val[p++];
                if (std::abs(a - b) > 1e-12 * (1.0 + std::max(std::abs(a), std::abs(b)))) {
                    return false;
                }
            }
            if (p != p_end) return false;
        }
        return true;
    }
    std::vector<std::vector<std::pair<std::int32_t, double>>> cols(nodes);
    for (std::size_t col = 0; col < nodes; ++col) {
        for (auto k = offsets[col]; k < offsets[col + 1]; ++k) {
            if (static_cast<std::size_t>(indices[k]) != col && values[k] != 0.0) {
                cols[col].emplace_back(indices[k], values[k]);
            }
        }
        std::sort(cols[col].begin(), cols[col].end(),
                  [](const auto& x, const auto& y) { return x.first < y.first; });
    }
    for (std::size_t col = 0; col < nodes; ++col) {
        for (const auto& [row, a] : cols[col]) {
            const auto& rcol = cols[static_cast<std::size_t>(row)];
            auto it = std::lower_bound(rcol.begin(), rcol.end(), static_cast<std::int32_t>(col),
                                       [](const auto& p, std::int32_t target) { return p.first < target; });
            if (it == rcol.end() || it->first != static_cast<std::int32_t>(col)) return false;
            const double b = it->second;
            if (std::abs(a - b) > 1e-12 * (1.0 + std::max(std::abs(a), std::abs(b)))) return false;
        }
    }
    return true;
}

bool fiedler_cut_impl(std::size_t nodes,
                      const std::int32_t* lap_offsets, const std::int32_t* lap_indices,
                      const double* lap_values,
                      const std::int32_t* w_offsets, const std::int32_t* w_indices,
                      const double* w_weights,
                      const double* degrees, const double* v0, std::size_t cuts,
                      SpectralCut* cut_out, double* eigenvector_out,
                      bool prevalidated_connected = false,
                      double threshold = std::numeric_limits<double>::infinity()) {
    if (!prevalidated_connected) {
        if (nodes <= 2) return false;
        if (!valid_csc(nodes, lap_offsets, lap_indices) ||
            !valid_csc(nodes, w_offsets, w_indices)) {
            return false;
        }
        for (std::int32_t k = 0; k < lap_offsets[nodes]; ++k) {
            if (!std::isfinite(lap_values[k])) return false;
        }
        for (std::int32_t k = 0; k < w_offsets[nodes]; ++k) {
            if (!std::isfinite(w_weights[k])) return false;
        }
    }

    std::vector<double> v1(nodes);
    double v1_norm2 = 0.0;
    for (std::size_t i = 0; i < nodes; ++i) {
        if (!prevalidated_connected &&
            (!(degrees[i] > 0.0) || !std::isfinite(degrees[i]) || !std::isfinite(v0[i]))) {
            return false;
        }
        v1[i] = std::sqrt(degrees[i]);
        v1_norm2 += degrees[i];
    }
    if (!(v1_norm2 > 0.0) || !std::isfinite(v1_norm2)) return false;
    const double inv_v1_norm = 1.0 / std::sqrt(v1_norm2);
    for (std::size_t i = 0; i < nodes; ++i) v1[i] *= inv_v1_norm;

    const bool use_avx2 = has_avx2();
    (void)use_avx2;
    auto dot = [&](const double* a, const double* b) -> double {
#ifdef SLIMCV_AVX2
        if (use_avx2) return dot_avx2(nodes, a, b);
#endif
        return dot_scalar(nodes, a, b);
    };
    auto axpy = [&](double alpha, const double* x, double* y) {
#ifdef SLIMCV_AVX2
        if (use_avx2) { axpy_avx2(nodes, alpha, x, y); return; }
#endif
        axpy_scalar(nodes, alpha, x, y);
    };
    auto cgs_dot4 = [&](const double* w, const double* const* vecs, std::size_t count, double* dots) {
#ifdef SLIMCV_AVX2
        if (use_avx2) { cgs_dot4_avx2(nodes, w, vecs, count, dots); return; }
#endif
        cgs_dot4_scalar(nodes, w, vecs, count, dots);
    };
    auto cgs_axpy4 = [&](double* w, const double* const* vecs, const double* coeffs, std::size_t count) -> double {
#ifdef SLIMCV_AVX2
        if (use_avx2) return cgs_axpy4_avx2(nodes, w, vecs, coeffs, count);
#endif
        return cgs_axpy4_scalar(nodes, w, vecs, coeffs, count);
    };
    // CGS + DGKS conditional re-orthogonalization (threshold 1/sqrt(2), norm2 < 0.5).
    auto ortho_dgks = [&](double* target, const double* const* basis, std::size_t count,
                          double* coeffs, double* corr) -> double {
        const double norm2_before = dot(target, target);
        cgs_dot4(target, basis, count, coeffs);
        double norm2_after = cgs_axpy4(target, basis, coeffs, count);
        if (norm2_after < 0.5 * norm2_before) {
            cgs_dot4(target, basis, count, corr);
            norm2_after = cgs_axpy4(target, basis, corr, count);
            for (std::size_t j = 0; j < count; ++j) {
                coeffs[j] += corr[j];
            }
        }
        return norm2_after;
    };
    auto apply_lap = [&](const double* x, double* y) {
        for (std::size_t col = 0; col < nodes; ++col) {
            double sum = 0.0;
            for (auto k = lap_offsets[col]; k < lap_offsets[col + 1]; ++k) {
                sum += lap_values[k] * x[lap_indices[k]];
            }
            y[col] = sum;
        }
    };

    std::vector<double> v2(nodes, 0.0);
    double lambda2 = 0.0;
    double lambda3 = 0.0;

    if (nodes <= 48) {
        std::vector<double> a(nodes * nodes, 0.0);
        for (std::size_t col = 0; col < nodes; ++col) {
            for (auto k = lap_offsets[col]; k < lap_offsets[col + 1]; ++k) {
                a[static_cast<std::size_t>(lap_indices[k]) * nodes + col] += lap_values[k];
            }
        }
        for (std::size_t i = 0; i < nodes; ++i) {
            for (std::size_t j = i + 1; j < nodes; ++j) {
                const double sym = 0.5 * (a[i * nodes + j] + a[j * nodes + i]);
                a[i * nodes + j] = a[j * nodes + i] = sym;
            }
        }
        std::vector<double> d(nodes), e(nodes);
        if (!symmetric_tridiag_ql(nodes, a.data(), d.data(), e.data())) return false;
        for (std::size_t i = 0; i < nodes; ++i) {
            if (!std::isfinite(d[i])) return false;
        }
        const auto perm = sort_perm_by_values(nodes, d.data());
        lambda2 = d[perm[1]];
        lambda3 = d[perm[2]];
        const std::size_t col = perm[1];
        for (std::size_t i = 0; i < nodes; ++i) v2[i] = a[i * nodes + col];
    } else {
        if (!prevalidated_connected) {
            std::vector<std::uint8_t> visited(nodes, 0);
            std::vector<std::size_t> bfs_q;
            bfs_q.reserve(nodes);
            visited[0] = 1;
            bfs_q.push_back(0);
            for (std::size_t qi = 0; qi < bfs_q.size(); ++qi) {
                const std::size_t u = bfs_q[qi];
                for (auto k = lap_offsets[u]; k < lap_offsets[u + 1]; ++k) {
                    if (std::abs(lap_values[k]) <= 1e-12) continue;
                    const auto v = static_cast<std::size_t>(lap_indices[k]);
                    if (v < nodes && !visited[v]) {
                        visited[v] = 1;
                        bfs_q.push_back(v);
                    }
                }
            }
            if (bfs_q.size() != nodes) return false;
        }

        bool used_shift_invert = false;
        {
            std::vector<std::uint32_t> adj_off;
            std::vector<std::uint32_t> adj_idx;
            build_sym_offdiag_adj(nodes, lap_offsets, lap_indices, lap_values, adj_off, adj_idx);
            std::vector<std::uint32_t> deg(nodes);
            for (std::size_t i = 0; i < nodes; ++i) deg[i] = adj_off[i + 1] - adj_off[i];

            std::size_t start = 0;
            for (std::size_t i = 1; i < nodes; ++i) {
                if (deg[i] < deg[start]) start = i;
            }
            {
                std::vector<std::int32_t> dist(nodes, -1);
                std::vector<std::uint32_t> q_bfs;
                q_bfs.reserve(nodes);
                for (int pass = 0; pass < 2; ++pass) {
                    std::fill(dist.begin(), dist.end(), -1);
                    q_bfs.clear();
                    dist[start] = 0;
                    q_bfs.push_back(static_cast<std::uint32_t>(start));
                    std::int32_t max_d = 0;
                    for (std::size_t qi = 0; qi < q_bfs.size(); ++qi) {
                        const auto u = q_bfs[qi];
                        const auto du = dist[u];
                        for (auto k = adj_off[u]; k < adj_off[u + 1]; ++k) {
                            const auto v = adj_idx[k];
                            if (dist[v] < 0) {
                                dist[v] = du + 1;
                                max_d = std::max(max_d, du + 1);
                                q_bfs.push_back(v);
                            }
                        }
                    }
                    std::size_t best = start;
                    std::uint32_t best_deg = std::numeric_limits<std::uint32_t>::max();
                    for (std::size_t i = 0; i < q_bfs.size(); ++i) {
                        const auto u = q_bfs[i];
                        if (dist[u] == max_d && deg[u] < best_deg) {
                            best_deg = deg[u];
                            best = u;
                        }
                    }
                    start = best;
                }
            }

            std::vector<std::size_t> rcm_perm;
            rcm_perm.reserve(nodes);
            std::vector<std::uint8_t> rcm_vis(nodes, 0);
            std::vector<std::uint32_t> nbrs;
            auto bfs_rcm = [&](std::size_t seed) {
                const std::size_t base_idx = rcm_perm.size();
                rcm_vis[seed] = 1;
                rcm_perm.push_back(seed);
                for (std::size_t qi = base_idx; qi < rcm_perm.size(); ++qi) {
                    const auto u = rcm_perm[qi];
                    nbrs.clear();
                    for (auto k = adj_off[u]; k < adj_off[u + 1]; ++k) {
                        const auto v = adj_idx[k];
                        if (!rcm_vis[v]) {
                            rcm_vis[v] = 1;
                            nbrs.push_back(v);
                        }
                    }
                    std::sort(nbrs.begin(), nbrs.end(), [&](std::uint32_t a, std::uint32_t b) {
                        return deg[a] != deg[b] ? deg[a] < deg[b] : a < b;
                    });
                    for (auto v : nbrs) rcm_perm.push_back(v);
                }
            };
            bfs_rcm(start);
            for (std::size_t i = 0; i < nodes; ++i) {
                if (!rcm_vis[i]) bfs_rcm(i);
            }
            std::reverse(rcm_perm.begin(), rcm_perm.end());

            std::vector<std::size_t> inv_perm(nodes);
            for (std::size_t i = 0; i < nodes; ++i) inv_perm[rcm_perm[i]] = i;

            std::vector<std::size_t> sky_first(nodes);
            std::iota(sky_first.begin(), sky_first.end(), std::size_t{0});
            for (std::size_t old_col = 0; old_col < nodes; ++old_col) {
                const std::size_t j = inv_perm[old_col];
                for (auto k = lap_offsets[old_col]; k < lap_offsets[old_col + 1]; ++k) {
                    if (lap_values[k] == 0.0) continue;
                    const auto old_row = static_cast<std::size_t>(lap_indices[k]);
                    const std::size_t i = inv_perm[old_row];
                    const std::size_t lo = std::min(i, j);
                    const std::size_t hi = std::max(i, j);
                    sky_first[hi] = std::min(sky_first[hi], lo);
                }
            }
            std::size_t max_bw = 0;
            for (std::size_t j = 0; j < nodes; ++j) {
                max_bw = std::max(max_bw, j - sky_first[j]);
            }

            // Limit actual skyline storage, not the vertex ID. A chain's
            // bandwidth is one however large it is; a wide graph uses CSR Lanczos.
            if (max_bw <= 128 && nodes <= std::vector<double>().max_size() / (max_bw + 1)) {
                used_shift_invert = true;
                std::vector<std::size_t> sky_offsets(nodes + 1, 0);
                for (std::size_t j = 0; j < nodes; ++j) {
                    sky_offsets[j + 1] = sky_offsets[j] + (j - sky_first[j] + 1);
                }
                std::vector<double> sky_base(sky_offsets.back(), 0.0);
                for (std::size_t old_col = 0; old_col < nodes; ++old_col) {
                    const std::size_t j = inv_perm[old_col];
                    for (auto k = lap_offsets[old_col]; k < lap_offsets[old_col + 1]; ++k) {
                        const auto old_row = static_cast<std::size_t>(lap_indices[k]);
                        const std::size_t i = inv_perm[old_row];
                        const double val = 0.5 * lap_values[k];
                        if (i <= j) sky_base[sky_offsets[j] + (i - sky_first[j])] += val;
                        if (j <= i) sky_base[sky_offsets[i] + (j - sky_first[i])] += val;
                    }
                }

                std::vector<double> v1_perm(nodes), v0_perm(nodes);
                for (std::size_t i = 0; i < nodes; ++i) {
                    v1_perm[i] = v1[rcm_perm[i]];
                    v0_perm[i] = v0[rcm_perm[i]];
                }

                auto run_shift_invert = [&](double sigma, bool& pivot_failed, bool& want_smaller_sigma) -> bool {
                    pivot_failed = false;
                    want_smaller_sigma = false;
                    std::vector<double> sky = sky_base;
                    std::vector<double> inv_diag(nodes);
                    for (std::size_t j = 0; j < nodes; ++j) {
                        sky[sky_offsets[j + 1] - 1] += sigma;
                    }
                    bool chol_ok = true;
#ifdef SLIMCV_AVX2
                    if (use_avx2) {
                        chol_ok = skyline_cholesky_avx2(
                            nodes, sky_first.data(), sky_offsets.data(), sky.data(), inv_diag.data());
                    } else
#endif
                    {
                        for (std::size_t j = 0; j < nodes; ++j) {
                            const std::size_t first_j = sky_first[j];
                            double* const row_j = sky.data() + sky_offsets[j];
                            for (std::size_t i = first_j; i < j; ++i) {
                                const std::size_t first_i = sky_first[i];
                                const std::size_t k_start = std::max(first_j, first_i);
                                const double* const row_i = sky.data() + sky_offsets[i];
                                double s = row_j[i - first_j];
                                const std::size_t len = i - k_start;
                                if (len > 0) {
                                    s -= dot_scalar(len, row_j + (k_start - first_j), row_i + (k_start - first_i));
                                }
                                row_j[i - first_j] = s * inv_diag[i];
                            }
                            const std::size_t len_j = j - first_j;
                            double diag = row_j[len_j];
                            if (len_j > 0) {
                                diag -= dot_scalar(len_j, row_j, row_j);
                            }
                            if (!(diag > 1e-15) || !std::isfinite(diag)) {
                                chol_ok = false;
                                break;
                            }
                            const double ljj = std::sqrt(diag);
                            row_j[len_j] = ljj;
                            inv_diag[j] = 1.0 / ljj;
                        }
                    }
                    if (!chol_ok) {
                        pivot_failed = true;
                        return false;
                    }

                    auto apply_minv_proj = [&](const double* x, double* y) {
#ifdef SLIMCV_AVX2
                        if (use_avx2) {
                            skyline_solve_avx2(
                                nodes, sky_first.data(), sky_offsets.data(),
                                sky.data(), inv_diag.data(), x, y);
                        } else
#endif
                        {
                            for (std::size_t j = 0; j < nodes; ++j) {
                                const std::size_t first_j = sky_first[j];
                                const double* const row_j = sky.data() + sky_offsets[j];
                                const std::size_t len_j = j - first_j;
                                double s = x[j];
                                if (len_j > 0) s -= dot_scalar(len_j, row_j, y + first_j);
                                y[j] = s * inv_diag[j];
                            }
                            for (std::size_t j = nodes; j-- > 0;) {
                                const std::size_t first_j = sky_first[j];
                                const double* const row_j = sky.data() + sky_offsets[j];
                                const std::size_t len_j = j - first_j;
                                const double yj = y[j] * inv_diag[j];
                                y[j] = yj;
                                if (len_j > 0) axpy_scalar(len_j, -yj, row_j, y + first_j);
                            }
                        }
                        double c_p = 0.0, c_corr = 0.0;
                        const double* const v1_p[1]{v1_perm.data()};
                        ortho_dgks(y, v1_p, 1, &c_p, &c_corr);
                    };

                    std::vector<double> u2(nodes, 0.0), u3(nodes, 0.0);
                    double last_mu0 = 0.0;
                    const LanczosConfig cfg{std::min<std::size_t>(nodes - 1, 32), 8, 24, true, true, true};
                    const bool si_converged = thick_restart_lanczos(
                        nodes, v0_perm.data(), v1_perm.data(), cfg, ortho_dgks, axpy, apply_minv_proj,
                        [&](std::size_t m, bool invariant, bool at_end, double beta,
                            const double* d, const double* z, const std::vector<std::size_t>& perm_ritz,
                            auto q_ptr) -> RitzStatus {
                            const double mu0 = d[perm_ritz[0]];
                            const double mu1 = d[perm_ritz[1]];
                            if (!(mu0 > 0.0) || !(mu1 > 0.0)) {
                                return at_end ? RitzStatus::abort : RitzStatus::continue_krylov;
                            }
                            if (at_end) last_mu0 = mu0;
                            const double res_mu0 = invariant ? 0.0 : std::abs(beta * z[(m - 1) * m + perm_ritz[0]]);
                            const double res_mu1 = invariant ? 0.0 : std::abs(beta * z[(m - 1) * m + perm_ritz[1]]);
                            const double est_res0 = res_mu0 * (2.0 + sigma) / (mu0 * mu0);
                            const double est_res1 = res_mu1 * (2.0 + sigma) / (mu1 * mu1);
                            if (invariant || (est_res0 <= 1e-12 && (est_res1 <= 1e-5 || res_mu1 <= 1e-7 * mu1))) {
                                std::fill(u2.begin(), u2.end(), 0.0);
                                std::fill(u3.begin(), u3.end(), 0.0);
                                const std::size_t col0 = perm_ritz[0];
                                const std::size_t col1 = perm_ritz[1];
                                for (std::size_t i = 0; i < m; ++i) {
                                    axpy(z[i * m + col0], q_ptr(i), u2.data());
                                    axpy(z[i * m + col1], q_ptr(i), u3.data());
                                }
                                return RitzStatus::converged;
                            }
                            return RitzStatus::continue_krylov;
                        });

                    if (!si_converged) {
                        if (sigma > 1e-8 && last_mu0 > 0.0 && (1.0 / last_mu0 - sigma) < 1e-7) {
                            want_smaller_sigma = true;
                        }
                        return false;
                    }

                    std::vector<double> v3(nodes, 0.0);
                    for (std::size_t i = 0; i < nodes; ++i) {
                        v2[rcm_perm[i]] = u2[i];
                        v3[rcm_perm[i]] = u3[i];
                    }
                    double c_v2[2]{}, corr_v2[2]{};
                    const double* const b1[1]{v1.data()};
                    const double v2_n2 = ortho_dgks(v2.data(), b1, 1, c_v2, corr_v2);
                    const double v2_n = std::sqrt(v2_n2);
                    if (!(v2_n > 1e-14) || !std::isfinite(v2_n)) return false;
                    const double inv_v2n = 1.0 / v2_n;
                    for (std::size_t i = 0; i < nodes; ++i) v2[i] *= inv_v2n;

                    const double* const b2[2]{v1.data(), v2.data()};
                    const double v3_n2 = ortho_dgks(v3.data(), b2, 2, c_v2, corr_v2);
                    const double v3_n = std::sqrt(v3_n2);
                    if (!(v3_n > 1e-14) || !std::isfinite(v3_n)) return false;
                    const double inv_v3n = 1.0 / v3_n;
                    for (std::size_t i = 0; i < nodes; ++i) v3[i] *= inv_v3n;

                    std::vector<double> lv_tmp(nodes);
                    apply_lap(v2.data(), lv_tmp.data());
                    lambda2 = dot(v2.data(), lv_tmp.data());
                    apply_lap(v3.data(), lv_tmp.data());
                    lambda3 = dot(v3.data(), lv_tmp.data());
                    return true;
                };

                bool pivot_failed = false;
                bool want_smaller = false;
                bool si_ok = run_shift_invert(1e-5, pivot_failed, want_smaller);
                if (pivot_failed) return false;
                if (si_ok && lambda2 < 1e-8) {
                    want_smaller = true;
                }
                if (want_smaller) {
                    bool dummy = false;
                    si_ok = run_shift_invert(1e-9, pivot_failed, dummy);
                }
                if (!si_ok) return false;
            }
        }

        if (!used_shift_invert) {
            const LanczosConfig cfg{std::min<std::size_t>(nodes - 1, 24), 6, 160, false, false, false};
            const bool solved = thick_restart_lanczos(
                nodes, v0, v1.data(), cfg, ortho_dgks, axpy, apply_lap,
                [&](std::size_t m, bool invariant, bool, double beta,
                    const double* d, const double* z, const std::vector<std::size_t>& perm,
                    auto q_ptr) -> RitzStatus {
                    const double res0 = invariant ? 0.0 : std::abs(beta * z[(m - 1) * m + perm[0]]);
                    const double res1 = invariant ? 0.0 : std::abs(beta * z[(m - 1) * m + perm[1]]);
                    if (!invariant &&
                        ((res0 <= 1e-6 && d[perm[0]] <= 1e-9) ||
                         (res0 <= 1e-7 && res1 <= 1e-7 && std::abs(d[perm[1]] - d[perm[0]]) <= 1e-7))) {
                        return RitzStatus::abort;
                    }
                    const bool converged = invariant ||
                        (res0 <= 1e-11 &&
                         res1 <= std::max(1e-6, 0.05 * std::max(0.0, d[perm[1]] - d[perm[0]])) &&
                         (d[perm[1]] - res1 > d[perm[0]] + res0 + 1e-6 * std::max(1.0, std::abs(d[perm[1]]))));
                    if (converged) {
                        std::fill(v2.begin(), v2.end(), 0.0);
                        const std::size_t col = perm[0];
                        for (std::size_t i = 0; i < m; ++i) {
                            axpy(z[i * m + col], q_ptr(i), v2.data());
                        }
                        lambda2 = d[perm[0]];
                        lambda3 = d[perm[1]];
                        return RitzStatus::converged;
                    }
                    return RitzStatus::continue_krylov;
                });
            if (!solved) return false;
        }
    }

    const double* const v1_basis[1]{v1.data()};
    double c0 = 0.0, c0_corr = 0.0;
    const double v2_norm2 = ortho_dgks(v2.data(), v1_basis, 1, &c0, &c0_corr);
    const double v2_norm = std::sqrt(v2_norm2);
    if (!(v2_norm > 1e-14) || !std::isfinite(v2_norm)) return false;
    const double inv_v2 = 1.0 / v2_norm;
    for (std::size_t i = 0; i < nodes; ++i) v2[i] *= inv_v2;

    std::vector<double> lv2(nodes);
    apply_lap(v2.data(), lv2.data());
    lambda2 = dot(v2.data(), lv2.data());
    double res2 = 0.0;
    for (std::size_t i = 0; i < nodes; ++i) {
        const double diff = lv2[i] - lambda2 * v2[i];
        res2 += diff * diff;
    }
    const double res = std::sqrt(res2);
    const double gap = lambda3 - lambda2;
    if (!std::isfinite(lambda2) || !std::isfinite(lambda3) || !std::isfinite(res) ||
        res > 1e-11 || !(lambda2 > 1e-15) || !(gap > 0.0) ||
        (res / lambda2) >= 1e-3 || (res / gap) >= 1e-4) {
        return false;
    }

    if (cut_out) {
        if (!eval_v2_cut(v2.data(), degrees, nodes, w_offsets, w_indices, w_weights, cuts, *cut_out, threshold)) {
            return false;
        }
    }
    if (eigenvector_out) std::copy(v2.begin(), v2.end(), eigenvector_out);
    return true;
}

} // namespace

// Sparse counterpart of eigh for large normalized Laplacians. Unlike the
// certified Fiedler fast path, retain both smallest Ritz vectors, including
// the null mode. Use the reference's v0 and never draw another random vector.
bool sparse_cut_eigenvector(std::span<const std::int32_t> offsets, std::span<const std::int32_t> rows,
    std::span<const double> values, std::span<const double> start, std::span<double> out) {
    const auto n = start.size();
    if (out.size() != n || n < 4 || !std::in_range<std::int32_t>(n) || offsets.size() != n + 1 ||
        std::cmp_not_equal(offsets.back(), rows.size()) || rows.size() != values.size() ||
        !std::is_sorted(offsets.begin(), offsets.end()) || !valid_csc(n, offsets.data(), rows.data()))
        throw std::invalid_argument("invalid RAG sparse eigensystem");
    const auto finite = [](double x) { return std::isfinite(x); };
    if (!std::all_of(values.begin(), values.end(), finite) || !std::all_of(start.begin(), start.end(), finite))
        return false;
    const auto apply = [&](const double* x, double* y) {
        std::fill_n(y, n, 0.0);
        for (std::size_t c = 0; c < n; ++c)
            for (auto k = offsets[c]; k < offsets[c + 1]; ++k) y[rows[k]] += values[k] * x[c];
    };
    const auto axpy = [&](double a, const double* x, double* y) { axpy_scalar(n, a, x, y); };
    const auto ortho = [&](double* x, const double* const* basis, std::size_t count, double* coef, double* corr) {
        // Slot zero is the optional deflation vector. Here the null mode
        // is explicitly part of the eigensystem, so it is not projected out.
        ++basis; ++coef; ++corr; --count;
        const double before = dot_scalar(n, x, x);
        if (!count) return before;
        cgs_dot4_scalar(n, x, basis, count, coef);
        double after = cgs_axpy4_scalar(n, x, basis, coef, count);
        if (after < 0.5 * before) {
            cgs_dot4_scalar(n, x, basis, count, corr);
            after = cgs_axpy4_scalar(n, x, basis, corr, count);
            for (std::size_t j = 0; j < count; ++j) coef[j] += corr[j];
        }
        return after;
    };
    constexpr double tolerance = 1e-12;
    const auto width = std::min<std::size_t>(64, n);
    const LanczosConfig cfg{width, std::min<std::size_t>(12, width - 2), 160, false, true, true};
    double lambda = 0.0;
    const bool ok = thick_restart_lanczos(n, start.data(), nullptr, cfg, ortho, axpy, apply,
        [&](std::size_t m, bool invariant, bool, double beta, const double* d, const double* z,
            const auto& perm, auto q) {
            if (std::abs(d[perm[0]]) > tolerance || (!invariant &&
                (std::abs(beta * z[(m - 1) * m + perm[0]]) > tolerance ||
                 std::abs(beta * z[(m - 1) * m + perm[1]]) > tolerance)))
                return invariant ? RitzStatus::abort : RitzStatus::continue_krylov;
            std::fill(out.begin(), out.end(), 0.0);
            for (std::size_t j = 0; j < m; ++j) axpy(z[j * m + perm[1]], q(j), out.data());
            lambda = d[perm[1]];
            return RitzStatus::converged;
        });
    if (!ok) return false;
    std::vector<double> residual(n);
    apply(out.data(), residual.data());
    axpy(-lambda, out.data(), residual.data());
    return dot_scalar(n, residual.data(), residual.data()) <= 100 * tolerance * tolerance;
}

bool build_normalized_laplacian(std::size_t nodes,
                                const std::int32_t* w_offsets,
                                const std::int32_t* w_indices,
                                const double* w_weights,
                                std::vector<double>& degrees,
                                std::vector<std::int32_t>& lap_offsets,
                                std::vector<std::int32_t>& lap_indices,
                                std::vector<double>& lap_values) {
    if (!nodes || !valid_csc(nodes, w_offsets, w_indices)) return false;
    degrees.resize(nodes);
    std::vector<double> factors(nodes);
    for (std::size_t col = 0; col < nodes; ++col) {
        const auto begin = w_offsets[col];
        const auto end = w_offsets[col + 1];
        if (begin >= end) return false;
        const auto count = static_cast<std::size_t>(end - begin);
        const double deg = slimcv::detail::pairwise_sum<double>(
            count, [&](std::size_t j) { return w_weights[begin + j]; });
        if (!(deg > 0.0) || !std::isfinite(deg)) return false;
        degrees[col] = deg;
        factors[col] = 1.0 / std::sqrt(deg);
    }
    const auto nnz = static_cast<std::size_t>(w_offsets[nodes]);
    lap_offsets.clear();
    lap_offsets.reserve(nodes + 1);
    lap_offsets.push_back(0);
    lap_indices.clear();
    lap_indices.reserve(nnz);
    lap_values.clear();
    lap_values.reserve(nnz);
    for (std::size_t col = 0; col < nodes; ++col) {
        for (auto k = w_offsets[col]; k < w_offsets[col + 1]; ++k) {
            const auto row = w_indices[k];
            const double entry = static_cast<std::size_t>(row) == col
                ? degrees[col] - w_weights[k]
                : -w_weights[k];
            const double left = entry * factors[static_cast<std::size_t>(row)];
            const double value = left * factors[col];
            if (value != 0.0) {
                lap_indices.push_back(row);
                lap_values.push_back(value);
            }
        }
        lap_offsets.push_back(static_cast<std::int32_t>(lap_values.size()));
    }
    return true;
}

bool fiedler_or_component_cut(std::size_t nodes,
                              const std::int32_t* lap_offsets,
                              const std::int32_t* lap_indices,
                              const double* lap_values,
                              const std::int32_t* w_offsets,
                              const std::int32_t* w_indices,
                              const double* w_weights,
                              const double* degrees,
                              const double* v0,
                              std::size_t cuts,
                              double thresh,
                              SpectralCut& cut) {
    if (nodes <= 2) return false;
    if (!valid_csc(nodes, lap_offsets, lap_indices) ||
        !valid_csc(nodes, w_offsets, w_indices)) {
        return false;
    }
    for (std::int32_t k = 0; k < lap_offsets[nodes]; ++k) {
        if (!std::isfinite(lap_values[k])) return false;
    }
    for (std::int32_t k = 0; k < w_offsets[nodes]; ++k) {
        if (!std::isfinite(w_weights[k])) return false;
    }
    for (std::size_t i = 0; i < nodes; ++i) {
        if (!(degrees[i] > 0.0) || !std::isfinite(degrees[i]) || !std::isfinite(v0[i])) {
            return false;
        }
    }

    // The reference requests k=m-2 eigenpairs: at m=3 that is the *first*
    // eigenvector, not the Fiedler vector. Retain the ordered fallback there.
    if (nodes == 3 && cuts && thresh > 0.0) return false;
    if (!cuts || thresh <= 0.0) {
        cut = {{}, std::numeric_limits<double>::infinity()};
        return true;
    }

    // Find strong connected components using |L_ij| > 1e-12.
    std::vector<std::size_t> comp(nodes, std::numeric_limits<std::size_t>::max());
    std::vector<std::size_t> bfs_q;
    bfs_q.reserve(nodes);
    std::size_t num_comp = 0;
    for (std::size_t seed = 0; seed < nodes; ++seed) {
        if (comp[seed] != std::numeric_limits<std::size_t>::max()) continue;
        const std::size_t cid = num_comp++;
        comp[seed] = cid;
        const std::size_t q_start = bfs_q.size();
        bfs_q.push_back(seed);
        for (std::size_t qi = q_start; qi < bfs_q.size(); ++qi) {
            const std::size_t u = bfs_q[qi];
            for (auto k = lap_offsets[u]; k < lap_offsets[u + 1]; ++k) {
                if (std::abs(lap_values[k]) <= 1e-12) continue;
                const auto v = static_cast<std::size_t>(lap_indices[k]);
                if (comp[v] == std::numeric_limits<std::size_t>::max()) {
                    comp[v] = cid;
                    bfs_q.push_back(v);
                }
            }
        }
    }

    if (num_comp == 1) {
        return fiedler_cut_impl(nodes, lap_offsets, lap_indices, lap_values,
                                w_offsets, w_indices, w_weights, degrees, v0, cuts,
                                &cut, nullptr, /*prevalidated_connected=*/true, thresh);
    }

    if (num_comp <= 48 && !(thresh > 1e-10)) {
        return false;
    }
    for (std::int32_t k = 0; k < w_offsets[nodes]; ++k) {
        if (w_weights[k] < 0.0) return false;
    }
    if (!is_symmetric_csc(nodes, lap_offsets, lap_indices, lap_values)) {
        return false;
    }

    // Reuse the BFS storage for a stable counting sort by component. This
    // gives pairwise sums in original node order without K small allocations.
    std::vector<std::size_t> starts(num_comp + 1);
    for (auto c : comp) ++starts[c];
    std::partial_sum(starts.begin(), starts.end(), starts.begin());
    for (std::size_t i = nodes; i-- > 0;) bfs_q[--starts[comp[i]]] = i;
    const auto count = [&](std::size_t c) { return starts[c + 1] - starts[c]; };
    std::vector<double> comp_vol(num_comp);
    const double total_vol = slimcv::detail::pairwise_sum<double>(
        nodes, [&](std::size_t i) { return degrees[i]; });
    if (!(total_vol > 0.0) || !std::isfinite(total_vol)) return false;

    for (std::size_t c = 0; c < num_comp; ++c) {
        comp_vol[c] = slimcv::detail::pairwise_sum<double>(
            count(c), [&](std::size_t j) { return degrees[bfs_q[starts[c] + j]]; });
        if (!(comp_vol[c] > 0.0) || !((total_vol - comp_vol[c]) > 0.0)) return false;
    }

    std::vector<double> comp_cut(num_comp, 0.0);
    for (std::size_t col = 0; col < nodes; ++col) {
        const std::size_t c = comp[col];
        for (auto k = w_offsets[col]; k < w_offsets[col + 1]; ++k) {
            const auto row = static_cast<std::size_t>(w_indices[k]);
            if (comp[row] != c) {
                comp_cut[c] += w_weights[k];
            }
        }
    }

    const double ncut_limit = std::min(thresh, 1e-10);
    double rayleigh_bound = std::numeric_limits<double>::infinity();
    for (std::size_t c = 0; c < num_comp; ++c) {
        const double rest_vol = total_vol - comp_vol[c];
        const double ncut_c = comp_cut[c] / comp_vol[c] + comp_cut[c] / rest_vol;
        if (!(ncut_c < ncut_limit)) return false;
        rayleigh_bound = std::min(rayleigh_bound, ncut_c);
    }

    if (num_comp == 2) {
        const double f0 = std::sqrt(comp_vol[1] / (comp_vol[0] * total_vol));
        const double f1 = -std::sqrt(comp_vol[0] / (comp_vol[1] * total_vol));
        std::vector<double> v2(nodes);
        for (std::size_t i = 0; i < nodes; ++i) {
            v2[i] = (comp[i] == 0 ? f0 : f1) * std::sqrt(degrees[i]);
        }
        return eval_v2_cut(v2.data(), degrees, nodes, w_offsets, w_indices, w_weights, cuts, cut, thresh);
    }

    // The normalized cut of any component is the Rayleigh quotient of
    // a component-constant vector orthogonal to sqrt(degree). It bounds
    // lambda2 from above. In a large nullspace this proves the same peel
    // decision without building or diagonalizing a dense K-by-K matrix.
    const auto peel_component = [&] {
        std::size_t peel = 0;
        for (std::size_t c = 1; c < num_comp; ++c) {
            if (count(c) < count(peel) || (count(c) == count(peel) && comp_vol[c] < comp_vol[peel]))
                peel = c;
        }
        cut.mask.resize(nodes);
        std::vector<double> other_degrees;
        other_degrees.reserve(nodes - count(peel));
        double crossing = 0.0;
        for (std::size_t i = 0; i < nodes; ++i) {
            cut.mask[i] = comp[i] != peel;
            if (cut.mask[i]) other_degrees.push_back(degrees[i]);
            for (auto k = w_offsets[i]; k < w_offsets[i + 1]; ++k)
                if ((comp[w_indices[k]] == peel) != (comp[i] == peel)) crossing += w_weights[k];
        }
        crossing *= 0.5;
        cut.cost = crossing / detail::pairwise_sum<double>(other_degrees.size(),
                       [&](std::size_t i) { return other_degrees[i]; }) + crossing / comp_vol[peel];
        return std::isfinite(cut.cost);
    };
    if (num_comp > 48 && rayleigh_bound <= 0.5e-12) return peel_component();

    std::vector<double> inv_sqrt_vol(num_comp);
    for (std::size_t c = 0; c < num_comp; ++c) inv_sqrt_vol[c] = 1.0 / std::sqrt(comp_vol[c]);
    std::vector<double> phi(nodes);
    for (std::size_t i = 0; i < nodes; ++i) phi[i] = std::sqrt(degrees[i]) * inv_sqrt_vol[comp[i]];
    std::vector<double> y2(num_comp);
    if (num_comp <= 48) {
        std::vector<double> h_k(num_comp * num_comp, 0.0);
        for (std::size_t col = 0; col < nodes; ++col) {
            for (auto k = lap_offsets[col]; k < lap_offsets[col + 1]; ++k) {
                const auto row = static_cast<std::size_t>(lap_indices[k]);
                h_k[comp[row] * num_comp + comp[col]] += phi[row] * lap_values[k] * phi[col];
            }
        }
        for (std::size_t a = 0; a < num_comp; ++a) {
            for (std::size_t b = a + 1; b < num_comp; ++b) {
                const double sym = 0.5 * (h_k[a * num_comp + b] + h_k[b * num_comp + a]);
                h_k[a * num_comp + b] = h_k[b * num_comp + a] = sym;
            }
        }
        std::vector<double> d(num_comp), e(num_comp);
        if (!symmetric_tridiag_ql(num_comp, h_k.data(), d.data(), e.data()) ||
            !std::all_of(d.begin(), d.end(), [](double x) { return std::isfinite(x); })) return false;
        const auto perm = sort_perm_by_values(num_comp, d.data());
        if (d[perm[1]] <= 1e-12) return peel_component();
        for (std::size_t c = 0; c < num_comp; ++c) y2[c] = h_k[c * num_comp + perm[1]];
    } else {
        // Off-diagonals of Q' L Q are just the inter-component weights
        // normalized by the two component volumes. Assemble only nonzeros.
        std::vector<std::int32_t> offsets{0}, indices;
        std::vector<double> values, start(num_comp), sums(num_comp);
        std::vector<std::size_t> stamp(num_comp, num_comp), touched;
        double scale = 0.0;
        for (std::size_t c = 0; c < num_comp; ++c)
            scale = std::max(scale, comp_cut[c] / comp_vol[c]);
        offsets.reserve(num_comp + 1);
        for (std::size_t c = 0; c < num_comp; ++c) {
            touched.clear();
            touched.push_back(c);
            for (auto j = starts[c]; j < starts[c + 1]; ++j) {
                const auto u = bfs_q[j];
                start[c] += phi[u] * v0[u];
                for (auto k = w_offsets[u]; k < w_offsets[u + 1]; ++k) {
                    const auto d = comp[w_indices[k]];
                    if (d == c || !w_weights[k]) continue;
                    if (stamp[d] != c) { stamp[d] = c; sums[d] = 0.0; touched.push_back(d); }
                    sums[d] += w_weights[k];
                }
            }
            std::sort(touched.begin(), touched.end());
            if (touched.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) - indices.size())
                return false;
            for (auto d : touched) {
                indices.push_back(static_cast<std::int32_t>(d));
                values.push_back((c == d ? comp_cut[c] / comp_vol[c]
                    : -sums[d] * inv_sqrt_vol[c] * inv_sqrt_vol[d]) / scale);
            }
            offsets.push_back(static_cast<std::int32_t>(indices.size()));
        }
        if (!fiedler_cut_impl(num_comp, offsets.data(), indices.data(), values.data(),
                             nullptr, nullptr, nullptr, comp_vol.data(), start.data(), cuts,
                             nullptr, y2.data(), /*prevalidated_connected=*/true)) return false;
        double rq = 0.0;
        for (std::size_t c = 0; c < num_comp; ++c)
            for (auto k = offsets[c]; k < offsets[c + 1]; ++k)
                rq += y2[c] * values[k] * y2[indices[k]];
        if (rq * scale <= 1e-12) return peel_component();
    }
    std::vector<double> v2(nodes);
    for (std::size_t i = 0; i < nodes; ++i) v2[i] = y2[comp[i]] * phi[i];
    return eval_v2_cut(v2.data(), degrees, nodes, w_offsets, w_indices, w_weights, cuts, cut, thresh);
}

bool fiedler_vector(std::size_t nodes,
                    const std::int32_t* lap_offsets, const std::int32_t* lap_indices,
                    const double* lap_values,
                    const std::int32_t* w_offsets, const std::int32_t* w_indices,
                    const double* w_weights,
                    const double* degrees, const double* v0, std::size_t cuts,
                    double* eigenvector) {
    return fiedler_cut_impl(nodes, lap_offsets, lap_indices, lap_values,
                            w_offsets, w_indices, w_weights, degrees, v0, cuts,
                            nullptr, eigenvector);
}

bool fiedler_cut(std::size_t nodes,
                 const std::int32_t* lap_offsets, const std::int32_t* lap_indices,
                 const double* lap_values,
                 const std::int32_t* w_offsets, const std::int32_t* w_indices,
                 const double* w_weights,
                 const double* degrees, const double* v0, std::size_t cuts,
                 SpectralCut& cut) {
    return fiedler_cut_impl(nodes, lap_offsets, lap_indices, lap_values,
                            w_offsets, w_indices, w_weights, degrees, v0, cuts,
                            &cut, nullptr);
}

#define SLIMCV_INSTANTIATE_VALUES(LabelT, ValueT) \
    template std::vector<RegionColor> region_colors(const LabelT*, const ValueT*, std::size_t, std::size_t); \
    template void write_boundary_values(const LabelT*, const ValueT*, const std::vector<std::size_t>&, \
                                         int, std::array<std::size_t, 2>, void*, void*, ValueT*, bool);

#define SLIMCV_INSTANTIATE_EXACT(LabelT, ValueT) \
    template bool boundary_exact(const LabelT*, const ValueT*, const std::vector<std::size_t>&, \
                                 int, std::vector<BoundaryEdge>&);

#define SLIMCV_INSTANTIATE_LABEL(LabelT) \
    template std::vector<Edge> adjacency(const LabelT*, const std::vector<std::size_t>&, int); \
    template std::array<std::size_t, 2> boundary_sample_counts(const LabelT*, \
                                                             const std::vector<std::size_t>&, int); \
    template BoundaryExtract extract_boundary_values(const LabelT*, const std::vector<std::size_t>&, int); \
    template BoundaryCsrLayout boundary_csr_counts(const LabelT*, const std::vector<std::size_t>&, int); \
    template BoundaryCsrExtracted boundary_csr_extract(const LabelT*, const std::vector<std::size_t>&, int); \
    template void fill_boundary_csr(const LabelT*, const void*, const std::vector<std::size_t>&, int, \
                                    BoundaryCsrLayout&, std::size_t, bool, void*, void*); \
    template BoundaryCsrStrips extract_boundary_csr_strips(const LabelT*, const std::vector<std::size_t>&, \
                                                           int, std::size_t); \
    SLIMCV_INSTANTIATE_VALUES(LabelT, std::uint8_t) \
    SLIMCV_INSTANTIATE_VALUES(LabelT, float) \
    SLIMCV_INSTANTIATE_VALUES(LabelT, double) \
    SLIMCV_INSTANTIATE_EXACT(LabelT, float) \
    SLIMCV_INSTANTIATE_EXACT(LabelT, double)
SLIMCV_INSTANTIATE_LABEL(std::uint8_t)
SLIMCV_INSTANTIATE_LABEL(std::int16_t)
SLIMCV_INSTANTIATE_LABEL(std::uint16_t)
SLIMCV_INSTANTIATE_LABEL(std::int32_t)
SLIMCV_INSTANTIATE_LABEL(std::int64_t)
#undef SLIMCV_INSTANTIATE_LABEL
#undef SLIMCV_INSTANTIATE_EXACT
#undef SLIMCV_INSTANTIATE_VALUES

std::vector<Edge> adjacency(const Label* labels, const std::vector<std::size_t>& shape,
                            int connectivity) {
    return adjacency<Label>(labels, shape, connectivity);
}

std::vector<RegionColor> region_colors(const Label* labels, const double* rgb,
                                       std::size_t size, std::size_t label_count) {
    return region_colors<Label, double>(labels, rgb, size, label_count);
}

SpectralCut spectral_cut(const double* eigenvector, const double* degrees, std::size_t nodes,
                         const std::int32_t* columns, const std::int32_t* rows,
                         const double* weights, std::size_t cuts) {
    return spectral_cut(eigenvector, degrees, nodes, columns, rows, weights, cuts, false);
}

} // namespace slimcv::graph_rag
