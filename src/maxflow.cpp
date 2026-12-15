#include "slimcv/maxflow.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace slimcv::maxflow {

namespace {

inline void validate_cap(double c, const char* what) {
    if (std::isnan(c) || c < 0.0) {
        throw std::invalid_argument(what);
    }
}

inline void validate_terminal_pair(double cs, double ct) {
    if (std::isnan(cs) || cs < 0.0 || std::isnan(ct) || ct < 0.0) {
        throw std::invalid_argument("Terminal capacities must be non-negative and non-NaN");
    }
    if (std::isinf(cs) && std::isinf(ct)) {
        throw std::invalid_argument("Node cannot have infinite capacity to both source and sink");
    }
}

inline double compute_eps(double max_cap) noexcept {
    // Scale-aware tolerance to avoid floating-point roundoff loops while preserving small capacities.
    return max_cap > 0.0 ? max_cap * 1e-14 : 0.0;
}

// ============================================================================
// Sparse CSR Residual Graph & Solvers (BK and Highest-Label Preflow Push)
// ============================================================================

struct Arc {
    std::uint32_t to = 0;
    std::uint32_t rev = 0;
    double cap = 0.0;
};

struct SparseResidualGraph {
    std::size_t n_nodes = 0;
    std::vector<std::uint32_t> head; // size n_nodes + 1
    std::vector<Arc> arcs;
    std::vector<double> tr_cap;
    double base_flow = 0.0;
    double max_cap = 0.0;
};

SparseResidualGraph build_sparse_graph_edgelist(
    std::size_t n_nodes,
    const double* t_source,
    const double* t_sink,
    std::size_t n_edges,
    const std::int64_t* edge_u,
    const std::int64_t* edge_v,
    const double* edge_cap_uv,
    const double* edge_cap_vu) {
    SparseResidualGraph g;
    g.n_nodes = n_nodes;
    if (n_nodes == 0) {
        if (n_edges > 0) {
            throw std::invalid_argument("Edge list non-empty for zero-node graph");
        }
        g.head.assign(1, 0);
        return g;
    }
    if (!t_source || !t_sink) {
        throw std::invalid_argument("t_source and t_sink must be non-null when n_nodes > 0");
    }
    if (n_edges > 0 && (!edge_u || !edge_v || !edge_cap_uv)) {
        throw std::invalid_argument("edge_u, edge_v, and edge_cap_uv must be non-null when n_edges > 0");
    }
    if (n_nodes > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max()) - 4) {
        throw std::overflow_error("Graph node count exceeds 32-bit index limit");
    }

    g.tr_cap.resize(n_nodes);
    for (std::size_t i = 0; i < n_nodes; ++i) {
        const double cs = t_source[i];
        const double ct = t_sink[i];
        validate_terminal_pair(cs, ct);
        const double mn = std::min(cs, ct);
        g.base_flow += mn;
        if (std::isinf(cs)) {
            g.tr_cap[i] = cs;
        } else if (std::isinf(ct)) {
            g.tr_cap[i] = -ct;
        } else {
            g.tr_cap[i] = cs - ct;
            if (cs > g.max_cap) g.max_cap = cs;
            if (ct > g.max_cap) g.max_cap = ct;
        }
    }

    std::vector<std::uint32_t> deg(n_nodes, 0);
    for (std::size_t e = 0; e < n_edges; ++e) {
        const std::int64_t u = edge_u[e];
        const std::int64_t v = edge_v[e];
        if (u < 0 || v < 0 || static_cast<std::size_t>(u) >= n_nodes || static_cast<std::size_t>(v) >= n_nodes) {
            throw std::out_of_range("Graph edge endpoint out of range");
        }
        const double cuv = edge_cap_uv[e];
        validate_cap(cuv, "Edge capacity must be non-negative and non-NaN");
        const double cvu = edge_cap_vu ? edge_cap_vu[e] : 0.0;
        validate_cap(cvu, "Reverse edge capacity must be non-negative and non-NaN");
        if (std::isfinite(cuv) && cuv > g.max_cap) g.max_cap = cuv;
        if (std::isfinite(cvu) && cvu > g.max_cap) g.max_cap = cvu;
        if (u != v) {
            deg[static_cast<std::size_t>(u)]++;
            deg[static_cast<std::size_t>(v)]++;
        }
    }

    g.head.resize(n_nodes + 1, 0);
    for (std::size_t i = 0; i < n_nodes; ++i) {
        g.head[i + 1] = g.head[i] + deg[i];
    }
    g.arcs.resize(g.head[n_nodes]);
    std::vector<std::uint32_t> write_pos = g.head;

    // FORMAL_PIN_START:MAXFLOW_GRAPH
    for (std::size_t e = 0; e < n_edges; ++e) {
        const auto u = static_cast<std::uint32_t>(edge_u[e]);
        const auto v = static_cast<std::uint32_t>(edge_v[e]);
        if (u == v) continue;
        const double cuv = edge_cap_uv[e];
        const double cvu = edge_cap_vu ? edge_cap_vu[e] : 0.0;
        const std::uint32_t pos_u = write_pos[u]++;
        const std::uint32_t pos_v = write_pos[v]++;
        g.arcs[pos_u] = Arc{v, pos_v, cuv};
        g.arcs[pos_v] = Arc{u, pos_u, cvu};
    }
    // FORMAL_PIN_END:MAXFLOW_GRAPH

    return g;
}

SparseResidualGraph build_sparse_graph_csr(
    std::size_t n_nodes,
    const double* t_source,
    const double* t_sink,
    std::span<const std::int64_t> indptr,
    std::span<const std::int64_t> indices,
    std::span<const double> cap_uv) {
    if (indptr.size() != n_nodes + 1) {
        throw std::invalid_argument("CSR indptr length must equal n_nodes + 1");
    }
    if (indices.size() != cap_uv.size()) {
        throw std::invalid_argument("CSR indices and cap_uv must have equal length");
    }
    if (n_nodes == 0) {
        if (!indices.empty()) {
            throw std::invalid_argument("CSR indices must be empty when n_nodes == 0");
        }
        SparseResidualGraph empty;
        empty.head.assign(1, 0);
        return empty;
    }
    if (!t_source || !t_sink) {
        throw std::invalid_argument("t_source and t_sink must be non-null when n_nodes > 0");
    }
    if (indptr[0] != 0 || static_cast<std::size_t>(indptr[n_nodes]) != indices.size()) {
        throw std::invalid_argument("Invalid CSR indptr bounds");
    }

    SparseResidualGraph g;
    g.n_nodes = n_nodes;
    g.tr_cap.resize(n_nodes);
    for (std::size_t i = 0; i < n_nodes; ++i) {
        const double cs = t_source[i];
        const double ct = t_sink[i];
        validate_terminal_pair(cs, ct);
        const double mn = std::min(cs, ct);
        g.base_flow += mn;
        if (std::isinf(cs)) {
            g.tr_cap[i] = cs;
        } else if (std::isinf(ct)) {
            g.tr_cap[i] = -ct;
        } else {
            g.tr_cap[i] = cs - ct;
            if (cs > g.max_cap) g.max_cap = cs;
            if (ct > g.max_cap) g.max_cap = ct;
        }
    }

    std::vector<std::uint32_t> deg(n_nodes, 0);
    for (std::size_t u = 0; u < n_nodes; ++u) {
        if (indptr[u + 1] < indptr[u]) {
            throw std::invalid_argument("CSR indptr must be non-decreasing");
        }
        for (std::int64_t k = indptr[u]; k < indptr[u + 1]; ++k) {
            const std::int64_t v = indices[static_cast<std::size_t>(k)];
            if (v < 0 || static_cast<std::size_t>(v) >= n_nodes) {
                throw std::out_of_range("CSR edge target out of range");
            }
            const double c = cap_uv[static_cast<std::size_t>(k)];
            validate_cap(c, "CSR edge capacity must be non-negative and non-NaN");
            if (std::isfinite(c) && c > g.max_cap) g.max_cap = c;
            if (static_cast<std::size_t>(v) != u) {
                deg[u]++;
                deg[static_cast<std::size_t>(v)]++;
            }
        }
    }

    g.head.resize(n_nodes + 1, 0);
    for (std::size_t i = 0; i < n_nodes; ++i) {
        g.head[i + 1] = g.head[i] + deg[i];
    }
    g.arcs.resize(g.head[n_nodes]);
    std::vector<std::uint32_t> write_pos = g.head;

    for (std::size_t u = 0; u < n_nodes; ++u) {
        for (std::int64_t k = indptr[u]; k < indptr[u + 1]; ++k) {
            const auto v = static_cast<std::uint32_t>(indices[static_cast<std::size_t>(k)]);
            if (v == u) continue;
            const double c = cap_uv[static_cast<std::size_t>(k)];
            const std::uint32_t pos_u = write_pos[u]++;
            const std::uint32_t pos_v = write_pos[v]++;
            g.arcs[pos_u] = Arc{v, pos_v, c};
            g.arcs[pos_v] = Arc{static_cast<std::uint32_t>(u), pos_u, 0.0};
        }
    }

    return g;
}

MaxFlowResult solve_bk_sparse(SparseResidualGraph& g) {
    const std::size_t n = g.n_nodes;
    MaxFlowResult res;
    res.flow = g.base_flow;
    if (n == 0) return res;

    const double eps = compute_eps(g.max_cap);
    enum Tree : std::uint8_t { kFree = 0, kSource = 1, kSink = 2 };
    static constexpr std::int64_t kNoParent = -1;
    static constexpr std::int64_t kTermParent = -2;
    static constexpr std::int64_t kOrphanParent = -3;

    std::vector<std::uint8_t> tree(n, kFree);
    // Stores arc index in g.arcs pointing FROM node x TO its parent, or negative sentinel.
    std::vector<std::int64_t> parent_arc(n, kNoParent);
    std::vector<std::uint64_t> timestamp(n, 0);
    std::vector<std::uint32_t> dist(n, 0);

    std::vector<std::uint32_t> active_q;
    active_q.reserve(n);
    std::size_t active_head = 0;
    std::vector<std::uint8_t> in_active(n, 0);

    std::vector<std::uint32_t> orphan_q;
    std::size_t orphan_head = 0;

    auto mark_active = [&](std::uint32_t u) {
        if (!in_active[u]) {
            in_active[u] = 1;
            active_q.push_back(u);
        }
    };

    for (std::size_t i = 0; i < n; ++i) {
        if (g.tr_cap[i] > eps) {
            tree[i] = kSource;
            parent_arc[i] = kTermParent;
            dist[i] = 1;
            mark_active(static_cast<std::uint32_t>(i));
        } else if (g.tr_cap[i] < -eps) {
            tree[i] = kSink;
            parent_arc[i] = kTermParent;
            dist[i] = 1;
            mark_active(static_cast<std::uint32_t>(i));
        } else {
            g.tr_cap[i] = 0.0;
        }
    }

    std::uint64_t cur_time = 0;

    auto augment = [&](std::uint32_t s_node, std::uint32_t t_node, std::uint32_t bridge_arc) {
        double bottleneck = g.arcs[bridge_arc].cap;
        std::uint32_t cur = s_node;
        while (parent_arc[cur] >= 0) {
            const auto a_to_p = static_cast<std::uint32_t>(parent_arc[cur]);
            const auto p_to_cur = g.arcs[a_to_p].rev;
            bottleneck = std::min(bottleneck, g.arcs[p_to_cur].cap);
            cur = g.arcs[a_to_p].to;
        }
        bottleneck = std::min(bottleneck, g.tr_cap[cur]);

        cur = t_node;
        while (parent_arc[cur] >= 0) {
            const auto a_to_p = static_cast<std::uint32_t>(parent_arc[cur]);
            bottleneck = std::min(bottleneck, g.arcs[a_to_p].cap);
            cur = g.arcs[a_to_p].to;
        }
        bottleneck = std::min(bottleneck, -g.tr_cap[cur]);

        if (!(bottleneck > eps)) {
            return;
        }

        res.flow += bottleneck;

        // FORMAL_PIN_START:MAXFLOW_AUGMENT
        // Push along bridge s_node -> t_node
        {
            const std::uint32_t rev = g.arcs[bridge_arc].rev;
            g.arcs[bridge_arc].cap -= bottleneck;
            if (g.arcs[bridge_arc].cap <= eps) g.arcs[bridge_arc].cap = 0.0;
            g.arcs[rev].cap += bottleneck;
        }

        // Trace source branch
        cur = s_node;
        while (parent_arc[cur] >= 0) {
            const auto a_to_p = static_cast<std::uint32_t>(parent_arc[cur]);
            const auto p_to_cur = g.arcs[a_to_p].rev;
            const std::uint32_t p = g.arcs[a_to_p].to;
            g.arcs[p_to_cur].cap -= bottleneck;
            g.arcs[a_to_p].cap += bottleneck;
            if (g.arcs[p_to_cur].cap <= eps) {
                g.arcs[p_to_cur].cap = 0.0;
                parent_arc[cur] = kOrphanParent;
                orphan_q.push_back(cur);
            }
            cur = p;
        }
        g.tr_cap[cur] -= bottleneck;
        if (g.tr_cap[cur] <= eps) {
            g.tr_cap[cur] = 0.0;
            parent_arc[cur] = kOrphanParent;
            orphan_q.push_back(cur);
        }

        // Trace sink branch
        cur = t_node;
        while (parent_arc[cur] >= 0) {
            const auto a_to_p = static_cast<std::uint32_t>(parent_arc[cur]);
            const auto p_to_cur = g.arcs[a_to_p].rev;
            const std::uint32_t p = g.arcs[a_to_p].to;
            g.arcs[a_to_p].cap -= bottleneck;
            g.arcs[p_to_cur].cap += bottleneck;
            if (g.arcs[a_to_p].cap <= eps) {
                g.arcs[a_to_p].cap = 0.0;
                parent_arc[cur] = kOrphanParent;
                orphan_q.push_back(cur);
            }
            cur = p;
        }
        g.tr_cap[cur] += bottleneck;
        if (-g.tr_cap[cur] <= eps) {
            g.tr_cap[cur] = 0.0;
            parent_arc[cur] = kOrphanParent;
            orphan_q.push_back(cur);
        }
        // FORMAL_PIN_END:MAXFLOW_AUGMENT
    };

    std::vector<std::uint32_t> path_stack;

    auto adopt = [&]() {
        ++cur_time;
        while (orphan_head < orphan_q.size()) {
            const std::uint32_t u = orphan_q[orphan_head++];
            const std::uint8_t t = tree[u];
            if (t == kFree) continue;

            std::int64_t best_arc = kNoParent;
            std::uint32_t best_dist = std::numeric_limits<std::uint32_t>::max();

            for (std::uint32_t a = g.head[u]; a < g.head[u + 1]; ++a) {
                const std::uint32_t q = g.arcs[a].to;
                if (tree[q] != t) continue;
                const double cap = (t == kSource) ? g.arcs[g.arcs[a].rev].cap : g.arcs[a].cap;
                if (!(cap > eps)) continue;

                // Verify q leads to a terminal root
                path_stack.clear();
                std::uint32_t x = q;
                bool valid = false;
                std::uint32_t base_d = 0;
                while (true) {
                    if (timestamp[x] == cur_time) {
                        valid = true;
                        base_d = dist[x];
                        break;
                    }
                    const std::int64_t pa = parent_arc[x];
                    if (pa == kTermParent) {
                        valid = true;
                        base_d = 1;
                        timestamp[x] = cur_time;
                        dist[x] = 1;
                        break;
                    }
                    if (pa < 0) {
                        valid = false;
                        break;
                    }
                    path_stack.push_back(x);
                    x = g.arcs[static_cast<std::uint32_t>(pa)].to;
                }
                if (!valid) continue;

                std::uint32_t d = base_d;
                for (std::size_t idx = path_stack.size(); idx-- > 0;) {
                    const std::uint32_t w = path_stack[idx];
                    ++d;
                    timestamp[w] = cur_time;
                    dist[w] = d;
                }
                const std::uint32_t cand_dist = base_d + static_cast<std::uint32_t>(path_stack.size());
                if (cand_dist < best_dist) {
                    best_dist = cand_dist;
                    best_arc = static_cast<std::int64_t>(a);
                }
            }

            if (best_arc >= 0) {
                parent_arc[u] = best_arc;
                timestamp[u] = cur_time;
                dist[u] = best_dist + 1;
            } else {
                for (std::uint32_t a = g.head[u]; a < g.head[u + 1]; ++a) {
                    const std::uint32_t q = g.arcs[a].to;
                    if (tree[q] == t) {
                        const double cap = (t == kSource) ? g.arcs[g.arcs[a].rev].cap : g.arcs[a].cap;
                        if (cap > eps) {
                            mark_active(q);
                        }
                        const std::int64_t pa = parent_arc[q];
                        if (pa >= 0 && g.arcs[static_cast<std::uint32_t>(pa)].to == u) {
                            parent_arc[q] = kOrphanParent;
                            orphan_q.push_back(q);
                        }
                    } else if (tree[q] != kFree) {
                        // Opposite tree neighbor may still have residual capacity to/from u now that u is FREE
                        const double cap = (tree[q] == kSource) ? g.arcs[g.arcs[a].rev].cap : g.arcs[a].cap;
                        if (cap > eps) {
                            mark_active(q);
                        }
                    }
                }
                tree[u] = kFree;
                parent_arc[u] = kNoParent;
            }
        }
        orphan_q.clear();
        orphan_head = 0;
    };

    while (active_head < active_q.size()) {
        const std::uint32_t u = active_q[active_head++];
        in_active[u] = 0;
        const std::uint8_t tu = tree[u];
        if (tu == kFree) continue;

        if (active_head > 65536 && active_head * 2 > active_q.size()) {
            active_q.erase(active_q.begin(), active_q.begin() + static_cast<std::ptrdiff_t>(active_head));
            active_head = 0;
        }

        for (std::uint32_t a = g.head[u]; a < g.head[u + 1]; ++a) {
            const std::uint32_t v = g.arcs[a].to;
            const std::uint32_t bridge_arc = (tu == kSource) ? a : g.arcs[a].rev;
            if (!(g.arcs[bridge_arc].cap > eps)) continue;

            if (tree[v] == kFree) {
                tree[v] = tu;
                parent_arc[v] = static_cast<std::int64_t>(g.arcs[a].rev);
                timestamp[v] = timestamp[u];
                dist[v] = dist[u] + 1;
                mark_active(v);
            } else if (tree[v] != tu) {
                // Re-activate u so it finishes scanning remaining neighbors after augmentation.
                in_active[u] = 1;
                --active_head;
                if (tu == kSource) {
                    augment(u, v, a);
                } else {
                    augment(v, u, g.arcs[a].rev);
                }
                adopt();
                break;
            }
        }
    }

    res.labels.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        res.labels[i] = (tree[i] == kSource) ? 0 : 1;
    }
    return res;
}

MaxFlowResult solve_push_relabel_sparse(const SparseResidualGraph& g_in) {
    const std::size_t n = g_in.n_nodes;
    MaxFlowResult res;
    res.flow = g_in.base_flow;
    if (n == 0) return res;

    // Build augmented graph with explicit S = n, T = n + 1
    const std::size_t N = n + 2;
    const auto S = static_cast<std::uint32_t>(n);
    const auto T = static_cast<std::uint32_t>(n + 1);
    const double eps = compute_eps(g_in.max_cap);

    std::vector<std::uint32_t> deg(N, 0);
    for (std::size_t u = 0; u < n; ++u) {
        deg[u] = g_in.head[u + 1] - g_in.head[u];
        if (g_in.tr_cap[u] > eps) {
            deg[u]++;
            deg[S]++;
        } else if (g_in.tr_cap[u] < -eps) {
            deg[u]++;
            deg[T]++;
        }
    }

    std::vector<std::uint32_t> head(N + 1, 0);
    for (std::size_t i = 0; i < N; ++i) {
        head[i + 1] = head[i] + deg[i];
    }
    std::vector<Arc> arcs(head[N]);
    std::vector<std::uint32_t> cur_write = head;

    // Copy internal arcs and remap their rev offsets
    std::vector<std::uint32_t> arc_remap(g_in.arcs.size());
    for (std::size_t u = 0; u < n; ++u) {
        for (std::uint32_t a = g_in.head[u]; a < g_in.head[u + 1]; ++a) {
            const std::uint32_t pos = cur_write[u]++;
            arc_remap[a] = pos;
            arcs[pos] = g_in.arcs[a];
        }
    }
    for (std::size_t u = 0; u < n; ++u) {
        for (std::uint32_t a = g_in.head[u]; a < g_in.head[u + 1]; ++a) {
            arcs[arc_remap[a]].rev = arc_remap[g_in.arcs[a].rev];
        }
    }

    std::vector<double> excess(N, 0.0);
    for (std::size_t u = 0; u < n; ++u) {
        if (g_in.tr_cap[u] > eps) {
            // Saturate S -> u immediately as initial preflow
            const std::uint32_t pos_s = cur_write[S]++;
            const std::uint32_t pos_u = cur_write[u]++;
            arcs[pos_s] = Arc{static_cast<std::uint32_t>(u), pos_u, 0.0};
            arcs[pos_u] = Arc{S, pos_s, g_in.tr_cap[u]};
            excess[u] = g_in.tr_cap[u];
        } else if (g_in.tr_cap[u] < -eps) {
            const std::uint32_t pos_u = cur_write[u]++;
            const std::uint32_t pos_t = cur_write[T]++;
            arcs[pos_u] = Arc{T, pos_t, -g_in.tr_cap[u]};
            arcs[pos_t] = Arc{static_cast<std::uint32_t>(u), pos_u, 0.0};
        }
    }

    const std::size_t max_h = n + 1; // valid heights for nodes reaching T are 1..n
    std::vector<std::size_t> height(N, max_h);
    std::vector<std::size_t> count(max_h + 1, 0);
    std::vector<std::uint32_t> cur_arc = head;
    std::vector<std::vector<std::uint32_t>> buckets(max_h);
    std::vector<std::uint8_t> in_bucket(n, 0);
    std::vector<std::uint32_t> bfs_q;
    bfs_q.reserve(n);
    std::size_t highest = 0;

    auto global_relabel = [&]() {
        std::fill(height.begin(), height.end(), max_h);
        std::fill(count.begin(), count.end(), std::size_t{0});
        std::fill(in_bucket.begin(), in_bucket.end(), std::uint8_t{0});
        for (auto& b : buckets) b.clear();
        cur_arc = head;
        highest = 0;

        height[T] = 0;
        height[S] = n + 2;
        bfs_q.clear();
        bfs_q.push_back(T);
        std::size_t q_head = 0;
        while (q_head < bfs_q.size()) {
            const std::uint32_t v = bfs_q[q_head++];
            const std::size_t nh = height[v] + 1;
            if (nh >= max_h) continue;
            for (std::uint32_t a = head[v]; a < head[v + 1]; ++a) {
                const std::uint32_t w = arcs[a].to;
                if (w < n && height[w] == max_h && arcs[arcs[a].rev].cap > eps) {
                    height[w] = nh;
                    count[nh]++;
                    bfs_q.push_back(w);
                    if (excess[w] > eps) {
                        buckets[nh].push_back(w);
                        in_bucket[w] = 1;
                        if (nh > highest) highest = nh;
                    }
                }
            }
        }
    };

    global_relabel();

    std::size_t relabel_count = 0;
    const std::size_t relabel_threshold = 2 * n + 1;

    while (highest > 0) {
        if (buckets[highest].empty()) {
            --highest;
            continue;
        }
        const std::uint32_t u = buckets[highest].back();
        buckets[highest].pop_back();
        in_bucket[u] = 0;

        if (height[u] >= max_h || !(excess[u] > eps)) {
            continue;
        }

        while (excess[u] > eps && height[u] < max_h) {
            if (cur_arc[u] < head[u + 1]) {
                const std::uint32_t a = cur_arc[u];
                const std::uint32_t v = arcs[a].to;
                if (arcs[a].cap > eps && height[u] == height[v] + 1) {
                    const double d = std::min(excess[u], arcs[a].cap);
                    arcs[a].cap -= d;
                    if (arcs[a].cap <= eps) arcs[a].cap = 0.0;
                    arcs[arcs[a].rev].cap += d;
                    excess[u] -= d;
                    if (excess[u] <= eps) excess[u] = 0.0;
                    excess[v] += d;
                    if (v < n && height[v] < max_h && !in_bucket[v] && excess[v] > eps) {
                        buckets[height[v]].push_back(v);
                        in_bucket[v] = 1;
                    }
                } else {
                    cur_arc[u]++;
                }
            } else {
                const std::size_t old_h = height[u];
                std::size_t min_nh = max_h;
                for (std::uint32_t a = head[u]; a < head[u + 1]; ++a) {
                    if (arcs[a].cap > eps) {
                        const std::size_t vh = height[arcs[a].to] + 1;
                        if (vh < min_nh) min_nh = vh;
                    }
                }
                count[old_h]--;
                cur_arc[u] = head[u];
                ++relabel_count;

                if (count[old_h] == 0) {
                    // Gap relabeling: all nodes with height > old_h cannot reach T
                    height[u] = max_h;
                    for (std::size_t w = 0; w < n; ++w) {
                        if (height[w] > old_h && height[w] < max_h) {
                            count[height[w]]--;
                            height[w] = max_h;
                        }
                    }
                    highest = std::min(highest, old_h - 1);
                    break;
                } else if (min_nh < max_h) {
                    height[u] = min_nh;
                    count[min_nh]++;
                    if (min_nh > highest) highest = min_nh;
                } else {
                    height[u] = max_h;
                    break;
                }
            }
        }

        if (relabel_count >= relabel_threshold) {
            relabel_count = 0;
            global_relabel();
        }
    }

    res.flow = g_in.base_flow + excess[T];

    // Recover min-cut via backward BFS from T in residual graph (S-side cannot reach T)
    res.labels.assign(n, 0); // 0 = source, 1 = sink
    bfs_q.clear();
    std::vector<std::uint8_t> visited(N, 0);
    visited[T] = 1;
    bfs_q.push_back(T);
    std::size_t q_head = 0;
    while (q_head < bfs_q.size()) {
        const std::uint32_t v = bfs_q[q_head++];
        for (std::uint32_t a = head[v]; a < head[v + 1]; ++a) {
            const std::uint32_t w = arcs[a].to;
            if (w < n && !visited[w] && arcs[arcs[a].rev].cap > eps) {
                visited[w] = 1;
                res.labels[w] = 1;
                bfs_q.push_back(w);
            }
        }
    }

    return res;
}

} // namespace

// ============================================================================
// GridGraph2D Implementation (BK 2004 + Kohli-Torr Dynamic Tree Reuse)
// ============================================================================

GridGraph2D::GridGraph2D(std::size_t height, std::size_t width, bool eight_connected)
    : height_(height),
      width_(width),
      eight_connected_(eight_connected),
      num_dirs_(eight_connected ? 8 : 4) {
    if (height > 0 && width > std::numeric_limits<std::size_t>::max() / height) {
        throw std::overflow_error("GridGraph2D size overflows size_t");
    }
    num_nodes_ = height * width;
    if (num_nodes_ > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max()) - 2) {
        throw std::overflow_error("GridGraph2D node count exceeds 32-bit index limit");
    }

    init_directions();
    edge_caps_.assign(num_nodes_ * num_dirs_, 0.0);
    tr_cap_.assign(num_nodes_, 0.0);
    s_cap_.assign(num_nodes_, 0.0);
    t_cap_.assign(num_nodes_, 0.0);
    tree_.assign(num_nodes_, kFree);
    parent_.assign(num_nodes_, kNoParent);
    timestamp_.assign(num_nodes_, 0);
    dist_.assign(num_nodes_, 0);
    changed_.assign(num_nodes_, 0);
    in_active_.assign(num_nodes_, 0);
    active_queue_.reserve(num_nodes_);
}

void GridGraph2D::init_directions() {
    const auto w = static_cast<std::ptrdiff_t>(width_);
    dir_offset_[0] = 1;      rev_dir_[0] = 1; // right <-> left
    dir_offset_[1] = -1;     rev_dir_[1] = 0;
    dir_offset_[2] = w;      rev_dir_[2] = 3; // down <-> up
    dir_offset_[3] = -w;     rev_dir_[3] = 2;
    dir_offset_[4] = w + 1;  rev_dir_[4] = 5; // down-right <-> up-left
    dir_offset_[5] = -w - 1; rev_dir_[5] = 4;
    dir_offset_[6] = w - 1;  rev_dir_[6] = 7; // down-left <-> up-right
    dir_offset_[7] = -w + 1; rev_dir_[7] = 6;
}

bool GridGraph2D::has_neighbor(std::size_t idx, std::size_t dir) const noexcept {
    const std::size_t r = idx / width_;
    const std::size_t c = idx % width_;
    switch (dir) {
        case 0: return c + 1 < width_;
        case 1: return c > 0;
        case 2: return r + 1 < height_;
        case 3: return r > 0;
        case 4: return (r + 1 < height_) && (c + 1 < width_);
        case 5: return (r > 0) && (c > 0);
        case 6: return (r + 1 < height_) && (c > 0);
        case 7: return (r > 0) && (c + 1 < width_);
        default: return false;
    }
}

void GridGraph2D::mark_active(std::uint32_t u) {
    if (!in_active_[u]) {
        in_active_[u] = 1;
        active_queue_.push_back(u);
    }
}

void GridGraph2D::reset() {
    std::fill(edge_caps_.begin(), edge_caps_.end(), 0.0);
    std::fill(tr_cap_.begin(), tr_cap_.end(), 0.0);
    std::fill(s_cap_.begin(), s_cap_.end(), 0.0);
    std::fill(t_cap_.begin(), t_cap_.end(), 0.0);
    std::fill(tree_.begin(), tree_.end(), kFree);
    std::fill(parent_.begin(), parent_.end(), kNoParent);
    std::fill(timestamp_.begin(), timestamp_.end(), std::uint64_t{0});
    std::fill(dist_.begin(), dist_.end(), std::uint32_t{0});
    std::fill(changed_.begin(), changed_.end(), std::uint8_t{0});
    std::fill(in_active_.begin(), in_active_.end(), std::uint8_t{0});
    active_queue_.clear();
    active_head_ = 0;
    orphan_queue_.clear();
    orphan_head_ = 0;
    flow_ = 0.0;
    time_ = 0;
    solved_once_ = false;
    max_cap_ = 0.0;
}

void GridGraph2D::add_tweights(std::size_t idx, double cap_source, double cap_sink) {
    if (idx >= num_nodes_) {
        throw std::out_of_range("GridGraph2D node index out of range");
    }
    validate_terminal_pair(cap_source, cap_sink);
    if (!std::isfinite(cap_source) || !std::isfinite(cap_sink)) {
        throw std::invalid_argument("GridGraph2D terminal capacities must be finite");
    }

    s_cap_[idx] += cap_source;
    t_cap_[idx] += cap_sink;
    if (s_cap_[idx] > max_cap_) max_cap_ = s_cap_[idx];
    if (t_cap_[idx] > max_cap_) max_cap_ = t_cap_[idx];

    double cs = cap_source;
    double ct = cap_sink;
    const double delta = tr_cap_[idx];
    if (delta > 0.0) {
        cs += delta;
    } else {
        ct -= delta;
    }
    flow_ += std::min(cs, ct);
    tr_cap_[idx] = cs - ct;
    changed_[idx] = 1;
}

void GridGraph2D::add_tweights(std::size_t row, std::size_t col, double cap_source, double cap_sink) {
    if (row >= height_ || col >= width_) {
        throw std::out_of_range("GridGraph2D coordinates out of range");
    }
    add_tweights(row * width_ + col, cap_source, cap_sink);
}

void GridGraph2D::set_tweights(std::size_t idx, double cap_source, double cap_sink) {
    if (idx >= num_nodes_) {
        throw std::out_of_range("GridGraph2D node index out of range");
    }
    validate_terminal_pair(cap_source, cap_sink);
    if (!std::isfinite(cap_source) || !std::isfinite(cap_sink)) {
        throw std::invalid_argument("GridGraph2D terminal capacities must be finite");
    }

    // Kohli-Torr (2007) exact dynamic t_cap difference update (handles negative deltas).
    const double d = tr_cap_[idx];
    const double r_sp = (d > 0.0 ? d : 0.0) + (cap_source - s_cap_[idx]);
    const double r_pt = (d < 0.0 ? -d : 0.0) + (cap_sink - t_cap_[idx]);
    flow_ += std::min(r_sp, r_pt);
    tr_cap_[idx] = r_sp - r_pt;
    s_cap_[idx] = cap_source;
    t_cap_[idx] = cap_sink;
    if (cap_source > max_cap_) max_cap_ = cap_source;
    if (cap_sink > max_cap_) max_cap_ = cap_sink;
    changed_[idx] = 1;
}

void GridGraph2D::set_tweights(std::size_t row, std::size_t col, double cap_source, double cap_sink) {
    if (row >= height_ || col >= width_) {
        throw std::out_of_range("GridGraph2D coordinates out of range");
    }
    set_tweights(row * width_ + col, cap_source, cap_sink);
}

void GridGraph2D::add_edge(std::size_t u, std::size_t v, double cap_uv, double cap_vu) {
    if (u >= num_nodes_ || v >= num_nodes_) {
        throw std::out_of_range("GridGraph2D edge endpoint out of range");
    }
    validate_cap(cap_uv, "Grid edge capacity must be non-negative and non-NaN");
    validate_cap(cap_vu, "Grid edge capacity must be non-negative and non-NaN");
    if (!std::isfinite(cap_uv) || !std::isfinite(cap_vu)) {
        throw std::invalid_argument("Grid edge capacity must be finite");
    }
    const std::ptrdiff_t diff = static_cast<std::ptrdiff_t>(v) - static_cast<std::ptrdiff_t>(u);
    for (std::size_t d = 0; d < num_dirs_; ++d) {
        if (dir_offset_[d] == diff && has_neighbor(u, d)) {
            edge_caps_[u * num_dirs_ + d] += cap_uv;
            edge_caps_[v * num_dirs_ + rev_dir_[d]] += cap_vu;
            if (edge_caps_[u * num_dirs_ + d] > max_cap_) max_cap_ = edge_caps_[u * num_dirs_ + d];
            if (edge_caps_[v * num_dirs_ + rev_dir_[d]] > max_cap_) max_cap_ = edge_caps_[v * num_dirs_ + rev_dir_[d]];
            if (solved_once_) {
                changed_[u] = 1;
                changed_[v] = 1;
            }
            return;
        }
    }
    throw std::invalid_argument("GridGraph2D::add_edge endpoints are not adjacent in grid connectivity");
}

void GridGraph2D::set_grid_edges(
    const double* right_caps, bool right_compact,
    const double* down_caps, bool down_compact,
    const double* diag1_caps, bool diag1_compact,
    const double* diag2_caps, bool diag2_compact) {
    if (num_nodes_ == 0) return;

    if (right_caps && width_ > 1) {
        const std::size_t stride = right_compact ? (width_ - 1) : width_;
        for (std::size_t r = 0; r < height_; ++r) {
            for (std::size_t c = 0; c + 1 < width_; ++c) {
                const double w = right_caps[r * stride + c];
                validate_cap(w, "right_caps must be non-negative and non-NaN");
                if (w > 0.0) {
                    const std::size_t u = r * width_ + c;
                    const std::size_t v = u + 1;
                    edge_caps_[u * num_dirs_ + 0] = w;
                    edge_caps_[v * num_dirs_ + 1] = w;
                    if (std::isfinite(w) && w > max_cap_) max_cap_ = w;
                }
            }
        }
    }

    if (down_caps && height_ > 1) {
        for (std::size_t r = 0; r + 1 < height_; ++r) {
            for (std::size_t c = 0; c < width_; ++c) {
                const double w = down_caps[r * width_ + c];
                validate_cap(w, "down_caps must be non-negative and non-NaN");
                if (w > 0.0) {
                    const std::size_t u = r * width_ + c;
                    const std::size_t v = u + width_;
                    edge_caps_[u * num_dirs_ + 2] = w;
                    edge_caps_[v * num_dirs_ + 3] = w;
                    if (std::isfinite(w) && w > max_cap_) max_cap_ = w;
                }
            }
        }
    }
    (void)down_compact; // both (H, W) and (H-1, W) have row stride W

    if (eight_connected_ && height_ > 1 && width_ > 1) {
        if (diag1_caps) {
            const std::size_t stride = diag1_compact ? (width_ - 1) : width_;
            for (std::size_t r = 0; r + 1 < height_; ++r) {
                for (std::size_t c = 0; c + 1 < width_; ++c) {
                    const double w = diag1_caps[r * stride + c];
                    validate_cap(w, "diag1_caps must be non-negative and non-NaN");
                    if (w > 0.0) {
                        const std::size_t u = r * width_ + c;
                        const std::size_t v = u + width_ + 1;
                        edge_caps_[u * num_dirs_ + 4] = w;
                        edge_caps_[v * num_dirs_ + 5] = w;
                        if (std::isfinite(w) && w > max_cap_) max_cap_ = w;
                    }
                }
            }
        }

        if (diag2_caps) {
            if (diag2_compact) {
                // Compact (H-1, W-1): cell (r, c) connects (r, c+1) <-> (r+1, c)
                const std::size_t stride = width_ - 1;
                for (std::size_t r = 0; r + 1 < height_; ++r) {
                    for (std::size_t c = 0; c + 1 < width_; ++c) {
                        const double w = diag2_caps[r * stride + c];
                        validate_cap(w, "diag2_caps must be non-negative and non-NaN");
                        if (w > 0.0) {
                            const std::size_t u = r * width_ + (c + 1);
                            const std::size_t v = (r + 1) * width_ + c;
                            edge_caps_[u * num_dirs_ + 6] = w;
                            edge_caps_[v * num_dirs_ + 7] = w;
                            if (std::isfinite(w) && w > max_cap_) max_cap_ = w;
                        }
                    }
                }
            } else {
                // Full (H, W): entry [r, c] connects (r, c) <-> (r+1, c-1) for c >= 1
                for (std::size_t r = 0; r + 1 < height_; ++r) {
                    for (std::size_t c = 1; c < width_; ++c) {
                        const double w = diag2_caps[r * width_ + c];
                        validate_cap(w, "diag2_caps must be non-negative and non-NaN");
                        if (w > 0.0) {
                            const std::size_t u = r * width_ + c;
                            const std::size_t v = (r + 1) * width_ + (c - 1);
                            edge_caps_[u * num_dirs_ + 6] = w;
                            edge_caps_[v * num_dirs_ + 7] = w;
                            if (std::isfinite(w) && w > max_cap_) max_cap_ = w;
                        }
                    }
                }
            }
        }
    }
}

void GridGraph2D::init_fresh() {
    std::fill(tree_.begin(), tree_.end(), kFree);
    std::fill(parent_.begin(), parent_.end(), kNoParent);
    std::fill(timestamp_.begin(), timestamp_.end(), std::uint64_t{0});
    std::fill(dist_.begin(), dist_.end(), std::uint32_t{0});
    std::fill(in_active_.begin(), in_active_.end(), std::uint8_t{0});
    active_queue_.clear();
    active_head_ = 0;
    orphan_queue_.clear();
    orphan_head_ = 0;
    time_ = 0;

    const double eps = compute_eps(max_cap_);
    for (std::size_t i = 0; i < num_nodes_; ++i) {
        changed_[i] = 0;
        if (tr_cap_[i] > eps) {
            tree_[i] = kSource;
            parent_[i] = kTerminalParent;
            dist_[i] = 1;
            mark_active(static_cast<std::uint32_t>(i));
        } else if (tr_cap_[i] < -eps) {
            tree_[i] = kSink;
            parent_[i] = kTerminalParent;
            dist_[i] = 1;
            mark_active(static_cast<std::uint32_t>(i));
        } else {
            tr_cap_[i] = 0.0;
        }
    }
}

void GridGraph2D::init_reuse() {
    std::fill(in_active_.begin(), in_active_.end(), std::uint8_t{0});
    active_queue_.clear();
    active_head_ = 0;
    orphan_queue_.clear();
    orphan_head_ = 0;

    const double eps = compute_eps(max_cap_);

    auto detach_children = [&](std::uint32_t u, std::uint8_t old_tree) {
        for (std::size_t d = 0; d < num_dirs_; ++d) {
            if (!has_neighbor(u, d)) continue;
            const auto v = static_cast<std::uint32_t>(static_cast<std::ptrdiff_t>(u) + dir_offset_[d]);
            if (tree_[v] == old_tree && parent_[v] == static_cast<std::int8_t>(rev_dir_[d])) {
                parent_[v] = kOrphanParent;
                orphan_queue_.push_back(v);
            }
        }
    };

    for (std::size_t i = 0; i < num_nodes_; ++i) {
        if (!changed_[i]) continue;
        changed_[i] = 0;
        const auto u = static_cast<std::uint32_t>(i);
        const double tr = tr_cap_[i];

        if (tr > eps) {
            if (tree_[i] == kFree) {
                tree_[i] = kSource;
                parent_[i] = kTerminalParent;
                timestamp_[i] = time_;
                dist_[i] = 1;
                mark_active(u);
            } else if (tree_[i] == kSink) {
                detach_children(u, kSink);
                tree_[i] = kSource;
                parent_[i] = kTerminalParent;
                timestamp_[i] = time_;
                dist_[i] = 1;
                mark_active(u);
            } else {
                // Already in SOURCE; if it was an orphan or lost parent, re-attach to TERMINAL.
                if (parent_[i] != kTerminalParent) {
                    parent_[i] = kTerminalParent;
                    timestamp_[i] = time_;
                    dist_[i] = 1;
                }
                mark_active(u);
            }
        } else if (tr < -eps) {
            if (tree_[i] == kFree) {
                tree_[i] = kSink;
                parent_[i] = kTerminalParent;
                timestamp_[i] = time_;
                dist_[i] = 1;
                mark_active(u);
            } else if (tree_[i] == kSource) {
                detach_children(u, kSource);
                tree_[i] = kSink;
                parent_[i] = kTerminalParent;
                timestamp_[i] = time_;
                dist_[i] = 1;
                mark_active(u);
            } else {
                if (parent_[i] != kTerminalParent) {
                    parent_[i] = kTerminalParent;
                    timestamp_[i] = time_;
                    dist_[i] = 1;
                }
                mark_active(u);
            }
        } else {
            tr_cap_[i] = 0.0;
            if (tree_[i] != kFree && parent_[i] == kTerminalParent) {
                parent_[i] = kOrphanParent;
                orphan_queue_.push_back(u);
            }
        }
    }

    if (!orphan_queue_.empty()) {
        adopt(eps);
    }
}

void GridGraph2D::augment(std::uint32_t s_node, std::uint32_t t_node, std::size_t dir_st, double eps) {
    double bottleneck = edge_caps_[s_node * num_dirs_ + dir_st];

    std::uint32_t cur = s_node;
    while (parent_[cur] >= 0) {
        const auto d_to_p = static_cast<std::size_t>(parent_[cur]);
        const auto p = static_cast<std::uint32_t>(static_cast<std::ptrdiff_t>(cur) + dir_offset_[d_to_p]);
        bottleneck = std::min(bottleneck, edge_caps_[p * num_dirs_ + rev_dir_[d_to_p]]);
        cur = p;
    }
    bottleneck = std::min(bottleneck, tr_cap_[cur]);

    cur = t_node;
    while (parent_[cur] >= 0) {
        const auto d_to_p = static_cast<std::size_t>(parent_[cur]);
        const auto p = static_cast<std::uint32_t>(static_cast<std::ptrdiff_t>(cur) + dir_offset_[d_to_p]);
        bottleneck = std::min(bottleneck, edge_caps_[cur * num_dirs_ + d_to_p]);
        cur = p;
    }
    bottleneck = std::min(bottleneck, -tr_cap_[cur]);

    if (!(bottleneck > eps)) {
        return;
    }

    flow_ += bottleneck;

    // Push along bridge s_node -> t_node
    {
        const std::size_t fwd = s_node * num_dirs_ + dir_st;
        const std::size_t rev = t_node * num_dirs_ + rev_dir_[dir_st];
        edge_caps_[fwd] -= bottleneck;
        if (edge_caps_[fwd] <= eps) edge_caps_[fwd] = 0.0;
        edge_caps_[rev] += bottleneck;
    }

    // Source branch
    cur = s_node;
    while (parent_[cur] >= 0) {
        const auto d_to_p = static_cast<std::size_t>(parent_[cur]);
        const auto p = static_cast<std::uint32_t>(static_cast<std::ptrdiff_t>(cur) + dir_offset_[d_to_p]);
        const std::size_t fwd = p * num_dirs_ + rev_dir_[d_to_p];
        const std::size_t rev = cur * num_dirs_ + d_to_p;
        edge_caps_[fwd] -= bottleneck;
        edge_caps_[rev] += bottleneck;
        if (edge_caps_[fwd] <= eps) {
            edge_caps_[fwd] = 0.0;
            parent_[cur] = kOrphanParent;
            orphan_queue_.push_back(cur);
        }
        cur = p;
    }
    tr_cap_[cur] -= bottleneck;
    if (tr_cap_[cur] <= eps) {
        tr_cap_[cur] = 0.0;
        parent_[cur] = kOrphanParent;
        orphan_queue_.push_back(cur);
    }

    // Sink branch
    cur = t_node;
    while (parent_[cur] >= 0) {
        const auto d_to_p = static_cast<std::size_t>(parent_[cur]);
        const auto p = static_cast<std::uint32_t>(static_cast<std::ptrdiff_t>(cur) + dir_offset_[d_to_p]);
        const std::size_t fwd = cur * num_dirs_ + d_to_p;
        const std::size_t rev = p * num_dirs_ + rev_dir_[d_to_p];
        edge_caps_[fwd] -= bottleneck;
        edge_caps_[rev] += bottleneck;
        if (edge_caps_[fwd] <= eps) {
            edge_caps_[fwd] = 0.0;
            parent_[cur] = kOrphanParent;
            orphan_queue_.push_back(cur);
        }
        cur = p;
    }
    tr_cap_[cur] += bottleneck;
    if (-tr_cap_[cur] <= eps) {
        tr_cap_[cur] = 0.0;
        parent_[cur] = kOrphanParent;
        orphan_queue_.push_back(cur);
    }
}

void GridGraph2D::adopt(double eps) {
    ++time_;
    std::vector<std::uint32_t> path_stack;

    while (orphan_head_ < orphan_queue_.size()) {
        const std::uint32_t u = orphan_queue_[orphan_head_++];
        const std::uint8_t t = tree_[u];
        if (t == kFree || parent_[u] == kTerminalParent) continue;

        std::int8_t best_dir = kNoParent;
        std::uint32_t best_dist = std::numeric_limits<std::uint32_t>::max();

        for (std::size_t d = 0; d < num_dirs_; ++d) {
            if (!has_neighbor(u, d)) continue;
            const auto q = static_cast<std::uint32_t>(static_cast<std::ptrdiff_t>(u) + dir_offset_[d]);
            if (tree_[q] != t) continue;

            const double cap = (t == kSource)
                ? edge_caps_[q * num_dirs_ + rev_dir_[d]]
                : edge_caps_[u * num_dirs_ + d];
            if (!(cap > eps)) continue;

            path_stack.clear();
            std::uint32_t x = q;
            bool valid = false;
            std::uint32_t base_d = 0;
            while (true) {
                if (timestamp_[x] == time_) {
                    valid = true;
                    base_d = dist_[x];
                    break;
                }
                const std::int8_t px = parent_[x];
                if (px == kTerminalParent) {
                    valid = true;
                    base_d = 1;
                    timestamp_[x] = time_;
                    dist_[x] = 1;
                    break;
                }
                if (px < 0) {
                    valid = false;
                    break;
                }
                path_stack.push_back(x);
                x = static_cast<std::uint32_t>(static_cast<std::ptrdiff_t>(x) + dir_offset_[static_cast<std::size_t>(px)]);
            }
            if (!valid) continue;

            std::uint32_t cur_d = base_d;
            for (std::size_t k = path_stack.size(); k-- > 0;) {
                const std::uint32_t w = path_stack[k];
                ++cur_d;
                timestamp_[w] = time_;
                dist_[w] = cur_d;
            }
            const std::uint32_t cand_dist = base_d + static_cast<std::uint32_t>(path_stack.size());
            if (cand_dist < best_dist) {
                best_dist = cand_dist;
                best_dir = static_cast<std::int8_t>(d);
            }
        }

        if (best_dir >= 0) {
            parent_[u] = best_dir;
            timestamp_[u] = time_;
            dist_[u] = best_dist + 1;
        } else {
            for (std::size_t d = 0; d < num_dirs_; ++d) {
                if (!has_neighbor(u, d)) continue;
                const auto q = static_cast<std::uint32_t>(static_cast<std::ptrdiff_t>(u) + dir_offset_[d]);
                if (tree_[q] == t) {
                    const double cap = (t == kSource)
                        ? edge_caps_[q * num_dirs_ + rev_dir_[d]]
                        : edge_caps_[u * num_dirs_ + d];
                    if (cap > eps) {
                        mark_active(q);
                    }
                    if (parent_[q] == static_cast<std::int8_t>(rev_dir_[d])) {
                        parent_[q] = kOrphanParent;
                        orphan_queue_.push_back(q);
                    }
                } else if (tree_[q] != kFree) {
                    const double cap = (tree_[q] == kSource)
                        ? edge_caps_[q * num_dirs_ + rev_dir_[d]]
                        : edge_caps_[u * num_dirs_ + d];
                    if (cap > eps) {
                        mark_active(q);
                    }
                }
            }
            tree_[u] = kFree;
            parent_[u] = kNoParent;
        }
    }

    orphan_queue_.clear();
    orphan_head_ = 0;
}

double GridGraph2D::solve(bool reuse_trees) {
    if (num_nodes_ == 0) {
        solved_once_ = true;
        return 0.0;
    }

    if (reuse_trees && solved_once_) {
        init_reuse();
    } else {
        init_fresh();
    }

    const double eps = compute_eps(max_cap_);
    while (active_head_ < active_queue_.size()) {
        const std::uint32_t u = active_queue_[active_head_++];
        in_active_[u] = 0;
        const std::uint8_t tu = tree_[u];
        if (tu == kFree) continue;

        if (active_head_ > 65536 && active_head_ * 2 > active_queue_.size()) {
            active_queue_.erase(
                active_queue_.begin(),
                active_queue_.begin() + static_cast<std::ptrdiff_t>(active_head_));
            active_head_ = 0;
        }

        for (std::size_t d = 0; d < num_dirs_; ++d) {
            if (!has_neighbor(u, d)) continue;
            const auto v = static_cast<std::uint32_t>(static_cast<std::ptrdiff_t>(u) + dir_offset_[d]);
            const double cap = (tu == kSource)
                ? edge_caps_[u * num_dirs_ + d]
                : edge_caps_[v * num_dirs_ + rev_dir_[d]];
            if (!(cap > eps)) continue;

            if (tree_[v] == kFree) {
                tree_[v] = tu;
                parent_[v] = static_cast<std::int8_t>(rev_dir_[d]);
                timestamp_[v] = timestamp_[u];
                dist_[v] = dist_[u] + 1;
                mark_active(v);
            } else if (tree_[v] != tu) {
                in_active_[u] = 1;
                --active_head_;
                if (tu == kSource) {
                    augment(u, v, d, eps);
                } else {
                    augment(v, u, rev_dir_[d], eps);
                }
                adopt(eps);
                break;
            }
        }
    }

    solved_once_ = true;
    return flow_;
}

std::uint8_t GridGraph2D::label(std::size_t idx) const {
    if (idx >= num_nodes_) {
        throw std::out_of_range("GridGraph2D node index out of range");
    }
    return (tree_[idx] == kSource) ? 0 : 1;
}

MaxFlowResult GridGraph2D::result() const {
    MaxFlowResult res;
    res.flow = flow_;
    res.labels.resize(num_nodes_);
    for (std::size_t i = 0; i < num_nodes_; ++i) {
        res.labels[i] = (tree_[i] == kSource) ? 0 : 1;
    }
    return res;
}

// ============================================================================
// Public Convenience Functions
// ============================================================================

MaxFlowResult maxflow_grid_2d(
    std::size_t height,
    std::size_t width,
    const double* source_caps,
    const double* sink_caps,
    const double* right_caps,
    const double* down_caps,
    const double* diag1_caps,
    const double* diag2_caps,
    bool right_compact,
    bool down_compact,
    bool diag1_compact,
    bool diag2_compact) {
    if (height == 0 || width == 0) {
        return {};
    }
    if (!source_caps || !sink_caps) {
        throw std::invalid_argument("source_caps and sink_caps must be non-null");
    }
    const bool eight = (diag1_caps != nullptr || diag2_caps != nullptr);
    GridGraph2D graph(height, width, eight);
    const std::size_t n = height * width;
    for (std::size_t i = 0; i < n; ++i) {
        graph.add_tweights(i, source_caps[i], sink_caps[i]);
    }
    graph.set_grid_edges(
        right_caps, right_compact,
        down_caps, down_compact,
        diag1_caps, diag1_compact,
        diag2_caps, diag2_compact);
    graph.solve(false);
    return graph.result();
}

MaxFlowResult maxflow_grid_3d(
    std::size_t depth,
    std::size_t height,
    std::size_t width,
    const double* source_caps,
    const double* sink_caps,
    const double* dz_caps,
    const double* dy_caps,
    const double* dx_caps,
    bool dz_compact,
    bool dy_compact,
    bool dx_compact) {
    if (depth == 0 || height == 0 || width == 0) {
        return {};
    }
    if (!source_caps || !sink_caps) {
        throw std::invalid_argument("source_caps and sink_caps must be non-null");
    }
    const std::size_t hw = height * width;
    const std::size_t n = depth * hw;

    // Build edge list for 6-connected 3D grid
    std::size_t n_edges = 0;
    if (dz_caps && depth > 1) n_edges += (depth - 1) * hw;
    if (dy_caps && height > 1) n_edges += depth * (height - 1) * width;
    if (dx_caps && width > 1) n_edges += depth * height * (width - 1);

    std::vector<std::int64_t> eu;
    std::vector<std::int64_t> ev;
    std::vector<double> cap;
    eu.reserve(n_edges);
    ev.reserve(n_edges);
    cap.reserve(n_edges);

    (void)dz_compact; // both (D,H,W) and (D-1,H,W) have identical slice stride H*W
    if (dz_caps && depth > 1) {
        for (std::size_t z = 0; z + 1 < depth; ++z) {
            for (std::size_t idx = 0; idx < hw; ++idx) {
                const std::size_t u = z * hw + idx;
                const double w = dz_caps[u];
                validate_cap(w, "dz_caps must be non-negative and non-NaN");
                if (w > 0.0) {
                    eu.push_back(static_cast<std::int64_t>(u));
                    ev.push_back(static_cast<std::int64_t>(u + hw));
                    cap.push_back(w);
                }
            }
        }
    }
    if (dy_caps && height > 1) {
        const std::size_t slice_stride = dy_compact ? (height - 1) * width : hw;
        for (std::size_t z = 0; z < depth; ++z) {
            for (std::size_t y = 0; y + 1 < height; ++y) {
                for (std::size_t x = 0; x < width; ++x) {
                    const double w = dy_caps[z * slice_stride + y * width + x];
                    validate_cap(w, "dy_caps must be non-negative and non-NaN");
                    if (w > 0.0) {
                        const std::size_t u = z * hw + y * width + x;
                        eu.push_back(static_cast<std::int64_t>(u));
                        ev.push_back(static_cast<std::int64_t>(u + width));
                        cap.push_back(w);
                    }
                }
            }
        }
    }
    if (dx_caps && width > 1) {
        const std::size_t row_stride = dx_compact ? (width - 1) : width;
        for (std::size_t z = 0; z < depth; ++z) {
            for (std::size_t y = 0; y < height; ++y) {
                for (std::size_t x = 0; x + 1 < width; ++x) {
                    const double w = dx_caps[(z * height + y) * row_stride + x];
                    validate_cap(w, "dx_caps must be non-negative and non-NaN");
                    if (w > 0.0) {
                        const std::size_t u = z * hw + y * width + x;
                        eu.push_back(static_cast<std::int64_t>(u));
                        ev.push_back(static_cast<std::int64_t>(u + 1));
                        cap.push_back(w);
                    }
                }
            }
        }
    }

    return maxflow_bk(n, source_caps, sink_caps, eu.size(), eu.data(), ev.data(), cap.data(), cap.data());
}

MaxFlowResult maxflow_bk(
    std::size_t n_nodes,
    const double* t_source,
    const double* t_sink,
    std::size_t n_edges,
    const std::int64_t* edge_u,
    const std::int64_t* edge_v,
    const double* edge_cap_uv,
    const double* edge_cap_vu) {
    auto g = build_sparse_graph_edgelist(
        n_nodes, t_source, t_sink, n_edges, edge_u, edge_v, edge_cap_uv, edge_cap_vu);
    return solve_bk_sparse(g);
}

MaxFlowResult maxflow_push_relabel(
    std::size_t n_nodes,
    const double* t_source,
    const double* t_sink,
    std::size_t n_edges,
    const std::int64_t* edge_u,
    const std::int64_t* edge_v,
    const double* edge_cap_uv,
    const double* edge_cap_vu) {
    const auto g = build_sparse_graph_edgelist(
        n_nodes, t_source, t_sink, n_edges, edge_u, edge_v, edge_cap_uv, edge_cap_vu);
    return solve_push_relabel_sparse(g);
}

MaxFlowResult maxflow_graph(
    std::size_t n_nodes,
    const double* t_source,
    const double* t_sink,
    std::size_t n_edges,
    const std::int64_t* edge_u,
    const std::int64_t* edge_v,
    const double* edge_cap_uv,
    const double* edge_cap_vu,
    MaxFlowMethod method) {
    if (method == MaxFlowMethod::bk) {
        return maxflow_bk(n_nodes, t_source, t_sink, n_edges, edge_u, edge_v, edge_cap_uv, edge_cap_vu);
    }
    return maxflow_push_relabel(n_nodes, t_source, t_sink, n_edges, edge_u, edge_v, edge_cap_uv, edge_cap_vu);
}

MaxFlowResult maxflow_bk_csr(
    std::size_t n_nodes,
    const double* t_source,
    const double* t_sink,
    std::span<const std::int64_t> indptr,
    std::span<const std::int64_t> indices,
    std::span<const double> cap_uv) {
    auto g = build_sparse_graph_csr(n_nodes, t_source, t_sink, indptr, indices, cap_uv);
    return solve_bk_sparse(g);
}

MaxFlowResult maxflow_push_relabel_csr(
    std::size_t n_nodes,
    const double* t_source,
    const double* t_sink,
    std::span<const std::int64_t> indptr,
    std::span<const std::int64_t> indices,
    std::span<const double> cap_uv) {
    const auto g = build_sparse_graph_csr(n_nodes, t_source, t_sink, indptr, indices, cap_uv);
    return solve_push_relabel_sparse(g);
}

} // namespace slimcv::maxflow
