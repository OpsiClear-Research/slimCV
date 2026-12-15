#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace slimcv::maxflow {

struct MaxFlowResult {
    double flow = 0.0;
    std::vector<std::uint8_t> labels; // 0 = source, 1 = sink
};

enum class MaxFlowMethod {
    bk,
    push_relabel
};

/// 2D 4-connected or 8-connected regular grid max-flow / min-cut solver
/// implementing Boykov-Kolmogorov (2004) augmenting paths with active queue,
/// timestamp-assisted orphan adoption, and dynamic tree reuse (t_cap
/// difference initialization for negative capacity deltas across iterations).
class GridGraph2D {
public:
    GridGraph2D(std::size_t height, std::size_t width, bool eight_connected = false);

    std::size_t height() const noexcept { return height_; }
    std::size_t width() const noexcept { return width_; }
    std::size_t num_nodes() const noexcept { return num_nodes_; }
    bool eight_connected() const noexcept { return eight_connected_; }

    /// Accumulate terminal capacities (S -> u: cap_source, u -> T: cap_sink).
    void add_tweights(std::size_t idx, double cap_source, double cap_sink);
    void add_tweights(std::size_t row, std::size_t col, double cap_source, double cap_sink);

    /// Dynamically replace terminal capacities (S -> u, u -> T) while preserving
    /// residual flow and tree structure (supports negative capacity deltas).
    void set_tweights(std::size_t idx, double cap_source, double cap_sink);
    void set_tweights(std::size_t row, std::size_t col, double cap_source, double cap_sink);

    /// Add directed capacities between adjacent grid pixels u and v.
    void add_edge(std::size_t u, std::size_t v, double cap_uv, double cap_vu);

    /// Bulk-set symmetric right, down, and optional diagonal edge capacities.
    /// Full layout: (H * W); compact layouts: (H*(W-1), (H-1)*W, (H-1)*(W-1)).
    void set_grid_edges(
        const double* right_caps, bool right_compact,
        const double* down_caps, bool down_compact,
        const double* diag1_caps = nullptr, bool diag1_compact = false,
        const double* diag2_caps = nullptr, bool diag2_compact = false);

    /// Solve max-flow / min-cut. If reuse_trees is true, reuses residual graph
    /// and search trees from the previous solve() call.
    double solve(bool reuse_trees = false);

    double flow() const noexcept { return flow_; }
    std::uint8_t label(std::size_t idx) const;
    MaxFlowResult result() const;

    void reset();

private:
    enum TreeState : std::uint8_t {
        kFree = 0,
        kSource = 1,
        kSink = 2
    };

    static constexpr std::int8_t kNoParent = -1;
    static constexpr std::int8_t kTerminalParent = -2;
    static constexpr std::int8_t kOrphanParent = -3;

    std::size_t height_ = 0;
    std::size_t width_ = 0;
    std::size_t num_nodes_ = 0;
    bool eight_connected_ = false;
    std::size_t num_dirs_ = 4;

    double flow_ = 0.0;
    std::uint64_t time_ = 0;
    bool solved_once_ = false;
    double max_cap_ = 0.0;

    // 4-conn: 0: right (+1), 1: left (-1), 2: down (+W), 3: up (-W)
    // 8-conn: 4: down-right (+W+1), 5: up-left (-W-1), 6: down-left (+W-1), 7: up-right (-W+1)
    std::ptrdiff_t dir_offset_[8]{};
    std::uint8_t rev_dir_[8]{};

    std::vector<double> edge_caps_;
    std::vector<double> tr_cap_;
    std::vector<double> s_cap_;
    std::vector<double> t_cap_;

    std::vector<std::uint8_t> tree_;
    std::vector<std::int8_t> parent_;
    std::vector<std::uint64_t> timestamp_;
    std::vector<std::uint32_t> dist_;
    std::vector<std::uint8_t> changed_;

    std::vector<std::uint32_t> active_queue_;
    std::size_t active_head_ = 0;
    std::vector<std::uint8_t> in_active_;

    std::vector<std::uint32_t> orphan_queue_;
    std::size_t orphan_head_ = 0;

    void init_directions();
    bool has_neighbor(std::size_t idx, std::size_t dir) const noexcept;
    void mark_active(std::uint32_t u);
    void init_fresh();
    void init_reuse();
    void augment(std::uint32_t u, std::uint32_t v, std::size_t dir_uv, double eps);
    void adopt(double eps);
};

/// 2D 4-connected or 8-connected regular grid max-flow / min-cut.
MaxFlowResult maxflow_grid_2d(
    std::size_t height,
    std::size_t width,
    const double* source_caps,
    const double* sink_caps,
    const double* right_caps,
    const double* down_caps,
    const double* diag1_caps = nullptr,
    const double* diag2_caps = nullptr,
    bool right_compact = false,
    bool down_compact = false,
    bool diag1_compact = false,
    bool diag2_compact = false);

/// 3D 6-connected regular grid max-flow / min-cut on shape (depth, height, width).
MaxFlowResult maxflow_grid_3d(
    std::size_t depth,
    std::size_t height,
    std::size_t width,
    const double* source_caps,
    const double* sink_caps,
    const double* dz_caps,
    const double* dy_caps,
    const double* dx_caps,
    bool dz_compact = false,
    bool dy_compact = false,
    bool dx_compact = false);

/// Boykov-Kolmogorov max-flow / min-cut on a general directed weighted graph (edge list).
MaxFlowResult maxflow_bk(
    std::size_t n_nodes,
    const double* t_source,
    const double* t_sink,
    std::size_t n_edges,
    const std::int64_t* edge_u,
    const std::int64_t* edge_v,
    const double* edge_cap_uv,
    const double* edge_cap_vu = nullptr);

/// Highest-Label Preflow Push (with global relabeling + gap relabeling)
/// on a general directed weighted graph (edge list).
MaxFlowResult maxflow_push_relabel(
    std::size_t n_nodes,
    const double* t_source,
    const double* t_sink,
    std::size_t n_edges,
    const std::int64_t* edge_u,
    const std::int64_t* edge_v,
    const double* edge_cap_uv,
    const double* edge_cap_vu = nullptr);

/// Unified general directed weighted graph max-flow / min-cut dispatch.
MaxFlowResult maxflow_graph(
    std::size_t n_nodes,
    const double* t_source,
    const double* t_sink,
    std::size_t n_edges,
    const std::int64_t* edge_u,
    const std::int64_t* edge_v,
    const double* edge_cap_uv,
    const double* edge_cap_vu = nullptr,
    MaxFlowMethod method = MaxFlowMethod::bk);

/// Boykov-Kolmogorov max-flow / min-cut on a sparse directed graph in CSR format.
MaxFlowResult maxflow_bk_csr(
    std::size_t n_nodes,
    const double* t_source,
    const double* t_sink,
    std::span<const std::int64_t> indptr,
    std::span<const std::int64_t> indices,
    std::span<const double> cap_uv);

/// Highest-Label Preflow Push on a sparse directed graph in CSR format.
MaxFlowResult maxflow_push_relabel_csr(
    std::size_t n_nodes,
    const double* t_source,
    const double* t_sink,
    std::span<const std::int64_t> indptr,
    std::span<const std::int64_t> indices,
    std::span<const double> cap_uv);

} // namespace slimcv::maxflow
