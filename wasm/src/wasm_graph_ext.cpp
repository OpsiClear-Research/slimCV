#include "wasm_ndarray.hpp"
#include "slimcv/eikonal.hpp"
#include "slimcv/maxflow.hpp"

#include <emscripten/bind.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace slimcv::wasm::graph_ext {

struct GraphMaxFlowExtResult {
    double flow = 0.0;
    WasmArray mask;
};

namespace {

void check_grid_edge_shape(
    const WasmInputView& view,
    std::size_t h,
    std::size_t w,
    std::size_t compact_h,
    std::size_t compact_w,
    const char* name,
    bool& compact_out) {
    if (view.shape.size() != 2) {
        throw std::invalid_argument(std::string(name) + " must be a 2D array");
    }
    const std::size_t r = view.shape[0];
    const std::size_t c = view.shape[1];
    if (r == h && c == w) {
        compact_out = false;
    } else if (r == compact_h && c == compact_w) {
        compact_out = true;
    } else {
        throw std::invalid_argument(std::string(name) + " shape does not match grid or compact edge shape");
    }
}

std::vector<std::uint8_t> to_canonical_bool_mask(const WasmInputView& view) {
    std::vector<std::uint8_t> out(view.n, 0);
    if (view.n == 0) return out;
    if (view.dtype == WasmDType::Bool || view.dtype == WasmDType::UInt8) {
        const auto* p = view.as_typed<std::uint8_t>();
        for (std::size_t i = 0; i < view.n; ++i) {
            out[i] = p[i] ? 1 : 0;
        }
        return out;
    }
    auto vals = view_as_const<double>(view);
    for (std::size_t i = 0; i < view.n; ++i) {
        out[i] = (vals[i] != 0.0) ? 1 : 0;
    }
    return out;
}

WasmArray labels_to_bool_mask(const std::vector<std::uint8_t>& labels, const std::vector<std::size_t>& shape) {
    WasmArray out(WasmDType::Bool, shape);
    auto* dst = out.mut_ptr<std::uint8_t>();
    for (std::size_t i = 0; i < labels.size(); ++i) {
        dst[i] = (labels[i] == 0) ? 1 : 0;
    }
    return out;
}

} // namespace

GraphMaxFlowExtResult graph_maxflow_grid(
    std::uintptr_t src_ptr, int src_dt, const std::vector<double>& src_sh,
    std::uintptr_t snk_ptr, int snk_dt, const std::vector<double>& snk_sh,
    std::uintptr_t right_ptr, int right_dt, const std::vector<double>& right_sh,
    std::uintptr_t down_ptr, int down_dt, const std::vector<double>& down_sh,
    std::uintptr_t diag1_ptr, int diag1_dt, const std::vector<double>& diag1_sh, bool has_diag1,
    std::uintptr_t diag2_ptr, int diag2_dt, const std::vector<double>& diag2_sh, bool has_diag2) {
    auto src_v = WasmInputView::from_wasm_heap(src_ptr, src_dt, src_sh);
    auto snk_v = WasmInputView::from_wasm_heap(snk_ptr, snk_dt, snk_sh);
    auto right_v = WasmInputView::from_wasm_heap(right_ptr, right_dt, right_sh);
    auto down_v = WasmInputView::from_wasm_heap(down_ptr, down_dt, down_sh);

    if (src_v.shape.size() != 2 || snk_v.shape != src_v.shape) {
        throw std::invalid_argument("source_caps and sink_caps must be 2D arrays of matching shape");
    }
    const std::size_t h = src_v.shape[0];
    const std::size_t w = src_v.shape[1];

    bool right_compact = false;
    bool down_compact = false;
    check_grid_edge_shape(right_v, h, w, h, w > 0 ? w - 1 : 0, "right_caps", right_compact);
    check_grid_edge_shape(down_v, h, w, h > 0 ? h - 1 : 0, w, "down_caps", down_compact);

    auto src_d = view_as_const<double>(src_v);
    auto snk_d = view_as_const<double>(snk_v);
    auto right_d = view_as_const<double>(right_v);
    auto down_d = view_as_const<double>(down_v);

    ConstTypedView<double> diag1_d;
    bool diag1_compact = false;
    if (has_diag1) {
        auto d1_v = WasmInputView::from_wasm_heap(diag1_ptr, diag1_dt, diag1_sh);
        check_grid_edge_shape(d1_v, h, w, h > 0 ? h - 1 : 0, w > 0 ? w - 1 : 0, "diag1_caps", diag1_compact);
        diag1_d = view_as_const<double>(d1_v);
    }

    ConstTypedView<double> diag2_d;
    bool diag2_compact = false;
    if (has_diag2) {
        auto d2_v = WasmInputView::from_wasm_heap(diag2_ptr, diag2_dt, diag2_sh);
        check_grid_edge_shape(d2_v, h, w, h > 0 ? h - 1 : 0, w > 0 ? w - 1 : 0, "diag2_caps", diag2_compact);
        diag2_d = view_as_const<double>(d2_v);
    }

    auto res = slimcv::maxflow::maxflow_grid_2d(
        h, w,
        src_v.n > 0 ? src_d.data() : nullptr,
        snk_v.n > 0 ? snk_d.data() : nullptr,
        right_v.n > 0 ? right_d.data() : nullptr,
        down_v.n > 0 ? down_d.data() : nullptr,
        (has_diag1 && !diag1_d.empty()) ? diag1_d.data() : nullptr,
        (has_diag2 && !diag2_d.empty()) ? diag2_d.data() : nullptr,
        right_compact, down_compact, diag1_compact, diag2_compact);

    return {res.flow, labels_to_bool_mask(res.labels, {h, w})};
}

GraphMaxFlowExtResult graph_maxflow_graph(
    int n_nodes_i,
    std::uintptr_t ts_ptr, int ts_dt, const std::vector<double>& ts_sh,
    std::uintptr_t tt_ptr, int tt_dt, const std::vector<double>& tt_sh,
    std::uintptr_t eu_ptr, int eu_dt, const std::vector<double>& eu_sh,
    std::uintptr_t ev_ptr, int ev_dt, const std::vector<double>& ev_sh,
    std::uintptr_t cuv_ptr, int cuv_dt, const std::vector<double>& cuv_sh,
    std::uintptr_t cvu_ptr, int cvu_dt, const std::vector<double>& cvu_sh, bool has_cvu,
    const std::string& method_str) {
    if (n_nodes_i < 0) {
        throw std::invalid_argument("n_nodes must be non-negative");
    }
    const std::size_t n_nodes = static_cast<std::size_t>(n_nodes_i);

    slimcv::maxflow::MaxFlowMethod method = slimcv::maxflow::MaxFlowMethod::bk;
    if (method_str == "bk") {
        method = slimcv::maxflow::MaxFlowMethod::bk;
    } else if (method_str == "push_relabel") {
        method = slimcv::maxflow::MaxFlowMethod::push_relabel;
    } else {
        throw std::invalid_argument("Unsupported maxflow method: " + method_str);
    }

    auto ts_v = WasmInputView::from_wasm_heap(ts_ptr, ts_dt, ts_sh);
    auto tt_v = WasmInputView::from_wasm_heap(tt_ptr, tt_dt, tt_sh);
    auto eu_v = WasmInputView::from_wasm_heap(eu_ptr, eu_dt, eu_sh);
    auto ev_v = WasmInputView::from_wasm_heap(ev_ptr, ev_dt, ev_sh);
    auto cuv_v = WasmInputView::from_wasm_heap(cuv_ptr, cuv_dt, cuv_sh);

    if (ts_v.n != n_nodes || tt_v.n != n_nodes) {
        throw std::invalid_argument("t_source and t_sink lengths must equal n_nodes");
    }
    if (eu_v.n != ev_v.n || eu_v.n != cuv_v.n) {
        throw std::invalid_argument("edge_u, edge_v, and edge_cap_uv must have equal length");
    }

    auto ts_d = view_as_const<double>(ts_v);
    auto tt_d = view_as_const<double>(tt_v);
    auto eu_i = view_as_const<std::int64_t>(eu_v);
    auto ev_i = view_as_const<std::int64_t>(ev_v);
    auto cuv_d = view_as_const<double>(cuv_v);

    ConstTypedView<double> cvu_d;
    if (has_cvu) {
        auto cvu_v = WasmInputView::from_wasm_heap(cvu_ptr, cvu_dt, cvu_sh);
        if (cvu_v.n != eu_v.n) {
            throw std::invalid_argument("edge_cap_vu length must match edge_u");
        }
        cvu_d = view_as_const<double>(cvu_v);
    }

    const std::size_t n_edges = eu_v.n;
    auto res = slimcv::maxflow::maxflow_graph(
        n_nodes,
        n_nodes > 0 ? ts_d.data() : nullptr,
        n_nodes > 0 ? tt_d.data() : nullptr,
        n_edges,
        n_edges > 0 ? eu_i.data() : nullptr,
        n_edges > 0 ? ev_i.data() : nullptr,
        n_edges > 0 ? cuv_d.data() : nullptr,
        (has_cvu && n_edges > 0) ? cvu_d.data() : nullptr,
        method);

    return {res.flow, labels_to_bool_mask(res.labels, {n_nodes})};
}

WasmArray graph_fast_marching(
    std::uintptr_t spd_ptr, int spd_dt, const std::vector<double>& spd_sh,
    std::uintptr_t seed_ptr, int seed_dt, const std::vector<double>& seed_sh,
    std::uintptr_t sval_ptr, int sval_dt, const std::vector<double>& sval_sh, bool has_sval,
    const std::vector<double>& spacing) {
    auto spd_v = WasmInputView::from_wasm_heap(spd_ptr, spd_dt, spd_sh);
    auto seed_v = WasmInputView::from_wasm_heap(seed_ptr, seed_dt, seed_sh);
    if (spd_v.shape.empty() || spd_v.n == 0) {
        throw std::invalid_argument("speed must be a non-empty >=1D array");
    }
    if (seed_v.shape != spd_v.shape) {
        throw std::invalid_argument("seeds mask shape must match speed shape");
    }

    auto spd_d = view_as_const<double>(spd_v);
    auto seed_mask = to_canonical_bool_mask(seed_v);

    ConstTypedView<double> sval_d;
    if (has_sval) {
        auto sval_v = WasmInputView::from_wasm_heap(sval_ptr, sval_dt, sval_sh);
        if (sval_v.shape != spd_v.shape) {
            throw std::invalid_argument("seed_values shape must match speed shape");
        }
        sval_d = view_as_const<double>(sval_v);
    }

    const double* sp_ptr = nullptr;
    if (!spacing.empty()) {
        if (spacing.size() != spd_v.shape.size()) {
            throw std::invalid_argument("spacing length must match speed rank");
        }
        sp_ptr = spacing.data();
    }

    auto out_vec = slimcv::eikonal::fast_marching_nd(
        spd_v.shape,
        spd_d.data(),
        seed_mask.data(),
        has_sval ? sval_d.data() : nullptr,
        sp_ptr);

    return WasmArray::from_vector(out_vec, spd_v.shape);
}

WasmArray graph_fast_sweeping(
    std::uintptr_t spd_ptr, int spd_dt, const std::vector<double>& spd_sh,
    std::uintptr_t seed_ptr, int seed_dt, const std::vector<double>& seed_sh,
    std::uintptr_t sval_ptr, int sval_dt, const std::vector<double>& sval_sh, bool has_sval,
    const std::vector<double>& spacing,
    double tol,
    int max_iters) {
    if (max_iters < 1) {
        throw std::invalid_argument("max_iters must be >= 1");
    }
    auto spd_v = WasmInputView::from_wasm_heap(spd_ptr, spd_dt, spd_sh);
    auto seed_v = WasmInputView::from_wasm_heap(seed_ptr, seed_dt, seed_sh);
    if (spd_v.shape.empty() || spd_v.n == 0) {
        throw std::invalid_argument("speed must be a non-empty >=1D array");
    }
    if (seed_v.shape != spd_v.shape) {
        throw std::invalid_argument("seeds mask shape must match speed shape");
    }

    auto spd_d = view_as_const<double>(spd_v);
    auto seed_mask = to_canonical_bool_mask(seed_v);

    ConstTypedView<double> sval_d;
    if (has_sval) {
        auto sval_v = WasmInputView::from_wasm_heap(sval_ptr, sval_dt, sval_sh);
        if (sval_v.shape != spd_v.shape) {
            throw std::invalid_argument("seed_values shape must match speed shape");
        }
        sval_d = view_as_const<double>(sval_v);
    }

    const double* sp_ptr = nullptr;
    if (!spacing.empty()) {
        if (spacing.size() != spd_v.shape.size()) {
            throw std::invalid_argument("spacing length must match speed rank");
        }
        sp_ptr = spacing.data();
    }

    auto out_vec = slimcv::eikonal::fast_sweeping_nd(
        spd_v.shape,
        spd_d.data(),
        seed_mask.data(),
        has_sval ? sval_d.data() : nullptr,
        sp_ptr,
        tol,
        static_cast<std::size_t>(max_iters));

    return WasmArray::from_vector(out_vec, spd_v.shape);
}

} // namespace slimcv::wasm::graph_ext

EMSCRIPTEN_BINDINGS(slimcv_graph_ext) {
    using namespace emscripten;
    using namespace slimcv::wasm::graph_ext;

    value_object<GraphMaxFlowExtResult>("graph_MaxFlowResult")
        .field("flow", &GraphMaxFlowExtResult::flow)
        .field("mask", &GraphMaxFlowExtResult::mask);

    function("graph_maxflow_grid", &graph_maxflow_grid);
    function("graph_maxflow_graph", &graph_maxflow_graph);
    function("graph_fast_marching", &graph_fast_marching);
    function("graph_fast_sweeping", &graph_fast_sweeping);
}
