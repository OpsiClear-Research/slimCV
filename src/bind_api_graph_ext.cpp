#include "bind_api_common.hpp"
#include "slimcv/eikonal.hpp"
#include "slimcv/maxflow.hpp"

#include <nanobind/stl/string.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace nb = nanobind;
namespace b = slimcv::bindings;
using namespace nb::literals;

namespace {

bool is_integer_dtype(const b::array& arr) {
    const char k = arr.dtype().kind();
    return k == 'i' || k == 'u';
}

struct PreparedEdge2D {
    b::array_t<double, b::array::c_style> arr;
    const double* ptr = nullptr;
    bool compact = false;
};

PreparedEdge2D prepare_grid_edge_2d(
    nb::handle obj,
    Py_ssize_t h,
    Py_ssize_t w,
    Py_ssize_t compact_h,
    Py_ssize_t compact_w,
    const char* name) {
    auto arr = b::as_c_array<double>(obj);
    if (arr.ndim() != 2) {
        throw nb::value_error((std::string(name) + " must be a 2D array").c_str());
    }
    const Py_ssize_t r = arr.shape(0);
    const Py_ssize_t c = arr.shape(1);
    PreparedEdge2D out;
    out.arr = std::move(arr);
    if (r == h && c == w) {
        out.compact = false;
    } else if (r == compact_h && c == compact_w) {
        out.compact = true;
    } else {
        throw nb::value_error((std::string(name) + " shape does not match grid or compact edge dimensions").c_str());
    }
    out.ptr = out.arr.size() > 0 ? out.arr.data() : nullptr;
    return out;
}

nb::tuple maxflow_grid_py(
    nb::handle source_caps_obj,
    nb::handle sink_caps_obj,
    nb::handle right_caps_obj,
    nb::handle down_caps_obj,
    nb::handle diag1_caps_obj,
    nb::handle diag2_caps_obj) {
    auto src = b::as_c_array<double>(source_caps_obj);
    auto snk = b::as_c_array<double>(sink_caps_obj);
    if (src.ndim() != 2) {
        throw nb::value_error("source_caps must be a 2D array");
    }
    if (!b::shapes_equal(src, snk)) {
        throw nb::value_error("sink_caps must have the same shape as source_caps");
    }
    const Py_ssize_t h = src.shape(0);
    const Py_ssize_t w = src.shape(1);
    if (h < 0 || w < 0) {
        throw nb::value_error("grid dimensions must be non-negative");
    }

    auto right = prepare_grid_edge_2d(right_caps_obj, h, w, h, w > 0 ? w - 1 : 0, "right_caps");
    auto down = prepare_grid_edge_2d(down_caps_obj, h, w, h > 0 ? h - 1 : 0, w, "down_caps");

    PreparedEdge2D diag1;
    if (!diag1_caps_obj.is_none()) {
        diag1 = prepare_grid_edge_2d(
            diag1_caps_obj, h, w, h > 0 ? h - 1 : 0, w > 0 ? w - 1 : 0, "diag1_caps");
    }
    PreparedEdge2D diag2;
    if (!diag2_caps_obj.is_none()) {
        diag2 = prepare_grid_edge_2d(
            diag2_caps_obj, h, w, h > 0 ? h - 1 : 0, w > 0 ? w - 1 : 0, "diag2_caps");
    }

    const std::size_t uh = static_cast<std::size_t>(h);
    const std::size_t uw = static_cast<std::size_t>(w);
    const std::size_t n = uh * uw;
    const double* src_ptr = n > 0 ? src.data() : nullptr;
    const double* snk_ptr = n > 0 ? snk.data() : nullptr;

    slimcv::maxflow::MaxFlowResult res;
    {
        nb::gil_scoped_release release;
        res = slimcv::maxflow::maxflow_grid_2d(
            uh, uw, src_ptr, snk_ptr,
            right.ptr, down.ptr, diag1.ptr, diag2.ptr,
            right.compact, down.compact, diag1.compact, diag2.compact);
    }

    auto mask = b::alloc_c_array<bool>({h, w});
    if (n > 0) {
        bool* dst = mask.mutable_data();
        for (std::size_t i = 0; i < n; ++i) {
            dst[i] = (res.labels[i] == 0);
        }
    }
    return nb::make_tuple(res.flow, std::move(mask));
}

slimcv::maxflow::MaxFlowMethod parse_maxflow_method(const std::string& method) {
    if (method == "bk") return slimcv::maxflow::MaxFlowMethod::bk;
    if (method == "push_relabel") return slimcv::maxflow::MaxFlowMethod::push_relabel;
    throw nb::value_error(("unsupported maxflow method: '" + method + "' (expected 'bk' or 'push_relabel')").c_str());
}

nb::tuple maxflow_graph_py(
    Py_ssize_t n_nodes,
    nb::handle t_source_obj,
    nb::handle t_sink_obj,
    nb::handle edge_u_obj,
    nb::handle edge_v_obj,
    nb::handle edge_cap_uv_obj,
    nb::handle edge_cap_vu_obj,
    const std::string& method_str) {
    if (n_nodes < 0) {
        throw nb::value_error("n_nodes must be non-negative");
    }
    const auto method = parse_maxflow_method(method_str);

    auto t_source = b::as_c_array<double>(t_source_obj);
    auto t_sink = b::as_c_array<double>(t_sink_obj);
    if (t_source.ndim() != 1 || t_source.shape(0) != n_nodes) {
        throw nb::value_error("t_source must be a 1D array of length n_nodes");
    }
    if (t_sink.ndim() != 1 || t_sink.shape(0) != n_nodes) {
        throw nb::value_error("t_sink must be a 1D array of length n_nodes");
    }

    auto eu_raw = b::as_array(edge_u_obj);
    auto ev_raw = b::as_array(edge_v_obj);
    b::check_array_storage_with_buffers(eu_raw);
    b::check_array_storage_with_buffers(ev_raw);
    if (eu_raw.ndim() != 1 || ev_raw.ndim() != 1 || eu_raw.shape(0) != ev_raw.shape(0)) {
        throw nb::value_error("edge_u and edge_v must be 1D arrays of equal length");
    }
    if (eu_raw.size() > 0 && (!is_integer_dtype(eu_raw) || !is_integer_dtype(ev_raw))) {
        throw nb::type_error("edge_u and edge_v must have integer dtype");
    }

    auto eu = b::as_c_array<std::int64_t>(eu_raw);
    auto ev = b::as_c_array<std::int64_t>(ev_raw);
    auto cuv = b::as_c_array<double>(edge_cap_uv_obj);
    if (cuv.ndim() != 1 || cuv.shape(0) != eu.shape(0)) {
        throw nb::value_error("edge_cap_uv must be a 1D array matching edge_u length");
    }

    b::array_t<double, b::array::c_style> cvu;
    const double* cvu_ptr = nullptr;
    if (!edge_cap_vu_obj.is_none()) {
        cvu = b::as_c_array<double>(edge_cap_vu_obj);
        if (cvu.ndim() != 1 || cvu.shape(0) != eu.shape(0)) {
            throw nb::value_error("edge_cap_vu must be a 1D array matching edge_u length");
        }
        cvu_ptr = cvu.size() > 0 ? cvu.data() : nullptr;
    }

    const std::size_t un = static_cast<std::size_t>(n_nodes);
    const std::size_t ne = static_cast<std::size_t>(eu.shape(0));
    const double* ts_ptr = un > 0 ? t_source.data() : nullptr;
    const double* tt_ptr = un > 0 ? t_sink.data() : nullptr;
    const std::int64_t* eu_ptr = ne > 0 ? eu.data() : nullptr;
    const std::int64_t* ev_ptr = ne > 0 ? ev.data() : nullptr;
    const double* cuv_ptr = ne > 0 ? cuv.data() : nullptr;

    slimcv::maxflow::MaxFlowResult res;
    {
        nb::gil_scoped_release release;
        res = slimcv::maxflow::maxflow_graph(
            un, ts_ptr, tt_ptr, ne, eu_ptr, ev_ptr, cuv_ptr, cvu_ptr, method);
    }

    auto mask = b::alloc_c_array<bool>({n_nodes});
    if (un > 0) {
        bool* dst = mask.mutable_data();
        for (std::size_t i = 0; i < un; ++i) {
            dst[i] = (res.labels[i] == 0);
        }
    }
    return nb::make_tuple(res.flow, std::move(mask));
}

struct EikonalInputs {
    b::array_t<double, b::array::c_style> speed;
    std::vector<std::size_t> shape;
    std::vector<Py_ssize_t> py_shape;
    std::vector<std::uint8_t> seed_mask;
    std::vector<double> seed_values;
    bool has_seed_values = false;
    std::vector<double> spacing;
};

EikonalInputs prepare_eikonal_inputs(
    nb::handle speed_obj,
    nb::handle seeds_obj,
    nb::handle seed_values_obj,
    nb::handle spacing_obj) {
    EikonalInputs in;
    in.speed = b::as_c_array<double>(speed_obj);
    const Py_ssize_t ndim = in.speed.ndim();
    if (ndim < 1) {
        throw nb::value_error("speed must have at least 1 dimension");
    }
    const std::size_t total = static_cast<std::size_t>(in.speed.size());
    if (total == 0) {
        throw nb::value_error("speed must be non-empty");
    }
    in.shape.resize(static_cast<std::size_t>(ndim));
    in.py_shape.resize(static_cast<std::size_t>(ndim));
    for (Py_ssize_t d = 0; d < ndim; ++d) {
        in.py_shape[static_cast<std::size_t>(d)] = in.speed.shape(d);
        in.shape[static_cast<std::size_t>(d)] = static_cast<std::size_t>(in.speed.shape(d));
    }

    // Parse spacing
    in.spacing.assign(static_cast<std::size_t>(ndim), 1.0);
    if (!spacing_obj.is_none()) {
        auto sp = b::as_c_array<double>(spacing_obj);
        if (sp.ndim() == 0) {
            std::fill(in.spacing.begin(), in.spacing.end(), sp.data()[0]);
        } else if (sp.ndim() == 1 && sp.shape(0) == ndim) {
            for (Py_ssize_t d = 0; d < ndim; ++d) {
                in.spacing[static_cast<std::size_t>(d)] = sp.data()[d];
            }
        } else {
            throw nb::value_error("spacing must be None, a scalar, or a 1D sequence of length speed.ndim");
        }
    }

    // Parse seeds: either mask matching speed.shape or coordinate list (K, ndim) / (ndim,)
    auto seeds_raw = b::as_array(seeds_obj);
    b::check_array_storage_with_buffers(seeds_raw);
    in.seed_mask.assign(total, 0);

    std::vector<std::size_t> seed_flat_order;
    const bool is_mask = b::shapes_equal(seeds_raw, in.speed);

    if (is_mask) {
        if (seeds_raw.dtype().num() == NPY_BOOL || seeds_raw.dtype().num() == NPY_UINT8) {
            auto m = b::as_c_array<std::uint8_t>(seeds_raw);
            const std::uint8_t* mp = m.data();
            for (std::size_t i = 0; i < total; ++i) {
                if (mp[i] != 0) {
                    in.seed_mask[i] = 1;
                    seed_flat_order.push_back(i);
                }
            }
        } else {
            auto m = b::as_c_array<double>(seeds_raw);
            const double* mp = m.data();
            for (std::size_t i = 0; i < total; ++i) {
                if (mp[i] != 0.0) {
                    in.seed_mask[i] = 1;
                    seed_flat_order.push_back(i);
                }
            }
        }
    } else {
        if (seeds_raw.size() > 0 && !is_integer_dtype(seeds_raw)) {
            throw nb::value_error("seeds coordinates must have integer dtype or match speed.shape as a mask");
        }
        auto coords = b::as_c_array<std::int64_t>(seeds_raw);
        Py_ssize_t k_count = 0;
        if (coords.ndim() == 1) {
            if (ndim == 1) {
                k_count = coords.shape(0);
            } else if (coords.shape(0) == ndim) {
                k_count = 1;
            } else {
                throw nb::value_error("1D seeds must have length speed.ndim or match speed.shape");
            }
        } else if (coords.ndim() == 2 && coords.shape(1) == ndim) {
            k_count = coords.shape(0);
        } else {
            throw nb::value_error("seeds must match speed.shape or have shape (K, speed.ndim)");
        }

        std::vector<std::size_t> strides(static_cast<std::size_t>(ndim), 1);
        for (Py_ssize_t d = ndim; d-- > 1;) {
            strides[static_cast<std::size_t>(d - 1)] =
                strides[static_cast<std::size_t>(d)] * in.shape[static_cast<std::size_t>(d)];
        }

        const std::int64_t* cp = coords.size() > 0 ? coords.data() : nullptr;
        seed_flat_order.reserve(static_cast<std::size_t>(k_count));
        for (Py_ssize_t k = 0; k < k_count; ++k) {
            std::size_t flat = 0;
            for (Py_ssize_t d = 0; d < ndim; ++d) {
                std::int64_t c = cp[k * ndim + d];
                const auto ext = static_cast<std::int64_t>(in.shape[static_cast<std::size_t>(d)]);
                if (c < 0) c += ext;
                if (c < 0 || c >= ext) {
                    throw nb::index_error("seed coordinate out of bounds");
                }
                flat += static_cast<std::size_t>(c) * strides[static_cast<std::size_t>(d)];
            }
            in.seed_mask[flat] = 1;
            seed_flat_order.push_back(flat);
        }
    }

    // Parse optional seed_values
    if (!seed_values_obj.is_none()) {
        in.has_seed_values = true;
        in.seed_values.assign(total, 0.0);
        auto sv = b::as_c_array<double>(seed_values_obj);
        if (sv.ndim() == 0) {
            const double val = sv.data()[0];
            for (std::size_t idx : seed_flat_order) {
                in.seed_values[idx] = val;
            }
        } else if (b::shapes_equal(sv, in.speed)) {
            std::memcpy(in.seed_values.data(), sv.data(), total * sizeof(double));
        } else if (sv.ndim() == 1 && static_cast<std::size_t>(sv.shape(0)) == seed_flat_order.size()) {
            const double* svp = sv.size() > 0 ? sv.data() : nullptr;
            for (std::size_t k = 0; k < seed_flat_order.size(); ++k) {
                in.seed_values[seed_flat_order[k]] = svp[k];
            }
        } else {
            throw nb::value_error("seed_values must be None, a scalar, an array of speed.shape, or match seed count");
        }
    }

    return in;
}

b::array_t<double> fast_marching_py(
    nb::handle speed_obj,
    nb::handle seeds_obj,
    nb::handle seed_values_obj,
    nb::handle spacing_obj) {
    auto in = prepare_eikonal_inputs(speed_obj, seeds_obj, seed_values_obj, spacing_obj);
    std::vector<double> out_vec;
    {
        nb::gil_scoped_release release;
        out_vec = slimcv::eikonal::fast_marching_nd(
            in.shape,
            in.speed.data(),
            in.seed_mask.data(),
            in.has_seed_values ? in.seed_values.data() : nullptr,
            in.spacing.data());
    }
    auto out = b::alloc_c_array<double>(in.py_shape);
    std::memcpy(out.mutable_data(), out_vec.data(), out_vec.size() * sizeof(double));
    return out;
}

b::array_t<double> fast_sweeping_py(
    nb::handle speed_obj,
    nb::handle seeds_obj,
    nb::handle seed_values_obj,
    nb::handle spacing_obj,
    double tol,
    Py_ssize_t max_iters) {
    if (max_iters < 1) {
        throw nb::value_error("max_iters must be >= 1");
    }
    auto in = prepare_eikonal_inputs(speed_obj, seeds_obj, seed_values_obj, spacing_obj);
    std::vector<double> out_vec;
    {
        nb::gil_scoped_release release;
        out_vec = slimcv::eikonal::fast_sweeping_nd(
            in.shape,
            in.speed.data(),
            in.seed_mask.data(),
            in.has_seed_values ? in.seed_values.data() : nullptr,
            in.spacing.data(),
            tol,
            static_cast<std::size_t>(max_iters));
    }
    auto out = b::alloc_c_array<double>(in.py_shape);
    std::memcpy(out.mutable_data(), out_vec.data(), out_vec.size() * sizeof(double));
    return out;
}

} // namespace

void bind_graph_ext(nanobind::module_& sub, nanobind::list& names) {
    sub.def("maxflow_grid", &maxflow_grid_py,
            "source_caps"_a, "sink_caps"_a, "right_caps"_a, "down_caps"_a,
            nb::kw_only(), "diag1_caps"_a = nb::none(), "diag2_caps"_a = nb::none());
    names.append("maxflow_grid");

    sub.def("maxflow_graph", &maxflow_graph_py,
            "n_nodes"_a, "t_source"_a, "t_sink"_a, "edge_u"_a, "edge_v"_a, "edge_cap_uv"_a,
            "edge_cap_vu"_a = nb::none(), nb::kw_only(), "method"_a = "bk");
    names.append("maxflow_graph");

    sub.def("fast_marching", &fast_marching_py,
            "speed"_a, "seeds"_a, nb::kw_only(),
            "seed_values"_a = nb::none(), "spacing"_a = nb::none());
    names.append("fast_marching");

    sub.def("fast_sweeping", &fast_sweeping_py,
            "speed"_a, "seeds"_a, nb::kw_only(),
            "seed_values"_a = nb::none(), "spacing"_a = nb::none(),
            "tol"_a = 1e-9, "max_iters"_a = 50);
    names.append("fast_sweeping");
}
