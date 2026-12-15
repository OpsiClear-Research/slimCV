#include "wasm_ndarray.hpp"
#include "slimcv/contours_snic.hpp"

#include <emscripten/bind.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace slimcv::wasm::contours_snic {

struct ContoursHierarchyWasmResult {
    WasmArray points;     // (TotalPts, 2) Int32 [row, col]
    WasmArray offsets;    // (K + 1,) Int32 CSR point offsets
    WasmArray hierarchy;  // (K, 4) Int32 [next, prev, first_child, parent]
};

namespace {

slimcv::ContourMode parse_mode(const std::string& mode) {
    if (mode == "external") return slimcv::ContourMode::external;
    if (mode == "list") return slimcv::ContourMode::list;
    if (mode == "ccomp") return slimcv::ContourMode::ccomp;
    if (mode == "tree") return slimcv::ContourMode::tree;
    throw std::invalid_argument("Unsupported contour mode: " + mode);
}

slimcv::ContourMethod parse_method(const std::string& method) {
    if (method == "none") return slimcv::ContourMethod::none;
    if (method == "simple") return slimcv::ContourMethod::simple;
    throw std::invalid_argument("Unsupported contour method: " + method);
}

std::vector<std::uint8_t> to_binary_mask_u8(const WasmInputView& view) {
    std::vector<std::uint8_t> out(view.n, 0);
    if (view.n == 0) {
        return out;
    }
    if (view.dtype == WasmDType::Bool || view.dtype == WasmDType::UInt8) {
        const auto* p = view.as_typed<std::uint8_t>();
        for (std::size_t i = 0; i < view.n; ++i) {
            out[i] = p[i] ? 1 : 0;
        }
        return out;
    }
    const auto vals = view_as_const<double>(view);
    for (std::size_t i = 0; i < view.n; ++i) {
        out[i] = (vals[i] != 0.0) ? 1 : 0;
    }
    return out;
}

ContoursHierarchyWasmResult measure_find_contours_hierarchy(
    std::uintptr_t img_ptr,
    int img_dt,
    const std::vector<double>& img_sh,
    const std::string& mode_str,
    const std::string& method_str) {
    const auto mode = parse_mode(mode_str);
    const auto method = parse_method(method_str);
    const auto view = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    if (view.shape.size() != 2) {
        throw std::invalid_argument("find_contours_hierarchy requires a 2D array");
    }

    const std::size_t rows = view.shape[0];
    const std::size_t cols = view.shape[1];
    std::vector<std::uint8_t> bin = to_binary_mask_u8(view);
    const auto res = slimcv::find_contours_hierarchy(
        bin.empty() ? nullptr : bin.data(), rows, cols, mode, method);

    const std::size_t k = res.contours.size();
    std::size_t total_pts = 0;
    for (const auto& c : res.contours) {
        total_pts += c.size() / 2;
    }

    ContoursHierarchyWasmResult out;
    out.points = WasmArray::create<std::int32_t>({total_pts, 2});
    out.offsets = WasmArray::create<std::int32_t>({k + 1});
    out.hierarchy = WasmArray::create<std::int32_t>({k, 4});

    std::int32_t* pts_dst = out.points.mut_ptr<std::int32_t>();
    std::int32_t* off_dst = out.offsets.mut_ptr<std::int32_t>();
    std::int32_t* hie_dst = out.hierarchy.mut_ptr<std::int32_t>();

    std::size_t cursor = 0;
    for (std::size_t i = 0; i < k; ++i) {
        off_dst[i] = static_cast<std::int32_t>(cursor);
        const auto& c = res.contours[i];
        if (!c.empty()) {
            std::memcpy(pts_dst + cursor * 2, c.data(), c.size() * sizeof(std::int32_t));
            cursor += c.size() / 2;
        }
    }
    off_dst[k] = static_cast<std::int32_t>(cursor);

    if (!res.hierarchy.empty()) {
        std::memcpy(hie_dst, res.hierarchy.data(), res.hierarchy.size() * sizeof(std::int32_t));
    }
    return out;
}

WasmArray segmentation_snic(
    std::uintptr_t img_ptr,
    int img_dt,
    const std::vector<double>& img_sh,
    int n_segments,
    double compactness,
    const std::vector<double>& spacing_js,
    int convert2lab_mode,  // -1 = auto, 0 = false, 1 = true
    std::uintptr_t mask_ptr,
    int mask_dt,
    const std::vector<double>& mask_sh,
    bool has_mask,
    int start_label) {
    if (n_segments <= 0) {
        throw std::invalid_argument("n_segments must be positive");
    }
    if (!std::isfinite(compactness) || compactness <= 0.0) {
        throw std::invalid_argument("compactness must be finite and positive");
    }
    if (start_label != 0 && start_label != 1) {
        throw std::invalid_argument("start_label must be 0 or 1");
    }

    const auto view = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    const std::size_t ndim = view.shape.size();
    if (ndim < 2 || ndim > 4) {
        throw std::invalid_argument("snic requires a 2D or 3D image");
    }

    std::size_t rank = 2;
    std::size_t channels = 1;
    if (ndim == 2) {
        rank = 2;
        channels = 1;
    } else if (ndim == 3) {
        if (convert2lab_mode == 1) {
            rank = 2;
            channels = view.shape[2];
        } else if (has_mask && mask_sh.size() == 3) {
            rank = 3;
            channels = 1;
        } else if (has_mask && mask_sh.size() == 2) {
            rank = 2;
            channels = view.shape[2];
        } else if (spacing_js.size() == 3) {
            rank = 3;
            channels = 1;
        } else if (spacing_js.size() == 2) {
            rank = 2;
            channels = view.shape[2];
        } else if (view.shape[2] <= 4) {
            rank = 2;
            channels = view.shape[2];
        } else {
            rank = 3;
            channels = 1;
        }
    } else {
        rank = 3;
        channels = view.shape[3];
    }

    std::vector<std::size_t> spatial_shape(view.shape.begin(), view.shape.begin() + rank);
    const std::size_t spatial_n = view.n / channels;

    slimcv::SnicOptions opts;
    opts.n_segments = static_cast<std::size_t>(n_segments);
    opts.compactness = compactness;
    opts.start_label = static_cast<std::ptrdiff_t>(start_label);
    if (convert2lab_mode == 1) {
        if (channels != 3) {
            throw std::invalid_argument("Lab conversion requires 3 channels");
        }
        opts.convert2lab = true;
    } else if (convert2lab_mode < 0) {
        opts.convert2lab = (channels == 3);
    } else {
        opts.convert2lab = false;
    }

    if (!spacing_js.empty()) {
        if (spacing_js.size() != rank) {
            throw std::invalid_argument("spacing length must match spatial rank");
        }
        for (std::size_t d = 0; d < rank; ++d) {
            opts.spacing[d] = spacing_js[d];
        }
    }

    std::vector<std::uint8_t> mask_u8;
    const std::uint8_t* m_ptr = nullptr;
    if (has_mask) {
        const auto m_view = WasmInputView::from_wasm_heap(mask_ptr, mask_dt, mask_sh);
        if (m_view.shape != spatial_shape) {
            throw std::invalid_argument("mask shape must match image spatial shape");
        }
        mask_u8 = to_binary_mask_u8(m_view);
        m_ptr = mask_u8.data();
    }

    static_assert(sizeof(std::ptrdiff_t) == sizeof(std::int32_t));
    WasmArray out = WasmArray::create<std::int32_t>(spatial_shape);
    auto* labels = out.mut_ptr<std::ptrdiff_t>();

    bool ok = false;
    if (view.dtype == WasmDType::UInt8) {
        ok = slimcv::snic_into(view.as_typed<std::uint8_t>(), view.n, spatial_shape,
                               channels, opts, m_ptr, labels, spatial_n);
    } else if (view.dtype == WasmDType::Float32) {
        ok = slimcv::snic_into(view.as_typed<float>(), view.n, spatial_shape,
                               channels, opts, m_ptr, labels, spatial_n);
    } else {
        const auto f64 = view_as_const<double>(view);
        ok = slimcv::snic_into(f64.data(), f64.size(), spatial_shape,
                               channels, opts, m_ptr, labels, spatial_n);
    }
    if (!ok) {
        throw std::runtime_error("snic failed on invalid or non-finite input");
    }
    return out;
}

WasmArray segmentation_slic_masked(
    std::uintptr_t img_ptr,
    int img_dt,
    const std::vector<double>& img_sh,
    int spatial_rank_i,
    int n_segments,
    double compactness,
    int max_num_iter,
    const std::vector<double>& spacing_js,
    bool enforce_connectivity,
    double min_size_factor,
    double max_size_factor,
    bool slic_zero,
    int start_label,
    std::uintptr_t mask_ptr,
    int mask_dt,
    const std::vector<double>& mask_sh) {
    if (spatial_rank_i < 1 || spatial_rank_i > 4) {
        throw std::invalid_argument("spatial_rank must be in [1, 4]");
    }
    const std::size_t rank = static_cast<std::size_t>(spatial_rank_i);
    const auto view = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    if (view.shape.size() != rank && view.shape.size() != rank + 1) {
        throw std::invalid_argument("image shape does not match spatial_rank");
    }
    const std::size_t channels = (view.shape.size() == rank) ? 1 : view.shape[rank];
    std::vector<std::size_t> spatial_shape(view.shape.begin(), view.shape.begin() + rank);
    const std::size_t spatial_n = view.n / channels;

    const auto m_view = WasmInputView::from_wasm_heap(mask_ptr, mask_dt, mask_sh);
    if (m_view.shape != spatial_shape) {
        throw std::invalid_argument("mask shape must match image spatial shape");
    }
    std::vector<std::uint8_t> mask_u8 = to_binary_mask_u8(m_view);

    slimcv::SlicOptions opts;
    opts.n_segments = static_cast<std::size_t>(n_segments);
    opts.compactness = compactness;
    opts.max_num_iter = static_cast<std::size_t>(max_num_iter);
    opts.enforce_connectivity = enforce_connectivity;
    opts.min_size_factor = min_size_factor;
    opts.max_size_factor = max_size_factor;
    opts.slic_zero = slic_zero;
    opts.start_label = static_cast<std::ptrdiff_t>(start_label);
    if (!spacing_js.empty()) {
        if (spacing_js.size() != rank) {
            throw std::invalid_argument("spacing length must match spatial_rank");
        }
        std::copy(spacing_js.begin(), spacing_js.end(), opts.spacing.begin());
    }

    static_assert(sizeof(std::ptrdiff_t) == sizeof(std::int32_t));
    WasmArray out = WasmArray::create<std::int32_t>(spatial_shape);
    auto* labels = out.mut_ptr<std::ptrdiff_t>();

    bool ok = false;
    if (view.dtype == WasmDType::UInt8) {
        ok = slimcv::slic_masked_into(view.as_typed<std::uint8_t>(), view.n, spatial_shape,
                                      channels, opts, mask_u8.data(), labels, spatial_n);
    } else if (view.dtype == WasmDType::Float32) {
        ok = slimcv::slic_masked_into(view.as_typed<float>(), view.n, spatial_shape,
                                      channels, opts, mask_u8.data(), labels, spatial_n);
    } else {
        const auto f64 = view_as_const<double>(view);
        ok = slimcv::slic_masked_into(f64.data(), f64.size(), spatial_shape,
                                      channels, opts, mask_u8.data(), labels, spatial_n);
    }
    if (!ok) {
        throw std::runtime_error("slic_masked failed on invalid or non-finite input");
    }
    return out;
}

}  // namespace

}  // namespace slimcv::wasm::contours_snic

EMSCRIPTEN_BINDINGS(slimcv_contours_snic_ext) {
    using namespace emscripten;
    using namespace slimcv::wasm::contours_snic;

    value_object<ContoursHierarchyWasmResult>("measure_ContoursHierarchyResult")
        .field("points", &ContoursHierarchyWasmResult::points)
        .field("offsets", &ContoursHierarchyWasmResult::offsets)
        .field("hierarchy", &ContoursHierarchyWasmResult::hierarchy);

    function("measure_find_contours_hierarchy", &measure_find_contours_hierarchy);
    function("segmentation_snic", &segmentation_snic);
    function("segmentation_slic_masked", &segmentation_slic_masked);
}
