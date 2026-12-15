#include "wasm_ndarray.hpp"
#include "slimcv/feature_affine_cov.hpp"
#include "slimcv/medial_axis_3d.hpp"
#include "slimcv/topology_persistence.hpp"

#include <emscripten/bind.h>

#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace slimcv::wasm::topo_affine_ext {

struct PersistentHomologyWasmResult {
    WasmArray pairs;    // (TotalPairs, 2) Float64 [birth, death]
    WasmArray offsets;  // (max_dim + 2,) Int32 CSR offsets per homology dim
};

struct MedialAxis3DWasmResult {
    WasmArray skeleton; // (D, H, W) Bool
    WasmArray distance; // (D, H, W) Float64 (empty if !has_distance)
    bool has_distance = false;
};

struct AffineRegionsWasmResult {
    WasmArray keypoints; // (M, 2) Float64 [row, col]
    WasmArray shapes;    // (M, 2, 2) Float64 SPD second-moment matrices
    WasmArray responses; // (M,) Float64
};

namespace {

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

slimcv::AffineRegionMethod parse_affine_method(const std::string& method_str) {
    std::string key = method_str;
    for (char& ch : key) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    if (key == "harris_affine") {
        return slimcv::AffineRegionMethod::harris_affine;
    }
    if (key == "hessian_affine") {
        return slimcv::AffineRegionMethod::hessian_affine;
    }
    throw std::invalid_argument("Unsupported affine region method: " + method_str);
}

PersistentHomologyWasmResult measure_persistent_homology(
    std::uintptr_t img_ptr,
    int img_dt,
    const std::vector<double>& img_sh,
    int max_dim,
    double persistence_threshold) {

    const auto view = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    if (view.shape.size() != 2 && view.shape.size() != 3) {
        throw std::invalid_argument("persistent_homology requires a 2D or 3D image");
    }
    const auto f64 = view_as_const<double>(view);
    const auto diagrams = slimcv::persistent_homology_cubical(
        f64.empty() ? nullptr : f64.data(),
        std::span<const std::size_t>(view.shape.data(), view.shape.size()),
        max_dim,
        persistence_threshold);

    std::size_t total_pairs = 0;
    for (const auto& d : diagrams) {
        total_pairs += d.size();
    }

    PersistentHomologyWasmResult out;
    out.pairs = WasmArray::create<double>({total_pairs, 2});
    out.offsets = WasmArray::create<std::int32_t>({diagrams.size() + 1});

    double* p_dst = out.pairs.mut_ptr<double>();
    std::int32_t* off_dst = out.offsets.mut_ptr<std::int32_t>();

    std::size_t cursor = 0;
    for (std::size_t k = 0; k < diagrams.size(); ++k) {
        off_dst[k] = static_cast<std::int32_t>(cursor);
        for (const auto& pair : diagrams[k]) {
            p_dst[2 * cursor + 0] = pair.birth;
            p_dst[2 * cursor + 1] = pair.death;
            ++cursor;
        }
    }
    off_dst[diagrams.size()] = static_cast<std::int32_t>(cursor);
    return out;
}

WasmArray measure_betti_numbers(
    std::uintptr_t img_ptr,
    int img_dt,
    const std::vector<double>& img_sh) {

    const auto view = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    if (view.shape.size() != 2 && view.shape.size() != 3) {
        throw std::invalid_argument("betti_numbers requires a 2D or 3D binary image");
    }
    const std::vector<std::uint8_t> bin = to_binary_mask_u8(view);
    const auto betti = slimcv::betti_numbers_binary(
        bin.empty() ? nullptr : bin.data(),
        std::span<const std::size_t>(view.shape.data(), view.shape.size()));

    WasmArray out = WasmArray::create<std::int32_t>({betti.size()});
    std::int32_t* dst = out.mut_ptr<std::int32_t>();
    for (std::size_t i = 0; i < betti.size(); ++i) {
        dst[i] = static_cast<std::int32_t>(betti[i]);
    }
    return out;
}

MedialAxis3DWasmResult morphology_medial_axis_3d(
    std::uintptr_t img_ptr,
    int img_dt,
    const std::vector<double>& img_sh,
    bool return_distance) {

    const auto view = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    if (view.shape.size() != 3) {
        throw std::invalid_argument("medial_axis_3d requires a 3D image");
    }
    const std::vector<std::uint8_t> bin = to_binary_mask_u8(view);

    MedialAxis3DWasmResult out;
    out.skeleton = WasmArray::create<bool>(view.shape);
    out.has_distance = return_distance;
    static_assert(sizeof(bool) == 1);
    auto* skel_ptr = reinterpret_cast<std::uint8_t*>(out.skeleton.mut_ptr<bool>());

    double* dist_ptr = nullptr;
    if (return_distance) {
        out.distance = WasmArray::create<double>(view.shape);
        dist_ptr = out.distance.mut_ptr<double>();
    } else {
        out.distance = WasmArray::create<double>({0});
    }

    slimcv::medial_axis_3d_into(
        bin.empty() ? nullptr : bin.data(),
        view.shape[0],
        view.shape[1],
        view.shape[2],
        skel_ptr,
        dist_ptr);

    return out;
}

AffineRegionsWasmResult feature_detect_affine_regions(
    std::uintptr_t img_ptr,
    int img_dt,
    const std::vector<double>& img_sh,
    const std::string& method_str,
    double threshold,
    int max_iters,
    double sigma_init,
    int max_regions) {

    if (max_regions < 0) {
        throw std::invalid_argument("max_regions must be non-negative");
    }
    const auto method = parse_affine_method(method_str);
    const auto view = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    if (view.shape.size() != 2 && view.shape.size() != 3) {
        throw std::invalid_argument("detect_affine_regions requires a 2D (H, W) or 3D (H, W, 3|4) image");
    }
    if (view.shape.size() == 3 && view.shape[2] != 3 && view.shape[2] != 4) {
        throw std::invalid_argument("3D image must have 3 or 4 channels");
    }

    const std::size_t rows = view.shape[0];
    const std::size_t cols = view.shape[1];
    const std::size_t n = rows * cols;

    double int_scale = 1.0;
    if (view.dtype == WasmDType::UInt8) int_scale = 1.0 / 255.0;
    else if (view.dtype == WasmDType::UInt16) int_scale = 1.0 / 65535.0;
    else if (view.dtype == WasmDType::Int8) int_scale = 1.0 / 127.0;
    else if (view.dtype == WasmDType::Int16) int_scale = 1.0 / 32767.0;

    std::vector<double> gray(n);
    if (n > 0) {
        const auto vals = copy_cast_real<double>(view.ptr, view.n, view.dtype);
        if (view.shape.size() == 2) {
            for (std::size_t i = 0; i < n; ++i) {
                gray[i] = vals[i] * int_scale;
            }
        } else {
            const std::size_t c = view.shape[2];
            for (std::size_t i = 0; i < n; ++i) {
                const double* px = vals.data() + i * c;
                gray[i] = (0.2125 * px[0] + 0.7154 * px[1] + 0.0721 * px[2]) * int_scale;
            }
        }
    }

    const auto res = slimcv::detect_affine_regions(
        n > 0 ? gray.data() : nullptr,
        rows,
        cols,
        method,
        threshold,
        max_iters,
        sigma_init,
        static_cast<std::size_t>(max_regions));

    AffineRegionsWasmResult out;
    out.keypoints = WasmArray::create<double>({res.count, 2});
    out.shapes = WasmArray::create<double>({res.count, 2, 2});
    out.responses = WasmArray::create<double>({res.count});

    if (res.count > 0) {
        std::memcpy(out.keypoints.mut_ptr<double>(), res.keypoints.data(), res.keypoints.size() * sizeof(double));
        std::memcpy(out.shapes.mut_ptr<double>(), res.shapes.data(), res.shapes.size() * sizeof(double));
        std::memcpy(out.responses.mut_ptr<double>(), res.responses.data(), res.responses.size() * sizeof(double));
    }
    return out;
}

} // namespace

} // namespace slimcv::wasm::topo_affine_ext

EMSCRIPTEN_BINDINGS(slimcv_topo_affine_ext) {
    using namespace emscripten;
    using namespace slimcv::wasm::topo_affine_ext;

    value_object<PersistentHomologyWasmResult>("measure_PersistentHomologyResult")
        .field("pairs", &PersistentHomologyWasmResult::pairs)
        .field("offsets", &PersistentHomologyWasmResult::offsets);

    value_object<MedialAxis3DWasmResult>("morphology_MedialAxis3DResult")
        .field("skeleton", &MedialAxis3DWasmResult::skeleton)
        .field("distance", &MedialAxis3DWasmResult::distance)
        .field("has_distance", &MedialAxis3DWasmResult::has_distance);

    value_object<AffineRegionsWasmResult>("feature_AffineRegionsResult")
        .field("keypoints", &AffineRegionsWasmResult::keypoints)
        .field("shapes", &AffineRegionsWasmResult::shapes)
        .field("responses", &AffineRegionsWasmResult::responses);

    function("measure_persistent_homology", &measure_persistent_homology);
    function("measure_betti_numbers", &measure_betti_numbers);
    function("morphology_medial_axis_3d", &morphology_medial_axis_3d);
    function("feature_detect_affine_regions", &feature_detect_affine_regions);
}
