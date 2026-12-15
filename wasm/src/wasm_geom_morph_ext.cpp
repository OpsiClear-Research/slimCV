#include "wasm_ndarray.hpp"
#include "slimcv/morphology_chords.hpp"
#include "slimcv/parallel_scan.hpp"
#include "slimcv/spatial_geometry.hpp"

#include <emscripten/bind.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace slimcv::wasm::geom_morph_ext {
namespace sp = slimcv::spatial;

namespace {

slimcv::MorphologyMode parse_morph_mode(const std::string& mode) {
    if (mode == "reflect") return slimcv::MorphologyMode::reflect;
    if (mode == "constant") return slimcv::MorphologyMode::constant;
    if (mode == "nearest") return slimcv::MorphologyMode::nearest;
    if (mode == "mirror") return slimcv::MorphologyMode::mirror;
    if (mode == "wrap") return slimcv::MorphologyMode::wrap;
    if (mode == "max") return slimcv::MorphologyMode::maximum;
    if (mode == "min") return slimcv::MorphologyMode::minimum;
    if (mode == "ignore") return slimcv::MorphologyMode::ignore;
    throw std::invalid_argument("Unsupported morphology mode: " + mode);
}

std::vector<std::uint8_t> to_binary_u8(const WasmInputView& view) {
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
    const auto f64 = view_as_const<double>(view);
    for (std::size_t i = 0; i < view.n; ++i) {
        out[i] = (f64[i] != 0.0) ? 1 : 0;
    }
    return out;
}

WasmArray chord_morph_impl(
    std::uintptr_t img_ptr,
    int img_dt,
    const std::vector<double>& img_sh,
    std::uintptr_t fp_ptr,
    int fp_dt,
    const std::vector<double>& fp_sh,
    const std::string& mode_str,
    double cval,
    bool erode) {
    const auto mode = parse_morph_mode(mode_str);
    const auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    if (iv.shape.empty()) {
        throw std::invalid_argument("chord morphology requires a non-scalar image");
    }
    const auto fv = WasmInputView::from_wasm_heap(fp_ptr, fp_dt, fp_sh);
    if (fv.shape.size() != iv.shape.size()) {
        throw std::invalid_argument("footprint and image must have the same rank");
    }
    const std::vector<std::uint8_t> fp_u8 = to_binary_u8(fv);
    const PixelType pt = to_pixel_type(iv.dtype);
    WasmArray out(iv.dtype, iv.shape);
    slimcv::chord_morphology_into(
        iv.ptr, out.bytes.data(), pt, iv.shape,
        fp_u8.empty() ? nullptr : fp_u8.data(), fv.shape,
        erode, mode, cval);
    return out;
}

WasmArray morphology_chord_erosion(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    std::uintptr_t fp_ptr, int fp_dt, const std::vector<double>& fp_sh,
    const std::string& mode_str, double cval) {
    return chord_morph_impl(img_ptr, img_dt, img_sh, fp_ptr, fp_dt, fp_sh, mode_str, cval, true);
}

WasmArray morphology_chord_dilation(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    std::uintptr_t fp_ptr, int fp_dt, const std::vector<double>& fp_sh,
    const std::string& mode_str, double cval) {
    return chord_morph_impl(img_ptr, img_dt, img_sh, fp_ptr, fp_dt, fp_sh, mode_str, cval, false);
}

WasmArray morphology_hit_or_miss(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    std::uintptr_t s1_ptr, int s1_dt, const std::vector<double>& s1_sh,
    std::uintptr_t s2_ptr, int s2_dt, const std::vector<double>& s2_sh,
    bool has_s2) {
    const auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    if (iv.shape.empty()) {
        throw std::invalid_argument("hit_or_miss requires a non-scalar image");
    }
    const auto s1v = WasmInputView::from_wasm_heap(s1_ptr, s1_dt, s1_sh);
    if (s1v.shape.size() != iv.shape.size()) {
        throw std::invalid_argument("structure1 and image must have the same rank");
    }
    const auto img_u8 = to_binary_u8(iv);
    const auto s1_u8 = to_binary_u8(s1v);

    std::vector<std::uint8_t> s2_u8;
    std::vector<std::size_t> s2_shape;
    if (has_s2) {
        const auto s2v = WasmInputView::from_wasm_heap(s2_ptr, s2_dt, s2_sh);
        if (s2v.shape.size() != iv.shape.size()) {
            throw std::invalid_argument("structure2 and image must have the same rank");
        }
        s2_u8 = to_binary_u8(s2v);
        s2_shape = s2v.shape;
    }

    WasmArray out(WasmDType::Bool, iv.shape);
    slimcv::hit_or_miss_into(
        img_u8.empty() ? nullptr : img_u8.data(),
        out.mut_ptr<std::uint8_t>(),
        iv.shape,
        s1_u8.empty() ? nullptr : s1_u8.data(),
        s1v.shape,
        has_s2 && !s2_u8.empty() ? s2_u8.data() : nullptr,
        s2_shape);
    return out;
}

WasmArray nonflat_morph_impl(
    std::uintptr_t img_ptr,
    int img_dt,
    const std::vector<double>& img_sh,
    std::uintptr_t se_ptr,
    int se_dt,
    const std::vector<double>& se_sh,
    const std::string& mode_str,
    double cval,
    bool erode) {
    const auto mode = parse_morph_mode(mode_str);
    const auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    if (iv.shape.empty()) {
        throw std::invalid_argument("nonflat morphology requires a non-scalar image");
    }
    const auto sev = WasmInputView::from_wasm_heap(se_ptr, se_dt, se_sh);
    if (sev.shape.size() != iv.shape.size()) {
        throw std::invalid_argument("structuring_element and image must have the same rank");
    }
    const auto se_f64 = view_as_const<double>(sev);
    const PixelType pt = to_pixel_type(iv.dtype);
    WasmArray out(iv.dtype, iv.shape);
    slimcv::nonflat_morphology_into(
        iv.ptr, out.bytes.data(), pt, iv.shape,
        se_f64.data(), sev.shape,
        erode, mode, cval);
    return out;
}

WasmArray morphology_nonflat_erosion(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    std::uintptr_t se_ptr, int se_dt, const std::vector<double>& se_sh,
    const std::string& mode_str, double cval) {
    return nonflat_morph_impl(img_ptr, img_dt, img_sh, se_ptr, se_dt, se_sh, mode_str, cval, true);
}

WasmArray morphology_nonflat_dilation(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    std::uintptr_t se_ptr, int se_dt, const std::vector<double>& se_sh,
    const std::string& mode_str, double cval) {
    return nonflat_morph_impl(img_ptr, img_dt, img_sh, se_ptr, se_dt, se_sh, mode_str, cval, false);
}

WasmArray transform_tilted_integral_image(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh) {
    const auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    if (iv.shape.size() != 2) {
        throw std::invalid_argument("tilted_integral_image requires a 2D image");
    }
    const std::size_t rows = iv.shape[0];
    const std::size_t cols = iv.shape[1];
    const PixelType pt = to_pixel_type(iv.dtype);
    WasmArray out = WasmArray::create<double>({rows + 1, cols + 2});
    slimcv::tilted_integral_image_into(iv.ptr, out.mut_ptr<double>(), pt, rows, cols);
    return out;
}

std::vector<WasmArray> exposure_histogram_nd(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    const std::vector<double>& bins_js,
    const std::vector<double>& ranges_flat,
    bool has_ranges,
    std::uintptr_t mask_ptr, int mask_dt, const std::vector<double>& mask_sh,
    bool has_mask,
    bool density) {
    const auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    if (iv.shape.empty()) {
        throw std::invalid_argument("histogram_nd requires a non-scalar array");
    }
    const PixelType pt = to_pixel_type(iv.dtype);

    std::size_t dims = 1;
    std::size_t num_samples = iv.n;
    std::vector<std::size_t> spatial_shape;
    if (iv.shape.size() == 1) {
        dims = 1;
        spatial_shape = {iv.shape[0]};
    } else if (iv.shape.size() == 2) {
        const std::size_t cols = iv.shape[1];
        bool as_samples = false;
        if (cols > 1 && (bins_js.size() == cols || (has_ranges && ranges_flat.size() == 2 * cols))) {
            as_samples = true;
        }
        if (has_mask && mask_sh.size() == 1 && static_cast<std::size_t>(mask_sh[0]) == iv.shape[0]) {
            as_samples = true;
        }
        if (as_samples) {
            dims = cols;
            num_samples = iv.shape[0];
            spatial_shape = {iv.shape[0]};
        } else {
            dims = 1;
            spatial_shape = {iv.shape[0], iv.shape[1]};
        }
    } else {
        dims = iv.shape.back();
        if (dims == 0) {
            throw std::invalid_argument("channel dimension must be positive");
        }
        num_samples = iv.n / dims;
        spatial_shape.assign(iv.shape.begin(), iv.shape.end() - 1);
    }

    std::vector<std::size_t> bins(dims);
    if (bins_js.size() == 1) {
        if (bins_js[0] <= 0.0) throw std::invalid_argument("bins must be positive");
        std::fill(bins.begin(), bins.end(), static_cast<std::size_t>(bins_js[0]));
    } else if (bins_js.size() == dims) {
        for (std::size_t d = 0; d < dims; ++d) {
            if (bins_js[d] <= 0.0) throw std::invalid_argument("bins must be positive");
            bins[d] = static_cast<std::size_t>(bins_js[d]);
        }
    } else {
        throw std::invalid_argument("bins length must be 1 or match feature dimension");
    }

    std::vector<std::pair<double, double>> ranges;
    if (has_ranges) {
        if (ranges_flat.size() != 2 * dims) {
            throw std::invalid_argument("ranges_flat length must be 2 * dims");
        }
        ranges.reserve(dims);
        for (std::size_t d = 0; d < dims; ++d) {
            ranges.emplace_back(ranges_flat[2 * d], ranges_flat[2 * d + 1]);
        }
    }

    std::vector<std::uint8_t> mask_u8;
    if (has_mask) {
        const auto mv = WasmInputView::from_wasm_heap(mask_ptr, mask_dt, mask_sh);
        if (mv.shape != spatial_shape) {
            throw std::invalid_argument("mask shape does not match spatial shape");
        }
        mask_u8 = to_binary_u8(mv);
    }

    const auto res = slimcv::histogram_nd_typed(
        iv.ptr, pt, num_samples, dims, bins,
        has_ranges ? &ranges : nullptr,
        has_mask && !mask_u8.empty() ? mask_u8.data() : nullptr,
        density);

    std::vector<WasmArray> out;
    out.reserve(1 + dims);
    WasmArray hist_arr = WasmArray::create<double>(res.bins);
    if (!res.hist.empty()) {
        std::memcpy(hist_arr.mut_ptr<double>(), res.hist.data(), res.hist.size() * sizeof(double));
    }
    out.push_back(std::move(hist_arr));

    for (std::size_t d = 0; d < dims; ++d) {
        WasmArray edge_arr = WasmArray::create<double>({res.edges[d].size()});
        std::memcpy(edge_arr.mut_ptr<double>(), res.edges[d].data(), res.edges[d].size() * sizeof(double));
        out.push_back(std::move(edge_arr));
    }
    return out;
}

WasmArray exposure_backproject_histogram(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    std::uintptr_t hist_ptr, int hist_dt, const std::vector<double>& hist_sh,
    const std::vector<double>& ranges_flat,
    bool has_ranges,
    double scale) {
    const auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    const auto hv = WasmInputView::from_wasm_heap(hist_ptr, hist_dt, hist_sh);
    if (hv.shape.empty()) {
        throw std::invalid_argument("hist must have at least 1 dimension");
    }
    const std::size_t dims = hv.shape.size();
    std::size_t rows = 0;
    std::size_t cols = 0;
    if (iv.shape.size() == 2 && dims == 1) {
        rows = iv.shape[0];
        cols = iv.shape[1];
    } else if (iv.shape.size() == 3 && iv.shape[2] == dims) {
        rows = iv.shape[0];
        cols = iv.shape[1];
    } else {
        throw std::invalid_argument("image shape and hist dimensions are incompatible");
    }

    std::vector<std::pair<double, double>> ranges;
    if (has_ranges) {
        if (ranges_flat.size() != 2 * dims) {
            throw std::invalid_argument("ranges_flat length must be 2 * dims");
        }
        ranges.reserve(dims);
        for (std::size_t d = 0; d < dims; ++d) {
            ranges.emplace_back(ranges_flat[2 * d], ranges_flat[2 * d + 1]);
        }
    }

    const auto h_f64 = view_as_const<double>(hv);
    const PixelType pt = to_pixel_type(iv.dtype);
    WasmArray out = WasmArray::create<double>({rows, cols});
    slimcv::backproject_histogram_typed(
        iv.ptr, pt, rows * cols, dims,
        h_f64.data(), hv.shape,
        has_ranges ? &ranges : nullptr,
        scale, out.mut_ptr<double>());
    return out;
}

} // namespace

class WasmDelaunay {
public:
    WasmDelaunay(std::uintptr_t ptr, int dt, const std::vector<double>& sh) {
        const auto v = WasmInputView::from_wasm_heap(ptr, dt, sh);
        if (v.shape.size() != 2 || v.shape[1] != 2) {
            throw std::invalid_argument("Delaunay points must have shape (N, 2)");
        }
        const auto f64 = view_as_const<double>(v);
        del_ = std::make_unique<sp::Delaunay2D>(f64.data(), v.shape[0]);
    }

    WasmArray simplices() const {
        const std::size_t m = del_->num_simplices();
        WasmArray out = WasmArray::create<std::int32_t>({m, 3});
        auto* dst = out.mut_ptr<std::int32_t>();
        const auto& src = del_->simplices();
        for (std::size_t i = 0; i < src.size(); ++i) {
            dst[i] = static_cast<std::int32_t>(src[i]);
        }
        return out;
    }

    WasmArray neighbors() const {
        const std::size_t m = del_->num_simplices();
        WasmArray out = WasmArray::create<std::int32_t>({m, 3});
        auto* dst = out.mut_ptr<std::int32_t>();
        const auto& src = del_->neighbors();
        for (std::size_t i = 0; i < src.size(); ++i) {
            dst[i] = static_cast<std::int32_t>(src[i]);
        }
        return out;
    }

    WasmArray points() const {
        const std::size_t n = del_->num_points();
        WasmArray out = WasmArray::create<double>({n, 2});
        if (n > 0) {
            std::memcpy(out.mut_ptr<double>(), del_->points().data(), del_->points().size() * sizeof(double));
        }
        return out;
    }

    WasmArray find_simplex(std::uintptr_t ptr, int dt, const std::vector<double>& sh) const {
        const auto v = WasmInputView::from_wasm_heap(ptr, dt, sh);
        if (v.shape.size() != 2 || v.shape[1] != 2) {
            throw std::invalid_argument("query_points must have shape (Q, 2)");
        }
        const auto f64 = view_as_const<double>(v);
        const std::size_t nq = v.shape[0];
        std::vector<std::int64_t> tmp(nq);
        del_->find_simplex(f64.data(), nq, tmp.data());
        WasmArray out = WasmArray::create<std::int32_t>({nq});
        auto* dst = out.mut_ptr<std::int32_t>();
        for (std::size_t i = 0; i < nq; ++i) {
            dst[i] = static_cast<std::int32_t>(tmp[i]);
        }
        return out;
    }

    int num_simplices() const { return static_cast<int>(del_->num_simplices()); }
    int num_points() const { return static_cast<int>(del_->num_points()); }

private:
    std::unique_ptr<sp::Delaunay2D> del_;
};

class WasmVoronoi {
public:
    WasmVoronoi(std::uintptr_t ptr, int dt, const std::vector<double>& sh) {
        const auto v = WasmInputView::from_wasm_heap(ptr, dt, sh);
        if (v.shape.size() != 2 || v.shape[1] != 2) {
            throw std::invalid_argument("Voronoi points must have shape (N, 2)");
        }
        const auto f64 = view_as_const<double>(v);
        vor_ = std::make_unique<sp::Voronoi2D>(f64.data(), v.shape[0]);
    }

    WasmArray vertices() const {
        const std::size_t nv = vor_->num_vertices();
        WasmArray out = WasmArray::create<double>({nv, 2});
        if (nv > 0) {
            std::memcpy(out.mut_ptr<double>(), vor_->vertices().data(), vor_->vertices().size() * sizeof(double));
        }
        return out;
    }

    WasmArray points() const {
        const std::size_t n = vor_->num_points();
        WasmArray out = WasmArray::create<double>({n, 2});
        if (n > 0) {
            std::memcpy(out.mut_ptr<double>(), vor_->points().data(), vor_->points().size() * sizeof(double));
        }
        return out;
    }

    WasmArray ridge_points() const {
        const std::size_t nr = vor_->num_ridges();
        WasmArray out = WasmArray::create<std::int32_t>({nr, 2});
        auto* dst = out.mut_ptr<std::int32_t>();
        const auto& src = vor_->ridge_points();
        for (std::size_t i = 0; i < src.size(); ++i) {
            dst[i] = static_cast<std::int32_t>(src[i]);
        }
        return out;
    }

    WasmArray ridge_vertices() const {
        const std::size_t nr = vor_->num_ridges();
        WasmArray out = WasmArray::create<std::int32_t>({nr, 2});
        auto* dst = out.mut_ptr<std::int32_t>();
        const auto& rv = vor_->ridge_vertices();
        for (std::size_t i = 0; i < nr; ++i) {
            dst[2 * i] = static_cast<std::int32_t>(rv[i][0]);
            dst[2 * i + 1] = static_cast<std::int32_t>(rv[i][1]);
        }
        return out;
    }

    std::vector<WasmArray> regions_csr() const {
        const auto& regs = vor_->regions();
        const std::size_t n = regs.size();
        std::size_t total = 0;
        for (const auto& r : regs) {
            total += r.size();
        }
        WasmArray offsets = WasmArray::create<std::int32_t>({n + 1});
        WasmArray indices = WasmArray::create<std::int32_t>({total});
        auto* off_ptr = offsets.mut_ptr<std::int32_t>();
        auto* idx_ptr = indices.mut_ptr<std::int32_t>();
        std::size_t cursor = 0;
        for (std::size_t i = 0; i < n; ++i) {
            off_ptr[i] = static_cast<std::int32_t>(cursor);
            for (std::int64_t v : regs[i]) {
                idx_ptr[cursor++] = static_cast<std::int32_t>(v);
            }
        }
        off_ptr[n] = static_cast<std::int32_t>(cursor);
        std::vector<WasmArray> out;
        out.push_back(std::move(offsets));
        out.push_back(std::move(indices));
        return out;
    }

    int num_vertices() const { return static_cast<int>(vor_->num_vertices()); }
    int num_ridges() const { return static_cast<int>(vor_->num_ridges()); }
    int num_points() const { return static_cast<int>(vor_->num_points()); }

private:
    std::unique_ptr<sp::Voronoi2D> vor_;
};

class WasmConvexHull {
public:
    WasmConvexHull(std::uintptr_t ptr, int dt, const std::vector<double>& sh) {
        const auto v = WasmInputView::from_wasm_heap(ptr, dt, sh);
        if (v.shape.size() != 2 || (v.shape[1] != 2 && v.shape[1] != 3)) {
            throw std::invalid_argument("ConvexHull points must have shape (N, 2) or (N, 3)");
        }
        const auto f64 = view_as_const<double>(v);
        hull_ = std::make_unique<sp::ConvexHullND>(f64.data(), v.shape[0], v.shape[1]);
    }

    WasmArray vertices() const {
        const std::size_t nv = hull_->vertices().size();
        WasmArray out = WasmArray::create<std::int32_t>({nv});
        auto* dst = out.mut_ptr<std::int32_t>();
        const auto& src = hull_->vertices();
        for (std::size_t i = 0; i < nv; ++i) {
            dst[i] = static_cast<std::int32_t>(src[i]);
        }
        return out;
    }

    WasmArray simplices() const {
        const std::size_t nf = hull_->num_simplices();
        const std::size_t d = hull_->dim();
        WasmArray out = WasmArray::create<std::int32_t>({nf, d});
        auto* dst = out.mut_ptr<std::int32_t>();
        const auto& src = hull_->simplices();
        for (std::size_t i = 0; i < src.size(); ++i) {
            dst[i] = static_cast<std::int32_t>(src[i]);
        }
        return out;
    }

    WasmArray points() const {
        const std::size_t n = hull_->num_points();
        const std::size_t d = hull_->dim();
        WasmArray out = WasmArray::create<double>({n, d});
        if (n > 0) {
            std::memcpy(out.mut_ptr<double>(), hull_->points().data(), hull_->points().size() * sizeof(double));
        }
        return out;
    }

    double volume() const { return hull_->volume(); }
    double area() const { return hull_->area(); }
    int dim() const { return static_cast<int>(hull_->dim()); }

private:
    std::unique_ptr<sp::ConvexHullND> hull_;
};

} // namespace slimcv::wasm::geom_morph_ext

EMSCRIPTEN_BINDINGS(slimcv_geom_morph_ext) {
    using namespace emscripten;
    using namespace slimcv::wasm::geom_morph_ext;

    class_<WasmDelaunay>("SpatialDelaunay")
        .constructor<std::uintptr_t, int, const std::vector<double>&>()
        .function("simplices", &WasmDelaunay::simplices)
        .function("neighbors", &WasmDelaunay::neighbors)
        .function("points", &WasmDelaunay::points)
        .function("findSimplex", &WasmDelaunay::find_simplex)
        .function("numSimplices", &WasmDelaunay::num_simplices)
        .function("numPoints", &WasmDelaunay::num_points);

    class_<WasmVoronoi>("SpatialVoronoi")
        .constructor<std::uintptr_t, int, const std::vector<double>&>()
        .function("vertices", &WasmVoronoi::vertices)
        .function("points", &WasmVoronoi::points)
        .function("ridgePoints", &WasmVoronoi::ridge_points)
        .function("ridgeVertices", &WasmVoronoi::ridge_vertices)
        .function("regionsCsr", &WasmVoronoi::regions_csr)
        .function("numVertices", &WasmVoronoi::num_vertices)
        .function("numRidges", &WasmVoronoi::num_ridges)
        .function("numPoints", &WasmVoronoi::num_points);

    class_<WasmConvexHull>("SpatialConvexHull")
        .constructor<std::uintptr_t, int, const std::vector<double>&>()
        .function("vertices", &WasmConvexHull::vertices)
        .function("simplices", &WasmConvexHull::simplices)
        .function("points", &WasmConvexHull::points)
        .function("volume", &WasmConvexHull::volume)
        .function("area", &WasmConvexHull::area)
        .function("dim", &WasmConvexHull::dim);

    function("morphology_chord_erosion", &morphology_chord_erosion);
    function("morphology_chord_dilation", &morphology_chord_dilation);
    function("morphology_hit_or_miss", &morphology_hit_or_miss);
    function("morphology_nonflat_erosion", &morphology_nonflat_erosion);
    function("morphology_nonflat_dilation", &morphology_nonflat_dilation);
    function("transform_tilted_integral_image", &transform_tilted_integral_image);
    function("exposure_histogram_nd", &exposure_histogram_nd);
    function("exposure_backproject_histogram", &exposure_backproject_histogram);
}
