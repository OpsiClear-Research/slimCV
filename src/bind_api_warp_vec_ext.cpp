#include "bind_api_common.hpp"
#include "bind_pixel_type.hpp"
#include "slimcv/warp_vectorize.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace b = nanobind;
namespace sb = slimcv::bindings;
using namespace b::literals;

namespace {

sb::array prepare_image_input(b::handle obj) {
    auto arr = sb::as_array(obj);
    sb::check_array_storage_with_buffers(arr);
    if (!sb::is_native_byteorder(arr.dtype())) {
        arr = b::cast<sb::array>(arr.attr("astype")(arr.dtype().attr("newbyteorder")("=")));
    }
    arr = sb::prepare_aligned_c_array(arr, true, "unable to prepare contiguous image");
    if (arr.ndim() != 2 && arr.ndim() != 3) {
        throw b::value_error("image must have shape (H, W) or (H, W, C)");
    }
    const auto dt = arr.dtype();
    if (!std::strchr("biuf", dt.kind()) || dt.itemsize() > 8) {
        throw b::type_error("expected a real numeric image");
    }
    if (dt.num() == NPY_HALF) {
        arr = sb::as_c_array<float>(arr);
    } else if (dt.num() == NPY_LONGDOUBLE) {
        arr = sb::as_c_array<double>(arr);
    }
    if (arr.shape(0) <= 0 || arr.shape(1) <= 0 || (arr.ndim() == 3 && arr.shape(2) <= 0)) {
        throw b::value_error("image dimensions and channels must be positive");
    }
    return arr;
}

sb::array alloc_typed_image(const std::vector<Py_ssize_t>& shape, int typenum) {
    switch (typenum) {
        case NPY_BOOL: return sb::alloc_c_array<bool>(shape);
        case NPY_UBYTE: return sb::alloc_c_array<std::uint8_t>(shape);
        case NPY_BYTE: return sb::alloc_c_array<std::int8_t>(shape);
        case NPY_USHORT: return sb::alloc_c_array<std::uint16_t>(shape);
        case NPY_SHORT: return sb::alloc_c_array<std::int16_t>(shape);
        case NPY_UINT: return sb::alloc_c_array<std::uint32_t>(shape);
        case NPY_INT: return sb::alloc_c_array<std::int32_t>(shape);
        case NPY_ULONG:
            return (sizeof(unsigned long) == 4)
                ? sb::array(sb::alloc_c_array<std::uint32_t>(shape))
                : sb::array(sb::alloc_c_array<std::uint64_t>(shape));
        case NPY_LONG:
            return (sizeof(long) == 4)
                ? sb::array(sb::alloc_c_array<std::int32_t>(shape))
                : sb::array(sb::alloc_c_array<std::int64_t>(shape));
        case NPY_ULONGLONG: return sb::alloc_c_array<std::uint64_t>(shape);
        case NPY_LONGLONG: return sb::alloc_c_array<std::int64_t>(shape);
        case NPY_FLOAT: return sb::alloc_c_array<float>(shape);
        case NPY_DOUBLE: return sb::alloc_c_array<double>(shape);
        default:
            throw b::type_error("unsupported image dtype");
    }
}

std::vector<std::uint8_t> prepare_optional_mask_u8(
    b::handle mask_obj,
    Py_ssize_t expected_h,
    Py_ssize_t expected_w,
    const char* name) {
    auto raw = sb::as_array(mask_obj);
    sb::check_array_storage_with_buffers(raw);
    const char kind = raw.dtype().kind();
    if (!std::strchr("biuf", kind) || raw.dtype().itemsize() > 8) {
        throw b::type_error((std::string(name) + " must have boolean or real numeric dtype").c_str());
    }
    if (raw.ndim() != 2 || raw.shape(0) != expected_h || raw.shape(1) != expected_w) {
        throw b::value_error((std::string(name) + " must have shape (H, W) matching image").c_str());
    }
    static_assert(sizeof(bool) == 1);
    auto bm = sb::as_c_array<bool>(raw);
    const std::size_t n = static_cast<std::size_t>(expected_h) * static_cast<std::size_t>(expected_w);
    std::vector<std::uint8_t> out(n, 0);
    const auto* src = reinterpret_cast<const std::uint8_t*>(bm.data());
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = src[i] ? std::uint8_t{1} : std::uint8_t{0};
    }
    return out;
}

sb::array_t<double, sb::array::c_style> prepare_points_2d(
    b::handle obj,
    const char* name,
    bool allow_empty) {
    auto raw = sb::as_array(obj);
    sb::check_array_storage_with_buffers(raw);
    const char kind = raw.dtype().kind();
    if (!std::strchr("biuf", kind) || raw.dtype().itemsize() > 8) {
        throw b::type_error((std::string(name) + " must have real numeric dtype").c_str());
    }
    if (raw.ndim() != 2 || raw.shape(1) != 2) {
        throw b::value_error((std::string(name) + " must have shape (N, 2)").c_str());
    }
    if (!allow_empty && raw.shape(0) == 0) {
        throw b::value_error((std::string(name) + " must be non-empty").c_str());
    }
    return sb::as_c_array<double>(raw);
}

void append_to_all(b::module_& m, std::initializer_list<const char*> names) {
    if (!b::hasattr(m, "__all__")) {
        return;
    }
    b::object all_obj = m.attr("__all__");
    if (!b::isinstance<b::list>(all_obj)) {
        return;
    }
    b::list all = b::cast<b::list>(all_obj);
    for (const char* name : names) {
        b::str s(name);
        bool found = false;
        for (std::size_t i = 0; i < b::len(all); ++i) {
            if (all[i].equal(s)) {
                found = true;
                break;
            }
        }
        if (!found) {
            all.append(s);
        }
    }
}

sb::array seam_carve_py(
    b::handle image_obj,
    Py_ssize_t target_height,
    Py_ssize_t target_width,
    const std::string& energy_mode,
    b::handle protect_mask_obj,
    b::handle remove_mask_obj) {
    if (target_height <= 0 || target_width <= 0) {
        throw b::value_error("target_height and target_width must be positive");
    }
    const auto mode = slimcv::parse_seam_energy_mode(energy_mode);
    auto img = prepare_image_input(image_obj);
    const Py_ssize_t h_py = img.shape(0);
    const Py_ssize_t w_py = img.shape(1);
    const std::size_t h = static_cast<std::size_t>(h_py);
    const std::size_t w = static_cast<std::size_t>(w_py);
    const std::size_t ch = (img.ndim() == 3) ? static_cast<std::size_t>(img.shape(2)) : 1;
    const auto pt = sb::pixel_type(img.dtype());

    std::vector<std::uint8_t> pm;
    const std::uint8_t* pm_ptr = nullptr;
    if (!protect_mask_obj.is_none()) {
        pm = prepare_optional_mask_u8(protect_mask_obj, h_py, w_py, "protect_mask");
        pm_ptr = pm.data();
    }

    std::vector<std::uint8_t> rm;
    const std::uint8_t* rm_ptr = nullptr;
    if (!remove_mask_obj.is_none()) {
        rm = prepare_optional_mask_u8(remove_mask_obj, h_py, w_py, "remove_mask");
        rm_ptr = rm.data();
    }

    std::vector<Py_ssize_t> out_shape = (img.ndim() == 3)
        ? std::vector<Py_ssize_t>{target_height, target_width, img.shape(2)}
        : std::vector<Py_ssize_t>{target_height, target_width};
    auto out = alloc_typed_image(out_shape, img.dtype().num());
    const void* in_ptr = img.data();
    void* out_ptr = out.mutable_data();

    bool ok = false;
    {
        sb::optional_gil_release release(h * w >= 1024);
        ok = slimcv::seam_carve_into(
            in_ptr,
            out_ptr,
            pt,
            h,
            w,
            ch,
            static_cast<std::size_t>(target_height),
            static_cast<std::size_t>(target_width),
            mode,
            pm_ptr,
            rm_ptr);
    }
    if (!ok) {
        throw b::value_error("seam_carve failed");
    }
    return out;
}

sb::array warp_mls_py(
    b::handle image_obj,
    b::handle src_pts_obj,
    b::handle dst_pts_obj,
    const std::string& mode_str,
    double alpha,
    Py_ssize_t grid_step) {
    const auto mode = slimcv::parse_mls_mode(mode_str);
    if (!std::isfinite(alpha) || alpha <= 0.0) {
        throw b::value_error("alpha must be finite and positive");
    }
    if (grid_step < 1) {
        throw b::value_error("grid_step must be >= 1");
    }

    auto img = prepare_image_input(image_obj);
    auto src = prepare_points_2d(src_pts_obj, "src_pts", false);
    auto dst = prepare_points_2d(dst_pts_obj, "dst_pts", false);
    if (src.shape(0) != dst.shape(0)) {
        throw b::value_error("src_pts and dst_pts must have the same number of control points");
    }

    const std::size_t h = static_cast<std::size_t>(img.shape(0));
    const std::size_t w = static_cast<std::size_t>(img.shape(1));
    const std::size_t ch = (img.ndim() == 3) ? static_cast<std::size_t>(img.shape(2)) : 1;
    const std::size_t k = static_cast<std::size_t>(src.shape(0));
    const auto pt = sb::pixel_type(img.dtype());

    std::vector<Py_ssize_t> out_shape = (img.ndim() == 3)
        ? std::vector<Py_ssize_t>{img.shape(0), img.shape(1), img.shape(2)}
        : std::vector<Py_ssize_t>{img.shape(0), img.shape(1)};
    auto out = alloc_typed_image(out_shape, img.dtype().num());
    const void* in_ptr = img.data();
    void* out_ptr = out.mutable_data();
    const double* src_ptr = src.data();
    const double* dst_ptr = dst.data();

    bool ok = false;
    {
        sb::optional_gil_release release(h * w >= 2048);
        ok = slimcv::warp_mls_into(
            in_ptr,
            out_ptr,
            pt,
            h,
            w,
            ch,
            src_ptr,
            dst_ptr,
            k,
            mode,
            alpha,
            static_cast<std::size_t>(grid_step));
    }
    if (!ok) {
        throw b::value_error("warp_mls failed: ensure control points are finite");
    }
    return out;
}

b::list trace_contours_bezier_py(
    b::handle mask_obj,
    Py_ssize_t turdsize,
    double alphamax,
    double opttolerance) {
    if (turdsize < 0) {
        throw b::value_error("turdsize must be non-negative");
    }
    if (!std::isfinite(alphamax) || alphamax < 0.0) {
        throw b::value_error("alphamax must be finite and non-negative");
    }
    if (!std::isfinite(opttolerance) || opttolerance < 0.0) {
        throw b::value_error("opttolerance must be finite and non-negative");
    }

    auto raw = sb::as_array(mask_obj);
    sb::check_array_storage_with_buffers(raw);
    const char kind = raw.dtype().kind();
    if (!std::strchr("biuf", kind) || raw.dtype().itemsize() > 8) {
        throw b::type_error("mask must have boolean or real numeric dtype");
    }
    if (raw.ndim() != 2) {
        throw b::value_error("mask must be a 2D array");
    }

    const std::size_t h = static_cast<std::size_t>(raw.shape(0));
    const std::size_t w = static_cast<std::size_t>(raw.shape(1));
    static_assert(sizeof(bool) == 1);
    auto bm = sb::as_c_array<bool>(raw);
    const auto* mask_ptr = reinterpret_cast<const std::uint8_t*>(bm.data());

    std::vector<slimcv::BezierContour> contours;
    {
        sb::optional_gil_release release(h * w >= 4096);
        contours = slimcv::trace_contours_bezier(
            mask_ptr,
            h,
            w,
            static_cast<std::size_t>(turdsize),
            alphamax,
            opttolerance);
    }

    b::list out;
    for (const auto& c : contours) {
        const Py_ssize_t n_seg = static_cast<Py_ssize_t>(c.num_segments);
        auto arr = sb::alloc_c_array<double>({n_seg, Py_ssize_t{4}, Py_ssize_t{2}});
        if (n_seg > 0) {
            std::memcpy(arr.mutable_data(), c.control_points.data(), c.control_points.size() * sizeof(double));
        }
        out.append(std::move(arr));
    }
    return out;
}

sb::array constrained_delaunay_py(b::handle points_obj, b::handle edges_obj) {
    auto pts = prepare_points_2d(points_obj, "points", false);
    const std::size_t num_pts = static_cast<std::size_t>(pts.shape(0));
    const double* pts_ptr = pts.data();

    sb::array_t<std::int64_t, sb::array::c_style> edges_arr;
    const std::int64_t* edges_ptr = nullptr;
    std::size_t num_edges = 0;

    if (!edges_obj.is_none()) {
        auto eraw = sb::as_array(edges_obj);
        sb::check_array_storage_with_buffers(eraw);
        const char kind = eraw.dtype().kind();
        if (!std::strchr("iu", kind) || eraw.dtype().itemsize() > 8) {
            throw b::type_error("edges must have integer dtype");
        }
        if (eraw.ndim() != 2 || eraw.shape(1) != 2) {
            throw b::value_error("edges must have shape (E, 2)");
        }
        edges_arr = sb::as_c_array<std::int64_t>(eraw);
        num_edges = static_cast<std::size_t>(edges_arr.shape(0));
        edges_ptr = (num_edges > 0) ? edges_arr.data() : nullptr;
    }

    std::vector<std::int64_t> tris;
    {
        sb::optional_gil_release release(num_pts + num_edges >= 256);
        tris = slimcv::spatial::constrained_delaunay(pts_ptr, num_pts, edges_ptr, num_edges);
    }

    const Py_ssize_t n_tris = static_cast<Py_ssize_t>(tris.size() / 3);
    auto out = sb::alloc_c_array<std::int64_t>({n_tris, Py_ssize_t{3}});
    if (n_tris > 0) {
        std::memcpy(out.mutable_data(), tris.data(), tris.size() * sizeof(std::int64_t));
    }
    return out;
}

b::list offset_polygon_py(
    b::handle polygon_obj,
    double distance,
    const std::string& join_type_str,
    double miter_limit,
    Py_ssize_t arc_segments) {
    const auto jt = slimcv::spatial::parse_offset_join_type(join_type_str);
    if (arc_segments < 1) {
        throw b::value_error("arc_segments must be >= 1");
    }
    auto poly = prepare_points_2d(polygon_obj, "polygon", false);
    const std::size_t n = static_cast<std::size_t>(poly.shape(0));
    const double* ptr = poly.data();

    std::vector<std::vector<double>> rings;
    {
        sb::optional_gil_release release(n >= 128);
        rings = slimcv::spatial::offset_polygon(
            ptr,
            n,
            distance,
            jt,
            miter_limit,
            static_cast<std::size_t>(arc_segments));
    }

    b::list out;
    for (const auto& ring : rings) {
        const Py_ssize_t m = static_cast<Py_ssize_t>(ring.size() / 2);
        auto arr = sb::alloc_c_array<double>({m, Py_ssize_t{2}});
        if (m > 0) {
            std::memcpy(arr.mutable_data(), ring.data(), ring.size() * sizeof(double));
        }
        out.append(std::move(arr));
    }
    return out;
}

} // namespace

namespace slimcv::bind_api {

void register_transform_warp_vec_ext(nanobind::module_& m);
void register_spatial_cdt_offset_ext(nanobind::module_& m);

void register_transform_warp_vec_ext(nanobind::module_& m) {
    m.def(
        "seam_carve",
        &seam_carve_py,
        "image"_a,
        "target_height"_a,
        "target_width"_a,
        "energy_mode"_a = "forward",
        "protect_mask"_a = b::none(),
        "remove_mask"_a = b::none(),
        "Content-aware image resizing via DP seam carving (shrinking and multi-seam enlarging).");
    m.def(
        "warp_mls",
        &warp_mls_py,
        "image"_a,
        "src_pts"_a,
        "dst_pts"_a,
        "mode"_a = "rigid",
        "alpha"_a = 1.0,
        "grid_step"_a = 4,
        "Moving Least Squares image deformation ('affine', 'similarity', or 'rigid').");
    m.def(
        "trace_contours_bezier",
        &trace_contours_bezier_py,
        "mask"_a,
        "turdsize"_a = 2,
        "alphamax"_a = 1.0,
        "opttolerance"_a = 0.2,
        "Potrace-inspired binary mask contour vectorization returning closed (N_seg, 4, 2) cubic Bezier loops.");

    append_to_all(m, {"seam_carve", "warp_mls", "trace_contours_bezier"});

    static PyMethodDef transform_ext_defs[] = {
        SLIMCV_EXPOSE_SIGNATURE(
            seam_carve,
            "image, target_height, target_width, energy_mode='forward', protect_mask=None, remove_mask=None"),
        SLIMCV_EXPOSE_SIGNATURE(
            warp_mls,
            "image, src_pts, dst_pts, mode='rigid', alpha=1.0, grid_step=4"),
        SLIMCV_EXPOSE_SIGNATURE(
            trace_contours_bezier,
            "mask, turdsize=2, alphamax=1.0, opttolerance=0.2"),
    };
    for (auto& def : transform_ext_defs) {
        sb::expose_signature(m, def);
    }
}

void register_spatial_cdt_offset_ext(nanobind::module_& m) {
    m.def(
        "constrained_delaunay",
        &constrained_delaunay_py,
        "points"_a,
        "edges"_a = b::none(),
        "Exact-predicate 2D Constrained Delaunay Triangulation preserving constrained edges verbatim.");
    m.def(
        "offset_polygon",
        &offset_polygon_py,
        "polygon"_a,
        "distance"_a,
        "join_type"_a = "miter",
        "miter_limit"_a = 2.0,
        "arc_segments"_a = 8,
        "Robust 2D simple-polygon inward/outward offsetting returning simple boundary rings.");

    append_to_all(m, {"constrained_delaunay", "offset_polygon"});

    static PyMethodDef spatial_ext_defs[] = {
        SLIMCV_EXPOSE_SIGNATURE(constrained_delaunay, "points, edges=None"),
        SLIMCV_EXPOSE_SIGNATURE(
            offset_polygon,
            "polygon, distance, join_type='miter', miter_limit=2.0, arc_segments=8"),
    };
    for (auto& def : spatial_ext_defs) {
        sb::expose_signature(m, def);
    }
}

} // namespace slimcv::bind_api
