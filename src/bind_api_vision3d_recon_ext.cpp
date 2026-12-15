#include "bind_api_common.hpp"
#include "slimcv/vision3d_recon.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;
namespace b = slimcv::bindings;
namespace v3d = slimcv::vision3d;

namespace {

void ensure_real_numeric(const b::array& arr, const char* name) {
    const char kind = arr.dtype().kind();
    if (kind != 'f' && kind != 'i' && kind != 'u' && kind != 'b') {
        throw nb::type_error((std::string(name) + " must have a real numeric dtype").c_str());
    }
}

void ensure_nx3(const b::array& arr, const char* name) {
    if (arr.ndim() != 2 || arr.shape(1) != 3) {
        throw nb::value_error((std::string(name) + " must have shape (N, 3)").c_str());
    }
}

nb::object vec_to_1d_f64(const std::vector<double>& v) {
    auto out = b::alloc_c_array<double>({static_cast<Py_ssize_t>(v.size())});
    if (!v.empty()) {
        std::memcpy(out.mutable_data(), v.data(), v.size() * sizeof(double));
    }
    return nb::cast<nb::object>(out);
}

nb::object vec_to_2d_f64(const std::vector<double>& v, Py_ssize_t rows, Py_ssize_t cols) {
    auto out = b::alloc_c_array<double>({rows, cols});
    if (!v.empty()) {
        std::memcpy(out.mutable_data(), v.data(), v.size() * sizeof(double));
    }
    return nb::cast<nb::object>(out);
}

nb::object vec_to_3d_f64(const std::vector<double>& v, Py_ssize_t d0, Py_ssize_t d1, Py_ssize_t d2) {
    auto out = b::alloc_c_array<double>({d0, d1, d2});
    if (!v.empty()) {
        std::memcpy(out.mutable_data(), v.data(), v.size() * sizeof(double));
    }
    return nb::cast<nb::object>(out);
}

nb::object vec_to_2d_i64(const std::vector<std::int64_t>& v, Py_ssize_t rows, Py_ssize_t cols) {
    auto out = b::alloc_c_array<std::int64_t>({rows, cols});
    if (!v.empty()) {
        std::memcpy(out.mutable_data(), v.data(), v.size() * sizeof(std::int64_t));
    }
    return nb::cast<nb::object>(out);
}

b::array native_contiguous(nb::handle obj) {
    auto a = b::as_array(obj);
    b::check_array_storage_with_buffers(a);
    if (!b::is_native_byteorder(a.dtype())) {
        a = nb::cast<b::array>(a.attr("astype")(a.dtype().attr("newbyteorder")("=")));
    }
    return b::prepare_aligned_c_array(a, true, "unable to prepare contiguous array");
}

std::vector<double> to_normalized_gray(const b::array& raw_img, std::size_t& out_h, std::size_t& out_w) {
    if (raw_img.ndim() != 2 && raw_img.ndim() != 3) {
        throw nb::value_error("each image must have shape (H, W) or (H, W, C)");
    }
    ensure_real_numeric(raw_img, "images");
    const std::size_t h = static_cast<std::size_t>(raw_img.shape(0));
    const std::size_t w = static_cast<std::size_t>(raw_img.shape(1));
    const std::size_t ch = (raw_img.ndim() == 3) ? static_cast<std::size_t>(raw_img.shape(2)) : 1;
    if (h == 0 || w == 0 || ch == 0) {
        throw nb::value_error("images must have non-zero spatial and channel dimensions");
    }

    const int dt_num = raw_img.dtype().num();
    double scale = 1.0;
    if (dt_num == NPY_UBYTE) {
        scale = 1.0 / 255.0;
    } else if (dt_num == NPY_USHORT) {
        scale = 1.0 / 65535.0;
    }

    auto f64 = b::as_c_array<double>(raw_img);
    const double* src = f64.data();
    const std::size_t npix = h * w;
    std::vector<double> gray(npix);

    if (ch == 1) {
        for (std::size_t i = 0; i < npix; ++i) {
            const double val = src[i] * scale;
            if (!std::isfinite(val)) {
                throw nb::value_error("images must contain only finite values");
            }
            gray[i] = val;
        }
    } else if (ch >= 3) {
        for (std::size_t i = 0; i < npix; ++i) {
            const double r = src[i * ch + 0] * scale;
            const double g = src[i * ch + 1] * scale;
            const double b_ch = src[i * ch + 2] * scale;
            if (!std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b_ch)) {
                throw nb::value_error("images must contain only finite values");
            }
            gray[i] = 0.299 * r + 0.587 * g + 0.114 * b_ch;
        }
    } else {
        // ch == 2
        for (std::size_t i = 0; i < npix; ++i) {
            const double c0 = src[i * 2 + 0] * scale;
            const double c1 = src[i * 2 + 1] * scale;
            if (!std::isfinite(c0) || !std::isfinite(c1)) {
                throw nb::value_error("images must contain only finite values");
            }
            gray[i] = 0.5 * (c0 + c1);
        }
    }

    out_h = h;
    out_w = w;
    return gray;
}

nb::tuple py_poisson_surface_reconstruction(
    nb::handle points_obj,
    nb::handle normals_obj,
    int depth,
    double point_weight,
    double scale) {
    auto p_raw = b::as_array(points_obj, 2);
    auto n_raw = b::as_array(normals_obj, 2);
    ensure_real_numeric(p_raw, "points");
    ensure_real_numeric(n_raw, "normals");
    ensure_nx3(p_raw, "points");
    ensure_nx3(n_raw, "normals");
    if (p_raw.shape(0) != n_raw.shape(0)) {
        throw nb::value_error("normals must have the same number of rows as points");
    }

    auto p_arr = b::as_c_array<double>(p_raw);
    auto n_arr = b::as_c_array<double>(n_raw);
    const double* pp = p_arr.data();
    const double* np_ = n_arr.data();
    const auto n_pts = static_cast<std::size_t>(p_arr.shape(0));

    v3d::PoissonMeshResult res;
    {
        nb::gil_scoped_release release;
        res = v3d::poisson_surface_reconstruction(pp, n_pts, np_, depth, point_weight, scale);
    }

    const auto nv = static_cast<Py_ssize_t>(res.vertices.size() / 3);
    const auto nf = static_cast<Py_ssize_t>(res.faces.size() / 3);
    return nb::make_tuple(
        vec_to_2d_f64(res.vertices, nv, 3),
        vec_to_2d_i64(res.faces, nf, 3),
        vec_to_1d_f64(res.densities));
}

nb::tuple py_ball_pivoting_mesh(
    nb::handle points_obj,
    nb::handle normals_obj,
    nb::handle radii_obj) {
    auto p_raw = b::as_array(points_obj, 2);
    auto n_raw = b::as_array(normals_obj, 2);
    ensure_real_numeric(p_raw, "points");
    ensure_real_numeric(n_raw, "normals");
    ensure_nx3(p_raw, "points");
    ensure_nx3(n_raw, "normals");
    if (p_raw.shape(0) != n_raw.shape(0)) {
        throw nb::value_error("normals must have the same number of rows as points");
    }

    auto r_raw = b::as_array(radii_obj, 1);
    ensure_real_numeric(r_raw, "radii");
    if (r_raw.ndim() != 1 || r_raw.shape(0) < 1) {
        throw nb::value_error("radii must be a non-empty 1D sequence of positive floats");
    }

    auto p_arr = b::as_c_array<double>(p_raw);
    auto n_arr = b::as_c_array<double>(n_raw);
    auto r_arr = b::as_c_array<double>(r_raw);
    const double* pp = p_arr.data();
    const double* np_ = n_arr.data();
    const double* rp = r_arr.data();
    const auto n_pts = static_cast<std::size_t>(p_arr.shape(0));
    const auto n_rad = static_cast<std::size_t>(r_arr.shape(0));

    v3d::BpaMeshResult res;
    {
        nb::gil_scoped_release release;
        res = v3d::ball_pivoting_mesh(pp, n_pts, np_, rp, n_rad);
    }

    const auto nv = static_cast<Py_ssize_t>(res.vertices.size() / 3);
    const auto nf = static_cast<Py_ssize_t>(res.faces.size() / 3);
    return nb::make_tuple(
        vec_to_2d_f64(res.vertices, nv, 3),
        vec_to_2d_i64(res.faces, nf, 3));
}

nb::tuple py_patchmatch_mvs(
    nb::handle images_obj,
    nb::handle intrinsics_obj,
    nb::handle poses_obj,
    double depth_min,
    double depth_max,
    Py_ssize_t ref_index,
    int window_radius,
    int iterations,
    bool geometric_consistency) {
    std::vector<b::array> raw_imgs;
    if (PyArray_Check(images_obj.ptr())) {
        auto arr = native_contiguous(images_obj);
        if (arr.ndim() != 3 && arr.ndim() != 4) {
            throw nb::value_error("stacked images array must be 3D (M, H, W) or 4D (M, H, W, C)");
        }
        const Py_ssize_t m = arr.shape(0);
        raw_imgs.reserve(static_cast<std::size_t>(m));
        for (Py_ssize_t i = 0; i < m; ++i) {
            raw_imgs.push_back(native_contiguous(arr[i]));
        }
    } else {
        auto seq = b::snapshot_sequence_tuple(images_obj, "images must be a sequence of arrays");
        raw_imgs.reserve(seq.size());
        for (nb::handle item : seq) {
            raw_imgs.push_back(native_contiguous(item));
        }
    }

    const std::size_t m = raw_imgs.size();
    if (m < 2) {
        throw nb::value_error("patchmatch_mvs requires at least 2 images");
    }
    if (ref_index < 0 || static_cast<std::size_t>(ref_index) >= m) {
        throw nb::value_error("ref_index out of range");
    }

    auto k_raw = b::as_array(intrinsics_obj, 3);
    ensure_real_numeric(k_raw, "intrinsics");
    if (k_raw.ndim() != 3 ||
        static_cast<std::size_t>(k_raw.shape(0)) != m ||
        k_raw.shape(1) != 3 ||
        k_raw.shape(2) != 3) {
        throw nb::value_error("intrinsics must have shape (M, 3, 3)");
    }

    auto p_raw = b::as_array(poses_obj, 3);
    ensure_real_numeric(p_raw, "poses");
    if (p_raw.ndim() != 3 ||
        static_cast<std::size_t>(p_raw.shape(0)) != m ||
        p_raw.shape(1) != 4 ||
        p_raw.shape(2) != 4) {
        throw nb::value_error("poses must have shape (M, 4, 4)");
    }

    std::vector<std::vector<double>> gray_storage(m);
    std::vector<v3d::MvsImageView> views(m);
    for (std::size_t i = 0; i < m; ++i) {
        std::size_t ih = 0;
        std::size_t iw = 0;
        gray_storage[i] = to_normalized_gray(raw_imgs[i], ih, iw);
        views[i] = v3d::MvsImageView{gray_storage[i].data(), ih, iw};
    }

    auto k_arr = b::as_c_array<double>(k_raw);
    auto p_arr = b::as_c_array<double>(p_raw);
    const double* k_ptr = k_arr.data();
    const double* p_ptr = p_arr.data();

    v3d::PatchMatchMvsResult res;
    {
        nb::gil_scoped_release release;
        res = v3d::patchmatch_mvs(
            views, k_ptr, p_ptr,
            depth_min, depth_max,
            static_cast<std::size_t>(ref_index),
            window_radius, iterations, geometric_consistency);
    }

    const auto h = static_cast<Py_ssize_t>(res.height);
    const auto w = static_cast<Py_ssize_t>(res.width);
    return nb::make_tuple(
        vec_to_2d_f64(res.depth, h, w),
        vec_to_3d_f64(res.normals, h, w, 3),
        vec_to_2d_f64(res.confidence, h, w));
}

}  // namespace

void bind_recon_vision3d(nanobind::module_& sub, nanobind::list& names) {
    sub.def(
        "poisson_surface_reconstruction",
        &py_poisson_surface_reconstruction,
        "points"_a,
        "normals"_a,
        "depth"_a = 6,
        "point_weight"_a = 4.0,
        "scale"_a = 1.1,
        "Screened Poisson surface reconstruction returning (vertices, faces, densities).");

    sub.def(
        "ball_pivoting_mesh",
        &py_ball_pivoting_mesh,
        "points"_a,
        "normals"_a,
        "radii"_a,
        "Multi-radius Ball-Pivoting surface reconstruction returning (vertices, faces).");

    sub.def(
        "patchmatch_mvs",
        &py_patchmatch_mvs,
        "images"_a,
        "intrinsics"_a,
        "poses"_a,
        "depth_min"_a,
        "depth_max"_a,
        "ref_index"_a = 0,
        "window_radius"_a = 3,
        "iterations"_a = 3,
        "geometric_consistency"_a = true,
        "PatchMatch multi-view stereo returning (depth, normals, confidence); "
        "poses are camera-to-world (p_world = pose @ p_cam).");

    static PyMethodDef functions[] = {
        SLIMCV_EXPOSE_SIGNATURE(
            poisson_surface_reconstruction,
            "points, normals, depth=6, point_weight=4.0, scale=1.1"),
        SLIMCV_EXPOSE_SIGNATURE(
            ball_pivoting_mesh,
            "points, normals, radii"),
        SLIMCV_EXPOSE_SIGNATURE(
            patchmatch_mvs,
            "images, intrinsics, poses, depth_min, depth_max, "
            "ref_index=0, window_radius=3, iterations=3, geometric_consistency=True"),
    };
    for (auto& def : functions) {
        b::expose_signature(sub, def);
    }

    for (const char* name : {
        "poisson_surface_reconstruction",
        "ball_pivoting_mesh",
        "patchmatch_mvs",
    }) {
        names.append(name);
    }
}
