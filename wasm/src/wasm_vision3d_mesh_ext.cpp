#include "wasm_ndarray.hpp"
#include "slimcv/vision3d_io.hpp"
#include "slimcv/vision3d_mesh.hpp"
#include "slimcv/vision3d_mesh_ops.hpp"
#include "slimcv/vision3d_tsdf.hpp"

#include <emscripten/bind.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace slimcv::wasm::vision3d_mesh {
namespace v3d = slimcv::vision3d;

struct WasmMeshReadResult {
    WasmArray verts;
    WasmArray faces;
    WasmArray normals;
    WasmArray colors;
    bool has_normals = false;
    bool has_colors = false;
};

namespace {

void ensure_real(const WasmInputView& v, const char* name) {
    if (v.dtype == WasmDType::Complex64 || v.dtype == WasmDType::Complex128) {
        throw std::invalid_argument(std::string(name) + " must have a real numeric dtype");
    }
}

void ensure_integer(const WasmInputView& v, const char* name) {
    switch (v.dtype) {
        case WasmDType::UInt8:
        case WasmDType::Int8:
        case WasmDType::UInt16:
        case WasmDType::Int16:
        case WasmDType::UInt32:
        case WasmDType::Int32:
        case WasmDType::UInt64:
        case WasmDType::Int64:
            return;
        default:
            throw std::invalid_argument(std::string(name) + " must have an integer dtype");
    }
}

void ensure_nx3(const WasmInputView& v, const char* name) {
    if (v.shape.size() != 2 || v.shape[1] != 3) {
        throw std::invalid_argument(std::string(name) + " must have shape (N, 3)");
    }
}

std::vector<std::int64_t> view_to_i64(const WasmInputView& v) {
    std::vector<std::int64_t> out(v.n);
    const auto f64 = view_as_const<double>(v);
    for (std::size_t i = 0; i < v.n; ++i) {
        out[i] = static_cast<std::int64_t>(f64[i]);
    }
    return out;
}

WasmArray vec_to_2d_f64(const std::vector<double>& vec, std::size_t rows, std::size_t cols) {
    WasmArray arr = WasmArray::create<double>({rows, cols});
    if (!vec.empty()) {
        std::memcpy(arr.mut_ptr<double>(), vec.data(), vec.size() * sizeof(double));
    }
    return arr;
}

WasmArray vec_to_2d_i32(const std::vector<std::int64_t>& vec, std::size_t rows, std::size_t cols) {
    WasmArray arr = WasmArray::create<std::int32_t>({rows, cols});
    auto* dst = arr.mut_ptr<std::int32_t>();
    for (std::size_t i = 0; i < vec.size(); ++i) {
        dst[i] = static_cast<std::int32_t>(vec[i]);
    }
    return arr;
}

}  // namespace

class WasmTSDFVolume {
public:
    WasmTSDFVolume(double voxel_size, double sdf_trunc, int block_size)
        : vol_(std::make_unique<v3d::TSDFVolume>(voxel_size, sdf_trunc, block_size)) {}

    void integrate(
        std::uintptr_t d_ptr, int d_dt, const std::vector<double>& d_sh,
        std::uintptr_t k_ptr, int k_dt, const std::vector<double>& k_sh,
        std::uintptr_t p_ptr, int p_dt, const std::vector<double>& p_sh,
        std::uintptr_t rgb_ptr, int rgb_dt, const std::vector<double>& rgb_sh, bool has_rgb,
        double depth_scale, double depth_trunc) {
        const auto d_view = WasmInputView::from_wasm_heap(d_ptr, d_dt, d_sh);
        ensure_real(d_view, "depth");
        if (d_view.shape.size() != 2) {
            throw std::invalid_argument("depth must have shape (H, W)");
        }
        const auto k_view = WasmInputView::from_wasm_heap(k_ptr, k_dt, k_sh);
        ensure_real(k_view, "K");
        if (k_view.shape.size() != 2 || k_view.shape[0] != 3 || k_view.shape[1] != 3) {
            throw std::invalid_argument("K must have shape (3, 3)");
        }
        const auto p_view = WasmInputView::from_wasm_heap(p_ptr, p_dt, p_sh);
        ensure_real(p_view, "pose");
        if (p_view.shape.size() != 2 || p_view.shape[0] != 4 || p_view.shape[1] != 4) {
            throw std::invalid_argument("pose must have shape (4, 4)");
        }

        const auto d_vals = view_as_const<double>(d_view);
        const auto k_vals = view_as_const<double>(k_view);
        const auto p_vals = view_as_const<double>(p_view);

        ConstTypedView<double> rgb_vals;
        std::vector<double> rgb_scaled;
        const double* rgb_data = nullptr;
        if (has_rgb) {
            const auto rgb_view = WasmInputView::from_wasm_heap(rgb_ptr, rgb_dt, rgb_sh);
            ensure_real(rgb_view, "rgb");
            if (rgb_view.shape.size() != 3 ||
                rgb_view.shape[0] != d_view.shape[0] ||
                rgb_view.shape[1] != d_view.shape[1] ||
                rgb_view.shape[2] != 3) {
                throw std::invalid_argument("rgb must have shape (H, W, 3) matching depth");
            }
            rgb_vals = view_as_const<double>(rgb_view);
            if (rgb_view.dtype == WasmDType::UInt8) {
                rgb_scaled.resize(rgb_view.n);
                for (std::size_t i = 0; i < rgb_view.n; ++i) {
                    rgb_scaled[i] = rgb_vals[i] * (1.0 / 255.0);
                }
                rgb_data = rgb_scaled.data();
            } else {
                rgb_data = rgb_vals.data();
            }
        }

        vol_->integrate(
            d_vals.data(), d_view.shape[0], d_view.shape[1],
            k_vals.data(), p_vals.data(),
            rgb_data, depth_scale, depth_trunc);
    }

    std::vector<WasmArray> extract_mesh() const {
        const auto mesh = vol_->extract_mesh();
        const std::size_t nv = mesh.vertices.size() / 3;
        const std::size_t nf = mesh.faces.size() / 3;
        std::vector<WasmArray> out;
        out.reserve(mesh.has_color ? 4 : 3);
        out.push_back(vec_to_2d_f64(mesh.vertices, nv, 3));
        out.push_back(vec_to_2d_i32(mesh.faces, nf, 3));
        out.push_back(vec_to_2d_f64(mesh.normals, nv, 3));
        if (mesh.has_color) {
            out.push_back(vec_to_2d_f64(mesh.colors, nv, 3));
        }
        return out;
    }

    WasmArray extract_point_cloud() const {
        const auto pts = vol_->extract_point_cloud();
        return vec_to_2d_f64(pts, pts.size() / 3, 3);
    }

    int num_blocks() const {
        return static_cast<int>(vol_->num_blocks());
    }

private:
    std::unique_ptr<v3d::TSDFVolume> vol_;
};

class WasmMeshBVH {
public:
    WasmMeshBVH(
        std::uintptr_t v_ptr, int v_dt, const std::vector<double>& v_sh,
        std::uintptr_t f_ptr, int f_dt, const std::vector<double>& f_sh) {
        const auto v_view = WasmInputView::from_wasm_heap(v_ptr, v_dt, v_sh);
        const auto f_view = WasmInputView::from_wasm_heap(f_ptr, f_dt, f_sh);
        ensure_real(v_view, "verts");
        ensure_integer(f_view, "faces");
        ensure_nx3(v_view, "verts");
        ensure_nx3(f_view, "faces");
        const auto v_vals = view_as_const<double>(v_view);
        const auto f_vals = view_to_i64(f_view);
        bvh_ = std::make_unique<v3d::MeshBVH>(
            v_vals.data(), v_view.shape[0], f_vals.data(), f_view.shape[0]);
    }

    std::vector<WasmArray> intersect_rays(
        std::uintptr_t o_ptr, int o_dt, const std::vector<double>& o_sh,
        std::uintptr_t d_ptr, int d_dt, const std::vector<double>& d_sh) const {
        const auto o_view = WasmInputView::from_wasm_heap(o_ptr, o_dt, o_sh);
        const auto d_view = WasmInputView::from_wasm_heap(d_ptr, d_dt, d_sh);
        ensure_real(o_view, "origins");
        ensure_real(d_view, "directions");
        ensure_nx3(o_view, "origins");
        ensure_nx3(d_view, "directions");
        if (o_view.shape[0] != d_view.shape[0]) {
            throw std::invalid_argument("origins and directions must have the same number of rows");
        }
        const auto o_vals = view_as_const<double>(o_view);
        const auto d_vals = view_as_const<double>(d_view);
        const std::size_t n_rays = o_view.shape[0];

        const auto res = bvh_->intersect_rays(o_vals.data(), d_vals.data(), n_rays);
        WasmArray hit_arr(WasmDType::Bool, {n_rays});
        if (n_rays > 0) {
            std::memcpy(hit_arr.mut_ptr<std::uint8_t>(), res.hit.data(), n_rays);
        }
        WasmArray t_arr = WasmArray::from_vector(res.t, {n_rays});
        WasmArray tri_arr = WasmArray::create<std::int32_t>({n_rays});
        auto* tri_dst = tri_arr.mut_ptr<std::int32_t>();
        for (std::size_t i = 0; i < n_rays; ++i) {
            tri_dst[i] = static_cast<std::int32_t>(res.tri_idx[i]);
        }
        WasmArray bary_arr = vec_to_2d_f64(res.bary, n_rays, 3);

        std::vector<WasmArray> out;
        out.reserve(4);
        out.push_back(std::move(hit_arr));
        out.push_back(std::move(t_arr));
        out.push_back(std::move(tri_arr));
        out.push_back(std::move(bary_arr));
        return out;
    }

    std::vector<WasmArray> closest_points(
        std::uintptr_t q_ptr, int q_dt, const std::vector<double>& q_sh) const {
        const auto q_view = WasmInputView::from_wasm_heap(q_ptr, q_dt, q_sh);
        ensure_real(q_view, "queries");
        ensure_nx3(q_view, "queries");
        const auto q_vals = view_as_const<double>(q_view);
        const std::size_t n_queries = q_view.shape[0];

        const auto res = bvh_->closest_points(q_vals.data(), n_queries);
        WasmArray pts_arr = vec_to_2d_f64(res.points, n_queries, 3);
        WasmArray dist_arr = WasmArray::from_vector(res.distances, {n_queries});
        WasmArray tri_arr = WasmArray::create<std::int32_t>({n_queries});
        auto* tri_dst = tri_arr.mut_ptr<std::int32_t>();
        for (std::size_t i = 0; i < n_queries; ++i) {
            tri_dst[i] = static_cast<std::int32_t>(res.tri_idx[i]);
        }
        WasmArray bary_arr = vec_to_2d_f64(res.bary, n_queries, 3);

        std::vector<WasmArray> out;
        out.reserve(4);
        out.push_back(std::move(pts_arr));
        out.push_back(std::move(dist_arr));
        out.push_back(std::move(tri_arr));
        out.push_back(std::move(bary_arr));
        return out;
    }

    WasmArray signed_distance(
        std::uintptr_t q_ptr, int q_dt, const std::vector<double>& q_sh) const {
        const auto q_view = WasmInputView::from_wasm_heap(q_ptr, q_dt, q_sh);
        ensure_real(q_view, "queries");
        ensure_nx3(q_view, "queries");
        const auto q_vals = view_as_const<double>(q_view);
        const std::size_t n_queries = q_view.shape[0];

        const auto sdf = bvh_->signed_distance(q_vals.data(), n_queries);
        return WasmArray::from_vector(sdf, {n_queries});
    }

private:
    std::unique_ptr<v3d::MeshBVH> bvh_;
};

double vision3d_mesh_volume(
    std::uintptr_t v_ptr, int v_dt, const std::vector<double>& v_sh,
    std::uintptr_t f_ptr, int f_dt, const std::vector<double>& f_sh) {
    const auto v_view = WasmInputView::from_wasm_heap(v_ptr, v_dt, v_sh);
    const auto f_view = WasmInputView::from_wasm_heap(f_ptr, f_dt, f_sh);
    ensure_real(v_view, "verts");
    ensure_integer(f_view, "faces");
    ensure_nx3(v_view, "verts");
    ensure_nx3(f_view, "faces");
    const auto v_vals = view_as_const<double>(v_view);
    const auto f_vals = view_to_i64(f_view);
    return v3d::mesh_volume(v_vals.data(), v_view.shape[0], f_vals.data(), f_view.shape[0]);
}

std::vector<WasmArray> vision3d_mesh_normals(
    std::uintptr_t v_ptr, int v_dt, const std::vector<double>& v_sh,
    std::uintptr_t f_ptr, int f_dt, const std::vector<double>& f_sh) {
    const auto v_view = WasmInputView::from_wasm_heap(v_ptr, v_dt, v_sh);
    const auto f_view = WasmInputView::from_wasm_heap(f_ptr, f_dt, f_sh);
    ensure_real(v_view, "verts");
    ensure_integer(f_view, "faces");
    ensure_nx3(v_view, "verts");
    ensure_nx3(f_view, "faces");
    const auto v_vals = view_as_const<double>(v_view);
    const auto f_vals = view_to_i64(f_view);
    const auto res = v3d::mesh_normals(v_vals.data(), v_view.shape[0], f_vals.data(), f_view.shape[0]);
    std::vector<WasmArray> out;
    out.reserve(2);
    out.push_back(vec_to_2d_f64(res.vertex_normals, v_view.shape[0], 3));
    out.push_back(vec_to_2d_f64(res.face_normals, f_view.shape[0], 3));
    return out;
}

std::vector<WasmArray> vision3d_mesh_decimate_qem(
    std::uintptr_t v_ptr, int v_dt, const std::vector<double>& v_sh,
    std::uintptr_t f_ptr, int f_dt, const std::vector<double>& f_sh,
    int target_faces, double boundary_weight) {
    if (target_faces < 0) {
        throw std::invalid_argument("target_faces must be non-negative");
    }
    const auto v_view = WasmInputView::from_wasm_heap(v_ptr, v_dt, v_sh);
    const auto f_view = WasmInputView::from_wasm_heap(f_ptr, f_dt, f_sh);
    ensure_real(v_view, "verts");
    ensure_integer(f_view, "faces");
    ensure_nx3(v_view, "verts");
    ensure_nx3(f_view, "faces");
    const auto v_vals = view_as_const<double>(v_view);
    const auto f_vals = view_to_i64(f_view);
    const auto res = v3d::mesh_decimate_qem(
        v_vals.data(), v_view.shape[0],
        f_vals.data(), f_view.shape[0],
        static_cast<std::size_t>(target_faces), boundary_weight);
    std::vector<WasmArray> out;
    out.reserve(2);
    out.push_back(vec_to_2d_f64(res.vertices, res.vertices.size() / 3, 3));
    out.push_back(vec_to_2d_i32(res.faces, res.faces.size() / 3, 3));
    return out;
}

WasmArray vision3d_mesh_smooth_taubin(
    std::uintptr_t v_ptr, int v_dt, const std::vector<double>& v_sh,
    std::uintptr_t f_ptr, int f_dt, const std::vector<double>& f_sh,
    int iterations, double lam, double mu) {
    const auto v_view = WasmInputView::from_wasm_heap(v_ptr, v_dt, v_sh);
    const auto f_view = WasmInputView::from_wasm_heap(f_ptr, f_dt, f_sh);
    ensure_real(v_view, "verts");
    ensure_integer(f_view, "faces");
    ensure_nx3(v_view, "verts");
    ensure_nx3(f_view, "faces");
    const auto v_vals = view_as_const<double>(v_view);
    const auto f_vals = view_to_i64(f_view);
    const auto out = v3d::mesh_smooth_taubin(
        v_vals.data(), v_view.shape[0],
        f_vals.data(), f_view.shape[0],
        iterations, lam, mu);
    return vec_to_2d_f64(out, v_view.shape[0], 3);
}

WasmMeshReadResult vision3d_read_ply_bytes(
    std::uintptr_t ptr, int dt, const std::vector<double>& sh) {
    const auto view = WasmInputView::from_wasm_heap(ptr, dt, sh);
    if (view.dtype != WasmDType::UInt8) {
        throw std::invalid_argument("PLY bytes buffer must have uint8 dtype");
    }
    const auto res = v3d::read_ply_bytes(view.as_typed<std::uint8_t>(), view.n);
    const std::size_t nv = res.vertices.size() / 3;
    const std::size_t nf = res.faces.size() / 3;

    WasmMeshReadResult out;
    out.verts = vec_to_2d_f64(res.vertices, nv, 3);
    out.faces = vec_to_2d_i32(res.faces, nf, 3);
    out.has_normals = res.has_normals;
    out.has_colors = res.has_colors;
    out.normals = res.has_normals ? vec_to_2d_f64(res.normals, nv, 3) : WasmArray::create<double>({0, 3});
    out.colors = res.has_colors ? vec_to_2d_f64(res.colors, nv, 3) : WasmArray::create<double>({0, 3});
    return out;
}

WasmArray vision3d_write_ply_bytes(
    std::uintptr_t v_ptr, int v_dt, const std::vector<double>& v_sh,
    std::uintptr_t f_ptr, int f_dt, const std::vector<double>& f_sh, bool has_faces,
    std::uintptr_t n_ptr, int n_dt, const std::vector<double>& n_sh, bool has_normals,
    std::uintptr_t c_ptr, int c_dt, const std::vector<double>& c_sh, bool has_colors,
    bool binary) {
    const auto v_view = WasmInputView::from_wasm_heap(v_ptr, v_dt, v_sh);
    ensure_real(v_view, "verts");
    ensure_nx3(v_view, "verts");
    const std::size_t nv = v_view.shape[0];
    const auto v_vals = view_as_const<double>(v_view);

    std::vector<std::int64_t> f_vals;
    std::size_t nf = 0;
    if (has_faces) {
        const auto f_view = WasmInputView::from_wasm_heap(f_ptr, f_dt, f_sh);
        ensure_integer(f_view, "faces");
        ensure_nx3(f_view, "faces");
        nf = f_view.shape[0];
        f_vals = view_to_i64(f_view);
    }

    ConstTypedView<double> n_vals;
    if (has_normals) {
        const auto n_view = WasmInputView::from_wasm_heap(n_ptr, n_dt, n_sh);
        ensure_real(n_view, "normals");
        ensure_nx3(n_view, "normals");
        if (n_view.shape[0] != nv) {
            throw std::invalid_argument("normals must have the same number of rows as verts");
        }
        n_vals = view_as_const<double>(n_view);
    }

    ConstTypedView<double> c_vals;
    bool colors_u8 = false;
    if (has_colors) {
        const auto c_view = WasmInputView::from_wasm_heap(c_ptr, c_dt, c_sh);
        ensure_real(c_view, "colors");
        ensure_nx3(c_view, "colors");
        if (c_view.shape[0] != nv) {
            throw std::invalid_argument("colors must have the same number of rows as verts");
        }
        colors_u8 = (c_view.dtype == WasmDType::UInt8);
        c_vals = view_as_const<double>(c_view);
    }

    const auto bytes = v3d::write_ply_bytes(
        v_vals.data(), nv,
        (nf > 0) ? f_vals.data() : nullptr, nf,
        has_normals ? n_vals.data() : nullptr,
        has_colors ? c_vals.data() : nullptr,
        colors_u8, binary);
    return WasmArray::from_vector(bytes, {bytes.size()});
}

WasmMeshReadResult vision3d_read_obj_str(const std::string& text) {
    const auto res = v3d::read_obj_str(text);
    const std::size_t nv = res.vertices.size() / 3;
    const std::size_t nf = res.faces.size() / 3;
    WasmMeshReadResult out;
    out.verts = vec_to_2d_f64(res.vertices, nv, 3);
    out.faces = vec_to_2d_i32(res.faces, nf, 3);
    out.has_normals = res.has_normals;
    out.has_colors = false;
    out.normals = res.has_normals ? vec_to_2d_f64(res.normals, nv, 3) : WasmArray::create<double>({0, 3});
    out.colors = WasmArray::create<double>({0, 3});
    return out;
}

std::string vision3d_write_obj_str(
    std::uintptr_t v_ptr, int v_dt, const std::vector<double>& v_sh,
    std::uintptr_t f_ptr, int f_dt, const std::vector<double>& f_sh,
    std::uintptr_t n_ptr, int n_dt, const std::vector<double>& n_sh, bool has_normals) {
    const auto v_view = WasmInputView::from_wasm_heap(v_ptr, v_dt, v_sh);
    const auto f_view = WasmInputView::from_wasm_heap(f_ptr, f_dt, f_sh);
    ensure_real(v_view, "verts");
    ensure_integer(f_view, "faces");
    ensure_nx3(v_view, "verts");
    ensure_nx3(f_view, "faces");
    const std::size_t nv = v_view.shape[0];
    const auto v_vals = view_as_const<double>(v_view);
    const auto f_vals = view_to_i64(f_view);

    ConstTypedView<double> n_vals;
    if (has_normals) {
        const auto n_view = WasmInputView::from_wasm_heap(n_ptr, n_dt, n_sh);
        ensure_real(n_view, "normals");
        ensure_nx3(n_view, "normals");
        if (n_view.shape[0] != nv) {
            throw std::invalid_argument("normals must have the same number of rows as verts");
        }
        n_vals = view_as_const<double>(n_view);
    }

    return v3d::write_obj_str(
        v_vals.data(), nv, f_vals.data(), f_view.shape[0],
        has_normals ? n_vals.data() : nullptr);
}

WasmArray vision3d_mesh_geodesic_distance(
    std::uintptr_t v_ptr, int v_dt, const std::vector<double>& v_sh,
    std::uintptr_t f_ptr, int f_dt, const std::vector<double>& f_sh,
    std::uintptr_t s_ptr, int s_dt, const std::vector<double>& s_sh,
    double time_scale) {
    const auto v_view = WasmInputView::from_wasm_heap(v_ptr, v_dt, v_sh);
    const auto f_view = WasmInputView::from_wasm_heap(f_ptr, f_dt, f_sh);
    const auto s_view = WasmInputView::from_wasm_heap(s_ptr, s_dt, s_sh);
    ensure_real(v_view, "verts");
    ensure_integer(f_view, "faces");
    ensure_integer(s_view, "source_vertices");
    ensure_nx3(v_view, "verts");
    ensure_nx3(f_view, "faces");
    if (s_view.shape.size() != 1 || s_view.shape[0] < 1) {
        throw std::invalid_argument("source_vertices must be a non-empty 1D integer array");
    }
    const auto v_vals = view_as_const<double>(v_view);
    const auto f_vals = view_to_i64(f_view);
    const auto s_vals = view_to_i64(s_view);
    const auto dist = v3d::mesh_geodesic_distance(
        v_vals.data(), v_view.shape[0],
        f_vals.data(), f_view.shape[0],
        s_vals.data(), s_view.shape[0],
        time_scale);
    return WasmArray::from_vector(dist, {v_view.shape[0]});
}

std::vector<WasmArray> vision3d_mesh_remesh_isotropic(
    std::uintptr_t v_ptr, int v_dt, const std::vector<double>& v_sh,
    std::uintptr_t f_ptr, int f_dt, const std::vector<double>& f_sh,
    double target_edge_length, int iterations, bool project_to_surface) {
    if (iterations < 0) {
        throw std::invalid_argument("iterations must be non-negative");
    }
    const auto v_view = WasmInputView::from_wasm_heap(v_ptr, v_dt, v_sh);
    const auto f_view = WasmInputView::from_wasm_heap(f_ptr, f_dt, f_sh);
    ensure_real(v_view, "verts");
    ensure_integer(f_view, "faces");
    ensure_nx3(v_view, "verts");
    ensure_nx3(f_view, "faces");
    const auto v_vals = view_as_const<double>(v_view);
    const auto f_vals = view_to_i64(f_view);
    const auto res = v3d::mesh_remesh_isotropic(
        v_vals.data(), v_view.shape[0],
        f_vals.data(), f_view.shape[0],
        target_edge_length, iterations, project_to_surface);
    std::vector<WasmArray> out;
    out.reserve(2);
    out.push_back(vec_to_2d_f64(res.vertices, res.vertices.size() / 3, 3));
    out.push_back(vec_to_2d_i32(res.faces, res.faces.size() / 3, 3));
    return out;
}

std::vector<WasmArray> vision3d_mesh_fill_holes(
    std::uintptr_t v_ptr, int v_dt, const std::vector<double>& v_sh,
    std::uintptr_t f_ptr, int f_dt, const std::vector<double>& f_sh,
    int max_boundary_edges) {
    if (max_boundary_edges < 0) {
        throw std::invalid_argument("max_boundary_edges must be non-negative");
    }
    const auto v_view = WasmInputView::from_wasm_heap(v_ptr, v_dt, v_sh);
    const auto f_view = WasmInputView::from_wasm_heap(f_ptr, f_dt, f_sh);
    ensure_real(v_view, "verts");
    ensure_integer(f_view, "faces");
    ensure_nx3(v_view, "verts");
    ensure_nx3(f_view, "faces");
    const auto v_vals = view_as_const<double>(v_view);
    const auto f_vals = view_to_i64(f_view);
    const auto res = v3d::mesh_fill_holes(
        v_vals.data(), v_view.shape[0],
        f_vals.data(), f_view.shape[0],
        static_cast<std::size_t>(max_boundary_edges));
    std::vector<WasmArray> out;
    out.reserve(2);
    out.push_back(vec_to_2d_f64(res.vertices, res.vertices.size() / 3, 3));
    out.push_back(vec_to_2d_i32(res.faces, res.faces.size() / 3, 3));
    return out;
}

WasmArray vision3d_mesh_parameterize_lscm(
    std::uintptr_t v_ptr, int v_dt, const std::vector<double>& v_sh,
    std::uintptr_t f_ptr, int f_dt, const std::vector<double>& f_sh) {
    const auto v_view = WasmInputView::from_wasm_heap(v_ptr, v_dt, v_sh);
    const auto f_view = WasmInputView::from_wasm_heap(f_ptr, f_dt, f_sh);
    ensure_real(v_view, "verts");
    ensure_integer(f_view, "faces");
    ensure_nx3(v_view, "verts");
    ensure_nx3(f_view, "faces");
    const auto v_vals = view_as_const<double>(v_view);
    const auto f_vals = view_to_i64(f_view);
    const auto uv = v3d::mesh_parameterize_lscm(
        v_vals.data(), v_view.shape[0],
        f_vals.data(), f_view.shape[0]);
    return vec_to_2d_f64(uv, v_view.shape[0], 2);
}

}  // namespace slimcv::wasm::vision3d_mesh

EMSCRIPTEN_BINDINGS(slimcv_vision3d_mesh) {
    using namespace emscripten;
    using namespace slimcv::wasm::vision3d_mesh;

    class_<WasmMeshReadResult>("vision3d_MeshReadResult")
        .property("verts", &WasmMeshReadResult::verts)
        .property("faces", &WasmMeshReadResult::faces)
        .property("normals", &WasmMeshReadResult::normals)
        .property("colors", &WasmMeshReadResult::colors)
        .property("has_normals", &WasmMeshReadResult::has_normals)
        .property("has_colors", &WasmMeshReadResult::has_colors);

    class_<WasmTSDFVolume>("WasmTSDFVolume")
        .constructor<double, double, int>()
        .function("integrate", &WasmTSDFVolume::integrate)
        .function("extractMesh", &WasmTSDFVolume::extract_mesh)
        .function("extractPointCloud", &WasmTSDFVolume::extract_point_cloud)
        .function("numBlocks", &WasmTSDFVolume::num_blocks)
        .property("num_blocks", &WasmTSDFVolume::num_blocks);

    class_<WasmMeshBVH>("WasmMeshBVH")
        .constructor<std::uintptr_t, int, const std::vector<double>&,
                     std::uintptr_t, int, const std::vector<double>&>()
        .function("intersectRays", &WasmMeshBVH::intersect_rays)
        .function("closestPoints", &WasmMeshBVH::closest_points)
        .function("signedDistance", &WasmMeshBVH::signed_distance);

    function("vision3d_mesh_volume", &vision3d_mesh_volume);
    function("vision3d_mesh_normals", &vision3d_mesh_normals);
    function("vision3d_mesh_decimate_qem", &vision3d_mesh_decimate_qem);
    function("vision3d_mesh_smooth_taubin", &vision3d_mesh_smooth_taubin);
    function("vision3d_read_ply_bytes", &vision3d_read_ply_bytes);
    function("vision3d_write_ply_bytes", &vision3d_write_ply_bytes);
    function("vision3d_read_obj_str", &vision3d_read_obj_str);
    function("vision3d_write_obj_str", &vision3d_write_obj_str);
    function("vision3d_mesh_geodesic_distance", &vision3d_mesh_geodesic_distance);
    function("vision3d_mesh_remesh_isotropic", &vision3d_mesh_remesh_isotropic);
    function("vision3d_mesh_fill_holes", &vision3d_mesh_fill_holes);
    function("vision3d_mesh_parameterize_lscm", &vision3d_mesh_parameterize_lscm);
}
