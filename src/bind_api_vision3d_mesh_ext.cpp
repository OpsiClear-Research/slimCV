#include "bind_api_common.hpp"
#include "slimcv/vision3d_io.hpp"
#include "slimcv/vision3d_mesh.hpp"
#include "slimcv/vision3d_mesh_ops.hpp"
#include "slimcv/vision3d_tsdf.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;
namespace b = slimcv::bindings;
namespace v3d = slimcv::vision3d;

namespace slimcv::bind_api {
void register_vision3d_mesh_ext(nb::module_& m);
void register_vision3d_bvh_c6_helpers(nb::module_& m);
}  // namespace slimcv::bind_api

namespace {

void ensure_real_numeric(const b::array& arr, const char* name) {
    const char kind = arr.dtype().kind();
    if (kind != 'f' && kind != 'i' && kind != 'u' && kind != 'b') {
        throw nb::type_error((std::string(name) + " must have a real numeric dtype").c_str());
    }
}

void ensure_integer_numeric(const b::array& arr, const char* name) {
    const char kind = arr.dtype().kind();
    if (kind != 'i' && kind != 'u') {
        throw nb::type_error((std::string(name) + " must have an integer dtype").c_str());
    }
}

void ensure_nx3(const b::array& arr, const char* name) {
    if (arr.ndim() != 2 || arr.shape(1) != 3) {
        throw nb::value_error((std::string(name) + " must have shape (N, 3)").c_str());
    }
}

void ensure_shape_2d(const b::array& arr, Py_ssize_t r, Py_ssize_t c, const char* name) {
    if (arr.ndim() != 2 || arr.shape(0) != r || arr.shape(1) != c) {
        throw nb::value_error(
            (std::string(name) + " must have shape (" +
             std::to_string(r) + ", " + std::to_string(c) + ")").c_str());
    }
}

nb::object vec_to_2d_f64(const std::vector<double>& v, Py_ssize_t rows, Py_ssize_t cols) {
    auto out = b::alloc_c_array<double>({rows, cols});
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

nb::object vec_to_1d_f64(const std::vector<double>& v) {
    auto out = b::alloc_c_array<double>({static_cast<Py_ssize_t>(v.size())});
    if (!v.empty()) {
        std::memcpy(out.mutable_data(), v.data(), v.size() * sizeof(double));
    }
    return nb::cast<nb::object>(out);
}

nb::object vec_to_1d_i64(const std::vector<std::int64_t>& v) {
    auto out = b::alloc_c_array<std::int64_t>({static_cast<Py_ssize_t>(v.size())});
    if (!v.empty()) {
        std::memcpy(out.mutable_data(), v.data(), v.size() * sizeof(std::int64_t));
    }
    return nb::cast<nb::object>(out);
}

nb::object vec_to_1d_bool(const std::vector<std::uint8_t>& v) {
    auto out = b::alloc_c_array<bool>({static_cast<Py_ssize_t>(v.size())});
    bool* dst = out.mutable_data();
    for (std::size_t i = 0; i < v.size(); ++i) {
        dst[i] = (v[i] != 0);
    }
    return nb::cast<nb::object>(out);
}

std::string fspath_str(nb::handle obj) {
    return nb::cast<std::string>(nb::module_::import_("os").attr("fspath")(obj));
}

std::string read_file_bytes_py(const std::string& path) {
    auto file = nb::module_::import_("_io").attr("FileIO")(path, "rb");
    nb::object data = file.attr("readall")();
    file.attr("close")();
    auto raw = nb::cast<nb::bytes>(data);
    return std::string(raw.c_str(), raw.size());
}

void write_file_bytes_py(const std::string& path, const char* data, std::size_t size) {
    auto file = nb::module_::import_("_io").attr("FileIO")(path, "wb");
    nb::bytes view(data, size);
    file.attr("write")(view);
    file.attr("close")();
}

bool ends_with_obj_ci(std::string_view s) {
    if (s.size() < 4) return false;
    const auto tail = s.substr(s.size() - 4);
    return tail[0] == '.' &&
           std::tolower(static_cast<unsigned char>(tail[1])) == 'o' &&
           std::tolower(static_cast<unsigned char>(tail[2])) == 'b' &&
           std::tolower(static_cast<unsigned char>(tail[3])) == 'j';
}

double py_mesh_volume(nb::handle verts_obj, nb::handle faces_obj) {
    auto v_raw = b::as_array(verts_obj, 2);
    auto f_raw = b::as_array(faces_obj, 2);
    ensure_real_numeric(v_raw, "verts");
    ensure_integer_numeric(f_raw, "faces");
    ensure_nx3(v_raw, "verts");
    ensure_nx3(f_raw, "faces");

    auto v_arr = b::as_c_array<double>(v_raw);
    auto f_arr = b::as_c_array<std::int64_t>(f_raw);
    const double* vp = v_arr.data();
    const std::int64_t* fp = f_arr.data();
    const auto nv = static_cast<std::size_t>(v_arr.shape(0));
    const auto nf = static_cast<std::size_t>(f_arr.shape(0));

    nb::gil_scoped_release release;
    return v3d::mesh_volume(vp, nv, fp, nf);
}

nb::tuple py_mesh_normals(nb::handle verts_obj, nb::handle faces_obj) {
    auto v_raw = b::as_array(verts_obj, 2);
    auto f_raw = b::as_array(faces_obj, 2);
    ensure_real_numeric(v_raw, "verts");
    ensure_integer_numeric(f_raw, "faces");
    ensure_nx3(v_raw, "verts");
    ensure_nx3(f_raw, "faces");

    auto v_arr = b::as_c_array<double>(v_raw);
    auto f_arr = b::as_c_array<std::int64_t>(f_raw);
    const double* vp = v_arr.data();
    const std::int64_t* fp = f_arr.data();
    const auto nv = static_cast<std::size_t>(v_arr.shape(0));
    const auto nf = static_cast<std::size_t>(f_arr.shape(0));

    v3d::MeshNormalsResult res;
    {
        nb::gil_scoped_release release;
        res = v3d::mesh_normals(vp, nv, fp, nf);
    }
    return nb::make_tuple(
        vec_to_2d_f64(res.vertex_normals, static_cast<Py_ssize_t>(nv), 3),
        vec_to_2d_f64(res.face_normals, static_cast<Py_ssize_t>(nf), 3));
}

nb::tuple py_mesh_decimate_qem(
    nb::handle verts_obj,
    nb::handle faces_obj,
    Py_ssize_t target_faces,
    double boundary_weight) {
    if (target_faces < 0) {
        throw nb::value_error("target_faces must be non-negative");
    }
    auto v_raw = b::as_array(verts_obj, 2);
    auto f_raw = b::as_array(faces_obj, 2);
    ensure_real_numeric(v_raw, "verts");
    ensure_integer_numeric(f_raw, "faces");
    ensure_nx3(v_raw, "verts");
    ensure_nx3(f_raw, "faces");

    auto v_arr = b::as_c_array<double>(v_raw);
    auto f_arr = b::as_c_array<std::int64_t>(f_raw);
    const double* vp = v_arr.data();
    const std::int64_t* fp = f_arr.data();
    const auto nv = static_cast<std::size_t>(v_arr.shape(0));
    const auto nf = static_cast<std::size_t>(f_arr.shape(0));

    v3d::MeshData res;
    {
        nb::gil_scoped_release release;
        res = v3d::mesh_decimate_qem(vp, nv, fp, nf, static_cast<std::size_t>(target_faces), boundary_weight);
    }
    const auto out_nv = static_cast<Py_ssize_t>(res.vertices.size() / 3);
    const auto out_nf = static_cast<Py_ssize_t>(res.faces.size() / 3);
    return nb::make_tuple(
        vec_to_2d_f64(res.vertices, out_nv, 3),
        vec_to_2d_i64(res.faces, out_nf, 3));
}

nb::object py_mesh_smooth_taubin(
    nb::handle verts_obj,
    nb::handle faces_obj,
    int iterations,
    double lam,
    double mu) {
    auto v_raw = b::as_array(verts_obj, 2);
    auto f_raw = b::as_array(faces_obj, 2);
    ensure_real_numeric(v_raw, "verts");
    ensure_integer_numeric(f_raw, "faces");
    ensure_nx3(v_raw, "verts");
    ensure_nx3(f_raw, "faces");

    auto v_arr = b::as_c_array<double>(v_raw);
    auto f_arr = b::as_c_array<std::int64_t>(f_raw);
    const double* vp = v_arr.data();
    const std::int64_t* fp = f_arr.data();
    const auto nv = static_cast<std::size_t>(v_arr.shape(0));
    const auto nf = static_cast<std::size_t>(f_arr.shape(0));

    std::vector<double> out;
    {
        nb::gil_scoped_release release;
        out = v3d::mesh_smooth_taubin(vp, nv, fp, nf, iterations, lam, mu);
    }
    return vec_to_2d_f64(out, static_cast<Py_ssize_t>(nv), 3);
}

nb::dict py_read_ply(nb::handle source) {
    std::string buffer;
    const std::uint8_t* ptr = nullptr;
    std::size_t len = 0;

    if (PyBytes_Check(source.ptr())) {
        char* c_ptr = nullptr;
        Py_ssize_t c_len = 0;
        if (PyBytes_AsStringAndSize(source.ptr(), &c_ptr, &c_len) != 0) {
            throw nb::python_error();
        }
        ptr = reinterpret_cast<const std::uint8_t*>(c_ptr);
        len = static_cast<std::size_t>(c_len);
    } else if (PyByteArray_Check(source.ptr())) {
        ptr = reinterpret_cast<const std::uint8_t*>(PyByteArray_AS_STRING(source.ptr()));
        len = static_cast<std::size_t>(PyByteArray_GET_SIZE(source.ptr()));
    } else if (PyMemoryView_Check(source.ptr())) {
        nb::object b_obj = nb::module_::import_("builtins").attr("bytes")(source);
        auto raw = nb::cast<nb::bytes>(b_obj);
        buffer.assign(raw.c_str(), raw.size());
        ptr = reinterpret_cast<const std::uint8_t*>(buffer.data());
        len = buffer.size();
    } else {
        const std::string path = fspath_str(source);
        buffer = read_file_bytes_py(path);
        ptr = reinterpret_cast<const std::uint8_t*>(buffer.data());
        len = buffer.size();
    }

    v3d::PlyMeshData res;
    {
        nb::gil_scoped_release release;
        res = v3d::read_ply_bytes(ptr, len);
    }
    const auto nv = static_cast<Py_ssize_t>(res.vertices.size() / 3);
    const auto nf = static_cast<Py_ssize_t>(res.faces.size() / 3);
    nb::dict out;
    out["verts"] = vec_to_2d_f64(res.vertices, nv, 3);
    out["faces"] = vec_to_2d_i64(res.faces, nf, 3);
    out["normals"] = res.has_normals ? vec_to_2d_f64(res.normals, nv, 3) : nb::none();
    out["colors"] = res.has_colors ? vec_to_2d_f64(res.colors, nv, 3) : nb::none();
    return out;
}

nb::object py_write_ply(
    nb::handle path_or_none,
    nb::handle verts_obj,
    nb::handle faces_obj,
    nb::handle normals_obj,
    nb::handle colors_obj,
    bool binary) {
    auto v_raw = b::as_array(verts_obj, 2);
    ensure_real_numeric(v_raw, "verts");
    ensure_nx3(v_raw, "verts");
    auto v_arr = b::as_c_array<double>(v_raw);
    const auto nv = static_cast<std::size_t>(v_arr.shape(0));

    const bool has_faces = !faces_obj.is_none();
    b::array_t<std::int64_t, b::array::c_style> f_arr;
    std::size_t nf = 0;
    if (has_faces) {
        auto f_raw = b::as_array(faces_obj, 2);
        ensure_integer_numeric(f_raw, "faces");
        ensure_nx3(f_raw, "faces");
        f_arr = b::as_c_array<std::int64_t>(f_raw);
        nf = static_cast<std::size_t>(f_arr.shape(0));
    }

    const bool has_normals = !normals_obj.is_none();
    b::array_t<double, b::array::c_style> n_arr;
    if (has_normals) {
        auto n_raw = b::as_array(normals_obj, 2);
        ensure_real_numeric(n_raw, "normals");
        ensure_nx3(n_raw, "normals");
        if (static_cast<std::size_t>(n_raw.shape(0)) != nv) {
            throw nb::value_error("normals must have the same number of rows as verts");
        }
        n_arr = b::as_c_array<double>(n_raw);
    }

    const bool has_colors = !colors_obj.is_none();
    b::array_t<double, b::array::c_style> c_arr;
    bool colors_u8 = false;
    if (has_colors) {
        auto c_raw = b::as_array(colors_obj, 2);
        ensure_real_numeric(c_raw, "colors");
        ensure_nx3(c_raw, "colors");
        if (static_cast<std::size_t>(c_raw.shape(0)) != nv) {
            throw nb::value_error("colors must have the same number of rows as verts");
        }
        colors_u8 = (c_raw.dtype().num() == NPY_UBYTE);
        c_arr = b::as_c_array<double>(c_raw);
    }

    const double* vp = v_arr.data();
    const std::int64_t* fp = (nf > 0) ? f_arr.data() : nullptr;
    const double* np_ = has_normals ? n_arr.data() : nullptr;
    const double* cp = has_colors ? c_arr.data() : nullptr;

    std::vector<std::uint8_t> bytes;
    {
        nb::gil_scoped_release release;
        bytes = v3d::write_ply_bytes(vp, nv, fp, nf, np_, cp, colors_u8, binary);
    }

    if (path_or_none.is_none()) {
        return nb::bytes(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    }
    const std::string path = fspath_str(path_or_none);
    write_file_bytes_py(path, reinterpret_cast<const char*>(bytes.data()), bytes.size());
    return nb::none();
}

nb::dict py_read_obj(nb::handle source) {
    std::string text;
    if (PyUnicode_Check(source.ptr())) {
        text = nb::cast<std::string>(source);
        const bool has_newline = (text.find('\n') != std::string::npos) || (text.find('\r') != std::string::npos);
        if (!has_newline && !text.empty()) {
            const bool is_file = nb::cast<bool>(
                nb::module_::import_("os.path").attr("isfile")(source));
            if (is_file || ends_with_obj_ci(text)) {
                text = read_file_bytes_py(text);
            }
        }
    } else {
        const std::string path = fspath_str(source);
        text = read_file_bytes_py(path);
    }

    v3d::ObjMeshData res;
    {
        nb::gil_scoped_release release;
        res = v3d::read_obj_str(text);
    }
    const auto nv = static_cast<Py_ssize_t>(res.vertices.size() / 3);
    const auto nf = static_cast<Py_ssize_t>(res.faces.size() / 3);
    nb::dict out;
    out["verts"] = vec_to_2d_f64(res.vertices, nv, 3);
    out["faces"] = vec_to_2d_i64(res.faces, nf, 3);
    out["normals"] = res.has_normals ? vec_to_2d_f64(res.normals, nv, 3) : nb::none();
    return out;
}

nb::object py_write_obj(
    nb::handle path_or_none,
    nb::handle verts_obj,
    nb::handle faces_obj,
    nb::handle normals_obj) {
    auto v_raw = b::as_array(verts_obj, 2);
    auto f_raw = b::as_array(faces_obj, 2);
    ensure_real_numeric(v_raw, "verts");
    ensure_integer_numeric(f_raw, "faces");
    ensure_nx3(v_raw, "verts");
    ensure_nx3(f_raw, "faces");

    auto v_arr = b::as_c_array<double>(v_raw);
    auto f_arr = b::as_c_array<std::int64_t>(f_raw);
    const auto nv = static_cast<std::size_t>(v_arr.shape(0));
    const auto nf = static_cast<std::size_t>(f_arr.shape(0));

    const bool has_normals = !normals_obj.is_none();
    b::array_t<double, b::array::c_style> n_arr;
    if (has_normals) {
        auto n_raw = b::as_array(normals_obj, 2);
        ensure_real_numeric(n_raw, "normals");
        ensure_nx3(n_raw, "normals");
        if (static_cast<std::size_t>(n_raw.shape(0)) != nv) {
            throw nb::value_error("normals must have the same number of rows as verts");
        }
        n_arr = b::as_c_array<double>(n_raw);
    }

    const double* vp = v_arr.data();
    const std::int64_t* fp = f_arr.data();
    const double* np_ = has_normals ? n_arr.data() : nullptr;

    std::string obj_text;
    {
        nb::gil_scoped_release release;
        obj_text = v3d::write_obj_str(vp, nv, fp, nf, np_);
    }

    if (path_or_none.is_none()) {
        return nb::cast(obj_text);
    }
    const std::string path = fspath_str(path_or_none);
    write_file_bytes_py(path, obj_text.data(), obj_text.size());
    return nb::none();
}

PyObject* forward_call_mesh(PyObject* fn, PyObject* const* args, Py_ssize_t n, PyObject* kw) {
    return PyObject_Vectorcall(fn, args, static_cast<std::size_t>(n), kw);
}

nb::object py_mesh_geodesic_distance(
    nb::handle verts_obj,
    nb::handle faces_obj,
    nb::handle sources_obj,
    double time_scale) {
    auto v_raw = b::as_array(verts_obj, 2);
    auto f_raw = b::as_array(faces_obj, 2);
    ensure_real_numeric(v_raw, "verts");
    ensure_integer_numeric(f_raw, "faces");
    ensure_nx3(v_raw, "verts");
    ensure_nx3(f_raw, "faces");

    std::vector<std::int64_t> single_src;
    b::array_t<std::int64_t, b::array::c_style> s_arr;
    const std::int64_t* sp = nullptr;
    std::size_t ns = 0;
    if (nb::isinstance<nb::int_>(sources_obj)) {
        single_src.push_back(nb::cast<std::int64_t>(sources_obj));
        sp = single_src.data();
        ns = 1;
    } else {
        auto s_raw = b::as_array(sources_obj, 1);
        ensure_integer_numeric(s_raw, "source_vertices");
        if (s_raw.ndim() != 1 || s_raw.shape(0) < 1) {
            throw nb::value_error("source_vertices must be a non-empty 1D integer array");
        }
        s_arr = b::as_c_array<std::int64_t>(s_raw);
        sp = s_arr.data();
        ns = static_cast<std::size_t>(s_arr.shape(0));
    }

    auto v_arr = b::as_c_array<double>(v_raw);
    auto f_arr = b::as_c_array<std::int64_t>(f_raw);
    const double* vp = v_arr.data();
    const std::int64_t* fp = f_arr.data();
    const auto nv = static_cast<std::size_t>(v_arr.shape(0));
    const auto nf = static_cast<std::size_t>(f_arr.shape(0));

    std::vector<double> dist;
    {
        nb::gil_scoped_release release;
        dist = v3d::mesh_geodesic_distance(vp, nv, fp, nf, sp, ns, time_scale);
    }
    return vec_to_1d_f64(dist);
}

nb::tuple py_mesh_remesh_isotropic(
    nb::handle verts_obj,
    nb::handle faces_obj,
    double target_edge_length,
    int iterations,
    bool project_to_surface) {
    if (iterations < 0) {
        throw nb::value_error("iterations must be non-negative");
    }
    auto v_raw = b::as_array(verts_obj, 2);
    auto f_raw = b::as_array(faces_obj, 2);
    ensure_real_numeric(v_raw, "verts");
    ensure_integer_numeric(f_raw, "faces");
    ensure_nx3(v_raw, "verts");
    ensure_nx3(f_raw, "faces");

    auto v_arr = b::as_c_array<double>(v_raw);
    auto f_arr = b::as_c_array<std::int64_t>(f_raw);
    const double* vp = v_arr.data();
    const std::int64_t* fp = f_arr.data();
    const auto nv = static_cast<std::size_t>(v_arr.shape(0));
    const auto nf = static_cast<std::size_t>(f_arr.shape(0));

    v3d::MeshData res;
    {
        nb::gil_scoped_release release;
        res = v3d::mesh_remesh_isotropic(
            vp, nv, fp, nf, target_edge_length, iterations, project_to_surface);
    }
    const auto out_nv = static_cast<Py_ssize_t>(res.vertices.size() / 3);
    const auto out_nf = static_cast<Py_ssize_t>(res.faces.size() / 3);
    return nb::make_tuple(
        vec_to_2d_f64(res.vertices, out_nv, 3),
        vec_to_2d_i64(res.faces, out_nf, 3));
}

nb::tuple py_mesh_fill_holes(
    nb::handle verts_obj,
    nb::handle faces_obj,
    Py_ssize_t max_boundary_edges) {
    if (max_boundary_edges < 0) {
        throw nb::value_error("max_boundary_edges must be non-negative");
    }
    auto v_raw = b::as_array(verts_obj, 2);
    auto f_raw = b::as_array(faces_obj, 2);
    ensure_real_numeric(v_raw, "verts");
    ensure_integer_numeric(f_raw, "faces");
    ensure_nx3(v_raw, "verts");
    ensure_nx3(f_raw, "faces");

    auto v_arr = b::as_c_array<double>(v_raw);
    auto f_arr = b::as_c_array<std::int64_t>(f_raw);
    const double* vp = v_arr.data();
    const std::int64_t* fp = f_arr.data();
    const auto nv = static_cast<std::size_t>(v_arr.shape(0));
    const auto nf = static_cast<std::size_t>(f_arr.shape(0));

    v3d::MeshData res;
    {
        nb::gil_scoped_release release;
        res = v3d::mesh_fill_holes(
            vp, nv, fp, nf, static_cast<std::size_t>(max_boundary_edges));
    }
    const auto out_nv = static_cast<Py_ssize_t>(res.vertices.size() / 3);
    const auto out_nf = static_cast<Py_ssize_t>(res.faces.size() / 3);
    return nb::make_tuple(
        vec_to_2d_f64(res.vertices, out_nv, 3),
        vec_to_2d_i64(res.faces, out_nf, 3));
}

nb::object py_mesh_parameterize_lscm(
    nb::handle verts_obj,
    nb::handle faces_obj) {
    auto v_raw = b::as_array(verts_obj, 2);
    auto f_raw = b::as_array(faces_obj, 2);
    ensure_real_numeric(v_raw, "verts");
    ensure_integer_numeric(f_raw, "faces");
    ensure_nx3(v_raw, "verts");
    ensure_nx3(f_raw, "faces");

    auto v_arr = b::as_c_array<double>(v_raw);
    auto f_arr = b::as_c_array<std::int64_t>(f_raw);
    const double* vp = v_arr.data();
    const std::int64_t* fp = f_arr.data();
    const auto nv = static_cast<std::size_t>(v_arr.shape(0));
    const auto nf = static_cast<std::size_t>(f_arr.shape(0));

    std::vector<double> uv;
    {
        nb::gil_scoped_release release;
        uv = v3d::mesh_parameterize_lscm(vp, nv, fp, nf);
    }
    return vec_to_2d_f64(uv, static_cast<Py_ssize_t>(nv), 2);
}

nb::tuple py_bvh_closest_points(const v3d::MeshBVH& self, nb::handle queries_obj) {
    auto q_raw = b::as_array(queries_obj, 2);
    ensure_real_numeric(q_raw, "queries");
    ensure_nx3(q_raw, "queries");
    auto q_arr = b::as_c_array<double>(q_raw);
    const auto n_queries = static_cast<std::size_t>(q_arr.shape(0));
    const double* qp = q_arr.data();

    v3d::ClosestPointResult res;
    {
        nb::gil_scoped_release release;
        res = self.closest_points(qp, n_queries);
    }
    return nb::make_tuple(
        vec_to_2d_f64(res.points, static_cast<Py_ssize_t>(n_queries), 3),
        vec_to_1d_f64(res.distances),
        vec_to_1d_i64(res.tri_idx),
        vec_to_2d_f64(res.bary, static_cast<Py_ssize_t>(n_queries), 3));
}

nb::object py_bvh_signed_distance(const v3d::MeshBVH& self, nb::handle queries_obj) {
    auto q_raw = b::as_array(queries_obj, 2);
    ensure_real_numeric(q_raw, "queries");
    ensure_nx3(q_raw, "queries");
    auto q_arr = b::as_c_array<double>(q_raw);
    const auto n_queries = static_cast<std::size_t>(q_arr.shape(0));
    const double* qp = q_arr.data();

    std::vector<double> sdf;
    {
        nb::gil_scoped_release release;
        sdf = self.signed_distance(qp, n_queries);
    }
    return vec_to_1d_f64(sdf);
}

void expose_signature_mesh(nb::handle owner, PyMethodDef& def) {
    nb::object target = owner.attr(def.ml_name);
    nb::object mod_name = owner.attr("__name__");
    nb::object fn = nb::steal<nb::object>(PyCFunction_NewEx(&def, target.ptr(), mod_name.ptr()));
    if (!fn.is_valid()) {
        throw nb::python_error();
    }
    owner.attr(def.ml_name) = fn;
}

#define VISION3D_MESH_SIGNATURE(name, args)                                                   \
    {#name, reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(forward_call_mesh)),   \
     METH_FASTCALL | METH_KEYWORDS, #name "(" args ")\n--\n\n"}

}  // namespace

void bind_vision3d_mesh(nb::module_& sub, nb::list& names) {
    nb::class_<v3d::TSDFVolume>(sub, "TSDFVolume")
        .def(nb::new_([](double voxel_size, double sdf_trunc, int block_size) {
            return std::make_unique<v3d::TSDFVolume>(voxel_size, sdf_trunc, block_size);
        }), "voxel_size"_a = 0.02, "sdf_trunc"_a = 0.06, "block_size"_a = 8)
        .def("integrate", [](
            v3d::TSDFVolume& self,
            nb::handle depth_obj,
            nb::handle K_obj,
            nb::handle pose_obj,
            nb::handle rgb_obj,
            double depth_scale,
            double depth_trunc) {
            auto d_raw = b::as_array(depth_obj, 2);
            ensure_real_numeric(d_raw, "depth");
            if (d_raw.ndim() != 2) {
                throw nb::value_error("depth must be a 2D array of shape (H, W)");
            }
            auto k_raw = b::as_array(K_obj, 2);
            ensure_real_numeric(k_raw, "K");
            ensure_shape_2d(k_raw, 3, 3, "K");

            auto p_raw = b::as_array(pose_obj, 2);
            ensure_real_numeric(p_raw, "pose");
            ensure_shape_2d(p_raw, 4, 4, "pose");

            auto d_arr = b::as_c_array<double>(d_raw);
            auto k_arr = b::as_c_array<double>(k_raw);
            auto p_arr = b::as_c_array<double>(p_raw);

            const auto h = static_cast<std::size_t>(d_arr.shape(0));
            const auto w = static_cast<std::size_t>(d_arr.shape(1));

            const bool has_rgb = !rgb_obj.is_none();
            b::array_t<double, b::array::c_style> rgb_f64;
            const double* rgb_ptr = nullptr;
            if (has_rgb) {
                auto c_raw = b::as_array(rgb_obj, 3);
                ensure_real_numeric(c_raw, "rgb");
                if (c_raw.ndim() != 3 ||
                    c_raw.shape(0) != d_arr.shape(0) ||
                    c_raw.shape(1) != d_arr.shape(1) ||
                    c_raw.shape(2) != 3) {
                    throw nb::value_error("rgb must have shape (H, W, 3) matching depth");
                }
                const bool is_u8 = (c_raw.dtype().num() == NPY_UBYTE);
                rgb_f64 = b::as_c_array<double>(c_raw);
                if (is_u8) {
                    // The uint8-to-double cast already allocated a private buffer.
                    double* data = rgb_f64.mutable_data();
                    const std::size_t n_elem = h * w * 3;
                    for (std::size_t i = 0; i < n_elem; ++i) {
                        data[i] *= 1.0 / 255.0;
                    }
                }
                rgb_ptr = rgb_f64.data();
            }

            const double* d_ptr = d_arr.data();
            const double* k_ptr = k_arr.data();
            const double* p_ptr = p_arr.data();

            nb::gil_scoped_release release;
            self.integrate(d_ptr, h, w, k_ptr, p_ptr, rgb_ptr, depth_scale, depth_trunc);
        },
        "depth"_a, "K"_a, "pose"_a,
        nb::kw_only(),
        "rgb"_a = nb::none(),
        "depth_scale"_a = 1.0,
        "depth_trunc"_a = 5.0)
        .def("extract_mesh", [](const v3d::TSDFVolume& self) -> nb::tuple {
            v3d::TsdfMesh mesh;
            {
                nb::gil_scoped_release release;
                mesh = self.extract_mesh();
            }
            const auto nv = static_cast<Py_ssize_t>(mesh.vertices.size() / 3);
            const auto nf = static_cast<Py_ssize_t>(mesh.faces.size() / 3);
            nb::object py_v = vec_to_2d_f64(mesh.vertices, nv, 3);
            nb::object py_f = vec_to_2d_i64(mesh.faces, nf, 3);
            nb::object py_n = vec_to_2d_f64(mesh.normals, nv, 3);
            if (mesh.has_color) {
                nb::object py_c = vec_to_2d_f64(mesh.colors, nv, 3);
                return nb::make_tuple(std::move(py_v), std::move(py_f), std::move(py_n), std::move(py_c));
            }
            return nb::make_tuple(std::move(py_v), std::move(py_f), std::move(py_n));
        })
        .def("extract_point_cloud", [](const v3d::TSDFVolume& self) -> nb::object {
            std::vector<double> pts;
            {
                nb::gil_scoped_release release;
                pts = self.extract_point_cloud();
            }
            return vec_to_2d_f64(pts, static_cast<Py_ssize_t>(pts.size() / 3), 3);
        })
        .def_prop_ro("num_blocks", &v3d::TSDFVolume::num_blocks);

    nb::class_<v3d::MeshBVH>(sub, "MeshBVH")
        .def(nb::new_([](nb::handle verts_obj, nb::handle faces_obj) {
            auto v_raw = b::as_array(verts_obj, 2);
            auto f_raw = b::as_array(faces_obj, 2);
            ensure_real_numeric(v_raw, "verts");
            ensure_integer_numeric(f_raw, "faces");
            ensure_nx3(v_raw, "verts");
            ensure_nx3(f_raw, "faces");

            auto v_arr = b::as_c_array<double>(v_raw);
            auto f_arr = b::as_c_array<std::int64_t>(f_raw);
            const double* vp = v_arr.data();
            const std::int64_t* fp = f_arr.data();
            const auto nv = static_cast<std::size_t>(v_arr.shape(0));
            const auto nf = static_cast<std::size_t>(f_arr.shape(0));

            nb::gil_scoped_release release;
            return std::make_unique<v3d::MeshBVH>(vp, nv, fp, nf);
        }), "verts"_a, "faces"_a)
        .def("intersect_rays", [](const v3d::MeshBVH& self, nb::handle origins_obj, nb::handle dirs_obj) -> nb::tuple {
            auto o_raw = b::as_array(origins_obj, 2);
            auto d_raw = b::as_array(dirs_obj, 2);
            ensure_real_numeric(o_raw, "origins");
            ensure_real_numeric(d_raw, "directions");
            ensure_nx3(o_raw, "origins");
            ensure_nx3(d_raw, "directions");
            if (o_raw.shape(0) != d_raw.shape(0)) {
                throw nb::value_error("origins and directions must have the same number of rows");
            }
            auto o_arr = b::as_c_array<double>(o_raw);
            auto d_arr = b::as_c_array<double>(d_raw);
            const auto n_rays = static_cast<std::size_t>(o_arr.shape(0));
            const double* op = o_arr.data();
            const double* dp = d_arr.data();

            v3d::RayIntersectionResult res;
            {
                nb::gil_scoped_release release;
                res = self.intersect_rays(op, dp, n_rays);
            }
            return nb::make_tuple(
                vec_to_1d_bool(res.hit),
                vec_to_1d_f64(res.t),
                vec_to_1d_i64(res.tri_idx),
                vec_to_2d_f64(res.bary, static_cast<Py_ssize_t>(n_rays), 3));
        }, "origins"_a, "directions"_a)
        .def("closest_points", &py_bvh_closest_points, "queries"_a,
             "Compute exact closest surface points, distances, triangle indices, and barycentric weights.")
        .def("signed_distance", &py_bvh_signed_distance, "queries"_a,
             "Compute signed distance using angle-weighted pseudonormals (negative inside, positive outside).");

    sub.def("mesh_volume", &py_mesh_volume, "verts"_a, "faces"_a);
    sub.def("mesh_normals", &py_mesh_normals, "verts"_a, "faces"_a);
    sub.def(
        "mesh_decimate_qem",
        &py_mesh_decimate_qem,
        "verts"_a,
        "faces"_a,
        "target_faces"_a,
        nb::kw_only(),
        "boundary_weight"_a = 10.0);
    sub.def(
        "mesh_smooth_taubin",
        &py_mesh_smooth_taubin,
        "verts"_a,
        "faces"_a,
        nb::kw_only(),
        "iterations"_a = 10,
        "lam"_a = 0.5,
        "mu"_a = -0.53);
    sub.def("read_ply", &py_read_ply, "source"_a);
    sub.def(
        "write_ply",
        &py_write_ply,
        "path_or_none"_a,
        "verts"_a,
        nb::kw_only(),
        "faces"_a = nb::none(),
        "normals"_a = nb::none(),
        "colors"_a = nb::none(),
        "binary"_a = true);
    sub.def("read_obj", &py_read_obj, "source"_a);
    sub.def(
        "write_obj",
        &py_write_obj,
        "path_or_none"_a,
        "verts"_a,
        "faces"_a,
        nb::kw_only(),
        "normals"_a = nb::none());

    static PyMethodDef functions[] = {
        VISION3D_MESH_SIGNATURE(mesh_volume, "verts, faces"),
        VISION3D_MESH_SIGNATURE(mesh_normals, "verts, faces"),
        VISION3D_MESH_SIGNATURE(mesh_decimate_qem, "verts, faces, target_faces, *, boundary_weight=10.0"),
        VISION3D_MESH_SIGNATURE(mesh_smooth_taubin, "verts, faces, *, iterations=10, lam=0.5, mu=-0.53"),
        VISION3D_MESH_SIGNATURE(read_ply, "source"),
        VISION3D_MESH_SIGNATURE(write_ply, "path_or_none, verts, *, faces=None, normals=None, colors=None, binary=True"),
        VISION3D_MESH_SIGNATURE(read_obj, "source"),
        VISION3D_MESH_SIGNATURE(write_obj, "path_or_none, verts, faces, *, normals=None"),
    };
    for (auto& def : functions) {
        expose_signature_mesh(sub, def);
    }

    for (const char* name : {
        "TSDFVolume",
        "MeshBVH",
        "mesh_volume",
        "mesh_normals",
        "mesh_decimate_qem",
        "mesh_smooth_taubin",
        "read_ply",
        "write_ply",
        "read_obj",
        "write_obj",
        "mesh_geodesic_distance",
        "mesh_remesh_isotropic",
        "mesh_fill_holes",
        "mesh_parameterize_lscm",
    }) {
        names.append(name);
    }

    slimcv::bind_api::register_vision3d_mesh_ext(sub);
}

namespace slimcv::bind_api {

void register_vision3d_bvh_c6_helpers(nb::module_& m) {
    nb::module_ target = nb::hasattr(m, "vision3d")
        ? nb::borrow<nb::module_>(m.attr("vision3d"))
        : m;
    if (!nb::hasattr(target, "MeshBVH")) {
        return;
    }
    nb::object bvh_cls = target.attr("MeshBVH");
    if (!nb::hasattr(bvh_cls, "closest_points")) {
        bvh_cls.attr("closest_points") = nb::cpp_function(&py_bvh_closest_points, "self"_a, "queries"_a);
    }
    if (!nb::hasattr(bvh_cls, "signed_distance")) {
        bvh_cls.attr("signed_distance") = nb::cpp_function(&py_bvh_signed_distance, "self"_a, "queries"_a);
    }
}

void register_vision3d_mesh_ext(nb::module_& m) {
    nb::module_ target = nb::hasattr(m, "vision3d")
        ? nb::borrow<nb::module_>(m.attr("vision3d"))
        : m;
    if (nb::hasattr(target, "mesh_geodesic_distance")) {
        return;
    }

    target.def(
        "mesh_geodesic_distance",
        &py_mesh_geodesic_distance,
        "verts"_a,
        "faces"_a,
        "source_vertices"_a,
        "time_scale"_a = 1.0,
        "Compute geodesic distances from source vertices using the Heat Method.");
    target.def(
        "mesh_remesh_isotropic",
        &py_mesh_remesh_isotropic,
        "verts"_a,
        "faces"_a,
        "target_edge_length"_a,
        "iterations"_a = 5,
        "project_to_surface"_a = true,
        "Botsch-Kobbelt incremental isotropic remeshing returning (verts, faces).");
    target.def(
        "mesh_fill_holes",
        &py_mesh_fill_holes,
        "verts"_a,
        "faces"_a,
        "max_boundary_edges"_a = 64,
        "Fill mesh boundary holes using Liepa minimum-weight triangulation returning (verts, faces).");
    target.def(
        "mesh_parameterize_lscm",
        &py_mesh_parameterize_lscm,
        "verts"_a,
        "faces"_a,
        "Compute Least Squares Conformal Maps (LSCM) UV coordinates of shape (V, 2).");

    static PyMethodDef ext_functions[] = {
        VISION3D_MESH_SIGNATURE(mesh_geodesic_distance, "verts, faces, source_vertices, time_scale=1.0"),
        VISION3D_MESH_SIGNATURE(
            mesh_remesh_isotropic,
            "verts, faces, target_edge_length, iterations=5, project_to_surface=True"),
        VISION3D_MESH_SIGNATURE(mesh_fill_holes, "verts, faces, max_boundary_edges=64"),
        VISION3D_MESH_SIGNATURE(mesh_parameterize_lscm, "verts, faces"),
    };
    for (auto& def : ext_functions) {
        expose_signature_mesh(target, def);
    }

    if (nb::hasattr(target, "__all__")) {
        nb::list all_list = nb::cast<nb::list>(target.attr("__all__"));
        for (const char* name : {
            "mesh_geodesic_distance",
            "mesh_remesh_isotropic",
            "mesh_fill_holes",
            "mesh_parameterize_lscm",
        }) {
            bool present = false;
            for (nb::handle item : all_list) {
                if (nb::cast<std::string>(item) == name) {
                    present = true;
                    break;
                }
            }
            if (!present) {
                all_list.append(name);
            }
        }
    }
}

}  // namespace slimcv::bind_api
