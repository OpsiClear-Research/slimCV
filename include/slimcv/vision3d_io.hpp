#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace slimcv::vision3d {

struct PlyMeshData {
    std::vector<double> vertices;     // V * 3 row-major
    std::vector<std::int64_t> faces;  // F * 3 row-major
    std::vector<double> normals;      // V * 3 row-major (empty when !has_normals)
    std::vector<double> colors;       // V * 3 row-major in [0, 1] when converted from uint8 (empty when !has_colors)
    bool has_normals = false;
    bool has_colors = false;
};

struct ObjMeshData {
    std::vector<double> vertices;     // V * 3 row-major
    std::vector<std::int64_t> faces;  // F * 3 row-major
    std::vector<double> normals;      // V * 3 row-major (empty when !has_normals)
    bool has_normals = false;
};

PlyMeshData read_ply_bytes(const std::uint8_t* data, std::size_t size);
PlyMeshData read_ply_file(const std::string& path);

std::vector<std::uint8_t> write_ply_bytes(
    const double* verts,
    std::size_t n_verts,
    const std::int64_t* faces = nullptr,
    std::size_t n_faces = 0,
    const double* normals = nullptr,
    const double* colors = nullptr,
    bool colors_u8 = false,
    bool binary = true);

void write_ply_file(
    const std::string& path,
    const double* verts,
    std::size_t n_verts,
    const std::int64_t* faces = nullptr,
    std::size_t n_faces = 0,
    const double* normals = nullptr,
    const double* colors = nullptr,
    bool colors_u8 = false,
    bool binary = true);

ObjMeshData read_obj_str(std::string_view text);
ObjMeshData read_obj_file(const std::string& path);

std::string write_obj_str(
    const double* verts,
    std::size_t n_verts,
    const std::int64_t* faces,
    std::size_t n_faces,
    const double* normals = nullptr);

void write_obj_file(
    const std::string& path,
    const double* verts,
    std::size_t n_verts,
    const std::int64_t* faces,
    std::size_t n_faces,
    const double* normals = nullptr);

}  // namespace slimcv::vision3d
