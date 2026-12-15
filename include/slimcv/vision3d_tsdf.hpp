#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace slimcv::vision3d {

struct TsdfMesh {
    std::vector<double> vertices;     // V * 3 row-major
    std::vector<std::int64_t> faces;  // F * 3 row-major
    std::vector<double> normals;      // V * 3 row-major
    std::vector<double> colors;       // V * 3 row-major (empty when !has_color)
    bool has_color = false;
};

// Sparse voxel-hashed Truncated Signed Distance Field (TSDF) volume.
// Stores cubic blocks of size `block_size^3` in a spatial hash table and
// supports projective weighted SDF + RGB fusion and sparse Marching Cubes.
class TSDFVolume {
public:
    explicit TSDFVolume(
        double voxel_size = 0.02,
        double sdf_trunc = 0.06,
        int block_size = 8);
    ~TSDFVolume();

    TSDFVolume(TSDFVolume&&) noexcept;
    TSDFVolume& operator=(TSDFVolume&&) noexcept;
    TSDFVolume(const TSDFVolume&) = delete;
    TSDFVolume& operator=(const TSDFVolume&) = delete;

    // Integrate a depth image (height x width, row-major) and optional RGB image
    // (height x width x 3, row-major) with 3x3 row-major intrinsics `K` and 4x4
    // row-major camera-to-world `pose` (p_world = pose * p_cam).
    void integrate(
        const double* depth,
        std::size_t height,
        std::size_t width,
        const double K[9],
        const double pose[16],
        const double* rgb = nullptr,
        double depth_scale = 1.0,
        double depth_trunc = 5.0);

    // Extract an indexed watertight triangle mesh at the zero-level isosurface
    // using Marching Cubes directly over the sparse voxel blocks.
    TsdfMesh extract_mesh() const;

    // Extract zero-crossing surface points (N * 3 row-major).
    std::vector<double> extract_point_cloud() const;

    std::size_t num_blocks() const noexcept;
    double voxel_size() const noexcept;
    double sdf_trunc() const noexcept;
    int block_size() const noexcept;
    bool has_color() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace slimcv::vision3d
