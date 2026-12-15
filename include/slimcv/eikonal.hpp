#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace slimcv::eikonal {

/// Sethian's Fast Marching Method on an arbitrary-rank D >= 1 regular grid.
/// - shape: spatial extents (length D >= 1, all > 0)
/// - speed: flattened C-order speed array (> 0; 0 denotes impassable obstacle)
/// - seed_mask: flattened C-order mask (nonzero = Dirichlet boundary seed)
/// - seed_values: optional flattened C-order initial times at seed points (nullptr => 0.0)
/// - spacing: optional per-axis grid spacing of length D (nullptr => all 1.0)
/// Returns flattened C-order travel times; obstacles and unreachable voxels are +inf.
std::vector<double> fast_marching_nd(
    std::span<const std::size_t> shape,
    const double* speed,
    const std::uint8_t* seed_mask,
    const double* seed_values = nullptr,
    const double* spacing = nullptr);

/// Zhao's Fast Sweeping Method on a 2D regular grid (height x width).
std::vector<double> fast_sweeping_2d(
    std::size_t height,
    std::size_t width,
    const double* speed,
    const std::uint8_t* seed_mask,
    const double* seed_values = nullptr,
    double dy = 1.0,
    double dx = 1.0,
    double tol = 1e-9,
    std::size_t max_iters = 50);

/// Zhao's Fast Sweeping Method on a 3D regular grid (depth x height x width).
std::vector<double> fast_sweeping_3d(
    std::size_t depth,
    std::size_t height,
    std::size_t width,
    const double* speed,
    const std::uint8_t* seed_mask,
    const double* seed_values = nullptr,
    double dz = 1.0,
    double dy = 1.0,
    double dx = 1.0,
    double tol = 1e-9,
    std::size_t max_iters = 50);

/// General N-D Fast Sweeping Method (2^D alternating Gauss-Seidel sweeps).
/// Delegates to fast_sweeping_2d / fast_sweeping_3d for D = 2, 3.
std::vector<double> fast_sweeping_nd(
    std::span<const std::size_t> shape,
    const double* speed,
    const std::uint8_t* seed_mask,
    const double* seed_values = nullptr,
    const double* spacing = nullptr,
    double tol = 1e-9,
    std::size_t max_iters = 50);

} // namespace slimcv::eikonal
