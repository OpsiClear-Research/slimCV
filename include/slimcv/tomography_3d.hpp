#pragma once

#include <array>
#include <cstddef>
#include <vector>

namespace slimcv {

enum class ConeBeamFilter {
    ramp,
    shepp_logan,
    cosine,
    hamming,
    hann,
    none,
};

struct ConeBeamGeometry {
    std::size_t n_angles = 0;
    std::size_t det_v = 0;
    std::size_t det_u = 0;
    std::array<std::size_t, 3> volume_shape{0, 0, 0};  // (Z, Y, X)
    double dso = 200.0;
    double dsd = 400.0;
};

// Matched ray-driven trilinear forward projector A:
// volume (Z, Y, X) -> projections (n_angles, det_v, det_u).
void cone_beam_forward_3d(
    const double* volume,
    const double* angles,
    const ConeBeamGeometry& geom,
    double* projections);

// Exact algebraic transpose A^T of cone_beam_forward_3d:
// projections (n_angles, det_v, det_u) -> volume (Z, Y, X).
void cone_beam_adjoint_3d(
    const double* projections,
    const double* angles,
    const ConeBeamGeometry& geom,
    double* volume);

// 3D circular cone-beam Feldkamp-Davis-Kress (FDK) filtered backprojection.
// projections: (n_angles, det_v, det_u), angles: (n_angles,) in radians.
// Returns (Z, Y, X) float64 volume.
std::vector<double> iradon_fdk_3d(
    const float* projections,
    const double* angles,
    const ConeBeamGeometry& geom,
    ConeBeamFilter filter = ConeBeamFilter::ramp);

std::vector<double> iradon_fdk_3d(
    const double* projections,
    const double* angles,
    const ConeBeamGeometry& geom,
    ConeBeamFilter filter = ConeBeamFilter::ramp);

// 3D cone-beam CGLS iterative reconstruction using matched exact (A, A^T).
// Minimizes ||A x - b||_2^2 + damping^2 ||x||_2^2.
std::vector<double> iradon_cgls_3d(
    const float* projections,
    const double* angles,
    const ConeBeamGeometry& geom,
    int num_iter = 15,
    double damping = 0.0);

std::vector<double> iradon_cgls_3d(
    const double* projections,
    const double* angles,
    const ConeBeamGeometry& geom,
    int num_iter = 15,
    double damping = 0.0);

}  // namespace slimcv
