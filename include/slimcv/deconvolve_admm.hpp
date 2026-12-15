#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace slimcv {

struct RichardsonLucy3DOptions {
    std::size_t num_iter = 30;
    bool accelerated = true;
    bool reflective_bc = true;
    bool clip = true;
    double eps = 1e-12;
};

struct DeconvolveTvAdmmOptions {
    double lam = 0.01;
    double rho = 1.0;
    std::size_t max_iters = 100;
    double tol = 1e-4;
    bool isotropic = true;
};

/// 2D/3D Richardson-Lucy deconvolution with optional Biggs-Andrews vector
/// acceleration and reflective boundary padding/edgetaper via slimcv::fft.
std::vector<double> richardson_lucy_3d(
    const double* image,
    std::span<const std::size_t> image_shape,
    const double* psf,
    std::span<const std::size_t> psf_shape,
    const RichardsonLucy3DOptions& options = {});

/// 2D/3D Total Variation ADMM deconvolution with closed-form Fourier x-update
/// and isotropic/anisotropic shrinkage z-update.
std::vector<double> deconvolve_tv_admm(
    const double* image,
    std::span<const std::size_t> image_shape,
    const double* psf,
    std::span<const std::size_t> psf_shape,
    const DeconvolveTvAdmmOptions& options = {});

} // namespace slimcv
