#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace slimcv {

enum class DiffusionMethod {
    pm_g1,
    pm_g2,
    ced,
};

enum class DiffusionScheme {
    aos,
    explicit_scheme,
};

enum class DomainTransformMode {
    rf,
    nc,
    ic,
};

DiffusionMethod parse_diffusion_method(const std::string& method);
DiffusionScheme parse_diffusion_scheme(const std::string& scheme);
DomainTransformMode parse_domain_transform_mode(const std::string& mode);

bool anisotropic_diffusion_into(
    const float* src,
    float* dst,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    DiffusionMethod method = DiffusionMethod::pm_g2,
    double kappa = 0.1,
    int num_iter = 20,
    double tau = 0.25,
    double sigma = 1.0,
    double rho = 4.0,
    DiffusionScheme scheme = DiffusionScheme::aos);

bool anisotropic_diffusion_into(
    const double* src,
    double* dst,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    DiffusionMethod method = DiffusionMethod::pm_g2,
    double kappa = 0.1,
    int num_iter = 20,
    double tau = 0.25,
    double sigma = 1.0,
    double rho = 4.0,
    DiffusionScheme scheme = DiffusionScheme::aos);

bool domain_transform_into(
    const float* src,
    float* dst,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double sigma_s = 10.0,
    double sigma_r = 0.2,
    int num_iter = 3,
    DomainTransformMode mode = DomainTransformMode::rf,
    const float* guide = nullptr,
    std::size_t guide_channels = 0);

bool domain_transform_into(
    const double* src,
    double* dst,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double sigma_s = 10.0,
    double sigma_r = 0.2,
    int num_iter = 3,
    DomainTransformMode mode = DomainTransformMode::rf,
    const double* guide = nullptr,
    std::size_t guide_channels = 0);

struct SteerablePyramidResult {
    std::size_t height = 0;
    std::size_t width = 0;
    std::size_t channels = 0;
    int num_scales = 0;
    int num_orientations = 0;
    std::vector<double> highpass;
    std::vector<std::vector<std::vector<double>>> bands;
    std::vector<double> lowpass;
    std::vector<double> reconstructed;
};

SteerablePyramidResult steerable_pyramid(
    const double* image,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    int num_scales = 3,
    int num_orientations = 4,
    bool return_reconstructed = false);

} // namespace slimcv
