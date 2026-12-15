#pragma once

#include <array>
#include <cstddef>

namespace slimcv {

enum class EccMotionType {
    translation = 0,
    euclidean = 1,
    affine = 2,
    homography = 3,
};

struct EccResult {
    double cc = 0.0;
    std::array<double, 9> warp_matrix{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    int iterations = 0;
    bool converged = false;
};

// Evangelidis & Psarakis (2008) Enhanced Correlation Coefficient alignment.
// template_image: (tmpl_h, tmpl_w) grayscale row-major
// input_image:    (in_h, in_w) grayscale row-major
// init_warp:      optional initial warp (6 elements for translation/euclidean/affine, 9 for homography).
//                 If nullptr, starts from identity.
bool find_transform_ecc(
    const double* template_image,
    std::size_t tmpl_h,
    std::size_t tmpl_w,
    const double* input_image,
    std::size_t in_h,
    std::size_t in_w,
    EccMotionType motion_type,
    int max_iters,
    double eps,
    int gauss_filt_size,
    const double* init_warp,
    EccResult& result);

bool find_transform_ecc(
    const float* template_image,
    std::size_t tmpl_h,
    std::size_t tmpl_w,
    const float* input_image,
    std::size_t in_h,
    std::size_t in_w,
    EccMotionType motion_type,
    int max_iters,
    double eps,
    int gauss_filt_size,
    const double* init_warp,
    EccResult& result);

struct FourierMellinResult {
    double angle = 0.0;                   // Rotation angle in degrees in (-180, 180]
    double scale = 1.0;                   // Scale factor (> 0)
    std::array<double, 2> shift{0.0, 0.0}; // (dy, dx) translation shift after derotation/descaling
    std::array<double, 6> matrix{1.0, 0.0, 0.0, 0.0, 1.0, 0.0}; // 2x3 inverse warp matrix (ref -> mov)
};

// Reddy & Chatterji (1996) Fourier-Mellin similarity registration.
// ref, mov: (height, width) grayscale row-major images.
bool fourier_mellin(
    const double* ref,
    const double* mov,
    std::size_t height,
    std::size_t width,
    FourierMellinResult& result);

bool fourier_mellin(
    const float* ref,
    const float* mov,
    std::size_t height,
    std::size_t width,
    FourierMellinResult& result);

} // namespace slimcv
