#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace slimcv {

enum class UsacSampler { uniform, prosac, napsac };
enum class UsacScore { ransac, msac, magsac_pp };

struct UsacOptions {
    UsacSampler sampler = UsacSampler::prosac;
    UsacScore score = UsacScore::magsac_pp;
    double threshold = 3.0;
    double confidence = 0.99;
    std::size_t min_iterations = 50;
    std::size_t max_iterations = 5000;
    bool local_optimization = true;
    std::size_t lo_inner_iters = 10;
    bool sprt = true;
    std::uint64_t seed = 42;
    double napsac_radius = 20.0;
};

struct UsacResult {
    std::vector<double> model;
    std::vector<std::uint8_t> inliers;
    std::vector<double> weights;
    std::size_t inlier_count = 0;
    std::size_t iterations = 0;
    double score = 0.0;  // Higher is better across all scoring modes.
    bool success = false;
};

// Problem specification for the generalized USAC robust estimation loop.
struct UsacModelSpec {
    std::size_t min_samples = 0;
    std::size_t model_dim = 0;
    std::size_t dof = 1;          // Residual chi-square degrees of freedom (1..4).
    std::size_t spatial_dim = 2;  // Spatial point dimension for NAPSAC sampling.
    const double* spatial_coords = nullptr;

    // Generate 0..K candidate models from `min_samples` point indices.
    // Appends or writes `K * model_dim` doubles into `models` and returns `K`.
    std::function<std::size_t(const std::size_t* indices, std::vector<double>& models)> estimate_minimal;

    // Weighted non-minimal refit from `count` indices with per-point weights.
    std::function<bool(const std::size_t* indices, const double* weights, std::size_t count, double* model)>
        estimate_weighted;

    // Non-negative geometric residual for point `idx` under `model`.
    std::function<double(std::size_t idx, const double* model)> residual;
};

// Generalized USAC loop supporting Uniform/PROSAC/NAPSAC, RANSAC/MSAC/MAGSAC++,
// LO-RANSAC IRLS refinement, and Wald's SPRT early rejection.
UsacResult usac_solve(std::size_t n, const UsacModelSpec& spec, const UsacOptions& opt = {});

// 2D Homography (4-pt normalized DLT + weighted DLT/LM refinement, forward reproj error).
// Input buffers hold n interleaved (x, y) pairs. Result model has 9 row-major doubles.
UsacResult usac_homography(const double* src, const double* dst, std::size_t n,
                           const UsacOptions& opt = {});

// Fundamental matrix (7-pt cubic minimal + normalized 8-pt weighted refit, rank-2, Sampson distance).
// Input buffers hold n interleaved (x, y) pairs. Result model has 9 row-major doubles.
UsacResult usac_fundamental(const double* src, const double* dst, std::size_t n,
                            const UsacOptions& opt = {});

// Essential matrix (normalized 8-pt with [1, 1, 0] singular constraint, Sampson distance).
// Input buffers hold n interleaved normalized (x, y) pairs. Result model has 9 row-major doubles.
UsacResult usac_essential(const double* pts1_norm, const double* pts2_norm, std::size_t n,
                          const UsacOptions& opt = {});

// 2D Affine transform (3-pt minimal + weighted LS refit, 2D Euclidean error).
// Input buffers hold n interleaved (x, y) pairs. Result model has 9 row-major doubles.
UsacResult usac_affine2d(const double* src, const double* dst, std::size_t n,
                         const UsacOptions& opt = {});

// 2D Similarity transform (2-pt minimal + weighted Procrustes refit, 2D Euclidean error).
// Input buffers hold n interleaved (x, y) pairs. Result model has 9 row-major doubles.
UsacResult usac_similarity2d(const double* src, const double* dst, std::size_t n,
                             const UsacOptions& opt = {});

// 2D Line [a, b, c] with a^2 + b^2 = 1 and a*x + b*y + c = 0 (2-pt minimal + weighted TLS refit).
// Input buffer holds n interleaved (x, y) pairs. Result model has 3 doubles.
UsacResult usac_line2d(const double* pts, std::size_t n, const UsacOptions& opt = {});

// 3D Plane [a, b, c, d] with a^2 + b^2 + c^2 = 1 and a*x + b*y + c*z + d = 0 (3-pt minimal + weighted TLS refit).
// Input buffer holds n interleaved (x, y, z) triples. Result model has 4 doubles.
UsacResult usac_plane3d(const double* pts, std::size_t n, const UsacOptions& opt = {});

}  // namespace slimcv
