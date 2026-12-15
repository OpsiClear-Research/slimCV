#include "slimcv/vision3d_gsplat.hpp"

#include "execution.hpp"
#include "slimcv/runtime.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace slimcv::vision3d {
namespace {

constexpr std::size_t kTileSize = 16;
constexpr double kPowerCutoff = -30.0;

struct CameraParams {
    double r[9]{};
    double t[3]{};
    double fx = 0.0;
    double fy = 0.0;
    double cx = 0.0;
    double cy = 0.0;
    double lim_x = 0.0;
    double lim_y = 0.0;
};

struct ActiveGaussian {
    std::size_t orig_idx = 0;
    double z_c = 0.0;
    double u = 0.0;
    double v = 0.0;
    double cxx = 0.0;
    double cxy = 0.0;
    double cyy = 0.0;
    double opacity = 0.0;
    std::array<double, 3> color{};
    std::size_t tx_min = 0;
    std::size_t tx_max = 0;
    std::size_t ty_min = 0;
    std::size_t ty_max = 0;
};

struct ActiveGrad {
    double d_c[3]{};
    double d_z = 0.0;
    double d_opacity = 0.0;
    double d_u = 0.0;
    double d_v = 0.0;
    double g_cxx = 0.0;
    double g_cxy = 0.0;
    double g_cyy = 0.0;
};

struct PixelStep {
    std::size_t active_idx = 0;
    double T = 1.0;
    double g = 0.0;
    double alpha = 0.0;
    double dx = 0.0;
    double dy = 0.0;
    bool clamped = false;
};

struct PreparedScene {
    CameraParams cam{};
    std::vector<ActiveGaussian> active;
    std::vector<std::size_t> tile_offsets;
    std::vector<std::size_t> tile_gaussians;
    std::size_t num_tiles_x = 0;
    std::size_t num_tiles_y = 0;
    std::size_t num_tiles = 0;
};

void check_finite_array(const double* ptr, std::size_t count, const char* name) {
    if (count > 0 && ptr == nullptr) {
        throw std::invalid_argument(std::string(name) + " pointer must not be null");
    }
    for (std::size_t i = 0; i < count; ++i) {
        if (!std::isfinite(ptr[i])) {
            throw std::invalid_argument(std::string(name) + " must contain only finite values");
        }
    }
}

CameraParams validate_and_extract(
    const double* means,
    const double* scales,
    const double* quats,
    const double* opacities,
    const double* colors,
    std::size_t n_gaussians,
    const double* viewmat,
    const double* K,
    std::size_t height,
    std::size_t width,
    const std::array<double, 3>& bg_color,
    double near_plane,
    double eps2d) {
    if (height == 0 || width == 0) {
        throw std::invalid_argument("height and width must be positive");
    }
    if (!std::isfinite(near_plane) || near_plane <= 0.0) {
        throw std::invalid_argument("near_plane must be finite and > 0");
    }
    if (!std::isfinite(eps2d) || eps2d < 0.0) {
        throw std::invalid_argument("eps2d must be finite and >= 0");
    }
    if (!std::isfinite(bg_color[0]) || !std::isfinite(bg_color[1]) || !std::isfinite(bg_color[2])) {
        throw std::invalid_argument("bg_color must contain only finite values");
    }
    check_finite_array(viewmat, 16, "viewmat");
    check_finite_array(K, 9, "K");

    const double fx = K[0];
    const double cx = K[2];
    const double fy = K[4];
    const double cy = K[5];
    if (fx <= 0.0 || fy <= 0.0) {
        throw std::invalid_argument("K focal lengths fx and fy must be > 0");
    }

    if (n_gaussians > 0) {
        check_finite_array(means, n_gaussians * 3, "means");
        check_finite_array(scales, n_gaussians * 3, "scales");
        check_finite_array(quats, n_gaussians * 4, "quats");
        check_finite_array(opacities, n_gaussians, "opacities");
        check_finite_array(colors, n_gaussians * 3, "colors");

        for (std::size_t i = 0; i < n_gaussians; ++i) {
            const double* s = scales + i * 3;
            if (s[0] <= 0.0 || s[1] <= 0.0 || s[2] <= 0.0) {
                throw std::invalid_argument("scales must be strictly positive");
            }
            const double* q = quats + i * 4;
            const double n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
            if (n2 <= 1e-24) {
                throw std::invalid_argument("quats must have non-zero norm");
            }
        }
    }

    CameraParams cam;
    cam.r[0] = viewmat[0]; cam.r[1] = viewmat[1]; cam.r[2] = viewmat[2];
    cam.r[3] = viewmat[4]; cam.r[4] = viewmat[5]; cam.r[5] = viewmat[6];
    cam.r[6] = viewmat[8]; cam.r[7] = viewmat[9]; cam.r[8] = viewmat[10];
    cam.t[0] = viewmat[3];
    cam.t[1] = viewmat[7];
    cam.t[2] = viewmat[11];
    cam.fx = fx;
    cam.fy = fy;
    cam.cx = cx;
    cam.cy = cy;

    const double wf = static_cast<double>(width);
    const double hf = static_cast<double>(height);
    cam.lim_x = 1.3 * std::max(0.5 * wf / fx, std::max(std::abs(cx) / fx, std::abs(wf - cx) / fx));
    cam.lim_y = 1.3 * std::max(0.5 * hf / fy, std::max(std::abs(cy) / fy, std::abs(hf - cy) / fy));
    return cam;
}

inline void quat_to_rot(double w, double x, double y, double z, double R[9]) noexcept {
    const double xx = x * x;
    const double yy = y * y;
    const double zz = z * z;
    const double xy = x * y;
    const double xz = x * z;
    const double yz = y * z;
    const double wx = w * x;
    const double wy = w * y;
    const double wz = w * z;

    R[0] = 1.0 - 2.0 * (yy + zz);
    R[1] = 2.0 * (xy - wz);
    R[2] = 2.0 * (xz + wy);

    R[3] = 2.0 * (xy + wz);
    R[4] = 1.0 - 2.0 * (xx + zz);
    R[5] = 2.0 * (yz - wx);

    R[6] = 2.0 * (xz - wy);
    R[7] = 2.0 * (yz + wx);
    R[8] = 1.0 - 2.0 * (xx + yy);
}

inline void compute_cov_cam_and_J(
    const CameraParams& cam,
    const double* mean,
    const double* scale,
    const double* quat_raw,
    double eps2d,
    double& xc, double& yc, double& zc,
    double& j00, double& j02, double& j11, double& j12,
    bool& clamp_x, bool& clamp_y,
    double& xc_c, double& yc_c,
    double& q_norm,
    double q_unit[4],
    double R_q[9],
    double M[9],
    double Sigma_cam[9],
    double& a, double& b, double& c) noexcept {
    xc = cam.r[0] * mean[0] + cam.r[1] * mean[1] + cam.r[2] * mean[2] + cam.t[0];
    yc = cam.r[3] * mean[0] + cam.r[4] * mean[1] + cam.r[5] * mean[2] + cam.t[1];
    zc = cam.r[6] * mean[0] + cam.r[7] * mean[1] + cam.r[8] * mean[2] + cam.t[2];

    q_norm = std::sqrt(
        quat_raw[0] * quat_raw[0] + quat_raw[1] * quat_raw[1] +
        quat_raw[2] * quat_raw[2] + quat_raw[3] * quat_raw[3]);
    const double inv_qn = 1.0 / q_norm;
    q_unit[0] = quat_raw[0] * inv_qn;
    q_unit[1] = quat_raw[1] * inv_qn;
    q_unit[2] = quat_raw[2] * inv_qn;
    q_unit[3] = quat_raw[3] * inv_qn;

    quat_to_rot(q_unit[0], q_unit[1], q_unit[2], q_unit[3], R_q);

    // M = R_q * diag(s)
    for (int row = 0; row < 3; ++row) {
        M[row * 3 + 0] = R_q[row * 3 + 0] * scale[0];
        M[row * 3 + 1] = R_q[row * 3 + 1] * scale[1];
        M[row * 3 + 2] = R_q[row * 3 + 2] * scale[2];
    }

    // T = R_view * M, Sigma_cam = T * T^T
    double T[9]{};
    for (int r = 0; r < 3; ++r) {
        for (int col = 0; col < 3; ++col) {
            T[r * 3 + col] =
                cam.r[r * 3 + 0] * M[0 * 3 + col] +
                cam.r[r * 3 + 1] * M[1 * 3 + col] +
                cam.r[r * 3 + 2] * M[2 * 3 + col];
        }
    }
    for (int r = 0; r < 3; ++r) {
        for (int col = 0; col < 3; ++col) {
            Sigma_cam[r * 3 + col] =
                T[r * 3 + 0] * T[col * 3 + 0] +
                T[r * 3 + 1] * T[col * 3 + 1] +
                T[r * 3 + 2] * T[col * 3 + 2];
        }
    }

    const double inv_z = 1.0 / zc;
    const double inv_z2 = inv_z * inv_z;
    const double tx = xc * inv_z;
    const double ty = yc * inv_z;
    clamp_x = (tx < -cam.lim_x || tx > cam.lim_x);
    clamp_y = (ty < -cam.lim_y || ty > cam.lim_y);
    xc_c = clamp_x ? (tx > cam.lim_x ? cam.lim_x * zc : -cam.lim_x * zc) : xc;
    yc_c = clamp_y ? (ty > cam.lim_y ? cam.lim_y * zc : -cam.lim_y * zc) : yc;

    j00 = cam.fx * inv_z;
    j02 = -cam.fx * xc_c * inv_z2;
    j11 = cam.fy * inv_z;
    j12 = -cam.fy * yc_c * inv_z2;

    // A = J * Sigma_cam (2x3)
    const double a00 = j00 * Sigma_cam[0] + j02 * Sigma_cam[6];
    const double a01 = j00 * Sigma_cam[1] + j02 * Sigma_cam[7];
    const double a02 = j00 * Sigma_cam[2] + j02 * Sigma_cam[8];
    const double a11 = j11 * Sigma_cam[4] + j12 * Sigma_cam[7];
    const double a12 = j11 * Sigma_cam[5] + j12 * Sigma_cam[8];

    a = a00 * j00 + a02 * j02 + eps2d;
    b = a01 * j11 + a02 * j12;
    c = a11 * j11 + a12 * j12 + eps2d;
}

PreparedScene prepare_scene(
    const CameraParams& cam,
    const double* means,
    const double* scales,
    const double* quats,
    const double* opacities,
    const double* colors,
    std::size_t n_gaussians,
    std::size_t height,
    std::size_t width,
    double near_plane,
    double eps2d,
    std::vector<std::int64_t>& radii) {
    PreparedScene scene;
    scene.cam = cam;
    scene.num_tiles_x = (width + kTileSize - 1) / kTileSize;
    scene.num_tiles_y = (height + kTileSize - 1) / kTileSize;
    scene.num_tiles = scene.num_tiles_x * scene.num_tiles_y;

    radii.assign(n_gaussians, 0);
    scene.active.reserve(n_gaussians);

    const double wf = static_cast<double>(width);
    const double hf = static_cast<double>(height);

    for (std::size_t i = 0; i < n_gaussians; ++i) {
        const double* mean = means + i * 3;
        const double zc = cam.r[6] * mean[0] + cam.r[7] * mean[1] + cam.r[8] * mean[2] + cam.t[2];
        if (zc <= near_plane) {
            continue;
        }

        double xc = 0.0, yc = 0.0, zc_chk = 0.0;
        double j00 = 0.0, j02 = 0.0, j11 = 0.0, j12 = 0.0;
        bool clamp_x = false, clamp_y = false;
        double xc_c = 0.0, yc_c = 0.0, q_norm = 0.0;
        double q_unit[4]{};
        double R_q[9]{};
        double M[9]{};
        double Sigma_cam[9]{};
        double a = 0.0, b = 0.0, c = 0.0;

        compute_cov_cam_and_J(
            cam, mean, scales + i * 3, quats + i * 4, eps2d,
            xc, yc, zc_chk, j00, j02, j11, j12,
            clamp_x, clamp_y, xc_c, yc_c, q_norm, q_unit, R_q, M, Sigma_cam, a, b, c);

        const double det = a * c - b * b;
        if (!(det > 1e-18) || !std::isfinite(det)) {
            continue;
        }
        const double inv_det = 1.0 / det;
        const double cxx = c * inv_det;
        const double cxy = -b * inv_det;
        const double cyy = a * inv_det;

        const double mid = 0.5 * (a + c);
        const double diff = 0.5 * (a - c);
        const double disc = std::sqrt(std::max(0.0, diff * diff + b * b));
        const double lambda_max = mid + disc;
        const std::int64_t rad = static_cast<std::int64_t>(std::ceil(3.0 * std::sqrt(std::max(0.0, lambda_max))));
        if (rad <= 0) {
            continue;
        }

        const double u = cam.fx * (xc / zc) + cam.cx;
        const double v = cam.fy * (yc / zc) + cam.cy;
        const double rf = static_cast<double>(rad);
        const double x_min_d = std::floor(u - rf);
        const double x_max_d = std::ceil(u + rf);
        const double y_min_d = std::floor(v - rf);
        const double y_max_d = std::ceil(v + rf);

        if (x_max_d < 0.0 || x_min_d >= wf || y_max_d < 0.0 || y_min_d >= hf) {
            continue;
        }

        const std::size_t x_min = static_cast<std::size_t>(std::max(0.0, x_min_d));
        const std::size_t x_max = static_cast<std::size_t>(std::min(wf - 1.0, x_max_d));
        const std::size_t y_min = static_cast<std::size_t>(std::max(0.0, y_min_d));
        const std::size_t y_max = static_cast<std::size_t>(std::min(hf - 1.0, y_max_d));
        if (x_min > x_max || y_min > y_max) {
            continue;
        }

        radii[i] = rad;

        ActiveGaussian ag;
        ag.orig_idx = i;
        ag.z_c = zc;
        ag.u = u;
        ag.v = v;
        ag.cxx = cxx;
        ag.cxy = cxy;
        ag.cyy = cyy;
        ag.opacity = std::clamp(opacities[i], 0.0, 1.0);
        ag.color = {colors[i * 3 + 0], colors[i * 3 + 1], colors[i * 3 + 2]};
        ag.tx_min = x_min / kTileSize;
        ag.tx_max = x_max / kTileSize;
        ag.ty_min = y_min / kTileSize;
        ag.ty_max = y_max / kTileSize;
        scene.active.push_back(ag);
    }

    // Front-to-back sort with deterministic tie-breaking by orig_idx.
    std::sort(
        scene.active.begin(),
        scene.active.end(),
        [](const ActiveGaussian& lhs, const ActiveGaussian& rhs) noexcept {
            if (lhs.z_c != rhs.z_c) {
                return lhs.z_c < rhs.z_c;
            }
            return lhs.orig_idx < rhs.orig_idx;
        });

    std::vector<std::size_t> tile_counts(scene.num_tiles, 0);
    for (const ActiveGaussian& ag : scene.active) {
        for (std::size_t ty = ag.ty_min; ty <= ag.ty_max; ++ty) {
            const std::size_t row_off = ty * scene.num_tiles_x;
            for (std::size_t tx = ag.tx_min; tx <= ag.tx_max; ++tx) {
                ++tile_counts[row_off + tx];
            }
        }
    }

    scene.tile_offsets.resize(scene.num_tiles + 1, 0);
    for (std::size_t t = 0; t < scene.num_tiles; ++t) {
        scene.tile_offsets[t + 1] = scene.tile_offsets[t] + tile_counts[t];
    }

    scene.tile_gaussians.resize(scene.tile_offsets[scene.num_tiles]);
    std::vector<std::size_t> tile_cursor = scene.tile_offsets;
    for (std::size_t a_idx = 0; a_idx < scene.active.size(); ++a_idx) {
        const ActiveGaussian& ag = scene.active[a_idx];
        for (std::size_t ty = ag.ty_min; ty <= ag.ty_max; ++ty) {
            const std::size_t row_off = ty * scene.num_tiles_x;
            for (std::size_t tx = ag.tx_min; tx <= ag.tx_max; ++tx) {
                const std::size_t tile_id = row_off + tx;
                scene.tile_gaussians[tile_cursor[tile_id]++] = a_idx;
            }
        }
    }

    return scene;
}

}  // namespace

GsplatForwardResult rasterize_gaussians_3d(
    const double* means,
    const double* scales,
    const double* quats,
    const double* opacities,
    const double* colors,
    std::size_t n_gaussians,
    const double* viewmat,
    const double* K,
    std::size_t height,
    std::size_t width,
    const std::array<double, 3>& bg_color,
    double near_plane,
    double eps2d) {
    const CameraParams cam = validate_and_extract(
        means, scales, quats, opacities, colors, n_gaussians,
        viewmat, K, height, width, bg_color, near_plane, eps2d);

    GsplatForwardResult out;
    out.height = height;
    out.width = width;
    const std::size_t npix = height * width;
    out.image.resize(npix * 3);
    out.depth.resize(npix, 0.0);
    out.alpha.resize(npix, 0.0);

    if (n_gaussians == 0) {
        for (std::size_t p = 0; p < npix; ++p) {
            out.image[p * 3 + 0] = bg_color[0];
            out.image[p * 3 + 1] = bg_color[1];
            out.image[p * 3 + 2] = bg_color[2];
        }
        return out;
    }

    const PreparedScene scene = prepare_scene(
        cam, means, scales, quats, opacities, colors, n_gaussians,
        height, width, near_plane, eps2d, out.radii);

    const std::size_t work_est = npix + scene.tile_gaussians.size() * 32;
    const int workers = std::max(1, detail::active_workers(work_est));

    detail::partition(scene.num_tiles, workers, [&](std::size_t t_begin, std::size_t t_end, std::size_t) {
        for (std::size_t t = t_begin; t < t_end; ++t) {
            const std::size_t ty = t / scene.num_tiles_x;
            const std::size_t tx = t % scene.num_tiles_x;
            const std::size_t py0 = ty * kTileSize;
            const std::size_t py1 = std::min(height, py0 + kTileSize);
            const std::size_t px0 = tx * kTileSize;
            const std::size_t px1 = std::min(width, px0 + kTileSize);

            const std::size_t g_begin = scene.tile_offsets[t];
            const std::size_t g_end = scene.tile_offsets[t + 1];

            for (std::size_t py = py0; py < py1; ++py) {
                const double py_d = static_cast<double>(py);
                for (std::size_t px = px0; px < px1; ++px) {
                    const double px_d = static_cast<double>(px);
                    const std::size_t pix = py * width + px;

                    double T = 1.0;
                    double c0 = 0.0;
                    double c1 = 0.0;
                    double c2 = 0.0;
                    double depth_acc = 0.0;

                    for (std::size_t pos = g_begin; pos < g_end; ++pos) {
                        const ActiveGaussian& ag = scene.active[scene.tile_gaussians[pos]];
                        const double dx = px_d - ag.u;
                        const double dy = py_d - ag.v;
                        const double power = -0.5 * (
                            ag.cxx * dx * dx +
                            2.0 * ag.cxy * dx * dy +
                            ag.cyy * dy * dy);
                        if (power < kPowerCutoff) {
                            continue;
                        }
                        const double gauss = std::exp(power);
                        const double alpha_i = std::min(0.99, ag.opacity * gauss);
                        const double w = T * alpha_i;
                        c0 += w * ag.color[0];
                        c1 += w * ag.color[1];
                        c2 += w * ag.color[2];
                        depth_acc += w * ag.z_c;
                        T *= (1.0 - alpha_i);
                    }

                    out.image[pix * 3 + 0] = c0 + T * bg_color[0];
                    out.image[pix * 3 + 1] = c1 + T * bg_color[1];
                    out.image[pix * 3 + 2] = c2 + T * bg_color[2];
                    out.depth[pix] = depth_acc;
                    out.alpha[pix] = 1.0 - T;
                }
            }
        }
    });

    return out;
}

GsplatBackwardResult rasterize_gaussians_3d_backward(
    const double* means,
    const double* scales,
    const double* quats,
    const double* opacities,
    const double* colors,
    std::size_t n_gaussians,
    const double* viewmat,
    const double* K,
    std::size_t height,
    std::size_t width,
    const double* d_image,
    const double* d_depth,
    const double* d_alpha,
    const std::array<double, 3>& bg_color,
    double near_plane,
    double eps2d) {
    const CameraParams cam = validate_and_extract(
        means, scales, quats, opacities, colors, n_gaussians,
        viewmat, K, height, width, bg_color, near_plane, eps2d);

    const std::size_t npix = height * width;
    if (d_image != nullptr) {
        check_finite_array(d_image, npix * 3, "d_image");
    }
    if (d_depth != nullptr) {
        check_finite_array(d_depth, npix, "d_depth");
    }
    if (d_alpha != nullptr) {
        check_finite_array(d_alpha, npix, "d_alpha");
    }

    GsplatBackwardResult out;
    out.d_means.assign(n_gaussians * 3, 0.0);
    out.d_scales.assign(n_gaussians * 3, 0.0);
    out.d_quats.assign(n_gaussians * 4, 0.0);
    out.d_opacities.assign(n_gaussians, 0.0);
    out.d_colors.assign(n_gaussians * 3, 0.0);

    if (n_gaussians == 0) {
        return out;
    }

    std::vector<std::int64_t> radii;
    const PreparedScene scene = prepare_scene(
        cam, means, scales, quats, opacities, colors, n_gaussians,
        height, width, near_plane, eps2d, radii);

    const std::size_t n_active = scene.active.size();
    if (n_active == 0) {
        return out;
    }

    const std::size_t work_est = npix + scene.tile_gaussians.size() * 64;
    const int workers = std::max(1, detail::active_workers(work_est));
    const std::size_t n_workers = static_cast<std::size_t>(workers);

    std::vector<ActiveGrad> local_grads(n_workers * n_active);

    detail::partition(scene.num_tiles, workers, [&](std::size_t t_begin, std::size_t t_end, std::size_t wid) {
        ActiveGrad* w_grad = local_grads.data() + wid * n_active;
        std::vector<PixelStep> steps;

        for (std::size_t t = t_begin; t < t_end; ++t) {
            const std::size_t g_begin = scene.tile_offsets[t];
            const std::size_t g_end = scene.tile_offsets[t + 1];
            if (g_begin == g_end) {
                continue;
            }

            const std::size_t ty = t / scene.num_tiles_x;
            const std::size_t tx = t % scene.num_tiles_x;
            const std::size_t py0 = ty * kTileSize;
            const std::size_t py1 = std::min(height, py0 + kTileSize);
            const std::size_t px0 = tx * kTileSize;
            const std::size_t px1 = std::min(width, px0 + kTileSize);

            for (std::size_t py = py0; py < py1; ++py) {
                const double py_d = static_cast<double>(py);
                for (std::size_t px = px0; px < px1; ++px) {
                    const double px_d = static_cast<double>(px);
                    const std::size_t pix = py * width + px;

                    const double di0 = d_image ? d_image[pix * 3 + 0] : 0.0;
                    const double di1 = d_image ? d_image[pix * 3 + 1] : 0.0;
                    const double di2 = d_image ? d_image[pix * 3 + 2] : 0.0;
                    const double dd = d_depth ? d_depth[pix] : 0.0;
                    const double da = d_alpha ? d_alpha[pix] : 0.0;
                    if (di0 == 0.0 && di1 == 0.0 && di2 == 0.0 && dd == 0.0 && da == 0.0) {
                        continue;
                    }

                    steps.clear();
                    double T = 1.0;
                    for (std::size_t pos = g_begin; pos < g_end; ++pos) {
                        const std::size_t a_idx = scene.tile_gaussians[pos];
                        const ActiveGaussian& ag = scene.active[a_idx];
                        const double dx = px_d - ag.u;
                        const double dy = py_d - ag.v;
                        const double power = -0.5 * (
                            ag.cxx * dx * dx +
                            2.0 * ag.cxy * dx * dy +
                            ag.cyy * dy * dy);
                        if (power < kPowerCutoff) {
                            continue;
                        }
                        const double g = std::exp(power);
                        const double raw_alpha = ag.opacity * g;
                        const bool clamped = (raw_alpha >= 0.99);
                        const double alpha_i = clamped ? 0.99 : raw_alpha;

                        steps.push_back(PixelStep{a_idx, T, g, alpha_i, dx, dy, clamped});
                        T *= (1.0 - alpha_i);
                    }

                    double accum_c0 = bg_color[0];
                    double accum_c1 = bg_color[1];
                    double accum_c2 = bg_color[2];
                    double accum_d = 0.0;
                    double tail_T = 1.0;

                    for (std::size_t s = steps.size(); s-- > 0;) {
                        const PixelStep& st = steps[s];
                        const ActiveGaussian& ag = scene.active[st.active_idx];
                        ActiveGrad& gr = w_grad[st.active_idx];

                        const double w = st.T * st.alpha;
                        gr.d_c[0] += w * di0;
                        gr.d_c[1] += w * di1;
                        gr.d_c[2] += w * di2;
                        gr.d_z += w * dd;

                        const double d_alpha_i = st.T * (
                            di0 * (ag.color[0] - accum_c0) +
                            di1 * (ag.color[1] - accum_c1) +
                            di2 * (ag.color[2] - accum_c2) +
                            dd * (ag.z_c - accum_d) +
                            da * tail_T);

                        const double one_m_a = 1.0 - st.alpha;
                        accum_c0 = st.alpha * ag.color[0] + one_m_a * accum_c0;
                        accum_c1 = st.alpha * ag.color[1] + one_m_a * accum_c1;
                        accum_c2 = st.alpha * ag.color[2] + one_m_a * accum_c2;
                        accum_d = st.alpha * ag.z_c + one_m_a * accum_d;
                        tail_T *= one_m_a;

                        if (!st.clamped) {
                            gr.d_opacity += d_alpha_i * st.g;
                            const double d_power = d_alpha_i * ag.opacity * st.g;
                            gr.d_u += d_power * (ag.cxx * st.dx + ag.cxy * st.dy);
                            gr.d_v += d_power * (ag.cxy * st.dx + ag.cyy * st.dy);
                            gr.g_cxx += -0.5 * d_power * st.dx * st.dx;
                            gr.g_cxy += -0.5 * d_power * st.dx * st.dy;
                            gr.g_cyy += -0.5 * d_power * st.dy * st.dy;
                        }
                    }
                }
            }
        }
    });

    // Deterministic reduction across workers + analytical chain rule per active Gaussian.
    for (std::size_t a_idx = 0; a_idx < n_active; ++a_idx) {
        ActiveGrad gr{};
        for (std::size_t wid = 0; wid < n_workers; ++wid) {
            const ActiveGrad& src = local_grads[wid * n_active + a_idx];
            gr.d_c[0] += src.d_c[0];
            gr.d_c[1] += src.d_c[1];
            gr.d_c[2] += src.d_c[2];
            gr.d_z += src.d_z;
            gr.d_opacity += src.d_opacity;
            gr.d_u += src.d_u;
            gr.d_v += src.d_v;
            gr.g_cxx += src.g_cxx;
            gr.g_cxy += src.g_cxy;
            gr.g_cyy += src.g_cyy;
        }

        const ActiveGaussian& ag = scene.active[a_idx];
        const std::size_t orig = ag.orig_idx;

        out.d_colors[orig * 3 + 0] = gr.d_c[0];
        out.d_colors[orig * 3 + 1] = gr.d_c[1];
        out.d_colors[orig * 3 + 2] = gr.d_c[2];

        const double o_raw = opacities[orig];
        out.d_opacities[orig] = (o_raw >= 0.0 && o_raw <= 1.0) ? gr.d_opacity : 0.0;

        // Recompute projection & covariance intermediates in double precision.
        double xc = 0.0, yc = 0.0, zc = 0.0;
        double j00 = 0.0, j02 = 0.0, j11 = 0.0, j12 = 0.0;
        bool clamp_x = false, clamp_y = false;
        double xc_c = 0.0, yc_c = 0.0, q_norm = 0.0;
        double q_unit[4]{};
        double R_q[9]{};
        double M[9]{};
        double Sigma_cam[9]{};
        double a = 0.0, b = 0.0, c = 0.0;

        compute_cov_cam_and_J(
            cam, means + orig * 3, scales + orig * 3, quats + orig * 4, eps2d,
            xc, yc, zc, j00, j02, j11, j12,
            clamp_x, clamp_y, xc_c, yc_c, q_norm, q_unit, R_q, M, Sigma_cam, a, b, c);

        // G_Sigma2d = -C * G_conic * C
        const double t00 = ag.cxx * gr.g_cxx + ag.cxy * gr.g_cxy;
        const double t01 = ag.cxx * gr.g_cxy + ag.cxy * gr.g_cyy;
        const double t10 = ag.cxy * gr.g_cxx + ag.cyy * gr.g_cxy;
        const double t11 = ag.cxy * gr.g_cxy + ag.cyy * gr.g_cyy;

        const double gs00 = -(t00 * ag.cxx + t01 * ag.cxy);
        const double gs01 = -(t00 * ag.cxy + t01 * ag.cyy);
        const double gs10 = -(t10 * ag.cxx + t11 * ag.cxy);
        const double gs11 = -(t10 * ag.cxy + t11 * ag.cyy);

        // G_J = 2 * G_Sigma2d * J * Sigma_cam (we need only (0,0), (0,2), (1,1), (1,2))
        // First compute P = G_Sigma2d * J (2x3):
        // J = [j00, 0, j02; 0, j11, j12]
        const double p00 = gs00 * j00;
        const double p01 = gs01 * j11;
        const double p02 = gs00 * j02 + gs01 * j12;
        const double p10 = gs10 * j00;
        const double p11 = gs11 * j11;
        const double p12 = gs10 * j02 + gs11 * j12;

        const double gj00 = 2.0 * (p00 * Sigma_cam[0] + p01 * Sigma_cam[3] + p02 * Sigma_cam[6]);
        const double gj02 = 2.0 * (p00 * Sigma_cam[2] + p01 * Sigma_cam[5] + p02 * Sigma_cam[8]);
        const double gj11 = 2.0 * (p10 * Sigma_cam[1] + p11 * Sigma_cam[4] + p12 * Sigma_cam[7]);
        const double gj12 = 2.0 * (p10 * Sigma_cam[2] + p11 * Sigma_cam[5] + p12 * Sigma_cam[8]);

        // G_Sigma_cam = J^T * G_Sigma2d * J = J^T * P (3x3)
        double g_sc[9]{};
        g_sc[0] = j00 * p00;
        g_sc[1] = j00 * p01;
        g_sc[2] = j00 * p02;
        g_sc[3] = j11 * p10;
        g_sc[4] = j11 * p11;
        g_sc[5] = j11 * p12;
        g_sc[6] = j02 * p00 + j12 * p10;
        g_sc[7] = j02 * p01 + j12 * p11;
        g_sc[8] = j02 * p02 + j12 * p12;

        // Backprop p_cam from (u, v), z_c, and J
        const double inv_z = 1.0 / zc;
        const double inv_z2 = inv_z * inv_z;
        const double inv_z3 = inv_z2 * inv_z;

        double d_xc = gr.d_u * cam.fx * inv_z;
        double d_yc = gr.d_v * cam.fy * inv_z;
        double d_zc = gr.d_z
                    - gr.d_u * cam.fx * xc * inv_z2
                    - gr.d_v * cam.fy * yc * inv_z2;

        d_zc += gj00 * (-cam.fx * inv_z2);
        d_zc += gj11 * (-cam.fy * inv_z2);

        if (!clamp_x) {
            d_xc += gj02 * (-cam.fx * inv_z2);
            d_zc += gj02 * (2.0 * cam.fx * xc * inv_z3);
        } else {
            d_zc += gj02 * (cam.fx * xc_c * inv_z3);
        }

        if (!clamp_y) {
            d_yc += gj12 * (-cam.fy * inv_z2);
            d_zc += gj12 * (2.0 * cam.fy * yc * inv_z3);
        } else {
            d_zc += gj12 * (cam.fy * yc_c * inv_z3);
        }

        // d_means = R_view^T * d_p_cam
        out.d_means[orig * 3 + 0] = cam.r[0] * d_xc + cam.r[3] * d_yc + cam.r[6] * d_zc;
        out.d_means[orig * 3 + 1] = cam.r[1] * d_xc + cam.r[4] * d_yc + cam.r[7] * d_zc;
        out.d_means[orig * 3 + 2] = cam.r[2] * d_xc + cam.r[5] * d_yc + cam.r[8] * d_zc;

        // G_Sigma_w = R_view^T * G_Sigma_cam * R_view
        double tmp_rw[9]{};
        for (int r = 0; r < 3; ++r) {
            for (int col = 0; col < 3; ++col) {
                tmp_rw[r * 3 + col] =
                    cam.r[0 * 3 + r] * g_sc[0 * 3 + col] +
                    cam.r[1 * 3 + r] * g_sc[1 * 3 + col] +
                    cam.r[2 * 3 + r] * g_sc[2 * 3 + col];
            }
        }
        double g_sw[9]{};
        for (int r = 0; r < 3; ++r) {
            for (int col = 0; col < 3; ++col) {
                g_sw[r * 3 + col] =
                    tmp_rw[r * 3 + 0] * cam.r[0 * 3 + col] +
                    tmp_rw[r * 3 + 1] * cam.r[1 * 3 + col] +
                    tmp_rw[r * 3 + 2] * cam.r[2 * 3 + col];
            }
        }

        // G_M = 2 * G_Sigma_w * M
        double g_M[9]{};
        for (int r = 0; r < 3; ++r) {
            for (int col = 0; col < 3; ++col) {
                g_M[r * 3 + col] = 2.0 * (
                    g_sw[r * 3 + 0] * M[0 * 3 + col] +
                    g_sw[r * 3 + 1] * M[1 * 3 + col] +
                    g_sw[r * 3 + 2] * M[2 * 3 + col]);
            }
        }

        // d_scales[k] = sum_r G_M[r, k] * R_q[r, k]
        const double* sc = scales + orig * 3;
        for (int k = 0; k < 3; ++k) {
            out.d_scales[orig * 3 + k] =
                g_M[0 * 3 + k] * R_q[0 * 3 + k] +
                g_M[1 * 3 + k] * R_q[1 * 3 + k] +
                g_M[2 * 3 + k] * R_q[2 * 3 + k];
        }

        // G_R[r, k] = G_M[r, k] * sc[k]
        double gR[9]{};
        for (int r = 0; r < 3; ++r) {
            gR[r * 3 + 0] = g_M[r * 3 + 0] * sc[0];
            gR[r * 3 + 1] = g_M[r * 3 + 1] * sc[1];
            gR[r * 3 + 2] = g_M[r * 3 + 2] * sc[2];
        }

        const double qw = q_unit[0];
        const double qx = q_unit[1];
        const double qy = q_unit[2];
        const double qz = q_unit[3];

        const double dq_w = 2.0 * (
            qx * (gR[7] - gR[5]) +
            qy * (gR[2] - gR[6]) +
            qz * (gR[3] - gR[1]));
        const double dq_x = 2.0 * (
            -2.0 * qx * (gR[4] + gR[8]) +
            qy * (gR[1] + gR[3]) +
            qz * (gR[2] + gR[6]) +
            qw * (gR[7] - gR[5]));
        const double dq_y = 2.0 * (
            qx * (gR[1] + gR[3]) -
            2.0 * qy * (gR[0] + gR[8]) +
            qz * (gR[5] + gR[7]) +
            qw * (gR[2] - gR[6]));
        const double dq_z = 2.0 * (
            qx * (gR[2] + gR[6]) +
            qy * (gR[5] + gR[7]) -
            2.0 * qz * (gR[0] + gR[4]) +
            qw * (gR[3] - gR[1]));

        const double dot_q = dq_w * qw + dq_x * qx + dq_y * qy + dq_z * qz;
        const double inv_qn = 1.0 / q_norm;
        out.d_quats[orig * 4 + 0] = (dq_w - dot_q * qw) * inv_qn;
        out.d_quats[orig * 4 + 1] = (dq_x - dot_q * qx) * inv_qn;
        out.d_quats[orig * 4 + 2] = (dq_y - dot_q * qy) * inv_qn;
        out.d_quats[orig * 4 + 3] = (dq_z - dot_q * qz) * inv_qn;
    }

    return out;
}

}  // namespace slimcv::vision3d
