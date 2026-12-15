#include "slimcv/tracking_mot_video.hpp"

#include "slimcv/optical_flow_fast.hpp"
#include "slimcv/remap.hpp"
#include "slimcv/usac.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace slimcv::tracking {
namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kTwoPi = 2.0 * kPi;

std::string to_lower_ascii(std::string s) {
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

void matmul3x3(const double a[9], const double b[9], double out[9]) noexcept {
    double tmp[9]{};
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            tmp[r * 3 + c] = a[r * 3 + 0] * b[0 * 3 + c] +
                             a[r * 3 + 1] * b[1 * 3 + c] +
                             a[r * 3 + 2] * b[2 * 3 + c];
        }
    }
    std::copy_n(tmp, 9, out);
}

bool invert3x3(const double m[9], double inv[9]) noexcept {
    const double c00 = m[4] * m[8] - m[5] * m[7];
    const double c01 = m[5] * m[6] - m[3] * m[8];
    const double c02 = m[3] * m[7] - m[4] * m[6];
    const double det = m[0] * c00 + m[1] * c01 + m[2] * c02;
    if (!std::isfinite(det) || std::abs(det) < 1e-14) {
        return false;
    }
    const double inv_det = 1.0 / det;
    inv[0] = c00 * inv_det;
    inv[1] = (m[2] * m[7] - m[1] * m[8]) * inv_det;
    inv[2] = (m[1] * m[5] - m[2] * m[4]) * inv_det;
    inv[3] = c01 * inv_det;
    inv[4] = (m[0] * m[8] - m[2] * m[6]) * inv_det;
    inv[5] = (m[2] * m[3] - m[0] * m[5]) * inv_det;
    inv[6] = c02 * inv_det;
    inv[7] = (m[1] * m[6] - m[0] * m[7]) * inv_det;
    inv[8] = (m[0] * m[4] - m[1] * m[3]) * inv_det;
    return true;
}

void normalize_homography_in_place(double m[9]) noexcept {
    if (std::abs(m[8]) > 1e-12) {
        const double inv = 1.0 / m[8];
        for (int i = 0; i < 8; ++i) {
            m[i] *= inv;
        }
        m[8] = 1.0;
    }
}

void box_sum_separable(
    const float* src,
    std::size_t h,
    std::size_t w,
    int radius,
    std::vector<double>& dst) {
    const std::size_t n = h * w;
    std::vector<double> horiz(n, 0.0);
    std::vector<double> row_pref(w + 1, 0.0);

    for (std::size_t y = 0; y < h; ++y) {
        row_pref[0] = 0.0;
        for (std::size_t x = 0; x < w; ++x) {
            row_pref[x + 1] = row_pref[x] + static_cast<double>(src[y * w + x]);
        }
        for (std::size_t x = 0; x < w; ++x) {
            const std::size_t x0 = (x > static_cast<std::size_t>(radius)) ? (x - static_cast<std::size_t>(radius)) : 0;
            const std::size_t x1 = std::min(w, x + static_cast<std::size_t>(radius) + 1);
            horiz[y * w + x] = row_pref[x1] - row_pref[x0];
        }
    }

    dst.assign(n, 0.0);
    std::vector<double> col_pref(h + 1, 0.0);
    for (std::size_t x = 0; x < w; ++x) {
        col_pref[0] = 0.0;
        for (std::size_t y = 0; y < h; ++y) {
            col_pref[y + 1] = col_pref[y] + horiz[y * w + x];
        }
        for (std::size_t y = 0; y < h; ++y) {
            const std::size_t y0 = (y > static_cast<std::size_t>(radius)) ? (y - static_cast<std::size_t>(radius)) : 0;
            const std::size_t y1 = std::min(h, y + static_cast<std::size_t>(radius) + 1);
            dst[y * w + x] = col_pref[y1] - col_pref[y0];
        }
    }
}

std::vector<double> detect_shi_tomasi_corners(
    const float* img,
    std::size_t h,
    std::size_t w,
    int max_corners) {
    const std::size_t n = h * w;
    std::vector<float> gx(n, 0.0f);
    std::vector<float> gy(n, 0.0f);
    slimcv::detail::compute_scharr_f32(img, h, w, gx.data(), gy.data());

    std::vector<float> xx(n), xy(n), yy(n);
    for (std::size_t i = 0; i < n; ++i) {
        const float ix = gx[i];
        const float iy = gy[i];
        xx[i] = ix * ix;
        xy[i] = ix * iy;
        yy[i] = iy * iy;
    }

    std::vector<double> sxx, sxy, syy;
    box_sum_separable(xx.data(), h, w, 2, sxx);
    box_sum_separable(xy.data(), h, w, 2, sxy);
    box_sum_separable(yy.data(), h, w, 2, syy);

    std::vector<double> resp(n, 0.0);
    double max_resp = 0.0;
    const std::size_t margin = std::min<std::size_t>(4, std::min(h, w) / 4);
    for (std::size_t y = margin; y + margin < h; ++y) {
        for (std::size_t x = margin; x + margin < w; ++x) {
            const std::size_t idx = y * w + x;
            const double a = sxx[idx];
            const double b = sxy[idx];
            const double c = syy[idx];
            const double lam_min = 0.5 * ((a + c) - std::hypot(a - c, 2.0 * b));
            if (lam_min > 0.0 && std::isfinite(lam_min)) {
                resp[idx] = lam_min;
                if (lam_min > max_resp) {
                    max_resp = lam_min;
                }
            }
        }
    }

    if (max_resp <= 1e-18) {
        return {};
    }

    struct CornerCand {
        double x = 0.0;
        double y = 0.0;
        double r = 0.0;
    };

    const double thresh = 0.01 * max_resp;
    std::vector<CornerCand> cands;
    const std::size_t r_start = std::max<std::size_t>(1, margin);
    const std::size_t r_end = h - r_start;
    const std::size_t c_start = std::max<std::size_t>(1, margin);
    const std::size_t c_end = w - c_start;

    for (std::size_t y = r_start; y < r_end; ++y) {
        for (std::size_t x = c_start; x < c_end; ++x) {
            const double v = resp[y * w + x];
            if (v <= thresh) {
                continue;
            }
            bool is_max = true;
            for (int dy = -1; dy <= 1 && is_max; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    if (dy == 0 && dx == 0) {
                        continue;
                    }
                    const std::size_t ny = static_cast<std::size_t>(static_cast<std::ptrdiff_t>(y) + dy);
                    const std::size_t nx = static_cast<std::size_t>(static_cast<std::ptrdiff_t>(x) + dx);
                    if (resp[ny * w + nx] > v) {
                        is_max = false;
                        break;
                    }
                }
            }
            if (is_max) {
                cands.push_back({static_cast<double>(x), static_cast<double>(y), v});
            }
        }
    }

    std::sort(cands.begin(), cands.end(), [](const CornerCand& a, const CornerCand& b) {
        return a.r > b.r;
    });

    const std::size_t target = static_cast<std::size_t>(max_corners);
    const double area_per_corner = static_cast<double>(h * w) / static_cast<double>(std::max(1, max_corners));
    const double min_dist = std::clamp(std::sqrt(area_per_corner) * 0.5, 3.0, 14.0);

    std::vector<double> pts;
    pts.reserve(target * 2);
    std::vector<std::uint8_t> kept(cands.size(), 0);

    auto accept_with_dist = [&](double dist_thresh) {
        const double d2 = dist_thresh * dist_thresh;
        for (std::size_t i = 0; i < cands.size() && pts.size() / 2 < target; ++i) {
            if (kept[i]) {
                continue;
            }
            bool far_enough = true;
            const std::size_t m = pts.size() / 2;
            for (std::size_t k = 0; k < m; ++k) {
                const double dx = cands[i].x - pts[2 * k + 0];
                const double dy = cands[i].y - pts[2 * k + 1];
                if (dx * dx + dy * dy < d2) {
                    far_enough = false;
                    break;
                }
            }
            if (far_enough) {
                kept[i] = 1;
                pts.push_back(cands[i].x);
                pts.push_back(cands[i].y);
            }
        }
    };

    accept_with_dist(min_dist);
    if (pts.size() / 2 < std::min<std::size_t>(target, 40)) {
        accept_with_dist(min_dist * 0.35);
    }
    return pts;
}

UsacResult usac_translation2d(
    const double* src,
    const double* dst,
    std::size_t n,
    const UsacOptions& opt) {
    if (!src || !dst || n == 0) {
        return {};
    }
    UsacModelSpec spec;
    spec.min_samples = 1;
    spec.model_dim = 9;
    spec.dof = 2;
    spec.spatial_dim = 2;
    spec.spatial_coords = src;
    spec.estimate_minimal = [src, dst](const std::size_t* indices, std::vector<double>& models) -> std::size_t {
        const std::size_t idx = indices[0];
        const double tx = dst[2 * idx + 0] - src[2 * idx + 0];
        const double ty = dst[2 * idx + 1] - src[2 * idx + 1];
        models.assign({1.0, 0.0, tx, 0.0, 1.0, ty, 0.0, 0.0, 1.0});
        return 1;
    };
    spec.estimate_weighted = [src, dst](const std::size_t* indices, const double* weights,
                                        std::size_t count, double* model) -> bool {
        if (count == 0) {
            return false;
        }
        double wsum = 0.0;
        double sx = 0.0;
        double sy = 0.0;
        for (std::size_t i = 0; i < count; ++i) {
            const std::size_t idx = indices[i];
            const double w = weights ? weights[i] : 1.0;
            if (w <= 0.0) {
                continue;
            }
            sx += w * (dst[2 * idx + 0] - src[2 * idx + 0]);
            sy += w * (dst[2 * idx + 1] - src[2 * idx + 1]);
            wsum += w;
        }
        if (wsum <= 1e-14) {
            return false;
        }
        const double tx = sx / wsum;
        const double ty = sy / wsum;
        const double mat[9] = {1.0, 0.0, tx, 0.0, 1.0, ty, 0.0, 0.0, 1.0};
        std::copy_n(mat, 9, model);
        return true;
    };
    spec.residual = [src, dst](std::size_t idx, const double* model) {
        const double ex = (src[2 * idx + 0] + model[2]) - dst[2 * idx + 0];
        const double ey = (src[2 * idx + 1] + model[5]) - dst[2 * idx + 1];
        return std::hypot(ex, ey);
    };
    return usac_solve(n, spec, opt);
}

bool fit_rigid_weighted(
    const double* src,
    const double* dst,
    const std::size_t* indices,
    const double* weights,
    std::size_t count,
    double* model) {
    if (count < 2) {
        return false;
    }
    double wsum = 0.0;
    double msx = 0.0, msy = 0.0;
    double mdx = 0.0, mdy = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        const std::size_t idx = indices[i];
        const double w = weights ? weights[i] : 1.0;
        if (w <= 0.0) {
            continue;
        }
        msx += w * src[2 * idx + 0];
        msy += w * src[2 * idx + 1];
        mdx += w * dst[2 * idx + 0];
        mdy += w * dst[2 * idx + 1];
        wsum += w;
    }
    if (wsum <= 1e-14) {
        return false;
    }
    msx /= wsum;
    msy /= wsum;
    mdx /= wsum;
    mdy /= wsum;

    double c = 0.0;
    double s = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        const std::size_t idx = indices[i];
        const double w = weights ? weights[i] : 1.0;
        if (w <= 0.0) {
            continue;
        }
        const double px = src[2 * idx + 0] - msx;
        const double py = src[2 * idx + 1] - msy;
        const double qx = dst[2 * idx + 0] - mdx;
        const double qy = dst[2 * idx + 1] - mdy;
        c += w * (qx * px + qy * py);
        s += w * (qy * px - qx * py);
    }
    const double norm = std::hypot(c, s);
    const double cos_t = (norm > 1e-14) ? (c / norm) : 1.0;
    const double sin_t = (norm > 1e-14) ? (s / norm) : 0.0;
    const double tx = mdx - (cos_t * msx - sin_t * msy);
    const double ty = mdy - (sin_t * msx + cos_t * msy);

    model[0] = cos_t;
    model[1] = -sin_t;
    model[2] = tx;
    model[3] = sin_t;
    model[4] = cos_t;
    model[5] = ty;
    model[6] = 0.0;
    model[7] = 0.0;
    model[8] = 1.0;
    return true;
}

UsacResult usac_rigid2d(
    const double* src,
    const double* dst,
    std::size_t n,
    const UsacOptions& opt) {
    if (!src || !dst || n < 2) {
        return {};
    }
    UsacModelSpec spec;
    spec.min_samples = 2;
    spec.model_dim = 9;
    spec.dof = 2;
    spec.spatial_dim = 2;
    spec.spatial_coords = src;
    spec.estimate_minimal = [src, dst](const std::size_t* indices, std::vector<double>& models) -> std::size_t {
        const std::size_t i0 = indices[0];
        const std::size_t i1 = indices[1];
        const double vx = src[2 * i1 + 0] - src[2 * i0 + 0];
        const double vy = src[2 * i1 + 1] - src[2 * i0 + 1];
        if (vx * vx + vy * vy < 1e-8) {
            return 0;
        }
        models.resize(9);
        return fit_rigid_weighted(src, dst, indices, nullptr, 2, models.data()) ? 1 : 0;
    };
    spec.estimate_weighted = [src, dst](const std::size_t* indices, const double* weights,
                                        std::size_t count, double* model) -> bool {
        return fit_rigid_weighted(src, dst, indices, weights, count, model);
    };
    spec.residual = [src, dst](std::size_t idx, const double* model) {
        const double x = src[2 * idx + 0];
        const double y = src[2 * idx + 1];
        const double px = model[0] * x + model[1] * y + model[2];
        const double py = model[3] * x + model[4] * y + model[5];
        return std::hypot(px - dst[2 * idx + 0], py - dst[2 * idx + 1]);
    };
    return usac_solve(n, spec, opt);
}

void estimate_relative_transform(
    const std::vector<double>& src,
    const std::vector<double>& dst,
    CameraMotionModel motion_model,
    double ransac_thresh,
    double out_mat[9]) {
    const std::size_t n = src.size() / 2;
    const double identity[9] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    std::copy_n(identity, 9, out_mat);
    if (n == 0) {
        return;
    }

    UsacOptions opt;
    opt.sampler = UsacSampler::uniform;
    opt.score = UsacScore::msac;
    opt.threshold = ransac_thresh;
    opt.confidence = 0.995;
    opt.min_iterations = 50;
    opt.max_iterations = 1000;
    opt.local_optimization = true;
    opt.sprt = false;
    opt.seed = 42;

    UsacResult res;
    if (motion_model == CameraMotionModel::homography && n >= 4) {
        res = slimcv::usac_homography(src.data(), dst.data(), n, opt);
    } else if (motion_model == CameraMotionModel::affine && n >= 3) {
        res = slimcv::usac_affine2d(src.data(), dst.data(), n, opt);
    } else if ((motion_model == CameraMotionModel::rigid ||
                motion_model == CameraMotionModel::affine ||
                motion_model == CameraMotionModel::homography) && n >= 2) {
        res = usac_rigid2d(src.data(), dst.data(), n, opt);
    } else {
        res = usac_translation2d(src.data(), dst.data(), n, opt);
    }

    if (res.success && res.model.size() == 9) {
        bool ok = true;
        for (double v : res.model) {
            if (!std::isfinite(v)) {
                ok = false;
                break;
            }
        }
        double inv_check[9]{};
        if (ok && invert3x3(res.model.data(), inv_check)) {
            std::copy_n(res.model.data(), 9, out_mat);
            normalize_homography_in_place(out_mat);
            return;
        }
    }

    // Fallback to translation if higher-DOF fit failed on degenerate geometry
    if (motion_model != CameraMotionModel::translation) {
        UsacResult fb = usac_translation2d(src.data(), dst.data(), n, opt);
        if (fb.success && fb.model.size() == 9) {
            std::copy_n(fb.model.data(), 9, out_mat);
            return;
        }
    }
}

void splat_bilinear(
    std::vector<double>& accum_y,
    std::vector<double>& accum_x,
    std::vector<double>& wsum,
    std::size_t h,
    std::size_t w,
    double yt,
    double xt,
    double val_y,
    double val_x,
    double weight) noexcept {
    if (!std::isfinite(yt) || !std::isfinite(xt) || !(weight > 0.0)) {
        return;
    }
    if (yt < -0.5 || yt > static_cast<double>(h) - 0.5 ||
        xt < -0.5 || xt > static_cast<double>(w) - 0.5) {
        return;
    }
    const double yc = std::clamp(yt, 0.0, static_cast<double>(h - 1));
    const double xc = std::clamp(xt, 0.0, static_cast<double>(w - 1));
    const std::size_t y0 = static_cast<std::size_t>(std::floor(yc));
    const std::size_t x0 = static_cast<std::size_t>(std::floor(xc));
    const std::size_t y1 = std::min(y0 + 1, h - 1);
    const std::size_t x1 = std::min(x0 + 1, w - 1);
    const double fy = yc - static_cast<double>(y0);
    const double fx = xc - static_cast<double>(x0);

    const double w00 = (1.0 - fy) * (1.0 - fx) * weight;
    const double w01 = (1.0 - fy) * fx * weight;
    const double w10 = fy * (1.0 - fx) * weight;
    const double w11 = fy * fx * weight;

    const std::size_t i00 = y0 * w + x0;
    const std::size_t i01 = y0 * w + x1;
    const std::size_t i10 = y1 * w + x0;
    const std::size_t i11 = y1 * w + x1;

    accum_y[i00] += w00 * val_y; accum_x[i00] += w00 * val_x; wsum[i00] += w00;
    accum_y[i01] += w01 * val_y; accum_x[i01] += w01 * val_x; wsum[i01] += w01;
    accum_y[i10] += w10 * val_y; accum_x[i10] += w10 * val_x; wsum[i10] += w10;
    accum_y[i11] += w11 * val_y; accum_x[i11] += w11 * val_x; wsum[i11] += w11;
}

std::pair<double, double> sample_flow_bilinear(
    const float* dy_plane,
    const float* dx_plane,
    std::size_t h,
    std::size_t w,
    double y,
    double x) noexcept {
    const double yc = std::clamp(y, 0.0, static_cast<double>(h - 1));
    const double xc = std::clamp(x, 0.0, static_cast<double>(w - 1));
    const std::size_t y0 = static_cast<std::size_t>(std::floor(yc));
    const std::size_t x0 = static_cast<std::size_t>(std::floor(xc));
    const std::size_t y1 = std::min(y0 + 1, h - 1);
    const std::size_t x1 = std::min(x0 + 1, w - 1);
    const double fy = yc - static_cast<double>(y0);
    const double fx = xc - static_cast<double>(x0);

    const double w00 = (1.0 - fy) * (1.0 - fx);
    const double w01 = (1.0 - fy) * fx;
    const double w10 = fy * (1.0 - fx);
    const double w11 = fy * fx;

    const std::size_t i00 = y0 * w + x0;
    const std::size_t i01 = y0 * w + x1;
    const std::size_t i10 = y1 * w + x0;
    const std::size_t i11 = y1 * w + x1;

    const double vy = w00 * dy_plane[i00] + w01 * dy_plane[i01] +
                      w10 * dy_plane[i10] + w11 * dy_plane[i11];
    const double vx = w00 * dx_plane[i00] + w01 * dx_plane[i01] +
                      w10 * dx_plane[i10] + w11 * dx_plane[i11];
    return {vy, vx};
}

std::vector<double> trajectory_kernel(std::size_t radius, TrajectorySmoothMode mode, double sigma) {
    const std::size_t length = 2 * radius + 1;
    if (mode == TrajectorySmoothMode::box) {
        return std::vector<double>(length, 1.0 / static_cast<double>(length));
    }

    const double sig = sigma > 0.0 ? sigma : std::max(0.5, static_cast<double>(radius) * 0.5);
    const double inv_2sig2 = 0.5 / (sig * sig);
    std::vector<double> kernel(length);
    for (std::size_t d = 0; d <= radius; ++d) {
        const double x = static_cast<double>(d);
        kernel[radius - d] = kernel[radius + d] = std::exp(-(x * x) * inv_2sig2);
    }
    const double sum = std::accumulate(kernel.begin(), kernel.end(), 0.0);
    for (double& w : kernel) {
        w /= sum;
    }
    return kernel;
}

template <std::size_t Channels>
std::array<double, Channels> smooth_pose(
    const std::vector<std::array<double, Channels>>& poses,
    const std::vector<double>& kernel,
    std::size_t t) {
    // Apply each tap to a whole pose, preserving the summation order in each channel.
    std::array<double, Channels> sum{};
    const auto add = [&](const auto& pose, double weight) {
        for (std::size_t c = 0; c < Channels; ++c) {
            sum[c] += weight * pose[c];
        }
    };
    const std::size_t radius = kernel.size() / 2;
    if (t >= radius && radius < poses.size() - t) {
        const auto* first = poses.data() + (t - radius);
        for (std::size_t k = 0; k < kernel.size(); ++k) {
            add(first[k], kernel[k]);
        }
    } else {
        // Whole-sample reflection repeats 0,1,...,N-1,N-2,...,1 even for windows wider than N.
        const std::size_t period = 2 * (poses.size() - 1);
        std::size_t i = (t + period - radius % period) % period;
        for (double weight : kernel) {
            add(poses[std::min(i, period - i)], weight);
            if (++i == period) {
                i = 0;
            }
        }
    }
    return sum;
}

template <bool Similarity>
std::vector<double> smooth_trajectory(
    const double* transforms,
    std::size_t n_frames,
    std::size_t radius,
    TrajectorySmoothMode mode,
    double sigma) {
    // Similarities have just [tx, ty, theta, log_sx]. A general homography also
    // needs [log_sy, u01, h20, h21] from the upper triangular and projective parts.
    using Pose = std::array<double, Similarity ? 4 : 8>;
    std::vector<Pose> poses;
    poses.reserve(n_frames);
    for (std::size_t t = 0; t < n_frames; ++t) {
        const double* m = transforms + t * 9;
        if (std::abs(m[8]) <= 1e-12) {
            throw std::invalid_argument("transforms must have non-zero bottom-right entry H[2, 2]");
        }
        const double inv_h22 = 1.0 / m[8];
        const double a00 = m[0] * inv_h22;
        const double a01 = m[1] * inv_h22;
        const double a10 = m[3] * inv_h22;
        const double a11 = m[4] * inv_h22;
        const double sx = std::hypot(a00, a10);
        const double det2 = a00 * a11 - a01 * a10;
        if (sx <= 1e-12 || det2 <= 1e-12) {
            throw std::invalid_argument("transform linear 2x2 submatrix must be orientation-preserving and non-singular");
        }

        const double theta = std::atan2(a10, a00);
        double angle = theta;
        if (t != 0) {
            const double prev = poses.back()[2];
            double diff = theta - prev;
            // Reduce long runs of full turns without changing the sign of a half-turn.
            if (std::abs(diff) > 3.0 * kPi) {
                diff = std::fmod(diff, kTwoPi);
            }
            if (diff > kPi) {
                diff -= kTwoPi;
            } else if (diff < -kPi) {
                diff += kTwoPi;
            }
            angle = prev + diff;
        }

        Pose pose{m[2] * inv_h22, m[5] * inv_h22, angle, std::log(sx)};
        if constexpr (!Similarity) {
            const double cos_t = std::cos(theta);
            const double sin_t = std::sin(theta);
            const double sy = -sin_t * a01 + cos_t * a11;
            if (sy <= 1e-12) {
                throw std::invalid_argument("transform linear 2x2 submatrix must have positive scale");
            }
            pose[4] = std::log(sy);
            pose[5] = cos_t * a01 + sin_t * a11;
            pose[6] = m[6] * inv_h22;
            pose[7] = m[7] * inv_h22;
        }
        poses.push_back(pose);
    }

    const auto kernel = trajectory_kernel(radius, mode, sigma);
    std::vector<double> out(n_frames * 9);
    for (std::size_t t = 0; t < n_frames; ++t) {
        const Pose p = smooth_pose(poses, kernel, t);
        const double cos_t = std::cos(p[2]);
        const double sin_t = std::sin(p[2]);
        const double sx = std::exp(p[3]);
        double* m = out.data() + t * 9;
        m[0] = cos_t * sx;
        m[2] = p[0];
        m[3] = sin_t * sx;
        m[5] = p[1];
        m[8] = 1.0;
        if constexpr (Similarity) {
            m[1] = -m[3];
            m[4] = m[0];
        } else {
            const double sy = std::exp(p[4]);
            m[1] = cos_t * p[5] - sin_t * sy;
            m[4] = sin_t * p[5] + cos_t * sy;
            m[6] = p[6];
            m[7] = p[7];
        }
    }
    return out;
}

} // namespace

CameraMotionModel parse_camera_motion_model(const std::string& name) {
    const std::string key = to_lower_ascii(name);
    if (key == "translation") return CameraMotionModel::translation;
    if (key == "rigid" || key == "euclidean") return CameraMotionModel::rigid;
    if (key == "affine") return CameraMotionModel::affine;
    if (key == "homography" || key == "perspective") return CameraMotionModel::homography;
    throw std::invalid_argument("unsupported motion_model: '" + name + "'");
}

TrajectorySmoothMode parse_trajectory_smooth_mode(const std::string& name) {
    const std::string key = to_lower_ascii(name);
    if (key == "gaussian") return TrajectorySmoothMode::gaussian;
    if (key == "box" || key == "mean" || key == "uniform") return TrajectorySmoothMode::box;
    throw std::invalid_argument("unsupported trajectory smooth mode: '" + name + "'");
}

std::vector<double> estimate_camera_trajectory(
    std::span<const GrayFrameView> frames,
    std::size_t height,
    std::size_t width,
    CameraMotionModel motion_model,
    int max_corners,
    double ransac_thresh) {
    if (frames.empty()) {
        throw std::invalid_argument("frames must not be empty");
    }
    if (height < 4 || width < 4) {
        throw std::invalid_argument("frame dimensions must be at least 4x4");
    }
    if (max_corners < 1) {
        throw std::invalid_argument("max_corners must be positive");
    }
    if (!std::isfinite(ransac_thresh) || ransac_thresh <= 0.0) {
        throw std::invalid_argument("ransac_thresh must be positive and finite");
    }
    const std::size_t n_frames = frames.size();
    const std::size_t n_px = height * width;
    for (std::size_t t = 0; t < n_frames; ++t) {
        if (!frames[t].data) {
            throw std::invalid_argument("frame data pointer must not be null");
        }
        for (std::size_t i = 0; i < n_px; ++i) {
            if (!std::isfinite(frames[t].data[i])) {
                throw std::invalid_argument("frames must contain only finite values");
            }
        }
    }

    std::vector<double> traj(n_frames * 9, 0.0);
    traj[0] = 1.0;
    traj[4] = 1.0;
    traj[8] = 1.0;

    if (n_frames == 1) {
        return traj;
    }

    PyrLkOptions lk_opts;
    lk_opts.win_w = 21;
    lk_opts.win_h = 21;
    lk_opts.max_level = 3;
    lk_opts.max_iters = 30;
    lk_opts.eps = 0.01;
    lk_opts.min_eig_threshold = 1e-4;
    lk_opts.fb_threshold = 2.0;

    for (std::size_t t = 1; t < n_frames; ++t) {
        const float* prev_img = frames[t - 1].data;
        const float* curr_img = frames[t].data;

        std::vector<double> prev_pts = detect_shi_tomasi_corners(prev_img, height, width, max_corners);
        const std::size_t n_pts = prev_pts.size() / 2;

        double m_rel[9] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
        if (n_pts > 0) {
            std::vector<double> next_pts(n_pts * 2, 0.0);
            std::vector<std::uint8_t> status(n_pts, 0);
            std::vector<double> err(n_pts, 0.0);

            auto collect_tracked = [&](double fb_thresh) {
                PyrLkOptions opts = lk_opts;
                opts.fb_threshold = fb_thresh;
                std::fill(status.begin(), status.end(), 0);
                slimcv::optical_flow_pyrlk_into<double>(
                    prev_img, curr_img, height, width,
                    prev_pts.data(), next_pts.data(), status.data(), err.data(),
                    n_pts, false, opts);
                std::vector<double> s_valid, d_valid;
                s_valid.reserve(n_pts * 2);
                d_valid.reserve(n_pts * 2);
                for (std::size_t i = 0; i < n_pts; ++i) {
                    if (status[i] &&
                        std::isfinite(next_pts[2 * i + 0]) &&
                        std::isfinite(next_pts[2 * i + 1])) {
                        s_valid.push_back(prev_pts[2 * i + 0]);
                        s_valid.push_back(prev_pts[2 * i + 1]);
                        d_valid.push_back(next_pts[2 * i + 0]);
                        d_valid.push_back(next_pts[2 * i + 1]);
                    }
                }
                return std::make_pair(std::move(s_valid), std::move(d_valid));
            };

            auto [src_valid, dst_valid] = collect_tracked(2.0);
            if (src_valid.size() / 2 < 8) {
                auto [src_all, dst_all] = collect_tracked(-1.0);
                if (src_all.size() > src_valid.size()) {
                    src_valid = std::move(src_all);
                    dst_valid = std::move(dst_all);
                }
            }

            estimate_relative_transform(src_valid, dst_valid, motion_model, ransac_thresh, m_rel);
        }

        double* curr_t = traj.data() + t * 9;
        const double* prev_t = traj.data() + (t - 1) * 9;
        matmul3x3(m_rel, prev_t, curr_t);
        normalize_homography_in_place(curr_t);
    }

    return traj;
}

std::vector<double> smooth_camera_trajectory(
    const double* transforms,
    std::size_t n_frames,
    int radius,
    TrajectorySmoothMode mode,
    double sigma) {
    if (radius < 0) {
        throw std::invalid_argument("radius must be non-negative");
    }
    if (!std::isfinite(sigma) || sigma < 0.0) {
        throw std::invalid_argument("sigma must be finite and non-negative");
    }
    if (n_frames == 0) {
        return {};
    }
    if (!transforms) {
        throw std::invalid_argument("transforms must not be null");
    }
    bool similarity = true;
    for (std::size_t t = 0; t < n_frames; ++t) {
        const double* m = transforms + t * 9;
        for (std::size_t i = 0; i < 9; ++i) {
            if (!std::isfinite(m[i])) {
                throw std::invalid_argument("transforms must contain only finite values");
            }
        }
        // Only exact scaled rotations with no perspective have redundant channels.
        similarity = similarity && m[0] == m[4] && m[1] == -m[3] && m[6] == 0.0 && m[7] == 0.0;
    }
    if (radius == 0 || n_frames == 1) {
        return std::vector<double>(transforms, transforms + n_frames * 9);
    }

    const auto r = static_cast<std::size_t>(radius);
    if (similarity) {
        return smooth_trajectory<true>(transforms, n_frames, r, mode, sigma);
    }
    return smooth_trajectory<false>(transforms, n_frames, r, mode, sigma);
}

bool stabilize_frame_sequence_into(
    std::span<const void* const> src_frames,
    std::span<void* const> dst_frames,
    std::span<const GrayFrameView> gray_frames,
    PixelType pixel_type,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    int radius,
    CameraMotionModel motion_model,
    GaussianBorder border_mode,
    double crop_ratio) {
    const std::size_t n_frames = src_frames.size();
    if (n_frames == 0 || dst_frames.size() != n_frames || gray_frames.size() != n_frames) {
        throw std::invalid_argument("stabilize_frame_sequence requires non-empty matching frame spans");
    }
    if (height < 4 || width < 4 || channels == 0) {
        throw std::invalid_argument("frames must have height >= 4, width >= 4, and channels >= 1");
    }
    if (!std::isfinite(crop_ratio) || crop_ratio < 0.0 || crop_ratio >= 0.5) {
        throw std::invalid_argument("crop_ratio must be in [0.0, 0.5)");
    }
    for (std::size_t t = 0; t < n_frames; ++t) {
        if (!src_frames[t] || !dst_frames[t]) {
            throw std::invalid_argument("frame pointers must not be null");
        }
    }

    const std::vector<double> traj_raw = estimate_camera_trajectory(
        gray_frames, height, width, motion_model, 300, 3.0);
    const std::vector<double> traj_smooth = smooth_camera_trajectory(
        traj_raw.data(), n_frames, radius, TrajectorySmoothMode::gaussian, 0.0);

    const double scale = 1.0 - 2.0 * crop_ratio;
    const double cx = 0.5 * static_cast<double>(width - 1);
    const double cy = 0.5 * static_cast<double>(height - 1);
    const double crop_mat[9] = {
        scale, 0.0, (1.0 - scale) * cx,
        0.0, scale, (1.0 - scale) * cy,
        0.0, 0.0, 1.0
    };

    const std::size_t n_px = height * width;
    std::vector<double> map_y(n_px);
    std::vector<double> map_x(n_px);

    RemapOptions remap_opts;
    remap_opts.order = RemapOrder::linear;
    remap_opts.border = border_mode;
    remap_opts.cval = 0.0;
    remap_opts.prefilter = false;

    for (std::size_t t = 0; t < n_frames; ++t) {
        double inv_smooth[9]{};
        if (!invert3x3(traj_smooth.data() + t * 9, inv_smooth)) {
            return false;
        }
        double corr[9]{};
        matmul3x3(traj_raw.data() + t * 9, inv_smooth, corr);
        double warp[9]{};
        matmul3x3(corr, crop_mat, warp);
        normalize_homography_in_place(warp);

        for (std::size_t y = 0; y < height; ++y) {
            const double yd = static_cast<double>(y);
            for (std::size_t x = 0; x < width; ++x) {
                const double xd = static_cast<double>(x);
                const double denom = warp[6] * xd + warp[7] * yd + warp[8];
                const std::size_t idx = y * width + x;
                if (std::abs(denom) > 1e-12) {
                    const double inv_d = 1.0 / denom;
                    map_x[idx] = (warp[0] * xd + warp[1] * yd + warp[2]) * inv_d;
                    map_y[idx] = (warp[3] * xd + warp[4] * yd + warp[5]) * inv_d;
                } else {
                    map_x[idx] = xd;
                    map_y[idx] = yd;
                }
            }
        }

        if (!slimcv::remap_2d_into(
                src_frames[t], map_y.data(), map_x.data(), dst_frames[t],
                pixel_type, PixelType::float64, pixel_type,
                height, width, channels, height, width, remap_opts)) {
            return false;
        }
    }

    return true;
}

bool warp_flow_into(
    const void* src,
    void* dst,
    PixelType pixel_type,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    const double* flow_y,
    const double* flow_x,
    GaussianBorder border_mode,
    double cval) {
    if (!src || !dst || !flow_y || !flow_x) {
        throw std::invalid_argument("warp_flow requires non-null image, output, and flow buffers");
    }
    if (height == 0 || width == 0 || channels == 0) {
        throw std::invalid_argument("warp_flow requires non-empty image dimensions");
    }
    if (!std::isfinite(cval)) {
        throw std::invalid_argument("cval must be finite");
    }

    const std::size_t n_px = height * width;
    std::vector<double> map_y(n_px);
    std::vector<double> map_x(n_px);
    for (std::size_t y = 0; y < height; ++y) {
        const double yd = static_cast<double>(y);
        for (std::size_t x = 0; x < width; ++x) {
            const std::size_t idx = y * width + x;
            const double dy = flow_y[idx];
            const double dx = flow_x[idx];
            if (!std::isfinite(dy) || !std::isfinite(dx)) {
                throw std::invalid_argument("flow must contain only finite values");
            }
            map_y[idx] = yd + dy;
            map_x[idx] = static_cast<double>(x) + dx;
        }
    }

    RemapOptions opts;
    opts.order = RemapOrder::linear;
    opts.border = border_mode;
    opts.cval = cval;
    opts.prefilter = false;

    return slimcv::remap_2d_into(
        src, map_y.data(), map_x.data(), dst,
        pixel_type, PixelType::float64, pixel_type,
        height, width, channels, height, width, opts);
}

bool interpolate_frame_flow_f64(
    const double* frame0_f64,
    const double* frame1_f64,
    const float* gray0,
    const float* gray1,
    const float* flow01,
    const float* flow10,
    double* out_f64,
    std::size_t height,
    std::size_t width,
    std::size_t channels,
    double t) {
    if (!frame0_f64 || !frame1_f64 || !out_f64) {
        throw std::invalid_argument("interpolate_frame_flow requires non-null frame buffers");
    }
    if (height < 2 || width < 2 || channels == 0) {
        throw std::invalid_argument("interpolate_frame_flow requires height >= 2, width >= 2, channels >= 1");
    }
    if (!std::isfinite(t) || t < 0.0 || t > 1.0) {
        throw std::invalid_argument("t must be finite and in [0, 1]");
    }

    const std::size_t n_px = height * width;
    const std::size_t total = n_px * channels;
    for (std::size_t i = 0; i < total; ++i) {
        if (!std::isfinite(frame0_f64[i]) || !std::isfinite(frame1_f64[i])) {
            throw std::invalid_argument("frames must contain only finite values");
        }
    }

    if (t == 0.0) {
        std::copy_n(frame0_f64, total, out_f64);
        return true;
    }
    if (t == 1.0) {
        std::copy_n(frame1_f64, total, out_f64);
        return true;
    }

    std::vector<float> f01_buf;
    std::vector<float> f10_buf;
    const float* f01 = flow01;
    const float* f10 = flow10;

    if (!f01) {
        if (!gray0 || !gray1) {
            throw std::invalid_argument("grayscale buffers required to compute flow01");
        }
        f01_buf.resize(2 * n_px);
        DisOptions dis_opts;
        dis_opts.preset = DisPreset::fast;
        if (!slimcv::optical_flow_dis_into(gray0, gray1, f01_buf.data(), height, width, dis_opts)) {
            return false;
        }
        f01 = f01_buf.data();
    }
    if (!f10) {
        if (!gray0 || !gray1) {
            throw std::invalid_argument("grayscale buffers required to compute flow10");
        }
        f10_buf.resize(2 * n_px);
        DisOptions dis_opts;
        dis_opts.preset = DisPreset::fast;
        if (!slimcv::optical_flow_dis_into(gray1, gray0, f10_buf.data(), height, width, dis_opts)) {
            return false;
        }
        f10 = f10_buf.data();
    }

    const float* dy01 = f01;
    const float* dx01 = f01 + n_px;
    const float* dy10 = f10;
    const float* dx10 = f10 + n_px;

    for (std::size_t i = 0; i < 2 * n_px; ++i) {
        if (!std::isfinite(f01[i]) || !std::isfinite(f10[i])) {
            throw std::invalid_argument("flow fields must contain only finite values");
        }
    }

    // Forward splat bidirectional flows onto intermediate frame t with
    // forward-backward consistency weights for occlusion awareness.
    constexpr double kOccSigma = 1.5;
    std::vector<double> acc0_y(n_px, 0.0), acc0_x(n_px, 0.0), wsum0(n_px, 0.0);
    std::vector<double> acc1_y(n_px, 0.0), acc1_x(n_px, 0.0), wsum1(n_px, 0.0);

    for (std::size_t y = 0; y < height; ++y) {
        const double yd = static_cast<double>(y);
        for (std::size_t x = 0; x < width; ++x) {
            const double xd = static_cast<double>(x);
            const std::size_t idx = y * width + x;

            // Splat frame 0 -> t
            {
                const double vy = static_cast<double>(dy01[idx]);
                const double vx = static_cast<double>(dx01[idx]);
                const auto [by, bx] = sample_flow_bilinear(dy10, dx10, height, width, yd + vy, xd + vx);
                const double err = std::hypot(vy + by, vx + bx);
                const double w = std::exp(-err / kOccSigma);
                splat_bilinear(
                    acc0_y, acc0_x, wsum0, height, width,
                    yd + t * vy, xd + t * vx,
                    -t * vy, -t * vx, w);
            }

            // Splat frame 1 -> t
            {
                const double vy = static_cast<double>(dy10[idx]);
                const double vx = static_cast<double>(dx10[idx]);
                const auto [fy, fx] = sample_flow_bilinear(dy01, dx01, height, width, yd + vy, xd + vx);
                const double err = std::hypot(vy + fy, vx + fx);
                const double w = std::exp(-err / kOccSigma);
                splat_bilinear(
                    acc1_y, acc1_x, wsum1, height, width,
                    yd + (1.0 - t) * vy, xd + (1.0 - t) * vx,
                    -(1.0 - t) * vy, -(1.0 - t) * vx, w);
            }
        }
    }

    std::vector<double> map0_y(n_px), map0_x(n_px);
    std::vector<double> map1_y(n_px), map1_x(n_px);
    std::vector<double> vis0(n_px, 0.0), vis1(n_px, 0.0);

    for (std::size_t y = 0; y < height; ++y) {
        const double yd = static_cast<double>(y);
        for (std::size_t x = 0; x < width; ++x) {
            const double xd = static_cast<double>(x);
            const std::size_t idx = y * width + x;

            if (wsum0[idx] > 1e-6) {
                map0_y[idx] = yd + acc0_y[idx] / wsum0[idx];
                map0_x[idx] = xd + acc0_x[idx] / wsum0[idx];
                vis0[idx] = wsum0[idx];
            } else {
                map0_y[idx] = yd - t * static_cast<double>(dy01[idx]);
                map0_x[idx] = xd - t * static_cast<double>(dx01[idx]);
                vis0[idx] = 0.0;
            }

            if (wsum1[idx] > 1e-6) {
                map1_y[idx] = yd + acc1_y[idx] / wsum1[idx];
                map1_x[idx] = xd + acc1_x[idx] / wsum1[idx];
                vis1[idx] = wsum1[idx];
            } else {
                map1_y[idx] = yd - (1.0 - t) * static_cast<double>(dy10[idx]);
                map1_x[idx] = xd - (1.0 - t) * static_cast<double>(dx10[idx]);
                vis1[idx] = 0.0;
            }
        }
    }

    std::vector<double> wframe0(total);
    std::vector<double> wframe1(total);
    RemapOptions remap_opts;
    remap_opts.order = RemapOrder::linear;
    remap_opts.border = GaussianBorder::nearest;
    remap_opts.cval = 0.0;
    remap_opts.prefilter = false;

    if (!slimcv::remap_2d_into(
            frame0_f64, map0_y.data(), map0_x.data(), wframe0.data(),
            PixelType::float64, PixelType::float64, PixelType::float64,
            height, width, channels, height, width, remap_opts)) {
        return false;
    }
    if (!slimcv::remap_2d_into(
            frame1_f64, map1_y.data(), map1_x.data(), wframe1.data(),
            PixelType::float64, PixelType::float64, PixelType::float64,
            height, width, channels, height, width, remap_opts)) {
        return false;
    }

    for (std::size_t i = 0; i < n_px; ++i) {
        const double a0 = (1.0 - t) * vis0[i];
        const double a1 = t * vis1[i];
        const double denom = a0 + a1;
        const double w0 = (denom > 1e-9) ? (a0 / denom) : (1.0 - t);
        const double w1 = 1.0 - w0;
        for (std::size_t c = 0; c < channels; ++c) {
            const std::size_t off = i * channels + c;
            out_f64[off] = w0 * wframe0[off] + w1 * wframe1[off];
        }
    }

    return true;
}

} // namespace slimcv::tracking
