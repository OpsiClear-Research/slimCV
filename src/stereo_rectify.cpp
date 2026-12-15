#include "slimcv/stereo.hpp"
#include "slimcv/lie.hpp"
#include "slimcv/linalg.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace slimcv {
namespace {

bool all_finite(const double* ptr, std::size_t n) noexcept {
    if (!ptr && n > 0) return false;
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(ptr[i])) return false;
    }
    return true;
}

void mat3_mul(const double* A, const double* B, double* C) noexcept {
    double tmp[9]{};
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            tmp[3 * r + c] = A[3 * r] * B[c] + A[3 * r + 1] * B[3 + c] + A[3 * r + 2] * B[6 + c];
        }
    }
    std::copy_n(tmp, 9, C);
}

void mat3_vec(const double* A, const double* v, double* out) noexcept {
    double tmp[3]{};
    for (int r = 0; r < 3; ++r) {
        tmp[r] = A[3 * r] * v[0] + A[3 * r + 1] * v[1] + A[3 * r + 2] * v[2];
    }
    std::copy_n(tmp, 3, out);
}

double vec3_norm(const double* v) noexcept {
    return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
}

bool vec3_normalize(double* v) noexcept {
    const double n = vec3_norm(v);
    if (!std::isfinite(n) || n <= 1e-15) return false;
    v[0] /= n;
    v[1] /= n;
    v[2] /= n;
    return true;
}

void vec3_cross(const double* a, const double* b, double* c) noexcept {
    double tmp[3] = {
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0]
    };
    std::copy_n(tmp, 3, c);
}

// Brown-Conrady point undistortion from pixel (u, v) to normalized camera coords (x, y).
void undistort_to_normalized(
    double u, double v,
    const double* K,
    const double* dist, std::size_t dist_len,
    double& nx, double& ny) noexcept {
    const double fx = K[0];
    const double s = K[1];
    const double cx = K[2];
    const double fy = K[4];
    const double cy = K[5];

    const double y0 = (v - cy) / fy;
    const double x0 = (u - cx - s * y0) / fx;

    if (!dist || dist_len == 0) {
        nx = x0;
        ny = y0;
        return;
    }

    const double k1 = (dist_len > 0) ? dist[0] : 0.0;
    const double k2 = (dist_len > 1) ? dist[1] : 0.0;
    const double p1 = (dist_len > 2) ? dist[2] : 0.0;
    const double p2 = (dist_len > 3) ? dist[3] : 0.0;
    const double k3 = (dist_len > 4) ? dist[4] : 0.0;
    const double k4 = (dist_len > 5) ? dist[5] : 0.0;
    const double k5 = (dist_len > 6) ? dist[6] : 0.0;
    const double k6 = (dist_len > 7) ? dist[7] : 0.0;

    double x = x0;
    double y = y0;
    for (int iter = 0; iter < 10; ++iter) {
        const double r2 = x * x + y * y;
        const double r4 = r2 * r2;
        const double r6 = r4 * r2;
        const double num = 1.0 + k1 * r2 + k2 * r4 + k3 * r6;
        const double den = 1.0 + k4 * r2 + k5 * r4 + k6 * r6;
        const double icdist = (std::abs(den) > 1e-12) ? (num / den) : 1.0;
        const double dx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
        const double dy = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
        x = (x0 - dx) / (std::abs(icdist) > 1e-12 ? icdist : 1.0);
        y = (y0 - dy) / (std::abs(icdist) > 1e-12 ? icdist : 1.0);
    }
    nx = x;
    ny = y;
}

struct RectBounds {
    double outer_xmin = 0.0;
    double outer_xmax = 0.0;
    double outer_ymin = 0.0;
    double outer_ymax = 0.0;
    double inner_xmin = 0.0;
    double inner_xmax = 0.0;
    double inner_ymin = 0.0;
    double inner_ymax = 0.0;
    double center_x = 0.0;
    double center_y = 0.0;
};

bool compute_rect_bounds(
    const double* K, const double* dist, std::size_t dist_len,
    const double* R_rect, int w, int h, RectBounds& b) noexcept {
    constexpr int kSamples = 9;
    const double dw = static_cast<double>(w - 1);
    const double dh = static_cast<double>(h - 1);

    auto project_pt = [&](double u, double v, double& ox, double& oy) -> bool {
        double nx = 0.0, ny = 0.0;
        undistort_to_normalized(u, v, K, dist, dist_len, nx, ny);
        const double p[3] = {nx, ny, 1.0};
        double pr[3]{};
        mat3_vec(R_rect, p, pr);
        if (std::abs(pr[2]) < 1e-12) return false;
        ox = pr[0] / pr[2];
        oy = pr[1] / pr[2];
        return std::isfinite(ox) && std::isfinite(oy);
    };

    if (!project_pt(0.5 * dw, 0.5 * dh, b.center_x, b.center_y)) {
        return false;
    }

    b.outer_xmin = std::numeric_limits<double>::infinity();
    b.outer_xmax = -std::numeric_limits<double>::infinity();
    b.outer_ymin = std::numeric_limits<double>::infinity();
    b.outer_ymax = -std::numeric_limits<double>::infinity();

    b.inner_xmin = -std::numeric_limits<double>::infinity();
    b.inner_xmax = std::numeric_limits<double>::infinity();
    b.inner_ymin = -std::numeric_limits<double>::infinity();
    b.inner_ymax = std::numeric_limits<double>::infinity();

    for (int i = 0; i < kSamples; ++i) {
        const double t = static_cast<double>(i) / static_cast<double>(kSamples - 1);
        double x = 0.0, y = 0.0;

        // Top edge
        if (!project_pt(t * dw, 0.0, x, y)) return false;
        b.outer_xmin = std::min(b.outer_xmin, x);
        b.outer_xmax = std::max(b.outer_xmax, x);
        b.outer_ymin = std::min(b.outer_ymin, y);
        b.outer_ymax = std::max(b.outer_ymax, y);
        b.inner_ymin = std::max(b.inner_ymin, y);

        // Bottom edge
        if (!project_pt(t * dw, dh, x, y)) return false;
        b.outer_xmin = std::min(b.outer_xmin, x);
        b.outer_xmax = std::max(b.outer_xmax, x);
        b.outer_ymin = std::min(b.outer_ymin, y);
        b.outer_ymax = std::max(b.outer_ymax, y);
        b.inner_ymax = std::min(b.inner_ymax, y);

        // Left edge
        if (!project_pt(0.0, t * dh, x, y)) return false;
        b.outer_xmin = std::min(b.outer_xmin, x);
        b.outer_xmax = std::max(b.outer_xmax, x);
        b.outer_ymin = std::min(b.outer_ymin, y);
        b.outer_ymax = std::max(b.outer_ymax, y);
        b.inner_xmin = std::max(b.inner_xmin, x);

        // Right edge
        if (!project_pt(dw, t * dh, x, y)) return false;
        b.outer_xmin = std::min(b.outer_xmin, x);
        b.outer_xmax = std::max(b.outer_xmax, x);
        b.outer_ymin = std::min(b.outer_ymin, y);
        b.outer_ymax = std::max(b.outer_ymax, y);
        b.inner_xmax = std::min(b.inner_xmax, x);
    }

    if (b.inner_xmax <= b.inner_xmin) {
        b.inner_xmin = b.outer_xmin;
        b.inner_xmax = b.outer_xmax;
    }
    if (b.inner_ymax <= b.inner_ymin) {
        b.inner_ymin = b.outer_ymin;
        b.inner_ymax = b.outer_ymax;
    }
    return true;
}

} // namespace

StereoRectifyResult stereo_rectify(
    const double* K1,
    const double* dist1, std::size_t dist1_len,
    const double* K2,
    const double* dist2, std::size_t dist2_len,
    int image_width, int image_height,
    const double* R, const double* t,
    int flags,
    double alpha) {
    StereoRectifyResult res;
    if (!K1 || !K2 || !R || !t || image_width <= 0 || image_height <= 0) {
        return res;
    }
    if (!all_finite(K1, 9) || !all_finite(K2, 9) || !all_finite(R, 9) || !all_finite(t, 3)) {
        return res;
    }
    if ((dist1_len > 0 && !all_finite(dist1, dist1_len)) ||
        (dist2_len > 0 && !all_finite(dist2, dist2_len))) {
        return res;
    }
    if (K1[0] <= 0.0 || K1[4] <= 0.0 || K2[0] <= 0.0 || K2[4] <= 0.0) {
        return res;
    }

    // Bouguet half-rotation via SO(3) log/exp:
    // R2 = R_rect * exp(-0.5 * w), R1 = R_rect * exp(+0.5 * w) => R2 * R = R1.
    double omega[3]{};
    slimcv::lie::so3_log(R, omega);

    const double omega_pos[3] = {0.5 * omega[0], 0.5 * omega[1], 0.5 * omega[2]};
    const double omega_neg[3] = {-0.5 * omega[0], -0.5 * omega[1], -0.5 * omega[2]};
    double r1[9]{}, r2[9]{};
    slimcv::lie::so3_exp(omega_pos, r1);
    slimcv::lie::so3_exp(omega_neg, r2);

    double t_prime[3]{};
    mat3_vec(r2, t, t_prime);
    const double t_norm = vec3_norm(t_prime);
    if (!std::isfinite(t_norm) || t_norm <= 1e-12) {
        return res;
    }

    const bool horizontal = (std::abs(t_prime[0]) >= std::abs(t_prime[1]));
    const int idx = horizontal ? 0 : 1;

    double e1[3]{}, e2[3]{}, e3[3]{};
    if (horizontal) {
        const double sign = (t_prime[0] >= 0.0) ? 1.0 : -1.0;
        e1[0] = sign * t_prime[0] / t_norm;
        e1[1] = sign * t_prime[1] / t_norm;
        e1[2] = sign * t_prime[2] / t_norm;

        // [0, 0, 1]^T x e1 = [-e1_y, e1_x, 0]^T
        e2[0] = -e1[1];
        e2[1] = e1[0];
        e2[2] = 0.0;
        if (!vec3_normalize(e2)) {
            e2[0] = -e1[0] * e1[1];
            e2[1] = 1.0 - e1[1] * e1[1];
            e2[2] = -e1[2] * e1[1];
            if (!vec3_normalize(e2)) {
                e2[0] = 1.0; e2[1] = 0.0; e2[2] = 0.0;
            }
        }
        vec3_cross(e1, e2, e3);
        if (!vec3_normalize(e3)) return res;
    } else {
        const double sign = (t_prime[1] >= 0.0) ? 1.0 : -1.0;
        e2[0] = sign * t_prime[0] / t_norm;
        e2[1] = sign * t_prime[1] / t_norm;
        e2[2] = sign * t_prime[2] / t_norm;

        // e2 x [0, 0, 1]^T = [e2_y, -e2_x, 0]^T
        e1[0] = e2[1];
        e1[1] = -e2[0];
        e1[2] = 0.0;
        if (!vec3_normalize(e1)) {
            e1[0] = 1.0 - e2[0] * e2[0];
            e1[1] = -e2[1] * e2[0];
            e1[2] = -e2[2] * e2[0];
            if (!vec3_normalize(e1)) {
                e1[0] = 0.0; e1[1] = 1.0; e1[2] = 0.0;
            }
        }
        vec3_cross(e1, e2, e3);
        if (!vec3_normalize(e3)) return res;
    }

    const double R_rect[9] = {
        e1[0], e1[1], e1[2],
        e2[0], e2[1], e2[2],
        e3[0], e3[1], e3[2]
    };

    mat3_mul(R_rect, r1, res.R1);
    mat3_mul(R_rect, r2, res.R2);

    double t_rect[3]{};
    mat3_vec(res.R2, t, t_rect);

    RectBounds b1{}, b2{};
    if (!compute_rect_bounds(K1, dist1, dist1_len, res.R1, image_width, image_height, b1) ||
        !compute_rect_bounds(K2, dist2, dist2_len, res.R2, image_width, image_height, b2)) {
        return res;
    }

    const double dw = static_cast<double>(std::max(1, image_width - 1));
    const double dh = static_cast<double>(std::max(1, image_height - 1));

    double f_new = (idx == 0) ? 0.5 * (K1[4] + K2[4]) : 0.5 * (K1[0] + K2[0]);
    double cc1x = 0.5 * dw - f_new * b1.center_x;
    double cc1y = 0.5 * dh - f_new * b1.center_y;
    double cc2x = 0.5 * dw - f_new * b2.center_x;
    double cc2y = 0.5 * dh - f_new * b2.center_y;

    if (alpha >= 0.0) {
        const double a = std::clamp(alpha, 0.0, 1.0);
        const double f1_inner = std::max(
            dw / std::max(b1.inner_xmax - b1.inner_xmin, 1e-9),
            dh / std::max(b1.inner_ymax - b1.inner_ymin, 1e-9));
        const double f2_inner = std::max(
            dw / std::max(b2.inner_xmax - b2.inner_xmin, 1e-9),
            dh / std::max(b2.inner_ymax - b2.inner_ymin, 1e-9));
        const double f_inner = std::max(f1_inner, f2_inner);

        const double f1_outer = std::min(
            dw / std::max(b1.outer_xmax - b1.outer_xmin, 1e-9),
            dh / std::max(b1.outer_ymax - b1.outer_ymin, 1e-9));
        const double f2_outer = std::min(
            dw / std::max(b2.outer_xmax - b2.outer_xmin, 1e-9),
            dh / std::max(b2.outer_ymax - b2.outer_ymin, 1e-9));
        const double f_outer = std::min(f1_outer, f2_outer);

        f_new = (1.0 - a) * f_inner + a * f_outer;

        const double cxn1 = (1.0 - a) * 0.5 * (b1.inner_xmin + b1.inner_xmax) +
                            a * 0.5 * (b1.outer_xmin + b1.outer_xmax);
        const double cyn1 = (1.0 - a) * 0.5 * (b1.inner_ymin + b1.inner_ymax) +
                            a * 0.5 * (b1.outer_ymin + b1.outer_ymax);
        const double cxn2 = (1.0 - a) * 0.5 * (b2.inner_xmin + b2.inner_xmax) +
                            a * 0.5 * (b2.outer_xmin + b2.outer_xmax);
        const double cyn2 = (1.0 - a) * 0.5 * (b2.inner_ymin + b2.inner_ymax) +
                            a * 0.5 * (b2.outer_ymin + b2.outer_ymax);

        cc1x = 0.5 * dw - f_new * cxn1;
        cc1y = 0.5 * dh - f_new * cyn1;
        cc2x = 0.5 * dw - f_new * cxn2;
        cc2y = 0.5 * dh - f_new * cyn2;
    }

    double cx1 = cc1x, cy1 = cc1y, cx2 = cc2x, cy2 = cc2y;
    if ((flags & kCalibZeroDisparity) != 0) {
        cx1 = cx2 = 0.5 * (cc1x + cc2x);
        cy1 = cy2 = 0.5 * (cc1y + cc2y);
    } else if (idx == 0) {
        cy1 = cy2 = 0.5 * (cc1y + cc2y);
    } else {
        cx1 = cx2 = 0.5 * (cc1x + cc2x);
    }

    // P1 (3x4)
    std::fill_n(res.P1, 12, 0.0);
    res.P1[0] = f_new;
    res.P1[2] = cx1;
    res.P1[5] = f_new;
    res.P1[6] = cy1;
    res.P1[10] = 1.0;

    // P2 (3x4)
    std::fill_n(res.P2, 12, 0.0);
    res.P2[0] = f_new;
    res.P2[2] = cx2;
    res.P2[3] = (idx == 0) ? (f_new * t_rect[0]) : 0.0;
    res.P2[5] = f_new;
    res.P2[6] = cy2;
    res.P2[7] = (idx == 1) ? (f_new * t_rect[1]) : 0.0;
    res.P2[10] = 1.0;

    // Q (4x4)
    const double tb = (idx == 0) ? t_rect[0] : t_rect[1];
    const double dc = (idx == 0) ? (cx1 - cx2) : (cy1 - cy2);
    if (std::abs(tb) <= 1e-15) {
        return res;
    }

    std::fill_n(res.Q, 16, 0.0);
    res.Q[0] = 1.0;
    res.Q[3] = -cx1;
    res.Q[5] = 1.0;
    res.Q[7] = -cy1;
    res.Q[11] = f_new;
    res.Q[14] = -1.0 / tb;
    res.Q[15] = dc / tb;

    res.ok = true;
    return res;
}

StereoRectifyUncalibratedResult stereo_rectify_uncalibrated(
    const double* points1, const double* points2, std::size_t count,
    const double* F, int image_width, int image_height,
    double threshold) {
    StereoRectifyUncalibratedResult res;
    if (!F || image_width <= 0 || image_height <= 0) {
        return res;
    }
    if (!all_finite(F, 9)) {
        return res;
    }
    if (count > 0 && (!points1 || !points2 || !all_finite(points1, count * 2) || !all_finite(points2, count * 2))) {
        return res;
    }
    if (count < 4) {
        return res;
    }

    // Filter correspondences if threshold > 0 using symmetric epipolar line distance.
    std::vector<std::size_t> inliers;
    inliers.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        const double x1 = points1[2 * i];
        const double y1 = points1[2 * i + 1];
        const double x2 = points2[2 * i];
        const double y2 = points2[2 * i + 1];
        if (threshold > 0.0) {
            const double p1[3] = {x1, y1, 1.0};
            const double p2[3] = {x2, y2, 1.0};
            double l2[3]{};
            mat3_vec(F, p1, l2);
            const double Ft[9] = {F[0], F[3], F[6], F[1], F[4], F[7], F[2], F[5], F[8]};
            double l1[3]{};
            mat3_vec(Ft, p2, l1);
            const double alg = p2[0] * l2[0] + p2[1] * l2[1] + p2[2] * l2[2];
            const double n2 = std::hypot(l2[0], l2[1]);
            const double n1 = std::hypot(l1[0], l1[1]);
            if (n2 <= 1e-12 || n1 <= 1e-12) continue;
            const double err = std::max(std::abs(alg) / n2, std::abs(alg) / n1);
            if (err > threshold) continue;
        }
        inliers.push_back(i);
    }

    if (inliers.size() < 4) {
        return res;
    }

    // SVD(F) -> F = U * diag(S) * Vt; e1 = Vt[2,:], e2 = U[:,2].
    double U[9]{}, S[3]{}, Vt[9]{};
    if (!slimcv::linalg::svd(F, 3, 3, U, S, Vt, true)) {
        return res;
    }
    if (S[0] <= 1e-15 || S[1] <= 1e-15) {
        return res;
    }

    double e1[3] = {Vt[6], Vt[7], Vt[8]};
    double e2[3] = {U[2], U[5], U[8]};
    if (!vec3_normalize(e1) || !vec3_normalize(e2)) {
        return res;
    }

    // Project F onto exact rank-2 if slightly noisy: F_r2 = F - sigma2 * e2 * e1^T
    double F_r2[9]{};
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            F_r2[3 * r + c] = F[3 * r + c] - S[2] * e2[r] * e1[c];
        }
    }

    // Center image at (w/2, h/2).
    const double cx = 0.5 * static_cast<double>(image_width);
    const double cy = 0.5 * static_cast<double>(image_height);

    const double T[9] = {
        1.0, 0.0, -cx,
        0.0, 1.0, -cy,
        0.0, 0.0, 1.0
    };
    const double T_inv[9] = {
        1.0, 0.0, cx,
        0.0, 1.0, cy,
        0.0, 0.0, 1.0
    };

    double e2_t[3]{};
    mat3_vec(T, e2, e2_t);
    if (e2_t[2] < 0.0) {
        e2_t[0] = -e2_t[0];
        e2_t[1] = -e2_t[1];
        e2_t[2] = -e2_t[2];
    }

    const double r = std::hypot(e2_t[0], e2_t[1]);
    if (r <= 1e-12) {
        // Epipole is at the image center; projective rectification is degenerate.
        return res;
    }

    const double ca = e2_t[0] / r;
    const double sa = e2_t[1] / r;
    const double R_rot[9] = {
         ca, sa, 0.0,
        -sa, ca, 0.0,
         0.0, 0.0, 1.0
    };
    const double G[9] = {
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        -e2_t[2] / r, 0.0, 1.0
    };

    // H2 = T_inv * G * R_rot * T
    double tmp[9]{};
    mat3_mul(G, R_rot, tmp);
    mat3_mul(tmp, T, res.H2);
    mat3_mul(T_inv, res.H2, res.H2);

    // M = -[e2]_x * F_r2 + e2 * e1^T satisfies [e2]_x * M = F_r2 and is nonsingular.
    const double e2x[9] = {
         0.0,   -e2[2],  e2[1],
         e2[2],  0.0,   -e2[0],
        -e2[1],  e2[0],  0.0
    };
    double e2xF[9]{};
    mat3_mul(e2x, F_r2, e2xF);
    double M[9]{};
    for (int rr = 0; rr < 3; ++rr) {
        for (int cc = 0; cc < 3; ++cc) {
            M[3 * rr + cc] = -e2xF[3 * rr + cc] + e2[rr] * e1[cc];
        }
    }

    double H0[9]{};
    mat3_mul(res.H2, M, H0);

    // Fit shearing/scale Ha = [[a, b, c], [0, 1, 0], [0, 0, 1]] to align x coordinates.
    std::vector<double> A;
    std::vector<double> b_vec;
    A.reserve(inliers.size() * 3);
    b_vec.reserve(inliers.size());

    for (std::size_t idx_in : inliers) {
        const double p1[3] = {points1[2 * idx_in], points1[2 * idx_in + 1], 1.0};
        const double p2[3] = {points2[2 * idx_in], points2[2 * idx_in + 1], 1.0};
        double hp1[3]{}, hp2[3]{};
        mat3_vec(H0, p1, hp1);
        mat3_vec(res.H2, p2, hp2);
        if (std::abs(hp1[2]) <= 1e-9 || std::abs(hp2[2]) <= 1e-9) continue;
        const double x1h = hp1[0] / hp1[2];
        const double y1h = hp1[1] / hp1[2];
        const double x2h = hp2[0] / hp2[2];
        if (!std::isfinite(x1h) || !std::isfinite(y1h) || !std::isfinite(x2h)) continue;
        A.push_back(x1h);
        A.push_back(y1h);
        A.push_back(1.0);
        b_vec.push_back(x2h);
    }

    if (b_vec.size() < 3) {
        return res;
    }

    double abc[3]{};
    if (!slimcv::linalg::lstsq(A.data(), b_vec.size(), 3, b_vec.data(), 1, abc)) {
        return res;
    }
    if (!all_finite(abc, 3) || std::abs(abc[0]) <= 1e-9) {
        return res;
    }

    const double Ha[9] = {
        abc[0], abc[1], abc[2],
        0.0,    1.0,    0.0,
        0.0,    0.0,    1.0
    };
    mat3_mul(Ha, H0, res.H1);

    if (std::abs(res.H1[8]) > 1e-12) {
        const double s1 = 1.0 / res.H1[8];
        for (double& v : res.H1) v *= s1;
    }
    if (std::abs(res.H2[8]) > 1e-12) {
        const double s2 = 1.0 / res.H2[8];
        for (double& v : res.H2) v *= s2;
    }

    res.ok = all_finite(res.H1, 9) && all_finite(res.H2, 9);
    return res;
}

bool reproject_image_to_3d_into(
    const double* disparity,
    std::size_t height, std::size_t width,
    const double* Q,
    double* out_xyz,
    bool handle_missing_values,
    int min_disparity) {
    if (!disparity || !Q || !out_xyz) return false;
    if (!all_finite(Q, 16)) return false;
    if (height == 0 || width == 0) return true;

    const double q00 = Q[0], q01 = Q[1], q02 = Q[2], q03 = Q[3];
    const double q10 = Q[4], q11 = Q[5], q12 = Q[6], q13 = Q[7];
    const double q20 = Q[8], q21 = Q[9], q22 = Q[10], q23 = Q[11];
    const double q30 = Q[12], q31 = Q[13], q32 = Q[14], q33 = Q[15];

    constexpr double kMissingZ = 10000.0;

    for (std::size_t y = 0; y < height; ++y) {
        const double dy = static_cast<double>(y);
        const double base_x = q01 * dy + q03;
        const double base_y = q11 * dy + q13;
        const double base_z = q21 * dy + q23;
        const double base_w = q31 * dy + q33;

        for (std::size_t x = 0; x < width; ++x) {
            const std::size_t idx = y * width + x;
            const double d = disparity[idx];
            double* dst = out_xyz + idx * 3;

            if (handle_missing_values && (!std::isfinite(d) || d < min_disparity)) {
                dst[0] = 0.0;
                dst[1] = 0.0;
                dst[2] = kMissingZ;
                continue;
            }

            const double dx = static_cast<double>(x);
            const double Xh = q00 * dx + base_x + q02 * d;
            const double Yh = q10 * dx + base_y + q12 * d;
            const double Zh = q20 * dx + base_z + q22 * d;
            const double Wh = q30 * dx + base_w + q32 * d;

            if (std::abs(Wh) <= 1e-12 || !std::isfinite(Wh)) {
                dst[0] = 0.0;
                dst[1] = 0.0;
                dst[2] = handle_missing_values ? kMissingZ : 0.0;
            } else {
                const double inv_w = 1.0 / Wh;
                dst[0] = Xh * inv_w;
                dst[1] = Yh * inv_w;
                dst[2] = Zh * inv_w;
            }
        }
    }
    return true;
}

} // namespace slimcv
