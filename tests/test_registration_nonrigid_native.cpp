#include "slimcv/registration_nonrigid.hpp"
#include "slimcv/remap.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_checks = 0;

void require(bool cond, const std::string& msg) {
    ++g_checks;
    if (!cond) {
        throw std::runtime_error("test_registration_nonrigid_native check " +
                                 std::to_string(g_checks) + " failed: " + msg);
    }
}

double eval_smooth_pattern(double x, double y, double cx, double cy) {
    const double dx = (x - cx) / 14.0;
    const double dy = (y - cy) / 14.0;
    const double env = std::exp(-0.12 * (dx * dx + dy * dy));
    return env * (0.55 + 0.35 * std::sin(dx * 1.9 + 0.3) * std::cos(dy * 1.7 - 0.2) +
                  0.20 * std::cos(0.9 * dx - 1.2 * dy));
}

double compute_min_jacobian_det(
    const double* disp_y,
    const double* disp_x,
    std::size_t h,
    std::size_t w,
    std::size_t margin = 2) {
    double min_det = 1e9;
    for (std::size_t y = margin; y + margin < h; ++y) {
        for (std::size_t x = margin; x + margin < w; ++x) {
            const double dux_dx = 0.5 * (disp_x[y * w + (x + 1)] - disp_x[y * w + (x - 1)]);
            const double dux_dy = 0.5 * (disp_x[(y + 1) * w + x] - disp_x[(y - 1) * w + x]);
            const double duy_dx = 0.5 * (disp_y[y * w + (x + 1)] - disp_y[y * w + (x - 1)]);
            const double duy_dy = 0.5 * (disp_y[(y + 1) * w + x] - disp_y[(y - 1) * w + x]);
            const double j00 = 1.0 + dux_dx;
            const double j01 = dux_dy;
            const double j10 = duy_dx;
            const double j11 = 1.0 + duy_dy;
            const double det = j00 * j11 - j01 * j10;
            if (det < min_det) min_det = det;
        }
    }
    return min_det;
}

double interior_rmse(
    const std::vector<double>& a,
    const std::vector<double>& b,
    std::size_t h,
    std::size_t w,
    std::size_t margin) {
    double sum = 0.0;
    std::size_t cnt = 0;
    for (std::size_t y = margin; y + margin < h; ++y) {
        for (std::size_t x = margin; x + margin < w; ++x) {
            const double d = a[y * w + x] - b[y * w + x];
            sum += d * d;
            ++cnt;
        }
    }
    return std::sqrt(sum / static_cast<double>(std::max<std::size_t>(1, cnt)));
}

void make_smooth_warp_pair(
    std::size_t h,
    std::size_t w,
    double amp,
    std::vector<double>& fixed,
    std::vector<double>& moving,
    std::vector<double>& gt_dy,
    std::vector<double>& gt_dx) {
    fixed.resize(h * w);
    moving.resize(h * w);
    gt_dy.resize(h * w);
    gt_dx.resize(h * w);

    const double cx = 0.5 * static_cast<double>(w - 1);
    const double cy = 0.5 * static_cast<double>(h - 1);
    const double sig = 0.22 * static_cast<double>(std::min(h, w));

    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            const double xd = static_cast<double>(x);
            const double yd = static_cast<double>(y);
            fixed[y * w + x] = eval_smooth_pattern(xd, yd, cx, cy);

            const double rx = (xd - cx) / sig;
            const double ry = (yd - cy) / sig;
            const double g = std::exp(-0.5 * (rx * rx + ry * ry));
            // Smooth, invertible deformation vanishing at boundary
            gt_dx[y * w + x] = amp * g * std::sin(rx * 1.4);
            gt_dy[y * w + x] = amp * g * std::cos(ry * 1.2) * 0.85;
        }
    }

    // Generate moving by inverse-warping fixed with -gt (or forward-like: moving(x + gt(x)) ~= fixed(x))
    // Specifically, set moving(x, y) = fixed(x - gt_dx(x,y), y - gt_dy(x,y)) approx,
    // or directly invert gt so moving(x + gt(x)) == fixed(x).
    // Here we compute inv_gt via fixed-point iteration so moving(x + gt(x)) = fixed(x) exactly.
    std::vector<double> inv_y(h * w, 0.0), inv_x(h * w, 0.0);
    std::vector<double> gt_packed(h * w * 2), map_y(h * w), map_x(h * w), sampled(h * w * 2);
    for (std::size_t i = 0; i < h * w; ++i) {
        gt_packed[i * 2 + 0] = gt_dy[i];
        gt_packed[i * 2 + 1] = gt_dx[i];
        inv_y[i] = -gt_dy[i];
        inv_x[i] = -gt_dx[i];
    }
    slimcv::RemapOptions ropts;
    ropts.order = slimcv::RemapOrder::cubic;
    ropts.border = slimcv::GaussianBorder::nearest;
    ropts.prefilter = false;
    for (int it = 0; it < 20; ++it) {
        for (std::size_t y = 0; y < h; ++y) {
            for (std::size_t x = 0; x < w; ++x) {
                const std::size_t i = y * w + x;
                map_y[i] = static_cast<double>(y) + inv_y[i];
                map_x[i] = static_cast<double>(x) + inv_x[i];
            }
        }
        slimcv::remap_2d_into(gt_packed.data(), map_y.data(), map_x.data(), sampled.data(),
                              slimcv::PixelType::float64, slimcv::PixelType::float64, slimcv::PixelType::float64,
                              h, w, 2, h, w, ropts);
        for (std::size_t i = 0; i < h * w; ++i) {
            inv_y[i] = -sampled[i * 2 + 0];
            inv_x[i] = -sampled[i * 2 + 1];
        }
    }
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            const std::size_t i = y * w + x;
            moving[i] = eval_smooth_pattern(
                static_cast<double>(x) + inv_x[i],
                static_cast<double>(y) + inv_y[i], cx, cy);
        }
    }
}

void test_mattes_mi_multimodal() {
    const std::size_t h = 96, w = 96;
    const double cx = 0.5 * static_cast<double>(w - 1);
    const double cy = 0.5 * static_cast<double>(h - 1);
    std::vector<double> fixed(h * w);
    std::vector<double> moving_rigid(h * w);
    std::vector<double> moving_affine(h * w);

    // Rigid ground truth: fixed(x, y) ~ moving(M_gt * [x, y, 1])
    // Let moving(xp, yp) = 1.0 - eval(R^-1*(p - c) + c - t) -> then M_gt maps fixed -> moving
    const double theta = 0.14; // ~8 deg
    const double tx = 3.5;
    const double ty = -2.8;
    const double ct = std::cos(theta);
    const double st = std::sin(theta);

    // M_gt: moving_coord = R * (fixed_coord - c) + c + t
    std::array<double, 9> M_gt{
        ct, -st, cx + tx - ct * cx + st * cy,
        st,  ct, cy + ty - st * cx - ct * cy,
        0.0, 0.0, 1.0
    };
    // Inverse of M_gt maps moving_coord -> fixed_coord
    const double det = M_gt[0] * M_gt[4] - M_gt[1] * M_gt[3];
    const double i00 = M_gt[4] / det;
    const double i01 = -M_gt[1] / det;
    const double i10 = -M_gt[3] / det;
    const double i11 = M_gt[0] / det;

    // Affine ground truth
    const double a00 = 1.06, a01 = -0.09, a10 = 0.07, a11 = 0.95;
    std::array<double, 9> A_gt{
        a00, a01, cx + 2.5 - a00 * cx - a01 * cy,
        a10, a11, cy - 2.0 - a10 * cx - a11 * cy,
        0.0, 0.0, 1.0
    };
    const double adet = A_gt[0] * A_gt[4] - A_gt[1] * A_gt[3];
    const double ai00 = A_gt[4] / adet;
    const double ai01 = -A_gt[1] / adet;
    const double ai10 = -A_gt[3] / adet;
    const double ai11 = A_gt[0] / adet;

    for (std::size_t y = 0; y < h; ++y) {
        const double yd = static_cast<double>(y);
        for (std::size_t x = 0; x < w; ++x) {
            const double xd = static_cast<double>(x);
            const double fv = eval_smooth_pattern(xd, yd, cx, cy);
            fixed[y * w + x] = fv;

            // Contrast-inverted + nonlinear intensity mapping for rigid
            const double rx = i00 * (xd - M_gt[2]) + i01 * (yd - M_gt[5]);
            const double ry = i10 * (xd - M_gt[2]) + i11 * (yd - M_gt[5]);
            const double mr = eval_smooth_pattern(rx, ry, cx, cy);
            moving_rigid[y * w + x] = 200.0 * (1.0 - mr * mr);

            // Contrast-inverted for affine
            const double ax = ai00 * (xd - A_gt[2]) + ai01 * (yd - A_gt[5]);
            const double ay = ai10 * (xd - A_gt[2]) + ai11 * (yd - A_gt[5]);
            const double ma = eval_smooth_pattern(ax, ay, cx, cy);
            moving_affine[y * w + x] = 1.0 - ma;
        }
    }

    slimcv::MattesMiOptions opts_rigid;
    opts_rigid.transform = slimcv::MattesTransformType::rigid;
    opts_rigid.num_bins = 32;
    opts_rigid.levels = 3;
    opts_rigid.max_iters = 100;
    opts_rigid.tol = 1e-6;

    slimcv::MattesMiResult res_rigid;
    require(slimcv::register_mattes_mi(fixed.data(), h, w, moving_rigid.data(), h, w, opts_rigid, res_rigid),
            "Mattes MI rigid execution");
    require(res_rigid.mi > 0.3, "Mattes MI rigid mi > 0.3");
    require(res_rigid.converged, "Mattes MI rigid converged");
    double max_err_rigid = 0.0;
    for (int k = 0; k < 9; ++k) {
        max_err_rigid = std::max(max_err_rigid, std::abs(res_rigid.matrix[k] - M_gt[k]));
    }
    std::cout << "Mattes MI rigid: mi=" << res_rigid.mi
              << " max_mat_err=" << max_err_rigid
              << " converged=" << res_rigid.converged << std::endl;
    require(max_err_rigid < 0.25, "Mattes MI rigid matrix recovery");

    // Translation test
    slimcv::MattesMiOptions opts_tr = opts_rigid;
    opts_tr.transform = slimcv::MattesTransformType::translation;
    slimcv::MattesMiResult res_tr;
    require(slimcv::register_mattes_mi(fixed.data(), h, w, moving_rigid.data(), h, w, opts_tr, res_tr),
            "Mattes MI translation execution");
    require(res_tr.mi >= 0.0, "Mattes MI translation mi >= 0");

    // Affine test
    slimcv::MattesMiOptions opts_aff = opts_rigid;
    opts_aff.transform = slimcv::MattesTransformType::affine;
    slimcv::MattesMiResult res_aff;
    require(slimcv::register_mattes_mi(fixed.data(), h, w, moving_affine.data(), h, w, opts_aff, res_aff),
            "Mattes MI affine execution");
    double max_err_aff = 0.0;
    for (int k = 0; k < 9; ++k) {
        max_err_aff = std::max(max_err_aff, std::abs(res_aff.matrix[k] - A_gt[k]));
    }
    std::cout << "Mattes MI affine: mi=" << res_aff.mi
              << " max_mat_err=" << max_err_aff
              << " converged=" << res_aff.converged << std::endl;
    require(res_aff.mi > 0.5, "Mattes MI affine mi > 0.5");
    require(max_err_aff < 0.35, "Mattes MI affine matrix recovery");
}

void test_bspline_ffd() {
    const std::size_t h = 80, w = 80;
    std::vector<double> fixed, moving, gt_dy, gt_dx;
    make_smooth_warp_pair(h, w, 3.2, fixed, moving, gt_dy, gt_dx);
    const double initial_rmse = interior_rmse(fixed, moving, h, w, 10);

    for (auto metric : {slimcv::NonrigidMetric::ssd, slimcv::NonrigidMetric::ncc, slimcv::NonrigidMetric::mi}) {
        slimcv::BsplineFfdOptions opts;
        opts.grid_spacing = 12;
        opts.metric = metric;
        opts.reg_weight = 0.01;
        opts.levels = 3;
        opts.max_iters = 60;

        slimcv::NonrigidFieldResult res;
        require(slimcv::register_bspline_ffd(fixed.data(), moving.data(), h, w, opts, res),
                "B-spline FFD execution");
        const double final_rmse = interior_rmse(fixed, res.warped, h, w, 10);
        const double min_det = compute_min_jacobian_det(res.disp_y.data(), res.disp_x.data(), h, w, 2);
        std::cout << "B-spline FFD metric=" << static_cast<int>(metric)
                  << " initial_rmse=" << initial_rmse
                  << " final_rmse=" << final_rmse
                  << " min_detJ=" << min_det << std::endl;
        if (metric == slimcv::NonrigidMetric::mi) {
            require(final_rmse < 0.65 * initial_rmse, "B-spline FFD MI RMSE reduction");
        } else {
            require(final_rmse < 0.25 * initial_rmse, "B-spline FFD RMSE reduction");
        }
        require(min_det > 0.0, "B-spline FFD positive Jacobian determinant");
    }
}

void test_demons() {
    const std::size_t h = 80, w = 80;
    std::vector<double> fixed, moving, gt_dy, gt_dx;
    make_smooth_warp_pair(h, w, 3.0, fixed, moving, gt_dy, gt_dx);
    const double initial_rmse = interior_rmse(fixed, moving, h, w, 10);

    for (bool diffeo : {true, false}) {
        slimcv::DemonsOptions opts;
        opts.diffeomorphic = diffeo;
        opts.sigma_fluid = 1.0;
        opts.sigma_diff = 2.0;
        opts.levels = 3;
        opts.max_iters = 40;
        opts.max_step = 2.0;

        slimcv::NonrigidFieldResult res;
        require(slimcv::register_demons(fixed.data(), moving.data(), h, w, opts, res),
                "Demons execution");
        const double final_rmse = interior_rmse(fixed, res.warped, h, w, 10);
        const double min_det = compute_min_jacobian_det(res.disp_y.data(), res.disp_x.data(), h, w, 2);
        std::cout << "Demons diffeo=" << diffeo
                  << " initial_rmse=" << initial_rmse
                  << " final_rmse=" << final_rmse
                  << " min_detJ=" << min_det << std::endl;
        require(final_rmse < 0.30 * initial_rmse, "Demons RMSE reduction");
        if (diffeo) {
            require(min_det > 0.0, "Diffeomorphic Demons positive Jacobian determinant");
        }
    }
}

void test_syn() {
    const std::size_t h = 80, w = 80;
    std::vector<double> fixed, moving, gt_dy, gt_dx;
    make_smooth_warp_pair(h, w, 3.0, fixed, moving, gt_dy, gt_dx);
    const double initial_rmse = interior_rmse(fixed, moving, h, w, 10);

    slimcv::SynOptions opts;
    opts.sigma_grad = 3.0;
    opts.sigma_total = 0.5;
    opts.levels = 3;
    opts.max_iters = 35;
    opts.step_size = 0.25;
    opts.metric = slimcv::NonrigidMetric::ssd;

    slimcv::SynResult res_ssd;
    slimcv::register_syn(fixed.data(), moving.data(), h, w, opts, res_ssd);
    std::cout << "SyN SSD rmse_moving=" << interior_rmse(fixed, res_ssd.warped_moving, h, w, 10)
              << " rmse_fixed=" << interior_rmse(moving, res_ssd.warped_fixed, h, w, 10)
              << " det_fwd=" << compute_min_jacobian_det(res_ssd.forward_flow.data(), res_ssd.forward_flow.data() + h * w, h, w, 2)
              << " det_inv=" << compute_min_jacobian_det(res_ssd.inverse_flow.data(), res_ssd.inverse_flow.data() + h * w, h, w, 2)
              << std::endl;

    opts.metric = slimcv::NonrigidMetric::ncc;
    slimcv::SynResult res;
    require(slimcv::register_syn(fixed.data(), moving.data(), h, w, opts, res),
            "SyN execution");

    const std::size_t n = h * w;
    const double rmse_moving = interior_rmse(fixed, res.warped_moving, h, w, 10);
    const double rmse_fixed = interior_rmse(moving, res.warped_fixed, h, w, 10);

    const double min_det_fwd = compute_min_jacobian_det(
        res.forward_flow.data(), res.forward_flow.data() + n, h, w, 2);
    const double min_det_inv = compute_min_jacobian_det(
        res.inverse_flow.data(), res.inverse_flow.data() + n, h, w, 2);

    // Check inverse consistency: inverse_flow(x + forward_flow(x)) + forward_flow(x) ~= 0
    std::vector<double> inv_packed(n * 2), map_y(n), map_x(n), sampled(n * 2);
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            const std::size_t i = y * w + x;
            inv_packed[i * 2 + 0] = res.inverse_flow[i];
            inv_packed[i * 2 + 1] = res.inverse_flow[n + i];
            map_y[i] = static_cast<double>(y) + res.forward_flow[i];
            map_x[i] = static_cast<double>(x) + res.forward_flow[n + i];
        }
    }
    slimcv::RemapOptions ropts;
    ropts.order = slimcv::RemapOrder::cubic;
    ropts.border = slimcv::GaussianBorder::nearest;
    ropts.prefilter = false;
    slimcv::remap_2d_into(inv_packed.data(), map_y.data(), map_x.data(), sampled.data(),
                          slimcv::PixelType::float64, slimcv::PixelType::float64, slimcv::PixelType::float64,
                          h, w, 2, h, w, ropts);

    double max_ic_err = 0.0;
    double mean_ic_err = 0.0;
    std::size_t ic_cnt = 0;
    for (std::size_t y = 8; y + 8 < h; ++y) {
        for (std::size_t x = 8; x + 8 < w; ++x) {
            const std::size_t i = y * w + x;
            const double ry = res.forward_flow[i] + sampled[i * 2 + 0];
            const double rx = res.forward_flow[n + i] + sampled[i * 2 + 1];
            const double err = std::hypot(ry, rx);
            max_ic_err = std::max(max_ic_err, err);
            mean_ic_err += err;
            ++ic_cnt;
        }
    }
    mean_ic_err /= static_cast<double>(ic_cnt);

    std::cout << "SyN initial_rmse=" << initial_rmse
              << " rmse_moving=" << rmse_moving
              << " rmse_fixed=" << rmse_fixed
              << " min_det_fwd=" << min_det_fwd
              << " min_det_inv=" << min_det_inv
              << " mean_ic_err=" << mean_ic_err
              << " max_ic_err=" << max_ic_err << std::endl;

    require(rmse_moving < 0.30 * initial_rmse, "SyN warped_moving RMSE reduction");
    require(rmse_fixed < 0.30 * initial_rmse, "SyN warped_fixed RMSE reduction");
    require(min_det_fwd > 0.0, "SyN forward_flow positive Jacobian determinant");
    require(min_det_inv > 0.0, "SyN inverse_flow positive Jacobian determinant");
    require(max_ic_err < 0.5, "SyN inverse consistency < 0.5 px");
}

} // namespace

int main() {
    try {
        test_mattes_mi_multimodal();
        test_bspline_ffd();
        test_demons();
        test_syn();
        std::cout << "All " << g_checks << " native nonrigid registration checks passed!\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "ERROR: " << ex.what() << "\n";
        return 1;
    }
}
