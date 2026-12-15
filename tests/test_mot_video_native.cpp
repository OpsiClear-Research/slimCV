#include "slimcv/tracking_mot_video.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

#define CHECK(cond)                                                                             \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::cerr << "FAILED: " << #cond << " at " << __FILE__ << ":" << __LINE__ << "\n";  \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                                                   \
    do {                                                                                        \
        const double va = static_cast<double>(a);                                               \
        const double vb = static_cast<double>(b);                                               \
        if (!(std::abs(va - vb) <= (tol))) {                                                    \
            std::cerr << "FAILED: |" << #a << " (" << va << ") - " << #b << " (" << vb          \
                      << ")| > " << (tol) << " at " << __FILE__ << ":" << __LINE__ << "\n";     \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

#define CHECK_THROWS(expr)                                                                      \
    do {                                                                                        \
        bool threw = false;                                                                     \
        try {                                                                                   \
            (void)(expr);                                                                       \
        } catch (const std::invalid_argument&) {                                                \
            threw = true;                                                                       \
        }                                                                                       \
        CHECK(threw);                                                                           \
    } while (0)

double eval_texture(double x, double y) {
    return 0.5 + 0.2 * std::sin(0.16 * x) * std::cos(0.14 * y) +
                 0.15 * std::cos(0.27 * x + 0.21 * y) +
                 0.10 * std::sin(0.39 * x - 0.31 * y);
}

void test_mot_crossing_occlusion_and_bytetrack() {
    using slimcv::tracking::MultiObjectTracker;

    // 1. Crossing + brief occlusion ID persistence
    MultiObjectTracker tracker(10, 2, 0.25, 0.5, 0.1, 0.0, 9.488);
    CHECK(tracker.frame_count() == 0);
    CHECK(tracker.next_id() == 1);

    // Object A moves right: cx from 40 to 160 (+6/frame), cy=60
    // Object B moves left:  cx from 160 to 40 (-6/frame), cy=60 (crosses A around t=10!)
    double id_a = -1.0;
    double id_b = -1.0;
    for (int t = 0; t < 20; ++t) {
        const double cx_a = 40.0 + 6.0 * t;
        const double cx_b = 160.0 - 6.0 * t;
        const double cy_a = 60.0;
        const double cy_b = 60.0;
        const double w = 30.0, h = 40.0;

        std::vector<double> dets;
        std::vector<double> scores;
        // Drop Object B completely during crossing frames t=9,10 (occlusion)
        dets.insert(dets.end(), {cx_a - 0.5 * w, cy_a - 0.5 * h, cx_a + 0.5 * w, cy_a + 0.5 * h});
        scores.push_back(0.9);
        if (t != 9 && t != 10) {
            dets.insert(dets.end(), {cx_b - 0.5 * w, cy_b - 0.5 * h, cx_b + 0.5 * w, cy_b + 0.5 * h});
            // Drop B to low-confidence ByteTrack band during t=11..13
            scores.push_back((t >= 11 && t <= 13) ? 0.25 : 0.9);
        }

        const auto res = tracker.update(dets.data(), scores.size(), scores.data());
        const std::size_t k = res.size() / 6;
        if (t == 1) {
            CHECK(k == 2);
            for (std::size_t i = 0; i < k; ++i) {
                const double cx = 0.5 * (res[i * 6 + 0] + res[i * 6 + 2]);
                if (std::abs(cx - cx_a) < 10.0) id_a = res[i * 6 + 4];
                if (std::abs(cx - cx_b) < 10.0) id_b = res[i * 6 + 4];
            }
            CHECK(id_a > 0.0 && id_b > 0.0 && id_a != id_b);
        } else if (t >= 11) {
            CHECK(k == 2);
            double seen_a = -1.0, seen_b = -1.0;
            for (std::size_t i = 0; i < k; ++i) {
                const double cx = 0.5 * (res[i * 6 + 0] + res[i * 6 + 2]);
                if (std::abs(cx - cx_a) < std::abs(cx - cx_b) && std::abs(cx - cx_a) < 12.0) seen_a = res[i * 6 + 4];
                else if (std::abs(cx - cx_b) < 12.0) seen_b = res[i * 6 + 4];
            }
            CHECK_NEAR(seen_a, id_a, 1e-12);
            CHECK_NEAR(seen_b, id_b, 1e-12);
        }
    }
    CHECK(tracker.frame_count() == 20);
    CHECK(tracker.active_tracks().size() / 6 == 2);

    // 2. Appearance weight + reset + expiration
    MultiObjectTracker app_tracker(2, 1, 0.1, 0.5, 0.1, 2.0, 25.0);
    const double init_dets[8] = {10, 10, 50, 50, 12, 10, 52, 50};
    const double init_sc[2] = {0.9, 0.9};
    const double init_emb[4] = {1.0, 0.0, 0.0, 1.0};
    const auto r0 = app_tracker.update(init_dets, 2, init_sc, init_emb, 2);
    CHECK(r0.size() == 12);

    // Empty updates until expiration (max_age = 2 -> 3 empty updates expire tracks)
    CHECK(app_tracker.update(nullptr, 0).empty());
    CHECK(app_tracker.active_tracks().size() == 12);
    CHECK(app_tracker.update(nullptr, 0).empty());
    CHECK(app_tracker.update(nullptr, 0).empty());
    CHECK(app_tracker.active_tracks().empty());

    app_tracker.reset();
    CHECK(app_tracker.frame_count() == 0);
    CHECK(app_tracker.next_id() == 1);

    // Invalid inputs
    CHECK_THROWS(MultiObjectTracker(-1));
    CHECK_THROWS(MultiObjectTracker(5, 0));
    CHECK_THROWS(MultiObjectTracker(5, 1, 1.5));
    CHECK_THROWS(MultiObjectTracker(5, 1, 0.3, 0.2, 0.5));
    const double bad_box[4] = {20.0, 10.0, 10.0, 50.0};
    CHECK_THROWS(app_tracker.update(bad_box, 1));
}

void test_camera_trajectory_and_stabilization() {
    using namespace slimcv::tracking;

    const std::size_t n_frames = 15;
    const std::size_t h = 96, w = 96;
    const std::size_t n_px = h * w;

    std::mt19937 rng(7);
    std::uniform_real_distribution<double> jdist(-3.5, 3.5);
    std::uniform_real_distribution<double> rdist(-0.025, 0.025);

    std::vector<double> true_dx(n_frames, 0.0);
    std::vector<double> true_dy(n_frames, 0.0);
    std::vector<double> true_th(n_frames, 0.0);
    for (std::size_t t = 1; t < n_frames; ++t) {
        true_dx[t] = jdist(rng);
        true_dy[t] = jdist(rng);
        true_th[t] = rdist(rng);
    }

    std::vector<std::vector<float>> frames(n_frames, std::vector<float>(n_px));
    std::vector<GrayFrameView> views(n_frames);
    std::vector<const void*> src_ptrs(n_frames);
    std::vector<std::vector<float>> dst_frames(n_frames, std::vector<float>(n_px, 0.0f));
    std::vector<void*> dst_ptrs(n_frames);

    const double cx = 0.5 * static_cast<double>(w - 1);
    const double cy = 0.5 * static_cast<double>(h - 1);
    for (std::size_t t = 0; t < n_frames; ++t) {
        const double ct = std::cos(true_th[t]);
        const double st = std::sin(true_th[t]);
        for (std::size_t y = 0; y < h; ++y) {
            for (std::size_t x = 0; x < w; ++x) {
                const double rx = static_cast<double>(x) - true_dx[t] - cx;
                const double ry = static_cast<double>(y) - true_dy[t] - cy;
                const double sx = ct * rx + st * ry + cx;
                const double sy = -st * rx + ct * ry + cy;
                frames[t][y * w + x] = static_cast<float>(eval_texture(sx, sy));
            }
        }
        views[t] = GrayFrameView{frames[t].data()};
        src_ptrs[t] = frames[t].data();
        dst_ptrs[t] = dst_frames[t].data();
    }

    // 1. Estimate trajectory
    const auto traj = estimate_camera_trajectory(views, h, w, CameraMotionModel::rigid, 250, 2.0);
    CHECK(traj.size() == n_frames * 9);
    // Frame 0 is identity
    CHECK_NEAR(traj[0], 1.0, 1e-12);
    CHECK_NEAR(traj[2], 0.0, 1e-12);
    CHECK_NEAR(traj[4], 1.0, 1e-12);
    CHECK_NEAR(traj[5], 0.0, 1e-12);

    // Check recovered center displacement across frames
    for (std::size_t t = 1; t < n_frames; ++t) {
        const double* m = traj.data() + t * 9;
        const double est_cx = m[0] * cx + m[1] * cy + m[2];
        const double est_cy = m[3] * cx + m[4] * cy + m[5];
        CHECK_NEAR(est_cx - cx, true_dx[t], 0.35);
        CHECK_NEAR(est_cy - cy, true_dy[t], 0.35);
    }

    // 2. Smooth trajectory reduces jitter variance & handles angle wraparound
    const auto smoothed = smooth_camera_trajectory(traj.data(), n_frames, 5, TrajectorySmoothMode::gaussian, 0.0);
    CHECK(smoothed.size() == n_frames * 9);
    double raw_var = 0.0, smooth_var = 0.0;
    for (std::size_t t = 0; t < n_frames; ++t) {
        raw_var += traj[t * 9 + 2] * traj[t * 9 + 2] + traj[t * 9 + 5] * traj[t * 9 + 5];
        smooth_var += smoothed[t * 9 + 2] * smoothed[t * 9 + 2] + smoothed[t * 9 + 5] * smoothed[t * 9 + 5];
    }
    CHECK(smooth_var < 0.25 * raw_var);

    // 3. Stabilize frame sequence reduces inter-frame MSE vs frame 0 significantly
    CHECK(stabilize_frame_sequence_into(
        src_ptrs, dst_ptrs, views, slimcv::PixelType::float32,
        h, w, 1, 7, CameraMotionModel::affine, slimcv::GaussianBorder::reflect, 0.0));

    auto interior_mse = [&](const std::vector<std::vector<float>>& seq) {
        double sum = 0.0;
        std::size_t cnt = 0;
        for (std::size_t t = 1; t < n_frames; ++t) {
            for (std::size_t y = 14; y + 14 < h; ++y) {
                for (std::size_t x = 14; x + 14 < w; ++x) {
                    const double d = static_cast<double>(seq[t][y * w + x]) -
                                     static_cast<double>(seq[0][y * w + x]);
                    sum += d * d;
                    ++cnt;
                }
            }
        }
        return sum / static_cast<double>(cnt);
    };

    const double raw_mse = interior_mse(frames);
    const double stab_mse = interior_mse(dst_frames);
    CHECK(stab_mse < 0.35 * raw_mse);
    auto pair_mse = [&](const std::vector<std::vector<float>>& seq) {
        double sum = 0.0;
        std::size_t cnt = 0;
        for (std::size_t t = 1; t < n_frames; ++t) {
            for (std::size_t y = 14; y + 14 < h; ++y) {
                for (std::size_t x = 14; x + 14 < w; ++x) {
                    const double d = static_cast<double>(seq[t][y * w + x]) -
                                     static_cast<double>(seq[t - 1][y * w + x]);
                    sum += d * d;
                    ++cnt;
                }
            }
        }
        return sum / static_cast<double>(cnt);
    };
    CHECK(pair_mse(dst_frames) < 0.15 * pair_mse(frames));
}

void test_warp_flow_and_interpolation() {
    using namespace slimcv::tracking;

    const std::size_t h = 80, w = 80, ch = 3;
    const std::size_t n_px = h * w;
    const double dx = 3.25;
    const double dy = -2.4;

    std::vector<double> f0(n_px * ch), f1(n_px * ch), f_mid_gt(n_px * ch);
    std::vector<float> g0(n_px), g1(n_px);
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            const std::size_t idx = y * w + x;
            const double v0 = eval_texture(static_cast<double>(x), static_cast<double>(y));
            const double v1 = eval_texture(static_cast<double>(x) - dx, static_cast<double>(y) - dy);
            const double vm = eval_texture(static_cast<double>(x) - 0.5 * dx, static_cast<double>(y) - 0.5 * dy);
            g0[idx] = static_cast<float>(v0);
            g1[idx] = static_cast<float>(v1);
            for (std::size_t c = 0; c < ch; ++c) {
                const double scale = 1.0 - 0.15 * static_cast<double>(c);
                f0[idx * ch + c] = v0 * scale;
                f1[idx * ch + c] = v1 * scale;
                f_mid_gt[idx * ch + c] = vm * scale;
            }
        }
    }

    // 1. Exact backward warp_flow: dst[y, x] = f1[y + dy, x + dx] ~= f0[y, x]
    std::vector<double> fy(n_px, dy), fx(n_px, dx);
    std::vector<double> warped(n_px * ch, 0.0);
    CHECK(warp_flow_into(
        f1.data(), warped.data(), slimcv::PixelType::float64,
        h, w, ch, fy.data(), fx.data(), slimcv::GaussianBorder::nearest, 0.0));

    double warp_mae = 0.0;
    std::size_t cnt = 0;
    for (std::size_t y = 8; y + 8 < h; ++y) {
        for (std::size_t x = 8; x + 8 < w; ++x) {
            for (std::size_t c = 0; c < ch; ++c) {
                const std::size_t off = (y * w + x) * ch + c;
                warp_mae += std::abs(warped[off] - f0[off]);
                ++cnt;
            }
        }
    }
    warp_mae /= static_cast<double>(cnt);
    CHECK(warp_mae < 0.01);

    // 2. Frame interpolation with automatic DIS optical flow at t = 0.5
    std::vector<double> interp_t0(n_px * ch, 0.0);
    std::vector<double> interp_t1(n_px * ch, 0.0);
    std::vector<double> interp_mid(n_px * ch, 0.0);
    CHECK(interpolate_frame_flow_f64(f0.data(), f1.data(), g0.data(), g1.data(), nullptr, nullptr, interp_t0.data(), h, w, ch, 0.0));
    CHECK(interpolate_frame_flow_f64(f0.data(), f1.data(), g0.data(), g1.data(), nullptr, nullptr, interp_t1.data(), h, w, ch, 1.0));
    CHECK(interpolate_frame_flow_f64(f0.data(), f1.data(), g0.data(), g1.data(), nullptr, nullptr, interp_mid.data(), h, w, ch, 0.5));

    for (std::size_t i = 0; i < n_px * ch; ++i) {
        CHECK_NEAR(interp_t0[i], f0[i], 1e-12);
        CHECK_NEAR(interp_t1[i], f1[i], 1e-12);
    }

    double mid_mae = 0.0;
    double blend_mae = 0.0;
    for (std::size_t y = 12; y + 12 < h; ++y) {
        for (std::size_t x = 12; x + 12 < w; ++x) {
            for (std::size_t c = 0; c < ch; ++c) {
                const std::size_t off = (y * w + x) * ch + c;
                mid_mae += std::abs(interp_mid[off] - f_mid_gt[off]);
                blend_mae += std::abs(0.5 * (f0[off] + f1[off]) - f_mid_gt[off]);
            }
        }
    }
    CHECK(mid_mae < 0.2 * blend_mae);
}

} // namespace

int main() {
    test_mot_crossing_occlusion_and_bytetrack();
    test_camera_trajectory_and_stabilization();
    test_warp_flow_and_interpolation();
    std::cout << "test_mot_video_native: ALL PASSED\n";
    return 0;
}
