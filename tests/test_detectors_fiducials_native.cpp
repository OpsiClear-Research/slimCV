#include "slimcv/fiducials.hpp"
#include "slimcv/geometry_detectors.hpp"
#include "slimcv/lsd.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

void require(bool cond, const char* expr, int line) {
    if (!cond) {
        throw std::runtime_error("line " + std::to_string(line) + ": " + expr);
    }
}

#define CHECK(...) require((__VA_ARGS__), #__VA_ARGS__, __LINE__)

double clamp01(double v) noexcept {
    return std::clamp(v, 0.0, 1.0);
}

// Antialiased step edge image for a line segment from (y1, x1) to (y2, x2)
std::vector<double> make_line_image(std::size_t h, std::size_t w, double y1, double x1, double y2, double x2) {
    std::vector<double> img(h * w, 20.0);
    const double dy = y2 - y1;
    const double dx = x2 - x1;
    const double len = std::hypot(dy, dx);
    const double ny = -dx / len;
    const double nx = dy / len;
    const double ty = dy / len;
    const double tx = dx / len;
    for (std::size_t r = 0; r < h; ++r) {
        for (std::size_t c = 0; c < w; ++c) {
            const double py = static_cast<double>(r) - y1;
            const double px = static_cast<double>(c) - x1;
            const double d_perp = py * ny + px * nx;
            const double d_along = py * ty + px * tx;
            if (d_along >= 0.0 && d_along <= len) {
                // Smooth half-plane edge inside strip
                const double t = clamp01(0.5 + d_perp);
                if (d_perp > -15.0 && d_perp < 15.0) {
                    img[r * w + c] = 20.0 + 210.0 * t;
                }
            }
        }
    }
    return img;
}

double point_line_dist(double py, double px, double y1, double x1, double y2, double x2) {
    const double dy = y2 - y1;
    const double dx = x2 - x1;
    const double len = std::hypot(dy, dx);
    return std::abs((py - y1) * dx - (px - x1) * dy) / len;
}

void test_lsd() {
    const std::size_t h = 220, w = 240;
    const double y1 = 42.35, x1 = 36.70, y2 = 165.35, x2 = 192.70;
    const auto img = make_line_image(h, w, y1, x1, y2, x2);

    slimcv::LsdOptions opt;
    opt.scale = 1.0;
    const auto segs = slimcv::detect_line_segments(img.data(), h, w, opt);
    CHECK(!segs.empty());

    // Find longest detected segment along the main edge
    const slimcv::LineSegment* best = nullptr;
    double best_len = 0.0;
    for (const auto& s : segs) {
        const double len = std::hypot(s.y2 - s.y1, s.x2 - s.x1);
        if (len > best_len) {
            best_len = len;
            best = &s;
        }
    }
    CHECK(best != nullptr);
    CHECK(best_len > 140.0);
    CHECK(best->width > 0.0);
    CHECK(best->precision > 0.0);
    CHECK(best->nfa > 0.0);
    CHECK(point_line_dist(best->y1, best->x1, y1, x1, y2, x2) < 0.25);
    CHECK(point_line_dist(best->y2, best->x2, y1, x1, y2, x2) < 0.25);

    // Also test [0, 1] auto-scaling and default scale=0.8
    std::vector<double> img01(img.size());
    for (std::size_t i = 0; i < img.size(); ++i) img01[i] = img[i] / 255.0;
    const auto segs01 = slimcv::detect_line_segments(img01.data(), h, w);
    CHECK(!segs01.empty());
}

void test_hough_circles_gradient() {
    const std::size_t h = 220, w = 260;
    std::vector<double> img(h * w, 25.0);

    struct GT { double cy, cx, r; };
    const std::array<GT, 2> gt{{{82.37, 94.62, 34.45}, {148.18, 196.81, 24.30}}};

    for (std::size_t r = 0; r < h; ++r) {
        for (std::size_t c = 0; c < w; ++c) {
            double val = 25.0;
            for (const auto& g : gt) {
                const double d = std::hypot(static_cast<double>(r) - g.cy, static_cast<double>(c) - g.cx);
                const double alpha = clamp01(g.r + 0.5 - d);
                val = std::max(val, 25.0 + 210.0 * alpha);
            }
            img[r * w + c] = val;
        }
    }

    slimcv::HoughCirclesGradientOptions opt;
    opt.dp = 1.0;
    opt.min_dist = 30.0;
    opt.param1 = 100.0;
    opt.param2 = 0.85;
    opt.min_radius = 10;
    opt.max_radius = 0; // auto diagonal/2

    const auto dets = slimcv::hough_circles_gradient(img.data(), h, w, opt);
    if (dets.size() != 2) {
        std::cerr << "hough_circles_gradient dets.size=" << dets.size() << "\n";
        for (const auto& d : dets) {
            std::cerr << "  cy=" << d.cy << " cx=" << d.cx << " r=" << d.radius << " score=" << d.score << "\n";
        }
    }
    CHECK(dets.size() == 2);

    for (const auto& g : gt) {
        bool matched = false;
        for (const auto& d : dets) {
            if (std::hypot(d.cy - g.cy, d.cx - g.cx) < 0.15 &&
                std::abs(d.radius - g.r) < 0.15 &&
                d.score >= 0.85) {
                matched = true;
                break;
            }
        }
        CHECK(matched);
    }
}

void test_detect_ellipses() {
    const std::size_t h = 240, w = 280;
    std::vector<double> img(h * w, 20.0);

    const double cy = 118.4, cx = 142.7, a = 52.0, b = 26.0, angle = 0.55;
    const double ca = std::cos(angle), sa = std::sin(angle);

    for (std::size_t r = 0; r < h; ++r) {
        for (std::size_t c = 0; c < w; ++c) {
            const double dy = static_cast<double>(r) - cy;
            const double dx = static_cast<double>(c) - cx;
            const double u = ca * dx + sa * dy;
            const double v = -sa * dx + ca * dy;
            const double q = std::hypot(u / a, v / b);
            // Smooth ~1.5px transition around q=1
            const double grad = std::hypot(u / (a * a), v / (b * b));
            const double signed_dist = (q - 1.0) / std::max(1e-6, grad);
            const double alpha = clamp01(0.5 - signed_dist);
            img[r * w + c] = 20.0 + 215.0 * alpha;
        }
    }

    slimcv::EllipseDetectOptions opt;
    opt.edge_threshold = 30.0;
    opt.min_major_axis = 8.0;
    opt.score_threshold = 0.6;
    const auto dets = slimcv::detect_ellipses(img.data(), h, w, opt);
    CHECK(!dets.empty());

    const auto& d = dets[0];
    CHECK(std::hypot(d.cy - cy, d.cx - cx) < 0.25);
    CHECK(std::abs(d.a - a) < 0.3);
    CHECK(std::abs(d.b - b) < 0.3);
    double adiff = std::abs(d.angle - angle);
    if (adiff > 0.5 * kPi) adiff = kPi - adiff;
    CHECK(adiff < 0.02);
    CHECK(d.score >= 0.8);
}

void test_corner_subpix_iter() {
    const std::size_t h = 140, w = 160;
    std::vector<double> img(h * w, 0.0);
    const double true_y = 68.34;
    const double true_x = 84.67;

    // Smooth saddle corner I(y, x) = 0.5 + 0.5 * tanh(s*(y - y0)) * tanh(s*(x - x0))
    for (std::size_t r = 0; r < h; ++r) {
        for (std::size_t c = 0; c < w; ++c) {
            const double sy = std::tanh(1.2 * (static_cast<double>(r) - true_y));
            const double sx = std::tanh(1.2 * (static_cast<double>(c) - true_x));
            img[r * w + c] = 128.0 + 100.0 * sy * sx;
        }
    }

    const std::array<double, 4> init{
        true_y + 1.6, true_x - 1.4,
        true_y - 1.2, true_x + 1.8
    };
    slimcv::CornerSubpixOptions opt;
    opt.win_y = 5;
    opt.win_x = 5;
    opt.max_iters = 30;
    opt.eps = 1e-4;

    const auto out = slimcv::corner_subpix_iter(img.data(), h, w, init.data(), 2, opt);
    CHECK(out.size() == 4);
    CHECK(std::hypot(out[0] - true_y, out[1] - true_x) < 0.045);
    CHECK(std::hypot(out[2] - true_y, out[3] - true_x) < 0.045);
}

void test_detect_chessboard_sb() {
    const std::size_t h = 240, w = 300;
    const int pat_cols = 6, pat_rows = 4; // 7x5 squares
    std::vector<double> img(h * w, 200.0);

    // Projective + rotated chessboard transform from board coords (u in [0, 7], v in [0, 5]) to image (x, y)
    const double theta = 0.12;
    const double ct = std::cos(theta), st = std::sin(theta);
    const double sq = 26.0;
    const double ox = 54.3, oy = 46.7;

    auto board_to_img = [&](double u, double v) -> std::array<double, 2> {
        const double lx = (u - 3.5) * sq;
        const double ly = (v - 2.5) * sq;
        const double px = lx * ct - ly * st + ox + 3.5 * sq;
        const double py = lx * st + ly * ct + oy + 2.5 * sq;
        const double w_h = 1.0 + 0.0005 * lx - 0.0004 * ly;
        return {py / w_h, px / w_h};
    };

    // Inverse mapping via Newton/linearization for clean antialiased rendering
    for (std::size_t r = 0; r < h; ++r) {
        for (std::size_t c = 0; c < w; ++c) {
            // 4x4 supersampling for clean antialiasing
            double acc = 0.0;
            for (int sy = 0; sy < 4; ++sy) {
                for (int sx = 0; sx < 4; ++sx) {
                    const double py = static_cast<double>(r) + (static_cast<double>(sy) - 1.5) * 0.25;
                    const double px = static_cast<double>(c) + (static_cast<double>(sx) - 1.5) * 0.25;
                    // Solve approx inverse
                    double u = 3.5, v = 2.5;
                    for (int it = 0; it < 4; ++it) {
                        const auto p = board_to_img(u, v);
                        const auto pu = board_to_img(u + 0.01, v);
                        const auto pv = board_to_img(u, v + 0.01);
                        const double j00 = (pu[1] - p[1]) * 100.0, j01 = (pv[1] - p[1]) * 100.0;
                        const double j10 = (pu[0] - p[0]) * 100.0, j11 = (pv[0] - p[0]) * 100.0;
                        const double det = j00 * j11 - j01 * j10;
                        const double ex = px - p[1], ey = py - p[0];
                        u += (j11 * ex - j01 * ey) / det;
                        v += (j00 * ey - j10 * ex) / det;
                    }
                    if (u >= 0.0 && u <= 7.0 && v >= 0.0 && v <= 5.0) {
                        const int iu = static_cast<int>(std::floor(u));
                        const int iv = static_cast<int>(std::floor(v));
                        acc += (((iu + iv) & 1) == 0) ? 25.0 : 230.0;
                    } else {
                        acc += 180.0;
                    }
                }
            }
            img[r * w + c] = acc / 16.0;
        }
    }

    const auto res = slimcv::detect_chessboard_sb(img.data(), h, w, pat_cols, pat_rows, true);
    CHECK(res.found);
    CHECK(res.corners.size() == static_cast<std::size_t>(pat_cols * pat_rows * 2));

    double max_err = 0.0;
    for (int r = 0; r < pat_rows; ++r) {
        for (int c = 0; c < pat_cols; ++c) {
            const auto gt = board_to_img(static_cast<double>(c + 1), static_cast<double>(r + 1));
            const std::size_t idx = static_cast<std::size_t>(r * pat_cols + c);
            const double err = std::hypot(res.corners[2 * idx] - gt[0], res.corners[2 * idx + 1] - gt[1]);
            max_err = std::max(max_err, err);
        }
    }
    if (max_err >= 0.05) {
        std::cerr << "chessboard max_err=" << max_err << "\n";
    }
    CHECK(max_err < 0.05);

    // Empty image must return found=false
    std::vector<double> blank(h * w, 128.0);
    const auto empty_res = slimcv::detect_chessboard_sb(blank.data(), h, w, pat_cols, pat_rows, true);
    CHECK(!empty_res.found);
    CHECK(empty_res.corners.empty());
}

// Render a canonical fiducial grid (G x G cells with 1-cell black border) under a perspective warp
struct PerspectiveQuad {
    std::array<std::array<double, 2>, 4> dst_rc; // [TL, TR, BR, BL] in (row, col)
};

std::vector<double> render_warped_marker(
    std::size_t h, std::size_t w,
    int grid_n, const std::vector<std::uint8_t>& grid_bits,
    const PerspectiveQuad& q) {

    // Forward homography unit square (u, v) -> (x, y)
    const double x0 = q.dst_rc[0][1], y0 = q.dst_rc[0][0];
    const double x1 = q.dst_rc[1][1], y1 = q.dst_rc[1][0];
    const double x2 = q.dst_rc[2][1], y2 = q.dst_rc[2][0];
    const double x3 = q.dst_rc[3][1], y3 = q.dst_rc[3][0];
    const double dx1 = x1 - x2, dx2 = x3 - x2, dx3 = x0 - x1 + x2 - x3;
    const double dy1 = y1 - y2, dy2 = y3 - y2, dy3 = y0 - y1 + y2 - y3;
    const double det = dx1 * dy2 - dx2 * dy1;
    const double g = (dx3 * dy2 - dx2 * dy3) / det;
    const double hh = (dx1 * dy3 - dx3 * dy1) / det;
    const double a = x1 - x0 + g * x1, b = x3 - x0 + hh * x3, c = x0;
    const double d = y1 - y0 + g * y1, e = y3 - y0 + hh * y3, f = y0;

    // Inverse 3x3 matrix adjugate of [[a, b, c], [d, e, f], [g, hh, 1]]
    const double ia = e - f * hh, ib = c * hh - b, ic = b * f - c * e;
    const double id = f * g - d, ie = a - c * g, ig_f = c * d - a * f;
    const double ig = d * hh - e * g, ih = b * g - a * hh, ii = a * e - b * d;

    std::vector<double> img(h * w, 240.0);
    for (std::size_t r = 0; r < h; ++r) {
        for (std::size_t col = 0; col < w; ++col) {
            double acc = 0.0;
            for (int sy = 0; sy < 3; ++sy) {
                for (int sx = 0; sx < 3; ++sx) {
                    const double py = static_cast<double>(r) + (static_cast<double>(sy) - 1.0) * 0.33;
                    const double px = static_cast<double>(col) + (static_cast<double>(sx) - 1.0) * 0.33;
                    const double denom = ig * px + ih * py + ii;
                    const double u = (ia * px + ib * py + ic) / denom;
                    const double v = (id * px + ie * py + ig_f) / denom;
                    if (u >= 0.0 && u < 1.0 && v >= 0.0 && v < 1.0) {
                        const int gc = std::clamp(static_cast<int>(std::floor(u * grid_n)), 0, grid_n - 1);
                        const int gr = std::clamp(static_cast<int>(std::floor(v * grid_n)), 0, grid_n - 1);
                        acc += grid_bits[static_cast<std::size_t>(gr * grid_n + gc)] ? 240.0 : 15.0;
                    } else {
                        acc += 240.0;
                    }
                }
            }
            img[r * w + col] = acc / 9.0;
        }
    }
    return img;
}

std::vector<std::uint8_t> make_apriltag_grid(std::uint64_t code, int inner_n, const std::uint8_t (*xy)[2], int nbits) {
    const int g = inner_n + 2;
    std::vector<std::uint8_t> grid(static_cast<std::size_t>(g * g), 0);
    for (int i = 0; i < nbits; ++i) {
        const int bx = static_cast<int>(xy[i][0]);
        const int by = static_cast<int>(xy[i][1]);
        const int bit = static_cast<int>((code >> (nbits - 1 - i)) & 1ULL);
        grid[static_cast<std::size_t>(by * g + bx)] = static_cast<std::uint8_t>(bit);
    }
    return grid;
}

std::vector<std::uint8_t> make_aruco_grid(std::uint64_t code, int inner_n) {
    const int g = inner_n + 2;
    const int nbits = inner_n * inner_n;
    std::vector<std::uint8_t> grid(static_cast<std::size_t>(g * g), 0);
    for (int r = 0; r < inner_n; ++r) {
        for (int c = 0; c < inner_n; ++c) {
            const int bit = static_cast<int>((code >> (nbits - 1 - (r * inner_n + c))) & 1ULL);
            grid[static_cast<std::size_t>((r + 1) * g + (c + 1))] = static_cast<std::uint8_t>(bit);
        }
    }
    return grid;
}

void test_apriltag_and_aruco() {
    const std::size_t h = 220, w = 240;

    // 1) AprilTag tag36h11 id=3 (rotated 90 deg CW + perspective warp)
    static constexpr std::uint8_t xy36[36][2] = {
        {1,1},{2,1},{3,1},{4,1},{5,1},{2,2},{3,2},{4,2},{3,3},
        {6,1},{6,2},{6,3},{6,4},{6,5},{5,2},{5,3},{5,4},{4,3},
        {6,6},{5,6},{4,6},{3,6},{2,6},{5,5},{4,5},{3,5},{4,4},
        {1,6},{1,5},{1,4},{1,3},{1,2},{2,5},{2,4},{2,3},{3,4}
    };
    const std::uint64_t code36_id3 = 0x0000000e17b470e9ULL;
    auto grid36 = make_apriltag_grid(code36_id3, 6, xy36, 36);
    // Inject 1-bit error inside payload to verify error correction
    grid36[2 * 8 + 3] ^= 1;

    // Place canonical TL->TR->BR->BL rotated 90 deg CW with perspective skew
    const PerspectiveQuad q36{{{
        {42.0, 178.0},   // canonical TL -> top-right of view
        {168.0, 185.0},  // canonical TR -> bottom-right of view
        {174.0, 52.0},   // canonical BR -> bottom-left of view
        {48.0, 44.0}     // canonical BL -> top-left of view
    }}};
    const auto img36 = render_warped_marker(h, w, 8, grid36, q36);
    const auto det36 = slimcv::detect_apriltag(img36.data(), h, w, "tag36h11");
    CHECK(det36.size() == 1);
    CHECK(det36[0].id == 3);
    for (int i = 0; i < 4; ++i) {
        CHECK(std::hypot(det36[0].corners[static_cast<std::size_t>(i)][0] - q36.dst_rc[static_cast<std::size_t>(i)][0],
                         det36[0].corners[static_cast<std::size_t>(i)][1] - q36.dst_rc[static_cast<std::size_t>(i)][1]) < 0.45);
    }

    // 2) AprilTag tag25h9 id=2 (rotated 180 deg + perspective warp)
    static constexpr std::uint8_t xy25[25][2] = {
        {1,1},{2,1},{3,1},{4,1},{2,2},{3,2},
        {5,1},{5,2},{5,3},{5,4},{4,2},{4,3},
        {5,5},{4,5},{3,5},{2,5},{4,4},{3,4},
        {1,5},{1,4},{1,3},{1,2},{2,4},{2,3},{3,3}
    };
    const auto grid25 = make_apriltag_grid(0x00000000016ce32cULL, 5, xy25, 25);
    const PerspectiveQuad q25{{{
        {172.0, 182.0},
        {165.0, 48.0},
        {42.0, 56.0},
        {46.0, 174.0}
    }}};
    const auto img25 = render_warped_marker(h, w, 7, grid25, q25);
    const auto det25 = slimcv::detect_apriltag(img25.data(), h, w, "tag25h9");
    CHECK(det25.size() == 1);
    CHECK(det25[0].id == 2);
    for (int i = 0; i < 4; ++i) {
        CHECK(std::hypot(det25[0].corners[static_cast<std::size_t>(i)][0] - q25.dst_rc[static_cast<std::size_t>(i)][0],
                         det25[0].corners[static_cast<std::size_t>(i)][1] - q25.dst_rc[static_cast<std::size_t>(i)][1]) < 0.45);
    }

    // 3) AprilTag tag16h5 id=1 (rotated 270 deg CW)
    static constexpr std::uint8_t xy16[16][2] = {
        {1,1},{2,1},{3,1},{2,2},{4,1},{4,2},{4,3},{3,2},
        {4,4},{3,4},{2,4},{3,3},{1,4},{1,3},{1,2},{2,3}
    };
    const auto grid16 = make_apriltag_grid(0x00000000000031b6ULL, 4, xy16, 16);
    const PerspectiveQuad q16{{{
        {160.0, 50.0},
        {44.0, 46.0},
        {48.0, 170.0},
        {168.0, 176.0}
    }}};
    const auto img16 = render_warped_marker(h, w, 6, grid16, q16);
    const auto det16 = slimcv::detect_apriltag(img16.data(), h, w, "tag16h5");
    CHECK(det16.size() == 1);
    CHECK(det16[0].id == 1);
    for (int i = 0; i < 4; ++i) {
        CHECK(std::hypot(det16[0].corners[static_cast<std::size_t>(i)][0] - q16.dst_rc[static_cast<std::size_t>(i)][0],
                         det16[0].corners[static_cast<std::size_t>(i)][1] - q16.dst_rc[static_cast<std::size_t>(i)][1]) < 0.45);
    }

    // 4) ArUco dict_4x4_50 id=4
    const auto g4 = make_aruco_grid(0x000000549eULL, 4);
    const auto img_a4 = render_warped_marker(h, w, 6, g4, q36);
    const auto det_a4 = slimcv::detect_aruco(img_a4.data(), h, w, "dict_4x4_50");
    CHECK(det_a4.size() == 1);
    CHECK(det_a4[0].id == 4);
    for (int i = 0; i < 4; ++i) {
        CHECK(std::hypot(det_a4[0].corners[static_cast<std::size_t>(i)][0] - q36.dst_rc[static_cast<std::size_t>(i)][0],
                         det_a4[0].corners[static_cast<std::size_t>(i)][1] - q36.dst_rc[static_cast<std::size_t>(i)][1]) < 0.45);
    }

    // 5) ArUco dict_5x5_50 id=2 (with 1-bit error)
    auto g5 = make_aruco_grid(0x0001af0eddULL, 5);
    g5[3 * 7 + 2] ^= 1;
    const auto img_a5 = render_warped_marker(h, w, 7, g5, q25);
    const auto det_a5 = slimcv::detect_aruco(img_a5.data(), h, w, "dict_5x5_50");
    CHECK(det_a5.size() == 1);
    CHECK(det_a5[0].id == 2);

    // 6) ArUco dict_6x6_50 id=1 (with 2-bit error)
    auto g6 = make_aruco_grid(0x00efba3891ULL, 6);
    g6[2 * 8 + 2] ^= 1;
    g6[5 * 8 + 4] ^= 1;
    const auto img_a6 = render_warped_marker(h, w, 8, g6, q16);
    const auto det_a6 = slimcv::detect_aruco(img_a6.data(), h, w, "dict_6x6_50");
    CHECK(det_a6.size() == 1);
    CHECK(det_a6[0].id == 1);

    // 7) Multiple ArUco markers + dark distractor in one image
    const std::size_t mh = 240, mw = 360;
    const PerspectiveQuad qa{{{{40.0, 40.0}, {40.0, 120.0}, {120.0, 120.0}, {120.0, 40.0}}}};
    const PerspectiveQuad qb{{{{80.0, 200.0}, {85.0, 290.0}, {175.0, 285.0}, {170.0, 195.0}}}};
    const auto g4_0 = make_aruco_grid(0x000000b532ULL, 4); // id=0
    const auto g4_9 = make_aruco_grid(0x000000cf56ULL, 4); // id=9
    auto img_multi = render_warped_marker(mh, mw, 6, g4_0, qa);
    const auto img_b = render_warped_marker(mh, mw, 6, g4_9, qb);
    for (std::size_t i = 0; i < mh * mw; ++i) {
        img_multi[i] = std::min(img_multi[i], img_b[i]);
    }
    // Add solid black distractor square
    for (std::size_t r = 160; r < 200; ++r) {
        for (std::size_t c = 50; c < 90; ++c) {
            img_multi[r * mw + c] = 15.0;
        }
    }
    const auto det_multi = slimcv::detect_aruco(img_multi.data(), mh, mw, "dict_4x4_50");
    CHECK(det_multi.size() == 2);
    CHECK(det_multi[0].id == 0);
    CHECK(det_multi[1].id == 9);
}

void test_edge_cases() {
    std::vector<double> blank(64 * 64, 100.0);
    CHECK(slimcv::detect_line_segments(blank.data(), 64, 64).empty());
    CHECK(slimcv::hough_circles_gradient(blank.data(), 64, 64).empty());
    CHECK(slimcv::detect_ellipses(blank.data(), 64, 64).empty());
    CHECK(slimcv::detect_apriltag(blank.data(), 64, 64, "tag36h11").empty());
    CHECK(slimcv::detect_aruco(blank.data(), 64, 64, "dict_4x4_50").empty());

    // corner_subpix_iter with zero_zone and count=0
    CHECK(slimcv::corner_subpix_iter(blank.data(), 64, 64, nullptr, 0).empty());
    slimcv::CornerSubpixOptions opt;
    opt.win_y = 6;
    opt.win_x = 4;
    opt.zero_y = 1;
    opt.zero_x = 1;
    std::vector<double> saddle(64 * 64, 0.0);
    for (std::size_t r = 0; r < 64; ++r) {
        for (std::size_t c = 0; c < 64; ++c) {
            saddle[r * 64 + c] = 128.0 + 100.0 * std::tanh(1.2 * (static_cast<double>(r) - 31.42))
                                             * std::tanh(1.2 * (static_cast<double>(c) - 33.76));
        }
    }
    const std::array<double, 2> init{32.5, 32.8};
    const auto ref = slimcv::corner_subpix_iter(saddle.data(), 64, 64, init.data(), 1, opt);
    CHECK(std::hypot(ref[0] - 31.42, ref[1] - 33.76) < 0.045);

    // Invalid family/dictionary throws
    bool threw = false;
    try {
        (void)slimcv::detect_apriltag(blank.data(), 64, 64, "invalid_fam");
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
}

} // namespace

int main() {
    try {
        test_lsd();
        std::cout << "[PASS] test_lsd\n";
        test_hough_circles_gradient();
        std::cout << "[PASS] test_hough_circles_gradient\n";
        test_detect_ellipses();
        std::cout << "[PASS] test_detect_ellipses\n";
        test_corner_subpix_iter();
        std::cout << "[PASS] test_corner_subpix_iter\n";
        test_detect_chessboard_sb();
        std::cout << "[PASS] test_detect_chessboard_sb\n";
        test_apriltag_and_aruco();
        std::cout << "[PASS] test_apriltag_and_aruco\n";
        test_edge_cases();
        std::cout << "[PASS] test_edge_cases\n";
        std::cout << "All detectors and fiducials native tests passed!\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAILED: " << e.what() << "\n";
        return 1;
    }
}
