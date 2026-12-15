#include "slimcv/geom2d_ops.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

void require(bool cond, const char* msg) {
    if (!cond) {
        throw std::runtime_error(msg);
    }
}

bool approx_eq(double a, double b, double tol = 1e-9) {
    return std::abs(a - b) <= tol;
}

double poly_signed_area(const std::vector<double>& flat) {
    const std::size_t n = flat.size() / 2;
    if (n < 3) return 0.0;
    double sum = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t j = (i + 1) % n;
        sum += flat[2 * i] * flat[2 * j + 1] - flat[2 * j] * flat[2 * i + 1];
    }
    return 0.5 * sum;
}

double total_abs_area(const std::vector<std::vector<double>>& rings) {
    double total = 0.0;
    for (const auto& r : rings) {
        total += std::abs(poly_signed_area(r));
    }
    return total;
}

template <typename Fn>
void expect_throws(Fn&& fn, const char* msg) {
    bool threw = false;
    try {
        fn();
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, msg);
}

void test_min_area_rect() {
    // 1. Single point
    {
        const double pts[2]{3.5, -2.0};
        const auto res = slimcv::spatial::min_area_rect(pts, 1);
        require(approx_eq(res.center_x, 3.5) && approx_eq(res.center_y, -2.0), "single point center");
        require(approx_eq(res.width, 0.0) && approx_eq(res.height, 0.0), "single point dims");
        for (int i = 0; i < 4; ++i) {
            require(approx_eq(res.corners[2 * i], 3.5) && approx_eq(res.corners[2 * i + 1], -2.0), "single point corners");
        }
    }

    // 2. Collinear diagonal points
    {
        const double pts[8]{0.0, 0.0, 1.5, 2.0, 3.0, 4.0, 0.6, 0.8};
        const auto res = slimcv::spatial::min_area_rect(pts, 4);
        require(approx_eq(res.width, 0.0, 1e-12), "collinear width zero");
        require(approx_eq(res.height, 5.0, 1e-12), "collinear height 5");
        require(approx_eq(res.center_x, 1.5, 1e-12) && approx_eq(res.center_y, 2.0, 1e-12), "collinear center");
    }

    // 3. Rotated rectangle + interior points
    {
        const double theta = 0.62;
        const double ct = std::cos(theta);
        const double st = std::sin(theta);
        const double cx0 = 120.0, cy0 = -45.0;
        const double hw = 1.5, hh = 3.5;

        std::vector<double> pts;
        const double lx[4]{-hw, hw, hw, -hw};
        const double ly[4]{-hh, -hh, hh, hh};
        for (int i = 0; i < 4; ++i) {
            pts.push_back(cx0 + ct * lx[i] - st * ly[i]);
            pts.push_back(cy0 + st * lx[i] + ct * ly[i]);
        }
        std::mt19937_64 rng(123);
        std::uniform_real_distribution<double> ux(-hw, hw);
        std::uniform_real_distribution<double> uy(-hh, hh);
        for (int i = 0; i < 50; ++i) {
            const double x = ux(rng);
            const double y = uy(rng);
            pts.push_back(cx0 + ct * x - st * y);
            pts.push_back(cy0 + st * x + ct * y);
        }

        const auto res = slimcv::spatial::min_area_rect(pts.data(), pts.size() / 2);
        require(approx_eq(res.center_x, cx0, 1e-11), "rotated rect cx");
        require(approx_eq(res.center_y, cy0, 1e-11), "rotated rect cy");
        require(approx_eq(res.width, 2.0 * hw, 1e-11), "rotated rect width");
        require(approx_eq(res.height, 2.0 * hh, 1e-11), "rotated rect height");
        require(res.width <= res.height + 1e-12, "width <= height");

        // Verify CCW orientation of corners
        std::vector<double> cvec(res.corners.begin(), res.corners.end());
        require(approx_eq(poly_signed_area(cvec), 21.0, 1e-10), "rotated rect corners CCW area 21");

        // Verify every point is inside the returned rectangle
        const double ux_ax = std::cos(res.angle_rad);
        const double uy_ax = std::sin(res.angle_rad);
        const double vx_ax = -uy_ax;
        const double vy_ax = ux_ax;
        for (std::size_t i = 0; i < pts.size() / 2; ++i) {
            const double dx = pts[2 * i] - res.center_x;
            const double dy = pts[2 * i + 1] - res.center_y;
            const double pu = std::abs(dx * ux_ax + dy * uy_ax);
            const double pv = std::abs(dx * vx_ax + dy * vy_ax);
            require(pu <= 0.5 * res.width + 1e-11, "point inside width");
            require(pv <= 0.5 * res.height + 1e-11, "point inside height");
        }
    }

    expect_throws([] { slimcv::spatial::min_area_rect(nullptr, 0); }, "empty min_area_rect");
    expect_throws([] {
        const double p[2]{std::numeric_limits<double>::quiet_NaN(), 0.0};
        slimcv::spatial::min_area_rect(p, 1);
    }, "NaN min_area_rect");
}

void test_min_enclosing_circle() {
    // 1. Single point
    {
        const double p[2]{4.0, -5.0};
        const auto c = slimcv::spatial::min_enclosing_circle(p, 1);
        require(approx_eq(c.center_x, 4.0) && approx_eq(c.center_y, -5.0) && approx_eq(c.radius, 0.0), "single point circle");
    }

    // 2. Obtuse triangle (diameter circle, NOT circumcircle)
    {
        const double pts[6]{0.0, 0.0, 10.0, 0.0, 5.0, 0.5};
        const auto c = slimcv::spatial::min_enclosing_circle(pts, 3);
        require(approx_eq(c.center_x, 5.0, 1e-11), "obtuse cx");
        require(approx_eq(c.center_y, 0.0, 1e-11), "obtuse cy");
        require(approx_eq(c.radius, 5.0, 1e-11), "obtuse radius");
    }

    // 3. Equilateral triangle
    {
        const double s = 2.0;
        const double pts[6]{0.0, 0.0, s, 0.0, 0.5 * s, 0.5 * std::sqrt(3.0) * s};
        const auto c = slimcv::spatial::min_enclosing_circle(pts, 3);
        require(approx_eq(c.radius, s / std::sqrt(3.0), 1e-11), "equilateral circumradius");
    }

    // 4. Shifted large cloud far from origin
    {
        std::mt19937_64 rng(999);
        std::normal_distribution<double> dist(0.0, 10.0);
        std::vector<double> pts(400);
        for (std::size_t i = 0; i < 200; ++i) {
            pts[2 * i] = 1e6 + dist(rng);
            pts[2 * i + 1] = -2e6 + dist(rng);
        }
        const auto c = slimcv::spatial::min_enclosing_circle(pts.data(), 200);
        int boundary_cnt = 0;
        for (std::size_t i = 0; i < 200; ++i) {
            const double d = std::hypot(pts[2 * i] - c.center_x, pts[2 * i + 1] - c.center_y);
            require(d <= c.radius + 1e-11, "all points enclosed");
            if (std::abs(d - c.radius) <= 1e-9) {
                ++boundary_cnt;
            }
        }
        require(boundary_cnt >= 2, "at least 2 boundary points support MEC");
    }

    expect_throws([] { slimcv::spatial::min_enclosing_circle(nullptr, 0); }, "empty MEC");
    expect_throws([] {
        const double p[2]{std::numeric_limits<double>::infinity(), 1.0};
        slimcv::spatial::min_enclosing_circle(p, 1);
    }, "Inf MEC");
}

void test_clip_polygon_convex() {
    // Square subject [0, 2]^2 clipped by CW diamond [(1, -1), (-1, 1), (1, 3), (3, 1)]
    const double subj[8]{0.0, 0.0, 2.0, 0.0, 2.0, 2.0, 0.0, 2.0};
    const double clip_cw[8]{1.0, -1.0, -1.0, 1.0, 1.0, 3.0, 3.0, 1.0};
    const double clip_ccw[8]{1.0, -1.0, 3.0, 1.0, 1.0, 3.0, -1.0, 1.0};

    const auto out_cw = slimcv::spatial::clip_polygon_convex(subj, 4, clip_cw, 4);
    const auto out_ccw = slimcv::spatial::clip_polygon_convex(subj, 4, clip_ccw, 4);
    require(out_cw.size() == 8 && out_ccw.size() == 8, "square clipped by diamond keeps 4 corners");
    require(approx_eq(poly_signed_area(out_cw), 4.0, 1e-11), "clip area 4");
    require(approx_eq(poly_signed_area(out_ccw), 4.0, 1e-11), "clip ccw area 4");

    // Partial intersection: [0, 2]^2 clipped by [1, 3] x [1, 3] -> [1, 2]^2 (area 1)
    const double clip_shift[8]{1.0, 1.0, 3.0, 1.0, 3.0, 3.0, 1.0, 3.0};
    const auto out_shift = slimcv::spatial::clip_polygon_convex(subj, 4, clip_shift, 4);
    require(approx_eq(poly_signed_area(out_shift), 1.0, 1e-11), "shifted overlap area 1");

    // Disjoint & edge-touching -> empty
    const double clip_disjoint[8]{5.0, 5.0, 6.0, 5.0, 6.0, 6.0, 5.0, 6.0};
    require(slimcv::spatial::clip_polygon_convex(subj, 4, clip_disjoint, 4).empty(), "disjoint empty");

    const double clip_touch[8]{2.0, 0.0, 3.0, 0.0, 3.0, 2.0, 2.0, 2.0};
    require(slimcv::spatial::clip_polygon_convex(subj, 4, clip_touch, 4).empty(), "edge-touch empty");

    // Non-convex clip polygon throws
    const double l_shape[12]{0.0, 0.0, 2.0, 0.0, 2.0, 1.0, 1.0, 1.0, 1.0, 2.0, 0.0, 2.0};
    expect_throws([&] { slimcv::spatial::clip_polygon_convex(subj, 4, l_shape, 6); }, "non-convex clip throws");
}

void test_polygon_boolean() {
    using slimcv::spatial::PolygonBooleanOp;

    // 1. Overlapping L-shape and rectangle (concave + coincident edges)
    const double l_shape[12]{0.0, 0.0, 3.0, 0.0, 3.0, 1.0, 1.0, 1.0, 1.0, 3.0, 0.0, 3.0}; // area 5
    const double rect[8]{0.0, 0.0, 2.0, 0.0, 2.0, 2.0, 0.0, 2.0}; // area 4

    const auto inter = slimcv::spatial::polygon_boolean(l_shape, 6, rect, 4, PolygonBooleanOp::intersection);
    const auto uni = slimcv::spatial::polygon_boolean(l_shape, 6, rect, 4, PolygonBooleanOp::union_op);
    const auto diff = slimcv::spatial::polygon_boolean(l_shape, 6, rect, 4, PolygonBooleanOp::difference);
    const auto xr = slimcv::spatial::polygon_boolean(l_shape, 6, rect, 4, PolygonBooleanOp::xor_op);

    // Intersection is [0,2]x[0,1] U [0,1]x[1,2] -> area 3
    require(inter.size() == 1 && approx_eq(total_abs_area(inter), 3.0, 1e-10), "L & rect intersection area 3");
    // Union -> area 5 + 4 - 3 = 6
    require(uni.size() == 1 && approx_eq(total_abs_area(uni), 6.0, 1e-10), "L | rect union area 6");
    // Difference -> 2 disjoint rectangles [2,3]x[0,1] and [0,1]x[2,3] -> area 2
    require(diff.size() == 2 && approx_eq(total_abs_area(diff), 2.0, 1e-10), "L \\ rect 2 pieces area 2");
    // XOR -> area 6 - 3 = 3
    require(approx_eq(total_abs_area(xr), 3.0, 1e-10), "L ^ rect xor area 3");

    // 2. Shared boundary edge (adjacent unit squares)
    const double sq1[8]{0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0};
    const double sq2[8]{1.0, 0.0, 2.0, 0.0, 2.0, 1.0, 1.0, 1.0};
    require(slimcv::spatial::polygon_boolean(sq1, 4, sq2, 4, PolygonBooleanOp::intersection).empty(), "shared edge inter empty");
    const auto adj_u = slimcv::spatial::polygon_boolean(sq1, 4, sq2, 4, PolygonBooleanOp::union_op);
    require(adj_u.size() == 1 && approx_eq(total_abs_area(adj_u), 2.0, 1e-10), "shared edge union merged");
    const auto adj_d = slimcv::spatial::polygon_boolean(sq1, 4, sq2, 4, PolygonBooleanOp::difference);
    require(adj_d.size() == 1 && approx_eq(total_abs_area(adj_d), 1.0, 1e-10), "shared edge diff preserved");

    // 3. Bow-tie corner-touching squares
    const double sq3[8]{1.0, 1.0, 2.0, 1.0, 2.0, 2.0, 1.0, 2.0};
    const auto bow_u = slimcv::spatial::polygon_boolean(sq1, 4, sq3, 4, PolygonBooleanOp::union_op);
    require(bow_u.size() == 2 && approx_eq(total_abs_area(bow_u), 2.0, 1e-10), "corner-touch union gives 2 simple rings");

    // 4. Identical polygons (opposite winding)
    const double sq1_cw[8]{0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0};
    require(slimcv::spatial::polygon_boolean(sq1, 4, sq1_cw, 4, PolygonBooleanOp::difference).empty(), "identical diff empty");
    require(slimcv::spatial::polygon_boolean(sq1, 4, sq1_cw, 4, PolygonBooleanOp::xor_op).empty(), "identical xor empty");
    require(approx_eq(total_abs_area(slimcv::spatial::polygon_boolean(sq1, 4, sq1_cw, 4, PolygonBooleanOp::intersection)), 1.0, 1e-10), "identical inter 1");

    expect_throws([] { slimcv::spatial::parse_polygon_boolean_op("bad"); }, "invalid boolean op");
}

void test_prune_skeleton_spurs() {
    // 1. T-junction with short spur (len = 3 < 5) on a vertical trunk (arms len = 6 >= 5)
    {
        const std::size_t H = 15, W = 15;
        std::vector<std::uint8_t> skel(H * W, 0), out(H * W, 0);
        for (std::size_t r = 1; r <= 13; ++r) skel[r * W + 3] = 1;
        skel[7 * W + 4] = 1;
        skel[7 * W + 5] = 1;
        skel[7 * W + 6] = 1; // geodesic length from (7,6) to junction (7,3) is 3.0

        slimcv::prune_skeleton_spurs_into(skel.data(), H, W, out.data(), 5.0, true);
        for (std::size_t r = 1; r <= 13; ++r) {
            require(out[r * W + 3] == 1, "trunk preserved including junction");
        }
        require(out[7 * W + 4] == 0 && out[7 * W + 5] == 0 && out[7 * W + 6] == 0, "short spur pruned");

        // With min_length = 3.0 (strictly shorter than min_length), spur is kept!
        slimcv::prune_skeleton_spurs_into(skel.data(), H, W, out.data(), 3.0, true);
        require(out[7 * W + 6] == 1, "spur of exact length min_length kept");
    }

    // 2. Diagonal geodesic length check
    {
        // 2a. Diagonal Y-junction: trunk (1,1)..(9,9) (arms len 4*sqrt(2) ~= 5.657), branch (4,6)-(3,7) -> len 2*sqrt(2) ~= 2.8284
        const std::size_t H = 13, W = 13;
        std::vector<std::uint8_t> skel(H * W, 0), out(H * W, 0);
        for (std::size_t k = 1; k <= 9; ++k) skel[k * W + k] = 1;
        skel[4 * W + 6] = 1;
        skel[3 * W + 7] = 1;

        slimcv::prune_skeleton_spurs_into(skel.data(), H, W, out.data(), 2.5, true);
        require(out[3 * W + 7] == 1 && out[4 * W + 6] == 1, "diagonal branch > 2.5 kept");

        slimcv::prune_skeleton_spurs_into(skel.data(), H, W, out.data(), 3.0, true);
        require(out[3 * W + 7] == 0 && out[4 * W + 6] == 0, "diagonal branch < 3.0 pruned");
        require(out[5 * W + 5] == 1, "diagonal junction on trunk preserved");
    }
    {
        // 2b. Diagonal spur on vertical wall: (2,5)->(3,4)->(3,3), geodesic len = sqrt(2) + 1.0 ~= 2.4142
        const std::size_t H = 9, W = 9;
        std::vector<std::uint8_t> skel(H * W, 0), out(H * W, 0);
        for (std::size_t r = 1; r <= 7; ++r) skel[r * W + 3] = 1;
        skel[3 * W + 4] = 1;
        skel[2 * W + 5] = 1;

        slimcv::prune_skeleton_spurs_into(skel.data(), H, W, out.data(), 2.0, true);
        require(out[2 * W + 5] == 1 && out[3 * W + 4] == 1, "wall diagonal branch > 2.0 kept");

        slimcv::prune_skeleton_spurs_into(skel.data(), H, W, out.data(), 2.5, true);
        require(out[2 * W + 5] == 0 && out[3 * W + 4] == 0, "wall diagonal branch < 2.5 pruned cleanly");
        require(out[3 * W + 3] == 1, "wall junction preserved");
    }

    // 3. Cycle + short spur (lollipop) and preserve_cycles toggle
    {
        const std::size_t H = 11, W = 13;
        std::vector<std::uint8_t> skel(H * W, 0), out(H * W, 0);
        // 5x5 square ring at rows 2..6, cols 2..6 (perimeter = 16)
        for (std::size_t k = 2; k <= 6; ++k) {
            skel[2 * W + k] = 1;
            skel[6 * W + k] = 1;
            skel[k * W + 2] = 1;
            skel[k * W + 6] = 1;
        }
        // Short spur attached at (4, 6) -> (4, 7), (4, 8) (length 2)
        skel[4 * W + 7] = 1;
        skel[4 * W + 8] = 1;

        slimcv::prune_skeleton_spurs_into(skel.data(), H, W, out.data(), 20.0, true);
        require(out[4 * W + 7] == 0 && out[4 * W + 8] == 0, "lollipop spur pruned");
        for (std::size_t k = 2; k <= 6; ++k) {
            require(out[2 * W + k] == 1 && out[6 * W + k] == 1 && out[k * W + 2] == 1 && out[k * W + 6] == 1,
                    "cycle preserved when preserve_cycles=true");
        }

        slimcv::prune_skeleton_spurs_into(skel.data(), H, W, out.data(), 20.0, false);
        std::size_t sum = 0;
        for (std::uint8_t v : out) sum += v;
        require(sum == 0, "small cycle (< min_length) pruned when preserve_cycles=false");
    }

    expect_throws([] {
        const std::uint8_t s[4]{1, 0, 0, 0};
        std::uint8_t o[4]{};
        slimcv::prune_skeleton_spurs_into(s, 2, 2, o, -1.0, true);
    }, "negative min_length throws");
}

} // namespace

int main() {
    try {
        test_min_area_rect();
        test_min_enclosing_circle();
        test_clip_polygon_convex();
        test_polygon_boolean();
        test_prune_skeleton_spurs();
        std::cout << "All geom2d_ops native tests passed.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Test failed: " << e.what() << "\n";
        return 1;
    } catch (...) {
        std::cerr << "Test failed: unknown exception\n";
        return 1;
    }
}
