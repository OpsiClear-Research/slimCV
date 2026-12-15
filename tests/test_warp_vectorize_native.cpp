#include "slimcv/warp_vectorize.hpp"
#include "slimcv/spatial_geometry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

void require(bool cond, const char* msg) {
    if (!cond) {
        throw std::runtime_error(msg);
    }
}

bool approx_eq(double a, double b, double tol = 1.0e-9) {
    return std::abs(a - b) <= tol;
}

double poly_signed_area(const std::vector<double>& flat) {
    const std::size_t n = flat.size() / 2;
    if (n < 3) {
        return 0.0;
    }
    double sum = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t j = (i + 1) % n;
        sum += flat[2 * i] * flat[2 * j + 1] - flat[2 * j] * flat[2 * i + 1];
    }
    return 0.5 * sum;
}

double total_abs_area(const std::vector<std::vector<double>>& rings) {
    double sum = 0.0;
    for (const auto& r : rings) {
        sum += std::abs(poly_signed_area(r));
    }
    return sum;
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

void test_seam_carving() {
    // 1. Remove mask removes bright stripe while protect mask preserves protected column
    {
        const std::size_t h = 24;
        const std::size_t w = 32;
        std::vector<double> img(h * w, 0.2);
        std::vector<std::uint8_t> protect(h * w, 0);
        std::vector<std::uint8_t> remove(h * w, 0);

        for (std::size_t r = 0; r < h; ++r) {
            for (std::size_t c = 4; c < 8; ++c) {
                img[r * w + c] = 0.9; // Protected feature
                protect[r * w + c] = 1;
            }
            for (std::size_t c = 18; c < 22; ++c) {
                img[r * w + c] = 0.95; // Object to remove (width 4)
                remove[r * w + c] = 1;
            }
        }

        const std::size_t tw = 28;
        std::vector<double> out(h * tw, 0.0);
        require(
            slimcv::seam_carve_into(
                img.data(), out.data(), slimcv::PixelType::float64,
                h, w, 1, h, tw, slimcv::SeamEnergyMode::forward,
                protect.data(), remove.data()),
            "seam_carve remove_mask succeeded");

        // Protected stripe (cols 4..7) must remain intact, removed stripe (0.95) must be gone
        double max_out = 0.0;
        for (double v : out) {
            max_out = std::max(max_out, v);
        }
        require(max_out < 0.92, "remove_mask region completely carved out");
        for (std::size_t r = 0; r < h; ++r) {
            for (std::size_t c = 4; c < 8; ++c) {
                require(approx_eq(out[r * tw + c], 0.9, 1.0e-12), "protect_mask preserved feature");
            }
        }
    }

    // 2. Multi-seam enlarging (uint8 RGB): verify inserted seams do NOT collapse to 1 column
    {
        const std::size_t h = 20;
        const std::size_t w = 24;
        const std::size_t ch = 3;
        std::vector<std::uint8_t> img(h * w * ch, 10);
        // Add a high-energy textured vertical foreground bar at cols 10..13
        for (std::size_t r = 0; r < h; ++r) {
            for (std::size_t c = 10; c < 14; ++c) {
                const std::uint8_t base = static_cast<std::uint8_t>(210 + (c - 10) * 14 + (r % 2) * 3);
                img[(r * w + c) * ch + 0] = base;
                img[(r * w + c) * ch + 1] = 200;
                img[(r * w + c) * ch + 2] = 100;
            }
        }
        const std::size_t th = 26;
        const std::size_t tw = 34; // +10 cols (> 0, <= w)
        std::vector<std::uint8_t> out(th * tw * ch, 0);
        require(
            slimcv::seam_carve_into(
                img.data(), out.data(), slimcv::PixelType::uint8,
                h, w, ch, th, tw, slimcv::SeamEnergyMode::forward,
                nullptr, nullptr),
            "seam_carve enlarge succeeded");

        // Central bar should still be 4 pixels wide (not stretched)
        std::size_t bright_cols = 0;
        for (std::size_t c = 0; c < tw; ++c) {
            if (out[(th / 2 * tw + c) * ch + 0] > 200) {
                ++bright_cols;
            }
        }
        require(bright_cols == 4, "enlarging did not stretch high-energy foreground bar");
    }

    // 3. Large enlarging (> 2x width via multi-pass)
    {
        const std::size_t h = 10;
        const std::size_t w = 8;
        std::vector<double> img(h * w, 0.5);
        const std::size_t tw = 22;
        std::vector<double> out(h * tw, 0.0);
        require(
            slimcv::seam_carve_into(
                img.data(), out.data(), slimcv::PixelType::float64,
                h, w, 1, h, tw, slimcv::SeamEnergyMode::backward),
            "seam_carve >2x enlarge succeeded");
        for (double v : out) {
            require(approx_eq(v, 0.5, 1.0e-12), "constant image invariant under seam enlargement");
        }
    }
}

void test_warp_mls() {
    // Verify exact handle alignment and global rigid/similarity/affine recovery
    const std::size_t h = 64;
    const std::size_t w = 64;
    std::vector<double> src(h * w, 0.0);
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < w; ++x) {
            src[y * w + x] = static_cast<double>(x) * 1.5 + static_cast<double>(y) * 2.5;
        }
    }

    // Pure rigid rotation + translation by 30 deg around (32, 32)
    const double theta = 0.5235987755982989;
    const double ct = std::cos(theta);
    const double st = std::sin(theta);
    const std::vector<double> src_pts{
        20.0, 20.0,
        44.0, 20.0,
        44.0, 44.0,
        20.0, 44.0
    };
    std::vector<double> dst_pts(8);
    for (std::size_t i = 0; i < 4; ++i) {
        const double dx = src_pts[2 * i] - 32.0;
        const double dy = src_pts[2 * i + 1] - 32.0;
        dst_pts[2 * i] = 32.0 + ct * dx - st * dy + 2.0;
        dst_pts[2 * i + 1] = 32.0 + st * dx + ct * dy - 1.5;
    }

    for (auto mode : {slimcv::MlsMode::rigid, slimcv::MlsMode::similarity, slimcv::MlsMode::affine}) {
        std::vector<double> out(h * w, 0.0);
        require(
            slimcv::warp_mls_into(
                src.data(), out.data(), slimcv::PixelType::float64,
                h, w, 1, src_pts.data(), dst_pts.data(), 4, mode, 1.0, 4),
            "warp_mls_into succeeded");

        // Check handle sampling accuracy
        for (std::size_t i = 0; i < 4; ++i) {
            const double dx = dst_pts[2 * i];
            const double dy = dst_pts[2 * i + 1];
            const auto ix = static_cast<std::size_t>(std::floor(dx));
            const auto iy = static_cast<std::size_t>(std::floor(dy));
            const double fx = dx - static_cast<double>(ix);
            const double fy = dy - static_cast<double>(iy);
            const double sampled =
                (1.0 - fy) * ((1.0 - fx) * out[iy * w + ix] + fx * out[iy * w + ix + 1]) +
                fy * ((1.0 - fx) * out[(iy + 1) * w + ix] + fx * out[(iy + 1) * w + ix + 1]);
            const double expected = src_pts[2 * i] * 1.5 + src_pts[2 * i + 1] * 2.5;
            require(approx_eq(sampled, expected, 1.0e-9), "MLS handle maps dst_pts[i] -> src_pts[i]");
        }
    }

    // Nonlinear local pinch with grid_step=1: exact handle pixel alignment
    std::vector<std::uint8_t> img_u8(h * w, 0);
    img_u8[20 * w + 20] = 255;
    const std::vector<double> p_src{
        0.0, 0.0, 63.0, 0.0, 63.0, 63.0, 0.0, 63.0, 20.0, 20.0
    };
    const std::vector<double> p_dst{
        0.0, 0.0, 63.0, 0.0, 63.0, 63.0, 0.0, 63.0, 32.0, 36.0
    };
    std::vector<std::uint8_t> out_u8(h * w, 0);
    require(
        slimcv::warp_mls_into(
            img_u8.data(), out_u8.data(), slimcv::PixelType::uint8,
            h, w, 1, p_src.data(), p_dst.data(), 5, slimcv::MlsMode::rigid, 1.0, 1),
        "warp_mls local pinch succeeded");
    require(out_u8[36 * w + 32] == 255, "local MLS handle exact pixel sampling");
}

void test_trace_contours_bezier() {
    // 1. Filled disk + 1-pixel speckle filtered by turdsize=2
    const std::size_t h = 80;
    const std::size_t w = 80;
    std::vector<std::uint8_t> mask(h * w, 0);
    std::size_t fg_pixels = 0;
    for (std::size_t r = 0; r < h; ++r) {
        for (std::size_t c = 0; c < w; ++c) {
            const double dx = static_cast<double>(c) - 40.0;
            const double dy = static_cast<double>(r) - 40.0;
            if (dx * dx + dy * dy <= 20.0 * 20.0) {
                mask[r * w + c] = 1;
                ++fg_pixels;
            }
        }
    }
    mask[2 * w + 2] = 1; // 1-pixel speckle (< turdsize=2)

    const auto contours = slimcv::trace_contours_bezier(mask.data(), h, w, 2, 1.0, 0.2);
    require(contours.size() == 1, "1-pixel speckle filtered by turdsize=2");
    const auto& c = contours[0];
    require(c.num_segments >= 4 && !c.is_hole, "disk has >=4 Bezier segments and is outer");
    require(c.control_points.size() == c.num_segments * 8, "control_points buffer size matches");

    // Closed-loop invariant P3[i] == P0[(i+1)%N]
    for (std::size_t i = 0; i < c.num_segments; ++i) {
        const std::size_t nxt = (i + 1) % c.num_segments;
        const double p3x = c.control_points[i * 8 + 6];
        const double p3y = c.control_points[i * 8 + 7];
        const double p0x = c.control_points[nxt * 8 + 0];
        const double p0y = c.control_points[nxt * 8 + 1];
        require(approx_eq(p3x, p0x, 1.0e-12) && approx_eq(p3y, p0y, 1.0e-12),
                "closed loop invariant P3[i] == P0[(i+1)%N]");
    }

    // Approximate area via fine polyline sampling of cubic Beziers
    std::vector<double> poly_flat;
    for (std::size_t i = 0; i < c.num_segments; ++i) {
        const double* p = c.control_points.data() + i * 8;
        const int steps = 16;
        for (int s = 0; s < steps; ++s) {
            const double t = static_cast<double>(s) / static_cast<double>(steps);
            const double u = 1.0 - t;
            const double b0 = u * u * u;
            const double b1 = 3.0 * u * u * t;
            const double b2 = 3.0 * u * t * t;
            const double b3 = t * t * t;
            poly_flat.push_back(b0 * p[0] + b1 * p[2] + b2 * p[4] + b3 * p[6]);
            poly_flat.push_back(b0 * p[1] + b1 * p[3] + b2 * p[5] + b3 * p[7]);
        }
    }
    const double traced_area = std::abs(poly_signed_area(poly_flat));
    const double rel_err = std::abs(traced_area - static_cast<double>(fg_pixels)) /
                           static_cast<double>(fg_pixels);
    require(rel_err < 0.03, "disk Bezier contour area within 3% of mask area");

    // Check rasterized IoU >= 0.97
    const std::size_t np = poly_flat.size() / 2;
    std::size_t inter_px = 0;
    std::size_t union_px = 0;
    for (std::size_t r = 0; r < h; ++r) {
        const double py = static_cast<double>(r);
        for (std::size_t col = 0; col < w; ++col) {
            const double px = static_cast<double>(col);
            bool in_poly = false;
            for (std::size_t i = 0, j = np - 1; i < np; j = i++) {
                const double xi = poly_flat[2 * i], yi = poly_flat[2 * i + 1];
                const double xj = poly_flat[2 * j], yj = poly_flat[2 * j + 1];
                if (((yi > py) != (yj > py)) &&
                    (px < (xj - xi) * (py - yi) / (yj - yi) + xi)) {
                    in_poly = !in_poly;
                }
            }
            const bool in_mask = (mask[r * w + col] != 0);
            if (in_mask && in_poly) ++inter_px;
            if (in_mask || in_poly) ++union_px;
        }
    }
    const double iou = static_cast<double>(inter_px) / static_cast<double>(union_px);
    require(iou >= 0.97, "disk Bezier rasterized IoU >= 0.97");

    // Verify opttolerance=0.2 reduces segment count vs opttolerance=0.0
    const auto contours_no_opt = slimcv::trace_contours_bezier(mask.data(), h, w, 2, 1.0, 0.0);
    require(contours_no_opt.size() == 1 && c.num_segments <= contours_no_opt[0].num_segments,
            "opttolerance merges segments cleanly");

    // 2. Axis-aligned rectangle traces to 4 sharp-corner straight segments
    std::fill(mask.begin(), mask.end(), std::uint8_t{0});
    for (std::size_t r = 10; r < 30; ++r) {
        for (std::size_t c_idx = 15; c_idx < 45; ++c_idx) {
            mask[r * w + c_idx] = 1;
        }
    }
    const auto rect_c = slimcv::trace_contours_bezier(mask.data(), h, w, 2, 1.0, 0.2);
    require(rect_c.size() == 1 && rect_c[0].num_segments == 4, "rectangle traces to 4 Bezier segments");
}

void test_constrained_delaunay() {
    // Non-convex L-shape + interior constraint edge crossing Delaunay diagonal
    const std::vector<double> pts{
        0.0, 0.0,   // 0
        4.0, 0.0,   // 1
        4.0, 1.0,   // 2
        1.0, 1.0,   // 3
        1.0, 4.0,   // 4
        0.0, 4.0,   // 5
        0.4, 0.4,   // 6
        3.5, 0.5,   // 7
        0.5, 3.5    // 8
    };
    // Edges (2, 4) crosses convex hull gap; (6, 7) and (6, 8) cross Delaunay edges
    const std::vector<std::int64_t> edges{
        0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 0,
        2, 4, 6, 7, 6, 8
    };
    const auto tris = slimcv::spatial::constrained_delaunay(
        pts.data(), pts.size() / 2, edges.data(), edges.size() / 2);
    require(!tris.empty() && tris.size() % 3 == 0, "CDT returned valid triangle array");

    std::set<std::pair<std::int64_t, std::int64_t>> tri_edges;
    double area_sum = 0.0;
    for (std::size_t t = 0; t < tris.size() / 3; ++t) {
        const std::int64_t i0 = tris[3 * t + 0];
        const std::int64_t i1 = tris[3 * t + 1];
        const std::int64_t i2 = tris[3 * t + 2];
        const double o = slimcv::spatial::orient2d(
            pts.data() + 2 * i0, pts.data() + 2 * i1, pts.data() + 2 * i2);
        require(o > 0.0, "CDT triangle strictly CCW");
        area_sum += 0.5 * o;

        auto add_e = [&](std::int64_t a, std::int64_t b) {
            tri_edges.emplace(std::min(a, b), std::max(a, b));
        };
        add_e(i0, i1);
        add_e(i1, i2);
        add_e(i2, i0);
    }
    // Convex hull of pts is [0,4]x[0,4] minus corner? Wait: (4,0),(4,1),(1,4),(0,4),(0,0) -> area 16 - 4.5 = 11.5
    require(approx_eq(area_sum, 11.5, 1.0e-10), "CDT preserves exact convex hull area");

    for (std::size_t e = 0; e < edges.size() / 2; ++e) {
        const auto a = std::min(edges[2 * e], edges[2 * e + 1]);
        const auto b = std::max(edges[2 * e], edges[2 * e + 1]);
        require(tri_edges.count({a, b}) > 0, "CDT contains constrained edge verbatim");
    }

    // Properly crossing constraints must throw invalid_argument
    const std::vector<double> sq{0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0};
    const std::vector<std::int64_t> cross_e{0, 2, 1, 3};
    expect_throws([&]() {
        slimcv::spatial::constrained_delaunay(sq.data(), 4, cross_e.data(), 2);
    }, "crossing constraint edges throw");
}

void test_offset_polygon() {
    // 1. Unit square outward/inward/collapse
    const std::vector<double> sq{0.0, 0.0, 10.0, 0.0, 10.0, 10.0, 0.0, 10.0};
    {
        const auto out_m = slimcv::spatial::offset_polygon(
            sq.data(), 4, 2.0, slimcv::spatial::OffsetJoinType::miter, 2.0, 8);
        require(out_m.size() == 1 && approx_eq(total_abs_area(out_m), 196.0, 1.0e-8),
                "square outward miter +2 area = 196");

        const auto out_b = slimcv::spatial::offset_polygon(
            sq.data(), 4, 2.0, slimcv::spatial::OffsetJoinType::bevel, 2.0, 8);
        require(out_b.size() == 1 && approx_eq(total_abs_area(out_b), 188.0, 1.0e-8),
                "square outward bevel +2 area = 188");

        const auto out_r = slimcv::spatial::offset_polygon(
            sq.data(), 4, 2.0, slimcv::spatial::OffsetJoinType::round, 2.0, 16);
        const double expected_r = 100.0 + 80.0 + 3.14159265358979323846 * 4.0;
        require(out_r.size() == 1 && approx_eq(total_abs_area(out_r), expected_r, 0.05),
                "square outward round +2 area matches pi*r^2");

        const auto in_2 = slimcv::spatial::offset_polygon(
            sq.data(), 4, -2.0, slimcv::spatial::OffsetJoinType::miter, 2.0, 8);
        require(in_2.size() == 1 && approx_eq(total_abs_area(in_2), 36.0, 1.0e-8),
                "square inward -2 area = 36");

        const auto collapsed = slimcv::spatial::offset_polygon(
            sq.data(), 4, -5.5, slimcv::spatial::OffsetJoinType::miter, 2.0, 8);
        require(collapsed.empty(), "square inward past collapse returns empty");
    }

    // 2. Dumbbell splitting into 2 rings under inward offset
    {
        const std::vector<double> dumbbell{
            0.0, 0.0, 4.0, 0.0, 4.0, 1.5, 6.0, 1.5, 6.0, 0.0, 10.0, 0.0,
            10.0, 4.0, 6.0, 4.0, 6.0, 2.5, 4.0, 2.5, 4.0, 4.0, 0.0, 4.0
        };
        const auto split = slimcv::spatial::offset_polygon(
            dumbbell.data(), dumbbell.size() / 2, -0.6,
            slimcv::spatial::OffsetJoinType::miter, 2.0, 8);
        // Each 4x4 lobe shrinks by 0.6 on all sides -> 2.8 x 2.8 = 7.84 each -> total 15.68
        require(split.size() == 2, "dumbbell inward offset splits into 2 rings");
        require(approx_eq(total_abs_area(split), 2.0 * 2.8 * 2.8, 1.0e-6),
                "dumbbell split lobes area exact");
    }
}

} // namespace

int main() {
    try {
        test_seam_carving();
        test_warp_mls();
        test_trace_contours_bezier();
        test_constrained_delaunay();
        test_offset_polygon();
        std::cout << "All warp_vectorize & spatial_cdt_offset native tests passed.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    } catch (...) {
        std::cerr << "FAIL: unknown exception\n";
        return 1;
    }
}
