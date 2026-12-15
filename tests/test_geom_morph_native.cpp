#include "slimcv/morphology.hpp"
#include "slimcv/morphology_chords.hpp"
#include "slimcv/parallel_scan.hpp"
#include "slimcv/piecewise_affine.hpp"
#include "slimcv/runtime.hpp"
#include "slimcv/spatial_geometry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const char* msg) {
    if (!cond) {
        throw std::runtime_error(std::string("Assertion failed: ") + msg);
    }
}

std::ptrdiff_t map_border(std::ptrdiff_t x, std::size_t n, slimcv::MorphologyMode mode) {
    const auto sn = static_cast<std::ptrdiff_t>(n);
    if (x >= 0 && x < sn) return x;
    if (mode == slimcv::MorphologyMode::constant ||
        mode == slimcv::MorphologyMode::maximum ||
        mode == slimcv::MorphologyMode::minimum ||
        mode == slimcv::MorphologyMode::ignore) {
        return -1;
    }
    if (mode == slimcv::MorphologyMode::nearest) {
        return std::clamp(x, std::ptrdiff_t{0}, sn - 1);
    }
    if (mode == slimcv::MorphologyMode::wrap) {
        x %= sn;
        return x < 0 ? x + sn : x;
    }
    if (n == 1) return 0;
    const auto period = (mode == slimcv::MorphologyMode::reflect) ? 2 * sn : 2 * (sn - 1);
    x %= period;
    if (x < 0) x += period;
    if (x < sn) return x;
    return (mode == slimcv::MorphologyMode::reflect) ? (period - 1 - x) : (period - x);
}

void test_chord_morphology() {
    std::mt19937 rng(42);
    const std::size_t H = 37, W = 43;
    std::vector<double> img(H * W);
    for (double& v : img) {
        v = std::uniform_real_distribution<double>(-50.0, 50.0)(rng);
    }

    // Ring + diagonal + disconnected structuring element (even shape 8x10)
    const std::size_t FH = 8, FW = 10;
    std::vector<std::uint8_t> fp(FH * FW, 0);
    for (std::size_t r = 0; r < FH; ++r) {
        for (std::size_t c = 0; c < FW; ++c) {
            const double dy = double(r) - 3.5;
            const double dx = double(c) - 4.5;
            const double d2 = dy * dy + dx * dx;
            if ((d2 >= 4.0 && d2 <= 16.0) || r == c) {
                fp[r * FW + c] = 1;
            }
        }
    }

    // Build MorphologyFootprint for exact parity check against slimcv::morphology_into
    slimcv::MorphologyFootprint mfp;
    for (std::size_t r = 0; r < FH; ++r) {
        for (std::size_t c = 0; c < FW; ++c) {
            if (fp[r * FW + c]) {
                mfp.offsets.push_back(static_cast<std::ptrdiff_t>(r) - static_cast<std::ptrdiff_t>((FH - 1) / 2));
                mfp.offsets.push_back(static_cast<std::ptrdiff_t>(c) - static_cast<std::ptrdiff_t>((FW - 1) / 2));
            }
        }
    }

    const slimcv::MorphologyMode modes[] = {
        slimcv::MorphologyMode::reflect,
        slimcv::MorphologyMode::constant,
        slimcv::MorphologyMode::nearest,
        slimcv::MorphologyMode::mirror,
        slimcv::MorphologyMode::wrap,
        slimcv::MorphologyMode::maximum,
        slimcv::MorphologyMode::minimum,
        slimcv::MorphologyMode::ignore,
    };

    for (auto mode : modes) {
        for (bool erode : {true, false}) {
            std::vector<double> got(H * W, 0.0);
            std::vector<double> ref(H * W, 0.0);
            slimcv::chord_morphology_into(
                img.data(), got.data(), slimcv::PixelType::float64,
                {H, W}, fp.data(), {FH, FW}, erode, mode, 12.5);
            slimcv::morphology_into(
                img.data(), ref.data(), slimcv::PixelType::float64, slimcv::PixelType::float64,
                {H, W}, {mfp},
                erode ? slimcv::MorphologyOp::erosion : slimcv::MorphologyOp::dilation,
                mode, 12.5);
            for (std::size_t i = 0; i < H * W; ++i) {
                require(got[i] == ref[i], "chord_morphology_into f64 parity mismatch");
            }
        }
    }

    // Test uint8 + overlapping buffer + large 55x55 disk (no size cap)
    std::vector<std::uint8_t> u8_img(80 * 90);
    for (std::size_t i = 0; i < u8_img.size(); ++i) {
        u8_img[i] = static_cast<std::uint8_t>((i * 73 + 19) % 256);
    }
    const std::size_t D = 55;
    std::vector<std::uint8_t> disk(D * D, 0);
    for (std::size_t r = 0; r < D; ++r) {
        for (std::size_t c = 0; c < D; ++c) {
            const double dr = double(r) - 27.0;
            const double dc = double(c) - 27.0;
            if (dr * dr + dc * dc <= 27.0 * 27.0) {
                disk[r * D + c] = 1;
            }
        }
    }
    std::vector<std::uint8_t> u8_got = u8_img;
    slimcv::chord_morphology_into(
        u8_got.data(), u8_got.data(), slimcv::PixelType::uint8,
        {80, 90}, disk.data(), {D, D}, false, slimcv::MorphologyMode::reflect, 0.0);
    std::vector<std::uint8_t> u8_sep(80 * 90);
    slimcv::chord_morphology_into(
        u8_img.data(), u8_sep.data(), slimcv::PixelType::uint8,
        {80, 90}, disk.data(), {D, D}, false, slimcv::MorphologyMode::reflect, 0.0);
    require(u8_got == u8_sep, "chord_morphology_into in-place overlap mismatch");
}

void test_hit_or_miss() {
    // 5x5 image with an isolated 1 at (3, 3) and a 2x2 block at (0..1, 0..1)
    std::vector<std::uint8_t> img(25, 0);
    img[0 * 5 + 0] = 1; img[0 * 5 + 1] = 1;
    img[1 * 5 + 0] = 1; img[1 * 5 + 1] = 1;
    img[3 * 5 + 3] = 1;

    // Isolated 1 detector: s1 = cross center, s2 = None (~s1)
    std::vector<std::uint8_t> s1 = {
        0, 0, 0,
        0, 1, 0,
        0, 0, 0
    };
    std::vector<std::uint8_t> out(25, 0);
    slimcv::hit_or_miss_into(img.data(), out.data(), {5, 5}, s1.data(), {3, 3});
    for (std::size_t r = 0; r < 5; ++r) {
        for (std::size_t c = 0; c < 5; ++c) {
            const bool expected = (r == 3 && c == 3);
            require((out[r * 5 + c] != 0) == expected, "hit_or_miss isolated pixel mismatch");
        }
    }

    // Corner detector with explicit s1 and s2
    std::vector<std::uint8_t> s1_blk = {1, 1, 1, 1};
    std::vector<std::uint8_t> s2_empty(4, 0);
    slimcv::hit_or_miss_into(img.data(), out.data(), {5, 5}, s1_blk.data(), {2, 2}, s2_empty.data(), {2, 2});
    // Binary origin for 2x2 is (1, 1), so offsets (-1,-1),(-1,0),(0,-1),(0,0) -> hits at (1,1)
    for (std::size_t r = 0; r < 5; ++r) {
        for (std::size_t c = 0; c < 5; ++c) {
            const bool expected = (r == 1 && c == 1);
            require((out[r * 5 + c] != 0) == expected, "hit_or_miss 2x2 block mismatch");
        }
    }
}

void test_nonflat_morphology() {
    const std::size_t H = 12, W = 14;
    std::mt19937 rng(123);
    std::vector<double> f(H * W), g(H * W);
    for (std::size_t i = 0; i < H * W; ++i) {
        f[i] = std::uniform_real_distribution<double>(-10.0, 10.0)(rng);
        g[i] = std::uniform_real_distribution<double>(-10.0, 10.0)(rng);
    }

    const double inf = std::numeric_limits<double>::infinity();
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> se = {
        -inf, 1.5,  qnan,
         2.0, 3.0, -inf,
        qnan, -1.0, 0.5
    };

    // Brute-force verification for both erosion and dilation
    for (bool erode : {true, false}) {
        std::vector<double> got(H * W);
        slimcv::nonflat_morphology_into(
            f.data(), got.data(), slimcv::PixelType::float64,
            {H, W}, se.data(), {3, 3}, erode, slimcv::MorphologyMode::reflect, 0.0);

        for (std::size_t r = 0; r < H; ++r) {
            for (std::size_t c = 0; c < W; ++c) {
                double best = erode ? inf : -inf;
                for (std::size_t sr = 0; sr < 3; ++sr) {
                    for (std::size_t sc = 0; sc < 3; ++sc) {
                        const double w = se[sr * 3 + sc];
                        if (std::isnan(w) || w == -inf) continue;
                        const std::ptrdiff_t dr = static_cast<std::ptrdiff_t>(sr) - 1;
                        const std::ptrdiff_t dc = static_cast<std::ptrdiff_t>(sc) - 1;
                        const auto rr = map_border(static_cast<std::ptrdiff_t>(r) + (erode ? dr : -dr), H, slimcv::MorphologyMode::reflect);
                        const auto cc = map_border(static_cast<std::ptrdiff_t>(c) + (erode ? dc : -dc), W, slimcv::MorphologyMode::reflect);
                        const double val = f[static_cast<std::size_t>(rr) * W + static_cast<std::size_t>(cc)];
                        const double cand = erode ? (val - w) : (val + w);
                        best = erode ? std::min(best, cand) : std::max(best, cand);
                    }
                }
                require(std::abs(got[r * W + c] - best) < 1e-12, "nonflat brute-force mismatch");
            }
        }
    }

    // Verify morphological adjunction on constant (zero-padded) / wrap mode:
    // (f (+) b) <= g  <==>  f <= (g (-) b)
    std::vector<double> dil_f(H * W), ero_g(H * W);
    slimcv::nonflat_morphology_into(f.data(), dil_f.data(), slimcv::PixelType::float64, {H, W}, se.data(), {3, 3}, false, slimcv::MorphologyMode::wrap, 0.0);
    slimcv::nonflat_morphology_into(g.data(), ero_g.data(), slimcv::PixelType::float64, {H, W}, se.data(), {3, 3}, true, slimcv::MorphologyMode::wrap, 0.0);
    bool lhs = true;
    for (std::size_t i = 0; i < H * W; ++i) {
        if (dil_f[i] > g[i] + 1e-12) { lhs = false; break; }
    }
    bool rhs = true;
    for (std::size_t i = 0; i < H * W; ++i) {
        if (f[i] > ero_g[i] + 1e-12) { rhs = false; break; }
    }
    require(lhs == rhs, "nonflat morphological adjunction failed");
}

void test_predicates_and_geometry() {
    using namespace slimcv::spatial;

    // 1. Shewchuk exact predicates torture test
    {
        const double a[2]{1e8, 1e8};
        const double b[2]{1e8 + 1.0, 1e8 + 1.0};
        const double c[2]{1e8 + 2.0, 1e8 + 2.0};
        require(orient2d(a, b, c) == 0.0, "exact collinear orient2d must be 0");

        const double c_up[2]{1e8 + 2.0, 1e8 + 2.0 + 1e-7};
        require(orient2d(a, b, c_up) > 0.0, "perturbed orient2d must be > 0");

        const double origin[2]{0.0, 0.0};
        constexpr double tiny = std::numeric_limits<double>::denorm_min();
        constexpr double huge = std::numeric_limits<double>::max();
        for (double side : {tiny, 1e-200, 1e200, huge}) {
            const double x[2]{side, 0.0}, y[2]{0.0, side};
            const double ccw = orient2d(origin, x, y);
            require(std::isfinite(ccw) && ccw > 0.0, "extreme axis triangle lost positive sign");
            require(orient2d(origin, y, x) < 0.0, "extreme axis triangle lost negative sign");
        }
        // The determinant is -scale^2 * 2^-104; both rounded products
        // coincide at ordinary scale and underflow or overflow at the ends.
        for (double scale : {0x1p-600, 1.0, 0x1p600}) {
            const double p[2]{scale * (1.0 + 0x1p-52), scale};
            const double q[2]{scale, scale * (1.0 - 0x1p-52)};
            require(orient2d(p, q, origin) < 0.0, "rounded product cancellation lost orientation");
            require(orient2d(q, p, origin) > 0.0, "reversed cancellation lost orientation");
        }
        // Rounding the coordinate differences alone reverses this sign.
        const double diagonal1[2]{1.0, 1.0}, diagonal2[2]{2.0, 2.0};
        const double translated[2]{-5.0 * 0x1p-54, -3.0 * 0x1p-54};
        require(orient2d(diagonal1, diagonal2, translated) > 0.0,
                "adaptive orient2d must recover the sign lost in rounded differences");
        // Scaling the largest coordinate into range would erase the offset.
        const double low[2]{-huge, -huge}, high[2]{huge, huge}, offset[2]{0.0, tiny};
        require(orient2d(low, high, origin) == 0.0, "overflowing collinear products must cancel");
        require(orient2d(low, high, offset) == 2.0 * (huge * tiny),
                "mixed-exponent cancellation must retain the subnormal contribution");
        require(orient2d(high, low, offset) < 0.0, "mixed-exponent clockwise sign");

        const double p0[2]{0.0, 0.0}, p1[2]{1.0, 0.0}, p2[2]{0.0, 1.0}, p3[2]{1.0, 1.0};
        require(incircle(p0, p1, p2, p3) == 0.0, "exact cocircular square must give incircle == 0");
        const double p3_in[2]{1.0 - 1e-14, 1.0 - 1e-14};
        require(incircle(p0, p1, p2, p3_in) > 0.0, "perturbed inside square must give incircle > 0");

        const double t0[3]{0.0, 0.0, 0.0};
        const double t1[3]{1e6, 0.0, 0.0};
        const double t2[3]{0.0, 1e6, 0.0};
        const double t3[3]{1e5, 1e5, 0.0};
        require(orient3d(t0, t1, t2, t3) == 0.0, "coplanar orient3d must be 0");
        const double t3_pos[3]{1e5, 1e5, 1e-9};
        require(orient3d(t0, t1, t2, t3_pos) < 0.0, "positive normal side orient3d must be < 0");
    }

    // 2. Delaunay2D on regular 35x35 grid (1225 points > 256)
    {
        const std::size_t G = 35;
        std::vector<double> grid_pts;
        grid_pts.reserve(G * G * 2);
        for (std::size_t r = 0; r < G; ++r) {
            for (std::size_t c = 0; c < G; ++c) {
                grid_pts.push_back(static_cast<double>(c));
                grid_pts.push_back(static_cast<double>(r));
            }
        }
        Delaunay2D del(grid_pts.data(), G * G);
        require(del.num_simplices() == 2 * (G - 1) * (G - 1), "grid Delaunay triangle count mismatch");

        std::vector<double> queries{0.3, 0.7, 17.2, 17.8, -1.0, 5.0, 34.0, 34.0};
        std::vector<std::int64_t> res(4);
        del.find_simplex(queries.data(), 4, res.data());
        require(res[0] >= 0 && res[1] >= 0 && res[2] == -1 && res[3] >= 0, "grid find_simplex mismatch");
    }

    // 3. Delaunay2D on random 400 points: verify CCW, neighbor reciprocity, empty circumcircle, find_simplex
    {
        std::mt19937 rng(777);
        const std::size_t K = 400;
        std::vector<double> pts(2 * K);
        for (double& v : pts) {
            v = std::uniform_real_distribution<double>(-100.0, 100.0)(rng);
        }
        Delaunay2D del(pts.data(), K);
        const auto m = del.num_simplices();
        const auto& simps = del.simplices();
        const auto& nbs = del.neighbors();
        require(m > 0, "random Delaunay must have triangles");

        for (std::size_t t = 0; t < m; ++t) {
            const auto a = simps[3 * t], b = simps[3 * t + 1], c = simps[3 * t + 2];
            require(orient2d(&pts[2 * a], &pts[2 * b], &pts[2 * c]) > 0.0, "Delaunay simplex not CCW");
            for (int k = 0; k < 3; ++k) {
                const auto nb = nbs[3 * t + k];
                if (nb >= 0) {
                    bool reciprocated = false;
                    for (int j = 0; j < 3; ++j) {
                        if (nbs[static_cast<std::size_t>(nb) * 3 + j] == static_cast<std::int64_t>(t)) {
                            reciprocated = true;
                        }
                    }
                    require(reciprocated, "Delaunay neighbor not reciprocal");
                }
            }
            // Empty circumcircle check against subset/all points
            for (std::size_t i = 0; i < K; ++i) {
                if (static_cast<std::int64_t>(i) == a ||
                    static_cast<std::int64_t>(i) == b ||
                    static_cast<std::int64_t>(i) == c) {
                    continue;
                }
                require(incircle(&pts[2 * a], &pts[2 * b], &pts[2 * c], &pts[2 * i]) <= 0.0,
                        "Delaunay empty circumcircle violated");
            }
        }

        // Verify piecewise_affine_fit + piecewise_affine_apply for K = 400 > 256
        std::vector<double> dst(2 * K);
        for (std::size_t i = 0; i < K; ++i) {
            dst[2 * i] = 1.5 * pts[2 * i] + 2.0;
            dst[2 * i + 1] = -0.5 * pts[2 * i + 1] + 3.0;
        }
        slimcv::PiecewiseAffineMesh mesh;
        require(slimcv::piecewise_affine_fit(pts.data(), dst.data(), K, mesh), "piecewise_affine_fit K>256 failed");
        require(mesh.simplices.size() == m, "piecewise_affine_fit K>256 simplex count mismatch");
        std::vector<double> out_pts(2 * K);
        require(slimcv::piecewise_affine_apply(
            mesh.triangles.data(), mesh.matrices.data(), mesh.simplices.size(),
            pts.data(), K, out_pts.data()), "piecewise_affine_apply K>256 failed");
        for (std::size_t i = 0; i < 2 * K; ++i) {
            require(std::abs(out_pts[i] - dst[i]) < 1e-9, "piecewise_affine_apply K>256 accuracy mismatch");
        }
    }

    // 4. Voronoi2D test
    {
        std::vector<double> pts{0.0, 0.0, 2.0, 0.0, 2.0, 2.0, 0.0, 2.0, 1.0, 1.0};
        Voronoi2D vor(pts.data(), 5);
        require(vor.num_vertices() == 4, "Voronoi vertex count mismatch");
        require(vor.regions().size() == 5, "Voronoi regions count mismatch");
        // Center point (1, 1) has bounded region of 4 vertices
        require(vor.regions()[4].size() == 4, "Voronoi interior region size mismatch");
        for (std::int64_t idx : vor.regions()[4]) {
            require(idx >= 0, "Voronoi interior region should be bounded");
        }
    }

    // 5. ConvexHullND 2D & 3D
    {
        std::vector<double> pts2d{0.0, 0.0, 3.0, 0.0, 3.0, 4.0, 0.0, 4.0, 1.5, 2.0, 1.5, 0.0};
        ConvexHullND h2(pts2d.data(), 6, 2);
        require(h2.vertices().size() == 4, "2D ConvexHull vertex count mismatch");
        require(std::abs(h2.volume() - 12.0) < 1e-12, "2D ConvexHull area mismatch");
        require(std::abs(h2.area() - 14.0) < 1e-12, "2D ConvexHull perimeter mismatch");

        // Cube + interior point
        std::vector<double> cube{
            0,0,0, 2,0,0, 2,2,0, 0,2,0,
            0,0,2, 2,0,2, 2,2,2, 0,2,2,
            1,1,1, 0.5,0.5,0.5, 1,1,0
        };
        ConvexHullND h3(cube.data(), 11, 3);
        require(h3.vertices().size() == 8, "3D cube hull vertex count mismatch");
        require(h3.num_simplices() == 12, "3D cube hull face count mismatch");
        require(std::abs(h3.volume() - 8.0) < 1e-12, "3D cube volume mismatch");
        require(std::abs(h3.area() - 24.0) < 1e-12, "3D cube surface area mismatch");

        // Random 3D cloud of 300 points: verify all points inside/on every hull face
        std::mt19937 rng(999);
        const std::size_t N3 = 300;
        std::vector<double> cloud(3 * N3);
        for (double& v : cloud) {
            v = std::uniform_real_distribution<double>(-10.0, 10.0)(rng);
        }
        ConvexHullND hcloud(cloud.data(), N3, 3);
        const auto nf = hcloud.num_simplices();
        const auto& fs = hcloud.simplices();
        for (std::size_t f = 0; f < nf; ++f) {
            const double* p0 = &cloud[3 * fs[3 * f]];
            const double* p1 = &cloud[3 * fs[3 * f + 1]];
            const double* p2 = &cloud[3 * fs[3 * f + 2]];
            for (std::size_t i = 0; i < N3; ++i) {
                require(orient3d(p0, p1, p2, &cloud[3 * i]) >= 0.0,
                        "3D Quickhull face has outside point");
            }
        }
    }
}

void test_tilted_and_histogram() {
    const std::size_t H = 13, W = 17;
    std::mt19937 rng(555);
    std::vector<double> img(H * W);
    for (double& v : img) {
        v = static_cast<double>(std::uniform_int_distribution<int>(0, 255)(rng));
    }
    std::vector<double> tilted((H + 1) * (W + 2), 0.0);
    slimcv::tilted_integral_image_into(img.data(), tilted.data(), slimcv::PixelType::float64, H, W);

    // Verify all rotated rects (r0, c0, w, h)
    for (std::size_t r0 = 0; r0 < H; ++r0) {
        for (std::size_t c0 = 0; c0 < W; ++c0) {
            for (std::size_t w = 1; w <= 5; ++w) {
                for (std::size_t h = 1; h <= 5; ++h) {
                    if (r0 + w + h <= H && c0 + w <= W && static_cast<std::ptrdiff_t>(c0) + 1 >= static_cast<std::ptrdiff_t>(h)) {
                        const std::size_t stride = W + 2;
                        const double got =
                            tilted[(r0 + w + h) * stride + (c0 + 1 + w - h)] -
                            tilted[(r0 + w) * stride + (c0 + 1 + w)] -
                            tilted[(r0 + h) * stride + (c0 + 1 - h)] +
                            tilted[r0 * stride + (c0 + 1)];
                        double bf = 0.0;
                        for (std::size_t rp = 0; rp < H; ++rp) {
                            for (std::size_t cp = 0; cp < W; ++cp) {
                                const auto u = static_cast<std::ptrdiff_t>(rp) - static_cast<std::ptrdiff_t>(r0)
                                             + static_cast<std::ptrdiff_t>(cp) - static_cast<std::ptrdiff_t>(c0);
                                const auto v = static_cast<std::ptrdiff_t>(rp) - static_cast<std::ptrdiff_t>(r0)
                                             - (static_cast<std::ptrdiff_t>(cp) - static_cast<std::ptrdiff_t>(c0));
                                if (u >= 0 && u < static_cast<std::ptrdiff_t>(2 * w) &&
                                    v >= 0 && v < static_cast<std::ptrdiff_t>(2 * h)) {
                                    bf += img[rp * W + cp];
                                }
                            }
                        }
                        require(std::abs(got - bf) < 1e-9, "tilted_integral_image O(1) rect mismatch");
                    }
                }
            }
        }
    }

    // ND histogram + backprojection
    const std::size_t N = 1000;
    std::vector<std::uint8_t> rgb(N * 3);
    for (std::size_t i = 0; i < N * 3; ++i) {
        rgb[i] = static_cast<std::uint8_t>((i * 37 + 11) % 256);
    }
    const std::vector<std::pair<double, double>> ranges{{0.0, 256.0}, {0.0, 256.0}, {0.0, 256.0}};
    const auto hres = slimcv::histogram_nd_typed(
        rgb.data(), slimcv::PixelType::uint8, N, 3, {8, 8, 8}, &ranges, nullptr, false);
    double sum = 0.0;
    for (double v : hres.hist) sum += v;
    require(std::abs(sum - static_cast<double>(N)) < 1e-12, "histogram_nd count sum mismatch");

    const auto hdens = slimcv::histogram_nd_typed(
        rgb.data(), slimcv::PixelType::uint8, N, 3, {8, 8, 8}, &ranges, nullptr, true);
    const double bin_vol = 32.0 * 32.0 * 32.0;
    double integral = 0.0;
    for (double v : hdens.hist) integral += v * bin_vol;
    require(std::abs(integral - 1.0) < 1e-12, "histogram_nd density integral mismatch");

    std::vector<double> bp(N, 0.0);
    slimcv::backproject_histogram_typed(
        rgb.data(), slimcv::PixelType::uint8, N, 3,
        hres.hist.data(), {8, 8, 8}, &ranges, 2.0, bp.data());
    for (std::size_t i = 0; i < N; ++i) {
        require(bp[i] >= 2.0, "backproject_histogram value must be >= scale for in-range sample");
    }
}

} // namespace

int main() {
    try {
        test_chord_morphology();
        test_hit_or_miss();
        test_nonflat_morphology();
        test_predicates_and_geometry();
        test_tilted_and_histogram();
        std::cout << "All test_geom_morph_native checks passed!\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAILED: " << e.what() << "\n";
        return 1;
    }
}
