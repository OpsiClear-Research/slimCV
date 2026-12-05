#include "wasm_ndarray.hpp"
#include "slimcv/bezier_curve.hpp"
#include "slimcv/circle_perimeter.hpp"
#include "slimcv/circle_perimeter_aa.hpp"
#include "slimcv/draw_coordinates.hpp"
#include "slimcv/draw_ellipse_perimeter.hpp"
#include "slimcv/draw_ellipsoid.hpp"
#include "slimcv/draw_polygon.hpp"
#include "slimcv/draw_set_color.hpp"
#include "slimcv/ellipsoid_stats.hpp"
#include "slimcv/image.hpp"
#include "slimcv/line_aa.hpp"
#include "slimcv/line_nd.hpp"
#include "slimcv/polygon_perimeter.hpp"
#include "slimcv/random_shapes.hpp"
#include "slimcv/rectangle_perimeter.hpp"
#include "polygon.hpp"
#include <emscripten/bind.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace slimcv::wasm::draw {

using WasmIntP = std::conditional_t<sizeof(std::intptr_t) == 4, std::int32_t, std::int64_t>;
static_assert(sizeof(WasmIntP) == sizeof(std::intptr_t));

inline std::intptr_t to_intptr(double v) {
    if (!std::isfinite(v) ||
        v < static_cast<double>(std::numeric_limits<std::intptr_t>::min()) ||
        v > static_cast<double>(std::numeric_limits<std::intptr_t>::max())) {
        throw std::invalid_argument("Coordinate value overflows intptr_t");
    }
    return static_cast<std::intptr_t>(v);
}

inline std::int64_t to_int64(double v) {
    if (!std::isfinite(v) || v < -9007199254740992.0 || v > 9007199254740992.0) {
        throw std::invalid_argument("Coordinate value overflows safe integer range");
    }
    return static_cast<std::int64_t>(v);
}

inline WasmArray make_intp_array(const std::vector<std::intptr_t>& v, std::vector<std::size_t> shape) {
    WasmArray arr = WasmArray::create<WasmIntP>(std::move(shape));
    if (!v.empty()) {
        std::memcpy(arr.bytes.data(), v.data(), v.size() * sizeof(std::intptr_t));
    }
    return arr;
}

inline WasmArray make_intp_from_i64(const std::vector<std::int64_t>& v, std::vector<std::size_t> shape) {
    WasmArray arr = WasmArray::create<WasmIntP>(std::move(shape));
    auto* dst = arr.mut_ptr<WasmIntP>();
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (v[i] < static_cast<std::int64_t>(std::numeric_limits<std::intptr_t>::min()) ||
            v[i] > static_cast<std::int64_t>(std::numeric_limits<std::intptr_t>::max())) {
            throw std::overflow_error("Coordinate value overflows intptr_t");
        }
        dst[i] = static_cast<WasmIntP>(v[i]);
    }
    return arr;
}

// 64-bit coordinate Bezier & Ellipse Perimeter builder matching src/bezier_curve.cpp
// and src/draw_ellipse_perimeter.cpp for wasm32 where sizeof(intptr_t) == 4.
struct Bezier64Builder {
    bool clipped = false;
    double height = 0.0;
    double width = 0.0;
    std::vector<std::int64_t> rows;
    std::vector<std::int64_t> columns;
    std::size_t visited = 0;

    static constexpr std::int64_t coord_limit = std::int64_t(1) << 21;
    static constexpr std::size_t point_limit = 1000000;

    static bool cast_coord(double value, std::int64_t& out) {
        if (!std::isfinite(value) || value < -static_cast<double>(coord_limit) ||
            value > static_cast<double>(coord_limit)) {
            return false;
        }
        out = static_cast<std::int64_t>(value);
        return true;
    }

    bool emit(std::int64_t r, std::int64_t c) {
        if (++visited > point_limit || r < -coord_limit || r > coord_limit ||
            c < -coord_limit || c > coord_limit) {
            return false;
        }
        if (!clipped || (r >= 0 && c >= 0 && static_cast<double>(r) < height && static_cast<double>(c) < width)) {
            rows.push_back(r);
            columns.push_back(c);
        }
        return true;
    }

    bool line(std::int64_t r0, std::int64_t c0, std::int64_t r2, std::int64_t c2) {
        const std::int64_t dr = std::abs(r2 - r0);
        const std::int64_t dc = std::abs(c2 - c0);
        const std::size_t count = static_cast<std::size_t>(std::max(dr, dc)) + 1;
        if (count > point_limit - visited) return false;
        std::vector<std::intptr_t> lr(count), lc(count);
        slimcv::detail::draw_line_into(
            static_cast<std::intptr_t>(r0), static_cast<std::intptr_t>(c0),
            static_cast<std::intptr_t>(r2), static_cast<std::intptr_t>(c2),
            {lr.data(), lc.data(), 1, 1}, 1);
        visited += count;
        for (std::size_t i = 0; i < count; ++i) {
            const std::int64_t r = static_cast<std::int64_t>(lr[i]);
            const std::int64_t c = static_cast<std::int64_t>(lc[i]);
            if (!clipped || (r >= 0 && c >= 0 && static_cast<double>(r) < height && static_cast<double>(c) < width)) {
                rows.push_back(r);
                columns.push_back(c);
            }
        }
        return true;
    }

    bool segment(std::int64_t r0, std::int64_t c0, std::int64_t r1, std::int64_t c1,
                 std::int64_t r2, std::int64_t c2, double weight) {
        double sc = static_cast<double>(c2 - c1);
        double sr = static_cast<double>(r2 - r1);
        double d2c = static_cast<double>(c0 - c2);
        double d2r = static_cast<double>(r0 - r2);
        double d1c = static_cast<double>(c0 - c1);
        double d1r = static_cast<double>(r0 - r1);
        double rc = d1c * sr + d1r * sc;
        double cur = d1c * sr - d1r * sc;
        if (cur != 0 && weight > 0) {
            if (sc * sc + sr * sr > d1c * d1c + d1r * d1r) {
                c2 = c0;
                c0 -= static_cast<std::int64_t>(d2c);
                r2 = r0;
                r0 -= static_cast<std::int64_t>(d2r);
                cur = -cur;
            }
            d1c = 2.0 * (4.0 * weight * sc * d1c + d2c * d2c);
            d1r = 2.0 * (4.0 * weight * sr * d1r + d2r * d2r);
            sc = c0 < c2 ? 1.0 : -1.0;
            sr = r0 < r2 ? 1.0 : -1.0;
            rc = -2.0 * sc * sr * (2.0 * weight * rc + d2c * d2r);
            if (cur * sc * sr < 0) {
                d1c = -d1c;
                d1r = -d1r;
                rc = -rc;
                cur = -cur;
            }
            d2c = 4.0 * weight * static_cast<double>(c1 - c0) * sr * cur + d1c / 2.0 + rc;
            d2r = 4.0 * weight * static_cast<double>(r0 - r1) * sc * cur + d1r / 2.0 + rc;
            if (weight < 0.5 && (d2r > rc || d2c < rc)) {
                cur = (weight + 1.0) / 2.0;
                weight = std::sqrt(weight);
                rc = 1.0 / (weight + 1.0);
                sc = std::floor((static_cast<double>(c0) + 2.0 * weight * static_cast<double>(c1) + static_cast<double>(c2)) * rc * 0.5 + 0.5);
                sr = std::floor((static_cast<double>(r0) + 2.0 * weight * static_cast<double>(r1) + static_cast<double>(r2)) * rc * 0.5 + 0.5);
                d2c = std::floor((weight * static_cast<double>(c1) + static_cast<double>(c0)) * rc + 0.5);
                d2r = std::floor((static_cast<double>(r1) * weight + static_cast<double>(r0)) * rc + 0.5);
                std::int64_t mr, mc, cr, cc;
                if (!cast_coord(sr, mr) || !cast_coord(sc, mc) || !cast_coord(d2r, cr) || !cast_coord(d2c, cc)) {
                    return false;
                }
                return segment(r0, c0, cr, cc, mr, mc, cur);
            }
            double err = d2c + d2r - rc;
            while (d2r <= rc && d2c >= rc) {
                if (!emit(r0, c0)) return false;
                if (c0 == c2 && r0 == r2) return true;
                const bool test1 = 2.0 * err > d2r;
                const bool test2 = 2.0 * (err + d1r) < -d2r;
                const auto old_r = r0;
                const auto old_c = c0;
                if (2.0 * err < d2c || test2) {
                    r0 += static_cast<std::int64_t>(sr);
                    d2r += rc;
                    d2c += d1c;
                    err += d2c;
                }
                if (2.0 * err > d2c || test1) {
                    c0 += static_cast<std::int64_t>(sc);
                    d2c += rc;
                    d2r += d1r;
                    err += d2r;
                }
                if (r0 == old_r && c0 == old_c) return false;
            }
        }
        return line(r0, c0, r2, c2);
    }

    bool curve(std::int64_t r0, std::int64_t c0, std::int64_t r1, std::int64_t c1,
               std::int64_t r2, std::int64_t c2, double weight) {
        std::int64_t vc = c0 - 2 * c1 + c2;
        std::int64_t vr = r0 - 2 * r1 + r2;
        double dc = static_cast<double>(c0 - c1);
        double dr = static_cast<double>(r0 - r1);
        double ww = 0.0, t = 0.0, q = 0.0;
        if (dc * static_cast<double>(c2 - c1) > 0) {
            if (dr * static_cast<double>(r2 - r1) != 0) {
                if (std::abs(dc * static_cast<double>(vr)) > std::abs(dr * static_cast<double>(vc))) {
                    c0 = c2;
                    c2 = static_cast<std::int64_t>(dc + static_cast<double>(c1));
                    r0 = r2;
                    r2 = static_cast<std::int64_t>(dr + static_cast<double>(r1));
                }
            }
            if (c0 == c2 || weight == 1.0) {
                t = static_cast<double>(c0 - c1) / static_cast<double>(vc);
            } else {
                q = std::sqrt(4.0 * weight * weight * static_cast<double>(c0 - c1) * static_cast<double>(c2 - c1) +
                              static_cast<double>(c2 - c0) * std::floor(static_cast<double>(c2 - c0)));
                if (c1 < c0) q = -q;
                t = (2.0 * weight * static_cast<double>(c0 - c1) - static_cast<double>(c0) + static_cast<double>(c2) + q) /
                    (2.0 * (1.0 - weight) * static_cast<double>(c2 - c0));
            }
            q = 1.0 / (2.0 * t * (1.0 - t) * (weight - 1.0) + 1.0);
            dc = (t * t * (static_cast<double>(c0) - 2.0 * weight * static_cast<double>(c1) + static_cast<double>(c2)) +
                  2.0 * t * (weight * static_cast<double>(c1) - static_cast<double>(c0)) + static_cast<double>(c0)) * q;
            dr = (t * t * (static_cast<double>(r0) - 2.0 * weight * static_cast<double>(r1) + static_cast<double>(r2)) +
                  2.0 * t * (weight * static_cast<double>(r1) - static_cast<double>(r0)) + static_cast<double>(r0)) * q;
            ww = t * (weight - 1.0) + 1.0;
            ww *= ww * q;
            weight = ((1.0 - t) * (weight - 1.0) + 1.0) * std::sqrt(q);
            if (!cast_coord(dc + 0.5, vc) || !cast_coord(dr + 0.5, vr)) return false;
            dr = (dc - static_cast<double>(c0)) * static_cast<double>(r1 - r0) / static_cast<double>(c1 - c0) + static_cast<double>(r0);
            std::int64_t control = 0;
            if (!cast_coord(dr + 0.5, control)) return false;
            if (!segment(r0, c0, control, vc, vr, vc, ww)) return false;
            dr = (dc - static_cast<double>(c2)) * static_cast<double>(r1 - r2) / static_cast<double>(c1 - c2) + static_cast<double>(r2);
            if (!cast_coord(dr + 0.5, r1)) return false;
            c0 = c1 = vc;
            r0 = vr;
        }
        if (static_cast<double>(r0 - r1) * std::floor(static_cast<double>(r2 - r1)) > 0) {
            if (r0 == r2 || weight == 1.0) {
                t = static_cast<double>(r0 - r1) / (static_cast<double>(r0) - 2.0 * static_cast<double>(r1) + static_cast<double>(r2));
            } else {
                q = std::sqrt(4.0 * weight * weight * static_cast<double>(r0 - r1) * static_cast<double>(r2 - r1) +
                              static_cast<double>(r2 - r0) * std::floor(static_cast<double>(r2 - r0)));
                if (r1 < r0) q = -q;
                t = (2.0 * weight * static_cast<double>(r0 - r1) - static_cast<double>(r0) + static_cast<double>(r2) + q) /
                    (2.0 * (1.0 - weight) * static_cast<double>(r2 - r0));
            }
            q = 1.0 / (2.0 * t * (1.0 - t) * (weight - 1.0) + 1.0);
            dc = (t * t * (static_cast<double>(c0) - 2.0 * weight * static_cast<double>(c1) + static_cast<double>(c2)) +
                  2.0 * t * (weight * static_cast<double>(c1) - static_cast<double>(c0)) + static_cast<double>(c0)) * q;
            dr = (t * t * (static_cast<double>(r0) - 2.0 * weight * static_cast<double>(r1) + static_cast<double>(r2)) +
                  2.0 * t * (weight * static_cast<double>(r1) - static_cast<double>(r0)) + static_cast<double>(r0)) * q;
            ww = t * (weight - 1.0) + 1.0;
            ww *= ww * q;
            weight = ((1.0 - t) * (weight - 1.0) + 1.0) * std::sqrt(q);
            if (!cast_coord(dc + 0.5, vc) || !cast_coord(dr + 0.5, vr)) return false;
            dc = static_cast<double>(c1 - c0) * (dr - static_cast<double>(r0)) / static_cast<double>(r1 - r0) + static_cast<double>(c0);
            std::int64_t control = 0;
            if (!cast_coord(dc + 0.5, control)) return false;
            if (!segment(r0, c0, vr, control, vr, vc, ww)) return false;
            dc = static_cast<double>(c1 - c2) * (dr - static_cast<double>(r2)) / static_cast<double>(r1 - r2) + static_cast<double>(c2);
            if (!cast_coord(dc + 0.5, c1)) return false;
            c0 = vc;
            r0 = r1 = vr;
        }
        return segment(r0, c0, r1, c1, r2, c2, weight * weight);
    }
};

std::vector<WasmArray> draw_line(double r0_d, double c0_d, double r1_d, double c1_d) {
    const auto r0 = to_intptr(r0_d);
    const auto c0 = to_intptr(c0_d);
    const auto r1 = to_intptr(r1_d);
    const auto c1 = to_intptr(c1_d);
    const auto dr = r1 >= r0 ? static_cast<std::size_t>(r1 - r0) : static_cast<std::size_t>(r0 - r1);
    const auto dc = c1 >= c0 ? static_cast<std::size_t>(c1 - c0) : static_cast<std::size_t>(c0 - c1);
    const auto limit = static_cast<std::size_t>(std::numeric_limits<std::intptr_t>::max()) / 2;
    if (dr > limit || dc > limit) {
        throw std::invalid_argument("line endpoint difference exceeds safe intptr range");
    }
    const std::size_t count = std::max(dr, dc) + 1;
    std::vector<std::intptr_t> rows(count), cols(count);
    const int workers = slimcv::get_num_threads();
    slimcv::detail::draw_line_into(r0, c0, r1, c1, {rows.data(), cols.data(), 1, 1}, workers);
    std::vector<WasmArray> out;
    out.reserve(2);
    out.push_back(make_intp_array(rows, {count}));
    out.push_back(make_intp_array(cols, {count}));
    return out;
}

std::vector<WasmArray> draw_line_aa(double r0_d, double c0_d, double r1_d, double c1_d) {
    const auto r0 = to_intptr(r0_d);
    const auto c0 = to_intptr(c0_d);
    const auto r1 = to_intptr(r1_d);
    const auto c1 = to_intptr(c1_d);
    const int workers = slimcv::get_num_threads();
    slimcv::detail::DrawLineAAGeometry geom{};
    if (!slimcv::detail::draw_line_aa_prepare(r0, c0, r1, c1, geom)) {
        throw std::invalid_argument("line_aa geometry exceeds safe int32 coordinate/squared-distance domain");
    }
    const std::size_t count = slimcv::detail::draw_line_aa_count(geom, workers);
    std::vector<std::intptr_t> rows(count), cols(count);
    WasmArray weights = WasmArray::create<double>({count});
    slimcv::detail::draw_line_aa_into(geom, {rows.data(), cols.data(), 1, 1},
                                         weights.mut_ptr<double>(), 1, workers);
    std::vector<WasmArray> out;
    out.reserve(3);
    out.push_back(make_intp_array(rows, {count}));
    out.push_back(make_intp_array(cols, {count}));
    out.push_back(std::move(weights));
    return out;
}

std::vector<WasmArray> draw_circle_perimeter(double r_d, double c_d, double radius_d, int method,
                                             bool clipped, double height_d, double width_d) {
    if (method != 0 && method != 1) {
        throw std::invalid_argument("Wrong method: expected 'bresenham' or 'andres'");
    }
    slimcv::detail::CirclePerimeterRequest req{};
    req.row = to_intptr(r_d);
    req.column = to_intptr(c_d);
    req.radius = to_intptr(radius_d);
    req.method = method == 1 ? slimcv::detail::CirclePerimeterMethod::andres
                             : slimcv::detail::CirclePerimeterMethod::bresenham;
    req.clipped = clipped;
    if (clipped) {
        req.height = to_intptr(height_d);
        req.width = to_intptr(width_d);
    }
    slimcv::detail::CirclePerimeter prepared{};
    if (!slimcv::detail::prepare_circle_perimeter(req, prepared)) {
        throw std::invalid_argument("circle_perimeter parameters exceed safe domain");
    }
    const int workers = slimcv::get_num_threads();
    const std::size_t count = slimcv::detail::circle_perimeter_count(prepared, workers);
    std::vector<std::intptr_t> rows(count), cols(count);
    slimcv::detail::circle_perimeter_fill(prepared, {rows.data(), cols.data(), 1, 1}, workers);
    std::vector<WasmArray> out;
    out.reserve(2);
    out.push_back(make_intp_array(rows, {count}));
    out.push_back(make_intp_array(cols, {count}));
    return out;
}

std::vector<WasmArray> draw_circle_perimeter_aa(double r_d, double c_d, double radius_d,
                                                bool clipped, double height_d, double width_d) {
    slimcv::detail::CirclePerimeterAARequest req{};
    req.row = to_intptr(r_d);
    req.column = to_intptr(c_d);
    req.radius = to_intptr(radius_d);
    req.clipped = clipped;
    if (clipped) {
        req.height = to_intptr(height_d);
        req.width = to_intptr(width_d);
    }
    slimcv::detail::CirclePerimeterAA prepared{};
    if (!slimcv::detail::prepare_circle_perimeter_aa(req, prepared)) {
        throw std::invalid_argument("circle_perimeter_aa parameters exceed safe domain");
    }
    const int workers = slimcv::get_num_threads();
    const std::size_t count = slimcv::detail::circle_perimeter_aa_count(prepared, workers);
    std::vector<std::intptr_t> rows(count), cols(count);
    WasmArray weights = WasmArray::create<double>({count});
    slimcv::detail::circle_perimeter_aa_fill(prepared, {rows.data(), cols.data(), 1, 1},
                                                weights.mut_ptr<double>(), 1, workers);
    std::vector<WasmArray> out;
    out.reserve(3);
    out.push_back(make_intp_array(rows, {count}));
    out.push_back(make_intp_array(cols, {count}));
    out.push_back(std::move(weights));
    return out;
}

std::vector<WasmArray> draw_bezier_curve(double r0_d, double c0_d, double r1_d, double c1_d,
                                         double r2_d, double c2_d, double weight,
                                         bool clipped, double height, double width) {
    const auto r0 = to_int64(r0_d);
    const auto c0 = to_int64(c0_d);
    const auto r1 = to_int64(r1_d);
    const auto c1 = to_int64(c1_d);
    const auto r2 = to_int64(r2_d);
    const auto c2 = to_int64(c2_d);
    const int workers = slimcv::get_num_threads();

    if constexpr (sizeof(std::intptr_t) == 8) {
        slimcv::detail::BezierCurveRequest req{
            static_cast<std::intptr_t>(r0), static_cast<std::intptr_t>(c0),
            static_cast<std::intptr_t>(r1), static_cast<std::intptr_t>(c1),
            static_cast<std::intptr_t>(r2), static_cast<std::intptr_t>(c2),
            weight, clipped, height, width};
        slimcv::detail::BezierCurve p{};
        if (slimcv::detail::prepare_bezier_curve(req, p)) {
            const std::size_t count = slimcv::detail::bezier_curve_count(p);
            std::vector<std::intptr_t> rows(count), cols(count);
            slimcv::detail::bezier_curve_fill(p, {rows.data(), cols.data(), 1, 1}, workers);
            std::vector<WasmArray> out;
            out.reserve(2);
            out.push_back(make_intp_array(rows, {count}));
            out.push_back(make_intp_array(cols, {count}));
            return out;
        }
    }

    constexpr std::int64_t limit20 = std::int64_t(1) << 20;
    for (auto v : {r0, c0, r1, c1, r2, c2}) {
        if (v < -limit20 || v > limit20) {
            throw std::invalid_argument("bezier_curve coordinates outside [-2^20, 2^20]");
        }
    }
    if (!std::isfinite(weight) || weight < 0.0 || weight > 16.0) {
        throw std::invalid_argument("bezier_curve weight must be finite and in [0, 16]");
    }
    if (clipped && (!std::isfinite(height) || !std::isfinite(width) ||
                    std::abs(height) > 0x1p52 || std::abs(width) > 0x1p52)) {
        throw std::invalid_argument("bezier_curve shape bounds must be finite");
    }
    Bezier64Builder b;
    b.clipped = clipped;
    b.height = height;
    b.width = width;
    if (!b.curve(r0, c0, r1, c1, r2, c2, weight)) {
        throw std::runtime_error("bezier_curve exceeded point or coordinate limits");
    }
    const std::size_t count = b.rows.size();
    std::vector<WasmArray> out;
    out.reserve(2);
    out.push_back(make_intp_from_i64(b.rows, {count}));
    out.push_back(make_intp_from_i64(b.columns, {count}));
    return out;
}

std::vector<WasmArray> draw_ellipse_perimeter(double r_d, double c_d, double rr_d, double cr_d,
                                              double orientation, bool clipped, double height, double width) {
    const auto row = to_int64(r_d);
    const auto col = to_int64(c_d);
    const auto rr = to_int64(rr_d);
    const auto cr = to_int64(cr_d);
    if (rr < 0 || cr < 0) {
        throw std::invalid_argument("ellipse_perimeter radii must be non-negative");
    }
    if (rr == 0 && cr == 0) {
        WasmArray ar = WasmArray::create<WasmIntP>({});
        WasmArray ac = WasmArray::create<WasmIntP>({});
        ar.mut_ptr<WasmIntP>()[0] = static_cast<WasmIntP>(row);
        ac.mut_ptr<WasmIntP>()[0] = static_cast<WasmIntP>(col);
        std::vector<WasmArray> out;
        out.push_back(std::move(ar));
        out.push_back(std::move(ac));
        return out;
    }
    if (!std::isfinite(orientation)) {
        throw std::invalid_argument("ellipse_perimeter orientation must be finite");
    }
    if (clipped && (!std::isfinite(height) || !std::isfinite(width) ||
                    std::abs(height) > 0x1p52 || std::abs(width) > 0x1p52)) {
        throw std::invalid_argument("ellipse_perimeter shape bounds must be finite");
    }

    if constexpr (sizeof(std::intptr_t) == 8) {
        slimcv::detail::EllipsePerimeterRequest req{
            static_cast<std::intptr_t>(row), static_cast<std::intptr_t>(col),
            static_cast<std::intptr_t>(rr), static_cast<std::intptr_t>(cr),
            orientation, clipped, height, width};
        slimcv::detail::EllipsePerimeter prepared{};
        if (slimcv::detail::prepare_ellipse_perimeter(req, prepared)) {
            const std::size_t count = slimcv::detail::ellipse_perimeter_count(prepared);
            std::vector<std::intptr_t> rows(count), cols(count);
            slimcv::detail::ellipse_perimeter_fill(
                prepared, {rows.data(), cols.data(), 1, 1}, slimcv::get_num_threads());
            std::vector<WasmArray> out;
            out.reserve(2);
            out.push_back(make_intp_array(rows, {count}));
            out.push_back(make_intp_array(cols, {count}));
            return out;
        }
    }

    if (rr > 32768 || cr > 32768) {
        throw std::invalid_argument("ellipse_perimeter radii exceed 32768");
    }

    std::vector<std::int64_t> rows, cols;
    const auto emit = [&](std::int64_t r, std::int64_t c) {
        r += row;
        c += col;
        if (!clipped || (r >= 0 && c >= 0 && static_cast<double>(r) < height && static_cast<double>(c) < width)) {
            rows.push_back(r);
            cols.push_back(c);
        }
    };

    const std::int64_t rd = rr * rr;
    const std::int64_t cd = cr * cr;
    if (orientation == 0.0) {
        std::int64_t c = -cr;
        std::int64_t r = 0;
        std::int64_t e2 = rd;
        std::int64_t err = c * (2 * e2 + c) + e2;
        while (c <= 0) {
            emit(r, -c);
            emit(r, c);
            emit(-r, c);
            emit(-r, -c);
            const auto old_r = r;
            const auto old_c = c;
            e2 = 2 * err;
            if (e2 >= (2 * c + 1) * rd) {
                ++c;
                err += (2 * c + 1) * rd;
            }
            if (e2 <= (2 * r + 1) * cd) {
                ++r;
                err += (2 * r + 1) * cd;
            }
            if (r == old_r && c == old_c) break;
        }
        while (r < rr) {
            ++r;
            emit(r, 0);
            emit(-r, 0);
        }
    } else {
        if (rr == 0 || cr == 0) {
            throw std::invalid_argument("ellipse_perimeter rotated single-zero radius is unsupported");
        }
        const double sin_angle = std::sin(orientation);
        double za = static_cast<double>(cd - rd) * sin_angle;
        double ca = std::sqrt(static_cast<double>(cd) - za * sin_angle);
        double ra = std::sqrt(static_cast<double>(rd) + za * sin_angle);
        const double a = ca + 0.5;
        const double b = ra + 0.5;
        za = za * a * b / (ca * ra);
        const std::int64_t ir0 = static_cast<std::int64_t>(static_cast<double>(row) - b);
        const std::int64_t ic0 = static_cast<std::int64_t>(static_cast<double>(col) - a);
        const std::int64_t ir1 = static_cast<std::int64_t>(static_cast<double>(row) + b);
        const std::int64_t ic1 = static_cast<std::int64_t>(static_cast<double>(col) + a);
        ca = static_cast<double>(ic1 - ic0);
        ra = static_cast<double>(ir1 - ir0);
        za = 4.0 * za * std::cos(orientation);
        double w = ca * ra;
        if (w != 0.0) w = (w - za) / (w + w);
        const std::int64_t icd = static_cast<std::int64_t>(std::floor(ca * w + 0.5));
        const std::int64_t ird = static_cast<std::int64_t>(std::floor(ra * w + 0.5));

        Bezier64Builder builder;
        builder.clipped = clipped;
        builder.height = height;
        builder.width = width;
        if (!builder.segment(ir0 + ird, ic0, ir0, ic0, ir0, ic0 + icd, 1.0 - w) ||
            !builder.segment(ir0 + ird, ic0, ir1, ic0, ir1, ic1 - icd, w) ||
            !builder.segment(ir1 - ird, ic1, ir1, ic1, ir1, ic1 - icd, 1.0 - w) ||
            !builder.segment(ir1 - ird, ic1, ir0, ic1, ir0, ic0 + icd, w)) {
            throw std::runtime_error("ellipse_perimeter rotated Bezier segment failed");
        }
        rows = std::move(builder.rows);
        cols = std::move(builder.columns);
    }

    const std::size_t count = rows.size();
    std::vector<WasmArray> out;
    out.reserve(2);
    out.push_back(make_intp_from_i64(rows, {count}));
    out.push_back(make_intp_from_i64(cols, {count}));
    return out;
}

std::vector<WasmArray> draw_ellipse(double r, double c, double r_radius, double c_radius,
                                    bool has_shape, double sh_h, double sh_w, double rotation) {
    constexpr double pi = 3.14159265358979323846;
    double rot = std::fmod(rotation, pi);
    if (rot < 0.0) rot += pi;
    const double sin_alpha = std::sin(rot);
    const double cos_alpha = std::cos(rot);
    const double r_rad_rot = std::abs(r_radius * cos_alpha) + c_radius * sin_alpha;
    const double c_rad_rot = r_radius * sin_alpha + std::abs(c_radius * cos_alpha);

    double ul_r = std::ceil(r - r_rad_rot);
    double ul_c = std::ceil(c - c_rad_rot);
    double lr_r = std::floor(r + r_rad_rot);
    double lr_c = std::floor(c + c_rad_rot);

    if (has_shape) {
        ul_r = std::max(ul_r, 0.0);
        ul_c = std::max(ul_c, 0.0);
        lr_r = std::min(lr_r, sh_h - 1.0);
        lr_c = std::min(lr_c, sh_w - 1.0);
    }

    const double bs_r_d = lr_r - ul_r + 1.0;
    const double bs_c_d = lr_c - ul_c + 1.0;

    if (!(bs_r_d > 0.0 && bs_c_d > 0.0) || !(r_radius > 0.0 && c_radius > 0.0)) {
        std::vector<WasmArray> out;
        out.push_back(WasmArray::create<WasmIntP>({0}));
        out.push_back(WasmArray::create<WasmIntP>({0}));
        return out;
    }

    const std::size_t rows = static_cast<std::size_t>(bs_r_d);
    const std::size_t cols = static_cast<std::size_t>(bs_c_d);
    const std::intptr_t origin_r = to_intptr(ul_r);
    const std::intptr_t origin_c = to_intptr(ul_c);
    const double shifted_r = r - ul_r;
    const double shifted_c = c - ul_c;

    const slimcv::detail::DrawEllipseGrid grid{
        rows, cols, shifted_r, shifted_c, r_radius, c_radius, sin_alpha, cos_alpha, origin_r, origin_c};

    const int workers = slimcv::get_num_threads();
    std::vector<std::uint8_t> mask(rows * cols);
    std::vector<std::size_t> prefix(rows + 1);
    if (slimcv::detail::draw_ellipse_mask_into(grid, mask.data(), prefix.data(), workers)) {
        const std::size_t count = prefix[rows];
        std::vector<std::intptr_t> rr(count), cc(count);
        slimcv::detail::draw_ellipse_emit_into(grid, mask.data(), prefix.data(),
                                                  {rr.data(), cc.data(), 1, 1}, workers);
        std::vector<WasmArray> out;
        out.reserve(2);
        out.push_back(make_intp_array(rr, {count}));
        out.push_back(make_intp_array(cc, {count}));
        return out;
    }

    std::vector<std::intptr_t> rr, cc;
    for (std::size_t ri = 0; ri < rows; ++ri) {
        const double dr = static_cast<double>(ri) - shifted_r;
        for (std::size_t ci = 0; ci < cols; ++ci) {
            const double dc = static_cast<double>(ci) - shifted_c;
            const double a = (dr * cos_alpha + dc * sin_alpha) / r_radius;
            const double b = (dr * sin_alpha - dc * cos_alpha) / c_radius;
            if (a * a + b * b < 1.0) {
                rr.push_back(origin_r + static_cast<std::intptr_t>(ri));
                cc.push_back(origin_c + static_cast<std::intptr_t>(ci));
            }
        }
    }
    const std::size_t count = rr.size();
    std::vector<WasmArray> out;
    out.reserve(2);
    out.push_back(make_intp_array(rr, {count}));
    out.push_back(make_intp_array(cc, {count}));
    return out;
}

std::vector<WasmArray> draw_rectangle(const std::vector<double>& top_left,
                                      const std::vector<double>& bottom_right) {
    if (top_left.size() != bottom_right.size()) {
        throw std::invalid_argument("rectangle top_left and bottom_right must have the same rank");
    }
    const std::size_t rank = top_left.size();
    std::vector<WasmArray> out;
    if (rank == 0) return out;

    std::vector<std::intptr_t> starts(rank), stops(rank);
    std::vector<std::size_t> lengths(rank);
    std::vector<std::size_t> shape(rank);
    std::size_t count = 1;
    for (std::size_t i = 0; i < rank; ++i) {
        starts[i] = to_intptr(top_left[i]);
        stops[i] = to_intptr(bottom_right[i]);
        const std::size_t len = stops[i] <= starts[i]
            ? 0
            : static_cast<std::size_t>(stops[i] - starts[i]);
        lengths[i] = len;
        shape[i] = len;
        if (len == 0) {
            count = 0;
        } else if (count > 0) {
            if (count > std::numeric_limits<std::size_t>::max() / len) {
                throw std::overflow_error("rectangle coordinate count overflows size_t");
            }
            count *= len;
        }
    }
    if (rank >= 2) {
        std::swap(shape[0], shape[1]);
    }
    std::vector<std::vector<std::intptr_t>> bufs(rank, std::vector<std::intptr_t>(count));
    std::vector<std::intptr_t*> ptrs(rank);
    for (std::size_t i = 0; i < rank; ++i) {
        ptrs[i] = bufs[i].data();
    }
    slimcv::detail::draw_rectangle_into(starts.data(), lengths.data(), rank, count,
                                           ptrs.data(), slimcv::get_num_threads());
    out.reserve(rank);
    for (std::size_t i = 0; i < rank; ++i) {
        out.push_back(make_intp_array(bufs[i], shape));
    }
    return out;
}

static bool prepare_polygon_plan(const double* r, const double* c, std::size_t n,
                                 bool has_shape, double sh_h, double sh_w,
                                 slimcv::detail::DrawPolygonPlan& plan,
                                 std::array<std::intptr_t, 2>& first,
                                 std::array<std::intptr_t, 2>& last,
                                 bool& empty_result) {
    empty_result = false;
    if (n == 0) {
        empty_result = true;
        return true;
    }
    double r_min = r[0], r_max = r[0], c_min = c[0], c_max = c[0];
    for (std::size_t i = 1; i < n; ++i) {
        r_min = std::min(r_min, r[i]);
        r_max = std::max(r_max, r[i]);
        c_min = std::min(c_min, c[i]);
        c_max = std::max(c_max, c[i]);
    }
    std::intptr_t minr = to_intptr(std::max(0.0, r_min));
    std::intptr_t maxr = to_intptr(std::ceil(r_max));
    std::intptr_t minc = to_intptr(std::max(0.0, c_min));
    std::intptr_t maxc = to_intptr(std::ceil(c_max));
    if (has_shape) {
        maxr = std::min(to_intptr(sh_h) - 1, maxr);
        maxc = std::min(to_intptr(sh_w) - 1, maxc);
    }
    first = {minr, minc};
    last = {maxr, maxc};
    if (maxr < minr || maxc < minc) {
        empty_result = true;
        return true;
    }
    const slimcv::detail::DrawPolygonVertices verts{r, c, n};
    const slimcv::detail::DrawPolygonScan scan{first, last};
    return slimcv::detail::draw_polygon_prepare(verts, scan, plan, slimcv::get_num_threads());
}

std::vector<WasmArray> draw_polygon(std::uintptr_t r_ptr, int r_dt, const std::vector<double>& r_sh,
                                    std::uintptr_t c_ptr, int c_dt, const std::vector<double>& c_sh,
                                    bool has_shape, double sh_h, double sh_w) {
    auto rv = WasmInputView::from_wasm_heap(r_ptr, r_dt, r_sh);
    auto cv = WasmInputView::from_wasm_heap(c_ptr, c_dt, c_sh);
    if (rv.n != cv.n) {
        throw std::invalid_argument("polygon r and c must have the same length");
    }
    auto r = view_as_const<double>(rv);
    auto c = view_as_const<double>(cv);
    slimcv::detail::DrawPolygonPlan plan{};
    std::array<std::intptr_t, 2> first{}, last{};
    bool empty_result = false;
    const bool ok = prepare_polygon_plan(r.data(), c.data(), r.size(), has_shape, sh_h, sh_w, plan, first, last, empty_result);
    if (empty_result) {
        std::vector<WasmArray> out;
        out.push_back(WasmArray::create<WasmIntP>({0}));
        out.push_back(WasmArray::create<WasmIntP>({0}));
        return out;
    }
    if (ok) {
        std::vector<std::intptr_t> rr(plan.count), cc(plan.count);
        slimcv::detail::draw_polygon_coords_into(plan, rr.data(), cc.data(), slimcv::get_num_threads());
        std::vector<WasmArray> out;
        out.reserve(2);
        out.push_back(make_intp_array(rr, {plan.count}));
        out.push_back(make_intp_array(cc, {plan.count}));
        return out;
    }
    const slimcv::detail::PolygonView pv{c.data(), r.data(), r.size()};
    std::vector<std::intptr_t> rr, cc;
    for (std::intptr_t row = first[0]; row <= last[0]; ++row) {
        for (std::intptr_t col = first[1]; col <= last[1]; ++col) {
            if (slimcv::detail::polygon_label(pv, static_cast<double>(col), static_cast<double>(row)) != 0) {
                rr.push_back(row);
                cc.push_back(col);
            }
        }
    }
    const std::size_t count = rr.size();
    std::vector<WasmArray> out;
    out.reserve(2);
    out.push_back(make_intp_array(rr, {count}));
    out.push_back(make_intp_array(cc, {count}));
    return out;
}

WasmArray draw_polygon2mask(double h_d, double w_d,
                            std::uintptr_t poly_ptr, int poly_dt, const std::vector<double>& poly_sh) {
    const auto h = to_intptr(h_d);
    const auto w = to_intptr(w_d);
    if (h < 0 || w < 0) {
        throw std::invalid_argument("negative dimensions are not allowed");
    }
    const std::size_t rows = static_cast<std::size_t>(h);
    const std::size_t cols = static_cast<std::size_t>(w);
    auto pv = WasmInputView::from_wasm_heap(poly_ptr, poly_dt, poly_sh);
    if (pv.shape.size() != 2 || pv.shape[1] != 2) {
        throw std::invalid_argument("polygon2mask expects (N, 2) polygon coordinates");
    }
    const std::size_t n = pv.shape[0];
    auto flat = view_as_const<double>(pv);
    std::vector<double> r(n), c(n);
    for (std::size_t i = 0; i < n; ++i) {
        r[i] = flat[2 * i];
        c[i] = flat[2 * i + 1];
    }
    WasmArray out = WasmArray::create<bool>({rows, cols});
    if (rows == 0 || cols == 0 || n == 0) {
        return out;
    }
    slimcv::detail::DrawPolygonPlan plan{};
    std::array<std::intptr_t, 2> first{}, last{};
    bool empty_result = false;
    const bool ok = prepare_polygon_plan(r.data(), c.data(), n, true, static_cast<double>(rows), static_cast<double>(cols),
                                         plan, first, last, empty_result);
    if (empty_result) {
        return out;
    }
    if (ok) {
        slimcv::detail::draw_polygon_mask_into(plan, rows, cols, out.mut_ptr<std::uint8_t>(),
                                                  slimcv::get_num_threads());
        return out;
    }
    const slimcv::detail::PolygonView view{c.data(), r.data(), r.size()};
    auto* dst = out.mut_ptr<std::uint8_t>();
    for (std::intptr_t ri = first[0]; ri <= last[0]; ++ri) {
        for (std::intptr_t ci = first[1]; ci <= last[1]; ++ci) {
            if (slimcv::detail::polygon_label(view, static_cast<double>(ci), static_cast<double>(ri)) != 0) {
                dst[static_cast<std::size_t>(ri) * cols + static_cast<std::size_t>(ci)] = 1;
            }
        }
    }
    return out;
}

std::vector<WasmArray> draw_polygon_perimeter(
    std::uintptr_t r_ptr, int r_dt, const std::vector<double>& r_sh,
    std::uintptr_t c_ptr, int c_dt, const std::vector<double>& c_sh,
    bool has_shape, double sh_h, double sh_w, bool clip) {
    if (clip && !has_shape) {
        throw std::invalid_argument("Must specify clipping shape");
    }
    auto rv = WasmInputView::from_wasm_heap(r_ptr, r_dt, r_sh);
    auto cv = WasmInputView::from_wasm_heap(c_ptr, c_dt, c_sh);
    auto r = view_as_const<double>(rv);
    auto c = view_as_const<double>(cv);
    if (!clip && (r.empty() || c.empty())) {
        throw std::invalid_argument("zero-size array to reduction operation minimum which has no identity");
    }
    if (r.size() != c.size()) {
        throw std::invalid_argument("polygon_perimeter r and c must have the same length");
    }
    std::vector<slimcv::detail::PerimeterVertex> verts;
    verts.reserve(r.size());
    for (std::size_t i = 0; i < r.size(); ++i) {
        verts.push_back({r[i], c[i]});
    }
    slimcv::detail::PerimeterShape shape;
    if (has_shape) {
        shape = std::array<std::intptr_t, 2>{to_intptr(sh_h), to_intptr(sh_w)};
    }
    slimcv::detail::PerimeterCoordinates coords;
    const auto status = slimcv::detail::polygon_perimeter(verts, shape, clip, coords);
    if (status == slimcv::detail::PerimeterStatus::no_polygon) {
        throw std::out_of_range("list index out of range");
    }
    if (status == slimcv::detail::PerimeterStatus::outside_domain) {
        throw std::invalid_argument("polygon_perimeter coordinates or shape exceed safe domain");
    }
    const std::size_t count = coords.rows.size();
    std::vector<WasmArray> out;
    out.reserve(2);
    out.push_back(make_intp_array(coords.rows, {count}));
    out.push_back(make_intp_array(coords.columns, {count}));
    return out;
}

std::vector<WasmArray> draw_rectangle_perimeter(
    const std::vector<double>& start, const std::vector<double>& second,
    bool use_extent, bool has_shape, double sh_h, double sh_w, bool clip) {
    if (clip && !has_shape) {
        throw std::invalid_argument("Must specify clipping shape");
    }
    if (start.size() != 2 || second.size() != 2) {
        throw std::invalid_argument("rectangle_perimeter start and end/extent must have length 2");
    }
    slimcv::detail::PerimeterShape shape;
    if (has_shape) {
        shape = std::array<std::intptr_t, 2>{to_intptr(sh_h), to_intptr(sh_w)};
    }
    slimcv::detail::PerimeterCoordinates coords;
    const auto status = slimcv::detail::rectangle_perimeter(
        {to_intptr(start[0]), to_intptr(start[1])},
        {to_intptr(second[0]), to_intptr(second[1])},
        use_extent, shape, clip, coords);
    if (status == slimcv::detail::PerimeterStatus::no_polygon) {
        throw std::out_of_range("list index out of range");
    }
    if (status == slimcv::detail::PerimeterStatus::outside_domain) {
        throw std::invalid_argument("rectangle_perimeter coordinates or shape exceed safe domain");
    }
    const std::size_t count = coords.rows.size();
    std::vector<WasmArray> out;
    out.reserve(2);
    out.push_back(make_intp_array(coords.rows, {count}));
    out.push_back(make_intp_array(coords.columns, {count}));
    return out;
}

WasmArray draw_ellipsoid(double a, double b, double c,
                         double s0, double s1, double s2, bool levelset) {
    if (!(a > 0.0 && b > 0.0 && c > 0.0)) {
        throw std::invalid_argument("Parameters a, b, and c must all be > 0");
    }
    slimcv::detail::DrawEllipsoidPlan plan;
    if (!slimcv::detail::draw_ellipsoid_prepare({a, b, c}, {s0, s1, s2}, plan)) {
        throw std::invalid_argument("ellipsoid parameters exceed safe domain");
    }
    const int workers = slimcv::get_num_threads();
    std::vector<std::size_t> shape{plan.shape[0], plan.shape[1], plan.shape[2]};
    if (levelset) {
        WasmArray out = WasmArray::create<double>(shape);
        slimcv::detail::draw_ellipsoid_levelset_into(plan, out.mut_ptr<double>(), workers);
        return out;
    }
    WasmArray out = WasmArray::create<bool>(shape);
    slimcv::detail::draw_ellipsoid_bool_into(plan, out.mut_ptr<std::uint8_t>(), workers);
    return out;
}

std::vector<double> draw_ellipsoid_stats(double a, double b, double c) {
    if (!(a > 0.0 && b > 0.0 && c > 0.0)) {
        throw std::invalid_argument("Parameters a, b, and c must all be > 0");
    }
    const auto res = slimcv::ellipsoid_stats(a, b, c);
    if (!res) {
        throw std::invalid_argument("ellipsoid_stats radii outside supported range");
    }
    return {res->volume, res->surface_area};
}

static slimcv::detail::LineNDType map_line_nd_type(WasmDType dt) {
    using T = slimcv::detail::LineNDType;
    switch (dt) {
        case WasmDType::Float32: return T::float32;
        case WasmDType::Float64: return T::float64;
        case WasmDType::Int8: return T::int8;
        case WasmDType::UInt8: return T::uint8;
        case WasmDType::Int64: return T::int64;
        case WasmDType::UInt64: return T::uint64;
        default: return T::float64;
    }
}

std::vector<WasmArray> draw_line_nd(
    std::uintptr_t start_ptr, int start_dt, const std::vector<double>& start_sh,
    std::uintptr_t stop_ptr, int stop_dt, const std::vector<double>& stop_sh,
    bool endpoint, bool integer) {
    auto v0 = WasmInputView::from_wasm_heap(start_ptr, start_dt, start_sh);
    auto v1 = WasmInputView::from_wasm_heap(stop_ptr, stop_dt, stop_sh);
    if (v0.shape.size() > 1 || v1.shape.size() > 1) {
        throw std::invalid_argument("line_nd expects 0D or 1D endpoints");
    }
    const bool scalar = v0.shape.empty() && v1.shape.empty();
    ConstTypedView<double> f0, f1;
    slimcv::detail::LineNDVector l0{}, l1{};
    const bool direct_same = (v0.dtype == v1.dtype) && !scalar &&
        (v0.dtype == WasmDType::Float32 || v0.dtype == WasmDType::Float64 ||
         v0.dtype == WasmDType::Int8 || v0.dtype == WasmDType::UInt8 ||
         v0.dtype == WasmDType::Int64 || v0.dtype == WasmDType::UInt64);
    if (direct_same) {
        const auto lt = map_line_nd_type(v0.dtype);
        const std::ptrdiff_t item = static_cast<std::ptrdiff_t>(dtype_size(v0.dtype));
        l0 = {v0.ptr, v0.n, item, lt};
        l1 = {v1.ptr, v1.n, item, lt};
    } else {
        f0 = view_as_const<double>(v0);
        f1 = view_as_const<double>(v1);
        l0 = {f0.data(), f0.size(), static_cast<std::ptrdiff_t>(sizeof(double)), slimcv::detail::LineNDType::float64};
        l1 = {f1.data(), f1.size(), static_cast<std::ptrdiff_t>(sizeof(double)), slimcv::detail::LineNDType::float64};
    }

    slimcv::detail::LineNDPlan plan{};
    if (!slimcv::detail::line_nd_prepare(l0, l1, endpoint, integer, plan,
                                            slimcv::detail::LineNDScalarPromotion::weak_input)) {
        throw std::invalid_argument("line_nd inputs outside supported domain");
    }
    const std::size_t dims = plan.dimensions;
    const std::size_t pts = plan.points;
    const std::size_t item = integer
        ? sizeof(std::intptr_t)
        : (plan.precision == slimcv::detail::LineNDType::float32 ? sizeof(float) : sizeof(double));
    std::vector<std::uint8_t> raw(pts * dims * item);
    slimcv::detail::line_nd_into(plan, raw.data(),
                                    static_cast<std::ptrdiff_t>(dims * item),
                                    static_cast<std::ptrdiff_t>(item),
                                    slimcv::get_num_threads());

    std::vector<WasmArray> out;
    out.reserve(dims);
    for (std::size_t d = 0; d < dims; ++d) {
        if (integer) {
            WasmArray arr = WasmArray::create<WasmIntP>({pts});
            auto* dst = arr.mut_ptr<WasmIntP>();
            const auto* src = reinterpret_cast<const std::intptr_t*>(raw.data());
            for (std::size_t p = 0; p < pts; ++p) {
                dst[p] = static_cast<WasmIntP>(src[p * dims + d]);
            }
            out.push_back(std::move(arr));
        } else if (plan.precision == slimcv::detail::LineNDType::float32) {
            WasmArray arr = WasmArray::create<float>({pts});
            auto* dst = arr.mut_ptr<float>();
            const auto* src = reinterpret_cast<const float*>(raw.data());
            for (std::size_t p = 0; p < pts; ++p) {
                dst[p] = src[p * dims + d];
            }
            out.push_back(std::move(arr));
        } else {
            WasmArray arr = WasmArray::create<double>({pts});
            auto* dst = arr.mut_ptr<double>();
            const auto* src = reinterpret_cast<const double*>(raw.data());
            for (std::size_t p = 0; p < pts; ++p) {
                dst[p] = src[p * dims + d];
            }
            out.push_back(std::move(arr));
        }
    }
    return out;
}

template <typename T>
static void set_color_generic(WasmArray& out, std::size_t height, std::size_t width, std::size_t channels,
                              const std::vector<std::intptr_t>& rr, const std::vector<std::intptr_t>& cc,
                              const std::vector<double>& color, const std::vector<double>& alpha) {
    auto* data = out.mut_ptr<T>();
    for (std::size_t i = 0; i < rr.size(); ++i) {
        const auto r = rr[i];
        const auto c = cc[i];
        if (r < 0 || c < 0 || static_cast<std::size_t>(r) >= height || static_cast<std::size_t>(c) >= width) {
            continue;
        }
        const double a = alpha[i];
        const std::size_t base = (static_cast<std::size_t>(r) * width + static_cast<std::size_t>(c)) * channels;
        for (std::size_t ch = 0; ch < channels; ++ch) {
            const double val = static_cast<double>(data[base + ch]) * (1.0 - a) + color[ch] * a;
            if constexpr (std::is_same_v<T, bool>) {
                data[base + ch] = (val != 0.0);
            } else {
                data[base + ch] = static_cast<T>(val);
            }
        }
    }
}

WasmArray draw_set_color(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    std::uintptr_t r_ptr, int r_dt, const std::vector<double>& r_sh,
    std::uintptr_t c_ptr, int c_dt, const std::vector<double>& c_sh,
    std::uintptr_t col_ptr, int col_dt, const std::vector<double>& col_sh,
    std::uintptr_t alp_ptr, int alp_dt, const std::vector<double>& alp_sh) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    auto rv = WasmInputView::from_wasm_heap(r_ptr, r_dt, r_sh);
    auto cv = WasmInputView::from_wasm_heap(c_ptr, c_dt, c_sh);
    auto colv = WasmInputView::from_wasm_heap(col_ptr, col_dt, col_sh);
    auto alpv = WasmInputView::from_wasm_heap(alp_ptr, alp_dt, alp_sh);

    if (iv.shape.size() != 2 && iv.shape.size() != 3) {
        throw std::invalid_argument("set_color expects 2D or 3D image");
    }
    if (rv.n != cv.n) {
        throw std::invalid_argument("set_color coords row and column lengths must match");
    }
    const std::size_t height = iv.shape[0];
    const std::size_t width = iv.shape[1];
    const std::size_t channels = iv.shape.size() == 2 ? 1 : iv.shape[2];

    auto color_v = view_as_const<double>(colv);
    std::vector<double> color;
    const double* color_ptr = color_v.data();
    if (color_v.size() == 1 && channels > 1) {
        color.assign(channels, color_v[0]);
        color_ptr = color.data();
    } else if (color_v.size() != channels) {
        throw std::invalid_argument("Color shape must match last image dimension");
    }
    auto rr_d = view_as_const<double>(rv);
    auto cc_d = view_as_const<double>(cv);
    std::vector<std::intptr_t> rr(rr_d.size()), cc(cc_d.size());
    for (std::size_t i = 0; i < rr_d.size(); ++i) {
        rr[i] = to_intptr(rr_d[i]);
        cc[i] = to_intptr(cc_d[i]);
    }
    auto alpha_raw = view_as_const<double>(alpv);
    std::vector<double> alpha_buf;
    const double* alpha_ptr = alpha_raw.data();
    if (alpha_raw.size() == 1) {
        alpha_buf.assign(rr.size(), alpha_raw[0]);
        alpha_ptr = alpha_buf.data();
    } else if (alpha_raw.size() != rr.size()) {
        throw std::invalid_argument("alpha shape must match coordinates");
    }

    WasmArray out = iv.to_owned();
    if (iv.dtype == WasmDType::Float32 || iv.dtype == WasmDType::Float64) {
        const std::ptrdiff_t item = static_cast<std::ptrdiff_t>(dtype_size(iv.dtype));
        slimcv::detail::SetColorView view{};
        view.image = out.bytes.data();
        view.shape = {height, width, channels};
        view.strides = {
            static_cast<std::ptrdiff_t>(width * channels) * item,
            static_cast<std::ptrdiff_t>(channels) * item,
            iv.shape.size() == 2 ? 0 : item};
        view.rows = rr.data();
        view.columns = cc.data();
        view.count = rr.size();
        view.color = color_ptr;
        view.alpha = alpha_ptr;
        view.integer_product = false;
        view.image_float32 = (iv.dtype == WasmDType::Float32);
        if (slimcv::detail::draw_set_color(view, slimcv::get_num_threads())) {
            return out;
        }
    }

    std::vector<double> color_vec(color_ptr, color_ptr + channels);
    std::vector<double> alpha_vec(alpha_ptr, alpha_ptr + rr.size());
    switch (iv.dtype) {
        case WasmDType::Bool:
        case WasmDType::UInt8: set_color_generic<std::uint8_t>(out, height, width, channels, rr, cc, color_vec, alpha_vec); break;
        case WasmDType::Int8: set_color_generic<std::int8_t>(out, height, width, channels, rr, cc, color_vec, alpha_vec); break;
        case WasmDType::UInt16: set_color_generic<std::uint16_t>(out, height, width, channels, rr, cc, color_vec, alpha_vec); break;
        case WasmDType::Int16: set_color_generic<std::int16_t>(out, height, width, channels, rr, cc, color_vec, alpha_vec); break;
        case WasmDType::UInt32: set_color_generic<std::uint32_t>(out, height, width, channels, rr, cc, color_vec, alpha_vec); break;
        case WasmDType::Int32: set_color_generic<std::int32_t>(out, height, width, channels, rr, cc, color_vec, alpha_vec); break;
        case WasmDType::Float32: set_color_generic<float>(out, height, width, channels, rr, cc, color_vec, alpha_vec); break;
        case WasmDType::Float64: set_color_generic<double>(out, height, width, channels, rr, cc, color_vec, alpha_vec); break;
        default: throw std::invalid_argument("Unsupported image dtype for set_color");
    }
    return out;
}

std::vector<WasmArray> draw_random_shapes_paint(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    std::uintptr_t occ_ptr, int occ_dt, const std::vector<double>& occ_sh,
    std::uintptr_t r_ptr, int r_dt, const std::vector<double>& r_sh,
    std::uintptr_t c_ptr, int c_dt, const std::vector<double>& c_sh,
    std::uintptr_t col_ptr, int col_dt, const std::vector<double>& col_sh,
    bool allow_overlap) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    auto ov = WasmInputView::from_wasm_heap(occ_ptr, occ_dt, occ_sh);
    auto rv = WasmInputView::from_wasm_heap(r_ptr, r_dt, r_sh);
    auto cv = WasmInputView::from_wasm_heap(c_ptr, c_dt, c_sh);
    auto colv = WasmInputView::from_wasm_heap(col_ptr, col_dt, col_sh);
    if (iv.shape.size() != 3 || ov.shape.size() != 2 ||
        iv.shape[0] != ov.shape[0] || iv.shape[1] != ov.shape[1] ||
        colv.n != iv.shape[2] || rv.n != cv.n) {
        throw std::invalid_argument("random_shapes_paint shape mismatch");
    }
    const std::size_t h = iv.shape[0];
    const std::size_t w = iv.shape[1];
    const std::size_t ch = iv.shape[2];

    WasmArray img;
    if (iv.dtype == WasmDType::UInt8) {
        img = iv.to_owned();
    } else {
        auto u8 = view_as_const<std::uint8_t>(iv);
        img = WasmArray::create<std::uint8_t>(iv.shape);
        if (!u8.empty()) std::memcpy(img.bytes.data(), u8.data(), u8.size());
    }
    WasmArray occ;
    if (ov.dtype == WasmDType::UInt8) {
        occ = ov.to_owned();
    } else {
        auto u8 = view_as_const<std::uint8_t>(ov);
        occ = WasmArray::create<std::uint8_t>(ov.shape);
        if (!u8.empty()) std::memcpy(occ.bytes.data(), u8.data(), u8.size());
    }
    auto color = view_as_const<std::uint8_t>(colv);
    auto rr_d = view_as_const<double>(rv);
    auto cc_d = view_as_const<double>(cv);
    std::vector<std::intptr_t> rr(rr_d.size()), cc(cc_d.size());
    for (std::size_t i = 0; i < rr_d.size(); ++i) {
        rr[i] = to_intptr(rr_d[i]);
        cc[i] = to_intptr(cc_d[i]);
    }

    bool painted = false;
    if (h >= 1 && h <= 256 && w >= 1 && w <= 256 && ch >= 1 && ch <= 8) {
        painted = slimcv::random_shape_paint_into(
            img.mut_ptr<std::uint8_t>(), img.numel(),
            occ.mut_ptr<std::uint8_t>(), occ.numel(),
            static_cast<int>(h), static_cast<int>(w), static_cast<int>(ch),
            {rr.data(), 1}, {cc.data(), 1}, rr.size(),
            color.data(), color.size(), allow_overlap);
    } else {
        auto* occ_p = occ.mut_ptr<std::uint8_t>();
        auto* img_p = img.mut_ptr<std::uint8_t>();
        bool overlap = false;
        if (!allow_overlap) {
            for (std::size_t i = 0; i < rr.size(); ++i) {
                if (rr[i] >= 0 && cc[i] >= 0 &&
                    static_cast<std::size_t>(rr[i]) < h && static_cast<std::size_t>(cc[i]) < w) {
                    if (occ_p[static_cast<std::size_t>(rr[i]) * w + static_cast<std::size_t>(cc[i])]) {
                        overlap = true;
                        break;
                    }
                }
            }
        }
        if (!overlap) {
            for (std::size_t i = 0; i < rr.size(); ++i) {
                if (rr[i] >= 0 && cc[i] >= 0 &&
                    static_cast<std::size_t>(rr[i]) < h && static_cast<std::size_t>(cc[i]) < w) {
                    const std::size_t idx = static_cast<std::size_t>(rr[i]) * w + static_cast<std::size_t>(cc[i]);
                    occ_p[idx] = 1;
                    for (std::size_t k = 0; k < ch; ++k) {
                        img_p[idx * ch + k] = color[k];
                    }
                }
            }
            painted = true;
        }
    }

    std::vector<WasmArray> out;
    if (painted) {
        out.reserve(2);
        out.push_back(std::move(img));
        out.push_back(std::move(occ));
    }
    return out;
}

} // namespace slimcv::wasm::draw

EMSCRIPTEN_BINDINGS(slimcv_draw) {
    using namespace emscripten;
    using namespace slimcv::wasm::draw;

    function("draw_line", &draw_line);
    function("draw_line_aa", &draw_line_aa);
    function("draw_circle_perimeter", &draw_circle_perimeter);
    function("draw_circle_perimeter_aa", &draw_circle_perimeter_aa);
    function("draw_bezier_curve", &draw_bezier_curve);
    function("draw_ellipse_perimeter", &draw_ellipse_perimeter);
    function("draw_ellipse", &draw_ellipse);
    function("draw_rectangle", &draw_rectangle);
    function("draw_polygon", &draw_polygon);
    function("draw_polygon2mask", &draw_polygon2mask);
    function("draw_polygon_perimeter", &draw_polygon_perimeter);
    function("draw_rectangle_perimeter", &draw_rectangle_perimeter);
    function("draw_ellipsoid", &draw_ellipsoid);
    function("draw_ellipsoid_stats", &draw_ellipsoid_stats);
    function("draw_line_nd", &draw_line_nd);
    function("draw_set_color", &draw_set_color);
    function("draw_random_shapes_paint", &draw_random_shapes_paint);
}
