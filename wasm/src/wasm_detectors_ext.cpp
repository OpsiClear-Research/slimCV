#include "wasm_ndarray.hpp"
#include "slimcv/fiducials.hpp"
#include "slimcv/geometry_detectors.hpp"
#include "slimcv/lsd.hpp"

#include <emscripten/bind.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace slimcv::wasm::detectors_ext {

namespace {

struct GrayImage2D {
    std::vector<double> data;
    std::size_t height = 0;
    std::size_t width = 0;
};

GrayImage2D prepare_gray_image(
    std::uintptr_t ptr, int dt, const std::vector<double>& sh, const char* fn_name) {
    const auto view = WasmInputView::from_wasm_heap(ptr, dt, sh);
    if (view.shape.size() != 2 && view.shape.size() != 3) {
        throw std::invalid_argument(std::string(fn_name) + ": expected 2D (H, W) or 3D (H, W, 3|4) image");
    }
    const std::size_t h = view.shape[0];
    const std::size_t w = view.shape[1];
    if (h == 0 || w == 0) {
        throw std::invalid_argument(std::string(fn_name) + ": image dimensions must be positive");
    }

    double scale = 1.0;
    if (view.dtype == WasmDType::Bool) scale = 255.0;
    else if (view.dtype == WasmDType::UInt16) scale = 255.0 / 65535.0;

    auto vals = copy_cast_real<double>(view.ptr, view.n, view.dtype);
    GrayImage2D out;
    out.height = h;
    out.width = w;
    out.data.resize(h * w);

    if (view.shape.size() == 2) {
        for (std::size_t i = 0; i < h * w; ++i) {
            out.data[i] = vals[i] * scale;
        }
        return out;
    }

    const std::size_t c = view.shape[2];
    if (c != 3 && c != 4) {
        throw std::invalid_argument(std::string(fn_name) + ": 3D image must have 3 or 4 channels");
    }
    for (std::size_t i = 0; i < h * w; ++i) {
        const double* px = vals.data() + i * c;
        out.data[i] = (0.2125 * px[0] + 0.7154 * px[1] + 0.0721 * px[2]) * scale;
    }
    return out;
}

} // namespace

struct FeatureLsdResult {
    WasmArray segments;
    WasmArray widths;
    WasmArray precisions;
    WasmArray nfas;
};

struct FeatureCirclesResult {
    WasmArray circles;
    WasmArray scores;
};

struct FeatureEllipsesResult {
    WasmArray ellipses;
    WasmArray scores;
};

struct FeatureChessboardResult {
    bool found = false;
    WasmArray corners;
};

struct FeatureFiducialResult {
    WasmArray ids;
    WasmArray corners;
};

FeatureLsdResult feature_detect_line_segments(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    double scale, double sigma_scale, double quant, double ang_th, double log_eps, double density_th) {

    const GrayImage2D img = prepare_gray_image(img_ptr, img_dt, img_sh, "detect_line_segments");
    slimcv::LsdOptions opt;
    opt.scale = scale;
    opt.sigma_scale = sigma_scale;
    opt.quant = quant;
    opt.ang_th = ang_th;
    opt.log_eps = log_eps;
    opt.density_th = density_th;

    const auto segs = slimcv::detect_line_segments(img.data.data(), img.height, img.width, opt);
    const std::size_t n = segs.size();

    FeatureLsdResult out;
    out.segments = WasmArray::create<double>({n, 4});
    out.widths = WasmArray::create<double>({n});
    out.precisions = WasmArray::create<double>({n});
    out.nfas = WasmArray::create<double>({n});

    double* sp = out.segments.mut_ptr<double>();
    double* wp = out.widths.mut_ptr<double>();
    double* pp = out.precisions.mut_ptr<double>();
    double* np = out.nfas.mut_ptr<double>();

    for (std::size_t i = 0; i < n; ++i) {
        sp[4 * i + 0] = segs[i].y1;
        sp[4 * i + 1] = segs[i].x1;
        sp[4 * i + 2] = segs[i].y2;
        sp[4 * i + 3] = segs[i].x2;
        wp[i] = segs[i].width;
        pp[i] = segs[i].precision;
        np[i] = segs[i].nfa;
    }
    return out;
}

FeatureCirclesResult feature_hough_circles_gradient(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    double dp, double min_dist, double param1, double param2, int min_radius, int max_radius) {

    const GrayImage2D img = prepare_gray_image(img_ptr, img_dt, img_sh, "hough_circles_gradient");
    slimcv::HoughCirclesGradientOptions opt;
    opt.dp = dp;
    opt.min_dist = min_dist;
    opt.param1 = param1;
    opt.param2 = param2;
    opt.min_radius = min_radius;
    opt.max_radius = max_radius;

    const auto circles = slimcv::hough_circles_gradient(img.data.data(), img.height, img.width, opt);
    const std::size_t k = circles.size();

    FeatureCirclesResult out;
    out.circles = WasmArray::create<double>({k, 3});
    out.scores = WasmArray::create<double>({k});

    double* cp = out.circles.mut_ptr<double>();
    double* sp = out.scores.mut_ptr<double>();
    for (std::size_t i = 0; i < k; ++i) {
        cp[3 * i + 0] = circles[i].cy;
        cp[3 * i + 1] = circles[i].cx;
        cp[3 * i + 2] = circles[i].radius;
        sp[i] = circles[i].score;
    }
    return out;
}

FeatureEllipsesResult feature_detect_ellipses(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    double edge_threshold, double min_major_axis, double score_threshold) {

    const GrayImage2D img = prepare_gray_image(img_ptr, img_dt, img_sh, "detect_ellipses");
    slimcv::EllipseDetectOptions opt;
    opt.edge_threshold = edge_threshold;
    opt.min_major_axis = min_major_axis;
    opt.score_threshold = score_threshold;

    const auto ellipses = slimcv::detect_ellipses(img.data.data(), img.height, img.width, opt);
    const std::size_t k = ellipses.size();

    FeatureEllipsesResult out;
    out.ellipses = WasmArray::create<double>({k, 5});
    out.scores = WasmArray::create<double>({k});

    double* ep = out.ellipses.mut_ptr<double>();
    double* sp = out.scores.mut_ptr<double>();
    for (std::size_t i = 0; i < k; ++i) {
        ep[5 * i + 0] = ellipses[i].cy;
        ep[5 * i + 1] = ellipses[i].cx;
        ep[5 * i + 2] = ellipses[i].a;
        ep[5 * i + 3] = ellipses[i].b;
        ep[5 * i + 4] = ellipses[i].angle;
        sp[i] = ellipses[i].score;
    }
    return out;
}

WasmArray feature_corner_subpix_iter(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    std::uintptr_t corners_ptr, int corners_dt, const std::vector<double>& corners_sh,
    int win_y, int win_x, int zero_y, int zero_x, int max_iters, double eps) {

    const GrayImage2D img = prepare_gray_image(img_ptr, img_dt, img_sh, "corner_subpix_iter");
    const auto corners_view = WasmInputView::from_wasm_heap(corners_ptr, corners_dt, corners_sh);
    if (corners_view.shape.size() != 2 || corners_view.shape[1] != 2) {
        throw std::invalid_argument("corner_subpix_iter: corners must have shape (N, 2)");
    }
    const std::size_t n = corners_view.shape[0];
    const auto corners_f64 = view_as_const<double>(corners_view);

    slimcv::CornerSubpixOptions opt;
    opt.win_y = win_y;
    opt.win_x = win_x;
    opt.zero_y = zero_y;
    opt.zero_x = zero_x;
    opt.max_iters = max_iters;
    opt.eps = eps;

    const auto refined = slimcv::corner_subpix_iter(
        img.data.data(), img.height, img.width, corners_f64.data(), n, opt);
    WasmArray out = WasmArray::create<double>({n, 2});
    if (n > 0) {
        std::copy(refined.begin(), refined.end(), out.mut_ptr<double>());
    }
    return out;
}

FeatureChessboardResult feature_detect_chessboard_sb(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    int pattern_cols, int pattern_rows, bool normalize) {

    const GrayImage2D img = prepare_gray_image(img_ptr, img_dt, img_sh, "detect_chessboard_sb");
    const auto res = slimcv::detect_chessboard_sb(
        img.data.data(), img.height, img.width, pattern_cols, pattern_rows, normalize);

    FeatureChessboardResult out;
    out.found = res.found;
    const std::size_t m = res.found ? (res.corners.size() / 2) : 0;
    out.corners = WasmArray::create<double>({m, 2});
    if (res.found && m > 0) {
        std::copy(res.corners.begin(), res.corners.end(), out.corners.mut_ptr<double>());
    }
    return out;
}

FeatureFiducialResult pack_fiducials(const std::vector<slimcv::FiducialDetection>& dets) {
    const std::size_t k = dets.size();
    FeatureFiducialResult out;
    out.ids = WasmArray::create<std::int32_t>({k});
    out.corners = WasmArray::create<double>({k, 4, 2});
    std::int32_t* ip = out.ids.mut_ptr<std::int32_t>();
    double* cp = out.corners.mut_ptr<double>();
    for (std::size_t i = 0; i < k; ++i) {
        ip[i] = dets[i].id;
        for (std::size_t c = 0; c < 4; ++c) {
            cp[8 * i + 2 * c + 0] = dets[i].corners[c][0];
            cp[8 * i + 2 * c + 1] = dets[i].corners[c][1];
        }
    }
    return out;
}

FeatureFiducialResult feature_detect_apriltag(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    const std::string& family) {
    const GrayImage2D img = prepare_gray_image(img_ptr, img_dt, img_sh, "detect_apriltag");
    return pack_fiducials(slimcv::detect_apriltag(img.data.data(), img.height, img.width, family));
}

FeatureFiducialResult feature_detect_aruco(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    const std::string& dictionary) {
    const GrayImage2D img = prepare_gray_image(img_ptr, img_dt, img_sh, "detect_aruco");
    return pack_fiducials(slimcv::detect_aruco(img.data.data(), img.height, img.width, dictionary));
}

} // namespace slimcv::wasm::detectors_ext

EMSCRIPTEN_BINDINGS(slimcv_detectors_ext) {
    using namespace emscripten;
    using namespace slimcv::wasm::detectors_ext;

    value_object<FeatureLsdResult>("feature_LsdResult")
        .field("segments", &FeatureLsdResult::segments)
        .field("widths", &FeatureLsdResult::widths)
        .field("precisions", &FeatureLsdResult::precisions)
        .field("nfas", &FeatureLsdResult::nfas);

    value_object<FeatureCirclesResult>("feature_CirclesGradientResult")
        .field("circles", &FeatureCirclesResult::circles)
        .field("scores", &FeatureCirclesResult::scores);

    value_object<FeatureEllipsesResult>("feature_EllipsesResult")
        .field("ellipses", &FeatureEllipsesResult::ellipses)
        .field("scores", &FeatureEllipsesResult::scores);

    value_object<FeatureChessboardResult>("feature_ChessboardResult")
        .field("found", &FeatureChessboardResult::found)
        .field("corners", &FeatureChessboardResult::corners);

    value_object<FeatureFiducialResult>("feature_FiducialResult")
        .field("ids", &FeatureFiducialResult::ids)
        .field("corners", &FeatureFiducialResult::corners);

    function("feature_detect_line_segments", &feature_detect_line_segments);
    function("feature_hough_circles_gradient", &feature_hough_circles_gradient);
    function("feature_detect_ellipses", &feature_detect_ellipses);
    function("feature_corner_subpix_iter", &feature_corner_subpix_iter);
    function("feature_detect_chessboard_sb", &feature_detect_chessboard_sb);
    function("feature_detect_apriltag", &feature_detect_apriltag);
    function("feature_detect_aruco", &feature_detect_aruco);
}
