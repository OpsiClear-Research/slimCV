#include "wasm_ndarray.hpp"
#include "slimcv/vision_detectors_c6.hpp"

#include <emscripten/bind.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace slimcv::wasm::detectors_c6_ext {

namespace {

struct ColorImage2D {
    std::vector<double> data;
    std::size_t height = 0;
    std::size_t width = 0;
    std::size_t channels = 1;
};

struct GrayImage2D {
    std::vector<double> data;
    std::size_t height = 0;
    std::size_t width = 0;
};

ColorImage2D prepare_image_255(
    std::uintptr_t ptr,
    int dt,
    const std::vector<double>& sh,
    const char* fn_name,
    bool allow_color) {

    const auto view = WasmInputView::from_wasm_heap(ptr, dt, sh);
    if (view.shape.size() != 2 && view.shape.size() != 3) {
        throw std::invalid_argument(std::string(fn_name) + ": expected 2D (H, W) or 3D (H, W, 1|3|4) image");
    }
    const std::size_t h = view.shape[0];
    const std::size_t w = view.shape[1];
    if (h == 0 || w == 0) {
        throw std::invalid_argument(std::string(fn_name) + ": image dimensions must be positive");
    }
    const std::size_t hw = h * w;
    auto vals = copy_cast_real<double>(view.ptr, view.n, view.dtype);

    double scale = 1.0;
    if (view.dtype == WasmDType::Bool) {
        scale = 255.0;
    } else if (view.dtype == WasmDType::UInt16) {
        scale = 255.0 / 65535.0;
    } else if ((view.dtype == WasmDType::Float32 || view.dtype == WasmDType::Float64) && !vals.empty()) {
        double min_v = vals[0], max_v = vals[0];
        for (std::size_t i = 1; i < vals.size(); ++i) {
            if (std::isfinite(vals[i])) {
                min_v = std::min(min_v, vals[i]);
                max_v = std::max(max_v, vals[i]);
            }
        }
        if (min_v >= 0.0 && max_v <= 1.0 && max_v > 0.0) {
            scale = 255.0;
        }
    }

    ColorImage2D out;
    out.height = h;
    out.width = w;

    if (view.shape.size() == 2) {
        out.channels = 1;
        out.data.resize(hw);
        for (std::size_t i = 0; i < hw; ++i) {
            out.data[i] = vals[i] * scale;
        }
        return out;
    }

    const std::size_t c = view.shape[2];
    if (c != 1 && c != 3 && c != 4) {
        throw std::invalid_argument(std::string(fn_name) + ": 3D image must have 1, 3, or 4 channels");
    }

    if (allow_color && (c == 3 || c == 4)) {
        out.channels = 3;
        out.data.resize(hw * 3);
        for (std::size_t i = 0; i < hw; ++i) {
            const double* px = vals.data() + i * c;
            out.data[3 * i + 0] = px[0] * scale;
            out.data[3 * i + 1] = px[1] * scale;
            out.data[3 * i + 2] = px[2] * scale;
        }
        return out;
    }

    out.channels = 1;
    out.data.resize(hw);
    if (c == 1) {
        for (std::size_t i = 0; i < hw; ++i) {
            out.data[i] = vals[i] * scale;
        }
    } else {
        for (std::size_t i = 0; i < hw; ++i) {
            const double* px = vals.data() + i * c;
            out.data[i] = (0.2125 * px[0] + 0.7154 * px[1] + 0.0721 * px[2]) * scale;
        }
    }
    return out;
}

GrayImage2D prepare_gray_image(
    std::uintptr_t ptr, int dt, const std::vector<double>& sh, const char* fn_name) {
    ColorImage2D img = prepare_image_255(ptr, dt, sh, fn_name, false);
    return GrayImage2D{std::move(img.data), img.height, img.width};
}

GrayImage2D prepare_edge_map(
    std::uintptr_t ptr, int dt, const std::vector<double>& sh, const char* fn_name, const char* arg_name) {
    const auto view = WasmInputView::from_wasm_heap(ptr, dt, sh);
    if (view.shape.size() != 2) {
        throw std::invalid_argument(std::string(fn_name) + ": " + arg_name + " must be 2D (H, W)");
    }
    const std::size_t h = view.shape[0];
    const std::size_t w = view.shape[1];
    if (h == 0 || w == 0) {
        throw std::invalid_argument(std::string(fn_name) + ": " + arg_name + " dimensions must be positive");
    }
    GrayImage2D out;
    out.height = h;
    out.width = w;
    out.data = copy_cast_real<double>(view.ptr, view.n, view.dtype);
    return out;
}

} // namespace

struct Calib3dPatchMatchResult {
    WasmArray disparity;
    WasmArray normals;
};

struct FeatureLbdMatchResult {
    WasmArray matches;
    WasmArray distances;
};

struct FeaturePhaseCongruencyResult {
    WasmArray pc;
    WasmArray orientation;
    WasmArray feature_type;
};

struct FeatureGeneralizedHoughResult {
    WasmArray detections;
    WasmArray scores;
};

struct FeatureQrDecodeResult {
    std::string text;
    WasmArray quad;
};

struct FeatureBarcodeResult {
    std::string symbology;
    std::string text;
    WasmArray bbox;
};

Calib3dPatchMatchResult calib3d_stereo_patchmatch(
    std::uintptr_t left_ptr, int left_dt, const std::vector<double>& left_sh,
    std::uintptr_t right_ptr, int right_dt, const std::vector<double>& right_sh,
    int max_disparity, int patch_radius, int iterations,
    double gamma, double alpha, double tau_col, double tau_grad) {

    ColorImage2D left = prepare_image_255(left_ptr, left_dt, left_sh, "stereo_patchmatch", true);
    ColorImage2D right = prepare_image_255(right_ptr, right_dt, right_sh, "stereo_patchmatch", true);
    if (left.height != right.height || left.width != right.width) {
        throw std::invalid_argument("stereo_patchmatch: left and right images must have identical (H, W)");
    }
    if (left.channels != right.channels) {
        auto to_gray = [](ColorImage2D& im) {
            if (im.channels == 1) return;
            const std::size_t hw = im.height * im.width;
            std::vector<double> g(hw);
            for (std::size_t i = 0; i < hw; ++i) {
                const double* px = im.data.data() + 3 * i;
                g[i] = 0.2125 * px[0] + 0.7154 * px[1] + 0.0721 * px[2];
            }
            im.data = std::move(g);
            im.channels = 1;
        };
        to_gray(left);
        to_gray(right);
    }

    slimcv::StereoPatchMatchOptions opt;
    opt.max_disparity = max_disparity;
    opt.patch_radius = patch_radius;
    opt.iterations = iterations;
    opt.gamma = gamma;
    opt.alpha = alpha;
    opt.tau_col = tau_col;
    opt.tau_grad = tau_grad;

    const auto res = slimcv::stereo_patchmatch(
        left.data.data(), right.data.data(),
        left.height, left.width, left.channels, opt);

    Calib3dPatchMatchResult out;
    out.disparity = WasmArray::from_vector(res.disparity, {res.height, res.width});
    out.normals = WasmArray::from_vector(res.normals, {res.height, res.width, 3});
    return out;
}

WasmArray feature_compute_lbd(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    std::uintptr_t lines_ptr, int lines_dt, const std::vector<double>& lines_sh,
    int n_bands, int band_width) {

    const GrayImage2D img = prepare_gray_image(img_ptr, img_dt, img_sh, "compute_lbd");
    const auto lines_view = WasmInputView::from_wasm_heap(lines_ptr, lines_dt, lines_sh);
    if (lines_view.shape.size() != 2 || lines_view.shape[1] != 4) {
        throw std::invalid_argument("compute_lbd: lines must have shape (L, 4)");
    }
    const std::size_t n_lines = lines_view.shape[0];
    const auto lines_f64 = view_as_const<double>(lines_view);
    const double* lp = (n_lines > 0) ? lines_f64.data() : nullptr;

    const auto desc = slimcv::compute_lbd(
        img.data.data(), img.height, img.width, lp, n_lines, n_bands, band_width);
    return WasmArray::from_vector(desc, {n_lines, static_cast<std::size_t>(n_bands) * 8});
}

FeatureLbdMatchResult feature_match_lbd(
    std::uintptr_t d1_ptr, int d1_dt, const std::vector<double>& d1_sh,
    std::uintptr_t d2_ptr, int d2_dt, const std::vector<double>& d2_sh,
    double ratio_thresh) {

    const auto v1 = WasmInputView::from_wasm_heap(d1_ptr, d1_dt, d1_sh);
    const auto v2 = WasmInputView::from_wasm_heap(d2_ptr, d2_dt, d2_sh);
    if (v1.shape.size() != 2 || v2.shape.size() != 2 || v1.shape[1] != v2.shape[1] || v1.shape[1] == 0) {
        throw std::invalid_argument("match_lbd: desc1 and desc2 must be 2D arrays with matching positive width");
    }
    const std::size_t n1 = v1.shape[0];
    const std::size_t n2 = v2.shape[0];
    const std::size_t dim = v1.shape[1];
    const auto d1 = view_as_const<double>(v1);
    const auto d2 = view_as_const<double>(v2);

    const auto res = slimcv::match_lbd(
        n1 > 0 ? d1.data() : nullptr, n1,
        n2 > 0 ? d2.data() : nullptr, n2,
        dim, ratio_thresh);

    const std::size_t m = res.distances.size();
    FeatureLbdMatchResult out;
    out.matches = WasmArray::create<std::int32_t>({m, 2});
    out.distances = WasmArray::from_vector(res.distances, {m});
    std::int32_t* mp = out.matches.mut_ptr<std::int32_t>();
    for (std::size_t i = 0; i < res.matches.size(); ++i) {
        mp[i] = static_cast<std::int32_t>(res.matches[i]);
    }
    return out;
}

FeaturePhaseCongruencyResult feature_phase_congruency(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    int n_scale, int n_orient, double min_wave_length, double mult, double sigma_onf, double k) {

    const GrayImage2D img = prepare_gray_image(img_ptr, img_dt, img_sh, "phase_congruency");
    slimcv::PhaseCongruencyOptions opt;
    opt.n_scale = n_scale;
    opt.n_orient = n_orient;
    opt.min_wave_length = min_wave_length;
    opt.mult = mult;
    opt.sigma_onf = sigma_onf;
    opt.k = k;

    const auto res = slimcv::phase_congruency(img.data.data(), img.height, img.width, opt);
    FeaturePhaseCongruencyResult out;
    out.pc = WasmArray::from_vector(res.pc, {res.height, res.width});
    out.orientation = WasmArray::from_vector(res.orientation, {res.height, res.width});
    out.feature_type = WasmArray::from_vector(res.feature_type, {res.height, res.width});
    return out;
}

FeatureGeneralizedHoughResult feature_hough_generalized(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    std::uintptr_t tpl_ptr, int tpl_dt, const std::vector<double>& tpl_sh,
    double angle_step, double scale_min, double scale_max, double scale_step, double threshold) {

    const GrayImage2D img = prepare_edge_map(img_ptr, img_dt, img_sh, "hough_generalized", "image_edges");
    const GrayImage2D tpl = prepare_edge_map(tpl_ptr, tpl_dt, tpl_sh, "hough_generalized", "template_edges");

    slimcv::GeneralizedHoughOptions opt;
    opt.angle_step = angle_step;
    opt.scale_min = scale_min;
    opt.scale_max = scale_max;
    opt.scale_step = scale_step;
    opt.threshold = threshold;

    const auto res = slimcv::hough_generalized(
        img.data.data(), img.height, img.width,
        tpl.data.data(), tpl.height, tpl.width, opt);
    const std::size_t n = res.scores.size();

    FeatureGeneralizedHoughResult out;
    out.detections = WasmArray::from_vector(res.detections, {n, 4});
    out.scores = WasmArray::from_vector(res.scores, {n});
    return out;
}

std::vector<FeatureQrDecodeResult> feature_detect_and_decode_qr(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh) {

    const GrayImage2D img = prepare_gray_image(img_ptr, img_dt, img_sh, "detect_and_decode_qr");
    const auto dets = slimcv::detect_and_decode_qr(img.data.data(), img.height, img.width);

    std::vector<FeatureQrDecodeResult> out;
    out.reserve(dets.size());
    for (const auto& d : dets) {
        FeatureQrDecodeResult item;
        item.text = d.text;
        item.quad = WasmArray::create<double>({4, 2});
        double* qp = item.quad.mut_ptr<double>();
        for (std::size_t i = 0; i < 4; ++i) {
            qp[2 * i + 0] = d.quad[i][0];
            qp[2 * i + 1] = d.quad[i][1];
        }
        out.push_back(std::move(item));
    }
    return out;
}

std::vector<FeatureBarcodeResult> feature_detect_barcodes(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh) {

    const GrayImage2D img = prepare_gray_image(img_ptr, img_dt, img_sh, "detect_barcodes");
    const auto dets = slimcv::detect_barcodes(img.data.data(), img.height, img.width);

    std::vector<FeatureBarcodeResult> out;
    out.reserve(dets.size());
    for (const auto& d : dets) {
        FeatureBarcodeResult item;
        item.symbology = d.symbology;
        item.text = d.text;
        item.bbox = WasmArray::create<std::int32_t>({4});
        std::int32_t* bp = item.bbox.mut_ptr<std::int32_t>();
        for (std::size_t i = 0; i < 4; ++i) {
            bp[i] = static_cast<std::int32_t>(d.bbox[i]);
        }
        out.push_back(std::move(item));
    }
    return out;
}

} // namespace slimcv::wasm::detectors_c6_ext

EMSCRIPTEN_BINDINGS(slimcv_detectors_c6_ext) {
    using namespace emscripten;
    using namespace slimcv::wasm::detectors_c6_ext;

    value_object<Calib3dPatchMatchResult>("calib3d_PatchMatchResult")
        .field("disparity", &Calib3dPatchMatchResult::disparity)
        .field("normals", &Calib3dPatchMatchResult::normals);

    value_object<FeatureLbdMatchResult>("feature_LbdMatchResult")
        .field("matches", &FeatureLbdMatchResult::matches)
        .field("distances", &FeatureLbdMatchResult::distances);

    value_object<FeaturePhaseCongruencyResult>("feature_PhaseCongruencyResult")
        .field("pc", &FeaturePhaseCongruencyResult::pc)
        .field("orientation", &FeaturePhaseCongruencyResult::orientation)
        .field("feature_type", &FeaturePhaseCongruencyResult::feature_type);

    value_object<FeatureGeneralizedHoughResult>("feature_GeneralizedHoughResult")
        .field("detections", &FeatureGeneralizedHoughResult::detections)
        .field("scores", &FeatureGeneralizedHoughResult::scores);

    value_object<FeatureQrDecodeResult>("feature_QrDecodeResult")
        .field("text", &FeatureQrDecodeResult::text)
        .field("quad", &FeatureQrDecodeResult::quad);
    register_vector<FeatureQrDecodeResult>("feature_VectorQrDecodeResult");

    value_object<FeatureBarcodeResult>("feature_BarcodeResult")
        .field("symbology", &FeatureBarcodeResult::symbology)
        .field("text", &FeatureBarcodeResult::text)
        .field("bbox", &FeatureBarcodeResult::bbox);
    register_vector<FeatureBarcodeResult>("feature_VectorBarcodeResult");

    function("calib3d_stereo_patchmatch", &calib3d_stereo_patchmatch);
    function("feature_compute_lbd", &feature_compute_lbd);
    function("feature_match_lbd", &feature_match_lbd);
    function("feature_phase_congruency", &feature_phase_congruency);
    function("feature_hough_generalized", &feature_hough_generalized);
    function("feature_detect_and_decode_qr", &feature_detect_and_decode_qr);
    function("feature_detect_barcodes", &feature_detect_barcodes);
}
