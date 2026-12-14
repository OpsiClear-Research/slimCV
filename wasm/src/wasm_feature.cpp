#include "wasm_ndarray.hpp"
#include "wasm_common_math.hpp"
#include "wasm_execution.hpp"
#include "slimcv/blob_detectors.hpp"
#include "slimcv/brief.hpp"
#include "slimcv/canny.hpp"
#include "slimcv/cascade.hpp"
#include "slimcv/censure.hpp"
#include "slimcv/convert.hpp"
#include "slimcv/corner_fast.hpp"
#include "slimcv/corner_moravec.hpp"
#include "slimcv/corner_orientations.hpp"
#include "slimcv/corner_response.hpp"
#include "slimcv/draw_haar_like_feature.hpp"
#include "slimcv/draw_multiblock_lbp.hpp"
#include "slimcv/feature_descriptors.hpp"
#include "slimcv/fisher_vector.hpp"
#include "slimcv/gray_texture.hpp"
#include "slimcv/haar_like_features.hpp"
#include "slimcv/hessian.hpp"
#include "slimcv/hessian_det.hpp"
#include "slimcv/image.hpp"
#include "slimcv/integral.hpp"
#include "slimcv/kitchen.hpp"
#include "slimcv/match_descriptors.hpp"
#include "slimcv/orb.hpp"
#include "slimcv/peak_local_max.hpp"
#include "slimcv/shape_index.hpp"
#include "slimcv/sift.hpp"
#include "slimcv/structure_tensor.hpp"
#include "slimcv/symmetric_eigen.hpp"

#include <emscripten/bind.h>
#ifdef __wasm_simd128__
#include <wasm_simd128.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace slimcv::wasm::feature {

struct FeatureCensureResult {
    WasmArray keypoints;
    WasmArray scales;
};

struct FeatureOrbOctaveResult {
    WasmArray points;
    WasmArray orientations;
    WasmArray responses;
    bool had_fast_peaks = false;
};

struct FeatureOrbExtractResult {
    WasmArray descriptors;
    WasmArray mask;
};

struct FeatureSiftResult {
    WasmArray positions;
    WasmArray sigmas;
    WasmArray orientations;
    WasmArray scales;
    WasmArray octaves;
    WasmArray descriptors;
    bool promoted_positions = false;
    bool multiple_orientations = false;
    bool descriptor_has_zero_norm = false;
};

struct FeatureHaarCoordResult {
    WasmArray rectangles;
    WasmArray rect_counts;
    std::vector<std::string> types;
};

static GaussianBorder parse_border(const std::string& mode) {
    if (mode == "reflect") return GaussianBorder::reflect;
    if (mode == "constant") return GaussianBorder::constant;
    if (mode == "nearest" || mode == "edge") return GaussianBorder::nearest;
    if (mode == "mirror") return GaussianBorder::mirror;
    if (mode == "wrap") return GaussianBorder::wrap;
    throw std::invalid_argument("Unsupported border mode: " + mode);
}

static std::vector<double> gaussian_weights(double sigma, int radius, bool derivative = false) {
    const double variance = sigma * sigma;
    const int len = 2 * radius + 1;
    std::vector<double> phi(static_cast<std::size_t>(len));
    double sum = 0.0;
    for (int i = 0; i < len; ++i) {
        const double x = static_cast<double>(i - radius);
        phi[static_cast<std::size_t>(i)] = std::exp(-0.5 / variance * x * x);
        sum += phi[static_cast<std::size_t>(i)];
    }
    for (double& v : phi) v /= sum;

    std::vector<double> weights(static_cast<std::size_t>(len));
    if (!derivative) {
        for (int i = 0; i < len; ++i) {
            weights[static_cast<std::size_t>(i)] = phi[static_cast<std::size_t>(len - 1 - i)];
        }
        return weights;
    }
    for (int i = 0; i < len; ++i) {
        const double x = static_cast<double>(i - radius);
        const double poly = (-1.0 / variance) * x;
        weights[static_cast<std::size_t>(len - 1 - i)] = poly * phi[static_cast<std::size_t>(i)];
    }
    return weights;
}

static WasmArray as_float_normalized(const WasmInputView& view, bool preserve_f32) {
    const PixelType src_pt = to_pixel_type(view.dtype);
    const bool use_f32 = preserve_f32 && view.dtype == WasmDType::Float32;
    WasmArray out = use_f32 ? WasmArray::create<float>(view.shape) : WasmArray::create<double>(view.shape);
    convert_into(view.ptr, out.bytes.data(), view.n, src_pt,
                 use_f32 ? PixelType::float32 : PixelType::float64);
    return out;
}

// ---------------------------------------------------------------------------
// 1. BRIEF
// ---------------------------------------------------------------------------
WasmArray feature_brief_extract(std::uintptr_t img_ptr, int img_dtype, const std::vector<double>& img_shape,
                                std::uintptr_t kp_ptr, int kp_dtype, const std::vector<double>& kp_shape,
                                std::uintptr_t f_ptr, int f_dtype, const std::vector<double>& f_shape,
                                std::uintptr_t s_ptr, int s_dtype, const std::vector<double>& s_shape,
                                double sigma) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dtype, img_shape);
    auto kv = WasmInputView::from_wasm_heap(kp_ptr, kp_dtype, kp_shape);
    auto fv = WasmInputView::from_wasm_heap(f_ptr, f_dtype, f_shape);
    auto sv = WasmInputView::from_wasm_heap(s_ptr, s_dtype, s_shape);

    if (iv.shape.size() != 2) throw std::invalid_argument("BRIEF expects a 2D image");
    if (kv.shape.size() != 2 || kv.shape[1] != 2) throw std::invalid_argument("keypoints must have shape (N, 2)");
    if (fv.shape.size() != 2 || fv.shape[1] != 2 || sv.shape != fv.shape) {
        throw std::invalid_argument("pair offsets must have shape (D, 2)");
    }

    const std::size_t rows = iv.shape[0];
    const std::size_t cols = iv.shape[1];
    const std::size_t kp_count = kv.shape[0];
    const std::size_t desc_size = fv.shape[0];

    auto kps = view_as_const<std::int64_t>(kv);
    auto first = view_as_const<std::int32_t>(fv);
    auto second = view_as_const<std::int32_t>(sv);

    WasmArray work = as_float_normalized(iv, true);
    if (sigma > 0.0) {
        if (work.dtype == WasmDType::Float32) {
            WasmArray blurred = WasmArray::create<float>(iv.shape);
            gaussian_into(work.ptr<float>(), blurred.mut_ptr<float>(), rows, cols, sigma, Border::reflect, 4.0);
            work = std::move(blurred);
        } else {
            WasmArray blurred = WasmArray::create<double>(iv.shape);
            gaussian_into(work.ptr<double>(), blurred.mut_ptr<double>(), rows, cols, sigma, Border::reflect, 4.0);
            work = std::move(blurred);
        }
    }

    WasmArray desc = WasmArray::create<bool>({kp_count, desc_size});
    if (kp_count > 0 && desc_size > 0) {
        if (work.dtype == WasmDType::Float32) {
            brief_sample(work.ptr<float>(), rows, cols, kps.data(), kp_count,
                         first.data(), second.data(), desc_size, desc.mut_ptr<std::uint8_t>());
        } else {
            brief_sample(work.ptr<double>(), rows, cols, kps.data(), kp_count,
                         first.data(), second.data(), desc_size, desc.mut_ptr<std::uint8_t>());
        }
    }
    return desc;
}

// ---------------------------------------------------------------------------
// 2. CENSURE
// ---------------------------------------------------------------------------
FeatureCensureResult feature_censure_detect(std::uintptr_t img_ptr, int img_dtype, const std::vector<double>& img_shape,
                                            int min_scale, int max_scale, int mode_int,
                                            double non_max_threshold, double line_threshold) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dtype, img_shape);
    if (iv.shape.size() != 2 || iv.shape[0] < 2 || iv.shape[1] < 2) {
        throw std::invalid_argument("CENSURE expects a 2D image");
    }
    if (mode_int < 0 || mode_int > 2) {
        throw std::invalid_argument("Invalid CENSURE mode");
    }
    WasmArray work = as_float_normalized(iv, true);
    CensureOptions opts{min_scale, max_scale, static_cast<CensureMode>(mode_int),
                        non_max_threshold, line_threshold};
    std::optional<std::vector<CensureKeypoint>> res;
    if (work.dtype == WasmDType::Float32) {
        res = censure_detect(work.ptr<float>(), iv.shape[0], iv.shape[1], opts);
    } else {
        res = censure_detect(work.ptr<double>(), iv.shape[0], iv.shape[1], opts);
    }
    if (!res) {
        throw std::runtime_error("CENSURE detection failed for input magnitude or configuration");
    }
    const std::size_t n = res->size();
    WasmArray kps = WasmArray::create<std::int32_t>({n, 2});
    WasmArray scales = WasmArray::create<std::int32_t>({n});
    auto* kp_out = kps.mut_ptr<std::int32_t>();
    auto* sc_out = scales.mut_ptr<std::int32_t>();
    for (std::size_t i = 0; i < n; ++i) {
        kp_out[2 * i] = static_cast<std::int32_t>((*res)[i].row);
        kp_out[2 * i + 1] = static_cast<std::int32_t>((*res)[i].column);
        sc_out[i] = static_cast<std::int32_t>((*res)[i].scale);
    }
    return {std::move(kps), std::move(scales)};
}

// ---------------------------------------------------------------------------
// 3. Cascade
// ---------------------------------------------------------------------------
class CascadeWrapper {
public:
    CascadeWrapper(const std::string& xml, float eps) : model_(xml, eps) {}

    float get_eps() const { return model_.eps; }
    void set_eps(float v) { model_.eps = v; }
    int get_window_height() const { return static_cast<int>(model_.window_height); }
    int get_window_width() const { return static_cast<int>(model_.window_width); }
    int get_stages_number() const { return static_cast<int>(model_.stages_number); }
    int get_stumps_number() const { return static_cast<int>(model_.stumps_number); }
    int get_features_number() const { return static_cast<int>(model_.features_number); }

    std::vector<CascadeDetection> detect(std::uintptr_t img_ptr, int img_dtype, const std::vector<double>& img_shape,
                                         const std::vector<double>& scales_d, float step_ratio,
                                         int min_neighbor_number, float intersection_score_threshold) const {
        auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dtype, img_shape);
        if (iv.shape.size() != 2 && iv.shape.size() != 3) {
            throw std::invalid_argument("Cascade expects 2D grayscale or 3D RGB image");
        }
        const std::size_t rows = iv.shape[0];
        const std::size_t cols = iv.shape[1];
        std::vector<double> gray_buf;
        ConstTypedView<double> gray_view;
        const double* gray_ptr = nullptr;
        if (iv.shape.size() == 3) {
            if (iv.shape[2] != 3) {
                throw std::invalid_argument("3D image must have 3 channels");
            }
            gray_buf.resize(rows * cols);
            if (iv.dtype == WasmDType::UInt8) {
                rgb2gray_into(iv.as_typed<std::uint8_t>(), gray_buf.data(), rows, cols);
            } else if (iv.dtype != WasmDType::Float32 && iv.dtype != WasmDType::Float64) {
                WasmArray tmp = as_float_normalized(iv, false);
                rgb2gray_into(tmp.ptr<double>(), gray_buf.data(), rows, cols);
            } else {
                auto f64 = view_as_const<double>(iv);
                rgb2gray_into(f64.data(), gray_buf.data(), rows, cols);
            }
            gray_ptr = gray_buf.data();
        } else {
            gray_view = view_as_const<double>(iv);
            gray_ptr = gray_view.data();
        }

        std::vector<double> integral_f64(rows * cols);
        integral_image_into(gray_ptr, integral_f64.data(), PixelType::float64, PixelType::float64, {rows, cols});
        std::vector<float> integral_f32(rows * cols);
        for (std::size_t i = 0; i < rows * cols; ++i) {
            integral_f32[i] = static_cast<float>(integral_f64[i]);
        }

        std::vector<float> scales(scales_d.size());
        for (std::size_t i = 0; i < scales_d.size(); ++i) scales[i] = static_cast<float>(scales_d[i]);

        return model_.detect(integral_f32.data(), static_cast<int>(rows), static_cast<int>(cols),
                             scales, step_ratio, min_neighbor_number, intersection_score_threshold);
    }

private:
    Cascade model_;
};

// ---------------------------------------------------------------------------
// 4. ORB
// ---------------------------------------------------------------------------
WasmArray feature_orb_prepare(std::uintptr_t img_ptr, int img_dtype, const std::vector<double>& img_shape) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dtype, img_shape);
    if (iv.shape.size() != 2 || iv.shape[0] == 0 || iv.shape[1] == 0) {
        throw std::invalid_argument("ORB expects non-empty 2D image");
    }
    const PixelType pt = to_pixel_type(iv.dtype);
    const bool single = iv.dtype == WasmDType::Float32;
    WasmArray out = single ? WasmArray::create<float>(iv.shape) : WasmArray::create<double>(iv.shape);
    if (!orb_prepare(iv.ptr, out.bytes.data(), pt, iv.shape[0], iv.shape[1])) {
        throw std::invalid_argument("ORB input contains nonfinite or out-of-range values");
    }
    return out;
}

WasmArray feature_orb_reduce(std::uintptr_t img_ptr, int img_dtype, const std::vector<double>& img_shape,
                             int out_rows, int out_cols, const std::vector<double>& weights, bool legacy_zoom) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dtype, img_shape);
    if (iv.shape.size() != 2) throw std::invalid_argument("ORB octave image must be 2D");
    const bool single = iv.dtype == WasmDType::Float32;
    if (!single && iv.dtype != WasmDType::Float64) {
        throw std::invalid_argument("ORB octave image must be float32 or float64");
    }
    const std::size_t r = static_cast<std::size_t>(out_rows);
    const std::size_t c = static_cast<std::size_t>(out_cols);
    WasmArray out = single ? WasmArray::create<float>({r, c}) : WasmArray::create<double>({r, c});
    orb_reduce(iv.ptr, out.bytes.data(), single, iv.shape[0], iv.shape[1], r, c, weights, legacy_zoom);
    return out;
}

FeatureOrbOctaveResult feature_orb_detect_octave(std::uintptr_t img_ptr, int img_dtype, const std::vector<double>& img_shape,
                                                 int fast_n, double threshold, double harris_k) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dtype, img_shape);
    if (iv.shape.size() != 2) throw std::invalid_argument("ORB octave image must be 2D");
    const bool single = iv.dtype == WasmDType::Float32;
    if (!single && iv.dtype != WasmDType::Float64) {
        throw std::invalid_argument("ORB octave image must be float32 or float64");
    }
    const auto hw = gaussian_weights(1.0, 4, false);
    std::array<double, 9> harris_weights{};
    for (std::size_t i = 0; i < 9; ++i) harris_weights[i] = hw[i];

    auto octave = orb_detect_octave(iv.ptr, single, iv.shape[0], iv.shape[1],
                                    fast_n, threshold, harris_k, harris_weights);
    const std::size_t n = octave.points.size();
    WasmArray pts = octave.had_fast_peaks
        ? WasmArray::create<std::int32_t>({n, 2})
        : (single ? WasmArray::create<float>({n, 2}) : WasmArray::create<double>({n, 2}));
    WasmArray ori = single ? WasmArray::create<float>({n}) : WasmArray::create<double>({n});
    WasmArray resp = single ? WasmArray::create<float>({n}) : WasmArray::create<double>({n});
    if (octave.had_fast_peaks) {
        auto* p = pts.mut_ptr<std::int32_t>();
        for (std::size_t i = 0; i < n; ++i) {
            p[2 * i] = static_cast<std::int32_t>(octave.points[i].row);
            p[2 * i + 1] = static_cast<std::int32_t>(octave.points[i].col);
        }
    }
    if (single) {
        auto* o = ori.mut_ptr<float>();
        auto* r = resp.mut_ptr<float>();
        for (std::size_t i = 0; i < n; ++i) {
            o[i] = static_cast<float>(octave.points[i].orientation);
            r[i] = static_cast<float>(octave.points[i].response);
        }
    } else {
        auto* o = ori.mut_ptr<double>();
        auto* r = resp.mut_ptr<double>();
        for (std::size_t i = 0; i < n; ++i) {
            o[i] = octave.points[i].orientation;
            r[i] = octave.points[i].response;
        }
    }
    return {std::move(pts), std::move(ori), std::move(resp), octave.had_fast_peaks};
}

FeatureOrbExtractResult feature_orb_extract_octave(std::uintptr_t img_ptr, int img_dtype, const std::vector<double>& img_shape,
                                                   std::uintptr_t pts_ptr, int pts_dtype, const std::vector<double>& pts_shape,
                                                   std::uintptr_t ori_ptr, int ori_dtype, const std::vector<double>& ori_shape) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dtype, img_shape);
    auto pv = WasmInputView::from_wasm_heap(pts_ptr, pts_dtype, pts_shape);
    auto ov = WasmInputView::from_wasm_heap(ori_ptr, ori_dtype, ori_shape);
    const bool single = iv.dtype == WasmDType::Float32;
    if (iv.shape.size() != 2 || (!single && iv.dtype != WasmDType::Float64)) {
        throw std::invalid_argument("ORB octave image must be 2D float32 or float64");
    }
    if (pv.shape.size() != 2 || pv.shape[1] != 2 || ov.shape.size() != 1 || ov.shape[0] != pv.shape[0]) {
        throw std::invalid_argument("Invalid ORB keypoint/orientation shapes");
    }
    const std::size_t count = pv.shape[0];
    auto pts_f64 = view_as_const<double>(pv);
    OrbDescriptors res;
    if (single) {
        auto ori_f32 = view_as_const<float>(ov);
        res = orb_extract_octave(iv.ptr, true, iv.shape[0], iv.shape[1], pts_f64.data(), ori_f32.data(), count);
    } else {
        auto ori_f64 = view_as_const<double>(ov);
        res = orb_extract_octave(iv.ptr, false, iv.shape[0], iv.shape[1], pts_f64.data(), ori_f64.data(), count);
    }
    const std::size_t accepted = res.data.size() / orb_descriptor_size;
    WasmArray desc = WasmArray::from_vector(res.data, {accepted, orb_descriptor_size});
    WasmArray mask = WasmArray::create<bool>({res.mask.size()});
    if (!res.mask.empty()) {
        std::memcpy(mask.bytes.data(), res.mask.data(), res.mask.size());
    }
    return {std::move(desc), std::move(mask)};
}

// ---------------------------------------------------------------------------
// 5. SIFT
// ---------------------------------------------------------------------------
FeatureSiftResult feature_sift_detect(std::uintptr_t img_ptr, int img_dtype, const std::vector<double>& img_shape,
                                      int upsampling, int n_octaves, int n_scales, double sigma_min, double sigma_in,
                                      double c_dog, double c_edge, int n_bins, double lambda_ori, double c_max,
                                      double lambda_descr, int n_hist, int n_ori, bool describe) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dtype, img_shape);
    if (iv.shape.size() != 2) throw std::invalid_argument("SIFT expects a 2D image");
    const PixelType pt = to_pixel_type(iv.dtype);
    const SiftOptions opts{upsampling, n_octaves, n_scales, sigma_min, sigma_in,
                           c_dog, c_edge, n_bins, lambda_ori, c_max, lambda_descr, n_hist, n_ori};
    auto res = sift_detect(iv.ptr, static_cast<int>(iv.shape[0]), static_cast<int>(iv.shape[1]), pt, opts, describe);
    const std::size_t count = res.keypoints.size();
    WasmArray positions = WasmArray::create<double>({count, 2});
    WasmArray sigmas = WasmArray::create<double>({count});
    WasmArray orientations = WasmArray::create<double>({count});
    WasmArray scales = WasmArray::create<std::int32_t>({count});
    WasmArray octaves = WasmArray::create<std::int32_t>({count});
    auto* pos_p = positions.mut_ptr<double>();
    auto* sig_p = sigmas.mut_ptr<double>();
    auto* ori_p = orientations.mut_ptr<double>();
    auto* scl_p = scales.mut_ptr<std::int32_t>();
    auto* oct_p = octaves.mut_ptr<std::int32_t>();
    for (std::size_t i = 0; i < count; ++i) {
        const auto& k = res.keypoints[i];
        pos_p[2 * i] = k.row;
        pos_p[2 * i + 1] = k.col;
        sig_p[i] = k.sigma;
        ori_p[i] = k.orientation;
        scl_p[i] = static_cast<std::int32_t>(k.scale);
        oct_p[i] = static_cast<std::int32_t>(k.octave);
    }
    const std::size_t desc_cols = static_cast<std::size_t>(n_hist) * static_cast<std::size_t>(n_hist) * static_cast<std::size_t>(n_ori);
    WasmArray descriptors = describe
        ? WasmArray::from_vector(res.descriptors, {count, desc_cols})
        : WasmArray::create<std::uint8_t>({0, desc_cols});
    return {
        std::move(positions),
        std::move(sigmas),
        std::move(orientations),
        std::move(scales),
        std::move(octaves),
        std::move(descriptors),
        res.promoted_positions,
        res.multiple_orientations,
        res.descriptor_has_zero_norm,
    };
}

WasmArray feature_sift_extract(std::uintptr_t img_ptr, int img_dtype, const std::vector<double>& img_shape,
                               int upsampling, int n_octaves, int n_scales, double sigma_min, double sigma_in,
                               double c_dog, double c_edge, int n_bins, double lambda_ori, double c_max,
                               double lambda_descr, int n_hist, int n_ori,
                               std::uintptr_t kp_ptr, int kp_dtype, const std::vector<double>& kp_shape) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dtype, img_shape);
    auto kv = WasmInputView::from_wasm_heap(kp_ptr, kp_dtype, kp_shape);
    if (iv.shape.size() != 2) throw std::invalid_argument("SIFT expects a 2D image");
    if (kv.shape.size() != 2 || kv.shape[1] != 6) throw std::invalid_argument("SIFT stored keypoints must have 6 columns");

    const PixelType pt = to_pixel_type(iv.dtype);
    const SiftOptions opts{upsampling, n_octaves, n_scales, sigma_min, sigma_in,
                           c_dog, c_edge, n_bins, lambda_ori, c_max, lambda_descr, n_hist, n_ori};
    auto kp_data = view_as_const<double>(kv);
    std::vector<SiftKeypoint> keys;
    keys.reserve(kv.shape[0]);
    for (std::size_t i = 0; i < kv.shape[0]; ++i) {
        const double* r = kp_data.data() + i * 6;
        keys.push_back({r[0], r[1], r[2], r[3], static_cast<int>(r[4]), static_cast<int>(r[5])});
    }
    bool zero_norm = false;
    auto bytes = sift_extract(iv.ptr, static_cast<int>(iv.shape[0]), static_cast<int>(iv.shape[1]),
                              pt, opts, keys, &zero_norm);
    if (zero_norm) throw std::invalid_argument("SIFT requires nonzero finite descriptor norms");
    const std::size_t desc_cols = static_cast<std::size_t>(n_hist) * static_cast<std::size_t>(n_hist) * static_cast<std::size_t>(n_ori);
    return WasmArray::from_vector(bytes, {kv.shape[0], desc_cols});
}

// ---------------------------------------------------------------------------
// 6. Blob detectors (DoG, LoG, DoH)
// ---------------------------------------------------------------------------
WasmArray feature_blob_detect(std::uintptr_t img_ptr, int img_dtype, const std::vector<double>& img_shape,
                              int method_int, const std::vector<double>& scales_flat, bool scalar_sigma,
                              double normalization, bool has_thresh, double thresh,
                              bool has_thresh_rel, double thresh_rel, double overlap,
                              int border_r, int border_c) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dtype, img_shape);
    if (iv.shape.size() != 2 || iv.n == 0) throw std::invalid_argument("blob detector expects a non-empty 2D image");
    if (scales_flat.empty() || scales_flat.size() % 2 != 0) throw std::invalid_argument("invalid blob scales");

    WasmArray converted;
    const void* data_ptr = iv.ptr;
    PixelType pt = to_pixel_type(iv.dtype);
    if (iv.dtype != WasmDType::UInt8 && iv.dtype != WasmDType::Float32 && iv.dtype != WasmDType::Float64) {
        converted = as_float_normalized(iv, false);
        data_ptr = converted.bytes.data();
        pt = PixelType::float64;
    }

    std::vector<std::array<double, 2>> scales(scales_flat.size() / 2);
    for (std::size_t i = 0; i < scales.size(); ++i) {
        scales[i] = {scales_flat[2 * i], scales_flat[2 * i + 1]};
    }
    BlobDetectionOptions opts;
    opts.method = static_cast<BlobMethod>(method_int);
    opts.scales = std::move(scales);
    opts.dog_normalization = normalization;
    if (has_thresh) opts.threshold = thresh;
    if (has_thresh_rel) opts.threshold_relative = thresh_rel;
    opts.overlap = overlap;
    opts.exclude_border = {static_cast<std::size_t>(border_r), static_cast<std::size_t>(border_c)};

    auto res = blob_detect(data_ptr, iv.n, pt, iv.shape[0], iv.shape[1], opts);
    if (!res) {
        throw std::runtime_error("blob_detect rejected nonfinite or out-of-domain image values");
    }
    const std::size_t rows = res->size();
    const std::size_t cols = scalar_sigma ? 3 : 4;
    const bool use_f32 = rows > 0 && method_int != 2 && pt == PixelType::float32;
    if (use_f32) {
        WasmArray out = WasmArray::create<float>({rows, cols});
        auto* p = out.mut_ptr<float>();
        for (const auto& b : *res) {
            *p++ = static_cast<float>(b.row);
            *p++ = static_cast<float>(b.column);
            *p++ = static_cast<float>(b.sigma[0]);
            if (!scalar_sigma) *p++ = static_cast<float>(b.sigma[1]);
        }
        return out;
    }
    WasmArray out = WasmArray::create<double>({rows, cols});
    auto* p = out.mut_ptr<double>();
    for (const auto& b : *res) {
        *p++ = static_cast<double>(b.row);
        *p++ = static_cast<double>(b.column);
        *p++ = b.sigma[0];
        if (!scalar_sigma) *p++ = b.sigma[1];
    }
    return out;
}

// ---------------------------------------------------------------------------
// 7. Canny (with SIMD128 2D fast path)
// ---------------------------------------------------------------------------
namespace {

inline std::ptrdiff_t canny_border_index(std::ptrdiff_t x, std::size_t length,
                                         GaussianBorder mode) {
    const auto n = static_cast<std::ptrdiff_t>(length);
    if (x >= 0 && x < n) return x;
    if (mode == GaussianBorder::constant) return -1;
    if (mode == GaussianBorder::nearest) return std::clamp(x, std::ptrdiff_t{0}, n - 1);
    const auto period = 2 * n;
    x %= period;
    if (x < 0) x += period;
    return x < n ? x : period - 1 - x;
}

template <class T>
inline bool canny_keep_peak(const T* above, const T* middle, const T* below,
                            T dy, T dx) {
    const auto abs_y = std::abs(dy), abs_x = std::abs(dx);
    const bool same = (dy >= 0 && dx >= 0) || (dy <= 0 && dx <= 0);
    const bool vertical = same ? abs_y > abs_x : abs_y >= abs_x;
    const T* forward = same ? below : above;
    const T* backward = same ? above : below;
    const auto num = vertical ? abs_x : abs_y;
    const auto den = vertical ? abs_y : abs_x;
    const auto center = *middle;
    const double d_num = double(num), d_den = double(den);
    const double d_ctr = double(center), d_rem = d_den - d_num;
    const T along_forward = vertical ? forward[0] : middle[1];
    const T along_backward = vertical ? backward[0] : middle[-1];
    return (double(forward[1]) - d_ctr) * d_num +
               (double(along_forward) - d_ctr) * d_rem <= 0.0 &&
           (double(backward[-1]) - d_ctr) * d_num +
               (double(along_backward) - d_ctr) * d_rem <= 0.0;
}

inline void canny_connect_edges(std::uint8_t* states, std::size_t size, std::size_t cols) {
    if (std::find(states, states + size, std::uint8_t(2)) == states + size) return;
    std::vector<std::size_t> frontier;
    const auto promote = [&](std::size_t index) {
        if (states[index] == 2) {
            states[index] = 3;
            frontier.push_back(index);
        }
    };
    const auto visit = [&](std::size_t id) {
        promote(id - cols - 1);
        promote(id - cols);
        promote(id - cols + 1);
        promote(id - 1);
        promote(id + 1);
        promote(id + cols - 1);
        promote(id + cols);
        promote(id + cols + 1);
    };
    for (std::size_t i = cols + 1; i < size - cols - 1; ++i) {
        if (states[i] != 1) continue;
        visit(i);
        while (!frontier.empty()) {
            const auto next = frontier.back();
            frontier.pop_back();
            visit(next);
        }
    }
    for (std::size_t i = 0; i < size; ++i) states[i] &= 1;
}

template <class T>
void simd_convolve_rows_same_dir(const T* const* sources, T* dst, std::size_t n,
                                 const double* weights, std::size_t radius,
                                 bool, double cval) {
    const std::size_t taps = 2 * radius + 1;
    const double center_w = weights[radius];
    const T* center = sources[radius];
    std::size_t x = 0;
#ifdef __wasm_simd128__
    if constexpr (std::is_same_v<T, double>) {
        const v128_t vc = wasm_f64x2_splat(center_w);
        const v128_t vcval = wasm_f64x2_splat(cval);
        for (; n - x >= 2; x += 2) {
            v128_t sum = wasm_f64x2_mul(center ? wasm_v128_load(center + x) : vcval, vc);
            for (std::size_t j = 0; j < radius; ++j) {
                const T* lp = sources[j];
                const T* rp = sources[taps - 1 - j];
                const v128_t a = lp ? wasm_v128_load(lp + x) : vcval;
                const v128_t b = rp ? wasm_v128_load(rp + x) : vcval;
                const v128_t w = wasm_f64x2_splat(weights[j]);
                sum = wasm_f64x2_add(sum, wasm_f64x2_mul(wasm_f64x2_add(a, b), w));
            }
            wasm_v128_store(dst + x, sum);
        }
    } else if constexpr (std::is_same_v<T, float>) {
        const v128_t vc = wasm_f32x4_splat(static_cast<float>(center_w));
        const v128_t vcval = wasm_f32x4_splat(static_cast<float>(cval));
        for (; n - x >= 4; x += 4) {
            v128_t sum = wasm_f32x4_mul(center ? wasm_v128_load(center + x) : vcval, vc);
            for (std::size_t j = 0; j < radius; ++j) {
                const T* lp = sources[j];
                const T* rp = sources[taps - 1 - j];
                const v128_t a = lp ? wasm_v128_load(lp + x) : vcval;
                const v128_t b = rp ? wasm_v128_load(rp + x) : vcval;
                const v128_t w = wasm_f32x4_splat(static_cast<float>(weights[j]));
                sum = wasm_f32x4_add(sum, wasm_f32x4_mul(wasm_f32x4_add(a, b), w));
            }
            wasm_v128_store(dst + x, sum);
        }
    }
#endif
    for (; x < n; ++x) {
        const double cv = center ? double(center[x]) : cval;
        double sum = cv * center_w;
        for (std::size_t j = 0; j < radius; ++j) {
            const T* lp = sources[j];
            const T* rp = sources[taps - 1 - j];
            const double a = lp ? double(lp[x]) : cval;
            const double b = rp ? double(rp[x]) : cval;
            sum += (a + b) * weights[j];
        }
        dst[x] = static_cast<T>(sum);
    }
}

template <class T>
bool canny_simd_2d(const T* image, std::size_t rows, std::size_t cols,
                   const CannyOptions& opts, std::uint8_t* output) {
    const std::size_t size = rows * cols;
    const T limit = std::sqrt(std::numeric_limits<T>::max()) / T(64);
    std::size_t i = 0;
#ifdef __wasm_simd128__
    if constexpr (std::is_same_v<T, double>) {
        const v128_t bound = wasm_f64x2_splat(limit);
        for (; size - i >= 2; i += 2) {
            const v128_t values = wasm_f64x2_abs(wasm_v128_load(image + i));
            if (!wasm_i64x2_all_true(wasm_f64x2_le(values, bound))) return false;
        }
    } else if constexpr (std::is_same_v<T, float>) {
        const v128_t bound = wasm_f32x4_splat(limit);
        for (; size - i >= 4; i += 4) {
            const v128_t values = wasm_f32x4_abs(wasm_v128_load(image + i));
            if (!wasm_i32x4_all_true(wasm_f32x4_le(values, bound))) return false;
        }
    }
#endif
    for (; i < size; ++i) {
        if (!(std::abs(image[i]) <= limit)) return false;
    }
    if (rows < 3 || cols < 3) {
        if (size != 0) std::fill_n(output, size, std::uint8_t(0));
        return true;
    }

    const int workers = slimcv::detail::active_workers(size);
    const std::size_t taps = opts.weights.size();
    const std::size_t radius = taps / 2;
    const double* weights = opts.weights.data();
    const double center_w = weights[radius];
    const std::size_t left = std::min(radius, cols);
    const std::size_t right = cols > radius ? cols - radius : 0;

    const std::size_t b_rows = std::min(rows, taps);
    const std::size_t b_cols = std::min(cols, taps);
    std::vector<T> bleed;
    if (opts.constant_bleed) {
        constexpr T eps = std::numeric_limits<T>::epsilon();
        constexpr PixelType target = std::is_same_v<T, float> ? PixelType::float32 : PixelType::float64;
        const std::size_t b_size = b_rows * b_cols;
        const std::vector<T> ones(b_size, T(1));
        bleed.resize(b_size);
        const std::vector<GaussianPass> passes = {
            {0, opts.weights, opts.border, opts.cval},
            {1, opts.weights, opts.border, opts.cval},
        };
        gaussian_nd_into(ones.data(), bleed.data(), target, target, {b_rows, b_cols}, passes);
        for (T& value : bleed) value += eps;
    }
    const auto compact_coord = [radius](std::size_t x, std::size_t extent, std::size_t compact) {
        if (extent == compact || x < radius) return x;
        return x < extent - radius ? radius : compact - (extent - x);
    };

    const float low_cutoff = float(opts.low) == 0 ? 1e-14F : float(opts.low);
    const double high = double(T(opts.high));
    std::fill_n(output, cols, std::uint8_t(0));
    std::fill_n(output + size - cols, cols, std::uint8_t(0));

    slimcv::detail::partition(rows - 2, workers,
                                [&](std::size_t begin, std::size_t end, std::size_t) {
        if (begin == end) return;

        thread_local std::vector<T> temp_row;
        thread_local std::vector<T> smooth_ring;
        thread_local std::vector<T> mag_ring;
        thread_local std::vector<T> vert_row;
        thread_local std::vector<T> horiz_row;
        thread_local std::vector<const T*> sources;
        temp_row.resize(cols);
        smooth_ring.resize(3 * cols);
        mag_ring.resize(3 * cols);
        vert_row.resize(cols);
        horiz_row.resize(cols);
        sources.resize(taps);

        const auto smooth_row = [&](std::size_t y) {
            return smooth_ring.data() + (y % 3) * cols;
        };
        const auto mag_row = [&](std::size_t y) {
            return mag_ring.data() + (y % 3) * cols;
        };
        const auto make_smooth_row = [&](std::size_t y) {
            const auto sy = static_cast<std::ptrdiff_t>(y);
            for (std::size_t k = 0; k < taps; ++k) {
                const auto offset = static_cast<std::ptrdiff_t>(k) -
                                    static_cast<std::ptrdiff_t>(radius);
                const auto source_y = canny_border_index(sy + offset, rows, opts.border);
                sources[k] = source_y < 0 ? nullptr : image + std::size_t(source_y) * cols;
            }
            T* const row = temp_row.data();
            T* const dst = smooth_row(y);
            simd_convolve_rows_same_dir(sources.data(), row, cols, weights, radius, true, opts.cval);

            const T* const bw = opts.constant_bleed
                ? bleed.data() + compact_coord(y, rows, b_rows) * b_cols
                : nullptr;
            const auto border_px = [&](std::size_t x) {
                double sum = double(row[x]) * center_w;
                const auto sx = static_cast<std::ptrdiff_t>(x);
                for (std::size_t j = 0; j < radius; ++j) {
                    const auto d = static_cast<std::ptrdiff_t>(radius - j);
                    const auto lo = canny_border_index(sx - d, cols, opts.border);
                    const auto hi = canny_border_index(sx + d, cols, opts.border);
                    const double a = lo < 0 ? opts.cval : double(row[lo]);
                    const double b = hi < 0 ? opts.cval : double(row[hi]);
                    sum += (a + b) * weights[j];
                }
                const T value = static_cast<T>(sum);
                dst[x] = bw ? value / bw[compact_coord(x, cols, b_cols)] : value;
            };
            for (std::size_t x = 0; x < left; ++x) border_px(x);
            if (left < right) {
                for (std::size_t j = 0; j < radius; ++j) {
                    const std::size_t dist = radius - j;
                    sources[j] = row + (left - dist);
                    sources[taps - 1 - j] = row + (left + dist);
                }
                sources[radius] = row + left;
                simd_convolve_rows_same_dir(sources.data(), dst + left, right - left,
                                            weights, radius, false, 0.0);
                if (bw) {
                    const T mid_w = bw[radius];
                    const T inv_mid_w = T(1) / mid_w;
                    std::size_t x = left;
#ifdef __wasm_simd128__
                    if constexpr (std::is_same_v<T, double>) {
                        const v128_t scale = wasm_f64x2_splat(inv_mid_w);
                        for (; right - x >= 2; x += 2) {
                            wasm_v128_store(dst + x, wasm_f64x2_mul(wasm_v128_load(dst + x), scale));
                        }
                    } else if constexpr (std::is_same_v<T, float>) {
                        const v128_t scale = wasm_f32x4_splat(inv_mid_w);
                        for (; right - x >= 4; x += 4) {
                            wasm_v128_store(dst + x, wasm_f32x4_mul(wasm_v128_load(dst + x), scale));
                        }
                    }
#endif
                    for (; x < right; ++x) dst[x] *= inv_mid_w;
                }
            }
            for (std::size_t x = std::max(left, right); x < cols; ++x) border_px(x);
        };

        const std::size_t first = begin + 1;
        std::size_t next_smooth = begin == 0 ? 0 : begin - 1;
        T* const v = vert_row.data();
        T* const h = horiz_row.data();
        for (std::size_t y = begin; y <= end + 1; ++y) {
            const std::size_t above_y = y == 0 ? 0 : y - 1;
            const std::size_t below_y = std::min(y + 1, rows - 1);
            for (; next_smooth <= below_y; ++next_smooth) make_smooth_row(next_smooth);

            const T* const above = smooth_row(above_y);
            const T* const middle = smooth_row(y);
            const T* const below = smooth_row(below_y);
            T* const m = mag_row(y);
            const bool emit = y > first;
            const T* const mag_above = emit ? mag_row(y - 2) : nullptr;
            const T* const mag_middle = emit ? mag_row(y - 1) : nullptr;
            std::uint8_t* const dst = emit ? output + (y - 1) * cols : nullptr;
            if (emit) {
                dst[0] = 0;
                dst[cols - 1] = 0;
            }

            const auto write_nms = [&](std::size_t x, T dy, T dx) {
                const T center = mag_middle[x];
                if (center > T(0) && center >= T(low_cutoff) &&
                    canny_keep_peak(mag_above + x, mag_middle + x, m + x, dy, dx)) {
                    dst[x] = double(center) >= high ? std::uint8_t(1) : std::uint8_t(2);
                } else {
                    dst[x] = 0;
                }
            };
            T pending_v = T(0);
            T pending_h = T(0);
            const auto consume_gradients = [&](std::size_t x, std::size_t count) {
                if (!emit) return;
                // The final lane needs the next magnitude before its gradients can be used.
                if (x > 1) write_nms(x - 1, pending_v, pending_h);
                const std::size_t last = x + count - 1;
                for (std::size_t j = std::max(x, std::size_t(1)); j < last; ++j) {
                    write_nms(j, v[j], h[j]);
                }
                if (last != 0 && last < cols - 1) {
                    pending_v = v[last];
                    pending_h = h[last];
                }
            };
            const auto sobel_scalar = [&](std::size_t x, std::size_t l, std::size_t r) {
                const double vl = double(below[l]) - double(above[l]);
                const double vm = double(below[x]) - double(above[x]);
                const double vr = double(below[r]) - double(above[r]);
                const T vv = T(2.0 * vm + (vl + vr));
                const double ha = double(above[r]) - double(above[l]);
                const double hm = double(middle[r]) - double(middle[l]);
                const double hb = double(below[r]) - double(below[l]);
                const T hh = T(2.0 * hm + (ha + hb));
                m[x] = std::sqrt(T(vv * vv) + T(hh * hh));
                consume_gradients(x, 1);
                v[x] = vv;
                h[x] = hh;
            };

            sobel_scalar(0, 0, 1);
            std::size_t x = 1;
#ifdef __wasm_simd128__
            if constexpr (std::is_same_v<T, double>) {
                const v128_t two = wasm_f64x2_splat(2.0);
                for (; cols - 1 - x >= 2; x += 2) {
                    const v128_t al = wasm_v128_load(above + x - 1);
                    const v128_t am = wasm_v128_load(above + x);
                    const v128_t ar = wasm_v128_load(above + x + 1);
                    const v128_t ml = wasm_v128_load(middle + x - 1);
                    const v128_t mr = wasm_v128_load(middle + x + 1);
                    const v128_t bl = wasm_v128_load(below + x - 1);
                    const v128_t bm = wasm_v128_load(below + x);
                    const v128_t br = wasm_v128_load(below + x + 1);
                    const v128_t vv = wasm_f64x2_add(
                        wasm_f64x2_mul(two, wasm_f64x2_sub(bm, am)),
                        wasm_f64x2_add(wasm_f64x2_sub(bl, al), wasm_f64x2_sub(br, ar)));
                    const v128_t hh = wasm_f64x2_add(
                        wasm_f64x2_mul(two, wasm_f64x2_sub(mr, ml)),
                        wasm_f64x2_add(wasm_f64x2_sub(ar, al), wasm_f64x2_sub(br, bl)));
                    const v128_t mm = wasm_f64x2_sqrt(
                        wasm_f64x2_add(wasm_f64x2_mul(vv, vv), wasm_f64x2_mul(hh, hh)));
                    wasm_v128_store(m + x, mm);
                    consume_gradients(x, 2);
                    wasm_v128_store(v + x, vv);
                    wasm_v128_store(h + x, hh);
                }
            } else if constexpr (std::is_same_v<T, float>) {
                const v128_t two = wasm_f32x4_splat(2.0f);
                for (; cols - 1 - x >= 4; x += 4) {
                    const v128_t al = wasm_v128_load(above + x - 1);
                    const v128_t am = wasm_v128_load(above + x);
                    const v128_t ar = wasm_v128_load(above + x + 1);
                    const v128_t ml = wasm_v128_load(middle + x - 1);
                    const v128_t mr = wasm_v128_load(middle + x + 1);
                    const v128_t bl = wasm_v128_load(below + x - 1);
                    const v128_t bm = wasm_v128_load(below + x);
                    const v128_t br = wasm_v128_load(below + x + 1);
                    const v128_t vv = wasm_f32x4_add(
                        wasm_f32x4_mul(two, wasm_f32x4_sub(bm, am)),
                        wasm_f32x4_add(wasm_f32x4_sub(bl, al), wasm_f32x4_sub(br, ar)));
                    const v128_t hh = wasm_f32x4_add(
                        wasm_f32x4_mul(two, wasm_f32x4_sub(mr, ml)),
                        wasm_f32x4_add(wasm_f32x4_sub(ar, al), wasm_f32x4_sub(br, bl)));
                    const v128_t mm = wasm_f32x4_sqrt(
                        wasm_f32x4_add(wasm_f32x4_mul(vv, vv), wasm_f32x4_mul(hh, hh)));
                    wasm_v128_store(m + x, mm);
                    consume_gradients(x, 4);
                    wasm_v128_store(v + x, vv);
                    wasm_v128_store(h + x, hh);
                }
            }
#endif
            for (; x < cols - 1; ++x) sobel_scalar(x, x - 1, x + 1);
            sobel_scalar(cols - 1, cols - 2, cols - 1);
        }
    });

    canny_connect_edges(output, size, cols);
    return true;
}

} // namespace

WasmArray feature_canny(std::uintptr_t img_ptr, int img_dtype, const std::vector<double>& img_shape,
                        std::uintptr_t mask_ptr, int mask_dtype, const std::vector<double>& mask_shape,
                        double sigma, bool has_low, double low, bool has_high, double high,
                        bool use_quantiles, const std::string& mode_str, double cval) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dtype, img_shape);
    if (iv.shape.size() != 2 || iv.n == 0) throw std::invalid_argument("canny expects a non-empty 2D image");

    ConstTypedView<std::uint8_t> mask_view;
    const std::uint8_t* mask_data = nullptr;
    if (mask_ptr != 0 && mask_dtype >= 0) {
        auto mv = WasmInputView::from_wasm_heap(mask_ptr, mask_dtype, mask_shape);
        if (mv.shape != iv.shape) throw std::invalid_argument("mask shape must match image shape");
        if (mv.dtype == WasmDType::Bool || mv.dtype == WasmDType::UInt8) {
            mask_data = mv.as_typed<std::uint8_t>();
        } else {
            mask_view = view_as_const<std::uint8_t>(mv);
            mask_data = mask_view.data();
        }
    }

    double divisor = 1.0;
    if (!use_quantiles) {
        switch (iv.dtype) {
            case WasmDType::UInt8: divisor = 255.0; break;
            case WasmDType::Int8: divisor = 127.0; break;
            case WasmDType::UInt16: divisor = 65535.0; break;
            case WasmDType::Int16: divisor = 32767.0; break;
            case WasmDType::UInt32: divisor = 4294967295.0; break;
            case WasmDType::Int32: divisor = 2147483647.0; break;
            default: divisor = 1.0; break;
        }
    }

    WasmArray converted;
    const void* src_ptr = iv.ptr;
    PixelType pt = to_pixel_type(iv.dtype);
    if (iv.dtype == WasmDType::UInt64 || iv.dtype == WasmDType::Int64) {
        converted = as_float_normalized(iv, false);
        src_ptr = converted.bytes.data();
        pt = PixelType::float64;
        divisor = 1.0;
    }

    const double low_val = has_low ? (use_quantiles ? low : low / divisor) : 0.1;
    const double high_val = has_high ? (use_quantiles ? high : high / divisor) : 0.2;
    if (low_val > high_val) throw std::invalid_argument("low_threshold must be <= high_threshold");
    if (use_quantiles && (low_val < 0.0 || high_val > 1.0)) {
        throw std::invalid_argument("quantile thresholds must be in [0, 1]");
    }

    CannyOptions opts;
    if (sigma > 1e-15) {
        opts.weights = gaussian_weights(sigma, static_cast<int>(4.0 * sigma + 0.5), false);
    }
    opts.border = parse_border(mode_str);
    opts.cval = cval;
    opts.low = low_val;
    opts.high = high_val;
    opts.quantiles = use_quantiles;
    opts.wide_quantile = use_quantiles;
    opts.constant_bleed = (mode_str == "constant");

    WasmArray out = WasmArray::create<bool>(iv.shape);
    if (!mask_data && !use_quantiles && !opts.weights.empty() &&
        opts.weights.size() <= 2 * canny_max_radius + 1 &&
        iv.shape[0] >= 3 && iv.shape[1] >= 3 &&
        iv.shape[0] <= canny_max_pixels / iv.shape[1] &&
        (opts.border == GaussianBorder::constant ||
         opts.border == GaussianBorder::nearest ||
         opts.border == GaussianBorder::reflect) &&
        std::isfinite(cval) && (opts.border != GaussianBorder::constant || (cval >= 0.0 && cval <= 1.0)) &&
        std::max(std::abs(low_val), std::abs(high_val)) <= std::numeric_limits<float>::max()) {
        if (pt == PixelType::float64 &&
            canny_simd_2d(static_cast<const double*>(src_ptr), iv.shape[0], iv.shape[1],
                          opts, out.mut_ptr<std::uint8_t>())) {
            return out;
        }
        if (pt == PixelType::float32 &&
            canny_simd_2d(static_cast<const float*>(src_ptr), iv.shape[0], iv.shape[1],
                          opts, out.mut_ptr<std::uint8_t>())) {
            return out;
        }
    }
    if (!canny_into(src_ptr, pt, mask_data, iv.shape[0], iv.shape[1], opts, out.mut_ptr<std::uint8_t>())) {
        throw std::invalid_argument("canny rejected invalid parameters or nonfinite image");
    }
    return out;
}

// ---------------------------------------------------------------------------
// 8. Corner detectors: FAST, Moravec, Orientations, Harris/ShiTomasi/Foerstner, Kitchen-Rosenfeld
// ---------------------------------------------------------------------------
WasmArray feature_corner_fast(std::uintptr_t img_ptr, int img_dtype, const std::vector<double>& img_shape,
                              int n, double threshold) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dtype, img_shape);
    if (iv.shape.size() != 2) throw std::invalid_argument("corner_fast expects a 2D image");
    const std::size_t rows = iv.shape[0], cols = iv.shape[1];
    if (iv.dtype == WasmDType::UInt8 && corner_fast_shape_supported(rows, cols)) {
        WasmArray out = WasmArray::create<double>(iv.shape);
        if (corner_fast_u8_into(iv.as_typed<std::uint8_t>(), rows, cols, n, threshold, out.mut_ptr<double>())) {
            return out;
        }
    }
    if (iv.dtype == WasmDType::Float32 && corner_fast_shape_supported(rows, cols)) {
        WasmArray out = WasmArray::create<float>(iv.shape);
        if (corner_fast_f32_into(iv.as_typed<float>(), rows, cols, n, static_cast<float>(threshold), out.mut_ptr<float>())) {
            return out;
        }
    }
    WasmArray f64 = as_float_normalized(iv, false);
    WasmArray out = WasmArray::create<double>(iv.shape);
    if (corner_fast_shape_supported(rows, cols) &&
        corner_fast_f64_into(f64.ptr<double>(), rows, cols, n, threshold, out.mut_ptr<double>())) {
        return out;
    }
    // General fallback for larger images (> 4M elements) or edge cases
    const int bres[16][2] = {
        {-3, 0}, {-3, 1}, {-2, 2}, {-1, 3}, {0, 3}, {1, 3}, {2, 2}, {3, 1},
        {3, 0}, {3, -1}, {2, -2}, {1, -3}, {0, -3}, {-1, -3}, {-2, -2}, {-3, -1}
    };
    const double* src = f64.ptr<double>();
    double* dst = out.mut_ptr<double>();
    std::fill_n(dst, rows * cols, 0.0);
    if (rows >= 7 && cols >= 7) {
        for (std::size_t r = 3; r < rows - 3; ++r) {
            for (std::size_t c = 3; c < cols - 3; ++c) {
                const double center = src[r * cols + c];
                const double lo = center - threshold;
                const double hi = center + threshold;
                int b_mask = 0, d_mask = 0;
                double vals[16];
                for (int k = 0; k < 16; ++k) {
                    const double v = src[(r + bres[k][0]) * cols + (c + bres[k][1])];
                    vals[k] = v;
                    if (v > hi) b_mask |= (1 << k);
                    if (v < lo) d_mask |= (1 << k);
                }
                const int b2 = b_mask | (b_mask << 16);
                const int d2 = d_mask | (d_mask << 16);
                auto has_run = [&](int m2) -> bool {
                    int run = 0;
                    for (int k = 0; k < 32; ++k) {
                        if (m2 & (1 << k)) {
                            if (++run >= n) return true;
                        } else {
                            run = 0;
                        }
                    }
                    return false;
                };
                if (has_run(b2) || has_run(d2)) {
                    double score = 0.0;
                    for (int k = 0; k < 16; ++k) {
                        double diff = std::abs(center - vals[k]) - threshold;
                        if (diff > 0.0) score += diff;
                    }
                    dst[r * cols + c] = score;
                }
            }
        }
    }
    return out;
}

WasmArray feature_corner_moravec(std::uintptr_t img_ptr, int img_dtype, const std::vector<double>& img_shape,
                                 int window_size) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dtype, img_shape);
    if (iv.shape.size() != 2) throw std::invalid_argument("corner_moravec expects a 2D image");
    if (window_size < 1) throw std::invalid_argument("window_size must be >= 1");
    const std::size_t rows = iv.shape[0], cols = iv.shape[1];
    WasmArray out = WasmArray::create<double>(iv.shape);
    if (iv.dtype == WasmDType::UInt8 && corner_moravec_shape_supported(rows, cols, window_size)) {
        if (corner_moravec_u8_into(iv.as_typed<std::uint8_t>(), rows, cols, window_size, out.mut_ptr<double>())) {
            return out;
        }
    }
    WasmArray f64 = as_float_normalized(iv, false);
    const double* src = f64.ptr<double>();
    double* dst = out.mut_ptr<double>();
    std::fill_n(dst, rows * cols, 0.0);
    const std::size_t r_pad = static_cast<std::size_t>(2 * window_size);
    if (rows > 2 * r_pad && cols > 2 * r_pad) {
        const int dirs[8][2] = {{-1,-1},{-1,0},{-1,1},{0,-1},{0,1},{1,-1},{1,0},{1,1}};
        for (std::size_t r = r_pad; r < rows - r_pad; ++r) {
            for (std::size_t c = r_pad; c < cols - r_pad; ++c) {
                double best = std::numeric_limits<double>::infinity();
                for (int d = 0; d < 8; ++d) {
                    const int dr = dirs[d][0], dc = dirs[d][1];
                    double ssd = 0.0;
                    for (int wy = -window_size; wy <= window_size; ++wy) {
                        for (int wx = -window_size; wx <= window_size; ++wx) {
                            const double a = src[(r + wy) * cols + (c + wx)];
                            const double b = src[(r + wy + dr) * cols + (c + wx + dc)];
                            const double diff = a - b;
                            ssd += diff * diff;
                        }
                    }
                    if (ssd < best) best = ssd;
                }
                dst[r * cols + c] = best;
            }
        }
    }
    return out;
}

WasmArray feature_corner_orientations(std::uintptr_t img_ptr, int img_dtype, const std::vector<double>& img_shape,
                                      std::uintptr_t crn_ptr, int crn_dtype, const std::vector<double>& crn_shape,
                                      std::uintptr_t msk_ptr, int msk_dtype, const std::vector<double>& msk_shape) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dtype, img_shape);
    auto cv = WasmInputView::from_wasm_heap(crn_ptr, crn_dtype, crn_shape);
    auto mv = WasmInputView::from_wasm_heap(msk_ptr, msk_dtype, msk_shape);
    if (iv.shape.size() != 2) throw std::invalid_argument("corner_orientations expects 2D image");
    if (cv.shape.size() != 2 || cv.shape[1] != 2) throw std::invalid_argument("corners must have shape (N, 2)");
    if (mv.shape.size() != 2 || mv.shape[0] != mv.shape[1] || mv.shape[0] % 2 == 0) {
        throw std::invalid_argument("mask must be a square 2D array with odd extent");
    }

    const std::size_t rows = iv.shape[0], cols = iv.shape[1];
    const std::size_t n_corners = cv.shape[0];
    const std::size_t m_ext = mv.shape[0];

    ConstTypedView<std::int32_t> corners_i32;
    std::vector<std::intptr_t> corners_owned;
    const std::intptr_t* corners_ptr = nullptr;
    if constexpr (sizeof(std::intptr_t) == sizeof(std::int32_t)) {
        corners_i32 = view_as_const<std::int32_t>(cv);
        corners_ptr = reinterpret_cast<const std::intptr_t*>(corners_i32.data());
    } else {
        auto crn64 = view_as_const<std::int64_t>(cv);
        corners_owned.resize(cv.n);
        for (std::size_t i = 0; i < cv.n; ++i) corners_owned[i] = static_cast<std::intptr_t>(crn64[i]);
        corners_ptr = corners_owned.data();
    }
    ConstTypedView<std::uint8_t> mask_view;
    const std::uint8_t* mask_ptr = nullptr;
    if (mv.dtype == WasmDType::Bool || mv.dtype == WasmDType::UInt8) {
        mask_ptr = mv.as_typed<std::uint8_t>();
    } else {
        mask_view = view_as_const<std::uint8_t>(mv);
        mask_ptr = mask_view.data();
    }

    if (corner_orientations_shape_supported(rows, cols, n_corners, m_ext)) {
        if (iv.dtype == WasmDType::UInt8) {
            WasmArray out = WasmArray::create<double>({n_corners});
            if (corner_orientations_u8_into(iv.as_typed<std::uint8_t>(), rows, cols,
                    corners_ptr, n_corners, mask_ptr, m_ext, out.mut_ptr<double>())) {
                return out;
            }
        } else if (iv.dtype == WasmDType::Float32) {
            WasmArray out = WasmArray::create<float>({n_corners});
            if (corner_orientations_f32_into(iv.as_typed<float>(), rows, cols,
                    corners_ptr, n_corners, mask_ptr, m_ext, out.mut_ptr<float>())) {
                return out;
            }
        } else if (iv.dtype == WasmDType::Float64) {
            WasmArray out = WasmArray::create<double>({n_corners});
            if (corner_orientations_f64_into(iv.as_typed<double>(), rows, cols,
                    corners_ptr, n_corners, mask_ptr, m_ext, out.mut_ptr<double>())) {
                return out;
            }
        }
    }

    // General zero-padded fallback for border corners or non-u8/f32/f64 dtypes
    WasmArray f64 = as_float_normalized(iv, false);
    const double* img = f64.ptr<double>();
    WasmArray out = WasmArray::create<double>({n_corners});
    double* dst = out.mut_ptr<double>();
    const int rad = static_cast<int>(m_ext / 2);
    for (std::size_t i = 0; i < n_corners; ++i) {
        const std::ptrdiff_t cr = corners_ptr[2 * i];
        const std::ptrdiff_t cc = corners_ptr[2 * i + 1];
        double m01 = 0.0, m10 = 0.0;
        for (int dr = -rad; dr <= rad; ++dr) {
            const std::ptrdiff_t rr = cr + dr;
            if (rr < 0 || rr >= static_cast<std::ptrdiff_t>(rows)) continue;
            for (int dc = -rad; dc <= rad; ++dc) {
                const std::ptrdiff_t cc2 = cc + dc;
                if (cc2 < 0 || cc2 >= static_cast<std::ptrdiff_t>(cols)) continue;
                if (!mask_ptr[static_cast<std::size_t>(dr + rad) * m_ext + static_cast<std::size_t>(dc + rad)]) continue;
                const double val = img[static_cast<std::size_t>(rr) * cols + static_cast<std::size_t>(cc2)];
                m10 += static_cast<double>(dc) * val;
                m01 += static_cast<double>(dr) * val;
            }
        }
        dst[i] = std::atan2(m01, m10);
    }
    return out;
}

WasmArray feature_corner_kitchen_rosenfeld(std::uintptr_t img_ptr, int img_dtype, const std::vector<double>& img_shape,
                                            const std::string& mode0, const std::string& mode1, double cval) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dtype, img_shape);
    if (iv.shape.size() != 2) throw std::invalid_argument("corner_kitchen_rosenfeld expects 2D image");
    const std::array<GaussianBorder, 2> borders{parse_border(mode0), parse_border(mode1)};
    const PixelType pt = to_pixel_type(iv.dtype);
    const bool single = iv.dtype == WasmDType::Float32;
    WasmArray out = single ? WasmArray::create<float>(iv.shape) : WasmArray::create<double>(iv.shape);
    if (!kitchen_rosenfeld_into(iv.ptr, out.bytes.data(), pt, iv.shape[0], iv.shape[1], borders, cval)) {
        throw std::invalid_argument("corner_kitchen_rosenfeld rejected nonfinite or unsafe image");
    }
    return out;
}

// ---------------------------------------------------------------------------
// 9. Structure tensor, Corner response, Symmetric eigenvalues, Hessian, Shape index
// ---------------------------------------------------------------------------
std::vector<WasmArray> feature_structure_tensor(std::uintptr_t img_ptr, int img_dtype, const std::vector<double>& img_shape,
                                                const std::vector<double>& sigmas, const std::vector<std::string>& modes,
                                                double cval, bool xy) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dtype, img_shape);
    const std::size_t ndim = iv.shape.size();
    if (ndim < 2 || ndim > 5) throw std::invalid_argument("structure_tensor expects 2D..5D image");
    if (sigmas.size() != ndim || modes.size() != ndim) {
        throw std::invalid_argument("sigmas and modes must match image ndim");
    }
    std::vector<GaussianBorder> borders(ndim);
    std::vector<GaussianPass> smoothing;
    for (std::size_t axis = 0; axis < ndim; ++axis) {
        borders[axis] = parse_border(modes[axis]);
        if (sigmas[axis] > 1e-15) {
            const int radius = static_cast<int>(4.0 * sigmas[axis] + 0.5);
            GaussianPass pass;
            pass.axis = axis;
            pass.border = borders[axis];
            pass.cval = cval;
            pass.weights = gaussian_weights(sigmas[axis], radius, false);
            smoothing.push_back(std::move(pass));
        }
    }
    const PixelType pt = to_pixel_type(iv.dtype);
    const bool single = iv.dtype == WasmDType::Float32;
    const std::size_t n_fields = ndim * (ndim + 1) / 2;
    std::vector<WasmArray> storage;
    storage.reserve(n_fields);
    std::vector<void*> ptrs(n_fields);
    for (std::size_t i = 0; i < n_fields; ++i) {
        storage.push_back(single ? WasmArray::create<float>(iv.shape) : WasmArray::create<double>(iv.shape));
        ptrs[i] = storage.back().bytes.data();
    }
    if (!structure_tensor_into(iv.ptr, pt, ptrs.data(), iv.shape, smoothing, borders, cval, xy)) {
        throw std::invalid_argument("structure_tensor rejected nonfinite or unsafe image");
    }
    return storage;
}

std::vector<WasmArray> feature_corner_response_from_tensor(std::uintptr_t f0_ptr, int f0_dtype, const std::vector<double>& f0_shape,
                                                           std::uintptr_t f1_ptr, int f1_dtype, const std::vector<double>& f1_shape,
                                                           std::uintptr_t f2_ptr, int f2_dtype, const std::vector<double>& f2_shape,
                                                           int method_int, double param) {
    auto v0 = WasmInputView::from_wasm_heap(f0_ptr, f0_dtype, f0_shape);
    auto v1 = WasmInputView::from_wasm_heap(f1_ptr, f1_dtype, f1_shape);
    auto v2 = WasmInputView::from_wasm_heap(f2_ptr, f2_dtype, f2_shape);
    if (v0.shape != v1.shape || v0.shape != v2.shape || v0.dtype != v1.dtype || v0.dtype != v2.dtype) {
        throw std::invalid_argument("corner_response expects homogeneous tensor fields");
    }
    const bool single = v0.dtype == WasmDType::Float32;
    const std::array<const void*, 3> ptrs{v0.ptr, v1.ptr, v2.ptr};
    std::vector<WasmArray> outs;
    outs.push_back(single ? WasmArray::create<float>(v0.shape) : WasmArray::create<double>(v0.shape));
    void* second_ptr = nullptr;
    if (method_int == 3) {
        outs.push_back(single ? WasmArray::create<float>(v0.shape) : WasmArray::create<double>(v0.shape));
        second_ptr = outs[1].bytes.data();
    }
    if (!corner_response_into(ptrs.data(), outs[0].bytes.data(), second_ptr, v0.n, single,
                              static_cast<CornerResponse>(method_int), param, false)) {
        throw std::invalid_argument("corner_response rejected nonfinite or unsafe arithmetic");
    }
    return outs;
}

namespace {

#ifdef __wasm_simd128__
template <class T>
struct CornerFastSimd {
    static v128_t splat(T value) {
        if constexpr (std::is_same_v<T, double>) return wasm_f64x2_splat(value);
        else return wasm_f32x4_splat(value);
    }

    static v128_t add(v128_t a, v128_t b) {
        if constexpr (std::is_same_v<T, double>) return wasm_f64x2_add(a, b);
        else return wasm_f32x4_add(a, b);
    }

    static v128_t sub(v128_t a, v128_t b) {
        if constexpr (std::is_same_v<T, double>) return wasm_f64x2_sub(a, b);
        else return wasm_f32x4_sub(a, b);
    }

    static v128_t mul(v128_t a, v128_t b) {
        if constexpr (std::is_same_v<T, double>) return wasm_f64x2_mul(a, b);
        else return wasm_f32x4_mul(a, b);
    }

    static v128_t div(v128_t a, v128_t b) {
        if constexpr (std::is_same_v<T, double>) return wasm_f64x2_div(a, b);
        else return wasm_f32x4_div(a, b);
    }

    static v128_t sqrt(v128_t a) {
        if constexpr (std::is_same_v<T, double>) return wasm_f64x2_sqrt(a);
        else return wasm_f32x4_sqrt(a);
    }

    static v128_t eq(v128_t a, v128_t b) {
        if constexpr (std::is_same_v<T, double>) return wasm_f64x2_eq(a, b);
        else return wasm_f32x4_eq(a, b);
    }

    static v128_t within(v128_t value, v128_t bound) {
        if constexpr (std::is_same_v<T, double>) {
            return wasm_f64x2_le(wasm_f64x2_abs(value), bound);
        } else {
            return wasm_f32x4_le(wasm_f32x4_abs(value), bound);
        }
    }

    static bool all(v128_t mask) {
        if constexpr (std::is_same_v<T, double>) return wasm_i64x2_all_true(mask);
        else return wasm_i32x4_all_true(mask);
    }
};
#endif

template <class T>
bool corner_detector_2d_fast(const T* input, std::size_t rows, std::size_t cols,
                             double sigma0, double sigma1, int method_int, double param,
                             T* out0, T* out1) {
    if (rows < 3 || cols < 3 || sigma0 < 0.0 || sigma1 < 0.0) return false;
    if (!std::isfinite(sigma0) || !std::isfinite(sigma1)) return false;
    if ((method_int == 0 || method_int == 1) &&
        (!std::isfinite(param) ||
         (std::is_same_v<T, float> && std::abs(param) > std::numeric_limits<float>::max()))) {
        return false;
    }

    constexpr std::size_t kTileCols = 256;
    constexpr std::size_t kMaxRadius = 64;
    constexpr std::size_t kMaxTaps = 2 * kMaxRadius + 1;
    constexpr std::size_t kRingElements = 55 * 1024 / sizeof(T);
    constexpr std::size_t kLanes = 16 / sizeof(T);
    const double radius0 = sigma0 > 1e-15 ? 4.0 * sigma0 + 0.5 : 0.0;
    const double radius1 = sigma1 > 1e-15 ? 4.0 * sigma1 + 0.5 : 0.0;
    if (radius0 >= kMaxRadius + 1 || radius1 >= kMaxRadius + 1) return false;
    if (rows > std::numeric_limits<std::size_t>::max() / 3 / cols) return false;

    const int rad0 = static_cast<int>(radius0);
    const int rad1 = static_cast<int>(radius1);
    const std::size_t r0 = static_cast<std::size_t>(rad0);
    const std::size_t r1 = static_cast<std::size_t>(rad1);
    const std::size_t taps0 = 2 * r0 + 1;
    const std::size_t strip_cols =
        std::min(kTileCols, kRingElements / (3 * taps0) / kLanes * kLanes);
    const std::vector<double> w0 = rad0 ? gaussian_weights(sigma0, rad0, false)
                                       : std::vector<double>{1.0};
    const std::vector<double> w1 = rad1 ? gaussian_weights(sigma1, rad1, false)
                                       : std::vector<double>{1.0};
    const int workers = slimcv::detail::active_workers(rows * cols * 3);
    const double max_value = double(std::numeric_limits<T>::max());
    const double bound_in = std::sqrt(max_value) / 64.0;
    const double bound_resp = std::sqrt(max_value) / 16.0;
    const T p = (method_int == 0 || method_int == 1) ? static_cast<T>(param) : T(0);
    std::atomic<bool> valid{true};

#ifdef __wasm_simd128__
    using Simd = CornerFastSimd<T>;
    const v128_t zero = Simd::splat(T(0));
    const v128_t one = Simd::splat(T(1));
    const v128_t two = Simd::splat(T(2));
    const v128_t four = Simd::splat(T(4));
    const v128_t vparam = Simd::splat(p);
    const v128_t vfinite = Simd::splat(std::numeric_limits<T>::max());

    const auto splat_bound = [](double bound) {
        const T rounded = static_cast<T>(bound);
        return Simd::splat(double(rounded) > bound ? std::nextafter(rounded, T(0)) : rounded);
    };
    const v128_t vbound_in = splat_bound(bound_in);
    const v128_t vbound_resp = splat_bound(bound_resp);
    v128_t vw0[kMaxRadius + 1];
    v128_t vw1[kMaxRadius + 1];
    for (std::size_t i = 0; i <= r0; ++i) vw0[i] = Simd::splat(static_cast<T>(w0[i]));
    for (std::size_t i = 0; i <= r1; ++i) vw1[i] = Simd::splat(static_cast<T>(w1[i]));

    // Use the original full-row SIMD ranges to preserve float rounding at strip edges.
    const std::size_t sobel_simd_end = 1 + (cols - 2) / kLanes * kLanes;
    const std::size_t h_simd_begin = std::min(r1, cols);
    const std::size_t h_interior_end = cols > r1 ? cols - r1 : 0;
    const std::size_t h_simd_end = h_simd_begin +
        (h_interior_end > h_simd_begin ? (h_interior_end - h_simd_begin) / kLanes * kLanes : 0);
#endif

    const auto in_bound = [](T value, double bound) {
        return std::isfinite(value) && std::abs(double(value)) <= bound;
    };

    const auto corner_scalar = [&](T a, T b, T c, std::size_t idx) {
        if (!in_bound(a, bound_resp) || !in_bound(b, bound_resp) || !in_bound(c, bound_resp)) {
            return false;
        }
        const T tr = a + c;
        if (method_int == 2) {
            const T diff = a - c;
            const T response = (tr - std::sqrt(diff * diff + T(4) * (b * b))) / T(2);
            if (!std::isfinite(response)) return false;
            out0[idx] = response;
            return true;
        }

        const T det = a * c - b * b;
        if (method_int == 0) {
            const T response = det - p * (tr * tr);
            if (!std::isfinite(response)) return false;
            out0[idx] = response;
        } else if (method_int == 1) {
            const T denom = tr + p;
            if (!std::isfinite(denom) || denom == T(0)) return false;
            const T response = (T(2) * det) / denom;
            if (!std::isfinite(response)) return false;
            out0[idx] = response;
        } else if (tr == T(0)) {
            out0[idx] = T(0);
            out1[idx] = T(0);
        } else {
            const T denom = tr * tr;
            if (denom == T(0)) return false;
            const T weight = det / tr;
            const T roundness = (T(4) * det) / denom;
            if (!std::isfinite(weight) || !std::isfinite(roundness)) return false;
            out0[idx] = weight;
            out1[idx] = roundness;
        }
        return true;
    };

    slimcv::detail::partition(rows, workers, [&](std::size_t begin, std::size_t end, std::size_t) {
        if (begin == end) return;
        struct Scratch {
            T ring[kRingElements];
            T sobel[3][kTileCols + 2 * kMaxRadius];
            T vertical[3][kTileCols];
            T zeros[kTileCols + 2 * kMaxRadius];
        };
        static thread_local Scratch scratch{};

        const auto fail = [&] { valid.store(false, std::memory_order_relaxed); };
        const bool fast_r4 = (r0 == 4 && r1 == 4);
#ifdef __wasm_simd128__
        const v128_t vw0_0 = fast_r4 ? vw0[0] : zero;
        const v128_t vw0_1 = fast_r4 ? vw0[1] : zero;
        const v128_t vw0_2 = fast_r4 ? vw0[2] : zero;
        const v128_t vw0_3 = fast_r4 ? vw0[3] : zero;
        const v128_t vw0_4 = fast_r4 ? vw0[4] : zero;
        const v128_t vw1_0 = fast_r4 ? vw1[0] : zero;
        const v128_t vw1_1 = fast_r4 ? vw1[1] : zero;
        const v128_t vw1_2 = fast_r4 ? vw1[2] : zero;
        const v128_t vw1_3 = fast_r4 ? vw1[3] : zero;
        const v128_t vw1_4 = fast_r4 ? vw1[4] : zero;
#endif

        for (std::size_t tile_begin = 0; tile_begin < cols;) {
            const std::size_t tile_end = tile_begin + std::min(kTileCols, cols - tile_begin);
            for (std::size_t first = tile_begin; first < tile_end;) {
                // Subdivide large-radius tiles while keeping every ring plane resident.
                const std::size_t width = std::min(strip_cols, tile_end - first);
                const std::size_t last = first + width;
                const std::size_t plane_size = taps0 * width;
                const std::size_t raw_first = first - std::min(r1, first);
                const std::size_t raw_last = last + std::min(r1, cols - last);
                const std::size_t raw_offset = r1 - (first - raw_first);
                const std::size_t raw_end = raw_offset + (raw_last - raw_first);
                for (auto& plane : scratch.sobel) {
                    std::fill(plane, plane + raw_offset, T(0));
                    std::fill(plane + raw_end, plane + width + 2 * r1, T(0));
                }

                const auto build_horizontal = [&](std::size_t row, std::size_t slot) {
                    const T* const mid = input + row * cols;
                    const T* const top = row > 0 ? input + (row - 1) * cols : nullptr;
                    const T* const bot = row + 1 < rows ? input + (row + 1) * cols : nullptr;

                    const auto put = [&](std::size_t col, T dr, T dc) {
                        const std::size_t x = raw_offset + (col - raw_first);
                        scratch.sobel[0][x] = dr * dr;
                        scratch.sobel[1][x] = dr * dc;
                        scratch.sobel[2][x] = dc * dc;
                    };
                    const auto scalar_sobel = [&](std::size_t col, auto precision) {
                        using A = decltype(precision);
                        const A tl = top ? A(top[col - 1]) : A(0);
                        const A tm = top ? A(top[col]) : A(0);
                        const A tr = top ? A(top[col + 1]) : A(0);
                        const A bl = bot ? A(bot[col - 1]) : A(0);
                        const A bm = bot ? A(bot[col]) : A(0);
                        const A br = bot ? A(bot[col + 1]) : A(0);
                        const A ml = A(mid[col - 1]);
                        const A mr = A(mid[col + 1]);
                        put(col, static_cast<T>(A(2) * (bm - tm) + ((bl - tl) + (br - tr))),
                            static_cast<T>(A(2) * (mr - ml) + ((tr - tl) + (br - bl))));
                    };

                    std::size_t col = raw_first;
                    if (col == 0) {
                        if (!in_bound(mid[0], bound_in)) return false;
                        const double tm = top ? double(top[0]) : 0.0;
                        const double tr = top ? double(top[1]) : 0.0;
                        const double bm = bot ? double(bot[0]) : 0.0;
                        const double br = bot ? double(bot[1]) : 0.0;
                        put(0, static_cast<T>(2.0 * (bm - tm) + (br - tr)),
                            static_cast<T>(2.0 * double(mid[1]) + (tr + br)));
                        col = 1;
                    }
#ifdef __wasm_simd128__
                    const std::size_t vector_end = std::min(raw_last, sobel_simd_end);
                    if (top && bot) {
                        for (; col < vector_end && vector_end - col >= kLanes; col += kLanes) {
                            if (!Simd::all(Simd::within(wasm_v128_load(mid + col), vbound_in))) {
                                return false;
                            }
                            const v128_t tl = wasm_v128_load(top + col - 1);
                            const v128_t tm = wasm_v128_load(top + col);
                            const v128_t tr = wasm_v128_load(top + col + 1);
                            const v128_t ml = wasm_v128_load(mid + col - 1);
                            const v128_t mr = wasm_v128_load(mid + col + 1);
                            const v128_t bl = wasm_v128_load(bot + col - 1);
                            const v128_t bm = wasm_v128_load(bot + col);
                            const v128_t br = wasm_v128_load(bot + col + 1);
                            const v128_t dr = Simd::add(
                                Simd::mul(two, Simd::sub(bm, tm)),
                                Simd::add(Simd::sub(bl, tl), Simd::sub(br, tr)));
                            const v128_t dc = Simd::add(
                                Simd::mul(two, Simd::sub(mr, ml)),
                                Simd::add(Simd::sub(tr, tl), Simd::sub(br, bl)));
                            const std::size_t x = raw_offset + (col - raw_first);
                            wasm_v128_store(scratch.sobel[0] + x, Simd::mul(dr, dr));
                            wasm_v128_store(scratch.sobel[1] + x, Simd::mul(dr, dc));
                            wasm_v128_store(scratch.sobel[2] + x, Simd::mul(dc, dc));
                        }
                    } else {
                        for (; col < vector_end && vector_end - col >= kLanes; col += kLanes) {
                            if (!Simd::all(Simd::within(wasm_v128_load(mid + col), vbound_in))) {
                                return false;
                            }
                            const v128_t tl = top ? wasm_v128_load(top + col - 1) : zero;
                            const v128_t tm = top ? wasm_v128_load(top + col) : zero;
                            const v128_t tr = top ? wasm_v128_load(top + col + 1) : zero;
                            const v128_t bl = bot ? wasm_v128_load(bot + col - 1) : zero;
                            const v128_t bm = bot ? wasm_v128_load(bot + col) : zero;
                            const v128_t br = bot ? wasm_v128_load(bot + col + 1) : zero;
                            const v128_t dr = Simd::add(
                                Simd::mul(two, Simd::sub(bm, tm)),
                                Simd::add(Simd::sub(bl, tl), Simd::sub(br, tr)));
                            const v128_t dc = Simd::add(
                                Simd::mul(two, Simd::sub(wasm_v128_load(mid + col + 1),
                                                         wasm_v128_load(mid + col - 1))),
                                Simd::add(Simd::sub(tr, tl), Simd::sub(br, bl)));
                            const std::size_t x = raw_offset + (col - raw_first);
                            wasm_v128_store(scratch.sobel[0] + x, Simd::mul(dr, dr));
                            wasm_v128_store(scratch.sobel[1] + x, Simd::mul(dr, dc));
                            wasm_v128_store(scratch.sobel[2] + x, Simd::mul(dc, dc));
                        }
                    }
                    for (; col < vector_end; ++col) {
                        if (!in_bound(mid[col], bound_in)) return false;
                        scalar_sobel(col, T(0));
                    }
#endif
                    const std::size_t interior_end = std::min(raw_last, cols - 1);
                    for (; col < interior_end; ++col) {
                        if (!in_bound(mid[col], bound_in)) return false;
                        scalar_sobel(col, 0.0);
                    }
                    if (col < raw_last) {
                        if (!in_bound(mid[col], bound_in)) return false;
                        const double tl = top ? double(top[col - 1]) : 0.0;
                        const double tm = top ? double(top[col]) : 0.0;
                        const double bl = bot ? double(bot[col - 1]) : 0.0;
                        const double bm = bot ? double(bot[col]) : 0.0;
                        put(col, static_cast<T>(2.0 * (bm - tm) + (bl - tl)),
                            static_cast<T>(-2.0 * double(mid[col - 1]) - (tl + bl)));
                    }

                    if (fast_r4) {
#ifdef __wasm_simd128__
                        auto horiz_r4 = [&](const T* src, T* dst) {
                            std::size_t x = 0;
                            if constexpr (std::is_same_v<T, float>) {
                                for (; x < width && first + x < h_simd_begin; ++x) {
                                    const T* c = src + x;
                                    dst[x] = static_cast<T>(
                                        double(c[0]) * w1[4] +
                                        (double(c[-4]) + double(c[4])) * w1[0] +
                                        (double(c[-3]) + double(c[3])) * w1[1] +
                                        (double(c[-2]) + double(c[2])) * w1[2] +
                                        (double(c[-1]) + double(c[1])) * w1[3]);
                                }
                            }
                            const std::size_t v_end = std::is_same_v<T, double>
                                ? width
                                : (h_simd_end > first ? std::min(width, h_simd_end - first) : 0);
                            for (; x < v_end && v_end - x >= kLanes; x += kLanes) {
                                const T* c = src + x;
                                v128_t s = Simd::mul(wasm_v128_load(c), vw1_4);
                                s = Simd::add(s, Simd::mul(Simd::add(wasm_v128_load(c - 4), wasm_v128_load(c + 4)), vw1_0));
                                s = Simd::add(s, Simd::mul(Simd::add(wasm_v128_load(c - 3), wasm_v128_load(c + 3)), vw1_1));
                                s = Simd::add(s, Simd::mul(Simd::add(wasm_v128_load(c - 2), wasm_v128_load(c + 2)), vw1_2));
                                s = Simd::add(s, Simd::mul(Simd::add(wasm_v128_load(c - 1), wasm_v128_load(c + 1)), vw1_3));
                                wasm_v128_store(dst + x, s);
                            }
                            for (; x < width; ++x) {
                                const T* c = src + x;
                                dst[x] = static_cast<T>(
                                    double(c[0]) * w1[4] +
                                    (double(c[-4]) + double(c[4])) * w1[0] +
                                    (double(c[-3]) + double(c[3])) * w1[1] +
                                    (double(c[-2]) + double(c[2])) * w1[2] +
                                    (double(c[-1]) + double(c[1])) * w1[3]);
                            }
                        };
                        horiz_r4(scratch.sobel[0] + 4, scratch.ring + slot * width);
                        horiz_r4(scratch.sobel[1] + 4, scratch.ring + plane_size + slot * width);
                        horiz_r4(scratch.sobel[2] + 4, scratch.ring + 2 * plane_size + slot * width);
                        return true;
#endif
                    }

                    for (std::size_t plane = 0; plane < 3; ++plane) {
                        const T* src = scratch.sobel[plane] + r1;
                        T* dst = scratch.ring + plane * plane_size + slot * width;
                        if (r1 == 0) {
                            std::memcpy(dst, src, width * sizeof(T));
                            continue;
                        }
                        const auto scalar_horizontal = [&](std::size_t x, auto precision) {
                            using A = decltype(precision);
                            const T* center = src + x;
                            A sum = A(*center) * A(w1[r1]);
                            for (std::size_t j = 0; j < r1; ++j) {
                                const auto d = static_cast<std::ptrdiff_t>(r1 - j);
                                sum += (A(center[-d]) + A(center[d])) * A(w1[j]);
                            }
                            dst[x] = static_cast<T>(sum);
                        };

                        std::size_t x = 0;
#ifdef __wasm_simd128__
                        for (; x < width && first + x < h_simd_begin; ++x) {
                            scalar_horizontal(x, 0.0);
                        }
                        const std::size_t h_vec_end =
                            h_simd_end > first ? std::min(width, h_simd_end - first) : 0;
                        for (; x < h_vec_end && h_vec_end - x >= kLanes; x += kLanes) {
                            const T* center = src + x;
                            v128_t sum = Simd::mul(wasm_v128_load(center), vw1[r1]);
                            for (std::size_t j = 0; j < r1; ++j) {
                                const std::size_t d = r1 - j;
                                sum = Simd::add(sum, Simd::mul(Simd::add(
                                    wasm_v128_load(center - d), wasm_v128_load(center + d)), vw1[j]));
                            }
                            wasm_v128_store(dst + x, sum);
                        }
                        for (; x < h_vec_end; ++x) scalar_horizontal(x, T(0));
#endif
                        for (; x < width; ++x) scalar_horizontal(x, 0.0);
                    }
                    return true;
                };

                std::size_t next_row = begin - std::min(r0, begin);
                for (std::size_t row = begin; row < end; ++row) {
                    if (!valid.load(std::memory_order_relaxed)) return;
                    const std::size_t above = std::min(r0, row);
                    const std::size_t below = std::min(r0, rows - 1 - row);
                    const std::size_t last_needed = row + below;
                    while (next_row <= last_needed) {
                        if (!build_horizontal(next_row, next_row % taps0)) {
                            fail();
                            return;
                        }
                        ++next_row;
                    }

                    T* v_rr = scratch.vertical[0];
                    T* v_rc = scratch.vertical[1];
                    T* v_cc = scratch.vertical[2];
                    if (fast_r4) {
#ifdef __wasm_simd128__
                        auto vert_r4 = [&](const T* p_ring, T* dst) {
                            const T* t0 = (row >= 4) ? p_ring + ((row - 4) % 9) * width : scratch.zeros;
                            const T* t1 = (row >= 3) ? p_ring + ((row - 3) % 9) * width : scratch.zeros;
                            const T* t2 = (row >= 2) ? p_ring + ((row - 2) % 9) * width : scratch.zeros;
                            const T* t3 = (row >= 1) ? p_ring + ((row - 1) % 9) * width : scratch.zeros;
                            const T* t4 = p_ring + (row % 9) * width;
                            const T* t5 = (row + 1 < rows) ? p_ring + ((row + 1) % 9) * width : scratch.zeros;
                            const T* t6 = (row + 2 < rows) ? p_ring + ((row + 2) % 9) * width : scratch.zeros;
                            const T* t7 = (row + 3 < rows) ? p_ring + ((row + 3) % 9) * width : scratch.zeros;
                            const T* t8 = (row + 4 < rows) ? p_ring + ((row + 4) % 9) * width : scratch.zeros;
                            std::size_t x = 0;
                            for (; x + kLanes <= width; x += kLanes) {
                                v128_t s = Simd::mul(wasm_v128_load(t4 + x), vw0_4);
                                s = Simd::add(s, Simd::mul(Simd::add(wasm_v128_load(t0 + x), wasm_v128_load(t8 + x)), vw0_0));
                                s = Simd::add(s, Simd::mul(Simd::add(wasm_v128_load(t1 + x), wasm_v128_load(t7 + x)), vw0_1));
                                s = Simd::add(s, Simd::mul(Simd::add(wasm_v128_load(t2 + x), wasm_v128_load(t6 + x)), vw0_2));
                                s = Simd::add(s, Simd::mul(Simd::add(wasm_v128_load(t3 + x), wasm_v128_load(t5 + x)), vw0_3));
                                wasm_v128_store(dst + x, s);
                            }
                            for (; x < width; ++x) {
                                dst[x] = static_cast<T>(
                                    double(t4[x]) * w0[4] +
                                    (double(t0[x]) + double(t8[x])) * w0[0] +
                                    (double(t1[x]) + double(t7[x])) * w0[1] +
                                    (double(t2[x]) + double(t6[x])) * w0[2] +
                                    (double(t3[x]) + double(t5[x])) * w0[3]);
                            }
                        };
                        vert_r4(scratch.ring, v_rr);
                        vert_r4(scratch.ring + plane_size, v_rc);
                        vert_r4(scratch.ring + 2 * plane_size, v_cc);
#else
                        const auto vertical_plane = [&](const T* ring, T* dst) {
                            const T* tap[kMaxTaps];
                            const std::size_t first_tap = r0 - above;
                            const std::size_t last_tap = r0 + below;
                            std::fill(tap, tap + first_tap, scratch.zeros);
                            std::size_t slot = (row - above) % taps0;
                            for (std::size_t j = first_tap; j <= last_tap; ++j) {
                                tap[j] = ring + slot * width;
                                if (++slot == taps0) slot = 0;
                            }
                            std::fill(tap + last_tap + 1, tap + taps0, scratch.zeros);
                            for (std::size_t x = 0; x < width; ++x) {
                                double sum = double(tap[r0][x]) * w0[r0];
                                for (std::size_t j = 0; j < r0; ++j) {
                                    sum += (double(tap[j][x]) + double(tap[taps0 - 1 - j][x])) * w0[j];
                                }
                                dst[x] = static_cast<T>(sum);
                            }
                        };
                        vertical_plane(scratch.ring, v_rr);
                        vertical_plane(scratch.ring + plane_size, v_rc);
                        vertical_plane(scratch.ring + 2 * plane_size, v_cc);
#endif
                    } else {
                        const auto vertical_plane = [&](const T* ring, T* dst) {
                            if (r0 == 0) {
                                std::memcpy(dst, ring, width * sizeof(T));
                                return;
                            }
                            const T* tap[kMaxTaps];
                            const std::size_t first_tap = r0 - above;
                            const std::size_t last_tap = r0 + below;
                            std::fill(tap, tap + first_tap, scratch.zeros);
                            std::size_t slot = (row - above) % taps0;
                            for (std::size_t j = first_tap; j <= last_tap; ++j) {
                                tap[j] = ring + slot * width;
                                if (++slot == taps0) slot = 0;
                            }
                            std::fill(tap + last_tap + 1, tap + taps0, scratch.zeros);

                            std::size_t x = 0;
#ifdef __wasm_simd128__
                            for (; x + kLanes <= width; x += kLanes) {
                                v128_t sum = Simd::mul(wasm_v128_load(tap[r0] + x), vw0[r0]);
                                for (std::size_t j = 0; j < r0; ++j) {
                                    const v128_t pair = Simd::add(wasm_v128_load(tap[j] + x),
                                        wasm_v128_load(tap[taps0 - 1 - j] + x));
                                    sum = Simd::add(sum, Simd::mul(pair, vw0[j]));
                                }
                                wasm_v128_store(dst + x, sum);
                            }
#endif
                            for (; x < width; ++x) {
                                double sum = double(tap[r0][x]) * w0[r0];
                                for (std::size_t j = 0; j < r0; ++j) {
                                    sum += (double(tap[j][x]) + double(tap[taps0 - 1 - j][x])) * w0[j];
                                }
                                dst[x] = static_cast<T>(sum);
                            }
                        };

                        vertical_plane(scratch.ring, v_rr);
                        vertical_plane(scratch.ring + plane_size, v_rc);
                        vertical_plane(scratch.ring + 2 * plane_size, v_cc);
                    }

                    const std::size_t offset = row * cols + first;
                    std::size_t x = 0;
#ifdef __wasm_simd128__
                    for (; x + kLanes <= width; x += kLanes) {
                        const v128_t a = wasm_v128_load(v_rr + x);
                        const v128_t b = wasm_v128_load(v_rc + x);
                        const v128_t c = wasm_v128_load(v_cc + x);
                        if (!Simd::all(wasm_v128_and(
                                wasm_v128_and(Simd::within(a, vbound_resp),
                                              Simd::within(b, vbound_resp)),
                                Simd::within(c, vbound_resp)))) {
                            fail();
                            return;
                        }

                        const v128_t tr = Simd::add(a, c);
                        const v128_t b_sq = Simd::mul(b, b);
                        v128_t response;
                        if (method_int == 2) {
                            const v128_t diff = Simd::sub(a, c);
                            const v128_t root = Simd::sqrt(
                                Simd::add(Simd::mul(diff, diff), Simd::mul(four, b_sq)));
                            response = Simd::mul(Simd::sub(tr, root), Simd::splat(T(0.5)));
                        } else {
                            const v128_t det = Simd::sub(Simd::mul(a, c), b_sq);
                            if (method_int == 0) {
                                response = Simd::sub(det, Simd::mul(vparam, Simd::mul(tr, tr)));
                            } else if (method_int == 1) {
                                const v128_t denom = Simd::add(tr, vparam);
                                if (!Simd::all(wasm_v128_and(Simd::within(denom, vfinite),
                                                            wasm_v128_not(Simd::eq(denom, zero))))) {
                                    fail();
                                    return;
                                }
                                response = Simd::div(Simd::mul(two, det), denom);
                            } else {
                                const v128_t zero_trace = Simd::eq(tr, zero);
                                const v128_t denom = Simd::mul(tr, tr);
                                if (!Simd::all(wasm_v128_or(
                                        zero_trace, wasm_v128_not(Simd::eq(denom, zero))))) {
                                    fail();
                                    return;
                                }
                                const v128_t weight = Simd::div(
                                    det, wasm_v128_bitselect(one, tr, zero_trace));
                                const v128_t roundness = wasm_v128_bitselect(zero, Simd::div(
                                    Simd::mul(four, det), wasm_v128_bitselect(one, denom, zero_trace)),
                                    zero_trace);
                                response = wasm_v128_bitselect(zero, weight, zero_trace);
                                if (!Simd::all(wasm_v128_and(Simd::within(response, vfinite),
                                                            Simd::within(roundness, vfinite)))) {
                                    fail();
                                    return;
                                }
                                wasm_v128_store(out0 + offset + x, response);
                                wasm_v128_store(out1 + offset + x, roundness);
                                continue;
                            }
                        }

                        if (!Simd::all(Simd::eq(response, response))) {
                            fail();
                            return;
                        }
                        wasm_v128_store(out0 + offset + x, response);
                    }
#endif
                    for (; x < width; ++x) {
                        if (!corner_scalar(v_rr[x], v_rc[x], v_cc[x], offset + x)) {
                            fail();
                            return;
                        }
                    }
                }
                first = last;
            }
            tile_begin = tile_end;
        }
    });
    return valid.load(std::memory_order_relaxed);
}

} // namespace

std::vector<WasmArray> feature_corner_detector_multi(std::uintptr_t img_ptr, int img_dtype,
                                                   const std::vector<double>& img_shape,
                                                   double sigma0, double sigma1,
                                                   int method_int, double param) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dtype, img_shape);
    if (iv.shape.size() != 2) {
        throw std::invalid_argument("Corner response detectors expect 2D image (3 structure tensor fields)");
    }
    const bool single = iv.dtype == WasmDType::Float32;
    const std::size_t rows = iv.shape[0], cols = iv.shape[1];
    std::vector<WasmArray> outs;
    outs.push_back(single ? WasmArray::create<float>(iv.shape) : WasmArray::create<double>(iv.shape));
    void* second_ptr = nullptr;
    if (method_int == 3) {
        outs.push_back(single ? WasmArray::create<float>(iv.shape) : WasmArray::create<double>(iv.shape));
        second_ptr = outs[1].bytes.data();
    }
    if (rows >= 3 && cols >= 3) {
        if (single) {
            if (corner_detector_2d_fast(iv.as_typed<float>(), rows, cols, sigma0, sigma1,
                                        method_int, param, outs[0].mut_ptr<float>(),
                                        static_cast<float*>(second_ptr))) {
                return outs;
            }
        } else if (iv.dtype == WasmDType::Float64) {
            if (corner_detector_2d_fast(iv.as_typed<double>(), rows, cols, sigma0, sigma1,
                                        method_int, param, outs[0].mut_ptr<double>(),
                                        static_cast<double*>(second_ptr))) {
                return outs;
            }
        } else {
            std::vector<double> norm_buf(iv.n);
            gaussian_nd_into(iv.ptr, norm_buf.data(), to_pixel_type(iv.dtype),
                             PixelType::float64, iv.shape, {}, false);
            if (corner_detector_2d_fast(norm_buf.data(), rows, cols, sigma0, sigma1,
                                        method_int, param, outs[0].mut_ptr<double>(),
                                        static_cast<double*>(second_ptr))) {
                return outs;
            }
        }
    }
    // Fallback to structure_tensor_into + corner_response_into
    auto fields = feature_structure_tensor(img_ptr, img_dtype, img_shape, {sigma0, sigma1},
                                           {"constant", "constant"}, 0.0, false);
    const std::array<const void*, 3> ptrs{fields[0].bytes.data(), fields[1].bytes.data(), fields[2].bytes.data()};
    if (!corner_response_into(ptrs.data(), outs[0].bytes.data(), second_ptr, iv.n, single,
                              static_cast<CornerResponse>(method_int), param, false)) {
        throw std::invalid_argument("corner_response rejected nonfinite or unsafe arithmetic");
    }
    return outs;
}

WasmArray feature_corner_detector(std::uintptr_t img_ptr, int img_dtype,
                                  const std::vector<double>& img_shape,
                                  double sigma0, double sigma1,
                                  int method_int, double param) {
    auto res = feature_corner_detector_multi(img_ptr, img_dtype, img_shape, sigma0, sigma1, method_int, param);
    return std::move(res[0]);
}

WasmArray feature_symmetric_eigenvalues(const std::vector<std::uintptr_t>& ptrs_in,
                                        int dtype_code, const std::vector<double>& shape_js) {
    const auto shape = cast_shape(shape_js);
    const std::size_t count = checked_numel(shape);
    const std::size_t len = ptrs_in.size();
    if (len == 0) throw std::invalid_argument("Empty tensor fields");
    const std::size_t dim = (len == 3) ? 2 : shape.size();
    if (dim == 0 || dim > 64 || len != dim * (dim + 1) / 2) {
        throw std::invalid_argument("Invalid symmetric tensor field count");
    }
    const WasmDType dt = static_cast<WasmDType>(dtype_code);
    const bool single = dt == WasmDType::Float32;
    if (!single && dt != WasmDType::Float64) {
        throw std::invalid_argument("Eigenvalue inputs must be float32 or float64");
    }
    std::vector<const void*> fields(len);
    for (std::size_t i = 0; i < len; ++i) {
        fields[i] = reinterpret_cast<const void*>(ptrs_in[i]);
    }
    std::vector<std::size_t> out_shape = shape;
    out_shape.insert(out_shape.begin(), dim);
    WasmArray out = single ? WasmArray::create<float>(out_shape) : WasmArray::create<double>(out_shape);
    const bool pair = (len == 3);
    if (pair) {
        if (!symmetric_eigenvalues_into(fields.data(), out.bytes.data(), count, dim, single,
                                        true, PairPrecision::native, false)) {
            throw std::runtime_error("symmetric_eigenvalues failed");
        }
        return out;
    }
    // For dim > 2, solver writes (count, dim) ascending; transpose & reverse into (dim, count) descending
    WasmArray temp = single ? WasmArray::create<float>({count, dim}) : WasmArray::create<double>({count, dim});
    if (!symmetric_eigenvalues_into(fields.data(), temp.bytes.data(), count, dim, single,
                                    false, PairPrecision::native, true)) {
        throw std::runtime_error("symmetric_eigenvalues failed");
    }
    if (single) {
        const float* src = temp.ptr<float>();
        float* dst = out.mut_ptr<float>();
        for (std::size_t i = 0; i < count; ++i) {
            for (std::size_t d = 0; d < dim; ++d) {
                dst[(dim - 1 - d) * count + i] = src[i * dim + d];
            }
        }
    } else {
        const double* src = temp.ptr<double>();
        double* dst = out.mut_ptr<double>();
        for (std::size_t i = 0; i < count; ++i) {
            for (std::size_t d = 0; d < dim; ++d) {
                dst[(dim - 1 - d) * count + i] = src[i * dim + d];
            }
        }
    }
    return out;
}

std::vector<WasmArray> feature_hessian_matrix(std::uintptr_t img_ptr, int img_dtype, const std::vector<double>& img_shape,
                                              const std::vector<double>& sigmas, const std::vector<std::string>& modes,
                                              double cval, bool xy, bool use_gaussian_derivatives) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dtype, img_shape);
    const std::size_t ndim = iv.shape.size();
    const std::size_t min_dim = use_gaussian_derivatives ? 1 : 2;
    if (ndim < min_dim || ndim > 5) throw std::invalid_argument("Unsupported image dimensionality for hessian_matrix");
    if (sigmas.size() != ndim || modes.size() != ndim) {
        throw std::invalid_argument("sigmas and modes must match image ndim");
    }

    bool all_gt1 = true;
    for (double s : sigmas) {
        if (!(s > 1.0)) { all_gt1 = false; break; }
    }
    const double truncate = use_gaussian_derivatives ? (all_gt1 ? 8.0 : 100.0) : 4.0;
    std::vector<double> scaled(ndim);
    for (std::size_t i = 0; i < ndim; ++i) {
        scaled[i] = use_gaussian_derivatives ? (sigmas[i] / std::sqrt(2.0)) : sigmas[i];
    }

    std::vector<std::vector<HessianPass>> plans;
    const std::size_t n_plans = use_gaussian_derivatives ? ndim : 1;
    plans.resize(n_plans);
    for (std::size_t p_idx = 0; p_idx < n_plans; ++p_idx) {
        for (std::size_t axis = 0; axis < ndim; ++axis) {
            if (scaled[axis] <= 1e-15) continue;
            const int radius = static_cast<int>(truncate * scaled[axis] + 0.5);
            const bool deriv = use_gaussian_derivatives && (axis == p_idx);
            HessianPass hp;
            hp.filter.axis = axis;
            hp.filter.border = parse_border(modes[axis]);
            hp.filter.cval = cval;
            hp.filter.weights = gaussian_weights(scaled[axis], radius, deriv);
            hp.derivative = deriv;
            plans[p_idx].push_back(std::move(hp));
        }
    }

    const PixelType pt = to_pixel_type(iv.dtype);
    const bool single = iv.dtype == WasmDType::Float32;
    const std::size_t n_fields = ndim * (ndim + 1) / 2;
    std::vector<WasmArray> storage;
    storage.reserve(n_fields);
    std::vector<void*> ptrs(n_fields);
    for (std::size_t i = 0; i < n_fields; ++i) {
        storage.push_back(single ? WasmArray::create<float>(iv.shape) : WasmArray::create<double>(iv.shape));
        ptrs[i] = storage.back().bytes.data();
    }
    if (!hessian_matrix_into(iv.ptr, pt, ptrs.data(), iv.shape, plans, use_gaussian_derivatives, xy)) {
        throw std::invalid_argument("hessian_matrix rejected nonfinite or unsafe image");
    }
    return storage;
}

WasmArray feature_hessian_matrix_det(std::uintptr_t img_ptr, int img_dtype, const std::vector<double>& img_shape,
                                     const std::vector<double>& sigmas, bool approximate) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dtype, img_shape);
    const PixelType pt = to_pixel_type(iv.dtype);
    if (iv.shape.size() == 2 && approximate) {
        WasmArray out = WasmArray::create<double>(iv.shape);
        const std::int64_t size = static_cast<std::int64_t>(3.0 * sigmas[0]);
        if (!hessian_det_approx_into(iv.ptr, pt, out.mut_ptr<double>(), iv.shape[0], iv.shape[1], size)) {
            throw std::invalid_argument("hessian_matrix_det approx rejected input");
        }
        return out;
    }
    std::vector<std::string> modes(iv.shape.size(), "constant");
    auto fields = feature_hessian_matrix(img_ptr, img_dtype, img_shape, sigmas, modes, 0.0, false, false);
    const bool single = fields[0].dtype == WasmDType::Float32;
    std::vector<const void*> ptrs(fields.size());
    for (std::size_t i = 0; i < fields.size(); ++i) ptrs[i] = fields[i].bytes.data();
    WasmArray out = single ? WasmArray::create<float>(iv.shape) : WasmArray::create<double>(iv.shape);
    if (!hessian_det_from_fields_into(ptrs.data(), out.bytes.data(), iv.n, iv.shape.size(), single)) {
        throw std::invalid_argument("hessian_matrix_det failed");
    }
    return out;
}

WasmArray feature_shape_index(std::uintptr_t img_ptr, int img_dtype, const std::vector<double>& img_shape,
                              const std::vector<double>& sigmas, const std::vector<std::string>& modes, double cval) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dtype, img_shape);
    if (iv.shape.size() != 2) throw std::invalid_argument("shape_index expects a 2D image");
    auto fields = feature_hessian_matrix(img_ptr, img_dtype, img_shape, sigmas, modes, cval, false, false);
    const bool single = fields[0].dtype == WasmDType::Float32;
    const std::array<const void*, 3> ptrs{fields[0].bytes.data(), fields[1].bytes.data(), fields[2].bytes.data()};
    WasmArray out = single ? WasmArray::create<float>(iv.shape) : WasmArray::create<double>(iv.shape);
    if (!shape_index_from_hessian_into(ptrs.data(), out.bytes.data(), iv.n, single)) {
        throw std::invalid_argument("shape_index rejected nonfinite or unsafe image");
    }
    return out;
}

// ---------------------------------------------------------------------------
// 10. peak_local_max / corner_peaks / corner_subpix
// ---------------------------------------------------------------------------
static double f_isf(double q, double d1, double d2) {
    // Solve I_x(d2/2, d1/2) = q for x = d2 / (d2 + d1 * f).
    if (q <= 0.0) return std::numeric_limits<double>::infinity();
    if (q >= 1.0) return 0.0;
    double lo = 0.0, hi = 1.0;
    for (int i = 0; i < 100; ++i) {
        const double mid = 0.5 * (lo + hi);
        const double probability = math::regularized_beta<math::BetaPolicy::corner_subpix>(0.5 * d2, 0.5 * d1, mid);
        if (probability < q) lo = mid;
        else hi = mid;
    }
    const double x = 0.5 * (lo + hi);
    return (d2 * (1.0 - x)) / (d1 * x);
}

WasmArray feature_peak_local_max(std::uintptr_t img_ptr, int img_dtype, const std::vector<double>& img_shape,
                                 std::uintptr_t lbl_ptr, int lbl_dtype, const std::vector<double>& lbl_shape,
                                 int min_distance, bool has_thresh_abs, double thresh_abs,
                                 bool has_thresh_rel, double thresh_rel,
                                 int border_r, int border_c, double max_peaks_d, double max_per_label_d,
                                 int norm_int, double p_norm, bool suppress_connected, bool indices) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dtype, img_shape);
    if (iv.shape.size() != 2 || iv.n == 0) {
        throw std::invalid_argument("peak_local_max native expects non-empty 2D image");
    }
    const int height = static_cast<int>(iv.shape[0]);
    const int width = static_cast<int>(iv.shape[1]);

    PeakLabels labels;
    ConstTypedView<std::int32_t> lbl_i32;
    if (lbl_ptr != 0 && lbl_dtype >= 0) {
        auto lv = WasmInputView::from_wasm_heap(lbl_ptr, lbl_dtype, lbl_shape);
        if (lv.shape != iv.shape) throw std::invalid_argument("labels shape must match image shape");
        lbl_i32 = view_as_const<std::int32_t>(lv);
        labels = lbl_i32.data();
    }

    const std::size_t max_peaks = std::isfinite(max_peaks_d)
        ? static_cast<std::size_t>(max_peaks_d) : std::numeric_limits<std::size_t>::max();
    const std::size_t max_per_label = std::isfinite(max_per_label_d)
        ? static_cast<std::size_t>(max_per_label_d) : std::numeric_limits<std::size_t>::max();

    LocalPeakOptions opts;
    opts.min_distance = min_distance;
    if (has_thresh_abs) opts.threshold_abs = thresh_abs;
    if (has_thresh_rel) opts.threshold_rel = thresh_rel;
    opts.border = {border_r, border_c};
    opts.max_peaks = max_peaks;
    opts.max_peaks_per_label = max_per_label;
    opts.norm = static_cast<PeakNorm>(norm_int);
    opts.suppress_connected = suppress_connected;
    opts.wide_relative_product = true;
    opts.minkowski_p = p_norm;

    std::vector<PeakCoordinate> points;
    bool used_core = false;
    if (min_distance >= 1 && min_distance <= 8 && iv.n <= 16777216) {
        try {
            if (iv.dtype == WasmDType::UInt8) {
                points = peak_local_max(iv.as_typed<std::uint8_t>(), height, width, opts, labels);
                used_core = true;
            } else if (iv.dtype == WasmDType::Float32) {
                points = peak_local_max(iv.as_typed<float>(), height, width, opts, labels);
                used_core = true;
            } else if (iv.dtype == WasmDType::Float64) {
                points = peak_local_max(iv.as_typed<double>(), height, width, opts, labels);
                used_core = true;
            }
        } catch (const std::overflow_error&) {
            used_core = false;
        }
    }

    if (!used_core) {
        auto img = view_as_const<double>(iv);
        auto [mn_it, mx_it] = std::minmax_element(img.begin(), img.end());
        double cutoff = *mn_it;
        if (has_thresh_abs && has_thresh_rel) {
            cutoff = std::max(thresh_abs, thresh_rel * (*mx_it));
        } else if (has_thresh_abs) {
            cutoff = thresh_abs;
        } else if (has_thresh_rel) {
            cutoff = thresh_rel * (*mx_it);
        }
        struct Cand { double val; int r; int c; };
        std::vector<Cand> cands;
        for (int r = border_r; r < height - border_r; ++r) {
            for (int c = border_c; c < width - border_c; ++c) {
                const double v = img[static_cast<std::size_t>(r) * width + c];
                if (v <= cutoff) continue;
                bool is_max = true;
                const int r0 = std::max(0, r - min_distance), r1 = std::min(height - 1, r + min_distance);
                const int c0 = std::max(0, c - min_distance), c1 = std::min(width - 1, c + min_distance);
                for (int rr = r0; rr <= r1 && is_max; ++rr) {
                    for (int cc = c0; cc <= c1; ++cc) {
                        if (img[static_cast<std::size_t>(rr) * width + cc] > v) {
                            is_max = false;
                            break;
                        }
                    }
                }
                if (is_max) cands.push_back({v, r, c});
            }
        }
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            if (a.val != b.val) return a.val > b.val;
            if (a.r != b.r) return a.r < b.r;
            return a.c < b.c;
        });
        std::vector<std::uint8_t> suppressed(iv.n, 0);
        for (const auto& cand : cands) {
            if (suppressed[static_cast<std::size_t>(cand.r) * width + cand.c]) continue;
            if (!lbl_i32.empty() && lbl_i32[static_cast<std::size_t>(cand.r) * width + cand.c] == 0) continue;
            points.push_back({cand.r, cand.c});
            if (points.size() >= max_peaks) break;
            const int r0 = std::max(0, cand.r - min_distance), r1 = std::min(height - 1, cand.r + min_distance);
            const int c0 = std::max(0, cand.c - min_distance), c1 = std::min(width - 1, cand.c + min_distance);
            for (int rr = r0; rr <= r1; ++rr) {
                for (int cc = c0; cc <= c1; ++cc) {
                    const double dr = std::abs(rr - cand.r);
                    const double dc = std::abs(cc - cand.c);
                    double d = 0.0;
                    if (norm_int == 0) d = std::max(dr, dc);
                    else if (norm_int == 1) d = dr + dc;
                    else if (norm_int == 2) d = std::hypot(dr, dc);
                    else d = std::pow(std::pow(dr, p_norm) + std::pow(dc, p_norm), 1.0 / p_norm);
                    if (d <= static_cast<double>(min_distance)) {
                        suppressed[static_cast<std::size_t>(rr) * width + cc] = 1;
                    }
                }
            }
        }
    }

    if (!indices) {
        WasmArray mask = WasmArray::create<bool>({static_cast<std::size_t>(height), static_cast<std::size_t>(width)});
        auto* m = mask.mut_ptr<std::uint8_t>();
        std::fill_n(m, static_cast<std::size_t>(height) * static_cast<std::size_t>(width), std::uint8_t{0});
        for (const auto& pt : points) {
            m[static_cast<std::size_t>(pt[0]) * static_cast<std::size_t>(width) + static_cast<std::size_t>(pt[1])] = 1;
        }
        return mask;
    }

    WasmArray out = WasmArray::create<std::int32_t>({points.size(), 2});
    auto* p = out.mut_ptr<std::int32_t>();
    for (std::size_t i = 0; i < points.size(); ++i) {
        p[2 * i] = static_cast<std::int32_t>(points[i][0]);
        p[2 * i + 1] = static_cast<std::int32_t>(points[i][1]);
    }
    return out;
}

WasmArray feature_corner_subpix(std::uintptr_t img_ptr, int img_dtype, const std::vector<double>& img_shape,
                                std::uintptr_t crn_ptr, int crn_dtype, const std::vector<double>& crn_shape,
                                int window_size, double alpha) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dtype, img_shape);
    auto cv = WasmInputView::from_wasm_heap(crn_ptr, crn_dtype, crn_shape);
    if (iv.shape.size() != 2 || cv.shape.size() != 2 || cv.shape[1] != 2) {
        throw std::invalid_argument("corner_subpix expects 2D image and (N, 2) corners");
    }
    const int height = static_cast<int>(iv.shape[0]);
    const int width = static_cast<int>(iv.shape[1]);
    const std::size_t n_corners = cv.shape[0];
    ConstTypedView<std::int32_t> crn_i32;
    ConstTypedView<std::int64_t> crn_i64;
    if constexpr (sizeof(std::ptrdiff_t) == sizeof(std::int32_t)) {
        crn_i32 = view_as_const<std::int32_t>(cv);
    } else {
        crn_i64 = view_as_const<std::int64_t>(cv);
    }
    auto crn_at = [&](std::size_t idx) -> std::ptrdiff_t {
        if constexpr (sizeof(std::ptrdiff_t) == sizeof(std::int32_t)) {
            return static_cast<std::ptrdiff_t>(crn_i32[idx]);
        } else {
            return static_cast<std::ptrdiff_t>(crn_i64[idx]);
        }
    };

    const double redundancy = static_cast<double>(window_size * window_size - 2);
    const double critical_dot = f_isf(1.0 - alpha, redundancy, redundancy);
    const double critical_edge = f_isf(alpha, redundancy, redundancy);

    std::vector<PeakCoordinate> interior;
    std::vector<std::size_t> interior_idx;
    for (std::size_t i = 0; i < n_corners; ++i) {
        const auto r = crn_at(2 * i), c = crn_at(2 * i + 1);
        if (r >= 1 && r < height - 1 && c >= 1 && c < width - 1) {
            interior.push_back({r, c});
            interior_idx.push_back(i);
        }
    }

    const bool single = iv.dtype == WasmDType::Float32;
    WasmArray out = single ? WasmArray::create<float>({n_corners, 2}) : WasmArray::create<double>({n_corners, 2});
    if (single) {
        float* dst = out.mut_ptr<float>();
        std::fill_n(dst, n_corners * 2, std::numeric_limits<float>::quiet_NaN());
        if (!interior.empty()) {
            std::vector<float> tmp(interior.size() * 2);
            corner_subpix_into(iv.as_typed<float>(), height, width, interior.data(),
                               interior.size(), window_size, critical_dot, critical_edge, tmp.data());
            for (std::size_t k = 0; k < interior_idx.size(); ++k) {
                dst[2 * interior_idx[k]] = tmp[2 * k];
                dst[2 * interior_idx[k] + 1] = tmp[2 * k + 1];
            }
        }
    } else {
        double* dst = out.mut_ptr<double>();
        std::fill_n(dst, n_corners * 2, std::numeric_limits<double>::quiet_NaN());
        if (!interior.empty()) {
            std::vector<double> tmp(interior.size() * 2);
            if (iv.dtype == WasmDType::UInt8) {
                corner_subpix_into(iv.as_typed<std::uint8_t>(), height, width, interior.data(),
                                   interior.size(), window_size, critical_dot, critical_edge, tmp.data());
            } else {
                auto f64 = view_as_const<double>(iv);
                corner_subpix_into(f64.data(), height, width, interior.data(),
                                   interior.size(), window_size, critical_dot, critical_edge, tmp.data());
            }
            for (std::size_t k = 0; k < interior_idx.size(); ++k) {
                dst[2 * interior_idx[k]] = tmp[2 * k];
                dst[2 * interior_idx[k] + 1] = tmp[2 * k + 1];
            }
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// 11. Feature descriptors: daisy, hog, lbp, match_template, multiblock_lbp, multiscale_basic_features
// ---------------------------------------------------------------------------
WasmArray feature_daisy(std::uintptr_t img_ptr, int img_dtype, const std::vector<double>& img_shape,
                        int step, int radius, int rings, int histograms, int orientations,
                        int norm_int, const std::vector<double>& sigmas, const std::vector<double>& radii) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dtype, img_shape);
    if (iv.shape.size() != 2) throw std::invalid_argument("daisy expects 2D image");
    const DaisyOptions opts{
        static_cast<int>(iv.shape[0]), static_cast<int>(iv.shape[1]),
        step, radius, rings, histograms, orientations, static_cast<DaisyNorm>(norm_int)
    };
    const int oh = 1 + (opts.rows - 2 * opts.radius - 1) / opts.step;
    const int ow = 1 + (opts.cols - 2 * opts.radius - 1) / opts.step;
    const std::size_t desc_len = (static_cast<std::size_t>(rings) * histograms + 1) * orientations;
    if (oh <= 0 || ow <= 0) throw std::invalid_argument("Image too small for DAISY parameters");

    if (iv.dtype == WasmDType::UInt8) {
        WasmArray out = WasmArray::create<double>({static_cast<std::size_t>(oh), static_cast<std::size_t>(ow), desc_len});
        daisy_into(iv.as_typed<std::uint8_t>(), opts, sigmas.data(), radii.data(), out.mut_ptr<double>());
        return out;
    }
    if (iv.dtype == WasmDType::Float32) {
        WasmArray out = WasmArray::create<float>({static_cast<std::size_t>(oh), static_cast<std::size_t>(ow), desc_len});
        daisy_into(iv.as_typed<float>(), opts, sigmas.data(), radii.data(), out.mut_ptr<float>());
        return out;
    }
    auto f64 = view_as_const<double>(iv);
    WasmArray out = WasmArray::create<double>({static_cast<std::size_t>(oh), static_cast<std::size_t>(ow), desc_len});
    daisy_into(f64.data(), opts, sigmas.data(), radii.data(), out.mut_ptr<double>());
    return out;
}

std::vector<WasmArray> feature_hog(std::uintptr_t img_ptr, int img_dtype, const std::vector<double>& img_shape,
                                   int orientations, int cell_r, int cell_c, int block_r, int block_c,
                                   int norm_int, bool visualize, bool transform_sqrt, bool feature_vector) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dtype, img_shape);
    if (iv.shape.size() != 2 && iv.shape.size() != 3) throw std::invalid_argument("hog expects 2D or 3D image");
    const HogOptions opts{
        static_cast<int>(iv.shape[0]), static_cast<int>(iv.shape[1]),
        iv.shape.size() == 2 ? 1 : static_cast<int>(iv.shape[2]),
        cell_r, cell_c, block_r, block_c, orientations, static_cast<HogNorm>(norm_int)
    };
    const std::size_t nr = static_cast<std::size_t>(opts.rows / cell_r - block_r + 1);
    const std::size_t nc = static_cast<std::size_t>(opts.cols / cell_c - block_c + 1);
    const std::vector<std::size_t> out_shape = feature_vector
        ? std::vector<std::size_t>{nr * nc * block_r * block_c * orientations}
        : std::vector<std::size_t>{nr, nc, static_cast<std::size_t>(block_r), static_cast<std::size_t>(block_c), static_cast<std::size_t>(orientations)};

    std::vector<WasmArray> results;
    const bool single = iv.dtype == WasmDType::Float32;
    results.push_back(single ? WasmArray::create<float>(out_shape) : WasmArray::create<double>(out_shape));
    if (visualize) {
        results.push_back(single ? WasmArray::create<float>({static_cast<std::size_t>(opts.rows), static_cast<std::size_t>(opts.cols)})
                                 : WasmArray::create<double>({static_cast<std::size_t>(opts.rows), static_cast<std::size_t>(opts.cols)}));
    }

    if (single) {
        float* vis_ptr = visualize ? results[1].mut_ptr<float>() : nullptr;
        if (transform_sqrt) {
            std::vector<float> sq(iv.n);
            const float* src = iv.as_typed<float>();
            for (std::size_t i = 0; i < iv.n; ++i) sq[i] = std::sqrt(src[i]);
            hog_into(sq.data(), opts, results[0].mut_ptr<float>(), vis_ptr);
        } else {
            hog_into(iv.as_typed<float>(), opts, results[0].mut_ptr<float>(), vis_ptr);
        }
    } else if (iv.dtype == WasmDType::UInt8 && !transform_sqrt) {
        double* vis_ptr = visualize ? results[1].mut_ptr<double>() : nullptr;
        hog_into(iv.as_typed<std::uint8_t>(), opts, results[0].mut_ptr<double>(), vis_ptr);
    } else {
        auto f64 = view_as_const<double>(iv);
        double* vis_ptr = visualize ? results[1].mut_ptr<double>() : nullptr;
        if (transform_sqrt) {
            std::vector<double> sq(iv.n);
            for (std::size_t i = 0; i < iv.n; ++i) sq[i] = std::sqrt(f64[i]);
            hog_into(sq.data(), opts, results[0].mut_ptr<double>(), vis_ptr);
        } else {
            hog_into(f64.data(), opts, results[0].mut_ptr<double>(), vis_ptr);
        }
    }
    return results;
}

namespace {

struct LbpLinearSample {
    int low, high;
    double weight;
};

struct LbpPointSample {
    double dy, dx;
    bool exact_int;
    int dx_int;
};

struct LbpSampleTables {
    int rows = 0;
    int cols = 0;
    int points = -1;
    double radius = 0.0;
    std::vector<LbpPointSample> offsets;
    std::vector<LbpLinearSample> y;
    std::vector<LbpLinearSample> x;
};

const LbpSampleTables& get_lbp_sample_tables(int rows, int cols, int points, double radius) {
    thread_local LbpSampleTables tables;
    if (tables.rows == rows && tables.cols == cols &&
        tables.points == points && tables.radius == radius) {
        return tables;
    }

    tables.points = -1;
    const auto stride = static_cast<std::size_t>(points);
    tables.offsets.resize(stride);
    tables.y.resize(static_cast<std::size_t>(rows) * stride);
    tables.x.resize(static_cast<std::size_t>(cols) * stride);

    constexpr double kPi = 3.14159265358979323846;
    for (int p = 0; p < points; ++p) {
        const double angle = 2.0 * kPi * p / points;
        const double dy = std::nearbyint(-radius * std::sin(angle) * 1e5) / 1e5;
        const double dx = std::nearbyint(radius * std::cos(angle) * 1e5) / 1e5;
        const bool exact_int = dy == std::floor(dy) && dx == std::floor(dx);
        tables.offsets[p] = {dy, dx, exact_int, exact_int ? static_cast<int>(dx) : 0};
    }

    auto fill_samples = [&](int count, double LbpPointSample::*offset,
                            std::vector<LbpLinearSample>& samples) {
        for (int i = 0; i < count; ++i) {
            auto* axis = samples.data() + static_cast<std::size_t>(i) * stride;
            for (int p = 0; p < points; ++p) {
                const double pos = i + tables.offsets[p].*offset;
                const int low = static_cast<int>(std::floor(pos));
                axis[p] = {low, static_cast<int>(std::ceil(pos)), pos - low};
            }
        }
    };
    fill_samples(rows, &LbpPointSample::dy, tables.y);
    fill_samples(cols, &LbpPointSample::dx, tables.x);

    tables.rows = rows;
    tables.cols = cols;
    tables.radius = radius;
    tables.points = points;
    return tables;
}

struct Lbp8Tables {
    std::array<std::uint8_t, 256> uniform{};
    std::array<std::uint8_t, 256> rotation{};
    std::array<std::uint8_t, 256> oriented_uniform{};
};

const Lbp8Tables& get_lbp8_tables() {
    static const Lbp8Tables tbl = [] {
        Lbp8Tables t;
        for (unsigned c = 0; c < 256; ++c) {
            int ones = 0, changes = 0, first_one = -1, first_zero = -1;
            bool prev = false;
            for (int p = 0; p < 8; ++p) {
                const bool bit = ((c >> p) & 1U) != 0;
                ones += bit;
                changes += (p != 0 && bit != prev);
                prev = bit;
                if (bit && first_one < 0) first_one = p;
                if (!bit && first_zero < 0) first_zero = p;
            }
            t.uniform[c] = static_cast<std::uint8_t>(changes <= 2 ? ones : 9);
            unsigned ror_min = c;
            unsigned rot = c;
            for (int p = 1; p < 8; ++p) {
                rot = (rot >> 1) | ((rot & 1U) << 7);
                if (rot < ror_min) ror_min = rot;
            }
            t.rotation[c] = static_cast<std::uint8_t>(ror_min);
            const int fixed = 8 * 7;
            if (changes > 2) t.oriented_uniform[c] = static_cast<std::uint8_t>(fixed + 2);
            else if (!ones) t.oriented_uniform[c] = 0;
            else if (ones == 8) t.oriented_uniform[c] = static_cast<std::uint8_t>(fixed + 1);
            else t.oriented_uniform[c] = static_cast<std::uint8_t>(
                1 + (ones - 1) * 8 + (first_one == 0 ? ones - first_zero : 8 - first_one));
        }
        return t;
    }();
    return tbl;
}

template <LbpMethod Method>
void lbp_u8_fast_impl(const std::uint8_t* image, int rows, int cols, int points,
                      double radius, double* output) {
    const auto& samples = get_lbp_sample_tables(rows, cols, points, radius);
    const LbpPointSample* offsets = samples.offsets.data();
    const LbpLinearSample* y = samples.y.data();
    const LbpLinearSample* x = samples.x.data();
    const int margin = static_cast<int>(std::ceil(radius));
    const Lbp8Tables* tbl8 = (points == 8 && Method != LbpMethod::variance)
        ? &get_lbp8_tables() : nullptr;

    slimcv::detail::partition(static_cast<std::size_t>(rows),
                                 slimcv::detail::active_workers(static_cast<std::size_t>(rows) * cols),
                                 [=](std::size_t begin, std::size_t end, std::size_t) {
        for (std::size_t yi = begin; yi < end; ++yi) {
            const LbpLinearSample* vertical = y + yi * points;
            std::array<const std::uint8_t*, 64> top{}, bottom{};
            for (int p = 0; p < points; ++p) {
                if (vertical[p].low >= 0 && vertical[p].low < rows)
                    top[p] = image + static_cast<std::size_t>(vertical[p].low) * cols;
                if (vertical[p].high >= 0 && vertical[p].high < rows)
                    bottom[p] = image + static_cast<std::size_t>(vertical[p].high) * cols;
            }
            const std::uint8_t* current = image + yi * cols;
            double* dest = output + yi * cols;

            auto emit_code = [&](int xi, unsigned code) {
                if (tbl8) {
                    if constexpr (Method == LbpMethod::uniform) dest[xi] = tbl8->uniform[code];
                    else if constexpr (Method == LbpMethod::rotation) dest[xi] = tbl8->rotation[code];
                    else if constexpr (Method == LbpMethod::oriented_uniform) dest[xi] = tbl8->oriented_uniform[code];
                    else dest[xi] = static_cast<double>(code);
                    return;
                }
                if constexpr (Method == LbpMethod::standard || Method == LbpMethod::rotation) {
                    unsigned minimum = code;
                    if constexpr (Method == LbpMethod::rotation) {
                        unsigned rot = code;
                        for (int p = 1; p < points; ++p) {
                            rot = (rot >> 1) | ((rot & 1U) << (points - 1));
                            if (rot < minimum) minimum = rot;
                        }
                    }
                    dest[xi] = static_cast<double>(minimum);
                } else {
                    int ones = 0, changes = 0, first_one = -1, first_zero = -1;
                    bool prev = false;
                    for (int p = 0; p < points; ++p) {
                        const bool bit = ((code >> p) & 1U) != 0;
                        ones += bit;
                        changes += (p != 0 && bit != prev);
                        prev = bit;
                        if constexpr (Method == LbpMethod::oriented_uniform) {
                            if (bit && first_one < 0) first_one = p;
                            if (!bit && first_zero < 0) first_zero = p;
                        }
                    }
                    if constexpr (Method == LbpMethod::uniform) {
                        dest[xi] = changes <= 2 ? ones : points + 1;
                    } else {
                        const int fixed = points * (points - 1);
                        if (changes > 2) dest[xi] = fixed + 2;
                        else if (!ones) dest[xi] = 0;
                        else if (ones == points) dest[xi] = fixed + 1;
                        else dest[xi] = 1 + (ones - 1) * points +
                                        (first_one == 0 ? ones - first_zero : points - first_one);
                    }
                }
            };

            auto interpolate_interior = [&](const LbpLinearSample& col, int p) {
                const double wx = col.weight;
                const double wy = vertical[p].weight;
                const double upper = (1.0 - wx) * top[p][col.low] + wx * top[p][col.high];
                const double lower = (1.0 - wx) * bottom[p][col.low] + wx * bottom[p][col.high];
                return (1.0 - wy) * upper + wy * lower;
            };

            auto run_scalar = [&](auto interior, int first, int last) {
                for (int xi = first; xi < last; ++xi) {
                    const LbpLinearSample* horizontal = x + static_cast<std::size_t>(xi) * points;
                    const std::uint8_t ctr = current[xi];
                    double sum = 0.0, squares = 0.0;
                    unsigned code = 0;
                    for (int p = 0; p < points; ++p) {
                        double v = 0.0;
                        if constexpr (decltype(interior)::value) {
                            if (offsets[p].exact_int) {
                                const std::uint8_t pv = top[p][xi + offsets[p].dx_int];
                                if constexpr (Method != LbpMethod::variance) {
                                    if (pv >= ctr) code |= (1U << p);
                                    continue;
                                }
                                v = static_cast<double>(pv);
                            } else {
                                v = interpolate_interior(horizontal[p], p);
                            }
                        } else {
                            const auto& col = horizontal[p];
                            auto get = [&](const std::uint8_t* row, int index) -> double {
                                if (!row || index < 0 || index >= cols) return 0.0;
                                return static_cast<double>(row[index]);
                            };
                            const double upper = (1.0 - col.weight) * get(top[p], col.low) +
                                                 col.weight * get(top[p], col.high);
                            const double lower = (1.0 - col.weight) * get(bottom[p], col.low) +
                                                 col.weight * get(bottom[p], col.high);
                            v = (1.0 - vertical[p].weight) * upper + vertical[p].weight * lower;
                        }
                        if constexpr (Method == LbpMethod::variance) {
                            sum += v;
                            squares += v * v;
                        } else {
                            if (v >= ctr) code |= (1U << p);
                        }
                    }
                    if constexpr (Method == LbpMethod::variance) {
                        const double variance = (squares - sum * sum / points) / points;
                        dest[xi] = variance != 0 ? variance : std::numeric_limits<double>::quiet_NaN();
                    } else {
                        emit_code(xi, code);
                    }
                }
            };

            const int row = static_cast<int>(yi);
            const int interior_end = cols - margin;
            if (row >= margin && row < rows - margin && margin < interior_end) {
                run_scalar(std::false_type{}, 0, margin);
                int xi = margin;
#ifdef __wasm_simd128__
                if constexpr (Method != LbpMethod::variance) {
                    if (points == 8 && radius == 1.0) {
                        const std::uint8_t* above = top[2];
                        const std::uint8_t* below = top[6];
                        const v128_t diagonal_weight = wasm_i32x4_splat(70711);
                        const v128_t axial_weight = wasm_i32x4_splat(29289);
                        const v128_t center_weight = wasm_i32x4_splat(129289);

                        for (; xi <= interior_end - 8; xi += 8) {
                            const v128_t center = wasm_u16x8_load8x8(current + xi);
                            const v128_t east = wasm_u16x8_load8x8(current + xi + 1);
                            const v128_t north = wasm_u16x8_load8x8(above + xi);
                            const v128_t west = wasm_u16x8_load8x8(current + xi - 1);
                            const v128_t south = wasm_u16x8_load8x8(below + xi);
                            const v128_t rhs_low = wasm_i32x4_mul(
                                center_weight, wasm_u32x4_extend_low_u16x8(center));
                            const v128_t rhs_high = wasm_i32x4_mul(
                                center_weight, wasm_u32x4_extend_high_u16x8(center));

                            v128_t packed = wasm_i16x8_splat(0);
                            auto append = [&](v128_t mask, int bit) {
                                packed = wasm_v128_or(
                                    packed, wasm_v128_and(mask, wasm_i16x8_splat(1 << bit)));
                            };
                            auto append_diagonal = [&](const std::uint8_t* address,
                                                       v128_t vertical_pixels,
                                                       v128_t horizontal_pixels, int p) {
                                const v128_t diagonal = wasm_u16x8_load8x8(address);
                                const v128_t axial = wasm_i16x8_add(vertical_pixels, horizontal_pixels);
                                const v128_t lhs_low = wasm_i32x4_add(
                                    wasm_i32x4_mul(diagonal_weight, wasm_u32x4_extend_low_u16x8(diagonal)),
                                    wasm_i32x4_mul(axial_weight, wasm_u32x4_extend_low_u16x8(axial)));
                                const v128_t lhs_high = wasm_i32x4_add(
                                    wasm_i32x4_mul(diagonal_weight, wasm_u32x4_extend_high_u16x8(diagonal)),
                                    wasm_i32x4_mul(axial_weight, wasm_u32x4_extend_high_u16x8(axial)));
                                append(wasm_i16x8_narrow_i32x4(
                                           wasm_i32x4_ge(lhs_low, rhs_low), wasm_i32x4_ge(lhs_high, rhs_high)),
                                       p);
                                append(wasm_i16x8_narrow_i32x4(
                                           wasm_i32x4_eq(lhs_low, rhs_low), wasm_i32x4_eq(lhs_high, rhs_high)),
                                       8 + p / 2);
                            };

                            append(wasm_u16x8_ge(east, center), 0);
                            append_diagonal(above + xi + 1, north, east, 1);
                            append(wasm_u16x8_ge(north, center), 2);
                            append_diagonal(above + xi - 1, north, west, 3);
                            append(wasm_u16x8_ge(west, center), 4);
                            append_diagonal(below + xi - 1, south, west, 5);
                            append(wasm_u16x8_ge(south, center), 6);
                            append_diagonal(below + xi + 1, south, east, 7);

                            std::uint16_t lanes[8];
                            wasm_v128_store(lanes, packed);
                            for (int lane = 0; lane < 8; ++lane) {
                                const int pixel = xi + lane;
                                std::uint8_t code = static_cast<std::uint8_t>(lanes[lane]);
                                const unsigned ties = lanes[lane] >> 8;
                                if (ties != 0) {
                                    // Floating-point interpolation can round an exact tie below the center.
                                    const LbpLinearSample* horizontal = x + static_cast<std::size_t>(pixel) * 8;
                                    for (int p = 1; p < 8; p += 2) {
                                        if ((ties & (1U << (p / 2))) &&
                                            interpolate_interior(horizontal[p], p) < current[pixel]) {
                                            code = static_cast<std::uint8_t>(code & ~(1U << p));
                                        }
                                    }
                                }
                                emit_code(pixel, code);
                            }
                        }
                    } else {
                        const v128_t vone = wasm_f64x2_splat(1.0);
                        for (; xi <= interior_end - 2; xi += 2) {
                            const LbpLinearSample* h0 = x + static_cast<std::size_t>(xi) * points;
                            const LbpLinearSample* h1 = h0 + points;
                            const std::uint8_t c0 = current[xi];
                            const std::uint8_t c1 = current[xi + 1];
                            const v128_t vc = wasm_f64x2_make(static_cast<double>(c0), static_cast<double>(c1));
                            unsigned code0 = 0, code1 = 0;
                            for (int p = 0; p < points; ++p) {
                                if (offsets[p].exact_int) {
                                    const std::uint8_t* sample_row = top[p];
                                    const int off = offsets[p].dx_int;
                                    if (sample_row[xi + off] >= c0) code0 |= (1U << p);
                                    if (sample_row[xi + 1 + off] >= c1) code1 |= (1U << p);
                                } else {
                                    const auto& col0 = h0[p];
                                    const auto& col1 = h1[p];
                                    const v128_t vwx = wasm_f64x2_make(col0.weight, col1.weight);
                                    const v128_t v1mx = wasm_f64x2_sub(vone, vwx);
                                    const v128_t vwy = wasm_f64x2_splat(vertical[p].weight);
                                    const v128_t v1my = wasm_f64x2_sub(vone, vwy);
                                    const std::uint8_t* tp = top[p];
                                    const std::uint8_t* bp = bottom[p];
                                    const v128_t tl = wasm_f64x2_make(double(tp[col0.low]), double(tp[col1.low]));
                                    const v128_t th = wasm_f64x2_make(double(tp[col0.high]), double(tp[col1.high]));
                                    const v128_t bl = wasm_f64x2_make(double(bp[col0.low]), double(bp[col1.low]));
                                    const v128_t bh = wasm_f64x2_make(double(bp[col0.high]), double(bp[col1.high]));
                                    const v128_t upper = wasm_f64x2_add(wasm_f64x2_mul(v1mx, tl), wasm_f64x2_mul(vwx, th));
                                    const v128_t lower = wasm_f64x2_add(wasm_f64x2_mul(v1mx, bl), wasm_f64x2_mul(vwx, bh));
                                    const v128_t vv = wasm_f64x2_add(wasm_f64x2_mul(v1my, upper), wasm_f64x2_mul(vwy, lower));
                                    const int mask = wasm_i64x2_bitmask(wasm_f64x2_ge(vv, vc));
                                    if (mask & 1) code0 |= (1U << p);
                                    if (mask & 2) code1 |= (1U << p);
                                }
                            }
                            emit_code(xi, code0);
                            emit_code(xi + 1, code1);
                        }
                    }
                }
#endif
                run_scalar(std::true_type{}, xi, interior_end);
                run_scalar(std::false_type{}, interior_end, cols);
            } else {
                run_scalar(std::false_type{}, 0, cols);
            }
        }
    });
}

} // namespace

WasmArray feature_local_binary_pattern(std::uintptr_t img_ptr, int img_dtype, const std::vector<double>& img_shape,
                                       int points, double radius, int method_int) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dtype, img_shape);
    if (iv.shape.size() != 2) throw std::invalid_argument("local_binary_pattern expects 2D image");
    auto u8 = view_as_const<std::uint8_t>(iv);
    WasmArray out = WasmArray::create<double>(iv.shape);
    const int rows = static_cast<int>(iv.shape[0]);
    const int cols = static_cast<int>(iv.shape[1]);
    const LbpMethod method = static_cast<LbpMethod>(method_int);
    if (rows > 0 && cols > 0 && points >= 1 && points <= 31 &&
        std::isfinite(radius) && radius >= 0.0 && radius <= 1e6) {
        switch (method) {
            case LbpMethod::standard: lbp_u8_fast_impl<LbpMethod::standard>(u8.data(), rows, cols, points, radius, out.mut_ptr<double>()); return out;
            case LbpMethod::rotation: lbp_u8_fast_impl<LbpMethod::rotation>(u8.data(), rows, cols, points, radius, out.mut_ptr<double>()); return out;
            case LbpMethod::uniform: lbp_u8_fast_impl<LbpMethod::uniform>(u8.data(), rows, cols, points, radius, out.mut_ptr<double>()); return out;
            case LbpMethod::oriented_uniform: lbp_u8_fast_impl<LbpMethod::oriented_uniform>(u8.data(), rows, cols, points, radius, out.mut_ptr<double>()); return out;
            case LbpMethod::variance: lbp_u8_fast_impl<LbpMethod::variance>(u8.data(), rows, cols, points, radius, out.mut_ptr<double>()); return out;
        }
    }
    local_binary_pattern_into(u8.data(), rows, cols, points, radius, method, out.mut_ptr<double>());
    return out;
}

WasmArray feature_match_template(std::uintptr_t img_ptr, int img_dtype, const std::vector<double>& img_shape,
                                 std::uintptr_t tmpl_ptr, int tmpl_dtype, const std::vector<double>& tmpl_shape,
                                 bool pad_input, int mode, double constant_values) {
    const auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dtype, img_shape);
    const auto tv = WasmInputView::from_wasm_heap(tmpl_ptr, tmpl_dtype, tmpl_shape);
    const auto rank = iv.shape.size();
    if (rank < 1 || rank > 4 || tv.shape.size() != rank)
        throw std::invalid_argument("match_template expects image and template of equal rank from 1 to 4");
    if (!iv.n || !tv.n) throw std::invalid_argument("Image and template must not be empty");
    std::vector<std::size_t> shape(rank);
    for (std::size_t d = 0; d < rank; ++d) {
        if (tv.shape[d] > iv.shape[d]) throw std::invalid_argument("Template is larger than image");
        shape[d] = pad_input ? iv.shape[d] : iv.shape[d] - tv.shape[d] + 1;
    }
    const auto border = static_cast<TemplatePadding>(mode);
    const auto match = [&]<class T>() {
        const auto image = view_as_const<T>(iv), pattern = view_as_const<T>(tv);
        auto out = WasmArray::create<T>(std::move(shape));
        auto* output = out.template mut_ptr<T>();
        bool ok;
        if (rank == 2 && border == TemplatePadding::constant) {
            const TemplateMatchOptions opts{int(iv.shape[0]), int(iv.shape[1]), int(tv.shape[0]), int(tv.shape[1]),
                                            pad_input, constant_values};
            ok = match_template_into(image.data(), pattern.data(), opts, output);
        } else {
            ok = match_template_into(image.data(), pattern.data(), iv.shape, tv.shape, pad_input,
                                     border, constant_values, output);
        }
        if (!ok) throw std::runtime_error("match_template failed for nonfinite or poorly conditioned input");
        return out;
    };
    if (iv.dtype == WasmDType::Float32 && tv.dtype == WasmDType::Float32)
        return match.template operator()<float>();
    return match.template operator()<double>();
}

int feature_multiblock_lbp(std::uintptr_t img_ptr, int img_dtype, const std::vector<double>& img_shape,
                           int r, int c, int width, int height) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dtype, img_shape);
    if (iv.shape.size() != 2) throw std::invalid_argument("multiblock_lbp expects 2D integral image");
    if (r < 0 || c < 0 || width <= 0 || height <= 0 ||
        r + 3 * height > static_cast<int>(iv.shape[0]) ||
        c + 3 * width > static_cast<int>(iv.shape[1])) {
        throw std::invalid_argument("the 3x3 LBP grid must fit inside the integral image");
    }
    auto f32 = view_as_const<float>(iv);
    return multiblock_lbp(f32.data(), static_cast<int>(iv.shape[1]), r, c, width, height);
}

WasmArray feature_multiscale_basic_features(std::uintptr_t img_ptr, int img_dtype, const std::vector<double>& img_shape,
                                            bool intensity, bool edges, bool texture, const std::vector<double>& sigmas) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dtype, img_shape);
    if (iv.shape.size() != 2 && iv.shape.size() != 3) {
        throw std::invalid_argument("multiscale_basic_features expects 2D or 3D image");
    }
    const BasicFeatureOptions opts{
        static_cast<int>(iv.shape[0]), static_cast<int>(iv.shape[1]),
        iv.shape.size() == 2 ? 1 : static_cast<int>(iv.shape[2]),
        intensity, edges, texture
    };
    const std::size_t per_scale = static_cast<std::size_t>(intensity) + static_cast<std::size_t>(edges) + 2 * static_cast<std::size_t>(texture);
    const std::size_t n_feat = static_cast<std::size_t>(opts.channels) * per_scale * sigmas.size();
    WasmArray out = WasmArray::create<float>({iv.shape[0], iv.shape[1], n_feat});
    if (iv.dtype == WasmDType::UInt8) {
        multiscale_basic_features_into(iv.as_typed<std::uint8_t>(), opts, sigmas.data(), static_cast<int>(sigmas.size()), out.mut_ptr<float>());
    } else if (iv.dtype == WasmDType::Float32) {
        multiscale_basic_features_into(iv.as_typed<float>(), opts, sigmas.data(), static_cast<int>(sigmas.size()), out.mut_ptr<float>());
    } else {
        auto f64 = view_as_const<double>(iv);
        multiscale_basic_features_into(f64.data(), opts, sigmas.data(), static_cast<int>(sigmas.size()), out.mut_ptr<float>());
    }
    return out;
}

// ---------------------------------------------------------------------------
// 12. Fisher vector & GMM EM primitives
// ---------------------------------------------------------------------------
std::vector<WasmArray> feature_diagonal_gmm_expectation(
        std::uintptr_t d_ptr, int d_dt, const std::vector<double>& d_sh,
        std::uintptr_t w_ptr, int w_dt, const std::vector<double>& w_sh,
        std::uintptr_t m_ptr, int m_dt, const std::vector<double>& m_sh,
        std::uintptr_t p_ptr, int p_dt, const std::vector<double>& p_sh) {
    auto dv = WasmInputView::from_wasm_heap(d_ptr, d_dt, d_sh);
    auto wv = WasmInputView::from_wasm_heap(w_ptr, w_dt, w_sh);
    auto mv = WasmInputView::from_wasm_heap(m_ptr, m_dt, m_sh);
    auto pv = WasmInputView::from_wasm_heap(p_ptr, p_dt, p_sh);
    auto d = view_as_const<double>(dv);
    auto w = view_as_const<double>(wv);
    auto m = view_as_const<double>(mv);
    auto p = view_as_const<double>(pv);

    const std::size_t rows = dv.shape[0];
    const std::size_t dims = dv.shape[1];
    const std::size_t comps = wv.shape[0];
    DiagonalMixtureView model{w.data(), m.data(), p.data(), comps, dims};
    WasmArray log_dens = WasmArray::create<double>({rows});
    WasmArray log_resp = WasmArray::create<double>({rows, comps});
    if (!diagonal_gmm_expectation(d.data(), rows, model, log_dens.mut_ptr<double>(), log_resp.mut_ptr<double>())) {
        throw std::runtime_error("diagonal_gmm_expectation failed");
    }
    std::vector<WasmArray> out;
    out.push_back(std::move(log_dens));
    out.push_back(std::move(log_resp));
    return out;
}

std::vector<WasmArray> feature_diagonal_gmm_maximization(
        std::uintptr_t d_ptr, int d_dt, const std::vector<double>& d_sh,
        std::uintptr_t lr_ptr, int lr_dt, const std::vector<double>& lr_sh,
        double reg_covar) {
    auto dv = WasmInputView::from_wasm_heap(d_ptr, d_dt, d_sh);
    auto lrv = WasmInputView::from_wasm_heap(lr_ptr, lr_dt, lr_sh);
    auto d = view_as_const<double>(dv);
    auto lr = view_as_const<double>(lrv);
    const std::size_t rows = dv.shape[0];
    const std::size_t dims = dv.shape[1];
    const std::size_t comps = lrv.shape[1];

    WasmArray weights = WasmArray::create<double>({comps});
    WasmArray means = WasmArray::create<double>({comps, dims});
    WasmArray covars = WasmArray::create<double>({comps, dims});
    WasmArray prec_chol = WasmArray::create<double>({comps, dims});
    if (!diagonal_gmm_maximization(d.data(), rows, dims, comps, lr.data(), reg_covar,
                                   weights.mut_ptr<double>(), means.mut_ptr<double>(),
                                   covars.mut_ptr<double>(), prec_chol.mut_ptr<double>())) {
        throw std::runtime_error("diagonal_gmm_maximization failed");
    }
    std::vector<WasmArray> out;
    out.push_back(std::move(weights));
    out.push_back(std::move(means));
    out.push_back(std::move(covars));
    out.push_back(std::move(prec_chol));
    return out;
}

WasmArray feature_fisher_vector(
        std::uintptr_t d_ptr, int d_dt, const std::vector<double>& d_sh,
        std::uintptr_t w_ptr, int w_dt, const std::vector<double>& w_sh,
        std::uintptr_t m_ptr, int m_dt, const std::vector<double>& m_sh,
        std::uintptr_t p_ptr, int p_dt, const std::vector<double>& p_sh,
        std::uintptr_t c_ptr, int c_dt, const std::vector<double>& c_sh,
        bool improved, double alpha) {
    auto dv = WasmInputView::from_wasm_heap(d_ptr, d_dt, d_sh);
    auto wv = WasmInputView::from_wasm_heap(w_ptr, w_dt, w_sh);
    auto mv = WasmInputView::from_wasm_heap(m_ptr, m_dt, m_sh);
    auto pv = WasmInputView::from_wasm_heap(p_ptr, p_dt, p_sh);
    auto cv = WasmInputView::from_wasm_heap(c_ptr, c_dt, c_sh);
    auto d = view_as_const<double>(dv);
    auto w = view_as_const<double>(wv);
    auto m = view_as_const<double>(mv);
    auto p = view_as_const<double>(pv);
    auto c = view_as_const<double>(cv);

    const std::size_t rows = dv.shape[0];
    const std::size_t dims = dv.shape[1];
    const std::size_t comps = wv.shape[0];
    DiagonalMixtureView model{w.data(), m.data(), p.data(), comps, dims};
    WasmArray out = WasmArray::create<double>({comps * (1 + 2 * dims)});
    if (!fisher_vector(d.data(), rows, model, c.data(), improved, alpha, out.mut_ptr<double>())) {
        throw std::runtime_error("fisher_vector failed for invalid/nonfinite inputs");
    }
    return out;
}

// ---------------------------------------------------------------------------
// 13. Gray-level co-occurrence matrix & properties
// ---------------------------------------------------------------------------
WasmArray feature_graycomatrix(std::uintptr_t img_ptr, int img_dtype, const std::vector<double>& img_shape,
                               const std::vector<double>& distances, const std::vector<double>& angles,
                               int levels_i, bool symmetric, bool normed) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dtype, img_shape);
    if (iv.shape.size() != 2) throw std::invalid_argument("graycomatrix expects a 2D image");
    GrayIntegerType git;
    switch (iv.dtype) {
        case WasmDType::Bool:
        case WasmDType::UInt8: git = GrayIntegerType::u8; break;
        case WasmDType::Int8: git = GrayIntegerType::i8; break;
        case WasmDType::UInt16: git = GrayIntegerType::u16; break;
        case WasmDType::Int16: git = GrayIntegerType::i16; break;
        case WasmDType::UInt32: git = GrayIntegerType::u32; break;
        case WasmDType::Int32: git = GrayIntegerType::i32; break;
        case WasmDType::UInt64: git = GrayIntegerType::u64; break;
        case WasmDType::Int64: git = GrayIntegerType::i64; break;
        default: throw std::invalid_argument("graycomatrix requires an integer image");
    }
    const std::size_t rows = iv.shape[0], cols = iv.shape[1];
    const std::ptrdiff_t item = static_cast<std::ptrdiff_t>(dtype_size(iv.dtype));
    GrayImageView view{iv.ptr, rows, cols, static_cast<std::ptrdiff_t>(cols) * item, item, git, false, true};
    const std::size_t levels = static_cast<std::size_t>(levels_i);
    auto res = graycomatrix(view, distances, angles, levels, symmetric, normed, 0);
    const std::vector<std::size_t> out_shape{res.levels, res.levels, res.distances, res.angles};
    if (normed) {
        return WasmArray::from_vector(res.probabilities, out_shape);
    }
    return WasmArray::from_vector(res.counts, out_shape);
}

WasmArray feature_graycoprops(std::uintptr_t p_ptr, int p_dtype, const std::vector<double>& p_shape,
                              const std::string& prop_name) {
    auto pv = WasmInputView::from_wasm_heap(p_ptr, p_dtype, p_shape);
    if (pv.shape.size() != 4 || pv.shape[0] != pv.shape[1]) {
        throw std::invalid_argument("graycoprops expects 4D array with equal first two dimensions");
    }
    GrayProperty prop = GrayProperty::invalid;
    if (prop_name == "contrast") prop = GrayProperty::contrast;
    else if (prop_name == "dissimilarity") prop = GrayProperty::dissimilarity;
    else if (prop_name == "homogeneity") prop = GrayProperty::homogeneity;
    else if (prop_name == "ASM") prop = GrayProperty::ASM;
    else if (prop_name == "energy") prop = GrayProperty::energy;
    else if (prop_name == "mean") prop = GrayProperty::mean;
    else if (prop_name == "variance") prop = GrayProperty::variance;
    else if (prop_name == "std") prop = GrayProperty::stddev;
    else if (prop_name == "entropy") prop = GrayProperty::entropy;
    else if (prop_name == "correlation") prop = GrayProperty::correlation;
    else throw std::invalid_argument(prop_name + " is an invalid property");

    auto f64 = view_as_const<double>(pv);
    const std::size_t L = pv.shape[0], D = pv.shape[2], A = pv.shape[3];
    const std::ptrdiff_t s3 = 8;
    const std::ptrdiff_t s2 = static_cast<std::ptrdiff_t>(A) * s3;
    const std::ptrdiff_t s1 = static_cast<std::ptrdiff_t>(D) * s2;
    const std::ptrdiff_t s0 = static_cast<std::ptrdiff_t>(L) * s1;
    GrayProbabilityView view{f64.data(), L, D, A, {s0, s1, s2, s3}, GrayNumericType::f64, false};
    auto res = graycoprops(view, prop, 0, nullptr, nullptr);
    return WasmArray::from_vector(res.values, {res.distances, res.angles});
}

// ---------------------------------------------------------------------------
// 14. Haar-like features & drawing
// ---------------------------------------------------------------------------
FeatureHaarCoordResult feature_haar_like_feature_coord(int width, int height, const std::vector<int>& kind_ints) {
    static const char* kNames[5] = {"type-2-x", "type-2-y", "type-3-x", "type-3-y", "type-4"};
    std::vector<int> flat_rects;
    std::vector<int> rect_counts;
    std::vector<std::string> types;
    for (int ki : kind_ints) {
        const auto kind = static_cast<HaarKind>(ki);
        const std::size_t cnt = haar_feature_count(width, height, kind);
        const std::size_t blocks = haar_rectangle_count(kind);
        std::vector<HaarLikeFeature> feats(cnt);
        if (cnt > 0) haar_coordinates(width, height, kind, feats.data(), cnt);
        for (const auto& f : feats) {
            rect_counts.push_back(static_cast<int>(blocks));
            types.emplace_back(kNames[ki]);
            for (std::size_t b = 0; b < blocks; ++b) {
                flat_rects.push_back(f.rectangles[b].top);
                flat_rects.push_back(f.rectangles[b].left);
                flat_rects.push_back(f.rectangles[b].bottom);
                flat_rects.push_back(f.rectangles[b].right);
            }
        }
    }
    return {
        WasmArray::from_vector(flat_rects, {flat_rects.size() / 4, 4}),
        WasmArray::from_vector(rect_counts, {rect_counts.size()}),
        std::move(types)
    };
}

WasmArray feature_haar_generated_values(std::uintptr_t img_ptr, int img_dtype, const std::vector<double>& img_shape,
                                        const std::vector<int>& kind_ints) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dtype, img_shape);
    if (iv.shape.size() != 2) throw std::invalid_argument("haar_like_feature expects 2D integral ROI");
    const int height = static_cast<int>(iv.shape[0]);
    const int width = static_cast<int>(iv.shape[1]);
    std::vector<std::size_t> counts;
    std::size_t total = 0;
    for (int ki : kind_ints) {
        const std::size_t c = haar_feature_count(width, height, static_cast<HaarKind>(ki));
        counts.push_back(c);
        total += c;
    }
    const PixelType pt = to_pixel_type(iv.dtype);
    WasmArray out = iv.dtype == WasmDType::Float32 ? WasmArray::create<float>({total})
        : iv.dtype == WasmDType::Float64 ? WasmArray::create<double>({total})
        : WasmArray::create<std::int64_t>({total});
    std::uint8_t* ptr = out.bytes.data();
    const std::size_t item = dtype_size(out.dtype);
    for (std::size_t i = 0; i < kind_ints.size(); ++i) {
        haar_generated_values(iv.ptr, pt, width, height, static_cast<HaarKind>(kind_ints[i]), ptr, counts[i]);
        ptr += counts[i] * item;
    }
    return out;
}

WasmArray feature_haar_selected_values(std::uintptr_t img_ptr, int img_dtype, const std::vector<double>& img_shape,
                                       const std::vector<int>& kind_ints, const std::vector<int>& rects_flat) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dtype, img_shape);
    if (iv.shape.size() != 2) throw std::invalid_argument("haar_like_feature expects 2D integral ROI");
    const int height = static_cast<int>(iv.shape[0]);
    const int width = static_cast<int>(iv.shape[1]);
    std::vector<HaarLikeFeature> features;
    features.reserve(kind_ints.size());
    std::size_t offset = 0;
    for (int ki : kind_ints) {
        HaarLikeFeature f{static_cast<HaarKind>(ki), {}};
        const std::size_t blocks = haar_rectangle_count(f.kind);
        for (std::size_t b = 0; b < blocks; ++b) {
            f.rectangles[b] = {rects_flat[offset], rects_flat[offset + 1], rects_flat[offset + 2], rects_flat[offset + 3]};
            offset += 4;
        }
        features.push_back(f);
    }
    const PixelType pt = to_pixel_type(iv.dtype);
    WasmArray out = iv.dtype == WasmDType::Float32 ? WasmArray::create<float>({features.size()})
        : iv.dtype == WasmDType::Float64 ? WasmArray::create<double>({features.size()})
        : WasmArray::create<std::int64_t>({features.size()});
    haar_selected_values(iv.ptr, pt, width, height, features.data(), out.bytes.data(), features.size());
    return out;
}

template <typename T>
static void blend_haar_fallback(const T* src, T* dst,
                                std::size_t rows, std::size_t cols, std::size_t channels,
                                const HaarFeatures& features, const std::vector<std::size_t>& sel_sz,
                                bool has_selection, const std::array<double, 3>& pos,
                                const std::array<double, 3>& neg, double alpha) {
    for (std::size_t i = 0; i < rows * cols; ++i) {
        dst[3 * i] = channels == 1 ? src[i] : src[3 * i];
        dst[3 * i + 1] = channels == 1 ? src[i] : src[3 * i + 1];
        dst[3 * i + 2] = channels == 1 ? src[i] : src[3 * i + 2];
    }
    const auto& order = has_selection ? sel_sz : [&]() {
        std::vector<std::size_t> all(features.size());
        std::iota(all.begin(), all.end(), 0);
        return all;
    }();
    for (std::size_t idx : order) {
        for (std::size_t b = 0; b < features[idx].size(); ++b) {
            const auto& rect = features[idx][b];
            const auto& col = (b % 2 == 0) ? pos : neg;
            const std::int64_t r0 = std::max<std::int64_t>(0, rect.row_start);
            const std::int64_t r1 = std::min<std::int64_t>(static_cast<std::int64_t>(rows) - 1, rect.row_end);
            const std::int64_t c0 = std::max<std::int64_t>(0, rect.column_start);
            const std::int64_t c1 = std::min<std::int64_t>(static_cast<std::int64_t>(cols) - 1, rect.column_end);
            for (std::int64_t rr = r0; rr <= r1; ++rr) {
                for (std::int64_t cc = c0; cc <= c1; ++cc) {
                    const std::size_t p = (static_cast<std::size_t>(rr) * cols + static_cast<std::size_t>(cc)) * 3;
                    for (int ch = 0; ch < 3; ++ch) {
                        dst[p + ch] = static_cast<T>((1.0 - alpha) * dst[p + ch] + alpha * col[ch]);
                    }
                }
            }
        }
    }
}

WasmArray feature_draw_haar_like_feature(std::uintptr_t img_ptr, int img_dtype, const std::vector<double>& img_shape,
                                         int r, int c, const std::vector<int>& rects_flat,
                                         const std::vector<int>& rect_counts, const std::vector<int>& selection,
                                         bool has_selection, const std::vector<double>& pos_color,
                                         const std::vector<double>& neg_color, double alpha) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dtype, img_shape);
    if (iv.shape.size() != 2 && iv.shape.size() != 3) {
        throw std::invalid_argument("draw_haar_like_feature expects 2D or 3D image");
    }
    const std::size_t rows = iv.shape[0], cols = iv.shape[1];
    const std::size_t channels = iv.shape.size() == 2 ? 1 : iv.shape[2];
    if (channels != 1 && channels != 3) throw std::invalid_argument("Expected 1 or 3 channels");

    HaarFeatures features(rect_counts.size());
    std::size_t offset = 0;
    for (std::size_t i = 0; i < rect_counts.size(); ++i) {
        for (int b = 0; b < rect_counts[i]; ++b) {
            features[i].push_back({
                static_cast<std::int64_t>(r) + rects_flat[offset],
                static_cast<std::int64_t>(c) + rects_flat[offset + 1],
                static_cast<std::int64_t>(r) + rects_flat[offset + 2],
                static_cast<std::int64_t>(c) + rects_flat[offset + 3]
            });
            offset += 4;
        }
    }
    std::vector<std::size_t> sel_sz(selection.begin(), selection.end());
    const std::array<double, 3> pos{pos_color[0], pos_color[1], pos_color[2]};
    const std::array<double, 3> neg{neg_color[0], neg_color[1], neg_color[2]};

    WasmArray converted;
    const void* src_ptr = iv.ptr;
    PixelType pt = to_pixel_type(iv.dtype);
    if (iv.dtype != WasmDType::Bool && iv.dtype != WasmDType::UInt8 &&
        iv.dtype != WasmDType::Float32 && iv.dtype != WasmDType::Float64) {
        converted = as_float_normalized(iv, false);
        src_ptr = converted.bytes.data();
        pt = PixelType::float64;
    }
    const bool out_f32 = (pt == PixelType::float32);
    WasmArray out = out_f32 ? WasmArray::create<float>({rows, cols, 3}) : WasmArray::create<double>({rows, cols, 3});
    if (!draw_haar_like_feature_into(src_ptr, iv.n, pt, rows, cols, channels,
                                     out.bytes.data(), out.numel(), features,
                                     has_selection ? &sel_sz : nullptr, pos, neg, alpha)) {
        // Fallback blend if coordinates/alpha outside fast-path constraints
        WasmArray base = as_float_normalized(iv, out_f32);
        if (out_f32) {
            blend_haar_fallback(base.ptr<float>(), out.mut_ptr<float>(), rows, cols, channels,
                                features, sel_sz, has_selection, pos, neg, alpha);
        } else {
            blend_haar_fallback(base.ptr<double>(), out.mut_ptr<double>(), rows, cols, channels,
                                features, sel_sz, has_selection, pos, neg, alpha);
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// 15. draw_multiblock_lbp
// ---------------------------------------------------------------------------
WasmArray feature_draw_multiblock_lbp(std::uintptr_t img_ptr, int img_dtype, const std::vector<double>& img_shape,
                                      int r, int c, int width, int height, int lbp_code,
                                      const std::vector<double>& greater, const std::vector<double>& less, double alpha) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dtype, img_shape);
    if (iv.shape.size() != 2 && iv.shape.size() != 3) {
        throw std::invalid_argument("draw_multiblock_lbp expects 2D or 3D image");
    }
    std::vector<std::ptrdiff_t> shape(iv.shape.begin(), iv.shape.end());
    std::vector<std::ptrdiff_t> strides(iv.shape.size());
    std::ptrdiff_t stride = static_cast<std::ptrdiff_t>(dtype_size(iv.dtype));
    for (std::size_t d = iv.shape.size(); d-- > 0;) {
        strides[d] = stride;
        stride *= shape[d];
    }
    MultiblockLbpInput input{{iv.ptr, shape, strides, dtype_size(iv.dtype)}, to_pixel_type(iv.dtype), false, false};
    MultiblockLbpParameters p;
    p.r = r;
    p.c = c;
    p.width = width;
    p.height = height;
    p.code = lbp_code;
    p.alpha = alpha;
    p.greater = {greater, {static_cast<std::ptrdiff_t>(greater.size())}};
    p.less = {less, {static_cast<std::ptrdiff_t>(less.size())}};
    p.first_product_float32 = (iv.dtype == WasmDType::Float32);

    auto res = draw_multiblock_lbp(input, p);
    std::vector<std::size_t> out_shape(res.shape.begin(), res.shape.end());
    if (res.is_float32) {
        return WasmArray::from_vector(res.float32, out_shape);
    }
    return WasmArray::from_vector(res.float64, out_shape);
}

// ---------------------------------------------------------------------------
// 16. match_descriptors
// ---------------------------------------------------------------------------
WasmArray feature_match_descriptors(std::uintptr_t d1_ptr, int d1_dt, const std::vector<double>& d1_sh,
                                    std::uintptr_t d2_ptr, int d2_dt, const std::vector<double>& d2_sh,
                                    const std::string& metric, double p_norm, double max_distance,
                                    bool cross_check, double max_ratio) {
    auto v1 = WasmInputView::from_wasm_heap(d1_ptr, d1_dt, d1_sh);
    auto v2 = WasmInputView::from_wasm_heap(d2_ptr, d2_dt, d2_sh);
    if (v1.shape.size() != 2 || v2.shape.size() != 2 || v1.shape[1] != v2.shape[1]) {
        throw std::invalid_argument("descriptors must be 2D arrays with equal number of columns");
    }
    const std::size_t n1 = v1.shape[0], n2 = v2.shape[0], cols = v1.shape[1];
    if (n1 == 0 || n2 == 0) {
        return WasmArray::create<std::int32_t>({0, 2});
    }

    const std::string m = metric.empty() ? (v1.dtype == WasmDType::Bool && v2.dtype == WasmDType::Bool ? "hamming" : "euclidean") : metric;
    if (v1.dtype == WasmDType::Bool && v2.dtype == WasmDType::Bool && m == "hamming" &&
        n1 <= match_descriptors_max_rows && n2 <= match_descriptors_max_rows && cols <= match_descriptors_max_width) {
        std::vector<DescriptorMatch> matches;
        if (match_descriptors_bool(v1.as_typed<std::uint8_t>(), n1, v2.as_typed<std::uint8_t>(), n2, cols,
                                   {max_distance, cross_check, max_ratio}, matches)) {
            WasmArray out = WasmArray::create<std::int32_t>({matches.size(), 2});
            auto* dst = out.mut_ptr<std::int32_t>();
            for (std::size_t i = 0; i < matches.size(); ++i) {
                dst[2 * i] = static_cast<std::int32_t>(matches[i][0]);
                dst[2 * i + 1] = static_cast<std::int32_t>(matches[i][1]);
            }
            return out;
        }
    }

    auto a = view_as_const<double>(v1);
    auto b = view_as_const<double>(v2);
    std::vector<double> dist(n1 * n2);
    for (std::size_t i = 0; i < n1; ++i) {
        const double* row1 = a.data() + i * cols;
        for (std::size_t j = 0; j < n2; ++j) {
            const double* row2 = b.data() + j * cols;
            double d = 0.0;
            if (m == "hamming") {
                std::size_t diff = 0;
                for (std::size_t k = 0; k < cols; ++k) {
                    if (row1[k] != row2[k]) ++diff;
                }
                d = static_cast<double>(diff) / static_cast<double>(cols);
            } else if (m == "sqeuclidean") {
                for (std::size_t k = 0; k < cols; ++k) {
                    const double df = row1[k] - row2[k];
                    d += df * df;
                }
            } else if (m == "euclidean") {
                for (std::size_t k = 0; k < cols; ++k) {
                    const double df = row1[k] - row2[k];
                    d += df * df;
                }
                d = std::sqrt(d);
            } else if (m == "cityblock" || m == "manhattan") {
                for (std::size_t k = 0; k < cols; ++k) {
                    d += std::abs(row1[k] - row2[k]);
                }
            } else if (m == "cosine") {
                double dot = 0.0, nrm1 = 0.0, nrm2 = 0.0;
                for (std::size_t k = 0; k < cols; ++k) {
                    dot += row1[k] * row2[k];
                    nrm1 += row1[k] * row1[k];
                    nrm2 += row2[k] * row2[k];
                }
                const double denom = std::sqrt(nrm1) * std::sqrt(nrm2);
                d = denom > 0.0 ? (1.0 - dot / denom) : 1.0;
            } else if (m == "minkowski") {
                for (std::size_t k = 0; k < cols; ++k) {
                    d += std::pow(std::abs(row1[k] - row2[k]), p_norm);
                }
                d = std::pow(d, 1.0 / p_norm);
            } else {
                throw std::invalid_argument("Unsupported distance metric: " + m);
            }
            dist[i * n2 + j] = d;
        }
    }

    std::vector<std::size_t> best2_for_1(n1, 0);
    std::vector<std::size_t> second2_for_1(n1, 0);
    for (std::size_t i = 0; i < n1; ++i) {
        double d0 = std::numeric_limits<double>::infinity(), d1 = std::numeric_limits<double>::infinity();
        std::size_t idx0 = 0, idx1 = 0;
        for (std::size_t j = 0; j < n2; ++j) {
            const double val = dist[i * n2 + j];
            if (val < d0) {
                d1 = d0; idx1 = idx0;
                d0 = val; idx0 = j;
            } else if (val < d1) {
                d1 = val; idx1 = j;
            }
        }
        best2_for_1[i] = idx0;
        second2_for_1[i] = idx1;
    }

    std::vector<std::size_t> best1_for_2;
    if (cross_check) {
        best1_for_2.resize(n2);
        for (std::size_t j = 0; j < n2; ++j) {
            double d0 = std::numeric_limits<double>::infinity();
            std::size_t idx0 = 0;
            for (std::size_t i = 0; i < n1; ++i) {
                const double val = dist[i * n2 + j];
                if (val < d0) { d0 = val; idx0 = i; }
            }
            best1_for_2[j] = idx0;
        }
    }

    std::vector<std::pair<std::int32_t, std::int32_t>> matches;
    for (std::size_t i = 0; i < n1; ++i) {
        const std::size_t j = best2_for_1[i];
        if (cross_check && best1_for_2[j] != i) continue;
        const double d_best = dist[i * n2 + j];
        if (d_best > max_distance) continue;
        if (max_ratio < 1.0 && n2 > 1) {
            const double d_second = dist[i * n2 + second2_for_1[i]];
            if (d_second == 0.0 || d_best / d_second >= max_ratio) continue;
        }
        matches.emplace_back(static_cast<std::int32_t>(i), static_cast<std::int32_t>(j));
    }

    WasmArray out = WasmArray::create<std::int32_t>({matches.size(), 2});
    auto* dst = out.mut_ptr<std::int32_t>();
    for (std::size_t i = 0; i < matches.size(); ++i) {
        dst[2 * i] = matches[i].first;
        dst[2 * i + 1] = matches[i].second;
    }
    return out;
}

} // namespace slimcv::wasm::feature

EMSCRIPTEN_BINDINGS(slimcv_feature) {
    using namespace emscripten;
    using namespace slimcv::wasm::feature;

    value_object<slimcv::CascadeDetection>("feature_CascadeDetection")
        .field("r", &slimcv::CascadeDetection::r)
        .field("c", &slimcv::CascadeDetection::c)
        .field("width", &slimcv::CascadeDetection::width)
        .field("height", &slimcv::CascadeDetection::height);
    register_vector<slimcv::CascadeDetection>("feature_VectorCascadeDetection");
    register_vector<std::uintptr_t>("feature_VectorUIntPtr");

    value_object<FeatureCensureResult>("feature_CensureResult")
        .field("keypoints", &FeatureCensureResult::keypoints)
        .field("scales", &FeatureCensureResult::scales);

    value_object<FeatureOrbOctaveResult>("feature_OrbOctaveResult")
        .field("points", &FeatureOrbOctaveResult::points)
        .field("orientations", &FeatureOrbOctaveResult::orientations)
        .field("responses", &FeatureOrbOctaveResult::responses)
        .field("had_fast_peaks", &FeatureOrbOctaveResult::had_fast_peaks);

    value_object<FeatureOrbExtractResult>("feature_OrbExtractResult")
        .field("descriptors", &FeatureOrbExtractResult::descriptors)
        .field("mask", &FeatureOrbExtractResult::mask);

    value_object<FeatureSiftResult>("feature_SiftResult")
        .field("positions", &FeatureSiftResult::positions)
        .field("sigmas", &FeatureSiftResult::sigmas)
        .field("orientations", &FeatureSiftResult::orientations)
        .field("scales", &FeatureSiftResult::scales)
        .field("octaves", &FeatureSiftResult::octaves)
        .field("descriptors", &FeatureSiftResult::descriptors)
        .field("promoted_positions", &FeatureSiftResult::promoted_positions)
        .field("multiple_orientations", &FeatureSiftResult::multiple_orientations)
        .field("descriptor_has_zero_norm", &FeatureSiftResult::descriptor_has_zero_norm);

    value_object<FeatureHaarCoordResult>("feature_HaarCoordResult")
        .field("rectangles", &FeatureHaarCoordResult::rectangles)
        .field("rect_counts", &FeatureHaarCoordResult::rect_counts)
        .field("types", &FeatureHaarCoordResult::types);

    class_<CascadeWrapper>("feature_Cascade")
        .constructor<std::string, float>()
        .property("eps", &CascadeWrapper::get_eps, &CascadeWrapper::set_eps)
        .property("window_height", &CascadeWrapper::get_window_height)
        .property("window_width", &CascadeWrapper::get_window_width)
        .property("stages_number", &CascadeWrapper::get_stages_number)
        .property("stumps_number", &CascadeWrapper::get_stumps_number)
        .property("features_number", &CascadeWrapper::get_features_number)
        .function("detect", &CascadeWrapper::detect);

    function("feature_brief_extract", &feature_brief_extract);
    function("feature_censure_detect", &feature_censure_detect);
    function("feature_orb_prepare", &feature_orb_prepare);
    function("feature_orb_reduce", &feature_orb_reduce);
    function("feature_orb_detect_octave", &feature_orb_detect_octave);
    function("feature_orb_extract_octave", &feature_orb_extract_octave);
    function("feature_sift_detect", &feature_sift_detect);
    function("feature_sift_extract", &feature_sift_extract);
    function("feature_blob_detect", &feature_blob_detect);
    function("feature_canny", &feature_canny);
    function("feature_corner_fast", &feature_corner_fast);
    function("feature_corner_moravec", &feature_corner_moravec);
    function("feature_corner_orientations", &feature_corner_orientations);
    function("feature_corner_kitchen_rosenfeld", &feature_corner_kitchen_rosenfeld);
    function("feature_structure_tensor", &feature_structure_tensor);
    function("feature_corner_response_from_tensor", &feature_corner_response_from_tensor);
    function("feature_corner_detector", &feature_corner_detector);
    function("feature_corner_detector_multi", &feature_corner_detector_multi);
    function("feature_symmetric_eigenvalues", &feature_symmetric_eigenvalues);
    function("feature_hessian_matrix", &feature_hessian_matrix);
    function("feature_hessian_matrix_det", &feature_hessian_matrix_det);
    function("feature_shape_index", &feature_shape_index);
    function("feature_peak_local_max", &feature_peak_local_max);
    function("feature_corner_subpix", &feature_corner_subpix);
    function("feature_daisy", &feature_daisy);
    function("feature_hog", &feature_hog);
    function("feature_local_binary_pattern", &feature_local_binary_pattern);
    function("feature_match_template", &feature_match_template);
    function("feature_multiblock_lbp", &feature_multiblock_lbp);
    function("feature_multiscale_basic_features", &feature_multiscale_basic_features);
    function("feature_diagonal_gmm_expectation", &feature_diagonal_gmm_expectation);
    function("feature_diagonal_gmm_maximization", &feature_diagonal_gmm_maximization);
    function("feature_fisher_vector", &feature_fisher_vector);
    function("feature_graycomatrix", &feature_graycomatrix);
    function("feature_graycoprops", &feature_graycoprops);
    function("feature_haar_like_feature_coord", &feature_haar_like_feature_coord);
    function("feature_haar_generated_values", &feature_haar_generated_values);
    function("feature_haar_selected_values", &feature_haar_selected_values);
    function("feature_draw_haar_like_feature", &feature_draw_haar_like_feature);
    function("feature_draw_multiblock_lbp", &feature_draw_multiblock_lbp);
    function("feature_match_descriptors", &feature_match_descriptors);
}
