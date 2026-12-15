#include "wasm_ndarray.hpp"
#include "slimcv/anisotropic_diffusion.hpp"
#include "slimcv/convert.hpp"
#include "slimcv/tracking_corr.hpp"

#include <emscripten/bind.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace slimcv::wasm::diff_track {
namespace tr = slimcv::tracking;

namespace {

void ensure_real_2d_or_3d(
    const WasmInputView& v,
    const char* name,
    std::size_t& h,
    std::size_t& w,
    std::size_t& c) {
    if (v.dtype == WasmDType::Complex64 || v.dtype == WasmDType::Complex128) {
        throw std::invalid_argument(std::string(name) + " must have a real numeric dtype");
    }
    if (v.shape.size() != 2 && v.shape.size() != 3) {
        throw std::invalid_argument(std::string(name) + " must be 2D (H, W) or 3D (H, W, C)");
    }
    h = v.shape[0];
    w = v.shape[1];
    c = (v.shape.size() == 3) ? v.shape[2] : std::size_t{1};
    if (h == 0 || w == 0 || c == 0) {
        throw std::invalid_argument(std::string(name) + " dimensions must be positive");
    }
}

std::vector<double> view_normalized_f64(const WasmInputView& v) {
    if (v.dtype == WasmDType::Float64) {
        const auto* p = v.as_typed<double>();
        return std::vector<double>(p, p + v.n);
    }
    if (v.dtype == WasmDType::Float32) {
        const auto* p = v.as_typed<float>();
        std::vector<double> out(v.n);
        for (std::size_t i = 0; i < v.n; ++i) {
            out[i] = static_cast<double>(p[i]);
        }
        return out;
    }
    std::vector<double> out(v.n);
    slimcv::convert_into(v.ptr, out.data(), v.n, to_pixel_type(v.dtype), slimcv::PixelType::float64);
    return out;
}

template <typename Tracker>
bool tracker_init_view(Tracker& self, const WasmInputView& v, double x, double y, double bw, double bh) {
    std::size_t h = 0, w = 0, c = 0;
    ensure_real_2d_or_3d(v, "image", h, w, c);
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(bw) || !std::isfinite(bh)) {
        throw std::invalid_argument("bbox entries must be finite");
    }
    const tr::BBox bbox{x, y, bw, bh};
    if (v.dtype == WasmDType::UInt8) {
        return self.init(v.as_typed<std::uint8_t>(), h, w, c, bbox);
    }
    if (v.dtype == WasmDType::Float32) {
        return self.init(v.as_typed<float>(), h, w, c, bbox);
    }
    const auto f64 = view_normalized_f64(v);
    return self.init(f64.data(), h, w, c, bbox);
}

struct TrackUpdateWasmResult {
    bool ok = false;
    double x = 0.0;
    double y = 0.0;
    double w = 0.0;
    double h = 0.0;
};

template <typename Tracker>
TrackUpdateWasmResult tracker_update_view(Tracker& self, const WasmInputView& v) {
    std::size_t h = 0, w = 0, c = 0;
    ensure_real_2d_or_3d(v, "image", h, w, c);
    tr::BBox out_bbox{};
    bool ok = false;
    if (v.dtype == WasmDType::UInt8) {
        ok = self.update(v.as_typed<std::uint8_t>(), h, w, c, out_bbox);
    } else if (v.dtype == WasmDType::Float32) {
        ok = self.update(v.as_typed<float>(), h, w, c, out_bbox);
    } else {
        const auto f64 = view_normalized_f64(v);
        ok = self.update(f64.data(), h, w, c, out_bbox);
    }
    return {ok, out_bbox.x, out_bbox.y, out_bbox.w, out_bbox.h};
}

} // namespace

class WasmTrackerMOSSE {
public:
    WasmTrackerMOSSE() : impl_(std::make_unique<tr::TrackerMOSSE>()) {}

    bool init(std::uintptr_t ptr, int dt, const std::vector<double>& sh,
              double x, double y, double w, double h) {
        const auto v = WasmInputView::from_wasm_heap(ptr, dt, sh);
        return tracker_init_view(*impl_, v, x, y, w, h);
    }

    TrackUpdateWasmResult update(std::uintptr_t ptr, int dt, const std::vector<double>& sh) {
        const auto v = WasmInputView::from_wasm_heap(ptr, dt, sh);
        return tracker_update_view(*impl_, v);
    }

    bool initialized() const { return impl_->initialized(); }

private:
    std::unique_ptr<tr::TrackerMOSSE> impl_;
};

class WasmTrackerKCF {
public:
    WasmTrackerKCF(const std::string& feature, double interp_factor, double sigma, double lam)
        : impl_(std::make_unique<tr::TrackerKCF>(feature, interp_factor, sigma, lam)) {}

    bool init(std::uintptr_t ptr, int dt, const std::vector<double>& sh,
              double x, double y, double w, double h) {
        const auto v = WasmInputView::from_wasm_heap(ptr, dt, sh);
        return tracker_init_view(*impl_, v, x, y, w, h);
    }

    TrackUpdateWasmResult update(std::uintptr_t ptr, int dt, const std::vector<double>& sh) {
        const auto v = WasmInputView::from_wasm_heap(ptr, dt, sh);
        return tracker_update_view(*impl_, v);
    }

    bool initialized() const { return impl_->initialized(); }

private:
    std::unique_ptr<tr::TrackerKCF> impl_;
};

class WasmTrackerCSRT {
public:
    WasmTrackerCSRT(int num_hog_bins, double padding)
        : impl_(std::make_unique<tr::TrackerCSRT>(num_hog_bins, padding)) {}

    bool init(std::uintptr_t ptr, int dt, const std::vector<double>& sh,
              double x, double y, double w, double h) {
        const auto v = WasmInputView::from_wasm_heap(ptr, dt, sh);
        return tracker_init_view(*impl_, v, x, y, w, h);
    }

    TrackUpdateWasmResult update(std::uintptr_t ptr, int dt, const std::vector<double>& sh) {
        const auto v = WasmInputView::from_wasm_heap(ptr, dt, sh);
        return tracker_update_view(*impl_, v);
    }

    bool initialized() const { return impl_->initialized(); }

private:
    std::unique_ptr<tr::TrackerCSRT> impl_;
};

struct SteerablePyramidWasmResult {
    WasmArray highpass;
    std::vector<WasmArray> bands;
    WasmArray lowpass;
    WasmArray reconstructed;
    bool has_reconstructed = false;
    int num_scales = 0;
    int num_orientations = 0;
};

struct MeanShiftWasmResult {
    double x = 0.0;
    double y = 0.0;
    double w = 0.0;
    double h = 0.0;
    int iters = 0;
};

struct CamShiftWasmResult {
    double cx = 0.0;
    double cy = 0.0;
    double ell_w = 0.0;
    double ell_h = 0.0;
    double angle_deg = 0.0;
    double x = 0.0;
    double y = 0.0;
    double w = 0.0;
    double h = 0.0;
};

WasmArray filters_anisotropic_diffusion(
    std::uintptr_t img_ptr,
    int img_dt,
    const std::vector<double>& img_sh,
    const std::string& method_str,
    double kappa,
    int num_iter,
    double tau,
    double sigma,
    double rho,
    const std::string& scheme_str) {
    const auto method = slimcv::parse_diffusion_method(method_str);
    const auto scheme = slimcv::parse_diffusion_scheme(scheme_str);
    const auto v = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    std::size_t h = 0, w = 0, c = 0;
    ensure_real_2d_or_3d(v, "image", h, w, c);

    if (v.dtype == WasmDType::Float32) {
        WasmArray out = WasmArray::create<float>(v.shape);
        if (!slimcv::anisotropic_diffusion_into(
                v.as_typed<float>(), out.mut_ptr<float>(),
                h, w, c, method, kappa, num_iter, tau, sigma, rho, scheme)) {
            throw std::invalid_argument("anisotropic_diffusion failed");
        }
        return out;
    }

    const auto src = view_normalized_f64(v);
    WasmArray out = WasmArray::create<double>(v.shape);
    if (!slimcv::anisotropic_diffusion_into(
            src.data(), out.mut_ptr<double>(),
            h, w, c, method, kappa, num_iter, tau, sigma, rho, scheme)) {
        throw std::invalid_argument("anisotropic_diffusion failed");
    }
    return out;
}

WasmArray filters_domain_transform(
    std::uintptr_t img_ptr,
    int img_dt,
    const std::vector<double>& img_sh,
    double sigma_s,
    double sigma_r,
    int num_iter,
    const std::string& mode_str,
    std::uintptr_t guide_ptr,
    int guide_dt,
    const std::vector<double>& guide_sh) {
    const auto mode = slimcv::parse_domain_transform_mode(mode_str);
    const auto v = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    std::size_t h = 0, w = 0, c = 0;
    ensure_real_2d_or_3d(v, "image", h, w, c);

    const bool has_guide = (guide_dt >= 0 && guide_ptr != 0 && !guide_sh.empty());
    WasmInputView gv;
    std::size_t gh = 0, gw = 0, gc = 0;
    if (has_guide) {
        gv = WasmInputView::from_wasm_heap(guide_ptr, guide_dt, guide_sh);
        ensure_real_2d_or_3d(gv, "guide", gh, gw, gc);
        if (gh != h || gw != w) {
            throw std::invalid_argument("guide and image spatial dimensions must match");
        }
    }

    const bool use_f32 = (v.dtype == WasmDType::Float32) && (!has_guide || gv.dtype == WasmDType::Float32);
    if (use_f32) {
        WasmArray out = WasmArray::create<float>(v.shape);
        const float* gp = has_guide ? gv.as_typed<float>() : nullptr;
        if (!slimcv::domain_transform_into(
                v.as_typed<float>(), out.mut_ptr<float>(),
                h, w, c, sigma_s, sigma_r, num_iter, mode, gp, gc)) {
            throw std::invalid_argument("domain_transform failed");
        }
        return out;
    }

    const auto src = view_normalized_f64(v);
    std::vector<double> g_buf;
    const double* gp = nullptr;
    if (has_guide) {
        g_buf = view_normalized_f64(gv);
        gp = g_buf.data();
    }
    WasmArray out = WasmArray::create<double>(v.shape);
    if (!slimcv::domain_transform_into(
            src.data(), out.mut_ptr<double>(),
            h, w, c, sigma_s, sigma_r, num_iter, mode, gp, gc)) {
        throw std::invalid_argument("domain_transform failed");
    }
    return out;
}

SteerablePyramidWasmResult filters_steerable_pyramid(
    std::uintptr_t img_ptr,
    int img_dt,
    const std::vector<double>& img_sh,
    int num_scales,
    int num_orientations,
    bool return_reconstructed) {
    const auto v = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    std::size_t h = 0, w = 0, c = 0;
    ensure_real_2d_or_3d(v, "image", h, w, c);

    const auto src = view_normalized_f64(v);
    const auto pyr = slimcv::steerable_pyramid(
        src.data(), h, w, c, num_scales, num_orientations, return_reconstructed);

    SteerablePyramidWasmResult out;
    out.highpass = WasmArray::from_vector(pyr.highpass, v.shape);
    out.lowpass = WasmArray::from_vector(pyr.lowpass, v.shape);
    out.bands.reserve(static_cast<std::size_t>(num_scales) * static_cast<std::size_t>(num_orientations));
    for (int s = 0; s < num_scales; ++s) {
        for (int o = 0; o < num_orientations; ++o) {
            out.bands.push_back(WasmArray::from_vector(
                pyr.bands[static_cast<std::size_t>(s)][static_cast<std::size_t>(o)], v.shape));
        }
    }
    out.has_reconstructed = return_reconstructed;
    if (return_reconstructed) {
        out.reconstructed = WasmArray::from_vector(pyr.reconstructed, v.shape);
    }
    out.num_scales = num_scales;
    out.num_orientations = num_orientations;
    return out;
}

MeanShiftWasmResult tracking_mean_shift_track(
    std::uintptr_t ptr,
    int dt,
    const std::vector<double>& sh,
    double x,
    double y,
    double w,
    double h,
    int max_iters,
    double eps) {
    const auto v = WasmInputView::from_wasm_heap(ptr, dt, sh);
    if (v.dtype == WasmDType::Complex64 || v.dtype == WasmDType::Complex128) {
        throw std::invalid_argument("prob_image must have a real numeric dtype");
    }
    if (v.shape.size() != 2 || v.shape[0] == 0 || v.shape[1] == 0) {
        throw std::invalid_argument("prob_image must be a non-empty 2D array");
    }
    const tr::BBox win{x, y, w, h};
    tr::MeanShiftResult res;
    if (v.dtype == WasmDType::UInt8) {
        res = tr::mean_shift_track(v.as_typed<std::uint8_t>(), v.shape[0], v.shape[1], win, max_iters, eps);
    } else if (v.dtype == WasmDType::Float32) {
        res = tr::mean_shift_track(v.as_typed<float>(), v.shape[0], v.shape[1], win, max_iters, eps);
    } else {
        const auto f64 = view_as_const<double>(v);
        res = tr::mean_shift_track(f64.data(), v.shape[0], v.shape[1], win, max_iters, eps);
    }
    return {res.window.x, res.window.y, res.window.w, res.window.h, res.iters};
}

CamShiftWasmResult tracking_camshift(
    std::uintptr_t ptr,
    int dt,
    const std::vector<double>& sh,
    double x,
    double y,
    double w,
    double h,
    int max_iters,
    double eps) {
    const auto v = WasmInputView::from_wasm_heap(ptr, dt, sh);
    if (v.dtype == WasmDType::Complex64 || v.dtype == WasmDType::Complex128) {
        throw std::invalid_argument("prob_image must have a real numeric dtype");
    }
    if (v.shape.size() != 2 || v.shape[0] == 0 || v.shape[1] == 0) {
        throw std::invalid_argument("prob_image must be a non-empty 2D array");
    }
    const tr::BBox win{x, y, w, h};
    tr::CamShiftResult res;
    if (v.dtype == WasmDType::UInt8) {
        res = tr::camshift(v.as_typed<std::uint8_t>(), v.shape[0], v.shape[1], win, max_iters, eps);
    } else if (v.dtype == WasmDType::Float32) {
        res = tr::camshift(v.as_typed<float>(), v.shape[0], v.shape[1], win, max_iters, eps);
    } else {
        const auto f64 = view_as_const<double>(v);
        res = tr::camshift(f64.data(), v.shape[0], v.shape[1], win, max_iters, eps);
    }
    return {
        res.ellipse.cx, res.ellipse.cy, res.ellipse.w, res.ellipse.h, res.ellipse.angle_deg,
        res.window.x, res.window.y, res.window.w, res.window.h
    };
}

} // namespace slimcv::wasm::diff_track

EMSCRIPTEN_BINDINGS(slimcv_diff_track_ext) {
    using namespace emscripten;
    using namespace slimcv::wasm::diff_track;

    value_object<TrackUpdateWasmResult>("TrackingCorrUpdateResult")
        .field("ok", &TrackUpdateWasmResult::ok)
        .field("x", &TrackUpdateWasmResult::x)
        .field("y", &TrackUpdateWasmResult::y)
        .field("w", &TrackUpdateWasmResult::w)
        .field("h", &TrackUpdateWasmResult::h);

    value_object<SteerablePyramidWasmResult>("FiltersSteerablePyramidResult")
        .field("highpass", &SteerablePyramidWasmResult::highpass)
        .field("bands", &SteerablePyramidWasmResult::bands)
        .field("lowpass", &SteerablePyramidWasmResult::lowpass)
        .field("reconstructed", &SteerablePyramidWasmResult::reconstructed)
        .field("hasReconstructed", &SteerablePyramidWasmResult::has_reconstructed)
        .field("numScales", &SteerablePyramidWasmResult::num_scales)
        .field("numOrientations", &SteerablePyramidWasmResult::num_orientations);

    value_object<MeanShiftWasmResult>("TrackingMeanShiftResult")
        .field("x", &MeanShiftWasmResult::x)
        .field("y", &MeanShiftWasmResult::y)
        .field("w", &MeanShiftWasmResult::w)
        .field("h", &MeanShiftWasmResult::h)
        .field("iters", &MeanShiftWasmResult::iters);

    value_object<CamShiftWasmResult>("TrackingCamShiftResult")
        .field("cx", &CamShiftWasmResult::cx)
        .field("cy", &CamShiftWasmResult::cy)
        .field("ellW", &CamShiftWasmResult::ell_w)
        .field("ellH", &CamShiftWasmResult::ell_h)
        .field("angleDeg", &CamShiftWasmResult::angle_deg)
        .field("x", &CamShiftWasmResult::x)
        .field("y", &CamShiftWasmResult::y)
        .field("w", &CamShiftWasmResult::w)
        .field("h", &CamShiftWasmResult::h);

    class_<WasmTrackerMOSSE>("WasmTrackerMOSSE")
        .constructor<>()
        .function("init", &WasmTrackerMOSSE::init)
        .function("update", &WasmTrackerMOSSE::update)
        .function("initialized", &WasmTrackerMOSSE::initialized);

    class_<WasmTrackerKCF>("WasmTrackerKCF")
        .constructor<const std::string&, double, double, double>()
        .function("init", &WasmTrackerKCF::init)
        .function("update", &WasmTrackerKCF::update)
        .function("initialized", &WasmTrackerKCF::initialized);

    class_<WasmTrackerCSRT>("WasmTrackerCSRT")
        .constructor<int, double>()
        .function("init", &WasmTrackerCSRT::init)
        .function("update", &WasmTrackerCSRT::update)
        .function("initialized", &WasmTrackerCSRT::initialized);

    function("filters_anisotropic_diffusion", &filters_anisotropic_diffusion);
    function("filters_domain_transform", &filters_domain_transform);
    function("filters_steerable_pyramid", &filters_steerable_pyramid);
    function("tracking_mean_shift_track", &tracking_mean_shift_track);
    function("tracking_camshift", &tracking_camshift);
}
