#include "wasm_ndarray.hpp"
#include "slimcv/tracking_mot_video.hpp"

#include <emscripten/bind.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace slimcv::wasm::mot_video_ext {
namespace tr = slimcv::tracking;

namespace {

std::string to_lower_ascii(std::string s) {
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

void ensure_real_numeric(const WasmInputView& v, const char* name) {
    if (v.dtype == WasmDType::Complex64 || v.dtype == WasmDType::Complex128) {
        throw std::invalid_argument(std::string(name) + " must have a real numeric dtype");
    }
}

slimcv::GaussianBorder parse_border_mode(const std::string& mode) {
    const std::string key = to_lower_ascii(mode);
    if (key == "constant") return slimcv::GaussianBorder::constant;
    if (key == "nearest" || key == "edge") return slimcv::GaussianBorder::nearest;
    if (key == "reflect" || key == "grid-mirror") return slimcv::GaussianBorder::reflect;
    if (key == "mirror") return slimcv::GaussianBorder::mirror;
    if (key == "wrap") return slimcv::GaussianBorder::wrap;
    throw std::invalid_argument("Unsupported border_mode: " + mode);
}

WasmArray tracks_to_wasm(const std::vector<double>& flat) {
    const std::size_t k = flat.size() / 6;
    WasmArray out = WasmArray::create<double>({k, 6});
    if (!flat.empty()) {
        std::memcpy(out.mut_ptr<double>(), flat.data(), flat.size() * sizeof(double));
    }
    return out;
}

void stack_to_gray_frames(
    const WasmInputView& sv,
    std::size_t& n_frames,
    std::size_t& h,
    std::size_t& w,
    std::size_t& c,
    std::vector<std::vector<float>>& storage,
    std::vector<tr::GrayFrameView>& views) {
    ensure_real_numeric(sv, "frames");
    if (sv.shape.size() != 3 && sv.shape.size() != 4) {
        throw std::invalid_argument("frames must have shape (T, H, W) or (T, H, W, C)");
    }
    n_frames = sv.shape[0];
    h = sv.shape[1];
    w = sv.shape[2];
    c = (sv.shape.size() == 4) ? sv.shape[3] : 1;
    if (n_frames == 0 || h < 4 || w < 4) {
        throw std::invalid_argument("frames must be non-empty with spatial dimensions >= 4x4");
    }
    if (c != 1 && c != 3 && c != 4) {
        throw std::invalid_argument("frames must have 1, 3, or 4 channels");
    }

    const auto f32 = view_as_const<float>(sv);
    const std::size_t n_px = h * w;
    storage.resize(n_frames);
    views.resize(n_frames);

    for (std::size_t t = 0; t < n_frames; ++t) {
        const float* base = f32.data() + t * n_px * c;
        storage[t].resize(n_px);
        if (c == 1) {
            for (std::size_t i = 0; i < n_px; ++i) {
                if (!std::isfinite(base[i])) {
                    throw std::invalid_argument("frames must contain only finite values");
                }
                storage[t][i] = base[i];
            }
        } else {
            for (std::size_t i = 0; i < n_px; ++i) {
                const float r = base[i * c + 0];
                const float g = base[i * c + 1];
                const float b = base[i * c + 2];
                if (!std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b)) {
                    throw std::invalid_argument("frames must contain only finite values");
                }
                storage[t][i] = 0.299f * r + 0.587f * g + 0.114f * b;
            }
        }
        views[t] = tr::GrayFrameView{storage[t].data()};
    }
}

std::vector<float> single_frame_to_gray(const WasmInputView& v, std::size_t h, std::size_t w, std::size_t c, const char* name) {
    const auto f32 = view_as_const<float>(v);
    const std::size_t n_px = h * w;
    std::vector<float> gray(n_px);
    if (c == 1) {
        for (std::size_t i = 0; i < n_px; ++i) {
            if (!std::isfinite(f32[i])) {
                throw std::invalid_argument(std::string(name) + " must contain only finite values");
            }
            gray[i] = f32[i];
        }
    } else {
        for (std::size_t i = 0; i < n_px; ++i) {
            const float r = f32[i * c + 0];
            const float g = f32[i * c + 1];
            const float b = f32[i * c + 2];
            if (!std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b)) {
                throw std::invalid_argument(std::string(name) + " must contain only finite values");
            }
            gray[i] = 0.299f * r + 0.587f * g + 0.114f * b;
        }
    }
    return gray;
}

void extract_flow_f64(
    const WasmInputView& fv,
    std::size_t h,
    std::size_t w,
    std::vector<double>& dy_out,
    std::vector<double>& dx_out,
    const char* name) {
    ensure_real_numeric(fv, name);
    if (fv.shape.size() != 3) {
        throw std::invalid_argument(std::string(name) + " must have shape (2, H, W) or (H, W, 2)");
    }
    const bool is_chw = (fv.shape[0] == 2 && fv.shape[1] == h && fv.shape[2] == w);
    const bool is_hwc = (!is_chw && fv.shape[0] == h && fv.shape[1] == w && fv.shape[2] == 2);
    if (!is_chw && !is_hwc) {
        throw std::invalid_argument(std::string(name) + " must have shape (2, H, W) or (H, W, 2) matching image");
    }

    const auto f64 = view_as_const<double>(fv);
    const std::size_t n_px = h * w;
    dy_out.resize(n_px);
    dx_out.resize(n_px);
    if (is_chw) {
        for (std::size_t i = 0; i < n_px; ++i) {
            const double vy = f64[i];
            const double vx = f64[n_px + i];
            if (!std::isfinite(vy) || !std::isfinite(vx)) {
                throw std::invalid_argument(std::string(name) + " must contain only finite values");
            }
            dy_out[i] = vy;
            dx_out[i] = vx;
        }
    } else {
        for (std::size_t i = 0; i < n_px; ++i) {
            const double vy = f64[2 * i + 0];
            const double vx = f64[2 * i + 1];
            if (!std::isfinite(vy) || !std::isfinite(vx)) {
                throw std::invalid_argument(std::string(name) + " must contain only finite values");
            }
            dy_out[i] = vy;
            dx_out[i] = vx;
        }
    }
}

std::vector<float> extract_flow_f32_planar(
    const WasmInputView& fv,
    std::size_t h,
    std::size_t w,
    const char* name) {
    std::vector<double> dy, dx;
    extract_flow_f64(fv, h, w, dy, dx, name);
    const std::size_t n_px = h * w;
    std::vector<float> out(2 * n_px);
    for (std::size_t i = 0; i < n_px; ++i) {
        out[i] = static_cast<float>(dy[i]);
        out[n_px + i] = static_cast<float>(dx[i]);
    }
    return out;
}

} // namespace

class WasmMultiObjectTracker {
public:
    WasmMultiObjectTracker(
        int max_age,
        int min_hits,
        double iou_threshold,
        double high_thresh,
        double low_thresh,
        double appearance_weight,
        double gate_mahalanobis)
        : tracker_(std::make_unique<tr::MultiObjectTracker>(
              max_age, min_hits, iou_threshold, high_thresh, low_thresh,
              appearance_weight, gate_mahalanobis)) {}

    double frame_count() const { return static_cast<double>(tracker_->frame_count()); }
    double next_id() const { return static_cast<double>(tracker_->next_id()); }
    int max_age() const { return tracker_->max_age(); }
    int min_hits() const { return tracker_->min_hits(); }

    void reset() { tracker_->reset(); }

    WasmArray active_tracks() const {
        return tracks_to_wasm(tracker_->active_tracks());
    }

    WasmArray update(
        std::uintptr_t det_ptr, int det_dt, const std::vector<double>& det_sh,
        bool has_scores, std::uintptr_t sc_ptr, int sc_dt, const std::vector<double>& sc_sh,
        bool has_emb, std::uintptr_t emb_ptr, int emb_dt, const std::vector<double>& emb_sh,
        bool has_cls, std::uintptr_t cls_ptr, int cls_dt, const std::vector<double>& cls_sh) {
        const auto dv = WasmInputView::from_wasm_heap(det_ptr, det_dt, det_sh);
        ensure_real_numeric(dv, "detections");
        if (dv.shape.size() != 2 || dv.shape[1] != 4) {
            throw std::invalid_argument("detections must have shape (N, 4)");
        }
        const std::size_t n_dets = dv.shape[0];
        const auto det_f64 = view_as_const<double>(dv);

        std::vector<double> sc_vec;
        const double* sc_p = nullptr;
        if (has_scores && sc_dt >= 0) {
            const auto sv = WasmInputView::from_wasm_heap(sc_ptr, sc_dt, sc_sh);
            ensure_real_numeric(sv, "scores");
            if (sv.shape.size() != 1 || sv.shape[0] != n_dets) {
                throw std::invalid_argument("scores must have shape (N,) matching detections");
            }
            sc_vec = copy_cast_real<double>(sv.ptr, sv.n, sv.dtype);
            sc_p = sc_vec.data();
        }

        std::vector<double> emb_vec;
        const double* emb_p = nullptr;
        std::size_t emb_dim = 0;
        if (has_emb && emb_dt >= 0) {
            const auto ev = WasmInputView::from_wasm_heap(emb_ptr, emb_dt, emb_sh);
            ensure_real_numeric(ev, "embeddings");
            if (ev.shape.size() != 2 || ev.shape[0] != n_dets || ev.shape[1] == 0) {
                throw std::invalid_argument("embeddings must have shape (N, D) with D > 0");
            }
            emb_dim = ev.shape[1];
            emb_vec = copy_cast_real<double>(ev.ptr, ev.n, ev.dtype);
            emb_p = emb_vec.data();
        }

        std::vector<std::int64_t> cls_vec;
        const std::int64_t* cls_p = nullptr;
        if (has_cls && cls_dt >= 0) {
            const auto cv = WasmInputView::from_wasm_heap(cls_ptr, cls_dt, cls_sh);
            ensure_real_numeric(cv, "class_ids");
            if (cv.shape.size() != 1 || cv.shape[0] != n_dets) {
                throw std::invalid_argument("class_ids must have shape (N,) matching detections");
            }
            cls_vec = copy_cast_real<std::int64_t>(cv.ptr, cv.n, cv.dtype);
            cls_p = cls_vec.data();
        }

        const auto out = tracker_->update(
            n_dets > 0 ? det_f64.data() : nullptr, n_dets, sc_p, emb_p, emb_dim, cls_p);
        return tracks_to_wasm(out);
    }

private:
    std::unique_ptr<tr::MultiObjectTracker> tracker_;
};

WasmArray tracking_estimate_camera_trajectory(
    std::uintptr_t frames_ptr, int frames_dt, const std::vector<double>& frames_sh,
    const std::string& motion_model, int max_corners, double ransac_thresh) {
    const auto sv = WasmInputView::from_wasm_heap(frames_ptr, frames_dt, frames_sh);
    std::size_t n_frames = 0, h = 0, w = 0, c = 0;
    std::vector<std::vector<float>> storage;
    std::vector<tr::GrayFrameView> views;
    stack_to_gray_frames(sv, n_frames, h, w, c, storage, views);

    const auto model = tr::parse_camera_motion_model(motion_model);
    const auto traj = tr::estimate_camera_trajectory(views, h, w, model, max_corners, ransac_thresh);
    WasmArray out = WasmArray::create<double>({n_frames, 3, 3});
    std::memcpy(out.mut_ptr<double>(), traj.data(), traj.size() * sizeof(double));
    return out;
}

WasmArray tracking_smooth_camera_trajectory(
    std::uintptr_t t_ptr, int t_dt, const std::vector<double>& t_sh,
    int radius, const std::string& mode_str, double sigma) {
    const auto tv = WasmInputView::from_wasm_heap(t_ptr, t_dt, t_sh);
    ensure_real_numeric(tv, "transforms");
    if (tv.shape.size() != 3 || tv.shape[1] != 3 || tv.shape[2] != 3) {
        throw std::invalid_argument("transforms must have shape (T, 3, 3)");
    }
    const std::size_t n_frames = tv.shape[0];
    const auto mode = tr::parse_trajectory_smooth_mode(mode_str);
    const auto f64 = view_as_const<double>(tv);
    const auto smoothed = tr::smooth_camera_trajectory(
        n_frames > 0 ? f64.data() : nullptr, n_frames, radius, mode, sigma);
    WasmArray out = WasmArray::create<double>({n_frames, 3, 3});
    if (!smoothed.empty()) {
        std::memcpy(out.mut_ptr<double>(), smoothed.data(), smoothed.size() * sizeof(double));
    }
    return out;
}

WasmArray tracking_stabilize_frame_sequence(
    std::uintptr_t frames_ptr, int frames_dt, const std::vector<double>& frames_sh,
    int radius, const std::string& motion_model, const std::string& border_mode, double crop_ratio) {
    const auto sv = WasmInputView::from_wasm_heap(frames_ptr, frames_dt, frames_sh);
    std::size_t n_frames = 0, h = 0, w = 0, c = 0;
    std::vector<std::vector<float>> storage;
    std::vector<tr::GrayFrameView> views;
    stack_to_gray_frames(sv, n_frames, h, w, c, storage, views);

    const auto model = tr::parse_camera_motion_model(motion_model);
    const auto border = parse_border_mode(border_mode);

    const bool native_dt = (sv.dtype == WasmDType::UInt8 ||
                            sv.dtype == WasmDType::Float32 ||
                            sv.dtype == WasmDType::Float64);
    const WasmDType out_dt = native_dt ? sv.dtype : WasmDType::Float64;
    WasmArray out(out_dt, sv.shape);
    const slimcv::PixelType pt = to_pixel_type(out_dt);

    std::vector<double> f64_buf;
    const std::uint8_t* src_base = nullptr;
    if (native_dt) {
        src_base = static_cast<const std::uint8_t*>(sv.ptr);
    } else {
        f64_buf = copy_cast_real<double>(sv.ptr, sv.n, sv.dtype);
        src_base = reinterpret_cast<const std::uint8_t*>(f64_buf.data());
    }

    const std::size_t frame_bytes = h * w * c * dtype_size(out_dt);
    std::vector<const void*> src_ptrs(n_frames);
    std::vector<void*> dst_ptrs(n_frames);
    for (std::size_t t = 0; t < n_frames; ++t) {
        src_ptrs[t] = src_base + t * frame_bytes;
        dst_ptrs[t] = out.bytes.data() + t * frame_bytes;
    }

    if (!tr::stabilize_frame_sequence_into(
            src_ptrs, dst_ptrs, views, pt, h, w, c, radius, model, border, crop_ratio)) {
        throw std::runtime_error("stabilize_frame_sequence failed");
    }
    return out;
}

WasmArray tracking_warp_flow(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    std::uintptr_t flow_ptr, int flow_dt, const std::vector<double>& flow_sh,
    const std::string& border_mode, double cval) {
    const auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    ensure_real_numeric(iv, "image");
    if (iv.shape.size() != 2 && iv.shape.size() != 3) {
        throw std::invalid_argument("image must be 2D (H, W) or 3D (H, W, C)");
    }
    const std::size_t h = iv.shape[0];
    const std::size_t w = iv.shape[1];
    const std::size_t c = (iv.shape.size() == 3) ? iv.shape[2] : 1;
    if (h == 0 || w == 0 || c == 0) {
        throw std::invalid_argument("image dimensions must be positive");
    }

    const auto fv = WasmInputView::from_wasm_heap(flow_ptr, flow_dt, flow_sh);
    std::vector<double> dy, dx;
    extract_flow_f64(fv, h, w, dy, dx, "flow");

    const auto border = parse_border_mode(border_mode);
    const bool native_dt = (iv.dtype == WasmDType::UInt8 ||
                            iv.dtype == WasmDType::Float32 ||
                            iv.dtype == WasmDType::Float64);
    const WasmDType out_dt = native_dt ? iv.dtype : WasmDType::Float64;
    WasmArray out(out_dt, iv.shape);
    const slimcv::PixelType pt = to_pixel_type(out_dt);

    std::vector<double> img_f64;
    const void* src_ptr = iv.ptr;
    if (!native_dt) {
        img_f64 = copy_cast_real<double>(iv.ptr, iv.n, iv.dtype);
        src_ptr = img_f64.data();
    }

    if (!tr::warp_flow_into(src_ptr, out.bytes.data(), pt, h, w, c, dy.data(), dx.data(), border, cval)) {
        throw std::runtime_error("warp_flow failed");
    }
    return out;
}

WasmArray tracking_interpolate_frame_flow(
    std::uintptr_t f0_ptr, int f0_dt, const std::vector<double>& f0_sh,
    std::uintptr_t f1_ptr, int f1_dt, const std::vector<double>& f1_sh,
    bool has_f01, std::uintptr_t f01_ptr, int f01_dt, const std::vector<double>& f01_sh,
    bool has_f10, std::uintptr_t f10_ptr, int f10_dt, const std::vector<double>& f10_sh,
    double t) {
    const auto v0 = WasmInputView::from_wasm_heap(f0_ptr, f0_dt, f0_sh);
    const auto v1 = WasmInputView::from_wasm_heap(f1_ptr, f1_dt, f1_sh);
    ensure_real_numeric(v0, "frame0");
    ensure_real_numeric(v1, "frame1");
    if ((v0.shape.size() != 2 && v0.shape.size() != 3) || v0.shape != v1.shape) {
        throw std::invalid_argument("frame0 and frame1 must be 2D or 3D arrays with identical shapes");
    }
    const std::size_t h = v0.shape[0];
    const std::size_t w = v0.shape[1];
    const std::size_t c = (v0.shape.size() == 3) ? v0.shape[2] : 1;
    if (h < 2 || w < 2 || c == 0) {
        throw std::invalid_argument("frame dimensions must be at least 2x2 with channels >= 1");
    }

    std::vector<float> f01_buf, f10_buf;
    const float* f01_p = nullptr;
    const float* f10_p = nullptr;
    if (has_f01 && f01_dt >= 0) {
        const auto fv = WasmInputView::from_wasm_heap(f01_ptr, f01_dt, f01_sh);
        f01_buf = extract_flow_f32_planar(fv, h, w, "flow01");
        f01_p = f01_buf.data();
    }
    if (has_f10 && f10_dt >= 0) {
        const auto fv = WasmInputView::from_wasm_heap(f10_ptr, f10_dt, f10_sh);
        f10_buf = extract_flow_f32_planar(fv, h, w, "flow10");
        f10_p = f10_buf.data();
    }

    std::vector<float> gray0, gray1;
    const float* g0_p = nullptr;
    const float* g1_p = nullptr;
    if (!f01_p || !f10_p) {
        if (c != 1 && c != 3 && c != 4) {
            throw std::invalid_argument("automatic optical flow requires 1, 3, or 4 channels");
        }
        gray0 = single_frame_to_gray(v0, h, w, c, "frame0");
        gray1 = single_frame_to_gray(v1, h, w, c, "frame1");
        g0_p = gray0.data();
        g1_p = gray1.data();
    }

    const auto f0_f64 = view_as_const<double>(v0);
    const auto f1_f64 = view_as_const<double>(v1);
    std::vector<double> out_buf(h * w * c, 0.0);

    if (!tr::interpolate_frame_flow_f64(
            f0_f64.data(), f1_f64.data(), g0_p, g1_p, f01_p, f10_p, out_buf.data(), h, w, c, t)) {
        throw std::runtime_error("interpolate_frame_flow failed");
    }

    const bool same_dt = (v0.dtype == v1.dtype);
    if (same_dt && v0.dtype == WasmDType::UInt8) {
        WasmArray out = WasmArray::create<std::uint8_t>(v0.shape);
        auto* dst = out.mut_ptr<std::uint8_t>();
        for (std::size_t i = 0; i < out_buf.size(); ++i) {
            dst[i] = static_cast<std::uint8_t>(std::clamp(std::llround(out_buf[i]), 0LL, 255LL));
        }
        return out;
    }
    if (same_dt && v0.dtype == WasmDType::UInt16) {
        WasmArray out = WasmArray::create<std::uint16_t>(v0.shape);
        auto* dst = out.mut_ptr<std::uint16_t>();
        for (std::size_t i = 0; i < out_buf.size(); ++i) {
            dst[i] = static_cast<std::uint16_t>(std::clamp(std::llround(out_buf[i]), 0LL, 65535LL));
        }
        return out;
    }
    if (same_dt && v0.dtype == WasmDType::Float32) {
        WasmArray out = WasmArray::create<float>(v0.shape);
        auto* dst = out.mut_ptr<float>();
        for (std::size_t i = 0; i < out_buf.size(); ++i) {
            dst[i] = static_cast<float>(out_buf[i]);
        }
        return out;
    }

    WasmArray out = WasmArray::create<double>(v0.shape);
    std::memcpy(out.mut_ptr<double>(), out_buf.data(), out_buf.size() * sizeof(double));
    return out;
}

} // namespace slimcv::wasm::mot_video_ext

EMSCRIPTEN_BINDINGS(slimcv_mot_video_ext) {
    using namespace emscripten;
    using namespace slimcv::wasm::mot_video_ext;

    class_<WasmMultiObjectTracker>("TrackingMultiObjectTracker")
        .constructor<int, int, double, double, double, double, double>()
        .function("frameCount", &WasmMultiObjectTracker::frame_count)
        .function("nextId", &WasmMultiObjectTracker::next_id)
        .function("maxAge", &WasmMultiObjectTracker::max_age)
        .function("minHits", &WasmMultiObjectTracker::min_hits)
        .function("reset", &WasmMultiObjectTracker::reset)
        .function("activeTracks", &WasmMultiObjectTracker::active_tracks)
        .function("update", &WasmMultiObjectTracker::update);

    function("tracking_estimate_camera_trajectory", &tracking_estimate_camera_trajectory);
    function("tracking_smooth_camera_trajectory", &tracking_smooth_camera_trajectory);
    function("tracking_stabilize_frame_sequence", &tracking_stabilize_frame_sequence);
    function("tracking_warp_flow", &tracking_warp_flow);
    function("tracking_interpolate_frame_flow", &tracking_interpolate_frame_flow);
}
