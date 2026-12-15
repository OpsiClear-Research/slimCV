#include "wasm_ndarray.hpp"
#include "slimcv/optical_flow_fast.hpp"

#include <emscripten/bind.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace slimcv::wasm::optical_flow_ext {

struct RegistrationPyrLkResult {
    WasmArray next_pts;
    WasmArray status;
    WasmArray err;
};

namespace {

struct GrayImageF32 {
    std::size_t height = 0;
    std::size_t width = 0;
    std::vector<float> data;
};

GrayImageF32 to_gray_f32(const WasmInputView& view, const char* name) {
    if (view.shape.size() != 2 && view.shape.size() != 3) {
        throw std::invalid_argument(std::string(name) + " must be a 2D (H, W) or 3D (H, W, C) image");
    }
    const std::size_t h = view.shape[0];
    const std::size_t w = view.shape[1];
    if (h < 2 || w < 2) {
        throw std::invalid_argument(std::string(name) + " must have height >= 2 and width >= 2");
    }
    const std::size_t c = (view.shape.size() == 3) ? view.shape[2] : 1;
    if (c != 1 && c != 3 && c != 4) {
        throw std::invalid_argument(std::string(name) + " 3D image must have 1, 3, or 4 channels");
    }

    auto f32 = view_as_const<float>(view);
    const std::size_t n = h * w;
    GrayImageF32 out;
    out.height = h;
    out.width = w;
    out.data.resize(n);

    if (c == 1) {
        for (std::size_t i = 0; i < n; ++i) {
            if (!std::isfinite(f32[i])) {
                throw std::invalid_argument(std::string(name) + " must contain only finite values");
            }
            out.data[i] = f32[i];
        }
    } else {
        for (std::size_t i = 0; i < n; ++i) {
            const float r = f32[i * c + 0];
            const float g = f32[i * c + 1];
            const float b = f32[i * c + 2];
            if (!std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b)) {
                throw std::invalid_argument(std::string(name) + " must contain only finite values");
            }
            out.data[i] = 0.299f * r + 0.587f * g + 0.114f * b;
        }
    }
    return out;
}

slimcv::DisPreset parse_dis_preset(const std::string& preset) {
    if (preset == "ultrafast") return slimcv::DisPreset::ultrafast;
    if (preset == "fast") return slimcv::DisPreset::fast;
    if (preset == "medium") return slimcv::DisPreset::medium;
    throw std::invalid_argument("Unsupported DIS preset: " + preset);
}

template <typename T>
RegistrationPyrLkResult run_pyrlk_typed(
    const GrayImageF32& prev_img,
    const GrayImageF32& next_img,
    const WasmInputView& pts_view,
    bool has_guess,
    std::uintptr_t guess_ptr,
    int guess_dt,
    const std::vector<double>& guess_sh,
    const slimcv::PyrLkOptions& opts) {
    const std::size_t n_pts = pts_view.shape[0];
    RegistrationPyrLkResult res;
    res.next_pts = WasmArray::create<T>({n_pts, 2});
    res.status = WasmArray(WasmDType::Bool, {n_pts});
    res.err = WasmArray::create<T>({n_pts});

    if (has_guess) {
        auto g_view = WasmInputView::from_wasm_heap(guess_ptr, guess_dt, guess_sh);
        if (g_view.shape.size() != 2 || g_view.shape[0] != n_pts || g_view.shape[1] != 2) {
            throw std::invalid_argument("next_pts must have shape (N, 2) matching prev_pts");
        }
        auto g_typed = view_as_const<T>(g_view);
        std::copy_n(g_typed.data(), 2 * n_pts, res.next_pts.mut_ptr<T>());
    }

    if (n_pts == 0) {
        return res;
    }

    auto p_typed = view_as_const<T>(pts_view);
    std::vector<std::uint8_t> st_buf(n_pts, 0);
    const bool ok = slimcv::optical_flow_pyrlk_into<T>(
        prev_img.data.data(),
        next_img.data.data(),
        prev_img.height,
        prev_img.width,
        p_typed.data(),
        res.next_pts.mut_ptr<T>(),
        st_buf.data(),
        res.err.mut_ptr<T>(),
        n_pts,
        has_guess,
        opts);
    if (!ok) {
        throw std::runtime_error("optical_flow_pyrlk failed");
    }

    auto* st_out = res.status.mut_ptr<std::uint8_t>();
    for (std::size_t i = 0; i < n_pts; ++i) {
        st_out[i] = st_buf[i] ? 1 : 0;
    }
    return res;
}

} // namespace

RegistrationPyrLkResult optical_flow_pyrlk(
    std::uintptr_t prev_ptr, int prev_dt, const std::vector<double>& prev_sh,
    std::uintptr_t next_ptr, int next_dt, const std::vector<double>& next_sh,
    std::uintptr_t pts_ptr, int pts_dt, const std::vector<double>& pts_sh,
    bool has_guess,
    std::uintptr_t guess_ptr, int guess_dt, const std::vector<double>& guess_sh,
    int win_w, int win_h, int max_level, int max_iters,
    double eps, double min_eig_threshold, double fb_threshold) {
    auto prev_view = WasmInputView::from_wasm_heap(prev_ptr, prev_dt, prev_sh);
    auto next_view = WasmInputView::from_wasm_heap(next_ptr, next_dt, next_sh);
    auto pts_view = WasmInputView::from_wasm_heap(pts_ptr, pts_dt, pts_sh);

    auto prev_img = to_gray_f32(prev_view, "prev_img");
    auto next_img = to_gray_f32(next_view, "next_img");
    if (prev_img.height != next_img.height || prev_img.width != next_img.width) {
        throw std::invalid_argument("prev_img and next_img must have identical spatial dimensions");
    }
    if (pts_view.shape.size() != 2 || pts_view.shape[1] != 2) {
        throw std::invalid_argument("prev_pts must have shape (N, 2)");
    }

    slimcv::PyrLkOptions opts;
    opts.win_w = win_w;
    opts.win_h = win_h;
    opts.max_level = max_level;
    opts.max_iters = max_iters;
    opts.eps = eps;
    opts.min_eig_threshold = min_eig_threshold;
    opts.fb_threshold = fb_threshold;

    if (pts_view.dtype == WasmDType::Float32) {
        return run_pyrlk_typed<float>(
            prev_img, next_img, pts_view, has_guess, guess_ptr, guess_dt, guess_sh, opts);
    }
    return run_pyrlk_typed<double>(
        prev_img, next_img, pts_view, has_guess, guess_ptr, guess_dt, guess_sh, opts);
}

WasmArray optical_flow_dis(
    std::uintptr_t prev_ptr, int prev_dt, const std::vector<double>& prev_sh,
    std::uintptr_t next_ptr, int next_dt, const std::vector<double>& next_sh,
    const std::string& preset, int finest_scale, int patch_size, int patch_stride,
    int grad_descent_iters, int variational_refinement_iters,
    double alpha, double delta, double gamma) {
    auto prev_view = WasmInputView::from_wasm_heap(prev_ptr, prev_dt, prev_sh);
    auto next_view = WasmInputView::from_wasm_heap(next_ptr, next_dt, next_sh);

    auto prev_img = to_gray_f32(prev_view, "prev_img");
    auto next_img = to_gray_f32(next_view, "next_img");
    if (prev_img.height != next_img.height || prev_img.width != next_img.width) {
        throw std::invalid_argument("prev_img and next_img must have identical spatial dimensions");
    }

    slimcv::DisOptions opts;
    opts.preset = parse_dis_preset(preset);
    opts.finest_scale = finest_scale;
    opts.patch_size = patch_size;
    opts.patch_stride = patch_stride;
    opts.grad_descent_iters = grad_descent_iters;
    opts.variational_refinement_iters = variational_refinement_iters;
    opts.alpha = alpha;
    opts.delta = delta;
    opts.gamma = gamma;

    WasmArray out = WasmArray::create<float>({2, prev_img.height, prev_img.width});
    const bool ok = slimcv::optical_flow_dis_into(
        prev_img.data.data(),
        next_img.data.data(),
        out.mut_ptr<float>(),
        prev_img.height,
        prev_img.width,
        opts);
    if (!ok) {
        throw std::runtime_error("optical_flow_dis failed");
    }
    return out;
}

} // namespace slimcv::wasm::optical_flow_ext

EMSCRIPTEN_BINDINGS(slimcv_optical_flow_ext) {
    using namespace emscripten;
    using namespace slimcv::wasm::optical_flow_ext;

    class_<RegistrationPyrLkResult>("registration_PyrLkResult")
        .property("next_pts", &RegistrationPyrLkResult::next_pts)
        .property("status", &RegistrationPyrLkResult::status)
        .property("err", &RegistrationPyrLkResult::err);

    function("registration_optical_flow_pyrlk", &optical_flow_pyrlk);
    function("registration_optical_flow_dis", &optical_flow_dis);
}
