#include "wasm_ndarray.hpp"
#include "slimcv/denoise_bm3d.hpp"
#include "slimcv/superres_btv.hpp"

#include <emscripten/bind.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace slimcv::wasm::bm3d_sr_ext {

namespace {

std::string to_lower_ascii(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

slimcv::Bm3dStage parse_bm3d_stage(const std::string& stage_str) {
    const std::string s = to_lower_ascii(stage_str);
    if (s == "all") return slimcv::Bm3dStage::all;
    if (s == "hard") return slimcv::Bm3dStage::hard;
    throw std::invalid_argument("Unsupported BM3D stage: " + stage_str);
}

WasmArray round_clamp_u8(const std::vector<double>& buf, const std::vector<std::size_t>& shape) {
    WasmArray out = WasmArray::create<std::uint8_t>(shape);
    auto* dst = out.mut_ptr<std::uint8_t>();
    for (std::size_t i = 0; i < buf.size(); ++i) {
        dst[i] = static_cast<std::uint8_t>(std::clamp(std::round(buf[i]), 0.0, 255.0));
    }
    return out;
}

} // namespace

WasmArray restoration_denoise_bm3d(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    double sigma, const std::string& stage_str,
    int patch_size, int search_window, int max_matches, int step) {
    const auto v = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    if (!v.ptr && v.n > 0) {
        throw std::invalid_argument("Null image buffer");
    }
    if (v.dtype == WasmDType::Complex64 || v.dtype == WasmDType::Complex128) {
        throw std::invalid_argument("denoise_bm3d expects a real-valued array");
    }
    if (v.shape.size() != 2 && v.shape.size() != 3) {
        throw std::invalid_argument("denoise_bm3d expects a 2D (H, W) or 3D (H, W, C) array");
    }
    const std::size_t h = v.shape[0];
    const std::size_t w = v.shape[1];
    const std::size_t c = (v.shape.size() == 3) ? v.shape[2] : 1;
    if (h == 0 || w == 0 || c == 0) {
        throw std::invalid_argument("image dimensions must be non-empty");
    }
    if (!std::isfinite(sigma) || sigma < 0.0) {
        throw std::invalid_argument("sigma must be finite and >= 0");
    }
    if (patch_size < 2 || search_window < 1 || max_matches < 1 || step < 1) {
        throw std::invalid_argument("Invalid BM3D patch/search/match/step parameters");
    }

    slimcv::Bm3dOptions opts;
    opts.stage = parse_bm3d_stage(stage_str);
    opts.patch_size = static_cast<std::size_t>(patch_size);
    opts.search_window = static_cast<std::size_t>(search_window);
    opts.max_matches = static_cast<std::size_t>(max_matches);
    opts.step = static_cast<std::size_t>(step);

    if (v.dtype == WasmDType::Float32) {
        WasmArray out = WasmArray::create<float>(v.shape);
        if (!slimcv::denoise_bm3d_into(
                v.as_typed<float>(), out.mut_ptr<float>(), h, w, c, sigma, opts)) {
            throw std::runtime_error("denoise_bm3d_into failed");
        }
        return out;
    }

    const auto id = view_as_const<double>(v);
    std::vector<double> out_d(h * w * c);
    if (!slimcv::denoise_bm3d_into(id.data(), out_d.data(), h, w, c, sigma, opts)) {
        throw std::runtime_error("denoise_bm3d_into failed");
    }
    if (v.dtype == WasmDType::UInt8) {
        return round_clamp_u8(out_d, v.shape);
    }
    return WasmArray::from_vector(out_d, v.shape);
}

WasmArray restoration_superres_btv(
    std::uintptr_t frames_ptr, int frames_dt, const std::vector<double>& frames_sh,
    int scale,
    std::uintptr_t shifts_ptr, int shifts_dt, const std::vector<double>& shifts_sh,
    double psf_sigma, double lam, double alpha, int p_radius, int max_iters) {
    const auto v = WasmInputView::from_wasm_heap(frames_ptr, frames_dt, frames_sh);
    if (!v.ptr && v.n > 0) {
        throw std::invalid_argument("Null frames buffer");
    }
    if (v.dtype == WasmDType::Complex64 || v.dtype == WasmDType::Complex128) {
        throw std::invalid_argument("superres_btv expects real-valued frames");
    }
    if (v.shape.size() != 3 && v.shape.size() != 4) {
        throw std::invalid_argument("superres_btv expects 3D (N, H, W) or 4D (N, H, W, C) frames");
    }
    const std::size_t n_frames = v.shape[0];
    const std::size_t h = v.shape[1];
    const std::size_t w = v.shape[2];
    const std::size_t c = (v.shape.size() == 4) ? v.shape[3] : 1;
    if (n_frames == 0 || h == 0 || w == 0 || c == 0) {
        throw std::invalid_argument("superres_btv frames dimensions must be non-empty");
    }
    if (scale < 1 || scale > 16) {
        throw std::invalid_argument("scale must be in [1, 16]");
    }
    if (!std::isfinite(psf_sigma) || psf_sigma < 0.0 ||
        !std::isfinite(lam) || lam < 0.0 ||
        !std::isfinite(alpha) || alpha <= 0.0 || alpha > 1.0 ||
        p_radius < 0 || p_radius > 8 ||
        max_iters < 0) {
        throw std::invalid_argument("Invalid superres_btv parameters");
    }

    std::vector<std::array<double, 2>> shifts_vec;
    std::vector<std::array<double, 6>> affine_vec;
    if (shifts_ptr != 0 && !shifts_sh.empty()) {
        const auto sv = WasmInputView::from_wasm_heap(shifts_ptr, shifts_dt, shifts_sh);
        if (!sv.ptr && sv.n > 0) {
            throw std::invalid_argument("Null shifts buffer");
        }
        const auto sd = view_as_const<double>(sv);
        if (sv.shape.size() == 2 && sv.shape[0] == n_frames && sv.shape[1] == 2) {
            shifts_vec.resize(n_frames);
            for (std::size_t k = 0; k < n_frames; ++k) {
                shifts_vec[k] = {sd[k * 2 + 0], sd[k * 2 + 1]};
            }
        } else if (sv.shape.size() == 3 && sv.shape[0] == n_frames && sv.shape[1] == 2 && sv.shape[2] == 3) {
            affine_vec.resize(n_frames);
            for (std::size_t k = 0; k < n_frames; ++k) {
                for (std::size_t j = 0; j < 6; ++j) {
                    affine_vec[k][j] = sd[k * 6 + j];
                }
            }
        } else {
            throw std::invalid_argument("shifts must have shape (N, 2) or (N, 2, 3)");
        }
    }

    const std::size_t hr_h = h * static_cast<std::size_t>(scale);
    const std::size_t hr_w = w * static_cast<std::size_t>(scale);
    const std::vector<std::size_t> out_sh = (v.shape.size() == 4)
        ? std::vector<std::size_t>{hr_h, hr_w, c}
        : std::vector<std::size_t>{hr_h, hr_w};

    slimcv::SuperresBtvOptions opts;
    opts.scale = static_cast<std::size_t>(scale);
    opts.psf_sigma = psf_sigma;
    opts.lam = lam;
    opts.alpha = alpha;
    opts.p_radius = p_radius;
    opts.max_iters = max_iters;
    opts.shifts = shifts_vec;
    opts.affine_warps = affine_vec;

    const std::size_t slice_elems = h * w * c;
    if (v.dtype == WasmDType::Float32) {
        const float* base = v.as_typed<float>();
        std::vector<const float*> ptrs(n_frames);
        for (std::size_t k = 0; k < n_frames; ++k) {
            ptrs[k] = base + k * slice_elems;
        }
        WasmArray out = WasmArray::create<float>(out_sh);
        if (!slimcv::superres_btv_into(ptrs, h, w, c, out.mut_ptr<float>(), opts)) {
            throw std::runtime_error("superres_btv_into failed");
        }
        return out;
    }

    const auto fd = view_as_const<double>(v);
    std::vector<const double*> ptrs(n_frames);
    for (std::size_t k = 0; k < n_frames; ++k) {
        ptrs[k] = fd.data() + k * slice_elems;
    }
    std::vector<double> out_d(hr_h * hr_w * c);
    if (!slimcv::superres_btv_into(ptrs, h, w, c, out_d.data(), opts)) {
        throw std::runtime_error("superres_btv_into failed");
    }
    if (v.dtype == WasmDType::UInt8) {
        return round_clamp_u8(out_d, out_sh);
    }
    return WasmArray::from_vector(out_d, out_sh);
}

} // namespace slimcv::wasm::bm3d_sr_ext

EMSCRIPTEN_BINDINGS(slimcv_bm3d_sr_ext) {
    using namespace emscripten;
    using namespace slimcv::wasm::bm3d_sr_ext;

    function("restoration_denoise_bm3d", &restoration_denoise_bm3d);
    function("restoration_superres_btv", &restoration_superres_btv);
}
