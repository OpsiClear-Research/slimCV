#include "wasm_ndarray.hpp"
#include "slimcv/comp_photo.hpp"

#include <emscripten/bind.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

namespace slimcv::wasm::comp_photo_ext {

namespace {

template <typename IntT>
WasmArray round_clamp_int(const std::vector<double>& buf, const std::vector<std::size_t>& shape, double max_val) {
    WasmArray out = WasmArray::create<IntT>(shape);
    IntT* dst = out.mut_ptr<IntT>();
    for (std::size_t i = 0; i < buf.size(); ++i) {
        dst[i] = static_cast<IntT>(std::clamp(std::round(buf[i]), 0.0, max_val));
    }
    return out;
}

std::vector<double> view_to_unit_double(const WasmInputView& v) {
    std::vector<double> out(v.n);
    if (v.n == 0) return out;
    if (v.dtype == WasmDType::Float64) {
        const auto* p = v.as_typed<double>();
        std::copy(p, p + v.n, out.begin());
    } else if (v.dtype == WasmDType::Float32) {
        const auto* p = v.as_typed<float>();
        for (std::size_t i = 0; i < v.n; ++i) out[i] = static_cast<double>(p[i]);
    } else if (v.dtype == WasmDType::UInt8) {
        const auto* p = v.as_typed<std::uint8_t>();
        constexpr double inv = 1.0 / 255.0;
        for (std::size_t i = 0; i < v.n; ++i) out[i] = static_cast<double>(p[i]) * inv;
    } else if (v.dtype == WasmDType::UInt16) {
        const auto* p = v.as_typed<std::uint16_t>();
        constexpr double inv = 1.0 / 65535.0;
        for (std::size_t i = 0; i < v.n; ++i) out[i] = static_cast<double>(p[i]) * inv;
    } else {
        auto vd = view_as_const<double>(v);
        std::copy(vd.begin(), vd.end(), out.begin());
    }
    return out;
}

std::optional<std::array<double, 2>> parse_optional_center(bool has_center, double cx, double cy) {
    if (!has_center) {
        return std::nullopt;
    }
    if (!std::isfinite(cx) || !std::isfinite(cy)) {
        throw std::invalid_argument("center coordinates must be finite");
    }
    return std::array<double, 2>{cx, cy};
}

} // namespace

WasmArray restoration_focus_stack(
    std::uintptr_t imgs_ptr,
    int imgs_dt,
    const std::vector<double>& imgs_sh,
    int kernel_size,
    int levels) {
    const auto v = WasmInputView::from_wasm_heap(imgs_ptr, imgs_dt, imgs_sh);
    if (v.dtype == WasmDType::Complex64 || v.dtype == WasmDType::Complex128) {
        throw std::invalid_argument("focus_stack expects real-valued images");
    }
    if (v.shape.size() != 3 && v.shape.size() != 4) {
        throw std::invalid_argument("focus_stack expects 3D (N, H, W) or 4D (N, H, W, C) images");
    }
    if (kernel_size < 1 || levels < 1) {
        throw std::invalid_argument("kernel_size and levels must be >= 1");
    }
    const std::size_t n_frames = v.shape[0];
    const std::size_t h = v.shape[1];
    const std::size_t w = v.shape[2];
    const std::size_t c = (v.shape.size() == 4) ? v.shape[3] : 1;
    if (n_frames == 0 || h == 0 || w == 0 || c == 0) {
        throw std::invalid_argument("focus_stack dimensions must be non-empty");
    }

    const auto fd = view_as_const<double>(v);
    const std::size_t slice_elems = h * w * c;
    std::vector<const double*> ptrs(n_frames);
    for (std::size_t k = 0; k < n_frames; ++k) {
        ptrs[k] = fd.data() + k * slice_elems;
    }

    const std::vector<std::size_t> out_sh = (v.shape.size() == 4)
        ? std::vector<std::size_t>{h, w, c}
        : std::vector<std::size_t>{h, w};
    WasmArray out = WasmArray::create<double>(out_sh);
    if (!slimcv::focus_stack_into(ptrs, out.mut_ptr<double>(), h, w, c, kernel_size, levels)) {
        throw std::runtime_error("focus_stack_into failed");
    }
    return out;
}

WasmArray restoration_merge_burst_hdr_plus(
    std::uintptr_t frames_ptr,
    int frames_dt,
    const std::vector<double>& frames_sh,
    int tile_size,
    double noise_sigma,
    double c_factor) {
    const auto v = WasmInputView::from_wasm_heap(frames_ptr, frames_dt, frames_sh);
    if (v.dtype == WasmDType::Complex64 || v.dtype == WasmDType::Complex128) {
        throw std::invalid_argument("merge_burst_hdr_plus expects real-valued frames");
    }
    if (v.shape.size() != 3 && v.shape.size() != 4) {
        throw std::invalid_argument("merge_burst_hdr_plus expects 3D (N, H, W) or 4D (N, H, W, C) frames");
    }
    if (tile_size < 4 || !std::isfinite(noise_sigma) || noise_sigma < 0.0 ||
        !std::isfinite(c_factor) || c_factor < 0.0) {
        throw std::invalid_argument("Invalid merge_burst_hdr_plus parameters");
    }
    const std::size_t n_frames = v.shape[0];
    const std::size_t h = v.shape[1];
    const std::size_t w = v.shape[2];
    const std::size_t c = (v.shape.size() == 4) ? v.shape[3] : 1;
    if (n_frames == 0 || h == 0 || w == 0 || c == 0) {
        throw std::invalid_argument("merge_burst_hdr_plus dimensions must be non-empty");
    }

    const auto fd = view_as_const<double>(v);
    const std::size_t slice_elems = h * w * c;
    std::vector<const double*> ptrs(n_frames);
    for (std::size_t k = 0; k < n_frames; ++k) {
        ptrs[k] = fd.data() + k * slice_elems;
    }

    const std::vector<std::size_t> out_sh = (v.shape.size() == 4)
        ? std::vector<std::size_t>{h, w, c}
        : std::vector<std::size_t>{h, w};

    if (v.dtype == WasmDType::Float32) {
        std::vector<double> out_d(slice_elems);
        if (!slimcv::merge_burst_hdr_plus_into(ptrs, out_d.data(), h, w, c, tile_size, noise_sigma, c_factor)) {
            throw std::runtime_error("merge_burst_hdr_plus_into failed");
        }
        WasmArray out = WasmArray::create<float>(out_sh);
        float* dst = out.mut_ptr<float>();
        for (std::size_t i = 0; i < slice_elems; ++i) {
            dst[i] = static_cast<float>(out_d[i]);
        }
        return out;
    }

    WasmArray out = WasmArray::create<double>(out_sh);
    if (!slimcv::merge_burst_hdr_plus_into(ptrs, out.mut_ptr<double>(), h, w, c, tile_size, noise_sigma, c_factor)) {
        throw std::runtime_error("merge_burst_hdr_plus_into failed");
    }
    return out;
}

WasmArray restoration_alpha_matting_closed_form(
    std::uintptr_t img_ptr,
    int img_dt,
    const std::vector<double>& img_sh,
    std::uintptr_t tri_ptr,
    int tri_dt,
    const std::vector<double>& tri_sh,
    double eps,
    int win_radius) {
    if (!std::isfinite(eps) || eps <= 0.0 || win_radius < 1) {
        throw std::invalid_argument("eps must be finite and > 0, and win_radius >= 1");
    }
    const auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    const auto tv = WasmInputView::from_wasm_heap(tri_ptr, tri_dt, tri_sh);
    if (iv.dtype == WasmDType::Complex64 || iv.dtype == WasmDType::Complex128 ||
        tv.dtype == WasmDType::Complex64 || tv.dtype == WasmDType::Complex128) {
        throw std::invalid_argument("alpha_matting_closed_form expects real-valued arrays");
    }
    if (iv.shape.size() != 2 && iv.shape.size() != 3) {
        throw std::invalid_argument("image must be 2D (H, W) or 3D (H, W, C)");
    }
    const std::size_t h = iv.shape[0];
    const std::size_t w = iv.shape[1];
    const std::size_t c = (iv.shape.size() == 3) ? iv.shape[2] : 1;
    if (h == 0 || w == 0 || c == 0) {
        throw std::invalid_argument("image dimensions must be non-empty");
    }
    const bool tri_ok = (tv.shape.size() == 2 && tv.shape[0] == h && tv.shape[1] == w) ||
                        (tv.shape.size() == 3 && tv.shape[0] == h && tv.shape[1] == w && tv.shape[2] == 1);
    if (!tri_ok) {
        throw std::invalid_argument("trimap must have shape (H, W) matching image");
    }

    const std::vector<double> img_d = view_to_unit_double(iv);
    const std::vector<double> tri_d = view_to_unit_double(tv);
    WasmArray out = WasmArray::create<double>({h, w});
    if (!slimcv::alpha_matting_closed_form_into(
            img_d.data(), tri_d.data(), out.mut_ptr<double>(), h, w, c, eps, win_radius)) {
        throw std::runtime_error("alpha_matting_closed_form_into failed");
    }
    return out;
}

WasmArray color_transfer_color_ot(
    std::uintptr_t src_ptr,
    int src_dt,
    const std::vector<double>& src_sh,
    std::uintptr_t tgt_ptr,
    int tgt_dt,
    const std::vector<double>& tgt_sh,
    int n_projections,
    int iterations,
    double seed) {
    if (n_projections < 1 || iterations < 1 || !std::isfinite(seed) || seed < 0.0) {
        throw std::invalid_argument("Invalid transfer_color_ot parameters");
    }
    const auto sv = WasmInputView::from_wasm_heap(src_ptr, src_dt, src_sh);
    const auto tv = WasmInputView::from_wasm_heap(tgt_ptr, tgt_dt, tgt_sh);
    if (sv.dtype == WasmDType::Complex64 || sv.dtype == WasmDType::Complex128 ||
        tv.dtype == WasmDType::Complex64 || tv.dtype == WasmDType::Complex128) {
        throw std::invalid_argument("transfer_color_ot expects real-valued arrays");
    }
    if (sv.shape.size() != 3 || sv.shape[2] != 3 || tv.shape.size() != 3 || tv.shape[2] != 3) {
        throw std::invalid_argument("source and target must have shape (H, W, 3)");
    }
    const std::size_t sh = sv.shape[0];
    const std::size_t sw = sv.shape[1];
    const std::size_t th = tv.shape[0];
    const std::size_t tw = tv.shape[1];
    if (sh == 0 || sw == 0 || th == 0 || tw == 0) {
        throw std::invalid_argument("source and target dimensions must be non-empty");
    }

    const auto sd = view_as_const<double>(sv);
    const auto td = view_as_const<double>(tv);
    const std::uint64_t seed_u64 = static_cast<std::uint64_t>(seed);

    if (sv.dtype == WasmDType::Float64) {
        WasmArray out = WasmArray::create<double>(sv.shape);
        if (!slimcv::transfer_color_ot_into(
                sd.data(), sh, sw, td.data(), th, tw, out.mut_ptr<double>(),
                n_projections, iterations, seed_u64)) {
            throw std::runtime_error("transfer_color_ot_into failed");
        }
        return out;
    }

    std::vector<double> out_d(sh * sw * 3);
    if (!slimcv::transfer_color_ot_into(
            sd.data(), sh, sw, td.data(), th, tw, out_d.data(),
            n_projections, iterations, seed_u64)) {
        throw std::runtime_error("transfer_color_ot_into failed");
    }
    if (sv.dtype == WasmDType::UInt8) {
        return round_clamp_int<std::uint8_t>(out_d, sv.shape, 255.0);
    }
    if (sv.dtype == WasmDType::UInt16) {
        return round_clamp_int<std::uint16_t>(out_d, sv.shape, 65535.0);
    }
    if (sv.dtype == WasmDType::Float32) {
        WasmArray out = WasmArray::create<float>(sv.shape);
        float* dst = out.mut_ptr<float>();
        for (std::size_t i = 0; i < out_d.size(); ++i) dst[i] = static_cast<float>(out_d[i]);
        return out;
    }
    return WasmArray::from_vector(out_d, sv.shape);
}

WasmArray color_correct_vignetting(
    std::uintptr_t img_ptr,
    int img_dt,
    const std::vector<double>& img_sh,
    double k1,
    double k2,
    double k3,
    bool has_center,
    double cx,
    double cy,
    bool inv) {
    if (!std::isfinite(k1) || !std::isfinite(k2) || !std::isfinite(k3)) {
        throw std::invalid_argument("k1, k2, k3 must be finite");
    }
    const auto center = parse_optional_center(has_center, cx, cy);
    const auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    if (iv.dtype == WasmDType::Complex64 || iv.dtype == WasmDType::Complex128) {
        throw std::invalid_argument("correct_vignetting expects a real-valued image");
    }
    if (iv.shape.size() != 2 && iv.shape.size() != 3) {
        throw std::invalid_argument("image must have shape (H, W) or (H, W, C)");
    }
    const std::size_t h = iv.shape[0];
    const std::size_t w = iv.shape[1];
    const std::size_t c = (iv.shape.size() == 3) ? iv.shape[2] : 1;
    if (h == 0 || w == 0 || c == 0) {
        throw std::invalid_argument("image dimensions must be non-empty");
    }

    if (iv.dtype == WasmDType::Float32) {
        WasmArray out = WasmArray::create<float>(iv.shape);
        if (!slimcv::correct_vignetting_into(
                iv.as_typed<float>(), out.mut_ptr<float>(), h, w, c, k1, k2, k3, center, inv)) {
            throw std::runtime_error("correct_vignetting_into failed");
        }
        return out;
    }

    const auto id = view_as_const<double>(iv);
    if (iv.dtype == WasmDType::UInt8 || iv.dtype == WasmDType::UInt16) {
        std::vector<double> out_d(h * w * c);
        if (!slimcv::correct_vignetting_into(id.data(), out_d.data(), h, w, c, k1, k2, k3, center, inv)) {
            throw std::runtime_error("correct_vignetting_into failed");
        }
        if (iv.dtype == WasmDType::UInt8) {
            return round_clamp_int<std::uint8_t>(out_d, iv.shape, 255.0);
        }
        return round_clamp_int<std::uint16_t>(out_d, iv.shape, 65535.0);
    }

    WasmArray out = WasmArray::create<double>(iv.shape);
    if (!slimcv::correct_vignetting_into(id.data(), out.mut_ptr<double>(), h, w, c, k1, k2, k3, center, inv)) {
        throw std::runtime_error("correct_vignetting_into failed");
    }
    return out;
}

WasmArray color_correct_chromatic_aberration(
    std::uintptr_t img_ptr,
    int img_dt,
    const std::vector<double>& img_sh,
    double red_scale,
    double blue_scale,
    bool has_center,
    double cx,
    double cy) {
    if (!std::isfinite(red_scale) || red_scale <= 0.0 ||
        !std::isfinite(blue_scale) || blue_scale <= 0.0) {
        throw std::invalid_argument("red_scale and blue_scale must be finite and > 0");
    }
    const auto center = parse_optional_center(has_center, cx, cy);
    const auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    if (iv.dtype == WasmDType::Complex64 || iv.dtype == WasmDType::Complex128) {
        throw std::invalid_argument("correct_chromatic_aberration expects a real-valued image");
    }
    if (iv.shape.size() != 3 || iv.shape[2] < 3) {
        throw std::invalid_argument("image must have shape (H, W, 3+)");
    }
    const std::size_t h = iv.shape[0];
    const std::size_t w = iv.shape[1];
    const std::size_t c = iv.shape[2];
    if (h == 0 || w == 0) {
        throw std::invalid_argument("image dimensions must be non-empty");
    }

    if (iv.dtype == WasmDType::Float32) {
        WasmArray out = WasmArray::create<float>(iv.shape);
        if (!slimcv::correct_chromatic_aberration_into(
                iv.as_typed<float>(), out.mut_ptr<float>(), h, w, c, red_scale, blue_scale, center)) {
            throw std::runtime_error("correct_chromatic_aberration_into failed");
        }
        return out;
    }

    const auto id = view_as_const<double>(iv);
    if (iv.dtype == WasmDType::UInt8 || iv.dtype == WasmDType::UInt16) {
        std::vector<double> out_d(h * w * c);
        if (!slimcv::correct_chromatic_aberration_into(
                id.data(), out_d.data(), h, w, c, red_scale, blue_scale, center)) {
            throw std::runtime_error("correct_chromatic_aberration_into failed");
        }
        if (iv.dtype == WasmDType::UInt8) {
            return round_clamp_int<std::uint8_t>(out_d, iv.shape, 255.0);
        }
        return round_clamp_int<std::uint16_t>(out_d, iv.shape, 65535.0);
    }

    WasmArray out = WasmArray::create<double>(iv.shape);
    if (!slimcv::correct_chromatic_aberration_into(
            id.data(), out.mut_ptr<double>(), h, w, c, red_scale, blue_scale, center)) {
        throw std::runtime_error("correct_chromatic_aberration_into failed");
    }
    return out;
}

} // namespace slimcv::wasm::comp_photo_ext

EMSCRIPTEN_BINDINGS(slimcv_comp_photo_ext) {
    using namespace emscripten;
    using namespace slimcv::wasm::comp_photo_ext;

    function("restoration_focus_stack", &restoration_focus_stack);
    function("restoration_merge_burst_hdr_plus", &restoration_merge_burst_hdr_plus);
    function("restoration_alpha_matting_closed_form", &restoration_alpha_matting_closed_form);
    function("color_transfer_color_ot", &color_transfer_color_ot);
    function("color_correct_vignetting", &color_correct_vignetting);
    function("color_correct_chromatic_aberration", &color_correct_chromatic_aberration);
}
