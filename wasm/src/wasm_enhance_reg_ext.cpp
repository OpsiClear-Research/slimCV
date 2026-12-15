#include "wasm_ndarray.hpp"
#include "slimcv/ecc.hpp"
#include "slimcv/hdr_enhance.hpp"
#include "slimcv/poisson_inpaint.hpp"

#include <emscripten/bind.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace slimcv::wasm::enhance_reg_ext {

struct WasmEccResult {
    double cc = 0.0;
    WasmArray warp_matrix;
    int iterations = 0;
    bool converged = false;
};

struct WasmFourierMellinResult {
    double angle = 0.0;
    double scale = 1.0;
    WasmArray shift;
    WasmArray matrix;
};

namespace {

std::string to_lower_ascii(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

void validate_2d_or_3d(const WasmInputView& v, const char* name, std::size_t& h, std::size_t& w, std::size_t& c) {
    if (v.shape.size() != 2 && v.shape.size() != 3) {
        throw std::invalid_argument(std::string(name) + " must be 2D (H, W) or 3D (H, W, C)");
    }
    h = v.shape[0];
    w = v.shape[1];
    c = (v.shape.size() == 3) ? v.shape[2] : 1;
    if (h == 0 || w == 0 || c == 0) {
        throw std::invalid_argument(std::string(name) + " dimensions must be non-empty");
    }
}

std::vector<std::uint8_t> to_binary_mask(const WasmInputView& mv, std::size_t h, std::size_t w, const char* name) {
    std::size_t mh = 0, mw = 0, mc = 0;
    validate_2d_or_3d(mv, name, mh, mw, mc);
    if (mh != h || mw != w || mc != 1) {
        throw std::invalid_argument(std::string(name) + " must be 2D matching spatial shape");
    }
    const std::size_t n = h * w;
    std::vector<std::uint8_t> out(n, 0);
    if (mv.dtype == WasmDType::Bool || mv.dtype == WasmDType::UInt8) {
        const auto* p = mv.as_typed<std::uint8_t>();
        for (std::size_t i = 0; i < n; ++i) out[i] = p[i] ? 1 : 0;
    } else {
        const auto md = view_as_const<double>(mv);
        for (std::size_t i = 0; i < n; ++i) out[i] = (md[i] != 0.0) ? 1 : 0;
    }
    return out;
}

std::vector<double> to_gray_double(const WasmInputView& v, std::size_t& h, std::size_t& w) {
    std::size_t c = 1;
    validate_2d_or_3d(v, "image", h, w, c);
    const auto fd = view_as_const<double>(v);
    const std::size_t n = h * w;
    std::vector<double> gray(n);
    if (c == 1) {
        std::memcpy(gray.data(), fd.data(), n * sizeof(double));
    } else if (c == 2) {
        for (std::size_t i = 0; i < n; ++i) gray[i] = 0.5 * (fd[i * 2] + fd[i * 2 + 1]);
    } else {
        for (std::size_t i = 0; i < n; ++i) {
            gray[i] = 0.299 * fd[i * c + 0] + 0.587 * fd[i * c + 1] + 0.114 * fd[i * c + 2];
        }
    }
    return gray;
}

slimcv::PoissonBlendMethod parse_poisson_method(const std::string& method) {
    const std::string m = to_lower_ascii(method);
    if (m == "normal") return slimcv::PoissonBlendMethod::normal;
    if (m == "mixed") return slimcv::PoissonBlendMethod::mixed;
    if (m == "monochrome") return slimcv::PoissonBlendMethod::monochrome;
    throw std::invalid_argument("Unsupported poisson_blend method: " + method);
}

slimcv::EccMotionType parse_ecc_motion(const std::string& motion) {
    const std::string m = to_lower_ascii(motion);
    if (m == "translation") return slimcv::EccMotionType::translation;
    if (m == "euclidean") return slimcv::EccMotionType::euclidean;
    if (m == "affine") return slimcv::EccMotionType::affine;
    if (m == "homography") return slimcv::EccMotionType::homography;
    throw std::invalid_argument("Unsupported ECC motion_type: " + motion);
}

WasmArray round_clamp_u8(const std::vector<double>& buf, const std::vector<std::size_t>& shape) {
    WasmArray out = WasmArray::create<std::uint8_t>(shape);
    auto* dst = out.mut_ptr<std::uint8_t>();
    for (std::size_t i = 0; i < buf.size(); ++i) {
        dst[i] = static_cast<std::uint8_t>(std::clamp(std::round(buf[i]), 0.0, 255.0));
    }
    return out;
}

std::vector<std::uint8_t> stack_slice_to_u8(const WasmInputView& sv, std::size_t p, std::size_t slice_elems) {
    std::vector<std::uint8_t> out(slice_elems);
    const std::size_t off = p * slice_elems;
    if (sv.dtype == WasmDType::UInt8) {
        std::memcpy(out.data(), sv.as_typed<std::uint8_t>() + off, slice_elems);
    } else {
        const auto fd = view_as_const<double>(sv);
        for (std::size_t i = 0; i < slice_elems; ++i) {
            out[i] = static_cast<std::uint8_t>(std::clamp(std::round(fd[off + i] * 255.0), 0.0, 255.0));
        }
    }
    return out;
}

} // namespace

WasmArray restoration_poisson_blend(
    std::uintptr_t src_ptr, int src_dt, const std::vector<double>& src_sh,
    std::uintptr_t dst_ptr, int dst_dt, const std::vector<double>& dst_sh,
    std::uintptr_t mask_ptr, int mask_dt, const std::vector<double>& mask_sh,
    double center_y, double center_x, const std::string& method_str) {
    auto sv = WasmInputView::from_wasm_heap(src_ptr, src_dt, src_sh);
    auto dv = WasmInputView::from_wasm_heap(dst_ptr, dst_dt, dst_sh);
    auto mv = WasmInputView::from_wasm_heap(mask_ptr, mask_dt, mask_sh);

    std::size_t sh = 0, sw = 0, sc = 0, dh = 0, dw = 0, dc = 0;
    validate_2d_or_3d(sv, "src", sh, sw, sc);
    validate_2d_or_3d(dv, "dst", dh, dw, dc);
    if (sc != dc) {
        throw std::invalid_argument("poisson_blend requires src and dst to have matching channel counts");
    }
    const auto mask_u8 = to_binary_mask(mv, sh, sw, "mask");
    const auto method = parse_poisson_method(method_str);
    const auto cy = static_cast<std::ptrdiff_t>(std::llround(center_y));
    const auto cx = static_cast<std::ptrdiff_t>(std::llround(center_x));

    if (dv.dtype == WasmDType::Float32 && sv.dtype == WasmDType::Float32) {
        WasmArray out = WasmArray::create<float>(dv.shape);
        if (!slimcv::poisson_blend_into(
                sv.as_typed<float>(), dv.as_typed<float>(), mask_u8.data(), out.mut_ptr<float>(),
                sh, sw, dh, dw, dc, cy, cx, method)) {
            throw std::runtime_error("poisson_blend_into failed");
        }
        return out;
    }

    auto sd = view_as_const<double>(sv);
    auto dd = view_as_const<double>(dv);
    std::vector<double> out_d(dh * dw * dc);
    if (!slimcv::poisson_blend_into(
            sd.data(), dd.data(), mask_u8.data(), out_d.data(),
            sh, sw, dh, dw, dc, cy, cx, method)) {
        throw std::runtime_error("poisson_blend_into failed");
    }
    if (dv.dtype == WasmDType::UInt8) {
        return round_clamp_u8(out_d, dv.shape);
    }
    return WasmArray::from_vector(out_d, dv.shape);
}

WasmArray restoration_inpaint_telea(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    std::uintptr_t mask_ptr, int mask_dt, const std::vector<double>& mask_sh,
    double radius) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    auto mv = WasmInputView::from_wasm_heap(mask_ptr, mask_dt, mask_sh);
    std::size_t h = 0, w = 0, c = 0;
    validate_2d_or_3d(iv, "image", h, w, c);
    const auto mask_u8 = to_binary_mask(mv, h, w, "mask");

    if (iv.dtype == WasmDType::Float32) {
        WasmArray out = WasmArray::create<float>(iv.shape);
        if (!slimcv::inpaint_telea_into(
                iv.as_typed<float>(), mask_u8.data(), out.mut_ptr<float>(), h, w, c, radius)) {
            throw std::runtime_error("inpaint_telea_into failed");
        }
        return out;
    }

    auto id = view_as_const<double>(iv);
    std::vector<double> out_d(h * w * c);
    if (!slimcv::inpaint_telea_into(id.data(), mask_u8.data(), out_d.data(), h, w, c, radius)) {
        throw std::runtime_error("inpaint_telea_into failed");
    }
    if (iv.dtype == WasmDType::UInt8) {
        return round_clamp_u8(out_d, iv.shape);
    }
    return WasmArray::from_vector(out_d, iv.shape);
}

WasmArray restoration_calibrate_debevec(
    std::uintptr_t imgs_ptr, int imgs_dt, const std::vector<double>& imgs_sh,
    const std::vector<double>& times, double lam, double samples_d) {
    auto sv = WasmInputView::from_wasm_heap(imgs_ptr, imgs_dt, imgs_sh);
    if (sv.shape.size() != 3 && sv.shape.size() != 4) {
        throw std::invalid_argument("calibrate_debevec expects stacked (P, H, W) or (P, H, W, C) images");
    }
    const std::size_t P = sv.shape[0];
    const std::size_t h = sv.shape[1];
    const std::size_t w = sv.shape[2];
    const std::size_t c = (sv.shape.size() == 4) ? sv.shape[3] : 1;
    if (P < 2 || times.size() != P) {
        throw std::invalid_argument("calibrate_debevec requires P >= 2 and matching times length");
    }

    const std::size_t slice_elems = h * w * c;
    std::vector<std::vector<std::uint8_t>> u8_bufs(P);
    std::vector<const std::uint8_t*> ptrs(P);
    for (std::size_t p = 0; p < P; ++p) {
        u8_bufs[p] = stack_slice_to_u8(sv, p, slice_elems);
        ptrs[p] = u8_bufs[p].data();
    }

    const std::vector<std::size_t> out_sh = (sv.shape.size() == 4)
        ? std::vector<std::size_t>{256, c}
        : std::vector<std::size_t>{256};
    WasmArray out = WasmArray::create<double>(out_sh);
    if (!slimcv::calibrate_debevec_into(
            ptrs, times, h, w, c, lam, static_cast<std::size_t>(samples_d), out.mut_ptr<double>())) {
        throw std::runtime_error("calibrate_debevec_into failed");
    }
    return out;
}

WasmArray restoration_merge_debevec(
    std::uintptr_t imgs_ptr, int imgs_dt, const std::vector<double>& imgs_sh,
    const std::vector<double>& times,
    std::uintptr_t resp_ptr, int resp_dt, const std::vector<double>& resp_sh) {
    auto sv = WasmInputView::from_wasm_heap(imgs_ptr, imgs_dt, imgs_sh);
    if (sv.shape.size() != 3 && sv.shape.size() != 4) {
        throw std::invalid_argument("merge_debevec expects stacked (P, H, W) or (P, H, W, C) images");
    }
    const std::size_t P = sv.shape[0];
    const std::size_t h = sv.shape[1];
    const std::size_t w = sv.shape[2];
    const std::size_t c = (sv.shape.size() == 4) ? sv.shape[3] : 1;
    if (P == 0 || times.size() != P) {
        throw std::invalid_argument("merge_debevec requires P >= 1 and matching times length");
    }

    const std::size_t slice_elems = h * w * c;
    std::vector<std::vector<std::uint8_t>> u8_bufs(P);
    std::vector<const std::uint8_t*> ptrs(P);
    for (std::size_t p = 0; p < P; ++p) {
        u8_bufs[p] = stack_slice_to_u8(sv, p, slice_elems);
        ptrs[p] = u8_bufs[p].data();
    }

    std::vector<double> resp_buf;
    const double* r_ptr = nullptr;
    if (resp_ptr != 0 && !resp_sh.empty()) {
        auto rv = WasmInputView::from_wasm_heap(resp_ptr, resp_dt, resp_sh);
        if (rv.n != 256 * c) {
            throw std::invalid_argument("response length must equal 256 * channels");
        }
        auto rd = view_as_const<double>(rv);
        resp_buf.assign(rd.data(), rd.data() + rv.n);
        r_ptr = resp_buf.data();
    }

    const std::vector<std::size_t> out_sh(sv.shape.begin() + 1, sv.shape.end());
    WasmArray out = WasmArray::create<double>(out_sh);
    if (!slimcv::merge_debevec_into(ptrs, times, r_ptr, h, w, c, out.mut_ptr<double>())) {
        throw std::runtime_error("merge_debevec_into failed");
    }
    return out;
}

WasmArray restoration_merge_mertens(
    std::uintptr_t imgs_ptr, int imgs_dt, const std::vector<double>& imgs_sh,
    double contrast_weight, double saturation_weight, double exposure_weight) {
    auto sv = WasmInputView::from_wasm_heap(imgs_ptr, imgs_dt, imgs_sh);
    if (sv.shape.size() != 3 && sv.shape.size() != 4) {
        throw std::invalid_argument("merge_mertens expects stacked (P, H, W) or (P, H, W, C) images");
    }
    const std::size_t P = sv.shape[0];
    const std::size_t h = sv.shape[1];
    const std::size_t w = sv.shape[2];
    const std::size_t c = (sv.shape.size() == 4) ? sv.shape[3] : 1;
    if (P == 0) {
        throw std::invalid_argument("merge_mertens requires P >= 1");
    }

    const std::vector<std::size_t> out_sh(sv.shape.begin() + 1, sv.shape.end());
    const std::size_t slice_elems = h * w * c;

    if (sv.dtype == WasmDType::Float32) {
        const auto* base = sv.as_typed<float>();
        std::vector<const float*> ptrs(P);
        for (std::size_t p = 0; p < P; ++p) ptrs[p] = base + p * slice_elems;
        WasmArray out = WasmArray::create<float>(out_sh);
        if (!slimcv::merge_mertens_into(
                ptrs, h, w, c, contrast_weight, saturation_weight, exposure_weight, out.mut_ptr<float>())) {
            throw std::runtime_error("merge_mertens_into failed");
        }
        return out;
    }

    std::vector<double> d_buf(P * slice_elems);
    if (sv.dtype == WasmDType::UInt8) {
        const auto* p = sv.as_typed<std::uint8_t>();
        for (std::size_t i = 0; i < d_buf.size(); ++i) d_buf[i] = static_cast<double>(p[i]) / 255.0;
    } else if (sv.dtype == WasmDType::UInt16) {
        const auto* p = sv.as_typed<std::uint16_t>();
        for (std::size_t i = 0; i < d_buf.size(); ++i) d_buf[i] = static_cast<double>(p[i]) / 65535.0;
    } else {
        auto fd = view_as_const<double>(sv);
        std::memcpy(d_buf.data(), fd.data(), d_buf.size() * sizeof(double));
    }

    std::vector<const double*> ptrs(P);
    for (std::size_t p = 0; p < P; ++p) ptrs[p] = d_buf.data() + p * slice_elems;
    WasmArray out = WasmArray::create<double>(out_sh);
    if (!slimcv::merge_mertens_into(
            ptrs, h, w, c, contrast_weight, saturation_weight, exposure_weight, out.mut_ptr<double>())) {
        throw std::runtime_error("merge_mertens_into failed");
    }
    return out;
}

template <typename Fn32, typename Fn64>
WasmArray run_tonemap_wasm(
    std::uintptr_t hdr_ptr, int hdr_dt, const std::vector<double>& hdr_sh,
    Fn32 fn32, Fn64 fn64, const char* name) {
    auto hv = WasmInputView::from_wasm_heap(hdr_ptr, hdr_dt, hdr_sh);
    std::size_t h = 0, w = 0, c = 0;
    validate_2d_or_3d(hv, name, h, w, c);
    if (hv.dtype == WasmDType::Float32) {
        WasmArray out = WasmArray::create<float>(hv.shape);
        if (!fn32(hv.as_typed<float>(), out.mut_ptr<float>(), h, w, c)) {
            throw std::runtime_error(std::string(name) + " failed");
        }
        return out;
    }
    auto hd = view_as_const<double>(hv);
    WasmArray out = WasmArray::create<double>(hv.shape);
    if (!fn64(hd.data(), out.mut_ptr<double>(), h, w, c)) {
        throw std::runtime_error(std::string(name) + " failed");
    }
    return out;
}

WasmArray restoration_tonemap_reinhard(
    std::uintptr_t hdr_ptr, int hdr_dt, const std::vector<double>& hdr_sh,
    double gamma, double intensity, double light_adapt, double color_adapt) {
    return run_tonemap_wasm(
        hdr_ptr, hdr_dt, hdr_sh,
        [&](const float* in, float* out, std::size_t h, std::size_t w, std::size_t c) {
            return slimcv::tonemap_reinhard_into(in, out, h, w, c, gamma, intensity, light_adapt, color_adapt);
        },
        [&](const double* in, double* out, std::size_t h, std::size_t w, std::size_t c) {
            return slimcv::tonemap_reinhard_into(in, out, h, w, c, gamma, intensity, light_adapt, color_adapt);
        },
        "tonemap_reinhard");
}

WasmArray restoration_tonemap_drago(
    std::uintptr_t hdr_ptr, int hdr_dt, const std::vector<double>& hdr_sh,
    double gamma, double saturation, double bias) {
    return run_tonemap_wasm(
        hdr_ptr, hdr_dt, hdr_sh,
        [&](const float* in, float* out, std::size_t h, std::size_t w, std::size_t c) {
            return slimcv::tonemap_drago_into(in, out, h, w, c, gamma, saturation, bias);
        },
        [&](const double* in, double* out, std::size_t h, std::size_t w, std::size_t c) {
            return slimcv::tonemap_drago_into(in, out, h, w, c, gamma, saturation, bias);
        },
        "tonemap_drago");
}

WasmArray restoration_tonemap_durand(
    std::uintptr_t hdr_ptr, int hdr_dt, const std::vector<double>& hdr_sh,
    double gamma, double contrast, double saturation, double sigma_spatial, double sigma_range) {
    return run_tonemap_wasm(
        hdr_ptr, hdr_dt, hdr_sh,
        [&](const float* in, float* out, std::size_t h, std::size_t w, std::size_t c) {
            return slimcv::tonemap_durand_into(in, out, h, w, c, gamma, contrast, saturation, sigma_spatial, sigma_range);
        },
        [&](const double* in, double* out, std::size_t h, std::size_t w, std::size_t c) {
            return slimcv::tonemap_durand_into(in, out, h, w, c, gamma, contrast, saturation, sigma_spatial, sigma_range);
        },
        "tonemap_durand");
}

WasmArray restoration_tonemap_mantiuk(
    std::uintptr_t hdr_ptr, int hdr_dt, const std::vector<double>& hdr_sh,
    double gamma, double scale, double saturation) {
    return run_tonemap_wasm(
        hdr_ptr, hdr_dt, hdr_sh,
        [&](const float* in, float* out, std::size_t h, std::size_t w, std::size_t c) {
            return slimcv::tonemap_mantiuk_into(in, out, h, w, c, gamma, scale, saturation);
        },
        [&](const double* in, double* out, std::size_t h, std::size_t w, std::size_t c) {
            return slimcv::tonemap_mantiuk_into(in, out, h, w, c, gamma, scale, saturation);
        },
        "tonemap_mantiuk");
}

WasmArray restoration_dehaze_dcp(
    std::uintptr_t img_ptr, int img_dt, const std::vector<double>& img_sh,
    int patch_size, double omega, double t_min, int radius, double eps) {
    auto iv = WasmInputView::from_wasm_heap(img_ptr, img_dt, img_sh);
    std::size_t h = 0, w = 0, c = 0;
    validate_2d_or_3d(iv, "dehaze_dcp", h, w, c);
    if (iv.dtype == WasmDType::Float32) {
        WasmArray out = WasmArray::create<float>(iv.shape);
        if (!slimcv::dehaze_dcp_into(iv.as_typed<float>(), out.mut_ptr<float>(), h, w, c, patch_size, omega, t_min, radius, eps)) {
            throw std::runtime_error("dehaze_dcp_into failed");
        }
        return out;
    }
    const bool is_u8 = (iv.dtype == WasmDType::UInt8);
    std::vector<double> in_d(iv.n);
    if (is_u8) {
        const auto* p = iv.as_typed<std::uint8_t>();
        for (std::size_t i = 0; i < iv.n; ++i) in_d[i] = static_cast<double>(p[i]) / 255.0;
    } else {
        auto fd = view_as_const<double>(iv);
        std::memcpy(in_d.data(), fd.data(), iv.n * sizeof(double));
    }
    std::vector<double> out_d(iv.n);
    if (!slimcv::dehaze_dcp_into(in_d.data(), out_d.data(), h, w, c, patch_size, omega, t_min, radius, eps)) {
        throw std::runtime_error("dehaze_dcp_into failed");
    }
    if (is_u8) {
        for (double& v : out_d) v *= 255.0;
        return round_clamp_u8(out_d, iv.shape);
    }
    return WasmArray::from_vector(out_d, iv.shape);
}

WasmArray restoration_multiband_blend(
    std::uintptr_t img1_ptr, int img1_dt, const std::vector<double>& img1_sh,
    std::uintptr_t img2_ptr, int img2_dt, const std::vector<double>& img2_sh,
    std::uintptr_t mask_ptr, int mask_dt, const std::vector<double>& mask_sh,
    int levels) {
    auto v1 = WasmInputView::from_wasm_heap(img1_ptr, img1_dt, img1_sh);
    auto v2 = WasmInputView::from_wasm_heap(img2_ptr, img2_dt, img2_sh);
    auto mv = WasmInputView::from_wasm_heap(mask_ptr, mask_dt, mask_sh);
    std::size_t h1 = 0, w1 = 0, c1 = 0, h2 = 0, w2 = 0, c2 = 0, mh = 0, mw = 0, mc = 0;
    validate_2d_or_3d(v1, "img1", h1, w1, c1);
    validate_2d_or_3d(v2, "img2", h2, w2, c2);
    validate_2d_or_3d(mv, "mask", mh, mw, mc);
    if (h1 != h2 || w1 != w2 || c1 != c2 || mh != h1 || mw != w1 || mc != 1) {
        throw std::invalid_argument("multiband_blend shape mismatch");
    }

    std::vector<double> md(h1 * w1);
    if (mv.dtype == WasmDType::Bool) {
        const auto* p = mv.as_typed<std::uint8_t>();
        for (std::size_t i = 0; i < md.size(); ++i) md[i] = p[i] ? 1.0 : 0.0;
    } else if (mv.dtype == WasmDType::UInt8) {
        const auto* p = mv.as_typed<std::uint8_t>();
        std::uint8_t mx = 0;
        for (std::size_t i = 0; i < md.size(); ++i) mx = std::max(mx, p[i]);
        const double s = (mx > 1) ? (1.0 / 255.0) : 1.0;
        for (std::size_t i = 0; i < md.size(); ++i) md[i] = static_cast<double>(p[i]) * s;
    } else {
        auto fd = view_as_const<double>(mv);
        for (std::size_t i = 0; i < md.size(); ++i) md[i] = std::clamp(fd[i], 0.0, 1.0);
    }

    if (v1.dtype == WasmDType::Float32 && v2.dtype == WasmDType::Float32) {
        std::vector<float> mf(md.begin(), md.end());
        WasmArray out = WasmArray::create<float>(v1.shape);
        if (!slimcv::multiband_blend_into(
                v1.as_typed<float>(), v2.as_typed<float>(), mf.data(), out.mut_ptr<float>(),
                h1, w1, c1, levels)) {
            throw std::runtime_error("multiband_blend_into failed");
        }
        return out;
    }

    auto d1 = view_as_const<double>(v1);
    auto d2 = view_as_const<double>(v2);
    std::vector<double> out_d(h1 * w1 * c1);
    if (!slimcv::multiband_blend_into(d1.data(), d2.data(), md.data(), out_d.data(), h1, w1, c1, levels)) {
        throw std::runtime_error("multiband_blend_into failed");
    }
    if (v1.dtype == WasmDType::UInt8 && v2.dtype == WasmDType::UInt8) {
        return round_clamp_u8(out_d, v1.shape);
    }
    return WasmArray::from_vector(out_d, v1.shape);
}

WasmArray transform_pyramid_collapse(
    const std::vector<double>& ptrs_js,
    const std::vector<int>& dtypes_js,
    const std::vector<double>& heights_js,
    const std::vector<double>& widths_js,
    int channels) {
    const std::size_t n = ptrs_js.size();
    if (n == 0 || dtypes_js.size() != n || heights_js.size() != n || widths_js.size() != n || channels <= 0) {
        throw std::invalid_argument("Invalid pyramid_collapse arguments");
    }
    const std::size_t ch = static_cast<std::size_t>(channels);
    std::vector<std::size_t> heights(n);
    std::vector<std::size_t> widths(n);
    std::vector<std::vector<double>> bufs(n);
    std::vector<const double*> ptrs(n);

    for (std::size_t k = 0; k < n; ++k) {
        heights[k] = static_cast<std::size_t>(heights_js[k]);
        widths[k] = static_cast<std::size_t>(widths_js[k]);
        const std::vector<double> sh = (ch > 1)
            ? std::vector<double>{heights_js[k], widths_js[k], static_cast<double>(channels)}
            : std::vector<double>{heights_js[k], widths_js[k]};
        auto lv = WasmInputView::from_wasm_heap(static_cast<std::uintptr_t>(ptrs_js[k]), dtypes_js[k], sh);
        auto ld = view_as_const<double>(lv);
        bufs[k].assign(ld.data(), ld.data() + lv.n);
        ptrs[k] = bufs[k].data();
    }

    const std::vector<std::size_t> out_sh = (ch > 1)
        ? std::vector<std::size_t>{heights[0], widths[0], ch}
        : std::vector<std::size_t>{heights[0], widths[0]};
    WasmArray out = WasmArray::create<double>(out_sh);
    if (!slimcv::pyramid_collapse_into(ptrs, heights, widths, ch, out.mut_ptr<double>())) {
        throw std::runtime_error("pyramid_collapse_into failed");
    }
    return out;
}

WasmEccResult registration_find_transform_ecc(
    std::uintptr_t tmpl_ptr, int tmpl_dt, const std::vector<double>& tmpl_sh,
    std::uintptr_t in_ptr, int in_dt, const std::vector<double>& in_sh,
    std::uintptr_t warp_ptr, int warp_dt, const std::vector<double>& warp_sh,
    const std::string& motion_str, int max_iters, double eps, int gauss_filt_size) {
    auto tv = WasmInputView::from_wasm_heap(tmpl_ptr, tmpl_dt, tmpl_sh);
    auto iv = WasmInputView::from_wasm_heap(in_ptr, in_dt, in_sh);
    const auto motion = parse_ecc_motion(motion_str);

    std::size_t th = 0, tw = 0, ih = 0, iw = 0;
    const std::vector<double> tmpl_d = to_gray_double(tv, th, tw);
    const std::vector<double> in_d = to_gray_double(iv, ih, iw);

    const std::size_t expected_rows = (motion == slimcv::EccMotionType::homography) ? 3 : 2;
    std::array<double, 9> init_buf{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    const double* init_ptr = nullptr;
    if (warp_ptr != 0 && !warp_sh.empty()) {
        auto wv = WasmInputView::from_wasm_heap(warp_ptr, warp_dt, warp_sh);
        if (wv.shape.size() != 2 || wv.shape[0] != expected_rows || wv.shape[1] != 3) {
            throw std::invalid_argument("warp_matrix has unexpected shape");
        }
        auto wd = view_as_const<double>(wv);
        std::memcpy(init_buf.data(), wd.data(), expected_rows * 3 * sizeof(double));
        init_ptr = init_buf.data();
    }

    slimcv::EccResult res{};
    if (!slimcv::find_transform_ecc(
            tmpl_d.data(), th, tw, in_d.data(), ih, iw,
            motion, max_iters, eps, gauss_filt_size, init_ptr, res)) {
        throw std::runtime_error("find_transform_ecc failed");
    }

    WasmEccResult out;
    out.cc = res.cc;
    out.iterations = res.iterations;
    out.converged = res.converged;
    out.warp_matrix = WasmArray::create<double>({expected_rows, 3});
    std::memcpy(out.warp_matrix.bytes.data(), res.warp_matrix.data(), expected_rows * 3 * sizeof(double));
    return out;
}

WasmFourierMellinResult registration_fourier_mellin(
    std::uintptr_t ref_ptr, int ref_dt, const std::vector<double>& ref_sh,
    std::uintptr_t mov_ptr, int mov_dt, const std::vector<double>& mov_sh) {
    auto rv = WasmInputView::from_wasm_heap(ref_ptr, ref_dt, ref_sh);
    auto mv = WasmInputView::from_wasm_heap(mov_ptr, mov_dt, mov_sh);

    std::size_t rh = 0, rw = 0, mh = 0, mw = 0;
    const std::vector<double> ref_d = to_gray_double(rv, rh, rw);
    const std::vector<double> mov_d = to_gray_double(mv, mh, mw);
    if (rh != mh || rw != mw) {
        throw std::invalid_argument("fourier_mellin requires ref and mov with matching spatial dimensions");
    }

    slimcv::FourierMellinResult res{};
    if (!slimcv::fourier_mellin(ref_d.data(), mov_d.data(), rh, rw, res)) {
        throw std::runtime_error("fourier_mellin failed");
    }

    WasmFourierMellinResult out;
    out.angle = res.angle;
    out.scale = res.scale;
    out.shift = WasmArray::from_vector(std::vector<double>{res.shift[0], res.shift[1]}, {2});
    out.matrix = WasmArray::from_vector(
        std::vector<double>(res.matrix.begin(), res.matrix.end()), {2, 3});
    return out;
}

} // namespace slimcv::wasm::enhance_reg_ext

EMSCRIPTEN_BINDINGS(slimcv_enhance_reg_ext) {
    using namespace emscripten;
    using namespace slimcv::wasm::enhance_reg_ext;

    class_<WasmEccResult>("registration_EccResult")
        .property("cc", &WasmEccResult::cc)
        .property("warp_matrix", &WasmEccResult::warp_matrix)
        .property("iterations", &WasmEccResult::iterations)
        .property("converged", &WasmEccResult::converged);

    class_<WasmFourierMellinResult>("registration_FourierMellinResult")
        .property("angle", &WasmFourierMellinResult::angle)
        .property("scale", &WasmFourierMellinResult::scale)
        .property("shift", &WasmFourierMellinResult::shift)
        .property("matrix", &WasmFourierMellinResult::matrix);

    function("restoration_poisson_blend", &restoration_poisson_blend);
    function("restoration_inpaint_telea", &restoration_inpaint_telea);
    function("restoration_calibrate_debevec", &restoration_calibrate_debevec);
    function("restoration_merge_debevec", &restoration_merge_debevec);
    function("restoration_merge_mertens", &restoration_merge_mertens);
    function("restoration_tonemap_reinhard", &restoration_tonemap_reinhard);
    function("restoration_tonemap_drago", &restoration_tonemap_drago);
    function("restoration_tonemap_durand", &restoration_tonemap_durand);
    function("restoration_tonemap_mantiuk", &restoration_tonemap_mantiuk);
    function("restoration_dehaze_dcp", &restoration_dehaze_dcp);
    function("restoration_multiband_blend", &restoration_multiband_blend);
    function("transform_pyramid_collapse", &transform_pyramid_collapse);
    function("registration_find_transform_ecc", &registration_find_transform_ecc);
    function("registration_fourier_mellin", &registration_fourier_mellin);
}
