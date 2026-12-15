#include "wasm_ndarray.hpp"
#include "slimcv/color_isp.hpp"
#include "slimcv/convert.hpp"

#include <emscripten/bind.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace slimcv::wasm::color_isp {

namespace {

std::string to_lower_ascii(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char ch : s) {
        out.push_back(static_cast<char>(std::tolower(ch)));
    }
    return out;
}

slimcv::BayerPattern parse_bayer_pattern(const std::string& pattern) {
    const std::string p = to_lower_ascii(pattern);
    if (p == "rggb") return slimcv::BayerPattern::rggb;
    if (p == "bggr") return slimcv::BayerPattern::bggr;
    if (p == "grbg") return slimcv::BayerPattern::grbg;
    if (p == "gbrg") return slimcv::BayerPattern::gbrg;
    throw std::invalid_argument("Unsupported Bayer pattern: " + pattern);
}

slimcv::DemosaicMethod parse_demosaic_method(const std::string& method) {
    const std::string m = to_lower_ascii(method);
    if (m == "malvar") return slimcv::DemosaicMethod::malvar;
    if (m == "ahd") return slimcv::DemosaicMethod::ahd;
    if (m == "rcd") return slimcv::DemosaicMethod::rcd;
    throw std::invalid_argument("Unsupported demosaic method: " + method);
}

slimcv::WhiteBalanceMethod parse_wb_method(const std::string& method) {
    const std::string m = to_lower_ascii(method);
    if (m == "gray_world") return slimcv::WhiteBalanceMethod::gray_world;
    if (m == "shades_of_gray") return slimcv::WhiteBalanceMethod::shades_of_gray;
    throw std::invalid_argument("Unsupported white_balance method: " + method);
}

void require_trailing_rgb(const WasmInputView& v, const char* name) {
    if (v.shape.empty() || v.shape.back() != 3) {
        throw std::invalid_argument(std::string(name) + " must have trailing axis of size 3");
    }
}

std::vector<double> view_to_unit_double(const WasmInputView& v) {
    std::vector<double> out(v.n);
    if (v.n == 0) return out;
    if (v.dtype == WasmDType::Float64) {
        std::memcpy(out.data(), v.as_typed<double>(), v.n * sizeof(double));
    } else if (v.dtype == WasmDType::Float32) {
        const auto* p = v.as_typed<float>();
        for (std::size_t i = 0; i < v.n; ++i) out[i] = static_cast<double>(p[i]);
    } else if (v.dtype == WasmDType::UInt8) {
        const auto* p = v.as_typed<std::uint8_t>();
        for (std::size_t i = 0; i < v.n; ++i) out[i] = static_cast<double>(p[i]) / 255.0;
    } else if (v.dtype == WasmDType::UInt16) {
        const auto* p = v.as_typed<std::uint16_t>();
        for (std::size_t i = 0; i < v.n; ++i) out[i] = static_cast<double>(p[i]) / 65535.0;
    } else {
        slimcv::convert_into(v.ptr, out.data(), v.n, to_pixel_type(v.dtype), slimcv::PixelType::float64);
    }
    return out;
}

template <typename Fn32, typename Fn64>
WasmArray run_triple_wasm(
    std::uintptr_t ptr,
    int dt,
    const std::vector<double>& sh,
    bool unit_normalize_int,
    const char* name,
    Fn32 fn32,
    Fn64 fn64) {
    auto iv = WasmInputView::from_wasm_heap(ptr, dt, sh);
    require_trailing_rgb(iv, name);
    const std::size_t count = iv.n / 3;

    if (iv.dtype == WasmDType::Float32) {
        WasmArray out = WasmArray::create<float>(iv.shape);
        if (!fn32(iv.as_typed<float>(), out.mut_ptr<float>(), count)) {
            throw std::runtime_error(std::string(name) + " failed");
        }
        return out;
    }

    WasmArray out = WasmArray::create<double>(iv.shape);
    if (unit_normalize_int) {
        std::vector<double> in_d = view_to_unit_double(iv);
        if (!fn64(in_d.data(), out.mut_ptr<double>(), count)) {
            throw std::runtime_error(std::string(name) + " failed");
        }
    } else {
        auto in_v = view_as_const<double>(iv);
        if (!fn64(in_v.data(), out.mut_ptr<double>(), count)) {
            throw std::runtime_error(std::string(name) + " failed");
        }
    }
    return out;
}

WasmArray color_demosaic_bayer(
    std::uintptr_t ptr,
    int dt,
    const std::vector<double>& sh,
    const std::string& pattern_str,
    const std::string& method_str) {
    const auto pattern = parse_bayer_pattern(pattern_str);
    const auto method = parse_demosaic_method(method_str);
    auto iv = WasmInputView::from_wasm_heap(ptr, dt, sh);
    if (iv.shape.size() != 2) {
        throw std::invalid_argument("demosaic_bayer requires a 2D (H, W) array");
    }

    const std::size_t h = iv.shape[0];
    const std::size_t w = iv.shape[1];
    const std::vector<std::size_t> out_sh{h, w, 3};

    if (iv.dtype == WasmDType::UInt8) {
        WasmArray out = WasmArray::create<std::uint8_t>(out_sh);
        if (!slimcv::demosaic_bayer_into(iv.as_typed<std::uint8_t>(), out.mut_ptr<std::uint8_t>(), h, w, pattern, method)) {
            throw std::runtime_error("demosaic_bayer_into failed");
        }
        return out;
    }
    if (iv.dtype == WasmDType::UInt16) {
        WasmArray out = WasmArray::create<std::uint16_t>(out_sh);
        if (!slimcv::demosaic_bayer_into(iv.as_typed<std::uint16_t>(), out.mut_ptr<std::uint16_t>(), h, w, pattern, method)) {
            throw std::runtime_error("demosaic_bayer_into failed");
        }
        return out;
    }
    if (iv.dtype == WasmDType::Float32) {
        WasmArray out = WasmArray::create<float>(out_sh);
        if (!slimcv::demosaic_bayer_into(iv.as_typed<float>(), out.mut_ptr<float>(), h, w, pattern, method)) {
            throw std::runtime_error("demosaic_bayer_into failed");
        }
        return out;
    }
    if (iv.dtype == WasmDType::Float64) {
        WasmArray out = WasmArray::create<double>(out_sh);
        if (!slimcv::demosaic_bayer_into(iv.as_typed<double>(), out.mut_ptr<double>(), h, w, pattern, method)) {
            throw std::runtime_error("demosaic_bayer_into failed");
        }
        return out;
    }
    throw std::invalid_argument("demosaic_bayer supports uint8, uint16, float32, and float64");
}

WasmArray color_rgb2oklab(std::uintptr_t ptr, int dt, const std::vector<double>& sh) {
    return run_triple_wasm(
        ptr, dt, sh, true, "rgb2oklab",
        [](const float* in, float* out, std::size_t n) { return slimcv::rgb2oklab_into(in, out, n); },
        [](const double* in, double* out, std::size_t n) { return slimcv::rgb2oklab_into(in, out, n); });
}

WasmArray color_oklab2rgb(std::uintptr_t ptr, int dt, const std::vector<double>& sh) {
    return run_triple_wasm(
        ptr, dt, sh, false, "oklab2rgb",
        [](const float* in, float* out, std::size_t n) { return slimcv::oklab2rgb_into(in, out, n); },
        [](const double* in, double* out, std::size_t n) { return slimcv::oklab2rgb_into(in, out, n); });
}

WasmArray color_rgb2oklch(std::uintptr_t ptr, int dt, const std::vector<double>& sh) {
    return run_triple_wasm(
        ptr, dt, sh, true, "rgb2oklch",
        [](const float* in, float* out, std::size_t n) { return slimcv::rgb2oklch_into(in, out, n); },
        [](const double* in, double* out, std::size_t n) { return slimcv::rgb2oklch_into(in, out, n); });
}

WasmArray color_oklch2rgb(std::uintptr_t ptr, int dt, const std::vector<double>& sh) {
    return run_triple_wasm(
        ptr, dt, sh, false, "oklch2rgb",
        [](const float* in, float* out, std::size_t n) { return slimcv::oklch2rgb_into(in, out, n); },
        [](const double* in, double* out, std::size_t n) { return slimcv::oklch2rgb_into(in, out, n); });
}

WasmArray color_rgb2ictcp(std::uintptr_t ptr, int dt, const std::vector<double>& sh, double peak_nits) {
    if (!std::isfinite(peak_nits) || peak_nits <= 0.0) {
        throw std::invalid_argument("peak_nits must be finite and > 0");
    }
    return run_triple_wasm(
        ptr, dt, sh, true, "rgb2ictcp",
        [peak_nits](const float* in, float* out, std::size_t n) {
            return slimcv::rgb2ictcp_into(in, out, n, peak_nits);
        },
        [peak_nits](const double* in, double* out, std::size_t n) {
            return slimcv::rgb2ictcp_into(in, out, n, peak_nits);
        });
}

WasmArray color_ictcp2rgb(std::uintptr_t ptr, int dt, const std::vector<double>& sh, double peak_nits) {
    if (!std::isfinite(peak_nits) || peak_nits <= 0.0) {
        throw std::invalid_argument("peak_nits must be finite and > 0");
    }
    return run_triple_wasm(
        ptr, dt, sh, false, "ictcp2rgb",
        [peak_nits](const float* in, float* out, std::size_t n) {
            return slimcv::ictcp2rgb_into(in, out, n, peak_nits);
        },
        [peak_nits](const double* in, double* out, std::size_t n) {
            return slimcv::ictcp2rgb_into(in, out, n, peak_nits);
        });
}

WasmArray color_white_balance(
    std::uintptr_t ptr,
    int dt,
    const std::vector<double>& sh,
    const std::string& method_str,
    double p) {
    const auto method = parse_wb_method(method_str);
    if (method == slimcv::WhiteBalanceMethod::shades_of_gray && (!std::isfinite(p) || p <= 0.0)) {
        throw std::invalid_argument("p must be finite and > 0");
    }
    auto iv = WasmInputView::from_wasm_heap(ptr, dt, sh);
    require_trailing_rgb(iv, "white_balance");
    const std::size_t count = iv.n / 3;

    if (iv.dtype == WasmDType::UInt8) {
        WasmArray out = WasmArray::create<std::uint8_t>(iv.shape);
        if (!slimcv::white_balance_into(iv.as_typed<std::uint8_t>(), out.mut_ptr<std::uint8_t>(), count, method, p)) {
            throw std::runtime_error("white_balance_into failed");
        }
        return out;
    }
    if (iv.dtype == WasmDType::UInt16) {
        WasmArray out = WasmArray::create<std::uint16_t>(iv.shape);
        if (!slimcv::white_balance_into(iv.as_typed<std::uint16_t>(), out.mut_ptr<std::uint16_t>(), count, method, p)) {
            throw std::runtime_error("white_balance_into failed");
        }
        return out;
    }
    if (iv.dtype == WasmDType::Float32) {
        WasmArray out = WasmArray::create<float>(iv.shape);
        if (!slimcv::white_balance_into(iv.as_typed<float>(), out.mut_ptr<float>(), count, method, p)) {
            throw std::runtime_error("white_balance_into failed");
        }
        return out;
    }

    auto fd = view_as_const<double>(iv);
    WasmArray out = WasmArray::create<double>(iv.shape);
    if (!slimcv::white_balance_into(fd.data(), out.mut_ptr<double>(), count, method, p)) {
        throw std::runtime_error("white_balance_into failed");
    }
    return out;
}

WasmArray color_retinex_msrcr(
    std::uintptr_t ptr,
    int dt,
    const std::vector<double>& sh,
    const std::vector<double>& sigmas,
    double alpha,
    double beta,
    double gain,
    double offset) {
    if (sigmas.empty()) {
        throw std::invalid_argument("sigmas must be non-empty");
    }
    for (double s : sigmas) {
        if (!std::isfinite(s) || s <= 0.0) {
            throw std::invalid_argument("sigmas entries must be finite and > 0");
        }
    }
    if (!std::isfinite(alpha) || alpha <= 0.0 ||
        !std::isfinite(beta) || !std::isfinite(gain) || !std::isfinite(offset)) {
        throw std::invalid_argument("retinex_msrcr parameters must be finite and alpha > 0");
    }

    auto iv = WasmInputView::from_wasm_heap(ptr, dt, sh);
    if (iv.shape.size() != 3 || iv.shape[2] != 3) {
        throw std::invalid_argument("retinex_msrcr requires a 3D (H, W, 3) image");
    }
    const std::size_t h = iv.shape[0];
    const std::size_t w = iv.shape[1];

    if (iv.dtype == WasmDType::Float32) {
        WasmArray out = WasmArray::create<float>(iv.shape);
        if (!slimcv::retinex_msrcr_into(
                iv.as_typed<float>(), out.mut_ptr<float>(), h, w, sigmas, alpha, beta, gain, offset)) {
            throw std::runtime_error("retinex_msrcr_into failed");
        }
        return out;
    }

    std::vector<double> in_d = view_to_unit_double(iv);
    WasmArray out = WasmArray::create<double>(iv.shape);
    if (!slimcv::retinex_msrcr_into(
            in_d.data(), out.mut_ptr<double>(), h, w, sigmas, alpha, beta, gain, offset)) {
        throw std::runtime_error("retinex_msrcr_into failed");
    }
    return out;
}

} // namespace

} // namespace slimcv::wasm::color_isp

EMSCRIPTEN_BINDINGS(slimcv_color_isp_ext) {
    using namespace emscripten;
    using namespace slimcv::wasm::color_isp;

    function("color_demosaic_bayer", &color_demosaic_bayer);
    function("color_rgb2oklab", &color_rgb2oklab);
    function("color_oklab2rgb", &color_oklab2rgb);
    function("color_rgb2oklch", &color_rgb2oklch);
    function("color_oklch2rgb", &color_oklch2rgb);
    function("color_rgb2ictcp", &color_rgb2ictcp);
    function("color_ictcp2rgb", &color_ictcp2rgb);
    function("color_white_balance", &color_white_balance);
    function("color_retinex_msrcr", &color_retinex_msrcr);
}
