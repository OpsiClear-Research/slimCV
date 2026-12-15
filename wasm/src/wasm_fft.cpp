#include "wasm_ndarray.hpp"
#include "fft_irfftn.hpp"
#include "slimcv/fft.hpp"
#include <emscripten/bind.h>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace slimcv::wasm::fft {
namespace {

std::vector<std::size_t> parse_axes(const std::vector<int>& axes_in, std::size_t ndim, std::size_t trailing = 0) {
    if (axes_in.empty()) return slimcv::detail::fft_default_axes(ndim, trailing);
    std::vector<std::size_t> out;
    out.reserve(axes_in.size());
    for (int ax : axes_in) {
        if (ax < 0) ax += static_cast<int>(ndim);
        if (ax < 0 || static_cast<std::size_t>(ax) >= ndim) {
            throw std::invalid_argument("FFT axis out of bounds");
        }
        out.push_back(static_cast<std::size_t>(ax));
    }
    return out;
}

template <class T>
WasmArray run_c2r(const WasmInputView& v, const std::vector<double>& sizes,
                  const std::vector<std::size_t>& axes, bool ortho, bool fwd) {
    WasmArray out = WasmArray::create<T>(slimcv::detail::irfftn_output_shape<T>(v.shape, axes, sizes));
    slimcv::detail::irfftn_resized_into(v.as_typed<std::complex<T>>(), out.mut_ptr<T>(),
                                        v.shape, out.shape, axes, ortho, fwd);
    return out;
}

void parse_norm(const std::string& norm, bool& ortho, bool& fwd) {
    ortho = (norm == "ortho");
    fwd = (norm == "forward");
    if (!ortho && !fwd && norm != "backward") {
        throw std::invalid_argument("norm must be 'backward', 'ortho', or 'forward'");
    }
}

slimcv::DctNorm parse_dct_norm(const std::string& norm) {
    if (norm == "backward") return slimcv::DctNorm::backward;
    if (norm == "ortho") return slimcv::DctNorm::ortho;
    if (norm == "forward") return slimcv::DctNorm::forward;
    throw std::invalid_argument("norm must be 'backward', 'ortho', or 'forward'");
}

}  // namespace

WasmArray fft_c2c_nd(std::uintptr_t ptr, int dtype_code, const std::vector<double>& shape_js,
                     const std::vector<int>& axes_in, const std::string& norm, bool forward) {
    const auto v = WasmInputView::from_wasm_heap(ptr, dtype_code, shape_js);
    const auto axes = parse_axes(axes_in, v.shape.size());
    bool ortho = false, fwd = false;
    parse_norm(norm, ortho, fwd);

    if (v.dtype == WasmDType::Float32 || v.dtype == WasmDType::Complex64) {
        WasmArray out(WasmDType::Complex64, v.shape);
        if (v.dtype == WasmDType::Complex64) {
            if (forward) slimcv::fftn_into(v.as_typed<std::complex<float>>(), out.mut_ptr<std::complex<float>>(), v.shape, axes, ortho, fwd);
            else slimcv::ifftn_into(v.as_typed<std::complex<float>>(), out.mut_ptr<std::complex<float>>(), v.shape, axes, ortho, fwd);
        } else {
            const auto* src = v.as_typed<float>();
            std::vector<std::complex<float>> tmp(v.n);
            for (std::size_t i = 0; i < v.n; ++i) tmp[i] = {src[i], 0.0f};
            if (forward) slimcv::fftn_into(tmp.data(), out.mut_ptr<std::complex<float>>(), v.shape, axes, ortho, fwd);
            else slimcv::ifftn_into(tmp.data(), out.mut_ptr<std::complex<float>>(), v.shape, axes, ortho, fwd);
        }
        return out;
    }

    WasmArray out(WasmDType::Complex128, v.shape);
    if (v.dtype == WasmDType::Complex128) {
        if (forward) slimcv::fftn_into(v.as_typed<std::complex<double>>(), out.mut_ptr<std::complex<double>>(), v.shape, axes, ortho, fwd);
        else slimcv::ifftn_into(v.as_typed<std::complex<double>>(), out.mut_ptr<std::complex<double>>(), v.shape, axes, ortho, fwd);
    } else {
        const auto f64 = view_as_const<double>(v);
        std::vector<std::complex<double>> tmp(f64.size());
        for (std::size_t i = 0; i < f64.size(); ++i) tmp[i] = {f64[i], 0.0};
        if (forward) slimcv::fftn_into(tmp.data(), out.mut_ptr<std::complex<double>>(), v.shape, axes, ortho, fwd);
        else slimcv::ifftn_into(tmp.data(), out.mut_ptr<std::complex<double>>(), v.shape, axes, ortho, fwd);
    }
    return out;
}

WasmArray fft_rfftn(std::uintptr_t ptr, int dtype_code, const std::vector<double>& shape_js,
                    const std::vector<int>& axes_in, const std::string& norm) {
    const auto v = WasmInputView::from_wasm_heap(ptr, dtype_code, shape_js);
    if (v.dtype == WasmDType::Complex64 || v.dtype == WasmDType::Complex128) {
        throw std::invalid_argument("rfftn expects a real array");
    }
    const auto axes = parse_axes(axes_in, v.shape.size());
    bool ortho = false, fwd = false;
    parse_norm(norm, ortho, fwd);
    auto out_shape = v.shape;
    out_shape[axes.back()] = v.shape[axes.back()] / 2 + 1;
    if (v.dtype == WasmDType::Float32) {
        WasmArray out(WasmDType::Complex64, out_shape);
        slimcv::rfftn_into(v.as_typed<float>(), out.mut_ptr<std::complex<float>>(), v.shape, axes, ortho, fwd);
        return out;
    }
    WasmArray out(WasmDType::Complex128, out_shape);
    const auto f64 = view_as_const<double>(v);
    slimcv::rfftn_into(f64.data(), out.mut_ptr<std::complex<double>>(), v.shape, axes, ortho, fwd);
    return out;
}

WasmArray fft_irfftn(std::uintptr_t ptr, int dtype_code, const std::vector<double>& shape_js,
                     const std::vector<double>& s_in, const std::vector<int>& axes_in, const std::string& norm) {
    const auto v = WasmInputView::from_wasm_heap(ptr, dtype_code, shape_js);
    const auto axes = parse_axes(axes_in, v.shape.size(), s_in.size());
    bool ortho = false, fwd = false;
    parse_norm(norm, ortho, fwd);
    if (v.dtype == WasmDType::Complex64) return run_c2r<float>(v, s_in, axes, ortho, fwd);
    if (v.dtype == WasmDType::Complex128) return run_c2r<double>(v, s_in, axes, ortho, fwd);
    throw std::invalid_argument("irfftn expects a complex array");
}

WasmArray fft_dcst(std::uintptr_t ptr, int dtype_code, const std::vector<double>& shape_js,
                   int type, const std::vector<int>& axes_in, const std::string& norm_str,
                   bool cosine, bool inverse) {
    const auto v = WasmInputView::from_wasm_heap(ptr, dtype_code, shape_js);
    if (v.dtype == WasmDType::Complex64 || v.dtype == WasmDType::Complex128) {
        throw std::invalid_argument("DCT/DST expects a real array");
    }
    const auto axes = parse_axes(axes_in, v.shape.size());
    const auto norm = parse_dct_norm(norm_str);
    if (v.dtype == WasmDType::Float32) {
        WasmArray out(WasmDType::Float32, v.shape);
        if (cosine) {
            if (inverse) slimcv::idctn_into(v.as_typed<float>(), out.mut_ptr<float>(), v.shape, axes, type, norm);
            else slimcv::dctn_into(v.as_typed<float>(), out.mut_ptr<float>(), v.shape, axes, type, norm);
        } else {
            if (inverse) slimcv::idstn_into(v.as_typed<float>(), out.mut_ptr<float>(), v.shape, axes, type, norm);
            else slimcv::dstn_into(v.as_typed<float>(), out.mut_ptr<float>(), v.shape, axes, type, norm);
        }
        return out;
    }
    WasmArray out(WasmDType::Float64, v.shape);
    const auto f64 = view_as_const<double>(v);
    if (cosine) {
        if (inverse) slimcv::idctn_into(f64.data(), out.mut_ptr<double>(), v.shape, axes, type, norm);
        else slimcv::dctn_into(f64.data(), out.mut_ptr<double>(), v.shape, axes, type, norm);
    } else {
        if (inverse) slimcv::idstn_into(f64.data(), out.mut_ptr<double>(), v.shape, axes, type, norm);
        else slimcv::dstn_into(f64.data(), out.mut_ptr<double>(), v.shape, axes, type, norm);
    }
    return out;
}

double fft_next_fast_len_js(double target, bool real) {
    if (target <= 0) return 0.0;
    return static_cast<double>(slimcv::next_fast_len(static_cast<std::size_t>(target), real));
}

}  // namespace slimcv::wasm::fft

EMSCRIPTEN_BINDINGS(slimcv_fft) {
    using namespace emscripten;
    using namespace slimcv::wasm::fft;
    function("fft_c2c_nd", &fft_c2c_nd);
    function("fft_rfftn", &fft_rfftn);
    function("fft_irfftn", &fft_irfftn);
    function("fft_dcst", &fft_dcst);
    function("fft_next_fast_len", &fft_next_fast_len_js);
}
