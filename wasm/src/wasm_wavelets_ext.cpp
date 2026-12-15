#include "wasm_ndarray.hpp"
#include "slimcv/wavelets.hpp"

#include <emscripten/bind.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace slimcv::wasm::wavelets_ext {

struct WaveletBandsWasm {
    std::vector<std::string> keys;
    std::vector<WasmArray> arrays;
};

namespace {

std::vector<std::size_t> parse_axes(const std::vector<int>& axes_in, std::size_t ndim) {
    if (axes_in.empty()) {
        std::vector<std::size_t> all(ndim);
        std::iota(all.begin(), all.end(), std::size_t{0});
        return all;
    }
    std::vector<std::size_t> out;
    out.reserve(axes_in.size());
    std::vector<bool> seen(ndim, false);
    for (int ax : axes_in) {
        if (ax < 0) ax += static_cast<int>(ndim);
        if (ax < 0 || static_cast<std::size_t>(ax) >= ndim) {
            throw std::invalid_argument("wavelet axis out of bounds");
        }
        const auto uax = static_cast<std::size_t>(ax);
        if (seen[uax]) throw std::invalid_argument("wavelet axes must be unique");
        seen[uax] = true;
        out.push_back(uax);
    }
    return out;
}

template <class T>
WaveletBandsWasm pack_subbands(std::vector<slimcv::WaveletSubband<T>> bands) {
    WaveletBandsWasm res;
    res.keys.reserve(bands.size());
    res.arrays.reserve(bands.size());
    for (auto& sb : bands) {
        res.keys.push_back(std::move(sb.key));
        res.arrays.push_back(WasmArray::from_vector(sb.data, sb.shape));
    }
    return res;
}

struct PackedBandInput {
    std::string key;
    WasmInputView view;
};

std::vector<PackedBandInput> unpack_band_inputs(
    const std::vector<std::string>& keys,
    const std::vector<double>& ptrs,
    const std::vector<int>& dtype_codes,
    const std::vector<double>& flat_shapes,
    const std::vector<int>& shape_lens) {
    const std::size_t count = keys.size();
    if (ptrs.size() != count || dtype_codes.size() != count || shape_lens.size() != count) {
        throw std::invalid_argument("Mismatched wavelet band metadata lengths");
    }
    std::vector<PackedBandInput> out;
    out.reserve(count);
    std::size_t shape_off = 0;
    for (std::size_t i = 0; i < count; ++i) {
        if (shape_lens[i] <= 0) throw std::invalid_argument("shape_len must be positive");
        const auto slen = static_cast<std::size_t>(shape_lens[i]);
        if (shape_off + slen > flat_shapes.size()) {
            throw std::invalid_argument("flat_shapes truncated");
        }
        std::vector<double> sh(flat_shapes.begin() + static_cast<std::ptrdiff_t>(shape_off),
                               flat_shapes.begin() + static_cast<std::ptrdiff_t>(shape_off + slen));
        shape_off += slen;
        auto view = WasmInputView::from_wasm_heap(static_cast<std::uintptr_t>(ptrs[i]), dtype_codes[i], sh);
        out.push_back({keys[i], std::move(view)});
    }
    if (shape_off != flat_shapes.size()) {
        throw std::invalid_argument("flat_shapes has trailing entries");
    }
    return out;
}

}  // namespace

WaveletBandsWasm fft_dwt(
    std::uintptr_t ptr,
    int dtype_code,
    const std::vector<double>& shape_js,
    const std::string& wavelet,
    const std::string& mode_str,
    const std::vector<int>& axes_in) {
    const auto v = WasmInputView::from_wasm_heap(ptr, dtype_code, shape_js);
    if (v.dtype == WasmDType::Complex64 || v.dtype == WasmDType::Complex128) {
        throw std::invalid_argument("dwt expects a real array");
    }
    const auto kind = slimcv::parse_wavelet(wavelet);
    const auto mode = slimcv::parse_wavelet_mode(mode_str);
    const auto axes = parse_axes(axes_in, v.shape.size());

    if (slimcv::wavelet_supports_integer(kind) && v.dtype == WasmDType::Int16) {
        return pack_subbands(slimcv::dwt_nd_cdf53_i16(v.as_typed<std::int16_t>(), v.shape, axes, kind, mode));
    }
    if (slimcv::wavelet_supports_integer(kind) && v.dtype == WasmDType::Int32) {
        return pack_subbands(slimcv::dwt_nd_cdf53_i32(v.as_typed<std::int32_t>(), v.shape, axes, kind, mode));
    }
    if (v.dtype == WasmDType::Float32) {
        return pack_subbands(slimcv::dwt_nd<float>(v.as_typed<float>(), v.shape, axes, kind, mode));
    }
    const auto f64 = view_as_const<double>(v);
    return pack_subbands(slimcv::dwt_nd<double>(f64.data(), v.shape, axes, kind, mode));
}

WasmArray fft_idwt(
    const std::vector<std::string>& keys,
    const std::vector<double>& ptrs,
    const std::vector<int>& dtype_codes,
    const std::vector<double>& flat_shapes,
    const std::vector<int>& shape_lens,
    const std::string& wavelet,
    const std::string& mode_str,
    const std::vector<int>& axes_in) {
    const auto kind = slimcv::parse_wavelet(wavelet);
    const auto mode = slimcv::parse_wavelet_mode(mode_str);
    const auto inputs = unpack_band_inputs(keys, ptrs, dtype_codes, flat_shapes, shape_lens);
    if (inputs.empty()) throw std::invalid_argument("idwt requires non-empty subbands");

    const auto axes = parse_axes(axes_in, inputs.front().view.shape.size());
    bool all_i16 = true;
    bool all_i32_compat = true;
    bool all_f32 = true;
    for (const auto& in : inputs) {
        if (in.view.dtype != WasmDType::Int16) all_i16 = false;
        if (in.view.dtype != WasmDType::Int16 && in.view.dtype != WasmDType::Int32) all_i32_compat = false;
        if (in.view.dtype != WasmDType::Float32) all_f32 = false;
    }

    std::vector<std::size_t> out_shape;
    if (slimcv::wavelet_supports_integer(kind) && (all_i16 || all_i32_compat)) {
        std::vector<slimcv::WaveletSubband<std::int32_t>> bands;
        bands.reserve(inputs.size());
        for (const auto& in : inputs) {
            auto vals = view_as_const<std::int32_t>(in.view);
            bands.push_back({in.key, in.view.shape, std::vector<std::int32_t>(vals.data(), vals.data() + vals.size())});
        }
        if (all_i16) {
            auto out = slimcv::idwt_nd_cdf53_i16(bands, axes, kind, mode, out_shape);
            return WasmArray::from_vector(out, out_shape);
        }
        auto out = slimcv::idwt_nd_cdf53_i32(bands, axes, kind, mode, out_shape);
        return WasmArray::from_vector(out, out_shape);
    }
    if (all_f32) {
        std::vector<slimcv::WaveletSubband<float>> bands;
        bands.reserve(inputs.size());
        for (const auto& in : inputs) {
            const auto* p = in.view.as_typed<float>();
            bands.push_back({in.key, in.view.shape, std::vector<float>(p, p + in.view.n)});
        }
        auto out = slimcv::idwt_nd<float>(bands, axes, kind, mode, out_shape);
        return WasmArray::from_vector(out, out_shape);
    }

    std::vector<slimcv::WaveletSubband<double>> bands;
    bands.reserve(inputs.size());
    for (const auto& in : inputs) {
        auto vals = view_as_const<double>(in.view);
        bands.push_back({in.key, in.view.shape, std::vector<double>(vals.data(), vals.data() + vals.size())});
    }
    auto out = slimcv::idwt_nd<double>(bands, axes, kind, mode, out_shape);
    return WasmArray::from_vector(out, out_shape);
}

WaveletBandsWasm fft_wavedec(
    std::uintptr_t ptr,
    int dtype_code,
    const std::vector<double>& shape_js,
    const std::string& wavelet,
    int level,
    const std::string& mode_str,
    const std::vector<int>& axes_in) {
    const auto v = WasmInputView::from_wasm_heap(ptr, dtype_code, shape_js);
    if (v.dtype == WasmDType::Complex64 || v.dtype == WasmDType::Complex128) {
        throw std::invalid_argument("wavedec expects a real array");
    }
    const auto kind = slimcv::parse_wavelet(wavelet);
    const auto mode = slimcv::parse_wavelet_mode(mode_str);
    const auto axes = parse_axes(axes_in, v.shape.size());

    auto pack_decomp = [&]<class T>(slimcv::WaveletDecomposition<T> decomp) {
        WaveletBandsWasm res;
        res.keys.push_back(std::string(axes.size(), 'a'));
        res.arrays.push_back(WasmArray::from_vector(decomp.approx, decomp.approx_shape));
        for (std::size_t lv = 0; lv < decomp.details.size(); ++lv) {
            for (auto& sb : decomp.details[lv]) {
                res.keys.push_back(std::to_string(lv) + ":" + sb.key);
                res.arrays.push_back(WasmArray::from_vector(sb.data, sb.shape));
            }
        }
        return res;
    };

    if (v.dtype == WasmDType::Float32) {
        return pack_decomp(slimcv::wavedec_nd<float>(v.as_typed<float>(), v.shape, axes, kind, level, mode));
    }
    const auto f64 = view_as_const<double>(v);
    return pack_decomp(slimcv::wavedec_nd<double>(f64.data(), v.shape, axes, kind, level, mode));
}

WasmArray fft_waverec(
    const std::vector<std::string>& keys,
    const std::vector<double>& ptrs,
    const std::vector<int>& dtype_codes,
    const std::vector<double>& flat_shapes,
    const std::vector<int>& shape_lens,
    const std::string& wavelet,
    const std::string& mode_str,
    const std::vector<int>& axes_in) {
    const auto kind = slimcv::parse_wavelet(wavelet);
    const auto mode = slimcv::parse_wavelet_mode(mode_str);
    const auto inputs = unpack_band_inputs(keys, ptrs, dtype_codes, flat_shapes, shape_lens);
    if (inputs.empty()) throw std::invalid_argument("waverec requires at least approx array");

    const auto axes = parse_axes(axes_in, inputs.front().view.shape.size());
    bool all_f32 = true;
    for (const auto& in : inputs) {
        if (in.view.dtype != WasmDType::Float32) {
            all_f32 = false;
            break;
        }
    }

    auto run_rec = [&]<class T>() {
        slimcv::WaveletDecomposition<T> decomp;
        decomp.approx_shape = inputs[0].view.shape;
        auto first_vals = view_as_const<T>(inputs[0].view);
        decomp.approx.assign(first_vals.data(), first_vals.data() + first_vals.size());
        for (std::size_t i = 1; i < inputs.size(); ++i) {
            const auto& key = inputs[i].key;
            const auto colon = key.find(':');
            if (colon == std::string::npos) {
                throw std::invalid_argument("waverec detail key must have format '<level>:<subkey>'");
            }
            const std::size_t lv = static_cast<std::size_t>(std::stoul(key.substr(0, colon)));
            if (lv >= decomp.details.size()) decomp.details.resize(lv + 1);
            auto vals = view_as_const<T>(inputs[i].view);
            decomp.details[lv].push_back({
                key.substr(colon + 1),
                inputs[i].view.shape,
                std::vector<T>(vals.data(), vals.data() + vals.size())
            });
        }
        std::vector<std::size_t> out_shape;
        auto out = slimcv::waverec_nd<T>(decomp, axes, kind, mode, out_shape);
        return WasmArray::from_vector(out, out_shape);
    };

    if (all_f32) return run_rec.template operator()<float>();
    return run_rec.template operator()<double>();
}

WaveletBandsWasm fft_swt(
    std::uintptr_t ptr,
    int dtype_code,
    const std::vector<double>& shape_js,
    const std::string& wavelet,
    int level,
    int start_level,
    const std::vector<int>& axes_in) {
    const auto v = WasmInputView::from_wasm_heap(ptr, dtype_code, shape_js);
    if (v.dtype == WasmDType::Complex64 || v.dtype == WasmDType::Complex128) {
        throw std::invalid_argument("swt expects a real array");
    }
    const auto kind = slimcv::parse_wavelet(wavelet);
    const auto axes = parse_axes(axes_in, v.shape.size());

    auto pack_swt = [&]<class T>(std::vector<std::vector<slimcv::WaveletSubband<T>>> levels) {
        WaveletBandsWasm res;
        for (std::size_t lv = 0; lv < levels.size(); ++lv) {
            for (auto& sb : levels[lv]) {
                res.keys.push_back(std::to_string(lv) + ":" + sb.key);
                res.arrays.push_back(WasmArray::from_vector(sb.data, sb.shape));
            }
        }
        return res;
    };

    if (v.dtype == WasmDType::Float32) {
        return pack_swt(slimcv::swt_nd<float>(v.as_typed<float>(), v.shape, axes, kind, level, start_level));
    }
    const auto f64 = view_as_const<double>(v);
    return pack_swt(slimcv::swt_nd<double>(f64.data(), v.shape, axes, kind, level, start_level));
}

}  // namespace slimcv::wasm::wavelets_ext

EMSCRIPTEN_BINDINGS(slimcv_wavelets_ext) {
    using namespace emscripten;
    using namespace slimcv::wasm::wavelets_ext;

    value_object<WaveletBandsWasm>("fft_WaveletBands")
        .field("keys", &WaveletBandsWasm::keys)
        .field("arrays", &WaveletBandsWasm::arrays);

    function("fft_dwt", &fft_dwt);
    function("fft_idwt", &fft_idwt);
    function("fft_wavedec", &fft_wavedec);
    function("fft_waverec", &fft_waverec);
    function("fft_swt", &fft_swt);
}
