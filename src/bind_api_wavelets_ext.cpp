#include "bind_api_common.hpp"
#include "slimcv/wavelets.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace nb = nanobind;
namespace b = slimcv::bindings;
using namespace nb::literals;

namespace {

std::vector<std::size_t> parse_shape(const b::array& arr) {
    std::vector<std::size_t> shape(static_cast<std::size_t>(arr.ndim()));
    for (Py_ssize_t i = 0; i < arr.ndim(); ++i) {
        shape[static_cast<std::size_t>(i)] = static_cast<std::size_t>(arr.shape(i));
    }
    return shape;
}

std::vector<std::size_t> parse_axes(nb::handle axes_obj, std::size_t ndim) {
    if (axes_obj.is_none()) {
        std::vector<std::size_t> out(ndim);
        std::iota(out.begin(), out.end(), std::size_t{0});
        return out;
    }
    std::vector<std::size_t> out;
    if (PyLong_Check(axes_obj.ptr())) {
        Py_ssize_t ax = nb::cast<Py_ssize_t>(axes_obj);
        if (ax < 0) ax += static_cast<Py_ssize_t>(ndim);
        if (ax < 0 || ax >= static_cast<Py_ssize_t>(ndim)) throw nb::value_error("axis out of bounds");
        out.push_back(static_cast<std::size_t>(ax));
        return out;
    }
    std::vector<bool> seen(ndim, false);
    for (nb::handle item : nb::iter(axes_obj)) {
        Py_ssize_t ax = nb::cast<Py_ssize_t>(item);
        if (ax < 0) ax += static_cast<Py_ssize_t>(ndim);
        if (ax < 0 || ax >= static_cast<Py_ssize_t>(ndim)) throw nb::value_error("axis out of bounds");
        const auto uax = static_cast<std::size_t>(ax);
        if (seen[uax]) throw nb::value_error("axes must be unique");
        seen[uax] = true;
        out.push_back(uax);
    }
    if (out.empty()) throw nb::value_error("axes must be nonempty");
    return out;
}

slimcv::WaveletKind parse_wavelet_py(const std::string& wavelet) {
    try {
        return slimcv::parse_wavelet(wavelet);
    } catch (const std::invalid_argument& e) {
        throw nb::value_error(e.what());
    }
}

slimcv::WaveletMode parse_mode_py(const std::string& mode) {
    try {
        return slimcv::parse_wavelet_mode(mode);
    } catch (const std::invalid_argument& e) {
        throw nb::value_error(e.what());
    }
}

template <class T>
nb::object to_py_array(const std::vector<T>& data, const std::vector<std::size_t>& shape) {
    std::vector<Py_ssize_t> py_shape(shape.begin(), shape.end());
    auto out = b::alloc_c_array<T>(py_shape);
    if (!data.empty()) {
        std::copy(data.begin(), data.end(), out.mutable_data());
    }
    return out;
}

template <class T>
nb::object format_subbands_py(const std::vector<slimcv::WaveletSubband<T>>& bands, std::size_t num_axes) {
    if (num_axes == 1) {
        return nb::make_tuple(
            to_py_array(bands[0].data, bands[0].shape),
            to_py_array(bands[1].data, bands[1].shape));
    }
    if (num_axes == 2) {
        // bands order: 0="aa", 1="ad", 2="da", 3="dd"
        // PyWavelets dwt2 order: (cA, (cH, cV, cD)) = (aa, (da, ad, dd))
        auto cA = to_py_array(bands[0].data, bands[0].shape);
        auto cH = to_py_array(bands[2].data, bands[2].shape);
        auto cV = to_py_array(bands[1].data, bands[1].shape);
        auto cD = to_py_array(bands[3].data, bands[3].shape);
        return nb::make_tuple(cA, nb::make_tuple(cH, cV, cD));
    }
    nb::dict d;
    for (const auto& sb : bands) {
        d[nb::str(sb.key.c_str(), sb.key.size())] = to_py_array(sb.data, sb.shape);
    }
    return d;
}

template <class T>
nb::object format_details_py(const std::vector<slimcv::WaveletSubband<T>>& dets, std::size_t num_axes) {
    if (num_axes == 1) {
        return to_py_array(dets[0].data, dets[0].shape);
    }
    if (num_axes == 2) {
        // dets order: 0="ad", 1="da", 2="dd"
        // PyWavelets wavedec2 detail tuple: (cH, cV, cD) = (da, ad, dd)
        auto cH = to_py_array(dets[1].data, dets[1].shape);
        auto cV = to_py_array(dets[0].data, dets[0].shape);
        auto cD = to_py_array(dets[2].data, dets[2].shape);
        return nb::make_tuple(cH, cV, cD);
    }
    nb::dict d;
    for (const auto& sb : dets) {
        d[nb::str(sb.key.c_str(), sb.key.size())] = to_py_array(sb.data, sb.shape);
    }
    return d;
}

bool is_f32_dtype(const b::array& arr) {
    return arr.dtype().kind() == 'f' && arr.itemsize() <= 4;
}

bool is_i16_dtype(const b::array& arr) {
    return arr.dtype().num() == NPY_INT16;
}

bool is_i32_dtype(const b::array& arr) {
    return arr.dtype().num() == NPY_INT32;
}

struct ParsedSubbandEntry {
    std::string key;
    nb::object obj;  // None or array-like
};

std::vector<ParsedSubbandEntry> extract_idwt_entries(nb::handle coeffs) {
    std::vector<ParsedSubbandEntry> entries;
    if (PyDict_Check(coeffs.ptr())) {
        auto d = nb::borrow<nb::dict>(coeffs);
        for (auto [k, v] : d) {
            entries.push_back({nb::cast<std::string>(k), nb::borrow<nb::object>(v)});
        }
        return entries;
    }
    auto seq = b::snapshot_sequence_tuple(coeffs, "coeffs must be a tuple or dict of subbands");
    if (seq.size() != 2) {
        throw nb::value_error("coeffs tuple must have length 2: (cA, cD) or (cA, (cH, cV, cD))");
    }
    if (!seq[1].is_none() && !PyArray_Check(seq[1].ptr()) &&
        (PyTuple_Check(seq[1].ptr()) || PyList_Check(seq[1].ptr()))) {
        auto det = b::snapshot_sequence_tuple(seq[1], "2D detail coeffs must be (cH, cV, cD)");
        if (det.size() != 3) {
            throw nb::value_error("2D detail coeffs must have length 3: (cH, cV, cD)");
        }
        entries.push_back({"aa", seq[0]});
        entries.push_back({"da", det[0]});
        entries.push_back({"ad", det[1]});
        entries.push_back({"dd", det[2]});
        return entries;
    }
    entries.push_back({"a", seq[0]});
    entries.push_back({"d", seq[1]});
    return entries;
}

enum class IdwtDType { i16, i32, f32, f64 };

IdwtDType choose_idwt_dtype(const std::vector<b::array>& arrays, slimcv::WaveletKind kind) {
    bool all_i16 = true;
    bool all_i16_or_i32 = true;
    bool all_f32 = true;
    for (const auto& a : arrays) {
        if (a.dtype().kind() == 'c') throw nb::type_error("wavelets expect real arrays");
        if (!is_i16_dtype(a)) all_i16 = false;
        if (!is_i16_dtype(a) && !is_i32_dtype(a)) all_i16_or_i32 = false;
        if (!is_f32_dtype(a)) all_f32 = false;
    }
    if (slimcv::wavelet_supports_integer(kind)) {
        if (all_i16) return IdwtDType::i16;
        if (all_i16_or_i32) return IdwtDType::i32;
    }
    return all_f32 ? IdwtDType::f32 : IdwtDType::f64;
}

template <class T>
std::vector<slimcv::WaveletSubband<T>> materialize_subbands(
    const std::vector<ParsedSubbandEntry>& entries,
    const std::vector<std::size_t>& ref_shape,
    const std::vector<std::size_t>& axes) {
    // Infer exact per-axis 'a' and 'd' lengths from any present subbands so partial-None
    // lifting subbands on odd-sized tensors reconstruct with the exact target shape.
    std::vector<std::size_t> dim_a = ref_shape;
    std::vector<std::size_t> dim_d = ref_shape;
    std::vector<bool> has_a(ref_shape.size(), false);
    std::vector<bool> has_d(ref_shape.size(), false);

    std::vector<slimcv::WaveletSubband<T>> out(entries.size());
    for (std::size_t idx = 0; idx < entries.size(); ++idx) {
        const auto& e = entries[idx];
        out[idx].key = e.key;
        if (!e.obj.is_none()) {
            auto arr = b::as_c_array<T>(e.obj);
            out[idx].shape = parse_shape(arr);
            out[idx].data.assign(arr.data(), arr.data() + arr.size());
            for (std::size_t i = 0; i < axes.size(); ++i) {
                const std::size_t ax = axes[i];
                if (e.key[i] == 'a') {
                    dim_a[ax] = out[idx].shape[ax];
                    has_a[ax] = true;
                } else {
                    dim_d[ax] = out[idx].shape[ax];
                    has_d[ax] = true;
                }
            }
        }
    }
    for (std::size_t idx = 0; idx < entries.size(); ++idx) {
        if (entries[idx].obj.is_none()) {
            out[idx].shape = ref_shape;
            for (std::size_t i = 0; i < axes.size(); ++i) {
                const std::size_t ax = axes[i];
                if (entries[idx].key[i] == 'a') {
                    out[idx].shape[ax] = has_a[ax] ? dim_a[ax] : dim_d[ax];
                } else {
                    out[idx].shape[ax] = has_d[ax] ? dim_d[ax] : dim_a[ax];
                }
            }
            std::size_t numel = 1;
            for (std::size_t d : out[idx].shape) numel *= d;
            out[idx].data.assign(numel, T(0));
        }
    }
    return out;
}

nb::object dwt_py(nb::object x, const std::string& wavelet, const std::string& mode_str, nb::object axes_obj) {
    auto arr = b::as_array(x, 1);
    if (arr.dtype().kind() == 'c') throw nb::type_error("dwt expects a real array");
    const auto kind = parse_wavelet_py(wavelet);
    const auto mode = parse_mode_py(mode_str);
    const auto axes = parse_axes(axes_obj, static_cast<std::size_t>(arr.ndim()));

    if (slimcv::wavelet_supports_integer(kind) && is_i16_dtype(arr)) {
        auto typed = b::as_c_array<std::int16_t>(arr);
        const auto shape = parse_shape(typed);
        const auto* ptr = typed.data();
        std::vector<slimcv::WaveletSubband<std::int32_t>> bands;
        {
            b::optional_gil_release release(typed.size() >= 4096);
            bands = slimcv::dwt_nd_cdf53_i16(ptr, shape, axes, kind, mode);
        }
        return format_subbands_py(bands, axes.size());
    }
    if (slimcv::wavelet_supports_integer(kind) && is_i32_dtype(arr)) {
        auto typed = b::as_c_array<std::int32_t>(arr);
        const auto shape = parse_shape(typed);
        const auto* ptr = typed.data();
        std::vector<slimcv::WaveletSubband<std::int32_t>> bands;
        {
            b::optional_gil_release release(typed.size() >= 4096);
            bands = slimcv::dwt_nd_cdf53_i32(ptr, shape, axes, kind, mode);
        }
        return format_subbands_py(bands, axes.size());
    }
    if (is_f32_dtype(arr)) {
        auto typed = b::as_c_array<float>(arr);
        const auto shape = parse_shape(typed);
        const auto* ptr = typed.data();
        std::vector<slimcv::WaveletSubband<float>> bands;
        {
            b::optional_gil_release release(typed.size() >= 4096);
            bands = slimcv::dwt_nd<float>(ptr, shape, axes, kind, mode);
        }
        return format_subbands_py(bands, axes.size());
    }
    auto typed = b::as_c_array<double>(arr);
    const auto shape = parse_shape(typed);
    const auto* ptr = typed.data();
    std::vector<slimcv::WaveletSubband<double>> bands;
    {
        b::optional_gil_release release(typed.size() >= 4096);
        bands = slimcv::dwt_nd<double>(ptr, shape, axes, kind, mode);
    }
    return format_subbands_py(bands, axes.size());
}

nb::object idwt_py(nb::object coeffs, const std::string& wavelet, const std::string& mode_str, nb::object axes_obj) {
    const auto kind = parse_wavelet_py(wavelet);
    const auto mode = parse_mode_py(mode_str);
    auto entries = extract_idwt_entries(coeffs);

    std::vector<b::array> present;
    std::size_t ref_ndim = 0;
    std::vector<std::size_t> ref_shape;
    for (const auto& e : entries) {
        if (!e.obj.is_none()) {
            auto arr = b::as_array(e.obj, 1);
            if (present.empty()) {
                ref_ndim = static_cast<std::size_t>(arr.ndim());
                ref_shape = parse_shape(arr);
            }
            present.push_back(std::move(arr));
        }
    }
    if (present.empty()) throw nb::value_error("idwt requires at least one non-None subband");

    const auto axes = parse_axes(axes_obj, ref_ndim);
    if (entries.front().key.size() != axes.size()) {
        throw nb::value_error("idwt subband dimensionality does not match axes length");
    }

    const auto dt = choose_idwt_dtype(present, kind);
    std::vector<std::size_t> out_shape;
    if (dt == IdwtDType::i16) {
        auto bands = materialize_subbands<std::int32_t>(entries, ref_shape, axes);
        std::vector<std::int16_t> out;
        {
            b::optional_gil_release release(bands[0].data.size() >= 4096);
            out = slimcv::idwt_nd_cdf53_i16(bands, axes, kind, mode, out_shape);
        }
        return to_py_array(out, out_shape);
    }
    if (dt == IdwtDType::i32) {
        auto bands = materialize_subbands<std::int32_t>(entries, ref_shape, axes);
        std::vector<std::int32_t> out;
        {
            b::optional_gil_release release(bands[0].data.size() >= 4096);
            out = slimcv::idwt_nd_cdf53_i32(bands, axes, kind, mode, out_shape);
        }
        return to_py_array(out, out_shape);
    }
    if (dt == IdwtDType::f32) {
        auto bands = materialize_subbands<float>(entries, ref_shape, axes);
        std::vector<float> out;
        {
            b::optional_gil_release release(bands[0].data.size() >= 4096);
            out = slimcv::idwt_nd<float>(bands, axes, kind, mode, out_shape);
        }
        return to_py_array(out, out_shape);
    }
    auto bands = materialize_subbands<double>(entries, ref_shape, axes);
    std::vector<double> out;
    {
        b::optional_gil_release release(bands[0].data.size() >= 4096);
        out = slimcv::idwt_nd<double>(bands, axes, kind, mode, out_shape);
    }
    return to_py_array(out, out_shape);
}

nb::object wavedec_py(nb::object x, const std::string& wavelet, nb::object level_obj,
                      const std::string& mode_str, nb::object axes_obj) {
    auto arr = b::as_array(x, 1);
    if (arr.dtype().kind() == 'c') throw nb::type_error("wavedec expects a real array");
    const auto kind = parse_wavelet_py(wavelet);
    const auto mode = parse_mode_py(mode_str);
    const auto axes = parse_axes(axes_obj, static_cast<std::size_t>(arr.ndim()));
    int level = -1;
    if (!level_obj.is_none()) {
        level = nb::cast<int>(level_obj);
        if (level < 0) throw nb::value_error("wavedec level must be >= 0");
    }

    if (slimcv::wavelet_supports_integer(kind) && (is_i16_dtype(arr) || is_i32_dtype(arr))) {
        const auto shape = parse_shape(arr);
        const std::size_t n_levels = (level < 0)
            ? slimcv::dwt_max_level(shape, axes, kind)
            : static_cast<std::size_t>(level);
        std::vector<std::size_t> cur_shape = shape;
        std::vector<std::int32_t> cur_data;
        std::vector<std::vector<slimcv::WaveletSubband<std::int32_t>>> fine_to_coarse;
        if (is_i16_dtype(arr)) {
            auto typed = b::as_c_array<std::int16_t>(arr);
            if (n_levels == 0) {
                nb::list result;
                result.append(typed);
                return result;
            }
            auto bands = slimcv::dwt_nd_cdf53_i16(typed.data(), cur_shape, axes, kind, mode);
            cur_shape = std::move(bands[0].shape);
            cur_data = std::move(bands[0].data);
            fine_to_coarse.emplace_back(bands.begin() + 1, bands.end());
            for (std::size_t lv = 1; lv < n_levels; ++lv) {
                auto next_bands = slimcv::dwt_nd_cdf53_i32(cur_data.data(), cur_shape, axes, kind, mode);
                cur_shape = std::move(next_bands[0].shape);
                cur_data = std::move(next_bands[0].data);
                fine_to_coarse.emplace_back(next_bands.begin() + 1, next_bands.end());
            }
        } else {
            auto typed = b::as_c_array<std::int32_t>(arr);
            cur_data.assign(typed.data(), typed.data() + typed.size());
            for (std::size_t lv = 0; lv < n_levels; ++lv) {
                auto next_bands = slimcv::dwt_nd_cdf53_i32(cur_data.data(), cur_shape, axes, kind, mode);
                cur_shape = std::move(next_bands[0].shape);
                cur_data = std::move(next_bands[0].data);
                fine_to_coarse.emplace_back(next_bands.begin() + 1, next_bands.end());
            }
        }
        nb::list result;
        result.append(to_py_array(cur_data, cur_shape));
        for (auto it = fine_to_coarse.rbegin(); it != fine_to_coarse.rend(); ++it) {
            result.append(format_details_py(*it, axes.size()));
        }
        return result;
    }

    auto run_typed = [&]<class T>() -> nb::object {
        auto typed = b::as_c_array<T>(arr);
        const auto shape = parse_shape(typed);
        const auto* ptr = typed.data();
        slimcv::WaveletDecomposition<T> decomp;
        {
            b::optional_gil_release release(typed.size() >= 4096);
            decomp = slimcv::wavedec_nd<T>(ptr, shape, axes, kind, level, mode);
        }
        nb::list result;
        result.append(to_py_array(decomp.approx, decomp.approx_shape));
        for (const auto& dets : decomp.details) {
            result.append(format_details_py(dets, axes.size()));
        }
        return result;
    };
    return is_f32_dtype(arr) ? run_typed.template operator()<float>()
                             : run_typed.template operator()<double>();
}

nb::object waverec_py(nb::object coeffs_obj, const std::string& wavelet,
                      const std::string& mode_str, nb::object axes_obj) {
    const auto kind = parse_wavelet_py(wavelet);
    const auto mode = parse_mode_py(mode_str);
    auto seq = b::snapshot_sequence_tuple(coeffs_obj, "coeffs must be a sequence [cAn, ...]");
    if (seq.empty()) throw nb::value_error("coeffs must not be empty");

    auto approx_arr = b::as_array(seq[0], 1);
    const auto approx_ndim = static_cast<std::size_t>(approx_arr.ndim());
    const auto axes = parse_axes(axes_obj, approx_ndim);
    const auto approx_shape = parse_shape(approx_arr);

    std::vector<b::array> all_arrays;
    all_arrays.push_back(approx_arr);
    std::vector<std::vector<ParsedSubbandEntry>> detail_entries(seq.size() - 1);
    for (std::size_t lv = 1; lv < seq.size(); ++lv) {
        auto& lv_entries = detail_entries[lv - 1];
        nb::handle item = seq[lv];
        if (axes.size() == 1) {
            lv_entries.push_back({"d", nb::borrow<nb::object>(item)});
            if (!item.is_none()) all_arrays.push_back(b::as_array(item, 1));
        } else if (PyDict_Check(item.ptr())) {
            for (auto [k, v] : nb::borrow<nb::dict>(item)) {
                lv_entries.push_back({nb::cast<std::string>(k), nb::borrow<nb::object>(v)});
                if (!v.is_none()) all_arrays.push_back(b::as_array(v, 1));
            }
        } else if (axes.size() == 2) {
            auto det = b::snapshot_sequence_tuple(item, "2D detail coeffs must be (cH, cV, cD)");
            if (det.size() != 3) throw nb::value_error("2D detail coeffs must have length 3");
            lv_entries.push_back({"ad", det[1]});
            lv_entries.push_back({"da", det[0]});
            lv_entries.push_back({"dd", det[2]});
            for (const auto& d : det) {
                if (!d.is_none()) all_arrays.push_back(b::as_array(d, 1));
            }
        } else {
            throw nb::value_error("ND detail coeffs must be dicts");
        }
    }

    const auto dt = choose_idwt_dtype(all_arrays, kind);
    if (dt == IdwtDType::i16 || dt == IdwtDType::i32) {
        auto cur_arr = b::as_c_array<std::int32_t>(approx_arr);
        std::vector<std::size_t> cur_shape = parse_shape(cur_arr);
        std::vector<std::int32_t> cur_data(cur_arr.data(), cur_arr.data() + cur_arr.size());
        const std::string approx_key(axes.size(), 'a');
        for (std::size_t lv = 0; lv < detail_entries.size(); ++lv) {
            auto dets = materialize_subbands<std::int32_t>(detail_entries[lv], cur_shape, axes);
            std::vector<slimcv::WaveletSubband<std::int32_t>> level_bands;
            level_bands.reserve(dets.size() + 1);
            level_bands.push_back({approx_key, cur_shape, std::move(cur_data)});
            for (auto& sb : dets) level_bands.push_back(std::move(sb));
            if (dt == IdwtDType::i16 && lv + 1 == detail_entries.size()) {
                auto out16 = slimcv::idwt_nd_cdf53_i16(level_bands, axes, kind, mode, cur_shape);
                return to_py_array(out16, cur_shape);
            }
            cur_data = slimcv::idwt_nd_cdf53_i32(level_bands, axes, kind, mode, cur_shape);
        }
        if (dt == IdwtDType::i16) {
            std::vector<std::int16_t> out16(cur_data.size());
            for (std::size_t i = 0; i < cur_data.size(); ++i) out16[i] = static_cast<std::int16_t>(cur_data[i]);
            return to_py_array(out16, cur_shape);
        }
        return to_py_array(cur_data, cur_shape);
    }

    auto run_typed = [&]<class T>() -> nb::object {
        auto typed_approx = b::as_c_array<T>(approx_arr);
        slimcv::WaveletDecomposition<T> decomp;
        decomp.approx_shape = approx_shape;
        decomp.approx.assign(typed_approx.data(), typed_approx.data() + typed_approx.size());
        decomp.details.reserve(detail_entries.size());
        for (const auto& lv_entries : detail_entries) {
            decomp.details.push_back(materialize_subbands<T>(lv_entries, approx_shape, axes));
        }
        std::vector<std::size_t> out_shape;
        std::vector<T> out;
        {
            b::optional_gil_release release(decomp.approx.size() >= 4096);
            out = slimcv::waverec_nd<T>(decomp, axes, kind, mode, out_shape);
        }
        return to_py_array(out, out_shape);
    };
    return (dt == IdwtDType::f32) ? run_typed.template operator()<float>()
                                  : run_typed.template operator()<double>();
}

nb::object swt_py(nb::object x, const std::string& wavelet, int level, int start_level, nb::object axes_obj) {
    auto arr = b::as_array(x, 1);
    if (arr.dtype().kind() == 'c') throw nb::type_error("swt expects a real array");
    const auto kind = parse_wavelet_py(wavelet);
    const auto axes = parse_axes(axes_obj, static_cast<std::size_t>(arr.ndim()));
    if (axes.size() > 2) throw nb::value_error("swt supports 1D and 2D transforms");
    if (level < 1) throw nb::value_error("swt level must be >= 1");
    if (start_level < 0) throw nb::value_error("swt start_level must be >= 0");

    auto run_typed = [&]<class T>() -> nb::object {
        auto typed = b::as_c_array<T>(arr);
        const auto shape = parse_shape(typed);
        const auto* ptr = typed.data();
        std::vector<std::vector<slimcv::WaveletSubband<T>>> levels;
        {
            b::optional_gil_release release(typed.size() * static_cast<std::size_t>(level) >= 4096);
            levels = slimcv::swt_nd<T>(ptr, shape, axes, kind, level, start_level);
        }
        nb::list result;
        for (const auto& lv_bands : levels) {
            result.append(format_subbands_py(lv_bands, axes.size()));
        }
        return result;
    };
    return is_f32_dtype(arr) ? run_typed.template operator()<float>()
                             : run_typed.template operator()<double>();
}

}  // namespace

void bind_wavelets_fft(nanobind::module_& sub, nanobind::list& names) {
    sub.def("dwt", &dwt_py,
            "x"_a, "wavelet"_a = "haar", "mode"_a = "symmetric", "axes"_a = nb::none());
    names.append("dwt");

    sub.def("idwt", &idwt_py,
            "coeffs"_a, "wavelet"_a = "haar", "mode"_a = "symmetric", "axes"_a = nb::none());
    names.append("idwt");

    sub.def("wavedec", &wavedec_py,
            "x"_a, "wavelet"_a = "haar", "level"_a = nb::none(), "mode"_a = "symmetric", "axes"_a = nb::none());
    names.append("wavedec");

    sub.def("waverec", &waverec_py,
            "coeffs"_a, "wavelet"_a = "haar", "mode"_a = "symmetric", "axes"_a = nb::none());
    names.append("waverec");

    sub.def("swt", &swt_py,
            "x"_a, "wavelet"_a = "haar", "level"_a = 1, "start_level"_a = 0, "axes"_a = nb::none());
    names.append("swt");
}
