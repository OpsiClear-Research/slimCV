#include "bind_api_common.hpp"
#include "bind_pixel_type.hpp"

#include "slimcv/color_isp.hpp"
#include "slimcv/convert.hpp"

#include <nanobind/stl/string.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace nb = nanobind;
namespace b = slimcv::bindings;
using namespace nb::literals;

void bind_color_isp(nanobind::module_& sub, nanobind::list& names);

namespace {

using Shape = std::vector<Py_ssize_t>;

Shape dimensions(const b::array& a) {
    return {a.shape(), a.shape() + a.ndim()};
}

std::string to_lower_ascii(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char ch : s) {
        out.push_back(static_cast<char>(std::tolower(ch)));
    }
    return out;
}

b::array checked_array(nb::handle obj) {
    auto a = b::as_array(obj);
    b::check_array_storage_with_buffers(a);
    return a;
}

b::array native_contiguous(nb::handle obj) {
    auto a = checked_array(obj);
    if (b::has_object(a.dtype()) || a.dtype().kind() == 'c') {
        throw nb::type_error("expected a real-valued numeric array");
    }
    if (!b::is_native_byteorder(a.dtype())) {
        a = nb::cast<b::array>(a.attr("astype")(a.dtype().attr("newbyteorder")("=")));
    }
    return b::prepare_aligned_c_array(a, true, "unable to prepare contiguous array");
}

b::array normalize_to_unit_float(nb::handle obj, bool& is_f32) {
    auto a = native_contiguous(obj);
    const int tnum = a.dtype().num();
    if (tnum == NPY_FLOAT) {
        is_f32 = true;
        return a;
    }
    if (tnum == NPY_HALF) {
        is_f32 = true;
        return b::as_c_array<float>(a);
    }
    is_f32 = false;
    if (tnum == NPY_DOUBLE) {
        return a;
    }
    const auto shape = dimensions(a);
    auto out = b::alloc_c_array<double>(shape);
    const std::size_t n = static_cast<std::size_t>(a.size());
    if (n > 0) {
        const auto pt = b::pixel_type(a.dtype());
        const void* src = a.data();
        double* dst = out.mutable_data();
        b::optional_gil_release release(n >= 4096);
        slimcv::convert_into(src, dst, n, pt, slimcv::PixelType::float64);
    }
    return out;
}

b::array to_float_preserving_f32(nb::handle obj, bool& is_f32) {
    auto a = native_contiguous(obj);
    const int tnum = a.dtype().num();
    if (tnum == NPY_FLOAT) {
        is_f32 = true;
        return a;
    }
    if (tnum == NPY_HALF) {
        is_f32 = true;
        return b::as_c_array<float>(a);
    }
    is_f32 = false;
    if (tnum == NPY_DOUBLE) {
        return a;
    }
    return b::as_c_array<double>(a);
}

slimcv::BayerPattern parse_bayer_pattern(const std::string& pattern) {
    const std::string p = to_lower_ascii(pattern);
    if (p == "rggb") return slimcv::BayerPattern::rggb;
    if (p == "bggr") return slimcv::BayerPattern::bggr;
    if (p == "grbg") return slimcv::BayerPattern::grbg;
    if (p == "gbrg") return slimcv::BayerPattern::gbrg;
    throw nb::value_error(("unsupported Bayer pattern: '" + pattern + "'").c_str());
}

slimcv::DemosaicMethod parse_demosaic_method(const std::string& method) {
    const std::string m = to_lower_ascii(method);
    if (m == "malvar") return slimcv::DemosaicMethod::malvar;
    if (m == "ahd") return slimcv::DemosaicMethod::ahd;
    if (m == "rcd") return slimcv::DemosaicMethod::rcd;
    throw nb::value_error(("unsupported demosaic method: '" + method + "'").c_str());
}

slimcv::WhiteBalanceMethod parse_wb_method(const std::string& method) {
    const std::string m = to_lower_ascii(method);
    if (m == "gray_world") return slimcv::WhiteBalanceMethod::gray_world;
    if (m == "shades_of_gray") return slimcv::WhiteBalanceMethod::shades_of_gray;
    throw nb::value_error(("unsupported white_balance method: '" + method + "'").c_str());
}

void require_trailing_rgb(const b::array& arr, const char* name) {
    if (arr.ndim() < 1 || arr.shape(arr.ndim() - 1) != 3) {
        throw nb::value_error((std::string(name) + " must have trailing axis of size 3").c_str());
    }
}

template <typename Fn32, typename Fn64>
nb::object run_triple_transform(
    nb::handle obj,
    bool unit_normalize_int,
    const char* name,
    Fn32 fn32,
    Fn64 fn64) {
    bool is_f32 = false;
    b::array arr = unit_normalize_int
        ? normalize_to_unit_float(obj, is_f32)
        : to_float_preserving_f32(obj, is_f32);
    require_trailing_rgb(arr, name);

    const Shape shape = dimensions(arr);
    const std::size_t count = static_cast<std::size_t>(arr.size()) / 3;

    if (is_f32) {
        auto out = b::alloc_c_array<float>(shape);
        const float* sp = static_cast<const float*>(arr.data());
        float* dp = out.mutable_data();
        bool ok = true;
        {
            b::optional_gil_release release(count >= 4096);
            ok = fn32(sp, dp, count);
        }
        if (!ok) {
            throw nb::value_error((std::string(name) + " failed").c_str());
        }
        return out;
    }

    auto out = b::alloc_c_array<double>(shape);
    const double* sp = static_cast<const double*>(arr.data());
    double* dp = out.mutable_data();
    bool ok = true;
    {
        b::optional_gil_release release(count >= 4096);
        ok = fn64(sp, dp, count);
    }
    if (!ok) {
        throw nb::value_error((std::string(name) + " failed").c_str());
    }
    return out;
}

std::vector<double> parse_sigmas(nb::handle sigmas_obj) {
    if (PyArray_Check(sigmas_obj.ptr())) {
        auto arr = b::as_c_array<double>(sigmas_obj);
        if (arr.ndim() != 1) {
            throw nb::value_error("sigmas must be a 1D sequence of positive numbers");
        }
        std::vector<double> out(static_cast<std::size_t>(arr.size()));
        std::memcpy(out.data(), arr.data(), out.size() * sizeof(double));
        if (out.empty()) {
            throw nb::value_error("sigmas must be non-empty");
        }
        for (double s : out) {
            if (!std::isfinite(s) || s <= 0.0) {
                throw nb::value_error("sigmas entries must be finite and > 0");
            }
        }
        return out;
    }
    auto seq = b::snapshot_sequence_tuple(sigmas_obj, "sigmas must be a sequence of positive numbers");
    if (seq.empty()) {
        throw nb::value_error("sigmas must be non-empty");
    }
    std::vector<double> out;
    out.reserve(seq.size());
    for (nb::handle item : seq) {
        double v = 0.0;
        if (!nb::try_cast(item, v) || !std::isfinite(v) || v <= 0.0) {
            throw nb::value_error("sigmas entries must be finite numbers > 0");
        }
        out.push_back(v);
    }
    return out;
}

nb::object demosaic_bayer_py(nb::handle bayer_obj, const std::string& pattern_str, const std::string& method_str) {
    const auto pattern = parse_bayer_pattern(pattern_str);
    const auto method = parse_demosaic_method(method_str);

    auto arr = native_contiguous(bayer_obj);
    if (arr.ndim() != 2) {
        throw nb::value_error("demosaic_bayer requires a 2D (H, W) Bayer CFA array");
    }

    const std::size_t h = static_cast<std::size_t>(arr.shape(0));
    const std::size_t w = static_cast<std::size_t>(arr.shape(1));
    const Shape out_shape{arr.shape(0), arr.shape(1), 3};
    const int tnum = arr.dtype().num();

    bool ok = true;
    if (tnum == NPY_UINT8) {
        auto out = b::alloc_c_array<std::uint8_t>(out_shape);
        const auto* sp = static_cast<const std::uint8_t*>(arr.data());
        auto* dp = out.mutable_data();
        {
            b::optional_gil_release release(h * w >= 4096);
            ok = slimcv::demosaic_bayer_into(sp, dp, h, w, pattern, method);
        }
        if (!ok) throw nb::value_error("demosaic_bayer failed");
        return out;
    }
    if (tnum == NPY_UINT16) {
        auto out = b::alloc_c_array<std::uint16_t>(out_shape);
        const auto* sp = static_cast<const std::uint16_t*>(arr.data());
        auto* dp = out.mutable_data();
        {
            b::optional_gil_release release(h * w >= 4096);
            ok = slimcv::demosaic_bayer_into(sp, dp, h, w, pattern, method);
        }
        if (!ok) throw nb::value_error("demosaic_bayer failed");
        return out;
    }
    if (tnum == NPY_FLOAT) {
        auto out = b::alloc_c_array<float>(out_shape);
        const auto* sp = static_cast<const float*>(arr.data());
        auto* dp = out.mutable_data();
        {
            b::optional_gil_release release(h * w >= 4096);
            ok = slimcv::demosaic_bayer_into(sp, dp, h, w, pattern, method);
        }
        if (!ok) throw nb::value_error("demosaic_bayer failed");
        return out;
    }
    if (tnum == NPY_DOUBLE) {
        auto out = b::alloc_c_array<double>(out_shape);
        const auto* sp = static_cast<const double*>(arr.data());
        auto* dp = out.mutable_data();
        {
            b::optional_gil_release release(h * w >= 4096);
            ok = slimcv::demosaic_bayer_into(sp, dp, h, w, pattern, method);
        }
        if (!ok) throw nb::value_error("demosaic_bayer failed");
        return out;
    }
    throw nb::type_error("demosaic_bayer supports uint8, uint16, float32, and float64 arrays");
}

nb::object rgb2oklab_py(nb::handle rgb_obj) {
    return run_triple_transform(
        rgb_obj, true, "rgb2oklab",
        [](const float* in, float* out, std::size_t n) { return slimcv::rgb2oklab_into(in, out, n); },
        [](const double* in, double* out, std::size_t n) { return slimcv::rgb2oklab_into(in, out, n); });
}

nb::object oklab2rgb_py(nb::handle oklab_obj) {
    return run_triple_transform(
        oklab_obj, false, "oklab2rgb",
        [](const float* in, float* out, std::size_t n) { return slimcv::oklab2rgb_into(in, out, n); },
        [](const double* in, double* out, std::size_t n) { return slimcv::oklab2rgb_into(in, out, n); });
}

nb::object rgb2oklch_py(nb::handle rgb_obj) {
    return run_triple_transform(
        rgb_obj, true, "rgb2oklch",
        [](const float* in, float* out, std::size_t n) { return slimcv::rgb2oklch_into(in, out, n); },
        [](const double* in, double* out, std::size_t n) { return slimcv::rgb2oklch_into(in, out, n); });
}

nb::object oklch2rgb_py(nb::handle oklch_obj) {
    return run_triple_transform(
        oklch_obj, false, "oklch2rgb",
        [](const float* in, float* out, std::size_t n) { return slimcv::oklch2rgb_into(in, out, n); },
        [](const double* in, double* out, std::size_t n) { return slimcv::oklch2rgb_into(in, out, n); });
}

nb::object rgb2ictcp_py(nb::handle rgb_obj, double peak_nits) {
    if (!std::isfinite(peak_nits) || peak_nits <= 0.0) {
        throw nb::value_error("peak_nits must be finite and > 0");
    }
    return run_triple_transform(
        rgb_obj, true, "rgb2ictcp",
        [peak_nits](const float* in, float* out, std::size_t n) {
            return slimcv::rgb2ictcp_into(in, out, n, peak_nits);
        },
        [peak_nits](const double* in, double* out, std::size_t n) {
            return slimcv::rgb2ictcp_into(in, out, n, peak_nits);
        });
}

nb::object ictcp2rgb_py(nb::handle ictcp_obj, double peak_nits) {
    if (!std::isfinite(peak_nits) || peak_nits <= 0.0) {
        throw nb::value_error("peak_nits must be finite and > 0");
    }
    return run_triple_transform(
        ictcp_obj, false, "ictcp2rgb",
        [peak_nits](const float* in, float* out, std::size_t n) {
            return slimcv::ictcp2rgb_into(in, out, n, peak_nits);
        },
        [peak_nits](const double* in, double* out, std::size_t n) {
            return slimcv::ictcp2rgb_into(in, out, n, peak_nits);
        });
}

nb::object white_balance_py(nb::handle rgb_obj, const std::string& method_str, double p) {
    const auto method = parse_wb_method(method_str);
    if (method == slimcv::WhiteBalanceMethod::shades_of_gray && (!std::isfinite(p) || p <= 0.0)) {
        throw nb::value_error("p must be finite and > 0 for shades_of_gray");
    }

    auto arr = native_contiguous(rgb_obj);
    require_trailing_rgb(arr, "white_balance");

    const Shape shape = dimensions(arr);
    const std::size_t count = static_cast<std::size_t>(arr.size()) / 3;
    const int tnum = arr.dtype().num();

    bool ok = true;
    if (tnum == NPY_UINT8) {
        auto out = b::alloc_c_array<std::uint8_t>(shape);
        const auto* sp = static_cast<const std::uint8_t*>(arr.data());
        auto* dp = out.mutable_data();
        {
            b::optional_gil_release release(count >= 4096);
            ok = slimcv::white_balance_into(sp, dp, count, method, p);
        }
        if (!ok) throw nb::value_error("white_balance failed");
        return out;
    }
    if (tnum == NPY_UINT16) {
        auto out = b::alloc_c_array<std::uint16_t>(shape);
        const auto* sp = static_cast<const std::uint16_t*>(arr.data());
        auto* dp = out.mutable_data();
        {
            b::optional_gil_release release(count >= 4096);
            ok = slimcv::white_balance_into(sp, dp, count, method, p);
        }
        if (!ok) throw nb::value_error("white_balance failed");
        return out;
    }
    if (tnum == NPY_FLOAT || tnum == NPY_HALF) {
        if (tnum == NPY_HALF) arr = b::as_c_array<float>(arr);
        auto out = b::alloc_c_array<float>(shape);
        const auto* sp = static_cast<const float*>(arr.data());
        auto* dp = out.mutable_data();
        {
            b::optional_gil_release release(count >= 4096);
            ok = slimcv::white_balance_into(sp, dp, count, method, p);
        }
        if (!ok) throw nb::value_error("white_balance failed");
        return out;
    }

    auto f64 = b::as_c_array<double>(arr);
    auto out = b::alloc_c_array<double>(shape);
    const double* sp = f64.data();
    double* dp = out.mutable_data();
    {
        b::optional_gil_release release(count >= 4096);
        ok = slimcv::white_balance_into(sp, dp, count, method, p);
    }
    if (!ok) throw nb::value_error("white_balance failed");
    return out;
}

nb::object retinex_msrcr_py(
    nb::handle rgb_obj,
    nb::handle sigmas_obj,
    double alpha,
    double beta,
    double gain,
    double offset) {
    const auto sigmas = parse_sigmas(sigmas_obj);
    if (!std::isfinite(alpha) || alpha <= 0.0 ||
        !std::isfinite(beta) || !std::isfinite(gain) || !std::isfinite(offset)) {
        throw nb::value_error("retinex_msrcr parameters must be finite and alpha > 0");
    }

    bool is_f32 = false;
    auto arr = normalize_to_unit_float(rgb_obj, is_f32);
    if (arr.ndim() != 3 || arr.shape(2) != 3) {
        throw nb::value_error("retinex_msrcr requires a 3D (H, W, 3) RGB image");
    }

    const std::size_t h = static_cast<std::size_t>(arr.shape(0));
    const std::size_t w = static_cast<std::size_t>(arr.shape(1));
    const Shape out_shape = dimensions(arr);

    if (is_f32) {
        auto out = b::alloc_c_array<float>(out_shape);
        const float* sp = static_cast<const float*>(arr.data());
        float* dp = out.mutable_data();
        bool ok = true;
        {
            b::optional_gil_release release(h * w >= 1024);
            ok = slimcv::retinex_msrcr_into(sp, dp, h, w, sigmas, alpha, beta, gain, offset);
        }
        if (!ok) throw nb::value_error("retinex_msrcr failed");
        return out;
    }

    auto out = b::alloc_c_array<double>(out_shape);
    const double* sp = static_cast<const double*>(arr.data());
    double* dp = out.mutable_data();
    bool ok = true;
    {
        b::optional_gil_release release(h * w >= 1024);
        ok = slimcv::retinex_msrcr_into(sp, dp, h, w, sigmas, alpha, beta, gain, offset);
    }
    if (!ok) throw nb::value_error("retinex_msrcr failed");
    return out;
}

} // namespace

void bind_color_isp(nanobind::module_& sub, nanobind::list& names) {
    sub.def("demosaic_bayer", &demosaic_bayer_py,
            "bayer"_a, nb::kw_only(), "pattern"_a = "RGGB", "method"_a = "malvar");
    names.append("demosaic_bayer");

    sub.def("rgb2oklab", &rgb2oklab_py, "rgb"_a);
    names.append("rgb2oklab");

    sub.def("oklab2rgb", &oklab2rgb_py, "oklab"_a);
    names.append("oklab2rgb");

    sub.def("rgb2oklch", &rgb2oklch_py, "rgb"_a);
    names.append("rgb2oklch");

    sub.def("oklch2rgb", &oklch2rgb_py, "oklch"_a);
    names.append("oklch2rgb");

    sub.def("rgb2ictcp", &rgb2ictcp_py,
            "rgb"_a, nb::kw_only(), "peak_nits"_a = 10000.0);
    names.append("rgb2ictcp");

    sub.def("ictcp2rgb", &ictcp2rgb_py,
            "ictcp"_a, nb::kw_only(), "peak_nits"_a = 10000.0);
    names.append("ictcp2rgb");

    sub.def("white_balance", &white_balance_py,
            "rgb"_a, nb::kw_only(), "method"_a = "gray_world", "p"_a = 6.0);
    names.append("white_balance");

    sub.def("retinex_msrcr", &retinex_msrcr_py,
            "rgb"_a, nb::kw_only(),
            "sigmas"_a = nb::make_tuple(15.0, 80.0, 250.0),
            "alpha"_a = 125.0, "beta"_a = 46.0, "gain"_a = 1.0, "offset"_a = 0.0);
    names.append("retinex_msrcr");

    static PyMethodDef functions[] = {
        SLIMCV_EXPOSE_SIGNATURE(demosaic_bayer, "bayer, *, pattern='RGGB', method='malvar'"),
        SLIMCV_EXPOSE_SIGNATURE(rgb2oklab, "rgb"),
        SLIMCV_EXPOSE_SIGNATURE(oklab2rgb, "oklab"),
        SLIMCV_EXPOSE_SIGNATURE(rgb2oklch, "rgb"),
        SLIMCV_EXPOSE_SIGNATURE(oklch2rgb, "oklch"),
        SLIMCV_EXPOSE_SIGNATURE(rgb2ictcp, "rgb, *, peak_nits=10000.0"),
        SLIMCV_EXPOSE_SIGNATURE(ictcp2rgb, "ictcp, *, peak_nits=10000.0"),
        SLIMCV_EXPOSE_SIGNATURE(white_balance, "rgb, *, method='gray_world', p=6.0"),
        SLIMCV_EXPOSE_SIGNATURE(retinex_msrcr, "rgb, *, sigmas=(15.0, 80.0, 250.0), alpha=125.0, beta=46.0, gain=1.0, offset=0.0"),
    };
    for (auto& def : functions) {
        b::expose_signature(sub, def);
    }
}
