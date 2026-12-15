#include "bind_api_common.hpp"
#include "slimcv/ecc.hpp"
#include "slimcv/hdr_enhance.hpp"
#include "slimcv/poisson_inpaint.hpp"

#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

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

namespace nb = nanobind;
namespace b = slimcv::bindings;
using namespace nb::literals;

namespace {

using Shape = std::vector<Py_ssize_t>;

std::string to_lower_ascii(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        out.push_back(static_cast<char>(std::tolower(c)));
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
    if (!b::is_native_byteorder(a.dtype())) {
        a = nb::cast<b::array>(a.attr("astype")(a.dtype().attr("newbyteorder")("=")));
    }
    return b::prepare_aligned_c_array(a, true, "unable to prepare contiguous array");
}

void validate_2d_or_3d(const b::array& arr, const char* name, std::size_t& h, std::size_t& w, std::size_t& c) {
    if (arr.ndim() != 2 && arr.ndim() != 3) {
        throw nb::value_error((std::string(name) + " must be a 2D (H, W) or 3D (H, W, C) array").c_str());
    }
    h = static_cast<std::size_t>(arr.shape(0));
    w = static_cast<std::size_t>(arr.shape(1));
    c = (arr.ndim() == 3) ? static_cast<std::size_t>(arr.shape(2)) : 1;
    if (h == 0 || w == 0 || c == 0) {
        throw nb::value_error((std::string(name) + " dimensions must be non-empty").c_str());
    }
}

std::vector<std::uint8_t> to_binary_mask(nb::handle mask_obj, std::size_t h, std::size_t w, const char* name) {
    auto m_arr = native_contiguous(mask_obj);
    if (m_arr.ndim() == 3 && m_arr.shape(2) == 1) {
        m_arr = nb::cast<b::array>(m_arr.attr("reshape")(m_arr.shape(0), m_arr.shape(1)));
    }
    if (m_arr.ndim() != 2 ||
        static_cast<std::size_t>(m_arr.shape(0)) != h ||
        static_cast<std::size_t>(m_arr.shape(1)) != w) {
        throw nb::value_error((std::string(name) + " must be 2D matching image spatial shape").c_str());
    }
    const std::size_t n = h * w;
    std::vector<std::uint8_t> out(n, 0);
    if (m_arr.dtype().num() == NPY_BOOL || m_arr.dtype().num() == NPY_UINT8) {
        const auto* p = static_cast<const std::uint8_t*>(m_arr.data());
        for (std::size_t i = 0; i < n; ++i) {
            out[i] = (p[i] != 0) ? 1 : 0;
        }
    } else {
        auto md = b::as_c_array<double>(m_arr);
        const double* p = md.data();
        for (std::size_t i = 0; i < n; ++i) {
            out[i] = (p[i] != 0.0) ? 1 : 0;
        }
    }
    return out;
}

template <typename T>
b::array_t<std::uint8_t> round_clamp_uint8(const T* src, const Shape& shape) {
    auto out = b::alloc_c_array<std::uint8_t>(shape);
    const std::size_t n = static_cast<std::size_t>(out.size());
    auto* dst = out.mutable_data();
    for (std::size_t i = 0; i < n; ++i) {
        const double v = std::clamp(std::round(static_cast<double>(src[i])), 0.0, 255.0);
        dst[i] = static_cast<std::uint8_t>(v);
    }
    return out;
}

std::vector<b::array> collect_image_sequence(nb::handle images_obj, const char* api_name) {
    std::vector<b::array> imgs;
    if (PyArray_Check(images_obj.ptr())) {
        auto arr = native_contiguous(images_obj);
        if (arr.ndim() < 3 || arr.ndim() > 4) {
            throw nb::value_error((std::string(api_name) + " array input must be 3D (N, H, W) or 4D (N, H, W, C)").c_str());
        }
        const Py_ssize_t n = arr.shape(0);
        imgs.reserve(static_cast<std::size_t>(n));
        for (Py_ssize_t i = 0; i < n; ++i) {
            imgs.push_back(native_contiguous(arr[i]));
        }
        return imgs;
    }
    auto seq = b::snapshot_sequence_tuple(images_obj, "images must be a sequence of arrays");
    imgs.reserve(seq.size());
    for (nb::handle item : seq) {
        imgs.push_back(native_contiguous(item));
    }
    return imgs;
}

std::vector<std::uint8_t> image_to_uint8_buffer(const b::array& arr) {
    const std::size_t n = static_cast<std::size_t>(arr.size());
    std::vector<std::uint8_t> out(n);
    if (arr.dtype().num() == NPY_UINT8) {
        std::memcpy(out.data(), arr.data(), n);
    } else if (arr.dtype().kind() == 'f') {
        auto f64 = b::as_c_array<double>(arr);
        const double* p = f64.data();
        for (std::size_t i = 0; i < n; ++i) {
            out[i] = static_cast<std::uint8_t>(std::clamp(std::round(p[i] * 255.0), 0.0, 255.0));
        }
    } else {
        auto i64 = b::as_c_array<std::int64_t>(arr);
        const std::int64_t* p = i64.data();
        for (std::size_t i = 0; i < n; ++i) {
            out[i] = static_cast<std::uint8_t>(std::clamp<std::int64_t>(p[i], 0, 255));
        }
    }
    return out;
}

std::vector<double> image_to_unit_double(const b::array& arr) {
    const std::size_t n = static_cast<std::size_t>(arr.size());
    std::vector<double> out(n);
    if (arr.dtype().num() == NPY_UINT8) {
        const auto* p = static_cast<const std::uint8_t*>(arr.data());
        for (std::size_t i = 0; i < n; ++i) out[i] = static_cast<double>(p[i]) / 255.0;
    } else if (arr.dtype().num() == NPY_UINT16) {
        const auto* p = static_cast<const std::uint16_t*>(arr.data());
        for (std::size_t i = 0; i < n; ++i) out[i] = static_cast<double>(p[i]) / 65535.0;
    } else {
        auto f64 = b::as_c_array<double>(arr);
        std::memcpy(out.data(), f64.data(), n * sizeof(double));
    }
    return out;
}

std::vector<double> image_to_gray_double(const b::array& arr, std::size_t& h, std::size_t& w) {
    std::size_t c = 1;
    validate_2d_or_3d(arr, "image", h, w, c);
    auto f64 = b::as_c_array<double>(arr);
    const double* p = f64.data();
    const std::size_t n = h * w;
    std::vector<double> gray(n);
    if (c == 1) {
        std::memcpy(gray.data(), p, n * sizeof(double));
    } else if (c == 2) {
        for (std::size_t i = 0; i < n; ++i) {
            gray[i] = 0.5 * (p[i * 2 + 0] + p[i * 2 + 1]);
        }
    } else {
        for (std::size_t i = 0; i < n; ++i) {
            gray[i] = 0.299 * p[i * c + 0] + 0.587 * p[i * c + 1] + 0.114 * p[i * c + 2];
        }
    }
    return gray;
}

slimcv::PoissonBlendMethod parse_poisson_method(const std::string& method) {
    const std::string m = to_lower_ascii(method);
    if (m == "normal") return slimcv::PoissonBlendMethod::normal;
    if (m == "mixed") return slimcv::PoissonBlendMethod::mixed;
    if (m == "monochrome") return slimcv::PoissonBlendMethod::monochrome;
    throw nb::value_error(("unsupported poisson_blend method: '" + method + "'").c_str());
}

slimcv::EccMotionType parse_ecc_motion(const std::string& motion) {
    const std::string m = to_lower_ascii(motion);
    if (m == "translation") return slimcv::EccMotionType::translation;
    if (m == "euclidean") return slimcv::EccMotionType::euclidean;
    if (m == "affine") return slimcv::EccMotionType::affine;
    if (m == "homography") return slimcv::EccMotionType::homography;
    throw nb::value_error(("unsupported ECC motion_type: '" + motion + "'").c_str());
}

// -----------------------------------------------------------------------------
// Restoration Bindings
// -----------------------------------------------------------------------------

nb::object poisson_blend_py(
    nb::handle src_obj,
    nb::handle dst_obj,
    nb::handle mask_obj,
    nb::handle center_obj,
    const std::string& method_str) {
    const auto method = parse_poisson_method(method_str);
    auto src_arr = native_contiguous(src_obj);
    auto dst_arr = native_contiguous(dst_obj);

    std::size_t sh = 0, sw = 0, sc = 0;
    std::size_t dh = 0, dw = 0, dc = 0;
    validate_2d_or_3d(src_arr, "src", sh, sw, sc);
    validate_2d_or_3d(dst_arr, "dst", dh, dw, dc);

    const auto mask_u8 = to_binary_mask(mask_obj, sh, sw, "mask");

    std::ptrdiff_t cy = static_cast<std::ptrdiff_t>(dh / 2);
    std::ptrdiff_t cx = static_cast<std::ptrdiff_t>(dw / 2);
    if (!center_obj.is_none()) {
        auto c_seq = b::snapshot_sequence_tuple(center_obj, "center must be a 2-element (row, col) sequence");
        if (c_seq.size() != 2) {
            throw nb::value_error("center must have length 2 (row, col)");
        }
        cy = static_cast<std::ptrdiff_t>(std::llround(PyFloat_AsDouble(c_seq[0].ptr())));
        cx = static_cast<std::ptrdiff_t>(std::llround(PyFloat_AsDouble(c_seq[1].ptr())));
        if (PyErr_Occurred()) throw nb::python_error();
    }

    const Shape out_shape = (dst_arr.ndim() == 3)
        ? Shape{static_cast<Py_ssize_t>(dh), static_cast<Py_ssize_t>(dw), static_cast<Py_ssize_t>(dc)}
        : Shape{static_cast<Py_ssize_t>(dh), static_cast<Py_ssize_t>(dw)};

    auto prepare_src_d = [&]() -> std::vector<double> {
        auto sf = b::as_c_array<double>(src_arr);
        if (sc == dc) {
            return std::vector<double>(sf.data(), sf.data() + sh * sw * sc);
        }
        if (sc == 1 && dc > 1) {
            std::vector<double> broad(sh * sw * dc);
            for (std::size_t i = 0; i < sh * sw; ++i) {
                for (std::size_t c = 0; c < dc; ++c) {
                    broad[i * dc + c] = sf.data()[i];
                }
            }
            return broad;
        }
        if (dc == 1 && sc >= 3 && method == slimcv::PoissonBlendMethod::monochrome) {
            std::vector<double> lum(sh * sw);
            for (std::size_t i = 0; i < sh * sw; ++i) {
                lum[i] = 0.299 * sf.data()[i * sc + 0] +
                         0.587 * sf.data()[i * sc + 1] +
                         0.114 * sf.data()[i * sc + 2];
            }
            return lum;
        }
        throw nb::value_error("src and dst channel counts are incompatible");
    };

    if (dst_arr.dtype().num() == NPY_FLOAT && src_arr.dtype().num() == NPY_FLOAT && sc == dc) {
        auto sf = b::as_c_array<float>(src_arr);
        auto df = b::as_c_array<float>(dst_arr);
        auto out = b::alloc_c_array<float>(out_shape);
        bool ok = false;
        {
            nb::gil_scoped_release release;
            ok = slimcv::poisson_blend_into(
                sf.data(), df.data(), mask_u8.data(), out.mutable_data(),
                sh, sw, dh, dw, dc, cy, cx, method);
        }
        if (!ok) throw nb::value_error("poisson_blend execution failed");
        return out;
    }

    const std::vector<double> src_d = prepare_src_d();
    auto df = b::as_c_array<double>(dst_arr);
    std::vector<double> out_d(dh * dw * dc);
    bool ok = false;
    {
        nb::gil_scoped_release release;
        ok = slimcv::poisson_blend_into(
            src_d.data(), df.data(), mask_u8.data(), out_d.data(),
            sh, sw, dh, dw, dc, cy, cx, method);
    }
    if (!ok) throw nb::value_error("poisson_blend execution failed");

    if (dst_arr.dtype().num() == NPY_UINT8) {
        return round_clamp_uint8(out_d.data(), out_shape);
    }
    if (dst_arr.dtype().num() == NPY_FLOAT) {
        auto out = b::alloc_c_array<float>(out_shape);
        for (std::size_t i = 0; i < out_d.size(); ++i) {
            out.mutable_data()[i] = static_cast<float>(out_d[i]);
        }
        return out;
    }
    auto out = b::alloc_c_array<double>(out_shape);
    std::memcpy(out.mutable_data(), out_d.data(), out_d.size() * sizeof(double));
    return out;
}

nb::object inpaint_telea_py(nb::handle image_obj, nb::handle mask_obj, double radius) {
    if (!std::isfinite(radius) || radius <= 0.0) {
        throw nb::value_error("radius must be finite and > 0");
    }
    auto img_arr = native_contiguous(image_obj);
    std::size_t h = 0, w = 0, c = 0;
    validate_2d_or_3d(img_arr, "image", h, w, c);
    const auto mask_u8 = to_binary_mask(mask_obj, h, w, "mask");
    const Shape out_shape = (img_arr.ndim() == 3)
        ? Shape{static_cast<Py_ssize_t>(h), static_cast<Py_ssize_t>(w), static_cast<Py_ssize_t>(c)}
        : Shape{static_cast<Py_ssize_t>(h), static_cast<Py_ssize_t>(w)};

    if (img_arr.dtype().num() == NPY_FLOAT) {
        auto inf = b::as_c_array<float>(img_arr);
        auto out = b::alloc_c_array<float>(out_shape);
        bool ok = false;
        {
            nb::gil_scoped_release release;
            ok = slimcv::inpaint_telea_into(inf.data(), mask_u8.data(), out.mutable_data(), h, w, c, radius);
        }
        if (!ok) throw nb::value_error("inpaint_telea execution failed");
        return out;
    }

    auto ind = b::as_c_array<double>(img_arr);
    std::vector<double> out_d(h * w * c);
    bool ok = false;
    {
        nb::gil_scoped_release release;
        ok = slimcv::inpaint_telea_into(ind.data(), mask_u8.data(), out_d.data(), h, w, c, radius);
    }
    if (!ok) throw nb::value_error("inpaint_telea execution failed");

    if (img_arr.dtype().num() == NPY_UINT8) {
        return round_clamp_uint8(out_d.data(), out_shape);
    }
    auto out = b::alloc_c_array<double>(out_shape);
    std::memcpy(out.mutable_data(), out_d.data(), out_d.size() * sizeof(double));
    return out;
}

nb::object calibrate_debevec_py(nb::handle images_obj, nb::handle times_obj, double lam, std::size_t samples) {
    auto imgs = collect_image_sequence(images_obj, "calibrate_debevec");
    const std::size_t P = imgs.size();
    if (P < 2) {
        throw nb::value_error("calibrate_debevec requires at least 2 exposure images");
    }
    auto times_arr = b::as_c_array<double>(b::as_array(times_obj));
    if (times_arr.ndim() != 1 || static_cast<std::size_t>(times_arr.size()) != P) {
        throw nb::value_error("times must be a 1D array with length matching images");
    }

    std::size_t h = 0, w = 0, c = 0;
    validate_2d_or_3d(imgs[0], "images[0]", h, w, c);
    const Py_ssize_t ndim0 = imgs[0].ndim();

    std::vector<std::vector<std::uint8_t>> u8_bufs(P);
    std::vector<const std::uint8_t*> ptrs(P);
    for (std::size_t j = 0; j < P; ++j) {
        std::size_t hj = 0, wj = 0, cj = 0;
        validate_2d_or_3d(imgs[j], "image", hj, wj, cj);
        if (hj != h || wj != w || cj != c) {
            throw nb::value_error("all exposure images must have identical shapes");
        }
        u8_bufs[j] = image_to_uint8_buffer(imgs[j]);
        ptrs[j] = u8_bufs[j].data();
    }

    const Shape out_shape = (ndim0 == 3)
        ? Shape{256, static_cast<Py_ssize_t>(c)}
        : Shape{256};
    auto out = b::alloc_c_array<double>(out_shape);
    bool ok = false;
    {
        nb::gil_scoped_release release;
        ok = slimcv::calibrate_debevec_into(
            ptrs, std::span<const double>(times_arr.data(), P), h, w, c, lam, samples, out.mutable_data());
    }
    if (!ok) throw nb::value_error("calibrate_debevec execution failed");
    return out;
}

nb::object merge_debevec_py(nb::handle images_obj, nb::handle times_obj, nb::handle response_obj) {
    auto imgs = collect_image_sequence(images_obj, "merge_debevec");
    const std::size_t P = imgs.size();
    if (P == 0) {
        throw nb::value_error("merge_debevec requires at least 1 exposure image");
    }
    auto times_arr = b::as_c_array<double>(b::as_array(times_obj));
    if (times_arr.ndim() != 1 || static_cast<std::size_t>(times_arr.size()) != P) {
        throw nb::value_error("times must be a 1D array with length matching images");
    }

    std::size_t h = 0, w = 0, c = 0;
    validate_2d_or_3d(imgs[0], "images[0]", h, w, c);
    const Py_ssize_t ndim0 = imgs[0].ndim();

    std::vector<std::vector<std::uint8_t>> u8_bufs(P);
    std::vector<const std::uint8_t*> ptrs(P);
    for (std::size_t j = 0; j < P; ++j) {
        std::size_t hj = 0, wj = 0, cj = 0;
        validate_2d_or_3d(imgs[j], "image", hj, wj, cj);
        if (hj != h || wj != w || cj != c) {
            throw nb::value_error("all exposure images must have identical shapes");
        }
        u8_bufs[j] = image_to_uint8_buffer(imgs[j]);
        ptrs[j] = u8_bufs[j].data();
    }

    std::vector<double> resp_buf;
    const double* resp_ptr = nullptr;
    if (!response_obj.is_none()) {
        auto r_arr = b::as_c_array<double>(native_contiguous(response_obj));
        if (r_arr.shape(0) != 256 || static_cast<std::size_t>(r_arr.size()) != 256 * c) {
            throw nb::value_error("response must have shape (256,) or (256, C) matching image channels");
        }
        resp_buf.assign(r_arr.data(), r_arr.data() + 256 * c);
        resp_ptr = resp_buf.data();
    }

    const Shape out_shape = (ndim0 == 3)
        ? Shape{static_cast<Py_ssize_t>(h), static_cast<Py_ssize_t>(w), static_cast<Py_ssize_t>(c)}
        : Shape{static_cast<Py_ssize_t>(h), static_cast<Py_ssize_t>(w)};
    auto out = b::alloc_c_array<double>(out_shape);
    bool ok = false;
    {
        nb::gil_scoped_release release;
        ok = slimcv::merge_debevec_into(
            ptrs, std::span<const double>(times_arr.data(), P), resp_ptr, h, w, c, out.mutable_data());
    }
    if (!ok) throw nb::value_error("merge_debevec execution failed");
    return out;
}

nb::object merge_mertens_py(
    nb::handle images_obj,
    double contrast_weight,
    double saturation_weight,
    double exposure_weight) {
    auto imgs = collect_image_sequence(images_obj, "merge_mertens");
    const std::size_t P = imgs.size();
    if (P == 0) {
        throw nb::value_error("merge_mertens requires at least 1 image");
    }

    std::size_t h = 0, w = 0, c = 0;
    validate_2d_or_3d(imgs[0], "images[0]", h, w, c);
    const Py_ssize_t ndim0 = imgs[0].ndim();

    bool all_f32 = true;
    for (std::size_t j = 0; j < P; ++j) {
        std::size_t hj = 0, wj = 0, cj = 0;
        validate_2d_or_3d(imgs[j], "image", hj, wj, cj);
        if (hj != h || wj != w || cj != c) {
            throw nb::value_error("all exposure images must have identical shapes");
        }
        if (imgs[j].dtype().num() != NPY_FLOAT) {
            all_f32 = false;
        }
    }

    const Shape out_shape = (ndim0 == 3)
        ? Shape{static_cast<Py_ssize_t>(h), static_cast<Py_ssize_t>(w), static_cast<Py_ssize_t>(c)}
        : Shape{static_cast<Py_ssize_t>(h), static_cast<Py_ssize_t>(w)};

    if (all_f32) {
        std::vector<const float*> ptrs(P);
        for (std::size_t j = 0; j < P; ++j) {
            ptrs[j] = static_cast<const float*>(imgs[j].data());
        }
        auto out = b::alloc_c_array<float>(out_shape);
        bool ok = false;
        {
            nb::gil_scoped_release release;
            ok = slimcv::merge_mertens_into(
                ptrs, h, w, c, contrast_weight, saturation_weight, exposure_weight, out.mutable_data());
        }
        if (!ok) throw nb::value_error("merge_mertens execution failed");
        return out;
    }

    std::vector<std::vector<double>> bufs(P);
    std::vector<const double*> ptrs(P);
    for (std::size_t j = 0; j < P; ++j) {
        bufs[j] = image_to_unit_double(imgs[j]);
        ptrs[j] = bufs[j].data();
    }
    auto out = b::alloc_c_array<double>(out_shape);
    bool ok = false;
    {
        nb::gil_scoped_release release;
        ok = slimcv::merge_mertens_into(
            ptrs, h, w, c, contrast_weight, saturation_weight, exposure_weight, out.mutable_data());
    }
    if (!ok) throw nb::value_error("merge_mertens execution failed");
    return out;
}

template <typename FnF32, typename FnF64>
nb::object run_tonemap_py(nb::handle hdr_obj, FnF32 fn32, FnF64 fn64, const char* api_name) {
    auto hdr_arr = native_contiguous(hdr_obj);
    std::size_t h = 0, w = 0, c = 0;
    validate_2d_or_3d(hdr_arr, "hdr", h, w, c);
    const Shape out_shape = (hdr_arr.ndim() == 3)
        ? Shape{static_cast<Py_ssize_t>(h), static_cast<Py_ssize_t>(w), static_cast<Py_ssize_t>(c)}
        : Shape{static_cast<Py_ssize_t>(h), static_cast<Py_ssize_t>(w)};

    if (hdr_arr.dtype().num() == NPY_FLOAT) {
        auto in = b::as_c_array<float>(hdr_arr);
        auto out = b::alloc_c_array<float>(out_shape);
        bool ok = false;
        {
            nb::gil_scoped_release release;
            ok = fn32(in.data(), out.mutable_data(), h, w, c);
        }
        if (!ok) throw nb::value_error((std::string(api_name) + " failed").c_str());
        return out;
    }

    auto in = b::as_c_array<double>(hdr_arr);
    auto out = b::alloc_c_array<double>(out_shape);
    bool ok = false;
    {
        nb::gil_scoped_release release;
        ok = fn64(in.data(), out.mutable_data(), h, w, c);
    }
    if (!ok) throw nb::value_error((std::string(api_name) + " failed").c_str());
    return out;
}

nb::object tonemap_reinhard_py(
    nb::handle hdr_obj,
    double gamma,
    double intensity,
    double light_adapt,
    double color_adapt) {
    return run_tonemap_py(
        hdr_obj,
        [&](const float* in, float* out, std::size_t h, std::size_t w, std::size_t c) {
            return slimcv::tonemap_reinhard_into(in, out, h, w, c, gamma, intensity, light_adapt, color_adapt);
        },
        [&](const double* in, double* out, std::size_t h, std::size_t w, std::size_t c) {
            return slimcv::tonemap_reinhard_into(in, out, h, w, c, gamma, intensity, light_adapt, color_adapt);
        },
        "tonemap_reinhard");
}

nb::object tonemap_drago_py(nb::handle hdr_obj, double gamma, double saturation, double bias) {
    return run_tonemap_py(
        hdr_obj,
        [&](const float* in, float* out, std::size_t h, std::size_t w, std::size_t c) {
            return slimcv::tonemap_drago_into(in, out, h, w, c, gamma, saturation, bias);
        },
        [&](const double* in, double* out, std::size_t h, std::size_t w, std::size_t c) {
            return slimcv::tonemap_drago_into(in, out, h, w, c, gamma, saturation, bias);
        },
        "tonemap_drago");
}

nb::object tonemap_durand_py(
    nb::handle hdr_obj,
    double gamma,
    double contrast,
    double saturation,
    double sigma_spatial,
    double sigma_range) {
    return run_tonemap_py(
        hdr_obj,
        [&](const float* in, float* out, std::size_t h, std::size_t w, std::size_t c) {
            return slimcv::tonemap_durand_into(in, out, h, w, c, gamma, contrast, saturation, sigma_spatial, sigma_range);
        },
        [&](const double* in, double* out, std::size_t h, std::size_t w, std::size_t c) {
            return slimcv::tonemap_durand_into(in, out, h, w, c, gamma, contrast, saturation, sigma_spatial, sigma_range);
        },
        "tonemap_durand");
}

nb::object tonemap_mantiuk_py(nb::handle hdr_obj, double gamma, double scale, double saturation) {
    return run_tonemap_py(
        hdr_obj,
        [&](const float* in, float* out, std::size_t h, std::size_t w, std::size_t c) {
            return slimcv::tonemap_mantiuk_into(in, out, h, w, c, gamma, scale, saturation);
        },
        [&](const double* in, double* out, std::size_t h, std::size_t w, std::size_t c) {
            return slimcv::tonemap_mantiuk_into(in, out, h, w, c, gamma, scale, saturation);
        },
        "tonemap_mantiuk");
}

nb::object dehaze_dcp_py(
    nb::handle image_obj,
    int patch_size,
    double omega,
    double t_min,
    int radius,
    double eps) {
    auto img_arr = native_contiguous(image_obj);
    std::size_t h = 0, w = 0, c = 0;
    validate_2d_or_3d(img_arr, "image", h, w, c);
    if (c != 1 && c != 3) {
        throw nb::value_error("dehaze_dcp supports 1-channel grayscale or 3-channel RGB images");
    }
    const Shape out_shape = (img_arr.ndim() == 3)
        ? Shape{static_cast<Py_ssize_t>(h), static_cast<Py_ssize_t>(w), static_cast<Py_ssize_t>(c)}
        : Shape{static_cast<Py_ssize_t>(h), static_cast<Py_ssize_t>(w)};

    if (img_arr.dtype().num() == NPY_FLOAT) {
        auto in = b::as_c_array<float>(img_arr);
        auto out = b::alloc_c_array<float>(out_shape);
        bool ok = false;
        {
            nb::gil_scoped_release release;
            ok = slimcv::dehaze_dcp_into(in.data(), out.mutable_data(), h, w, c, patch_size, omega, t_min, radius, eps);
        }
        if (!ok) throw nb::value_error("dehaze_dcp execution failed");
        return out;
    }

    const bool is_u8 = (img_arr.dtype().num() == NPY_UINT8);
    std::vector<double> in_d = image_to_unit_double(img_arr);
    std::vector<double> out_d(h * w * c);
    bool ok = false;
    {
        nb::gil_scoped_release release;
        ok = slimcv::dehaze_dcp_into(in_d.data(), out_d.data(), h, w, c, patch_size, omega, t_min, radius, eps);
    }
    if (!ok) throw nb::value_error("dehaze_dcp execution failed");

    if (is_u8) {
        for (double& v : out_d) v *= 255.0;
        return round_clamp_uint8(out_d.data(), out_shape);
    }
    auto out = b::alloc_c_array<double>(out_shape);
    std::memcpy(out.mutable_data(), out_d.data(), out_d.size() * sizeof(double));
    return out;
}

nb::object multiband_blend_py(nb::handle img1_obj, nb::handle img2_obj, nb::handle mask_obj, int levels) {
    auto a1 = native_contiguous(img1_obj);
    auto a2 = native_contiguous(img2_obj);
    std::size_t h1 = 0, w1 = 0, c1 = 0;
    std::size_t h2 = 0, w2 = 0, c2 = 0;
    validate_2d_or_3d(a1, "img1", h1, w1, c1);
    validate_2d_or_3d(a2, "img2", h2, w2, c2);
    if (h1 != h2 || w1 != w2 || c1 != c2 || a1.ndim() != a2.ndim()) {
        throw nb::value_error("img1 and img2 must have identical shapes");
    }

    auto m_arr = native_contiguous(mask_obj);
    if (m_arr.ndim() == 3 && m_arr.shape(2) == 1) {
        m_arr = nb::cast<b::array>(m_arr.attr("reshape")(m_arr.shape(0), m_arr.shape(1)));
    }
    if (m_arr.ndim() != 2 ||
        static_cast<std::size_t>(m_arr.shape(0)) != h1 ||
        static_cast<std::size_t>(m_arr.shape(1)) != w1) {
        throw nb::value_error("mask must be 2D matching spatial shape of img1/img2");
    }

    const Shape out_shape = (a1.ndim() == 3)
        ? Shape{static_cast<Py_ssize_t>(h1), static_cast<Py_ssize_t>(w1), static_cast<Py_ssize_t>(c1)}
        : Shape{static_cast<Py_ssize_t>(h1), static_cast<Py_ssize_t>(w1)};

    auto mask_to_double = [&]() -> std::vector<double> {
        const std::size_t n = h1 * w1;
        std::vector<double> md(n);
        if (m_arr.dtype().num() == NPY_BOOL) {
            const auto* p = static_cast<const std::uint8_t*>(m_arr.data());
            for (std::size_t i = 0; i < n; ++i) md[i] = p[i] ? 1.0 : 0.0;
        } else if (m_arr.dtype().num() == NPY_UINT8) {
            const auto* p = static_cast<const std::uint8_t*>(m_arr.data());
            std::uint8_t mx = 0;
            for (std::size_t i = 0; i < n; ++i) mx = std::max(mx, p[i]);
            const double scale = (mx > 1) ? (1.0 / 255.0) : 1.0;
            for (std::size_t i = 0; i < n; ++i) md[i] = static_cast<double>(p[i]) * scale;
        } else {
            auto mf = b::as_c_array<double>(m_arr);
            for (std::size_t i = 0; i < n; ++i) md[i] = std::clamp(mf.data()[i], 0.0, 1.0);
        }
        return md;
    };

    if (a1.dtype().num() == NPY_FLOAT && a2.dtype().num() == NPY_FLOAT) {
        auto f1 = b::as_c_array<float>(a1);
        auto f2 = b::as_c_array<float>(a2);
        const std::vector<double> md = mask_to_double();
        std::vector<float> mf(md.size());
        for (std::size_t i = 0; i < md.size(); ++i) mf[i] = static_cast<float>(md[i]);
        auto out = b::alloc_c_array<float>(out_shape);
        bool ok = false;
        {
            nb::gil_scoped_release release;
            ok = slimcv::multiband_blend_into(
                f1.data(), f2.data(), mf.data(), out.mutable_data(), h1, w1, c1, levels);
        }
        if (!ok) throw nb::value_error("multiband_blend execution failed");
        return out;
    }

    auto d1 = b::as_c_array<double>(a1);
    auto d2 = b::as_c_array<double>(a2);
    const std::vector<double> md = mask_to_double();
    std::vector<double> out_d(h1 * w1 * c1);
    bool ok = false;
    {
        nb::gil_scoped_release release;
        ok = slimcv::multiband_blend_into(
            d1.data(), d2.data(), md.data(), out_d.data(), h1, w1, c1, levels);
    }
    if (!ok) throw nb::value_error("multiband_blend execution failed");

    if (a1.dtype().num() == NPY_UINT8 && a2.dtype().num() == NPY_UINT8) {
        return round_clamp_uint8(out_d.data(), out_shape);
    }
    auto out = b::alloc_c_array<double>(out_shape);
    std::memcpy(out.mutable_data(), out_d.data(), out_d.size() * sizeof(double));
    return out;
}

// -----------------------------------------------------------------------------
// Transform Bindings (pyramid_collapse)
// -----------------------------------------------------------------------------

nb::object pyramid_collapse_py(nb::handle pyramid_obj) {
    auto seq = b::snapshot_sequence_tuple(pyramid_obj, "laplacian_pyramid must be a sequence of arrays");
    const std::size_t n = seq.size();
    if (n == 0) {
        throw nb::value_error("laplacian_pyramid must not be empty");
    }

    std::vector<b::array> levels(n);
    std::vector<std::size_t> heights(n);
    std::vector<std::size_t> widths(n);
    std::size_t channels = 0;
    Py_ssize_t ndim0 = 0;
    bool all_f32 = true;

    for (std::size_t k = 0; k < n; ++k) {
        levels[k] = native_contiguous(seq[k]);
        std::size_t hk = 0, wk = 0, ck = 0;
        validate_2d_or_3d(levels[k], "pyramid level", hk, wk, ck);
        if (k == 0) {
            channels = ck;
            ndim0 = levels[k].ndim();
        } else if (ck != channels || levels[k].ndim() != ndim0) {
            throw nb::value_error("all pyramid levels must share the same rank and channel count");
        }
        if (levels[k].dtype().num() != NPY_FLOAT) {
            all_f32 = false;
        }
        heights[k] = hk;
        widths[k] = wk;
    }

    const Shape out_shape = (ndim0 == 3)
        ? Shape{static_cast<Py_ssize_t>(heights[0]), static_cast<Py_ssize_t>(widths[0]), static_cast<Py_ssize_t>(channels)}
        : Shape{static_cast<Py_ssize_t>(heights[0]), static_cast<Py_ssize_t>(widths[0])};

    if (all_f32) {
        std::vector<const float*> ptrs(n);
        for (std::size_t k = 0; k < n; ++k) {
            ptrs[k] = static_cast<const float*>(levels[k].data());
        }
        auto out = b::alloc_c_array<float>(out_shape);
        bool ok = false;
        {
            nb::gil_scoped_release release;
            ok = slimcv::pyramid_collapse_into(ptrs, heights, widths, channels, out.mutable_data());
        }
        if (!ok) throw nb::value_error("pyramid_collapse execution failed");
        return out;
    }

    std::vector<b::array_t<double, b::array::c_style>> f64_levels;
    f64_levels.reserve(n);
    std::vector<const double*> ptrs(n);
    for (std::size_t k = 0; k < n; ++k) {
        f64_levels.push_back(b::as_c_array<double>(levels[k]));
        ptrs[k] = f64_levels.back().data();
    }
    auto out = b::alloc_c_array<double>(out_shape);
    bool ok = false;
    {
        nb::gil_scoped_release release;
        ok = slimcv::pyramid_collapse_into(ptrs, heights, widths, channels, out.mutable_data());
    }
    if (!ok) throw nb::value_error("pyramid_collapse execution failed");
    return out;
}

// -----------------------------------------------------------------------------
// Registration Bindings (find_transform_ecc, fourier_mellin)
// -----------------------------------------------------------------------------

nb::tuple find_transform_ecc_py(
    nb::handle template_obj,
    nb::handle input_obj,
    nb::handle warp_obj,
    const std::string& motion_str,
    int max_iters,
    double eps,
    int gauss_filt_size) {
    const auto motion = parse_ecc_motion(motion_str);
    auto t_arr = native_contiguous(template_obj);
    auto i_arr = native_contiguous(input_obj);

    std::size_t th = 0, tw = 0, ih = 0, iw = 0;
    const std::vector<double> tmpl_d = image_to_gray_double(t_arr, th, tw);
    const std::vector<double> in_d = image_to_gray_double(i_arr, ih, iw);

    const Py_ssize_t expected_rows = (motion == slimcv::EccMotionType::homography) ? 3 : 2;
    std::array<double, 9> init_buf{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    const double* init_ptr = nullptr;
    bool return_f32 = false;

    if (!warp_obj.is_none()) {
        auto w_arr = native_contiguous(warp_obj);
        if (w_arr.ndim() != 2 || w_arr.shape(0) != expected_rows || w_arr.shape(1) != 3) {
            throw nb::value_error(
                (motion == slimcv::EccMotionType::homography)
                    ? "warp_matrix must have shape (3, 3) for homography"
                    : "warp_matrix must have shape (2, 3) for translation/euclidean/affine");
        }
        return_f32 = (w_arr.dtype().num() == NPY_FLOAT);
        auto wf = b::as_c_array<double>(w_arr);
        std::memcpy(init_buf.data(), wf.data(), static_cast<std::size_t>(expected_rows * 3) * sizeof(double));
        init_ptr = init_buf.data();
    }

    slimcv::EccResult res{};
    bool ok = false;
    {
        nb::gil_scoped_release release;
        ok = slimcv::find_transform_ecc(
            tmpl_d.data(), th, tw, in_d.data(), ih, iw,
            motion, max_iters, eps, gauss_filt_size, init_ptr, res);
    }
    if (!ok) {
        throw nb::value_error("find_transform_ecc failed");
    }

    const Shape w_shape{expected_rows, 3};
    const std::size_t n_elem = static_cast<std::size_t>(expected_rows * 3);
    if (return_f32) {
        auto out_w = b::alloc_c_array<float>(w_shape);
        for (std::size_t i = 0; i < n_elem; ++i) {
            out_w.mutable_data()[i] = static_cast<float>(res.warp_matrix[i]);
        }
        return nb::make_tuple(nb::float_(res.cc), out_w);
    }
    auto out_w = b::alloc_c_array<double>(w_shape);
    std::memcpy(out_w.mutable_data(), res.warp_matrix.data(), n_elem * sizeof(double));
    return nb::make_tuple(nb::float_(res.cc), out_w);
}

nb::dict fourier_mellin_py(nb::handle ref_obj, nb::handle mov_obj) {
    auto r_arr = native_contiguous(ref_obj);
    auto m_arr = native_contiguous(mov_obj);

    std::size_t rh = 0, rw = 0, mh = 0, mw = 0;
    const std::vector<double> ref_d = image_to_gray_double(r_arr, rh, rw);
    const std::vector<double> mov_d = image_to_gray_double(m_arr, mh, mw);
    if (rh != mh || rw != mw) {
        throw nb::value_error("fourier_mellin requires ref and mov to have identical spatial shape");
    }

    slimcv::FourierMellinResult res{};
    bool ok = false;
    {
        nb::gil_scoped_release release;
        ok = slimcv::fourier_mellin(ref_d.data(), mov_d.data(), rh, rw, res);
    }
    if (!ok) {
        throw nb::value_error("fourier_mellin registration failed");
    }

    auto shift_arr = b::alloc_c_array<double>({2});
    shift_arr.mutable_data()[0] = res.shift[0];
    shift_arr.mutable_data()[1] = res.shift[1];

    auto mat_arr = b::alloc_c_array<double>({2, 3});
    std::memcpy(mat_arr.mutable_data(), res.matrix.data(), 6 * sizeof(double));

    nb::dict out;
    out["angle"] = nb::float_(res.angle);
    out["scale"] = nb::float_(res.scale);
    out["shift"] = shift_arr;
    out["matrix"] = mat_arr;
    return out;
}

} // namespace

void bind_enhance_restoration(nanobind::module_& sub, nanobind::list& names) {
    sub.def("poisson_blend", &poisson_blend_py,
            "src"_a, "dst"_a, "mask"_a, "center"_a = nb::none(), "method"_a = "normal");
    names.append("poisson_blend");

    sub.def("inpaint_telea", &inpaint_telea_py,
            "image"_a, "mask"_a, "radius"_a = 3.0);
    names.append("inpaint_telea");

    sub.def("calibrate_debevec", &calibrate_debevec_py,
            "images"_a, "times"_a, "lam"_a = 10.0, "samples"_a = 70);
    names.append("calibrate_debevec");

    sub.def("merge_debevec", &merge_debevec_py,
            "images"_a, "times"_a, "response"_a = nb::none());
    names.append("merge_debevec");

    sub.def("merge_mertens", &merge_mertens_py,
            "images"_a, "contrast_weight"_a = 1.0, "saturation_weight"_a = 1.0, "exposure_weight"_a = 0.0);
    names.append("merge_mertens");

    sub.def("tonemap_reinhard", &tonemap_reinhard_py,
            "hdr"_a, "gamma"_a = 1.0, "intensity"_a = 0.0, "light_adapt"_a = 1.0, "color_adapt"_a = 0.0);
    names.append("tonemap_reinhard");

    sub.def("tonemap_drago", &tonemap_drago_py,
            "hdr"_a, "gamma"_a = 1.0, "saturation"_a = 1.0, "bias"_a = 0.85);
    names.append("tonemap_drago");

    sub.def("tonemap_durand", &tonemap_durand_py,
            "hdr"_a, "gamma"_a = 1.0, "contrast"_a = 4.0, "saturation"_a = 1.0,
            "sigma_spatial"_a = 8.0, "sigma_range"_a = 0.4);
    names.append("tonemap_durand");

    sub.def("tonemap_mantiuk", &tonemap_mantiuk_py,
            "hdr"_a, "gamma"_a = 1.0, "scale"_a = 0.7, "saturation"_a = 1.0);
    names.append("tonemap_mantiuk");

    sub.def("dehaze_dcp", &dehaze_dcp_py,
            "image"_a, "patch_size"_a = 15, "omega"_a = 0.95, "t_min"_a = 0.1, "radius"_a = 40, "eps"_a = 1e-3);
    names.append("dehaze_dcp");

    sub.def("multiband_blend", &multiband_blend_py,
            "img1"_a, "img2"_a, "mask"_a, "levels"_a = 5);
    names.append("multiband_blend");
}

void bind_ecc_registration(nanobind::module_& sub, nanobind::list& names) {
    sub.def("find_transform_ecc", &find_transform_ecc_py,
            "template_image"_a, "input_image"_a, "warp_matrix"_a = nb::none(),
            "motion_type"_a = "affine", "max_iters"_a = 50, "eps"_a = 1e-6, "gauss_filt_size"_a = 5);
    names.append("find_transform_ecc");

    sub.def("fourier_mellin", &fourier_mellin_py,
            "ref"_a, "mov"_a);
    names.append("fourier_mellin");
}

void bind_pyramid_collapse_transform(nanobind::module_& sub, nanobind::list& names) {
    sub.def("pyramid_collapse", &pyramid_collapse_py,
            "laplacian_pyramid"_a);
    names.append("pyramid_collapse");
}
