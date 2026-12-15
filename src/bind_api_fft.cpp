#include "bind_api_common.hpp"
#include "fft_irfftn.hpp"
#include "slimcv/fft.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/complex.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <complex>
#include <cstddef>
#include <string>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;
namespace b = slimcv::bindings;

namespace {

std::vector<std::size_t> parse_shape(const b::array& arr) {
    std::vector<std::size_t> shape(static_cast<std::size_t>(arr.ndim()));
    for (Py_ssize_t i = 0; i < arr.ndim(); ++i) {
        shape[static_cast<std::size_t>(i)] = static_cast<std::size_t>(arr.shape(i));
    }
    return shape;
}

std::vector<std::size_t> parse_axes(nb::handle axes_obj, std::size_t ndim, std::size_t trailing = 0) {
    if (axes_obj.is_none()) return slimcv::detail::fft_default_axes(ndim, trailing);
    std::vector<std::size_t> out;
    if (PyLong_Check(axes_obj.ptr())) {
        Py_ssize_t ax = nb::cast<Py_ssize_t>(axes_obj);
        if (ax < 0) ax += static_cast<Py_ssize_t>(ndim);
        if (ax < 0 || ax >= static_cast<Py_ssize_t>(ndim)) throw nb::value_error("axis out of bounds");
        out.push_back(static_cast<std::size_t>(ax));
        return out;
    }
    for (nb::handle item : nb::iter(axes_obj)) {
        Py_ssize_t ax = nb::cast<Py_ssize_t>(item);
        if (ax < 0) ax += static_cast<Py_ssize_t>(ndim);
        if (ax < 0 || ax >= static_cast<Py_ssize_t>(ndim)) throw nb::value_error("axis out of bounds");
        out.push_back(static_cast<std::size_t>(ax));
    }
    if (out.empty()) throw nb::value_error("axes must be nonempty");
    return out;
}

bool is_single(const b::array& arr) {
    const auto kind = arr.dtype().kind();
    const auto item = arr.itemsize();
    return (kind == 'f' && item <= 4) || (kind == 'c' && item <= 8);
}

void parse_fft_norm(nb::handle norm_obj, bool& ortho, bool& forward_norm) {
    ortho = false;
    forward_norm = false;
    if (norm_obj.is_none()) return;
    const auto s = nb::cast<std::string>(norm_obj);
    if (s == "backward") return;
    if (s == "ortho") { ortho = true; return; }
    if (s == "forward") { forward_norm = true; return; }
    throw nb::value_error("norm must be 'backward', 'ortho', or 'forward'");
}

slimcv::DctNorm parse_dct_norm(nb::handle norm_obj) {
    if (norm_obj.is_none()) return slimcv::DctNorm::backward;
    const auto s = nb::cast<std::string>(norm_obj);
    if (s == "backward") return slimcv::DctNorm::backward;
    if (s == "ortho") return slimcv::DctNorm::ortho;
    if (s == "forward") return slimcv::DctNorm::forward;
    throw nb::value_error("norm must be 'backward', 'ortho', or 'forward'");
}

template <class T>
nb::object run_c2c(const b::array& arr, const std::vector<std::size_t>& axes, bool forward, bool ortho, bool fwd_norm) {
    auto c = b::as_c_array<std::complex<T>>(arr);
    const auto shape = parse_shape(c);
    std::vector<Py_ssize_t> py_shape(shape.begin(), shape.end());
    auto out = b::alloc_c_array<std::complex<T>>(py_shape);
    const auto* in_ptr = c.data();
    auto* out_ptr = out.mutable_data();
    {
        nb::gil_scoped_release release;
        if (forward) slimcv::fftn_into(in_ptr, out_ptr, shape, axes, ortho, fwd_norm);
        else slimcv::ifftn_into(in_ptr, out_ptr, shape, axes, ortho, fwd_norm);
    }
    return out;
}

template <class T>
nb::object run_r2c(const b::array& arr, const std::vector<std::size_t>& axes, bool ortho, bool fwd_norm) {
    auto r = b::as_c_array<T>(arr);
    const auto shape = parse_shape(r);
    auto out_shape = shape;
    out_shape[axes.back()] = shape[axes.back()] / 2 + 1;
    std::vector<Py_ssize_t> py_shape(out_shape.begin(), out_shape.end());
    auto out = b::alloc_c_array<std::complex<T>>(py_shape);
    const auto* in_ptr = r.data();
    auto* out_ptr = out.mutable_data();
    {
        nb::gil_scoped_release release;
        slimcv::rfftn_into(in_ptr, out_ptr, shape, axes, ortho, fwd_norm);
    }
    return out;
}

template <class T>
nb::object run_c2r(const b::array& arr, const std::vector<Py_ssize_t>& sizes,
                   const std::vector<std::size_t>& axes, bool ortho, bool fwd_norm) {
    auto c = b::as_c_array<std::complex<T>>(arr);
    const auto input_shape = parse_shape(c);
    const auto shape = slimcv::detail::irfftn_output_shape<T>(input_shape, axes, sizes);
    std::vector<Py_ssize_t> py_shape(shape.begin(), shape.end());
    auto out = b::alloc_c_array<T>(py_shape);
    const auto* in_ptr = c.data();
    auto* out_ptr = out.mutable_data();
    {
        nb::gil_scoped_release release;
        slimcv::detail::irfftn_resized_into(in_ptr, out_ptr, input_shape, shape, axes, ortho, fwd_norm);
    }
    return out;
}

template <class T>
nb::object run_dcst(const b::array& arr, const std::vector<std::size_t>& axes,
                    int type, slimcv::DctNorm norm, bool cosine, bool inverse) {
    auto r = b::as_c_array<T>(arr);
    const auto shape = parse_shape(r);
    std::vector<Py_ssize_t> py_shape(shape.begin(), shape.end());
    auto out = b::alloc_c_array<T>(py_shape);
    const auto* in_ptr = r.data();
    auto* out_ptr = out.mutable_data();
    {
        nb::gil_scoped_release release;
        if (cosine) {
            if (inverse) slimcv::idctn_into(in_ptr, out_ptr, shape, axes, type, norm);
            else slimcv::dctn_into(in_ptr, out_ptr, shape, axes, type, norm);
        } else {
            if (inverse) slimcv::idstn_into(in_ptr, out_ptr, shape, axes, type, norm);
            else slimcv::dstn_into(in_ptr, out_ptr, shape, axes, type, norm);
        }
    }
    return out;
}

}  // namespace

void bind_api_fft(nb::module_& m) {
    auto sub = m.def_submodule("fft", "Native PocketFFT multi-dimensional FFT, DCT, and DST transforms.");

    sub.def("fftn", [](nb::object x, nb::object axes_obj, nb::object norm_obj) {
        auto arr = b::as_array(x, 1);
        auto axes = parse_axes(axes_obj, static_cast<std::size_t>(arr.ndim()));
        bool ortho = false, fwd_norm = false;
        parse_fft_norm(norm_obj, ortho, fwd_norm);
        return is_single(arr) ? run_c2c<float>(arr, axes, true, ortho, fwd_norm)
                              : run_c2c<double>(arr, axes, true, ortho, fwd_norm);
    }, "x"_a, "axes"_a = nb::none(), "norm"_a = "backward");

    sub.def("ifftn", [](nb::object x, nb::object axes_obj, nb::object norm_obj) {
        auto arr = b::as_array(x, 1);
        auto axes = parse_axes(axes_obj, static_cast<std::size_t>(arr.ndim()));
        bool ortho = false, fwd_norm = false;
        parse_fft_norm(norm_obj, ortho, fwd_norm);
        return is_single(arr) ? run_c2c<float>(arr, axes, false, ortho, fwd_norm)
                              : run_c2c<double>(arr, axes, false, ortho, fwd_norm);
    }, "x"_a, "axes"_a = nb::none(), "norm"_a = "backward");

    sub.def("rfftn", [](nb::object x, nb::object axes_obj, nb::object norm_obj) {
        auto arr = b::as_array(x, 1);
        if (arr.dtype().kind() == 'c') throw nb::type_error("rfftn expects a real array");
        auto axes = parse_axes(axes_obj, static_cast<std::size_t>(arr.ndim()));
        bool ortho = false, fwd_norm = false;
        parse_fft_norm(norm_obj, ortho, fwd_norm);
        return is_single(arr) ? run_r2c<float>(arr, axes, ortho, fwd_norm)
                              : run_r2c<double>(arr, axes, ortho, fwd_norm);
    }, "x"_a, "axes"_a = nb::none(), "norm"_a = "backward");

    sub.def("irfftn", [](nb::object x, nb::object s_obj, nb::object axes_obj, nb::object norm_obj) {
        auto arr = b::as_array(x, 1);
        std::vector<Py_ssize_t> sizes;
        if (!s_obj.is_none()) {
            for (nb::handle item : nb::iter(s_obj)) {
                const auto n = PyNumber_AsSsize_t(item.ptr(), PyExc_OverflowError);
                if (n == -1 && PyErr_Occurred()) throw nb::python_error();
                sizes.push_back(n);
            }
            if (sizes.empty()) throw nb::value_error("s must be nonempty");
        }
        auto axes = parse_axes(axes_obj, static_cast<std::size_t>(arr.ndim()), sizes.size());
        bool ortho = false, fwd_norm = false;
        parse_fft_norm(norm_obj, ortho, fwd_norm);
        return is_single(arr) ? run_c2r<float>(arr, sizes, axes, ortho, fwd_norm)
                              : run_c2r<double>(arr, sizes, axes, ortho, fwd_norm);
    }, "x"_a, "s"_a = nb::none(), "axes"_a = nb::none(), "norm"_a = "backward");

    sub.def("dctn", [](nb::object x, int type, nb::object axes_obj, nb::object norm_obj) {
        auto arr = b::as_array(x, 1);
        if (arr.dtype().kind() == 'c') throw nb::type_error("dctn expects a real array");
        auto axes = parse_axes(axes_obj, static_cast<std::size_t>(arr.ndim()));
        auto norm = parse_dct_norm(norm_obj);
        return is_single(arr) ? run_dcst<float>(arr, axes, type, norm, true, false)
                              : run_dcst<double>(arr, axes, type, norm, true, false);
    }, "x"_a, "type"_a = 2, "axes"_a = nb::none(), "norm"_a = "backward");

    sub.def("idctn", [](nb::object x, int type, nb::object axes_obj, nb::object norm_obj) {
        auto arr = b::as_array(x, 1);
        if (arr.dtype().kind() == 'c') throw nb::type_error("idctn expects a real array");
        auto axes = parse_axes(axes_obj, static_cast<std::size_t>(arr.ndim()));
        auto norm = parse_dct_norm(norm_obj);
        return is_single(arr) ? run_dcst<float>(arr, axes, type, norm, true, true)
                              : run_dcst<double>(arr, axes, type, norm, true, true);
    }, "x"_a, "type"_a = 2, "axes"_a = nb::none(), "norm"_a = "backward");

    sub.def("dstn", [](nb::object x, int type, nb::object axes_obj, nb::object norm_obj) {
        auto arr = b::as_array(x, 1);
        if (arr.dtype().kind() == 'c') throw nb::type_error("dstn expects a real array");
        auto axes = parse_axes(axes_obj, static_cast<std::size_t>(arr.ndim()));
        auto norm = parse_dct_norm(norm_obj);
        return is_single(arr) ? run_dcst<float>(arr, axes, type, norm, false, false)
                              : run_dcst<double>(arr, axes, type, norm, false, false);
    }, "x"_a, "type"_a = 2, "axes"_a = nb::none(), "norm"_a = "backward");

    sub.def("idstn", [](nb::object x, int type, nb::object axes_obj, nb::object norm_obj) {
        auto arr = b::as_array(x, 1);
        if (arr.dtype().kind() == 'c') throw nb::type_error("idstn expects a real array");
        auto axes = parse_axes(axes_obj, static_cast<std::size_t>(arr.ndim()));
        auto norm = parse_dct_norm(norm_obj);
        return is_single(arr) ? run_dcst<float>(arr, axes, type, norm, false, true)
                              : run_dcst<double>(arr, axes, type, norm, false, true);
    }, "x"_a, "type"_a = 2, "axes"_a = nb::none(), "norm"_a = "backward");

    sub.def("next_fast_len", &slimcv::next_fast_len, "target"_a, "real"_a = false);

    nb::list all;
    for (auto name : {"fftn", "ifftn", "rfftn", "irfftn", "dctn", "idctn", "dstn", "idstn", "next_fast_len"}) {
        all.append(name);
    }
    bind_wavelets_fft(sub, all);
    sub.attr("__all__") = all;
}
