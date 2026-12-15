#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include "slimcv/restoration_denoise.hpp"

#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"
#include "restoration_wavelet_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace nb = nanobind;

namespace {

bool acceptable_ndarray(const slimcv::bindings::array& array) {
    if (!slimcv::bindings::is_exact_ndarray(array) || array.size() <= 0)
        return false;
    const auto dtype = array.dtype();
    if (slimcv::bindings::has_metadata(dtype))
        return false;
    const char kind = dtype.kind();
    if (kind == 'f') {
        const int num = dtype.num();
        return num == NPY_HALF || num == NPY_FLOAT || num == NPY_DOUBLE;
    }
    return kind == 'i' || kind == 'u' || kind == 'b';
}

bool exact_c_array(const slimcv::bindings::array& array) {
    return slimcv::bindings::is_exact_ndarray(array) &&
           (array.flags() & slimcv::bindings::array::c_style) &&
           array.size() > 0;
}

template<class T>
bool descriptor(const slimcv::bindings::array& array, char code) {
    const auto dtype = array.dtype();
    return (dtype.is(slimcv::bindings::dtype::of<T>()) ||
            (dtype.char_() == code && dtype.equal(slimcv::bindings::dtype::of<T>()))) &&
           !slimcv::bindings::has_metadata(dtype) &&
           reinterpret_cast<std::uintptr_t>(array.data()) % alignof(T) == 0;
}

void check_storage(const slimcv::bindings::array& array) {
    slimcv::bindings::check_array_storage(array);
}

template<class T>
slimcv::bindings::array_t<T, slimcv::bindings::array::c_style> prepare_typed(
        const slimcv::bindings::array& image) {
    return slimcv::bindings::prepare_aligned_typed_c_array<T>(
        image, false, "unable to prepare restoration array");
}

slimcv::bindings::array prepare_float_image(const slimcv::bindings::array& image, bool scale_integers) {
    const auto dtype = image.dtype();
    if (dtype.kind() == 'f') {
        if (image.itemsize() <= 4)
            return prepare_typed<float>(image);
        return prepare_typed<double>(image);
    }
    if (!scale_integers)
        return prepare_typed<double>(image);
    check_storage(image);
    auto util = nb::module_::import_("slimcv._core").attr("util");
    auto converted = nb::borrow<slimcv::bindings::array>(util.attr("img_as_float")(image));
    return prepare_typed<double>(converted);
}

template<class Function>
nb::object dispatch_direct(const slimcv::bindings::array& image, Function run) {
    if (!acceptable_ndarray(image)) return nb::none();
    const auto dtype = image.dtype();
    if (dtype.kind() == 'f' && image.itemsize() == 4) {
        if (exact_c_array(image) && descriptor<float>(image, 'f')) {
            check_storage(image);
            return run(image, static_cast<const float*>(image.data()));
        }
        auto packed = prepare_typed<float>(image);
        return run(packed, packed.data());
    }
    if (exact_c_array(image) && descriptor<double>(image, 'd')) {
        check_storage(image);
        return run(image, static_cast<const double*>(image.data()));
    }
    auto packed = prepare_typed<double>(image);
    return run(packed, packed.data());
}

template<class Function>
nb::object dispatch_float_image(const slimcv::bindings::array& image, bool scale_integers, Function run) {
    if (!acceptable_ndarray(image)) return nb::none();
    const auto dtype = image.dtype();
    if (dtype.kind() == 'f' && image.itemsize() == 4) {
        if (exact_c_array(image) && descriptor<float>(image, 'f')) {
            check_storage(image);
            return run(image, static_cast<const float*>(image.data()));
        }
        auto packed = prepare_typed<float>(image);
        return run(packed, packed.data());
    }
    if (dtype.kind() == 'f' && image.itemsize() == 8) {
        if (exact_c_array(image) && descriptor<double>(image, 'd')) {
            check_storage(image);
            return run(image, static_cast<const double*>(image.data()));
        }
        auto packed = prepare_typed<double>(image);
        return run(packed, packed.data());
    }
    auto prepared = prepare_float_image(image, scale_integers);
    if (prepared.dtype().num() == NPY_FLOAT) {
        auto packed = prepare_typed<float>(prepared);
        return run(packed, packed.data());
    }
    auto packed = prepare_typed<double>(prepared);
    return run(packed, packed.data());
}

struct Dimensions {
    std::size_t depth, rows, cols, channels;
};

Dimensions dimensions(const slimcv::bindings::array& image, int spatial_rank) {
    return {
        spatial_rank == 3 ? static_cast<std::size_t>(image.shape(0)) : 1,
        spatial_rank >= 2 ? static_cast<std::size_t>(image.shape(spatial_rank - 2)) : 1,
        static_cast<std::size_t>(image.shape(spatial_rank - 1)),
        image.ndim() == spatial_rank ? 1 : static_cast<std::size_t>(image.shape(spatial_rank))
    };
}

bool valid_rank(const slimcv::bindings::array& image, int rank, int min_rank, int max_rank) {
    return rank >= min_rank && rank <= max_rank &&
           (image.ndim() == rank || image.ndim() == rank + 1);
}

template<class Input, class Output, class Function>
nb::object array_result(const slimcv::bindings::array& image, const Input* input, Function compute) {
    const auto in_ndim = image.ndim();
    if (in_ndim > slimcv::bindings::numpy_max_rank) return nb::none();
    Py_ssize_t in_shape[slimcv::bindings::numpy_max_rank]{};
    std::copy_n(image.shape(), in_ndim, in_shape);
    const auto in_dtype = image.dtype();
    auto output = slimcv::bindings::empty_c_array<Output>(in_shape, static_cast<int>(in_ndim));
    constexpr char code = std::is_same_v<Input, float> ? 'f' : 'd';
    if (!exact_c_array(image) || !descriptor<Input>(image, code) ||
        image.ndim() != in_ndim || !std::equal(in_shape, in_shape + in_ndim, image.shape()) ||
        !image.dtype().is(in_dtype) || image.data() != input)
        throw nb::value_error("restoration input changed during allocation");
    check_storage(image);
    auto* data = output.mutable_data();
    bool ok;
    {
        nb::gil_scoped_release release;
        ok = compute(input, data);
    }
    if (!ok) return nb::none();
    return output;
}

}  // namespace

void bind_restoration_denoise(nb::module_& module) {
    module.def("restoration_nl_means", [](const slimcv::bindings::array& image, int rank, int patch,
                                         int distance, double h, double sigma, bool preserve_range) {
        if (!valid_rank(image, rank, 2, 3)) return nb::object(nb::none());
        const auto d = dimensions(image, rank);
        return dispatch_float_image(image, !preserve_range, [&](const slimcv::bindings::array& pinned, const auto* input) {
            using T = std::remove_cv_t<std::remove_pointer_t<decltype(input)>>;
            return array_result<T, T>(pinned, input, [&](const T* src, T* out) {
                return slimcv::denoise_nl_means(src, out, d.depth, d.rows, d.cols,
                                                  d.channels, rank == 3, patch, distance, h, sigma);
            });
        });
    }, nb::arg("image").noconvert(), nb::arg("rank"), nb::arg("patch"), nb::arg("distance"),
       nb::arg("h"), nb::arg("sigma"), nb::arg("preserve_range"));

    module.def("restoration_estimate_sigma", [](const slimcv::bindings::array& image, int rank, bool channels) {
        if (!valid_rank(image, rank, 1, 2) || image.ndim() != rank + channels)
            return nb::object(nb::none());
        const auto d = dimensions(image, rank);
        if (d.channels > 16) return nb::object(nb::none());
        return dispatch_direct(image, [&](const slimcv::bindings::array&, const auto* input) -> nb::object {
            std::vector<double> values(d.channels);
            {
                nb::gil_scoped_release release;
                for (std::size_t channel = 0; channel < d.channels; ++channel) {
                    values[channel] = slimcv::estimate_sigma(input, d.rows, d.cols,
                                                               d.channels, channel, rank == 2);
                    if (!std::isfinite(values[channel])) break;
                }
            }
            for (const auto value : values)
                if (!std::isfinite(value)) return nb::none();
            if (!channels) return nb::float_(values.front());
            nb::list result;
            for (const auto value : values) result.append(nb::float_(value));
            return result;
        });
    }, nb::arg("image").noconvert(), nb::arg("rank"), nb::arg("channels"));

    module.def("restoration_wavelet", [](const slimcv::bindings::array& image, int rank, int length, int levels,
                                        double sigma, bool automatic, bool soft, bool bayes, bool rescale_sigma) {
        if (!valid_rank(image, rank, 1, 2)) return nb::object(nb::none());
        const auto d = dimensions(image, rank);
        return dispatch_float_image(image, true, [&](const slimcv::bindings::array& pinned, const auto* input) {
            using T = std::remove_cv_t<std::remove_pointer_t<decltype(input)>>;
            const char kind = image.dtype().kind();
            const bool rescale = (kind == 'i' || kind == 'u') && rescale_sigma && !automatic;
            const double minimum = (kind == 'i' || rescale) ? nb::cast<double>(image.attr("min")()) : 0.;
            if (rescale) {
                const int bits = static_cast<int>(image.itemsize() * 8) - (kind == 'i');
                const double dtype_max = std::ldexp(1.0, bits) - 1;
                const double maximum = nb::cast<double>(image.attr("max")());
                sigma *= slimcv::detail::wavelet_sigma_scale(minimum, maximum, dtype_max);
            }
            return array_result<T, T>(pinned, input, [&](const T* src, T* out) {
                if (!slimcv::denoise_wavelet(src, out, d.rows, d.cols, d.channels,
                                             rank == 2, length, levels, sigma,
                                             automatic, soft, bayes))
                    return false;
                if (kind != 'f')
                    slimcv::detail::clip_integer_wavelet(out, d.rows * d.cols * d.channels, minimum < 0);
                return true;
            });
        });
    }, nb::arg("image").noconvert(), nb::arg("rank"), nb::arg("length"), nb::arg("levels"),
       nb::arg("sigma"), nb::arg("automatic"), nb::arg("soft"), nb::arg("bayes"), nb::arg("rescale_sigma"));

    module.def("restoration_inpaint", [](const slimcv::bindings::array& image, const slimcv::bindings::array& mask) {
        if (!valid_rank(image, 2, 2, 2) || !acceptable_ndarray(image) ||
            !slimcv::bindings::is_exact_ndarray(mask) ||
            slimcv::bindings::has_metadata(mask.dtype()) ||
            (mask.dtype().kind() != 'b' && !PyTypeNum_ISINTEGER(mask.dtype().num())) ||
            mask.ndim() != 2 || mask.shape(0) != image.shape(0) || mask.shape(1) != image.shape(1))
            return nb::object(nb::none());
        slimcv::bindings::array mask_pinned;
        if (exact_c_array(mask) && descriptor<bool>(mask, '?')) {
            check_storage(mask);
            mask_pinned = mask;
        } else {
            mask_pinned = prepare_typed<bool>(mask);
        }
        const auto d = dimensions(image, 2);
        const Py_ssize_t mshape[]{mask_pinned.shape(0), mask_pinned.shape(1)};
        const auto mdtype = mask_pinned.dtype();
        return dispatch_float_image(image, true, [&](const slimcv::bindings::array& pinned, const auto* input) {
            using T = std::remove_cv_t<std::remove_pointer_t<decltype(input)>>;
            constexpr char code = std::is_same_v<T, float> ? 'f' : 'd';
            const auto in_ndim = pinned.ndim();
            Py_ssize_t in_shape[slimcv::bindings::numpy_max_rank]{};
            std::copy_n(pinned.shape(), in_ndim, in_shape);
            const auto in_dtype = pinned.dtype();
            auto output = slimcv::bindings::empty_c_array<T>(in_shape, static_cast<int>(in_ndim));
            if (!exact_c_array(pinned) || !descriptor<T>(pinned, code) ||
                pinned.ndim() != in_ndim || !std::equal(in_shape, in_shape + in_ndim, pinned.shape()) ||
                !pinned.dtype().is(in_dtype) || pinned.data() != input)
                throw nb::value_error("restoration input changed during allocation");
            check_storage(pinned);
            if (!exact_c_array(mask_pinned) || !descriptor<bool>(mask_pinned, '?') ||
                mask_pinned.ndim() != 2 || mask_pinned.shape(0) != mshape[0] || mask_pinned.shape(1) != mshape[1] ||
                !mask_pinned.dtype().is(mdtype))
                throw nb::value_error("restoration mask changed during allocation");
            check_storage(mask_pinned);
            const auto* bits = static_cast<const std::uint8_t*>(mask_pinned.data());
            auto* data = output.mutable_data();
            bool ok;
            {
                nb::gil_scoped_release release;
                ok = slimcv::inpaint_biharmonic(input, bits, data, d.rows, d.cols, d.channels);
            }
            if (!ok) return nb::object(nb::none());
            return nb::object(output);
        });
    }, nb::arg("image").noconvert(), nb::arg("mask").noconvert());

    module.def("restoration_unwrap", [](const slimcv::bindings::array& image, bool deterministic) {
        if (image.ndim() < 1 || image.ndim() > 3) return nb::object(nb::none());
        const int rank = static_cast<int>(image.ndim());
        const auto d = dimensions(image, rank);
        return dispatch_direct(image, [&](const slimcv::bindings::array& pinned, const auto* input) {
            using T = std::remove_cv_t<std::remove_pointer_t<decltype(input)>>;
            return array_result<T, double>(pinned, input, [&](const T* src, double* out) {
                return slimcv::unwrap_phase(src, out, d.depth, d.rows, d.cols, rank,
                                              deterministic);
            });
        });
    }, nb::arg("image").noconvert(), nb::arg("deterministic"));

    module.def("restoration_richardson_lucy", [](const slimcv::bindings::array& image, const slimcv::bindings::array& psf,
                                                 int iterations, bool clip, double epsilon) {
        if (image.ndim() != 2 || psf.ndim() != 2 || !acceptable_ndarray(image) || !acceptable_ndarray(psf))
            return nb::object(nb::none());
        const auto d = dimensions(image, 2);
        const auto p = dimensions(psf, 2);
        auto run_typed = [&]<class T>() -> nb::object {
            constexpr char code = std::is_same_v<T, float> ? 'f' : 'd';
            slimcv::bindings::array img_pinned, psf_pinned;
            if (exact_c_array(image) && descriptor<T>(image, code)) {
                check_storage(image);
                img_pinned = image;
            } else {
                img_pinned = prepare_typed<T>(image);
            }
            if (exact_c_array(psf) && descriptor<T>(psf, code)) {
                check_storage(psf);
                psf_pinned = psf;
            } else {
                psf_pinned = prepare_typed<T>(psf);
            }
            const Py_ssize_t in_shape[]{img_pinned.shape(0), img_pinned.shape(1)};
            const Py_ssize_t p_shape[]{psf_pinned.shape(0), psf_pinned.shape(1)};
            const auto in_dtype = img_pinned.dtype(), p_dtype = psf_pinned.dtype();
            auto output = slimcv::bindings::empty_c_array<T>(in_shape, 2);
            if (!exact_c_array(img_pinned) || !descriptor<T>(img_pinned, code) ||
                img_pinned.ndim() != 2 || img_pinned.shape(0) != in_shape[0] || img_pinned.shape(1) != in_shape[1] ||
                !img_pinned.dtype().is(in_dtype))
                throw nb::value_error("restoration input changed during allocation");
            check_storage(img_pinned);
            if (!exact_c_array(psf_pinned) || !descriptor<T>(psf_pinned, code) ||
                psf_pinned.ndim() != 2 || psf_pinned.shape(0) != p_shape[0] || psf_pinned.shape(1) != p_shape[1] ||
                !psf_pinned.dtype().is(p_dtype))
                throw nb::value_error("restoration psf changed during allocation");
            check_storage(psf_pinned);
            const auto* src = static_cast<const T*>(img_pinned.data());
            const auto* kernel = static_cast<const T*>(psf_pinned.data());
            auto* data = output.mutable_data();
            bool ok;
            {
                nb::gil_scoped_release release;
                ok = slimcv::richardson_lucy(src, kernel, data, d.rows, d.cols,
                                                p.rows, p.cols, iterations, clip, epsilon);
            }
            if (!ok) return nb::object(nb::none());
            return nb::object(output);
        };
        if (image.dtype().kind() == 'f' && image.itemsize() <= 4)
            return run_typed.template operator()<float>();
        return run_typed.template operator()<double>();
    }, nb::arg("image").noconvert(), nb::arg("psf").noconvert(), nb::arg("iterations"),
       nb::arg("clip"), nb::arg("epsilon"));
}
