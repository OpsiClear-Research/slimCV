#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include "slimcv/restoration_denoise.hpp"

#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"

#include <cmath>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace nb = nanobind;

namespace {

bool exact_c_array(const slimcv::bindings::array& array) {
    return slimcv::bindings::is_exact_ndarray(array) &&
           (array.flags() & slimcv::bindings::array::c_style) && array.writeable() &&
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

template<class Function>
nb::object dispatch(const slimcv::bindings::array& image, Function run) {
    if (!exact_c_array(image)) return nb::none();
    if (descriptor<float>(image, 'f')) {
        check_storage(image);
        return run(static_cast<const float*>(image.data()));
    }
    if (descriptor<double>(image, 'd')) {
        check_storage(image);
        return run(static_cast<const double*>(image.data()));
    }
    return nb::none();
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
nb::object array_result(const slimcv::bindings::array& image, Function compute) {
    const auto in_ndim = image.ndim();
    if (in_ndim > slimcv::bindings::numpy_max_rank) return nb::none();
    Py_ssize_t in_shape[slimcv::bindings::numpy_max_rank]{};
    std::copy_n(image.shape(), in_ndim, in_shape);
    const auto in_dtype = image.dtype();
    auto output = slimcv::bindings::empty_c_array<Output>(in_shape, static_cast<int>(in_ndim));
    constexpr char code = std::is_same_v<Input, float> ? 'f' : 'd';
    if (!exact_c_array(image) || !descriptor<Input>(image, code) ||
        image.ndim() != in_ndim || !std::equal(in_shape, in_shape + in_ndim, image.shape()) ||
        !image.dtype().is(in_dtype))
        throw nb::value_error("restoration input changed during allocation");
    check_storage(image);
    const auto* input = static_cast<const Input*>(image.data());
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
                                         int distance, double h, double sigma) {
        if (!valid_rank(image, rank, 2, 3)) return nb::object(nb::none());
        const auto d = dimensions(image, rank);
        return dispatch(image, [&](const auto* input) {
            using T = std::remove_cv_t<std::remove_pointer_t<decltype(input)>>;
            return array_result<T, T>(image, [&](const T* src, T* out) {
                return slimcv::denoise_nl_means(src, out, d.depth, d.rows, d.cols,
                                                  d.channels, rank == 3, patch, distance, h, sigma);
            });
        });
    }, nb::arg("image").noconvert(), nb::arg("rank"), nb::arg("patch"), nb::arg("distance"),
       nb::arg("h"), nb::arg("sigma"));

    module.def("restoration_estimate_sigma", [](const slimcv::bindings::array& image, int rank, bool channels) {
        if (!valid_rank(image, rank, 1, 2) || image.ndim() != rank + channels)
            return nb::object(nb::none());
        const auto d = dimensions(image, rank);
        if (d.channels > 16) return nb::object(nb::none());
        return dispatch(image, [&](const auto* input) -> nb::object {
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
                                        double sigma, bool automatic, bool soft, bool bayes) {
        if (!valid_rank(image, rank, 1, 2)) return nb::object(nb::none());
        const auto d = dimensions(image, rank);
        return dispatch(image, [&](const auto* input) {
            using T = std::remove_cv_t<std::remove_pointer_t<decltype(input)>>;
            return array_result<T, T>(image, [&](const T* src, T* out) {
                return slimcv::denoise_wavelet(src, out, d.rows, d.cols, d.channels,
                                                rank == 2, length, levels, sigma,
                                                automatic, soft, bayes);
            });
        });
    }, nb::arg("image").noconvert(), nb::arg("rank"), nb::arg("length"), nb::arg("levels"),
       nb::arg("sigma"), nb::arg("automatic"), nb::arg("soft"), nb::arg("bayes"));

    module.def("restoration_inpaint", [](const slimcv::bindings::array& image, const slimcv::bindings::array& mask) {
        if (!valid_rank(image, 2, 2, 2) || !exact_c_array(mask) || !descriptor<bool>(mask, '?') ||
            mask.ndim() != 2 || mask.shape(0) != image.shape(0) || mask.shape(1) != image.shape(1))
            return nb::object(nb::none());
        check_storage(mask);
        const auto d = dimensions(image, 2);
        const Py_ssize_t mshape[]{mask.shape(0), mask.shape(1)};
        const auto mdtype = mask.dtype();
        return dispatch(image, [&](const auto* input) {
            using T = std::remove_cv_t<std::remove_pointer_t<decltype(input)>>;
            constexpr char code = std::is_same_v<T, float> ? 'f' : 'd';
            const auto in_ndim = image.ndim();
            Py_ssize_t in_shape[slimcv::bindings::numpy_max_rank]{};
            std::copy_n(image.shape(), in_ndim, in_shape);
            const auto in_dtype = image.dtype();
            auto output = slimcv::bindings::empty_c_array<T>(in_shape, static_cast<int>(in_ndim));
            if (!exact_c_array(image) || !descriptor<T>(image, code) ||
                image.ndim() != in_ndim || !std::equal(in_shape, in_shape + in_ndim, image.shape()) ||
                !image.dtype().is(in_dtype))
                throw nb::value_error("restoration input changed during allocation");
            check_storage(image);
            if (!exact_c_array(mask) || !descriptor<bool>(mask, '?') ||
                mask.ndim() != 2 || mask.shape(0) != mshape[0] || mask.shape(1) != mshape[1] ||
                !mask.dtype().is(mdtype))
                throw nb::value_error("restoration mask changed during allocation");
            check_storage(mask);
            const auto* src = static_cast<const T*>(image.data());
            const auto* bits = static_cast<const std::uint8_t*>(mask.data());
            auto* data = output.mutable_data();
            bool ok;
            {
                nb::gil_scoped_release release;
                ok = slimcv::inpaint_biharmonic(src, bits, data, d.rows, d.cols, d.channels);
            }
            if (!ok) return nb::object(nb::none());
            return nb::object(output);
        });
    }, nb::arg("image").noconvert(), nb::arg("mask").noconvert());

    module.def("restoration_unwrap", [](const slimcv::bindings::array& image, bool deterministic) {
        if (image.ndim() < 1 || image.ndim() > 3) return nb::object(nb::none());
        const int rank = static_cast<int>(image.ndim());
        const auto d = dimensions(image, rank);
        return dispatch(image, [&](const auto* input) {
            using T = std::remove_cv_t<std::remove_pointer_t<decltype(input)>>;
            return array_result<T, double>(image, [&](const T* src, double* out) {
                return slimcv::unwrap_phase(src, out, d.depth, d.rows, d.cols, rank,
                                              deterministic);
            });
        });
    }, nb::arg("image").noconvert(), nb::arg("deterministic"));

    module.def("restoration_richardson_lucy", [](const slimcv::bindings::array& image, const slimcv::bindings::array& psf,
                                                 int iterations, bool clip, double epsilon) {
        if (image.ndim() != 2 || psf.ndim() != 2 || !exact_c_array(psf))
            return nb::object(nb::none());
        const auto d = dimensions(image, 2);
        const auto p = dimensions(psf, 2);
        return dispatch(image, [&](const auto* input) {
            using T = std::remove_cv_t<std::remove_pointer_t<decltype(input)>>;
            constexpr char code = std::is_same_v<T, float> ? 'f' : 'd';
            if (!descriptor<T>(psf, code))
                return nb::object(nb::none());
            check_storage(psf);
            const Py_ssize_t in_shape[]{image.shape(0), image.shape(1)};
            const Py_ssize_t p_shape[]{psf.shape(0), psf.shape(1)};
            const auto in_dtype = image.dtype(), p_dtype = psf.dtype();
            auto output = slimcv::bindings::empty_c_array<T>(in_shape, 2);
            if (!exact_c_array(image) || !descriptor<T>(image, code) ||
                image.ndim() != 2 || image.shape(0) != in_shape[0] || image.shape(1) != in_shape[1] ||
                !image.dtype().is(in_dtype))
                throw nb::value_error("restoration input changed during allocation");
            check_storage(image);
            if (!exact_c_array(psf) || !descriptor<T>(psf, code) ||
                psf.ndim() != 2 || psf.shape(0) != p_shape[0] || psf.shape(1) != p_shape[1] ||
                !psf.dtype().is(p_dtype))
                throw nb::value_error("restoration psf changed during allocation");
            check_storage(psf);
            const auto* src = static_cast<const T*>(image.data());
            const auto* kernel = static_cast<const T*>(psf.data());
            auto* data = output.mutable_data();
            bool ok;
            {
                nb::gil_scoped_release release;
                ok = slimcv::richardson_lucy(src, kernel, data, d.rows, d.cols,
                                                p.rows, p.cols, iterations, clip, epsilon);
            }
            if (!ok) return nb::object(nb::none());
            return nb::object(output);
        });
    }, nb::arg("image").noconvert(), nb::arg("psf").noconvert(), nb::arg("iterations"),
       nb::arg("clip"), nb::arg("epsilon"));
}
