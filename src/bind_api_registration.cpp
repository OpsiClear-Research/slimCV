#include "bind_api_common.hpp"
// General registration orchestration follows scikit-image's BSD-licensed
// optical flow and masked phase correlation. See third_party/scikit-image-LICENSE.txt.
#include "fft_internal.hpp"
#include "resample_detail.hpp"
#include "slimcv/median.hpp"
#include "slimcv/phase_cross_correlation.hpp"
#include "slimcv/registration_flows.hpp"

#include <nanobind/stl/complex.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <numeric>
#include <numbers>

namespace nb = nanobind;
namespace b = slimcv::bindings;
using namespace nb::literals;
using b::array;
using b::dtype;

namespace slimcv::api {
array image_array(nb::handle);
array contiguous(const array&, int);
nb::object convert(const array&, int, bool);
} // namespace slimcv::api

namespace {
using namespace slimcv;
using namespace slimcv::api;
using Shape = std::vector<std::size_t>;

Shape shape(const array& a) { return {a.shape(), a.shape() + a.ndim()}; }

bool single_precision(const array& a) {
    return (a.dtype().kind() == 'f' && a.itemsize() <= 4) || (a.dtype().kind() == 'c' && a.itemsize() <= 8);
}

array fft(const array& a, bool forward) {
    auto dims = shape(a);
    if (dims.empty() || !a.size())
        throw nb::value_error("FFT requires nonempty axes");
    Shape axes(dims.size());
    std::iota(axes.begin(), axes.end(), 0);
    auto run = [&]<class T>() -> array {
        auto out = b::empty_c_array<std::complex<T>>(a.shape(), int(a.ndim()));
        if (a.dtype().kind() == 'c') {
            auto in = b::as_c_array<std::complex<T>>(a);
            nb::gil_scoped_release release;
            detail::fft_c2c(dims, axes, in.data(), out.mutable_data(), forward, b::current_workers());
        } else {
            auto in = b::as_c_array<T>(a);
            nb::gil_scoped_release release;
            detail::fft_r2c_full(dims, axes, in.data(), out.mutable_data(), forward, b::current_workers());
        }
        return out;
    };
    return single_precision(a) ? run.operator()<float>() : run.operator()<double>();
}

nb::tuple masked_shift(const array& ref, const array& mov, nb::handle ref_mask, nb::handle mov_mask,
                       double overlap) {
    if (ref.ndim() != mov.ndim() || ref_mask.is_none())
        throw nb::value_error("provide a reference mask matching the image");
    auto rm = image_array(ref_mask), mm = mov_mask.is_none() ? rm : image_array(mov_mask);
    if (!b::shapes_equal(ref, rm) || !b::shapes_equal(mov, mm))
        throw nb::value_error("Image sizes must match their respective mask sizes.");
    if (ref.dtype().kind() == 'c' || mov.dtype().kind() == 'c')
        throw nb::value_error("masked registration requires real images");
    auto np = nb::module_::import_("numpy");
    auto dt = single_precision(ref) && single_precision(mov) ? dtype::of<float>() : dtype::of<double>();
    auto rmask = np.attr("flip")(rm.attr("astype")("bool")).attr("astype")(dt);
    auto mmask = mm.attr("astype")("bool").attr("astype")(dt);
    auto first = np.attr("where")(mmask, mov, 0).attr("astype")(dt);
    auto second = np.attr("flip")(np.attr("where")(rm, ref, 0)).attr("astype")(dt);
    nb::list rpad, mpad;
    for (Py_ssize_t i = 0; i < ref.ndim(); ++i) {
        rpad.append(nb::make_tuple(0, mov.shape(i) - 1));
        mpad.append(nb::make_tuple(0, ref.shape(i) - 1));
    }
    auto transform = [&](nb::handle data, nb::handle pad) {
        return fft(b::as_array(np.attr("pad")(data, pad)), true);
    };
    auto corr = [&](const array& a, const array& b) {
        return nb::object(fft(b::as_array(a * b), false).attr("real"));
    };
    auto left = transform(first, mpad), right = transform(second, rpad);
    auto lm = transform(mmask, mpad), rm_fft = transform(rmask, rpad);
    const double eps = dt.num() == NPY_FLOAT ? std::numeric_limits<float>::epsilon()
                                             : std::numeric_limits<double>::epsilon();
    auto count = np.attr("fmax")(np.attr("rint")(corr(lm, rm_fft)), eps);
    auto lsum = corr(left, rm_fft), rsum = corr(lm, right);
    auto numerator = corr(left, right) - lsum * rsum / count;
    auto lvar = corr(transform(first * first, mpad), rm_fft) - lsum * lsum / count;
    auto rvar = corr(lm, transform(second * second, rpad)) - rsum * rsum / count;
    auto denom = np.attr("sqrt")(np.attr("fmax")(lvar, 0) * np.attr("fmax")(rvar, 0));
    auto valid = np.attr("greater")(denom, nb::float_(1000 * eps) * denom.attr("max")());
    auto values = np.attr("zeros_like")(denom);
    np.attr("divide")(numerator, denom, "out"_a = values, "where"_a = valid);
    np.attr("clip")(values, -1., 1., "out"_a = values);
    values[np.attr("less")(count, nb::float_(overlap) * count.attr("max")())] = nb::float_(0.);
    auto center = np.attr("argwhere")(np.attr("equal")(values, values.attr("max")())).attr("mean")(0);
    auto shift = b::alloc_c_array<double>({ref.ndim()});
    for (Py_ssize_t i = 0; i < ref.ndim(); ++i)
        shift.mutable_data()[i] =
            (double(mov.shape(i)) + ref.shape(i)) / 2. - 1. - nb::cast<double>(center[i]);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    return nb::make_tuple(shift, nan, nan);
}

nb::object periodic_shift(const array& moving, const std::vector<double>& shift) {
    auto np = nb::module_::import_("numpy");
    if (std::all_of(shift.begin(), shift.end(), [](double d) { return std::trunc(d) == d; })) {
        std::vector<Py_ssize_t> offsets, axes(shift.size());
        for (double value : shift)
            offsets.push_back(static_cast<Py_ssize_t>(value));
        std::iota(axes.begin(), axes.end(), 0);
        return np.attr("roll")(moving, offsets, "axis"_a = axes);
    }
    if (moving.dtype().kind() == 'c') {
        auto real = periodic_shift(b::as_array(moving.attr("real")), shift);
        auto imag = periodic_shift(b::as_array(moving.attr("imag")), shift);
        return real + nb::cast(std::complex<double>(0, 1)) * imag;
    }
    auto input = b::as_c_array<double>(moving);
    auto coefficients = b::empty_c_array<double>(input.shape(), int(input.ndim()));
    detail::spline_filter_into(input.data(), coefficients.mutable_data(), shape(input), 3,
                               GaussianBorder::wrap);
    nb::object data = coefficients;
    for (std::size_t axis = 0; axis < shift.size(); ++axis) {
        const double coord = -shift[axis];
        const auto weights = detail::spline_weights(coord, 3);
        const auto first = Py_ssize_t(std::floor(coord)) - 1;
        auto row = np.attr("zeros_like")(data);
        for (int k = 0; k < 4; ++k)
            row += np.attr("roll")(data, -first - k, "axis"_a = axis) * nb::float_(weights[k]);
        data = std::move(row);
    }
    return data;
}

array disambiguated(const array& ref, const array& mov, const array& shift) {
    auto np = nb::module_::import_("numpy");
    auto offsets = nb::cast<std::vector<double>>(shift.attr("tolist")());
    auto moved = periodic_shift(mov, offsets);
    auto out = b::copy_array(shift);
    std::vector<double> positive(offsets.size());
    for (std::size_t i = 0; i < offsets.size(); ++i) {
        positive[i] = std::fmod(offsets[i], double(ref.shape(i)));
        if (positive[i] < 0)
            positive[i] += ref.shape(i);
    }
    // Choose between the two wraparound tiles on each axis. Singleton or
    // constant tiles have no correlation coefficient.
    double best = -1.;
    std::vector<nb::slice> slices;
    std::vector<double> candidate = offsets;
    auto visit = [&](auto&& self, std::size_t axis) -> void {
        if (axis == offsets.size()) {
            auto key = b::sized_tuple(axis);
            for (std::size_t i = 0; i < axis; ++i)
                b::tuple_set_item(key, i, slices[i]);
            auto x = ref[key].attr("ravel")(), y = moved[key].attr("ravel")();
            if (nb::len(x) <= 2)
                return;
            if (!nb::bool_(np.attr("any")(np.attr("not_equal")(x, x[0]))) ||
                !nb::bool_(np.attr("any")(np.attr("not_equal")(y, y[0]))))
                return;
            nb::object value = np.attr("corrcoef")(x, y)[nb::make_tuple(0, 1)].attr("real");
            double score = nb::cast<double>(value);
            if (score > best) {
                best = score;
                for (std::size_t i = 0; i < axis; ++i)
                    out[i] = nb::float_(candidate[i]);
            }
            return;
        }
        auto cut = Py_ssize_t(std::nearbyint(positive[axis]));
        for (bool tail : {false, true}) {
            slices.emplace_back(tail ? cut : 0, tail ? ref.shape(axis) : cut, Py_ssize_t{1});
            candidate[axis] = positive[axis] - (tail ? 0 : ref.shape(axis));
            self(self, axis + 1);
            slices.pop_back();
        }
    };
    visit(visit, 0);
    if (best == -1 && PyErr_WarnEx(PyExc_UserWarning,
                                   "Could not determine real-space shift for a degenerate correlation", 1))
        throw nb::python_error();
    return out;
}

template <class T>
nb::tuple phase(const array& ref, const array& mov, int factor, bool fourier, bool normalized,
                bool disambiguate) {
    auto np = nb::module_::import_("numpy");
    auto dt = dtype::of<T>();
    auto scalar = nb::object(dt.attr("type"));
    PhaseCorrelationResult<T> result{};
    bool accepted = false;
    if (ref.ndim() == 2 && single_precision(ref) == single_precision(mov) &&
        factor <= phase_correlation_max_upsample &&
        (fourier || (ref.dtype().kind() != 'c' && mov.dtype().kind() != 'c'))) {
        PhaseCorrelationOptions options{factor, normalized};
        if (fourier) {
            auto a = b::as_c_array<std::complex<T>>(ref), b = b::as_c_array<std::complex<T>>(mov);
            nb::gil_scoped_release release;
            accepted =
                phase_cross_correlation_fourier(a.data(), b.data(), a.shape(0), a.shape(1), options, result);
        } else {
            auto a = b::as_c_array<T>(ref), b = b::as_c_array<T>(mov);
            nb::gil_scoped_release release;
            accepted = phase_cross_correlation(a.data(), b.data(), a.shape(0), a.shape(1), options, result);
        }
    }
    auto shift = b::alloc_c_array<T>({ref.ndim()});
    nb::object error, angle;
    if (accepted) {
        std::copy_n(result.shift.data(), 2, shift.mutable_data());
        error = scalar(result.error);
        angle = scalar(result.phasediff);
    } else {
        // The SDK's optimized periodic kernel covers real 2-D images and
        // spectra. The same FFT primitives handle arbitrary rank, larger
        // upsampling factors, degenerate peaks and complex spatial data.
        const int complex_type = dtype::num_of<std::complex<T>>();
        auto a = fourier ? contiguous(ref, complex_type) : fft(ref, true);
        auto bfreq = fourier ? contiguous(mov, complex_type) : fft(mov, true);
        auto product = a * bfreq.attr("conj")();
        if (normalized)
            product /= np.attr("maximum")(np.attr("abs")(product), 100 * std::numeric_limits<T>::epsilon());
        auto cc = fft(b::as_array(product), false);
        auto peak_at = [&](const array& data) {
            return nb::tuple(
                np.attr("unravel_index")(np.attr("argmax")(np.attr("abs")(data)), data.attr("shape")));
        };
        auto peak = peak_at(cc);
        for (Py_ssize_t i = 0; i < ref.ndim(); ++i) {
            auto x = nb::cast<Py_ssize_t>(peak[i]);
            shift.mutable_data()[i] = T(x > ref.shape(i) / 2 ? x - ref.shape(i) : x);
        }
        if (factor > 1) {
            const Py_ssize_t region = Py_ssize_t(std::ceil(1.5 * factor)), center = region / 2;
            auto dft = product.attr("conj")();
            for (auto axis = ref.ndim(); axis-- > 0;) {
                const auto offset = double(center) - double(shift.data()[axis]) * factor;
                auto rows = (np.attr("arange")(region) - nb::float_(offset)).attr("reshape")(-1, 1);
                auto frequencies = np.attr("fft").attr("fftfreq")(ref.shape(axis), factor);
                auto exponents =
                    nb::cast(std::complex<double>(0, -2 * std::numbers::pi)) * (rows * frequencies);
                auto kernel = np.attr("exp")(exponents).attr("astype")(product.attr("dtype"));
                dft = np.attr("tensordot")(kernel, dft, "axes"_a = nb::make_tuple(1, -1));
            }
            cc = b::as_array(dft.attr("conj")());
            peak = peak_at(cc);
            for (Py_ssize_t i = 0; i < ref.ndim(); ++i) {
                shift.mutable_data()[i] += T(nb::cast<Py_ssize_t>(peak[i]) - center) / T(factor);
                if (ref.shape(i) == 1)
                    shift.mutable_data()[i] = 0;
            }
        }
        auto energy = [&](const array& s) {
            auto sum = (s * s.attr("conj")()).attr("real").attr("sum")();
            return factor == 1 ? sum / nb::int_(s.size()) : sum;
        };
        auto norm = energy(a) * energy(bfreq);
        nb::object maximum = cc[peak];
        if (nb::bool_(np.attr("isnan")(maximum)) || nb::bool_(np.attr("isnan")(norm)))
            throw nb::value_error("NaN values found in image registration");
        if (nb::cast<double>(norm) == 0.) {
            if (PyErr_WarnEx(PyExc_UserWarning,
                             "Could not determine RMS error between images with zero intensity", 1))
                throw nb::python_error();
            error = scalar(std::numeric_limits<T>::quiet_NaN());
        } else {
            auto ratio = maximum * maximum.attr("conj")() / norm;
            error = scalar(np.attr("sqrt")(np.attr("abs")(nb::float_(1.) - ratio)));
        }
        angle = scalar(np.attr("angle")(maximum));
    }
    array final_shift = shift;
    if (disambiguate)
        final_shift = disambiguated(fourier ? fft(ref, false) : ref, fourier ? fft(mov, false) : mov, shift);
    return nb::make_tuple(final_shift, error, angle);
}

nb::tuple phase_cross(nb::handle reference_image, nb::handle moving_image, int factor, nb::str space,
                      bool disambiguate, nb::handle ref_mask, nb::handle mov_mask, double overlap,
                      nb::handle normalization) {
    auto a = image_array(reference_image), mov = image_array(moving_image);
    if (!ref_mask.is_none() || !mov_mask.is_none())
        return masked_shift(a, mov, ref_mask, mov_mask, overlap);
    if (!a.ndim() || !a.size() || !b::shapes_equal(a, mov))
        throw nb::value_error("images must be nonempty and have the same shape");
    if (factor < 1)
        throw nb::value_error("upsample_factor must be positive");
    auto domain = nb::cast<std::string>(space.attr("lower")());
    if (domain != "real" && domain != "fourier")
        throw nb::value_error("space must be real or fourier");
    const bool normalized = !normalization.is_none();
    if (normalized &&
        (!nb::isinstance<nb::str>(normalization) || nb::cast<std::string>(normalization) != "phase"))
        throw nb::value_error("normalization must be either phase or None");
    if (single_precision(a) && single_precision(mov))
        return phase<float>(a, mov, factor, domain == "fourier", normalized, disambiguate);
    return phase<double>(a, mov, factor, domain == "fourier", normalized, disambiguate);
}

struct FlowOptions {
    bool ilk, gaussian, prefilter;
    int radius, warps, iterations;
    double attachment, tightness, tol;
};

array smooth(const array& a, const std::vector<double>& weights, GaussianBorder border) {
    auto in = contiguous(a, a.dtype().num());
    auto out = b::empty_c_array(a.dtype(), a.shape(), int(a.ndim()));
    auto dims = shape(a);
    const auto type = a.dtype().num() == NPY_FLOAT ? PixelType::float32 : PixelType::float64;
    gaussian_nd_uniform_into(in.data(), out.mutable_data(), type, type, dims.data(), dims.size(),
                             weights.data(), weights.size(), border, 0., true);
    return out;
}

std::vector<double> gaussian_weights(double sigma) {
    int radius = int(4 * sigma + 0.5);
    std::vector<double> weights(2 * std::size_t(radius) + 1);
    for (int i = -radius; i <= radius; ++i)
        weights[i + radius] = std::exp(-.5 * (double(i) / sigma) * (double(i) / sigma));
    double sum = std::accumulate(weights.begin(), weights.end(), 0.);
    for (auto& w : weights)
        w /= sum;
    return weights;
}

array pyramid_level(const array& a) {
    const auto dims = shape(a);
    auto smoothed = smooth(a, gaussian_weights(2. / 3), GaussianBorder::reflect);
    auto next = dims;
    for (auto& extent : next)
        extent = (extent + 1) / 2;
    std::vector<Py_ssize_t> sizes(next.begin(), next.end());
    array out(a.dtype(), sizes);
    const auto type = a.dtype().num() == NPY_FLOAT ? PixelType::float32 : PixelType::float64;
    detail::zoom_typed_into(smoothed.data(), out.mutable_data(), type, dims, next,
                            {1, GaussianBorder::mirror});
    return out;
}

array expand_flow(const array& flow, const array& target) {
    auto np = nb::module_::import_("numpy");
    nb::object out = flow;
    std::vector<double> scale;
    for (Py_ssize_t axis = 0; axis < target.ndim(); ++axis) {
        const auto length = target.shape(axis), old = flow.shape(axis + 1);
        auto coordinates = b::alloc_c_array<std::intptr_t>({length});
        for (Py_ssize_t i = 0; i < length; ++i)
            coordinates.mutable_data()[i] =
                length == 1 ? 0 : Py_ssize_t(.5 + double(i) * (old - 1) / (length - 1));
        out = np.attr("take")(out, coordinates, "axis"_a = axis + 1);
        scale.push_back(double(length) / old);
    }
    std::vector<Py_ssize_t> dims(target.ndim() + 1, 1);
    dims[0] = target.ndim();
    return b::as_array(out * np.attr("array")(scale, "dtype"_a = flow.dtype()).attr("reshape")(dims));
}

array median_flow(const array& flow) {
    auto out = b::empty_c_array(flow.dtype(), flow.shape(), int(flow.ndim()));
    Shape spatial(flow.shape() + 1, flow.shape() + flow.ndim()), window(spatial.size(), 3);
    std::vector<Shape> coords{Shape{}};
    for (std::size_t i = 0; i < spatial.size(); ++i) {
        std::vector<Shape> next;
        for (auto pos : coords) {
            pos.push_back(0);
            for (std::size_t k = 0; k < 3; ++k) {
                pos.back() = k;
                next.push_back(pos);
            }
        }
        coords = std::move(next);
    }
    auto packed = contiguous(flow, flow.dtype().num());
    auto type = flow.dtype().num() == NPY_FLOAT ? PixelType::float32 : PixelType::float64;
    for (Py_ssize_t i = 0; i < flow.shape(0); ++i)
        median_filter_into(packed.data(i), out.mutable_data(i), type, type, spatial, window, coords,
                           coords.size() / 2, GaussianBorder::reflect, 0.);
    return out;
}

// Multilinear sampling of an N-D displacement field. The SDK's specialized
// 2-D solvers do their own warping and use this path only upon refusal.
template <class T> array warp_flow(const array& moving, const array& flow) {
    auto img = b::as_c_array<T>(moving), displacement = b::as_c_array<T>(flow);
    auto output = b::empty_c_array<T>(img.shape(), int(img.ndim()));
    const auto rank = img.ndim(), count = img.size();
    std::vector<Py_ssize_t> strides(rank), offsets(rank);
    std::vector<double> fractions(rank);
    for (Py_ssize_t i = 0; i < rank; ++i)
        strides[i] = img.strides(i) / sizeof(T);
    for (Py_ssize_t p = 0; p < count; ++p) {
        Py_ssize_t base = 0;
        for (Py_ssize_t i = 0; i < rank; ++i) {
            auto pos = T((p / strides[i]) % img.shape(i)) + displacement.data()[i * count + p];
            if (!std::isfinite(pos))
                throw nb::value_error("optical flow produced a nonfinite coordinate");
            double x = std::clamp(double(pos), 0., double(img.shape(i) - 1));
            auto lower = Py_ssize_t(x);
            base += lower * strides[i];
            offsets[i] = lower + 1 < img.shape(i) ? strides[i] : 0;
            fractions[i] = x - lower;
        }
        double value = 0;
        auto sample = [&](auto&& self, Py_ssize_t axis, Py_ssize_t index, double weight) -> void {
            if (axis == rank) {
                value += weight * img.data()[index];
                return;
            }
            self(self, axis + 1, index, weight * (1 - fractions[axis]));
            if (fractions[axis])
                self(self, axis + 1, index + offsets[axis], weight * fractions[axis]);
        };
        sample(sample, 0, base, 1.);
        output.mutable_data()[p] = T(value);
    }
    return output;
}

nb::tuple axis_slice(Py_ssize_t rank, Py_ssize_t axis, bool tail) {
    auto key = b::sized_tuple(rank);
    for (Py_ssize_t i = 0; i < rank; ++i) {
        auto all = nb::slice(nb::none(), nb::none(), nb::none());
        if (i == axis)
            all = tail ? nb::slice(nb::int_(1), nb::none(), nb::none())
                       : nb::slice(nb::none(), nb::int_(-1), nb::none());
        b::tuple_set_item(key, i, all);
    }
    return key;
}

array solve_level(const array& reference, const array& moving, array flow, const FlowOptions& opt) {
    auto np = nb::module_::import_("numpy");
    const auto rank = reference.ndim();
    std::vector<double> weights;
    nb::object tensor, rhs, projection, gradient_buffer;
    if (opt.ilk) {
        auto width = 2 * opt.radius + 1;
        weights = opt.gaussian ? gaussian_weights(width / 4.) : std::vector<double>(width, 1. / width);
        tensor = np.attr("empty")(reference.attr("shape") + nb::make_tuple(rank, rank),
                                  "dtype"_a = reference.dtype());
        rhs = np.attr("empty")(reference.attr("shape") + nb::make_tuple(rank, 1),
                               "dtype"_a = reference.dtype());
    } else {
        projection = np.attr("zeros")(nb::make_tuple(rank, rank) + reference.attr("shape"),
                                      "dtype"_a = reference.dtype());
        gradient_buffer = np.attr("zeros_like")(flow);
    }
    nb::object previous = flow;
    for (int warp = 0; warp < opt.warps; ++warp) {
        if (opt.prefilter)
            flow = median_flow(flow);
        auto warped = reference.dtype().num() == NPY_FLOAT ? warp_flow<float>(moving, flow)
                                                           : warp_flow<double>(moving, flow);
        auto gradients = np.attr("gradient")(warped);
        auto grad = rank == 1 ? np.attr("expand_dims")(gradients, 0) : np.attr("stack")(gradients);
        if (opt.ilk) {
            auto residual = (grad * flow).attr("sum")(0) + reference - warped;
            for (Py_ssize_t i = 0; i < rank; ++i) {
                for (Py_ssize_t j = i; j < rank; ++j) {
                    auto term = smooth(b::as_array(grad[i] * grad[j]), weights, GaussianBorder::mirror);
                    tensor[nb::make_tuple(nb::ellipsis(), i, j)] = term;
                    if (j != i)
                        tensor[nb::make_tuple(nb::ellipsis(), j, i)] = term;
                }
                rhs[nb::make_tuple(nb::ellipsis(), i, 0)] =
                    smooth(b::as_array(grad[i] * residual), weights, GaussianBorder::mirror);
            }
            auto singular = np.attr("less")(np.attr("abs")(np.attr("linalg").attr("det")(tensor)), 1e-14);
            tensor[singular] = np.attr("eye")(rank, "dtype"_a = reference.dtype());
            rhs[singular] = nb::int_(0);
            auto solution = np.attr("linalg").attr("solve")(tensor, rhs);
            flow = b::as_array(np.attr("moveaxis")(solution[nb::make_tuple(nb::ellipsis(), 0)], -1, 0));
        } else {
            auto squared = (grad * grad).attr("sum")(0);
            squared[np.attr("equal")(squared, 0)] = nb::int_(1);
            auto baseline = warped - reference - (grad * flow).attr("sum")(0);
            const nb::float_ dt(.5 / rank), f0(opt.attachment * opt.tightness), f1(.5 / rank / opt.tightness);
            for (int it = 0; it < opt.iterations; ++it) {
                auto rho = baseline + (grad * flow).attr("sum")(0);
                auto small = np.attr("less_equal")(np.attr("abs")(rho), f0 * squared);
                auto factor = np.attr("where")(small, rho / squared, f0 * np.attr("sign")(rho));
                nb::object working = flow;
                working -= factor * grad;
                flow = b::copy_array(flow);
                for (Py_ssize_t i = 0; i < rank; ++i) {
                    nb::object proj = projection[i], auxiliary = working[i];
                    for (int step = 0; step < 2; ++step) {
                        for (Py_ssize_t ax = 0; ax < rank; ++ax)
                            gradient_buffer[ax][axis_slice(rank, ax, false)] =
                                np.attr("diff")(flow[i], "axis"_a = ax);
                        auto norm = np.attr("sqrt")((gradient_buffer * gradient_buffer).attr("sum")(0)) * f1 +
                                    nb::float_(1.);
                        proj -= dt * gradient_buffer;
                        proj /= norm;
                        auto divergence = -proj.attr("sum")(0);
                        for (Py_ssize_t ax = 0; ax < rank; ++ax) {
                            auto tail = axis_slice(rank, ax, true);
                            divergence[tail] = divergence[tail] + proj[ax][axis_slice(rank, ax, false)];
                        }
                        flow[i] = auxiliary + divergence;
                    }
                }
            }
            auto delta = previous - flow;
            if (nb::cast<double>((delta * delta).attr("sum")()) < opt.tol * reference.size())
                break;
            previous = flow;
        }
    }
    return flow;
}

array optical_flow(nb::handle left, nb::handle right, const dtype& dt, const FlowOptions& opt) {
    if ((dt.num() != NPY_FLOAT && dt.num() != NPY_DOUBLE) || !b::is_native_byteorder(dt))
        throw nb::value_error("dtype must be float32 or float64");
    auto a = image_array(left), mov = image_array(right);
    if (!b::shapes_equal(a, mov))
        throw nb::value_error("Input images should have the same shape");
    if (!a.ndim() || std::any_of(a.shape(), a.shape() + a.ndim(), [](auto n) { return n < 2; }))
        throw nb::value_error("optical flow needs at least two samples along every axis");
    if (opt.radius < 0 || opt.radius > (std::numeric_limits<int>::max() - 1) / 2 || opt.warps < 0 ||
        opt.iterations < 0 || !(opt.attachment > 0 && opt.tightness > 0 && opt.tol >= 0) ||
        !std::isfinite(opt.attachment) || !std::isfinite(opt.tightness) || !std::isfinite(opt.tol))
        throw nb::value_error("invalid optical flow parameters");
    a = contiguous(b::as_array(convert(a, dt.num(), false)), dt.num());
    mov = contiguous(b::as_array(convert(mov, dt.num(), false)), dt.num());
    auto finite = [&]<class T>() {
        nb::gil_scoped_release release;
        auto valid = [](const array& image) {
            const auto* values = static_cast<const T*>(image.data());
            return std::all_of(values, values + image.size(), [](T x) { return std::isfinite(x); });
        };
        return valid(a) && valid(mov);
    };
    if (!(dt.num() == NPY_FLOAT ? finite.operator()<float>() : finite.operator()<double>()))
        throw nb::value_error("optical flow requires finite input images");
    if (a.ndim() == 2) {
        array out(dt, {2, a.shape(0), a.shape(1)});
        auto solve = [&]<class T>() {
            const auto* ref = static_cast<const T*>(a.data());
            const auto* target = static_cast<const T*>(mov.data());
            auto* flow = static_cast<T*>(out.mutable_data());
            nb::gil_scoped_release release;
            if (opt.ilk)
                return optical_flow_ilk_into(ref, target, flow, a.shape(0), a.shape(1), opt.radius, opt.warps,
                                             opt.gaussian, opt.prefilter);
            optical_flow_tvl1_into(ref, target, flow, a.shape(0), a.shape(1), opt.attachment, opt.tightness,
                                   opt.warps, opt.iterations, opt.tol, opt.prefilter);
            return true;
        };
        if (dt.num() == NPY_FLOAT ? solve.operator()<float>() : solve.operator()<double>())
            return out;
    }
    std::vector<std::pair<array, array>> layers{{a, mov}};
    while (layers.size() < 10 && *std::min_element(a.shape(), a.shape() + a.ndim()) > 32) {
        a = pyramid_level(a);
        mov = pyramid_level(mov);
        layers.emplace_back(a, mov);
    }
    auto np = nb::module_::import_("numpy");
    auto flow = b::as_array(np.attr("zeros")(nb::make_tuple(a.ndim()) + a.attr("shape"), "dtype"_a = dt));
    for (auto layer = layers.rbegin(); layer != layers.rend(); ++layer) {
        if (layer != layers.rbegin())
            flow = expand_flow(flow, layer->first);
        flow = solve_level(layer->first, layer->second, flow, opt);
    }
    return flow;
}
} // namespace

void bind_api_registration(nb::module_& m) {
    auto sub = m.def_submodule("registration");
    sub.attr("__file__") = nb::none();
    auto single = nb::module_::import_("numpy").attr("float32");
    sub.def("phase_cross_correlation", &phase_cross, "reference_image"_a, "moving_image"_a, nb::kw_only(),
            "upsample_factor"_a = 1, "space"_a = "real", "disambiguate"_a = false,
            "reference_mask"_a = nb::none(), "moving_mask"_a = nb::none(), "overlap_ratio"_a = 0.3,
            "normalization"_a = "phase");
    sub.def(
        "optical_flow_ilk",
        [](nb::handle a, nb::handle b, int radius, int warps, bool gaussian, bool prefilter,
           const dtype& dt) {
            return optical_flow(a, b, dt, {true, gaussian, prefilter, radius, warps, 0, 1., 1., 0.});
        },
        "reference_image"_a, "moving_image"_a, nb::kw_only(), "radius"_a = 7, "num_warp"_a = 10,
        "gaussian"_a = false, "prefilter"_a = false, "dtype"_a = single);
    sub.def(
        "optical_flow_tvl1",
        [](nb::handle a, nb::handle b, double attachment, double tightness, int warps, int iters, double tol,
           bool prefilter, const dtype& dt) {
            return optical_flow(a, b, dt,
                                {false, false, prefilter, 0, warps, iters, attachment, tightness, tol});
        },
        "reference_image"_a, "moving_image"_a, nb::kw_only(), "attachment"_a = 15, "tightness"_a = 0.3,
        "num_warp"_a = 5, "num_iter"_a = 10, "tol"_a = 1e-4, "prefilter"_a = false, "dtype"_a = single);
    nb::list names;
    for (const char* name : {"phase_cross_correlation", "optical_flow_ilk", "optical_flow_tvl1"})
        names.append(name);
    bind_optical_flow_registration(sub, names);
    bind_ecc_registration(sub, names);
    bind_nonrigid_registration(sub, names);
    sub.attr("__all__") = nb::tuple(names);
}
