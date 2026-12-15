#include "bind_api_transform.hpp"
#include "execution.hpp"
#include <iterator>

namespace transform_api {
namespace {
array gaussian(array a, const std::vector<double>& sigmas, int mode, Obj cval) {
    nb::list kernels;
    Shape axes, modes;
    for (size_t i = 0; i < sigmas.size(); ++i) {
        double sigma = sigmas[i];
        if (sigma <= 1e-15)
            continue;
        auto radius = extent(4 * sigma + .5);
        if (radius > INT_MAX / 2)
            throw nb::value_error("Gaussian kernel too large");
        auto kernel = alloc_c_array<double>({2 * radius + 1});
        for (auto j = -radius; j <= radius; ++j)
            kernel.mutable_data()[j + radius] = std::exp(-.5 / (sigma * sigma) * double(j * j));
        double sum = number(kernel.attr("sum")());
        for (int j = 0; j < kernel.size(); ++j)
            kernel.mutable_data()[j] /= sum;
        kernels.append(kernel);
        axes.push_back(i);
        modes.push_back(mode);
    }
    if (a.dtype().num() == NPY_HALF) {
        if (!axes.empty())
            throw std::runtime_error("array type dtype('float16') not supported");
        return a;
    }
    return nb::cast<array>(
        core().attr("resize_gaussian_raw")(a, kernels, axes, modes, axes.empty() ? 0. : number(cval)));
}

void nan_warning() { warn("All-NaN slice encountered", PyExc_RuntimeWarning); }

void clip_output(array image, array out, int mode, Obj cval) {
    auto range = core().attr("resize_range")(image);
    Obj low = range[0], high = range[1];
    bool nan = nb::cast<bool>(range[2]), valid = nb::cast<bool>(range[3]);
    if (nan && !valid) {
        nan_warning();
        nan_warning();
    }
    if (mode == 1) {
        double c = number(cval);
        if (!(number(low) <= c && c <= number(high))) {
            auto outer = core().attr("resize_range")(out);
            if (nan && !nb::cast<bool>(outer[3]))
                nan_warning();
            if ((nan || !nb::cast<bool>(outer[2])) && number(outer[0]) <= c && c <= number(outer[1])) {
                Obj bound = as_array(image.dtype().attr("type")(cval));
                if (c < number(low))
                    low = bound;
                if (c > number(high))
                    high = bound;
            }
        }
    }
    core().attr("resize_clip")(out, low, high, 2);
}

Obj resize(Obj image, Obj output_shape, Obj order, std::string mode, Obj cval, bool clip, bool preserve,
           Obj aa, Obj sigma) {
    auto a = as_array(image);
    Shape target;
    for (nb::handle n : output_shape)
        target.push_back(extent(std::nearbyint(number(n))));
    if (target.size() > size_t(a.ndim())) {
        auto dims = shape_of(a);
        dims.resize(target.size(), 1);
        a = nb::cast<array>(a.attr("reshape")(tuple_of(dims)));
    } else if (std::ssize(target) + 1 == a.ndim())
        target.push_back(a.shape(a.ndim() - 1));
    else if (std::ssize(target) < a.ndim())
        throw nb::value_error("output_shape length cannot be smaller than the image number of dimensions");
    auto dt = a.dtype();
    if (!strchr("biuf", dt.kind()) || dt.itemsize() > 8)
        throw nb::type_error("expected a real image");
    bool boolean = dt.kind() == 'b';
    double degree = order.is_none() ? (boolean ? 0. : 1.) : number(order);
    bool shrinking = false, identity = true;
    std::vector<double> sigmas;
    for (size_t i = 0; i < target.size(); ++i) {
        shrinking |= target[i] < a.shape(i);
        identity &= target[i] == a.shape(i);
        sigmas.push_back(std::max(0., (double(a.shape(i)) / target[i] - 1) / 2));
    }
    bool antialias = aa.is_none() ? !boolean && !(strchr("iu", dt.kind()) && degree == 0) && shrinking
                                  : nb::cast<bool>(aa);
    if (boolean && antialias)
        throw nb::value_error("anti_aliasing must be False for boolean images");
    if (degree < 0 || degree > 5)
        throw nb::value_error("Spline interpolation order has to be in the range 0-5.");
    if (boolean && degree != 0)
        throw nb::value_error(
            "Input image dtype is bool. Interpolation is not defined with bool data type. Please set order "
            "to 0 or explicitly cast input image to another data type.");
    if (dt.num() == NPY_HALF && is_native_byteorder(dt))
        a = floating(a, true);
    if (degree > 0 && a.dtype().kind() != 'f') {
        if (!preserve && !a.ndim() && dt.kind() == 'i')
            throw nb::type_error("return arrays must be of ArrayType");
        a = floating(a, preserve);
    } else if (degree > 0 && a.dtype().num() == NPY_HALF && preserve)
        a = nb::cast<array>(a.attr("astype")(dtype::of<double>()));
    int code = border(mode);
    auto filtered = a;
    if (antialias) {
        if (!sigma.is_none()) {
            auto s = real_points(sigma);
            if (s.size() != 1 && s.size() != std::ssize(sigmas))
                throw nb::value_error("invalid anti_aliasing_sigma shape");
            bool up = false;
            for (size_t i = 0; i < sigmas.size(); ++i) {
                sigmas[i] = s.data()[s.size() == 1 ? 0 : i];
                if (sigmas[i] < 0)
                    throw nb::value_error(
                        "Anti-aliasing standard deviation must be greater than or equal to zero");
                up |= sigmas[i] > 0 && target[i] >= a.shape(i);
            }
            if (up)
                warn("Anti-aliasing standard deviation greater than zero but not down-sampling along all "
                     "axes");
        }
        filtered = gaussian(a, sigmas, code, cval);
    }
    if (!a.ndim())
        throw std::runtime_error("input and output rank must be > 0");
    if (identity && a.dtype().num() == NPY_HALF) {
        auto result = core().attr("resize_half_identity")(a, clip, 1);
        if (clip && nb::cast<bool>(result[3]) && !nb::cast<bool>(result[4])) {
            nan_warning();
            nan_warning();
            if (code == 1)
                nan_warning();
        }
        return result[0];
    }
    if (!identity && degree > 1 && degree < 2)
        throw std::runtime_error("spline order not supported");
    int kernel_order = identity ? 0 : order.is_none() ? int(degree) : int(index(order));
    auto out = nb::cast<array>(core().attr("resize_zoom_typed")(
        filtered, target, kernel_order, code, identity ? 0. : number(cval), false, identity, true));
    if (clip)
        clip_output(a, out, code, cval);
    return out;
}

// Boundaries of pixel cells in the input coordinate system. With grid_mode
// disabled the outer pixels are half cells centered on the end points.
double boundary(Py_ssize_t i, Py_ssize_t cells, Py_ssize_t source, bool grid) {
    if (grid)
        return double(i) * source / cells;
    if (i == 0)
        return 0;
    if (i == cells)
        return double(source - 1);
    return (double(i) - .5) * (source - 1) / (cells - 1);
}

template <class T> array area_axis(array a, int axis, Py_ssize_t size, bool grid) {
    auto src = as_c_array<T>(a);
    auto shape = shape_of(src);
    auto old = shape[axis];
    shape[axis] = size;
    auto out = alloc_c_array<T>(shape);
    if (!out.size())
        return out;
    if (!old || (!grid && old == 1))
        throw nb::value_error("undefined area for an empty or zero-width input axis");
    Py_ssize_t inner = 1;
    for (size_t i = axis + 1; i < shape.size(); ++i)
        inner *= shape[i];
    auto outer = out.size() / inner / size;
    std::vector<double> lo_vec(static_cast<size_t>(size)), hi_vec(static_cast<size_t>(size));
    std::vector<Py_ssize_t> first_vec(static_cast<size_t>(size));
    Py_ssize_t first = 0;
    for (Py_ssize_t dest = 0; dest < size; ++dest) {
        double lo = boundary(dest, size, old, grid), hi = boundary(dest + 1, size, old, grid);
        while (first + 1 < old && boundary(first + 1, old, old, grid) <= lo)
            ++first;
        lo_vec[size_t(dest)] = lo;
        hi_vec[size_t(dest)] = hi;
        first_vec[size_t(dest)] = first;
    }
    const T* src_ptr = src.data();
    T* out_ptr = out.mutable_data();
    const auto compute_row = [&](Py_ssize_t k, Py_ssize_t dest) {
        const double lo = lo_vec[size_t(dest)], hi = hi_vec[size_t(dest)];
        const Py_ssize_t j0 = first_vec[size_t(dest)];
        auto* target = out_ptr + (k * size + dest) * inner;
        std::fill_n(target, inner, T(0));
        for (auto j = j0; j < old; ++j) {
            double left = boundary(j, old, old, grid);
            if (left >= hi)
                break;
            double right = boundary(j + 1, old, old, grid);
            T weight = T((std::min(right, hi) - std::max(left, lo)) / (hi - lo));
            const auto* pixels = src_ptr + (k * old + j) * inner;
            for (Py_ssize_t u = 0; u < inner; ++u)
                target[u] += weight * pixels[u];
        }
    };
    const auto work = std::size_t(out.size()) * std::max<std::size_t>(1, std::size_t(old) / std::size_t(size));
    const int workers = slimcv::detail::active_workers(work);
    nb::gil_scoped_release release;
    if (workers <= 1) {
        for (Py_ssize_t dest = 0; dest < size; ++dest)
            for (Py_ssize_t k = 0; k < outer; ++k)
                compute_row(k, dest);
    } else if (outer >= 4 * workers) {
        slimcv::detail::partition(std::size_t(outer), workers, [&](std::size_t k_begin, std::size_t k_end, std::size_t) {
            for (Py_ssize_t dest = 0; dest < size; ++dest)
                for (auto k = Py_ssize_t(k_begin); k < Py_ssize_t(k_end); ++k)
                    compute_row(k, dest);
        });
    } else {
        const std::size_t total_rows = std::size_t(outer) * std::size_t(size);
        slimcv::detail::partition(total_rows, workers, [&](std::size_t begin, std::size_t end, std::size_t) {
            for (std::size_t row = begin; row < end; ++row)
                compute_row(Py_ssize_t(row / std::size_t(size)), Py_ssize_t(row % std::size_t(size)));
        });
    }
    return out;
}

Obj local_resize(Obj image, Shape target, bool grid, bool preserve, Obj axis) {
    auto a = input(image);
    if (a.ndim() == 0)
        throw nb::value_error("expected an image with spatial dimensions");
    int ch = axis.is_none() ? -1 : int(normalize_axis(index(axis), a.ndim()));
    if (std::ssize(target) == a.ndim() - 1) {
        if (ch < 0)
            target.push_back(a.shape(a.ndim() - 1));
        else
            target.insert(target.begin() + ch, a.shape(ch));
    }
    if (std::ssize(target) < a.ndim() || (ch >= 0 && std::ssize(target) != a.ndim()))
        throw nb::value_error("output shape does not match image rank");
    if (ch >= 0 && target[ch] != a.shape(ch))
        throw nb::value_error(
            "Cannot reshape along the channel_axis. Use channel_axis=None to reshape along all axes.");
    if (std::ssize(target) > a.ndim()) {
        auto shape = shape_of(a);
        shape.resize(target.size(), 1);
        a = nb::cast<array>(a.attr("reshape")(tuple_of(shape)));
    }
    for (auto n : target)
        if (n <= 0)
            throw nb::value_error("output dimensions must be positive");
    if (grid && ch < 0 && a.ndim() == 2 && is_exact_ndarray(a) && is_aligned_c(a) &&
        is_native_byteorder(a.dtype()) && !has_metadata(a.dtype()) &&
        (a.dtype().num() == NPY_UINT8 || a.dtype().num() == NPY_UINT16) &&
        std::min(a.shape(0), a.shape(1)) >= 16 && std::max(a.shape(0), a.shape(1)) <= 2048 &&
        target[0] <= a.shape(0) && target[1] <= a.shape(1)) {
        auto out = core().attr("resize_local_mean_bounded")(a, target[0], target[1], preserve);
        if (!out.is_none())
            return out;
    }
    a = floating(a, preserve);
    for (int i = 0; i < a.ndim(); ++i)
        if (a.shape(i) != target[i])
            a = a.dtype().num() == NPY_FLOAT ? area_axis<float>(a, i, target[i], grid)
                                             : area_axis<double>(a, i, target[i], grid);
    return a;
}

struct Pyramid {
    array current;
    Obj order, cval;
    std::string mode;
    double scale, sigma;
    int axis, layer, max_layer;
    bool laplacian;
    Obj source;
    bool preserve;
    bool closed = false;
    Obj next() {
        if (closed)
            throw nb::stop_iteration();
        closed = true;
        if (!current.is_valid()) {
            current = floating(input(source), preserve);
            source = nb::none();
            if (laplacian && max_layer == -1) {
                Py_ssize_t largest = 1;
                for (int i = 0; i < current.ndim(); ++i)
                    if (i != axis)
                        largest = std::max(largest, current.shape(i));
                max_layer = int(extent(std::ceil(std::log(double(largest)) / std::log(scale))));
            }
        }
        if (max_layer >= 0 && layer > max_layer)
            throw nb::stop_iteration();
        if (layer > 0) {
            auto shape = shape_of(current), target = shape;
            for (size_t i = 0; i < target.size(); ++i)
                if (int(i) != axis)
                    target[i] = extent(std::ceil(shape[i] / scale));
            if (shape == target && (!laplacian || max_layer < 0))
                throw nb::stop_iteration();
            if (!laplacian)
                current = smooth(current);
            current = nb::cast<array>(resize(current, tuple_of(target), order, mode, cval, true, true,
                                             nb::bool_(false), nb::none()));
        }
        ++layer;
        if (!laplacian) {
            closed = false;
            return current;
        }
        auto image = current;
        current = smooth(image);
        auto residual = image - current;
        closed = false;
        return residual;
    }
    array smooth(array a) const {
        std::vector<double> sigmas(a.ndim(), sigma);
        if (axis >= 0)
            sigmas[axis] = 0.;
        // Pyramid smoothing uses ndimage reflect (half-sample symmetric).
        int code = mode == "reflect" ? 0 : mode == "mirror" ? 3 : mode == "nearest" ? 2 : border(mode);
        return gaussian(a, sigmas, code, cval);
    }
};
Pyramid pyramid(Obj image, int max_layer, double scale, Obj sigma, Obj order, std::string mode, Obj cval,
                bool preserve, Obj axis, bool laplacian) {
    if (!(scale > 1) || !std::isfinite(scale))
        throw nb::value_error("scale factor must be greater than 1");
    int ch = axis.is_none() ? -1 : int(normalize_axis(index(axis), as_array(image).ndim()));
    return {array(), order, cval,      mode,      scale, sigma.is_none() ? scale / 3 : number(sigma),
            ch,      0,     max_layer, laplacian, image, preserve};
}
} // namespace

void bind_resampling(nb::module_& t) {
    t.def("resize", &resize, "image"_a, "output_shape"_a, "order"_a = nb::none(), "mode"_a = "reflect",
          "cval"_a = 0, "clip"_a = true, "preserve_range"_a = false, "anti_aliasing"_a = nb::none(),
          "anti_aliasing_sigma"_a = nb::none());
    t.def(
        "rescale",
        [](Obj image, Obj scale, Obj order, std::string mode, Obj cval, bool clip, bool preserve, Obj aa,
           Obj sigma, Obj axis) {
            auto a = as_array(image);
            if (PyTuple_Check(axis.ptr()) || PyList_Check(axis.ptr())) {
                if (nb::len(axis) != 1)
                    throw nb::value_error("only a single channel axis is currently supported");
                axis = axis[0];
            }
            int ch = axis.is_none() ? -1 : int(normalize_axis(index(axis), a.ndim()));
            if (ch >= 0 && ch != a.ndim() - 1)
                a = move_axis(a, ch, int(a.ndim() - 1));
            auto target = shape_of(a);
            auto spatial = a.ndim() - (ch >= 0);
            auto s = real_points(scale);
            if (s.size() != 1 && s.size() != spatial)
                throw nb::value_error("Supply a single scale, or one value per spatial axis");
            for (int i = 0; i < spatial; ++i) {
                auto factor = s.data()[s.size() == 1 ? 0 : i];
                if (!std::isfinite(factor))
                    throw nb::value_error("scale must be finite");
                target[i] = extent(std::max(1., std::nearbyint(target[i] * factor)));
            }
            auto result = resize(a, tuple_of(target), order, mode, cval, clip, preserve, aa, sigma);
            return ch >= 0 && ch != a.ndim() - 1 ? Obj(move_axis(as_array(result), int(a.ndim() - 1), ch))
                                                 : result;
        },
        "image"_a, "scale"_a, "order"_a = nb::none(), "mode"_a = "reflect", "cval"_a = 0, "clip"_a = true,
        "preserve_range"_a = false, "anti_aliasing"_a = nb::none(), "anti_aliasing_sigma"_a = nb::none(),
        nb::kw_only(), "channel_axis"_a = nb::none());
    t.def("resize_local_mean", &local_resize, "image"_a, "output_shape"_a, "grid_mode"_a = true,
          "preserve_range"_a = false, nb::kw_only(), "channel_axis"_a = nb::none());
    nb::class_<Pyramid>(t, "_Pyramid")
        .def(
            "__iter__", [](Pyramid& p) -> Pyramid& { return p; }, nb::rv_policy::reference_internal)
        .def("__next__", &Pyramid::next);
    for (bool lap : {false, true})
        t.def(
            lap ? "pyramid_laplacian" : "pyramid_gaussian",
            [lap](Obj image, int limit, double scale, Obj sigma, Obj order, std::string mode, Obj cval,
                  bool preserve, Obj axis) {
                return pyramid(image, limit, scale, sigma, order, mode, cval, preserve, axis, lap);
            },
            "image"_a, "max_layer"_a = -1, "downscale"_a = 2, "sigma"_a = nb::none(), "order"_a = 1,
            "mode"_a = "reflect", "cval"_a = 0, "preserve_range"_a = false, nb::kw_only(),
            "channel_axis"_a = nb::none());
    for (bool expand : {false, true})
        t.def(
            expand ? "pyramid_expand" : "pyramid_reduce",
            [expand](Obj image, double scale, Obj sigma, Obj order, std::string mode, Obj cval,
                     bool preserve, Obj axis) {
                auto p = pyramid(image, 1, scale, sigma, order, mode, cval, preserve, axis, false);
                p.current = floating(input(image), preserve);
                auto target = shape_of(p.current);
                for (size_t i = 0; i < target.size(); ++i)
                    if (int(i) != p.axis)
                        target[i] = extent(std::ceil(expand ? target[i] * scale : target[i] / scale));
                auto a = expand ? p.current : p.smooth(p.current);
                auto out = nb::cast<array>(resize(a, tuple_of(target), order, mode, cval, true, true,
                                                  nb::bool_(false), nb::none()));
                return expand ? p.smooth(out) : out;
            },
            "image"_a, nb::arg(expand ? "upscale" : "downscale") = 2, "sigma"_a = nb::none(), "order"_a = 1,
            "mode"_a = "reflect", "cval"_a = 0, "preserve_range"_a = false, nb::kw_only(),
            "channel_axis"_a = nb::none());
}
} // namespace transform_api
