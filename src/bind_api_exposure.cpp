#include "bind_api_common.hpp"
#include "bind_pixel_type.hpp"
#include "slimcv/alpha.hpp"
#include "slimcv/clahe.hpp"
#include "slimcv/contrast.hpp"
#include "slimcv/histogram_matching.hpp"
#include "slimcv/image.hpp"
#include "slimcv/perceptual.hpp"
#include "slimcv/threshold.hpp"

#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <algorithm>
#include <cmath>
#include <limits>

namespace nb = nanobind;
namespace b = slimcv::bindings;
using namespace nb::literals;
using b::array;
using b::dtype;

namespace slimcv::api {
array image_array(nb::handle);
array contiguous(const array&, int);
nb::tuple limits(const dtype&, bool);
nb::object convert(const array&, int, bool);
} // namespace slimcv::api

namespace {
using namespace slimcv;
using namespace slimcv::api;

dtype float_dtype(const array& a) {
    return a.dtype().kind() == 'f' && a.itemsize() <= 4 ? dtype::of<float>() : dtype::of<double>();
}

array allocate(const array& a, const dtype& dt) { return b::empty_c_array(dt, a.shape(), int(a.ndim())); }

array astype(const array& a, const dtype& dt) { return b::as_array(a.attr("astype")(dt, "copy"_a = false)); }

void warn(PyObject* category, const char* message) {
    if (PyErr_WarnEx(category, message, 1))
        throw nb::python_error();
}

void color_warning(const array& a) {
    if (a.ndim() == 3 && a.shape(2) < 4)
        warn(PyExc_UserWarning,
             "This might be a color image. The histogram will be computed on the flattened image. "
             "You can instead apply this function to each color channel, or set channel_axis.");
}

double scalar(nb::handle v) {
    auto result = PyFloat_AsDouble(v.ptr());
    if (PyErr_Occurred())
        throw nb::python_error();
    return result;
}

nb::object adjust(nb::handle image, ExposureTransform op, double parameter, double gain, bool inv) {
    auto a = image_array(image);
    if (op == ExposureTransform::gamma && parameter < 0)
        throw nb::value_error("Gamma should be a non-negative real number.");
    auto np = nb::module_::import_("numpy");
    int type = a.dtype().num();
    const bool direct = std::isfinite(parameter) && std::isfinite(gain) && gain >= 0 &&
                        !(type == NPY_UINT8 && op == ExposureTransform::log && gain > 1);
    if (direct && (type == NPY_UINT8 || type == NPY_FLOAT || type == NPY_DOUBLE)) {
        auto run = [&]<class T>() -> nb::object {
            auto input = b::as_c_array<T>(a);
            auto out = allocate(a, dtype::of<T>());
            if (input.size()) {
                nb::gil_scoped_release release;
                exposure_into(input.data(), static_cast<T*>(out.mutable_data()), 1, input.size(), op,
                              parameter, gain, inv);
            }
            return out.ndim() ? nb::object(out) : nb::object(out[nb::tuple()]);
        };
        if (type == NPY_UINT8)
            return run.operator()<std::uint8_t>();
        if (type == NPY_FLOAT)
            return run.operator()<float>();
        return run.operator()<double>();
    }
    const auto scale = scalar(limits(a.dtype(), true)[1]);
    if (nb::bool_(np.attr("any")(np.attr("less")(a, 0))))
        throw nb::value_error("Image Correction methods require non-negative values.");
    // Preserve the working precision of NumPy arithmetic for binary16 and
    // integral inputs. uint8 gamma uses a rounded, saturated lookup table.
    if (op == ExposureTransform::gamma && type == NPY_UINT8) {
        auto lut =
            np.attr("multiply")(255 * gain, np.attr("power")(np.attr("linspace")(0., 1., 256), parameter));
        return np.attr("minimum")(np.attr("rint")(lut), 255).attr("astype")(a.dtype())[a];
    }
    auto unit = np.attr("divide")(a, scale);
    nb::object result;
    if (op == ExposureTransform::gamma)
        result = np.attr("power")(unit, parameter);
    else if (op == ExposureTransform::log) {
        result =
            inv ? np.attr("subtract")(np.attr("exp2")(unit), 1) : np.attr("log2")(np.attr("add")(1, unit));
    } else {
        auto exp = np.attr("exp")(np.attr("multiply")(gain, np.attr("subtract")(parameter, unit)));
        result = np.attr("divide")(1, np.attr("add")(1, exp));
        if (inv)
            result = np.attr("subtract")(1, result);
    }
    result = np.attr("multiply")(result, scale);
    if (op != ExposureTransform::sigmoid)
        result = np.attr("multiply")(result, gain);
    return result.attr("astype")(a.dtype().attr("type"));
}

struct IntensityRange {
    double low, high;
    dtype type;
};

std::pair<double, double> image_bounds(const array& a) {
    auto run = [&]<class T>() {
        auto input = b::as_c_array<T>(a);
        nb::gil_scoped_release release;
        return intensity_bounds(input.data(), 1, input.size());
    };
    if (!a.size())
        throw nb::value_error("zero-size image has no intensity bounds");
    switch (a.dtype().num()) {
    case NPY_UINT8:
        return run.operator()<std::uint8_t>();
    case NPY_FLOAT:
        return run.operator()<float>();
    case NPY_DOUBLE:
        return run.operator()<double>();
    default:
        return {scalar(a.attr("min")()), scalar(a.attr("max")())};
    }
}

IntensityRange intensity_range(const array& a, nb::handle spec, bool clip_negative) {
    if (nb::isinstance<nb::str>(spec) || PyType_Check(spec.ptr())) {
        const auto name = nb::isinstance<nb::str>(spec) ? nb::cast<std::string>(spec) : "";
        if (name == "image") {
            auto [low, high] = image_bounds(a);
            return {low, high, a.dtype()};
        }
        if (name == "uint10" || name == "uint12" || name == "uint14")
            return {0., double((1 << std::stoi(name.substr(4))) - 1), dtype::of<std::uint16_t>()};
        auto dt = name == "dtype" ? a.dtype() : dtype::from_args(spec);
        auto bounds = limits(dt, clip_negative);
        return {scalar(bounds[0]), scalar(bounds[1]), dt};
    }
    nb::tuple pair(spec);
    if (pair.size() != 2)
        throw nb::value_error("intensity ranges must contain two bounds");
    return {scalar(pair[0]), scalar(pair[1]), float_dtype(a)};
}

std::optional<Py_ssize_t> channel(nb::handle axis, Py_ssize_t ndim) {
    if (axis.is_none())
        return {};
    if (!PyIndex_Check(axis.ptr()) || (PyArray_Check(axis.ptr()) && nb::borrow<array>(axis).ndim() != 0)) {
        nb::tuple items(axis);
        if (items.size() != 1)
            throw nb::value_error("only a single channel axis is supported");
        return b::normalize_axis(nb::cast<Py_ssize_t>(items[0]), ndim);
    }
    return b::normalize_axis(nb::cast<Py_ssize_t>(axis), ndim);
}

array moveaxis(const array& a, Py_ssize_t from, Py_ssize_t to) {
    return b::as_array(nb::module_::import_("numpy").attr("moveaxis")(a, from, to));
}

nb::tuple histogram(const array& image, Py_ssize_t nbins, const std::string& source_range, bool normalize,
                    nb::handle channel_axis) {
    auto np = nb::module_::import_("numpy");
    if (source_range != "image" && source_range != "dtype")
        throw nb::value_error("source_range must be image or dtype");
    auto axis = channel(channel_axis, image.ndim());
    auto a = axis ? moveaxis(image, *axis, 0) : image;
    if (!axis)
        color_warning(a);
    const auto channels = axis ? a.shape(0) : 1;
    if (!channels)
        throw nb::value_error("channel axis is empty");
    const bool integer = a.dtype().kind() == 'i' || a.dtype().kind() == 'u';
    const bool full = source_range == "dtype";
    nb::object centers, edges;
    std::int64_t low = 0, high = 0;
    if (integer) {
        nb::object first, last;
        if (full) {
            auto bounds = limits(a.dtype(), false);
            first = bounds[0];
            last = bounds[1];
        } else {
            first = a.attr("min")();
            last = a.attr("max")();
            if (a.dtype().num() == NPY_UINT64) {
                first = first.attr("astype")(np.attr("int64"));
                last = last.attr("astype")(np.attr("int64"));
            }
        }
        first = nb::int_(first);
        last = nb::int_(last);
        auto end = nb::steal<nb::object>(PyNumber_Add(last.ptr(), nb::int_(1).ptr()));
        if (!end)
            throw nb::python_error();
        centers = np.attr("arange")(first, end);
        if (a.dtype().num() == NPY_UINT8) {
            low = nb::cast<int>(first);
            high = nb::cast<int>(last);
        }
    } else {
        if (nbins < 1 || nbins == PY_SSIZE_T_MAX)
            throw nb::value_error("nbins must be positive");
        if (a.dtype().kind() != 'f' && a.dtype().kind() != 'b')
            throw nb::type_error("histogram requires real images");
        auto range = full ? nb::object(limits(a.dtype(), false)) : nb::object(nb::none());
        // NumPy determines bin edges in the image's precision and deals with
        // the empty and constant-range conventions. Counting uses the SDK.
        edges = np.attr("histogram_bin_edges")(a, "bins"_a = nbins, "range"_a = range);
        centers = np.attr("divide")(np.attr("add")(edges[nb::slice(nb::none(), nb::int_(-1), nb::none())],
                                                   edges[nb::slice(nb::int_(1), nb::none(), nb::none())]),
                                    2.);
        // Shared channel edges are Boolean for the nonconstant [False, True]
        // range. Their adjacent sums are all True, while the counts still put
        // False in the first bin and True in the last bin.
        if (axis && a.dtype().kind() == 'b' &&
            (full || (a.size() && scalar(a.attr("min")()) != scalar(a.attr("max")()))))
            centers = np.attr("full")(nbins, 0.5);
    }
    nb::list counts;
    for (Py_ssize_t c = 0; c < channels; ++c) {
        auto plane = axis ? b::as_array(a[c]) : a;
        nb::object hist;
        if (a.dtype().num() == NPY_UINT8) {
            auto data = b::as_c_array<std::uint8_t>(plane);
            auto all =
                data.size() ? histogram_u8(data.data(), 1, data.size()) : std::array<std::uint64_t, 256>{};
            auto out = b::alloc_c_array<std::intptr_t>({high - low + 1});
            std::copy(all.begin() + low, all.begin() + high + 1, out.mutable_data());
            hist = out;
        } else if (integer) {
            auto flattened = plane.attr("ravel")();
            nb::object first = centers[0];
            // Subtract before conversion to intp, including signed extremes.
            auto offsets = np.attr("subtract")(flattened, nb::int_(first), "dtype"_a = np.attr("int64"),
                                               "casting"_a = "unsafe");
            hist = np.attr("bincount")(offsets, "minlength"_a = nb::len(centers));
        } else if (!axis && full && a.dtype().kind() == 'b') {
            // Uniform bin scaling uses the original Boolean endpoints. NumPy
            // reports a TypeError on versions without Boolean subtraction.
            hist = np.attr("histogram")(plane, nbins, "range"_a = limits(a.dtype(), false))[0];
        } else {
            auto data = b::as_c_array<double>(plane), e = b::as_c_array<double>(edges);
            auto bins = histogram_edges(data.data(), data.size(), e.data(), e.size() - 1);
            auto out = b::alloc_c_array<std::intptr_t>({Py_ssize_t(bins.size())});
            std::copy(bins.begin(), bins.end(), out.mutable_data());
            hist = out;
        }
        if (normalize)
            hist = np.attr("divide")(hist, hist.attr("sum")());
        counts.append(hist);
    }
    return nb::make_tuple(axis ? np.attr("stack")(counts) : nb::object(counts[0]), centers);
}

nb::tuple cumulative(const array& a, Py_ssize_t bins) {
    auto h = histogram(a, bins, "image", false, nb::none());
    auto sums = h[0].attr("cumsum")();
    auto cdf = nb::module_::import_("numpy").attr("divide")(sums, scalar(sums[-1]));
    return nb::make_tuple(cdf.attr("astype")(float_dtype(a), "copy"_a = false), h[1]);
}

array equalize(const array& a, Py_ssize_t bins, nb::handle mask) {
    if (a.dtype().num() == NPY_UINT8 && mask.is_none() && a.size()) {
        color_warning(a);
        auto input = b::as_c_array<std::uint8_t>(a);
        auto out = allocate(a, dtype::of<double>());
        nb::gil_scoped_release release;
        equalize_hist_into(input.data(), static_cast<double*>(out.mutable_data()), 1, input.size());
        return out;
    }
    auto data = mask.is_none() ? a : b::as_array(a[astype(image_array(mask), dtype::of<bool>())]);
    auto cdf = cumulative(data, bins);
    auto values = nb::module_::import_("numpy").attr("interp")(a.attr("ravel")(), cdf[1], cdf[0]);
    return astype(b::as_array(values.attr("reshape")(a.attr("shape"))), float_dtype(a));
}

array hsv_transform(const array& a, PerceptualTransform transform) {
    auto input = contiguous(a, a.dtype().num() == NPY_HALF ? NPY_FLOAT : a.dtype().num());
    array out(float_dtype(a), {a.shape(0), a.shape(1), 3});
    auto type = b::pixel_type(input.dtype());
    auto info = perceptual_into(input.data(), out.mutable_data(), std::size_t(out.size() / 3), type,
                                transform, {0.95047, 1., 1.08883}, 3, input.shape(2), 1);
    if (info.unsupported)
        throw nb::value_error("nonfinite HSV conversion");
    return out;
}

array adapthist(const array& a, nb::handle kernel_size, double clip_limit, Py_ssize_t bins) {
    if (a.ndim() < 1 || a.ndim() > 8 || !a.size())
        throw nb::value_error("CLAHE requires a nonempty image of rank 1 to 8");
    if (!(bins > 0 && bins <= 65536))
        throw nb::value_error("nbins must be between 1 and 65536");
    if (clip_limit == std::numeric_limits<double>::infinity())
        throw nb::value_error("clip_limit cannot be positive infinity");
    if (a.ndim() == 3 && (a.shape(2) == 3 || a.shape(2) == 4)) {
        auto hsv = hsv_transform(a, PerceptualTransform::rgb2hsv);
        auto v = nb::make_tuple(nb::ellipsis(), 2);
        hsv[v] = adapthist(b::as_array(hsv[v]), kernel_size, clip_limit, bins);
        return hsv_transform(hsv, PerceptualTransform::hsv2rgb);
    }
    std::vector<std::size_t> dims(a.shape(), a.shape() + a.ndim()), kernel;
    bool sequence = !kernel_size.is_none() && PySequence_Check(kernel_size.ptr());
    nb::tuple sequence_sizes;
    if (sequence) {
        sequence_sizes = nb::tuple(kernel_size);
        if (sequence_sizes.size() != dims.size())
            throw nb::value_error("Incorrect value of kernel_size for image rank");
    }
    std::size_t count = 1;
    for (std::size_t i = 0; i < dims.size(); ++i) {
        double n = kernel_size.is_none() ? double(std::max<std::size_t>(dims[i] / 8, 1))
                                         : scalar(sequence ? nb::handle(sequence_sizes[i]) : kernel_size);
        if (!(n >= 1 && n <= (std::uint64_t{1} << 31) / count))
            throw nb::value_error("kernel_size must have positive, representable volume");
        kernel.push_back(std::size_t(n));
        count *= kernel.back();
    }
    auto input = b::as_c_array<std::uint16_t>(convert(a, NPY_UINT16, false));
    auto dt = float_dtype(a);
    auto out = allocate(a, dt);
    const auto limit =
        clip_limit > 0 ? std::size_t(std::clamp(clip_limit * count, 1., double(count))) : count;
    clahe_into(input.data(), out.mutable_data(), dt.num() == NPY_FLOAT, dims, kernel, limit, bins);
    return out;
}

array gray(const array& a, bool exact) {
    auto rgb = b::as_array(convert(a, float_dtype(a).num(), false));
    auto np = nb::module_::import_("numpy");
    if (exact) {
        if (a.shape(2) == 4) {
            auto alpha = rgb[nb::make_tuple(nb::ellipsis(), nb::slice(3, 4))];
            auto colors = rgb[nb::make_tuple(nb::ellipsis(), nb::slice(3))];
            auto background = np.attr("ones")(3, "dtype"_a = rgb.dtype());
            rgb = b::as_array(np.attr("clip")((nb::int_(1) - alpha) * background + alpha * colors, 0, 1));
        }
        auto weights = np.attr("array")(nb::make_tuple(.2125, .7154, .0721), "dtype"_a = rgb.dtype());
        return b::as_array(np.attr("matmul")(rgb, weights));
    }
    rgb = contiguous(rgb, float_dtype(a).num());
    const auto type = b::pixel_type(rgb.dtype());
    if (a.shape(2) == 4) {
        array composited(rgb.dtype(), {a.shape(0), a.shape(1), 3});
        const double background[]{1, 1, 1};
        const std::ptrdiff_t start = 0;
        rgba2rgb_rows_into(rgb.data(), composited.mutable_data(), 1, std::size_t(a.size() / 4), type,
                           background, &start, rgb.itemsize() * 4, rgb.itemsize());
        rgb = std::move(composited);
    }
    array out(rgb.dtype(), {a.shape(0), a.shape(1)});
    if (type == PixelType::float32)
        rgb2gray_into(static_cast<const float*>(rgb.data()), static_cast<float*>(out.mutable_data()),
                      a.shape(0), a.shape(1));
    else
        rgb2gray_into(static_cast<const double*>(rgb.data()), static_cast<double*>(out.mutable_data()),
                      a.shape(0), a.shape(1));
    return out;
}

nb::object low_contrast(array a, nb::handle threshold, nb::handle lower, nb::handle upper, nb::handle) {
    if (!a.size())
        throw nb::value_error("cannot compute contrast on an empty image");
    const auto source = a;
    const bool color = a.dtype().kind() != 'b' && a.ndim() == 3 && (a.shape(2) == 3 || a.shape(2) == 4);
    if (color)
        a = gray(a, false);
    auto dt = a.dtype();
    const bool half = dt.num() == NPY_HALF;
    ContrastView view{a.data(),
                      half ? PixelType::uint16 : b::pixel_type(dt, false),
                      half,
                      !b::is_native_byteorder(dt),
                      {a.shape(), a.shape() + a.ndim()},
                      {a.strides(), a.strides() + a.ndim()}};
    if (dt.kind() == 'b')
        return nb::bool_(contrast_boolean_constant(view));
    auto np = nb::module_::import_("numpy");
    auto percentiles = nb::make_tuple(lower, upper);
    auto q = np.attr("divide")(percentiles, 100);
    std::array<double, 2> ranks{}, values{};
    for (int i = 0; i < 2; ++i)
        if (!(0 <= scalar(q[i]) && scalar(q[i]) <= 1))
            throw nb::value_error("Percentiles must be in the range [0, 100]");
    auto positions = np.attr("multiply")(a.size() - 1, q);
    for (int i = 0; i < 2; ++i)
        ranks[i] = std::min(scalar(positions[i]), double(a.size() - 1));
    auto bounds = limits(dt, false);
    double span;
    if (contrast_percentiles(view, ranks, values) && q.attr("dtype").attr("itemsize").equal(nb::int_(8)))
        span = values[1] - values[0];
    else {
        auto selected = np.attr("percentile")(a, percentiles);
        span = scalar(np.attr("subtract")(selected[1], selected[0]));
    }
    auto ratio = np.attr("float64")(span / (scalar(bounds[1]) - scalar(bounds[0])));
    if (color) {
        // At a decision boundary the last bit of the strided RGB dot product
        // matters. Recompute in the original layout for ambiguous thresholds.
        const double epsilon = dt.num() == NPY_FLOAT ? std::numeric_limits<float>::epsilon()
                                                     : std::numeric_limits<double>::epsilon();
        auto distance = np.attr("abs")(np.attr("subtract")(ratio, threshold));
        auto tolerance = np.attr("maximum")(1., np.attr("abs")(threshold)) * nb::float_(64 * epsilon);
        if (nb::bool_(np.attr("any")(np.attr("less_equal")(distance, tolerance)))) {
            auto exact = np.attr("percentile")(gray(source, true), percentiles);
            ratio = (exact[1] - exact[0]) / nb::float_(2.);
        }
    }
    return np.attr("less")(ratio, threshold);
}

struct HistogramInput {
    array data;
    std::ptrdiff_t pixels, channels;
};

HistogramInput histogram_input(array a, bool color) {
    if (a.dtype().num() != NPY_HALF)
        b::pixel_type(a.dtype(), false);
    if (!a.size())
        return {contiguous(a, a.dtype().num() == NPY_HALF ? NPY_FLOAT : a.dtype().num()), 0, 0};
    const int type = a.dtype().num() == NPY_HALF ? NPY_FLOAT : a.dtype().num();
    bool linear = b::is_aligned(a) && b::is_native_byteorder(a.dtype()) && type == a.dtype().num();
    const auto channels = color ? a.strides(a.ndim() - 1) : 0;
    Py_ssize_t span = 1, step = 0;
    for (auto axis = a.ndim() - int(color); linear && axis-- > 0;) {
        if (a.shape(axis) <= 1)
            continue;
        if (span == 1)
            step = a.strides(axis);
        else if (a.strides(axis) % span || a.strides(axis) / span != step)
            linear = false;
        span *= a.shape(axis);
    }
    if (linear && channels % a.itemsize() == 0 && step % a.itemsize() == 0)
        return {a, step / a.itemsize(), channels / a.itemsize()};
    auto packed = contiguous(a, type);
    return {packed, color ? a.shape(a.ndim() - 1) : 1, color ? 1 : 0};
}

array match_histograms(array a, array ref, nb::handle channel_axis) {
    if (a.ndim() != ref.ndim())
        throw nb::value_error("Image and reference must have the same number of channels.");
    auto axis = channel(channel_axis, a.ndim());
    if (axis) {
        if (a.shape(*axis) != ref.shape(*axis))
            throw nb::value_error("Number of channels in the input image and reference image must match!");
        a = moveaxis(a, *axis, -1);
        ref = moveaxis(ref, *axis, -1);
    }
    const auto channels = axis ? a.shape(a.ndim() - 1) : 1;
    auto dt = axis && a.dtype().kind() != 'f' ? a.dtype() : float_dtype(a);
    const bool unsigned_source = a.dtype().kind() == 'u', half = axis && a.dtype().num() == NPY_HALF;
    if (channels && unsigned_source && ref.dtype().kind() != 'i' && ref.dtype().kind() != 'u' &&
        ref.dtype().kind() != 'b')
        throw nb::type_error("unsigned-image histogram matching requires integer reference bins");
    auto left = histogram_input(a, axis.has_value()), right = histogram_input(ref, axis.has_value());
    auto out = allocate(a, dt);
    const auto size = a.size(), reference_size = ref.size();
    if (channels && !size && !reference_size) {
        // NumPy versions differ on whether empty quantiles can interpolate an empty CDF.
        auto empty = b::alloc_c_array<double>({0});
        nb::module_::import_("numpy").attr("interp")(empty, empty, empty);
    } else if (channels) {
        auto it = b::pixel_type(left.data.dtype()), rt = b::pixel_type(right.data.dtype()),
             ot = b::pixel_type(dt, false);
        bool swap = !b::is_native_byteorder(dt);
        nb::gil_scoped_release release;
        match_histograms_strided_into(left.data.data(), right.data.data(), out.mutable_data(),
                                      size / channels, reference_size / channels, channels, it, rt, ot,
                                      {left.pixels, left.channels, right.pixels, right.channels},
                                      unsigned_source, half, swap);
    }
    return axis ? moveaxis(out, -1, *axis) : out;
}
} // namespace

namespace slimcv::api {
array rescale_intensity(const array& a, nb::handle in_range, nb::handle out_range) {
    auto in = intensity_range(a, in_range, false), out = intensity_range(a, out_range, in.low >= 0);
    out.type = dtype::from_args(out.type.attr("type"));
    if (std::isnan(in.low) || std::isnan(in.high) || std::isnan(out.low) || std::isnan(out.high))
        warn(PyExc_UserWarning,
             "One or more intensity levels are NaN. Rescaling will broadcast NaN to the full image.");
    if (a.dtype().num() == NPY_HALF) {
        auto np = nb::module_::import_("numpy");
        auto v = np.attr("clip")(a, in.low, in.high);
        if (in.low != in.high) {
            v = np.attr("divide")(np.attr("subtract")(v, in.low), in.high - in.low);
            v = np.attr("add")(np.attr("multiply")(v, out.high - out.low), out.low);
        } else
            v = np.attr("clip")(v, out.low, out.high);
        return b::as_array(v.attr("astype")(out.type));
    }
    auto run = [&]<class T>() {
        auto input = b::as_c_array<T>(a);
        auto result = allocate(a, dtype::of<T>());
        if (input.size()) {
            nb::gil_scoped_release release;
            rescale_into(input.data(), static_cast<T*>(result.mutable_data()), 1, input.size(), in.low,
                         in.high, out.low, out.high);
        }
        return astype(result, out.type);
    };
    if (a.dtype().num() == NPY_UINT8 && out.type.num() == NPY_UINT8 && std::isfinite(in.low) &&
        std::isfinite(in.high))
        return run.operator()<std::uint8_t>();
    if (a.dtype().num() == NPY_FLOAT)
        return run.operator()<float>();
    return run.operator()<double>();
}
} // namespace slimcv::api

void bind_api_exposure(nb::module_& m) {
    auto sub = m.def_submodule("exposure");
    sub.attr("__file__") = nb::none();
    sub.def(
        "adjust_gamma",
        [](nb::handle a, double gamma, double gain) {
            return adjust(a, slimcv::ExposureTransform::gamma, gamma, gain, false);
        },
        "image"_a, "gamma"_a = 1, "gain"_a = 1);
    sub.def(
        "adjust_log",
        [](nb::handle a, double gain, bool inv) {
            return adjust(a, slimcv::ExposureTransform::log, 0., gain, inv);
        },
        "image"_a, "gain"_a = 1, "inv"_a = false);
    sub.def(
        "adjust_sigmoid",
        [](nb::handle a, double cutoff, double gain, bool inv) {
            return adjust(a, slimcv::ExposureTransform::sigmoid, cutoff, gain, inv);
        },
        "image"_a, "cutoff"_a = 0.5, "gain"_a = 10, "inv"_a = false);
    sub.def(
        "rescale_intensity",
        [](nb::handle a, nb::handle in, nb::handle out) {
            auto result = rescale_intensity(image_array(a), in, out);
            return result.ndim() ? nb::object(result) : nb::object(result[nb::tuple()]);
        },
        "image"_a, "in_range"_a = "image", "out_range"_a = "dtype");
    sub.def(
        "histogram",
        [](nb::handle a, Py_ssize_t n, const std::string& r, bool norm, nb::handle axis) {
            return histogram(image_array(a), n, r, norm, axis);
        },
        "image"_a, "nbins"_a = 256, "source_range"_a = "image", "normalize"_a = false, nb::kw_only(),
        "channel_axis"_a = nb::none());
    sub.def(
        "cumulative_distribution", [](nb::handle a, Py_ssize_t n) { return cumulative(image_array(a), n); },
        "image"_a, "nbins"_a = 256);
    sub.def(
        "equalize_hist",
        [](nb::handle a, Py_ssize_t n, nb::handle mask) { return equalize(image_array(a), n, mask); },
        "image"_a, "nbins"_a = 256, "mask"_a = nb::none());
    sub.def(
        "equalize_adapthist",
        [](nb::handle a, nb::handle k, double clip, Py_ssize_t n) {
            return adapthist(image_array(a), k, clip, n);
        },
        "image"_a, "kernel_size"_a = nb::none(), "clip_limit"_a = 0.01, "nbins"_a = 256);
    sub.def(
        "is_low_contrast",
        [](nb::handle a, nb::handle t, nb::handle l, nb::handle u, nb::handle method) {
            return low_contrast(image_array(a), t, l, u, method);
        },
        "image"_a, "fraction_threshold"_a = 0.05, "lower_percentile"_a = 1, "upper_percentile"_a = 99,
        "method"_a = "linear");
    sub.def(
        "match_histograms",
        [](nb::handle a, nb::handle ref, nb::handle axis) {
            return match_histograms(image_array(a), image_array(ref), axis);
        },
        "image"_a, "reference"_a, nb::kw_only(), "channel_axis"_a = nb::none());
    nb::list names;
    for (const char* name : {"adjust_gamma", "adjust_log", "adjust_sigmoid", "rescale_intensity",
                             "histogram", "cumulative_distribution", "equalize_hist",
                             "equalize_adapthist", "is_low_contrast", "match_histograms"}) {
        names.append(name);
    }
    bind_histogram_exposure(sub, names);
    sub.attr("__all__") = names;
}
