#include "bind_api_common.hpp"
#include "bind_threshold_mean.hpp"
#include "butterworth_plan.hpp"
#include "window_internal.hpp"
#include "fft_internal.hpp"
#include "spline_detail.hpp"
#include "separable_stencil.hpp"
#include "slimcv/threshold.hpp"
#include "slimcv/convolve.hpp"
#include "execution.hpp"
#include "numpy_pairwise.hpp"
#include "simd_li_avx2.hpp"
#include <cstring>
#include <cstdlib>
#include <numpy/ufuncobject.h>

#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <numeric>
#include <string_view>
#include <type_traits>

namespace nb = nanobind;
namespace b = slimcv::bindings;
using namespace nb::literals;
using nb::object;
using b::array;
using b::dtype;
using b::make_np_scalar;

void bind_api_filters_rank(nb::module_&);
namespace slimcv::api {
array image_array(nb::handle);
array contiguous(const array&, int);
nb::tuple limits(const dtype&, bool);
object convert(const array&, int, bool);
}

namespace {
using slimcv::api::image_array;
using slimcv::api::contiguous;
constexpr double pi = 3.14159265358979323846;
auto np() { return nb::module_::import_("numpy"); }
auto core() { return nb::module_::import_("slimcv._core"); }
nb::slice slice(Py_ssize_t first, Py_ssize_t last, Py_ssize_t step) { return nb::slice(first, last, step); }
using Shape = std::vector<Py_ssize_t>;
Shape shape(const array& a) { return {a.shape(), a.shape() + a.ndim()}; }
double number(nb::handle value) {
    double d = PyFloat_AsDouble(value.ptr());
    if (PyErr_Occurred()) throw nb::python_error();
    return d;
}
std::string str(nb::handle v) { return nb::cast<std::string>(nb::str(v)); }
bool truth(nb::handle v) {
    int t = PyObject_IsTrue(v.ptr());
    if (t < 0) throw nb::python_error();
    return t != 0;
}
void warn(const std::string& message, PyObject* category = PyExc_UserWarning) {
    if (PyErr_WarnEx(category, message.c_str(), 1)) throw nb::python_error();
}
bool is_real_scalar(nb::handle v) {
    return PyBool_Check(v.ptr()) || PyLong_Check(v.ptr()) || PyFloat_Check(v.ptr()) ||
           PyArray_IsScalar(v.ptr(), Integer) || PyArray_IsScalar(v.ptr(), Floating) ||
           PyArray_IsScalar(v.ptr(), Bool);
}
template<class T>
T threshold_mean_sum(const T* data, std::size_t count) {
#ifdef SLIMCV_AVX2
    if constexpr (std::is_same_v<T, double>) {
        // Li's vectorized leaves preserve the same eight lanes and recursive splits.
        if (count >= 8 && slimcv::has_avx2())
            return slimcv::simd::li_pairwise_sum(data, count, false);
    }
#endif
    return slimcv::detail::pairwise_sum<T>(count, [data](std::size_t i) { return data[i]; });
}
std::size_t li_reduction_block() {
    static const bool buffered = [] {
        auto ver = nb::cast<std::string>(np().attr("__version__"));
        int major = 0, minor = 0;
        auto dot1 = ver.find('.');
        if (dot1 != std::string::npos) {
            major = std::atoi(ver.c_str());
            minor = std::atoi(ver.c_str() + dot1 + 1);
        }
        return major < 2 || (major == 2 && minor < 3);
    }();
    return buffered ? nb::cast<std::size_t>(np().attr("getbufsize")()) : std::size_t{0};
}
void check_2d(const array& a, const char* name = "image") {
    if (!a.size()) throw nb::value_error(("The parameter `" + std::string(name) + "` cannot be an empty array").c_str());
    if (a.ndim() != 2) throw nb::value_error(("The parameter `" + std::string(name) + "` must be a 2-dimensional array").c_str());
}
dtype float_type(const array& a) {
    return a.dtype().kind() == 'f' && a.itemsize() <= 4 ? dtype::of<float>() : dtype::of<double>();
}
array native(const array& a) {
    return contiguous(a, a.dtype().num() == NPY_HALF ? NPY_FLOAT : a.dtype().num());
}
array intensity(const array& a, bool preserve = false) {
    if (a.dtype().kind() == 'f' || preserve) return contiguous(a, float_type(a).num());
    return b::as_array(slimcv::api::convert(a, NPY_DOUBLE, false));
}
int border(nb::handle value) {
    std::string mode = str(value);
    if (mode == "reflect" || mode == "grid-mirror") return 0;
    if (mode == "constant" || mode == "grid-constant") return 1;
    if (mode == "nearest") return 2;
    if (mode == "mirror") return 3;
    if (mode == "wrap" || mode == "grid-wrap") return 4;
    throw std::runtime_error("boundary mode not supported");
}
bool sequence(nb::handle v) {
    return !PyUnicode_Check(v.ptr()) && PySequence_Check(v.ptr()) &&
           !(PyArray_Check(v.ptr()) && b::as_array(v).ndim() == 0);
}
std::vector<object> axis_values(object value, int rank) {
    if (!sequence(value)) return std::vector<object>(rank, value);
    auto items = nb::cast<std::vector<object>>(value);
    if (int(items.size()) != rank) throw std::runtime_error("sequence argument must have length equal to input rank");
    return items;
}
object gaussian_weights(object sigma, double truncate, bool derivative = false) {
    double s = number(sigma), r = std::trunc(truncate * s + .5);
    if (!std::isfinite(r) || r > (std::numeric_limits<int>::max() - 1) / 2)
        throw nb::value_error("Gaussian radius is too large");
    if (r < 0) throw nb::value_error("Radius must be a nonnegative integer.");
    const int radius = int(r);
    // Construct the short coefficient vector in the parameter's arithmetic
    // precision. All passes over the image use the native Gaussian kernels.
    auto n = np();
    auto x = n.attr("arange")(-radius, radius + 1);
    auto variance = sigma * sigma;
    auto weights = n.attr("exp")((nb::float_(-.5) / variance) * (x * x));
    weights = weights / weights.attr("sum")();
    if (derivative) weights = (x * (nb::float_(1.) / variance)) * weights;
    return contiguous(b::as_array(weights), NPY_DOUBLE);
}
object gaussian(object image, object sigma, object mode, double cval, bool preserve,
                double truncate, object channel, object out) {
    auto a = image_array(image);
    int n = int(a.ndim());
    if (!n && !preserve && a.dtype().kind()=='i') throw nb::type_error("return arrays must be of ArrayType");
    dtype dt = float_type(a);
    if (!out.is_none()) {
        auto target = b::as_array(out);
        if (target.dtype().kind() != 'f') throw nb::value_error("Provided output data type is not float");
        if (shape(target) != shape(a)) throw std::runtime_error("output shape not correct");
        dt = float_type(target);
    }
    auto input = native(a);
    if (channel.is_none() && out.is_none() && !sequence(sigma) && PyUnicode_Check(mode.ptr()) &&
        (input.dtype().num() == NPY_UINT8 || input.dtype().num() == NPY_FLOAT || input.dtype().num() == NPY_DOUBLE)) {
        double s = number(sigma);
        if (s < 0) throw nb::value_error("Sigma values less than zero are not valid");
        bool active = n && s > 1e-15;
        auto w = active ? gaussian_weights(sigma, truncate) : object(b::alloc_c_array<double>({0}));
        return core().attr("gaussian_nd")(input, w, active ? border(mode) : 0, cval, preserve, dt.num() == NPY_FLOAT)[0];
    }
    std::vector<object> scales;
    if (!channel.is_none() && (!sequence(sigma) || nb::len(sigma) == size_t(n - 1))) {
        if (!n) throw nb::value_error("channel_axis requires a non-scalar image");
        auto axis = nb::cast<Py_ssize_t>(channel) % n;
        scales = axis_values(sigma, n - 1);
        scales.insert(scales.begin() + (axis + n) % n, nb::float_(0.));
    } else scales = axis_values(sigma, n);
    auto modes = axis_values(mode, n);
    nb::list kernels;
    std::vector<int> axes, codes;
    for (int i = 0; i < n; ++i) {
        double s = number(scales[i]);
        if (s < 0) throw nb::value_error("Sigma values less than zero are not valid");
        if (!(s > 1e-15)) continue;
        kernels.append(gaussian_weights(scales[i], truncate));
        axes.push_back(i);
        codes.push_back(border(modes[i]));
    }
    if (axes.empty() && !out.is_none()) {
        b::check_array_storage_with_buffers(b::as_array(out));
        np().attr("copyto")(out,intensity(input,preserve),"casting"_a="unsafe");
        return out;
    }
    object result = axes.empty() ? object(intensity(input,preserve).attr("astype")(dt, "copy"_a=true)) :
                    object(core().attr("gaussian_nd")(input, kernels, axes, codes, cval, preserve, dt)[0]);
    if (out.is_none()) return result;
    b::check_array_storage_with_buffers(b::as_array(out));
    np().attr("copyto")(out, result, "casting"_a = "unsafe");
    return out;
}
object dog(object image, object low, object high, object mode, double cval, object channel, double truncate) {
    auto original=image_array(image);
    if (!original.ndim() && original.dtype().kind()=='i') throw nb::type_error("return arrays must be of ArrayType");
    auto a = intensity(original);
    int n = int(a.ndim()) - !channel.is_none();
    auto scales = [&](object value, const char* name) {
        auto values = np().attr("atleast_1d")(np().attr("asarray")(value, "float64"));
        if (nb::len(values) != 1 && nb::len(values) != size_t(n))
            throw nb::value_error((std::string(name) + " must have length equal to number of spatial dimensions of input").c_str());
        return np().attr("broadcast_to")(values, nb::make_tuple(n));
    };
    auto lo = scales(low, "low_sigma");
    auto hi = high.is_none() ? lo * nb::float_(1.6) : scales(high, "high_sigma");
    if (truth(np().attr("any")(np().attr("less")(hi, lo)))) throw nb::value_error("high_sigma must be equal to or larger thanlow_sigma for all axes");
    return gaussian(a, lo, mode, cval, true, truncate, channel, nb::none()) -
           gaussian(a, hi, mode, cval, true, truncate, channel, nb::none());
}
object unsharp(object image, object radius, object amount, bool preserve, object channel) {
    auto a = intensity(image_array(image), preserve);
    if (!a.ndim() && !preserve) throw nb::type_error("return arrays must be of ArrayType");
    if (!channel.is_none() && nb::cast<int>(channel)<0) {
        auto d=b::normalize_axis(nb::cast<int>(channel),a.ndim());
        if(a.shape(d)>a.shape(0)) throw nb::index_error(("index "+std::to_string(a.shape(0))+" is out of bounds for axis 0 with size "+std::to_string(a.shape(0))).c_str());
        channel=nb::int_(0);
    }
    auto blur = gaussian(a, radius, nb::str("reflect"), 0, true, 4, channel, nb::none());
    auto result = a + (a - blur) * amount;
    if (!preserve && a.size()) result = np().attr("clip")(result, number(a.attr("min")()) < 0 ? -1 : 0, 1);
    if (!channel.is_none()) result = result.attr("astype")(a.dtype(), "copy"_a = false);
    return result;
}

// Eroding a full 3^ndim mask is separable. Erode at mask rank before broadcasting.
object masked(object result, object mask) {
    if (mask.is_none()) return result;
    auto m = image_array(mask);
    if (m.dtype().num() == NPY_HALF && m.size()) throw std::runtime_error("data type not supported");
    if (!m.ndim()) return np().attr("multiply")(result, truth(m));
    nb::list plans;
    for (int axis = 0; axis < m.ndim(); ++axis) {
        auto offsets = b::alloc_c_array<std::int64_t>({3, m.ndim()});
        std::fill_n(offsets.mutable_data(), offsets.size(), 0);
        offsets.mutable_data()[axis] = -1;
        offsets.mutable_data()[2 * m.ndim() + axis] = 1;
        plans.append(nb::make_tuple(offsets, 1, true));
    }
    object eroded = core().attr("_morphology_kernel")(native(m), plans, 6, 6, 0., nb::none())[0];
    auto broadcast=np().attr("broadcast_to")(eroded, result.attr("shape"));
    return np().attr("multiply")(result, broadcast);
}
object edge(const std::string& name, object image, object mask, object axis, object mode, object cval_value, int direction) {
    auto src = image_array(image);
    if (!src.ndim() && src.dtype().kind()=='i') throw nb::type_error("return arrays must be of ArrayType");
    if (direction >= 0) check_2d(src);
    auto a = native(src);
    auto type = a.dtype().num();
    if (type != NPY_UINT8 && type != NPY_FLOAT && type != NPY_DOUBLE) a = intensity(a);
    int n = int(a.ndim());
    std::vector<int> axes;
    if (direction >= 0) axes.push_back(direction);
    else if (axis.is_none()) { axes.resize(n); std::iota(axes.begin(), axes.end(), 0); }
    else if (sequence(axis)) axes = nb::cast<std::vector<int>>(axis);
    else axes.push_back(nb::cast<int>(axis));
    if (axes.empty()) return masked(np().attr("zeros")(shape(a), float_type(a)), mask);
    for (int d : axes)
        if (d < -n || d >= n) throw nb::index_error("axis out of bounds for image");
    double cval = number(cval_value);
    if (name == "farid")
        return masked(core().attr("farid")(a, axes, border(mode), cval, direction >= 0), mask);
    if (n == 2 && a.size() && str(mode) == "reflect" &&
        ((axes.size() == 1 && axes.front() >= 0) || axis.is_none())) {
        if (name == "sobel" && direction < 0 && axis.is_none() && mask.is_none()) return core().attr("sobel")(a);
        return masked(core().attr("gradient")(a, name, axes.size() == 1 ? axes.front() : -1), mask);
    }
    if (n != 2 && n <= 4 && a.size() && mask.is_none() && cval == 0 &&
        (axis.is_none() || axes.size() == 1) && PyUnicode_CheckExact(mode.ptr()) &&
        PyUnicode_CompareWithASCIIString(mode.ptr(), "reflect") == 0 && !b::has_metadata(a.dtype())) {
        // Leave exceptional arithmetic to the NumPy operations below so that
        // seterr, callbacks and warnings still identify the actual operation.
        const auto dt = a.dtype();
        bool safe = dt.num() == NPY_UINT8;
        if ((dt.num() == NPY_FLOAT || dt.num() == NPY_DOUBLE) &&
            nb::cast<std::string>(np().attr("geterr")()["under"]) == "ignore") {
            const b::ValidatedView input(a, dt, "gradient input changed during dispatch");
            const auto bounded = []<class T>(std::span<const T> samples) {
                // Each derivative has L1 norm 2, with up to four squares.
                const auto limit = std::sqrt(std::numeric_limits<T>::max()) / T(8);
                return std::all_of(samples.begin(), samples.end(), [limit](T v) { return std::abs(v) <= limit; });
            };
            safe = dt.num() == NPY_FLOAT
                ? b::ValidatedView::with_optional_gil_released<const float>(a.size() >= 4096, bounded, input)
                : b::ValidatedView::with_optional_gil_released<const double>(a.size() >= 4096, bounded, input);
        }
        if (safe)
            return core().attr("gradient")(a, name, axis.is_none() ? -1 : (axes.front() + n) % n);
    }
    // The N-D kernel is an outer product of a derivative and smoothing factors.
    // Sparse correlation uses the same half-sample symmetric border convention.
    a = intensity(a);
    auto numpy = np();
    object result = numpy.attr("zeros")(shape(a), a.dtype());
    std::vector<double> smooth = name == "prewitt" ? std::vector<double>{1./3, 1./3, 1./3}
                                : name == "scharr" ? std::vector<double>{3./16, 10./16, 3./16}
                                                   : std::vector<double>{.25, .5, .25};
    for (int d : axes) {
        object padded = a;
        nb::list widths;
        for (int j = 0; j < n; ++j) widths.append(nb::make_tuple(1, 1));
        int code = border(mode);
        const char* padding[] = {"symmetric", "constant", "edge", "reflect", "wrap"};
        if (code == 1) padded = numpy.attr("pad")(a, widths, padding[code], "constant_values"_a = cval);
        else padded = numpy.attr("pad")(a, widths, padding[code]);
        object component = numpy.attr("zeros")(shape(a), "float64");
        Shape ix(n, 0);
        do {
            double w = double(ix[(d+n)%n] - 1);
            nb::list slices;
            for (int j = 0; j < n; ++j) {
                if (j != (d+n)%n) w *= smooth[ix[j]];
                slices.append(slice(ix[j], ix[j] + a.shape(j), 1));
            }
            if (w != 0) component += padded[nb::tuple(slices)].attr("astype")("float64") * nb::float_(w);
            int j = n - 1;
            while (j >= 0 && ++ix[j] == 3) ix[j--] = 0;
            if (j < 0) break;
        } while (true);
        component = component.attr("astype")(a.dtype());
        result += axes.size() == 1 ? component : component * component;
    }
    if (axes.size() > 1) result = numpy.attr("sqrt")(result) / nb::float_(std::sqrt(double(n)));
    return masked(result, mask);
}
object small_edge(int op, object image, object mask, int ksize) {
    auto a = native(image_array(image));
    if (op) check_2d(a);
    if (ksize < 3) throw nb::value_error("ksize must be at least 3");
    if (a.dtype().num() != NPY_UINT8 && a.dtype().kind() != 'f') a = intensity(a);
    auto c = core();
    auto result = op == 0 && (a.ndim() != 2 || !a.size()) ? c.attr("laplace_nd")(a) : c.attr("small_edge")(a, op);
    return masked(result, mask);
}

// Report the arithmetic status from the actual native pass through NumPy's
// runtime ufunc API. This also honors user-supplied warning/callback policies.
void floating_status(const char* operation, int flags) {
    if (!flags) return;
    if (PyArray_GetNDArrayCFeatureVersion() >= 0x12) {
        auto report = reinterpret_cast<int (*)(const char*, int)>(PyUFunc_API[46]);
        if (report(operation, flags) < 0) throw nb::python_error();
    } else {
        auto policy = reinterpret_cast<int (*)(char*, int*, int*, PyObject**)>(PyUFunc_API[25]);
        auto report = reinterpret_cast<int (*)(int, PyObject*, int, int*)>(PyUFunc_API[29]);
        int buffer, mask, first=1;
        PyObject* raw=nullptr;
        if (policy(const_cast<char*>(operation), &buffer, &mask, &raw)<0) throw nb::python_error();
        auto state=nb::steal<object>(raw);
        if (report(mask, raw, flags, &first)<0) throw nb::python_error();
    }
}
object sparse(object image, object kernel, const std::string& mode) {
    auto source=image_array(image);
    if(source.dtype().kind()=='c') throw nb::value_error("complex valued input is not supported");
    auto a = intensity(source, true);
    auto k = image_array(kernel);
    bool valid = mode == "valid";
    if (a.ndim() != k.ndim()) throw nb::value_error("kernel and image must have the same rank");
    auto dims = shape(k);
    if (!a.size() && !valid) {
        nb::list widths; for(auto d:dims) widths.append(nb::make_tuple(d/2,d/2));
        np().attr("pad")(a,widths,"mode"_a=(mode=="reflect" ? "symmetric" : mode=="mirror" ? "reflect" : mode=="nearest" ? "edge" : mode.c_str()));
    }
    if (!valid && std::any_of(dims.begin(), dims.end(), [](auto n){return n % 2 == 0;}))
        throw nb::value_error(("Window size for `threshold_sauvola` or `threshold_niblack` must not be even on any dimension. Got " + str(k.attr("shape"))).c_str());
    auto numpy = np();
    auto indices = numpy.attr("nonzero")(k);
    auto coords = nb::cast<std::vector<Shape>>(numpy.attr("argwhere")(k).attr("tolist")());
    object weights = contiguous(b::as_array(k[indices]), a.dtype().num());
    Shape corner(a.ndim(), 0);
    if (coords.empty() || coords.front() != corner) {
        coords.insert(coords.begin(), corner);
        weights = numpy.attr("concatenate")(nb::make_tuple(numpy.attr("zeros")(1, a.dtype()), weights));
    }
    auto result = core().attr("correlate_sparse")(a, dims, coords, weights,
        valid || mode == "symmetric" ? 0 : mode == "edge" ? 2 : border(nb::str(mode.c_str())), valid);
    auto flags=nb::cast<std::vector<int>>(result[1]);
    for (size_t i=0;i<flags.size();++i) {
        int status=(flags[i]&1 ? NPY_FPE_OVERFLOW : 0) | (flags[i]&2 ? NPY_FPE_UNDERFLOW : 0) |
                   (flags[i]&4 ? NPY_FPE_INVALID : 0);
        floating_status(i%2 ? "add" : "multiply",status);
    }
    return result[0];
}

object median(object image, object footprint, object out, object mode, object cval, const std::string& behavior) {
    auto a = image_array(image);
    auto c = core();
    if (behavior == "rank") {
        if (str(mode) != "nearest" || number(cval) != 0)
            warn("Change 'behavior' to 'ndimage' if you want to use the parameters 'mode' or 'cval'. "
                 "They will be discarded otherwise.");
        return c.attr("filters").attr("rank").attr("median")(a, footprint, out);
    }
    auto n = np();
    auto fp = footprint.is_none() ? n.attr("ones")(Shape(a.ndim(), 3), "bool")
                                  : n.attr("asarray")(image_array(footprint), "bool");
    auto window = shape(b::as_array(fp));
    if (std::count_if(window.begin(),window.end(),[](auto w){return w > 0;}) != a.ndim())
        throw std::runtime_error("footprint.ndim (" + std::to_string(window.size()) + ") must match len(axes) (" + std::to_string(a.ndim()) + ")");
    auto coords = nb::cast<std::vector<Shape>>(n.attr("argwhere")(fp).attr("tolist")());
    if (coords.empty()) throw std::runtime_error("rank not within filter footprint size");
    bool buffer = PyArray_Check(out.ptr());
    dtype target = out.is_none() ? nb::cast<dtype>(a.dtype().attr("newbyteorder")("=")) : buffer ? b::as_array(out).dtype() : dtype::from_args(out);
    if (buffer && shape(b::as_array(out)) != shape(a)) throw std::runtime_error("output shape not correct");
    bool fast = a.ndim() == 1 && coords.size() > 2 && (a.size() >= (window[0]-1)/2 || a.size() == 1);
    bool zero = std::all_of(a.strides(), a.strides()+a.ndim(), [](auto s){return !s;});
    size_t count = coords.size();
    object result;
    if (window.empty() || std::all_of(window.begin(), window.end(), [](auto w){return w == 1;}))
        result = n.attr("array")(a, target, "copy"_a = true);
    else {
        auto source = native(a);
        if (source.dtype().num() == NPY_LONGDOUBLE && source.itemsize() > 8)
            source = contiguous(source, NPY_DOUBLE);
        dtype work = target.num() == NPY_HALF ? dtype::of<float>()
            : (target.num() == NPY_LONGDOUBLE && target.itemsize() > 8) ? dtype::of<double>()
            : nb::cast<dtype>(target.attr("newbyteorder")("="));
        int64_t integer = 0;
        double constant = number(cval);
        if (fast) {
            source = contiguous(a, a.dtype().kind() == 'f' ? float_type(a).num() : NPY_INT64);
            work = source.dtype();
            if (work.kind() == 'i') integer = nb::cast<int64_t>(work.attr("type")(cval));
            coords.clear();
            for (Py_ssize_t i = 0; i < window[0]; ++i) coords.push_back({i});
        }
        bool pair = count == 2 && count == size_t(b::as_array(fp).size());
        auto filtered = c.attr("median_filter")(source, work, window, coords, count/2, border(mode), constant,
            integer, count > 2 && !fast, fast, zero && !fast && !pair, !fast && !(count<=2 && count==size_t(b::as_array(fp).size())));
        if (truth(filtered[1])) throw nb::value_error("median is undefined for this nonfinite neighborhood");
        result = filtered[0].attr("astype")(target, "copy"_a = false);
    }
    if (!buffer) return result;
    b::check_array_storage_with_buffers(b::as_array(out));
    n.attr("copyto")(out, result, "casting"_a = "unsafe");
    return out;
}

object gabor_kernel(object frequency, object theta, object bandwidth, object sx, object sy,
                    object n_stds, object offset, object type, bool accurate) {
    auto dt = dtype::from_args(type);
    if (!std::isfinite(number(frequency))) throw nb::value_error("frequency must be finite");
    if (dt.kind() != 'c') throw nb::value_error("dtype must be complex");
    const auto n = np();
    if (sx.is_none() || sy.is_none()) {
        object power;
        if (!PyFloat_CheckExact(bandwidth.ptr()) && !PyLong_CheckExact(bandwidth.ptr()))
            power = n.attr("power")(2.,bandwidth);
        else power = nb::float_(std::pow(2.,number(bandwidth)));
        auto prefactor = nb::float_((1./pi)*std::sqrt(std::log(2.)/2.)) * (power+nb::int_(1)) / (power-nb::int_(1));
        object sigma=prefactor / frequency;
        if (sx.is_none()) sx=sigma;
        if (sy.is_none()) sy=sigma;
    }
    double ct=std::cos(number(theta)), st=std::sin(number(theta));
    auto width=[&](object x,object y) {
        double r=std::ceil(std::max({std::abs(number(n_stds*x*nb::float_(ct))),
                                     std::abs(number(n_stds*y*nb::float_(st))),1.}));
        if(!std::isfinite(r) || r>(std::numeric_limits<int>::max()-1)/2) throw nb::value_error("invalid Gabor kernel extent");
        return int(r)*2+1;
    };
    int height=width(sy,sx), columns=width(sx,sy);
    auto square=[](object v) { auto raw=PyNumber_Power(v.ptr(),nb::int_(2).ptr(),Py_None); if(!raw) throw nb::python_error(); return nb::steal<object>(raw); };
    auto sx2=square(sx),sy2=square(sy);
    object norm=nb::int_(1)/(nb::float_(2*pi)*sx*sy);
    auto freq=nb::float_(2*pi)*frequency;
    if(number(sx2)<=0 || number(sy2)<=0 || !std::isfinite(number(sx2)) || !std::isfinite(number(sy2)) ||
       !std::isfinite(number(norm)) || dt.num()==NPY_CLONGDOUBLE) {
        auto y=n.attr("arange")(-(height/2),height/2+1).attr("reshape")(-1,1);
        auto x=n.attr("arange")(-(columns/2),columns/2+1);
        auto rx=x*nb::float_(ct)+y*nb::float_(st), ry=y*nb::float_(ct)-x*nb::float_(st);
        auto z=nb::float_(-.5)*(rx*rx/sx2+ry*ry/sy2)+n.attr("complex128")(nb::steal<object>(PyComplex_FromDoubles(0.,1.)))*(freq*rx+offset);
        return n.attr("exp")(z).attr("astype")(dt)*norm;
    }
    auto result=core().attr(accurate ? "gabor_kernel_accurate" : "gabor_kernel")(
        height,columns,ct,st,number(sx2),number(sy2),number(freq),number(offset),number(norm),dt.num()==NPY_CFLOAT);
    return result.attr("astype")(dt,"copy"_a=false);
}

// The bounded Hessian kernel discards its workspace when a pass leaves the
// finite range. Keep IEEE values on these passes so they reach the eigensolver.
template<class T>
array exceptional_derivative(const array& input,int derivative_axis,object smooth,object deriv,
                             const std::vector<object>& modes,double fill) {
    array values=input;
    if (!smooth.is_valid()) return values;
    for(int axis=0;axis<input.ndim();++axis) {
        auto weights=b::as_c_array<double>(axis==derivative_axis ? deriv : smooth);
        auto output=b::alloc_c_array<T>(shape(input));
        const auto mode=static_cast<slimcv::GaussianBorder>(border(modes[axis]));
        const auto radius=weights.size()/2, stride=values.strides(axis)/Py_ssize_t(sizeof(T));
        const auto length=values.shape(axis), count=values.size();
        const auto* src=static_cast<const T*>(values.data());
        const auto* taps=weights.data();
        auto* dst=output.mutable_data();
        {
            nb::gil_scoped_release release;
            for(Py_ssize_t i=0;i<count;++i) {
                const auto at=(i/stride)%length;
                auto sample=[&](Py_ssize_t j)->double {
                    auto mapped=slimcv::detail::map_border_index(j,length,mode);
                    return mapped<0 ? fill : double(src[i+(mapped-at)*stride]);
                };
                double sum=double(src[i])*taps[radius];
                for(Py_ssize_t j=0;j<radius;++j) {
                    const double left=sample(at-radius+j),right=sample(at+radius-j);
                    sum+=(axis==derivative_axis ? left-right : left+right)*taps[j];
                }
                dst[i]=T(sum);
            }
        }
        values=output;
    }
    return values;
}

object general_ridge_response(const std::string& name,object fields,int dims,dtype dt,object alpha,
                             object beta,object& gamma_den,object sigma,object state) {
    auto n=np();
    auto square=n.attr("square");
    object eigen;
    if(dims==2) {
        object a=fields[0], b=fields[1], c=fields[2];
        auto mean=(a+c)/nb::int_(2);
        auto delta=n.attr("sqrt")(square(b)+square((a-c)/nb::int_(2)));
        eigen=n.attr("stack")(nb::make_tuple(mean+delta,mean-delta));
    } else {
        auto matrix_shape=shape(b::as_array(fields[0]));
        matrix_shape.insert(matrix_shape.end(),{dims,dims});
        auto matrix=n.attr("empty")(matrix_shape,dt);
        int index=0;
        for(int r=0;r<dims;++r) for(int c=r;c<dims;++c) {
            matrix[nb::make_tuple(nb::ellipsis(),r,c)]=fields[index];
            matrix[nb::make_tuple(nb::ellipsis(),c,r)]=fields[index++];
        }
        auto ordered=n.attr("moveaxis")(n.attr("linalg").attr("eigvalsh")(matrix),-1,0);
        eigen=ordered[nb::slice(nb::none(),nb::none(),nb::int_(-1))];
    }
    object value;
    if(name=="meijering") {
        auto matrix=n.attr("full")(nb::make_tuple(dims,dims),alpha.is_none()?object(nb::float_(1./(dims+1))):alpha,dt);
        n.attr("fill_diagonal")(matrix,1);
        auto projected=n.attr("tensordot")(matrix,eigen,1);
        object best=n.attr("abs")(projected).attr("argmax")(0)[nb::none()];
        value=n.attr("maximum")(n.attr("take_along_axis")(projected,best,0)[0],0);
        auto maximum=value.attr("max")();
        if(number(maximum)>0) value/=maximum;
    } else if(name=="sato") {
        object principal=eigen[slice(0,dims-1,1)];
        value=(sigma*sigma)*n.attr("power")(n.attr("prod")(n.attr("maximum")(principal,0),0),1./(dims-1));
    } else {
        auto magnitude=n.attr("abs")(eigen);
        auto sorted=n.attr("take_along_axis")(eigen,magnitude.attr("argsort")(0),0);
        auto l2=n.attr("maximum")(sorted[1],1.e-10);
        object ra=nb::float_(std::numeric_limits<double>::infinity()),rb=n.attr("abs")(sorted[0]);
        if(dims==2) rb=rb/l2;
        else {
            auto l3=n.attr("maximum")(sorted[2],1.e-10);
            ra=l2/l3;
            rb=rb/n.attr("sqrt")(l2*l3);
        }
        auto strength=n.attr("sqrt")(square(sorted).attr("sum")(0));
        if(gamma_den.is_none()) {
            auto gamma=strength.attr("max")()/nb::int_(2);
            if(number(gamma)==0.) gamma=nb::int_(1);
            gamma_den=nb::int_(2)*(gamma*gamma);
        }
        auto ad=nb::int_(2)*(alpha*alpha),bd=nb::int_(2)*(beta*beta);
        auto plate=nb::int_(1)-n.attr("exp")(-(ra*ra)/ad,"dtype"_a=dt);
        auto blob=n.attr("exp")(-square(rb)/bd,"dtype"_a=dt);
        value=plate*blob;
        value*=nb::int_(1)-n.attr("exp")(-square(strength)/gamma_den,"dtype"_a=dt);
    }
    return n.attr("maximum")(state.is_none()?object(nb::int_(0)):state,value);
}

object ridge(const std::string& name, object image, object sigmas, object scale_range, object scale_step,
             object alpha, object beta, object gamma, bool black, object mode, object cval) {
    auto a = image_array(image);
    if (name != "meijering" && (a.ndim() < 2 || a.ndim() > 3 || !a.size()))
        throw nb::value_error(a.size() ? "The parameter `image` must be a 2-or-3-dimensional array" : "The parameter `image` cannot be an empty array");
    if(a.dtype().kind()=='c') throw nb::value_error("complex valued input is not supported");
    auto n = np(); auto c = core();
    if (!scale_range.is_none() && !scale_step.is_none()) {
        warn("Use keyword parameter `sigmas` instead of `scale_range` and `scale_range` which will be removed in version 0.17.");
        sigmas = n.attr("arange")(scale_range[0], scale_range[1], scale_step);
    }
    auto prepared = b::as_array(c.attr("ridge_prepare")(native(a), !black));
    dtype dt = prepared.dtype();
    auto modes = axis_values(mode, int(a.ndim()));
    object state = nb::none(), gamma_den = nb::none();
    auto denominator = [](object v) { return nb::int_(2) * (v * v); };
    bool single = dt.num() == NPY_FLOAT;
    auto single_result = [&](object value) {
        return nb::cast<dtype>(n.attr("result_type")(dt, value)).num() == NPY_FLOAT;
    };
    for (auto item : nb::iter(sigmas)) {
        object sigma = nb::borrow<object>(item);
        object scaled = nb::float_(1/std::sqrt(2.)) * sigma;
        double trunc = number(sigma) > 1 ? 8 : 100;
        nb::list plans;
        object smooth, deriv;
        if (number(scaled) > 1e-15) {
            smooth = gaussian_weights(scaled, trunc);
            deriv = gaussian_weights(scaled, trunc, true);
        }
        for (int i = 0; i < a.ndim(); ++i) {
            nb::list passes;
            if (smooth.is_valid()) for (int j = 0; j < a.ndim(); ++j)
                passes.append(nb::make_tuple(j, i == j ? deriv : smooth, border(modes[j]), i == j));
            plans.append(passes);
        }
        auto fields = c.attr("hessian_matrix")(prepared, plans, cval, true, false);
        if (fields.is_none()) {
            auto differentiate=[&](const array& values,int axis) {
                return single ? exceptional_derivative<float>(values,axis,smooth,deriv,modes,number(cval))
                              : exceptional_derivative<double>(values,axis,smooth,deriv,modes,number(cval));
            };
            nb::list unlimited;
            for(int r=0;r<a.ndim();++r) {
                auto first=differentiate(prepared,r);
                for(int j=r;j<a.ndim();++j) unlimited.append(differentiate(first,j));
            }
            fields=unlimited;
        }
        object previous=state;
        if (name == "sato") {
            auto factor = sigma * sigma;
            auto output_type = state.is_none() ? dt : b::as_array(state).dtype();
            if (!single_result(factor)) output_type = dtype::of<double>();
            state = c.attr("sato_accumulate")(fields, state, output_type, number(factor), single_result(factor));
        } else if (name == "meijering") {
            state = c.attr("meijering_accumulate")(fields, state, dt, alpha.is_none() ? 1./(a.ndim()+1) : number(n.attr("asarray")(alpha,dt)));
        } else {
            if (state.is_none() && !gamma.is_none()) gamma_den = denominator(gamma);
            auto ad = denominator(alpha), bd = denominator(beta);
            auto next = c.attr("frangi_accumulate")(fields, state, dt, number(ad), number(bd), gamma_den,
                single_result(ad), single_result(bd), gamma.is_none() ? single : single_result(denominator(gamma)), single);
            if (!next.is_none()) {state = next[0]; gamma_den = next[1];}
            else state=nb::none();
        }
        if (state.is_none()) state=general_ridge_response(name,fields,int(a.ndim()),dt,alpha,beta,gamma_den,sigma,previous);
    }
    if (state.is_none()) state = n.attr("zeros_like")(image, "dtype"_a = dt, "subok"_a=black);
    return name == "hessian" ? c.attr("ridge_hessian_finish")(state) : state;
}

// NumPy 1.x linspace promotes scalar endpoints to double; 2.x keeps their
// precision. Match its separate multiply and add before rounding to the bin dtype.
template<class T, class Work>
std::vector<T> histogram_linspace(Work lo, Work hi, std::size_t bins) {
    const Work step = (hi - lo) / Work(bins);
    if (!std::isnormal(step)) return {};  // Let NumPy handle overflow and denormals.
    std::vector<T> edges(bins + 1);
    for (std::size_t i = 0; i < bins; ++i) {
        const Work offset = Work(i) * step;
        edges[i] = T(lo + offset);
    }
    edges.back() = T(hi);
    for (std::size_t i = 0; i < bins; ++i)
        if (!(edges[i] < edges[i + 1])) return {};
    return edges;
}

struct Histogram { object counts, centers; int constant = -1; };
Histogram histogram(object image, object hist, object bins) {
    auto n = np();
    if (!hist.is_none()) {
        bool pair = nb::isinstance<nb::tuple>(hist) || nb::isinstance<nb::list>(hist);
        auto counts = image_array(pair ? object(hist[0]) : hist);
        auto centers = pair ? image_array(hist[1]) : b::as_array(n.attr("arange")(counts.size()));
        if (counts.ndim()!=1 || centers.ndim()!=1 || counts.size()!=centers.size() || !counts.size())
            throw nb::value_error("histogram counts and bin centers must be matching nonempty vectors");
        if (!truth(counts[0]) || !truth(counts[counts.size()-1])) {
            auto nz = n.attr("flatnonzero")(n.attr("greater")(counts, 0));
            if (!nb::len(nz)) return {counts[slice(0,counts.size(),1)], centers[slice(0,centers.size(),1)], -1};
            if (nb::len(nz)) {
                auto sl = slice(nb::cast<Py_ssize_t>(nz[0]), nb::cast<Py_ssize_t>(nz[nb::len(nz)-1])+1, 1);
                return {counts[sl], centers[sl], -1};
            }
        }
        return {counts, centers, -1};
    }
    if (image.is_none()) {PyErr_SetString(PyExc_Exception,"Either image or hist must be provided."); throw nb::python_error();}
    auto a = image_array(image);
    if (a.dtype().kind() == 'u' || a.dtype().kind() == 'i') {
        if (!a.size()) a.attr("min")();
        if (a.dtype().num() == NPY_UINT8) {
            auto h = core().attr("histogram_u8")(a);
            return {h[0], h[1], nb::len(nb::object(h[1])) == 1 ? 1 : 0};
        }
        object low = nb::int_(a.attr("min")()), high = nb::int_(a.attr("max")());
        if (truth((high-low).attr("__ge__")(nb::int_(PY_SSIZE_T_MAX / sizeof(double)))))
            throw nb::value_error("integer histogram exceeds the addressable range");
        auto flat=a.attr("ravel")().attr("astype")("uint64","copy"_a=false);
        auto offset=n.attr("uint64")(low.attr("__and__")(nb::int_(UINT64_MAX)));
        object indices=(flat-offset).attr("astype")("intp");
        auto counts = n.attr("bincount")(indices);
        return {counts, n.attr("arange")(low, high + nb::int_(1)), low.equal(high) ? 1 : 0};
    }
    int known_constant = -1;
    const int tnum = a.dtype().num();
    if ((tnum == NPY_FLOAT || tnum == NPY_DOUBLE) && a.size() > 0 &&
        b::is_aligned_c(a) && b::is_native_byteorder(a.dtype()) && !b::has_metadata(a.dtype()) &&
        PyIndex_Check(bins.ptr()) && !PyBool_Check(bins.ptr()) && !sequence(bins)) {
        auto idx_obj = nb::steal<object>(PyNumber_Index(bins.ptr()));
        if (!idx_obj.is_valid()) throw nb::python_error();
        const Py_ssize_t nbins = nb::cast<Py_ssize_t>(idx_obj);
        if (nbins >= 1) {
            auto run_float_hist = [&]<class T>() -> Histogram {
                const auto* data = static_cast<const T*>(a.data());
                const auto count = std::size_t(a.size());
                T lo = data[0], hi = data[0];
                bool all_finite = true;
                {
                    b::optional_gil_release release(count >= 4096);
                    for (std::size_t i = 0; i < count; ++i) {
                        const T v = data[i];
                        if (!std::isfinite(v)) { all_finite = false; break; }
                        if (v < lo) lo = v;
                        if (v > hi) hi = v;
                    }
                }
                if (!all_finite) return {};
                if (lo == hi) { known_constant = 1; return {}; }
                const bool widen = std::is_same_v<T, float> && PyArray_GetNDArrayCFeatureVersion() < 0x12;
                auto edges = widen ? histogram_linspace<T>(double(lo), double(hi), std::size_t(nbins))
                                   : histogram_linspace<T>(lo, hi, std::size_t(nbins));
                if (edges.empty()) return {};
                std::vector<std::uint64_t> counts_vec;
                {
                    b::optional_gil_release release(count >= 4096);
                    counts_vec = slimcv::histogram_edges(data, count, edges.data(), std::size_t(nbins));
                }
                auto counts_arr = b::alloc_c_array<std::intptr_t>({nbins});
                auto centers_arr = b::alloc_c_array<T>({nbins});
                auto* cd = counts_arr.mutable_data();
                auto* xd = centers_arr.mutable_data();
                for (Py_ssize_t i = 0; i < nbins; ++i) {
                    cd[i] = static_cast<std::intptr_t>(counts_vec[std::size_t(i)]);
                    xd[i] = T(T(edges[std::size_t(i)] + edges[std::size_t(i) + 1]) / T(2));
                }
                return {counts_arr, centers_arr, 0};
            };
            Histogram fast = tnum == NPY_FLOAT ? run_float_hist.template operator()<float>()
                                               : run_float_hist.template operator()<double>();
            if (fast.counts.is_valid()) return fast;
        }
    }
    auto h = n.attr("histogram")(a, bins);
    object edges = h[1];
    return {h[0], (edges[slice(0, nb::len(edges)-1, 1)] + edges[slice(1, nb::len(edges), 1)]) / nb::float_(2.), known_constant};
}
object hist_threshold(const std::string& method, object image, object bins, object hist, bool all, object iterations, int classes) {
    auto n = np();
    if (!image.is_none() && (method == "otsu" || method == "multiotsu")) {
        auto a = image_array(image);
        if (a.ndim() > 2 && (a.shape(a.ndim()-1) == 3 || a.shape(a.ndim()-1) == 4))
            warn("threshold_" + method + " is expected to work correctly only for grayscale images; image shape " +
                 str(a.attr("shape")) + " looks like that of an RGB image.");
        if (method == "otsu" && a.size() && truth(n.attr("all")(n.attr("equal")(a, a.attr("ravel")()[0])))) return a.attr("ravel")()[0];
    }
    if(method=="triangle" && image.is_none()) throw nb::type_error("image is required");
    auto hist_res = histogram(image, hist, bins);
    auto& counts = hist_res.counts;
    auto& centers = hist_res.centers;
    auto c = core();
    if (method == "triangle") {
        // Explicit edges can group distinct values into one bin or exclude them all.
        if (hist_res.constant < 0) {
            const auto occupied = nb::cast<Py_ssize_t>(n.attr("count_nonzero")(counts));
            if (!occupied) throw nb::index_error("index 0 is out of bounds for axis 0 with size 0");
            hist_res.constant = occupied == 1;
        }
        if (nb::len(centers) == 1 || hist_res.constant)
            return image_array(image).attr("ravel")()[0];
    }
    if (method == "multiotsu" && hist.is_none()) counts = counts / counts.attr("sum")();
    if (method != "triangle") counts = counts.attr("astype")("float32", "copy"_a = false);
    if (method == "minimum") {
        auto limit=nb::steal<object>(PyNumber_Index(iterations.ptr()));
        if(!limit.is_valid()) throw nb::python_error();
        if(nb::cast<Py_ssize_t>(limit)<=0) throw nb::value_error("max_num_iter must be positive");
        return centers[c.attr("threshold_minimum")(counts, limit)];
    }
    if (method == "multiotsu") {
        Py_ssize_t values = nb::cast<Py_ssize_t>(n.attr("count_nonzero")(counts));
        if (classes < 2) throw nb::value_error("classes must be at least 2");
        if (values < classes)
            throw nb::value_error(("After discretization into bins, the input image has only " + std::to_string(values) +
                " different values. It cannot be thresholded in " + std::to_string(classes) + " classes. If there are more unique values before discretization, try increasing the number of bins (`nbins`).").c_str());
        if (values == classes) return centers[n.attr("flatnonzero")(counts)[slice(0, classes-1, 1)]];
        auto indices=c.attr("threshold_multiotsu")(counts, classes);
        if (nb::len(indices) != size_t(classes-1)) throw nb::value_error("multi-Otsu objective is zero at working precision");
        return centers[indices];
    }
    if ((method == "yen" || method == "isodata") && !truth(n.attr("all")(n.attr("isfinite")(counts)))) {
        auto section=slice(0,nb::len(counts)-1,1);
        if (method=="yen") {
            if (nb::len(centers)==1) return centers[0];
            auto prob=counts/counts.attr("sum")();
            auto rev=nb::slice(nb::none(),nb::none(),nb::int_(-1));
            auto cum=n.attr("cumsum")(prob);
            auto left=n.attr("cumsum")(prob*prob);
            object right=n.attr("cumsum")((prob*prob)[rev])[rev];
            auto reciprocal=n.attr("reciprocal")(left[section]*right[slice(1,nb::len(counts),1)]);
            auto mass=cum[section]*(nb::int_(1)-cum[section]);
            return centers[n.attr("argmax")(n.attr("log")(reciprocal*(mass*mass)))];
        }
        if (nb::len(centers)==1) return all?centers:object(centers[0]);
        auto weight=n.attr("cumsum")(counts);
        object above=weight[nb::len(weight)-1]-weight;
        auto moment=n.attr("cumsum")(counts*centers);
        auto low=moment[section]/weight[section];
        auto high=(moment[nb::len(moment)-1]-moment[section])/above[section];
        auto dist=(low+high)/nb::float_(2.)-centers[section];
        object result=centers[section][n.attr("greater_equal")(dist,0)&n.attr("less")(dist,centers[1]-centers[0])];
        return all ? result : object(result[0]);
    }
    if (method == "otsu") {
        auto left = n.attr("cumsum")(counts);
        auto reverse = nb::slice(nb::none(), nb::none(), nb::int_(-1));
        object right = n.attr("cumsum")(counts[reverse])[reverse];
        auto x = counts * centers;
        auto m1 = n.attr("cumsum")(x) / left;
        auto m2 = n.attr("cumsum")(x[reverse])[reverse] / right;
        auto l = slice(0, nb::len(left)-1, 1), r = slice(1, nb::len(left), 1);
        auto diff = m1[l] - m2[r];
        return centers[n.attr("argmax")(left[l] * right[r] * (diff * diff))];
    }
    if (method == "isodata" && nb::len(centers) == 1) return all ? centers : object(centers[0]);
    double width = method == "isodata" ? number(centers[1]-centers[0]) : 0.;
    auto selected = c.attr("threshold_indices")(counts, centers, method, b::as_array(centers).dtype().num()==NPY_FLOAT, true, width);
    int flags=nb::cast<int>(selected[1]);
    if(flags & 64) floating_status("divide", NPY_FPE_INVALID);
    if(flags & 1) floating_status("reciprocal", NPY_FPE_DIVIDEBYZERO);
    if(flags & 2) floating_status("multiply", NPY_FPE_INVALID);
    if(flags & 4) floating_status("log", NPY_FPE_DIVIDEBYZERO);
    if(flags & 8) floating_status("divide", NPY_FPE_INVALID);
    floating_status("divide",(flags & 32 ? NPY_FPE_DIVIDEBYZERO : 0) | (flags & 16 ? NPY_FPE_INVALID : 0));
    object result = centers[selected[0]];
    return all ? result : object(result[0]);
}

object li(object image, object tolerance, object guess, object callback) {
    auto a = image_array(image);
    auto n = np(); auto c = core();
    object scalar = a.dtype().attr("type");
    int type = a.dtype().num();
    const std::size_t block = li_reduction_block();
    if (tolerance.is_none() && guess.is_none() && callback.is_none() &&
        a.size() <= 1024 && (type == NPY_UINT8 || type == NPY_FLOAT || type == NPY_DOUBLE)) {
        auto fast = c.attr("threshold_li_default")(a, block);
        if (!fast.is_none()) return fast;
    }
    if (type == NPY_BOOL || type == NPY_UINT8 || type == NPY_UINT16 ||
        type == NPY_FLOAT || type == NPY_DOUBLE) {
        const bool tol_scalar = !tolerance.is_none() && is_real_scalar(tolerance);
        const bool has_tol = tol_scalar && truth(tolerance);
        const bool tol_ok = tolerance.is_none() || tol_scalar;
        const bool has_guess = !guess.is_none() && is_real_scalar(guess);
        const bool guess_ok = guess.is_none() || has_guess;
        const bool can_run = callback.is_none() && tol_ok && guess_ok;
        auto res = nb::cast<nb::tuple>(c.attr("threshold_li_fast")(
            a, has_tol, has_tol ? tolerance : nb::none(),
            has_guess, has_guess ? guess : nb::none(), can_run, block));
        const int kind = nb::cast<int>(res[0]);
        const double val = nb::cast<double>(res[1]);
        const bool updated = nb::cast<bool>(res[2]);
        const unsigned status = nb::cast<unsigned>(res[3]);
        const bool spacing_nan = nb::cast<bool>(res[4]);
        if (kind == 1) return n.attr("nan");
        if (kind == 2) {
            if (type == NPY_BOOL) return make_np_scalar<bool>(val != 0.0);
            if (type == NPY_UINT8) return make_np_scalar<std::uint8_t>(static_cast<std::uint8_t>(val));
            if (type == NPY_UINT16) return make_np_scalar<std::uint16_t>(static_cast<std::uint16_t>(val));
            if (type == NPY_FLOAT) return make_np_scalar<float>(static_cast<float>(val));
            return make_np_scalar<double>(val);
        }
        if (kind == 3) return nb::float_(0.);
        if (kind == 0 && can_run && !spacing_nan && status == 0) {
            if (type == NPY_FLOAT) return make_np_scalar<float>(static_cast<float>(val));
            if ((type == NPY_UINT8 || type == NPY_UINT16) && has_guess && !updated) {
                if (type == NPY_UINT8) return make_np_scalar<std::uint8_t>(static_cast<std::uint8_t>(val));
                return make_np_scalar<std::uint16_t>(static_cast<std::uint16_t>(val));
            }
            return make_np_scalar<double>(val);
        }
    }
    object values = a[n.attr("logical_not")(n.attr("isnan")(a))];
    if (!nb::len(values)) return n.attr("nan");
    if (truth(n.attr("all")(n.attr("equal")(values, values[0])))) return values[0];
    values = values[n.attr("isfinite")(values)];
    if (!nb::len(values)) return nb::float_(0.);
    object minimum = values.attr("min")();
    values -= minimum;
    bool integer = a.dtype().kind() == 'i' || a.dtype().kind() == 'u';
    if (!truth(tolerance))
        tolerance = integer ? object(nb::float_(.5)) : n.attr("diff")(n.attr("unique")(values)).attr("min")() / nb::int_(2);
    if (number(tolerance) < 0) throw nb::value_error("tolerance must be nonnegative");
    object next;
    if (guess.is_none()) next = values.attr("mean")();
    else if (PyCallable_Check(guess.ptr())) next = guess(values);
    else {
        next = guess - nb::float_(number(minimum));
        auto maximum = values.attr("max")();
        if (!(number(next)>0 && number(next)<number(maximum)))
            throw nb::value_error(("The initial guess for threshold_li must be within the range of the image. Got " +
                 str(guess) + " for image min " + str(minimum) + " and max " + str(maximum + minimum) + ".").c_str());
        next = scalar(next);
    }
    object current = nb::int_(-2) * tolerance;
    if (!callback.is_none()) callback(next + minimum);
    object centers, weights;
    if (integer) {
        // Only occupied bins contribute. This also admits wide sparse integer ranges.
        auto h = n.attr("unique")(values, "return_counts"_a = true);
        centers = h[0].attr("astype")("float64"); weights = h[1].attr("astype")("float32");
    }
    while (n.attr("absolute")(next - current) > tolerance) {
        current = next;
        object front = n.attr("greater")(integer ? centers : values,current);
        object back = n.attr("logical_not")(front), fg, bg;
        if (integer) {
            fg = n.attr("average")(centers[front], "weights"_a = weights[front]);
            bg = n.attr("average")(centers[back], "weights"_a = weights[back]);
        } else {
            fg = values[front].attr("mean")(); bg = values[back].attr("mean")();
        }
        if (number(bg) == 0) break;
        next = (bg-fg) / (n.attr("log")(bg)-n.attr("log")(fg));
        if (!callback.is_none()) callback(next + minimum);
        if (PyErr_CheckSignals()) throw nb::python_error();
    }
    return next + minimum;
}

Shape odd_window(object window, int ndim, bool block) {
    if (sequence(window) && !nb::len(window) && !block) throw nb::type_error("`pad_width` must be of integral type.");
    if (sequence(window) && nb::len(window) != size_t(ndim)) {
        if (block) throw nb::value_error("len(block_size) must equal image.ndim.");
        throw std::runtime_error("Unexpected initial index in kernel_indices");
    }
    auto values = axis_values(window, ndim);
    Shape sizes;
    for (auto v : values) {
        if(!PyIndex_Check(v.ptr())) throw nb::type_error("window sizes must be integers");
        sizes.push_back(nb::cast<Py_ssize_t>(v));
    }
    for (auto size : sizes) {
        if (size % 2 == 0) {
            auto dims = str(nb::tuple(nb::cast(sizes)));
            std::string message = block ? "block_size must be odd! Given block_size " + dims + " contains even values."
                : "Window size for `threshold_sauvola` or `threshold_niblack` must not be even on any dimension. Got " + dims;
            throw nb::value_error(message.c_str());
        }
        if (size < 0 && !block) throw nb::value_error("index can't contain negative values");
    }
    return sizes;
}
object local_stats(bool sauvola, object image, object window, object k, object r) {
    auto a = image_array(image);
    auto sizes = odd_window(window, int(a.ndim()), false);
    auto n = np();
    if (PyArray_IsScalar(window.ptr(), UnsignedInteger)) {
        // np.pad requires signed widths; promotion of window // 2 depends on NumPy.
        auto half = n.attr("floor_divide")(window, 2);
        if (!PyArray_IsScalar(half.ptr(), SignedInteger))
            throw nb::type_error("`pad_width` must be of integral type.");
    }
    if (!a.size()) throw nb::value_error("can't extend empty axis using modes other than 'constant' or 'empty'");
    auto type = float_type(a);
    if (sauvola && r.is_none()) {
        auto limits = slimcv::api::limits(a.dtype(), false);
        r = nb::float_(.5*(number(limits[1])-number(limits[0])));
    }
    if(sequence(k) || (!r.is_none() && sequence(r))) {
        auto mean=core().attr("local_threshold")(native(a),sizes,"niblack",0.,1.,type.itemsize()==8,false,type.itemsize()==8);
        auto negative=core().attr("local_threshold")(native(a),sizes,"niblack",1.,1.,type.itemsize()==8,false,type.itemsize()==8);
        auto stddev=mean-negative;
        return sauvola ? mean*(nb::int_(1)+k*(stddev/r-nb::int_(1))) : mean-k*stddev;
    }
    auto probe = n.attr("empty")(0, type);
    object area = nb::int_(1);
    for (auto v : axis_values(window, int(a.ndim()))) area *= v;
    bool d64 = b::as_array(probe / area).itemsize() == 8;
    bool r64 = sauvola && b::as_array(probe / r).itemsize() == 8;
    bool k64 = b::as_array(k * (sauvola ? probe / r : probe)).itemsize() == 8;
    return core().attr("local_threshold")(native(a), sizes, sauvola ? "sauvola" : "niblack",
                                        number(k), sauvola ? number(r) : 1., d64, r64, k64);
}
object threshold_local(object image, object block, const std::string& method, object offset, object mode, object param, double cval) {
    auto src = image_array(image);
    auto a = intensity(src, true);
    if(sequence(block) && nb::len(block)!=size_t(a.ndim())) throw nb::value_error("len(block_size) must equal image.ndim.");
    auto raw=axis_values(block,int(a.ndim()));
    Shape dims;
    for(auto value:raw) {
        if(std::fmod(number(value),2.)==0) throw nb::value_error(("block_size must be odd! Given block_size "+str(nb::tuple(nb::cast(raw)))+" contains even values.").c_str());
        if(method=="median" || method=="generic") {
            auto index=nb::steal<object>(PyNumber_Index(value.ptr()));
            if(!index.is_valid()) throw nb::python_error();
            if(PyBool_Check(value.ptr())) throw nb::type_error("an integer is required");
            dims.push_back(nb::cast<Py_ssize_t>(index));
        } else dims.push_back(nb::cast<Py_ssize_t>(nb::int_(value)));
    }
    object filtered;
    if (method == "gaussian") {
        if (param.is_none()) {
            std::vector<double> scales;
            for (auto v : raw) scales.push_back((number(v)-1)/6.);
            param = nb::cast(scales);
        }
        filtered = gaussian(a,param,mode,cval,true,4,nb::none(),nb::none());
    } else if (method == "mean" || method == "median") {
        std::vector<int> codes;
        auto modes = axis_values(mode, int(a.ndim()));
        for (size_t i = 0; i < dims.size(); ++i) {
            if (method == "mean") dims[i] = std::max<Py_ssize_t>(1,dims[i]);
            if (dims[i] < 0) throw nb::value_error("negative dimensions are not allowed");
            codes.push_back(dims[i] > 1 ? border(modes[i]) : 0);
        }
        if (method == "median" && !sequence(mode) && std::any_of(dims.begin(),dims.end(),[](auto d){return d>1;})) std::fill(codes.begin(),codes.end(),border(mode));
        if (method == "median" && sequence(mode) && std::any_of(dims.begin(),dims.end(),[](auto d){return d>1;}))
            throw std::runtime_error("A sequence of modes is not supported by non-separable rank filters");
        bool zero = src.dtype().kind() == 'f' && src.dtype().num() != NPY_HALF &&
                    std::all_of(src.strides(),src.strides()+src.ndim(),[](auto s){return !s;});
        if (method == "median" && a.ndim() == 1 && a.size() >= dims[0]/2) zero = false;
        if(method=="median" && a.size() && !truth(np().attr("isfinite")(a).attr("all")()))
            filtered=median(a,np().attr("ones")(dims,"bool"),nb::none(),mode,nb::float_(cval),"ndimage");
        else filtered = core().attr("adaptive_filter")(a,dims,codes,method == "mean" ? 0 : 1,cval,zero);
    } else if (method == "generic") {
        if (!PyCallable_Check(param.ptr())) throw nb::type_error("param must be callable for the generic method");
        auto n = np();
        nb::list widths;
        for (auto d : dims) widths.append(nb::make_tuple(d/2,d/2));
        const char* padding[] = {"symmetric","constant","edge","reflect","wrap"};
        int code = border(mode);
        auto padded = code==1 ? n.attr("pad")(a,widths,padding[code],"constant_values"_a=cval) : n.attr("pad")(a,widths,padding[code]);
        auto windows = n.attr("lib").attr("stride_tricks").attr("sliding_window_view")(padded,dims);
        filtered = n.attr("empty")(shape(a),a.dtype());
        for (auto index : nb::iter(n.attr("ndindex")(a.attr("shape")))) {
            filtered[index] = param(windows[index].attr("flatten")().attr("astype")("float64"));
        }
    } else throw nb::value_error("Invalid method specified. Please use `generic`, `gaussian`, `mean`, or `median`.");
    return filtered - offset;
}

// The one-dimensional symmetric window is generated before radial resampling.
using Samples = std::vector<double>;
Samples slepian(size_t n, double nw) {
    if (!(nw > 0 && nw < n*.5)) throw nb::value_error("NW must be positive and less than M/2.");
    Samples diag(n), off(n-1), piv(n), mult(n > 1 ? n - 1 : 0), x(n,1.);
    double lo = std::numeric_limits<double>::infinity(), hi = -lo;
    const double cos_term = std::cos(2*pi*nw/n);
    for (size_t i=0; i<n; ++i) {
        double t = .5*(double(n)-1-2.*i);
        diag[i] = t*t*cos_term;
        if (i+1<n) off[i] = .5*(i+1)*(n-i-1);
        double radius = (i ? off[i-1]:0.) + (i+1<n ? off[i]:0.);
        lo = std::min(lo,diag[i]-radius); hi = std::max(hi,diag[i]+radius);
    }
    // Sturm counts bracket the largest eigenvalue of the symmetric tridiagonal.
    for (int j=0; j<80; ++j) {
        double mid = lo + (hi-lo)*.5;
        if (mid == lo || mid == hi) break;
        double q = diag[0]-mid;
        size_t count = q<=0;
        for (size_t i=1; i<n; ++i) {
            if (std::abs(q)<1e-280) q=-1e-280;
            q = diag[i]-mid-off[i-1]*off[i-1]/q;
            count += q<=0;
        }
        if (count<n) lo=mid; else hi=mid;
    }
    const double shift = hi + std::max(1.,std::abs(hi))*1e-11;
    // Factor the shifted symmetric tridiagonal matrix once outside the 4 inverse-iteration steps.
    piv[0] = diag[0] - shift;
    for (size_t i = 1; i < n; ++i) {
        mult[i-1] = off[i-1] / piv[i-1];
        piv[i] = diag[i] - shift - mult[i-1] * off[i-1];
    }
    for (int j=0;j<4;++j) {
        for(size_t i=1;i<n;++i) x[i] -= mult[i-1]*x[i-1];
        x.back()/=piv.back();
        for(size_t i=n-1;i-->0;) x[i]=(x[i]-off[i]*x[i+1])/piv[i];
        double peak=x[n/2];
        for(double& v:x) v/=peak;
    }
    if (!(n%2)) for(double& v:x) v*=double(n)*n/(double(n)*n+nw);
    return x;
}
Samples chebyshev_window(size_t n,double attenuation) {
    double order=double(n-1);
    double beta=std::cosh(std::acosh(std::pow(10.,std::abs(attenuation)/20))/order);
    std::vector<std::complex<double>> spec(n), transformed(n);
    for(size_t i=0;i<n;++i) {
        double angle=pi*i/n, x=beta*std::cos(angle);
        double p = x>1 ? std::cosh(order*std::acosh(x)) :
                   x < -1 ? ((n%2)?1.:-1.)*std::cosh(order*std::acosh(-x)) : std::cos(order*std::acos(x));
        spec[i] = n%2 ? std::complex<double>(p) : std::polar(1.,angle)*p;
    }
    slimcv::detail::fft_c2c({n},{0},spec.data(),transformed.data(),true,b::current_workers());
    Samples w(n);
    for(size_t i=0;i<n;++i) {
        size_t k = i<n/2 ? n/2-i : i-n/2+(n%2 ? 0:1);
        w[i]=transformed[k].real();
    }
    double peak=*std::max_element(w.begin(),w.end());
    for(double& v:w) v/=peak;
    return w;
}
Samples make_window(object spec, size_t n) {
    std::vector<object> args;
    std::string name;
    if (nb::isinstance<nb::str>(spec)) name=str(spec);
    else if (nb::isinstance<nb::tuple>(spec)) {
        if (!nb::len(spec)) throw nb::index_error("tuple index out of range");
        name=str(spec[0]);
        for(size_t i=1;i<nb::len(spec);++i) args.emplace_back(spec[i]);
    } else if (PyNumber_Check(spec.ptr())) {name="kaiser"; args.push_back(spec);}
    else throw nb::value_error("invalid window type");
    std::transform(name.begin(),name.end(),name.begin(),[](unsigned char c){return char(std::tolower(c));});
    auto alias = [&](std::initializer_list<const char*> spellings,const char* canonical) {
        for (auto s:spellings) if (name==s) {name=canonical; break;}
    };
    alias({"box","ones","rect","rectangular"},"boxcar"); alias({"triangle","tri"},"triang");
    alias({"han","hanning"},"hann"); alias({"hamm","ham"},"hamming"); alias({"black","blk"},"blackman");
    alias({"bart","brt"},"bartlett"); alias({"flat","flt"},"flattop"); alias({"parz","par"},"parzen");
    alias({"bman","bmn"},"bohman"); alias({"blackharr","bkh"},"blackmanharris"); alias({"nutl","nut"},"nuttall");
    alias({"brthan","bth"},"barthann"); alias({"halfcosine"},"cosine"); alias({"sinc"},"lanczos");
    alias({"poisson"},"exponential"); alias({"tuk"},"tukey"); alias({"taylorwin"},"taylor");
    alias({"ksr"},"kaiser"); alias({"gauss","gss"},"gaussian"); alias({"general gaussian","general_gauss","ggs"},"general_gaussian");
    alias({"general cosine"},"general_cosine"); alias({"general hamming"},"general_hamming");
    alias({"cheb","cheby","chebyshev","dolph"},"chebwin");
    auto arg = [&](size_t i,double def) {return i<args.size() ? number(args[i]) : def;};
    size_t min_args=0,max_args=0;
    Samples coefficients;
    if(name=="hann") coefficients={.5,.5};
    else if(name=="hamming") coefficients={.54,.46};
    else if(name=="blackman") coefficients={.42,.5,.08};
    else if(name=="blackmanharris") coefficients={.35875,.48829,.14128,.01168};
    else if(name=="nuttall") coefficients={.3635819,.4891775,.1365995,.0106411};
    else if(name=="flattop") coefficients={.21557895,.41663158,.277263158,.083578947,.006947368};
    else if(name=="kaiser" || name=="gaussian" || name=="chebwin" || name=="dpss" || name=="general_cosine" || name=="general_hamming") min_args=max_args=1;
    else if(name=="general_gaussian") min_args=max_args=2;
    else if(name=="exponential") max_args=2;
    else if(name=="tukey") max_args=1;
    else if(name=="taylor") max_args=3;
    else if(name!="boxcar" && name!="triang" && name!="bartlett" && name!="parzen" && name!="bohman" &&
            name!="barthann" && name!="cosine" && name!="lanczos") throw nb::value_error("Unknown window type.");
    if(args.size()<min_args) throw nb::value_error("The window requires one or more parameters -- pass a tuple.");
    if(args.size()>max_args) throw nb::type_error("too many window parameters");
    if(name=="general_cosine") coefficients=nb::cast<Samples>(args[0]);
    if(name=="general_hamming") coefficients={arg(0,0),1-arg(0,0)};
    if(name=="exponential" && !args.empty() && !args[0].is_none()) throw nb::value_error("If sym==True, center must be None.");
    if(name=="chebwin" && std::abs(arg(0,0))<45) warn("This window is not suitable for spectral analysis for attenuation values lower than about 45dB because the equivalent noise bandwidth of a Chebyshev window does not grow monotonically with increasing sidelobe attenuation when the attenuation is smaller than about 45 dB.");
    if(n<2) return Samples(n,1.);
    if(name=="dpss") return slepian(n,arg(0,0));
    if(name=="chebwin") return chebyshev_window(n,arg(0,0));
    Samples taylor;
    bool normalize=true;
    if(name=="taylor") {
        int nbars=int(arg(0,4));
        if (nbars<1) throw nb::value_error("nbar must be positive");
        double a=std::acosh(std::pow(10.,arg(1,30)/20))/pi;
        double scale=double(nbars)*nbars/(a*a+std::pow(nbars-.5,2));
        for(int m=1;m<nbars;++m) {
            double f=(m%2?.5:-.5);
            for(int j=1;j<nbars;++j) {
                f*=1-double(m)*m/(scale*(a*a+std::pow(j-.5,2)));
                if(j!=m) f/=1-double(m)*m/(double(j)*j);
            }
            taylor.push_back(f);
        }
        normalize=args.size()<3 || truth(args[2]);
    }
    const double middle = (n - 1) / 2.;
    const size_t half = (n + 1) / 2;
    Samples w(n, 1.);
    auto fill_sym = [&](auto eval) {
        for (size_t i = 0; i < half; ++i) {
            const double z = eval(i);
            w[i] = z;
            w[n - 1 - i] = z;
        }
    };
    if (name == "boxcar") {
        // Already filled with 1.0
    } else if (!coefficients.empty() || name == "general_cosine") {
        const double step = 2. * pi / double(n - 1);
        const size_t m = coefficients.size();
        fill_sym([&](size_t i) {
            double z = 0.;
            const double angle = -pi + step * double(i);
            for (size_t k = 0; k < m; ++k) z += coefficients[k] * std::cos(double(k) * angle);
            return z;
        });
    } else if (name == "triang") {
        const double denom = double(n + (n % 2)) * 0.5;
        fill_sym([&](size_t i) { return 1. - std::abs(double(i) - middle) / denom; });
    } else if (name == "bartlett") {
        const double inv_nm1 = 2. / double(n - 1);
        fill_sym([&](size_t i) { return double(i) * inv_nm1; });
    } else if (name == "parzen") {
        const double quarter = double(n - 1) / 4.;
        const double inv_half_n = 2. / double(n);
        fill_sym([&](size_t i) {
            const double ax = std::abs(double(i) - middle);
            const double y = ax * inv_half_n;
            if (ax <= quarter) return 1. - 6. * y * y + 6. * y * y * y;
            const double om = 1. - y;
            return 2. * om * om * om;
        });
    } else if (name == "bohman") {
        const double inv_mid = 1. / middle;
        const double inv_pi = 1. / pi;
        fill_sym([&](size_t i) {
            if (i == 0) return 0.;
            const double v = std::abs(double(i) - middle) * inv_mid;
            const double pv = pi * v;
            return (1. - v) * std::cos(pv) + std::sin(pv) * inv_pi;
        });
    } else if (name == "barthann") {
        const double inv_nm1 = 1. / double(n - 1);
        fill_sym([&](size_t i) {
            const double u = std::abs(double(i) * inv_nm1 - 0.5);
            return 0.62 - 0.48 * u + 0.38 * std::cos(2. * pi * u);
        });
    } else if (name == "cosine") {
        const double step = pi / double(n);
        fill_sym([&](size_t i) { return std::sin(step * (double(i) + 0.5)); });
    } else if (name == "lanczos") {
        const double inv_mid = 1. / middle;
        fill_sym([&](size_t i) {
            const double x = double(i) - middle;
            if (x == 0.) return 1.;
            const double pv = pi * std::abs(x) * inv_mid;
            return std::sin(pv) / pv;
        });
    } else if (name == "exponential") {
        const double tau = arg(1, 1.);
        fill_sym([&](size_t i) { return std::exp(-std::abs(double(i) - middle) / tau); });
    } else if (name == "tukey") {
        const double alpha = arg(0, 0.5);
        const double inv_nm1 = 1. / double(n - 1);
        if (alpha >= 1.) {
            fill_sym([&](size_t i) { return 0.5 - 0.5 * std::cos(2. * pi * (double(i) * inv_nm1)); });
        } else if (alpha > 0.) {
            const double cut = alpha * 0.5;
            const double freq = 2. * pi / alpha;
            fill_sym([&](size_t i) {
                const double t = double(i) * inv_nm1;
                return t < cut ? 0.5 * (1. - std::cos(freq * t)) : 1.;
            });
        }
    } else if (name == "kaiser") {
        const double beta = std::abs(arg(0, 0.));
        if (!std::isfinite(beta)) {
            std::fill(w.begin(), w.end(), std::numeric_limits<double>::quiet_NaN());
        } else {
            const double denom = std::cyl_bessel_i(0., beta);
            const double inv_mid = 1. / middle;
            fill_sym([&](size_t i) {
                const double v = std::abs(double(i) - middle) * inv_mid;
                return std::cyl_bessel_i(0., beta * std::sqrt(std::max(0., 1. - v * v))) / denom;
            });
        }
    } else if (name == "gaussian") {
        const double sigma = arg(0, 1.);
        const double denom = 2. * sigma * sigma;
        fill_sym([&](size_t i) {
            const double x = double(i) - middle;
            return std::exp(-x * x / denom);
        });
    } else if (name == "general_gaussian") {
        const double p = arg(0, 1.);
        const double sig = arg(1, 1.);
        const double p2 = 2. * p;
        fill_sym([&](size_t i) {
            const double x = double(i) - middle;
            return std::exp(-0.5 * std::pow(std::abs(x / sig), p2));
        });
    } else if (name == "taylor") {
        const double norm_denom = normalize ? 1. + 2. * std::accumulate(taylor.begin(), taylor.end(), 0.) : 1.;
        const double step = 2. * pi / double(n);
        fill_sym([&](size_t i) {
            const double x = double(i) - middle;
            double z = 1.;
            for (size_t k = 0; k < taylor.size(); ++k)
                z += 2. * taylor[k] * std::cos(step * double(k + 1) * x);
            return normalize ? z / norm_denom : z;
        });
    }
    return w;
}
Shape window_shape(object value) {
    auto values = sequence(value) ? nb::cast<std::vector<object>>(value) : std::vector<object>{value};
    Shape dims;
    for(auto v:values) {
        double d=number(v), rounded=std::nearbyint(d);
        if(!std::isfinite(d) || std::abs(d-rounded)>1e-3 || rounded>=double(PY_SSIZE_T_MAX))
            throw nb::value_error(("Integer argument required but received "+str(value)+", check inputs.").c_str());
        if(rounded<0) throw nb::value_error("invalid shape");
        dims.push_back(Py_ssize_t(rounded));
    }
    if(dims.empty()) throw nb::value_error("Number of dimensions must be greater than zero");
    return dims;
}
object window(object spec, object size, object kwargs) {
    if (PyArray_Check(size.ptr())) b::check_array_storage_with_buffers(b::as_array(size));
    if(PyArray_Check(size.ptr()) && b::as_array(size).ndim()==0) throw nb::type_error("iteration over a 0-d array");
    auto dims=window_shape(size);
    auto length=*std::max_element(dims.begin(),dims.end());
    auto weights=make_window(spec,length);
    if(!length) throw nb::value_error("Cannot warp empty image");
    int order=1; bool clip=true;
    if(!kwargs.is_none()) {
        if(!PyDict_Check(kwargs.ptr())) throw nb::type_error("warp_kwargs must be a mapping");
        for(auto [key,value]:nb::borrow<nb::dict>(kwargs)) {
            auto k=str(key);
            if(k=="order" && !value.is_none()) {
                if(number(value)<0 || number(value)>5) throw nb::value_error("Spline interpolation order has to be in the range 0-5.");
                object index=nb::steal<object>(PyNumber_Index(value.ptr()));
                if(!index.is_valid()) throw nb::python_error();
                order=nb::cast<int>(index);
            } else if(k=="clip") clip=truth(value);
            else if(k=="output_shape") window_shape(nb::borrow<object>(value));
            else if(k!="map_args" && k!="preserve_range" && k!="order")
                throw nb::type_error(("unexpected or duplicate warp keyword '"+k+"'").c_str());
        }
    }

    auto result = b::alloc_c_array<double>(dims);
    const size_t count = result.size();
    const int workers = b::current_workers();
    double lo = *std::min_element(weights.begin(), weights.end());
    double hi = *std::max_element(weights.begin(), weights.end());
    const double center = (length - 1) * 0.5;
    std::vector<double> step(dims.size());
    for (size_t j = 0; j < dims.size(); ++j) step[j] = dims[j] ? double(length) / double(dims[j]) : 0.;
    {
        nb::gil_scoped_release release;
        auto* dst = result.mutable_data();
        const bool all_nan = clip && count &&
            std::all_of(weights.begin(), weights.end(), [](double x) { return std::isnan(x); });
        if (all_nan) {
            std::fill_n(dst, count, std::numeric_limits<double>::quiet_NaN());
        } else if (count) {
            std::vector<double> spline_coeff;
            constexpr int pad = 12;
            if (order > 1) {
                spline_coeff.assign(weights.size() + 2 * pad, 0.);
                std::copy(weights.begin(), weights.end(), spline_coeff.begin() + pad);
                slimcv::detail::spline_filter_into(
                    spline_coeff.data(), spline_coeff.data(), {spline_coeff.size()},
                    order, slimcv::GaussianBorder::constant);
            }
            auto sample_spline = [&](const float* c_ptr, double* out_ptr, size_t n_pts) {
                for (size_t i = 0; i < n_pts; ++i) {
                    const double x = double(c_ptr[i]) + pad;
                    const auto taps = slimcv::detail::spline_weights(x, order);
                    const auto start = Py_ssize_t(std::floor(x + (order % 2 ? 0. : 0.5))) - order / 2;
                    double value = 0.;
                    for (int j = 0; j <= order; ++j)
                        if (start + j >= 0 && size_t(start + j) < spline_coeff.size())
                            value += spline_coeff[size_t(start + j)] * taps[j];
                    out_ptr[i] = value;
                }
            };
            if (dims.size() == 2) {
                const size_t H = size_t(dims[0]), W = size_t(dims[1]);
                const bool sym_y = (dims[0] == length);
                const bool sym_x = (dims[1] == length);
                const size_t rows_calc = sym_y ? (H + 1) / 2 : H;
                const size_t cols_calc = sym_x ? (W + 1) / 2 : W;
                std::vector<double> y2(rows_calc), x2(cols_calc);
                for (size_t r = 0; r < rows_calc; ++r) {
                    const double v = double(r) * step[0] - center;
                    y2[r] = v * v;
                }
                for (size_t c = 0; c < cols_calc; ++c) {
                    const double v = double(c) * step[1] - center;
                    x2[c] = v * v;
                }
                const int team = slimcv::detail::active_workers(rows_calc * cols_calc);
                slimcv::detail::partition(rows_calc, team, [&](size_t r_begin, size_t r_end, size_t) {
                    std::vector<float> row_coords(cols_calc);
                    for (size_t r = r_begin; r < r_end; ++r) {
                        const double yr = y2[r];
                        for (size_t c = 0; c < cols_calc; ++c)
                            row_coords[c] = float(std::sqrt(yr + x2[c]) + center);
                        auto* row_dst = dst + r * W;
                        if (order <= 1) {
                            slimcv::detail::window_sample(
                                weights.data(), weights.size(), row_coords.data(), cols_calc, row_dst, order, 1);
                        } else {
                            sample_spline(row_coords.data(), row_dst, cols_calc);
                        }
                        if (sym_x) {
                            for (size_t c = 0; c < W - cols_calc; ++c)
                                row_dst[W - 1 - c] = row_dst[c];
                        }
                        if (sym_y && r != H - 1 - r) {
                            std::memcpy(dst + (H - 1 - r) * W, row_dst, W * sizeof(double));
                        }
                    }
                });
                if (clip) {
                    double min_v = dst[0], max_v = dst[0];
                    for (size_t r = 0; r < rows_calc; ++r) {
                        const auto* row_p = dst + r * W;
                        for (size_t c = 0; c < cols_calc; ++c) {
                            const double v = row_p[c];
                            if (v < min_v) min_v = v;
                            if (v > max_v) max_v = v;
                        }
                    }
                    if (min_v <= 0. && max_v >= 0.) { lo = std::min(lo, 0.); hi = std::max(hi, 0.); }
                    if (min_v < lo || max_v > hi) {
                        slimcv::detail::partition(count, slimcv::detail::active_workers(count),
                                                  [&](size_t b, size_t e, size_t) {
                            for (size_t i = b; i < e; ++i) dst[i] = std::clamp(dst[i], lo, hi);
                        });
                    }
                }
            } else {
                std::vector<float> coords(count);
                Shape idx(dims.size(), 0);
                for (size_t i = 0; i < count; ++i) {
                    double dist = 0.;
                    for (size_t j = 0; j < dims.size(); ++j) {
                        const double x = double(idx[j]) * step[j] - center;
                        dist += x * x;
                    }
                    coords[i] = float(std::sqrt(dist) + center);
                    for (size_t j = dims.size(); j-- > 0;) { if (++idx[j] < dims[j]) break; idx[j] = 0; }
                }
                if (order <= 1) {
                    slimcv::detail::window_sample(weights.data(), weights.size(), coords.data(), count, dst, order, workers);
                } else {
                    sample_spline(coords.data(), dst, count);
                }
                if (clip) {
                    auto extremes = std::minmax_element(dst, dst + count);
                    if (*extremes.first <= 0. && *extremes.second >= 0.) { lo = std::min(lo, 0.); hi = std::max(hi, 0.); }
                    if (*extremes.first < lo || *extremes.second > hi) {
                        for (size_t i = 0; i < count; ++i) dst[i] = std::clamp(dst[i], lo, hi);
                    }
                }
            }
        }
    }
    return result;
}

object butterworth(object image, object cutoff, bool high, object order, object channel, bool squared, object padding) {
    auto a=image_array(image);
    Py_ssize_t pad=0;
    if(truth(padding)) {
        auto index=nb::steal<object>(PyNumber_Index(padding.ptr()));
        if(!index.is_valid()) throw nb::python_error();
        pad=nb::cast<Py_ssize_t>(index);
    }
    auto original=pad ? shape(a) : Shape{};
    auto n=np(); auto c=core();
    if(pad<0) throw nb::value_error("npad must be >= 0");
    if(pad) a=b::as_array(n.attr("pad")(a,pad,"mode"_a="edge"));
    double ratio=number(cutoff);
    if(ratio<0 || ratio>.5) throw nb::value_error("cutoff_frequency_ratio should be in the range [0, 0.5]");
    bool real=a.dtype().kind()!='c';
    if (!channel.is_none() && !PyIndex_Check(channel.ptr())) throw nb::type_error("channel_axis must be an integer");
    auto skip=b::resolve_channel_axis(channel,a.ndim());
    Shape axes;
    for(int i=0;i<a.ndim();++i) if(!skip || *skip!=i) axes.push_back(i);
    if(axes.empty()) throw nb::value_error("at least one transform axis is required");
    const int workers = b::current_workers();
    auto dt = real ? float_type(a) : a.dtype();
    const bool order_real = is_real_scalar(order);
    const double ord = order_real ? number(order) : 0.;
    const bool spec_is_f64 = (dt.num() == NPY_DOUBLE || dt.num() == NPY_CDOUBLE);
    const bool fast_eligible = ratio > 0. && std::isfinite(ratio) && order_real &&
        std::isfinite(ord) && ord > 0. &&
        (spec_is_f64 || PyFloat_CheckExact(order.ptr()) || PyLong_CheckExact(order.ptr()) ||
         nb::cast<dtype>(n.attr("result_type")(dt, order)).num() == dt.num());
    object result;
    if (fast_eligible) {
        auto spectrum_obj = real ? c.attr("fft_r2c")(a, axes, workers) : c.attr("fft_c2c")(a, axes, true, workers);
        auto spec_arr = b::as_array(spectrum_obj);
        const int ndim = int(spec_arr.ndim());
        std::array<slimcv::detail::ButterworthAxis, b::numpy_max_rank> layout;
        for (int ax = 0; ax < ndim; ++ax)
            layout[ax] = {a.shape(ax), a.strides(ax), spec_arr.shape(ax), spec_arr.strides(ax)};
        const auto input_type = a.dtype();
        const slimcv::detail::ButterworthOptions options{
            ratio, ord, pad, int(skip.value_or(-1)), input_type.num(), input_type.byteorder(), real, high, squared};
        const size_t total = size_t(spec_arr.size());
        auto apply_mask = [&]<class T>() {
            auto* spec = static_cast<std::complex<T>*>(spec_arr.mutable_data());
            b::optional_gil_release release(total >= 4096);
            slimcv::detail::apply_butterworth_mask(spec, total, {layout.data(), size_t(ndim)}, options);
        };
        if (spec_arr.dtype().num() == NPY_CFLOAT) apply_mask.template operator()<float>();
        else apply_mask.template operator()<double>();
        result = real ? c.attr("fft_c2r")(spectrum_obj, shape(a), axes, workers)
                      : c.attr("fft_c2c")(spectrum_obj, axes, false, workers);
    } else {
        object distance;
        for(auto axis:axes) {
            auto d=a.shape(axis);
            auto freq=n.attr("arange")(-(d/2),(d-1)/2+1)/(nb::int_(d)*cutoff);
            freq=n.attr("roll")(freq*freq,-(d/2));
            if(real && axis==axes.back()) freq=freq[slice(0,d/2+1,1)];
            Shape grid(a.ndim(),1);grid[axis]=nb::len(freq);
            auto term=freq.attr("reshape")(grid);
            distance=distance.is_valid() ? distance+term : term;
        }
        auto q=n.attr("power")(distance.attr("astype")(dt),order);
        auto mask=nb::int_(1)/(nb::int_(1)+q);
        if(high) mask*=q;
        if(!squared) mask=n.attr("sqrt")(mask);
        auto spectrum=real ? c.attr("fft_r2c")(a,axes,workers) : c.attr("fft_c2c")(a,axes,true,workers);
        spectrum=mask*spectrum;
        result=real ? c.attr("fft_c2r")(spectrum,shape(a),axes,workers) : c.attr("fft_c2c")(spectrum,axes,false,workers);
    }
    if(!pad) return result;
    nb::list slices;
    for(auto d:original) slices.append(slice(pad,pad+d,1));
    return result[nb::tuple(slices)];
}

object fft2(const array& a,bool forward) {
    return core().attr("fft_c2c")(a,nb::make_tuple(0,1),forward,b::current_workers());
}
array padded(const array& a,const Shape& dims) {
    auto result=np().attr("zeros")(dims,a.dtype());
    b::check_array_storage_with_buffers(a);
    result[nb::make_tuple(slice(0,a.shape(0),1),slice(0,a.shape(1),1))]=a;
    return b::as_array(result);
}
object crop_center(const array& a,const Shape& dims) {
    nb::list slices;
    for(int i=0;i<2;++i) {
        auto start=(a.shape(i)-dims[i])/2;
        slices.append(slice(start,start+dims[i],1));
    }
    return a[nb::tuple(slices)];
}
struct LPI {
    object response, params, cache=nb::none();
    LPI(object impulse, object kwargs):response(impulse),params(kwargs) {
        if(!PyCallable_Check(response.ptr())) throw nb::value_error("Impulse response must be a callable.");
        if(!PyMapping_Check(params.ptr()) || !nb::hasattr(params,"keys"))
            throw nb::type_error("filter_params must be a mapping");
    }
    nb::tuple prepare(object input) {
        auto a=image_array(input);check_2d(a,"data");
        if(a.dtype().kind()=='c') throw nb::value_error("complex valued input is not supported");
        a=intensity(a,true);
        Shape dims=shape(a), odd=dims, full=dims;
        for(int i=0;i<2;++i) {odd[i]+=!(dims[i]%2);full[i]=2*dims[i]-1;}
        if(cache.is_none() || shape(b::as_array(cache))!=full) {
            auto n=np();
            auto grid=n.attr("indices")(odd,"dtype"_a="float64");
            for(int i=0;i<2;++i) grid[i]=grid[i]+nb::float_(double(odd[i]-dims[i])-(odd[i]-1)/2.);
            auto coords=grid.attr("reshape")(2,-1).attr("T").attr("astype")(float_type(a),"copy"_a=false);
            object row=coords[nb::make_tuple(nb::ellipsis(),0)],col=coords[nb::make_tuple(nb::ellipsis(),1)];
            auto kernel=response(row,col,**params).attr("reshape")(odd);
            cache=fft2(padded(image_array(kernel),full),true);
        }
        auto spectrum=fft2(padded(a,full),true);
        b::check_array_storage_with_buffers(b::as_array(cache));
        return nb::make_tuple(cache,spectrum);
    }
    object forward(object input) {
        auto dims=shape(image_array(input));
        auto spectra=prepare(input);
        auto result=b::as_array(fft2(b::as_array(spectra[0]*spectra[1]),false));
        return np().attr("absolute")(crop_center(result,dims));
    }
};
object lpi_filter(int method,object data,object response,object params,object parameter,object predefined) {
    auto a=image_array(data);check_2d(a,"data");
    if(method==2 && !PyFloat_Check(parameter.ptr())) check_2d(image_array(parameter),"K");
    nb::tuple spectra;
    if(predefined.is_none()) {
        LPI filter(response,params.is_none()?object(nb::dict()):params);
        if(a.dtype().kind()=='c') throw nb::value_error("complex valued input is not supported");
        auto img = intensity(a, true);
        const Shape dims = shape(img);
        const Shape odd = {dims[0] + !(dims[0] % 2), dims[1] + !(dims[1] % 2)};
        const Shape full = {2 * dims[0] - 1, 2 * dims[1] - 1};
        auto n = np();
        auto grid = n.attr("indices")(odd, "dtype"_a = "float64");
        for (int i = 0; i < 2; ++i) grid[i] = grid[i] + nb::float_(double(odd[i] - dims[i]) - (odd[i] - 1) / 2.);
        auto coords = grid.attr("reshape")(2, -1).attr("T").attr("astype")(float_type(a), "copy"_a = false);
        object row = coords[nb::make_tuple(nb::ellipsis(), 0)], col = coords[nb::make_tuple(nb::ellipsis(), 1)];
        auto kernel_arr = image_array(filter.response(row, col, **filter.params).attr("reshape")(odd));
        const bool real_psf = (kernel_arr.dtype().kind() != 'c');
        const bool scalar_param = (method == 0) ||
            (method == 1 && is_real_scalar(parameter)) ||
            (method == 2 && PyFloat_Check(parameter.ptr()));
        bool use_f32 = (img.dtype().num() == NPY_FLOAT) &&
            (kernel_arr.dtype().kind() == 'f' && kernel_arr.itemsize() <= 4);
        bool mixed_wiener_promo = false;
        if (use_f32 && method == 2 && !PyFloat_CheckExact(parameter.ptr())) {
            mixed_wiener_promo = (nb::cast<dtype>(n.attr("result_type")(dtype::of<float>(), parameter)).num() != NPY_FLOAT);
        }
        if (real_psf && scalar_param && !mixed_wiener_promo) {
            const double param_val = (method == 0) ? 0. : number(parameter);
            const int workers = b::current_workers();
            const int target_num = use_f32 ? NPY_FLOAT : NPY_DOUBLE;
            auto img_c = contiguous(img, target_num);
            auto ker_c = contiguous(kernel_arr, target_num);
            auto run_r2c = [&]<class T>() -> object {
                const auto H = size_t(dims[0]), W = size_t(dims[1]);
                const auto OH = size_t(odd[0]), OW = size_t(odd[1]);
                const auto FH = size_t(full[0]), FW = size_t(full[1]);
                const auto SW = FW / 2 + 1;
                const auto* img_ptr = static_cast<const T*>(img_c.data());
                const auto* ker_ptr = static_cast<const T*>(ker_c.data());
                auto out_arr = b::alloc_c_array<T>(dims);
                auto* out_ptr = out_arr.mutable_data();
                {
                    nb::gil_scoped_release release;
                    std::vector<T> pad_buf(FH * FW, T(0));
                    for (size_t r = 0; r < OH; ++r)
                        std::copy_n(ker_ptr + r * OW, OW, pad_buf.data() + r * FW);
                    std::vector<std::complex<T>> F(FH * SW), G(FH * SW);
                    const std::vector<size_t> fshape{FH, FW}, faxes{0, 1};
                    slimcv::detail::fft_r2c(fshape, faxes, pad_buf.data(), F.data(), workers);
                    for (size_t r = 0; r < OH; ++r)
                        std::fill_n(pad_buf.data() + r * FW, OW, T(0));
                    for (size_t r = 0; r < H; ++r)
                        std::copy_n(img_ptr + r * W, W, pad_buf.data() + r * FW);
                    slimcv::detail::fft_r2c(fshape, faxes, pad_buf.data(), G.data(), workers);
                    const size_t spec_n = FH * SW;
                    const int team = slimcv::detail::active_workers(spec_n);
                    const T eps = std::numeric_limits<T>::epsilon();
                    const T pval = T(param_val);
                    const T qnan = std::numeric_limits<T>::quiet_NaN();
                    slimcv::detail::partition(spec_n, team, [&](size_t begin, size_t end, size_t) {
                        if (method == 0) {
                            for (size_t i = begin; i < end; ++i) G[i] *= F[i];
                        } else if (method == 1) {
                            for (size_t i = begin; i < end; ++i) {
                                auto f = F[i];
                                const T af = std::abs(f);
                                if (af == T(0)) {
                                    if (std::numeric_limits<T>::infinity() > pval)
                                        G[i] *= std::complex<T>(pval, T(0));
                                    else
                                        G[i] = {qnan, qnan};
                                    continue;
                                }
                                if (af < eps) f = (f / af) * eps;
                                auto gain = std::complex<T>(T(1)) / f;
                                const T ag = std::abs(gain);
                                if (ag > pval) gain = (gain / ag) * pval;
                                G[i] *= gain;
                            }
                        } else {
                            for (size_t i = begin; i < end; ++i) {
                                auto f = F[i];
                                const T af = std::abs(f);
                                if (af == T(0)) {
                                    G[i] = {qnan, qnan};
                                    continue;
                                }
                                if (af < eps) f = (f / af) * eps;
                                const auto gain = std::complex<T>(T(1)) / f;
                                const T power = std::norm(f);
                                G[i] *= (gain * power) / (power + pval);
                            }
                        }
                    });
                    slimcv::detail::fft_c2r(fshape, faxes, G.data(), pad_buf.data(), workers);
                    const size_t start_r = (FH - H) / 2, start_c = (FW - W) / 2;
                    const size_t shift_r = (method == 0) ? 0 : (FH / 2);
                    const size_t shift_c = (method == 0) ? 0 : (FW / 2);
                    const int out_team = slimcv::detail::active_workers(H * W);
                    slimcv::detail::partition(H, out_team, [&](size_t r_begin, size_t r_end, size_t) {
                        for (size_t r = r_begin; r < r_end; ++r) {
                            const size_t sr = (start_r + r + shift_r) % FH;
                            const auto* src_row = pad_buf.data() + sr * FW;
                            auto* dst_row = out_ptr + r * W;
                            if (shift_c == 0) {
                                for (size_t c = 0; c < W; ++c) dst_row[c] = std::abs(src_row[start_c + c]);
                            } else {
                                const size_t c0 = (start_c + shift_c) % FW;
                                const size_t first_len = std::min(W, FW - c0);
                                for (size_t c = 0; c < first_len; ++c) dst_row[c] = std::abs(src_row[c0 + c]);
                                for (size_t c = first_len; c < W; ++c) dst_row[c] = std::abs(src_row[c - first_len]);
                            }
                        }
                    });
                }
                return out_arr;
            };
            return use_f32 ? run_r2c.template operator()<float>() : run_r2c.template operator()<double>();
        }
        auto cache_spec = fft2(padded(kernel_arr, full), true);
        auto img_spec = fft2(padded(img, full), true);
        if (method == 0) {
            auto res = b::as_array(fft2(b::as_array(cache_spec * img_spec), false));
            return n.attr("absolute")(crop_center(res, dims));
        }
        spectra = nb::make_tuple(cache_spec, img_spec);
    } else {
        if(method==0) return predefined(data);
        spectra=nb::cast<nb::tuple>(predefined.attr("_prepare")(data));
    }
    auto n=np();
    auto f=image_array(spectra[0]),g=image_array(spectra[1]);
    object eps=n.attr("finfo")(f.attr("real").attr("dtype")).attr("eps");
    auto weak=n.attr("less")(n.attr("abs")(f),eps);
    f[weak]=n.attr("sign")(f[weak])*eps;
    object gain=nb::int_(1)/f;
    if(method==1) {
        auto limit=n.attr("greater")(n.attr("abs")(gain),parameter);
        gain[limit]=n.attr("sign")(gain[limit])*parameter;
    } else {
        auto power=n.attr("square")(n.attr("abs")(f));
        gain*=power;
        gain=gain/(power+parameter);
    }
    auto space=b::as_array(fft2(b::as_array(g*gain),false));
    auto shifted=n.attr("roll")(space,nb::make_tuple(-(space.shape(0)/2),-(space.shape(1)/2)),nb::make_tuple(0,1));
    return n.attr("absolute")(crop_center(b::as_array(shifted),shape(a)));
}

slimcv::ConvolveMode parse_conv_mode(const std::string& m) {
    if (m == "full") return slimcv::ConvolveMode::full;
    if (m == "same") return slimcv::ConvolveMode::same;
    if (m == "valid") return slimcv::ConvolveMode::valid;
    throw nb::value_error("mode must be 'full', 'same', or 'valid'");
}

slimcv::ConvolveBorder parse_conv_border(const std::string& m) {
    if (m == "reflect") return slimcv::ConvolveBorder::reflect;
    if (m == "constant") return slimcv::ConvolveBorder::constant;
    if (m == "nearest") return slimcv::ConvolveBorder::nearest;
    if (m == "mirror") return slimcv::ConvolveBorder::mirror;
    if (m == "wrap") return slimcv::ConvolveBorder::wrap;
    throw nb::value_error("mode must be 'reflect', 'constant', 'nearest', 'mirror', or 'wrap'");
}

template <class T>
object run_fft_conv_typed(const array& a1, const array& a2, slimcv::ConvolveMode mode, bool oa) {
    auto c1 = b::as_c_array<T>(a1);
    auto c2 = b::as_c_array<T>(a2);
    const auto ndim = c1.ndim();
    if (ndim == 0 || ndim != c2.ndim()) throw nb::value_error("inputs must have matching nonzero rank");
    std::vector<std::size_t> s1(static_cast<std::size_t>(ndim));
    std::vector<std::size_t> s2(static_cast<std::size_t>(ndim));
    bool s1_ge_s2 = true, s2_ge_s1 = true;
    for (Py_ssize_t d = 0; d < ndim; ++d) {
        const auto ud = static_cast<std::size_t>(d);
        s1[ud] = static_cast<std::size_t>(c1.shape(d));
        s2[ud] = static_cast<std::size_t>(c2.shape(d));
        if (s1[ud] < s2[ud]) s1_ge_s2 = false;
        if (s2[ud] < s1[ud]) s2_ge_s1 = false;
    }
    if (mode == slimcv::ConvolveMode::valid && !s1_ge_s2 && !s2_ge_s1) {
        throw nb::value_error("for 'valid' mode, one array must be at least as large as the other in every dimension");
    }
    std::vector<Py_ssize_t> out_shape(static_cast<std::size_t>(ndim));
    for (std::size_t d = 0; d < static_cast<std::size_t>(ndim); ++d) {
        if (mode == slimcv::ConvolveMode::full) out_shape[d] = static_cast<Py_ssize_t>(s1[d] + s2[d] - 1);
        else if (mode == slimcv::ConvolveMode::same) out_shape[d] = static_cast<Py_ssize_t>(s1[d]);
        else out_shape[d] = static_cast<Py_ssize_t>(s1_ge_s2 ? (s1[d] - s2[d] + 1) : (s2[d] - s1[d] + 1));
    }
    auto out = b::alloc_c_array<T>(out_shape);
    const T* p1 = c1.data();
    const T* p2 = c2.data();
    T* pd = out.mutable_data();
    {
        nb::gil_scoped_release release;
        if (oa) slimcv::oaconvolve_into(p1, s1, p2, s2, pd, mode);
        else slimcv::fftconvolve_into(p1, s1, p2, s2, pd, mode);
    }
    return out;
}

object run_fft_conv(object in1, object in2, const std::string& mode_str, bool oa) {
    auto a1 = b::as_array(in1, 1);
    auto a2 = b::as_array(in2, 1);
    auto mode = parse_conv_mode(mode_str);
    const bool single = (a1.dtype().num() == NPY_FLOAT && a2.dtype().num() == NPY_FLOAT);
    return single ? run_fft_conv_typed<float>(a1, a2, mode, oa)
                  : run_fft_conv_typed<double>(a1, a2, mode, oa);
}

template <class T>
object run_nd_conv_typed(const array& a, const array& k, slimcv::ConvolveBorder border, double cval, bool is_conv) {
    auto ca = b::as_c_array<T>(a);
    auto ck = b::as_c_array<T>(k);
    const auto ndim = ca.ndim();
    if (ndim == 0 || ndim != ck.ndim()) throw nb::value_error("input and weights must have matching nonzero rank");
    std::vector<std::size_t> sa(static_cast<std::size_t>(ndim));
    std::vector<std::size_t> sk(static_cast<std::size_t>(ndim));
    std::vector<Py_ssize_t> out_shape(static_cast<std::size_t>(ndim));
    for (Py_ssize_t d = 0; d < ndim; ++d) {
        const auto ud = static_cast<std::size_t>(d);
        sa[ud] = static_cast<std::size_t>(ca.shape(d));
        sk[ud] = static_cast<std::size_t>(ck.shape(d));
        out_shape[ud] = ca.shape(d);
    }
    auto out = b::alloc_c_array<T>(out_shape);
    const T* pa = ca.data();
    const T* pk = ck.data();
    T* pd = out.mutable_data();
    {
        nb::gil_scoped_release release;
        if (is_conv) slimcv::convolve_into(pa, sa, pk, sk, pd, border, static_cast<T>(cval));
        else slimcv::correlate_into(pa, sa, pk, sk, pd, border, static_cast<T>(cval));
    }
    return out;
}

object run_nd_conv(object input, object weights, const std::string& mode_str, double cval, bool is_conv) {
    auto a = b::as_array(input, 1);
    auto k = b::as_array(weights, 1);
    auto border = parse_conv_border(mode_str);
    const bool single = (a.dtype().num() == NPY_FLOAT && (k.dtype().num() == NPY_FLOAT || k.dtype().kind() == 'f'));
    if (a.dtype().num() == NPY_FLOAT && k.dtype().num() == NPY_FLOAT) {
        return run_nd_conv_typed<float>(a, k, border, cval, is_conv);
    }
    (void)single;
    return run_nd_conv_typed<double>(a, k, border, cval, is_conv);
}
} // namespace

void bind_api_filters(nb::module_& m) {
    auto sub = m.def_submodule("filters");
    sub.attr("__file__") = nb::none();
    sub.attr("__path__") = nb::list();
    auto none=nb::none();
    sub.def("gaussian",&gaussian,"image"_a,"sigma"_a=1.,nb::kw_only(),"mode"_a="nearest","cval"_a=0.,
        "preserve_range"_a=false,"truncate"_a=4.,"channel_axis"_a=none,"out"_a=none);
    sub.def("difference_of_gaussians",&dog,"image"_a,"low_sigma"_a,"high_sigma"_a=none,nb::kw_only(),
        "mode"_a="nearest","cval"_a=0.,"channel_axis"_a=none,"truncate"_a=4.);
    sub.def("unsharp_mask",&unsharp,"image"_a,"radius"_a=1.,"amount"_a=1.,"preserve_range"_a=false,nb::kw_only(),"channel_axis"_a=none);
    for(std::string name:{"sobel","prewitt","scharr","farid"}) {
        sub.def(name.c_str(),[name](object a,object mask,object axis,object mode,object cval) {
            return edge(name,a,mask,axis,mode,cval,-1);
        },"image"_a,"mask"_a=none,nb::kw_only(),"axis"_a=none,"mode"_a="reflect","cval"_a=0.);
        for(int dir=0;dir<2;++dir) {
            auto fn=[name,dir](object a,object mask){return edge(name,a,mask,nb::none(),nb::str("reflect"),nb::int_(0),dir);};
            std::string public_name=name+(dir ? "_v":"_h");
            if(name=="farid") sub.def(public_name.c_str(),fn,"image"_a,nb::kw_only(),"mask"_a=none);
            else sub.def(public_name.c_str(),fn,"image"_a,"mask"_a=none);
        }
    }
    sub.def("laplace",[](object a,int k,object mask){return small_edge(0,a,mask,k);},"image"_a,"ksize"_a=3,"mask"_a=none);
    const char* roberts[]={"roberts","roberts_pos_diag","roberts_neg_diag"};
    for(int i=0;i<3;++i) sub.def(roberts[i],[i](object a,object mask){return small_edge(i+1,a,mask,3);},"image"_a,"mask"_a=none);
    sub.def("correlate_sparse",&sparse,"image"_a,"kernel"_a,"mode"_a="reflect");
    sub.def("median",&median,"image"_a,"footprint"_a=none,"out"_a=none,"mode"_a="nearest","cval"_a=0.,"behavior"_a="ndimage");
    sub.def("rank_order",[](object image)->object {
        auto a=image_array(image);
        if(!a.size()) throw nb::index_error("index -1 is out of bounds for axis 0 with size 0");
        auto result=core().attr("rank_order")(native(a),a);
        if(!result.is_none()) {
            if(nb::isinstance(image,np().attr("memmap"))) return nb::make_tuple(result[0].attr("view")(np().attr("memmap")),result[1]);
            return result;
        }
        auto n=np(); auto flat=a.attr("flatten")(); auto sorted=n.attr("argsort")(flat);
        auto values=flat[sorted];auto different=n.attr("not_equal")(values[slice(1,a.size(),1)],values[slice(0,a.size()-1,1)]);
        auto ids=n.attr("empty")(a.size(),n.attr("min_scalar_type")(a.size()));
        ids[0]=0; ids[slice(1,a.size(),1)]=n.attr("cumsum")(different);
        auto inverse=n.attr("empty_like")(ids);inverse[sorted]=ids;
        auto uniq=n.attr("empty")(nb::cast<Py_ssize_t>(ids[a.size()-1])+1,a.dtype());
        uniq[0]=values[0];
        uniq[slice(1,nb::len(uniq),1)]=values[slice(1,a.size(),1)][different];
        return nb::make_tuple(inverse.attr("reshape")(shape(a)),uniq);
    },"image"_a);
    sub.def("apply_hysteresis_threshold",[](object image,object low,object high)->object{
        auto a=image_array(image);auto n=np();
        const auto dt=a.dtype();
        const auto kind=dt.kind();
        const bool floating=dt.num()==NPY_FLOAT || dt.num()==NPY_DOUBLE;
        const bool integer=kind=='i' || kind=='u';
        const auto bound=[](nb::handle value,double& out) {
            if(PyFloat_CheckExact(value.ptr())) {
                out=PyFloat_AS_DOUBLE(value.ptr());
                std::uint64_t bits;
                std::memcpy(&bits,&out,sizeof(bits));
                const auto magnitude=bits & UINT64_C(0x7fffffffffffffff);
                return magnitude<=UINT64_C(0x7ff0000000000000) || magnitude>=UINT64_C(0x7ff8000000000000);
            }
            if(PyBool_Check(value.ptr())) {
                out=value.ptr()==Py_True ? 1 : 0;
                return true;
            }
            if(!PyLong_CheckExact(value.ptr()))return false;
            int overflow=0;
            const auto number=PyLong_AsLongLongAndOverflow(value.ptr(),&overflow);
            if(overflow || number<INT32_MIN || number>INT32_MAX)return false;
            out=static_cast<double>(number);
            return true;
        };
        double lo,hi;
        if((floating || integer) && a.ndim() && a.size() && b::is_exact_ndarray(a) &&
           b::is_aligned_c(a) && b::is_native_byteorder(dt) && !b::has_metadata(dt) &&
           bound(low,lo) && bound(high,hi) && !std::isnan(hi)) {
            const bool float_bounds=PyFloat_CheckExact(low.ptr()) || PyFloat_CheckExact(high.ptr());
            const auto bytes=dt.itemsize();
            double weak_cut=std::isnan(lo) ? lo : std::min(lo,hi),strong_cut=hi;
            bool eligible=floating;
            if(integer && !float_bounds && (bytes==1 || bytes==2 || bytes==4 || bytes==8)) {
                const auto limit=std::ldexp(1.,int(bytes*8)-(kind=='i'));
                eligible=weak_cut >= (kind=='i' ? -limit : 0.) && strong_cut<limit;
            }
            if(dt.num()==NPY_FLOAT) {
                const auto safe_cast=[](double value) {
                    const auto magnitude=std::abs(value);
                    return !std::isfinite(value) || value==0 ||
                        (magnitude>=std::numeric_limits<float>::min() && magnitude<=std::numeric_limits<float>::max());
                };
                eligible=safe_cast(weak_cut) && safe_cast(strong_cut) &&
                    (float_bounds || (std::abs(weak_cut)<=0x1p24 && std::abs(strong_cut)<=0x1p24));
            }
            if(eligible) {
                const b::ValidatedView input(a,dt,"hysteresis input changed during allocation");
                if(dt.num()==NPY_FLOAT) {
                    // NumPy treats a scalar float64 from clip differently
                    // from a weak Python float. When comparison widens the
                    // image, use the greatest float32 not above the cutoff.
                    const auto narrow=[&](double cutoff,auto scalar) {
                        const auto rounded=static_cast<float>(cutoff);
                        if(double(rounded)>cutoff &&
                           nb::cast<Py_ssize_t>(n.attr("result_type")(a,scalar()).attr("itemsize"))>4)
                            return double(std::nextafter(rounded,-std::numeric_limits<float>::infinity()));
                        return double(rounded);
                    };
                    if(!std::isnan(weak_cut))
                        weak_cut=narrow(weak_cut,[&]{return make_np_scalar<double>(weak_cut);});
                    strong_cut=narrow(strong_cut,[&]{return high;});
                }
                extern bool slimcv_hysteresis_packed_scalar(const void*,double,double,std::uint8_t*,
                    const std::vector<std::size_t>&,char,std::size_t);
                const auto* dims=input.shape_data();
                const auto rank=input.ndim();
                const std::vector<std::size_t> extents(dims,dims+rank);
                auto output=b::empty_c_array(b::dtype::of<bool>(),dims,int(rank));
                const b::ValidatedView result(output,b::dtype::of<bool>(),
                    "hysteresis output changed during allocation",{.writeable=true});
                if(b::ValidatedView::with_gil_released<const std::byte,std::uint8_t>(
                    [&](auto in,auto out) {
                        return slimcv_hysteresis_packed_scalar(in.data(),weak_cut,strong_cut,
                            out.data(),extents,kind,static_cast<std::size_t>(bytes));
                    },input,result))return output;
            }
        }
        if(PyArray_Check(low.ptr())) image_array(low);
        if(PyArray_Check(high.ptr())) image_array(high);
        auto clipped=n.attr("clip")(low,nb::none(),high);
        auto weak=n.attr("greater")(a,clipped);
        object strong_values=n.attr("greater")(a,high);
        if (PyLong_CheckExact(image.ptr()) && (PyFloat_CheckExact(high.ptr()) || PyLong_CheckExact(high.ptr())))
            strong_values=n.attr("asarray")(nb::bool_(image>high));
        auto strong=n.attr("broadcast_to")(strong_values,weak.attr("shape"));
        if(!b::as_array(weak).size()) throw nb::value_error("zero-size array to reduction operation minimum which has no identity");
        auto result=core().attr("hysteresis_connect")(contiguous(b::as_array(weak),NPY_BOOL),contiguous(b::as_array(strong),NPY_BOOL));
        return b::as_array(result).ndim()?result:object(result[nb::tuple()]);
    },"image"_a,"low"_a,"high"_a);
    sub.def("gabor_kernel",[](object f,object t,object b,object sx,object sy,object ns,object off,object dt){
        return gabor_kernel(f,t,b,sx,sy,ns,off,dt,false);
    },"frequency"_a,"theta"_a=0.,"bandwidth"_a=1.,"sigma_x"_a=none,"sigma_y"_a=none,"n_stds"_a=3.,
      "offset"_a=0.,"dtype"_a=np().attr("complex128"));
    sub.def("gabor",[](object image,object f,object t,object b,object sx,object sy,object ns,object off,object mode,double cval){
        auto a=image_array(image);check_2d(a);
        bool collision=std::all_of(a.strides(),a.strides()+2,[](auto s){return !s;}) && b::is_aligned(a) && b::is_native_byteorder(a.dtype());
        a=native(a);
        object dt=np().attr(a.dtype().num()==NPY_FLOAT?"complex64":"complex128");
        if (image_array(image).dtype().num()==NPY_HALF) collision=false;
        auto kernel=gabor_kernel(f,t,b,sx,sy,ns,off,dt,a.dtype().kind()!='f');
        return core().attr("gabor_filter")(a,kernel,border(mode),cval,collision);
    },"image"_a,"frequency"_a,"theta"_a=0.,"bandwidth"_a=1.,"sigma_x"_a=none,"sigma_y"_a=none,"n_stds"_a=3.,
      "offset"_a=0.,"mode"_a="reflect","cval"_a=0.);
    auto sigmas=nb::module_::import_("builtins").attr("range")(1,10,2);
    for(std::string name:{"frangi","hessian"}) {
        sub.def(name.c_str(),[name](object a,object s,object range,object step,object alpha,object beta,object gamma,bool black,object mode,object cval){
            return ridge(name,a,s,range,step,alpha,beta,gamma,black,mode,cval);
        },"image"_a,"sigmas"_a=sigmas,"scale_range"_a=none,"scale_step"_a=none,"alpha"_a=.5,"beta"_a=.5,
          "gamma"_a=(name=="hessian"?object(nb::int_(15)):object(none)),"black_ridges"_a=true,"mode"_a="reflect","cval"_a=0.);
    }
    sub.def("meijering",[](object a,object s,object alpha,bool black,object mode,object cval){
        return ridge("meijering",a,s,nb::none(),nb::none(),alpha,nb::none(),nb::none(),black,mode,cval);
    },"image"_a,"sigmas"_a=sigmas,"alpha"_a=none,"black_ridges"_a=true,"mode"_a="reflect","cval"_a=0.);
    sub.def("sato",[](object a,object s,bool black,object mode,object cval){
        return ridge("sato",a,s,nb::none(),nb::none(),nb::none(),nb::none(),nb::none(),black,mode,cval);
    },"image"_a,"sigmas"_a=sigmas,"black_ridges"_a=true,"mode"_a="reflect","cval"_a=0.);
    sub.def("threshold_mean",[](object image)->object{
        if (PyArray_Check(image.ptr())) {
            auto a = b::as_array(image);
            b::check_array_storage_with_buffers(a);
            const auto count = std::size_t(a.size());
            // Raw storage omits subclass semantics such as MaskedArray's mask.
            if (b::is_exact_ndarray(image) && count > 0 && b::is_aligned_c(a) &&
                b::is_native_byteorder(a.dtype()) && !b::has_metadata(a.dtype())) {
                const int tnum = a.dtype().num();
                const auto float_mean = [&]<class T>() -> object {
                    const auto* data = static_cast<const T*>(a.data());
                    T total = T(0);
                    {
                        b::optional_gil_release release(count >= 4096);
                        const int workers = slimcv::detail::active_workers(count);
                        if (workers == 1) {
                            total = threshold_mean_sum(data, count);
                        } else {
                            std::vector<T> partials(std::size_t(workers), T(0));
                            slimcv::detail::partition(count, workers, [&](std::size_t begin, std::size_t end, std::size_t id) {
                                partials[id] = threshold_mean_sum(data + begin, end - begin);
                            });
                            for (T p : partials) total = T(total + p);
                        }
                    }
                    if (std::isfinite(total)) return make_np_scalar<T>(T(double(total) / double(count)));
                    return nb::none();
                };
                if (tnum == NPY_UINT8) return b::integer_threshold_mean<std::uint8_t>(a, count);
                if (tnum == NPY_INT8) return b::integer_threshold_mean<std::int8_t>(a, count);
                if (tnum == NPY_UINT16) return b::integer_threshold_mean<std::uint16_t>(a, count);
                if (tnum == NPY_INT16) return b::integer_threshold_mean<std::int16_t>(a, count);
                if (tnum == NPY_UINT32 && count <= (std::size_t(1) << 31)) return b::integer_threshold_mean<std::uint32_t>(a, count);
                if (tnum == NPY_INT32 && count <= (std::size_t(1) << 31)) return b::integer_threshold_mean<std::int32_t>(a, count);
                if (tnum == NPY_FLOAT) {
                    auto res = float_mean.template operator()<float>();
                    if (!res.is_none()) return res;
                } else if (tnum == NPY_DOUBLE) {
                    auto res = float_mean.template operator()<double>();
                    if (!res.is_none()) return res;
                }
            }
        }
        return np().attr("mean")(image);
    },"image"_a);
    sub.def("threshold_li",&li,"image"_a,nb::kw_only(),"tolerance"_a=none,"initial_guess"_a=none,"iter_callback"_a=none);
    for(std::string name:{"otsu","yen"})
        sub.def(("threshold_"+name).c_str(),[name](object a,object bins,object h){return hist_threshold(name,a,bins,h,false,nb::none(),0);},
                "image"_a=none,"nbins"_a=256,nb::kw_only(),"hist"_a=none);
    sub.def("threshold_triangle",[](object a,object bins){return hist_threshold("triangle",a,bins,nb::none(),false,nb::none(),0);},"image"_a,"nbins"_a=256);
    sub.def("threshold_isodata",[](object a,object bins,bool all,object h){return hist_threshold("isodata",a,bins,h,all,nb::none(),0);},
            "image"_a=none,"nbins"_a=256,"return_all"_a=false,nb::kw_only(),"hist"_a=none);
    sub.def("threshold_minimum",[](object a,object bins,object iter,object h){return hist_threshold("minimum",a,bins,h,false,iter,0);},
            "image"_a=none,"nbins"_a=256,"max_num_iter"_a=10000,nb::kw_only(),"hist"_a=none);
    sub.def("threshold_multiotsu",[](object a,int cls,object bins,object h){return hist_threshold("multiotsu",a,bins,h,false,nb::none(),cls);},
            "image"_a=none,"classes"_a=3,"nbins"_a=256,nb::kw_only(),"hist"_a=none);
    sub.def("threshold_niblack",[](object a,object size,object k){return local_stats(false,a,size,k,nb::none());},"image"_a,"window_size"_a=15,"k"_a=.2);
    sub.def("threshold_sauvola",[](object a,object size,object k,object r){return local_stats(true,a,size,k,r);},"image"_a,"window_size"_a=15,"k"_a=.2,"r"_a=none);
    sub.def("threshold_local",&threshold_local,"image"_a,"block_size"_a=3,"method"_a="gaussian","offset"_a=0,"mode"_a="reflect","param"_a=none,"cval"_a=0.);
    sub.def("butterworth",&butterworth,"image"_a,"cutoff_frequency_ratio"_a=.005,"high_pass"_a=true,"order"_a=2.,
            "channel_axis"_a=none,nb::kw_only(),"squared_butterworth"_a=true,"npad"_a=0);
    sub.def("window",&window,"window_type"_a,"shape"_a,"warp_kwargs"_a=none);
    nb::class_<LPI>(sub,"LPIFilter2D")
        .def("__init__",[](LPI* self,object impulse,nb::kwargs params){new(self) LPI(impulse,params);},"impulse_response"_a,"filter_params"_a)
        .def_rw("impulse_response",&LPI::response).def_rw("filter_params",&LPI::params).def_rw("_cache",&LPI::cache)
        .def("_prepare",&LPI::prepare,"data"_a).def("__call__",&LPI::forward,"data"_a);
    sub.def("filter_forward",[](object a,object f,object p,object pre){return lpi_filter(0,a,f,p,nb::none(),pre);},
            "data"_a,"impulse_response"_a=none,"filter_params"_a=none,"predefined_filter"_a=none);
    sub.def("filter_inverse",[](object a,object f,object p,object gain,object pre){return lpi_filter(1,a,f,p,gain,pre);},
            "data"_a,"impulse_response"_a=none,"filter_params"_a=none,"max_gain"_a=2,"predefined_filter"_a=none);
    sub.def("wiener",[](object a,object f,object p,object k,object pre){return lpi_filter(2,a,f,p,k,pre);},
            "data"_a,"impulse_response"_a=none,"filter_params"_a=none,"K"_a=.25,"predefined_filter"_a=none);
    sub.def("convolve",[](object a,object k,const std::string& mode,double cval){return run_nd_conv(a,k,mode,cval,true);},
            "image"_a,"weights"_a,"mode"_a="reflect","cval"_a=0.0);
    sub.def("correlate",[](object a,object k,const std::string& mode,double cval){return run_nd_conv(a,k,mode,cval,false);},
            "image"_a,"weights"_a,"mode"_a="reflect","cval"_a=0.0);
    sub.def("fftconvolve",[](object a,object b,const std::string& mode){return run_fft_conv(a,b,mode,false);},
            "in1"_a,"in2"_a,"mode"_a="full");
    sub.def("oaconvolve",[](object a,object b,const std::string& mode){return run_fft_conv(a,b,mode,true);},
            "in1"_a,"in2"_a,"mode"_a="full");
    bind_api_filters_rank(sub);
    nb::list all;
    for(auto name:{"gaussian","difference_of_gaussians","unsharp_mask","sobel","sobel_h","sobel_v",
        "prewitt","prewitt_h","prewitt_v","scharr","scharr_h","scharr_v","farid","farid_h","farid_v",
        "laplace","roberts","roberts_pos_diag","roberts_neg_diag","median","rank_order","apply_hysteresis_threshold",
        "correlate_sparse","gabor","gabor_kernel","frangi","hessian","meijering","sato","butterworth","window",
        "LPIFilter2D","filter_forward","filter_inverse","wiener","threshold_mean","threshold_otsu","threshold_yen",
        "threshold_triangle","threshold_isodata","threshold_minimum","threshold_li","threshold_multiotsu",
        "threshold_niblack","threshold_sauvola","threshold_local",
        "convolve","correlate","fftconvolve","oaconvolve"}) all.append(name);
    bind_exposed_filters(sub, all);
    bind_fast_filters(sub, all);
    bind_diffusion_filters(sub, all);
    sub.attr("__all__")=all;
}
