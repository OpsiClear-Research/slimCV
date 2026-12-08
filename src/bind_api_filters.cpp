#include "bind_api_common.hpp"
#include "window_internal.hpp"
#include "fft_internal.hpp"
#include "spline_detail.hpp"
#include "separable_stencil.hpp"
#include <numpy/ufuncobject.h>

#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <numeric>
#include <string_view>

namespace nb = nanobind;
namespace b = slimcv::bindings;
using namespace nb::literals;
using nb::object;
using b::array;
using b::dtype;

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

struct Histogram { object counts, centers; };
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
            if (!nb::len(nz)) return {counts[slice(0,counts.size(),1)], centers[slice(0,centers.size(),1)]};
            if (nb::len(nz)) {
                auto sl = slice(nb::cast<Py_ssize_t>(nz[0]), nb::cast<Py_ssize_t>(nz[nb::len(nz)-1])+1, 1);
                return {counts[sl], centers[sl]};
            }
        }
        return {counts, centers};
    }
    if (image.is_none()) {PyErr_SetString(PyExc_Exception,"Either image or hist must be provided."); throw nb::python_error();}
    auto a = image_array(image);
    if (a.dtype().kind() == 'u' || a.dtype().kind() == 'i') {
        if (!a.size()) a.attr("min")();
        if (a.dtype().num() == NPY_UINT8) {
            auto h = core().attr("histogram_u8")(a);
            return {h[0],h[1]};
        }
        object low = nb::int_(a.attr("min")()), high = nb::int_(a.attr("max")());
        if (truth((high-low).attr("__ge__")(nb::int_(PY_SSIZE_T_MAX / sizeof(double)))))
            throw nb::value_error("integer histogram exceeds the addressable range");
        auto flat=a.attr("ravel")().attr("astype")("uint64","copy"_a=false);
        auto offset=n.attr("uint64")(low.attr("__and__")(nb::int_(UINT64_MAX)));
        object indices=(flat-offset).attr("astype")("intp");
        auto counts = n.attr("bincount")(indices);
        return {counts,n.attr("arange")(low, high + nb::int_(1))};
    }
    auto h = n.attr("histogram")(a, bins);
    object edges = h[1];
    return {h[0], (edges[slice(0, nb::len(edges)-1, 1)] + edges[slice(1, nb::len(edges), 1)]) / nb::float_(2.)};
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
    auto [counts, centers] = histogram(image, hist, bins);
    auto c = core();
    if (method == "triangle") {
        auto a = image_array(image);
        if (!a.size()) throw nb::index_error("index 0 is out of bounds for axis 0 with size 0");
        if (nb::len(centers) == 1 || a.attr("min")().equal(a.attr("max")())) return a.attr("ravel")()[0];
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
    if (tolerance.is_none() && guess.is_none() && callback.is_none() &&
        (type == NPY_UINT8 || type == NPY_FLOAT || type == NPY_DOUBLE)) {
        auto fast = c.attr("threshold_li_default")(a, 0);
        if (!fast.is_none()) return fast;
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
    if(!sequence(window) && PyArray_IsScalar(window.ptr(),UnsignedInteger))
        throw nb::type_error("`pad_width` must be of integral type.");
    if (!a.size()) throw nb::value_error("can't extend empty axis using modes other than 'constant' or 'empty'");
    auto n = np();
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
    Samples diag(n), off(n-1), piv(n), x(n,1.);
    double lo = std::numeric_limits<double>::infinity(), hi = -lo;
    for (size_t i=0; i<n; ++i) {
        double t = .5*(double(n)-1-2.*i);
        diag[i] = t*t*std::cos(2*pi*nw/n);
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
    for (int j=0;j<4;++j) {
        piv[0]=diag[0]-shift;
        for(size_t i=1;i<n;++i) {
            double mult = off[i-1]/piv[i-1];
            piv[i] = diag[i]-shift-mult*off[i-1];
            x[i] -= mult*x[i-1];
        }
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
    double middle=(n-1)/2.;
    Samples w(n);
    for(size_t i=0;i<n;++i) {
        double x=i-middle, t=double(i)/(n-1), v=std::abs(x)/middle, y=std::abs(x)/(n/2.);
        double z=1.;
        if(!coefficients.empty() || name=="general_cosine") {
            z=0.; double angle=-pi+(2*pi/(n-1))*i;
            for(size_t k=0;k<coefficients.size();++k) z+=coefficients[k]*std::cos(k*angle);
        } else if(name=="triang") z=1-std::abs(x)/((n+(n%2))/2.);
        else if(name=="bartlett") z= i<=middle ? 2.*i/(n-1) : 2.-2.*i/(n-1);
        else if(name=="parzen") z=std::abs(x)<=(n-1)/4. ? 1-6*y*y+6*y*y*y : 2*std::pow(1-y,3);
        else if(name=="bohman") z=(i==0 || i==n-1) ? 0 : (1-v)*std::cos(pi*v)+std::sin(pi*v)/pi;
        else if(name=="barthann") z=.62-.48*std::abs(t-.5)+.38*std::cos(2*pi*std::abs(t-.5));
        else if(name=="cosine") z=std::sin(pi/n*(i+.5));
        else if(name=="lanczos") z=x==0 ? 1 : std::sin(pi*v)/(pi*v);
        else if(name=="exponential") z=std::exp(-std::abs(x)/arg(1,1));
        else if(name=="tukey") {
            double alpha=arg(0,.5);
            if(alpha>=1) z=.5-.5*std::cos(2*pi*t);
            else if(alpha>0 && std::min(t,1-t)<alpha/2) z=.5*(1-std::cos(2*pi*std::min(t,1-t)/alpha));
        } else if(name=="kaiser") {
            double beta=std::abs(arg(0,0));
            z=std::isfinite(beta) ? std::cyl_bessel_i(0.,beta*std::sqrt(std::max(0.,1-v*v)))/std::cyl_bessel_i(0.,beta)
                                  : std::numeric_limits<double>::quiet_NaN();
        } else if(name=="gaussian") z=std::exp(-x*x/(2*std::pow(arg(0,1),2)));
        else if(name=="general_gaussian") z=std::exp(-.5*std::pow(std::abs(x/arg(1,1)),2*arg(0,1)));
        else if(name=="taylor") {
            for(size_t k=0;k<taylor.size();++k) z+=2*taylor[k]*std::cos(2*pi*(k+1)*x/n);
            if(normalize) z/=1+2*std::accumulate(taylor.begin(),taylor.end(),0.);
        }
        w[i]=z;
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

    auto coords=b::alloc_c_array<float>(dims);
    auto result=b::alloc_c_array<double>(dims);
    size_t count=result.size();
    int workers=b::current_workers();
    double lo=*std::min_element(weights.begin(),weights.end()), hi=*std::max_element(weights.begin(),weights.end());
    double center=(length-1)*.5;
    Shape idx(dims.size(),0);
    std::vector<double> step;
    for(auto d:dims) step.push_back(d ? double(length)/d : 0);
    {
        nb::gil_scoped_release release;
        for(size_t i=0;i<count;++i) {
            double dist=0;
            for(size_t j=0;j<dims.size();++j) {
                double x=double(idx[j])*step[j]-center;
                dist+=x*x;
            }
            coords.mutable_data()[i]=float(std::sqrt(dist)+center);
            for(size_t j=dims.size();j-->0;) {if(++idx[j]<dims[j]) break; idx[j]=0;}
        }
        auto dst=result.mutable_data();
        if (order <= 1) {
            slimcv::detail::window_sample(weights.data(),weights.size(),coords.data(),count,dst,order,workers);
        } else {
            // grid-constant prefiltering extends twelve samples at either end.
            constexpr int pad=12;
            std::vector<double> coeff(weights.size()+2*pad,0.);
            std::copy(weights.begin(),weights.end(),coeff.begin()+pad);
            slimcv::detail::spline_filter_into(coeff.data(),coeff.data(),{coeff.size()},order,slimcv::GaussianBorder::constant);
            for(size_t i=0;i<count;++i) {
                double x=double(coords.data()[i])+pad;
                auto taps=slimcv::detail::spline_weights(x,order);
                auto start=Py_ssize_t(std::floor(x+(order%2 ? 0. : .5)))-order/2;
                double value=0;
                for(int j=0;j<=order;++j)
                    if(start+j>=0 && size_t(start+j)<coeff.size()) value+=coeff[start+j]*taps[j];
                dst[i]=value;
            }
        }
        if(clip && count && std::all_of(weights.begin(),weights.end(),[](double x){return std::isnan(x);})) {
            std::fill_n(dst,count,std::numeric_limits<double>::quiet_NaN());
        } else if(clip && count) {
            auto extremes=std::minmax_element(dst,dst+count);
            if(*extremes.first<=0 && *extremes.second>=0) {lo=std::min(lo,0.);hi=std::max(hi,0.);}
            for(size_t i=0;i<count;++i) dst[i]=std::clamp(dst[i],lo,hi);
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
    auto original=shape(a);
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
    auto dt=real ? float_type(a) : a.dtype();
    auto q=n.attr("power")(distance.attr("astype")(dt),order);
    auto mask=nb::int_(1)/(nb::int_(1)+q);
    if(high) mask*=q;
    if(!squared) mask=n.attr("sqrt")(mask);
    int workers=b::current_workers();
    auto spectrum=real ? c.attr("fft_r2c")(a,axes,workers) : c.attr("fft_c2c")(a,axes,true,workers);
    spectrum=mask*spectrum;
    auto result=real ? c.attr("fft_c2r")(spectrum,shape(a),axes,workers) : c.attr("fft_c2c")(spectrum,axes,false,workers);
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
        if(method==0) return filter.forward(a);
        spectra=filter.prepare(a);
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
    sub.def("threshold_mean",[](object image){if (PyArray_Check(image.ptr())) b::check_array_storage_with_buffers(b::as_array(image)); return np().attr("mean")(image);},"image"_a);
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
    bind_api_filters_rank(sub);
    nb::list all;
    for(auto name:{"gaussian","difference_of_gaussians","unsharp_mask","sobel","sobel_h","sobel_v",
        "prewitt","prewitt_h","prewitt_v","scharr","scharr_h","scharr_v","farid","farid_h","farid_v",
        "laplace","roberts","roberts_pos_diag","roberts_neg_diag","median","rank_order","apply_hysteresis_threshold",
        "correlate_sparse","gabor","gabor_kernel","frangi","hessian","meijering","sato","butterworth","window",
        "LPIFilter2D","filter_forward","filter_inverse","wiener","threshold_mean","threshold_otsu","threshold_yen",
        "threshold_triangle","threshold_isodata","threshold_minimum","threshold_li","threshold_multiotsu",
        "threshold_niblack","threshold_sauvola","threshold_local"}) all.append(name);
    sub.attr("__all__")=all;
}
