// Public orchestration for the SlimCV native API. Algorithm conventions follow
// scikit-image (BSD-3-Clause), see third_party/scikit-image-LICENSE.txt.
#include "bind_api_common.hpp"
#include "slimcv/contours_snic.hpp"
#include "slimcv/slic.hpp"
#include <iterator>
#include <span>

namespace slimcv::detail {
template<class T>
bool slic_masked_seeded_into(const T* image, std::size_t image_size,
                             std::span<const std::size_t> shape, std::size_t channels,
                             const SlicOptions& options, const std::uint8_t* mask,
                             std::span<const std::size_t> seed_indices,
                             std::span<const std::size_t> dense_indices,
                             std::ptrdiff_t* output, std::size_t output_size);
template<class T>
bool slic_prepared_masked_seeded_into(const T* features, std::size_t image_size,
                                      std::span<const std::size_t> shape, std::size_t channels,
                                      const SlicOptions& options, const std::uint8_t* mask,
                                      std::span<const std::size_t> seed_indices,
                                      std::span<const std::size_t> dense_indices,
                                      std::ptrdiff_t* output, std::size_t output_size, bool planar);
}  // namespace slimcv::detail
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <algorithm>
#include <cmath>
#include <limits>

namespace nb = nanobind;
namespace b = slimcv::bindings;
using namespace nb::literals;

namespace {
using Obj = nb::object;
using Shape = std::vector<Py_ssize_t>;
auto np() { return nb::module_::import_("numpy"); }
auto core() { return nb::module_::import_("slimcv._core"); }
Shape shape(nb::handle a) { return nb::cast<Shape>(a.attr("shape")); }
[[noreturn]] void unsupported(const char* api) {
    PyErr_Format(PyExc_NotImplementedError, "%s does not support these inputs", api);
    throw nb::python_error();
}
Obj checked(Obj result, const char* api) {
    if (result.is_none())
        unsupported(api);
    return result;
}
void warn(PyObject* category, const char* msg) {
    if (PyErr_WarnEx(category, msg, 1) < 0)
        throw nb::python_error();
}
bool truth(nb::handle v) {
    int result = PyObject_IsTrue(v.ptr());
    if (result < 0)
        throw nb::python_error();
    return result != 0;
}

void require_image(Obj image, const char* name) {
    if (!PyArray_CheckExact(image.ptr()))
        unsupported(name);
    auto a = nb::borrow<b::array>(image);
    if (!a.attr("dtype").attr("metadata").is_none() || !b::is_native_byteorder(a.dtype()) ||
        a.dtype().num() == NPY_LONGDOUBLE || !b::is_aligned_c(a) || !(a.flags() & NPY_ARRAY_WRITEABLE))
        unsupported(name);
    b::check_array_storage_with_buffers(a);
}
Shape require_segmentation_image(Obj image, const char* name) {
    require_image(image, name);
    auto dims = shape(image);
    int dtype = b::as_array(image).dtype().num();
    if ((dims.size() != 2 && dims.size() != 3) || std::find(dims.begin(), dims.end(), 0) != dims.end() ||
        (dtype != NPY_UINT8 && dtype != NPY_FLOAT && dtype != NPY_DOUBLE))
        unsupported(name);
    return dims;
}
Obj active_contour(Obj image, Obj snake, double alpha, double beta, double line, double edge, double gamma,
                   double move, int iterations, double convergence, const std::string& condition) {
    return checked(core().attr("active_contour_finite")(image, snake, alpha, beta, line, edge, gamma, move,
                                                        iterations, convergence, condition),
                   "active_contour");
}
Obj chan_vese(Obj image, double mu, double l1, double l2, double tol, int iterations, double dt, Obj init,
              bool extended) {
    require_image(image, "chan_vese");
    auto dims = shape(image);
    if (dims.size() != 2 || !dims[0] || !dims[1])
        unsupported("chan_vese");
    auto n = np();
    int typ = b::as_array(image).dtype().num();
    Obj dtype = n.attr(typ == NPY_FLOAT || typ == NPY_HALF ? "float32" : "float64");
    Obj phi;
    if (nb::isinstance<nb::str>(init)) {
        std::string name = nb::cast<std::string>(init);
        Obj arange = n.attr("arange");
        if (name == "checkerboard") {
            auto rows = arange(dims[0], "dtype"_a = dtype) * nb::float_(std::acos(-1.) / 5);
            auto cols = arange(dims[1], "dtype"_a = dtype) * nb::float_(std::acos(-1.) / 5);
            phi = n.attr("sin")(rows).attr("reshape")(-1, 1) * n.attr("sin")(cols);
        } else {
            if (name != "disk" && name != "small disk")
                unsupported("chan_vese init_level_set");
            auto r = (dims[0] - 1) / 2, c = (dims[1] - 1) / 2;
            double radius = double(std::min(r, c)) / (name == "disk" ? 1 : 2);
            auto rows = (arange(dims[0], "dtype"_a = "d") - nb::int_(r)).attr("reshape")(-1, 1);
            auto cols = arange(dims[1], "dtype"_a = "d") - nb::int_(c);
            phi = (nb::float_(radius) - n.attr("sqrt")(rows * rows + cols * cols)) /
                  nb::float_(radius * (name == "disk" ? 1 : 3));
        }
    } else
        phi = init;
    return checked(core().attr("chan_vese_evolve")(
                       image.attr("astype")(dtype, "copy"_a = false), n.attr("ascontiguousarray")(phi, dtype),
                       mu, l1, l2, tol, iterations, dt, extended,
                       nb::cast<std::string>(n.attr("__version__")).starts_with("1.")
                           ? nb::cast<int>(n.attr("getbufsize")())
                           : 0),
                   "chan_vese");
}
Obj smooth(Obj image, Obj sigma, Obj axis) {
    return core().attr("filters").attr("gaussian")(image, sigma, "mode"_a = "reflect",
                                                   "preserve_range"_a = true, "channel_axis"_a = axis);
}
Obj felzenszwalb(Obj image, double scale, double sigma, Py_ssize_t min_size, Obj axis) {
    auto dims = require_segmentation_image(image, "felzenszwalb");
    if (!std::isfinite(scale) || !std::isfinite(sigma) || sigma < 0 || (dims.size() == 3 && axis.is_none()))
        unsupported("felzenszwalb");
    auto n = np();
    Obj values = dims.size() == 2 ? n.attr("atleast_3d")(image) : n.attr("moveaxis")(image, axis, -1);
    bool byte = b::as_array(image).dtype().num() == NPY_UINT8;
    values = values.attr("astype")("d", "copy"_a = false);
    if (byte)
        values *= nb::float_(1. / 255);
    if (sigma > 1e-15)
        values = smooth(values, nb::float_(sigma), nb::int_(-1));
    values = n.attr("ascontiguousarray")(values);
    return checked(core().attr("felzenszwalb_prepared")(values, scale, min_size,
                                                        byte && sigma <= 1e-15 && shape(values).back() == 1),
                   "felzenszwalb");
}
Obj quickshift(Obj image, double ratio, double kernel, double distance, bool tree, double sigma, bool lab,
               Obj rng, int axis) {
    auto input_dims = require_segmentation_image(image, "quickshift");
    if (tree || !std::isfinite(ratio) || !std::isfinite(kernel) || !std::isfinite(distance) ||
        !std::isfinite(sigma) || kernel < 1 || kernel > 65536 || distance < 0 || sigma < 0 ||
        *std::max_element(input_dims.begin(), input_dims.end()) > 65536)
        unsupported("quickshift");
    auto n = np();
    Obj values = n.attr("moveaxis")(n.attr("atleast_3d")(image), axis, -1);
    if (b::as_array(image).dtype().num() == NPY_UINT8)
        values = values.attr("astype")("d") * nb::float_(1. / 255);
    if (lab)
        values = core().attr("color").attr("rgb2lab")(values);
    if (sigma)
        values = smooth(values, nb::float_(sigma), nb::int_(-1));
    values = n.attr("multiply")(values, ratio, "order"_a = "C");
    auto dims = shape(values);
    if (dims.size() != 3)
        unsupported("quickshift");
    auto noise = n.attr("random").attr("default_rng")(rng).attr("normal")(
        "scale"_a = .00001, "size"_a = nb::make_tuple(dims[0], dims[1]));
    return checked(core().attr("quickshift_prepared")(
                       values, noise.attr("astype")(values.attr("dtype"), "copy"_a = false), kernel, distance),
                   "quickshift");
}
Obj inverse_gaussian_gradient(Obj image, double alpha, double sigma) {
    return checked(core().attr("inverse_gaussian_gradient")(image, alpha, sigma), "inverse_gaussian_gradient");
}
bool reverse_phase = false;
Obj initial_mask(Obj init, Obj image) {
    if (!nb::isinstance<nb::str>(init))
        return np().attr("int8")(np().attr("greater")(init, 0));
    auto name = nb::cast<std::string>(init);
    if (name != "checkerboard" && name != "disk")
        unsupported("init_level_set");
    return core().attr("segmentation").attr((name + "_level_set").c_str())(image.attr("shape"));
}
Obj evolve(Obj image, int iterations, Obj init, int smoothing, double first, double second, Obj callback,
           bool geodesic) {
    if (iterations < 0 || iterations > 4096 || smoothing < 0 || smoothing > 128)
        unsupported("morphological snakes");
    if (!nb::cast<bool>(core().attr("morphological_snakes_supported")(image)))
        unsupported("morphological snakes");
    Obj mask = initial_mask(init, image);
    Obj step = core().attr(geodesic ? "morphological_geodesic_active_contour" : "morphological_chan_vese");
    Obj noop = core().attr("segmentation").attr("_noop");
    bool observe = !callback.is(noop);
    if (observe)
        callback(mask);
    for (int i = 0; i < iterations;) {
        int count = observe ? 1 : iterations;
        bool phase = reverse_phase;
        reverse_phase ^= (count % 2 && smoothing % 2);
        mask = geodesic ? step(image, mask, count, smoothing, int(first), second, phase)
                        : step(image, mask, count, smoothing, first, second, phase);
        if (observe)
            callback(mask);
        i += count;
    }
    return mask;
}
Obj morphological_chan_vese(Obj image, int iterations, Obj init, int smoothing, double l1, double l2,
                            Obj callback) {
    return evolve(image, iterations, init, smoothing, l1, l2, callback, false);
}
Obj morphological_geodesic_active_contour(Obj image, int iterations, Obj init, int smoothing, Obj threshold,
                                          double balloon, Obj callback) {
    double cutoff =
        nb::cast<double>(threshold.equal(nb::str("auto")) ? np().attr("percentile")(image, 40) : threshold);
    if (balloon)
        cutoff /= std::abs(balloon);
    return evolve(image, iterations, init, smoothing, (balloon > 0) - (balloon < 0), cutoff, callback, true);
}
Obj random_walker(Obj image, Obj labels, double beta, Obj mode, double tol, bool copy, bool full, Obj spacing,
                  double prob_tol, Obj axis) {
    if (!axis.is_none() || !copy || (!mode.is_none() && !mode.equal(nb::str("cg_j"))))
        unsupported("random_walker");
    if (spacing.is_none())
        spacing = nb::tuple();
    else if (nb::len(spacing) != nb::cast<std::size_t>(image.attr("ndim")))
        throw nb::value_error("Input argument spacing incorrect length");
    auto result = checked(core().attr("random_walker")(image, labels, beta, tol, prob_tol, spacing, full),
                          "random_walker");
    if (nb::cast<bool>(result[1]))
        warn(PyExc_UserWarning, "Conjugate gradient convergence to tolerance not achieved. Consider decreasing "
                                "beta to improve system conditionning.");
    if (nb::cast<bool>(result[2]))
        warn(PyExc_UserWarning, "The probability range is outside [0, 1] given the tolerance `prob_tol`. "
                                "Consider decreasing `beta` and/or decreasing `tol`.");
    return result[0];
}
Obj slic(Obj image, int segments, double compact, int iterations, Obj sigma, Obj spacing, Obj lab, bool connect,
         double min_size, double max_size, bool zero, int start, Obj mask, Obj axis) {
    auto n = np();
    auto c = core();
    auto dims = shape(image);
    const int rank = int(dims.size()) - !axis.is_none();
    if (rank < 1 || rank > 4 || !PyArray_CheckExact(image.ptr()))
        unsupported("slic");
    const auto accepts = [&](const Obj& input) {
        return nb::cast<bool>(c.attr("slic_accept_image")(input, rank));
    };
    const auto channel = b::resolve_channel_axis(axis, Py_ssize_t(dims.size()));
    bool pack = false;
    if (channel && *channel != rank) {
        auto moved = n.attr("moveaxis")(image, *channel, -1);
        // A view made by moving a packed channel axis is already packed
        // again here. Otherwise only admit the original contiguous storage.
        pack = !accepts(moved);
        if (pack && !accepts(image))
            unsupported("slic");
        image = std::move(moved);
        dims = shape(image);
    } else if (!accepts(image)) {
        unsupported("slic");
    }
    std::vector<double> sample =
        spacing.is_none() ? std::vector<double>(rank, 1.) : nb::cast<std::vector<double>>(spacing);
    if (std::ssize(sample) != rank)
        throw nb::value_error("spacing must have one value per spatial dimension");
    for (double s : sample)
        if (!(s >= 1. / 1024 && s <= 1024.))
            unsupported("slic");
    std::vector<double> widths;
    if (nb::cast<bool>(n.attr("isscalar")(sigma))) {
        const double width = nb::cast<double>(sigma);
        widths.reserve(rank + 2);
        if (rank == 2)
            widths.push_back(width);
        for (auto s : sample)
            widths.push_back(width / s);
    } else {
        widths = nb::cast<std::vector<double>>(sigma);
        if (std::ssize(widths) != rank)
            throw nb::value_error("sigma must have one value per spatial dimension");
        if (rank == 2)
            widths.insert(widths.begin(), 0.);
    }
    for (double w : widths)
        if (!std::isfinite(w) || w < 0)
            throw nb::value_error("sigma values must be finite and nonnegative");
    bool use_lab = !axis.is_none() && dims.back() == 3 && !lab.is(nb::bool_(false));
    if (!use_lab && !axis.is_none() && lab.is(nb::bool_(true)))
        unsupported("slic");
    bool blur = std::any_of(widths.begin(), widths.end(), [](double w) { return w > 0; });
    Obj features = image;
    bool prepared = use_lab || blur, planar = false;

    if (mask.is_none()) {
        if (prepared) {
            const bool byte = b::as_array(image).dtype().num() == NPY_UINT8;
            if (byte)
                features = n.attr("multiply")(image, 1. / 255, "dtype"_a = "d", "order"_a = "C");
            auto lo = features.attr("min")(), hi = features.attr("max")();
            if (byte)
                features -= lo;
            else
                features = n.attr("subtract")(features, lo, "order"_a = "C");
            if (!hi.equal(lo))
                features /= hi - lo;
            Shape s = dims;
            if (rank == 2)
                s.insert(s.begin(), 1);
            if (axis.is_none())
                s.push_back(1);
            features = features.attr("reshape")(s);
            if (use_lab)
                features = c.attr("color").attr("rgb2lab")(features);
            if (blur) {
                widths.push_back(0);
                features = smooth(features, nb::cast(widths), nb::none());
            }
            features = features.attr("reshape")(dims);
            planar = !axis.is_none() && dims.back() > 1;
            if (planar)
                features = n.attr("moveaxis")(features, -1, 0);
            features = n.attr("multiply")(features, 1. / compact, "order"_a = "C");
        } else if (pack) {
            features = n.attr("ascontiguousarray")(image);
        }
        return checked(c.attr("slic_grid")(features, rank, segments, compact, iterations,
                                           nb::tuple(nb::cast(sample)), connect, min_size, max_size, zero, start,
                                           "prepared"_a = prepared, "planar"_a = planar),
                       "slic");
    }

    // Native maskSLIC path when mask is provided.
    Shape spatial_dims(dims.begin(), dims.begin() + rank);
    auto mask_arr = b::as_c_array<bool>(mask);
    if (mask_arr.ndim() != rank || !b::shapes_equal(mask_arr, spatial_dims.data(), rank))
        throw nb::value_error("image and mask should have the same shape.");
    const auto* mask_ptr = reinterpret_cast<const std::uint8_t*>(mask_arr.data());
    const Py_ssize_t n_pixels = mask_arr.size();
    Py_ssize_t active_count = 0;
    for (Py_ssize_t i = 0; i < n_pixels; ++i) {
        if (mask_ptr[i]) ++active_count;
    }
    if (active_count == 0)
        throw nb::value_error("zero-size array to reduction operation minimum which has no identity");

    if (prepared) {
        const bool byte = b::as_array(image).dtype().num() == NPY_UINT8;
        if (byte)
            features = n.attr("multiply")(image, 1. / 255, "dtype"_a = "d", "order"_a = "C");
        Obj mask_obj_arr = nb::borrow<Obj>(mask_arr.ptr());
        Obj masked_vals = features[mask_obj_arr];
        auto lo = masked_vals.attr("min")(), hi = masked_vals.attr("max")();
        if (!truth(n.attr("isfinite")(lo)) || !truth(n.attr("isfinite")(hi)))
            throw nb::value_error("unmasked NaN or infinite values in image are not supported");
        if (byte)
            features -= lo;
        else
            features = n.attr("subtract")(features, lo, "order"_a = "C");
        if (!hi.equal(lo))
            features /= hi - lo;
        if (!truth(n.attr("all")(n.attr("isfinite")(features))))
            features = n.attr("where")(n.attr("isfinite")(features), features,
                                       n.attr("zeros")(nb::make_tuple(), "dtype"_a = features.attr("dtype")));
        Shape s = dims;
        if (rank == 2)
            s.insert(s.begin(), 1);
        if (axis.is_none())
            s.push_back(1);
        features = features.attr("reshape")(s);
        if (use_lab)
            features = c.attr("color").attr("rgb2lab")(features);
        if (blur) {
            widths.push_back(0);
            features = smooth(features, nb::cast(widths), nb::none());
        }
        features = features.attr("reshape")(dims);
        planar = !axis.is_none() && dims.back() > 1;
        if (planar)
            features = n.attr("moveaxis")(features, -1, 0);
        features = n.attr("multiply")(features, 1. / compact, "order"_a = "C");
        features = n.attr("ascontiguousarray")(features);
    } else if (pack) {
        features = n.attr("ascontiguousarray")(image);
    }

    if (segments <= 0 || iterations < 0 || start < 0 || start > 1)
        throw nb::value_error("invalid SLIC parameters");
    if (!(compact >= 1. / 1024 && compact <= 1024.))
        unsupported("slic");

    // Match skimage's RandomState(123) seed sampling for masked centroid initialization.
    std::vector<std::size_t> seed_indices;
    std::vector<std::size_t> dense_indices;
    {
        Obj rng = n.attr("random").attr("RandomState")(123);
        const Py_ssize_t k_req = std::min(static_cast<Py_ssize_t>(segments), active_count);
        Obj idx_full = n.attr("arange")(active_count, "dtype"_a = "int64");
        Obj idx_obj = n.attr("sort")(rng.attr("choice")(idx_full, k_req, "replace"_a = false));
        auto idx_arr = b::as_c_array<std::int64_t>(idx_obj);
        seed_indices.resize(static_cast<std::size_t>(idx_arr.size()));
        for (Py_ssize_t i = 0; i < idx_arr.size(); ++i)
            seed_indices[static_cast<std::size_t>(i)] = static_cast<std::size_t>(idx_arr.data()[i]);

        const int ndim_spatial = (rank == 2 && !axis.is_none()) ? 2 : 3;
        std::size_t n_dense = static_cast<std::size_t>(segments);
        for (int p = 0; p < ndim_spatial; ++p)
            n_dense *= 10u;
        if (static_cast<std::size_t>(active_count) > n_dense) {
            Obj dense_obj = n.attr("sort")(rng.attr("choice")(
                idx_full, static_cast<Py_ssize_t>(n_dense), "replace"_a = false));
            auto dense_arr = b::as_c_array<std::int64_t>(dense_obj);
            dense_indices.resize(static_cast<std::size_t>(dense_arr.size()));
            for (Py_ssize_t i = 0; i < dense_arr.size(); ++i)
                dense_indices[static_cast<std::size_t>(i)] = static_cast<std::size_t>(dense_arr.data()[i]);
        }
    }

    slimcv::SlicOptions opts;
    opts.n_segments = static_cast<std::size_t>(segments);
    opts.compactness = compact;
    opts.max_num_iter = static_cast<std::size_t>(iterations);
    std::copy(sample.begin(), sample.end(), opts.spacing.begin());
    opts.enforce_connectivity = connect;
    opts.min_size_factor = min_size;
    opts.max_size_factor = max_size;
    opts.slic_zero = zero;
    opts.start_label = static_cast<std::ptrdiff_t>(start);

    std::array<std::size_t, 4> extents{};
    for (int d = 0; d < rank; ++d)
        extents[static_cast<std::size_t>(d)] = static_cast<std::size_t>(spatial_dims[static_cast<std::size_t>(d)]);
    const std::span<const std::size_t> sp_span(extents.data(), static_cast<std::size_t>(rank));
    const std::size_t channels = axis.is_none() ? 1u : static_cast<std::size_t>(dims.back());

    auto feat_arr = b::as_array(features);
    auto out_arr = b::alloc_c_array<Py_ssize_t>(spatial_dims);
    auto* out_ptr = out_arr.mutable_data();
    const std::size_t out_size = static_cast<std::size_t>(out_arr.size());
    const std::size_t feat_size = static_cast<std::size_t>(feat_arr.size());
    const int typ = feat_arr.dtype().num();

    bool ok = false;
    {
        nb::gil_scoped_release release;
        if (prepared) {
            if (typ == NPY_FLOAT) {
                ok = slimcv::detail::slic_prepared_masked_seeded_into(
                    static_cast<const float*>(feat_arr.data()), feat_size, sp_span, channels,
                    opts, mask_ptr, seed_indices, dense_indices, out_ptr, out_size, planar);
            } else if (typ == NPY_DOUBLE) {
                ok = slimcv::detail::slic_prepared_masked_seeded_into(
                    static_cast<const double*>(feat_arr.data()), feat_size, sp_span, channels,
                    opts, mask_ptr, seed_indices, dense_indices, out_ptr, out_size, planar);
            }
        } else {
            if (typ == NPY_UINT8) {
                ok = slimcv::detail::slic_masked_seeded_into(
                    static_cast<const std::uint8_t*>(feat_arr.data()), feat_size, sp_span, channels,
                    opts, mask_ptr, seed_indices, dense_indices, out_ptr, out_size);
            } else if (typ == NPY_FLOAT) {
                ok = slimcv::detail::slic_masked_seeded_into(
                    static_cast<const float*>(feat_arr.data()), feat_size, sp_span, channels,
                    opts, mask_ptr, seed_indices, dense_indices, out_ptr, out_size);
            } else if (typ == NPY_DOUBLE) {
                ok = slimcv::detail::slic_masked_seeded_into(
                    static_cast<const double*>(feat_arr.data()), feat_size, sp_span, channels,
                    opts, mask_ptr, seed_indices, dense_indices, out_ptr, out_size);
            }
        }
    }
    if (!ok)
        throw nb::value_error("unmasked NaN or infinite values or invalid SLIC parameters");
    return out_arr;
}
Obj watershed(Obj image, Obj markers, Obj conn, Obj offset, Obj mask, double compact, bool line) {
    require_image(image, "watershed");
    auto c = core();
    auto n = np();
    auto dims = shape(image);
    int rank = int(dims.size());
    if (!rank)
        unsupported("watershed");
    if (!mask.is_none()) {
        require_image(mask, "watershed mask");
        if (shape(mask) != dims)
            throw nb::value_error(("`mask` (shape " + nb::cast<std::string>(nb::str(Obj(mask.attr("shape")))) +
                                   ") must have same shape as `image` (shape " +
                                   nb::cast<std::string>(nb::str(Obj(image.attr("shape")))) + ")")
                                      .c_str());
    }
    if (PyArray_Check(markers.ptr()))
        require_image(markers, "watershed markers");
    bool custom = !conn.is_none() && !nb::cast<bool>(n.attr("isscalar")(conn));
    int connectivity = custom || conn.is_none() ? 1 : nb::cast<int>(conn);
    if (markers.is_none() || !PyArray_Check(markers.ptr()) || shape(markers) != dims) {
        auto selected = mask.is_none() ? n.attr("ones")(dims, "?") : mask.attr("astype")("?", "copy"_a = false);
        if (markers.is_none()) {
            auto minima = c.attr("morphology").attr("local_minima")(image, "connectivity"_a = connectivity);
            markers = c.attr("morphology").attr("label")(minima * selected, "connectivity"_a = connectivity);
            markers = markers.attr("astype")("i", "copy"_a = false);
        } else if (!PyArray_Check(markers.ptr())) {
            double fraction = nb::cast<double>(selected.attr("sum")()) / double(b::as_array(image).size());
            if (!std::isfinite(fraction) || !fraction) {
                PyErr_SetString(PyExc_ZeroDivisionError, "division by zero");
                throw nb::python_error();
            }
            markers = c.attr("util").attr("regular_seeds")(image.attr("shape"),
                                                           nb::int_(markers / nb::float_(fraction))) *
                      selected;
        } else
            markers = markers * selected;
        if (shape(markers) != dims)
            throw nb::value_error("`markers` must have same shape as `image`");
    }
    Obj padding = nb::none(), neighbors = nb::none();
    if (custom || !offset.is_none() || connectivity != 1) {
        Shape center(rank, 1);
        std::vector<Shape> points;
        if (custom) {
            auto ext = shape(conn);
            if (std::ssize(ext) != rank)
                throw nb::value_error("connectivity rank mismatch");
            for (int d = 0; d < rank; ++d) {
                if (offset.is_none() && !(ext[d] % 2))
                    throw nb::value_error("footprint size must be odd");
                center[d] = ext[d] / 2;
            }
            points = nb::cast<std::vector<Shape>>(n.attr("argwhere")(conn).attr("tolist")());
        } else {
            points = nb::cast<std::vector<Shape>>(
                c.attr("graph_paths_offsets")(rank, std::clamp(connectivity, 1, rank)));
            for (auto& p : points)
                for (auto& x : p)
                    ++x;
            points.push_back(center);
        }
        if (!offset.is_none())
            center = nb::cast<Shape>(n.attr("asarray")(offset).attr("tolist")());
        if (std::ssize(center) != rank)
            throw nb::value_error("offset rank mismatch");
        std::vector<std::pair<double, Py_ssize_t>> moves;
        for (auto& p : points) {
            Py_ssize_t flat = 0;
            double dist = 0;
            for (int d = 0; d < rank; ++d) {
                if (center[d] < 0 || center[d] > INT_MAX || p[d] > 2 * center[d])
                    throw nb::value_error("watershed offset does not pad the populated footprint");
                auto delta = p[d] - center[d];
                if (dims[d] > INT_MAX ||
                    std::abs(double(flat)) * (dims[d] + 2 * center[d]) + std::abs(delta) > double(INT_MAX))
                    unsupported("watershed padded extent");
                flat = flat * (dims[d] + 2 * center[d]) + delta;
                dist += double(delta) * delta;
            }
            moves.emplace_back(dist, flat);
        }
        std::stable_sort(moves.begin(), moves.end(), [](auto a, auto b) { return a.first < b.first; });
        Shape flat;
        for (size_t i = 1; i < moves.size(); ++i)
            flat.push_back(moves[i].second);
        padding = nb::cast(center);
        neighbors = nb::cast(flat);
    }
    return c.attr("watershed")(image, markers, mask, compact, line, padding, neighbors);
}
} // namespace
void bind_segmentation_algorithms(nb::module_& sub) {
    sub.def("_noop", [](Obj) {});
    Obj noop = sub.attr("_noop");
    sub.def("active_contour", &active_contour, "image"_a, "snake"_a, "alpha"_a = .01, "beta"_a = .1,
            "w_line"_a = 0., "w_edge"_a = 1, "gamma"_a = .01, "max_px_move"_a = 1., "max_num_iter"_a = 2500,
            "convergence"_a = .1, nb::kw_only(), "boundary_condition"_a = "periodic");
    sub.def("chan_vese", &chan_vese, "image"_a, "mu"_a = .25, "lambda1"_a = 1., "lambda2"_a = 1.,
            "tol"_a = .001, "max_num_iter"_a = 500, "dt"_a = .5, "init_level_set"_a = "checkerboard",
            "extended_output"_a = false);
    sub.def("felzenszwalb", &felzenszwalb, "image"_a, "scale"_a = 1, "sigma"_a = .8, "min_size"_a = 20,
            nb::kw_only(), "channel_axis"_a.none() = -1);
    sub.def("inverse_gaussian_gradient", &inverse_gaussian_gradient, "image"_a, "alpha"_a = 100.,
            "sigma"_a = 5.);
    sub.def("morphological_chan_vese", &morphological_chan_vese, "image"_a, "num_iter"_a,
            "init_level_set"_a = "checkerboard", "smoothing"_a = 1, "lambda1"_a = 1, "lambda2"_a = 1,
            "iter_callback"_a = noop);
    sub.def("morphological_geodesic_active_contour", &morphological_geodesic_active_contour, "gimage"_a,
            "num_iter"_a, "init_level_set"_a = "disk", "smoothing"_a = 1, "threshold"_a = "auto",
            "balloon"_a = 0, "iter_callback"_a = noop);
    sub.def("quickshift", &quickshift, "image"_a, "ratio"_a = 1., "kernel_size"_a = 5, "max_dist"_a = 10,
            "return_tree"_a = false, "sigma"_a = 0, "convert2lab"_a = true, "rng"_a = 42, nb::kw_only(),
            "channel_axis"_a = -1);
    sub.def("random_walker", &random_walker, "data"_a, "labels"_a, "beta"_a = 130, "mode"_a.none() = "cg_j",
            "tol"_a = .001, "copy"_a = true, "return_full_prob"_a = false, "spacing"_a = nb::none(),
            nb::kw_only(), "prob_tol"_a = .001, "channel_axis"_a = nb::none());
    sub.def("slic", &slic, "image"_a, "n_segments"_a = 100, "compactness"_a = 10., "max_num_iter"_a = 10,
            "sigma"_a = 0, "spacing"_a = nb::none(), "convert2lab"_a = nb::none(),
            "enforce_connectivity"_a = true, "min_size_factor"_a = .5, "max_size_factor"_a = 3,
            "slic_zero"_a = false, "start_label"_a = 1, "mask"_a = nb::none(), nb::kw_only(),
            "channel_axis"_a.none() = -1);
    sub.def("watershed", &watershed, "image"_a, "markers"_a = nb::none(), "connectivity"_a.none() = 1,
            "offset"_a = nb::none(), "mask"_a = nb::none(), "compactness"_a = 0, "watershed_line"_a = false);
}
