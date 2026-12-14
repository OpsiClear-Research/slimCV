#include "bind_api_common.hpp"
#include "bind_pixel_type.hpp"
#include "regionprops_nd.hpp"
#include "slimcv/convex_hull_image.hpp"

#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <numbers>
#include <numeric>
#include <set>
#include <string>
#include <vector>

namespace nb = nanobind;
namespace b = slimcv::bindings;
using namespace nb::literals;
using nb::object;
namespace {
nb::module_ np() {
    return nb::module_::import_("numpy");
}
nb::module_ core() {
    return nb::module_::import_("slimcv._core");
}
object measure() {
    return core().attr("measure");
}
b::array checked(nb::handle v) {
    auto a = b::as_array(v);
    b::check_array_storage_with_buffers(a);
    return a;
}
bool truth(nb::handle v) {
    int r = PyObject_IsTrue(v.ptr());
    if (r < 0)
        throw nb::python_error();
    return r != 0;
}
void unsupported(const std::string &msg) {
    PyErr_SetString(PyExc_NotImplementedError, msg.c_str());
    throw nb::python_error();
}

// Traditional descriptor names remain valid as region and table keys.
// See third_party/scikit-image-LICENSE.txt for the public property conventions.
const std::map<std::string, std::string> aliases{
    {"Area", "area"},
    {"BoundingBox", "bbox"},
    {"BoundingBoxArea", "area_bbox"},
    {"bbox_area", "area_bbox"},
    {"CentralMoments", "moments_central"},
    {"Centroid", "centroid"},
    {"ConvexArea", "area_convex"},
    {"convex_area", "area_convex"},
    {"ConvexImage", "image_convex"},
    {"convex_image", "image_convex"},
    {"Coordinates", "coords"},
    {"Eccentricity", "eccentricity"},
    {"EquivDiameter", "equivalent_diameter_area"},
    {"equivalent_diameter", "equivalent_diameter_area"},
    {"EulerNumber", "euler_number"},
    {"Extent", "extent"},
    {"FeretDiameter", "feret_diameter_max"},
    {"FeretDiameterMax", "feret_diameter_max"},
    {"FilledArea", "area_filled"},
    {"filled_area", "area_filled"},
    {"FilledImage", "image_filled"},
    {"filled_image", "image_filled"},
    {"HuMoments", "moments_hu"},
    {"Image", "image"},
    {"InertiaTensor", "inertia_tensor"},
    {"InertiaTensorEigvals", "inertia_tensor_eigvals"},
    {"IntensityImage", "image_intensity"},
    {"intensity_image", "image_intensity"},
    {"Label", "label"},
    {"LocalCentroid", "centroid_local"},
    {"local_centroid", "centroid_local"},
    {"MajorAxisLength", "axis_major_length"},
    {"major_axis_length", "axis_major_length"},
    {"MaxIntensity", "intensity_max"},
    {"max_intensity", "intensity_max"},
    {"MeanIntensity", "intensity_mean"},
    {"mean_intensity", "intensity_mean"},
    {"MinIntensity", "intensity_min"},
    {"min_intensity", "intensity_min"},
    {"std_intensity", "intensity_std"},
    {"MinorAxisLength", "axis_minor_length"},
    {"minor_axis_length", "axis_minor_length"},
    {"Moments", "moments"},
    {"NormalizedMoments", "moments_normalized"},
    {"Orientation", "orientation"},
    {"Perimeter", "perimeter"},
    {"CroftonPerimeter", "perimeter_crofton"},
    {"Slice", "slice"},
    {"Solidity", "solidity"},
    {"WeightedCentralMoments", "moments_weighted_central"},
    {"weighted_moments_central", "moments_weighted_central"},
    {"WeightedCentroid", "centroid_weighted"},
    {"weighted_centroid", "centroid_weighted"},
    {"WeightedHuMoments", "moments_weighted_hu"},
    {"weighted_moments_hu", "moments_weighted_hu"},
    {"WeightedLocalCentroid", "centroid_weighted_local"},
    {"weighted_local_centroid", "centroid_weighted_local"},
    {"WeightedMoments", "moments_weighted"},
    {"weighted_moments", "moments_weighted"},
    {"WeightedNormalizedMoments", "moments_weighted_normalized"},
    {"weighted_moments_normalized", "moments_weighted_normalized"}};
const std::map<std::string, std::string> columns{{"area", "float64"},
                                                 {"area_bbox", "float64"},
                                                 {"area_convex", "float64"},
                                                 {"area_filled", "float64"},
                                                 {"axis_major_length", "float64"},
                                                 {"axis_minor_length", "float64"},
                                                 {"bbox", "intp"},
                                                 {"centroid", "float64"},
                                                 {"centroid_local", "float64"},
                                                 {"centroid_weighted", "float64"},
                                                 {"centroid_weighted_local", "float64"},
                                                 {"coords", "object"},
                                                 {"coords_scaled", "object"},
                                                 {"eccentricity", "float64"},
                                                 {"equivalent_diameter_area", "float64"},
                                                 {"euler_number", "intp"},
                                                 {"extent", "float64"},
                                                 {"feret_diameter_max", "float64"},
                                                 {"image", "object"},
                                                 {"image_convex", "object"},
                                                 {"image_filled", "object"},
                                                 {"image_intensity", "object"},
                                                 {"inertia_tensor", "float64"},
                                                 {"inertia_tensor_eigvals", "float64"},
                                                 {"intensity_max", "float64"},
                                                 {"intensity_mean", "float64"},
                                                 {"intensity_median", "float64"},
                                                 {"intensity_min", "float64"},
                                                 {"intensity_std", "float64"},
                                                 {"label", "intp"},
                                                 {"moments", "float64"},
                                                 {"moments_central", "float64"},
                                                 {"moments_hu", "float64"},
                                                 {"moments_normalized", "float64"},
                                                 {"moments_weighted", "float64"},
                                                 {"moments_weighted_central", "float64"},
                                                 {"moments_weighted_hu", "float64"},
                                                 {"moments_weighted_normalized", "float64"},
                                                 {"num_pixels", "intp"},
                                                 {"orientation", "float64"},
                                                 {"perimeter", "float64"},
                                                 {"perimeter_crofton", "float64"},
                                                 {"slice", "object"},
                                                 {"solidity", "float64"}};
const std::set<std::string> cacheable{"num_pixels",
                                      "area",
                                      "area_convex",
                                      "image_convex",
                                      "image_filled",
                                      "image",
                                      "inertia_tensor",
                                      "inertia_tensor_eigvals",
                                      "image_intensity",
                                      "moments",
                                      "moments_central",
                                      "moments_normalized",
                                      "moments_weighted",
                                      "moments_weighted_central",
                                      "moments_weighted_normalized"};
const std::set<std::string> only_2d{"eccentricity", "moments_hu",        "orientation",
                                    "perimeter",    "perimeter_crofton", "moments_weighted_hu"};

using P3 = std::array<double, 3>;
P3 minus(P3 a, P3 b) {
    return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}
P3 cross(P3 a, P3 b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
double dot(P3 a, P3 b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
struct Face {
    int a, b, c;
    P3 normal;
};
double side(const Face &face, const std::vector<P3> &points, P3 p) {
    return dot(face.normal, minus(p, points[face.a]));
}

// Incremental oriented triangular hull. Only scan-line endpoints can be
// extreme. Keeping the boundary edges of the visible faces gives the horizon.
std::vector<Face> hull3(const std::vector<P3> &points) {
    const auto n = static_cast<int>(points.size());
    if (n < 4)
        return {};
    int b = 1, c = -1, e = -1;
    P3 direction = minus(points[b], points[0]), normal{};
    for (int i = 2; i < n; ++i) {
        normal = cross(direction, minus(points[i], points[0]));
        if (dot(normal, normal) > 0) {
            c = i;
            break;
        }
    }
    if (c < 0)
        return {};
    for (int i = 1; i < n; ++i)
        if (dot(normal, minus(points[i], points[0])) != 0) {
            e = i;
            break;
        }
    if (e < 0)
        return {};
    P3 inside{};
    for (int j = 0; j < 3; ++j)
        inside[j] = (points[0][j] + points[b][j] + points[c][j] + points[e][j]) / 4;
    auto face = [&](int a, int b, int c) {
        Face f{a, b, c, cross(minus(points[b], points[a]), minus(points[c], points[a]))};
        if (side(f, points, inside) > 0) {
            std::swap(f.b, f.c);
            for (auto &x : f.normal)
                x = -x;
        }
        return f;
    };
    std::vector<Face> faces{face(0, b, c), face(0, b, e), face(0, c, e), face(b, c, e)};
    for (int i = 1; i < n; ++i) {
        if (i == b || i == c || i == e)
            continue;
        std::set<std::pair<int, int>> horizon;
        auto visible = [&](const Face &f) {
            if (side(f, points, points[i]) <= 0)
                return false;
            for (auto [u, v] : {std::pair{f.a, f.b}, std::pair{f.b, f.c}, std::pair{f.c, f.a}}) {
                if (!horizon.erase({v, u}))
                    horizon.emplace(u, v);
            }
            return true;
        };
        faces.erase(std::remove_if(faces.begin(), faces.end(), visible), faces.end());
        for (auto [u, v] : horizon)
            faces.push_back(face(u, v, i));
    }
    return faces;
}

object convex_image(const object &image) {
    auto a = b::as_c_array<bool>(image);
    if (a.ndim() < 1 || a.ndim() > 3)
        unsupported("Convex hull properties support 1D, 2D and 3D regions only");
    std::vector<Py_ssize_t> shape(a.shape(), a.shape() + a.ndim());
    auto out = b::alloc_c_array<bool>(shape);
    std::fill_n(out.mutable_data(), out.size(), false);
    const auto *pixels = reinterpret_cast<const uint8_t *>(a.data());
    auto *dest = reinterpret_cast<uint8_t *>(out.mutable_data());
    if (a.ndim() == 1) {
        Py_ssize_t lo = 0, hi = shape[0];
        while (lo < hi && !pixels[lo]) ++lo;
        while (hi > lo && !pixels[hi - 1]) --hi;
        std::fill(dest + lo, dest + hi, 1);
        return out;
    }
    if (a.ndim() == 2 && slimcv::convex_hull_image_into(pixels, shape[0], shape[1], true, true, dest))
        return out;
    const auto width = shape.back();
    if (!width)
        return out;
    std::vector<P3> points;
    for (Py_ssize_t row = 0; row < a.size() / width; ++row) {
        const auto *line = pixels + row * width;
        auto first = std::find(line, line + width, 1);
        if (first == line + width)
            continue;
        auto last =
            std::find(std::make_reverse_iterator(line + width), std::make_reverse_iterator(first), 1).base() -
            1;
        P3 p{a.ndim() == 3 ? double(row / shape[1]) : 0., double(row % (a.ndim() == 3 ? shape[1] : shape[0])),
             double(first - line)};
        points.push_back(p);
        if (first != last) {
            p[2] = double(last - line);
            points.push_back(p);
        }
    }
    if (points.empty())
        return out;
    std::set<int> extreme;
    if (a.ndim() == 3) {
        for (auto f : hull3(points)) {
            extreme.insert(f.a);
            extreme.insert(f.b);
            extreme.insert(f.c);
        }
        if (extreme.empty())
            return out;
    } else {
        for (int i = 0; i < int(points.size()); ++i)
            extreme.insert(i);
    }
    // The pixel footprint has its vertices at the midpoints of the voxel faces.
    std::set<P3> offsets;
    for (int i : extreme)
        for (int axis = 0; axis < 3; ++axis)
            for (double s : {-.5, .5}) {
                auto p = points[i];
                p[axis] += s;
                offsets.insert(p);
            }
    points.assign(offsets.begin(), offsets.end());
    auto faces = hull3(points);
    for (Py_ssize_t i = 0; i < out.size(); ++i) {
        if (pixels[i]) {
            dest[i] = 1;
            continue;
        }
        auto row = i / width;
        P3 p{a.ndim() == 3 ? double(row / shape[1]) : 0., double(row % (a.ndim() == 3 ? shape[1] : shape[0])),
             double(i % width)};
        dest[i] =
            std::none_of(faces.begin(), faces.end(), [&](const Face &f) { return side(f, points, p) > 0; });
    }
    return out;
}
object filled_image(const object &image) {
    auto padded = np().attr("pad")(image, 1);
    auto back = np().attr("logical_not")(padded);
    auto labels = measure().attr("label")(back);
    object exterior = labels[nb::make_tuple(0) * nb::int_(nb::cast<int>(image.attr("ndim")))];
    auto body = np().attr("not_equal")(labels, exterior);
    return body[nb::make_tuple(nb::slice(1, -1)) * nb::int_(nb::cast<int>(image.attr("ndim")))];
}

struct RegionProperties {
    object labels, intensity, label, slice, spacing, offset, pixel_area;
    nb::dict cache, extras;
    bool cached, multichannel;
    int ndim;

    nb::list keys() const {
        nb::list names;
        for (const auto &[k, type] : columns) {
            if (intensity.is_none() && (k.find("intensity") != k.npos || k.find("weighted") != k.npos))
                continue;
            names.append(k);
        }
        for (auto [name, fn] : extras)
            if (!columns.count(nb::cast<std::string>(name)))
                names.append(name);
        return names;
    }
    object get(std::string name) {
        if (auto alias = aliases.find(name); alias != aliases.end())
            name = alias->second;
        bool store = cached && cacheable.count(name);
        auto key = nb::str(name.c_str());
        if (store && cache.contains(key))
            return cache[key];
        object value = compute(name);
        if (store)
            cache[key] = value;
        return value;
    }
    object start() const {
        nb::list origin;
        for (auto s : slice)
            origin.append(s.attr("start"));
        return np().attr("array")(origin);
    }
    template <class F> object channels(const object &field, F function) {
        if (!multichannel)
            return function(field, 0);
        nb::list per_channel;
        auto n = nb::cast<Py_ssize_t>(intensity.attr("shape")[-1]);
        for (Py_ssize_t i = 0; i < n; ++i)
            per_channel.append(function(object(field[nb::make_tuple(nb::ellipsis(), i)]), i));
        return np().attr("stack")(per_channel, "axis"_a = -1);
    }
    object center_from(const object &m) const {
        auto zero = nb::make_tuple(0) * nb::int_(ndim);
        nb::list center;
        for (int axis = 0; axis < ndim; ++axis) {
            std::vector<int> p(ndim, 0);
            p[axis] = 1;
            center.append(m[nb::tuple(nb::cast(p))] / m[zero]);
        }
        return np().attr("asarray")(center);
    }
    object compute(const std::string &k);
};

int required_arguments(const object &callback) {
    auto signature = nb::module_::import_("inspect").attr("signature")(callback);
    int arity = 0;
    for (auto p : signature.attr("parameters").attr("values")())
        if (p.attr("default").is(signature.attr("empty")) && nb::cast<int>(p.attr("kind")) < 2)
            ++arity;
    return arity;
}

object RegionProperties::compute(const std::string &k) {
    if (k == "label")
        return label;
    if (k == "slice")
        return slice;
    if (k == "bbox") {
        nb::list bounds;
        for (auto attr : {"start", "stop"})
            for (auto s : slice)
                bounds.append(s.attr(attr));
        return nb::tuple(bounds);
    }
    if (k == "image") {
        checked(labels);
        return np().attr("equal")(labels[slice], label);
    }
    if (k == "num_pixels")
        return get("image").attr("sum")();
    if (k == "area")
        return get("image").attr("sum")() * pixel_area;
    if (k == "area_bbox")
        return get("image").attr("size") * pixel_area;
    if (k == "extent")
        return get("area") / get("area_bbox");
    if (k == "coords" || k == "coords_scaled") {
        auto points = start() + np().attr("argwhere")(get("image"));
        return (k == "coords" ? points : points * spacing) + offset;
    }
    if (k == "centroid")
        return nb::tuple(get("coords_scaled").attr("mean")("axis"_a = 0));
    if (k == "image_filled")
        return ndim == 1 ? convex_image(get("image")) : filled_image(get("image"));
    if (k == "image_convex")
        return convex_image(get("image"));
    if (k == "area_filled" || k == "area_convex")
        return get(k == "area_filled" ? "image_filled" : "image_convex").attr("sum")() * pixel_area;
    if (k == "solidity")
        return get("area") / get("area_convex");
    if (k == "equivalent_diameter_area") {
        const auto volume = nb::cast<double>(get("area"));
        if (ndim == 1)
            return nb::float_(volume);
        if (ndim == 4)
            return nb::float_(std::pow(32 * volume / (std::numbers::pi * std::numbers::pi), .25));
        return nb::float_(std::pow(2 * ndim * volume / std::numbers::pi, 1. / ndim));
    }
    if (k == "euler_number") {
        if (ndim == 2 || ndim == 3)
            return measure().attr("euler_number")(get("image"), ndim);
        auto mask = b::as_c_array<bool>(get("image"));
        if (mask.ndim() != ndim)
            throw nb::value_error("Region mask must have the same rank as the label image");
        std::array<size_t, 4> shape{};
        std::copy_n(mask.shape(), ndim, shape.begin());
        return nb::int_(slimcv::detail::regionprops_euler_nd(
            reinterpret_cast<const uint8_t *>(mask.data()), {shape.data(), size_t(ndim)}));
    }
    if (k == "feret_diameter_max") {
        if (ndim == 1)
            return np().attr("abs")(get("area_convex"));
        if (ndim != 2 && ndim != 3)
            unsupported("feret_diameter_max supports 1D, 2D and 3D regions only");
        auto hull = np().attr("pad")(get("image_convex"), 2);
        object coords = ndim == 2 ? np().attr("vstack")(measure().attr("find_contours")(hull, 0.5, "high"))
                                  : object(measure().attr("marching_cubes")(hull, 0.5)[0]);
        auto a = b::as_c_array<double>(coords * spacing);
        double max2 = 0.;
        for (Py_ssize_t i = 0; i < a.shape(0); ++i)
            for (Py_ssize_t j = 0; j < i; ++j) {
                double d2 = 0.;
                for (int axis = 0; axis < ndim; ++axis) {
                    auto delta = a.data()[i * ndim + axis] - a.data()[j * ndim + axis];
                    d2 += delta * delta;
                }
                max2 = std::max(max2, d2);
            }
        return nb::float_(std::sqrt(max2));
    }
    if (k == "centroid_local" || k == "centroid_weighted_local")
        return center_from(get(k == "centroid_local" ? "moments" : "moments_weighted"));
    if (k == "moments")
        return measure().attr("moments")(get("image").attr("astype")("uint8"), 3, "spacing"_a = spacing);
    if (k == "moments_central")
        return measure().attr("moments_central")(get("image").attr("astype")("uint8"), get("centroid_local"),
                                                 3, "spacing"_a = spacing);
    if (k == "moments_normalized")
        return measure().attr("moments_normalized")(get("moments_central"), 3, spacing);
    if (ndim != 2 && only_2d.count(k))
        unsupported("Property " + k + " is not implemented for " + std::to_string(ndim) + "D images");
    if (k == "moments_hu" || k == "moments_weighted_hu") {
        if (!truth(np().attr("equal")(spacing, 1).attr("all")()))
            unsupported("`moments_hu` supports spacing = (1, 1) only");
        if (k == "moments_hu")
            return measure().attr("moments_hu")(get("moments_normalized"));
        return channels(get("moments_weighted_normalized"),
                        [](object m, Py_ssize_t) { return measure().attr("moments_hu")(m); });
    }
    if (k == "inertia_tensor")
        return measure().attr("inertia_tensor")(get("image"), get("moments_central"));
    if (k == "inertia_tensor_eigvals")
        return measure().attr("inertia_tensor_eigvals")(get("image"), "T"_a = get("inertia_tensor"));
    if (k == "orientation") {
        auto t = b::as_c_array<double>(get("inertia_tensor"));
        double a = t.data()[0], b = t.data()[1], c = t.data()[3];
        return nb::float_(a == c ? (b < 0 ? 1 : -1) * std::numbers::pi / 4 : .5 * std::atan2(-2 * b, c - a));
    }
    if (k == "eccentricity" || k == "axis_major_length" || k == "axis_minor_length") {
        if (ndim == 1) {
            // A line's inertia tensor is identically zero, not its variance.
            auto mu = b::as_c_array<double>(get("moments_central"));
            return nb::float_(2 * std::sqrt(3 * mu.data()[2] / mu.data()[0]));
        }
        auto v = b::as_c_array<double>(get("inertia_tensor_eigvals"));
        bool major = k == "axis_major_length";
        if (ndim == 4) {
            // I = tr(C) Id - C. The equivalent ellipsoid has squared
            // semi-axes (ndim + 2) times the covariance eigenvalues.
            const double trace = std::accumulate(v.data(), v.data() + ndim, 0.) / (ndim - 1);
            const double variance = trace - v.data()[major ? ndim - 1 : 0];
            return nb::float_(2 * std::sqrt((ndim + 2) * std::max(0., variance)));
        }
        double a = v.data()[0], b = v.data()[1];
        if (k == "eccentricity")
            return nb::float_(a == 0 ? 0. : std::sqrt(1. - b / a));
        if (ndim == 2)
            return nb::float_(4 * std::sqrt(major ? a : b));
        double c = v.data()[2];
        return nb::float_(std::sqrt(std::max(0., 10. * (major ? a + b - c : -a + b + c))));
    }
    if (k == "perimeter" || k == "perimeter_crofton") {
        if (nb::len(np().attr("unique")(spacing)) != 1)
            unsupported("`" + k + "` supports isotropic spacings only");
        return measure().attr(k.c_str())(get("image"), 4) * spacing[0];
    }
    if (columns.count(k) && intensity.is_none())
        throw nb::attribute_error(("No intensity image specified for " + k).c_str());
    if (k == "image_intensity") {
        auto mask = get("image");
        checked(intensity);
        return intensity[slice] * (multichannel ? np().attr("expand_dims")(mask, -1) : mask);
    }
    if (k.starts_with("intensity_")) {
        object values = get("image_intensity")[get("image")];
        auto result = np().attr(k.substr(10).c_str())(values, "axis"_a = 0);
        return k == "intensity_min" || k == "intensity_max"
                   ? result.attr("astype")("float64", "copy"_a = false)
                   : result;
    }
    if (k == "centroid_weighted") {
        auto local = get("centroid_weighted_local");
        // The Python weighted centroid uses the scaled slice origin, not
        // the display offset applied by coords_scaled and centroid.
        auto origin = start() * spacing;
        return nb::tuple(local + (multichannel ? np().attr("expand_dims")(origin, -1) : origin));
    }
    if (k == "moments_weighted" || k == "moments_weighted_central") {
        auto image = get("image_intensity").attr("astype")("float64", "copy"_a = false);
        if (k == "moments_weighted")
            return channels(image, [&](object a, Py_ssize_t) {
                return measure().attr("moments")(a, "spacing"_a = spacing);
            });
        auto center = get("centroid_weighted_local");
        return channels(image, [&](object a, Py_ssize_t i) {
            object c = multichannel ? object(center[nb::make_tuple(nb::ellipsis(), i)]) : center;
            return measure().attr("moments_central")(a, c, "spacing"_a = spacing);
        });
    }
    if (k == "moments_weighted_normalized")
        return channels(get("moments_weighted_central"), [&](object a, Py_ssize_t) {
            return measure().attr("moments_normalized")(a, 3, spacing);
        });
    if (extras.contains(k.c_str())) {
        object fn = extras[k.c_str()];
        int arity = required_arguments(fn);
        auto mask = get("image");
        if (arity == 1)
            return fn(mask);
        if (arity == 2 && !intensity.is_none())
            return channels(get("image_intensity"), [&](object a, Py_ssize_t) { return fn(mask, a); });
        throw nb::attribute_error(
            ("Extra property " + k + " requires a region mask and optionally an intensity image").c_str());
    }
    throw nb::attribute_error(k.c_str());
}

nb::list sparse_bounds(const b::array &labels) {
    b::check_array_storage_with_buffers(labels);
    const auto rank = labels.ndim();
    slimcv::ComponentsView view;
    view.data = labels.data();
    view.type = b::pixel_type(labels.dtype(), false);
    view.swap = !b::is_native_byteorder(labels);
    view.shape.assign(labels.shape(), labels.shape() + rank);
    view.strides.assign(labels.strides(), labels.strides() + rank);
    std::vector<slimcv::detail::RegionPropsBoundsND> boxes;
    {
        nb::gil_scoped_release release;
        boxes = slimcv::detail::regionprops_bounds_nd(view);
    }
    nb::list rows;
    for (const auto &box : boxes) {
        auto slices = b::sized_tuple(rank);
        for (Py_ssize_t d = 0; d < rank; ++d)
            b::tuple_set_item(slices, d, nb::slice(box.start[d], box.stop[d]));
        rows.append(nb::make_tuple(box.label, slices));
    }
    return rows;
}

nb::list regionprops(object labels, object intensity, bool cache, object extra, object spacing,
                     object offset) {
    auto a = checked(labels);
    const int ndim = int(a.ndim());
    if (ndim < 1 || ndim > 4)
        throw nb::type_error("label_image must have 1 to 4 spatial dimensions");
    if (a.dtype().kind() != 'i' && a.dtype().kind() != 'u')
        throw nb::type_error("Non-integer label_image types are ambiguous");
    bool multi = false;
    if (!intensity.is_none()) {
        auto v = checked(intensity);
        multi = v.ndim() == ndim + 1;
        if ((!multi && v.ndim() != ndim) || !std::equal(a.shape(), a.shape() + ndim, v.shape()))
            throw nb::value_error(
                "Label and intensity image shapes must match, except for channel (last) axis.");
        intensity = v;
    }
    offset = offset.is_none() ? np().attr("zeros")(ndim, "intp") : np().attr("asarray")(offset);
    if (!offset.attr("shape").equal(nb::make_tuple(ndim)))
        throw nb::value_error("Offset must have one value per image dimension");
    spacing = spacing.is_none() ? np().attr("ones")(ndim) : np().attr("asarray")(spacing);
    if (!nb::cast<int>(spacing.attr("ndim")))
        spacing = np().attr("broadcast_to")(spacing, nb::make_tuple(ndim));
    if (!spacing.attr("shape").equal(nb::make_tuple(ndim)))
        throw nb::value_error("spacing must have one value per image dimension");
    if (!std::strchr("uif", b::as_array(spacing).dtype().kind()))
        throw nb::type_error("spacing must contain real numbers");
    auto area = spacing.attr("prod")();
    nb::dict extras;
    if (!extra.is_none())
        for (auto fn : extra) {
            object name = fn.attr("__name__");
            extras[name] = fn;
            if (columns.count(nb::cast<std::string>(name)) &&
                PyErr_WarnEx(PyExc_UserWarning, "Extra property is shadowed by an existing region property.",
                             1) < 0)
                throw nb::python_error();
        }
    if (!a.size())
        a.attr("max")();
    object prepared = nb::none();
    if (ndim == 2 || ndim == 3)
        prepared = core().attr("regionprops_state_prepare")(a, true);
    nb::list bounds = prepared.is_none() ? sparse_bounds(a) : nb::cast<nb::list>(prepared[1]);
    nb::list result;
    for (auto row : bounds)
        result.append(nb::cast(RegionProperties{a, intensity, object(row[0]), object(row[1]), spacing, offset,
                                                area, nb::dict(), extras, cache, multi, ndim}));
    return result;
}

nb::dict regionprops_table(object labels, object intensity, object properties, bool cache, std::string sep,
                           object extra, object spacing) {
    auto regions = regionprops(labels, intensity, cache, extra, spacing, nb::none());
    const auto count = regions.size();
    if (!count) {
        auto a = checked(labels);
        auto shape = nb::make_tuple(3) * nb::int_(a.ndim());
        auto sample = np().attr("zeros")(shape, "intp");
        sample[nb::make_tuple(1) * nb::int_(a.ndim())] = 1;
        if (!intensity.is_none()) {
            auto intensities = checked(intensity);
            if (intensities.ndim() > a.ndim())
                shape = shape + nb::make_tuple(intensities.shape(a.ndim()));
            intensity = np().attr("zeros")(shape, intensities.dtype());
        }
        regions = regionprops(sample, intensity, cache, extra, spacing, nb::none());
    }
    nb::list names(properties);
    if (!extra.is_none())
        for (auto fn : extra)
            names.append(fn.attr("__name__"));
    nb::dict result;
    for (auto prop : names) {
        auto name = nb::cast<std::string>(prop);
        auto canonical = aliases.count(name) ? aliases.at(name) : name;
        std::string type = columns.count(canonical) ? columns.at(canonical) : "";
        nb::list values;
        for (auto r : regions)
            values.append(nb::cast<RegionProperties &>(r).get(canonical));
        if (canonical == "label" && nb::cast<uint64_t>(values[values.size() - 1]) > uint64_t(PY_SSIZE_T_MAX))
            type = "uint64";
        if (type.empty()) {
            // Infer size-dependent columns even when this particular image
            // contains only one region (or several equally sized regions).
            object first_region = regions[0];
            const auto &sample = nb::cast<RegionProperties &>(first_region);
            object fn = sample.extras[canonical.c_str()];
            const int arity = required_arguments(fn);
            auto rng = np().attr("random").attr("default_rng")();
            auto probe = [&](int side, nb::tuple padding) {
                auto mask = np().attr("ones")(nb::make_tuple(side) * nb::int_(sample.ndim), "bool");
                mask = np().attr("pad")(mask, padding);
                return arity == 2 ? fn(mask, rng.attr("random")(mask.attr("shape"))) : fn(mask);
            };
            auto one = np().attr("asarray")(probe(1, nb::make_tuple(0, 1)));
            auto two = np().attr("asarray")(probe(2, nb::make_tuple(1, 0)));
            type = !one.attr("dtype").attr("kind").equal(nb::str("O")) &&
                           one.attr("shape").equal(two.attr("shape"))
                       ? nb::cast<std::string>(one.attr("dtype").attr("str"))
                       : "object";
        }
        if (type == "object") {
            auto column = np().attr("empty")(count, "object");
            for (size_t i = 0; i < count; ++i)
                column[i] = values[i];
            result[prop] = column;
            continue;
        }
        auto stacked = np().attr("asarray")(values, "dtype"_a = type.empty() ? object(nb::none())
                                                                             : object(nb::str(type.c_str())));
        auto dimensions = nb::cast<std::vector<Py_ssize_t>>(stacked.attr("shape"));
        dimensions.erase(dimensions.begin());
        for (auto idx : np().attr("ndindex")(nb::tuple(nb::cast(dimensions)))) {
            std::string column = name;
            for (auto j : idx)
                column += sep + std::to_string(nb::cast<Py_ssize_t>(j));
            auto selector = nb::make_tuple(nb::slice(Py_ssize_t(count))) + idx;
            result[column.c_str()] = stacked[selector].attr("copy")();
        }
    }
    return result;
}
} // namespace

void bind_measure_regions(nb::module_ &sub) {
    using R = RegionProperties;
    auto cls = nb::class_<R>(sub, "RegionProperties");
    cls.def_rw("label", &R::label)
        .def_rw("slice", &R::slice)
        .def_ro("_label_image", &R::labels)
        .def_ro("_intensity_image", &R::intensity)
        .def_rw("_spacing", &R::spacing)
        .def_rw("_pixel_area", &R::pixel_area)
        .def_rw("_offset", &R::offset)
        .def_ro("_cache", &R::cache)
        .def_rw("_cache_active", &R::cached)
        .def("keys", &R::keys)
        .def("__iter__", [](const R &r) { return nb::iter(r.keys()); })
        .def("__getitem__", &R::get)
        .def("__getattr__", &R::get)
        .def("__eq__", [](R &a, R &b) {
            auto equal = np().attr("array_equal");
            return a.label.equal(b.label) && a.slice.equal(b.slice) &&
                   truth(equal(a.get("image"), b.get("image"))) && truth(equal(a.spacing, b.spacing)) &&
                   truth(equal(a.offset, b.offset)) && truth(equal(a.intensity, b.intensity));
        });
    for (const auto &[key, type] : columns) {
        if (key == "label" || key == "slice")
            continue;
        cls.def_prop_ro(key.c_str(), [name = key](R &self) { return self.get(name); });
    }
    sub.def("regionprops", &regionprops, "label_image"_a, "intensity_image"_a = nb::none(), "cache"_a = true,
            nb::kw_only(), "extra_properties"_a = nb::none(), "spacing"_a = nb::none(),
            "offset"_a = nb::none());
    sub.def("regionprops_table", &regionprops_table, "label_image"_a, "intensity_image"_a = nb::none(),
            "properties"_a = nb::make_tuple("label", "bbox"), nb::kw_only(), "cache"_a = true,
            "separator"_a = "-", "extra_properties"_a = nb::none(), "spacing"_a = nb::none());
}
