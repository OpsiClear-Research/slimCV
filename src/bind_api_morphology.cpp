#include "bind_api_common.hpp"
#include "bind_pixel_type.hpp"
#include "border_index.hpp"
#include "slimcv/isotropic_morphology.hpp"
#include "slimcv/morphology.hpp"

#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <array>
#include <bit>
#include <deque>
#include <set>
#include <cmath>
#include <numeric>
#include <unordered_map>

namespace nb = nanobind;
namespace b = slimcv::bindings;
using namespace nb::literals;

namespace morphology_api {
nb::tuple footprint_sequence(nb::handle);
void bind_footprints(nb::module_&, nb::module_, nb::module_);
} // namespace morphology_api

namespace {
using Shape = std::vector<Py_ssize_t>;
using Footprint = slimcv::MorphologyFootprint;
using Mode = slimcv::MorphologyMode;
using Op = slimcv::MorphologyOp;

struct Modules {
    nb::module_ core, np;
};

Shape dimensions(const b::array& a) { return {a.shape(), a.shape() + a.ndim()}; }

b::array checked(nb::handle obj) {
    auto a = b::as_array(obj);
    b::check_array_storage_with_buffers(a);
    return a;
}

b::array contiguous(nb::handle obj) {
    auto a = checked(obj);
    if (!b::is_native_byteorder(a))
        a = nb::cast<b::array>(a.attr("astype")(a.dtype().attr("newbyteorder")("=")));
    return b::prepare_aligned_c_array(a, true, "unable to prepare contiguous image");
}

void warn(PyObject* category, const std::string& message) {
    if (PyErr_WarnEx(category, message.c_str(), 1) < 0)
        throw nb::python_error();
}

Py_ssize_t integer(nb::handle h) {
    auto n = PyNumber_AsSsize_t(h.ptr(), PyExc_OverflowError);
    if (n == -1 && PyErr_Occurred())
        throw nb::python_error();
    return n;
}

bool truth(nb::handle obj) {
    int value = PyObject_IsTrue(obj.ptr());
    if (value < 0)
        throw nb::python_error();
    return value != 0;
}

b::array output_buffer(nb::handle out, const Shape& shape) {
    if (!PyArray_Check(out.ptr()))
        throw nb::type_error("out must be a numpy.ndarray");
    auto a = checked(out);
    if (!a.writeable())
        throw nb::value_error("output array is read-only");
    if (dimensions(a) != shape)
        throw nb::value_error("output shape mismatch");
    return a;
}

nb::object write_result(const b::array& result, nb::handle out) {
    if (out.is_none())
        return result;
    auto target = output_buffer(out, dimensions(result));
    if (PyArray_CopyInto(target.array_ptr(), result.array_ptr()) < 0)
        throw nb::python_error();
    return target;
}

Shape coordinates(Py_ssize_t i, const Shape& shape) {
    Shape pos(shape.size());
    for (size_t axis = shape.size(); axis-- > 0;) {
        pos[axis] = i % shape[axis];
        i /= shape[axis];
    }
    return pos;
}

b::array neighborhood(int rank, int connectivity) {
    auto mask = b::alloc_c_array<bool>(Shape(rank, 3));
    for (Py_ssize_t i = 0; i < mask.size(); ++i) {
        auto k = i;
        int distance = 0;
        for (int d = 0; d < rank; ++d, k /= 3)
            distance += k % 3 != 1;
        mask.mutable_data()[i] = distance <= connectivity;
    }
    return mask;
}

std::vector<Footprint> flat_plans(nb::handle footprint, int rank, bool binary) {
    if (footprint.is_none()) {
        Footprint cross;
        cross.offsets.assign((2 * rank + 1) * rank, 0);
        for (int d = 0; d < rank; ++d) {
            cross.offsets[d * rank + d] = -1;
            cross.offsets[(2 * rank - d) * rank + d] = 1;
        }
        cross.scipy_separable = rank == 1;
        return {std::move(cross)};
    }
    auto seq = nb::hasattr(footprint, "__array_interface__") ? nb::make_tuple(nb::make_tuple(footprint, 1))
                                                             : morphology_api::footprint_sequence(footprint);
    if (!seq.size())
        throw nb::value_error("empty footprint sequence");
    std::vector<Footprint> plans;
    for (auto item : seq) {
        auto& plan = plans.emplace_back();
        plan.iterations = integer(item[1]);
        auto fp = b::as_c_array<bool>(checked(item[0]));
        if (fp.ndim() != rank)
            throw nb::value_error("footprint and image must have the same rank");
        auto shape = dimensions(fp);
        plan.scipy_separable = std::all_of(shape.begin(), shape.end(), [](auto n) { return n % 2 != 0; });
        auto center = shape;
        for (auto& n : center)
            n = binary ? n / 2 : (n - 1) / 2;
        Shape pos(rank, 0);
        const auto* bits = reinterpret_cast<const std::uint8_t*>(fp.data());
        for (Py_ssize_t i = 0; i < fp.size(); ++i) {
            if (bits[i]) {
                for (int d = 0; d < rank; ++d)
                    plan.offsets.push_back(pos[d] - center[d]);
            } else {
                plan.scipy_separable = false;
            }
            for (int d = rank; d-- > 0;) {
                if (++pos[d] < shape[d])
                    break;
                pos[d] = 0;
            }
        }
        if (plan.offsets.empty() && !binary)
            throw nb::value_error("All-zero footprint is not supported.");
    }
    return plans;
}

constexpr const char* flat_names[] = {"erosion",        "dilation",      "opening",        "closing",
                                      "white_tophat",   "black_tophat",  "binary_erosion", "binary_dilation",
                                      "binary_opening", "binary_closing"};
constexpr const char* mode_names[] = {"reflect", "constant", "nearest", "mirror",
                                      "wrap",    "max",      "min",     "ignore"};

// A sparse floating stencil initializes from its first sample, so a NaN there
// propagates while subsequent unordered comparisons leave the accumulator alone.
void nan_stencil(const double* src, double* dst, Py_ssize_t count, const Shape& shape, const Footprint& fp,
                 bool erosion, bool mirror, Mode mode, double fill) {
    const auto rank = shape.size();
    if (mode == Mode::maximum || (mode == Mode::ignore && erosion))
        fill = INFINITY;
    if (mode == Mode::minimum || (mode == Mode::ignore && !erosion))
        fill = -INFINITY;
    if (int(mode) >= int(Mode::maximum))
        mode = Mode::constant;
    for (Py_ssize_t i = 0; i < count; ++i) {
        auto pos = coordinates(i, shape);
        double best = 0;
        const auto points = fp.offsets.size() / rank;
        for (size_t j = 0; j < points; ++j) {
            const auto k = mirror ? points - 1 - j : j;
            Py_ssize_t neighbor = 0;
            for (size_t d = 0; d < rank; ++d) {
                auto delta = fp.offsets[k * rank + d];
                auto x = slimcv::detail::map_border_index(pos[d] + (mirror ? -delta : delta), shape[d], mode);
                if (x < 0) {
                    neighbor = -1;
                    break;
                }
                neighbor = neighbor * shape[d] + x;
            }
            double v = neighbor < 0 ? fill : src[neighbor];
            if (!j || (erosion ? v < best : v > best))
                best = v;
        }
        dst[i] = best;
    }
}

// A separable min/max filter keeps a deque of candidates per scan line.
// Unordered samples can survive in that deque, unlike a sparse stencil.
void nan_line(const double* input, double* output, const Shape& shape, size_t axis, Py_ssize_t radius,
              bool erosion, Mode mode, double fill) {
    if (mode == Mode::maximum || (mode == Mode::ignore && erosion))
        fill = INFINITY;
    if (mode == Mode::minimum || (mode == Mode::ignore && !erosion))
        fill = -INFINITY;
    if (int(mode) >= int(Mode::maximum))
        mode = Mode::constant;
    const auto stride =
        std::accumulate(shape.begin() + axis + 1, shape.end(), Py_ssize_t{1}, std::multiplies<>());
    const auto outer =
        std::accumulate(shape.begin(), shape.begin() + axis, Py_ssize_t{1}, std::multiplies<>());
    const auto width = shape[axis], window = 2 * radius + 1;
    struct Candidate {
        double value;
        Py_ssize_t index;
    };
    const auto dominates = [&](double x, double y) { return erosion ? x <= y : x >= y; };
    for (Py_ssize_t block = 0; block < outer; ++block)
        for (Py_ssize_t k = 0; k < stride; ++k) {
            auto base = block * stride * width + k;
            std::deque<Candidate> queue;
            for (Py_ssize_t j = -radius; j < width + radius; ++j) {
                auto x = slimcv::detail::map_border_index(j, width, mode);
                double v = x < 0 ? fill : input[base + x * stride];
                if (!queue.empty() && queue.front().index == j - window)
                    queue.pop_front();
                if (!queue.empty() && dominates(v, queue.front().value))
                    queue.clear();
                while (!queue.empty() && dominates(v, queue.back().value))
                    queue.pop_back();
                queue.push_back({v, j});
                if (j >= radius)
                    output[base + (j - radius) * stride] = queue.front().value;
            }
        }
}

b::array nan_morphology(const b::array& source, const std::vector<Footprint>& plans, int op, Mode mode,
                        double cval) {
    auto data = b::as_c_array<double>(source);
    auto shape = dimensions(data);
    std::vector<double> a(data.data(), data.data() + data.size()), scratch(a.size());
    for (int phase = 0; phase < (op >= 2 ? 2 : 1); ++phase) {
        bool erode = (op % 2 == 0) != (phase != 0);
        for (size_t j = 0; j < plans.size(); ++j) {
            for (int64_t n = 0; n < std::max<int64_t>(j == 0, plans[j].iterations); ++n) {
                const auto& fp = plans[j];
                if (fp.scipy_separable) {
                    for (size_t d = 0; d < shape.size(); ++d) {
                        auto radius = fp.offsets[fp.offsets.size() - shape.size() + d];
                        if (radius > 0) {
                            nan_line(a.data(), scratch.data(), shape, d, radius, erode, mode, cval);
                            a.swap(scratch);
                        }
                    }
                } else {
                    nan_stencil(a.data(), scratch.data(), data.size(), shape, fp, erode, phase != 0, mode,
                                cval);
                    a.swap(scratch);
                }
            }
        }
    }
    auto result = b::alloc_c_array<double>(shape);
    for (Py_ssize_t i = 0; i < data.size(); ++i)
        result.mutable_data()[i] = op == 4 ? data.data()[i] - a[i] : op == 5 ? a[i] - data.data()[i] : a[i];
    return nb::cast<b::array>(result.attr("astype")(source.dtype(), "copy"_a = false));
}

nb::object flat(nb::handle fast, nb::handle subtract, int op, nb::handle image, nb::handle footprint,
                nb::handle out, const std::string& mode, double cval) {
    const bool binary = op >= 6;
    if (binary) {
        const std::string name = flat_names[op];
        std::string msg = "`" + name +
                          "` is deprecated since version 0.26 and will be removed in version 0.28. "
                          "Use `skimage.morphology." +
                          name.substr(7) + "` instead.";
        if (op == 6)
            msg += " Note the pixel shift by 1 for even-sized footprints (see docstring notes).";
        if (op == 7)
            msg += " Note the lack of mirroring for non-symmetric footprints (see docstring notes).";
        warn(PyExc_FutureWarning, msg);
    }
    const auto it = std::find(std::begin(mode_names) + (binary ? 5 : 0), std::end(mode_names), mode);
    if (it == std::end(mode_names))
        throw nb::value_error(("unsupported mode, got '" + mode + "'").c_str());
    auto border = static_cast<Mode>(it - std::begin(mode_names));
    auto input = contiguous(image);
    if (input.ndim() == 0)
        throw nb::value_error("morphology requires a non-scalar image");
    if (op < 2 && footprint.is_none() && out.is_none() && input.ndim() == 2 &&
        (border == Mode::reflect || border == Mode::nearest)) {
        auto value = fast(input, op == 0, int(border));
        if (!value.is_none())
            return value;
    }
    auto plans = flat_plans(footprint, int(input.ndim()), binary);
    auto shape = dimensions(input);
    auto result =
        b::empty_c_array(binary ? b::dtype::of<bool>() : input.dtype(), shape.data(), int(shape.size()));
    if (!out.is_none())
        output_buffer(out, shape);
    std::vector<size_t> sizes(shape.begin(), shape.end());
    auto in_type = b::pixel_type(input.dtype());
    auto out_type = b::pixel_type(result.dtype());
    b::revalidate_array(input, input.dtype(), shape.data(), shape.size(), true, true, false, true,
                        "morphology image changed during setup");
    slimcv::MorphologyInfo info;
    {
        b::optional_gil_release release(input.size() >= 4096);
        info = slimcv::morphology_into(input.data(), result.mutable_data(), in_type, out_type, sizes, plans,
                                       static_cast<Op>(op), border, cval);
    }
    if (info.unsupported_nan)
        result = nan_morphology(input, plans, op, border, cval);
    if (info.invalid_subtract || info.overflow_subtract) {
        // Repeat only the filter stage so the subtract ufunc can apply the
        // caller's floating-point policy to its actual operands.
        {
            b::optional_gil_release release(input.size() >= 4096);
            slimcv::morphology_into(input.data(), result.mutable_data(), in_type, out_type, sizes, plans,
                                    static_cast<Op>(op == 4 ? 2 : 3), border, cval);
        }
        result = nb::cast<b::array>(op == 4 ? subtract(input, result) : subtract(result, input));
    }
    return write_result(result, out);
}

std::vector<double> sampling(nb::handle spacing, int rank, bool scalar = true) {
    if (spacing.is_none())
        return std::vector<double>(rank, 1.);
    auto values = b::as_c_array<double>(checked(spacing));
    if (scalar && values.ndim() == 0)
        return std::vector<double>(rank, values.data()[0]);
    if (values.ndim() != 1 || values.size() != rank)
        throw nb::value_error("spacing must contain one factor per image axis");
    return {values.data(), values.data() + rank};
}

// Squared Euclidean distance as a sequence of 1D lower envelopes of parabolas.
// This general-rank path is also used when sampling is outside the SDK range.
b::array_t<double> euclidean_distance(const b::array& input, const std::vector<double>& spacing,
                                      bool invert) {
    const auto shape = dimensions(input);
    auto dist = b::alloc_c_array<double>(shape);
    auto* values = dist.mutable_data();
    const auto* mask = static_cast<const uint8_t*>(input.data());
    if (!input.size())
        return dist;
    nb::gil_scoped_release release;
    bool any_site = false;
    for (Py_ssize_t i = 0; i < input.size(); ++i) {
        const bool site = (mask[i] != 0) == invert;
        values[i] = site ? 0. : INFINITY;
        any_site |= site;
    }
    if (!any_site) {
        for (Py_ssize_t i = 0; i < input.size(); ++i) {
            auto point = coordinates(i, shape);
            ++point[0]; // The external feature of an EDT without a zero site.
            double squared = 0.;
            for (size_t d = 0; d < shape.size(); ++d)
                squared += std::pow(double(point[d]) * spacing[d], 2);
            values[i] = std::sqrt(squared);
        }
        return dist;
    }
    Py_ssize_t stride = 1;
    for (size_t d = shape.size(); d-- > 0;) {
        const auto length = shape[d], block = length * stride;
        const double scale = spacing[d] * spacing[d];
        std::vector<Py_ssize_t> sites(length);
        std::vector<double> costs(length), starts(length);
        for (Py_ssize_t base = 0; base < input.size(); base += block)
            for (Py_ssize_t k = 0; k < stride; ++k) {
                Py_ssize_t n = 0;
                for (Py_ssize_t q = 0; q < length; ++q) {
                    costs[q] = values[base + k + q * stride];
                    if (!std::isfinite(costs[q]))
                        continue;
                    double x = -INFINITY;
                    while (n) {
                        const auto p = sites[n - 1];
                        x = scale                 ? .5 * (q + p + (costs[q] - costs[p]) / (scale * (q - p)))
                            : costs[q] < costs[p] ? -INFINITY
                                                  : INFINITY;
                        if (x > starts[n - 1])
                            break;
                        --n;
                    }
                    starts[n] = n ? x : -INFINITY;
                    sites[n++] = q;
                }
                if (!n)
                    continue;
                Py_ssize_t site = 0;
                for (Py_ssize_t q = 0; q < length; ++q) {
                    while (site + 1 < n && starts[site + 1] < q)
                        ++site;
                    const auto p = sites[site];
                    const double delta = double(q - p) * spacing[d];
                    values[base + k + q * stride] = costs[p] + delta * delta;
                }
            }
        stride = block;
    }
    for (Py_ssize_t i = 0; i < input.size(); ++i)
        values[i] = std::sqrt(values[i]);
    return dist;
}

nb::object isotropic(nb::handle image, double radius, nb::handle out, nb::handle spacing, int op) {
    auto input = b::as_c_array<bool>(checked(image));
    auto factors = sampling(spacing, int(input.ndim()));
    auto shape = dimensions(input);
    std::vector<size_t> sizes(shape.begin(), shape.end());
    auto result = b::alloc_c_array<bool>(shape);
    if (shape.empty())
        throw nb::value_error("isotropic morphology requires a non-scalar image");
    if (shape.size() <= 3 && input.size() && input.size() <= 64 * 1024 * 1024 &&
        *std::max_element(shape.begin(), shape.end()) <= 65536 &&
        std::all_of(factors.begin(), factors.end(), [](double x) { return x >= 1. / 65536 && x <= 65536; })) {
        nb::gil_scoped_release release;
        slimcv::isotropic_morphology_into(reinterpret_cast<const uint8_t*>(input.data()), input.size(),
                                          sizes.size(), sizes.data(), factors.data(), radius,
                                          static_cast<slimcv::IsotropicOperation>(op),
                                          reinterpret_cast<uint8_t*>(result.mutable_data()), result.size());
    } else {
        for (int pass = 0; pass < (op >= 2 ? 2 : 1); ++pass) {
            bool erode = (op % 2 == 0) != (pass != 0);
            auto distances =
                euclidean_distance(pass == 0 ? static_cast<const b::array&>(input) : result, factors, !erode);
            for (Py_ssize_t i = 0; i < distances.size(); ++i)
                result.mutable_data()[i] =
                    erode ? distances.data()[i] > radius : distances.data()[i] <= radius;
        }
    }
    return write_result(result, out);
}

nb::object label(Modules api, nb::handle value, nb::handle background, bool return_num, nb::handle conn) {
    auto image = checked(value);
    const auto kind = image.dtype().kind();
    const bool binary = kind == 'b';
    const auto rank = int(image.ndim());
    if (rank == 0 || (!binary && rank > 3))
        throw nb::value_error("integer labeling supports dimensions 1 to 3");
    const auto connectivity = conn.is_none() ? rank : integer(conn);
    if (connectivity < 1 || connectivity > rank)
        throw nb::value_error("connectivity must be between 1 and image.ndim");
    const auto bg = background.is_none() ? 0
                    : binary             ? background.equal(nb::int_(1))
                             : nb::cast<std::intptr_t>(api.core.attr("components_background")(background));
    auto dt =
        binary && image.size() < INT32_MAX - 1 ? b::dtype::of<int32_t>() : b::dtype::of<std::intptr_t>();
    std::vector<std::pair<int, int>> swaps;
    if (!binary) {
        std::vector<int> ones, larger;
        for (int d = 0; d < rank; ++d) {
            if (image.shape(d) == 1)
                ones.push_back(d);
            if (image.shape(d) > 1)
                larger.push_back(d);
        }
        for (size_t i = 0; i < std::min(ones.size(), larger.size()); ++i) {
            int one = ones[ones.size() - 1 - i], large = larger[i];
            if (one < large)
                break;
            image = nb::cast<b::array>(image.attr("swapaxes")(one, large));
            swaps.emplace_back(one, large);
        }
    }
    auto result = api.core.attr("components_label_dense")(image, bg, connectivity, dt);
    if (result.is_none()) {
        nb::object keys;
        if (binary)
            keys = api.core.attr("components_prepare_bool")(image);
        else if (kind == 'i' || kind == 'u' || (kind == 'f' && image.itemsize() <= 8))
            keys = api.core.attr("components_prepare_index")(image)[0];
        else
            keys = api.np.attr("ascontiguousarray")(image, b::dtype::of<std::intptr_t>());
        result = api.core.attr("components_label")(keys, bg, connectivity, binary, dt);
    }
    nb::object labels = result[0];
    for (auto it = swaps.rbegin(); it != swaps.rend(); ++it)
        labels = labels.attr("swapaxes")(it->first, it->second);
    return return_num ? nb::make_tuple(labels, result[1]) : labels;
}

nb::object small_components(Modules api, bool holes, nb::handle source, nb::handle old, int connectivity,
                            nb::handle max_size, nb::handle out, nb::handle unset) {
    if (!old.is(unset)) {
        const std::string key = holes ? "area_threshold" : "min_size";
        warn(PyExc_FutureWarning, "Parameter `" + key + "` is deprecated. Use `max_size` instead.");
        if (!max_size.is(unset))
            throw nb::value_error("both deprecated size and max_size were supplied");
    }
    const double threshold = !old.is(unset)        ? nb::cast<double>(old)
                             : !max_size.is(unset) ? nb::cast<double>(max_size)
                                                   : 64.;
    auto image = checked(source);
    const char kind = image.dtype().kind();
    if (kind != 'b' && kind != 'u' && kind != 'i')
        throw nb::type_error("Only bool or integer image types are supported.");
    if (holes && kind != 'b')
        warn(PyExc_UserWarning,
             "Any labeled images will be returned as a boolean array. Did you mean to use a boolean array?");
    const char* single_label =
        "Only one label was provided to `remove_small_objects`. Did you mean to use a boolean array?";
    if (!holes && out.is_none() && threshold >= 0 && threshold < 0x1p63 &&
        std::trunc(threshold) == threshold) {
        auto fast =
            api.core.attr("components_remove_small_objects_fast")(image, int64_t(threshold), connectivity);
        if (!fast.is_none()) {
            if (truth(fast[1]))
                warn(PyExc_UserWarning, single_label);
            return fast[0];
        }
    }
    auto result = out.is_none() ? nb::cast<b::array>(api.np.attr("empty_like")(
                                      image, "dtype"_a = holes ? b::dtype::of<bool>() : image.dtype()))
                                : output_buffer(out, dimensions(image));
    if (holes && result.dtype().kind() != 'b')
        throw nb::type_error("out dtype must be bool");
    if (holes)
        api.np.attr("logical_not")(image, result);
    else
        write_result(image, result);
    if (threshold != 0) {
        nb::object labels;
        if (result.dtype().kind() == 'b' && result.ndim()) {
            auto keys = api.core.attr("consumer_bool_keys")(holes ? result : image);
            labels = api.core.attr("components_label")(keys, 0,
                                                       std::clamp<int>(connectivity, 1, int(result.ndim())),
                                                       true, b::dtype::of<std::intptr_t>())[0];
        } else {
            labels = api.core.attr("consumer_indices")(result);
        }
        auto counts = api.core.attr("consumer_count")(labels);
        if (result.dtype().kind() != 'b' && !truth(counts.attr("empty")) &&
            nb::cast<uint64_t>(counts.attr("maximum")) == 1)
            warn(PyExc_UserWarning, single_label);
        api.core.attr("consumer_filter")(labels, counts, threshold, result);
    }
    if (holes)
        api.np.attr("logical_not")(result, result);
    return result;
}

nb::object flood(Modules api, nb::handle value, nb::handle seed, nb::handle footprint, nb::handle conn,
                 nb::handle tolerance) {
    auto image = checked(value);
    const int rank = int(image.ndim());
    const auto shape = dimensions(image);
    if (!image.size())
        return b::alloc_c_array<bool>(shape);
    if (rank == 0)
        throw nb::value_error("flood requires a non-scalar image");
    nb::tuple point = PyIndex_Check(seed.ptr())
                          ? nb::make_tuple(seed)
                          : b::snapshot_sequence_tuple(seed, "expected one seed coordinate per dimension");
    if (point.size() != size_t(rank))
        throw nb::value_error("seed_point rank mismatch");
    Shape normalized(rank);
    for (int d = 0; d < rank; ++d) {
        auto x = integer(point[d]);
        if (x < -shape[d] || x >= shape[d])
            throw nb::index_error("seed_point is outside the image");
        normalized[d] = x < 0 ? x + shape[d] : x;
    }
    auto fp = footprint.is_none()
                  ? neighborhood(rank, conn.is_none() ? rank : std::max<Py_ssize_t>(1, integer(conn)))
                  : b::as_c_array<bool>(checked(footprint));
    if (fp.ndim() != rank)
        throw nb::value_error("number of dimensions in image and footprint do not match");
    for (auto n : dimensions(fp))
        if (n % 2 != 1)
            throw nb::value_error("footprint size must be odd along all dimensions");
    nb::object low = nb::none(), high = nb::none();
    if (!tolerance.is_none()) {
        auto center = image[point].attr("item")();
        auto tol = nb::steal<nb::object>(PyNumber_Absolute(tolerance.ptr()));
        if (!tol)
            throw nb::python_error();
        auto kind = image.dtype().kind();
        nb::object lo = nb::int_(0), hi = nb::int_(1);
        if (kind != 'b') {
            auto info = api.np.attr(kind == 'f' ? "finfo" : "iinfo")(image.dtype());
            lo = info.attr("min");
            hi = info.attr("max");
        }
        low = center - tol;
        high = center + tol;
        if (!(low > lo))
            low = lo;
        if (!(high < hi))
            high = hi;
        low = api.np.attr("asarray")(low).attr("astype")(image.dtype()).attr("item")();
        high = api.np.attr("asarray")(high).attr("astype")(image.dtype()).attr("item")();
    }
    const bool fortran = (image.flags() & NPY_ARRAY_F_CONTIGUOUS) != 0;
    auto bytes = fp.attr("view")(b::dtype::of<uint8_t>());
    auto padded = nb::cast<b::array>(
        api.core.attr("flood_mask")(image, normalized, bytes, fortran, !tolerance.is_none(), low, high));
    nb::list inside;
    for (int d = 0; d < rank; ++d) {
        auto start = (padded.shape(d) - shape[d]) / 2;
        inside.append(nb::slice(start, start + shape[d]));
    }
    return padded[nb::tuple(inside)].attr("view")(b::dtype::of<bool>());
}

nb::object reconstruct(Modules api, nb::handle seed_value, nb::handle mask_value, const std::string& method,
                       nb::handle footprint, nb::handle offset) {
    auto seed = checked(seed_value), mask = checked(mask_value);
    if (!b::shapes_equal(seed, mask))
        throw nb::value_error("seed and mask must have the same shape");
    if (method != "erosion" && method != "dilation")
        throw nb::value_error("method must be 'erosion' or 'dilation'");
    const bool erode = method == "erosion";
    if (!seed.size())
        throw nb::value_error("reconstruction requires a nonempty image");
    if (!truth(api.core.attr("reconstruction_ordered")(seed, mask, int(erode))))
        throw nb::value_error(("Intensity of seed image must be " + std::string(erode ? "greater" : "less") +
                               " than that of the mask image for reconstruction by " + method + ".")
                                  .c_str());
    auto fp = footprint.is_none() ? neighborhood(int(seed.ndim()), int(seed.ndim()))
                                  : b::copy_array<b::array>(b::as_c_array<bool>(checked(footprint)));
    if (fp.ndim() != seed.ndim())
        throw nb::value_error("footprint and image ranks must match");
    auto origins = b::alloc_c_array<size_t>({fp.ndim()});
    auto offsets = offset.is_none() ? Shape{} : nb::cast<Shape>(offset);
    if (!offset.is_none() && offsets.size() != size_t(fp.ndim()))
        throw nb::value_error("offset rank mismatch");
    nb::list center, slices;
    Shape padded;
    for (int d = 0; d < fp.ndim(); ++d) {
        if (offset.is_none() && fp.shape(d) % 2 != 1)
            throw nb::value_error("Footprint dimensions must all be odd");
        auto start = offset.is_none() ? fp.shape(d) / 2 : offsets[d];
        if (start < 0 || start >= fp.shape(d))
            throw nb::value_error("Offset must be included inside footprint");
        if (seed.shape(d) > PY_SSIZE_T_MAX - fp.shape(d))
            throw nb::value_error("padded image shape overflow");
        center.append(start);
        origins.mutable_data()[d] = start;
        slices.append(nb::slice(start, start + seed.shape(d)));
        padded.push_back(seed.shape(d) + fp.shape(d) - 1);
    }
    fp[nb::tuple(center)] = false;
    nb::object zero = nb::none();
    if (truth(api.core.attr("reconstruction_negative_zero")(seed, mask))) {
        // rank_order chooses the first equal zero in NumPy's default argsort,
        // including both padded images. Its sign survives the queue flood.
        Shape pair_shape = padded;
        pair_shape.insert(pair_shape.begin(), 2);
        auto dt = mask.dtype().kind() == 'f' && mask.itemsize() <= 4 ? b::dtype::of<float>()
                                                                     : b::dtype::of<double>();
        auto both = api.np.attr("full")(pair_shape, seed.attr(erode ? "max" : "min")(), dt);
        both[0][nb::tuple(slices)] = seed;
        both[1][nb::tuple(slices)] = mask;
        nb::object flat = both.attr("ravel")();
        if (erode)
            flat = -flat;
        auto sorted = flat[flat.attr("argsort")()];
        nb::object first = api.np.attr("flatnonzero")(api.np.attr("equal")(sorted, 0))[0];
        auto representative = nb::borrow<nb::object>(sorted[first]);
        zero = api.np.attr("signbit")(erode ? -representative : representative);
    }
    auto result = api.core.attr("reconstruction_run")(seed, mask, fp, origins, int(erode), zero);
    return result[0][nb::tuple(slices)];
}

nb::object h_extrema(Modules api, nb::handle value, nb::handle height, nb::handle fp, bool minima) {
    auto image = checked(value);
    auto h = nb::borrow<nb::object>(height);
    auto span = api.np.attr("ptp")(image);
    if (h > span)
        return api.np.attr("zeros")(dimensions(image), b::dtype::of<uint8_t>());
    if (h.equal(nb::int_(0)))
        throw nb::value_error(minima ? "h = 0 is ambiguous, use local_minima() instead?"
                                     : "h = 0 is ambiguous, use local_maxima() instead?");
    auto kind = image.dtype().kind();
    const bool integral = kind == 'i' || kind == 'u';
    if (integral && (PyFloat_Check(h.ptr()) || PyArray_IsScalar(h.ptr(), Floating))) {
        if (std::trunc(nb::cast<double>(h)) != nb::cast<double>(h)) {
            warn(PyExc_UserWarning, "possible precision loss converting image to floating point. "
                                    "To silence this warning, ensure image and h have same data type.");
            image = b::as_c_array<double>(image);
        } else
            h = image.dtype().attr("type")(h);
    }
    nb::object shifted;
    if (image.dtype().kind() == 'f') {
        auto coefficient = nb::int_(2) * api.np.attr("finfo")(image.dtype()).attr("resolution");
        auto resolution = coefficient * api.np.attr("abs")(image);
        shifted = minima ? (image + h) + resolution : (image - h) - resolution;
    } else if (integral && PyLong_CheckExact(h.ptr()) && h >= nb::int_(0)) {
        shifted = api.core.attr("h_extrema_integer_seed")(image, h, int(minima))[0];
    } else if (integral && PyIndex_Check(h.ptr())) {
        // NumPy integer scalars can promote a mixed signed/unsigned expression.
        auto info = api.np.attr("iinfo")(image.dtype());
        nb::object limit = info.attr(minima ? "max" : "min");
        shifted = minima ? image + h : image - h;
        nb::object edge = minima ? limit - h : h + limit;
        nb::object outside = api.np.attr(minima ? "greater" : "less")(image, edge);
        shifted[outside] = limit;
    } else {
        throw nb::value_error("integer h-extrema require a nonnegative height");
    }
    auto recon = reconstruct(api, shifted, image, minima ? "erosion" : "dilation", fp, nb::none());
    if (integral && PyLong_CheckExact(height.ptr())) {
        return api.core.attr("h_extrema_integer_mask")(image, recon, nb::cast<double>(h), int(minima))[0];
    }
    auto residue = minima ? recon - image : image - recon;
    return api.np.attr("greater_equal")(residue, h).attr("astype")(b::dtype::of<uint8_t>());
}

struct Neighbor {
    Shape delta;
    Py_ssize_t step;
    Py_ssize_t distance;
};

std::vector<Neighbor> neighbors(const Shape& shape, const b::array& fp) {
    if (size_t(fp.ndim()) != shape.size())
        throw nb::value_error("footprint and image ranks must match");
    auto widths = dimensions(fp);
    for (auto w : widths)
        if (w != 3)
            throw nb::value_error("each footprint dimension must have length 3");
    std::vector<Neighbor> result;
    auto bits = reinterpret_cast<const uint8_t*>(fp.data());
    for (Py_ssize_t i = 0; i < fp.size(); ++i) {
        if (!bits[i])
            continue;
        auto offset = coordinates(i, widths);
        Py_ssize_t step = 0, distance = 0;
        for (size_t d = 0; d < shape.size(); ++d) {
            offset[d] -= 1;
            step = step * shape[d] + offset[d];
            distance += std::abs(offset[d]);
        }
        result.push_back({std::move(offset), step, distance});
    }
    std::stable_sort(result.begin(), result.end(),
                     [](const auto& a, const auto& b) { return a.distance < b.distance; });
    if (!result.empty())
        result.erase(result.begin()); // center is the nearest active offset
    return result;
}

bool inside_neighbor(const Shape& pos, const Shape& shape, const Shape& delta) {
    for (size_t d = 0; d < shape.size(); ++d)
        if (pos[d] + delta[d] < 0 || pos[d] + delta[d] >= shape[d])
            return false;
    return true;
}

nb::object local_extrema(Modules api, nb::handle value, nb::handle footprint, nb::handle conn, bool indices,
                         bool borders, bool minima) {
    auto image = contiguous(value);
    const auto rank = int(image.ndim());
    const auto shape = dimensions(image);
    auto mask = b::alloc_c_array<bool>(shape);
    std::fill_n(mask.mutable_data(), mask.size(), false);
    if (!image.size() ||
        (!borders && std::any_of(shape.begin(), shape.end(), [](auto n) { return n < 3; }))) {
        if (image.size())
            warn(PyExc_UserWarning,
                 "maxima can't exist for an image with any dimension smaller 3 if borders aren't allowed");
        return indices ? mask.attr("nonzero")() : nb::borrow<nb::object>(mask);
    }
    const auto kind = image.dtype().kind();
    if (kind == 'f' && image.itemsize() == 2)
        throw nb::type_error("dtype of `image` is float16 which is not supported, try upcasting to float32");
    if (kind != 'b' && kind != 'i' && kind != 'u' && kind != 'f')
        throw nb::type_error("local extrema require a real-valued image");
    const auto connectivity =
        conn.is_none() ? rank : std::min<Py_ssize_t>(rank, std::max<Py_ssize_t>(1, integer(conn)));
    auto fp =
        footprint.is_none() ? neighborhood(rank, int(connectivity)) : b::as_c_array<bool>(checked(footprint));
    if (image.size() && rank == 2 && shape[0] >= 3 && shape[1] >= 3 && footprint.is_none() &&
        (kind == 'u' || kind == 'i')) {
        auto flags = api.core.attr("local_extrema_integer_mask")(
            image, minima, std::min<Py_ssize_t>(connectivity, 2), borders);
        if (borders) {
            auto crop = nb::slice(1, -1, 1);
            flags = flags[nb::make_tuple(crop, crop)];
        }
        auto result = flags.attr("view")(b::dtype::of<bool>());
        return indices ? result.attr("nonzero")() : result;
    }
    if (image.size() && rank) {
        auto offsets = neighbors(shape, fp);
        // Stable ranks retain exact integer order (including uint64 above 2^53).
        auto unique = api.np.attr("unique")(image, "return_inverse"_a = true);
        auto ranks = b::as_c_array<Py_ssize_t>(unique[1]);
        auto levels = b::as_array(unique[0]);
        const auto missing = kind == 'f' && std::isnan(nb::cast<double>(levels.attr("item")(-1)))
                                 ? levels.size() - 1
                                 : Py_ssize_t(-1);
        std::vector<uint8_t> candidates;
        if (missing >= 0) {
            Shape left(rank, 0), right(rank, 0);
            left.back() = -1;
            right.back() = 1;
            auto active = [&](const Shape& direction) {
                return std::any_of(offsets.begin(), offsets.end(),
                                   [&](const auto& n) { return n.delta == direction; });
            };
            if (active(left) && active(right)) {
                // With a NaN in the image the padding is also NaN. A horizontal
                // run must beat both actual neighbors to seed a candidate plateau.
                candidates.resize(image.size());
                const auto width = shape.back();
                for (Py_ssize_t row = 0; row < image.size(); row += width) {
                    for (Py_ssize_t start = row, stop; start < row + width; start = stop) {
                        const auto level = ranks.data()[start];
                        stop = start + 1;
                        while (stop < row + width && ranks.data()[stop] == level)
                            ++stop;
                        if (level == missing || start == row || stop == row + width)
                            continue;
                        const auto a = ranks.data()[start - 1], b = ranks.data()[stop];
                        if (a != missing && b != missing &&
                            (minima ? level < a && level < b : level > a && level > b))
                            candidates[start] = 1;
                    }
                }
            }
        }
        std::vector<uint8_t> visited(image.size());
        std::vector<Py_ssize_t> plateau;
        for (Py_ssize_t i = 0; i < image.size(); ++i) {
            if (visited[i])
                continue;
            plateau.assign(1, i);
            visited[i] = 1;
            bool higher = false, lower = false, edge = false, candidate = candidates.empty();
            for (size_t j = 0; j < plateau.size(); ++j) {
                auto p = plateau[j];
                auto pos = coordinates(p, shape);
                if (!candidates.empty())
                    candidate |= candidates[p] != 0;
                for (int d = 0; d < rank; ++d)
                    edge |= pos[d] == 0 || pos[d] + 1 == shape[d];
                for (const auto& n : offsets) {
                    if (!inside_neighbor(pos, shape, n.delta))
                        continue;
                    auto q = p + n.step;
                    if (ranks.data()[i] == missing || ranks.data()[q] == missing)
                        continue;
                    higher |= ranks.data()[q] > ranks.data()[i];
                    lower |= ranks.data()[q] < ranks.data()[i];
                    if (!visited[q] && ranks.data()[q] == ranks.data()[i]) {
                        visited[q] = 1;
                        plateau.push_back(q);
                    }
                }
            }
            if ((borders || !edge) && candidate &&
                (minima ? (missing >= 0 || higher) && !lower : (missing >= 0 || lower) && !higher))
                for (auto p : plateau)
                    mask.mutable_data()[p] = true;
        }
    }
    return indices ? mask.attr("nonzero")() : nb::borrow<nb::object>(mask);
}

nb::object tree_operation(Modules api, int operation, nb::handle value, double threshold, nb::handle conn,
                          nb::handle parent_value, nb::handle traverser_value) {
    auto image = contiguous(value);
    auto shape = dimensions(image);
    const auto rank = int(shape.size());
    if (!rank || !image.size())
        throw nb::value_error("max-tree requires a nonempty image");
    const auto dtype = image.dtype();
    if (dtype.kind() != 'i' && dtype.kind() != 'u' && dtype.kind() != 'b' && dtype.kind() != 'f')
        throw nb::type_error("max-tree requires a real image");
    const bool provided = !parent_value.is_none() && !traverser_value.is_none();
    const bool binary = dtype.kind() == 'b';
    if (binary)
        image = nb::cast<b::array>(image.attr("view")(b::dtype::of<uint8_t>()));
    if (!image.writeable())
        image = b::copy_array(image);
    const bool scalar_conn = conn.is_none() || PyIndex_Check(conn.ptr());
    auto connectivity =
        provided || conn.is_none() || !scalar_conn ? 1 : std::clamp<Py_ssize_t>(integer(conn), 1, rank);
    b::array parent, order;
    if (provided) {
        auto p = checked(parent_value), s = checked(traverser_value);
        if (p.size() != image.size() || s.size() != image.size() || s.ndim() != 1)
            throw nb::value_error("parent and tree_traverser must contain one index per pixel");
        if (p.dtype().kind() != 'i' || s.dtype().kind() != 'i')
            throw nb::type_error("tree indices must be integers");
        parent = b::copy_array<b::array>(b::as_c_array<int64_t>(p));
        order = b::copy_array<b::array>(b::as_c_array<int64_t>(s));
    } else {
        parent = b::alloc_c_array<int64_t>(shape);
        order = b::alloc_c_array<int64_t>({image.size()});
    }
    const auto out_dt = operation == 1 ? b::dtype::of<uint64_t>() : image.dtype();
    auto output = b::empty_c_array(out_dt, shape.data(), rank);
    const bool closing = operation == 3 || operation == 5;
    if ((rank == 2 || rank == 3) && (provided || scalar_conn) && (!binary || !closing) &&
        image.dtype().char_() != 'e' && *std::min_element(shape.begin(), shape.end()) >= 3) {
        try {
            api.core.attr("max_tree_run")(image, operation ? nb::borrow<nb::object>(output) : nb::none(),
                                          parent, order, operation, connectivity, threshold, provided);
            if (!operation)
                return nb::make_tuple(parent, order);
            return binary && operation != 1 ? output.attr("view")(dtype) : nb::borrow<nb::object>(output);
        } catch (nb::python_error& error) {
            if (!error.matches(PyExc_NotImplementedError))
                throw;
            if (provided)
                throw nb::value_error(error.what());
        }
    }
    const auto invert = [&](const b::array& a) {
        if (binary)
            return nb::cast<b::array>(api.np.attr("bitwise_xor")(a, 1));
        if (dtype.kind() == 'f')
            return nb::cast<b::array>(api.np.attr("subtract")(1, a));
        return nb::cast<b::array>(api.np.attr("invert")(a));
    };
    auto work = closing ? invert(image) : image;
    auto flat = work.attr("ravel")();
    // Compare stable intensity ranks to retain exact wide integer ordering.
    auto unique = api.np.attr("unique")(flat, "return_inverse"_a = true);
    auto levels = b::as_c_array<int64_t>(unique[1]);
    auto* p = static_cast<int64_t*>(parent.mutable_data());
    const auto size = image.size();
    if (!provided) {
        order = b::as_c_array<int64_t>(flat.attr("argsort")("kind"_a = "stable"));
        const auto* s = static_cast<const int64_t*>(order.data());
        auto fp = scalar_conn ? neighborhood(rank, int(connectivity)) : b::as_c_array<bool>(checked(conn));
        auto offsets = neighbors(shape, fp);
        std::vector<int64_t> roots(size, -1);
        std::fill_n(p, size, -1);
        for (auto i = size; i-- > 0;) {
            auto k = s[i];
            p[k] = roots[k] = k;
            auto pos = coordinates(k, shape);
            for (auto& n : offsets) {
                if (!inside_neighbor(pos, shape, n.delta))
                    continue;
                auto q = k + n.step;
                if (roots[q] < 0)
                    continue;
                while (q != roots[q]) {
                    roots[q] = roots[roots[q]];
                    q = roots[q];
                }
                if (q != k)
                    p[q] = roots[q] = k;
            }
        }
        for (Py_ssize_t i = 0; i < size; ++i) {
            const auto k = s[i], q = p[k];
            if (levels.data()[q] == levels.data()[p[q]])
                p[k] = p[q];
        }
    }
    if (!operation)
        return nb::make_tuple(parent, order);
    const auto* s = static_cast<const int64_t*>(order.data());
    if (provided) {
        std::vector<bool> seen(size);
        for (Py_ssize_t i = 0; i < size; ++i) {
            auto k = s[i];
            if (k < 0 || k >= size || seen[k] || p[k] < 0 || p[k] >= size ||
                (i == 0 ? p[k] != k : !seen[p[k]]))
                throw nb::value_error("invalid parent or tree_traverser");
            seen[k] = true;
        }
    }
    const auto root = s[0];
    if (operation == 1) {
        auto* labels = static_cast<uint64_t*>(output.mutable_data());
        std::fill_n(labels, size, uint64_t{1});
        uint64_t next = 1;
        for (auto i = size; i-- > 1;) {
            auto k = s[i], q = p[k];
            if (levels.data()[k] != levels.data()[q]) {
                labels[q] = 0;
                if (labels[k])
                    labels[k] = next++;
            }
        }
        for (auto i = size; i-- > 1;) {
            auto k = s[i];
            if (levels.data()[k] == levels.data()[p[k]])
                labels[k] = labels[p[k]];
        }
        return output;
    }
    std::vector<double> attr(size, 1);
    if (operation >= 4) {
        std::vector<Shape> low(size), high(size);
        for (Py_ssize_t i = 0; i < size; ++i)
            low[i] = high[i] = coordinates(i, shape);
        for (auto i = size; i-- > 1;) {
            auto k = s[i], q = p[k];
            for (int d = 0; d < rank; ++d) {
                low[q][d] = std::min(low[q][d], low[k][d]);
                high[q][d] = std::max(high[q][d], high[k][d]);
                attr[q] = std::max(attr[q], double(high[q][d] - low[q][d] + 1));
            }
        }
    } else {
        for (auto i = size; i-- > 1;)
            attr[p[s[i]]] += attr[s[i]];
    }
    const auto bytes = work.itemsize();
    auto* dest = static_cast<char*>(output.mutable_data());
    std::memcpy(dest, work.data(), work.nbytes());
    if (attr[root] < threshold)
        std::memset(dest + root * bytes, 0, bytes);
    for (Py_ssize_t i = 1; i < size; ++i) {
        auto k = s[i], q = p[k];
        if (attr[k] < threshold || levels.data()[k] == levels.data()[q])
            std::memcpy(dest + k * bytes, dest + q * bytes, bytes);
    }
    if (closing)
        output = invert(output);
    return binary ? output.attr("view")(dtype) : nb::borrow<nb::object>(output);
}

nb::object object_distance(Modules api, nb::handle value, double radius, nb::handle priority, double norm,
                           nb::handle spacing, nb::handle out) {
    auto image = checked(value);
    if (!(radius >= 0))
        throw nb::value_error("min_distance must be nonnegative");
    if (!(norm >= 1))
        throw nb::value_error("p_norm must be at least 1");
    if (image.dtype().kind() != 'i' && image.dtype().kind() != 'u')
        throw nb::value_error("label_image must be of integer dtype");
    auto shape = dimensions(image);
    auto factors = sampling(spacing, int(shape.size()), false);
    for (auto factor : factors)
        if (!(factor > 0 && std::isfinite(factor)))
            throw nb::value_error("spacing must be positive and finite");
    auto target = out.is_none() ? b::copy_array(image) : output_buffer(out, shape);
    if (target.dtype().kind() != 'i' && target.dtype().kind() != 'u')
        throw nb::type_error("out must have integer dtype");
    if (!b::is_native_byteorder(target) && target.size() &&
        !truth(api.np.attr("all")(api.np.attr("equal")(image, image.attr("item")(0)))))
        throw nb::value_error("non-native byte order is not supported for the output label image");
    auto prepared = contiguous(image);
    if (!out.is_none() && !target.dtype().equal(image.dtype()))
        prepared = contiguous(image.attr("astype")(target.dtype()));
    nb::object scores = nb::none();
    if (!priority.is_none())
        scores = checked(priority);
    auto result =
        api.core.attr("remove_objects_by_distance_integer")(prepared, radius, norm, factors, scores);
    if (!result.is_none())
        return write_result(nb::cast<b::array>(result), target);

    // General Minkowski spacing and sparse label IDs. Only compare sites of
    // different objects, retaining the larger ID on an equal priority.
    if (!prepared.size())
        return write_result(prepared, target);
    if (prepared.dtype().kind() == 'i' && truth(api.np.attr("any")(api.np.attr("less")(prepared, 0))))
        throw nb::value_error("Negative value labels are not supported");
    auto ids = b::as_c_array<uint64_t>(prepared);
    std::unordered_map<uint64_t, std::vector<Shape>> sites;
    for (Py_ssize_t i = 0; i < ids.size(); ++i)
        if (ids.data()[i])
            sites[ids.data()[i]].push_back(coordinates(i, shape));
    if (sites.size() < 2)
        return write_result(prepared, target);
    std::vector<uint64_t> sorted;
    for (const auto& entry : sites)
        sorted.push_back(entry.first);
    std::sort(sorted.begin(), sorted.end());
    if (scores.is_none()) {
        std::stable_sort(sorted.begin(), sorted.end(),
                         [&](auto a, auto b) { return sites.at(a).size() < sites.at(b).size(); });
    } else {
        auto v = b::as_array(scores);
        if (v.ndim() != 1 || sorted.back() >= uint64_t(v.size()))
            throw nb::value_error("priority must contain an entry for every label");
        auto ranks = b::as_c_array<Py_ssize_t>(scores[nb::cast(sorted)].attr("argsort")("kind"_a = "stable"));
        auto labels = sorted;
        for (size_t i = 0; i < sorted.size(); ++i)
            sorted[i] = labels[ranks.data()[i]];
    }
    const auto close = [&](const Shape& a, const Shape& b) {
        double sum = 0;
        for (size_t d = 0; d < shape.size(); ++d) {
            double delta = std::abs(a[d] * factors[d] - b[d] * factors[d]);
            if (std::isinf(norm))
                sum = std::max(sum, delta);
            else
                sum += std::pow(delta, norm);
        }
        return std::isinf(norm) ? sum <= radius : sum <= std::pow(radius, norm);
    };
    std::unordered_map<uint64_t, bool> removed;
    for (size_t i = sorted.size(); i-- > 0;) {
        auto id = sorted[i];
        if (removed[id])
            continue;
        for (size_t j = 0; j < i; ++j) {
            auto other = sorted[j];
            if (removed[other])
                continue;
            for (const auto& a : sites.at(id)) {
                if (std::any_of(sites.at(other).begin(), sites.at(other).end(),
                                [&](const auto& b) { return close(a, b); })) {
                    removed[other] = true;
                    break;
                }
            }
        }
    }
    auto filtered = b::copy_array(prepared);
    for (Py_ssize_t i = 0; i < ids.size(); ++i)
        if (removed[ids.data()[i]])
            std::memset(static_cast<char*>(filtered.mutable_data()) + i * filtered.itemsize(), 0,
                        filtered.itemsize());
    return write_result(filtered, target);
}

using Point = std::vector<double>;

Point difference(const Point& a, const Point& b) {
    Point result(a.size());
    for (size_t i = 0; i < a.size(); ++i)
        result[i] = a[i] - b[i];
    return result;
}

double dot(const Point& a, const Point& b) { return std::inner_product(a.begin(), a.end(), b.begin(), 0.); }

double determinant(std::vector<Point> a) {
    double product = 1.;
    for (size_t i = 0; i < a.size(); ++i) {
        auto pivot = i;
        for (size_t j = i + 1; j < a.size(); ++j)
            if (std::abs(a[j][i]) > std::abs(a[pivot][i]))
                pivot = j;
        if (a[pivot][i] == 0.)
            return 0.;
        if (pivot != i) {
            std::swap(a[pivot], a[i]);
            product = -product;
        }
        product *= a[i][i];
        for (size_t j = i + 1; j < a.size(); ++j) {
            auto ratio = a[j][i] / a[i][i];
            for (size_t k = i + 1; k < a.size(); ++k)
                a[j][k] -= ratio * a[i][k];
        }
    }
    return product;
}

struct Facet {
    std::vector<size_t> vertices;
    Point normal;
    double intercept;
    double distance(const Point& p) const { return dot(normal, p) - intercept; }
};

// Incremental convex hull. A visible facet disappears when a new point
// arrives. Its ridges shared with a surviving facet form the new boundary.
std::vector<Facet> hull_facets(const std::vector<Point>& points) {
    if (points.empty())
        return {};
    const auto rank = points.front().size();
    if (points.size() <= rank)
        return {};
    std::vector<size_t> simplex{0};
    std::vector<Point> basis;
    for (size_t k = 0; k < rank; ++k) {
        size_t chosen = 0;
        double best = 0;
        Point direction;
        for (size_t i = 1; i < points.size(); ++i) {
            auto residual = difference(points[i], points.front());
            for (const auto& b : basis) {
                auto projection = dot(residual, b);
                for (size_t d = 0; d < rank; ++d)
                    residual[d] -= projection * b[d];
            }
            auto length = dot(residual, residual);
            if (length > best) {
                best = length;
                chosen = i;
                direction = std::move(residual);
            }
        }
        if (best < 1e-20)
            return {};
        for (auto& x : direction)
            x /= std::sqrt(best);
        basis.push_back(std::move(direction));
        simplex.push_back(chosen);
    }
    Point interior(rank, 0.);
    for (auto i : simplex)
        for (size_t d = 0; d < rank; ++d)
            interior[d] += points[i][d] / simplex.size();
    std::vector<Facet> faces;
    const auto add_face = [&](std::vector<size_t> vertices) {
        std::sort(vertices.begin(), vertices.end());
        const auto& origin = points[vertices[0]];
        Point normal(rank);
        for (size_t d = 0; d < rank; ++d) {
            std::vector<Point> minor;
            for (size_t j = 1; j < rank; ++j) {
                auto edge = difference(points[vertices[j]], origin);
                edge.erase(edge.begin() + d);
                minor.push_back(std::move(edge));
            }
            normal[d] = (d % 2 ? -1. : 1.) * determinant(std::move(minor));
        }
        double length = std::sqrt(dot(normal, normal));
        if (!length)
            return;
        if (dot(normal, difference(interior, origin)) > 0)
            length = -length;
        for (auto& x : normal)
            x /= length;
        double intercept = dot(normal, origin);
        faces.push_back({std::move(vertices), std::move(normal), intercept});
    };
    for (size_t k = 0; k < simplex.size(); ++k) {
        auto vertices = simplex;
        vertices.erase(vertices.begin() + k);
        add_face(std::move(vertices));
    }
    for (size_t i = 0; i < points.size(); ++i) {
        std::set<std::vector<size_t>> horizon;
        std::erase_if(faces, [&](const Facet& face) {
            if (face.distance(points[i]) <= 1e-10)
                return false;
            for (size_t d = 0; d < rank; ++d) {
                auto ridge = face.vertices;
                ridge.erase(ridge.begin() + d);
                auto [it, added] = horizon.insert(std::move(ridge));
                if (!added)
                    horizon.erase(it);
            }
            return true;
        });
        for (auto ridge : horizon) {
            ridge.push_back(i);
            add_face(std::move(ridge));
        }
    }
    return faces;
}

nb::object convex_image(Modules api, const b::array& image, bool offset, double tolerance, bool borders) {
    if (image.ndim() < 2)
        throw nb::value_error("convex_hull_image requires at least two dimensions");
    if (image.ndim() == 2) {
        auto fast = api.core.attr("convex_hull_image_binary")(image, offset, borders);
        if (!fast.is_none())
            return fast;
    }
    auto shape = dimensions(image);
    auto output = b::alloc_c_array<bool>(shape);
    std::vector<Point> points;
    std::vector<Facet> facets;
    {
        nb::gil_scoped_release release;
        const auto* bytes = static_cast<const uint8_t*>(image.data());
        // The endpoints of runs along the last axis suffice in any dimension.
        for (Py_ssize_t i = 0; i < image.size(); ++i) {
            if (!bytes[i])
                continue;
            const auto x = i % shape.back();
            if (x && x + 1 < shape.back() && bytes[i - 1] && bytes[i + 1])
                continue;
            auto coords = coordinates(i, shape);
            auto& point = points.emplace_back(coords.size());
            std::transform(coords.begin(), coords.end(), point.begin(),
                           [](auto v) { return static_cast<double>(v); });
        }
        if (!offset || shape.size() > 2)
            facets = hull_facets(points);
        if (offset && (shape.size() == 2 || !facets.empty())) {
            std::set<size_t> vertices;
            if (shape.size() == 2) {
                for (size_t i = 0; i < points.size(); ++i)
                    vertices.insert(i);
            } else {
                for (const auto& face : facets)
                    vertices.insert(face.vertices.begin(), face.vertices.end());
            }
            std::vector<Point> expanded;
            for (auto i : vertices) {
                for (size_t d = 0; d < shape.size(); ++d)
                    for (auto shift : {-.5, .5}) {
                        auto site = points[i];
                        site[d] += shift;
                        expanded.push_back(std::move(site));
                    }
            }
            facets = hull_facets(expanded);
        }
        auto* dest = output.mutable_data();
        const double limit = shape.size() == 2 ? (borders ? 1e-10 : -1e-10) : tolerance;
        for (Py_ssize_t i = 0; i < output.size(); ++i) {
            auto pos = coordinates(i, shape);
            Point site(pos.size());
            std::transform(pos.begin(), pos.end(), site.begin(),
                           [](auto v) { return static_cast<double>(v); });
            dest[i] = !facets.empty() && std::all_of(facets.begin(), facets.end(), [&](const auto& face) {
                return face.distance(site) < limit;
            });
        }
    }
    if (facets.empty())
        warn(PyExc_UserWarning,
             points.empty() ? "Input image is entirely zero, no valid convex hull. Returning empty image"
                            : "The foreground is degenerate. Returning empty convex hull image");
    return output;
}

nb::object convex_objects(Modules api, nb::handle value, int conn) {
    auto image = b::as_c_array<bool>(checked(value));
    if (image.ndim() != 2)
        throw nb::value_error("Input must be a 2D image");
    if (conn != 1 && conn != 2)
        throw nb::value_error("connectivity must be either 1 or 2");
    if (!image.size())
        return b::copy_array(image);
    auto fast = api.core.attr("convex_hull_object_binary")(image, conn);
    if (!fast.is_none())
        return fast;
    auto parts = label(api, image, nb::none(), true, nb::int_(conn));
    auto labels = b::as_c_array<Py_ssize_t>(parts[0]);
    auto out = b::alloc_c_array<bool>(dimensions(image));
    std::fill_n(out.mutable_data(), out.size(), false);
    const auto rows = image.shape(0), cols = image.shape(1);
    struct Box {
        Py_ssize_t top, left, bottom, right;
    };
    std::vector<Box> boxes(integer(parts[1]) + 1, Box{rows, cols, 0, 0});
    for (Py_ssize_t i = 0; i < labels.size(); ++i) {
        auto id = labels.data()[i];
        if (!id)
            continue;
        auto& box = boxes[id];
        box.top = std::min(box.top, i / cols);
        box.bottom = std::max(box.bottom, i / cols + 1);
        box.left = std::min(box.left, i % cols);
        box.right = std::max(box.right, i % cols + 1);
    }
    for (size_t i = 1; i < boxes.size(); ++i) {
        auto [y, x, end_y, end_x] = boxes[i];
        auto roi = nb::make_tuple(nb::slice(y, end_y), nb::slice(x, end_x));
        auto component = b::as_c_array<bool>(api.np.attr("equal")(labels[roi], i));
        auto hull = convex_image(api, component, true, 1e-10, true);
        api.np.attr("logical_or")(out[roi], hull, out[roi]);
    }
    return out;
}

// Connectivity of the foreground after deleting the center of a 3x3x3
// neighborhood. With one z-plane this is also the 2D eight-connectivity test.
using Block = std::array<uint8_t, 27>;

bool simple_point(Block block) {
    block[13] = 0;
    auto first = std::find(block.begin(), block.end(), uint8_t{1});
    if (first == block.end())
        return true;
    std::array<int, 26> queue{};
    queue[0] = int(first - block.begin());
    *first = 0;
    size_t end = 1;
    for (size_t head = 0; head < end; ++head) {
        const int p = queue[head], z = p / 9, y = p / 3 % 3, x = p % 3;
        for (int k = std::max(0, z - 1); k <= std::min(2, z + 1); ++k)
            for (int j = std::max(0, y - 1); j <= std::min(2, y + 1); ++j)
                for (int i = std::max(0, x - 1); i <= std::min(2, x + 1); ++i) {
                    const int q = 9 * k + 3 * j + i;
                    if (block[q]) {
                        block[q] = 0;
                        queue[end++] = q;
                    }
                }
    }
    return std::none_of(block.begin(), block.end(), [](auto v) { return v != 0; });
}

// Euler change of removing one closed voxel. Count the faces, edges and
// vertices that disappear with it because no neighboring voxel shares them.
bool euler_invariant(const Block& b) {
    int change = -1;
    for (int d : {-9, 9, -3, 3, -1, 1})
        change += !b[13 + d];
    for (int a : {-1, 1})
        for (int c : {-1, 1}) {
            for (auto [u, v] : {std::pair{9 * a, 3 * c}, std::pair{9 * a, c}, std::pair{3 * a, c}})
                change -= !(b[13 + u] || b[13 + v] || b[13 + u + v]);
            for (int k : {-9, 9}) {
                const int j = 3 * a, i = c;
                change += !(b[13 + k] || b[13 + j] || b[13 + i] || b[13 + k + j] || b[13 + k + i] ||
                            b[13 + j + i] || b[13 + k + j + i]);
            }
        }
    return change == 0;
}

b::array skeletonize_lee(const b::array& image) {
    const auto shape = dimensions(image);
    const auto planes = image.ndim() == 3 ? shape[0] : 1;
    const auto rows = shape[shape.size() - 2], cols = shape.back();
    auto padded = b::alloc_c_array<uint8_t>({planes + 2, rows + 2, cols + 2});
    auto out = b::alloc_c_array<bool>(shape);
    auto* work = padded.mutable_data();
    const auto* input = static_cast<const uint8_t*>(image.data());
    const auto pitch = cols + 2, plane = (rows + 2) * pitch;
    const auto block_at = [&](Py_ssize_t p) {
        Block block;
        size_t n = 0;
        for (int z = -1; z <= 1; ++z)
            for (int y = -1; y <= 1; ++y)
                for (int x = -1; x <= 1; ++x)
                    block[n++] = work[p + z * plane + y * pitch + x];
        return block;
    };
    nb::gil_scoped_release release;
    std::fill_n(work, padded.size(), 0);
    for (Py_ssize_t z = 0; z < planes; ++z)
        for (Py_ssize_t y = 0; y < rows; ++y)
            for (Py_ssize_t x = 0; x < cols; ++x)
                work[(z + 1) * plane + (y + 1) * pitch + x + 1] = input[(z * rows + y) * cols + x] != 0;
    const Py_ssize_t directions[]{-pitch, pitch, 1, -1, plane, -plane};
    bool changed;
    std::vector<Py_ssize_t> candidates;
    do {
        changed = false;
        for (int d = 0; d < (planes == 1 ? 4 : 6); ++d) {
            candidates.clear();
            for (Py_ssize_t p = plane + pitch + 1; p < padded.size() - plane - pitch - 1; ++p) {
                if (!work[p] || work[p + directions[d]])
                    continue;
                auto block = block_at(p);
                if (std::count(block.begin(), block.end(), uint8_t{1}) != 2 && euler_invariant(block) &&
                    simple_point(block))
                    candidates.push_back(p);
            }
            for (auto p : candidates) {
                if (simple_point(block_at(p))) {
                    work[p] = 0;
                    changed = true;
                }
            }
        }
    } while (changed);
    for (Py_ssize_t z = 0; z < planes; ++z)
        for (Py_ssize_t y = 0; y < rows; ++y)
            std::copy_n(work + (z + 1) * plane + (y + 1) * pitch + 1, cols,
                        out.mutable_data() + (z * rows + y) * cols);
    return out;
}

// Pinned Zhang phase classes from the bounded SDK kernel in skeletonize.cpp,
// with bits NW,N,NE,E,SE,S,SW,W (scikit-image's BSD-3-Clause table).
constexpr std::array<uint8_t, 256> zhang_classes{
    0, 0, 0, 1, 0, 0, 1, 3, 0, 0, 3, 1, 1, 0, 1, 3, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 2, 0, 3, 0, 3, 3,
    0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 3, 0, 2, 2,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    2, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 3, 0, 2, 0,
    0, 0, 3, 1, 0, 0, 1, 3, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1,
    3, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    2, 3, 1, 3, 0, 0, 1, 3, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    2, 3, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 3, 3, 0, 1, 0, 0, 0, 0, 2, 2, 0, 0, 2, 0, 0, 0};

uint8_t guo_hall_phase(unsigned code) {
    // Rotate the clockwise Zhang code to Guo-Hall's counterclockwise E origin.
    const auto bit = [&](int k) { return (code >> ((11 - k) % 8)) & 1u; };
    unsigned transitions = 0, clockwise = 0, counterclockwise = 0;
    for (int k = 0; k < 8; k += 2) {
        transitions += !bit(k) && (bit(k + 1) || bit(k + 2));
        clockwise += bit(k + 1) || bit(k + 2);
        counterclockwise += bit(k + 1) || bit(k);
    }
    const auto pairs = std::min(clockwise, counterclockwise);
    if (transitions != 1 || (pairs != 2 && pairs != 3))
        return 0;
    const int first = !((bit(1) || bit(2) || !bit(7)) && bit(0));
    const int second = !((bit(5) || bit(6) || !bit(3)) && bit(4));
    return first | (second << 1);
}

unsigned planar_code(const uint8_t* p, Py_ssize_t pitch) {
    return p[-pitch - 1] | p[-pitch] << 1 | p[1 - pitch] << 2 | p[1] << 3 | p[pitch + 1] << 4 |
           p[pitch] << 5 | p[pitch - 1] << 6 | p[-1] << 7;
}

b::array planar_padded(const b::array& image) {
    auto rows = image.shape(0), cols = image.shape(1);
    auto pixels = b::alloc_c_array<uint8_t>({rows + 2, cols + 2});
    auto* p = pixels.mutable_data();
    const auto* source = static_cast<const uint8_t*>(image.data());
    std::fill_n(p, pixels.size(), 0);
    for (Py_ssize_t y = 0; y < rows; ++y)
        for (Py_ssize_t x = 0; x < cols; ++x)
            p[(y + 1) * (cols + 2) + x + 1] = source[y * cols + x] != 0;
    return pixels;
}

b::array unpad_planar(const b::array& padded) {
    auto rows = padded.shape(0) - 2, cols = padded.shape(1) - 2;
    auto out = b::alloc_c_array<bool>({rows, cols});
    const auto* p = static_cast<const uint8_t*>(padded.data());
    for (Py_ssize_t y = 0; y < rows; ++y)
        std::copy_n(p + (y + 1) * (cols + 2) + 1, cols, out.mutable_data() + y * cols);
    return out;
}

b::array planar_thin(const b::array& image, bool zhang, Py_ssize_t limit) {
    static const auto guo_hall = [] {
        std::array<uint8_t, 256> table{};
        for (unsigned i = 0; i < 256; ++i)
            table[i] = guo_hall_phase(i);
        return table;
    }();
    auto padded = planar_padded(image);
    const auto& table = zhang ? zhang_classes : guo_hall;
    auto* state = static_cast<uint8_t*>(padded.mutable_data());
    const auto pitch = padded.shape(1), size = padded.size();
    {
        nb::gil_scoped_release release;
        std::vector<Py_ssize_t> remove;
        for (Py_ssize_t iter = 0; !limit || iter < limit; ++iter) {
            bool changed = false;
            for (unsigned phase : {1u, 2u}) {
                remove.clear();
                for (Py_ssize_t i = pitch + 1; i < size - pitch - 1; ++i)
                    if (state[i] && (table[planar_code(state + i, pitch)] & phase))
                        remove.push_back(i);
                for (auto i : remove)
                    state[i] = 0;
                changed |= !remove.empty();
            }
            if (!changed)
                break;
        }
    }
    return unpad_planar(padded);
}

b::array medial_ordered(const b::array& fg, const b::array_t<double>& distance, nb::handle permutation) {
    const auto priorities = b::as_c_array<int64_t>(permutation);
    auto padded = planar_padded(fg);
    auto* p = static_cast<uint8_t*>(padded.mutable_data());
    const auto pitch = padded.shape(1);
    struct Site {
        double distance;
        int corner;
        int64_t priority;
        Py_ssize_t index;
    };
    static const auto keep = [] {
        std::array<bool, 256> table{};
        constexpr int positions[]{9, 10, 11, 14, 17, 16, 15, 12};
        for (unsigned code = 0; code < 256; ++code) {
            Block block{};
            for (int k = 0; k < 8; ++k)
                block[positions[k]] = (code >> k) & 1;
            table[code] = std::popcount(code) < 2 || !simple_point(block);
        }
        return table;
    }();
    {
        nb::gil_scoped_release release;
        std::vector<Site> sites;
        sites.reserve(priorities.size());
        for (Py_ssize_t i = 0; i < fg.size(); ++i) {
            auto index = (i / fg.shape(1) + 1) * pitch + i % fg.shape(1) + 1;
            if (p[index])
                sites.push_back({distance.data()[i], 8 - std::popcount(planar_code(p + index, pitch)),
                                 priorities.data()[sites.size()], index});
        }
        std::sort(sites.begin(), sites.end(), [](const auto& a, const auto& b) {
            return std::tie(a.distance, a.corner, a.priority) < std::tie(b.distance, b.corner, b.priority);
        });
        for (const auto& site : sites)
            p[site.index] = keep[planar_code(p + site.index, pitch)];
    }
    return unpad_planar(padded);
}
nb::object medial_axis(Modules api, nb::handle value, nb::handle mask, bool return_distance, nb::handle rng) {
    auto image = b::as_c_array<bool>(checked(value));
    if (image.ndim() != 2)
        throw nb::value_error("medial_axis requires a two-dimensional image");
    auto fg = b::copy_array<b::array>(image);
    if (!mask.is_none()) {
        auto selected = b::as_c_array<bool>(checked(mask));
        if (!b::shapes_equal(image, selected))
            throw nb::value_error("mask and image shapes must match");
        api.np.attr("logical_and")(image, selected, fg);
    }
    const size_t rows = image.shape(0), cols = image.shape(1), count = image.size();
    auto distance = euclidean_distance(fg, {1., 1.}, false);
    if (!count)
        return return_distance ? nb::make_tuple(fg, distance) : nb::borrow<nb::object>(fg);
    auto foreground = nb::cast<size_t>(api.np.attr("count_nonzero")(fg));
    auto perm = api.np.attr("random").attr("default_rng")(rng).attr("permutation")(foreground);
    nb::object skeleton = rows <= 192 && cols <= 192
                              ? api.core.attr("medial_axis_ordered")(fg, distance, perm)
                              : medial_ordered(fg, distance, perm);
    if (!mask.is_none()) {
        auto outside = api.np.attr("logical_not")(mask);
        skeleton[outside] = image[outside];
    }
    return return_distance ? nb::make_tuple(skeleton, distance) : skeleton;
}
} // namespace

void bind_api_morphology(nb::module_& m) {
    auto sub = m.def_submodule("morphology");
    sub.attr("__file__") = nb::none();
    Modules api{m, nb::module_::import_("numpy")};
    morphology_api::bind_footprints(sub, m, api.np);
    nb::object fast = m.attr("morphology_default_2d"), subtract = api.np.attr("subtract");
    for (int op = 0; op < 6; ++op)
        sub.def(
            flat_names[op],
            [fast, subtract, op](nb::handle a, nb::handle fp, nb::handle out, const std::string& mode,
                                 double cval) { return flat(fast, subtract, op, a, fp, out, mode, cval); },
            "image"_a, "footprint"_a = nb::none(), "out"_a = nb::none(), nb::kw_only(), "mode"_a = "reflect",
            "cval"_a = 0.);
    for (int op = 6; op < 10; ++op)
        sub.def(
            flat_names[op],
            [fast, subtract, op](nb::handle a, nb::handle fp, nb::handle out, const std::string& mode) {
                return flat(fast, subtract, op, a, fp, out, mode, 0.);
            },
            "image"_a, "footprint"_a = nb::none(), "out"_a = nb::none(), nb::kw_only(), "mode"_a = "ignore");
    const char* isotropic_names[]{"isotropic_erosion", "isotropic_dilation", "isotropic_opening",
                                  "isotropic_closing"};
    for (int op = 0; op < 4; ++op)
        sub.def(
            isotropic_names[op],
            [op](nb::handle a, double radius, nb::handle out, nb::handle spacing) {
                return isotropic(a, radius, out, spacing, op);
            },
            "image"_a, "radius"_a, "out"_a = nb::none(), "spacing"_a = nb::none());
    sub.def(
        "label",
        [api](nb::handle a, nb::handle bg, bool count, nb::handle conn) {
            return label(api, a, bg, count, conn);
        },
        "label_image"_a, "background"_a = nb::none(), "return_num"_a = false, "connectivity"_a = nb::none());
    // The Wave 2 measure module and the segmentation consumers still import the
    // retired private label module. Give them their own namespace: measure
    // rebinds its local label, which must never replace the native public API.
    PyObject* private_module = PyImport_AddModule("slimcv._components");
    if (!private_module)
        throw nb::python_error();
    auto legacy = nb::borrow<nb::module_>(private_module);
    legacy.attr("label") = sub.attr("label");
    legacy.attr("_core") = m;
    auto unset = nb::steal<nb::object>(PyObject_CallNoArgs(reinterpret_cast<PyObject*>(&PyBaseObject_Type)));
    for (bool holes : {false, true})
        sub.def(
            holes ? "remove_small_holes" : "remove_small_objects",
            [api, holes, unset](nb::handle a, nb::handle old, int conn, nb::handle size, nb::handle out) {
                return small_components(api, holes, a, old, conn, size, out, unset);
            },
            "ar"_a, nb::arg(holes ? "area_threshold" : "min_size").sig("<DEPRECATED>") = unset,
            "connectivity"_a = 1, nb::kw_only(), nb::arg("max_size").sig("64") = unset, "out"_a = nb::none());
    sub.def(
        "remove_objects_by_distance",
        [api](nb::handle a, double r, nb::handle priority, double norm, nb::handle spacing, nb::handle out) {
            return object_distance(api, a, r, priority, norm, spacing, out);
        },
        "label_image"_a, "min_distance"_a, nb::kw_only(), "priority"_a = nb::none(), "p_norm"_a = 2,
        "spacing"_a = nb::none(), "out"_a = nb::none());
    sub.def(
        "max_tree",
        [api](nb::handle a, nb::handle conn) {
            return tree_operation(api, 0, a, 0, conn, nb::none(), nb::none());
        },
        "image"_a, "connectivity"_a.none() = 1);
    sub.def(
        "max_tree_local_maxima",
        [api](nb::handle a, nb::handle conn, nb::handle p, nb::handle s) {
            return tree_operation(api, 1, a, 0, conn, p, s);
        },
        "image"_a, "connectivity"_a.none() = 1, "parent"_a = nb::none(), "tree_traverser"_a = nb::none());
    const char* filters[]{"area_opening", "area_closing", "diameter_opening", "diameter_closing"};
    for (int op = 2; op < 6; ++op)
        sub.def(
            filters[op - 2],
            [api, op](nb::handle a, double t, nb::handle conn, nb::handle p, nb::handle s) {
                return tree_operation(api, op, a, t, conn, p, s);
            },
            "image"_a, nb::arg(op < 4 ? "area_threshold" : "diameter_threshold") = op < 4 ? 64 : 8,
            "connectivity"_a.none() = 1, "parent"_a = nb::none(), "tree_traverser"_a = nb::none());
    sub.def(
        "reconstruction",
        [api](nb::handle seed, nb::handle mask, const std::string& method, nb::handle fp, nb::handle offset) {
            return reconstruct(api, seed, mask, method, fp, offset);
        },
        "seed"_a, "mask"_a, "method"_a = "dilation", "footprint"_a = nb::none(), "offset"_a = nb::none());
    for (bool minima : {false, true}) {
        sub.def(
            minima ? "h_minima" : "h_maxima",
            [api, minima](nb::handle a, nb::handle h, nb::handle fp) {
                return h_extrema(api, a, h, fp, minima);
            },
            "image"_a, "h"_a, "footprint"_a = nb::none());
        sub.def(
            minima ? "local_minima" : "local_maxima",
            [api, minima](nb::handle a, nb::handle fp, nb::handle conn, bool indices, bool borders) {
                return local_extrema(api, a, fp, conn, indices, borders, minima);
            },
            "image"_a, "footprint"_a = nb::none(), "connectivity"_a = nb::none(), "indices"_a = false,
            "allow_borders"_a = true);
    }
    sub.def(
        "flood",
        [api](nb::handle a, nb::handle seed, nb::handle fp, nb::handle conn, nb::handle tol) {
            return flood(api, a, seed, fp, conn, tol);
        },
        "image"_a, "seed_point"_a, nb::kw_only(), "footprint"_a = nb::none(), "connectivity"_a = nb::none(),
        "tolerance"_a = nb::none());
    sub.def(
        "flood_fill",
        [api](nb::handle a, nb::handle seed, nb::handle v, nb::handle fp, nb::handle conn, nb::handle tol,
              bool inplace) {
            auto image = checked(a);
            auto selected = flood(api, image, seed, fp, conn, tol);
            auto result = inplace ? image : b::copy_array(image);
            if (!result.writeable())
                throw nb::value_error("assignment destination is read-only");
            result[selected] = v;
            return result;
        },
        "image"_a, "seed_point"_a, "new_value"_a, nb::kw_only(), "footprint"_a = nb::none(),
        "connectivity"_a = nb::none(), "tolerance"_a = nb::none(), "in_place"_a = false);
    sub.def(
        "thin",
        [api](nb::handle a, nb::handle n) -> nb::object {
            auto image = b::as_c_array<bool>(checked(a));
            if (image.ndim() != 2)
                throw nb::value_error("thin requires a 2D image");
            auto count = n.is_none() ? 0 : integer(n);
            if (count < 0 || !image.size())
                return b::copy_array(image);
            if (count <= 512) {
                auto result = api.core.attr("thin_binary")(image, count);
                if (!result.is_none())
                    return result;
            }
            return planar_thin(image, false, count);
        },
        "image"_a, "max_num_iter"_a = nb::none());
    sub.def(
        "skeletonize",
        [api](nb::handle a, nb::handle method) -> nb::object {
            auto image = b::as_c_array<bool>(checked(a));
            if (image.ndim() != 2 && image.ndim() != 3)
                throw nb::value_error("skeletonize requires a 2D or 3D image");
            auto algorithm =
                method.is_none() ? (image.ndim() == 2 ? "zhang" : "lee") : nb::cast<std::string>(method);
            if (algorithm != "lee" && (algorithm != "zhang" || image.ndim() != 2))
                throw nb::value_error("expected the Lee method or the 2D Zhang method");
            if (!image.size())
                return b::copy_array(image);
            if (algorithm == "lee")
                return skeletonize_lee(image);
            auto result = api.core.attr("skeletonize_zhang")(image, method);
            return result.is_none() ? planar_thin(image, true, 0) : result;
        },
        "image"_a, nb::kw_only(), "method"_a = nb::none());
    sub.def(
        "convex_hull_image",
        [api](nb::handle a, bool offset, double tolerance, bool borders) -> nb::object {
            auto image = b::as_c_array<bool>(checked(a));
            return convex_image(api, image, offset, tolerance, borders);
        },
        "image"_a, "offset_coordinates"_a = true, "tolerance"_a = 1e-10, "include_borders"_a = true);
    sub.def(
        "convex_hull_object", [api](nb::handle a, int conn) { return convex_objects(api, a, conn); },
        "image"_a, nb::kw_only(), "connectivity"_a = 2);
    sub.def(
        "medial_axis",
        [api](nb::handle a, nb::handle mask, bool dist, nb::handle rng) {
            return medial_axis(api, a, mask, dist, rng);
        },
        "image"_a, "mask"_a = nb::none(), "return_distance"_a = false, nb::kw_only(), "rng"_a = nb::none());
    // Keep existing public nested imports on the same native callables.
    auto aliases = [&](const char* name, std::initializer_list<const char*> names) {
        const std::string path = std::string("slimcv.morphology.") + name;
        auto* raw = PyImport_AddModule(path.c_str());
        if (!raw)
            throw nb::python_error();
        auto module = nb::borrow<nb::module_>(raw);
        nb::list exports;
        for (auto entry : names) {
            module.attr(entry) = sub.attr(entry);
            exports.append(nb::str(entry));
        }
        module.attr("__all__") = nb::tuple(exports);
        module.attr("__file__") = nb::none();
        // max_tree is both an importable module and a public function.
        if (!nb::hasattr(sub, name))
            sub.attr(name) = module;
    };
    aliases("gray", {"erosion", "dilation", "opening", "closing", "black_tophat", "white_tophat",
                     "mirror_footprint", "pad_footprint"});
    aliases("binary",
            {"binary_erosion", "binary_dilation", "binary_opening", "binary_closing", "pad_footprint"});
    aliases("convex_hull", {"convex_hull_image", "convex_hull_object", "label"});
    aliases("extrema", {"h_maxima", "h_minima", "local_maxima", "local_minima"});
    aliases("footprints",
            {"footprint_rectangle", "diamond", "disk", "ball", "ellipse", "octagon", "octahedron", "star",
             "footprint_from_sequence", "mirror_footprint", "pad_footprint"});
    aliases("grayreconstruct", {"reconstruction"});
    aliases("isotropic",
            {"isotropic_erosion", "isotropic_dilation", "isotropic_opening", "isotropic_closing"});
    aliases("max_tree", {"max_tree", "max_tree_local_maxima", "area_opening", "area_closing",
                         "diameter_opening", "diameter_closing"});
    aliases("misc", {"remove_small_objects", "remove_small_holes", "remove_objects_by_distance"});
    sub.attr("__all__") = nb::make_tuple(
        "erosion", "dilation", "opening", "closing", "white_tophat", "black_tophat", "binary_erosion",
        "binary_dilation", "binary_opening", "binary_closing", "isotropic_erosion", "isotropic_dilation",
        "isotropic_opening", "isotropic_closing", "label", "remove_small_objects", "remove_small_holes",
        "remove_objects_by_distance", "footprint_rectangle", "diamond", "disk", "ball", "ellipse", "octagon",
        "octahedron", "star", "footprint_from_sequence", "mirror_footprint", "pad_footprint", "max_tree",
        "max_tree_local_maxima", "area_opening", "area_closing", "diameter_opening", "diameter_closing",
        "reconstruction", "h_maxima", "h_minima", "local_maxima", "local_minima", "flood", "flood_fill",
        "thin", "skeletonize", "convex_hull_image", "convex_hull_object", "medial_axis");
}
