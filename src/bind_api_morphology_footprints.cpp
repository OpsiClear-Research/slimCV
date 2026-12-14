#include "bind_api_common.hpp"
#include "slimcv/footprint_decomposition.hpp"
#include "slimcv/footprint_dense.hpp"
#include "slimcv/footprint_shapes.hpp"

#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <cmath>

namespace nb = nanobind;
namespace b = slimcv::bindings;
using namespace nb::literals;

namespace morphology_api {

// Retain the original count objects for the view-preserving sequence utilities.
nb::tuple footprint_sequence(nb::handle value) {
    if (!PySequence_Check(value.ptr()))
        throw nb::type_error("footprint must be either an ndarray or Sequence");
    auto seq = b::snapshot_sequence_tuple(value, "expected a footprint sequence");
    auto pairs = seq;
    Py_ssize_t i = 0;
    for (auto entry : seq) {
        if (PySequence_Check(entry.ptr()) && nb::len(entry) == 2) {
            auto pair = b::snapshot_sequence_tuple(entry, "expected a footprint/count pair");
            if (pair.size() == 2 && (b::is_exact_ndarray(pair[0]) || nb::hasattr(pair[0], "__array_interface__")) &&
                PyIndex_Check(pair[1].ptr())) {
                // Tuple pairs already form a stable snapshot. Only rebuild when
                // a list or custom sequence had to be frozen during validation.
                if (pairs.is(seq) && !pair.is(entry)) {
                    pairs = b::sized_tuple(seq.size());
                    for (Py_ssize_t j = 0; j < i; ++j)
                        b::tuple_set_item(pairs, j, seq[j]);
                }
                if (!pairs.is(seq))
                    b::tuple_set_item(pairs, i, pair);
                ++i;
                continue;
            }
        }
        throw nb::value_error("All elements of footprint sequence must be a 2-tuple where the first "
                              "element of the tuple is an ndarray and the second is an integer "
                              "indicating the number of iterations.");
    }
    return pairs;
}

namespace {
using Shape = std::vector<Py_ssize_t>;
using Dense = slimcv::DenseFootprint;

void bad_decomposition() { throw nb::value_error("Unrecognized footprint decomposition"); }

void even_warning() {
    if (PyErr_WarnEx(PyExc_UserWarning,
                     "decomposition='sequence' is only supported for uneven footprints, "
                     "falling back to decomposition='separable'",
                     1) < 0)
        throw nb::python_error();
}

Py_ssize_t index(nb::handle h) {
    auto n = PyNumber_AsSsize_t(h.ptr(), PyExc_OverflowError);
    if (n == -1 && PyErr_Occurred())
        throw nb::python_error();
    return n;
}

nb::object rectangle(nb::module_ np, nb::handle shape, nb::handle dtype, nb::handle decomposition) {
    bool even = false;
    for (auto length : nb::borrow<nb::iterable>(shape)) {
        auto remainder = nb::steal<nb::object>(PyNumber_Remainder(length.ptr(), nb::int_(2).ptr()));
        if (!remainder)
            throw nb::python_error();
        if (index(remainder) == 0) {
            even = true;
            break;
        }
    }
    if (decomposition.is_none())
        return np.attr("ones")(shape, dtype);
    auto dec = nb::cast<std::string>(decomposition);
    if (dec == "sequence" && even) {
        even_warning();
        dec = "separable";
    }
    if (dec != "separable" && dec != "sequence")
        bad_decomposition();
    const auto rank = nb::len(shape);
    nb::list seq;
    Py_ssize_t minimum = 0;
    if (dec == "sequence") {
        if (rank == 0)
            throw nb::value_error("empty sequence has no minimum width");
        minimum = index(shape[0]);
        for (auto width : nb::borrow<nb::iterable>(shape))
            minimum = std::min(minimum, index(width));
        if (minimum < 1)
            throw nb::value_error("footprint widths must be positive");
        seq.append(nb::make_tuple(np.attr("ones")(Shape(rank, 3), dtype), (minimum - 1) / 2));
    }
    for (size_t axis = 0; axis < rank; ++axis) {
        auto width = index(shape[axis]);
        if (width < 0)
            throw nb::value_error("negative dimensions are not allowed");
        if (dec == "sequence" && width <= minimum)
            continue;
        Shape part(rank, 1);
        part[axis] = dec == "sequence" ? width - minimum + 1 : width;
        seq.append(nb::make_tuple(np.attr("ones")(part, dtype), 1));
    }
    return nb::tuple(seq);
}

nb::object cast_mask(nb::module_ np, nb::handle mask, nb::handle dtype) {
    return np.attr("array")(mask, "dtype"_a = dtype);
}

b::array dense_mask(double radius, Dense kind, bool strict) {
    if (!std::isfinite(radius) || std::abs(radius) > double(PY_SSIZE_T_MAX / 4))
        throw nb::value_error("invalid footprint radius");
    const int rank = kind == Dense::ball ? 3 : 2;
    const auto length =
        rank == 3 ? std::trunc(std::abs(2 * radius + 1)) : std::max(0., std::ceil(2 * radius + 1));
    const auto width = static_cast<Py_ssize_t>(length);
    auto mask = b::alloc_c_array<bool>(Shape(rank, width));
    std::vector<double> costs(width);
    const double step = rank == 3 && width > 1 ? 2 * radius / (width - 1) : 1;
    for (Py_ssize_t i = 0; i < width; ++i) {
        const double x = i * step - radius;
        costs[i] = kind == Dense::diamond ? std::abs(x) : x * x;
    }
    const bool zero = false, one = true;
    const double r = radius + (strict ? 0. : .5);
    const double limit = kind == Dense::diamond ? radius : r * r;
    {
        b::optional_gil_release release(mask.size() >= 4096);
        slimcv::footprint_dense_into(mask.mutable_data(), mask.size(), 1, &zero, &one, costs.data(), width,
                                     kind, limit);
    }
    return mask;
}

nb::object element(nb::module_ np, int rank, int kind, int axis, int direction, nb::handle dtype) {
    auto mask = b::alloc_c_array<std::uint8_t>(Shape(rank, 3));
    const std::uint8_t zero = 0, one = 1;
    slimcv::footprint_element_into(mask.mutable_data(), 1, &zero, &one, kind, rank, axis, direction);
    return cast_mask(np, mask, dtype);
}

nb::tuple crosses(b::array footprint) {
    auto quadrant =
        footprint[nb::make_tuple(nb::slice(nb::int_(footprint.shape(0) / 2), nb::none(), nb::none()),
                                 nb::slice(nb::int_(footprint.shape(1) / 2), nb::none(), nb::none()))];
    auto sums = b::as_c_array<Py_ssize_t>(quadrant.attr("sum")(0, "dtype"_a = b::dtype::of<Py_ssize_t>()));
    std::vector<Py_ssize_t> counts(sums.data(), sums.data() + sums.size());
    counts.push_back(0);
    const auto plan = slimcv::footprint_cross_sums(counts.data(), counts.size(),
                                                   footprint.shape(0) - footprint.shape(0) / 2);
    nb::list seq;
    for (const auto& part : plan) {
        auto cross = b::alloc_c_array<std::uint8_t>({2 * part.vertical + 1, 2 * part.horizontal + 1});
        const std::uint8_t zero = 0, one = 1;
        slimcv::footprint_element_into(cross.mutable_data(), 1, &zero, &one, 2, 2, 0, 0, part.vertical,
                                       part.horizontal);
        seq.append(nb::make_tuple(cross, part.repetitions));
    }
    return nb::tuple(seq);
}

nb::object radius_repetitions(nb::handle radius) {
    auto width = nb::int_(2) * radius + nb::int_(1);
    auto remainder = width - nb::int_(3);
    auto repeats = nb::steal<nb::object>(PyNumber_FloorDivide(remainder.ptr(), nb::int_(2).ptr()));
    if (!repeats)
        throw nb::python_error();
    return nb::int_(1) + repeats;
}

nb::object radial(nb::module_ np, Dense kind, nb::handle radius, nb::handle dtype, bool strict,
                  nb::handle decomposition) {
    const double r = nb::cast<double>(radius);
    if (decomposition.is_none())
        return cast_mask(np, dense_mask(r, kind, strict), dtype);
    const auto dec = nb::cast<std::string>(decomposition);
    if (dec == "crosses" && kind == Dense::disk)
        return crosses(b::as_array(cast_mask(np, dense_mask(r, kind, strict), dtype)));
    if (dec != "sequence")
        bad_decomposition();
    if (kind == Dense::diamond)
        return nb::make_tuple(
            nb::make_tuple(cast_mask(np, dense_mask(1, kind, true), dtype), radius_repetitions(radius)));
    auto n = index(radius);
    if (n < 0)
        throw nb::value_error("decomposition radius must be nonnegative");
    if (n == 1)
        return nb::make_tuple(nb::make_tuple(cast_mask(np, dense_mask(1, kind, false), dtype), n));
    const int rank = kind == Dense::ball ? 3 : 2;
    if (n > (rank == 2 ? 250 : 100))
        throw nb::value_error("precomputed decomposition unavailable for this radius");
    const auto [tees, diamonds, squares] = slimcv::footprint_sphere_counts(rank, n);
    nb::list seq;
    if (tees && rank == 2) {
        auto tee = element(np, 2, 0, 0, 0, dtype);
        seq.append(nb::make_tuple(tee, tees));
        for (int k = 1; k < 4; ++k)
            seq.append(nb::make_tuple(np.attr("rot90")(tee, k), tees));
    } else if (tees) {
        for (int axis = 0; axis < rank; ++axis)
            for (int dir : {0, 2})
                seq.append(nb::make_tuple(element(np, rank, 0, axis, dir, dtype), tees));
    }
    if (diamonds)
        seq.append(nb::make_tuple(element(np, rank, 1, 0, 0, dtype), diamonds));
    if (squares)
        seq.append(nb::make_tuple(np.attr("ones")(Shape(rank, 3), dtype), squares));
    return nb::tuple(seq);
}

Py_ssize_t extent(Py_ssize_t value) {
    if (value < 0 || value > PY_SSIZE_T_MAX / 4)
        throw nb::value_error("invalid footprint dimension");
    return value;
}

nb::object octagon(nb::module_ np, Py_ssize_t m, Py_ssize_t n, nb::handle dtype, nb::handle dec) {
    extent(m);
    extent(n);
    if (m == 0 && n == 0)
        throw nb::value_error("m and n cannot both be zero");
    if (dec.is_none()) {
        const auto side = m + 2 * n;
        auto mask = b::alloc_c_array<bool>({side, side});
        const auto cut = m == 0 ? n - 1 : n;
        auto* dest = mask.mutable_data();
        for (Py_ssize_t y = 0; y < side; ++y)
            for (Py_ssize_t x = 0; x < side; ++x)
                *dest++ = std::min(y, side - 1 - y) + std::min(x, side - 1 - x) >= cut;
        return cast_mask(np, mask, dtype);
    }
    if (nb::cast<std::string>(dec) != "sequence")
        bad_decomposition();
    if (m <= 2 && n <= 2)
        return nb::make_tuple(nb::make_tuple(octagon(np, m, n, dtype, nb::none()), 1));
    if (m == 0) {
        m = 2;
        --n;
    }
    nb::list seq;
    if (m > 1) {
        auto square = rectangle(np, nb::make_tuple(m, m), dtype, dec);
        for (auto step : nb::borrow<nb::tuple>(square))
            seq.append(step);
    }
    if (n)
        seq.append(nb::make_tuple(cast_mask(np, dense_mask(1, Dense::diamond, true), dtype), n));
    return nb::tuple(seq);
}

template <typename Transform>
nb::object transform_footprint(const nb::module_& np, nb::handle fp, const Transform& transform) {
    // Reading ndarray.__array_interface__ constructs a dictionary. Subclasses
    // and providers still need the protocol check and np.asarray conversion.
    if (b::is_exact_ndarray(fp))
        return transform(nb::borrow<b::array>(fp));
    if (nb::hasattr(fp, "__array_interface__"))
        return transform(nb::cast<b::array>(np.attr("asarray")(fp)));

    const auto seq = footprint_sequence(fp);
    auto result = b::sized_tuple(seq.size());
    Py_ssize_t i = 0;
    for (auto pair : seq) {
        auto image = transform_footprint(np, pair[0], transform);
        b::tuple_set_item(result, i++, nb::make_tuple(image, pair[1]));
    }
    return result;
}

nb::object pad_footprint(const nb::module_& core, const nb::module_& np, nb::handle fp, bool pad_end) {
    return transform_footprint(np, fp, [&](const b::array& image) {
        std::vector<std::pair<int, int>> pad;
        for (int i = 0; i < image.ndim(); ++i) {
            const int extra = image.shape(i) % 2 == 0;
            pad.emplace_back(pad_end ? 0 : extra, pad_end ? extra : 0);
        }
        return core.attr("footprint_pad")(image, pad);
    });
}

nb::object from_sequence(nb::module_ core, nb::module_ np, nb::handle value) {
    if (nb::hasattr(value, "__array_interface__"))
        throw nb::value_error("expected a sequence of footprints");
    const auto seq = footprint_sequence(value);
    if (!seq.size())
        throw nb::value_error("expected a nonempty footprint sequence");
    const auto rank = b::as_array(seq[0][0]).ndim();
    Shape shape(rank, 1);
    std::vector<std::pair<b::array, Py_ssize_t>> prepared;
    for (auto step : seq) {
        const auto fp = b::as_array(step[0]);
        auto count = index(step[1]);
        if (fp.ndim() != rank || count < 0)
            throw nb::value_error("invalid footprint sequence");
        for (int axis = 0; axis < rank; ++axis) {
            auto extra = fp.shape(axis) - 1;
            if (extra < 0 || (extra && count > (PY_SSIZE_T_MAX - shape[axis]) / extra))
                throw nb::value_error("invalid combined footprint shape");
            shape[axis] += count * extra;
        }
        auto padded = pad_footprint(core, np, fp, false);
        prepared.emplace_back(b::as_c_array<bool>(padded), count);
    }
    auto image = b::alloc_c_array<bool>(shape);
    std::fill_n(image.mutable_data(), image.size(), false);
    std::size_t center = 0;
    for (auto width : shape)
        center = center * width + width / 2;
    image.mutable_data()[center] = true;
    auto scratch = b::alloc_c_array<bool>(shape);
    bool first = true;
    for (const auto& [fp, repeats] : prepared) {
        auto count = first ? std::max<Py_ssize_t>(1, repeats) : repeats;
        first = false;
        for (Py_ssize_t i = 0; i < count; ++i) {
            core.attr("footprint_shapes_dilate")(image, fp, scratch);
            std::swap(image, scratch);
        }
    }
    return image;
}
} // namespace

void bind_footprints(nb::module_& sub, nb::module_ core, nb::module_ np) {
    auto u8 = np.attr("uint8");
    sub.def(
        "footprint_rectangle",
        [np](nb::handle shape, nb::handle dt, nb::handle dec) { return rectangle(np, shape, dt, dec); },
        "shape"_a, nb::kw_only(), "dtype"_a.none() = u8, "decomposition"_a = nb::none());
    sub.def(
        "diamond",
        [np](nb::handle r, nb::handle dt, nb::handle dec) {
            return radial(np, Dense::diamond, r, dt, true, dec);
        },
        "radius"_a, "dtype"_a.none() = u8, nb::kw_only(), "decomposition"_a = nb::none());
    for (auto kind : {Dense::disk, Dense::ball}) {
        sub.def(
            kind == Dense::disk ? "disk" : "ball",
            [np, kind](nb::handle r, nb::handle dt, bool strict, nb::handle dec) {
                return radial(np, kind, r, dt, strict, dec);
            },
            "radius"_a, "dtype"_a.none() = u8, nb::kw_only(), "strict_radius"_a = true,
            "decomposition"_a = nb::none());
    }
    sub.def(
        "ellipse",
        [np](Py_ssize_t w, Py_ssize_t h, nb::handle dt, nb::handle dec) -> nb::object {
            const auto rows = 2 * extent(h) + 1, cols = 2 * extent(w) + 1;
            auto mask = b::alloc_c_array<std::uint8_t>({rows, cols});
            slimcv::footprint_shapes_ellipse({mask.mutable_data(), size_t(mask.size())}, rows, cols,
                                             double(h), double(w));
            auto result = np.attr("zeros")(nb::make_tuple(rows, cols), dt);
            result[mask.attr("view")(b::dtype::of<bool>())] = 1;
            if (dec.is_none())
                return result;
            if (nb::cast<std::string>(dec) != "crosses")
                bad_decomposition();
            return crosses(b::as_array(result));
        },
        "width"_a, "height"_a, "dtype"_a.none() = u8, nb::kw_only(), "decomposition"_a = nb::none());
    sub.def(
        "octagon",
        [np](Py_ssize_t m, Py_ssize_t n, nb::handle dt, nb::handle dec) {
            return octagon(np, m, n, dt, dec);
        },
        "m"_a, "n"_a, "dtype"_a.none() = u8, nb::kw_only(), "decomposition"_a = nb::none());
    sub.def(
        "octahedron",
        [np, core](nb::handle r, nb::handle dt, nb::handle dec) -> nb::object {
            auto l1 = core.attr("footprint_shapes_l1");
            if (!dec.is_none()) {
                if (nb::cast<std::string>(dec) != "sequence")
                    bad_decomposition();
                auto mask = l1(1);
                auto fp = cast_mask(np, mask.attr("view")(b::dtype::of<bool>()), dt);
                return nb::make_tuple(nb::make_tuple(fp, radius_repetitions(r)));
            }
            nb::object mask;
            if (PyIndex_Check(r.ptr()) && index(r) >= 0) {
                mask = l1(nb::int_(extent(index(r))));
            } else {
                auto imaginary = nb::steal<nb::object>(PyComplex_FromDoubles(0, 1));
                if (!imaginary)
                    throw nb::python_error();
                auto step = (nb::int_(2) * r + nb::int_(1)) * imaginary;
                auto axis = nb::slice(-nb::borrow<nb::object>(r), r, step);
                nb::object grid = np.attr("mgrid")[nb::make_tuple(axis, axis, axis)];
                if (b::as_array(grid).dtype().kind() == 'c') {
                    auto absolute = np.attr("abs")(grid);
                    mask = l1(absolute[2], absolute[1], absolute[0], r.attr("real"),
                              r.attr("imag") >= nb::int_(0));
                } else {
                    mask = l1(grid[2], grid[1], grid[0], r);
                }
            }
            return cast_mask(np, mask.attr("view")(b::dtype::of<bool>()), dt);
        },
        "radius"_a, "dtype"_a.none() = u8, nb::kw_only(), "decomposition"_a = nb::none());
    sub.def(
        "star",
        [np](Py_ssize_t a, nb::handle dt) -> nb::object {
            extent(a);
            if (a == 1)
                return np.attr("ones")(nb::make_tuple(3, 3), dt);
            const auto inset = a / 2, center = a + inset, side = 2 * center + 1;
            auto mask = b::alloc_c_array<double>({side, side});
            auto* dest = mask.mutable_data();
            for (Py_ssize_t y = 0; y < side; ++y)
                for (Py_ssize_t x = 0; x < side; ++x)
                    *dest++ = (std::max(std::abs(y - center), std::abs(x - center)) <= a ||
                               std::abs(y - center) + std::abs(x - center) <= center)
                                  ? 1.
                                  : 0.;
            return mask.attr("astype")(dt);
        },
        "a"_a, "dtype"_a.none() = u8);
    sub.def(
        "footprint_from_sequence", [core, np](nb::handle fps) { return from_sequence(core, np, fps); },
        "footprints"_a);
    sub.def(
        "mirror_footprint",
        [np, reverse = nb::slice(nb::none(), nb::none(), nb::int_(-1))](nb::handle fp) {
            return transform_footprint(np, fp, [&](const b::array& image) -> nb::object {
                // Let NumPy construct the view (or extract a scalar for [()]).
                auto slices = b::sized_tuple(image.ndim());
                for (Py_ssize_t axis = 0; axis < image.ndim(); ++axis)
                    b::tuple_set_item(slices, axis, reverse);
                return image[slices];
            });
        },
        "footprint"_a);
    sub.def(
        "pad_footprint",
        [core, np](nb::handle fp, bool end) { return pad_footprint(core, np, fp, end); },
        "footprint"_a, nb::kw_only(), "pad_end"_a = true);
}
} // namespace morphology_api
