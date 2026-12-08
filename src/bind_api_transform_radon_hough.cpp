#include "bind_api_transform.hpp"
#include "bind_pixel_type.hpp"
#include <numpy/random/bitgen.h>
#include "half.hpp"
#include <slimcv/order_angles_golden_ratio.hpp>
#include <cfenv>
#include <cstring>
#include <optional>

namespace transform_api {
namespace {
bool modern() { return PyArray_GetNDArrayCFeatureVersion() >= 0x12; }

std::optional<slimcv::ComponentsView> golden_view(const array& arr) {
    if (arr.ndim() != 1 || arr.shape(0) > 16) return std::nullopt;
    const auto dt = arr.dtype();
    const auto kind = dt.kind();
    const auto item = arr.itemsize();
    slimcv::ComponentsView result;
    if (kind == 'f' && item == 2) {
        result.type = slimcv::PixelType::float32;
        result.half = true;
    } else if (dt.char_() == 'g') {
        return std::nullopt;
    } else {
        try {
            result.type = slimcv::bindings::pixel_type(dt, false);
        } catch (const nanobind::builtin_exception&) {
            return std::nullopt;
        }
    }
    const auto base = arr.base();
    if (base && (PyMemoryView_Check(base.ptr()) || PyByteArray_CheckExact(base.ptr())))
        return std::nullopt;
    check_array_storage(arr);
    result.data = arr.data();
    result.shape = {static_cast<std::size_t>(arr.shape(0))};
    result.strides = {arr.strides(0)};
    result.swap = !is_native_byteorder(arr.dtype());
    return result;
}

template<class T> T golden_load(const slimcv::ComponentsView& arr, std::size_t i) {
    T result;
    const auto* source = static_cast<const char*>(arr.data) + std::ptrdiff_t(i) * arr.strides[0];
    std::memcpy(&result, source, sizeof(result));
    if (arr.swap) {
        auto* bytes = reinterpret_cast<unsigned char*>(&result);
        std::reverse(bytes, bytes + sizeof(result));
    }
    return result;
}

template<class Word>
bool golden_normal_or_zero(Word word, Word smallest_normal, Word limit) {
    const auto magnitude = word & (std::numeric_limits<Word>::max() >> 1);
    return magnitude == 0 || (magnitude >= smallest_normal && magnitude <= limit);
}

template<class T> bool golden_signed_angle(T angle) { return angle >= -360 && angle <= 360; }

bool golden_supported_value(const slimcv::ComponentsView& arr, std::size_t i) {
    using slimcv::PixelType;
    if (arr.half)
        return golden_normal_or_zero<std::uint16_t>(golden_load<std::uint16_t>(arr, i), 0x0400, 0x5da0);
    switch (arr.type) {
    case PixelType::boolean: return golden_load<std::uint8_t>(arr, i) <= 1;
    case PixelType::int8:
    case PixelType::uint8: return true;
    case PixelType::int16: return golden_signed_angle(golden_load<std::int16_t>(arr, i));
    case PixelType::int32: return golden_signed_angle(golden_load<std::int32_t>(arr, i));
    case PixelType::int64: return golden_signed_angle(golden_load<std::int64_t>(arr, i));
    case PixelType::uint16: return golden_load<std::uint16_t>(arr, i) <= 360;
    case PixelType::uint32: return golden_load<std::uint32_t>(arr, i) <= 360;
    case PixelType::uint64: return golden_load<std::uint64_t>(arr, i) <= 360;
    case PixelType::float32:
        return golden_normal_or_zero<std::uint32_t>(golden_load<std::uint32_t>(arr, i), 0x00800000, 0x43b40000);
    case PixelType::float64:
        return golden_normal_or_zero<std::uint64_t>(golden_load<std::uint64_t>(arr, i),
                                                    UINT64_C(0x0010000000000000), UINT64_C(0x4076800000000000));
    }
    return false;
}

struct Angles {
    Obj theta, state;
    array native_arr;
    std::optional<slimcv::GoldenAngleOrder> native_order;
    slimcv::ComponentsView cached_view;
    PyArray_Descr* cached_descr = nullptr;
    dtype cached_i64_dt;
    bool closed = false;
    Obj next() {
        if (closed)
            throw nb::stop_iteration();
        closed = true;
        if (native_order) {
            if (!native_order->resume())
                throw nb::stop_iteration();
            auto* arr_obj = reinterpret_cast<PyArrayObject*>(native_arr.ptr());
            const slimcv::ComponentsView* live_ptr = nullptr;
            std::optional<slimcv::ComponentsView> fallback_view;
            if (PyArray_NDIM(arr_obj) == 1 &&
                static_cast<std::size_t>(PyArray_DIM(arr_obj, 0)) == cached_view.shape[0] &&
                PyArray_DATA(arr_obj) == cached_view.data &&
                PyArray_STRIDE(arr_obj, 0) == cached_view.strides[0] &&
                PyArray_DESCR(arr_obj) == cached_descr) {
                live_ptr = &cached_view;
            } else {
                fallback_view = golden_view(native_arr);
                if (fallback_view)
                    live_ptr = &*fallback_view;
            }
            if (!live_ptr || std::fegetround() != FE_TONEAREST)
                throw nb::value_error("golden-angle live input left the native domain");
            for (auto i : native_order->remaining()) {
                if (i >= live_ptr->shape[0] || !golden_supported_value(*live_ptr, i))
                    throw nb::value_error("golden-angle live input left the native domain");
            }
            std::int64_t val = native_order->next(*live_ptr);
            closed = false;
            PyObject* out = PyArray_Scalar(&val, cached_i64_dt.descr(), nullptr);
            if (!out) throw nb::python_error();
            return nb::steal<Obj>(out);
        }
        Obj result;
        if (state.is_none()) {
            if (is_exact_ndarray(theta) && std::fegetround() == FE_TONEAREST) {
                auto a = nb::borrow<array>(theta);
                check_array_storage_with_buffers(a);
                if (const auto view = golden_view(a)) {
                    bool ok = true;
                    for (std::size_t i = 0; i < view->shape[0]; ++i) {
                        if (!golden_supported_value(*view, i)) { ok = false; break; }
                    }
                    if (ok) {
                        native_arr = std::move(a);
                        cached_view = *view;
                        cached_descr = PyArray_DESCR(reinterpret_cast<PyArrayObject*>(native_arr.ptr()));
                        cached_i64_dt = dtype::of<std::int64_t>();
                        native_order.emplace(*view, modern() ? slimcv::GoldenScalarPolicy::weak_input
                                                             : slimcv::GoldenScalarPolicy::wide);
                        std::int64_t val = native_order->begin();
                        closed = false;
                        PyObject* out = PyArray_Scalar(&val, cached_i64_dt.descr(), nullptr);
                        if (!out) throw nb::python_error();
                        return nb::steal<Obj>(out);
                    }
                }
            }
            state = require(core().attr("_order_angles_begin")(input(theta), modern()),
                            "order_angles_golden_ratio");
            result = state.attr("first");
        } else {
            if (!nb::cast<bool>(core().attr("_order_angles_resume")(state)))
                throw nb::stop_iteration();
            if (!PyArray_Check(theta.ptr())) {
                Obj unused = theta[state.attr("remaining_indices")];
            }
            result = core().attr("_order_angles_next")(state, theta);
        }
        closed = false;
        return dtype::of<int64_t>().attr("type")(result);
    }
};

array sino(Obj obj) {
    auto a = input(obj);
    if (a.ndim() != 2)
        throw nb::value_error("The input image must be 2-D");
    if (!is_exact_ndarray(a) || !is_native_byteorder(a.dtype()) || has_metadata(a.dtype()) ||
        !a.writeable() || !(a.flags() & array::c_style) || a.dtype().char_() == 'g')
        throw nb::value_error("unsupported tomography storage");
    return a;
}
array linspace(double low, double high, Py_ssize_t count, bool endpoint) {
    auto out = alloc_c_array<double>({count});
    auto intervals = count - (endpoint ? 1 : 0);
    double step = intervals > 0 ? (high - low) / intervals : 0.;
    for (Py_ssize_t i = 0; i < count; ++i)
        out.mutable_data()[i] = low + i * step;
    if (endpoint && count > 1)
        out.mutable_data()[count - 1] = high;
    return out;
}
array angles(Obj theta, Py_ssize_t count) {
    auto a = input(theta.is_none() ? Obj(linspace(0., 180., count, false)) : theta);
    if (a.ndim() != 1 || !a.size() || has_metadata(a.dtype()))
        throw nb::value_error("expected a vector of projection angles");
    return a;
}
array trig(array theta, int center) {
    // Keep the input angle precision through each scalar operation, including
    // the offset sums. Nearest interpolation observes half-index ties.
    auto degrees = real_points(theta);
    auto result = alloc_c_array<double>({center < 0 ? 2 : 4, degrees.size()});
    auto fill = [&]<class T>() {
        for (Py_ssize_t i = 0; i < degrees.size(); ++i) {
            T radians = T(degrees.data()[i]) * T(std::numbers::pi / 180.);
            T c = std::cos(radians), sn = std::sin(radians);
            *result.mutable_data(0, i) = c;
            *result.mutable_data(1, i) = sn;
            if (center >= 0) {
                *result.mutable_data(2, i) = -T(center) * (c + sn - 1);
                *result.mutable_data(3, i) = -T(center) * (c - sn - 1);
            }
        }
    };
    bool integral = strchr("biu", theta.dtype().kind()) != nullptr;
    if (theta.dtype().num() == NPY_FLOAT || (integral && theta.itemsize() == 2))
        fill.template operator()<float>();
    else if (theta.dtype().num() == NPY_HALF || (integral && theta.itemsize() == 1)) {
        auto half = [](float value) {
            return slimcv::detail::decode_half(slimcv::detail::encode_half(value));
        };
        for (Py_ssize_t i = 0; i < degrees.size(); ++i) {
            float radians = half(float(degrees.data()[i]) * float(std::numbers::pi / 180.));
            float c = half(std::cos(radians)), sn = half(std::sin(radians));
            *result.mutable_data(0, i) = c;
            *result.mutable_data(1, i) = sn;
            if (center >= 0) {
                *result.mutable_data(2, i) = half(half(-float(center)) * half(half(c + sn) - 1));
                *result.mutable_data(3, i) = half(half(-float(center)) * half(half(c - sn) - 1));
            }
        }
    } else
        fill.template operator()<double>();
    return result;
}
Obj hough_angles(Obj theta) {
    return theta.is_none() ? Obj(linspace(-std::numbers::pi / 2, std::numbers::pi / 2, 180, false)) : theta;
}
Obj top_order(Obj values, Py_ssize_t cap) {
    auto sorted = values.attr("argsort")();
    return sorted[nb::slice(nb::none(), nb::none(), nb::int_(-1))]
                 [nb::slice(nb::none(), nb::int_(cap), nb::none())];
}
Py_ssize_t limit(double cap, Py_ssize_t size) {
    if (cap < 0 || std::isnan(cap) || (std::isfinite(cap) && cap != std::trunc(cap)))
        throw nb::value_error("invalid peak limit");
    return cap >= size ? size : extent(cap);
}
} // namespace

void bind_projections(nb::module_& t) {
    t.def(
        "frt2",
        [](Obj obj) {
            auto a = input(obj);
            if (a.ndim() != 2 || a.shape(0) != a.shape(1))
                throw nb::value_error("Input must be a square, 2-D array");
            return core().attr("frt2")(a.attr("copy")());
        },
        "a"_a);
    t.def(
        "ifrt2",
        [](Obj obj) {
            auto a = input(obj);
            if (a.ndim() != 2 || a.shape(0) - 1 != a.shape(1))
                throw nb::value_error("Input must be an (n+1) row x n column, 2-D array");
            if (!a.shape(1))
                throw nb::index_error("index 0 is out of bounds for axis 0 with size 0");
            if (!strchr("bu", a.dtype().kind())) {
                if (strchr("fcOm", a.dtype().kind()))
                    core().attr("_finite_radon_inverse_prefix")(a.attr("copy")());
                // An empty ufunc call resolves exactly the failed accumulator cast.
                array acc(dtype::of<uint32_t>(), 0);
                Obj cast_probe = acc.attr("__iadd__")(array(a.dtype(), 0));
                throw nb::type_error("ifrt2 requires unsigned integer data");
            }
            return core().attr("ifrt2")(a.attr("copy")(),
                                        std::max(dtype("int").itemsize(), a.itemsize()) * 8, !modern(),
                                        a.dtype().kind() == 'b');
        },
        "a"_a);
    nb::class_<Angles>(t, "_AngleIterator")
        .def(
            "__iter__", [](Angles& a) -> Angles& { return a; }, nb::rv_policy::reference_internal)
        .def("__next__", &Angles::next);
    t.def("order_angles_golden_ratio", [](Obj theta) { return Angles{theta, nb::none()}; }, "theta"_a);
    t.def(
        "radon",
        [](Obj image, Obj theta, bool circle, bool preserve) {
            auto a = sino(image);
            int side = circle ? int(std::min(a.shape(0), a.shape(1)))
                              : int(std::ceil(std::sqrt(2.) * std::max(a.shape(0), a.shape(1))));
            auto result = require(core().attr("_tomography_radon")(
                                      floating(a, preserve), trig(angles(theta, 180), side / 2), circle),
                                  "radon");
            if (nb::cast<bool>(result[1]))
                warn("Radon transform: image must be zero outside the reconstruction circle");
            return Obj(result[0]);
        },
        "image"_a, "theta"_a = nb::none(), "circle"_a = true, nb::kw_only(), "preserve_range"_a = false);
    t.def(
        "iradon",
        [](Obj image, Obj theta, Obj size, Obj filter, std::string interpolation, bool circle,
           bool preserve) {
            auto a = sino(image), ang = angles(theta, a.shape(1));
            if (ang.size() != a.shape(1))
                throw nb::value_error(
                    "The given ``theta`` does not match the number of projections in ``radon_image``.");
            std::vector<std::string> filters{"ramp", "shepp-logan", "cosine", "hamming", "hann", "None"},
                methods{"linear", "nearest", "cubic"};
            auto method = std::find(methods.begin(), methods.end(), interpolation);
            if (method == methods.end())
                throw nb::value_error(("Unknown interpolation: " + interpolation).c_str());
            auto name = nb::cast<std::string>(nb::str(filter));
            auto f = std::find(filters.begin(), filters.end(), name);
            if (f == filters.end())
                throw nb::value_error(("Unknown filter: " + name).c_str());
            auto n = size.is_none() ? (circle ? a.shape(0) : Py_ssize_t(a.shape(0) / std::sqrt(2.)))
                                    : index(size);
            return require(core().attr("_tomography_iradon")(floating(a, preserve), trig(ang, -1), n,
                                                             f - filters.begin(), method - methods.begin(),
                                                             circle),
                           "iradon");
        },
        "radon_image"_a, "theta"_a = nb::none(), "output_size"_a = nb::none(), "filter_name"_a = "ramp",
        "interpolation"_a = "linear", "circle"_a = true, "preserve_range"_a = true);
    t.def(
        "iradon_sart",
        [](Obj obj, Obj theta, Obj image, Obj shifts, Obj clip, double relaxation, Obj type) {
            auto a = sino(obj);
            auto dt = type.is_none() ? a.dtype() : dtype::from_args(type);
            if (dt.num() != NPY_DOUBLE && dt.num() != NPY_FLOAT)
                throw nb::value_error(
                    "Only floating point data type are valid for inverse radon transform.");
            auto count = a.shape(1);
            auto ang = angles(theta, count);
            auto vector = [&](Obj v, const char* name) {
                auto data = input(v);
                if (data.ndim() != 1 || data.size() != count)
                    throw nb::value_error(
                        ("Shape of " + std::string(name) + " (" + std::to_string(data.size()) +
                         ") does not match the number of projections (" + std::to_string(count) + ")")
                            .c_str());
                return data.attr("astype")(dt, "copy"_a = false);
            };
            if (!clip.is_none()) {
                if (nb::len(clip) != 2)
                    throw nb::value_error("clip must be a length-2 sequence");
                clip = input(clip).attr("astype")(dt, "copy"_a = false);
            }
            if (shifts.is_none()) {
                array zeros(dt, count);
                std::memset(zeros.mutable_data(), 0, zeros.nbytes());
                shifts = zeros;
            } else
                shifts = vector(shifts, "projection_shifts");
            return require(core().attr("_tomography_sart")(a.attr("astype")(dt, "copy"_a = false),
                                                           vector(ang, "theta"), shifts, image, clip,
                                                           relaxation, modern()),
                           "iradon_sart");
        },
        "radon_image"_a, "theta"_a = nb::none(), "image"_a = nb::none(), "projection_shifts"_a = nb::none(),
        "clip"_a = nb::none(), "relaxation"_a = .15, "dtype"_a = nb::none());
    t.def(
        "hough_line",
        [](Obj image, Obj theta) {
            auto a = input(image), ang = input(hough_angles(theta));
            auto h = nb::cast<array>(require(core().attr("hough_line_accumulate")(a, ang), "hough_line"));
            auto offset = h.shape(0) / 2;
            return nb::make_tuple(h, ang, linspace(-double(offset), double(offset), h.shape(0), true));
        },
        "image"_a, "theta"_a = nb::none());
    t.def(
        "hough_line_peaks",
        [](Obj h, Obj ang, Obj dist, int md, int ma, Obj threshold, double cap) {
            auto result = require(core().attr("hough_line_peak_indices")(
                                      h, ang, dist, md, std::min<int>(ma, int(nb::len(ang))), threshold),
                                  "hough_line_peaks");
            Obj votes = result[0], rows = result[1], cols = result[2];
            if (!nb::len(votes))
                return nb::make_tuple(array(dtype::of<double>(), 0), array(dtype::of<double>(), 0),
                                      array(dtype::of<double>(), 0));
            if (cap < nb::len(votes)) {
                auto order = top_order(votes, limit(cap, nb::len(votes)));
                votes = votes[order];
                rows = rows[order];
                cols = cols[order];
            }
            return nb::make_tuple(votes, ang[cols], dist[rows]);
        },
        "hspace"_a, "angles"_a, "dists"_a, "min_distance"_a = 9, "min_angle"_a = 10,
        "threshold"_a = nb::none(), "num_peaks"_a = double(INFINITY));
    t.def(
        "hough_circle",
        [](Obj image, Obj radius, bool normalize, bool full) {
            auto radii = input(radius).attr("reshape")(-1).attr("tolist")();
            return require(core().attr("hough_circle_accumulate")(image, radii, normalize, full),
                           "hough_circle");
        },
        "image"_a, "radius"_a, "normalize"_a = true, "full_output"_a = false);
    t.def(
        "hough_ellipse",
        [](Obj image, int threshold, double accuracy, int min, Obj max) {
            return require(core().attr("hough_ellipse_bounded")(image, threshold, accuracy, min, max),
                           "hough_ellipse");
        },
        "image"_a, "threshold"_a = 4, "accuracy"_a = 1, "min_size"_a = 4, "max_size"_a = nb::none());
    t.def(
        "probabilistic_hough_line",
        [](Obj image, int threshold, int length, int gap, Obj theta, Obj rng) {
            if (threshold < 1 || threshold > 4096 || length < 0 || length > 256 || gap < 0 || gap > 256)
                throw nb::value_error("unsupported threshold, line_length or line_gap");
            auto count =
                require(core().attr("probabilistic_hough_foreground")(image), "probabilistic_hough_line");
            auto ang = input(hough_angles(theta));
            core().attr("probabilistic_hough_check_theta")(ang);
            auto radians = real_points(ang);
            if (radians.ndim() != 1 || radians.size() > 256 ||
                !std::all_of(radians.data(), radians.data() + radians.size(),
                             [](double v) { return std::isfinite(v); }))
                throw nb::value_error("probabilistic_hough_line requires finite theta");
            auto permutation = alloc_c_array<Py_ssize_t>({index(count)});
            std::iota(permutation.mutable_data(), permutation.mutable_data() + permutation.size(), 0);
            // PCG64 owns NumPy seed expansion and external Generator state. Draw
            // through the bit-generator C API to preserve its permutation order.
            Obj generator = nb::hasattr(rng, "bit_generator")
                                ? Obj(rng.attr("bit_generator"))
                                : nb::module_::import_("numpy.random").attr("PCG64")(rng);
            if (!nb::isinstance(generator, nb::module_::import_("numpy.random").attr("PCG64")))
                throw nb::type_error("expected an integer seed or a PCG64 Generator");
            Obj capsule = generator.attr("capsule"), lock = generator.attr("lock");
            auto state = static_cast<bitgen_t*>(PyCapsule_GetPointer(capsule.ptr(), "BitGenerator"));
            if (!state)
                throw nb::python_error();
            lock.attr("acquire")();
            for (Py_ssize_t i = permutation.size() - 1; i > 0; --i) {
                uint32_t mask = uint32_t(i);
                for (int shift = 1; shift < 32; shift *= 2)
                    mask |= mask >> shift;
                uint32_t j;
                do {
                    j = state->next_uint32(state->state) & mask;
                } while (j > i);
                std::swap(permutation.mutable_data()[i], permutation.mutable_data()[j]);
            }
            lock.attr("release")();
            auto c = alloc_c_array<double>({radians.size()}), sn = alloc_c_array<double>({radians.size()});
            for (Py_ssize_t i = 0; i < radians.size(); ++i) {
                c.mutable_data()[i] = std::cos(radians.data()[i]);
                sn.mutable_data()[i] = std::sin(radians.data()[i]);
            }
            return require(core().attr("probabilistic_hough_line_ordered")(image, c, sn, permutation,
                                                                           threshold, length, gap),
                           "probabilistic_hough_line");
        },
        "image"_a, "threshold"_a = 10, "line_length"_a = 50, "line_gap"_a = 10, "theta"_a = nb::none(),
        "rng"_a = nb::none());
    t.def(
        "hough_circle_peaks",
        [](Obj h, Obj radii, int dx, int dy, Obj threshold, double per, double total, bool normalize) {
            auto r = as_c_array<Py_ssize_t>(input(radii));
            auto spaces = input(h);
            if (r.ndim() != 1 || spaces.ndim() != 3 || spaces.shape(0) != r.size())
                throw nb::value_error("one radius per Hough plane required");
            core().attr("hough_circle_peak_check_radii")(r);
            auto planes = require(core().attr("hough_circle_peak_indices")(spaces, dx, dy, threshold),
                                  "hough_circle_peaks");
            nb::list votes, x, y, radius, score;
            for (Py_ssize_t i = 0; i < r.size(); ++i) {
                Obj plane = planes[i], v = plane[0], px = plane[1], py = plane[2];
                if (r.data()[i] <= 0)
                    throw nb::value_error("expected positive radii");
                if (per < nb::len(v)) {
                    auto indices = top_order(v, limit(per, nb::len(v)));
                    v = v[indices];
                    px = px[indices];
                    py = py[indices];
                }
                for (size_t j = 0; j < nb::len(v); ++j) {
                    votes.append(v[j]);
                    x.append(px[j]);
                    y.append(py[j]);
                    radius.append(r[i]);
                    score.append(number(v[j]) / (normalize ? r.data()[i] : 1));
                }
            }
            auto order = as_c_array<Py_ssize_t>(top_order(as_array(score), nb::len(score)));
            auto count = limit(total, order.size());
            nb::list keep;
            std::vector<std::pair<Py_ssize_t, Py_ssize_t>> centers;
            for (Py_ssize_t i = 0; i < order.size() && centers.size() < size_t(count); ++i) {
                auto j = order.data()[i], cx = index(x[j]), cy = index(y[j]);
                if ((dx != 1 || dy != 1) && std::any_of(centers.begin(), centers.end(), [&](auto p) {
                        return std::abs(p.first - cx) <= dx && std::abs(p.second - cy) <= dy;
                    }))
                    continue;
                keep.append(j);
                centers.emplace_back(cx, cy);
            }
            return nb::make_tuple(as_array(votes)[keep], as_array(x)[keep], as_array(y)[keep],
                                  as_array(radius)[keep]);
        },
        "hspaces"_a, "radii"_a, "min_xdistance"_a = 1, "min_ydistance"_a = 1, "threshold"_a = nb::none(),
        "num_peaks"_a = double(INFINITY), "total_num_peaks"_a = double(INFINITY), "normalize"_a = false);
}
} // namespace transform_api
