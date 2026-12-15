#include "bind_api_transform.hpp"
#include "bind_pixel_type.hpp"
#include "execution.hpp"
#include "hough_peaks_detail.hpp"
#include <numpy/random/bitgen.h>
#include "half.hpp"
#include <slimcv/hough_circle.hpp>
#include <slimcv/hough_circle_peaks.hpp>
#include <slimcv/hough_ellipse.hpp>
#include <slimcv/hough_line_peaks.hpp>
#include <slimcv/order_angles_golden_ratio.hpp>
#include <slimcv/probabilistic_hough_line.hpp>
#include <atomic>
#include <cfenv>
#include <cstring>
#include <limits>
#include <numeric>
#include <optional>
#include <type_traits>
#include <vector>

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
            auto h_arr = input(h);
            auto ang_arr = input(ang);
            auto dist_arr = input(dist);
            if (h_arr.ndim() != 2 || ang_arr.ndim() != 1 || dist_arr.ndim() != 1 ||
                h_arr.shape(0) != dist_arr.shape(0) || h_arr.shape(1) != ang_arr.shape(0))
                throw nb::value_error("hough_line_peaks accumulator shape and coordinate lengths differ");
            const Py_ssize_t acc_h = h_arr.shape(0);
            const Py_ssize_t acc_w = h_arr.shape(1);
            if (acc_h < 1 || acc_w < 1 || md < 0 || ma < 0)
                throw nb::value_error("hough_line_peaks shape or controls are invalid");
            const int ma_clamped = int(std::min<Py_ssize_t>(ma, acc_w));

            Obj votes, rows, cols;
            if (acc_h <= 1024 && acc_w <= 512 && acc_h * acc_w < 262144 && md <= 32 && ma_clamped <= 32 &&
                is_exact_ndarray(h_arr) && h_arr.dtype().equal(dtype::of<std::uint64_t>()) &&
                is_aligned_c(h_arr) && is_native_byteorder(h_arr) &&
                is_exact_ndarray(ang_arr) && ang_arr.dtype().equal(dtype::of<double>()) &&
                is_aligned_c(ang_arr) && is_native_byteorder(ang_arr) &&
                is_exact_ndarray(dist_arr) && dist_arr.dtype().equal(dtype::of<double>()) &&
                is_aligned_c(dist_arr) && is_native_byteorder(dist_arr)) {
                auto result = core().attr("hough_line_peak_indices")(h, ang, dist, md, ma_clamped, threshold);
                if (!result.is_none()) {
                    votes = result[0];
                    rows = result[1];
                    cols = result[2];
                }
            }
            if (votes.ptr() == nullptr) {
                auto h_c = as_c_array<std::uint64_t>(h_arr);
                auto ang_c = as_c_array<double>(ang_arr);
                auto dist_c = as_c_array<double>(dist_arr);
                for (Py_ssize_t i = 0; i < ang_c.size(); ++i) {
                    if (!std::isfinite(ang_c.data()[i]))
                        throw nb::value_error("hough_line_peaks requires finite angles");
                }
                for (Py_ssize_t i = 0; i < dist_c.size(); ++i) {
                    if (!std::isfinite(dist_c.data()[i]))
                        throw nb::value_error("hough_line_peaks requires finite dists");
                }
                std::optional<double> thr;
                if (!threshold.is_none()) {
                    const double v = number(threshold);
                    if (!std::isfinite(v) || v < 0.0)
                        throw nb::value_error("hough_line_peaks threshold must be finite and nonnegative");
                    thr = v;
                }
                const auto* data = h_c.data();
                const auto total_elems = static_cast<std::size_t>(acc_h) * static_cast<std::size_t>(acc_w);
                std::vector<slimcv::HoughLinePeak> peaks;
                {
                    nb::gil_scoped_release release;
                    const auto maximum = *std::max_element(data, data + total_elems);
                    const double level = thr.value_or(0.5 * double(maximum));
                    if (double(maximum) > level) {
                        peaks = slimcv::detail::hough_peaks::collect<slimcv::HoughLinePeak, 1024, std::size_t>(
                            data, total_elems, int(acc_h), int(acc_w), md, ma_clamped,
                            [level](std::uint64_t vote) { return double(vote) > level; });
                    }
                }
                const auto size = Py_ssize_t(peaks.size());
                array_t<std::uint64_t> v_arr(size);
                array_t<std::int32_t> r_arr(size), c_arr(size);
                auto* vp = v_arr.mutable_data();
                auto* rp = r_arr.mutable_data();
                auto* cp = c_arr.mutable_data();
                for (std::size_t i = 0; i < peaks.size(); ++i) {
                    vp[i] = peaks[i].votes;
                    rp[i] = peaks[i].distance;
                    cp[i] = peaks[i].angle;
                }
                votes = std::move(v_arr);
                rows = std::move(r_arr);
                cols = std::move(c_arr);
            }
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
            auto radii_obj = input(radius).attr("reshape")(-1).attr("tolist")();
            auto res = core().attr("hough_circle_accumulate")(image, radii_obj, normalize, full);
            if (!res.is_none())
                return res;
            auto img = input(image);
            if (!is_exact_ndarray(img) || img.ndim() != 2 || !(img.flags() & array::c_style) ||
                (!img.dtype().equal(dtype::of<bool>()) && !img.dtype().equal(dtype::of<std::uint8_t>())))
                throw nb::value_error("hough_circle requires an ordinary C-order Boolean or uint8 image");
            if (std::fegetround() != FE_TONEAREST)
                throw nb::value_error("hough_circle requires round-to-nearest");
            auto radii_vec = nb::cast<std::vector<int>>(radii_obj);
            const auto height = int(img.shape(0));
            const auto width = int(img.shape(1));
            const auto plane = slimcv::hough_circle_plane(height, width, radii_vec, full);
            if (!plane)
                throw nb::value_error("hough_circle: unsupported input");
            array_t<double> out({Py_ssize_t(radii_vec.size()), Py_ssize_t(plane->height), Py_ssize_t(plane->width)});
            check_array_storage(img);
            if (img.ndim() != 2 || img.shape(0) != height || img.shape(1) != width ||
                !(img.flags() & array::c_style) ||
                (!img.dtype().equal(dtype::of<bool>()) && !img.dtype().equal(dtype::of<std::uint8_t>())))
                throw nb::value_error("hough_circle image changed during output preparation");
            const auto* pixels = static_cast<const std::uint8_t*>(img.data());
            auto* accumulator = out.mutable_data();
            const auto output_count = static_cast<std::size_t>(out.size());
            {
                nb::gil_scoped_release release;
                slimcv::hough_circle_into(pixels, static_cast<std::size_t>(height) * width, height, width,
                    radii_vec, normalize, full, accumulator, output_count);
            }
            return Obj(std::move(out));
        },
        "image"_a, "radius"_a, "normalize"_a = true, "full_output"_a = false);
    t.def(
        "hough_ellipse",
        [](Obj image, int threshold, double accuracy, int min, Obj max) {
            auto res = core().attr("hough_ellipse_bounded")(image, threshold, accuracy, min, max);
            if (!res.is_none())
                return res;
            auto img = input(image);
            if (!is_exact_ndarray(img) || img.ndim() != 2 || !(img.flags() & array::c_style) ||
                (!img.dtype().equal(dtype::of<bool>()) && !img.dtype().equal(dtype::of<std::uint8_t>())))
                throw nb::value_error("hough_ellipse requires an ordinary C-order Boolean or uint8 image");
            if (threshold < 0 || !std::isfinite(accuracy) || accuracy <= 0.0 || min < 1 ||
                std::fegetround() != FE_TONEAREST)
                throw nb::value_error("hough_ellipse: unsupported parameters");
            std::optional<int> max_size;
            if (!max.is_none()) {
                const int m = nb::cast<int>(max);
                if (m < 1)
                    throw nb::value_error("hough_ellipse: max_size must be positive");
                max_size = m;
            }
            const int height = int(img.shape(0));
            const int width = int(img.shape(1));
            const auto* bytes = static_cast<const std::uint8_t*>(img.data());
            struct Pt { double row, column; };
            std::vector<Pt> points;
            for (int r = 0; r < height; ++r) {
                for (int c = 0; c < width; ++c) {
                    if (bytes[static_cast<std::size_t>(r) * width + c])
                        points.push_back({double(r), double(c)});
                }
            }
            if (points.empty()) {
                const Py_ssize_t empty_shape[]{0, 6};
                return Obj(empty_c_array<double>(empty_shape));
            }
            const int extent_val = std::min(height, width);
            const int half = extent_val / 2;
            const double minor_limit = max_size.value_or(half + (extent_val % 2 && half % 2));
            const double max_minor_squared = minor_limit * minor_limit;
            const double step = accuracy * accuracy;
            const double inv_step = 1.0 / step;
            const double min_size_squared = double(min) * double(min);
            const std::size_t edge_count = static_cast<std::size_t>(std::ceil((max_minor_squared + step) / step)) + 2;
            if (edge_count > 64 * 1024 * 1024)
                throw nb::value_error("hough_ellipse: histogram grid too large");
            std::vector<double> edges(edge_count);
            for (std::size_t i = 0; i < edge_count; ++i)
                edges[i] = double(i) * step;

            const std::size_t foreground = points.size();
            const std::size_t total_pairs = foreground * (foreground - 1) / 2;
            std::vector<slimcv::HoughEllipseDetection> detections;
            if (total_pairs > 0) {
                nb::gil_scoped_release release;
                const int workers = slimcv::detail::active_workers(total_pairs * foreground);
                std::vector<std::vector<slimcv::HoughEllipseDetection>> local_det(static_cast<std::size_t>(workers));
                constexpr double pi_val = 0x1.921fb54442d18p+1;
                slimcv::detail::partition(total_pairs, workers,
                    [&](std::size_t p_begin, std::size_t p_end, std::size_t worker) {
                        if (p_begin >= p_end) return;
                        std::vector<double> minor_squares(foreground);
                        std::vector<int> counts(edge_count, 0);
                        std::vector<std::size_t> touched(foreground);
                        auto& dest = local_det[worker];

                        std::size_t i = static_cast<std::size_t>(0.5 * (1.0 + std::sqrt(1.0 + 8.0 * double(p_begin))));
                        while (i * (i - 1) / 2 > p_begin) --i;
                        while ((i + 1) * i / 2 <= p_begin) ++i;
                        std::size_t j = p_begin - i * (i - 1) / 2;

                        for (std::size_t p = p_begin; p < p_end; ++p) {
                            const auto p1 = points[i];
                            const auto p2 = points[j];
                            const double pair_dx = p1.column - p2.column;
                            const double pair_dy = p1.row - p2.row;
                            const double pair_sq = pair_dx * pair_dx + pair_dy * pair_dy;
                            if (pair_sq > min_size_squared) {
                                double a = 0.5 * std::sqrt(pair_sq);
                                const double a_sq = a * a;
                                const double xc = 0.5 * (p1.column + p2.column);
                                const double yc = 0.5 * (p1.row + p2.row);
                                std::size_t accepted = 0;
                                for (std::size_t k = 0; k < foreground; ++k) {
                                    const auto p3 = points[k];
                                    const double center_dx = p3.column - xc;
                                    const double center_dy = p3.row - yc;
                                    const double d_sq = center_dx * center_dx + center_dy * center_dy;
                                    if (d_sq <= min_size_squared)
                                        continue;
                                    const double d = std::sqrt(d_sq);
                                    const double dx = p3.column - p1.column;
                                    const double dy = p3.row - p1.row;
                                    double cosine_squared = (a_sq + d * d - dx * dx - dy * dy) / (2 * a * d);
                                    cosine_squared *= cosine_squared;
                                    const double divisor = a_sq - d * d * cosine_squared;
                                    if (divisor > 0 && cosine_squared < 1) {
                                        const double b_squared = a_sq * d * d * (1 - cosine_squared) / divisor;
                                        if (b_squared <= max_minor_squared)
                                            minor_squares[accepted++] = b_squared;
                                    }
                                }
                                if (accepted) {
                                    const double end_val = *std::max_element(minor_squares.data(), minor_squares.data() + accepted);
                                    const auto bins = std::min(edge_count, std::size_t(std::ceil((end_val + step) / step)));
                                    if (bins >= 2) {
                                        const double last_edge = edges[bins - 1];
                                        const std::size_t last_bin = bins - 2;
                                        std::size_t touched_count = 0;
                                        for (std::size_t idx_v = 0; idx_v < accepted; ++idx_v) {
                                            const double val = minor_squares[idx_v];
                                            if (val >= 0.0 && val <= last_edge) {
                                                std::size_t bin_idx = static_cast<std::size_t>(val * inv_step);
                                                if (bin_idx > last_bin) bin_idx = last_bin;
                                                while (bin_idx + 1 < bins && val >= edges[bin_idx + 1]) ++bin_idx;
                                                while (bin_idx > 0 && val < edges[bin_idx]) --bin_idx;
                                                if (bin_idx > last_bin) bin_idx = last_bin;
                                                if (counts[bin_idx] == 0)
                                                    touched[touched_count++] = bin_idx;
                                                ++counts[bin_idx];
                                            }
                                        }
                                        int best_count = 0;
                                        std::size_t best_bin = 0;
                                        for (std::size_t idx_t = 0; idx_t < touched_count; ++idx_t) {
                                            const std::size_t b_idx = touched[idx_t];
                                            const int c_val = counts[b_idx];
                                            if (c_val > best_count || (c_val == best_count && b_idx < best_bin)) {
                                                best_count = c_val;
                                                best_bin = b_idx;
                                            }
                                            counts[b_idx] = 0;
                                        }
                                        if (best_count > threshold) {
                                            double b = std::sqrt(edges[best_bin]);
                                            double orientation = std::atan2(pair_dx, pair_dy);
                                            if (orientation != 0.0) {
                                                orientation = pi_val - orientation;
                                                if (orientation > pi_val) {
                                                    orientation -= pi_val / 2.0;
                                                    std::swap(a, b);
                                                }
                                            }
                                            dest.push_back({best_count, yc, xc, a, b, orientation});
                                        }
                                    }
                                }
                            }
                            if (++j == i) {
                                ++i;
                                j = 0;
                            }
                        }
                    });
                for (auto& chunk : local_det)
                    detections.insert(detections.end(), chunk.begin(), chunk.end());
            }
            using Record = slimcv::HoughEllipseDetection;
            static_assert(std::is_trivially_copyable_v<Record>);
            const auto fields = nb::make_tuple("accumulator", "yc", "xc", "a", "b", "orientation");
            const auto f64 = dtype::of<double>();
            const auto rec_dtype = dtype(nb::list(fields),
                nb::list(nb::make_tuple(dtype::of<std::intptr_t>(), f64, f64, f64, f64, f64)),
                nb::list(nb::make_tuple(offsetof(Record, accumulator), offsetof(Record, yc), offsetof(Record, xc),
                                        offsetof(Record, a), offsetof(Record, b), offsetof(Record, orientation))), sizeof(Record));
            const Py_ssize_t out_shape[]{Py_ssize_t(detections.size())};
            auto out_arr = empty_c_array(rec_dtype, out_shape, 1);
            if (!detections.empty())
                std::memcpy(out_arr.mutable_data(), detections.data(), detections.size() * sizeof(Record));
            return Obj(std::move(out_arr));
        },
        "image"_a, "threshold"_a = 4, "accuracy"_a = 1, "min_size"_a = 4, "max_size"_a = nb::none());
    t.def(
        "probabilistic_hough_line",
        [](Obj image, int threshold, int length, int gap, Obj theta, Obj rng) {
            if (threshold < 1 || length < 0 || gap < 0)
                throw nb::value_error("unsupported threshold, line_length or line_gap");
            auto img = input(image);
            if (!is_exact_ndarray(img) || img.ndim() != 2 || !is_aligned_c(img) ||
                has_metadata(img.dtype()) || !is_native_byteorder(img.dtype()) ||
                (!img.dtype().equal(dtype::of<bool>()) && !img.dtype().equal(dtype::of<std::uint8_t>())) ||
                img.shape(0) < 1 || img.shape(1) < 1)
                throw nb::value_error("probabilistic_hough_line requires an ordinary C-order byte mask");
            auto ang = input(hough_angles(theta));
            core().attr("probabilistic_hough_check_theta")(ang);
            auto radians = real_points(ang);
            if (radians.ndim() != 1 ||
                !std::all_of(radians.data(), radians.data() + radians.size(),
                             [](double v) { return std::isfinite(v); }))
                throw nb::value_error("probabilistic_hough_line requires finite theta");

            const bool bounded_core = img.shape(0) <= 256 && img.shape(1) <= 256 &&
                radians.size() <= 256 && threshold <= 4096 && length <= 256 && gap <= 256;
            Py_ssize_t fg_count = 0;
            bool use_core = false;
            if (bounded_core) {
                auto count_obj = core().attr("probabilistic_hough_foreground")(image);
                if (!count_obj.is_none()) {
                    fg_count = index(count_obj);
                    use_core = true;
                }
            }
            if (!use_core) {
                if (std::fegetround() != FE_TONEAREST)
                    throw nb::value_error("probabilistic_hough_line requires round-to-nearest");
                const auto* bytes = static_cast<const std::uint8_t*>(img.data());
                const auto total = img.size();
                for (Py_ssize_t i = 0; i < total; ++i)
                    fg_count += (bytes[i] != 0);
            }

            auto permutation = alloc_c_array<Py_ssize_t>({fg_count});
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
            if (use_core) {
                return require(core().attr("probabilistic_hough_line_ordered")(image, c, sn, permutation,
                                                                               threshold, length, gap),
                               "probabilistic_hough_line");
            }
            const auto* mask = static_cast<const std::uint8_t*>(img.data());
            const auto* cp = c.data();
            const auto* sp = sn.data();
            const auto* perm = permutation.data();
            const auto total_img = static_cast<std::size_t>(img.size());
            const int h_int = int(img.shape(0));
            const int w_int = int(img.shape(1));
            const auto angle_cnt = static_cast<std::size_t>(radians.size());
            const auto count_sz = static_cast<std::size_t>(fg_count);
            std::vector<slimcv::ProbabilisticHoughSegment> lines;
            {
                nb::gil_scoped_release release;
                lines = slimcv::probabilistic_hough_line_ordered(
                    mask, total_img, h_int, w_int, cp, sp, angle_cnt, perm, count_sz, threshold, length, gap);
            }
            nb::list result;
            for (const auto& line : lines)
                result.append(nb::make_tuple(nb::make_tuple(line.first.x, line.first.y),
                                             nb::make_tuple(line.second.x, line.second.y)));
            return Obj(std::move(result));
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
            for (Py_ssize_t i = 0; i < r.size(); ++i) {
                if (r.data()[i] <= 0)
                    throw nb::value_error("expected positive radii");
            }

            nb::list planes;
            bool used_core = false;
            if (spaces.shape(0) >= 1 && spaces.shape(0) <= 16 &&
                spaces.shape(1) >= 1 && spaces.shape(1) <= 256 &&
                spaces.shape(2) >= 1 && spaces.shape(2) <= 256 &&
                dx >= 0 && dx <= std::min<Py_ssize_t>(32, spaces.shape(2)) &&
                dy >= 0 && dy <= 32 &&
                is_exact_ndarray(spaces) && is_aligned_c(spaces) &&
                !has_metadata(spaces.dtype()) && is_native_byteorder(spaces.dtype()) &&
                spaces.dtype().equal(dtype::of<double>())) {
                auto res = core().attr("hough_circle_peak_indices")(spaces, dx, dy, threshold);
                if (!res.is_none()) {
                    planes = nb::cast<nb::list>(res);
                    used_core = true;
                }
            }
            if (!used_core) {
                auto spaces_f64 = as_c_array<double>(spaces);
                const Py_ssize_t count = spaces_f64.shape(0);
                const int height = int(spaces_f64.shape(1));
                const int width = int(spaces_f64.shape(2));
                if (count < 1 || height < 1 || width < 1 || dx < 0 || dx > width || dy < 0 ||
                    std::fegetround() != FE_TONEAREST)
                    throw nb::value_error("hough_circle_peaks: invalid plane shape or spacing");
                std::optional<double> thr;
                if (!threshold.is_none()) {
                    const double v = number(threshold);
                    if (!std::isfinite(v) || v < 0.0)
                        throw nb::value_error("hough_circle_peaks threshold must be finite and nonnegative");
                    thr = v;
                }
                const double* data = spaces_f64.data();
                const auto plane_size = static_cast<std::size_t>(height) * static_cast<std::size_t>(width);
                std::vector<std::vector<slimcv::HoughCirclePeak>> all_peaks(static_cast<std::size_t>(count));
                std::atomic<bool> valid{true};
                {
                    nb::gil_scoped_release release;
                    const int plane_workers = count > 1
                        ? slimcv::detail::active_workers(static_cast<std::size_t>(count) * plane_size)
                        : 1;
                    slimcv::detail::partition(static_cast<std::size_t>(count), plane_workers,
                        [&](std::size_t p_begin, std::size_t p_end, std::size_t) {
                            for (std::size_t idx = p_begin; idx < p_end; ++idx) {
                                if (!valid.load(std::memory_order_relaxed)) return;
                                const double* plane = data + idx * plane_size;
                                double maximum = 0.0;
                                for (std::size_t p = 0; p < plane_size; ++p) {
                                    const double vote = plane[p];
                                    if (!std::isfinite(vote) || vote < 0.0 ||
                                        (vote > 0.0 && vote < 2.0 * std::numeric_limits<double>::min())) {
                                        valid.store(false, std::memory_order_relaxed);
                                        return;
                                    }
                                    maximum = std::max(maximum, vote);
                                }
                                const double level = thr.value_or(0.5 * maximum);
                                if (maximum > level) {
                                    all_peaks[idx] = slimcv::detail::hough_peaks::collect<
                                        slimcv::HoughCirclePeak, 256, std::size_t>(
                                        plane, plane_size, height, width, dy, dx,
                                        [level](double vote) { return vote > level; });
                                }
                            }
                        });
                }
                if (!valid.load(std::memory_order_relaxed))
                    throw nb::value_error("hough_circle_peaks: unsupported input");
                for (const auto& p_vec : all_peaks) {
                    const auto sz = Py_ssize_t(p_vec.size());
                    array_t<double> intensity(sz);
                    array_t<std::intptr_t> px_arr(sz), py_arr(sz);
                    auto* idata = intensity.mutable_data();
                    auto* xdata = px_arr.mutable_data();
                    auto* ydata = py_arr.mutable_data();
                    for (Py_ssize_t k = 0; k < sz; ++k) {
                        idata[k] = p_vec[static_cast<std::size_t>(k)].vote;
                        xdata[k] = p_vec[static_cast<std::size_t>(k)].column;
                        ydata[k] = p_vec[static_cast<std::size_t>(k)].row;
                    }
                    planes.append(nb::make_tuple(std::move(intensity), std::move(px_arr), std::move(py_arr)));
                }
            }

            nb::list votes, x, y, radius, score;
            for (Py_ssize_t i = 0; i < r.size(); ++i) {
                Obj plane = planes[i], v = plane[0], px = plane[1], py = plane[2];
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
