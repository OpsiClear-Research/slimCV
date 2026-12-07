#include "bind_api_feature.hpp"

namespace slimcv::feature_api {
std::vector<array> image_derivatives(array image, int mode, double cval);
namespace {
array gray2d(object image) {
    auto a = image_array(image);
    rank(a, 2);
    a = sb::as_array(a.attr("squeeze")());
    rank(a, 2);
    return floating(a);
}
struct Brief {
    int descriptor_size, patch_size;
    std::string mode;
    object sigma, rng, mask = nb::none(), descriptors = nb::none();
    Brief(int size, int patch, object method, object smoothing, object seed)
        : descriptor_size(size), patch_size(patch), mode(nb::cast<std::string>(method.attr("lower")())),
          sigma(smoothing) {
        if (mode != "normal" && mode != "uniform")
            throw nb::value_error("`mode` must be 'normal' or 'uniform'.");
        auto random = np().attr("random");
        if (nb::isinstance(seed, random.attr("Generator"))) {
            auto bits = seed.attr("bit_generator");
            auto seq = nb::getattr(bits, "seed_seq", bits.attr("_seed_seq"));
            seed = nb::borrow<object>((PyObject *)Py_TYPE(bits.ptr()))(at(seq.attr("spawn")(1), 0));
        }
        rng = random.attr("default_rng")(seed);
    }
    void extract(object image, object keypoints) {
        auto a = gray2d(image);
        auto n = np();
        auto k = image_array(keypoints);
        auto random = nb::module_::import_("copy").attr("deepcopy")(rng);
        auto smooth = core().attr("filters").attr("gaussian")(a, "sigma"_a = sigma, "mode"_a = "reflect");
        int d = patch_size / 2, low = int(std::floor(-(double(patch_size) - 2) / 2));
        Py_ssize_t width = descriptor_size;
        object first, second;
        if (mode == "normal") {
            auto offsets = (nb::float_(patch_size / 5.) * random.attr("standard_normal")(width * 8))
                               .attr("astype")("int32");
            offsets =
                offsets[n.attr("logical_and")(n.attr("less")(offsets, d), n.attr("greater")(offsets, low))];
            first = offsets[span(0, 2 * width, 1)].attr("reshape")(width, 2);
            second = offsets[span(2 * width, 4 * width, 1)].attr("reshape")(width, 2);
        } else if (mode == "uniform") {
            auto offsets =
                random.attr("integers")(low, d + 1, nb::make_tuple(2 * width, 2)).attr("astype")("int32");
            first = offsets[span(0, width, 1)];
            second = offsets[span(width, 2 * width, 1)];
        } else {
            PyErr_SetString(PyExc_UnboundLocalError,
                            "cannot access local variable 'pos1' where it is not associated with a value");
            throw nb::python_error();
        }
        auto row = column(k, 0), col = column(k, 1);
        mask = n.attr("greater")(row, d - 1) & n.attr("less")(row, a.shape(0) - d + 1) &
               n.attr("greater")(col, d - 1) & n.attr("less")(col, a.shape(1) - d + 1);
        auto selected = n.attr("ascontiguousarray")(k[mask], "int64");
        descriptors = n.attr("zeros")(nb::make_tuple(nb::len(selected), width), "bool");
        core().attr("brief_sample")(packed(smooth), selected, first, second, descriptors);
    }
};
object censure_scales(array a, int low, int high, const std::string &mode, double threshold, double line) {
    auto n = np();
    list planes;
    std::vector<int> margins;
    object integral;
    if (mode == "dob")
        integral = n.attr("pad")(a.attr("cumsum")(0, "dtype"_a = "float64").attr("cumsum")(1),
                                 nb::make_tuple(nb::make_tuple(1, 0), nb::make_tuple(1, 0)));
    if ((mode == "star" && high > 12) || (mode == "octagon" && high > 11))
        throw nb::index_error("list index out of range");
    if (low < 1 || high <= low || int64_t(high) - low >= INT_MAX)
        throw nb::value_error("invalid CENSURE options");
    for (int scale = low; scale <= high; ++scale) {
        auto rows = a.shape(0), cols = a.shape(1);
        object layer;
        if (mode == "dob") {
            int border = 2 * scale;
            layer = n.attr("zeros")(a.attr("shape"));
            auto box = [&](int radius) {
                auto roi = [&](int r, int c) -> object {
                    return integral[nb::make_tuple(span(border + r, rows - border + r, 1),
                                                   span(border + c, cols - border + c, 1))];
                };
                return roi(radius + 1, radius + 1) + roi(-radius, -radius) - roi(radius + 1, -radius) -
                       roi(-radius, radius + 1);
            };
            double outer = 1. / (12. * scale * scale + 4. * scale), inner = 1. / std::pow(2. * scale + 1, 2);
            layer[nb::make_tuple(span(border, rows - border, 1), span(border, cols - border, 1))] =
                nb::float_(outer) * box(border) - nb::float_(inner + outer) * box(scale);
            margins.push_back(0);
        } else {
            constexpr int oct_outer[][2] = {{5, 2},   {5, 3},   {7, 3},   {9, 4},   {9, 7},  {13, 7},
                                            {15, 10}, {15, 11}, {15, 12}, {17, 13}, {17, 14}};
            constexpr int oct_inner[][2] = {{3, 0}, {3, 1}, {3, 2}, {5, 2}, {5, 3}, {5, 4},
                                            {5, 5}, {7, 5}, {7, 6}, {9, 6}, {9, 7}};
            constexpr int stars[][2] = {{2, 1},   {4, 2},   {6, 3},   {8, 4},   {12, 6},  {16, 8},
                                        {22, 11}, {32, 16}, {46, 23}, {64, 32}, {90, 45}, {128, 64}};
            auto m = core().attr("morphology");
            object outer, inner;
            if (mode == "star") {
                outer = m.attr("star")(stars[scale - 1][0]);
                inner = m.attr("star")(stars[scale - 1][1]);
            } else {
                auto o = oct_outer[scale - 1], i = oct_inner[scale - 1];
                outer = m.attr("octagon")(o[0], o[1]);
                inner = m.attr("octagon")(i[0], i[1]);
            }
            int radius = int(nb::len(outer)) / 2;
            margins.push_back(radius);
            inner = n.attr("pad")(inner, radius - int(nb::len(inner)) / 2);
            double ow = 1. / real((outer - inner).attr("sum")()), iw = 1. / real(inner.attr("sum")());
            auto kernel = nb::float_(ow) * outer - nb::float_(iw + ow) * inner;
            auto pad = n.attr("pad")(a, radius, "symmetric");
            layer = n.attr("zeros")(a.attr("shape"));
            for (auto pos : n.attr("argwhere")(kernel)) {
                int r = nb::cast<int>(at(pos, 0)), c = nb::cast<int>(at(pos, 1));
                object part = pad[nb::make_tuple(span(r, rows + r, 1), span(c, cols + c, 1))];
                n.attr("add")(layer,
                              part.attr("astype")("float64", "copy"_a = false) * kernel[nb::make_tuple(r, c)],
                              "out"_a = layer);
            }
            layer = layer.attr("astype")(a.dtype());
        }
        planes.append(layer);
    }
    list groups;
    auto cube = n.attr("stack")(planes, "axis"_a = 2);
    auto padded = n.attr("pad")(cube, 1, "edge");
    for (int i = 1; i < high - low; ++i) {
        object v = at(planes, i);
        auto least = n.attr("ones")(a.attr("shape"), "bool"), most = least.attr("copy")();
        for (int y = 0; y < 3; ++y)
            for (int x = 0; x < 3; ++x)
                for (int k = i; k <= i + 2; ++k) {
                    object other =
                        padded[nb::make_tuple(span(y, y + a.shape(0), 1), span(x, x + a.shape(1), 1), k)];
                    least = least & n.attr("less_equal")(v, other);
                    most = most & n.attr("greater_equal")(v, other);
                }
        auto h = core().attr("feature").attr("structure_tensor")(a, 1. + (low + i - 1) / 3.);
        auto rr = at(h, 0), rc = at(h, 1), cc = at(h, 2);
        auto keep = (least | most) & n.attr("greater_equal")(v, threshold) &
                    n.attr("logical_not")(
                        n.attr("greater")(n.attr("square")(rr + cc), nb::float_(line) * (rr * cc - rc * rc)));
        int b = margins[i];
        if (b) {
            auto row = n.attr("arange")(a.shape(0)), col = n.attr("arange")(a.shape(1));
            auto y = n.attr("greater_equal")(row, b) & n.attr("less_equal")(row, a.shape(0) - b);
            auto x = n.attr("greater_equal")(col, b) & n.attr("less_equal")(col, a.shape(1) - b);
            keep = keep & y[nb::make_tuple(all(), nb::none())] & x;
        }
        groups.append(keep);
    }
    auto indexes = n.attr("nonzero")(n.attr("stack")(groups, "axis"_a = 2));
    return nb::make_tuple(n.attr("column_stack")(nb::make_tuple(at(indexes, 0), at(indexes, 1))),
                          at(indexes, 2) + nb::int_(low + 1));
}
struct Censure {
    int min_scale, max_scale;
    std::string mode;
    double non_max_threshold, line_threshold;
    object keypoints = nb::none(), scales = nb::none();
    Censure(int lo, int hi, std::string m, double t, double line)
        : min_scale(lo), max_scale(hi), mode(m), non_max_threshold(t), line_threshold(line) {
        std::transform(mode.begin(), mode.end(), mode.begin(),
                       [](unsigned char c) { return char(std::tolower(c)); });
        if (mode != "dob" && mode != "star" && mode != "octagon")
            throw nb::value_error("`mode` must be one of 'DoB', 'Octagon', 'STAR'.");
        if (lo < 1 || int64_t(hi) - lo < 2)
            throw nb::value_error("The scales must be >= 1 and the number of scales should be >= 3.");
    }
    void detect(object im) {
        auto a = gray2d(im);
        if (mode == "dob" && std::min(a.shape(0), a.shape(1)) <= 4LL * max_scale)
            throw nb::value_error("CENSURE DoB image is too small for max_scale");
        object result = nb::none();
        if (min_scale >= 1 &&
            max_scale <= (mode == "dob"    ? 64
                          : mode == "star" ? 12
                                           : 11) &&
            std::isfinite(non_max_threshold) && std::abs(line_threshold) <= 1e12 &&
            a.size() <= 8 * 1024 * 1024 && a.shape(0) <= 32768 && a.shape(1) <= 32768)
            result = core().attr("censure_detect")(packed(a), min_scale, max_scale,
                                                   choice(mode, {"dob", "octagon", "star"}),
                                                   non_max_threshold, line_threshold);
        if (result.is_none())
            result = censure_scales(a, min_scale, max_scale, mode, non_max_threshold, line_threshold);
        keypoints = at(result, 0);
        scales = at(result, 1);
    }
};
struct Cascade {
    object model;
    Cascade(object path, double eps) {
        load(path, eps);
    }
    void load(object path, double eps) {
        auto xml = nb::hasattr(path, "read")
                       ? path.attr("read")()
                       : nb::module_::import_("pathlib").attr("Path")(path).attr("read_bytes")();
        if (PyUnicode_Check(xml.ptr()))
            xml = xml.attr("encode")("utf-8");
        auto c = core();
        try {
            try {
                model = c.attr("_CascadeModel")(xml, float(eps));
            } catch (nb::python_error &e) {
                if (!e.matches(c.attr("_CascadeXmlError")))
                    throw;
                auto et = nb::module_::import_("xml.etree.ElementTree");
                model = c.attr("_CascadeModel")(et.attr("tostring")(et.attr("fromstring")(xml)), float(eps));
            }
        } catch (nb::python_error &e) {
            if (e.matches(PyExc_ValueError) &&
                nb::cast<std::string>(nb::str(e.value())).starts_with("Missing cascade element:"))
                throw nb::attribute_error("'NoneType' object has no attribute 'text'");
            throw;
        }
    }
    object factors(object lo, object hi, double step) const {
        auto n = np();
        auto a = n.attr("array")(lo, "float32"), b = n.attr("array")(hi, "float32");
        auto log = nb::module_::import_("math").attr("log");
        double lower = 0, upper = infinity;
        int i = 0;
        for (auto name : {"window_height", "window_width"}) {
            double size = real(model.attr(name));
            upper = std::min(upper, real(log(real(at(b, i)) / size, step)));
            lower = std::max(lower, real(log(real(at(a, i)) / size, step)));
            ++i;
        }
        return n.attr("power")(step, n.attr("arange")(lower, upper), "dtype"_a = "float32");
    }
    object integral(object input) const {
        auto a = image_array(input);
        if (a.ndim() > 2) {
            if (a.shape(a.ndim() - 1) != 3)
                throw nb::value_error(("the input array must have size 3 along `channel_axis`, got " +
                                       nb::cast<std::string>(nb::str(object(a.attr("shape")))))
                                          .c_str());
            a = floating(a);
            a = sb::as_array(
                np().attr("matmul")(a, np().attr("array")(nb::make_tuple(.2125, .7154, .0721), a.dtype())));
        }
        object img = a, dtype = a.dtype().kind() == 'f' ? np().attr("promote_types")(a.dtype(), "float64")
                                                        : object(nb::none());
        for (int i = 0; i < a.ndim(); ++i)
            img = img.attr("cumsum")("axis"_a = i, "dtype"_a = dtype);
        return np().attr("ascontiguousarray")(img, "float32");
    }
    object detect(object im, object factor, object step, object lo, object hi, int neighbors,
                  double threshold) {
        float scale = float(real(factor)), ratio = float(real(step));
        auto ii = sb::as_array(integral(im));
        if (ii.ndim() != 2)
            throw nb::value_error(
                ("Buffer has wrong number of dimensions (expected 2, got " + std::to_string(ii.ndim()) + ")")
                    .c_str());
        return model.attr("detect")(ii, factors(lo, hi, scale), ratio, neighbors, float(threshold));
    }
};
template <class T> object thin(array smooth, object mask, double low, double high, bool quantile) {
    auto n = np();
    auto d = image_derivatives(smooth, 0, 0);
    auto m = sb::as_c_array<T>(n.attr("sqrt")(d[0] * d[0] + d[1] * d[1]));
    auto dy = sb::as_c_array<T>(d[0]), dx = sb::as_c_array<T>(d[1]);
    if (quantile) {
        auto t = n.attr("percentile")(m, nb::make_tuple(100 * low, 100 * high));
        low = real(at(t, 0));
        high = real(at(t, 1));
    } else
        high = T(high);
    low = float(low) == 0 ? 1e-14f : float(low);
    auto rows = m.shape(0), cols = m.shape(1);
    auto out = sb::as_c_array<bool>(n.attr("zeros")(m.attr("shape"), "bool"));
    std::vector<uint8_t> weak(m.size());
    std::vector<Py_ssize_t> stack;
    const bool *valid = mask.is_none() ? nullptr : static_cast<const bool *>(sb::as_array(mask).data());
    for (Py_ssize_t y = 1; y + 1 < rows; ++y)
        for (Py_ssize_t x = 1; x + 1 < cols; ++x) {
            auto i = y * cols + x;
            if (!(m.data()[i] >= low && m.data()[i] > 0))
                continue;
            bool ok = true;
            if (valid)
                for (int r = -1; r <= 1; ++r)
                    for (int c = -1; c <= 1; ++c)
                        ok &= valid[i + r * cols + c];
            if (!ok)
                continue;
            T v = dy.data()[i], h = dx.data()[i], av = std::abs(v), ah = std::abs(h);
            bool same = (v >= 0 && h >= 0) || (v <= 0 && h <= 0), vertical = same ? av > ah : av >= ah;
            T w = vertical ? ah / av : av / ah;
            auto diagonal = (same ? cols : -cols) + 1, axis = vertical ? (same ? cols : -cols) : 1;
            auto sample = [&](int sign) {
                return double(T(w * m.data()[i + sign * diagonal])) +
                       (1. - double(w)) * m.data()[i + sign * axis];
            };
            if (sample(1) <= m.data()[i] && sample(-1) <= m.data()[i]) {
                weak[i] = 1;
                if (m.data()[i] >= high) {
                    stack.push_back(i);
                    out.mutable_data()[i] = true;
                }
            }
        }
    while (!stack.empty()) {
        auto i = stack.back();
        stack.pop_back();
        for (int r = -1; r <= 1; ++r)
            for (int c = -1; c <= 1; ++c) {
                auto j = i + r * cols + c;
                if (weak[j] && !out.data()[j]) {
                    out.mutable_data()[j] = true;
                    stack.push_back(j);
                }
            }
    }
    return out;
}
object canny(object image, object sigma, object lo, object hi, object mask, bool quantile, object mode,
             double cval) {
    auto a = packed(image);
    auto n = np();
    if (a.dtype().char_() == 'g') {
        PyErr_SetObject(PyExc_KeyError, a.dtype().attr("type").ptr());
        throw nb::python_error();
    }
    if ((a.dtype().kind() == 'i' || a.dtype().kind() == 'u') && a.itemsize() == 8)
        throw nb::value_error("64-bit integer images are not supported");
    rank(a, 2);
    double divisor = (a.dtype().kind() == 'i' || a.dtype().kind() == 'u') && !quantile
                         ? real(n.attr("iinfo")(a.dtype()).attr("max"))
                         : 1;
    double low = lo.is_none() ? .1 : real(lo) / divisor, high = hi.is_none() ? .2 : real(hi) / divisor;
    if (quantile && (!(low >= 0 && low <= 1) || !(high >= 0 && high <= 1)))
        throw nb::value_error("Quantile thresholds must be between 0 and 1.");
    if (high < low)
        throw nb::value_error("low_threshold should be lower then high_threshold");
    if (!mask.is_none()) {
        mask = contiguous(image_array(mask), NPY_BOOL);
        if (!mask.attr("shape").equal(a.attr("shape"))) {
            auto tmp = n.attr("zeros_like")(a);
            tmp[mask] = a[mask];
        }
    }
    if (truth(n.attr("isscalar")(sigma)) && real(sigma) >= 0 && real(sigma) < 16.125) {
        auto w = real(sigma) > 1e-15 ? weights(sigma, 4) : n.attr("empty")(0, "float64");
        auto result = core().attr("canny_native")(a, mask, w, border(mode), cval, low, high, quantile, true,
                                                  nb::cast<std::string>(mode) == "constant");
        if (!result.is_none())
            return result;
    }
    auto gray = floating(a);
    auto blur = [&](object v) {
        return core().attr("filters").attr("gaussian")(v, "sigma"_a = sigma, "mode"_a = mode, "cval"_a = cval,
                                                       "preserve_range"_a = true);
    };
    auto smooth = blur(mask.is_none() ? object(gray) : n.attr("where")(mask, gray, 0));
    if (!mask.is_none() || nb::cast<std::string>(mode) == "constant") {
        object effective = mask.is_none() ? n.attr("ones_like")(gray) : mask.attr("astype")(gray.dtype());
        smooth = smooth / (blur(effective) + n.attr("finfo")(gray.dtype()).attr("eps"));
    }
    return gray.dtype().num() == NPY_FLOAT ? thin<float>(sb::as_array(smooth), mask, low, high, quantile)
                                           : thin<double>(sb::as_array(smooth), mask, low, high, quantile);
}
object view(object a) {
    auto mv = nb::steal<object>(PyMemoryView_FromObject(a.ptr()));
    if (!mv.is_valid())
        throw nb::python_error();
    return np().attr("asarray")(mv);
}
template <class T> object fast_response(array image, int n, double threshold) {
    auto src = sb::as_c_array<T>(image);
    auto out = sb::as_c_array<T>(np().attr("zeros_like")(src));
    constexpr int dy[]{0, 1, 2, 3, 3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1};
    constexpr int dx[]{3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1, 0, 1, 2, 3};
    for (Py_ssize_t y = 3; y < src.shape(0) - 3; ++y)
        for (Py_ssize_t x = 3; x < src.shape(1) - 3; ++x) {
            T center = *src.data(y, x), hi = center + T(threshold), lo = center - T(threshold), score = 0;
            int signs[16], bright = 0, dark = 0;
            for (int j = 0; j < 16; ++j) {
                T val = *src.data(y + dy[j], x + dx[j]);
                signs[j] = val > hi ? 1 : val < lo ? -1 : 0;
                if (j % 4 == 0) {
                    bright += signs[j] > 0;
                    dark += signs[j] < 0;
                }
                score += std::abs(val - center);
            }
            if (n >= 12 && bright < 3 && dark < 3)
                continue;
            bright = dark = 0;
            for (int j = 0; j < 32; ++j) {
                bright = signs[j % 16] == 1 ? bright + 1 : 0;
                dark = signs[j % 16] == -1 ? dark + 1 : 0;
                if (bright >= n || dark >= n) {
                    *out.mutable_data(y, x) = score;
                    break;
                }
            }
        }
    return out;
}
template <class T> object orientation_moments(array image, array coords, array footprint) {
    auto src = sb::as_c_array<T>(image);
    auto k = sb::as_c_array<intptr_t>(coords);
    auto mask = sb::as_c_array<uint8_t>(footprint);
    if (k.ndim() != 2 || k.shape(1) != 2 || mask.ndim() != 2)
        throw nb::value_error("expected corner coordinate pairs and a 2D mask");
    auto out = sb::alloc_c_array<T>({k.shape(0)});
    for (Py_ssize_t i = 0; i < k.shape(0); ++i) {
        T m10 = 0, m01 = 0;
        auto row = *k.data(i, 0), col = *k.data(i, 1);
        for (Py_ssize_t j = 0; j < mask.shape(0); ++j) {
            auto dy = j - mask.shape(0) / 2;
            T sum = 0;
            if (row < -dy || row >= src.shape(0) - dy)
                continue;
            for (Py_ssize_t l = 0; l < mask.shape(1); ++l) {
                auto dx = l - mask.shape(1) / 2;
                if (!*mask.data(j, l) || col < -dx || col >= src.shape(1) - dx)
                    continue;
                T val = *src.data(row + dy, col + dx);
                sum += val;
                m10 += T(dx) * val;
            }
            m01 += T(dy) * sum;
        }
        out.mutable_data()[i] = T(std::atan2(double(m01), double(m10)));
    }
    return out;
}
object moravec(object im, int window) {
    auto a = packed(im);
    rank(a, 2);
    auto result = core().attr("corner_moravec_u8")(a, window);
    if (!result.is_none())
        return view(result);
    auto f = floating(a);
    auto data = sb::as_c_array<double>(f);
    auto out = sb::as_c_array<double>(np().attr("zeros")(a.attr("shape"), "float64"));
    if (window < 1)
        throw nb::value_error("window_size must be positive");
    for (Py_ssize_t y = 2LL * window; y < a.shape(0) - 2LL * window; ++y)
        for (Py_ssize_t x = 2LL * window; x < a.shape(1) - 2LL * window; ++x) {
            double best = infinity;
            for (int i = -window; i <= window; ++i)
                for (int j = -window; j <= window; ++j)
                    if (i && j) {
                        double sum = 0;
                        for (int v = -window; v <= window; ++v)
                            for (int u = -window; u <= window; ++u) {
                                double d = *data.data(y + v, x + u) - *data.data(y + v + i, x + u + j);
                                sum += d * d;
                            }
                        best = std::min(best, sum);
                    }
            *out.mutable_data(y, x) = best;
        }
    return view(out.attr("astype")(f.dtype(), "copy"_a = false));
}
} // namespace
void bind_detectors(nb::module_ &f) {
    auto none = nb::none();
    nb::class_<Brief>(f, "BRIEF")
        .def(nb::init<int, int, object, object, object>(), "descriptor_size"_a = 256, "patch_size"_a = 49,
             "mode"_a = "normal", "sigma"_a = 1, "rng"_a = 1)
        .def_rw("descriptor_size", &Brief::descriptor_size)
        .def_rw("patch_size", &Brief::patch_size)
        .def_rw("mode", &Brief::mode)
        .def_rw("sigma", &Brief::sigma)
        .def_rw("rng", &Brief::rng)
        .def_rw("mask", &Brief::mask)
        .def_rw("descriptors", &Brief::descriptors)
        .def("extract", &Brief::extract, "image"_a, "keypoints"_a);
    nb::class_<Censure>(f, "CENSURE")
        .def(nb::init<int, int, std::string, double, double>(), "min_scale"_a = 1, "max_scale"_a = 7,
             "mode"_a = "DoB", "non_max_threshold"_a = .15, "line_threshold"_a = 10)
        .def_rw("min_scale", &Censure::min_scale)
        .def_rw("max_scale", &Censure::max_scale)
        .def_rw("mode", &Censure::mode)
        .def_rw("non_max_threshold", &Censure::non_max_threshold)
        .def_rw("line_threshold", &Censure::line_threshold)
        .def_rw("keypoints", &Censure::keypoints)
        .def_rw("scales", &Censure::scales)
        .def("detect", &Censure::detect, "image"_a);
    auto cascade =
        nb::class_<Cascade>(f, "Cascade")
            .def(nb::init<object, double>(), "xml_file"_a, "eps"_a = 1e-5)
            .def("_load_xml", &Cascade::load, "xml_file"_a, "eps"_a = 1e-5)
            .def("_get_valid_scale_factors", &Cascade::factors, "min_size"_a, "max_size"_a, "scale_step"_a)
            .def("_get_contiguous_integral_image", &Cascade::integral, "img"_a)
            .def("detect_multi_scale", &Cascade::detect, "img"_a, "scale_factor"_a, "step_ratio"_a,
                 "min_size"_a, "max_size"_a, "min_neighbor_number"_a = 4,
                 "intersection_score_threshold"_a = .5);
    for (auto name :
         {"eps", "window_height", "window_width", "stages_number", "stumps_number", "features_number"})
        cascade.def_prop_rw(
            name, [name](Cascade &v) -> object { return v.model.attr(name); },
            [name](Cascade &v, object value) { v.model.attr(name) = value; });
    f.def("canny", &canny, "image"_a, "sigma"_a = 1., "low_threshold"_a = none, "high_threshold"_a = none,
          "mask"_a = none, "use_quantiles"_a = false, nb::kw_only(), "mode"_a = "constant", "cval"_a = 0.);
    f.def(
        "corner_fast",
        [](object image, int count, double t) {
            auto a = packed(image);
            auto r = core().attr("corner_fast_apply")(a, count, t);
            if (r.is_none()) {
                a = gray2d(a);
                r = a.dtype().num() == NPY_FLOAT ? fast_response<float>(a, count, t)
                                                 : fast_response<double>(a, count, t);
            }
            return view(owned(r, "corner_fast"));
        },
        "image"_a, "n"_a = 12, "threshold"_a = .15);
    f.def("corner_moravec", &moravec, "image"_a, "window_size"_a = 1);
    f.def(
        "corner_orientations",
        [](object im, object coords, object mask) {
            auto a = packed(im), k = contiguous(image_array(coords), NPY_INTP),
                 m = contiguous(image_array(mask), NPY_UINT8);
            auto r = core().attr("corner_orientations_apply")(a, k, m);
            if (r.is_none()) {
                a = gray2d(a);
                r = a.dtype().num() == NPY_FLOAT ? orientation_moments<float>(a, k, m)
                                                 : orientation_moments<double>(a, k, m);
            }
            return view(owned(r, "corner_orientations"));
        },
        "image"_a, "corners"_a, "mask"_a);
}
} // namespace slimcv::feature_api
