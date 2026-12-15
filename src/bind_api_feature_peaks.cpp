#include "bind_api_feature.hpp"

namespace slimcv::feature_api {
object gaussian_laplace(array, object);
std::vector<array> image_derivatives(array, int, double);
namespace {
array peak_image(object im) {
    auto a = packed(im);
    if (a.dtype().char_() == 'g' && a.itemsize() == 8)
        throw std::runtime_error("array type dtype('float64') not supported");
    if (a.dtype().num() != NPY_UINT8 && a.dtype().num() != NPY_FLOAT && a.dtype().num() != NPY_DOUBLE)
        a = contiguous(a, NPY_DOUBLE);
    a = canonical(a);
    return a;
}
object separated(object coordinates, int distance, double p, double cap, bool inclusive) {
    const bool chebyshev = std::isinf(p);
    const bool powered = !chebyshev && p > 0;
    // Every int radius fits in double through p=32. Scale larger powers to avoid overflow.
    const bool scale = powered && p > 32 && distance > 1;
    const double limit = !powered ? distance : scale ? 1 : std::pow(distance, p);
    const auto rejects = [&](const auto &point, const auto &other) {
        double norm = 0;
        int nonzero = 0;
        bool boundary = false;
        for (Py_ssize_t axis = 0; axis < Py_ssize_t(nb::len(point)); ++axis) {
            const double delta = std::abs(real(at(point, axis)) - real(at(other, axis)));
            if (chebyshev || powered) {
                if (inclusive ? delta > distance : delta >= distance)
                    return false;
                if (chebyshev || delta == 0)
                    continue;
                // A finite norm with one full-radius component is on the
                // boundary only if every other component is exactly zero.
                ++nonzero;
                boundary |= delta == distance;
                if (boundary && nonzero > 1)
                    return false;
            }
            norm += std::pow(scale ? delta / distance : delta, p);
        }
        if (chebyshev)
            return true;
        if (!powered)
            norm = std::pow(norm, 1 / p);
        return inclusive ? norm <= limit : norm < limit;
    };
    list selected;
    for (auto point : coordinates) {
        if (double(nb::len(selected)) >= cap)
            break;
        bool keep = true;
        if (inclusive || distance > 1)
            for (auto other : selected)
                if (rejects(point, other)) {
                    keep = false;
                    break;
                }
        if (keep)
            selected.append(point);
    }
    return np().attr("array")(selected, "intp").attr("reshape")(-1, image_array(coordinates).shape(1));
}
void clear_borders(object field, const std::vector<int> &widths) {
    list sl;
    for (int width : widths) {
        if (width) {
            sl.append(nb::slice(0, width, 1));
            field[nb::tuple(sl)] = nb::int_(0);
            sl[nb::len(sl) - 1] = nb::slice(nb::int_(-width), nb::none(), nb::none());
            field[nb::tuple(sl)] = nb::int_(0);
            sl[nb::len(sl) - 1] = all();
        } else
            sl.append(all());
    }
}
object cross_filter(array field, bool erosion) {
    auto n = np();
    auto padded = n.attr("pad")(field, 1);
    auto result = field.attr("copy")();
    for (int axis = 0; axis < field.ndim(); ++axis)
        for (int offset : {-1, 1}) {
            list slices;
            for (int d = 0; d < field.ndim(); ++d) {
                int start = 1 + (axis == d ? offset : 0);
                slices.append(span(start, start + field.shape(d), 1));
            }
            result = n.attr(erosion ? "logical_and" : "logical_or")(result, padded[nb::tuple(slices)]);
        }
    return result;
}
object peaks(object im, int distance, object absolute, object relative, object exclude, bool indices,
             double cap, object footprint, object labels, double per_label, double p, bool corner) {
    auto a = packed(im);
    if (a.dtype().char_() == 'g')
        throw std::runtime_error("array type " + nb::cast<std::string>(nb::repr(a.dtype())) + " not supported");
    a = canonical(a);
    auto n = np();
    std::vector<int> widths;
    if (!PyLong_Check(exclude.ptr()) && !PyTuple_Check(exclude.ptr()))
        throw nb::type_error("`exclude_border` must be bool, int, or tuple with the same length as the "
                             "dimensionality of the image.");
    for (auto v : axes(exclude, int(a.ndim()),
                       "`exclude_border` should have the same length as the dimensionality of the image.")) {
        if (!PyLong_Check(v.ptr()))
            throw nb::value_error("`exclude_border`, when expressed as a tuple, must only contain ints.");
        int width = PyBool_Check(exclude.ptr()) ? (truth(v) ? distance : 0) : nb::cast<int>(v);
        if (width < 0)
            throw nb::value_error("exclude_border cannot be a negative value");
        widths.push_back(width);
    }
    if (!labels.is_none()) {
        labels = canonical(
            packed(image_array(labels).attr("astype")("intp", "casting"_a = "safe", "copy"_a = false)));
        if (!labels.attr("shape").equal(a.attr("shape")))
            throw nb::value_error("labels must have the same shape as image");
    }
    if (a.ndim() == 2 && a.size() && a.size() <= 16777216 && a.shape(0) <= 65536 && a.shape(1) <= 65536 &&
        (a.dtype().num() == NPY_UINT8 || a.dtype().num() == NPY_FLOAT || a.dtype().num() == NPY_DOUBLE) &&
        !(a.dtype().num() == NPY_UINT8 && PyLong_Check(relative.ptr())) && p >= 1 &&
        (p <= 32 || std::isinf(p)) && footprint.is_none() && distance >= 1 && distance <= 8) {
        auto out = core().attr("peak_local_max_2d")(
            a, labels, distance, absolute, relative, widths, int64_t(std::clamp(cap, 0., 2147483648.)),
            int64_t(std::clamp(per_label, 0., 2147483648.)),
            std::isinf(p) ? 0
            : p == 1      ? 1
            : p == 2      ? 2
                          : 3,
            corner, indices, nb::cast<std::string>(n.attr("__version__"))[0] == '1', p);
        if (!out.is_none())
            return out;
    }
    if (distance < 0)
        throw nb::value_error("min_distance must be nonnegative");
    if (footprint.is_none() && distance < 1)
        warn("When min_distance < 1, peak_local_max acts as finding image > max(threshold_abs, threshold_rel "
             "* max(image)).",
             PyExc_RuntimeWarning);
    if (footprint.is_none())
        footprint = n.attr("ones")(std::vector<Py_ssize_t>(a.ndim(), 2LL * distance + 1), "bool");
    auto fp = image_array(footprint);
    if (fp.ndim() != a.ndim())
        throw std::runtime_error("footprint array has incorrect shape");
    object threshold = absolute.is_none() ? a.attr("min")() : absolute;
    if (!relative.is_none())
        threshold = n.attr("maximum")(threshold, relative * a.attr("max")());
    auto offsets = n.attr("argwhere")(fp);
    if (!nb::len(offsets))
        throw nb::value_error("All-zero footprint is not supported.");
    list groups, accepted;
    object cropped_labels;
    if (labels.is_none())
        groups.append(nb::none());
    else {
        cropped_labels = labels.attr("copy")();
        clear_borders(cropped_labels, widths);
        for (auto label : n.attr("unique")(cropped_labels))
            if (real(label) > 0)
                groups.append(label);
    }
    for (auto label : groups) {
        array local = a;
        object region, origin;
        if (!label.is_none()) {
            auto points = n.attr("argwhere")(n.attr("equal")(cropped_labels, label));
            origin = points.attr("min")(0);
            auto end = points.attr("max")(0) + nb::int_(1);
            list slices;
            for (int j = 0; j < a.ndim(); ++j)
                slices.append(nb::slice(at(origin, j), at(end, j), nb::none()));
            region = n.attr("equal")(labels[nb::tuple(slices)], label);
            object floor = n.attr(a.dtype().kind() == 'f' ? "finfo" : "iinfo")(a.dtype()).attr("min");
            local = image_array(n.attr("where")(region, a[nb::tuple(slices)], floor));
        }
        auto mask = n.attr("ones")(local.attr("shape"), "bool");
        if (fp.size() > 1 && local.size() > 1) {
            std::vector<std::vector<Py_ssize_t>> padding;
            for (int j = 0; j < a.ndim(); ++j)
                padding.push_back({fp.shape(j) / 2, fp.shape(j) - 1 - fp.shape(j) / 2});
            auto pad = n.attr("pad")(local, padding, "edge");
            object maximum;
            for (auto offset : offsets) {
                list slices;
                for (int j = 0; j < a.ndim(); ++j) {
                    auto start = nb::cast<Py_ssize_t>(at(offset, j));
                    slices.append(span(start, start + local.shape(j), 1));
                }
                object plane = pad[nb::tuple(slices)];
                maximum = maximum.is_valid() ? n.attr("maximum")(maximum, plane) : plane;
            }
            mask = n.attr("equal")(local, maximum);
            if (truth((label.is_none() ? mask : object(mask[region])).attr("all")())) {
                if (label.is_none())
                    mask.attr("fill")(false);
                else
                    mask = region ^ cross_filter(image_array(cross_filter(image_array(region), true)), false);
            }
        }
        mask = mask & n.attr("greater")(local, threshold);
        if (label.is_none())
            clear_borders(mask, widths);
        auto coords = n.attr("argwhere")(mask);
        auto sorted = coords[n.attr("argsort")(n.attr("negative")(local[mask]), "kind"_a = "stable")];
        auto chosen = separated(sorted, distance, corner ? infinity : p,
                                label.is_none() ? (corner ? infinity : cap) : per_label, false);
        if (!label.is_none())
            chosen = chosen + origin;
        accepted.append(chosen);
    }
    auto coords =
        nb::len(accepted) ? n.attr("vstack")(accepted) : n.attr("empty")(nb::make_tuple(0, 2), "intp");
    if (corner)
        coords = separated(coords, distance, p, cap, true);
    else if (double(nb::len(coords)) > cap) {
        auto grid = n.attr("zeros")(a.attr("shape"), "bool");
        grid[nb::tuple(object(coords.attr("T")))] = nb::bool_(true);
        coords = n.attr("argwhere")(grid);
        coords = coords[n.attr("argsort")(n.attr("negative")(a[grid]), "kind"_a = "stable")];
        coords = separated(coords, distance, p, cap, false);
    }
    if (indices)
        return coords;
    auto mask = n.attr("zeros")(a.attr("shape"), "bool");
    mask[nb::tuple(object(coords.attr("T")))] = nb::bool_(true);
    return mask;
}
// For equal F-distribution degrees of freedom the transformed variable is
// Beta(a,a). Invert its regularized incomplete beta by bisection.
double beta_fraction(double a, double x) {
    double d = 1 / (1 - 2 * a * x / (a + 1)), c = 1, h = d;
    for (int m = 1; m <= 256; ++m) {
        for (double term : {m * (a - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
                            -(a + m) * (2 * a + m) * x / ((a + 2 * m) * (a + 2 * m + 1))}) {
            d = 1 + term * d;
            if (std::abs(d) < 1e-300)
                d = 1e-300;
            c = 1 + term / c;
            if (std::abs(c) < 1e-300)
                c = 1e-300;
            d = 1 / d;
            h *= d * c;
        }
        if (std::abs(d * c - 1) < 3e-15)
            break;
    }
    return h * std::exp(std::lgamma(2 * a) - 2 * std::lgamma(a) + a * (std::log(x) + std::log1p(-x))) / a;
}
object subpix(object image, object corners, int window, double alpha) {
    auto a = peak_image(image);
    rank(a, 2);
    if (window < 2 || window > 46340 || !(alpha > 0 && alpha < 1))
        throw nb::value_error("invalid corner_subpix window or alpha");
    double lo = 0, hi = .5, q = std::min(alpha, 1 - alpha), a_beta = (double(window) * window - 2) / 2;
    for (int i = 0; i < 64; ++i) {
        double x = (lo + hi) / 2;
        if (beta_fraction(a_beta, x) < q)
            lo = x;
        else
            hi = x;
    }
    double edge = hi / (1 - hi);
    if (alpha < .5)
        edge = 1 / edge;
    auto n = np();
    auto coordinates = image_array(corners);
    array points = coordinates;
    if (coordinates.dtype().kind() != 'i' && coordinates.dtype().kind() != 'u') {
        auto rounded = n.attr("rint")(coordinates);
        if (!truth(n.attr("allclose")(coordinates, rounded, "rtol"_a = 0., "atol"_a = .001)))
            throw nb::value_error("Integer argument required but received noninteger corner coordinates");
        points = image_array(rounded);
    }
    points = contiguous(points, NPY_INT64);
    if (points.ndim() != 2 || points.shape(1) != 2)
        throw nb::value_error("expected an array of corner coordinate pairs");
    bool interior = window % 2 && window >= 3 && window <= 31 && points.shape(0) <= 262144 &&
                    a.shape(0) <= 4096 && a.shape(1) <= 4096;
    auto pairs = sb::as_c_array<int64_t>(points);
    for (Py_ssize_t i = 0; interior && i < pairs.shape(0); ++i)
        for (int d = 0; d < 2; ++d)
            interior &= *pairs.data(i, d) >= 1 && *pairs.data(i, d) < a.shape(d) - 1;
    if (interior) {
        auto result = core().attr("corner_subpix_2d")(a, points, window, 1 / edge, edge);
        if (!result.is_none())
            return result;
    }
    int half = (window - 1) / 2;
    auto dt = a.dtype().num() == NPY_FLOAT ? "float32" : "float64";
    auto padded = n.attr("pad")(a.attr("astype")(dt, "copy"_a = false), half);
    auto axis = n.attr("arange")(-half, half + 1);
    object y = axis[nb::make_tuple(all(), nb::none())], x = axis;
    auto result = n.attr("full")(points.attr("shape"), NAN, dt);
    auto crop = nb::make_tuple(nb::slice(1, -1, 1), nb::slice(1, -1, 1));
    for (Py_ssize_t i = 0; i < pairs.shape(0); ++i) {
        auto coord = [&](int d) {
            auto k = at(at(points, i), d);
            return nb::slice(k - nb::int_(1), k + nb::int_(2 * half + 2), nb::none());
        };
        auto patch = image_array(padded[nb::make_tuple(coord(0), coord(1))]);
        std::vector<array> grad;
        if (!patch.size()) {
            grad = {patch, patch};
        } else
            grad = image_derivatives(patch, 1, 0.);
        object dx = grad[1][crop], dy = grad[0][crop], xx = dx * dx, yy = dy * dy, xy = dx * dy;
        auto sum = [](object field) { return field.attr("sum")(); };
        auto matrix = [&](object a, object b, object d) {
            return n.attr("array")(nb::make_tuple(nb::make_tuple(a, b), nb::make_tuple(b, d)), dt);
        };
        auto xy_x = sum(xy * x), xy_y = sum(xy * y);
        auto b1 = n.attr("array")(nb::make_tuple(sum(xx * y) - xy_x, sum(yy * x) - xy_y), dt);
        auto b2 = n.attr("array")(nb::make_tuple(sum(yy * y) + xy_x, sum(xx * x) + xy_y), dt);
        object dot, edge_pos;
        try {
            auto solve = n.attr("linalg").attr("solve");
            dot = solve(matrix(sum(xx), -sum(xy), sum(yy)), b1);
            edge_pos = solve(matrix(sum(yy), sum(xy), sum(xx)), b2);
        } catch (nb::python_error &e) {
            if (e.matches(n.attr("linalg").attr("LinAlgError")))
                continue;
            throw;
        }
        auto ry = y - at(dot, 0), rx = x - at(dot, 1), ey = y - at(edge_pos, 0), ex = x - at(edge_pos, 1);
        double var_dot = real(sum(xx * (ry * ry) - nb::int_(2) * xy * (rx * ry) + yy * (rx * rx)));
        double var_edge = real(sum(yy * (ey * ey) + nb::int_(2) * xy * (ex * ey) + xx * (ex * ex)));
        if (var_dot < std::numeric_limits<double>::epsilon() &&
            var_edge < std::numeric_limits<double>::epsilon())
            continue;
        double t = var_dot == 0 ? infinity : var_edge / var_dot;
        int which = int(t < edge) - int(t > 1 / edge);
        if (which)
            result[i] = at(points, i) + nb::int_(half) + (which == 1 ? edge_pos : dot);
    }
    return result - nb::int_(half);
}
object blob(int method, object image, object low, object high, double steps, object threshold, double overlap,
            bool log, object rel, object exclude) {
    auto input = packed(image);
    if (method == 2)
        rank(input, 2);
    auto a = input.dtype().num() == NPY_UINT8 ? input : floating(input);
    a = canonical(a);
    auto n = np();
    int rank = int(a.ndim());
    if (rank < 1)
        throw nb::value_error("blob detection requires an image");
    auto dtype = a.dtype().num() == NPY_FLOAT ? "float32" : "float64";
    auto lower = n.attr("array")(axes(low, rank), method == 2 ? "float64" : dtype),
         upper = n.attr("array")(axes(high, rank), method == 2 ? "float64" : dtype);
    bool scalar = truth(n.attr("isscalar")(low)) && truth(n.attr("isscalar")(high));
    object scales;
    double normalization = 1;
    if (method == 0) {
        if (!(steps > 1))
            throw nb::value_error("sigma_ratio must be > 1.0");
        double count =
            real(n.attr("mean")(n.attr("log")(upper / lower) / n.attr("log")(steps) + nb::int_(1)));
        if (!std::isfinite(count) || count < 0 || count > INT_MAX - 1)
            throw nb::value_error("invalid number of scales");
        list items;
        for (int i = 0; i <= int(count); ++i)
            items.append(lower * nb::float_(std::pow(steps, i)));
        scales = items;
        normalization = 1 / (steps - 1);
    } else
        scales = log ? n.attr("logspace")(n.attr("log10")(lower), n.attr("log10")(upper), int(steps))
                     : n.attr("linspace")(lower, upper, int(steps));
    auto bounds = axes(exclude, rank,
                       "`exclude_border` should have the same length as the dimensionality of the image.");
    if (rank == 2 && a.shape(0) <= 4096 && a.shape(1) <= 4096 && a.size() && (method != 2 || scalar) &&
        nb::len(scales) > size_t(method == 0) && nb::len(scales) <= 64 + size_t(method == 0) &&
        normalization > 0 && normalization <= 1024 && overlap >= 0 && overlap <= 1 &&
        (rel.is_none() || (real(rel) >= 0 && real(rel) <= 1)) &&
        (threshold.is_none() || std::abs(real(threshold)) <= 1e12) && real(bounds[0]) >= 0 &&
        real(bounds[1]) >= 0) {
        list pairs;
        bool bounded = true;
        for (auto pair : scales) {
            double x = real(at(pair, 0)), y = real(at(pair, 1));
            bounded &= x >= .5 && x <= 128 && y >= .5 && y <= 128;
            pairs.append(nb::make_tuple(x, y));
        }
        if (bounded) {
            auto out =
                core().attr("blob_detect")(a, method, pairs, scalar, normalization, threshold, rel, overlap,
                                           nb::make_tuple(int(real(bounds[0])), int(real(bounds[1]))));
            if (!out.is_none())
                return out;
        }
    }
    a = floating(a);
    list responses;
    object previous;
    for (auto item : scales) {
        auto scale = nb::borrow<object>(item);
        if (method == 0) {
            auto layer = core().attr("filters").attr("gaussian")(a, "sigma"_a = scale, "mode"_a = "reflect");
            if (previous.is_valid())
                responses.append((previous - layer) * nb::float_(normalization));
            previous = layer;
        } else if (method == 1) {
            auto factor = n.attr("square")(scale.attr("mean")());
            responses.append((-gaussian_laplace(a, scale)) * factor);
        } else
            responses.append(core().attr("feature").attr("hessian_matrix_det")(a, real(at(scale, 0))));
    }
    auto cube = n.attr("stack")(responses, "axis"_a = -1);
    list exclude_scale;
    for (auto width : bounds)
        exclude_scale.append(nb::int_(width));
    exclude_scale.append(0);
    auto loc = peaks(cube, 1, threshold, rel, nb::tuple(exclude_scale), true, infinity, nb::none(),
                     nb::none(), infinity, infinity, false);
    if (!nb::len(loc))
        return n.attr("empty")(nb::make_tuple(0, rank + (scalar ? 1 : rank)));
    object sigma = n.attr("asarray")(scales)[column(loc, rank)];
    object sigma_columns = scalar ? object(sigma[nb::make_tuple(all(), nb::slice(0, 1, 1))]) : object(sigma);
    auto result =
        n.attr("hstack")(nb::make_tuple(loc[nb::make_tuple(all(), nb::slice(0, rank, 1))], sigma_columns))
            .attr("astype")(method == 2 ? "float64" : dtype);
    if (rank > 3 || overlap >= 1)
        return result;
    auto values = sb::as_c_array<double>(result);
    int last = int(values.shape(1)) - 1;
    const double pi = std::acos(-1.);
    // Iterate the same index pairs used by the spatial neighbor query.
    nb::set pairs;
    double max_distance = 2 * std::sqrt(rank) * real(sigma_columns.attr("max")());
    for (Py_ssize_t i = 0; i < values.shape(0); ++i)
        for (Py_ssize_t j = i + 1; j < values.shape(0); ++j) {
            double d2 = 0;
            for (int k = 0; k < rank; ++k) {
                double diff = *values.data(i, k) - *values.data(j, k);
                d2 += diff * diff;
            }
            if (d2 <= max_distance * max_distance)
                pairs.add(nb::make_tuple(i, j));
        }
    for (auto pair : pairs) {
        int i = nb::cast<int>(at(pair, 0)), j = nb::cast<int>(at(pair, 1));
        const double *big = values.data(i, 0), *small = values.data(j, 0);
        int drop = j;
        if (big[last] <= small[last]) {
            std::swap(big, small);
            drop = i;
        }
        if (small[last] <= 0)
            continue;
        double r = small[last] / big[last], d = 0;
        for (int k = 0; k < rank; ++k) {
            double delta = (big[k] - small[k]) / (std::sqrt(rank) * big[scalar ? last : rank + k]);
            d += delta * delta;
        }
        d = std::sqrt(d);
        double frac = 0;
        if (d <= 1 - r)
            frac = 1;
        else if (d < 1 + r) {
            if (rank == 2) {
                double b = std::acos(std::clamp((d * d + 1 - r * r) / (2 * d), -1., 1.));
                double t = std::acos(std::clamp((d * d + r * r - 1) / (2 * d * r), -1., 1.));
                frac = (b + r * r * t -
                        .5 * std::sqrt(std::abs((-d + 1 + r) * (d - 1 + r) * (d + 1 - r) * (d + 1 + r)))) /
                       (pi * r * r);
            } else
                frac = (1 + r - d) * (1 + r - d) * (d * d + 2 * d * (1 + r) - 3 * (1 - r) * (1 - r)) /
                       (16 * d * r * r * r);
        }
        if (frac > overlap)
            *values.mutable_data(drop, last) = 0.;
    }
    return result[n.attr("greater")(column(values, last), 0)];
}
} // namespace
void bind_peaks(nb::module_ &f) {
    auto none = nb::none();
    f.def(
        "peak_local_max",
        [](object a, int d, object t, object r, object b, double cap, object fp, object l, double per,
           double p) { return peaks(a, d, t, r, b, true, cap, fp, l, per, p, false); },
        "image"_a, "min_distance"_a = 1, "threshold_abs"_a = none, "threshold_rel"_a = none,
        "exclude_border"_a = true, "num_peaks"_a = infinity, "footprint"_a = none, "labels"_a = none,
        "num_peaks_per_label"_a = infinity, "p_norm"_a = infinity);
    f.def(
        "corner_peaks",
        [](object a, int d, object t, object r, object b, bool indices, double cap, object fp, object l,
           double per, double p) { return peaks(a, d, t, r, b, indices, cap, fp, l, per, p, true); },
        "image"_a, "min_distance"_a = 1, "threshold_abs"_a = none, "threshold_rel"_a = none,
        "exclude_border"_a = true, "indices"_a = true, "num_peaks"_a = infinity, "footprint"_a = none,
        "labels"_a = none, nb::kw_only(), "num_peaks_per_label"_a = infinity, "p_norm"_a = infinity);
    f.def("corner_subpix", &subpix, "image"_a, "corners"_a, "window_size"_a = 11, "alpha"_a = .99);
    f.def(
        "blob_dog",
        [](object a, object lo, object hi, double ratio, object t, double overlap, object r, object b) {
            return blob(0, a, lo, hi, ratio, t, overlap, false, r, b);
        },
        "image"_a, "min_sigma"_a = 1, "max_sigma"_a = 50, "sigma_ratio"_a = 1.6, "threshold"_a = .5,
        "overlap"_a = .5, nb::kw_only(), "threshold_rel"_a = none, "exclude_border"_a = false);
    f.def(
        "blob_log",
        [](object a, object lo, object hi, int count, object t, double overlap, bool log, object r,
           object b) { return blob(1, a, lo, hi, count, t, overlap, log, r, b); },
        "image"_a, "min_sigma"_a = 1, "max_sigma"_a = 50, "num_sigma"_a = 10, "threshold"_a = .2,
        "overlap"_a = .5, "log_scale"_a = false, nb::kw_only(), "threshold_rel"_a = none,
        "exclude_border"_a = false);
    f.def(
        "blob_doh",
        [](object a, object lo, object hi, int count, object t, double overlap, bool log, object r) {
            return blob(2, a, lo, hi, count, t, overlap, log, r, nb::bool_(false));
        },
        "image"_a, "min_sigma"_a = 1, "max_sigma"_a = 30, "num_sigma"_a = 10, "threshold"_a = .01,
        "overlap"_a = .5, "log_scale"_a = false, nb::kw_only(), "threshold_rel"_a = none);
}
} // namespace slimcv::feature_api
