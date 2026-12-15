#include "bind_api_feature.hpp"
#include "slimcv/feature_descriptors.hpp"

namespace slimcv::feature_api {
namespace {
array prepare(object image, object channel, bool normalize) {
    auto a = image_array(image);
    if (!channel.is_none())
        a = sb::as_array(np().attr("moveaxis")(a, channel, -1));
    a = packed(a);
    if (a.dtype().num() != NPY_UINT8 && a.dtype().num() != NPY_FLOAT && a.dtype().num() != NPY_DOUBLE)
        a = normalize ? floating(a) : contiguous(a, NPY_DOUBLE);
    return canonical(a);
}
object lbp(object image, int points, double radius, object method) {
    auto a = packed(image);
    rank(a, 2);
    int kind = choice(nb::cast<std::string>(method.attr("lower")()),
                      {"default", "ror", "uniform", "nri_uniform", "var"});
    auto result = core().attr("local_binary_pattern_u8")(a, points, radius, kind);
    if (!result.is_none())
        return result;
    if (a.dtype().kind() == 'f')
        warn("Applying `local_binary_pattern` to floating-point images may give unexpected results when "
             "small numerical differences between adjacent pixels are present. It is recommended to use this "
             "function with images of integer dtype.");
    if (points <= 0 || points > INT_MAX / 2 || !std::isfinite(radius) || std::abs(radius) > INT_MAX / 2)
        throw nb::value_error("invalid LBP neighborhood");
    auto src = sb::as_c_array<double>(a);
    auto out = sb::alloc_c_array<double>({a.shape(0), a.shape(1)});
    auto n = np();
    auto angles = nb::float_(2 * std::acos(-1.)) * n.attr("arange")(points) / nb::int_(points);
    auto ys = sb::as_c_array<double>(n.attr("round")(nb::float_(-radius) * n.attr("sin")(angles), 5));
    auto xs = sb::as_c_array<double>(n.attr("round")(nb::float_(radius) * n.attr("cos")(angles), 5));
    auto pixel = [&](Py_ssize_t y, Py_ssize_t x) {
        return y >= 0 && x >= 0 && y < a.shape(0) && x < a.shape(1) ? *src.data(y, x) : 0.;
    };
    for (Py_ssize_t y = 0; y < a.shape(0); ++y)
        for (Py_ssize_t x = 0; x < a.shape(1); ++x) {
            double sum = 0, squares = 0;
            int changes = 0, ones = 0, one = -1, zero = -1;
            bool last = false;
            uint32_t bits = 0;
            for (int i = 0; i < points; ++i) {
                double yy = y + ys.data()[i], xx = x + xs.data()[i];
                auto iy = Py_ssize_t(std::floor(yy)), ix = Py_ssize_t(std::floor(xx));
                double dy = yy - iy, dx = xx - ix;
                double value = (1 - dy) * ((1 - dx) * pixel(iy, ix) + dx * pixel(iy, ix + 1)) +
                               dy * ((1 - dx) * pixel(iy + 1, ix) + dx * pixel(iy + 1, ix + 1));
                bool bit = value >= pixel(y, x);
                if (bit && i < 32)
                    bits |= uint32_t(1) << i;
                ones += bit;
                if (one < 0 && bit)
                    one = i;
                if (zero < 0 && !bit)
                    zero = i;
                changes += i && bit != last;
                last = bit;
                sum += value;
                squares += value * value;
            }
            double v = static_cast<int32_t>(bits);
            if (kind == 1 && points <= 32) {
                uint32_t minimum = bits;
                for (int i = 1; i < points; ++i) {
                    bits = (bits >> 1) | ((bits & 1) << (points - 1));
                    minimum = std::min(bits, minimum);
                }
                v = minimum;
            }
            if (kind == 2)
                v = changes <= 2 ? ones : points + 1;
            if (kind == 3) {
                double fixed = double(points) * (points - 1);
                v = changes > 2 ? fixed + 2
                    : ones == 0 ? 0
                    : ones == points
                        ? fixed + 1
                        : 1. + double(ones - 1) * points + (one == 0 ? ones - zero : points - one);
            }
            if (kind == 4) {
                v = (squares - sum * sum / points) / points;
                if (v == 0)
                    v = NAN;
            }
            *out.mutable_data(y, x) = v;
        }
    return out;
}
object multiblock(object image, int r, int c, int w, int h) {
    auto a = packed(image);
    rank(a, 2);
    auto result = core().attr("multiblock_lbp_native")(a, r, c, w, h);
    if (!result.is_none())
        return result;
    return owned(core().attr("multiblock_lbp_native")(a.attr("astype")("float32"), r, c, w, h),
                 "multiblock_lbp");
}
object hog(object im, int orientations, std::vector<int> cell, std::vector<int> block, std::string norm,
           bool visualize, bool sqrt, bool flatten, object channel) {
    auto a = prepare(im, channel, false);
    if (a.ndim() != (channel.is_none() ? 2 : 3))
        throw nb::value_error("Only images with two spatial dimensions are supported. If using with "
                              "color/multichannel images, specify `channel_axis`.");
    if (cell.size() != 2 || block.size() != 2)
        throw nb::value_error("expected two spatial dimensions");
    if (cell[0] <= 0 || cell[1] <= 0 || block[0] <= 0 || block[1] <= 0)
        throw nb::value_error("cell and block dimensions must be positive");
    if (a.shape(0) / cell[0] < block[0] || a.shape(1) / cell[1] < block[1]) {
        auto msg = "The input image is too small given the values of pixels_per_cell and cells_per_block. It "
                   "should have at least: " +
                   std::to_string(int64_t(cell[0]) * block[0]) + " rows and " +
                   std::to_string(int64_t(cell[1]) * block[1]) + " cols.";
        throw nb::value_error(msg.c_str());
    }
    constexpr const char *hog_norms[]{"L1", "L1-sqrt", "L2", "L2-Hys"};
    auto it = std::find_if(std::begin(hog_norms), std::end(hog_norms), [&](auto k) { return norm == k; });
    if (it == std::end(hog_norms))
        throw nb::value_error("Selected block normalization method is invalid.");
    auto fast = core().attr("hog_native")(a, orientations, cell[0], cell[1], block[0], block[1],
                                          int(it - hog_norms), visualize, sqrt, flatten);
    if (!fast.is_none())
        return fast;
    auto n = np();
    auto dt = a.dtype().num() == NPY_FLOAT ? "float32" : "float64";
    object input = a.attr("astype")(dt, "copy"_a = false);
    if (sqrt)
        input = n.attr("sqrt")(input);
    auto dy = n.attr("zeros_like")(input), dx = n.attr("zeros_like")(input);
    auto tail = [](int first) { return nb::slice(nb::int_(first), nb::none(), nb::none()); };
    auto head = [](int last) { return nb::slice(nb::none(), nb::int_(last), nb::none()); };
    dy[nb::slice(1, -1, 1)] = input[tail(2)] - input[head(-2)];
    dx[nb::make_tuple(all(), nb::slice(1, -1, 1))] =
        input[nb::make_tuple(all(), tail(2))] - input[nb::make_tuple(all(), head(-2))];
    if (a.ndim() == 3) {
        auto best = n.attr("hypot")(dy, dx).attr("argmax")(2, "keepdims"_a = true);
        dy = n.attr("take_along_axis")(dy, best, 2).attr("squeeze")(2);
        dx = n.attr("take_along_axis")(dx, best, 2).attr("squeeze")(2);
    }
    dx = dx.attr("astype")("float64");
    dy = dy.attr("astype")("float64");
    auto magnitude = sb::as_c_array<double>(n.attr("hypot")(dx, dy)),
         angle =
             sb::as_c_array<double>(n.attr("remainder")(n.attr("degrees")(n.attr("arctan2")(dy, dx)), 180));
    auto rows = a.shape(0) / cell[0], cols = a.shape(1) / cell[1], nr = rows - block[0] + 1,
         nc = cols - block[1] + 1;
    auto histogram = sb::alloc_c_array<double>({rows, cols, orientations});
    auto vis = visualize ? n.attr("zeros")(nb::make_tuple(a.shape(0), a.shape(1)), dt) : object(nb::none());
    for (Py_ssize_t y = 0; y < rows; ++y)
        for (Py_ssize_t x = 0; x < cols; ++x)
            for (int bin = 0; bin < orientations; ++bin) {
                float sum = 0;
                double interval = 180. / orientations;
                for (int v = 0; v < cell[0]; ++v)
                    for (int u = 0; u < cell[1]; ++u) {
                        auto row = y * cell[0] + v, col = x * cell[1] + u;
                        double degrees = *angle.data(row, col);
                        if (!(degrees >= interval * (bin + 1) || degrees < interval * bin))
                            sum = float(sum + *magnitude.data(row, col));
                    }
                double value = sum / (float(cell[0]) * cell[1]);
                *histogram.mutable_data(y, x, bin) = value;
                if (visualize) {
                    int radius = std::min(cell[0], cell[1]) / 2 - 1;
                    double t = std::acos(-1.) * (bin + .5) / orientations;
                    double cy = y * cell[0] + cell[0] / 2, cx = x * cell[1] + cell[1] / 2,
                           dr = radius * std::sin(t), dc = radius * std::cos(t);
                    auto coords = core().attr("draw").attr("line")(int(cy - dc), int(cx + dr), int(cy + dc),
                                                                   int(cx - dr));
                    vis[coords] = vis[coords] + nb::float_(value);
                }
            }
    auto features = n.attr("empty")(nb::make_tuple(nr, nc, block[0], block[1], orientations), dt);
    auto l2 = [&](object h) { return h / n.attr("sqrt")((h * h).attr("sum")() + nb::float_(1e-10)); };
    for (Py_ssize_t y = 0; y < nr; ++y)
        for (Py_ssize_t x = 0; x < nc; ++x) {
            object h = histogram[nb::make_tuple(span(y, y + block[0], 1), span(x, x + block[1], 1))];
            if (norm == "L1" || norm == "L1-sqrt") {
                h = h / (n.attr("abs")(h).attr("sum")() + nb::float_(1e-5));
                if (norm == "L1-sqrt")
                    h = n.attr("sqrt")(h);
            } else {
                h = l2(h);
                if (norm == "L2-Hys")
                    h = l2(n.attr("minimum")(h, .2));
            }
            features[nb::make_tuple(y, x)] = h;
        }
    if (flatten)
        features = features.attr("ravel")();
    return visualize ? object(nb::make_tuple(features, vis)) : features;
}
object daisy(object image, int step, int radius, int rings, int hist, int orientations, std::string norm,
             object sigmas, object radii, bool visualize) {
    auto a = prepare(image, nb::none(), true);
    rank(a, 2);
    std::vector<double> s, r;
    if (!radii.is_none()) {
        r = nb::cast<std::vector<double>>(radii);
        if (r.empty())
            throw nb::value_error("ring_radii cannot be empty");
        radius = int(r.back());
        rings = int(r.size());
    }
    if (!sigmas.is_none()) {
        s = nb::cast<std::vector<double>>(sigmas);
        if (!r.empty() && s.size() != r.size() + 1)
            throw nb::value_error("`len(sigmas)-1 != len(ring_radii)`");
        rings = int(s.size()) - 1;
    }
    if (rings <= 0 || rings > INT_MAX / 2)
        throw nb::value_error("rings must be positive");
    if (s.empty())
        for (int i = 1; i <= rings; ++i)
            s.push_back(double(radius) * i / (2. * rings));
    if (r.empty())
        for (int i = 1; i <= rings; ++i)
            r.push_back(double(radius) * i / rings);
    s.resize(rings);
    s.insert(s.begin(), s.front());
    if (norm != "off" && norm != "l1" && norm != "l2" && norm != "daisy")
        throw nb::value_error("Invalid normalization method.");
    auto kind = choice(norm, {"off", "l1", "l2", "daisy"});
    auto desc = core().attr("daisy_native")(a, step, radius, hist, orientations, kind, s, r);
    if (desc.is_none()) {
        if (step <= 0 || radius <= 0 || orientations <= 0 || hist <= 0)
            throw nb::value_error("DAISY grid dimensions must be positive");
        if (a.shape(0) < 2LL * radius || a.shape(1) < 2LL * radius)
            throw nb::value_error("negative dimensions are not allowed");
        if (a.shape(0) > INT_MAX || a.shape(1) > INT_MAX ||
            (1LL + int64_t(rings) * hist) > INT_MAX / orientations)
            throw std::overflow_error("DAISY dimensions overflow");
        if (std::any_of(r.begin(), r.end(),
                        [&](double v) { return !std::isfinite(v) || std::abs(v) > radius; }))
            throw nb::value_error("ring extends beyond the descriptor window");
        auto oh = (a.shape(0) - 2LL * radius + step - 1) / step,
             ow = (a.shape(1) - 2LL * radius + step - 1) / step;
        auto output =
            sb::as_array(np().attr("empty")(nb::make_tuple(oh, ow, (1 + rings * hist) * orientations),
                                            a.dtype().num() == NPY_FLOAT ? "float32" : "float64"));
        if (output.size()) {
            DaisyOptions options{int(a.shape(0)), int(a.shape(1)), step, radius, rings, hist,
                                 orientations,    DaisyNorm(kind)};
            auto src = floating(a);
            if (src.dtype().num() == NPY_FLOAT)
                daisy_into(static_cast<const float *>(src.data()), options, s.data(), r.data(),
                           static_cast<float *>(output.mutable_data()));
            else
                daisy_into(static_cast<const double *>(src.data()), options, s.data(), r.data(),
                           static_cast<double *>(output.mutable_data()));
        }
        desc = output;
    }
    if (!visualize)
        return desc;
    auto out = core().attr("color").attr("gray2rgb")(floating(a));
    auto draw = core().attr("draw");
    auto paint = [&](object pixels, object color) {
        draw.attr("set_color")(out, nb::make_tuple(at(pixels, 0), at(pixels, 1)), color,
                               "alpha"_a = at(pixels, 2));
    };
    auto d = sb::as_c_array<double>(desc);
    const double tau = 2 * std::acos(-1.);
    for (int i = 0; i < d.shape(0); ++i)
        for (int j = 0; j < d.shape(1); ++j) {
            auto bins = d.data(i, j, 0);
            double maximum = *std::max_element(bins, bins + d.shape(2));
            int offset = 0;
            for (int k = -1; k < rings; ++k)
                for (int h = 0; h < (k < 0 ? 1 : hist); ++h) {
                    double t = tau * h / hist, frac = double(1 + k) / rings;
                    auto color = k < 0 ? nb::make_tuple(1., 0., 0.) : nb::make_tuple(1 - frac, 1., frac);
                    int y = i * step + radius + (k < 0 ? 0 : int(std::nearbyint(r[k] * std::sin(t))));
                    int x = j * step + radius + (k < 0 ? 0 : int(std::nearbyint(r[k] * std::cos(t))));
                    paint(draw.attr("circle_perimeter_aa")(y, x, int(s[k + 1])), color);
                    for (int o = 0; o < orientations; ++o) {
                        double angle = tau * o / orientations - tau / 2,
                               length = s[k + 1] * bins[offset++] / maximum;
                        if (!std::isfinite(length))
                            throw nb::value_error("cannot convert float NaN to integer");
                        paint(draw.attr("line_aa")(y, x, int(y + length * std::sin(angle)),
                                                   int(x + length * std::cos(angle))),
                              color);
                    }
                }
        }
    return nb::make_tuple(desc, out);
}
template<class T>
object match_template_nd(const array &a, const array &b, bool pad, TemplatePadding mode, nb::handle fill) {
    const int rank = int(a.ndim());
    Py_ssize_t image_shape[4], template_shape[4], output_shape[4];
    std::size_t dims[4], patch[4];
    for (int d = 0; d < rank; ++d) {
        image_shape[d] = a.shape(d);
        template_shape[d] = b.shape(d);
        output_shape[d] = pad ? image_shape[d] : image_shape[d] - template_shape[d] + 1;
        dims[d] = std::size_t(image_shape[d]);
        patch[d] = std::size_t(template_shape[d]);
    }
    const double constant = mode == TemplatePadding::constant ? real(fill) : 0.;
    auto input = sb::as_c_array<T>(a), needle = sb::as_c_array<T>(b);
    auto result = sb::empty_c_array<T>(output_shape, rank);
    sb::revalidate_array(input, sb::dtype::of<T>(), image_shape, rank);
    sb::revalidate_array(needle, sb::dtype::of<T>(), template_shape, rank);
    const auto *values = input.data(), *weights = needle.data();
    auto *dest = result.mutable_data();
    bool ok;
    {
        sb::optional_gil_release release(input.size() >= 4096);
        ok = match_template_into(values, weights, {dims, std::size_t(rank)}, {patch, std::size_t(rank)},
                                 pad, mode, constant, dest);
    }
    if (!ok) return nb::none();
    return result;
}

object match_template(object image, object pattern, bool pad, std::string mode, object constant) {
    auto a = prepare(image, nb::none(), false), b = packed(pattern);
    if (a.ndim() < 1 || a.ndim() > 4)
        throw nb::value_error("The parameter `image` must have 1 to 4 dimensions");
    if (a.ndim() != b.ndim())
        throw nb::value_error("Image and template must have the same dimensionality.");
    if (!a.size() || !b.size())
        throw nb::value_error("Image and template must not be empty.");
    for (int i = 0; i < a.ndim(); ++i)
        if (b.shape(i) > a.shape(i))
            throw nb::value_error("Image must be larger than template.");
    if (mode == "constant" && a.ndim() == 2) {
        auto fast = core().attr("match_template_native")(a, b, pad, real(constant));
        if (!fast.is_none())
            return fast;
    }
    if ((a.ndim() != 2 || mode != "constant") && mode != "empty" &&
        (mode != "constant" || PyLong_CheckExact(constant.ptr()) || PyFloat_CheckExact(constant.ptr()) ||
         PyBool_Check(constant.ptr()) || PyArray_IsScalar(constant.ptr(), Floating) ||
         PyArray_IsScalar(constant.ptr(), Integer))) {
        const auto border = TemplatePadding(choice(mode, {"constant", "edge", "reflect", "symmetric", "wrap",
                                                         "linear_ramp", "minimum", "maximum", "mean", "median"}));
        auto fast = a.dtype().num() == NPY_FLOAT ? match_template_nd<float>(a, b, pad, border, constant)
                                                 : match_template_nd<double>(a, b, pad, border, constant);
        if (!fast.is_none())
            return fast;
    }
    auto n = np();
    list padding, slices, valid, reverse_axes;
    std::vector<int> dims, fft_axes;
    for (int i = 0; i < a.ndim(); ++i) {
        int k = int(b.shape(i));
        padding.append(nb::make_tuple(k, k));
        int start = pad ? (k - 1) / 2 : k - 1;
        slices.append(span(start, start + a.shape(i) - (pad ? 0 : k - 1), 1));
        valid.append(span(k, a.shape(i) + 2 * k - 1, 1));
        reverse_axes.append(reverse());
        int len = int(a.shape(i)) + 3 * k - 1;
        for (;; ++len) {
            int x = len;
            for (int factor : {2, 3, 5})
                while (x > 1 && x % factor == 0)
                    x /= factor;
            if (x <= 1)
                break;
        }
        dims.push_back(len);
        fft_axes.push_back(i);
    }
    auto dt = a.dtype().num() == NPY_FLOAT ? "float32" : "float64";
    auto input = a.attr("astype")(dt, "copy"_a = false);
    input = mode == "constant" ? n.attr("pad")(input, padding, mode, "constant_values"_a = constant)
                               : n.attr("pad")(input, padding, mode);
    auto sums = [&](object x) {
        for (int i = 0; i < a.ndim(); ++i) {
            x = x.attr("cumsum")(i);
            list left, right;
            for (int j = 0; j < i; ++j) {
                left.append(all());
                right.append(all());
            }
            left.append(nb::slice(nb::int_(b.shape(i)), nb::int_(-1), nb::none()));
            right.append(nb::slice(nb::none(), nb::int_(-b.shape(i) - 1), nb::none()));
            x = x[nb::tuple(left)] - x[nb::tuple(right)];
        }
        return x;
    };
    auto spectrum = [&](object x) {
        auto space = n.attr("zeros")(dims, dt);
        list roi;
        for (auto length : x.attr("shape"))
            roi.append(nb::slice(0, nb::cast<int>(length), 1));
        space[nb::tuple(roi)] = x;
        return core().attr("fft_r2c")(space, fft_axes, sb::current_workers());
    };
    auto corr = core().attr("fft_c2r")(spectrum(input) * spectrum(b[nb::tuple(reverse_axes)]), dims, fft_axes,
                                       sb::current_workers());
    auto sum = sums(input), sum2 = sums(input * input), mean = b.attr("mean")(), centered = b - mean;
    auto numerator = corr[nb::tuple(valid)] - sum * mean;
    auto denom = n.attr("sqrt")(
        n.attr("maximum")((sum2 - sum * sum / nb::int_(b.size())) * (centered * centered).attr("sum")(), 0));
    auto mask = n.attr("greater")(denom, n.attr("finfo")(dt).attr("eps"));
    auto result = n.attr("zeros_like")(numerator, "dtype"_a = dt);
    result[mask] = numerator[mask] / denom[mask];
    return result[nb::tuple(slices)];
}

object match_template_metric(object image, object pattern, std::string metric, object mask_obj,
                             bool pad, std::string mode, object constant) {
    static constexpr const char *metrics[]{"sqdiff", "sqdiff_normed", "ccorr", "ccorr_normed",
                                           "ccoeff", "ccoeff_normed"};
    if (std::find(std::begin(metrics), std::end(metrics), metric) == std::end(metrics))
        throw nb::value_error("Unsupported template matching metric.");
    if (mask_obj.is_none() && metric == "ccoeff_normed")
        return match_template(image, pattern, pad, mode, constant);

    auto a = prepare(image, nb::none(), false), b = packed(pattern);
    if (a.ndim() < 1 || a.ndim() > 4)
        throw nb::value_error("The parameter `image` must have 1 to 4 dimensions");
    if (a.ndim() != b.ndim())
        throw nb::value_error("Image and template must have the same dimensionality.");
    if (!a.size() || !b.size())
        throw nb::value_error("Image and template must not be empty.");
    for (int i = 0; i < a.ndim(); ++i)
        if (b.shape(i) > a.shape(i))
            throw nb::value_error("Image must be larger than template.");

    auto n = np();
    auto dt = a.dtype().num() == NPY_FLOAT ? "float32" : "float64";
    object w;
    if (mask_obj.is_none()) {
        w = n.attr("ones_like")(b, "dtype"_a = dt);
    } else {
        auto m = packed(mask_obj);
        if (!sb::shapes_equal(b, m))
            throw nb::value_error("Template and mask must have the same shape.");
        auto mf = m.attr("astype")(dt, "copy"_a = false);
        w = mf * mf;
    }
    auto tmpl = b.attr("astype")(dt, "copy"_a = false);
    auto input = a.attr("astype")(dt, "copy"_a = false);

    list padding, slices, valid, reverse_axes;
    std::vector<int> dims, fft_axes;
    for (int i = 0; i < a.ndim(); ++i) {
        int k = int(b.shape(i));
        padding.append(nb::make_tuple(k, k));
        int start = pad ? (k - 1) / 2 : k - 1;
        slices.append(span(start, start + a.shape(i) - (pad ? 0 : k - 1), 1));
        valid.append(span(k, a.shape(i) + 2 * k - 1, 1));
        reverse_axes.append(reverse());
        int len = int(a.shape(i)) + 3 * k - 1;
        for (;; ++len) {
            int x = len;
            for (int factor : {2, 3, 5})
                while (x > 1 && x % factor == 0)
                    x /= factor;
            if (x <= 1)
                break;
        }
        dims.push_back(len);
        fft_axes.push_back(i);
    }
    if (pad) {
        input = mode == "constant" ? n.attr("pad")(input, padding, mode, "constant_values"_a = constant)
                                   : n.attr("pad")(input, padding, mode);
    } else {
        input = n.attr("pad")(input, padding, "constant");
    }

    auto spectrum = [&](object x) -> object {
        object space = n.attr("zeros")(dims, dt);
        list roi;
        for (auto length : x.attr("shape"))
            roi.append(nb::slice(0, nb::cast<int>(length), 1));
        space[nb::tuple(roi)] = x;
        return core().attr("fft_r2c")(space, fft_axes, sb::current_workers());
    };
    auto correlate_fft = [&](object field_spec, object kernel) -> object {
        object rev = kernel[nb::tuple(reverse_axes)];
        object prod = field_spec * spectrum(rev);
        object res = core().attr("fft_c2r")(prod, dims, fft_axes, sb::current_workers());
        return res[nb::tuple(valid)];
    };

    auto spec_i = spectrum(input);
    auto eps = n.attr("finfo")(dt).attr("eps");
    object out;
    if (metric == "ccoeff" || metric == "ccoeff_normed") {
        double w_sum = real(w.attr("sum")());
        if (w_sum <= 0.) {
            list out_shape;
            for (int i = 0; i < a.ndim(); ++i)
                out_shape.append(pad ? a.shape(i) : a.shape(i) - b.shape(i) + 1);
            return n.attr("zeros")(nb::tuple(out_shape), "dtype"_a = dt);
        }
        auto t_mean = (w * tmpl).attr("sum")() / nb::float_(w_sum);
        auto t_centered = tmpl - t_mean;
        auto w_t_centered = w * t_centered;
        auto num = correlate_fft(spec_i, w_t_centered);
        if (metric == "ccoeff") {
            out = num;
        } else {
            auto s_wi = correlate_fft(spec_i, w);
            auto s_wi2 = correlate_fft(spectrum(input * input), w);
            auto var_i = n.attr("maximum")(s_wi2 - s_wi * s_wi / nb::float_(w_sum), 0);
            auto var_t = (w * t_centered * t_centered).attr("sum")();
            auto denom = n.attr("sqrt")(var_i * var_t);
            auto valid_mask = n.attr("greater")(denom, eps);
            out = n.attr("zeros_like")(num, "dtype"_a = dt);
            out[valid_mask] = num[valid_mask] / denom[valid_mask];
        }
    } else {
        auto wt = w * tmpl;
        auto s_wti = correlate_fft(spec_i, wt);
        auto s_wt2 = (w * tmpl * tmpl).attr("sum")();
        if (metric == "ccorr") {
            out = s_wti;
        } else {
            auto s_wi2 = correlate_fft(spectrum(input * input), w);
            if (metric == "sqdiff") {
                out = n.attr("maximum")(s_wi2 - nb::float_(2.) * s_wti + s_wt2, 0);
            } else if (metric == "sqdiff_normed") {
                auto num = n.attr("maximum")(s_wi2 - nb::float_(2.) * s_wti + s_wt2, 0);
                auto denom = n.attr("sqrt")(n.attr("maximum")(s_wi2, 0) * s_wt2);
                auto valid_mask = n.attr("greater")(denom, eps);
                out = n.attr("zeros_like")(num, "dtype"_a = dt);
                out[valid_mask] = num[valid_mask] / denom[valid_mask];
            } else { // ccorr_normed
                auto denom = n.attr("sqrt")(n.attr("maximum")(s_wi2, 0) * s_wt2);
                auto valid_mask = n.attr("greater")(denom, eps);
                out = n.attr("zeros_like")(s_wti, "dtype"_a = dt);
                out[valid_mask] = s_wti[valid_mask] / denom[valid_mask];
            }
        }
    }
    return out[nb::tuple(slices)];
}
object basic(object im, bool intensity, bool edges, bool texture, double lo, double hi, object count, object,
             object channel) {
    if (!intensity && !edges && !texture)
        throw nb::value_error("At least one of `intensity`, `edges` or `texture` must be True.");
    auto a = prepare(im, channel, true);
    if (!(lo > 0 && hi > 0))
        throw nb::value_error("sigma must be positive");
    auto sigmas = np().attr("logspace")(
        std::log2(lo), std::log2(hi),
        count.is_none() ? int(std::log2(hi) - std::log2(lo) + 1) : nb::cast<int>(count), "base"_a = 2);
    if (a.ndim() == (channel.is_none() ? 2 : 3)) {
        auto result = core().attr("multiscale_basic_features_native")(a, intensity, edges, texture,
                                                                      sigmas.attr("tolist")());
        if (!result.is_none())
            return result;
    }
    list fields;
    auto n = np(), c = core();
    auto compute = [&](object plane) {
        plane = c.attr("util").attr("img_as_float32")(plane);
        for (auto sigma : sigmas) {
            auto blur =
                c.attr("filters").attr("gaussian")(plane, "sigma"_a = sigma, "preserve_range"_a = true);
            if (intensity)
                fields.append(blur);
            if (edges)
                fields.append(c.attr("filters").attr("sobel")(blur));
            if (texture) {
                list h;
                auto g = n.attr("gradient")(blur);
                int rank = int(sb::as_array(blur).ndim());
                for (int i = 0; i < rank; ++i)
                    for (int j = i; j < rank; ++j)
                        h.append(n.attr("gradient")(at(g, i), "axis"_a = j));
                for (auto field : c.attr("feature").attr("hessian_matrix_eigvals")(h))
                    fields.append(field);
            }
        }
    };
    if (channel.is_none())
        compute(a);
    else
        for (int k = 0; k < a.shape(a.ndim() - 1); ++k)
            compute(a[nb::make_tuple(nb::ellipsis(), k)]);
    return n.attr("stack")(fields, "axis"_a = -1);
}
// SciPy cdist accumulates each distance in descriptor order. A pairwise sum can
// change both the first minimum of a tie and a strict distance/ratio cutoff.
object descriptor_norms(const array &x, const array &y, double p, bool squared = false) {
    const auto dt = sb::dtype::of<double>();
    const sb::ValidatedView left(x, dt, "left descriptors changed during allocation");
    const sb::ValidatedView right(y, dt, "right descriptors changed during allocation");
    if (x.ndim() != 2 || y.ndim() != 2 || x.shape(1) != y.shape(1))
        throw nb::value_error("Descriptor length must equal.");
    const auto rows = x.shape(0), cols = y.shape(0), width = x.shape(1);
    auto distances = sb::alloc_c_array<double>({rows, cols});
    const sb::ValidatedView output(distances, dt, "distance matrix changed during allocation",
                                   {.writeable = true});
    auto compute = [&](auto reduce, auto finish) {
        sb::ValidatedView::with_gil_released<const double, const double, double>(
            [&](auto a, auto b, auto out) {
                for (Py_ssize_t i = 0; i < rows; ++i)
                    for (Py_ssize_t j = 0; j < cols; ++j) {
                        double value = 0;
                        for (Py_ssize_t k = 0; k < width; ++k)
                            value = reduce(value, std::abs(a[i * width + k] - b[j * width + k]));
                        out[i * cols + j] = finish(value);
                    }
            }, left, right, output);
    };
    auto identity = [](double v) { return v; };
    if (p == 1.)
        compute([](double v, double d) { return v + d; }, identity);
    else if (p == 2.)
        compute([](double v, double d) { return v + d * d; },
                [squared](double v) { return squared ? v : std::sqrt(v); });
    else if (std::isinf(p))
        compute([](double v, double d) { return std::max(v, d); }, identity);
    else
        compute([p](double v, double d) { return v + std::pow(d, p); },
                [inv = 1. / p](double v) { return std::pow(v, inv); });
    return distances;
}

object descriptor_distances(const array &a, const array &b, object metric, std::string name, double p) {
    auto n = np();
    if (PyCallable_Check(metric.ptr())) {
        auto dist = n.attr("empty")(nb::make_tuple(a.shape(0), b.shape(0)));
        for (Py_ssize_t i = 0; i < a.shape(0); ++i)
            for (Py_ssize_t j = 0; j < b.shape(0); ++j)
                dist[nb::make_tuple(i, j)] = metric(at(a, i), at(b, j));
        return dist;
    }
    // skimage only forwards p for the literal metric name, before cdist
    // lowercases and resolves aliases such as "mi" and "pnorm".
    if (name != "minkowski")
        p = 2.;
    auto x = contiguous(a, NPY_DOUBLE), y = contiguous(b, NPY_DOUBLE);
    std::transform(name.begin(), name.end(), name.begin(),
                   [](unsigned char c) { return char(std::tolower(c)); });
    for (auto aliases : {std::vector<std::string>{"euclidean", "euclid", "eu", "e"},
                         {"sqeuclidean", "sqe", "sqeuclid"},
                         {"cityblock", "cblock", "cb", "c"},
                         {"chebyshev", "chebychev", "cheby", "cheb", "ch"},
                         {"minkowski", "mi", "m", "pnorm"},
                         {"correlation", "co"},
                         {"cosine", "cos"},
                         {"hamming", "hamm", "ha", "matching", "h"},
                         {"jaccard", "jacc", "ja", "j"},
                         {"jensenshannon", "js"},
                         {"mahalanobis", "mahal", "mah"},
                         {"seuclidean", "se", "s"}}) {
        if (std::find(aliases.begin(), aliases.end(), name) != aliases.end())
            name = aliases.front();
    }
    if (name == "minkowski")
        return descriptor_norms(x, y, p);
    if (name == "euclidean" || name == "sqeuclidean")
        return descriptor_norms(x, y, 2., name == "sqeuclidean");
    if (name == "cityblock" || name == "manhattan")
        return descriptor_norms(x, y, 1.);
    if (name == "chebyshev")
        return descriptor_norms(x, y, infinity);
    object dispersion;
    if (name == "seuclidean" || name == "mahalanobis") {
        auto both = n.attr("vstack")(nb::make_tuple(x, y));
        if (name == "seuclidean")
            dispersion = both.attr("var")(0, "ddof"_a = 1);
        else
            dispersion = n.attr("linalg").attr("inv")(n.attr("atleast_2d")(n.attr("cov")(both.attr("T"))));
    }
    auto dist = n.attr("empty")(nb::make_tuple(a.shape(0), b.shape(0)));
    for (Py_ssize_t i = 0; i < a.shape(0); ++i) {
        if (name == "hamming")
            dist[i] = n.attr("not_equal")(x[nb::int_(i)], y).attr("mean")(1);
        else if (name == "cosine" || name == "correlation") {
            object row = at(x, i), others = y;
            if (name == "correlation") {
                row = row - row.attr("mean")();
                others = y - y.attr("mean")(1, "keepdims"_a = true);
            }
            dist[i] = n.attr("clip")(nb::int_(1) - n.attr("dot")(others, row) /
                                                       (n.attr("linalg").attr("norm")(others, "axis"_a = 1) *
                                                        n.attr("linalg").attr("norm")(row)),
                                     0, 2);
        } else if (name == "seuclidean" || name == "mahalanobis") {
            object diff = x[nb::int_(i)] - y;
            object terms = name == "seuclidean" ? diff * diff / dispersion
                                                : n.attr("dot")(diff, dispersion) * diff;
            dist[i] = n.attr("sqrt")(terms.attr("sum")(1));
        } else {
            auto left = sb::as_c_array<double>(x), right = sb::as_c_array<double>(y);
            for (Py_ssize_t j = 0; j < b.shape(0); ++j) {
                double tt = 0, ff = 0, tf = 0, ft = 0, numerator = 0, denominator = 0, js = 0;
                const double *u = left.data() + i * a.shape(1);
                const double *v = right.data() + j * b.shape(1);
                if (name == "jensenshannon")
                    for (Py_ssize_t k = 0; k < a.shape(1); ++k) {
                        numerator += u[k];
                        denominator += v[k];
                    }
                for (Py_ssize_t k = 0; k < a.shape(1); ++k) {
                    double l = u[k], r = v[k];
                    if (l != 0) {
                        if (r != 0)
                            ++tt;
                        else
                            ++tf;
                    } else {
                        if (r != 0)
                            ++ft;
                        else
                            ++ff;
                    }
                    if (name == "braycurtis") {
                        numerator += std::abs(l - r);
                        denominator += std::abs(l + r);
                    }
                    if (name == "canberra" && (l != 0 || r != 0))
                        numerator += std::abs(l - r) / (std::abs(l) + std::abs(r));
                    if (name == "jensenshannon") {
                        if (l < 0 || r < 0 || numerator <= 0 || denominator <= 0) {
                            js = infinity;
                            continue;
                        }
                        l /= numerator;
                        r /= denominator;
                        double mid = (l + r) / 2;
                        if (l > 0)
                            js += l * std::log(l / mid);
                        if (r > 0)
                            js += r * std::log(r / mid);
                    }
                }
                double mismatch = tf + ft, value;
                if (name == "braycurtis")
                    value = numerator / denominator;
                else if (name == "canberra")
                    value = numerator;
                else if (name == "jensenshannon")
                    value = std::sqrt(js / 2);
                else if (name == "jaccard")
                    value = (tt + mismatch) ? mismatch / (tt + mismatch) : 0;
                else if (name == "dice")
                    value = mismatch / (2 * tt + mismatch);
                else if (name == "rogerstanimoto" || name == "sokalmichener")
                    value = 2 * mismatch / (tt + ff + 2 * mismatch);
                else if (name == "russellrao")
                    value = (ff + mismatch) / a.shape(1);
                else if (name == "sokalsneath")
                    value = 2 * mismatch / (tt + 2 * mismatch);
                else if (name == "yule")
                    value = (tf * ft != 0.) ? 2 * tf * ft / (tt * ff + tf * ft) : 0.;
                else if (name == "kulczynski1")
                    value = tt / mismatch;
                else
                    throw nb::value_error(("Unknown Distance Metric: " + name).c_str());
                dist[nb::make_tuple(i, j)] = nb::float_(value);
            }
        }
    }
    return dist;
}

object matches(object first, object second, object metric, double p, double max_distance, bool cross,
               double ratio) {
    auto a = packed(first), b = packed(second);
    if (a.ndim() != 2 || b.ndim() != 2 || a.shape(1) != b.shape(1))
        throw nb::value_error("Descriptor length must equal.");
    auto name = PyCallable_Check(metric.ptr()) ? std::string()
                : metric.is_none() ? (a.dtype().kind() == 'b' ? "hamming" : "euclidean")
                                   : nb::cast<std::string>(metric);
    if (name == "hamming") {
        auto result = core().attr("match_descriptors_bool")(a, b, max_distance, cross, ratio);
        if (!result.is_none())
            return result;
    }
    auto n = np();
    auto dist = descriptor_distances(a, b, metric, std::move(name), p);
    auto left = n.attr("arange")(a.shape(0)), right = dist.attr("argmin")(1);
    auto select = [&](object keep) {
        left = left[keep];
        right = right[keep];
    };
    if (cross)
        select(n.attr("equal")(dist.attr("argmin")(0)[right], left));
    if (max_distance < infinity)
        select(n.attr("less")(dist[nb::make_tuple(left, right)], max_distance));
    if (ratio < 1) {
        // Discarded matches must not participate in e.g. an inf / inf ratio.
        auto ix = nb::make_tuple(left, right);
        object closest = dist[ix];
        dist[ix] = nb::float_(infinity);
        object next = dist.attr("min")(1)[left];
        next[n.attr("equal")(next, 0)] = n.attr("finfo")("float64").attr("eps");
        select(n.attr("less")(closest / next, ratio));
    }
    return n.attr("column_stack")(nb::make_tuple(left, right));
}
} // namespace
void bind_descriptors(nb::module_ &f) {
    auto none = nb::none();
    f.def("local_binary_pattern", &lbp, "image"_a, "P"_a, "R"_a, "method"_a = "default");
    f.def("multiblock_lbp", &multiblock, "int_image"_a, "r"_a, "c"_a, "width"_a, "height"_a);
    f.def("hog", &hog, "image"_a, "orientations"_a = 9, "pixels_per_cell"_a = nb::make_tuple(8, 8),
          "cells_per_block"_a = nb::make_tuple(3, 3), "block_norm"_a = "L2-Hys", "visualize"_a = false,
          "transform_sqrt"_a = false, "feature_vector"_a = true, nb::kw_only(), "channel_axis"_a = none);
    f.def("daisy", &daisy, "image"_a, "step"_a = 4, "radius"_a = 15, "rings"_a = 3, "histograms"_a = 8,
          "orientations"_a = 8, "normalization"_a = "l1", "sigmas"_a = none, "ring_radii"_a = none,
          "visualize"_a = false);
    f.def("match_template", &match_template, "image"_a, "template"_a, "pad_input"_a = false,
          "mode"_a = "constant", "constant_values"_a = 0);
    f.def("match_template_metric", &match_template_metric, "image"_a, "template"_a,
          "metric"_a = "ccoeff_normed", "mask"_a = none, "pad_input"_a = false,
          "mode"_a = "constant", "constant_values"_a = 0);
    f.def("multiscale_basic_features", &basic, "image"_a, "intensity"_a = true, "edges"_a = true,
          "texture"_a = true, "sigma_min"_a = .5, "sigma_max"_a = 16, "num_sigma"_a = none,
          "workers"_a = none, nb::kw_only(), "channel_axis"_a = none);
    f.def("match_descriptors", &matches, "descriptors1"_a, "descriptors2"_a, "metric"_a = none, "p"_a = 2,
          "max_distance"_a = infinity, "cross_check"_a = true, "max_ratio"_a = 1.);
}
} // namespace slimcv::feature_api
