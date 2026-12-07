// Intermediate scale-space operations for callers inspecting individual SIFT stages.
// Local refinement and histograms use the conventions of slimcv's SIFT kernel.
#include "bind_api_feature.hpp"
#include "bind_pixel_type.hpp"
#include "slimcv/sift.hpp"
#include "resample_detail.hpp"
#include <array>
#include <numeric>

namespace slimcv::feature_api {
namespace {
constexpr double pi = 3.14159265358979323846, tau = 2 * pi;

SiftOptions options(object self) {
    SiftOptions p;
    p.upsampling = nb::cast<int>(self.attr("upsampling"));
    p.n_scales = nb::cast<int>(self.attr("n_scales"));
    p.n_bins = nb::cast<int>(self.attr("n_bins"));
    p.n_hist = nb::cast<int>(self.attr("n_hist"));
    p.n_ori = nb::cast<int>(self.attr("n_ori"));
    p.sigma_min = nb::cast<double>(self.attr("sigma_min"));
    p.sigma_in = nb::cast<double>(self.attr("sigma_in"));
    p.c_dog = nb::cast<double>(self.attr("c_dog"));
    p.c_edge = nb::cast<double>(self.attr("c_edge"));
    p.lambda_ori = nb::cast<double>(self.attr("lambda_ori"));
    p.lambda_descr = nb::cast<double>(self.attr("lambda_descr"));
    p.c_max = nb::cast<double>(self.attr("c_max"));
    if (p.upsampling < 1 || p.upsampling > 4 || p.n_scales < 1 || p.n_scales > INT_MAX - 3 || p.n_bins < 2 ||
        p.n_bins > 65536 || p.n_hist < 1 || p.n_hist > INT_MAX / p.n_hist / std::max(1, p.n_ori) ||
        p.n_ori < 1 || p.n_ori > 256)
        throw nb::value_error("Invalid SIFT histogram or scale dimensions");
    p.c_dog *= (std::pow(2., 1. / 3) - 1) / (std::pow(2., 1. / p.n_scales) - 1);
    return p;
}
template <class T> struct Gradients {
    sb::array_t<T, array::c_style> dy, dx;
    int height, width;
    Gradients(object y, object x)
        : dy(sb::as_c_array<T>(image_array(y))), dx(sb::as_c_array<T>(image_array(x))) {
        rank(dy, 3);
        rank(dx, 3);
        if (!dy.attr("shape").equal(dx.attr("shape")) || dy.shape(0) > INT_MAX || dy.shape(1) > INT_MAX)
            throw nb::value_error("Invalid SIFT gradient shape");
        height = int(dy.shape(0));
        width = int(dy.shape(1));
    }
    std::pair<T, T> at(int r, int c, int scale) const {
        return {*dy.data(r, c, scale), *dx.data(r, c, scale)};
    }
};
template <class T> struct Refinement {
    std::array<T, 3> off, gradient;
    T h00, h11, h01;
};

template <class T> Refinement<T> refine(const T *p, std::ptrdiff_t row, std::ptrdiff_t col) {
    const T g0 = (p[row] - p[-row]) * T(0.5);
    const T g1 = (p[col] - p[-col]) * T(0.5);
    const T g2 = (p[1] - p[-1]) * T(0.5);
    const T center = 2 * p[0];
    const T h00 = p[-row] + p[row] - center;
    const T h11 = p[-col] + p[col] - center;
    const T h22 = p[-1] + p[1] - center;
    const T h01 = T(0.25) * (p[row + col] - p[-row + col] - p[row - col] + p[-row - col]);
    const T h02 = T(0.25) * (p[row + 1] - p[row - 1] + p[-row - 1] - p[-row + 1]);
    const T h12 = T(0.25) * (p[col + 1] - p[col - 1] + p[-col - 1] - p[-col + 1]);
    T det = h00 * h11 * h22;
    det -= h00 * h12 * h12;
    det -= h01 * h01 * h22;
    det += 2 * h01 * h02 * h12;
    det -= h02 * h02 * h11;
    if (det == T(0)) {
        const T infinity = std::numeric_limits<T>::infinity();
        return {{infinity, infinity, infinity}, {g0, g1, g2}, h00, h11, h01};
    }
    const T aa = (h11 * h22 - h12 * h12) / det, ab = (h02 * h12 - h01 * h22) / det;
    const T ac = (h01 * h12 - h02 * h11) / det, bb = (h00 * h22 - h02 * h02) / det;
    const T bc = (h01 * h02 - h00 * h12) / det, cc = (h00 * h11 - h01 * h01) / det;
    return {{-aa * g0 - ab * g1 - ac * g2, -ab * g0 - bb * g1 - bc * g2, -ac * g0 - bc * g1 - cc * g2},
            {g0, g1, g2},
            h00,
            h11,
            h01};
}

template <class T>
void localize(const sb::array_t<T, array::c_style> &dog, const array &scale_sigmas, const SiftOptions &p,
              int height, int width, int octave, std::vector<SiftKeypoint> &keys, bool &promoted) {
    const double delta = std::ldexp(1.0 / p.upsampling, octave);
    const double contrast = (std::pow(2.0, 1.0 / p.n_scales) - 1) / (std::pow(2.0, 1.0 / 3) - 1) * p.c_dog;
    const double screening_contrast = contrast * 0.8;
    const double edge = (p.c_edge + 1) * (p.c_edge + 1) / p.c_edge;
    const auto col = dog.shape(2), row = col * dog.shape(1);
    std::array<std::ptrdiff_t, 24> neighbors{};
    std::size_t n = 0;
    for (int r = -1; r <= 1; ++r)
        for (int c = -1; c <= 1; ++c)
            for (int s = -1; s <= 1; ++s)
                if (r || c)
                    neighbors[n++] = r * row + c * col + s;
    bool any = false;
    const std::array<int, 3> limits{int(dog.shape(0)) - 1, int(dog.shape(1)) - 1, int(dog.shape(2)) - 1};
    if (limits[1] <= 1 || limits[2] <= 1)
        return;
    for (int r = 1; r < limits[0]; ++r) {
        const T *pixel = dog.data(r, 1, 0);
        for (int c = 1; c < limits[1]; ++c, pixel += col) {
            for (int s = 1; s < limits[2]; ++s) {
                const auto *center = pixel + s;
                const T value_at_center = *center;
                if (std::abs(value_at_center) < screening_contrast)
                    continue;
                const T first_neighbor = center[neighbors[0]];
                if (value_at_center == first_neighbor)
                    continue;
                const bool minimum = value_at_center < first_neighbor;
                const auto fails = [&](auto offset) {
                    return minimum ? center[offset] <= value_at_center : center[offset] >= value_at_center;
                };
                // Adjacent scales are contiguous in memory and can reject
                // candidates before reading from other pixels.
                if (fails(-1) || fails(1) || std::any_of(neighbors.begin() + 1, neighbors.end(), fails))
                    continue;
                any = true;
                std::array<int, 3> key{r, c, s};
                Refinement<T> fit{};
                for (int attempt = 0; attempt < 5; ++attempt) {
                    center = dog.data(key[0], key[1], key[2]);
                    fit = refine(center, row, col);
                    if (attempt == 4)
                        break;
                    const auto previous = key;
                    for (int axis = 0; axis < 3; ++axis) {
                        if (fit.off[axis] > T(0.6) && key[axis] + 1 < limits[axis])
                            ++key[axis];
                        if (fit.off[axis] < T(-0.6) && key[axis] - 1 > 0)
                            --key[axis];
                    }
                    if (key == previous)
                        break;
                }
                if (!std::all_of(fit.off.begin(), fit.off.end(), [](T x) { return std::abs(x) < T(0.6); }))
                    continue;
                T value = center[0];
                for (int axis = 0; axis < 3; ++axis)
                    value += T(0.5) * fit.gradient[axis] * fit.off[axis];
                if (!(std::abs(value) > T(contrast)))
                    continue;
                const T trace = fit.h00 + fit.h11;
                const T determinant = fit.h00 * fit.h11 - fit.h01 * fit.h01;
                if (determinant == T(0) || !(std::abs(trace * trace / determinant) <= edge))
                    continue;
                const double y = T((key[0] + double(fit.off[0])) * delta);
                const double x = T((key[1] + double(fit.off[1])) * delta);
                const double base = real(scale_sigmas[nb::make_tuple(octave, key[2])]);
                const double ratio =
                    real(scale_sigmas[nb::make_tuple(0, 1)]) / real(scale_sigmas[nb::make_tuple(0, 0)]);
                const double sigma = base * std::pow(ratio, double(fit.off[2]));
                if (y - sigma > 0 && x - sigma > 0 && y + sigma < height && x + sigma < width)
                    keys.push_back({y, x, sigma, 0, key[2], octave});
            }
        }
    }
    promoted = promoted || !any;
}

struct Patch {
    int r0, c0, r1, c1;
};

Patch patch(double y, double x, double radius, int height, int width) {
    return {int(std::clamp(y - radius + 0.5, 0.0, double(height - 1))),
            int(std::clamp(x - radius + 0.5, 0.0, double(width - 1))),
            int(std::clamp(y + radius + 0.5, 0.0, double(height - 1))),
            int(std::clamp(x + radius + 0.5, 0.0, double(width - 1)))};
}

template <class T>
void orientations(const Gradients<T> &octave, const SiftOptions &p, double delta, SiftKeypoint &key,
                  std::vector<SiftKeypoint> &extra, T *hist, T *smooth) {
    const double y = key.row / delta, x = key.col / delta, sigma = key.sigma / delta;
    const double width = p.lambda_ori * sigma;
    const auto box = patch(y, x, 3 * width, octave.height, octave.width);
    std::fill_n(hist, p.n_bins, T(0));
    const double gaussian = -2 * width * width;
    for (int r = box.r0; r <= box.r1; ++r) {
        const T dy = T(r - y);
        const T dy_squared = dy * dy;
        for (int c = box.c0; c <= box.c1; ++c) {
            const T dx = T(c - x);
            const auto [dr, dc] = octave.at(r, c, key.scale);
            T theta = std::atan2(dc, dr);
            if (!std::isfinite(theta))
                continue;
            if (theta < T(0))
                theta += T(tau);
            const int bin = int(std::floor(theta / T(tau) * T(p.n_bins) + T(0.5))) % p.n_bins;
            const double weight = std::exp(double(dy_squared + dx * dx) / gaussian);
            hist[bin] = T(hist[bin] + weight * std::sqrt(dr * dr + dc * dc));
        }
    }
    const T third = T(1.0 / 3);
    const int last = p.n_bins - 1;
    for (int pass = 0; pass < 6; ++pass) {
        smooth[0] = third * hist[last] + third * hist[0] + third * hist[1];
        for (int j = 1; j < last; ++j)
            smooth[j] = third * hist[j - 1] + third * hist[j] + third * hist[j + 1];
        smooth[last] = third * hist[last - 1] + third * hist[last] + third * hist[0];
        std::swap(hist, smooth);
    }
    const T threshold = T(p.c_max) * *std::max_element(hist, hist + p.n_bins);
    bool primary = true;
    for (int j = 0; j < p.n_bins; ++j) {
        const T left = hist[j == 0 ? last : j - 1], mid = hist[j];
        const T right = hist[j == last ? 0 : j + 1];
        if (mid < threshold || mid < left || mid < right)
            continue;
        const T denominator = 2 * (left + right - 2 * mid);
        const T offset =
            denominator == T(0) ? std::numeric_limits<T>::quiet_NaN() : (left - right) / denominator;
        double angle = (j + double(offset) + 0.5) * tau / p.n_bins;
        if (angle > pi)
            angle -= tau;
        if (primary) {
            key.orientation = T(angle);
            primary = false;
        } else {
            extra.push_back(key);
            extra.back().orientation = angle;
        }
    }
}

template <class T>
bool descriptor(const Gradients<T> &octave, const SiftOptions &p, double delta, const SiftKeypoint &key,
                const T *angles, T *histogram, std::uint8_t *output) {
    const int count = p.n_hist * p.n_hist * p.n_ori;
    std::fill(histogram, histogram + count, T(0));
    if (!std::isfinite(key.orientation)) {
        std::fill(output, output + count, std::uint8_t(0));
        return false;
    }
    const double y = key.row / delta, x = key.col / delta, sigma = key.sigma / delta;
    const double radius = p.lambda_descr * (1 + 1.0 / p.n_hist) * sigma;
    const auto box = patch(y, x, std::sqrt(2.0) * radius, octave.height, octave.width);
    const double lam_sig = p.lambda_descr * sigma;
    const T spacing = T(2 * lam_sig / p.n_hist), inverse = T(1) / spacing;
    const T cos = T(std::cos(key.orientation)), sin = T(std::sin(key.orientation));
    const T gaussian = T(-2 * lam_sig * lam_sig), angular = T(p.n_ori / tau);
    std::vector<T> spatial(p.n_hist), horizontal(p.n_hist);
    std::vector<int> offsets(p.n_hist);
    for (int j = 0; j < p.n_hist; ++j)
        spatial[j] = T(j + 1 - (1 + p.n_hist) / 2.0) * spacing;
    const int row_stride = p.n_hist * p.n_ori;
    for (int r = box.r0; r < box.r1; ++r) {
        const T dy = T(r) - T(y);
        const T rotated_y = cos * dy, rotated_x = -sin * dy;
        for (int c = box.c0; c < box.c1; ++c) {
            const T dx = T(c) - T(x);
            const T yr = rotated_y + sin * dx, xr = rotated_x + cos * dx;
            if (std::max(std::abs(yr), std::abs(xr)) >= T(radius))
                continue;
            const auto [dr, dc] = octave.at(r, c, key.scale);
            const T theta = std::atan2(dc, dr) - T(key.orientation);
            const T magnitude = std::sqrt(dr * dr + dc * dc) * std::exp((yr * yr + xr * xr) / gaussian);
            int bin = 0;
            T nearest = std::numeric_limits<T>::infinity();
            for (int j = 0; j < p.n_ori; ++j) {
                T distance = angles[j] - theta;
                if (distance > T(tau))
                    distance -= T(tau);
                else if (distance < T(0))
                    distance += T(tau);
                if (distance < nearest) {
                    bin = j;
                    nearest = distance;
                }
            }
            const int next = bin + 1 == p.n_ori ? 0 : bin + 1;
            int used = 0;
            for (int j = 0; j < p.n_hist; ++j) {
                const T u = std::abs(spatial[j] - xr);
                if (u > spacing)
                    continue;
                offsets[used] = j * p.n_ori;
                horizontal[used++] = 1 - inverse * u;
            }
            for (int i = 0; i < p.n_hist; ++i) {
                const T v = std::abs(spatial[i] - yr);
                if (v > spacing)
                    continue;
                const T vertical = 1 - inverse * v;
                T *row = histogram + i * row_stride;
                for (int j = 0; j < used; ++j) {
                    const T weight = vertical * horizontal[j] * magnitude;
                    const T portion = weight * angular * nearest;
                    T *cell = row + offsets[j];
                    cell[bin] += portion;
                    cell[next] += weight - portion;
                }
            }
        }
    }
    const auto norm = [&] {
        return std::sqrt(std::inner_product(histogram, histogram + count, histogram, T(0)));
    };
    const T limit = T(0.2) * norm();
    for (int j = 0; j < count; ++j)
        histogram[j] = std::min(histogram[j], limit);
    const T length = norm();
    if (!(length > T(0) && std::isfinite(length))) {
        std::fill(output, output + count, std::uint8_t(0));
        return false;
    }
    for (int j = 0; j < count; ++j) {
        const T value = 512 * histogram[j] / length;
        output[j] = value > T(0) ? std::uint8_t(std::min(value, T(255))) : std::uint8_t(0);
    }
    return true;
}

struct KeyArrays {
    sb::array_t<double, array::c_style> pos, sigma, angle;
    sb::array_t<int, array::c_style> scale, octave;
    KeyArrays(object p, object s, object sig, object o, object a)
        : pos(sb::as_c_array<double>(image_array(p))), sigma(sb::as_c_array<double>(image_array(sig))),
          angle(sb::as_c_array<double>(image_array(a))), scale(sb::as_c_array<int>(image_array(s))),
          octave(sb::as_c_array<int>(image_array(o))) {
        if (pos.ndim() != 2 || pos.shape(1) != 2 || sigma.size() != pos.shape(0) ||
            scale.size() != sigma.size() || angle.size() != sigma.size() || octave.size() != sigma.size())
            throw nb::value_error("Invalid SIFT keypoint shapes");
    }
    SiftKeypoint key(int i, int scale_count) const {
        auto k = SiftKeypoint{*pos.data(i, 0), *pos.data(i, 1), sigma.data()[i],
                              angle.data()[i], scale.data()[i], octave.data()[i]};
        if (k.scale < 0 || k.scale >= scale_count || !std::isfinite(k.row) || !std::isfinite(k.col) ||
            !(k.sigma > 0 && std::isfinite(k.sigma)))
            throw nb::value_error("Invalid SIFT keypoint");
        return k;
    }
};
template <class T>
object orient_stage(object self, object positions, object scales, object sigmas, object octaves,
                    object space) {
    auto p = options(self);
    auto n = np();
    auto dt = self.attr("float_dtype");
    auto angles = n.attr("zeros_like")(sigmas, "dtype"_a = dt);
    KeyArrays keys(positions, scales, sigmas, octaves, angles);
    list gradients, extra_indices, extra_octaves, extra_angles;
    std::vector<T> hist(p.n_bins), smooth(p.n_bins);
    for (int o = 0; o < int(nb::len(space)); ++o) {
        auto grad = n.attr("gradient")(image_array(at(space, o)));
        gradients.append(grad);
        Gradients<T> g(at(grad, 0), at(grad, 1));
        double delta = std::ldexp(1. / p.upsampling, o);
        for (int i = 0; i < keys.pos.shape(0); ++i)
            if (keys.octave.data()[i] == o) {
                auto key = keys.key(i, int(g.dy.shape(2)));
                std::vector<SiftKeypoint> extra;
                orientations(g, p, delta, key, extra, hist.data(), smooth.data());
                angles[i] = nb::float_(key.orientation);
                for (auto &more : extra) {
                    extra_indices.append(i);
                    extra_octaves.append(o);
                    extra_angles.append(more.orientation);
                }
            }
    }
    auto concat = [&](object a, object b) { return n.attr("concatenate")(nb::make_tuple(a, b)); };
    self.attr("positions") = concat(positions, positions[extra_indices]);
    self.attr("scales") = concat(scales, scales[extra_indices]);
    self.attr("sigmas") = concat(sigmas, sigmas[extra_indices]);
    self.attr("orientations") = concat(angles, extra_angles);
    self.attr("octaves") = concat(octaves, extra_octaves);
    return gradients;
}
template <class T> void describe_stage(object self, object gradient) {
    auto p = options(self);
    auto n = np();
    KeyArrays keys(self.attr("positions"), self.attr("scales"), self.attr("sigmas"), self.attr("octaves"),
                   self.attr("orientations"));
    std::vector<T> angles(p.n_ori), hist(p.n_hist * p.n_hist * p.n_ori);
    for (int j = 0; j < p.n_ori; ++j)
        angles[j] = T(tau) * T(j + 1) / T(p.n_ori);
    auto out =
        sb::as_c_array<uint8_t>(n.attr("zeros")(nb::make_tuple(keys.pos.shape(0), hist.size()), "uint8"));
    for (int o = 0; o < int(nb::len(gradient)); ++o) {
        auto grad = at(gradient, o);
        Gradients<T> g(at(grad, 0), at(grad, 1));
        double delta = std::ldexp(1. / p.upsampling, o);
        for (int i = 0; i < keys.pos.shape(0); ++i)
            if (keys.octave.data()[i] == o) {
                auto key = keys.key(i, int(g.dy.shape(2)));
                if (!descriptor(g, p, delta, key, angles.data(), hist.data(), out.mutable_data(i, 0)))
                    n.attr("divide")(n.attr("zeros")(1), 0).attr("astype")("uint8");
            }
    }
    self.attr("descriptors") = out;
}
} // namespace
object sift_space(object self, object image) {
    auto p = options(self);
    auto a = packed(image);
    rank(a, 2);
    a = floating(a);
    if (p.upsampling > 1) {
        auto rows = a.shape(0) * p.upsampling, cols = a.shape(1) * p.upsampling;
        const Py_ssize_t shape[]{rows, cols};
        auto resized = sb::empty_c_array(a.dtype(), shape, 2);
        detail::zoom_typed_into(a.data(), resized.mutable_data(), sb::pixel_type(a.dtype()),
                                {size_t(a.shape(0)), size_t(a.shape(1))}, {size_t(rows), size_t(cols)}, {});
        a = resized;
    }
    auto blur = core().attr("filters").attr("gaussian");
    auto n = np();
    list levels;
    auto layer =
        blur(a, "sigma"_a = p.upsampling * std::sqrt(p.sigma_min * p.sigma_min - p.sigma_in * p.sigma_in),
             "mode"_a = "reflect");
    auto d = object(self.attr("deltas"));
    auto scale_sigmas = object(self.attr("scalespace_sigmas"));
    auto widths = n.attr("sqrt")(n.attr("diff")(scale_sigmas * scale_sigmas, "axis"_a = 1)) /
                  d[nb::make_tuple(all(), nb::none())];
    for (int o = 0; o < int(nb::len(d)); ++o) {
        list planes;
        planes.append(layer);
        for (int j = 0; j < p.n_scales + 2; ++j) {
            layer = blur(layer, "sigma"_a = widths[nb::make_tuple(o, j)], "mode"_a = "reflect");
            planes.append(layer);
        }
        auto cube = n.attr("moveaxis")(n.attr("stack")(planes), 0, -1);
        levels.append(cube);
        layer = at(planes, p.n_scales)[nb::make_tuple(nb::slice(nb::none(), nb::none(), nb::int_(2)),
                                                      nb::slice(nb::none(), nb::none(), nb::int_(2)))];
    }
    return levels;
}
object sift_localize(object self, object dogs, object shape) {
    auto p = options(self);
    auto n = np();
    auto ss = image_array(self.attr("scalespace_sigmas"));
    rank(ss, 2);
    bool promoted = false;
    std::vector<SiftKeypoint> keys;
    int height = nb::cast<int>(at(shape, 0)), width = nb::cast<int>(at(shape, 1));
    for (int o = 0; o < int(nb::len(dogs)); ++o) {
        auto a = packed(at(dogs, o));
        rank(a, 3);
        if (o >= ss.shape(0) || a.shape(2) > ss.shape(1) || ss.shape(1) < 2 ||
            *std::max_element(a.shape(), a.shape() + 3) > INT_MAX)
            throw nb::value_error("Invalid SIFT octave dimensions");
        if (a.dtype().num() == NPY_FLOAT)
            localize(sb::as_c_array<float>(a), ss, p, height, width, o, keys, promoted);
        else
            localize(sb::as_c_array<double>(a), ss, p, height, width, o, keys, promoted);
    }
    if (keys.empty())
        throw std::runtime_error("SIFT found no features. Try passing in an image containing greater "
                                 "intensity contrasts between adjacent pixels.");
    auto pos = sb::alloc_c_array<double>({Py_ssize_t(keys.size()), 2}),
         sigma = sb::alloc_c_array<double>({Py_ssize_t(keys.size())});
    auto scales = sb::alloc_c_array<Py_ssize_t>({Py_ssize_t(keys.size())}),
         octaves = sb::alloc_c_array<Py_ssize_t>({Py_ssize_t(keys.size())});
    for (size_t i = 0; i < keys.size(); ++i) {
        *pos.mutable_data(i, 0) = keys[i].row;
        *pos.mutable_data(i, 1) = keys[i].col;
        sigma.mutable_data()[i] = keys[i].sigma;
        scales.mutable_data()[i] = keys[i].scale;
        octaves.mutable_data()[i] = keys[i].octave;
    }
    return nb::make_tuple(promoted ? object(pos) : pos.attr("astype")(self.attr("float_dtype")), scales,
                          sigma, octaves);
}
object sift_orient(object self, object points, object scales, object sigmas, object octaves, object space) {
    return self.attr("float_dtype").is(np().attr("float32"))
               ? orient_stage<float>(self, points, scales, sigmas, octaves, space)
               : orient_stage<double>(self, points, scales, sigmas, octaves, space);
}
void sift_describe(object self, object grad) {
    if (self.attr("float_dtype").is(np().attr("float32")))
        describe_stage<float>(self, grad);
    else
        describe_stage<double>(self, grad);
}
} // namespace slimcv::feature_api
