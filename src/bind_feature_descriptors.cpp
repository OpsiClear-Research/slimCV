#include "slimcv/feature_descriptors.hpp"
#include "bind_array_storage.hpp"
#include "bind_helpers.hpp"

#include "bind_numpy.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

namespace nb = nanobind;
using namespace slimcv;

namespace {

enum class Pixel { unsupported, u8, f32, f64, u64 };

Pixel prepare(const slimcv::bindings::array& array, int min_ndim = 2, int max_ndim = 2) {
    if (!slimcv::bindings::is_exact_ndarray(array) ||
        array.ndim() < min_ndim || array.ndim() > max_ndim ||
        !(array.flags() & slimcv::bindings::array::c_style) || !array.writeable() ||
        !slimcv::bindings::is_aligned(array))
        return Pixel::unsupported;
    for (Py_ssize_t axis = 0; axis < array.ndim(); ++axis) {
        if (array.shape(axis) <= 0 || array.shape(axis) > (1 << 24)) return Pixel::unsupported;
    }
    if (array.size() > (1 << 26)) return Pixel::unsupported;
    const auto dtype = array.dtype();
    if (slimcv::bindings::has_metadata(dtype)) return Pixel::unsupported;
    Pixel pixel = Pixel::unsupported;
    if (dtype.char_() == 'B' && dtype.equal(slimcv::bindings::dtype::of<std::uint8_t>())) pixel = Pixel::u8;
    if (dtype.char_() == 'f' && dtype.equal(slimcv::bindings::dtype::of<float>())) pixel = Pixel::f32;
    if (dtype.char_() == 'd' && dtype.equal(slimcv::bindings::dtype::of<double>())) pixel = Pixel::f64;
    if (dtype.kind() == 'u' && dtype.equal(slimcv::bindings::dtype::of<std::uint64_t>())) pixel = Pixel::u64;
    if (pixel != Pixel::unsupported) bindings::check_array_storage(array);
    return pixel;
}

template<class T>
bool finite_pixels(const T* p, std::size_t size) {
    if constexpr (std::is_floating_point_v<T>) {
        return std::all_of(p, p + size, [](T v) { return std::isfinite(v); });
    }
    return true;
}

bool addressable(std::initializer_list<Py_ssize_t> dims) {
    Py_ssize_t elements = 1;
    for (auto d : dims) {
        if (d <= 0 || d > (PY_SSIZE_T_MAX / 8) / elements) return false;
        elements *= d;
    }
    return true;
}

template<class Input>
constexpr Pixel expected_pixel() {
    if constexpr (std::is_same_v<Input, std::uint8_t>) return Pixel::u8;
    else if constexpr (std::is_same_v<Input, float>) return Pixel::f32;
    else return Pixel::f64;
}

template<class Input, class Output>
nb::object hog_result(const slimcv::bindings::array& array, const HogOptions& o, bool visualize,
                      bool transform_sqrt, bool flatten) {
    const auto nr = o.rows / o.cell_rows - o.block_rows + 1;
    const auto nc = o.cols / o.cell_cols - o.block_cols + 1;
    if (!addressable({nr, nc, o.block_rows, o.block_cols, o.orientations})) return nb::none();
    const std::vector<Py_ssize_t> shape = flatten
        ? std::vector<Py_ssize_t>{Py_ssize_t(nr) * nc * o.block_rows * o.block_cols * o.orientations}
        : std::vector<Py_ssize_t>{nr, nc, o.block_rows, o.block_cols, o.orientations};
    slimcv::bindings::array_t<Output> output(shape), view;
    if (visualize) view = slimcv::bindings::array_t<Output>({o.rows, o.cols});
    if (prepare(array, 2, 3) != expected_pixel<Input>() ||
        array.shape(0) != o.rows || array.shape(1) != o.cols ||
        (array.ndim() == 2 ? 1 : array.shape(2)) != o.channels)
        throw nb::value_error("HOG input changed during allocation");
    auto* hist = output.mutable_data();
    auto* view_data = visualize ? view.mutable_data() : nullptr;
    const auto* source = static_cast<const Input*>(array.data());
    const auto count = static_cast<std::size_t>(array.size());
    bool supported = true;
    {
        nb::gil_scoped_release release;
        if (transform_sqrt) {
            std::vector<Output> transformed(count);
            for (std::size_t i = 0; i < count; ++i) {
                if (!(source[i] >= 0) || !std::isfinite(source[i])) {
                    supported = false;
                    break;
                }
                transformed[i] = std::sqrt(Output(source[i]));
            }
            if (supported) hog_into(transformed.data(), o, hist, view_data);
        } else {
            supported = finite_pixels(source, count);
            if (supported) hog_into(source, o, hist, view_data);
        }
    }
    if (!supported) return nb::none();
    if (visualize) return nb::make_tuple(output, view);
    return output;
}

template<class Input, class Output>
nb::object daisy_result(const slimcv::bindings::array& array, const DaisyOptions& o,
                        const std::vector<double>& sigmas, const std::vector<double>& radii) {
    const int oh = 1 + (o.rows - 2 * o.radius - 1) / o.step;
    const int ow = 1 + (o.cols - 2 * o.radius - 1) / o.step;
    const auto width = (Py_ssize_t{o.rings} * o.histograms + 1) * o.orientations;
    if (!addressable({oh, ow, width})) return nb::none();
    slimcv::bindings::array_t<Output> output({Py_ssize_t(oh), Py_ssize_t(ow), width});
    if (prepare(array) != expected_pixel<Input>() ||
        array.shape(0) != o.rows || array.shape(1) != o.cols)
        throw nb::value_error("DAISY input changed during allocation");
    const auto* source = static_cast<const Input*>(array.data());
    auto* dest = output.mutable_data();
    const auto* sigma_values = sigmas.data();
    const auto* radius_values = radii.data();
    {
        nb::gil_scoped_release release;
        daisy_into(source, o, sigma_values, radius_values, dest);
    }
    return output;
}

template<class Input, class T = Input>
nb::object template_result(const slimcv::bindings::array& image, const slimcv::bindings::array& pattern, bool pad, double constant) {
    const TemplateMatchOptions options{static_cast<int>(image.shape(0)), static_cast<int>(image.shape(1)),
                                       static_cast<int>(pattern.shape(0)), static_cast<int>(pattern.shape(1)),
                                       pad, constant};
    const int rows = pad ? options.rows : options.rows - options.template_rows + 1;
    const int cols = pad ? options.cols : options.cols - options.template_cols + 1;
    slimcv::bindings::array_t<T> output({rows, cols});
    if (prepare(image) != expected_pixel<Input>() || prepare(pattern) != expected_pixel<Input>() ||
        image.shape(0) != options.rows || image.shape(1) != options.cols ||
        pattern.shape(0) != options.template_rows || pattern.shape(1) != options.template_cols)
        throw nb::value_error("match_template inputs changed during allocation");
    auto* dest = output.mutable_data();
    const auto* input = static_cast<const Input*>(image.data());
    const auto* needle = static_cast<const Input*>(pattern.data());
    const auto image_count = image.size(), pattern_count = pattern.size();
    bool ok;
    {
        nb::gil_scoped_release release;
        if constexpr (std::is_same_v<Input, T>) {
            ok = match_template_into(input, needle, options, dest);
        } else {
            const std::vector<T> values(input, input + image_count);
            const std::vector<T> weights(needle, needle + pattern_count);
            ok = match_template_into(values.data(), weights.data(), options, dest);
        }
    }
    if (!ok) return nb::none();
    return output;
}

template<class T>
nb::object basic_result(const slimcv::bindings::array& array, const BasicFeatureOptions& o, const std::vector<double>& sigmas) {
    const auto per_scale = int(o.intensity) + int(o.edges) + 2 * int(o.texture);
    const auto features = Py_ssize_t(o.channels) * per_scale * static_cast<Py_ssize_t>(sigmas.size());
    if (!addressable({o.rows, o.cols, features})) return nb::none();
    slimcv::bindings::array_t<float> output({Py_ssize_t(o.rows), Py_ssize_t(o.cols), features});
    if (prepare(array, 2, 3) != expected_pixel<T>() ||
        array.shape(0) != o.rows || array.shape(1) != o.cols ||
        (array.ndim() == 2 ? 1 : array.shape(2)) != o.channels)
        throw nb::value_error("multiscale basic features input changed during allocation");
    auto* dest = output.mutable_data();
    const auto* source = static_cast<const T*>(array.data());
    const auto count = static_cast<std::size_t>(array.size());
    const auto* sigma_values = sigmas.data();
    const auto sigma_count = static_cast<int>(sigmas.size());
    bool supported;
    {
        nb::gil_scoped_release release;
        supported = finite_pixels(source, count);
        if (supported) multiscale_basic_features_into(source, o, sigma_values, sigma_count, dest);
    }
    if (!supported) return nb::none();
    return output;
}

} // namespace

void bind_feature_descriptors(nb::module_& module) {
    module.def("local_binary_pattern_u8", [](const slimcv::bindings::array& image, int points, double radius, int method) -> nb::object {
        if (points <= 0 || points > 64 || !std::isfinite(radius) || radius < 0 || radius > 1e6 ||
            method < 0 || method > 4 || (method <= 1 && points > 31) ||
            prepare(image) != Pixel::u8) return nb::none();
        const auto rows = static_cast<int>(image.shape(0)), cols = static_cast<int>(image.shape(1));
        slimcv::bindings::array_t<double> output({rows, cols});
        if (prepare(image) != Pixel::u8 || image.shape(0) != rows || image.shape(1) != cols)
            throw nb::value_error("LBP input changed during allocation");
        const auto* source = static_cast<const std::uint8_t*>(image.data());
        auto* dest = output.mutable_data();
        {
            nb::gil_scoped_release release;
            local_binary_pattern_into(source, rows, cols, points, radius, static_cast<LbpMethod>(method), dest);
        }
        return output;
    }, nb::arg("image").noconvert(), nb::arg("points"), nb::arg("radius"), nb::arg("method"));

    module.def("multiblock_lbp_native", [](const slimcv::bindings::array& image, int r, int c, int w, int h) -> nb::object {
        const auto type = prepare(image);
        if (type != Pixel::f32 && type != Pixel::f64 && type != Pixel::u64) return nb::none();
        if (r < 0 || c < 0 || w <= 0 || h <= 0 ||
            r >= image.shape(0) || c >= image.shape(1) ||
            h > (image.shape(0) - r) / 3 || w > (image.shape(1) - c) / 3)
            throw nb::value_error("the 3x3 LBP grid must fit inside the integral image");
        const int cols = static_cast<int>(image.shape(1));
        const auto* data = image.data();
        const auto count = image.size();
        int result = 0;
        bool compatible = true;
        {
            nb::gil_scoped_release release;
            if (type == Pixel::f32) result = multiblock_lbp(static_cast<const float*>(data), cols, r, c, w, h);
            else {
                const auto* doubles = static_cast<const double*>(data);
                if (type == Pixel::f64) {
                    // NumPy converts the whole table and can warn on overflow,
                    // including entries beyond the 3x3 window.
                    compatible = std::none_of(doubles, doubles + count, [](double v) {
                        return std::abs(v) > std::numeric_limits<float>::max() && std::isfinite(v);
                    });
                }
                // Only four grid boundary coordinates per axis can contribute.
                float grid[16]{};
                for (int y = 0; compatible && y < 4; ++y) {
                    const auto row = r + y * h - 1;
                    if (row < 0) continue;
                    for (int x = 0; x < 4; ++x) {
                        const auto col = c + x * w - 1;
                        if (col < 0) continue;
                        const auto i = std::size_t(row) * cols + col;
                        grid[y * 4 + x] = type == Pixel::f64
                            ? static_cast<float>(doubles[i])
                            : static_cast<float>(static_cast<const std::uint64_t*>(data)[i]);
                    }
                }
                if (compatible) result = multiblock_lbp(grid, 4, 1, 1, 1, 1);
            }
        }
        if (!compatible) return nb::none();
        return nb::int_(result);
    }, nb::arg("image").noconvert(), nb::arg("r"), nb::arg("c"), nb::arg("width"), nb::arg("height"));

    module.def("hog_native", [](const slimcv::bindings::array& image, int bins, int cr, int cc, int br,
                               int bc, int norm, bool visualize, bool sqrt, bool flatten) -> nb::object {
        const auto type = prepare(image, 2, 3);
        if (type == Pixel::unsupported || type == Pixel::u64 || bins < 1 || bins > 128 ||
            cr < 1 || cc < 1 || br < 1 || bc < 1 || norm < 0 || norm > 3 ||
            (visualize && std::min(cr, cc) < 2))
            return nb::none();
        const HogOptions options{static_cast<int>(image.shape(0)), static_cast<int>(image.shape(1)),
                                 image.ndim() == 2 ? 1 : static_cast<int>(image.shape(2)),
                                 cr, cc, br, bc, bins, static_cast<HogNorm>(norm)};
        if (cr > options.rows || cc > options.cols || br > options.rows / cr || bc > options.cols / cc ||
            cr > std::numeric_limits<int>::max() / cc) return nb::none();
        if (type == Pixel::u8) return hog_result<std::uint8_t, double>(image, options, visualize, sqrt, flatten);
        if (type == Pixel::f32) return hog_result<float, float>(image, options, visualize, sqrt, flatten);
        return hog_result<double, double>(image, options, visualize, sqrt, flatten);
    }, nb::arg("image").noconvert(), nb::arg("bins"), nb::arg("cell_rows"), nb::arg("cell_cols"),
       nb::arg("block_rows"), nb::arg("block_cols"), nb::arg("norm"), nb::arg("visualize"),
       nb::arg("sqrt"), nb::arg("flatten"));

    module.def("daisy_native", [](const slimcv::bindings::array& image, int step, int radius, int histograms, int orientations,
                                 int norm, const std::vector<double>& sigmas,
                                 const std::vector<double>& radii) -> nb::object {
        const auto type = prepare(image);
        if (type == Pixel::unsupported || type == Pixel::u64 || step <= 0 || radius <= 0 ||
            radius > (std::min(image.shape(0), image.shape(1)) - 1) / 2 ||
            histograms <= 0 || histograms > 128 || orientations <= 0 || orientations > 64 ||
            norm < 0 || norm > 3 || radii.empty() || radii.size() > 64 || sigmas.size() != radii.size() + 1 ||
            !std::all_of(radii.begin(), radii.end(), [=](double r) { return r >= 0 && r <= radius; }) ||
            !std::all_of(sigmas.begin(), sigmas.end(), [](double s) { return s >= 0 && s <= 256; }))
            return nb::none();
        const DaisyOptions options{static_cast<int>(image.shape(0)), static_cast<int>(image.shape(1)), step, radius,
                                   static_cast<int>(radii.size()), histograms, orientations, static_cast<DaisyNorm>(norm)};
        if (type == Pixel::u8) return daisy_result<std::uint8_t, double>(image, options, sigmas, radii);
        if (type == Pixel::f32) return daisy_result<float, float>(image, options, sigmas, radii);
        return daisy_result<double, double>(image, options, sigmas, radii);
    }, nb::arg("image").noconvert(), nb::arg("step"), nb::arg("radius"), nb::arg("histograms"),
       nb::arg("orientations"), nb::arg("norm"), nb::arg("sigmas"), nb::arg("radii"));

    module.def("match_template_native", [](const slimcv::bindings::array& image, const slimcv::bindings::array& pattern,
                                          bool pad, double constant) -> nb::object {
        const auto type = prepare(image);
        if ((type != Pixel::f32 && type != Pixel::f64 && type != Pixel::u8) || type != prepare(pattern) ||
            pattern.shape(0) > image.shape(0) || pattern.shape(1) > image.shape(1) ||
            !std::isfinite(constant) || (type == Pixel::f32 && std::abs(constant) > std::numeric_limits<float>::max()))
            return nb::none();
        if (type == Pixel::f32) return template_result<float>(image, pattern, pad, constant);
        if (type == Pixel::u8) return template_result<std::uint8_t, double>(image, pattern, pad, constant);
        return template_result<double>(image, pattern, pad, constant);
    }, nb::arg("image").noconvert(), nb::arg("template").noconvert(), nb::arg("pad"), nb::arg("constant"));

    module.def("multiscale_basic_features_native", [](const slimcv::bindings::array& image, bool intensity, bool edges,
                                                      bool texture, const std::vector<double>& sigmas) -> nb::object {
        const auto type = prepare(image, 2, 3);
        if (type == Pixel::unsupported || type == Pixel::u64 || !(intensity || edges || texture) ||
            (texture && std::min(image.shape(0), image.shape(1)) < 2) ||
            sigmas.empty() || sigmas.size() > 64 ||
            !std::all_of(sigmas.begin(), sigmas.end(), [](double s) { return s > 0 && s <= 256; }))
            return nb::none();
        const BasicFeatureOptions options{static_cast<int>(image.shape(0)), static_cast<int>(image.shape(1)),
                                          image.ndim() == 2 ? 1 : static_cast<int>(image.shape(2)),
                                          intensity, edges, texture};
        if (type == Pixel::u8) return basic_result<std::uint8_t>(image, options, sigmas);
        if (type == Pixel::f32) return basic_result<float>(image, options, sigmas);
        return basic_result<double>(image, options, sigmas);
    }, nb::arg("image").noconvert(), nb::arg("intensity"), nb::arg("edges"), nb::arg("texture"), nb::arg("sigmas"));
}
