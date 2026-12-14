#include "slimcv/gradient_nd.hpp"
#include "slimcv/pipeline_image.hpp"
#include "slimcv/pipeline_tuning.hpp"
#include "slimcv/runtime.hpp"
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {
using slimcv::EdgeFilter;
using slimcv::PixelType;
using slimcv::get_num_threads;
using slimcv::gradient_nd_into;
using slimcv::set_num_threads;
constexpr std::array filters{EdgeFilter::sobel, EdgeFilter::prewitt, EdgeFilter::scharr};
using Border = slimcv::GaussianBorder;

void require(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

void lines() {
    constexpr std::array<std::size_t, 1> shape{4};
    constexpr double input[]{4, 2, -1, 3};
    for (auto filter : filters) {
        // Sentinels also catch accidentally writing additional planes/channels.
        std::array<double, 6> out{42, 0, 0, 0, 0, 43};
        gradient_nd_into(input, out.data() + 1, PixelType::float64, shape, filter);
        require(out == std::array<double, 6>{42, -2, -5, 1, 4, 43}, "1D default lost sign or changed size");
        auto check = [&](Border border, double left, double right) {
            gradient_nd_into(input, out.data() + 1, PixelType::float64, shape, filter, 0, border, 1.25);
            require(out == std::array<double, 6>{42, left, -5, 1, right, 43}, "wrong 1D halo");
        };
        check(Border::reflect, -2, 4);
        check(Border::nearest, -2, 4);
        check(Border::mirror, 0, 0);
        check(Border::wrap, -1, 5);
        check(Border::constant, .75, 2.25);
    }
    constexpr std::array<std::size_t, 1> one{1}, three{3};
    std::array<double, 3> out{9, 9, 9};
    gradient_nd_into(input, out.data(), PixelType::float64, one, EdgeFilter::sobel);
    require(out == std::array<double, 3>{0, 9, 9}, "singleton gradient");
    constexpr std::int16_t signed_input[]{-32768, 0, 32767};
    gradient_nd_into(signed_input, out.data(), PixelType::int16, three, EdgeFilter::prewitt);
    require(out == std::array<double, 3>{1, 2, 1}, "signed normalization must clip the asymmetric minimum");
    constexpr std::uint8_t bits[]{0, 2, 255};
    gradient_nd_into(bits, out.data(), PixelType::boolean, three, EdgeFilter::scharr);
    require(out == std::array<double, 3>{1, 1, 0}, "boolean nonzero samples must represent one");
    const float values[]{1, 0, -std::nextafter(1.f, 2.f)};
    float response[3];
    gradient_nd_into(values, response, PixelType::float32, three, EdgeFilter::sobel);
    require(response[1] == -2.f && response[2] == values[2], "signed float32 tie rounding");

    constexpr std::array<std::size_t, 1> two{2}, nine{9};
    constexpr float pair[]{1, 1};
    const auto pad = std::nextafter(1., 0.);
    gradient_nd_into(pair, response, PixelType::float32, two, EdgeFilter::sobel, 0, Border::constant, pad);
    require(response[0] == float(1. - pad) && response[1] == -response[0], "1D padding rounded before subtraction");
    gradient_nd_into(pair, response, PixelType::float32, one, EdgeFilter::prewitt, -1, Border::constant,
                     std::numeric_limits<double>::infinity());
    require(std::isnan(response[0]), "singleton must evaluate both infinite halo taps");

    constexpr std::uint8_t bytes[]{254, 0, 255, 2, 17, 0, 254, 0, 255};
    std::array<double, 9> normalized;
    gradient_nd_into(bytes, normalized.data(), PixelType::uint8, nine, EdgeFilter::scharr);
    require(normalized[1] == 1. - 254. * (1. / 255.) && normalized[7] == normalized[1],
            "1D integer samples must be normalized individually");
}

template<class T>
void line_specials() {
    constexpr auto type = std::is_same_v<T, float> ? PixelType::float32 : PixelType::float64;
    constexpr std::array<std::size_t, 1> shape{21};
    std::array<T, 21> input{}, output;
    const auto inf = std::numeric_limits<T>::infinity();
    input[2] = input[20] = -T(0);
    if constexpr (std::is_same_v<T, float>) {
        // Exercise the eight-wide finite path before the NaNs and infinities
        // force the four-wide ordered products and the scalar tail.
        gradient_nd_into(input.data(), output.data(), type, shape, EdgeFilter::prewitt);
        require(output[1] == 0 && !std::signbit(output[1]), "finite 1D float32 derivative lost positive zero");
    }
    input[1] = input[19] = std::numeric_limits<T>::quiet_NaN();
    input[3] = input[5] = inf;
    input[4] = 1;
    input[6] = 6;
    gradient_nd_into(input.data(), output.data(), type, shape, EdgeFilter::prewitt);
    for (auto x : {1, 19})
        require(output[x] == 0 && !std::signbit(output[x]), "zero sign or NaN center changed in 1D");
    require(std::isnan(output[0]) && std::isnan(output[2]) && std::isnan(output[4]) &&
            output[5] == 5 && output[6] == -inf && std::isnan(output[20]), "wrong 1D nonfinite support");
}

template<std::size_t Rank>
auto coordinates(std::size_t i, const std::array<std::size_t, Rank>& shape) {
    std::array<std::size_t, Rank> result;
    for (auto d = Rank; d-- > 0;) {
        result[d] = i % shape[d];
        i /= shape[d];
    }
    return result;
}

template<class T, std::size_t Rank>
void affine(const std::array<std::size_t, Rank>& shape) {
    constexpr auto type = std::is_same_v<T, float> ? PixelType::float32 : PixelType::float64;
    constexpr double slope[]{-4, 2, -1.5, 3};
    std::size_t count = 1;
    for (auto n : shape) count *= n;
    std::vector<T> image(count), output(count);
    for (std::size_t i = 0; i < count; ++i) {
        const auto coord = coordinates(i, shape);
        for (std::size_t d = 0; d < Rank; ++d) image[i] += T(slope[d] * double(coord[d]));
    }
    for (auto filter : filters) for (int axis = -1; axis < int(Rank); ++axis) {
        gradient_nd_into(image.data(), output.data(), type, shape, filter, axis);
        for (std::size_t i = 0; i < count; ++i) {
            const auto coord = coordinates(i, shape);
            double expected = 0;
            for (std::size_t d = 0; d < Rank; ++d) {
                // A ramp gains one slope per distinct neighbour. Singleton
                // directions are zero, but still count towards the RMS divisor.
                const double g = slope[d] * ((coord[d] > 0) + (coord[d] + 1 < shape[d]));
                if (axis < 0) expected += g * g;
                else if (int(d) == axis) expected = g;
            }
            if (axis < 0) expected = std::sqrt(expected / double(Rank));
            require(std::abs(output[i] - expected) < (type == PixelType::float32 ? 2e-6 : 2e-12),
                    "wrong reflected ramp, directional sign or magnitude divisor");
        }
    }
}

void corner_impulse() {
    constexpr std::array<std::size_t, 4> shape{3, 4, 5, 23};
    std::vector<std::uint8_t> image(3 * 4 * 5 * 23);
    image.front() = 173;
    std::vector<double> output(image.size());
    for (auto filter : filters) {
        const auto outer = filter == EdgeFilter::sobel ? .25 : filter == EdgeFilter::scharr ? 3./16 : 1./3;
        const auto center = 1 - 2 * outer;
        for (auto border : {Border::reflect, Border::nearest, Border::mirror, Border::wrap, Border::constant}) {
            const bool repeat = border == Border::reflect || border == Border::nearest;
            for (int axis = -1; axis < 4; ++axis) {
                gradient_nd_into(image.data(), output.data(), PixelType::uint8, shape, filter, axis, border, 0.);
                for (std::size_t i = 0; i < image.size(); ++i) {
                    const auto coord = coordinates(i, shape);
                    // A point at the origin factors into four line impulses.
                    double expected = 0;
                    for (int d = 0; d < 4; ++d) {
                        if (axis >= 0 && axis != d) continue;
                        double value = 173. / 255;
                        for (int j = 0; j < 4; ++j) {
                            const int left = coord[j] == 1 || (repeat && coord[j] == 0);
                            const int right = border == Border::wrap && coord[j] + 1 == shape[j];
                            value *= d == j ? right - left : outer * (left + right) + center * (coord[j] == 0);
                        }
                        expected += axis < 0 ? value * value : value;
                    }
                    if (axis < 0) expected = std::sqrt(expected / 4);
                    require(std::abs(output[i] - expected) < 2e-15, "wrong 4D support, smoothing or border");
                }
            }
        }
    }
}

void special_values() {
    constexpr std::array<std::size_t, 3> shape{3, 2, 19};
    std::vector<float> image(3 * 2 * 19, 4.f), output(image.size());
    gradient_nd_into(image.data(), output.data(), PixelType::float32, shape, EdgeFilter::scharr,
                     -1, Border::constant, 4.);
    for (float value : output) require(value == 0, "nonzero constant must fill the entire 3D halo");
    constexpr auto middle = 2 * 19 + 8;
    image[middle] = std::numeric_limits<float>::quiet_NaN();
    gradient_nd_into(image.data(), output.data(), PixelType::float32, shape, EdgeFilter::sobel, 0);
    require(output[middle] == 0 && std::isnan(output[middle - 2 * 19]) && std::isnan(output[middle + 2 * 19 + 1]),
            "zero derivative weights must not propagate NaN");
}

template<class Exception = std::invalid_argument, class F>
void rejects(F invoke) {
    try { invoke(); } catch (const Exception&) { return; }
    throw std::runtime_error("accepted invalid gradient arguments");
}

void guards() {
    constexpr std::array<std::size_t, 1> line{3}, empty{0};
    constexpr std::array<std::size_t, 5> five{1, 1, 1, 1, 1};
    constexpr std::array<std::size_t, 3> huge{2, std::numeric_limits<std::size_t>::max() / 3, 2};
    std::array<double, 8> pixels{1, 2, 3, 4, 5, 6, 7, 8};
    const auto before = pixels;
    const auto* src = pixels.data();
    auto* dst = pixels.data() + 4;
    const auto run = [&](const void* in, void* out, std::span<const std::size_t> shape,
                         int axis = -1, EdgeFilter filter = EdgeFilter::sobel) {
        gradient_nd_into(in, out, PixelType::float64, shape, filter, axis);
    };
    rejects([&] { run(src, dst, {}); });
    rejects([&] { run(src, dst, empty); });
    rejects([&] { run(src, dst, five); });
    rejects<std::overflow_error>([&] { run(src, dst, huge); });
    rejects([&] { run(nullptr, dst, line); });
    rejects([&] { run(src, nullptr, line); });
    rejects([&] { run(src, pixels.data() + 2, line); });
    rejects([&] { run(src + 2, pixels.data(), line); });
    rejects([&] { run(src, reinterpret_cast<std::byte*>(dst) + 1, line); });
    rejects([&] { run(src, dst, line, -2); });
    rejects([&] { run(src, dst, line, 1); });
    rejects([&] { run(src, dst, line, 0, EdgeFilter(99)); });
    rejects([&] { gradient_nd_into(src, dst, PixelType(99), line, EdgeFilter::sobel); });
    rejects([&] { gradient_nd_into(src, dst, PixelType::float64, line, EdgeFilter::sobel, 0, Border(99), 0.); });
    require(pixels == before, "validation must precede all writes");
}

void sobel_binary_grids() {
    using namespace slimcv::pipeline;
    ImageEngine engine;
    const Transform ops[] = {{Op::sobel}};
    for (std::size_t cols : {7u, 19u}) {
        const std::array<std::size_t, 3> shape{3, 5, cols};
        std::vector<float> image(15 * cols), expected(image.size()), actual(image.size());
        const auto view = View::from_shape(image.data(), shape, DType::f32);
        const auto check = [&] {
            gradient_nd_into(image.data(), expected.data(), PixelType::float32, shape, EdgeFilter::sobel);
            engine.run_into(view, ops, actual.data());
            require(!std::memcmp(actual.data(), expected.data(), image.size() * sizeof(float)),
                    "binary-grid Sobel changed component rounding or lost a low bit");
        };
        // Near the signed accumulator limit, with a different exponent for
        // each run. The last scale puts squared responses in the subnormals.
        for (int exponent : {0, 19, -69}) {
            for (std::size_t i = 0; i < image.size(); ++i) {
                const auto value = i < 5 * cols ? -0x1.fffffep0f : i >= 10 * cols ? 0x1.fffffep0f :
                                   float((i * 731) % 1021) / 1024.f;
                image[i] = std::ldexp(value, exponent);
            }
            check();
        }
        // Only the last site violates the grid; it must not be truncated.
        for (auto& x : image) x = -0.f;
        image.front() = 1.f;
        image.back() = 0x1.6p-24f;
        check();
    }
}

void reflected_volume(const std::array<std::size_t, 3>& shape) {
    using namespace slimcv::pipeline;
    const auto count = shape[0] * shape[1] * shape[2];
    std::vector<float> image(count), expected(count), actual(count + 2, -1.f);
    const auto view = View::from_shape(image.data(), shape, DType::f32);
    ImageEngine engine;
    const int previous = get_num_threads();
    for (auto filter : {EdgeFilter::sobel, EdgeFilter::scharr}) {
        const Transform ops[] = {{filter == EdgeFilter::sobel ? Op::sobel : Op::scharr}};
        const auto check = [&] {
            set_num_threads(1);
            gradient_nd_into(image.data(), expected.data(), PixelType::float32, shape, filter);
#ifdef _OPENMP
            set_num_threads(4);
#endif
            engine.run_into(view, ops, actual.data() + 1);
            require(actual.front() == -1.f && actual.back() == -1.f &&
                    !std::memcmp(actual.data() + 1, expected.data(), count * sizeof(float)),
                    "partitioned volume changed or overran the reflected magnitude");
        };
        for (std::size_t i = 0; i < count; ++i)
            image[i] = i % 7 ? float((i*73 + i/23) % 1021) / 1021.f - .5f : -0.f;
        check();
        if (shape[0] > 1) {
            // The large opposite contributions cancel after the intervening
            // unit tap has rounded away in the ordered Z derivative.
            const auto plane = shape[1] * shape[2], center = count / 2;
            image[center-plane] = image[center+plane] = 0x1p60f;
            image[center-plane+1] = 1.f;
            check();
        }
    }
    set_num_threads(previous);
}

#ifdef _OPENMP
template<std::size_t Rank>
void partitioned_rows(const std::array<std::size_t, Rank>& shape, int axis, Border border) {
    std::size_t count = 1;
    for (auto extent : shape) count *= extent;
    std::vector<float> image(count), one(count), four(count);
    for (std::size_t i = 0; i < image.size(); ++i) image[i] = float(i * 73 % 1021) / 1021.f - .5f;
    const int previous = get_num_threads();
    set_num_threads(1);
    gradient_nd_into(image.data(), one.data(), PixelType::float32, shape, EdgeFilter::prewitt, axis, border, -.625);
    set_num_threads(4);
    gradient_nd_into(image.data(), four.data(), PixelType::float32, shape, EdgeFilter::prewitt, axis, border, -.625);
    set_num_threads(previous);
    require(!std::memcmp(one.data(), four.data(), image.size() * sizeof(float)), "worker-dependent row results");
}
#endif
} // namespace

int main() try {
    slimcv::pipeline::set_tuning_path("");
    lines();
    line_specials<float>();
    line_specials<double>();
    affine<float, 3>({3, 4, 21});
    affine<double, 4>({2, 3, 4, 17});
    affine<double, 4>({2, 3, 19, 1});
    affine<float, 4>({1, 5, 1, 1});
    corner_impulse();
    special_values();
    guards();
    sobel_binary_grids();
    reflected_volume({17, 123, 129}); // uneven row cuts and odd SIMD tails
    reflected_volume({33, 127, 255}); // shared range check before any worker writes
    reflected_volume({1, 1, 49157});  // fewer rows than workers; cuts inside the only row
#ifdef _OPENMP
    // Uneven cuts inside rows, including dense derivatives below the pixel cutoff.
    partitioned_rows(std::array<std::size_t, 1>{262159}, 0, Border::wrap);
    partitioned_rows(std::array<std::size_t, 3>{7, 55, 683}, -1, Border::reflect);
    partitioned_rows(std::array<std::size_t, 3>{7, 31, 547}, 1, Border::wrap);
    partitioned_rows(std::array<std::size_t, 4>{3, 5, 17, 131}, -1, Border::constant);
#endif
} catch (const std::exception& error) {
    std::cerr << "FAIL native gradient SDK (AVX2=" << slimcv::has_avx2() << "): " << error.what() << '\n';
    return 1;
}
