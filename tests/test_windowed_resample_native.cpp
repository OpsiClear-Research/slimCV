#include "slimcv/windowed_resample.hpp"
#include "slimcv/runtime.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {

using slimcv::PixelType;
using slimcv::ResampleKernel;
using slimcv::WindowedResampleOptions;
using slimcv::windowed_resample_into;

constexpr std::array kernels{ResampleKernel::nearest, ResampleKernel::box, ResampleKernel::bilinear,
                             ResampleKernel::hamming, ResampleKernel::bicubic, ResampleKernel::lanczos};

template<class T>
constexpr PixelType pixel_type = std::is_same_v<T, std::uint8_t> ? PixelType::uint8 :
                                 std::is_same_v<T, float> ? PixelType::float32 : PixelType::float64;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template<class Exception, class F>
void expect_error(F call) {
    try {
        call();
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error("expected resample validation error");
}

template<class T>
std::vector<T> resize(const std::vector<T>& src, std::size_t sh, std::size_t sw,
                      std::size_t dh, std::size_t dw, std::size_t channels,
                      const WindowedResampleOptions& options) {
    std::vector<T> result(dh * dw * channels);
    windowed_resample_into(src.data(), result.data(), pixel_type<T>, sh, sw, dh, dw, channels, options);
    return result;
}

template<class T>
void check_constants() {
    constexpr std::array<std::array<std::size_t, 4>, 5> shapes{{
        {1, 1, 1, 1}, {1, 1, 13, 17}, {1, 13, 1, 3}, {13, 1, 3, 1}, {37, 53, 19, 29}
    }};
    const std::array<T, 4> pixel = [] {
        if constexpr (std::is_floating_point_v<T>) return std::array<T, 4>{T(0.29), T(0.63), T(0.91), T(0.37)};
        else return std::array<T, 4>{37, 111, 173, 237};
    }();
    for (const auto kernel : kernels) {
        for (std::size_t channels = 1; channels <= 4; ++channels) {
            for (const bool alpha : {false, true}) {
                for (const auto& [sh, sw, dh, dw] : shapes) {
                    std::vector<T> src(sh * sw * channels);
                    for (std::size_t i = 0; i < src.size(); ++i) src[i] = pixel[i % channels];
                    WindowedResampleOptions options;
                    options.kernel = kernel;
                    options.reducing_gap = 2.5;
                    options.premultiply_alpha = alpha;
                    const auto dst = resize(src, sh, sw, dh, dw, channels, options);
                    for (std::size_t i = 0; i < dst.size(); ++i) {
                        require(dst[i] == pixel[i % channels], "constant image changed");
                    }
                }
            }
        }
    }
}

template<class T>
void check_affine() {
    constexpr std::size_t sh = 17, sw = 37, dw = 9;
    std::vector<T> src(sh * sw);
    for (std::size_t r = 0; r < sh; ++r) {
        for (std::size_t c = 0; c < sw; ++c) src[r * sw + c] = static_cast<T>(2 * r + 3 * c);
    }
    for (const auto kernel : {ResampleKernel::bilinear, ResampleKernel::bicubic, ResampleKernel::lanczos}) {
        WindowedResampleOptions options;
        options.kernel = kernel;
        options.crop_x0 = 9;
        options.crop_x1 = 27;
        const auto dst = resize(src, sh, sw, sh, dw, 1, options);
        const double tolerance = std::is_same_v<T, std::uint8_t> ? 0.5 :
                                 std::is_same_v<T, float> ? 3e-5 : 1e-10;
        for (std::size_t r = 0; r < sh; ++r) {
            for (std::size_t c = 0; c < dw; ++c) {
                const double expected = 2.0 * r + 3.0 * (9.5 + 2.0 * c);
                require(std::abs(dst[r * dw + c] - expected) <= tolerance, "affine ramp changed");
            }
        }
    }
}

template<class T>
void check_alpha() {
    const T opaque = std::is_same_v<T, std::uint8_t> ? T(255) : T(1);
    const T blue = opaque;
    const T red = std::is_same_v<T, std::uint8_t> ? T(127) : T(0.5);
    constexpr std::size_t sh = 7, sw = 53, dh = 13, dw = 9;
    std::vector<T> src(sh * sw * 4);
    for (std::size_t r = 0; r < sh; ++r) {
        for (std::size_t c = 0; c < sw; ++c) {
            const bool visible = c < sw / 2;
            auto* pixel = src.data() + (r * sw + c) * 4;
            pixel[0] = visible ? red : T(0);
            pixel[2] = visible ? T(0) : blue;
            pixel[3] = visible ? opaque : T(0);
        }
    }
    for (double gap : {0.0, 2.5}) {
        WindowedResampleOptions options;
        options.kernel = ResampleKernel::bilinear;
        options.reducing_gap = gap;
        const auto dst = resize(src, sh, sw, dh, dw, 4, options);
        const auto center = (dh / 2 * dw + dw / 2) * 4;
        require(dst[center + 3] > 0 && dst[center + 3] < opaque, "expected partially transparent edge");
        require(dst[center] == red && dst[center + 2] == 0, "transparent color bled into edge");
        const auto last = dst.size() - 4;
        require(dst[last] == 0 && dst[last + 2] == 0 && dst[last + 3] == 0,
                "expected zero color at zero alpha");
        options.premultiply_alpha = false;
        const auto straight = resize(src, sh, sw, dh, dw, 4, options);
        require(straight[center] < red && straight[center + 2] > 0, "alpha option did not change filter");
    }

    const std::vector<T> la{red, opaque, T(0), T(0)};
    WindowedResampleOptions options;
    options.kernel = ResampleKernel::bilinear;
    const auto result = resize(la, 1, 2, 1, 1, 2, options);
    require(result[0] == red && result[1] > 0 && result[1] < opaque, "LA alpha association failed");
}

void check_alpha_edges() {
    WindowedResampleOptions options;
    options.kernel = ResampleKernel::bilinear;
    const auto la = resize(std::vector<std::uint8_t>{255, 1, 0, 0}, 1, 2, 1, 4, 2, options);
    require(la[4] == 0 && la[5] == 0, "rounded zero alpha must clear LA color");

    const auto check = [&](auto nan) {
        using T = decltype(nan);
        const std::vector<T> rgba{nan, nan, nan, T{0}, T{1}, T{0}, T{0}, T{1}};
        const auto out = resize(rgba, 1, 2, 1, 4, 4, options);
        for (const auto value : out) require(std::isfinite(value), "transparent NaN contaminated RGBA output");
        require(out[0] == 0 && out[3] == 0 && out[4] == 1 && out[7] == T(0.25),
                "transparent RGBA edge has incorrect color or alpha");
    };
    check(std::numeric_limits<float>::quiet_NaN());
    check(std::numeric_limits<double>::quiet_NaN());

    const std::vector<float> subnormal_la{0.5f, std::numeric_limits<float>::denorm_min(), 1.0f, 1.0f};
    require(resize(subnormal_la, 1, 2, 1, 2, 2, options) == subnormal_la,
            "float32 LA association lost color at subnormal alpha");

    const double tiniest = std::numeric_limits<double>::denorm_min();
    const std::vector<double> tiny_la{0.5, tiniest, 1.0, 1.0};
    require(resize(tiny_la, 1, 2, 1, 2, 2, options) == tiny_la,
            "float64 identity lost color at subnormal alpha");
    const auto tiny_resized = resize(tiny_la, 1, 2, 1, 4, 2, options);
    require(tiny_resized[0] == 0.5 && tiny_resized[1] == tiniest,
            "float64 filtering lost color at subnormal alpha");
}

void check_box_precision() {
    WindowedResampleOptions options;
    options.kernel = ResampleKernel::box;
    const std::vector<float> row{16777216.0f, 1.0f, -16777216.0f};
    const auto horizontal = resize(row, 1, 3, 1, 1, 1, options);
    require(std::abs(horizontal[0] - 1.0f / 3.0f) < 1e-6f, "horizontal float32 BOX lost precision");
    // Nine columns exercise a full AVX2 group and the scalar tail.
    std::vector<float> rows;
    for (const auto value : row) rows.insert(rows.end(), 9, value);
    const auto vertical = resize(rows, 3, 9, 1, 9, 1, options);
    for (const auto value : vertical) {
        require(value == horizontal[0], "vertical float32 BOX differs from horizontal");
    }

    constexpr std::size_t extent = std::size_t{1} << 23;
    std::vector<std::uint8_t> bytes(extent);
    for (std::size_t i = 1; i < extent; i += 2) bytes[i] = 128;
    require(resize(bytes, 1, extent, 1, 1, 1, options)[0] == 64,
            "horizontal BOX weight quantization doubled the gain");

    bytes.assign(extent + 1, 255);
    for (std::size_t i = 1; i < bytes.size(); i += 2) bytes[i] = 254;
    require(resize(bytes, 1, bytes.size(), 1, 1, 1, options)[0] == 255,
            "horizontal BOX weights underflowed");
    require(resize(bytes, bytes.size(), 1, 1, 1, 1, options)[0] == 255,
            "vertical BOX weights underflowed");
}

void check_crop_and_reduction() {
    WindowedResampleOptions options;
    options.kernel = ResampleKernel::nearest;
    options.crop_x0 = 0.25;
    options.crop_x1 = 4.75;
    options.crop_y0 = 1;
    options.crop_y1 = 3;
    std::vector<std::uint8_t> src(4 * 5);
    for (std::size_t i = 0; i < src.size(); ++i) src[i] = static_cast<std::uint8_t>(i);
    require(resize(src, 4, 5, 2, 3, 1, options) == std::vector<std::uint8_t>{6, 7, 9, 11, 12, 14},
            "nearest fractional crop mapping failed");

    options = {};
    options.kernel = ResampleKernel::bilinear;
    options.crop_x0 = 1.25;
    options.crop_x1 = 3.25;
    require(resize(std::vector<double>{0, 10, 20, 30, 40}, 1, 5, 1, 2, 1, options) ==
            std::vector<double>{12.5, 22.5}, "filtered fractional crop mapping failed");

    const std::vector<std::uint8_t> row{0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20};
    const std::vector<std::uint8_t> reduced{1, 5, 9, 13, 17, 20};
    options = {};
    options.kernel = ResampleKernel::bicubic;
    options.crop_x0 = 0.25;
    options.crop_x1 = 10.75;
    options.reducing_gap = 2.5;
    const auto actual = resize(row, 1, 11, 1, 2, 1, options);
    options.reducing_gap = 0;
    options.crop_x0 /= 2;
    options.crop_x1 /= 2;
    require(actual == resize(reduced, 1, 6, 1, 2, 1, options), "integer reduction or crop remap failed");

    options = {};
    options.kernel = ResampleKernel::bilinear;
    options.crop_y0 = 1.25;
    options.crop_y1 = 2.25;
    options.reducing_gap = 2;
    std::vector<double> one_row(4 * 8);
    std::fill_n(one_row.begin(), 8, 1.0);
    require(resize(one_row, 4, 8, 8, 1, 1, options)[0] == 3.0 / 16.0,
            "horizontal reduction discarded a contributing source row");

    options = {};
    options.kernel = ResampleKernel::box;
    options.reducing_gap = 2;
    const double max = (std::numeric_limits<double>::max)();
    require(resize(std::vector<double>{max, max, 0.0, 0.0}, 1, 4, 1, 1, 1, options)[0] == max / 2,
            "float64 BOX block mean overflowed");

    options = {};
    options.kernel = ResampleKernel::bilinear;
    options.crop_x0 = 2.0;
    options.crop_x1 = 3.0;
    const auto outside = std::numeric_limits<double>::quiet_NaN();
    require(resize(std::vector<double>{outside, 0.25, 0.25, 0.25, outside},
                   1, 5, 1, 8, 1, options) == std::vector<double>(8, 0.25),
            "samples outside the crop footprint affected a uniform result");

    constexpr std::size_t width = 70, height = 80, full_width = width / 2;
    std::vector<std::uint8_t> image(width * height);
    for (std::size_t i = 0; i < image.size(); ++i) image[i] = static_cast<std::uint8_t>(i * 31);
    for (const auto kernel : kernels) {
        options = {};
        options.kernel = kernel;
        const auto full = resize(image, height, width, height / 2, full_width, 1, options);
        options.crop_x0 = 10;
        options.crop_x1 = 40;
        options.crop_y0 = 20;
        options.crop_y1 = 60;
        const auto cropped = resize(image, height, width, 20, 15, 1, options);
        for (std::size_t r = 0; r < 20; ++r) {
            for (std::size_t c = 0; c < 15; ++c) {
                require(cropped[r * 15 + c] == full[(r + 10) * full_width + c + 5],
                        "cropped resize differs from the corresponding full resize region");
            }
        }
        options.reducing_gap = 1.0;
        require(resize(image, height, width, 20, 15, 1, options) == cropped,
                "reducing_gap=1.0 should disable pre-shrink");
    }

    // Byte-for-byte copying also preserves floating-point signed zero.
    options = {};
    options.kernel = ResampleKernel::nearest;
    const auto signed_zero = resize(std::vector<float>{-0.0F}, 1, 1, 1, 13, 1, options);
    for (float value : signed_zero) require(std::signbit(value), "nearest changed signed zero");
    options.kernel = ResampleKernel::lanczos;
    const std::vector<float> identity{-0.0f, 1.0f};
    const auto unchanged = resize(identity, 1, 2, 1, 2, 1, options);
    require(std::memcmp(identity.data(), unchanged.data(), 2 * sizeof(float)) == 0,
            "identity resize changed pixel bytes");
}

#ifdef _OPENMP
template<class T>
void check_threads() {
    constexpr std::size_t sh = 533, sw = 547, dh = 61, dw = 67;
    for (std::size_t channels = 1; channels <= 4; ++channels) {
        std::vector<T> src(sh * sw * channels);
        for (std::size_t i = 0; i < src.size(); ++i) {
            const auto value = (i * 193 + i / 11 * 107) % 256;
            if constexpr (std::is_floating_point_v<T>) src[i] = static_cast<T>(value / 255.0);
            else src[i] = static_cast<T>(value);
        }
        for (auto kernel : kernels) {
            for (bool alpha : {false, true}) {
                if (alpha && (channels % 2 != 0 || kernel == ResampleKernel::nearest)) continue;
                WindowedResampleOptions options;
                options.kernel = kernel;
                options.premultiply_alpha = alpha;
                options.crop_x0 = 1.25;
                options.crop_x1 = sw - 0.75;
                const auto serial = resize(src, sh, sw, dh, dw, channels, options);
                slimcv::set_num_threads(4);
                const auto parallel = resize(src, sh, sw, dh, dw, channels, options);
                slimcv::set_num_threads(1);
                require(std::memcmp(serial.data(), parallel.data(), serial.size() * sizeof(T)) == 0,
                        "worker count changed resampling bits");
            }
        }
    }
}
#endif

void check_validation() {
    constexpr auto inf = std::numeric_limits<double>::infinity();
    constexpr auto nan = std::numeric_limits<double>::quiet_NaN();
    float src[32]{}, dst[32]{};
    const auto invoke = [&](const WindowedResampleOptions& opts) {
        windowed_resample_into(src, dst, PixelType::float32, 2, 3, 2, 2, 1, opts);
    };

    for (double gap : {-1.0, 0.5, inf, nan}) {
        WindowedResampleOptions options;
        options.reducing_gap = gap;
        expect_error<std::invalid_argument>([&] { invoke(options); });
    }
    for (const auto& crop : std::array<std::array<double, 2>, 6>{{
        {-1, 2}, {1, 1}, {2, 1}, {0, 4}, {nan, 2}, {0, inf}
    }}) {
        WindowedResampleOptions options;
        options.crop_x0 = crop[0];
        options.crop_x1 = crop[1];
        expect_error<std::invalid_argument>([&] { invoke(options); });
        options.crop_x0 = options.crop_x1 = 0;
        options.crop_y0 = crop[0];
        options.crop_y1 = crop[1];
        expect_error<std::invalid_argument>([&] { invoke(options); });
    }
    WindowedResampleOptions options;
    options.kernel = static_cast<ResampleKernel>(-1);
    expect_error<std::invalid_argument>([&] { invoke(options); });
    for (const auto& size : std::array<std::array<std::size_t, 5>, 6>{{
        {0, 3, 2, 2, 1}, {2, 0, 2, 2, 1}, {2, 3, 0, 2, 1},
        {2, 3, 2, 0, 1}, {2, 3, 2, 2, 0}, {2, 3, 2, 2, 5}
    }}) {
        expect_error<std::invalid_argument>([&] {
            windowed_resample_into(src, dst, PixelType::float32, size[0], size[1], size[2], size[3], size[4]);
        });
    }
    expect_error<std::invalid_argument>([&] {
        windowed_resample_into(nullptr, dst, PixelType::float32, 2, 3, 2, 2, 1);
    });
    expect_error<std::invalid_argument>([&] {
        windowed_resample_into(src, nullptr, PixelType::float32, 2, 3, 2, 2, 1);
    });
    expect_error<std::invalid_argument>([&] {
        windowed_resample_into(src, src + 1, PixelType::float32, 2, 3, 2, 2, 1);
    });
    expect_error<std::invalid_argument>([&] {
        windowed_resample_into(src, dst, PixelType::uint16, 2, 3, 2, 2, 1);
    });
    constexpr auto limit = static_cast<std::size_t>((std::numeric_limits<std::ptrdiff_t>::max)());
    expect_error<std::overflow_error>([&] {
        windowed_resample_into(src, dst, PixelType::uint8, 2, limit, 2, 2, 1);
    });
    expect_error<std::overflow_error>([&] {
        windowed_resample_into(src, dst, PixelType::float32, 2, 3, 1, limit, 1);
    });
}

template<class T>
void check_type() {
    check_constants<T>();
    check_affine<T>();
    check_alpha<T>();
#ifdef _OPENMP
    check_threads<T>();
#endif
}

}  // namespace

int main() {
    try {
        require(slimcv::get_num_threads() == 1, "expected one default worker");
        check_validation();
        check_crop_and_reduction();
        check_alpha_edges();
        check_box_precision();
        check_type<std::uint8_t>();
        check_type<float>();
        check_type<double>();
        std::cout << "PASS windowed resample, AVX2=" << slimcv::has_avx2() << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
