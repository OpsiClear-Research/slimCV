#include "slimcv/remap.hpp"
#include "slimcv/runtime.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

using namespace slimcv;

void require(bool condition, const char* msg) {
    if (!condition) {
        throw std::runtime_error(msg);
    }
}

void test_guards() {
    double in = 1.0, out = 0.0;
    double coords[1] = {0.0};
    std::size_t in_sh[1] = {1};
    std::size_t out_sh[1] = {1};
    std::size_t empty_sh[1] = {0};

    require(!remap_into(nullptr, coords, &out, PixelType::float64, PixelType::float64, in_sh, out_sh),
            "null input must fail");
    require(!remap_into(&in, nullptr, &out, PixelType::float64, PixelType::float64, in_sh, out_sh),
            "null coords must fail");
    require(!remap_into(&in, coords, nullptr, PixelType::float64, PixelType::float64, in_sh, out_sh),
            "null output must fail");
    require(!remap_into(&in, coords, &out, PixelType::float64, PixelType::float64, {}, out_sh),
            "empty in_shape must fail");
    require(!remap_into(&in, coords, &out, PixelType::float64, PixelType::float64, empty_sh, out_sh),
            "zero-extent in_shape with non-empty out must fail");
    require(remap_into(&in, coords, &out, PixelType::float64, PixelType::float64, in_sh, empty_sh),
            "empty out_shape should succeed as no-op");
    require(!remap_into(&in, coords, &out, PixelType::float64, PixelType::float64, in_sh, out_sh,
                        RemapOptions{static_cast<RemapOrder>(99), GaussianBorder::constant, 0.0, true}),
            "invalid order must fail");
    require(!remap_into(&in, coords, &out, PixelType::float64, PixelType::float64, in_sh, out_sh,
                        RemapOptions{RemapOrder::linear, static_cast<GaussianBorder>(99), 0.0, true}),
            "invalid border must fail");

    float img = 1.0f, map = 0.0f, dst = 0.0f;
    require(!remap_2d_into(&img, &map, &map, &dst, PixelType::float32, PixelType::uint8,
                           PixelType::float32, 1, 1, 1, 1, 1),
            "non-float map_type must fail");
    require(!remap_2d_into(&img, &map, &map, &dst, PixelType::float32, PixelType::float32,
                           PixelType::float32, 0, 1, 1, 1, 1),
            "zero src_h must fail");
    require(!remap_2d_into(&img, &map, &map, &dst, PixelType::float32, PixelType::float32,
                           PixelType::float32, 1, 1, 0, 1, 1),
            "zero channels must fail");
    require(remap_2d_into(&img, &map, &map, &dst, PixelType::float32, PixelType::float32,
                          PixelType::float32, 1, 1, 1, 0, 4),
            "zero dst_h should succeed as no-op");
}

void test_scipy_nd_fixtures() {
    // 1D SciPy v1.18.1 reference
    {
        std::vector<double> in(10);
        for (std::size_t i = 0; i < 10; ++i) {
            const double x = static_cast<double>(i);
            in[i] = 2.0 * x * x - 3.0 * x + 5.0;
        }
        std::vector<double> coords{0.5, 1.25, 4.75, 8.5, -0.5, 9.5};
        const std::array<double, 6> expected{
            4.475582685904551, 4.251595449500556, 35.90236542730301,
            129.23029966703663, -7.5, -7.5
        };
        std::vector<double> out(coords.size());
        std::size_t in_sh[1] = {10};
        std::size_t out_sh[1] = {coords.size()};
        RemapOptions opts{RemapOrder::cubic, GaussianBorder::constant, -7.5, true};
        require(remap_into(in.data(), coords.data(), out.data(),
                           PixelType::float64, PixelType::float64, in_sh, out_sh, opts),
                "1D cubic remap failed");
        for (std::size_t i = 0; i < out.size(); ++i) {
            require(std::abs(out[i] - expected[i]) < 1e-12, "1D SciPy fixture mismatch");
        }
    }

    // 2D 5x6 SciPy v1.18.1 reference across all orders 0..5 and all 5 modes
    {
        constexpr std::size_t H = 5, W = 6;
        std::vector<double> x2(H * W);
        for (std::size_t r = 0; r < H; ++r) {
            for (std::size_t c = 0; c < W; ++c) {
                x2[r * W + c] = std::sin(0.7 * r + 1.1 * c) + 0.2 * r;
            }
        }
        std::vector<double> coords{
            -0.3, 0.0, 1.4, 3.8, 4.3,
            -0.4, 0.0, 2.7, 4.9, 5.2
        };
        constexpr std::array modes{
            GaussianBorder::constant, GaussianBorder::nearest, GaussianBorder::reflect,
            GaussianBorder::mirror, GaussianBorder::wrap
        };
        static const std::array<std::array<double, 5>, 30> expected{{
            // order 0
            {-7.5, 0, -0.55680249530792825, 1.7021718337562932, -7.5},
            {0, 0, -0.55680249530792825, 1.7021718337562932, 1.7021718337562932},
            {0, 0, -0.55680249530792825, 1.7021718337562932, 1.7021718337562932},
            {0, 0, -0.55680249530792825, 1.7021718337562932, 1.7021718337562932},
            {1.7021718337562932, 0, -0.55680249530792825, 1.7021718337562932, 0},
            // order 1
            {-7.5, 0, -0.32787313408414376, 1.6515850901398874, -7.5},
            {0, 0, -0.32787313408414376, 1.6515850901398874, 1.7021718337562932},
            {0, 0, -0.32787313408414376, 1.6515850901398874, 1.7021718337562932},
            {0.54235896022536967, 0, -0.32787313408414376, 1.6515850901398874, 1.6015376484152313},
            {1.5411791115916116, 0, -0.32787313408414376, 1.6515850901398874, 0.39781213319833847},
            // order 2
            {-7.5, 6.2450045135165055e-17, -0.4513453447294612, 1.6985806649260078, -7.5},
            {-0.16976097109486377, -2.7755575615628914e-17, -0.44764794140185332, 1.690692950472884, 1.6998627789158642},
            {-0.2624405522195366, 5.8980598183211441e-17, -0.4470093977662119, 1.6888476568353035, 1.6971471416012101},
            {0.33220997423492576, 6.2450045135165055e-17, -0.4513453447294612, 1.6985806649260078, 1.6909249063104079},
            {1.6812164875927562, 6.2450045135165055e-17, -0.4513453447294612, 1.6985806649260078, 0.16755592839172645},
            // order 3
            {-7.5, 2.9684081760301617e-16, -0.44724623893483167, 1.7007373141020705, -7.5},
            {-0.16946901082404253, 2.4439363035508094e-16, -0.4448824546818515, 1.6982463770338199, 1.6914468054796528},
            {-0.2946871679034504, 1.5500590552607761e-16, -0.44424000235230404, 1.6966695636757119, 1.6824757195973816},
            {0.34538389983408485, 2.9684081760301617e-16, -0.44724623893483167, 1.7007373141020705, 1.6950225640306273},
            {1.6850828793181725, 2.9684081760301617e-16, -0.44724623893483167, 1.7007373141020705, 0.18513926064487576},
            // order 4
            {-7.5, -1.4464612233672236e-16, -0.44480375502815883, 1.6998966529400608, -7.5},
            {-0.18398435965969906, 1.971452244075439e-16, -0.44518152671205236, 1.700716154726934, 1.6845934493697512},
            {-0.31941608294860502, 1.2699522626536362e-16, -0.44538504669286549, 1.6999798313231973, 1.670814105749721},
            {0.32333771892039737, -1.4464612233672236e-16, -0.44480375502815883, 1.6998966529400608, 1.6940571221242982},
            {1.6853998338448204, -1.4464612233672236e-16, -0.44480375502815883, 1.6998966529400608, 0.16848426520905946},
            // order 5
            {-7.5, 5.1340936428940604e-16, -0.43996858238286457, 1.7003817724717143, -7.5},
            {-0.18736263069690726, -3.8725635928648421e-16, -0.44283731920952357, 1.7028416629314707, 1.6813416732827062},
            {-0.32944335653674583, -5.9775546144007071e-16, -0.44444360549534773, 1.7025758143624394, 1.6648363151321739},
            {0.3209324726667464, 5.1340936428940604e-16, -0.43996858238286457, 1.7003817724717143, 1.6950565549642655},
            {1.6862983361092789, 5.1340936428940604e-16, -0.43996858238286457, 1.7003817724717143, 0.16823831648926538},
        }};

        std::vector<double> out(5);
        std::size_t in_sh[2] = {H, W};
        std::size_t out_sh[1] = {5};
        for (int ord = 0; ord <= 5; ++ord) {
            for (std::size_t m = 0; m < modes.size(); ++m) {
                RemapOptions opts{static_cast<RemapOrder>(ord), modes[m], -7.5, true};
                require(remap_into(x2.data(), coords.data(), out.data(),
                                   PixelType::float64, PixelType::float64, in_sh, out_sh, opts),
                        "2D SciPy fixture remap failed");
                const auto& ref = expected[static_cast<std::size_t>(ord) * 5 + m];
                for (std::size_t i = 0; i < 5; ++i) {
                    require(std::abs(out[i] - ref[i]) < 1e-12, "2D SciPy fixture mismatch");
                }
            }
        }
    }

    // 3D 3x4x5 SciPy v1.18.1 reference across all 5 modes
    {
        std::vector<double> x3(60);
        for (std::size_t i = 0; i < 60; ++i) x3[i] = std::sqrt(static_cast<double>(i));
        std::vector<double> coords3{
            0.3, 1.7, 2.2,
            0.8, 2.4, -0.2,
            1.1, 3.6, 4.1
        };
        constexpr std::array modes{
            GaussianBorder::constant, GaussianBorder::nearest, GaussianBorder::reflect,
            GaussianBorder::mirror, GaussianBorder::wrap
        };
        static const std::array<std::array<double, 3>, 5> expected3{{
            {2.5390417606066458, 7.3529212088627336, 9.25},
            {2.8297337537902107, 7.2122517255127629, 6.6934504093172267},
            {2.9097786332655371, 7.1702238693779492, 6.7285930818698549},
            {2.5390417606066458, 7.3529212088627336, 6.5868357487394373},
            {2.5390417606066458, 7.3529212088627336, 3.9520827551394286},
        }};
        std::vector<double> out3(3);
        std::size_t in_sh3[3] = {3, 4, 5};
        std::size_t out_sh3[1] = {3};
        for (std::size_t m = 0; m < modes.size(); ++m) {
            RemapOptions opts{RemapOrder::cubic, modes[m], 9.25, true};
            require(remap_into(x3.data(), coords3.data(), out3.data(),
                               PixelType::float64, PixelType::float64, in_sh3, out_sh3, opts),
                    "3D SciPy fixture remap failed");
            for (std::size_t i = 0; i < 3; ++i) {
                require(std::abs(out3[i] - expected3[m][i]) < 1e-12, "3D SciPy fixture mismatch");
            }
        }
    }

    // 4D + uint8 -> float32 + NaN/Inf handling
    {
        std::vector<double> in4(2 * 3 * 2 * 3, 7.25);
        std::vector<double> coords4{0.5, 1.2, 0.4, 1.7};
        double out4 = 0.0;
        std::size_t in_sh4[4] = {2, 3, 2, 3};
        std::size_t out_sh4[1] = {1};
        RemapOptions opts{RemapOrder::cubic, GaussianBorder::constant, 42.25, true};
        require(remap_into(in4.data(), coords4.data(), &out4,
                           PixelType::float64, PixelType::float64, in_sh4, out_sh4, opts),
                "4D remap failed");
        require(std::abs(out4 - 7.25) < 1e-12, "4D constant preservation");

        std::vector<std::uint8_t> in_u8{10, 20, 30, 40};
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const double inf = std::numeric_limits<double>::infinity();
        std::vector<double> coords_nan{nan, inf, 0.0, 1.0, 0.0, 0.0};
        std::vector<float> out_f32(3);
        std::size_t in_sh2[2] = {2, 2};
        std::size_t out_sh2[1] = {3};
        require(remap_into(in_u8.data(), coords_nan.data(), out_f32.data(),
                           PixelType::uint8, PixelType::float32, in_sh2, out_sh2, opts),
                "uint8 -> float32 NaN remap failed");
        require(out_f32[0] == 42.25f && out_f32[1] == 42.25f && std::abs(out_f32[2] - 10.0f) < 1e-5f,
                "NaN/Inf/origin uint8->float32 mismatch");
    }
}

void test_remap_2d_all_modes_and_simd() {
    constexpr std::size_t H = 32, W = 40, C = 3;
    std::vector<float> img_f32(H * W * C);
    std::vector<double> img_f64(H * W * C);
    std::vector<std::uint8_t> img_u8(H * W * C);
    for (std::size_t r = 0; r < H; ++r) {
        for (std::size_t c = 0; c < W; ++c) {
            const std::size_t base = (r * W + c) * C;
            const double v0 = 2.0 * r + 3.0 * c + 10.0;
            const double v1 = 1.5 * r + 0.5 * c + 20.0;
            const double v2 = 0.25 * r + 4.0 * c + 5.0;
            img_f32[base + 0] = static_cast<float>(v0);
            img_f32[base + 1] = static_cast<float>(v1);
            img_f32[base + 2] = static_cast<float>(v2);
            img_f64[base + 0] = v0;
            img_f64[base + 1] = v1;
            img_f64[base + 2] = v2;
            img_u8[base + 0] = static_cast<std::uint8_t>(std::min(255.0, v0));
            img_u8[base + 1] = static_cast<std::uint8_t>(std::min(255.0, v1));
            img_u8[base + 2] = static_cast<std::uint8_t>(std::min(255.0, v2));
        }
    }

    constexpr std::size_t DH = 18, DW = 22;
    std::vector<float> my_f32(DH * DW);
    std::vector<float> mx_f32(DH * DW);
    std::vector<double> my_f64(DH * DW);
    std::vector<double> mx_f64(DH * DW);
    for (std::size_t r = 0; r < DH; ++r) {
        for (std::size_t c = 0; c < DW; ++c) {
            const double y = 4.25 + 1.1 * static_cast<double>(r);
            const double x = 5.5 + 1.2 * static_cast<double>(c);
            my_f32[r * DW + c] = static_cast<float>(y);
            mx_f32[r * DW + c] = static_cast<float>(x);
            my_f64[r * DW + c] = y;
            mx_f64[r * DW + c] = x;
        }
    }
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    my_f32[DH * DW - 3] = static_cast<float>(nan);
    mx_f32[DH * DW - 2] = static_cast<float>(inf);
    my_f32[DH * DW - 1] = -50.0f;
    my_f64[DH * DW - 3] = nan;
    mx_f64[DH * DW - 2] = inf;
    my_f64[DH * DW - 1] = -50.0;

    std::vector<float> out_f32(DH * DW * C);
    std::vector<double> out_f64(DH * DW * C);
    std::vector<std::uint8_t> out_u8(DH * DW * C);

    RemapOptions bilin{RemapOrder::linear, GaussianBorder::constant, 12.5, true};
    require(remap_2d_into(img_f32.data(), my_f32.data(), mx_f32.data(), out_f32.data(),
                          PixelType::float32, PixelType::float32, PixelType::float32,
                          H, W, C, DH, DW, bilin),
            "remap_2d f32 bilinear failed");
    require(remap_2d_into(img_f64.data(), my_f64.data(), mx_f64.data(), out_f64.data(),
                          PixelType::float64, PixelType::float64, PixelType::float64,
                          H, W, C, DH, DW, bilin),
            "remap_2d f64 bilinear failed");
    require(remap_2d_into(img_u8.data(), my_f32.data(), mx_f32.data(), out_u8.data(),
                          PixelType::uint8, PixelType::float32, PixelType::uint8,
                          H, W, C, DH, DW, bilin),
            "remap_2d u8 bilinear failed");

    for (std::size_t idx = 0; idx < DH * DW - 3; ++idx) {
        const double y = my_f64[idx], x = mx_f64[idx];
        const double e0 = 2.0 * y + 3.0 * x + 10.0;
        const double e1 = 1.5 * y + 0.5 * x + 20.0;
        const double e2 = 0.25 * y + 4.0 * x + 5.0;
        require(std::abs(out_f32[idx * C + 0] - static_cast<float>(e0)) < 1e-4f, "f32 bilin ch0");
        require(std::abs(out_f64[idx * C + 1] - e1) < 1e-11, "f64 bilin ch1");
        require(std::abs(out_f64[idx * C + 2] - e2) < 1e-11, "f64 bilin ch2");
        require(std::abs(static_cast<double>(out_u8[idx * C + 0]) - e0) <= 1.0, "u8 bilin ch0");
    }
    for (std::size_t tail = DH * DW - 3; tail < DH * DW; ++tail) {
        for (std::size_t k = 0; k < C; ++k) {
            require(out_f32[tail * C + k] == 12.5f, "f32 NaN/Inf/OOB cval");
            require(out_f64[tail * C + k] == 12.5, "f64 NaN/Inf/OOB cval");
        }
    }

    // Catmull-Rom cubic (prefilter=false), Spline cubic (prefilter=true), Lanczos-3 (order=lanczos)
    for (auto [ord, pre] : {std::pair{RemapOrder::cubic, false},
                            std::pair{RemapOrder::cubic, true},
                            std::pair{RemapOrder::lanczos, false}}) {
        RemapOptions opts{ord, GaussianBorder::constant, -5.0, pre};
        std::vector<double> out_hi(DH * DW * C);
        require(remap_2d_into(img_f64.data(), my_f64.data(), mx_f64.data(), out_hi.data(),
                              PixelType::float64, PixelType::float64, PixelType::float64,
                              H, W, C, DH, DW, opts),
                "remap_2d higher-order failed");
        for (std::size_t r = 4; r < DH - 5; ++r) {
            for (std::size_t c = 4; c < DW - 5; ++c) {
                const std::size_t idx = r * DW + c;
                const double y = my_f64[idx], x = mx_f64[idx];
                const double e0 = 2.0 * y + 3.0 * x + 10.0;
                const double tol = (ord == RemapOrder::lanczos) ? 0.2 : (pre ? 5e-4 : 1e-11);
                require(std::abs(out_hi[idx * C + 0] - e0) < tol, "higher-order ramp accuracy");
            }
        }
        require(out_hi[(DH * DW - 3) * C] == -5.0 &&
                out_hi[(DH * DW - 2) * C] == -5.0 &&
                out_hi[(DH * DW - 1) * C] == -5.0,
                "higher-order NaN/Inf/OOB cval");
    }

    // Lanczos-3 constant preservation across multi-channel HWC
    {
        std::vector<double> const_img(H * W * C);
        for (std::size_t i = 0; i < H * W; ++i) {
            const_img[i * C + 0] = 0.25;
            const_img[i * C + 1] = 0.50;
            const_img[i * C + 2] = 0.75;
        }
        std::vector<double> out_l(DH * DW * C);
        RemapOptions lopts{RemapOrder::lanczos, GaussianBorder::nearest, 0.0, false};
        require(remap_2d_into(const_img.data(), my_f64.data(), mx_f64.data(), out_l.data(),
                              PixelType::float64, PixelType::float64, PixelType::float64,
                              H, W, C, DH, DW, lopts),
                "lanczos constant failed");
        for (std::size_t i = 0; i < DH * DW - 3; ++i) {
            require(std::abs(out_l[i * C + 0] - 0.25) < 1e-12 &&
                    std::abs(out_l[i * C + 1] - 0.50) < 1e-12 &&
                    std::abs(out_l[i * C + 2] - 0.75) < 1e-12,
                    "lanczos constant preservation failed");
        }
    }

    // Single-channel bilinear f32 & f64 + thread count consistency
    std::vector<float> gray_f32(H * W, 3.5f);
    std::vector<float> gray_out1(DH * DW), gray_out4(DH * DW);
    set_num_threads(1);
    require(remap_2d_into(gray_f32.data(), my_f32.data(), mx_f32.data(), gray_out1.data(),
                          PixelType::float32, PixelType::float32, PixelType::float32,
                          H, W, 1, DH, DW, bilin),
            "gray f32 serial failed");
#ifdef _OPENMP
    set_num_threads(4);
#endif
    require(remap_2d_into(gray_f32.data(), my_f32.data(), mx_f32.data(), gray_out4.data(),
                          PixelType::float32, PixelType::float32, PixelType::float32,
                          H, W, 1, DH, DW, bilin),
            "gray f32 parallel failed");
    set_num_threads(1);
    require(gray_out1 == gray_out4, "serial vs multi-thread mismatch");
}

} // namespace

int main() {
    try {
        test_guards();
        test_scipy_nd_fixtures();
        test_remap_2d_all_modes_and_simd();
        std::cout << "test_remap_native passed (AVX2 available=" << std::boolalpha
                  << slimcv::has_avx2() << ")\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "test_remap_native FAILED: " << e.what() << "\n";
        return 1;
    }
}
