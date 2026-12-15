#include "slimcv/pipeline.hpp"
#include "slimcv/pipeline_batch.hpp"
#include "slimcv/pipeline_image.hpp"
#include "slimcv/distance_transform.hpp"
#include "slimcv/fast_filters.hpp"
#include "slimcv/integral.hpp"
#include "slimcv/remap.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace slimcv;
using namespace slimcv::pipeline;
using std::size_t;
using U8 = std::uint8_t;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class Error = std::invalid_argument, class F>
void rejects(F f) {
    try {
        f();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("invalid DAG transform was accepted");
}

template<class T>
std::vector<T> make_data(size_t n, std::uint32_t seed = 42) {
    std::vector<T> out(n);
    std::uint32_t x = seed;
    for (auto& v : out) {
        x = x * 1664525u + 1013904223u;
        if constexpr (std::is_same_v<T, U8>) v = static_cast<U8>(x >> 24);
        else v = T(double(x) / 2147483648.0 - 0.5);
    }
    return out;
}

template<class T>
auto ref_box_2d(const T* src, size_t h, size_t w, size_t r, Border border) {
    using Out = std::conditional_t<std::is_same_v<T, U8>, double, T>;
    std::vector<Out> tmp(h * w), dst(h * w);
    const auto map_idx = [&](std::ptrdiff_t p, size_t n) -> size_t {
        if (p >= 0 && p < static_cast<std::ptrdiff_t>(n)) return static_cast<size_t>(p);
        if (border == Border::nearest) return p < 0 ? 0 : n - 1;
        if (n <= 1) return 0;
        const auto sn = static_cast<std::ptrdiff_t>(n);
        while (p < 0 || p >= sn) p = p < 0 ? (-p - 1) : (2 * sn - p - 1);
        return static_cast<size_t>(p);
    };
    const double inv_win = 1.0 / static_cast<double>(2 * r + 1);
    for (size_t y = 0; y < h; ++y) {
        for (size_t x = 0; x < w; ++x) {
            double s = 0.0;
            for (std::ptrdiff_t k = -static_cast<std::ptrdiff_t>(r); k <= static_cast<std::ptrdiff_t>(r); ++k)
                s += static_cast<double>(src[y * w + map_idx(static_cast<std::ptrdiff_t>(x) + k, w)]);
            tmp[y * w + x] = static_cast<Out>(s * inv_win);
        }
    }
    for (size_t y = 0; y < h; ++y) {
        for (size_t x = 0; x < w; ++x) {
            double s = 0.0;
            for (std::ptrdiff_t k = -static_cast<std::ptrdiff_t>(r); k <= static_cast<std::ptrdiff_t>(r); ++k)
                s += static_cast<double>(tmp[map_idx(static_cast<std::ptrdiff_t>(y) + k, h) * w + x]);
            dst[y * w + x] = static_cast<Out>(s * inv_win);
        }
    }
    return dst;
}

void test_operation_names_and_layouts() {
    require(std::string(scheduler::operation_name(Op::box_filter)) == "box_filter", "box_filter name");
    require(std::string(scheduler::operation_name(Op::iir_gaussian)) == "iir_gaussian", "iir_gaussian name");
    require(std::string(scheduler::operation_name(Op::remap)) == "remap", "remap name");
    require(std::string(scheduler::operation_name(Op::parabolic_envelope)) == "parabolic_envelope", "parabolic name");
    require(std::string(scheduler::operation_name(Op::integral)) == "integral", "integral name");
    require(std::string(scheduler::operation_name(Op::binary_pointwise)) == "binary_pointwise", "binary name");

    View u8v{nullptr, 8, 8, 1, DType::u8};
    View f32v{nullptr, 8, 8, 1, DType::f32};
    View f64v{nullptr, 8, 8, 1, DType::f64};

    require(ImageEngine::infer_layout(u8v, std::array{Transform{Op::box_filter, 2}}).dtype == DType::f64, "box u8->f64");
    require(ImageEngine::infer_layout(f32v, std::array{Transform{Op::box_filter, 2}}).dtype == DType::f32, "box f32->f32");
    require(ImageEngine::infer_layout(u8v, std::array{Transform{Op::iir_gaussian, 1.5}}).dtype == DType::f64, "iir u8->f64");
    require(ImageEngine::infer_layout(f32v, std::array{Transform{Op::iir_gaussian, 1.5}}).dtype == DType::f32, "iir f32->f32");
    require(ImageEngine::infer_layout(u8v, std::array{Transform{Op::remap}}).dtype == DType::u8, "remap u8->u8");
    require(ImageEngine::infer_layout(f32v, std::array{Transform{Op::parabolic_envelope, 1.0}}).dtype == DType::f32, "parabolic f32->f32");
    require(ImageEngine::infer_layout(u8v, std::array{Transform{Op::integral}}).dtype == DType::f64, "integral u8->f64");
    require(ImageEngine::infer_layout(f32v, std::array{Transform{Op::integral}}).dtype == DType::f64, "integral f32->f64");

    Transform bin_f32{Op::binary_pointwise};
    bin_f32.aux_dtype = DType::f32;
    require(ImageEngine::can_run_inplace(f32v, std::array{bin_f32}), "binary f32+f32 inplace");
    Transform bin_f64{Op::binary_pointwise};
    bin_f64.aux_dtype = DType::f64;
    require(!ImageEngine::can_run_inplace(f32v, std::array{bin_f64}), "binary f32+f64 cannot inplace");
    require(ImageEngine::can_run_inplace(f64v, std::array{bin_f64}), "binary f64+f64 inplace");
    require(!ImageEngine::can_run_inplace(f32v, std::array{Transform{Op::box_filter, 1}}), "box cannot inplace");
    require(!ImageEngine::can_run_inplace(f32v, std::array{Transform{Op::integral}}), "integral cannot inplace");

    rejects([&] { ImageEngine::infer_layout(f32v, std::array{Transform{Op::box_filter, -1}}); });
    rejects([&] { ImageEngine::infer_layout(f32v, std::array{Transform{Op::iir_gaussian, -0.5}}); });
    rejects([&] { ImageEngine::infer_layout(f32v, std::array{Transform{Op::parabolic_envelope, -1.0}}); });
    const size_t shape3[3]{2, 3, 4};
    View v3 = View::from_shape(nullptr, shape3, DType::f32);
    rejects([&] { ImageEngine::infer_layout(v3, std::array{Transform{Op::remap}}); });
}

void test_box_filter() {
    ImageEngine engine;
    for (Border border : {Border::nearest, Border::reflect}) {
        const size_t h = 19, w = 23;
        auto data = make_data<U8>(h * w, 101);
        View v{data.data(), h, w, 1, DType::u8};
        const auto expected = ref_box_2d<U8>(data.data(), h, w, 2, border);
        // u8 sums in double are exact integers; should match bit-for-bit
        const Image out = engine.run(v, std::array{Transform{Op::box_filter, 2.0, border}});
        const auto ov = out.view();
        require(ov.dtype == DType::f64 && ov.height == h && ov.width == w, "box_filter layout");
        const auto* got = static_cast<const double*>(ov.data);
        for (size_t i = 0; i < h * w; ++i) {
            require(std::abs(got[i] - expected[i]) <= 1e-12, "box_filter u8 mismatch");
        }
    }
    // Wide image triggering horizontal tiling (cols < width) fused with scale & binary_pointwise
    {
        const size_t h = 8, w = 16385;
        auto data = make_data<float>(h * w, 202);
        auto bg = make_data<float>(h * w, 303);
        View v{data.data(), h, w, 1, DType::f32};
        Transform bin{Op::binary_pointwise};
        bin.binary_op = BinaryOp::sub;
        bin.aux_a = bg.data();
        bin.aux_dtype = DType::f32;
        const Transform ops[] = {{Op::box_filter, 1.0, Border::reflect}, bin, {Op::scale, 2.0}};
        const Image out = engine.run(v, ops);
        const auto* got = static_cast<const float*>(out.data());
        const auto ref = ref_box_2d<float>(data.data(), h, w, 1, Border::reflect);
        for (size_t i = 0; i < h * w; ++i) {
            const float exp_val = static_cast<float>((static_cast<double>(ref[i]) - static_cast<double>(bg[i])) * 2.0);
            require(std::abs(got[i] - exp_val) <= 1e-4f, "tiled fused box_filter mismatch");
        }
    }
    // Zero-radius identity on f32 and non-finite fallback
    {
        const size_t h = 4, w = 5;
        auto data = make_data<float>(h * w, 404);
        data[7] = std::numeric_limits<float>::quiet_NaN();
        View v{data.data(), h, w, 1, DType::f32};
        const Image id = engine.run(v, std::array{Transform{Op::box_filter, 0.0}});
        require(std::memcmp(id.data(), data.data(), h * w * sizeof(float)) == 0, "box r=0 not verbatim");
        const Image blurred = engine.run(v, std::array{Transform{Op::box_filter, 1.0}});
        const auto* got = static_cast<const float*>(blurred.data());
        require(std::isnan(got[7]) && std::isfinite(got[0]) && std::isfinite(got[19]), "NaN poisoned neighbors");
    }
}

void test_iir_gaussian() {
    ImageEngine engine;
    const size_t h = 24, w = 31;
    auto data = make_data<float>(h * w, 505);
    View v{data.data(), h, w, 1, DType::f32};
    const Image out = engine.run(v, std::array{Transform{Op::iir_gaussian, 2.5}});
    std::vector<float> expected(h * w);
    const std::array<size_t, 2> shape{h, w};
    const std::array<double, 2> sigmas{2.5, 2.5};
    require(gaussian_iir_into(data.data(), expected.data(), PixelType::float32, PixelType::float32,
                              shape, sigmas, 0, IirMethod::young_van_vliet), "ref iir failed");
    require(std::memcmp(out.data(), expected.data(), h * w * sizeof(float)) == 0, "iir_gaussian mismatch");

    // 3D u8 -> f64
    const size_t dims3[3]{3, 6, 7};
    const size_t n3 = 3 * 6 * 7;
    auto u8data = make_data<U8>(n3, 606);
    View v3 = View::from_shape(u8data.data(), dims3, DType::u8);
    const Image out3 = engine.run(v3, std::array{Transform{Op::iir_gaussian, 1.2}});
    std::vector<double> exp3(n3);
    const std::array<double, 3> sigmas3{1.2, 1.2, 1.2};
    require(gaussian_iir_into(u8data.data(), exp3.data(), PixelType::uint8, PixelType::float64,
                              dims3, sigmas3, 0, IirMethod::young_van_vliet), "ref iir 3d failed");
    require(std::memcmp(out3.data(), exp3.data(), n3 * sizeof(double)) == 0, "iir_gaussian 3D mismatch");
}

void test_remap() {
    ImageEngine engine;
    const size_t h = 16, w = 20;
    auto data = make_data<float>(h * w, 707);
    std::vector<float> map_y(h * w), map_x(h * w);
    for (size_t y = 0; y < h; ++y) {
        for (size_t x = 0; x < w; ++x) {
            map_y[y * w + x] = static_cast<float>(y) + 0.35f;
            map_x[y * w + x] = static_cast<float>(x) - 0.25f;
        }
    }
    map_y[3] = std::numeric_limits<float>::quiet_NaN();
    View v{data.data(), h, w, 1, DType::f32};
    Transform t{Op::remap, 0.0, Border::reflect, 4.0, GaussianPrecision::precise,
                BinaryOp::sub, map_y.data(), map_x.data(), DType::f32, 1, -3.5};
    const Image out = engine.run(v, std::array{t});
    std::vector<float> expected(h * w);
    RemapOptions opts;
    opts.order = RemapOrder::linear;
    opts.border = GaussianBorder::reflect;
    opts.cval = -3.5;
    require(remap_2d_into(data.data(), map_y.data(), map_x.data(), expected.data(),
                          PixelType::float32, PixelType::float32, PixelType::float32,
                          h, w, 1, h, w, opts), "ref remap failed");
    require(std::memcmp(out.data(), expected.data(), h * w * sizeof(float)) == 0, "remap mismatch");
    require(static_cast<const float*>(out.data())[3] == -3.5f, "remap cval mismatch");

    Transform bad = t;
    bad.aux_a = nullptr;
    rejects([&] { engine.run(v, std::array{bad}); });
}

void test_parabolic_envelope() {
    ImageEngine engine;
    const size_t h = 12, w = 15;
    std::vector<double> data(h * w, 1e6);
    data[0] = 0.0;
    data[5 * w + 7] = 2.0;
    View v{data.data(), h, w, 1, DType::f64};
    const Image out = engine.run(v, std::array{Transform{Op::parabolic_envelope, 1.5}});
    std::vector<double> expected(h * w);
    const std::array<size_t, 2> shape{h, w};
    parabolic_envelope_nd_into<double>(data.data(), expected.data(), shape, {}, true, 1.5);
    require(std::memcmp(out.data(), expected.data(), h * w * sizeof(double)) == 0, "parabolic lower mismatch");

    // Upper envelope (aux_order = 0)
    Transform upper{Op::parabolic_envelope, 0.5};
    upper.aux_order = 0;
    const Image out_up = engine.run(v, std::array{upper});
    parabolic_envelope_nd_into<double>(data.data(), expected.data(), shape, {}, false, 0.5);
    require(std::memcmp(out_up.data(), expected.data(), h * w * sizeof(double)) == 0, "parabolic upper mismatch");
}

void test_integral() {
    ImageEngine engine;
    const size_t h = 10, w = 13;
    auto data = make_data<U8>(h * w, 808);
    View v{data.data(), h, w, 1, DType::u8};
    const Image out = engine.run(v, std::array{Transform{Op::integral}});
    std::vector<double> expected(h * w);
    integral_image_into(data.data(), expected.data(), PixelType::uint8, PixelType::float64, {h, w});
    require(std::memcmp(out.data(), expected.data(), h * w * sizeof(double)) == 0, "integral u8 mismatch");

    const size_t shape3[3]{3, 4, 2};
    auto fdata = make_data<float>(24, 909);
    View v3 = View::from_shape(fdata.data(), shape3, DType::f32);
    const Image out3 = engine.run(v3, std::array{Transform{Op::integral}});
    std::vector<double> exp3(24);
    integral_image_into(fdata.data(), exp3.data(), PixelType::float32, PixelType::float64, {3, 4, 2});
    require(std::memcmp(out3.data(), exp3.data(), 24 * sizeof(double)) == 0, "integral 3D mismatch");
}

void test_binary_pointwise_and_dag() {
    const size_t h = 20, w = 25, n = h * w;
    auto a = make_data<float>(n, 111);
    auto b = make_data<float>(n, 222);
    for (auto& v : b) if (std::abs(v) < 0.05f) v = 0.25f;

    ImageEngine engine;
    for (BinaryOp bop : {BinaryOp::sub, BinaryOp::mul, BinaryOp::div, BinaryOp::min, BinaryOp::max}) {
        Transform t{Op::binary_pointwise};
        t.binary_op = bop;
        t.aux_a = b.data();
        t.aux_dtype = DType::f32;
        View v{a.data(), h, w, 1, DType::f32};
        const Image out = engine.run(v, std::array{t});
        const auto* got = static_cast<const float*>(out.data());
        for (size_t i = 0; i < n; ++i) {
            double da = a[i], db = b[i], ref = 0.0;
            if (bop == BinaryOp::sub) ref = da - db;
            else if (bop == BinaryOp::mul) ref = da * db;
            else if (bop == BinaryOp::div) ref = da / db;
            else if (bop == BinaryOp::min) ref = std::min(da, db);
            else ref = std::max(da, db);
            require(got[i] == static_cast<float>(ref), "binary_pointwise mismatch");
        }
    }

    // In-place binary_pointwise
    {
        auto buf = a;
        Transform t{Op::binary_pointwise};
        t.binary_op = BinaryOp::mul;
        t.aux_a = b.data();
        t.aux_dtype = DType::f32;
        View v{buf.data(), h, w, 1, DType::f32};
        engine.run_inplace(v, std::array{t}, buf.data());
        for (size_t i = 0; i < n; ++i)
            require(buf[i] == static_cast<float>(double(a[i]) * double(b[i])), "binary inplace mismatch");
    }

    // Multi-op Pipeline<Image> DAG with shared_read fanout & CSE distinct aux
    Pipeline<Image> graph;
    auto x = graph.input();
    auto box = graph.transform(x, {Op::box_filter, 1.0, Border::reflect});
    Transform sub_t{Op::binary_pointwise};
    sub_t.binary_op = BinaryOp::sub;
    sub_t.aux_a = b.data();
    sub_t.aux_dtype = DType::f32;
    Transform mul_t{Op::binary_pointwise};
    mul_t.binary_op = BinaryOp::mul;
    mul_t.aux_a = b.data();
    mul_t.aux_dtype = DType::f32;

    auto diff = graph.transform(box, sub_t);
    auto prod = graph.transform(box, mul_t);
    auto mask = graph.transform(diff, {Op::greater, 0.0});
    auto sat = graph.transform(prod, {Op::integral});
    auto plan = graph.compile({mask, sat});

    Image input_img(View{a.data(), h, w, 1, DType::f32});
    const auto outs = plan.run(std::array{input_img});
    require(outs.size() == 2, "expected 2 DAG outputs");
    require(outs[0].view().dtype == DType::boolean && outs[1].view().dtype == DType::f64, "wrong DAG output dtypes");

    const auto ref_box = ref_box_2d<float>(a.data(), h, w, 1, Border::reflect);
    std::vector<double> ref_prod(n), ref_sat(n);
    for (size_t i = 0; i < n; ++i) {
        const float d = static_cast<float>(double(ref_box[i]) - double(b[i]));
        require(static_cast<const U8*>(outs[0].data())[i] == U8(d > 0.0), "DAG mask mismatch");
        ref_prod[i] = static_cast<float>(double(ref_box[i]) * double(b[i]));
    }
    integral_image_into(ref_prod.data(), ref_sat.data(), PixelType::float64, PixelType::float64, {h, w});
    const auto* got_sat = static_cast<const double*>(outs[1].data());
    for (size_t i = 0; i < n; ++i)
        require(std::abs(got_sat[i] - ref_sat[i]) <= 1e-6, "DAG sat mismatch");

    const auto report = plan.explain();
    require(report.find("box_filter") != std::string::npos, "explain missing box_filter");
    require(report.find("integral") != std::string::npos, "explain missing integral");
}
} // namespace

int main() {
    try {
        test_operation_names_and_layouts();
        test_box_filter();
        test_iir_gaussian();
        test_remap();
        test_parabolic_envelope();
        test_integral();
        test_binary_pointwise_and_dag();
    } catch (const std::exception& e) {
        std::cerr << "FAILED: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
