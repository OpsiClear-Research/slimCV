#include <slimcv/pipeline_ir.hpp>

#include <array>
#include <cfenv>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace {
using namespace slimcv::pipeline;
using A = ArrayInfo;
using T = DType;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

const CatalogEntry& entry(std::string_view name) {
    for (const auto& e : catalog_entries)
        if (e.name == name) return e;
    throw std::runtime_error("unknown SDK operator");
}

bool permits(std::string_view name, std::initializer_list<A> args) {
    const auto& e = entry(name);
    return describe(e).adaptive() && eligible(e.rule, {args.begin(), args.size()});
}

constexpr A image{T::u8, 33, 19, 1};
constexpr A real{T::f32, 33, 19, 1};
constexpr A mask{T::boolean, 33, 19, 1};
constexpr A rgb{T::u8, 33, 19, 3};
constexpr A fp{T::boolean, 3, 5, 1};

constexpr A tensor(T type, std::initializer_list<std::size_t> dims) {
    return A::array(type, {dims.begin(), dims.size()});
}

constexpr A shape(std::initializer_list<std::size_t> dims) {
    return A::shape({dims.begin(), dims.size()});
}

constexpr A values(std::initializer_list<double> v) {
    return A::values({v.begin(), v.size()});
}

void contracts() {
    const auto& op = entry("filters.prewitt");
    auto copy = op;
    require(is_catalog_entry(op) && !is_catalog_entry(copy), "a value copy must not authorize capture");
    require(describe(copy).adaptive() && describe(copy).effect == Effect::guarded, "plan lost trusted metadata");
    copy.rule = InputRule::ordered;
    require(!describe(copy).adaptive(), "a modified plan entry inherited execution privileges");
    const CatalogEntry spoof{op.name, op.effect, op.rule};
    require(!is_catalog_entry(spoof) && !describe(spoof).adaptive(), "trusted a spelling instead of identity");

    // An effect barrier dominates the mathematical family. Even an exact,
    // contiguous image cannot make one of these safe to tune or to elide.
    for (const auto name : {"morphology.binary_erosion", "filters.threshold_otsu", "util.img_as_ubyte",
                            "draw.set_color", "util.random_noise", "io.push", "io.imsave", "filters.threshold_li",
                            "transform.pyramid_gaussian", "feature.BRIEF", "restoration.denoise_nl_means"}) {
        const auto& e = entry(name);
        require(!describe(e).adaptive() && !valid_arity(e.rule, 1) && !eligible(e.rule, std::array{image}),
                "effectful, aliasing or order-sensitive call admitted");
    }
    for (const auto& e : catalog_entries) {
        const auto info = describe(e);
        if (info.adaptive()) {
            require(info.ops_per_pixel > 0 && info.bytes_per_pixel > 0 && info.family != Family::opaque,
                    "unguarded resource estimate");
            require(!info.tileable && !info.inplace, "caller-owned catalog arguments exposed to rewrites");
        }
    }
    require(describe(entry("filters.gaussian")).schedule == Schedule::passes &&
            describe(entry("filters.threshold_mean")).schedule == Schedule::partials &&
            describe(entry("transform.resize")).schedule == Schedule::blocks &&
            describe(entry("filters.butterworth")).schedule == Schedule::axes &&
            describe(entry("registration.optical_flow_ilk")).schedule == Schedule::iterations &&
            describe(entry("measure.label")).schedule == Schedule::waves &&
            describe(entry("graph.pixel_graph")).schedule == Schedule::levels,
            "lost a pass, merge, or frontier synchronization boundary");
}

void native_images() {
    const auto gray = describe(Transform{Op::rgb2gray});
    require(gray.tileable && !gray.inplace && gray.layout == Layout::gray && gray.precision == Precision::normalized,
            "invalid RGB reduction layout");
    const auto narrow = describe(Transform{Op::gaussian, .5, slimcv::Border::reflect, 3});
    const auto wide = describe(Transform{Op::gaussian, 2.5, slimcv::Border::reflect, 3});
    require(narrow.halo == 2 && wide.halo == 8 && wide.ops_per_pixel > narrow.ops_per_pixel &&
            wide.tileable && !wide.inplace && wide.schedule == Schedule::passes, "invalid Gaussian support");
    require(!describe(Transform{Op::gaussian, -1}).adaptive() &&
            !describe(Transform{Op::gaussian, (std::numeric_limits<double>::max)()}).adaptive(),
            "invalid Gaussian scheduled before eager validation");
    for (auto op : {Op::prewitt, Op::sobel, Op::scharr}) {
        const auto d = describe(Transform{op});
        require(d.halo == 1 && d.tileable && !d.inplace && d.effect == Effect::pure,
                "stencil cannot read an overwritten neighbor");
    }
    for (auto op : {Op::invert, Op::scale, Op::add, Op::clamp}) {
        const auto d = describe(Transform{op});
        require(d.inplace && d.adaptive() && d.precision == Precision::preserve && !d.halo,
                "point transform lost layout preservation");
    }
    require(describe(Transform{Op::cast_f32}).precision == Precision::f32 &&
            describe(Transform{Op::cast_f64}).precision == Precision::f64 &&
            describe(Transform{Op::greater}).precision == Precision::boolean &&
            !describe(Transform{Op::greater}).inplace, "unsafe cast or predicate reuse");
}

#ifndef __EMSCRIPTEN__
void planning_environment() {
    std::fenv_t original;
    if (std::feholdexcept(&original) != 0) return;
    std::fesetround(FE_DOWNWARD);
    std::feraiseexcept(FE_DIVBYZERO);
    const int flags = std::fetestexcept(FE_ALL_EXCEPT);
    const int rounding = std::fegetround();
    volatile double sigma = 1.13;
    const auto normal = describe(Transform{Op::gaussian, sigma});
    const auto excessive = describe(Transform{Op::gaussian, (std::numeric_limits<double>::max)()});
    const bool accepted = eligible(InputRule::gaussian, std::array{image, A::number(sigma)});
    const auto pixels = work_pixels(InputRule::rescale, std::array{image, A::number(sigma)});
    const auto volume = tensor(T::u8, {4, 8, 12, 6});
    const auto saturated = work_pixels(InputRule::rescale,
        std::array{volume, values({1, 1, 1, (std::numeric_limits<double>::max)()})});
    const bool invalid = eligible(InputRule::gaussian,
        std::array{volume, values({1, 1, 1, (std::numeric_limits<double>::quiet_NaN)()})});
    const bool preserved = flags == std::fetestexcept(FE_ALL_EXCEPT) && rounding == std::fegetround();
    std::fesetenv(&original);
    require(normal.halo == 5 && !excessive.adaptive() && accepted && pixels > image.height * image.width,
            "metadata decisions changed under a non-default rounding mode");
    require(!invalid && saturated == (std::numeric_limits<std::size_t>::max)(),
            "last-axis nonfinite scale or saturated work lost");
    require(preserved, "planning leaked floating-point exceptions or changed the rounding mode");
}
#endif

void call_forms() {
    require(permits("filters.prewitt", {real}) && !permits("filters.threshold_mean", {real}) &&
            permits("filters.threshold_mean", {image}), "floating reduction order was relaxed");
    require(permits("metrics.mean_squared_error", {image, image}) &&
            !permits("metrics.mean_squared_error", {image, real}) &&
            !permits("exposure.match_histograms", {image, A{T::u8, 19, 33, 1}}), "invalid pair admitted");
    require(permits("color.rgb2gray", {rgb}) && !permits("color.rgb2gray", {A{T::f32, 33, 19, 3}}) &&
            !permits("color.rgb2gray", {image}), "color rank/type guard lost");
    require(permits("morphology.remove_small_objects", {mask}) &&
            !permits("morphology.remove_small_objects", {image}) &&
            !permits("morphology.erosion", {real}), "warning-prone morphology admitted");
    require(!permits("filters.sobel", {image, mask}) && !permits("filters.gaussian", {image, mask}) &&
            !permits("filters.gaussian", {image, A::number(std::numeric_limits<double>::quiet_NaN())}) &&
            permits("filters.gaussian", {image, A::number(.375)}), "confused scalar parameters and images");
    require(permits("filters.gaussian", {image, A::shape(2, 3), A::number(2.5)}) &&
            !permits("filters.gaussian", {rgb, A::shape(2, 3)}) &&
            !permits("filters.threshold_niblack", {image, A::shape(5, 4)}), "invalid per-axis form");
    require(!permits("filters.difference_of_gaussians", {image, A::shape(2, 3), A::shape(4, 2)}),
            "scale ordering must hold on every axis");
    require(!permits("filters.difference_of_gaussians", {image, A::number(2), A::number(1)}) &&
            permits("filters.difference_of_gaussians", {image, A::number(1), A::number(2)}), "invalid scale order");
    require(!permits("filters.unsharp_mask", {A{T::u8, 0, 5, 1}}) &&
            !permits("filters.prewitt", {A{T::u8, (std::numeric_limits<std::size_t>::max)(), 8, 1}}),
            "impossible extents admitted");
    auto writable = real;
    writable.writable = true;
    require(!permits("segmentation.inverse_gaussian_gradient", {real}) &&
            permits("segmentation.inverse_gaussian_gradient", {writable}), "native writable constraint lost");
}

void neighborhoods() {
    const A volume_fp{T::u8, 3, 3, 3};
    require(permits("filters.rank.generic.median", {image}) && !permits("filters.rank.mean", {image}) &&
            permits("filters.rank.mean", {image, fp}) && !permits("filters.rank.mean", {image, fp, fp}) &&
            !permits("filters.rank.mean", {real, fp}), "rank default, conversion or output-buffer guard lost");
    require(permits("filters.rank.mean", {rgb, volume_fp}) && !permits("filters.rank.mean", {rgb, fp}) &&
            permits("filters.rank.mean_bilateral", {rgb, volume_fp}) &&
            !permits("filters.rank.mean_bilateral", {rgb, fp}) &&
            permits("filters.rank.bilateral.mean_bilateral", {image, fp}), "footprint rank confused with dimensions");
    const auto rank = entry("filters.rank.mean").rule;
    require(option_only(rank, 2) && option_name(rank, 2) == "mask" && permits("filters.rank.mean", {image, fp, mask}),
            "rank mask confused with positional output");
    const auto histogram = entry("filters.rank.windowed_histogram").rule;
    require(!valid_arity(histogram, 2) && option_only(histogram, 2) && option_name(histogram, 2) == "n_bins" &&
            eligible(histogram, std::array{image, fp, A::number(16, true)}) &&
            !eligible(histogram, std::array{image, fp, A::number(257, true)}),
            "input-dependent histogram depth or positional output admitted");
    require(permits("filters.correlate_sparse", {image, fp}) &&
            !permits("filters.correlate_sparse", {image, A{T::u8, 2, 5, 1}}), "invalid sparse kernel admitted");
    require(permits("morphology.isotropic_erosion", {mask, A::number(3)}) &&
            !permits("morphology.isotropic_erosion", {mask, A::number(3), mask}), "caller-owned output admitted");
}

void spatial_ranks() {
    constexpr auto line = tensor(T::u8, {48});
    constexpr auto volume = tensor(T::u8, {2, 3, 8});
    constexpr auto singleton = tensor(T::u8, {6, 8, 1});
    constexpr auto four = tensor(T::u8, {2, 3, 4, 2});
    constexpr auto permuted = tensor(T::u8, {2, 3, 2, 4});
    constexpr auto plane = tensor(T::u8, {6, 8});
    for (const auto& a : {line, plane, volume, singleton, four}) {
        require(permits("filters.sobel", {a, A::number(static_cast<double>(a.rank() - 1), true)}) &&
                !permits("filters.sobel", {a, A::number(static_cast<double>(a.rank()), true)}) &&
                permits("filters.laplace", {a}) && permits("filters.butterworth", {a}) &&
                permits("filters.threshold_mean", {a}) && permits("metrics.mean_squared_error", {a, a}) &&
                permits("util.compare_images", {a, a}) && permits("measure.label", {a}) &&
                permits("color.gray2rgba", {a}) && permits("graph.pixel_graph", {a}) &&
                permits("restoration.denoise_tv_chambolle", {a}) &&
                work_pixels(InputRule::gradient, std::array{a}) == 48,
                "valid spatial rank, last axis or dense work count lost");
    }
    require(!permits("metrics.mean_squared_error", {four, permuted}) &&
            !permits("exposure.match_histograms", {singleton, plane}) &&
            !permits("morphology.reconstruction", {line, volume}) &&
            !permits("metrics.mean_squared_error", {four, tensor(T::f32, {2, 3, 4, 2})}),
            "equal flattened size is not a shape and dtype match");
    const auto broad = tensor(T::u8, {8, 9, 10, 7});
    const auto narrow = tensor(T::u8, {8, 9, 10, 6});
    require(permits("feature.match_template", {line, tensor(T::u8, {4})}) &&
            permits("feature.match_template", {broad, narrow}) &&
            !permits("feature.match_template", {narrow, broad}) &&
            !permits("feature.match_template", {broad, volume}) &&
            !permits("feature.match_template", {plane, singleton}),
            "template must fit every image axis without dropping singleton dimensions");
    require(permits("morphology.max_tree", {line}) &&
            permits("morphology.max_tree_local_maxima", {singleton}) &&
            permits("morphology.area_closing", {four, A::number(12), A::number(4, true)}) &&
            permits("morphology.diameter_opening", {broad}) &&
            !permits("morphology.max_tree_local_maxima", {broad, A::number(5, true)}) &&
            !permits("morphology.remove_objects_by_distance", {broad, A::number(1)}) &&
            !permits("segmentation.slic", {broad}) && !permits("measure.regionprops", {broad}),
            "component tree rank, connectivity, mutation or variable-result boundary lost");
    if constexpr (sizeof(std::size_t) > sizeof(std::int32_t)) {
        const auto wide = tensor(T::u8, {2, 1, 1, std::size_t((std::numeric_limits<std::int32_t>::max)())});
        require(permits("morphology.max_tree", {wide, A::number(1, true)}) &&
                !permits("morphology.max_tree", {wide, A::number(2, true)}),
                "max-tree neighbor offsets must fit int32 at the requested connectivity");
    }
    require(permits("metrics.structural_similarity", {broad, broad}) &&
            !permits("metrics.structural_similarity", {narrow, narrow}) &&
            permits("metrics.structural_similarity", {narrow, narrow, A::number(5, true)}) &&
            !permits("metrics.structural_similarity", {broad, narrow}),
            "SSIM must fit all axes and match both inputs");
    for (const auto name : {"filters.sobel_h", "filters.roberts", "feature.canny", "feature.corner_harris",
                            "feature.corner_shi_tomasi", "transform.iradon", "measure.perimeter_crofton",
                            "segmentation.chan_vese", "transform.swirl", "measure.euler_number"}) {
        require(!permits(name, {line}) && !permits(name, {four}), "dimension-specific call accidentally widened");
    }
    require(!permits("filters.sobel_v", {singleton}) && !permits("feature.canny", {singleton}) &&
            permits("feature.structure_tensor", {four}) &&
            !permits("filters.threshold_mean", {tensor(T::f32, {2, 3, 4, 2})}) &&
            !permits("filters.threshold_multiotsu", {permuted}) &&
            !permits("exposure.equalize_hist", {singleton}) &&
            !permits("segmentation.random_walker", {four, four}),
            "singleton axes, warnings, floating reductions, or ordered effects lost");
    constexpr auto max = (std::numeric_limits<std::size_t>::max)();
    constexpr auto limit = std::size_t((std::numeric_limits<std::ptrdiff_t>::max)());
    for (const auto& bad : {tensor(T::u8, {}), tensor(T::u8, {3, 4, 0, 1}), tensor(T::u8, {1, 2, 3, 4, 5}),
                            tensor(T::u8, {1, 2, 3, 4, 5, 3}), tensor(T::u8, {1, 1, 3, max / 2}),
                            tensor(T::f64, {1, 1, 1, limit / sizeof(double) + 1})})
        require(!permits("filters.gaussian", {bad}), "unrepresentable storage entered spatial dispatch");
}

void color_axes() {
    for (const auto& a : {tensor(T::u8, {24, 3}), tensor(T::u8, {4, 6, 3}),
                          tensor(T::u8, {2, 3, 4, 3}), tensor(T::u8, {2, 3, 4, 1, 3})}) {
        require(permits("color.rgb2gray", {a}) && permits("color.deltaE_cie76", {a, a}) &&
                work_pixels(InputRule::rgb, std::array{a}) == 24, "RGB counted as another spatial axis");
    }
    const auto rgb4 = tensor(T::u8, {2, 3, 4, 1, 3});
    const auto rgba4 = tensor(T::u8, {2, 3, 4, 1, 4});
    require(permits("color.rgba2rgb", {rgba4}) && !permits("color.rgb2gray", {rgba4}) &&
            !permits("color.rgb2gray", {tensor(T::u8, {3})}) &&
            !permits("color.rgb2gray", {tensor(T::u8, {2, 3, 3, 1})}) &&
            !permits("color.deltaE_cie76", {rgb4, tensor(T::u8, {2, 3, 1, 4, 3})}) &&
            !permits("filters.gaussian", {rgb4}) && !permits("util.invert", {rgb4}) &&
            work_pixels(InputRule::gaussian, std::array{rgb}) == 33 * 19 * 3,
            "the consumer, not the raw third dimension, decides color layout");
}

void spatial_parameters() {
    const auto four = tensor(T::u8, {2, 3, 4, 5});
    const auto mask4 = tensor(T::boolean, {2, 3, 4, 5});
    const auto fp4 = tensor(T::boolean, {3, 1, 3, 3});
    const auto fp3 = tensor(T::boolean, {3, 3, 3});
    for (const auto name : {"filters.rank.mean", "filters.rank.sum_percentile", "filters.rank.mean_bilateral",
                            "filters.rank.median", "filters.median", "morphology.erosion", "filters.correlate_sparse"}) {
        require(permits(name, {four, fp4}) && !permits(name, {four, fp3}),
                "footprint rank must include singleton axes");
    }
    require(permits("filters.rank.mean", {four, fp4, mask4}) &&
            !permits("filters.rank.mean", {four, fp4, tensor(T::boolean, {2, 3, 5, 4})}) &&
            permits("filters.rank.windowed_histogram", {four, fp4, A::number(32, true)}) &&
            !permits("filters.rank.windowed_histogram", {four, fp3, A::number(32, true)}) &&
            !permits("filters.correlate_sparse", {four, tensor(T::boolean, {3, 1, 3, 2})}),
            "mask shape, histogram rank or odd kernel guard lost");
    const auto low = values({0, .25, 1, 2});
    const auto high = values({0, .5, 1, 3});
    require(permits("filters.gaussian", {four, low}) &&
            permits("filters.gaussian", {four, shape({1, 2, 3, 4})}) &&
            permits("filters.gaussian", {four, shape({100000, 100000, 100000, 100000})}) &&
            permits("filters.unsharp_mask", {four, high, A::number(1)}) &&
            permits("filters.difference_of_gaussians", {four, low, high}) &&
            !permits("filters.difference_of_gaussians", {four, low, values({1, 1, 2, 1})}) &&
            !permits("filters.gaussian", {four, values({1, 1, 1, -1})}) &&
            !permits("filters.gaussian", {four, values({1, 1, 1, 1e20})}) &&
            !permits("filters.gaussian", {four, values({1, 1, 1})}),
            "per-axis Gaussian rank, radius or scale ordering guard lost");
    require(permits("measure.block_reduce", {four, shape({1, 2, 3, 4})}) &&
            !permits("measure.block_reduce", {four, low}) &&
            permits("filters.threshold_niblack", {four, shape({1, 3, 5, 7})}) &&
            !permits("filters.threshold_local", {four, shape({1, 3, 5, 4})}) &&
            !permits("filters.threshold_sauvola", {four, shape({1, 3, 5})}) &&
            permits("exposure.equalize_adapthist", {four, shape({2, 2, 2, 2})}) &&
            !permits("exposure.equalize_adapthist", {four, A::number(256, true)}) &&
            permits("exposure.equalize_adapthist", {rgb, shape({2, 2})}),
            "axis-vector options must obey each eager block contract");
    const auto radius = A::number(2);
    require(permits("morphology.isotropic_dilation", {mask4, radius, values({1, 1, .5, 1})}) &&
            option_only(InputRule::isotropic, 2) &&
            !permits("morphology.isotropic_dilation", {mask4, radius, mask4}) &&
            permits("segmentation.expand_labels", {four, radius, shape({1, 1, 2, 3})}) &&
            !permits("segmentation.expand_labels", {four, radius, low}) &&
            !permits("segmentation.expand_labels", {four, radius, shape({1, 2, 3})}) &&
            permits("morphology.remove_small_holes", {mask4, A::number(3, true), A::number(4, true)}) &&
            !permits("morphology.remove_small_holes", {mask4, A::number(3, true), A::number(5, true)}),
            "spacing, output or connectivity was not validated against spatial rank");
}

void spatial_geometry() {
    const auto four = tensor(T::u8, {2, 3, 4, 5});
    const auto out = shape({4, 3, 8, 5});
    const auto scales = values({2, 1, .5, 2});
    const auto resize = InputRule::resize;
    require(eligible(resize, std::array{four, out}) && work_pixels(resize, std::array{four, out}) == 480 &&
            work_pixels(resize, std::array{four, shape({4, 3, 8})}) == 480 &&
            !eligible(resize, std::array{four, shape({3, 8})}) &&
            !eligible(resize, std::array{four, scales}) &&
            !eligible(resize, std::array{four, shape({4, 3, 8, 0})}) &&
            !eligible(resize, std::array{four, shape({1, 1, 1, 1, 1})}),
            "destination geometry must preserve only the inferred trailing axis");
    const auto rgb4 = tensor(T::u8, {2, 3, 4, 5, 3});
    require(eligible(resize, std::array{rgb4, out}) && work_pixels(resize, std::array{rgb4, out}) == 1440 &&
            permits("transform.rescale", {four, scales}) &&
            work_pixels(InputRule::rescale, std::array{four, scales}) == 240 &&
            work_pixels(InputRule::pyramid_up, std::array{four}) == 1920 &&
            !permits("transform.rescale", {four, values({1, 1, 1, 0})}) &&
            !permits("transform.rescale", {four, values({1, 1, 1})}) &&
            permits("transform.downscale_local_mean", {four, shape({2, 2, 1, 1})}) &&
            !permits("transform.downscale_local_mean", {four, shape({2, 2})}),
            "per-axis resize work or scale rank lost");
    const auto points = tensor(T::u8, {8, 4});
    require(permits("util.label_points", {points, out}) && !permits("util.label_points", {points, shape({2, 3})}) &&
            permits("transform.integrate", {four, points, points}) &&
            !permits("transform.integrate", {four, points, tensor(T::u8, {4, 8})}) &&
            permits("segmentation.checkerboard_level_set", {out}) &&
            work_pixels(InputRule::checkerboard, std::array{out}) == 480 &&
            permits("restoration.ball_kernel", {A::number(1), A::number(4, true)}) &&
            work_pixels(InputRule::ball_kernel, std::array{A::number(1), A::number(4, true)}) == 81,
            "N-D factories or coordinate tables lost spatial dimension");
}

void transforms() {
    const auto resize = entry("transform.resize").rule;
    const A dest = A::shape(80, 120);
    require(accepts_shape(resize, 1) && !accepts_shape(resize, 0) &&
            eligible(resize, std::array{rgb, dest}) && work_pixels(resize, std::array{rgb, dest}) == 80 * 120 * 3,
            "resampling cost ignored destination geometry");
    require(!eligible(resize, std::array{image, A::shape(0, 5)}) && !eligible(resize, std::array{image, fp}) &&
            !eligible(resize, std::array{mask, dest, A::number(1, true)}) &&
            eligible(resize, std::array{mask, dest, A::number(0, true)}), "unsupported interpolation admitted");
    require(permits("transform.warp", {image, A{T::f64, 3, 3, 1}}) &&
            !permits("transform.warp", {image, A::shape(3, 3)}), "non-matrix map admitted");
    require(permits("filters.butterworth", {image, A::number(.125)}) &&
            !permits("filters.butterworth", {image, A::number(.75)}) &&
            !permits("transform.frt2", {image}) && permits("transform.ifrt2", {A{T::u8, 8, 7, 1}}),
            "invalid spectral domain admitted");
    const auto radius = A::number(3, true);
    require(permits("morphology.disk", {radius}) && !permits("morphology.disk", {image}) &&
            work_pixels(entry("morphology.disk").rule, std::array{radius}) == 49 &&
            work_pixels(entry("morphology.ball").rule, std::array{radius}) == 343 &&
            work_pixels(entry("color.rgb2gray").rule, std::array{rgb}) == 33 * 19,
            "factory and channel-aware work accounting");
}
} // namespace

int main() {
    contracts();
    native_images();
#ifndef __EMSCRIPTEN__
    planning_environment();
#endif
    call_forms();
    neighborhoods();
    spatial_ranks();
    color_axes();
    spatial_parameters();
    spatial_geometry();
    transforms();
}
