#pragma once

#include <array>
#include <cstddef>
#include <initializer_list>
#include <string_view>

namespace slimcv::pipeline {

enum class Family { pointwise, stencil, reduction, separable, geometric, sparse, iterative, frontier, spectral, opaque };
// A guarded call may change its internal worker budget, never its position in
// the program. Only built-in native transforms have the pure contract.
enum class Effect { pure, guarded, ordered, constructor, mutation, random, io, state, callback, alias, lazy, warning, variable };
enum class Layout { unknown, preserve, gray, rgb, rgba, resampled, reduced, sparse };
enum class Precision { unknown, preserve, normalized, f32, f64, boolean };

// Each rule describes a *call form*, not all overloads of an API. The schema
// and cross-argument constraints are shared by the adapters in pipeline_ir.hpp.
enum class InputRule {
    ordered, gray, rgb, pair, mask, intensity, bytes, labels, intensity_nd, color, rgba,
    scalar_color, color_pair, scalar_color_pair, stains, inverse_stains,
    gamma, log_gain, sigmoid, contrast, equalize, clahe, hist_pair, blocks, ssim, moments, coordinates,
    minimum, multiotsu, perimeter, crofton, euler, rank, rank_median, rank_histogram,
    morphology, isotropic, median, sparse_kernel, gradient, laplace, inverse_gradient,
    gaussian, dog, unsharp, local, local_stats, gabor, hysteresis, canny, differentiation,
    tensor, hessian_det, hog, daisy, lbp, match_template, descriptor, ridge, ridge_nd,
    remove_small, clear_border, expand_labels, boundaries, mark_boundaries, reconstruction,
    tree, area, diameter, volume_mask, shortest_path, rolling, chambolle, bregman,
    flow, flow_ilk, chan_vese, wavelet, butterworth, frt, ifrt, rotate, swirl, warp, warp_coordinates,
    resize, rescale, downscale, pyramid_up, pyramid_down, matrix, polygon, grid, subdivision,
    integrate, disk, ball, octahedron, checkerboard, level_set, seeds, ball_kernel, ellipsoid_kernel,
    gabor_kernel, label_points, montage
};

struct CatalogEntry {
    std::string_view name;
    std::string_view effect; // Human-readable diagnostic, never used for dispatch.
    InputRule rule;
    Family family = Family::opaque;
    Effect behavior = Effect::ordered;
    Layout layout = Layout::unknown;
    Precision precision = Precision::unknown;
    std::size_t halo = 0; // Default footprint; zero for nonlocal or runtime-defined support.
    std::size_t index = std::size_t(-1);

    friend constexpr bool operator==(const CatalogEntry&, const CatalogEntry&) = default;
};

// One entry per public name in spec/api.json. Effects describe the operation,
// not permission to reorder it. Aliases follow their primary entry so bindings
// sharing a callable can consistently report the first name.
inline constexpr auto catalog_entries = [] {
    std::array<CatalogEntry, 434> entries{};
    using F = Family;
    using E = Effect;
    using R = InputRule;
    using L = Layout;
    using P = Precision;
    using Names = std::initializer_list<std::string_view>;
    std::size_t next = 0;
    auto group = [&](F family, std::string_view label, R rule, Names names,
                     L layout = L::preserve, std::size_t halo = 0, P precision = P::unknown) {
        for (auto name : names) {
            entries[next] = {name, label, rule, family, E::guarded, layout, precision, halo, next};
            ++next;
        }
    };
    auto ordered = [&](F family, std::string_view label, Names names, E effect = E::ordered) {
        for (auto name : names) {
            entries[next] = {name, label, R::ordered, family, effect, L::unknown, P::unknown, 0, next};
            ++next;
        }
    };

    // Independent pixels. Transcendental SIMD approximations with scalar
    // tails need the scalar backend: different partitions move those tails.
    group(F::pointwise, "pointwise", R::intensity_nd, {"color.gray2rgb"}, L::rgb, 0, P::preserve);
    group(F::pointwise, "pointwise", R::intensity_nd, {"color.gray2rgba"}, L::rgba, 0, P::preserve);
    group(F::pointwise, "pointwise", R::intensity_nd, {"util.invert"}, L::preserve, 0, P::preserve);
    group(F::pointwise, "pointwise", R::rgb, {"color.rgb2gray"}, L::gray, 0, P::normalized);
    group(F::pointwise, "pointwise", R::rgb, {
        "color.rgb2rgbcie", "color.rgb2xyz", "color.rgb2ycbcr", "color.rgb2ydbdr", "color.rgb2yiq",
        "color.rgb2ypbpr", "color.rgb2yuv", "color.rgbcie2rgb", "color.ycbcr2rgb", "color.ydbdr2rgb",
        "color.yiq2rgb", "color.ypbpr2rgb", "color.yuv2rgb", "color.rgb2hed", "color.luv2xyz"
    }, L::rgb, 0, P::normalized);
    group(F::pointwise, "color-transform", R::color, {"color.rgb2hsv", "color.hsv2rgb"}, L::rgb, 0, P::normalized);
    group(F::pointwise, "color-transform", R::rgba, {"color.rgba2rgb"}, L::rgb, 0, P::normalized);
    group(F::pointwise, "color-transform", R::scalar_color, {
        "color.hed2rgb", "color.lab2lch", "color.lch2lab", "color.luv2rgb", "color.rgb2lab",
        "color.rgb2luv", "color.xyz2lab", "color.xyz2luv", "color.xyz2rgb"
    }, L::rgb, 0, P::normalized);
    group(F::pointwise, "color-transform", R::stains, {"color.separate_stains"}, L::rgb);
    group(F::pointwise, "color-transform", R::inverse_stains, {"color.combine_stains"}, L::rgb);
    group(F::pointwise, "color-distance", R::color_pair, {"color.deltaE_cie76"}, L::gray);
    group(F::pointwise, "color-distance", R::scalar_color_pair, {
        "color.deltaE_ciede2000", "color.deltaE_ciede94", "color.deltaE_cmc"
    }, L::gray);
    group(F::pointwise, "pointwise", R::pair, {"util.compare_images"});
    group(F::pointwise, "pointwise", R::gamma, {"exposure.adjust_gamma"});
    group(F::pointwise, "pointwise", R::log_gain, {"exposure.adjust_log"});
    group(F::pointwise, "pointwise", R::sigmoid, {"exposure.adjust_sigmoid"});
    group(F::pointwise, "pointwise", R::bytes, {"util.img_as_bool"}, L::preserve, 0, P::boolean);
    group(F::pointwise, "pointwise", R::bytes, {"util.img_as_float", "util.img_as_float64"}, L::preserve, 0, P::f64);
    group(F::pointwise, "pointwise", R::bytes, {"util.img_as_float32"}, L::preserve, 0, P::f32);
    group(F::pointwise, "pointwise", R::bytes, {"util.img_as_int", "util.img_as_uint"});

    // Integer histograms, fixed output partitions or a fixed final reduction
    // order. In particular threshold_mean's floating partials are not legal.
    group(F::reduction, "reduction", R::pair, {"metrics.mean_squared_error"}, L::reduced);
    group(F::reduction, "reduction", R::ssim, {"metrics.structural_similarity"}, L::reduced, 3);
    group(F::reduction, "histogram", R::hist_pair, {"exposure.match_histograms"});
    group(F::reduction, "histogram", R::clahe, {"exposure.equalize_adapthist"});
    group(F::reduction, "histogram", R::equalize, {"exposure.equalize_hist"});
    group(F::reduction, "contrast", R::bytes, {"exposure.rescale_intensity"});
    group(F::reduction, "reduction", R::contrast, {"exposure.is_low_contrast"}, L::reduced);
    group(F::reduction, "reduction", R::bytes, {"filters.threshold_mean", "measure.shannon_entropy"}, L::reduced);
    group(F::reduction, "reduction", R::minimum, {"filters.threshold_minimum"}, L::reduced);
    group(F::reduction, "reduction", R::multiotsu, {"filters.threshold_multiotsu"}, L::reduced);
    group(F::reduction, "reduction", R::blocks, {"measure.block_reduce"}, L::resampled);
    group(F::reduction, "reduction", R::perimeter, {"measure.perimeter"}, L::reduced);
    group(F::reduction, "reduction", R::euler, {"measure.euler_number"}, L::reduced);
    group(F::reduction, "reduction", R::crofton, {"measure.perimeter_crofton"}, L::reduced);
    group(F::reduction, "reduction", R::moments, {"measure.moments"}, L::reduced);
    group(F::reduction, "reduction", R::coordinates, {"measure.moments_coords"}, L::reduced);
    group(F::reduction, "prefix-sum", R::bytes, {"transform.integral_image"});
    group(F::reduction, "reduction", R::integrate, {"transform.integrate"}, L::reduced);

    // The output is freshly allocated. In particular, a third positional
    // rank argument is an out buffer, *not* another image to optimize.
    group(F::stencil, "stencil", R::rank_median, {"filters.rank.median", "filters.rank.generic.median"}, L::preserve, 1, P::preserve);
    group(F::stencil, "stencil", R::rank, {
        "filters.rank.autolevel", "filters.rank.enhance_contrast", "filters.rank.entropy",
        "filters.rank.equalize", "filters.rank.geometric_mean", "filters.rank.gradient", "filters.rank.majority",
        "filters.rank.maximum", "filters.rank.mean", "filters.rank.minimum", "filters.rank.modal",
        "filters.rank.noise_filter", "filters.rank.otsu", "filters.rank.pop", "filters.rank.subtract_mean",
        "filters.rank.sum", "filters.rank.threshold", "filters.rank.generic.autolevel",
        "filters.rank.generic.enhance_contrast", "filters.rank.generic.entropy", "filters.rank.generic.equalize",
        "filters.rank.generic.geometric_mean", "filters.rank.generic.gradient", "filters.rank.generic.majority",
        "filters.rank.generic.maximum", "filters.rank.generic.mean", "filters.rank.generic.minimum",
        "filters.rank.generic.modal", "filters.rank.generic.noise_filter", "filters.rank.generic.otsu",
        "filters.rank.generic.pop", "filters.rank.generic.subtract_mean", "filters.rank.generic.sum",
        "filters.rank.generic.threshold",
        "filters.rank.autolevel_percentile", "filters.rank.enhance_contrast_percentile",
        "filters.rank.gradient_percentile", "filters.rank.mean_bilateral", "filters.rank.mean_percentile",
        "filters.rank.percentile", "filters.rank.pop_bilateral", "filters.rank.pop_percentile",
        "filters.rank.subtract_mean_percentile", "filters.rank.sum_bilateral", "filters.rank.sum_percentile",
        "filters.rank.threshold_percentile", "filters.rank.bilateral.mean_bilateral",
        "filters.rank.bilateral.pop_bilateral", "filters.rank.bilateral.sum_bilateral"
    });
    group(F::stencil, "stencil", R::rank_histogram, {
        "filters.rank.windowed_histogram", "filters.rank.generic.windowed_histogram"
    }, L::unknown, 0, P::f64);
    group(F::stencil, "stencil", R::gradient, {"filters.prewitt", "filters.scharr", "filters.sobel"}, L::preserve, 1, P::normalized);
    group(F::stencil, "stencil", R::intensity, {
        "filters.prewitt_h", "filters.prewitt_v", "filters.scharr_h", "filters.scharr_v", "filters.sobel_h",
        "filters.sobel_v", "filters.roberts", "filters.roberts_neg_diag", "filters.roberts_pos_diag"
    }, L::preserve, 1, P::normalized);
    group(F::stencil, "stencil", R::laplace, {"filters.laplace"}, L::preserve, 1, P::normalized);
    group(F::stencil, "stencil", R::median, {"filters.median"}, L::preserve, 1, P::preserve);
    group(F::stencil, "stencil", R::morphology, {"morphology.dilation", "morphology.erosion"}, L::preserve, 1, P::preserve);
    group(F::stencil, "stencil", R::morphology, {
        "morphology.black_tophat", "morphology.closing", "morphology.opening", "morphology.white_tophat"
    }, L::preserve, 2, P::preserve);
    group(F::stencil, "stencil", R::local_stats, {"filters.threshold_niblack", "filters.threshold_sauvola"}, L::preserve, 7);
    group(F::stencil, "stencil", R::gabor, {"filters.gabor"}, L::unknown);
    group(F::stencil, "feature-map", R::intensity, {"feature.corner_kitchen_rosenfeld"}, L::preserve, 2);
    group(F::stencil, "feature-map", R::hessian_det, {"feature.hessian_matrix_det"});
    group(F::stencil, "descriptor", R::lbp, {"feature.local_binary_pattern"});
    group(F::stencil, "descriptor", R::hog, {"feature.hog"}, L::reduced);
    group(F::stencil, "descriptor", R::daisy, {"feature.daisy"}, L::resampled, 15);
    group(F::stencil, "denoising", R::rolling, {"restoration.rolling_ball"}, L::preserve, 100, P::preserve);
    group(F::stencil, "components", R::boundaries, {"segmentation.find_boundaries"}, L::preserve, 1, P::boolean);
    group(F::stencil, "components", R::mark_boundaries, {"segmentation.mark_boundaries"}, L::rgb, 1);

    group(F::separable, "stencil", R::gaussian, {"filters.gaussian"}, L::preserve, 4, P::normalized);
    group(F::separable, "stencil", R::dog, {"filters.difference_of_gaussians"}, L::preserve, 0, P::normalized);
    group(F::separable, "stencil", R::unsharp, {"filters.unsharp_mask"}, L::preserve, 4, P::normalized);
    group(F::separable, "stencil", R::gradient, {"filters.farid"}, L::preserve, 2, P::normalized);
    group(F::separable, "stencil", R::intensity, {"filters.farid_h", "filters.farid_v"}, L::preserve, 2, P::normalized);
    group(F::separable, "stencil", R::local, {"filters.threshold_local"}, L::preserve, 1);
    group(F::separable, "stencil", R::inverse_gradient, {"segmentation.inverse_gaussian_gradient"}, L::preserve, 20, P::preserve);
    // Spacing is guarded only by name. The third positional argument is out.
    group(F::separable, "distance", R::isotropic, {
        "morphology.isotropic_closing", "morphology.isotropic_dilation",
        "morphology.isotropic_erosion", "morphology.isotropic_opening"
    }, L::preserve, 0, P::boolean);
    group(F::separable, "stencil", R::ridge, {"filters.frangi", "filters.hessian"});
    group(F::separable, "stencil", R::ridge_nd, {"filters.meijering"});
    group(F::separable, "stencil", R::ridge, {"filters.sato"});
    group(F::separable, "feature-map", R::differentiation, {"feature.shape_index"}, L::preserve, 6);
    group(F::separable, "feature-map", R::tensor, {"feature.structure_tensor"}, L::unknown, 5);
    group(F::separable, "feature-map", R::differentiation, {"feature.corner_foerstner", "feature.corner_shi_tomasi"}, L::preserve, 5);
    group(F::separable, "feature-map", R::descriptor, {"feature.corner_harris"}, L::preserve, 5);
    group(F::separable, "descriptor", R::descriptor, {"feature.multiscale_basic_features"}, L::unknown);

    group(F::sparse, "sparse-graph", R::bytes, {"graph.pixel_graph"}, L::sparse);
    group(F::sparse, "stencil", R::sparse_kernel, {"filters.correlate_sparse"});
    group(F::frontier, "components", R::remove_small, {"morphology.remove_small_holes", "morphology.remove_small_objects"});
    group(F::frontier, "components", R::bytes, {"color.label2rgb"}, L::rgb);
    group(F::frontier, "components", R::labels, {"measure.label", "morphology.label"});
    group(F::frontier, "components", R::clear_border, {"segmentation.clear_border"});
    group(F::frontier, "components", R::expand_labels, {"segmentation.expand_labels"});
    group(F::frontier, "components", R::reconstruction, {"morphology.reconstruction"});
    group(F::frontier, "components", R::tree, {"morphology.max_tree"}, L::unknown);
    group(F::frontier, "components", R::tree, {"morphology.max_tree_local_maxima"});
    group(F::frontier, "components", R::area, {"morphology.area_closing", "morphology.area_opening"});
    group(F::frontier, "components", R::diameter, {"morphology.diameter_closing", "morphology.diameter_opening"});
    group(F::frontier, "threshold", R::hysteresis, {"filters.apply_hysteresis_threshold"}, L::preserve, 0, P::boolean);
    group(F::frontier, "feature-map", R::canny, {"feature.canny"}, L::preserve, 0, P::boolean);
    group(F::frontier, "graph", R::shortest_path, {"graph.shortest_path"}, L::reduced);

    // Solver-wide reductions use the kernel's fixed tree/ordered sweep.
    // Independent rows may move between workers, iterations may not.
    group(F::iterative, "iterative", R::chambolle, {"restoration.denoise_tv_chambolle"});
    group(F::iterative, "iterative", R::bregman, {"restoration.denoise_tv_bregman"});
    group(F::iterative, "iterative", R::chan_vese, {"segmentation.chan_vese"}, L::preserve, 0, P::boolean);
    group(F::iterative, "iterative", R::flow, {"registration.optical_flow_tvl1"}, L::unknown, 0, P::f32);
    group(F::iterative, "iterative", R::flow_ilk, {"registration.optical_flow_ilk"}, L::unknown, 7, P::f32);
    group(F::iterative, "components", R::volume_mask, {"morphology.skeletonize"}, L::preserve, 0, P::boolean);

    group(F::spectral, "transform", R::butterworth, {"filters.butterworth"}, L::preserve, 0, P::normalized);
    group(F::spectral, "transform", R::frt, {"transform.frt2"}, L::resampled);
    group(F::spectral, "transform", R::ifrt, {"transform.ifrt2"}, L::resampled, 0, P::f64);
    group(F::spectral, "transform", R::gray, {"transform.iradon"}, L::resampled);
    group(F::spectral, "denoising", R::wavelet, {"restoration.denoise_wavelet"});
    group(F::spectral, "feature-map", R::match_template, {"feature.match_template"}, L::resampled);
    group(F::geometric, "resampling", R::resize, {"transform.resize"}, L::resampled);
    group(F::geometric, "resampling", R::rescale, {"transform.rescale"}, L::resampled);
    group(F::geometric, "resampling", R::downscale, {"transform.downscale_local_mean"}, L::resampled);
    group(F::geometric, "resampling", R::pyramid_up, {"transform.pyramid_expand"}, L::resampled);
    group(F::geometric, "resampling", R::pyramid_down, {"transform.pyramid_reduce"}, L::resampled);
    group(F::geometric, "resampling", R::rotate, {"transform.rotate"});
    group(F::geometric, "resampling", R::warp, {"transform.warp"});
    group(F::geometric, "resampling", R::warp_coordinates, {"transform.warp_coords"}, L::resampled);
    group(F::geometric, "resampling", R::swirl, {"transform.swirl"});
    group(F::geometric, "resampling", R::gray, {"transform.warp_polar"}, L::resampled);
    group(F::geometric, "geometry", R::matrix, {"transform.matrix_transform"});
    group(F::geometric, "geometry", R::polygon, {"measure.points_in_poly"}, L::reduced);
    group(F::geometric, "geometry", R::grid, {"measure.grid_points_in_poly"}, L::resampled);
    group(F::geometric, "geometry", R::subdivision, {"measure.subdivide_polygon"}, L::resampled);
    group(F::geometric, "rasterization", R::label_points, {"util.label_points"}, L::resampled);
    group(F::geometric, "resampling", R::montage, {"util.montage"}, L::resampled, 0, P::preserve);

    group(F::geometric, "footprint", R::disk, {"morphology.disk", "morphology.diamond"}, L::resampled);
    group(F::geometric, "footprint", R::ball, {"morphology.ball"}, L::resampled);
    group(F::geometric, "footprint", R::octahedron, {"morphology.octahedron"}, L::resampled);
    group(F::geometric, "factory", R::ball_kernel, {"restoration.ball_kernel"}, L::resampled);
    group(F::geometric, "factory", R::ellipsoid_kernel, {"restoration.ellipsoid_kernel"}, L::resampled);
    group(F::geometric, "factory", R::level_set, {"segmentation.disk_level_set"}, L::resampled);
    group(F::pointwise, "factory", R::checkerboard, {"segmentation.checkerboard_level_set"}, L::resampled);
    group(F::pointwise, "factory", R::seeds, {"util.regular_seeds"}, L::resampled);
    group(F::spectral, "factory", R::gabor_kernel, {"filters.gabor_kernel"}, L::resampled);

    // Ordered entries still carry the mathematical family. Their effects,
    // argument protocols, variable outputs or serial kernels prohibit tuning.
    ordered(F::opaque, "constructor", {
        "feature.BRIEF", "feature.CENSURE", "feature.Cascade", "feature.ORB", "feature.SIFT",
        "filters.LPIFilter2D", "future.TrainableSegmenter", "graph.MCP", "graph.MCP_Connect",
        "graph.MCP_Flexible", "graph.MCP_Geometric", "graph.RAG", "io.ImageCollection", "io.MultiImage",
        "measure.CircleModel", "measure.EllipseModel", "measure.LineModelND", "measure.RansacModelProtocol",
        "transform.AffineTransform", "transform.EssentialMatrixTransform", "transform.EuclideanTransform",
        "transform.FundamentalMatrixTransform", "transform.PiecewiseAffineTransform",
        "transform.PolynomialTransform", "transform.ProjectiveTransform", "transform.SimilarityTransform",
        "transform.ThinPlateSplineTransform", "util.FailedEstimationAccessError"
    }, E::constructor);
    ordered(F::sparse, "output-buffer", {"morphology.remove_objects_by_distance", "util.map_array"}, E::mutation);
    ordered(F::geometric, "writes-input", {"draw.set_color"}, E::mutation);
    ordered(F::sparse, "writes-input", {"graph.cut_threshold", "graph.merge_hierarchical"}, E::mutation);
    ordered(F::frontier, "writes-input", {"morphology.flood_fill", "segmentation.flood_fill"}, E::mutation);
    ordered(F::geometric, "random", {
        "data.binary_blobs", "draw.random_shapes", "feature.draw_haar_like_feature", "transform.probabilistic_hough_line"
    }, E::random);
    ordered(F::iterative, "random", {"feature.learn_gmm", "measure.ransac", "segmentation.quickshift"}, E::random);
    ordered(F::frontier, "random", {"morphology.medial_axis", "restoration.unwrap_phase"}, E::random);
    ordered(F::spectral, "random", {"restoration.unsupervised_wiener"}, E::random);
    ordered(F::pointwise, "random", {"util.random_noise"}, E::random);
    ordered(F::sparse, "random-write", {"graph.cut_normalized"}, E::random);
    ordered(F::opaque, "io", {
        "data.file_hash", "io.concatenate_images", "io.imread", "io.imread_collection",
        "io.imread_collection_wrapper", "io.imsave", "io.load_sift", "io.load_surf"
    }, E::io);
    ordered(F::opaque, "shared-state", {"io.pop", "io.push"}, E::state);
    ordered(F::opaque, "interactive", {"future.manual_lasso_segmentation", "future.manual_polygon_segmentation"}, E::io);
    ordered(F::spectral, "callback", {"filters.filter_forward", "filters.filter_inverse", "filters.wiener"}, E::callback);
    ordered(F::iterative, "callback", {
        "filters.threshold_li", "segmentation.morphological_chan_vese", "segmentation.morphological_geodesic_active_contour"
    }, E::callback);
    ordered(F::opaque, "callback", {
        "future.fit_segmenter", "future.predict_segmenter", "restoration.calibrate_denoiser",
        "restoration.cycle_spin", "restoration.denoise_invariant"
    }, E::callback);
    ordered(F::geometric, "callback", {"measure.profile_line"}, E::callback);
    ordered(F::geometric, "view", {
        "morphology.mirror_footprint", "morphology.pad_footprint", "util.crop", "util.slice_along_axes",
        "util.view_as_blocks", "util.view_as_windows"
    }, E::alias);
    ordered(F::geometric, "iterator", {
        "transform.order_angles_golden_ratio", "transform.pyramid_gaussian", "transform.pyramid_laplacian"
    }, E::lazy);
    ordered(F::pointwise, "warnings", {"color.lab2rgb", "color.lab2xyz"}, E::warning);
    ordered(F::separable, "warnings", {"feature.hessian_matrix"}, E::warning);
    ordered(F::reduction, "warnings", {
        "filters.threshold_isodata", "filters.threshold_yen", "metrics.adapted_rand_error",
        "metrics.hausdorff_pair", "metrics.normalized_mutual_information", "metrics.normalized_root_mse",
        "metrics.peak_signal_noise_ratio", "measure.pearson_corr_coeff"
    }, E::warning);
    ordered(F::stencil, "warnings", {
        "morphology.binary_closing", "morphology.binary_dilation", "morphology.binary_erosion", "morphology.binary_opening"
    }, E::warning);
    ordered(F::geometric, "warnings", {"morphology.convex_hull_image", "morphology.convex_hull_object"}, E::warning);
    ordered(F::spectral, "warnings", {"registration.phase_cross_correlation", "transform.radon"}, E::warning);
    ordered(F::iterative, "warnings", {"transform.iradon_sart", "segmentation.random_walker"}, E::warning);
    ordered(F::sparse, "warnings", {"segmentation.join_segmentations"}, E::warning);
    ordered(F::reduction, "variable-result", {
        "exposure.cumulative_distribution", "exposure.histogram", "filters.rank_order", "filters.threshold_otsu",
        "filters.threshold_triangle", "measure.intersection_coeff", "measure.manders_coloc_coeff",
        "measure.manders_overlap_coeff", "util.unique_rows"
    }, E::variable);
    ordered(F::stencil, "variable-result", {
        "feature.blob_dog", "feature.blob_doh", "feature.blob_log", "feature.corner_peaks", "feature.peak_local_max",
        "measure.find_contours", "measure.marching_cubes", "transform.hough_circle_peaks", "transform.hough_line_peaks"
    }, E::variable);
    ordered(F::sparse, "variable-result", {
        "feature.match_descriptors", "measure.regionprops", "measure.regionprops_table", "metrics.contingency_table",
        "segmentation.relabel_sequential"
    }, E::variable);
    ordered(F::geometric, "variable-result", {"transform.hough_ellipse", "measure.approximate_polygon"}, E::variable);
    ordered(F::pointwise, "color-transform", {"color.convert_colorspace"});
    ordered(F::opaque, "metadata", {"color.xyz_tristimulus_values", "util.dtype_limits"});
    ordered(F::geometric, "factory", {"data.checkerboard", "data.shepp_logan_phantom", "util.regular_grid"});
    ordered(F::spectral, "factory", {"filters.window"});
    ordered(F::geometric, "rasterization", {
        "draw.bezier_curve", "draw.circle_perimeter", "draw.circle_perimeter_aa", "draw.disk", "draw.ellipse",
        "draw.ellipse_perimeter", "draw.ellipsoid", "draw.line", "draw.line_aa", "draw.line_nd",
        "draw.polygon", "draw.polygon2mask", "draw.polygon_perimeter", "draw.rectangle",
        "draw.rectangle_perimeter", "feature.draw_multiblock_lbp"
    });
    ordered(F::geometric, "geometry", {"draw.ellipsoid_stats", "transform.estimate_transform"});
    ordered(F::stencil, "descriptor", {
        "feature.corner_orientations", "feature.corner_subpix", "feature.haar_like_feature",
        "feature.haar_like_feature_coord", "feature.multiblock_lbp"
    });
    ordered(F::reduction, "descriptor", {"feature.graycomatrix", "feature.graycoprops"});
    ordered(F::stencil, "feature-map", {"feature.corner_fast", "feature.corner_moravec"});
    ordered(F::pointwise, "feature-map", {"feature.hessian_matrix_eigvals", "feature.structure_tensor_eigenvalues"});
    ordered(F::sparse, "graph", {"graph.central_pixel", "graph.rag_boundary", "graph.rag_mean_color"});
    ordered(F::frontier, "graph", {"graph.route_through_array"});
    ordered(F::reduction, "reduction", {
        "measure.blur_effect", "measure.centroid", "measure.inertia_tensor", "measure.inertia_tensor_eigvals",
        "measure.mesh_surface_area", "measure.moments_central", "measure.moments_coords_central",
        "measure.moments_hu", "measure.moments_normalized", "metrics.hausdorff_distance",
        "metrics.variation_of_information", "restoration.estimate_sigma"
    });
    ordered(F::geometric, "footprint", {
        "morphology.ellipse", "morphology.footprint_from_sequence", "morphology.footprint_rectangle",
        "morphology.octagon", "morphology.star"
    });
    ordered(F::frontier, "components", {
        "morphology.flood", "morphology.h_maxima", "morphology.h_minima", "morphology.local_maxima",
        "morphology.local_minima", "segmentation.felzenszwalb", "segmentation.flood", "segmentation.watershed"
    });
    ordered(F::iterative, "iterative", {
        "morphology.thin", "restoration.inpaint_biharmonic", "restoration.richardson_lucy",
        "segmentation.active_contour", "segmentation.slic"
    });
    // Bilateral can return the input, and NL-means combines worker-local
    // floating sums in team-dependent order. Neither is a safe trial.
    ordered(F::stencil, "denoising", {"restoration.denoise_bilateral"}, E::alias);
    ordered(F::stencil, "denoising", {"restoration.denoise_nl_means"});
    ordered(F::spectral, "denoising", {"restoration.wiener"});
    ordered(F::geometric, "transform", {"transform.hough_circle", "transform.hough_line"});
    ordered(F::geometric, "resampling", {"transform.resize_local_mean"});
    ordered(F::pointwise, "may-alias", {"util.img_as_ubyte"}, E::alias);
    ordered(F::reduction, "model", {"feature.fisher_vector"});

    return entries;
}();
static_assert(!catalog_entries.back().name.empty());

// Check this at capture, before copying an entry into a plan. Textual names
// are never credentials, even with a matching rule and diagnostic label.
inline constexpr bool is_catalog_entry(const CatalogEntry& entry) noexcept {
    return entry.index < catalog_entries.size() && &entry == &catalog_entries[entry.index];
}

} // namespace slimcv::pipeline
