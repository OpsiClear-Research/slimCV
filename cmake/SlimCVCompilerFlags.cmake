# Compiler flags, floating-point policies, and per-source overrides for slimcv and _core.

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(slimcv PRIVATE
        -Werror=unused-function
        -Werror=parentheses
        -Werror=misleading-indentation
        -Werror=int-in-bool-context)
endif()

if(MSVC)
    target_compile_options(slimcv PRIVATE /W4 /Zc:inline /Gy /Gw)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND CMAKE_CXX_COMPILER_ARCHITECTURE_ID STREQUAL "x64")
        # clang-cl lowers the FFT angle's 128-bit division to compiler-rt.
        # Include the runtime in the static SDK so consumers can link with MSVC too.
        execute_process(COMMAND "${CMAKE_CXX_COMPILER}" /clang:--rtlib=compiler-rt /clang:--print-libgcc-file-name
            OUTPUT_VARIABLE slimcv_clang_builtins OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
        set_property(TARGET slimcv APPEND PROPERTY STATIC_LIBRARY_OPTIONS "${slimcv_clang_builtins}")
    endif()
else()
    target_compile_options(slimcv PRIVATE
        -Wall -Wextra -Wpedantic
        -ffp-contract=off -fno-fast-math
        -ffunction-sections -fdata-sections)
endif()

# Mutually exclusive floating-point policy partitions for core sources.
# Strict + rounding-math (MSVC /fp:strict; non-MSVC -frounding-math atop target FP flags).
set(SLIMCV_CORE_FP_STRICT_ROUNDING_SOURCES
    src/active_contour.cpp
    src/adaptive.cpp
    src/approximate_polygon.cpp
    src/bezier_curve.cpp
    src/blob_detectors.cpp
    src/block_reduce.cpp
    src/brief.cpp
    src/canny.cpp
    src/cascade.cpp
    src/censure.cpp
    src/chan_vese.cpp
    src/circle_perimeter_aa.cpp
    src/colocalization.cpp
    src/color.cpp
    src/compare_images.cpp
    src/convex_hull_image.cpp
    src/convex_hull_object.cpp
    src/coords.cpp
    src/corner_fast.cpp
    src/corner_moravec.cpp
    src/corner_orientations.cpp
    src/crop.cpp
    src/data_checkerboard.cpp
    src/data_loaders_a.cpp
    src/data_loaders_b.cpp
    src/data_shepp_logan_phantom.cpp
    src/denoise_bilateral.cpp
    src/distance_transform.cpp
    src/draw_coordinates.cpp
    src/draw_haar_like_feature.cpp
    src/draw_multiblock_lbp.cpp
    src/draw_polygon.cpp
    src/draw_set_color.cpp
    src/ellipsoid_stats.cpp
    src/epipolar.cpp
    src/euler_number.cpp
    src/expand_labels.cpp
    src/feature_descriptors.cpp
    src/felzenszwalb.cpp
    src/find_boundaries.cpp
    src/find_contours.cpp
    src/finite_radon.cpp
    src/fisher_vector.cpp
    src/flood_fill.cpp
    src/footprint_shapes.cpp
    src/future_filters.cpp
    src/geom2d_ops.cpp
    src/geometric_models.cpp
    src/graph_paths.cpp
    src/graph_rag.cpp
    src/gray_texture.cpp
    src/h_extrema.cpp
    src/haar_like_features.cpp
    src/hausdorff.cpp
    src/hough_circle.cpp
    src/hough_circle_peaks.cpp
    src/hough_ellipse.cpp
    src/hough_line.cpp
    src/hough_line_peaks.cpp
    src/inertia.cpp
    src/io_suite.cpp
    src/isotropic_morphology.cpp
    src/join_segmentations.cpp
    src/label_pair_metrics.cpp
    src/label_points.cpp
    src/level_set.cpp
    src/line_aa.cpp
    src/line_model_nd.cpp
    src/map_array.cpp
    src/marching_cubes.cpp
    src/mark_boundaries.cpp
    src/match_descriptors.cpp
    src/matrix_transform.cpp
    src/max_tree.cpp
    src/max_tree_stages.cpp
    src/medial_axis.cpp
    src/mesh_surface_area.cpp
    src/moments.cpp
    src/moments_hu.cpp
    src/moments_normalized.cpp
    src/morphological_snakes.cpp
    src/orb.cpp
    src/order_angles_golden_ratio.cpp
    src/peak_local_max.cpp
    src/pearson.cpp
    src/perimeter.cpp
    src/perimeter_crofton.cpp
    src/phase_cross_correlation.cpp
    src/piecewise_affine.cpp
    src/polygon.cpp
    src/polygon_perimeter.cpp
    src/polynomial.cpp
    src/probabilistic_hough_line.cpp
    src/quickshift.cpp
    src/random_noise.cpp
    src/random_shapes.cpp
    src/random_walker.cpp
    src/reconstruction.cpp
    src/rectangle_perimeter.cpp
    src/regionprops_state.cpp
    src/regionprops_table.cpp
    src/registration_flows.cpp
    src/regular_grid.cpp
    src/regular_seeds.cpp
    src/remove_objects_by_distance.cpp
    src/resample.cpp
    src/resize_local_mean.cpp
    src/restoration_denoise.cpp
    src/restoration_extra.cpp
    src/rolling_ball.cpp
    src/rolling_ball_kernels.cpp
    src/shannon_entropy.cpp
    src/sift.cpp
    src/skeletonize.cpp
    src/slic.cpp
    src/slimcv_c.cpp
    src/spatial_cdt_offset.cpp
    src/spatial_geometry.cpp
    src/structural_similarity.cpp
    src/subdivide_polygon.cpp
    src/thin.cpp
    src/thin_plate_spline.cpp
    src/tomography.cpp
    src/tv_bregman.cpp
    src/tv_chambolle.cpp
    src/tv_denoise.cpp
    src/tv_reductions.cpp
    src/unique_rows.cpp
    src/util_views.cpp
    src/variation_of_information.cpp
    src/warp.cpp
    src/watershed.cpp
)

# Strict without rounding-math (MSVC /fp:strict; non-MSVC inherits target -ffp-contract=off -fno-fast-math).
set(SLIMCV_CORE_FP_STRICT_SOURCES
    src/agast.cpp
    src/akaze.cpp
    src/anisotropic_diffusion.cpp
    src/calib3d_ba.cpp
    src/calib3d_camera.cpp
    src/calib3d_fisheye_stereo.cpp
    src/calib3d_omni_handeye.cpp
    src/calib3d_pose_graph.cpp
    src/calib3d_sfm.cpp
    src/calib3d_solvers.cpp
    src/calib3d_vio_direct.cpp
    src/clahe.cpp
    src/codecs_hdr_exr.cpp
    src/codecs_jpeg.cpp
    src/codecs_png.cpp
    src/codecs_tiff.cpp
    src/color_isp.cpp
    src/comp_photo.cpp
    src/component_consumers.cpp
    src/components.cpp
    src/contrast.cpp
    src/corner_response.cpp
    src/deconvolve_admm.cpp
    src/denoise_bm3d.cpp
    src/document_dewarp.cpp
    src/downscale.cpp
    src/draw_ellipse_perimeter.cpp
    src/draw_ellipsoid.cpp
    src/ecc.cpp
    src/eikonal.cpp
    src/fast_filters.cpp
    src/feature_affine_cov.cpp
    src/feature_codes.cpp
    src/feature_lbd_pc_ght.cpp
    src/fft.cpp
    src/fiducials.cpp
    src/find_contours_hierarchy.cpp
    src/footprint_decomposition.cpp
    src/footprint_dense.cpp
    src/footprint_util.cpp
    src/frangi.cpp
    src/gabor.cpp
    src/gabor_filter.cpp
    src/gaussian_nd.cpp
    src/geometry_detectors.cpp
    src/gpu_heavy_kernels.cpp
    src/gpu_vulkan_kernels.cpp
    src/grabcut.cpp
    src/gradient_nd.cpp
    src/hdr_enhance.cpp
    src/hessian.cpp
    src/hessian_det.cpp
    src/hierarchies.cpp
    src/histogram_matching.cpp
    src/hysteresis.cpp
    src/image_nd.cpp
    src/inpaint_patchmatch.cpp
    src/inpaint_telea.cpp
    src/integral.cpp
    src/integrate.cpp
    src/kitchen.cpp
    src/label_color.cpp
    src/level_set_narrow_band.cpp
    src/li.cpp
    src/lie.cpp
    src/linalg.cpp
    src/line_nd.cpp
    src/lsd.cpp
    src/maxflow.cpp
    src/medial_axis_3d.cpp
    src/median.cpp
    src/meijering.cpp
    src/metrics.cpp
    src/morphology_chords.cpp
    src/multiotsu.cpp
    src/normalized_mutual_information.cpp
    src/optical_flow_dis.cpp
    src/optical_flow_pyrlk.cpp
    src/optimize.cpp
    src/parallel_scan.cpp
    src/pipeline_avx512.cpp
    src/pipeline_batch.cpp
    src/pipeline_cost.cpp
    src/pipeline_gpu.cpp
    src/pipeline_image.cpp
    src/pipeline_neon.cpp
    src/pipeline_tuning.cpp
    src/pipeline_vector.cpp
    src/pipeline_vulkan.cpp
    src/poisson_blend.cpp
    src/projective.cpp
    src/radiomics.cpp
    src/rank.cpp
    src/registration_nonrigid.cpp
    src/resize_clip.cpp
    src/resize_half.cpp
    src/resize_range.cpp
    src/sato.cpp
    src/shape_index.cpp
    src/simd_portable_hot.cpp
    src/snic.cpp
    src/sparse.cpp
    src/sparse_cholesky.cpp
    src/sparse_linalg.cpp
    src/spatial_assignment.cpp
    src/spatial_index.cpp
    src/spline.cpp
    src/stereo_patchmatch.cpp
    src/stereo_rectify.cpp
    src/stitch_panorama.cpp
    src/structure_tensor.cpp
    src/superres_btv.cpp
    src/symmetric_eigen.cpp
    src/tomography_3d.cpp
    src/topology_persistence.cpp
    src/tracking_bgsub.cpp
    src/tracking_corr.cpp
    src/tracking_kalman.cpp
    src/tracking_mot.cpp
    src/tracking_video.cpp
    src/usac.cpp
    src/vision3d_gsplat.cpp
    src/vision3d_icp.cpp
    src/vision3d_io.cpp
    src/vision3d_mesh.cpp
    src/vision3d_mesh_ops.cpp
    src/vision3d_mvs.cpp
    src/vision3d_pointcloud.cpp
    src/vision3d_poisson.cpp
    src/vision3d_reg.cpp
    src/vision3d_tsdf.cpp
    src/vlad.cpp
    src/warp_vectorize.cpp
    src/wavelets.cpp
    src/window.cpp
)

if(MSVC)
    set_property(SOURCE
        ${SLIMCV_CORE_FP_STRICT_ROUNDING_SOURCES}
        ${SLIMCV_CORE_FP_STRICT_SOURCES}
        APPEND PROPERTY COMPILE_OPTIONS /fp:strict)
else()
    set_property(SOURCE ${SLIMCV_CORE_FP_STRICT_ROUNDING_SOURCES}
        APPEND PROPERTY COMPILE_OPTIONS -frounding-math)
    set_property(SOURCE src/order_angles_golden_ratio.cpp
        APPEND PROPERTY COMPILE_OPTIONS -fno-builtin-pow)
endif()

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    set_property(SOURCE src/polygon.cpp APPEND PROPERTY COMPILE_OPTIONS -Werror=missing-declarations)
elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    set_property(SOURCE src/polygon.cpp APPEND PROPERTY COMPILE_OPTIONS -Werror=missing-prototypes)
endif()

if(SLIMCV_HAS_AVX2)
    if(MSVC)
        set_source_files_properties(${SLIMCV_AVX2_SOURCES}
            PROPERTIES COMPILE_OPTIONS "/arch:AVX2;/fp:strict")
    else()
        set_property(SOURCE
            ${SLIMCV_AVX2_BASE_SOURCES}
            ${SLIMCV_AVX2_ROUNDING_SOURCES}
            ${SLIMCV_AVX2_POPCNT_SOURCES}
            APPEND PROPERTY COMPILE_OPTIONS -mavx2 -ffp-contract=off -fno-fast-math)
        set_property(SOURCE ${SLIMCV_AVX2_ROUNDING_SOURCES}
            APPEND PROPERTY COMPILE_OPTIONS -frounding-math)
        set_property(SOURCE ${SLIMCV_AVX2_POPCNT_SOURCES}
            APPEND PROPERTY COMPILE_OPTIONS -mpopcnt)
        set_source_files_properties(${SLIMCV_AVX2_FMA_SOURCES} PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-ffp-contract=off;-fno-fast-math")
    endif()
endif()

# The dispatcher stays baseline. AArch64 already includes Advanced SIMD.
if(SLIMCV_HAS_AVX512)
    if(MSVC)
        set_property(SOURCE ${SLIMCV_AVX512_SOURCES} APPEND PROPERTY COMPILE_OPTIONS /arch:AVX512)
    else()
        set_property(SOURCE ${SLIMCV_AVX512_SOURCES} APPEND PROPERTY COMPILE_OPTIONS
            -mavx512f -mavx512bw -mavx512dq -mavx512vl)
    endif()
endif()

if(MSVC)
    # Keep a single floating-point mode for every slimcv source.
    get_target_property(slimcv_sources slimcv SOURCES)
    foreach(source IN LISTS slimcv_sources)
        get_source_file_property(options "${source}" COMPILE_OPTIONS)
        if(NOT "/fp:strict" IN_LIST options)
            set_property(SOURCE "${source}" APPEND PROPERTY COMPILE_OPTIONS /fp:precise)
        endif()
    endforeach()
endif()

if(SLIMCV_BUILD_PYTHON)
    # Mutually exclusive floating-point policy partitions for Python binding sources.
    set(SLIMCV_PYTHON_FP_STRICT_ROUNDING_SOURCES
        src/bind_active_contour.cpp
        src/bind_api_morphology_ext.cpp
        src/bind_approximate_polygon.cpp
        src/bind_blob_detectors.cpp
        src/bind_block_reduce.cpp
        src/bind_brief.cpp
        src/bind_canny.cpp
        src/bind_cascade.cpp
        src/bind_censure.cpp
        src/bind_chan_vese.cpp
        src/bind_color_status.cpp
        src/bind_compare_images.cpp
        src/bind_convex_hull_image.cpp
        src/bind_convex_hull_object.cpp
        src/bind_corner_fast.cpp
        src/bind_corner_moravec.cpp
        src/bind_corner_orientations.cpp
        src/bind_crop.cpp
        src/bind_data_checkerboard.cpp
        src/bind_data_shepp_logan_phantom.cpp
        src/bind_denoise_bilateral.cpp
        src/bind_draw_haar_like_feature.cpp
        src/bind_draw_multiblock_lbp.cpp
        src/bind_draw_polygon.cpp
        src/bind_draw_set_color.cpp
        src/bind_epipolar.cpp
        src/bind_euler_number.cpp
        src/bind_expand_labels.cpp
        src/bind_feature_descriptors.cpp
        src/bind_felzenszwalb.cpp
        src/bind_find_contours.cpp
        src/bind_finite_radon.cpp
        src/bind_fisher_vector.cpp
        src/bind_flood_fill.cpp
        src/bind_footprint_shapes.cpp
        src/bind_geometric_models.cpp
        src/bind_graph_paths.cpp
        src/bind_graph_rag.cpp
        src/bind_gray_texture.cpp
        src/bind_h_extrema.cpp
        src/bind_haar_like_features.cpp
        src/bind_hough_circle.cpp
        src/bind_hough_circle_peaks.cpp
        src/bind_hough_ellipse.cpp
        src/bind_hough_line.cpp
        src/bind_hough_line_peaks.cpp
        src/bind_isotropic_morphology.cpp
        src/bind_join_segmentations.cpp
        src/bind_label_pair_metrics.cpp
        src/bind_level_set.cpp
        src/bind_line_model_nd.cpp
        src/bind_marching_cubes.cpp
        src/bind_mark_boundaries.cpp
        src/bind_match_descriptors.cpp
        src/bind_medial_axis.cpp
        src/bind_mesh_surface_area.cpp
        src/bind_moments.cpp
        src/bind_moments_derived.cpp
        src/bind_morphological_snakes.cpp
        src/bind_orb.cpp
        src/bind_order_angles_golden_ratio.cpp
        src/bind_peak_local_max.cpp
        src/bind_perimeter.cpp
        src/bind_perimeter_crofton.cpp
        src/bind_phase_cross_correlation.cpp
        src/bind_piecewise_affine.cpp
        src/bind_polygon.cpp
        src/bind_polygon_perimeter.cpp
        src/bind_polynomial.cpp
        src/bind_probabilistic_hough_line.cpp
        src/bind_profile_line.cpp
        src/bind_quickshift.cpp
        src/bind_random_walker.cpp
        src/bind_rectangle_perimeter.cpp
        src/bind_regionprops_state.cpp
        src/bind_regionprops_table.cpp
        src/bind_registration_flows.cpp
        src/bind_remove_objects_by_distance.cpp
        src/bind_resize_local_mean.cpp
        src/bind_restoration_denoise.cpp
        src/bind_restoration_extra.cpp
        src/bind_rolling_ball.cpp
        src/bind_rolling_ball_kernels.cpp
        src/bind_shannon_entropy.cpp
        src/bind_sift.cpp
        src/bind_skeletonize.cpp
        src/bind_slic.cpp
        src/bind_structural_similarity.cpp
        src/bind_thin.cpp
        src/bind_thin_plate_spline.cpp
        src/bind_tomography.cpp
        src/bind_uniform_filter.cpp
        src/bind_warp.cpp
        src/bind_watershed.cpp
    )

    set(SLIMCV_PYTHON_FP_STRICT_SOURCES
        src/bind_draw_ellipse_perimeter.cpp
        src/bind_draw_ellipsoid.cpp
        src/bind_fft.cpp
        src/bind_normalized_mutual_information.cpp
        src/bind_pipeline.cpp
        src/bind_window.cpp
    )

    set(SLIMCV_PYTHON_HOT_SOURCES
        src/bind_draw_multiblock_lbp.cpp
        src/bind_graph_paths.cpp
        src/bind_graph_rag.cpp
        src/bind_li.cpp
        src/bindings.cpp
    )

    if(MSVC)
        target_compile_options(_core PRIVATE /bigobj /Zc:inline /Gy /Gw $<$<NOT:$<CONFIG:Debug>>:/O1>)
        target_link_options(_core PRIVATE "$<$<NOT:$<CONFIG:Debug>>:/OPT:REF;/OPT:ICF>")
        set_property(SOURCE
            ${SLIMCV_PYTHON_FP_STRICT_ROUNDING_SOURCES}
            ${SLIMCV_PYTHON_FP_STRICT_SOURCES}
            APPEND PROPERTY COMPILE_OPTIONS /fp:strict)
        set_property(SOURCE ${SLIMCV_PYTHON_HOT_SOURCES}
            APPEND PROPERTY COMPILE_OPTIONS "$<$<NOT:$<CONFIG:Debug>>:/O2;/Ot>")
    else()
        set_target_properties(_core PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
        target_compile_options(_core PRIVATE
            $<$<NOT:$<CONFIG:Debug>>:-Os>
            -ffp-contract=off -fno-fast-math
            -ffunction-sections -fdata-sections)
        set_property(SOURCE ${SLIMCV_PYTHON_FP_STRICT_ROUNDING_SOURCES}
            APPEND PROPERTY COMPILE_OPTIONS -frounding-math)
        set_property(SOURCE ${SLIMCV_PYTHON_HOT_SOURCES}
            APPEND PROPERTY COMPILE_OPTIONS $<$<NOT:$<CONFIG:Debug>>:-O2>)
        # The aligned copy accesses float64 storage through uint64_t pointers.
        set_property(SOURCE src/bind_draw_multiblock_lbp.cpp
            APPEND PROPERTY COMPILE_OPTIONS -fno-strict-aliasing)
        set_property(SOURCE src/bind_order_angles_golden_ratio.cpp
            APPEND PROPERTY COMPILE_OPTIONS -fno-builtin-pow)
        if(NOT APPLE)
            target_link_options(_core PRIVATE -Wl,--gc-sections)
        endif()
    endif()

    if(SLIMCV_HAS_AVX2)
        # The bridges call out-of-line SIMD only after the runtime CPU guard.
        set_property(SOURCE src/bind_api_filters.cpp src/bind_rank.cpp src/bind_graph_rag.cpp
            APPEND PROPERTY COMPILE_DEFINITIONS SLIMCV_AVX2=1)
    endif()
endif()
