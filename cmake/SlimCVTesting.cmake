# Native C++ test executables and CTest registrations.

function(slimcv_add_native_test)
    set(options UNDEBUG INCLUDE_SRC WITH_SCALAR_PAIR WITH_AVX2_DEF)
    set(one_value_args NAME TARGET TEST_NAME FP_MODE LINK_SLIMCV SCALAR_SUFFIX)
    set(multi_value_args SOURCES ARGS SCALAR_ARGS DEFINITIONS)
    cmake_parse_arguments(ARG "${options}" "${one_value_args}" "${multi_value_args}" ${ARGN})

    if(NOT DEFINED ARG_TARGET)
        set(ARG_TARGET "test_${ARG_NAME}")
    endif()
    if(NOT DEFINED ARG_TEST_NAME)
        set(ARG_TEST_NAME "${ARG_NAME}")
    endif()
    if(NOT DEFINED ARG_SOURCES)
        set(ARG_SOURCES "tests/${ARG_TARGET}.cpp")
    endif()
    if(NOT DEFINED ARG_LINK_SLIMCV)
        set(ARG_LINK_SLIMCV ON)
    endif()
    if(NOT DEFINED ARG_FP_MODE)
        set(ARG_FP_MODE NONE)
    endif()
    if(NOT DEFINED ARG_SCALAR_SUFFIX)
        set(ARG_SCALAR_SUFFIX "_scalar")
    endif()

    add_executable(${ARG_TARGET} ${ARG_SOURCES})
    if(ARG_LINK_SLIMCV)
        target_link_libraries(${ARG_TARGET} PRIVATE slimcv)
    else()
        target_compile_features(${ARG_TARGET} PRIVATE cxx_std_20)
    endif()
    if(ARG_INCLUDE_SRC)
        target_include_directories(${ARG_TARGET} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    endif()
    if(ARG_DEFINITIONS)
        target_compile_definitions(${ARG_TARGET} PRIVATE ${ARG_DEFINITIONS})
    endif()
    if(ARG_WITH_AVX2_DEF AND SLIMCV_HAS_AVX2)
        target_compile_definitions(${ARG_TARGET} PRIVATE SLIMCV_AVX2=1)
    endif()
    if(ARG_UNDEBUG)
        if(MSVC)
            target_compile_options(${ARG_TARGET} PRIVATE /UNDEBUG)
        else()
            target_compile_options(${ARG_TARGET} PRIVATE -UNDEBUG)
        endif()
    endif()
    if(ARG_FP_MODE STREQUAL "STRICT")
        if(MSVC)
            target_compile_options(${ARG_TARGET} PRIVATE /fp:strict)
        else()
            target_compile_options(${ARG_TARGET} PRIVATE -ffp-contract=off -fno-fast-math)
        endif()
    elseif(ARG_FP_MODE STREQUAL "STRICT_ROUNDING")
        if(MSVC)
            target_compile_options(${ARG_TARGET} PRIVATE /fp:strict)
        else()
            target_compile_options(${ARG_TARGET} PRIVATE -ffp-contract=off -fno-fast-math -frounding-math)
        endif()
    elseif(NOT ARG_FP_MODE STREQUAL "NONE")
        message(FATAL_ERROR "Unsupported FP_MODE '${ARG_FP_MODE}' for ${ARG_TARGET}")
    endif()

    add_test(NAME ${ARG_TEST_NAME} COMMAND ${ARG_TARGET} ${ARG_ARGS})
    if(ARG_WITH_SCALAR_PAIR)
        add_test(NAME ${ARG_TEST_NAME}${ARG_SCALAR_SUFFIX}
            COMMAND ${CMAKE_COMMAND} -E env SLIMCV_DISABLE_SIMD=1 $<TARGET_FILE:${ARG_TARGET}> ${ARG_SCALAR_ARGS})
    endif()
endfunction()

foreach(_label_pair_unit IN ITEMS
        label_pair_metrics
        label_pair_rand
        label_pair_preweighted
        find_boundaries
        variation_of_information)
    slimcv_add_native_test(NAME ${_label_pair_unit}_native UNDEBUG FP_MODE STRICT_ROUNDING)
endforeach()

if(SLIMCV_OPENMP)
    slimcv_add_native_test(
        NAME regionprops_scalar_native
        UNDEBUG
        FP_MODE STRICT_ROUNDING
        ARGS "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/regionprops_scalar_native.bin"
    )
    slimcv_add_native_test(
        TARGET test_draw_ellipse_perimeter_native
        TEST_NAME draw_ellipse_perimeter_point_order
        SOURCES tests/cpp/test_draw_ellipse_perimeter.cpp
        UNDEBUG
        ARGS --point-order-only
    )
endif()

slimcv_add_native_test(
    NAME draw_polygon_native
    UNDEBUG
    FP_MODE STRICT_ROUNDING
    WITH_SCALAR_PAIR
    SCALAR_SUFFIX _disabled
)

include("${CMAKE_CURRENT_SOURCE_DIR}/tests/cmake_consumer/bezier_curve_fixture.cmake")
slimcv_add_native_test(
    NAME bezier_curve_native
    UNDEBUG
    FP_MODE STRICT_ROUNDING
    WITH_SCALAR_PAIR
    SCALAR_SUFFIX _disabled
    ARGS "${SLIMCV_BEZIER_FIXTURE}"
    SCALAR_ARGS "${SLIMCV_BEZIER_FIXTURE}"
)

slimcv_add_native_test(
    NAME draw_set_color_native
    UNDEBUG
    FP_MODE STRICT_ROUNDING
    WITH_SCALAR_PAIR
    SCALAR_SUFFIX _disabled
)

foreach(_strict_unit IN ITEMS
        regionprops_state_native
        regionprops_coords_scaled_native
        h_extrema_native
        h_extrema_floating_native)
    slimcv_add_native_test(NAME ${_strict_unit} UNDEBUG FP_MODE STRICT_ROUNDING)
endforeach()

set(_line_aa_defs)
if(NOT SLIMCV_OPENMP)
    set(_line_aa_defs SLIMCV_LINE_AA_PORTABLE=1)
endif()
slimcv_add_native_test(NAME line_aa_native UNDEBUG FP_MODE STRICT_ROUNDING DEFINITIONS ${_line_aa_defs})

set(_coloc_defs)
if(NOT SLIMCV_OPENMP)
    set(_coloc_defs SLIMCV_COLOC_PORTABLE=1)
endif()
slimcv_add_native_test(NAME colocalization_native UNDEBUG FP_MODE STRICT_ROUNDING DEFINITIONS ${_coloc_defs})

set(_footprint_shapes_defs)
if(NOT SLIMCV_OPENMP)
    set(_footprint_shapes_defs SLIMCV_FOOTPRINT_SHAPES_PORTABLE=1)
endif()
slimcv_add_native_test(NAME footprint_shapes_native UNDEBUG FP_MODE STRICT_ROUNDING DEFINITIONS ${_footprint_shapes_defs})

foreach(_undebug_unit IN ITEMS
        circle_perimeter_native
        normalized_mutual_information_native
        li_u16_native)
    slimcv_add_native_test(NAME ${_undebug_unit} UNDEBUG)
endforeach()

slimcv_add_native_test(NAME draw_coordinates_native INCLUDE_SRC UNDEBUG FP_MODE STRICT_ROUNDING)
slimcv_add_native_test(NAME moments_hu_native INCLUDE_SRC UNDEBUG FP_MODE STRICT_ROUNDING)
slimcv_add_native_test(NAME distance_transform_native INCLUDE_SRC UNDEBUG FP_MODE STRICT_ROUNDING)

# Scalar-pair tests emitting normal/scalar binary outputs.
foreach(_pair_spec IN ITEMS
        "approximate_polygon_native|approximate-polygon-native"
        "subdivide_polygon_native|subdivide-polygon-native"
        "rolling_ball_kernels_native|rolling-ball-kernels-native"
        "regular_seeds_native|regular-seeds-native"
        "label_points_native|label-points-native"
        "map_array_native|map-array-native"
        "level_set_native|level-set-native"
        "compare_images_native|compare-images-native"
        "uniform_filter_native|uniform-filter-native"
        "profile_line_native|profile_line-native"
        "polygon_native|polygon-native"
        "mesh_surface_area_native|mesh_surface_area-native"
        "euler_number_native|euler_number-native"
        "perimeter_native|perimeter-native"
        "perimeter_crofton_native|perimeter-crofton-native"
        "block_reduce_native|block-reduce-native"
        "shannon_entropy_native|shannon-entropy-native"
        "moments_coords_native|moments-coords-native"
        "color_status_native|color-status")
    string(REPLACE "|" ";" _pair_parts "${_pair_spec}")
    list(GET _pair_parts 0 _pair_name)
    list(GET _pair_parts 1 _pair_stem)
    slimcv_add_native_test(
        NAME ${_pair_name}
        INCLUDE_SRC
        UNDEBUG
        FP_MODE STRICT_ROUNDING
        WITH_SCALAR_PAIR
        ARGS "${CMAKE_CURRENT_BINARY_DIR}/${_pair_stem}-normal.bin"
        SCALAR_ARGS "${CMAKE_CURRENT_BINARY_DIR}/${_pair_stem}-scalar.bin"
    )
endforeach()

slimcv_add_native_test(
    NAME montage_native
    INCLUDE_SRC
    UNDEBUG
    FP_MODE STRICT
    WITH_SCALAR_PAIR
    ARGS "${CMAKE_CURRENT_BINARY_DIR}/montage-native-normal.bin"
    SCALAR_ARGS "${CMAKE_CURRENT_BINARY_DIR}/montage-native-scalar.bin"
)

slimcv_add_native_test(
    NAME unique_rows_native
    INCLUDE_SRC
    UNDEBUG
    FP_MODE STRICT_ROUNDING
    WITH_SCALAR_PAIR
    WITH_AVX2_DEF
    ARGS "${CMAKE_CURRENT_BINARY_DIR}/unique-rows-native-normal.bin"
    SCALAR_ARGS "${CMAKE_CURRENT_BINARY_DIR}/unique-rows-native-scalar.bin"
)

slimcv_add_native_test(
    NAME profile_coordinates_native
    INCLUDE_SRC
    UNDEBUG
    FP_MODE STRICT_ROUNDING
    WITH_SCALAR_PAIR
    ARGS "${CMAKE_CURRENT_BINARY_DIR}/profile-coordinates-normal.bin" "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/profile_coordinates_golden.bin"
    SCALAR_ARGS "${CMAKE_CURRENT_BINARY_DIR}/profile-coordinates-scalar.bin" "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/profile_coordinates_golden.bin"
)

slimcv_add_native_test(NAME moments_normalized_native INCLUDE_SRC UNDEBUG FP_MODE STRICT_ROUNDING WITH_SCALAR_PAIR)
slimcv_add_native_test(NAME moments_native INCLUDE_SRC UNDEBUG FP_MODE STRICT_ROUNDING WITH_SCALAR_PAIR)
slimcv_add_native_test(NAME window_native INCLUDE_SRC UNDEBUG FP_MODE STRICT WITH_SCALAR_PAIR)
slimcv_add_native_test(NAME fft_native INCLUDE_SRC UNDEBUG FP_MODE STRICT WITH_SCALAR_PAIR)
slimcv_add_native_test(NAME gradient_nd_native UNDEBUG FP_MODE STRICT WITH_SCALAR_PAIR)
slimcv_add_native_test(NAME image_nd_native UNDEBUG FP_MODE STRICT WITH_SCALAR_PAIR)
slimcv_add_native_test(NAME rank_nd_native UNDEBUG FP_MODE STRICT WITH_SCALAR_PAIR)
slimcv_add_native_test(NAME pipeline_native UNDEBUG FP_MODE STRICT WITH_SCALAR_PAIR)
slimcv_add_native_test(NAME pipeline_image_native UNDEBUG FP_MODE STRICT WITH_SCALAR_PAIR)
slimcv_add_native_test(NAME pipeline_nd_native UNDEBUG FP_MODE STRICT WITH_SCALAR_PAIR)
slimcv_add_native_test(NAME pipeline_ir_native UNDEBUG FP_MODE STRICT)
slimcv_add_native_test(NAME pipeline_compiler_native UNDEBUG FP_MODE STRICT WITH_SCALAR_PAIR)
slimcv_add_native_test(NAME pipeline_tiles_native UNDEBUG FP_MODE STRICT WITH_SCALAR_PAIR)
slimcv_add_native_test(NAME pipeline_vector_native UNDEBUG FP_MODE STRICT WITH_SCALAR_PAIR WITH_AVX2_DEF SCALAR_ARGS scalar)
slimcv_add_native_test(NAME pipeline_cost_native UNDEBUG FP_MODE STRICT WITH_SCALAR_PAIR)
slimcv_add_native_test(NAME pipeline_tuning_native UNDEBUG FP_MODE STRICT)
slimcv_add_native_test(NAME pipeline_gpu_native UNDEBUG FP_MODE STRICT)
if(SLIMCV_CUDA)
    target_link_libraries(test_pipeline_gpu_native PRIVATE CUDA::cuda_driver)
endif()
slimcv_add_native_test(NAME pipeline_dag_ext_native UNDEBUG FP_MODE STRICT)
slimcv_add_native_test(NAME gpu_backends_native UNDEBUG FP_MODE STRICT)
slimcv_add_native_test(NAME gpu_dispatch_native UNDEBUG FP_MODE STRICT)
slimcv_add_native_test(NAME gpu_hooks_native UNDEBUG FP_MODE STRICT)
slimcv_add_native_test(NAME vulkan_hooks_native UNDEBUG FP_MODE STRICT)
slimcv_add_native_test(NAME gpu_heavy_kernels_native UNDEBUG FP_MODE STRICT)
slimcv_add_native_test(NAME pipeline_resources_native UNDEBUG FP_MODE STRICT_ROUNDING)
slimcv_add_native_test(NAME pipeline_batch_native UNDEBUG FP_MODE STRICT_ROUNDING WITH_SCALAR_PAIR)
slimcv_add_native_test(NAME worker_scope_native UNDEBUG)

add_executable(benchmark_pipeline_portable EXCLUDE_FROM_ALL benchmarks/portable.cpp)
target_link_libraries(benchmark_pipeline_portable PRIVATE slimcv)

add_custom_target(pipeline_checks)
add_dependencies(pipeline_checks
    test_gradient_nd_native test_image_nd_native test_pipeline_nd_native test_rank_nd_native
    test_pipeline_native test_pipeline_image_native test_pipeline_ir_native
    test_pipeline_compiler_native test_pipeline_tiles_native test_pipeline_vector_native
    test_pipeline_cost_native test_pipeline_tuning_native test_pipeline_gpu_native
    test_pipeline_dag_ext_native test_pipeline_resources_native test_pipeline_batch_native
    test_worker_scope_native)

if(CMAKE_SIZEOF_VOID_P EQUAL 8 AND CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|amd64|x86_64"
   AND (MSVC OR CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang"))
    slimcv_add_native_test(
        NAME fft_angle_native
        LINK_SLIMCV OFF
        INCLUDE_SRC
        UNDEBUG
        FP_MODE STRICT_ROUNDING
        ARGS "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/fft-angle-nearest.txt"
    )
    if(slimcv_clang_builtins)
        target_link_libraries(test_fft_angle_native PRIVATE "${slimcv_clang_builtins}")
    endif()
endif()

include("${CMAKE_CURRENT_SOURCE_DIR}/tests/cmake_consumer/reconstruction_source_oracle.cmake")
slimcv_add_native_test(NAME reconstruction_native UNDEBUG ARGS "${SLIMCV_RECONSTRUCTION_SOURCE_ORACLE}")

include("${CMAKE_CURRENT_SOURCE_DIR}/tests/cmake_consumer/max_tree_source_oracle.cmake")
slimcv_add_native_test(NAME max_tree_native UNDEBUG ARGS "${SLIMCV_MAX_TREE_SOURCE_ORACLE}")

slimcv_add_native_test(NAME max_tree_stages_native INCLUDE_SRC UNDEBUG)
slimcv_add_native_test(NAME pixel_ops_native UNDEBUG FP_MODE STRICT)
slimcv_add_native_test(NAME rank_decisions_native UNDEBUG WITH_AVX2_DEF)
slimcv_add_native_test(NAME metrics_native UNDEBUG WITH_AVX2_DEF)
slimcv_add_native_test(NAME stereo_native UNDEBUG WITH_AVX2_DEF)
slimcv_add_native_test(NAME optical_flow_fast_native UNDEBUG WITH_AVX2_DEF)
slimcv_add_native_test(NAME tracking_native UNDEBUG WITH_AVX2_DEF)
slimcv_add_native_test(NAME features_modern_native UNDEBUG WITH_AVX2_DEF)
slimcv_add_native_test(NAME wavelets_native UNDEBUG WITH_AVX2_DEF)
slimcv_add_native_test(TARGET test_graph_algebra_proof TEST_NAME graph_algebra_proof_native UNDEBUG)

slimcv_add_native_test(NAME pde_deconv_native UNDEBUG)

foreach(_plain_unit IN ITEMS
        tv_bregman_native
        tv_chambolle_native
        tv_reductions_native
        tv_denoise_native
        tv_denoise_cursor_native
        rank_statistics_native
        rank_percentile_native
        rank_bilateral_native
        consumer_layout_native
        rank_alias_native
        rank_intensity_native
        rank_distribution_native
        rank_native
        component_consumers_native
        matrix_transform_native
        projective_native
        components_native
        footprint_dense_native
        resize_half_native
        resize_range_native
        resize_clip_native
        gaussian_raw_native
        resample_typed_native
        resample_native
        spline_native
        native
        label_rank
        gabor_native
        symmetric_eigen_native
        structure_tensor_native
        corner_response_native
        kitchen_native
        hessian_native
        shape_index_native
        hessian_det_native
        sato_native
        frangi_native
        meijering_native
        windowed_resample_native
        image_layout_stats_native
        fft_convolve_native
        linalg_lie_native
        remap_native
        spatial_index_native
        usac_native
        fast_filters_native
        sparse_linalg_native
        optimize_native
        maxflow_eikonal_native
        calib3d_native
        detectors_fiducials_native
        enhance_reg_native
        grabcut_hierarchies_native
        contours_snic_native
        vision3d_native
        ba_stitch_native
        registration_nonrigid_native
        vision3d_mesh_native
        diff_track_native
        geom_morph_native
        bm3d_sr_native
        topo_affine_native
        color_isp_native
        tomo_rad_native
        calib3d_slam_native
        vision3d_recon_native
        codecs_png_jpeg_native
        codecs_tiff_hdr_native
        mot_video_native
        geom2d_ops_native
        document_dewarp_native
        simd_portable_native
        calib3d_sfm_native
        vision3d_reg_native
        vision3d_mesh_ops_native
        vision3d_gsplat_native
        comp_photo_native
        warp_vectorize_native
        detectors_c6_native)
    slimcv_add_native_test(NAME ${_plain_unit} UNDEBUG)
endforeach()

slimcv_add_native_test(NAME c_abi_native SOURCES tests/test_c_abi_native.c UNDEBUG)
set_target_properties(test_c_abi_native PROPERTIES
    C_STANDARD 99
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS OFF)
