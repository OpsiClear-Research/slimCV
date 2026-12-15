cmake_minimum_required(VERSION 3.20)
project(slimcv_consumer LANGUAGES C CXX)
set(SLIMCV_FIND_VERSION "0.1" CACHE STRING "Requested package version")
find_package(slimcv ${SLIMCV_FIND_VERSION} CONFIG REQUIRED)

if(NOT SLIMCV_EXPECT_PREFIX)
    message(FATAL_ERROR "SLIMCV_EXPECT_PREFIX must be set to verify SDK relocation")
endif()
cmake_path(ABSOLUTE_PATH SLIMCV_EXPECT_PREFIX NORMALIZE OUTPUT_VARIABLE _prefix)
cmake_path(IS_PREFIX _prefix "${slimcv_DIR}" NORMALIZE _expected_config)
if(NOT _expected_config)
    message(FATAL_ERROR "Package config escaped the relocated prefix: ${slimcv_DIR}")
endif()

string(TOUPPER "${CMAKE_BUILD_TYPE}" _config)
if(NOT _config)
    set(_config RELEASE)
endif()
get_target_property(_imported_configs slimcv::slimcv IMPORTED_CONFIGURATIONS)
if(_imported_configs AND NOT "${_config}" IN_LIST _imported_configs)
    list(GET _imported_configs 0 _config)
endif()
get_target_property(_library slimcv::slimcv IMPORTED_LOCATION_${_config})
cmake_path(IS_PREFIX _prefix "${_library}" NORMALIZE _expected_library)
if(NOT _expected_library)
    message(FATAL_ERROR "Library escaped the relocated prefix: ${_library}")
endif()

get_target_property(_includes slimcv::slimcv INTERFACE_INCLUDE_DIRECTORIES)
foreach(_include IN LISTS _includes)
    cmake_path(IS_PREFIX _prefix "${_include}" NORMALIZE _expected_include)
    if(NOT _expected_include)
        message(FATAL_ERROR "Header path escaped the relocated prefix: ${_include}")
    endif()
    if(NOT EXISTS "${_include}")
        message(FATAL_ERROR "Header path does not exist: ${_include}")
    endif()
endforeach()

get_target_property(_links slimcv::slimcv INTERFACE_LINK_LIBRARIES)
if(SLIMCV_EXPECT_OPENMP)
    if(NOT "OpenMP::OpenMP_CXX" IN_LIST _links)
        message(FATAL_ERROR "OpenMP dependency is missing")
    endif()
elseif("OpenMP::OpenMP_CXX" IN_LIST _links)
    message(FATAL_ERROR "Portable package unexpectedly requires OpenMP")
endif()

enable_testing()

function(slimcv_add_consumer_test)
    set(options UNDEBUG)
    set(one_value_args NAME TARGET TEST_NAME FP_MODE)
    set(multi_value_args SOURCES ARGS LIBS INCLUDES DEFINITIONS DEPENDS)
    cmake_parse_arguments(PARSE_ARGV 0 ARG "${options}" "${one_value_args}" "${multi_value_args}")

    if(ARG_UNPARSED_ARGUMENTS)
        message(FATAL_ERROR "slimcv_add_consumer_test: unexpected arguments: ${ARG_UNPARSED_ARGUMENTS}")
    endif()

    if(ARG_TARGET)
        set(_target "${ARG_TARGET}")
    elseif(ARG_NAME)
        set(_target "${ARG_NAME}_consumer")
    else()
        message(FATAL_ERROR "slimcv_add_consumer_test requires NAME or TARGET")
    endif()

    if(ARG_TEST_NAME)
        set(_test_name "${ARG_TEST_NAME}")
    else()
        set(_test_name "installed_${_target}")
    endif()

    if(ARG_SOURCES)
        set(_sources ${ARG_SOURCES})
    else()
        set(_sources "${_target}.cpp")
    endif()

    if(ARG_FP_MODE)
        set(_fp_mode "${ARG_FP_MODE}")
    else()
        set(_fp_mode "NONE")
    endif()

    add_executable(${_target} ${_sources})
    target_link_libraries(${_target} PRIVATE slimcv::slimcv ${ARG_LIBS})

    if(ARG_INCLUDES)
        target_include_directories(${_target} PRIVATE ${ARG_INCLUDES})
    endif()
    if(ARG_DEFINITIONS)
        target_compile_definitions(${_target} PRIVATE ${ARG_DEFINITIONS})
    endif()
    if(ARG_DEPENDS)
        add_dependencies(${_target} ${ARG_DEPENDS})
    endif()

    set(_opts)
    if(ARG_UNDEBUG)
        if(MSVC)
            list(APPEND _opts /UNDEBUG)
        else()
            list(APPEND _opts -UNDEBUG)
        endif()
    endif()
    if(_fp_mode STREQUAL "STRICT")
        if(MSVC)
            list(APPEND _opts /fp:strict)
        else()
            list(APPEND _opts -ffp-contract=off -fno-fast-math)
        endif()
    elseif(_fp_mode STREQUAL "STRICT_ROUNDING")
        if(MSVC)
            list(APPEND _opts /fp:strict)
        else()
            list(APPEND _opts -ffp-contract=off -fno-fast-math -frounding-math)
        endif()
    elseif(NOT _fp_mode STREQUAL "NONE")
        message(FATAL_ERROR "slimcv_add_consumer_test: unsupported FP_MODE '${_fp_mode}' for ${_target}")
    endif()
    if(_opts)
        target_compile_options(${_target} PRIVATE ${_opts})
    endif()

    add_test(NAME ${_test_name} COMMAND ${_target} ${ARG_ARGS})
endfunction()

# Current ellipsoid client uses the exact retained source-word fixture.
include("${CMAKE_CURRENT_SOURCE_DIR}/ellipsoid_source_oracle.cmake")
slimcv_add_consumer_test(
    NAME draw_ellipsoid
    FP_MODE STRICT
    UNDEBUG
    ARGS "${SLIMCV_ELLIPSOID_SOURCE_ORACLE}" auto
)

# Minimal consumer and spectral/corner native consumers.
slimcv_add_consumer_test(TARGET consumer SOURCES main.cpp UNDEBUG)
slimcv_add_consumer_test(NAME gpu_dispatch UNDEBUG)
foreach(_backend IN ITEMS CUDA VULKAN)
    if(DEFINED SLIMCV_EXPECT_${_backend})
        target_compile_definitions(gpu_dispatch_consumer PRIVATE
            SLIMCV_EXPECT_${_backend}=$<BOOL:${SLIMCV_EXPECT_${_backend}}>)
    endif()
endforeach()
foreach(_pipeline IN ITEMS
    gradient_nd image_nd rank_nd
    pipeline pipeline_image pipeline_nd pipeline_ir pipeline_compiler pipeline_tiles
    pipeline_vector pipeline_cost pipeline_tuning pipeline_gpu worker_scope
)
    slimcv_add_consumer_test(NAME ${_pipeline} SOURCES ../test_${_pipeline}_native.cpp UNDEBUG FP_MODE STRICT)
endforeach()
if(TARGET CUDA::cuda_driver)
    # This client also exercises the CUDA driver API directly.
    target_link_libraries(pipeline_gpu_consumer PRIVATE CUDA::cuda_driver)
endif()
slimcv_add_consumer_test(
    NAME pipeline_resources
    SOURCES ../test_pipeline_resources_native.cpp
    UNDEBUG FP_MODE STRICT_ROUNDING
)
slimcv_add_consumer_test(
    NAME pipeline_batch
    SOURCES ../test_pipeline_batch_native.cpp
    UNDEBUG FP_MODE STRICT_ROUNDING
)
foreach(_spectral IN ITEMS
    gabor symmetric_eigen structure_tensor corner_response kitchen
    hessian shape_index hessian_det sato meijering frangi
)
    slimcv_add_consumer_test(NAME ${_spectral} SOURCES ../test_${_spectral}_native.cpp UNDEBUG)
endforeach()

# Exercise the installed public headers and static library for the newer core
# families as an independent client, without Python or source-tree include paths.
foreach(_family IN ITEMS
    components component_consumers consumer_layout metrics footprint_dense
    rank rank_distribution rank_intensity rank_alias rank_statistics
    rank_percentile rank_bilateral rank_decisions projective tv_chambolle
    tv_reductions tv_denoise tv_bregman max_tree matrix_transform reconstruction
)
    set(_family_test_args)
    if(_family STREQUAL "max_tree")
        include("${CMAKE_CURRENT_SOURCE_DIR}/max_tree_source_oracle.cmake")
        list(APPEND _family_test_args "${SLIMCV_MAX_TREE_SOURCE_ORACLE}")
    elseif(_family STREQUAL "reconstruction")
        include("${CMAKE_CURRENT_SOURCE_DIR}/reconstruction_source_oracle.cmake")
        list(APPEND _family_test_args "${SLIMCV_RECONSTRUCTION_SOURCE_ORACLE}")
    endif()
    slimcv_add_consumer_test(
        NAME ${_family}
        SOURCES ../test_${_family}_native.cpp
        UNDEBUG
        ARGS ${_family_test_args}
    )
endforeach()

# The frozen NMI SDK assertions must remain active in Release builds.
slimcv_add_consumer_test(
    NAME normalized_mutual_information
    SOURCES ../test_normalized_mutual_information_native.cpp
    UNDEBUG
)

# H203 uses both unchanged source-derived integer masks and exact real controls.
include("${CMAKE_CURRENT_SOURCE_DIR}/h_extrema_source_oracle.cmake")
slimcv_add_consumer_test(
    NAME h_extrema
    FP_MODE STRICT_ROUNDING
    UNDEBUG
    ARGS "${SLIMCV_H_EXTREMA_SOURCE_ORACLE}"
)

# Current qualification adds seven installed staged-ABI clients; historical jobs
# still select their closed23 targets explicitly.
foreach(_current IN ITEMS colocalization footprint_shapes recent_primitives circle_perimeter line_nd)
    slimcv_add_consumer_test(NAME ${_current} FP_MODE STRICT_ROUNDING UNDEBUG)
endforeach()
include("${CMAKE_CURRENT_SOURCE_DIR}/bezier_curve_fixture.cmake")
slimcv_add_consumer_test(
    NAME draw_coordinates
    SOURCES draw_coordinates_consumer.cpp bezier_curve_consumer.cpp draw_set_color_consumer.cpp
    FP_MODE STRICT_ROUNDING
    UNDEBUG
    DEFINITIONS
        SLIMCV_DRAW_CONSUMER_EMBEDDED
        SLIMCV_BEZIER_FIXTURE_PATH="${SLIMCV_BEZIER_FIXTURE}"
)

# Exact23 unique original ellipse-perimeter rows; existing exported library only.
include("${CMAKE_CURRENT_SOURCE_DIR}/ellipse_perimeter_fixtures.cmake")
slimcv_add_consumer_test(
    NAME draw_ellipse_perimeter
    FP_MODE STRICT
    UNDEBUG
    ARGS "${SLIMCV_ELLIPSE_PERIMETER_FIXTURES}" auto
)

# Exact counts, finite adapted-Rand stages and preweighted contingency share one family.
slimcv_add_consumer_test(NAME label_pair_metrics FP_MODE STRICT_ROUNDING UNDEBUG)

set(_slimcv_is_linux_x64 FALSE)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    set(_slimcv_is_linux_x64 TRUE)
endif()
set(_slimcv_is_linux_x64_gnu_clang FALSE)
if(_slimcv_is_linux_x64 AND CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang)$")
    set(_slimcv_is_linux_x64_gnu_clang TRUE)
endif()

if(_slimcv_is_linux_x64)
    if(SLIMCV_FENV_HELPER AND EXISTS "${SLIMCV_FENV_HELPER}")
        set(_slimcv_fenv_lib "${SLIMCV_FENV_HELPER}")
        set(_slimcv_fenv_path "${SLIMCV_FENV_HELPER}")
    else()
        add_library(slimcv_fenv_helper SHARED util_views_fenv_restore.c)
        set_target_properties(slimcv_fenv_helper PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON)
        target_compile_options(slimcv_fenv_helper PRIVATE -O2 -fno-fast-math -fvisibility=hidden -Wall -Wextra -Werror)
        set(_slimcv_fenv_lib slimcv_fenv_helper)
        set(_slimcv_fenv_path "$<TARGET_FILE:slimcv_fenv_helper>")
    endif()
endif()

# Complete named operations; golden source transports are installed-client inputs.
set(_mark_boundaries_libs)
if(_slimcv_is_linux_x64_gnu_clang)
    list(APPEND _mark_boundaries_libs "${_slimcv_fenv_lib}")
endif()
slimcv_add_consumer_test(
    NAME mark_boundaries
    FP_MODE STRICT_ROUNDING
    UNDEBUG
    LIBS ${_mark_boundaries_libs}
)
slimcv_add_consumer_test(
    NAME draw_multiblock_lbp
    SOURCES draw_multiblock_lbp_enabled_consumer.cpp
    FP_MODE STRICT_ROUNDING
    UNDEBUG
)

# Complete finite Radon pair, admitted saved words and exceptional policy clients.
slimcv_add_consumer_test(NAME finite_radon FP_MODE STRICT_ROUNDING UNDEBUG)

# Complete owning VI operation with current-count dense/fallback/CSR controls.
set(_vi_libs)
set(_vi_defs)
# VI_SDK_FENV32_BEGIN
if(_slimcv_is_linux_x64_gnu_clang)
    list(APPEND _vi_libs "${_slimcv_fenv_lib}")
    list(APPEND _vi_defs SLIMCV_VI_FENV32=1)
endif()
# VI_SDK_FENV32_END
slimcv_add_consumer_test(
    NAME variation_of_information
    SOURCES variation_of_information_matmul_consumer_v1.cpp
    FP_MODE STRICT_ROUNDING
    UNDEBUG
    INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/.."
    LIBS ${_vi_libs}
    DEFINITIONS ${_vi_defs}
)

# Complete owning/inplace flood and fill, saved79minimum words.
slimcv_add_consumer_test(NAME flood_fill FP_MODE STRICT_ROUNDING UNDEBUG)

# Complete owning rolling-ball operation; unchanged admitted float32/64 words.
slimcv_add_consumer_test(
    NAME rolling_ball
    SOURCES rolling_ball_consumer.cpp rolling_ball_storage_consumer.cpp
    FP_MODE STRICT_ROUNDING
    UNDEBUG
    ARGS
        "${CMAKE_CURRENT_SOURCE_DIR}/../fixtures/rolling_ball_sdk_v1.bin"
        "${CMAKE_CURRENT_SOURCE_DIR}/../fixtures/rolling_ball_sdk_dtypes_v1.bin"
)

slimcv_add_consumer_test(
    NAME structural_similarity
    FP_MODE STRICT_ROUNDING
    UNDEBUG
    ARGS 0x1.88dacc0000000p-2 0x1.88dacb8cd48dbp-2
)

slimcv_add_consumer_test(NAME local_extrema UNDEBUG)

set(_golden_deps)
if(_slimcv_is_linux_x64)
    if(TARGET slimcv_fenv_helper)
        list(APPEND _golden_deps slimcv_fenv_helper)
    endif()
    set(golden_fenv "${_slimcv_fenv_path}")
else()
    set(golden_fenv "WINDOWS_VALUE_SCOPE_NO_LINUX_FENV")
endif()
slimcv_add_consumer_test(
    NAME order_angles_golden_ratio
    FP_MODE STRICT_ROUNDING
    UNDEBUG
    LIBS ${CMAKE_DL_LIBS}
    DEPENDS ${_golden_deps}
    ARGS
        "${CMAKE_CURRENT_SOURCE_DIR}/../fixtures/order_angles_golden_ratio_native_v1/minimum.bin"
        "${CMAKE_CURRENT_SOURCE_DIR}/../fixtures/order_angles_golden_ratio_native_v1/modern.bin"
        "${golden_fenv}"
)

foreach(_strict_only IN ITEMS pearson hausdorff ellipsoid_stats expand_labels)
    slimcv_add_consumer_test(NAME ${_strict_only} FP_MODE STRICT_ROUNDING UNDEBUG)
endforeach()

slimcv_add_consumer_test(NAME haar_like_feature_drawing FP_MODE STRICT_ROUNDING UNDEBUG)
slimcv_add_consumer_test(
    NAME haar_like_features
    SOURCES haar_like_features_consumer.cpp haar_headers_together.cpp
    FP_MODE STRICT_ROUNDING
    UNDEBUG
)

foreach(_middle IN ITEMS
    find_contours random_noise random_shapes
    match_descriptors thin skeletonize
    hough_circle hough_line_peaks convex_hull_image convex_hull_object
    hough_circle_peaks hough_ellipse probabilistic_hough_line medial_axis
    hough_line denoise_bilateral regionprops_table isotropic_morphology corner_moravec
)
    slimcv_add_consumer_test(NAME ${_middle} FP_MODE STRICT_ROUNDING UNDEBUG)
endforeach()

foreach(_final477 IN ITEMS
    active_contour blob_detectors brief canny cascade censure chan_vese
    corner_fast corner_orientations data_checkerboard data_loaders_a data_loaders_b
    data_shepp_logan_phantom epipolar feature_descriptors felzenszwalb fisher_vector
    future_filters geometric_models graph_paths graph_rag gray_texture io_suite
    line_model_nd marching_cubes morphological_snakes orb peak_local_max
    phase_cross_correlation piecewise_affine polygon_perimeter polynomial quickshift
    random_walker rectangle_perimeter registration_flows remove_objects_by_distance
    resize_local_mean restoration_denoise restoration_extra sift slic
    thin_plate_spline tomography warp watershed
)
    slimcv_add_consumer_test(NAME ${_final477} FP_MODE STRICT_ROUNDING UNDEBUG)
endforeach()
