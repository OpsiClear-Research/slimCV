cmake_minimum_required(VERSION 3.20)
project(slimcv_wasm VERSION 0.1.0 LANGUAGES CXX)

if(NOT EMSCRIPTEN)
    message(FATAL_ERROR "wasm/CMakeLists.txt must be configured via emcmake")
endif()

if(DEFINED EMSCRIPTEN_VERSION AND EMSCRIPTEN_VERSION VERSION_LESS "3.1.74")
    message(FATAL_ERROR "Emscripten ${EMSCRIPTEN_VERSION} is too old for -sGROWABLE_ARRAYBUFFERS=1. Use the SDK in wasm/emsdk-version.txt.")
endif()
include(CheckLinkerFlag)
check_linker_flag(CXX "-sALLOW_MEMORY_GROWTH=1;-sGROWABLE_ARRAYBUFFERS=1" SLIMCV_HAS_GROWABLE_ARRAYBUFFERS)
if(NOT SLIMCV_HAS_GROWABLE_ARRAYBUFFERS)
    message(FATAL_ERROR "This Emscripten linker does not support -sGROWABLE_ARRAYBUFFERS=1. Use the SDK in wasm/emsdk-version.txt.")
endif()

set(ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/..")
include("${ROOT_DIR}/cmake/SlimCVSources.cmake")

set(WASM_CORE_SOURCES "")
foreach(rel_src ${SLIMCV_SHARED_CORE_SOURCES})
    list(APPEND WASM_CORE_SOURCES "${ROOT_DIR}/${rel_src}")
endforeach()

set(WASM_COMMON_FLAGS
    -flto=thin
    -pthread
    -msimd128
    -ffp-contract=off
    -fno-fast-math
    -fwasm-exceptions
    -ffunction-sections
    -fdata-sections
    -D_OPENMP=201511
    -Wno-unknown-pragmas
    -include "${CMAKE_CURRENT_SOURCE_DIR}/include/wasm_compat_prefix.h"
)

set(COLD_CORE_SOURCES
    "${ROOT_DIR}/src/cascade.cpp"
    "${ROOT_DIR}/src/io_suite.cpp"
    "${ROOT_DIR}/src/data_loaders_a.cpp"
    "${ROOT_DIR}/src/data_loaders_b.cpp"
    "${ROOT_DIR}/src/data_checkerboard.cpp"
    "${ROOT_DIR}/src/data_shepp_logan_phantom.cpp"
    "${ROOT_DIR}/src/hough_ellipse.cpp"
    "${ROOT_DIR}/src/graph_rag.cpp"
    "${ROOT_DIR}/src/marching_cubes.cpp"
    "${ROOT_DIR}/src/sift.cpp"
    "${ROOT_DIR}/src/orb.cpp"
    "${ROOT_DIR}/src/brief.cpp"
    "${ROOT_DIR}/src/censure.cpp"
    "${ROOT_DIR}/src/haar_like_features.cpp"
    "${ROOT_DIR}/src/draw_haar_like_feature.cpp"
    "${ROOT_DIR}/src/draw_multiblock_lbp.cpp"
    "${ROOT_DIR}/src/epipolar.cpp"
    "${ROOT_DIR}/src/geometric_models.cpp"
    "${ROOT_DIR}/src/line_model_nd.cpp"
    "${ROOT_DIR}/src/thin_plate_spline.cpp"
    "${ROOT_DIR}/src/piecewise_affine.cpp"
    "${ROOT_DIR}/src/active_contour.cpp"
    "${ROOT_DIR}/src/chan_vese.cpp"
    "${ROOT_DIR}/src/morphological_snakes.cpp"
    "${ROOT_DIR}/src/random_walker.cpp"
    "${ROOT_DIR}/src/quickshift.cpp"
    "${ROOT_DIR}/src/fisher_vector.cpp"
    "${ROOT_DIR}/src/regionprops_table.cpp"
)

set(SIZE_OPT_CORE_SOURCES
    "${ROOT_DIR}/src/rank.cpp"
    "${ROOT_DIR}/src/median.cpp"
    "${ROOT_DIR}/src/downscale.cpp"
    "${ROOT_DIR}/src/peak_local_max.cpp"
    "${ROOT_DIR}/src/find_boundaries.cpp"
    "${ROOT_DIR}/src/flood_fill.cpp"
    "${ROOT_DIR}/src/warp.cpp"
    "${ROOT_DIR}/src/local_extrema.cpp"
    "${ROOT_DIR}/src/colocalization.cpp"
    "${ROOT_DIR}/src/remove_objects_by_distance.cpp"
    "${ROOT_DIR}/src/feature_descriptors.cpp"
    "${ROOT_DIR}/src/component_consumers.cpp"
    "${ROOT_DIR}/src/label_color.cpp"
    "${ROOT_DIR}/src/restoration_denoise.cpp"
    "${ROOT_DIR}/src/restoration_extra.cpp"
    "${ROOT_DIR}/src/hough_circle.cpp"
    "${ROOT_DIR}/src/hough_circle_peaks.cpp"
    "${ROOT_DIR}/src/hough_line.cpp"
    "${ROOT_DIR}/src/hough_line_peaks.cpp"
    "${ROOT_DIR}/src/probabilistic_hough_line.cpp"
    "${ROOT_DIR}/src/convex_hull_image.cpp"
    "${ROOT_DIR}/src/convex_hull_object.cpp"
    "${ROOT_DIR}/src/medial_axis.cpp"
    "${ROOT_DIR}/src/thin.cpp"
    "${ROOT_DIR}/src/isotropic_morphology.cpp"
    "${ROOT_DIR}/src/blob_detectors.cpp"
    "${ROOT_DIR}/src/match_descriptors.cpp"
    "${ROOT_DIR}/src/corner_fast.cpp"
    "${ROOT_DIR}/src/corner_orientations.cpp"
    "${ROOT_DIR}/src/corner_moravec.cpp"
    "${ROOT_DIR}/src/gray_texture.cpp"
    "${ROOT_DIR}/src/gabor.cpp"
    "${ROOT_DIR}/src/gabor_filter.cpp"
    "${ROOT_DIR}/src/clahe.cpp"
    "${ROOT_DIR}/src/multiotsu.cpp"
    "${ROOT_DIR}/src/sato.cpp"
    "${ROOT_DIR}/src/frangi.cpp"
    "${ROOT_DIR}/src/meijering.cpp"
    "${ROOT_DIR}/src/hessian.cpp"
    "${ROOT_DIR}/src/hessian_det.cpp"
    "${ROOT_DIR}/src/shape_index.cpp"
    "${ROOT_DIR}/src/tv_bregman.cpp"
    "${ROOT_DIR}/src/tv_denoise.cpp"
    "${ROOT_DIR}/src/max_tree.cpp"
    "${ROOT_DIR}/src/max_tree_stages.cpp"
    "${ROOT_DIR}/src/reconstruction.cpp"
    "${ROOT_DIR}/src/h_extrema.cpp"
    "${ROOT_DIR}/src/expand_labels.cpp"
    "${ROOT_DIR}/src/random_noise.cpp"
    "${ROOT_DIR}/src/random_shapes.cpp"
    "${ROOT_DIR}/src/stain.cpp"
    "${ROOT_DIR}/src/normalized_mutual_information.cpp"
    "${ROOT_DIR}/src/pearson.cpp"
    "${ROOT_DIR}/src/hausdorff.cpp"
    "${ROOT_DIR}/src/ellipsoid_stats.cpp"
    "${ROOT_DIR}/src/find_contours.cpp"
    "${ROOT_DIR}/src/rolling_ball.cpp"
    "${ROOT_DIR}/src/rolling_ball_kernels.cpp"
    "${ROOT_DIR}/src/block_reduce.cpp"
    "${ROOT_DIR}/src/montage.cpp"
    "${ROOT_DIR}/src/mark_boundaries.cpp"
    "${ROOT_DIR}/src/join_segmentations.cpp"
    "${ROOT_DIR}/src/label_pair_metrics.cpp"
    "${ROOT_DIR}/src/variation_of_information.cpp"
    "${ROOT_DIR}/src/shannon_entropy.cpp"
    "${ROOT_DIR}/src/perimeter.cpp"
    "${ROOT_DIR}/src/perimeter_crofton.cpp"
    "${ROOT_DIR}/src/euler_number.cpp"
    "${ROOT_DIR}/src/mesh_surface_area.cpp"
    "${ROOT_DIR}/src/compare_images.cpp"
    "${ROOT_DIR}/src/level_set.cpp"
    "${ROOT_DIR}/src/finite_radon.cpp"
    "${ROOT_DIR}/src/draw_coordinates.cpp"
    "${ROOT_DIR}/src/draw_ellipsoid.cpp"
    "${ROOT_DIR}/src/draw_ellipse_perimeter.cpp"
    "${ROOT_DIR}/src/draw_polygon.cpp"
    "${ROOT_DIR}/src/draw_set_color.cpp"
    "${ROOT_DIR}/src/circle_perimeter.cpp"
    "${ROOT_DIR}/src/circle_perimeter_aa.cpp"
    "${ROOT_DIR}/src/line_aa.cpp"
    "${ROOT_DIR}/src/line_nd.cpp"
    "${ROOT_DIR}/src/bezier_curve.cpp"
    "${ROOT_DIR}/src/polygon.cpp"
    "${ROOT_DIR}/src/polygon_perimeter.cpp"
    "${ROOT_DIR}/src/rectangle_perimeter.cpp"
    "${ROOT_DIR}/src/approximate_polygon.cpp"
    "${ROOT_DIR}/src/subdivide_polygon.cpp"
)

foreach(_src ${WASM_CORE_SOURCES})
    list(FIND COLD_CORE_SOURCES "${_src}" _cold_idx)
    if(_cold_idx GREATER_EQUAL 0)
        set_source_files_properties("${_src}" PROPERTIES COMPILE_OPTIONS "-Oz")
    else()
        list(FIND SIZE_OPT_CORE_SOURCES "${_src}" _size_idx)
        if(_size_idx GREATER_EQUAL 0)
            set_source_files_properties("${_src}" PROPERTIES COMPILE_OPTIONS "-Os")
        else()
            set_source_files_properties("${_src}" PROPERTIES COMPILE_OPTIONS "-O3")
        endif()
    endif()
endforeach()
set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/src/wasm_pthreads.cpp" PROPERTIES COMPILE_OPTIONS "-O3")

add_library(slimcv_core STATIC
    ${WASM_CORE_SOURCES}
    "${CMAKE_CURRENT_SOURCE_DIR}/src/wasm_pthreads.cpp"
)
target_compile_features(slimcv_core PUBLIC cxx_std_20)
target_include_directories(slimcv_core PUBLIC
    "${ROOT_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${ROOT_DIR}/src"
)
target_compile_options(slimcv_core PRIVATE ${WASM_COMMON_FLAGS} -fno-rtti)

file(GLOB WASM_BIND_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/wasm_*.cpp")
list(REMOVE_ITEM WASM_BIND_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/src/wasm_pthreads.cpp")

include("${ROOT_DIR}/cmake/SlimCVTuning.cmake")
slimcv_set_tuning_version(slimcv_core)

add_executable(slimcv_wasm ${WASM_BIND_SOURCES})
target_link_libraries(slimcv_wasm PRIVATE slimcv_core)
target_compile_features(slimcv_wasm PRIVATE cxx_std_20)
target_compile_options(slimcv_wasm PRIVATE -O3 ${WASM_COMMON_FLAGS})
target_include_directories(slimcv_wasm PRIVATE
    "${ROOT_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${ROOT_DIR}/src"
)
set_target_properties(slimcv_wasm PROPERTIES
    OUTPUT_NAME "slimcv"
    SUFFIX ".mjs"
)
target_link_options(slimcv_wasm PRIVATE
    -O3
    -flto=thin
    -lembind
    -pthread
    -msimd128
    -fwasm-exceptions
    -Wl,--gc-sections
    -Wno-pthreads-mem-growth
    -sMODULARIZE=1
    -sEXPORT_ES6=1
    -sEXPORT_NAME=createSlimCVModule
    -sENVIRONMENT=web,worker,node
    -sALLOW_MEMORY_GROWTH=1
    -sGROWABLE_ARRAYBUFFERS=1
    -sINITIAL_MEMORY=33554432
    -sMAXIMUM_MEMORY=2147483648
    -sPTHREAD_POOL_SIZE=4
    -sPTHREAD_POOL_SIZE_STRICT=0
    -sEXIT_RUNTIME=0
    "-sEXPORTED_FUNCTIONS=['_malloc','_free','_slimcv_wasm_shutdown_pool','_slimcv_invert_raw','_slimcv_transpose_2d_raw','_slimcv_rgb2gray_2d_raw','_slimcv_sobel_2d_raw','_slimcv_gaussian_2d_raw','_slimcv_median_3x3_raw','_slimcv_adjust_gamma_f64_raw','_slimcv_label_bool_2d_raw','_slimcv_binary_erosion_2d_raw']"
    "-sEXPORTED_RUNTIME_METHODS=['HEAPU8','HEAP8','HEAPU16','HEAP16','HEAPU32','HEAP32','HEAPF32','HEAPF64','HEAP64','HEAPU64','getExceptionMessage']"
)
