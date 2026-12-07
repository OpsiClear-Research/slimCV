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
set(STAGE_DIR "${CMAKE_CURRENT_BINARY_DIR}/stage")
set(STAGE_SRC "${STAGE_DIR}/src")

file(MAKE_DIRECTORY "${STAGE_SRC}")

# Stage pocketfft_openmp.h in a real directory so #include "../third_party/pocketfft/pocketfft_openmp.h"
# from staged src/fft_impl.hpp resolves to our WASM SIMD128 + pthread-patched copy without touching ROOT_DIR.
if(IS_SYMLINK "${STAGE_DIR}/third_party")
    file(REMOVE "${STAGE_DIR}/third_party")
endif()
file(MAKE_DIRECTORY "${STAGE_DIR}/third_party/pocketfft")

# Stage internal src/*.hpp except execution.hpp (replaced by wasm_execution.hpp) and fft_impl.hpp (copied, not symlinked).
file(GLOB SRC_HEADERS "${ROOT_DIR}/src/*.hpp")
foreach(hdr ${SRC_HEADERS})
    get_filename_component(hdr_name "${hdr}" NAME)
    if(NOT hdr_name STREQUAL "execution.hpp" AND NOT hdr_name STREQUAL "fft_impl.hpp")
        if(NOT EXISTS "${STAGE_SRC}/${hdr_name}")
            file(CREATE_LINK "${hdr}" "${STAGE_SRC}/${hdr_name}" SYMBOLIC)
        endif()
    endif()
endforeach()

if(IS_SYMLINK "${STAGE_SRC}/fft_impl.hpp")
    file(REMOVE "${STAGE_SRC}/fft_impl.hpp")
endif()
configure_file("${ROOT_DIR}/src/fft_impl.hpp" "${STAGE_SRC}/fft_impl.hpp" COPYONLY)

set(_exec_hpp_content "#pragma once\n#include \"${CMAKE_CURRENT_SOURCE_DIR}/include/wasm_execution.hpp\"\n")
set(_write_exec TRUE)
if(EXISTS "${STAGE_SRC}/execution.hpp")
    file(READ "${STAGE_SRC}/execution.hpp" _cur_exec)
    if(_cur_exec STREQUAL _exec_hpp_content)
        set(_write_exec FALSE)
    endif()
endif()
if(_write_exec)
    file(WRITE "${STAGE_SRC}/execution.hpp" "${_exec_hpp_content}")
endif()

set(CORE_REL_SOURCES
    src/image.cpp
    src/convert.cpp
    src/color.cpp
    src/perceptual.cpp
    src/stain.cpp
    src/distance.cpp
    src/morphology.cpp
    src/morphology_boolean.cpp
    src/threshold.cpp
    src/local_threshold.cpp
    src/alpha.cpp
    src/small_edge.cpp
    src/farid.cpp
    src/gaussian_nd.cpp
    src/spline.cpp
    src/resample.cpp
    src/resize_clip.cpp
    src/resize_range.cpp
    src/resize_half.cpp
    src/integral.cpp
    src/integrate.cpp
    src/downscale.cpp
    src/contrast.cpp
    src/label_color.cpp
    src/histogram_matching.cpp
    src/li.cpp
    src/adaptive.cpp
    src/hysteresis.cpp
    src/sparse.cpp
    src/median.cpp
    src/multiotsu.cpp
    src/clahe.cpp
    src/gabor.cpp
    src/gabor_filter.cpp
    src/symmetric_eigen.cpp
    src/structure_tensor.cpp
    src/corner_response.cpp
    src/kitchen.cpp
    src/hessian.cpp
    src/shape_index.cpp
    src/hessian_det.cpp
    src/sato.cpp
    src/frangi.cpp
    src/meijering.cpp
    src/metrics.cpp
    src/footprint_dense.cpp
    src/footprint_decomposition.cpp
    src/footprint_util.cpp
    src/components.cpp
    src/component_consumers.cpp
    src/rank.cpp
    src/projective.cpp
    src/tv_chambolle.cpp
    src/tv_reductions.cpp
    src/tv_denoise.cpp
    src/tv_bregman.cpp
    src/max_tree.cpp
    src/max_tree_stages.cpp
    src/matrix_transform.cpp
    src/reconstruction.cpp
    src/normalized_mutual_information.cpp
    src/structural_similarity.cpp
    src/local_extrema.cpp
    src/order_angles_golden_ratio.cpp
    src/pearson.cpp
    src/hausdorff.cpp
    src/ellipsoid_stats.cpp
    src/expand_labels.cpp
    src/draw_haar_like_feature.cpp
    src/haar_like_features.cpp
    src/find_contours.cpp
    src/random_noise.cpp
    src/random_shapes.cpp
    src/match_descriptors.cpp
    src/thin.cpp
    src/skeletonize.cpp
    src/hough_circle.cpp
    src/hough_line_peaks.cpp
    src/hough_circle_peaks.cpp
    src/hough_ellipse.cpp
    src/probabilistic_hough_line.cpp
    src/medial_axis.cpp
    src/convex_hull_image.cpp
    src/convex_hull_object.cpp
    src/hough_line.cpp
    src/denoise_bilateral.cpp
    src/regionprops_table.cpp
    src/isotropic_morphology.cpp
    src/corner_moravec.cpp
    src/active_contour.cpp
    src/blob_detectors.cpp
    src/brief.cpp
    src/canny.cpp
    src/cascade.cpp
    src/censure.cpp
    src/chan_vese.cpp
    src/corner_fast.cpp
    src/corner_orientations.cpp
    src/data_checkerboard.cpp
    src/data_loaders_a.cpp
    src/data_loaders_b.cpp
    src/data_shepp_logan_phantom.cpp
    src/epipolar.cpp
    src/feature_descriptors.cpp
    src/felzenszwalb.cpp
    src/fisher_vector.cpp
    src/future_filters.cpp
    src/geometric_models.cpp
    src/graph_paths.cpp
    src/graph_rag.cpp
    src/gray_texture.cpp
    src/io_suite.cpp
    src/line_model_nd.cpp
    src/marching_cubes.cpp
    src/morphological_snakes.cpp
    src/orb.cpp
    src/peak_local_max.cpp
    src/phase_cross_correlation.cpp
    src/piecewise_affine.cpp
    src/polygon_perimeter.cpp
    src/polynomial.cpp
    src/quickshift.cpp
    src/random_walker.cpp
    src/rectangle_perimeter.cpp
    src/registration_flows.cpp
    src/remove_objects_by_distance.cpp
    src/resize_local_mean.cpp
    src/restoration_denoise.cpp
    src/restoration_extra.cpp
    src/sift.cpp
    src/slic.cpp
    src/thin_plate_spline.cpp
    src/tomography.cpp
    src/warp.cpp
    src/watershed.cpp
    src/compare_images.cpp
    src/level_set.cpp
    src/map_array.cpp
    src/label_points.cpp
    src/unique_rows.cpp
    src/regular_seeds.cpp
    src/montage.cpp
    src/rolling_ball_kernels.cpp
    src/approximate_polygon.cpp
    src/subdivide_polygon.cpp
    src/draw_coordinates.cpp
    src/circle_perimeter.cpp
    src/line_aa.cpp
    src/circle_perimeter_aa.cpp
    src/regionprops_state.cpp
    src/line_nd.cpp
    src/draw_ellipsoid.cpp
    src/draw_ellipse_perimeter.cpp
    src/draw_polygon.cpp
    src/bezier_curve.cpp
    src/draw_set_color.cpp
    src/label_pair_metrics.cpp
    src/find_boundaries.cpp
    src/join_segmentations.cpp
    src/crop.cpp
    src/regular_grid.cpp
    src/util_views.cpp
    src/mark_boundaries.cpp
    src/draw_multiblock_lbp.cpp
    src/finite_radon.cpp
    src/variation_of_information.cpp
    src/flood_fill.cpp
    src/rolling_ball.cpp
    src/polygon.cpp
    src/mesh_surface_area.cpp
    src/euler_number.cpp
    src/perimeter.cpp
    src/perimeter_crofton.cpp
    src/block_reduce.cpp
    src/shannon_entropy.cpp
    src/h_extrema.cpp
    src/footprint_shapes.cpp
    src/colocalization.cpp
    src/fft.cpp
    src/window.cpp
    src/moments.cpp
    src/moments_hu.cpp
    src/moments_normalized.cpp
    src/inertia.cpp
    src/coords.cpp
)

# Generate thin staged wrappers that #include the real repo .cpp from STAGE_SRC
# so `#include "execution.hpp"` resolves to STAGE_SRC/execution.hpp first.
set(STAGED_CORE_SOURCES "")
foreach(rel_src ${CORE_REL_SOURCES})
    get_filename_component(src_name "${rel_src}" NAME)
    set(wrapper "${STAGE_SRC}/${src_name}")
    if(NOT src_name STREQUAL "histogram_matching.cpp" AND NOT src_name STREQUAL "cascade.cpp")
        configure_file("${ROOT_DIR}/${rel_src}" "${wrapper}" COPYONLY)
    endif()
    list(APPEND STAGED_CORE_SOURCES "${wrapper}")
endforeach()

# wasm32 uses 32-bit size_t while uint64_t is 64-bit; split mixed-type comma `auto` declarations only when content changes.
file(READ "${ROOT_DIR}/src/histogram_matching.cpp" _hm_src)
string(REPLACE "const auto start=i,key=packed[i]>>32;" "const auto start=i; const auto key=packed[i]>>32;" _hm_src "${_hm_src}")
string(REPLACE "const auto start=i,key=entries[i].key;" "const auto start=i; const auto key=entries[i].key;" _hm_src "${_hm_src}")
string(REPLACE "const auto start=i,key=result.keys[i];" "const auto start=i; const auto key=result.keys[i];" _hm_src "${_hm_src}")
set(_write_hm TRUE)
if(EXISTS "${STAGE_SRC}/histogram_matching.cpp")
    file(READ "${STAGE_SRC}/histogram_matching.cpp" _cur_hm)
    if(_cur_hm STREQUAL _hm_src)
        set(_write_hm FALSE)
    endif()
endif()
if(_write_hm)
    file(WRITE "${STAGE_SRC}/histogram_matching.cpp" "${_hm_src}")
endif()

# Stage-patch cascade.cpp to drop <locale>/<sstream>/<fstream> bloat in favor of <charconv> + <cstdio>.
file(READ "${ROOT_DIR}/src/cascade.cpp" _cascade_src)
string(REPLACE
"#include <fstream>\n#include <iterator>\n#include <limits>\n#include <locale>\n#include <sstream>"
"#include <charconv>\n#include <cstdio>\n#include <limits>\n#include <stdexcept>"
_cascade_src "${_cascade_src}")
string(REPLACE
"std::istringstream words(std::string_view text) {\n    std::istringstream input{std::string(text)};\n    input.imbue(std::locale::classic());\n    return input;\n}\n\ntemplate<class T>\nT number(std::istream& input) {\n    T value{};\n    if (!(input >> value)) throw std::invalid_argument(\"Invalid numeric value in cascade XML\");\n    return value;\n}\n\nvoid end_of_numbers(std::istream& input) {\n    if ((input >> std::ws).peek() != std::char_traits<char>::eof()) {\n        throw std::invalid_argument(\"Unexpected numeric values in cascade XML\");\n    }\n}"
"struct NumberScanner {\n    std::string_view sv;\n};\n\nNumberScanner words(std::string_view text) {\n    return {text};\n}\n\nvoid skip_ascii_ws(std::string_view& sv) {\n    while (!sv.empty()) {\n        const unsigned char ch = static_cast<unsigned char>(sv.front());\n        if (ch != ' ' && (ch < 0x09 || ch > 0x0d)) break;\n        sv.remove_prefix(1);\n    }\n}\n\ntemplate<class T>\nT number(NumberScanner& input) {\n    skip_ascii_ws(input.sv);\n    if (input.sv.empty()) throw std::invalid_argument(\"Invalid numeric value in cascade XML\");\n    T value{};\n    const char* begin = input.sv.data();\n    const char* end = begin + input.sv.size();\n    if constexpr (std::is_integral_v<T>) {\n        if (*begin == '+') ++begin;\n    }\n    const auto [ptr, ec] = std::from_chars(begin, end, value);\n    if (ec != std::errc{} || ptr == begin) {\n        throw std::invalid_argument(\"Invalid numeric value in cascade XML\");\n    }\n    input.sv = std::string_view(ptr, static_cast<std::size_t>(end - ptr));\n    return value;\n}\n\nvoid end_of_numbers(NumberScanner& input) {\n    skip_ascii_ws(input.sv);\n    if (!input.sv.empty()) {\n        throw std::invalid_argument(\"Unexpected numeric values in cascade XML\");\n    }\n}"
_cascade_src "${_cascade_src}")
string(REPLACE
"Cascade Cascade::from_file(const std::filesystem::path& path, float eps) {\n    std::ifstream input(path, std::ios::binary);\n    if (!input) throw std::ios_base::failure(\"Cannot open cascade XML\");\n    const std::string contents((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());\n    return Cascade(contents, eps);\n}"
"Cascade Cascade::from_file(const std::filesystem::path& path, float eps) {\n    std::FILE* fp = std::fopen(path.c_str(), \"rb\");\n    if (!fp) throw std::runtime_error(\"Cannot open cascade XML\");\n    std::string contents;\n    char buf[4096];\n    while (true) {\n        const std::size_t n = std::fread(buf, 1, sizeof(buf), fp);\n        if (n > 0) contents.append(buf, n);\n        if (n < sizeof(buf)) {\n            if (std::ferror(fp)) {\n                std::fclose(fp);\n                throw std::runtime_error(\"Cannot open cascade XML\");\n            }\n            break;\n        }\n    }\n    std::fclose(fp);\n    return Cascade(contents, eps);\n}"
_cascade_src "${_cascade_src}")
set(_write_cascade TRUE)
if(EXISTS "${STAGE_SRC}/cascade.cpp")
    file(READ "${STAGE_SRC}/cascade.cpp" _cur_cascade)
    if(_cur_cascade STREQUAL _cascade_src)
        set(_write_cascade FALSE)
    endif()
endif()
if(_write_cascade)
    file(WRITE "${STAGE_SRC}/cascade.cpp" "${_cascade_src}")
endif()

# Stage-patch pocketfft_openmp.h to enable WASM SIMD128 (VLEN=4/2) and bounded pthread dispatch.
file(READ "${ROOT_DIR}/third_party/pocketfft/pocketfft_openmp.h" _pfft_src)
string(REPLACE
"#include <limits>\n"
"#include <limits>\n#if defined(__EMSCRIPTEN_PTHREADS__)\n#include \"wasm_execution.hpp\"\n#endif\n"
_pfft_src "${_pfft_src}")
string(REPLACE
"#elif (defined(__ARM_NEON__) || defined(__ARM_NEON))\ntemplate<> struct VLEN<float> { static constexpr size_t val=4; };\ntemplate<> struct VLEN<double> { static constexpr size_t val=2; };\n#else\n#define POCKETFFT_NO_VECTORS\n#endif"
"#elif (defined(__ARM_NEON__) || defined(__ARM_NEON))\ntemplate<> struct VLEN<float> { static constexpr size_t val=4; };\ntemplate<> struct VLEN<double> { static constexpr size_t val=2; };\n#elif (defined(__wasm_simd128__))\ntemplate<> struct VLEN<float> { static constexpr size_t val=4; };\ntemplate<> struct VLEN<double> { static constexpr size_t val=2; };\n#else\n#define POCKETFFT_NO_VECTORS\n#endif"
_pfft_src "${_pfft_src}")
string(REPLACE
"template <typename Func> void thread_map(size_t requested, Func f)\n  {\n  if (requested<=1) { f(); return; }\n  std::exception_ptr error;\n  const int team_size = int(std::min(requested, size_t((std::numeric_limits<int>::max)())));\n  #pragma omp parallel num_threads(team_size)\n    {\n    const auto saved_id=thread_id(), saved_count=num_threads();\n    thread_id()=size_t(omp_get_thread_num());\n    num_threads()=size_t(omp_get_num_threads());\n    try { f(); }\n    catch (...)\n      {\n      #pragma omp critical(slimcv_pocketfft_error)\n        { if (!error) error=std::current_exception(); }\n      }\n    thread_id()=saved_id; num_threads()=saved_count;\n    }\n  if (error) std::rethrow_exception(error);\n  }"
"template <typename Func> void thread_map(size_t requested, Func f)\n  {\n  if (requested<=1) { f(); return; }\n#if defined(__EMSCRIPTEN_PTHREADS__)\n  const int team_size = int(std::min(requested, size_t(4)));\n  struct Context {\n    Func *fn;\n    size_t team;\n  } ctx{&f, size_t(team_size)};\n  auto thunk = +[](void *raw, size_t begin, size_t end, size_t worker_id) {\n    auto *c = static_cast<Context *>(raw);\n    const auto saved_id=thread_id(), saved_count=num_threads();\n    const bool serial_fallback = (end - begin) == c->team;\n    thread_id() = serial_fallback ? size_t(0) : worker_id;\n    num_threads() = serial_fallback ? size_t(1) : c->team;\n    struct Restore {\n      size_t id, count;\n      ~Restore() { thread_id()=id; num_threads()=count; }\n    } restore{saved_id, saved_count};\n    (*c->fn)();\n  };\n  slimcv::detail::wasm_parallel_partition_raw(size_t(team_size), team_size, thunk, &ctx);\n#else\n  std::exception_ptr error;\n  const int team_size = int(std::min(requested, size_t((std::numeric_limits<int>::max)())));\n  #pragma omp parallel num_threads(team_size)\n    {\n    const auto saved_id=thread_id(), saved_count=num_threads();\n    thread_id()=size_t(omp_get_thread_num());\n    num_threads()=size_t(omp_get_num_threads());\n    try { f(); }\n    catch (...)\n      {\n      #pragma omp critical(slimcv_pocketfft_error)\n        { if (!error) error=std::current_exception(); }\n      }\n    thread_id()=saved_id; num_threads()=saved_count;\n    }\n  if (error) std::rethrow_exception(error);\n#endif\n  }"
_pfft_src "${_pfft_src}")
string(REPLACE
"template<> struct VTYPE<long double>\n  {\n  using type = long double __attribute__ ((vector_size (VLEN<long double>::val*sizeof(long double))));\n  };\n#endif"
"#if !defined(__wasm_simd128__)\ntemplate<> struct VTYPE<long double>\n  {\n  using type = long double __attribute__ ((vector_size (VLEN<long double>::val*sizeof(long double))));\n  };\n#endif\n#endif"
_pfft_src "${_pfft_src}")
set(_write_pfft TRUE)
if(EXISTS "${STAGE_DIR}/third_party/pocketfft/pocketfft_openmp.h")
    file(READ "${STAGE_DIR}/third_party/pocketfft/pocketfft_openmp.h" _cur_pfft)
    if(_cur_pfft STREQUAL _pfft_src)
        set(_write_pfft FALSE)
    endif()
endif()
if(_write_pfft)
    file(WRITE "${STAGE_DIR}/third_party/pocketfft/pocketfft_openmp.h" "${_pfft_src}")
endif()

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
    "${STAGE_SRC}/cascade.cpp"
    "${STAGE_SRC}/io_suite.cpp"
    "${STAGE_SRC}/data_loaders_a.cpp"
    "${STAGE_SRC}/data_loaders_b.cpp"
    "${STAGE_SRC}/data_checkerboard.cpp"
    "${STAGE_SRC}/data_shepp_logan_phantom.cpp"
    "${STAGE_SRC}/hough_ellipse.cpp"
    "${STAGE_SRC}/graph_rag.cpp"
    "${STAGE_SRC}/marching_cubes.cpp"
    "${STAGE_SRC}/sift.cpp"
    "${STAGE_SRC}/orb.cpp"
    "${STAGE_SRC}/brief.cpp"
    "${STAGE_SRC}/censure.cpp"
    "${STAGE_SRC}/haar_like_features.cpp"
    "${STAGE_SRC}/draw_haar_like_feature.cpp"
    "${STAGE_SRC}/draw_multiblock_lbp.cpp"
    "${STAGE_SRC}/epipolar.cpp"
    "${STAGE_SRC}/geometric_models.cpp"
    "${STAGE_SRC}/line_model_nd.cpp"
    "${STAGE_SRC}/thin_plate_spline.cpp"
    "${STAGE_SRC}/piecewise_affine.cpp"
    "${STAGE_SRC}/active_contour.cpp"
    "${STAGE_SRC}/chan_vese.cpp"
    "${STAGE_SRC}/morphological_snakes.cpp"
    "${STAGE_SRC}/random_walker.cpp"
    "${STAGE_SRC}/quickshift.cpp"
    "${STAGE_SRC}/fisher_vector.cpp"
    "${STAGE_SRC}/regionprops_table.cpp"
)

set(SIZE_OPT_CORE_SOURCES
    "${STAGE_SRC}/rank.cpp"
    "${STAGE_SRC}/median.cpp"
    "${STAGE_SRC}/downscale.cpp"
    "${STAGE_SRC}/peak_local_max.cpp"
    "${STAGE_SRC}/find_boundaries.cpp"
    "${STAGE_SRC}/flood_fill.cpp"
    "${STAGE_SRC}/warp.cpp"
    "${STAGE_SRC}/local_extrema.cpp"
    "${STAGE_SRC}/colocalization.cpp"
    "${STAGE_SRC}/remove_objects_by_distance.cpp"
    "${STAGE_SRC}/feature_descriptors.cpp"
    "${STAGE_SRC}/component_consumers.cpp"
    "${STAGE_SRC}/label_color.cpp"
    "${STAGE_SRC}/restoration_denoise.cpp"
    "${STAGE_SRC}/restoration_extra.cpp"
    "${STAGE_SRC}/hough_circle.cpp"
    "${STAGE_SRC}/hough_circle_peaks.cpp"
    "${STAGE_SRC}/hough_line.cpp"
    "${STAGE_SRC}/hough_line_peaks.cpp"
    "${STAGE_SRC}/probabilistic_hough_line.cpp"
    "${STAGE_SRC}/convex_hull_image.cpp"
    "${STAGE_SRC}/convex_hull_object.cpp"
    "${STAGE_SRC}/medial_axis.cpp"
    "${STAGE_SRC}/thin.cpp"
    "${STAGE_SRC}/isotropic_morphology.cpp"
    "${STAGE_SRC}/blob_detectors.cpp"
    "${STAGE_SRC}/match_descriptors.cpp"
    "${STAGE_SRC}/corner_fast.cpp"
    "${STAGE_SRC}/corner_orientations.cpp"
    "${STAGE_SRC}/corner_moravec.cpp"
    "${STAGE_SRC}/gray_texture.cpp"
    "${STAGE_SRC}/gabor.cpp"
    "${STAGE_SRC}/gabor_filter.cpp"
    "${STAGE_SRC}/clahe.cpp"
    "${STAGE_SRC}/multiotsu.cpp"
    "${STAGE_SRC}/sato.cpp"
    "${STAGE_SRC}/frangi.cpp"
    "${STAGE_SRC}/meijering.cpp"
    "${STAGE_SRC}/hessian.cpp"
    "${STAGE_SRC}/hessian_det.cpp"
    "${STAGE_SRC}/shape_index.cpp"
    "${STAGE_SRC}/tv_bregman.cpp"
    "${STAGE_SRC}/tv_denoise.cpp"
    "${STAGE_SRC}/max_tree.cpp"
    "${STAGE_SRC}/max_tree_stages.cpp"
    "${STAGE_SRC}/reconstruction.cpp"
    "${STAGE_SRC}/h_extrema.cpp"
    "${STAGE_SRC}/expand_labels.cpp"
    "${STAGE_SRC}/random_noise.cpp"
    "${STAGE_SRC}/random_shapes.cpp"
    "${STAGE_SRC}/stain.cpp"
    "${STAGE_SRC}/normalized_mutual_information.cpp"
    "${STAGE_SRC}/pearson.cpp"
    "${STAGE_SRC}/hausdorff.cpp"
    "${STAGE_SRC}/ellipsoid_stats.cpp"
    "${STAGE_SRC}/find_contours.cpp"
    "${STAGE_SRC}/rolling_ball.cpp"
    "${STAGE_SRC}/rolling_ball_kernels.cpp"
    "${STAGE_SRC}/block_reduce.cpp"
    "${STAGE_SRC}/montage.cpp"
    "${STAGE_SRC}/mark_boundaries.cpp"
    "${STAGE_SRC}/join_segmentations.cpp"
    "${STAGE_SRC}/label_pair_metrics.cpp"
    "${STAGE_SRC}/variation_of_information.cpp"
    "${STAGE_SRC}/shannon_entropy.cpp"
    "${STAGE_SRC}/perimeter.cpp"
    "${STAGE_SRC}/perimeter_crofton.cpp"
    "${STAGE_SRC}/euler_number.cpp"
    "${STAGE_SRC}/mesh_surface_area.cpp"
    "${STAGE_SRC}/compare_images.cpp"
    "${STAGE_SRC}/level_set.cpp"
    "${STAGE_SRC}/finite_radon.cpp"
    "${STAGE_SRC}/draw_coordinates.cpp"
    "${STAGE_SRC}/draw_ellipsoid.cpp"
    "${STAGE_SRC}/draw_ellipse_perimeter.cpp"
    "${STAGE_SRC}/draw_polygon.cpp"
    "${STAGE_SRC}/draw_set_color.cpp"
    "${STAGE_SRC}/circle_perimeter.cpp"
    "${STAGE_SRC}/circle_perimeter_aa.cpp"
    "${STAGE_SRC}/line_aa.cpp"
    "${STAGE_SRC}/line_nd.cpp"
    "${STAGE_SRC}/bezier_curve.cpp"
    "${STAGE_SRC}/polygon.cpp"
    "${STAGE_SRC}/polygon_perimeter.cpp"
    "${STAGE_SRC}/rectangle_perimeter.cpp"
    "${STAGE_SRC}/approximate_polygon.cpp"
    "${STAGE_SRC}/subdivide_polygon.cpp"
)

foreach(_src ${STAGED_CORE_SOURCES})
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
    ${STAGED_CORE_SOURCES}
    "${CMAKE_CURRENT_SOURCE_DIR}/src/wasm_pthreads.cpp"
)
target_compile_features(slimcv_core PUBLIC cxx_std_20)
target_include_directories(slimcv_core PUBLIC
    "${ROOT_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${STAGE_SRC}"
)
target_compile_options(slimcv_core PRIVATE ${WASM_COMMON_FLAGS} -fno-rtti)

file(GLOB WASM_BIND_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/wasm_*.cpp")
list(REMOVE_ITEM WASM_BIND_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/src/wasm_pthreads.cpp")

add_executable(slimcv_wasm ${WASM_BIND_SOURCES})
target_link_libraries(slimcv_wasm PRIVATE slimcv_core)
target_compile_features(slimcv_wasm PRIVATE cxx_std_20)
target_compile_options(slimcv_wasm PRIVATE -O3 ${WASM_COMMON_FLAGS})
target_include_directories(slimcv_wasm PRIVATE
    "${ROOT_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${STAGE_SRC}"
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
