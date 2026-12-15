cmake_minimum_required(VERSION 3.20)
project(slimcv VERSION 0.1.0 LANGUAGES C CXX)

option(SLIMCV_BUILD_PYTHON "Build the NumPy bindings" OFF)
option(SLIMCV_INSTALL_SDK "Install C++ static library, headers, and CMake package" ON)
option(SLIMCV_OPENMP "Enable CPU parallelism" ON)
option(SLIMCV_AVX2 "Build runtime-dispatched AVX2 kernels on x86" ON)
option(SLIMCV_AVX512 "Build runtime-dispatched AVX-512 pipeline kernels on x86" ON)
option(SLIMCV_NEON "Build runtime-dispatched NEON pipeline kernels on AArch64" ON)
option(SLIMCV_CUDA "Enable the CUDA driver and NVRTC pipeline backend" OFF)
option(SLIMCV_VULKAN "Enable dynamic Vulkan Compute pipeline backend" ON)
set(SLIMCV_CUDA_ARCH "" CACHE STRING "Optional exact CUDA SM to precompile with NVRTC (e.g. 89)")

include(cmake/SlimCVSources.cmake)

# Select objects for the compiler target, not the machine running CMake.
# Universal Apple builds use the portable implementation in both slices.
set(_slimcv_arch "${CMAKE_SYSTEM_PROCESSOR}")
if(APPLE AND CMAKE_OSX_ARCHITECTURES)
    set(_slimcv_arch "${CMAKE_OSX_ARCHITECTURES}")
elseif(MSVC AND CMAKE_CXX_COMPILER_ARCHITECTURE_ID)
    set(_slimcv_arch "${CMAKE_CXX_COMPILER_ARCHITECTURE_ID}")
elseif(CMAKE_CXX_COMPILER_TARGET)
    string(REGEX MATCH "^[^-]+" _slimcv_arch "${CMAKE_CXX_COMPILER_TARGET}")
endif()
string(TOLOWER "${_slimcv_arch}" _slimcv_arch)
set(SLIMCV_HAS_AVX2 OFF)
set(SLIMCV_HAS_AVX512 OFF)
set(SLIMCV_HAS_NEON OFF)
if(_slimcv_arch MATCHES "^(amd64|x86_64h?|x64|x86|i[3-6]86)$")
    set(SLIMCV_HAS_AVX2 "${SLIMCV_AVX2}")
    set(SLIMCV_HAS_AVX512 "${SLIMCV_AVX512}")
elseif(_slimcv_arch MATCHES "^(aarch64|arm64e?)$")
    set(SLIMCV_HAS_NEON "${SLIMCV_NEON}")
endif()

add_library(slimcv STATIC ${SLIMCV_CORE_SOURCES})
add_library(slimcv::slimcv ALIAS slimcv)
set_target_properties(slimcv PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_features(slimcv PUBLIC cxx_std_20)

find_package(Threads REQUIRED)
target_link_libraries(slimcv PUBLIC Threads::Threads)

include(GNUInstallDirs)
target_include_directories(slimcv PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)

if(SLIMCV_OPENMP)
    find_package(OpenMP REQUIRED)
    target_link_libraries(slimcv PUBLIC OpenMP::OpenMP_CXX)
endif()

if(SLIMCV_HAS_AVX2)
    target_sources(slimcv PRIVATE ${SLIMCV_AVX2_SOURCES})
    target_compile_definitions(slimcv PRIVATE SLIMCV_AVX2=1)
endif()
if(SLIMCV_HAS_AVX512)
    target_sources(slimcv PRIVATE ${SLIMCV_AVX512_SOURCES})
    target_compile_definitions(slimcv PRIVATE SLIMCV_PIPELINE_AVX512=1)
endif()
if(SLIMCV_HAS_NEON)
    target_sources(slimcv PRIVATE ${SLIMCV_NEON_SOURCES})
    target_compile_definitions(slimcv PRIVATE SLIMCV_PIPELINE_NEON=1)
endif()
set(SLIMCV_HAS_VULKAN 0)
if(SLIMCV_VULKAN AND NOT EMSCRIPTEN)
    set(SLIMCV_HAS_VULKAN 1)
    if(CMAKE_DL_LIBS)
        target_link_libraries(slimcv PRIVATE ${CMAKE_DL_LIBS})
    endif()
endif()
set(SLIMCV_HAS_CUDA 0)
if(SLIMCV_CUDA)
    find_package(CUDAToolkit 11.2 REQUIRED)
    set(SLIMCV_HAS_CUDA 1)
    target_link_libraries(slimcv PRIVATE CUDA::cuda_driver CUDA::nvrtc)

    if(NOT "${SLIMCV_CUDA_ARCH}" STREQUAL "")
        if(NOT "${SLIMCV_CUDA_ARCH}" MATCHES "^[1-9][0-9][0-9]?$")
            message(FATAL_ERROR "SLIMCV_CUDA_ARCH expects one numeric SM, e.g. 89 for sm_89")
        endif()
        if(CMAKE_CROSSCOMPILING)
            message(FATAL_ERROR "SLIMCV_CUDA_ARCH runs a native build tool; leave it empty when cross-compiling")
        endif()
        add_executable(slimcv_embed_cuda EXCLUDE_FROM_ALL tools/embed_cuda.cpp)
        target_compile_features(slimcv_embed_cuda PRIVATE cxx_std_20)
        target_link_libraries(slimcv_embed_cuda PRIVATE CUDA::nvrtc)

        set(_cubin_dir "${CMAKE_CURRENT_BINARY_DIR}/cuda/sm_${SLIMCV_CUDA_ARCH}/$<CONFIG>")
        set(_cubin "${_cubin_dir}/slimcv_pipeline_cubin.inc")
        add_custom_command(OUTPUT "${_cubin}"
            COMMAND "${CMAKE_COMMAND}" -E make_directory "${_cubin_dir}"
            COMMAND slimcv_embed_cuda "${SLIMCV_CUDA_ARCH}" "${_cubin}.tmp"
            COMMAND "${CMAKE_COMMAND}" -E rename "${_cubin}.tmp" "${_cubin}"
            DEPENDS slimcv_embed_cuda gpu/pipeline_cuda.hpp
            COMMENT "Compiling SlimCV CUDA kernels for sm_${SLIMCV_CUDA_ARCH}"
            VERBATIM)
        add_custom_target(slimcv_cuda_cubin DEPENDS "${_cubin}")
        add_dependencies(slimcv slimcv_cuda_cubin)
        set_property(SOURCE src/pipeline_gpu.cpp APPEND PROPERTY INCLUDE_DIRECTORIES "${_cubin_dir}")
        set_property(SOURCE src/pipeline_gpu.cpp APPEND PROPERTY COMPILE_DEFINITIONS
            SLIMCV_CUDA_ARCH=${SLIMCV_CUDA_ARCH})
    endif()
endif()

# Public inline dispatch must see the same capabilities as the static library.
target_compile_definitions(slimcv PUBLIC
    SLIMCV_PIPELINE_VULKAN=${SLIMCV_HAS_VULKAN}
    SLIMCV_PIPELINE_CUDA=${SLIMCV_HAS_CUDA})

if(SLIMCV_BUILD_PYTHON)
    find_package(Python COMPONENTS Interpreter Development.Module NumPy REQUIRED)
    execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
        OUTPUT_VARIABLE nanobind_ROOT OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
    find_package(nanobind CONFIG REQUIRED)
    nanobind_add_module(_core NB_STATIC ${SLIMCV_PYTHON_SOURCES})
    target_link_libraries(_core PRIVATE slimcv Python::NumPy)
    install(TARGETS _core
        LIBRARY DESTINATION slimcv COMPONENT runtime
        RUNTIME DESTINATION slimcv COMPONENT runtime)
endif()

include(cmake/SlimCVCompilerFlags.cmake)
include(cmake/SlimCVTuning.cmake)
slimcv_set_tuning_version(slimcv)

if(SLIMCV_BUILD_PYTHON)
    # Embed the Gaussian build provenance in the extension, not a sidecar
    # looked up in whichever build tree happens to be present at run time.
    get_target_property(_units slimcv SOURCES)
    list(FILTER _units INCLUDE REGEX "^src/(image|gaussian_nd|simd_(gaussian_nd_)?avx2|pipeline_.*)\\.cpp$")
    file(GLOB _headers CONFIGURE_DEPENDS RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}"
        src/*gaussian*.hpp src/pipeline*.hpp include/slimcv/pipeline*.hpp)
    set(_inputs ${_units} ${_headers} src/bind_pipeline.cpp include/slimcv/image.hpp
        CMakeLists.txt cmake/SlimCVSources.cmake cmake/SlimCVCompilerFlags.cmake)
    if(SLIMCV_CUDA)
        list(APPEND _inputs gpu/pipeline_cuda.hpp)
    endif()
    list(REMOVE_DUPLICATES _inputs)
    list(SORT _inputs)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_inputs})
    set(_manifest "")
    foreach(_file IN LISTS _inputs)
        file(READ "${CMAKE_CURRENT_SOURCE_DIR}/${_file}" _contents)
        string(REPLACE "\r\n" "\n" _contents "${_contents}")
        string(SHA256 _digest "${_contents}")
        string(APPEND _manifest "${_file}:${_digest}\n")
    endforeach()
    string(SHA256 _source_hash "${_manifest}")

    # Report portable switches only: do not publish user definitions,
    # absolute include paths, or build directories from a toolchain file.
    get_target_property(_flags slimcv COMPILE_OPTIONS)
    set(_common "${CMAKE_CXX_FLAGS}")
    if(SLIMCV_OPENMP)
        string(APPEND _common " ${OpenMP_CXX_FLAGS}")
    endif()
    foreach(_config IN ITEMS "${CMAKE_BUILD_TYPE}" ${CMAKE_CONFIGURATION_TYPES})
        if(CMAKE_CONFIGURATION_TYPES AND NOT _config)
            continue()
        endif()
        string(TOUPPER "${_config}" _suffix)
        separate_arguments(_options NATIVE_COMMAND "${_common} ${CMAKE_CXX_FLAGS_${_suffix}}")
        list(FILTER _options INCLUDE REGEX "^[-/][-a-zA-Z0-9_+=:,.]+$")
        list(FILTER _options EXCLUDE REGEX "^[-/][DI]")
        string(JOIN " " _options ${_options})
        if(CMAKE_CONFIGURATION_TYPES)
            string(APPEND _flags " $<$<CONFIG:${_config}>:${_options}>")
        else()
            string(APPEND _flags " ${_options}")
        endif()
    endforeach()
    foreach(_unit IN LISTS _units)
        get_property(_options SOURCE "${_unit}" PROPERTY COMPILE_OPTIONS)
        if(_options)
            string(APPEND _flags "\n${_unit}: ${_options}")
        endif()
    endforeach()
    string(REPLACE ";" " " _flags "${_flags}")
    set(_metadata_dir "${CMAKE_CURRENT_BINARY_DIR}/metadata/$<CONFIG>")
    file(GENERATE OUTPUT "${_metadata_dir}/slimcv_gaussian_build.hpp" CONTENT
"namespace gaussian_build {
constexpr auto compiler = \"${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}\";
constexpr auto config = \"$<IF:$<BOOL:$<CONFIG>>,$<CONFIG>,default>\";
constexpr auto flags = R\"slimcv(${_flags})slimcv\";
constexpr auto sources = \"${_inputs}\";
constexpr auto source_sha256 = \"${_source_hash}\";
constexpr bool cuda = $<BOOL:${SLIMCV_CUDA}>;
constexpr bool openmp = $<BOOL:${SLIMCV_OPENMP}>;
}
")
    if(CMAKE_GENERATOR STREQUAL "Xcode")
        target_include_directories(_core PRIVATE "${_metadata_dir}")
    else()
        set_property(SOURCE src/bind_pipeline.cpp APPEND PROPERTY INCLUDE_DIRECTORIES "${_metadata_dir}")
    endif()
endif()

include(CTest)
if(BUILD_TESTING)
    include(cmake/SlimCVTesting.cmake)
endif()

set(SLIMCV_LICENSE_FILES
    LICENSE
    NOTICE
    third_party/scikit-image-LICENSE.txt
    third_party/svml-LICENSE.txt
    third_party/numpy-LICENSE.txt
    third_party/scipy-ndimage-LICENSE.txt
    third_party/scipy-rank1d-LICENSE.txt
    third_party/scipy-sparse-LICENSE.txt
    third_party/lapack-LICENSE.txt
)
install(FILES ${SLIMCV_LICENSE_FILES}
    DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/slimcv COMPONENT runtime)
install(FILES third_party/pocketfft/LICENSE.md
    DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/slimcv RENAME pocketfft-LICENSE.md COMPONENT runtime)

if(SLIMCV_INSTALL_SDK)
    install(FILES ${SLIMCV_LICENSE_FILES}
        DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/slimcv COMPONENT development)
    install(FILES third_party/pocketfft/LICENSE.md
        DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/slimcv RENAME pocketfft-LICENSE.md COMPONENT development)
    include(CMakePackageConfigHelpers)
    configure_package_config_file(cmake/slimcvConfig.cmake.in
        ${CMAKE_CURRENT_BINARY_DIR}/slimcvConfig.cmake
        INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/slimcv)
    write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/slimcvConfigVersion.cmake
        VERSION ${PROJECT_VERSION} COMPATIBILITY SameMinorVersion)
    install(FILES ${CMAKE_CURRENT_BINARY_DIR}/slimcvConfig.cmake
                  ${CMAKE_CURRENT_BINARY_DIR}/slimcvConfigVersion.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/slimcv COMPONENT development)
    install(TARGETS slimcv EXPORT slimcvTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT development)
    install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR} COMPONENT development)
    install(EXPORT slimcvTargets NAMESPACE slimcv::
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/slimcv COMPONENT development)
endif()
