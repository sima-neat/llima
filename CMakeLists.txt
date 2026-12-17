cmake_minimum_required(VERSION 3.24)

if(NOT DEFINED SKBUILD_PROJECT_NAME)
    set(SKBUILD_PROJECT_NAME sima_lmm)
endif()

set(SIMA_LMM_PACKAGE_BASE_VERSION "")
execute_process(
    COMMAND python3 -c "import json; data=json.load(open('deps/manifest.json', encoding='utf-8')); print(data['package-version'])"
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    RESULT_VARIABLE MANIFEST_VERSION_RESULT
    OUTPUT_VARIABLE SIMA_LMM_MANIFEST_VERSIONS
    ERROR_QUIET
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
if(NOT MANIFEST_VERSION_RESULT EQUAL 0 OR SIMA_LMM_MANIFEST_VERSIONS STREQUAL "")
    message(FATAL_ERROR
        "Failed to read package-version from deps/manifest.json")
endif()
set(SIMA_LMM_PACKAGE_BASE_VERSION "${SIMA_LMM_MANIFEST_VERSIONS}")
execute_process(
    COMMAND python3 -c "import json; data=json.load(open('deps/manifest.json', encoding='utf-8')); print(data['platform-version'])"
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    OUTPUT_VARIABLE SIMA_LMM_PLATFORM_VERSION
    ERROR_QUIET
    OUTPUT_STRIP_TRAILING_WHITESPACE
)

if(NOT DEFINED SKBUILD_PROJECT_VERSION)
    set(SKBUILD_PROJECT_VERSION "${SIMA_LMM_PACKAGE_BASE_VERSION}")
endif()

project(${SKBUILD_PROJECT_NAME} VERSION ${SKBUILD_PROJECT_VERSION} LANGUAGES CXX)
set(SIMA_LMM_PACKAGE_VERSION "${PROJECT_VERSION}" CACHE STRING "Debian package version for sima-lmm artifacts.")

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

# Target names.
set(TARGET_BIND cpp_ext)
set(TARGET_RUNTIME sima_lmm_runtime)
option(SIMA_LMM_BUILD_PYTHON "Build the Python nanobind extension." ON)
option(SIMA_LMM_BUILD_TESTS "Build DevKit runtime test targets." OFF)
set(SYSROOT "" CACHE PATH "Optional target sysroot prefix")
set(
    SIMA_LMM_PYTHON_EXTENSION_INSTALL_DIR
    "devkit"
    CACHE STRING
    "Install destination for the cpp_ext Python extension."
)
option(SIMA_LMM_INSTALL_PYTHON_PACKAGE "Install the lean sima_lmm Python runtime package." OFF)
set(
    SIMA_LMM_PYTHON_PACKAGE_INSTALL_DIR
    "lib/python3/dist-packages/sima_lmm"
    CACHE STRING
    "Install destination for the lean sima_lmm Python runtime package."
)
# Set the build flags.
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(CMAKE_BUILD_TYPE STREQUAL "Release")
    set(CMAKE_CXX_VISIBILITY_PRESET hidden)
    set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
endif()

# Find Python binding dependencies only when building the extension. The C++ runtime package can
# be configured and installed without Python/nanobind.
if(SIMA_LMM_BUILD_PYTHON)
    if(CMAKE_CROSSCOMPILING AND DEFINED Python_INCLUDE_DIR AND DEFINED Python_LIBRARY)
        find_package(Python 3.11 COMPONENTS Interpreter REQUIRED)
        set(Python_INCLUDE_DIRS "${Python_INCLUDE_DIR}")
        if(NOT TARGET Python::Module)
            add_library(Python::Module INTERFACE IMPORTED)
            set_target_properties(Python::Module PROPERTIES
                INTERFACE_INCLUDE_DIRECTORIES "${Python_INCLUDE_DIR}"
                INTERFACE_LINK_LIBRARIES "${Python_LIBRARY}"
            )
        endif()
    else()
        find_package(Python 3.11 COMPONENTS Interpreter Development REQUIRED)
    endif()

    # Use the pypi version of nanobind instead of the official repo since it is a "pre-built"
    # library. nanobind is installed when python/pip runs the pyproject.toml.
    if(NOT DEFINED nanobind_ROOT)
        execute_process(
            COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
            OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT
        )
    endif()
    find_package(nanobind CONFIG REQUIRED NO_CMAKE_FIND_ROOT_PATH)
endif()

find_package(OpenMP REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)
find_package(OpenSSL REQUIRED)
find_package(nlohmann_json 3.11.2 REQUIRED)

# FFTW3 does not provide cmake file so find_package cannot find it.
find_package(PkgConfig REQUIRED)
pkg_check_modules(FFTW3 REQUIRED IMPORTED_TARGET fftw3)

pkg_check_modules(AVCODEC REQUIRED libavcodec)
pkg_check_modules(AVFORMAT REQUIRED libavformat)
pkg_check_modules(AVUTIL REQUIRED libavutil)
pkg_check_modules(SWRESAMPLE REQUIRED libswresample)
pkg_check_modules(CPPZMQ REQUIRED cppzmq)
pkg_check_modules(JSONCPP REQUIRED IMPORTED_TARGET jsoncpp)
pkg_check_modules(Readline REQUIRED IMPORTED_TARGET readline)

set(SIMA_LMM_CPPZMQ_LIBRARIES ${CPPZMQ_LIBRARIES})
if(CMAKE_SYSROOT AND NOT TARGET zmq)
    set(_SIMA_LMM_ZMQ_LIBRARY_CANDIDATES "")
    foreach(_SIMA_LMM_ZMQ_LIBDIR IN ITEMS
            "${CMAKE_SYSROOT}/usr/lib/${CMAKE_LIBRARY_ARCHITECTURE}"
            "${CMAKE_SYSROOT}/usr/lib/aarch64-linux-gnu"
            "${CMAKE_SYSROOT}/usr/lib")
        if(IS_DIRECTORY "${_SIMA_LMM_ZMQ_LIBDIR}")
            file(GLOB _SIMA_LMM_ZMQ_LIBS "${_SIMA_LMM_ZMQ_LIBDIR}/libzmq.so.*")
            list(APPEND _SIMA_LMM_ZMQ_LIBRARY_CANDIDATES ${_SIMA_LMM_ZMQ_LIBS})
        endif()
    endforeach()
    if(_SIMA_LMM_ZMQ_LIBRARY_CANDIDATES)
        list(REMOVE_DUPLICATES _SIMA_LMM_ZMQ_LIBRARY_CANDIDATES)
        list(SORT _SIMA_LMM_ZMQ_LIBRARY_CANDIDATES COMPARE NATURAL ORDER DESCENDING)
        list(GET _SIMA_LMM_ZMQ_LIBRARY_CANDIDATES 0 _SIMA_LMM_ZMQ_LIBRARY)
        add_library(zmq SHARED IMPORTED GLOBAL)
        set_target_properties(zmq PROPERTIES IMPORTED_LOCATION "${_SIMA_LMM_ZMQ_LIBRARY}")
        set(SIMA_LMM_CPPZMQ_LIBRARIES zmq)
        message(STATUS "Using sysroot ZeroMQ shared library: ${_SIMA_LMM_ZMQ_LIBRARY}")
    endif()
endif()

include(FetchContent)
set(FETCHCONTENT_FULLY_DISCONNECTED ON CACHE BOOL "Force offline build")

set(SIMA_LMM_CORE_DOC_DIR "${CMAKE_INSTALL_DATADIR}/doc/sima-lmm-core")
set(SIMA_LMM_DEV_DOC_DIR "${CMAKE_INSTALL_DATADIR}/doc/sima-lmm-dev")
set(SIMA_LMM_CLI_DOC_DIR "${CMAKE_INSTALL_DATADIR}/doc/sima-lmm-cli")

function(install_sima_lmm_project_copyright COMPONENT DOC_DIR)
    install(
        FILES "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE"
        DESTINATION "${DOC_DIR}"
        RENAME "copyright"
        COMPONENT ${COMPONENT}
    )
endfunction()

function(install_sima_lmm_third_party_license LICENSE_FILE LICENSE_NAME)
    if(NOT EXISTS "${LICENSE_FILE}")
        message(WARNING "Third-party license file not found: ${LICENSE_FILE}")
        return()
    endif()

    foreach(_sima_lmm_component IN ITEMS core dev)
        if(_sima_lmm_component STREQUAL "core")
            set(_sima_lmm_doc_dir "${SIMA_LMM_CORE_DOC_DIR}")
        else()
            set(_sima_lmm_doc_dir "${SIMA_LMM_DEV_DOC_DIR}")
        endif()
        install(
            FILES "${LICENSE_FILE}"
            DESTINATION "${_sima_lmm_doc_dir}/third_party"
            RENAME "${LICENSE_NAME}"
            COMPONENT ${_sima_lmm_component}
        )
    endforeach()
endfunction()

install_sima_lmm_project_copyright(core "${SIMA_LMM_CORE_DOC_DIR}")
install_sima_lmm_project_copyright(dev "${SIMA_LMM_DEV_DOC_DIR}")
install_sima_lmm_project_copyright(cli "${SIMA_LMM_CLI_DOC_DIR}")

macro(Safe_FetchContent_MakeAvailable NAME LICENSE_NAME)
    FetchContent_GetProperties(${NAME})
    if(NOT ${NAME}_POPULATED)
        # If not found on system, populate the metadata to set the SOURCE_DIR and BINARY_DIR
        # variables.
        FetchContent_Populate(${NAME})
        message(STATUS "Using local source for ${NAME}: ${${NAME}_SOURCE_DIR}")

        # Add the directory manually with EXCLUDE_FROM_ALL.
        add_subdirectory("${${NAME}_SOURCE_DIR}" "${${NAME}_BINARY_DIR}" EXCLUDE_FROM_ALL)

        install_sima_lmm_third_party_license(
            "${${NAME}_SOURCE_DIR}/${LICENSE_NAME}"
            "LICENSE.${NAME}"
        )
    else()
        message(STATUS "Using system-provided package for ${NAME}")
    endif()
endmacro()

find_package(fmt 9.1 CONFIG REQUIRED)

set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
find_package(spdlog 1.10 CONFIG REQUIRED)

set(MINJA_TEST_ENABLED OFF CACHE BOOL "" FORCE)
set(MINJA_EXAMPLE_ENABLED OFF CACHE BOOL "" FORCE)
set(minja_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/minja")
add_library(minja INTERFACE)
target_include_directories(
    minja
    INTERFACE
    $<BUILD_INTERFACE:${minja_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_link_libraries(
    minja
    INTERFACE
    nlohmann_json::nlohmann_json
)
install_sima_lmm_third_party_license(
    "${minja_SOURCE_DIR}/LICENSE"
    "LICENSE.minja"
)

set(MLC_ENABLE_SENTENCEPIECE_TOKENIZER OFF CACHE BOOL "" FORCE)
set(MSGPACK_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(MSGPACK_USE_BOOST OFF CACHE BOOL "" FORCE)
set(MSGPACK_CXX20 ON CACHE BOOL "" FORCE)
FetchContent_Declare(
    tokenizers_cpp
    SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/tokenizers-cpp"
)
Safe_FetchContent_MakeAvailable(tokenizers_cpp LICENSE)

set(ENABLE_STATIC ON CACHE BOOL "" FORCE)
FetchContent_Declare(
    cnpy
    SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/cnpy"
)
Safe_FetchContent_MakeAvailable(cnpy LICENSE)

find_package(Eigen3 3.4 REQUIRED NO_MODULE)

pkg_check_modules(HTTPLIB REQUIRED cpp-httplib)
find_library(HTTPLIB_LIBRARY
    NAMES cpp-httplib
    PATHS ${HTTPLIB_LIBRARY_DIRS}
    NO_DEFAULT_PATH
)

set(LLAMA_TOOLS_INSTALL OFF CACHE BOOL "" FORCE)
set(LLAMA_TESTS_INSTALL OFF CACHE BOOL "" FORCE)
set(LLAMA_HTTPLIB OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    llama
    SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp"
)
Safe_FetchContent_MakeAvailable(llama LICENSE)

set(SIMA_LMM_MSGPACK_LICENSE_INSTALLED OFF)
if(NOT TARGET msgpack-cxx)
    set(MSGPACK_CXX_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/msgpack-c")
    if(NOT EXISTS "${MSGPACK_CXX_SOURCE_DIR}/CMakeLists.txt")
        set(MSGPACK_CXX_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/tokenizers-cpp/msgpack")
    endif()
    FetchContent_Declare(
        msgpack-cxx
        SOURCE_DIR "${MSGPACK_CXX_SOURCE_DIR}"
        FIND_PACKAGE_ARGS 7.0.0 NAMES msgpack-cxx
    )
    Safe_FetchContent_MakeAvailable(msgpack-cxx LICENSE_1_0.txt)
    set(SIMA_LMM_MSGPACK_LICENSE_INSTALLED ON)
endif()

if(NOT DEFINED MSGPACK_CXX_SOURCE_DIR)
    set(MSGPACK_CXX_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/msgpack-c")
endif()
if(NOT SIMA_LMM_MSGPACK_LICENSE_INSTALLED)
    install_sima_lmm_third_party_license(
        "${MSGPACK_CXX_SOURCE_DIR}/LICENSE_1_0.txt"
        "LICENSE.msgpack-cxx"
    )
endif()
install_sima_lmm_third_party_license(
    "${MSGPACK_CXX_SOURCE_DIR}/NOTICE"
    "NOTICE.msgpack-cxx"
)
set(SIMA_LMM_EXTRA_THIRD_PARTY_LICENSE_PATHS
    "third_party/tokenizers-cpp/sentencepiece/LICENSE"
    "third_party/llama.cpp/licenses/LICENSE-jsonhpp"
)
set(SIMA_LMM_EXTRA_THIRD_PARTY_LICENSE_NAMES
    "LICENSE.sentencepiece"
    "LICENSE.llama.cpp-jsonhpp"
)
list(LENGTH SIMA_LMM_EXTRA_THIRD_PARTY_LICENSE_PATHS _sima_lmm_extra_license_count)
math(EXPR _sima_lmm_extra_license_last "${_sima_lmm_extra_license_count} - 1")
foreach(_sima_lmm_license_index RANGE ${_sima_lmm_extra_license_last})
    list(GET SIMA_LMM_EXTRA_THIRD_PARTY_LICENSE_PATHS ${_sima_lmm_license_index} _sima_lmm_license_path)
    list(GET SIMA_LMM_EXTRA_THIRD_PARTY_LICENSE_NAMES ${_sima_lmm_license_index} _sima_lmm_license_name)
    install_sima_lmm_third_party_license(
        "${CMAKE_CURRENT_SOURCE_DIR}/${_sima_lmm_license_path}"
        "${_sima_lmm_license_name}"
    )
endforeach()

set(SIMA_LMM_RUNNER_PACKAGE_VERSION "" CACHE STRING
    "Exact simaai-runner Debian version that sima-lmm-core depends on (set by build.sh).")
if(SIMA_LMM_RUNNER_PACKAGE_VERSION STREQUAL "")
    message(FATAL_ERROR
        "SIMA_LMM_RUNNER_PACKAGE_VERSION must name the exact simaai-runner package version; "
        "build.sh sets it from the resolved Runner packages.")
endif()
find_package(SimaRunner CONFIG REQUIRED COMPONENTS mla)
include(CheckCXXSourceCompiles)
include(CMakePushCheckState)
cmake_push_check_state(RESET)
set(CMAKE_REQUIRED_LIBRARIES SimaRunner::mla)
set(CMAKE_REQUIRED_QUIET ON)
set(_sima_lmm_try_compile_target_type "${CMAKE_TRY_COMPILE_TARGET_TYPE}")
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
# Re-check on every configure: the resolved Runner can change between builds.
unset(SIMA_LMM_RUNNER_HAS_SHARED_MLA_CONTEXT CACHE)
check_cxx_source_compiles([=[
#include <simaai/runtime/backends/mla.h>
namespace mla = simaai::neat::processmla;
int probe(mla::DirectMlaModel& model, std::span<const std::string> paths, int fd) {
    simaai::neat::internal::dmabuf::Error error;
    auto lease = mla::DirectMlaContext::acquire(std::optional<int>(10), &error);
    auto loaded = mla::DirectMlaModel::loadBatch(paths, &error);
    auto import = mla::DirectMlaImport::create(fd, &error);
    const mla::DirectMlaExtent extent{import ? &*import : nullptr, 0};
    const std::span<const mla::DirectMlaExtent> extents(&extent, 1);
    mla::DirectMlaJob job(mla::DirectMlaCollection::Caller);
    mla::DirectMlaPreparedBinding binding;
    const bool ok = job.prepareMemoryAccessV1(2, &error) &&
                    model.prepareExtents(extents, extents, &binding, &error) &&
                    model.submit(binding, &job, 1, &error) && job.wait(&error) &&
                    model.updateRelocation(extents, &error) && !job.retirementUnknown();
    return ok && lease && lease->appliedGroupPriority() == job.retirementError() && loaded.empty() &&
           model.relocLengths().empty() && error.code == mla::kDirectMlaCapacityRejected;
}
]=] SIMA_LMM_RUNNER_HAS_SHARED_MLA_CONTEXT)
set(CMAKE_TRY_COMPILE_TARGET_TYPE "${_sima_lmm_try_compile_target_type}")
cmake_pop_check_state()
if(NOT SIMA_LMM_RUNNER_HAS_SHARED_MLA_CONTEXT)
    message(FATAL_ERROR
        "The Runner in ${SimaRunner_DIR} lacks the shared MLA context API that LLiMa uses "
        "(DirectMlaContext, DirectMlaImport, DirectMlaModel::loadBatch/prepareExtents/updateRelocation, "
        "DirectMlaJob with DirectMlaCollection::Caller). Build against a Runner that provides it, "
        "for example with build.sh --runner <dir>.")
endif()
find_library(
    SIMA_LMM_HEAP_LIBRARY
    NAMES simaai_heap
    PATHS
        "${SYSROOT}/usr/lib/aarch64-linux-gnu"
        "${SYSROOT}/usr/lib"
    REQUIRED
)

# Build the core library.
file(GLOB_RECURSE SOURCES CONFIGURE_DEPENDS "runtime/src/*.cpp")

add_library(${TARGET_RUNTIME} SHARED ${SOURCES})
# Camera transforms are defined by separately rounded floating-point operations, and these loops are
# written to be vectorized.
set_source_files_properties(runtime/src/vlm/CameraTransform.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off;$<$<NOT:$<CONFIG:Debug>>:-O3>")
set_target_properties(
    ${TARGET_RUNTIME}
    PROPERTIES
    INTERPROCEDURAL_OPTIMIZATION TRUE
    CXX_VISIBILITY_PRESET default
    VISIBILITY_INLINES_HIDDEN OFF
)
message(STATUS "Using Runner ${SimaRunner_VERSION}: ${SimaRunner_DIR}")
message(STATUS "Using SiMa DMA heap library: ${SIMA_LMM_HEAP_LIBRARY}")
set_target_properties(${TARGET_RUNTIME} PROPERTIES INSTALL_RPATH "\$ORIGIN;\$ORIGIN/neat/runtime")
target_compile_features(${TARGET_RUNTIME} PUBLIC cxx_std_20)
target_compile_definitions(
    ${TARGET_RUNTIME}
    PRIVATE
        SIMA_LMM_DEFAULT_ASSETS_DIR="${CMAKE_INSTALL_FULL_DATADIR}/sima_lmm/assets"
        SIMA_LMM_PACKAGE_VERSION="${SIMA_LMM_PACKAGE_VERSION}"
        SIMA_LMM_PLATFORM_VERSION="${SIMA_LMM_PLATFORM_VERSION}"
)

target_compile_options(
    ${TARGET_RUNTIME}
    PRIVATE
    $<$<STREQUAL:"${CMAKE_SYSTEM_PROCESSOR}","aarch64">:-march=armv8.2-a+crypto>
    $<$<STREQUAL:"${CMAKE_SYSTEM_PROCESSOR}","aarch64">:-mtune=cortex-a65>
    "--param" "destructive-interference-size=64"
    -fno-stack-protector
    -ffunction-sections
    -fdata-sections
)
target_compile_options(${TARGET_RUNTIME} PRIVATE ${HTTPLIB_CFLAGS_OTHER})

target_include_directories(
    ${TARGET_RUNTIME}
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/runtime/include>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/runtime/include/sima_lmm>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/runtime/src"
        "${MSGPACK_CXX_SOURCE_DIR}/include"
        "${cnpy_SOURCE_DIR}"
        "${llama_SOURCE_DIR}/ggml/include"
        "${tokenizers_cpp_SOURCE_DIR}/include"
)
target_include_directories(${TARGET_RUNTIME} SYSTEM PRIVATE
    ${HTTPLIB_INCLUDE_DIRS} ${CPPZMQ_INCLUDE_DIRS}
    ${AVCODEC_INCLUDE_DIRS} ${AVFORMAT_INCLUDE_DIRS}
    ${AVUTIL_INCLUDE_DIRS} ${SWRESAMPLE_INCLUDE_DIRS}
)

target_link_libraries(
    ${TARGET_RUNTIME}
    PRIVATE
        OpenMP::OpenMP_CXX
        OpenSSL::Crypto
        PkgConfig::FFTW3
        cnpy-static
        ${SIMA_LMM_HEAP_LIBRARY}
        SimaRunner::mla
        opencv_imgproc
        opencv_imgcodecs
        ${AVCODEC_LIBRARIES}
        ${AVFORMAT_LIBRARIES}
        ${AVUTIL_LIBRARIES}
        ${SWRESAMPLE_LIBRARIES}
        ${SIMA_LMM_CPPZMQ_LIBRARIES}
        PkgConfig::JSONCPP
        msgpack-cxx
        minja
        tokenizers_c
        ${HTTPLIB_LIBRARY}
        llama
        PkgConfig::Readline
    PUBLIC
        opencv_core
        fmt::fmt
        spdlog::spdlog
        Eigen3::Eigen
        nlohmann_json::nlohmann_json
)
# Search project headers before the platform sysroot.
target_include_directories(${TARGET_RUNTIME} SYSTEM AFTER PRIVATE
    $<BUILD_INTERFACE:${SYSROOT}/usr/include/simaai>
    $<BUILD_INTERFACE:${SYSROOT}/usr/include>
)

if(SIMA_LMM_BUILD_PYTHON)
    nanobind_add_module(
        ${TARGET_BIND}
        NOMINSIZE
        LTO
        runtime/devkit/Binding.cpp
    )
    target_include_directories(${TARGET_BIND} PRIVATE runtime/src)
    # The binding exposes frontend classes; these headers remain private to it.
    target_include_directories(${TARGET_BIND} SYSTEM PRIVATE ${HTTPLIB_INCLUDE_DIRS} ${CPPZMQ_INCLUDE_DIRS})
    target_compile_options(${TARGET_BIND} PRIVATE ${HTTPLIB_CFLAGS_OTHER})
    target_link_libraries(
        ${TARGET_BIND}
        PRIVATE
        ${TARGET_RUNTIME}
        msgpack-cxx
    )
    set_target_properties(
        ${TARGET_BIND} PROPERTIES
        INSTALL_RPATH "\$ORIGIN;${CMAKE_INSTALL_FULL_LIBDIR}"
    )
endif()

if(SIMA_LMM_BUILD_PYTHON)
    install(
        TARGETS ${TARGET_BIND}
        LIBRARY DESTINATION ${SIMA_LMM_PYTHON_EXTENSION_INSTALL_DIR}
        COMPONENT cli
    )
endif()
install(
    TARGETS ${TARGET_RUNTIME}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT core
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} COMPONENT core
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT core
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
install(
    DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/sima_lmm/assets"
    DESTINATION ${CMAKE_INSTALL_DATADIR}/sima_lmm
    COMPONENT core
    PATTERN "__pycache__" EXCLUDE
)
install(
    DIRECTORY runtime/include/
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    COMPONENT dev
    FILES_MATCHING PATTERN "*.hpp"
)

configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/SimaLMMConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/SimaLMMConfig.cmake"
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/SimaLMM
)
configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/SimaLMMTargets.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/SimaLMMTargets.cmake"
    @ONLY
)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/SimaLMMConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)
install(
    FILES
        "${CMAKE_CURRENT_BINARY_DIR}/SimaLMMConfig.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/SimaLMMConfigVersion.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/SimaLMMTargets.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/SimaLMM
    COMPONENT dev
)

if(SIMA_LMM_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests/runtime)
endif()

if(SIMA_LMM_INSTALL_PYTHON_PACKAGE)
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/sima_lmm_VERSION"
"major: ${PROJECT_VERSION_MAJOR}
minor: ${PROJECT_VERSION_MINOR}
patch: ${PROJECT_VERSION_PATCH}
platform: \"${SIMA_LMM_PLATFORM_VERSION}\"
")

    install(
        FILES
            "${CMAKE_CURRENT_SOURCE_DIR}/sima_lmm/__init__.py"
            "${CMAKE_CURRENT_SOURCE_DIR}/sima_lmm/logging.py"
        DESTINATION ${SIMA_LMM_PYTHON_PACKAGE_INSTALL_DIR}
        COMPONENT cli
    )
    install(
        FILES "${CMAKE_CURRENT_BINARY_DIR}/sima_lmm_VERSION"
        DESTINATION ${SIMA_LMM_PYTHON_PACKAGE_INSTALL_DIR}
        RENAME VERSION
        COMPONENT cli
    )
    install(
        DIRECTORY runtime/devkit
        DESTINATION ${SIMA_LMM_PYTHON_PACKAGE_INSTALL_DIR}
        COMPONENT cli
        FILES_MATCHING PATTERN "*.py"
        PATTERN "__pycache__" EXCLUDE
    )

    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/llima"
"#!/usr/bin/python3
from sima_lmm.devkit.devkit_demo import main
if __name__ == \"__main__\":
    main()
")
    install(
        PROGRAMS "${CMAKE_CURRENT_BINARY_DIR}/llima"
        DESTINATION ${CMAKE_INSTALL_BINDIR}
        COMPONENT cli
    )
endif()

# ------------------------------------------------------------------------------
# CPack (DEB)
# ------------------------------------------------------------------------------

set(CPACK_PACKAGE_NAME "sima-lmm")
set(CPACK_PACKAGE_VENDOR "SiMa.ai")
set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "SiMa LMM runtime")
set(CPACK_PACKAGE_VERSION "${SIMA_LMM_PACKAGE_VERSION}")
set(CPACK_PACKAGE_CONTACT "SiMa.ai Build Team <build@sima.ai>")
set(CPACK_GENERATOR "DEB")
set(CPACK_COMPONENTS_ALL core dev cli)
set(CPACK_DEB_COMPONENT_INSTALL ON)
set(CPACK_DEBIAN_PACKAGE_MAINTAINER "SiMa.ai Build Team <build@sima.ai>")
set(CPACK_DEBIAN_PACKAGE_SECTION "libs")
set(CPACK_DEBIAN_PACKAGE_ARCHITECTURE "arm64")

set(CPACK_COMPONENT_CORE_DESCRIPTION
    "SiMa LMM shared C++ runtime library")
set(CPACK_COMPONENT_DEV_DESCRIPTION
    "SiMa LMM C++ development headers and CMake package")
set(CPACK_COMPONENT_CLI_DESCRIPTION
    "SiMa LMM Python runtime CLI")

set(CPACK_DEBIAN_CORE_PACKAGE_NAME "sima-lmm-core")
set(CPACK_DEBIAN_DEV_PACKAGE_NAME "sima-lmm-dev")
set(CPACK_DEBIAN_CLI_PACKAGE_NAME "sima-lmm-cli")

string(CONCAT CPACK_DEBIAN_CORE_PACKAGE_DEPENDS
    "simaai-runner (= ${SIMA_LMM_RUNNER_PACKAGE_VERSION}), "
    "simaai-heap (>= 3.0~), "
    "libcpp-httplib0.18, libfftw3-double3, "
    "libopencv-core410, libopencv-imgproc410, libopencv-imgcodecs410, "
    "libavcodec61, libavformat61, libavutil59, libswresample5, "
    "libzmq5, libssl3t64, libreadline8t64, libgomp1, "
    "libfmt10, libspdlog1.15, rsync")
string(CONCAT CPACK_DEBIAN_DEV_PACKAGE_DEPENDS
    "sima-lmm-core (= ${CPACK_PACKAGE_VERSION}), "
    "nlohmann-json3-dev (>= 3.11.2), libeigen3-dev, libfmt-dev, libspdlog-dev, "
    "libopencv-dev, libfftw3-dev")
set(CPACK_DEBIAN_CLI_PACKAGE_DEPENDS
    "sima-lmm-core (= ${CPACK_PACKAGE_VERSION}), python3")

set(CPACK_INSTALL_CMAKE_PROJECTS
    "${CMAKE_BINARY_DIR};${PROJECT_NAME};ALL;/"
)

include(CPack)
