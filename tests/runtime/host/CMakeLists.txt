cmake_minimum_required(VERSION 3.20)
project(llima_runtime_host_tests LANGUAGES CXX)
enable_testing()

find_package(Eigen3 3.4 REQUIRED CONFIG)
find_package(nlohmann_json 3.11 REQUIRED CONFIG)
find_path(FMT_INCLUDE_DIR fmt/format.h REQUIRED)
find_path(SPDLOG_INCLUDE_DIR spdlog/spdlog.h REQUIRED)

set(runtime_dir "${CMAKE_CURRENT_LIST_DIR}/../../../runtime")
# TestSupport.hpp, shared with the runtime tests one level up.
set(test_support_dir "${CMAKE_CURRENT_LIST_DIR}/..")
add_executable(sima_lmm_attention_cache_test AttentionCacheTest.cpp
    "${runtime_dir}/src/language/speculative/Gemma4MtpHelpers.cpp")
target_compile_features(sima_lmm_attention_cache_test PRIVATE cxx_std_20)
target_include_directories(sima_lmm_attention_cache_test PRIVATE "${test_support_dir}"
    "${runtime_dir}/src" "${runtime_dir}/include/sima_lmm" "${FMT_INCLUDE_DIR}" "${SPDLOG_INCLUDE_DIR}")
target_link_libraries(sima_lmm_attention_cache_test PRIVATE Eigen3::Eigen nlohmann_json::nlohmann_json)
target_compile_definitions(sima_lmm_attention_cache_test PRIVATE FMT_HEADER_ONLY SPDLOG_FMT_EXTERNAL)
add_test(NAME runtime.attention_cache COMMAND sima_lmm_attention_cache_test)
set_tests_properties(runtime.attention_cache PROPERTIES LABELS "devkit;runtime;unit" TIMEOUT 30)

add_executable(sima_lmm_eagle3_tree_test Eagle3TreeTest.cpp)
target_compile_features(sima_lmm_eagle3_tree_test PRIVATE cxx_std_20)
target_include_directories(sima_lmm_eagle3_tree_test PRIVATE "${runtime_dir}/src")
target_link_libraries(sima_lmm_eagle3_tree_test PRIVATE Eigen3::Eigen)
add_test(NAME runtime.eagle3_tree COMMAND sima_lmm_eagle3_tree_test)
set_tests_properties(runtime.eagle3_tree PROPERTIES LABELS "devkit;runtime;unit" TIMEOUT 30)

add_executable(sima_lmm_cache_slots_test CacheSlotsTest.cpp)
target_compile_features(sima_lmm_cache_slots_test PRIVATE cxx_std_20)
target_include_directories(sima_lmm_cache_slots_test PRIVATE "${test_support_dir}"
    "${runtime_dir}/src" "${runtime_dir}/include/sima_lmm")
add_test(NAME runtime.cache_slots COMMAND sima_lmm_cache_slots_test)
set_tests_properties(runtime.cache_slots PROPERTIES LABELS "devkit;runtime;unit" TIMEOUT 30)

add_executable(sima_lmm_elf_port_order_test ElfPortOrderTest.cpp "${runtime_dir}/src/mla/ElfPortOrder.cpp")
target_compile_features(sima_lmm_elf_port_order_test PRIVATE cxx_std_20)
target_include_directories(sima_lmm_elf_port_order_test PRIVATE "${runtime_dir}/src" "${FMT_INCLUDE_DIR}")
target_compile_definitions(sima_lmm_elf_port_order_test PRIVATE FMT_HEADER_ONLY)
add_test(NAME runtime.elf_port_order COMMAND sima_lmm_elf_port_order_test)
set_tests_properties(runtime.elf_port_order PROPERTIES LABELS "devkit;runtime;unit" TIMEOUT 30)

add_executable(sima_lmm_program_filter_test ProgramFilterTest.cpp)
target_compile_features(sima_lmm_program_filter_test PRIVATE cxx_std_20)
target_include_directories(sima_lmm_program_filter_test PRIVATE "${test_support_dir}" "${runtime_dir}/src")
add_test(NAME runtime.program_filter COMMAND sima_lmm_program_filter_test)
set_tests_properties(runtime.program_filter PROPERTIES LABELS "devkit;runtime;unit" TIMEOUT 30)

add_executable(sima_lmm_slice_extent_test SliceExtentTest.cpp)
target_compile_features(sima_lmm_slice_extent_test PRIVATE cxx_std_20)
target_include_directories(sima_lmm_slice_extent_test PRIVATE "${test_support_dir}" "${runtime_dir}/src")
add_test(NAME runtime.slice_extent COMMAND sima_lmm_slice_extent_test)
set_tests_properties(runtime.slice_extent PROPERTIES LABELS "devkit;runtime;unit" TIMEOUT 30)

add_executable(sima_lmm_dmabuf_range_test DmaBufRangeTest.cpp)
target_compile_features(sima_lmm_dmabuf_range_test PRIVATE cxx_std_20)
target_include_directories(sima_lmm_dmabuf_range_test PRIVATE "${test_support_dir}" "${runtime_dir}/src")
add_test(NAME runtime.dmabuf_range COMMAND sima_lmm_dmabuf_range_test)
set_tests_properties(runtime.dmabuf_range PROPERTIES LABELS "devkit;runtime;unit" TIMEOUT 30)

find_path(OPENCV_INCLUDE_DIR opencv2/core/mat.hpp PATH_SUFFIXES opencv4 REQUIRED)
# Camera transforms are defined by separately rounded floating-point operations, and these loops are
# written to be vectorized.
set_source_files_properties("${runtime_dir}/src/vlm/CameraTransform.cpp" PROPERTIES COMPILE_OPTIONS "-ffp-contract=off;$<$<NOT:$<CONFIG:Debug>>:-O3>")
find_library(OPENCV_CORE_LIBRARY opencv_core REQUIRED)
find_library(OPENCV_IMGPROC_LIBRARY opencv_imgproc REQUIRED)
find_library(OPENCV_IMGCODECS_LIBRARY opencv_imgcodecs REQUIRED)
add_executable(sima_lmm_image_processor_test ImageProcessorTest.cpp "${runtime_dir}/src/vlm/ImageProcessor.cpp"
    "${runtime_dir}/src/vlm/CameraTransform.cpp")
target_compile_features(sima_lmm_image_processor_test PRIVATE cxx_std_20)
target_include_directories(sima_lmm_image_processor_test PRIVATE "${runtime_dir}/src" "${runtime_dir}/include/sima_lmm"
    "${FMT_INCLUDE_DIR}" "${OPENCV_INCLUDE_DIR}")
target_link_libraries(sima_lmm_image_processor_test PRIVATE Eigen3::Eigen ${OPENCV_CORE_LIBRARY} ${OPENCV_IMGPROC_LIBRARY}
    ${OPENCV_IMGCODECS_LIBRARY})
target_compile_definitions(sima_lmm_image_processor_test PRIVATE FMT_HEADER_ONLY)
add_test(NAME runtime.image_processor COMMAND sima_lmm_image_processor_test)
set_tests_properties(runtime.image_processor PROPERTIES LABELS "devkit;runtime;unit" TIMEOUT 30)
find_package(ZLIB REQUIRED)
set(action_host_sources
    "${runtime_dir}/../third_party/cnpy/cnpy.cpp"
    "${runtime_dir}/src/action/ActionConfig.cpp"
    "${runtime_dir}/src/action/ActionHost.cpp"
    "${runtime_dir}/src/action/CameraProcessors.cpp"
    "${runtime_dir}/src/action/ContractRecipe.cpp"
    "${runtime_dir}/src/action/Fixtures.cpp"
    "${runtime_dir}/src/action/EpisodeMemory.cpp"
    "${runtime_dir}/src/action/EpisodeMemoryStage.cpp"
    "${runtime_dir}/src/action/MemoryEncoderInputs.cpp"
    "${runtime_dir}/src/action/PolicyCheck.cpp"
    "${runtime_dir}/src/vlm/CameraTransform.cpp"
    "${runtime_dir}/src/vlm/ImageProcessor.cpp"
    "${runtime_dir}/src/vlm/ImageProcessorSettings.cpp"
    "${runtime_dir}/src/language/RopeUtils.cpp"
    "${runtime_dir}/src/package/FileProvider.cpp")
foreach(action_test sima_lmm_action_host_test sima_lmm_episode_memory_test sima_lmm_episode_memory_stage_test)
    if(action_test STREQUAL "sima_lmm_action_host_test")
        add_executable(${action_test} ActionHostTest.cpp ${action_host_sources})
    elseif(action_test STREQUAL "sima_lmm_episode_memory_test")
        add_executable(${action_test} EpisodeMemoryTest.cpp ${action_host_sources})
    else()
        add_executable(${action_test} EpisodeMemoryStageTest.cpp ${action_host_sources})
    endif()
    target_compile_features(${action_test} PRIVATE cxx_std_20)
    target_include_directories(${action_test} PRIVATE "${test_support_dir}"
        "${runtime_dir}/src" "${runtime_dir}/include/sima_lmm" "${runtime_dir}/../third_party/cnpy" "${FMT_INCLUDE_DIR}"
        "${OPENCV_INCLUDE_DIR}")
    target_link_libraries(${action_test} PRIVATE Eigen3::Eigen nlohmann_json::nlohmann_json ZLIB::ZLIB
        ${OPENCV_CORE_LIBRARY} ${OPENCV_IMGPROC_LIBRARY} ${OPENCV_IMGCODECS_LIBRARY})
    target_compile_definitions(${action_test} PRIVATE FMT_HEADER_ONLY)
endforeach()
add_test(NAME runtime.episode_memory COMMAND sima_lmm_episode_memory_test)
set_tests_properties(runtime.episode_memory PROPERTIES LABELS "devkit;runtime;unit" TIMEOUT 30)
# The decision checks of `llima run` on a compiled policy with memory and recorded episodes (a package whose
# fixtures.json envelope names "decisions"); runs when the package is given.
set(SIMA_LMM_ACTION_MEMORY_PACKAGE "" CACHE PATH "Compiled policy with memory and recorded episodes")
if(SIMA_LMM_ACTION_MEMORY_PACKAGE)
    add_test(NAME runtime.action_decisions_package
        COMMAND sima_lmm_episode_memory_test --package "${SIMA_LMM_ACTION_MEMORY_PACKAGE}")
    set_tests_properties(runtime.action_decisions_package PROPERTIES LABELS "devkit;runtime;unit" TIMEOUT 60)
endif()
add_test(NAME runtime.episode_memory_stage COMMAND sima_lmm_episode_memory_stage_test)
set_tests_properties(runtime.episode_memory_stage PROPERTIES LABELS "devkit;runtime;unit" TIMEOUT 60)
add_test(NAME runtime.action_host COMMAND sima_lmm_action_host_test)
set_tests_properties(runtime.action_host PROPERTIES LABELS "devkit;runtime;unit" TIMEOUT 30)
# The compile side writes this golden package (tests/compilation/unit/test_action_golden.py); the engine
# must accept the same files, so a format change fails on both sides.
add_test(NAME runtime.action_golden
    COMMAND sima_lmm_action_host_test --golden "${CMAKE_CURRENT_SOURCE_DIR}/../../data/action/tiny_pi05")
set_tests_properties(runtime.action_golden PROPERTIES LABELS "devkit;runtime;unit" TIMEOUT 30)
# The flow source's host math must equal the compile side's statement of it (conditioning.flow_start).
add_test(NAME runtime.action_flow_source
    COMMAND sima_lmm_action_host_test --flow-source
        "${CMAKE_CURRENT_SOURCE_DIR}/../../data/action/flow_source/worked_cases.json")
set_tests_properties(runtime.action_flow_source PROPERTIES LABELS "devkit;runtime;unit" TIMEOUT 30)
# The platform release the runtime target is compiled with (SIMA_LMM_PLATFORM_VERSION, read from
# deps/manifest.json in the top-level CMakeLists.txt) must be the manifest's and well formed.
if(DEFINED SIMA_LMM_PLATFORM_VERSION)
    add_test(NAME runtime.platform_version
        COMMAND sima_lmm_action_host_test --platform "${SIMA_LMM_PLATFORM_VERSION}"
            "${CMAKE_CURRENT_LIST_DIR}/../../../deps/manifest.json")
    set_tests_properties(runtime.platform_version PROPERTIES LABELS "devkit;runtime;unit" TIMEOUT 30)
endif()
add_executable(sima_lmm_relocation_layout_test RelocationLayoutTest.cpp)
target_compile_features(sima_lmm_relocation_layout_test PRIVATE cxx_std_20)
target_include_directories(sima_lmm_relocation_layout_test PRIVATE "${test_support_dir}" "${runtime_dir}/src")
add_test(NAME runtime.relocation_layout COMMAND sima_lmm_relocation_layout_test)
set_tests_properties(runtime.relocation_layout PROPERTIES LABELS "devkit;runtime;unit" TIMEOUT 30)

add_executable(sima_lmm_rope_tables_test RopeTablesTest.cpp "${runtime_dir}/src/language/RopeUtils.cpp")
target_compile_features(sima_lmm_rope_tables_test PRIVATE cxx_std_20)
target_include_directories(sima_lmm_rope_tables_test PRIVATE "${test_support_dir}"
    "${runtime_dir}/src" "${runtime_dir}/include/sima_lmm" "${FMT_INCLUDE_DIR}" "${SPDLOG_INCLUDE_DIR}")
target_link_libraries(sima_lmm_rope_tables_test PRIVATE Eigen3::Eigen nlohmann_json::nlohmann_json)
target_compile_definitions(sima_lmm_rope_tables_test PRIVATE FMT_HEADER_ONLY SPDLOG_FMT_EXTERNAL)
add_test(NAME runtime.rope_tables COMMAND sima_lmm_rope_tables_test)
set_tests_properties(runtime.rope_tables PROPERTIES LABELS "devkit;runtime;unit" TIMEOUT 30)
