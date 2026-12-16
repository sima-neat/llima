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

find_package(Threads REQUIRED)
set(streamed_moe_dir "${runtime_dir}/src/language/streamed_moe")
add_executable(sima_lmm_streamed_moe_test StreamedMoeTest.cpp
    "${streamed_moe_dir}/ExpertCache.cpp" "${streamed_moe_dir}/ExpertPredictor.cpp"
    "${streamed_moe_dir}/ExpertReader.cpp" "${streamed_moe_dir}/ExpertRecords.cpp"
    "${streamed_moe_dir}/ExpertSlotPool.cpp" "${streamed_moe_dir}/NvmeExpertSource.cpp"
    "${streamed_moe_dir}/PcieExpertTransport.cpp" "${streamed_moe_dir}/StreamingSettings.cpp")
target_compile_features(sima_lmm_streamed_moe_test PRIVATE cxx_std_20)
target_include_directories(sima_lmm_streamed_moe_test PRIVATE "${test_support_dir}" "${runtime_dir}/src"
    "${runtime_dir}/include/sima_lmm" "${FMT_INCLUDE_DIR}" "${SPDLOG_INCLUDE_DIR}")
target_link_libraries(sima_lmm_streamed_moe_test PRIVATE Eigen3::Eigen nlohmann_json::nlohmann_json Threads::Threads
    ${CMAKE_DL_LIBS})
target_compile_definitions(sima_lmm_streamed_moe_test PRIVATE FMT_HEADER_ONLY SPDLOG_FMT_EXTERNAL)
add_test(NAME runtime.streamed_moe COMMAND sima_lmm_streamed_moe_test)
set_tests_properties(runtime.streamed_moe PROPERTIES LABELS "devkit;runtime;unit" TIMEOUT 60)

# Logic of the host PCIe expert server (tools/pcie_expert_server) against a fake data queue.
add_executable(sima_lmm_pcie_expert_server_test "${runtime_dir}/../tools/pcie_expert_server/ExpertServerTest.cpp")
target_compile_features(sima_lmm_pcie_expert_server_test PRIVATE cxx_std_20)
target_include_directories(sima_lmm_pcie_expert_server_test PRIVATE "${runtime_dir}/src")
target_link_libraries(sima_lmm_pcie_expert_server_test PRIVATE Threads::Threads)
add_test(NAME runtime.pcie_expert_server COMMAND sima_lmm_pcie_expert_server_test "${CMAKE_CURRENT_BINARY_DIR}")
set_tests_properties(runtime.pcie_expert_server PROPERTIES LABELS "runtime;unit" TIMEOUT 60)

add_executable(sima_lmm_image_token_merge_test ImageTokenMergeTest.cpp "${runtime_dir}/src/vlm/ImageTokenMerge.cpp")
target_compile_features(sima_lmm_image_token_merge_test PRIVATE cxx_std_20)
target_include_directories(sima_lmm_image_token_merge_test PRIVATE "${test_support_dir}" "${runtime_dir}/src")
target_link_libraries(sima_lmm_image_token_merge_test PRIVATE Eigen3::Eigen)
add_test(NAME runtime.image_token_merge COMMAND sima_lmm_image_token_merge_test)
set_tests_properties(runtime.image_token_merge PROPERTIES LABELS "devkit;runtime;unit" TIMEOUT 30)
