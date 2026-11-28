add_executable(sima_lmm_embedding_offload_generation_test embedding_offload_generation_test.cpp)
target_link_libraries(sima_lmm_embedding_offload_generation_test PRIVATE sima_lmm_runtime)
add_executable(sima_lmm_embedding_offload_test embedding_offload_test.cpp
    "${PROJECT_SOURCE_DIR}/sima_lmm/devkit/cpp/embedding_offload.cpp")
target_include_directories(sima_lmm_embedding_offload_test PRIVATE "${PROJECT_SOURCE_DIR}/sima_lmm/devkit/cpp")
target_link_libraries(sima_lmm_embedding_offload_test PRIVATE OpenMP::OpenMP_CXX)
add_test(NAME runtime.embedding_offload COMMAND sima_lmm_embedding_offload_test)
set_tests_properties(runtime.embedding_offload PROPERTIES LABELS "runtime;unit" TIMEOUT 30)
add_test(NAME runtime.embedding_offload_generation COMMAND sima_lmm_embedding_offload_generation_test)
set_tests_properties(runtime.embedding_offload_generation PROPERTIES LABELS "devkit;runtime;genai;long" RESOURCE_LOCK mla TIMEOUT 900)

add_executable(
    sima_lmm_mla_rt_lifecycle_test
    mla_rt_lifecycle_test.cpp
)
add_executable(
    sima_lmm_text_generation_test
    text_generation_test.cpp
)
add_executable(
    sima_lmm_vision_generation_test
    vision_generation_test.cpp
)
add_executable(
    sima_lmm_asr_transcription_test
    asr_transcription_test.cpp
)
add_executable(
    sima_lmm_tool_call_parser_test
    tool_call_parser_test.cpp
)
add_executable(
    sima_lmm_reasoning_parser_test
    reasoning_parser_test.cpp
)
add_executable(
    sima_lmm_gemma4_mtp_helpers_test
    gemma4_mtp_helpers_test.cpp
)
add_executable(
    sima_lmm_gemma4_mtp_cache_test
    gemma4_mtp_cache_test.cpp
)
add_executable(
    sima_lmm_multi_resolution_test
    multi_resolution_test.cpp
)
target_link_libraries(sima_lmm_multi_resolution_test PRIVATE sima_lmm_runtime)
target_compile_options(sima_lmm_multi_resolution_test PRIVATE -UNDEBUG)
add_executable(
    sima_lmm_action_expert_test
    action_expert_test.cpp
)
target_link_libraries(sima_lmm_action_expert_test PRIVATE sima_lmm_runtime)
target_compile_options(sima_lmm_action_expert_test PRIVATE -UNDEBUG)
target_link_libraries(sima_lmm_gemma4_mtp_cache_test PRIVATE sima_lmm_runtime)
target_link_libraries(
    sima_lmm_mla_rt_lifecycle_test
    PRIVATE
        sima_lmm_runtime
)
target_link_libraries(
    sima_lmm_text_generation_test
    PRIVATE
        sima_lmm_runtime
)
target_link_libraries(
    sima_lmm_vision_generation_test
    PRIVATE
        sima_lmm_runtime
)
target_link_libraries(
    sima_lmm_asr_transcription_test
    PRIVATE
        sima_lmm_runtime
)
target_link_libraries(
    sima_lmm_tool_call_parser_test
    PRIVATE
        sima_lmm_runtime
)
target_link_libraries(
    sima_lmm_reasoning_parser_test
    PRIVATE
        sima_lmm_runtime
)
target_link_libraries(
    sima_lmm_gemma4_mtp_helpers_test
    PRIVATE
        sima_lmm_runtime
)
# Keep the parser assertions active in release/package builds.
target_compile_options(sima_lmm_reasoning_parser_test PRIVATE -UNDEBUG)
set_target_properties(
    sima_lmm_embedding_offload_generation_test
    sima_lmm_embedding_offload_test
    sima_lmm_mla_rt_lifecycle_test
    sima_lmm_text_generation_test
    sima_lmm_vision_generation_test
    sima_lmm_asr_transcription_test
    sima_lmm_tool_call_parser_test
    sima_lmm_reasoning_parser_test
    sima_lmm_gemma4_mtp_helpers_test
    sima_lmm_gemma4_mtp_cache_test
    sima_lmm_multi_resolution_test
    sima_lmm_action_expert_test
    PROPERTIES
        INSTALL_RPATH
            "$ORIGIN/../..;${CMAKE_INSTALL_FULL_LIBDIR}"
)

add_test(
    NAME runtime.mla_rt_lifecycle
    COMMAND "$<TARGET_FILE:sima_lmm_mla_rt_lifecycle_test>"
)
add_test(
    NAME runtime.text_generation
    COMMAND "$<TARGET_FILE:sima_lmm_text_generation_test>"
)
add_test(
    NAME runtime.vision_generation
    COMMAND "$<TARGET_FILE:sima_lmm_vision_generation_test>"
)
add_test(
    NAME runtime.asr_transcription
    COMMAND "$<TARGET_FILE:sima_lmm_asr_transcription_test>"
)
add_test(
    NAME runtime.tool_call_parser
    COMMAND
        "$<TARGET_FILE:sima_lmm_tool_call_parser_test>"
)
add_test(
    NAME runtime.reasoning_parser
    COMMAND
        "$<TARGET_FILE:sima_lmm_reasoning_parser_test>"
)
add_test(
    NAME runtime.gemma4_mtp_helpers
    COMMAND
        "$<TARGET_FILE:sima_lmm_gemma4_mtp_helpers_test>"
)
add_test(
    NAME runtime.multi_resolution
    COMMAND
        "$<TARGET_FILE:sima_lmm_multi_resolution_test>"
)
add_test(
    NAME runtime.action_expert
    COMMAND
        "$<TARGET_FILE:sima_lmm_action_expert_test>"
)
set_tests_properties(
    runtime.mla_rt_lifecycle
    PROPERTIES
        LABELS "devkit;runtime;mla;smoke"
        RESOURCE_LOCK mla
        TIMEOUT 30
)
set_tests_properties(
    runtime.text_generation
    PROPERTIES
        LABELS "devkit;runtime;mla;genai;llm;long"
        RESOURCE_LOCK mla
        TIMEOUT 900
)
set_tests_properties(
    runtime.vision_generation
    PROPERTIES
        LABELS "devkit;runtime;mla;genai;vlm;long"
        RESOURCE_LOCK mla
        TIMEOUT 900
)
set_tests_properties(
    runtime.asr_transcription
    PROPERTIES
        LABELS "devkit;runtime;mla;genai;asr;long"
        RESOURCE_LOCK mla
        TIMEOUT 900
)
set_tests_properties(
    runtime.tool_call_parser
    PROPERTIES
        LABELS "devkit;runtime;unit"
        TIMEOUT 30
)
set_tests_properties(
    runtime.reasoning_parser
    PROPERTIES
        LABELS "devkit;runtime;unit"
        TIMEOUT 30
)
set_tests_properties(
    runtime.gemma4_mtp_helpers
    PROPERTIES
        LABELS "devkit;runtime;unit;gemma4;speculative"
        TIMEOUT 30
)
set_tests_properties(
    runtime.multi_resolution
    PROPERTIES
        LABELS "devkit;runtime;unit;vlm"
        TIMEOUT 30
)
set_tests_properties(
    runtime.action_expert
    PROPERTIES
        LABELS "devkit;runtime;unit;vlm"
        TIMEOUT 30
)

install(
    TARGETS
        sima_lmm_embedding_offload_generation_test
        sima_lmm_embedding_offload_test
        sima_lmm_mla_rt_lifecycle_test
        sima_lmm_text_generation_test
        sima_lmm_vision_generation_test
        sima_lmm_asr_transcription_test
        sima_lmm_tool_call_parser_test
        sima_lmm_reasoning_parser_test
        sima_lmm_gemma4_mtp_helpers_test
        sima_lmm_gemma4_mtp_cache_test
        sima_lmm_multi_resolution_test
        sima_lmm_action_expert_test
    RUNTIME DESTINATION lib/sima-lmm/tests
    COMPONENT extras
)

install(
    FILES CTestTestfile.cmake
    DESTINATION lib/sima-lmm/tests
    COMPONENT extras
)

install(
    FILES
        CMakeLists.txt
        embedding_offload_generation_test.cpp
        embedding_offload_test.cpp
        "${PROJECT_SOURCE_DIR}/sima_lmm/devkit/cpp/embedding_offload.hpp"
        "${PROJECT_SOURCE_DIR}/sima_lmm/devkit/cpp/embedding_offload.cpp"
        asr_transcription_test.cpp
        mla_rt_lifecycle_test.cpp
        gemma4_mtp_helpers_test.cpp
        gemma4_mtp_cache_test.cpp
        pytest.ini
        runtime_test_utils.hpp
        test_cli_black_box.py
        test_http_black_box.py
        test_model_manager.py
        test_python_runtime_lifecycle.py
        test_zmq_black_box.py
        text_generation_test.cpp
        "${PROJECT_SOURCE_DIR}/sima_lmm/devkit/cpp/reasoning_parser.hpp"
        "${PROJECT_SOURCE_DIR}/sima_lmm/devkit/cpp/gemma4_mtp_helpers.hpp"
        reasoning_parser_test.cpp
        tool_call_parser_test.cpp
        vision_generation_test.cpp
    DESTINATION share/sima-lmm/tests/runtime
    COMPONENT extras
)

install(
    PROGRAMS
        prepare_genai_models.sh
        run_with_cancellation_cleanup.sh
    DESTINATION share/sima-lmm/tests/runtime
    COMPONENT extras
)

foreach(provider_test IN ITEMS file_provider file_provider_routing)
    add_executable(sima_lmm_${provider_test}_test ${provider_test}_test.cpp)
    target_include_directories(sima_lmm_${provider_test}_test PRIVATE "${PROJECT_SOURCE_DIR}/sima_lmm/devkit/cpp")
    target_link_libraries(sima_lmm_${provider_test}_test PRIVATE sima_lmm_runtime)
    add_test(NAME runtime.${provider_test} COMMAND sima_lmm_${provider_test}_test)
    set_tests_properties(runtime.${provider_test} PROPERTIES LABELS "devkit;runtime;provider" TIMEOUT 900)
    install(TARGETS sima_lmm_${provider_test}_test RUNTIME DESTINATION lib/sima-lmm/tests COMPONENT extras)
endforeach()
set_tests_properties(runtime.file_provider_routing PROPERTIES LABELS "devkit;runtime;long" RESOURCE_LOCK mla)
install(FILES file_provider_test.cpp file_provider_routing_test.cpp
    DESTINATION share/sima-lmm/tests/runtime COMPONENT extras)
