# These are internal runtime tests; private headers are never exported to consumers.
include_directories("${PROJECT_SOURCE_DIR}/runtime/src")
add_subdirectory(host)
find_package(Threads REQUIRED)
install(TARGETS sima_lmm_attention_cache_test RUNTIME DESTINATION lib/sima-lmm/tests COMPONENT extras)
install(TARGETS sima_lmm_eagle3_tree_test RUNTIME DESTINATION lib/sima-lmm/tests COMPONENT extras)
install(TARGETS sima_lmm_cache_slots_test RUNTIME DESTINATION lib/sima-lmm/tests COMPONENT extras)
install(TARGETS sima_lmm_relocation_layout_test RUNTIME DESTINATION lib/sima-lmm/tests COMPONENT extras)
install(TARGETS sima_lmm_rope_tables_test RUNTIME DESTINATION lib/sima-lmm/tests COMPONENT extras)
install(TARGETS sima_lmm_audio_settings_test sima_lmm_mla_environment_test
    RUNTIME DESTINATION lib/sima-lmm/tests COMPONENT extras)


add_executable(sima_lmm_audio_generation_test AudioGenerationTest.cpp
    "${PROJECT_SOURCE_DIR}/runtime/src/language/AudioGeneration.cpp")
target_link_libraries(sima_lmm_audio_generation_test PRIVATE PkgConfig::FFTW3 Threads::Threads)
target_compile_options(sima_lmm_audio_generation_test PRIVATE -UNDEBUG)
add_test(NAME runtime.audio_generation COMMAND sima_lmm_audio_generation_test)
set_tests_properties(runtime.audio_generation PROPERTIES LABELS "devkit;runtime;unit;audio" TIMEOUT 30)
add_executable(sima_lmm_lfm2_audio_smoke Lfm2AudioSmoke.cpp)
add_executable(sima_lmm_lfm2_audio_prefill_test Lfm2AudioPrefillTest.cpp)
add_executable(sima_lmm_audio_component_test AudioComponentTest.cpp)
add_executable(sima_lmm_audio_model_test AudioModelTest.cpp)
foreach(audio_test IN ITEMS sima_lmm_lfm2_audio_smoke sima_lmm_lfm2_audio_prefill_test sima_lmm_audio_component_test sima_lmm_audio_model_test)
    target_link_libraries(${audio_test} PRIVATE sima_lmm_runtime)
    set_target_properties(${audio_test} PROPERTIES INSTALL_RPATH "$ORIGIN/../..;${CMAKE_INSTALL_FULL_LIBDIR}")
endforeach()
add_test(NAME runtime.lfm_audio.lfm25
    COMMAND /usr/bin/python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_lfm_audio_test.py
            $<TARGET_FILE:sima_lmm_audio_model_test> lfm25)
set_tests_properties(runtime.lfm_audio.lfm25 PROPERTIES
    LABELS "devkit;runtime;mla;genai;audio;long" RESOURCE_LOCK mla TIMEOUT 900)
add_test(NAME runtime.lfm_audio.lfm3
    COMMAND /usr/bin/python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_lfm_audio_test.py
            $<TARGET_FILE:sima_lmm_audio_model_test> lfm3)
set_tests_properties(runtime.lfm_audio.lfm3 PROPERTIES
    LABELS "devkit;runtime;mla;genai;audio;long" RESOURCE_LOCK mla TIMEOUT 900)
install(FILES prepare_lfm_audio_models.py run_lfm_audio_test.py lfm_audio_models.json
    DESTINATION lib/sima-lmm/tests COMPONENT extras)

add_executable(sima_lmm_embedding_offload_generation_test EmbeddingOffloadGenerationTest.cpp)
target_link_libraries(sima_lmm_embedding_offload_generation_test PRIVATE sima_lmm_runtime)
add_executable(sima_lmm_embedding_offload_test EmbeddingOffloadTest.cpp
    "${PROJECT_SOURCE_DIR}/runtime/src/language/EmbeddingOffload.cpp")
target_include_directories(sima_lmm_embedding_offload_test PRIVATE "${PROJECT_SOURCE_DIR}/runtime/src")
target_link_libraries(sima_lmm_embedding_offload_test PRIVATE OpenMP::OpenMP_CXX)
add_test(NAME runtime.embedding_offload COMMAND sima_lmm_embedding_offload_test)
set_tests_properties(runtime.embedding_offload PROPERTIES LABELS "runtime;unit" TIMEOUT 30)
add_test(NAME runtime.embedding_offload_generation COMMAND sima_lmm_embedding_offload_generation_test)
set_tests_properties(runtime.embedding_offload_generation PROPERTIES LABELS "devkit;runtime;genai;long" RESOURCE_LOCK mla TIMEOUT 900)

add_executable(
    sima_lmm_mla_rt_lifecycle_test
    MlaRtLifecycleTest.cpp
)
add_executable(
    sima_lmm_text_generation_test
    TextGenerationTest.cpp
)
add_executable(
    sima_lmm_vision_generation_test
    VisionGenerationTest.cpp
)
add_executable(
    sima_lmm_asr_transcription_test
    AsrTranscriptionTest.cpp
)
add_executable(
    sima_lmm_tool_call_parser_test
    ToolCallParserTest.cpp
)
add_executable(
    sima_lmm_reasoning_parser_test
    ReasoningParserTest.cpp
)
add_executable(sima_lmm_gemma4_audio_preprocessing_test Gemma4AudioPreprocessingTest.cpp)
target_link_libraries(sima_lmm_gemma4_audio_preprocessing_test PRIVATE sima_lmm_runtime)
add_test(NAME runtime.gemma4_audio_preprocessing COMMAND sima_lmm_gemma4_audio_preprocessing_test)
set_tests_properties(runtime.gemma4_audio_preprocessing PROPERTIES LABELS "devkit;runtime;gemma4" TIMEOUT 30)

add_executable(
    sima_lmm_gemma4_mtp_helpers_test
    Gemma4MtpHelpersTest.cpp
)
target_include_directories(sima_lmm_gemma4_mtp_helpers_test PRIVATE "${PROJECT_SOURCE_DIR}/runtime/src")
add_executable(
    sima_lmm_gemma4_mtp_cache_test
    Gemma4MtpCacheTest.cpp
)
target_include_directories(sima_lmm_gemma4_mtp_cache_test PRIVATE "${PROJECT_SOURCE_DIR}/runtime/src")
target_link_libraries(sima_lmm_gemma4_mtp_cache_test PRIVATE sima_lmm_runtime minja)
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
        opencv_imgproc
        opencv_imgcodecs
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
    sima_lmm_gemma4_audio_preprocessing_test
    sima_lmm_gemma4_mtp_helpers_test
    sima_lmm_gemma4_mtp_cache_test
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

install(
    TARGETS
        sima_lmm_audio_generation_test
        sima_lmm_lfm2_audio_smoke
        sima_lmm_lfm2_audio_prefill_test
        sima_lmm_audio_component_test
        sima_lmm_audio_model_test
        sima_lmm_embedding_offload_generation_test
        sima_lmm_embedding_offload_test
        sima_lmm_mla_rt_lifecycle_test
        sima_lmm_text_generation_test
        sima_lmm_vision_generation_test
        sima_lmm_asr_transcription_test
        sima_lmm_tool_call_parser_test
        sima_lmm_reasoning_parser_test
        sima_lmm_gemma4_audio_preprocessing_test
        sima_lmm_gemma4_mtp_helpers_test
        sima_lmm_gemma4_mtp_cache_test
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
        AudioGenerationTest.cpp
        AudioComponentTest.cpp
        AudioModelTest.cpp
        AudioTestUtils.hpp
        Lfm2AudioSmoke.cpp
        Lfm2AudioPrefillTest.cpp
        EmbeddingOffloadGenerationTest.cpp
        EmbeddingOffloadTest.cpp
        "${PROJECT_SOURCE_DIR}/runtime/src/language/EmbeddingOffload.hpp"
        "${PROJECT_SOURCE_DIR}/runtime/src/language/EmbeddingOffload.cpp"
        AsrTranscriptionTest.cpp
        MlaRtLifecycleTest.cpp
        Gemma4AudioPreprocessingTest.cpp
        Gemma4MtpHelpersTest.cpp
        Gemma4MtpCacheTest.cpp
        LanguageModelTestAccess.hpp
        pytest.ini
        RuntimeTestUtils.hpp
        TestSupport.hpp
        test_cli_black_box.py
        test_http_black_box.py
        test_model_manager.py
        test_python_runtime_lifecycle.py
        test_zmq_black_box.py
        TextGenerationTest.cpp
        "${PROJECT_SOURCE_DIR}/runtime/include/sima_lmm/ReasoningParser.hpp"
        "${PROJECT_SOURCE_DIR}/runtime/src/language/speculative/Gemma4MtpHelpers.hpp"
        "${PROJECT_SOURCE_DIR}/runtime/src/language/AttentionCache.hpp"
        ReasoningParserTest.cpp
        ToolCallParserTest.cpp
        VisionGenerationTest.cpp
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

set(provider_tests file_provider file_provider_routing)
set(provider_test_sources FileProviderTest.cpp FileProviderRoutingTest.cpp)
foreach(provider_test provider_test_source IN ZIP_LISTS provider_tests provider_test_sources)
    add_executable(sima_lmm_${provider_test}_test ${provider_test_source})
    target_link_libraries(sima_lmm_${provider_test}_test PRIVATE sima_lmm_runtime)
    add_test(NAME runtime.${provider_test} COMMAND sima_lmm_${provider_test}_test)
    set_tests_properties(runtime.${provider_test} PROPERTIES LABELS "devkit;runtime;provider" TIMEOUT 900)
    install(TARGETS sima_lmm_${provider_test}_test RUNTIME DESTINATION lib/sima-lmm/tests COMPONENT extras)
endforeach()
set_tests_properties(runtime.file_provider PROPERTIES TIMEOUT 30)
set_tests_properties(runtime.file_provider_routing PROPERTIES LABELS "devkit;runtime;long" RESOURCE_LOCK mla)
install(FILES FileProviderTest.cpp FileProviderRoutingTest.cpp
    DESTINATION share/sima-lmm/tests/runtime COMPONENT extras)

add_executable(sima_lmm_request_lifecycle_test RequestLifecycleTest.cpp)
target_include_directories(sima_lmm_request_lifecycle_test PRIVATE "${PROJECT_SOURCE_DIR}/runtime/src")
target_link_libraries(sima_lmm_request_lifecycle_test PRIVATE sima_lmm_runtime)
set_target_properties(sima_lmm_request_lifecycle_test PROPERTIES INSTALL_RPATH "$ORIGIN/../..;${CMAKE_INSTALL_FULL_LIBDIR}")
add_test(NAME runtime.request_lifecycle COMMAND sima_lmm_request_lifecycle_test)
set_tests_properties(runtime.request_lifecycle PROPERTIES LABELS "devkit;runtime;unit" TIMEOUT 30)
install(TARGETS sima_lmm_request_lifecycle_test RUNTIME DESTINATION lib/sima-lmm/tests COMPONENT extras)
install(FILES RequestLifecycleTest.cpp DESTINATION share/sima-lmm/tests/runtime COMPONENT extras)

add_executable(sima_lmm_request_generation_test RequestGenerationTest.cpp)
target_include_directories(sima_lmm_request_generation_test PRIVATE "${PROJECT_SOURCE_DIR}/runtime/src")
target_link_libraries(sima_lmm_request_generation_test PRIVATE sima_lmm_runtime minja)
set_target_properties(sima_lmm_request_generation_test PROPERTIES INSTALL_RPATH "$ORIGIN/../..;${CMAKE_INSTALL_FULL_LIBDIR}")
add_test(NAME runtime.request_generation COMMAND sima_lmm_request_generation_test)
set_tests_properties(runtime.request_generation PROPERTIES LABELS "devkit;runtime;genai;long" RESOURCE_LOCK mla TIMEOUT 900)
foreach(method IN ITEMS eagle3 dflash gemma4_mtp)
    add_test(NAME runtime.speculative_request_generation.${method}
        COMMAND /usr/bin/python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_speculative_generation_test.py
                $<TARGET_FILE:sima_lmm_request_generation_test> ${method})
    set_tests_properties(runtime.speculative_request_generation.${method} PROPERTIES
        LABELS "devkit;runtime;genai;speculative;long" RESOURCE_LOCK mla TIMEOUT 900 SKIP_RETURN_CODE 77)
endforeach()
add_test(NAME runtime.gemma4_mtp_cache
    COMMAND /usr/bin/python3 ${CMAKE_CURRENT_SOURCE_DIR}/run_speculative_generation_test.py
            $<TARGET_FILE:sima_lmm_gemma4_mtp_cache_test> gemma4_mtp --skip-direct-pair)
set_tests_properties(runtime.gemma4_mtp_cache PROPERTIES
    LABELS "devkit;runtime;genai;speculative;long" RESOURCE_LOCK mla TIMEOUT 900 SKIP_RETURN_CODE 77)
install(FILES run_speculative_generation_test.py DESTINATION lib/sima-lmm/tests COMPONENT extras)
install(TARGETS sima_lmm_request_generation_test RUNTIME DESTINATION lib/sima-lmm/tests COMPONENT extras)
install(FILES RequestGenerationTest.cpp DESTINATION share/sima-lmm/tests/runtime COMPONENT extras)

add_executable(sima_lmm_lora_adapter_test LoraAdapterTest.cpp)
target_include_directories(sima_lmm_lora_adapter_test PRIVATE "${PROJECT_SOURCE_DIR}/runtime/src" "${cnpy_SOURCE_DIR}")
target_link_libraries(sima_lmm_lora_adapter_test PRIVATE sima_lmm_runtime cnpy-static SimaRunner::mla)
set_target_properties(sima_lmm_lora_adapter_test PROPERTIES
    INSTALL_RPATH "$ORIGIN/../..;${CMAKE_INSTALL_FULL_LIBDIR};${CMAKE_INSTALL_FULL_LIBDIR}/neat/runtime")
add_test(NAME runtime.lora_adapter COMMAND sima_lmm_lora_adapter_test)
set_tests_properties(runtime.lora_adapter PROPERTIES LABELS "devkit;runtime;genai;lora" RESOURCE_LOCK mla TIMEOUT 600)
add_test(NAME runtime.lora_adapter.switching COMMAND sima_lmm_lora_adapter_test adapter_a adapter_b)
set_tests_properties(runtime.lora_adapter.switching PROPERTIES
    LABELS "devkit;runtime;genai;lora" RESOURCE_LOCK mla TIMEOUT 900)
install(TARGETS sima_lmm_lora_adapter_test RUNTIME DESTINATION lib/sima-lmm/tests COMPONENT extras)

# This regression uses a private header, so only its binary is shipped in extras.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/RuntimeProgramLifetimeTest.cpp")
    add_executable(sima_lmm_runtime_program_lifetime_test RuntimeProgramLifetimeTest.cpp)
    target_include_directories(sima_lmm_runtime_program_lifetime_test PRIVATE "${PROJECT_SOURCE_DIR}/runtime/src")
    target_link_libraries(sima_lmm_runtime_program_lifetime_test PRIVATE sima_lmm_runtime SimaRunner::mla)
    set_target_properties(sima_lmm_runtime_program_lifetime_test PROPERTIES
        INSTALL_RPATH "$ORIGIN/../..;${CMAKE_INSTALL_FULL_LIBDIR};${CMAKE_INSTALL_FULL_LIBDIR}/neat/runtime")
    add_test(NAME runtime.program_lifetime COMMAND sima_lmm_runtime_program_lifetime_test)
    set_tests_properties(runtime.program_lifetime PROPERTIES LABELS "devkit;runtime" RESOURCE_LOCK mla TIMEOUT 120)
    install(TARGETS sima_lmm_runtime_program_lifetime_test RUNTIME DESTINATION lib/sima-lmm/tests COMPONENT extras)
endif()

add_executable(sima_lmm_cache_contexts_test CacheContextsTest.cpp)
target_link_libraries(sima_lmm_cache_contexts_test PRIVATE sima_lmm_runtime)
set_target_properties(sima_lmm_cache_contexts_test PROPERTIES INSTALL_RPATH "$ORIGIN/../..;${CMAKE_INSTALL_FULL_LIBDIR}")
add_test(NAME runtime.cache_contexts COMMAND sima_lmm_cache_contexts_test)
set_tests_properties(runtime.cache_contexts PROPERTIES LABELS "devkit;runtime;genai;long" RESOURCE_LOCK mla TIMEOUT 900)
install(TARGETS sima_lmm_cache_contexts_test RUNTIME DESTINATION lib/sima-lmm/tests COMPONENT extras)
install(FILES CacheContextsTest.cpp DESTINATION share/sima-lmm/tests/runtime COMPONENT extras)

add_executable(sima_lmm_outstanding_mla_jobs_test OutstandingMlaJobsTest.cpp)
target_link_libraries(sima_lmm_outstanding_mla_jobs_test PRIVATE sima_lmm_runtime SimaRunner::mla)
# Runner reaches the test's MLA-RT wrappers only if the executable exports them.
set_target_properties(sima_lmm_outstanding_mla_jobs_test PROPERTIES
    ENABLE_EXPORTS ON
    INSTALL_RPATH "$ORIGIN/../..;${CMAKE_INSTALL_FULL_LIBDIR};${CMAKE_INSTALL_FULL_LIBDIR}/neat/runtime")
add_test(NAME runtime.outstanding_mla_jobs COMMAND sima_lmm_outstanding_mla_jobs_test)
set_tests_properties(runtime.outstanding_mla_jobs PROPERTIES
    LABELS "devkit;runtime;mla;genai;long" RESOURCE_LOCK mla TIMEOUT 900)
install(TARGETS sima_lmm_outstanding_mla_jobs_test RUNTIME DESTINATION lib/sima-lmm/tests COMPONENT extras)
install(FILES OutstandingMlaJobsTest.cpp DESTINATION share/sima-lmm/tests/runtime COMPONENT extras)
