add_test(runtime.attention_cache "./sima_lmm_attention_cache_test")
set_tests_properties(runtime.attention_cache PROPERTIES LABELS "devkit;runtime;unit" TIMEOUT 30)
add_test(runtime.eagle3_tree "./sima_lmm_eagle3_tree_test")
set_tests_properties(runtime.eagle3_tree PROPERTIES LABELS "devkit;runtime;unit" TIMEOUT 30)
add_test(runtime.embedding_offload "./sima_lmm_embedding_offload_test")
set_tests_properties(runtime.embedding_offload PROPERTIES LABELS "runtime;unit" TIMEOUT 30)
add_test(runtime.audio_generation "./sima_lmm_audio_generation_test")
set_tests_properties(runtime.audio_generation PROPERTIES LABELS "devkit;runtime;unit;audio" TIMEOUT 30)
add_test(runtime.embedding_offload_generation "./sima_lmm_embedding_offload_generation_test")
set_tests_properties(runtime.embedding_offload_generation PROPERTIES LABELS "devkit;runtime;genai;long" RESOURCE_LOCK mla TIMEOUT 900)

add_test(
    runtime.mla_rt_lifecycle
    "./sima_lmm_mla_rt_lifecycle_test"
)
set_tests_properties(
    runtime.mla_rt_lifecycle
    PROPERTIES
        LABELS "devkit;runtime;mla;smoke"
        RESOURCE_LOCK mla
        TIMEOUT 30
)

add_test(
    runtime.text_generation
    "./sima_lmm_text_generation_test"
)
set_tests_properties(
    runtime.text_generation
    PROPERTIES
        LABELS "devkit;runtime;mla;genai;llm;long"
        RESOURCE_LOCK mla
        TIMEOUT 900
)

add_test(
    runtime.vision_generation
    "./sima_lmm_vision_generation_test"
)
set_tests_properties(
    runtime.vision_generation
    PROPERTIES
        LABELS "devkit;runtime;mla;genai;vlm;long"
        RESOURCE_LOCK mla
        TIMEOUT 900
)

add_test(
    runtime.asr_transcription
    "./sima_lmm_asr_transcription_test"
)
set_tests_properties(
    runtime.asr_transcription
    PROPERTIES
        LABELS "devkit;runtime;mla;genai;asr;long"
        RESOURCE_LOCK mla
        TIMEOUT 900
)

add_test(
    runtime.tool_call_parser
    "./sima_lmm_tool_call_parser_test"
)
set_tests_properties(
    runtime.tool_call_parser
    PROPERTIES
        LABELS "devkit;runtime;unit"
        TIMEOUT 30
)

add_test(
    runtime.reasoning_parser
    "./sima_lmm_reasoning_parser_test"
)
set_tests_properties(
    runtime.reasoning_parser
    PROPERTIES
        LABELS "devkit;runtime;unit"
        TIMEOUT 30
)

add_test(runtime.gemma4_audio_preprocessing "./sima_lmm_gemma4_audio_preprocessing_test")
set_tests_properties(runtime.gemma4_audio_preprocessing PROPERTIES LABELS "devkit;runtime;gemma4" TIMEOUT 30)
add_test(
    runtime.gemma4_mtp_helpers
    "./sima_lmm_gemma4_mtp_helpers_test"
)
set_tests_properties(
    runtime.gemma4_mtp_helpers
    PROPERTIES
        LABELS "devkit;runtime;unit;gemma4;speculative"
        TIMEOUT 30
)
add_test(runtime.file_provider "./sima_lmm_file_provider_test")
set_tests_properties(runtime.file_provider PROPERTIES LABELS "devkit;runtime;provider" TIMEOUT 30)
add_test(runtime.file_provider_routing "./sima_lmm_file_provider_routing_test")
set_tests_properties(runtime.file_provider_routing PROPERTIES LABELS "devkit;runtime;long" RESOURCE_LOCK mla TIMEOUT 900)

add_test(runtime.request_lifecycle "./sima_lmm_request_lifecycle_test")
set_tests_properties(runtime.request_lifecycle PROPERTIES LABELS "devkit;runtime;unit" TIMEOUT 30)
add_test(runtime.request_generation "./sima_lmm_request_generation_test")
set_tests_properties(runtime.request_generation PROPERTIES LABELS "devkit;runtime;genai;long" RESOURCE_LOCK mla TIMEOUT 900)
foreach(method IN ITEMS eagle3 dflash gemma4_mtp)
    add_test(runtime.speculative_request_generation.${method} "/usr/bin/python3" "./run_speculative_generation_test.py"
             "./sima_lmm_request_generation_test" "${method}")
    set_tests_properties(runtime.speculative_request_generation.${method} PROPERTIES
        LABELS "devkit;runtime;genai;speculative;long" RESOURCE_LOCK mla TIMEOUT 900 SKIP_RETURN_CODE 77)
endforeach()
add_test(runtime.gemma4_mtp_cache "/usr/bin/python3" "./run_speculative_generation_test.py"
         "./sima_lmm_gemma4_mtp_cache_test" gemma4_mtp --skip-direct-pair)
set_tests_properties(runtime.gemma4_mtp_cache PROPERTIES
    LABELS "devkit;runtime;genai;speculative;long" RESOURCE_LOCK mla TIMEOUT 900 SKIP_RETURN_CODE 77)
add_test(runtime.lora_adapter "./sima_lmm_lora_adapter_test")
set_tests_properties(runtime.lora_adapter PROPERTIES LABELS "devkit;runtime;genai;lora" RESOURCE_LOCK mla TIMEOUT 600)
add_test(runtime.lora_adapter.switching "./sima_lmm_lora_adapter_test" "adapter_a" "adapter_b")
set_tests_properties(runtime.lora_adapter.switching PROPERTIES
    LABELS "devkit;runtime;genai;lora" RESOURCE_LOCK mla TIMEOUT 900)
add_test(runtime.program_lifetime "./sima_lmm_runtime_program_lifetime_test")
set_tests_properties(runtime.program_lifetime PROPERTIES LABELS "devkit;runtime" RESOURCE_LOCK mla TIMEOUT 120)

add_test(runtime.cache_slots "./sima_lmm_cache_slots_test")
set_tests_properties(runtime.cache_slots PROPERTIES LABELS "devkit;runtime;unit" TIMEOUT 30)
add_test(runtime.relocation_layout "./sima_lmm_relocation_layout_test")
set_tests_properties(runtime.relocation_layout PROPERTIES LABELS "devkit;runtime;unit" TIMEOUT 30)
add_test(runtime.rope_tables "./sima_lmm_rope_tables_test")
set_tests_properties(runtime.rope_tables PROPERTIES LABELS "devkit;runtime;unit" TIMEOUT 30)
add_test(runtime.cache_contexts "./sima_lmm_cache_contexts_test")
set_tests_properties(runtime.cache_contexts PROPERTIES LABELS "devkit;runtime;genai;long" RESOURCE_LOCK mla TIMEOUT 900)
add_test(runtime.outstanding_mla_jobs "./sima_lmm_outstanding_mla_jobs_test")
set_tests_properties(runtime.outstanding_mla_jobs PROPERTIES
    LABELS "devkit;runtime;mla;genai;long" RESOURCE_LOCK mla TIMEOUT 900)

add_test(runtime.lfm_audio.lfm25 "/usr/bin/python3" "./run_lfm_audio_test.py"
         "./sima_lmm_audio_model_test" lfm25)
set_tests_properties(runtime.lfm_audio.lfm25 PROPERTIES
    LABELS "devkit;runtime;mla;genai;audio;long" RESOURCE_LOCK mla TIMEOUT 900)

add_test(runtime.lfm_audio.lfm3 "/usr/bin/python3" "./run_lfm_audio_test.py"
         "./sima_lmm_audio_model_test" lfm3)
set_tests_properties(runtime.lfm_audio.lfm3 PROPERTIES
    LABELS "devkit;runtime;mla;genai;audio;long" RESOURCE_LOCK mla TIMEOUT 900)

add_test(runtime.audio_settings "${CMAKE_CURRENT_LIST_DIR}/sima_lmm_audio_settings_test")
set_tests_properties(runtime.audio_settings PROPERTIES LABELS "devkit;runtime;unit;audio" TIMEOUT 30)
add_test(runtime.mla_environment "${CMAKE_CURRENT_LIST_DIR}/sima_lmm_mla_environment_test")
set_tests_properties(runtime.mla_environment PROPERTIES LABELS "devkit;runtime;unit" TIMEOUT 30)
