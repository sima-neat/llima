add_test(runtime.attention_cache "./sima_lmm_attention_cache_test")
set_tests_properties(runtime.attention_cache PROPERTIES LABELS "devkit;runtime;unit" TIMEOUT 30)
add_test(runtime.eagle3_tree "./sima_lmm_eagle3_tree_test")
set_tests_properties(runtime.eagle3_tree PROPERTIES LABELS "devkit;runtime;unit" TIMEOUT 30)
add_test(runtime.embedding_offload "./sima_lmm_embedding_offload_test")
set_tests_properties(runtime.embedding_offload PROPERTIES LABELS "runtime;unit" TIMEOUT 30)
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
add_test(runtime.elf_port_order "./sima_lmm_elf_port_order_test")
set_tests_properties(runtime.elf_port_order PROPERTIES LABELS "devkit;runtime;unit" TIMEOUT 30)
add_test(runtime.program_filter "./sima_lmm_program_filter_test")
set_tests_properties(runtime.program_filter PROPERTIES LABELS "devkit;runtime;unit" TIMEOUT 30)
add_test(runtime.slice_extent "./sima_lmm_slice_extent_test")
set_tests_properties(runtime.slice_extent PROPERTIES LABELS "devkit;runtime;unit" TIMEOUT 30)
add_test(runtime.dmabuf_range "./sima_lmm_dmabuf_range_test")
set_tests_properties(runtime.dmabuf_range PROPERTIES LABELS "devkit;runtime;unit" TIMEOUT 30)
add_test(runtime.image_processor "./sima_lmm_image_processor_test")
set_tests_properties(runtime.image_processor PROPERTIES LABELS "devkit;runtime;unit" TIMEOUT 30)
add_test(runtime.action_host "./sima_lmm_action_host_test")
set_tests_properties(runtime.action_host PROPERTIES LABELS "devkit;runtime;unit" TIMEOUT 30)
add_test(runtime.action_golden "./sima_lmm_action_host_test" "--golden" "./data/action/tiny_pi05")
set_tests_properties(runtime.action_golden PROPERTIES LABELS "devkit;runtime;unit" TIMEOUT 30)
add_test(runtime.action_flow_source "./sima_lmm_action_host_test"
         "--flow-source" "./data/action/flow_source/worked_cases.json")
set_tests_properties(runtime.action_flow_source PROPERTIES LABELS "devkit;runtime;unit" TIMEOUT 30)
add_test(runtime.episode_memory "./sima_lmm_episode_memory_test")
set_tests_properties(runtime.episode_memory PROPERTIES LABELS "devkit;runtime;unit" TIMEOUT 30)
add_test(runtime.episode_memory_stage "./sima_lmm_episode_memory_stage_test")
set_tests_properties(runtime.episode_memory_stage PROPERTIES LABELS "devkit;runtime;unit" TIMEOUT 60)
add_test(runtime.cache_contexts "./sima_lmm_cache_contexts_test")
set_tests_properties(runtime.cache_contexts PROPERTIES LABELS "devkit;runtime;genai;long" RESOURCE_LOCK mla TIMEOUT 900)
add_test(runtime.outstanding_mla_jobs "./sima_lmm_outstanding_mla_jobs_test")
set_tests_properties(runtime.outstanding_mla_jobs PROPERTIES
    LABELS "devkit;runtime;mla;genai;long" RESOURCE_LOCK mla TIMEOUT 900)
