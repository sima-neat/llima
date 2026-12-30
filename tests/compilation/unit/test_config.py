import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sima_lmm.config.vlm_config import (
    AttentionBlockConfig,
    LanguageModelConfig,
    ModelFormat,
    PipelineConfig,
    SPECULATIVE_BUDGET,
    SpeculativeDecodingMethod,
    VlmArchType,
    VlmConfig,
    group_cache_model_indices,
    single_cache_model_indices,
)
from sima_lmm.config.layer_id import LayerID
from sima_lmm.model import FileGenPrecision
from sima_lmm.config.whisper_config import WhisperConfig
from sima_lmm.host.configuration_helper import _encode_layer_id, read_configuration_file
from sima_lmm.model import VisionLanguageModel, vision_language_model
from sima_lmm.model.language_model import LanguageModel


pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]

REFERENCE_CONFIGS_PATH = (
    Path(__file__).parents[1] / "configuration" / "references"
)


def _load_reference_config(filename: str) -> VlmConfig:
    config = json.loads((REFERENCE_CONFIGS_PATH / filename).read_text())
    return VlmConfig.load(config)


def _layer_indices(config: VlmConfig, part: str) -> list[int]:
    return [layer.part_idx for layer in config.get_layer_ids() if layer.part == part]


def test_attention_config_preserves_positional_arguments():
    attention = AttentionBlockConfig(8, 2, 64, None, True, 1024)
    assert attention.swa_enable is True
    assert attention.sliding_window == 1024
    assert attention.sliding_num_key_value_heads is None


def test_language_model_config_preserves_positional_softcaps():
    cfg = _load_reference_config("gemma2_vlm_config.json").lm_cfg
    model = LanguageModelConfig(
        cfg.model_type, cfg.data_type, cfg.arch, cfg.token_cfg, cfg.rope_cfg, cfg.attn_cfg,
        cfg.mlp_cfg, cfg.moe_cfg, cfg.hidden_size, cfg.num_hidden_layers, cfg.rms_norm_eps,
        cfg.rms_norm_unit_offset, cfg.layer_types, 0, 0, False, 50.0, 30.0,
    )
    assert model.attn_logit_softcapping == 50.0
    assert model.final_logit_softcapping == 30.0
    assert model.attention_k_eq_v is False


def test_whisper_finds_generation_config_in_cache_root(tmp_path):
    snapshot_path = tmp_path / "snapshots" / "revision"
    snapshot_path.mkdir(parents=True)
    generation_config = {
        "lang_to_id": {
            "<|en|>": 50259,
            "<|de|>": 50261,
        }
    }
    (snapshot_path / "generation_config.json").write_text(
        json.dumps(generation_config), encoding="utf-8"
    )

    config = WhisperConfig.from_hf_config(
        str(tmp_path), {
            "architectures": ["WhisperForConditionalGeneration"],
            "activation_function": "gelu",
        }
    )

    assert config.num_languages == 2
    assert config.activation_function == "gelu_pytorch_tanh"


@pytest.mark.parametrize(
    ("model_suppress_tokens", "generation_config", "expected_suppress_tokens"),
    [
        ([1], {"suppress_tokens": [2, 3]}, [2, 3]),
        ([1], {}, [1]),
        (None, {"suppress_tokens": [2, 3]}, [2, 3]),
        (None, {}, []),
        ([1], {"suppress_tokens": None}, []),
    ],
)
def test_whisper_resolves_suppress_tokens_from_generation_config(
    tmp_path,
    model_suppress_tokens,
    generation_config,
    expected_suppress_tokens,
):
    (tmp_path / "generation_config.json").write_text(
        json.dumps(generation_config), encoding="utf-8"
    )

    config = WhisperConfig.from_hf_config(
        tmp_path,
        {
            "architectures": ["WhisperForConditionalGeneration"],
            "suppress_tokens": model_suppress_tokens,
        },
    )

    assert config.suppress_tokens == expected_suppress_tokens


def test_embedding_quantization_is_supported_for_non_gemma4_vlm(monkeypatch, tmp_path):
    config = _load_reference_config("qwen3_vl_vlm_config.json")
    hf_model = SimpleNamespace(config={})
    vlm_helper = object()

    monkeypatch.setattr(
        vision_language_model, "model_file_type", lambda _path: ModelFormat.FORMAT_HF
    )
    monkeypatch.setattr(
        vision_language_model.LocalHuggingFaceModel,
        "create_from_directory",
        lambda **_kwargs: hf_model,
    )
    monkeypatch.setattr(
        vision_language_model.VlmConfig,
        "from_hf_config",
        lambda *_args, **_kwargs: config,
    )
    monkeypatch.setattr(
        vision_language_model, "VlmHelper", lambda *_args, **_kwargs: vlm_helper
    )

    model = VisionLanguageModel.from_hf_cache(
        model_name="qwen3-vl",
        hf_cache_path=tmp_path / "model",
        sima_path=tmp_path / "sima",
        max_num_tokens=1024,
        quantize_embeddings=True,
    )

    assert model.cfg.is_multimodal
    assert model.cfg.pipeline_cfg.quantize_embeddings


def test_default_max_num_tokens():
    assert PipelineConfig().max_num_tokens == 4096


@pytest.mark.parametrize("image_size", ([224, 224], [960, 672]))
def test_vision_model_names_are_always_per_layer(image_size: list[int]):
    config = _load_reference_config("gemma4_e2b_it_vlm_config.json")
    model_name = "gemma4_vision"

    config.vm_cfg.image_size = image_size
    config.config_pipeline(None, None, 2048, 128, 128)
    assert config.get_vision_model_names(model_name) == [
        f"{model_name}_layer{layer_idx}"
        for layer_idx in range(config.vm_cfg.num_hidden_layers)
    ]
    assert _layer_indices(config, "vision") == list(
        range(config.vm_cfg.num_hidden_layers)
    )


def test_vision_model_names_omit_unused_llava_layer():
    config = _load_reference_config("gemma3_siglip448_vlm_config.json")
    config.model_type = VlmArchType.VLM_LLAVA
    config.config_pipeline(None, None, 2048, 128, 128)

    assert config.get_vision_model_names("llava_vision") == [
        f"llava_vision_layer{layer_idx}"
        for layer_idx in range(config.vm_cfg.num_hidden_layers - 1)
    ]
    assert _layer_indices(config, "vision") == list(
        range(config.vm_cfg.num_hidden_layers - 1)
    )


@pytest.mark.parametrize(
    ("max_num_tokens", "expected_long_context_mask"),
    [(1024, None), (2048, None), (3072, 1024), (4096, 1024)],
)
def test_long_context_future_token_mask_resolution(
    max_num_tokens: int, expected_long_context_mask: int | None
):
    config = PipelineConfig()
    config.set_max_num_tokens(max_num_tokens)
    config.set_future_token_mask_size(128)

    assert config.future_token_mask_size == 128
    assert config.long_context_future_token_mask_size == expected_long_context_mask
    assert config.get_cache_mask_size("full_attention", 2048, is_group=False) == 128
    assert config.get_cache_mask_size("full_attention", 2049, is_group=False) == (
        expected_long_context_mask or 128
    )
    assert (
        config.get_cache_mask_size(
            "sliding_attention", max_num_tokens, is_group=False
        )
        == 128
    )


def test_invalid_future_token_mask_is_rejected_for_long_context():
    config = PipelineConfig(max_num_tokens=2048)

    with pytest.raises(ValueError, match="greater than zero"):
        config.set_future_token_mask_size(0)


def test_speculative_decoding_rejects_sliding_attention():
    config = _load_reference_config("gemma3_vlm_config.json")

    with pytest.raises(
        ValueError,
        match="EAGLE3 speculative decoding does not support sliding-window attention",
    ):
        config.lm_cfg.set_speculative_decoding_config({})


def test_gemma4_mtp_target_compiles_batched_decode_models_only():
    config = _load_reference_config("gemma4_e2b_it_vlm_config.json")
    config.lm_cfg.set_speculative_decoding_config(
        {
            "method": SpeculativeDecodingMethod.GEMMA4_MTP,
            "is_draft": False,
            "speculative_budget": SPECULATIVE_BUDGET["gemma4_mtp_target"],
        }
    )
    config.config_pipeline(None, None, 2048, 128, 128)

    assert config.lm_cfg.speculative_decoding_cfg.speculative_budget == 7
    assert _layer_indices(config, "single_sliding_cache") == [127, 255, 383, 511, 517]
    assert not any(layer.part.startswith("point_") for layer in config.get_layer_ids())
    assert _layer_indices(config, "single_per_layer") == [0]
    for layer_id in config.get_layer_ids():
        _encode_layer_id(layer_id)


def test_gemma4_mtp_draft_uses_pointwise_execution_width():
    config = _load_reference_config("gemma4_e2b_it_vlm_config.json")
    config.lm_cfg.set_speculative_decoding_config(
        {
            "method": SpeculativeDecodingMethod.GEMMA4_MTP,
            "is_draft": True,
            "speculative_budget": SPECULATIVE_BUDGET["gemma4_mtp_draft"],
        }
    )
    model = object.__new__(LanguageModel)
    model.cfg = config

    assert config.lm_cfg.speculative_decoding_cfg.speculative_budget == 6
    assert model.cfg.lm_cfg.single_model_num_tokens == 1


def test_gemma4_ordered_embedding_metadata():
    config = _load_reference_config("gemma4_e2b_it_vlm_config.json")
    config.lm_cfg.set_gemma4_assistant_config(
        {
            "model_type": "gemma4_assistant",
            "backbone_hidden_size": config.lm_cfg.hidden_size,
            "use_ordered_embeddings": True,
            "num_centroids": 2048,
            "centroid_intermediate_top_k": 32,
        }
    )

    assert config.lm_cfg.speculative_decoding_cfg.use_ordered_embeddings
    assert config.lm_cfg.speculative_decoding_cfg.num_centroids == 2048
    assert config.lm_cfg.speculative_decoding_cfg.centroid_intermediate_top_k == 32


def test_speculative_decoding_rejects_linear_attention():
    config = _load_reference_config("qwen3.5_vlm_config.json")

    with pytest.raises(
        ValueError,
        match="EAGLE3 speculative decoding does not support linear-attention layers",
    ):
        config.lm_cfg.set_speculative_decoding_config({})


@pytest.mark.parametrize("block_size", [4, 8, 16])
def test_dflash_accepts_qwen35_hybrid_attention(block_size: int):
    config = _load_reference_config("qwen3.5_vlm_config.json")

    config.lm_cfg.set_speculative_decoding_config(
        {
            "method": "dflash",
            "speculative_budget": block_size,
            "target_layer_ids": [1, 5, 9, 13, 17, 21, 25, 29],
            "mask_token_id": 248077,
        }
    )

    assert config.lm_cfg.speculative_decoding_cfg.speculative_budget == block_size


def _dflash_draft_config() -> VlmConfig:
    config = _load_reference_config("qwen3.5_vlm_config.json")
    config.model_type = VlmArchType.LLM_QWEN3
    config.vm_cfg = None
    config.mm_cfg = None
    config.lm_cfg.model_type = "qwen3"
    config.lm_cfg.num_hidden_layers = 6
    config.lm_cfg.layer_types = ["sliding_attention"] * 5 + ["full_attention"]
    config.lm_cfg.linear_attn_cfg = None
    config.lm_cfg.attn_cfg.swa_enable = True
    config.lm_cfg.attn_cfg.sliding_window = 4096
    config.lm_cfg.set_speculative_decoding_config(
        {
            "method": "dflash",
            "is_draft": True,
            "speculative_budget": 8,
            "target_layer_ids": [1, 5, 9, 13, 17, 21, 25, 29],
            "mask_token_id": 248077,
        }
    )
    config.config_pipeline(None, None, 2048, 128, 128)
    return config


def test_dflash_draft_layers_keep_prefill_and_verification_widths_separate(tmp_path):
    config = _dflash_draft_config()

    assert _layer_indices(config, "group_pre") == []
    assert _layer_indices(config, "group_post") == []
    assert _layer_indices(config, "group_dflash_context") == list(range(6))
    assert _layer_indices(config, "single_dflash_context") == list(range(6))
    assert _layer_indices(config, "single_pre") == list(range(6))
    assert _layer_indices(config, "single_post") == list(range(6))
    assert _layer_indices(config, "group_cache") == []
    assert _layer_indices(config, "group_sliding_cache") == []
    assert _layer_indices(config, "single_cache") == list(range(127, 2048, 128))

    assert _layer_indices(config, "group_draft_fc") == [0]
    assert _layer_indices(config, "single_draft_fc") == [0]

    model = LanguageModel(
        config,
        "draft",
        sima_path=tmp_path / "sima",
        hf_model=SimpleNamespace(),
    )
    pre = model._get_part_model("pre", 8, layer_idx=0)
    post = model._get_part_model("post", 8, layer_idx=0)
    assert pre.num_tokens == 8
    assert pre._layer_base_name == "layers.0"
    assert post._layer_base_name == "layers.0"
    assert model._get_part_model("dflash_context", 128, layer_idx=0).num_tokens == 128


def test_dflash_final_post_uses_paired_target_head(tmp_path):
    config = _dflash_draft_config()
    quantized_head = (
        np.array([[0.5, 0.25]], dtype=np.float32),
        np.array([[2, 4, 8, 12]], dtype=np.int8),
        2,
    )
    target_weights = SimpleNamespace(
        param_exists=lambda name: name == "lm_head.weight",
        load_np_param=lambda _name: quantized_head,
    )
    model = LanguageModel(
        config,
        "draft",
        sima_path=tmp_path / "sima",
        hf_model=SimpleNamespace(),
        dflash_target_hf_model=target_weights,
    )

    post = model._get_part_model("post", 8, layer_idx=5)
    assert post._get_output_embed_name(post._check_dflash_target_param) == "lm_head.weight"
    np.testing.assert_array_equal(
        post._get_dflash_target_param("lm_head.weight", dequantize=True),
        np.array([[1, 2, 2, 3]], dtype=np.float32),
    )


def test_configuration_identifies_speculative_draft_model(tmp_path):
    configuration_file = tmp_path / "precision.py"
    configuration_file.write_text(
        "def get_layer_configuration(model_properties, _layer):\n"
        "    precision = ('A_BF16_W_INT8' if model_properties['is_draft_model'] "
        "else 'BF16')\n"
        "    return {'precision': precision}\n"
    )

    layer_ids = [LayerID("single_pre", 0)]
    target_cfg = SimpleNamespace(
        lm_cfg=SimpleNamespace(num_hidden_layers=32, speculative_decoding_cfg=None),
        get_layer_ids=lambda: layer_ids,
    )
    draft_cfg = SimpleNamespace(
        lm_cfg=SimpleNamespace(
            num_hidden_layers=6,
            speculative_decoding_cfg=SimpleNamespace(is_draft=True),
        ),
        get_layer_ids=lambda: layer_ids,
    )
    target = read_configuration_file(SimpleNamespace(cfg=target_cfg), configuration_file)
    draft = read_configuration_file(SimpleNamespace(cfg=draft_cfg), configuration_file)

    assert set(target["precision"].values()) == {FileGenPrecision.BF16}
    assert set(draft["precision"].values()) == {FileGenPrecision.A_BF16_W_INT8}


def test_dflash_routes_linear_and_sliding_cache_graphs_at_block_width(
    monkeypatch, tmp_path
):
    target_cfg = _load_reference_config("qwen3.5_vlm_config.json")
    target_cfg.lm_cfg.set_speculative_decoding_config(
        {"method": "dflash", "speculative_budget": 8}
    )
    target = LanguageModel(
        target_cfg,
        "target",
        sima_path=tmp_path / "target_sima",
        hf_model=SimpleNamespace(language_model_param_base_name="model"),
    )
    assert target._get_part_model("pre", 8, layer_idx=0)._layer_base_name == (
        "model.layers.0"
    )
    target_models = []
    monkeypatch.setattr(
        target,
        "gen_files_from_model_list",
        lambda models, *_args: target_models.extend(models),
    )
    target.gen_files(
        object(),
        gen_config={
            "precision": {LayerID("single_linear", 0): FileGenPrecision.BF16}
        },
    )
    assert len(target_models) == 2
    assert target_models[0][0].num_tokens == 8
    assert target_models[1][0].block_size == 8

    draft_cfg = _dflash_draft_config()
    draft = LanguageModel(
        draft_cfg,
        "draft",
        sima_path=tmp_path / "draft_sima",
        hf_model=SimpleNamespace(),
    )
    draft_models = []
    monkeypatch.setattr(
        draft,
        "gen_files_from_model_list",
        lambda models, *_args: draft_models.extend(models),
    )
    draft.gen_files(
        object(),
        gen_config={
            "precision": {
                LayerID("single_sliding_cache", 127): FileGenPrecision.BF16
            }
        },
    )
    assert draft_models[0][0].num_tokens == 8


def test_linear_attention_validates_group_size():
    for group_size in (1, 4, 8, 16, 32, 128):
        config = _load_reference_config("qwen3.5_vlm_config.json")
        config.config_pipeline(None, None, 2048, group_size, 128)
        assert config.pipeline_cfg.input_token_group_size == group_size

    for group_size in (2, 12, 24, 48):
        config = _load_reference_config("qwen3.5_vlm_config.json")
        with pytest.raises(
            ValueError,
            match="language_group_size must be 1, 4, 8, 16, or a multiple of 32",
        ):
            config.config_pipeline(None, None, 2048, group_size, 128)


def test_legacy_pipeline_config_uses_stored_mask_for_all_attention_types():
    config = PipelineConfig(max_num_tokens=2048, future_token_mask_size=128)

    assert config.long_context_future_token_mask_size is None
    assert config.get_cache_mask_size("full_attention", 2048, is_group=False) == 128
    assert (
        config.get_cache_mask_size("sliding_attention", 2048, is_group=False)
        == 128
    )


@pytest.mark.parametrize(
    ("sliding_window", "expected_transition"),
    [(512, 511), (1024, 1023)],
)
def test_gemma3_automatic_sliding_cache_transition(
    sliding_window: int, expected_transition: int
):
    config = _load_reference_config("gemma3_vlm_config.json")
    config.lm_cfg.attn_cfg.sliding_window = sliding_window
    config.config_pipeline(None, None, 2048, 128, 128)

    assert expected_transition not in _layer_indices(config, "group_cache")
    assert _layer_indices(config, "group_sliding_cache") == [expected_transition]


def test_shared_sliding_cache_includes_full_and_sliding_mask_buckets():
    config = _load_reference_config("gemma3_vlm_config.json")
    config.lm_cfg.attn_cfg.sliding_window = 512
    config.config_pipeline(None, None, 2048, 128, 128)

    assert _layer_indices(config, "group_cache") == list(range(0, 2048, 128))
    assert _layer_indices(config, "single_cache") == list(range(127, 2048, 128))


def test_shared_sliding_cache_transition_does_not_add_execution_offset():
    config = _load_reference_config("gemma3_vlm_config.json")
    config.lm_cfg.attn_cfg.sliding_window = 1000
    config.config_pipeline(None, None, 2048, 128, 128)

    assert config.pipeline_cfg.input_token_group_offsets == list(range(0, 2048, 128))
    assert _layer_indices(config, "group_cache") == list(range(0, 2048, 128))
    assert _layer_indices(config, "group_sliding_cache") == [896, 999]


def test_gemma4_keeps_separate_sliding_cache_models():
    config = _load_reference_config("gemma4_e2b_it_vlm_config.json")
    config.config_pipeline(None, None, 2048, 128, 128)

    assert _layer_indices(config, "group_cache") == list(range(0, 2048, 128))
    assert _layer_indices(config, "single_cache") == list(range(127, 2048, 128))
    assert _layer_indices(config, "group_sliding_cache") == [0, 128, 256, 384, 511]
    assert _layer_indices(config, "single_sliding_cache") == [127, 255, 383, 511]


@pytest.mark.parametrize(
    ("mask_size", "expected_tail"),
    [(7, [1014, 1021, 1023]), (96, [863, 959, 1023]), (100, [899, 999, 1023]),
     (192, [767, 959, 1023]), (384, [383, 767, 1023])],
)
def test_gemma4_sliding_cache_ends_at_window(mask_size, expected_tail):
    config = _load_reference_config("gemma4_e2b_it_vlm_config.json")
    config.lm_cfg.attn_cfg.sliding_window = 1024
    config.config_pipeline(None, None, 4096, 128, mask_size)
    assert _layer_indices(config, "single_sliding_cache")[-3:] == expected_tail


def test_gemma4_mtp_sliding_cache_covers_verification_across_window():
    config = _load_reference_config("gemma4_e2b_it_vlm_config.json")
    config.lm_cfg.attn_cfg.sliding_window = 1024
    config.lm_cfg.set_speculative_decoding_config(
        dict(method=SpeculativeDecodingMethod.GEMMA4_MTP, is_draft=False, speculative_budget=7)
    )
    config.config_pipeline(None, None, 4096, 128, 7)
    # The last two batches need 1029 and 1030 KV rows respectively.
    assert _layer_indices(config, "single_sliding_cache")[-3:] == [1021, 1028, 1029]


def test_gemma4_separates_cache_for_different_kv_head_counts():
    config = _load_reference_config("gemma4_e2b_it_vlm_config.json")
    attention = config.lm_cfg.attn_cfg
    attention.sliding_head_dim = attention.head_dim
    attention.sliding_num_key_value_heads = 2
    config.config_pipeline(None, None, 2048, 128, 128)
    assert _layer_indices(config, "group_sliding_cache") == [0, 128, 256, 384, 511]
    assert _layer_indices(config, "single_sliding_cache") == [127, 255, 383, 511]

    attention.sliding_num_key_value_heads = attention.num_key_value_heads
    assert _layer_indices(config, "single_sliding_cache") == []


def test_non_default_mask_only_buckets_single_cache_models_through_2k():
    config = _load_reference_config("gemma4_e2b_it_vlm_config.json")
    config.config_pipeline(None, None, 2048, 128, 256)

    assert _layer_indices(config, "group_cache") == list(range(0, 2048, 128))
    assert _layer_indices(config, "single_cache") == list(range(255, 2048, 256))
    assert _layer_indices(config, "group_sliding_cache") == [0, 128, 256, 384, 511]
    assert _layer_indices(config, "single_sliding_cache") == [255, 511]


@pytest.mark.parametrize(
    ("window", "group", "expected"),
    [(128, 112, [112, 127]), (4096, 128, []), (512, 128, [511])],
)
def test_group_sliding_cache_only_adds_executed_crossing_windows(window, group, expected):
    config = _load_reference_config("gemma3_vlm_config.json")
    config.lm_cfg.attn_cfg.sliding_window = window
    config.config_pipeline(None, None, 4096, group, 128)

    assert _layer_indices(config, "group_sliding_cache") == expected


@pytest.mark.parametrize("max_num_tokens", [128, 512, 2049, 2500])
def test_unaligned_max_num_tokens_is_rejected(max_num_tokens: int):
    config = PipelineConfig()

    with pytest.raises(ValueError, match="multiple of 1024"):
        config.set_max_num_tokens(max_num_tokens)


def test_long_context_mask_starts_after_2k():
    config = PipelineConfig()
    config.set_max_num_tokens(8192)
    config.set_group_size(128)
    config.set_future_token_mask_size(256)

    expected_group_indices = [*range(0, 2048, 128), *range(2944, 8065, 1024)]
    expected_single_indices = [
        *range(255, 2048, 256),
        *range(3071, 8192, 1024),
    ]
    assert group_cache_model_indices(config) == expected_group_indices
    assert single_cache_model_indices(config) == expected_single_indices


def test_long_context_mask_supports_groups_larger_than_base_mask():
    config = PipelineConfig()
    config.set_max_num_tokens(8192)
    config.set_group_size(320)
    config.set_future_token_mask_size(128)

    assert group_cache_model_indices(config) == [
        0,
        320,
        640,
        960,
        1280,
        1600,
        2752,
        3776,
        4800,
        5824,
        6848,
        7872,
    ]


def test_group_configuration_is_automatic_and_serializable():
    config = _load_reference_config("gemma3_vlm_config.json")
    config.config_pipeline(None, None, 1024, 128, 128)

    restored = VlmConfig.load(json.loads(json.dumps(asdict(config))))
    assert restored.pipeline_cfg.input_token_group_size == 128
    assert restored.pipeline_cfg.input_token_group_offsets == list(range(0, 1024, 128))


@pytest.mark.parametrize("group", [512, 1024])
def test_sliding_attention_supports_groups_at_least_as_large_as_window(group):
    config = _load_reference_config("gemma3_vlm_config.json")
    config.lm_cfg.attn_cfg.sliding_window = 512
    config.config_pipeline(None, None, 2048, group, 128)

    assert _layer_indices(config, "group_sliding_cache") == ([511] if group == 512 else [0, 511])
