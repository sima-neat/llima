import logging
from pathlib import Path

import pytest

from afe.ir.defines import NodeName, get_expected_tensor_value
from afe.ir.serializer import load_awesomenet
from afe.ir.tensor_type import ScalarType

from sima_lmm.config.layer_id import LayerID
from sima_lmm.model import EvalMode, FileGenMode, FileGenPrecision
from sima_lmm.model.language_cache_model import LanguageCacheModel
from sima_lmm.model.language_draft_fc_model import LanguageDraftFCModel
from sima_lmm.model.language_post_model import LanguagePostModel
from sima_lmm.model.language_pre_model import LanguagePreModel
from tests.compilation.cases import (
    SPECULATIVE_DRAFT_MODEL,
    SPECULATIVE_GRAPH_CASES,
    SPECULATIVE_TARGET_MODEL,
    SpeculativeGraphCase,
)
from tests.compilation.helpers.graph_inputs import make_language_graph_inputs
from tests.compilation.helpers.model_factory import load_speculative_draft_model
from tests.compilation.helpers.output_comparison import assert_outputs_close


pytestmark = [
    pytest.mark.premerge,
    pytest.mark.compiler_graph_integration,
    pytest.mark.serial,
    pytest.mark.high_memory,
]

NUM_TOKENS = 5
LAYER_INDEX = 0
TOKEN_INDEX = 2


def _build_component(case: SpeculativeGraphCase, draft_model):
    cfg = draft_model.cfg
    attention = cfg.lm_cfg.attn_cfg
    if case.component == "pre":
        model = LanguagePreModel(
            cfg,
            f"{draft_model.model_name}_language_n{NUM_TOKENS}_pre_layer{LAYER_INDEX}",
            sima_path=draft_model.sima_path,
            hf_model=draft_model.hf_model,
            num_tokens=NUM_TOKENS,
            layer_idx=LAYER_INDEX,
        )
        layer_id = LayerID("single_pre", LAYER_INDEX)
        shapes = (
            (1, 1, NUM_TOKENS, cfg.lm_cfg.hidden_size),
            (1, 1, NUM_TOKENS, cfg.lm_cfg.hidden_size),
            (1, 1, NUM_TOKENS, attention.head_dim // 2),
            (1, 1, NUM_TOKENS, attention.head_dim // 2),
        )
    elif case.component == "cache":
        context_length = TOKEN_INDEX + 1
        model = LanguageCacheModel(
            cfg,
            f"{draft_model.model_name}_language_n{NUM_TOKENS}_cache_token{TOKEN_INDEX}",
            sima_path=draft_model.sima_path,
            hf_model=draft_model.hf_model,
            num_tokens=NUM_TOKENS,
            token_idx=TOKEN_INDEX,
            logit_softcapping=cfg.lm_cfg.attn_logit_softcapping,
        )
        layer_id = LayerID("single_cache", TOKEN_INDEX)
        shapes = (
            (1, 32, NUM_TOKENS, 128),
            (1, 8, context_length, 128),
            (1, 1, NUM_TOKENS, context_length),
            (1, 8, context_length, 128),
        )
    elif case.component == "post":
        model = LanguagePostModel(
            cfg,
            f"{draft_model.model_name}_language_n{NUM_TOKENS}_post_layer{LAYER_INDEX}",
            sima_path=draft_model.sima_path,
            hf_model=draft_model.hf_model,
            num_tokens=NUM_TOKENS,
            layer_idx=LAYER_INDEX,
            final_softcapping=cfg.lm_cfg.final_logit_softcapping,
        )
        layer_id = LayerID("single_post", LAYER_INDEX)
        shapes = (
            (1, 1, NUM_TOKENS, 4096),
            (1, 1, NUM_TOKENS, 4096),
        )
    elif case.component == "draft_fc":
        model = LanguageDraftFCModel(
            cfg,
            f"{draft_model.model_name}_language_n{NUM_TOKENS}_draft_fc",
            sima_path=draft_model.sima_path,
            hf_model=draft_model.hf_model,
            num_tokens=NUM_TOKENS,
        )
        layer_id = LayerID("single_draft_fc", 0)
        shapes = ((1, 1, NUM_TOKENS, cfg.lm_cfg.hidden_size * 3),)
    else:
        raise ValueError(f"Unsupported speculative component: {case.component}")

    return model, {"precision": {layer_id: FileGenPrecision.BF16}}, shapes


@pytest.mark.parametrize(
    "case", SPECULATIVE_GRAPH_CASES, ids=lambda case: case.id
)
def test_speculative_staged_and_direct_generation_are_equivalent(
    model_inputs_path: Path,
    tmp_path: Path,
    case: SpeculativeGraphCase,
):
    draft_model = load_speculative_draft_model(
        SPECULATIVE_TARGET_MODEL,
        SPECULATIVE_DRAFT_MODEL,
        tmp_path,
        model_inputs_path,
    )
    model, gen_config, sample_shapes = _build_component(case, draft_model)
    inputs = make_language_graph_inputs(case.component, sample_shapes)

    draft_model.gen_files(
        FileGenMode.SOURCE_TO_FP,
        gen_config=gen_config,
        num_processes=1,
        log_level=logging.WARNING,
        resume=False,
    )
    draft_model.gen_files(
        FileGenMode.FP_TO_QUANT,
        gen_config=gen_config,
        num_processes=1,
        log_level=logging.WARNING,
        resume=False,
    )
    staged_outputs = model.run_model(EvalMode.SDK, inputs)

    draft_model.gen_files(
        FileGenMode.SOURCE_TO_QUANT,
        gen_config=gen_config,
        num_processes=1,
        log_level=logging.WARNING,
        resume=False,
    )
    direct_outputs = model.run_model(EvalMode.SDK, inputs)

    assert_outputs_close(staged_outputs, direct_outputs, (0.01,))


def test_speculative_cache_graph_accepts_quantized_kv_and_scales(
    model_inputs_path: Path,
    tmp_path: Path,
) -> None:
    draft_model = load_speculative_draft_model(
        SPECULATIVE_TARGET_MODEL,
        SPECULATIVE_DRAFT_MODEL,
        tmp_path,
        model_inputs_path,
        quantize_kv_cache=True,
    )
    model, _, _ = _build_component(
        SpeculativeGraphCase("cache"), draft_model
    )
    model.gen_files(FileGenMode.SOURCE_TO_QUANT, log_level=logging.WARNING)
    net = load_awesomenet(model.sdk_file_name.name, str(model.sima_model_sdk_path))

    assert get_expected_tensor_value(
        net.nodes[NodeName("cached_keys")].get_type().output
    ).scalar == ScalarType.int8
    assert get_expected_tensor_value(
        net.nodes[NodeName("cached_values")].get_type().output
    ).scalar == ScalarType.int8
    assert get_expected_tensor_value(
        net.nodes[NodeName("cached_keys_scale")].get_type().output
    ).scalar == ScalarType.bfloat16
    assert get_expected_tensor_value(
        net.nodes[NodeName("cached_values_scale")].get_type().output
    ).scalar == ScalarType.bfloat16


def test_speculative_embedding_graph_uses_target_rows_and_scales(
    model_inputs_path: Path,
    tmp_path: Path,
) -> None:
    draft_model = load_speculative_draft_model(
        SPECULATIVE_TARGET_MODEL,
        SPECULATIVE_DRAFT_MODEL,
        tmp_path,
        model_inputs_path,
        quantize_embeddings=True,
    )
    pre_model, _, _ = _build_component(SpeculativeGraphCase("pre"), draft_model)
    post_model, _, _ = _build_component(SpeculativeGraphCase("post"), draft_model)

    pre_model.gen_files(FileGenMode.SOURCE_TO_QUANT, log_level=logging.WARNING)
    pre_net = load_awesomenet(pre_model.sdk_file_name.name, str(pre_model.sima_model_sdk_path))
    assert [str(name) for name in pre_net.input_node_names] == [
        "input", "input_scale", "hidden_states", "freq_real", "freq_imag",
    ]
    assert get_expected_tensor_value(
        pre_net.nodes[NodeName("input")].get_type().output
    ).scalar == ScalarType.int8
    assert get_expected_tensor_value(
        pre_net.nodes[NodeName("input_scale")].get_type().output
    ).scalar == ScalarType.bfloat16

    post_model.gen_files(FileGenMode.SOURCE_TO_QUANT, log_level=logging.WARNING)
    post_net = load_awesomenet(post_model.sdk_file_name.name, str(post_model.sima_model_sdk_path))
    assert [str(name) for name in post_net.input_node_names] == ["input", "self_attn"]
    assert get_expected_tensor_value(
        post_net.nodes[NodeName("input")].get_type().output
    ).scalar == ScalarType.bfloat16
