"""Coverage of the ZONOS native compile/deploy boundary without checkpoint weights."""

from types import SimpleNamespace

import pytest

from sima_lmm.config.vlm_config import PipelineConfig, VlmArchType
from sima_lmm.config.zonos import zonos_layer_ids, zonos_part_name
from sima_lmm.host.configuration_helper import default_configuration
from sima_lmm.model.base import FileGenPrecision


pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]


def test_zonos_package_ids_and_precision():
    pipeline = PipelineConfig(max_num_tokens=512)
    pipeline.set_group_size(128)
    pipeline.set_future_token_mask_size(128)
    cfg = SimpleNamespace(
        model_type=VlmArchType.TTS_ZONOS3,
        pipeline_cfg=pipeline,
        lm_cfg=SimpleNamespace(
            layer_types=[
                "full_attention" if i in (3, 7) else "linear_attention"
                for i in range(11)
            ],
            moe_cfg=SimpleNamespace(num_experts=64),
            num_hidden_layers=11,
        ),
    )
    units = zonos_layer_ids(cfg)
    cfg.get_layer_ids = lambda: units
    precision = default_configuration(SimpleNamespace(cfg=cfg))["precision"]
    stems = {zonos_part_name(unit) for unit in units}
    assert len(stems) == len(units) == 1314
    assert {stem for stem in stems if stem.startswith("n128_cache_")} == {
        f"n128_cache_token{i}" for i in (0, 128, 256, 384)
    }
    assert {stem for stem in stems if stem.startswith("n1_cache_")} == {
        f"n1_cache_token{i}" for i in (127, 255, 383, 511)
    }
    assert "n1_post_layer10_expert63" in stems
    assert "n128_post_layer10_expert63" not in stems
    assert "n128_linear_fused_layer0" in stems
    assert sum(v == FileGenPrecision.A_BF16_W_INT8 for v in precision.values()) == 1216
    assert all(precision[l] == FileGenPrecision.BF16 for l in units if l.expert_idx < 0)


def test_zonos_router_stays_bf16_in_every_compile_stage():
    from sima_lmm.model.zonos_native import validate_precision

    validate_precision(-1, FileGenPrecision.BF16, "router")
    validate_precision(0, FileGenPrecision.A_BF16_W_INT8, "expert")
    with pytest.raises(ValueError, match="router"):
        validate_precision(-1, FileGenPrecision.A_BF16_W_INT8, "router")


@pytest.mark.parametrize("rows", [1, 128])
def test_zonos_attention_uses_language_parts_with_compact_kv(tmp_path, rows):
    from sima_lmm.config.vlm_config import LlmArchType
    from sima_lmm.model.language_model import LanguageModel
    from sima_lmm.model.language_post_model import LanguagePostModel
    from sima_lmm.model.language_pre_model import LanguagePreModel
    from sima_lmm.model.zonos_native import ZonosNativePart

    language = SimpleNamespace(
        cfg=SimpleNamespace(lm_cfg=SimpleNamespace(
            arch=LlmArchType.ZONOS, num_hidden_layers=11, final_logit_softcapping=None
        )),
        model_name="zonos_language", sima_path=tmp_path, hf_model=None,
        dflash_target_hf_model=None,
    )
    pre = LanguageModel._get_part_model(language, "pre", rows, layer_idx=3)
    post = LanguageModel._get_part_model(language, "post", rows, layer_idx=3)
    expert = LanguageModel._get_part_model(language, "post", rows, layer_idx=3, expert_idx=1)
    assert isinstance(pre, LanguagePreModel)
    assert isinstance(post, LanguagePostModel)
    assert isinstance(expert, ZonosNativePart)
    assert pre.get_mla_output_tessellate_params() == {}
    assert len({pre.model_name, post.model_name, expert.model_name}) == 3
