"""ZONOS transformer and streaming codec compile units."""

from sima_lmm.config.layer_id import LayerID
from sima_lmm.config.vlm_config import (
    group_cache_model_indices,
    single_cache_model_indices,
)


def split_zac_layers(frames):
    return [
        LayerID(f"zac_latent_n{frames}", 0),
        *(LayerID(f"zac_stage_n{frames}", i) for i in range(5)),
        LayerID(f"zac_head_n{frames}", 0),
    ]


def zonos_layer_ids(cfg):
    pipeline, lm = cfg.pipeline_cfg, cfg.lm_cfg
    if pipeline.input_token_group_size != 128:
        raise ValueError("ZONOS needs N128 prefill and N1 decode")
    units = []
    for mode in ("group", "single"):
        units.append(LayerID(f"{mode}_norm", 0))
        for i, mixer in enumerate(lm.layer_types):
            parts = ("linear",) if mixer == "linear_attention" else ("pre", "post")
            units.extend(LayerID(f"{mode}_{part}", i) for part in parts)
            if mode == "group" and i == lm.num_hidden_layers - 1:
                continue
            if i == 0:
                units.append(LayerID(f"{mode}_dense", i))
            else:
                units.append(LayerID(f"{mode}_router", i))
                units.extend(
                    LayerID(f"{mode}_expert", i, e)
                    for e in range(lm.moe_cfg.num_experts)
                )
                units.append(LayerID(f"{mode}_weightedsum", i))
        indices = (
            group_cache_model_indices if mode == "group" else single_cache_model_indices
        )
        units.extend(LayerID(f"{mode}_cache", t) for t in indices(pipeline))
    units.append(LayerID("single_audio_head", 0))
    units.append(LayerID("zac_fused_n4", 0))
    return units


def zonos_part_width(unit):
    if unit.part.startswith("zac_"):
        kind, width = unit.part.rsplit("_n", 1)
        return int(width), kind
    mode, kind = unit.part.split("_", 1)
    return (128 if mode == "group" else 1), kind


def zonos_part_name(unit):
    """Return the runtime ELF stem (without the model and language prefix)."""
    rows, part = zonos_part_width(unit)
    kind = {
        "weightedsum": "moe_weightedsum",
        "linear": "linear_fused",
        "expert": "post",
    }.get(part, part)
    index_kind = "token" if kind == "cache" else "layer"
    suffix = f"n{rows}_{kind}_{index_kind}{unit.part_idx}"
    return suffix if unit.expert_idx < 0 else f"{suffix}_expert{unit.expert_idx}"
