"""Qwen3.5-35B-A3B, 128 px vision, 128-token prefill and resident split INT4 experts.

See docs/streamed_moe.md. Change the NVMe directory to match the card.
"""

_BF16_UNITS = {
    ("LINEAR", 0), ("LINEAR", 2), ("LINEAR", 33), ("LINEAR", 36), ("LINEAR", 37),
    ("PRE", 3), ("PRE", 7), ("ROUTER", 7), ("ROUTER", 11), ("ROUTER", 35),
}
# Layers whose router applies the Gated DeltaNet out_proj (moe_cfg.linear_out_proj_in_router).
_OUT_PROJ_IN_ROUTER = {2, 33, 36, 37}


def get_layer_configuration(model_properties, layer):
    part, index = layer["part"], layer["index"]
    if part == "VISION":
        return {"precision": "BF16" if index in (0, 26) else "A_BF16_W_INT8"}
    if not layer["is_group"] and index in _OUT_PROJ_IN_ROUTER and part in ("LINEAR", "ROUTER"):
        return {"precision": "BF16" if part == "ROUTER" else "A_BF16_W_INT4"}
    if part == "CACHE" or (part, index) in _BF16_UNITS:
        return {"precision": "BF16"}
    if part in ("ROUTER", "POST"):
        return {"precision": "A_BF16_W_INT8"}
    return {"precision": "A_BF16_W_INT4"}


def get_model_configuration(model_properties):
    return {
        "moe_cfg": {"split_expert_int4": True},
        "expert_streaming": {
            "qwen35_grouped": "full",
            "cache_bytes": 16 * 2**30,
            "source": "nvme",
            "nvme": {"records_dir": "/media/nvme/qwen35-records"},
        },
    }
