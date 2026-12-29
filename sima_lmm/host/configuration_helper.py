import sys
from dataclasses import asdict
from pathlib import Path
import importlib
import types
from typing import Any


from sima_lmm.config.layer_id import LayerID
from sima_lmm.config.streamed_moe import ExpertStreamingConfig
from sima_lmm.model import (
    FileGenPrecision, VisionLanguageModel, LoraGenMode, GenConfiguration, LayerConfiguration
)


# Layer part encoding.  Map from internal names to configuration file bool and enum values.
_ENCODE_LAYER_PART: dict[str, tuple[bool, str]] = {
    "group_pre": (True, "PRE"),
    "single_pre": (False, "PRE"),
    "group_cache": (True, "CACHE"),
    "single_cache": (False, "CACHE"),
    "group_sliding_cache": (True, "CACHE"),
    "single_sliding_cache": (False, "CACHE"),
    "group_post": (True, "POST"),
    "single_post": (False, "POST"),
    "group_conv": (True, "POST"),
    "single_conv": (False, "POST"),
    "group_linear": (True, "LINEAR"),
    "single_linear": (False, "LINEAR"),
    "conv_post_final": (False, "POST"),
    "vision": (False, "VISION"),
    "audio": (False, "AUDIO"),
    "group_draft_fc": (True, "DRAFT_FC"),
    "single_draft_fc": (False, "DRAFT_FC"),
    "group_dflash_context": (True, "DFLASH_CONTEXT"),
    "single_dflash_context": (False, "DFLASH_CONTEXT"),
    "group_per_layer": (True, "PER_LAYER"),
    "single_per_layer": (False, "PER_LAYER"),
    "group_router": (True, "ROUTER"),
    "single_router": (False, "ROUTER"),
    "group_expert": (True, "EXPERT"),
    "single_expert": (False, "EXPERT"),
    "group_weightedsum": (True, "WEIGHTEDSUM"),
    "single_weightedsum": (False, "WEIGHTEDSUM"),
    "group_expert_template": (True, "EXPERT"),
    "single_expert_template": (False, "EXPERT"),
    "single_final_head": (False, "WEIGHTEDSUM"),
    "group_moe_combine": (True, "POST"),
    "single_moe_combine": (False, "POST"),
    "single_moe_dense": (False, "POST"),
}


def _abort(message):
    """
    Terminate with a user-facing error message.
    """
    print(message, file=sys.stderr)
    sys.exit(-1)


def _import_file(module_name: str, path: str | Path) -> types.ModuleType:
    """
    Import a Python file as a module with name module_name.
    """
    path = Path(path)
    if not path.is_file():
        _abort(f"Configuration file not found or not a regular file: {path}")
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        _abort(f"Cannot load configuration file {path}: expected a Python .py file")
    try:
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except Exception as exc:
        _abort(f"Cannot load configuration file {path}: {exc}")
    return module


def _encode_layer_id(l: LayerID) -> dict[str, Any]:
    """
    Encode a LayerID to pass as input to the configuration file.
    """
    is_group, part = _ENCODE_LAYER_PART[l.part]
    index = l.part_idx
    return {"is_group": is_group, "part": part, "index": index, "expert_idx": l.expert_idx}


def _decode_layer_configuration(c: dict) -> LayerConfiguration | None:
    """
    Validate and decode layer configuration that was returned by the configuration file.
    Return configuration for the layer, or None to skip the layer.
    """
    if not isinstance(c, dict):
        _abort(f"Layer configuration returned a {type(c)}; expected a dict")

    c_keys = set(c.keys())
    c_keys.difference_update({"compile", "precision", "lora"})
    if c_keys:
        _abort(f"Layer configuration returned unexpected keys: {str(c_keys)}")

    compile_flag = c.get("compile", True)
    if not isinstance(compile_flag, bool):
        _abort(
            f"Layer configuration returned a {type(compile_flag)} in 'compile'; expected a bool"
        )

    precision_flag = c.get("precision", "BF16")
    if not isinstance(precision_flag, str):
        _abort(
            f"Layer configuration returned a {type(precision_flag)} in 'precision'; expected a str"
        )
    try:
        precision_value = FileGenPrecision(precision_flag)
    except ValueError:
        _abort(
            f"Layer configuration returned unrecognized value '{precision_flag}' in 'precision'"
        )

    lora_flag = c.get("lora", "LORA_DISABLED")
    if not isinstance(lora_flag, str):
        _abort(
            f"Layer configuration returned a {type(lora_flag)} in 'lora'; expected a str"
        )
    try:
        lora_value = LoraGenMode(lora_flag)
    except ValueError:
        _abort(
            f"Layer configuration returned unrecognized value '{lora_flag}' in 'lora'"
        )

    if not compile_flag:
        return None

    return {
        "precision": precision_value,
        "lora": lora_value,
    }


def _fetch_configuration(
    configuration_path: str | Path, num_hidden_layers: int, layer_ids: list[LayerID],
    is_draft_model: bool = False,
) -> GenConfiguration:
    """
    Read configuration from the file at configuration_path.
    Returns the configuration as a mapping from LayerID to FileGenPrecision for
    layers to be compiled.
    """
    config_module = _import_file("private__configuration_file", configuration_path)
    configure_layer = getattr(config_module, "get_layer_configuration", None)
    if not callable(configure_layer):
        _abort(
            f"Configuration file {configuration_path} must define "
            "get_layer_configuration(model_properties, layer) as a function"
        )

    model_properties = {
        "num_hidden_layers": num_hidden_layers,
        "is_draft_model": is_draft_model,
    }
    precision_configuration = {}
    lora_configuration = {}
    for layer_id in layer_ids:
        encoded_layer_id = _encode_layer_id(layer_id)
        try:
            encoded_layer_configuration = configure_layer(
                model_properties, encoded_layer_id
            )
        except Exception as e:
            _abort(
                "The following error occurred while getting layer configuration\n"
                f"from {configuration_path}:\n{e}"
            )
        layer_configuration = _decode_layer_configuration(encoded_layer_configuration)
        if layer_configuration is not None:
            precision_configuration[layer_id] = layer_configuration["precision"]
            lora_configuration[layer_id] = layer_configuration["lora"]

    return {"precision": precision_configuration, "lora": lora_configuration}


# Config fields a configuration file may set (how units are compiled); the other fields describe
# the checkpoint.
COMPILE_SETTINGS = {
    "moe_cfg": frozenset({
        "pad_mlp_projections", "fused_expert_gate_up", "split_expert_int4", "dense_split", "linear_out_proj_in_router",
    }),
    "linear_attn_cfg": frozenset({"decode_state_late", "decode_head_transpose", "masked_chunk_inverse"}),
}


def apply_model_configuration(model: VisionLanguageModel, configuration_path: Path) -> None:
    """
    Apply the model-level settings of a configuration file, before its layer configuration.

    A configuration file may define get_model_configuration(model_properties) returning a dict
    with optional entries "moe_cfg" and "linear_attn_cfg" (the COMPILE_SETTINGS fields of
    MixtureOfExpertsConfig and LinearAttentionConfig) and "expert_streaming"
    (ExpertStreamingConfig settings, merged into the defaults).
    """
    config_module = _import_file("private__configuration_file", configuration_path)
    configure_model = getattr(config_module, "get_model_configuration", None)
    if configure_model is None:
        return
    if not callable(configure_model):
        _abort(f"get_model_configuration in {configuration_path} must be a function")
    model_properties = {"num_hidden_layers": model.cfg.lm_cfg.num_hidden_layers}
    try:
        settings = configure_model(model_properties) or {}
    except Exception as e:
        _abort(
            "The following error occurred while getting model configuration\n"
            f"from {configuration_path}:\n{e}"
        )
    unknown = set(settings) - {*COMPILE_SETTINGS, "expert_streaming"}
    if unknown:
        _abort(f"Unknown model configuration entries in {configuration_path}: {sorted(unknown)}")
    lm_cfg = model.cfg.lm_cfg
    for section, allowed in COMPILE_SETTINGS.items():
        target = getattr(lm_cfg, section)
        for key, value in settings.get(section, {}).items():
            if target is None:
                _abort(f"{configuration_path}: {section} does not apply to this model")
            if key not in allowed:
                _abort(f"{configuration_path}: {section}.{key} is not a compile setting ({', '.join(sorted(allowed))})")
            setattr(target, key, value)
    if "split_expert_int4" in settings.get("moe_cfg", {}):
        moe = lm_cfg.moe_cfg
        if not isinstance(moe.split_expert_int4, bool):
            _abort("moe_cfg.split_expert_int4 must be a boolean")
        if moe.split_expert_int4 and not (
            lm_cfg.streamed_moe and moe.fused_expert_gate_up and not moe.expert_output_norm
            and lm_cfg.hidden_size == 2048 and moe.moe_intermediate_size == 512
            and lm_cfg.num_hidden_layers == 40 and moe.num_experts == 256 and moe.num_experts_per_tok == 8
        ):
            _abort("split_expert_int4 requires Qwen3.5-35B-A3B with fused_expert_gate_up")
    if "linear_out_proj_in_router" in settings.get("moe_cfg", {}):
        for layer in lm_cfg.moe_cfg.linear_out_proj_in_router:
            if not (isinstance(layer, int) and 0 <= layer < len(lm_cfg.layer_types)
                    and lm_cfg.layer_types[layer] == "linear_attention"):
                _abort(
                    f"{configuration_path}: moe_cfg.linear_out_proj_in_router: layer {layer} is not "
                    "a linear-attention layer"
                )
    if "expert_streaming" in settings:
        if model.cfg.expert_streaming is None:
            _abort(f"{configuration_path}: expert_streaming needs a streamed MoE model")
        merged = asdict(model.cfg.expert_streaming)
        for key, value in settings["expert_streaming"].items():
            if isinstance(value, dict) and isinstance(merged.get(key), dict):
                merged[key].update(value)
            else:
                merged[key] = value
        try:
            model.cfg.expert_streaming = ExpertStreamingConfig.load(merged)
        except ValueError as e:
            _abort(f"{configuration_path}: {e}")
        if model.cfg.expert_streaming.qwen35_grouped != "off" and not (
            lm_cfg.moe_cfg.split_expert_int4 and model.cfg.pipeline_cfg.input_token_group_size == 128
        ):
            _abort("qwen35_grouped requires split_expert_int4 and --language_group_size 128")


def read_configuration_file(
    model: VisionLanguageModel, configuration_path: Path
) -> GenConfiguration:
    """
    Read parameters for each layer from a configuration file.
    """
    num_hidden_layers = model.cfg.lm_cfg.num_hidden_layers
    layer_ids = model.cfg.get_layer_ids()
    speculative_cfg = model.cfg.lm_cfg.speculative_decoding_cfg
    configurations = _fetch_configuration(
        configuration_path,
        num_hidden_layers,
        layer_ids,
        is_draft_model=speculative_cfg is not None and speculative_cfg.is_draft,
    )
    return configurations


def default_configuration(
    model: VisionLanguageModel
) -> GenConfiguration:
    layer_ids = model.cfg.get_layer_ids()
    precision_dict = {l: FileGenPrecision.BF16 for l in layer_ids}
    lora_dict = {l: LoraGenMode.LORA_DISABLED for l in layer_ids}
    return {"precision": precision_dict, "lora": lora_dict}


def _get_lora_layer_ids(num_layers: int, adapter_is_multimodal: bool = False) -> list[LayerID]:
    """
    Get IDs of all adapter layers specified by the input number of layers.
    """
    layers = []
    layers.extend(LayerID("group_pre", n) for n in range(num_layers))
    layers.extend(LayerID("group_post", n) for n in range(num_layers - 1))
    layers.extend(LayerID("single_pre", n) for n in range(num_layers))
    layers.extend(LayerID("single_post", n) for n in range(num_layers))
    if adapter_is_multimodal:
        layers.extend([LayerID("vision", 0)])
    return layers


def default_configuration_lora(
    num_layers: int,
    is_multimodal: bool = False,
    layer_ids: list[LayerID] | None = None,
) -> GenConfiguration:
    if layer_ids is None:
        layer_ids = _get_lora_layer_ids(num_layers, is_multimodal)
    precision_dict = {l: FileGenPrecision.BF16 for l in layer_ids}
    lora_dict = {l: LoraGenMode.LORA_BRANCH for l in layer_ids}
    return {"precision": precision_dict, "lora": lora_dict}


def read_configuration_file_lora(
    num_layers: int,
    configuration_path: Path,
    layer_ids: list[LayerID] | None = None,
) -> GenConfiguration:
    """
    Read parameters for each layer from a configuration file.
    """
    if layer_ids is None:
        layer_ids = _get_lora_layer_ids(num_layers)
    configurations = _fetch_configuration(configuration_path, num_layers, layer_ids)
    return configurations
