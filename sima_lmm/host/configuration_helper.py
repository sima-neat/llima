import sys
from pathlib import Path
import importlib
import types
from typing import Any


from sima_lmm.config.layer_id import LayerID
from sima_lmm.config.vlm_config import VlmConfig
from sima_lmm.model.action.vla_config import ACTION_HEAD_PARTS, VlaConfig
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
    # Action-model head graphs; index is the first layer or block inside the graph.
    **{part: (False, name) for part, name in ACTION_HEAD_PARTS.items()},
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
    c_keys.difference_update({"compile", "precision", "lora", "node_precision"})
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

    node_flag = c.get("node_precision", {})
    if not isinstance(node_flag, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in node_flag.items()
    ):
        _abort(
            "Layer configuration returned 'node_precision' that is not a dict of role name to "
            "precision name"
        )
    node_value = {}
    for role, value in node_flag.items():
        try:
            node_value[role] = FileGenPrecision(value)
        except ValueError:
            _abort(
                f"Layer configuration returned unrecognized value '{value}' in 'node_precision' for '{role}'"
            )

    if not compile_flag:
        return None

    decoded: LayerConfiguration = {
        "precision": precision_value,
        "lora": lora_value,
    }
    if node_value:
        decoded["node_precision"] = node_value
    return decoded


def _fetch_configuration(
    configuration_path: str | Path, model_properties: dict[str, Any], layer_ids: list[LayerID],
) -> GenConfiguration:
    """
    Read configuration from the file at configuration_path.
    model_properties is passed unchanged to get_layer_configuration.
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

    precision_configuration = {}
    lora_configuration = {}
    node_configuration = {}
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
            if "node_precision" in layer_configuration:
                node_configuration[layer_id] = layer_configuration["node_precision"]

    configuration: GenConfiguration = {"precision": precision_configuration, "lora": lora_configuration}
    if node_configuration:
        configuration["node_precision"] = node_configuration
    return configuration


def model_properties(cfg: VlmConfig | VlaConfig) -> dict[str, Any]:
    """
    Describe the model to get_layer_configuration.
    """
    if isinstance(cfg, VlaConfig):
        return cfg.model_properties()
    speculative_cfg = cfg.lm_cfg.speculative_decoding_cfg
    return {
        "num_hidden_layers": cfg.lm_cfg.num_hidden_layers,
        "is_draft_model": speculative_cfg is not None and speculative_cfg.is_draft,
        "model_type": str(cfg.model_type),
        "layer_types": list(cfg.lm_cfg.layer_types or []),
    }


def read_configuration_file(
    model: VisionLanguageModel, configuration_path: Path
) -> GenConfiguration:
    """
    Read parameters for each layer from a configuration file.
    """
    return _fetch_configuration(
        configuration_path, model_properties(model.cfg), model.cfg.get_layer_ids()
    )


def read_episode_instruction(model: Any, configuration_path: Path):
    """The configuration file's optional get_episode_instruction(model_properties, episode) for
    a model that records episodes as fixtures, bound to the model's properties; None when the file
    does not define it. ``episode`` is {"index", "environment", "dataset", "instruction" (the
    dataset's), "length"}; the function returns the instruction to record, or None to keep the
    dataset's."""
    module = _import_file("private__configuration_file", configuration_path)
    function = getattr(module, "get_episode_instruction", None)
    if function is None:
        return None
    if not callable(function):
        _abort(f"Configuration file {configuration_path}: get_episode_instruction must be a function")
    properties = model_properties(model.cfg)

    def episode_instruction(episode: dict[str, Any]) -> str | None:
        try:
            return function(properties, dict(episode))
        except Exception as exc:
            raise ValueError(f"episode {episode['index']}: get_episode_instruction in {configuration_path} "
                             f"failed: {exc}") from exc

    return episode_instruction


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
    configurations = _fetch_configuration(
        configuration_path, {"num_hidden_layers": num_layers, "is_draft_model": False}, layer_ids
    )
    return configurations
