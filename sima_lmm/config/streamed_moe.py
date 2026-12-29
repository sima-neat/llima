"""Streamed Mixture-of-Experts: supported checkpoints, compile defaults and runtime settings."""

from dataclasses import dataclass, field

# Text model types whose routed experts are streamed (MixtureOfExpertsConfig.streamed_experts).
STREAMED_MOE_MODEL_TYPES = ("qwen3_5_moe_text",)
# Default language group size of streamed-MoE models. Prefill reads and binds every routed expert
# once per group, so a larger group streams fewer experts per prompt; prompts are padded to it.
STREAMED_MOE_LANGUAGE_GROUP_SIZE = 256
# Default language group size of every other model.
LANGUAGE_GROUP_SIZE = 128


def is_gemma4_moe(text_cfg: dict) -> bool:
    """Whether a Hugging Face text config is a Gemma 4 MoE model."""
    return text_cfg.get("model_type") == "gemma4_text" and bool(text_cfg.get("enable_moe_block"))


def is_streamed_moe_text_config(text_cfg: dict) -> bool:
    """Whether a Hugging Face text config is a model type with streamed routed experts."""
    return text_cfg.get("model_type") in STREAMED_MOE_MODEL_TYPES or is_gemma4_moe(text_cfg)


# Checkpoints streamed MoE supports, by (model_type, num_hidden_layers, num_experts, hidden_size)
# of their text config.
SUPPORTED_STREAMED_MOE_MODELS = {
    ("qwen3_5_moe_text", 40, 256, 2048): "Qwen3.5-35B-A3B",
    ("gemma4_text", 30, 128, 2816): "gemma-4-26B-A4B",
}


def supported_streamed_moe_model(text_cfg: dict) -> str | None:
    """Name of a supported streamed-MoE checkpoint from its text config, or None."""
    key = (text_cfg.get("model_type"), text_cfg.get("num_hidden_layers"), text_cfg.get("num_experts"),
           text_cfg.get("hidden_size"))
    return SUPPORTED_STREAMED_MOE_MODELS.get(key)


def check_streamed_moe_checkpoint(hf_config: dict) -> None:
    """Raises ValueError for a streamed-MoE checkpoint that cannot be compiled as given."""
    text_cfg = hf_config.get("text_config", hf_config)
    if not is_streamed_moe_text_config(text_cfg):
        return
    if hf_config.get("model_type") == "qwen3_5_moe" and not hf_config.get("vision_config"):
        raise ValueError(
            "Qwen3.5-MoE requires vision_config or a text-only view "
            "(llima-text-only-checkpoint <checkpoint> <view>)"
        )
    if supported_streamed_moe_model(text_cfg) is None:
        raise ValueError(
            "Streamed MoE supports only " + ", ".join(SUPPORTED_STREAMED_MOE_MODELS.values())
            + f"; this checkpoint is a {text_cfg.get('model_type')} model with "
            f"{text_cfg.get('num_hidden_layers')} layers and {text_cfg.get('num_experts')} experts"
        )


def default_language_group_size(hf_config: dict) -> int:
    """Default language group size of a model from its Hugging Face config."""
    text_cfg = hf_config.get("text_config", hf_config)
    return STREAMED_MOE_LANGUAGE_GROUP_SIZE if is_streamed_moe_text_config(text_cfg) else LANGUAGE_GROUP_SIZE


@dataclass
class ExpertStreamingPcieConfig:
    """PCIe data-queue transport of streamed expert records (card side). Its tuning (pieces per
    record, demand-read priority, batched notifications, records per request, timeout) is fixed
    in the runtime (PcieExpertTransport.hpp).

    Attributes:
        queue: Data queue the host expert server writes records to.
    """
    queue: int = 4


@dataclass
class ExpertStreamingNvmeConfig:
    """Expert records read from per-layer record files on the card's NVMe (card side). Its tuning
    (read granularity, records per request) is fixed in the runtime (NvmeExpertSource.hpp).

    Attributes:
        records_dir: Directory of the layer record files (layer_<L>.bin, written by
            llima-expert-records --card-records), absolute or relative to the package; required
            with source "nvme".
    """
    records_dir: str = ""


@dataclass
class ExpertStreamingPreloadConfig:
    """Expert cache preload before the first prompt from the package's hot list
    (expert_files/expert_hotlist.txt, shipped per model; absent: no preload).

    Attributes:
        keep_free: Cache entries left free for the first prompt's working set.
    """
    keep_free: int = 1500


@dataclass
class ExpertStreamingDebugConfig:
    """Diagnostics of the streamed-MoE runtime; all off by default.

    Attributes:
        stats: Print per-phase counters ([moe-stats]) after each prefill and decode.
        route_dump: File receiving the routed / predicted experts of every decode layer and, in
            <file>.hidden, the router inputs (input of the predictor fit).
        verify_crc: Check every landed record against record_crc32.bin.
        usage_file: File receiving every expert's use count after each answer (input of the
            hot list).
    """
    stats: bool = False
    route_dump: str = ""
    verify_crc: bool = False
    usage_file: str = ""


@dataclass
class ExpertStreamingConfig:
    """Runtime settings of streamed MoE experts (vlm_config.json "expert_streaming").

    The compiler writes the defaults of the model type; the package's vlm_config.json can be
    edited, and a configuration file can override them (get_model_configuration).

    Attributes:
        cache_bytes: Decode expert cache budget (MLA memory for expert records).
        prefill_slots: Prefill expert template instances (per model).
        source: Where expert records are read from: "pcie" (the host expert server; settings in
            pcie) or "nvme" (per-layer record files on the card; settings in nvme).
        prefetch_topk: Next-layer experts predicted and read ahead per decode layer (per model;
            0: off).
        prefetch_far_topk: Also read ahead the layer after next (per model; 0: off).
        qwen35_grouped: Resident INT4 kernels, "off", "full", or experimental "4-2-4".
        fixed_order: Accumulate experts in routing order, so outputs do not depend on cache
            contents or read timing (reproducible outputs; slower).
    """
    cache_bytes: int = 8_000_000_000
    prefill_slots: int = 72
    prefetch_topk: int = 10
    prefetch_far_topk: int = 8
    fixed_order: bool = False
    qwen35_grouped: str = "off"
    source: str = "pcie"
    pcie: ExpertStreamingPcieConfig = field(default_factory=ExpertStreamingPcieConfig)
    nvme: ExpertStreamingNvmeConfig = field(default_factory=ExpertStreamingNvmeConfig)
    preload: ExpertStreamingPreloadConfig = field(default_factory=ExpertStreamingPreloadConfig)
    debug: ExpertStreamingDebugConfig = field(default_factory=ExpertStreamingDebugConfig)

    @staticmethod
    def for_model(text_model_type: str) -> "ExpertStreamingConfig":
        """Defaults of a streamed model type."""
        cfg = ExpertStreamingConfig()
        if text_model_type == "gemma4_text":
            cfg.prefetch_topk = 5
            cfg.prefetch_far_topk = 0
            cfg.prefill_slots = 64
        return cfg

    @staticmethod
    def load(cfg: dict) -> "ExpertStreamingConfig":
        """Settings from their JSON form; missing keys keep their defaults, unknown ones are rejected."""
        out = ExpertStreamingConfig()
        unknown = set(cfg) - set(out.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Unknown expert_streaming settings: {sorted(unknown)}")
        for key, value in cfg.items():
            if key in ("pcie", "nvme", "preload", "debug"):
                sub = getattr(out, key)
                unknown = set(value) - set(sub.__dataclass_fields__)
                if unknown:
                    raise ValueError(f"Unknown expert_streaming.{key} settings: {sorted(unknown)}")
                for sub_key, sub_value in value.items():
                    setattr(sub, sub_key, sub_value)
            else:
                setattr(out, key, value)
        if out.qwen35_grouped not in ("off", "full", "4-2-4"):
            raise ValueError("expert_streaming.qwen35_grouped must be off, full or 4-2-4")
        if out.qwen35_grouped != "off" and out.cache_bytes < 1585152 * 40 * 256:
            raise ValueError("Grouped Qwen requires cache_bytes for all 10,240 split INT4 records")
        if out.source not in ("pcie", "nvme"):
            raise ValueError(f'expert_streaming.source must be "pcie" or "nvme", not {out.source!r}')
        if out.source == "nvme" and not out.nvme.records_dir:
            raise ValueError('expert_streaming.source "nvme" needs expert_streaming.nvme.records_dir')
        return out
