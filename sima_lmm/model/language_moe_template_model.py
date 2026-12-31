"""Relocatable MoE expert template: one per token width runs every routed expert.

The template computes one routed expert, ``expert(norm_hidden) * weight``, with relocatable weights
and the expert's routing weight as an input. The compiler builds it from one expert's weights; the
runtime binds each expert's record (the template's relocatable sections, written by the records
generator) to an instance of the template: its own instance per expert when the records are resident,
or a cache entry's instance when they are streamed (MixtureOfExpertsConfig.streamed_experts). A
streamed template also takes the expert accumulator and outputs ``acc + weight * expert(norm_hidden)``,
so a layer's selected experts run as one chain of jobs.
"""

from dataclasses import dataclass, field

import numpy as np

from sima_lmm.model.base import EvalMode, FileGenPrecision, LayerConfiguration, LoraGenMode
from sima_lmm.model.language_post_model import LanguagePostModel
from sima_lmm.model.model_graph import ModelGraph
from sima_lmm.utils import round_up_to

# The template is compiled from this layer/expert's weights. The runtime replaces them through the
# reloc sections, so any expert works; every expert has the same shapes.
TEMPLATE_LAYER_IDX = 0
TEMPLATE_EXPERT_IDX = 0

# Projection names in gate/up/down order, as in the HF expert MLP.
EXPERT_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
# With the fused layout (fused_template_layout): gate and up as one projection, and every
# projection's outputs zero-padded to a multiple of PADDED_EXPERT_CHANNELS (also used for Gemma 4's
# dense MLP).
PADDED_EXPERT_PROJECTIONS = ("gate_up_proj", "down_proj")
# 512 channels = 32 rows of 16: the compiler splits a projection's outputs over tiles in equal
# groups of 16-channel rows (splits 1, 2, 3, 4, 8, 16, 32), so 32 rows allow the 32-tile split.
PADDED_EXPERT_CHANNELS = 512


def pad_rows(weight: np.ndarray) -> np.ndarray:
    """Zero-pad a weight's output rows (out, in) to a multiple of PADDED_EXPERT_CHANNELS."""
    rows = weight.shape[0]
    target = round_up_to(rows, PADDED_EXPERT_CHANNELS)
    return np.pad(np.asarray(weight, np.float32), ((0, target - rows), (0, 0)))


def fused_template_layout(moe) -> bool:
    """Whether the expert template (and so its records) uses the fused gate_up layout: Gemma 4
    (pad_mlp_projections) and Qwen3.5-MoE (fused_expert_gate_up), both streamed."""
    return moe.pad_mlp_projections or moe.fused_expert_gate_up


def expert_param_base(base_name: str, layer_idx: int, expert_idx: int) -> str:
    """HF parameter prefix of one routed expert."""
    return f"{base_name}.layers.{layer_idx}.mlp.experts.{expert_idx}"


def expert_weights(load, prefix: str, padded: bool, exists=lambda _: False) -> dict[str, np.ndarray]:
    """One expert's projection weights (out, in) and biases as the expert template compiles them.

    Shared by the template and the records generator, so records match the template's layout.

    Args:
        load: Loads a parameter by name (fused expert tensors are sliced by the loader).
        prefix: The expert's parameter prefix (expert_param_base).
        padded: The fused layout (fused_template_layout): gate_up = [gate; up] and every
            projection's output rows zero-padded to a multiple of PADDED_EXPERT_CHANNELS; else
            gate/up/down.
        exists: Whether a parameter exists; projections with a bias (gpt-oss) get it under
            "<projection>.bias".

    Returns:
        The weights by projection name, and the biases by "<projection>.bias". A pre-quantized
        checkpoint's weight is its (scales, quantized weight, block size) as load returns it.
    """
    raw = {}
    for proj in EXPERT_PROJECTIONS:
        weight = load(f"{prefix}.{proj}.weight")
        raw[proj] = weight if isinstance(weight, tuple) else np.asarray(weight, np.float32)
    biases = {
        f"{proj}.bias": np.asarray(load(f"{prefix}.{proj}.bias"), np.float32)
        for proj in EXPERT_PROJECTIONS if exists(f"{prefix}.{proj}.bias")
    }
    if not padded:
        return raw | biases
    if biases or any(isinstance(weight, tuple) for weight in raw.values()):
        raise NotImplementedError(
            "The fused expert template layout needs floating-point expert weights without biases"
        )
    return {
        "gate_up_proj": pad_rows(np.concatenate([raw["gate_proj"], raw["up_proj"]])),
        "down_proj": pad_rows(raw["down_proj"]),
    }


def padded_mlp(graph, load, prefix, x, lm_cfg, intermediate, relocatable=False):
    """Gated MLP with gate and up fused and outputs padded (the fused layout).

    Args:
        graph: The model graph.
        load: Loads a parameter by name.
        prefix: The MLP's parameter prefix (with gate_proj/up_proj/down_proj below it).
        x: The MLP input.
        lm_cfg: Language model configuration (activation, hidden size).
        intermediate: Intermediate size (gate/up output channels before padding).
        relocatable: Relocatable INT4 block weights (expert template); else fixed weights.
    """
    weights = expert_weights(load, prefix, padded=True)
    reloc = {"relocatable": True, "reloc_block_quantize": True} if relocatable else {}

    def project(proj, node):
        return graph.linear(
            f"{prefix}.{proj}", node, get_param_func=lambda _, w=weights[proj]: w,
            check_param_func=lambda n: n.endswith(".weight"), **reloc,
        )

    gate_up = project("gate_up_proj", x)
    gate = graph.slice(gate_up, start=0, stop=intermediate, axis=3)
    up = graph.slice(gate_up, start=intermediate, stop=2 * intermediate, axis=3)
    hidden = graph.mul(graph.activation(gate, lm_cfg.mlp_cfg.act), up)
    return graph.slice(project("down_proj", hidden), start=0, stop=lm_cfg.hidden_size, axis=3)


@dataclass
class LanguageMoeExpertTemplateModel(LanguagePostModel):
    """Routed expert with relocatable weights, scaled by its routing weight.

    Inputs are NHWC: norm_hidden (1, 1, num_tokens, hidden) and weight (1, 1, num_tokens, 1), and
    for streamed experts acc (1, 1, num_tokens, hidden). The output is expert(norm_hidden) * weight,
    or for streamed experts acc + expert(norm_hidden) * weight.
    """

    # The quantized model, loaded once; run_expert binds each expert's weights into it.
    _sdk_model: object = field(default=None, init=False, repr=False, compare=False)

    def check_expert_weights(self, precision: FileGenPrecision):
        """Reject a checkpoint or precision the template can't compile, before any part compiles.

        Args:
            precision: The configured template precision. A pre-quantized checkpoint's weights keep
                their own precision.
        """
        weight_name = f"{self._layer_base_name}.mlp.experts.{self.expert_idx}.gate_proj.weight"
        if not self.check_hf_param(weight_name):
            raise NotImplementedError(
                f"No expert weights {weight_name}: the checkpoint needs per-expert or fused expert tensors"
            )
        if precision == FileGenPrecision.BF16 and not isinstance(self.get_hf_param(weight_name), tuple):
            # Records share one weight layout between the token widths, which BF16 convs don't have,
            # and BF16 convs keep the template expert's bias in the ELF.
            raise NotImplementedError(
                "MoE expert templates need INT4 or INT8 expert weights: set the EXPERT precision to "
                "A_BF16_W_INT4 or A_BF16_W_INT8, or compile a pre-quantized checkpoint"
            )

    def generate_graph(self, layer_cfg: LayerConfiguration, quantizable: bool):
        moe = self.cfg.lm_cfg.moe_cfg
        hidden_shape = (1, 1, self.num_tokens, self._input_hidden_size)
        inputs = {"norm_hidden": hidden_shape, "weight": (1, 1, self.num_tokens, 1)}
        if moe.streamed_experts:
            if self.cfg.lm_cfg.lora_cfg is not None:
                raise NotImplementedError("LoRA is not supported with streamed experts")
            inputs["acc"] = hidden_shape
        graph = ModelGraph(self, inputs, quantizable)
        mlp_base = f"{self._layer_base_name}.mlp.experts.{self.expert_idx}"
        merged_lora = layer_cfg.get("lora", LoraGenMode.LORA_DISABLED) == LoraGenMode.LORA_MERGED
        x = graph.inputs["norm_hidden"]
        if fused_template_layout(moe):
            expert = padded_mlp(
                graph, self.get_hf_param, mlp_base, x, self.cfg.lm_cfg, moe.moe_intermediate_size,
                relocatable=True,
            )
        else:
            expert = self._build_mlp(graph, mlp_base, [x], merged_lora, relocatable=True)
        weighted = graph.mul(expert, graph.inputs["weight"])
        graph.save([graph.add(graph.inputs["acc"], weighted) if moe.streamed_experts else weighted])

    def _lora_ranks(self, base_name: str, projections: tuple[str, ...]) -> dict[str, int | None]:
        """A projection's LoRA rank where the adapter adapts it in any layer or expert: every expert runs
        on this template, so its LoRA ports serve the adapted experts and are bound to zeros elsewhere."""
        prefix = f"{self._layer_base_name}.mlp.experts."
        if not base_name.startswith(prefix):
            raise ValueError(f"Expert template MLP {base_name} is not under {prefix}")
        ranks = dict.fromkeys(projections)
        for layer in range(self.cfg.lm_cfg.num_hidden_layers):
            for expert in range(self.cfg.lm_cfg.moe_cfg.num_experts):
                expert_base = expert_param_base(self.hf_model.language_model_param_base_name, layer, expert)
                for name, rank in super()._lora_ranks(expert_base, projections).items():
                    if rank is None:
                        continue
                    if ranks[name] not in (None, rank):
                        raise NotImplementedError(f"LoRA ranks of the experts' {name} differ")
                    ranks[name] = rank
        return ranks

    def _load_sdk_model(self):
        if self._sdk_model is None:
            self._sdk_model = super()._load_sdk_model()
        return self._sdk_model

    def run_expert(
        self, eval_mode: EvalMode, ifms: list[np.ndarray], layer_idx: int, expert_idx: int
    ) -> list[np.ndarray]:
        """Runs one routed expert on the template, with the weights its record gives it on the MLA.

        Args:
            eval_mode: Evaluation mode; the quantized Model SDK file (EvalMode.SDK).
            ifms: norm_hidden (1, 1, num_tokens, hidden) and the expert's routing weights
                (1, 1, num_tokens, 1).
            layer_idx: The expert's layer.
            expert_idx: The expert within the layer.

        Returns:
            The template's outputs: expert(norm_hidden) * weight.
        """
        # The records module imports this one.
        from sima_lmm.host.expert_templates.records import bind_expert_weights  # noqa: PLC0415

        if self.cfg.lm_cfg.moe_cfg.streamed_experts:
            raise NotImplementedError("Host evaluation of streamed experts is not supported")
        prefix = expert_param_base(self.hf_model.language_model_param_base_name, layer_idx, expert_idx)
        weights = expert_weights(self.hf_model.load_np_param, prefix, False, self.hf_model.param_exists)
        bind_expert_weights(self._load_sdk_model()._net, weights)
        return self.run_model(eval_mode, ifms)
