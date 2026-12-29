"""Units for streamed Mixture-of-Experts models (``MixtureOfExpertsConfig.streamed_experts``).

A streamed MoE layer runs a router that seeds an accumulator, then one job per selected
expert on a shared expert template:

    acc_0 = residual + sigmoid(shared_expert_gate(x)) * shared_expert(x)
    acc_{j+1} = acc_j + w_j * expert_{e_j}(x)

where ``x`` is the post-attention-normalized hidden state. The template's projection weights
are relocatable, so the runtime binds the weights of expert ``(layer, e_j)`` into the template
instead of compiling one model per expert. The final head applies the output norm and
``lm_head`` to the last layer's accumulator.
"""

from dataclasses import dataclass

import numpy as np

from sima_lmm.model.base import FileGenPrecision, LayerConfiguration
from sima_lmm.model.language_part_base import LanguagePostBaseModel
from sima_lmm.model.model_graph import ModelGraph
from sima_lmm.model.qwen35_expert import split_mlp, split_projections
from sima_lmm.utils import round_up_to

# The template is compiled from this layer/expert's weights. The runtime replaces them through
# the reloc sections, so any expert works; every expert has the same shapes.
TEMPLATE_LAYER_IDX = 0
TEMPLATE_EXPERT_IDX = 0

# Projection names in gate/up/down order, as in the HF expert MLP.
EXPERT_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
# With MixtureOfExpertsConfig.pad_mlp_projections: gate and up as one projection, and every
# projection's outputs zero-padded to a multiple of PADDED_EXPERT_CHANNELS (also used for the
# combine unit's dense MLP).
PADDED_EXPERT_PROJECTIONS = ("gate_up_proj", "down_proj")
# 512 channels = 32 rows of 16: the compiler splits a projection's outputs over tiles in equal
# groups of 16-channel rows (splits 1, 2, 3, 4, 8, 16, 32), so 32 rows allow the 32-tile split.
PADDED_EXPERT_CHANNELS = 512


def pad_rows(weight: np.ndarray) -> np.ndarray:
    """Zero-pad a weight's output rows (out, in) to a multiple of PADDED_EXPERT_CHANNELS."""
    rows = weight.shape[0]
    target = round_up_to(rows, PADDED_EXPERT_CHANNELS)
    return np.pad(np.asarray(weight, np.float32), ((0, target - rows), (0, 0)))


def expert_weights(load, prefix: str, padded: bool) -> dict[str, np.ndarray]:
    """One expert's projection weights (out, in) as the expert template compiles them.

    Shared by the template and the record generator, so records match the template's layout.

    Args:
        load: Loads a parameter by name (fused expert tensors are sliced by the loader).
        prefix: The expert's parameter prefix (expert_param_base).
        padded: The pad_mlp_projections layout: gate_up = [gate; up] and every projection's
            output rows zero-padded to a multiple of PADDED_EXPERT_CHANNELS; else gate/up/down.
    """
    raw = {proj: np.asarray(load(f"{prefix}.{proj}.weight"), np.float32) for proj in EXPERT_PROJECTIONS}
    if not padded:
        return raw
    return {
        "gate_up_proj": pad_rows(np.concatenate([raw["gate_proj"], raw["up_proj"]])),
        "down_proj": pad_rows(raw["down_proj"]),
    }


def expert_param_base(base_name: str, layer_idx: int, expert_idx: int) -> str:
    """HF parameter prefix of one routed expert."""
    return f"{base_name}.layers.{layer_idx}.mlp.experts.{expert_idx}"


def padded_mlp(graph, load, prefix, x, lm_cfg, intermediate, relocatable=False):
    """Gated MLP with gate and up fused and outputs padded (pad_mlp_projections layout).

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
            f"{prefix}.{proj}", node, get_param_func=lambda n, w=weights[proj]: w,
            check_param_func=lambda n: n.endswith(".weight"), **reloc,
        )

    gate_up = project("gate_up_proj", x)
    gate = graph.slice(gate_up, start=0, stop=intermediate, axis=3)
    up = graph.slice(gate_up, start=intermediate, stop=2 * intermediate, axis=3)
    hidden = graph.mul(graph.activation(gate, lm_cfg.mlp_cfg.act), up)
    return graph.slice(project("down_proj", hidden), start=0, stop=lm_cfg.hidden_size, axis=3)


@dataclass
class LanguageMoeExpertTemplateModel(LanguagePostBaseModel):
    """Routed expert with relocatable weights that accumulates its weighted output.

    Inputs are NHWC: norm_hidden and acc (1, 1, num_tokens, hidden), weight
    (1, 1, num_tokens, 1). The output is acc + weight * expert(norm_hidden).
    """


    def __post_init__(self):
        assert self.num_tokens >= 1
        assert self.cfg.lm_cfg.moe_cfg is not None and self.cfg.lm_cfg.moe_cfg.streamed_experts

    def quantize_model_sdk(self, layer_cfg: LayerConfiguration, log_level: int):
        if self.cfg.lm_cfg.moe_cfg.split_expert_int4:
            # Build with explicit scales from the source. Older SDKs quantize
            # relocatable projections to INT8 even when INT4 is requested.
            self.generate_graph(layer_cfg, quantizable=False)
        else:
            super().quantize_model_sdk(layer_cfg, log_level)

    def generate_graph(self, layer_cfg: LayerConfiguration, quantizable: bool):
        hidden_shape = (1, 1, self.num_tokens, self.cfg.lm_cfg.hidden_size)
        graph = ModelGraph(self, {
            "norm_hidden": hidden_shape,
            "weight": (1, 1, self.num_tokens, 1),
            "acc": hidden_shape,
        }, quantizable)
        moe = self.cfg.lm_cfg.moe_cfg
        base = expert_param_base(
            self.hf_model.language_model_param_base_name, TEMPLATE_LAYER_IDX, TEMPLATE_EXPERT_IDX
        )
        x = graph.inputs["norm_hidden"]
        if moe.split_expert_int4:
            if layer_cfg["precision"] != FileGenPrecision.A_BF16_W_INT4:
                raise ValueError("split_expert_int4 requires A_BF16_W_INT4 for both EXPERT widths")
            weights = split_projections(expert_weights(self.get_hf_param, base, padded=True))
            if self.num_tokens == 1:
                x = graph.concat([x, graph.constant(np.zeros(hidden_shape, np.float32))], axis=2)
            down = split_mlp(graph, x, f"{base}.", weights)
            if self.num_tokens == 1:
                down = graph.slice(down, start=0, stop=1, axis=2)
        elif fused_template_layout(moe):
            down = padded_mlp(
                graph, self.get_hf_param, base, x, self.cfg.lm_cfg, moe.moe_intermediate_size,
                relocatable=True,
            )
        else:
            gate, up, down_fn = (
                lambda node, proj=proj: graph.linear(
                    f"{base}.{proj}", node, relocatable=True, reloc_block_quantize=True
                )
                for proj in EXPERT_PROJECTIONS
            )
            hidden = graph.mul(graph.activation(gate(x), self.cfg.lm_cfg.mlp_cfg.act), up(x))
            down = down_fn(hidden)
        graph.save([graph.add(graph.inputs["acc"], graph.mul(down, graph.inputs["weight"]))])


def fused_template_layout(moe) -> bool:
    """Whether the expert template (and so its records) uses the fused gate_up layout."""
    return moe.pad_mlp_projections or moe.fused_expert_gate_up


def build_dense_mlp(model, graph, base, residual):
    """post_feedforward_layernorm_1(mlp(pre_feedforward_layernorm(residual))) (Gemma 4)."""
    mlp_in = graph.rms_norm(f"{base}.pre_feedforward_layernorm", residual)
    if model.cfg.lm_cfg.moe_cfg.pad_mlp_projections:
        mlp = padded_mlp(
            graph, model.get_hf_param, f"{base}.mlp", mlp_in, model.cfg.lm_cfg,
            model.cfg.lm_cfg.mlp_cfg.intermediate_size,
        )
    else:
        mlp = model._build_mlp(graph, f"{base}.mlp", [mlp_in], merged_lora=False)
    return graph.rms_norm(f"{base}.post_feedforward_layernorm_1", mlp)


@dataclass
class LanguageMoeDenseModel(LanguagePostBaseModel):
    """A layer's dense branch (see MixtureOfExpertsConfig.dense_split). Input: the residual (1, 1, N, hidden).
    Gemma 4 output: post_feedforward_layernorm_1(mlp(pre_feedforward_layernorm(residual))).
    Qwen output: the expert accumulator seed, residual + sigmoid(shared_expert_gate(x)) *
    shared_expert(x) with x = post_attention_layernorm(residual), as the unsplit router."""


    def __post_init__(self):
        moe = self.cfg.lm_cfg.moe_cfg
        assert moe is not None and (moe.expert_output_norm or moe.shared_expert_intermediate_size)

    def generate_graph(self, layer_cfg: LayerConfiguration, quantizable: bool):
        hidden_shape = (1, 1, self.num_tokens, self.cfg.lm_cfg.hidden_size)
        graph = ModelGraph(self, {"residual": hidden_shape}, quantizable)
        base = f"{self.hf_model.language_model_param_base_name}.layers.{self.layer_idx}"
        residual = graph.inputs["residual"]
        if self.cfg.lm_cfg.moe_cfg.expert_output_norm:
            graph.save([build_dense_mlp(self, graph, base, residual)])
            return
        norm_hidden = graph.rms_norm(f"{base}.post_attention_layernorm", residual)
        shared = graph.mlp(
            f"{base}.mlp.shared_expert", norm_hidden, self.cfg.lm_cfg.mlp_cfg.act,
            projections=("gate_proj", "up_proj", "down_proj"),
        )
        shared_gate = graph.sigmoid(graph.linear(f"{base}.mlp.shared_expert_gate", norm_hidden))
        graph.save([graph.add(residual, graph.mul(shared, shared_gate))])


@dataclass
class LanguageMoeCombineModel(LanguagePostBaseModel):
    """Combine a layer's dense MLP branch and normalized expert sum (Gemma 4 MoE).

    As transformers' Gemma4TextDecoderLayer after the router: with residual h and expert sum S,
        mlp = post_feedforward_layernorm_1(mlp(pre_feedforward_layernorm(h)))
        out = (h + post_feedforward_layernorm(mlp + post_feedforward_layernorm_2(S))) * layer_scalar
    Inputs are NHWC: residual and moe (1, 1, num_tokens, hidden); the output is the layer output.
    The dense MLP runs here rather than in the router, so the router finishes sooner and the
    host can start reading the selected experts earlier.
    """

    def __post_init__(self):
        assert self.num_tokens >= 1
        assert self.cfg.lm_cfg.moe_cfg is not None and self.cfg.lm_cfg.moe_cfg.expert_output_norm

    def generate_graph(self, layer_cfg: LayerConfiguration, quantizable: bool):
        hidden_shape = (1, 1, self.num_tokens, self.cfg.lm_cfg.hidden_size)
        split = self.cfg.lm_cfg.moe_cfg.uses_dense_unit(self.num_tokens)
        inputs = {"residual": hidden_shape, "moe": hidden_shape}
        if split:
            inputs["dense"] = hidden_shape
        graph = ModelGraph(self, inputs, quantizable)
        base = f"{self.hf_model.language_model_param_base_name}.layers.{self.layer_idx}"
        residual = graph.inputs["residual"]
        dense = graph.inputs["dense"] if split else build_dense_mlp(self, graph, base, residual)
        mixed = graph.add(
            dense,
            graph.rms_norm(f"{base}.post_feedforward_layernorm_2", graph.inputs["moe"]),
        )
        out = graph.add(residual, graph.rms_norm(f"{base}.post_feedforward_layernorm", mixed))
        if self.check_hf_param(f"{base}.layer_scalar"):
            layer_scalar = graph.constant(graph.parameter(f"{base}.layer_scalar").reshape(1))
            out = graph.mul(out, layer_scalar)
        graph.save([out])


@dataclass
class LanguageFinalHeadModel(LanguagePostBaseModel):
    """Output norm and lm_head (or argmax) applied to the last layer's MoE accumulator."""

    def __post_init__(self):
        assert self.num_tokens >= 1
        assert self.layer_idx == self.cfg.lm_cfg.num_hidden_layers - 1

    def generate_graph(self, layer_cfg: LayerConfiguration, quantizable: bool):
        graph = ModelGraph(
            self, {"acc": (1, 1, self.num_tokens, self.cfg.lm_cfg.hidden_size)}, quantizable
        )
        outputs = self._build_post_transformer(graph, graph.inputs["acc"])
        graph.save(outputs)
