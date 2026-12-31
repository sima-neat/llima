"""Units of streamed Mixture-of-Experts models (``MixtureOfExpertsConfig.streamed_experts``).

A streamed MoE layer runs a router that seeds an accumulator, then one job per selected
expert on the layer width's expert template (language_moe_template_model, streamed form):

    acc_0 = residual + sigmoid(shared_expert_gate(x)) * shared_expert(x)
    acc_{j+1} = acc_j + w_j * expert_{e_j}(x)

where ``x`` is the post-attention-normalized hidden state. The runtime binds the weights of expert
``(layer, e_j)`` into the template. This module has the other streamed units: the dense branch
(dense_split), Gemma 4's combine unit, and the final head, which applies the output norm and
``lm_head`` to the last layer's accumulator.
"""

from dataclasses import dataclass

from sima_lmm.model.base import LayerConfiguration
from sima_lmm.model.language_moe_template_model import padded_mlp
from sima_lmm.model.language_part_base import LanguagePostBaseModel
from sima_lmm.model.model_graph import ModelGraph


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
