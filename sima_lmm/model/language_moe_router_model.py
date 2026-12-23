from dataclasses import dataclass

import numpy as np

from sima_lmm.config.vlm_config import LlmArchType
from sima_lmm.model import FileGenPrecision
from sima_lmm.model.base import LayerConfiguration, LoraGenMode
from sima_lmm.model.language_part_base import LanguagePartBaseModel
from sima_lmm.model.language_moe_streamed_model import pad_rows
from sima_lmm.model.model_graph import ModelGraph


@dataclass
class LanguageMoeRouterModel(LanguagePartBaseModel):
    """Project attention, add the residual, normalize, and select expert weights."""

    num_tokens: int
    layer_idx: int

    def __post_init__(self):
        assert self.num_tokens >= 1
        assert 0 <= self.layer_idx < self.cfg.lm_cfg.num_hidden_layers
        assert self.cfg.lm_cfg.moe_cfg is not None

    @property
    def layer_type(self) -> str:
        return self.cfg.lm_cfg.layer_types[self.layer_idx]

    def generate_graph(self, layer_cfg: LayerConfiguration, quantizable: bool):
        if self.cfg.lm_cfg.streamed_moe:
            self._generate_streamed_graph(layer_cfg, quantizable)
            return
        base = f"{self.hf_model.language_model_param_base_name}.layers.{self.layer_idx}"
        merged_lora = layer_cfg.get("lora", LoraGenMode.LORA_DISABLED) == LoraGenMode.LORA_MERGED
        shape = (1, 1, self.num_tokens, self.cfg.lm_cfg.hidden_size)
        inputs = {"input": shape}
        quantized_embeddings = self.uses_quantized_input_embeddings and self.layer_idx == 0
        if quantized_embeddings:
            inputs["input_scale"] = (1, 1, self.num_tokens, 1)
        inputs["self_attn"] = (
            1, 1, self.num_tokens, self.cfg.lm_cfg.attn_cfg.get_q_size(self.layer_type)
        )
        graph = ModelGraph(
            self, inputs, quantizable,
            input_dtypes={"input": np.int8} if quantized_embeddings else None,
        )
        hidden = graph.inputs["input"]
        if quantized_embeddings:
            hidden = graph.dequant(hidden, graph.inputs["input_scale"])
        out_name = "out_proj" if self.check_hf_param(f"{base}.self_attn.out_proj.weight") else "o_proj"
        lora_rank = (
            self.cfg.lm_cfg.get_lora_rank(f"{base}.self_attn", out_name)
            if self.cfg.lm_cfg.lora_cfg is not None else None
        )
        attention = graph.linear(
            f"{base}.self_attn.{out_name}", graph.inputs["self_attn"],
            lora_rank=lora_rank, merged_lora=merged_lora,
        )
        residual = graph.add(hidden, attention)
        norm_hidden = graph.rms_norm(f"{base}.post_attention_layernorm", residual)
        gate_name = "gate" if self.check_hf_param(f"{base}.mlp.gate.weight") else "router"
        gate_rank = (
            self.cfg.lm_cfg.get_lora_rank(f"{base}.mlp", gate_name)
            if self.cfg.lm_cfg.lora_cfg is not None else None
        )
        logits = graph.linear(
            f"{base}.mlp.{gate_name}", norm_hidden,
            lora_rank=gate_rank, merged_lora=merged_lora,
        )
        moe = self.cfg.lm_cfg.moe_cfg
        if self.cfg.lm_cfg.arch == LlmArchType.OLMOE:
            values, indices = graph.topk(graph.softmax(logits), moe.num_experts_per_tok)
            if moe.norm_topk_prob:
                values = graph.mul(values, graph.reciprocal(graph.sum_channels(values)))
        else:
            values, indices = graph.topk(logits, moe.num_experts_per_tok)
            values = graph.softmax(values)
        graph.save([values, indices, residual, norm_hidden])

    def _generate_streamed_graph(self, layer_cfg: LayerConfiguration, quantizable: bool):
        """Router for streamed experts: the attention projection and residual (attention layers), the
        norm, expert selection and the expert accumulator seed (residual plus the shared expert).

        Outputs: values and indices (1, 1, N, top_k), or for single-token routers the expert logits
        (1, 1, 1, num_experts), which the runtime ranks; then acc and norm_hidden (1, 1, N, hidden).
        """
        if layer_cfg.get("lora", LoraGenMode.LORA_DISABLED) != LoraGenMode.LORA_DISABLED:
            raise NotImplementedError("LoRA is not supported with streamed experts")
        if self.cfg.lm_cfg.moe_cfg.expert_output_norm:
            self._generate_gemma4_streamed_graph(layer_cfg, quantizable)
            return
        base = f"{self.hf_model.language_model_param_base_name}.layers.{self.layer_idx}"
        moe = self.cfg.lm_cfg.moe_cfg
        is_attention = self.layer_type in ("full_attention", "sliding_attention")
        shape = (1, 1, self.num_tokens, self.cfg.lm_cfg.hidden_size)
        inputs = {"input": shape}
        quantized_embeddings = (
            is_attention and self.uses_quantized_input_embeddings and self.layer_idx == 0
        )
        if quantized_embeddings:
            inputs["input_scale"] = (1, 1, self.num_tokens, 1)
        out_proj_here = not is_attention and moe.linear_out_proj_runs_in_router(
            self.num_tokens, self.layer_idx
        )
        if is_attention:
            attn_shape = (
                1, 1, self.num_tokens, self.cfg.lm_cfg.attn_cfg.get_q_size(self.layer_type)
            )
            inputs["self_attn"] = attn_shape
            if self.cfg.lm_cfg.attn_cfg.attn_output_gate:
                inputs["gate"] = attn_shape
        elif out_proj_here:
            linear = self.cfg.lm_cfg.linear_attn_cfg
            inputs["linear_attn"] = (
                1, 1, self.num_tokens, linear.num_value_heads * linear.value_head_dim
            )
        graph = ModelGraph(
            self, inputs, quantizable,
            input_dtypes={"input": np.int8} if quantized_embeddings else None,
        )
        residual = graph.inputs["input"]
        if quantized_embeddings:
            residual = graph.dequant(residual, graph.inputs["input_scale"])
        if is_attention:
            attn = graph.inputs["self_attn"]
            if self.cfg.lm_cfg.attn_cfg.attn_output_gate:
                attn = graph.mul(attn, graph.sigmoid(graph.inputs["gate"]))
            residual = graph.add(residual, graph.linear(f"{base}.self_attn.o_proj", attn))
        elif out_proj_here:
            residual = graph.add(
                residual, graph.linear(f"{base}.linear_attn.out_proj", graph.inputs["linear_attn"])
            )
        norm_hidden = graph.rms_norm(f"{base}.post_attention_layernorm", residual)

        logits = graph.linear(f"{base}.mlp.gate", norm_hidden)
        if self.num_tokens == 1:
            values = indices = None
        elif moe.norm_topk_prob:
            # Softmax over all experts, top-k, then renormalize equals a softmax over the
            # top-k logits: p_i / sum_topk(p_j) = exp(l_i) / sum_topk(exp(l_j)). This also avoids
            # a reciprocal, which the MLA compiler does not lower.
            values, indices = graph.topk(logits, moe.num_experts_per_tok)
            values = graph.softmax(values)
        else:
            values, indices = graph.topk(graph.softmax(logits), moe.num_experts_per_tok)

        acc = residual
        # With dense_split the shared expert is its own unit, which reads the residual output here
        # (in the accumulator's place) and writes the accumulator seed.
        shared_split = moe.uses_dense_unit(self.num_tokens)
        if shared_split and not is_attention and not out_proj_here:
            # The residual is the graph input here, which cannot be saved as an output
            # directly; an exact copy through a multiply by one.
            acc = graph.mul(residual, graph.constant([1.0]))
        if moe.shared_expert_intermediate_size and not shared_split:
            shared = graph.mlp(
                f"{base}.mlp.shared_expert", norm_hidden, self.cfg.lm_cfg.mlp_cfg.act,
                projections=("gate_proj", "up_proj", "down_proj"),
            )
            shared_gate = graph.sigmoid(graph.linear(f"{base}.mlp.shared_expert_gate", norm_hidden))
            acc = graph.add(acc, graph.mul(shared, shared_gate))

        if self.num_tokens == 1:
            graph.save([logits, acc, norm_hidden])
        else:
            graph.save([values, indices, acc, norm_hidden])

    def _generate_gemma4_streamed_graph(self, layer_cfg: LayerConfiguration, quantizable: bool):
        """Router for streamed experts whose sum is normalized (expert_output_norm): residual h
        (input plus the normalized attention projection), the router input RMSNorm(h) with the
        router scale folded in, and the expert input. The accumulator starts at zero.

        Outputs: values and indices (1, 1, N, top_k), or for single-token routers the expert logits
        (1, 1, 1, num_experts); then acc (zeros), norm_hidden and h, each (1, 1, N, hidden).
        """
        lm = self.cfg.lm_cfg
        moe = lm.moe_cfg
        if self.layer_type not in ("full_attention", "sliding_attention"):
            raise NotImplementedError(f"Gemma 4 streamed MoE layer type {self.layer_type}")
        if lm.attn_cfg.attn_output_gate or lm.hidden_size_per_layer_input:
            raise NotImplementedError("Gemma 4 streamed MoE without attention gate/per-layer input")
        base = f"{self.hf_model.language_model_param_base_name}.layers.{self.layer_idx}"
        shape = (1, 1, self.num_tokens, lm.hidden_size)
        # Same input order as the dense post unit: input, [input_scale], self_attn.
        inputs = {"input": shape}
        quantized_embeddings = self.uses_quantized_input_embeddings and self.layer_idx == 0
        if quantized_embeddings:
            inputs["input_scale"] = (1, 1, self.num_tokens, 1)
        inputs["self_attn"] = (1, 1, self.num_tokens, lm.attn_cfg.get_q_size(self.layer_type))
        graph = ModelGraph(
            self, inputs, quantizable,
            input_dtypes={"input": np.int8} if quantized_embeddings else None,
        )
        residual = graph.inputs["input"]
        if quantized_embeddings:
            residual = graph.dequant(residual, graph.inputs["input_scale"])
        o_proj = f"{base}.self_attn.o_proj"
        if moe.pad_mlp_projections and layer_cfg.get("precision") == FileGenPrecision.A_BF16_W_INT4:
            # INT4 is compute-bound: pad the outputs to the 32-tile split and slice them off (exact).
            # INT8 is DRAM-bound, so padding would only add bytes.
            weight = pad_rows(graph.parameter(f"{o_proj}.weight"))
            attn = graph.slice(graph.linear(
                o_proj, graph.inputs["self_attn"], get_param_func=lambda _: weight,
                check_param_func=lambda n: n.endswith(".weight"),
            ), start=0, stop=lm.hidden_size, axis=3)
        else:
            attn = graph.linear(o_proj, graph.inputs["self_attn"])
        hidden = graph.add(residual, graph.rms_norm(f"{base}.post_attention_layernorm", attn))

        router_weight = (
            np.asarray(graph.parameter(f"{base}.router.scale"), np.float32)
            * np.float32(lm.hidden_size ** -0.5)
        )
        router_in = graph.create_rms_norm_node(
            hidden, float(np.float32(lm.rms_norm_eps)), router_weight
        )
        logits = graph.linear(f"{base}.router.proj", router_in)
        norm_hidden = graph.rms_norm(f"{base}.pre_feedforward_layernorm_2", hidden)
        zeros = graph.mul(hidden, graph.constant([0.0]))

        if self.num_tokens == 1:
            graph.save([logits, zeros, norm_hidden, hidden])
            return
        assert moe.norm_topk_prob
        values, indices = graph.topk(logits, moe.num_experts_per_tok)
        graph.save([graph.softmax(values), indices, zeros, norm_hidden, hidden])
