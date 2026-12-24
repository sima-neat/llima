from dataclasses import dataclass
import math
import numpy as np

from sima_lmm.model.base import BaseModel
from sima_lmm.model.model_graph import ModelGraph, Node
from sima_lmm.config.vlm_config import LlmArchType, SpeculativeDecodingMethod, VlmArchType


@dataclass
class LanguagePartBaseModel(BaseModel):

    def _build_mlp(
        self, graph, base_name: str, input_nodes: list[Node], merged_lora: bool = False, with_residual_add: bool =  False
    ) -> Node:
        """Build the MLP using the model's projection, expert and LoRA configuration.

        Handles both LFM2-style weights (w1/w2/w3) and standard weights (gate_proj/up_proj/down_proj).
        """
        assert len(input_nodes) == (2 if with_residual_add else 1)
        projections = ("w1", "w3", "w2") if self.check_hf_param(f"{base_name}.w2.weight") else (
            "gate_proj", "up_proj", "down_proj"
        )
        expert_idx = getattr(self, "expert_idx", -1)
        ranks = {}
        if self.cfg.lm_cfg.lora_cfg is not None:
            bundled = {
                "gate_proj": "experts.gate_up_proj", "up_proj": "experts.gate_up_proj",
                "down_proj": "experts.down_proj",
            }
            for name in projections:
                rank = self.cfg.lm_cfg.get_lora_rank(base_name, name)
                if rank is None and expert_idx >= 0:
                    rank = self.cfg.lm_cfg.get_lora_rank(base_name, bundled[name])
                ranks[name] = rank
        return graph.mlp(
            base_name, input_nodes[0], self.cfg.lm_cfg.mlp_cfg.act,
            projections=projections, residual=input_nodes[1] if with_residual_add else None,
            lora_ranks=ranks, merged_lora=merged_lora, expert_idx=expert_idx,
            de_interleave=self.cfg.lm_cfg.arch == LlmArchType.GPT_OSS,
            swiglu_limit=self.cfg.lm_cfg.mlp_cfg.swiglu_limit,
        )

    @property
    def is_draft(self) -> bool:
        cfg = self.cfg.lm_cfg.speculative_decoding_cfg
        return cfg is not None and cfg.is_draft

    @property
    def is_dflash(self) -> bool:
        cfg = self.cfg.lm_cfg.speculative_decoding_cfg
        return cfg is not None and cfg.method == "dflash"

    @property
    def is_dflash_draft(self) -> bool:
        return self.is_draft and self.is_dflash

    @property
    def is_eagle3_draft(self) -> bool:
        cfg = self.cfg.lm_cfg.speculative_decoding_cfg
        return self.is_draft and cfg.method == SpeculativeDecodingMethod.EAGLE3

    @property
    def is_gemma4_mtp_draft(self) -> bool:
        cfg = self.cfg.lm_cfg.speculative_decoding_cfg
        return self.is_draft and cfg.method == SpeculativeDecodingMethod.GEMMA4_MTP

    @property
    def is_gemma4_mtp_target(self) -> bool:
        cfg = self.cfg.lm_cfg.speculative_decoding_cfg
        return (
            cfg is not None and not cfg.is_draft
            and cfg.method == SpeculativeDecodingMethod.GEMMA4_MTP
        )

    @property
    def _input_hidden_size(self) -> int:
        if self.is_gemma4_mtp_draft and self.layer_idx == 0:
            return 2 * self.cfg.lm_cfg.speculative_decoding_cfg.backbone_hidden_size
        return self.cfg.lm_cfg.hidden_size

    @property
    def uses_quantized_input_embeddings(self) -> bool:
        return self.cfg.pipeline_cfg.quantize_embeddings

    # Attention projections shared by every part that builds a transformer layer's
    # queries, keys and values.  Subclasses define layer_type, _head_dim, _q_size,
    # _kv_size and _is_proportional_rope_layer.
    def _build_rotary_emb(
        self, graph: ModelGraph, data: Node, freq_real: Node, freq_imag: Node
    ):
        """
        Create nodes that compute rotary embedding.
        """
        return graph.rope(
            data,
            freq_real,
            freq_imag,
            self.cfg.lm_cfg.rope_cfg.get_rope_dimension_count(self.layer_type),
            proportional=self._is_proportional_rope_layer,
        )

    def _build_attn_query(
        self,
        graph: ModelGraph,
        base_name: str,
        rms_norm: Node,
        freq_real: Node,
        freq_imag: Node,
        merged_lora: bool = False,
    ) -> Node | tuple[Node, Node]:
        lora_rank = None
        if self.cfg.lm_cfg.lora_cfg is not None:
            lora_rank = self.cfg.lm_cfg.get_lora_rank(base_name, "q_proj")
        attn_cfg = self.cfg.lm_cfg.attn_cfg
        fused = getattr(self.cfg, "fused_graph_forms", False)
        # q and its output gate interleave per head in the projection's rows; its rows permuted
        # to [q of all heads | gate of all heads] give both by one aligned channel slice each.
        gate_rows = attn_cfg.attn_output_gate and fused and lora_rank is None
        permute = {}
        if gate_rows:
            order = np.arange(2 * attn_cfg.num_attention_heads * attn_cfg.head_dim).reshape(
                attn_cfg.num_attention_heads, 2, attn_cfg.head_dim).transpose(1, 0, 2).reshape(-1)
            permute = {key: (lambda value: value[order])
                       for key in ("weight_process_func", "scale_process_func", "bias_process_func")}
        q_proj = graph.linear(
            f"{base_name}.q_proj",
            rms_norm,
            merged_lora=merged_lora,
            q_size=self._q_size,
            kv_size=self._kv_size,
            lora_rank=lora_rank,
            **permute,
        )

        q_norm_name = None
        for suffix in ("q_layernorm", "q_norm"):
            if self.check_hf_param(f"{base_name}.{suffix}.weight"):
                q_norm_name = f"{base_name}.{suffix}"
                break

        if q_norm_name and self.cfg.lm_cfg.arch == LlmArchType.OLMOE:
            q_proj = graph.rms_norm(q_norm_name, q_proj)

        gate_out = None
        if gate_rows:
            width = attn_cfg.num_attention_heads * attn_cfg.head_dim
            gate_out = graph.slice(q_proj, start=width, stop=2 * width, axis=3)
            reshape1 = graph.split_heads(graph.slice(q_proj, start=0, stop=width, axis=3),
                                         attn_cfg.num_attention_heads)
        elif self.cfg.lm_cfg.attn_cfg.attn_output_gate:
            q_fused = graph.split_heads(q_proj, self.cfg.lm_cfg.attn_cfg.num_attention_heads)
            head_dim = self.cfg.lm_cfg.attn_cfg.head_dim
            gate_out = graph.slice(q_fused, start=head_dim, stop=2 * head_dim, axis=3)
            q_proj = graph.slice(q_fused, start=0, stop=head_dim, axis=3)
            gate_out = graph.merge_heads(gate_out)
            reshape1 = q_proj
        elif self.cfg.lm_cfg.attn_cfg.num_attention_heads > 1:
            reshape1 = graph.split_heads(q_proj, self.cfg.lm_cfg.attn_cfg.num_attention_heads)
        else:
            reshape1 = q_proj

        scale = None if self.cfg.model_type == VlmArchType.VLM_GEMMA4 else self._head_dim**-0.5
        # RoPE is linear: a power-of-two score scale goes into the q norm's weight exactly.
        fold = (fused and scale is not None and q_norm_name is not None
                and self.cfg.lm_cfg.arch != LlmArchType.OLMOE and math.log2(scale).is_integer())
        if q_norm_name and self.cfg.lm_cfg.arch != LlmArchType.OLMOE:
            reshape1 = graph.rms_norm(q_norm_name, reshape1, scale=scale if fold else None)

        rotary_emb = self._build_rotary_emb(graph, reshape1, freq_real, freq_imag)

        if scale is not None and not fold:
            rotary_emb = graph.mul(
                rotary_emb,
                graph.constant([scale]),
            )
        if gate_out is not None:
            return rotary_emb, gate_out
        return rotary_emb

    def _build_attn_key(
        self,
        graph: ModelGraph,
        base_name: str,
        rms_norm: Node,
        freq_real: Node,
        freq_imag: Node,
        merged_lora: bool = False,
    ) -> Node:
        lora_rank = None
        if self.cfg.lm_cfg.lora_cfg is not None:
            lora_rank = self.cfg.lm_cfg.get_lora_rank(base_name, "k_proj")
        k_proj = graph.linear(
            f"{base_name}.k_proj",
            rms_norm,
            merged_lora=merged_lora,
            q_size=self._q_size,
            kv_size=self._kv_size,
            lora_rank=lora_rank,
        )

        k_norm_name = None
        for suffix in ("k_layernorm", "k_norm"):
            if self.check_hf_param(f"{base_name}.{suffix}.weight"):
                k_norm_name = f"{base_name}.{suffix}"
                break

        if k_norm_name and self.cfg.lm_cfg.arch == LlmArchType.OLMOE:
            k_proj = graph.rms_norm(k_norm_name, k_proj)

        reshape1 = graph.split_heads(k_proj, self.cfg.lm_cfg.attn_cfg.num_key_value_heads)

        if k_norm_name and self.cfg.lm_cfg.arch != LlmArchType.OLMOE:
            reshape1 = graph.rms_norm(k_norm_name, reshape1)

        rotary_emb = self._build_rotary_emb(graph, reshape1, freq_real, freq_imag)
        return rotary_emb

    def _build_attn_value(
        self, graph: ModelGraph, base_name: str, input_node: Node, merged_lora: bool = False
    ) -> Node:
        lora_rank = None
        if self.cfg.lm_cfg.lora_cfg is not None:
            lora_rank = self.cfg.lm_cfg.get_lora_rank(base_name, "v_proj")
        v_proj = graph.linear(
            f"{base_name}.v_proj",
            input_node,
            merged_lora=merged_lora,
            q_size=self._q_size,
            kv_size=self._kv_size,
            lora_rank=lora_rank,
        )
        if self.cfg.model_type != VlmArchType.VLM_GEMMA4:
            # Strided cache stores KV heads explicitly instead of flattened into kv_size.
            return graph.split_heads(v_proj, self.cfg.lm_cfg.attn_cfg.num_key_value_heads)

        # Gemma4 applies value RMS norm per KV head before writing V to cache.
        split = graph.split_heads(v_proj, self.cfg.lm_cfg.attn_cfg.num_key_value_heads)
        split = graph.rms_norm(None, split)
        return split


@dataclass
class LanguagePostBaseModel(LanguagePartBaseModel):
    """Abstract base class for post-cache language model implementations.

    This provides shared functionality for both transformer-based post-cache models
    (LanguagePostModel) and convolution-based post-cache models (LanguageConvPostModel).

    Attributes:
        num_tokens: Number of tokens. Set to a value greater than 1 to consume multiple input tokens
            in one model.
        layer_idx: Transformer layer index.
        final_softcapping: Final logit soft capping for gemma 2.
    """
    num_tokens: int
    layer_idx: int
    final_softcapping: float | None
    expert_idx: int = -1

    def _build_post_transformer(self, graph, input_node) -> list[Node]:
        """Build final normalization, logits and speculative state outputs."""
        is_dflash_draft = self.is_dflash_draft
        kwargs = {}
        if is_dflash_draft:
            rms_norm = graph.rms_norm("norm", input_node)
            rms_norm = graph.slice(rms_norm, start=1, stop=self.num_tokens, axis=2)
            output_embed_name = self._get_output_embed_name(self._check_dflash_target_param)
            output_embed_param = self._get_dflash_target_param(output_embed_name)
            kwargs.update(
                get_param_func=lambda name: self._get_dflash_target_param(
                    name, dequantize=graph.quantizable
                ),
                check_param_func=self._check_dflash_target_param,
            )
        else:
            # LFM2 uses embedding_norm instead of norm for the final normalization.
            base_prefix = self.hf_model.language_model_param_base_name
            final_norm_name = (
                "embedding_norm" if self.check_hf_param(f"{base_prefix}.embedding_norm.weight") else "norm"
            )
            final_norm_full_name = final_norm_name if self.is_eagle3_draft else f"{base_prefix}.{final_norm_name}"
            rms_norm = graph.rms_norm(final_norm_full_name, input_node)
            output_embed_name = self._get_output_embed_name()
            output_embed_param = graph.parameter(output_embed_name)
        output_embed_weight = (
            output_embed_param[1] if isinstance(output_embed_param, tuple) else output_embed_param
        )
        output_vocab_size = output_embed_weight.shape[0]
        assert (
            1
            < output_vocab_size
            <= (
                self.cfg.lm_cfg.draft_vocab_size
                if not is_dflash_draft and self.cfg.lm_cfg.draft_vocab_size > 0
                else self.cfg.lm_cfg.token_cfg.vocab_size
            )
        )

        lm_heads = []
        kwargs["src_weight_name"] = output_embed_name
        head_name = "dflash_lm_head" if is_dflash_draft else "lm_head"
        for i in range(self.cfg.lm_cfg.lm_head_num_splits):
            split_begin = i * self.cfg.lm_cfg.lm_head_split_dim
            split_end = min(split_begin + self.cfg.lm_cfg.lm_head_split_dim, output_vocab_size)

            def param_process_func(x: np.ndarray, begin=split_begin, end=split_end) -> np.ndarray:
                return x[begin:end]

            kwargs["weight_process_func"] = param_process_func
            kwargs["scale_process_func"] = param_process_func
            kwargs["bias_process_func"] = param_process_func
            lm_head = graph.linear(f"{head_name}.{i}", rms_norm, **kwargs)
            if self.final_softcapping is not None and not is_dflash_draft:
                assert self.cfg.lm_cfg.arch == LlmArchType.GEMMA and (
                    self.cfg.lm_cfg.model_type == "gemma2"
                    or self.cfg.model_type == VlmArchType.VLM_GEMMA4
                )
                lm_head = graph.softcap(lm_head, self.cfg.lm_cfg.final_logit_softcapping)
            lm_heads.append(lm_head)

        if is_dflash_draft:
            return lm_heads
        if self.is_eagle3_draft:
            lm_heads.append(input_node)
            return lm_heads
        if self.is_gemma4_mtp_draft:
            if self.cfg.lm_cfg.speculative_decoding_cfg.use_ordered_embeddings:
                lm_heads.append(graph.linear("masked_embedding.centroids", rms_norm))
            lm_heads.append(graph.linear("post_projection", rms_norm))
            return lm_heads
        if self.is_gemma4_mtp_target:
            lm_heads.append(rms_norm)
            return lm_heads
        if self.cfg.lm_cfg.lm_head_num_splits == 1 and not self.cfg.pipeline_cfg.return_logits:
            argmax = graph.argmax(lm_heads[0])
            return [argmax]
        else:
            return lm_heads

    def _get_output_embed_name(self, check_param_func=None):
        """
        Get the name of the model's output embedding weight tensor.
        """
        if self.cfg.vm_cfg or check_param_func is not None:
            # For VLMs, check for prefixed names first, which is the common case.
            ordered_candidates = [
                "lm_head.weight",
                "language_model.lm_head.weight",
                "language_model.model.embed_tokens.weight",
                "model.language_model.embed_tokens.weight",
                "model.embed_tokens.weight",
            ]
        else:
            # For LLM-only models, standard names are expected.
            ordered_candidates = [
                "lm_head.weight",
                "model.embed_tokens.weight",
                "model.lm_head.weight",
            ]

        if check_param_func is not None:
            ordered_candidates.append("model.lm_head.weight")
        check_param_func = check_param_func or self.check_hf_param
        for name in ordered_candidates:
            if check_param_func(name):
                return name

        raise RuntimeError(
            f"Cannot determine the tensor name for the output embedding, tried {ordered_candidates}"
        )
