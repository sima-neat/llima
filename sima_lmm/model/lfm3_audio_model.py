"""LFM3 audio gates and fixed, bidirectional depth computation."""

from dataclasses import dataclass
import numpy as np

from sima_lmm.model.base import BaseModel
from sima_lmm.model.language_pre_model import LanguagePreModel
from sima_lmm.model.lfm2_audio_model import (
    AudioBackboneConvModel, AudioBackboneFinalConvModel, AudioBackbonePostModel,
)
from sima_lmm.model.model_graph import ModelGraph


def _head_gate(graph, name, hidden, head_dim):
    # Replicated projection rows give each head channel the same scalar gate.
    # This avoids singleton-channel head shuffles in native compilation.
    return graph.linear(name, hidden,
                        weight_process_func=lambda value: np.repeat(value, head_dim, axis=0),
                        scale_process_func=lambda value: np.repeat(value, head_dim, axis=0),
                        bias_process_func=lambda value: np.repeat(value, head_dim, axis=0))


class Lfm3AudioPreModel(LanguagePreModel):
    """LFM3 projects one gate per head independently of query channels."""

    def _build_attn_query(self, graph, base_name, rms_norm, freq_real, freq_imag, merged_lora=False):
        if merged_lora or self.cfg.lm_cfg.lora_cfg is not None:
            raise ValueError("LFM3 Audio LoRA graphs are not implemented")
        heads = self.cfg.lm_cfg.attn_cfg.num_attention_heads
        query = graph.split_heads(graph.linear(f"{base_name}.q_proj", rms_norm), heads)
        query = graph.rms_norm(f"{base_name}.q_norm", query)
        query = self._build_rotary_emb(graph, query, freq_real, freq_imag)
        query = graph.mul(query, graph.constant([self._head_dim ** -.5]))
        return query, _head_gate(graph, f"{base_name}.gate_proj", rms_norm, self._head_dim)


class Lfm3AudioBackbonePreModel(Lfm3AudioPreModel):
    _batch_single_token_rms_norm = True


class Lfm3AudioBackboneConvModel(AudioBackboneConvModel):
    _batch_single_token_rms_norm = True


class Lfm3AudioBackbonePostModel(AudioBackbonePostModel):
    _batch_single_token_rms_norm = True


class Lfm3AudioBackboneFinalModel(AudioBackboneFinalConvModel):
    _batch_single_token_rms_norm = True


@dataclass
class Lfm3AudioDepthModel(BaseModel):
    """One masked-prediction pass over all twelve codebook slots, with no KV state."""

    num_slots: int = 12
    with_heads: bool = False

    def generate_graph(self, layer_cfg, quantizable):
        cfg = self.cfg.lm_cfg
        width, heads = cfg.hidden_size, cfg.attn_cfg.num_attention_heads
        dim = cfg.attn_cfg.head_dim
        graph = ModelGraph(self, {
            "hidden": (1, 1, self.num_slots, width),
            "freq_real": (1, 1, self.num_slots, dim // 2),
            "freq_imag": (1, 1, self.num_slots, dim // 2),
        }, quantizable)
        hidden = graph.inputs["hidden"]
        for index in range(cfg.num_hidden_layers):
            base = f"model.layers.{index}"
            normalized = graph.rms_norm(f"{base}.operator_norm", hidden)
            attn = f"{base}.self_attn"
            query, key, value = [graph.split_heads(graph.linear(f"{attn}.{name}_proj", normalized),
                                                  heads if name == "q" else cfg.attn_cfg.num_key_value_heads)
                                 for name in ("q", "k", "v")]
            query = graph.rms_norm(f"{attn}.q_norm", query)
            key = graph.rms_norm(f"{attn}.k_norm", key)
            query = graph.rope(query, graph.inputs["freq_real"], graph.inputs["freq_imag"], dim)
            key = graph.rope(key, graph.inputs["freq_real"], graph.inputs["freq_imag"], dim)
            query = graph.mul(query, graph.constant([dim ** -.5]))
            repeats = heads // cfg.attn_cfg.num_key_value_heads
            if repeats != 1:
                # Keep the same head ordering as repeat_kv in the pinned reference.
                key = graph.concat([graph.slice(key, start=head, stop=head + 1, axis=1)
                                    for head in range(cfg.attn_cfg.num_key_value_heads) for _ in range(repeats)], 1)
                value = graph.concat([graph.slice(value, start=head, stop=head + 1, axis=1)
                                      for head in range(cfg.attn_cfg.num_key_value_heads) for _ in range(repeats)], 1)
            weights = graph.softmax(graph.matmul(query, key, transpose_b=True))
            attended = graph.matmul(weights, value)
            gate = _head_gate(graph, f"{attn}.gate_proj", normalized, dim)
            attended = graph.mul(graph.merge_heads(attended), graph.sigmoid(gate))
            hidden = graph.add(hidden, graph.linear(f"{attn}.o_proj", attended))
            normalized = graph.rms_norm(f"{base}.ffn_norm", hidden)
            hidden = graph.add(hidden, graph.mlp(f"{base}.feed_forward", normalized, "silu", projections=("w1", "w3", "w2")))
        hidden = graph.rms_norm("model.embedding_norm", hidden)
        if self.with_heads:
            outputs = []
            for index in range(self.num_slots):
                slot = graph.slice(hidden, start=index, stop=index + 1, axis=2)
                base = f"depth_embeddings.{index}"
                slot = graph.rms_norm(f"{base}.embedding_norm", slot)
                outputs.append(graph.linear(f"{base}.head", slot,
                                             src_weight_name=f"{base}.embedding.weight"))
            hidden = graph.concat(outputs, 2)
        graph.save([hidden])


@dataclass
class Lfm3AudioSubsamplingModel(BaseModel):
    input_frames: int
    feature_size: int = 128
    channels: int = 256

    def generate_graph(self, layer_cfg, quantizable):
        stages = [(self.input_frames + divisor - 1) // divisor for divisor in (2, 4)]
        graph = ModelGraph(self, {
            "features": (1, 1, self.input_frames, self.feature_size),
            **{f"stage{index + 1}_valid": (1, 1, length, 1) for index, length in enumerate(stages)},
        }, quantizable)
        hidden = graph.transpose(graph.inputs["features"], (0, 3, 2, 1))
        base = "encoder.downsample"
        hidden = graph.activation(graph.conv(f"{base}.conv_in", hidden, stride=(2, 2),
                                             padding=((1, 1), (1, 1))), "silu")
        hidden = graph.mul(hidden, graph.inputs["stage1_valid"])
        for stage, (conv, pointwise) in enumerate((("conv_mid", "lin_mid"), ("conv_end", "lin_end")), start=2):
            hidden = graph.conv(f"{base}.{conv}", hidden, stride=(2, 2), padding=((1, 1), (1, 1)),
                                is_depthwise=True, weight_process_func=lambda value: value.transpose(0, 2, 1, 3))
            hidden = graph.activation(graph.conv(f"{base}.{pointwise}", hidden), "silu")
            if stage == 2:
                hidden = graph.mul(hidden, graph.inputs["stage2_valid"])
        hidden = graph.transpose(hidden, (0, 2, 3, 1))
        hidden = graph.reshape(hidden, (1, 1, (self.input_frames + 7) // 8, self.channels * ((self.feature_size + 7) // 8)))
        graph.save([graph.conv(f"{base}.lin_out", hidden)])


@dataclass
class Lfm3CodecInputModel(BaseModel):
    num_tokens: int = 1

    def generate_graph(self, layer_cfg, quantizable):
        graph = ModelGraph(self, {"codes": (1, 1, self.num_tokens, 48)}, quantizable)
        hidden = graph.linear("quantizer.project_out", graph.inputs["codes"])
        graph.save([graph.linear("from_quantizer", hidden)])
