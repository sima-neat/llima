"""Layered Gemma 4 audio encoder, using the same component boundary as vision."""

from dataclasses import dataclass
import math

import numpy as np

from sima_lmm.config.vlm_config import UnifiedAudioConfig
from sima_lmm.model.gemma4_unified_model import Gemma4UnifiedAudioModel
from sima_lmm.model.base import BaseModel, EvalMode, GenConfiguration, FileGenMode, LayerConfiguration
from sima_lmm.model.model_graph import ModelGraph, Node, tensor_type


_ATTENTION_MASK_VALUE = -1e9
_FFN_RESIDUAL_SCALE = 0.5
_ACTIVATION_CLIP = 1e10


@dataclass
class AudioModel(BaseModel):
    enable_filter_sharing = False

    def _get_part_model(self, layer_idx: int) -> "Gemma4AudioLayerModel | Gemma4UnifiedAudioModel":
        names = self.cfg.get_audio_model_names(self.model_name)
        if not 0 <= layer_idx < len(names):
            raise ValueError(f"Invalid audio encoder layer index {layer_idx}")
        part = Gemma4UnifiedAudioModel if isinstance(self.cfg.audio_cfg, UnifiedAudioConfig) else Gemma4AudioLayerModel
        return part(
            self.cfg, names[layer_idx],
            sima_path=self.sima_path, hf_model=self.hf_model, layer_idx=layer_idx,
        )

    def gen_files(
        self, gen_mode: FileGenMode, *, gen_config: GenConfiguration,
        log_level: int = 0, num_processes: int = 1, resume: bool = False,
    ):
        models = [
            (self._get_part_model(layer.part_idx), {"precision": precision})
            for layer, precision in gen_config["precision"].items() if layer.part == "audio"
        ]
        self.gen_files_from_model_list(models, gen_mode, num_processes, log_level, resume)

    def run_model(self, eval_mode: EvalMode, ifms: list[np.ndarray]) -> list[np.ndarray]:
        if isinstance(self.cfg.audio_cfg, UnifiedAudioConfig):
            return self._get_part_model(0).run_model(eval_mode, ifms)
        hidden, mask = ifms
        for layer_idx in range(self.cfg.audio_cfg.num_hidden_layers):
            outputs = self._get_part_model(layer_idx).run_model(eval_mode, [hidden, mask])
            hidden = outputs[0]
        return outputs


@dataclass
class Gemma4AudioLayerModel(BaseModel):
    """One Conformer layer, with the stem/final projector fused at the boundaries."""

    layer_idx: int
    enable_filter_sharing = False

    def generate_graph(self, layer_cfg: LayerConfiguration, quantizable: bool):
        audio = self.cfg.audio_cfg
        # The supported stem normalizes the mel axis to its first conv width.
        mel_bins = audio.subsampling_conv_channels[0]
        shape = ((1, 1, audio.num_frames, mel_bins) if self.layer_idx == 0
                 else (1, 1, audio.padded_tokens, audio.hidden_size))
        graph = ModelGraph(self, {"hidden": shape, "mask": (1, 1, audio.num_frames, 1)}, quantizable)
        hidden, mask = graph.inputs["hidden"], graph.inputs["mask"]
        if self.layer_idx == 0:
            hidden = graph.reshape(hidden, [1, audio.num_frames, mel_bins, 1])
            for i, channels in enumerate(audio.subsampling_conv_channels):
                frames = audio.num_frames // (2 ** i)
                conv_mask = graph.slice(mask, begin=[0], end=[audio.num_frames],
                                        stride=[2 ** i], axis=[2])
                conv_mask = graph.reshape(conv_mask, [1, frames, 1, 1])
                hidden = graph.mul(hidden, conv_mask)
                base = f"model.audio_tower.subsample_conv_projection.layer{i}"
                hidden = graph.conv(f"{base}.conv", hidden, stride=(2, 2), padding=((1, 1), (1, 1)))
                hidden = graph.layer_norm(f"{base}.norm", hidden, epsilon=audio.rms_norm_eps)
                hidden = graph.relu(hidden)
            hidden = graph.reshape(hidden, [1, 1, audio.max_tokens,
                                            (mel_bins // 4) * channels])
            hidden = graph.linear("model.audio_tower.subsample_conv_projection.input_proj_linear", hidden)
            if audio.padded_tokens > audio.max_tokens:
                hidden = graph.concat([hidden, graph.constant(np.zeros(
                    (1, 1, audio.padded_tokens - audio.max_tokens, audio.hidden_size), np.float32))], axis=2)

        base = f"model.audio_tower.layers.{self.layer_idx}"
        hidden = self._feed_forward(graph, f"{base}.feed_forward1", hidden)
        residual = hidden
        hidden = graph.clip(hidden, -_ACTIVATION_CLIP, _ACTIVATION_CLIP)
        hidden = graph.rms_norm(f"{base}.norm_pre_attn", hidden, epsilon=1e-6)
        hidden = self._attention(graph, f"{base}.self_attn", hidden, mask)
        hidden = graph.clip(hidden, -_ACTIVATION_CLIP, _ACTIVATION_CLIP)
        hidden = graph.rms_norm(f"{base}.norm_post_attn", hidden, epsilon=1e-6)
        hidden = graph.add(residual, hidden)

        residual = hidden
        conv = f"{base}.lconv1d"
        hidden = graph.rms_norm(f"{conv}.pre_layer_norm", hidden, epsilon=audio.rms_norm_eps)
        hidden = self._linear(graph, f"{conv}.linear_start", hidden)
        first = graph.slice(hidden, start=0, stop=audio.hidden_size, axis=3)
        gate = graph.slice(hidden, start=audio.hidden_size, stop=2 * audio.hidden_size, axis=3)
        hidden = graph.mul(first, graph.sigmoid(gate))
        hidden = graph.conv(f"{conv}.depthwise_conv1d", hidden, is_depthwise=True,
                            padding=((0, 0), (audio.conv_kernel_size - 1, 0)))
        hidden = graph.clip(hidden, -_ACTIVATION_CLIP, _ACTIVATION_CLIP)
        hidden = graph.rms_norm(f"{conv}.conv_norm", hidden, epsilon=audio.rms_norm_eps)
        hidden = graph.activation(hidden, audio.hidden_act)
        hidden = graph.add(residual, self._linear(graph, f"{conv}.linear_end", hidden))
        hidden = self._feed_forward(graph, f"{base}.feed_forward2", hidden)
        hidden = graph.clip(hidden, -_ACTIVATION_CLIP, _ACTIVATION_CLIP)
        hidden = graph.rms_norm(f"{base}.norm_out", hidden, epsilon=1e-6)
        if self.layer_idx == audio.num_hidden_layers - 1:
            hidden = graph.slice(hidden, start=0, stop=audio.max_tokens, axis=2)
            hidden = graph.linear("model.audio_tower.output_proj", hidden)
            hidden = graph.rms_norm(None, hidden, epsilon=audio.rms_norm_eps)
            hidden = graph.linear("model.embed_audio.embedding_projection", hidden)
        outputs = (list(graph.quant(hidden)) if self.layer_idx == audio.num_hidden_layers - 1
                   and self.cfg.pipeline_cfg.quantize_embeddings else [hidden])
        graph.save(outputs)

    def _linear(self, graph: ModelGraph, name: str, hidden: Node) -> Node:
        """Apply the checkpoint's input/output clipping around a nested Linear."""
        def clip(hidden: Node, side: str) -> Node:
            if self.check_hf_param(f"{name}.{side}_min"):
                low = float(self.get_hf_param(f"{name}.{side}_min"))
                high = float(self.get_hf_param(f"{name}.{side}_max"))
                if np.isfinite(low) and np.isfinite(high):
                    return graph.clip(hidden, low, high)
            return hidden

        hidden = clip(hidden, "input")
        hidden = graph.linear(name, hidden, src_weight_name=f"{name}.linear.weight",
                              src_bias_name=f"{name}.linear.bias")
        return clip(hidden, "output")

    def _feed_forward(self, graph: ModelGraph, name: str, hidden: Node) -> Node:
        audio = self.cfg.audio_cfg
        residual = hidden
        hidden = graph.clip(hidden, -_ACTIVATION_CLIP, _ACTIVATION_CLIP)
        hidden = graph.rms_norm(f"{name}.pre_layer_norm", hidden, epsilon=1e-6)
        hidden = self._linear(graph, f"{name}.ffw_layer_1", hidden)
        hidden = graph.activation(hidden, audio.hidden_act)
        hidden = self._linear(graph, f"{name}.ffw_layer_2", hidden)
        hidden = graph.clip(hidden, -_ACTIVATION_CLIP, _ACTIVATION_CLIP)
        hidden = graph.rms_norm(f"{name}.post_layer_norm", hidden, epsilon=1e-6)
        return graph.add(residual, graph.mul(hidden, graph.constant([_FFN_RESIDUAL_SCALE])))

    def _attention(self, graph: ModelGraph, name: str, hidden: Node, frame_mask: Node) -> Node:
        """Local causal attention with Gemma's learned relative-position scores."""
        audio = self.cfg.audio_cfg
        num_heads = audio.num_attention_heads
        head_dim = audio.hidden_size // num_heads
        chunk_size = audio.attention_chunk_size
        num_chunks = audio.padded_tokens // chunk_size

        query, key, value = [
            graph.split_heads(self._linear(graph, f"{name}.{proj}_proj", hidden), num_heads)
            for proj in ("q", "k", "v")
        ]
        per_dim_scale = np.logaddexp(0, self.get_hf_param(f"{name}.per_dim_scale").astype(np.float32))
        query_scale = per_dim_scale * (head_dim ** -0.5 / math.log(2))
        query = graph.mul(query, graph.constant(query_scale[None, None, None]))
        key = graph.mul(key, graph.constant([math.log1p(math.e) / math.log(2)]))

        # Fold heads and chunks into one batch axis for the MLA matmuls.
        key_windows = _previous_and_current_chunks(graph, key, chunk_size)
        value_windows = _previous_and_current_chunks(graph, value, chunk_size)
        query_chunks = graph.reshape(query, [1, num_heads * num_chunks, chunk_size, head_dim])
        content_scores = graph.matmul(query_chunks, key_windows, transpose_b=True)
        relative_keys = self._precompute_relative_keys(graph, f"{name}.relative_k_proj")
        distance_scores = graph.matmul(query, relative_keys, transpose_b=True)
        position_scores = _relative_shift(graph, distance_scores, chunk_size)
        scores = graph.softcap(graph.add(content_scores, position_scores), audio.attention_logit_cap)

        # The two stride-2 frontend convolutions produce one encoder token per four frames.
        valid_tokens = graph.slice(frame_mask, begin=[0], end=[audio.num_frames], stride=[4], axis=[2])
        padding = audio.padded_tokens - audio.max_tokens
        if padding:
            pad_tokens = graph.constant(np.zeros((1, 1, padding, 1), np.float32))
            valid_tokens = graph.concat([valid_tokens, pad_tokens], axis=2)
        valid_keys = _previous_and_current_chunks(graph, valid_tokens, chunk_size)
        valid_keys = graph.transpose(valid_keys, [0, 1, 3, 2])
        valid_keys = graph.concat([valid_keys] * num_heads, axis=1)
        query_column = chunk_size + np.arange(chunk_size)[:, None]
        lookback = query_column - np.arange(2 * chunk_size)[None, :]
        causal = ((lookback >= 0) & (lookback <= chunk_size)).astype(np.float32)
        allowed = graph.mul(valid_keys, graph.constant(causal[None, None]))
        masked = graph.sub(graph.constant(np.ones((1, 1, 1, 1), np.float32)), allowed)
        penalty = graph.mul(masked, graph.constant([_ATTENTION_MASK_VALUE]))

        probabilities = graph.softmax(graph.add(scores, penalty))
        output = graph.matmul(probabilities, value_windows)
        output = graph.reshape(output, [1, num_heads, audio.padded_tokens, head_dim])
        return self._linear(graph, f"{name}.post", graph.merge_heads(output))

    def _precompute_relative_keys(self, graph: ModelGraph, projection_name: str) -> Node:
        """Project the fixed distance table on the host and embed it in the audio ELF."""
        audio = self.cfg.audio_cfg
        num_timescales = audio.hidden_size // 2
        frequency_step = math.log(10000) / max(num_timescales - 1, 1)
        inverse_timescales = np.exp(np.arange(num_timescales, dtype=np.float32) * -frequency_step)
        distances = np.arange(audio.attention_chunk_size, -1, -1, dtype=np.float32)
        angles = distances[:, None] * inverse_timescales
        positions = np.concatenate([np.sin(angles), np.cos(angles)], axis=-1)[None, None].astype(graph.dtype)

        # Running the normal linear path here preserves packed weights and scales and avoids
        # sending a constant-only projection to the MLA planner.
        projection = ModelGraph(self, {"positions": positions.shape}, graph.quantizable)
        keys = projection.linear(projection_name, projection.inputs["positions"])
        projection.finish([projection.split_heads(keys, audio.num_attention_heads)])
        return graph.constant(projection.run(positions=positions)[0])


def _previous_and_current_chunks(graph: ModelGraph, data: Node, chunk_size: int) -> Node:
    """Pair each chunk with its predecessor, using zeros for the first chunk's history."""
    _, heads, tokens, width = tensor_type(data).shape
    history = graph.constant(np.zeros((1, heads, chunk_size, width), np.float32))
    padded = graph.concat([history, data], axis=2)
    chunk_shape = [1, heads * (tokens // chunk_size), chunk_size, width]
    chunks = []
    for offset in (0, chunk_size):
        window = graph.slice(padded, start=offset, stop=offset + tokens, axis=2)
        chunks.append(graph.reshape(window, chunk_shape))
    return graph.concat(chunks, axis=2)


def _relative_shift(graph: ModelGraph, distance_scores: Node, chunk_size: int) -> Node:
    """Align scores indexed by relative distance with the key columns for each query."""
    _, heads, tokens, _ = tensor_type(distance_scores).shape
    head_chunks = heads * (tokens // chunk_size)
    window_size = 2 * chunk_size
    padding = graph.constant(np.zeros((1, heads, tokens, chunk_size), np.float32))
    padded = graph.concat([distance_scores, padding], axis=3)
    # The extra column shifts each successive query's scores one key column to the right.
    flat = graph.reshape(padded, [1, head_chunks, 1, chunk_size * (window_size + 1)])
    flat = graph.slice(flat, start=0, stop=chunk_size * window_size, axis=3)
    return graph.reshape(flat, [1, head_chunks, chunk_size, window_size])
