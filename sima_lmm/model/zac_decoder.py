"""ZAC-1 latent reconstruction and five stateful decoder stages in LLiMa ModelGraph."""

from pathlib import Path

import numpy as np
from afe.ir.tensor_type import ScalarType

from sima_lmm.hf.zonos import ZonosPartSource
from sima_lmm.model.model_graph import ModelGraph, activation_dtype
from sima_lmm.model.zac_spectral_head import ZacSpectralHead, causal_convnext


def stage_positions(start, rows, window, head_dim, dtype):
    """Absolute RoPE positions and a causal mask over [window-1 history, new rows]."""
    queries = np.arange(start, start + rows)
    keys = np.arange(start - window + 1, start + rows)
    ages = queries[:, None] - keys
    mask = np.where((keys >= 0) & (ages >= 0) & (ages < window), 0, -1e9)
    frequency = np.exp(
        np.arange(head_dim // 2, dtype=np.float32) * (-np.log(10000.0) * 2 / head_dim)
    ).astype(np.float32)
    angles = queries.astype(np.float32)[:, None] * frequency
    return dict(
        mask=mask[None, None].astype(dtype),
        cos=np.cos(angles)[None, None],
        sin=np.sin(angles)[None, None],
    )


def _projection_output_order(order):
    """Apply the same output-channel order to the weights, bias and per-channel scales."""
    def reorder(values):
        return values[order]

    return dict(weight_process_func=reorder, bias_process_func=reorder, scale_process_func=reorder)


def _split_half_qkv_order(heads, dim):
    """Put even then odd channels within each Q and K head; V stays in checkpoint order."""
    channels = np.arange(3 * heads * dim)
    qk, v = np.split(channels, [2 * heads * dim])
    qk = qk.reshape(2 * heads, dim // 2, 2).transpose(0, 2, 1)
    return np.concatenate((qk.ravel(), v))


class ZacDecoderGraphs:
    """Read-only checkpoint, codebooks and lazily built static graphs shared by sessions."""

    def __init__(self, source, *, bf16=True, output_dir=Path("."), compiler_part=None):
        self.source, self.bf16, self.output_dir = source, bf16, output_dir
        self.compiler_part = compiler_part
        self.config = c = source.config["codec"]
        self.dtype = activation_dtype(not bf16)
        self.activation = "gelu_tanh" if bf16 or compiler_part is not None else "gelu"
        self.books = np.stack(
            [
                source.tensor(f"codec.quantizers.{i}.codebook").float().numpy()
                for i in range(1 + c["residual_codebooks"])
            ]
        )
        self.history = (
            source.tensor("codec.semantic_head.0.dwconv.weight").shape[-1] - 1
        )
        self.head = ZacSpectralHead(source, bf16=bf16, output_dir=output_dir, compiler_part=compiler_part)
        self.graphs = {}

    def _graph(self, name, shapes, **kwargs):
        part = self.compiler_part or ZonosPartSource(self.source, name, self.output_dir)
        return ModelGraph(part, shapes, not self.bf16, **kwargs)

    def _latent_shapes(self, frames):
        c = self.config
        inputs = {
            f"book{i}": (1, 1, frames, c["codebook_dim"])
            for i in range(len(self.books))
        }
        inputs.update(
            {f"present{i}": (1, 1, frames, 1) for i in range(1, len(self.books))}
        )
        inputs.update(
            {
                f"tail{i}": (1, 1, self.history, c["semantic_width"])
                for i in range(c["semantic_depth"])
            }
        )
        return inputs

    def latent(self, frames):
        g = self._graph(f"zac_latent_{frames}", self._latent_shapes(frames))
        z, tails = self._latent_nodes(g, frames, g.inputs)
        g.finish([z, *tails])
        return g

    def _latent_nodes(self, g, frames, inputs):
        c = self.config
        x = g.linear("codec.quantizers.0.out_proj", inputs["book0"])
        tails = []
        for i in range(c["semantic_depth"]):
            x, tail = causal_convnext(
                g,
                f"codec.semantic_head.{i}.",
                x,
                inputs[f"tail{i}"],
                frames,
                self.history,
                self.activation,
            )
            tails.append(tail)
        z = g.linear(f"codec.semantic_head.{c['semantic_depth']}", x)
        # Match the upstream FP32 ordered residual sum between neural projections and stage 0.
        if self.bf16 and self.compiler_part is None:
            z = g.cast(z, ScalarType.float32)
        for i in range(1, len(self.books)):
            contribution = g.mul(
                g.linear(f"codec.quantizers.{i}.out_proj", inputs[f"book{i}"]),
                inputs[f"present{i}"],
            )
            z = g.add(
                z,
                g.cast(contribution, ScalarType.float32) if self.bf16 and self.compiler_part is None else contribution,
            )
        return z, tails

    def _stage_state_shapes(self, index, frames):
        s = self.config["stages"][index]
        rows = frames << index
        heads = s["num_heads"]
        dim = s["d_model"] // heads
        history = s["context_frames"] - 1
        shapes = dict(
            cos=(1, 1, rows, dim // 2),
            sin=(1, 1, rows, dim // 2),
            mask=(1, 1, rows, history + rows),
        )
        for layer in range(s["num_layers"]):
            for kind in ("k", "v"):
                shapes[f"{kind}{layer}"] = (1, heads, history, dim)
        return shapes

    def stage(self, index, frames):
        rows = frames << index
        width = self.config["stages"][index]["input_dimension"]
        features = (1, 1, rows // 2, 2 * width) if index else (1, 1, rows, width)
        g = self._graph(
            f"zac_stage{index}_{frames}",
            {"x": features, **self._stage_state_shapes(index, frames)},
            input_dtypes={} if self.compiler_part else {"cos": np.float32, "sin": np.float32},
        )
        x, updates = self._stage_nodes(g, index, frames, g.inputs["x"], g.inputs)
        g.finish([x, *updates])
        return g

    def _stage_nodes(self, g, index, frames, x, inputs, *, fold_layouts=False):
        s = self.config["stages"][index]
        rows = frames << index
        width, heads = s["d_model"], s["num_heads"]
        dim = width // heads
        if index:
            previous_projection = self.config["stages"][index - 1]["output_dimension"]
            if not fold_layouts or previous_projection is None:
                x = g.reshape(x, [1, rows // 2, s["input_dimension"], 2])
                x = g.transpose(x, [0, 1, 3, 2])
            x = g.reshape(x, [1, 1, rows, s["input_dimension"]])
        stage = f"codec.stages.{2*index}."
        x = g.linear(stage + "input_proj", x)
        updates = []

        def rotate(z):
            if self.bf16 and self.compiler_part is None:
                z = g.cast(z, ScalarType.float32)
            if not fold_layouts:
                pairs = g.reshape(z, [1, heads * rows, dim // 2, 2])
                z = g.reshape(g.transpose(pairs, [0, 1, 3, 2]), [1, heads, rows, dim])
            rotated = g.rope(z, inputs["cos"], inputs["sin"])
            # Q and K can both stay in split-half order for the dot product.
            return g.cast(rotated, ScalarType.bfloat16) if self.bf16 and self.compiler_part is None else rotated

        def residual_projection(name, data, scale_name):
            # Fold the learned gain into each output channel of the projection.
            gain = g.parameter(scale_name)
            return g.linear(
                name,
                data,
                weight_process_func=lambda w: w * gain[:, None, None, None],
                bias_process_func=lambda b: b * gain,
            )

        qkv_order = _projection_output_order(_split_half_qkv_order(heads, dim)) if fold_layouts else {}
        for i in range(s["num_layers"]):
            name = stage + f"layers.{i}."
            qkv = g.linear(name + "qkv", g.layer_norm(name + "norm1", x), **qkv_order)
            parts = [
                g.transpose(
                    g.reshape(
                        g.slice(qkv, axis=3, start=j * width, stop=(j + 1) * width),
                        [1, rows, heads, dim],
                    ),
                    [0, 2, 1, 3],
                )
                for j in range(3)
            ]
            q, k, v = rotate(parts[0]), rotate(parts[1]), parts[2]
            updates.extend([k, v])
            attended = g.attention(
                q,
                g.concat([inputs[f"k{i}"], k], 2),
                g.concat([inputs[f"v{i}"], v], 2),
                mask=inputs["mask"],
                score_scale=dim**-0.5,
            )
            mix = g.reshape(g.transpose(attended, [0, 2, 1, 3]), [1, 1, rows, width])
            x = g.add(x, residual_projection(name + "attention_out", mix, name + "attention_scale"))
            hidden = g.linear(name + "ffn.0", g.layer_norm(name + "norm2", x))
            ffn = residual_projection(
                name + "ffn.3", g.activation(hidden, self.activation), name + "ffn_scale"
            )
            x = g.add(x, ffn)
        if s["output_dimension"] is not None:
            # Emit each child time row contiguously for the next fused stage.
            output_order = {}
            if fold_layouts and index + 1 < len(self.config["stages"]):
                by_time = np.arange(s["output_dimension"]).reshape(-1, 2).T.ravel()
                output_order = _projection_output_order(by_time)
            x = g.linear(stage + "output_proj", x, **output_order)
        return x, updates

    def fused(self, frames):
        """Decode one chunk into two spectra and the next streaming state in one graph."""
        stages = range(len(self.config["stages"]))
        sections = {
            "latent": self._latent_shapes(frames),
            **{f"stage{i}": self._stage_state_shapes(i, frames) for i in stages},
            "head": self.head.tail_shapes(),
        }
        shapes = {
            f"{section}_{name}": shape
            for section, ports in sections.items()
            for name, shape in ports.items()
        }
        positions = {
            f"stage{i}_{name}": np.float32 for i in stages for name in ("cos", "sin")
        } if self.compiler_part is None else {}
        g = self._graph(f"zac_fused_{frames}", shapes, input_dtypes=positions)
        inputs = {
            section: {name: g.inputs[f"{section}_{name}"] for name in ports}
            for section, ports in sections.items()
        }

        features, updates = self._latent_nodes(g, frames, inputs["latent"])
        if self.bf16 and self.compiler_part is None:
            features = g.cast(features, ScalarType.bfloat16)
        fold_layouts = frames == 4 and self.compiler_part is not None
        for i in stages:
            features, kv = self._stage_nodes(
                g, i, frames, features, inputs[f"stage{i}"], fold_layouts=fold_layouts
            )
            updates.extend(kv)
        spectra, tails = self.head.nodes(g, frames * 16, features, inputs["head"])
        g.finish([*updates, *spectra, *tails])
        return g

    def run(self, index, frames, inputs, use_jax):
        if frames not in (1, 2, 4):
            raise ValueError("ZAC graphs accept one, two or four codec frames")
        key = (index, frames)
        if key not in self.graphs:
            self.graphs[key] = (
                self.latent(frames) if index == -1 else self.stage(index, frames)
            )
        return self.graphs[key].run(**inputs, use_jax=use_jax)
