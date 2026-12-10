"""Static, causal 240 Hz ZAC-1 ConvNeXt head with six history rows per block."""

from pathlib import Path
import numpy as np

from sima_lmm.hf.zonos import ZonosCheckpoint, ZonosPartSource
from sima_lmm.model.model_graph import ModelGraph, activation_dtype


def channel_norm(g, x, name, epsilon):
    y = g.create_layer_norm_node(x, -1, float(np.float32(epsilon)))
    return g.add(
        g.mul(y, g.constant(g.parameter(name + ".weight"))),
        g.constant(g.parameter(name + ".bias")),
    )


def causal_convnext(g, name, x, history, rows, history_rows, activation):
    signal = g.concat([history, x], 2)
    tail = g.slice(signal, axis=2, start=rows, stop=rows + history_rows)
    conv = g.conv(name + "dwconv", signal, is_depthwise=True)
    hidden = g.linear(name + "pwconv1", channel_norm(g, conv, name + "norm", 1e-6))
    return g.add(x, g.linear(name + "pwconv2", g.activation(hidden, activation))), tail


class ZacSpectralHead:
    """A session owns the tails returned by run(). Graphs and weights can be reused."""

    def __init__(
        self,
        source: ZonosCheckpoint,
        *,
        bf16: bool,
        bf16_gelu="gelu_tanh",
        output_dir=Path("."),
        compiler_part=None,
    ):
        self.compiler_part = compiler_part
        self.source = source
        codec = source.config["codec"]
        self.channels = codec["stages"][-1]["d_model"]
        self.depth = codec["head_depth"]
        self.n_ffts = tuple(codec["n_ffts"])
        if bf16_gelu not in ("gelu", "gelu_tanh"):
            raise ValueError("Unsupported ZAC head GELU")
        self.activation = bf16_gelu if bf16 or compiler_part else "gelu"
        self.bf16 = bf16
        self.dtype = activation_dtype(not bf16)
        self.output_dir = output_dir
        self.graphs = {}
        kernel = source.tensor("codec.head.blocks.0.dwconv.weight").shape[-1]
        self.history_rows = kernel - 1

    def empty_tails(self):
        return np.zeros((self.depth, self.history_rows, self.channels), self.dtype)

    def build(self, rows):
        if rows not in (16, 32, 64):
            raise ValueError("ZAC spectral head expects 16, 32 or 64 rows at 240 Hz")
        source = self.compiler_part or ZonosPartSource(
            self.source, f"zac_head_{rows}rows_{self.activation}", self.output_dir
        )
        inputs = {"features": (1, 1, rows, self.channels)}
        inputs.update(
            {
                f"tail_{i}": (1, 1, self.history_rows, self.channels)
                for i in range(self.depth)
            }
        )
        g = ModelGraph(source, inputs, not self.bf16)

        x = g.inputs["features"]
        tails = []
        for i in range(self.depth):
            x, tail = causal_convnext(
                g,
                f"codec.head.blocks.{i}.",
                x,
                g.inputs[f"tail_{i}"],
                rows,
                self.history_rows,
                self.activation,
            )
            tails.append(tail)
        norm = channel_norm(g, x, "codec.head.norm", 1e-6)
        spectra = [
            g.linear(f"codec.head.outs.{i}", norm) for i in range(len(self.n_ffts))
        ]
        g.finish([*spectra, *tails])
        return g

    def run(self, features, tails, *, use_jax=False):
        """Return two [rows,n_fft+2] spectra and the next [blocks,6,channels] history."""
        rows = len(features)
        if features.shape != (rows, self.channels) or tails.shape != (
            self.depth,
            self.history_rows,
            self.channels,
        ):
            raise ValueError("Invalid ZAC features or ConvNeXt history shape")
        if rows not in self.graphs:
            self.graphs[rows] = self.build(rows)
        inputs = {
            f"tail_{i}": x[None, None].astype(self.dtype, copy=False)
            for i, x in enumerate(tails)
        }
        values = self.graphs[rows].run(
            features=features[None, None].astype(self.dtype, copy=False),
            use_jax=use_jax,
            **inputs,
        )
        branches = len(self.n_ffts)
        return [v[0, 0] for v in values[:branches]], np.stack(
            [v[0, 0] for v in values[branches:]]
        ).astype(self.dtype)
