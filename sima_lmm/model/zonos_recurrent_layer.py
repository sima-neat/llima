"""Static single-row and 128-row ModelGraph parts for a ZONOS GDN layer with a latent MoE FFN."""

from pathlib import Path

import numpy as np
from afe.ir.tensor_type import ScalarType

from sima_lmm.hf.zonos import ZonosCheckpoint, ZonosPartSource
from sima_lmm.model.language_linear_model import (
    GroupedDeltaNet,
    gated_delta_conv,
    normalize_delta_qk,
    recurrent_delta_step,
)
from sima_lmm.model.model_graph import ModelGraph, Node, activation_dtype, tensor_type


class ZonosLayerParts:
    """Build reusable parts. The caller dispatches the two expert IDs returned by the router."""

    def __init__(
        self,
        source: ZonosCheckpoint,
        index: int,
        *,
        bf16: bool,
        bf16_state: bool,
        rows: int = 1,
        output_dir: Path = Path("."),
        int8_weights=None,
    ):
        if not 0 <= index < len(source.layers):
            raise ValueError(f"Invalid ZONOS layer index {index}")
        if rows not in (1, 128):
            raise ValueError(f"Unsupported ZONOS graph width {rows}")
        self.int8_weights = int8_weights
        self.rows = rows
        self.source = source
        self.index = index
        self.config = source.config["lm"]
        self.bf16 = bf16
        self.bf16_state = bf16_state
        self.dtype = activation_dtype(not bf16)
        self.state_dtype = activation_dtype(not bf16_state)
        self.base = f"lm.layers.{index}"
        self.output_dir = output_dir

    def _graph(
        self, part: str, inputs: dict, *, fp32: bool = False, input_dtypes=None
    ) -> ModelGraph:
        width = "single" if self.rows == 1 else f"{self.rows}row"
        name = f"zonos_{self.index}_{width}_{part}"
        if self.int8_weights is not None:
            if self.int8_weights.shared:
                name += "_w8_shared"
            elif self.int8_weights.head_only:
                name += "_w8_experts_head"
            else:
                name += "_w8_experts"
        source = ZonosPartSource(
            self.source,
            name,
            self.output_dir,
            self.int8_weights,
        )
        return ModelGraph(
            source, inputs, fp32 or not self.bf16, input_dtypes=input_dtypes
        )

    def _bank_input(self, graph):
        return graph.inputs["bank"]

    def _bank_read(self, graph: ModelGraph, site: int) -> Node:
        # The bank's depth is a spatial axis. The softmax spans sources for one row.
        bank = self._bank_input(graph)
        query = graph.parameter("lm.block_attnres_queries")[site]
        eps = self.config["norm_eps"]
        keys = graph.rms_norm(None, bank, epsilon=eps)
        score = graph.matmul(keys, graph.constant(query.reshape(1, 1, -1, 1)))
        weights = graph.softmax(graph.transpose(score, [0, 1, 3, 2]))
        return graph.reshape(
            graph.matmul(weights, bank),
            [1, 1, tensor_type(bank).shape[1], self.config["dim"]],
        )

    def mixer_pre(self) -> ModelGraph:
        c = self.config
        h, d = c["gdn_heads"], c["gdn_head_dim"]
        inner, kernel = h * d, c["gdn_kernel"]
        size = 3 * inner
        graph = self._graph(
            "mixer_pre",
            {
                "bank": (1, self.rows, 2 * self.index + 1, c["dim"]),
                "history": (1, 1, kernel - 1, size),
            },
        )
        inputs = self._gdn_inputs(graph)
        graph.finish(inputs)
        return graph

    def _gdn_inputs(self, graph):
        c = self.config
        h = c["gdn_heads"]
        inner = h * c["gdn_head_dim"]
        size = 3 * inner
        prefix = self.base + ".attention"
        mixed = self._bank_read(graph, 2 * self.index)
        x = graph.rms_norm(self.base + ".attention_norm", mixed, epsilon=c["norm_eps"])
        proj = graph.linear(prefix + ".in_proj", x)

        def channels(start, stop):
            return graph.slice(proj, axis=3, start=start, stop=stop)

        current = channels(0, size)
        features, history = gated_delta_conv(
            graph, prefix + ".conv", graph.inputs["history"], current
        )
        return [features, channels(size, 4 * inner), channels(4 * inner, 4 * inner + h),
                channels(4 * inner + h, 4 * inner + 2 * h), history, x]

    def recurrence(self, grouped=False) -> ModelGraph:
        """Use the shared grouped update for prefill or the FP32 sequential reference."""
        if grouped and self.rows == 1:
            raise ValueError("Grouped prefill needs multiple rows")
        c = self.config
        h, d = c["gdn_heads"], c["gdn_head_dim"]
        inner = h * d
        name = "recurrence_bf16_state" if self.bf16_state else "recurrence_fp32_state"
        graph = self._graph(
            "grouped_delta" if grouped else name,
            {
                "features": (1, 1, self.rows, 3 * inner),
                "a": (1, 1, self.rows, h),
                "b": (1, 1, self.rows, h),
                "delta": (1, h, d, d),
                **({"valid": (1, 1, self.rows, 1)} if self.rows > 1 else {}),
            },
            fp32=not grouped,
            input_dtypes={} if grouped else {"delta": self.state_dtype},
        )

        inputs = graph.inputs
        graph.finish(self._delta(graph, inputs["features"], inputs["a"], inputs["b"],
                                 inputs["delta"], grouped, host_reference=True))
        return graph

    def _delta(self, graph, features, a, b, state, grouped, *, host_reference):
        h, d = self.config["gdn_heads"], self.config["gdn_head_dim"]
        inner = h * d
        prefix = self.base + ".attention"
        def heads(i):
            part = graph.slice(
                features, axis=3, start=i * inner, stop=(i + 1) * inner
            )
            return graph.split_heads(part, h)

        q, k, v = (heads(i) for i in range(3))
        q, k, q_norm, k_norm = normalize_delta_qk(graph, q, k, d)
        dt = graph.constant(graph.parameter(prefix + ".dt_bias").reshape(1, 1, 1, h))
        rate = graph.constant(
            -np.exp(graph.parameter(prefix + ".A_log")).reshape(1, 1, 1, h)
        )
        log_decay = graph.mul(rate, graph.softplus(graph.add(a, dt)))
        beta = graph.sigmoid(b)
        if grouped:
            valid = graph.inputs["valid"]
            beta = graph.mul(graph.split_heads(beta, h), valid)
            log_decay = graph.mul(graph.split_heads(log_decay, h), valid)
            out, state, *_ = GroupedDeltaNet(self.rows, h, d).build(
                graph, q, k, q_norm, k_norm, v, beta, log_decay, state
            )
            return out, state

        decay = graph.exp(log_decay)
        if host_reference and self.bf16_state:
            state = graph.cast(state, ScalarType.float32)
        if self.rows > 1:
            valid = graph.inputs["valid"]
            decay = graph.add(
                graph.mul(decay, valid),
                graph.add(graph.mul(valid, graph.constant(-1.0)), graph.constant(1.0)),
            )
            beta = graph.mul(beta, valid)
        decay = graph.transpose(decay, [0, 3, 2, 1])
        beta = graph.transpose(beta, [0, 3, 2, 1])
        outputs = []
        for i in range(self.rows):
            step = (
                [
                    graph.slice(node, axis=2, start=i, stop=i + 1)
                    for node in (q, k, v, beta, decay)
                ]
                if self.rows > 1
                else (q, k, v, beta, decay)
            )
            out, state = recurrent_delta_step(graph, *step, state)
            outputs.append(out)
        out = graph.concat(outputs, 2) if len(outputs) > 1 else outputs[0]
        if host_reference and self.bf16_state:
            state = graph.cast(state, ScalarType.bfloat16)
        return out, state

    def mixer_post(self) -> ModelGraph:
        c = self.config
        h, d = c["gdn_heads"], c["gdn_head_dim"]
        inner = h * d
        prefix = self.base + ".attention"
        graph = self._graph(
            "mixer_post", {"out": (1, h, self.rows, d), "z": (1, 1, self.rows, inner)}
        )
        graph.finish([self._gdn_output(graph, graph.inputs["out"], graph.inputs["z"])])
        return graph

    def _gdn_output(self, graph, out, z):
        h, d = self.config["gdn_heads"], self.config["gdn_head_dim"]
        prefix = self.base + ".attention"
        out = graph.rms_norm(None, out, epsilon=1e-5)
        out = graph.mul(
            out,
            graph.constant(graph.parameter(prefix + ".out_weight").reshape(1, 1, 1, d)),
        )
        z = graph.split_heads(z, h)
        gated = graph.mul(out, graph.activation(z, "silu"))
        value = graph.linear(prefix + ".wo", graph.merge_heads(gated))
        return value

    def linear_mixer(self):
        """One stateful MLA graph per layer and width, using the Qwen delta builders."""
        c = self.config
        h, d = c["gdn_heads"], c["gdn_head_dim"]
        shapes = {
            "bank": (1, self.rows, 2 * self.index + 1, c["dim"]),
            "history": (1, 1, c["gdn_kernel"] - 1, 3 * h * d),
            "delta": (1, h, d, d),
        }
        if self.rows > 1:
            shapes["valid"] = (1, 1, self.rows, 1)
        graph = self._graph("linear", shapes)
        features, z, a, b, history, _ = self._gdn_inputs(graph)
        out, state = self._delta(graph, features, a, b, graph.inputs["delta"],
                                 self.rows > 1, host_reference=False)
        graph.finish([self._gdn_output(graph, out, z), history, state])
        return graph

    def router(self, *, include_normalized=True) -> ModelGraph:
        c = self.config
        prefix = self.base + ".feed_forward"
        graph = self._graph(
            "router", {"bank": (1, self.rows, 2 * self.index + 2, c["dim"])}
        )
        x = graph.rms_norm(
            self.base + ".ffn_norm",
            self._bank_read(graph, 2 * self.index + 1),
            epsilon=c["norm_eps"],
        )
        normalized = graph.rms_norm(
            prefix + ".router.rmsnorm_eda", x, epsilon=c["norm_eps"]
        )
        scores = graph.linear(prefix + ".router.router_linear", normalized)
        latent = graph.linear(prefix + ".latent_down", x)
        graph.finish([scores, latent, x] if include_normalized else [scores, latent])
        return graph

    def select_experts(self) -> ModelGraph:
        c = self.config
        graph = self._graph(
            "top2", {"scores": (1, 1, self.rows, c["n_experts"])}, fp32=True
        )
        bias = graph.constant(
            graph.parameter(
                self.base + ".feed_forward.router.balancing_biases"
            ).reshape(1, 1, 1, -1)
        )
        adjusted = graph.sub(graph.inputs["scores"], bias)
        _, indices = graph.topk(adjusted, c["moe_topk"])
        graph.finish([indices, adjusted])
        return graph

    def expert(self, index: int) -> ModelGraph:
        c = self.config
        if not 0 <= index < c["n_experts"]:
            raise ValueError(f"Invalid expert {index}")
        prefix = f"layers.{self.index}.feed_forward.experts.{index}"
        graph = self._graph(
            f"expert_{index}", {"latent": (1, 1, 1, c["moe_routed_dim"])}
        )
        x = graph.inputs["latent"]
        gate = graph.activation(graph.linear(prefix + ".gate_proj", x), "silu")
        result = graph.linear(
            prefix + ".down_proj", graph.mul(gate, graph.linear(prefix + ".up_proj", x))
        )
        graph.finish([result])
        return graph

    def combine(self) -> ModelGraph:
        width = self.config["moe_routed_dim"]
        graph = self._graph(
            "combine",
            {
                "scores": (1, 1, self.rows, 2),
                "first": (1, 1, self.rows, width),
                "second": (1, 1, self.rows, width),
            },
            input_dtypes={"scores": np.float32},
        )
        weights = graph.softmax(graph.inputs["scores"])
        weighted = []
        for i, name in enumerate(("first", "second")):
            weight = graph.create_slice_node(weights, [i], [i + 1], [1], [3])
            expert = graph.inputs[name]
            if self.bf16:
                expert = graph.cast(expert, ScalarType.float32)
            part = graph.mul(expert, weight)
            weighted.append(
                graph.cast(part, ScalarType.bfloat16) if self.bf16 else part
            )
        result = graph.linear(
            self.base + ".feed_forward.latent_up", graph.add(*weighted)
        )
        graph.finish([result, weights])
        return graph


class ZonosRecurrentLayer(ZonosLayerParts):
    """Single-row GDN/MoE layer used for isolated recurrent-layer verification."""

    def __init__(self, source, index, **kwargs):
        super().__init__(source, index, **kwargs)
        schedule = source.layers[index]
        if (schedule.mixer, schedule.ffn) != ("gdn", "moe"):
            raise ValueError(
                f"ZONOS layer {index} is {schedule.mixer}/{schedule.ffn}; expected gdn/moe"
            )
