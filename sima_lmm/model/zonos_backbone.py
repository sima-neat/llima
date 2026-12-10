"""ZONOS static prefill/decode ModelGraph parts and host reference executor."""

from dataclasses import dataclass, field

import numpy as np
import torch
from afe.ir.tensor_type import ScalarType

from sima_lmm.model.language_cache_model import cached_attention
from sima_lmm.model.zonos_recurrent_layer import ZonosLayerParts


class BackboneParts(ZonosLayerParts):
    def norm(self):
        g = self._graph("input_norm", {"x": (1, 1, self.rows, self.config["dim"])})
        g.finish([g.rms_norm(None, g.inputs["x"], epsilon=self.config["norm_eps"])])
        return g

    def dense(self):
        c = self.config
        g = self._graph("dense", {"bank": (1, self.rows, 2, c["dim"])})
        x = g.rms_norm(
            self.base + ".ffn_norm", self._bank_read(g, 1), epsilon=c["norm_eps"]
        )
        f = f"layers.{self.index}.feed_forward."
        x = g.mul(
            g.linear(f + "up_proj", x),
            g.activation(g.linear(f + "gate_proj", x), "silu"),
        )
        g.finish([g.linear(self.base + ".feed_forward.w_out", x)])
        return g

    def attention_pre(self, *, native=False):
        c, r = self.config, self.rows
        h, kv, d = c["n_heads"], c["n_kv_heads"], c["head_dim"]
        prefix = self.base + ".attention."
        g = self._graph(
            "gqa_pre",
            {
                "bank": (1, r, 2 * self.index + 1, c["dim"]),
                "cos": (1, 1, r, d // 2),
                "sin": (1, 1, r, d // 2),
            },
            input_dtypes={} if native else {"cos": np.float32, "sin": np.float32},
        )
        x = g.rms_norm(
            self.base + ".attention_norm",
            self._bank_read(g, 2 * self.index),
            epsilon=c["norm_eps"],
        )

        def heads(name, count):
            y = g.linear(name, x)
            return g.split_heads(y, count)

        def rotate(y, count):
            if self.bf16 and not native:
                y = g.cast(y, ScalarType.float32)
            # Move even/odd components into adjacent half-vectors. Q and K share this layout.
            pairs = g.reshape(y, [1, count * r, d // 2, 2])
            y = g.reshape(g.transpose(pairs, [0, 1, 3, 2]), [1, count, r, d])
            out = g.rope(y, g.inputs["cos"], g.inputs["sin"])
            return g.cast(out, ScalarType.bfloat16) if self.bf16 and not native else out

        q = g.rms_norm(None, heads(prefix + "wq", h), epsilon=1e-6)
        temp = np.abs(g.parameter(prefix + "temp")).reshape(1, h, 1, 1)
        q = rotate(g.mul(q, g.constant(temp)), h)
        view = f"layers.{self.index}.attention."
        k = rotate(g.rms_norm(None, heads(view + "k_proj", kv), epsilon=1e-6), kv)
        gate = g.sigmoid(g.linear(prefix + "gater", x))
        g.finish([q, k, heads(view + "v_proj", kv), gate])
        return g

    def attention_cache(self, capacity):
        c, r = self.config, self.rows
        h, kv, d = c["n_heads"], c["n_kv_heads"], c["head_dim"]
        g = self._graph(
            f"gqa_cache_{capacity}",
            {
                "q": (1, h, r, d),
                "k": (1, kv, capacity, d),
                "v": (1, kv, capacity, d),
                "mask": (1, 1, r, capacity),
            },
        )
        g.finish(
            [
                cached_attention(
                    g,
                    g.inputs["q"],
                    g.inputs["k"],
                    g.inputs["v"],
                    mask=g.inputs["mask"],
                    score_scale=d**-0.5,
                )
            ]
        )
        return g

    def attention_post(self, *, merged=False):
        c, r = self.config, self.rows
        h, d = c["n_heads"], c["head_dim"]
        shape = (1, 1, r, h * d) if merged else (1, h, r, d)
        g = self._graph("gqa_post", {"out": shape, "gate": (1, 1, r, h)})
        gate = g.transpose(g.inputs["gate"], [0, 3, 2, 1])
        out = g.split_heads(g.inputs["out"], h) if merged else g.inputs["out"]
        y = g.merge_heads(g.mul(out, gate))
        g.finish([g.linear(self.base + ".attention.wo", y)])
        return g

    def shared_expert(self, rows):
        c = self.config
        latent, hidden = c["moe_routed_dim"], c["moe_hidden"]
        inputs = dict(
            latent=(1, 1, rows, latent),
            packed=(1, 1, 2 * hidden, latent),
            down=(1, 1, latent, hidden),
        )
        if self.int8_weights is not None:
            raise ValueError("INT8 experts require native quantized projections")
        g = self._graph(f"dispatched_expert_{rows}", inputs)
        flat = g.matmul(g.inputs["latent"], g.inputs["packed"], transpose_b=True)
        gate = g.slice(flat, axis=3, start=0, stop=hidden)
        up = g.slice(flat, axis=3, start=hidden, stop=2 * hidden)
        g.finish(
            [
                g.matmul(
                    g.mul(g.activation(gate, "silu"), up),
                    g.inputs["down"],
                    transpose_b=True,
                )
            ]
        )
        return g

    def quantized_expert(self, expert, rows):
        """Bind an INT8 expert to two ConvQuant projections, including dynamic row quantization."""
        c = self.config
        hidden = c["moe_hidden"]
        if (
            self.int8_weights is None
            or not 0 <= expert < c["n_experts"]
            or rows != self.rows
        ):
            raise ValueError("Expected a valid W8 expert ID and dispatch width")
        g = self._graph(
            f"w8_expert_{expert}_{rows}", {"latent": (1, 1, rows, c["moe_routed_dim"])}
        )

        def project(x, kind):
            name = f"layers.{self.index}.feed_forward.experts.{expert}.{kind}"
            params = self.int8_weights.expert_matrix(self.index, expert, kind)
            return g.linear(
                name,
                x,
                get_param_func=lambda _: params,
                check_param_func=lambda k: k == name + ".weight",
                relocatable=True,
            )

        packed = project(g.inputs["latent"], "gate_up_proj")
        gate = g.slice(packed, axis=3, start=0, stop=hidden)
        up = g.slice(packed, axis=3, start=hidden, stop=2 * hidden)
        g.finish([project(g.mul(g.activation(gate, "silu"), up), "down_proj")])
        return g

    def head(self, *, raw_logits=False):
        c = self.config
        g = self._graph("audio_head", {"bank": (1, 1, 2 * c["n_layers"] + 1, c["dim"])})
        x = g.rms_norm(
            "lm.out_norm", self._bank_read(g, 2 * c["n_layers"]), epsilon=c["norm_eps"]
        )
        # Project the final valid row only. Separate heads keep each projection bounded.
        logits = [g.linear(f"audio_head.{i}", x) for i in range(c["n_codebooks"])]
        flat = g.concat(logits, 2)
        if raw_logits:
            g.finish([flat])
            return g
        if self.bf16:
            flat = g.cast(flat, ScalarType.float32)
        cap = c["loss_softcap"]

        def scalar(v):
            return g.constant(v, dtype=np.float32)

        g.finish(
            [
                g.sub(
                    g.mul(g.sigmoid(g.mul(flat, scalar(2 / cap))), scalar(2 * cap)),
                    scalar(cap),
                )
            ]
        )
        return g


@dataclass
class BackboneState:
    position: int = 0
    histories: dict = field(default_factory=dict)
    deltas: dict = field(default_factory=dict)
    kv: dict = field(default_factory=dict)

    def fork(self):
        # The runner replaces history and delta arrays, and writes only fresh KV buffers.
        return BackboneState(
            self.position, self.histories.copy(), self.deltas.copy(), self.kv.copy()
        )

    def commit(self, next_state):
        self.position = next_state.position
        self.histories, self.deltas, self.kv = (
            next_state.histories,
            next_state.deltas,
            next_state.kv,
        )


class ZonosBackbone:
    """Host execution of static 128-row blocks and single-row decode at capacity 512."""

    capacity = 512
    group = 128

    def __init__(self, source, *, bf16=True, int8_weights=None, grouped_prefill=True):
        if int8_weights is not None and (not bf16 or int8_weights.source is not source):
            raise ValueError("INT8 overlay requires its matching BF16 source")
        self.int8_weights = int8_weights
        self.grouped_prefill = grouped_prefill
        self.source, self.c, self.bf16 = source, source.config["lm"], bf16
        self.parts = {
            (i, r): BackboneParts(
                source,
                i,
                bf16=bf16,
                bf16_state=False,
                rows=r,
                int8_weights=int8_weights,
            )
            for i in range(len(source.layers))
            for r in (1, self.group)
        }
        self.dtype = self.parts[0, 1].dtype
        self.graphs = {}
        self.tables = [
            source.tensor(f"lm.multi_embedder.embedders.{i}.weight")
            for i in range(self.c["n_codebooks"] + 1)
        ]
        self.weights = {}

    def embed(self, row):
        dtype = torch.bfloat16 if self.bf16 else torch.float32
        return (
            sum(
                table[row[:, i].long()].to(dtype) for i, table in enumerate(self.tables)
            )
            .float()
            .numpy()
        )

    def _run(self, i, r, part, inputs, *args, jax=False):
        key = (i, r, part, args)
        if key not in self.graphs:
            self.graphs[key] = getattr(self.parts[i, r], part)(*args)
        return self.graphs[key].run(**inputs, use_jax=jax)

    def _experts(self, i, r, latent, ids, valid, jax):
        prefix = f"lm.layers.{i}.feed_forward.experts."
        if self.int8_weights is None and i not in self.weights:
            self.weights[i] = tuple(
                self.source.tensor(prefix + name)
                for name in ("gate_up_proj", "down_proj")
            )
        results = np.zeros((2, r, self.c["moe_routed_dim"]), self.dtype)
        latent = latent.astype(self.dtype, copy=False)
        for expert in np.unique(ids[:valid]):
            tokens, ranks = np.where(ids[:valid] == expert)

            # Use the native BF16 bytes directly when possible.
            def plane(t):
                t = t[int(expert)].contiguous()
                a = (
                    t.view(torch.uint16).numpy().view(self.dtype)
                    if self.bf16
                    else t.float().numpy()
                )
                return a[None, None]

            if self.int8_weights is None:
                w, down = map(plane, self.weights[i])
                operands = dict(packed=w, down=down)
                layer, part, args = 0, "shared_expert", (r,)
            else:
                operands = {}
                layer, part, args = i, "quantized_expert", (int(expert), r)
            (value,) = self._run(
                layer, r, part, dict(latent=latent, **operands), *args, jax=jax
            )
            results[ranks, tokens] = value[0, 0, tokens]
        return results

    def block(self, embeddings, valid, state, *, trace=None, jax=False, project=True):
        x = np.asarray(embeddings)
        r = len(x)
        c = self.c
        t = state.position
        if r not in (1, self.group) or x.shape != (r, c["dim"]) or not 1 <= valid <= r:
            raise ValueError("Invalid ZONOS block shape or valid row count")
        if t + valid > self.capacity:
            raise ValueError("ZONOS context exhausted")

        destination, state = state, state.fork()

        def run(i, part, inputs, *args):
            return self._run(i, r, part, inputs, *args, jax=jax)

        def dt(a):
            return a.astype(self.dtype, copy=False)

        x = x.copy()
        x[valid:] = 0
        (first,) = run(0, "norm", dict(x=dt(x[None, None])))
        bank = dt(first.reshape(1, r, 1, -1))
        rows = np.arange(r) + t
        angles = np.outer(
            rows,
            c["rope_theta"]
            ** (-np.arange(0, c["head_dim"], 2, dtype=np.float32) / c["head_dim"]),
        ).astype(np.float32)
        validmask = (np.arange(r) < valid).astype(np.float32).reshape(1, 1, r, 1)
        for i, schedule in enumerate(self.source.layers):
            if schedule.mixer == "gdn":
                h, d = c["gdn_heads"], c["gdn_head_dim"]
                if i not in state.histories:
                    state.histories[i] = np.zeros(
                        (1, 1, c["gdn_kernel"] - 1, 3 * h * d), self.dtype
                    )
                    state.deltas[i] = np.zeros((1, h, d, d), np.float32)
                feat, z, a, b, history, _ = run(
                    i, "mixer_pre", dict(bank=bank, history=state.histories[i])
                )
                grouped = r > 1 and self.grouped_prefill
                recurrence_dtype = self.dtype if grouped else np.float32
                args = {
                    name: value.astype(recurrence_dtype, copy=False)
                    for name, value in (
                        ("features", feat),
                        ("a", a),
                        ("b", b),
                        ("delta", state.deltas[i]),
                    )
                }
                if r > 1:
                    args["valid"] = validmask.astype(recurrence_dtype, copy=False)
                out, delta = run(i, "recurrence", args, grouped)
                state.histories[i] = dt(
                    history[:, :, valid - 1 : valid + c["gdn_kernel"] - 2]
                ).copy()
                state.deltas[i] = delta
                (mix,) = run(i, "mixer_post", dict(out=dt(out), z=dt(z)))
            else:
                q, k, v, gate = run(
                    i,
                    "attention_pre",
                    dict(
                        bank=bank,
                        cos=np.cos(angles)[None, None],
                        sin=np.sin(angles)[None, None],
                    ),
                )
                if i not in state.kv:
                    shape = (1, c["n_kv_heads"], self.capacity, c["head_dim"])
                    state.kv[i] = (
                        np.zeros(shape, self.dtype),
                        np.zeros(shape, self.dtype),
                    )
                else:
                    state.kv[i] = tuple(buf.copy() for buf in state.kv[i])
                kc, vc = state.kv[i]
                kc[:, :, t : t + valid] = k[:, :, :valid]
                vc[:, :, t : t + valid] = v[:, :, :valid]
                mask = np.where(
                    np.arange(self.capacity)[None, :]
                    <= np.minimum(rows, t + valid - 1)[:, None],
                    0.0,
                    -1e9,
                )
                (out,) = run(
                    i,
                    "attention_cache",
                    dict(q=dt(q), k=kc, v=vc, mask=dt(mask[None, None])),
                    self.capacity,
                )
                (mix,) = run(i, "attention_post", dict(out=dt(out), gate=dt(gate)))
            bank = np.concatenate([bank, dt(mix.reshape(1, r, 1, -1))], axis=2)
            ids = None
            if schedule.ffn == "dense":
                (ffn,) = run(i, "dense", dict(bank=bank))
            else:
                # After the last mixer has updated its state, only the FFN for
                # the head row is consumed. Layer traces still request every row.
                if i == len(self.source.layers) - 1 and trace is None and r > 1:
                    if not project:
                        break
                    bank = bank[:, valid - 1 : valid]
                ffn_rows = bank.shape[1]
                ffn_valid = min(valid, ffn_rows)
                scores, latent, _ = self._run(
                    i, ffn_rows, "router", dict(bank=bank), jax=jax
                )
                choices, _ = self._run(
                    i, ffn_rows, "select_experts", dict(scores=scores), jax=jax
                )
                ids = choices.reshape(ffn_rows, 2).astype(np.intp)
                values = self._experts(i, ffn_rows, latent, ids, ffn_valid, jax)
                selected = np.take_along_axis(scores, choices.astype(np.intp), axis=-1)
                ffn, _ = self._run(
                    i,
                    ffn_rows,
                    "combine",
                    dict(
                        scores=selected,
                        first=values[0][None, None],
                        second=values[1][None, None],
                    ),
                    jax=jax,
                )
            bank = np.concatenate([bank, dt(ffn.transpose(0, 2, 1, 3))], axis=2)
            if trace is not None:
                trace(
                    i,
                    mix[0, 0, :valid],
                    ffn[0, 0, :valid],
                    None if ids is None else ids[:valid],
                    state,
                )
        state.position += valid
        if project:
            (y,) = self._run(
                0, 1, "head", dict(bank=bank[:, :valid][:, -1:]), jax=jax
            )
            logits = y.reshape(c["n_codebooks"], -1)
        else:
            logits = None
        destination.commit(state)
        return logits

    def prefill(self, embeddings, state, **kwargs):
        n = len(embeddings)
        if not n or state.position + n > self.capacity:
            raise ValueError("ZONOS prompt exceeds available context or is empty")
        destination, state = state, state.fork()
        for start in range(0, n, self.group):
            valid = min(n - start, self.group)
            block = np.zeros((self.group, self.c["dim"]), np.float32)
            block[:valid] = embeddings[start : start + valid]
            logits = self.block(
                block, valid, state, project=start + valid == n, **kwargs
            )
        destination.commit(state)
        return logits
