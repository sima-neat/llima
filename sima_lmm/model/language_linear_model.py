import math
import numpy as np
from dataclasses import dataclass

from sima_lmm.model.base import LayerConfiguration, LoraGenMode
from sima_lmm.model.language_part_base import LanguagePartBaseModel
from sima_lmm.model.model_graph import ModelGraph, Node, tensor_type
from sima_lmm.utils import mla_row_size


class GatedDeltaNetBuilder:
    """Graph builder of one Gated DeltaNet mixer, shared by every graph holding one.

    A mix-in for LanguagePartBaseModel subclasses (it reads ``cfg`` and the checkpoint
    tensors through them) that define ``gated_delta_tokens``, the rows the mixer runs over:
    1, 4, 8, 16 or a multiple of 32.
    """

    @property
    def gated_delta_tokens(self) -> int:
        raise NotImplementedError

    @property
    def _delta_block_size(self) -> int:
        return min(self.gated_delta_tokens, 32)

    @property
    def gated_delta_chunk_rows(self) -> int | None:
        """Rows per delta-rule chunk of a multi-row mixer (the configuration's
        ``gated_delta_chunk_rows``); None = one chunk over all rows. Chunks hold the per-chunk
        work at chunk x chunk and carry the recurrent state from one chunk to the next, so the
        cost grows linearly with the rows instead of with their cube."""
        return getattr(self.cfg, "gated_delta_chunk_rows", None)

    @property
    def _delta_chunk(self) -> int | None:
        """Rows per chunk of the chunked delta rule, or None for the single-chunk graph (and a
        single row). With the configuration's ``fused_graph_forms``, rows that fit one chunk are
        one chunk of the chunked delta rule (its forms: per-head scalars without a channel slice
        per head, one [q; k].k product, native slices for the inverse's unaligned blocks, the
        output gate token-major; the products' constants regrouped)."""
        tokens, chunk = self.gated_delta_tokens, self.gated_delta_chunk_rows
        if tokens == 1:
            return None
        if chunk is not None and chunk < tokens:
            return chunk
        return tokens if getattr(self.cfg, "fused_graph_forms", False) else None

    def build_gated_delta_mixer(
        self,
        graph: ModelGraph,
        linear_base: str,
        norm_input: Node,
        *,
        conv_state: Node | None,
        valid_mask: Node | None,
        delta_state: Node | None,
        mask_input: bool = False,
        merged_lora: bool = False,
        emit_resolver_inputs: bool = False,
    ) -> tuple[Node, Node | None, Node | None, Node | None, Node | None, Node | None]:
        """The mixer from its normalized input to ``out_proj``.

        Args:
            graph: The graph to build into.
            linear_base: Checkpoint name of the layer's ``linear_attn`` module.
            norm_input: The input-normed rows, NHWC (1, 1, gated_delta_tokens, hidden).
            conv_state: Rows before the first one of the causal convolution; None = zeros
                (no convolution state output then).
            valid_mask: (1, 1, gated_delta_tokens, 1), 1 on valid rows, or None.
            delta_state: The recurrent state; None = a zero state (no state output then).
            mask_input: The valid mask zeroes the mixer's input rows (as the Transformers
                Gated DeltaNet layer does) instead of making masked rows leave the state unchanged.
            merged_lora: LoRA weights are merged.
            emit_resolver_inputs: DFlash verification outputs (see LanguageLinearModel).

        Returns:
            (out_proj, conv state out, delta state out, resolver key, resolver value,
            resolver decay mask); the last three are None unless emit_resolver_inputs.
        """
        linear_cfg = self.cfg.lm_cfg.linear_attn_cfg
        tokens = self.gated_delta_tokens
        repeat = linear_cfg.num_value_heads // linear_cfg.num_key_heads
        chunk = self._delta_chunk
        chunked = chunk is not None
        if valid_mask is not None and mask_input:
            norm_input = graph.mul(norm_input, valid_mask)
            output_mask = None
        else:
            output_mask = valid_mask
        lora_rank = None
        if self.cfg.lm_cfg.lora_cfg is not None:
            lora_rank = self.cfg.lm_cfg.get_lora_rank(linear_base, "in_proj_qkv")
        qkv_split = self._get_qkv_split_params(linear_base) if chunked and lora_rank is None else None
        if qkv_split is None:
            mixed_qkv = graph.linear(
                f"{linear_base}.in_proj_qkv", norm_input, lora_rank=lora_rank, merged_lora=merged_lora
            )
        lora_rank = None
        if self.cfg.lm_cfg.lora_cfg is not None:
            lora_rank = self.cfg.lm_cfg.get_lora_rank(linear_base, "in_proj_z")
        z = graph.linear(
            f"{linear_base}.in_proj_z", norm_input, lora_rank=lora_rank, merged_lora=merged_lora
        )
        dt_bias = graph.parameter(f"{linear_base}.dt_bias").astype(np.float32)
        neg_a = -np.exp(graph.parameter(f"{linear_base}.A_log").astype(np.float32))
        # The chunked mixer folds dt_bias into the A projection's bias when the projection is fused.
        a, b, a_biased = self._build_ab_projections(
            graph, linear_base, norm_input, merged_lora, a_bias=dt_bias if chunked else None)

        if qkv_split is not None:
            (q_flat, k_flat, v_flat), linear_conv_state_out = self._build_split_qkv_convolution(
                graph, qkv_split, norm_input, conv_state, output_mask
            )
        elif conv_state is None:
            conv_state = graph.constant(
                np.zeros((1, 1, linear_cfg.conv_kernel_dim - 1, linear_cfg.conv_dim), dtype=np.float32)
            )
            linear_conv_state_out = None
            conv_tail = graph.concat([conv_state, mixed_qkv], 2)
        else:
            conv_tail = graph.concat([conv_state, mixed_qkv], 2)
            linear_conv_state_out = graph.slice(
                conv_tail,
                start=1,
                stop=tokens + linear_cfg.conv_kernel_dim - 1,
                axis=2,
            )
        if qkv_split is None:
            conv_out = graph.conv(f"{linear_base}.conv1d", conv_tail, is_depthwise=True)
            conv_out = graph.activation(conv_out, "silu")
            if output_mask is not None:
                conv_out = graph.mul(conv_out, output_mask)

            q_flat = graph.slice(conv_out, start=0, stop=linear_cfg.key_dim, axis=3)
            k_flat = graph.slice(conv_out, start=linear_cfg.key_dim, stop=2 * linear_cfg.key_dim, axis=3)
            v_flat = graph.slice(conv_out, start=2 * linear_cfg.key_dim, stop=linear_cfg.conv_dim, axis=3)

        query = graph.split_heads(q_flat, linear_cfg.num_key_heads, repeat=repeat)
        key = graph.split_heads(k_flat, linear_cfg.num_key_heads, repeat=repeat)
        value = graph.split_heads(v_flat, linear_cfg.num_value_heads)

        query_unscaled = self._build_l2norm(graph, query, 1.0)
        key_unscaled = self._build_l2norm(graph, key, 1.0)
        if not chunked:  # the chunked delta rule scales its per-row gates instead
            query = graph.mul(query_unscaled, graph.constant(1.0 / linear_cfg.key_head_dim))
            key = graph.mul(key_unscaled, graph.constant(1.0 / math.sqrt(linear_cfg.key_head_dim)))

        # The chunked delta rule takes per-head scalars head-major through 0/1 products and
        # full-shape constants (see _scalar_heads); the single chunk keeps its graph.
        split_scalars = self._scalar_heads if chunked else (
            lambda graph, node: graph.split_heads(node, linear_cfg.num_value_heads))
        per_head_shape = (1, 1, tokens if chunked else 1, linear_cfg.num_value_heads)
        beta = graph.sigmoid(b)
        if chunked and output_mask is not None:
            beta = graph.mul(beta, output_mask)
        beta = split_scalars(graph, beta)
        if not chunked and output_mask is not None:
            beta = graph.mul(beta, output_mask)

        a_dt = a if a_biased else graph.add(a, graph.constant(np.broadcast_to(
            dt_bias.reshape(1, 1, 1, -1), per_head_shape)))
        softplus = graph.softplus(a_dt)
        if chunked:  # -exp(A_log) goes into the 0/1 widening constant of _scalar_heads
            g = softplus if output_mask is None else graph.mul(softplus, output_mask)
            g = self._scalar_heads(graph, g, neg_a)
        else:
            g = graph.mul(softplus, graph.constant(np.broadcast_to(neg_a.reshape(1, 1, 1, -1), per_head_shape)))
            g = split_scalars(graph, g)
        if not chunked and output_mask is not None:
            g = graph.mul(g, output_mask)

        resolver_key = resolver_value = resolver_decay_mask = None
        if tokens == 1:
            if delta_state is None:
                raise ValueError("A single-row Gated DeltaNet mixer needs its recurrent state")
            decay = graph.exp(g)
            core_attn_out, linear_delta_state_out = self._build_decode_delta(
                graph, query, key, value, beta, decay, delta_state,
            )
        elif chunked:
            if emit_resolver_inputs:
                raise ValueError("DFlash resolver inputs need a single-chunk Gated DeltaNet mixer")
            core_attn_out, linear_delta_state_out = self._build_chunked_delta(
                graph, query_unscaled, key_unscaled, value, beta, g, delta_state, chunk,
            )
        else:
            (
                core_attn_out, linear_delta_state_out, resolver_key,
                resolver_value, resolver_decay_mask,
            ) = self._build_group_delta(
                graph,
                query,
                key,
                query_unscaled,
                key_unscaled,
                value,
                beta,
                g,
                delta_state,
                emit_resolver_inputs=emit_resolver_inputs,
            )

        core_attn_out = graph.rms_norm(
            f"{linear_base}.norm",
            core_attn_out,
            epsilon=self.cfg.lm_cfg.rms_norm_eps,
        )
        if chunked:  # the same gate token-major: heads merged first, z not split
            core_attn_out = graph.mul(graph.merge_heads(core_attn_out), graph.activation(z, "silu"))
        else:
            z_heads = graph.split_heads(z, linear_cfg.num_value_heads)
            z_heads = graph.activation(z_heads, "silu")
            core_attn_out = graph.mul(core_attn_out, z_heads)
            core_attn_out = graph.merge_heads(core_attn_out)

        lora_rank = None
        if self.cfg.lm_cfg.lora_cfg is not None:
            lora_rank = self.cfg.lm_cfg.get_lora_rank(linear_base, "out_proj")
        out_proj = graph.linear(
            f"{linear_base}.out_proj", core_attn_out, lora_rank=lora_rank, merged_lora=merged_lora
        )
        if not emit_resolver_inputs:
            resolver_key = resolver_value = resolver_decay_mask = None
        return (out_proj, linear_conv_state_out, linear_delta_state_out,
                resolver_key, resolver_value, resolver_decay_mask)

    def _get_ab_projection_params(
        self, linear_base: str
    ) -> dict[str, np.ndarray | tuple[np.ndarray, np.ndarray]] | None:
        """Join output channels without changing weight precision or scale groups.

        Mixed weight formats retain separate projections because one convolution
        cannot represent both formats without requantizing one of them.
        """
        params = [self.get_hf_param(f"{linear_base}.in_proj_{key}.weight") for key in ("a", "b")]
        quantized = [isinstance(param, tuple) for param in params]
        if quantized[0] != quantized[1]:
            return None
        weights = [param[1] if isinstance(param, tuple) else param for param in params]
        expected = (self.cfg.lm_cfg.linear_attn_cfg.num_value_heads, self.cfg.lm_cfg.hidden_size)
        if any(weight.shape != expected for weight in weights):
            raise ValueError(f"{linear_base}: A/B projection weights must have shape {expected}")
        if weights[0].dtype != weights[1].dtype:
            return None
        joined_weights = np.concatenate(weights, axis=0)
        if quantized[0]:
            # HF/GGUF scales are output-channel first, including grouped INT4.
            scales = [param[0].reshape(expected[0], -1) for param in params]
            if scales[0].shape != scales[1].shape or scales[0].dtype != scales[1].dtype:
                return None
            joined_weights = (np.concatenate(scales, axis=0), joined_weights)
        fused_base = f"{linear_base}.in_proj_ab"
        result = {f"{fused_base}.weight": joined_weights}
        bias_names = [f"{linear_base}.in_proj_{key}.bias" for key in ("a", "b")]
        if any(self.check_hf_param(name) for name in bias_names):
            biases = [
                self.get_hf_param(name) if self.check_hf_param(name)
                else np.zeros(expected[0], dtype=np.float32)
                for name in bias_names
            ]
            result[f"{fused_base}.bias"] = np.concatenate(biases)
        return result

    def _build_ab_projections(
        self,
        graph: ModelGraph,
        linear_base: str,
        norm_input: Node,
        merged_lora: bool,
        a_bias: np.ndarray | None = None,
    ) -> tuple[Node, Node, bool]:
        """The A and B projections, and whether ``a_bias`` (per head; None = none) was added to A's
        bias: only in the fused projection (exact in FP32; integer weights quantize it with the bias)."""
        lora_ranks = {"a": None, "b": None}
        if self.cfg.lm_cfg.lora_cfg is not None:
            lora_ranks = {
                key: self.cfg.lm_cfg.get_lora_rank(linear_base, f"in_proj_{key}") for key in lora_ranks
            }
        if any(rank is not None for rank in lora_ranks.values()):
            return (*(
                graph.linear(
                    f"{linear_base}.in_proj_{key}",
                    norm_input,
                    lora_rank=lora_ranks[key],
                    merged_lora=merged_lora,
                )
                for key in ("a", "b")
            ), False)

        params = self._get_ab_projection_params(linear_base)
        if params is None:
            return (*(graph.linear(f"{linear_base}.in_proj_{key}", norm_input) for key in ("a", "b")), False)
        heads = self.cfg.lm_cfg.linear_attn_cfg.num_value_heads
        if a_bias is not None:
            bias_name = f"{linear_base}.in_proj_ab.bias"
            bias = params.get(bias_name, np.zeros(2 * heads, dtype=np.float32)).astype(np.float32)
            params[bias_name] = np.concatenate([bias[:heads] + a_bias, bias[heads:]])
        # Fused A/B weights are synthesized locally, outside the model weight source.
        ab = graph._build_conv(
            f"{linear_base}.in_proj_ab",
            norm_input,
            get_param_func=params.__getitem__,
            check_param_func=params.__contains__,
        )
        return (
            graph.slice(ab, start=0, stop=heads, axis=3),
            graph.slice(ab, start=heads, stop=2 * heads, axis=3),
            a_bias is not None,
        )

    def _get_qkv_split_params(self, linear_base: str) -> list[tuple[str, dict, str, dict]] | None:
        """The q, k and v parts of ``in_proj_qkv`` and of the depthwise ``conv1d``, split by
        output channel: per part (projection name, its source, convolution name, its source).
        Same weights, scales and biases, so each part's outputs are the fused outputs' channels.
        None when a source cannot be split by output channel (the fused path is used then)."""
        linear_cfg = self.cfg.lm_cfg.linear_attn_cfg
        bounds = {
            "q": (0, linear_cfg.key_dim),
            "k": (linear_cfg.key_dim, 2 * linear_cfg.key_dim),
            "v": (2 * linear_cfg.key_dim, linear_cfg.conv_dim),
        }

        def split(source: str, target: str) -> dict[str, dict] | None:
            weight = self.get_hf_param(f"{source}.weight")
            if isinstance(weight, tuple):
                if len(weight) != 2 or weight[1].shape[0] != linear_cfg.conv_dim:
                    return None
                scale, data = weight
                if scale.size % linear_cfg.conv_dim:
                    return None
            elif weight.shape[0] != linear_cfg.conv_dim:
                return None
            bias = self.get_hf_param(f"{source}.bias") if self.check_hf_param(f"{source}.bias") else None
            parts = {}
            for part, (start, stop) in bounds.items():
                if isinstance(weight, tuple):
                    rows = scale.reshape(linear_cfg.conv_dim, -1)[start:stop]
                    value = (rows.reshape((-1,) + scale.shape[1:]), data[start:stop])
                else:
                    value = weight[start:stop]
                params = {f"{target}_{part}.weight": value}
                if bias is not None:
                    params[f"{target}_{part}.bias"] = bias[start:stop]
                parts[part] = params
            return parts

        projections = split(f"{linear_base}.in_proj_qkv", f"{linear_base}.in_proj")
        convolutions = split(f"{linear_base}.conv1d", f"{linear_base}.conv1d")
        if projections is None or convolutions is None:
            return None
        return [
            (f"{linear_base}.in_proj_{part}", projections[part], f"{linear_base}.conv1d_{part}", convolutions[part])
            for part in bounds
        ]

    def _build_split_qkv_convolution(
        self,
        graph: ModelGraph,
        parts: list[tuple[str, dict, str, dict]],
        norm_input: Node,
        conv_state: Node | None,
        output_mask: Node | None,
    ) -> tuple[list[Node], Node | None]:
        """q, k and v each projected and causally convolved on their own (the fused
        projection's channel slices of q, k and v are not needed then). Returns the three
        activated parts and the convolution state out (None without a state)."""
        linear_cfg = self.cfg.lm_cfg.linear_attn_cfg
        history = linear_cfg.conv_kernel_dim - 1
        outputs, tails = [], []
        start = 0
        for projection_name, projection, convolution_name, convolution in parts:
            projected = graph.linear(
                projection_name, norm_input,
                get_param_func=projection.__getitem__, check_param_func=projection.__contains__,
            )
            width = tensor_type(projected).shape[-1]
            if conv_state is None:
                state = graph.constant(np.zeros((1, 1, history, width), dtype=np.float32))
            else:
                state = graph.slice(conv_state, start=start, stop=start + width, axis=3)
            start += width
            tail = graph.concat([state, projected], 2)
            tails.append(tail)
            out = graph._build_conv(
                convolution_name, tail, get_param_func=convolution.__getitem__,
                check_param_func=convolution.__contains__, is_fc=False, is_depthwise=True,
            )
            out = graph.activation(out, "silu")
            if output_mask is not None:
                out = graph.mul(out, output_mask)
            outputs.append(out)
        state_out = None
        if conv_state is not None:
            rows = self.gated_delta_tokens + history
            state_out = graph.concat([graph.slice(tail, start=1, stop=rows, axis=2) for tail in tails], 3)
        return outputs, state_out

    @staticmethod
    def _scalar_heads(graph: ModelGraph, node: Node, scale: np.ndarray | None = None) -> Node:
        """(1, 1, rows, heads) of one scalar per head as (1, heads, rows, 1), without a channel
        slice per head (each one a selector convolution that quantizes its input): each head
        widened to one 16-channel block by a 0/1 product, the blocks split into heads, and their
        first channel taken by a 0/1 product. Products with 1 and 0 only: exact. ``scale`` (one
        per head) multiplies the widening constant: one nonzero term per output, so one
        rounding, as a separate multiplication."""
        heads = tensor_type(node).shape[-1]
        width = mla_row_size
        diagonal = np.eye(heads, dtype=np.float32) if scale is None else np.diag(scale.astype(np.float32))
        widen = np.kron(diagonal, np.ones((1, width), dtype=np.float32))
        wide = graph.matmul(node, graph.constant(widen.reshape(1, 1, heads, heads * width)))
        first = np.zeros((1, 1, width, 1), dtype=np.float32)
        first[0, 0, 0, 0] = 1.0
        return graph.matmul(graph.split_heads(wide, heads), graph.constant(first))

    def _build_static_triangular_sums(
        self, graph: ModelGraph, g: Node, upper: bool, rows: int | None = None, heads: int | None = None
    ) -> Node:
        """Build NHWC prefix/suffix sums with a static triangular matrix multiplication over
        ``rows`` rows (default the mixer's) and ``heads`` heads (default the value heads)."""
        rows = self.gated_delta_tokens if rows is None else rows
        heads = self.cfg.lm_cfg.linear_attn_cfg.num_value_heads if heads is None else heads
        # The mask axes are (output_token, sum_token).
        mask_fn = np.tril if upper else np.triu
        mask = mask_fn(np.ones((rows, rows), dtype=np.float32))
        mask = np.broadcast_to(mask.reshape(1, 1, rows, rows), (1, heads, rows, rows)).copy()
        return graph.matmul(graph.constant(mask), g)

    def _build_global_interval_decay_mask(
        self, graph: ModelGraph, g: Node, rows: int | None = None, heads: int | None = None,
        masked: bool = True,
    ) -> Node:
        """Build NHWC pairwise decay in lower-triangular query/key orientation: the decay over
        each interval is the sum of g inside it (never a difference of running sums).
        ``masked`` False: the decay before its lower-triangular mask (the caller masks it)."""
        rows = self.gated_delta_tokens if rows is None else rows
        heads = self.cfg.lm_cfg.linear_attn_cfg.num_value_heads if heads is None else heads
        interval_end_mask = np.tril(np.ones((rows, rows), dtype=np.float32))
        interval_start_mask = np.tril(np.ones((rows, rows), dtype=np.float32), k=-1)
        interval_start_mask = np.broadcast_to(
            interval_start_mask.reshape(1, 1, rows, rows), (1, heads, rows, rows)
        ).copy()
        interval_end_mask = np.broadcast_to(
            interval_end_mask.reshape(1, 1, rows, rows), (1, heads, rows, rows)
        ).copy()

        interval_start = graph.constant(interval_start_mask)
        interval_end = graph.constant(interval_end_mask)

        # Keep g on its native token axis: start_mask[t, i] multiplies g[t].
        masked_g = graph.mul(interval_start, g)
        interval_sum = graph.matmul(interval_end, masked_g)
        decay = graph.exp(interval_sum)
        return graph.mul(decay, interval_end) if masked else decay

    def _build_l2norm(
        self, graph: ModelGraph, input_node: Node, scale: float
    ) -> Node:
        """Normalize NHWC Q/K heads over the last dimension."""
        norm = graph.rms_norm(
            None,
            input_node,
            epsilon=1e-6 / self.cfg.lm_cfg.linear_attn_cfg.key_head_dim,
        )
        if scale == 1.0:
            return norm
        return graph.mul(
            norm, graph.constant(np.array(scale, dtype=np.float32), dtype=np.float32)
        )

    def _folded_matrix_mul(
        self, graph: ModelGraph, left_blocks: list[Node], right_blocks: list[Node], heads: int | None = None
    ) -> list[Node]:
        """Batch independent NHWC block multiplications by folding blocks into head axis."""
        assert len(left_blocks) == len(right_blocks)
        folded_left = (
            left_blocks[0] if len(left_blocks) == 1 else graph.concat(left_blocks, 1)
        )
        folded_right = (
            right_blocks[0] if len(right_blocks) == 1 else graph.concat(right_blocks, 1)
        )
        folded_out = graph.matmul(folded_left, folded_right)
        if len(left_blocks) == 1:
            return [folded_out]

        blocks = []
        num_heads = self.cfg.lm_cfg.linear_attn_cfg.num_value_heads if heads is None else heads
        for block_idx in range(len(left_blocks)):
            blocks.append(
                graph.slice(
                    folded_out, start=block_idx * num_heads, stop=(block_idx + 1) * num_heads, axis=1
                )
            )
        return blocks

    def _build_direct_chunk_inverse(
        self,
        graph: ModelGraph,
        initial_attn: Node,
        chunk_size: int,
        heads: int | None = None,
        full_constants: bool = False,
        native_columns: bool = False,
    ) -> Node:
        """Build the exact NHWC lower-triangular inverse for one folded token block of ``heads``
        heads (default: the mixer's blocks folded into the value heads). ``full_constants``:
        the identity has every head (no broadcast in the additions; same values).
        ``native_columns``: column blocks not aligned to 16 channels are taken by native slice
        nodes (the compiler's aligned slice and channel permutation in the activation type)
        instead of ModelGraph.slice's selector convolution, which quantizes its input in
        integer-weight builds."""
        if chunk_size == 4:
            eye = np.eye(chunk_size, dtype=np.float32).reshape(1, 1, chunk_size, chunk_size)
            if full_constants:
                eye = np.broadcast_to(eye, tensor_type(initial_attn).shape)
            eye = graph.constant(eye)
            a_squared = graph.matmul(initial_attn, initial_attn)
            i_plus_a = graph.add(initial_attn, eye)
            i_plus_a_squared = graph.add(a_squared, eye)
            return graph.matmul(i_plus_a_squared, i_plus_a)

        half = chunk_size // 2
        top_rows = graph.slice(initial_attn, start=0, stop=half, axis=2)
        bottom_rows = graph.slice(initial_attn, start=half, stop=chunk_size, axis=2)
        if native_columns and half % mla_row_size:
            a00, a10, a11 = (graph.create_slice_node(rows, [start], [stop], [1], [3]) for rows, start, stop in (
                (top_rows, 0, half), (bottom_rows, 0, half), (bottom_rows, half, chunk_size)))
        else:
            a00 = graph.slice(top_rows, start=0, stop=half, axis=3)
            a10 = graph.slice(bottom_rows, start=0, stop=half, axis=3)
            a11 = graph.slice(bottom_rows, start=half, stop=chunk_size, axis=3)

        inv00 = self._build_direct_chunk_inverse(graph, a00, half, heads, full_constants, native_columns)
        inv11 = self._build_direct_chunk_inverse(graph, a11, half, heads, full_constants, native_columns)
        a10_inv00 = graph.matmul(a10, inv00)
        inv10 = graph.matmul(inv11, a10_inv00)
        if heads is None:
            heads = (self.gated_delta_tokens // self._delta_block_size) * self.cfg.lm_cfg.linear_attn_cfg.num_value_heads
        inv01 = graph.constant(np.zeros((1, heads, half, half), dtype=np.float32))
        top = graph.concat([inv00, inv01], 3)
        bottom = graph.concat([inv10, inv11], 3)
        return graph.concat([top, bottom], 2)

    def _build_block_chunk_inverse(
        self, graph: ModelGraph, initial_attn: Node, block_size: int = 32,
        rows: int | None = None, heads: int | None = None, full_constants: bool = False,
        native_columns: bool = False,
    ) -> Node:
        """Build the NHWC grouped lower-triangular inverse from fixed-size blocks, over ``rows``
        rows (default the mixer's) and ``heads`` heads (default the value heads)."""
        rows = self.gated_delta_tokens if rows is None else rows
        num_heads = self.cfg.lm_cfg.linear_attn_cfg.num_value_heads if heads is None else heads
        assert rows % block_size == 0
        num_blocks = rows // block_size

        attn_blocks: dict[tuple[int, int], Node] = {}
        for row in range(num_blocks):
            row_block = graph.slice(
                initial_attn, start=row * block_size, stop=(row + 1) * block_size, axis=2
            )
            for col in range(row + 1):
                attn_blocks[(row, col)] = graph.slice(
                    row_block, start=col * block_size, stop=(col + 1) * block_size, axis=3
                )

        inverse_blocks: dict[tuple[int, int], Node] = {}
        diag_blocks = [attn_blocks[(block_idx, block_idx)] for block_idx in range(num_blocks)]
        folded_diag = diag_blocks[0] if len(diag_blocks) == 1 else graph.concat(diag_blocks, 1)
        folded_diag_inv = self._build_direct_chunk_inverse(
            graph, folded_diag, block_size, None if heads is None and rows == self.gated_delta_tokens
            else num_blocks * num_heads, full_constants, native_columns,
        )
        if num_blocks == 1:
            return folded_diag_inv
        for block_idx in range(num_blocks):
            inverse_blocks[(block_idx, block_idx)] = graph.slice(
                folded_diag_inv, start=block_idx * num_heads, stop=(block_idx + 1) * num_heads, axis=1
            )

        for span in range(1, num_blocks):
            span_targets = [(row, row - span) for row in range(span, num_blocks)]
            term_specs = [
                (target_idx, row, mid, col)
                for target_idx, (row, col) in enumerate(span_targets)
                for mid in range(col, row)
            ]
            term_products = self._folded_matrix_mul(
                graph,
                [attn_blocks[(row, mid)] for _, row, mid, _ in term_specs],
                [inverse_blocks[(mid, col)] for _, _, mid, col in term_specs],
                num_heads,
            )
            grouped_terms: list[list[Node]] = [[] for _ in span_targets]
            for (target_idx, _, _, _), term in zip(term_specs, term_products):
                grouped_terms[target_idx].append(term)

            merged_blocks = []
            for terms in grouped_terms:
                merged = terms[0]
                for term in terms[1:]:
                    merged = graph.add(merged, term)
                merged_blocks.append(merged)

            span_inverse_blocks = self._folded_matrix_mul(
                graph,
                [inverse_blocks[(row, row)] for row, _ in span_targets],
                merged_blocks,
                num_heads,
            )
            for (row, col), inv_block in zip(span_targets, span_inverse_blocks):
                inverse_blocks[(row, col)] = inv_block

        zero_block = graph.constant(
            np.zeros((1, num_heads, block_size, block_size), dtype=np.float32),
        )
        row_nodes = []
        for row in range(num_blocks):
            row_nodes.append(
                graph.concat(
                    [
                        inverse_blocks[(row, col)] if col <= row else zero_block
                        for col in range(num_blocks)
                    ],
                    3,
                )
            )
        return graph.concat(row_nodes, 2)

    def _build_decode_delta(
        self,
        graph: ModelGraph,
        query: Node,
        key: Node,
        value: Node,
        beta: Node,
        decay: Node,
        state: Node,
    ) -> tuple[Node, Node]:
        """Build the NHWC single-token recurrent Gated DeltaNet update."""
        state = graph.mul(state, decay)
        kv_mem = graph.matmul(key, state)
        delta = graph.sub(value, kv_mem)
        delta = graph.mul(delta, beta)
        state_add = graph.matmul(key, delta, transpose_a=True)
        state = graph.add(state, state_add)
        out = graph.matmul(query, state)
        return out, state

    def _build_group_delta(
        self,
        graph: ModelGraph,
        query: Node,
        key: Node,
        query_unscaled: Node,
        key_unscaled: Node,
        value: Node,
        beta: Node,
        g: Node,
        state: Node | None,
        emit_resolver_inputs: bool = False,
    ) -> tuple[Node, Node | None, Node, Node, Node]:
        """Build the grouped prefill computation in NHWC head-major layout. A state of
        None is a zero state: the terms reading it vanish and no state is returned."""
        if state is not None:
            g_cum = self._build_static_triangular_sums(graph, g, upper=True)
        strict_lower = graph.constant(
            np.broadcast_to(
                np.tril(np.ones((self.gated_delta_tokens, self.gated_delta_tokens), dtype=np.float32), k=-1).reshape(
                    1, 1, self.gated_delta_tokens, self.gated_delta_tokens
                ),
                (
                    1,
                    self.cfg.lm_cfg.linear_attn_cfg.num_value_heads,
                    self.gated_delta_tokens,
                    self.gated_delta_tokens,
                ),
            ).copy(),
        )
        decay_mask = self._build_global_interval_decay_mask(graph, g)

        v_beta = graph.mul(value, beta)
        if state is not None:
            k_beta = graph.mul(key, beta)
        raw_kk = graph.matmul(key_unscaled, key_unscaled, transpose_b=True)
        beta_scaled = graph.mul(
            beta,
            graph.constant(-1.0 / self.cfg.lm_cfg.linear_attn_cfg.key_head_dim),
        )
        kk = graph.mul(raw_kk, beta_scaled)
        init_attn = graph.mul(kk, decay_mask)
        init_attn = graph.mul(init_attn, strict_lower)
        attn = self._build_block_chunk_inverse(
            graph,
            init_attn,
            block_size=self._delta_block_size,
        )

        value_i = graph.matmul(attn, v_beta)
        if state is None:
            v_new = value_i
        else:
            g_exp = graph.exp(g_cum)
            k_beta_exp = graph.mul(k_beta, g_exp)
            k_cumdecay = graph.matmul(attn, k_beta_exp)
            v_prime = graph.matmul(k_cumdecay, state)
            v_new = graph.sub(value_i, v_prime)

        raw_qk = graph.matmul(query_unscaled, key_unscaled, transpose_b=True)
        qk = graph.mul(
            raw_qk,
            graph.constant(
                1.0
                / (
                    self.cfg.lm_cfg.linear_attn_cfg.key_head_dim
                    * math.sqrt(self.cfg.lm_cfg.linear_attn_cfg.key_head_dim)
                ),
            ),
        )
        qk = graph.mul(qk, decay_mask)
        if state is None:
            if emit_resolver_inputs:
                raise ValueError("DFlash resolver inputs need the recurrent state")
            return graph.matmul(qk, v_new), None, key, v_new, decay_mask
        q_exp = graph.mul(query, g_exp)
        attn_inter = graph.matmul(q_exp, state)
        attn_value = graph.matmul(qk, v_new)
        core_attn_out = graph.add(attn_inter, attn_value)

        if emit_resolver_inputs:
            first_decay = graph.slice(g_exp, start=0, stop=1, axis=2)
            first_key = graph.slice(key, start=0, stop=1, axis=2)
            first_value = graph.slice(v_new, start=0, stop=1, axis=2)
            first_update = graph.matmul(first_key, first_value, transpose_a=True)
            state_base = graph.mul(state, first_decay)
            linear_delta_state_out = graph.add(state_base, first_update)
        else:
            suffix_g = self._build_static_triangular_sums(
                graph, g, upper=False
            )
            suffix_g_exp = graph.exp(suffix_g)
            final_g_exp = graph.slice(suffix_g_exp, start=0, stop=1, axis=2)
            final_decay_mask = graph.slice(suffix_g_exp, start=1, stop=self.gated_delta_tokens, axis=2)
            final_decay_mask_tail = graph.constant(
                np.ones((1, self.cfg.lm_cfg.linear_attn_cfg.num_value_heads, 1, 1), dtype=np.float32),
            )
            final_decay_mask = graph.concat([final_decay_mask, final_decay_mask_tail], 2)
            v_new_weighted = graph.mul(v_new, final_decay_mask)
            state_updates = graph.matmul(key, v_new_weighted, transpose_a=True)
            state_base = graph.mul(state, final_g_exp)
            linear_delta_state_out = graph.add(state_base, state_updates)

        return core_attn_out, linear_delta_state_out, key, v_new, decay_mask

    @staticmethod
    def delta_chunks(rows: int, chunk: int) -> tuple[int, int]:
        """Chunks of a ``rows``-row mixer: (count, padded rows). The rows are padded at the end to
        a whole number of chunks, so all chunks have one size and are computed as one fold. The
        chunk must be an inverse block size: 4, 8, 16 or a multiple of 32."""
        if chunk < 4 or not (chunk in (4, 8, 16) or chunk % 32 == 0):
            raise ValueError(f"Gated DeltaNet chunk of {chunk} rows: must be 4, 8, 16 or a multiple of 32")
        count = -(-rows // chunk)
        return count, count * chunk

    def _build_chunked_delta(
        self,
        graph: ModelGraph,
        query_unscaled: Node,
        key_unscaled: Node,
        value: Node,
        beta: Node,
        g: Node,
        state: Node | None,
        chunk: int,
    ) -> tuple[Node, Node | None]:
        """The grouped prefill of _build_group_delta in chunks of ``chunk`` rows, NHWC head-major.

        The rows are padded at the end to a whole number of chunks with zero q, k, v, beta and g,
        as a masked row is: such a row adds nothing to the state and, coming last, changes no
        earlier row; its outputs are dropped. The work inside a chunk (decay, the k.k and q.k
        products, the triangular inverse) does not depend on the state: the chunks are folded
        into the head axis (chunk-major: row slices joined on the head axis, so chunk i is heads
        i x heads .. (i + 1) x heads and is taken back by one head-axis slice, no reshape) and
        computed at once. The q.k and
        k.k products are one product of [q; k] with k. The recurrent state then runs through the
        chunks in order. Same algebra as one chunk; a state of None is a zero state (no state is
        returned then). q and k come unscaled (l2-normalized only): their scales 1/d and
        1/sqrt(d) multiply the per-row gates they meet (the products' constants regrouped)."""
        linear_cfg = self.cfg.lm_cfg.linear_attn_cfg
        heads, key_dim = linear_cfg.num_value_heads, linear_cfg.key_head_dim
        rows = self.gated_delta_tokens
        count, padded = self.delta_chunks(rows, chunk)
        zero_state = state is None
        folded_heads = heads * count

        def fold(node: Node, width: int) -> Node:
            """(1, heads, rows, width) as (1, count x heads, chunk, width), chunk-major; the
            last chunk padded with zero rows."""
            if count == 1 and padded == rows:
                return node
            blocks = [graph.slice(node, start=i * chunk, stop=min((i + 1) * chunk, rows), axis=2)
                      for i in range(count)]
            if padded != rows:
                zeros = graph.constant(np.zeros((1, heads, padded - rows, width), dtype=np.float32))
                blocks[-1] = graph.concat([blocks[-1], zeros], 2)
            return blocks[0] if count == 1 else graph.concat(blocks, 1)

        def unfold(node: Node, index: int) -> Node:
            """Chunk ``index`` of a folded node: (1, heads, unit, width)."""
            return node if count == 1 else graph.slice(node, start=index * heads, stop=(index + 1) * heads, axis=1)

        q_unscaled, k_unscaled = (fold(node, key_dim) for node in (query_unscaled, key_unscaled))
        v = fold(value, linear_cfg.value_head_dim)
        b, g_chunk = (fold(node, 1) for node in (beta, g))

        # One product and one exp for the prefix and the suffix sums of g: g_exp[t] decays row t
        # from the chunk's start, suffix[t] from row t to the chunk's end.
        prefix_suffix = np.concatenate([np.tril(np.ones((chunk, chunk), np.float32)),
                                        np.triu(np.ones((chunk, chunk), np.float32))])
        sums_exp = graph.exp(graph.matmul(graph.constant(np.broadcast_to(
            prefix_suffix.reshape(1, 1, 2 * chunk, chunk), (1, folded_heads, 2 * chunk, chunk))), g_chunk))
        g_exp = graph.slice(sums_exp, start=0, stop=chunk, axis=2)
        decay = self._build_global_interval_decay_mask(graph, g_chunk, chunk, folded_heads, masked=False)

        def full(mask: np.ndarray) -> Node:
            return graph.constant(np.broadcast_to(mask.reshape(1, 1, chunk, chunk), (1, folded_heads, chunk, chunk)))

        # The masks (and the q.k scale) folded into the decay: one product each for k.k and q.k.
        kk_decay = graph.mul(decay, full(np.tril(np.ones((chunk, chunk), np.float32), k=-1)))
        qk_decay = graph.mul(decay, full(np.tril(np.ones((chunk, chunk), np.float32))
                                         / np.float32(key_dim * math.sqrt(key_dim))))
        # One product for q.k and k.k (a product of a node with itself is much slower).
        raw_qk_kk = graph.matmul(graph.concat([q_unscaled, k_unscaled], 2), k_unscaled, transpose_b=True)
        raw_qk = graph.slice(raw_qk_kk, start=0, stop=chunk, axis=2)
        raw_kk = graph.slice(raw_qk_kk, start=chunk, stop=2 * chunk, axis=2)
        kk = graph.mul(raw_kk, graph.mul(b, graph.constant(-1.0 / key_dim)))
        init_attn = graph.mul(kk, kk_decay)
        attn = self._build_block_chunk_inverse(graph, init_attn, min(chunk, 32), chunk, folded_heads, True, True)
        value_i = graph.matmul(attn, graph.mul(v, b))
        key_scale, query_scale = graph.constant(1.0 / math.sqrt(key_dim)), graph.constant(1.0 / key_dim)
        k_cumdecay = graph.matmul(attn, graph.mul(k_unscaled, graph.mul(graph.mul(b, key_scale), g_exp)))
        qk = graph.mul(raw_qk, qk_decay)
        q_exp = graph.mul(q_unscaled, graph.mul(g_exp, query_scale))
        # Row t of a chunk enters the state decayed by the g of the chunk's later rows.
        chunk_decay = graph.slice(sums_exp, start=chunk, stop=chunk + 1, axis=2)
        later = graph.constant(np.ones((1, folded_heads, 1, 1), dtype=np.float32))
        later = later if chunk == 1 else graph.concat(
            [graph.slice(sums_exp, start=chunk + 1, stop=2 * chunk, axis=2), later], 2)
        later = graph.mul(later, key_scale)

        folded = {"value": value_i, "k_cumdecay": k_cumdecay, "qk": qk, "q_exp": q_exp, "later": later,
                  "chunk_decay": chunk_decay, "key": k_unscaled}
        if zero_state and count > 1:
            # From a zero state the state is built here and never returned: it is kept transposed
            # (value x key), and both products with it are one product of [k_cumdecay; q_exp].
            folded["k_cumdecay_q_exp"] = graph.concat([k_cumdecay, q_exp], 2)

        outputs = []
        for index in range(count):
            def part(name: str, index: int = index) -> Node:
                return unfold(folded[name], index)

            if state is None:
                v_new = part("value")
                out = graph.matmul(part("qk"), v_new)
            elif zero_state:
                products = graph.matmul(part("k_cumdecay_q_exp"), state, transpose_b=True)
                v_new = graph.sub(part("value"), graph.slice(products, start=0, stop=chunk, axis=2))
                out = graph.add(graph.slice(products, start=chunk, stop=2 * chunk, axis=2),
                                graph.matmul(part("qk"), v_new))
            else:
                v_new = graph.sub(part("value"), graph.matmul(part("k_cumdecay"), state))
                out = graph.add(graph.matmul(part("q_exp"), state), graph.matmul(part("qk"), v_new))
            outputs.append(out)
            if not (index == count - 1 and zero_state):
                if zero_state:
                    update = graph.matmul(graph.mul(v_new, part("later")), part("key"), transpose_a=True)
                else:
                    update = graph.matmul(part("key"), graph.mul(v_new, part("later")), transpose_a=True)
                state = update if state is None else graph.add(graph.mul(state, part("chunk_decay")), update)
        if padded != rows:
            outputs[-1] = graph.slice(outputs[-1], start=0, stop=rows - (count - 1) * chunk, axis=2)
        out = outputs[0] if count == 1 else graph.concat(outputs, 2)
        return out, None if zero_state else state


@dataclass
class LanguageLinearModel(GatedDeltaNetBuilder, LanguagePartBaseModel):
    """Fused Qwen3.5 Gated DeltaNet layer.

    Inputs are NHWC:
        - input: (1, 1, num_tokens, hidden)
        - input_scale layer 0 with quantized embeddings: (1, 1, num_tokens, 1)
        - linear_conv_state: (1, 1, linear_conv_kernel_dim - 1, linear_conv_dim)
        - linear_valid_mask group only: (1, 1, num_tokens, 1)
        - linear_delta_state: (1, num_value_heads, key_head_dim, value_head_dim)

    Outputs are NHWC:
        - hidden: (1, 1, num_tokens, hidden)
        - linear_conv_state_out: (1, 1, num_tokens + kernel - 2, linear_conv_dim)
        - linear_delta_state_out: (1, num_value_heads, key_head_dim, value_head_dim)

    DFlash verification returns S1 instead of the final delta state, followed by
    key, v_new and the decay matrix for accepted-prefix resolution.

    The valid mask makes a masked row leave the recurrent state unchanged, unless the
    configuration's ``linear_valid_mask_on_input`` is set: then it zeroes the row's mixer
    input, as the Transformers Gated DeltaNet layer does.
    """

    num_tokens: int
    layer_idx: int

    def __post_init__(self):
        assert self.num_tokens >= 1
        assert self.num_tokens in (1, 4, 8, 16) or self.num_tokens % 32 == 0, (
            "Qwen3.5 linear_attention requires 1, 4, 8, 16, or a multiple of 32 tokens."
        )
        assert 0 <= self.layer_idx < self.cfg.lm_cfg.num_hidden_layers
        assert self.cfg.lm_cfg.linear_attn_cfg is not None
        assert self.cfg.lm_cfg.linear_attn_cfg.conv_kernel_dim > 1
        assert self.layer_idx < self.cfg.lm_cfg.num_hidden_layers - 1, (
            "Qwen3.5 linear_attention is not expected on the final layer."
        )

    @property
    def gated_delta_tokens(self) -> int:
        return self.num_tokens

    @property
    def _emit_dflash_resolver_inputs(self) -> bool:
        speculative_cfg = self.cfg.lm_cfg.speculative_decoding_cfg
        return (
            speculative_cfg is not None
            and speculative_cfg.method == "dflash"
            and not speculative_cfg.is_draft
            and self.num_tokens == speculative_cfg.speculative_budget
        )

    @property
    def _uses_linear_valid_mask(self) -> bool:
        return self.num_tokens > 1 and not self._emit_dflash_resolver_inputs

    @property
    def linear_state_ports(self) -> bool:
        """The graph takes and returns the convolution and recurrent states. Without them
        (configuration ``linear_state_ports`` False: a prefix-only backbone, whose states nobody
        reads) the layer runs from a zero state and returns only its rows."""
        return getattr(self.cfg, "linear_state_ports", True)

    @property
    def split_mlp(self) -> bool:
        return self.cfg.pipeline_cfg.split_mlp

    def generate_graph(
        self,
        layer_cfg: LayerConfiguration,
        quantizable: bool,
    ):
        base_layer = f"{self.hf_model.language_model_param_base_name}.layers.{self.layer_idx}"
        merged_lora = layer_cfg.get("lora", LoraGenMode.LORA_DISABLED) == LoraGenMode.LORA_MERGED
        linear_base = f"{base_layer}.linear_attn"
        input_shape = (1, 1, self.num_tokens, self.cfg.lm_cfg.hidden_size)
        scale_shape = (1, 1, self.num_tokens, 1)
        conv_state_shape = (
            1,
            1,
            self.cfg.lm_cfg.linear_attn_cfg.conv_kernel_dim - 1,
            self.cfg.lm_cfg.linear_attn_cfg.conv_dim,
        )
        valid_mask_shape = (1, 1, self.num_tokens, 1)
        state_shape = (
            1,
            self.cfg.lm_cfg.linear_attn_cfg.num_value_heads,
            self.cfg.lm_cfg.linear_attn_cfg.key_head_dim,
            self.cfg.lm_cfg.linear_attn_cfg.value_head_dim,
        )

        input_specs = {"input": input_shape}
        input_dtypes = {}
        if self.uses_quantized_input_embeddings and self.layer_idx == 0:
            input_dtypes["input"] = np.int8
            input_specs["input_scale"] = scale_shape
        if self.linear_state_ports:
            input_specs["linear_conv_state"] = conv_state_shape
        if self._uses_linear_valid_mask:
            input_specs["linear_valid_mask"] = valid_mask_shape
        if self.linear_state_ports:
            input_specs["linear_delta_state"] = state_shape
        graph = ModelGraph(self, input_specs, quantizable, input_dtypes=input_dtypes)
        mla_input = graph.inputs["input"]
        if self.uses_quantized_input_embeddings and self.layer_idx == 0:
            mla_input_scale = graph.inputs["input_scale"]
        mla_conv_state = graph.inputs["linear_conv_state"] if self.linear_state_ports else None
        if self._uses_linear_valid_mask:
            mla_valid_mask = graph.inputs["linear_valid_mask"]
        else:
            mla_valid_mask = None
        mla_delta_state = graph.inputs["linear_delta_state"] if self.linear_state_ports else None

        if self.uses_quantized_input_embeddings and self.layer_idx == 0:
            residual = graph.dequant(mla_input, mla_input_scale)
        else:
            residual = mla_input

        norm_input = graph.rms_norm(f"{base_layer}.input_layernorm", residual)
        (
            out_proj, linear_conv_state_out, linear_delta_state_out,
            resolver_key, resolver_value, resolver_decay_mask,
        ) = self.build_gated_delta_mixer(
            graph,
            linear_base,
            norm_input,
            conv_state=mla_conv_state,
            valid_mask=mla_valid_mask,
            delta_state=mla_delta_state,
            mask_input=getattr(self.cfg, "linear_valid_mask_on_input", False),
            merged_lora=merged_lora,
            emit_resolver_inputs=self._emit_dflash_resolver_inputs,
        )
        add1 = graph.add(residual, out_proj)
        rms_norm2 = graph.rms_norm(f"{base_layer}.post_attention_layernorm", add1)
        mlp = self._build_mlp(
            graph,
            f"{base_layer}.mlp",
            [rms_norm2, add1],
            merged_lora=merged_lora,
            with_residual_add=True,
        )
        outputs = [mlp, linear_conv_state_out, linear_delta_state_out] if self.linear_state_ports else [mlp]
        if self._emit_dflash_resolver_inputs:
            outputs.extend([resolver_key, resolver_value, resolver_decay_mask])
        graph.save(outputs)
