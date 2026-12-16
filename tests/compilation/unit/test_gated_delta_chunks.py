"""Gated DeltaNet prefill in chunks of fixed rows (gated_delta_chunk_rows): the same layer as
one chunk over all rows and as the Transformers Qwen3.5 implementation, on random weights,
with a shorter last chunk, masked leading runs that start the valid rows mid-chunk, trailing
padding and a carried recurrent state."""

import numpy as np
import pytest

from sima_lmm.model.language_linear_model import GatedDeltaNetBuilder
from sima_lmm.model.action.vla_config import PrefixVlmConfig
from sima_lmm.model.model_graph import ModelGraph

pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]

torch = pytest.importorskip("torch")
modeling = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")

from tests.compilation.helpers import tiny_qwen35 as tiny  # noqa: E402

TOKENS = 96


@pytest.fixture(scope="module")
def layer():
    config = tiny.text_config()
    module = tiny.randomized(modeling.Qwen3_5DecoderLayer(config, layer_idx=0), seed=1)
    return module, tiny.numpy_params(module, "model.language_model.layers.0.")


def _graph(monkeypatch, params, chunk: int | None, tokens: int = TOKENS, state_ports: bool = True):
    from sima_lmm.model.language_linear_model import LanguageLinearModel

    cfg = tiny.backbone_config(tokens, config_type=tiny.PortedPrefixVlmConfig if state_ports else PrefixVlmConfig)
    cfg.gated_delta_chunk_rows = chunk
    graphs = []
    with monkeypatch.context() as patch:
        patch.setattr(ModelGraph, "save", lambda self, outputs=None, **_: (self.finish(outputs), graphs.append(self)))
        LanguageLinearModel(cfg, "tiny_linear", hf_model=tiny.local_model(params), num_tokens=tokens,
                            layer_idx=0).generate_graph({}, quantizable=True)
    return graphs[0], cfg.lm_cfg.linear_attn_cfg


def _run(graph, linear, x, valid, conv_state=None, delta_state=None):
    conv_shape = (1, 1, linear.conv_kernel_dim - 1, linear.conv_dim)
    state_shape = (1, linear.num_value_heads, linear.key_head_dim, linear.value_head_dim)
    return graph.run(
        input=x[None, None].astype(np.float32),
        linear_conv_state=np.zeros(conv_shape, np.float32) if conv_state is None else conv_state,
        linear_valid_mask=valid.astype(np.float32).reshape(1, 1, -1, 1),
        linear_delta_state=np.zeros(state_shape, np.float32) if delta_state is None else delta_state,
    )


def _reference(module, x, valid):
    hidden = torch.from_numpy(x[None].astype(np.float32))
    mask = None if valid is None else torch.from_numpy(valid[None].astype(np.int64))
    with torch.no_grad():
        h = hidden + module.linear_attn(hidden_states=module.input_layernorm(hidden), cache_params=None,
                                        attention_mask=mask)
        h = h + module.mlp(module.post_attention_layernorm(h))
    return h[0].numpy()


@pytest.mark.parametrize("chunk", [32, 64])
def test_chunks_equal_one_chunk_and_transformers(monkeypatch, layer, chunk):
    """96 rows: three chunks of 32, or 64 + a shorter last chunk of 32. Masked rows inside the
    prefix and trailing padding, from a zero state."""
    module, params = layer
    x = np.random.default_rng(0).standard_normal((TOKENS, tiny.WIDTH)).astype(np.float32)
    valid = np.ones(TOKENS, bool)
    valid[45:50] = False
    valid[88:] = False
    whole = _run(*_graph(monkeypatch, params, None), x, valid)
    chunked = _run(*_graph(monkeypatch, params, chunk), x, valid)
    np.testing.assert_allclose(chunked[0], whole[0], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(chunked[0][0, 0], _reference(module, x, valid), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("chunk", [32, 64])
@pytest.mark.parametrize("lead", [1, 40, 66])
def test_masked_leading_run_starting_mid_chunk_equals_the_shorter_sequence(monkeypatch, layer, chunk, lead):
    """A masked leading run (not a multiple of the chunk; 66 rows as a 76-row memory slot leaves
    before a block of 10) and trailing padding: the valid rows give what the reference gives for
    the valid rows alone."""
    module, params = layer
    end = 90
    x = np.random.default_rng(1).standard_normal((TOKENS, tiny.WIDTH)).astype(np.float32)
    valid = np.zeros(TOKENS, bool)
    valid[lead:end] = True
    whole = _run(*_graph(monkeypatch, params, None), x, valid)[0][0, 0]
    got = _run(*_graph(monkeypatch, params, chunk), x, valid)[0][0, 0]
    np.testing.assert_allclose(got, whole, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(got[lead:end], _reference(module, x[lead:end], None), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("chunk", [32, 64])
def test_chunks_carry_a_given_state_as_one_chunk_does(monkeypatch, layer, chunk):
    """A non-zero recurrent and convolution state in, a masked leading run of 40 rows: every
    output (rows, final convolution state, final recurrent state) equals the single chunk's."""
    _, params = layer
    rng = np.random.default_rng(2)
    graph, linear = _graph(monkeypatch, params, None)
    conv_state = rng.standard_normal((1, 1, linear.conv_kernel_dim - 1, linear.conv_dim)).astype(np.float32)
    delta_state = 0.3 * rng.standard_normal(
        (1, linear.num_value_heads, linear.key_head_dim, linear.value_head_dim)).astype(np.float32)
    x = rng.standard_normal((TOKENS, tiny.WIDTH)).astype(np.float32)
    valid = np.ones(TOKENS, bool)
    valid[:40] = False
    valid[92:] = False
    whole = _run(graph, linear, x, valid, conv_state, delta_state)
    chunked = _run(*_graph(monkeypatch, params, chunk), x, valid, conv_state, delta_state)
    assert len(chunked) == len(whole) >= 3
    for got, want in zip(chunked, whole):
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)


def test_a_chunk_as_wide_as_the_rows_builds_the_single_chunk_graph(monkeypatch, layer):
    _, params = layer
    whole, _ = _graph(monkeypatch, params, None)
    same, _ = _graph(monkeypatch, params, TOKENS)
    assert len(same._finished_net.nodes) == len(whole._finished_net.nodes)


def test_chunk_sizes():
    # Rows padded at the end to a whole number of chunks: one chunk size, one fold.
    assert GatedDeltaNetBuilder.delta_chunks(480, 64) == (8, 512)
    assert GatedDeltaNetBuilder.delta_chunks(224, 64) == (4, 256)
    assert GatedDeltaNetBuilder.delta_chunks(224, 32) == (7, 224)
    assert GatedDeltaNetBuilder.delta_chunks(40, 32) == (2, 64)
    assert GatedDeltaNetBuilder.delta_chunks(120, 32) == (4, 128)
    with pytest.raises(ValueError, match="chunk of 48 rows"):
        GatedDeltaNetBuilder.delta_chunks(96, 48)


@pytest.mark.parametrize("chunk", [64, 128])
@pytest.mark.parametrize("lead", [0, 1, 40, 66])
def test_rows_not_a_multiple_of_the_chunk_equal_transformers(monkeypatch, layer, chunk, lead):
    """160 rows (padded to 192 or 256 inside the delta rule) with a masked leading run and
    trailing padding: the valid rows give what the reference gives for them alone."""
    module, params = layer
    tokens, end = 160, 151
    x = np.random.default_rng(3).standard_normal((tokens, tiny.WIDTH)).astype(np.float32)
    valid = np.zeros(tokens, bool)
    valid[lead:end] = True
    got = _run(*_graph(monkeypatch, params, chunk, tokens), x, valid)[0][0, 0]
    assert got.shape[0] == tokens
    np.testing.assert_allclose(got[lead:end], _reference(module, x[lead:end], None), rtol=1e-4, atol=1e-4)


def test_one_product_for_q_k_and_k_k(monkeypatch, layer):
    """The chunked delta rule takes k.k^T from one product with q.k^T: no product of a node with
    its own transpose (much slower on the accelerator); the single chunk has one (k.k^T)."""
    _, params = layer
    matmul = ModelGraph.matmul
    for chunk, self_products in ((32, 0), (None, 1)):
        calls = []

        def recording(graph, a, b, *args, **kwargs):
            calls.append(a is b and bool(kwargs.get("transpose_b")))
            return matmul(graph, a, b, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(ModelGraph, "matmul", recording)
            _graph(monkeypatch, params, chunk)
        assert sum(calls) == self_products


@pytest.mark.parametrize("chunk", [None, 64])
def test_a_layer_without_state_ports_equals_the_zero_state_rows(monkeypatch, layer, chunk):
    """Without state ports the graph takes the rows and the valid mask only, returns the rows only,
    and they equal the layer's rows from zero states (masked leading run of 40, trailing padding)."""
    _, params = layer
    x = np.random.default_rng(4).standard_normal((TOKENS, tiny.WIDTH)).astype(np.float32)
    valid = np.zeros(TOKENS, bool)
    valid[40:90] = True
    want = _run(*_graph(monkeypatch, params, chunk), x, valid)[0]
    graph, _ = _graph(monkeypatch, params, chunk, state_ports=False)
    got = graph.run(input=x[None, None], linear_valid_mask=valid.astype(np.float32).reshape(1, 1, -1, 1))
    assert len(got) == 1
    # Two graphs that group the FP32 sums differently (2.4e-6 on one value of 0.9 on arm64): 1e-5 as elsewhere.
    np.testing.assert_allclose(got[0], want, rtol=1e-5, atol=1e-5)


def test_chunks_from_a_zero_state_take_one_state_product_per_chunk(monkeypatch, layer):
    """From a zero state (no state ports) every chunk after the first meets the state in one
    product of [k_cumdecay; q_exp] with the transposed state; a given state keeps two products."""
    _, params = layer
    from sima_lmm.model.model_graph import tensor_type

    chunk, count = 32, TOKENS // 32
    heads = tiny.backbone_config(TOKENS).lm_cfg.linear_attn_cfg.num_value_heads
    matmul = ModelGraph.matmul
    for state_ports, stacked in ((False, count - 1), (True, 0)):
        calls = []

        def recording(graph, a, b, *args, **kwargs):
            shape_a = tensor_type(a).shape
            calls.append(shape_a[-2] == 2 * chunk and shape_a[1] == heads)
            return matmul(graph, a, b, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(ModelGraph, "matmul", recording)
            _graph(monkeypatch, params, chunk, state_ports=state_ports)
        assert sum(calls) == stacked


def _recorded(monkeypatch, params, chunk, method, record):
    """Build the layer with ``ModelGraph.<method>`` recorded by ``record(args, kwargs)``."""
    original = getattr(ModelGraph, method)
    calls = []

    def recording(graph, *args, **kwargs):
        calls.append(record(*args, **kwargs))
        return original(graph, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(ModelGraph, method, recording)
        _graph(monkeypatch, params, chunk)
    return calls


def test_chunks_project_q_k_and_v_on_their_own(monkeypatch, layer):
    """The chunked mixer projects and convolves q, k and v as three parts (same weights), so
    the fused projection's channel slices are not needed; the single chunk keeps the fused one."""
    _, params = layer
    names = {chunk: _recorded(monkeypatch, params, chunk, "linear", lambda name, *_, **__: name.rsplit(".", 1)[-1])
             for chunk in (32, None)}
    assert sorted(name for name in names[32] if name.startswith("in_proj")) == [
        "in_proj_k", "in_proj_q", "in_proj_v", "in_proj_z"]
    assert "in_proj_qkv" in names[None] and "in_proj_q" not in names[None]


def test_chunks_fold_without_reshapes(monkeypatch, layer):
    """Chunks are folded by row slices joined on the head axis and taken back by head-axis
    slices: no reshape."""
    _, params = layer
    assert _recorded(monkeypatch, params, 32, "reshape", lambda *_, **__: True) == []


def test_chunks_take_per_head_scalars_without_per_head_channel_slices(monkeypatch, layer):
    """beta and g reach their heads through 0/1 products: no one-channel selector slice (a
    convolution that quantizes its input in integer-weight builds), as the single chunk has."""
    from sima_lmm.model.model_graph import tensor_type

    _, params = layer

    def one_channel(data, *args, axis=None, start=None, stop=None, **kwargs):
        return axis in (3, -1) and start is not None and stop - start == 1 and tensor_type(data).shape[-1] > 1

    assert sum(_recorded(monkeypatch, params, 32, "slice", one_channel)) == 0
    assert sum(_recorded(monkeypatch, params, None, "slice", one_channel)) > 0


def test_chunks_add_full_shape_constants(monkeypatch, layer):
    """Every addition of the chunked layer has operands of one shape (the identity of the
    inverse: no broadcast)."""
    from sima_lmm.model.model_graph import tensor_type

    _, params = layer
    shapes = _recorded(monkeypatch, params, 32, "add",
                       lambda lhs, rhs, *_, **__: tuple(tensor_type(lhs).shape) == tuple(tensor_type(rhs).shape))
    assert shapes and all(shapes)


def test_chunks_fold_the_gate_constants(monkeypatch, layer):
    """The chunked mixer adds dt_bias in the fused A/B projection's bias and multiplies -exp(A_log)
    into the 0/1 widening constant: no addition or multiplication of two per-head tensors, as
    the single chunk has. The equality tests above check the values."""
    from sima_lmm.model.model_graph import tensor_type

    _, params = layer
    heads = tiny.backbone_config(TOKENS).lm_cfg.linear_attn_cfg.num_value_heads

    def per_head(lhs, rhs, *_, **__):  # (1, 1, rows, heads) with (1, 1, rows or 1, heads)
        shapes = [tensor_type(node).shape for node in (lhs, rhs)]
        return all(shape[1] == 1 and shape[-1] == heads for shape in shapes)

    for method in ("add", "mul"):
        assert sum(_recorded(monkeypatch, params, 32, method, per_head)) == 0
        assert sum(_recorded(monkeypatch, params, None, method, per_head)) >= 1


def test_chunks_scale_the_gates_instead_of_q_and_k(monkeypatch, layer):
    """The chunked delta rule takes q and k unscaled and multiplies 1/d and 1/sqrt(d) into the
    per-row gates: no q or k tensor is multiplied by a scalar, as the single chunk does twice."""
    from sima_lmm.model.model_graph import tensor_type

    _, params = layer
    key_dim = tiny.backbone_config(TOKENS).lm_cfg.linear_attn_cfg.key_head_dim

    def scalar_times_rows(lhs, rhs, *_, **__):
        lhs_shape, rhs_shape = tensor_type(lhs).shape, tensor_type(rhs).shape
        return lhs_shape[-1] == key_dim and lhs_shape[-2] > 1 and all(size == 1 for size in rhs_shape)

    assert sum(_recorded(monkeypatch, params, 32, "mul", scalar_times_rows)) == 0
    assert sum(_recorded(monkeypatch, params, None, "mul", scalar_times_rows)) >= 2


def test_chunks_gate_the_norm_token_major(monkeypatch, layer):
    """The chunked mixer merges the normed heads first and multiplies by SiLU(z) token-major:
    z is not split into heads (the single chunk splits q, k, v, beta, g and z)."""
    _, params = layer
    splits = {chunk: len(_recorded(monkeypatch, params, chunk, "split_heads", lambda *_, **__: True))
              for chunk in (32, None)}
    assert splits[None] == 6 and splits[32] == 5


def test_chunks_take_two_exps(monkeypatch, layer):
    """The chunked delta rule has one exp for the prefix and suffix sums of g together and one
    for the pairwise decay, whose masks (and the q.k scale) are folded constants."""
    _, params = layer
    assert len(_recorded(monkeypatch, params, 32, "exp", lambda *_, **__: True)) == 2


def test_chunks_take_the_inverse_blocks_by_native_slices(monkeypatch, layer):
    """The chunked inverse takes column blocks not aligned to 16 channels by native slice nodes
    (18 for a 32-row block: 6 of width 8, 12 of width 4), never by the selector convolution of
    an unaligned channel slice; the single chunk keeps its selector convolutions."""
    from sima_lmm.model.model_graph import tensor_type

    _, params = layer

    def selector(data, begin, end, **_):
        rows, columns = tensor_type(data).shape[-2:]
        return bool(begin % 16 or end % 16) and columns <= 32 and rows <= 32  # a block of the inverse

    def unaligned(data, begin, end, stride, axis, **_):
        rows, columns = tensor_type(data).shape[-2:]
        return list(axis) == [3] and bool(begin[0] % 16 or end[0] % 16) and columns <= 32 and rows <= 32

    assert sum(_recorded(monkeypatch, params, 32, "_create_channel_slice", selector)) == 0
    assert sum(_recorded(monkeypatch, params, 32, "create_slice_node", unaligned)) == 18
    assert sum(_recorded(monkeypatch, params, None, "_create_channel_slice", selector)) > 0


@pytest.mark.parametrize("prefix_only", [True, False])
def test_only_a_prefix_only_backbone_drops_the_state_ports(monkeypatch, layer, prefix_only):
    """A prefix-only backbone's Gated DeltaNet graph takes the rows and the valid mask and returns the
    rows; a language model's multi-row graph keeps the state inputs and outputs."""
    from sima_lmm.model.language_linear_model import LanguageLinearModel

    _, params = layer
    cfg = tiny.backbone_config(TOKENS) if prefix_only else tiny.expert_config(TOKENS)
    graphs = []
    with monkeypatch.context() as patch:
        patch.setattr(ModelGraph, "save", lambda self, outputs=None, **_: (self.finish(outputs), graphs.append(self)))
        LanguageLinearModel(cfg, "tiny_linear", hf_model=tiny.local_model(params), num_tokens=TOKENS,
                            layer_idx=0).generate_graph({}, quantizable=True)
    ports = {"linear_conv_state", "linear_delta_state"}
    if prefix_only:
        assert set(graphs[0].inputs) == {"input", "linear_valid_mask"}
    else:
        assert ports <= set(graphs[0].inputs)
