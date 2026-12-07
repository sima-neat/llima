from types import SimpleNamespace

import numpy as np
import pytest

from afe.ir.execute import create_node_executor, create_node_quant_executor
from afe.ir.operations import AttentionOp
from afe.ir.sima_builder import SimaBuilder
from sima_lmm.config.vlm_config import LlmArchType, PipelineConfig
from sima_lmm.model.language_cache_model import (
    LanguageCacheModel,
    _get_bmm2_reduction_ranges,
)
from sima_lmm.model.model_graph import ModelGraph, activation_dtype


pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]


@pytest.mark.parametrize("context_length", [1, 1024, 2048])
def test_bmm2_reduction_is_not_split_at_or_below_threshold(context_length: int):
    assert _get_bmm2_reduction_ranges(context_length) == [(0, context_length)]


@pytest.mark.parametrize("context_length", [2049, 4096, 6144, 8192])
def test_bmm2_reduction_uses_contiguous_1k_chunks(context_length: int):
    ranges = _get_bmm2_reduction_ranges(context_length)

    assert ranges[0][0] == 0
    assert ranges[-1][1] == context_length
    assert all(
        end == next_start
        for (_, end), (next_start, _) in zip(ranges, ranges[1:])
    )
    assert all(0 < end - start <= 1024 for start, end in ranges)


def test_single_cache_model_when_grouping_is_disabled():
    pipeline_cfg = PipelineConfig()
    pipeline_cfg.set_max_num_tokens(2048)
    pipeline_cfg.set_group_size(None)
    pipeline_cfg.set_future_token_mask_size(128)
    cfg = SimpleNamespace(
        pipeline_cfg=pipeline_cfg,
        lm_cfg=SimpleNamespace(speculative_decoding_cfg=None),
    )

    model = LanguageCacheModel(
        cfg,
        "single_cache",
        num_tokens=1,
        token_idx=127,
        logit_softcapping=None,
    )

    assert not model._is_group_model
    assert model._cache_mask_size == 128


def test_group_size_one_reuses_single_cache_model():
    pipeline_cfg = PipelineConfig()
    pipeline_cfg.set_max_num_tokens(2048)
    pipeline_cfg.set_group_size(1)
    pipeline_cfg.set_future_token_mask_size(128)
    cfg = SimpleNamespace(
        pipeline_cfg=pipeline_cfg,
        lm_cfg=SimpleNamespace(speculative_decoding_cfg=None),
    )

    model = LanguageCacheModel(
        cfg,
        "group_cache",
        num_tokens=1,
        token_idx=127,
        logit_softcapping=None,
    )

    assert not model._is_group_model
    assert model._cache_mask_size == 128


@pytest.mark.parametrize(
    ("window", "group", "start"),
    [(512, 128, 384), (512, 128, 512), (512, 128, 1024),
     (128, 112, 112), (128, 112, 224), (1000, 128, 896), (1000, 128, 1024),
     (128, 128, 128), (128, 256, 0), (128, 256, 256)],
)
@pytest.mark.parametrize(
    ("quantizable", "quantize_kv"), [(True, False), (False, False), (False, True)]
)
def test_group_sliding_attention_matches_sequential_windows(
    monkeypatch, window, group, start, quantizable, quantize_kv
):
    pipeline = PipelineConfig(quantize_kv_cache=quantize_kv)
    pipeline.set_max_num_tokens(4096)
    pipeline.set_group_size(group)
    pipeline.set_future_token_mask_size(128)
    cfg = SimpleNamespace(
        model_type="gemma3",
        lm_cfg=SimpleNamespace(
            attn_cfg=SimpleNamespace(
                num_attention_heads=2, num_key_value_heads=1, sliding_window=window,
                get_head_dim=lambda _: 16, get_q_size=lambda _: 32, get_kv_size=lambda _: 16,
            ),
            speculative_decoding_cfg=None, arch=LlmArchType.GEMMA, model_type="gemma3",
        ),
        pipeline_cfg=pipeline,
    )
    begin = max(0, start + 1 - window)
    model = LanguageCacheModel(
        cfg, "sliding_cache", num_tokens=group, token_idx=start - begin,
        logit_softcapping=None, layer_type="sliding_attention",
    )
    saved = []
    monkeypatch.setattr(ModelGraph, "save", lambda graph, outputs: saved.append(graph.finish(outputs)))
    model.generate_graph({}, quantizable=quantizable)
    net = saved[0]
    context = model.context_length
    assert context == start + group - begin
    dtype = activation_dtype(quantizable)
    rng = np.random.default_rng(42)
    query = rng.normal(0, 0.1, (1, 2, group, 16)).astype(dtype)
    keys = rng.integers(-4, 5, (1, 1, context, 16)).astype(dtype)
    values = rng.integers(-4, 5, keys.shape).astype(dtype)
    if not quantizable:
        query.fill(0)  # Isolate mask visibility from BF16 score/exp rounding.
    inputs = {"input": query, "cached_keys": keys, "cached_values": values}
    if quantize_kv:
        inputs.update(
            cached_keys=keys.astype(np.int8), cached_values=values.astype(np.int8),
            # Dynamic INT8 cache scales store the range, not the quantization step.
            cached_keys_scale=np.full((1, 1, context, 1), 127, dtype=dtype),
            cached_values_scale=np.full((1, 1, context, 1), 127, dtype=dtype),
        )
    expected = []
    for row in range(group):
        # Independent one-query attention using absolute token positions.
        q = start + row
        lo, hi = max(0, q + 1 - window) - begin, q + 1 - begin
        k = keys[:, :, lo:hi].astype(np.float32)
        v = values[:, :, lo:hi].astype(np.float32)
        scores = query[:, :, row:row + 1].astype(np.float32) @ k.swapaxes(-1, -2)
        probabilities = np.exp(scores - scores.max(axis=-1, keepdims=True))
        probabilities /= probabilities.sum(axis=-1, keepdims=True)
        expected.append(probabilities @ v)
    expected = np.concatenate(expected, axis=2).transpose(0, 2, 1, 3).reshape(1, 1, group, 32)
    execute = create_node_executor(False) if quantizable else create_node_quant_executor(False, False)
    actual = net.run(inputs, node_callable=execute)
    actual = actual[0] if isinstance(actual, (tuple, list)) else actual
    np.testing.assert_allclose(
        actual.astype(np.float32), expected, rtol=2e-2 if not quantizable else 2e-6,
        atol=2e-3 if not quantizable else 2e-6,
    )


@pytest.mark.parametrize("quantizable", [True, False])
def test_gemma2_native_cache_softcapping(monkeypatch, quantizable):
    attention = SimpleNamespace(
        num_attention_heads=2,
        num_key_value_heads=1,
        get_head_dim=lambda _: 16,
        get_q_size=lambda _: 32,
        get_kv_size=lambda _: 16,
    )
    cfg = SimpleNamespace(
        model_type="gemma2",
        lm_cfg=SimpleNamespace(
            attn_cfg=attention,
            speculative_decoding_cfg=None,
            arch=LlmArchType.GEMMA,
            model_type="gemma2",
            attn_logit_softcapping=50.0,
        ),
        pipeline_cfg=SimpleNamespace(
            quantize_kv_cache=False,
            input_token_group_offsets=[],
            input_token_group_size=128,
            get_cache_mask_size=lambda *args, **kwargs: 1,
        ),
    )
    model = LanguageCacheModel(
        cfg, "gemma2_cache", num_tokens=1, token_idx=31, logit_softcapping=50.0
    )
    saved = []
    monkeypatch.setattr(
        ModelGraph, "save", lambda graph, outputs: saved.append(graph.finish(outputs))
    )
    model.generate_graph({}, quantizable=quantizable)
    net = saved[0]
    rng = np.random.default_rng(42)
    inputs = {
        name: rng.normal(0, 0.5, shape).astype(activation_dtype(quantizable))
        for name, shape in (
            ("input", (1, 2, 1, 16)),
            ("cached_keys", (1, 1, 32, 16)),
            ("cached_values", (1, 1, 32, 16)),
        )
    }
    if not quantizable:
        # Uniform attention and integer values give an exact BF16 reference.
        # The separate softcap test covers nonzero scores and BF16 rounding.
        inputs["input"].fill(0)
        inputs["cached_values"] = (np.arange(32 * 16).reshape(1, 1, 32, 16) % 17 - 8).astype(
            activation_dtype(False)
        )
    query, key, value = (inputs[name].astype(np.float32) for name in inputs)
    scores = 50 * np.tanh((query @ key.swapaxes(-1, -2)) / 50)
    probabilities = np.exp(scores - scores.max(axis=-1, keepdims=True))
    probabilities /= probabilities.sum(axis=-1, keepdims=True)
    expected = (probabilities @ value).transpose(0, 2, 1, 3).reshape(1, 1, 1, 32)
    execute = create_node_executor(False) if quantizable else create_node_quant_executor(False, False)
    actual = net.run(inputs, node_callable=execute)
    actual = actual[0] if isinstance(actual, (tuple, list)) else actual
    if quantizable:
        np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)
    else:
        np.testing.assert_array_equal(actual, expected)


def _attention_cache_model(
    arch: LlmArchType, num_tokens: int, context_length: int, head_dim: int = 16,
    group_size: int = 128, cache_mask_size: int = 1,
) -> LanguageCacheModel:
    """A cache model whose 4 query heads share 2 key/value heads."""
    softcapping = 50.0 if arch == LlmArchType.GEMMA else None
    attention = SimpleNamespace(
        num_attention_heads=4, num_key_value_heads=2, get_head_dim=lambda _: head_dim,
        get_q_size=lambda _: 4 * head_dim, get_kv_size=lambda _: 2 * head_dim,
    )
    cfg = SimpleNamespace(
        model_type="llama",
        lm_cfg=SimpleNamespace(
            attn_cfg=attention, speculative_decoding_cfg=None, arch=arch,
            model_type={LlmArchType.GEMMA: "gemma2", LlmArchType.GPT_OSS: "gpt_oss"}.get(
                arch, "llama"
            ),
            attn_logit_softcapping=softcapping,
        ),
        pipeline_cfg=SimpleNamespace(
            quantize_kv_cache=False, input_token_group_offsets=[0],
            input_token_group_size=group_size,
            get_cache_mask_size=lambda *args, **kwargs: cache_mask_size,
        ),
    )
    return LanguageCacheModel(
        cfg, "cache", num_tokens=num_tokens, token_idx=context_length - num_tokens,
        logit_softcapping=softcapping,
    )


def _generated_graph(monkeypatch, model: LanguageCacheModel, quantizable: bool):
    saved = []
    monkeypatch.setattr(
        ModelGraph, "save", lambda graph, outputs: saved.append(graph.finish(outputs))
    )
    model.generate_graph({}, quantizable=quantizable)
    return saved[0]


@pytest.mark.parametrize(
    ("arch", "num_tokens", "context_length", "head_dim", "group_size", "attention_node"),
    [
        (LlmArchType.LLAMA, 1, 8192, 256, 128, True),     # decode up to the limits
        (LlmArchType.LLAMA, 1, 9216, 16, 128, False),     # longer context
        (LlmArchType.LLAMA, 1, 1024, 512, 128, False),    # larger head
        (LlmArchType.LLAMA, 128, 8192, 16, 128, True),    # prefill group up to the context limit
        (LlmArchType.LLAMA, 320, 4096, 16, 320, True),    # larger group up to the scores limit
        (LlmArchType.LLAMA, 320, 8192, 16, 320, False),   # larger group with more scores
        (LlmArchType.LLAMA, 4, 1024, 16, 128, False),     # multi-token part that is not a group
        (LlmArchType.GEMMA, 1, 1024, 16, 128, False),     # gemma2 soft capping
        (LlmArchType.GPT_OSS, 1, 1024, 16, 128, False),   # gpt-oss attention sinks
    ],
)
def test_attention_node_where_supported(
    monkeypatch, arch, num_tokens, context_length, head_dim, group_size, attention_node
):
    """The cache attention is one attention node where the N2A Attention operator supports it."""
    model = _attention_cache_model(arch, num_tokens, context_length, head_dim, group_size)
    net = _generated_graph(monkeypatch, model, quantizable=False)

    nodes = list(net.iter_nodes_recursive())
    assert any(isinstance(getattr(n.ir, "operation", None), AttentionOp) for n in nodes) == attention_node


def test_attention_node_shares_key_value_heads_and_adds_mask(monkeypatch):
    """Each key/value head serves two consecutive query heads, and the attn_mask input is added."""
    model = _attention_cache_model(LlmArchType.LLAMA, 1, 32, cache_mask_size=32)
    net = _generated_graph(monkeypatch, model, quantizable=True)
    rng = np.random.default_rng(7)
    query = rng.normal(0, 0.5, (1, 4, 1, 16)).astype(np.float32)
    keys = rng.normal(0, 0.5, (1, 2, 32, 16)).astype(np.float32)
    values = rng.normal(0, 0.5, (1, 2, 32, 16)).astype(np.float32)
    mask = np.zeros((1, 1, 1, 32), dtype=np.float32)
    mask[..., 20:] = np.finfo(np.float32).min

    scores = query @ np.repeat(keys, 2, axis=1).swapaxes(-1, -2) + mask
    probabilities = np.exp(scores - scores.max(axis=-1, keepdims=True))
    probabilities /= probabilities.sum(axis=-1, keepdims=True)
    expected = (probabilities @ np.repeat(values, 2, axis=1)).transpose(0, 2, 1, 3).reshape(1, 1, 1, 64)
    inputs = {"input": query, "cached_keys": keys, "attn_mask": mask, "cached_values": values}
    actual = net.run(inputs, node_callable=create_node_executor(False))
    actual = actual[0] if isinstance(actual, (tuple, list)) else actual
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)


def test_attention_node_needs_sdk_attention_op(monkeypatch):
    monkeypatch.delattr(SimaBuilder, "create_attention_node", raising=False)

    with pytest.raises(RuntimeError, match="AttentionOp"):
        _attention_cache_model(LlmArchType.LLAMA, 1, 1024).generate_graph({}, quantizable=False)
