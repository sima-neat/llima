"""Single-branch host sampling and delayed codebook alignment for ZONOS synthesis."""

import torch

from sima_lmm.model.zonos_backbone import BackboneState


def sample_row(logits, history, generated, lm, sampling, generator):
    scores = torch.as_tensor(logits, dtype=torch.float32).clone()
    n, v = scores.shape
    pad, stop = lm["audio_pad_id"], lm["eoa_id"]
    ids = torch.arange(v)
    scores[
        :, (ids == pad) | ((ids >= lm["codebook_size"]) & (ids != stop))
    ] = -torch.inf
    count = min(sampling["repetition_window"], generated)
    books = min(n, sampling["repetition_codebooks"])
    penalty = sampling["repetition_penalty"]
    if count and books and penalty > 1:
        recent = history[-count:, :books].T.long()
        book, step = torch.where((recent >= 0) & (recent < lm["codebook_size"]))
        recent = recent[book, step]
        old = scores[book, recent]
        scores[book, recent] = torch.where(old > 0, old / penalty, old * penalty)
    scores /= max(1e-8, sampling["temperature"])
    k = sampling["topk"]
    if 0 < k < v:
        scores.masked_fill_(scores < scores.topk(k).values[:, -1:], -torch.inf)
    probs = scores.softmax(-1)
    p = sampling["top_p"]
    if 0 < p < 1:
        sorted_p, order = probs.sort(descending=True)
        sorted_p.masked_fill_(sorted_p.cumsum(-1) - sorted_p > p, 0)
        probs = probs.scatter(1, order, sorted_p)
        probs /= probs.sum(-1, keepdim=True).clamp_min(1e-8)
    if sampling["min_p"] > 0:
        probs.masked_fill_(probs < probs.amax(-1, keepdim=True) * sampling["min_p"], 0)
        probs /= probs.sum(-1, keepdim=True).clamp_min(1e-8)
    fallback = torch.zeros_like(probs).scatter_(1, scores.argmax(-1, keepdim=True), 1)
    probs = torch.where(probs.sum(-1, keepdim=True) > 0, probs, fallback)
    codes = torch.multinomial(
        probs[:, : max(pad, stop) + 1].contiguous(), 1, generator=generator
    ).flatten()
    return torch.cat([codes, torch.tensor([lm["text_vocab"]])]).to(torch.int32)


def sample_delayed(
    first_logits, next_logits, prompt, lm, sampling, seed, budget, *, on_row=None
):
    if budget < 1:
        raise ValueError("No context available for ZONOS generation")
    n = lm["n_codebooks"]
    history = prompt[:, :n].clone()
    prefix = bool((history[-1] != lm["audio_pad_id"]).any())
    rng = torch.Generator(device="cpu").manual_seed(seed)
    logits = first_logits
    rows = []
    eos = None
    for i in range(budget):
        row = sample_row(logits, history, i, lm, sampling, rng)
        if not prefix and i < n - 1:
            row[i + 1 : n] = lm["audio_pad_id"]
        rows.append(row)
        history = torch.cat((history, row[None, :n]))
        cols = torch.where(row[:n] == lm["eoa_id"])[0]
        if len(cols) and eos is None:
            eos = max(0, i - int(cols[-1]))
            last = i + n
        if on_row is not None:
            on_row(row)
        if i + 1 == budget or (eos is not None and i == last):
            break
        logits = next_logits(row[None])
    return torch.stack(rows), eos


def complete_codes(delayed, silence, eos, lm, overlap):
    n = lm["n_codebooks"]
    prefix = len(silence)
    buffer = torch.cat([silence[:, :n], delayed[:, :n]]).long()
    end = len(buffer) - n + 1
    if eos is not None:
        end = min(end, prefix + eos)
    rows, cols = torch.where(delayed[:, :n] == lm["eoa_id"])
    if len(rows):
        end = min(end, max(0, prefix + int((rows - cols).min())))
    start = max(0, prefix - overlap)
    if end <= prefix:
        return torch.empty((0, n), dtype=torch.long)
    idx = torch.arange(start, end)[:, None] + torch.arange(n)
    result = buffer[idx, torch.arange(n)]
    if ((result < 0) | (result >= lm["codebook_size"])).any():
        raise ValueError("Incomplete codebook frame before EOS")
    return result


def generate(backbone, prompt, sampling, seed, max_frames, *, on_row=None):
    state = BackboneState()
    limit = min(max_frames, backbone.capacity - len(prompt.rows))
    if limit < 1:
        raise ValueError("No context available for ZONOS generation")
    first = backbone.prefill(prompt.embeddings.float().numpy(), state)

    def step(row):
        return backbone.block(backbone.embed(row), 1, state)

    rows, eos = sample_delayed(
        first, step, prompt.rows, backbone.c, sampling, seed, limit, on_row=on_row
    )
    codes = complete_codes(
        rows,
        prompt.silence_rows,
        eos,
        backbone.c,
        backbone.source.config["generation"]["overlap_frames"],
    )
    return rows, eos, codes, state
