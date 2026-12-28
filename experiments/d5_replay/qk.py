"""Estimate the response of each event to D5 without using target tokens or labels."""
from __future__ import annotations

from contextlib import contextmanager

import torch

from .cache import check_spans, inv_freq, keys, rotate

GRID = (0, 256, 512, 1024, 2048, 4096, 8192, 16384)


@contextmanager
def capture_queries(layers, first):
    """Capture last-position Q after per-head norm and model-native rotary embedding."""
    result = {}
    handles = []

    def hook(i):
        def before(attn, args, kwargs):
            x = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
            cos, sin = kwargs["position_embeddings"]
            if x.shape[:2] != (1, 1):
                raise ValueError("query probe must process just the reserved last prompt token")
            q = attn.q_proj(x).view(1, 1, -1, attn.head_dim)
            if getattr(attn, "q_norm", None) is not None:
                q = attn.q_norm(q)
            q = q[0, 0]
            if cos.shape[-1] != q.shape[-1]:
                raise ValueError("partial rotary embedding is unsupported")
            a, b = q.chunk(2, dim=-1)
            q = q * cos[0, -1] + torch.cat((-b, a), dim=-1) * sin[0, -1]
            result[i] = (q.float(), float(attn.scaling))
        return before

    try:
        for i in range(first, len(layers)):
            handles.append(layers[i].self_attn.register_forward_pre_hook(hook(i), with_kwargs=True))
        yield result
    finally:
        for handle in handles:
            handle.remove()


def layer_partitions(q, k, scale, spans, grid, freq):
    """Return log normalizers for background [H] and events [H,E,D].

    Keys include the reserved query's own key. Each candidate rotates just its
    span. R(+age*p) on Q equals R(-age*p) on K, before storage rounding.
    """
    heads, dim = q.shape
    kv_heads, seq, width = k.shape
    if dim != width or heads % kv_heads:
        raise ValueError("invalid grouped-query geometry")
    q = q.reshape(kv_heads, heads // kv_heads, dim)
    k = k.float()
    logits = torch.bmm(q, k.transpose(1, 2)).reshape(heads, seq) * scale
    blocks = []
    for start, end, p in spans:
        if len(grid) == 1:
            block = logits[:, start:end].logsumexp(-1, keepdim=True)
        else:
            rot_q = rotate(q[None], grid[:, None, None, None] * p * freq)
            z = torch.matmul(rot_q, k[None, :, start:end].transpose(-2, -1)) * scale
            block = z.logsumexp(-1).reshape(len(grid), heads).T
            block[:, 0] = logits[:, start:end].logsumexp(-1)
        blocks.append(block)
        logits[:, start:end] = -torch.inf
    return logits.logsumexp(-1), torch.stack(blocks, dim=1)


def partitions(queries, cache, spans, grid, theta):
    check_spans(spans, cache.get_seq_length() - 1)
    q = next(iter(queries.values()))[0]
    freq = inv_freq(q.shape[-1], theta, q.device)
    deltas = torch.as_tensor(grid, device=q.device, dtype=torch.float32)
    bg, ev = zip(*(layer_partitions(query, keys(cache, i)[0], scale, spans, deltas, freq)
                   for i, (query, scale) in queries.items()))
    return torch.cat(bg), torch.cat(ev)


def joint_mass(background, blocks, indices):
    chosen = blocks[:, torch.arange(len(indices), device=blocks.device), indices]
    return torch.cat((background[:, None], chosen), dim=1).softmax(1)[:, 1:].mean(0)


def choose(background, blocks, grid=GRID, tau=0.60, floor=1e-7):
    """Single-event search, then audit simultaneous deployment against all competitors.

    Each grid point changes *both* numerator and denominator for that event.
    Never assume monotonicity. Other events remain at age zero for selection.
    """
    if not 0 < tau < 1 or grid[0] != 0 or any(a >= b for a, b in zip(grid, grid[1:])):
        raise ValueError("expected 0 < tau < 1 and strictly increasing ages starting at zero")
    if blocks.shape[-1] != len(grid) or floor < 0:
        raise ValueError("invalid search grid or mass floor")
    base = blocks[:, :, 0]
    # logaddexp with all other events avoids cancellation at saturated attention.
    rest = torch.stack([torch.cat((background[:, None], base[:, :i], base[:, i+1:]), 1)
                        .logsumexp(1) for i in range(base.shape[1])], dim=1)
    curves = (blocks - rest.unsqueeze(-1)).sigmoid().mean(0)
    if not torch.isfinite(curves).all():
        raise ValueError("non-finite attention response")
    ok = (curves <= tau * curves[:, :1]) & (curves[:, :1] > floor)
    # argmax on all-false yields zero, an explicit abstention.
    idx = ok.int().argmax(1)
    predicted = joint_mass(background, blocks, idx)
    details = []
    for row, choice, mass in zip(curves.tolist(), idx.tolist(), predicted.tolist()):
        details.append(dict(age=grid[choice], curve=row, predicted_joint=mass,
                            met_joint=bool(choice and mass <= tau * row[0]),
                            status="hit" if choice else ("tiny" if row[0] <= floor else "unreachable")))
    return details


def actual_mass(queries, cache, spans, theta):
    """Re-measure with the live query and the cache after replay and/or restore."""
    if not spans:
        return []
    bg, ev = partitions(queries, cache, spans, (0,), theta)
    return joint_mass(bg, ev, [0] * len(spans)).tolist()
