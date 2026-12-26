"""Budgeted replay of selected positions. No sequence compaction or future-token reads."""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from ..d5_replay.cache import inv_freq, keys, rotate
from ..d5_replay.qk import GRID, choose, partitions
from .design import AGE
from .mass import SDPA, attend, group_dot, observe, values


def write_change(module, query, k, v, event, theta, chunk):
    """Local change in the attention write, holding this layer's inputs fixed.

    Compute ||W_o ((softmax(Q K_age^T)-softmax(Q K^T)) V)||_2 after joining heads.
    Evaluate only positions *after* the event and only at the two probe layers.
    """
    n = k.size(2)
    freq = inv_freq(k.size(-1), theta, k.device)
    span = slice(event.start, event.end)
    aged = rotate(k[:, :, span], -AGE * freq).to(k.dtype)
    kv = k.size(1)
    h = query.size(1)
    base_k, base_v = k.float(), v[0].float()
    col = torch.arange(n, device=k.device)
    norms = []
    for j in range(event.end, n, chunk):
        q = query[:, :, j:j+chunk]
        z = group_dot(q, base_k, module.scaling)
        row = col[j:j+chunk]
        z.masked_fill_(col[None, :] > row[:, None], -torch.inf)
        original = z.softmax(-1)
        z[..., span] = group_dot(q, aged, module.scaling)
        difference = (z.softmax(-1) - original).view(kv, h // kv * q.size(2), n)
        d = (difference @ base_v).reshape(h, q.size(2), -1).transpose(0, 1)
        projected = F.linear(d.flatten(1), module.o_proj.weight.float(), bias=None)
        norms.append(projected.norm(dim=-1))
    return torch.cat(norms)


class PrefillProbe:
    def __init__(self, layers, prompt, theta, chunk):
        self.indices = sorted({len(layers) // 4, len(layers) // 2})
        self.theta, self.chunk, self.prompt = theta, chunk, prompt
        self.writes = {}

    def __call__(self, module, q, k, v, attention_mask, **kwargs):
        self.writes[module.layer_idx] = write_change(module, q, k, v, self.prompt, self.theta, self.chunk)
        return SDPA(module, q, k, v, attention_mask, **kwargs)


def final_probe(queries, live, prompt, theta, tau, need_scores):
    """Last prompt query from a disposable pristine cache. Includes its own key."""
    bg, ev = partitions(queries, live, [prompt.span], GRID, theta)
    info = choose(bg, ev, GRID, tau=tau)[0]
    old = (ev[:, 0, 0] - bg).sigmoid()
    aged = (ev[:, 0, GRID.index(AGE)] - bg).sigmoid()
    diff = aged - old
    info.update(heads=int(diff.numel()), boosted_heads=int((diff > 0).sum()),
                boost_mass=float(diff.clamp_min(0).mean()),
                reduction_mass=float((-diff).clamp_min(0).mean()))
    read = None
    if need_scores:
        start = max(len(live) // 2 + 1, math.floor(len(live) * 2 / 3))
        reads = []
        for i, (q, scale) in queries.items():
            if i >= start:
                z = group_dot(q[None, :, None, :], keys(live, i), scale)
                reads.append(z.softmax(-1)[0, :, 0, prompt.end:-1].mean(0))
        read = torch.stack(reads).mean(0)
    return info, read


def schedules(prompt, budget, writes=None, read=None):
    """Return absolute, ordered indices. Reserve the same final half in the matched ablations."""
    lo, n = prompt.end, prompt.suffix
    k = min(budget, n)
    if budget < 1:
        raise ValueError("budget must be positive")
    all_rows = tuple(range(lo, lo + n))
    out = {"none": (), "full": all_rows, "tail": all_rows[n-k:], "native": all_rows[n-k:],
           "early": all_rows[:k]}
    anchor = k // 2
    free = k - anchor
    pool = all_rows[:n-anchor]
    recent = all_rows[n-anchor:]
    out["split"] = pool[:free] + recent
    out["uniform"] = tuple(pool[(2*j+1)*len(pool)//(2*free)] for j in range(free)) + recent
    if k == n:
        out.update({key: all_rows for key in ("path", "read", "write")})
    elif writes is not None and read is not None:
        for name, scores in (("write", writes), ("read", read), ("path", writes * read)):
            if scores.shape != (n,) or not torch.isfinite(scores).all() or (scores < 0).any():
                raise ValueError("invalid position scores")
            # Stable ties go to the more recent position, so all-zero scores recover tail.
            ranked = torch.argsort(scores[:len(pool)].flip(0), descending=True, stable=True)[:free]
            out[name] = tuple(sorted(pool[-1-j] for j in ranked.tolist())) + recent
    return out


def causal_mask(indices, n, dtype):
    columns = torch.arange(n, device=indices.device)
    mask = torch.zeros((len(indices), n), device=indices.device, dtype=dtype)
    return mask.masked_fill_(columns[None, :] > indices[:, None], -torch.inf)[None, None]


def replay(model, prefix, work, bank, positions, policy, chunk):
    """Recompute selected K/V in parallel per layer under their original causal mask.

    HF computes fresh Q,K,V at the chosen absolute positions. Scatter K,V into
    the working cache, then attend against that cache with unselected rows frozen.
    No cache append happens inside this call.
    """
    if not positions:
        return
    n = prefix.size(1)
    if (positions[0] < bank.span.stop or positions[-1] >= n or
            tuple(positions) != tuple(sorted(set(positions))) or work.get_seq_length() != n):
        raise ValueError("invalid replay positions or cache length")
    idx = torch.tensor(positions, device=prefix.device, dtype=torch.long)
    mask = causal_mask(idx, n, keys(work, 0).dtype)
    updated = []

    def inject(m, q, k, v, attention_mask, **kwargs):
        i = m.layer_idx
        if k.size(2) != len(positions) or i != len(updated):
            raise ValueError("unexpected K/V append or layer order")
        updated.append(i)
        ks, vs = keys(work, i), values(work, i)
        ks.index_copy_(2, idx, k)
        vs.index_copy_(2, idx, v)
        return attend(m, q, ks, vs, mask, bank, policy, chunk, kwargs)

    with observe(model.model.layers, inject):
        model(input_ids=prefix.index_select(1, idx), attention_mask=mask,
              position_ids=idx[None], cache_position=idx, use_cache=False, logits_to_keep=1)
    if len(updated) != len(model.model.layers) or work.get_seq_length() != n:
        raise RuntimeError("failed to replay all layers without changing length")
