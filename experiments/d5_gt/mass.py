"""Separate RoPE's effect on total event attention from its within-event distribution."""
from __future__ import annotations

from contextlib import contextmanager
from copy import copy
import math

import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from ..d5_replay.cache import inv_freq, keys, rotate
from .design import AGE

SDPA = ALL_ATTENTION_FUNCTIONS["sdpa"]
BIAS_MODES = frozenset(("mass", "shape", "guard", "phase_guard", "mean_guard", "quarter",
                        "hard", "masked_phase"))
ROTATED = frozenset(("phase", "gentle", "shape", "phase_guard", "masked_phase"))


@contextmanager
def observe(layers, operator):
    """Use HF's already-normalized, already-rotated Q/K and restore every config.

    Only the local attention modules receive an alternate dispatch key. Model
    masking stays on the native SDPA path. Do not replace the global SDPA entry.
    """
    tag = "gt_repair_" + str(id(operator))
    if tag in ALL_ATTENTION_FUNCTIONS:
        raise RuntimeError("nested reuse of the same attention operator")
    old = []
    ALL_ATTENTION_FUNCTIONS[tag] = operator
    try:
        for layer in layers:
            m = layer.self_attn
            if m.config._attn_implementation != "sdpa":
                raise ValueError("use the SDPA attention implementation")
            old.append((m, m.config))
            m.config = copy(m.config)
            m.config._attn_implementation = tag
        yield
    finally:
        for m, cfg in old:
            m.config = cfg
        del ALL_ATTENTION_FUNCTIONS[tag]


def values(cache, layer):
    if hasattr(cache, "layers"):
        return cache.layers[layer].values
    return cache.value_cache[layer]


def group_dot(q, k, scale):
    """[1, H, M, D] times [1, KV, E, D] -> [1, H, M, E] in float32."""
    b, h, m, d = q.shape
    kv = k.shape[1]
    if b != 1 or h % kv or k.shape[-1] != d:
        raise ValueError("invalid GQA shapes")
    logits = q.float().reshape(kv, h // kv * m, d) @ k[0].float().transpose(-1, -2)
    return logits.view(1, h, m, k.size(2)) * scale


def log_shift(q, k0, k1, scale):
    """Log ratio of event attention odds with all non-event logits held fixed."""
    x = group_dot(q, k0, scale).logsumexp(-1, keepdim=True)
    y = group_dot(q, k1, scale).logsumexp(-1, keepdim=True)
    return y - x


def offset(mode, delta):
    # In 'shape' and 'phase_guard' the cache already contains the aged K.
    if mode == "mass":
        return delta
    if mode == "shape":
        return -delta
    if mode == "guard":
        return delta.clamp_max(0)
    if mode == "phase_guard":
        return -delta.clamp_min(0)
    if mode == "mean_guard":
        return delta.clamp_max(0).mean(1, keepdim=True)
    raise ValueError(mode)


class Bank:
    """Original and fixed rotated keys for the GT block only. Values always come from base."""

    def __init__(self, base, prompt, first, theta):
        self.base = base
        self.span = slice(prompt.start, prompt.end)
        self.first = first
        k = keys(base, first)
        self.freq = inv_freq(k.shape[-1], theta, k.device)
        self.fixed = {i: self.rotate(i, AGE) for i in range(first, len(base))}
        self.stage = "replay"
        self.totals = {}

    def record(self, delta):
        # Aggregate on device. No host synchronization in the decode loop.
        totals = torch.stack(((delta > 0).sum(), delta.clamp_min(0).sum(),
                              (-delta).clamp_min(0).sum()))
        if self.stage not in self.totals:
            self.totals[self.stage] = [0, totals]
        else:
            self.totals[self.stage][1].add_(totals)
        self.totals[self.stage][0] += delta.numel()

    def stats(self):
        observed = {}
        for stage, (n, counts) in self.totals.items():
            up, pos, neg = counts.tolist()
            observed[stage] = dict(head_queries=n, positive=int(up),
                                   positive_log_odds=pos, negative_log_odds=neg)
        return observed

    def source(self, i):
        return keys(self.base, i)[:, :, self.span]

    def rotate(self, i, age):
        block = self.source(i)
        return rotate(block, -age * self.freq).to(block.dtype)

    def apply(self, cache, policy):
        mode, age = policy
        if cache is self.base:
            raise ValueError("never change the original cache")
        for i in range(self.first, len(self.base)):
            target = keys(cache, i)
            if target.data_ptr() == keys(self.base, i).data_ptr():
                raise ValueError("cache aliases base")
            if mode in ROTATED:
                source = self.fixed[i] if age == AGE else self.rotate(i, age)
            else:
                source = self.source(i)
            target[:, :, self.span].copy_(source)
            if i >= int(0.60 * len(self.base)):
                original = values(self.base, i)[:, :, self.span]
                edited = values(cache, i)[:, :, self.span]
                if original.data_ptr() == edited.data_ptr():
                    raise ValueError("value cache aliases base")
                edited.copy_(original.float() * 0.4 if mode == "gentle" else original)


def attend(module, q, k, v, mask, bank, mode, chunk, kwargs):
    """All queries follow the event. Preserve the exact mask on background keys."""
    i = module.layer_idx
    if mode not in BIAS_MODES or i < bank.first:
        return SDPA(module, q, k, v, mask, **kwargs)
    if mask is None and q.shape[-2] != 1:
        raise ValueError("multi-query intervention requires an explicit causal mask")
    scale = kwargs.get("scaling") or module.scaling
    local = dict(kwargs, is_causal=False)
    outputs = []
    for j in range(0, q.size(2), chunk):
        query = q[:, :, j:j+chunk]
        if mode in {"quarter", "hard", "masked_phase"}:
            value = {"quarter": math.log(0.25), "hard": -math.inf, "masked_phase": 0.0}[mode]
            heads = query.size(1) if mode == "masked_phase" else 1
            bias = query.new_full((1, heads, query.size(2), 1), value)
        else:
            delta = log_shift(query, bank.source(i), bank.fixed[i], scale)
            if mode == "guard":
                bank.record(delta)
            bias = offset(mode, delta)
        shape = (*bias.shape[:-1], k.size(2))
        if mask is None:
            additive = query.new_zeros(shape)
        else:
            raw = mask[:, :, j:j+chunk, :k.size(2)]
            if raw.dtype == torch.bool:
                raw = torch.zeros_like(raw, dtype=query.dtype).masked_fill_(~raw, -torch.inf)
            additive = raw.to(query.dtype).expand(shape).clone()
        additive[..., bank.span] += bias.to(query.dtype)
        outputs.append(SDPA(module, query, k, v, additive, **local)[0])
    return (outputs[0] if len(outputs) == 1 else torch.cat(outputs, 1)), None
