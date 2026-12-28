"""Operations on full-attention Hugging Face caches, one unpadded sequence at a time."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import NamedTuple, Optional

import torch


class Span(NamedTuple):
    start: int
    end: int
    p: float


@dataclass(frozen=True)
class Arm:
    name: str
    # None skips replay. 'zero' runs a matched numerical control.
    replay: Optional[str]
    decode: str


ARMS = (
    Arm("vanilla", None, "zero"),
    Arm("sham", "zero", "zero"),
    Arm("fixed_decode", None, "fixed"),
    Arm("fixed_sham_decode", "zero", "fixed"),
    Arm("fixed_restore", "fixed", "zero"),
    Arm("fixed_both", "fixed", "fixed"),
    Arm("qk_decode", None, "qk"),
    Arm("qk_sham_decode", "zero", "qk"),
    Arm("qk_restore", "qk", "zero"),
    Arm("qk_both", "qk", "qk"),
    # Same non-abstained events and replay budget as qk_both, fixed age.
    Arm("eligible_fixed", "eligible", "eligible"),
)


def keys(cache, i):
    if hasattr(cache, "layers"):
        return cache.layers[i].keys
    return cache.key_cache[i]


def age_plans(ages, fixed=4096):
    return {"zero": (0,) * len(ages), "fixed": (fixed,) * len(ages),
            "qk": tuple(ages), "eligible": tuple(fixed if a else 0 for a in ages)}


def check_spans(spans, prefix_len):
    last = 0
    for s, e, p in spans:
        if not 0 <= last <= s < e <= prefix_len or not 0 < p <= 1:
            raise ValueError(f"invalid or overlapping D3 span {(s, e, p)} for {prefix_len}")
        last = e


def cut_for(spans, prefix_len, cap):
    check_spans(spans, prefix_len)
    if cap < 1:
        raise ValueError("suffix cap must be positive")
    return max(spans[-1].end, prefix_len - cap) if spans else prefix_len


def inv_freq(dim, theta, device):
    """Use the same additional D5 rotation as v10, including on Llama-3.1."""
    if dim % 2 or theta <= 0:
        raise ValueError("expected full, even-dimensional RoPE")
    # Match the original D5 frequency table, including where fp32 pow is done.
    cpu = torch.arange(0, dim, 2, dtype=torch.float32, device="cpu")
    return (1.0 / (float(theta) ** (cpu / dim))).to(device)


def rotate(x, angles):
    first, second = x.float().chunk(2, dim=-1)
    phase = torch.cat((angles, angles), dim=-1)
    return x.float() * phase.cos() + torch.cat((-second, first), dim=-1) * phase.sin()


def set_ages(dst, original, spans, ages, first, theta):
    """Always start from pristine K. A zero age copies K bit-for-bit, even in bf16."""
    if not spans:
        return
    if dst is original or len(spans) != len(ages):
        raise ValueError("need independent destination and one age per span")
    k0 = keys(original, first)
    freq = inv_freq(k0.shape[-1], theta, k0.device)
    angles = [-age * span.p * freq for span, age in zip(spans, ages)]
    for i in range(first, len(original)):
        source, dest = keys(original, i), keys(dst, i)
        if dest.data_ptr() == source.data_ptr():
            raise RuntimeError("cache alias would modify the shared prefix")
        for (s, e, _), age, angle in zip(spans, ages, angles):
            block = source[:, :, s:e]
            dest[:, :, s:e].copy_(rotate(block, angle) if age else block)


@torch.inference_mode()
def prepare(model, base, prefix, spans, plans, arm, first, theta, cap):
    """Replay exactly the same suffix for every matched cell. Never consume the query twice."""
    length = prefix.shape[-1]
    if base.get_seq_length() != length or prefix.shape[0] != 1:
        raise ValueError("cache and prefix do not align")
    cut = cut_for(spans, length, cap)
    cache = deepcopy(base)
    replay = arm.replay is not None and cut < length
    if replay:
        cache.crop(cut)
        if cache.get_seq_length() != cut:
            raise RuntimeError("unsupported cache crop")
        if arm.replay != "zero":
            set_ages(cache, base, spans, plans[arm.replay], first, theta)
        cache = model(input_ids=prefix[:, cut:], past_key_values=cache, use_cache=True,
                      logits_to_keep=1).past_key_values
        if cache.get_seq_length() != length:
            raise RuntimeError("replay changed token count")
    # A restore arm keeps the recomputed suffix intact. Do not roll the entire
    # cache back, do not edit V, and never undo a rotation by rounding twice.
    if (not replay and arm.decode != "zero") or (replay and arm.decode != arm.replay):
        set_ages(cache, base, spans, plans[arm.decode], first, theta)
    return cache, length - cut if replay else 0
