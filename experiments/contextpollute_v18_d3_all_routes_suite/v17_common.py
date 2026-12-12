#!/usr/bin/env python3
"""Shared utilities for ContextPollute v17 D3-Replacement Suite (Routes 1, 2, 3).

Provides:
  - Safe in-place RoPE shift under torch.no_grad() and CPU KV offload/clone helpers
  - Historical tool-name & entity/ID extraction (zero-training lexical/structural features)
  - GQA-compatible value-weighted attention attribution per historical unit (zero extra forward)
  - Decision-token logit margin / entropy diagnostics
  - Dual-view (polluted + clean) evaluation summary with Trigger Rate, Tool vs Arg decomposition,
    and paired bootstrap 95% CIs
"""
from __future__ import annotations

import gc
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F

_TOOL_NAME_RE = re.compile(r'"name"\s*:\s*"([^"]+)"')
_ARG_OPEN_RE = re.compile(r'"(?:arguments|parameters)"\s*:\s*\{')
# Matches IDs, order codes, dates, numbers, emails, snake_case identifiers >= 3 chars
_ENTITY_RE = re.compile(
    r"\b(?:[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
    r"|[A-Z0-9]{4,}"
    r"|\d{2,}(?:[-/:.]\d+)*"
    r"|[a-zA-Z]+_[a-zA-Z0-9_]+)\b"
)
_STOP_ENTITIES = {
    "tool_call", "tool_response", "arguments", "parameters", "name",
    "status", "error", "success", "true", "false", "null", "none",
}


# ---------------------------------------------------------------------------
# KV Cache & Exact In-Place RoPE Utilities
# ---------------------------------------------------------------------------
def iter_kv_layers(past_key_values: Any) -> Tuple[int, str]:
    if hasattr(past_key_values, "layers"):
        return len(past_key_values.layers), "layers"
    if hasattr(past_key_values, "key_cache"):
        return len(past_key_values.key_cache), "key_cache"
    return len(past_key_values), "tuple"


def get_k_tensor(past_key_values: Any, layer_idx: int, mode: str) -> torch.Tensor:
    if mode == "layers":
        return past_key_values.layers[layer_idx].keys
    if mode == "key_cache":
        return past_key_values.key_cache[layer_idx]
    return past_key_values[layer_idx][0]


def get_v_tensor(past_key_values: Any, layer_idx: int, mode: str) -> torch.Tensor:
    if mode == "layers":
        return past_key_values.layers[layer_idx].values
    if mode == "key_cache":
        return past_key_values.value_cache[layer_idx]
    return past_key_values[layer_idx][1]


def free_kv(cache_obj: Any) -> None:
    if cache_obj is None:
        return
    if hasattr(cache_obj, "layers"):
        for ly in cache_obj.layers:
            ly.keys = None
            ly.values = None
    elif hasattr(cache_obj, "key_cache"):
        cache_obj.key_cache.clear()
        cache_obj.value_cache.clear()
    del cache_obj



def offload_kv_to_cpu(cache_obj: Any) -> Any:
    if hasattr(cache_obj, "layers"):
        for ly in cache_obj.layers:
            if ly.keys is not None:
                ly.keys = ly.keys.detach().cpu()
                ly.values = ly.values.detach().cpu()
    elif hasattr(cache_obj, "key_cache"):
        for i in range(len(cache_obj.key_cache)):
            cache_obj.key_cache[i] = cache_obj.key_cache[i].detach().cpu()
            cache_obj.value_cache[i] = cache_obj.value_cache[i].detach().cpu()

    return cache_obj


def clone_kv_to_device(src: Any, device: torch.device, clone_fn: Any) -> Any:
    dst = clone_fn(src)
    if hasattr(dst, "layers"):
        for ly in dst.layers:
            if ly.keys is not None and ly.keys.device != device:
                ly.keys = ly.keys.to(device)
                ly.values = ly.values.to(device)
    elif hasattr(dst, "key_cache"):
        for i in range(len(dst.key_cache)):
            if dst.key_cache[i].device != device:
                dst.key_cache[i] = dst.key_cache[i].to(device)
                dst.value_cache[i] = dst.value_cache[i].to(device)
    return dst


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    return torch.cat((-x[..., d:], x[..., :d]), dim=-1)


def get_inv_freq(head_dim: int, rope_theta: float = 1000000.0) -> torch.Tensor:
    return 1.0 / (
        float(rope_theta) ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim))
    )


@torch.no_grad()
def apply_rope_shift_inplace(
    past_key_values: Any,
    spans: Sequence[Tuple[Tuple[int, int], float]],
    *,
    delta_pos: float = -4096.0,
    rope_theta: float = 1000000.0,
    start_layer_frac: float = 0.15,
    use_soft_prob: bool = True,
) -> None:
    """In-place exact fp32-computed RoPE shift K'_i = R(delta_pos * p_i) K_i."""
    if not spans or abs(float(delta_pos)) < 1e-6:
        return
    n_layers, mode = iter_kv_layers(past_key_values)
    l0 = int(n_layers * start_layer_frac)
    head_dim = get_k_tensor(past_key_values, min(l0, n_layers - 1), mode).shape[-1]
    freqs_cpu = get_inv_freq(head_dim, rope_theta)

    for li in range(l0, n_layers):
        kt = get_k_tensor(past_key_values, li, mode)
        seq_len = kt.shape[2]
        freqs_dev = freqs_cpu.to(device=kt.device)
        for (ts, te), prob in spans:
            s, e = max(0, int(ts)), min(seq_len, int(te))
            if s >= e:
                continue
            shift = float(delta_pos) * (float(prob) if use_soft_prob else 1.0)
            if abs(shift) < 1e-6:
                continue
            angles = shift * freqs_dev
            emb = torch.cat([angles, angles], dim=-1).view(1, 1, 1, head_dim)
            cos_v, sin_v = torch.cos(emb), torch.sin(emb)
            k_seg = kt[:, :, s:e, :].float()
            k_rot = k_seg * cos_v + rotate_half(k_seg) * sin_v
            kt[:, :, s:e, :].copy_(k_rot.to(kt.dtype))


def collect_eos_ids(tokenizer: Any, model: Any) -> Set[int]:
    ids: Set[int] = set()
    for val in (getattr(tokenizer, "eos_token_id", None), getattr(model.config, "eos_token_id", None)):
        if isinstance(val, int):
            ids.add(val)
        elif isinstance(val, (list, tuple, set)):
            ids.update(int(x) for x in val if x is not None)
    return ids


# ---------------------------------------------------------------------------
# Tool-Name & Entity Extraction Helpers
# ---------------------------------------------------------------------------
def extract_tool_name_from_text(text: str) -> Optional[str]:
    m = _TOOL_NAME_RE.search(text or "")
    return m.group(1).strip() if m else None


def extract_all_tool_names(text: str) -> List[str]:
    return [m.group(1).strip() for m in _TOOL_NAME_RE.finditer(text or "")]


def extract_entity_tokens(text: str) -> Set[str]:
    """Extract salient entity/ID/numeric tokens (case-insensitive) for relevance matching."""
    out: Set[str] = set()
    for m in _ENTITY_RE.finditer(text or ""):
        tok = m.group(0).strip().lower()
        if len(tok) >= 2 and tok not in _STOP_ENTITIES:
            out.add(tok)
    return out


def entity_jaccard_and_recall(user_text: str, unit_text: str) -> Tuple[float, float]:
    """Returns (jaccard, user_entity_recall) between current user turn and a historical unit."""
    u_ent = extract_entity_tokens(user_text)
    h_ent = extract_entity_tokens(unit_text)
    if not u_ent or not h_ent:
        return 0.0, 0.0
    inter = len(u_ent & h_ent)
    union = len(u_ent | h_ent)
    return float(inter) / float(max(union, 1)), float(inter) / float(max(len(u_ent), 1))


def get_current_user_text(messages: Sequence[Dict[str, Any]]) -> str:
    for m in reversed(messages):
        if m.get("role") == "user":
            c = m.get("content", "")
            return c if isinstance(c, str) else str(c)
    return ""


def get_unit_text_from_ids(tokenizer: Any, full_ids: Sequence[int], span: Tuple[int, int]) -> str:
    s, e = max(0, int(span[0])), min(len(full_ids), int(span[1]))
    if s >= e:
        return ""
    return tokenizer.decode(full_ids[s:e], skip_special_tokens=False)


# ---------------------------------------------------------------------------
# Native Attention Attribution (Zero Extra Forward Passes, GQA-Safe)
# ---------------------------------------------------------------------------
def repeat_kv_heads(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    bsz, n_kv, seq_len, d = x.shape
    return x[:, :, None, :, :].expand(bsz, n_kv, n_rep, seq_len, d).reshape(bsz, n_kv * n_rep, seq_len, d)


def capture_q_and_hidden_on_step(
    model: Any,
    input_ids: torch.Tensor,
    past_key_values: Any = None,
    position_ids: Optional[torch.Tensor] = None,
) -> Tuple[Any, Dict[int, torch.Tensor], torch.Tensor]:
    """Single forward pass that captures post-RoPE-approx query states (q_proj followed by q_norm) per layer
    and the last-layer hidden state of the final token, without breaking SDPA/FlashAttention.
    """
    q_by_layer: Dict[int, torch.Tensor] = {}
    hooks = []
    layers = model.model.layers if hasattr(model, "model") else model.layers

    def _make_hook(li: int, n_q: int, head_dim: int):
        def _hook(_mod, _inp, out):
            # out: [B, T, n_q * head_dim] -> take last token [1, n_q, 1, D]
            q = out[:, -1:, :].detach()
            q = q.view(q.shape[0], 1, n_q, head_dim).transpose(1, 2).contiguous()
            norm = getattr(layers[li].self_attn, "q_norm", None)
            q_by_layer[li] = (norm(q) if norm is not None else q).float()
        return _hook

    n_q = int(getattr(model.config, "num_attention_heads", 32))
    head_dim = int(getattr(model.config, "head_dim", model.config.hidden_size // n_q))
    for li, ly in enumerate(layers):
        if hasattr(ly, "self_attn") and hasattr(ly.self_attn, "q_proj"):
            hooks.append(ly.self_attn.q_proj.register_forward_hook(_make_hook(li, n_q, head_dim)))

    try:
        kwargs: Dict[str, Any] = {
            "input_ids": input_ids,
            "use_cache": True,
            "output_hidden_states": True,
        }
        if past_key_values is not None:
            kwargs["past_key_values"] = past_key_values
        if position_ids is not None:
            kwargs["position_ids"] = position_ids
        with torch.no_grad():
            out = model(**kwargs)
        last_hidden = out.hidden_states[-1][:, -1, :].detach().float()  # [1, H]
    finally:
        for h in hooks:
            h.remove()
    return out, q_by_layer, last_hidden


@torch.no_grad()
def compute_unit_attention_attribution(
    q_by_layer: Dict[int, torch.Tensor],
    past_key_values: Any,
    unit_spans: Sequence[Tuple[int, int]],
    *,
    rope_theta: float = 1000000.0,
    query_pos: Optional[int] = None,
    layer_lo_frac: float = 0.25,
    layer_hi_frac: float = 0.85,
) -> Dict[str, List[float]]:
    """Compute per-unit raw attention mass and value-weighted attention contribution
    directly from captured query states + KV cache (GQA-compatible, fp32-accurate).

    Note: Because `q_proj` is captured pre-RoPE, we rotate `q` by `query_pos` so that
    `q @ K^T` uses the exact relative RoPE geometry against the cached post-RoPE Keys.
    """
    n_units = len(unit_spans)
    if n_units == 0:
        return {"raw_mass": [], "v_weighted_mass": [], "raw_share": [], "v_weighted_share": []}

    n_layers, mode = iter_kv_layers(past_key_values)
    l_lo = int(n_layers * layer_lo_frac)
    l_hi = max(l_lo + 1, int(n_layers * layer_hi_frac))

    raw_acc = np.zeros(n_units, dtype=np.float64)
    vw_acc = np.zeros(n_units, dtype=np.float64)
    n_used = 0

    for li in range(l_lo, min(l_hi, n_layers)):
        if li not in q_by_layer:
            continue
        q = q_by_layer[li]  # [1, n_q, 1, D]
        k = get_k_tensor(past_key_values, li, mode)  # [1, n_kv, T, D]
        v = get_v_tensor(past_key_values, li, mode)  # [1, n_kv, T, D]
        dev = k.device
        qf = q.to(device=dev, dtype=torch.float32)
        kf = k.float()
        vf = v.float()

        T = kf.shape[2]
        D = kf.shape[-1]
        q_pos = float(T if query_pos is None else query_pos)
        freqs = get_inv_freq(D, rope_theta).to(device=dev)
        angles = q_pos * freqs
        emb = torch.cat([angles, angles], dim=-1).view(1, 1, 1, D)
        qf = qf * torch.cos(emb) + rotate_half(qf) * torch.sin(emb)

        n_rep = qf.shape[1] // kf.shape[1]
        # Group Q heads directly. Avoid replicating a long history for every Q head.
        logits = torch.matmul(qf.view(1, kf.shape[1], n_rep, D), kf.transpose(-1, -2))
        probs = torch.softmax(logits.view(-1, T) / math.sqrt(float(D)), dim=-1)
        v_norm = vf.norm(dim=-1).squeeze(0).repeat_interleave(n_rep, dim=0)
        vw = probs * v_norm  # [n_q, T]

        probs_mean = probs.mean(dim=0)  # [T]
        vw_mean = vw.mean(dim=0)  # [T]

        for ui, (ts, te) in enumerate(unit_spans):
            s, e = max(0, int(ts)), min(T, int(te))
            if s < e:
                raw_acc[ui] += float(probs_mean[s:e].sum().item())
                vw_acc[ui] += float(vw_mean[s:e].sum().item())
        n_used += 1

    if not n_used:
        raise RuntimeError("Missing attention projections")
    if n_used > 0:
        raw_acc /= float(n_used)
        vw_acc /= float(n_used)

    raw_tot = float(raw_acc.sum()) + 1e-12
    vw_tot = float(vw_acc.sum()) + 1e-12
    return {
        "raw_mass": [round(float(x), 6) for x in raw_acc],
        "v_weighted_mass": [round(float(x), 6) for x in vw_acc],
        "raw_share": [round(float(x / raw_tot), 6) for x in raw_acc],
        "v_weighted_share": [round(float(x / vw_tot), 6) for x in vw_acc],
    }


def logits_margin_and_entropy(logits_1d: torch.Tensor) -> Tuple[float, float]:
    """Compute (top1 - top2 logit margin, Shannon entropy) on next-token logits."""
    x = logits_1d.detach().float()
    top2 = torch.topk(x, k=min(2, x.numel())).values
    margin = float((top2[0] - top2[1]).item()) if top2.numel() >= 2 else 0.0
    probs = torch.softmax(x, dim=-1)
    ent = float(-(probs * torch.log(probs.clamp_min(1e-12))).sum().item())
    return margin, ent


# ---------------------------------------------------------------------------
# Dual-View Evaluation & Paired Bootstrap Reporting
# ---------------------------------------------------------------------------
def paired_bootstrap(a: Sequence[float], b: Sequence[float], groups=None, n_boot: int = 10000, seed: int = 1221) -> Tuple[float, float, float]:
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    diff = arr_b - arr_a
    mean_d = float(diff.mean()) if len(diff) else 0.0
    if len(diff) <= 1:
        return mean_d, mean_d, mean_d
    rng = np.random.default_rng(seed)
    _, inv = np.unique(groups if groups is not None else np.arange(len(diff)), return_inverse=True)
    size = np.bincount(inv)
    total = np.bincount(inv, weights=diff)
    idx = rng.integers(0, len(size), size=(n_boot, len(size)))
    means = total[idx].sum(axis=1) / size[idx].sum(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return mean_d, float(lo), float(hi)


def error_decomp(records: Sequence[Dict[str, Any]], ref_arm: str, tgt_arm: str) -> Dict[str, int]:
    fix_tool = fix_arg = harm_tool = harm_arg = 0
    for rec in records:
        r_m = rec["arms"][ref_arm]
        t_m = rec["arms"][tgt_arm]
        rb, tb = bool(r_m["behavior_correct"]), bool(t_m["behavior_correct"])
        if not rb and tb:
            if not bool(r_m["tool_name_correct"]) and bool(t_m["tool_name_correct"]):
                fix_tool += 1
            else:
                fix_arg += 1
        elif rb and not tb:
            if bool(r_m["tool_name_correct"]) and not bool(t_m["tool_name_correct"]):
                harm_tool += 1
            else:
                harm_arg += 1
    return {
        "fix_tool": fix_tool,
        "fix_arg": fix_arg,
        "harm_tool": harm_tool,
        "harm_arg": harm_arg,
    }


def print_dual_view_summary(records: Sequence[Dict[str, Any]], arm_names: Sequence[str], title: str) -> str:
    lines = [f"\n=== {title} | Total Records={len(records)} ==="]
    views = sorted({r.get("view", "polluted") for r in records})
    for vw in views:
        sub = [r for r in records if r.get("view", "polluted") == vw]
        if not sub:
            continue
        lines.append(f"\n--- View: {vw.upper()} (N={len(sub)}) ---")
        lines.append(
            f"{'Arm':28s} | {'Trig%':>6s} | {'BehAcc':>7s} | {'dBeh(95%CI)':>19s} | "
            f"{'ToolAcc':>7s} | {'ArgEM':>7s} | {'Arg|Tok':>7s} | {'Fix(T/A)':>9s} | {'Harm(T/A)':>9s}"
        )
        lines.append("-" * 124)
        ref_arm = arm_names[0]
        ref_beh = [float(r["arms"][ref_arm]["behavior_correct"]) for r in sub]
        for arm in arm_names:
            if any(arm not in r["arms"] for r in sub):
                continue
            trig = 100.0 * float(np.mean([float(r["arms"][arm].get("triggered", False)) for r in sub]))
            beh = [float(r["arms"][arm]["behavior_correct"]) for r in sub]
            tool = [float(r["arms"][arm]["tool_name_correct"]) for r in sub]
            arg = [float(r["arms"][arm]["arg_exact_match"]) for r in sub]
            arg_on_ok = [
                float(r["arms"][arm]["arg_exact_match"])
                for r in sub
                if r["arms"][arm]["tool_name_correct"]
            ]
            arg_cond = 100.0 * float(np.mean(arg_on_ok)) if arg_on_ok else 0.0
            if arm == ref_arm:
                ci_str = "       baseline"
                fix_s = "     -"
                harm_s = "     -"
            else:
                dm, lo, hi = paired_bootstrap(ref_beh, beh, [r["seed_id"] for r in sub])
                ci_str = f"{dm*100:+6.2f}[{lo*100:+5.2f},{hi*100:+5.2f}]"
                dec = error_decomp(sub, ref_arm, arm)
                fix_s = f"{dec['fix_tool']:3d}/{dec['fix_arg']:<3d}"
                harm_s = f"{dec['harm_tool']:3d}/{dec['harm_arg']:<3d}"
            lines.append(
                f"{arm:28s} | {trig:5.1f}% | {100*np.mean(beh):6.2f}% | {ci_str:>19s} | "
                f"{100*np.mean(tool):6.2f}% | {100*np.mean(arg):6.2f}% | {arg_cond:6.2f}% | "
                f"{fix_s:>9s} | {harm_s:>9s}"
            )
    text = "\n".join(lines)
    print(text)
    return text
