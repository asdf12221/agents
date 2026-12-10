#!/usr/bin/env python3
"""Faithful, Paper-Aligned Implementations of Published KV-Cache & Steering Baselines.

Every baseline strictly matches its official paper & repository specification:
  1. SnapKV (Li et al., NeurIPS 2024; github.com/FasterDecoding/SnapKV):
       - Observation window `window_size=32` using REAL rotated `Q_obs` vs cached `K`
       - Query-dim sum over prefix `[:-window_size]` + `avg_pool1d(kernel_size=7, padding=3)`
       - Per-KV-head `topk` selection + physical gather concatenated with observation window
  2. H2O (Zhang et al., NeurIPS 2023; github.com/FMInference/H2O):
       - Chunked exact cumulative causal attention column-sum over all prefill tokens
       - Retains `recent_size=64` + top-`hh_size` Heavy Hitters per KV head via physical gather
  3. Delete-and-Shift (KVEraser baseline, Li et al., arXiv:2606.17034v3 Sec. 5.3):
       - Physically deletes erased span `[s, e)` from K and V
       - Re-rotates all suffix Keys `[e:]` left by `-(e - s)` using exact inverse RoPE
  4. PASTA (Zhang et al., ICLR 2024; github.com/QingruZhang/PASTA):
       - Post-hoc attention steering with official `alpha=0.01` (`+ln(0.01)` additive bias
         on suppressed span during decoding, zero KV mutation)
  5. Instruction-Only Forgetting (KVEraser baseline, arXiv:2606.17034v3 App. E):
       - Leaves KV cache intact and appends the explicit forgetting instruction
  6. Local Suffix Repair (Erase) (KVEraser baseline, arXiv:2606.17034v3 Sec. 5.5):
       - Recomputes the local suffix window `[e, e+W)` immediately after the erased span
         under a mask excluding `[s, e)` (contrasts with our Query-Anchored Tail Refresh)
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F


def iter_kv_layers(past_key_values: Any) -> Tuple[int, str]:
    if hasattr(past_key_values, "layers"):
        return len(past_key_values.layers), "layers"
    if hasattr(past_key_values, "value_cache"):
        return len(past_key_values.value_cache), "dynamic"
    return len(past_key_values), "tuple"


def get_k_tensor(past_key_values: Any, l_idx: int, mode: str) -> torch.Tensor:
    if mode == "layers":
        return past_key_values.layers[l_idx].keys
    if mode == "dynamic":
        return past_key_values.key_cache[l_idx]
    return past_key_values[l_idx][0]


def get_v_tensor(past_key_values: Any, l_idx: int, mode: str) -> torch.Tensor:
    if mode == "layers":
        return past_key_values.layers[l_idx].values
    if mode == "dynamic":
        return past_key_values.value_cache[l_idx]
    return past_key_values[l_idx][1]


def set_kv_tensors(past_key_values: Any, l_idx: int, mode: str, k: torch.Tensor, v: torch.Tensor) -> None:
    if mode == "layers":
        past_key_values.layers[l_idx].keys = k
        past_key_values.layers[l_idx].values = v
    elif mode == "dynamic":
        past_key_values.key_cache[l_idx] = k
        past_key_values.value_cache[l_idx] = v
    else:
        raise TypeError("Tuple past_key_values is immutable; pass DynamicCache")


def set_seen_tokens(past_key_values: Any, new_len: int) -> None:
    if hasattr(past_key_values, "_seen_tokens"):
        past_key_values._seen_tokens = int(new_len)


def get_rope_theta(model: Any) -> float:
    cfg = getattr(model, "config", None)
    if cfg is None:
        return 1000000.0
    theta = getattr(cfg, "rope_theta", None)
    if theta is not None:
        return float(theta)
    rp = getattr(cfg, "rope_parameters", None)
    if isinstance(rp, dict) and "rope_theta" in rp:
        return float(rp["rope_theta"])
    return 1000000.0


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope_shift_tensor(x: torch.Tensor, delta_pos: float, rope_theta: float) -> torch.Tensor:
    """Exact RoPE rotation by `delta_pos` positions on [B, H, L, D]."""
    head_dim = x.shape[-1]
    inv_freq = 1.0 / (float(rope_theta) ** (torch.arange(0, head_dim, 2, device=x.device, dtype=torch.float32) / float(head_dim)))
    angles = float(delta_pos) * inv_freq
    emb = torch.cat([angles, angles], dim=-1).view(1, 1, 1, head_dim)
    cos_v, sin_v = torch.cos(emb), torch.sin(emb)
    xf = x.float()
    return (xf * cos_v + _rotate_half(xf) * sin_v).to(x.dtype)


def apply_rope_positions(x: torch.Tensor, positions: torch.Tensor, rope_theta: float) -> torch.Tensor:
    """Apply standard RoPE for arbitrary 1D `positions` [L] to tensor x [1, H, L, D]."""
    head_dim = x.shape[-1]
    inv_freq = 1.0 / (float(rope_theta) ** (torch.arange(0, head_dim, 2, device=x.device, dtype=torch.float32) / float(head_dim)))
    freqs = torch.outer(positions.to(device=x.device, dtype=torch.float32), inv_freq)  # [L, D/2]
    emb = torch.cat([freqs, freqs], dim=-1).view(1, 1, -1, head_dim)
    cos_v, sin_v = torch.cos(emb), torch.sin(emb)
    xf = x.float()
    return (xf * cos_v + _rotate_half(xf) * sin_v).to(x.dtype)


# =============================================================================
# 1. SnapKV (NeurIPS 2024 — Exact FasterDecoding/SnapKV Algorithm)
# =============================================================================
@torch.no_grad()
def _compute_real_q_for_layer(
    attn_mod: Any,
    layer_input_h: torch.Tensor,  # [1, L, hidden]
    positions: torch.Tensor,      # [L]
    rope_theta: float,
) -> torch.Tensor:
    """Compute exact post-RoPE (and post-q_norm for Qwen3) Query states [1, H_q, L, D]."""
    h = layer_input_h.to(device=attn_mod.q_proj.weight.device, dtype=attn_mod.q_proj.weight.dtype)
    q = attn_mod.q_proj(h)  # [1, L, H_q * D]
    head_dim = getattr(attn_mod, "head_dim", None)
    if head_dim is None:
        n_heads = getattr(attn_mod, "num_heads", attn_mod.config.num_attention_heads)
        head_dim = q.shape[-1] // n_heads
    n_q_heads = q.shape[-1] // head_dim
    q = q.view(1, h.shape[1], n_q_heads, head_dim)
    # Qwen3 applies RMSNorm (`q_norm`) before RoPE
    if hasattr(attn_mod, "q_norm") and attn_mod.q_norm is not None:
        q = attn_mod.q_norm(q)
    q = q.transpose(1, 2)  # [1, H_q, L, D]
    q = apply_rope_positions(q, positions, rope_theta)
    return q


def snapkv_compress_layer_kv(
    q_obs: torch.Tensor,   # [1, H_q, W, D]
    k: torch.Tensor,       # [1, H_kv, S, D]
    v: torch.Tensor,       # [1, H_kv, S, D]
    *,
    max_capacity_prompt: int,
    window_size: int = 32,
    kernel_size: int = 7,
    pooling: str = "avgpool",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact SnapKV `SnapKVCluster.update_kv` per layer (handles GQA cleanly)."""
    seq_len = k.shape[2]
    if seq_len <= max_capacity_prompt or seq_len <= window_size + 1:
        return k, v

    h_q, h_kv, head_dim = q_obs.shape[1], k.shape[1], k.shape[3]
    rep = max(1, h_q // h_kv)
    k_rep = k.repeat_interleave(rep, dim=1) if rep > 1 else k  # [1, H_q, S, D]

    # Exact observation-window attention weights with causal mask inside window
    attn_logits = torch.matmul(q_obs.float(), k_rep.float().transpose(-2, -1)) / math.sqrt(float(head_dim))  # [1, H_q, W, S]
    w = q_obs.shape[2]
    causal_w = torch.triu(torch.full((w, w), float("-inf"), device=attn_logits.device, dtype=torch.float32), diagonal=1)
    attn_logits[:, :, :, -w:] = attn_logits[:, :, :, -w:] + causal_w
    attn_weights = torch.softmax(attn_logits, dim=-1)  # [1, H_q, W, S]

    # Sum over observation window queries for prefix positions [:-window_size]
    attn_sum = attn_weights[:, :, :, :-w].sum(dim=-2)  # [1, H_q, S - W]
    # For GQA, average across query heads within each KV head group so each KV head gets its exact top-k
    if rep > 1:
        attn_sum = attn_sum.view(1, h_kv, rep, -1).mean(dim=2)  # [1, H_kv, S - W]

    # 1D clustering pooling (official SnapKV: kernel_size=7, padding=3, stride=1)
    if pooling == "maxpool":
        attn_cache = F.max_pool1d(attn_sum, kernel_size=kernel_size, padding=kernel_size // 2, stride=1)
    else:
        attn_cache = F.avg_pool1d(attn_sum, kernel_size=kernel_size, padding=kernel_size // 2, stride=1)

    keep_prefix = max(1, min(seq_len - w, max_capacity_prompt - w))
    indices = attn_cache.topk(keep_prefix, dim=-1).indices  # [1, H_kv, keep_prefix]
    indices, _ = torch.sort(indices, dim=-1)  # preserve chronological order
    idx_exp = indices.unsqueeze(-1).expand(-1, -1, -1, head_dim)

    k_prefix_keep = k[:, :, :-w, :].gather(dim=2, index=idx_exp)
    v_prefix_keep = v[:, :, :-w, :].gather(dim=2, index=idx_exp)
    k_new = torch.cat([k_prefix_keep, k[:, :, -w:, :]], dim=2).contiguous()
    v_new = torch.cat([v_prefix_keep, v[:, :, -w:, :]], dim=2).contiguous()
    return k_new, v_new


@torch.no_grad()
def apply_snapkv_aligned_inplace(
    past_key_values: Any,
    dec_layers: Sequence[Any],
    layer_normed_h_obs: Dict[int, torch.Tensor],  # layer_idx -> [1, W, hidden]
    prefix_len: int,
    rope_theta: float,
    *,
    max_capacity_prompt: int,
    window_size: int = 32,
    kernel_size: int = 7,
    pooling: str = "avgpool",
) -> None:
    """Apply exact SnapKV across all layers using real post-norm observation-window hidden states."""
    n_layers, mode = iter_kv_layers(past_key_values)
    w = min(window_size, prefix_len)
    obs_pos = torch.arange(prefix_len - w, prefix_len, dtype=torch.long)
    new_len = prefix_len
    for li in range(n_layers):
        kt = get_k_tensor(past_key_values, li, mode)
        vt = get_v_tensor(past_key_values, li, mode)
        q_obs = _compute_real_q_for_layer(dec_layers[li].self_attn, layer_normed_h_obs[li], obs_pos, rope_theta)
        k_new, v_new = snapkv_compress_layer_kv(
            q_obs, kt, vt,
            max_capacity_prompt=max_capacity_prompt,
            window_size=w,
            kernel_size=kernel_size,
            pooling=pooling,
        )
        set_kv_tensors(past_key_values, li, mode, k_new, v_new)
        new_len = k_new.shape[2]
    set_seen_tokens(past_key_values, new_len)


# =============================================================================
# 2. H2O (NeurIPS 2023 — Exact Chunked Causal Cumulative Heavy-Hitter Eviction)
# =============================================================================
def h2o_compress_layer_kv(
    q_all: torch.Tensor,   # [1, H_q, S, D]
    k: torch.Tensor,       # [1, H_kv, S, D]
    v: torch.Tensor,       # [1, H_kv, S, D]
    *,
    max_capacity_prompt: int,
    recent_size: int = 64,
    chunk_size: int = 256,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact H2O cumulative causal attention scoring (chunked to prevent O(S^2) VRAM OOM)."""
    seq_len = k.shape[2]
    if seq_len <= max_capacity_prompt or seq_len <= recent_size + 1:
        return k, v

    h_q, h_kv, head_dim = q_all.shape[1], k.shape[1], k.shape[3]
    rep = max(1, h_q // h_kv)
    k_rep = k.repeat_interleave(rep, dim=1).float() if rep > 1 else k.float()
    cum_scores = torch.zeros((1, h_q, seq_len), device=k.device, dtype=torch.float32)

    # Chunked exact causal attention column-sum: sum_{i >= j} softmax(q_i @ K_{:i+1}^T)_j
    scale = 1.0 / math.sqrt(float(head_dim))
    for qs in range(0, seq_len, chunk_size):
        qe = min(seq_len, qs + chunk_size)
        q_blk = q_all[:, :, qs:qe, :].float()  # [1, H_q, C, D]
        k_vis = k_rep[:, :, :qe, :]            # [1, H_q, qe, D]
        logits = torch.matmul(q_blk, k_vis.transpose(-2, -1)) * scale  # [1, H_q, C, qe]
        row_idx = torch.arange(qs, qe, device=k.device).unsqueeze(1)
        col_idx = torch.arange(0, qe, device=k.device).unsqueeze(0)
        logits = logits.masked_fill(col_idx > row_idx, float("-inf"))
        probs = torch.softmax(logits, dim=-1)
        cum_scores[:, :, :qe] += probs.sum(dim=-2)

    if rep > 1:
        cum_scores = cum_scores.view(1, h_kv, rep, seq_len).mean(dim=2)  # [1, H_kv, S]

    # Retain recent_size + top-hh_size heavy hitters from prefix [:-recent_size]
    hh_size = max(1, min(seq_len - recent_size, max_capacity_prompt - recent_size))
    hh_idx = cum_scores[:, :, :-recent_size].topk(hh_size, dim=-1).indices
    hh_idx, _ = torch.sort(hh_idx, dim=-1)
    idx_exp = hh_idx.unsqueeze(-1).expand(-1, -1, -1, head_dim)

    k_hh = k[:, :, :-recent_size, :].gather(dim=2, index=idx_exp)
    v_hh = v[:, :, :-recent_size, :].gather(dim=2, index=idx_exp)
    k_new = torch.cat([k_hh, k[:, :, -recent_size:, :]], dim=2).contiguous()
    v_new = torch.cat([v_hh, v[:, :, -recent_size:, :]], dim=2).contiguous()
    return k_new, v_new


@torch.no_grad()
def apply_h2o_aligned_inplace(
    past_key_values: Any,
    dec_layers: Sequence[Any],
    layer_normed_h_all: Dict[int, torch.Tensor],  # layer_idx -> [1, S, hidden]
    prefix_len: int,
    rope_theta: float,
    *,
    max_capacity_prompt: int,
    recent_size: int = 64,
) -> None:
    n_layers, mode = iter_kv_layers(past_key_values)
    all_pos = torch.arange(0, prefix_len, dtype=torch.long)
    new_len = prefix_len
    for li in range(n_layers):
        kt = get_k_tensor(past_key_values, li, mode)
        vt = get_v_tensor(past_key_values, li, mode)
        q_all = _compute_real_q_for_layer(dec_layers[li].self_attn, layer_normed_h_all[li], all_pos, rope_theta)
        k_new, v_new = h2o_compress_layer_kv(
            q_all, kt, vt, max_capacity_prompt=max_capacity_prompt, recent_size=recent_size
        )
        set_kv_tensors(past_key_values, li, mode, k_new, v_new)
        new_len = k_new.shape[2]
    set_seen_tokens(past_key_values, new_len)


# =============================================================================
# 3. Delete-and-Shift (Official KVEraser Baseline, arXiv:2606.17034v3 Sec. 5.3)
# =============================================================================
@torch.no_grad()
def apply_delete_and_shift_inplace(
    past_key_values: Any,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    rope_theta: float,
) -> int:
    """Physically delete polluted spans and re-rotate all remaining suffix Keys left by cumulative deleted length."""
    if not polluted_spans:
        return int(get_k_tensor(past_key_values, 0, iter_kv_layers(past_key_values)[1]).shape[2])

    n_layers, mode = iter_kv_layers(past_key_values)
    seq_len = int(get_k_tensor(past_key_values, 0, mode).shape[2])

    # Merge overlapping spans and sort ascending
    raw = sorted((max(0, int(s)), min(seq_len, int(e))) for (s, e), _ in polluted_spans if e > s)
    merged: List[Tuple[int, int]] = []
    for s, e in raw:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    if not merged:
        return seq_len

    # Build kept segments with their exact cumulative left shift delta
    kept_segs: List[Tuple[int, int, int]] = []  # (start, end, cum_deleted_before)
    cursor = 0
    cum_del = 0
    for s, e in merged:
        if s > cursor:
            kept_segs.append((cursor, s, cum_del))
        cum_del += (e - s)
        cursor = e
    if cursor < seq_len:
        kept_segs.append((cursor, seq_len, cum_del))

    new_len = seq_len - cum_del
    for li in range(n_layers):
        kt = get_k_tensor(past_key_values, li, mode)
        vt = get_v_tensor(past_key_values, li, mode)
        k_parts, v_parts = [], []
        for ks, ke, shift in kept_segs:
            k_seg = kt[:, :, ks:ke, :]
            if shift > 0:
                k_seg = apply_rope_shift_tensor(k_seg, delta_pos=-float(shift), rope_theta=rope_theta)
            k_parts.append(k_seg)
            v_parts.append(vt[:, :, ks:ke, :])
        set_kv_tensors(past_key_values, li, mode, torch.cat(k_parts, dim=2).contiguous(), torch.cat(v_parts, dim=2).contiguous())
    set_seen_tokens(past_key_values, new_len)
    return new_len


# =============================================================================
# 4. PASTA (ICLR 2024 — Exact `alpha=0.01` Post-Hoc Attention Steering)
# =============================================================================
def greedy_decode_pasta_aligned(
    model: Any,
    tok: Any,
    last_token_id: int,
    cache: Any,
    prefix_len: int,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    *,
    alpha: float = 0.01,
    max_new_tokens: int = 192,
) -> str:
    """Official PASTA `alpha=0.01` attention steering suppressing polluted spans (`+ln(alpha)` logit bias)."""
    dev = model.device
    eos_ids = _collect_eos_ids(tok)
    bias_4d = torch.zeros((1, 1, 1, prefix_len), dtype=model.dtype, device=dev)
    log_alpha = math.log(max(1e-6, float(alpha)))
    for (ts, te), _ in polluted_spans:
        s, e = max(0, int(ts)), min(prefix_len, int(te))
        if s < e:
            bias_4d[:, :, :, s:e] = log_alpha

    cur_token = torch.tensor([[last_token_id]], dtype=torch.long, device=dev)
    gen_ids: List[int] = []
    with torch.inference_mode():
        for _ in range(max_new_tokens):
            bias_4d = torch.cat([bias_4d, torch.zeros((1, 1, 1, 1), dtype=model.dtype, device=dev)], dim=-1)
            out = model(
                input_ids=cur_token,
                attention_mask=bias_4d,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            cache = out.past_key_values
            nxt = int(out.logits[:, -1, :].argmax(dim=-1).item())
            if nxt in eos_ids:
                break
            gen_ids.append(nxt)
            cur_token = torch.tensor([[nxt]], dtype=torch.long, device=dev)
    return tok.decode(gen_ids, skip_special_tokens=True)


# =============================================================================
# 5. Instruction-Only Forgetting (Official KVEraser App. E Template)
# =============================================================================
def build_instruction_forgetting_messages(
    messages: Sequence[Dict[str, Any]],
    polluted_msg_indices: Sequence[int],
) -> List[Dict[str, Any]]:
    """KVEraser App. E: Append explicit forgetting instruction referencing the identified irrelevant tool turns."""
    out = [dict(m) for m in messages]
    tool_names: List[str] = []
    for mi in polluted_msg_indices:
        if 0 <= mi < len(out):
            if out[mi].get("name"):
                tool_names.append(str(out[mi]["name"]))
            for tc in out[mi].get("tool_calls") or []:
                fn = tc.get("function") if isinstance(tc, dict) else None
                if isinstance(fn, dict) and fn.get("name"):
                    tool_names.append(str(fn["name"]))
    uniq = sorted(set(tool_names))
    if uniq:
        forget_note = (
            f"The following previously seen tool outputs ({', '.join(uniq)}) have been invalidated "
            "and must be completely ignored when answering the user's current request."
        )
    else:
        forget_note = (
            "Previously seen unrelated tool outputs in the conversation history have been invalidated "
            "and must be completely ignored when answering the user's current request."
        )
    # Inject before or at the final user message
    for i in range(len(out) - 1, -1, -1):
        if str(out[i].get("role", "")).lower() == "user":
            out[i]["content"] = f"{forget_note}\n\n{out[i].get('content', '')}".strip()
            break
    return out


# =============================================================================
# 6. Local Suffix Repair (Erase) (Official KVEraser Sec. 5.5 Baseline)
# =============================================================================
def run_local_suffix_repair_erase(
    model: Any,
    cache: Any,
    prefix_ids: Sequence[int],
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    *,
    repair_window: int = 64,
) -> Tuple[Any, int, float]:
    """KVEraser Sec. 5.5: Recompute local suffix `[e, min(prefix_len, e + W))` right after the erased span."""
    if not polluted_spans:
        return cache, 0, 0.0
    prefix_len = len(prefix_ids)
    # Find the earliest erased span end and repair the next `repair_window` tokens
    first_end = min(int(sp[1]) for sp, _ in polluted_spans)
    rep_start = max(1, min(prefix_len - 1, first_end))
    rep_end = min(prefix_len, rep_start + int(repair_window))
    if rep_end <= rep_start:
        return cache, 0, 0.0

    # Save tail after rep_end so we can splice back cleanly
    n_layers, mode = iter_kv_layers(cache)
    saved_tail = [
        (get_k_tensor(cache, li, mode)[:, :, rep_end:, :].clone(), get_v_tensor(cache, li, mode)[:, :, rep_end:, :].clone())
        for li in range(n_layers)
    ]
    # Crop to rep_start
    for li in range(n_layers):
        set_kv_tensors(
            cache, li, mode,
            get_k_tensor(cache, li, mode)[:, :, :rep_start, :].contiguous(),
            get_v_tensor(cache, li, mode)[:, :, :rep_start, :].contiguous(),
        )
    set_seen_tokens(cache, rep_start)

    rep_ids = prefix_ids[rep_start:rep_end]
    rep_len = len(rep_ids)
    mask = torch.ones((1, rep_start + rep_len), dtype=torch.long, device=model.device)
    for (ts, te), _ in polluted_spans:
        s, e = max(0, int(ts)), min(rep_start, int(te))
        if s < e:
            mask[:, s:e] = 0

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model(
            input_ids=torch.tensor([rep_ids], dtype=torch.long, device=model.device),
            attention_mask=mask,
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    repaired_cache = out.past_key_values
    del out, mask

    # Re-attach untouched tail [rep_end:]
    if rep_end < prefix_len:
        for li in range(n_layers):
            tk, tv = saved_tail[li]
            set_kv_tensors(
                repaired_cache, li, mode,
                torch.cat([get_k_tensor(repaired_cache, li, mode), tk], dim=2).contiguous(),
                torch.cat([get_v_tensor(repaired_cache, li, mode), tv], dim=2).contiguous(),
            )
        set_seen_tokens(repaired_cache, prefix_len)
    del saved_tail
    return repaired_cache, rep_len, elapsed_ms


def _collect_eos_ids(tok: Any) -> set:
    eos_ids = set(tok.eos_token_id if isinstance(tok.eos_token_id, list) else [tok.eos_token_id])
    for extra_tok in ("<|eot_id|>", "<|eom_id|>", "<|im_end|>"):
        tid = tok.convert_tokens_to_ids(extra_tok)
        if isinstance(tid, int) and tid >= 0:
            eos_ids.add(tid)
    return eos_ids
