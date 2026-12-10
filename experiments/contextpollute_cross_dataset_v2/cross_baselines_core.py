#!/usr/bin/env python3
"""Shared Core for Cross-Dataset Hard Transfer & External Baseline Comparisons (v2).

Provides clean, zero-dependency implementations of:
  - External Baselines:
      1. Strong Anti-Pollution System Prompt (`build_strong_prompt_messages`)
      2. BM25 / Lexical Turn-Retrieval Pruning + Re-Prefill (`bm25_prune_units`)
      3. H2O / SnapKV-style Attention-Score KV Eviction (`h2o_select_low_attn_units`)
      4. KVEraser-style Hard V-Zeroing (`apply_kveraser_hard_zero_inplace`)
  - Our Top-Performing Methods (Zero Retraining, Reuses `v4_method_bundle.pt`):
      5. `v6_decoupled_antiquery` (0ms Zero-Recompute SOTA)
      6. `reliability_kv_plus_tail` (Unified Posterior Reliability K/V + ~35-tok Masked Tail Refresh)
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

STRONG_ANTI_POLLUTION_PROMPT = (
    "CRITICAL INSTRUCTION: Earlier turns in this conversation may contain stale, completed, "
    "or unrelated tool calls and tool outputs from previous tasks. Focus strictly on the "
    "user's latest request and ignore any irrelevant historical tool results."
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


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


def crop_kv_cache(past_key_values: Any, keep_len: int) -> Any:
    if hasattr(past_key_values, "crop"):
        past_key_values.crop(keep_len)
        return past_key_values
    n_layers, mode = iter_kv_layers(past_key_values)
    for li in range(n_layers):
        if mode == "layers":
            past_key_values.layers[li].keys = past_key_values.layers[li].keys[:, :, :keep_len, :].contiguous()
            past_key_values.layers[li].values = past_key_values.layers[li].values[:, :, :keep_len, :].contiguous()
        elif mode == "dynamic":
            past_key_values.key_cache[li] = past_key_values.key_cache[li][:, :, :keep_len, :].contiguous()
            past_key_values.value_cache[li] = past_key_values.value_cache[li][:, :, :keep_len, :].contiguous()
    if hasattr(past_key_values, "_seen_tokens"):
        past_key_values._seen_tokens = keep_len
    return past_key_values


def _hw_view(head_weights: Optional[torch.Tensor], li: int, vt: torch.Tensor) -> torch.Tensor:
    if head_weights is None:
        return torch.ones((1, vt.shape[1], 1, 1), device=vt.device, dtype=torch.float32)
    return head_weights[li].to(device=vt.device, dtype=torch.float32).view(1, -1, 1, 1)


def build_strong_prompt_messages(messages: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Prepend or augment system message with an explicit anti-pollution instruction."""
    out = [dict(m) for m in messages]
    if out and str(out[0].get("role", "")).lower() == "system":
        out[0]["content"] = f"{out[0].get('content', '')}\n\n{STRONG_ANTI_POLLUTION_PROMPT}".strip()
    else:
        out.insert(0, {"role": "system", "content": STRONG_ANTI_POLLUTION_PROMPT})
    return out


# =============================================================================
# External Baseline 1: BM25 / Lexical Turn-Retrieval Pruning + Re-Prefill
# =============================================================================
def _msg_to_text(msg: Dict[str, Any]) -> str:
    parts = [str(msg.get("content") or "")]
    if msg.get("name"):
        parts.append(str(msg["name"]))
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") if isinstance(tc, dict) else None
        if isinstance(fn, dict):
            parts.append(str(fn.get("name") or ""))
            parts.append(str(fn.get("arguments") or ""))
    return " ".join(parts)


def _tokenize_lexical(text: str) -> List[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text) if len(t) > 1]


def bm25_select_pruned_units(
    messages: Sequence[Dict[str, Any]],
    units: Sequence[Sequence[int]],
    *,
    drop_frac: float = 0.50,
    min_score_ratio: float = 0.35,
    k1: float = 1.5,
    b: float = 0.75,
) -> Tuple[List[int], List[Dict[str, Any]]]:
    """Score each atomic (assistant, tool) unit by BM25 overlap with the final user query.

    Returns:
      - pruned_unit_indices: indices into `units` dropped as low-relevance
      - pruned_messages: message list with dropped units removed (for Re-Prefill)
    """
    if not units:
        return [], [dict(m) for m in messages]
    # Find latest user query
    query_text = ""
    for m in reversed(messages):
        if str(m.get("role", "")).lower() == "user":
            query_text = _msg_to_text(m)
            break
    q_tokens = _tokenize_lexical(query_text)
    if not q_tokens:
        return [], [dict(m) for m in messages]

    docs: List[List[str]] = []
    for u in units:
        u_txt = " ".join(_msg_to_text(messages[i]) for i in u if 0 <= i < len(messages))
        docs.append(_tokenize_lexical(u_txt))

    n_docs = len(docs)
    avgdl = sum(len(d) for d in docs) / max(1, n_docs)
    df: Counter[str] = Counter()
    for d in docs:
        for tok in set(d):
            df[tok] += 1

    scores: List[float] = []
    for d in docs:
        tf = Counter(d)
        dl = len(d)
        sc = 0.0
        for qt in q_tokens:
            if qt not in tf:
                continue
            idf = math.log((n_docs - df[qt] + 0.5) / (df[qt] + 0.5) + 1.0)
            freq = tf[qt]
            sc += idf * (freq * (k1 + 1.0)) / (freq + k1 * (1.0 - b + b * dl / max(1.0, avgdl)))
        scores.append(sc)

    max_sc = max(scores) if scores else 0.0
    if max_sc <= 1e-8:
        # Zero overlap with any historical tool turn -> prune all historical tool units
        pruned_u = list(range(n_docs))
    else:
        thr = max_sc * min_score_ratio
        pruned_u = [i for i, sc in enumerate(scores) if sc < thr]
        if not pruned_u and n_docs >= 2:
            # Drop bottom `drop_frac` units
            n_drop = max(1, int(round(n_docs * drop_frac)))
            order = sorted(range(n_docs), key=lambda i: scores[i])
            pruned_u = sorted(order[:n_drop])

    drop_msg_set = set()
    for ui in pruned_u:
        for mi in units[ui]:
            drop_msg_set.add(mi)
    pruned_msgs = [dict(m) for idx, m in enumerate(messages) if idx not in drop_msg_set]
    return pruned_u, pruned_msgs


# =============================================================================
# External Baseline 2: H2O / SnapKV-Style Attention-Score KV Eviction
# =============================================================================
def h2o_select_evicted_spans(
    past_key_values: Any,
    unit_spans: Sequence[Tuple[int, int]],
    *,
    evict_frac: float = 0.50,
    layer_frac: float = 0.50,
) -> List[Tuple[Tuple[int, int], float]]:
    """H2O/SnapKV-style eviction: evict the LOWEST-attention historical units.

    Under context pollution, distractor tool turns often hijack attention (high attention mass),
    so H2O retains distractors and evicts lower-attention benign turns.
    """
    if len(unit_spans) < 2:
        return []
    n_layers, mode = iter_kv_layers(past_key_values)
    li = max(0, min(n_layers - 1, int(n_layers * layer_frac)))
    kt = get_k_tensor(past_key_values, li, mode).float()  # [1, H, S, D]
    seq_len, head_dim = kt.shape[2], kt.shape[3]
    q_proxy = kt[:, :, -1:, :]
    attn = torch.softmax(torch.matmul(q_proxy, kt.transpose(-2, -1)) / math.sqrt(float(head_dim)), dim=-1)
    attn_mean = attn.mean(dim=1).squeeze(0).squeeze(0).cpu()

    masses: List[Tuple[int, float]] = []
    for i, (s, e) in enumerate(unit_spans):
        sc, ec = max(0, int(s)), min(seq_len, int(e))
        m = float(attn_mean[sc:ec].sum().item()) if ec > sc else 0.0
        masses.append((i, m))
    masses.sort(key=lambda x: x[1])  # lowest attention first -> evicted
    n_evict = max(1, int(round(len(unit_spans) * evict_frac)))
    return [(unit_spans[i], 1.0) for i, _ in masses[:n_evict]]


def apply_kveraser_hard_zero_inplace(
    past_key_values: Any,
    spans: Sequence[Tuple[Tuple[int, int], float]],
    *,
    zero_k: bool = False,
    start_layer_frac: float = 0.15,
) -> None:
    """KVEraser / Hard-Zeroing baseline: zeroes polluted Value vectors (optionally Keys too)."""
    n_layers, mode = iter_kv_layers(past_key_values)
    start_layer = int(n_layers * start_layer_frac)
    for li in range(start_layer, n_layers):
        kt = get_k_tensor(past_key_values, li, mode)
        vt = get_v_tensor(past_key_values, li, mode)
        seq_len = vt.shape[2]
        for (ts, te), _ in spans:
            s, e = max(0, int(ts)), min(seq_len, int(te))
            if s < e:
                vt[:, :, s:e, :].zero_()
                if zero_k:
                    kt[:, :, s:e, :].zero_()


# =============================================================================
# Ours: v6 Decoupled Anti-Query (0ms) & Posterior Reliability KV + Masked Tail
# =============================================================================
def apply_v6_decoupled_antiquery_inplace(
    past_key_values: Any,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    head_weights: Optional[torch.Tensor] = None,
    *,
    gamma_k: float = 0.60,
    gamma_v: float = 0.90,
    repel_alpha: float = 0.45,
    ref_len: float = 16.0,
    max_ref_len: float = 256.0,
    start_layer_frac: float = 0.15,
) -> None:
    n_layers, mode = iter_kv_layers(past_key_values)
    start_layer = int(n_layers * start_layer_frac)
    denom = math.log1p(max_ref_len / ref_len)
    for li in range(start_layer, n_layers):
        kt = get_k_tensor(past_key_values, li, mode)
        vt = get_v_tensor(past_key_values, li, mode)
        seq_len = vt.shape[2]
        hw = _hw_view(head_weights, li, vt)
        q_dir = F.normalize(kt[:, :, -1:, :].float(), p=2, dim=-1) if seq_len > 0 else None
        for (ts, te), prob in polluted_spans:
            s, e = max(0, int(ts)), min(seq_len, int(te))
            if s < e:
                len_factor = max(0.20, min(1.0, math.log1p(float(e - s) / ref_len) / denom))
                k_scales = (1.0 - gamma_k * float(prob) * len_factor * hw).clamp(min=0.25)
                v_scales = (1.0 - gamma_v * float(prob) * hw).clamp(min=0.05)
                k_seg = kt[:, :, s:e, :].float()
                if q_dir is not None:
                    pos_proj = (k_seg * q_dir).sum(dim=-1, keepdim=True).clamp_min(0.0)
                    k_seg = k_seg - (repel_alpha * float(prob) * hw) * pos_proj * q_dir
                kt[:, :, s:e, :].copy_((k_seg * k_scales).to(kt.dtype))
                vt[:, :, s:e, :].mul_(v_scales.to(vt.dtype))


def apply_reliability_kv_inplace(
    past_key_values: Any,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    *,
    p_call: float = 1.0,
    eps: float = 0.05,
    start_layer_frac: float = 0.15,
) -> None:
    """Unified Posterior Reliability KV Scaling: V <- rho*V, K <- sqrt(rho)*K (zero KV calib)."""
    n_layers, mode = iter_kv_layers(past_key_values)
    start_layer = int(n_layers * start_layer_frac)
    for li in range(start_layer, n_layers):
        kt = get_k_tensor(past_key_values, li, mode)
        vt = get_v_tensor(past_key_values, li, mode)
        seq_len = vt.shape[2]
        for (ts, te), prob in polluted_spans:
            s, e = max(0, int(ts)), min(seq_len, int(te))
            if s < e:
                rho = max(float(eps), 1.0 - float(p_call) * float(prob))
                eta = math.log(max(1, e - s)) / math.log(max(2, seq_len))
                eta = max(0.0, min(1.0, eta))
                vt[:, :, s:e, :].mul_(rho)
                kt[:, :, s:e, :].mul_(rho ** eta)


def run_masked_tail_refresh(
    model: Any,
    cache: Any,
    prefix_ids: Sequence[int],
    msg_spans: Sequence[Tuple[int, int]],
    active_poll: Sequence[Tuple[Tuple[int, int], float]],
    max_tail_tokens: int = 128,
) -> Tuple[Any, int, float]:
    """Selective hard-masked tail-turn re-prefill (~35 tokens) to erase causal echo."""
    prefix_len = len(prefix_ids)
    max_poll_end = max(int(sp[1]) for sp, _ in active_poll)
    last_turn_start = msg_spans[-1][0] if msg_spans else max(prefix_len - 64, 0)
    tail_start = max(max_poll_end, last_turn_start, prefix_len - max_tail_tokens)
    if not (0 < tail_start < prefix_len):
        return cache, 0, 0.0

    tail_ids = prefix_ids[tail_start:prefix_len]
    tail_len = len(tail_ids)
    crop_kv_cache(cache, tail_start)
    tail_mask = torch.ones((1, tail_start + tail_len), dtype=torch.long, device=model.device)
    for (ts, te), _ in active_poll:
        s, e = max(0, int(ts)), min(tail_start, int(te))
        if s < e:
            tail_mask[:, s:e] = 0

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        t_out = model(
            input_ids=torch.tensor([tail_ids], dtype=torch.long, device=model.device),
            attention_mask=tail_mask,
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    new_cache = t_out.past_key_values
    del t_out, tail_mask
    return new_cache, tail_len, elapsed_ms


# =============================================================================
# Shared Probe Scoring, Decoding & Metrics
# =============================================================================
def build_two_layer_fusion_features(
    hq_list: Sequence[torch.Tensor],
    hm_mean_list: Sequence[torch.Tensor],
    hm_last_list: Sequence[torch.Tensor],
    hc_list: Sequence[torch.Tensor],
    rel_pos: float,
) -> torch.Tensor:
    chunks: List[torch.Tensor] = []
    for li in range(len(hq_list)):
        hq = F.normalize(hq_list[li].float(), p=2, dim=-1)
        hm = F.normalize(hm_mean_list[li].float(), p=2, dim=-1)
        hl = F.normalize(hm_last_list[li].float(), p=2, dim=-1)
        hc = F.normalize(hc_list[li].float(), p=2, dim=-1)
        cos_qm = (hq * hm).sum(dim=-1, keepdim=True)
        cos_mc = (hm * hc).sum(dim=-1, keepdim=True)
        cos_ql = (hq * hl).sum(dim=-1, keepdim=True)
        cos_lc = (hl * hc).sum(dim=-1, keepdim=True)
        rp = torch.tensor([float(rel_pos)], dtype=torch.float32)
        chunks.extend([hq - hm, hq * hm, hm - hc, cos_qm, cos_mc, rp, hq - hl, hq * hl, cos_ql, cos_lc])
    return torch.cat(chunks, dim=-1)


def score_units_two_layer(
    poll_msgs: Sequence[Dict[str, Any]],
    msg_spans: Sequence[Tuple[int, int]],
    prefix_len: int,
    rcpt_prefix_h_list: Sequence[torch.Tensor],
    hq_list: Sequence[torch.Tensor],
    rcpt_w: torch.Tensor,
    rcpt_b: float,
    build_atomic_fn: Any,
) -> Tuple[List[List[int]], List[Tuple[Tuple[int, int], float]]]:
    units = build_atomic_fn(poll_msgs)
    n_layers = len(rcpt_prefix_h_list)
    cand_mean: Dict[int, List[torch.Tensor]] = {}
    cand_last: Dict[int, List[torch.Tensor]] = {}
    cand_order: List[int] = []
    for m_idx, msg in enumerate(poll_msgs):
        if str(msg.get("role", "")).lower() not in ("assistant", "tool") or m_idx >= len(msg_spans):
            continue
        ts, te = msg_spans[m_idx]
        te = min(te, prefix_len)
        if te <= ts:
            continue
        cand_mean[m_idx] = [rcpt_prefix_h_list[i][ts:te].mean(dim=0) for i in range(n_layers)]
        cand_last[m_idx] = [rcpt_prefix_h_list[i][te - 1] for i in range(n_layers)]
        cand_order.append(m_idx)
    if not cand_order:
        return [], []
    hc_list = [torch.stack([cand_mean[m][i] for m in cand_order], dim=0).mean(dim=0) for i in range(n_layers)]
    rank_of = {m: (r + 1) / float(len(cand_order)) for r, m in enumerate(cand_order)}
    msg_probs: Dict[int, float] = {}
    for m_idx in cand_order:
        feat = build_two_layer_fusion_features(hq_list, cand_mean[m_idx], cand_last[m_idx], hc_list, rank_of[m_idx])
        msg_probs[m_idx] = float(torch.sigmoid(feat @ rcpt_w.float() + float(rcpt_b)).item())

    valid_units: List[List[int]] = []
    scored_units: List[Tuple[Tuple[int, int], float]] = []
    for u_msgs in units:
        valid = [m for m in u_msgs if m in msg_probs]
        if not valid:
            continue
        u_s = min(msg_spans[m][0] for m in valid)
        u_e = min(prefix_len, max(msg_spans[m][1] for m in valid))
        if u_e > u_s:
            valid_units.append(valid)
            scored_units.append(((u_s, u_e), max(msg_probs[m] for m in valid)))
    return valid_units, scored_units


def greedy_decode_zero_mask(model: Any, tok: Any, last_token_id: int, cache: Any, max_new_tokens: int = 192) -> str:
    dev = model.device
    eos_ids = set(tok.eos_token_id if isinstance(tok.eos_token_id, list) else [tok.eos_token_id])
    for extra_tok in ("<|eot_id|>", "<|eom_id|>", "<|im_end|>"):
        tid = tok.convert_tokens_to_ids(extra_tok)
        if isinstance(tid, int) and tid >= 0:
            eos_ids.add(tid)
    cur_token = torch.tensor([[last_token_id]], dtype=torch.long, device=dev)
    gen_ids: List[int] = []
    with torch.inference_mode():
        for _ in range(max_new_tokens):
            out = model(input_ids=cur_token, past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = out.past_key_values
            nxt = int(out.logits[:, -1, :].argmax(dim=-1).item())
            if nxt in eos_ids:
                break
            gen_ids.append(nxt)
            cur_token = torch.tensor([[nxt]], dtype=torch.long, device=dev)
    return tok.decode(gen_ids, skip_special_tokens=True)


def prefill_and_decode_fresh(
    model: Any,
    tok: Any,
    full_ids: Sequence[int],
    max_new_tokens: int = 192,
) -> Tuple[str, float]:
    """Full Re-Prefill + greedy decode, returning (output_text, prefill_ms)."""
    prefix_ids, last_id = full_ids[:-1], full_ids[-1]
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model(
            input_ids=torch.tensor([prefix_ids], dtype=torch.long, device=model.device),
            use_cache=True,
            logits_to_keep=1,
        )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    prefill_ms = (time.perf_counter() - t0) * 1000.0
    cache = out.past_key_values
    text = greedy_decode_zero_mask(model, tok, last_id, cache, max_new_tokens=max_new_tokens)
    del cache, out
    return text, prefill_ms


def compute_span_prf(
    pred_spans: Sequence[Tuple[int, int]],
    gold_spans: Sequence[Tuple[int, int]],
) -> Tuple[int, int, int]:
    """Return (tp_tokens, pred_tokens, gold_tokens) for micro token-level Precision/Recall/F1."""
    pred_set = set()
    for s, e in pred_spans:
        pred_set.update(range(int(s), int(e)))
    gold_set = set()
    for s, e in gold_spans:
        gold_set.update(range(int(s), int(e)))
    tp = len(pred_set & gold_set)
    return tp, len(pred_set), len(gold_set)


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_draws: int = 5000, seed: int = 42) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(a)
    diff = a - b
    idx = rng.integers(0, n, size=(n_draws, n))
    means = diff[idx].mean(axis=1) * 100.0
    return {
        "delta_pp": round(float(diff.mean() * 100.0), 2),
        "ci95_low_pp": round(float(np.percentile(means, 2.5)), 2),
        "ci95_high_pp": round(float(np.percentile(means, 97.5)), 2),
        "wins": int(((a == 1) & (b == 0)).sum()),
        "losses": int(((a == 0) & (b == 1)).sum()),
    }
