#!/usr/bin/env python3
"""Shared mechanistic, information-theoretic, and schema primitives for v18 (Routes 4-13).

Extends `v17_common.py` with:
  - R5: Exact analytical first-order RoPE Phase-Gradient Attribution d(attn_logit)/d(Delta) at Delta=0
  - R7: Mid-layer vs Final-layer Logit-Lens tool-token drift capture (single forward pass)
  - R8/R12: Explicit Tool Schema & Stateful Resource Dependency Guard
  - R9: User-query conditional NLL / Surprisal drop estimation
  - R10: KL divergence & Top-1 stability under small-step virtual aging probe (Delta=-512)
  - R11: Head-level attention extraction & head-selective in-place RoPE rotation
  - R13: Static Query-to-Tool docstring/schema lexical-vector alignment ranker
"""
from __future__ import annotations

import json
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from v17_common import (
    apply_rope_shift_inplace,
    entity_jaccard_and_recall,
    extract_all_tool_names,
    get_inv_freq,
    get_k_tensor,
    get_v_tensor,
    iter_kv_layers,
    repeat_kv_heads,
    rotate_half,
)

_WORD_RE = re.compile(r"[a-zA-Z0-9_]{3,}")
_STATEFUL_PREFIXES = ("file", "dir", "cd", "ls", "mv", "cp", "rm", "mkdir", "login", "auth", "session", "cart", "order", "ticket", "flight", "book", "account", "wifi", "bluetooth")


# ---------------------------------------------------------------------------
# R5: Exact Analytical First-Order RoPE Phase-Gradient Attribution
# ---------------------------------------------------------------------------
def rope_derivative_at_zero(k: torch.Tensor, rope_theta: float = 1000000.0) -> torch.Tensor:
    """Exact analytical derivative d/d(Delta) [R(Delta) k] evaluated at Delta = 0.

    Since R(Delta) k = k * cos(Delta * w) + rotate_half(k) * sin(Delta * w),
    at Delta = 0:
      d/d(Delta) [R(Delta) k] |_{0} = rotate_half(k) * w_full
    where w_full = concat([inv_freq, inv_freq]).
    """
    head_dim = k.shape[-1]
    inv_freq = get_inv_freq(head_dim, rope_theta).to(device=k.device, dtype=torch.float32)
    w_full = torch.cat([inv_freq, inv_freq], dim=-1).view(1, 1, 1, head_dim)
    return rotate_half(k.float()) * w_full


@torch.no_grad()
def compute_phase_gradient_attribution(
    q_by_layer: Dict[int, torch.Tensor],
    past_key_values: Any,
    unit_spans: Sequence[Tuple[int, int]],
    *,
    rope_theta: float = 1000000.0,
    query_pos: Optional[int] = None,
    layer_lo_frac: float = 0.25,
    layer_hi_frac: float = 0.85,
) -> Dict[str, List[float]]:
    """Compute exact first-order sensitivity of each unit's value-weighted attention to negative RoPE aging.

    For a rotation on the unit alone, d mass / d delta includes the
    softmax normalizer. Positive values imply a local reduction for delta < 0.
    Use the mean absolute per-head derivative for selection.
    """
    n_units = len(unit_spans)
    if n_units == 0:
        return {"phase_sens": [], "abs_phase_sens": [], "v_mass": []}

    n_layers, mode = iter_kv_layers(past_key_values)
    l_lo = int(n_layers * layer_lo_frac)
    l_hi = max(l_lo + 1, int(n_layers * layer_hi_frac))

    sens_acc = np.zeros(n_units, dtype=np.float64)
    abs_acc = np.zeros(n_units, dtype=np.float64)
    vm_acc = np.zeros(n_units, dtype=np.float64)
    n_used = 0

    for li in range(l_lo, min(l_hi, n_layers)):
        if li not in q_by_layer:
            continue
        qf = q_by_layer[li]  # [1, n_q, 1, D]
        kf = get_k_tensor(past_key_values, li, mode).float()
        vf = get_v_tensor(past_key_values, li, mode).float()
        dev = kf.device
        qf = qf.to(device=dev, dtype=torch.float32)

        T = kf.shape[2]
        D = kf.shape[-1]
        q_pos = float(T if query_pos is None else query_pos)
        inv_freq = get_inv_freq(D, rope_theta).to(device=dev)
        angles = q_pos * inv_freq
        emb = torch.cat([angles, angles], dim=-1).view(1, 1, 1, D)
        qf_rot = qf * torch.cos(emb) + rotate_half(qf) * torch.sin(emb)

        n_q = qf_rot.shape[1]
        n_kv = kf.shape[1]
        if n_q % n_kv:
            raise ValueError("Invalid Q/KV grouping")
        qg = qf_rot.reshape(1, n_kv, n_q // n_kv, D)
        scale = 1.0 / math.sqrt(float(D))
        scores = torch.matmul(qg, kf.transpose(-2, -1)).reshape(n_q,T) * scale
        attn = torch.softmax(scores, dim=-1)
        v_norm = vf[0].norm(dim=-1).repeat_interleave(n_q // n_kv, dim=0)
        # d (q^T R(delta) k) / d delta = (-J q * frequency)^T k.
        dq = -rope_derivative_at_zero(qg, rope_theta=rope_theta)
        dscore = torch.matmul(dq, kf.transpose(-2,-1)).reshape(n_q,T) * scale
        vm = attn * v_norm

        for ui, (s, e) in enumerate(unit_spans):
            s_c, e_c = max(0, int(s)), min(T, int(e))
            if s_c >= e_c:
                continue
            sl = slice(s_c, e_c)
            mass = vm[:,sl].sum(-1)
            local = (vm[:,sl] * dscore[:,sl]).sum(-1)
            norm_grad = (attn[:,sl] * dscore[:,sl]).sum(-1)
            gradient = local - mass * norm_grad
            sens_acc[ui] += gradient.mean().item()
            abs_acc[ui] += gradient.abs().mean().item()
            vm_acc[ui] += mass.mean().item()
        n_used += 1

    if not n_used:
        raise ValueError("No query layers for R5")
    denom = n_used
    return {
        "phase_sens": (sens_acc / denom).tolist(),
        "abs_phase_sens": (abs_acc / denom).tolist(),
        "v_mass": (vm_acc / denom).tolist(),
    }


# ---------------------------------------------------------------------------
# R7: Logit-Lens Mid-Layer vs Final-Layer Drift Detection
# ---------------------------------------------------------------------------
@torch.no_grad()
def compute_logit_lens_drift(
    model: Any,
    hidden_states: Sequence[torch.Tensor],
    *,
    mid_layer_frac: float = 0.55,
    top_k: int = 5,
) -> Dict[str, Any]:
    """Project mid-layer and final-layer last-token hidden states through norm + lm_head.

    Detects whether final-layer Top-1 token drifted away from mid-layer intent.
    """
    n_h = len(hidden_states)
    mid_idx = max(1, min(n_h - 2, int((n_h-1) * mid_layer_frac)))
    h_mid = hidden_states[mid_idx][:, -1, :]
    h_fin = hidden_states[-1][:, -1, :]

    norm = getattr(getattr(model, "model", model), "norm", None)
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None:
        return {"mid_top1": -1, "fin_top1": -1, "drifted": False, "js_div": 0.0}

    if norm is not None:
        h_mid_n = norm(h_mid)
        h_fin_n = h_fin  # Qwen3 returns the normalized final hidden state
    else:
        h_mid_n, h_fin_n = h_mid, h_fin

    l_mid = lm_head(h_mid_n).float().squeeze(0)
    l_fin = lm_head(h_fin_n).float().squeeze(0)
    p_mid = torch.softmax(l_mid, dim=-1)
    p_fin = torch.softmax(l_fin, dim=-1)
    m_prob = 0.5 * (p_mid + p_fin).clamp_min(1e-9)
    js_div = 0.5 * (
        (p_mid * (p_mid.clamp_min(1e-9).log() - m_prob.log())).sum()
        + (p_fin * (p_fin.clamp_min(1e-9).log() - m_prob.log())).sum()
    )

    mid_top = torch.topk(l_mid, k=min(top_k, l_mid.numel())).indices.tolist()
    fin_top = torch.topk(l_fin, k=min(top_k, l_fin.numel())).indices.tolist()
    return {
        "mid_layer_idx": mid_idx,
        "mid_top1": int(mid_top[0]),
        "fin_top1": int(fin_top[0]),
        "mid_top_ids": [int(x) for x in mid_top],
        "fin_top_ids": [int(x) for x in fin_top],
        "drifted": bool(mid_top[0] != fin_top[0]),
        "js_div": float(js_div.item()),
    }


# ---------------------------------------------------------------------------
# R8 & R12: Explicit Tool Schema & Stateful Resource Dependency Guard
# ---------------------------------------------------------------------------
def _extract_json_keys(text: str) -> Set[str]:
    return set(re.findall(r'"([a-zA-Z_][a-zA-Z0-9_]{2,})"\s*:', text or ""))


def _tool_param_keys(tools: Optional[Sequence[Dict[str, Any]]]) -> Dict[str, Set[str]]:
    out: Dict[str, Set[str]] = {}
    for t in tools or []:
        fn = t.get("function", t)
        name = fn.get("name")
        if not name:
            continue
        props = fn.get("parameters", {}).get("properties", {})
        out[str(name)] = set(str(k).lower() for k in props.keys())
    return out


def compute_schema_dependency_protection(
    user_text: str,
    unit_texts: Sequence[str],
    tools: Optional[Sequence[Dict[str, Any]]] = None,
    candidate_tool: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Evaluate per-unit structural protection using:
      1. Entity recall against current user query
      2. Tool output-key <-> candidate-tool input-parameter-key overlap
      3. Shared stateful domain prefix (e.g., filesystem/auth/order state chain)
    """
    param_map = _tool_param_keys(tools)
    cand_params = set(param_map.get(candidate_tool or "", set()))
    if not cand_params and tools:
        # Union of top-aligned tools' parameter keys if candidate_tool is unknown
        top_t = rank_tools_by_query_alignment(user_text, tools)[:2]
        for tn, _ in top_t:
            cand_params |= param_map.get(tn, set())

    user_low = (user_text or "").lower()
    results: List[Dict[str, Any]] = []
    for utxt in unit_texts:
        _, ent_rec = entity_jaccard_and_recall(user_text, utxt)
        # Tool-call arguments alone do not establish an output dependency.
        responses = re.findall(r"<tool_response>(.*?)</tool_response>", utxt, flags=re.S)
        returned = " ".join(responses) if responses else re.sub(r"<tool_call>.*?</tool_call>", "", utxt, flags=re.S)
        out_keys = {k.lower() for k in _extract_json_keys(returned)} - {"name", "arguments", "parameters", "status", "result"}
        schema_overlap = len(out_keys & cand_params)
        hist_tools = extract_all_tool_names(utxt)
        def domains(text):
            tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
            return tokens.intersection(_STATEFUL_PREFIXES)
        active_domains = domains(candidate_tool or user_low)
        stateful_hit = any(domains(ht) & active_domains for ht in hist_tools)
        protected = bool(ent_rec >= 0.40 or schema_overlap >= 1 or stateful_hit)
        results.append(
            {
                "entity_recall": float(ent_rec),
                "schema_key_overlap": int(schema_overlap),
                "stateful_domain_hit": bool(stateful_hit),
                "protected": protected,
            }
        )
    return results


# ---------------------------------------------------------------------------
# R9: Information-Theoretic Surprisal Drop (User NLL under History vs Zero-Hist)
# ---------------------------------------------------------------------------
@torch.no_grad()
def compute_sequence_tail_nll(logits: torch.Tensor, input_ids: torch.Tensor, tail_len: int) -> float:
    """Mean NLL of the last `tail_len` tokens from a single prefill forward pass."""
    T = input_ids.shape[1]
    k = max(1, min(int(tail_len), T - 1))
    shift_logits = logits[:, T - k - 1 : T - 1, :].float()
    shift_labels = input_ids[:, T - k : T]
    loss = F.cross_entropy(shift_logits.reshape(-1, shift_logits.shape[-1]), shift_labels.reshape(-1))
    return float(loss.item())


def compute_surprisal_hijack_scores(
    v_weighted_mass: Sequence[float],
    surprisal_drops: Sequence[float],
    *,
    gamma: float = 1.0,
) -> List[float]:
    """Combine attention hijack mass with inverse information gain on the user query.

    High `v_weighted_mass` AND low/negative `surprisal_drop` (history didn't help predict u_t) -> high score.
    """
    scores: List[float] = []
    for vm, drop in zip(v_weighted_mass, surprisal_drops):
        info_prot = 1.0 / (1.0 + math.exp(-float(gamma) * float(drop)))  # >0.5 if drop > 0
        # If drop <= 0 (no info gain), penalty_factor ~ 0.5..1.0; if drop >> 0, shrinks toward 0
        scores.append(float(vm) * (1.0 - info_prot))
    return scores


# ---------------------------------------------------------------------------
# R10: KL Divergence for Small-Step Recency Fragility Probe
# ---------------------------------------------------------------------------
def symmetric_kl_from_logits(logits_a: torch.Tensor, logits_b: torch.Tensor) -> float:
    pa = torch.softmax(logits_a.float(), dim=-1).clamp_min(1e-9)
    pb = torch.softmax(logits_b.float(), dim=-1).clamp_min(1e-9)
    kl_ab = (pa * (pa.log() - pb.log())).sum()
    kl_ba = (pb * (pb.log() - pa.log())).sum()
    return float((0.5 * (kl_ab + kl_ba)).item())


# ---------------------------------------------------------------------------
# R11: Head-Level Attention Extraction & Head-Selective RoPE Rotation
# ---------------------------------------------------------------------------
@torch.no_grad()
def compute_head_unit_attention(
    q_by_layer: Dict[int, torch.Tensor],
    past_key_values: Any,
    unit_spans: Sequence[Tuple[int, int]],
    *,
    rope_theta: float = 1000000.0,
    query_pos: Optional[int] = None,
) -> torch.Tensor:
    """Return tensor [n_layers, n_q_heads, n_units] of per-head attention mass on each unit."""
    n_layers, mode = iter_kv_layers(past_key_values)
    n_units = len(unit_spans)
    any_q = next(iter(q_by_layer.values()))
    n_q = any_q.shape[1]
    out = torch.zeros((n_layers, n_q, n_units), dtype=torch.float32)
    if n_units == 0:
        return out

    for li in range(n_layers):
        if li not in q_by_layer:
            continue
        kf = get_k_tensor(past_key_values, li, mode).float()
        dev = kf.device
        qf = q_by_layer[li].to(device=dev, dtype=torch.float32)
        T, D = kf.shape[2], kf.shape[-1]
        q_pos = float(T if query_pos is None else query_pos)
        inv_freq = get_inv_freq(D, rope_theta).to(device=dev)
        angles = q_pos * inv_freq
        emb = torch.cat([angles, angles], dim=-1).view(1, 1, 1, D)
        qf_rot = qf * torch.cos(emb) + rotate_half(qf) * torch.sin(emb)
        qg = qf_rot.reshape(1, kf.shape[1], n_q // kf.shape[1], D)
        scores = torch.matmul(qg, kf.transpose(-2, -1)) / math.sqrt(float(D))
        attn = torch.softmax(scores.reshape(n_q, T), dim=-1)  # [n_q, T]
        for ui, (s, e) in enumerate(unit_spans):
            s_c, e_c = max(0, int(s)), min(T, int(e))
            if s_c < e_c:
                out[li, :, ui] = attn[:, s_c:e_c].sum(dim=-1).cpu()
    return out


@torch.no_grad()
def apply_head_selective_rope_shift_inplace(
    past_key_values: Any,
    spans: Sequence[Tuple[Tuple[int, int], float]],
    kv_heads_by_layer: Dict[int, Sequence[int]],
    *,
    delta_pos: float = -4096.0,
    rope_theta: float = 1000000.0,
) -> None:
    """In-place RoPE rotation applied ONLY to selected `(layer, kv_head)` coordinates."""
    if not spans or not kv_heads_by_layer:
        return
    n_layers, mode = iter_kv_layers(past_key_values)
    sample_l = next(iter(kv_heads_by_layer.keys()))
    head_dim = get_k_tensor(past_key_values, min(sample_l, n_layers - 1), mode).shape[-1]
    freqs_cpu = get_inv_freq(head_dim, rope_theta)

    for li, head_list in kv_heads_by_layer.items():
        if li < 0 or li >= n_layers or not head_list:
            continue
        kt = get_k_tensor(past_key_values, li, mode)
        seq_len = kt.shape[2]
        h_idx = torch.tensor(sorted(set(int(h) for h in head_list)), dtype=torch.long, device=kt.device)
        freqs_dev = freqs_cpu.to(device=kt.device)
        for (ts, te), prob in spans:
            s, e = max(0, int(ts)), min(seq_len, int(te))
            if s >= e:
                continue
            shift = float(delta_pos) * float(prob)
            if abs(shift) < 1e-6:
                continue
            angles = shift * freqs_dev
            emb = torch.cat([angles, angles], dim=-1).view(1, 1, 1, head_dim)
            cos_v, sin_v = torch.cos(emb), torch.sin(emb)
            k_seg = kt[:, h_idx, s:e, :].float()
            k_rot = k_seg * cos_v + rotate_half(k_seg) * sin_v
            kt[:, h_idx, s:e, :] = k_rot.to(kt.dtype)


# ---------------------------------------------------------------------------
# R13: Static Query-to-Tool Alignment Ranker (Zero Extra Model Forward)
# ---------------------------------------------------------------------------
def _tokenize_terms(text: str) -> Set[str]:
    toks: Set[str] = set()
    for w in _WORD_RE.findall((text or "").lower()):
        toks.add(w)
        if "_" in w:
            for part in w.split("_"):
                if len(part) >= 3:
                    toks.add(part)
    return toks


def rank_tools_by_query_alignment(
    user_text: str,
    tools: Optional[Sequence[Dict[str, Any]]],
) -> List[Tuple[str, float]]:
    """Rank candidate tools by static lexical/IDF overlap between user query and tool name + docstring + params."""
    if not tools:
        return []
    q_terms = _tokenize_terms(user_text)
    scored: List[Tuple[str, float]] = []
    for t in tools:
        fn = t.get("function", t)
        name = str(fn.get("name", ""))
        desc = str(fn.get("description", ""))
        params = " ".join(str(k) for k in fn.get("parameters", {}).get("properties", {}).keys())
        name_terms = _tokenize_terms(name)
        doc_terms = _tokenize_terms(desc + " " + params)
        # Weight exact name-stem overlap higher than generic docstring overlap
        s_name = len(q_terms & name_terms) / max(1.0, math.sqrt(len(name_terms) + 1.0))
        s_doc = len(q_terms & doc_terms) / max(1.0, math.sqrt(len(doc_terms) + 1.0))
        scored.append((name, 2.0 * s_name + s_doc))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored
