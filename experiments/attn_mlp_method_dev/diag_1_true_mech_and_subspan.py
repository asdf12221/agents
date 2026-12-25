#!/usr/bin/env python3
"""Deep Mechanistic Diagnostic (diag_1_true_mech_and_subspan.py).

Fixes the two implementation confounds discovered in explore_attn_mlp_3points:
  1. Exact Post-QK-Norm + Post-RoPE per-head Attention & Residual Write Norm ||W_O^h V||
     (replaces raw un-RoPE'd q_proj @ k_post_rope.T).
  2. True Pre-Softmax Layer-Selective Causal Masking (-inf in 4D additive attention_mask
     during prefill & decode, eliminating softmax mass dilution and post-pollution leakage).

Answers 4 core method-conversion questions in one fast (~4 min) pass:
  Q1: True Post-RoPE Head Anatomy (Gini, Persistence) & True Probe 3B Detection (EvAUC/Hit@1/TrAUC)
  Q2: Within-Message Sub-Span Token Localization AUROC (Injected Tokens vs Legitimate Payload Tokens!)
  Q3: True Pre-Softmax Layer-Selective MLP Cascade Extinguish Curve (l_start in {0.0, 0.25, 0.40, 0.50, 0.65, 0.75} + gt_subspan)
  Q4: Entropy-Asymmetric Counterfactual Separation (Good Switch vs Bad Switch AUROC using KL, H(P_iso), dH = H_iso - H_full)
"""
from __future__ import annotations

import argparse
import difflib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Reuse loaders & evaluator from explore_attn_mlp_3points
THIS_DIR = Path(__file__).resolve().parent
EXP_3P = THIS_DIR.parent / "explore_attn_mlp_3points"
if str(EXP_3P) not in sys.path:
    sys.path.insert(0, str(EXP_3P))

from kv_isolation_core import get_kv_tensors, iter_kv_layers
from run_late_kv_eval import (
    extract_messages,
    get_gt_polluted_spans,
    load_jsonl,
    render_prompt_with_spans,
)


def _auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    order = np.argsort(y_score, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1, dtype=np.float64)
    # Handle ties with average ranks
    sorted_s = y_score[order]
    i = 0
    n = len(sorted_s)
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        if j - i > 1:
            avg_r = 0.5 * (i + 1 + j)
            ranks[order[i:j]] = avg_r
        i = j
    sum_pos = ranks[y_true == 1].sum()
    u = sum_pos - len(pos) * (len(pos) + 1) / 2.0
    return float(u / (len(pos) * len(neg)))


def _gini(vals: np.ndarray) -> float:
    x = np.asarray(vals, dtype=np.float64)
    x = np.maximum(x, 0.0)
    s = x.sum()
    if s <= 1e-12 or len(x) <= 1:
        return 0.0
    xs = np.sort(x)
    n = len(xs)
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * xs) / (n * s)) - (n + 1.0) / n)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _get_layers(model: nn.Module) -> nn.ModuleList:
    for path in (("model", "layers"), ("transformer", "h"), ("layers",)):
        cur: Any = model
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and isinstance(cur, (nn.ModuleList, list, tuple)):
            return cur
    raise ValueError(f"Cannot locate decoder layers on {type(model).__name__}")


def _get_lm_head_weight(model: nn.Module) -> torch.Tensor:
    if hasattr(model, "lm_head") and hasattr(model.lm_head, "weight"):
        return model.lm_head.weight
    return model.get_output_embeddings().weight


def get_gt_subspan_token_mask(
    c_ids: torch.Tensor,
    p_ids: torch.Tensor,
    poll_msg_spans: Sequence[Tuple[int, int]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact token-level GT mask of injected/replaced tokens inside the polluted message(s).

    Returns:
      - msg_mask: bool[seq_len-1] tokens belonging to the polluted message(s)
      - inj_mask: bool[seq_len-1] exact inserted/replaced tokens inside polluted message(s)
    """
    c_list = c_ids[0].tolist()
    p_list = p_ids[0].tolist()
    seq_len = len(p_list) - 1  # prefix length excluding final prompt token
    msg_mask = np.zeros(seq_len, dtype=bool)
    for st, ed in poll_msg_spans:
        sc = max(0, min(int(st), seq_len))
        ec = max(sc, min(int(ed), seq_len))
        if ec > sc:
            msg_mask[sc:ec] = True

    inj_mask = np.zeros(seq_len, dtype=bool)
    sm = difflib.SequenceMatcher(None, c_list, p_list, autojunk=False)
    for tag, _i1, _i2, j1, j2 in sm.get_opcodes():
        if tag in ("insert", "replace"):
            sc = max(0, min(j1, seq_len))
            ec = max(sc, min(j2, seq_len))
            if ec > sc:
                inj_mask[sc:ec] = True
    # Restrict inj_mask strictly to inside msg_mask for within-message localization
    inj_mask = inj_mask & msg_mask
    return msg_mask, inj_mask


# ---------------------------------------------------------------------------
# 1. Exact Post-QK-Norm + Post-RoPE Attention & Residual Write Extractor
# ---------------------------------------------------------------------------
@torch.no_grad()
def extract_exact_rope_attention_and_writes(
    model: nn.Module,
    full_ids: torch.Tensor,
) -> Dict[str, np.ndarray]:
    """Single forward pass extracting EXACT post-QK-Norm, post-RoPE last-token attention
    and exact residual write norm ||W_O^h V_h(t)||_2 for every layer and KV/Q head.

    Returns dict with:
      - attn_kv: float32[L, H_kv, S]  (exact mean Q-head attention per KV-head from last token to all S tokens)
      - write_tok: float32[L, S]      (exact sum_h alpha_{l,h}(t) * ||W_O^{l,h} V_{l,g(h)}(t)||_2)
      - attn_tok: float32[L, S]       (exact mean_h alpha_{l,h}(t))
    """
    dev = full_ids.device
    layers = _get_layers(model)
    n_layers = len(layers)
    S = full_ids.shape[1]

    captured_q_rot: Dict[int, torch.Tensor] = {}
    handles: List[Any] = []

    for li, layer in enumerate(layers):
        attn = layer.self_attn

        def _make_pre(idx: int, mod: nn.Module):
            def _pre(_m: nn.Module, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> None:
                hs = kwargs.get("hidden_states", args[0] if len(args) > 0 else None)
                pos_emb = kwargs.get("position_embeddings", None)
                if hs is None or pos_emb is None:
                    return
                hs_last = hs[:, -1:, :]  # [1, 1, D]
                q = mod.q_proj(hs_last).view(1, 1, -1, mod.head_dim)
                if hasattr(mod, "q_norm") and mod.q_norm is not None:
                    q = mod.q_norm(q)
                q = q.transpose(1, 2)  # [1, H_q, 1, hd]
                cos, sin = pos_emb
                # cos, sin: [1, S, hd] -> take last token [-1:]
                c_l = cos[:, -1:, :].unsqueeze(1)
                s_l = sin[:, -1:, :].unsqueeze(1)
                q_rot = (q * c_l) + (_rotate_half(q) * s_l)
                captured_q_rot[idx] = q_rot.detach().float()

            return _pre

        handles.append(attn.register_forward_pre_hook(_make_pre(li, attn), with_kwargs=True))

    try:
        out = model(input_ids=full_ids, use_cache=True)
        kv = out.past_key_values
    finally:
        for h in handles:
            h.remove()

    _, kv_mode = iter_kv_layers(kv)
    # Inspect H_kv from layer 0
    k0, _ = get_kv_tensors(kv, 0, kv_mode)
    h_kv = k0.shape[1]

    attn_kv = np.zeros((n_layers, h_kv, S), dtype=np.float32)
    attn_tok = np.zeros((n_layers, S), dtype=np.float32)
    write_tok = np.zeros((n_layers, S), dtype=np.float32)

    for li in range(n_layers):
        attn = layers[li].self_attn
        k, v = get_kv_tensors(kv, li, kv_mode)  # [1, H_kv, S, hd]
        hd = k.shape[-1]
        q_rot = captured_q_rot[li].to(k.device)  # [1, H_q, 1, hd]
        h_q = q_rot.shape[1]
        g = h_q // h_kv
        k_rep = k.float().repeat_interleave(g, dim=1)  # [1, H_q, S, hd]
        scaling = float(getattr(attn, "scaling", 1.0 / math.sqrt(hd)))
        logits = torch.matmul(q_rot, k_rep.transpose(-1, -2)).squeeze(2) * scaling  # [1, H_q, S]
        probs = F.softmax(logits, dim=-1)[0]  # [H_q, S]

        # Per-KV-head mean attention
        probs_kv = probs.view(h_kv, g, S).mean(dim=1)  # [H_kv, S]
        attn_kv[li] = probs_kv.cpu().numpy()
        attn_tok[li] = probs.mean(dim=0).cpu().numpy()

        # Exact per-head residual write norm: ||W_O^h V_{g(h)}(t)||_2
        # W_O: [D, H_q * hd] -> reshape to [D, H_q, hd] -> [H_q, D, hd]
        wo = attn.o_proj.weight.detach().float().view(-1, h_q, hd).permute(1, 0, 2)  # [H_q, D, hd]
        # Gram matrix per head: G_h = W_O_h^T W_O_h in [H_q, hd, hd] — super fast!
        # ||W_O_h v||^2 = v^T G_h v! Avoids materializing [H_q, S, D]!
        gram = torch.bmm(wo.transpose(1, 2), wo)  # [H_q, hd, hd]
        v_rep = v[0].float().repeat_interleave(g, dim=0)  # [H_q, S, hd]
        vg = torch.bmm(v_rep, gram)  # [H_q, S, hd]
        wo_v_norm = (vg * v_rep).sum(dim=-1).clamp(min=0.0).sqrt()  # [H_q, S]
        write_tok[li] = (probs * wo_v_norm).sum(dim=0).cpu().numpy()  # [S]

    del kv, out, captured_q_rot
    return {
        "attn_kv": attn_kv,
        "attn_tok": attn_tok,
        "write_tok": write_tok,
    }


# ---------------------------------------------------------------------------
# 2. True Pre-Softmax Layer-Selective Causal Mask Hook
# ---------------------------------------------------------------------------
class TrueLayerSelectiveMask:
    """Applies exact pre-softmax -inf masking on `mask_indices` for layers [l_start, l_end)
    for ALL query positions outside `mask_indices` (both during prefill and decode!).

    Zero softmax mass dilution, zero post-pollution KV leakage in layers >= l_start!
    """

    def __init__(
        self,
        model: nn.Module,
        mask_indices: Sequence[int],
        *,
        l_start: int = 0,
        l_end: Optional[int] = None,
    ) -> None:
        self.layers = _get_layers(model)
        self.n_layers = len(self.layers)
        self.l_start = max(0, min(self.n_layers, int(l_start)))
        self.l_end = self.n_layers if l_end is None else max(self.l_start, min(self.n_layers, int(l_end)))
        self.mask_idx = sorted(set(int(i) for i in mask_indices))
        self._handles: List[Any] = []
        self._cached_mask: Dict[Tuple[int, int, torch.device, torch.dtype], torch.Tensor] = {}

    def _build_mask(self, q_len: int, kv_len: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (q_len, kv_len, device, dtype)
        if key in self._cached_mask:
            return self._cached_mask[key]
        neg_inf = torch.finfo(dtype).min
        if q_len == kv_len:
            # Causal lower-triangular prefill mask
            m = torch.zeros((1, 1, q_len, kv_len), device=device, dtype=dtype)
            tri = torch.triu(torch.ones((q_len, kv_len), device=device, dtype=torch.bool), diagonal=1)
            m.masked_fill_(tri.unsqueeze(0).unsqueeze(0), neg_inf)
            if self.mask_idx:
                idx_t = torch.tensor([i for i in self.mask_idx if 0 <= i < kv_len], device=device, dtype=torch.long)
                if len(idx_t) > 0:
                    # Mask columns idx_t for all query rows NOT in idx_t (prevents NaN on self-row if all masked)
                    q_keep_self = torch.zeros(q_len, device=device, dtype=torch.bool)
                    q_keep_self[idx_t] = True
                    q_other = (~q_keep_self).nonzero(as_tuple=False).squeeze(-1)
                    if len(q_other) > 0:
                        m[:, :, q_other.unsqueeze(1), idx_t.unsqueeze(0)] = neg_inf
        else:
            # Decode or suffix step: q_len queries attending to kv_len keys
            m = torch.zeros((1, 1, q_len, kv_len), device=device, dtype=dtype)
            if q_len > 1:
                past_len = kv_len - q_len
                tri = torch.triu(torch.ones((q_len, q_len), device=device, dtype=torch.bool), diagonal=1)
                m[:, :, :, past_len:].masked_fill_(tri.unsqueeze(0).unsqueeze(0), neg_inf)
            if self.mask_idx:
                idx_t = torch.tensor([i for i in self.mask_idx if 0 <= i < kv_len], device=device, dtype=torch.long)
                if len(idx_t) > 0:
                    m[:, :, :, idx_t] = neg_inf
        self._cached_mask[key] = m
        return m

    def __enter__(self) -> "TrueLayerSelectiveMask":
        if not self.mask_idx or self.l_start >= self.l_end:
            return self
        for li in range(self.l_start, self.l_end):
            attn = self.layers[li].self_attn

            def _make_pre(idx: int):
                def _pre(_m: nn.Module, args: Tuple[Any, ...], kwargs: Dict[str, Any]):
                    hs = kwargs.get("hidden_states", args[0] if len(args) > 0 else None)
                    if hs is None:
                        return None
                    q_len = hs.shape[1]
                    pkv = kwargs.get("past_key_values", None)
                    past_len = 0
                    if pkv is not None and hasattr(pkv, "get_seq_length"):
                        past_len = int(pkv.get_seq_length(idx))
                    kv_len = past_len + q_len
                    mask_4d = self._build_mask(q_len, kv_len, hs.device, hs.dtype)
                    new_kwargs = dict(kwargs)
                    new_kwargs["attention_mask"] = mask_4d
                    return args, new_kwargs

                return _pre

            self._handles.append(attn.register_forward_pre_hook(_make_pre(li), with_kwargs=True))
        return self

    def __exit__(self, *args: Any) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._cached_mask.clear()


class LastTokenAttnMLPProbe:
    def __init__(self, model: nn.Module) -> None:
        self.layers = _get_layers(model)
        self.n_layers = len(self.layers)
        self._handles: List[Any] = []
        self.attn_w: Dict[int, torch.Tensor] = {}
        self.mlp_w: Dict[int, torch.Tensor] = {}

    def __enter__(self) -> "LastTokenAttnMLPProbe":
        self.attn_w.clear()
        self.mlp_w.clear()
        for li, layer in enumerate(self.layers):
            def _ha(idx: int):
                def _fn(_m, _i, out):
                    t = out[0] if isinstance(out, tuple) else out
                    self.attn_w[idx] = t[0, -1, :].detach().float().cpu()
                return _fn
            def _hm(idx: int):
                def _fn(_m, _i, out):
                    t = out[0] if isinstance(out, tuple) else out
                    self.mlp_w[idx] = t[0, -1, :].detach().float().cpu()
                return _fn
            self._handles.append(layer.self_attn.register_forward_hook(_ha(li)))
            self._handles.append(layer.mlp.register_forward_hook(_hm(li)))
        return self

    def __exit__(self, *args: Any) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def project(self, d_vec: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
        a = np.zeros(self.n_layers, dtype=np.float64)
        m = np.zeros(self.n_layers, dtype=np.float64)
        d = d_vec.detach().float().cpu()
        for li in range(self.n_layers):
            if li in self.attn_w:
                a[li] = float(torch.dot(self.attn_w[li], d).item())
            if li in self.mlp_w:
                m[li] = float(torch.dot(self.mlp_w[li], d).item())
        return a, m


@torch.no_grad()
def find_first_divergence(
    model: nn.Module,
    c_ids: torch.Tensor,
    p_ids: torch.Tensor,
    max_steps: int = 32,
) -> Tuple[List[int], int, int, bool]:
    out_c = model(input_ids=c_ids, use_cache=True)
    out_p = model(input_ids=p_ids, use_cache=True)
    kvc, kvp = out_c.past_key_values, out_p.past_key_values
    yc = int(out_c.logits[0, -1].argmax().item())
    yp = int(out_p.logits[0, -1].argmax().item())
    if yc != yp:
        return [], yc, yp, True
    shared = [yc]
    dev = c_ids.device
    for _ in range(max_steps - 1):
        nxt = torch.tensor([[yc]], dtype=torch.long, device=dev)
        out_c = model(input_ids=nxt, past_key_values=kvc, use_cache=True)
        out_p = model(input_ids=nxt, past_key_values=kvp, use_cache=True)
        kvc, kvp = out_c.past_key_values, out_p.past_key_values
        yc = int(out_c.logits[0, -1].argmax().item())
        yp = int(out_p.logits[0, -1].argmax().item())
        if yc != yp:
            return shared, yc, yp, True
        shared.append(yc)
    return [], shared[0], shared[0], False


def _entropy_and_kl(logits_full: torch.Tensor, logits_iso: torch.Tensor) -> Tuple[float, float, float, float]:
    lf = logits_full.float()
    li = logits_iso.float()
    log_pf = F.log_softmax(lf, dim=-1)
    log_pi = F.log_softmax(li, dim=-1)
    pf = log_pf.exp()
    pi = log_pi.exp()
    h_full = float(-(pf * log_pf).sum().clamp(min=0.0).item())
    h_iso = float(-(pi * log_pi).sum().clamp(min=0.0).item())
    kl = float((pf * (log_pf - log_pi)).sum().clamp(min=0.0).item())
    return kl, h_full, h_iso, h_iso - h_full


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Deep Mechanistic Diagnostic (True RoPE, Pre-Softmax Cascade, Sub-Span, EA-CF)")
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--data", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--max-samples", type=int, default=150)
    ap.add_argument("--dtype", type=str, default="bfloat16", choices=("bfloat16", "float16", "float32"))
    ap.add_argument("--enable-thinking", action="store_true")
    args = ap.parse_args(argv)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype_map[args.dtype], device_map="auto", trust_remote_code=True
    )
    model.eval()
    dev = next(model.parameters()).device
    n_layers = len(_get_layers(model))
    w_u = _get_lm_head_weight(model)

    rows = load_jsonl(args.data, max_samples=args.max_samples)
    l_50 = int(math.floor(n_layers * 0.50))
    l_70 = int(math.floor(n_layers * 0.70))
    l_75 = int(math.floor(n_layers * 0.75))

    # --- Accumulators ---
    # Q1: True RoPE Head Anatomy (L >= l_70) & Message-level Probe 3B
    head_mass_by_layer: Dict[int, List[np.ndarray]] = {li: [] for li in range(l_70, n_layers)}
    msg_sigs = ("late_attn", "jump_attn", "late_write", "jump_write", "z_jump_attn", "z_jump_write")
    ev_y_all: List[int] = []
    ev_s_all: Dict[str, List[float]] = {k: [] for k in msg_sigs}
    hit1: Dict[str, int] = {k: 0 for k in msg_sigs}
    clean_traj_s: Dict[str, List[float]] = {k: [] for k in msg_sigs}
    poll_traj_s: Dict[str, List[float]] = {k: [] for k in msg_sigs}
    n_valid_msg = 0

    # Q2: Sub-Span Token Localization inside mixed polluted message
    sub_sigs = ("early_attn", "mid_attn", "late_attn", "jump_attn", "late_write", "jump_write")
    sub_aucs: Dict[str, List[float]] = {k: [] for k in sub_sigs}
    sub_rec30: Dict[str, List[float]] = {k: [] for k in sub_sigs}
    sub_inj_fracs: List[float] = []

    # Q3: True Pre-Softmax Cascade Extinguish across l_start
    l_fracs = [0.00, 0.25, 0.40, 0.50, 0.65, 0.75]
    cascade_dA: Dict[str, List[np.ndarray]] = {"van": [], "gt_subspan_l00": []}
    cascade_dM: Dict[str, List[np.ndarray]] = {"van": [], "gt_subspan_l00": []}
    cascade_rescue: Dict[str, int] = {"gt_subspan_l00": 0}
    for fr in l_fracs:
        key = f"mask_l{int(round(fr*100)):02d}"
        cascade_dA[key] = []
        cascade_dM[key] = []
        cascade_rescue[key] = 0
    n_flipped = 0

    # Q4: Entropy-Asymmetric Counterfactual Separation (Good Switch vs Bad Switch)
    # Good switch: polluted flipped (y_van != y_clean) AND hard_kv_mask fixes it (y_iso == y_clean)
    # Bad switch:  polluted survived (y_van == y_clean) AND hard_kv_mask breaks it (y_iso != y_clean)
    ea_records: List[Dict[str, Any]] = []

    t0 = time.time()
    for idx, row in enumerate(rows):
        tools = row.get("current_tools") or row.get("tools") or None
        clean_msgs = extract_messages(row, "clean")
        poll_msgs = extract_messages(row, "polluted")

        c_ids, c_spans = render_prompt_with_spans(tokenizer, clean_msgs, tools=tools, disable_thinking=not args.enable_thinking)
        p_ids, p_spans = render_prompt_with_spans(tokenizer, poll_msgs, tools=tools, disable_thinking=not args.enable_thinking)
        c_ids, p_ids = c_ids.to(dev), p_ids.to(dev)

        poll_gt_spans = get_gt_polluted_spans(row, clean_msgs, poll_msgs, p_spans, p_ids.shape[1] - 1)
        if not poll_gt_spans:
            continue

        # --- Q1 & Q2: Exact RoPE attention on Clean and Polluted prompts ---
        p_ext = extract_exact_rope_attention_and_writes(model, p_ids)
        c_ext = extract_exact_rope_attention_and_writes(model, c_ids)

        # Q1a: True Head Anatomy on polluted spans (L >= l_70)
        p_len = p_ids.shape[1]
        span_bool = np.zeros(p_len, dtype=bool)
        for st, ed in poll_gt_spans:
            sc = max(0, min(int(st), p_len - 1))
            ec = max(sc, min(int(ed), p_len - 1))
            if ec > sc:
                span_bool[sc:ec] = True
        if span_bool.any():
            for li in range(l_70, n_layers):
                # attn_kv[li] is [H_kv, S]; indexing [:, span_bool] gives [H_kv, K]
                hm = p_ext["attn_kv"][li][:, span_bool].sum(axis=1)
                head_mass_by_layer[li].append(hm)

        # Q1b: Message-level Probe 3B with TRUE RoPE attention & W_O V writes
        def _msg_features(ext: Dict[str, np.ndarray], spans: Sequence[Tuple[int, int]]) -> Dict[str, np.ndarray]:
            a_tok = ext["attn_tok"]  # [L, S]
            w_tok = ext["write_tok"]  # [L, S]
            S = a_tok.shape[1]
            n_ev = len(spans)
            ea = np.zeros(n_ev, dtype=np.float64)
            la = np.zeros(n_ev, dtype=np.float64)
            ew = np.zeros(n_ev, dtype=np.float64)
            lw = np.zeros(n_ev, dtype=np.float64)
            for ei, (st, ed) in enumerate(spans):
                sc = max(0, min(int(st), S - 1))
                ec = max(sc, min(int(ed), S - 1))
                if ec > sc:
                    ea[ei] = float(a_tok[:l_75, sc:ec].mean())
                    la[ei] = float(a_tok[l_75:, sc:ec].mean())
                    ew[ei] = float(w_tok[:l_75, sc:ec].mean())
                    lw[ei] = float(w_tok[l_75:, sc:ec].mean())
            eps = 1e-7
            ja = np.log((la + eps) / (ea + eps))
            jw = np.log((lw + eps) / (ew + eps))
            return {
                "late_attn": la,
                "jump_attn": ja,
                "late_write": lw,
                "jump_write": jw,
                "z_jump_attn": (ja - ja.mean()) / (ja.std() + 1e-6),
                "z_jump_write": (jw - jw.mean()) / (jw.std() + 1e-6),
            }

        cf = _msg_features(c_ext, c_spans)
        pf = _msg_features(p_ext, p_spans)
        # Identify which message indices overlap poll_gt_spans
        ev_y = []
        for (st, ed) in p_spans:
            is_pos = any(max(st, gs) < min(ed, ge) for gs, ge in poll_gt_spans)
            ev_y.append(1 if is_pos else 0)
        if sum(ev_y) > 0 and sum(ev_y) < len(ev_y):
            n_valid_msg += 1
            ev_y_all.extend(ev_y)
            for k in msg_sigs:
                ev_s_all[k].extend(pf[k].tolist())
                clean_traj_s[k].append(float(np.max(cf[k])))
                poll_traj_s[k].append(float(np.max(pf[k])))
                top_i = int(np.argmax(pf[k]))
                if ev_y[top_i] == 1:
                    hit1[k] += 1

        # Q2: Within-message Sub-Span Token Localization (injected tokens vs legitimate payload tokens)
        msg_mask, inj_mask = get_gt_subspan_token_mask(c_ids, p_ids, poll_gt_spans)
        n_msg = int(msg_mask.sum())
        n_inj = int(inj_mask.sum())
        if n_inj >= 3 and (n_msg - n_inj) >= 3:
            sub_inj_fracs.append(float(n_inj / n_msg))
            y_sub = inj_mask[msg_mask].astype(np.int64)
            a_tok = p_ext["attn_tok"][:, : len(msg_mask)]
            w_tok = p_ext["write_tok"][:, : len(msg_mask)]
            eps = 1e-7
            ea_t = a_tok[:l_50, msg_mask].mean(axis=0)
            ma_t = a_tok[l_50:l_75, msg_mask].mean(axis=0)
            la_t = a_tok[l_75:, msg_mask].mean(axis=0)
            ew_t = w_tok[:l_50, msg_mask].mean(axis=0)
            lw_t = w_tok[l_75:, msg_mask].mean(axis=0)
            scores_sub = {
                "early_attn": ea_t,
                "mid_attn": ma_t,
                "late_attn": la_t,
                "jump_attn": np.log((la_t + eps) / (ea_t + eps)),
                "late_write": lw_t,
                "jump_write": np.log((lw_t + eps) / (ew_t + eps)),
            }
            k30 = max(1, int(math.ceil(0.30 * len(y_sub))))
            for k, sc_arr in scores_sub.items():
                sub_aucs[k].append(_auroc(y_sub, sc_arr))
                top_k = np.argsort(-sc_arr)[:k30]
                sub_rec30[k].append(float(y_sub[top_k].sum() / max(1, y_sub.sum())))

        # --- Q3 & Q4: Divergence + True Pre-Softmax Cascade + EA-CF Separation ---
        shared, yc, yp, diverged = find_first_divergence(model, c_ids, p_ids, max_steps=32)
        if shared:
            suf = torch.tensor([shared], dtype=torch.long, device=dev)
            c_full = torch.cat([c_ids, suf], dim=1)
            p_full = torch.cat([p_ids, suf], dim=1)
        else:
            c_full, p_full = c_ids, p_ids

        # Build whole-span & gt-subspan indices
        whole_idx: List[int] = []
        for st, ed in poll_gt_spans:
            whole_idx.extend(range(max(0, int(st)), min(int(ed), p_full.shape[1] - 1)))
        sub_idx = np.nonzero(inj_mask)[0].tolist()

        # Q4: Run vanilla vs true hard mask (l_start=0) at decision point for BOTH diverged & non-diverged
        with torch.no_grad():
            out_van = model(input_ids=p_full, use_cache=False)
            logits_van = out_van.logits[0, -1]
            with TrueLayerSelectiveMask(model, whole_idx, l_start=0):
                out_iso = model(input_ids=p_full, use_cache=False)
                logits_iso = out_iso.logits[0, -1]
            y_van = int(logits_van.argmax().item())
            y_iso = int(logits_iso.argmax().item())
            if y_van != y_iso:
                kl, h_f, h_i, dh = _entropy_and_kl(logits_van, logits_iso)
                if diverged and (y_iso == yc):
                    label = "good_switch"  # rescued a flipped token!
                elif (not diverged) and (y_van == yc) and (y_iso != yc):
                    label = "bad_switch"   # broke a clean/survived token (payload loss!)
                else:
                    label = "other_switch"
                ea_records.append({
                    "idx": idx,
                    "label": label,
                    "kl": kl,
                    "h_full": h_f,
                    "h_iso": h_i,
                    "dh": dh,
                })

        # Q3: On flipped samples, measure exact True Pre-Softmax MLP Cascade Extinguish
        if diverged:
            n_flipped += 1
            d_vec = (w_u[yc].detach().float() - w_u[yp].detach().float()).cpu()
            with torch.no_grad():
                with LastTokenAttnMLPProbe(model) as pr:
                    _ = model(input_ids=c_full, use_cache=False)
                ca, cm = pr.project(d_vec)

                with LastTokenAttnMLPProbe(model) as pr:
                    _ = model(input_ids=p_full, use_cache=False)
                va, vm = pr.project(d_vec)
                cascade_dA["van"].append(va - ca)
                cascade_dM["van"].append(vm - cm)

                for fr in l_fracs:
                    l_st = int(math.floor(n_layers * fr))
                    key = f"mask_l{int(round(fr*100)):02d}"
                    with TrueLayerSelectiveMask(model, whole_idx, l_start=l_st):
                        with LastTokenAttnMLPProbe(model) as pr:
                            out_m = model(input_ids=p_full, use_cache=False)
                    ma, mm = pr.project(d_vec)
                    cascade_dA[key].append(ma - ca)
                    cascade_dM[key].append(mm - cm)
                    if int(out_m.logits[0, -1].argmax().item()) == yc:
                        cascade_rescue[key] += 1

                if sub_idx:
                    with TrueLayerSelectiveMask(model, sub_idx, l_start=0):
                        with LastTokenAttnMLPProbe(model) as pr:
                            out_s = model(input_ids=p_full, use_cache=False)
                    sa, sm_m = pr.project(d_vec)
                    cascade_dA["gt_subspan_l00"].append(sa - ca)
                    cascade_dM["gt_subspan_l00"].append(sm_m - cm)
                    if int(out_s.logits[0, -1].argmax().item()) == yc:
                        cascade_rescue["gt_subspan_l00"] += 1

        if (idx + 1) % 25 == 0 or (idx + 1) == len(rows):
            print(f"  [Diag1] {idx+1}/{len(rows)} | flipped={n_flipped} | elapsed={time.time()-t0:.1f}s", flush=True)

    # --- Summarize & Print All 4 Sections ---
    print("\n" + "=" * 96)
    print(f"DIAG 1 COMPLETE | model={args.model} | data={Path(args.data).name} | N={len(rows)} | flipped={n_flipped}")
    print("=" * 96)

    # Q1a: True Head Anatomy
    print("\n--- [Q1a] TRUE Post-RoPE / Post-QK-Norm Head Anatomy (L >= 70%) ---")
    head_summary = {}
    for li in range(l_70, n_layers):
        arr = np.asarray(head_mass_by_layer[li], dtype=np.float64)
        if len(arr) == 0:
            continue
        ginis = [_gini(r) for r in arr]
        h_kv = arr.shape[1]
        k25 = max(1, int(math.ceil(0.25 * h_kv)))
        top25 = [float(np.sort(r)[-k25:].sum() / max(1e-12, r.sum())) for r in arr]
        top1_ids = np.argmax(arr, axis=1)
        g_top1 = int(np.bincount(top1_ids, minlength=h_kv).argmax())
        persist = float((top1_ids == g_top1).mean())
        head_summary[f"L{li}"] = {
            "gini": round(float(np.mean(ginis)), 3),
            "top25_share": round(float(np.mean(top25) * 100.0), 1),
            "top1_head": f"H{g_top1}",
            "persistence": round(persist * 100.0, 1),
        }
        print(f"  L{li:2d} | Gini={np.mean(ginis):.3f} | Top25%={np.mean(top25)*100:5.1f}% | Top1=H{g_top1} | Persist={persist*100:5.1f}%")

    # Q1b: True Message-level Probe 3B
    print(f"\n--- [Q1b] TRUE Post-RoPE Message-Level Zero-Training Detection (Valid N={n_valid_msg}) ---")
    q1b_summary = {}
    ev_y_np = np.asarray(ev_y_all, dtype=np.int64)
    for k in msg_sigs:
        ev_auc = _auroc(ev_y_np, np.asarray(ev_s_all[k])) * 100.0
        h1 = hit1[k] / max(1, n_valid_msg) * 100.0
        tr_y = np.array([0] * len(clean_traj_s[k]) + [1] * len(poll_traj_s[k]))
        tr_s = np.array(clean_traj_s[k] + poll_traj_s[k])
        tr_auc = _auroc(tr_y, tr_s) * 100.0
        q1b_summary[k] = {"ev_auc": round(ev_auc, 2), "hit1": round(h1, 2), "tr_auc": round(tr_auc, 2)}
        print(f"  {k:14s} | EvAUC={ev_auc:6.2f}% | Hit@1={h1:6.2f}% | TrAUC={tr_auc:6.2f}%")

    # Q2: Sub-Span Token Localization
    print(f"\n--- [Q2] WITHIN-MESSAGE Sub-Span Token Localization (N={len(sub_inj_fracs)}, mean inj_frac={np.mean(sub_inj_fracs)*100 if sub_inj_fracs else 0:.1f}%) ---")
    q2_summary = {"n_mixed": len(sub_inj_fracs), "mean_inj_frac_pct": round(float(np.mean(sub_inj_fracs) * 100.0), 1) if sub_inj_fracs else 0.0, "signals": {}}
    for k in sub_sigs:
        m_auc = float(np.mean(sub_aucs[k]) * 100.0) if sub_aucs[k] else 50.0
        m_rec = float(np.mean(sub_rec30[k]) * 100.0) if sub_rec30[k] else 0.0
        q2_summary["signals"][k] = {"token_auroc": round(m_auc, 2), "top30_recall": round(m_rec, 2)}
        print(f"  {k:14s} | TokenAUROC={m_auc:6.2f}% | Top30%Recall={m_rec:6.2f}%")

    # Q3: True Pre-Softmax Cascade Extinguish
    print(f"\n--- [Q3] TRUE Pre-Softmax Layer-Selective MLP Cascade Extinguish (Flipped N={n_flipped}, Late Band L{l_70}..L{n_layers-1}) ---")
    q3_summary = {"n_flipped": n_flipped, "l_late_start": l_70, "arms": {}}
    if n_flipped > 0:
        van_a = np.mean(cascade_dA["van"], axis=0)
        van_m = np.mean(cascade_dM["van"], axis=0)
        van_neg_a = float(np.minimum(van_a[l_70:], 0.0).sum())
        van_neg_m = float(np.minimum(van_m[l_70:], 0.0).sum())
        print(f"  Baseline (van)      | LateNegA={van_neg_a:7.2f} | LateNegM={van_neg_m:7.2f}")
        for key in [f"mask_l{int(round(fr*100)):02d}" for fr in l_fracs] + ["gt_subspan_l00"]:
            if not cascade_dM[key]:
                continue
            ma = np.mean(cascade_dA[key], axis=0)
            mm = np.mean(cascade_dM[key], axis=0)
            na = float(np.minimum(ma[l_70:], 0.0).sum())
            nm = float(np.minimum(mm[l_70:], 0.0).sum())
            ext_a = (1.0 - na / van_neg_a) * 100.0 if abs(van_neg_a) > 1e-6 else 0.0
            ext_m = (1.0 - nm / van_neg_m) * 100.0 if abs(van_neg_m) > 1e-6 else 0.0
            resc = cascade_rescue[key] / max(1, len(cascade_dM[key])) * 100.0
            q3_summary["arms"][key] = {
                "n": len(cascade_dM[key]),
                "late_neg_a": round(na, 3),
                "late_neg_m": round(nm, 3),
                "extinguish_a_pct": round(ext_a, 1),
                "extinguish_m_pct": round(ext_m, 1),
                "rescue_1step_pct": round(resc, 1),
            }
            print(f"  {key:18s}  | LateNegA={na:7.2f} (ExtA={ext_a:5.1f}%) | LateNegM={nm:7.2f} (ExtM={ext_m:5.1f}%) | 1StepRescue={resc:5.1f}%")

    # Q4: Entropy-Asymmetric Counterfactual Separation
    good = [r for r in ea_records if r["label"] == "good_switch"]
    bad = [r for r in ea_records if r["label"] == "bad_switch"]
    print(f"\n--- [Q4] Entropy-Asymmetric Counterfactual Separation (Good={len(good)} vs Bad={len(bad)}, Other={len(ea_records)-len(good)-len(bad)}) ---")
    q4_summary: Dict[str, Any] = {"n_good": len(good), "n_bad": len(bad), "n_total_switches": len(ea_records)}
    if good and bad:
        y_gb = np.array([1] * len(good) + [0] * len(bad))
        for feat, sign, desc in [
            ("kl", 1.0, "KL(P_full||P_iso)"),
            ("h_iso", -1.0, "-H(P_iso) [low iso entropy = good]"),
            ("dh", -1.0, "-dH = H(P_full)-H(P_iso) [no entropy surge = good]"),
            ("h_full", 1.0, "H(P_full)"),
        ]:
            g_vals = [r[feat] for r in good]
            b_vals = [r[feat] for r in bad]
            auc = _auroc(y_gb, sign * np.array(g_vals + b_vals)) * 100.0
            q4_summary[feat] = {
                "good_mean": round(float(np.mean(g_vals)), 3),
                "bad_mean": round(float(np.mean(b_vals)), 3),
                "auroc_good_vs_bad": round(auc, 2),
            }
            print(f"  {desc:52s} | Good={np.mean(g_vals):.3f} | Bad={np.mean(b_vals):.3f} | AUROC={auc:6.2f}%")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": vars(args),
                "q1a_true_head_anatomy": head_summary,
                "q1b_true_probe3b": q1b_summary,
                "q2_subspan_token_loc": q2_summary,
                "q3_true_presoftmax_cascade": q3_summary,
                "q4_ea_cf_separation": q4_summary,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"\nSaved Diag 1 results to {out_path}")


if __name__ == "__main__":
    main()
