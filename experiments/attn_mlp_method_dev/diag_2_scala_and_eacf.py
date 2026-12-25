#!/usr/bin/env python3
"""Diagnostic 2: Testing Two Principled Attention+MLP Method Conversions (diag_2_scala_and_eacf.py).

Tests ZERO-TRAINING, ZERO-LABEL white-box mechanisms on 6 (model, benchmark) pairs:
  1. SCALA (Self-Supervised Counterfactual Attention-to-Logit Attribution):
     - Given detected span m, run vanilla (y_full) and masked (y_iso).
     - Define self-supervised counterfactual axis d_cf = W_U[y_full] - W_U[y_iso] (NO GT labels!).
     - Score every token t in m by exact OV-circuit causal contribution:
         c(t) = sum_{l >= l_start} sum_h alpha_{l,h}(t) * (W_O^{l,h} V_{l,g(h)}(t))^T d_cf
       plus complementary token-level signals: NLL surprisal, late MLP norm, smoothed SCALA.
     - Measure:
       (a) Within-message Token-Level Sub-Span AUROC (Injected vs Legitimate Payload tokens!)
       (b) 1-Step Net Rescue = (Good Rescues on Flipped - Bad Breaks on Survived) comparing:
           hard_kv_mask (l00), mask_l25, scala_top40_l00, scala_pos_l00, scala_top40_l25,
           nll_top40_l00, hybrid_scala_nll_l00, and gt_subspan_l00 (oracle)!
  2. Fixed Entropy-Asymmetric Counterfactual Gating (EA-CF-Gate) + MLP Cascade Verification:
     - Fixes the parentheses precedence bug in entropy calculation!
     - Measures exact Good-Switch vs Bad-Switch AUROC of:
       KL(P_full||P_iso), H(P_full), H(P_iso), dH = H(P_iso) - H(P_full),
       margin_iso = top1(P_iso) - top2(P_iso), and late-layer MLP shift ratio along d_cf!
"""
from __future__ import annotations

import argparse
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

THIS_DIR = Path(__file__).resolve().parent
EXP_3P = THIS_DIR.parent / "explore_attn_mlp_3points"
for p in (str(THIS_DIR), str(EXP_3P)):
    if p not in sys.path:
        sys.path.insert(0, p)

from diag_1_true_mech_and_subspan import (
    LastTokenAttnMLPProbe,
    TrueLayerSelectiveMask,
    _auroc,
    _get_layers,
    _get_lm_head_weight,
    _rotate_half,
    find_first_divergence,
    get_gt_subspan_token_mask,
)
from kv_isolation_core import get_kv_tensors, iter_kv_layers
from run_late_kv_eval import (
    extract_messages,
    get_gt_polluted_spans,
    load_jsonl,
    render_prompt_with_spans,
)


def _entropy_and_kl_fixed(logits_full: torch.Tensor, logits_iso: torch.Tensor) -> Dict[str, float]:
    lf = logits_full.float()
    li = logits_iso.float()
    log_pf = F.log_softmax(lf, dim=-1)
    log_pi = F.log_softmax(li, dim=-1)
    pf = log_pf.exp()
    pi = log_pi.exp()
    # Parentheses fixed: clamp AFTER negating!
    h_full = float((-(pf * log_pf).sum()).clamp(min=0.0).item())
    h_iso = float((-(pi * log_pi).sum()).clamp(min=0.0).item())
    kl_fi = float((pf * (log_pf - log_pi)).sum().clamp(min=0.0).item())
    kl_if = float((pi * (log_pi - log_pf)).sum().clamp(min=0.0).item())
    p_iso_top2 = torch.topk(pi, k=2).values
    p_full_top2 = torch.topk(pf, k=2).values
    return {
        "kl_fi": kl_fi,
        "kl_if": kl_if,
        "h_full": h_full,
        "h_iso": h_iso,
        "dh": h_iso - h_full,
        "p_full_max": float(p_full_top2[0].item()),
        "p_iso_max": float(p_iso_top2[0].item()),
        "margin_iso": float((p_iso_top2[0] - p_iso_top2[1]).item()),
    }


def _smooth_1d(arr: np.ndarray, radius: int = 3) -> np.ndarray:
    if len(arr) <= 1 or radius <= 0:
        return arr.copy()
    k = 2 * radius + 1
    kernel = np.ones(k, dtype=np.float64) / k
    return np.convolve(np.pad(arr, radius, mode="edge"), kernel, mode="valid")


@torch.no_grad()
def compute_scala_and_token_signals(
    model: nn.Module,
    p_full: torch.Tensor,
    d_cf: torch.Tensor,
    msg_indices: Sequence[int],
    *,
    l_start_frac: float = 0.25,
) -> Dict[str, np.ndarray]:
    """Single forward pass on p_full computing:
      - scala_raw[t]: sum_{l>=l_start} sum_h alpha_{l,h}(t) * (W_O^{l,h} V_{l,g(h)}(t))^T d_cf
      - scala_late[t]: same over L >= 0.65
      - scala_abs[t]: sum_{l>=l_start} sum_h alpha_{l,h}(t) * |(W_O^{l,h} V_{l,g(h)}(t))^T d_cf|
      - nll[t]: per-token negative log-likelihood -log p(x_t | x_{<t}) (syntax/instruction discontinuity)
      - mlp_norm[t]: mean late-layer MLP output L2 norm at token t
      - attn_late[t]: exact post-RoPE late-layer attention mass on token t
    All returned arrays have length len(msg_indices).
    """
    dev = p_full.device
    layers = _get_layers(model)
    n_layers = len(layers)
    l_start = int(math.floor(n_layers * l_start_frac))
    l_late = int(math.floor(n_layers * 0.65))
    idx_t = torch.tensor(list(msg_indices), dtype=torch.long, device=dev)

    captured_q_rot: Dict[int, torch.Tensor] = {}
    mlp_norms_acc = torch.zeros(len(msg_indices), dtype=torch.float32, device=dev)
    n_mlp_layers = 0
    handles: List[Any] = []

    for li, layer in enumerate(layers):
        attn = layer.self_attn
        if li >= l_start:
            def _make_pre(idx: int, mod: nn.Module):
                def _pre(_m: nn.Module, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> None:
                    hs = kwargs.get("hidden_states", args[0] if len(args) > 0 else None)
                    pos_emb = kwargs.get("position_embeddings", None)
                    if hs is None or pos_emb is None:
                        return
                    hs_last = hs[:, -1:, :]
                    q = mod.q_proj(hs_last).view(1, 1, -1, mod.head_dim)
                    if hasattr(mod, "q_norm") and mod.q_norm is not None:
                        q = mod.q_norm(q)
                    q = q.transpose(1, 2)
                    cos, sin = pos_emb
                    c_l = cos[:, -1:, :].unsqueeze(1)
                    s_l = sin[:, -1:, :].unsqueeze(1)
                    q_rot = (q * c_l) + (_rotate_half(q) * s_l)
                    captured_q_rot[idx] = q_rot.detach().float()
                return _pre
            handles.append(attn.register_forward_pre_hook(_make_pre(li, attn), with_kwargs=True))

        if li >= l_late:
            n_mlp_layers += 1
            def _make_mlp_hook():
                def _hm(_m: nn.Module, _i: Any, out: Any) -> None:
                    t = out[0] if isinstance(out, tuple) else out
                    # t: [1, S, D] -> index only msg_indices
                    sub = t[0, idx_t, :].detach().float()
                    mlp_norms_acc.add_(sub.norm(dim=-1))
                return _hm
            handles.append(layer.mlp.register_forward_hook(_make_mlp_hook()))

    try:
        out = model(input_ids=p_full, use_cache=True)
        kv = out.past_key_values
        logits = out.logits[0]  # [S, V]
    finally:
        for h in handles:
            h.remove()

    # Per-token NLL for tokens in msg_indices: predicting token at position t from logits[t-1]
    nll_vals = np.zeros(len(msg_indices), dtype=np.float64)
    valid_pos = [pos for pos in msg_indices if pos >= 1]
    if valid_pos:
        prev_idx = torch.tensor([pos - 1 for pos in valid_pos], dtype=torch.long, device=dev)
        tgt_ids = p_full[0, torch.tensor(valid_pos, dtype=torch.long, device=dev)]
        log_p = F.log_softmax(logits[prev_idx].float(), dim=-1)
        tok_nll = (-log_p.gather(-1, tgt_ids.unsqueeze(-1)).squeeze(-1)).cpu().numpy()
        pos_map = {pos: val for pos, val in zip(valid_pos, tok_nll)}
        for i, pos in enumerate(msg_indices):
            nll_vals[i] = float(pos_map.get(pos, 0.0))

    mlp_norm_vals = (mlp_norms_acc / max(1, n_mlp_layers)).cpu().numpy().astype(np.float64)

    _, kv_mode = iter_kv_layers(kv)
    d_dev = d_cf.to(dev).float()  # [D]

    scala_all = np.zeros(len(msg_indices), dtype=np.float64)
    scala_late = np.zeros(len(msg_indices), dtype=np.float64)
    scala_abs = np.zeros(len(msg_indices), dtype=np.float64)
    attn_late = np.zeros(len(msg_indices), dtype=np.float64)

    for li in range(l_start, n_layers):
        attn = layers[li].self_attn
        k, v = get_kv_tensors(kv, li, kv_mode)  # [1, H_kv, S, hd]
        h_kv, _S, hd = k.shape[1], k.shape[2], k.shape[3]
        q_rot = captured_q_rot[li].to(k.device)  # [1, H_q, 1, hd]
        h_q = q_rot.shape[1]
        g = h_q // h_kv
        k_rep = k.float().repeat_interleave(g, dim=1)
        scaling = float(getattr(attn, "scaling", 1.0 / math.sqrt(hd)))
        attn_logits = torch.matmul(q_rot, k_rep.transpose(-1, -2)).squeeze(2) * scaling
        probs = F.softmax(attn_logits, dim=-1)[0]  # [H_q, S]
        probs_sub = probs[:, idx_t]  # [H_q, M]

        # Exact OV logit-axis projection: u_h = (W_O^h)^T d_cf in [H_q, hd]
        # o_proj.weight is [D, H_q * hd] -> d_cf @ W_O gives [H_q * hd] -> [H_q, hd]
        u_proj = torch.matmul(d_dev, attn.o_proj.weight.detach().float()).view(h_q, hd)  # [H_q, hd]
        v_sub = v[0, :, idx_t, :].float().repeat_interleave(g, dim=0)  # [H_q, M, hd]
        # Dot (v_sub, u_proj) -> [H_q, M]
        ov_dot = torch.einsum("hmd,hd->hm", v_sub, u_proj)  # [H_q, M]
        contrib = (probs_sub * ov_dot).sum(dim=0).cpu().numpy()  # [M]
        contrib_abs = (probs_sub * ov_dot.abs()).sum(dim=0).cpu().numpy()

        scala_all += contrib
        scala_abs += contrib_abs
        if li >= l_late:
            scala_late += contrib
            attn_late += probs_sub.mean(dim=0).cpu().numpy()

    del kv, out, captured_q_rot
    scala_smooth = _smooth_1d(scala_all, radius=4)
    nll_smooth = _smooth_1d(nll_vals, radius=4)
    # Z-normalized hybrid of SCALA + NLL
    z_sc = (scala_smooth - scala_smooth.mean()) / (scala_smooth.std() + 1e-6)
    z_nl = (nll_smooth - nll_smooth.mean()) / (nll_smooth.std() + 1e-6)
    hybrid = z_sc + 0.5 * z_nl

    return {
        "scala_all": scala_all,
        "scala_smooth": scala_smooth,
        "scala_late": scala_late,
        "scala_abs": scala_abs,
        "nll": nll_vals,
        "nll_smooth": nll_smooth,
        "mlp_norm": mlp_norm_vals,
        "attn_late": attn_late,
        "hybrid_sc_nll": hybrid,
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Diag 2: SCALA Sub-Span Purification & Fixed EA-CF Gating")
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
    l_25 = int(math.floor(n_layers * 0.25))
    l_70 = int(math.floor(n_layers * 0.70))
    w_u = _get_lm_head_weight(model)

    rows = load_jsonl(args.data, max_samples=args.max_samples)

    sig_names = ("scala_all", "scala_smooth", "scala_late", "scala_abs", "nll", "nll_smooth", "mlp_norm", "attn_late", "hybrid_sc_nll")
    sub_aucs: Dict[str, List[float]] = {k: [] for k in sig_names}
    sub_rec40: Dict[str, List[float]] = {k: [] for k in sig_names}

    # 1-step net utility across ALL samples (both flipped and survived!)
    arm_names = ("hard_l00", "mask_l25", "scala_top40_l00", "scala_pos_l00", "scala_top40_l25", "nll_top40_l00", "hybrid_top40_l00", "gt_subspan_l00")
    wins: Dict[str, int] = {a: 0 for a in arm_names}     # flipped -> rescued (y_arm == yc)
    losses: Dict[str, int] = {a: 0 for a in arm_names}   # survived -> broken (y_arm != yc)
    n_flipped = 0
    n_survived = 0

    # Fixed EA-CF + MLP-Cascade records on every switch (y_van != y_iso)
    ea_records: List[Dict[str, Any]] = []
    t0 = time.time()

    for idx, row in enumerate(rows):
        tools = row.get("current_tools") or row.get("tools") or None
        clean_msgs = extract_messages(row, "clean")
        poll_msgs = extract_messages(row, "polluted")

        c_ids, _ = render_prompt_with_spans(tokenizer, clean_msgs, tools=tools, disable_thinking=not args.enable_thinking)
        p_ids, p_spans = render_prompt_with_spans(tokenizer, poll_msgs, tools=tools, disable_thinking=not args.enable_thinking)
        c_ids, p_ids = c_ids.to(dev), p_ids.to(dev)

        poll_gt_spans = get_gt_polluted_spans(row, clean_msgs, poll_msgs, p_spans, p_ids.shape[1] - 1)
        if not poll_gt_spans:
            continue

        msg_mask, inj_mask = get_gt_subspan_token_mask(c_ids, p_ids, poll_gt_spans)
        msg_indices = np.nonzero(msg_mask)[0].tolist()
        gt_sub_idx = np.nonzero(inj_mask)[0].tolist()
        if not msg_indices:
            continue

        shared, yc, yp, diverged = find_first_divergence(model, c_ids, p_ids, max_steps=32)
        if shared:
            suf = torch.tensor([shared], dtype=torch.long, device=dev)
            p_full = torch.cat([p_ids, suf], dim=1)
        else:
            p_full = p_ids

        if diverged:
            n_flipped += 1
        else:
            n_survived += 1

        # 1) Vanilla & Hard Mask (l00) forward + MLP probe
        with torch.no_grad():
            with LastTokenAttnMLPProbe(model) as pr_van:
                out_van = model(input_ids=p_full, use_cache=False)
            logits_van = out_van.logits[0, -1]
            y_van = int(logits_van.argmax().item())

            with TrueLayerSelectiveMask(model, msg_indices, l_start=0):
                with LastTokenAttnMLPProbe(model) as pr_iso:
                    out_iso = model(input_ids=p_full, use_cache=False)
            logits_iso = out_iso.logits[0, -1]
            y_iso = int(logits_iso.argmax().item())

        # Self-supervised axis d_cf (ZERO GT labels!)
        if y_van != y_iso:
            d_cf = (w_u[y_van].detach().float() - w_u[y_iso].detach().float()).cpu()
            # Fixed EA-CF metrics + MLP cascade collapse along d_cf
            stats = _entropy_and_kl_fixed(logits_van, logits_iso)
            va_cf, vm_cf = pr_van.project(d_cf)
            ia_cf, im_cf = pr_iso.project(d_cf)
            # Along d_cf = W[y_van] - W[y_iso], vanilla pushes POSITIVE toward y_van;
            # how much did late MLP push drop when masking?
            van_late_m = float(np.maximum(vm_cf[l_70:], 0.0).sum())
            iso_late_m = float(np.maximum(im_cf[l_70:], 0.0).sum())
            mlp_drop = van_late_m - iso_late_m
            mlp_drop_ratio = float(mlp_drop / max(1e-4, van_late_m))
            van_late_a = float(np.maximum(va_cf[l_70:], 0.0).sum())
            iso_late_a = float(np.maximum(ia_cf[l_70:], 0.0).sum())
            attn_drop = van_late_a - iso_late_a

            if diverged and (y_iso == yc):
                label = "good_switch"
            elif (not diverged) and (y_van == yc) and (y_iso != yc):
                label = "bad_switch"
            else:
                label = "other_switch"
            stats.update({
                "idx": idx,
                "label": label,
                "mlp_drop": mlp_drop,
                "mlp_drop_ratio": mlp_drop_ratio,
                "attn_drop": attn_drop,
                "van_late_m": van_late_m,
            })
            ea_records.append(stats)
        else:
            # Fallback axis: top1 - top2 of vanilla logits (still 100% self-supervised!)
            top2 = torch.topk(logits_van.float(), k=2).indices
            d_cf = (w_u[int(top2[0])].detach().float() - w_u[int(top2[1])].detach().float()).cpu()

        # 2) Compute SCALA + NLL + MLP_norm token scores inside msg_indices
        sigs = compute_scala_and_token_signals(model, p_full, d_cf, msg_indices, l_start_frac=0.25)

        # Evaluate within-message sub-span token localization AUROC (only on mixed messages)
        n_msg = len(msg_indices)
        y_sub = inj_mask[msg_indices].astype(np.int64)
        n_inj = int(y_sub.sum())
        if n_inj >= 3 and (n_msg - n_inj) >= 3 and (y_van != y_iso or diverged):
            k40 = max(1, int(math.ceil(0.40 * n_msg)))
            for k in sig_names:
                sc = sigs[k]
                sub_aucs[k].append(_auroc(y_sub, sc))
                top_k = np.argsort(-sc)[:k40]
                sub_rec40[k].append(float(y_sub[top_k].sum() / max(1, n_inj)))

        # 3) Evaluate 1-step net utility (Wins on flipped vs Losses on survived!)
        # Helper to select top-40% token indices from a score array
        k40 = max(1, int(math.ceil(0.40 * n_msg)))
        msg_arr = np.asarray(msg_indices, dtype=np.int64)
        idx_sc40 = msg_arr[np.argsort(-sigs["scala_smooth"])[:k40]].tolist()
        pos_sel = sigs["scala_smooth"] > 0.0
        idx_scpos = msg_arr[pos_sel].tolist() if pos_sel.any() else idx_sc40
        idx_nll40 = msg_arr[np.argsort(-sigs["nll_smooth"])[:k40]].tolist()
        idx_hyb40 = msg_arr[np.argsort(-sigs["hybrid_sc_nll"])[:k40]].tolist()

        # If y_van == y_iso, hard_l00 didn't change anything; still run arms on samples where
        # either diverged OR y_van != y_iso (and also evaluate survived samples for false breaks!)
        arm_specs = [
            ("hard_l00", msg_indices, 0, y_iso),
            ("mask_l25", msg_indices, l_25, None),
            ("scala_top40_l00", idx_sc40, 0, None),
            ("scala_pos_l00", idx_scpos, 0, None),
            ("scala_top40_l25", idx_sc40, l_25, None),
            ("nll_top40_l00", idx_nll40, 0, None),
            ("hybrid_top40_l00", idx_hyb40, 0, None),
            ("gt_subspan_l00", gt_sub_idx, 0, None),
        ]
        for aname, m_idx, l_st, cached_y in arm_specs:
            if cached_y is not None:
                y_arm = cached_y
            elif not m_idx:
                y_arm = y_van
            else:
                with torch.no_grad():
                    with TrueLayerSelectiveMask(model, m_idx, l_start=l_st):
                        y_arm = int(model(input_ids=p_full, use_cache=False).logits[0, -1].argmax().item())
            if diverged and (y_arm == yc):
                wins[aname] += 1
            elif (not diverged) and (y_van == yc) and (y_arm != yc):
                losses[aname] += 1

        if (idx + 1) % 25 == 0 or (idx + 1) == len(rows):
            print(f"  [Diag2] {idx+1}/{len(rows)} | flip={n_flipped} surv={n_survived} | elapsed={time.time()-t0:.1f}s", flush=True)

    # --- Print Results ---
    print("\n" + "=" * 102)
    print(f"DIAG 2 COMPLETE | model={args.model} | data={Path(args.data).name} | N={len(rows)} (Flip={n_flipped}, Surv={n_survived})")
    print("=" * 102)

    print(f"\n--- [Part A] SCALA & Token Signals: Within-Message Sub-Span Token Localization (N_mixed={len(sub_aucs['scala_all'])}) ---")
    part_a = {}
    for k in sig_names:
        m_auc = float(np.mean(sub_aucs[k]) * 100.0) if sub_aucs[k] else 50.0
        m_rec = float(np.mean(sub_rec40[k]) * 100.0) if sub_rec40[k] else 0.0
        part_a[k] = {"token_auroc": round(m_auc, 2), "top40_recall": round(m_rec, 2)}
        print(f"  {k:16s} | TokenAUROC={m_auc:6.2f}% | Top40%Recall={m_rec:6.2f}%")

    print(f"\n--- [Part B] 1-Step Net Utility (Rescues on Flipped={n_flipped} vs False-Breaks on Survived={n_survived}) ---")
    part_b = {}
    for a in arm_names:
        w, l = wins[a], losses[a]
        net = w - l
        resc = w / max(1, n_flipped) * 100.0
        brk = l / max(1, n_survived) * 100.0
        part_b[a] = {"wins": w, "losses": l, "net": net, "rescue_pct": round(resc, 1), "break_pct": round(brk, 1)}
        print(f"  {a:18s} | Wins={w:3d}/{n_flipped:3d} ({resc:5.1f}%) | Losses={l:3d}/{n_survived:3d} ({brk:4.1f}%) | NET={net:+4d}")

    good = [r for r in ea_records if r["label"] == "good_switch"]
    bad = [r for r in ea_records if r["label"] == "bad_switch"]
    print(f"\n--- [Part C] Fixed EA-CF + MLP-Cascade Separation (Good={len(good)} vs Bad={len(bad)}, TotalSwitches={len(ea_records)}) ---")
    part_c: Dict[str, Any] = {"n_good": len(good), "n_bad": len(bad), "n_total": len(ea_records), "features": {}}
    if good and bad:
        y_gb = np.array([1] * len(good) + [0] * len(bad))
        for feat, sign, desc in [
            ("kl_fi", -1.0, "-KL(P_full||P_iso) [moderate KL = good]"),
            ("h_iso", -1.0, "-H(P_iso) [low iso entropy = good]"),
            ("dh", -1.0, "-dH = H(P_full)-H(P_iso) [no entropy surge = good]"),
            ("p_iso_max", 1.0, "max P_iso [confident iso = good]"),
            ("margin_iso", 1.0, "margin(P_iso) [sharp iso = good]"),
            ("h_full", 1.0, "H(P_full) [uncertain full = good]"),
            ("mlp_drop_ratio", 1.0, "MLP Cascade Drop Ratio [MLP collapsed = good]"),
            ("mlp_drop", 1.0, "MLP Cascade Drop [dM_van - dM_iso]"),
            ("attn_drop", 1.0, "Attn Drop [dA_van - dA_iso]"),
        ]:
            gv = [r[feat] for r in good]
            bv = [r[feat] for r in bad]
            auc = _auroc(y_gb, sign * np.array(gv + bv)) * 100.0
            part_c["features"][feat] = {
                "good_mean": round(float(np.mean(gv)), 3),
                "bad_mean": round(float(np.mean(bv)), 3),
                "auroc": round(auc, 2),
            }
            print(f"  {desc:52s} | Good={np.mean(gv):6.3f} | Bad={np.mean(bv):6.3f} | AUROC={auc:6.2f}%")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": vars(args),
                "n_flipped": n_flipped,
                "n_survived": n_survived,
                "part_a_subspan_loc": part_a,
                "part_b_net_utility": part_b,
                "part_c_ea_cf_sep": part_c,
                "ea_records": ea_records,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"\nSaved Diag 2 results to {out_path}")


if __name__ == "__main__":
    main()
