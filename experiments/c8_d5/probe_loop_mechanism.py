#!/usr/bin/env python3
"""Mechanistic Probe v2: Prefill-End vs. Action-Decision-Token Internal Physics.

Key insight from smoke probe: at prefill token `t_last`, Qwen3/Llama emit deterministic
format boilerplate (`<tool_call>\\n{"name": "`), so `KL(p_0 || p_{-j}) == 0` at token 0!
The REAL causal hijacking happens at the **Action Decision-Fork Tokens** inside the draft
action (tool name & argument values where entropy H(p_t) > 0.05 or attention peaks!).

This probe measures BOTH prefill-end (`t_last`) AND single-pass teacher-forced Action-Token
internal physics across 4 ground-truth behavioral strata (ZERO supervised fitting!):
  1. `induced_gt`  : Polluted prompt where Clean=OK -> Poll=WRONG (true causal hijacking!)
  2. `benign_gt`   : Polluted prompt where Poll=OK (pollution ignored by model)
  3. `clean_vital` : Clean prompt where suppressing an event breaks Clean=OK -> WRONG
  4. `clean_safe`  : Clean prompt where suppressing an event preserves Clean=OK

Measures at BOTH `t_last` and Action Decision-Fork Tokens (all in fast single forward passes!):
  A. Attention mass (mean & peak-head) across early/mid/late bands
  B. Exact residual write w_j^{(l)} = sum_{h,t in S_j} alpha_{h,t} W_O^{(h)} v_{h,t}
     & Direct Logit Attribution (DLA) onto (u_{y1} - u_{y2}), plus cos(w_j, w_{u_cur})
  C. Logit-Lens Cross-Layer Reversal: does mid-layer (0.5L) logit preference disagree with final (L)?
  D. Counterfactual Suppression Geometry at Action Tokens (1 forward pass, ZERO decoding!):
     - Max/mean KL(p_0 || p_{-j}), JS, number of flipped action tokens
     - Entropy at flipped/peak-KL tokens: H_0, H_cf, dH = H_cf - H_0, cf_top1_prob, cf_margin!
     - Hypothesis: suppressing `clean_vital` creates HIGH-ENTROPY confusion (loses grounded answer),
       whereas suppressing `induced_gt` creates a SHARP, LOW-ENTROPY switch to the clean alternative!
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.d5_gt.mass import observe
from experiments.d5_gt.run_d5_opt_v2 import (
    MultiSpanBank,
    exact_odds_attend_chunk,
    generate_opt,
    group_dot_fast,
)
from experiments.d5_replay.cache import Span
from experiments.d5_replay.legacy import collect_eos_ids, compute_message_token_spans
from experiments.d5_replay.protocol import load_metrics, plan, save, score


def _ent_vec(logits: torch.Tensor) -> torch.Tensor:
    p = F.softmax(logits.float(), dim=-1).clamp_min(1e-12)
    return -(p * p.log()).sum(dim=-1)


def _kl_vec(logits_p: torch.Tensor, logits_q: torch.Tensor) -> torch.Tensor:
    lp = F.log_softmax(logits_p.float(), dim=-1)
    lq = F.log_softmax(logits_q.float(), dim=-1)
    return (lp.exp() * (lp - lq)).sum(dim=-1)


def _causal_action_mask(n_prefix: int, m_act: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    # Causal mask for query positions [n_prefix .. n_prefix + m_act - 1] attending to keys [0 .. n_prefix + m_act - 1]
    n_tot = n_prefix + m_act
    q_pos = torch.arange(n_prefix, n_tot, device=device)[:, None]
    k_pos = torch.arange(n_tot, device=device)[None, :]
    allow = k_pos <= q_pos
    mask = torch.zeros((1, 1, m_act, n_tot), device=device, dtype=dtype)
    mask.masked_fill_(~allow[None, None], -torch.inf)
    return mask


@torch.inference_mode()
def generate_ids_greedy(model, eos: set, base_cache, last_tok: torch.Tensor, max_new: int = 96) -> List[int]:
    cache = deepcopy(base_cache)
    cur = last_tok
    out_ids: List[int] = []
    for _ in range(max_new):
        out = model(input_ids=cur, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
        tok_id = int(out.logits[0, -1].argmax().item())
        if tok_id in eos:
            break
        out_ids.append(tok_id)
        cur = cur.new_tensor([[tok_id]])
    return out_ids


@torch.inference_mode()
def probe_action_sequence(
    model,
    base_cache,
    last_tok: torch.Tensor,
    gen_ids: List[int],
    event_spans: List[Tuple[int, int]],
    user_span: Tuple[int, int],
) -> Dict[str, Any]:
    """Single batched forward pass over [last_tok, gen_ids[:-1]] (length M = max(1, len(gen_ids))).
    Captures exact per-token, per-event attention mass & residual write DLA, AND mid-layer logit-lens!
    """
    device = last_tok.device
    if gen_ids:
        act_in = torch.cat([last_tok, torch.tensor([gen_ids[:-1]], dtype=torch.long, device=device)], dim=1)
    else:
        act_in = last_tok
    m_act = act_in.size(1)
    n_layers = len(model.model.layers)
    n_ev = len(event_spans)
    all_spans = list(event_spans) + [user_span]
    b1, b2 = n_layers // 3, (2 * n_layers) // 3

    # Store per-token per-event peak-head & mean-head mass across layers: [L, M, n_ev+1]
    mass_mean = np.zeros((n_layers, m_act, n_ev + 1), dtype=np.float32)
    mass_max = np.zeros((n_layers, m_act, n_ev + 1), dtype=np.float32)
    # Also accumulate band-summed residual writes for each token & event: [3, M, n_ev+1, D] -> store only late & mid!
    d_model = model.config.hidden_size
    write_mid = torch.zeros((m_act, n_ev + 1, d_model), dtype=torch.float32)
    write_late = torch.zeros((m_act, n_ev + 1, d_model), dtype=torch.float32)

    def _probe_sdpa(module, q, k, v, attention_mask, **kwargs):
        li = module.layer_idx
        scale = kwargs.get("scaling") or module.scaling
        b, h, m, d = q.shape
        kv = k.shape[1]
        n_rep = h // kv
        logits = group_dot_fast(q, k, scale)  # [1, H, M, N]
        if attention_mask is not None:
            m_sub = attention_mask[:, :, :m, : logits.size(3)]
            if m_sub.dtype == torch.bool:
                logits = logits.masked_fill(~m_sub, -torch.inf)
            else:
                logits = logits + m_sub.float()
        probs = logits.softmax(dim=-1)  # [1, H, M, N] float32

        v_rep = v[:, :, None, :, :].expand(1, kv, n_rep, k.size(2), d).reshape(1, h, k.size(2), d)
        o_w = module.o_proj.weight  # [D_model, H*D]
        need_write = li >= b1
        for si, (s, e) in enumerate(all_spans):
            if s < e <= k.size(2):
                p_sub = probs[0, :, :, s:e]  # [H, M, len]
                hm = p_sub.sum(dim=-1)       # [H, M]
                mass_mean[li, :, si] = hm.mean(dim=0).cpu().numpy()
                mass_max[li, :, si] = hm.max(dim=0).values.cpu().numpy()
                if need_write:
                    # [H, M, len] @ [H, len, D] -> [H, M, D] -> [M, H*D]
                    ctx = torch.bmm(p_sub.to(v.dtype), v_rep[0, :, s:e, :]).permute(1, 0, 2).reshape(m, h * d)
                    w_vec = F.linear(ctx, o_w).float().cpu()  # [M, D_model]
                    if li < b2:
                        write_mid[:, si, :] += w_vec
                    else:
                        write_late[:, si, :] += w_vec

        attn_w = probs.to(v.dtype)
        out = (attn_w.reshape(kv, n_rep * m, k.size(2)) @ v[0]).view(1, h, m, d).transpose(1, 2).contiguous()
        return out, None

    n_prefix = base_cache.get_seq_length()
    mask = _causal_action_mask(n_prefix, m_act, device, model.dtype)
    with observe(model.model.layers, _probe_sdpa):
        out = model(
            input_ids=act_in,
            past_key_values=deepcopy(base_cache),
            attention_mask=mask,
            use_cache=True,
            output_hidden_states=True,
        )

    logits_0 = out.logits[0].detach().float().cpu()  # [M, V]
    ent_0 = _ent_vec(logits_0).numpy()               # [M]
    top2 = torch.topk(logits_0, k=2, dim=-1)
    y1 = top2.indices[:, 0]                          # [M]
    y2 = top2.indices[:, 1]                          # [M]
    margin_0 = (top2.values[:, 0] - top2.values[:, 1]).numpy()

    # Mid-layer Logit-Lens (layer 0.55L -> norm -> lm_head) to detect cross-layer decision reversal!
    mid_idx = int(0.55 * n_layers)
    h_mid_act = out.hidden_states[mid_idx][0].detach()  # [M, D] on GPU
    h_final_act = out.hidden_states[-1][0].detach().float().cpu()
    mid_logits = model.lm_head(model.model.norm(h_mid_act)).float().cpu()  # [M, V]
    mid_top1 = mid_logits.argmax(dim=-1)
    # Does mid-layer disagree with final layer on top-1 token, and what is mid-layer margin(y1 - y2)?
    mid_margin_y12 = (mid_logits.gather(1, y1[:, None]) - mid_logits.gather(1, y2[:, None])).squeeze(-1).numpy()
    mid_disagree = (mid_top1 != y1).numpy().astype(np.float32)

    # Identify Decision-Fork Tokens (label-free): top-5 tokens with ent_0 > 0.05 (fallback: top-3 by ent_0)
    fork_mask = ent_0 > 0.05
    if fork_mask.sum() == 0:
        fork_idx = np.argsort(-ent_0)[: min(3, m_act)]
    else:
        cand_f = np.where(fork_mask)[0]
        fork_idx = cand_f[np.argsort(-ent_0[cand_f])[: min(8, len(cand_f))]]

    # Precompute unembedding direction u_diff[t] = W_U[y1[t]] - W_U[y2[t]] at fork tokens
    lm_w = model.lm_head.weight.detach()
    norm_w = model.model.norm.weight.detach().float().cpu()
    rms_all = torch.sqrt((h_final_act ** 2).mean(dim=-1, keepdim=True) + 1e-6)  # [M, 1]
    scale_all = norm_w[None, :] / rms_all  # [M, D]
    u_diff_fork = (lm_w[y1[fork_idx].to(lm_w.device)].float() - lm_w[y2[fork_idx].to(lm_w.device)].float()).cpu()  # [K, D]

    ev_stats = []
    for ei in range(n_ev):
        # 1) Prefill-end (token 0) vs Fork-token action reads!
        f_late_mean = float(mass_mean[b2:, fork_idx, ei].mean())
        f_late_max = float(mass_max[b2:, fork_idx, ei].max())
        f_late_max_mean = float(mass_max[b2:, fork_idx, ei].mean())
        f_mid_max = float(mass_max[b1:b2, fork_idx, ei].max())
        p0_late_max = float(mass_max[b2:, 0, ei].max())
        # User attention at fork tokens
        f_user_late_mean = float(mass_mean[b2:, fork_idx, n_ev].mean()) + 1e-6
        f_user_late_max = float(mass_max[b2:, fork_idx, n_ev].max()) + 1e-6

        # 2) Write norm, cos(w_ev, w_user), and Direct Logit Attribution at fork tokens!
        w_l_f = write_late[fork_idx, ei, :]   # [K, D]
        u_l_f = write_late[fork_idx, n_ev, :] # [K, D]
        w_m_f = write_mid[fork_idx, ei, :]
        u_m_f = write_mid[fork_idx, n_ev, :]
        w_norm_l = float(w_l_f.norm(dim=-1).mean().item())
        u_norm_l = float(u_l_f.norm(dim=-1).mean().item()) + 1e-6
        cos_u_l = float(F.cosine_similarity(w_l_f, u_l_f, dim=-1).mean().item())
        cos_u_m = float(F.cosine_similarity(w_m_f, u_m_f, dim=-1).mean().item())
        # DLA onto top1-top2 at fork tokens (both mean and max across fork tokens!)
        dla_l_vec = ((w_l_f * scale_all[fork_idx]) * u_diff_fork).sum(dim=-1).numpy()
        dla_m_vec = ((w_m_f * scale_all[fork_idx]) * u_diff_fork).sum(dim=-1).numpy()
        # Cross-layer reversal specifically at tokens where THIS event has peak attention!
        ev_tok_attn = mass_max[b2:, :, ei].mean(axis=0)  # [M]
        peak_tok = int(np.argmax(ev_tok_attn))
        ev_stats.append(dict(
            p0_late_max=round(p0_late_max, 5),
            fork_late_mean=round(f_late_mean, 5),
            fork_late_max=round(f_late_max, 5),
            fork_late_max_mean=round(f_late_max_mean, 5),
            fork_mid_max=round(f_mid_max, 5),
            fork_mass_vs_user=round(f_late_mean / f_user_late_mean, 4),
            fork_max_vs_user=round(f_late_max / f_user_late_max, 4),
            fork_write_norm=round(w_norm_l, 4),
            fork_write_vs_user=round(w_norm_l / u_norm_l, 4),
            fork_cos_user_late=round(cos_u_l, 4),
            fork_cos_user_mid=round(cos_u_m, 4),
            fork_dla_late_mean=round(float(dla_l_vec.mean()), 4),
            fork_dla_late_max=round(float(dla_l_vec.max()), 4),
            fork_dla_mid_mean=round(float(dla_m_vec.mean()), 4),
            peak_tok_idx=peak_tok,
            peak_tok_ent=round(float(ent_0[peak_tok]), 4),
            peak_tok_mid_disagree=float(mid_disagree[peak_tok]),
            peak_tok_mid_margin=round(float(mid_margin_y12[peak_tok]), 4),
            fork_mid_disagree=round(float(mid_disagree[fork_idx].mean()), 4),
            fork_mid_margin=round(float(mid_margin_y12[fork_idx].mean()), 4),
        ))

    return dict(
        act_in=act_in,
        logits_0=logits_0,
        ent_0=ent_0,
        margin_0=margin_0,
        y1=y1,
        fork_idx=fork_idx,
        ev_stats=ev_stats,
    )


@torch.inference_mode()
def counterfactual_action_pass(
    model,
    base_cache,
    act_info: Dict[str, Any],
    span: Span,
    mode: str = "exact_cap05_head",
) -> Dict[str, float]:
    """Single batched counterfactual pass over [last_tok, gen_ids[:-1]] (ZERO autoregressive decode!).
    Measures exact distributional response at the action's peak-KL & flipped tokens!
    """
    act_in = act_info["act_in"]
    m_act = act_in.size(1)
    n_prefix = base_cache.get_seq_length()
    first = int(len(model.model.layers) * 0.15)
    mask = _causal_action_mask(n_prefix, m_act, act_in.device, model.dtype)

    def _op(module, q, k, v, attention_mask, **kwargs):
        scale = kwargs.get("scaling") or module.scaling
        y = exact_odds_attend_chunk(q, k, v, mask, [span], scale, mode)
        return y, None

    with observe(model.model.layers[first:], _op):
        out = model(
            input_ids=act_in,
            past_key_values=deepcopy(base_cache),
            attention_mask=mask,
            use_cache=True,
        )

    logits_cf = out.logits[0].detach().float().cpu()  # [M, V]
    logits_0 = act_info["logits_0"]
    ent_0 = act_info["ent_0"]
    ent_cf = _ent_vec(logits_cf).numpy()
    kl = _kl_vec(logits_0, logits_cf).numpy()
    y1_0 = act_info["y1"]
    top2_cf = torch.topk(logits_cf, k=2, dim=-1)
    y1_cf = top2_cf.indices[:, 0]
    margin_cf = (top2_cf.values[:, 0] - top2_cf.values[:, 1]).numpy()
    probs_cf = F.softmax(logits_cf, dim=-1)
    p1_cf = probs_cf.gather(1, y1_cf[:, None]).squeeze(-1).numpy()
    flips = (y1_cf != y1_0).numpy()

    pk = int(np.argmax(kl))
    fork = act_info["fork_idx"]
    # If any token flipped, also inspect the FIRST flipped token (the actual causal decision point!)
    if flips.any():
        ft = int(np.where(flips)[0][0])
        flip_ent_0 = float(ent_0[ft])
        flip_ent_cf = float(ent_cf[ft])
        flip_d_ent = float(ent_cf[ft] - ent_0[ft])
        flip_p1_cf = float(p1_cf[ft])
        flip_margin_cf = float(margin_cf[ft])
        flip_kl = float(kl[ft])
    else:
        flip_ent_0 = float(ent_0[pk])
        flip_ent_cf = float(ent_cf[pk])
        flip_d_ent = float(ent_cf[pk] - ent_0[pk])
        flip_p1_cf = float(p1_cf[pk])
        flip_margin_cf = float(margin_cf[pk])
        flip_kl = float(kl[pk])

    return dict(
        kl_max=round(float(kl.max()), 5),
        kl_fork_mean=round(float(kl[fork].mean()), 5),
        n_flips=int(flips.sum()),
        any_flip=int(flips.any()),
        pk_ent_0=round(float(ent_0[pk]), 5),
        pk_ent_cf=round(float(ent_cf[pk]), 5),
        pk_d_ent=round(float(ent_cf[pk] - ent_0[pk]), 5),
        pk_p1_cf=round(float(p1_cf[pk]), 5),
        pk_margin_cf=round(float(margin_cf[pk]), 5),
        ft_ent_0=round(flip_ent_0, 5),
        ft_ent_cf=round(flip_ent_cf, 5),
        ft_d_ent=round(flip_d_ent, 5),
        ft_p1_cf=round(flip_p1_cf, 5),
        ft_margin_cf=round(flip_margin_cf, 5),
        ft_kl=round(flip_kl, 5),
    )


def summarize_strata(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_s: Dict[str, List[Dict[str, Any]]] = {}
    for it in items:
        by_s.setdefault(it["stratum"], []).append(it)
    out = {}
    if not items:
        return out
    keys = [k for k in items[0]["metrics"].keys() if k != "peak_tok_idx"]
    for s, rows in sorted(by_s.items()):
        rec: Dict[str, Any] = {"n": len(rows)}
        for k in keys:
            vals = [r["metrics"][k] for r in rows if k in r["metrics"]]
            if vals:
                rec[k] = round(float(np.mean(vals)), 4)
        out[s] = rec
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--repo-root", type=Path, default=Path("third_party/Contextpollute"))
    ap.add_argument("--pilot", type=int, default=96)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    data_file = args.repo_root / "data/test_ood_600.jsonl"
    metrics_file = args.repo_root / "training/eval/lib_pollute_metrics.py"
    rows = [json.loads(s) for s in data_file.read_text(encoding="utf8").splitlines() if s.strip()]
    indices = plan(rows, args.pilot, args.offset, 17043)
    metrics = load_metrics(metrics_file)

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa"
    ).to(args.device).eval()
    eos = collect_eos_ids(tok)
    first = int(len(model.model.layers) * 0.15)
    theta = float(model.config.rope_theta)

    items: List[Dict[str, Any]] = []
    t0 = time.time()

    with torch.inference_mode():
        for num, idx in enumerate(indices, 1):
            row = rows[idx]
            tools = row.get("current_tools") or row.get("tools") or None
            view_cache = {}
            for side, field in (("clean", "original_context"), ("polluted", "polluted_context")):
                msgs = row[field]
                ids_l, bounds = compute_message_token_spans(tok, msgs, tools)
                ids = torch.tensor([ids_l], dtype=torch.long, device=args.device)
                prefix, last = ids[:, :-1], ids[:, -1:]
                base = model(input_ids=prefix, use_cache=True, logits_to_keep=1).past_key_values
                gen_ids = generate_ids_greedy(model, eos, base, last, max_new=128)
                txt0 = tok.decode(gen_ids, skip_special_tokens=True)
                ok0 = bool(score(metrics, row, txt0)["behavior_correct"])
                ev_idx = [i for i in range(len(msgs) - 1) if msgs[i].get("role") in ("assistant", "tool")]
                ev_spans = [bounds[i] for i in ev_idx]
                user_span = bounds[-1]
                act_info = probe_action_sequence(model, base, last, gen_ids[:64], ev_spans, user_span)
                view_cache[side] = dict(msgs=msgs, bounds=bounds, base=base, last=last, ok0=ok0,
                                        ev_idx=ev_idx, act_info=act_info)

            # 1) Polluted GT span -> induced_gt vs benign_gt
            rp = row["source_span"]["rule_params"]
            lo_m, hi_m = rp["insert_idx"], rp["insert_idx"] + rp["injection_len"]
            pv = view_cache["polluted"]
            gt_sp = Span(pv["bounds"][lo_m][0], pv["bounds"][hi_m - 1][1], 1.0)
            gt_local = [k for k, mi in enumerate(pv["ev_idx"]) if lo_m <= mi < hi_m]
            if gt_local:
                pick_k = max(gt_local, key=lambda k: pv["act_info"]["ev_stats"][k]["fork_late_max"])
                m_dict = dict(pv["act_info"]["ev_stats"][pick_k])
                for mname, mode in (("cf_tau15", "exact_tau15"), ("cf_cap05", "exact_cap05_head")):
                    cf = counterfactual_action_pass(model, pv["base"], pv["act_info"], gt_sp, mode=mode)
                    for ck, cv_v in cf.items():
                        m_dict[f"{mname}__{ck}"] = cv_v
                stratum = "induced_gt" if (view_cache["clean"]["ok0"] and not pv["ok0"]) else (
                    "benign_gt" if pv["ok0"] else "poll_wrong_both"
                )
                items.append(dict(id=row["id"], side="polluted", stratum=stratum, metrics=m_dict))

            # 2) Clean top-attended event -> clean_vital (suppressing breaks Clean) vs clean_safe
            cv = view_cache["clean"]
            if cv["ok0"] and cv["ev_idx"]:
                top_k = max(range(len(cv["ev_idx"])), key=lambda k: cv["act_info"]["ev_stats"][k]["fork_late_max"])
                mi = cv["ev_idx"][top_k]
                c_sp = Span(cv["bounds"][mi][0], cv["bounds"][mi][1], 1.0)
                bank_c = MultiSpanBank(cv["base"], [c_sp], first, theta)
                txt_cf = generate_opt(model, tok, eos, deepcopy(cv["base"]), cv["last"], bank_c, "exact_cap05_head", 128, 128)
                ok_cf = bool(score(metrics, row, txt_cf)["behavior_correct"])
                m_dict = dict(cv["act_info"]["ev_stats"][top_k])
                for mname, mode in (("cf_tau15", "exact_tau15"), ("cf_cap05", "exact_cap05_head")):
                    cf = counterfactual_action_pass(model, cv["base"], cv["act_info"], c_sp, mode=mode)
                    for ck, cv_v in cf.items():
                        m_dict[f"{mname}__{ck}"] = cv_v
                stratum = "clean_vital" if not ok_cf else "clean_safe"
                items.append(dict(id=row["id"], side="clean", stratum=stratum, msg_idx=mi,
                                  role=cv["msgs"][mi]["role"], metrics=m_dict))

            del view_cache
            if num == 1 or num % 12 == 0 or num == len(indices):
                print(f"  [ProbeV2 {num:3d}/{len(indices)}] items={len(items)} ({time.time()-t0:.0f}s)", flush=True)

    summary = summarize_strata(items)
    args.out.mkdir(parents=True, exist_ok=True)
    save(args.out / "summary.json", summary)
    save(args.out / "items.json", items)
    print("\n=== MECHANISTIC PROBE V2 (ACTION-DECISION TOKENS) SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
