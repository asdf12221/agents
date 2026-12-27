#!/usr/bin/env python3
"""Targeted Mechanistic Microscopy on ALL critical cases of `c8_strict_tau15_in`:
  - All 52 induced pairs (rescued vs A1/A2/A3/A4 misses)
  - All 23 Polluted Rescues, 8 Polluted Harms, 4 Clean Harms, plus all Clean Triggered items.

Tests 4 first-principles mechanistic hypotheses WITHOUT tuning:
  H1 (Action Horizon Truncation): Did A3 exact-hit misses flip at t_ft >= 64 (truncated by gen0[:64])?
  H2 (Off-Policy Teacher-Forcing Shock): Did dH_ft <= 0 hold at the FIRST causal flip token t_ft,
     while argmax-KL t_pk landed AFTER t_ft on an off-policy hijacked prefix token (where dH_pk > 0)?
  H3 (Context Hydra Effect on Multi-Turn Blocks A2): When C8 Top-1 is suppressed on nGT=3 blocks,
     does attention redistribute onto sibling elevated turns, and does C8's own score profile reveal
     a contiguous elevated block?
  H4 (Harm Anatomy — 8 Polluted Harms + 4 Clean Harms vs 23 Rescues):
     Exact flipped token (`tok0 -> tok_cf`), `dH_ft` vs `dH_pk`, `H_0(t_ft)`, `H_cf(t_ft)`,
     `n_flips_cap05`, `p0(tok_cf)` (baseline probability of counterfactual token — latent competitor!),
     and attention redistribution / C8 turn scores!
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
import transformers

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.c8_d5.cohort import PATHS, jsonl, oracle, prepare
from experiments.c8_d5.detector import WEIGHTS, decisions, fit_c8, read_cache
from experiments.c8_d5.run_thermoloop import (
    _causal_action_mask,
    _ent_vec,
    _kl_vec,
    c8_ranked_turns,
    generate_ids_opt,
    get_atomic_candidate_turns,
)
from experiments.d5_gt.mass import observe
from experiments.d5_gt.run_d5_opt_v2 import MultiSpanBank, exact_odds_attend_chunk, group_dot_fast
from experiments.d5_replay.cache import Span
from experiments.d5_replay.legacy import collect_eos_ids
from experiments.d5_replay.protocol import save


def span_iou(a: Tuple[int, int], b: Tuple[int, int]) -> Tuple[float, float]:
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    la = max(1, a[1] - a[0])
    lb = max(1, b[1] - b[0])
    return inter / max(1, la + lb - inter), inter / lb


@torch.inference_mode()
def full_base_pass(model, base_cache, last_tok: torch.Tensor, gen_ids: List[int], turns: List[Tuple[List[int], Span]]) -> Dict[str, Any]:
    """Full-horizon (up to len(gen_ids), <=192) baseline pass capturing logits + late-layer per-turn attention."""
    device = last_tok.device
    if gen_ids:
        act_in = torch.cat([last_tok, torch.tensor([gen_ids[:-1]], dtype=torch.long, device=device)], dim=1)
    else:
        act_in = last_tok
    m_act = act_in.size(1)
    n_prefix = base_cache.get_seq_length()
    mask = _causal_action_mask(n_prefix, m_act, device, model.dtype)
    n_layers = len(model.model.layers)
    b2 = (2 * n_layers) // 3
    n_t = len(turns)
    # Record mean late-layer attention to each turn per action position [m_act, n_t]
    attn_base = torch.zeros((m_act, n_t), dtype=torch.float32)

    def _hook(module, q, k, v, attention_mask, **kwargs):
        scale = kwargs.get("scaling") or module.scaling
        b, h, m, d = q.shape
        kv = k.shape[1]
        logits = group_dot_fast(q, k, scale)
        if mask is not None:
            logits = logits + mask[:, :, :m, : logits.size(3)].float()
        probs = logits.softmax(dim=-1)
        for ti, (_, sp) in enumerate(turns):
            if sp.end <= k.size(2):
                attn_base[:, ti] += probs[0, :, :, sp.start : sp.end].sum(dim=-1).mean(dim=0).cpu()
        attn_w = probs.to(v.dtype)
        out = (attn_w.view(kv, (h // kv) * m, k.size(2)) @ v[0]).view(1, h, m, d).transpose(1, 2).contiguous()
        return out, None

    with observe(model.model.layers[b2:], _hook):
        out = model(input_ids=act_in, past_key_values=deepcopy(base_cache), attention_mask=mask, use_cache=True)
    attn_base /= max(1, n_layers - b2)
    logits_0 = out.logits[0].detach().float().cpu()
    probs_0 = F.softmax(logits_0, dim=-1)
    ent_0 = _ent_vec(logits_0).numpy()
    y1_0 = logits_0.argmax(dim=-1)
    return dict(act_in=act_in, mask=mask, logits_0=logits_0, probs_0=probs_0, ent_0=ent_0, y1_0=y1_0, attn_base=attn_base.numpy())


@torch.inference_mode()
def full_cf_audit(model, tok, base_cache, act_base: Dict[str, Any], spans: List[Span], first: int,
                  turns: List[Tuple[List[int], Span]], mode: str = "exact_tau15") -> Dict[str, Any]:
    """Full-horizon counterfactual audit measuring BOTH 64-tok and full-tok stats, t_ft vs t_pk,
    latent competitor probability p0(y_cf), margin shift, and late-layer attention redistribution."""
    act_in = act_base["act_in"]
    mask = act_base["mask"]
    n_layers = len(model.model.layers)
    b2 = (2 * n_layers) // 3
    n_t = len(turns)
    m_act = act_in.size(1)
    attn_cf = torch.zeros((m_act, n_t), dtype=torch.float32)

    def _op(module, q, k, v, attention_mask, **kwargs):
        li = module.layer_idx
        scale = kwargs.get("scaling") or module.scaling
        if li >= b2 and n_t > 0:
            # Compute adjusted probs to inspect Hydra attention redistribution!
            b, h, m, d = q.shape
            kv = k.shape[1]
            logits = group_dot_fast(q, k, scale)
            if mask is not None:
                logits = logits + mask[:, :, :m, : logits.size(3)].float()
            probs = logits.softmax(dim=-1)
            per_head = mode in ("exact_tau15_head", "exact_cap05_head")
            cap_mode = mode == "exact_cap05_head"
            for sp in spans:
                sl = slice(sp.start, sp.end)
                ev_mass = probs[..., sl].sum(dim=-1, keepdim=True)
                if not per_head:
                    ev_mass = ev_mass.mean(dim=1, keepdim=True)
                ev_mass = ev_mass.clamp(1e-6, 1.0 - 1e-5)
                if cap_mode:
                    eff_cap = 0.05
                    ratio = (eff_cap * (1.0 - ev_mass)) / ((1.0 - eff_cap) * ev_mass).clamp_min(1e-6)
                    bias = torch.where(ev_mass > eff_cap, torch.log(ratio.clamp(float(np.exp(-8.0)), 1.0)), torch.zeros_like(ev_mass))
                else:
                    tau = 0.15
                    ratio = (tau * (1.0 - ev_mass)) / (1.0 - tau * ev_mass).clamp_min(1e-6)
                    bias = torch.log(ratio.clamp(float(np.exp(-8.0)), tau))
                logits[..., sl] += bias
            probs_adj = logits.softmax(dim=-1)
            for ti, (_, sp) in enumerate(turns):
                if sp.end <= k.size(2):
                    attn_cf[:, ti] += probs_adj[0, :, :, sp.start : sp.end].sum(dim=-1).mean(dim=0).cpu()
            out = (probs_adj.to(v.dtype).view(kv, (h // kv) * m, k.size(2)) @ v[0]).view(1, h, m, d).transpose(1, 2).contiguous()
            return out, None
        y = exact_odds_attend_chunk(q, k, v, mask, spans, scale, mode)
        return y, None

    with observe(model.model.layers[first:], _op):
        out = model(input_ids=act_in, past_key_values=deepcopy(base_cache), attention_mask=mask, use_cache=True)
    attn_cf /= max(1, n_layers - b2)

    logits_cf = out.logits[0].detach().float().cpu()
    probs_cf = F.softmax(logits_cf, dim=-1)
    ent_0 = act_base["ent_0"]
    ent_cf = _ent_vec(logits_cf).numpy()
    kl = _kl_vec(act_base["logits_0"], logits_cf).numpy()
    y1_0 = act_base["y1_0"]
    y1_cf = logits_cf.argmax(dim=-1)
    flips = (y1_cf != y1_0).numpy()

    def _pack(sl_n: int) -> Dict[str, Any]:
        e0 = ent_0[:sl_n]
        ec = ent_cf[:sl_n]
        kv = kl[:sl_n]
        fl = flips[:sl_n]
        pk = int(np.argmax(kv))
        ft = int(np.where(fl)[0][0]) if fl.any() else pk
        t0_id = int(y1_0[ft].item())
        tc_id = int(y1_cf[ft].item())
        # Latent competitor probability: how much probability did the baseline ALREADY put on the flipped token?
        p0_of_cf = float(act_base["probs_0"][ft, tc_id].item())
        pcf_of_0 = float(probs_cf[ft, t0_id].item())
        # Top-2 margin at ft
        top2_0 = torch.topk(act_base["logits_0"][ft], 2).values
        top2_cf = torch.topk(logits_cf[ft], 2).values
        # Attention redistribution at ft: delta_attn for each turn
        d_attn_ft = (attn_cf[ft] - act_base["attn_base"][ft]).tolist() if n_t > 0 else []
        return dict(
            m_len=sl_n,
            any_flip=int(fl.any()),
            n_flips=int(fl.sum()),
            ft=ft,
            pk=pk,
            ft_eq_pk=int(ft == pk),
            tok0=tok.decode([t0_id]),
            tok_cf=tok.decode([tc_id]),
            kl_ft=round(float(kv[ft]), 4),
            kl_pk=round(float(kv[pk]), 4),
            H0_ft=round(float(e0[ft]), 4),
            Hcf_ft=round(float(ec[ft]), 4),
            dH_ft=round(float(ec[ft] - e0[ft]), 4),
            H0_pk=round(float(e0[pk]), 4),
            Hcf_pk=round(float(ec[pk]), 4),
            dH_pk=round(float(ec[pk] - e0[pk]), 4),
            p0_of_cf=round(p0_of_cf, 5),
            pcf_of_0=round(pcf_of_0, 5),
            margin0_ft=round(float((top2_0[0] - top2_0[1]).item()), 3),
            margincf_ft=round(float((top2_cf[0] - top2_cf[1]).item()), 3),
            d_attn_ft=[round(x, 4) for x in d_attn_ft],
        )

    return dict(
        win64=_pack(min(64, m_act)),
        full=_pack(m_act),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=("qwen3_1.7b", "qwen3_4b", "llama32_3b"), required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    root = ROOT
    cp_rows = jsonl(root / PATHS["cp"])
    cache_dir = root / "results/agentflow_traj/caches" / args.model
    bank = {"cp": read_cache(cache_dir / "cp.pt", args.model)}
    pack = fit_c8(bank, ["cp"], ["cp"], seed=42, device=args.device)
    c8_in = decisions(bank, "cp", pack)
    lookup = {r["uid"]: r for r in bank["cp"]["test"]}

    weights = (root / "models" / WEIGHTS[args.model]) if args.model.startswith("qwen") else (
        Path.home() / "icml2027/models" / WEIGHTS[args.model]
    )
    tok = transformers.AutoTokenizer.from_pretrained(weights, use_fast=True, local_files_only=True)

    short = {"qwen3_1.7b": "17b", "qwen3_4b": "4b", "llama32_3b": "llama32"}[args.model]
    batch_files = [
        ("pilot", root / f"outputs/thermov2-{short}-pilot/rows.json"),
        ("check", root / f"outputs/thermov2-{short}-check/rows.json"),
    ]

    # Collect critical items across pilot + check
    targets = []
    for batch, rpath in batch_files:
        rdata = json.loads(rpath.read_text(encoding="utf-8"))
        for rrec in rdata:
            vp = rrec["views"]["polluted"]["arms"]
            vc = rrec["views"]["clean"]["arms"]
            p0 = int(vp["vanilla"]["ok"])
            c0 = int(vc["vanilla"]["ok"])
            s15_p = int(vp["c8_strict_tau15_in"]["ok"])
            s15_p_tr = int(vp["c8_strict_tau15_in"]["triggered"])
            s15_c = int(vc["c8_strict_tau15_in"]["ok"])
            s15_c_tr = int(vc["c8_strict_tau15_in"]["triggered"])
            gt_ok = int(vp["gt_decode"]["ok"])
            is_ind = (c0 == 1 and p0 == 0)
            is_poll_harm = (p0 == 1 and s15_p == 0)
            is_poll_rescue = (p0 == 0 and s15_p == 1)
            is_clean_harm = (c0 == 1 and s15_c == 0)
            is_clean_trig = (s15_c_tr == 1)
            if is_ind or is_poll_harm or is_poll_rescue:
                targets.append((batch, "polluted", rrec, dict(
                    is_ind=is_ind, gt_ok=gt_ok, p0=p0, c0=c0, s15_ok=s15_p, s15_tr=s15_p_tr,
                    tag=("IND_RESC" if (is_ind and s15_p) else ("IND_MISS" if is_ind else ("POLL_HARM" if is_poll_harm else "NONIND_RESC")))
                )))
            if is_clean_harm or is_clean_trig:
                targets.append((batch, "clean", rrec, dict(
                    is_ind=False, gt_ok=0, p0=p0, c0=c0, s15_ok=s15_c, s15_tr=s15_c_tr,
                    tag=("CLEAN_HARM" if is_clean_harm else "CLEAN_TRIG_SAFE")
                )))

    print(f"[{args.model}] Inspecting {len(targets)} critical views across pilot+check...", flush=True)
    torch.manual_seed(17043)
    torch.set_float32_matmul_precision("highest")
    model = transformers.AutoModelForCausalLM.from_pretrained(
        weights, dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa"
    ).to(args.device).eval()
    eos = collect_eos_ids(tok)
    first = int(len(model.model.layers) * 0.15)
    theta = float(model.config.rope_theta)

    records_out = []
    t0 = time.time()
    with torch.inference_mode():
        for k_i, (batch, side, rrec, meta) in enumerate(targets, 1):
            uid = rrec["id"]
            row = cp_rows[rrec["index"]]
            hit = lookup.get(uid)
            p = prepare(tok, "cp", row, side, hit)
            toks = torch.tensor([p.tokens], device=args.device, dtype=torch.long)
            prefix, last = toks[:, :-1], toks[:, -1:]
            base = model(input_ids=prefix, use_cache=True, logits_to_keep=1).past_key_values
            turns = get_atomic_candidate_turns(p)
            bank0 = MultiSpanBank(base, [], first, theta)
            gen0 = generate_ids_opt(model, eos, base, last, bank0, "zero", max_new=192)
            txt0 = tok.decode(gen0, skip_special_tokens=True)
            act_base = full_base_pass(model, base, last, gen0, turns)

            pred = c8_in[uid][side] if hit is not None else None
            ranked, _, _ = c8_ranked_turns(p, turns, pred)
            ev_to_sc = {p.events[k]: float(pred["scores"][k]) for k in range(len(p.events))} if pred else {}
            # Scores of ALL turns in chronological order
            turn_chron_scores = [round(max(ev_to_sc.get(m, -1e9) for m in u_msgs), 3) for u_msgs, _ in turns]
            top1_ti = ranked[0] if ranked else -1
            top2_ti = ranked[1] if len(ranked) >= 2 else -1

            gt_info = None
            gt_turn_indices = []
            if side == "polluted":
                gt_a, gt_b, _ = oracle(row, p)
                gt_info = (gt_a, gt_b)
                for ti, (_, sp) in enumerate(turns):
                    iou, rec = span_iou((sp.start, sp.end), (gt_a, gt_b))
                    if iou > 0.05:
                        gt_turn_indices.append(ti)

            aud_top1_15 = full_cf_audit(model, tok, base, act_base, [turns[top1_ti][1]], first, turns, "exact_tau15") if top1_ti >= 0 else None
            aud_top1_05 = full_cf_audit(model, tok, base, act_base, [turns[top1_ti][1]], first, turns, "exact_cap05_head") if top1_ti >= 0 else None
            aud_top2_15 = full_cf_audit(model, tok, base, act_base, [turns[top2_ti][1]], first, turns, "exact_tau15") if top2_ti >= 0 else None
            aud_gt_15 = None
            if side == "polluted" and gt_info is not None and len(gt_turn_indices) > 1:
                aud_gt_15 = full_cf_audit(model, tok, base, act_base, [Span(gt_info[0], gt_info[1], 1.0)], first, turns, "exact_tau15")

            rec = dict(
                model=args.model, batch=batch, side=side, uid=uid, **meta,
                gen_len=len(gen0),
                n_turns=len(turns),
                top1_ti=top1_ti, top2_ti=top2_ti,
                gt_turn_indices=gt_turn_indices,
                turn_chron_scores=turn_chron_scores,
                c8_p=round(float(pred["p"]), 4) if pred else 1.0,
                c8_z=round(float(pred["score"]), 4) if pred else 0.0,
                aud_top1_15=aud_top1_15,
                aud_top1_05=aud_top1_05,
                aud_top2_15=aud_top2_15,
                aud_gt_15=aud_gt_15,
                txt0_preview=txt0[:220],
            )
            records_out.append(rec)
            del base
            if k_i % 15 == 0 or k_i == len(targets):
                print(f"  [{args.model}] {k_i}/{len(targets)} done ({time.time()-t0:.0f}s)", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    save(args.out, records_out)
    print(f"Saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
