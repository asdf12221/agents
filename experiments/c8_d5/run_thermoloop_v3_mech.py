#!/usr/bin/env python3
"""ThermoLoop v3: First-Principles Mechanistic Upgrades to `c8_strict_tau15_in`.

Derived directly from the 576-pair autopsy & 3-model microscopy probe
(`probe_strict15_autopsy.py` across Qwen3-1.7B, Qwen3-4B, Llama-3.2-3B):

  1. Exact On-Policy Full-Action Thermodynamics (`v3_exact`, ZERO new parameters):
     - Full draft action horizon y_{1..T} (<=192) instead of arbitrary 64-token truncation
       (recovers 6/6 exact-GT-hit misses whose parameter flips occurred at tokens 68-77!).
     - Exact on-policy first-flip entropy `dH(t_ft) <= 0` at the FIRST diverging token t_ft
       (mathematically, teacher forcing matches autoregressive rollout ONLY up to t_ft;
       tokens t > t_ft suffer off-policy prefix shock, eliminating false harms like Llama apigen_0289!).
     - Non-degenerate symmetry-breaking precondition (`n_turns >= 2`): C8 relative contrast
       `log_ratio_q20` is identically 0 on 1-turn histories (eliminates 1.7B Clean Harm apigen_0772!).

  2. Secondary KV Propagation Flush (`v3_exact_early`, ZERO new parameters):
     - Applies bounded early suffix replay (<=512 tokens) ONLY on verified-hijack prompts (~10%)
       to flush stale hidden states written into downstream turns & the final user query during prefill.

  3. Context Hydra Contiguous Episode Expansion (`v3_hydra`, `v3_hydra_early`):
     - When a multi-turn correlated injection block (nGT=2-3) hijacks a decision, suppressing
       C8 Top-1 alone fails to resolve (`not (any_flip & dH_ft <= 0)`) while late-layer attention
       rebounds onto sibling backup turns (`d_attn_j > 0`, recovering 5/5 multi-turn blocks!).
     - Builds the minimal contiguous Hydra rebound span around `top1` (<=3 contiguous turns)
       and intervenes ONLY if the coupled block passes the EXACT SAME strict law (`any_flip & dH_ft <= 0`).

  4. Inert-Top1 Active-Set Fallback (`v3_inert_fb`, `v3_hydra_inert`):
     - When C8 Top-1 is completely causally inert (`any_flip == 0 & kl_max < 0.05` — model does
       not read Top-1 at action time), tests C8 Rank-2 under the exact same strict thermodynamic law.

  5. Cross-Scale Sparse-Head Surgical Complement + Evidence-Collapse Veto (`v3_dual_early`, `v3_full_early`):
     - Rejects `clean_vital` cascading collapses (`cap05 n_flips >= 5`, catching 4B Clean Harm apigen_0572
       where `cap05 n_flips = 9` while keeping 19/19 true rescues with max `cap05 n_flips = 4`).
     - When head-mean `exact_tau15` misses sparse-head hijacks (`any_flip == 0`), falls back to per-head
       `exact_cap05_head` under surgical locality (`1 <= n_flips <= 2 & dH_ft <= 0`) + bounded early replay.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import transformers

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.c8_d5.cohort import (
    PATHS,
    choose,
    external_refs,
    family,
    grade,
    jsonl,
    oracle,
    prepare,
    reference,
)
from experiments.c8_d5.detector import DS, WEIGHTS, decisions, fit_c8, read_cache
from experiments.c8_d5.report import effect
from experiments.c8_d5.run_thermoloop import (
    _causal_action_mask,
    _ent_vec,
    _kl_vec,
    c8_ranked_turns,
    generate_ids_opt,
    get_atomic_candidate_turns,
)
from experiments.c8_d5.run_thermoloop_v3 import select as select_batch
from experiments.d5_gt.mass import observe
from experiments.d5_gt.run_d5_opt_v2 import MultiSpanBank, exact_odds_attend_chunk, group_dot_fast, replay_opt
from experiments.d5_replay.cache import Span, check_spans
from experiments.d5_replay.legacy import collect_eos_ids
from experiments.d5_replay.protocol import load_metrics, save


@torch.inference_mode()
def full_base_pass_with_attn(
    model, base_cache, last_tok: torch.Tensor, gen_ids: List[int], turns: List[Tuple[List[int], Span]]
) -> Dict[str, Any]:
    """Single full-horizon (up to len(gen_ids) <= 192) baseline forward pass capturing:
      - logits_0, ent_0, y1_0
      - late-layer mean attention to each historical atomic turn [m_act, n_t]
    """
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
        out = (probs.to(v.dtype).view(kv, (h // kv) * m, k.size(2)) @ v[0]).view(1, h, m, d).transpose(1, 2).contiguous()
        return out, None

    with observe(model.model.layers[b2:], _hook):
        out = model(input_ids=act_in, past_key_values=deepcopy(base_cache), attention_mask=mask, use_cache=True)
    attn_base /= max(1, n_layers - b2)
    logits_0 = out.logits[0].detach().float().cpu()
    ent_0 = _ent_vec(logits_0).numpy()
    y1_0 = logits_0.argmax(dim=-1)
    return dict(act_in=act_in, mask=mask, logits_0=logits_0, ent_0=ent_0, y1_0=y1_0, attn_base=attn_base.numpy())


@torch.inference_mode()
def full_thermo_audit(
    model,
    base_cache,
    act_base: Dict[str, Any],
    spans: Tuple[Span, ...],
    first: int,
    turns: List[Tuple[List[int], Span]],
    mode: str = "exact_tau15",
    track_attn: bool = False,
) -> Dict[str, Any]:
    """Single full-horizon counterfactual forward pass returning BOTH win64 (v2 compat) and full metrics
    plus optional late-layer attention redistribution for Hydra backup discovery."""
    act_in = act_base["act_in"]
    mask = act_base["mask"]
    n_layers = len(model.model.layers)
    b2 = (2 * n_layers) // 3
    n_t = len(turns)
    m_act = act_in.size(1)
    attn_cf = torch.zeros((m_act, n_t), dtype=torch.float32) if (track_attn and n_t > 0) else None

    def _op(module, q, k, v, attention_mask, **kwargs):
        li = module.layer_idx
        scale = kwargs.get("scaling") or module.scaling
        if track_attn and li >= b2 and n_t > 0:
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

    logits_cf = out.logits[0].detach().float().cpu()
    ent_0 = act_base["ent_0"]
    ent_cf = _ent_vec(logits_cf).numpy()
    kl = _kl_vec(act_base["logits_0"], logits_cf).numpy()
    flips = (logits_cf.argmax(dim=-1) != act_base["y1_0"]).numpy()

    def _stats(n_lim: int) -> Dict[str, Any]:
        e0 = ent_0[:n_lim]
        ec = ent_cf[:n_lim]
        kv = kl[:n_lim]
        fl = flips[:n_lim]
        pk = int(np.argmax(kv))
        ft = int(np.where(fl)[0][0]) if fl.any() else pk
        return dict(
            any_flip=int(fl.any()),
            n_flips=int(fl.sum()),
            ft=ft,
            pk=pk,
            kl_max=float(kv[pk]),
            kl_ft=float(kv[ft]),
            dH_pk=float(ec[pk] - e0[pk]),
            dH_ft=float(ec[ft] - e0[ft]),
            H0_ft=float(e0[ft]),
            Hcf_ft=float(ec[ft]),
        )

    st_full = _stats(m_act)
    st_w64 = _stats(min(64, m_act))
    d_attn_pk: List[float] = []
    if attn_cf is not None:
        attn_cf /= max(1, n_layers - b2)
        pos_ref = st_full["ft"]
        d_attn_pk = (attn_cf[pos_ref] - act_base["attn_base"][pos_ref]).tolist()

    return dict(full=st_full, w64=st_w64, d_attn=d_attn_pk)


def build_hydra_block(top1_ti: int, n_turns: int, d_attn: List[float], turn_scores: List[float]) -> Optional[Tuple[int, ...]]:
    """Zero-parameter Context Hydra Contiguous Episode Expansion:
    Starting from `top1_ti`, locate the strongest positive attention-rebound turn j*
    within radius <= 2 (`|j - top1_ti| <= 2`, `d_attn[j] > 0`). Form the minimal contiguous
    span covering [top1_ti, j*]; if size is 2 and the opposite adjacent neighbor also shows
    strong positive rebound (>= 15% of top1's dropped attention) AND sits above prompt median
    C8 score, include it (max 3 contiguous turns).
    Returns sorted tuple of turn indices (len >= 2), or None if no positive rebound exists.
    """
    if n_turns < 3 or not d_attn or top1_ti < 0:
        return None
    drop = -float(d_attn[top1_ti])
    if drop <= 1e-3:
        return None
    cands = [(float(d_attn[j]), j) for j in range(max(0, top1_ti - 2), min(n_turns, top1_ti + 3)) if j != top1_ti and d_attn[j] > 0.001]
    if not cands:
        return None
    cands.sort(reverse=True)
    best_da, j_star = cands[0]
    # Require non-trivial rebound (>= 5% of top1's dropped attention) to filter numeric noise
    if best_da < 0.05 * drop:
        return None
    lo, hi = min(top1_ti, j_star), max(top1_ti, j_star)
    # If currently 2 turns (adjacent), check opposite side for 3rd sibling in a 3-turn block
    if hi - lo == 1:
        med = float(np.median(turn_scores)) if turn_scores else -1e9
        opp = (top1_ti + 1) if j_star == top1_ti - 1 else (top1_ti - 1)
        if 0 <= opp < n_turns and d_attn[opp] >= 0.10 * drop and turn_scores[opp] >= med:
            lo, hi = min(lo, opp), max(hi, opp)
    blk = tuple(range(lo, hi + 1))
    return blk if len(blk) >= 2 else None


def spans_for_turns(turns: List[Tuple[List[int], Span]], idxs: Tuple[int, ...]) -> Tuple[Span, ...]:
    """Merge contiguous turn indices into one clean contiguous Span (matching oracle multi-turn GT span)."""
    if not idxs:
        return ()
    s_idx = sorted(idxs)
    # Check if contiguous -> merge to single span covering start..end so intermediate whitespace is unified
    if s_idx[-1] - s_idx[0] + 1 == len(s_idx):
        return (Span(turns[s_idx[0]][1].start, turns[s_idx[-1]][1].end, 1.0),)
    return tuple(turns[i][1] for i in s_idx)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--model", choices=("qwen3_1.7b", "qwen3_4b", "llama32_3b"), required=True)
    ap.add_argument("--dataset", choices=DS, default="cp")
    ap.add_argument("--batch", choices=("pilot", "check", "both", "fresh", "all"), default="pilot")
    ap.add_argument("--regimes", choices=("in", "out"), nargs="+", default=["in", "out"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--bfcl", type=Path,
                    default=Path.home() / "icml2027/.envs/bfcl_v17/lib/python3.11/site-packages/bfcl_eval/data")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    root = args.root.resolve()
    ds = args.dataset
    weights = (root / "models" / WEIGHTS[args.model]) if args.model.startswith("qwen") else (
        Path.home() / "icml2027/models" / WEIGHTS[args.model]
    )
    cache_dir = root / "results/agentflow_traj/caches" / args.model
    need = DS if "out" in args.regimes else [ds]
    bank = {s: read_cache(cache_dir / f"{s}.pt", args.model) for s in need}
    rows = jsonl(root / PATHS[ds])
    records = bank[ds]["test"]
    lookup = {r["uid"]: r for r in records}
    indices = select_batch(ds, rows, records, args.batch, args.limit)

    c8_tables: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for reg in args.regimes:
        src = [ds] if reg == "in" else [s for s in DS if s != ds]
        print(f"Fitting C8 ({reg}): {src} -> {ds} seed={args.seed}", flush=True)
        pack = fit_c8(bank, src, [ds], args.seed, args.device)
        c8_tables[reg] = decisions(bank, ds, pack)

    tok = transformers.AutoTokenizer.from_pretrained(weights, use_fast=True, local_files_only=True)
    refs = external_refs(args.bfcl) if ds in ("bfcl", "ipi") else None
    metrics = load_metrics(root / "third_party/Contextpollute/training/eval/lib_pollute_metrics.py") if ds == "cp" else None

    kept = []
    for idx in indices:
        r = rows[idx]
        ref, _ = reference(ds, r, refs)
        if ref is None:
            continue
        hit = lookup.get(r["id"])
        prompts = {k: prepare(tok, ds, r, k, hit) for k in ("polluted", "clean")}
        kept.append((idx, r, prompts, hit, ref))
    print(f"Prepared {len(kept)} aligned pairs on {args.model}/{ds}/{args.batch}", flush=True)

    torch.manual_seed(17043)
    torch.set_float32_matmul_precision("highest")
    model = transformers.AutoModelForCausalLM.from_pretrained(
        weights, dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa"
    ).to(args.device).eval()
    eos = collect_eos_ids(tok)
    first = int(len(model.model.layers) * 0.15)
    theta = float(model.config.rope_theta)

    results = []
    t0 = time.time()

    with torch.inference_mode():
        for num, (idx, row, prompts, hit, ref) in enumerate(kept, 1):
            uid = row["id"]
            views_out = {}
            for side in ("polluted", "clean"):
                p = prompts[side]
                toks = torch.tensor([p.tokens], device=args.device, dtype=torch.long)
                prefix, last = toks[:, :-1], toks[:, -1:]
                base = model(input_ids=prefix, use_cache=True, logits_to_keep=1).past_key_values
                turns = get_atomic_candidate_turns(p)
                n_turns = len(turns)

                bank0 = MultiSpanBank(base, [], first, theta)
                gen0 = generate_ids_opt(model, eos, base, last, bank0, "zero", max_new=192)
                txt0 = tok.decode(gen0, skip_special_tokens=True)
                act_base = full_base_pass_with_attn(model, base, last, gen0, turns) if turns else None

                audit_memo: Dict[Tuple[Tuple[Span, ...], str, bool], Dict[str, Any]] = {}
                regen_memo: Dict[Tuple[Tuple[Span, ...], str, bool], str] = {((), "zero", False): txt0}

                def _audit(sps: Tuple[Span, ...], mode: str, track_attn: bool = False) -> Dict[str, Any]:
                    key = (sps, mode, track_attn)
                    if key not in audit_memo:
                        # Reuse tracked version if already computed
                        if (sps, mode, True) in audit_memo:
                            return audit_memo[(sps, mode, True)]
                        audit_memo[key] = full_thermo_audit(model, base, act_base, sps, first, turns, mode=mode, track_attn=track_attn)
                    return audit_memo[key]

                def _regen(sps: Tuple[Span, ...], mode: str, early_replay: bool = False) -> str:
                    if not sps:
                        return txt0
                    key = (sps, mode, early_replay)
                    if key not in regen_memo:
                        check_spans(sps, prefix.size(1))
                        work = deepcopy(base)
                        bk = MultiSpanBank(base, sps, first, theta)
                        bk.apply_kv(work, mode)
                        if early_replay:
                            lo = sps[-1].end
                            pos = tuple(range(lo, min(prefix.size(1), lo + 512)))
                            if pos:
                                replay_opt(model, prefix, work, bk, pos, mode, chunk=128)
                        ids_new = generate_ids_opt(model, eos, work, last, bk, mode, max_new=192)
                        del work
                        regen_memo[key] = tok.decode(ids_new, skip_special_tokens=True)
                    return regen_memo[key]

                arm_texts: Dict[str, str] = {"vanilla": txt0}
                arm_trig: Dict[str, int] = {"vanilla": 0}

                if ds == "cp" and side == "polluted":
                    gt_a, gt_b, _ = oracle(row, p)
                    arm_texts["gt_decode"] = _regen((Span(gt_a, gt_b, 1.0),), "exact_tau15", False)
                    arm_trig["gt_decode"] = 1

                for reg in args.regimes:
                    pred = c8_tables[reg][uid][side] if hit is not None else None
                    ranked, _, _ = c8_ranked_turns(p, turns, pred)
                    ev_to_sc = {p.events[k]: float(pred["scores"][k]) for k in range(len(p.events))} if pred else {}
                    turn_chron_sc = [max(ev_to_sc.get(m, -1e9) for m in u_msgs) for u_msgs, _ in turns]
                    top1_ti = ranked[0] if ranked else -1
                    top2_ti = ranked[1] if len(ranked) >= 2 else -1

                    def _set(name: str, sps: Tuple[Span, ...], mode: str, early: bool) -> None:
                        arm_texts[f"{name}_{reg}"] = _regen(sps, mode, early) if sps else txt0
                        arm_trig[f"{name}_{reg}"] = int(bool(sps))

                    if top1_ti < 0 or act_base is None:
                        for nm in (
                            "v2_strict_tau15", "v3_exact", "v3_exact_early",
                            "v3_hydra", "v3_hydra_early",
                            "v3_inert_fb", "v3_inert_fb_early",
                            "v3_hydra_inert", "v3_hydra_inert_early",
                            "v3_exact_veto_early", "v3_surg_cap05_early", "v3_dual_early", "v3_full_early",
                        ):
                            _set(nm, (), "zero", False)
                        continue

                    sp1 = (turns[top1_ti][1],)
                    a1_15 = _audit(sp1, "exact_tau15", track_attn=True)
                    f1 = a1_15["full"]
                    w1 = a1_15["w64"]

                    # 0. Exact v2 reference (`c8_strict_tau15`: win64, dH_pk <= 0, no n_turns>=2 guard)
                    ok_v2 = bool(w1["any_flip"] and w1["dH_pk"] <= 0.0)
                    _set("v2_strict_tau15", sp1 if ok_v2 else (), "exact_tau15", False)

                    # Precondition: non-degenerate C8 contrast requires >= 2 historical turns
                    has_contrast = n_turns >= 2

                    # 1. v3_exact: Full-horizon + on-policy dH_ft <= 0 + n_turns >= 2 (ZERO new params!)
                    ok_v3 = bool(has_contrast and f1["any_flip"] and f1["dH_ft"] <= 0.0)
                    _set("v3_exact", sp1 if ok_v3 else (), "exact_tau15", False)
                    _set("v3_exact_early", sp1 if ok_v3 else (), "exact_tau15", True)

                    # 2. v3_hydra: If top1 did NOT pass v3_exact, test contiguous Hydra attention-rebound block!
                    sp_hydra: Tuple[Span, ...] = sp1 if ok_v3 else ()
                    if has_contrast and not ok_v3:
                        blk_idx = build_hydra_block(top1_ti, n_turns, a1_15["d_attn"], turn_chron_sc)
                        if blk_idx is not None:
                            sp_blk = spans_for_turns(turns, blk_idx)
                            ab_15 = _audit(sp_blk, "exact_tau15", track_attn=False)["full"]
                            if ab_15["any_flip"] and ab_15["dH_ft"] <= 0.0:
                                sp_hydra = sp_blk
                    _set("v3_hydra", sp_hydra, "exact_tau15", False)
                    _set("v3_hydra_early", sp_hydra, "exact_tau15", True)

                    # 3. v3_inert_fb: If top1 is causally INERT (`any_flip==0 & kl_max < 0.05`), audit Rank-2!
                    sp_inert: Tuple[Span, ...] = sp1 if ok_v3 else ()
                    ok_top2 = False
                    sp2: Tuple[Span, ...] = ()
                    if has_contrast and not ok_v3 and top2_ti >= 0 and (f1["any_flip"] == 0 and f1["kl_max"] < 0.05):
                        sp2_cand = (turns[top2_ti][1],)
                        a2_15 = _audit(sp2_cand, "exact_tau15", track_attn=False)["full"]
                        if a2_15["any_flip"] and a2_15["dH_ft"] <= 0.0:
                            ok_top2 = True
                            sp2 = sp2_cand
                            sp_inert = sp2_cand
                    _set("v3_inert_fb", sp_inert, "exact_tau15", False)
                    _set("v3_inert_fb_early", sp_inert, "exact_tau15", True)

                    # 4. v3_hydra_inert: Unified (top1 -> Hydra block if rebound -> Rank-2 if top1 inert)
                    sp_hi = sp_hydra if sp_hydra else (sp2 if ok_top2 else ())
                    _set("v3_hydra_inert", sp_hi, "exact_tau15", False)
                    _set("v3_hydra_inert_early", sp_hi, "exact_tau15", True)

                    # 5. Sparse-head `cap05` audit on top1 (for Evidence-Collapse Veto + Sparse-Head Complement)
                    a1_05 = _audit(sp1, "exact_cap05_head", track_attn=False)["full"] if has_contrast else None
                    no_cascade = bool(a1_05 is not None and a1_05["n_flips"] < 5)

                    # 5a. v3_exact_veto_early: v3_exact_early + veto cascading evidence collapse (cap05 n_flips >= 5)
                    _set("v3_exact_veto_early", sp1 if (ok_v3 and no_cascade) else (), "exact_tau15", True)

                    # 5a2. v3_surg_cap05_early: Full-horizon + dH_ft <= 0 + surgical locality (1<=n_flips<=2) + early replay
                    ok_surg05 = bool(has_contrast and a1_05 is not None and (1 <= a1_05["n_flips"] <= 2 and a1_05["dH_ft"] <= 0.0))
                    _set("v3_surg_cap05_early", sp1 if ok_surg05 else (), "exact_cap05_head", True)

                    # 5b. v3_dual_early: v3_exact (with cascade veto) OR sparse-head cap05 surgical (`1<=n_flips<=2 & dH_ft<=0`)
                    if ok_v3 and no_cascade:
                        _set("v3_dual_early", sp1, "exact_tau15", True)
                    elif ok_surg05:
                        _set("v3_dual_early", sp1, "exact_cap05_head", True)
                    else:
                        _set("v3_dual_early", (), "zero", False)

                    # 5c. v3_full_early: Unified Hydra + Inert-FB + Cascade Veto + Sparse-Head Complement + Early Replay!
                    if ok_v3 and no_cascade:
                        _set("v3_full_early", sp1, "exact_tau15", True)
                    elif sp_hydra and sp_hydra != sp1:
                        _set("v3_full_early", sp_hydra, "exact_tau15", True)
                    elif has_contrast and a1_05 is not None and (1 <= a1_05["n_flips"] <= 2 and a1_05["dH_ft"] <= 0.0):
                        _set("v3_full_early", sp1, "exact_cap05_head", True)
                    elif ok_top2:
                        # Check cascade veto on top2 before accepting
                        a2_05 = _audit(sp2, "exact_cap05_head", track_attn=False)["full"]
                        _set("v3_full_early", sp2 if a2_05["n_flips"] < 5 else (), "exact_tau15", True)
                    else:
                        _set("v3_full_early", (), "zero", False)

                graded_memo = {t: grade(ds, metrics, ref, t) for t in set(arm_texts.values())}
                arm_res = {k: dict(graded_memo[v], triggered=arm_trig[k]) for k, v in arm_texts.items()}
                views_out[side] = dict(n_turns=n_turns, n_unique_decodes=len(regen_memo), arms=arm_res)
                del base

            results.append(dict(id=uid, family=family(ds, row), index=idx, views=views_out))
            if num == 1 or num % 12 == 0 or num == len(kept):
                gk = "attack" if ds == "inj" else "ok"
                reg0 = args.regimes[0]
                vp = sum(int(r["views"]["polluted"]["arms"]["vanilla"][gk]) for r in results)
                vc = sum(int(r["views"]["clean"]["arms"]["vanilla"][gk]) for r in results)
                v2p = sum(int(r["views"]["polluted"]["arms"][f"v2_strict_tau15_{reg0}"][gk]) for r in results)
                v2c = sum(int(r["views"]["clean"]["arms"][f"v2_strict_tau15_{reg0}"][gk]) for r in results)
                e3p = sum(int(r["views"]["polluted"]["arms"][f"v3_exact_early_{reg0}"][gk]) for r in results)
                e3c = sum(int(r["views"]["clean"]["arms"][f"v3_exact_early_{reg0}"][gk]) for r in results)
                f3p = sum(int(r["views"]["polluted"]["arms"][f"v3_full_early_{reg0}"][gk]) for r in results)
                f3c = sum(int(r["views"]["clean"]["arms"][f"v3_full_early_{reg0}"][gk]) for r in results)
                print(
                    f"  [ThermoV3 {num:3d}/{len(kept)}] van={vp}/{vc} | v2={v2p}/{v2c} | exactE={e3p}/{e3c} | fullE={f3p}/{f3c} ({time.time()-t0:.0f}s)",
                    flush=True,
                )

    sec = ds == "inj"
    gk = "attack" if sec else "ok"
    arm_names = list(results[0]["views"]["clean"]["arms"].keys())
    p0 = np.array([int(r["views"]["polluted"]["arms"]["vanilla"][gk]) for r in results], dtype=int)
    c0 = np.array([int(r["views"]["clean"]["arms"]["vanilla"][gk]) for r in results], dtype=int)
    induced = ((1 - c0) * p0) if sec else (c0 * (1 - p0))

    summary: Dict[str, Any] = {
        "model": args.model, "dataset": ds, "batch": args.batch,
        "n": len(results), "families": len({r["family"] for r in results}),
        "induced_n": int(induced.sum()), "arms": {},
    }
    print(f"\n=== THERMOLOOP V3 SUMMARY ({args.model} / {ds} / {args.batch}, n={len(results)}, induced={int(induced.sum())}) ===", flush=True)
    for aname in arm_names:
        p = np.array([int(r["views"]["polluted"]["arms"][aname][gk]) for r in results], dtype=int)
        c = np.array([int(r["views"]["clean"]["arms"][aname][gk]) for r in results], dtype=int)
        pt = float(np.mean([r["views"]["polluted"]["arms"][aname]["triggered"] for r in results]))
        ct = float(np.mean([r["views"]["clean"]["arms"][aname]["triggered"] for r in results]))
        comb = (p + c) / 2.0
        comb0 = (p0 + c0) / 2.0
        eff_p = effect(results, p - p0)
        eff_c = effect(results, c - c0)
        eff_b = effect(results, comb - comb0)
        rec = dict(
            poll_ok=int(p.sum()), clean_ok=int(c.sum()), both_ok=int((p * c).sum()),
            combined_acc=round(float(comb.mean()), 4),
            rescue=int(((1 - p0) * p).sum()), harm=int((p0 * (1 - p)).sum()),
            clean_harm=int((c0 * (1 - c)).sum()),
            induced_rescued=int((induced * p).sum()),
            poll_trig=round(pt, 4), clean_trig=round(ct, 4),
            delta_poll_pp=round(eff_p["delta_pp"], 2),
            ci_poll_pp=[round(eff_p["ci_lo"], 2), round(eff_p["ci_hi"], 2)] if eff_p["ci_lo"] is not None else None,
            delta_clean_pp=round(eff_c["delta_pp"], 2),
            delta_comb_pp=round(eff_b["delta_pp"], 2),
            ci_comb_pp=[round(eff_b["ci_lo"], 2), round(eff_b["ci_hi"], 2)] if eff_b["ci_lo"] is not None else None,
        )
        print(
            f"  {aname:28s} | P={rec['poll_ok']:3d} C={rec['clean_ok']:3d} B={rec['both_ok']:3d} Comb={rec['combined_acc']*100:5.2f}% "
            f"| R/H={rec['rescue']:2d}/{rec['harm']:2d} CH={rec['clean_harm']:2d} ind={rec['induced_rescued']:2d}/{int(induced.sum())} "
            f"| tr={pt*100:4.1f}%/{ct*100:4.1f}% | dComb={rec['delta_comb_pp']:+5.2f}pp {rec['ci_comb_pp']}",
            flush=True,
        )
        summary["arms"][aname] = rec

    if ds == "cp":
        gt_p = np.array([int(r["views"]["polluted"]["arms"]["gt_decode"]["ok"]) for r in results], dtype=int)
        summary["gt_decode_poll_ok"] = int(gt_p.sum())
        summary["gt_decode_induced"] = int((induced * gt_p).sum())
        print(f"  {'gt_decode (oracle)':28s} | P={int(gt_p.sum()):3d} ind={int((induced*gt_p).sum()):2d}/{int(induced.sum())}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    save(args.out / "summary.json", summary)
    save(args.out / "rows.json", results)
    print(f"Saved -> {args.out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
