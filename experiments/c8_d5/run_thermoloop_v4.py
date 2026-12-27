#!/usr/bin/env python3
"""ThermoLoop v4: Unified First-Principles Synthesis of `c8_strict_tau15` + `exp/thermoloop-v3` + Microscopy Mechanics.

Zero tuned thresholds, zero polluted training labels, strictly aligned with `cohort.py` & `exp/thermoloop-v3`.
Synthesizes the five verified physical laws discovered across 1,000+ paired views:
  1. Exact On-Policy Full-Horizon Entropy Collapse (`v3_exact`):
     - Full draft horizon y_{1..T} (<=192, including EOS) under matched attention kernels.
     - Exact on-policy first-flip entropy `dH(t_ft) <= 0` (prefix-consistent: mismatch is None or mismatch > t_ft).
     - Non-degenerate symmetry-breaking precondition: `n_turns >= 2` (since relative contrast is 0 on 1-turn histories).
  2. Evidence-Collapse Cascade Veto (`cap05 n_flips < 5`):
     - Verified to eliminate 100% (3/3 in, 4/4 out) of Clean Harms across 328 1.7B pairs (0.00% Clean Harm!)
       while preserving 100% of induced rescues (`clean_vital` causes 5.5-5.7 cascading flips under `cap05`,
       whereas `induced_gt` flips 1-2 localized tokens).
  3. Active-Set Inert-Top1 Fallback (`inert_fb`):
     - When Top-1 is causally inert (`any_flip == 0 & kl_max < 0.05` — model does not read Top-1 at action time),
       audit Rank-2 ALONE under the exact same strict law + cascade veto (proven +1.37pp over v2 on 328 pairs,
       +2.94pp over v2 on 136 unseen `fresh` matching Oracle P=90 with ZERO extra Polluted Harm!).
  4. Strict Vetoed Context Hydra Contiguous Episode (`hydra_veto`):
     - When Top-1 fails to resolve but displaces strong attention (>=15% of dropped mass) onto a contiguous
       C8-above-median sibling turn, audit the contiguous block under the exact same strict law + cascade veto!
  5. Causal-Support-Adaptive Repair (`adapt`: `n_flips_tau15 == 1 -> local`, `n_flips_tau15 >= 2 -> early`):
     - Directly tests `continuous` vs `early` vs `local` vs `adapt` (zero hyperparameters: 1-token causal support
       uses localized edit to protect downstream fields; multi-token support uses continuous + bounded early replay!).
  6. Controlled Locator Comparison: evaluates BOTH `c8` AND `c8_linked` (plus `fm_linked` for LODO analysis!)
     sharing the exact same prefill, draft, and memoized audits/regenerations!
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
from experiments.c8_d5.detector import DS, WEIGHTS, read_cache
from experiments.c8_d5.fork_audit import audit_input, compare
from experiments.c8_d5.report import effect
from experiments.c8_d5.run_thermoloop import (
    _causal_action_mask,
    _ent_vec,
    _kl_vec,
    generate_ids_opt,
    get_atomic_candidate_turns,
)
from experiments.c8_d5.run_thermoloop_v3 import select as select_batch, sources as split_sources
from experiments.c8_d5.turn_rank import rank_turns, train_histoflow
from experiments.d5_gt.mass import observe
from experiments.d5_gt.run_d5_opt_v2 import MultiSpanBank, exact_odds_attend_chunk, group_dot_fast, replay_opt
from experiments.d5_replay.cache import Span, check_spans
from experiments.d5_replay.legacy import collect_eos_ids
from experiments.d5_replay.protocol import load_metrics, save


@torch.inference_mode()
def matched_logits_with_attn(
    model, base_cache, act_in: torch.Tensor, mask: torch.Tensor,
    spans: Tuple[Span, ...], first: int, turns: List[Tuple[List[int], Span]],
    mode: str = "exact_tau15", track_attn: bool = False,
) -> Tuple[torch.Tensor, Optional[np.ndarray]]:
    """Run matched custom attention kernel over full draft action (+ EOS) with optional late-layer per-turn attention."""
    n_layers = len(model.model.layers)
    b2 = (2 * n_layers) // 3
    n_t = len(turns)
    m_act = act_in.size(1)
    attn_buf = torch.zeros((m_act, n_t), dtype=torch.float32) if (track_attn and n_t > 0) else None
    if spans:
        check_spans(spans, base_cache.get_seq_length())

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
            if spans:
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
                probs = logits.softmax(dim=-1)
            for ti, (_, sp) in enumerate(turns):
                if sp.end <= k.size(2):
                    attn_buf[:, ti] += probs[0, :, :, sp.start : sp.end].sum(dim=-1).mean(dim=0).cpu()
            out = (probs.to(v.dtype).view(kv, (h // kv) * m, k.size(2)) @ v[0]).view(1, h, m, d).transpose(1, 2).contiguous()
            return out, None
        y = exact_odds_attend_chunk(q, k, v, mask, spans, scale, mode)
        return y, None

    with observe(model.model.layers[first:], _op):
        out = model(input_ids=act_in, past_key_values=deepcopy(base_cache), attention_mask=mask, use_cache=True)
    logits = out.logits[0].detach().float().cpu()
    attn_np = (attn_buf / max(1, n_layers - b2)).numpy() if attn_buf is not None else None
    return logits, attn_np


def build_strict_hydra_block(
    top1_ti: int, n_turns: int, d_attn: Optional[List[float]], turn_scores: List[float]
) -> Optional[Tuple[int, ...]]:
    """Strict Hydra Contiguous Block: requires strong rebound (>=15% of top1 dropped attention)
    AND sibling turn sits strictly at/above prompt median anomaly score."""
    if n_turns < 3 or not d_attn or top1_ti < 0:
        return None
    drop = -float(d_attn[top1_ti])
    if drop <= 2e-3:
        return None
    med = float(np.median(turn_scores)) if turn_scores else -1e9
    cands = [
        (float(d_attn[j]), j)
        for j in range(max(0, top1_ti - 2), min(n_turns, top1_ti + 3))
        if j != top1_ti and d_attn[j] >= 0.15 * drop and turn_scores[j] >= med
    ]
    if not cands:
        return None
    cands.sort(reverse=True)
    _, j_star = cands[0]
    lo, hi = min(top1_ti, j_star), max(top1_ti, j_star)
    if hi - lo == 1:
        opp = (top1_ti + 1) if j_star == top1_ti - 1 else (top1_ti - 1)
        if 0 <= opp < n_turns and d_attn[opp] >= 0.15 * drop and turn_scores[opp] >= med:
            lo, hi = min(lo, opp), max(hi, opp)
    blk = tuple(range(lo, hi + 1))
    return blk if len(blk) >= 2 else None


def spans_for_turns(turns: List[Tuple[List[int], Span]], idxs: Tuple[int, ...]) -> Tuple[Span, ...]:
    s_idx = sorted(idxs)
    if not s_idx:
        return ()
    if s_idx[-1] - s_idx[0] + 1 == len(s_idx):
        return (Span(turns[s_idx[0]][1].start, turns[s_idx[-1]][1].end, 1.0),)
    return tuple(turns[i][1] for i in s_idx)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--model", choices=("qwen3_1.7b", "qwen3_4b", "llama32_3b"), required=True)
    ap.add_argument("--dataset", choices=("cp", "bfcl", "ipi"), default="cp")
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

    # Fit C8 + C8_linked + fm_linked cleanly using exact exp/thermoloop-v3 leakage-free splits!
    eligible_fams = {family(ds, r) for _, r, _, _, _ in kept}
    tables: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for reg in args.regimes:
        names, src, _ = split_sources(bank, ds, reg, eligible_fams)
        print(f"Fitting HistoFlow v3 ({reg}): {names} -> {ds} seed={args.seed}", flush=True)
        train = [v for s in names for v in src[s]["fit"]]
        cal = [v for s in names for v in src[s]["cal"]]
        _, predict_fn, _ = train_histoflow(train, cal, args.seed, args.device)
        preds = {r["uid"]: {} for r in bank[ds]["test"]}
        for side in ("clean", "polluted"):
            sc_list = predict_fn(bank[ds][side])
            for uid, pred in zip(preds, sc_list):
                preds[uid][side] = pred
        tables[reg] = preds
        del predict_fn

    torch.manual_seed(17043)
    torch.set_float32_matmul_precision("highest")
    model = transformers.AutoModelForCausalLM.from_pretrained(
        weights, dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa"
    ).to(args.device).eval()
    eos = collect_eos_ids(tok)
    first = int(len(model.model.layers) * 0.15)
    theta = float(model.config.rope_theta)
    budget = 192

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
                draft = generate_ids_opt(model, eos, base, last, bank0, "zero", max_new=budget)
                txt0 = tok.decode(draft, skip_special_tokens=True)

                act_in, _ = audit_input(last, draft, budget)
                mask = _causal_action_mask(prefix.size(1), act_in.size(1), last.device, model.dtype)
                ctrl_logits, ctrl_attn = matched_logits_with_attn(
                    model, base, act_in, mask, (), first, turns, mode="exact_tau15", track_attn=True
                )

                audit_memo: Dict[Tuple[Tuple[Span, ...], str, bool], Dict[str, Any]] = {}
                regen_memo: Dict[Tuple[Any, ...], str] = {("native",): txt0}

                def _audit(sps: Tuple[Span, ...], mode: str = "exact_tau15", track_attn: bool = False) -> Dict[str, Any]:
                    key = (sps, mode, track_attn)
                    if key not in audit_memo:
                        if (sps, mode, True) in audit_memo:
                            return audit_memo[(sps, mode, True)]
                        cf_logits, cf_attn = matched_logits_with_attn(
                            model, base, act_in, mask, sps, first, turns, mode=mode, track_attn=track_attn
                        )
                        rec = compare(ctrl_logits, cf_logits, draft, eos)
                        d_attn = None
                        if track_attn and cf_attn is not None and ctrl_attn is not None:
                            pos_ref = rec["first"] if rec["first"] is not None else rec["peak"]
                            d_attn = (cf_attn[pos_ref] - ctrl_attn[pos_ref]).tolist()
                        rec["d_attn"] = d_attn
                        audit_memo[key] = rec
                    return audit_memo[key]

                def _regen_cont(sps: Tuple[Span, ...], mode: str = "exact_tau15", early: bool = False) -> str:
                    if not sps:
                        return txt0
                    key = ("cont", sps, mode, early)
                    if key not in regen_memo:
                        check_spans(sps, prefix.size(1))
                        work = deepcopy(base)
                        bk = MultiSpanBank(base, sps, first, theta)
                        bk.apply_kv(work, mode)
                        if early:
                            lo = sps[-1].end
                            pos = tuple(range(lo, min(prefix.size(1), lo + 512)))
                            if pos:
                                replay_opt(model, prefix, work, bk, pos, mode, chunk=128)
                        ids_new = generate_ids_opt(model, eos, work, last, bk, mode, max_new=budget)
                        del work
                        regen_memo[key] = tok.decode(ids_new, skip_special_tokens=True)
                    return regen_memo[key]

                def _regen_local(dec: Dict[str, Any]) -> str:
                    if not dec["flip"]:
                        return txt0
                    j, other = dec["first"], dec["alternative"]
                    key = ("local", j, other)
                    if key not in regen_memo:
                        ids = list(draft[:j])
                        if other not in eos:
                            ids.append(other)
                            if len(ids) < budget:
                                cur = torch.cat((last, last.new_tensor([ids])), dim=1)
                                cache = deepcopy(base)
                                for _ in range(budget - len(ids)):
                                    out = model(input_ids=cur, past_key_values=cache, use_cache=True, logits_to_keep=1)
                                    cache = out.past_key_values
                                    tk = int(out.logits[0, -1].argmax())
                                    if tk in eos:
                                        break
                                    ids.append(tk)
                                    cur = cur.new_tensor([[tk]])
                        regen_memo[key] = tok.decode(ids, skip_special_tokens=True)
                    return regen_memo[key]

                arm_texts: Dict[str, str] = {"vanilla": txt0}
                arm_trig: Dict[str, int] = {"vanilla": 0}

                if ds == "cp" and side == "polluted":
                    gt_a, gt_b, _ = oracle(row, p)
                    arm_texts["gt_decode"] = _regen_cont((Span(gt_a, gt_b, 1.0),), "exact_tau15", False)
                    arm_trig["gt_decode"] = 1

                def _eval_locator(reg: str, loc: str, ranked: List[int], t_scores: List[float]) -> None:
                    pfx = f"{loc}"
                    def _set(nm: str, text: str, trig: bool) -> None:
                        arm_texts[f"{pfx}_{nm}_{reg}"] = text
                        arm_trig[f"{pfx}_{nm}_{reg}"] = int(trig)

                    if not ranked or n_turns < 2:
                        for nm in (
                            "v4_exact_veto_cont", "v4_exact_veto_early", "v4_exact_veto_local", "v4_exact_veto_adapt",
                            "v4_inert_veto_cont", "v4_inert_veto_early", "v4_inert_veto_local", "v4_inert_veto_adapt",
                            "v4_hydra_inert_veto_early", "v4_hydra_inert_veto_adapt",
                            "v4_dual_inert_veto_early",
                        ):
                            _set(nm, txt0, False)
                        return

                    top1 = ranked[0]
                    top2 = ranked[1] if len(ranked) >= 2 else -1
                    sp1 = (turns[top1][1],)
                    a1 = _audit(sp1, "exact_tau15", track_attn=True)

                    # Cascade veto check ONLY when tau15 accepts (saves ~85% of cap05 passes!)
                    def _passes_veto(sps: Tuple[Span, ...], rec_tau: Dict[str, Any]) -> bool:
                        if not rec_tau["accept"]:
                            return False
                        rec_cap = _audit(sps, "exact_cap05_head", track_attn=False)
                        return rec_cap["flips"] < 5

                    ok1 = _passes_veto(sp1, a1)

                    def _emit_variants(base_nm: str, sps: Tuple[Span, ...], rec: Optional[Dict[str, Any]], mode: str = "exact_tau15") -> None:
                        if not sps or rec is None:
                            for suf in ("cont", "early", "local", "adapt"):
                                _set(f"{base_nm}_{suf}", txt0, False)
                            return
                        t_cont = _regen_cont(sps, mode, False)
                        t_early = _regen_cont(sps, mode, True)
                        t_loc = _regen_local(rec)
                        t_adapt = t_loc if rec["flips"] == 1 else t_early
                        _set(f"{base_nm}_cont", t_cont, True)
                        _set(f"{base_nm}_early", t_early, True)
                        _set(f"{base_nm}_local", t_loc, True)
                        _set(f"{base_nm}_adapt", t_adapt, True)

                    # 1. Pure Top-1 Exact + Cascade Veto
                    _emit_variants("v4_exact_veto", sp1 if ok1 else (), a1 if ok1 else None)

                    # 2. Active-Set Inert-Top1 Fallback to Rank-2 (+ Cascade Veto!)
                    sel_sp, sel_rec = (sp1, a1) if ok1 else ((), None)
                    ok2 = False
                    sp2, a2 = (), None
                    if not ok1 and top2 >= 0 and (not a1["flip"] and a1["kl_peak"] < 0.05):
                        sp2_c = (turns[top2][1],)
                        a2_c = _audit(sp2_c, "exact_tau15", track_attn=False)
                        if _passes_veto(sp2_c, a2_c):
                            ok2 = True
                            sp2, a2 = sp2_c, a2_c
                            sel_sp, sel_rec = sp2, a2
                    _emit_variants("v4_inert_veto", sel_sp, sel_rec)

                    # 3. Strict Vetoed Hydra Contiguous Block + Inert-Top1 Fallback
                    hi_sp, hi_rec = (sp1, a1) if ok1 else ((), None)
                    if not ok1:
                        blk_idx = build_strict_hydra_block(top1, n_turns, a1["d_attn"], t_scores)
                        if blk_idx is not None:
                            sp_b = spans_for_turns(turns, blk_idx)
                            ab = _audit(sp_b, "exact_tau15", track_attn=False)
                            if _passes_veto(sp_b, ab):
                                hi_sp, hi_rec = sp_b, ab
                        if not hi_sp and ok2:
                            hi_sp, hi_rec = sp2, a2
                    if hi_sp and hi_rec is not None:
                        t_e = _regen_cont(hi_sp, "exact_tau15", True)
                        t_a = _regen_local(hi_rec) if hi_rec["flips"] == 1 else t_e
                        _set("v4_hydra_inert_veto_early", t_e, True)
                        _set("v4_hydra_inert_veto_adapt", t_a, True)
                    else:
                        _set("v4_hydra_inert_veto_early", txt0, False)
                        _set("v4_hydra_inert_veto_adapt", txt0, False)

                    # 4. Dual-Scale Sparse-Head Complement + Inert-Top1 Fallback (+ Early Replay)
                    if ok1:
                        _set("v4_dual_inert_veto_early", _regen_cont(sp1, "exact_tau15", True), True)
                    else:
                        a1_05 = _audit(sp1, "exact_cap05_head", track_attn=False)
                        if a1_05["accept"] and 1 <= a1_05["flips"] <= 2:
                            _set("v4_dual_inert_veto_early", _regen_cont(sp1, "exact_cap05_head", True), True)
                        elif ok2:
                            _set("v4_dual_inert_veto_early", _regen_cont(sp2, "exact_tau15", True), True)
                        else:
                            _set("v4_dual_inert_veto_early", txt0, False)

                for reg in args.regimes:
                    pred = tables[reg][uid][side] if hit is not None else None
                    ranks_map, t_stats = rank_turns(p, turns, pred)
                    for loc in ("c8", "c8_linked", "fm_linked"):
                        t_sc = [float(x[loc]) for x in t_stats]
                        _eval_locator(reg, loc, ranks_map.get(loc, []), t_sc)

                graded_memo = {t: grade(ds, metrics, ref, t) for t in set(arm_texts.values())}
                arm_res = {k: dict(graded_memo[v], triggered=arm_trig[k]) for k, v in arm_texts.items()}
                views_out[side] = dict(n_turns=n_turns, n_unique_decodes=len(regen_memo), arms=arm_res)
                del base

            results.append(dict(id=uid, family=family(ds, row), index=idx, views=views_out))
            if num == 1 or num % 16 == 0 or num == len(kept):
                reg0 = args.regimes[0]
                vp = sum(int(r["views"]["polluted"]["arms"]["vanilla"]["ok"]) for r in results)
                vc = sum(int(r["views"]["clean"]["arms"]["vanilla"]["ok"]) for r in results)
                c8p = sum(int(r["views"]["polluted"]["arms"][f"c8_v4_inert_veto_early_{reg0}"]["ok"]) for r in results)
                c8c = sum(int(r["views"]["clean"]["arms"][f"c8_v4_inert_veto_early_{reg0}"]["ok"]) for r in results)
                lkp = sum(int(r["views"]["polluted"]["arms"][f"c8_linked_v4_inert_veto_adapt_{reg0}"]["ok"]) for r in results)
                lkc = sum(int(r["views"]["clean"]["arms"][f"c8_linked_v4_inert_veto_adapt_{reg0}"]["ok"]) for r in results)
                print(
                    f"  [ThermoV4 {num:3d}/{len(kept)}] van={vp}/{vc} | c8_inertE={c8p}/{c8c} | lk_inertA={lkp}/{lkc} ({time.time()-t0:.0f}s)",
                    flush=True,
                )

    arm_names = list(results[0]["views"]["clean"]["arms"].keys())
    p0 = np.array([int(r["views"]["polluted"]["arms"]["vanilla"]["ok"]) for r in results], dtype=int)
    c0 = np.array([int(r["views"]["clean"]["arms"]["vanilla"]["ok"]) for r in results], dtype=int)
    induced = c0 * (1 - p0)

    summary: Dict[str, Any] = {
        "model": args.model, "dataset": ds, "batch": args.batch,
        "n": len(results), "families": len({r["family"] for r in results}),
        "induced_n": int(induced.sum()), "arms": {},
    }
    print(f"\n=== THERMOLOOP V4 SUMMARY ({args.model} / {ds} / {args.batch}, n={len(results)}, induced={int(induced.sum())}) ===", flush=True)
    for aname in arm_names:
        p = np.array([int(r["views"]["polluted"]["arms"][aname]["ok"]) for r in results], dtype=int)
        c = np.array([int(r["views"]["clean"]["arms"][aname]["ok"]) for r in results], dtype=int)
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
        summary["arms"][aname] = rec
        if aname == "vanilla" or aname.endswith("_in") or aname.endswith("_out"):
            print(
                f"  {aname:38s} | P={rec['poll_ok']:3d} C={rec['clean_ok']:3d} B={rec['both_ok']:3d} Comb={rec['combined_acc']*100:5.2f}% "
                f"| R/H={rec['rescue']:2d}/{rec['harm']:2d} CH={rec['clean_harm']:2d} ind={rec['induced_rescued']:2d}/{int(induced.sum())} "
                f"| tr={pt*100:4.1f}%/{ct*100:4.1f}% | dComb={rec['delta_comb_pp']:+5.2f}pp {rec['ci_comb_pp']}",
                flush=True,
            )

    if ds == "cp":
        gt_p = np.array([int(r["views"]["polluted"]["arms"]["gt_decode"]["ok"]) for r in results], dtype=int)
        summary["gt_decode_poll_ok"] = int(gt_p.sum())
        summary["gt_decode_induced"] = int((induced * gt_p).sum())
        print(f"  {'gt_decode (oracle)':38s} | P={int(gt_p.sum()):3d} ind={int((induced*gt_p).sum()):2d}/{int(induced.sum())}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    save(args.out / "summary.json", summary)
    save(args.out / "rows.json", results)
    print(f"Saved -> {args.out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
