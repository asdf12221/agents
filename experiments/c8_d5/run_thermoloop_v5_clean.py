#!/usr/bin/env python3
"""ThermoLoop v5 Clean: Module-by-Module Pruned & Mechanistically Strengthened Agent Repair.

Starting from `HistoFlow C8-linked v2m + ThermoLoop Dual + SchemaGuard`, each of the 3 paper
modules is simultaneously SIMPLIFIED (pruning anti-transferring features and redundant branches)
and STRENGTHENED from mechanistic principles:

  Module ① (HistoFlow C8-linked v3 — Role-Only Structural Locator, `turn_rank_v3.py`):
    - PRUNED: `lex_overlap` feature from `c_inv` (`c_dim: 5 -> 4`, zero extra params).
      Proven anti-transferring lexical shortcut (BFCL/IPI distractors have low overlap;
      ContextPollute adversarial corruptions have high overlap).
    - STRENGTHENED: Pure structural `role_oh` trajectory modeling (`v2m_role`, `v2m_role_w65`,
      plus `v2p_role`, single-model `fm_role`, and matched `v2m_lex` baseline controls).

  Module ② (Counterfactual Audit Gate — Pruned Minimal Thermodynamic Laws):
    - Core minimal gate (`v5_clean`): conservative head-mean `exact_tau15` first-fork entropy
      drop (`dH_ft <= 0`) + cascade veto (`cap05.flips < 5`) + qualified inert fallback (`Q2`:
      rank-2 audited iff top-1 is inert and `S(T_2) > median(S)` or `n_turns == 2`).
    - Direct end-to-end pruning ablations (zero extra prefill):
        * `v5_clean`      : PRUNED Dual + PRUNED NC (minimal core + unified per-head repair)
        * `v5_dual_hr`    : keeps Dual NC branch (same unified per-head repair)
        * `v5_1pass`      : PRUNED cap05 + Dual + NC (single-pass tau15 audit + Q2 + unified repair)
        * `v5_tau15_only` : PRUNED Dual + NC + Inert-Q2 (top-1 tau15 only)
        * `v45_dual`      : exact starting-point baseline (Dual repair switching)

  Module ③ (Asymmetric Audit-Repair + SchemaGuard — "Conservative Audit, Surgical Per-Head Repair"):
    - PRUNED: Dual two-operator repair switching (`exact_tau15` vs `exact_cap05_head`).
    - STRENGTHENED: ONE unified surgical per-head repair operator (`exact_tau15_head`, `f15`)
      with bounded causal suffix KV replay (`early 512`) and zero-oracle monotonic `SchemaGuard`.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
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
from experiments.c8_d5.run_thermoloop import _causal_action_mask, get_atomic_candidate_turns
from experiments.c8_d5.run_thermoloop_v3 import select as select_batch, sources as split_sources
from experiments.c8_d5.run_thermoloop_v45_dual import (
    _build_tool_schema_map,
    cache_clone_to,
    generate_ids_inplace,
    summarize_subset,
    tool_schema_level,
)
from experiments.c8_d5.turn_rank_v3 import rank_turns_v3, train_histoflow_v3
from experiments.d5_gt.mass import observe
from experiments.d5_gt.run_d5_opt_v2 import MultiSpanBank, exact_odds_attend_chunk, replay_opt
from experiments.d5_replay.cache import Span, check_spans
from experiments.d5_replay.legacy import collect_eos_ids
from experiments.d5_replay.protocol import load_metrics, save


@torch.inference_mode()
def audit_logits_fast(
    model, work_cache, act_in: torch.Tensor, mask: torch.Tensor, spans: Tuple[Span, ...], first: int, mode: str
) -> torch.Tensor:
    """Fast counterfactual action-logit forward pass mutating `work_cache` in-place."""
    if spans:
        check_spans(spans, work_cache.get_seq_length())

    def _op(module, q, k, v, attention_mask, **kwargs):
        scale = kwargs.get("scaling") or module.scaling
        if q.size(2) <= 64:
            return exact_odds_attend_chunk(q, k, v, mask, spans, scale, mode), None
        outs = []
        for s in range(0, q.size(2), 64):
            e = min(q.size(2), s + 64)
            m_sub = None if mask is None else mask[:, :, s:e, : k.size(2)]
            outs.append(exact_odds_attend_chunk(q[:, :, s:e], k, v, m_sub, spans, scale, mode))
        return torch.cat(outs, dim=1), None

    with observe(model.model.layers[first:], _op):
        out = model(input_ids=act_in, past_key_values=work_cache, attention_mask=mask, use_cache=True)
    logits = out.logits[0].detach().float().cpu()
    del out
    return logits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--model", choices=("qwen3_1.7b", "qwen3_4b", "llama32_3b"), required=True)
    ap.add_argument("--dataset", choices=("cp", "bfcl", "ipi"), default="cp")
    ap.add_argument("--batch", choices=("pilot", "check", "both", "fresh", "all328", "all"), default="all328")
    ap.add_argument("--regimes", choices=("in", "out"), nargs="+", default=["in", "out"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--cpu-base", action="store_true")
    ap.add_argument("--prefill-chunk", type=int, default=0)
    ap.add_argument("--det-cache", type=Path, default=None, help="Precomputed turn_rank_v3 scores JSON")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument(
        "--bfcl",
        type=Path,
        default=Path.home() / "icml2027/.envs/bfcl_v17/lib/python3.11/site-packages/bfcl_eval/data",
    )
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    torch.set_num_threads(4)
    root = args.root.resolve()
    ds = args.dataset
    weights = (
        (root / "models" / WEIGHTS[args.model])
        if args.model.startswith("qwen")
        else (Path.home() / "icml2027/models" / WEIGHTS[args.model])
    )
    cache_dir = root / "results/agentflow_traj/caches" / args.model
    need = DS if ("out" in args.regimes and args.det_cache is None) else [ds]
    bank = {s: read_cache(cache_dir / f"{s}.pt", args.model) for s in need}
    rows = jsonl(root / PATHS[ds])
    records = bank[ds]["test"]
    lookup = {r["uid"]: r for r in records}

    if args.batch == "all328":
        if ds != "cp":
            raise ValueError("all328 is for CP only")
        idx_tags = (
            [(i, "pilot") for i in select_batch("cp", rows, records, "pilot", 0)]
            + [(i, "check") for i in select_batch("cp", rows, records, "check", 0)]
            + [(i, "fresh") for i in select_batch("cp", rows, records, "fresh", 0)]
        )
        if args.limit:
            idx_tags = idx_tags[: args.limit]
    else:
        idx_tags = [(i, args.batch) for i in select_batch(ds, rows, records, args.batch, args.limit)]

    tok = transformers.AutoTokenizer.from_pretrained(weights, use_fast=True, local_files_only=True)
    refs = external_refs(args.bfcl) if ds in ("bfcl", "ipi") else None
    metrics = load_metrics(root / "third_party/Contextpollute/training/eval/lib_pollute_metrics.py") if ds == "cp" else None

    kept = []
    for idx, sp_tag in idx_tags:
        r = rows[idx]
        ref, _ = reference(ds, r, refs)
        if ref is None:
            continue
        hit = lookup.get(r["id"])
        prompts = {k: prepare(tok, ds, r, k, hit) for k in ("polluted", "clean")}
        kept.append((idx, sp_tag, r, prompts, hit, ref))
    print(f"[V5 Clean] Prepared {len(kept)} aligned pairs on {args.model}/{ds}/{args.batch}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    rows_dir = args.out / "rows"
    rows_dir.mkdir(exist_ok=True)

    # Load precomputed Stage 1 v3 scores OR train cleanly from scratch
    det_cache_path = args.det_cache if (args.det_cache is not None and args.det_cache.exists()) else (args.out / "detector_v3_scores.json")
    if det_cache_path.exists():
        print(f"Loading cached Stage 1 v3 scores -> {det_cache_path}", flush=True)
        tables = json.loads(det_cache_path.read_text(encoding="utf8"))
    else:
        eligible_fams = {family(ds, r) for _, _, r, _, _, _ in kept}
        tables = {}
        det_stats = {}
        for reg in args.regimes:
            names, src, _ = split_sources(bank, ds, reg, eligible_fams)
            print(f"Fitting HistoFlow v3 ({reg}): {names} -> {ds} seed={args.seed}", flush=True)
            train = [v for s in names for v in src[s]["fit"]]
            cal = [v for s in names for v in src[s]["cal"]]
            st, predict_fn = train_histoflow_v3(train, cal, args.seed, args.device)
            det_stats[reg] = dict(sources=names, **st)
            preds = {r["uid"]: {} for r in bank[ds]["test"]}
            for side in ("clean", "polluted"):
                sc_list = predict_fn(bank[ds][side])
                for uid, pred in zip(preds, sc_list):
                    preds[uid][side] = pred
            tables[reg] = preds
            del predict_fn
            torch.cuda.empty_cache()
        save(args.out / "detector_v3_stats.json", det_stats)
        save(det_cache_path, tables)

    missing_kept = [item for item in kept if not (args.resume and (rows_dir / f"{item[2]['id']}.json").exists())]
    print(f"Rows remaining to evaluate: {len(missing_kept)}/{len(kept)}", flush=True)

    if missing_kept:
        torch.manual_seed(17043)
        torch.set_float32_matmul_precision("highest")
        model = (
            transformers.AutoModelForCausalLM.from_pretrained(
                weights, dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa"
            )
            .to(args.device)
            .eval()
        )
        eos = collect_eos_ids(tok)
        first = int(len(model.model.layers) * 0.15)
        theta = float(model.config.rope_theta)
        budget = 192
        t0 = time.time()

        with torch.inference_mode():
            for num, (idx, sp_tag, row, prompts, hit, ref) in enumerate(missing_kept, 1):
                uid = row["id"]
                tools = row.get("current_tools") or row.get("tools") or None
                schema_map = _build_tool_schema_map(tools)
                views_out = {}

                for side in ("polluted", "clean"):
                    p = prompts[side]
                    toks = torch.tensor([p.tokens], device=args.device, dtype=torch.long)
                    prefix, last = toks[:, :-1], toks[:, -1:]
                    if args.prefill_chunk > 0 and prefix.size(1) > args.prefill_chunk:
                        base_gpu = None
                        for s in range(0, prefix.size(1), args.prefill_chunk):
                            out_p = model(
                                input_ids=prefix[:, s : min(prefix.size(1), s + args.prefill_chunk)],
                                past_key_values=base_gpu,
                                use_cache=True,
                                logits_to_keep=1,
                            )
                            base_gpu = out_p.past_key_values
                            del out_p
                    else:
                        base_gpu = model(input_ids=prefix, use_cache=True, logits_to_keep=1).past_key_values
                    if args.cpu_base:
                        base_store = cache_clone_to(base_gpu, "cpu")
                        del base_gpu
                        torch.cuda.empty_cache()
                    else:
                        base_store = base_gpu

                    def _get_base_gpu():
                        return cache_clone_to(base_store, args.device) if args.cpu_base else deepcopy(base_store)

                    turns = get_atomic_candidate_turns(p)
                    n_turns = len(turns)

                    work0 = _get_base_gpu()
                    draft = generate_ids_inplace(model, eos, work0, last, (), first, "zero", max_new=budget)
                    del work0
                    if args.cpu_base:
                        torch.cuda.empty_cache()
                    txt0 = tok.decode(draft, skip_special_tokens=True)
                    lvl0 = tool_schema_level(txt0, schema_map)

                    act_in, _ = audit_input(last, draft, budget)
                    mask = _causal_action_mask(prefix.size(1), act_in.size(1), last.device, model.dtype)
                    b_ctrl = _get_base_gpu()
                    ctrl_logits = audit_logits_fast(model, b_ctrl, act_in, mask, (), first, "exact_tau15")
                    del b_ctrl
                    if args.cpu_base:
                        torch.cuda.empty_cache()

                    audit_memo: Dict[Tuple[Tuple[Span, ...], str], Dict[str, Any]] = {}
                    regen_memo: Dict[Tuple[Tuple[Span, ...], str, bool], str] = {}
                    lvl_memo: Dict[str, int] = {txt0: lvl0}

                    def _sg(text: str, trig: bool) -> Tuple[str, bool]:
                        if not trig or text == txt0:
                            return txt0, False
                        if text not in lvl_memo:
                            lvl_memo[text] = tool_schema_level(text, schema_map)
                        return (txt0, False) if lvl_memo[text] < lvl0 else (text, True)

                    def _audit(sps: Tuple[Span, ...], mode: str) -> Dict[str, Any]:
                        key = (sps, mode)
                        if key not in audit_memo:
                            b_w = _get_base_gpu()
                            cf_logits = audit_logits_fast(model, b_w, act_in, mask, sps, first, mode)
                            del b_w
                            if args.cpu_base:
                                torch.cuda.empty_cache()
                            audit_memo[key] = compare(ctrl_logits, cf_logits, draft, eos)
                        return audit_memo[key]

                    def _regen(sps: Tuple[Span, ...], mode: str, early: bool = True) -> str:
                        if not sps:
                            return txt0
                        key = (sps, mode, early)
                        if key not in regen_memo:
                            check_spans(sps, prefix.size(1))
                            work = _get_base_gpu()
                            bk = MultiSpanBank(work, sps, first, theta)
                            bk.apply_kv(work, mode)
                            if early:
                                lo = sps[-1].end
                                pos = tuple(range(lo, min(prefix.size(1), lo + 512)))
                                if pos:
                                    replay_opt(model, prefix, work, bk, pos, mode, chunk=64)
                            ids_new = generate_ids_inplace(model, eos, work, last, sps, first, mode, max_new=budget)
                            del work
                            if args.cpu_base:
                                torch.cuda.empty_cache()
                            regen_memo[key] = tok.decode(ids_new, skip_special_tokens=True)
                        return regen_memo[key]

                    arm_texts: Dict[str, str] = {"vanilla": txt0}
                    arm_trig: Dict[str, int] = {"vanilla": 0}
                    arm_branch: Dict[str, str] = {"vanilla": "none"}

                    if ds == "cp" and side == "polluted":
                        gt_a, gt_b, _ = oracle(row, p)
                        arm_texts["gt_decode"] = _regen((Span(gt_a, gt_b, 1.0),), "exact_tau15", False)
                        arm_trig["gt_decode"] = 1
                        arm_branch["gt_decode"] = "oracle"

                    def _emit_sg(prefix_nm: str, reg: str, text: str, trig: bool, br: str) -> None:
                        nm = f"{prefix_nm}_{reg}"
                        arm_texts[nm] = text
                        arm_trig[nm] = int(trig)
                        arm_branch[nm] = br
                        ts, trs = _sg(text, trig)
                        arm_texts[f"{prefix_nm}_sg_{reg}"] = ts
                        arm_trig[f"{prefix_nm}_sg_{reg}"] = int(trs)
                        arm_branch[f"{prefix_nm}_sg_{reg}"] = br if trs else "sg_veto"

                    def _eval_loc(reg: str, loc_name: str, ranked: List[int], t_scores: List[float], with_controls: bool) -> None:
                        if not ranked or n_turns < 2:
                            for arm in ("v5_clean", "v5_dual_hr", "v5_1pass"):
                                _emit_sg(f"{loc_name}_{arm}", reg, txt0, False, "none")
                            if with_controls:
                                for arm in ("v45_dual", "v5_tau15_only"):
                                    _emit_sg(f"{loc_name}_{arm}", reg, txt0, False, "none")
                            return

                        top1 = ranked[0]
                        top2 = ranked[1] if len(ranked) >= 2 else -1
                        med_sc = float(np.median(t_scores)) if t_scores else 0.0
                        sp1 = (turns[top1][1],)
                        sp2 = (turns[top2][1],) if top2 >= 0 else ()

                        # Conservative Head-Mean Audit (`exact_tau15`) on Top-1
                        a1 = _audit(sp1, "exact_tau15")
                        a1_c05 = _audit(sp1, "exact_cap05_head")
                        ok1_veto = a1["accept"] and (a1_c05["flips"] < 5)
                        ok1_1pass = a1["accept"]

                        # Dual NC fallback (only evaluated for v5_dual_hr and v45_dual comparison)
                        tau_contra = bool(a1["flip"] and (not a1["accept"]) and a1["first"] == a1_c05["first"])
                        dual1_nc = (not ok1_veto) and (not tau_contra) and a1_c05["accept"] and (1 <= a1_c05["flips"] <= 2)

                        # Qualified Inert Top-1 -> Rank-2 fallback (Q2)
                        inert1_q2 = (
                            (not a1["flip"])
                            and (a1["kl_peak"] < 0.05)
                            and (top2 >= 0)
                            and (n_turns == 2 or t_scores[top2] > med_sc)
                        )
                        ok2_veto = False
                        ok2_1pass = False
                        if inert1_q2:
                            a2 = _audit(sp2, "exact_tau15")
                            ok2_1pass = a2["accept"]
                            if a2["accept"]:
                                ok2_veto = _audit(sp2, "exact_cap05_head")["flips"] < 5

                        # 1. `v5_clean`: PRUNED Dual + PRUNED NC -> unified `exact_tau15_head` + early 512!
                        if ok1_veto:
                            sp_c, br_c = sp1, "tau15_top1"
                        elif ok2_veto:
                            sp_c, br_c = sp2, "inert_rank2_q2"
                        else:
                            sp_c, br_c = (), "none"
                        _emit_sg(
                            f"{loc_name}_v5_clean",
                            reg,
                            _regen(sp_c, "exact_tau15_head", True) if sp_c else txt0,
                            bool(sp_c),
                            br_c,
                        )

                        # 2. `v5_dual_hr`: Keeps Dual NC audit branch -> SAME unified `exact_tau15_head` + early 512!
                        if ok1_veto:
                            sp_d, br_d = sp1, "tau15_top1"
                        elif dual1_nc:
                            sp_d, br_d = sp1, "cap05_dual_nc"
                        elif ok2_veto:
                            sp_d, br_d = sp2, "inert_rank2_q2"
                        else:
                            sp_d, br_d = (), "none"
                        _emit_sg(
                            f"{loc_name}_v5_dual_hr",
                            reg,
                            _regen(sp_d, "exact_tau15_head", True) if sp_d else txt0,
                            bool(sp_d),
                            br_d,
                        )

                        # 3. `v5_1pass`: PRUNED cap05 + Dual + NC -> pure single-pass tau15 + Q2 + unified `exact_tau15_head`!
                        if ok1_1pass:
                            sp_1, br_1 = sp1, "tau15_top1"
                        elif ok2_1pass:
                            sp_1, br_1 = sp2, "inert_rank2_q2"
                        else:
                            sp_1, br_1 = (), "none"
                        _emit_sg(
                            f"{loc_name}_v5_1pass",
                            reg,
                            _regen(sp_1, "exact_tau15_head", True) if sp_1 else txt0,
                            bool(sp_1),
                            br_1,
                        )

                        if with_controls:
                            # 4. `v45_dual`: Exact starting-point Dual repair switching (`exact_tau15` / `exact_cap05_head`)
                            if ok1_veto:
                                t_45, br_45 = _regen(sp1, "exact_tau15", True), "tau15_top1"
                            elif dual1_nc:
                                t_45, br_45 = _regen(sp1, "exact_cap05_head", True), "cap05_dual_nc"
                            elif ok2_veto:
                                t_45, br_45 = _regen(sp2, "exact_tau15", True), "inert_rank2_q2"
                            else:
                                t_45, br_45 = txt0, "none"
                            _emit_sg(f"{loc_name}_v45_dual", reg, t_45, br_45 != "none", br_45)

                            # 5. `v5_tau15_only`: PRUNED Dual + NC + Inert-Q2 (top-1 only)
                            _emit_sg(
                                f"{loc_name}_v5_tau15_only",
                                reg,
                                _regen(sp1, "exact_tau15_head", True) if ok1_veto else txt0,
                                ok1_veto,
                                "tau15_top1" if ok1_veto else "none",
                            )

                    for reg in args.regimes:
                        pred = tables[reg][uid][side] if (hit is not None and uid in tables[reg]) else None
                        ranks_map, t_stats = rank_turns_v3(p, turns, pred)
                        for loc_name, with_ctrl in (
                            ("v2m_role", True),
                            ("v2m_role_w65", False),
                            ("v2p_role", False),
                            ("fm_role", False),
                            ("v2m_lex", True),
                        ):
                            t_sc = [float(x[loc_name]) for x in t_stats]
                            _eval_loc(reg, loc_name, ranks_map.get(loc_name, []), t_sc, with_ctrl)

                    graded_memo = {t: grade(ds, metrics, ref, t) for t in set(arm_texts.values())}
                    arm_res = {
                        k: dict(graded_memo[v], triggered=arm_trig[k], branch=arm_branch[k])
                        for k, v in arm_texts.items()
                    }
                    views_out[side] = dict(
                        n_turns=n_turns,
                        draft_schema_lvl=lvl0,
                        n_unique_decodes=len(regen_memo),
                        arms=arm_res,
                    )
                    del base_store
                    if args.cpu_base:
                        torch.cuda.empty_cache()

                row_rec = dict(id=uid, split=sp_tag, family=family(ds, row), index=idx, views=views_out)
                save(rows_dir / f"{uid}.json", row_rec)

                if num == 1 or num % 16 == 0 or num == len(missing_kept):
                    print(
                        f"  [V5Clean {args.model}/{ds} {num:3d}/{len(missing_kept)}] elapsed={time.time()-t0:.0f}s",
                        flush=True,
                    )

    results = [json.loads((rows_dir / f"{r['id']}.json").read_text(encoding="utf8")) for _, _, r, _, _, _ in kept]
    full_summary: Dict[str, Any] = {
        "model": args.model,
        "dataset": ds,
        "batch": args.batch,
        "all": summarize_subset(results, ds, f"{args.model}/{ds}/{args.batch}", verbose=True),
        "by_split": {},
    }
    if args.batch == "all328":
        for sp in ("pilot", "check", "fresh"):
            sub = [r for r in results if r["split"] == sp]
            if sub:
                full_summary["by_split"][sp] = summarize_subset(sub, ds, f"{args.model}/{ds}/{sp}", verbose=(sp == "fresh"))

    save(args.out / "summary.json", full_summary)
    print(f"Saved -> {args.out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
