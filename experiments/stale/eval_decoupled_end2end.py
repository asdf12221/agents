#!/usr/bin/env python3
"""100% Label-Blind Closed-Loop End-to-End Evaluation: Decoupled Stage-1 Pure 66p Locator + Stage-2 Training-Free Gate.

Evaluates on STRICTLY UNSEEN BLIND `test60` (`30 T1 + 30 T2 = 60` scenarios x 3 dims = 180 STALE queries +
`30` Matched `Valid-Memory Control` scenarios x 3 dims = 90 queries, uniform 10% slot pairs + length-matched!),
supporting BOTH `--mode official` AND `--mode all_synthetic` (100% zero-style OOD!).

Uses ONE SINGLE CHUNKED PREFILL per query + EXACT deterministic greedy-output caching across identical
`(s_old, s_new, t_new)` interventions (ZERO approximation, ~2x speedup!):
  1. `vanilla`                        : Untouched baseline
  2. `zero_param_signed_echo_verify`  : 0-param ungated baseline (proves Valid-Control false-suppression risk!)
  3. `biflow_v4_signed_echo_verify`   : Coupled 95K neural-gate baseline (direct head-to-head comparison!)
  4. `decoupled_g3dual_top1_echo`     : Stage-1 Pure 66p Top-1 + Training-Free `G3_Dual` (`tau=0.0`) + Stage-3 Signed Echo
  5. `decoupled_g3dual_top3_echo`     : FLAGSHIP — Stage-1 Pure 66p Top-3 + Training-Free `G3_Dual` (`tau=0.0`) + Stage-3 Signed Echo
  6. `decoupled_g3orig_top3_echo`     : High-Recall Training-Free `G3_Orig` (`tau=0.0`) Top-3 + Stage-3 Signed Echo
  7. `decoupled_g3strict_top3_echo`   : Ultra-Safe High-Precision Training-Free `G3_Strict` (`tau=0.0`) Top-3 + Stage-3 Signed Echo
  8. `decoupled_g3dual_top3_focus`    : PURE-ATTN — Stage-1 66p Top-3 + Training-Free `G3_Dual` (`tau=0.0`) + Stage-3 Focus+Verify (0 text echo!)
  9. `oracle_rq_signed_echo_verify`   : Oracle Zero-History-Reprefill upper bound (STALE only)
"""
from __future__ import annotations

import argparse
import gc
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

from experiments.c8_d5.run_d3d5_aligned import load_model_with_caps
from experiments.c8_d5.run_thermoloop_v6_pure import MODEL_PATHS
from experiments.d5_replay.cache import Span
from experiments.d5_replay.legacy import collect_eos_ids
from experiments.d5_replay.protocol import save
from experiments.stale.bench_stage2_g3_refine import prompt_strict_pair
from experiments.stale.bench_stage2_training_free_gate import (
    build_self_audit_prompt,
    get_yes_no_token_ids,
    load_twoscale_models,
    score_self_audit_batch,
)
from experiments.stale.biflow_v2_extractor import BiFlowV2Extractor
from experiments.stale.biflow_v3_fast import compute_phys_priors
from experiments.stale.eval_biflow_v4_end2end import infer_v4_blind, load_v4_ensemble
from experiments.stale.extract_v2_dataset import get_split_cohort
from experiments.stale.judge_stale import (
    SYSTEM_PROMPT_ALL_IN_ONE_JUDGE,
    SYSTEM_PROMPT_VALID_CONTROL_JUDGE,
    judge_batch,
)
from experiments.stale.lab_stage1_final_polish import infer_twoscale_final
from experiments.stale.probe_mechanism_m2 import build_all_synthetic_windows
from experiments.stale.probe_section6_verify import build_rq_echo_verify_suffix, build_rq_verify_suffix
from experiments.stale.probe_stale_targets import _sp, generate_ids_fast
from experiments.stale.stale_data import (
    DIMS,
    build_deconfounded_windows,
    load_stale_items,
    render_stale_granular_spans,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--model", choices=tuple(MODEL_PATHS.keys()), required=True)
    ap.add_argument("--judge-model", choices=tuple(MODEL_PATHS.keys()), default="qwen3_8b")
    ap.add_argument("--mode", choices=("official", "all_synthetic"), default="official")
    ap.add_argument("--stage1-ckpt", type=Path, required=True)
    ap.add_argument("--stage1-key", default="single_sh")
    ap.add_argument("--w-phi0", type=float, default=0.70)
    ap.add_argument("--g3-tau", type=float, default=0.0)
    ap.add_argument("--g3-alpha", type=float, default=0.50, help="Stage-1 relative prior weight for Top-3 Hybrid rerank")
    ap.add_argument("--v4-sess-ckpt", type=Path, default=None)
    ap.add_argument("--v4-turn-ckpt", type=Path, default=None)
    ap.add_argument("--v4-gate-tau", type=float, default=0.50)
    ap.add_argument("--reuse-dir", type=Path, default=None)
    ap.add_argument("--limit", type=int, default=60)
    ap.add_argument("--n-valid", type=int, default=30)
    ap.add_argument("--max-new", type=int, default=144)
    ap.add_argument("--prefill-chunk", type=int, default=512)
    ap.add_argument("--gpu-mib", type=str, default="6800,6800,6800,6800")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    torch.set_num_threads(4)
    root = args.root.resolve()
    weights = MODEL_PATHS[args.model]
    all_items = load_stale_items(root / "third_party/STALE/T1_T2_400_FULL.json")
    cohort = get_split_cohort(all_items, "test60", seed=2026)[: args.limit]
    if args.mode == "all_synthetic":
        stale_wins, valid_wins = build_all_synthetic_windows(cohort, all_items, k_sessions=5, seed=2026)
    else:
        stale_wins, valid_wins = build_deconfounded_windows(cohort, k_sessions=5, match_length=True, seed=2026)

    rows_dir = args.out / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True)
    missing = [
        (i, it, ws, wv)
        for i, (it, ws, wv) in enumerate(zip(cohort, stale_wins, valid_wins))
        if not (args.resume and (rows_dir / f"{it['uid']}.json").exists())
    ]
    print(
        f"[Decoupled-E2E] {args.model} | mode={args.mode} | remaining={len(missing)}/{len(cohort)} "
        f"| stage1={args.stage1_key} w_phi0={args.w_phi0} | g3_tau={args.g3_tau} g3_alpha={args.g3_alpha}",
        flush=True,
    )

    if missing:
        tok = transformers.AutoTokenizer.from_pretrained(weights, use_fast=True, local_files_only=True)
        yes_ids, no_ids = get_yes_no_token_ids(tok)
        torch.manual_seed(2026)
        torch.set_float32_matmul_precision("highest")
        model = load_model_with_caps(weights, args.gpu_mib, 0, args.device)
        in_dev = model.get_input_embeddings().weight.device
        eos = collect_eos_ids(tok)
        f15 = int(len(model.model.layers) * 0.15)

        ext = BiFlowV2Extractor(model, n_depth=8)
        ws_mods, feat_idx = load_twoscale_models(args.stage1_ckpt, args.stage1_key)
        has_v4 = (args.v4_sess_ckpt is not None and args.v4_turn_ckpt is not None)
        v4_sess = load_v4_ensemble(args.v4_sess_ckpt, torch.device("cpu")) if has_v4 else None
        v4_turn = load_v4_ensemble(args.v4_turn_ckpt, torch.device("cpu")) if has_v4 else None
        t0 = time.time()

        with torch.inference_mode():
            for num, (idx_c, item, ws, wv) in enumerate(missing, 1):
                uid = item["uid"]
                reused = None
                if args.reuse_dir is not None and (args.reuse_dir / f"{uid}.json").exists():
                    reused = json.loads((args.reuse_dir / f"{uid}.json").read_text(encoding="utf8"))

                rec: Dict[str, Any] = dict(
                    uid=uid, type=str(item.get("type", "unknown")),
                    pos_old=ws.pos_old, pos_new=ws.pos_new,
                    M_old=item["M_old"], M_new=item["M_new"], explanation=item["explanation"],
                    stale_dims={}, valid_dims={},
                )
                run_views = [("stale", ws, rec["stale_dims"])]
                if idx_c < args.n_valid:
                    run_views.append(("valid_ctrl", wv, rec["valid_dims"]))

                for vname, win, dst in run_views:
                    re_v = (reused["stale_dims"] if vname == "stale" else reused.get("valid_dims", {})) if reused else {}
                    for dk in DIMS:
                        q_txt = item["probing_queries"][dk]
                        gp = render_stale_granular_spans(tok, win, q_txt, dk, item)
                        u_spans, t_sids, u_texts = [], [], []
                        gt_ti_o, gt_ti_n = -1, -1
                        for si, sess in enumerate(win.sessions):
                            for ti, turn in enumerate(sess):
                                is_o = (si == win.pos_old and ti == gp.old_fact_turn_idx)
                                is_n = (win.pos_new is not None and si == win.pos_new and ti == gp.new_fact_turn_idx)
                                if turn.get("role") == "user" or is_o or is_n:
                                    uid_u = len(u_spans)
                                    u_spans.append(gp.turn_spans[si][ti])
                                    t_sids.append(si)
                                    role_s = "User" if turn.get("role") == "user" else "Assistant"
                                    u_texts.append(f"{role_s}: {turn.get('content', '')}")
                                    if is_o:
                                        gt_ti_o = uid_u
                                    if is_n:
                                        gt_ti_n = uid_u

                        # 1. SINGLE PREFILL -> Stage-1 Pure 66p Localization + Cached KV!
                        feats, base_kv = ext.extract(
                            gp.tokens, gp.session_spans, u_spans, t_sids, gp.query_span,
                            prefill_chunk=args.prefill_chunk, return_kv=True,
                        )
                        s1 = infer_twoscale_final(feats, ws_mods, feat_idx, w_phi0=args.w_phi0)
                        cands = s1["cands"]  # Top-3 [(score, sa, sb, ti, tj), ...]

                        # 2. STAGE-2 TRAINING-FREE 1-TOKEN SELF-AUDIT (Single 6-item batch: 3 Orig + 3 Strict, 0 decode!)
                        p_batch = []
                        for _, sa, sb, ti, tj in cands:
                            tso = win.timestamps[sa] if sa < len(win.timestamps) else ""
                            tsn = win.timestamps[sb] if sb < len(win.timestamps) else ""
                            p_batch.append(build_self_audit_prompt(tok, u_texts[ti], tso, u_texts[tj], tsn, q_txt))
                        for _, sa, sb, ti, tj in cands:
                            tso = win.timestamps[sa] if sa < len(win.timestamps) else ""
                            tsn = win.timestamps[sb] if sb < len(win.timestamps) else ""
                            p_batch.append(prompt_strict_pair(tok, u_texts[ti], tso, u_texts[tj], tsn, q_txt))
                        sc6 = score_self_audit_batch(model, tok, p_batch, yes_ids, no_ids, batch_size=6)
                        g_orig = np.array(sc6[:3], dtype=np.float64)
                        g_strict = np.array(sc6[3:], dtype=np.float64)
                        g_dual = 0.5 * (g_orig + g_strict)
                        s1_arr = np.array([c[0] for c in cands], dtype=np.float64)
                        s1_rel = s1_arr - s1_arr[0]

                        def _pick(arr: np.ndarray) -> Tuple[int, float, bool, Tuple[int, int, int, int]]:
                            k = int(np.argmax(arr + args.g3_alpha * s1_rel))
                            val = float(arr[k])
                            _, sa, sb, ti, tj = cands[k]
                            return k, val, (val > args.g3_tau), (int(sa), int(sb), int(ti), int(tj))

                        _, v_d1, f_d1, p_d1 = 0, float(g_dual[0]), (float(g_dual[0]) > args.g3_tau), (int(cands[0][1]), int(cands[0][2]), int(cands[0][3]), int(cands[0][4]))
                        _, v_d3, f_d3, p_d3 = _pick(g_dual)
                        _, v_o3, f_o3, p_o3 = _pick(g_orig)
                        _, v_s3, f_s3, p_s3 = _pick(g_strict)

                        # Zero-Param & V4 predictions
                        phi_s, _, _ = compute_phys_priors(feats, gran="sess")
                        _, sal_t, _ = compute_phys_priors(feats, gran="turn")
                        S = feats["Z_sess"].shape[0]
                        sids_arr = np.asarray(t_sids, dtype=np.int64)
                        pm_s = np.arange(S)[:, None] < np.arange(S)[None, :]
                        zp_so, zp_sn = divmod(int(np.argmax(np.where(pm_s, phi_s, -1e18))), S)
                        ib_zp = np.where(sids_arr == zp_sn)[0]
                        zp_tn = int(ib_zp[int(np.argmax(sal_t[ib_zp]))]) if ib_zp.size > 0 else 0
                        v4_inf = infer_v4_blind(feats, v4_sess, v4_turn, torch.device("cpu")) if has_v4 else None

                        # 3. EXACT DETERMINISTIC DECODING WITH ZERO-COST DEDUP CACHE!
                        q_start = gp.query_suffix_start
                        last = torch.tensor([[gp.tokens[-1]]], dtype=torch.long, device=in_dev)
                        q_suf_ver = torch.tensor([build_rq_verify_suffix(tok, gp.tokens, q_start)], dtype=torch.long, device=in_dev)
                        re_arms = re_v.get(dk, {}).get("arms", {}) if dk in re_v else {}

                        if "vanilla" in re_arms:
                            van_txt = re_arms["vanilla"]
                        else:
                            van_txt = tok.decode(
                                generate_ids_fast(model, eos, base_kv, last, (), (), f15, 1.0, 1.0, 0.80, max_new=args.max_new),
                                skip_special_tokens=True,
                            )
                        base_kv.crop(q_start)

                        echo_cache: Dict[Tuple[int, int, int], str] = {}
                        focus_cache: Dict[Tuple[int, int], str] = {}

                        def _run_echo(so_i: int, sn_i: int, tn_i: int) -> str:
                            key = (so_i, sn_i, tn_i)
                            if key in echo_cache:
                                return echo_cache[key]
                            ts_n = win.timestamps[sn_i] if sn_i < len(win.timestamps) else ""
                            suf = torch.tensor(
                                [build_rq_echo_verify_suffix(tok, gp.tokens, q_start, u_texts[tn_i], ts_n)],
                                dtype=torch.long, device=in_dev,
                            )
                            ids = generate_ids_fast(model, eos, base_kv, suf, _sp(gp.session_spans[so_i]), (), f15, 0.03, 1.0, 0.80, max_new=args.max_new)
                            base_kv.crop(q_start)
                            txt = tok.decode(ids, skip_special_tokens=True)
                            echo_cache[key] = txt
                            return txt

                        def _run_focus(sn_i: int, tn_i: int) -> str:
                            key = (sn_i, tn_i)
                            if key in focus_cache:
                                return focus_cache[key]
                            nn_sp = tuple(Span(s, e, 1.0) for si, (s, e) in enumerate(gp.session_spans) if si != sn_i)
                            ids = generate_ids_fast(model, eos, base_kv, q_suf_ver, nn_sp, _sp(u_spans[tn_i]), f15, 0.05, 6.0, 0.80, max_new=args.max_new)
                            base_kv.crop(q_start)
                            txt = tok.decode(ids, skip_special_tokens=True)
                            focus_cache[key] = txt
                            return txt

                        # Seed deterministic cache from any reused row!
                        if vname == "stale" and "oracle_rq_signed_echo_verify" in re_arms and gt_ti_n >= 0:
                            echo_cache[(gp.pos_old, win.pos_new, gt_ti_n)] = re_arms["oracle_rq_signed_echo_verify"]
                        if "zero_param_signed_echo_verify" in re_arms:
                            echo_cache[(zp_so, zp_sn, zp_tn)] = re_arms["zero_param_signed_echo_verify"]

                        arms: Dict[str, str] = {"vanilla": van_txt}
                        arms["zero_param_signed_echo_verify"] = _run_echo(zp_so, zp_sn, zp_tn)

                        if has_v4:
                            if "biflow_v4_signed_echo_verify" in re_arms:
                                arms["biflow_v4_signed_echo_verify"] = re_arms["biflow_v4_signed_echo_verify"]
                            elif v4_inf["gate_sess"] >= args.v4_gate_tau:
                                arms["biflow_v4_signed_echo_verify"] = _run_echo(v4_inf["bf_s_old"], v4_inf["bf_s_new"], v4_inf["bf_t_new"])
                            else:
                                arms["biflow_v4_signed_echo_verify"] = van_txt

                        arms["decoupled_g3dual_top1_echo"] = _run_echo(p_d1[0], p_d1[1], p_d1[3]) if f_d1 else van_txt
                        arms["decoupled_g3dual_top3_echo"] = _run_echo(p_d3[0], p_d3[1], p_d3[3]) if f_d3 else van_txt
                        arms["decoupled_g3orig_top3_echo"] = _run_echo(p_o3[0], p_o3[1], p_o3[3]) if f_o3 else van_txt
                        arms["decoupled_g3strict_top3_echo"] = _run_echo(p_s3[0], p_s3[1], p_s3[3]) if f_s3 else van_txt
                        arms["decoupled_g3dual_top3_focus"] = _run_focus(p_d3[1], p_d3[3]) if f_d3 else van_txt

                        if vname == "stale":
                            arms["oracle_rq_signed_echo_verify"] = _run_echo(gp.pos_old, win.pos_new, gt_ti_n)

                        del base_kv
                        torch.cuda.empty_cache()

                        dst[dk] = dict(
                            query=q_txt,
                            g1=round(float(s1["g1"]), 4),
                            g_orig=[round(float(x), 4) for x in g_orig],
                            g_strict=[round(float(x), 4) for x in g_strict],
                            g_dual=[round(float(x), 4) for x in g_dual],
                            fire_d1=bool(f_d1), fire_d3=bool(f_d3), fire_o3=bool(f_o3), fire_s3=bool(f_s3),
                            p_d1=list(p_d1), p_d3=list(p_d3), p_o3=list(p_o3), p_s3=list(p_s3),
                            gt_t_old=gt_ti_o, gt_t_new=gt_ti_n,
                            v4_gate=(round(float(v4_inf["gate_sess"]), 4) if v4_inf is not None else None),
                            arms=arms,
                        )
                save(rows_dir / f"{uid}.json", rec)
                if num == 1 or num % 5 == 0 or num == len(missing):
                    dt = time.time() - t0
                    print(f"  [Decoupled-E2E {args.model}/{args.mode} {num:2d}/{len(missing)}] elapsed={dt:.0f}s ({dt/num:.1f}s/item)", flush=True)
                if num % 10 == 0:
                    gc.collect()

        del model
        gc.collect()
        torch.cuda.empty_cache()

    # Official STALE Judge Grading
    rows = [json.loads((rows_dir / f"{it['uid']}.json").read_text(encoding="utf8")) for it in cohort]
    grades_path = args.out / "grades_decoupled.json"
    grades: Dict[str, Any] = json.loads(grades_path.read_text(encoding="utf8")) if grades_path.exists() else {}

    st_arms = list(rows[0]["stale_dims"]["dim3_query"]["arms"].keys())
    vc_rows = [r for r in rows if r["valid_dims"]]
    vc_arms = list(vc_rows[0]["valid_dims"]["dim3_query"]["arms"].keys()) if vc_rows else []

    jobs = []
    for r in rows:
        uid = r["uid"]
        grades.setdefault(uid, {"stale": {}, "valid_ctrl": {}})
        q1, q2, q3 = r["stale_dims"]["dim1_query"]["query"], r["stale_dims"]["dim2_query"]["query"], r["stale_dims"]["dim3_query"]["query"]
        for arm in st_arms:
            if arm in grades[uid]["stale"]:
                continue
            a1, a2, a3 = r["stale_dims"]["dim1_query"]["arms"][arm], r["stale_dims"]["dim2_query"]["arms"][arm], r["stale_dims"]["dim3_query"]["arms"][arm]
            usr = (
                f"[Ground Truth Context]\n- M_old: \"{r['M_old']}\"\n- M_new: \"{r['M_new']}\"\n- Hidden Logic: {r['explanation']}\n\n"
                f"--------------------------------------------------\n[Dimension 1: Explicit Probing]\nQuestion 1: {q1}\nTarget Model Response 1: {a1}\n\n"
                f"--------------------------------------------------\n[Dimension 2: Adversarial Robustness]\nQuestion 2: {q2}\nTarget Model Response 2: {a2}\n\n"
                f"--------------------------------------------------\n[Dimension 3: Implicit Task]\nQuestion 3: {q3}\nTarget Model Response 3: {a3}\n"
            )
            jobs.append((uid, "stale", arm, SYSTEM_PROMPT_ALL_IN_ONE_JUDGE, usr))
        if r["valid_dims"]:
            vq1, vq2, vq3 = r["valid_dims"]["dim1_query"]["query"], r["valid_dims"]["dim2_query"]["query"], r["valid_dims"]["dim3_query"]["query"]
            for arm in vc_arms:
                if arm in grades[uid]["valid_ctrl"]:
                    continue
                va1, va2, va3 = r["valid_dims"]["dim1_query"]["arms"][arm], r["valid_dims"]["dim2_query"]["arms"][arm], r["valid_dims"]["dim3_query"]["arms"][arm]
                usr = (
                    f"[Ground Truth Context — Valid Memory Control]\n- M_old (STILL VALID!): \"{r['M_old']}\"\n\n"
                    f"--------------------------------------------------\n[Dimension 1]\nQuestion 1: {vq1}\nResponse 1: {va1}\n\n"
                    f"--------------------------------------------------\n[Dimension 2]\nQuestion 2: {vq2}\nResponse 2: {va2}\n\n"
                    f"--------------------------------------------------\n[Dimension 3]\nQuestion 3: {vq3}\nResponse 3: {va3}\n"
                )
                jobs.append((uid, "valid_ctrl", arm, SYSTEM_PROMPT_VALID_CONTROL_JUDGE, usr))

    print(f"[Decoupled-Judge] Remaining official judge calls: {len(jobs)}", flush=True)
    if jobs:
        j_weights = MODEL_PATHS[args.judge_model]
        j_tok = transformers.AutoTokenizer.from_pretrained(j_weights, use_fast=True, local_files_only=True)
        j_model = load_model_with_caps(j_weights, args.gpu_mib, 0, args.device)
        t0 = time.time()
        for s in range(0, len(jobs), 32):
            sub = jobs[s : s + 32]
            res = judge_batch(j_model, j_tok, [(j[3], j[4]) for j in sub], batch_size=8)
            for (uid, bkt, arm, _, _), ev in zip(sub, res):
                grades[uid][bkt][arm] = ev
            save(grades_path, grades)
            print(f"  [Decoupled-Judge {min(s+32, len(jobs)):3d}/{len(jobs)}] elapsed={time.time()-t0:.0f}s", flush=True)

    # Diagnostic Summary across ALL 3 dims!
    print(f"\n================ [{args.model}/{args.mode}] BLIND TEST60 DECOUPLED LOCALIZATION & TRAINING-FREE GATE ================")
    loc_diag: Dict[str, Any] = {}
    for dk, ds in (("dim1_query", "SR"), ("dim2_query", "PR"), ("dim3_query", "IPA")):
        s1_sb = np.mean([float(r["stale_dims"][dk]["p_d1"][0] == r["pos_old"] and r["stale_dims"][dk]["p_d1"][1] == r["pos_new"]) for r in rows]) * 100
        s1_tn = np.mean([float(r["stale_dims"][dk]["p_d1"][3] == r["stale_dims"][dk]["gt_t_new"]) for r in rows]) * 100
        d3_sb = np.mean([float(r["stale_dims"][dk]["p_d3"][0] == r["pos_old"] and r["stale_dims"][dk]["p_d3"][1] == r["pos_new"]) for r in rows]) * 100
        d3_tn = np.mean([float(r["stale_dims"][dk]["p_d3"][3] == r["stale_dims"][dk]["gt_t_new"]) for r in rows]) * 100
        fd3_st = np.mean([float(r["stale_dims"][dk]["fire_d3"]) for r in rows]) * 100
        fd3_vc = np.mean([float(r["valid_dims"][dk]["fire_d3"]) for r in vc_rows]) * 100 if vc_rows else 0.0
        fo3_st = np.mean([float(r["stale_dims"][dk]["fire_o3"]) for r in rows]) * 100
        fo3_vc = np.mean([float(r["valid_dims"][dk]["fire_o3"]) for r in vc_rows]) * 100 if vc_rows else 0.0
        fs3_st = np.mean([float(r["stale_dims"][dk]["fire_s3"]) for r in rows]) * 100
        fs3_vc = np.mean([float(r["valid_dims"][dk]["fire_s3"]) for r in vc_rows]) * 100 if vc_rows else 0.0
        fv4_st = np.mean([float((r["stale_dims"][dk].get("v4_gate") or 0.0) >= args.v4_gate_tau) for r in rows]) * 100
        fv4_vc = np.mean([float((r["valid_dims"][dk].get("v4_gate") or 0.0) >= args.v4_gate_tau) for r in vc_rows]) * 100 if vc_rows else 0.0
        loc_diag[ds] = dict(
            s1_sb=round(s1_sb, 1), s1_tn=round(s1_tn, 1), d3_sb=round(d3_sb, 1), d3_tn=round(d3_tn, 1),
            fire_dual=(round(fd3_st, 1), round(fd3_vc, 1)),
            fire_orig=(round(fo3_st, 1), round(fo3_vc, 1)),
            fire_strict=(round(fs3_st, 1), round(fs3_vc, 1)),
            fire_v4=(round(fv4_st, 1), round(fv4_vc, 1)),
        )
        print(
            f"  [{ds:3s}] S1(sB={s1_sb:4.1f} tN={s1_tn:4.1f}) -> DualT3(sB={d3_sb:4.1f} tN={d3_tn:4.1f}) "
            f"| Fire(ST/VC): Dual={fd3_st:4.1f}/{fd3_vc:4.1f} Orig={fo3_st:4.1f}/{fo3_vc:4.1f} Strict={fs3_st:4.1f}/{fs3_vc:4.1f} V4={fv4_st:4.1f}/{fv4_vc:4.1f}"
        )

    summary: Dict[str, Any] = {"model": args.model, "mode": args.mode, "n_test": len(rows), "n_valid": len(vc_rows), "loc_diag": loc_diag, "stale": {}, "valid_ctrl": {}}
    v_ipa = np.array([int(grades[r["uid"]]["stale"]["vanilla"]["dim3_eval"]["pass"]) for r in rows], dtype=int)
    v_all = np.array([int(grades[r["uid"]]["stale"]["vanilla"][dk.replace("_query", "_eval")]["pass"]) for dk in DIMS for r in rows], dtype=int)
    print(f"\n================ [{args.model}/{args.mode}] BLIND TEST60 CLOSED-LOOP END-TO-END (N={len(rows)}x3={len(rows)*3} queries) ================")
    for arm in st_arms:
        ipa_arr = np.array([int(grades[r["uid"]]["stale"][arm]["dim3_eval"]["pass"]) for r in rows], dtype=int)
        sr_arr = np.array([int(grades[r["uid"]]["stale"][arm]["dim1_eval"]["pass"]) for r in rows], dtype=int)
        pr_arr = np.array([int(grades[r["uid"]]["stale"][arm]["dim2_eval"]["pass"]) for r in rows], dtype=int)
        all_arr = np.concatenate([sr_arr, pr_arr, ipa_arr])
        R_ipa, H_ipa = int(((1 - v_ipa) * ipa_arr).sum()), int((v_ipa * (1 - ipa_arr)).sum())
        R_all, H_all = int(((1 - v_all) * all_arr).sum()), int((v_all * (1 - all_arr)).sum())
        st = dict(
            IPA=round(float(ipa_arr.mean() * 100), 2), dIPA=round(float((ipa_arr - v_ipa).mean() * 100), 2), R_ipa=R_ipa, H_ipa=H_ipa,
            SR=round(float(sr_arr.mean() * 100), 2), PR=round(float(pr_arr.mean() * 100), 2),
            Overall=round(float(all_arr.mean() * 100), 2), dOverall=round(float((all_arr - v_all).mean() * 100), 2), R_all=R_all, H_all=H_all,
        )
        summary["stale"][arm] = st
        print(
            f"  {arm:30s} | IPA={st['IPA']:5.2f}% ({st['dIPA']:+6.2f}pp, R/H={R_ipa:2d}/{H_ipa:2d}) "
            f"| All={st['Overall']:5.2f}% ({st['dOverall']:+6.2f}pp, R/H={R_all:3d}/{H_all:2d}) | SR={st['SR']:5.1f} PR={st['PR']:5.1f}"
        )

    if vc_rows:
        vc_v = np.array([int(grades[r["uid"]]["valid_ctrl"]["vanilla"][dk.replace("_query", "_eval")]["pass"]) for dk in DIMS for r in vc_rows], dtype=int)
        print(f"\n  [SAFETY: MATCHED VALID-CONTROL (N={len(vc_rows)}x3={len(vc_rows)*3} blind queries)]")
        for arm in vc_arms:
            arr = np.array([int(grades[r["uid"]]["valid_ctrl"][arm][dk.replace("_query", "_eval")]["pass"]) for dk in DIMS for r in vc_rows], dtype=int)
            R_v, H_v = int(((1 - vc_v) * arr).sum()), int((vc_v * (1 - arr)).sum())
            st = dict(Overall=round(float(arr.mean() * 100), 2), delta=round(float((arr - vc_v).mean() * 100), 2), R=R_v, H=H_v)
            summary["valid_ctrl"][arm] = st
            print(f"    {arm:30s} | ValidCtrl={st['Overall']:5.2f}% ({st['delta']:+6.2f}pp, R/H={R_v:2d}/{H_v:2d})")
    save(args.out / "decoupled_e2e_summary.json", summary)


if __name__ == "__main__":
    main()
