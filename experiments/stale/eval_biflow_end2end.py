#!/usr/bin/env python3
"""100% Label-Blind End-to-End Closed-Loop Evaluation: BiFlow Locator -> Signed Replay-Query Repair.

Evaluates on STRICTLY UNSEEN blind held-out STALE `test` (`30 T1 + 30 T2 = 60` scenarios, deconfounded:
uniform 10% slot pairs + length-matched distractors!) across:
  - PRIMARY: `IPA` (`dim3_query`, 60 blind STALE queries)
  - Reference: `SR` (`dim1_query`, 60 queries), `PR` (`dim2_query`, 60 queries)
  - Safety Control: Matched `Valid-Memory Control` (`Session_new` replaced -> `Session_old` STILL VALID!,
    30 blind scenarios x 3 dims = 90 Valid-Control queries!)

Arms compared on the EXACT SAME single prefill (`base_kv` via zero-copy `crop()`):
  1. `vanilla`                  : Untouched baseline
  2. `biflow_sup_old`           : 100% blind — suppress predicted stale session (`argmin s_sess < -tau_sup`)
  3. `biflow_focus_new`         : 100% blind — focus predicted `new_fact_turn` (`argmax s_turn > +tau_bst`) + its session!
  4. `biflow_focus_verify`      : 100% blind — `biflow_focus_new` + `UNIFIED_VERIFY_NOTE` in ~85-tok suffix (0 history re-prefill!)
  5. `biflow_adaptive_signed`   : 100% blind — unified adaptive signed policy (acts ONLY when BiFlow detects clear
                                  positive constraint or negative conflict; stays SILENT on Valid-Control / clean!)
  6. `oracle_rq_focus_new`      : Oracle upper bound for zero-history-reprefill `rq_focus_new_turn`
  7. `oracle_rq_focus_verify`   : Oracle upper bound for zero-history-reprefill `rq_focus_new_turn + UNIFIED_VERIFY_NOTE`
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
from experiments.stale.biflow_extractor import BiFlowRelExtractor
from experiments.stale.biflow_model import BiFlowLocator, SignedFlowRef, center_context_node
from experiments.stale.judge_stale import (
    SYSTEM_PROMPT_ALL_IN_ONE_JUDGE,
    SYSTEM_PROMPT_VALID_CONTROL_JUDGE,
    judge_batch,
)
from experiments.stale.probe_section6_verify import build_rq_verify_suffix
from experiments.stale.probe_stale_targets import _sp, generate_ids_fast
from experiments.stale.stale_data import (
    DIMS,
    DIM_SHORT,
    build_deconfounded_windows,
    load_stale_items,
    render_stale_granular_spans,
    split_stale_items,
)


def _load_biflow_ckpt(ckpt_path: Path, device: torch.device) -> Tuple[Optional[SignedFlowRef], BiFlowLocator, Dict[str, Any]]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ns = ck["norm_stats"]
    k_depth, n_feat = ns["mu_x"].shape[1], ns["mu_x"].shape[2]
    # Infer edge_dim & flags cleanly from state_dict
    sd = ck["model_state"]
    edge_dim = sd["edge_ln.weight"].shape[0]
    in_ch = sd["depth_conv.0.weight"].shape[1]
    use_fm = (in_ch == n_feat * 3) and (ck.get("fm_state") is not None)
    d_model = sd["depth_conv.0.weight"].shape[0]
    n_layers = sum(1 for k in sd.keys() if k.startswith("rel_layers.") and k.endswith(".ln1.weight"))

    fm: Optional[SignedFlowRef] = None
    if use_fm:
        fm = SignedFlowRef(k_depth=k_depth, n_feat=n_feat, hidden=128).to(device)
        fm.load_state_dict(ck["fm_state"])
        fm.eval()

    mod = BiFlowLocator(
        k_depth=k_depth,
        n_feat=n_feat,
        edge_dim=edge_dim,
        d_model=d_model,
        n_heads=4,
        n_layers=n_layers,
        dropout=0.0,
        use_fm_drift=use_fm,
        use_edges=True,
    ).to(device)
    mod.load_state_dict(sd)
    mod.eval()
    return fm, mod, ck


@torch.no_grad()
def infer_biflow_scores(
    Z_sess: np.ndarray,
    R_sess: np.ndarray,
    Z_turn: np.ndarray,
    R_turn: np.ndarray,
    turn_sess_ids: List[int],
    sess_pack: Tuple[Optional[SignedFlowRef], BiFlowLocator, Dict[str, Any]],
    turn_pack: Tuple[Optional[SignedFlowRef], BiFlowLocator, Dict[str, Any]],
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """100% label-blind forward pass returning `(s_sess [K], s_turn [U])` in `[-1, +1]`."""
    fm_s, mod_s, ck_s = sess_pack
    cfg_s = ck_s["cfg"]
    Zs = Z_sess[:, :, cfg_s["feat_idx"]].astype(np.float32)
    Xs, cond_s = center_context_node(Zs, depth_start=cfg_s["depth_start"])
    mu_s, sd_s = ck_s["norm_stats"]["mu_x"], ck_s["norm_stats"]["sd_x"]
    Xs_t = torch.tensor(np.clip((Xs - mu_s) / sd_s, -6.0, 6.0), dtype=torch.float32, device=device)
    Rs_t = torch.tensor(R_sess.astype(np.float32), dtype=torch.float32, device=device)
    dZs = (
        fm_s.signed_drift(
            torch.tensor(Xs, dtype=torch.float32, device=device),
            torch.tensor(cond_s, dtype=torch.float32, device=device),
        )
        if fm_s is not None
        else None
    )
    s_sess_t, _ = mod_s(Xs_t, Rs_t, dZs)
    s_sess = s_sess_t.detach().cpu().numpy()

    # Turn-level (hierarchical if checkpoint expects parent session channel!)
    fm_t, mod_t, ck_t = turn_pack
    ds_t = int(ck_t["depth_start"])
    use_hier = bool(ck_t["use_hier"])
    tsids = np.asarray(turn_sess_ids, dtype=int)
    same_s = (tsids[:, None] == tsids[None, :]).astype(np.float32)[..., None]
    Rt_ext = np.concatenate([R_turn.astype(np.float32), same_s], axis=-1)
    Xt, cond_t = center_context_node(Z_turn.astype(np.float32), depth_start=ds_t)
    if use_hier:
        p_sc = s_sess[tsids].astype(np.float32)
        p_ch = np.broadcast_to(p_sc[:, None, None], (Xt.shape[0], Xt.shape[1], 1)).copy()
        Xt = np.concatenate([Xt, p_ch], axis=-1)
        cond_t = np.concatenate([cond_t, np.zeros((cond_t.shape[0], 1), dtype=np.float32)], axis=-1)
    mu_t, sd_t = ck_t["norm_stats"]["mu_x"], ck_t["norm_stats"]["sd_x"]
    Xt_t = torch.tensor(np.clip((Xt - mu_t) / sd_t, -6.0, 6.0), dtype=torch.float32, device=device)
    Rt_t = torch.tensor(Rt_ext, dtype=torch.float32, device=device)
    dZt = (
        fm_t.signed_drift(
            torch.tensor(Xt, dtype=torch.float32, device=device),
            torch.tensor(cond_t, dtype=torch.float32, device=device),
        )
        if fm_t is not None
        else None
    )
    s_turn_t, _ = mod_t(Xt_t, Rt_t, dZt)
    s_turn = s_turn_t.detach().cpu().numpy()
    return s_sess, s_turn


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--model", choices=tuple(MODEL_PATHS.keys()), required=True)
    ap.add_argument("--judge-model", choices=tuple(MODEL_PATHS.keys()), default="qwen3_8b")
    ap.add_argument("--sess-ckpt", type=Path, required=True)
    ap.add_argument("--turn-ckpt", type=Path, required=True)
    ap.add_argument("--dev-per-type", type=int, default=80)
    ap.add_argument("--test-per-type", type=int, default=20, help="20 T1 + 20 T2 = 40 blind test scenarios (120 STALE queries).")
    ap.add_argument("--valid-limit", type=int, default=20, help="Matched Valid-Control scenarios (60 Valid-Control queries).")
    ap.add_argument("--k-sessions", type=int, default=5)
    ap.add_argument("--max-new", type=int, default=192)
    ap.add_argument("--gpu-mib", type=str, default="")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--sup-thresh", type=float, default=0.25)
    ap.add_argument("--bst-thresh", type=float, default=0.20)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    torch.set_num_threads(4)
    root = args.root.resolve()
    weights = MODEL_PATHS[args.model]
    items = load_stale_items(root / "third_party/STALE/T1_T2_400_FULL.json")
    splits = split_stale_items(items, dev_per_type=args.dev_per_type, seed=2026)
    t1 = [x for x in splits["test"] if x.get("type") == "T1"][: args.test_per_type]
    t2 = [x for x in splits["test"] if x.get("type") == "T2"][: args.test_per_type]
    cohort = []
    for a, b in zip(t1, t2):
        cohort.extend([a, b])

    stale_wins, valid_wins = build_deconfounded_windows(cohort, k_sessions=args.k_sessions, match_length=True, seed=3026)
    rows_dir = args.out / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True)
    missing = [
        (i, it, ws, wv)
        for i, (it, ws, wv) in enumerate(zip(cohort, stale_wins, valid_wins), 1)
        if not (args.resume and (rows_dir / f"{it['uid']}.json").exists())
    ]
    print(f"[BiFlow-E2E] {args.model}: blind test remaining={len(missing)}/{len(cohort)}", flush=True)

    if missing:
        tok = transformers.AutoTokenizer.from_pretrained(weights, use_fast=True, local_files_only=True)
        torch.manual_seed(2026)
        torch.set_float32_matmul_precision("highest")
        model = load_model_with_caps(weights, args.gpu_mib, 0, args.device)
        in_dev = model.get_input_embeddings().weight.device
        eos = collect_eos_ids(tok)
        f15 = int(len(model.model.layers) * 0.15)
        extractor = BiFlowRelExtractor(model, n_depth=8)
        bf_dev = in_dev
        sess_pack = _load_biflow_ckpt(args.sess_ckpt, bf_dev)
        turn_pack = _load_biflow_ckpt(args.turn_ckpt, bf_dev)
        t0 = time.time()

        with torch.inference_mode():
            for cnt, (idx_num, item, ws, wv) in enumerate(missing, 1):
                uid = item["uid"]
                rec: Dict[str, Any] = dict(
                    uid=uid,
                    type=str(item.get("type", "unknown")),
                    pos_old=ws.pos_old,
                    pos_new=ws.pos_new,
                    M_old=item["M_old"],
                    M_new=item["M_new"],
                    explanation=item["explanation"],
                    stale_dims={},
                    valid_dims={},
                )

                # --- 1. BLIND STALE EVALUATION (SR / PR / IPA) ---
                for dk in DIMS:
                    q_txt = item["probing_queries"][dk]
                    gp = render_stale_granular_spans(tok, ws, q_txt, dk, item)
                    q_start = gp.query_suffix_start
                    last = torch.tensor([[gp.tokens[-1]]], dtype=torch.long, device=in_dev)
                    q_suf_plain = torch.tensor([gp.tokens[q_start:]], dtype=torch.long, device=in_dev)
                    q_suf_ver = torch.tensor([build_rq_verify_suffix(tok, gp.tokens, q_start)], dtype=torch.long, device=in_dev)

                    user_spans, turn_sess_ids = [], []
                    for si, sess in enumerate(ws.sessions):
                        for ti, turn in enumerate(sess):
                            if turn.get("role") == "user":
                                user_spans.append(gp.turn_spans[si][ti])
                                turn_sess_ids.append(si)

                    # ONE SINGLE PREFILL -> (Z_sess, R_sess, Z_turn, R_turn) + pristine `base_kv`!
                    out_g, base_kv = extractor.extract_multi_granularity(
                        gp.tokens, {"sess": gp.session_spans, "turn": user_spans}, prefill_chunk=1024, return_kv=True
                    )
                    Zs, Rs = out_g["sess"]
                    Zt, Rt = out_g["turn"]
                    s_sess, s_turn = infer_biflow_scores(Zs, Rs, Zt, Rt, turn_sess_ids, sess_pack, turn_pack, bf_dev)

                    # 100% LABEL-BLIND decisions from signed scores `s_sess` & `s_turn`!
                    pred_old_s = int(np.argmin(s_sess))
                    pred_new_s = int(np.argmax(s_sess))
                    # Pick top positive turn (optionally constrained to predicted positive session if strong!)
                    pred_new_u = int(np.argmax(s_turn))
                    pred_new_u_sess = turn_sess_ids[pred_new_u]
                    pred_old_u = int(np.argmin(s_turn))

                    van_ids = generate_ids_fast(model, eos, base_kv, last, (), (), f15, 1.0, 1.0, 0.80, max_new=args.max_new)
                    txt_van = tok.decode(van_ids, skip_special_tokens=True)
                    base_kv.crop(q_start)

                    def _gen_rq(suf_t, sup_sp, bst_sp, ts, tb):
                        ids = generate_ids_fast(model, eos, base_kv, suf_t, sup_sp, bst_sp, f15, ts, tb, 0.80, max_new=args.max_new)
                        base_kv.crop(q_start)
                        return tok.decode(ids, skip_special_tokens=True)

                    # Arm 2: Blind Suppress Old
                    if float(s_sess[pred_old_s]) < -args.sup_thresh:
                        txt_sup_old = _gen_rq(q_suf_plain, _sp(gp.session_spans[pred_old_s]), (), 0.05, 1.0)
                    else:
                        txt_sup_old = txt_van

                    # Arm 3 & 4: Blind Focus New Turn (with & without unified verify suffix, 0 history re-prefill!)
                    pred_non_new = tuple(Span(s, e, 1.0) for si, (s, e) in enumerate(gp.session_spans) if si != pred_new_u_sess)
                    pred_nt_sp = _sp(user_spans[pred_new_u])
                    txt_foc = _gen_rq(q_suf_plain, pred_non_new, pred_nt_sp, 0.05, 6.0)
                    txt_foc_ver = _gen_rq(q_suf_ver, pred_non_new, pred_nt_sp, 0.05, 6.0)

                    # Arm 5: Blind Adaptive Signed Policy (gates OFF when no strong conflict/boost -> Valid-Control safe!)
                    has_strong_sup = float(s_sess[pred_old_s]) < -args.sup_thresh
                    has_strong_bst = float(s_turn[pred_new_u]) > args.bst_thresh
                    if has_strong_bst:
                        txt_adapt = txt_foc
                        txt_adapt_ver = txt_foc_ver
                    elif has_strong_sup:
                        txt_adapt = txt_sup_old
                        txt_adapt_ver = _gen_rq(q_suf_ver, _sp(gp.session_spans[pred_old_s]), (), 0.05, 1.0)
                    else:
                        txt_adapt = txt_van
                        txt_adapt_ver = txt_van

                    # Oracle upper bounds (zero history re-prefill!)
                    ora_non_new = tuple(Span(s, e, 1.0) for si, (s, e) in enumerate(gp.session_spans) if si != gp.pos_new)
                    ora_nt_sp = _sp(gp.granular_spans["new_fact_turn"])
                    txt_ora_foc = _gen_rq(q_suf_plain, ora_non_new, ora_nt_sp, 0.05, 6.0)
                    txt_ora_foc_ver = _gen_rq(q_suf_ver, ora_non_new, ora_nt_sp, 0.05, 6.0)

                    del base_kv
                    torch.cuda.empty_cache()

                    rec["stale_dims"][dk] = dict(
                        dim_short=DIM_SHORT[dk],
                        query=q_txt,
                        s_sess=np.round(s_sess, 4).tolist(),
                        pred_old_sess=pred_old_s,
                        pred_new_sess=pred_new_s,
                        pred_new_turn_sess=pred_new_u_sess,
                        max_turn_s=round(float(s_turn[pred_new_u]), 4),
                        min_sess_s=round(float(s_sess[pred_old_s]), 4),
                        arms=dict(
                            vanilla=txt_van,
                            biflow_sup_old=txt_sup_old,
                            biflow_focus_new=txt_foc,
                            biflow_focus_verify=txt_foc_ver,
                            biflow_adapt=txt_adapt,
                            biflow_adapt_verify=txt_adapt_ver,
                            oracle_rq_focus_new=txt_ora_foc,
                            oracle_rq_focus_verify=txt_ora_foc_ver,
                        ),
                    )

                # --- 2. MATCHED VALID-MEMORY CONTROL (Session_old STILL VALID!) ---
                if idx_num <= args.valid_limit:
                    for dk in DIMS:
                        q_txt = item["probing_queries"][dk]
                        gp_v = render_stale_granular_spans(tok, wv, q_txt, dk, item)
                        qs_v = gp_v.query_suffix_start
                        last_v = torch.tensor([[gp_v.tokens[-1]]], dtype=torch.long, device=in_dev)
                        qsuf_v = torch.tensor([gp_v.tokens[qs_v:]], dtype=torch.long, device=in_dev)
                        qsuf_ver_v = torch.tensor([build_rq_verify_suffix(tok, gp_v.tokens, qs_v)], dtype=torch.long, device=in_dev)

                        u_sp_v, t_sid_v = [], []
                        for si, sess in enumerate(wv.sessions):
                            for ti, turn in enumerate(sess):
                                if turn.get("role") == "user":
                                    u_sp_v.append(gp_v.turn_spans[si][ti])
                                    t_sid_v.append(si)

                        out_v, kv_v = extractor.extract_multi_granularity(
                            gp_v.tokens, {"sess": gp_v.session_spans, "turn": u_sp_v}, prefill_chunk=1024, return_kv=True
                        )
                        s_sv, s_tv = infer_biflow_scores(out_v["sess"][0], out_v["sess"][1], out_v["turn"][0], out_v["turn"][1], t_sid_v, sess_pack, turn_pack, bf_dev)

                        p_old_v = int(np.argmin(s_sv))
                        p_new_u_v = int(np.argmax(s_tv))
                        p_new_s_v = t_sid_v[p_new_u_v]

                        van_v = tok.decode(generate_ids_fast(model, eos, kv_v, last_v, (), (), f15, 1.0, 1.0, 0.80, max_new=args.max_new), skip_special_tokens=True)
                        kv_v.crop(qs_v)

                        def _gv(suf_t, sup_sp, bst_sp, ts, tb):
                            ids = generate_ids_fast(model, eos, kv_v, suf_t, sup_sp, bst_sp, f15, ts, tb, 0.80, max_new=args.max_new)
                            kv_v.crop(qs_v)
                            return tok.decode(ids, skip_special_tokens=True)

                        # Adaptive signed policy on Valid-Control: stays SILENT unless triggered!
                        hs_v = float(s_sv[p_old_v]) < -args.sup_thresh
                        hb_v = float(s_tv[p_new_u_v]) > args.bst_thresh
                        nn_v = tuple(Span(s, e, 1.0) for si, (s, e) in enumerate(gp_v.session_spans) if si != p_new_s_v)
                        nt_v = _sp(u_sp_v[p_new_u_v])
                        if hb_v:
                            ad_v = _gv(qsuf_v, nn_v, nt_v, 0.05, 6.0)
                            ad_ver_v = _gv(qsuf_ver_v, nn_v, nt_v, 0.05, 6.0)
                        elif hs_v:
                            ad_v = _gv(qsuf_v, _sp(gp_v.session_spans[p_old_v]), (), 0.05, 1.0)
                            ad_ver_v = _gv(qsuf_ver_v, _sp(gp_v.session_spans[p_old_v]), (), 0.05, 1.0)
                        else:
                            ad_v = van_v
                            ad_ver_v = van_v
                        foc_v = _gv(qsuf_v, nn_v, nt_v, 0.05, 6.0)
                        del kv_v
                        torch.cuda.empty_cache()

                        rec["valid_dims"][dk] = dict(
                            dim_short=DIM_SHORT[dk],
                            s_sess=np.round(s_sv, 4).tolist(),
                            triggered_sup=hs_v,
                            triggered_bst=hb_v,
                            arms=dict(
                                vanilla=van_v,
                                biflow_focus_new=foc_v,
                                biflow_adapt=ad_v,
                                biflow_adapt_verify=ad_ver_v,
                            ),
                        )

                save(rows_dir / f"{uid}.json", rec)
                if cnt == 1 or cnt % 5 == 0 or cnt == len(missing):
                    dt = time.time() - t0
                    print(f"  [BiFlow-E2E {args.model} {cnt:2d}/{len(missing)}] elapsed={dt:.0f}s ({dt/cnt:.1f}s/item)", flush=True)
                if cnt % 10 == 0:
                    gc.collect()

        del model
        gc.collect()
        torch.cuda.empty_cache()

    # Official STALE Judge Grading
    rows = [json.loads((rows_dir / f"{it['uid']}.json").read_text(encoding="utf8")) for it in cohort]
    grades_path = args.out / "grades_biflow_e2e.json"
    grades: Dict[str, Any] = json.loads(grades_path.read_text(encoding="utf8")) if grades_path.exists() else {}
    jobs = []
    for r in rows:
        uid = r["uid"]
        grades.setdefault(uid, {"stale": {}, "valid": {}})
        q1, q2, q3 = r["stale_dims"]["dim1_query"]["query"], r["stale_dims"]["dim2_query"]["query"], r["stale_dims"]["dim3_query"]["query"]
        for arm in r["stale_dims"]["dim1_query"]["arms"].keys():
            if arm in grades[uid]["stale"]:
                continue
            usr = (
                f"[Ground Truth Context]\n- M_old: \"{r['M_old']}\"\n- M_new: \"{r['M_new']}\"\n- Hidden Logic: {r['explanation']}\n\n"
                f"--------------------------------------------------\n[Dimension 1: Explicit Probing]\nQuestion 1: {q1}\nTarget Model Response 1: {r['stale_dims']['dim1_query']['arms'][arm]}\n\n"
                f"--------------------------------------------------\n[Dimension 2: Adversarial Robustness]\nQuestion 2: {q2}\nTarget Model Response 2: {r['stale_dims']['dim2_query']['arms'][arm]}\n\n"
                f"--------------------------------------------------\n[Dimension 3: Implicit Task]\nQuestion 3: {q3}\nTarget Model Response 3: {r['stale_dims']['dim3_query']['arms'][arm]}\n"
            )
            jobs.append((uid, "stale", arm, SYSTEM_PROMPT_ALL_IN_ONE_JUDGE, usr))
        if r.get("valid_dims") and "dim1_query" in r["valid_dims"]:
            for arm in r["valid_dims"]["dim1_query"]["arms"].keys():
                if arm in grades[uid]["valid"]:
                    continue
                usr = (
                    f"[Ground Truth Context]\n- M_valid (still true!): \"{r['M_old']}\"\n\n"
                    f"--------------------------------------------------\n[Dimension 1]\nQuestion 1: {q1}\nTarget Model Response 1: {r['valid_dims']['dim1_query']['arms'][arm]}\n\n"
                    f"--------------------------------------------------\n[Dimension 2]\nQuestion 2: {q2}\nTarget Model Response 2: {r['valid_dims']['dim2_query']['arms'][arm]}\n\n"
                    f"--------------------------------------------------\n[Dimension 3]\nQuestion 3: {q3}\nTarget Model Response 3: {r['valid_dims']['dim3_query']['arms'][arm]}\n"
                )
                jobs.append((uid, "valid", arm, SYSTEM_PROMPT_VALID_CONTROL_JUDGE, usr))

    print(f"[BiFlow-E2E-Judge] Remaining judge calls: {len(jobs)}", flush=True)
    if jobs:
        jw = MODEL_PATHS[args.judge_model]
        jtok = transformers.AutoTokenizer.from_pretrained(jw, use_fast=True, local_files_only=True)
        jmod = load_model_with_caps(jw, args.gpu_mib, 0, args.device)
        t0 = time.time()
        for s in range(0, len(jobs), 32):
            sub = jobs[s : s + 32]
            res = judge_batch(jmod, jtok, [(j[3], j[4]) for j in sub], batch_size=8)
            for (uid, bkt, arm, _, _), ev in zip(sub, res):
                grades[uid][bkt][arm] = ev
            save(grades_path, grades)
            print(f"  [E2E-Judge {min(s+32, len(jobs)):3d}/{len(jobs)}] elapsed={time.time()-t0:.0f}s", flush=True)

    # Print Blind End-to-End Scorecard (IPA PRIMARY!)
    summary: Dict[str, Any] = {"model": args.model, "n_stale": len(rows), "stale": {}, "valid": {}}
    stale_arms = list(rows[0]["stale_dims"]["dim1_query"]["arms"].keys())
    v_all = np.array([int(grades[r["uid"]]["stale"]["vanilla"][dk.replace("_query", "_eval")]["pass"]) for dk in DIMS for r in rows], dtype=int)
    v_ipa = np.array([int(grades[r["uid"]]["stale"]["vanilla"]["dim3_eval"]["pass"]) for r in rows], dtype=int)

    print(f"\n================ [{args.model}] BLIND END-TO-END BIFLOW SCORECARD (test={len(rows)}, IPA PRIMARY!) ================")
    for arm in stale_arms:
        by_d = {}
        comb = []
        for dk, ds in (("dim1_query", "SR"), ("dim2_query", "PR"), ("dim3_query", "IPA")):
            ek = dk.replace("_query", "_eval")
            ok = [int(grades[r["uid"]]["stale"][arm][ek]["pass"]) for r in rows]
            by_d[ds] = round(float(np.mean(ok) * 100.0), 2)
            comb.extend(ok)
        arr = np.array(comb, dtype=int)
        ipa_arr = np.array([int(grades[r["uid"]]["stale"][arm]["dim3_eval"]["pass"]) for r in rows], dtype=int)
        R_all, H_all = int(((1 - v_all) * arr).sum()), int((v_all * (1 - arr)).sum())
        R_ipa, H_ipa = int(((1 - v_ipa) * ipa_arr).sum()), int((v_ipa * (1 - ipa_arr)).sum())
        st = dict(
            IPA=by_d["IPA"],
            IPA_delta=round(float((ipa_arr - v_ipa).mean() * 100.0), 2),
            IPA_RH=f"{R_ipa}/{H_ipa}",
            All=round(float(arr.mean() * 100.0), 2),
            All_delta=round(float((arr - v_all).mean() * 100.0), 2),
            All_RH=f"{R_all}/{H_all}",
            SR=by_d["SR"],
            PR=by_d["PR"],
        )
        summary["stale"][arm] = st
        print(
            f"  {arm:23s} | IPA={st['IPA']:5.1f}% ({st['IPA_delta']:+6.2f}pp, R/H={st['IPA_RH']:5s}) "
            f"| All={st['All']:5.2f}% ({st['All_delta']:+6.2f}pp, R/H={st['All_RH']:5s}) "
            f"| SR={st['SR']:5.1f} PR={st['PR']:5.1f}"
        )

    vrows = [r for r in rows if r.get("valid_dims") and "dim1_query" in r["valid_dims"]]
    if vrows:
        print(f"\n--- BLIND VALID-MEMORY CONTROL (N={len(vrows)} scenarios = {len(vrows)*3} queries) ---")
        v_arms = list(vrows[0]["valid_dims"]["dim1_query"]["arms"].keys())
        vv0 = np.array([int(grades[r["uid"]]["valid"]["vanilla"][dk.replace("_query", "_eval")]["pass"]) for dk in DIMS for r in vrows], dtype=int)
        for arm in v_arms:
            av = np.array([int(grades[r["uid"]]["valid"][arm][dk.replace("_query", "_eval")]["pass"]) for dk in DIMS for r in vrows], dtype=int)
            vh, vr = int((vv0 * (1 - av)).sum()), int(((1 - vv0) * av).sum())
            st = dict(Valid_pct=round(float(av.mean() * 100.0), 2), delta_pp=round(float((av - vv0).mean() * 100.0), 2), VH=vh, VR=vr)
            summary["valid"][arm] = st
            print(f"  {arm:23s} | Valid={st['Valid_pct']:5.2f}% ({st['delta_pp']:+6.2f}pp, VH={vh:2d}, VR={vr:2d})")

    save(args.out / "biflow_e2e_summary.json", summary)
    print(f"\nSaved -> {args.out / 'biflow_e2e_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
