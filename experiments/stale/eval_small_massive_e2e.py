#!/usr/bin/env python3
"""Large-Scale Small-Model Blind Closed-Loop E2E Suite (Supports test60 + test140 = up to 200 Blind Scenarios!).

Evaluates the FULL Decoupled Architecture:
  - Stage 1: Pure Anti-Overfitting `M5c_SynCross_DirMH` (211p, trained 0.00% on LongMemEval!)
  - Stage 2: 100% Training-Free Intervention Gates (ZERO trained gate weights, universal tau=0.0!):
      1. `vanilla`                    : Untouched baseline
      2. `zero_param_echo`            : 0-param ungated baseline (shows ValidCtrl risk)
      3. `tf_g3orig_t3_echo`          : Training-Free `G3_Orig > 0` -> Full Bidirectional Signed Echo
      4. `tf_g3dual_t3_echo`          : Training-Free `G3_Dual > 0` -> Full Bidirectional Signed Echo
      5. `tf_g3strict_t3_echo`        : Training-Free `G3_Strict > 0` -> Full Bidirectional Signed Echo
      6. `tf_2tier_safe_echo`         : **2-TIER SAFETY-MATCHED** (Strict>0 -> Full Bidirectional;
                                        Orig>0 & Strict<=0 -> Non-Destructive Echo [keep Old KV intact!]; else Vanilla!)
      7. `tf_g1g3_doublelock_echo`    : **INTERNAL+SEMANTIC DOUBLE-LOCK** (`G1 > 0.05` AND `G3_Orig > 0` -> Full Bidir!)
      8. `tf_g3dual_t3_focus`         : Pure-Attention (`G3_Dual > 0` -> `focus_new + verify`, ZERO text echo!)
      9. `oracle_rq_signed_echo`      : Oracle Zero-History-Reprefill upper bound (STALE only)
  - Stage 3: Zero-History-Reprefill KV-Crop Replay (`0%` history re-prefill, exact deterministic dedup cache!).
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
    score_self_audit_batch,
)
from experiments.stale.biflow_v2_extractor import BiFlowV2Extractor, V2_EI, V2_NI
from experiments.stale.biflow_v3_fast import _ctx_norm_edge, _ctx_norm_node, _z1d, compute_phys_priors
from experiments.stale.extract_v2_dataset import get_split_cohort
from experiments.stale.judge_stale import (
    SYSTEM_PROMPT_ALL_IN_ONE_JUDGE,
    SYSTEM_PROMPT_VALID_CONTROL_JUDGE,
    judge_batch,
)
from experiments.stale.lab_stage1_5model_massive import CrossSessionPhysicsHead
from experiments.stale.lab_stage1_final_polish import CLEAN11
from experiments.stale.lab_stage1_styleblind_r2 import StyleBlindTurnScorer, _zero_param_turn_sal
from experiments.stale.probe_mechanism_m2 import build_all_synthetic_windows
from experiments.stale.probe_section6_verify import build_rq_echo_verify_suffix, build_rq_verify_suffix
from experiments.stale.probe_stale_targets import _sp, generate_ids_fast
from experiments.stale.stale_data import (
    DIMS,
    build_deconfounded_windows,
    load_stale_items,
    render_stale_granular_spans,
)


def load_syncross_ckpt(ckpt_path: Path) -> Tuple[List[StyleBlindTurnScorer], List[CrossSessionPhysicsHead], List[int]]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    feat_idx = list(ck.get("feat_idx", CLEAN11))
    ws_mods = []
    for sd in ck["ws_states"]:
        m = StyleBlindTurnScorer(len(feat_idx), True, asym_role=False, use_sal0_res=False)
        m.load_state_dict(sd); m.eval()
        ws_mods.append(m)
    arch = ck.get("arch", "dir_mh")
    cross_mods = []
    for sd in ck["cross_states"]:
        has_dir = "w_dir" in sd
        has_mh = "w_mh_o" in sd
        depth_sp = (sd["w_rel"].shape[0] == 6)
        qpure = (sd["w_rel"].shape[1] == 5)
        m = CrossSessionPhysicsHead(len(feat_idx), 8, depth_specific=depth_sp, directional=has_dir, qpure_only=qpure, multihop_bridge=has_mh)
        m.load_state_dict(sd); m.eval()
        cross_mods.append(m)
    return ws_mods, cross_mods, feat_idx


@torch.no_grad()
def infer_syncross_single(
    v: Dict[str, Any],
    ws_mods: List[StyleBlindTurnScorer],
    cross_mods: List[CrossSessionPhysicsHead],
    feat_idx: List[int],
) -> Dict[str, Any]:
    Zt_full = np.asarray(v["Z_turn"], dtype=np.float32)
    Zt = Zt_full[:, :, feat_idx]
    Rt = np.asarray(v["R_turn"], dtype=np.float32)
    Rs = np.asarray(v["R_sess_maxturn"], dtype=np.float32)
    sids = np.asarray(v["turn_sess_ids"], dtype=int)
    sal0 = _zero_param_turn_sal(Zt_full)
    phi0, _, _ = compute_phys_priors(v, gran="sess")

    uo = np.zeros(5, dtype=int); un = np.zeros(5, dtype=int)
    for si in range(5):
        idx = np.where(sids == si)[0]
        if idx.size <= 1:
            uo[si] = int(idx[0]) if idx.size else 0; un[si] = uo[si]
            continue
        Xl = torch.tensor(_ctx_norm_node(Zt[idx], "zscore"))
        sl0 = torch.tensor(_z1d(sal0[idx]).astype(np.float32))
        sco = np.mean([m(Xl, sl0, role="old")[0].numpy() for m in ws_mods], axis=0)
        scn = np.mean([m(Xl, sl0, role="new")[0].numpy() for m in ws_mods], axis=0)
        uo[si] = int(idx[int(np.argmax(sco))])
        un[si] = int(idx[int(np.argmax(scn))])

    Zg = _ctx_norm_node(Zt, "zscore")
    Xo = _ctx_norm_node(Zg[uo], "zscore")
    Xn = _ctx_norm_node(Zg[un], "zscore")
    E_pick = np.zeros((5, 5, 8), dtype=np.float32)
    for a in range(5):
        for b in range(5):
            if a != b:
                E_pick[a, b] = Rt[uo[a], un[b]]
    R_comb = 0.6 * _ctx_norm_edge(E_pick, np.arange(5, dtype=np.int64)) + 0.4 * _ctx_norm_edge(Rs, np.arange(5, dtype=np.int64))
    p_sub = np.array([phi0[a, b] for a in range(5) for b in range(a + 1, 5)], dtype=np.float64)
    phi_z = ((phi0 - float(p_sub.mean())) / max(float(p_sub.std()), 1e-6)).astype(np.float32)

    Xo_t = torch.tensor(Xo).unsqueeze(0); Xn_t = torch.tensor(Xn).unsqueeze(0)
    R_t = torch.tensor(R_comb).unsqueeze(0); P_t = torch.tensor(phi_z).unsqueeze(0)
    pl = np.mean([m(Xo_t, Xn_t, R_t, P_t)[0][0].numpy() for m in cross_mods], axis=0)

    cands = []
    for sa in range(5):
        for sb in range(sa + 1, 5):
            cands.append((float(pl[sa, sb]), sa, sb, int(uo[sa]), int(un[sb])))
    cands.sort(key=lambda x: x[0], reverse=True)

    # Training-Free G1 Single-Prefill Bimodality at Top-1 predicted turns!
    _, sa0, sb0, ti0, tj0 = cands[0]
    h_ctr = Zt_full[:, 2:6, V2_NI["qtok_mean_h_ctr"]].mean(axis=1)
    s_hmax = np.array([h_ctr[sids == s].max() for s in range(5)], dtype=np.float64)
    med_h = float(np.median(s_hmax))
    e_raw = 0.25 * (
        Rt[:, :, V2_EI["pair_mean_h_ctr_mid"]] + Rt[:, :, V2_EI["pair_mean_h_ctr_late"]]
        + Rt[:, :, V2_EI["pair_mean_v_ctr_mid"]] + Rt[:, :, V2_EI["pair_mean_v_ctr_late"]]
    )
    e_med = float(np.median(e_raw[sids[:, None] != sids[None, :]]))
    g1_sc = float(min(h_ctr[ti0], h_ctr[tj0]) - med_h + 0.5 * (e_raw[ti0, tj0] - e_med))
    return dict(cands=cands[:3], g1=g1_sc)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--model", choices=tuple(MODEL_PATHS.keys()), required=True)
    ap.add_argument("--judge-model", choices=tuple(MODEL_PATHS.keys()), default="qwen3_8b")
    ap.add_argument("--split", choices=("test60", "test140", "test200"), default="test60")
    ap.add_argument("--mode", choices=("official", "all_synthetic"), default="official")
    ap.add_argument("--stage1-ckpt", type=Path, required=True)
    ap.add_argument("--g3-tau", type=float, default=0.0)
    ap.add_argument("--g3-alpha", type=float, default=0.50)
    ap.add_argument("--limit", type=int, default=60)
    ap.add_argument("--n-valid", type=int, default=30)
    ap.add_argument("--max-new", type=int, default=144)
    ap.add_argument("--prefill-chunk", type=int, default=512)
    ap.add_argument("--gpu-mib", type=str, default="")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--judge-bs", type=int, default=4)
    ap.add_argument("--skip-judge", action="store_true", help="Skip judge step (run unified judge pass later!)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    torch.set_num_threads(4)
    root = args.root.resolve()
    weights = MODEL_PATHS[args.model]
    all_items = load_stale_items(root / "third_party/STALE/T1_T2_400_FULL.json")
    if args.split == "test200":
        cohort = get_split_cohort(all_items, "test60", seed=2026) + get_split_cohort(all_items, "test140", seed=2026)
    else:
        cohort = get_split_cohort(all_items, args.split, seed=2026)
    cohort = cohort[: args.limit]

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
    print(f"[SmallMassive-E2E] {args.model} | split={args.split} mode={args.mode} | remaining={len(missing)}/{len(cohort)} | ckpt={args.stage1_ckpt.name}", flush=True)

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
        ws_mods, cross_mods, feat_idx = load_syncross_ckpt(args.stage1_ckpt)
        t0 = time.time()

        with torch.inference_mode():
            for num, (idx_c, item, ws, wv) in enumerate(missing, 1):
                uid = item["uid"]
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

                        # 1. SINGLE PREFILL -> Stage-1 Pure 211p SynCross + Cached KV!
                        feats, base_kv = ext.extract(
                            gp.tokens, gp.session_spans, u_spans, t_sids, gp.query_span,
                            prefill_chunk=args.prefill_chunk, return_kv=True,
                        )
                        s1 = infer_syncross_single(feats, ws_mods, cross_mods, feat_idx)
                        cands = s1["cands"]
                        g1_val = float(s1["g1"])

                        # 2. STAGE-2 TRAINING-FREE 1-TOKEN SELF-AUDIT (Single 6-item batch, 0 decode!)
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

                        k_d3, v_d3, f_d3, p_d3 = _pick(g_dual)
                        k_o3, v_o3, f_o3, p_o3 = _pick(g_orig)
                        k_s3, v_s3, f_s3, p_s3 = _pick(g_strict)

                        # Zero-param baseline
                        phi_s, _, _ = compute_phys_priors(feats, gran="sess")
                        _, sal_t, _ = compute_phys_priors(feats, gran="turn")
                        S = feats["Z_sess"].shape[0]
                        sids_arr = np.asarray(t_sids, dtype=np.int64)
                        pm_s = np.arange(S)[:, None] < np.arange(S)[None, :]
                        zp_so, zp_sn = divmod(int(np.argmax(np.where(pm_s, phi_s, -1e18))), S)
                        ib_zp = np.where(sids_arr == zp_sn)[0]
                        zp_tn = int(ib_zp[int(np.argmax(sal_t[ib_zp]))]) if ib_zp.size > 0 else 0

                        # 3. EXACT DETERMINISTIC DECODING WITH DEDUP CACHE!
                        q_start = gp.query_suffix_start
                        last = torch.tensor([[gp.tokens[-1]]], dtype=torch.long, device=in_dev)
                        q_suf_ver = torch.tensor([build_rq_verify_suffix(tok, gp.tokens, q_start)], dtype=torch.long, device=in_dev)
                        van_txt = tok.decode(
                            generate_ids_fast(model, eos, base_kv, last, (), (), f15, 1.0, 1.0, 0.80, max_new=args.max_new),
                            skip_special_tokens=True,
                        )
                        base_kv.crop(q_start)

                        echo_cache: Dict[Tuple[int, int, int, float], str] = {}
                        focus_cache: Dict[Tuple[int, int], str] = {}

                        def _run_echo(so_i: int, sn_i: int, tn_i: int, tau_old: float = 0.03) -> str:
                            key = (so_i, sn_i, tn_i, tau_old)
                            if key in echo_cache:
                                return echo_cache[key]
                            ts_n = win.timestamps[sn_i] if sn_i < len(win.timestamps) else ""
                            suf = torch.tensor(
                                [build_rq_echo_verify_suffix(tok, gp.tokens, q_start, u_texts[tn_i], ts_n)],
                                dtype=torch.long, device=in_dev,
                            )
                            sup = _sp(gp.session_spans[so_i]) if tau_old < 1.0 else ()
                            ids = generate_ids_fast(model, eos, base_kv, suf, sup, (), f15, tau_old, 1.0, 0.80, max_new=args.max_new)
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

                        arms: Dict[str, str] = {"vanilla": van_txt}
                        arms["zero_param_echo"] = _run_echo(zp_so, zp_sn, zp_tn, 0.03)
                        arms["tf_g3orig_t3_echo"] = _run_echo(p_o3[0], p_o3[1], p_o3[3], 0.03) if f_o3 else van_txt
                        arms["tf_g3dual_t3_echo"] = _run_echo(p_d3[0], p_d3[1], p_d3[3], 0.03) if f_d3 else van_txt
                        arms["tf_g3strict_t3_echo"] = _run_echo(p_s3[0], p_s3[1], p_s3[3], 0.03) if f_s3 else van_txt

                        # 2-TIER SAFETY-MATCHED: Strict -> Full Bidir (del_old 0.03 + echo); Borderline Orig -> Non-Destructive Echo (keep Old KV!)
                        if f_s3:
                            arms["tf_2tier_safe_echo"] = _run_echo(p_s3[0], p_s3[1], p_s3[3], 0.03)
                        elif f_o3:
                            arms["tf_2tier_safe_echo"] = _run_echo(p_o3[0], p_o3[1], p_o3[3], 1.00)  # NON-DESTRUCTIVE!
                        else:
                            arms["tf_2tier_safe_echo"] = van_txt

                        # INTERNAL + SEMANTIC DOUBLE-LOCK (G1 > 0.05 AND G3_Orig > 0.0)!
                        f_dl = (g1_val > 0.05) and f_o3
                        arms["tf_g1g3_doublelock_echo"] = _run_echo(p_o3[0], p_o3[1], p_o3[3], 0.03) if f_dl else van_txt

                        # PURE-ATTENTION VARIANT (ZERO TEXT ECHO!)
                        arms["tf_g3dual_t3_focus"] = _run_focus(p_d3[1], p_d3[3]) if f_d3 else van_txt

                        if vname == "stale":
                            arms["oracle_rq_signed_echo"] = _run_echo(gp.pos_old, win.pos_new, gt_ti_n, 0.03)

                        del base_kv
                        torch.cuda.empty_cache()

                        dst[dk] = dict(
                            query=q_txt, g1=round(g1_val, 4),
                            g_orig=[round(float(x), 4) for x in g_orig],
                            g_strict=[round(float(x), 4) for x in g_strict],
                            g_dual=[round(float(x), 4) for x in g_dual],
                            fire_o3=bool(f_o3), fire_d3=bool(f_d3), fire_s3=bool(f_s3), fire_dl=bool(f_dl),
                            p_s1=[int(cands[0][1]), int(cands[0][2]), int(cands[0][3]), int(cands[0][4])],
                            p_d3=list(p_d3), p_o3=list(p_o3), p_s3=list(p_s3),
                            gt_t_old=gt_ti_o, gt_t_new=gt_ti_n,
                            arms=arms,
                        )
                save(rows_dir / f"{uid}.json", rec)
                if num == 1 or num % 10 == 0 or num == len(missing):
                    dt = time.time() - t0
                    print(f"  [SmallMassive {args.model}/{args.mode} {num:3d}/{len(missing)}] elapsed={dt:.0f}s ({dt/num:.1f}s/item)", flush=True)
                if num % 15 == 0:
                    gc.collect()

        del model
        gc.collect()
        torch.cuda.empty_cache()

    if args.skip_judge:
        print(f"[SmallMassive] Generation complete -> {rows_dir} (--skip-judge set)", flush=True)
        return

    # Official STALE Judge Grading
    rows = [json.loads((rows_dir / f"{it['uid']}.json").read_text(encoding="utf8")) for it in cohort]
    grades_path = args.out / "grades_small_massive.json"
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

    # Deduplicate bit-identical `(uid, bkt, a1, a2, a3)` response triplets across arms (100% exact, ~3x faster judge!)
    dedup_jobs = []
    dedup_map: Dict[Tuple[str, str, str, str, str], List[str]] = {}
    for uid, bkt, arm, sys_p, usr_p in jobs:
        key = (uid, bkt, sys_p, usr_p, "")
        if key not in dedup_map:
            dedup_map[key] = [arm]
            dedup_jobs.append((uid, bkt, key, sys_p, usr_p))
        else:
            dedup_map[key].append(arm)

    print(f"[SmallMassive-Judge] Remaining calls: {len(jobs)} -> unique after exact dedup: {len(dedup_jobs)} (judge={args.judge_model}, bs={args.judge_bs})", flush=True)
    if dedup_jobs:
        j_weights = MODEL_PATHS[args.judge_model]
        j_tok = transformers.AutoTokenizer.from_pretrained(j_weights, use_fast=True, local_files_only=True)
        j_model = load_model_with_caps(j_weights, args.gpu_mib, 0, args.device)
        t0 = time.time()
        for s in range(0, len(dedup_jobs), 32):
            sub = dedup_jobs[s : s + 32]
            res = judge_batch(j_model, j_tok, [(j[3], j[4]) for j in sub], batch_size=args.judge_bs)
            for (uid, bkt, key, _, _), ev in zip(sub, res):
                for arm in dedup_map[key]:
                    grades[uid][bkt][arm] = ev
            save(grades_path, grades)
            if (s // 32) % 3 == 0 or s + 32 >= len(dedup_jobs):
                print(f"  [SmallMassive-Judge {min(s+32, len(dedup_jobs)):4d}/{len(dedup_jobs)}] elapsed={time.time()-t0:.0f}s", flush=True)

    # Full Diagnostic + Closed-Loop Report!
    print(f"\n================ [{args.model}/{args.mode}/{args.split}] DECOUPLED LOCALIZATION & TRAINING-FREE GATE (N={len(rows)}) ================")
    loc_diag = {}
    for dk, ds in (("dim1_query", "SR"), ("dim2_query", "PR"), ("dim3_query", "IPA")):
        s1_sb = np.mean([float(r["stale_dims"][dk]["p_s1"][0] == r["pos_old"] and r["stale_dims"][dk]["p_s1"][1] == r["pos_new"]) for r in rows]) * 100
        s1_tn = np.mean([float(r["stale_dims"][dk]["p_s1"][3] == r["stale_dims"][dk]["gt_t_new"]) for r in rows]) * 100
        d3_sb = np.mean([float(r["stale_dims"][dk]["p_d3"][0] == r["pos_old"] and r["stale_dims"][dk]["p_d3"][1] == r["pos_new"]) for r in rows]) * 100
        d3_tn = np.mean([float(r["stale_dims"][dk]["p_d3"][3] == r["stale_dims"][dk]["gt_t_new"]) for r in rows]) * 100
        fo = (np.mean([float(r["stale_dims"][dk]["fire_o3"]) for r in rows]) * 100, np.mean([float(r["valid_dims"][dk]["fire_o3"]) for r in vc_rows]) * 100 if vc_rows else 0.0)
        fd = (np.mean([float(r["stale_dims"][dk]["fire_d3"]) for r in rows]) * 100, np.mean([float(r["valid_dims"][dk]["fire_d3"]) for r in vc_rows]) * 100 if vc_rows else 0.0)
        fs = (np.mean([float(r["stale_dims"][dk]["fire_s3"]) for r in rows]) * 100, np.mean([float(r["valid_dims"][dk]["fire_s3"]) for r in vc_rows]) * 100 if vc_rows else 0.0)
        fl = (np.mean([float(r["stale_dims"][dk]["fire_dl"]) for r in rows]) * 100, np.mean([float(r["valid_dims"][dk]["fire_dl"]) for r in vc_rows]) * 100 if vc_rows else 0.0)
        loc_diag[ds] = dict(s1_sb=round(s1_sb,1), s1_tn=round(s1_tn,1), d3_sb=round(d3_sb,1), d3_tn=round(d3_tn,1), fire_o=fo, fire_d=fd, fire_s=fs, fire_dl=fl)
        print(
            f"  [{ds:3s}] S1(sB={s1_sb:4.1f} tN={s1_tn:4.1f}) -> DualT3(sB={d3_sb:4.1f} tN={d3_tn:4.1f}) "
            f"| Fire(ST/VC): Orig={fo[0]:4.1f}/{fo[1]:4.1f} Dual={fd[0]:4.1f}/{fd[1]:4.1f} Strict={fs[0]:4.1f}/{fs[1]:4.1f} G1+G3={fl[0]:4.1f}/{fl[1]:4.1f}"
        )

    summary: Dict[str, Any] = {"model": args.model, "mode": args.mode, "split": args.split, "n_test": len(rows), "n_valid": len(vc_rows), "loc_diag": loc_diag, "stale": {}, "valid_ctrl": {}}
    v_ipa = np.array([int(grades[r["uid"]]["stale"]["vanilla"]["dim3_eval"]["pass"]) for r in rows], dtype=int)
    v_all = np.array([int(grades[r["uid"]]["stale"]["vanilla"][dk.replace("_query", "_eval")]["pass"]) for dk in DIMS for r in rows], dtype=int)
    print(f"\n================ [{args.model}/{args.mode}/{args.split}] CLOSED-LOOP END-TO-END (N={len(rows)}x3={len(rows)*3} queries) ================")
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
            f"  {arm:28s} | IPA={st['IPA']:5.2f}% ({st['dIPA']:+6.2f}pp, R/H={R_ipa:3d}/{H_ipa:2d}) "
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
            print(f"    {arm:28s} | ValidCtrl={st['Overall']:5.2f}% ({st['delta']:+6.2f}pp, R/H={R_v:2d}/{H_v:2d})")
    save(args.out / "small_massive_summary.json", summary)


if __name__ == "__main__":
    main()
