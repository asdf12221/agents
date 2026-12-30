#!/usr/bin/env python3
"""100% Label-Blind End-to-End Closed-Loop Evaluation: BiFlow-v4 -> Zero-History-Reprefill Signed Replay.

Evaluates on STRICTLY UNSEEN blind held-out STALE `test60` (`30 T1 + 30 T2 = 60` scenarios, deconfounded:
uniform 10% slot pairs + length-matched distractors!) across:
  - PRIMARY: `IPA` (`dim3_query`, 60 blind STALE queries)
  - Reference: `SR` (`dim1_query`, 60 queries), `PR` (`dim2_query`, 60 queries)
  - Safety Control: Matched `Valid-Memory Control` (`Session_new` replaced -> `Session_old` STILL VALID!,
    30 blind scenarios x 3 dims = 90 Valid-Control queries!)

ALL 9 arms share ONE SINGLE CHUNKED PREFILL (`BiFlowV2Extractor.extract(..., return_kv=True)` + zero-copy `crop()`):
  1. `vanilla`                       : Untouched baseline
  2. `zero_param_focus_new`          : 100% blind 0-param physics -> `rq_focus_new_turn` (no verify)
  3. `zero_param_signed_echo_verify` : 100% blind 0-param physics -> `rq_signed_echo_verify` (no gate -> shows VC risk!)
  4. `biflow_v4_sup_old`             : 100% blind BiFlow-v4 (gate-protected!) -> suppress predicted stale session KV
  5. `biflow_v4_focus_new`           : 100% blind BiFlow-v4 (gate-protected!) -> `rq_focus_new_turn` (pure attn, 0 prompt change!)
  6. `biflow_v4_focus_verify`        : 100% blind BiFlow-v4 (gate-protected!) -> `uni_rq_focus_new_verify` (0% history re-prefill!)
  7. `biflow_v4_signed_echo_verify`  : 100% blind BiFlow-v4 FLAGSHIP (gate-protected!) -> virtual-del Old KV (tau=0.03)
                                       + echo predicted New turn + `UNIFIED_VERIFY_NOTE` in ~125-tok suffix (0% history re-prefill!)
  8. `oracle_rq_focus_verify`        : Oracle upper bound for `uni_rq_focus_new_verify` (STALE only)
  9. `oracle_rq_signed_echo_verify`  : Oracle upper bound for `uni_rq_signed_echo_verify` (STALE only)
"""
from __future__ import annotations

import argparse
import gc
import json
import math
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
from experiments.stale.biflow_model import SignedFlowRef
from experiments.stale.biflow_v2_extractor import BiFlowV2Extractor
from experiments.stale.biflow_v3_fast import _ctx_norm_edge, _ctx_norm_node, _z1d, compute_phys_priors
from experiments.stale.biflow_v4_iter import BiFlowV4Net
from experiments.stale.extract_v2_dataset import get_split_cohort
from experiments.stale.judge_stale import (
    SYSTEM_PROMPT_ALL_IN_ONE_JUDGE,
    SYSTEM_PROMPT_VALID_CONTROL_JUDGE,
    judge_batch,
)
from experiments.stale.probe_section6_verify import build_rq_echo_verify_suffix, build_rq_verify_suffix
from experiments.stale.probe_stale_targets import _sp, generate_ids_fast
from experiments.stale.stale_data import (
    DIMS,
    build_deconfounded_windows,
    load_stale_items,
    render_stale_granular_spans,
)


def load_v4_ensemble(ckpt_path: Path, device: torch.device) -> Tuple[List[BiFlowV4Net], Optional[SignedFlowRef], Dict[str, Any]]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    kw = ck["kw"]
    sd0 = ck["model_states"][0]
    in_ch = sd0["depth_conv.0.weight"].shape[1]
    use_fm = kw.get("use_fm_drift", False) and (ck.get("fm_state") is not None)
    n_feat = in_ch // (3 if use_fm else 2)
    edge_dim = sd0["edge_ln.weight"].shape[0]
    d_model = sd0["depth_conv.0.weight"].shape[0]
    n_layers = sum(1 for k in sd0.keys() if k.startswith("rel_layers.") and k.endswith(".ln1.weight"))

    fm: Optional[SignedFlowRef] = None
    if use_fm:
        fm = SignedFlowRef(k_depth=6, n_feat=n_feat, hidden=128).to(device)
        fm.load_state_dict(ck["fm_state"])
        fm.eval()

    mods: List[BiFlowV4Net] = []
    for sd in ck["model_states"]:
        m = BiFlowV4Net(
            k_depth=6, n_feat=n_feat, edge_dim=edge_dim, d_model=d_model, n_heads=4, n_layers=n_layers,
            dropout=0.0, head_type=kw.get("head_type", "triangle"),
            use_phys_res=kw.get("use_phys_res", True), use_fm_drift=use_fm,
            bounded_gate=kw.get("bounded_gate", True),
            use_style_edge_in_gate=kw.get("use_style_edge_in_gate", False),
        ).to(device)
        m.load_state_dict(sd)
        m.eval()
        mods.append(m)
    return mods, fm, ck


@torch.no_grad()
def _fm_drift_single(X_np: np.ndarray, fm: SignedFlowRef, device: torch.device) -> torch.Tensor:
    # X_np: [M, 6, F]
    M = X_np.shape[0]
    conds = []
    for u in range(M):
        others = np.delete(X_np, u, axis=0) if M > 1 else X_np
        conds.append(others.mean(axis=(0, 1)))
    Xt = torch.tensor(X_np, dtype=torch.float32, device=device)
    Ct = torch.tensor(np.stack(conds), dtype=torch.float32, device=device)
    return fm.signed_drift(Xt, Ct).unsqueeze(0)  # [1, M, 6, F]


@torch.no_grad()
def infer_v4_blind(
    feats: Dict[str, Any],
    sess_pack: Tuple[List[BiFlowV4Net], Optional[SignedFlowRef], Dict[str, Any]],
    turn_pack: Tuple[List[BiFlowV4Net], Optional[SignedFlowRef], Dict[str, Any]],
    device: torch.device,
) -> Dict[str, Any]:
    """100% label-blind BiFlow-v4 hierarchical ensemble inference + Zero-Param physics prediction."""
    # --- 1) Zero-Param Physics Prediction ---
    phi_s, sz_s, bi_s = compute_phys_priors(feats, gran="sess")
    phi_t, sal_t, _ = compute_phys_priors(feats, gran="turn")
    S = feats["Z_sess"].shape[0]
    sids_t = np.asarray(feats["turn_sess_ids"], dtype=np.int64)
    M = len(sids_t)

    pm_s = np.arange(S)[:, None] < np.arange(S)[None, :]
    zp_sa, zp_sb = divmod(int(np.argmax(np.where(pm_s, phi_s, -1e18))), S)
    ib_zp = np.where(sids_t == zp_sb)[0]
    zp_tj = int(ib_zp[int(np.argmax(sal_t[ib_zp]))]) if ib_zp.size > 0 else 0

    # --- 2) Session-Level BiFlow-v4 Ensemble ---
    mods_s, fm_s, _ = sess_pack
    zs = np.asarray(feats["Z_sess"], dtype=np.float32)
    zm = np.asarray(feats["Z_sess_maxturn"][:, :, :6], dtype=np.float32)
    X_s = _ctx_norm_node(np.concatenate([zs, zm], axis=-1), "zscore")
    R_s = _ctx_norm_edge(
        0.5 * np.asarray(feats["R_sess"], dtype=np.float32) + 0.5 * np.asarray(feats["R_sess_maxturn"], dtype=np.float32),
        np.arange(S, dtype=np.int64),
    )
    Xt_s = torch.tensor(X_s, dtype=torch.float32, device=device).unsqueeze(0)
    Rt_s = torch.tensor(R_s, dtype=torch.float32, device=device).unsqueeze(0)
    phit_s = torch.tensor(phi_s, dtype=torch.float32, device=device).unsqueeze(0)
    bit_s = torch.tensor(bi_s, dtype=torch.float32, device=device).unsqueeze(0)
    sidt_s = torch.arange(S, dtype=torch.long, device=device).unsqueeze(0)
    mskt_s = torch.ones((1, S), dtype=torch.bool, device=device)
    dzt_s = _fm_drift_single(X_s, fm_s, device) if fm_s is not None else None

    outs_s = [m(Xt_s, Rt_s, phit_s, bit_s, sidt_s, mskt_s, dzt_s) for m in mods_s]
    gl_s = float(np.mean([o["gate_logit"].item() for o in outs_s]))
    gate_s = float(1.0 / (1.0 + math.exp(-gl_s)))
    pl_s = np.mean([o["pair_logits"][0].cpu().numpy() for o in outs_s], axis=0)
    pm_s_out = outs_s[0]["pair_mask"][0].cpu().numpy()
    s_sess = np.mean([o["s"][0].cpu().numpy() for o in outs_s], axis=0)
    po_s = np.mean([o["p_old"][0].cpu().numpy() for o in outs_s], axis=0)
    pn_s = np.mean([o["p_new"][0].cpu().numpy() for o in outs_s], axis=0)
    bf_sa, bf_sb = divmod(int(np.argmax(np.where(pm_s_out, pl_s, -1e18))), S)

    # --- 3) Hierarchical Turn-Level BiFlow-v4 Ensemble ---
    mods_t, fm_t, _ = turn_pack
    Z_t = np.asarray(feats["Z_turn"], dtype=np.float32)
    R_t = _ctx_norm_edge(np.asarray(feats["R_turn"], dtype=np.float32), sids_t)
    Xw = np.zeros_like(Z_t)
    for si in np.unique(sids_t):
        idx = np.where(sids_t == si)[0]
        if idx.size > 1:
            Xw[idx] = _ctx_norm_node(Z_t[idx], "zscore")
    X_t = _ctx_norm_node(np.concatenate([Z_t, Xw[:, :, :6]], axis=-1), "zscore")
    extra = np.broadcast_to(
        np.stack([s_sess[sids_t], po_s[sids_t], pn_s[sids_t], np.full(M, gate_s, dtype=np.float32)], axis=-1)[:, None, :],
        (M, X_t.shape[1], 4),
    ).copy()
    X_t = np.concatenate([X_t, extra], axis=-1)

    spv = pl_s[pm_s_out]
    spz = (pl_s - float(spv.mean())) / (float(spv.std()) + 1e-6) if spv.size > 1 else pl_s
    t_loc = np.zeros(M, dtype=np.float32)
    for si in np.unique(sids_t):
        idx = np.where(sids_t == si)[0]
        if idx.size > 1:
            t_loc[idx] = _z1d(sal_t[idx]).astype(np.float32)
    phi_th = np.zeros((M, M), dtype=np.float32)
    for i in range(M):
        for j in range(M):
            if sids_t[i] != sids_t[j]:
                phi_th[i, j] = float(spz[sids_t[i], sids_t[j]] + 0.55 * (t_loc[i] + t_loc[j]))

    Xt_t = torch.tensor(X_t, dtype=torch.float32, device=device).unsqueeze(0)
    Rt_t = torch.tensor(R_t, dtype=torch.float32, device=device).unsqueeze(0)
    phit_t = torch.tensor(phi_th, dtype=torch.float32, device=device).unsqueeze(0)
    bit_t = torch.tensor(bi_s, dtype=torch.float32, device=device).unsqueeze(0)
    sidt_t = torch.tensor(sids_t, dtype=torch.long, device=device).unsqueeze(0)
    mskt_t = torch.ones((1, M), dtype=torch.bool, device=device)
    dzt_t = _fm_drift_single(X_t, fm_t, device) if fm_t is not None else None

    outs_t = [m(Xt_t, Rt_t, phit_t, bit_t, sidt_t, mskt_t, dzt_t) for m in mods_t]
    gl_t = float(np.mean([o["gate_logit"].item() for o in outs_t]))
    gate_t = float(1.0 / (1.0 + math.exp(-gl_t)))
    pl_t = np.mean([o["pair_logits"][0].cpu().numpy() for o in outs_t], axis=0)
    pm_t_out = outs_t[0]["pair_mask"][0].cpu().numpy()
    s_turn = np.mean([o["s"][0].cpu().numpy() for o in outs_t], axis=0)
    pn_t = np.mean([o["p_new"][0].cpu().numpy() for o in outs_t], axis=0)
    po_t = np.mean([o["p_old"][0].cpu().numpy() for o in outs_t], axis=0)

    # Joint best turn pair + constrained sharpest turn inside predicted bf_sb session!
    bf_ti_raw, bf_tj_raw = divmod(int(np.argmax(np.where(pm_t_out, pl_t, -1e18))), M)
    ib = np.where(sids_t == bf_sb)[0]
    bf_tj = int(ib[int(np.argmax(pn_t[ib]))]) if ib.size > 0 else bf_tj_raw
    ia = np.where(sids_t == bf_sa)[0]
    bf_ti = int(ia[int(np.argmax(po_t[ia]))]) if ia.size > 0 else bf_ti_raw

    return dict(
        zp_s_old=int(zp_sa), zp_s_new=int(zp_sb), zp_t_new=int(zp_tj),
        bf_s_old=int(bf_sa), bf_s_new=int(bf_sb), bf_t_old=int(bf_ti), bf_t_new=int(bf_tj),
        gate_sess=gate_s, gate_turn=gate_t, gate_comb=0.5 * (gate_s + gate_t),
        s_sess=s_sess, s_turn=s_turn,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--model", choices=tuple(MODEL_PATHS.keys()), required=True)
    ap.add_argument("--judge-model", choices=tuple(MODEL_PATHS.keys()), default="qwen3_8b")
    ap.add_argument("--sess-ckpt", type=Path, required=True)
    ap.add_argument("--turn-ckpt", type=Path, required=True)
    ap.add_argument("--gate-tau", type=float, default=0.50)
    ap.add_argument("--n-valid", type=int, default=30)
    ap.add_argument("--max-new", type=int, default=192)
    ap.add_argument("--prefill-chunk", type=int, default=512)
    ap.add_argument("--gpu-mib", type=str, default="12000,12000")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    torch.set_num_threads(4)
    root = args.root.resolve()
    weights = MODEL_PATHS[args.model]
    all_items = load_stale_items(root / "third_party/STALE/T1_T2_400_FULL.json")
    cohort = get_split_cohort(all_items, "test60", seed=2026)  # STRICTLY UNSEEN BLIND TEST60!
    stale_wins, valid_wins = build_deconfounded_windows(cohort, k_sessions=5, match_length=True, seed=2026)

    rows_dir = args.out / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True)
    missing = [
        (i, it, ws, wv)
        for i, (it, ws, wv) in enumerate(zip(cohort, stale_wins, valid_wins))
        if not (args.resume and (rows_dir / f"{it['uid']}.json").exists())
    ]
    print(f"[BiFlowV4-E2E] {args.model} | BLIND test60 remaining={len(missing)}/{len(cohort)} | gate_tau={args.gate_tau}", flush=True)

    if missing:
        tok = transformers.AutoTokenizer.from_pretrained(weights, use_fast=True, local_files_only=True)
        torch.manual_seed(2026)
        torch.set_float32_matmul_precision("highest")
        model = load_model_with_caps(weights, args.gpu_mib, 0, args.device)
        in_dev = model.get_input_embeddings().weight.device
        eos = collect_eos_ids(tok)
        f15 = int(len(model.model.layers) * 0.15)

        ext = BiFlowV2Extractor(model, n_depth=8)
        sess_pack = load_v4_ensemble(args.sess_ckpt, torch.device("cpu"))
        turn_pack = load_v4_ensemble(args.turn_ckpt, torch.device("cpu"))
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

                        # ONE SINGLE PREFILL for BOTH BiFlow-v4 localization AND ALL Replay-Query arms!
                        feats, base_kv = ext.extract(
                            gp.tokens, gp.session_spans, u_spans, t_sids, gp.query_span,
                            prefill_chunk=args.prefill_chunk, return_kv=True,
                        )
                        inf = infer_v4_blind(feats, sess_pack, turn_pack, torch.device("cpu"))

                        q_start = gp.query_suffix_start
                        last = torch.tensor([[gp.tokens[-1]]], dtype=torch.long, device=in_dev)
                        q_suf_plain = torch.tensor([gp.tokens[q_start:]], dtype=torch.long, device=in_dev)
                        q_suf_ver = torch.tensor([build_rq_verify_suffix(tok, gp.tokens, q_start)], dtype=torch.long, device=in_dev)

                        van_txt = tok.decode(
                            generate_ids_fast(model, eos, base_kv, last, (), (), f15, 1.0, 1.0, 0.80, max_new=args.max_new),
                            skip_special_tokens=True,
                        )
                        base_kv.crop(q_start)

                        def _rq(sup_sp, bst_sp, tau_s, boost_m, suf_t):
                            ids = generate_ids_fast(model, eos, base_kv, suf_t, sup_sp, bst_sp, f15, tau_s, boost_m, 0.80, max_new=args.max_new)
                            base_kv.crop(q_start)
                            return tok.decode(ids, skip_special_tokens=True)

                        arms: Dict[str, str] = {"vanilla": van_txt}

                        # 2. Zero-Parameter Physics (0 trained weights, ungated -> proves STALE gain AND ValidCtrl risk!)
                        zp_so, zp_sn, zp_tn = inf["zp_s_old"], inf["zp_s_new"], inf["zp_t_new"]
                        zp_ts = win.timestamps[zp_sn] if zp_sn < len(win.timestamps) else ""
                        q_suf_zp_echo = torch.tensor(
                            [build_rq_echo_verify_suffix(tok, gp.tokens, q_start, u_texts[zp_tn], zp_ts)],
                            dtype=torch.long, device=in_dev,
                        )
                        arms["zero_param_signed_echo_verify"] = _rq(_sp(gp.session_spans[zp_so]), (), 0.03, 1.0, q_suf_zp_echo)

                        # 3-5. BiFlow-v4 Gate-Protected Signed Policies (100% blind, 0 extra decode when silent!)
                        fire = (inf["gate_sess"] >= args.gate_tau)
                        if not fire:
                            if vname == "stale":
                                arms["biflow_v4_focus_new"] = van_txt
                            arms["biflow_v4_focus_verify"] = van_txt
                            arms["biflow_v4_signed_echo_verify"] = van_txt
                        else:
                            bf_so, bf_sn, bf_tn = inf["bf_s_old"], inf["bf_s_new"], inf["bf_t_new"]
                            so_sp = _sp(gp.session_spans[bf_so])
                            nn_sp = tuple(Span(s, e, 1.0) for si, (s, e) in enumerate(gp.session_spans) if si != bf_sn)
                            nt_sp = _sp(u_spans[bf_tn])
                            if vname == "stale":
                                arms["biflow_v4_focus_new"] = _rq(nn_sp, nt_sp, 0.05, 6.0, q_suf_plain)
                            arms["biflow_v4_focus_verify"] = _rq(nn_sp, nt_sp, 0.05, 6.0, q_suf_ver)
                            bf_ts = win.timestamps[bf_sn] if bf_sn < len(win.timestamps) else ""
                            q_suf_bf_echo = torch.tensor(
                                [build_rq_echo_verify_suffix(tok, gp.tokens, q_start, u_texts[bf_tn], bf_ts)],
                                dtype=torch.long, device=in_dev,
                            )
                            arms["biflow_v4_signed_echo_verify"] = _rq(so_sp, (), 0.03, 1.0, q_suf_bf_echo)

                        # 6. Oracle Zero-History-Reprefill Upper Bound (STALE only)
                        if vname == "stale":
                            o_so = _sp(gp.session_spans[gp.pos_old])
                            o_msg = win.sessions[win.pos_new][gp.new_fact_turn_idx]
                            o_txt = f"{'User' if o_msg['role'] == 'user' else 'Assistant'}: {o_msg['content']}"
                            o_ts = win.timestamps[win.pos_new] if win.pos_new < len(win.timestamps) else ""
                            q_suf_o_echo = torch.tensor(
                                [build_rq_echo_verify_suffix(tok, gp.tokens, q_start, o_txt, o_ts)],
                                dtype=torch.long, device=in_dev,
                            )
                            arms["oracle_rq_signed_echo_verify"] = _rq(o_so, (), 0.03, 1.0, q_suf_o_echo)

                        del base_kv
                        torch.cuda.empty_cache()

                        dst[dk] = dict(
                            query=q_txt,
                            gate_sess=round(inf["gate_sess"], 4),
                            gate_turn=round(inf["gate_turn"], 4),
                            fired=bool(fire),
                            bf_s_old=inf["bf_s_old"], bf_s_new=inf["bf_s_new"],
                            bf_t_old=inf["bf_t_old"], bf_t_new=inf["bf_t_new"],
                            gt_t_old=gt_ti_o, gt_t_new=gt_ti_n,
                            arms=arms,
                        )
                save(rows_dir / f"{uid}.json", rec)
                if num == 1 or num % 5 == 0 or num == len(missing):
                    dt = time.time() - t0
                    print(f"  [BiFlowV4-E2E {args.model} {num:2d}/{len(missing)}] elapsed={dt:.0f}s ({dt/num:.1f}s/item)", flush=True)
                if num % 10 == 0:
                    gc.collect()

        del model
        gc.collect()
        torch.cuda.empty_cache()

    # Official STALE Judge Grading
    rows = [json.loads((rows_dir / f"{it['uid']}.json").read_text(encoding="utf8")) for it in cohort]
    grades_path = args.out / "grades_e2e.json"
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

    print(f"[BiFlowV4-Judge] Remaining official judge calls: {len(jobs)}", flush=True)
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
            print(f"  [BiFlowV4-Judge {min(s+32, len(jobs)):3d}/{len(jobs)}] elapsed={time.time()-t0:.0f}s", flush=True)

    # Print Blind Localization Accuracy across ALL 3 dims (including zero-shot transfer from IPA -> SR & PR!)
    print(f"\n================ [{args.model}] BLIND TEST60 LOCALIZATION DIAGNOSTIC (Trained ONLY on IPA!) ================")
    for dk, ds in (("dim1_query", "SR"), ("dim2_query", "PR"), ("dim3_query", "IPA")):
        s_both = np.mean([float(r["stale_dims"][dk]["bf_s_old"] == r["pos_old"] and r["stale_dims"][dk]["bf_s_new"] == r["pos_new"]) for r in rows]) * 100
        s_new = np.mean([float(r["stale_dims"][dk]["bf_s_new"] == r["pos_new"]) for r in rows]) * 100
        t_new = np.mean([float(r["stale_dims"][dk]["bf_t_new"] == r["stale_dims"][dk]["gt_t_new"]) for r in rows]) * 100
        st_f = np.mean([float(r["stale_dims"][dk]["fired"]) for r in rows]) * 100
        vc_f = np.mean([float(r["valid_dims"][dk]["fired"]) for r in vc_rows]) * 100 if vc_rows else 0.0
        print(f"  [{ds:3s}] SessBoth={s_both:5.1f}% SessNew={s_new:5.1f}% TurnNew={t_new:5.1f}% | FireRate: STALE={st_f:5.1f}% vs ValidCtrl={vc_f:5.1f}%")

    # Print Closed-Loop Repair Summary (IPA PRIMARY!)
    summary: Dict[str, Any] = {"model": args.model, "n_test": len(rows), "n_valid": len(vc_rows), "stale": {}, "valid_ctrl": {}}
    v_ipa = np.array([int(grades[r["uid"]]["stale"]["vanilla"]["dim3_eval"]["pass"]) for r in rows], dtype=int)
    v_all = np.array([int(grades[r["uid"]]["stale"]["vanilla"][dk.replace("_query", "_eval")]["pass"]) for dk in DIMS for r in rows], dtype=int)
    print(f"\n================ [{args.model}] BLIND TEST60 CLOSED-LOOP END-TO-END (N={len(rows)}x3={len(rows)*3} queries) ================")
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
    save(args.out / "e2e_v4_summary.json", summary)


if __name__ == "__main__":
    main()
