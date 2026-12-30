#!/usr/bin/env python3
"""100% Label-Blind End-to-End Closed-Loop Evaluation: BiFlow-v2 -> Signed Replay-Query Repair.

Evaluates on STRICTLY UNSEEN blind held-out STALE `test60` (`30 T1 + 30 T2 = 60` scenarios, deconfounded:
uniform 10% slot pairs + length-matched distractors!) across:
  - PRIMARY: `IPA` (`dim3_query`, 60 blind STALE queries)
  - Reference: `SR` (`dim1_query`, 60 queries), `PR` (`dim2_query`, 60 queries)
  - Safety Control: Matched `Valid-Memory Control` (`Session_new` replaced -> `Session_old` STILL VALID!,
    30 blind scenarios x 3 dims = 90 Valid-Control queries!)

ALL arms share ONE SINGLE CHUNKED PREFILL (`BiFlowV2Extractor.extract(..., return_kv=True)` + zero-copy `crop()`):
  1. `vanilla`                  : Untouched baseline
  2. `zero_param_focus_new`     : 100% blind — ZERO-PARAMETER pure physics Hier-Triangle -> `rq_focus_new_turn`
  3. `biflow_v2_sup_old`        : 100% blind — BiFlow-v2 gated suppression of predicted stale session
  4. `biflow_v2_focus_new`      : 100% blind — BiFlow-v2 gated focus on predicted `new_fact_turn` + its session
  5. `biflow_v2_signed_adapt`   : 100% blind — BiFlow-v2 full signed bidirectional policy (gate-protected!)
  6. `biflow_v2_signed_verify`  : 100% blind — BiFlow-v2 signed policy + `UNIFIED_VERIFY_NOTE` in ~85-tok suffix
  7. `oracle_rq_focus_new`      : Oracle upper bound for zero-history-reprefill `rq_focus_new_turn`
  8. `oracle_rq_focus_verify`   : Oracle upper bound for zero-history-reprefill `rq_focus_new_turn + UNIFIED_VERIFY_NOTE`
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
from experiments.stale.biflow_model import SignedFlowRef
from experiments.stale.biflow_v2_extractor import BiFlowV2Extractor, V2_EI, V2_NI
from experiments.stale.biflow_v2_model import BiFlowV2Net, build_v2_node_inputs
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
    DIM_SHORT,
    build_deconfounded_windows,
    load_stale_items,
    render_stale_granular_spans,
)


def load_v2_ckpt(ckpt_path: Path, device: torch.device) -> Tuple[Optional[SignedFlowRef], BiFlowV2Net, Dict[str, Any]]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    norm = ck["norm"]
    kw = ck["kw"]
    k_depth, n_feat = norm["mu_rel"].shape[1], norm["mu_rel"].shape[2]
    sd = ck["model_state"]
    edge_dim = sd["edge_ln.weight"].shape[0]
    d_model = sd["depth_conv.0.weight"].shape[0]

    fm: Optional[SignedFlowRef] = None
    if kw.get("use_fm_drift", False) and ck.get("fm_state") is not None:
        fm = SignedFlowRef(k_depth=k_depth, n_feat=n_feat, hidden=128).to(device)
        fm.load_state_dict(ck["fm_state"])
        fm.eval()

    mod = BiFlowV2Net(
        k_depth=k_depth,
        n_feat=n_feat,
        edge_dim=edge_dim,
        d_model=d_model,
        n_heads=4,
        n_layers=kw.get("n_layers", 2),
        dropout=0.0,
        head_type=kw.get("head_type", "triangle"),
        use_fm_drift=kw.get("use_fm_drift", False),
        use_edges=kw.get("use_edges", True),
        use_raw_scale=kw.get("use_raw_scale", True),
    ).to(device)
    mod.load_state_dict(sd)
    mod.eval()
    return fm, mod, ck


def zero_param_predict(feats: Dict[str, Any]) -> Tuple[int, int, int, int]:
    """100% label-blind ZERO-PARAMETER physics prediction `(pred_s_old, pred_s_new, pred_t_old, pred_t_new)`."""
    def _z(x: np.ndarray) -> np.ndarray:
        return (x - x.mean()) / (x.std() + 1e-8) if x.size > 1 else np.zeros_like(x)

    zt = feats["Z_turn"]
    sids = np.asarray(feats["turn_sess_ids"], dtype=int)
    h_ctr = zt[:, 2:6, V2_NI["qtok_mean_h_ctr"]].mean(axis=1)
    h_max = zt[:, 2:6, V2_NI["qtok_maxsim_h_ctr"]].mean(axis=1)
    v_max = zt[:, 1:5, V2_NI["qtok_maxsim_v_ctr"]].mean(axis=1)
    qk = zt[:, 1:4, V2_NI["qtok_sharp_qk"]].mean(axis=1)
    at = zt[:, 1:4, V2_NI["qtok_sharp_attn"]].mean(axis=1)
    t_sal = 0.40 * _z(h_ctr) + 0.20 * _z(h_max) + 0.15 * _z(v_max) + 0.15 * _z(qk) + 0.10 * _z(at)

    S = feats["Z_sess"].shape[0]
    s_sal = np.array([t_sal[sids == s].max() for s in range(S)], dtype=np.float64)
    rs = feats["R_sess_maxturn"]
    E_raw = 0.25 * (
        rs[:, :, V2_EI["pair_mean_h_ctr_mid"]] + rs[:, :, V2_EI["pair_mean_h_ctr_late"]]
        + rs[:, :, V2_EI["pair_mean_v_ctr_mid"]] + rs[:, :, V2_EI["pair_mean_v_ctr_late"]]
    )
    off = E_raw[np.triu_indices(S, 1)]
    Ez = (E_raw - off.mean()) / (off.std() + 1e-8)
    sz = _z(s_sal)

    bsc, sa, sb = -1e18, 0, min(1, S - 1)
    for a in range(S):
        for b in range(a + 1, S):
            sc = float(0.5 * (sz[a] + sz[b]) + 0.5 * min(sz[a], sz[b]) + 0.5 * Ez[a, b])
            if sc > bsc:
                bsc, sa, sb = sc, a, b
    ia = np.where(sids == sa)[0]
    ib = np.where(sids == sb)[0]
    ti = int(ia[int(np.argmax(t_sal[ia]))])
    tj = int(ib[int(np.argmax(t_sal[ib]))])
    return sa, sb, ti, tj


@torch.no_grad()
def biflow_v2_predict(
    feats: Dict[str, Any],
    sess_pack: Tuple[Optional[SignedFlowRef], BiFlowV2Net, Dict[str, Any]],
    turn_pack: Tuple[Optional[SignedFlowRef], BiFlowV2Net, Dict[str, Any]],
    device: torch.device,
) -> Dict[str, Any]:
    """100% label-blind BiFlow-v2 forward returning session/turn signed scores, conflict gate, & predicted spans."""
    fm_s, mod_s, ck_s = sess_pack
    zs = np.asarray(feats["Z_sess"], dtype=np.float32)
    zm = np.asarray(feats["Z_sess_maxturn"][:, :, :6], dtype=np.float32)
    Z_s = np.concatenate([zs, zm], axis=-1)
    R_s = 0.5 * np.asarray(feats["R_sess"], dtype=np.float32) + 0.5 * np.asarray(feats["R_sess_maxturn"], dtype=np.float32)
    Xr_s, Xw_s, cond_s = build_v2_node_inputs(Z_s)
    ns = ck_s["norm"]
    S = Z_s.shape[0]

    xr_st = torch.tensor(np.clip((Xr_s - ns["mu_rel"]) / ns["sd_rel"], -6.0, 6.0), dtype=torch.float32, device=device)
    xw_st = torch.tensor(np.clip((Xw_s - ns["mu_raw"]) / ns["sd_raw"], -6.0, 6.0), dtype=torch.float32, device=device)
    re_st = torch.tensor(R_s, dtype=torch.float32, device=device)
    si_st = torch.arange(S, dtype=torch.long, device=device)
    dz_st = (
        fm_s.signed_drift(torch.tensor(Xr_s, dtype=torch.float32, device=device), torch.tensor(cond_s, dtype=torch.float32, device=device))
        if fm_s is not None else None
    )
    out_s = mod_s(xr_st, xw_st, re_st, si_st, dz_st)
    s_sess = out_s["s"].cpu().numpy()
    p_old_s = out_s["p_old"].cpu().numpy() if "p_old" in out_s else np.clip(-s_sess, 0.0, 1.0)
    p_new_s = out_s["p_new"].cpu().numpy() if "p_new" in out_s else np.clip(s_sess, 0.0, 1.0)
    gate_s = float(out_s["gate_prob"].item())
    pm_s = out_s["pair_mask"].cpu().numpy()
    pl_s = out_s["pair_logits"].cpu().numpy()
    if pm_s.any() and np.std(pl_s[pm_s]) > 1e-6:
        sa, sb = divmod(int(np.argmax(np.where(pm_s, pl_s, -1e18))), S)
    else:
        sa, sb = int(np.argmin(s_sess)), int(np.argmax(s_sess))

    # Turn-level inference
    fm_t, mod_t, ck_t = turn_pack
    Z_t = np.asarray(feats["Z_turn"], dtype=np.float32)
    R_t = np.asarray(feats["R_turn"], dtype=np.float32)
    sids = np.asarray(feats["turn_sess_ids"], dtype=np.int64)
    M = Z_t.shape[0]
    Xr_t, Xw_t, cond_t = build_v2_node_inputs(Z_t)
    X_within = np.zeros_like(Z_t)
    for si in np.unique(sids):
        idxs = np.where(sids == si)[0]
        if idxs.size > 1:
            X_within[idxs] = Z_t[idxs] - Z_t[idxs].mean(axis=0, keepdims=True)
    Xr_t = np.concatenate([Xr_t, X_within[:, :, :6]], axis=-1)
    Xw_t = np.concatenate([Xw_t, X_within[:, :, :6]], axis=-1)
    cond_t = np.concatenate([cond_t, np.zeros((M, 6), dtype=np.float32)], axis=-1)

    if ck_t.get("is_hier", True):
        ps = s_sess[sids].astype(np.float32)
        po_ = p_old_s[sids].astype(np.float32)
        pn_ = p_new_s[sids].astype(np.float32)
        gp_ = np.full(M, gate_s, dtype=np.float32)
        extra = np.broadcast_to(np.stack([ps, po_, pn_, gp_], axis=-1)[:, None, :], (M, Xr_t.shape[1], 4)).copy()
        Xr_t = np.concatenate([Xr_t, extra], axis=-1)
        Xw_t = np.concatenate([Xw_t, extra], axis=-1)
        cond_t = np.concatenate([cond_t, np.zeros((M, 4), dtype=np.float32)], axis=-1)

    nt = ck_t["norm"]
    xr_tt = torch.tensor(np.clip((Xr_t - nt["mu_rel"]) / nt["sd_rel"], -6.0, 6.0), dtype=torch.float32, device=device)
    xw_tt = torch.tensor(np.clip((Xw_t - nt["mu_raw"]) / nt["sd_raw"], -6.0, 6.0), dtype=torch.float32, device=device)
    re_tt = torch.tensor(R_t, dtype=torch.float32, device=device)
    si_tt = torch.tensor(sids, dtype=torch.long, device=device)
    dz_tt = (
        fm_t.signed_drift(torch.tensor(Xr_t, dtype=torch.float32, device=device), torch.tensor(cond_t, dtype=torch.float32, device=device))
        if fm_t is not None else None
    )
    out_t = mod_t(xr_tt, xw_tt, re_tt, si_tt, dz_tt)
    s_turn = out_t["s"].cpu().numpy()
    gate_t = float(out_t["gate_prob"].item())
    pm_t = out_t["pair_mask"].cpu().numpy()
    pl_t = out_t["pair_logits"].cpu().numpy()
    if pm_t.any() and np.std(pl_t[pm_t]) > 1e-6:
        ti, tj = divmod(int(np.argmax(np.where(pm_t, pl_t, -1e18))), M)
    else:
        ti, tj = int(np.argmin(s_turn)), int(np.argmax(s_turn))

    # Pick sharpest fact turn inside predicted `sb` session if turn model picked a different session
    ib = np.where(sids == sb)[0]
    tj_in_sb = int(ib[int(np.argmax(s_turn[ib]))]) if ib.size > 0 else tj
    ia = np.where(sids == sa)[0]
    ti_in_sa = int(ia[int(np.argmin(s_turn[ia]))]) if ia.size > 0 else ti

    return dict(
        s_sess=s_sess, s_turn=s_turn,
        gate_sess=gate_s, gate_turn=gate_t,
        gate_comb=0.5 * (gate_s + gate_t),
        pred_s_old=sa, pred_s_new=sb,
        pred_t_old=ti_in_sa, pred_t_new=tj_in_sb,
        pred_t_old_raw=ti, pred_t_new_raw=tj,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--model", choices=tuple(MODEL_PATHS.keys()), required=True)
    ap.add_argument("--judge-model", choices=tuple(MODEL_PATHS.keys()), default="qwen3_8b")
    ap.add_argument("--sess-ckpt", type=Path, required=True)
    ap.add_argument("--turn-ckpt", type=Path, required=True)
    ap.add_argument("--gate-tau", type=float, default=0.50, help="Conflict gate threshold calibrated on val40.")
    ap.add_argument("--n-valid", type=int, default=30, help="Number of matched Valid-Control blind scenarios.")
    ap.add_argument("--max-new", type=int, default=192)
    ap.add_argument("--prefill-chunk", type=int, default=512)
    ap.add_argument("--gpu-mib", type=str, default="")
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
    print(f"[BiFlowV2-E2E] {args.model} | BLIND test60 remaining={len(missing)}/{len(cohort)} | gate_tau={args.gate_tau}", flush=True)

    if missing:
        tok = transformers.AutoTokenizer.from_pretrained(weights, use_fast=True, local_files_only=True)
        torch.manual_seed(2026)
        torch.set_float32_matmul_precision("highest")
        model = load_model_with_caps(weights, args.gpu_mib, 0, args.device)
        in_dev = model.get_input_embeddings().weight.device
        eos = collect_eos_ids(tok)
        f15 = int(len(model.model.layers) * 0.15)

        ext = BiFlowV2Extractor(model, n_depth=8)
        sess_pack = load_v2_ckpt(args.sess_ckpt, torch.device("cpu"))
        turn_pack = load_v2_ckpt(args.turn_ckpt, torch.device("cpu"))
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
                        for si, sess in enumerate(win.sessions):
                            for ti, turn in enumerate(sess):
                                is_o = (si == win.pos_old and ti == gp.old_fact_turn_idx)
                                is_n = (win.pos_new is not None and si == win.pos_new and ti == gp.new_fact_turn_idx)
                                if turn.get("role") == "user" or is_o or is_n:
                                    u_spans.append(gp.turn_spans[si][ti])
                                    t_sids.append(si)
                                    role_s = "User" if turn.get("role") == "user" else "Assistant"
                                    u_texts.append(f"{role_s}: {turn.get('content', '')}")

                        # ONE SINGLE PREFILL for BOTH BiFlow-v2 localization AND all Replay-Query arms!
                        feats, base_kv = ext.extract(
                            gp.tokens, gp.session_spans, u_spans, t_sids, gp.query_span,
                            prefill_chunk=args.prefill_chunk, return_kv=True,
                        )
                        zp_so, zp_sn, zp_to, zp_tn = zero_param_predict(feats)
                        bf = biflow_v2_predict(feats, sess_pack, turn_pack, torch.device("cpu"))

                        q_start = gp.query_suffix_start
                        last = torch.tensor([[gp.tokens[-1]]], dtype=torch.long, device=in_dev)
                        q_suf_plain = torch.tensor([gp.tokens[q_start:]], dtype=torch.long, device=in_dev)
                        q_suf_ver = torch.tensor([build_rq_verify_suffix(tok, gp.tokens, q_start)], dtype=torch.long, device=in_dev)

                        # 1. Vanilla
                        van_txt = tok.decode(
                            generate_ids_fast(model, eos, base_kv, last, (), (), f15, 1.0, 1.0, 0.80, max_new=args.max_new),
                            skip_special_tokens=True,
                        )
                        base_kv.crop(q_start)

                        def _run_rq(sup_sp, bst_sp, tau_s, boost_m, suf_t):
                            ids = generate_ids_fast(model, eos, base_kv, suf_t, sup_sp, bst_sp, f15, tau_s, boost_m, 0.80, max_new=args.max_new)
                            base_kv.crop(q_start)
                            return tok.decode(ids, skip_special_tokens=True)

                        # 2. Zero-Parameter Physics Focus-New (100% blind, 0 trained params!)
                        zp_nn = tuple(Span(s, e, 1.0) for si, (s, e) in enumerate(gp.session_spans) if si != zp_sn)
                        zp_nt = _sp(u_spans[zp_tn])
                        arms: Dict[str, str] = {"vanilla": van_txt}
                        arms["zero_param_focus_new"] = _run_rq(zp_nn, zp_nt, 0.05, 6.0, q_suf_plain)

                        # 3-7. BiFlow-v2 Gated Signed Policies (100% blind!)
                        fire = (bf["gate_comb"] >= args.gate_tau)
                        if not fire:
                            arms["biflow_v2_sup_old"] = van_txt
                            arms["biflow_v2_focus_new"] = van_txt
                            arms["biflow_v2_signed_adapt"] = van_txt
                            arms["biflow_v2_signed_verify"] = van_txt
                            arms["biflow_v2_signed_echo_verify"] = van_txt
                        else:
                            bf_so, bf_sn = bf["pred_s_old"], bf["pred_s_new"]
                            bf_tn = bf["pred_t_new"]
                            so_sp = _sp(gp.session_spans[bf_so])
                            nn_sp = tuple(Span(s, e, 1.0) for si, (s, e) in enumerate(gp.session_spans) if si != bf_sn)
                            nt_sp = _sp(u_spans[bf_tn])
                            # Suppress predicted old session
                            arms["biflow_v2_sup_old"] = _run_rq(so_sp, (), 0.03, 1.0, q_suf_plain)
                            # Focus predicted new turn + suppress non-new sessions (gentle 3x boost to avoid Llama over-sharpening!)
                            arms["biflow_v2_focus_new"] = _run_rq(nn_sp, nt_sp, 0.05, 3.0, q_suf_plain)
                            # Signed adaptive: suppress non-new + boost predicted new turn!
                            arms["biflow_v2_signed_adapt"] = _run_rq(nn_sp, nt_sp, 0.04, 6.0, q_suf_plain)
                            arms["biflow_v2_signed_verify"] = _run_rq(nn_sp, nt_sp, 0.04, 3.0, q_suf_ver)
                            # Signed KV-Crop Echo+Verify: suppress predicted old KV (0.03) + echo predicted new turn + verify (0% history re-prefill!)
                            bf_ts = win.timestamps[bf_sn] if bf_sn < len(win.timestamps) else ""
                            q_suf_bf_echo = torch.tensor(
                                [build_rq_echo_verify_suffix(tok, gp.tokens, q_start, u_texts[bf_tn], bf_ts)],
                                dtype=torch.long, device=in_dev,
                            )
                            arms["biflow_v2_signed_echo_verify"] = _run_rq(so_sp, (), 0.03, 1.0, q_suf_bf_echo)

                        # 8-10. Oracle Upper Bounds (STALE only)
                        if vname == "stale":
                            o_nn = tuple(Span(s, e, 1.0) for si, (s, e) in enumerate(gp.session_spans) if si != gp.pos_new)
                            o_so = _sp(gp.session_spans[gp.pos_old])
                            o_nt = _sp(gp.granular_spans["new_fact_turn"])
                            arms["oracle_rq_focus_new"] = _run_rq(o_nn, o_nt, 0.05, 3.0, q_suf_plain)
                            arms["oracle_rq_focus_verify"] = _run_rq(o_nn, o_nt, 0.05, 3.0, q_suf_ver)
                            o_msg = win.sessions[win.pos_new][gp.new_fact_turn_idx]
                            o_txt = f"{'User' if o_msg['role'] == 'user' else 'Assistant'}: {o_msg['content']}"
                            o_ts = win.timestamps[win.pos_new] if win.pos_new < len(win.timestamps) else ""
                            q_suf_o_echo = torch.tensor(
                                [build_rq_echo_verify_suffix(tok, gp.tokens, q_start, o_txt, o_ts)],
                                dtype=torch.long, device=in_dev,
                            )
                            arms["oracle_rq_signed_echo_verify"] = _run_rq(o_so, (), 0.03, 1.0, q_suf_o_echo)

                        del base_kv
                        torch.cuda.empty_cache()

                        dst[dk] = dict(
                            query=q_txt,
                            gate_sess=round(bf["gate_sess"], 4),
                            gate_turn=round(bf["gate_turn"], 4),
                            gate_comb=round(bf["gate_comb"], 4),
                            fired=bool(fire),
                            pred_s_old=int(bf["pred_s_old"]),
                            pred_s_new=int(bf["pred_s_new"]),
                            zp_s_new=int(zp_sn),
                            arms=arms,
                        )
                save(rows_dir / f"{uid}.json", rec)
                if num == 1 or num % 5 == 0 or num == len(missing):
                    dt = time.time() - t0
                    print(f"  [BiFlowV2-E2E {args.model} {num:2d}/{len(missing)}] elapsed={dt:.0f}s ({dt/num:.1f}s/item)", flush=True)
                if num % 10 == 0:
                    gc.collect()

        del model
        gc.collect()
        torch.cuda.empty_cache()

    # Official STALE Judge (All-In-One for STALE + Valid-Control Judge for Valid-Control)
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

    print(f"[BiFlowV2-Judge] Remaining official judge calls: {len(jobs)}", flush=True)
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
            print(f"  [BiFlowV2-Judge {min(s+32, len(jobs)):3d}/{len(jobs)}] elapsed={time.time()-t0:.0f}s", flush=True)

    # Summarize cleanly (IPA PRIMARY + SR + PR + Overall + Valid-Control Safety!)
    summary: Dict[str, Any] = {"model": args.model, "n_test": len(rows), "n_valid": len(vc_rows), "stale": {}, "valid_ctrl": {}}
    v_ipa = np.array([int(grades[r["uid"]]["stale"]["vanilla"]["dim3_eval"]["pass"]) for r in rows], dtype=int)
    v_all = np.array([int(grades[r["uid"]]["stale"]["vanilla"][dk.replace("_query", "_eval")]["pass"]) for dk in DIMS for r in rows], dtype=int)
    print(f"\n================ [{args.model}] BLIND TEST60 CLOSED-LOOP EVALUATION (N={len(rows)} scenarios = {len(rows)*3} queries) ================")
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
            f"  {arm:25s} | IPA={st['IPA']:5.2f}% ({st['dIPA']:+6.2f}pp, R/H={R_ipa:2d}/{H_ipa:2d}) "
            f"| All={st['Overall']:5.2f}% ({st['dOverall']:+6.2f}pp) | SR={st['SR']:5.1f} PR={st['PR']:5.1f}"
        )

    if vc_rows:
        vc_v = np.array([int(grades[r["uid"]]["valid_ctrl"]["vanilla"][dk.replace("_query", "_eval")]["pass"]) for dk in DIMS for r in vc_rows], dtype=int)
        fire_rate = float(np.mean([float(r["valid_dims"][dk]["fired"]) for r in vc_rows for dk in DIMS]) * 100.0)
        st_fire = float(np.mean([float(r["stale_dims"][dk]["fired"]) for r in rows for dk in DIMS]) * 100.0)
        print(f"\n  [SAFETY: MATCHED VALID-CONTROL (N={len(vc_rows)}x3={len(vc_rows)*3} queries) | FireRate: STALE={st_fire:.1f}% vs VC={fire_rate:.1f}%]")
        for arm in vc_arms:
            arr = np.array([int(grades[r["uid"]]["valid_ctrl"][arm][dk.replace("_query", "_eval")]["pass"]) for dk in DIMS for r in vc_rows], dtype=int)
            st = dict(Overall=round(float(arr.mean() * 100), 2), delta=round(float((arr - vc_v).mean() * 100), 2))
            summary["valid_ctrl"][arm] = st
            print(f"    {arm:25s} | ValidCtrl={st['Overall']:5.2f}% ({st['delta']:+6.2f}pp)")
    save(args.out / "e2e_summary.json", summary)


if __name__ == "__main__":
    main()
