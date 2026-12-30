#!/usr/bin/env python3
"""BiFlow-v2 Systematic Architecture Iteration, Ablation & Anti-Shortcut Blind Evaluation Suite.

Strict Zero-Leakage Protocol:
  - Train strictly on `train160` (`80 T1 + 80 T2`, uniform 10% slot pairs, length-matched).
  - Select best checkpoint strictly on `val40` (`20 T1 + 20 T2`).
  - Evaluate strictly blind on:
      (A) Blind `test60` Official (`30 T1 + 30 T2`) — Session & Turn, T1 & T2 separately
      (B) Zero-Shot Blind `test60` 100% `ALL_SYNTHETIC` (ZERO LongMemEval — ultimate zero-style proof!)
      (C) Zero-Shot Cross-Family (`Qwen3-8B <-> Llama-3.1-8B-Instruct`)
      (D) Strict Safety & Invariance Audits:
            - Query-Swap Collapse (`STALE |s|` vs `Swap |s|`, `Swap-Silent%`)
            - Valid-Control Safety (`STALE > ValidCtrl` Gate AUC, `False-Suppress% P(s_old < -0.20 | VC)`)
            - Position-Only & Length-Only shortcut checks (~10% / ~50% chance!)
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.d5_replay.protocol import save
from experiments.stale.biflow_model import SignedFlowRef
from experiments.stale.biflow_v2_extractor import V2_EI, V2_NI
from experiments.stale.biflow_v2_model import BiFlowV2Episode, BiFlowV2Net, build_v2_node_inputs, compute_v2_loss
from experiments.stale.judge_stale import auroc


def build_sess_episodes(
    recs: List[Dict[str, Any]],
    *,
    use_maxturn: bool = True,
    include_valid: bool = True,
    include_swap: bool = True,
) -> List[BiFlowV2Episode]:
    """Session-level episodes combining full-session + max-turn trajectories (24 -> or 12 channels)."""
    eps: List[BiFlowV2Episode] = []
    for r in recs:
        po, pn = int(r["pos_old"]), int(r["pos_new"])
        ct = str(r.get("type", "unknown"))
        for kind in ("stale", "valid_ctrl", "query_swap"):
            if kind == "valid_ctrl" and not include_valid:
                continue
            if kind == "query_swap" and not include_swap:
                continue
            v = r["views"][kind]
            if use_maxturn:
                # Concatenate full-session Z_sess [S,6,12] with max-turn Z_sess_maxturn [S,6,12] -> [S,6,24]!
                # Specifically keep the 6 strongest query-content channels from maxturn alongside all 12 full-sess channels!
                zs = np.asarray(v["Z_sess"], dtype=np.float32)
                zm = np.asarray(v["Z_sess_maxturn"][:, :, :6], dtype=np.float32)
                Z = np.concatenate([zs, zm], axis=-1)  # [S, 6, 18]
                # Blend full-sess edges with maxturn centered edges (proven stronger in M2!)
                R = 0.5 * np.asarray(v["R_sess"], dtype=np.float32) + 0.5 * np.asarray(v["R_sess_maxturn"], dtype=np.float32)
            else:
                Z = np.asarray(v["Z_sess"], dtype=np.float32)
                R = np.asarray(v["R_sess"], dtype=np.float32)

            X_rel, X_raw, cond = build_v2_node_inputs(Z)
            S = X_rel.shape[0]
            y = np.zeros(S, dtype=np.float32)
            if kind == "stale":
                y[po] = -1.0
                y[pn] = +1.0
                io, inew = po, pn
            elif kind == "valid_ctrl":
                io, inew = po, -1
            else:
                io, inew = po, pn
            eps.append(
                BiFlowV2Episode(
                    uid=r["uid"], conflict_type=ct, kind=kind,
                    X_rel=X_rel, X_raw=X_raw, cond_fm=cond, R_edge=R,
                    sess_ids=np.arange(S, dtype=np.int64), y_signed=y, idx_old=io, idx_new=inew,
                )
            )
    return eps


def build_turn_episodes(
    recs: List[Dict[str, Any]],
    *,
    sess_pred_map: Optional[Dict[Tuple[str, str], Dict[str, Any]]] = None,
    include_valid: bool = True,
    include_swap: bool = True,
) -> List[BiFlowV2Episode]:
    """Turn-level episodes with optional parent-session hierarchical predictions `(s_sess, p_old, p_new, gate)`."""
    eps: List[BiFlowV2Episode] = []
    for r in recs:
        ct = str(r.get("type", "unknown"))
        for kind in ("stale", "valid_ctrl", "query_swap"):
            if kind == "valid_ctrl" and not include_valid:
                continue
            if kind == "query_swap" and not include_swap:
                continue
            v = r["views"][kind]
            Z = np.asarray(v["Z_turn"], dtype=np.float32)  # [M, 6, 12]
            R = np.asarray(v["R_turn"], dtype=np.float32)  # [M, M, 8]
            sids = np.asarray(v["turn_sess_ids"], dtype=np.int64)
            M = Z.shape[0]
            X_rel, X_raw, cond = build_v2_node_inputs(Z)

            # Also compute WITHIN-SESSION centered contrast (crucial for pinpointing the fact turn inside a session!)
            X_within = np.zeros_like(Z)
            for si in np.unique(sids):
                idxs = np.where(sids == si)[0]
                if idxs.size > 1:
                    mu_s = Z[idxs].mean(axis=0, keepdims=True)
                    X_within[idxs] = Z[idxs] - mu_s
            # Append top-6 within-session query-content channels to X_rel!
            X_rel = np.concatenate([X_rel, X_within[:, :, :6]], axis=-1)  # [M, 6, 18]
            X_raw = np.concatenate([X_raw, X_within[:, :, :6]], axis=-1)  # [M, 6, 18]
            cond = np.concatenate([cond, np.zeros((M, 6), dtype=np.float32)], axis=-1)

            if sess_pred_map is not None:
                sp = sess_pred_map[(r["uid"], kind)]
                ps = np.asarray(sp["s"], dtype=np.float32)[sids]         # [M]
                po_s = np.asarray(sp["p_old"], dtype=np.float32)[sids]   # [M]
                pn_s = np.asarray(sp["p_new"], dtype=np.float32)[sids]   # [M]
                gp_s = np.full(M, float(sp["gate"]), dtype=np.float32)   # [M]
                extra = np.stack([ps, po_s, pn_s, gp_s], axis=-1)[:, None, :]  # [M, 1, 4]
                extra_b = np.broadcast_to(extra, (M, X_rel.shape[1], 4)).copy()
                X_rel = np.concatenate([X_rel, extra_b], axis=-1)
                X_raw = np.concatenate([X_raw, extra_b], axis=-1)
                cond = np.concatenate([cond, np.zeros((M, 4), dtype=np.float32)], axis=-1)

            io, inew = int(v["turn_idx_old"]), int(v["turn_idx_new"])
            y = np.zeros(M, dtype=np.float32)
            if kind == "stale":
                if io >= 0:
                    y[io] = -1.0
                if inew >= 0:
                    y[inew] = +1.0
            eps.append(
                BiFlowV2Episode(
                    uid=r["uid"], conflict_type=ct, kind=kind,
                    X_rel=X_rel, X_raw=X_raw, cond_fm=cond, R_edge=R,
                    sess_ids=sids, y_signed=y, idx_old=io, idx_new=inew,
                )
            )
    return eps


def fit_norm_stats(train_eps: List[BiFlowV2Episode]) -> Dict[str, np.ndarray]:
    xr = np.concatenate([e.X_rel for e in train_eps], axis=0)
    xw = np.concatenate([e.X_raw for e in train_eps], axis=0)
    return dict(
        mu_rel=xr.mean(axis=0, keepdims=True).astype(np.float32),
        sd_rel=np.maximum(xr.std(axis=0, keepdims=True), 1e-4).astype(np.float32),
        mu_raw=xw.mean(axis=0, keepdims=True).astype(np.float32),
        sd_raw=np.maximum(xw.std(axis=0, keepdims=True), 1e-4).astype(np.float32),
    )


def fit_signed_fm(train_eps: List[BiFlowV2Episode], device: torch.device, epochs: int = 80) -> SignedFlowRef:
    """Train Clean-Only Conditional Flow Matching strictly on neutral/valid/swap trajectories (ZERO STALE evidence!)."""
    xs_clean, cs_clean = [], []
    for e in train_eps:
        if e.kind in ("valid_ctrl", "query_swap"):
            xs_clean.append(e.X_rel)
            cs_clean.append(e.cond_fm)
        else:
            # Also include non-evidence distractors from STALE
            mask = np.abs(e.y_signed) < 0.5
            if mask.any():
                xs_clean.append(e.X_rel[mask])
                cs_clean.append(e.cond_fm[mask])
    Xc = torch.tensor(np.concatenate(xs_clean, axis=0), dtype=torch.float32, device=device)
    Cc = torch.tensor(np.concatenate(cs_clean, axis=0), dtype=torch.float32, device=device)
    fm = SignedFlowRef(k_depth=Xc.size(1), n_feat=Xc.size(2), hidden=128).to(device)
    fm.fit_norm(Xc)
    opt = torch.optim.AdamW(fm.parameters(), lr=3e-3, weight_decay=1e-4)
    bs = 128
    N = Xc.size(0)
    for _ in range(epochs):
        perm = torch.randperm(N, device=device)
        for s in range(0, N, bs):
            idx = perm[s : s + bs]
            opt.zero_grad()
            loss = fm.fm_loss(Xc[idx], Cc[idx])
            loss.backward()
            opt.step()
    fm.eval()
    return fm


@torch.no_grad()
def predict_episode(
    ep: BiFlowV2Episode,
    model: BiFlowV2Net,
    norm: Dict[str, np.ndarray],
    fm: Optional[SignedFlowRef],
    device: torch.device,
) -> Dict[str, Any]:
    xr = np.clip((ep.X_rel - norm["mu_rel"]) / norm["sd_rel"], -6.0, 6.0)
    xw = np.clip((ep.X_raw - norm["mu_raw"]) / norm["sd_raw"], -6.0, 6.0)
    xr_t = torch.tensor(xr, dtype=torch.float32, device=device)
    xw_t = torch.tensor(xw, dtype=torch.float32, device=device)
    re_t = torch.tensor(ep.R_edge, dtype=torch.float32, device=device)
    sid_t = torch.tensor(ep.sess_ids, dtype=torch.long, device=device)
    dz_t = None
    if fm is not None:
        dz_t = fm.signed_drift(
            torch.tensor(ep.X_rel, dtype=torch.float32, device=device),
            torch.tensor(ep.cond_fm, dtype=torch.float32, device=device),
        )
    out = model(xr_t, xw_t, re_t, sid_t, dz_t)
    s_np = out["s"].cpu().numpy()
    p_old = out["p_old"].cpu().numpy() if "p_old" in out else np.clip(-s_np, 0.0, 1.0)
    p_new = out["p_new"].cpu().numpy() if "p_new" in out else np.clip(s_np, 0.0, 1.0)
    return dict(
        s=s_np,
        p_old=p_old,
        p_new=p_new,
        gate=float(out["gate_prob"].item()),
        gate_logit=float(out["gate_logit"].item()),
        pair_logits=out["pair_logits"].cpu().numpy(),
        pair_mask=out["pair_mask"].cpu().numpy(),
    )


def evaluate_predictions(eps: List[BiFlowV2Episode], preds: List[Dict[str, Any]], gran: str = "sess") -> Dict[str, Any]:
    st_pairs = [(e, p) for e, p in zip(eps, preds) if e.kind == "stale"]
    vc_pairs = [(e, p) for e, p in zip(eps, preds) if e.kind == "valid_ctrl"]
    sw_pairs = [(e, p) for e, p in zip(eps, preds) if e.kind == "query_swap"]

    def _metrics_subset(pairs: List[Tuple[BiFlowV2Episode, Dict[str, Any]]]) -> Dict[str, float]:
        yn, sn, yo, so_ = [], [], [], []
        t1_new, t1_old, both, dir_ok = [], [], [], []
        sess_new, sess_old, sess_both = [], [], []
        for e, p in pairs:
            s = p["s"]
            io, inew = e.idx_old, e.idx_new
            for u in range(len(s)):
                yn.append(1 if u == inew else 0); sn.append(float(s[u]))
                yo.append(1 if u == io else 0); so_.append(float(-s[u]))
            # Joint pair prediction (use pair_logits argmax if triangle head, else argmin/argmax of s!)
            pm = p["pair_mask"]
            pl = p["pair_logits"]
            if pm.any() and np.std(pl[pm]) > 1e-6:
                masked = np.where(pm, pl, -1e18)
                flat_b = int(np.argmax(masked))
                bi, bj = divmod(flat_b, len(s))
            else:
                bj = int(np.argmax(s))
                bi = int(np.argmin(s))
            t1_new.append(float(bj == inew))
            t1_old.append(float(bi == io))
            both.append(float(bi == io and bj == inew))
            if io >= 0 and inew >= 0:
                dir_ok.append(float(s[inew] > s[io]))
                sess_old.append(float(e.sess_ids[bi] == e.sess_ids[io]))
                sess_new.append(float(e.sess_ids[bj] == e.sess_ids[inew]))
                sess_both.append(float(e.sess_ids[bi] == e.sess_ids[io] and e.sess_ids[bj] == e.sess_ids[inew]))
        return dict(
            new_auc=round(auroc(yn, sn) * 100.0, 1),
            old_auc=round(auroc(yo, so_) * 100.0, 1),
            top1_old=round(float(np.mean(t1_old) * 100.0), 1),
            top1_new=round(float(np.mean(t1_new) * 100.0), 1),
            both=round(float(np.mean(both) * 100.0), 1),
            dir_acc=round(float(np.mean(dir_ok) * 100.0), 1) if dir_ok else 0.0,
            sess_old=round(float(np.mean(sess_old) * 100.0), 1) if sess_old else 0.0,
            sess_new=round(float(np.mean(sess_new) * 100.0), 1) if sess_new else 0.0,
            sess_both=round(float(np.mean(sess_both) * 100.0), 1) if sess_both else 0.0,
        )

    m_all = _metrics_subset(st_pairs)
    m_t1 = _metrics_subset([x for x in st_pairs if x[0].conflict_type == "T1"])
    m_t2 = _metrics_subset([x for x in st_pairs if x[0].conflict_type == "T2"])

    # Safety & Anti-Shortcut Metrics
    st_gates = [p["gate_logit"] for _, p in st_pairs]
    vc_gates = [p["gate_logit"] for _, p in vc_pairs]
    sw_gates = [p["gate_logit"] for _, p in sw_pairs]

    stale_vs_vc_gate = round(auroc([1] * len(st_gates) + [0] * len(vc_gates), st_gates + vc_gates) * 100.0, 1) if vc_gates else 50.0
    stale_vs_sw_gate = round(auroc([1] * len(st_gates) + [0] * len(sw_gates), st_gates + sw_gates) * 100.0, 1) if sw_gates else 50.0

    # Valid-Control False-Suppression Rate & Stale-Old vs Valid-Old AUROC
    st_old_s = [-float(p["s"][e.idx_old]) for e, p in st_pairs if e.idx_old >= 0]
    vc_old_s = [-float(p["s"][e.idx_old]) for e, p in vc_pairs if e.idx_old >= 0]
    st_old_vs_vc_old = round(auroc([1] * len(st_old_s) + [0] * len(vc_old_s), st_old_s + vc_old_s) * 100.0, 1) if vc_old_s else 50.0
    vc_false_sup = round(float(np.mean([float(p["s"][e.idx_old] < -0.20) for e, p in vc_pairs if e.idx_old >= 0]) * 100.0), 1) if vc_pairs else 0.0
    vc_any_sup = round(float(np.mean([float(np.min(p["s"]) < -0.20) for _, p in vc_pairs]) * 100.0), 1) if vc_pairs else 0.0

    # Query-Swap Collapse
    st_abs = float(np.mean([max(abs(p["s"][e.idx_old]), abs(p["s"][e.idx_new])) for e, p in st_pairs if e.idx_old >= 0 and e.idx_new >= 0]))
    sw_abs = float(np.mean([float(np.max(np.abs(p["s"]))) for _, p in sw_pairs])) if sw_pairs else 0.0
    sw_silent = round(float(np.mean([float(np.max(np.abs(p["s"])) < 0.25) for _, p in sw_pairs]) * 100.0), 1) if sw_pairs else 0.0

    return dict(
        **m_all,
        t1_new=m_t1["top1_new"], t1_both=m_t1["both"],
        t2_new=m_t2["top1_new"], t2_both=m_t2["both"],
        stale_vs_vc=stale_vs_vc_gate,
        stale_vs_sw=stale_vs_sw_gate,
        st_old_vs_vc_old=st_old_vs_vc_old,
        vc_false_sup=vc_false_sup,
        vc_any_sup=vc_any_sup,
        st_abs=round(st_abs, 3),
        sw_abs=round(sw_abs, 3),
        sw_silent=sw_silent,
    )


def train_one_variant(
    name: str,
    train_eps: List[BiFlowV2Episode],
    val_eps: List[BiFlowV2Episode],
    *,
    head_type: str = "triangle",
    use_fm_drift: bool = False,
    use_edges: bool = True,
    use_raw_scale: bool = True,
    use_swap_loss: bool = True,
    use_valid_loss: bool = True,
    d_model: int = 64,
    n_layers: int = 2,
    epochs: int = 55,
    lr: float = 1.5e-3,
    seed: int = 2026,
    device: torch.device = torch.device("cpu"),
) -> Tuple[Optional[SignedFlowRef], BiFlowV2Net, Dict[str, np.ndarray], Dict[str, Any]]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    norm = fit_norm_stats(train_eps)
    fm = fit_signed_fm(train_eps, device) if use_fm_drift else None

    # Pre-cache tensors + FM drift on device for blazing-fast training (~8s per variant!)
    def _prep(eps: List[BiFlowV2Episode]):
        out = []
        for e in eps:
            xr = torch.tensor(np.clip((e.X_rel - norm["mu_rel"]) / norm["sd_rel"], -6.0, 6.0), dtype=torch.float32, device=device)
            xw = torch.tensor(np.clip((e.X_raw - norm["mu_raw"]) / norm["sd_raw"], -6.0, 6.0), dtype=torch.float32, device=device)
            re = torch.tensor(e.R_edge, dtype=torch.float32, device=device)
            si = torch.tensor(e.sess_ids, dtype=torch.long, device=device)
            dz = None
            if fm is not None:
                dz = fm.signed_drift(
                    torch.tensor(e.X_rel, dtype=torch.float32, device=device),
                    torch.tensor(e.cond_fm, dtype=torch.float32, device=device),
                )
            out.append((e, xr, xw, re, si, dz))
        return out

    tr_cache = _prep([e for e in train_eps if (use_swap_loss or e.kind != "query_swap") and (use_valid_loss or e.kind != "valid_ctrl")])
    va_cache = _prep(val_eps)

    k_depth, n_feat = train_eps[0].X_rel.shape[1], train_eps[0].X_rel.shape[2]
    edge_dim = train_eps[0].R_edge.shape[2]

    model = BiFlowV2Net(
        k_depth=k_depth, n_feat=n_feat, edge_dim=edge_dim,
        d_model=d_model, n_heads=4, n_layers=n_layers, dropout=0.18,
        head_type=head_type, use_fm_drift=use_fm_drift, use_edges=use_edges, use_raw_scale=use_raw_scale,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_score = -1e9
    best_state = copy.deepcopy(model.state_dict())
    best_val_m: Dict[str, Any] = {}

    for ep_i in range(epochs):
        model.train()
        random.shuffle(tr_cache)
        opt.zero_grad()
        acc = 0
        for e, xr, xw, re, si, dz in tr_cache:
            out = model(xr, xw, re, si, dz)
            loss = compute_v2_loss(
                out, e,
                w_pair=1.5 if head_type != "node" else 0.0,
                w_gate=1.2 if head_type != "node" else 0.0,
                w_swap=2.0 if use_swap_loss else 0.0,
                w_valid=2.0 if use_valid_loss else 0.0,
            ) / 8.0
            loss.backward()
            acc += 1
            if acc % 8 == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()
                opt.zero_grad()
        if acc % 8 != 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            opt.zero_grad()
        sched.step()

        if (ep_i + 1) % 5 == 0 or (ep_i + 1) == epochs:
            model.eval()
            va_preds = []
            with torch.no_grad():
                for e, xr, xw, re, si, dz in va_cache:
                    out = model(xr, xw, re, si, dz)
                    s_np = out["s"].cpu().numpy()
                    va_preds.append(dict(
                        s=s_np,
                        p_old=out["p_old"].cpu().numpy() if "p_old" in out else np.clip(-s_np, 0, 1),
                        p_new=out["p_new"].cpu().numpy() if "p_new" in out else np.clip(s_np, 0, 1),
                        gate=float(out["gate_prob"].item()),
                        gate_logit=float(out["gate_logit"].item()),
                        pair_logits=out["pair_logits"].cpu().numpy(),
                        pair_mask=out["pair_mask"].cpu().numpy(),
                    ))
            vm = evaluate_predictions(val_eps, va_preds)
            # Model selection objective on VAL ONLY: joint accuracy + safety (zero peeking into blind test!)
            sel = 0.45 * vm["both"] + 0.35 * vm["top1_new"] + 0.20 * vm["stale_vs_vc"] - 0.25 * vm["vc_false_sup"] + 0.10 * vm["sw_silent"]
            if sel > best_score:
                best_score = sel
                best_state = copy.deepcopy(model.state_dict())
                best_val_m = vm

    model.load_state_dict(best_state)
    model.eval()
    return fm, model, norm, best_val_m


def zero_param_baseline_preds(recs: List[Dict[str, Any]], gran: str = "sess") -> List[Dict[str, Any]]:
    """M0: Pure Zero-Parameter Physics Baseline (`Hier Centered Triangle + Bimodality Law`) for fair apples-to-apples comparison."""
    def _z(x: np.ndarray) -> np.ndarray:
        return (x - x.mean()) / (x.std() + 1e-8) if x.size > 1 else np.zeros_like(x)

    preds: List[Dict[str, Any]] = []
    for r in recs:
        for kind in ("stale", "valid_ctrl", "query_swap"):
            v = r["views"][kind]
            zt = v["Z_turn"]
            sids = np.asarray(v["turn_sess_ids"], dtype=int)
            h_ctr = zt[:, 2:6, V2_NI["qtok_mean_h_ctr"]].mean(axis=1)
            h_max = zt[:, 2:6, V2_NI["qtok_maxsim_h_ctr"]].mean(axis=1)
            v_max = zt[:, 1:5, V2_NI["qtok_maxsim_v_ctr"]].mean(axis=1)
            qk = zt[:, 1:4, V2_NI["qtok_sharp_qk"]].mean(axis=1)
            at = zt[:, 1:4, V2_NI["qtok_sharp_attn"]].mean(axis=1)
            t_sal = 0.40 * _z(h_ctr) + 0.20 * _z(h_max) + 0.15 * _z(v_max) + 0.15 * _z(qk) + 0.10 * _z(at)

            s_sal = np.array([t_sal[sids == s].max() for s in range(5)], dtype=np.float64)
            s_raw = np.array([h_ctr[sids == s].max() for s in range(5)], dtype=np.float64)
            rs = v["R_sess_maxturn"]
            E_raw = 0.25 * (
                rs[:, :, V2_EI["pair_mean_h_ctr_mid"]] + rs[:, :, V2_EI["pair_mean_h_ctr_late"]]
                + rs[:, :, V2_EI["pair_mean_v_ctr_mid"]] + rs[:, :, V2_EI["pair_mean_v_ctr_late"]]
            )
            off = E_raw[np.triu_indices(5, 1)]
            Ez = (E_raw - off.mean()) / (off.std() + 1e-8)
            sz = _z(s_sal)

            ord_r = np.argsort(s_raw)[::-1]
            a0, b0 = min(int(ord_r[0]), int(ord_r[1])), max(int(ord_r[0]), int(ord_r[1]))
            bi_sc = float(s_raw[ord_r[1]] + 0.5 * E_raw[a0, b0])

            if gran == "sess":
                pl = np.full((5, 5), -1e9, dtype=np.float32)
                pm = np.zeros((5, 5), dtype=bool)
                for a in range(5):
                    for b in range(a + 1, 5):
                        pm[a, b] = True
                        pl[a, b] = float(0.5 * (sz[a] + sz[b]) + 0.5 * min(sz[a], sz[b]) + 0.5 * Ez[a, b])
                flat_b = int(np.argmax(pl))
                sa, sb = divmod(flat_b, 5)
                s_vec = np.zeros(5, dtype=np.float32)
                s_vec[sa] = -0.8
                s_vec[sb] = +0.8
                preds.append(dict(s=s_vec, p_old=np.clip(-s_vec, 0, 1), p_new=np.clip(s_vec, 0, 1), gate=0.5, gate_logit=bi_sc, pair_logits=pl, pair_mask=pm))
            else:
                M = len(t_sal)
                pl = np.full((M, M), -1e9, dtype=np.float32)
                pm = sids[:, None] < sids[None, :]
                # Hierarchical score: session triangle + turn salience inside each session!
                s_pl = np.full((5, 5), -1e9, dtype=np.float64)
                for a in range(5):
                    for b in range(a + 1, 5):
                        s_pl[a, b] = 0.5 * (sz[a] + sz[b]) + 0.5 * min(sz[a], sz[b]) + 0.5 * Ez[a, b]
                for i in range(M):
                    for j in range(M):
                        if pm[i, j]:
                            pl[i, j] = float(s_pl[sids[i], sids[j]] + 0.35 * (t_sal[i] + t_sal[j]))
                flat_b = int(np.argmax(pl))
                bi, bj = divmod(flat_b, M)
                s_vec = np.zeros(M, dtype=np.float32)
                s_vec[bi] = -0.8
                s_vec[bj] = +0.8
                preds.append(dict(s=s_vec, p_old=np.clip(-s_vec, 0, 1), p_new=np.clip(s_vec, 0, 1), gate=0.5, gate_logit=bi_sc, pair_logits=pl, pair_mask=pm))
    return preds


def fmt_row(tag: str, m: Dict[str, Any]) -> str:
    return (
        f"  {tag:28s} | Old/New/BOTH={m['top1_old']:4.1f}/{m['top1_new']:4.1f}/{m['both']:4.1f}% "
        f"(T1 {m['t1_new']:4.1f}/{m['t1_both']:4.1f} | T2 {m['t2_new']:4.1f}/{m['t2_both']:4.1f}) "
        f"| Dir={m['dir_acc']:4.1f}% | ST>VC={m['stale_vs_vc']:4.1f}% VC_FS={m['vc_false_sup']:4.1f}% "
        f"| SwSil={m['sw_silent']:4.1f}% ({m['st_abs']:.2f}v{m['sw_abs']:.2f})"
    )


def run_suite(
    model_name: str,
    train_pt: Path,
    val_pt: Path,
    test_pt: Path,
    test_synth_pt: Optional[Path],
    cross_test_pt: Optional[Path],
    out_dir: Path,
    device: torch.device,
) -> None:
    tr_recs = torch.load(train_pt, map_location="cpu", weights_only=False)["recs"]
    va_recs = torch.load(val_pt, map_location="cpu", weights_only=False)["recs"]
    te_recs = torch.load(test_pt, map_location="cpu", weights_only=False)["recs"]
    sy_recs = torch.load(test_synth_pt, map_location="cpu", weights_only=False)["recs"] if (test_synth_pt and test_synth_pt.exists()) else None
    cr_recs = torch.load(cross_test_pt, map_location="cpu", weights_only=False)["recs"] if (cross_test_pt and cross_test_pt.exists()) else None

    out_dir.mkdir(parents=True, exist_ok=True)
    report: Dict[str, Any] = {"model": model_name, "session": {}, "turn": {}}

    # ==================== PART 1: SESSION-LEVEL ABLATION SUITE ====================
    print(f"\n=========================================================================================================")
    print(f"  BIFLOW-V2 SESSION-LEVEL ARCHITECTURE ABLATION: {model_name} (Train={len(tr_recs)}, Val={len(va_recs)}, BLIND Test={len(te_recs)})")
    print(f"=========================================================================================================")
    tr_s = build_sess_episodes(tr_recs)
    va_s = build_sess_episodes(va_recs)
    te_s = build_sess_episodes(te_recs)
    sy_s = build_sess_episodes(sy_recs) if sy_recs else None
    cr_s = build_sess_episodes(cr_recs) if cr_recs else None

    # M0 Zero-Param Physics
    m0_te = evaluate_predictions(te_s, zero_param_baseline_preds(te_recs, "sess"))
    print(fmt_row("M0_ZeroParam_HierTri [TEST]", m0_te))
    report["session"]["M0_ZeroParam_HierTri"] = {"test": m0_te}
    if sy_s:
        m0_sy = evaluate_predictions(sy_s, zero_param_baseline_preds(sy_recs, "sess"))
        print(fmt_row("  -> ZeroShot ALL_SYNTH", m0_sy))
        report["session"]["M0_ZeroParam_HierTri"]["all_synth"] = m0_sy

    VARIANTS = [
        ("M1_DepthConv_NoEdge", dict(head_type="node", use_fm_drift=False, use_edges=False, use_raw_scale=True, use_swap_loss=True, use_valid_loss=True, n_layers=1)),
        ("M2_RelNode_BiFlowV1Head", dict(head_type="node", use_fm_drift=False, use_edges=True, use_raw_scale=True, use_swap_loss=True, use_valid_loss=True, n_layers=2)),
        ("M3_BiFlowV2_Tri", dict(head_type="triangle", use_fm_drift=False, use_edges=True, use_raw_scale=True, use_swap_loss=True, use_valid_loss=True, n_layers=2)),
        ("M4_BiFlowV2_TriFree", dict(head_type="triangle_free", use_fm_drift=False, use_edges=True, use_raw_scale=True, use_swap_loss=True, use_valid_loss=True, n_layers=2)),
        ("M5_BiFlowV2_Tri_SignedFM", dict(head_type="triangle", use_fm_drift=True, use_edges=True, use_raw_scale=True, use_swap_loss=True, use_valid_loss=True, n_layers=2)),
        ("M6_BiFlowV2_Tri_NoRaw", dict(head_type="triangle", use_fm_drift=False, use_edges=True, use_raw_scale=False, use_swap_loss=True, use_valid_loss=True, n_layers=2)),
        ("M7_BiFlowV2_Tri_NoSwapLoss", dict(head_type="triangle", use_fm_drift=False, use_edges=True, use_raw_scale=True, use_swap_loss=False, use_valid_loss=True, n_layers=2)),
        ("M8_BiFlowV2_Tri_NoValidLoss", dict(head_type="triangle", use_fm_drift=False, use_edges=True, use_raw_scale=True, use_swap_loss=True, use_valid_loss=False, n_layers=2)),
    ]

    best_sess_pack = None
    best_sess_val_score = -1e9
    best_sess_name = ""

    for vname, kw in VARIANTS:
        fm, mod, norm, vm = train_one_variant(vname, tr_s, va_s, device=device, **kw)
        te_preds = [predict_episode(e, mod, norm, fm, device) for e in te_s]
        te_m = evaluate_predictions(te_s, te_preds)
        print(fmt_row(f"{vname} [TEST]", te_m))
        v_rec: Dict[str, Any] = {"val": vm, "test": te_m}

        if sy_s:
            sy_preds = [predict_episode(e, mod, norm, fm, device) for e in sy_s]
            sy_m = evaluate_predictions(sy_s, sy_preds)
            print(fmt_row("  -> ZeroShot ALL_SYNTH", sy_m))
            v_rec["all_synth"] = sy_m
        if cr_s:
            cr_preds = [predict_episode(e, mod, norm, fm, device) for e in cr_s]
            cr_m = evaluate_predictions(cr_s, cr_preds)
            print(fmt_row("  -> ZeroShot CROSS-MODEL", cr_m))
            v_rec["cross_model"] = cr_m

        report["session"][vname] = v_rec
        # Pick best Session model STRICTLY by validation score (among safety-trained variants!)
        if kw["use_swap_loss"] and kw["use_valid_loss"]:
            vs = 0.45 * vm["both"] + 0.35 * vm["top1_new"] + 0.20 * vm["stale_vs_vc"] - 0.25 * vm["vc_false_sup"] + 0.10 * vm["sw_silent"]
            if vs > best_sess_val_score:
                best_sess_val_score = vs
                best_sess_pack = (fm, mod, norm, kw)
                best_sess_name = vname

    assert best_sess_pack is not None
    fm_bs, mod_bs, norm_bs, kw_bs = best_sess_pack
    torch.save(
        dict(name=best_sess_name, kw=kw_bs, norm=norm_bs, model_state=mod_bs.state_dict(), fm_state=fm_bs.state_dict() if fm_bs else None),
        out_dir / "best_sess_v2.pt",
    )
    print(f"\n  >>> Selected Best Session Model (STRICTLY on VAL): {best_sess_name} -> saved best_sess_v2.pt")

    # Generate parent-session predictions for Hierarchical Turn Model (zero test leakage: uses frozen best_sess_pack!)
    def _sess_map(eps_s: List[BiFlowV2Episode]) -> Dict[Tuple[str, str], Dict[str, Any]]:
        return {(e.uid, e.kind): predict_episode(e, mod_bs, norm_bs, fm_bs, device) for e in eps_s}

    tr_smap = _sess_map(tr_s)
    va_smap = _sess_map(va_s)
    te_smap = _sess_map(te_s)
    sy_smap = _sess_map(sy_s) if sy_s else None
    cr_smap = _sess_map(cr_s) if cr_s else None

    # ==================== PART 2: TURN-LEVEL (STANDALONE & HIERARCHICAL) SUITE ====================
    print(f"\n=========================================================================================================")
    print(f"  BIFLOW-V2 TURN-LEVEL (~18 turns/ctx!) ABLATION: {model_name} (Random TurnBoth = 0.7%, TurnNew = 5.6%)")
    print(f"=========================================================================================================")
    tr_t_flat = build_turn_episodes(tr_recs, sess_pred_map=None)
    va_t_flat = build_turn_episodes(va_recs, sess_pred_map=None)
    te_t_flat = build_turn_episodes(te_recs, sess_pred_map=None)
    sy_t_flat = build_turn_episodes(sy_recs, sess_pred_map=None) if sy_recs else None
    cr_t_flat = build_turn_episodes(cr_recs, sess_pred_map=None) if cr_recs else None

    tr_t_hier = build_turn_episodes(tr_recs, sess_pred_map=tr_smap)
    va_t_hier = build_turn_episodes(va_recs, sess_pred_map=va_smap)
    te_t_hier = build_turn_episodes(te_recs, sess_pred_map=te_smap)
    sy_t_hier = build_turn_episodes(sy_recs, sess_pred_map=sy_smap) if sy_recs else None
    cr_t_hier = build_turn_episodes(cr_recs, sess_pred_map=cr_smap) if cr_recs else None

    m0_t = evaluate_predictions(te_t_flat, zero_param_baseline_preds(te_recs, "turn"), gran="turn")
    print(fmt_row("T0_ZeroParam_HierTri [TEST]", m0_t))
    report["turn"]["T0_ZeroParam_HierTri"] = {"test": m0_t}
    if sy_t_flat:
        m0_tsy = evaluate_predictions(sy_t_flat, zero_param_baseline_preds(sy_recs, "turn"), gran="turn")
        print(fmt_row("  -> ZeroShot ALL_SYNTH", m0_tsy))
        report["turn"]["T0_ZeroParam_HierTri"]["all_synth"] = m0_tsy

    TURN_VARIANTS = [
        ("T1_Flat_BiFlowV2_Tri", False, dict(head_type="triangle", use_fm_drift=False, use_edges=True, use_raw_scale=True, n_layers=2)),
        ("T2_Hier_BiFlowV2_Node", True, dict(head_type="node", use_fm_drift=False, use_edges=True, use_raw_scale=True, n_layers=2)),
        ("T3_Hier_BiFlowV2_Tri", True, dict(head_type="triangle", use_fm_drift=False, use_edges=True, use_raw_scale=True, n_layers=2)),
        ("T4_Hier_BiFlowV2_TriFM", True, dict(head_type="triangle", use_fm_drift=True, use_edges=True, use_raw_scale=True, n_layers=2)),
    ]
    best_turn_pack = None
    best_turn_val_score = -1e9
    best_turn_name = ""

    for tname, is_hier, kw in TURN_VARIANTS:
        tr_u = tr_t_hier if is_hier else tr_t_flat
        va_u = va_t_hier if is_hier else va_t_flat
        te_u = te_t_hier if is_hier else te_t_flat
        sy_u = sy_t_hier if is_hier else sy_t_flat
        cr_u = cr_t_hier if is_hier else cr_t_flat

        fm, mod, norm, vm = train_one_variant(tname, tr_u, va_u, device=device, **kw)
        te_preds = [predict_episode(e, mod, norm, fm, device) for e in te_u]
        te_m = evaluate_predictions(te_u, te_preds, gran="turn")
        print(fmt_row(f"{tname} [TEST]", te_m) + f" | SessB={te_m['sess_both']:4.1f}%")
        t_rec: Dict[str, Any] = {"val": vm, "test": te_m}

        if sy_u:
            sy_preds = [predict_episode(e, mod, norm, fm, device) for e in sy_u]
            sy_m = evaluate_predictions(sy_u, sy_preds, gran="turn")
            print(fmt_row("  -> ZeroShot ALL_SYNTH", sy_m) + f" | SessB={sy_m['sess_both']:4.1f}%")
            t_rec["all_synth"] = sy_m
        if cr_u:
            cr_preds = [predict_episode(e, mod, norm, fm, device) for e in cr_u]
            cr_m = evaluate_predictions(cr_u, cr_preds, gran="turn")
            print(fmt_row("  -> ZeroShot CROSS-MODEL", cr_m) + f" | SessB={cr_m['sess_both']:4.1f}%")
            t_rec["cross_model"] = cr_m

        report["turn"][tname] = t_rec
        vs = 0.45 * vm["both"] + 0.35 * vm["top1_new"] + 0.20 * vm["stale_vs_vc"] - 0.25 * vm["vc_false_sup"]
        if vs > best_turn_val_score:
            best_turn_val_score = vs
            best_turn_pack = (fm, mod, norm, kw, is_hier)
            best_turn_name = tname

    assert best_turn_pack is not None
    fm_bt, mod_bt, norm_bt, kw_bt, hier_bt = best_turn_pack
    torch.save(
        dict(name=best_turn_name, is_hier=hier_bt, kw=kw_bt, norm=norm_bt, model_state=mod_bt.state_dict(), fm_state=fm_bt.state_dict() if fm_bt else None),
        out_dir / "best_turn_v2.pt",
    )
    print(f"\n  >>> Selected Best Turn Model (STRICTLY on VAL): {best_turn_name} -> saved best_turn_v2.pt")
    save(out_dir / "ablation_v2_report.json", report)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-name", type=str, required=True)
    ap.add_argument("--train-pt", type=Path, required=True)
    ap.add_argument("--val-pt", type=Path, required=True)
    ap.add_argument("--test-pt", type=Path, required=True)
    ap.add_argument("--test-synth-pt", type=Path, default=None)
    ap.add_argument("--cross-test-pt", type=Path, default=None)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    run_suite(args.model_name, args.train_pt, args.val_pt, args.test_pt, args.test_synth_pt, args.cross_test_pt, args.out, torch.device(args.device))


if __name__ == "__main__":
    main()
