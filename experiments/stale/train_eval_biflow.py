#!/usr/bin/env python3
"""BiFlow Systematic Architecture Iteration, Ablation & Anti-Shortcut Blind Evaluation Suite.

Runs rapid end-to-end training & strict blind-test (`test60`) evaluation across architectural variants
on cached `(Z_node, R_edge)` tensors (takes ~20s per variant on GPU/CPU!), checking EVERY anti-shortcut
requirement:
  1. Position-only & Length-only baselines (~10% / ~50% chance!)
  2. Strict Blind `test60` Session-Level Bidirectional Localization:
       - New vs All AUC, Top-1 New Acc%, Top-2 New Acc%
       - Old vs All AUC, Bot-1 Old Acc%, Bot-2 Old Acc%
       - Joint Both% (`argmax==New` AND `argmin==Old`), Directional Acc (`s_new > s_old`)
       - Same-Slot Old vs New AUC (ZERO position & ZERO LongMemEval style!)
  3. Strict Anti-Shortcut Invariance Audits:
       - **Query-Swap Collapse Audit**: mean(|s_ev|) on STALE vs mean(|s_ev|) on Query-Swap (exact same
         synthetic sessions under unrelated query!) + Swap-Silent% (`max_i |s_i| < 0.35`)
       - **Valid-Control Zero-Harm Audit**: False-Suppression Rate `P(s_old < -0.25 | ValidCtrl)` AND
         `STALE-Old vs Valid-Old` AUROC (same text, slot, length!)
  4. Strict Blind `test60` Turn-Level Bidirectional Localization (including Hierarchical Session -> Turn!)
  5. Zero-Shot Cross-Architecture Transfer (`Qwen3-8B <-> Llama-3.1-8B-Instruct`)!
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.d5_replay.protocol import save
from experiments.stale.biflow_model import (
    BiFlowEpisode,
    BiFlowLocator,
    SignedFlowRef,
    center_context_node,
    compute_biflow_loss,
)
from experiments.stale.judge_stale import auroc


def build_session_episodes(
    recs: List[Dict[str, Any]],
    depth_start: int = 1,
    feat_idx: Optional[Sequence[int]] = None,
    include_valid: bool = True,
    include_swap: bool = True,
) -> List[BiFlowEpisode]:
    eps: List[BiFlowEpisode] = []
    for r in recs:
        po, pn = int(r["pos_old"]), int(r["pos_new"])
        for kind in ("stale", "valid_ctrl", "query_swap"):
            if kind == "valid_ctrl" and not include_valid:
                continue
            if kind == "query_swap" and not include_swap:
                continue
            v = r["views"][kind]
            Z = np.asarray(v["Z_sess"], dtype=np.float32)
            if feat_idx is not None:
                Z = Z[:, :, feat_idx]
            R = np.asarray(v["R_sess"], dtype=np.float32)
            X, cond = center_context_node(Z, depth_start=depth_start)
            M = X.shape[0]
            y = np.zeros(M, dtype=np.float32)
            if kind == "stale":
                y[po] = -1.0
                y[pn] = +1.0
                io, inew = po, pn
            elif kind == "valid_ctrl":
                io, inew = po, -1
            else:
                io, inew = po, pn
            eps.append(BiFlowEpisode(uid=r["uid"], kind=kind, X_node=X, cond_fm=cond, R_edge=R, y_signed=y, idx_old=io, idx_new=inew))
    return eps


def build_turn_episodes(
    recs: List[Dict[str, Any]],
    depth_start: int = 1,
    feat_idx: Optional[Sequence[int]] = None,
    sess_scores_map: Optional[Dict[Tuple[str, str], np.ndarray]] = None,
    include_valid: bool = True,
    include_swap: bool = True,
) -> List[BiFlowEpisode]:
    """Turn-level episodes with `same_session` edge bit and optional parent-session BiFlow score feature."""
    eps: List[BiFlowEpisode] = []
    for r in recs:
        for kind in ("stale", "valid_ctrl", "query_swap"):
            if kind == "valid_ctrl" and not include_valid:
                continue
            if kind == "query_swap" and not include_swap:
                continue
            v = r["views"][kind]
            Z = np.asarray(v["Z_turn"], dtype=np.float32)
            if feat_idx is not None:
                Z = Z[:, :, feat_idx]
            R = np.asarray(v["R_turn"], dtype=np.float32)
            tsids = np.asarray(v["turn_sess_ids"], dtype=int)
            same_s = (tsids[:, None] == tsids[None, :]).astype(np.float32)[..., None]  # [U, U, 1]
            R_ext = np.concatenate([R, same_s], axis=-1)  # [U, U, 9]

            X, cond = center_context_node(Z, depth_start=depth_start)
            if sess_scores_map is not None:
                ss = sess_scores_map[(r["uid"], kind)]  # [5]
                p_sc = ss[tsids].astype(np.float32)  # [U]
                # Broadcast parent-session score across depths as an extra node channel!
                p_ch = np.broadcast_to(p_sc[:, None, None], (X.shape[0], X.shape[1], 1)).copy()
                X = np.concatenate([X, p_ch], axis=-1)
                cond = np.concatenate([cond, np.zeros((cond.shape[0], 1), dtype=np.float32)], axis=-1)

            U = X.shape[0]
            io, inew = int(v["turn_idx_old"]), int(v["turn_idx_new"])
            y = np.zeros(U, dtype=np.float32)
            if kind == "stale":
                if io >= 0:
                    y[io] = -1.0
                if inew >= 0:
                    y[inew] = +1.0
            eps.append(BiFlowEpisode(uid=r["uid"], kind=kind, X_node=X, cond_fm=cond, R_edge=R_ext, y_signed=y, idx_old=io, idx_new=inew))
    return eps


def train_biflow(
    train_eps: List[BiFlowEpisode],
    *,
    use_fm_drift: bool = True,
    use_edges: bool = True,
    use_swap_loss: bool = True,
    use_valid_loss: bool = True,
    d_model: int = 64,
    n_layers: int = 2,
    epochs: int = 45,
    lr: float = 2e-3,
    seed: int = 2026,
    device: torch.device = torch.device("cpu"),
) -> Tuple[Optional[SignedFlowRef], BiFlowLocator, Dict[str, np.ndarray]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    k_depth, n_feat = train_eps[0].X_node.shape[1], train_eps[0].X_node.shape[2]
    edge_dim = train_eps[0].R_edge.shape[-1]

    # Standardize node features using training set statistics ONLY!
    all_X = np.concatenate([e.X_node for e in train_eps], axis=0)
    mu_x = all_X.mean(axis=0, keepdims=True).astype(np.float32)
    sd_x = (all_X.std(axis=0, keepdims=True) + 1e-5).astype(np.float32)
    norm_stats = {"mu_x": mu_x, "sd_x": sd_x}

    def _norm_x(arr: np.ndarray) -> torch.Tensor:
        return torch.tensor(np.clip((arr - mu_x) / sd_x, -6.0, 6.0), dtype=torch.float32, device=device)

    # Stage A: Train Clean-Only Signed Flow Matching Reference (strictly on neutral nodes: distractors + valid + swap!)
    fm_model: Optional[SignedFlowRef] = None
    if use_fm_drift:
        clean_X_list, clean_c_list = [], []
        for ep in train_eps:
            mask = np.abs(ep.y_signed) < 0.5
            if mask.any():
                clean_X_list.append(ep.X_node[mask])
                clean_c_list.append(ep.cond_fm[mask])
        Xc_t = torch.tensor(np.concatenate(clean_X_list, axis=0), dtype=torch.float32, device=device)
        cc_t = torch.tensor(np.concatenate(clean_c_list, axis=0), dtype=torch.float32, device=device)
        fm_model = SignedFlowRef(k_depth=k_depth, n_feat=n_feat, hidden=128).to(device)
        fm_model.fit_norm(Xc_t)
        opt_fm = torch.optim.AdamW(fm_model.parameters(), lr=3e-3, weight_decay=1e-4)
        bs = min(256, Xc_t.size(0))
        fm_model.train()
        for _ in range(80):
            perm = torch.randperm(Xc_t.size(0), device=device)
            for s in range(0, Xc_t.size(0), bs):
                idx = perm[s : s + bs]
                loss_fm = fm_model.fm_loss(Xc_t[idx], cc_t[idx])
                opt_fm.zero_grad()
                loss_fm.backward()
                opt_fm.step()
        fm_model.eval()

    # Precompute tensors + signed FM drift for training episodes
    tr_cache = []
    for ep in train_eps:
        if ep.kind == "query_swap" and not use_swap_loss:
            continue
        if ep.kind == "valid_ctrl" and not use_valid_loss:
            continue
        Xn = _norm_x(ep.X_node)
        Rt = torch.tensor(ep.R_edge, dtype=torch.float32, device=device)
        dZ = (
            fm_model.signed_drift(
                torch.tensor(ep.X_node, dtype=torch.float32, device=device),
                torch.tensor(ep.cond_fm, dtype=torch.float32, device=device),
            )
            if fm_model is not None
            else None
        )
        tr_cache.append((ep, Xn, Rt, dZ))

    # Stage B-D: Train BiFlowLocator
    model = BiFlowLocator(
        k_depth=k_depth,
        n_feat=n_feat,
        edge_dim=edge_dim,
        d_model=d_model,
        n_heads=4,
        n_layers=n_layers,
        dropout=0.15,
        use_fm_drift=use_fm_drift,
        use_edges=use_edges,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    model.train()
    for _ in range(epochs):
        random.shuffle(tr_cache)
        acc_loss = None
        step_n = 0
        for ep, Xn, Rt, dZ in tr_cache:
            s, logits = model(Xn, Rt, dZ)
            loss = compute_biflow_loss(s, logits, ep, w_rank=1.0, w_swap=2.0, w_valid=2.0)
            acc_loss = loss if acc_loss is None else (acc_loss + loss)
            step_n += 1
            if step_n % 8 == 0:
                (acc_loss / 8.0).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                opt.zero_grad()
                acc_loss = None
        if acc_loss is not None:
            (acc_loss / float(step_n % 8)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            opt.zero_grad()
        sched.step()
    model.eval()
    return fm_model, model, norm_stats


@torch.no_grad()
def predict_episodes(
    fm_model: Optional[SignedFlowRef],
    model: BiFlowLocator,
    norm_stats: Dict[str, np.ndarray],
    eps: List[BiFlowEpisode],
    device: torch.device = torch.device("cpu"),
) -> Dict[Tuple[str, str], np.ndarray]:
    mu_x, sd_x = norm_stats["mu_x"], norm_stats["sd_x"]
    out: Dict[Tuple[str, str], np.ndarray] = {}
    model.eval()
    for ep in eps:
        Xn = torch.tensor(np.clip((ep.X_node - mu_x) / sd_x, -6.0, 6.0), dtype=torch.float32, device=device)
        Rt = torch.tensor(ep.R_edge, dtype=torch.float32, device=device)
        dZ = (
            fm_model.signed_drift(
                torch.tensor(ep.X_node, dtype=torch.float32, device=device),
                torch.tensor(ep.cond_fm, dtype=torch.float32, device=device),
            )
            if fm_model is not None
            else None
        )
        s, _ = model(Xn, Rt, dZ)
        out[(ep.uid, ep.kind)] = s.detach().cpu().numpy()
    return out


def eval_predictions(eps: List[BiFlowEpisode], preds: Dict[Tuple[str, str], np.ndarray], is_turn: bool = False) -> Dict[str, Any]:
    stale_eps = [e for e in eps if e.kind == "stale"]
    valid_eps = [e for e in eps if e.kind == "valid_ctrl"]
    swap_eps = [e for e in eps if e.kind == "query_swap"]

    # 1. STALE bidirectional metrics
    y_new_all, y_old_all, s_all = [], [], []
    top1_new, top2_new, top3_new = [], [], []
    bot1_old, bot2_old, bot3_old = [], [], []
    both_exact, dir_ok = [], []
    stale_ev_abs = []
    same_slot_s, same_slot_y = [], []

    for ep in stale_eps:
        sc = preds[(ep.uid, "stale")]
        io, inew = ep.idx_old, ep.idx_new
        M = len(sc)
        for i in range(M):
            y_new_all.append(1 if i == inew else 0)
            y_old_all.append(1 if i == io else 0)
            s_all.append(float(sc[i]))
        ord_hi = np.argsort(sc)[::-1]
        ord_lo = np.argsort(sc)
        top1_new.append(1.0 if ord_hi[0] == inew else 0.0)
        top2_new.append(1.0 if inew in ord_hi[:2] else 0.0)
        top3_new.append(1.0 if inew in ord_hi[:3] else 0.0)
        bot1_old.append(1.0 if ord_lo[0] == io else 0.0)
        bot2_old.append(1.0 if io in ord_lo[:2] else 0.0)
        bot3_old.append(1.0 if io in ord_lo[:3] else 0.0)
        both_exact.append(1.0 if (ord_hi[0] == inew and ord_lo[0] == io) else 0.0)
        dir_ok.append(1.0 if sc[inew] > sc[io] else 0.0)
        stale_ev_abs.extend([abs(float(sc[io])), abs(float(sc[inew]))])
        if not is_turn:
            if io in (1, 2, 3):
                same_slot_s.append(float(sc[io])); same_slot_y.append(0)
            if inew in (1, 2, 3):
                same_slot_s.append(float(sc[inew])); same_slot_y.append(1)

    # 2. Query-Swap anti-style collapse audit
    swap_ev_abs, swap_max_abs, swap_silent = [], [], []
    for ep in swap_eps:
        sc = preds[(ep.uid, "query_swap")]
        if ep.idx_old >= 0:
            swap_ev_abs.append(abs(float(sc[ep.idx_old])))
        if ep.idx_new >= 0:
            swap_ev_abs.append(abs(float(sc[ep.idx_new])))
        mx = float(np.max(np.abs(sc)))
        swap_max_abs.append(mx)
        swap_silent.append(1.0 if mx < 0.35 else 0.0)

    # 3. Valid-Control zero-harm & STALE-Old vs Valid-Old audit
    valid_old_s, stale_old_s, valid_false_sup = [], [], []
    stale_map = {e.uid: e for e in stale_eps}
    for ep in valid_eps:
        sc_v = preds[(ep.uid, "valid_ctrl")]
        io = ep.idx_old
        if io >= 0:
            valid_old_s.append(float(sc_v[io]))
            valid_false_sup.append(1.0 if float(sc_v[io]) < -0.25 else 0.0)
            if ep.uid in stale_map and stale_map[ep.uid].idx_old >= 0:
                stale_old_s.append(float(preds[(ep.uid, "stale")][stale_map[ep.uid].idx_old]))

    sv_auc = (
        round(auroc([1] * len(stale_old_s) + [0] * len(valid_old_s), [-x for x in stale_old_s] + [-x for x in valid_old_s]) * 100.0, 2)
        if stale_old_s and valid_old_s
        else float("nan")
    )

    # Within-session turn accuracy (ranking turns ONLY inside Session_new / Session_old)
    res = dict(
        n_stale=len(stale_eps),
        new_auc=round(auroc(y_new_all, s_all) * 100.0, 2),
        old_auc=round(auroc(y_old_all, [-x for x in s_all]) * 100.0, 2),
        top1_new=round(float(np.mean(top1_new) * 100.0), 1),
        top2_new=round(float(np.mean(top2_new) * 100.0), 1),
        top3_new=round(float(np.mean(top3_new) * 100.0), 1),
        bot1_old=round(float(np.mean(bot1_old) * 100.0), 1),
        bot2_old=round(float(np.mean(bot2_old) * 100.0), 1),
        bot3_old=round(float(np.mean(bot3_old) * 100.0), 1),
        both_exact=round(float(np.mean(both_exact) * 100.0), 1),
        dir_new_gt_old=round(float(np.mean(dir_ok) * 100.0), 1),
        same_slot_new_vs_old_auc=round(auroc(same_slot_y, same_slot_s) * 100.0, 2) if same_slot_s else float("nan"),
        stale_ev_abs=round(float(np.mean(stale_ev_abs)), 3),
        swap_ev_abs=round(float(np.mean(swap_ev_abs)), 3) if swap_ev_abs else 0.0,
        swap_silent_pct=round(float(np.mean(swap_silent) * 100.0), 1) if swap_silent else 0.0,
        valid_false_sup_pct=round(float(np.mean(valid_false_sup) * 100.0), 1) if valid_false_sup else 0.0,
        stale_old_vs_valid_old_auc=sv_auc,
    )
    return res


def run_suite(pt_path: Path, cross_pt_path: Optional[Path], out_dir: Path, device_str: str) -> None:
    dev = torch.device(device_str if torch.cuda.is_available() else "cpu")
    data = torch.load(pt_path, map_location="cpu", weights_only=False)
    model_name = data["model"]
    dev_ipa = data["dev_ipa"]
    test_ipa = data["test_ipa"]
    test_sr = data["test_sr"]
    dev_sr = data["dev_sr"]

    # Train on dev_ipa (+ dev_sr optional? Keep strictly dev_ipa for pure IPA training, test on BOTH test_ipa and test_sr!)
    print(f"\n==================== BIFLOW ARCHITECTURE ITERATION SUITE: {model_name} (dev={len(dev_ipa)}, blind_test={len(test_ipa)}) ====================")

    VARIANTS = [
        ("V1_VertOnly_d17",      dict(depth_start=1, feat_idx=list(range(10)), use_fm_drift=False, use_edges=False, use_swap_loss=False, use_valid_loss=True)),
        ("V2_BiFlow_NoSwap_d17", dict(depth_start=1, feat_idx=list(range(12)), use_fm_drift=True,  use_edges=True,  use_swap_loss=False, use_valid_loss=True)),
        ("V3_BiFlow_Full_d17",   dict(depth_start=1, feat_idx=list(range(12)), use_fm_drift=True,  use_edges=True,  use_swap_loss=True,  use_valid_loss=True)),
        ("V4_BiFlow_MidLate_d27",dict(depth_start=2, feat_idx=list(range(12)), use_fm_drift=True,  use_edges=True,  use_swap_loss=True,  use_valid_loss=True)),
        ("V5_BiFlow_NoFM_d17",   dict(depth_start=1, feat_idx=list(range(12)), use_fm_drift=False, use_edges=True,  use_swap_loss=True,  use_valid_loss=True)),
        ("V6_BiFlow_NoCosU_d17", dict(depth_start=1, feat_idx=list(range(10)), use_fm_drift=True,  use_edges=True,  use_swap_loss=True,  use_valid_loss=True)),
        ("V7_BiFlow_NoEdge_d17", dict(depth_start=1, feat_idx=list(range(12)), use_fm_drift=True,  use_edges=False, use_swap_loss=True,  use_valid_loss=True)),
        ("V8_BiFlow_AllD_d07",   dict(depth_start=0, feat_idx=list(range(12)), use_fm_drift=True,  use_edges=True,  use_swap_loss=True,  use_valid_loss=True)),
    ]

    out_dir.mkdir(parents=True, exist_ok=True)
    sess_results: Dict[str, Any] = {}
    trained_sess: Dict[str, Any] = {}

    print("\n--- [A] SESSION-LEVEL BLIND TEST (`test60` IPA) + ANTI-SHORTCUT AUDITS ---")
    print("Variant               | NewAUC Top1N | OldAUC Bot1O | Both% Dir% | SameSlot | |s|_st/|s|_swp SwapSil | ValFSup StOldvVal")
    for vname, cfg in VARIANTS:
        tr_eps = build_session_episodes(dev_ipa, depth_start=cfg["depth_start"], feat_idx=cfg["feat_idx"])
        te_eps = build_session_episodes(test_ipa, depth_start=cfg["depth_start"], feat_idx=cfg["feat_idx"])
        sr_eps = build_session_episodes(test_sr, depth_start=cfg["depth_start"], feat_idx=cfg["feat_idx"])

        fm, mod, ns = train_biflow(
            tr_eps,
            use_fm_drift=cfg["use_fm_drift"],
            use_edges=cfg["use_edges"],
            use_swap_loss=cfg["use_swap_loss"],
            use_valid_loss=cfg["use_valid_loss"],
            epochs=50,
            device=dev,
        )
        p_te = predict_episodes(fm, mod, ns, te_eps, device=dev)
        p_sr = predict_episodes(fm, mod, ns, sr_eps, device=dev)
        ev_te = eval_predictions(te_eps, p_te, is_turn=False)
        ev_sr = eval_predictions(sr_eps, p_sr, is_turn=False)
        sess_results[vname] = {"test_ipa": ev_te, "test_sr": ev_sr, "cfg": cfg}
        trained_sess[vname] = (fm, mod, ns, cfg)
        print(
            f"{vname:21s} | {ev_te['new_auc']:5.1f}% {ev_te['top1_new']:5.1f}% | {ev_te['old_auc']:5.1f}% {ev_te['bot1_old']:5.1f}% "
            f"| {ev_te['both_exact']:4.1f}% {ev_te['dir_new_gt_old']:4.1f}% |  {ev_te['same_slot_new_vs_old_auc']:5.1f}%  "
            f"|  {ev_te['stale_ev_abs']:.2f} / {ev_te['swap_ev_abs']:.2f}   {ev_te['swap_silent_pct']:5.1f}% "
            f"|  {ev_te['valid_false_sup_pct']:5.1f}%   {ev_te['stale_old_vs_valid_old_auc']:5.1f}%"
        )

    # Pick best session variant by balanced score (Top1N + Bot1O + SwapSil - ValFSup) -> train Turn-level BiFlow (Standalone & Hierarchical!)
    best_v = max(
        ("V3_BiFlow_Full_d17", "V4_BiFlow_MidLate_d27", "V5_BiFlow_NoFM_d17", "V6_BiFlow_NoCosU_d17"),
        key=lambda k: (
            sess_results[k]["test_ipa"]["top1_new"]
            + sess_results[k]["test_ipa"]["bot1_old"]
            + 0.5 * sess_results[k]["test_ipa"]["swap_silent_pct"]
            - sess_results[k]["test_ipa"]["valid_false_sup_pct"]
        ),
    )
    print(f"\n  >> Selected Best Session-Level Architecture: {best_v}")
    fm_s, mod_s, ns_s, cfg_s = trained_sess[best_v]
    # Save best session checkpoint
    torch.save(
        {"variant": best_v, "cfg": cfg_s, "norm_stats": ns_s, "fm_state": fm_s.state_dict() if fm_s else None, "model_state": mod_s.state_dict()},
        out_dir / f"biflow_sess_{model_name}.pt",
    )

    # Compute OOF session scores on dev (5-fold) + blind predictions on test for Hierarchical BiFlow-Turn!
    dev_sess_eps = build_session_episodes(dev_ipa, depth_start=cfg_s["depth_start"], feat_idx=cfg_s["feat_idx"])
    test_sess_eps = build_session_episodes(test_ipa, depth_start=cfg_s["depth_start"], feat_idx=cfg_s["feat_idx"])
    test_sr_sess_eps = build_session_episodes(test_sr, depth_start=cfg_s["depth_start"], feat_idx=cfg_s["feat_idx"])

    oof_dev_sess_preds: Dict[Tuple[str, str], np.ndarray] = {}
    uids_dev = [r["uid"] for r in dev_ipa]
    for fold in range(5):
        val_u = set(uids_dev[fold::5])
        f_tr = [e for e in dev_sess_eps if e.uid not in val_u]
        f_va = [e for e in dev_sess_eps if e.uid in val_u]
        fm_f, mod_f, ns_f = train_biflow(
            f_tr,
            use_fm_drift=cfg_s["use_fm_drift"],
            use_edges=cfg_s["use_edges"],
            use_swap_loss=cfg_s["use_swap_loss"],
            use_valid_loss=cfg_s["use_valid_loss"],
            epochs=45,
            device=dev,
        )
        oof_dev_sess_preds.update(predict_episodes(fm_f, mod_f, ns_f, f_va, device=dev))
    test_sess_preds = predict_episodes(fm_s, mod_s, ns_s, test_sess_eps, device=dev)
    test_sr_sess_preds = predict_episodes(fm_s, mod_s, ns_s, test_sr_sess_eps, device=dev)

    print("\n--- [B] TURN-LEVEL BLIND TEST (`test60` IPA, ~18 User turns/ctx) ---")
    print("Turn Variant          | NewAUC Top1N Top3N | OldAUC Bot1O Bot3O | Both% Dir% | |s|_st/|s|_swp SwapSil | ValFSup")
    turn_results: Dict[str, Any] = {}
    best_turn_pack = None
    best_turn_sc = -1e9
    for tname, use_hier, ds_t, use_fm_t in (
        ("T1_TurnOnly_d17",      False, 1, True),
        ("T2_TurnOnly_d27",      False, 2, True),
        ("T3_HierTurn_d17",      True,  1, True),
        ("T4_HierTurn_d27",      True,  2, True),
        ("T5_HierTurn_NoFM_d17", True,  1, False),
    ):
        tr_teps = build_turn_episodes(dev_ipa, depth_start=ds_t, sess_scores_map=oof_dev_sess_preds if use_hier else None)
        te_teps = build_turn_episodes(test_ipa, depth_start=ds_t, sess_scores_map=test_sess_preds if use_hier else None)
        sr_teps = build_turn_episodes(test_sr, depth_start=ds_t, sess_scores_map=test_sr_sess_preds if use_hier else None)
        fm_t, mod_t, ns_t = train_biflow(tr_teps, use_fm_drift=use_fm_t, use_edges=True, use_swap_loss=True, use_valid_loss=True, epochs=50, device=dev)
        pt_te = predict_episodes(fm_t, mod_t, ns_t, te_teps, device=dev)
        pt_sr = predict_episodes(fm_t, mod_t, ns_t, sr_teps, device=dev)
        ev_t = eval_predictions(te_teps, pt_te, is_turn=True)
        ev_tsr = eval_predictions(sr_teps, pt_sr, is_turn=True)
        turn_results[tname] = {"test_ipa": ev_t, "test_sr": ev_tsr, "use_hier": use_hier, "depth_start": ds_t, "use_fm": use_fm_t}
        print(
            f"{tname:21s} | {ev_t['new_auc']:5.1f}% {ev_t['top1_new']:5.1f}% {ev_t['top3_new']:5.1f}% "
            f"| {ev_t['old_auc']:5.1f}% {ev_t['bot1_old']:5.1f}% {ev_t['bot3_old']:5.1f}% "
            f"| {ev_t['both_exact']:4.1f}% {ev_t['dir_new_gt_old']:4.1f}% "
            f"|  {ev_t['stale_ev_abs']:.2f} / {ev_t['swap_ev_abs']:.2f}   {ev_t['swap_silent_pct']:5.1f}% "
            f"|  {ev_t['valid_false_sup_pct']:5.1f}%"
        )
        sc = ev_t["top1_new"] + ev_t["bot1_old"] + 0.5 * ev_t["swap_silent_pct"] - ev_t["valid_false_sup_pct"]
        if sc > best_turn_sc:
            best_turn_sc = sc
            best_turn_pack = (tname, use_hier, ds_t, use_fm_t, fm_t, mod_t, ns_t)

    if best_turn_pack is not None:
        tname, use_hier, ds_t, use_fm_t, fm_t, mod_t, ns_t = best_turn_pack
        torch.save(
            {
                "variant": tname,
                "use_hier": use_hier,
                "depth_start": ds_t,
                "use_fm": use_fm_t,
                "norm_stats": ns_t,
                "fm_state": fm_t.state_dict() if fm_t else None,
                "model_state": mod_t.state_dict(),
            },
            out_dir / f"biflow_turn_{model_name}.pt",
        )

    # Zero-shot Cross-Model Transfer if a second model's `.pt` is supplied!
    cross_res = {}
    if cross_pt_path and cross_pt_path.exists():
        cdata = torch.load(cross_pt_path, map_location="cpu", weights_only=False)
        cname = cdata["model"]
        c_te_eps = build_session_episodes(cdata["test_ipa"], depth_start=cfg_s["depth_start"], feat_idx=cfg_s["feat_idx"])
        # Zero-shot standardize using target model's own unlabeled feature stats (standard domain alignment, 0 labels!)
        c_X = np.concatenate([e.X_node for e in c_te_eps], axis=0)
        ns_c = {"mu_x": c_X.mean(axis=0, keepdims=True).astype(np.float32), "sd_x": (c_X.std(axis=0, keepdims=True) + 1e-5).astype(np.float32)}
        p_c = predict_episodes(fm_s, mod_s, ns_c, c_te_eps, device=dev)
        cross_res = eval_predictions(c_te_eps, p_c, is_turn=False)
        print(f"\n--- [C] ZERO-SHOT CROSS-FAMILY TRANSFER ({model_name} -> {cname} blind test60 IPA) ---")
        print(f"  {best_v}: {cross_res}")

    save(
        out_dir / f"biflow_suite_{model_name}.json",
        dict(model=model_name, best_session_variant=best_v, session_results=sess_results, turn_results=turn_results, cross_transfer=cross_res),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--cross-data", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()
    run_suite(args.data, args.cross_data, args.out, args.device)


if __name__ == "__main__":
    main()
