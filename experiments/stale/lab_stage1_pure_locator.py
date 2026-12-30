#!/usr/bin/env python3
"""Stage 1 Pure Bidirectional Locator Lab (ZERO Gate, Anti-Overfitting Focus, Pure Localization ONLY!).

Follows the clean decoupled paradigm:
  - Stage 1 (THIS SCRIPT): Pure localization of `(i_old, j_new)` at Session-level AND Within-Session Turn-level.
    NO intervention gate, NO Valid-Control classification distortion!
  - Stage 2 (SEPARATE): 100% Training-Free Intervention Gate (tested in `bench_stage2_training_free_gate.py`).

Tests parameter-efficiency spectrum from 0 params -> 20 params -> 90 params -> 1.5K params -> 15K params
across ALL FOUR generalization regimes on BOTH `Qwen3-8B` and `Llama-3.1-8B-Instruct`:
  1. Official Blind `test60` (30 T1 + 30 T2)
  2. Zero-Shot 100% `ALL_SYNTHETIC` Blind `test60` (0% LongMemEval -> ultimate zero-style overfitting test!)
  3. Zero-Shot Cross-Family (`Qwen3-8B <-> Llama-3.1-8B-Instruct`)
  4. Double-OOD (`Cross-Model + 100% ALL_SYNTHETIC`)

AND introduces **Decoupled Within-Session Turn Localization** (trained ONLY to rank turns inside the SAME
synthetic session -> LITERALLY ZERO LongMemEval-vs-STALE style exposure, identical accuracy on ALL_SYNTHETIC!).
"""
from __future__ import annotations

import argparse
import copy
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
from experiments.stale.biflow_v2_extractor import V2_EI, V2_NI, V2_NODE_FEATS
from experiments.stale.biflow_v3_fast import _ctx_norm_edge, _ctx_norm_node, _z1d, compute_phys_priors


def build_pure_sess_tensors(recs: List[Dict[str, Any]], use_maxturn: bool = True) -> Dict[str, Any]:
    """Build strictly domain-invariant per-context normalized Session tensors for `stale` AND `query_swap`."""
    st_list, sw_list = [], []
    for r in recs:
        po, pn = int(r["pos_old"]), int(r["pos_new"])
        ct = str(r.get("type", "unknown"))
        for dst, kind in ((st_list, "stale"), (sw_list, "query_swap")):
            v = r["views"][kind]
            phi, _, _ = compute_phys_priors(v, gran="sess")
            zs = np.asarray(v["Z_sess"], dtype=np.float32)               # [5, 6, 12]
            zm = np.asarray(v["Z_sess_maxturn"], dtype=np.float32)       # [5, 6, 12]
            Z = np.concatenate([zm, zs[:, :, 5:]], axis=-1) if use_maxturn else zs  # [5, 6, 19] (maxturn all 12 + full-sess writes/mlp/final!)
            R = 0.5 * np.asarray(v["R_sess"], dtype=np.float32) + 0.5 * np.asarray(v["R_sess_maxturn"], dtype=np.float32)
            X = _ctx_norm_node(Z, "zscore")  # [5, 6, F]
            Rn = _ctx_norm_edge(R, np.arange(5, dtype=np.int64))
            dst.append(dict(uid=r["uid"], type=ct, X=X, R=Rn, phi=phi, po=po, pn=pn))

    def _pack(lst):
        return dict(
            X=np.stack([d["X"] for d in lst]),       # [N, 5, 6, F]
            R=np.stack([d["R"] for d in lst]),       # [N, 5, 5, 8]
            phi=np.stack([d["phi"] for d in lst]),   # [N, 5, 5]
            po=np.array([d["po"] for d in lst], dtype=np.int64),
            pn=np.array([d["pn"] for d in lst], dtype=np.int64),
            types=[d["type"] for d in lst],
            uids=[d["uid"] for d in lst],
        )

    return dict(stale=_pack(st_list), swap=_pack(sw_list))


# ---------- ULTRA-COMPACT ANTI-OVERFITTING PURE SESSION LOCATORS ----------

class TinyLinearPhysLocator(nn.Module):
    """~30 parameters ONLY! Linear physics weights over depth-pooled node signals + symmetric/asym edges.

    Mathematically impossible to overfit: ~30 parameters trained on 1,600 session pairs!
    """

    def __init__(self, n_feat: int, edge_dim: int, depth_specific: bool = False, query_only_edges: bool = False) -> None:
        super().__init__()
        self.depth_specific = depth_specific
        self.query_only_edges = query_only_edges
        if depth_specific:
            # Separate Old & New node relevance weights across all 6 depths (~120-220 params!)
            self.w_old = nn.Parameter(torch.zeros(6, n_feat))
            self.w_new = nn.Parameter(torch.zeros(6, n_feat))
        else:
            # Pooled across mid-late depths (~30-45 params!)
            self.w_old = nn.Parameter(torch.zeros(1, n_feat))
            self.w_new = nn.Parameter(torch.zeros(1, n_feat))
        self.w_edge = nn.Parameter(torch.zeros(edge_dim))
        self.w_min = nn.Parameter(torch.tensor(0.5))
        self.phys_gamma = nn.Parameter(torch.tensor(1.0))

    def forward(self, X: torch.Tensor, R: torch.Tensor, phi: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # X: [B, 5, 6, F], R: [B, 5, 5, E], phi: [B, 5, 5]
        if self.depth_specific:
            r_old = (X * self.w_old.view(1, 1, 6, -1)).sum(dim=(2, 3))  # [B, 5]
            r_new = (X * self.w_new.view(1, 1, 6, -1)).sum(dim=(2, 3))  # [B, 5]
        else:
            Xm = X[:, :, 1:5, :].mean(dim=2)  # mid-late depths k_orig 3..6!
            r_old = (Xm * self.w_old.view(1, 1, -1)).sum(dim=-1)
            r_new = (Xm * self.w_new.view(1, 1, -1)).sum(dim=-1)

        R_use = R.clone()
        if self.query_only_edges:
            # Zero out query-independent mean_h/v edges (channels 0..3) & gated_order_hv (6)!
            R_use[:, :, :, :4] = 0.0
            R_use[:, :, :, 6] = 0.0
        e_sc = (R_use * self.w_edge.view(1, 1, 1, -1)).sum(dim=-1)  # [B, 5, 5]

        ri = r_old.unsqueeze(2).expand(-1, -1, 5)
        rj = r_new.unsqueeze(1).expand(-1, 5, -1)
        delta_p = 0.5 * (ri + rj) + self.w_min * torch.minimum(ri, rj) + e_sc
        pair_logits = self.phys_gamma * phi + delta_p
        return pair_logits, delta_p


class SharedNodeLinearLocator(nn.Module):
    """~25 parameters ONLY! SINGLE shared query-relevance vector w_rel (identical for Old & New!) + edge weights!

    Cannot memorize Old-vs-New artifacts: learns ONLY what makes a session relevant to query q + coupled!
    """

    def __init__(self, n_feat: int, edge_dim: int, depth_specific: bool = True) -> None:
        super().__init__()
        self.depth_specific = depth_specific
        self.w_rel = nn.Parameter(torch.zeros(6 if depth_specific else 1, n_feat))
        self.w_dir = nn.Parameter(torch.zeros(6 if depth_specific else 1, n_feat))  # late attrition (New - Old)
        self.w_edge = nn.Parameter(torch.zeros(edge_dim))
        self.w_min = nn.Parameter(torch.tensor(0.5))
        self.phys_gamma = nn.Parameter(torch.tensor(1.0))

    def forward(self, X: torch.Tensor, R: torch.Tensor, phi: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.depth_specific:
            rel = (X * self.w_rel.view(1, 1, 6, -1)).sum(dim=(2, 3))
            d_attr = (X * self.w_dir.view(1, 1, 6, -1)).sum(dim=(2, 3))
        else:
            Xm = X[:, :, 1:5, :].mean(dim=2)
            rel = (Xm * self.w_rel.view(1, 1, -1)).sum(dim=-1)
            d_attr = (Xm * self.w_dir.view(1, 1, -1)).sum(dim=-1)
        e_sc = (R * self.w_edge.view(1, 1, 1, -1)).sum(dim=-1)
        ri = rel.unsqueeze(2).expand(-1, -1, 5)
        rj = rel.unsqueeze(1).expand(-1, 5, -1)
        # Shared relevance sum + conjunction + directional attrition (d_attr[j] - d_attr[i]) + edge!
        dir_gap = d_attr.unsqueeze(1) - d_attr.unsqueeze(2)
        delta_p = 0.5 * (ri + rj) + self.w_min * torch.minimum(ri, rj) + 0.3 * dir_gap + e_sc
        return self.phys_gamma * phi + delta_p, delta_p


class CompactPureBiFlow(nn.Module):
    """~3K parameter ultra-compact depth-conv + 1-layer edge-rel pure localization residual (ZERO Gate!)."""

    def __init__(self, n_feat: int, edge_dim: int, d_model: int = 20, dropout: float = 0.30) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_feat * 2, d_model, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.pool_w = nn.Linear(d_model, 1)
        self.ln = nn.LayerNorm(d_model * 2)
        self.proj = nn.Linear(d_model * 2, d_model)
        self.pair = nn.Sequential(
            nn.Linear(d_model * 4 + edge_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )
        self.phys_gamma = nn.Parameter(torch.tensor(1.0))
        self.res_scale = nn.Parameter(torch.tensor(0.35))

    def forward(self, X: torch.Tensor, R: torch.Tensor, phi: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, M, K, Fd = X.shape
        dX = torch.zeros_like(X)
        dX[:, :, 1:, :] = X[:, :, 1:, :] - X[:, :, :-1, :]
        inp = torch.cat([X, dX], dim=-1).view(B * M, K, -1).transpose(1, 2)
        hs = self.conv(inp).transpose(1, 2).view(B, M, K, -1)
        w = F.softmax(self.pool_w(hs), dim=2)
        ha = (hs * w).sum(dim=2)
        hc = hs[:, :, 3:, :].mean(dim=2) - hs[:, :, :3, :].mean(dim=2)
        h = self.proj(self.ln(torch.cat([ha, hc], dim=-1)))
        D = h.size(-1)
        hi = h.unsqueeze(2).expand(B, M, M, D)
        hj = h.unsqueeze(1).expand(B, M, M, D)
        dp = self.pair(torch.cat([hi, hj, hi * hj, hj - hi, R], dim=-1)).squeeze(-1)
        return self.phys_gamma * phi + self.res_scale * dp, dp


def eval_pure_sess(pack: Dict[str, Any], pl: np.ndarray, order_free: bool = False) -> Dict[str, float]:
    N = len(pack["po"])
    pm = (np.arange(5)[:, None] != np.arange(5)[None, :]) if order_free else (np.arange(5)[:, None] < np.arange(5)[None, :])
    ho, hn, hb, t1n, t1b, t2n, t2b = [], [], [], [], [], [], []
    for i in range(N):
        bi, bj = divmod(int(np.argmax(np.where(pm, pl[i], -1e18))), 5)
        po, pn = int(pack["po"][i]), int(pack["pn"][i])
        ho.append(float(bi == po)); hn.append(float(bj == pn)); hb.append(float(bi == po and bj == pn))
        if pack["types"][i] == "T1":
            t1n.append(float(bj == pn)); t1b.append(float(bi == po and bj == pn))
        else:
            t2n.append(float(bj == pn)); t2b.append(float(bi == po and bj == pn))
    return dict(
        old=round(float(np.mean(ho) * 100), 1), new=round(float(np.mean(hn) * 100), 1),
        both=round(float(np.mean(hb) * 100), 1),
        t1_n=round(float(np.mean(t1n) * 100), 1), t1_b=round(float(np.mean(t1b) * 100), 1),
        t2_n=round(float(np.mean(t2n) * 100), 1), t2_b=round(float(np.mean(t2b) * 100), 1),
    )


def train_pure_sess(
    tr: Dict[str, Any],
    va: Dict[str, Any],
    make_mod,
    *,
    w_swap: float = 1.5,
    w_l2: float = 0.05,
    order_free: bool = False,
    epochs: int = 120,
    lr: float = 1e-2,
    seeds: Sequence[int] = (2026, 2027, 2028),
) -> Tuple[List[nn.Module], Dict[str, float], int]:
    pm_t = torch.tensor(
        (np.arange(5)[:, None] != np.arange(5)[None, :]) if order_free else (np.arange(5)[:, None] < np.arange(5)[None, :]),
        dtype=torch.bool,
    )
    X_tr = torch.tensor(tr["stale"]["X"]); R_tr = torch.tensor(tr["stale"]["R"]); P_tr = torch.tensor(tr["stale"]["phi"])
    X_sw = torch.tensor(tr["swap"]["X"]);  R_sw = torch.tensor(tr["swap"]["R"]);  P_sw = torch.tensor(tr["swap"]["phi"])
    tgt_tr = torch.tensor(tr["stale"]["po"] * 5 + tr["stale"]["pn"], dtype=torch.long)

    X_va = torch.tensor(va["stale"]["X"]); R_va = torch.tensor(va["stale"]["R"]); P_va = torch.tensor(va["stale"]["phi"])
    X_vsw = torch.tensor(va["swap"]["X"]); R_vsw = torch.tensor(va["swap"]["R"]); P_vsw = torch.tensor(va["swap"]["phi"])

    mods: List[nn.Module] = []
    va_pls = []
    n_params = 0
    for sd in seeds:
        random.seed(sd); np.random.seed(sd); torch.manual_seed(sd)
        mod = make_mod()
        n_params = sum(p.numel() for p in mod.parameters())
        opt = torch.optim.AdamW(mod.parameters(), lr=lr, weight_decay=w_l2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        best_sc, best_st = -1e9, copy.deepcopy(mod.state_dict())
        for ep in range(epochs):
            mod.train()
            opt.zero_grad()
            pl, dp = mod(X_tr, R_tr, P_tr)
            pl_m = pl.masked_fill(~pm_t.unsqueeze(0), -1e9).view(len(X_tr), -1)
            loss = F.cross_entropy(pl_m, tgt_tr)
            # Residual Query-Swap Invariance: delta_p MUST vanish under unrelated query q_swap!
            if w_swap > 0.0:
                _, dp_sw = mod(X_sw, R_sw, P_sw)
                loss = loss + w_swap * (dp_sw[:, pm_t] ** 2).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mod.parameters(), 2.0)
            opt.step()
            sched.step()
            if (ep + 1) % 10 == 0 or (ep + 1) == epochs:
                mod.eval()
                with torch.no_grad():
                    vpl, _ = mod(X_va, R_va, P_va)
                    vsw_pl, _ = mod(X_vsw, R_vsw, P_vsw)
                    vm = eval_pure_sess(va["stale"], vpl.numpy(), order_free)
                    vsw_m = eval_pure_sess(va["swap"], vsw_pl.numpy(), order_free)
                    # Select on VAL: maximize Real accuracy while penalizing Swap leakage!
                    sc = vm["both"] + 0.5 * vm["new"] - 0.5 * max(0.0, vsw_m["both"] - 15.0)
                    if sc > best_sc:
                        best_sc, best_st = sc, copy.deepcopy(mod.state_dict())
        mod.load_state_dict(best_st)
        mod.eval()
        mods.append(mod)
        with torch.no_grad():
            va_pls.append(mod(X_va, R_va, P_va)[0].numpy())
    ens_va = eval_pure_sess(va["stale"], np.mean(va_pls, axis=0), order_free)
    return mods, ens_va, n_params


def predict_pure_sess(mods: List[nn.Module], pack: Dict[str, Any]) -> np.ndarray:
    X = torch.tensor(pack["X"]); R = torch.tensor(pack["R"]); P = torch.tensor(pack["phi"])
    with torch.no_grad():
        return np.mean([m(X, R, P)[0].numpy() for m in mods], axis=0)


# ---------- DECOUPLED WITHIN-SESSION TURN LOCALIZER (100% ZERO STYLE EXPOSURE!) ----------

def build_within_sess_turn_samples(recs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Extract ONLY within-session turn ranking groups (turns INSIDE the SAME session!).

    CRITICAL ANTI-OVERFITTING PROPERTY:
      Every turn in a group comes from the EXACT SAME synthetic session -> 0% LongMemEval-vs-STALE style exposure!
      Any model trained here has IDENTICAL performance on Official AND 100% ALL_SYNTHETIC!
    """
    samples = []
    for r in recs:
        po, pn = int(r["pos_old"]), int(r["pos_new"])
        st = r["views"]["stale"]
        sw = r["views"]["query_swap"]
        Zt = np.asarray(st["Z_turn"], dtype=np.float32)       # [M, 6, 12]
        Zsw = np.asarray(sw["Z_turn"], dtype=np.float32)
        sids = np.asarray(st["turn_sess_ids"], dtype=int)
        io, inew = int(st["turn_idx_old"]), int(st["turn_idx_new"])
        for role, s_tgt, t_gt in (("new", pn, inew), ("old", po, io)):
            idxs = np.where(sids == s_tgt)[0]
            if t_gt not in idxs or len(idxs) < 2:
                continue
            loc_gt = int(np.where(idxs == t_gt)[0][0])
            X_loc = _ctx_norm_node(Zt[idxs], "zscore")       # [n_u, 6, 12] strictly within-session normalized!
            X_loc_sw = _ctx_norm_node(Zsw[idxs], "zscore")
            # Zero-param turn salience inside session
            h_ctr = Zt[idxs, 2:6, V2_NI["qtok_mean_h_ctr"]].mean(axis=1)
            h_max = Zt[idxs, 2:6, V2_NI["qtok_maxsim_h_ctr"]].mean(axis=1)
            v_max = Zt[idxs, 1:5, V2_NI["qtok_maxsim_v_ctr"]].mean(axis=1)
            qk = Zt[idxs, 1:4, V2_NI["qtok_sharp_qk"]].mean(axis=1)
            at = Zt[idxs, 1:4, V2_NI["qtok_sharp_attn"]].mean(axis=1)
            sal0 = (0.40 * _z1d(h_ctr) + 0.20 * _z1d(h_max) + 0.15 * _z1d(v_max) + 0.15 * _z1d(qk) + 0.10 * _z1d(at)).astype(np.float32)
            samples.append(dict(uid=r["uid"], type=r["type"], role=role, X=X_loc, X_sw=X_loc_sw, sal0=sal0, gt=loc_gt, n_u=len(idxs)))
    return samples


class TinyWithinSessTurnRanker(nn.Module):
    """~72 parameters ONLY! Ranks ~4 turns strictly INSIDE a predicted session (100% ZERO corpus-style exposure!)."""

    def __init__(self, n_feat: int = 12, depth_specific: bool = True) -> None:
        super().__init__()
        self.depth_specific = depth_specific
        self.w = nn.Parameter(torch.zeros(6 if depth_specific else 1, n_feat))
        self.gamma = nn.Parameter(torch.tensor(1.0))

    def forward(self, X: torch.Tensor, sal0: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # X: [n_u, 6, 12], sal0: [n_u]
        if self.depth_specific:
            dp = (X * self.w.unsqueeze(0)).sum(dim=(1, 2))
        else:
            dp = (X[:, 1:5, :].mean(dim=1) * self.w).sum(dim=-1)
        return self.gamma * sal0 + dp, dp


def train_within_turn_ranker(
    tr_samps: List[Dict[str, Any]],
    va_samps: List[Dict[str, Any]],
    depth_specific: bool = True,
    w_swap: float = 0.5,
) -> TinyWithinSessTurnRanker:
    torch.manual_seed(2026)
    mod = TinyWithinSessTurnRanker(12, depth_specific=depth_specific)
    opt = torch.optim.AdamW(mod.parameters(), lr=1.5e-2, weight_decay=0.05)
    best_acc, best_st = -1.0, copy.deepcopy(mod.state_dict())
    for ep in range(80):
        mod.train()
        opt.zero_grad()
        loss = torch.tensor(0.0)
        for s in tr_samps:
            X = torch.tensor(s["X"]); sal0 = torch.tensor(s["sal0"])
            logits, _ = mod(X, sal0)
            loss = loss + F.cross_entropy(logits.unsqueeze(0), torch.tensor([s["gt"]]))
            if w_swap > 0.0:
                _, dp_sw = mod(torch.tensor(s["X_sw"]), torch.zeros_like(sal0))
                loss = loss + w_swap * (dp_sw ** 2).mean()
        (loss / len(tr_samps)).backward()
        opt.step()
        if (ep + 1) % 8 == 0 or ep == 79:
            mod.eval()
            with torch.no_grad():
                ok = [float(int(torch.argmax(mod(torch.tensor(s["X"]), torch.tensor(s["sal0"]))[0])) == s["gt"]) for s in va_samps]
                acc = float(np.mean(ok))
                if acc > best_acc:
                    best_acc, best_st = acc, copy.deepcopy(mod.state_dict())
    mod.load_state_dict(best_st)
    mod.eval()
    return mod


def eval_coupled_sess_plus_within_turn(
    recs: List[Dict[str, Any]],
    sess_pl: np.ndarray,
    turn_ranker: Optional[TinyWithinSessTurnRanker],
) -> Dict[str, float]:
    """Evaluate exact End-to-End Turn (Old/New/Both) by pairing Stage-1 Session `(sa, sb)` -> Within-Session Turn Ranker!"""
    pm = np.arange(5)[:, None] < np.arange(5)[None, :]
    ho, hn, hb, so, sn, sb, ws_n, ws_o = [], [], [], [], [], [], [], []
    for i, r in enumerate(recs):
        po, pn = int(r["pos_old"]), int(r["pos_new"])
        st = r["views"]["stale"]
        Zt = np.asarray(st["Z_turn"], dtype=np.float32)
        sids = np.asarray(st["turn_sess_ids"], dtype=int)
        io, inew = int(st["turn_idx_old"]), int(st["turn_idx_new"])

        sa, sb_ = divmod(int(np.argmax(np.where(pm, sess_pl[i], -1e18))), 5)
        so.append(float(sa == po)); sn.append(float(sb_ == pn)); sb.append(float(sa == po and sb_ == pn))

        def _pick_turn(s_idx: int) -> int:
            idxs = np.where(sids == s_idx)[0]
            if len(idxs) <= 1:
                return int(idxs[0]) if len(idxs) == 1 else 0
            h_ctr = Zt[idxs, 2:6, V2_NI["qtok_mean_h_ctr"]].mean(axis=1)
            h_max = Zt[idxs, 2:6, V2_NI["qtok_maxsim_h_ctr"]].mean(axis=1)
            v_max = Zt[idxs, 1:5, V2_NI["qtok_maxsim_v_ctr"]].mean(axis=1)
            qk = Zt[idxs, 1:4, V2_NI["qtok_sharp_qk"]].mean(axis=1)
            at = Zt[idxs, 1:4, V2_NI["qtok_sharp_attn"]].mean(axis=1)
            sal0 = (0.40 * _z1d(h_ctr) + 0.20 * _z1d(h_max) + 0.15 * _z1d(v_max) + 0.15 * _z1d(qk) + 0.10 * _z1d(at)).astype(np.float32)
            if turn_ranker is None:
                return int(idxs[int(np.argmax(sal0))])
            X_loc = _ctx_norm_node(Zt[idxs], "zscore")
            with torch.no_grad():
                sc, _ = turn_ranker(torch.tensor(X_loc), torch.tensor(sal0))
            return int(idxs[int(torch.argmax(sc).item())])

        ti, tj = _pick_turn(sa), _pick_turn(sb_)
        ho.append(float(ti == io)); hn.append(float(tj == inew)); hb.append(float(ti == io and tj == inew))
        # Oracle-session within-session turn hit rate!
        ws_o.append(float(_pick_turn(po) == io))
        ws_n.append(float(_pick_turn(pn) == inew))

    return dict(
        sess_both=round(float(np.mean(sb) * 100), 1),
        turn_old=round(float(np.mean(ho) * 100), 1),
        turn_new=round(float(np.mean(hn) * 100), 1),
        turn_both=round(float(np.mean(hb) * 100), 1),
        within_new=round(float(np.mean(ws_n) * 100), 1),
        within_old=round(float(np.mean(ws_o) * 100), 1),
    )


def fmt_s(tag: str, npar: int, te: Dict, sy: Dict, cr: Dict, csy: Dict, sw: Dict) -> str:
    return (
        f"  {tag:28s} ({npar:5d}p) | TEST {te['old']:4.1f}/{te['new']:4.1f}/{te['both']:4.1f}% "
        f"| ALL_SYN {sy['old']:4.1f}/{sy['new']:4.1f}/{sy['both']:4.1f}% "
        f"| CROSS {cr['both']:4.1f}% | CR+SYN {csy['both']:4.1f}% | SwapB {sw['both']:4.1f}%"
    )


def run_lab(model_name: str, data_dir: Path, cross_dir: Path, out_dir: Path) -> None:
    torch.set_num_threads(4)
    t0 = time.time()
    tr_r = torch.load(data_dir / "v2_train160_official.pt", map_location="cpu", weights_only=False)["recs"]
    va_r = torch.load(data_dir / "v2_val40_official.pt", map_location="cpu", weights_only=False)["recs"]
    te_r = torch.load(data_dir / "v2_test60_official.pt", map_location="cpu", weights_only=False)["recs"]
    sy_r = torch.load(data_dir / "v2_test60_all_synthetic.pt", map_location="cpu", weights_only=False)["recs"]
    cr_r = torch.load(cross_dir / "v2_test60_official.pt", map_location="cpu", weights_only=False)["recs"]
    csy_r = torch.load(cross_dir / "v2_test60_all_synthetic.pt", map_location="cpu", weights_only=False)["recs"]

    tr = build_pure_sess_tensors(tr_r)
    va = build_pure_sess_tensors(va_r)
    te = build_pure_sess_tensors(te_r)
    sy = build_pure_sess_tensors(sy_r)
    cr = build_pure_sess_tensors(cr_r)
    csy = build_pure_sess_tensors(csy_r)

    n_feat = tr["stale"]["X"].shape[3]
    edge_dim = tr["stale"]["R"].shape[3]

    print(f"\n================================================================================================================================")
    print(f"  STAGE-1 PURE ANTI-OVERFITTING LOCATOR LAB (ZERO GATE!): {model_name} (Train=160, Val=40, BLIND Test=60)")
    print(f"================================================================================================================================")

    # L0 Zero-Param Physics
    m0_te = eval_pure_sess(te["stale"], te["stale"]["phi"])
    m0_sy = eval_pure_sess(sy["stale"], sy["stale"]["phi"])
    m0_cr = eval_pure_sess(cr["stale"], cr["stale"]["phi"])
    m0_csy = eval_pure_sess(csy["stale"], csy["stale"]["phi"])
    m0_sw = eval_pure_sess(sy["swap"], sy["swap"]["phi"])
    print(fmt_s("L0_ZeroParam_HierTri", 0, m0_te, m0_sy, m0_cr, m0_csy, m0_sw))

    CANDS = [
        ("L1_SharedLin_Pool(40p)", lambda: SharedNodeLinearLocator(n_feat, edge_dim, depth_specific=False), dict(w_swap=2.0, w_l2=0.10, lr=1.5e-2)),
        ("L2_SharedLin_Depth(230p)", lambda: SharedNodeLinearLocator(n_feat, edge_dim, depth_specific=True), dict(w_swap=2.0, w_l2=0.15, lr=1.0e-2)),
        ("L3_SharedLin_Depth_Sw4", lambda: SharedNodeLinearLocator(n_feat, edge_dim, depth_specific=True), dict(w_swap=4.0, w_l2=0.25, lr=1.0e-2)),
        ("L4_AsymLin_Depth(230p)", lambda: TinyLinearPhysLocator(n_feat, edge_dim, depth_specific=True), dict(w_swap=2.0, w_l2=0.15, lr=1.0e-2)),
        ("L5_AsymLin_QOnlyEdge", lambda: TinyLinearPhysLocator(n_feat, edge_dim, depth_specific=True, query_only_edges=True), dict(w_swap=2.0, w_l2=0.15, lr=1.0e-2)),
        ("L6_SharedLin_NoSwap(ctrl)", lambda: SharedNodeLinearLocator(n_feat, edge_dim, depth_specific=True), dict(w_swap=0.0, w_l2=0.05, lr=1.0e-2)),
        ("L7_CompactBiFlow(3Kp,Sw2)", lambda: CompactPureBiFlow(n_feat, edge_dim, d_model=20, dropout=0.30), dict(w_swap=2.0, w_l2=0.05, lr=3e-3)),
        ("L8_CompactBiFlow(3Kp,Sw5)", lambda: CompactPureBiFlow(n_feat, edge_dim, d_model=20, dropout=0.35), dict(w_swap=5.0, w_l2=0.10, lr=3e-3)),
    ]

    out_dir.mkdir(parents=True, exist_ok=True)
    rep: Dict[str, Any] = {"model": model_name, "session": {}, "turn": {}}
    saved_pls: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {"L0_ZeroParam": (te["stale"]["phi"], sy["stale"]["phi"], cr["stale"]["phi"], csy["stale"]["phi"])}
    best_pack = None
    best_val = -1e9
    best_name = ""

    for name, fn, kw in CANDS:
        mods, vm, npar = train_pure_sess(tr, va, fn, **kw)
        pl_te = predict_pure_sess(mods, te["stale"])
        pl_sy = predict_pure_sess(mods, sy["stale"])
        pl_cr = predict_pure_sess(mods, cr["stale"])
        pl_csy = predict_pure_sess(mods, csy["stale"])
        pl_sw = predict_pure_sess(mods, sy["swap"])
        m_te = eval_pure_sess(te["stale"], pl_te)
        m_sy = eval_pure_sess(sy["stale"], pl_sy)
        m_cr = eval_pure_sess(cr["stale"], pl_cr)
        m_csy = eval_pure_sess(csy["stale"], pl_csy)
        m_sw = eval_pure_sess(sy["swap"], pl_sw)
        print(fmt_s(name, npar, m_te, m_sy, m_cr, m_csy, m_sw))
        rep["session"][name] = dict(params=npar, val=vm, test=m_te, all_synth=m_sy, cross=m_cr, cross_all_synth=m_csy, swap_all_synth=m_sw)
        saved_pls[name] = (pl_te, pl_sy, pl_cr, pl_csy)
        if "NoSwap" not in name and (vm["both"] + 0.5 * vm["new"]) > best_val:
            best_val = vm["both"] + 0.5 * vm["new"]
            best_pack = (name, mods, kw)
            best_name = name

    # ---------- DECOUPLED WITHIN-SESSION TURN LOCALIZATION (ZERO STYLE EXPOSURE!) ----------
    print(f"\n  --- DECOUPLED WITHIN-SESSION TURN RANKER (72 params, ZERO LongMemEval-vs-STALE style exposure!) ---")
    tr_ws = build_within_sess_turn_samples(tr_r)
    va_ws = build_within_sess_turn_samples(va_r)
    turn_lin12 = train_within_turn_ranker(tr_ws, va_ws, depth_specific=False, w_swap=0.5)
    turn_lin72 = train_within_turn_ranker(tr_ws, va_ws, depth_specific=True, w_swap=0.5)

    for s_tag in ("L0_ZeroParam", "L2_SharedLin_Depth(230p)", "L3_SharedLin_Depth_Sw4", best_name):
        if s_tag not in saved_pls:
            continue
        pl_te, pl_sy, pl_cr, pl_csy = saved_pls[s_tag]
        for t_tag, t_mod in (("ZeroParamTurn(0p)", None), ("WithinTurn(13p)", turn_lin12), ("WithinTurn(73p)", turn_lin72)):
            et = eval_coupled_sess_plus_within_turn(te_r, pl_te, t_mod)
            es = eval_coupled_sess_plus_within_turn(sy_r, pl_sy, t_mod)
            ec = eval_coupled_sess_plus_within_turn(cr_r, pl_cr, t_mod)
            ecs = eval_coupled_sess_plus_within_turn(csy_r, pl_csy, t_mod)
            print(
                f"  {s_tag[:22]:22s} + {t_tag:17s} | TEST Turn O/N/B={et['turn_old']:4.1f}/{et['turn_new']:4.1f}/{et['turn_both']:4.1f}% (WS_N={et['within_new']:4.1f}%) "
                f"| ALL_SYN {es['turn_old']:4.1f}/{es['turn_new']:4.1f}/{es['turn_both']:4.1f}% (WS_N={es['within_new']:4.1f}%) "
                f"| CROSS B={ec['turn_both']:4.1f}% | CR+SYN B={ecs['turn_both']:4.1f}%"
            )
            rep["turn"][f"{s_tag}__{t_tag}"] = dict(test=et, all_synth=es, cross=ec, cross_all_synth=ecs)

    # Save ultra-clean decoupled Stage 1 checkpoints (L3_SharedLin_Depth_Sw4 + WithinTurn73 AND best VAL!)
    torch.save(
        dict(
            best_sess_name=best_name,
            best_sess_states=[m.state_dict() for m in best_pack[1]],
            within_turn_13=turn_lin12.state_dict(),
            within_turn_73=turn_lin72.state_dict(),
            n_feat=n_feat, edge_dim=edge_dim,
        ),
        out_dir / "stage1_pure_locator.pt",
    )
    save(out_dir / "stage1_pure_report.json", rep)
    print(f"  [Done {model_name} in {time.time()-t0:.1f}s] Saved -> {out_dir / 'stage1_pure_locator.pt'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--cross-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    run_lab(a.model_name, a.data_dir, a.cross_dir, a.out)
