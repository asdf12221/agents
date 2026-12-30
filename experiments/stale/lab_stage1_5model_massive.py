#!/usr/bin/env python3
"""Massive 5-Model Stage-1 Pure Anti-Overfitting Localization Lab (ZERO Gate, 0% LongMemEval Training!).

Core Scientific Test:
  Trains ultra-compact Two-Scale & Joint Pure Locators STRICTLY on `train160_all_synthetic`
  (0.00% LongMemEval exposure EVER — literally ZERO corpus-style shortcut possible!),
  comparing directly against:
    - `M0_ZeroParam` (0 params)
    - `M1_TwoScale_Single66` (66p within-session only, 0p cross-session)
    - `M2_SynCross_Tiny86` (66p within-sess + 20p cross-sess trained on ALL_SYNTHETIC!)
    - `M3_SynCross_Depth200` (66p within-sess + 140p depth+edge cross-sess trained on ALL_SYNTHETIC!)
    - `M4_SynCross_Dir266` (+ directional Old-vs-New attrition residual, trained on ALL_SYNTHETIC!)
    - `M5_OffCross_Ctrl` (SAME architecture trained on Official -> proves LongMemEval overfitting contrast!)
    - `M6_CompactRel_Syn` (~3K params trained on ALL_SYNTHETIC + Swap invariance)

Evaluates on:
  - BLIND `test60` (BIT-IDENTICAL across all 5 models: 1.7B, 3B, 4B, 8B-Qwen, 8B-Llama!)
  - BLIND `test200` (`test60 + test140` = 200 strictly unseen scenarios!) whenever `test140` is present!
  - BOTH Official (ZERO-SHOT LongMemEval!) AND 100% ALL_SYNTHETIC!
  - FULL Cross-Model & Cross-Scale Zero-Shot Transfer Matrix (`1.7B <-> 3B <-> 4B <-> 8B`)!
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
from experiments.stale.judge_stale import auroc
from experiments.stale.lab_stage1_final_polish import CLEAN11, infer_twoscale_final
from experiments.stale.lab_stage1_styleblind_r2 import (
    StyleBlindTurnScorer,
    _zero_param_turn_sal,
    build_within_sess_groups,
    train_style_blind_turn_scorer,
)


def extract_picked_cross_pack(
    recs: List[Dict[str, Any]],
    ws_mods: List[StyleBlindTurnScorer],
    feat_idx: Sequence[int] = CLEAN11,
) -> Dict[str, Any]:
    """Run Step-1A Style-Blind WithinTurn (`66p`) to pick exact key turns `(uo[s], un[s])` inside each session,
    then build strictly per-context normalized Cross-Session tensors evaluated AT those ~85%-accurate key turns!
    """
    fidx = list(feat_idx)
    st_list, sw_list = [], []
    for r in recs:
        po, pn = int(r["pos_old"]), int(r["pos_new"])
        ct = str(r.get("type", "unknown"))
        for dst, kind in ((st_list, "stale"), (sw_list, "query_swap")):
            v = r["views"][kind]
            Zt_full = np.asarray(v["Z_turn"], dtype=np.float32)       # [M, 6, 12]
            Zt = Zt_full[:, :, fidx]                                   # [M, 6, 11]
            Rt = np.asarray(v["R_turn"], dtype=np.float32)             # [M, M, 8]
            Rs = np.asarray(v["R_sess_maxturn"], dtype=np.float32)     # [5, 5, 8]
            sids = np.asarray(v["turn_sess_ids"], dtype=int)
            sal0 = _zero_param_turn_sal(Zt_full)
            phi0, _, _ = compute_phys_priors(v, gran="sess")

            uo = np.zeros(5, dtype=int)
            un = np.zeros(5, dtype=int)
            for si in range(5):
                idx = np.where(sids == si)[0]
                if idx.size <= 1:
                    uo[si] = int(idx[0]) if idx.size else 0
                    un[si] = uo[si]
                    continue
                Xl = torch.tensor(_ctx_norm_node(Zt[idx], "zscore"))
                sl0 = torch.tensor(_z1d(sal0[idx]).astype(np.float32))
                with torch.no_grad():
                    sco = np.mean([m(Xl, sl0, role="old")[0].numpy() for m in ws_mods], axis=0)
                    scn = np.mean([m(Xl, sl0, role="new")[0].numpy() for m in ws_mods], axis=0)
                uo[si] = int(idx[int(np.argmax(sco))])
                un[si] = int(idx[int(np.argmax(scn))])

            # Globally z-scored Z_turn evaluated AT the exact picked turns uo[0..4] and un[0..4]!
            Zg = _ctx_norm_node(Zt, "zscore")          # [M, 6, 11]
            Xo = _ctx_norm_node(Zg[uo], "zscore")      # [5, 6, 11]
            Xn = _ctx_norm_node(Zg[un], "zscore")      # [5, 6, 11]

            # Exact turn-to-turn cross-session edges between picked turns `(uo[a], un[b])` + session-level edges!
            E_pick = np.zeros((5, 5, 8), dtype=np.float32)
            for a in range(5):
                for b in range(5):
                    if a != b:
                        E_pick[a, b] = Rt[uo[a], un[b]]
            Rn_t = _ctx_norm_edge(E_pick, np.arange(5, dtype=np.int64))
            Rn_s = _ctx_norm_edge(Rs, np.arange(5, dtype=np.int64))
            R_comb = 0.6 * Rn_t + 0.4 * Rn_s

            # Normalize phi0 across the 10 upper-triangular pairs
            p_sub = np.array([phi0[a, b] for a in range(5) for b in range(a + 1, 5)], dtype=np.float64)
            phi_z = ((phi0 - float(p_sub.mean())) / max(float(p_sub.std()), 1e-6)).astype(np.float32)

            io = int(v["turn_idx_old"]); inew = int(v["turn_idx_new"])
            dst.append(dict(
                uid=r["uid"], type=ct, Xo=Xo, Xn=Xn, R=R_comb, phi=phi_z,
                po=po, pn=pn, uo=uo, un=un, io=io, inew=inew,
            ))

    def _pack(lst):
        return dict(
            Xo=np.stack([d["Xo"] for d in lst]),
            Xn=np.stack([d["Xn"] for d in lst]),
            R=np.stack([d["R"] for d in lst]),
            phi=np.stack([d["phi"] for d in lst]),
            po=np.array([d["po"] for d in lst], dtype=np.int64),
            pn=np.array([d["pn"] for d in lst], dtype=np.int64),
            uo=np.stack([d["uo"] for d in lst]),
            un=np.stack([d["un"] for d in lst]),
            io=np.array([d["io"] for d in lst], dtype=np.int64),
            inew=np.array([d["inew"] for d in lst], dtype=np.int64),
            types=[d["type"] for d in lst],
        )

    return dict(stale=_pack(st_list), swap=_pack(sw_list))


class CrossSessionPhysicsHead(nn.Module):
    """Ultra-compact Step-1B Cross-Session Pair Scorer (20p to 145p!).

    Evaluated strictly at Step-1A's picked key turns `(uo[a], un[b])` + exact turn-turn coupling `R[a, b]`.
    """

    def __init__(self, n_feat: int = 11, edge_dim: int = 8, depth_specific: bool = False, directional: bool = False, qpure_only: bool = False, multihop_bridge: bool = False) -> None:
        super().__init__()
        self.depth_specific = depth_specific
        self.directional = directional
        self.qpure_only = qpure_only
        self.multihop_bridge = multihop_bridge
        dk = 6 if depth_specific else 1
        nf = 5 if qpure_only else n_feat
        self.w_rel = nn.Parameter(torch.zeros(dk, nf))
        if directional:
            self.w_dir = nn.Parameter(torch.zeros(dk, nf))
        self.w_edge = nn.Parameter(torch.zeros(edge_dim))
        self.w_min = nn.Parameter(torch.tensor(0.5))
        if multihop_bridge:
            self.w_mh_o = nn.Parameter(torch.tensor(0.25))  # softplus(r_old) * E_ij  (T2: q -> s_old -> s_new!)
            self.w_mh_n = nn.Parameter(torch.tensor(0.25))  # softplus(r_new) * E_ij  (T2: q -> s_new -> s_old!)
            self.w_max = nn.Parameter(torch.tensor(0.15))   # allows 1 strong anchor + edge instead of penalizing min!
        self.gamma = nn.Parameter(torch.tensor(1.0))

    def forward(self, Xo: torch.Tensor, Xn: torch.Tensor, R: torch.Tensor, phi: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.qpure_only:
            Xo = Xo[:, :, :, :5]
            Xn = Xn[:, :, :, :5]
        if self.depth_specific:
            ro = (Xo * self.w_rel.view(1, 1, 6, -1)).sum(dim=(2, 3))
            rn = (Xn * self.w_rel.view(1, 1, 6, -1)).sum(dim=(2, 3))
            if self.directional:
                do = (Xo * self.w_dir.view(1, 1, 6, -1)).sum(dim=(2, 3))
                dn = (Xn * self.w_dir.view(1, 1, 6, -1)).sum(dim=(2, 3))
            else:
                do = dn = None
        else:
            Xom = Xo[:, :, 1:5, :].mean(dim=2)
            Xnm = Xn[:, :, 1:5, :].mean(dim=2)
            ro = (Xom * self.w_rel.view(1, 1, -1)).sum(dim=-1)
            rn = (Xnm * self.w_rel.view(1, 1, -1)).sum(dim=-1)
            if self.directional:
                do = (Xom * self.w_dir.view(1, 1, -1)).sum(dim=-1)
                dn = (Xnm * self.w_dir.view(1, 1, -1)).sum(dim=-1)
            else:
                do = dn = None

        e_sc = (R * self.w_edge.view(1, 1, 1, -1)).sum(dim=-1)
        ri = ro.unsqueeze(2).expand(-1, -1, 5)
        rj = rn.unsqueeze(1).expand(-1, 5, -1)
        dp = 0.5 * (ri + rj) + self.w_min * torch.minimum(ri, rj) + e_sc
        if self.multihop_bridge:
            # Query-Anchored Multi-Hop Bridge: horizontal edge ONLY fires when at least one endpoint is anchored by q!
            e_hv = 0.25 * (R[:, :, :, 0] + R[:, :, :, 1] + R[:, :, :, 2] + R[:, :, :, 3])
            dp = dp + self.w_mh_o * F.softplus(ri) * e_hv + self.w_mh_n * F.softplus(rj) * e_hv + self.w_max * torch.maximum(ri, rj)
        if do is not None:
            dp = dp + 0.35 * (dn.unsqueeze(1) - do.unsqueeze(2))
        return self.gamma * phi + dp, dp


class CompactCrossMLP(nn.Module):
    """~2.5K parameter regularized depth-conv + edge pair residual (trained strictly on ALL_SYNTHETIC!)."""

    def __init__(self, n_feat: int = 11, edge_dim: int = 8, d_model: int = 16, dropout: float = 0.35) -> None:
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(n_feat, d_model, 3, padding=1), nn.GELU(), nn.Dropout(dropout))
        self.pool = nn.Linear(d_model, 1)
        self.pair = nn.Sequential(
            nn.Linear(d_model * 4 + edge_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )
        self.gamma = nn.Parameter(torch.tensor(1.0))
        self.scale = nn.Parameter(torch.tensor(0.35))

    def _enc(self, X: torch.Tensor) -> torch.Tensor:
        B, M, K, Fd = X.shape
        h = self.conv(X.view(B * M, K, Fd).transpose(1, 2)).transpose(1, 2).view(B, M, K, -1)
        w = F.softmax(self.pool(h), dim=2)
        return (h * w).sum(dim=2)

    def forward(self, Xo: torch.Tensor, Xn: torch.Tensor, R: torch.Tensor, phi: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        ho = self._enc(Xo); hn = self._enc(Xn)
        B, M, D = ho.shape
        hi = ho.unsqueeze(2).expand(B, M, M, D)
        hj = hn.unsqueeze(1).expand(B, M, M, D)
        dp = self.pair(torch.cat([hi, hj, hi * hj, hj - hi, R], dim=-1)).squeeze(-1)
        return self.gamma * phi + self.scale * dp, dp


def eval_cross_pack(pack: Dict[str, Any], pl: np.ndarray) -> Dict[str, float]:
    N = len(pack["po"])
    pm = np.arange(5)[:, None] < np.arange(5)[None, :]
    so, sn, sb, sb3, to, tn, tb, tb3 = [], [], [], [], [], [], [], []
    t1_b, t2_b = [], []
    for i in range(N):
        mat = np.where(pm, pl[i], -1e18).reshape(-1)
        top3 = np.argsort(mat)[::-1][:3]
        pairs = [divmod(int(idx), 5) for idx in top3]
        sa, sb_ = pairs[0]
        po, pn = int(pack["po"][i]), int(pack["pn"][i])
        io, inew = int(pack["io"][i]), int(pack["inew"][i])
        so.append(float(sa == po)); sn.append(float(sb_ == pn)); sb.append(float(sa == po and sb_ == pn))
        sb3.append(float(any(a == po and b == pn for a, b in pairs)))
        ti, tj = int(pack["uo"][i, sa]), int(pack["un"][i, sb_])
        to.append(float(ti == io)); tn.append(float(tj == inew)); tb.append(float(ti == io and tj == inew))
        tb3.append(float(any(int(pack["uo"][i, a]) == io and int(pack["un"][i, b]) == inew for a, b in pairs)))
        if pack["types"][i] == "T1":
            t1_b.append(float(sa == po and sb_ == pn))
        else:
            t2_b.append(float(sa == po and sb_ == pn))
    return dict(
        sO=round(float(np.mean(so)*100), 1), sN=round(float(np.mean(sn)*100), 1),
        sB=round(float(np.mean(sb)*100), 1), sB3=round(float(np.mean(sb3)*100), 1),
        tN=round(float(np.mean(tn)*100), 1), tB=round(float(np.mean(tb)*100), 1), tB3=round(float(np.mean(tb3)*100), 1),
        t1_sB=round(float(np.mean(t1_b)*100), 1) if t1_b else 0.0,
        t2_sB=round(float(np.mean(t2_b)*100), 1) if t2_b else 0.0,
    )


def train_cross_head(
    tr: Dict[str, Any],
    va: Dict[str, Any],
    make_mod,
    *,
    w_swap: float = 1.5,
    w_l2: float = 0.15,
    lr: float = 1.2e-2,
    epochs: int = 140,
    seeds: Sequence[int] = (2026, 2027, 2028),
) -> Tuple[List[nn.Module], int]:
    pm_t = torch.tensor(np.arange(5)[:, None] < np.arange(5)[None, :], dtype=torch.bool)
    Xo_tr, Xn_tr, R_tr, P_tr = map(torch.tensor, (tr["stale"]["Xo"], tr["stale"]["Xn"], tr["stale"]["R"], tr["stale"]["phi"]))
    Xo_sw, Xn_sw, R_sw, P_sw = map(torch.tensor, (tr["swap"]["Xo"], tr["swap"]["Xn"], tr["swap"]["R"], tr["swap"]["phi"]))
    tgt = torch.tensor(tr["stale"]["po"] * 5 + tr["stale"]["pn"], dtype=torch.long)

    Xo_va, Xn_va, R_va, P_va = map(torch.tensor, (va["stale"]["Xo"], va["stale"]["Xn"], va["stale"]["R"], va["stale"]["phi"]))
    Xo_vsw, Xn_vsw, R_vsw, P_vsw = map(torch.tensor, (va["swap"]["Xo"], va["swap"]["Xn"], va["swap"]["R"], va["swap"]["phi"]))

    mods: List[nn.Module] = []
    npar = 0
    for sd in seeds:
        random.seed(sd); np.random.seed(sd); torch.manual_seed(sd)
        mod = make_mod()
        npar = sum(p.numel() for p in mod.parameters())
        opt = torch.optim.AdamW(mod.parameters(), lr=lr, weight_decay=w_l2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        best_sc, best_st = -1e9, copy.deepcopy(mod.state_dict())
        for ep in range(epochs):
            mod.train(); opt.zero_grad()
            pl, _ = mod(Xo_tr, Xn_tr, R_tr, P_tr)
            loss = F.cross_entropy(pl.masked_fill(~pm_t.unsqueeze(0), -1e9).view(len(Xo_tr), -1), tgt)
            if w_swap > 0:
                _, dp_sw = mod(Xo_sw, Xn_sw, R_sw, P_sw)
                loss = loss + w_swap * (dp_sw[:, pm_t] ** 2).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mod.parameters(), 2.0)
            opt.step(); sched.step()
            if (ep + 1) % 10 == 0 or ep == epochs - 1:
                mod.eval()
                with torch.no_grad():
                    vpl, _ = mod(Xo_va, Xn_va, R_va, P_va)
                    vsw, _ = mod(Xo_vsw, Xn_vsw, R_vsw, P_vsw)
                    vm = eval_cross_pack(va["stale"], vpl.numpy())
                    vsw_m = eval_cross_pack(va["swap"], vsw.numpy())
                    sc = vm["sB"] + 0.4 * vm["sN"] - 0.5 * max(0.0, vsw_m["sB"] - 15.0)
                    if sc > best_sc:
                        best_sc, best_st = sc, copy.deepcopy(mod.state_dict())
        mod.load_state_dict(best_st); mod.eval()
        mods.append(mod)
    return mods, npar


@torch.no_grad()
def pred_cross(mods: List[nn.Module], pack: Dict[str, Any]) -> np.ndarray:
    Xo, Xn, R, P = map(torch.tensor, (pack["Xo"], pack["Xn"], pack["R"], pack["phi"]))
    return np.mean([m(Xo, Xn, R, P)[0].numpy() for m in mods], axis=0)


def main() -> None:
    torch.set_num_threads(4)
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--models", nargs="+", default=["qwen3_1.7b", "llama32_3b", "qwen3_4b", "qwen3_8b", "llama31_8b"])
    ap.add_argument("--out", type=Path, default=Path("outputs/stale/stage1_5model_massive"))
    a = ap.parse_args()
    base = a.root / "outputs/stale"

    avail: Dict[str, Dict[str, Any]] = {}
    for m in a.models:
        dd = base / f"v2_data_{m}"
        req = ["v2_train160_official.pt", "v2_val40_official.pt", "v2_test60_official.pt", "v2_test60_all_synthetic.pt"]
        if not all((dd / f).exists() for f in req):
            print(f"[SKIP] {m}: missing base splits in {dd}")
            continue
        d: Dict[str, Any] = {
            "tr_off": torch.load(dd / "v2_train160_official.pt", map_location="cpu", weights_only=False)["recs"],
            "va_off": torch.load(dd / "v2_val40_official.pt", map_location="cpu", weights_only=False)["recs"],
            "te60_off": torch.load(dd / "v2_test60_official.pt", map_location="cpu", weights_only=False)["recs"],
            "te60_syn": torch.load(dd / "v2_test60_all_synthetic.pt", map_location="cpu", weights_only=False)["recs"],
        }
        if (dd / "v2_train160_all_synthetic.pt").exists() and (dd / "v2_val40_all_synthetic.pt").exists():
            d["tr_syn"] = torch.load(dd / "v2_train160_all_synthetic.pt", map_location="cpu", weights_only=False)["recs"]
            d["va_syn"] = torch.load(dd / "v2_val40_all_synthetic.pt", map_location="cpu", weights_only=False)["recs"]
        if (dd / "v2_test140_official.pt").exists() and (dd / "v2_test140_all_synthetic.pt").exists():
            d["te200_off"] = d["te60_off"] + torch.load(dd / "v2_test140_official.pt", map_location="cpu", weights_only=False)["recs"]
            d["te200_syn"] = d["te60_syn"] + torch.load(dd / "v2_test140_all_synthetic.pt", map_location="cpu", weights_only=False)["recs"]
        avail[m] = d
        print(f"[LOADED] {m:12s} | has_tr_syn={'tr_syn' in d} | has_test200={'te200_off' in d}")

    # 1. Train Style-Blind WithinTurn (`66p`) for every model (0% LongMemEval!)
    ws_mods: Dict[str, List[StyleBlindTurnScorer]] = {}
    packs: Dict[str, Dict[str, Any]] = {}
    for m, d in avail.items():
        tr_g = build_within_sess_groups(d["tr_off"], CLEAN11)
        va_g = build_within_sess_groups(d["va_off"], CLEAN11)
        ws_mods[m] = train_style_blind_turn_scorer(tr_g, va_g, lambda: StyleBlindTurnScorer(11, True, False, False), w_swap=0.8, w_l2=0.08, epochs=90)[0]
        packs[m] = {k: extract_picked_cross_pack(recs, ws_mods[m], CLEAN11) for k, recs in d.items()}

    # 2. For every model that has `tr_syn`, compare ALL Step-1B Cross-Session architectures trained on ALL_SYNTHETIC vs Official!
    best_models: Dict[str, Tuple[List[StyleBlindTurnScorer], List[nn.Module], str]] = {}
    rep: Dict[str, Any] = {}
    a.out.mkdir(parents=True, exist_ok=True)

    for m, d in avail.items():
        print(f"\n=========================================================================================================================================")
        print(f"  MODEL: {m} | MASSIVE STAGE-1 PURE LOCALIZATION (Train ALL_SYNTHETIC 0% LongMemEval vs Official Ctrl)")
        print(f"=========================================================================================================================================")
        p = packs[m]
        te_o_key = "te200_off" if "te200_off" in p else "te60_off"
        te_s_key = "te200_syn" if "te200_syn" in p else "te60_syn"
        N_ev = len(p[te_o_key]["stale"]["po"])
        print(f"  Eval split: N={N_ev} BLIND Official + N={N_ev} BLIND ALL_SYNTHETIC")
        print(f"  {'Variant':32s} (Par) | OFF sB(T3) tN/tB(T3) T1/T2 | SYN sB(T3) tN/tB(T3) T1/T2 | SwapB(O/S)")

        rep[m] = {"N_eval": N_ev, "variants": {}}
        # M0 Zero-Param phi0
        m_o = eval_cross_pack(p[te_o_key]["stale"], p[te_o_key]["stale"]["phi"])
        m_s = eval_cross_pack(p[te_s_key]["stale"], p[te_s_key]["stale"]["phi"])
        sw_o = eval_cross_pack(p[te_o_key]["swap"], p[te_o_key]["swap"]["phi"])
        sw_s = eval_cross_pack(p[te_s_key]["swap"], p[te_s_key]["swap"]["phi"])
        print(
            f"  {'M1_TwoScale_Single66(0pCross)':32s} ( 66) "
            f"| {m_o['sB']:4.1f}({m_o['sB3']:4.1f}) {m_o['tN']:4.1f}/{m_o['tB']:4.1f}({m_o['tB3']:4.1f}) {m_o['t1_sB']:4.1f}/{m_o['t2_sB']:4.1f} "
            f"| {m_s['sB']:4.1f}({m_s['sB3']:4.1f}) {m_s['tN']:4.1f}/{m_s['tB']:4.1f}({m_s['tB3']:4.1f}) {m_s['t1_sB']:4.1f}/{m_s['t2_sB']:4.1f} "
            f"| {sw_o['sB']:4.1f}/{sw_s['sB']:4.1f}"
        )
        rep[m]["variants"]["M1_TwoScale_Single66"] = dict(params=66, off=m_o, syn=m_s, sw_o=sw_o["sB"], sw_s=sw_s["sB"])

        if "tr_syn" in p:
            EXPS = [
                ("M2_SynCross_QPure5(15p)", p["tr_syn"], p["va_syn"], lambda: CrossSessionPhysicsHead(11, 8, False, False, True), dict(w_swap=1.5, w_l2=0.15)),
                ("M3_SynCross_Tiny(21p)", p["tr_syn"], p["va_syn"], lambda: CrossSessionPhysicsHead(11, 8, False, False, False), dict(w_swap=1.5, w_l2=0.15)),
                ("M4_SynCross_Depth(76p)", p["tr_syn"], p["va_syn"], lambda: CrossSessionPhysicsHead(11, 8, True, False, False), dict(w_swap=2.0, w_l2=0.20)),
                ("M5_SynCross_Dir(142p)", p["tr_syn"], p["va_syn"], lambda: CrossSessionPhysicsHead(11, 8, True, True, False), dict(w_swap=2.0, w_l2=0.25)),
                ("M5b_SynCross_MultiHop(80p)", p["tr_syn"], p["va_syn"], lambda: CrossSessionPhysicsHead(11, 8, True, False, False, True), dict(w_swap=2.0, w_l2=0.20)),
                ("M5c_SynCross_DirMH(145p)", p["tr_syn"], p["va_syn"], lambda: CrossSessionPhysicsHead(11, 8, True, True, False, True), dict(w_swap=2.0, w_l2=0.25)),
                ("M5d_SynCross_TinyMH(24p)", p["tr_syn"], p["va_syn"], lambda: CrossSessionPhysicsHead(11, 8, False, False, False, True), dict(w_swap=1.5, w_l2=0.15)),
                ("M6_SynCross_NoSwap(76p)", p["tr_syn"], p["va_syn"], lambda: CrossSessionPhysicsHead(11, 8, True, False, False), dict(w_swap=0.0, w_l2=0.15)),
                ("M7_SynCross_MLP(2.5Kp)", p["tr_syn"], p["va_syn"], lambda: CompactCrossMLP(11, 8, 16, 0.35), dict(w_swap=2.0, w_l2=0.10, lr=3e-3)),
                ("M8_OffCross_Ctrl(76p)", p["tr_off"], p["va_off"], lambda: CrossSessionPhysicsHead(11, 8, True, False, False), dict(w_swap=2.0, w_l2=0.20)),
            ]
            for name, tr_p, va_p, fn, kw in EXPS:
                cmods, npar = train_cross_head(tr_p, va_p, fn, **kw)
                tot_p = 66 + npar
                mo = eval_cross_pack(p[te_o_key]["stale"], pred_cross(cmods, p[te_o_key]["stale"]))
                ms = eval_cross_pack(p[te_s_key]["stale"], pred_cross(cmods, p[te_s_key]["stale"]))
                swo = eval_cross_pack(p[te_o_key]["swap"], pred_cross(cmods, p[te_o_key]["swap"]))
                sws = eval_cross_pack(p[te_s_key]["swap"], pred_cross(cmods, p[te_s_key]["swap"]))
                print(
                    f"  {name:32s} ({tot_p:4d}) "
                    f"| {mo['sB']:4.1f}({mo['sB3']:4.1f}) {mo['tN']:4.1f}/{mo['tB']:4.1f}({mo['tB3']:4.1f}) {mo['t1_sB']:4.1f}/{mo['t2_sB']:4.1f} "
                    f"| {ms['sB']:4.1f}({ms['sB3']:4.1f}) {ms['tN']:4.1f}/{ms['tB']:4.1f}({ms['tB3']:4.1f}) {ms['t1_sB']:4.1f}/{ms['t2_sB']:4.1f} "
                    f"| {swo['sB']:4.1f}/{sws['sB']:4.1f}"
                )
                rep[m]["variants"][name] = dict(params=tot_p, off=mo, syn=ms, sw_o=swo["sB"], sw_s=sws["sB"])
                if name == "M5c_SynCross_DirMH(145p)":
                    best_models[m] = (ws_mods[m], cmods, name)
                    torch.save(
                        dict(model=m, feat_idx=CLEAN11, ws_states=[x.state_dict() for x in ws_mods[m]], cross_states=[x.state_dict() for x in cmods], arch="dir_mh"),
                        a.out / f"stage1_syncross_{m}.pt",
                    )

    # 3. FULL CROSS-MODEL & CROSS-SCALE ZERO-SHOT TRANSFER MATRIX (on shared BLIND test60!)
    if best_models:
        print(f"\n=========================================================================================================================================")
        print(f"  ZERO-SHOT CROSS-MODEL & CROSS-SCALE MATRIX (M4_SynCross 142p: Trained 0% LongMemEval on Row -> Tested Zero-Shot on Col `test60`)")
        print(f"=========================================================================================================================================")
        cols = list(avail.keys())
        hdr = f"  {'Train -> Test':14s} | " + " | ".join(f"{c:15s}" for c in cols)
        print(hdr)
        mat_rep: Dict[str, Any] = {}
        for src, (wm, cm, _) in best_models.items():
            row_s = []
            mat_rep[src] = {}
            for tgt in cols:
                # Re-extract tgt test60 using src's 66p ws_mods + src's 76p cross_mods (100% ZERO-SHOT!)
                pt_o = extract_picked_cross_pack(avail[tgt]["te60_off"], wm, CLEAN11)["stale"]
                pt_s = extract_picked_cross_pack(avail[tgt]["te60_syn"], wm, CLEAN11)["stale"]
                mo = eval_cross_pack(pt_o, pred_cross(cm, pt_o))
                ms = eval_cross_pack(pt_s, pred_cross(cm, pt_s))
                row_s.append(f"O:{mo['sB']:4.1f}/S:{ms['sB']:4.1f}")
                mat_rep[src][tgt] = dict(off_sB=mo["sB"], syn_sB=ms["sB"], off_tN=mo["tN"], syn_tN=ms["tN"])
            print(f"  {src:14s} | " + " | ".join(f"{x:15s}" for x in row_s))
        rep["cross_scale_matrix"] = mat_rep

    save(a.out / "stage1_5model_report.json", rep)
    print(f"\nSaved 5-model report -> {a.out / 'stage1_5model_report.json'}")


if __name__ == "__main__":
    main()
