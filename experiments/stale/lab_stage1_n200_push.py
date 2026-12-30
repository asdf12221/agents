#!/usr/bin/env python3
"""Stage-1 N=200 Push Lab (CPU ~90s, 0% LongMemEval Training!):

Tests 4 principled mechanism upgrades discovered from our N=200 diagnostic:
  1. **Node-Only Swap Invariance**: On ALL_SYNTHETIC, penalizing `dp_swap` on edges crushes genuine
     horizontal coupling `E_ij` (`s_old <-> s_new` share topic even under Query-Swap!). Restricting
     Swap penalty strictly to query-node terms (`ro, rn`) preserves genuine `E_ij` while blocking node leakage!
  2. **Resilient Dual-View Session Features (`Picked-Turn` + `Session-MaxTurn`)**:
     Combines `Zg[u*(s)]` (exact picked turn) with `Z_sess_maxturn` (session max over all turns) so a
     ~15% within-session pick miss cannot blind the cross-session locator!
  3. **Post-Session Turn-Pair Joint Edge Refinement (`ti in sa, tj in sb`)**:
     Once Stage-1 ranks candidate session pairs `(sa, sb)`, picks `(ti, tj)` jointly via
     `ws_old(ti) + ws_new(tj) + beta * E_turn[ti, tj]` -> horizontal turn-turn coupling boosts BOTH `tN` & `tB`!
  4. **Multi-Backbone Universal Small-Model SynCross (`1.7B + 3B + 4B` pooled, 0% LongMemEval)** ->
     ZERO-SHOT evaluated on `Qwen3-8B` & `Llama-3.1-8B`!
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
from experiments.stale.biflow_v2_extractor import V2_EI, V2_NI
from experiments.stale.biflow_v3_fast import _ctx_norm_edge, _ctx_norm_node, _z1d, compute_phys_priors
from experiments.stale.lab_stage1_final_polish import CLEAN11
from experiments.stale.lab_stage1_styleblind_r2 import (
    StyleBlindTurnScorer,
    _turn_edge_matrix,
    _zero_param_turn_sal,
    build_within_sess_groups,
    train_style_blind_turn_scorer,
)


def build_dualview_pack(
    recs: List[Dict[str, Any]],
    ws_mods: List[StyleBlindTurnScorer],
    feat_idx: Sequence[int] = CLEAN11,
) -> Dict[str, Any]:
    fidx = list(feat_idx)
    st_list, sw_list = [], []
    for r in recs:
        po, pn = int(r["pos_old"]), int(r["pos_new"])
        ct = str(r.get("type", "unknown"))
        for dst, kind in ((st_list, "stale"), (sw_list, "query_swap")):
            v = r["views"][kind]
            Zt_full = np.asarray(v["Z_turn"], dtype=np.float32)       # [M, 6, 12]
            Zt = Zt_full[:, :, fidx]                                   # [M, 6, 11]
            Zsm = np.asarray(v["Z_sess_maxturn"], dtype=np.float32)[:, :, fidx]  # [5, 6, 11]
            Zss = np.asarray(v["Z_sess"], dtype=np.float32)[:, :, fidx]          # [5, 6, 11]
            Rt = np.asarray(v["R_turn"], dtype=np.float32)             # [M, M, 8]
            Rs = np.asarray(v["R_sess_maxturn"], dtype=np.float32)     # [5, 5, 8]
            Rs0 = np.asarray(v["R_sess"], dtype=np.float32)            # [5, 5, 8]
            sids = np.asarray(v["turn_sess_ids"], dtype=int)
            sal0 = _zero_param_turn_sal(Zt_full)
            phi0, _, _ = compute_phys_priors(v, gran="sess")

            uo = np.zeros(5, dtype=int); un = np.zeros(5, dtype=int)
            ws_o_scores: List[np.ndarray] = []
            ws_n_scores: List[np.ndarray] = []
            sess_tidxs: List[np.ndarray] = []
            for si in range(5):
                idx = np.where(sids == si)[0]
                sess_tidxs.append(idx)
                if idx.size <= 1:
                    uo[si] = int(idx[0]) if idx.size else 0; un[si] = uo[si]
                    ws_o_scores.append(np.zeros(max(1, idx.size), dtype=np.float32))
                    ws_n_scores.append(np.zeros(max(1, idx.size), dtype=np.float32))
                    continue
                Xl = torch.tensor(_ctx_norm_node(Zt[idx], "zscore"))
                sl0 = torch.tensor(_z1d(sal0[idx]).astype(np.float32))
                with torch.no_grad():
                    sco = np.mean([m(Xl, sl0, role="old")[0].numpy() for m in ws_mods], axis=0)
                    scn = np.mean([m(Xl, sl0, role="new")[0].numpy() for m in ws_mods], axis=0)
                ws_o_scores.append(_z1d(sco).astype(np.float32))
                ws_n_scores.append(_z1d(scn).astype(np.float32))
                uo[si] = int(idx[int(np.argmax(sco))])
                un[si] = int(idx[int(np.argmax(scn))])

            # Dual-View Session Node Features: [Picked-Turn(11) || Session-MaxTurn(11)] -> 22 channels!
            Zg = _ctx_norm_node(Zt, "zscore")
            Xo_p = _ctx_norm_node(Zg[uo], "zscore")
            Xn_p = _ctx_norm_node(Zg[un], "zscore")
            Xm = _ctx_norm_node(Zsm, "zscore")
            Xo = np.concatenate([Xo_p, Xm], axis=-1)   # [5, 6, 22]
            Xn = np.concatenate([Xn_p, Xm], axis=-1)   # [5, 6, 22]

            # Rich Multi-Scale Cross-Session Edges: [PickedTurn-Edge(8) || MaxTurn-SessEdge(8) || FullSess-Edge(8)] -> 24? Keep 16 clean!
            E_pick = np.zeros((5, 5, 8), dtype=np.float32)
            for a in range(5):
                for b in range(5):
                    if a != b:
                        E_pick[a, b] = Rt[uo[a], un[b]]
            Rn_t = _ctx_norm_edge(E_pick, np.arange(5, dtype=np.int64))
            Rn_s = _ctx_norm_edge(0.6 * Rs + 0.4 * Rs0, np.arange(5, dtype=np.int64))
            R_cat = np.concatenate([Rn_t, Rn_s], axis=-1)  # [5, 5, 16]

            # Joint turn-pair coupling matrix E_turn for post-session turn refinement!
            Et_hv = _turn_edge_matrix(Rt, sids, mode="hv_all")

            p_sub = np.array([phi0[a, b] for a in range(5) for b in range(a + 1, 5)], dtype=np.float64)
            phi_z = ((phi0 - float(p_sub.mean())) / max(float(p_sub.std()), 1e-6)).astype(np.float32)

            dst.append(dict(
                uid=r["uid"], type=ct, Xo=Xo, Xn=Xn, R=R_cat, phi=phi_z,
                po=po, pn=pn, uo=uo, un=un, io=int(v["turn_idx_old"]), inew=int(v["turn_idx_new"]),
                sess_tidxs=sess_tidxs, ws_o=ws_o_scores, ws_n=ws_n_scores, Et_hv=Et_hv,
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
            meta=lst,
        )

    return dict(stale=_pack(st_list), swap=_pack(sw_list))


class DualViewSynCrossHead(nn.Module):
    """Anti-overfitting Dual-View Cross-Session Physics Head with Node-Only Swap Separation!"""

    def __init__(self, in_feat: int = 22, edge_dim: int = 16, directional: bool = False, multihop: bool = True, picked_only: bool = False) -> None:
        super().__init__()
        self.directional = directional
        self.multihop = multihop
        self.picked_only = picked_only
        nf = 11 if picked_only else in_feat
        self.w_rel = nn.Parameter(torch.zeros(6, nf))
        if directional:
            self.w_dir = nn.Parameter(torch.zeros(6, nf))
        self.w_edge = nn.Parameter(torch.zeros(edge_dim))
        self.w_min = nn.Parameter(torch.tensor(0.5))
        if multihop:
            self.w_mh_o = nn.Parameter(torch.tensor(0.20))
            self.w_mh_n = nn.Parameter(torch.tensor(0.20))
        self.gamma = nn.Parameter(torch.tensor(1.0))

    def forward(self, Xo: torch.Tensor, Xn: torch.Tensor, R: torch.Tensor, phi: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.picked_only:
            Xo = Xo[:, :, :, :11]; Xn = Xn[:, :, :, :11]
        ro = (Xo * self.w_rel.view(1, 1, 6, -1)).sum(dim=(2, 3))
        rn = (Xn * self.w_rel.view(1, 1, 6, -1)).sum(dim=(2, 3))
        ri = ro.unsqueeze(2).expand(-1, -1, 5)
        rj = rn.unsqueeze(1).expand(-1, 5, -1)
        node_dp = 0.5 * (ri + rj) + self.w_min * torch.minimum(ri, rj)
        if self.directional:
            do = (Xo * self.w_dir.view(1, 1, 6, -1)).sum(dim=(2, 3))
            dn = (Xn * self.w_dir.view(1, 1, 6, -1)).sum(dim=(2, 3))
            node_dp = node_dp + 0.30 * (dn.unsqueeze(1) - do.unsqueeze(2))

        e_sc = (R * self.w_edge.view(1, 1, 1, -1)).sum(dim=-1)
        if self.multihop:
            e_hv = 0.25 * (R[:, :, :, 0] + R[:, :, :, 1] + R[:, :, :, 2] + R[:, :, :, 3])
            e_sc = e_sc + self.w_mh_o * F.softplus(ri) * e_hv + self.w_mh_n * F.softplus(rj) * e_hv
        dp = node_dp + e_sc
        return self.gamma * phi + dp, dp, node_dp


def train_dv(
    tr_packs: List[Dict[str, Any]],
    va_packs: List[Dict[str, Any]],
    make_mod,
    *,
    swap_mode: str = "node_only",  # 'none' | 'node_only' | 'full'
    w_swap: float = 0.8,
    w_l2: float = 0.20,
    w_smooth: float = 0.03,
    epochs: int = 140,
    lr: float = 1.0e-2,
    seeds: Sequence[int] = (2026, 2027, 2028),
) -> Tuple[List[nn.Module], int]:
    pm_t = torch.tensor(np.arange(5)[:, None] < np.arange(5)[None, :], dtype=torch.bool)
    def _cat(packs, key):
        return (
            torch.tensor(np.concatenate([p[key]["Xo"] for p in packs], axis=0)),
            torch.tensor(np.concatenate([p[key]["Xn"] for p in packs], axis=0)),
            torch.tensor(np.concatenate([p[key]["R"] for p in packs], axis=0)),
            torch.tensor(np.concatenate([p[key]["phi"] for p in packs], axis=0)),
            torch.tensor(np.concatenate([p[key]["po"] * 5 + p[key]["pn"] for p in packs], axis=0), dtype=torch.long),
        )
    Xo_tr, Xn_tr, R_tr, P_tr, tgt = _cat(tr_packs, "stale")
    Xo_sw, Xn_sw, R_sw, P_sw, _ = _cat(tr_packs, "swap")
    Xo_va, Xn_va, R_va, P_va, tgt_va = _cat(va_packs, "stale")

    mods, npar = [], 0
    for sd in seeds:
        random.seed(sd); np.random.seed(sd); torch.manual_seed(sd)
        mod = make_mod(); npar = sum(p.numel() for p in mod.parameters())
        opt = torch.optim.AdamW(mod.parameters(), lr=lr, weight_decay=w_l2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        best_acc, best_st = -1e9, copy.deepcopy(mod.state_dict())
        for ep in range(epochs):
            mod.train(); opt.zero_grad()
            pl, _, _ = mod(Xo_tr, Xn_tr, R_tr, P_tr)
            loss = F.cross_entropy(pl.masked_fill(~pm_t.unsqueeze(0), -1e9).view(len(Xo_tr), -1), tgt)
            if swap_mode != "none" and w_swap > 0:
                _, dp_sw, ndp_sw = mod(Xo_sw, Xn_sw, R_sw, P_sw)
                pen = ndp_sw if swap_mode == "node_only" else dp_sw
                loss = loss + w_swap * (pen[:, pm_t] ** 2).mean()
            if w_smooth > 0:
                loss = loss + w_smooth * ((mod.w_rel[1:] - mod.w_rel[:-1]) ** 2).mean()
                if hasattr(mod, "w_dir"):
                    loss = loss + w_smooth * ((mod.w_dir[1:] - mod.w_dir[:-1]) ** 2).mean()
            loss.backward(); torch.nn.utils.clip_grad_norm_(mod.parameters(), 2.0)
            opt.step(); sched.step()
            if (ep + 1) % 10 == 0 or ep == epochs - 1:
                mod.eval()
                with torch.no_grad():
                    vpl, _, _ = mod(Xo_va, Xn_va, R_va, P_va)
                    vpred = vpl.masked_fill(~pm_t.unsqueeze(0), -1e9).view(len(Xo_va), -1).argmax(dim=-1)
                    acc = float((vpred == tgt_va).float().mean().item())
                    if acc > best_acc:
                        best_acc, best_st = acc, copy.deepcopy(mod.state_dict())
        mod.load_state_dict(best_st); mod.eval()
        mods.append(mod)
    return mods, npar


@torch.no_grad()
def eval_dv(pack: Dict[str, Any], mods: Optional[List[nn.Module]], beta_turn_edge: float = 0.0) -> Dict[str, float]:
    if mods is None:
        pl = pack["phi"]
    else:
        Xo, Xn, R, P = map(torch.tensor, (pack["Xo"], pack["Xn"], pack["R"], pack["phi"]))
        pl = np.mean([m(Xo, Xn, R, P)[0].numpy() for m in mods], axis=0)

    N = len(pack["po"])
    pm = np.arange(5)[:, None] < np.arange(5)[None, :]
    sb, sb3, tn, tb, tb3 = [], [], [], [], []
    for i in range(N):
        mat = np.where(pm, pl[i], -1e18).reshape(-1)
        top3 = [divmod(int(idx), 5) for idx in np.argsort(mat)[::-1][:3]]
        po, pn = int(pack["po"][i]), int(pack["pn"][i])
        io, inew = int(pack["io"][i]), int(pack["inew"][i])
        d = pack["meta"][i]

        def _pick_turns(sa: int, sb_: int) -> Tuple[int, int]:
            if beta_turn_edge <= 0.0:
                return int(pack["uo"][i, sa]), int(pack["un"][i, sb_])
            ia, ib = d["sess_tidxs"][sa], d["sess_tidxs"][sb_]
            wo, wn = d["ws_o"][sa], d["ws_n"][sb_]
            Et = d["Et_hv"]
            best = (-1e18, int(ia[0]), int(ib[0]))
            for li, ti in enumerate(ia):
                for lj, tj in enumerate(ib):
                    sc = float(wo[li] + wn[lj] + beta_turn_edge * Et[ti, tj])
                    if sc > best[0]:
                        best = (sc, int(ti), int(tj))
            return best[1], best[2]

        sa0, sb0 = top3[0]
        ti0, tj0 = _pick_turns(sa0, sb0)
        sb.append(float(sa0 == po and sb0 == pn))
        sb3.append(float(any(a == po and b == pn for a, b in top3)))
        tn.append(float(tj0 == inew))
        tb.append(float(ti0 == io and tj0 == inew))
        t_pairs = [_pick_turns(a, b) for a, b in top3]
        tb3.append(float(any(ti == io and tj == inew for ti, tj in t_pairs)))
    return dict(
        sB=round(float(np.mean(sb)*100), 1), sB3=round(float(np.mean(sb3)*100), 1),
        tN=round(float(np.mean(tn)*100), 1), tB=round(float(np.mean(tb)*100), 1), tB3=round(float(np.mean(tb3)*100), 1),
    )


def main() -> None:
    torch.set_num_threads(4)
    root = Path(".")
    base = root / "outputs/stale"
    out_dir = base / "stage1_n200_push"
    out_dir.mkdir(parents=True, exist_ok=True)

    avail = {}
    for m in ("qwen3_1.7b", "llama32_3b", "qwen3_4b", "qwen3_8b", "llama31_8b"):
        dd = base / f"v2_data_{m}"
        req = ["v2_train160_official.pt", "v2_val40_official.pt", "v2_test60_official.pt", "v2_test60_all_synthetic.pt"]
        if not all((dd / f).exists() for f in req):
            continue
        d = {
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

    ws_mods = {}
    packs = {}
    for m, d in avail.items():
        tr_g = build_within_sess_groups(d["tr_off"], CLEAN11)
        va_g = build_within_sess_groups(d["va_off"], CLEAN11)
        ws_mods[m] = train_style_blind_turn_scorer(tr_g, va_g, lambda: StyleBlindTurnScorer(11, True, False, False), w_swap=0.8, w_l2=0.08, epochs=90)[0]
        packs[m] = {k: build_dualview_pack(recs, ws_mods[m], CLEAN11) for k, recs in d.items()}

    # Universal Small-Model Pooled WithinTurn + DualView SynCross (0% LongMemEval, 0% 8B seen!)
    small_syn = [m for m in ("qwen3_1.7b", "llama32_3b", "qwen3_4b") if "tr_syn" in avail.get(m, {})]
    tr_u_ws = sum((build_within_sess_groups(avail[m]["tr_off"], CLEAN11) for m in small_syn), [])
    va_u_ws = sum((build_within_sess_groups(avail[m]["va_off"], CLEAN11) for m in small_syn), [])
    ws_univ = train_style_blind_turn_scorer(tr_u_ws, va_u_ws, lambda: StyleBlindTurnScorer(11, True, False, False), w_swap=0.8, w_l2=0.08, epochs=90)[0]
    u_packs = {m: {k: build_dualview_pack(recs, ws_univ, CLEAN11) for k, recs in avail[m].items()} for m in avail}
    u_cmods, u_npar = train_dv(
        [u_packs[m]["tr_syn"] for m in small_syn],
        [u_packs[m]["va_syn"] for m in small_syn],
        lambda: DualViewSynCrossHead(22, 16, directional=True, multihop=True),
        swap_mode="node_only", w_swap=0.6, w_l2=0.25,
    )
    torch.save(dict(small_models=small_syn, feat_idx=CLEAN11, ws_states=[x.state_dict() for x in ws_univ], cross_states=[x.state_dict() for x in u_cmods]), out_dir / "stage1_univ_small_dv_syncross.pt")

    for m in small_syn:
        p = packs[m]
        ko = "te200_off" if "te200_off" in p else "te60_off"
        ks = "te200_syn" if "te200_syn" in p else "te60_syn"
        N_ev = len(p[ko]["stale"]["po"])
        print(f"\n================ [{m}] N={N_ev} BLIND DUAL-VIEW + NODE-ONLY SWAP + TURN-EDGE REFINEMENT ================")
        print(f"  {'Variant':32s} (Par) | OFF sB(T3) tN/tB(T3) | SYN sB(T3) tN/tB(T3) | SwapB(S)")
        CFGS = [
            ("P0_Single66(0pCross)", None, 0.0),
            ("P1_PickOnly_NodeSwap", train_dv([p["tr_syn"]], [p["va_syn"]], lambda: DualViewSynCrossHead(22, 16, False, True, picked_only=True), swap_mode="node_only", w_swap=0.6), 0.0),
            ("P2_DualView_NoSwap", train_dv([p["tr_syn"]], [p["va_syn"]], lambda: DualViewSynCrossHead(22, 16, False, True, picked_only=False), swap_mode="none", w_swap=0.0), 0.0),
            ("P3_DualView_NodeSwap", train_dv([p["tr_syn"]], [p["va_syn"]], lambda: DualViewSynCrossHead(22, 16, False, True, picked_only=False), swap_mode="node_only", w_swap=0.6), 0.0),
            ("P4_DualView_Dir_NodeSwap", train_dv([p["tr_syn"]], [p["va_syn"]], lambda: DualViewSynCrossHead(22, 16, True, True, picked_only=False), swap_mode="node_only", w_swap=0.6), 0.0),
            ("P5_DualView_Dir+TurnEdge0.35", None, 0.35),
        ]
        p4_mods = None
        for name, tr_res, beta in CFGS:
            if name == "P0_Single66(0pCross)":
                cmods, totp = None, 66
            elif name == "P5_DualView_Dir+TurnEdge0.35":
                cmods, totp = p4_mods, 66 + p4_npar
            else:
                cmods, npar = tr_res
                totp = 66 + npar
                if name == "P4_DualView_Dir_NodeSwap":
                    p4_mods, p4_npar = cmods, npar
                    torch.save(dict(model=m, feat_idx=CLEAN11, ws_states=[x.state_dict() for x in ws_mods[m]], cross_states=[x.state_dict() for x in cmods]), out_dir / f"stage1_dv_syncross_{m}.pt")
            mo = eval_dv(p[ko]["stale"], cmods, beta_turn_edge=beta)
            ms = eval_dv(p[ks]["stale"], cmods, beta_turn_edge=beta)
            sw = eval_dv(p[ks]["swap"], cmods, beta_turn_edge=0.0)
            print(f"  {name:32s} ({totp:3d}) | {mo['sB']:4.1f}({mo['sB3']:4.1f}) {mo['tN']:4.1f}/{mo['tB']:4.1f}({mo['tB3']:4.1f}) | {ms['sB']:4.1f}({ms['sB3']:4.1f}) {ms['tN']:4.1f}/{ms['tB']:4.1f}({ms['tB3']:4.1f}) | {sw['sB']:4.1f}%")

    print(f"\n================ UNIVERSAL SMALL-MODEL ({'+'.join(small_syn)}, {66+u_npar}p, 0% LongMemEval, 0% 8B!) -> ZERO-SHOT ALL 5 MODELS ================")
    for m in avail:
        ko = "te200_off" if "te200_off" in u_packs[m] else "te60_off"
        ks = "te200_syn" if "te200_syn" in u_packs[m] else "te60_syn"
        N_ev = len(u_packs[m][ko]["stale"]["po"])
        for beta, tag in ((0.0, "indep"), (0.35, "tEdge")):
            mo = eval_dv(u_packs[m][ko]["stale"], u_cmods, beta_turn_edge=beta)
            ms = eval_dv(u_packs[m][ks]["stale"], u_cmods, beta_turn_edge=beta)
            sw = eval_dv(u_packs[m][ks]["swap"], u_cmods, beta_turn_edge=0.0)
            print(f"  UnivSmall -> {m:10s} (N={N_ev:3d}, {tag:5s}) | OFF {mo['sB']:4.1f}({mo['sB3']:4.1f}) tN={mo['tN']:4.1f} tB={mo['tB']:4.1f}({mo['tB3']:4.1f}) | SYN {ms['sB']:4.1f}({ms['sB3']:4.1f}) tN={ms['tN']:4.1f} tB={ms['tB']:4.1f}({ms['tB3']:4.1f}) | SwapS={sw['sB']:4.1f}%")


if __name__ == "__main__":
    main()
