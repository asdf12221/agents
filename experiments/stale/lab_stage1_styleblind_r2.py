#!/usr/bin/env python3
"""Stage 1 Round-2: 100% Style-Blind Bottom-Up Turn-to-Session Locator + Mechanism Weight Audit.

Core First-Principles Discovery from Round 1:
  - Training ANY session-level locator directly against LongMemEval distractors leaks corpus style
    (even a 238-param linear model `L6_NoSwap` hit 100% Official / 46.7% ALL_SYNTH!).
  - In stark contrast, `WithinTurn (73 params)` — trained STRICTLY to rank sibling turns INSIDE the
    EXACT SAME synthetic session (0.00% LongMemEval exposure!) — jumped Within-Session New Turn accuracy
    from 41.7% -> 81.7% (+40.0 pp!) on 100% ALL_SYNTHETIC Llama and 55.0% -> 81.7% (+26.7 pp!) on Qwen,
    scoring HIGHER on ALL_SYNTHETIC than on Official (literally ZERO / negative overfitting!).

Round 2 Hypothesis (Bottom-Up Style-Blind Architecture):
  1. Audit the exact 6x12 learned weights of `WithinTurn` (Llama vs Qwen) AND per-feature Official-Swap leakage.
  2. Train a 100% STYLE-BLIND turn scorer `f_turn(Z_turn)` STRICTLY within-session (NEVER seeing a single
     LongMemEval distractor during training!).
  3. Apply `f_turn` BOTTOM-UP across ALL 5 sessions + turn-to-turn cross-session coupling `R_turn[u_i, u_j]`:
     - Because `f_turn` has 0% LongMemEval exposure, it CANNOT overfit corpus style!
     - Because `u*(s) = argmax_{u in s} f_turn(u)` is ~82% accurate (vs ~45% for 0-param), `R_turn[u*(s_a), u*(s_b)]`
       measures exact fact-to-fact horizontal coupling instead of noisy distractor turns!
  4. Also test:
     - Style-Blind Multi-Turn Joint Pair Scoring `P(u_i, u_j) = f(u_i) + f(u_j) + w_min*min(f(u_i), f(u_j)) + w_e*E_turn[u_i, u_j]`
     - Query-Purified Feature Subsets + Universal Cross-Family Weight Transfer (`Qwen <-> Llama`)
     - Top-1 / Top-2 / Top-3 Recall across ALL 4 regimes (for optional Stage-2 Training-Free Self-Audit Top-K!)
     - Stage-2 `G1` (0-extra-forward Training-Free Bimodality Gate) AUROC on Official + ALL_SYNTH!
"""
from __future__ import annotations

import argparse
import copy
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
from experiments.stale.biflow_v3_fast import _ctx_norm_node, _z1d
from experiments.stale.judge_stale import auroc

# Feature channel subsets
ALL12 = list(range(12))
QPURE6 = [0, 1, 2, 3, 4, 5]           # Pure query-content alignment & sharp attention (k=2..7)
QPURE8 = [0, 1, 2, 3, 4, 5, 6, 8]     # + final_top4_mass + write_to_q (all query-conditioned!)
NO_STYLE_10 = [0, 1, 2, 3, 4, 5, 6, 8, 10, 11]  # Drop write_to_res(7) & cos_w_mlp(9) if style-confounded


def _zero_param_turn_sal(Zt: np.ndarray) -> np.ndarray:
    h_ctr = Zt[:, 2:6, V2_NI["qtok_mean_h_ctr"]].mean(axis=1)
    h_max = Zt[:, 2:6, V2_NI["qtok_maxsim_h_ctr"]].mean(axis=1)
    v_max = Zt[:, 1:5, V2_NI["qtok_maxsim_v_ctr"]].mean(axis=1)
    qk = Zt[:, 1:4, V2_NI["qtok_sharp_qk"]].mean(axis=1)
    at = Zt[:, 1:4, V2_NI["qtok_sharp_attn"]].mean(axis=1)
    return (0.40 * _z1d(h_ctr) + 0.20 * _z1d(h_max) + 0.15 * _z1d(v_max) + 0.15 * _z1d(qk) + 0.10 * _z1d(at)).astype(np.float32)


def _turn_edge_matrix(Rt: np.ndarray, sids: np.ndarray, mode: str = "hv_all") -> np.ndarray:
    """Zero-parameter centered cross-session turn-to-turn coupling matrix `[M, M]`."""
    if mode == "hv_all":
        E = 0.25 * (
            Rt[:, :, V2_EI["pair_mean_h_ctr_mid"]] + Rt[:, :, V2_EI["pair_mean_h_ctr_late"]]
            + Rt[:, :, V2_EI["pair_mean_v_ctr_mid"]] + Rt[:, :, V2_EI["pair_mean_v_ctr_late"]]
        )
    elif mode == "hv_plus_w":
        E = 0.20 * (
            Rt[:, :, V2_EI["pair_mean_h_ctr_mid"]] + Rt[:, :, V2_EI["pair_mean_h_ctr_late"]]
            + Rt[:, :, V2_EI["pair_mean_v_ctr_mid"]] + Rt[:, :, V2_EI["pair_mean_v_ctr_late"]]
        ) + 0.20 * Rt[:, :, V2_EI["pair_cos_w_midlate"]]
    elif mode == "w_only":
        E = Rt[:, :, V2_EI["pair_cos_w_midlate"]].copy()
    else:
        raise ValueError(mode)
    cross = sids[:, None] != sids[None, :]
    vals = E[cross]
    mu = float(vals.mean()) if vals.size else 0.0
    sd = max(float(vals.std()), 1e-6) if vals.size else 1.0
    return ((E - mu) / sd).astype(np.float32)


def _sess_edge_matrix(v: Dict[str, Any]) -> np.ndarray:
    rs = v["R_sess_maxturn"]
    E = 0.25 * (
        rs[:, :, V2_EI["pair_mean_h_ctr_mid"]] + rs[:, :, V2_EI["pair_mean_h_ctr_late"]]
        + rs[:, :, V2_EI["pair_mean_v_ctr_mid"]] + rs[:, :, V2_EI["pair_mean_v_ctr_late"]]
    )
    off = E[np.triu_indices(5, 1)]
    return ((E - float(off.mean())) / (float(off.std()) + 1e-6)).astype(np.float32)


def audit_feature_leakage(recs_off: List[Dict[str, Any]], recs_syn: List[Dict[str, Any]], model_name: str) -> None:
    """Diagnose EXACTLY which session features leak LongMemEval-vs-STALE style under Query-Swap!"""
    print(f"\n  [STYLE-LEAKAGE AUDIT: {model_name}] Session-level Swap AUC (>55% on Official = CORPUS STYLE LEAKAGE!)")
    print(f"    {'Feature':20s} | Off-Real | Off-Swap (Leak!) | Syn-Real | Syn-Swap | WithinSess-Real (Off/Syn)")
    for fi, fn in enumerate(V2_NODE_FEATS):
        # Measure max-over-depth session AUC on Official Real/Swap vs ALL_SYNTH Real/Swap
        def _sess_auc(recs, view_k):
            best_a = 50.0
            for k in range(6):
                ys, ss = [], []
                for r in recs:
                    v = r["views"][view_k]
                    po, pn = r["pos_old"], r["pos_new"]
                    vals = _z1d(v["Z_sess_maxturn"][:, k, fi])
                    for s in range(5):
                        ys.append(1 if (s == po or s == pn) else 0)
                        ss.append(float(vals[s]))
                a = auroc(ys, ss) * 100.0
                if abs(a - 50.0) > abs(best_a - 50.0):
                    best_a = a
            return best_a

        def _ws_auc(recs):
            best_a = 50.0
            for k in range(6):
                ys, ss = [], []
                for r in recs:
                    v = r["views"]["stale"]
                    sids = np.asarray(v["turn_sess_ids"], dtype=int)
                    for s_t, t_gt in ((r["pos_old"], v["turn_idx_old"]), (r["pos_new"], v["turn_idx_new"])):
                        idxs = np.where(sids == s_t)[0]
                        if t_gt in idxs and len(idxs) >= 2:
                            loc = _z1d(v["Z_turn"][idxs, k, fi])
                            for jl, u in enumerate(idxs):
                                ys.append(1 if u == t_gt else 0)
                                ss.append(float(loc[jl]))
                a = auroc(ys, ss) * 100.0
                if abs(a - 50.0) > abs(best_a - 50.0):
                    best_a = a
            return best_a

        print(
            f"    {fn:20s} |  {_sess_auc(recs_off, 'stale'):5.1f}%  |     {_sess_auc(recs_off, 'query_swap'):5.1f}%       "
            f"|  {_sess_auc(recs_syn, 'stale'):5.1f}%  |  {_sess_auc(recs_syn, 'query_swap'):5.1f}%  "
            f"|  {_ws_auc(recs_off):5.1f}% / {_ws_auc(recs_syn):5.1f}%"
        )


def build_within_sess_groups(recs: List[Dict[str, Any]], feat_idx: Sequence[int], norm_scope: str = "within") -> List[Dict[str, Any]]:
    """Build 100% style-blind within-session turn ranking groups (NEVER touches any LongMemEval distractor!).

    norm_scope:
      - 'within' : z-score strictly within the turns of that single session (pure local)
      - 'both'   : concat within-session z-score AND global z-score? NO — global on Official mixes LongMemEval!
                   So strictly 'within' guarantees 0.00% LongMemEval exposure!
      - 'raw_ctr': subtract session mean only (preserves relative depth/channel scale)
    """
    fidx = list(feat_idx)
    out = []
    for r in recs:
        po, pn = int(r["pos_old"]), int(r["pos_new"])
        st = r["views"]["stale"]
        sw = r["views"]["query_swap"]
        Zt = np.asarray(st["Z_turn"], dtype=np.float32)[:, :, fidx]
        Zsw = np.asarray(sw["Z_turn"], dtype=np.float32)[:, :, fidx]
        sids = np.asarray(st["turn_sess_ids"], dtype=int)
        io, inew = int(st["turn_idx_old"]), int(st["turn_idx_new"])
        sal0_all = _zero_param_turn_sal(np.asarray(st["Z_turn"], dtype=np.float32))
        for role, s_tgt, t_gt in (("old", po, io), ("new", pn, inew)):
            idxs = np.where(sids == s_tgt)[0]
            if t_gt not in idxs or len(idxs) < 2:
                continue
            loc_gt = int(np.where(idxs == t_gt)[0][0])
            if norm_scope == "within":
                X = _ctx_norm_node(Zt[idxs], "zscore")
                X_sw = _ctx_norm_node(Zsw[idxs], "zscore")
            elif norm_scope == "mad":
                X = _ctx_norm_node(Zt[idxs], "mad")
                X_sw = _ctx_norm_node(Zsw[idxs], "mad")
            else:
                raise ValueError(norm_scope)
            sal0 = _z1d(sal0_all[idxs]).astype(np.float32)
            out.append(dict(uid=r["uid"], role=role, X=X, X_sw=X_sw, sal0=sal0, gt=loc_gt))
    return out


class StyleBlindTurnScorer(nn.Module):
    """Ultra-compact 100% Style-Blind Turn Physics Scorer (12 to 145 params!).

    Trained STRICTLY on sibling turns inside the SAME STALE session -> 0.00% LongMemEval style exposure!
    Applied BOTH within-session AND globally across all 5 sessions!
    """

    def __init__(
        self,
        n_feat: int,
        depth_specific: bool = True,
        asym_role: bool = False,
        use_sal0_res: bool = True,
        use_mlp: bool = False,
    ) -> None:
        super().__init__()
        self.n_feat = n_feat
        self.depth_specific = depth_specific
        self.asym_role = asym_role
        self.use_sal0_res = use_sal0_res
        self.use_mlp = use_mlp
        d_k = 6 if depth_specific else 1
        if use_mlp:
            # Tiny 1D-depth MLP (~450 params)
            self.net = nn.Sequential(
                nn.Linear(n_feat * 6, 8),
                nn.GELU(),
                nn.Dropout(0.30),
                nn.Linear(8, 2 if asym_role else 1),
            )
        else:
            self.w_shared = nn.Parameter(torch.zeros(d_k, n_feat))
            if asym_role:
                self.w_diff = nn.Parameter(torch.zeros(d_k, n_feat))  # New - Old residual!
        self.gamma = nn.Parameter(torch.tensor(1.0 if use_sal0_res else 0.0))

    def score_raw(self, X: torch.Tensor, role: str = "shared") -> torch.Tensor:
        # X: [M, 6, F]
        if self.use_mlp:
            out = self.net(X.reshape(X.size(0), -1))
            if self.asym_role:
                return out[:, 1] if role == "new" else out[:, 0]
            return out[:, 0]
        if self.depth_specific:
            s_base = (X * self.w_shared.unsqueeze(0)).sum(dim=(1, 2))
            if self.asym_role and role in ("old", "new"):
                d = (X * self.w_diff.unsqueeze(0)).sum(dim=(1, 2))
                return s_base + (0.5 * d if role == "new" else -0.5 * d)
            return s_base
        Xm = X[:, 1:5, :].mean(dim=1)
        s_base = (Xm * self.w_shared).sum(dim=-1)
        if self.asym_role and role in ("old", "new"):
            d = (Xm * self.w_diff).sum(dim=-1)
            return s_base + (0.5 * d if role == "new" else -0.5 * d)
        return s_base

    def forward(self, X: torch.Tensor, sal0: torch.Tensor, role: str = "shared") -> Tuple[torch.Tensor, torch.Tensor]:
        dp = self.score_raw(X, role=role)
        if self.use_sal0_res:
            return self.gamma * sal0 + dp, dp
        return dp, dp


def train_style_blind_turn_scorer(
    tr_groups: List[Dict[str, Any]],
    va_groups: List[Dict[str, Any]],
    make_mod,
    *,
    w_swap: float = 0.8,
    w_l2: float = 0.08,
    w_smooth: float = 0.02,
    lr: float = 1.5e-2,
    epochs: int = 90,
    seeds: Sequence[int] = (2026, 2027, 2028),
) -> Tuple[List[StyleBlindTurnScorer], float, int]:
    mods: List[StyleBlindTurnScorer] = []
    va_scores = []
    n_params = 0
    for sd in seeds:
        torch.manual_seed(sd); np.random.seed(sd)
        mod = make_mod()
        n_params = sum(p.numel() for p in mod.parameters())
        opt = torch.optim.AdamW(mod.parameters(), lr=lr, weight_decay=w_l2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        best_acc, best_st = -1e9, copy.deepcopy(mod.state_dict())
        for ep in range(epochs):
            mod.train()
            opt.zero_grad()
            loss = torch.tensor(0.0)
            for g in tr_groups:
                X = torch.tensor(g["X"]); sal0 = torch.tensor(g["sal0"])
                logits, _ = mod(X, sal0, role=g["role"])
                loss = loss + F.cross_entropy(logits.unsqueeze(0), torch.tensor([g["gt"]]))
                if w_swap > 0.0:
                    _, dp_sw = mod(torch.tensor(g["X_sw"]), torch.zeros_like(sal0), role=g["role"])
                    loss = loss + w_swap * (dp_sw ** 2).mean()
            loss = loss / len(tr_groups)
            # Gentle depth smoothness regularization to prevent overfitting single noisy layer!
            if w_smooth > 0.0 and hasattr(mod, "w_shared") and mod.w_shared.size(0) > 1:
                loss = loss + w_smooth * ((mod.w_shared[1:] - mod.w_shared[:-1]) ** 2).mean()
                if hasattr(mod, "w_diff"):
                    loss = loss + w_smooth * ((mod.w_diff[1:] - mod.w_diff[:-1]) ** 2).mean()
            loss.backward()
            opt.step()
            sched.step()
            if (ep + 1) % 9 == 0 or (ep + 1) == epochs:
                mod.eval()
                with torch.no_grad():
                    ok = []
                    for g in va_groups:
                        sc, _ = mod(torch.tensor(g["X"]), torch.tensor(g["sal0"]), role=g["role"])
                        ok.append(float(int(torch.argmax(sc).item()) == g["gt"]))
                    acc = float(np.mean(ok))
                    if acc > best_acc:
                        best_acc, best_st = acc, copy.deepcopy(mod.state_dict())
        mod.load_state_dict(best_st)
        mod.eval()
        mods.append(mod)
        va_scores.append(best_acc)
    return mods, float(np.mean(va_scores) * 100.0), n_params


@torch.no_grad()
def infer_bottom_up_pair(
    v: Dict[str, Any],
    mods: Optional[List[StyleBlindTurnScorer]],
    feat_idx: Sequence[int],
    *,
    agg_mode: str = "hier_turn_edge",
    edge_mode: str = "hv_all",
    w_edge: float = 0.55,
    w_min: float = 0.50,
    w_local: float = 0.35,
    norm_mode: str = "zscore",
) -> Dict[str, Any]:
    """Bottom-up Style-Blind Inference from ONE single prefill (`Z_turn`, `R_turn`):
    Returns Top-3 candidate `(s_old, s_new, t_old, t_new, score)` AND Training-Free G1 bimodality score!
    """
    Zt_full = np.asarray(v["Z_turn"], dtype=np.float32)          # [M, 6, 12]
    Zt = Zt_full[:, :, list(feat_idx)]
    Rt = np.asarray(v["R_turn"], dtype=np.float32)               # [M, M, 8]
    sids = np.asarray(v["turn_sess_ids"], dtype=int)
    M = len(sids)
    sal0_g = _zero_param_turn_sal(Zt_full)

    # 1. Global cross-context score per turn (using 100% style-blind `mods`!)
    Xg = _ctx_norm_node(Zt, norm_mode)
    if mods is None:
        g_old = _z1d(sal0_g)
        g_new = g_old.copy()
        loc_old = np.zeros(M, dtype=np.float64)
        for si in range(5):
            idx = np.where(sids == si)[0]
            if idx.size > 1:
                loc_old[idx] = _z1d(sal0_g[idx])
        loc_new = loc_old.copy()
    else:
        Xt_g = torch.tensor(Xg); sal_t = torch.tensor(sal0_g)
        go_list, gn_list = [], []
        for m in mods:
            so, _ = m(Xt_g, sal_t, role="old")
            sn, _ = m(Xt_g, sal_t, role="new")
            go_list.append(so.numpy()); gn_list.append(sn.numpy())
        g_old = _z1d(np.mean(go_list, axis=0))
        g_new = _z1d(np.mean(gn_list, axis=0))

        # Strictly within-session score per turn (EXACT training distribution!)
        loc_old = np.zeros(M, dtype=np.float64)
        loc_new = np.zeros(M, dtype=np.float64)
        for si in range(5):
            idx = np.where(sids == si)[0]
            if idx.size <= 1:
                continue
            Xl = torch.tensor(_ctx_norm_node(Zt[idx], norm_mode))
            sl0 = torch.tensor(_z1d(sal0_g[idx]).astype(np.float32))
            lo = np.mean([m(Xl, sl0, role="old")[0].numpy() for m in mods], axis=0)
            ln = np.mean([m(Xl, sl0, role="new")[0].numpy() for m in mods], axis=0)
            loc_old[idx] = _z1d(lo)
            loc_new[idx] = _z1d(ln)

    E_t = _turn_edge_matrix(Rt, sids, mode=edge_mode)
    E_s = _sess_edge_matrix(v)

    # 2. Score all 10 ordered session pairs (sa < sb) AND pick best turn pair (ti in sa, tj in sb)!
    cands = []
    if agg_mode == "hier_turn_edge":
        # Pick best turn per session using style-blind local+global score, then score pair using EXACT turn-turn edge!
        best_o = np.zeros(5, dtype=int)
        best_n = np.zeros(5, dtype=int)
        so_val = np.zeros(5, dtype=np.float64)
        sn_val = np.zeros(5, dtype=np.float64)
        for si in range(5):
            idx = np.where(sids == si)[0]
            # Use local within-session ranker (exact train dist!) to pick sharpest turn inside session si
            sc_o_in = (1.0 - w_local) * g_old[idx] + w_local * loc_old[idx]
            sc_n_in = (1.0 - w_local) * g_new[idx] + w_local * loc_new[idx]
            bo = int(idx[int(np.argmax(sc_o_in))])
            bn = int(idx[int(np.argmax(sc_n_in))])
            best_o[si] = bo; best_n[si] = bn
            so_val[si] = g_old[bo]; sn_val[si] = g_new[bn]
        so_z = _z1d(so_val); sn_z = _z1d(sn_val)
        for sa in range(5):
            for sb in range(sa + 1, 5):
                ti, tj = int(best_o[sa]), int(best_n[sb])
                e_ab = 0.5 * float(E_t[ti, tj]) + 0.5 * float(E_s[sa, sb])
                sc = float(0.5 * (so_z[sa] + sn_z[sb]) + w_min * min(so_z[sa], sn_z[sb]) + w_edge * e_ab)
                cands.append((sc, sa, sb, ti, tj))

    elif agg_mode == "joint_turn_pair":
        # Jointly optimize over ALL cross-session turn pairs (ti in sa, tj in sb)!
        # Turn-to-turn horizontal coupling E_t[ti, tj] simultaneously refines BOTH session AND turn!
        for sa in range(5):
            ia = np.where(sids == sa)[0]
            for sb in range(sa + 1, 5):
                ib = np.where(sids == sb)[0]
                best_pair = (-1e18, int(ia[0]), int(ib[0]))
                for ti in ia:
                    gi = g_old[ti] + w_local * loc_old[ti]
                    for tj in ib:
                        gj = g_new[tj] + w_local * loc_new[tj]
                        sc = float(0.5 * (gi + gj) + w_min * min(g_old[ti], g_new[tj]) + w_edge * E_t[ti, tj] + 0.25 * E_s[sa, sb])
                        if sc > best_pair[0]:
                            best_pair = (sc, int(ti), int(tj))
                cands.append((best_pair[0], sa, sb, best_pair[1], best_pair[2]))

    elif agg_mode == "joint_turn_pure_et":
        # PURE turn-level global triangle (zero E_s!)
        for sa in range(5):
            ia = np.where(sids == sa)[0]
            for sb in range(sa + 1, 5):
                ib = np.where(sids == sb)[0]
                best_pair = (-1e18, int(ia[0]), int(ib[0]))
                for ti in ia:
                    gi = g_old[ti] + w_local * loc_old[ti]
                    for tj in ib:
                        gj = g_new[tj] + w_local * loc_new[tj]
                        sc = float(0.5 * (gi + gj) + w_min * min(g_old[ti], g_new[tj]) + w_edge * E_t[ti, tj])
                        if sc > best_pair[0]:
                            best_pair = (sc, int(ti), int(tj))
                cands.append((best_pair[0], sa, sb, best_pair[1], best_pair[2]))
    else:
        raise ValueError(agg_mode)

    cands.sort(key=lambda x: x[0], reverse=True)
    # Within-session oracle diagnostic (best turn inside each session using our scorer)
    best_in_sess_o = {}
    best_in_sess_n = {}
    for si in range(5):
        idx = np.where(sids == si)[0]
        best_in_sess_o[si] = int(idx[int(np.argmax(loc_old[idx]))])
        best_in_sess_n[si] = int(idx[int(np.argmax(loc_new[idx]))])

    # Training-Free Stage-2 G1 Single-Prefill Bimodality score on Top-1 predicted turn pair (ti*, tj*)!
    _, sa0, sb0, ti0, tj0 = cands[0]
    h_raw = Zt_full[:, 2:6, V2_NI["qtok_mean_h_ctr"]].mean(axis=1)
    s_hraw = np.array([h_raw[sids == s].max() for s in range(5)], dtype=np.float64)
    med_h = float(np.median(s_hraw))
    # Raw coupling between the EXACT predicted turns (ti0, tj0)!
    e_raw_mat = 0.25 * (
        Rt[:, :, V2_EI["pair_mean_h_ctr_mid"]] + Rt[:, :, V2_EI["pair_mean_h_ctr_late"]]
        + Rt[:, :, V2_EI["pair_mean_v_ctr_mid"]] + Rt[:, :, V2_EI["pair_mean_v_ctr_late"]]
    )
    cross = sids[:, None] != sids[None, :]
    e_med = float(np.median(e_raw_mat[cross]))
    g1_min_h = float(min(h_raw[ti0], h_raw[tj0]) - med_h)
    g1_bi_turn = float(min(h_raw[ti0], h_raw[tj0]) - med_h + 0.5 * (e_raw_mat[ti0, tj0] - e_med))
    g1_top2_h = float(np.sort(s_hraw)[-2] - med_h + 0.5 * (e_raw_mat[ti0, tj0] - e_med))

    return dict(
        cands=cands[:3],
        best_in_sess_o=best_in_sess_o,
        best_in_sess_n=best_in_sess_n,
        g1_min_h=g1_min_h,
        g1_bi_turn=g1_bi_turn,
        g1_top2_h=g1_top2_h,
    )


def eval_regime(
    recs: List[Dict[str, Any]],
    mods: Optional[List[StyleBlindTurnScorer]],
    feat_idx: Sequence[int],
    **infer_kw,
) -> Dict[str, float]:
    so, sn, sb, sb_top2, sb_top3 = [], [], [], [], []
    to, tn, tb, tb_top2, tb_top3 = [], [], [], [], []
    wso, wsn = [], []
    sw_sb = []
    g1_st, g1_vc, g1_sw = [], [], []

    for r in recs:
        po, pn = int(r["pos_old"]), int(r["pos_new"])
        st = r["views"]["stale"]
        io, inew = int(st["turn_idx_old"]), int(st["turn_idx_new"])

        out = infer_bottom_up_pair(st, mods, feat_idx, **infer_kw)
        cs = out["cands"]
        _, sa, sb_, ti, tj = cs[0]
        so.append(float(sa == po)); sn.append(float(sb_ == pn)); sb.append(float(sa == po and sb_ == pn))
        to.append(float(ti == io)); tn.append(float(tj == inew)); tb.append(float(ti == io and tj == inew))
        sb_top2.append(float(any(c[1] == po and c[2] == pn for c in cs[:2])))
        sb_top3.append(float(any(c[1] == po and c[2] == pn for c in cs[:3])))
        tb_top2.append(float(any(c[3] == io and c[4] == inew for c in cs[:2])))
        tb_top3.append(float(any(c[3] == io and c[4] == inew for c in cs[:3])))
        wso.append(float(out["best_in_sess_o"][po] == io))
        wsn.append(float(out["best_in_sess_n"][pn] == inew))
        g1_st.append(out["g1_bi_turn"])

        out_vc = infer_bottom_up_pair(r["views"]["valid_ctrl"], mods, feat_idx, **infer_kw)
        g1_vc.append(out_vc["g1_bi_turn"])

        out_sw = infer_bottom_up_pair(r["views"]["query_swap"], mods, feat_idx, **infer_kw)
        sw_sb.append(float(out_sw["cands"][0][1] == po and out_sw["cands"][0][2] == pn))
        g1_sw.append(out_sw["g1_bi_turn"])

    vc_auc = auroc([1] * len(g1_st) + [0] * len(g1_vc), g1_st + g1_vc) * 100.0
    sw_auc = auroc([1] * len(g1_st) + [0] * len(g1_sw), g1_st + g1_sw) * 100.0
    return dict(
        sO=round(float(np.mean(so) * 100), 1), sN=round(float(np.mean(sn) * 100), 1),
        sB=round(float(np.mean(sb) * 100), 1), sB2=round(float(np.mean(sb_top2) * 100), 1), sB3=round(float(np.mean(sb_top3) * 100), 1),
        tO=round(float(np.mean(to) * 100), 1), tN=round(float(np.mean(tn) * 100), 1),
        tB=round(float(np.mean(tb) * 100), 1), tB2=round(float(np.mean(tb_top2) * 100), 1), tB3=round(float(np.mean(tb_top3) * 100), 1),
        wsN=round(float(np.mean(wsn) * 100), 1), wsO=round(float(np.mean(wso) * 100), 1),
        swB=round(float(np.mean(sw_sb) * 100), 1),
        g1_vc=round(vc_auc, 1), g1_sw=round(sw_auc, 1),
    )


def print_weight_interpretability(mods: List[StyleBlindTurnScorer], feat_idx: Sequence[int], tag: str) -> None:
    W = np.mean([m.w_shared.detach().numpy() for m in mods], axis=0)  # [6, F]
    gamma = float(np.mean([m.gamma.item() for m in mods]))
    print(f"\n  [MECHANISM WEIGHT HEATMAP: {tag}] (gamma={gamma:.2f}, rows=feature, cols=k=2..7):")
    hdr = "    " + f"{'Feature':20s}" + "".join(f"  k={k+2:1d}  " for k in range(6)) + " | L2norm"
    print(hdr)
    order = np.argsort(np.linalg.norm(W, axis=0))[::-1]
    for j in order[:8]:
        fn = V2_NODE_FEATS[feat_idx[j]]
        vals = "".join(f"{W[k, j]:+6.2f} " for k in range(6))
        print(f"    {fn:20s} {vals}| {np.linalg.norm(W[:, j]):5.2f}")


def run_model_lab(model_name: str, data_dir: Path, cross_dir: Path, out_dir: Path) -> None:
    torch.set_num_threads(4)
    t0 = time.time()
    tr_r = torch.load(data_dir / "v2_train160_official.pt", map_location="cpu", weights_only=False)["recs"]
    va_r = torch.load(data_dir / "v2_val40_official.pt", map_location="cpu", weights_only=False)["recs"]
    te_r = torch.load(data_dir / "v2_test60_official.pt", map_location="cpu", weights_only=False)["recs"]
    sy_r = torch.load(data_dir / "v2_test60_all_synthetic.pt", map_location="cpu", weights_only=False)["recs"]
    cr_r = torch.load(cross_dir / "v2_test60_official.pt", map_location="cpu", weights_only=False)["recs"]
    csy_r = torch.load(cross_dir / "v2_test60_all_synthetic.pt", map_location="cpu", weights_only=False)["recs"]

    print(f"\n=========================================================================================================================================")
    print(f"  STAGE-1 ROUND-2: 100% STYLE-BLIND BOTTOM-UP TURN-TO-SESSION LOCATOR (0% LongMemEval Exposure!): {model_name}")
    print(f"=========================================================================================================================================")

    # 1. Exact feature style-leakage diagnostic!
    audit_feature_leakage(te_r, sy_r, model_name)

    # 2. Train & evaluate Style-Blind Bottom-Up variants!
    print(f"\n  {'Variant':32s} (Par) | TEST SessB(T2/T3) TurnN/B(T3) | ALL_SYN SessB(T2/T3) TurnN/B(T3) | CROSS sB/tB | CR+SYN sB/tB | G1(Off/Syn)")
    rep: Dict[str, Any] = {"model": model_name, "results": {}}

    def _run_eval(name: str, npar: int, mods, fidx, **ikw):
        et = eval_regime(te_r, mods, fidx, **ikw)
        es = eval_regime(sy_r, mods, fidx, **ikw)
        ec = eval_regime(cr_r, mods, fidx, **ikw)
        ecs = eval_regime(csy_r, mods, fidx, **ikw)
        print(
            f"  {name:32s} ({npar:3d}) | {et['sB']:4.1f}({et['sB2']:4.1f}/{et['sB3']:4.1f}) {et['tN']:4.1f}/{et['tB']:4.1f}({et['tB3']:4.1f}) "
            f"| {es['sB']:4.1f}({es['sB2']:4.1f}/{es['sB3']:4.1f}) {es['tN']:4.1f}/{es['tB']:4.1f}({es['tB3']:4.1f}) "
            f"| {ec['sB']:4.1f}/{ec['tB']:4.1f}  |  {ecs['sB']:4.1f}/{ecs['tB']:4.1f}   | {et['g1_vc']:4.1f}/{es['g1_vc']:4.1f}"
        )
        rep["results"][name] = dict(params=npar, test=et, all_synth=es, cross=ec, cross_all_synth=ecs)
        return et, es, ec, ecs

    # Baseline 0-param
    _run_eval("B0_ZeroParam_HierTurnEdge", 0, None, ALL12, agg_mode="hier_turn_edge")
    _run_eval("B0_ZeroParam_JointTurnPair", 0, None, ALL12, agg_mode="joint_turn_pair")

    # Style-Blind models trained STRICTLY within-session!
    SPECS = [
        ("SB1_All12_Shared_Hier", ALL12, lambda: StyleBlindTurnScorer(12, True, False, True), dict(agg_mode="hier_turn_edge")),
        ("SB2_All12_Shared_JointPair", ALL12, lambda: StyleBlindTurnScorer(12, True, False, True), dict(agg_mode="joint_turn_pair")),
        ("SB3_All12_Shared_JointPureEt", ALL12, lambda: StyleBlindTurnScorer(12, True, False, True), dict(agg_mode="joint_turn_pure_et")),
        ("SB4_All12_AsymRole_JointPair", ALL12, lambda: StyleBlindTurnScorer(12, True, True, True), dict(agg_mode="joint_turn_pair")),
        ("SB5_QPure6_Shared_JointPair", QPURE6, lambda: StyleBlindTurnScorer(6, True, False, True), dict(agg_mode="joint_turn_pair")),
        ("SB6_QPure8_Shared_JointPair", QPURE8, lambda: StyleBlindTurnScorer(8, True, False, True), dict(agg_mode="joint_turn_pair")),
        ("SB7_NoStyle10_Shared_Joint", NO_STYLE_10, lambda: StyleBlindTurnScorer(10, True, False, True), dict(agg_mode="joint_turn_pair")),
        ("SB8_All12_NoSal0Res_Joint", ALL12, lambda: StyleBlindTurnScorer(12, True, False, False), dict(agg_mode="joint_turn_pair")),
        ("SB9_All12_Shared_HVWEdge", ALL12, lambda: StyleBlindTurnScorer(12, True, False, True), dict(agg_mode="joint_turn_pair", edge_mode="hv_plus_w")),
        ("SB10_All12_TinyMLP_Joint", ALL12, lambda: StyleBlindTurnScorer(12, True, False, True, use_mlp=True), dict(agg_mode="joint_turn_pair")),
    ]

    trained_cache: Dict[str, Tuple[List[StyleBlindTurnScorer], int]] = {}
    saved_ckpts: Dict[str, Any] = {}
    for name, fidx, fn, ikw in SPECS:
        key = (tuple(fidx), "asym" if "Asym" in name else ("mlp" if "MLP" in name else ("nores" if "NoSal0" in name else "shared")))
        if str(key) not in trained_cache:
            tr_g = build_within_sess_groups(tr_r, fidx)
            va_g = build_within_sess_groups(va_r, fidx)
            mods, va_acc, npar = train_style_blind_turn_scorer(tr_g, va_g, fn)
            trained_cache[str(key)] = (mods, npar)
        mods, npar = trained_cache[str(key)]
        _run_eval(name, npar, mods, fidx, **ikw)
        if name in ("SB1_All12_Shared_Hier", "SB2_All12_Shared_JointPair", "SB6_QPure8_Shared_JointPair", "SB7_NoStyle10_Shared_Joint"):
            saved_ckpts[name] = dict(feat_idx=list(fidx), infer_kw=ikw, states=[m.state_dict() for m in mods], n_params=npar)
            if name == "SB1_All12_Shared_Hier":
                print_weight_interpretability(mods, fidx, f"{model_name} All12 Style-Blind WithinTurn")

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model=model_name, ckpts=saved_ckpts), out_dir / "stage1_styleblind_r2.pt")
    save(out_dir / "stage1_styleblind_r2_report.json", rep)
    print(f"  [Done {model_name} in {time.time()-t0:.1f}s] Saved -> {out_dir / 'stage1_styleblind_r2.pt'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--cross-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    run_model_lab(a.model_name, a.data_dir, a.cross_dir, a.out)
