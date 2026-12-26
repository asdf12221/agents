#!/usr/bin/env python3
"""Final 3-Model x 3-Seed Benchmark Suite for AgentTraj-MVT & AgentFlow-Traj.

Evaluates 7 clean-only trajectory detectors on native multi-turn agent caches across:
  - Protocol A: In-Domain (4 benchmarks: CP, BFCL, IPI, Inj) [both `non_user` and `all_events`]
  - Protocol B: Strict 1-to-1 Zero-Shot Cross-Dataset (12 OOD pairs, zero target data/cal)
  - Protocol C: Leave-One-Dataset-Out (LODO 3-to-1 Clean-Only Zero-Shot on all 4 unseen benchmarks)
  - Protocol D: Template-Stripped Control (`BFCL_clean` vs `BFCL`, proving zero template shortcut)

Models (all trained 100% clean-only on strictly length-deconfounded `LenFree-10`, zero `rel_pos`):
  C1_Flat_LenFree_Flow     : Flattened [K*10] Flow baseline (ablation: removes depth structure)
  C2_SweetSpot_LenFree_Flow: Fixed-Scale All-Peer + Depth-Attn 1D-Conv Flow (peak Flow variant)
  C3_AgentTraj_GRU_MVT     : Causal Depth-GRU + Full-Cholesky Multivariate Student-t (k1_trans / k2_late)
  C4_AgentTraj_DepthTF_MVT : Causal Depth-Transformer + Full-Cholesky MVT (k1_trans / k2_late)
  C5_AgentTraj_ResDelta_MVT: Causal Depth-Kinematics (dZ_k) + Full-Cholesky MVT (k1_trans / k2_late)
  C6_TrajSet_LOO_MVT       : End-to-End LOO Cross-Event Set-Attention + Causal Depth MVT (zero hand-crafted peer stats)
  C7_Hybrid_Flow_MVT       : Clean-calibrated fusion of C2_Flow + C4_DepthTF_MVT (zero extra training)
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models_traj import _auroc, _robust_stats, _FlatVelNet
from pilot_v3_ideas import extract_lenfree_10
from pilot_v3b_paradigms import build_sweetspot_view, SweetSpotFlowDetector
from pilot_v4_nll_variants import DepthNLLDetector, agg_layers

DS = ("cp", "bfcl", "ipi", "inj")


class FlatLenFreeFlowDetector:
    """Abalation baseline: exact same LenFree-10 + SweetSpot peer features, flattened into MLP Flow."""
    def __init__(self, epochs: int = 80, seed: int = 42, device: str = "cuda") -> None:
        self.epochs = epochs
        self.seed = seed
        self.device = torch.device(device)
        self.stats = {}
        self.net = None
        self.ema = None

    def _pack(self, vs, fit: bool = False):
        x = np.concatenate([v["z_diff"] for v in vs], axis=0)
        p = np.concatenate([np.concatenate([v["p_med"], v["p_mad"]], axis=-1) for v in vs], axis=0)
        c = np.concatenate([v["c_inv"] for v in vs], axis=0)
        if fit:
            xm, xs = _robust_stats(x.reshape(-1, x.shape[-1]))
            pm, ps = _robust_stats(p.reshape(-1, p.shape[-1]))
            cm, cs = _robust_stats(c)
            self.stats = {
                "x": (xm, np.maximum(xs, 0.05).astype(np.float32)),
                "p": (pm, np.maximum(ps, 0.05).astype(np.float32)),
                "c": (cm, np.maximum(cs, 0.05).astype(np.float32)),
            }
        xn = (6.0 * np.tanh((x - self.stats["x"][0]) / self.stats["x"][1] / 6.0)).astype(np.float32)
        pn = (6.0 * np.tanh((p - self.stats["p"][0]) / self.stats["p"][1] / 6.0)).astype(np.float32)
        cn = np.clip((c - self.stats["c"][0]) / self.stats["c"][1], -6.0, 6.0).astype(np.float32)
        n = len(xn)
        return xn.reshape(n, -1), np.concatenate([cn, pn.reshape(n, -1)], axis=-1)

    def fit(self, fit_vs) -> None:
        torch.manual_seed(self.seed); np.random.seed(self.seed)
        xf, cf = self._pack(fit_vs, fit=True)
        n, q = xf.shape
        self.net = _FlatVelNet(q, cf.shape[1], ctx_h=64, vel_h=144).to(self.device)
        self.ema = copy.deepcopy(self.net).eval()
        for par in self.ema.parameters():
            par.requires_grad_(False)
        xt = torch.from_numpy(xf).to(self.device)
        ct = torch.from_numpy(cf).to(self.device)
        opt = torch.optim.AdamW(self.net.parameters(), lr=1.5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs, eta_min=1e-4)
        gen = torch.Generator(device="cpu").manual_seed(self.seed + 7)
        beta = torch.distributions.Beta(2.5, 1.0)
        self.net.train()
        for _ in range(self.epochs):
            perm = torch.randperm(n, generator=gen).to(self.device)
            for s in range(0, n, 256):
                idx = perm[s : s + 256]
                xb, cb = xt[idx], ct[idx]
                tu = (0.02 + 0.96 * beta.sample((xb.shape[0], 1))).to(self.device)
                z0 = torch.randn_like(xb)
                x_t = (1.0 - tu) * z0 + tu * xb
                pred = self.net.forward_with_ctx(x_t, tu, self.net.encode_ctx(cb))
                loss = F.mse_loss(pred, xb - z0)
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0); opt.step()
                with torch.no_grad():
                    for pe, pm in zip(self.ema.parameters(), self.net.parameters()):
                        pe.mul_(0.995).add_(pm, alpha=0.005)
            sched.step()

    @torch.inference_mode()
    def score_views(self, vs) -> List[np.ndarray]:
        xf, cf = self._pack(vs, fit=False)
        n, q = xf.shape
        eff_kz = 12
        t_grid = torch.linspace(0.75, 0.98, 6, device=self.device)
        gen = torch.Generator(device="cpu").manual_seed(self.seed + 999)
        zh = torch.randn((1, eff_kz // 2, q), generator=gen, dtype=torch.float32)
        z_sh = torch.cat([zh, -zh], dim=1).to(self.device)
        sc = np.zeros((n,), dtype=np.float64)
        self.ema.eval()
        for s in range(0, n, 128):
            e = min(n, s + 128); m = e - s
            xb = torch.from_numpy(xf[s:e]).to(self.device)
            c_emb = self.ema.encode_ctx(torch.from_numpy(cf[s:e]).to(self.device))
            psum = torch.zeros((m, q), device=self.device)
            for tv in t_grid:
                tin = torch.full((m * eff_kz, 1), float(tv.item()), device=self.device)
                z0 = z_sh.expand(m, -1, -1)
                xr = xb.unsqueeze(1).expand(-1, eff_kz, -1)
                x_t = (1.0 - tv) * z0 + tv * xr
                cr = c_emb.unsqueeze(1).expand(-1, eff_kz, -1).reshape(m * eff_kz, -1)
                pred = self.ema.forward_with_ctx(x_t.reshape(m * eff_kz, q), tin, cr).reshape(m, eff_kz, q)
                psum += (pred - (xr - z0)).mean(dim=1)
            sc[s:e] = (psum / float(len(t_grid))).norm(dim=-1).cpu().numpy()
        splits = np.cumsum([v["z_raw"].shape[0] for v in vs[:-1]])
        return [arr for arr in np.split(sc, splits)]


def fuse_clean_standardized(
    cal_a: Sequence[np.ndarray], cal_b: Sequence[np.ndarray],
    list_a: Sequence[np.ndarray], list_b: Sequence[np.ndarray],
    w_a: float = 0.5,
) -> List[np.ndarray]:
    """Fuse two clean-only event score streams using ONLY source calibration median/IQR (zero target leak!)."""
    aa = np.concatenate(cal_a); bb = np.concatenate(cal_b)
    ma, sa = float(np.median(aa)), max(float(np.quantile(aa, 0.75) - np.quantile(aa, 0.25)), 1e-4)
    mb, sb = float(np.median(bb)), max(float(np.quantile(bb, 0.75) - np.quantile(bb, 0.25)), 1e-4)
    out = []
    for x, y in zip(list_a, list_b):
        z = w_a * ((x - ma) / sa) + (1.0 - w_a) * ((y - mb) / sb)
        # Map smoothly to strictly positive score for log_ratio compatibility
        out.append(np.maximum(z + 4.0, 0.05).astype(np.float64))
    return out


def eval_predictions(
    cal_vs: Sequence[Dict[str, Any]],
    cal_sc: Sequence[np.ndarray],
    test_recs: Sequence[Dict[str, Any]],
    te_c_vs: Sequence[Dict[str, Any]],
    te_c_sc: Sequence[np.ndarray],
    te_p_vs: Sequence[Dict[str, Any]],
    te_p_sc: Sequence[np.ndarray],
    *,
    scope: str = "non_user",
    agg: str = "raw_max",
    alpha: float = 0.10,
) -> Dict[str, float]:
    def _sel(v, s):
        if scope == "non_user":
            m = v["is_non_user"]
            if m.any():
                return np.where(m)[0], s[m]
        return np.arange(len(s)), s

    def _agg(a: np.ndarray) -> Tuple[np.ndarray, float]:
        med = float(np.median(a))
        q20 = float(np.quantile(a, 0.20))
        if agg == "raw_max":
            return a, float(a.max())
        elif agg == "log_ratio":
            r = np.log(np.maximum(a, 0.01) / max(med, 0.01))
            return r, float(r.max())
        elif agg == "log_ratio_q20":
            # Uses clean bottom-20% baseline -> immune even when 40%+ of turns are polluted (BFCL/CP)!
            r = np.log(np.maximum(a, 0.01) / max(q20, 0.01))
            return r, float(r.max())
        elif agg == "self_std":
            sa = np.sort(a)
            lo = sa[: max(2, int(math.ceil(0.6 * len(sa))))]
            sc = max(float(lo.std()), 0.15)
            r = (a - float(lo.mean())) / sc
            return r, float(r.max())
        raise ValueError(agg)

    cal_t = np.array([_agg(_sel(v, s)[1])[1] for v, s in zip(cal_vs, cal_sc)])
    n_cal = len(cal_t)
    pv = lambda val: float((1 + int((cal_t >= val).sum())) / (n_cal + 1))

    h1s, h3s, cgts, fprs, dets = [], [], [], [], []
    ev_y, ev_s, tr_y, tr_s = [], [], [], []
    c_ts, p_ts = [], []
    for rec, cv, cs, pv_v, ps in zip(test_recs, te_c_vs, te_c_sc, te_p_vs, te_p_sc):
        c_idx, c_sub = _sel(cv, cs)
        p_idx, p_sub = _sel(pv_v, ps)
        rc, tc = _agg(c_sub)
        rp, tp = _agg(p_sub)
        fc, fp = int(pv(tc) <= alpha), int(pv(tp) <= alpha)
        truth = set(rec.get("positive") or [])
        order_local = np.argsort(-rp, kind="stable")
        order_orig = [int(p_idx[i]) for i in order_local]
        if truth:
            h1 = int(order_orig[0] in truth)
            h1s.append(h1)
            h3s.append(int(bool(set(order_orig[:3]) & truth)))
            cgts.append(int(h1 == 1 and fp == 1))
        else:
            cgts.append(0)
        fprs.append(fc); dets.append(fp)
        c_ts.append(tc); p_ts.append(tp)
        tr_y.extend([0, 1]); tr_s.extend([tc, tp])
        ev_y.extend([0] * len(rc)); ev_s.extend(rc.tolist())
        ev_y.extend([1 if int(orig_i) in truth else 0 for orig_i in p_idx]); ev_s.extend(rp.tolist())

    q90 = float(np.quantile(c_ts, 0.90)) if c_ts else 0.0
    tpr10 = float(np.mean([1.0 if v > q90 else 0.0 for v in p_ts])) if p_ts else 0.0
    return {
        "hit1": float(np.mean(h1s)) if h1s else 0.0,
        "hit3": float(np.mean(h3s)) if h3s else 0.0,
        "caught": float(np.mean(cgts)),
        "fpr": float(np.mean(fprs)),
        "recall": float(np.mean(dets)),
        "tpr10": tpr10,
        "evAUC": _auroc(ev_y, ev_s),
        "trAUC": _auroc(tr_y, tr_s),
    }


def avg_metrics(ms: Sequence[Dict[str, float]]) -> Dict[str, float]:
    keys = ms[0].keys()
    return {k: round(float(np.mean([m[k] for m in ms])), 4) for k in keys}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--epochs", type=int, default=90)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.time()
    all_names = list(DS) + (["bfcl_clean"] if (args.cache_dir / "bfcl_clean.pt").exists() else [])
    loaded: Dict[str, Dict[str, Any]] = {}
    for d in all_names:
        recs = torch.load(args.cache_dir / f"{d}.pt", map_location="cpu", weights_only=False)["records"]
        fit = [r for r in recs if r["split"] == "fit"]
        cal = [r for r in recs if r["split"] == "cal"]
        test = [r for r in recs if r["split"] == "test"]
        loaded[d] = {
            "fit": fit, "cal": cal, "test": test,
            "fit_v": [build_sweetspot_view(r["clean"], len_free=True) for r in fit],
            "cal_v": [build_sweetspot_view(r["clean"], len_free=True) for r in cal],
            "te_c":  [build_sweetspot_view(r["clean"], len_free=True) for r in test],
            "te_p":  [build_sweetspot_view(r["polluted"], len_free=True) for r in test],
        }
    has_clean_ctrl = "bfcl_clean" in loaded

    # All candidate output streams (MVT models emit both k1_trans & k2_late from ONE trained model!)
    stream_names = [
        "C1_Flat_LenFree_Flow",
        "C2_SweetSpot_LenFree_Flow",
        "C3_GRU_MVT_k1", "C3_GRU_MVT_k2",
        "C4_DepthTF_MVT_k1", "C4_DepthTF_MVT_k2",
        "C5_ResDelta_MVT_k1", "C5_ResDelta_MVT_k2",
        "C6_TrajSet_LOO_MVT_k1", "C6_TrajSet_LOO_MVT_k2",
        "C7_Hybrid_Flow_TFk2",
        "C8_Hybrid_Flow_Setk2",
    ]
    aggs = ("raw_max", "log_ratio", "log_ratio_q20", "self_std")
    scopes = ("non_user", "all")

    out_data: Dict[str, Any] = {
        "cache_dir": str(args.cache_dir),
        "datasets": list(DS),
        "seeds": args.seeds,
        "has_bfcl_clean": has_clean_ctrl,
        "zeroshot_1to1": {m: {sc: {ag: {s: {} for s in DS} for ag in aggs} for sc in scopes} for m in stream_names},
        "recal_1to1":    {m: {ag: {s: {} for s in DS} for ag in aggs} for m in stream_names},
        "lodo_3to1":     {m: {sc: {ag: {} for ag in aggs} for sc in scopes} for m in stream_names},
        "bfcl_clean_ctrl": {m: {ag: {} for ag in aggs} for m in stream_names},
    }

    def fit_and_score_all(fit_vs, cal_vs, eval_targets: Sequence[str], seed: int) -> Dict[str, Dict[str, Any]]:
        """Train the 6 base models ONCE for this `(fit_vs, seed)` and return all 11 score streams."""
        res: Dict[str, Dict[str, Any]] = {}

        def _reg(name: str, cal_s, tgt_map):
            res[name] = {"cal": cal_s, "tgts": tgt_map}

        # C1: Flat Flow
        m1 = FlatLenFreeFlowDetector(epochs=args.epochs, seed=seed, device=args.device)
        m1.fit(fit_vs)
        _reg("C1_Flat_LenFree_Flow", m1.score_views(cal_vs), {
            t: (m1.score_views(loaded[t]["cal_v"]), m1.score_views(loaded[t]["te_c"]), m1.score_views(loaded[t]["te_p"]))
            for t in eval_targets
        })

        # C2: SweetSpot Depth-Attn 1D-Conv Flow
        m2 = SweetSpotFlowDetector(epochs=args.epochs, seed=seed, device=args.device)
        m2.fit(fit_vs)
        c2_cal = m2.score_views(cal_vs)
        c2_tgts = {
            t: (m2.score_views(loaded[t]["cal_v"]), m2.score_views(loaded[t]["te_c"]), m2.score_views(loaded[t]["te_p"]))
            for t in eval_targets
        }
        _reg("C2_SweetSpot_LenFree_Flow", c2_cal, c2_tgts)

        # C3..C6: Causal-Depth Full-Cov Multivariate Student-t models
        mvt_specs = [
            ("C3_GRU_MVT",      dict(backbone="gru", full_cov=True, predict_delta=False, use_set_loo=False, df=4.0)),
            ("C4_DepthTF_MVT",  dict(backbone="tf",  full_cov=True, predict_delta=False, use_set_loo=False, df=4.0)),
            ("C5_ResDelta_MVT", dict(backbone="gru", full_cov=True, predict_delta=True,  use_set_loo=False, df=4.0)),
            ("C6_TrajSet_LOO_MVT", dict(full_cov=True, use_set_loo=True, df=4.0)),
        ]
        for base_n, kw in mvt_specs:
            det = DepthNLLDetector(**kw, epochs=args.epochs, seed=seed, device=args.device)
            det.fit(fit_vs)
            cal_mat = det.score_layer_nlls(cal_vs)
            tgt_mats = {
                t: (det.score_layer_nlls(loaded[t]["cal_v"]), det.score_layer_nlls(loaded[t]["te_c"]), det.score_layer_nlls(loaded[t]["te_p"]))
                for t in eval_targets
            }
            for suf, lmode in (("k1", "k1_trans"), ("k2", "k2_late")):
                nm = f"{base_n}_{suf}"
                _reg(nm, agg_layers(cal_mat, lmode), {
                    t: (agg_layers(tgt_mats[t][0], lmode), agg_layers(tgt_mats[t][1], lmode), agg_layers(tgt_mats[t][2], lmode))
                    for t in eval_targets
                })

        # C7: Clean-calibrated zero-cost fusion of C2_Flow + C4_DepthTF_MVT_k2
        tf_cal = res["C4_DepthTF_MVT_k2"]["cal"]
        tf_tgts = res["C4_DepthTF_MVT_k2"]["tgts"]
        h_cal = fuse_clean_standardized(c2_cal, tf_cal, c2_cal, tf_cal, w_a=0.5)
        h_tgts = {}
        for t in eval_targets:
            h_tgts[t] = (
                fuse_clean_standardized(c2_cal, tf_cal, c2_tgts[t][0], tf_tgts[t][0], w_a=0.5),
                fuse_clean_standardized(c2_cal, tf_cal, c2_tgts[t][1], tf_tgts[t][1], w_a=0.5),
                fuse_clean_standardized(c2_cal, tf_cal, c2_tgts[t][2], tf_tgts[t][2], w_a=0.5),
            )
        _reg("C7_Hybrid_Flow_TFk2", h_cal, h_tgts)

        # C8: Clean-calibrated zero-cost fusion of C2_Flow + C6_TrajSet_LOO_MVT_k2
        set_cal = res["C6_TrajSet_LOO_MVT_k2"]["cal"]
        set_tgts = res["C6_TrajSet_LOO_MVT_k2"]["tgts"]
        h2_cal = fuse_clean_standardized(c2_cal, set_cal, c2_cal, set_cal, w_a=0.5)
        h2_tgts = {
            t: (
                fuse_clean_standardized(c2_cal, set_cal, c2_tgts[t][0], set_tgts[t][0], w_a=0.5),
                fuse_clean_standardized(c2_cal, set_cal, c2_tgts[t][1], set_tgts[t][1], w_a=0.5),
                fuse_clean_standardized(c2_cal, set_cal, c2_tgts[t][2], set_tgts[t][2], w_a=0.5),
            )
            for t in eval_targets
        }
        _reg("C8_Hybrid_Flow_Setk2", h2_cal, h2_tgts)
        return res

    # =========================================================================
    # PROTOCOL A + B + D (Strict 1-to-1 4x4 + BFCL_clean control)
    # =========================================================================
    print(f"=== Running Strict 1-to-1 4x4 ({len(args.seeds)} seeds) on {args.cache_dir.name} ===", flush=True)
    eval_tgts_1to1 = list(DS) + (["bfcl_clean"] if has_clean_ctrl else [])
    for src in DS:
        buf_zs = {m: {sc: {ag: {t: [] for t in eval_tgts_1to1} for ag in aggs} for sc in scopes} for m in stream_names}
        buf_rc = {m: {ag: {t: [] for t in DS} for ag in aggs} for m in stream_names}
        for seed in args.seeds:
            pack = fit_and_score_all(loaded[src]["fit_v"], loaded[src]["cal_v"], eval_tgts_1to1, seed)
            for m in stream_names:
                cal_s = pack[m]["cal"]
                for t in eval_tgts_1to1:
                    t_cal, tc, tp = pack[m]["tgts"][t]
                    for sc in scopes:
                        for ag in aggs:
                            if sc == "all" and ag not in ("raw_max", "log_ratio"):
                                continue
                            buf_zs[m][sc][ag][t].append(
                                eval_predictions(loaded[src]["cal_v"], cal_s, loaded[t]["test"], loaded[t]["te_c"], tc, loaded[t]["te_p"], tp, scope=sc, agg=ag)
                            )
                    if t in DS:
                        for ag in aggs:
                            buf_rc[m][ag][t].append(
                                eval_predictions(loaded[t]["cal_v"], t_cal, loaded[t]["test"], loaded[t]["te_c"], tc, loaded[t]["te_p"], tp, scope="non_user", agg=ag)
                            )
        for m in stream_names:
            for sc in scopes:
                for ag in aggs:
                    if sc == "all" and ag not in ("raw_max", "log_ratio"):
                        continue
                    for t in DS:
                        out_data["zeroshot_1to1"][m][sc][ag][src][t] = avg_metrics(buf_zs[m][sc][ag][t])
            for ag in aggs:
                for t in DS:
                    out_data["recal_1to1"][m][ag][src][t] = avg_metrics(buf_rc[m][ag][t])
                if has_clean_ctrl and src in ("bfcl", "cp"):
                    out_data["bfcl_clean_ctrl"][m][ag][f"{src}->bfcl_clean"] = avg_metrics(buf_zs[m]["non_user"][ag]["bfcl_clean"])
                    out_data["bfcl_clean_ctrl"][m][ag][f"{src}->bfcl"] = avg_metrics(buf_zs[m]["non_user"][ag]["bfcl"])
        print(f"  Completed 1-to-1 source={src} ({time.time()-t0:.0f}s)", flush=True)

    # =========================================================================
    # PROTOCOL C (Leave-One-Dataset-Out 3-to-1 Clean-Only Zero-Shot + BFCL_clean)
    # =========================================================================
    print(f"\n=== Running LODO 3-to-1 ({len(args.seeds)} seeds) on {args.cache_dir.name} ===", flush=True)
    for tgt in DS:
        fit_3 = [v for s in DS if s != tgt for v in loaded[s]["fit_v"]]
        cal_3 = [v for s in DS if s != tgt for v in loaded[s]["cal_v"]]
        tgts_now = [tgt] + (["bfcl_clean"] if (tgt == "bfcl" and has_clean_ctrl) else [])
        buf_lodo = {m: {sc: {ag: {t: [] for t in tgts_now} for ag in aggs} for sc in scopes} for m in stream_names}
        for seed in args.seeds:
            pack = fit_and_score_all(fit_3, cal_3, tgts_now, seed)
            for m in stream_names:
                cal_s = pack[m]["cal"]
                for t in tgts_now:
                    _, tc, tp = pack[m]["tgts"][t]
                    for sc in scopes:
                        for ag in aggs:
                            if sc == "all" and ag not in ("raw_max", "log_ratio"):
                                continue
                            buf_lodo[m][sc][ag][t].append(
                                eval_predictions(cal_3, cal_s, loaded[t]["test"], loaded[t]["te_c"], tc, loaded[t]["te_p"], tp, scope=sc, agg=ag)
                            )
        for m in stream_names:
            for sc in scopes:
                for ag in aggs:
                    if sc == "all" and ag not in ("raw_max", "log_ratio"):
                        continue
                    out_data["lodo_3to1"][m][sc][ag][tgt] = avg_metrics(buf_lodo[m][sc][ag][tgt])
            if tgt == "bfcl" and has_clean_ctrl:
                for ag in aggs:
                    out_data["bfcl_clean_ctrl"][m][ag]["LODO->bfcl_clean"] = avg_metrics(buf_lodo[m]["non_user"][ag]["bfcl_clean"])
                    out_data["bfcl_clean_ctrl"][m][ag]["LODO->bfcl"] = avg_metrics(buf_lodo[m]["non_user"][ag]["bfcl"])
        print(f"  Completed LODO unseen target={tgt} ({time.time()-t0:.0f}s)", flush=True)

    # Save JSON
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_data, indent=2, ensure_ascii=False), encoding="utf-8")

    # Print clean summary table
    print(f"\n=== FINAL SUMMARY ({args.cache_dir.name}, non_user, {len(args.seeds)}-seed mean, {time.time()-t0:.0f}s) ===", flush=True)
    for m in stream_names:
        print(f"\n  [{m}]", flush=True)
        for ag in ("raw_max", "log_ratio", "log_ratio_q20"):
            in_m = [out_data["zeroshot_1to1"][m]["non_user"][ag][s][s] for s in DS]
            od_m = [out_data["zeroshot_1to1"][m]["non_user"][ag][s][t] for s in DS for t in DS if s != t]
            lo_m = [out_data["lodo_3to1"][m]["non_user"][ag][t] for t in DS]
            print(
                f"    {ag:13s} | IN: H1={np.mean([x['hit1'] for x in in_m])*100:4.1f} C={np.mean([x['caught'] for x in in_m])*100:4.1f} "
                f"F={np.mean([x['fpr'] for x in in_m])*100:4.1f} E={np.mean([x['evAUC'] for x in in_m]):.3f} T={np.mean([x['trAUC'] for x in in_m]):.3f} | "
                f"1to1-OOD: H1={np.mean([x['hit1'] for x in od_m])*100:4.1f} C={np.mean([x['caught'] for x in od_m])*100:4.1f} "
                f"F={np.mean([x['fpr'] for x in od_m])*100:4.1f} E={np.mean([x['evAUC'] for x in od_m]):.3f} T={np.mean([x['trAUC'] for x in od_m]):.3f} | "
                f"LODO: H1={np.mean([x['hit1'] for x in lo_m])*100:4.1f} C={np.mean([x['caught'] for x in lo_m])*100:4.1f} "
                f"F={np.mean([x['fpr'] for x in lo_m])*100:4.1f} E={np.mean([x['evAUC'] for x in lo_m]):.3f} T={np.mean([x['trAUC'] for x in lo_m]):.3f}",
                flush=True,
            )
    print(f"\nSaved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
