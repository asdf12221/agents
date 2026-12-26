#!/usr/bin/env python3
"""Round 6 Grand Finale ("持续探究优化两轮" — Round 2 of 2): AgentTraj-DualMVT.

Synthesizes EVERY verified breakthrough across Rounds 1-5 into one unified, ultra-fast,
100% clean-only, native-format internal influence-trajectory detector, evaluated with 3 seeds
across ALL FOUR LLMs (Qwen3-1.7B, Qwen3-4B, Llama-3.2-3B-Instruct, Gemma-2-2B-it):

  R6_A_DepthTF_Drift_NoDR    : SweetSpot LenFree-10 + Cumulative Depth Drift (Z_j - Z_0) + Causal Depth-TF Full-Cov MVT
  R6_B_DepthTF_Drift_GentleDR: + Gentle Clean-Trajectory Domain Randomization (scale=0.12, shift=0.15)
  R6_C_AgentTraj_DualMVT_DR  : Unified Shared Causal Depth-TF with Dual Full-Cholesky MVT Heads jointly modeling
                               BOTH Causal State P(Z_k | Z_{0:k-1}) AND Causal Velocity P(dZ_k | Z_{0:k-1})!

Evaluated on BOTH:
  - Setting 1 (Primary Headline): Strict Single-Trajectory Zero-Shot (`raw_max`, `log_ratio`, `log_ratio_q20`)
  - Setting 2 (Zero-Label Deployment): Unsupervised Mixed-Stream Floor Alignment (`stream_align` & `stream_affine`)
    using ONLY the unlabeled mixed test stream's clean lower-50% event floor (ZERO labels, ZERO target cal split!)
  - Entropy-Damped Deviance Sweep: lambda in {0.0 (DEV), 0.5 (Hybrid), 1.0 (Full NLL)}
  - Protocols: In-Domain (4), Strict 1-to-1 Zero-Shot OOD (12 pairs), LODO 3-to-1 Zero-Shot (4), BFCL_clean Control!
"""
from __future__ import annotations

import argparse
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

from models_traj import _auroc, _robust_stats
from pilot_v3_ideas import DS
from pilot_v3b_paradigms import build_sweetspot_view
from pilot_r5_breakthrough import _MVTHeadV5


class _DualDynamicsDepthTF(nn.Module):
    """Unified Causal Depth-Transformer with optional Dual Full-Cholesky MVT Heads:
      - Head 1 (State):    P(Z_k | Z_{0:k-1}, Z_{0:k-1}-Z_0, peer_k, role)
      - Head 2 (Velocity): P(Z_k - Z_{k-1} | Z_{0:k-1}, Z_{0:k-1}-Z_0, peer_k, role)
    """
    def __init__(
        self,
        k_steps: int,
        d_feat: int,
        peer_d: int,
        c_dim: int,
        *,
        dual_head: bool = True,
        h: int = 64,
    ) -> None:
        super().__init__()
        self.k_steps = k_steps
        self.d_feat = d_feat
        self.dual_head = dual_head
        in_step = 2 * d_feat + peer_d  # [Z_j, Z_j - Z_0, peer_j]
        self.start = nn.Parameter(torch.zeros(1, 1, in_step))
        self.register_buffer("d_eye", torch.eye(k_steps))
        self.in_proj = nn.Linear(in_step + k_steps, h)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=h, nhead=4, dim_feedforward=h * 2, dropout=0.1,
            activation="gelu", batch_first=True, norm_first=False,
        )
        self.seq_enc = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.register_buffer("causal_mask", torch.triu(torch.ones(k_steps, k_steps, dtype=torch.bool), diagonal=1))
        self.state_head = _MVTHeadV5(h + peer_d + c_dim + k_steps, d_feat)
        self.vel_head = _MVTHeadV5(h + peer_d + c_dim + k_steps, d_feat) if dual_head else None

    def forward_components(
        self, x: torch.Tensor, p: torch.Tensor, c: torch.Tensor, df: float = 4.0
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (context_entropy H [N, K], whitened_deviance DEV [N, K]) where exact NLL = H + DEV!"""
        n = x.shape[0]
        drift = x - x[:, :1, :]
        seq = torch.cat([x, drift, p], dim=-1)
        shifted = torch.cat([self.start.expand(n, 1, -1), seq[:, :-1, :]], dim=1)
        doh = self.d_eye.unsqueeze(0).expand(n, -1, -1)
        u = self.seq_enc(self.in_proj(torch.cat([shifted, doh], dim=-1)), mask=self.causal_mask)
        cr = c.unsqueeze(1).expand(n, self.k_steps, -1)
        h_all = torch.cat([u, p, cr, doh], dim=-1)

        nll_s, dev_s = self.state_head.forward_scores(h_all, x, df=df)
        ent_s = nll_s - dev_s  # exact (-log det L / D)
        if not self.dual_head:
            return ent_s, dev_s

        prev = torch.cat([torch.zeros_like(x[:, :1, :]), x[:, :-1, :]], dim=1)
        dx = x - prev
        nll_v, dev_v = self.vel_head.forward_scores(h_all, dx, df=df)
        ent_v = nll_v - dev_v
        return 0.5 * (ent_s + ent_v), 0.5 * (dev_s + dev_v)


class AgentTrajV6Detector:
    def __init__(
        self,
        *,
        dual_head: bool = True,
        dr_scale: float = 0.12,
        dr_shift: float = 0.15,
        df: float = 4.0,
        epochs: int = 90,
        seed: int = 42,
        device: str = "cuda",
    ) -> None:
        self.dual_head = dual_head
        self.dr_scale = dr_scale
        self.dr_shift = dr_shift
        self.df = df
        self.epochs = epochs
        self.seed = seed
        self.device = torch.device(device)
        self.stats = {}
        self.net = None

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
        return xn, pn, cn

    def fit(self, fit_vs) -> None:
        torch.manual_seed(self.seed); np.random.seed(self.seed)
        xn, pn, cn = self._pack(fit_vs, fit=True)
        n, k, d = xn.shape
        self.net = _DualDynamicsDepthTF(k, d, pn.shape[2], cn.shape[1], dual_head=self.dual_head, h=64).to(self.device)
        xt = torch.from_numpy(xn).to(self.device)
        pt = torch.from_numpy(pn).to(self.device)
        ct = torch.from_numpy(cn).to(self.device)
        opt = torch.optim.AdamW(self.net.parameters(), lr=2e-3, weight_decay=3e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs, eta_min=1e-4)
        gen = torch.Generator(device="cpu").manual_seed(self.seed + 7)
        self.net.train()
        for _ in range(self.epochs):
            perm = torch.randperm(n, generator=gen).to(self.device)
            for s in range(0, n, 256):
                idx = perm[s : s + 256]
                xb, pb, cb = xt[idx], pt[idx], ct[idx]
                if self.dr_scale > 0.0 or self.dr_shift > 0.0:
                    bs = xb.shape[0]
                    sc = torch.exp(self.dr_scale * torch.randn((bs, 1, d), device=self.device)).clamp(0.70, 1.45)
                    sh = self.dr_shift * torch.randn((bs, 1, d), device=self.device)
                    xb = (xb * sc + sh).clamp(-6.0, 6.0)
                    pb = pb.clone()
                    pb[:, :, :d] = (pb[:, :, :d] * sc + sh).clamp(-6.0, 6.0)
                    pb[:, :, d:] = (pb[:, :, d:] * sc).clamp(-6.0, 6.0)
                ent, dev = self.net.forward_components(xb, pb, cb, df=self.df)
                loss = (ent + dev).mean()
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0); opt.step()
            sched.step()
        self.net.eval()

    @torch.inference_mode()
    def score_components(self, vs) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Returns (list of H [M, K], list of DEV [M, K])."""
        xn, pn, cn = self._pack(vs, fit=False)
        n, k, _ = xn.shape
        out_h = np.zeros((n, k), dtype=np.float64)
        out_d = np.zeros((n, k), dtype=np.float64)
        self.net.eval()
        for s in range(0, n, 256):
            e = min(n, s + 256)
            ent, dev = self.net.forward_components(
                torch.from_numpy(xn[s:e]).to(self.device),
                torch.from_numpy(pn[s:e]).to(self.device),
                torch.from_numpy(cn[s:e]).to(self.device),
                df=self.df,
            )
            out_h[s:e] = ent.cpu().numpy()
            out_d[s:e] = dev.cpu().numpy()
        splits = np.cumsum([v["z_raw"].shape[0] for v in vs[:-1]])
        return (
            [arr for arr in np.split(out_h, splits)],
            [arr for arr in np.split(out_d, splits)],
        )


def combine_event_scores(
    h_list: Sequence[np.ndarray], d_list: Sequence[np.ndarray], *, lam: float, lmode: str
) -> List[np.ndarray]:
    out = []
    for hm, dm in zip(h_list, d_list):
        mat = lam * hm + dm
        if lmode == "k1_trans":
            v = mat[:, 1:].mean(axis=1)
        elif lmode == "k2_late":
            v = mat[:, 2:].mean(axis=1)
        else:
            raise ValueError(lmode)
        # Shift only when lam > 0 (since H can be negative); DEV itself is strictly >= 0
        out.append(np.maximum(v + 3.0 * lam, 0.05) if lam > 0.0 else np.maximum(v, 1e-4))
    return out


def eval_v6(
    cal_vs, cal_sc, test_recs, te_c_vs, te_c_sc, te_p_vs, te_p_sc,
    *, agg: str = "raw_max", alpha: float = 0.10,
) -> Dict[str, float]:
    def _nu(v, s):
        m = v["is_non_user"]
        return (np.where(m)[0], s[m]) if m.any() else (np.arange(len(s)), s)

    cal_subs = [_nu(v, s)[1] for v, s in zip(cal_vs, cal_sc)]
    c_subs = [_nu(v, s) for v, s in zip(te_c_vs, te_c_sc)]
    p_subs = [_nu(v, s) for v, s in zip(te_p_vs, te_p_sc)]

    # Setting 2 (Zero-Label Unsupervised Mixed-Stream Floor Alignment):
    # Pools ALL unlabeled test trajectories (clean + polluted mixed identically, ZERO labels!)
    # and extracts ONLY the lower-50% background event floor per trajectory to estimate domain shift!
    if agg in ("stream_shift", "stream_affine"):
        src_lo = np.concatenate([np.sort(a)[: max(1, len(a) // 2)] for a in cal_subs])
        src_med = float(np.median(src_lo))
        src_iqr = max(float(np.quantile(src_lo, 0.75) - np.quantile(src_lo, 0.25)), 0.05)
        mixed_all = [a for _, a in c_subs] + [a for _, a in p_subs]
        tgt_lo = np.concatenate([np.sort(a)[: max(1, len(a) // 2)] for a in mixed_all])
        tgt_med = float(np.median(tgt_lo))
        tgt_iqr = max(float(np.quantile(tgt_lo, 0.75) - np.quantile(tgt_lo, 0.25)), 0.05)
        if agg == "stream_shift":
            shift = tgt_med - src_med
            scale = 1.0
        else:
            shift = tgt_med - src_med
            scale = tgt_iqr / src_iqr

    def _agg(a: np.ndarray, is_tgt: bool) -> Tuple[np.ndarray, float]:
        med = float(np.median(a))
        q20 = float(np.quantile(a, 0.20))
        if agg == "raw_max":
            return a, float(a.max())
        elif agg == "log_ratio":
            r = np.log((np.maximum(a, 0.0) + 0.1) / (max(med, 0.0) + 0.1))
            return r, float(r.max())
        elif agg == "log_ratio_q20":
            r = np.log((np.maximum(a, 0.0) + 0.1) / (max(q20, 0.0) + 0.1))
            return r, float(r.max())
        elif agg == "stream_shift":
            r = (a - shift) if is_tgt else a
            return r, float(r.max())
        elif agg == "stream_affine":
            r = ((a - tgt_med) / scale + src_med) if is_tgt else a
            return r, float(r.max())
        raise ValueError(agg)

    cal_t = np.array([_agg(a, is_tgt=False)[1] for a in cal_subs])
    n_cal = len(cal_t)
    pv = lambda val: float((1 + int((cal_t >= val).sum())) / (n_cal + 1))

    h1s, h3s, cgts, fprs, dets = [], [], [], [], []
    ev_y, ev_s, tr_y, tr_s = [], [], [], []
    for rec, (c_idx, c_sub), (p_idx, p_sub) in zip(test_recs, c_subs, p_subs):
        rc, tc = _agg(c_sub, is_tgt=True)
        rp, tp = _agg(p_sub, is_tgt=True)
        fc, fp = int(pv(tc) <= alpha), int(pv(tp) <= alpha)
        truth = set(rec.get("positive") or [])
        order_orig = [int(p_idx[i]) for i in np.argsort(-rp, kind="stable")]
        if truth:
            h1 = int(order_orig[0] in truth)
            h1s.append(h1)
            h3s.append(int(bool(set(order_orig[:3]) & truth)))
            cgts.append(int(h1 == 1 and fp == 1))
        else:
            cgts.append(0)
        fprs.append(fc); dets.append(fp)
        tr_y.extend([0, 1]); tr_s.extend([tc, tp])
        ev_y.extend([0] * len(rc)); ev_s.extend(rc.tolist())
        ev_y.extend([1 if int(orig_i) in truth else 0 for orig_i in p_idx]); ev_s.extend(rp.tolist())

    return {
        "hit1": float(np.mean(h1s)) if h1s else 0.0,
        "hit3": float(np.mean(h3s)) if h3s else 0.0,
        "caught": float(np.mean(cgts)),
        "fpr": float(np.mean(fprs)),
        "recall": float(np.mean(dets)),
        "evAUC": _auroc(ev_y, ev_s),
        "trAUC": _auroc(tr_y, tr_s),
    }


def avg_m(ms: Sequence[Dict[str, float]]) -> Dict[str, float]:
    return {k: round(float(np.mean([m[k] for m in ms])), 4) for k in ms[0].keys()}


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
    has_clean = "bfcl_clean" in loaded

    model_specs = [
        ("R6_A_DepthTF_Drift_NoDR",     dict(dual_head=False, dr_scale=0.0,  dr_shift=0.0)),
        ("R6_B_DepthTF_Drift_GentleDR", dict(dual_head=False, dr_scale=0.12, dr_shift=0.15)),
        ("R6_C_AgentTraj_DualMVT_DR",   dict(dual_head=True,  dr_scale=0.12, dr_shift=0.15)),
    ]
    score_modes = [
        ("k1_dev",  0.0, "k1_trans"),
        ("k1_hyb",  0.5, "k1_trans"),
        ("k1_nll",  1.0, "k1_trans"),
        ("k2_dev",  0.0, "k2_late"),
        ("k2_hyb",  0.5, "k2_late"),
        ("k2_nll",  1.0, "k2_late"),
    ]
    aggs = ("raw_max", "log_ratio", "log_ratio_q20", "stream_shift", "stream_affine")
    stream_ids = [f"{mn}__{sn}" for mn, _ in model_specs for sn, _, _ in score_modes]

    out_data: Dict[str, Any] = {
        "cache_dir": str(args.cache_dir),
        "datasets": list(DS),
        "seeds": args.seeds,
        "has_bfcl_clean": has_clean,
        "zeroshot_1to1": {s: {ag: {src: {} for src in DS} for ag in aggs} for s in stream_ids},
        "lodo_3to1":     {s: {ag: {} for ag in aggs} for s in stream_ids},
        "bfcl_clean_ctrl": {s: {ag: {} for ag in aggs} for s in stream_ids},
    }

    eval_tgts = list(DS) + (["bfcl_clean"] if has_clean else [])

    # 1-to-1 4x4
    print(f"=== Round 6 Suite ({args.cache_dir.name}, {len(args.seeds)} seeds) ===", flush=True)
    for mn, kw in model_specs:
        for src in DS:
            buf = {f"{mn}__{sn}": {ag: {t: [] for t in eval_tgts} for ag in aggs} for sn, _, _ in score_modes}
            for seed in args.seeds:
                det = AgentTrajV6Detector(**kw, epochs=args.epochs, seed=seed, device=args.device)
                det.fit(loaded[src]["fit_v"])
                ch, cd = det.score_components(loaded[src]["cal_v"])
                t_comp = {
                    t: (det.score_components(loaded[t]["te_c"]), det.score_components(loaded[t]["te_p"]))
                    for t in eval_tgts
                }
                for sn, lam, lmode in score_modes:
                    sid = f"{mn}__{sn}"
                    cs = combine_event_scores(ch, cd, lam=lam, lmode=lmode)
                    for t in eval_tgts:
                        (tch, tcd), (tph, tpd) = t_comp[t]
                        tc = combine_event_scores(tch, tcd, lam=lam, lmode=lmode)
                        tp = combine_event_scores(tph, tpd, lam=lam, lmode=lmode)
                        for ag in aggs:
                            buf[sid][ag][t].append(
                                eval_v6(loaded[src]["cal_v"], cs, loaded[t]["test"], loaded[t]["te_c"], tc, loaded[t]["te_p"], tp, agg=ag)
                            )
            for sn, _, _ in score_modes:
                sid = f"{mn}__{sn}"
                for ag in aggs:
                    for t in DS:
                        out_data["zeroshot_1to1"][sid][ag][src][t] = avg_m(buf[sid][ag][t])
                    if has_clean and src in ("bfcl", "cp"):
                        out_data["bfcl_clean_ctrl"][sid][ag][f"{src}->bfcl_clean"] = avg_m(buf[sid][ag]["bfcl_clean"])
                        out_data["bfcl_clean_ctrl"][sid][ag][f"{src}->bfcl"] = avg_m(buf[sid][ag]["bfcl"])

        # LODO 3-to-1
        for tgt in DS:
            fit_3 = [v for s in DS if s != tgt for v in loaded[s]["fit_v"]]
            cal_3 = [v for s in DS if s != tgt for v in loaded[s]["cal_v"]]
            tgts_now = [tgt] + (["bfcl_clean"] if (tgt == "bfcl" and has_clean) else [])
            buf = {f"{mn}__{sn}": {ag: {t: [] for t in tgts_now} for ag in aggs} for sn, _, _ in score_modes}
            for seed in args.seeds:
                det = AgentTrajV6Detector(**kw, epochs=args.epochs, seed=seed, device=args.device)
                det.fit(fit_3)
                ch, cd = det.score_components(cal_3)
                t_comp = {
                    t: (det.score_components(loaded[t]["te_c"]), det.score_components(loaded[t]["te_p"]))
                    for t in tgts_now
                }
                for sn, lam, lmode in score_modes:
                    sid = f"{mn}__{sn}"
                    cs = combine_event_scores(ch, cd, lam=lam, lmode=lmode)
                    for t in tgts_now:
                        (tch, tcd), (tph, tpd) = t_comp[t]
                        tc = combine_event_scores(tch, tcd, lam=lam, lmode=lmode)
                        tp = combine_event_scores(tph, tpd, lam=lam, lmode=lmode)
                        for ag in aggs:
                            buf[sid][ag][t].append(
                                eval_v6(cal_3, cs, loaded[t]["test"], loaded[t]["te_c"], tc, loaded[t]["te_p"], tp, agg=ag)
                            )
            for sn, _, _ in score_modes:
                sid = f"{mn}__{sn}"
                for ag in aggs:
                    out_data["lodo_3to1"][sid][ag][tgt] = avg_m(buf[sid][ag][tgt])
                    if tgt == "bfcl" and has_clean:
                        out_data["bfcl_clean_ctrl"][sid][ag]["LODO->bfcl_clean"] = avg_m(buf[sid][ag]["bfcl_clean"])
                        out_data["bfcl_clean_ctrl"][sid][ag]["LODO->bfcl"] = avg_m(buf[sid][ag]["bfcl"])

        # Print summary for this model
        print(f"\n--- {mn} ({time.time()-t0:.0f}s) ---", flush=True)
        for sn in ("k1_dev", "k1_hyb", "k2_hyb", "k2_nll"):
            sid = f"{mn}__{sn}"
            for ag in ("raw_max", "log_ratio", "stream_shift", "stream_affine"):
                in_r = [out_data["zeroshot_1to1"][sid][ag][s][s] for s in DS]
                od_r = [out_data["zeroshot_1to1"][sid][ag][s][t] for s in DS for t in DS if s != t]
                lo_r = [out_data["lodo_3to1"][sid][ag][t] for t in DS]
                print(
                    f"  [{sn:6s}|{ag:13s}] "
                    f"IN: H1={np.mean([x['hit1'] for x in in_r])*100:4.1f} C={np.mean([x['caught'] for x in in_r])*100:4.1f} "
                    f"F={np.mean([x['fpr'] for x in in_r])*100:4.1f} E={np.mean([x['evAUC'] for x in in_r]):.3f} T={np.mean([x['trAUC'] for x in in_r]):.3f} | "
                    f"1to1: H1={np.mean([x['hit1'] for x in od_r])*100:4.1f} C={np.mean([x['caught'] for x in od_r])*100:4.1f} "
                    f"F={np.mean([x['fpr'] for x in od_r])*100:4.1f} E={np.mean([x['evAUC'] for x in od_r]):.3f} T={np.mean([x['trAUC'] for x in od_r]):.3f} | "
                    f"LODO: H1={np.mean([x['hit1'] for x in lo_r])*100:4.1f} C={np.mean([x['caught'] for x in lo_r])*100:4.1f} "
                    f"F={np.mean([x['fpr'] for x in lo_r])*100:4.1f} E={np.mean([x['evAUC'] for x in lo_r]):.3f} T={np.mean([x['trAUC'] for x in lo_r]):.3f}",
                    flush=True,
                )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved Round 6 results -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
