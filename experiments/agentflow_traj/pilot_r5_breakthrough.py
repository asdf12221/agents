#!/usr/bin/env python3
"""Round 5 Scientific Optimization ("持续探究优化两轮" — Round 1 of 2):
Targets the exact remaining bottlenecks identified in Round 4:
  (1) `-log det(L)` differential-entropy domain shift in NLL scoring (Typicality Paradox)
      -> R5-A: Train with exact Full-Cov MVT NLL, score with ENTROPY-FREE WHITENED DEVIANCE:
               S_dev(k) = log(1 + ||L_k (x_k - mu_k)||^2 / df)  [exact 0 floor on all clean domains!]
  (2) Role-ratio shift between CP (2:1:1 assistant:tool:user) and BFCL/IPI/Inj (1:1:1)
      -> R5-B: Role-Balanced Hierarchical Centering + Explicit Cumulative Depth-Drift (Z_{k-1} - Z_0)
  (3) Single-direction causal depth vs bidirectional cross-layer consistency
      -> R5-C: Bidirectional Leave-One-Layer-Out Full-Cov MVT (`BiDepth-LOO-MVT`)
  (4) Single-domain overfitting in 1-to-1 transfer
      -> R5-D: Clean-Trajectory Domain Randomization (whole-trajectory affine scale/shift + event dropout
               during 100% clean-only training — ZERO target data, ZERO polluted labels!)
  (5) Multi-turn pollution contaminating median in `log_ratio` (BFCL/CP)
      -> R5-E: Compare `raw_max`, `log_ratio`, `log_ratio_q20`, `top2_q20`, `excess_q20`

Evaluated on Qwen3-1.7B across BOTH Strict 1-to-1 4x4 (12 OOD pairs) AND LODO 3-to-1!
"""
from __future__ import annotations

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
from pilot_v3_ideas import DS, extract_lenfree_10
from pilot_v3b_paradigms import build_sweetspot_view


# =============================================================================
# 1. R5-B: Role-Balanced Centering (immune to CP 2:1:1 vs BFCL/IPI/Inj 1:1:1!)
# =============================================================================
def build_role_balanced_view(view: Dict[str, Any]) -> Dict[str, np.ndarray]:
    z_raw12 = np.asarray(view["traj"], dtype=np.float32)
    z = extract_lenfree_10(z_raw12)  # [M, K, 10]
    m_cnt, k_cnt, d_cnt = z.shape
    c_base = np.asarray(view["ctx_inv"], dtype=np.float32)  # [M, 6]
    roles = np.argmax(c_base[:, :4], axis=1)  # 0=user, 1=assistant, 2=tool, 3=other
    same_peers = view["same_role_peers"]
    all_peers = view["all_peers"]

    z_diff = np.zeros_like(z)
    for i in range(m_cnt):
        others = all_peers[i]
        if len(others) >= 2:
            # Compute per-role median among `others`, then average equally across present roles!
            # Guarantees 2:1:1 (CP) and 1:1:1 (BFCL/IPI/Inj) share the EXACT SAME centering reference!
            role_meds = []
            for r_id in (0, 1, 2, 3):
                r_idx = [j for j in others if roles[j] == r_id]
                if r_idx:
                    role_meds.append(np.median(z[r_idx], axis=0))
            bal_med = np.mean(role_meds, axis=0) if role_meds else np.median(z[others], axis=0)
            z_diff[i] = z[i] - bal_med
        elif len(others) == 1:
            z_diff[i] = 0.35 * (z[i] - z[others[0]])

    # Also compute pure same-role deviation (shrinkage-damped) + same-role peer curve
    p_med = np.zeros_like(z_diff)
    p_mad = np.zeros_like(z_diff)
    for i in range(m_cnt):
        use_p = same_peers[i] if same_peers[i] else all_peers[i]
        if use_p:
            pool = z_diff[use_p]
            p_med[i] = np.median(pool, axis=0)
            p_mad[i] = 1.4826 * np.median(np.abs(pool - p_med[i]), axis=0)

    c_clean = np.concatenate([c_base[:, :4], c_base[:, 5:6]], axis=1).astype(np.float32)
    return {
        "z_raw": z.astype(np.float32),
        "z_diff": z_diff.astype(np.float32),
        "p_med": p_med.astype(np.float32),
        "p_mad": p_mad.astype(np.float32),
        "c_inv": c_clean,
        "roles": roles.astype(np.int64),
        "is_non_user": (roles != 0),
    }


# =============================================================================
# 2. Full-Cov MVT Head returning BOTH exact NLL AND Entropy-Free Whitened Deviance!
# =============================================================================
class _MVTHeadV5(nn.Module):
    def __init__(self, in_dim: int, d_feat: int) -> None:
        super().__init__()
        self.d_feat = d_feat
        self.n_tril = d_feat * (d_feat - 1) // 2
        self.net = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.LayerNorm(in_dim),
            nn.SiLU(),
            nn.Linear(in_dim, 2 * d_feat + self.n_tril),
        )
        rows, cols = torch.tril_indices(d_feat, d_feat, offset=-1)
        self.register_buffer("tril_r", rows)
        self.register_buffer("tril_c", cols)

    def forward_scores(
        self, h: torch.Tensor, x: torch.Tensor, df: float = 4.0
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (exact_nll [N, K], entropy_free_deviance [N, K]).
        Entropy-free deviance = (df+D)/(2D) * log(1 + ||L(x-mu)||^2 / df) >= 0 (exact 0 on perfect match!).
        """
        raw = self.net(h)
        d = self.d_feat
        mu = raw[..., :d]
        prec_diag = 0.15 + 5.85 * torch.sigmoid(raw[..., d : 2 * d])
        off = 2.0 * torch.tanh(raw[..., 2 * d :] / 2.0)
        L = torch.diag_embed(prec_diag)
        L[..., self.tril_r, self.tril_c] = off
        r = torch.einsum("nkij,nkj->nki", L, x - mu)
        quad = (r ** 2).sum(dim=-1)  # [N, K]
        log_det_L = torch.log(prec_diag).sum(dim=-1)  # [N, K]
        dev = (0.5 * (df + float(d)) * torch.log1p(quad / df)) / float(d)
        nll = (-log_det_L / float(d)) + dev
        return nll, dev


# =============================================================================
# 3. Architectures: Causal Depth-TF (with Drift Context), ResDelta-TF, BiDepth-LOO-MVT
# =============================================================================
class _CausalDepthMVTV5(nn.Module):
    def __init__(
        self,
        k_steps: int,
        d_feat: int,
        peer_d: int,
        c_dim: int,
        *,
        backbone: str = "tf",
        predict_delta: bool = False,
        add_drift_ctx: bool = True,
        h: int = 64,
    ) -> None:
        super().__init__()
        self.k_steps = k_steps
        self.d_feat = d_feat
        self.backbone = backbone
        self.predict_delta = predict_delta
        self.add_drift_ctx = add_drift_ctx
        in_step = d_feat + (d_feat if add_drift_ctx else 0) + peer_d
        self.start = nn.Parameter(torch.zeros(1, 1, in_step))
        self.register_buffer("d_eye", torch.eye(k_steps))

        if backbone == "gru":
            self.seq_enc = nn.GRU(in_step, h, num_layers=2, batch_first=True, dropout=0.1)
        else:
            self.in_proj = nn.Linear(in_step + k_steps, h)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=h, nhead=4, dim_feedforward=h * 2, dropout=0.1,
                activation="gelu", batch_first=True, norm_first=False,
            )
            self.seq_enc = nn.TransformerEncoder(enc_layer, num_layers=2)
            self.register_buffer("causal_mask", torch.triu(torch.ones(k_steps, k_steps, dtype=torch.bool), diagonal=1))

        self.head = _MVTHeadV5(h + peer_d + c_dim + k_steps, d_feat)

    def forward_both(
        self, x: torch.Tensor, p: torch.Tensor, c: torch.Tensor, df: float = 4.0
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        n = x.shape[0]
        if self.add_drift_ctx:
            drift = x - x[:, :1, :]  # cumulative depth drift Z_j - Z_0 (captures CP late-vs-early slope!)
            seq = torch.cat([x, drift, p], dim=-1)
        else:
            seq = torch.cat([x, p], dim=-1)
        shifted = torch.cat([self.start.expand(n, 1, -1), seq[:, :-1, :]], dim=1)
        doh = self.d_eye.unsqueeze(0).expand(n, -1, -1)
        if self.backbone == "gru":
            u, _ = self.seq_enc(shifted)
        else:
            u = self.seq_enc(self.in_proj(torch.cat([shifted, doh], dim=-1)), mask=self.causal_mask)
        cr = c.unsqueeze(1).expand(n, self.k_steps, -1)
        h_all = torch.cat([u, p, cr, doh], dim=-1)
        if self.predict_delta:
            prev = torch.cat([torch.zeros_like(x[:, :1, :]), x[:, :-1, :]], dim=1)
            target = x - prev
        else:
            target = x
        return self.head.forward_scores(h_all, target, df=df)


class _BiDepthLOOMVT(nn.Module):
    """R5-C: Bidirectional Leave-One-Layer-Out Full-Covariance MVT!
    At EVERY layer k in 0..K-1, masks out x[:, k] and predicts P(Z_k | Z_{!=k}, peer_k, role)
    using a Transformer encoder with diagonal-masked self-attention (exact zero self-leakage in 1 pass!).
    """
    def __init__(self, k_steps: int, d_feat: int, peer_d: int, c_dim: int, h: int = 64) -> None:
        super().__init__()
        self.k_steps = k_steps
        self.d_feat = d_feat
        self.kv_proj = nn.Linear(d_feat + peer_d + k_steps, h)
        self.q_proj = nn.Linear(peer_d + c_dim + k_steps, h)
        # 1st layer: strictly diagonal-masked cross-attention (query k sees ONLY keys j != k!)
        self.cross = nn.MultiheadAttention(h, num_heads=4, dropout=0.1, batch_first=True)
        self.norm1 = nn.LayerNorm(h)
        self.ff1 = nn.Sequential(nn.Linear(h, h * 2), nn.GELU(), nn.Linear(h * 2, h))
        self.norm2 = nn.LayerNorm(h)
        # Pre-encoder on all layers' peer+x to enrich neighbor representations
        self.pre_enc = nn.Sequential(nn.Linear(d_feat + peer_d + k_steps, h), nn.LayerNorm(h), nn.SiLU(), nn.Linear(h, h))
        self.register_buffer("d_eye", torch.eye(k_steps))
        self.register_buffer("diag_mask", torch.eye(k_steps, dtype=torch.bool))
        self.head = _MVTHeadV5(h + peer_d + c_dim + k_steps, d_feat)

    def forward_both(
        self, x: torch.Tensor, p: torch.Tensor, c: torch.Tensor, df: float = 4.0
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        n = x.shape[0]
        doh = self.d_eye.unsqueeze(0).expand(n, -1, -1)
        cr = c.unsqueeze(1).expand(n, self.k_steps, -1)
        kv = self.pre_enc(torch.cat([x, p, doh], dim=-1))       # [N, K, H] (each pos j depends ONLY on pos j!)
        q = self.q_proj(torch.cat([p, cr, doh], dim=-1))        # [N, K, H] (ZERO dependence on x[:, k]!)
        # Strictly leave-one-layer-out attention: pos k attends ONLY to j != k!
        att, _ = self.cross(q, kv, kv, attn_mask=self.diag_mask, need_weights=False)
        u = self.norm1(q + att)
        u = self.norm2(u + self.ff1(u))
        h_all = torch.cat([u, p, cr, doh], dim=-1)
        return self.head.forward_scores(h_all, x, df=df)


# =============================================================================
# 4. Trainer with Optional R5-D Clean-Trajectory Domain Randomization!
# =============================================================================
class V5Detector:
    def __init__(
        self,
        *,
        arch: str = "tf",           # "gru", "tf", "resdelta_tf", "bidepth"
        add_drift_ctx: bool = True,
        domain_rand: bool = False,  # R5-D clean-trajectory domain randomization
        df: float = 4.0,
        epochs: int = 90,
        seed: int = 42,
        device: str = "cuda",
    ) -> None:
        self.arch = arch
        self.add_drift_ctx = add_drift_ctx
        self.domain_rand = domain_rand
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
        if self.arch == "bidepth":
            self.net = _BiDepthLOOMVT(k, d, pn.shape[2], cn.shape[1], h=64).to(self.device)
        elif self.arch == "resdelta_tf":
            self.net = _CausalDepthMVTV5(k, d, pn.shape[2], cn.shape[1], backbone="tf", predict_delta=True, add_drift_ctx=self.add_drift_ctx).to(self.device)
        elif self.arch == "resdelta_gru":
            self.net = _CausalDepthMVTV5(k, d, pn.shape[2], cn.shape[1], backbone="gru", predict_delta=True, add_drift_ctx=self.add_drift_ctx).to(self.device)
        else:
            self.net = _CausalDepthMVTV5(k, d, pn.shape[2], cn.shape[1], backbone=self.arch, predict_delta=False, add_drift_ctx=self.add_drift_ctx).to(self.device)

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
                if self.domain_rand:
                    # Clean-only domain randomization: smooth feature-scale & constant depth-offset jitter
                    # applied identically across ALL layers k (simulating cross-dataset baseline shift!)
                    bs = xb.shape[0]
                    scale = torch.exp(0.20 * torch.randn((bs, 1, d), device=self.device)).clamp(0.65, 1.55)
                    shift = 0.25 * torch.randn((bs, 1, d), device=self.device)
                    xb = (xb * scale + shift).clamp(-6.0, 6.0)
                    # Same shift/scale on peer median channel (first d channels of pb)
                    pb = pb.clone()
                    pb[:, :, :d] = (pb[:, :, :d] * scale + shift).clamp(-6.0, 6.0)
                    pb[:, :, d:] = (pb[:, :, d:] * scale).clamp(-6.0, 6.0)
                nll, _ = self.net.forward_both(xb, pb, cb, df=self.df)
                loss = nll.mean()
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0); opt.step()
            sched.step()
        self.net.eval()

    @torch.inference_mode()
    def score_both_matrices(self, vs) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Returns (list of [M, K] exact NLL, list of [M, K] entropy-free whitened deviance)."""
        xn, pn, cn = self._pack(vs, fit=False)
        n, k, _ = xn.shape
        out_nll = np.zeros((n, k), dtype=np.float64)
        out_dev = np.zeros((n, k), dtype=np.float64)
        self.net.eval()
        for s in range(0, n, 256):
            e = min(n, s + 256)
            nll, dev = self.net.forward_both(
                torch.from_numpy(xn[s:e]).to(self.device),
                torch.from_numpy(pn[s:e]).to(self.device),
                torch.from_numpy(cn[s:e]).to(self.device),
                df=self.df,
            )
            out_nll[s:e] = nll.cpu().numpy()
            out_dev[s:e] = dev.cpu().numpy()
        splits = np.cumsum([v["z_raw"].shape[0] for v in vs[:-1]])
        return (
            [arr for arr in np.split(out_nll, splits)],
            [arr for arr in np.split(out_dev, splits)],
        )


def reduce_layers(mats: Sequence[np.ndarray], lmode: str, is_dev: bool) -> List[np.ndarray]:
    out = []
    for mat in mats:
        if lmode == "k0_all":
            v = mat.mean(axis=1)
        elif lmode == "k1_trans":
            v = mat[:, 1:].mean(axis=1)
        elif lmode == "k2_late":
            v = mat[:, 2:].mean(axis=1)
        elif lmode == "k1_maxmean":
            # Sharp layer-onset + sustained trajectory average
            sub = mat[:, 1:]
            v = 0.7 * sub.mean(axis=1) + 0.3 * sub.max(axis=1)
        else:
            raise ValueError(lmode)
        # Deviance is ALREADY strictly >= 0 with exact 0 floor! Only NLL needs +3.0 shift.
        out.append(np.maximum(v, 1e-4) if is_dev else np.maximum(v + 3.0, 0.05))
    return out


def eval_v5(
    cal_vs, cal_sc, test_recs, te_c_vs, te_c_sc, te_p_vs, te_p_sc,
    *, agg: str = "raw_max", alpha: float = 0.10,
) -> Dict[str, float]:
    def _nu(v, s):
        m = v["is_non_user"]
        return (np.where(m)[0], s[m]) if m.any() else (np.arange(len(s)), s)

    def _agg(a: np.ndarray) -> Tuple[np.ndarray, float]:
        med = float(np.median(a))
        q20 = float(np.quantile(a, 0.20))
        sa = np.sort(a)
        top2 = float(sa[-2:].mean()) if len(sa) >= 2 else float(sa[-1])
        if agg == "raw_max":
            return a, float(a.max())
        elif agg == "raw_top2":
            # Rewards trajectories with 1 strong OR 2+ polluted turns (CP/BFCL!)
            return a, 0.7 * float(a.max()) + 0.3 * top2
        elif agg == "log_ratio":
            r = np.log((np.maximum(a, 0.0) + 0.1) / (max(med, 0.0) + 0.1))
            return r, float(r.max())
        elif agg == "log_ratio_q20":
            r = np.log((np.maximum(a, 0.0) + 0.1) / (max(q20, 0.0) + 0.1))
            return r, float(r.max())
        elif agg == "top2_q20":
            r = np.log((np.maximum(a, 0.0) + 0.1) / (max(q20, 0.0) + 0.1))
            sr = np.sort(r)
            t2 = float(sr[-2:].mean()) if len(sr) >= 2 else float(sr[-1])
            return r, 0.7 * float(r.max()) + 0.3 * t2
        elif agg == "excess_q20":
            r = a - q20
            return r, float(r.max())
        raise ValueError(agg)

    cal_t = np.array([_agg(_nu(v, s)[1])[1] for v, s in zip(cal_vs, cal_sc)])
    n_cal = len(cal_t)
    pv = lambda val: float((1 + int((cal_t >= val).sum())) / (n_cal + 1))

    h1s, cgts, fprs = [], [], []
    ev_y, ev_s, tr_y, tr_s = [], [], [], []
    for rec, cv, cs, pv_v, ps in zip(test_recs, te_c_vs, te_c_sc, te_p_vs, te_p_sc):
        c_idx, c_sub = _nu(cv, cs)
        p_idx, p_sub = _nu(pv_v, ps)
        rc, tc = _agg(c_sub)
        rp, tp = _agg(p_sub)
        fc, fp = int(pv(tc) <= alpha), int(pv(tp) <= alpha)
        truth = set(rec.get("positive") or [])
        if truth:
            h1 = int(int(p_idx[int(np.argmax(rp))]) in truth)
            h1s.append(h1)
            cgts.append(int(h1 == 1 and fp == 1))
        else:
            cgts.append(0)
        fprs.append(fc)
        tr_y.extend([0, 1]); tr_s.extend([tc, tp])
        ev_y.extend([0] * len(rc)); ev_s.extend(rc.tolist())
        ev_y.extend([1 if int(orig_i) in truth else 0 for orig_i in p_idx]); ev_s.extend(rp.tolist())

    return {
        "hit1": float(np.mean(h1s)) if h1s else 0.0,
        "caught": float(np.mean(cgts)),
        "fpr": float(np.mean(fprs)),
        "evAUC": _auroc(ev_y, ev_s),
        "trAUC": _auroc(tr_y, tr_s),
    }


def run_candidate(name: str, raw_all: dict, *, role_bal: bool, kw: dict, t0: float):
    builder = build_role_balanced_view if role_bal else (lambda v: build_sweetspot_view(v, len_free=True))
    loaded = {}
    for d in DS:
        recs = raw_all[d]
        fit = [r for r in recs if r["split"] == "fit"]
        cal = [r for r in recs if r["split"] == "cal"]
        test = [r for r in recs if r["split"] == "test"]
        loaded[d] = {
            "fit": fit, "cal": cal, "test": test,
            "fit_v": [builder(r["clean"]) for r in fit],
            "cal_v": [builder(r["clean"]) for r in cal],
            "te_c":  [builder(r["clean"]) for r in test],
            "te_p":  [builder(r["polluted"]) for r in test],
        }
    print(f"\n================ {name} ({time.time()-t0:.0f}s) ================", flush=True)
    cache_1to1 = {}
    for src in DS:
        det = V5Detector(**kw, device="cuda")
        det.fit(loaded[src]["fit_v"])
        cache_1to1[(src, "cal")] = det.score_both_matrices(loaded[src]["cal_v"])
        for tgt in DS:
            cache_1to1[(src, tgt, "c")] = det.score_both_matrices(loaded[tgt]["te_c"])
            cache_1to1[(src, tgt, "p")] = det.score_both_matrices(loaded[tgt]["te_p"])

    lodo_cache = {}
    for tgt in DS:
        fit_3 = [v for s in DS if s != tgt for v in loaded[s]["fit_v"]]
        cal_3 = [v for s in DS if s != tgt for v in loaded[s]["cal_v"]]
        det = V5Detector(**kw, device="cuda")
        det.fit(fit_3)
        lodo_cache[tgt] = (
            cal_3,
            det.score_both_matrices(cal_3),
            det.score_both_matrices(loaded[tgt]["te_c"]),
            det.score_both_matrices(loaded[tgt]["te_p"]),
        )

    for stype, sidx, is_dev in (("NLL", 0, False), ("DEV", 1, True)):
        for lmode in ("k1_trans", "k2_late"):
            if kw.get("arch") == "bidepth" and lmode == "k2_late":
                lmode = "k0_all"
            for agg in ("raw_max", "raw_top2", "log_ratio", "log_ratio_q20", "top2_q20"):
                if stype == "NLL" and agg in ("raw_top2", "top2_q20"):
                    continue
                in_r, od_r, lo_r = [], [], []
                lo_per = {}
                for src in DS:
                    cs = reduce_layers(cache_1to1[(src, "cal")][sidx], lmode, is_dev)
                    for tgt in DS:
                        tc = reduce_layers(cache_1to1[(src, tgt, "c")][sidx], lmode, is_dev)
                        tp = reduce_layers(cache_1to1[(src, tgt, "p")][sidx], lmode, is_dev)
                        m = eval_v5(loaded[src]["cal_v"], cs, loaded[tgt]["test"], loaded[tgt]["te_c"], tc, loaded[tgt]["te_p"], tp, agg=agg)
                        (in_r if src == tgt else od_r).append(m)
                for tgt in DS:
                    cal_3, cn, tcn, tpn = lodo_cache[tgt]
                    m = eval_v5(
                        cal_3, reduce_layers(cn[sidx], lmode, is_dev),
                        loaded[tgt]["test"], loaded[tgt]["te_c"], reduce_layers(tcn[sidx], lmode, is_dev),
                        loaded[tgt]["te_p"], reduce_layers(tpn[sidx], lmode, is_dev), agg=agg,
                    )
                    lo_r.append(m); lo_per[tgt] = m
                print(
                    f"  [{stype}|{lmode:8s}|{agg:13s}] "
                    f"IN: H1={np.mean([x['hit1'] for x in in_r])*100:4.1f} C={np.mean([x['caught'] for x in in_r])*100:4.1f} "
                    f"F={np.mean([x['fpr'] for x in in_r])*100:4.1f} E={np.mean([x['evAUC'] for x in in_r]):.3f} T={np.mean([x['trAUC'] for x in in_r]):.3f} | "
                    f"1to1: H1={np.mean([x['hit1'] for x in od_r])*100:4.1f} C={np.mean([x['caught'] for x in od_r])*100:4.1f} "
                    f"F={np.mean([x['fpr'] for x in od_r])*100:4.1f} E={np.mean([x['evAUC'] for x in od_r]):.3f} T={np.mean([x['trAUC'] for x in od_r]):.3f} | "
                    f"LODO: H1={np.mean([x['hit1'] for x in lo_r])*100:4.1f} C={np.mean([x['caught'] for x in lo_r])*100:4.1f} "
                    f"F={np.mean([x['fpr'] for x in lo_r])*100:4.1f} E={np.mean([x['evAUC'] for x in lo_r]):.3f} T={np.mean([x['trAUC'] for x in lo_r]):.3f}",
                    flush=True,
                )
                if stype == "DEV" and agg in ("raw_max", "log_ratio_q20") and lmode in ("k1_trans", "k0_all"):
                    print(
                        f"    LODO({stype}|{agg}): "
                        + " | ".join(f"{t}:H1={lo_per[t]['hit1']*100:.1f}/E={lo_per[t]['evAUC']:.2f}/T={lo_per[t]['trAUC']:.2f}/F={lo_per[t]['fpr']*100:.0f}/C={lo_per[t]['caught']*100:.1f}" for t in DS),
                        flush=True,
                    )


def main():
    cache_dir = Path("results/agentflow_traj/caches/qwen3_1.7b")
    raw_all = {d: torch.load(cache_dir / f"{d}.pt", map_location="cpu", weights_only=False)["records"] for d in DS}
    t0 = time.time()
    # 1. R5-A anchor: exact N3 DepthTF scored with BOTH NLL vs Entropy-Free DEV!
    run_candidate("R5_1_DepthTF_Drift_Base", raw_all, role_bal=False, kw=dict(arch="tf", add_drift_ctx=True, domain_rand=False), t0=t0)
    # 2. R5-B: Role-Balanced Centering (fixes CP 2:1:1 vs BFCL/IPI/Inj 1:1:1!)
    run_candidate("R5_2_DepthTF_RoleBal",    raw_all, role_bal=True,  kw=dict(arch="tf", add_drift_ctx=True, domain_rand=False), t0=t0)
    # 3. R5-D: Clean-Trajectory Domain Randomization + RoleBal + DepthTF
    run_candidate("R5_3_DepthTF_RoleBal_DR", raw_all, role_bal=True,  kw=dict(arch="tf", add_drift_ctx=True, domain_rand=True),  t0=t0)
    # 4. R5-B+D on ResDelta-TF (Causal Depth Kinematics Transformer + RoleBal + DR!)
    run_candidate("R5_4_ResDeltaTF_RoleBal_DR", raw_all, role_bal=True, kw=dict(arch="resdelta_tf", add_drift_ctx=True, domain_rand=True), t0=t0)
    # 5. R5-C: Bidirectional Leave-One-Layer-Out MVT (`BiDepth-LOO-MVT`) + RoleBal + DR!
    run_candidate("R5_5_BiDepth_LOO_MVT_DR", raw_all, role_bal=True,  kw=dict(arch="bidepth", add_drift_ctx=False, domain_rand=True), t0=t0)


if __name__ == "__main__":
    main()
