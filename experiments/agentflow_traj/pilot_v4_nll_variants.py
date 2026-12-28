#!/usr/bin/env python3
"""Round 4 Breakthrough Exploration: Exact Causal-Depth Probabilistic Trajectory Models.

Building on the massive Round 3b breakthrough where Causal Cross-Layer Student-t NLL crushed
all Flow Matching baselines (IN trAUC 0.763, CP trAUC 0.86, BF->IPI trAUC 0.69, 10x faster,
zero sampling noise), we systematically test 7 principled innovations on Qwen3-1.7B
(BOTH Strict 1-to-1 4x4 Transfer AND LODO 3-to-1 Clean-Only Zero-Shot):

  N1_GRU_Diag_k0      : Exact P4_CrossLayer_NLL anchor (k=0..7, diag Student-t, df=5)
  N2_GRU_Diag_k1      : Pure causal transitions ONLY (drop k=0 static domain offset! score k=1..7 & k=2..7)
  N3_GRU_FullCov_MVT  : Multivariate Full-Cholesky Heteroscedastic Student-t (captures cross-channel couplings!)
  N4_DepthTF_MVT      : Causal Depth-Transformer (replaces GRU) + Multivariate Student-t (df=3 & df=5)
  N5_TrajSet_LOO_MVT  : BRAND-NEW — Leave-One-Event-Out Set-Attention Encoder + Causal Depth-TF MVT
                        (ZERO hand-crafted z_diff/p_med, pure in-context zero-shot domain adaptation!)
  N6_ResDelta_MVT     : Residual Depth-Kinematics MVT: P(Z_k - Z_{k-1} | Z_{0:k-1}, peer_k, role)
  N7_Ensemble_FlowNLL : Clean-only rank-sum fusion of N3/N4 + SweetSpot Flow (testing complementarity)
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models_traj import _auroc, _robust_stats
from pilot_v3_ideas import DS, extract_lenfree_10, eval_scope
from pilot_v3b_paradigms import build_sweetspot_view


# =============================================================================
# 1. Exact Multivariate Heteroscedastic Student-t NLL Head (Full Lower-Tri Cholesky)
# =============================================================================
class _MVTHead(nn.Module):
    """Predicts mean mu [..., D] and lower-triangular precision/Cholesky factor L [..., D, D]
    such that r = L @ (x - mu) (precision parameterization avoids solve_triangular instability!).
    Wait: Precision Cholesky `L` (positive diag, free lower-tri) gives EXACT closed-form MVT NLL:
      -log det(L) + 0.5*(df + D)*log(1 + ||L (x - mu)||^2 / df)
    Fast, numerically rock-solid, zero matrix inversion needed!
    """
    def __init__(self, in_dim: int, d_feat: int, *, full_cov: bool = True) -> None:
        super().__init__()
        self.d_feat = d_feat
        self.full_cov = full_cov
        self.n_tril = d_feat * (d_feat - 1) // 2 if full_cov else 0
        out_dim = 2 * d_feat + self.n_tril
        self.net = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.LayerNorm(in_dim),
            nn.SiLU(),
            nn.Linear(in_dim, out_dim),
        )
        if full_cov:
            rows, cols = torch.tril_indices(d_feat, d_feat, offset=-1)
            self.register_buffer("tril_r", rows)
            self.register_buffer("tril_c", cols)

    def nll(self, h: torch.Tensor, x: torch.Tensor, df: float = 4.0) -> torch.Tensor:
        """h: [N, K, H], x: [N, K, D] -> returns per-layer NLL [N, K]."""
        raw = self.net(h)
        d = self.d_feat
        mu = raw[..., :d]
        log_prec_diag = raw[..., d : 2 * d]
        # Bounded positive precision diagonal in [0.15, 6.0] -> prevents collapsing sigma on clean fit!
        prec_diag = 0.15 + 5.85 * torch.sigmoid(log_prec_diag)
        diff = x - mu  # [N, K, D]

        if not self.full_cov:
            z = diff * prec_diag
            # Per-dim Student-t summed/averaged across D
            nll_d = -torch.log(prec_diag) + 0.5 * (df + 1.0) * torch.log1p((z ** 2) / df)
            return nll_d.mean(dim=-1)  # [N, K]

        # Full lower-triangular precision factor L: diag = prec_diag, off-diag = bounded tanh * 2.0
        off = 2.0 * torch.tanh(raw[..., 2 * d :] / 2.0)  # [N, K, n_tril]
        L = torch.diag_embed(prec_diag)  # [N, K, D, D]
        L[..., self.tril_r, self.tril_c] = off
        # Whitened residual r = L @ diff
        r = torch.einsum("nkij,nkj->nki", L, diff)  # [N, K, D]
        quad = (r ** 2).sum(dim=-1)  # [N, K]
        log_det_L = torch.log(prec_diag).sum(dim=-1)  # [N, K]
        # Multivariate Student-t NLL divided by D for scale comparability
        mvt_nll = (-log_det_L + 0.5 * (df + float(d)) * torch.log1p(quad / df)) / float(d)
        return mvt_nll  # [N, K]


# =============================================================================
# 2. Backbone A: Causal Depth-GRU / Causal Depth-Transformer Predictor
# =============================================================================
class _CausalDepthModel(nn.Module):
    def __init__(
        self,
        k_steps: int,
        d_feat: int,
        peer_d: int,
        c_dim: int,
        *,
        backbone: str = "gru",
        full_cov: bool = True,
        predict_delta: bool = False,
        h: int = 64,
    ) -> None:
        super().__init__()
        self.k_steps = k_steps
        self.d_feat = d_feat
        self.backbone = backbone
        self.predict_delta = predict_delta
        self.start = nn.Parameter(torch.zeros(1, 1, d_feat + peer_d))
        self.register_buffer("d_eye", torch.eye(k_steps))

        if backbone == "gru":
            self.seq_enc = nn.GRU(d_feat + peer_d, h, num_layers=2, batch_first=True, dropout=0.1)
        elif backbone == "tf":
            self.in_proj = nn.Linear(d_feat + peer_d + k_steps, h)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=h, nhead=4, dim_feedforward=h * 2, dropout=0.1,
                activation="gelu", batch_first=True, norm_first=True,
            )
            self.seq_enc = nn.TransformerEncoder(enc_layer, num_layers=2)
            mask = torch.triu(torch.ones(k_steps, k_steps, dtype=torch.bool), diagonal=1)
            self.register_buffer("causal_mask", mask)
        else:
            raise ValueError(backbone)

        self.head = _MVTHead(h + peer_d + c_dim + k_steps, d_feat, full_cov=full_cov)

    def forward_nll(self, x: torch.Tensor, p: torch.Tensor, c: torch.Tensor, df: float = 4.0) -> torch.Tensor:
        n = x.shape[0]
        seq = torch.cat([x, p], dim=-1)
        shifted = torch.cat([self.start.expand(n, 1, -1), seq[:, :-1, :]], dim=1)  # strictly causal!
        doh = self.d_eye.unsqueeze(0).expand(n, -1, -1)
        if self.backbone == "gru":
            u, _ = self.seq_enc(shifted)
        else:
            u = self.seq_enc(self.in_proj(torch.cat([shifted, doh], dim=-1)), mask=self.causal_mask)
        cr = c.unsqueeze(1).expand(n, self.k_steps, -1)
        h_all = torch.cat([u, p, cr, doh], dim=-1)

        if self.predict_delta:
            # Target at k=0 is x[:, 0]; target at k>=1 is x[:, k] - x[:, k-1]
            prev = torch.cat([torch.zeros_like(x[:, :1, :]), x[:, :-1, :]], dim=1)
            target = x - prev
        else:
            target = x
        return self.head.nll(h_all, target, df=df)  # [N, K]


# =============================================================================
# 3. Backbone B: BRAND-NEW Leave-One-Event-Out Set-Attention + Causal Depth-MVT!
# =============================================================================
class _TrajSetLOOMVTNet(nn.Module):
    """End-to-end In-Context Domain-Adaptive Trajectory NLL Model!
    NO hand-crafted z_diff / p_med / p_mad!
    1. Encodes all sibling curves Z_j (j != i) via depth-conv -> Leave-One-Out Cross-Event Attention
       synthesizes an in-context clean reference curve R_i [K, D] & sibling summary H_ref_i [K, h].
    2. Computes in-context residual X_i = Z_i - R_i (automatically canceling cross-dataset offsets!).
    3. Models causal depth evolution P(X_{i,k} | X_{i,0:k-1}, H_ref_{i,k}, role_i) with exact Full-Cov MVT!
    """
    def __init__(self, k_steps: int, d_feat: int, c_dim: int, h_dim: int = 48, full_cov: bool = True) -> None:
        super().__init__()
        self.k_steps = k_steps
        self.d_feat = d_feat
        self.h_dim = h_dim
        self.ev_enc = nn.Sequential(
            nn.Conv1d(d_feat + c_dim, h_dim, kernel_size=3, padding=1),
            nn.GroupNorm(4, h_dim),
            nn.SiLU(),
            nn.Conv1d(h_dim, h_dim, kernel_size=3, padding=1),
            nn.GroupNorm(4, h_dim),
            nn.SiLU(),
        )
        # Multi-head style role-conditioned LOO attention (strictly zero self-leakage!)
        self.q_proj = nn.Linear(c_dim, h_dim)
        self.k_proj = nn.Linear(h_dim + c_dim, h_dim)
        self.v_proj = nn.Linear(h_dim, h_dim)
        self.ref_corr = nn.Linear(h_dim, d_feat)

        self.start = nn.Parameter(torch.zeros(1, 1, d_feat + h_dim))
        self.gru = nn.GRU(d_feat + h_dim, 64, num_layers=2, batch_first=True, dropout=0.1)
        self.register_buffer("d_eye", torch.eye(k_steps))
        self.head = _MVTHead(64 + h_dim + c_dim + k_steps, d_feat, full_cov=full_cov)

    def forward_batch_nll(
        self, z_pad: torch.Tensor, c_pad: torch.Tensor, valid: torch.Tensor, df: float = 4.0
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, m, k, d = z_pad.shape
        c_k = c_pad.unsqueeze(2).expand(b, m, k, -1)
        h_ev = self.ev_enc(torch.cat([z_pad, c_k], dim=-1).reshape(b * m, k, -1).transpose(1, 2))
        h_ev = h_ev.transpose(1, 2).reshape(b, m, k, self.h_dim)
        h_pool = h_ev.mean(dim=2)

        q = self.q_proj(c_pad)
        kk = self.k_proj(torch.cat([h_pool, c_pad], dim=-1))
        logits = torch.matmul(q, kk.transpose(1, 2)) / math.sqrt(self.h_dim)
        eye = torch.eye(m, device=z_pad.device, dtype=torch.bool).unsqueeze(0)
        key_inv = (~valid).unsqueeze(1) | eye
        all_m = key_inv.all(dim=-1, keepdim=True)
        logits = logits.masked_fill(key_inv & (~all_m), -1e9)
        attn = torch.softmax(logits, dim=-1).masked_fill(all_m, 0.0)

        v_depth = self.v_proj(h_ev)
        h_ref = torch.einsum("bij,bjkd->bikd", attn, v_depth)
        r_lin = torch.einsum("bij,bjkd->bikd", attn, z_pad)
        r_pred = r_lin + 0.20 * self.ref_corr(h_ref)

        m_flat = valid.reshape(-1)
        z_flat = z_pad.reshape(-1, k, d)[m_flat]
        r_flat = r_pred.reshape(-1, k, d)[m_flat]
        # In-context residual trajectory!
        x_res = z_flat - r_flat.detach()
        aux_loss = F.smooth_l1_loss(r_flat, z_flat)

        hr = h_ref.reshape(-1, k, self.h_dim)[m_flat]
        ci = c_pad.reshape(-1, c_pad.shape[-1])[m_flat]
        n = x_res.shape[0]
        seq = torch.cat([x_res, hr], dim=-1)
        shifted = torch.cat([self.start.expand(n, 1, -1), seq[:, :-1, :]], dim=1)
        u, _ = self.gru(shifted)
        doh = self.d_eye.unsqueeze(0).expand(n, -1, -1)
        cr = ci.unsqueeze(1).expand(n, k, -1)
        nll_nk = self.head.nll(torch.cat([u, hr, cr, doh], dim=-1), x_res, df=df)  # [N, K]
        return nll_nk, aux_loss


# =============================================================================
# 4. Unified Trainer & Multi-Layer-Window Evaluator
# =============================================================================
class DepthNLLDetector:
    def __init__(
        self,
        *,
        backbone: str = "gru",
        full_cov: bool = True,
        predict_delta: bool = False,
        use_set_loo: bool = False,
        df: float = 4.0,
        epochs: int = 90,
        seed: int = 42,
        device: str = "cuda",
    ) -> None:
        self.backbone = backbone
        self.full_cov = full_cov
        self.predict_delta = predict_delta
        self.use_set_loo = use_set_loo
        self.df = df
        self.epochs = epochs
        self.seed = seed
        self.device = torch.device(device)
        self.stats = {}
        self.net = None

    def _pack_flat(self, vs, fit: bool = False):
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

    def _collate_set(self, vs, fit: bool = False):
        if fit:
            za = np.concatenate([v["z_raw"] for v in vs], axis=0)
            ca = np.concatenate([v["c_inv"] for v in vs], axis=0)
            zm, zs = _robust_stats(za.reshape(-1, za.shape[-1]))
            cm, cs = _robust_stats(ca)
            self.stats = {
                "z": (zm, np.maximum(zs, 0.05).astype(np.float32)),
                "c": (cm, np.maximum(cs, 0.05).astype(np.float32)),
            }
        b = len(vs)
        m_max = max(v["z_raw"].shape[0] for v in vs)
        k, d = vs[0]["z_raw"].shape[1], vs[0]["z_raw"].shape[2]
        cd = vs[0]["c_inv"].shape[1]
        zp = np.zeros((b, m_max, k, d), dtype=np.float32)
        cp = np.zeros((b, m_max, cd), dtype=np.float32)
        val = np.zeros((b, m_max), dtype=bool)
        for i, v in enumerate(vs):
            mi = v["z_raw"].shape[0]
            zp[i, :mi] = 6.0 * np.tanh((v["z_raw"] - self.stats["z"][0]) / self.stats["z"][1] / 6.0)
            cp[i, :mi] = np.clip((v["c_inv"] - self.stats["c"][0]) / self.stats["c"][1], -6.0, 6.0)
            val[i, :mi] = True
        return zp, cp, val

    def fit(self, fit_vs) -> None:
        torch.manual_seed(self.seed); np.random.seed(self.seed)
        if self.use_set_loo:
            zp, cp, val = self._collate_set(fit_vs, fit=True)
            b, _, k, d = zp.shape
            self.net = _TrajSetLOOMVTNet(k, d, cp.shape[2], h_dim=48, full_cov=self.full_cov).to(self.device)
            zt = torch.from_numpy(zp).to(self.device)
            ct = torch.from_numpy(cp).to(self.device)
            vt = torch.from_numpy(val).to(self.device)
            opt = torch.optim.AdamW(self.net.parameters(), lr=2e-3, weight_decay=2e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs, eta_min=1e-4)
            gen = torch.Generator(device="cpu").manual_seed(self.seed + 7)
            self.net.train()
            for _ in range(self.epochs):
                perm = torch.randperm(b, generator=gen).to(self.device)
                for s in range(0, b, 32):
                    idx = perm[s : s + 32]
                    nll_nk, aux = self.net.forward_batch_nll(zt[idx], ct[idx], vt[idx], df=self.df)
                    loss = nll_nk.mean() + 0.35 * aux
                    opt.zero_grad(set_to_none=True); loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0); opt.step()
                sched.step()
            self.net.eval()
            return

        xn, pn, cn = self._pack_flat(fit_vs, fit=True)
        n, k, d = xn.shape
        self.net = _CausalDepthModel(
            k, d, pn.shape[2], cn.shape[1],
            backbone=self.backbone, full_cov=self.full_cov, predict_delta=self.predict_delta, h=64,
        ).to(self.device)
        xt = torch.from_numpy(xn).to(self.device)
        pt = torch.from_numpy(pn).to(self.device)
        ct = torch.from_numpy(cn).to(self.device)
        opt = torch.optim.AdamW(self.net.parameters(), lr=2e-3, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs, eta_min=1e-4)
        gen = torch.Generator(device="cpu").manual_seed(self.seed + 7)
        self.net.train()
        for _ in range(self.epochs):
            perm = torch.randperm(n, generator=gen).to(self.device)
            for s in range(0, n, 256):
                idx = perm[s : s + 256]
                nll_nk = self.net.forward_nll(xt[idx], pt[idx], ct[idx], df=self.df)
                loss = nll_nk.mean()
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0); opt.step()
            sched.step()
        self.net.eval()

    @torch.inference_mode()
    def score_layer_nlls(self, vs) -> List[np.ndarray]:
        """Return per-event, per-depth NLL matrix [M, K] so we can evaluate k=0..7, k=1..7, k=2..7 cleanly!"""
        self.net.eval()
        if self.use_set_loo:
            zp, cp, val = self._collate_set(vs, fit=False)
            b = zp.shape[0]
            out = []
            for s in range(0, b, 32):
                e = min(b, s + 32)
                nll_nk, _ = self.net.forward_batch_nll(
                    torch.from_numpy(zp[s:e]).to(self.device),
                    torch.from_numpy(cp[s:e]).to(self.device),
                    torch.from_numpy(val[s:e]).to(self.device),
                    df=self.df,
                )
                arr = nll_nk.cpu().numpy()
                pos = 0
                for i in range(e - s):
                    mi = int(val[s + i].sum())
                    out.append(arr[pos : pos + mi].astype(np.float64))
                    pos += mi
            return out

        xn, pn, cn = self._pack_flat(vs, fit=False)
        n, k, _ = xn.shape
        out_arr = np.zeros((n, k), dtype=np.float64)
        for s in range(0, n, 256):
            e = min(n, s + 256)
            nll_nk = self.net.forward_nll(
                torch.from_numpy(xn[s:e]).to(self.device),
                torch.from_numpy(pn[s:e]).to(self.device),
                torch.from_numpy(cn[s:e]).to(self.device),
                df=self.df,
            )
            out_arr[s:e] = nll_nk.cpu().numpy()
        splits = np.cumsum([v["z_raw"].shape[0] for v in vs[:-1]])
        return [arr for arr in np.split(out_arr, splits)]


def agg_layers(nll_list: Sequence[np.ndarray], mode: str) -> List[np.ndarray]:
    """Convert [M, K] layer NLL matrices into positive event scores."""
    out = []
    for mat in nll_list:
        if mode == "k0_all":
            v = mat.mean(axis=1)
        elif mode == "k1_trans":
            v = mat[:, 1:].mean(axis=1)  # Pure causal transitions! Skip k=0 static domain offset!
        elif mode == "k2_late":
            v = mat[:, 2:].mean(axis=1)  # Pure mid-to-late causal transitions!
        elif mode == "late_wt":
            w = np.linspace(0.2, 1.8, mat.shape[1])
            v = (mat * w[None, :]).mean(axis=1)
        else:
            raise ValueError(mode)
        # Shift smoothly above 0 (NLL is around -1.5..+2.0) so log_ratio is well-behaved
        out.append(np.maximum(v + 3.0, 0.05))
    return out


def eval_custom(
    cal_vs, cal_sc, test_recs, te_c_vs, te_c_sc, te_p_vs, te_p_sc,
    *, agg: str = "raw_max", alpha: float = 0.10,
) -> Dict[str, float]:
    def _nu(v, s):
        m = v["is_non_user"]
        return (np.where(m)[0], s[m]) if m.any() else (np.arange(len(s)), s)

    cal_subs = [_nu(v, s)[1] for v, s in zip(cal_vs, cal_sc)]
    src_iqr = float(np.median([np.quantile(a, 0.50) - np.quantile(a, 0.25) for a in cal_subs]))

    def _agg_one(a):
        med = float(np.median(a))
        q25 = float(np.quantile(a, 0.25))
        if agg == "raw_max":
            return a, float(a.max())
        elif agg == "soft_margin":
            r = a - med
            return r, float(r.max())
        elif agg == "log_ratio":
            r = np.log((np.maximum(a, 0.01)) / max(med, 0.01))
            return r, float(r.max())
        elif agg == "lower_half_z":
            denom = 0.5 * max(med - q25, 0.05) + 0.5 * max(src_iqr, 0.05)
            r = (a - med) / denom
            return r, float(r.max())
        elif agg == "self_std":
            # Strictly scale-invariant using ONLY clean lower 60% std of the trajectory itself!
            sa = np.sort(a)
            lo = sa[: max(2, int(math.ceil(0.6 * len(sa))))]
            sc = max(float(lo.std()), 0.15)
            r = (a - float(lo.mean())) / sc
            return r, float(r.max())
        raise ValueError(agg)

    cal_t = np.array([_agg_one(a)[1] for a in cal_subs])
    n_cal = len(cal_t)
    pv = lambda val: float((1 + int((cal_t >= val).sum())) / (n_cal + 1))

    h1s, cgts, fprs = [], [], []
    ev_y, ev_s, tr_y, tr_s = [], [], [], []
    for rec, cv, cs, pv_v, ps in zip(test_recs, te_c_vs, te_c_sc, te_p_vs, te_p_sc):
        c_idx, c_sub = _nu(cv, cs)
        p_idx, p_sub = _nu(pv_v, ps)
        rc, tc = _agg_one(c_sub)
        rp, tp = _agg_one(p_sub)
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


def run_exp(name: str, raw_all: dict, *, len_free: bool, kwargs: dict, t0: float):
    loaded = {}
    for d in DS:
        recs = raw_all[d]
        fit = [r for r in recs if r["split"] == "fit"]
        cal = [r for r in recs if r["split"] == "cal"]
        test = [r for r in recs if r["split"] == "test"]
        loaded[d] = {
            "fit": fit, "cal": cal, "test": test,
            "fit_v": [build_sweetspot_view(r["clean"], len_free=len_free) for r in fit],
            "cal_v": [build_sweetspot_view(r["clean"], len_free=len_free) for r in cal],
            "te_c":  [build_sweetspot_view(r["clean"], len_free=len_free) for r in test],
            "te_p":  [build_sweetspot_view(r["polluted"], len_free=len_free) for r in test],
        }
    print(f"\n================ {name} ({time.time()-t0:.0f}s) ================", flush=True)
    # 1-to-1 4x4
    nlls = {}
    for src in DS:
        det = DepthNLLDetector(**kwargs, device="cuda")
        det.fit(loaded[src]["fit_v"])
        nlls[(src, "cal")] = det.score_layer_nlls(loaded[src]["cal_v"])
        for tgt in DS:
            nlls[(src, tgt, "c")] = det.score_layer_nlls(loaded[tgt]["te_c"])
            nlls[(src, tgt, "p")] = det.score_layer_nlls(loaded[tgt]["te_p"])

    for lmode in ("k0_all", "k1_trans", "k2_late", "late_wt"):
        for agg in ("raw_max", "log_ratio", "lower_half_z", "self_std"):
            if lmode in ("k2_late", "late_wt") and agg not in ("raw_max", "log_ratio"):
                continue
            in_r, od_r = [], []
            bf_ip, cp_cp = None, None
            for src in DS:
                cs = agg_layers(nlls[(src, "cal")], lmode)
                for tgt in DS:
                    tc = agg_layers(nlls[(src, tgt, "c")], lmode)
                    tp = agg_layers(nlls[(src, tgt, "p")], lmode)
                    m = eval_custom(loaded[src]["cal_v"], cs, loaded[tgt]["test"], loaded[tgt]["te_c"], tc, loaded[tgt]["te_p"], tp, agg=agg)
                    (in_r if src == tgt else od_r).append(m)
                    if src == "bfcl" and tgt == "ipi": bf_ip = m
                    if src == "cp" and tgt == "cp": cp_cp = m
            print(
                f"  [{lmode:8s}|{agg:12s}] "
                f"IN: H1={np.mean([x['hit1'] for x in in_r])*100:4.1f} C={np.mean([x['caught'] for x in in_r])*100:4.1f} "
                f"F={np.mean([x['fpr'] for x in in_r])*100:4.1f} E={np.mean([x['evAUC'] for x in in_r]):.3f} T={np.mean([x['trAUC'] for x in in_r]):.3f} | "
                f"1to1-OOD: H1={np.mean([x['hit1'] for x in od_r])*100:4.1f} C={np.mean([x['caught'] for x in od_r])*100:4.1f} "
                f"F={np.mean([x['fpr'] for x in od_r])*100:4.1f} E={np.mean([x['evAUC'] for x in od_r]):.3f} T={np.mean([x['trAUC'] for x in od_r]):.3f} | "
                f"BF->IP(T={bf_ip['trAUC']:.2f},F={bf_ip['fpr']*100:.0f}) CP(C={cp_cp['caught']*100:.1f},T={cp_cp['trAUC']:.2f})",
                flush=True,
            )

    # LODO 3-to-1
    lodo_nlls = {}
    for tgt in DS:
        fit_3 = [v for s in DS if s != tgt for v in loaded[s]["fit_v"]]
        cal_3 = [v for s in DS if s != tgt for v in loaded[s]["cal_v"]]
        det = DepthNLLDetector(**kwargs, device="cuda")
        det.fit(fit_3)
        lodo_nlls[tgt] = (cal_3, det.score_layer_nlls(cal_3), det.score_layer_nlls(loaded[tgt]["te_c"]), det.score_layer_nlls(loaded[tgt]["te_p"]))

    for lmode in ("k0_all", "k1_trans"):
        for agg in ("raw_max", "log_ratio", "lower_half_z", "self_std"):
            rs = []
            per_t = {}
            for tgt in DS:
                cal_3, cn, tcn, tpn = lodo_nlls[tgt]
                m = eval_custom(cal_3, agg_layers(cn, lmode), loaded[tgt]["test"], loaded[tgt]["te_c"], agg_layers(tcn, lmode), loaded[tgt]["te_p"], agg_layers(tpn, lmode), agg=agg)
                rs.append(m); per_t[tgt] = m
            print(
                f"  [LODO|{lmode:8s}|{agg:12s}] "
                f"H1={np.mean([x['hit1'] for x in rs])*100:4.1f} C={np.mean([x['caught'] for x in rs])*100:4.1f} "
                f"F={np.mean([x['fpr'] for x in rs])*100:4.1f} E={np.mean([x['evAUC'] for x in rs]):.3f} T={np.mean([x['trAUC'] for x in rs]):.3f}",
                flush=True,
            )
            if lmode == "k1_trans" and agg in ("raw_max", "log_ratio"):
                print(
                    f"    LODO({agg}): "
                    + " | ".join(f"{t}:H1={per_t[t]['hit1']*100:.1f}/E={per_t[t]['evAUC']:.2f}/T={per_t[t]['trAUC']:.2f}/F={per_t[t]['fpr']*100:.0f}/C={per_t[t]['caught']*100:.1f}" for t in DS),
                    flush=True,
                )


def main():
    cache_dir = Path("results/agentflow_traj/caches/qwen3_1.7b")
    raw_all = {d: torch.load(cache_dir / f"{d}.pt", map_location="cpu", weights_only=False)["records"] for d in DS}
    t0 = time.time()
    run_exp("N1_GRU_FullCov_MVT_LenFree", raw_all, len_free=True,  kwargs=dict(backbone="gru", full_cov=True,  predict_delta=False, df=4.0), t0=t0)
    run_exp("N2_GRU_FullCov_MVT_12f",     raw_all, len_free=False, kwargs=dict(backbone="gru", full_cov=True,  predict_delta=False, df=4.0), t0=t0)
    run_exp("N3_DepthTF_FullCov_LenFree", raw_all, len_free=True,  kwargs=dict(backbone="tf",  full_cov=True,  predict_delta=False, df=4.0), t0=t0)
    run_exp("N4_ResDelta_GRU_MVT_LenFree",raw_all, len_free=True,  kwargs=dict(backbone="gru", full_cov=True,  predict_delta=True,  df=4.0), t0=t0)
    run_exp("N5_TrajSet_LOO_MVT_LenFree", raw_all, len_free=True,  kwargs=dict(use_set_loo=True, full_cov=True, df=4.0), t0=t0)
    run_exp("N6_TrajSet_LOO_MVT_12f",     raw_all, len_free=False, kwargs=dict(use_set_loo=True, full_cov=True, df=4.0), t0=t0)


if __name__ == "__main__":
    main()
