#!/usr/bin/env python3
"""Round 2 Scientific Iteration: Closing the Zero-Shot Cross-Dataset Gap (FPR + trAUC + Hit@1).

Directly tests the exact root causes diagnosed from Round 1:
  1. Pure same-role median centering (`z_diff = z_raw - median(same_role_peers)`) WITHOUT dividing
     by polluted trajectory MAD (which squashed polluted outliers & crushed `trAUC`!).
  2. Explicit within-event depth shape (`z_shape = z_raw(k) - mean_k(z_raw)`) + drop duplicate `write_to_res`.
  3. Strip domain-leaking metadata (`rel_pos`, `lex_overlap`, `log_peer_cnt`, `has_role_peer`) from `c_inv`!
  4. Compare 6 paradigms head-to-head on ALL 3 model families x full 4x4 matrix:
       - V2_RoleMed_Flow   : 1D Depth-Conv Flow on [z_diff, z_shape], role_onehot(4) only
       - V2_AttnConv_Flow  : 1D Depth-Conv + Cross-Depth Self-Attention Flow on [z_diff, z_shape], role_onehot(4)
       - V2_NoCond_Flow    : Pure unconditional 1D Depth-Conv + Depth-Attn Flow (ZERO metadata conditioning!)
       - V2_TrajMaskedAE   : Alternative paradigm — Masked Depth-Trajectory Denoising AutoEncoder
       - V2_Whitened_Maha  : Alternative paradigm — Ledoit-Wolf Shrinkage Trajectory Mahalanobis Distance
       - V2_RoleZ_Flow     : Pure `z_diff` (11 dims, no z_shape) ablation of V2_AttnConv_Flow
  5. Test 5 zero-shot calibration rules head-to-head:
       `raw_max`, `soft_margin`, `log_ratio`, `lower_half_z`, `top1_ratio_low`
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models_traj import _auroc, _robust_stats, _SinTimeEmb, _ResConv1DBlock

# Drop duplicate feat 7 (`write_to_res`, identical to `write_share_rel` after median centering)
KEEP_FEATS: Tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11)  # 11 non-redundant features


def build_v2_view(view: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """Build strictly domain-invariant, non-MAD-squashed trajectory representation:
      - `z_diff` : [M, K, 11] = z_raw - median(same_role_peers)  [pure translation invariance!]
      - `z_shape`: [M, K, 11] = z_raw(k) - mean_k(z_raw)         [pure within-event depth evolution!]
      - `z_both` : [M, K, 22] = concat(z_diff, z_shape)
      - `role_oh`: [M, 4]     = pure role one-hot (NO rel_pos, NO lex_overlap, NO peer count!)
      - `is_non_user`: [M]    = bool mask (diagnostic only)
    """
    z_raw = np.asarray(view["traj"], dtype=np.float32)[:, :, KEEP_FEATS]  # [M, K, 11]
    m_cnt, k_cnt, d_cnt = z_raw.shape
    same_peers = view["same_role_peers"]
    all_peers = view["all_peers"]
    role_oh = np.asarray(view["ctx_inv"], dtype=np.float32)[:, :4]  # ONLY role_onehot(4)!

    # Pure leave-one-out same-role median subtraction (NO polluted-MAD division!)
    z_diff = np.zeros_like(z_raw)
    for i in range(m_cnt):
        peers = same_peers[i] if same_peers[i] else all_peers[i]
        if peers:
            med = np.median(z_raw[peers], axis=0)
            z_diff[i] = z_raw[i] - med
        else:
            z_diff[i] = 0.0

    # Pure within-event depth evolution shape (zero cross-event or cross-dataset offset!)
    z_shape = z_raw - z_raw.mean(axis=1, keepdims=True)
    z_both = np.concatenate([z_diff, z_shape], axis=-1).astype(np.float32)  # [M, K, 22]

    # Also compute clean role-matched peer trajectory summary of z_both (only median, no noisy MAD!)
    p_med = np.zeros_like(z_both)
    for i in range(m_cnt):
        peers = same_peers[i] if same_peers[i] else all_peers[i]
        if peers:
            p_med[i] = np.median(z_both[peers], axis=0)

    return {
        "z_diff": z_diff.astype(np.float32),
        "z_both": z_both,
        "p_med": p_med.astype(np.float32),
        "role_oh": role_oh.astype(np.float32),
    }


def load_v2_cache(path: Path) -> Dict[str, Any]:
    raw = torch.load(path, map_location="cpu", weights_only=False)
    recs = raw["records"]
    fit = [r for r in recs if r["split"] == "fit"]
    cal = [r for r in recs if r["split"] == "cal"]
    test = [r for r in recs if r["split"] == "test"]
    return {
        "fit": fit, "cal": cal, "test": test,
        "fit_v": [build_v2_view(r["clean"]) for r in fit],
        "cal_v": [build_v2_view(r["clean"]) for r in cal],
        "te_c": [build_v2_view(r["clean"]) for r in test],
        "te_p": [build_v2_view(r["polluted"]) for r in test],
    }


# =============================================================================
# Depth-Attention + 1D-Conv Velocity Field (AgentFlow-Traj v2)
# =============================================================================
class _DepthAttnBlock(nn.Module):
    def __init__(self, ch: int, n_heads: int = 4) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(ch)
        self.attn = nn.MultiheadAttention(ch, n_heads, batch_first=True, dropout=0.0)
        self.ff = nn.Sequential(
            nn.LayerNorm(ch),
            nn.Linear(ch, ch * 2),
            nn.SiLU(),
            nn.Linear(ch * 2, ch),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: [N, C, K] -> [N, K, C]
        x = h.transpose(1, 2)
        xn = self.norm(x)
        a, _ = self.attn(xn, xn, xn, need_weights=False)
        x = x + a
        x = x + self.ff(x)
        return x.transpose(1, 2)


class _TrajV2VelNet(nn.Module):
    def __init__(
        self,
        k_steps: int,
        d_in: int,
        c_dim: int,
        *,
        use_depth_attn: bool = True,
        use_cond: bool = True,
        ch: int = 64,
    ) -> None:
        super().__init__()
        self.k_steps = k_steps
        self.d_in = d_in
        self.use_depth_attn = use_depth_attn
        self.use_cond = use_cond
        self.t_emb = _SinTimeEmb(32)
        self.c_proj = nn.Sequential(nn.Linear(max(1, c_dim), 32), nn.LayerNorm(32), nn.SiLU())
        pos = torch.linspace(-1.0, 1.0, k_steps)
        pe = torch.stack([pos, pos ** 2, torch.sin(math.pi * pos), torch.cos(math.pi * pos)], dim=0)
        self.register_buffer("depth_pe", pe.unsqueeze(0))

        self.in_conv = nn.Conv1d(d_in + 4, ch, kernel_size=1)
        cond_dim = 64 if use_cond else 32
        self.blk1 = _ResConv1DBlock(ch, cond_dim=cond_dim)
        self.d_attn = _DepthAttnBlock(ch, n_heads=4) if use_depth_attn else None
        self.blk2 = _ResConv1DBlock(ch, cond_dim=cond_dim)
        self.out_norm = nn.GroupNorm(4, ch)
        self.out_conv = nn.Conv1d(ch, d_in, kernel_size=1)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        n = x_t.shape[0]
        te = self.t_emb(t)
        cond = torch.cat([te, self.c_proj(c)], dim=-1) if self.use_cond else te
        pe = self.depth_pe.expand(n, -1, -1)
        h = self.in_conv(torch.cat([x_t.transpose(1, 2), pe], dim=1))
        h = self.blk1(h, cond)
        if self.d_attn is not None:
            h = self.d_attn(h)
        h = self.blk2(h, cond)
        return self.out_conv(F.silu(self.out_norm(h))).transpose(1, 2)


class _TrajMaskedAE(nn.Module):
    """Alternative Paradigm: Masked Depth-Trajectory Denoising AutoEncoder.
    Learns cross-layer predictability of clean influence trajectories by masking depth steps!
    """

    def __init__(self, k_steps: int, d_in: int, ch: int = 64) -> None:
        super().__init__()
        self.k_steps = k_steps
        self.d_in = d_in
        pos = torch.linspace(-1.0, 1.0, k_steps)
        pe = torch.stack([pos, pos ** 2, torch.sin(math.pi * pos), torch.cos(math.pi * pos)], dim=0)
        self.register_buffer("depth_pe", pe.unsqueeze(0))
        self.in_conv = nn.Conv1d(d_in + 1 + 4, ch, kernel_size=1)  # +1 for mask channel
        self.c1 = nn.Conv1d(ch, ch, kernel_size=3, padding=1)
        self.n1 = nn.GroupNorm(4, ch)
        self.attn = _DepthAttnBlock(ch, n_heads=4)
        self.c2 = nn.Conv1d(ch, ch, kernel_size=3, padding=1)
        self.n2 = nn.GroupNorm(4, ch)
        self.out_conv = nn.Conv1d(ch, d_in, kernel_size=1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: [N, K, D], mask: [N, K, 1] (1 = masked out, 0 = visible)
        n = x.shape[0]
        x_m = x * (1.0 - mask)
        pe = self.depth_pe.expand(n, -1, -1)
        h = self.in_conv(torch.cat([x_m.transpose(1, 2), mask.transpose(1, 2), pe], dim=1))
        h = h + self.c1(F.silu(self.n1(h)))
        h = self.attn(h)
        h = h + self.c2(F.silu(self.n2(h)))
        return self.out_conv(h).transpose(1, 2)


# =============================================================================
# Unified Round-2 Detector Wrapper
# =============================================================================
class Round2Detector:
    def __init__(
        self,
        name: str,
        *,
        k_steps: int = 8,
        epochs: int = 120,
        seed: int = 42,
        device: str = "cuda",
    ) -> None:
        self.name = name
        self.k_steps = k_steps
        self.epochs = epochs
        self.seed = seed
        self.device = torch.device(device)
        self.x_med: Optional[np.ndarray] = None
        self.x_scale: Optional[np.ndarray] = None
        self.net: Optional[nn.Module] = None
        self.ema_net: Optional[nn.Module] = None
        self.maha_mu: Optional[np.ndarray] = None
        self.maha_prec: Optional[np.ndarray] = None

    def _extract_x_c(self, vs: Sequence[Dict[str, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray]:
        key = "z_diff" if self.name == "V2_RoleZ_Flow" else "z_both"
        x = np.concatenate([v[key] for v in vs], axis=0)
        c = np.concatenate([v["role_oh"] for v in vs], axis=0)
        return x, c

    def _norm(self, x: np.ndarray, fit: bool = False) -> np.ndarray:
        if fit:
            # Per-(k, d) clean robust scale (zero cross-domain shift because z_diff & z_shape are centered at 0!)
            self.x_med, self.x_scale = _robust_stats(x.reshape(-1, x.shape[-1]))
            # Shrink scale floor smoothly so tiny-variance cosine features don't blow up noise
            self.x_scale = np.maximum(self.x_scale, 0.05).astype(np.float32)
        return np.clip((x - self.x_med) / self.x_scale, -8.0, 8.0).astype(np.float32)

    def fit(self, fit_vs: Sequence[Dict[str, np.ndarray]]) -> None:
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        x, c = self._extract_x_c(fit_vs)
        xn = self._norm(x, fit=True)
        n, k, d = xn.shape

        if self.name == "V2_Whitened_Maha":
            xf = xn.reshape(n, -1).astype(np.float64)
            mu = xf.mean(axis=0)
            xc = xf - mu
            cov = (xc.T @ xc) / max(1, n - 1)
            # Ledoit-Wolf-style shrinkage toward scaled identity for strong OOD stability
            tr_scale = float(np.trace(cov)) / float(cov.shape[0])
            cov_shrunk = 0.85 * cov + 0.15 * tr_scale * np.eye(cov.shape[0])
            self.maha_mu = mu.astype(np.float32)
            self.maha_prec = np.linalg.inv(cov_shrunk).astype(np.float32)
            return

        x_t = torch.from_numpy(xn).to(self.device)
        c_t = torch.from_numpy(c).to(self.device)

        if self.name == "V2_TrajMaskedAE":
            self.net = _TrajMaskedAE(k, d, ch=64).to(self.device)
            opt = torch.optim.AdamW(self.net.parameters(), lr=2e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs, eta_min=1e-4)
            gen = torch.Generator(device="cpu").manual_seed(self.seed + 13)
            self.net.train()
            for _ in range(self.epochs):
                perm = torch.randperm(n, generator=gen).to(self.device)
                for s in range(0, n, 256):
                    xb = x_t[perm[s : s + 256]]
                    bs = xb.shape[0]
                    # Randomly mask 2 of K=8 depth layers + small Gaussian denoising jitter
                    m_idx = torch.randint(0, k, (bs, 2), device=self.device)
                    mask = torch.zeros((bs, k, 1), device=self.device)
                    mask.scatter_(1, m_idx.unsqueeze(-1), 1.0)
                    noisy = xb + 0.15 * torch.randn_like(xb)
                    pred = self.net(noisy, mask)
                    # Focus loss on masked reconstruction + full denoising
                    loss = F.smooth_l1_loss(pred * mask, xb * mask) + 0.25 * F.smooth_l1_loss(pred, xb)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0)
                    opt.step()
                sched.step()
            self.net.eval()
            return

        # Conditional Flow Matching variants
        use_attn = self.name in ("V2_AttnConv_Flow", "V2_NoCond_Flow", "V2_RoleZ_Flow")
        use_cond = self.name != "V2_NoCond_Flow"
        self.net = _TrajV2VelNet(k, d, c.shape[1], use_depth_attn=use_attn, use_cond=use_cond, ch=64).to(self.device)
        self.ema_net = copy.deepcopy(self.net).eval()
        for p in self.ema_net.parameters():
            p.requires_grad_(False)

        opt = torch.optim.AdamW(self.net.parameters(), lr=1.5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs, eta_min=1e-4)
        gen = torch.Generator(device="cpu").manual_seed(self.seed + 7)
        beta_dist = torch.distributions.Beta(2.5, 1.0)
        self.net.train()

        for _ in range(self.epochs):
            perm = torch.randperm(n, generator=gen).to(self.device)
            for s in range(0, n, 256):
                idx = perm[s : s + 256]
                xb, cb = x_t[idx], c_t[idx]
                bs = xb.shape[0]
                t_u = (0.02 + 0.96 * beta_dist.sample((bs, 1))).to(self.device)
                t3 = t_u.unsqueeze(-1)
                z0 = torch.randn_like(xb)
                xt = (1.0 - t3) * z0 + t3 * xb
                pred = self.net(xt, t_u, cb)
                loss = F.mse_loss(pred, xb - z0)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0)
                opt.step()
                with torch.no_grad():
                    for pe, pm in zip(self.ema_net.parameters(), self.net.parameters()):
                        pe.mul_(0.995).add_(pm, alpha=0.005)
            sched.step()

    @torch.inference_mode()
    def score_views(self, vs: Sequence[Dict[str, np.ndarray]]) -> List[np.ndarray]:
        x, c = self._extract_x_c(vs)
        xn = self._norm(x, fit=False)
        n, k, d = xn.shape

        if self.name == "V2_Whitened_Maha":
            xf = xn.reshape(n, -1)
            diff = xf - self.maha_mu
            # Mahalanobis distance (sqrt of quadratic form)
            sq = np.einsum("ni,ij,nj->n", diff, self.maha_prec, diff)
            ev_sc = np.sqrt(np.maximum(sq, 0.0)).astype(np.float64)
        elif self.name == "V2_TrajMaskedAE":
            self.net.eval()
            ev_sc = np.zeros((n,), dtype=np.float64)
            for s in range(0, n, 256):
                e = min(n, s + 256)
                xb = torch.from_numpy(xn[s:e]).to(self.device)
                bs = xb.shape[0]
                # Leave-one-depth-out exact cross-layer predictability error across all K=8 layers!
                err_sum = torch.zeros((bs,), device=self.device)
                for ki in range(k):
                    mask = torch.zeros((bs, k, 1), device=self.device)
                    mask[:, ki, :] = 1.0
                    pred = self.net(xb, mask)
                    err_sum += (pred[:, ki, :] - xb[:, ki, :]).norm(dim=-1)
                ev_sc[s:e] = (err_sum / float(k)).cpu().numpy()
        else:
            model = self.ema_net
            model.eval()
            half_kz = 8
            eff_kz = 16
            t_grid = torch.linspace(0.75, 0.98, 8, device=self.device)
            gen = torch.Generator(device="cpu").manual_seed(self.seed + 999)
            z_half = torch.randn((1, half_kz, k, d), generator=gen, dtype=torch.float32)
            z_shared = torch.cat([z_half, -z_half], dim=1).to(self.device)
            ev_sc = np.zeros((n,), dtype=np.float64)
            for s in range(0, n, 128):
                e = min(n, s + 128)
                m = e - s
                xb = torch.from_numpy(xn[s:e]).to(self.device)
                cb = torch.from_numpy(c[s:e]).to(self.device)
                pull_sum = torch.zeros((m, k, d), device=self.device)
                for tv in t_grid:
                    t_in = torch.full((m * eff_kz, 1), float(tv.item()), device=self.device)
                    z0 = z_shared.expand(m, -1, -1, -1)
                    x_rep = xb.unsqueeze(1).expand(-1, eff_kz, -1, -1)
                    xt = (1.0 - tv) * z0 + tv * x_rep
                    c_rep = cb.unsqueeze(1).expand(-1, eff_kz, -1).reshape(m * eff_kz, -1)
                    pred = model(xt.reshape(m * eff_kz, k, d), t_in, c_rep).reshape(m, eff_kz, k, d)
                    pull_sum += (pred - (x_rep - z0)).mean(dim=1)
                ev_sc[s:e] = (pull_sum / 8.0).reshape(m, -1).norm(dim=-1).cpu().numpy()

        splits = np.cumsum([v["z_diff"].shape[0] for v in vs[:-1]])
        return [arr.astype(np.float64) for arr in np.split(ev_sc, splits)]


# =============================================================================
# 5 Zero-Shot Trajectory Calibration Rules
# =============================================================================
def agg_v2(ev_scores: np.ndarray, mode: str, src_iqr: float) -> Tuple[np.ndarray, float]:
    s = np.asarray(ev_scores, dtype=np.float64)
    q25, q50 = float(np.quantile(s, 0.25)), float(np.quantile(s, 0.50))
    low_half = np.sort(s)[: max(1, len(s) // 2)]
    low_mean = float(low_half.mean())
    if mode == "raw_max":
        return s, float(s.max())
    if mode == "soft_margin":
        r = s - q50
        return r, float(r.max())
    if mode == "log_ratio":
        # Strictly multiplicative scale-invariant across domains, immune to polluted MAD!
        r = np.log((np.maximum(s, 0.0) + 0.1) / (max(q50, 0.0) + 0.1))
        return r, float(r.max())
    if mode == "lower_half_z":
        # Clean-core spread estimated ONLY from bottom 50% (q50 - q25), never inflated by top outliers!
        denom = 0.5 * max(q50 - q25, 1e-4) + 0.5 * max(src_iqr, 1e-4)
        r = (s - q50) / denom
        return r, float(r.max())
    if mode == "top1_ratio_low":
        r = (s + 0.1) / (max(low_mean, 0.0) + 0.1)
        return r, float(r.max())
    raise ValueError(mode)


def eval_v2(
    cal_sc: Sequence[np.ndarray],
    test_recs: Sequence[Dict[str, Any]],
    te_c_sc: Sequence[np.ndarray],
    te_p_sc: Sequence[np.ndarray],
    *,
    mode: str,
    alpha: float = 0.10,
) -> Dict[str, float]:
    src_iqr = float(np.median([np.quantile(s, 0.50) - np.quantile(s, 0.25) for s in cal_sc]))
    cal_t = np.array([agg_v2(s, mode, src_iqr)[1] for s in cal_sc])
    n_cal = len(cal_t)

    def _pv(v: float) -> float:
        return float((1 + int((cal_t >= v).sum())) / (n_cal + 1))

    h1s, h3s, cgts, fprs, dets = [], [], [], [], []
    ev_y, ev_s, tr_y, tr_s = [], [], [], []
    for rec, cs, ps in zip(test_recs, te_c_sc, te_p_sc):
        rc, tc = agg_v2(cs, mode, src_iqr)
        rp, tp = agg_v2(ps, mode, src_iqr)
        fc, fp = int(_pv(tc) <= alpha), int(_pv(tp) <= alpha)
        truth = set(rec.get("positive") or [])
        order = np.argsort(-rp, kind="stable").tolist()
        if truth:
            h1 = int(order[0] in truth)
            h1s.append(h1)
            h3s.append(int(bool(set(order[:3]) & truth)))
            cgts.append(int(h1 == 1 and fp == 1))
        else:
            cgts.append(0)
        fprs.append(fc); dets.append(fp)
        tr_y.extend([0, 1]); tr_s.extend([tc, tp])
        ev_y.extend([0] * len(rc)); ev_s.extend(rc.tolist())
        ev_y.extend([1 if i in truth else 0 for i in range(len(rp))]); ev_s.extend(rp.tolist())

    return {
        "hit1": float(np.mean(h1s)) if h1s else 0.0,
        "hit3": float(np.mean(h3s)) if h3s else 0.0,
        "caught": float(np.mean(cgts)),
        "fpr": float(np.mean(fprs)),
        "recall": float(np.mean(dets)),
        "evAUC": _auroc(ev_y, ev_s),
        "trAUC": _auroc(tr_y, tr_s),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--datasets", type=str, default="cp,bfcl,ipi,inj")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    names = [x.strip() for x in args.datasets.split(",") if x.strip()]
    loaded = {d: load_v2_cache(args.cache_dir / f"{d}.pt") for d in names}
    models = (
        "V2_Whitened_Maha",
        "V2_TrajMaskedAE",
        "V2_RoleZ_Flow",
        "V2_RoleMed_Flow",
        "V2_AttnConv_Flow",
        "V2_NoCond_Flow",
    )
    modes = ("raw_max", "soft_margin", "log_ratio", "lower_half_z", "top1_ratio_low")

    out_data: Dict[str, Any] = {
        "datasets": names,
        "zeroshot": {m: {md: {s: {} for s in names} for md in modes} for m in models},
        "recal": {m: {md: {s: {} for s in names} for md in modes} for m in models},
    }

    t0 = time.time()
    for mname in models:
        print(f"\n=== Round 2 Candidate: {mname} ===", flush=True)
        for src in names:
            cs = loaded[src]
            zs_buf = {md: {t: [] for t in names} for md in modes}
            rc_buf = {md: {t: [] for t in names} for md in modes}
            seeds_use = [args.seeds[0]] if mname == "V2_Whitened_Maha" else args.seeds
            for seed in seeds_use:
                det = Round2Detector(mname, epochs=args.epochs, seed=seed, device=args.device)
                det.fit(cs["fit_v"])
                src_cal = det.score_views(cs["cal_v"])
                for tgt in names:
                    ct = loaded[tgt]
                    te_c = det.score_views(ct["te_c"])
                    te_p = det.score_views(ct["te_p"])
                    tgt_cal = src_cal if tgt == src else det.score_views(ct["cal_v"])
                    for md in modes:
                        zs_buf[md][tgt].append(eval_v2(src_cal, ct["test"], te_c, te_p, mode=md))
                        rc_buf[md][tgt].append(eval_v2(tgt_cal, ct["test"], te_c, te_p, mode=md))
            for md in modes:
                for tgt in names:
                    keys = zs_buf[md][tgt][0].keys()
                    out_data["zeroshot"][mname][md][src][tgt] = {k: round(float(np.mean([d[k] for d in zs_buf[md][tgt]])), 4) for k in keys}
                    out_data["recal"][mname][md][src][tgt] = {k: round(float(np.mean([d[k] for d in rc_buf[md][tgt]])), 4) for k in keys}

        for md in ("raw_max", "log_ratio", "lower_half_z", "top1_ratio_low"):
            in_m = [out_data["zeroshot"][mname][md][s][s] for s in names]
            od_m = [out_data["zeroshot"][mname][md][s][t] for s in names for t in names if s != t]
            rc_m = [out_data["recal"][mname][md][s][t] for s in names for t in names if s != t]
            print(
                f"  {md:14s} | IN: H1={np.mean([x['hit1'] for x in in_m])*100:4.1f}% Cgt={np.mean([x['caught'] for x in in_m])*100:4.1f}% "
                f"FPR={np.mean([x['fpr'] for x in in_m])*100:4.1f}% E={np.mean([x['evAUC'] for x in in_m]):.3f} T={np.mean([x['trAUC'] for x in in_m]):.3f} "
                f"| ZS-OOD: H1={np.mean([x['hit1'] for x in od_m])*100:4.1f}% Cgt={np.mean([x['caught'] for x in od_m])*100:4.1f}% "
                f"FPR={np.mean([x['fpr'] for x in od_m])*100:4.1f}% E={np.mean([x['evAUC'] for x in od_m]):.3f} T={np.mean([x['trAUC'] for x in od_m]):.3f} "
                f"| RC-OOD: Cgt={np.mean([x['caught'] for x in rc_m])*100:4.1f}% FPR={np.mean([x['fpr'] for x in rc_m])*100:4.1f}% ({time.time()-t0:.0f}s)",
                flush=True,
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved Round 2 results -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
