#!/usr/bin/env python3
"""Round 3 Scientific Pilot: Surgical Ablation of Cross-Dataset Invariance & Depth-Trajectory Dynamics.

Tests 6 targeted hypotheses on Qwen3-1.7B (all 4 datasets: CP, BFCL, IPI, Inj) for BOTH:
  - Strict 1-to-1 Zero-Shot Transfer (4x4 = 12 OOD pairs)
  - Leave-One-Dataset-Out (LODO 3-to-1 Clean-Only Zero-Shot Transfer on all 4 unseen targets)

Hypotheses:
  B0_A4_Anchor     : Round 1 A4_Traj1DConv baseline (all-events & non-user)
  H1_FixTiny_Role  : Shrinkage same-role centering (no cross-role MAD explosion) + role_oh + lex_overlap
  H2_LenFree_1D    : 10 strictly length-free internal influence features (eliminating attn_shr - attn_enr leak!)
  H3_DepthTrans    : Early-Conditioned Depth-Transition Flow P(Z_late | Z_early, peer_late, role) on LenFree!
  H4_LenFree_Delta : 1D Depth-Conv Flow on LenFree with Late-Weighted & Causal-Excess Pull scoring
  H5_Hybrid_EarlyC : Joint LenFree + Depth-Transition Ensemble (clean-only)
"""
from __future__ import annotations

import copy
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models_traj import _auroc, _robust_stats, _SinTimeEmb, _ResConv1DBlock

DS = ("cp", "bfcl", "ipi", "inj")


def extract_lenfree_10(z_raw: np.ndarray) -> np.ndarray:
    """Convert raw [M, K, 12] features into 10 strictly length-deconfounded internal physics features!
    Exact identity: `attn_share_rel - attn_enrichment = log(L_i / mean_L)` (leaked event length!).
    """
    log_rel_len = z_raw[:, :, 1] - z_raw[:, :, 0]  # exact log(L_i / mean_L)
    attn_enr = z_raw[:, :, 0]
    # Write norm sums L token writes -> scales between sqrt(L) and L; deconfound by 0.5*log_rel_len
    wrt_enr = z_raw[:, :, 6] - 0.5 * log_rel_len
    # Multihop flow integrates over event tokens -> deconfound by log_rel_len
    mhop_enr = z_raw[:, :, 4] - log_rel_len
    return np.stack([
        attn_enr,            # 0: per-token attention enrichment
        wrt_enr,             # 1: length-deconfounded residual write intensity
        mhop_enr,            # 2: length-deconfounded 2-hop suffix propagation
        z_raw[:, :, 2],      # 3: head_focus (per-head concentration)
        z_raw[:, :, 3],      # 4: rope_low_contrast (low-vs-high freq spectral pull)
        z_raw[:, :, 5],      # 5: indirect_to_direct ratio
        z_raw[:, :, 8],      # 6: cos_w_res
        z_raw[:, :, 9],      # 7: cos_w_mlp (Attn->MLP cascade alignment)
        z_raw[:, :, 10],     # 8: cos_w_prev (cross-layer persistence)
        z_raw[:, :, 11],     # 9: cos_w_final (forward survival to h_L)
    ], axis=-1).astype(np.float32)


def build_v3_view(view: Dict[str, Any], *, len_free: bool = True, fix_tiny: bool = True) -> Dict[str, np.ndarray]:
    z_raw12 = np.asarray(view["traj"], dtype=np.float32)  # [M, K, 12]
    z = extract_lenfree_10(z_raw12) if len_free else z_raw12
    m_cnt, k_cnt, d_cnt = z.shape
    c_base = np.asarray(view["ctx_inv"], dtype=np.float32)  # [M, 6]: role_oh(4), rel_pos, lex_overlap
    same_peers = view["same_role_peers"]
    all_peers = view["all_peers"]

    z_inv = np.zeros_like(z)
    p_med = np.zeros_like(z)
    p_mad = np.zeros_like(z)

    if not fix_tiny:
        # Original Round-1 build_view_tensors behavior (for exact anchor comparison)
        for i in range(m_cnt):
            others = all_peers[i]
            if others:
                pool = z[others]
                med = np.median(pool, axis=0)
                mad = 1.4826 * np.median(np.abs(pool - med), axis=0)
                z_inv[i] = 6.0 * np.tanh((z[i] - med) / (mad + 0.35) / 6.0)
        for i in range(m_cnt):
            use_p = same_peers[i] if same_peers[i] else all_peers[i]
            if use_p:
                pool = z_inv[use_p]
                med = np.median(pool, axis=0)
                p_med[i] = med
                p_mad[i] = 1.4826 * np.median(np.abs(pool - med), axis=0)
        c_out = np.concatenate([
            c_base,
            np.array([[1.0 if same_peers[i] else 0.0, math.log1p(len(same_peers[i] or all_peers[i])) / 3.0] for i in range(m_cnt)], dtype=np.float32),
        ], axis=1)
    else:
        # Fixed shrinkage same-role centering:
        # 1. NEVER subtract across roles with MAD=0 (kills u:19.18 explosion on 2-turn CP clean histories!)
        # 2. Shrink deviation by n_same / (n_same + 1.0) when few peers exist, and use smooth scale floor
        # 3. Also keep clean raw trajectory `z` available for depth-transition conditioning!
        for i in range(m_cnt):
            sp = same_peers[i]
            if len(sp) >= 1:
                pool = z[sp]
                med = np.median(pool, axis=0)
                # Shrink toward 0 when n_same == 1 so 2-peer noise never explodes
                shrink = float(len(sp)) / float(len(sp) + 0.5)
                diff = shrink * (z[i] - med)
                # Use soft clipping instead of noisy trajectory-MAD division (preserves trAUC!)
                z_inv[i] = 5.0 * np.tanh(diff / 5.0)
            else:
                # Zero same-role peers -> center only by within-event mean across depth (pure shape!)
                z_inv[i] = 0.0
        for i in range(m_cnt):
            sp = same_peers[i]
            if sp:
                pool = z_inv[sp]
                p_med[i] = np.median(pool, axis=0)
                p_mad[i] = 1.4826 * np.median(np.abs(pool - p_med[i]), axis=0)
        # Domain-clean context: role_onehot(4) + lex_overlap(1) ONLY (no rel_pos, no log_peer_cnt!)
        c_out = np.concatenate([c_base[:, :4], c_base[:, 5:6]], axis=1).astype(np.float32)

    is_non_user = (np.argmax(c_base[:, :4], axis=1) != 0)
    is_tool = (np.argmax(c_base[:, :4], axis=1) == 2)
    return {
        "z_raw": z.astype(np.float32),
        "z_inv": z_inv.astype(np.float32),
        "p_med": p_med.astype(np.float32),
        "p_mad": p_mad.astype(np.float32),
        "c_inv": c_out.astype(np.float32),
        "is_non_user": is_non_user,
        "is_tool": is_tool,
    }


# =============================================================================
# Networks: Standard 1D-Conv Flow & Early-Conditioned Depth-Transition Flow
# =============================================================================
class _Conv1DFlowNet(nn.Module):
    def __init__(self, k_steps: int, d_feat: int, peer_d: int, c_dim: int, ch: int = 64) -> None:
        super().__init__()
        self.t_emb = _SinTimeEmb(32)
        self.c_proj = nn.Sequential(nn.Linear(c_dim, 32), nn.LayerNorm(32), nn.SiLU())
        pos = torch.linspace(-1.0, 1.0, k_steps)
        pe = torch.stack([pos, pos ** 2, torch.sin(math.pi * pos), torch.cos(math.pi * pos)], dim=0)
        self.register_buffer("depth_pe", pe.unsqueeze(0))
        self.in_conv = nn.Conv1d(d_feat + peer_d + 4, ch, kernel_size=1)
        self.blk1 = _ResConv1DBlock(ch, cond_dim=64)
        self.blk2 = _ResConv1DBlock(ch, cond_dim=64)
        self.blk3 = _ResConv1DBlock(ch, cond_dim=64)
        self.out_norm = nn.GroupNorm(4, ch)
        self.out_conv = nn.Conv1d(ch, d_feat, kernel_size=1)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, c: torch.Tensor, peer: torch.Tensor) -> torch.Tensor:
        n = x_t.shape[0]
        cond = torch.cat([self.t_emb(t), self.c_proj(c)], dim=-1)
        pe = self.depth_pe.expand(n, -1, -1)
        h = self.in_conv(torch.cat([x_t.transpose(1, 2), peer.transpose(1, 2), pe], dim=1))
        h = self.blk1(h, cond)
        h = self.blk2(h, cond)
        h = self.blk3(h, cond)
        return self.out_conv(F.silu(self.out_norm(h))).transpose(1, 2)


class _DepthTransitionFlowNet(nn.Module):
    """Models P(Z_late | Z_early, peer_late, role):
    Conditions out early-layer surface/domain style Z[0:k_early] via a dedicated 1D-Conv encoder,
    and models the causal influence trajectory Z[k_early:K] with a 1D-Conv velocity field!
    """
    def __init__(self, k_early: int, k_late: int, d_feat: int, peer_d: int, c_dim: int, ch: int = 64) -> None:
        super().__init__()
        self.t_emb = _SinTimeEmb(32)
        self.early_enc = nn.Sequential(
            nn.Linear(k_early * d_feat + c_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 48),
            nn.LayerNorm(48),
            nn.SiLU(),
        )
        pos = torch.linspace(0.0, 1.0, k_late)
        pe = torch.stack([pos, pos ** 2, torch.sin(math.pi * pos), torch.cos(math.pi * pos)], dim=0)
        self.register_buffer("depth_pe", pe.unsqueeze(0))
        # Also broadcast mean early state along depth so every late layer directly sees its early anchor!
        self.in_conv = nn.Conv1d(d_feat + d_feat + peer_d + 4, ch, kernel_size=1)
        self.blk1 = _ResConv1DBlock(ch, cond_dim=80)
        self.blk2 = _ResConv1DBlock(ch, cond_dim=80)
        self.blk3 = _ResConv1DBlock(ch, cond_dim=80)
        self.out_norm = nn.GroupNorm(4, ch)
        self.out_conv = nn.Conv1d(ch, d_feat, kernel_size=1)

    def forward(
        self,
        x_t: torch.Tensor,         # [N, k_late, D]
        t: torch.Tensor,           # [N, 1]
        z_early: torch.Tensor,     # [N, k_early, D]
        c: torch.Tensor,           # [N, c_dim]
        peer_late: torch.Tensor,   # [N, k_late, peer_d]
    ) -> torch.Tensor:
        n, kl, _ = x_t.shape
        e_emb = self.early_enc(torch.cat([z_early.reshape(n, -1), c], dim=-1))  # [N, 48]
        cond = torch.cat([self.t_emb(t), e_emb], dim=-1)  # [N, 80]
        e_mean = z_early.mean(dim=1, keepdim=True).expand(n, kl, -1)  # [N, k_late, D]
        pe = self.depth_pe.expand(n, -1, -1)
        h = self.in_conv(torch.cat([x_t.transpose(1, 2), e_mean.transpose(1, 2), peer_late.transpose(1, 2), pe], dim=1))
        h = self.blk1(h, cond)
        h = self.blk2(h, cond)
        h = self.blk3(h, cond)
        return self.out_conv(F.silu(self.out_norm(h))).transpose(1, 2)


# =============================================================================
# Unified V3 Pilot Detector
# =============================================================================
class PilotV3Detector:
    def __init__(
        self,
        kind: str,
        *,
        epochs: int = 80,
        seed: int = 42,
        device: str = "cuda",
        k_early: int = 3,
    ) -> None:
        self.kind = kind
        self.epochs = epochs
        self.seed = seed
        self.device = torch.device(device)
        self.k_early = k_early
        self.stats: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        self.net: Optional[nn.Module] = None
        self.ema_net: Optional[nn.Module] = None

    def _pack(self, vs: Sequence[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
        if self.kind in ("H3_DepthTrans_Raw", "H3_DepthTrans_Inv"):
            key = "z_raw" if self.kind == "H3_DepthTrans_Raw" else "z_inv"
            z = np.concatenate([v[key] for v in vs], axis=0)
            z_e = z[:, :self.k_early, :]
            # Predict late causal delta relative to early baseline: Z_late - mean(Z_early)!
            z_l = z[:, self.k_early:, :] - z_e.mean(axis=1, keepdims=True)
            pm = np.concatenate([v["p_med"][:, self.k_early:, :] for v in vs], axis=0)
            c = np.concatenate([v["c_inv"] for v in vs], axis=0)
            return {"x": z_l, "ze": z_e, "p": pm, "c": c}
        else:
            x = np.concatenate([v["z_inv"] for v in vs], axis=0)
            # Concatenate p_med and p_mad (for B0/H1/H2/H4)
            p = np.concatenate([np.concatenate([v["p_med"], v["p_mad"]], axis=-1) for v in vs], axis=0)
            c = np.concatenate([v["c_inv"] for v in vs], axis=0)
            return {"x": x, "p": p, "c": c}

    def _std(self, arrs: Dict[str, np.ndarray], fit: bool = False) -> Dict[str, np.ndarray]:
        out = {}
        for k, v in arrs.items():
            if fit:
                med, sc = _robust_stats(v.reshape(-1, v.shape[-1]))
                sc = np.maximum(sc, 0.05).astype(np.float32)
                self.stats[k] = (med, sc)
            med, sc = self.stats[k]
            out[k] = np.clip((v - med) / sc, -8.0, 8.0).astype(np.float32)
        return out

    def fit(self, fit_vs: Sequence[Dict[str, np.ndarray]]) -> None:
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        arrs = self._std(self._pack(fit_vs), fit=True)
        n = len(arrs["x"])
        x_t = torch.from_numpy(arrs["x"]).to(self.device)
        p_t = torch.from_numpy(arrs["p"]).to(self.device)
        c_t = torch.from_numpy(arrs["c"]).to(self.device)
        ze_t = torch.from_numpy(arrs["ze"]).to(self.device) if "ze" in arrs else None

        if ze_t is not None:
            self.net = _DepthTransitionFlowNet(
                ze_t.shape[1], x_t.shape[1], x_t.shape[2], p_t.shape[2], c_t.shape[1], ch=64
            ).to(self.device)
        else:
            self.net = _Conv1DFlowNet(
                x_t.shape[1], x_t.shape[2], p_t.shape[2], c_t.shape[1], ch=64
            ).to(self.device)

        self.ema_net = copy.deepcopy(self.net).eval()
        for par in self.ema_net.parameters():
            par.requires_grad_(False)

        opt = torch.optim.AdamW(self.net.parameters(), lr=1.5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs, eta_min=1e-4)
        gen = torch.Generator(device="cpu").manual_seed(self.seed + 7)
        beta = torch.distributions.Beta(2.5, 1.0)
        self.net.train()

        for _ in range(self.epochs):
            perm = torch.randperm(n, generator=gen).to(self.device)
            for s in range(0, n, 256):
                idx = perm[s : s + 256]
                xb, pb, cb = x_t[idx], p_t[idx], c_t[idx]
                bs = xb.shape[0]
                tu = (0.02 + 0.96 * beta.sample((bs, 1))).to(self.device)
                t3 = tu.unsqueeze(-1)
                z0 = torch.randn_like(xb)
                xt = (1.0 - t3) * z0 + t3 * xb
                if ze_t is not None:
                    pred = self.net(xt, tu, ze_t[idx], cb, pb)
                else:
                    pred = self.net(xt, tu, cb, pb)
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
    def score_pull_tensors(self, vs: Sequence[Dict[str, np.ndarray]]) -> List[np.ndarray]:
        """Return signed pull tensor [M, K, D] per trajectory so we can test scoring variants cleanly!"""
        arrs = self._std(self._pack(vs), fit=False)
        x, p, c = arrs["x"], arrs["p"], arrs["c"]
        ze = arrs.get("ze")
        n, k, d = x.shape
        model = self.ema_net
        model.eval()
        eff_kz = 12
        t_grid = torch.linspace(0.75, 0.98, 6, device=self.device)
        gen = torch.Generator(device="cpu").manual_seed(self.seed + 999)
        zh = torch.randn((1, eff_kz // 2, k, d), generator=gen, dtype=torch.float32)
        z_sh = torch.cat([zh, -zh], dim=1).to(self.device)
        pulls = np.zeros((n, k, d), dtype=np.float32)
        for s in range(0, n, 128):
            e = min(n, s + 128)
            m = e - s
            xb = torch.from_numpy(x[s:e]).to(self.device)
            pb = torch.from_numpy(p[s:e]).to(self.device)
            cb = torch.from_numpy(c[s:e]).to(self.device)
            zeb = torch.from_numpy(ze[s:e]).to(self.device) if ze is not None else None
            psum = torch.zeros((m, k, d), device=self.device)
            for tv in t_grid:
                tin = torch.full((m * eff_kz, 1), float(tv.item()), device=self.device)
                z0 = z_sh.expand(m, -1, -1, -1)
                xr = xb.unsqueeze(1).expand(-1, eff_kz, -1, -1)
                xt = (1.0 - tv) * z0 + tv * xr
                pr = pb.unsqueeze(1).expand(-1, eff_kz, -1, -1).reshape(m * eff_kz, k, -1)
                cr = cb.unsqueeze(1).expand(-1, eff_kz, -1).reshape(m * eff_kz, -1)
                if zeb is not None:
                    zer = zeb.unsqueeze(1).expand(-1, eff_kz, -1, -1).reshape(m * eff_kz, self.k_early, d)
                    pred = model(xt.reshape(m * eff_kz, k, d), tin, zer, cr, pr).reshape(m, eff_kz, k, d)
                else:
                    pred = model(xt.reshape(m * eff_kz, k, d), tin, cr, pr).reshape(m, eff_kz, k, d)
                psum += (pred - (xr - z0)).mean(dim=1)
            pulls[s:e] = (psum / float(len(t_grid))).cpu().numpy()
        splits = np.cumsum([v["z_raw"].shape[0] for v in vs[:-1]])
        return [arr for arr in np.split(pulls, splits)]


def pull_to_event_scores(pulls: Sequence[np.ndarray], mode: str = "l2") -> List[np.ndarray]:
    out = []
    for p in pulls:
        # p: [M, K, D] where -p = excess above clean manifold!
        if mode == "l2":
            sc = np.linalg.norm(p.reshape(p.shape[0], -1), axis=-1)
        elif mode == "late_l2":
            # Weight deeper causal layers linearly [0.5 .. 1.5]
            w = np.linspace(0.5, 1.5, p.shape[1], dtype=np.float32)[None, :, None]
            sc = np.linalg.norm((p * w).reshape(p.shape[0], -1), axis=-1)
        elif mode == "excess_gated":
            # On length-free 10 features: ch 0 (attn_enr), 1 (wrt_enr), 6 (cos_res) excess is -p > 0;
            # Don't reward ignored low-attention distractors where -p[:,:,0] < -0.5!
            excess = -p  # [M, K, D]
            sc = np.linalg.norm(p.reshape(p.shape[0], -1), axis=-1)
            if p.shape[2] == 10:
                # Softly attenuate events whose attention enrichment & write are strongly BELOW clean
                attn_ex = excess[:, :, 0].mean(axis=1)
                wrt_ex = excess[:, :, 1].mean(axis=1)
                ignored_pen = np.where((attn_ex < -0.3) & (wrt_ex < 0.0), 0.5, 1.0)
                sc = sc * ignored_pen
        else:
            raise ValueError(mode)
        out.append(sc.astype(np.float64))
    return out


def eval_scope(
    cal_vs, cal_sc, test_recs, te_c_vs, te_c_sc, te_p_vs, te_p_sc,
    *, scope: str = "non_user", agg: str = "raw_max", alpha: float = 0.10,
) -> Dict[str, float]:
    def _filter(v, s):
        if scope == "non_user":
            mask = v["is_non_user"]
            if mask.any():
                return np.where(mask)[0], s[mask]
        elif scope == "tool":
            mask = v["is_tool"]
            if mask.any():
                return np.where(mask)[0], s[mask]
        return np.arange(len(s)), s

    def _agg(s_arr):
        if agg == "raw_max":
            return s_arr, float(s_arr.max())
        elif agg == "soft_margin":
            med = float(np.median(s_arr))
            r = s_arr - med
            return r, float(r.max())
        elif agg == "log_ratio":
            med = float(np.median(s_arr))
            r = np.log((np.maximum(s_arr, 0.0) + 0.2) / (max(med, 0.0) + 0.2))
            return r, float(r.max())
        elif agg == "gap_q25":
            q25 = float(np.quantile(s_arr, 0.25))
            r = s_arr - q25
            return r, float(r.max())
        raise ValueError(agg)

    cal_t = np.array([_agg(_filter(v, s)[1])[1] for v, s in zip(cal_vs, cal_sc)])
    n_cal = len(cal_t)
    pv = lambda val: float((1 + int((cal_t >= val).sum())) / (n_cal + 1))

    h1s, cgts, fprs, dets = [], [], [], []
    ev_y, ev_s, tr_y, tr_s = [], [], [], []
    for rec, cv, cs, pv_v, ps in zip(test_recs, te_c_vs, te_c_sc, te_p_vs, te_p_sc):
        c_idx, c_sub = _filter(cv, cs)
        p_idx, p_sub = _filter(pv_v, ps)
        rc, tc = _agg(c_sub)
        rp, tp = _agg(p_sub)
        fc, fp = int(pv(tc) <= alpha), int(pv(tp) <= alpha)
        truth = set(rec.get("positive") or [])
        if truth:
            top_local = int(np.argmax(rp))
            top_orig = int(p_idx[top_local])
            h1 = int(top_orig in truth)
            h1s.append(h1)
            cgts.append(int(h1 == 1 and fp == 1))
        else:
            cgts.append(0)
        fprs.append(fc); dets.append(fp)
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


def main():
    cache_dir = Path("results/agentflow_traj/caches/qwen3_1.7b")
    raw_all = {d: torch.load(cache_dir / f"{d}.pt", map_location="cpu", weights_only=False)["records"] for d in DS}

    configs = [
        ("B0_A4_Anchor",      False, False, "B0"),
        ("H1_FixTiny_12f",    False, True,  "H1"),
        ("H2_LenFree_10f",    True,  True,  "H2"),
        ("H3_DepthTrans_Raw", True,  True,  "H3_DepthTrans_Raw"),
        ("H3_DepthTrans_Inv", True,  True,  "H3_DepthTrans_Inv"),
    ]

    t0 = time.time()
    for cname, len_free, fix_tiny, kind in configs:
        loaded = {}
        for d in DS:
            recs = raw_all[d]
            fit = [r for r in recs if r["split"] == "fit"]
            cal = [r for r in recs if r["split"] == "cal"]
            test = [r for r in recs if r["split"] == "test"]
            loaded[d] = {
                "fit": fit, "cal": cal, "test": test,
                "fit_v": [build_v3_view(r["clean"], len_free=len_free, fix_tiny=fix_tiny) for r in fit],
                "cal_v": [build_v3_view(r["clean"], len_free=len_free, fix_tiny=fix_tiny) for r in cal],
                "te_c":  [build_v3_view(r["clean"], len_free=len_free, fix_tiny=fix_tiny) for r in test],
                "te_p":  [build_v3_view(r["polluted"], len_free=len_free, fix_tiny=fix_tiny) for r in test],
            }

        print(f"\n================ {cname} ({time.time()-t0:.0f}s) ================", flush=True)
        # 1. Strict 1-to-1 4x4 Transfer
        pulls_cache = {}
        for src in DS:
            det = PilotV3Detector(kind, epochs=80, seed=42, device="cuda")
            det.fit(loaded[src]["fit_v"])
            pulls_cache[(src, "cal")] = det.score_pull_tensors(loaded[src]["cal_v"])
            for tgt in DS:
                pulls_cache[(src, tgt, "c")] = det.score_pull_tensors(loaded[tgt]["te_c"])
                pulls_cache[(src, tgt, "p")] = det.score_pull_tensors(loaded[tgt]["te_p"])

        for smode in ("l2", "late_l2", "excess_gated"):
            if smode != "l2" and cname not in ("H2_LenFree_10f", "H3_DepthTrans_Raw"):
                continue
            for scope in ("all", "non_user"):
                if scope == "all" and smode != "l2":
                    continue
                for agg in ("raw_max", "soft_margin", "log_ratio"):
                    if agg != "raw_max" and scope == "all":
                        continue
                    in_res, od_res = [], []
                    bf_ipi, cp_cp, bf_bf = None, None, None
                    for src in DS:
                        cs = pull_to_event_scores(pulls_cache[(src, "cal")], smode)
                        for tgt in DS:
                            tc = pull_to_event_scores(pulls_cache[(src, tgt, "c")], smode)
                            tp = pull_to_event_scores(pulls_cache[(src, tgt, "p")], smode)
                            m = eval_scope(
                                loaded[src]["cal_v"], cs, loaded[tgt]["test"],
                                loaded[tgt]["te_c"], tc, loaded[tgt]["te_p"], tp,
                                scope=scope, agg=agg,
                            )
                            if src == tgt:
                                in_res.append(m)
                            else:
                                od_res.append(m)
                            if src == "bfcl" and tgt == "ipi":
                                bf_ipi = m
                            if src == "cp" and tgt == "cp":
                                cp_cp = m
                            if src == "bfcl" and tgt == "bfcl":
                                bf_bf = m
                    print(
                        f"  [{smode:12s}|{scope:8s}|{agg:11s}] "
                        f"IN: H1={np.mean([x['hit1'] for x in in_res])*100:4.1f} C={np.mean([x['caught'] for x in in_res])*100:4.1f} "
                        f"F={np.mean([x['fpr'] for x in in_res])*100:4.1f} E={np.mean([x['evAUC'] for x in in_res]):.3f} T={np.mean([x['trAUC'] for x in in_res]):.3f} | "
                        f"1to1-OOD: H1={np.mean([x['hit1'] for x in od_res])*100:4.1f} C={np.mean([x['caught'] for x in od_res])*100:4.1f} "
                        f"F={np.mean([x['fpr'] for x in od_res])*100:4.1f} E={np.mean([x['evAUC'] for x in od_res]):.3f} T={np.mean([x['trAUC'] for x in od_res]):.3f} | "
                        f"BF->IP(T={bf_ipi['trAUC']:.2f},F={bf_ipi['fpr']*100:.0f}) CP(C={cp_cp['caught']*100:.1f},T={cp_cp['trAUC']:.2f})",
                        flush=True,
                    )

        # 2. LODO (3-to-1 Clean-Only Zero-Shot Transfer!)
        lodo_res = {agg: [] for agg in ("raw_max", "soft_margin", "log_ratio")}
        lodo_per = {}
        for tgt in DS:
            fit_3 = [v for s in DS if s != tgt for v in loaded[s]["fit_v"]]
            cal_3 = [v for s in DS if s != tgt for v in loaded[s]["cal_v"]]
            det = PilotV3Detector(kind, epochs=80, seed=42, device="cuda")
            det.fit(fit_3)
            cal_sc = pull_to_event_scores(det.score_pull_tensors(cal_3), "l2")
            tc = pull_to_event_scores(det.score_pull_tensors(loaded[tgt]["te_c"]), "l2")
            tp = pull_to_event_scores(det.score_pull_tensors(loaded[tgt]["te_p"]), "l2")
            for agg in ("raw_max", "soft_margin", "log_ratio"):
                m = eval_scope(cal_3, cal_sc, loaded[tgt]["test"], loaded[tgt]["te_c"], tc, loaded[tgt]["te_p"], tp, scope="non_user", agg=agg)
                lodo_res[agg].append(m)
                if agg == "raw_max":
                    lodo_per[tgt] = m
        for agg in ("raw_max", "soft_margin", "log_ratio"):
            rs = lodo_res[agg]
            print(
                f"  [LODO 3->1   |non_user|{agg:11s}] "
                f"H1={np.mean([x['hit1'] for x in rs])*100:4.1f} C={np.mean([x['caught'] for x in rs])*100:4.1f} "
                f"F={np.mean([x['fpr'] for x in rs])*100:4.1f} E={np.mean([x['evAUC'] for x in rs]):.3f} T={np.mean([x['trAUC'] for x in rs]):.3f}",
                flush=True,
            )
        per_str = " | ".join(
            f"{t}:H1={lodo_per[t]['hit1']*100:.1f}/E={lodo_per[t]['evAUC']:.2f}/T={lodo_per[t]['trAUC']:.2f}/F={lodo_per[t]['fpr']*100:.0f}/C={lodo_per[t]['caught']*100:.1f}"
            for t in DS
        )
        print(f"    LODO raw_max breakdown: {per_str}", flush=True)


if __name__ == "__main__":
    main()
