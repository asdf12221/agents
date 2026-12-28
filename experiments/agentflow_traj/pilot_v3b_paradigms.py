#!/usr/bin/env python3
"""Round 3b Multi-Paradigm Exploration ("不行的话再试试别的"):
Tests 4 genuinely distinct trajectory-learning paradigms on Qwen3-1.7B (both strict 1-to-1 4x4
AND Leave-One-Dataset-Out 3-to-1 clean-only zero-shot transfer):

  P1_SweetSpot_12f     : All-peer median centered (shrink on M<=2, FIXED clean scale — NO polluted MAD!)
                         + DepthAttn-1DConv Flow + role_oh+lex_overlap (NO rel_pos, NO log_peer_cnt)
  P2_SweetSpot_LenFree : Same exact architecture on strictly length-deconfounded LenFree-10 features!
  P3_TrajSet_LOO_Flow  : BRAND-NEW PARADIGM — Permutation-Invariant Leave-One-Event-Out Cross-Event
                         Set-Attention Trajectory Flow (in-context zero-shot domain adaptation from
                         sibling events, ZERO hand-crafted z_inv/MAD!)
  P4_CrossLayer_NLL    : BRAND-NEW NON-FLOW PARADIGM — Exact Causal Cross-Layer Probabilistic Predictor
                         P(Z_k | Z_{0:k-1}, SetCtx) with Heteroscedastic Student-t / Gaussian NLL!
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
from pilot_v3_ideas import DS, extract_lenfree_10, eval_scope


# =============================================================================
# 1. Clean View Builders
# =============================================================================
def build_sweetspot_view(view: Dict[str, Any], *, len_free: bool) -> Dict[str, np.ndarray]:
    """All-peer median subtraction with M<=2 shrinkage, NO polluted-MAD division!
    Scaling happens purely via FIXED clean-fit robust scales inside the model!
    """
    z_raw12 = np.asarray(view["traj"], dtype=np.float32)
    z = extract_lenfree_10(z_raw12) if len_free else z_raw12
    m_cnt, k_cnt, d_cnt = z.shape
    c_base = np.asarray(view["ctx_inv"], dtype=np.float32)  # [M, 6]
    same_peers = view["same_role_peers"]
    all_peers = view["all_peers"]

    z_diff = np.zeros_like(z)
    for i in range(m_cnt):
        others = all_peers[i]
        if len(others) >= 2:
            med = np.median(z[others], axis=0)
            z_diff[i] = z[i] - med
        elif len(others) == 1:
            # Shrink 2-event trajectories gently so [u, a] never explodes!
            z_diff[i] = 0.35 * (z[i] - z[others[0]])
        else:
            z_diff[i] = 0.0

    # Same-role peer summary of z_diff (if same-role exists, else all-other)
    p_med = np.zeros_like(z_diff)
    p_mad = np.zeros_like(z_diff)
    for i in range(m_cnt):
        use_p = same_peers[i] if same_peers[i] else all_peers[i]
        if use_p:
            pool = z_diff[use_p]
            p_med[i] = np.median(pool, axis=0)
            p_mad[i] = 1.4826 * np.median(np.abs(pool - p_med[i]), axis=0)

    # Strictly domain-clean context: role_onehot(4) + lex_overlap(1) ONLY!
    c_clean = np.concatenate([c_base[:, :4], c_base[:, 5:6]], axis=1).astype(np.float32)
    is_non_user = (np.argmax(c_base[:, :4], axis=1) != 0)
    is_tool = (np.argmax(c_base[:, :4], axis=1) == 2)
    return {
        "z_raw": z.astype(np.float32),
        "z_diff": z_diff.astype(np.float32),
        "p_med": p_med.astype(np.float32),
        "p_mad": p_mad.astype(np.float32),
        "c_inv": c_clean,
        "role_oh": c_base[:, :4].astype(np.float32),
        "is_non_user": is_non_user,
        "is_tool": is_tool,
    }


# =============================================================================
# 2. P1/P2: DepthAttn + 1D-Conv Flow (Fixed Clean Scale, No Polluted MAD)
# =============================================================================
class _DepthAttn(nn.Module):
    def __init__(self, ch: int, heads: int = 4) -> None:
        super().__init__()
        self.n1 = nn.LayerNorm(ch)
        self.attn = nn.MultiheadAttention(ch, heads, batch_first=True, dropout=0.0)
        self.ff = nn.Sequential(nn.LayerNorm(ch), nn.Linear(ch, ch * 2), nn.SiLU(), nn.Linear(ch * 2, ch))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        x = h.transpose(1, 2)
        a, _ = self.attn(self.n1(x), self.n1(x), self.n1(x), need_weights=False)
        x = x + a
        x = x + self.ff(x)
        return x.transpose(1, 2)


class _SweetSpotFlowNet(nn.Module):
    def __init__(self, k_steps: int, d_feat: int, peer_d: int, c_dim: int, ch: int = 64) -> None:
        super().__init__()
        self.t_emb = _SinTimeEmb(32)
        self.c_proj = nn.Sequential(nn.Linear(c_dim, 32), nn.LayerNorm(32), nn.SiLU())
        pos = torch.linspace(-1.0, 1.0, k_steps)
        pe = torch.stack([pos, pos ** 2, torch.sin(math.pi * pos), torch.cos(math.pi * pos)], dim=0)
        self.register_buffer("depth_pe", pe.unsqueeze(0))
        self.in_conv = nn.Conv1d(d_feat + peer_d + 4, ch, kernel_size=1)
        self.blk1 = _ResConv1DBlock(ch, cond_dim=64)
        self.attn = _DepthAttn(ch, heads=4)
        self.blk2 = _ResConv1DBlock(ch, cond_dim=64)
        self.out_norm = nn.GroupNorm(4, ch)
        self.out_conv = nn.Conv1d(ch, d_feat, kernel_size=1)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, c: torch.Tensor, peer: torch.Tensor) -> torch.Tensor:
        n = x_t.shape[0]
        cond = torch.cat([self.t_emb(t), self.c_proj(c)], dim=-1)
        pe = self.depth_pe.expand(n, -1, -1)
        h = self.in_conv(torch.cat([x_t.transpose(1, 2), peer.transpose(1, 2), pe], dim=1))
        h = self.blk1(h, cond)
        h = self.attn(h)
        h = self.blk2(h, cond)
        return self.out_conv(F.silu(self.out_norm(h))).transpose(1, 2)


class SweetSpotFlowDetector:
    def __init__(self, epochs: int = 80, seed: int = 42, device: str = "cuda") -> None:
        self.epochs = epochs
        self.seed = seed
        self.device = torch.device(device)
        self.stats = {}
        self.net = None
        self.ema = None

    def _pack(self, vs):
        x = np.concatenate([v["z_diff"] for v in vs], axis=0)
        p = np.concatenate([np.concatenate([v["p_med"], v["p_mad"]], axis=-1) for v in vs], axis=0)
        c = np.concatenate([v["c_inv"] for v in vs], axis=0)
        return x, p, c

    def _norm(self, x, p, c, fit=False):
        if fit:
            xm, xs = _robust_stats(x.reshape(-1, x.shape[-1]))
            pm, ps = _robust_stats(p.reshape(-1, p.shape[-1]))
            cm, cs = _robust_stats(c)
            self.stats = {
                "x": (xm, np.maximum(xs, 0.05).astype(np.float32)),
                "p": (pm, np.maximum(ps, 0.05).astype(np.float32)),
                "c": (cm, np.maximum(cs, 0.05).astype(np.float32)),
            }
        # Smooth tanh clipping at ±6 so extreme OOD outliers don't saturate ReLU/Conv wildly
        xn = (6.0 * np.tanh((x - self.stats["x"][0]) / self.stats["x"][1] / 6.0)).astype(np.float32)
        pn = (6.0 * np.tanh((p - self.stats["p"][0]) / self.stats["p"][1] / 6.0)).astype(np.float32)
        cn = np.clip((c - self.stats["c"][0]) / self.stats["c"][1], -6.0, 6.0).astype(np.float32)
        return xn, pn, cn

    def fit(self, fit_vs):
        torch.manual_seed(self.seed); np.random.seed(self.seed)
        x, p, c = self._pack(fit_vs)
        xn, pn, cn = self._norm(x, p, c, fit=True)
        n, k, d = xn.shape
        x_t = torch.from_numpy(xn).to(self.device)
        p_t = torch.from_numpy(pn).to(self.device)
        c_t = torch.from_numpy(cn).to(self.device)
        self.net = _SweetSpotFlowNet(k, d, pn.shape[2], cn.shape[1], ch=64).to(self.device)
        self.ema = copy.deepcopy(self.net).eval()
        for par in self.ema.parameters():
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
                z0 = torch.randn_like(xb)
                xt = (1.0 - tu.unsqueeze(-1)) * z0 + tu.unsqueeze(-1) * xb
                loss = F.mse_loss(self.net(xt, tu, cb, pb), xb - z0)
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0); opt.step()
                with torch.no_grad():
                    for pe, pm in zip(self.ema.parameters(), self.net.parameters()):
                        pe.mul_(0.995).add_(pm, alpha=0.005)
            sched.step()

    @torch.inference_mode()
    def score_views(self, vs) -> List[np.ndarray]:
        x, p, c = self._pack(vs)
        xn, pn, cn = self._norm(x, p, c, fit=False)
        n, k, d = xn.shape
        eff_kz = 12
        t_grid = torch.linspace(0.75, 0.98, 6, device=self.device)
        gen = torch.Generator(device="cpu").manual_seed(self.seed + 999)
        zh = torch.randn((1, eff_kz // 2, k, d), generator=gen, dtype=torch.float32)
        z_sh = torch.cat([zh, -zh], dim=1).to(self.device)
        sc = np.zeros((n,), dtype=np.float64)
        for s in range(0, n, 128):
            e = min(n, s + 128); m = e - s
            xb = torch.from_numpy(xn[s:e]).to(self.device)
            pb = torch.from_numpy(pn[s:e]).to(self.device)
            cb = torch.from_numpy(cn[s:e]).to(self.device)
            psum = torch.zeros((m, k, d), device=self.device)
            for tv in t_grid:
                tin = torch.full((m * eff_kz, 1), float(tv.item()), device=self.device)
                z0 = z_sh.expand(m, -1, -1, -1)
                xr = xb.unsqueeze(1).expand(-1, eff_kz, -1, -1)
                xt = (1.0 - tv) * z0 + tv * xr
                pr = pb.unsqueeze(1).expand(-1, eff_kz, -1, -1).reshape(m * eff_kz, k, -1)
                cr = cb.unsqueeze(1).expand(-1, eff_kz, -1).reshape(m * eff_kz, -1)
                pred = self.ema(xt.reshape(m * eff_kz, k, d), tin, cr, pr).reshape(m, eff_kz, k, d)
                psum += (pred - (xr - z0)).mean(dim=1)
            sc[s:e] = (psum / float(len(t_grid))).reshape(m, -1).norm(dim=-1).cpu().numpy()
        splits = np.cumsum([v["z_raw"].shape[0] for v in vs[:-1]])
        return [arr for arr in np.split(sc, splits)]


# =============================================================================
# 3. P3: BRAND-NEW PARADIGM — Leave-One-Event-Out Set-Attention Trajectory Flow
# =============================================================================
class _TrajSetLOOFlowNet(nn.Module):
    """In-Context Zero-Shot Domain-Adaptive Trajectory Flow!
    Given an entire trajectory's raw length-free curves {Z_1..Z_M} (padded to batch max M):
      1. Encodes each event's depth curve Z_j -> H_j in R^{K x h}
      2. STRICTLY Leave-One-Out Cross-Event Attention: event i attends ONLY to sibling events j != i
         (weighted by learned role-pair & curve compatibility!) to synthesize an in-context clean
         reference curve R_i in R^{K x D} + context vector U_i in R^{h}!
      3. Runs 1D Depth-Conv Flow on the IN-CONTEXT RESIDUAL (Z_i - R_i) conditioned on U_i & role_i!
    """
    def __init__(self, k_steps: int, d_feat: int, c_dim: int, h_dim: int = 48) -> None:
        super().__init__()
        self.k_steps = k_steps
        self.d_feat = d_feat
        self.h_dim = h_dim
        # Per-event depth encoder for sibling keys/values
        self.ev_enc = nn.Sequential(
            nn.Conv1d(d_feat + c_dim, h_dim, kernel_size=3, padding=1),
            nn.GroupNorm(4, h_dim),
            nn.SiLU(),
            nn.Conv1d(h_dim, h_dim, kernel_size=3, padding=1),
            nn.GroupNorm(4, h_dim),
            nn.SiLU(),
        )
        # Role-aware cross-event attention (query = target role/ctx ONLY -> strictly zero target leakage!)
        self.q_proj = nn.Linear(c_dim, h_dim)
        self.k_proj = nn.Linear(h_dim + c_dim, h_dim)
        self.v_proj = nn.Linear(h_dim, h_dim)
        # Predict in-context expected clean trajectory curve R_i from sibling set!
        self.ref_head = nn.Linear(h_dim, d_feat)

        # Velocity field on [Z_i - R_i] conditioned on (t, c_i, pooled U_i, depth-aligned H_ref_i)
        self.t_emb = _SinTimeEmb(32)
        self.c_proj = nn.Sequential(nn.Linear(c_dim + h_dim, 48), nn.LayerNorm(48), nn.SiLU())
        pos = torch.linspace(-1.0, 1.0, k_steps)
        pe = torch.stack([pos, pos ** 2, torch.sin(math.pi * pos), torch.cos(math.pi * pos)], dim=0)
        self.register_buffer("depth_pe", pe.unsqueeze(0))
        self.in_conv = nn.Conv1d(d_feat + h_dim + 4, 64, kernel_size=1)
        self.blk1 = _ResConv1DBlock(64, cond_dim=80)
        self.blk2 = _ResConv1DBlock(64, cond_dim=80)
        self.out_norm = nn.GroupNorm(4, 64)
        self.out_conv = nn.Conv1d(64, d_feat, kernel_size=1)

    def build_loo_context(
        self,
        z_pad: torch.Tensor,    # [B, M, K, D]
        c_pad: torch.Tensor,    # [B, M, c_dim]
        valid: torch.Tensor,    # [B, M] bool
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Strictly Leave-One-Out sibling encoding: event i NEVER sees its own z_i!"""
        b, m, k, d = z_pad.shape
        c_k = c_pad.unsqueeze(2).expand(b, m, k, -1)
        inp = torch.cat([z_pad, c_k], dim=-1).reshape(b * m, k, -1).transpose(1, 2)
        h_ev = self.ev_enc(inp).transpose(1, 2).reshape(b, m, k, self.h_dim)  # [B, M, K, h]
        h_pool = h_ev.mean(dim=2)  # [B, M, h]

        q = self.q_proj(c_pad)                                  # [B, M, h] (NO z_i!)
        kk = self.k_proj(torch.cat([h_pool, c_pad], dim=-1))    # [B, M, h]
        logits = torch.matmul(q, kk.transpose(1, 2)) / math.sqrt(self.h_dim)  # [B, M, M]

        # Mask out self (diagonal) AND invalid padded slots!
        eye = torch.eye(m, device=z_pad.device, dtype=torch.bool).unsqueeze(0)
        key_invalid = (~valid).unsqueeze(1) | eye  # [B, M, M]
        # Handle edge case if a row has all masked (M=1)
        all_masked = key_invalid.all(dim=-1, keepdim=True)
        logits = logits.masked_fill(key_invalid & (~all_masked), -1e9)
        attn = torch.softmax(logits, dim=-1)
        attn = attn.masked_fill(all_masked, 0.0)  # [B, M, M]

        # Depth-resolved in-context sibling reference [B, M, K, h]
        v_depth = self.v_proj(h_ev)  # [B, M, K, h]
        h_ref = torch.einsum("bij,bjkd->bikd", attn, v_depth)  # [B, M, K, h]
        # Direct attention-weighted average of sibling raw trajectories R_i in R^{K x D}
        # plus learned nonlinear correction from h_ref!
        r_lin = torch.einsum("bij,bjkd->bikd", attn, z_pad)
        r_pred = r_lin + 0.25 * self.ref_head(h_ref)  # [B, M, K, D]
        u_ctx = h_ref.mean(dim=2)  # [B, M, h]
        return r_pred, h_ref, u_ctx

    def forward_vel(
        self,
        x_t: torch.Tensor,      # [N, K, D]
        t: torch.Tensor,        # [N, 1]
        c_i: torch.Tensor,      # [N, c_dim]
        h_ref: torch.Tensor,    # [N, K, h]
        u_ctx: torch.Tensor,    # [N, h]
    ) -> torch.Tensor:
        n = x_t.shape[0]
        cond = torch.cat([self.t_emb(t), self.c_proj(torch.cat([c_i, u_ctx], dim=-1))], dim=-1)
        pe = self.depth_pe.expand(n, -1, -1)
        h = self.in_conv(torch.cat([x_t.transpose(1, 2), h_ref.transpose(1, 2), pe], dim=1))
        h = self.blk1(h, cond)
        h = self.blk2(h, cond)
        return self.out_conv(F.silu(self.out_norm(h))).transpose(1, 2)


class TrajSetLOOFlowDetector:
    """End-to-End Trajectory-Set Leave-One-Out Conditional Flow (zero hand-crafted z_inv!)."""
    def __init__(self, epochs: int = 90, seed: int = 42, device: str = "cuda") -> None:
        self.epochs = epochs
        self.seed = seed
        self.device = torch.device(device)
        self.z_med = None
        self.z_sc = None
        self.c_med = None
        self.c_sc = None
        self.net = None
        self.ema = None

    def _collate(self, vs, fit: bool = False):
        if fit:
            z_all = np.concatenate([v["z_raw"] for v in vs], axis=0)
            c_all = np.concatenate([v["c_inv"] for v in vs], axis=0)
            self.z_med, zs = _robust_stats(z_all.reshape(-1, z_all.shape[-1]))
            self.z_sc = np.maximum(zs, 0.05).astype(np.float32)
            self.c_med, cs = _robust_stats(c_all)
            self.c_sc = np.maximum(cs, 0.05).astype(np.float32)

        b = len(vs)
        m_max = max(v["z_raw"].shape[0] for v in vs)
        k, d = vs[0]["z_raw"].shape[1], vs[0]["z_raw"].shape[2]
        c_dim = vs[0]["c_inv"].shape[1]
        z_pad = np.zeros((b, m_max, k, d), dtype=np.float32)
        c_pad = np.zeros((b, m_max, c_dim), dtype=np.float32)
        valid = np.zeros((b, m_max), dtype=bool)
        for i, v in enumerate(vs):
            mi = v["z_raw"].shape[0]
            z_pad[i, :mi] = 6.0 * np.tanh((v["z_raw"] - self.z_med) / self.z_sc / 6.0)
            c_pad[i, :mi] = np.clip((v["c_inv"] - self.c_med) / self.c_sc, -6.0, 6.0)
            valid[i, :mi] = True
        return z_pad, c_pad, valid

    def fit(self, fit_vs):
        torch.manual_seed(self.seed); np.random.seed(self.seed)
        z_pad, c_pad, valid = self._collate(fit_vs, fit=True)
        b, m_max, k, d = z_pad.shape
        c_dim = c_pad.shape[2]
        self.net = _TrajSetLOOFlowNet(k, d, c_dim, h_dim=48).to(self.device)
        self.ema = copy.deepcopy(self.net).eval()
        for par in self.ema.parameters():
            par.requires_grad_(False)
        zt = torch.from_numpy(z_pad).to(self.device)
        ct = torch.from_numpy(c_pad).to(self.device)
        vt = torch.from_numpy(valid).to(self.device)
        opt = torch.optim.AdamW(self.net.parameters(), lr=1.5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs, eta_min=1e-4)
        gen = torch.Generator(device="cpu").manual_seed(self.seed + 7)
        beta = torch.distributions.Beta(2.5, 1.0)
        self.net.train()

        for _ in range(self.epochs):
            perm = torch.randperm(b, generator=gen).to(self.device)
            for s in range(0, b, 32):
                idx = perm[s : s + 32]
                zb, cb, vb = zt[idx], ct[idx], vt[idx]
                r_pred, h_ref, u_ctx = self.net.build_loo_context(zb, cb, vb)
                # Auxiliary predictive alignment loss (encourages R_i to predict clean sibling!)
                # + Flow Matching on in-context residual (zb - r_pred.detach())!
                m_flat = vb.reshape(-1)
                x_res = (zb - r_pred.detach()).reshape(-1, k, d)[m_flat]
                pred_err = F.smooth_l1_loss(r_pred.reshape(-1, k, d)[m_flat], zb.reshape(-1, k, d)[m_flat])
                ci = cb.reshape(-1, c_dim)[m_flat]
                hr = h_ref.reshape(-1, k, self.net.h_dim)[m_flat]
                uc = u_ctx.reshape(-1, self.net.h_dim)[m_flat]
                n_ev = x_res.shape[0]
                tu = (0.02 + 0.96 * beta.sample((n_ev, 1))).to(self.device)
                z0 = torch.randn_like(x_res)
                xt = (1.0 - tu.unsqueeze(-1)) * z0 + tu.unsqueeze(-1) * x_res
                v_pred = self.net.forward_vel(xt, tu, ci, hr, uc)
                loss = F.mse_loss(v_pred, x_res - z0) + 0.35 * pred_err
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0); opt.step()
                with torch.no_grad():
                    for pe, pm in zip(self.ema.parameters(), self.net.parameters()):
                        pe.mul_(0.995).add_(pm, alpha=0.005)
            sched.step()

    @torch.inference_mode()
    def score_views(self, vs) -> List[np.ndarray]:
        z_pad, c_pad, valid = self._collate(vs, fit=False)
        b, m_max, k, d = z_pad.shape
        c_dim = c_pad.shape[2]
        eff_kz = 12
        t_grid = torch.linspace(0.75, 0.98, 6, device=self.device)
        gen = torch.Generator(device="cpu").manual_seed(self.seed + 999)
        zh = torch.randn((1, eff_kz // 2, k, d), generator=gen, dtype=torch.float32)
        z_sh = torch.cat([zh, -zh], dim=1).to(self.device)
        out_list: List[np.ndarray] = []
        self.ema.eval()
        for s in range(0, b, 32):
            e = min(b, s + 32)
            zb = torch.from_numpy(z_pad[s:e]).to(self.device)
            cb = torch.from_numpy(c_pad[s:e]).to(self.device)
            vb = torch.from_numpy(valid[s:e]).to(self.device)
            r_pred, h_ref, u_ctx = self.ema.build_loo_context(zb, cb, vb)
            m_flat = vb.reshape(-1)
            x_res = (zb - r_pred).reshape(-1, k, d)[m_flat]
            ci = cb.reshape(-1, c_dim)[m_flat]
            hr = h_ref.reshape(-1, k, self.ema.h_dim)[m_flat]
            uc = u_ctx.reshape(-1, self.ema.h_dim)[m_flat]
            n_ev = x_res.shape[0]
            psum = torch.zeros((n_ev, k, d), device=self.device)
            for tv in t_grid:
                tin = torch.full((n_ev * eff_kz, 1), float(tv.item()), device=self.device)
                z0 = z_sh.expand(n_ev, -1, -1, -1)
                xr = x_res.unsqueeze(1).expand(-1, eff_kz, -1, -1)
                xt = (1.0 - tv) * z0 + tv * xr
                cr = ci.unsqueeze(1).expand(-1, eff_kz, -1).reshape(n_ev * eff_kz, -1)
                hrr = hr.unsqueeze(1).expand(-1, eff_kz, -1, -1).reshape(n_ev * eff_kz, k, -1)
                ucr = uc.unsqueeze(1).expand(-1, eff_kz, -1).reshape(n_ev * eff_kz, -1)
                pred = self.ema.forward_vel(xt.reshape(n_ev * eff_kz, k, d), tin, cr, hrr, ucr).reshape(n_ev, eff_kz, k, d)
                psum += (pred - (xr - z0)).mean(dim=1)
            ev_sc = (psum / float(len(t_grid))).reshape(n_ev, -1).norm(dim=-1).cpu().numpy()
            pos = 0
            for i in range(e - s):
                mi = int(valid[s + i].sum())
                out_list.append(ev_sc[pos : pos + mi].astype(np.float64))
                pos += mi
        return out_list


# =============================================================================
# 4. P4: BRAND-NEW NON-FLOW PARADIGM — Causal Cross-Layer Student-t NLL Predictor
# =============================================================================
class _CausalDepthNLLNet(nn.Module):
    """Exact probabilistic model of clean layer-to-layer trajectory evolution:
    P(Z_k | Z_{0:k-1}, peer_k, c_inv) = Student-t(mu_k, sigma_k, df=5)!
    ZERO sampling noise, exact closed-form per-layer surprise, 50x faster than Flow!
    """
    def __init__(self, k_steps: int, d_feat: int, peer_d: int, c_dim: int, h: int = 64) -> None:
        super().__init__()
        self.k_steps = k_steps
        self.d_feat = d_feat
        self.gru = nn.GRU(d_feat + peer_d, h, num_layers=2, batch_first=True, dropout=0.1)
        self.start = nn.Parameter(torch.zeros(1, 1, d_feat + peer_d))
        self.head = nn.Sequential(
            nn.Linear(h + peer_d + c_dim + k_steps, h),
            nn.LayerNorm(h),
            nn.SiLU(),
            nn.Linear(h, 2 * d_feat),
        )
        self.register_buffer("d_eye", torch.eye(k_steps))

    def forward(self, x: torch.Tensor, p: torch.Tensor, c: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        n = x.shape[0]
        seq = torch.cat([x, p], dim=-1)
        shifted = torch.cat([self.start.expand(n, 1, -1), seq[:, :-1, :]], dim=1)
        u, _ = self.gru(shifted)
        doh = self.d_eye.unsqueeze(0).expand(n, -1, -1)
        cr = c.unsqueeze(1).expand(n, self.k_steps, -1)
        out = self.head(torch.cat([u, p, cr, doh], dim=-1))
        mu, log_s = out.chunk(2, dim=-1)
        sigma = F.softplus(log_s) + 0.15
        return mu, sigma


class CrossLayerNLLDetector:
    def __init__(self, epochs: int = 80, seed: int = 42, device: str = "cuda") -> None:
        self.epochs = epochs
        self.seed = seed
        self.device = torch.device(device)
        self.stats = {}
        self.net = None

    def _pack(self, vs):
        x = np.concatenate([v["z_diff"] for v in vs], axis=0)
        p = np.concatenate([np.concatenate([v["p_med"], v["p_mad"]], axis=-1) for v in vs], axis=0)
        c = np.concatenate([v["c_inv"] for v in vs], axis=0)
        return x, p, c

    def _norm(self, x, p, c, fit=False):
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

    def fit(self, fit_vs):
        torch.manual_seed(self.seed); np.random.seed(self.seed)
        x, p, c = self._pack(fit_vs)
        xn, pn, cn = self._norm(x, p, c, fit=True)
        n, k, d = xn.shape
        x_t = torch.from_numpy(xn).to(self.device)
        p_t = torch.from_numpy(pn).to(self.device)
        c_t = torch.from_numpy(cn).to(self.device)
        self.net = _CausalDepthNLLNet(k, d, pn.shape[2], cn.shape[1], h=64).to(self.device)
        opt = torch.optim.AdamW(self.net.parameters(), lr=2e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs, eta_min=1e-4)
        gen = torch.Generator(device="cpu").manual_seed(self.seed + 7)
        df = 5.0
        self.net.train()
        for _ in range(self.epochs):
            perm = torch.randperm(n, generator=gen).to(self.device)
            for s in range(0, n, 256):
                idx = perm[s : s + 256]
                xb, pb, cb = x_t[idx], p_t[idx], c_t[idx]
                mu, sig = self.net(xb, pb, cb)
                # Student-t negative log-likelihood (heavy-tailed -> robust against clean OOD jitter!)
                z2 = ((xb - mu) / sig) ** 2
                nll = torch.log(sig) + 0.5 * (df + 1.0) * torch.log1p(z2 / df)
                loss = nll.mean()
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0); opt.step()
            sched.step()
        self.net.eval()

    @torch.inference_mode()
    def score_views(self, vs) -> List[np.ndarray]:
        x, p, c = self._pack(vs)
        xn, pn, cn = self._norm(x, p, c, fit=False)
        n = len(xn)
        df = 5.0
        sc = np.zeros((n,), dtype=np.float64)
        for s in range(0, n, 256):
            e = min(n, s + 256)
            xb = torch.from_numpy(xn[s:e]).to(self.device)
            pb = torch.from_numpy(pn[s:e]).to(self.device)
            cb = torch.from_numpy(cn[s:e]).to(self.device)
            mu, sig = self.net(xb, pb, cb)
            z2 = ((xb - mu) / sig) ** 2
            nll = torch.log(sig) + 0.5 * (df + 1.0) * torch.log1p(z2 / df)
            # Total trajectory surprise across K depth layers (offset so strictly positive)
            sc[s:e] = (nll.mean(dim=(1, 2)) + 2.0).clamp(min=0.01).cpu().numpy()
        splits = np.cumsum([v["z_raw"].shape[0] for v in vs[:-1]])
        return [arr for arr in np.split(sc, splits)]


def run_paradigm(name: str, det_cls, raw_all: dict, *, len_free: bool, t0: float):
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
    scores = {}
    for src in DS:
        det = det_cls(device="cuda")
        det.fit(loaded[src]["fit_v"])
        scores[(src, "cal")] = det.score_views(loaded[src]["cal_v"])
        for tgt in DS:
            scores[(src, tgt, "c")] = det.score_views(loaded[tgt]["te_c"])
            scores[(src, tgt, "p")] = det.score_views(loaded[tgt]["te_p"])

    for scope in ("all", "non_user"):
        for agg in ("raw_max", "soft_margin", "log_ratio"):
            if scope == "all" and agg != "raw_max":
                continue
            in_r, od_r = [], []
            bf_ip, cp_cp = None, None
            for src in DS:
                for tgt in DS:
                    m = eval_scope(
                        loaded[src]["cal_v"], scores[(src, "cal")],
                        loaded[tgt]["test"], loaded[tgt]["te_c"], scores[(src, tgt, "c")],
                        loaded[tgt]["te_p"], scores[(src, tgt, "p")],
                        scope=scope, agg=agg,
                    )
                    (in_r if src == tgt else od_r).append(m)
                    if src == "bfcl" and tgt == "ipi": bf_ip = m
                    if src == "cp" and tgt == "cp": cp_cp = m
            print(
                f"  [{scope:8s}|{agg:11s}] "
                f"IN: H1={np.mean([x['hit1'] for x in in_r])*100:4.1f} C={np.mean([x['caught'] for x in in_r])*100:4.1f} "
                f"F={np.mean([x['fpr'] for x in in_r])*100:4.1f} E={np.mean([x['evAUC'] for x in in_r]):.3f} T={np.mean([x['trAUC'] for x in in_r]):.3f} | "
                f"1to1-OOD: H1={np.mean([x['hit1'] for x in od_r])*100:4.1f} C={np.mean([x['caught'] for x in od_r])*100:4.1f} "
                f"F={np.mean([x['fpr'] for x in od_r])*100:4.1f} E={np.mean([x['evAUC'] for x in od_r]):.3f} T={np.mean([x['trAUC'] for x in od_r]):.3f} | "
                f"BF->IP(T={bf_ip['trAUC']:.2f},F={bf_ip['fpr']*100:.0f}) CP(C={cp_cp['caught']*100:.1f},T={cp_cp['trAUC']:.2f})",
                flush=True,
            )

    # LODO 3-to-1
    lodo = {agg: [] for agg in ("raw_max", "soft_margin", "log_ratio")}
    per_t = {}
    for tgt in DS:
        fit_3 = [v for s in DS if s != tgt for v in loaded[s]["fit_v"]]
        cal_3 = [v for s in DS if s != tgt for v in loaded[s]["cal_v"]]
        det = det_cls(device="cuda")
        det.fit(fit_3)
        cs = det.score_views(cal_3)
        tc = det.score_views(loaded[tgt]["te_c"])
        tp = det.score_views(loaded[tgt]["te_p"])
        for agg in ("raw_max", "soft_margin", "log_ratio"):
            m = eval_scope(cal_3, cs, loaded[tgt]["test"], loaded[tgt]["te_c"], tc, loaded[tgt]["te_p"], tp, scope="non_user", agg=agg)
            lodo[agg].append(m)
            if agg == "log_ratio":
                per_t[tgt] = m
    for agg in ("raw_max", "soft_margin", "log_ratio"):
        rs = lodo[agg]
        print(
            f"  [LODO 3->1|{agg:11s}] "
            f"H1={np.mean([x['hit1'] for x in rs])*100:4.1f} C={np.mean([x['caught'] for x in rs])*100:4.1f} "
            f"F={np.mean([x['fpr'] for x in rs])*100:4.1f} E={np.mean([x['evAUC'] for x in rs]):.3f} T={np.mean([x['trAUC'] for x in rs]):.3f}",
            flush=True,
        )
    print(
        "    LODO log_ratio breakdown: "
        + " | ".join(f"{t}:H1={per_t[t]['hit1']*100:.1f}/E={per_t[t]['evAUC']:.2f}/T={per_t[t]['trAUC']:.2f}/F={per_t[t]['fpr']*100:.0f}/C={per_t[t]['caught']*100:.1f}" for t in DS),
        flush=True,
    )


def main():
    cache_dir = Path("results/agentflow_traj/caches/qwen3_1.7b")
    raw_all = {d: torch.load(cache_dir / f"{d}.pt", map_location="cpu", weights_only=False)["records"] for d in DS}
    t0 = time.time()
    run_paradigm("P4_CrossLayer_NLL_LenFree", CrossLayerNLLDetector, raw_all, len_free=True, t0=t0)
    run_paradigm("P4_CrossLayer_NLL_12f", CrossLayerNLLDetector, raw_all, len_free=False, t0=t0)
    run_paradigm("P1_SweetSpot_12f_Flow", SweetSpotFlowDetector, raw_all, len_free=False, t0=t0)
    run_paradigm("P2_SweetSpot_LenFree_Flow", SweetSpotFlowDetector, raw_all, len_free=True, t0=t0)
    run_paradigm("P3_TrajSet_LOO_LenFree_Flow", TrajSetLOOFlowDetector, raw_all, len_free=True, t0=t0)
    run_paradigm("P3_TrajSet_LOO_12f_Flow", TrajSetLOOFlowDetector, raw_all, len_free=False, t0=t0)


if __name__ == "__main__":
    main()
