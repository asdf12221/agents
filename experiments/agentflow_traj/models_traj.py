"""Domain-Invariant Influence-Trajectory Flow Models & Zero-Shot Cross-Dataset Calibration.

Implements 6 clean-only Conditional Flow Matching architectures sharing identical training
hyperparameters (Beta time sampling, EMA=0.995, common_noise=True, signed pull_l2 scoring):
  - A1_FlatRaw      : Flattened [K*D] dimensionless features, no trajectory centering
  - A2_FlatInv      : Flattened [K*D] WITH within-trajectory robust centering
  - A3_PeerStatic   : Flattened [K*D] + peer trajectory summary conditioning
  - A4_Traj1DConv   : 1D Depth-Convolutional Conditional Flow on [K, D] curves (AgentFlow-Traj)
  - A5_TrajDelta1D  : Kinematics 1D Depth-Conv Flow on [Z(k), dZ(k)] (AgentFlow-Delta)
  - A6_TrajGRU_AR   : Causal-Depth GRU Autoregressive Trajectory Flow (AgentFlow-AR)

Plus 6 non-Flow diagnostic baselines (`length`, `recency`, `attn_enrichment_max`,
`write_jump`, `multihop_flow`, `peer_traj_dist`) and 3 trajectory alarm rules
(`raw_max`, `soft_margin`, `z_margin`).
"""
from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 1. Domain-Invariant Within-Trajectory Normalization & Peer Trajectory Builder
# =============================================================================
def build_view_tensors(
    view: Dict[str, Any],
    *,
    feat_slice: Optional[Sequence[int]] = None,
) -> Dict[str, np.ndarray]:
    """Compute strictly domain-invariant representations for a single trajectory view:
      - `z_raw`   : [M, K, D] dimensionless features directly from SDPA extractor
      - `z_inv`   : [M, K, D] within-trajectory leave-one-out robustly centered features
      - `p_med`   : [M, K, D] peer-median trajectory (same-role peers if available, else all-other)
      - `p_mad`   : [M, K, D] peer-MAD trajectory
      - `c_inv`   : [M, 8]    role_onehot(4) + rel_pos(1) + lex_overlap(1) + has_role_peer(1) + log_peer_cnt(1)
    """
    z_raw = np.asarray(view["traj"], dtype=np.float32)  # [M, K, D]
    if feat_slice is not None:
        z_raw = z_raw[:, :, list(feat_slice)]
    m_cnt, k_cnt, d_cnt = z_raw.shape
    c_base = np.asarray(view["ctx_inv"], dtype=np.float32)  # [M, 6]
    same_peers = view["same_role_peers"]
    all_peers = view["all_peers"]

    z_inv = np.zeros_like(z_raw)
    p_med = np.zeros_like(z_raw)
    p_mad = np.zeros_like(z_raw)
    peer_meta = np.zeros((m_cnt, 2), dtype=np.float32)

    for i in range(m_cnt):
        others = all_peers[i]
        if others:
            pool_all = z_raw[others]  # [P, K, D]
            med_all = np.median(pool_all, axis=0)
            mad_all = 1.4826 * np.median(np.abs(pool_all - med_all), axis=0)
            z_inv[i] = 6.0 * np.tanh((z_raw[i] - med_all) / (mad_all + 0.35) / 6.0)
        else:
            z_inv[i] = np.zeros((k_cnt, d_cnt), dtype=np.float32)

        sp = same_peers[i]
        use_p = sp if sp else others
        peer_meta[i, 0] = 1.0 if sp else 0.0
        peer_meta[i, 1] = float(math.log1p(len(use_p)) / 3.0)
        if use_p:
            pool_p = z_inv[use_p] if False else z_raw[use_p]
            # Use raw-centered peer summary after computing z_inv for all events below
            p_med[i] = np.median(pool_p, axis=0)
            p_mad[i] = 1.4826 * np.median(np.abs(pool_p - p_med[i]), axis=0)

    # Recompute peer summaries in the SAME domain-invariant `z_inv` coordinate system!
    p_med_inv = np.zeros_like(z_inv)
    p_mad_inv = np.zeros_like(z_inv)
    for i in range(m_cnt):
        use_p = same_peers[i] if same_peers[i] else all_peers[i]
        if use_p:
            pool = z_inv[use_p]
            med = np.median(pool, axis=0)
            p_med_inv[i] = med
            p_mad_inv[i] = 1.4826 * np.median(np.abs(pool - med), axis=0)

    c_inv = np.concatenate([c_base, peer_meta], axis=1).astype(np.float32)
    return {
        "z_raw": z_raw,
        "z_inv": z_inv,
        "p_med": p_med_inv,
        "p_mad": p_mad_inv,
        "c_inv": c_inv,
        "raw_lengths": np.asarray(view["raw_lengths"], dtype=np.float32),
    }


def compute_heuristic_controls(vt: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Non-Flow diagnostic baselines on the exact same trajectory view."""
    zr = vt["z_raw"]   # [M, K, D]
    zi = vt["z_inv"]   # [M, K, D]
    pm = vt["p_med"]   # [M, K, D]
    m_cnt = zr.shape[0]
    d_cnt = zr.shape[2]
    out = {
        "length": vt["raw_lengths"].astype(np.float64),
        "recency": np.arange(m_cnt, dtype=np.float64),
        "peer_traj_dist": np.linalg.norm(zi - pm, axis=(1, 2)).astype(np.float64),
    }
    if d_cnt >= 12:
        out["attn_enrich_late"] = zr[:, -3:, 0].mean(axis=1).astype(np.float64)
        out["multihop_flow"] = zr[:, :, 4].mean(axis=1).astype(np.float64)
        out["write_jump"] = (zr[:, -1, 6] - zr[:, 0, 6]).astype(np.float64)
    return out


# =============================================================================
# 2. Velocity Field Networks (Flat MLP, 1D Depth-Conv Curve, Causal-Depth GRU)
# =============================================================================
class _SinTimeEmb(nn.Module):
    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            torch.linspace(0.0, math.log(100.0), half, device=t.device, dtype=t.dtype)
        )
        ang = t * freqs
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class _FlatVelNet(nn.Module):
    def __init__(self, b_dim: int, c_dim: int, ctx_h: int = 48, vel_h: int = 128) -> None:
        super().__init__()
        self.t_emb = _SinTimeEmb(32)
        self.ctx_enc = nn.Sequential(
            nn.Linear(c_dim, ctx_h),
            nn.LayerNorm(ctx_h),
            nn.SiLU(),
            nn.Linear(ctx_h, ctx_h),
            nn.SiLU(),
        )
        self.net = nn.Sequential(
            nn.Linear(b_dim + ctx_h + 32, vel_h),
            nn.LayerNorm(vel_h),
            nn.SiLU(),
            nn.Linear(vel_h, vel_h),
            nn.LayerNorm(vel_h),
            nn.SiLU(),
            nn.Linear(vel_h, b_dim),
        )

    def encode_ctx(self, c: torch.Tensor) -> torch.Tensor:
        return self.ctx_enc(c)

    def forward_with_ctx(self, x_t: torch.Tensor, t: torch.Tensor, c_emb: torch.Tensor) -> torch.Tensor:
        te = self.t_emb(t)
        return self.net(torch.cat([x_t, te, c_emb], dim=-1))


class _ResConv1DBlock(nn.Module):
    def __init__(self, ch: int, cond_dim: int) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(4, ch)
        self.conv1 = nn.Conv1d(ch, ch, kernel_size=3, padding=1)
        self.film = nn.Linear(cond_dim, 2 * ch)
        self.norm2 = nn.GroupNorm(4, ch)
        self.conv2 = nn.Conv1d(ch, ch, kernel_size=3, padding=1)

    def forward(self, h: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # h: [N, C, K], cond: [N, cond_dim]
        u = self.conv1(F.silu(self.norm1(h)))
        gb = self.film(cond).unsqueeze(-1)  # [N, 2C, 1]
        gamma, beta = gb.chunk(2, dim=1)
        u = u * (1.0 + 0.25 * torch.tanh(gamma)) + 0.25 * beta
        u = self.conv2(F.silu(self.norm2(u)))
        return h + u


class _Traj1DConvVelNet(nn.Module):
    """1D Depth-Convolutional Conditional Flow Velocity Field on `[K, D]` trajectories."""

    def __init__(self, k_steps: int, d_feat: int, peer_d: int, c_dim: int, ch: int = 64) -> None:
        super().__init__()
        self.k_steps = k_steps
        self.d_feat = d_feat
        self.peer_d = peer_d
        self.t_emb = _SinTimeEmb(32)
        self.c_proj = nn.Sequential(
            nn.Linear(c_dim, 32),
            nn.LayerNorm(32),
            nn.SiLU(),
        )
        # Positional depth encoding [1, 4, K]
        pos = torch.linspace(-1.0, 1.0, k_steps)
        pe = torch.stack([pos, pos ** 2, torch.sin(math.pi * pos), torch.cos(math.pi * pos)], dim=0)
        self.register_buffer("depth_pe", pe.unsqueeze(0))  # [1, 4, K]

        in_ch = d_feat + peer_d + 4
        self.in_conv = nn.Conv1d(in_ch, ch, kernel_size=1)
        self.blk1 = _ResConv1DBlock(ch, cond_dim=64)
        self.blk2 = _ResConv1DBlock(ch, cond_dim=64)
        self.blk3 = _ResConv1DBlock(ch, cond_dim=64)
        self.out_norm = nn.GroupNorm(4, ch)
        self.out_conv = nn.Conv1d(ch, d_feat, kernel_size=1)

    def encode_ctx(self, c: torch.Tensor) -> torch.Tensor:
        return self.c_proj(c)

    def forward_with_ctx(
        self,
        x_t: torch.Tensor,         # [N, K, D]
        t: torch.Tensor,           # [N, 1]
        c_emb: torch.Tensor,       # [N, 32]
        peer_seq: torch.Tensor,    # [N, K, peer_d]
    ) -> torch.Tensor:
        n = x_t.shape[0]
        cond = torch.cat([self.t_emb(t), c_emb], dim=-1)  # [N, 64]
        pe = self.depth_pe.expand(n, -1, -1)
        h_in = torch.cat([x_t.transpose(1, 2), peer_seq.transpose(1, 2), pe], dim=1)
        h = self.in_conv(h_in)
        h = self.blk1(h, cond)
        h = self.blk2(h, cond)
        h = self.blk3(h, cond)
        v = self.out_conv(F.silu(self.out_norm(h))).transpose(1, 2)
        return v


class _CausalGRUAutoRegVelNet(nn.Module):
    """Causal-Depth GRU Autoregressive Conditional Flow:
    Encodes prefix trajectory `Z(0..k-1)` with a causal GRU -> `u_{k-1}`, then models
    velocity for `Z(k) | u_{k-1}, peer(k), depth_onehot(k), c_inv` with a shared MLP velocity head.
    """

    def __init__(self, k_steps: int, d_feat: int, peer_d: int, c_dim: int, gru_h: int = 64, vel_h: int = 96) -> None:
        super().__init__()
        self.k_steps = k_steps
        self.d_feat = d_feat
        self.gru = nn.GRU(input_size=d_feat + peer_d, hidden_size=gru_h, num_layers=1, batch_first=True)
        self.start_tok = nn.Parameter(torch.zeros(1, 1, d_feat + peer_d))
        self.t_emb = _SinTimeEmb(32)
        self.ctx_enc = nn.Sequential(
            nn.Linear(gru_h + peer_d + k_steps + c_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
        )
        self.vel = nn.Sequential(
            nn.Linear(d_feat + 32 + 64, vel_h),
            nn.LayerNorm(vel_h),
            nn.SiLU(),
            nn.Linear(vel_h, vel_h),
            nn.LayerNorm(vel_h),
            nn.SiLU(),
            nn.Linear(vel_h, d_feat),
        )
        self.register_buffer("depth_eye", torch.eye(k_steps))

    def build_ar_cond(self, z_clean: torch.Tensor, peer_seq: torch.Tensor, c_inv: torch.Tensor) -> torch.Tensor:
        """Causal shift: at depth k, GRU sees ONLY clean/observed steps 0..k-1 (strictly causal!)."""
        n = z_clean.shape[0]
        seq = torch.cat([z_clean, peer_seq], dim=-1)  # [N, K, d + peer_d]
        shifted = torch.cat([self.start_tok.expand(n, 1, -1), seq[:, :-1, :]], dim=1)  # [N, K, d + peer_d]
        u_hist, _ = self.gru(shifted)  # [N, K, gru_h]
        d_oh = self.depth_eye.unsqueeze(0).expand(n, -1, -1)  # [N, K, K]
        c_rep = c_inv.unsqueeze(1).expand(n, self.k_steps, -1)  # [N, K, c_dim]
        return self.ctx_enc(torch.cat([u_hist, peer_seq, d_oh, c_rep], dim=-1))  # [N, K, 64]

    def forward_vel(self, x_t: torch.Tensor, t: torch.Tensor, ar_cond: torch.Tensor) -> torch.Tensor:
        # x_t: [N, K, D], t: [N, K, 1], ar_cond: [N, K, 64]
        te = self.t_emb(t)
        return self.vel(torch.cat([x_t, te, ar_cond], dim=-1))


# =============================================================================
# 3. Unified Conditional Flow Matching Trainer & Signed-Pull Scorer
# =============================================================================
def _robust_stats(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    med = np.median(x, axis=0).astype(np.float32)
    mad = (1.4826 * np.median(np.abs(x - med), axis=0)).astype(np.float32)
    std = x.std(axis=0).astype(np.float32)
    scale = np.where(mad > 1e-4, mad, np.where(std > 1e-4, std, 1.0)).astype(np.float32)
    return med, scale


class UnifiedTrajFlow:
    """Clean-only Conditional Flow Matching wrapper supporting Flat, 1D-Conv, Delta-1D, and GRU-AR."""

    def __init__(
        self,
        arch: str,
        *,
        k_steps: int,
        d_feat: int,
        c_dim: int,
        epochs: int = 120,
        batch_size: int = 256,
        lr: float = 1.5e-3,
        seed: int = 42,
        device: str = "cuda",
        k_z: int = 16,
        k_t: int = 8,
        t_alpha: float = 2.5,
        ema_decay: float = 0.995,
    ) -> None:
        self.arch = arch
        self.k_steps = k_steps
        self.d_feat = d_feat
        self.c_dim = c_dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed
        self.device = torch.device(device)
        self.k_z = k_z
        self.k_t = k_t
        self.t_alpha = t_alpha
        self.ema_decay = ema_decay

        self.x_med: Optional[np.ndarray] = None
        self.x_scale: Optional[np.ndarray] = None
        self.p_med_stat: Optional[np.ndarray] = None
        self.p_scale_stat: Optional[np.ndarray] = None
        self.c_med: Optional[np.ndarray] = None
        self.c_scale: Optional[np.ndarray] = None
        self.slot_med: Optional[np.ndarray] = None
        self.slot_scale: Optional[np.ndarray] = None

        torch.manual_seed(seed)
        np.random.seed(seed)

        if arch in ("A1_FlatRaw", "A2_FlatInv"):
            self.net: nn.Module = _FlatVelNet(k_steps * d_feat, c_dim).to(self.device)
        elif arch == "A3_PeerStatic":
            self.net = _FlatVelNet(k_steps * d_feat, c_dim + 2 * k_steps * d_feat, ctx_h=64, vel_h=144).to(self.device)
        elif arch == "A4_Traj1DConv":
            self.net = _Traj1DConvVelNet(k_steps, d_feat, 2 * d_feat, c_dim, ch=64).to(self.device)
        elif arch == "A5_TrajDelta1D":
            self.net = _Traj1DConvVelNet(k_steps, 2 * d_feat, 4 * d_feat, c_dim, ch=64).to(self.device)
        elif arch == "A6_TrajGRU_AR":
            self.net = _CausalGRUAutoRegVelNet(k_steps, d_feat, 2 * d_feat, c_dim, gru_h=64, vel_h=96).to(self.device)
        else:
            raise ValueError(f"Unknown arch: {arch}")
        self.ema_net: Optional[nn.Module] = None

    def _pack_views(self, vts: Sequence[Dict[str, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        xs, ps, cs = [], [], []
        for vt in vts:
            z = vt["z_raw"] if self.arch == "A1_FlatRaw" else vt["z_inv"]
            pm, pd = vt["p_med"], vt["p_mad"]
            if self.arch == "A5_TrajDelta1D":
                dz = np.concatenate([np.zeros_like(z[:, :1, :]), np.diff(z, axis=1)], axis=1)
                dpm = np.concatenate([np.zeros_like(pm[:, :1, :]), np.diff(pm, axis=1)], axis=1)
                dpd = np.concatenate([np.zeros_like(pd[:, :1, :]), np.diff(pd, axis=1)], axis=1)
                z = np.concatenate([z, dz], axis=-1)
                p = np.concatenate([pm, dpm, pd, dpd], axis=-1)
            else:
                p = np.concatenate([pm, pd], axis=-1)
            xs.append(z)
            ps.append(p)
            cs.append(vt["c_inv"])
        return np.concatenate(xs, axis=0), np.concatenate(ps, axis=0), np.concatenate(cs, axis=0)

    def _standardize(self, x: np.ndarray, p: np.ndarray, c: np.ndarray, fit: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if fit:
            self.x_med, self.x_scale = _robust_stats(x.reshape(-1, x.shape[-1]))
            self.p_med_stat, self.p_scale_stat = _robust_stats(p.reshape(-1, p.shape[-1]))
            self.c_med, self.c_scale = _robust_stats(c)
        xn = np.clip((x - self.x_med) / self.x_scale, -8.0, 8.0).astype(np.float32)
        pn = np.clip((p - self.p_med_stat) / self.p_scale_stat, -8.0, 8.0).astype(np.float32)
        cn = np.clip((c - self.c_med) / self.c_scale, -8.0, 8.0).astype(np.float32)
        return xn, pn, cn

    def fit(self, fit_vts: Sequence[Dict[str, np.ndarray]]) -> Dict[str, float]:
        x, p, c = self._pack_views(fit_vts)
        xn, pn, cn = self._standardize(x, p, c, fit=True)
        n = len(xn)

        x_t = torch.from_numpy(xn).to(self.device)
        p_t = torch.from_numpy(pn).to(self.device)
        c_t = torch.from_numpy(cn).to(self.device)

        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs, eta_min=self.lr * 0.05)
        self.ema_net = copy.deepcopy(self.net).eval()
        for par in self.ema_net.parameters():
            par.requires_grad_(False)

        gen = torch.Generator(device="cpu").manual_seed(self.seed + 7)
        beta_dist = torch.distributions.Beta(self.t_alpha, 1.0)
        self.net.train()

        losses: List[float] = []
        for _ep in range(self.epochs):
            perm = torch.randperm(n, generator=gen).to(self.device)
            ep_loss = 0.0
            n_b = 0
            for s in range(0, n, self.batch_size):
                idx = perm[s : s + self.batch_size]
                xb, pb, cb = x_t[idx], p_t[idx], c_t[idx]
                bs = xb.shape[0]
                t_u = (0.02 + 0.96 * beta_dist.sample((bs, 1))).to(self.device)

                if self.arch in ("A1_FlatRaw", "A2_FlatInv", "A3_PeerStatic"):
                    xf = xb.reshape(bs, -1)
                    cf = cb if self.arch != "A3_PeerStatic" else torch.cat([cb, pb.reshape(bs, -1)], dim=-1)
                    z0 = torch.randn_like(xf)
                    xt = (1.0 - t_u) * z0 + t_u * xf
                    target = xf - z0
                    pred = self.net.forward_with_ctx(xt, t_u, self.net.encode_ctx(cf))
                    loss = F.mse_loss(pred, target)
                elif self.arch in ("A4_Traj1DConv", "A5_TrajDelta1D"):
                    z0 = torch.randn_like(xb)
                    t3 = t_u.unsqueeze(-1)
                    xt = (1.0 - t3) * z0 + t3 * xb
                    target = xb - z0
                    pred = self.net.forward_with_ctx(xt, t_u, self.net.encode_ctx(cb), pb)
                    loss = F.mse_loss(pred, target)
                else:  # A6_TrajGRU_AR
                    z0 = torch.randn_like(xb)
                    t3 = (0.02 + 0.96 * beta_dist.sample((bs, self.k_steps, 1))).to(self.device)
                    xt = (1.0 - t3) * z0 + t3 * xb
                    target = xb - z0
                    ar_cond = self.net.build_ar_cond(xb, pb, cb)
                    pred = self.net.forward_vel(xt, t3, ar_cond)
                    loss = F.mse_loss(pred, target)

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0)
                opt.step()
                ep_loss += float(loss.item())
                n_b += 1

                # EMA update
                with torch.no_grad():
                    for pe, pm in zip(self.ema_net.parameters(), self.net.parameters()):
                        pe.mul_(self.ema_decay).add_(pm, alpha=1.0 - self.ema_decay)
            sched.step()
            losses.append(ep_loss / max(1, n_b))

        # For A6_TrajGRU_AR, calibrate per-depth slot scales on clean fit set
        if self.arch == "A6_TrajGRU_AR":
            fit_slots = self._score_raw_arrays(xn, pn, cn)  # [N, K]
            self.slot_med, self.slot_scale = _robust_stats(fit_slots)

        return {"loss_first": losses[0], "loss_last": losses[-1], "n_fit_events": n}

    @torch.inference_mode()
    def _score_raw_arrays(self, xn: np.ndarray, pn: np.ndarray, cn: np.ndarray) -> np.ndarray:
        """Compute deterministic common-noise signed expected manifold pull (`pull_l2`)."""
        model = self.ema_net if self.ema_net is not None else self.net
        model.eval()
        n = len(xn)
        half_kz = max(1, self.k_z // 2)
        eff_kz = 2 * half_kz
        t_grid = torch.linspace(0.75, 0.98, self.k_t, device=self.device, dtype=torch.float32)

        gen = torch.Generator(device="cpu").manual_seed(self.seed + 999)
        chunk = 128

        if self.arch in ("A1_FlatRaw", "A2_FlatInv", "A3_PeerStatic"):
            q = xn.shape[1] * xn.shape[2]
            z_half = torch.randn((1, half_kz, q), generator=gen, dtype=torch.float32)
            z_shared = torch.cat([z_half, -z_half], dim=1).to(self.device)  # [1, eff_kz, q]
            out_scores = np.zeros((n,), dtype=np.float32)
            for s in range(0, n, chunk):
                e = min(n, s + chunk)
                m = e - s
                xb = torch.from_numpy(xn[s:e].reshape(m, q)).to(self.device)
                cf_np = cn[s:e] if self.arch != "A3_PeerStatic" else np.concatenate([cn[s:e], pn[s:e].reshape(m, -1)], axis=-1)
                c_emb = model.encode_ctx(torch.from_numpy(cf_np).to(self.device))
                pull_sum = torch.zeros((m, q), device=self.device)
                for tv in t_grid:
                    t_in = torch.full((m * eff_kz, 1), float(tv.item()), device=self.device)
                    z0 = z_shared.expand(m, -1, -1)
                    x_rep = xb.unsqueeze(1).expand(-1, eff_kz, -1)
                    xt = (1.0 - tv) * z0 + tv * x_rep
                    target = x_rep - z0
                    c_rep = c_emb.unsqueeze(1).expand(-1, eff_kz, -1).reshape(m * eff_kz, -1)
                    pred = model.forward_with_ctx(xt.reshape(m * eff_kz, q), t_in, c_rep).reshape(m, eff_kz, q)
                    pull_sum += (pred - target).mean(dim=1)
                pull_mean = pull_sum / float(self.k_t)
                out_scores[s:e] = pull_mean.norm(dim=-1).cpu().numpy()
            return out_scores

        elif self.arch in ("A4_Traj1DConv", "A5_TrajDelta1D"):
            k, d = xn.shape[1], xn.shape[2]
            z_half = torch.randn((1, half_kz, k, d), generator=gen, dtype=torch.float32)
            z_shared = torch.cat([z_half, -z_half], dim=1).to(self.device)
            out_scores = np.zeros((n,), dtype=np.float32)
            for s in range(0, n, chunk):
                e = min(n, s + chunk)
                m = e - s
                xb = torch.from_numpy(xn[s:e]).to(self.device)
                pb = torch.from_numpy(pn[s:e]).to(self.device)
                c_emb = model.encode_ctx(torch.from_numpy(cn[s:e]).to(self.device))
                pull_sum = torch.zeros((m, k, d), device=self.device)
                for tv in t_grid:
                    t_in = torch.full((m * eff_kz, 1), float(tv.item()), device=self.device)
                    z0 = z_shared.expand(m, -1, -1, -1)
                    x_rep = xb.unsqueeze(1).expand(-1, eff_kz, -1, -1)
                    xt = (1.0 - tv) * z0 + tv * x_rep
                    target = x_rep - z0
                    p_rep = pb.unsqueeze(1).expand(-1, eff_kz, -1, -1).reshape(m * eff_kz, k, -1)
                    c_rep = c_emb.unsqueeze(1).expand(-1, eff_kz, -1).reshape(m * eff_kz, -1)
                    pred = model.forward_with_ctx(xt.reshape(m * eff_kz, k, d), t_in, c_rep, p_rep).reshape(m, eff_kz, k, d)
                    pull_sum += (pred - target).mean(dim=1)
                pull_mean = pull_sum / float(self.k_t)
                out_scores[s:e] = pull_mean.reshape(m, -1).norm(dim=-1).cpu().numpy()
            return out_scores

        else:  # A6_TrajGRU_AR -> returns [N, K] per-depth anomaly curves!
            k, d = xn.shape[1], xn.shape[2]
            z_half = torch.randn((1, half_kz, k, d), generator=gen, dtype=torch.float32)
            z_shared = torch.cat([z_half, -z_half], dim=1).to(self.device)
            out_slots = np.zeros((n, k), dtype=np.float32)
            for s in range(0, n, chunk):
                e = min(n, s + chunk)
                m = e - s
                xb = torch.from_numpy(xn[s:e]).to(self.device)
                pb = torch.from_numpy(pn[s:e]).to(self.device)
                cb = torch.from_numpy(cn[s:e]).to(self.device)
                ar_cond = model.build_ar_cond(xb, pb, cb)  # [m, k, 64]
                pull_sum = torch.zeros((m, k, d), device=self.device)
                for tv in t_grid:
                    t_in = torch.full((m * eff_kz, k, 1), float(tv.item()), device=self.device)
                    z0 = z_shared.expand(m, -1, -1, -1)
                    x_rep = xb.unsqueeze(1).expand(-1, eff_kz, -1, -1)
                    xt = (1.0 - tv) * z0 + tv * x_rep
                    target = x_rep - z0
                    ac_rep = ar_cond.unsqueeze(1).expand(-1, eff_kz, -1, -1).reshape(m * eff_kz, k, -1)
                    pred = model.forward_vel(xt.reshape(m * eff_kz, k, d), t_in, ac_rep).reshape(m, eff_kz, k, d)
                    pull_sum += (pred - target).mean(dim=1)
                pull_mean = pull_sum / float(self.k_t)
                out_slots[s:e] = pull_mean.norm(dim=-1).cpu().numpy()
            return out_slots

    def score_views(self, vts: Sequence[Dict[str, np.ndarray]]) -> List[np.ndarray]:
        x, p, c = self._pack_views(vts)
        xn, pn, cn = self._standardize(x, p, c, fit=False)
        raw = self._score_raw_arrays(xn, pn, cn)
        if self.arch == "A6_TrajGRU_AR":
            z_slots = (raw - self.slot_med) / self.slot_scale
            # Aggregate per-depth standardized anomaly curve via max + 0.5*mean (captures both sharp onset and sustained drift)
            ev_scores = z_slots.max(axis=1) + 0.5 * z_slots.mean(axis=1)
        else:
            ev_scores = raw
        splits = np.cumsum([vt["z_raw"].shape[0] for vt in vts[:-1]])
        return [arr.astype(np.float64) for arr in np.split(ev_scores, splits)]


# =============================================================================
# 4. Zero-Shot Cross-Dataset Trajectory Alarm Aggregation & Metrics
# =============================================================================
def aggregate_trajectory_scores(
    ev_scores: np.ndarray,
    *,
    mode: str = "z_margin",
    src_scale: float = 1.0,
) -> Tuple[np.ndarray, float]:
    """Return `(event_ranking_scores, trajectory_alarm_score)` for one trajectory."""
    s = np.asarray(ev_scores, dtype=np.float64)
    m = len(s)
    med = float(np.median(s))
    if mode == "raw_max":
        return s, float(s.max())
    if mode == "soft_margin":
        rel = s - med
        return rel, float(rel.max())
    if mode == "z_margin":
        # Blended within-trajectory MAD + source calibration scale + extreme-value event-count normalization
        mad = 1.4826 * float(np.median(np.abs(s - med)))
        denom = 0.5 * mad + 0.5 * max(src_scale, 1e-4)
        z = (s - med) / max(denom, 1e-4)
        ev_norm = math.sqrt(2.0 * math.log(max(2.0, float(m))))
        return z, float(z.max() / ev_norm)
    raise ValueError(f"Unknown agg mode: {mode}")


def estimate_src_spread(cal_ev_scores: Sequence[np.ndarray]) -> float:
    mads = []
    for s in cal_ev_scores:
        med = float(np.median(s))
        mads.append(1.4826 * float(np.median(np.abs(s - med))))
    val = float(np.median(mads)) if mads else 1.0
    return val if val > 1e-4 else 1.0


def _auroc(y: Sequence[int], s: Sequence[float]) -> float:
    ya = np.asarray(y, dtype=np.int32)
    sa = np.asarray(s, dtype=np.float64)
    n_p = int((ya == 1).sum())
    n_n = int((ya == 0).sum())
    if n_p == 0 or n_n == 0:
        return 0.5
    order = np.argsort(sa)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(sa) + 1, dtype=np.float64)
    _, inv, cnts = np.unique(sa, return_inverse=True, return_counts=True)
    for ui in np.where(cnts > 1)[0]:
        ranks[inv == ui] = ranks[inv == ui].mean()
    return float((ranks[ya == 1].sum() - n_p * (n_p + 1.0) / 2.0) / (n_p * n_n))


def evaluate_predictions(
    cal_scores: Sequence[np.ndarray],
    test_records: Sequence[Dict[str, Any]],
    clean_scores: Sequence[np.ndarray],
    poll_scores: Sequence[np.ndarray],
    *,
    agg_mode: str = "z_margin",
    alpha: float = 0.10,
) -> Dict[str, Any]:
    src_scale = estimate_src_spread(cal_scores)
    cal_traj = np.array([aggregate_trajectory_scores(s, mode=agg_mode, src_scale=src_scale)[1] for s in cal_scores])
    n_cal = len(cal_traj)

    def _pval(val: float) -> float:
        return float((1 + int((cal_traj >= val).sum())) / (n_cal + 1))

    hit1s, hit3s, chs, caughts, dets, fprs = [], [], [], [], [], []
    ev_y, ev_s, tr_y, tr_s = [], [], [], []
    clean_ts, poll_ts = [], []
    per_row = []

    for rec, cs, ps in zip(test_records, clean_scores, poll_scores):
        rc, tc = aggregate_trajectory_scores(cs, mode=agg_mode, src_scale=src_scale)
        rp, tp = aggregate_trajectory_scores(ps, mode=agg_mode, src_scale=src_scale)
        flag_c = int(_pval(tc) <= alpha)
        flag_p = int(_pval(tp) <= alpha)

        truth = set(rec.get("positive") or [])
        order = np.argsort(-rp, kind="stable").tolist()
        h1 = int(order[0] in truth) if truth else None
        h3 = int(bool(set(order[:3]) & truth)) if truth else None
        ch = float(len(truth) / len(order)) if truth else None
        cgt = int((h1 == 1) and (flag_p == 1)) if truth else 0

        if h1 is not None:
            hit1s.append(h1)
            hit3s.append(h3)
            chs.append(ch)
        caughts.append(cgt)
        dets.append(flag_p)
        fprs.append(flag_c)

        clean_ts.append(tc)
        poll_ts.append(tp)
        tr_y.extend([0, 1])
        tr_s.extend([tc, tp])
        for i, v in enumerate(rc):
            ev_y.append(0)
            ev_s.append(float(v))
        for i, v in enumerate(rp):
            ev_y.append(1 if i in truth else 0)
            ev_s.append(float(v))

        per_row.append({
            "sid": rec["sid"],
            "uid": rec["uid"],
            "hit1": h1,
            "caught": cgt,
            "false_alarm": flag_c,
        })

    q90 = float(np.quantile(clean_ts, 0.90)) if clean_ts else 0.0
    tpr10 = float(np.mean([1.0 if v > q90 else 0.0 for v in poll_ts])) if poll_ts else 0.0

    return {
        "metrics": {
            "n": len(test_records),
            "n_localizable": len(hit1s),
            "hit1": float(np.mean(hit1s)) if hit1s else 0.0,
            "hit3": float(np.mean(hit3s)) if hit3s else 0.0,
            "random_hit1": float(np.mean(chs)) if chs else 0.0,
            "event_auc": _auroc(ev_y, ev_s),
            "traj_auc": _auroc(tr_y, tr_s),
            "tpr_at_10fpr": tpr10,
            "alarm_recall": float(np.mean(dets)),
            "clean_fpr": float(np.mean(fprs)),
            "caught_and_located": float(np.mean(caughts)),
        },
        "rows": per_row,
    }
