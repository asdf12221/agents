"""HistoFlow v4-Slim: Stripped-Down, Pure White-Box Single-Model HistoFlow v4.

Directly refactors `flow_v4_models.py` by removing every redundant or shortcut-prone component:
  - REMOVED: 3-block factorization x 2 views (6 Flow networks -> 1 single Flow network).
  - REMOVED: Rank-Gauss Copula, CausalSeq RNN/Transformer, Exact RK4 CNF Jacobian-trace NLL,
             Fisher/z-score dual-view fusion, and dual-temporal (c_origin + c_current) duplication.
  - REMOVED: 14d structural / format / ID shortcut features and PCA (pure white-box default).
  - UPGRADED: Unidirectional h_{<i} replaced by parameter-free, bidirectional leave-one-out
              trajectory median `med_{-i} = median_{j != i}(b_j)` in the condition vector c,
              capturing both earlier and later competing events with zero extra parameters.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn


def group_indices_by_traj(traj_keys: Sequence[str]) -> List[List[int]]:
    buckets: Dict[str, List[int]] = defaultdict(list)
    order: List[str] = []
    for idx, key in enumerate(traj_keys):
        if key not in buckets:
            order.append(key)
        buckets[key].append(idx)
    return [buckets[k] for k in order]


def leave_one_out_median(b_n: np.ndarray, traj_keys: Sequence[str]) -> np.ndarray:
    """Parameter-free, bidirectional peer context: med_{-i} = median_{j != i}(b_j).

    Robust to a single polluted event contaminating clean peers' context, and sees
    competing events both before and after event i inside the same trajectory.
    """
    n, d = b_n.shape
    out = np.zeros((n, d), dtype=np.float32)
    for g in group_indices_by_traj(traj_keys):
        m = len(g)
        if m <= 1:
            continue
        vals = b_n[g]  # [m, d]
        for local_i, global_i in enumerate(g):
            peers = np.delete(vals, local_i, axis=0)
            out[global_i] = np.median(peers, axis=0).astype(np.float32)
    return out


class _SmoothVelNet(nn.Module):
    """Exact HistoFlow v4 SiLU conditional velocity MLP (single unified model)."""

    def __init__(self, b_dim: int, c_dim: int, ctx_h: int = 48, vel_h: int = 96) -> None:
        super().__init__()
        self.c_dim = int(c_dim)
        if self.c_dim > 0:
            self.ctx_enc = nn.Sequential(
                nn.Linear(self.c_dim, ctx_h),
                nn.SiLU(),
                nn.Linear(ctx_h, ctx_h),
                nn.SiLU(),
            )
            eff_c = ctx_h
        else:
            self.ctx_enc = None
            eff_c = 0
        self.vel = nn.Sequential(
            nn.Linear(b_dim + eff_c + 1, vel_h),
            nn.SiLU(),
            nn.Linear(vel_h, vel_h),
            nn.SiLU(),
            nn.Linear(vel_h, vel_h),
            nn.SiLU(),
            nn.Linear(vel_h, b_dim),
        )

    def encode_ctx(self, c: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if self.ctx_enc is None or c is None:
            return None
        return self.ctx_enc(c)

    def forward_with_ctx(
        self, x_t: torch.Tensor, c_emb: Optional[torch.Tensor], t: torch.Tensor
    ) -> torch.Tensor:
        if c_emb is not None:
            return self.vel(torch.cat([x_t, c_emb, t], dim=-1))
        return self.vel(torch.cat([x_t, t], dim=-1))


class HistoFlowV4Slim:
    """Single-model HistoFlow v4 with MAD-truncated residual scoring and Split Conformal FPR control."""

    def __init__(
        self,
        b_dim: int,
        c_dim: int = 0,
        *,
        use_peer_ctx: bool = True,
        ctx_h: int = 48,
        vel_h: int = 96,
        tau: float = 10.0,
        k_z: int = 16,
        k_t: int = 8,
        epochs: int = 140,
        batch_size: int = 128,
        lr: float = 1e-3,
        seed: int = 42,
        device: str = "cpu",
    ) -> None:
        self.b_dim = int(b_dim)
        self.raw_c_dim = int(c_dim)
        self.use_peer_ctx = bool(use_peer_ctx)
        self.total_c_dim = self.raw_c_dim + (self.b_dim if self.use_peer_ctx else 0)
        self.tau = float(tau)
        self.k_z = int(k_z)
        self.k_t = int(k_t)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.seed = int(seed)
        self.device = torch.device(device)

        torch.manual_seed(self.seed)
        self.net = _SmoothVelNet(self.b_dim, self.total_c_dim, ctx_h=ctx_h, vel_h=vel_h).to(self.device)

        self.b_mean: Optional[np.ndarray] = None
        self.b_std: Optional[np.ndarray] = None
        self.c_mean: Optional[np.ndarray] = None
        self.c_std: Optional[np.ndarray] = None
        self.mad_scale: Optional[np.ndarray] = None
        self.cal_traj_scores: Optional[np.ndarray] = None

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.net.parameters() if p.requires_grad)

    def _fit_norm(
        self, b: np.ndarray, c: Optional[np.ndarray], traj_keys: Sequence[str]
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        self.b_mean = b.mean(axis=0, keepdims=True).astype(np.float32)
        self.b_std = np.maximum(b.std(axis=0, keepdims=True), 1e-4).astype(np.float32)
        b_n = ((b - self.b_mean) / self.b_std).astype(np.float32)
        med = np.median(b_n, axis=0)
        self.mad_scale = np.maximum(np.median(np.abs(b_n - med), axis=0), 1e-2).astype(np.float32)

        parts: List[np.ndarray] = []
        if c is not None and self.raw_c_dim > 0:
            self.c_mean = c.mean(axis=0, keepdims=True).astype(np.float32)
            self.c_std = np.maximum(c.std(axis=0, keepdims=True), 1e-4).astype(np.float32)
            parts.append(((c - self.c_mean) / self.c_std).astype(np.float32))
        if self.use_peer_ctx:
            parts.append(leave_one_out_median(b_n, traj_keys))
        c_full = np.concatenate(parts, axis=1) if parts else None
        return b_n, c_full

    def _apply_norm(
        self, b: np.ndarray, c: Optional[np.ndarray], traj_keys: Sequence[str]
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        assert self.b_mean is not None and self.b_std is not None
        b_n = ((b - self.b_mean) / self.b_std).astype(np.float32)
        parts: List[np.ndarray] = []
        if c is not None and self.raw_c_dim > 0:
            assert self.c_mean is not None and self.c_std is not None
            parts.append(((c - self.c_mean) / self.c_std).astype(np.float32))
        if self.use_peer_ctx:
            parts.append(leave_one_out_median(b_n, traj_keys))
        c_full = np.concatenate(parts, axis=1) if parts else None
        return b_n, c_full

    def fit(
        self,
        b_clean: np.ndarray,
        traj_keys: Sequence[str],
        c_clean: Optional[np.ndarray] = None,
    ) -> List[float]:
        torch.manual_seed(self.seed)
        b_n, c_full = self._fit_norm(b_clean, c_clean, traj_keys)
        b_t = torch.from_numpy(b_n).to(self.device)
        c_t = torch.from_numpy(c_full).to(self.device) if c_full is not None else None
        n = b_t.shape[0]

        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        rng = np.random.default_rng(self.seed)
        losses: List[float] = []
        self.net.train()
        for _ in range(self.epochs):
            perm = rng.permutation(n)
            ep_loss, cnt = 0.0, 0
            for s in range(0, n, self.batch_size):
                idx = perm[s : s + self.batch_size]
                bb = b_t[idx]
                cc = c_t[idx] if c_t is not None else None
                z = torch.randn_like(bb)
                t = torch.rand((bb.shape[0], 1), device=self.device)
                x_t = (1.0 - t) * z + t * bb
                c_emb = self.net.encode_ctx(cc)
                v_pred = self.net.forward_with_ctx(x_t, c_emb, t)
                loss = ((v_pred - (bb - z)) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                ep_loss += float(loss.item())
                cnt += 1
            losses.append(ep_loss / max(1, cnt))
        return losses

    @torch.no_grad()
    def score_with_attribution(
        self,
        b: np.ndarray,
        traj_keys: Sequence[str],
        c: Optional[np.ndarray] = None,
        *,
        t_min: float = 0.70,
        t_max: float = 0.95,
        eval_seed: int = 12345,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Fast ODE-free MAD-normalized truncated velocity residual score + per-feature attribution."""
        assert self.mad_scale is not None
        self.net.eval()
        b_n, c_full = self._apply_norm(b, c, traj_keys)
        n, q = b_n.shape
        if n == 0:
            return np.zeros((0,), dtype=np.float32), np.zeros((0, q), dtype=np.float32)

        gen = torch.Generator(device="cpu").manual_seed(eval_seed)
        b_t = torch.from_numpy(b_n).to(self.device)
        c_t = torch.from_numpy(c_full).to(self.device) if c_full is not None else None
        d_q = torch.from_numpy(self.mad_scale).to(self.device).view(1, 1, 1, q)
        t_grid = torch.linspace(t_min, t_max, self.k_t, device=self.device).view(1, 1, self.k_t, 1)

        acc_coord = torch.zeros((n, q), device=self.device, dtype=torch.float32)
        chunk = 256
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            m = e - s
            bb = b_t[s:e]
            c_emb = self.net.encode_ctx(c_t[s:e]) if c_t is not None else None

            z = torch.randn((m, self.k_z, q), generator=gen, dtype=torch.float32).to(self.device)
            bb_exp = bb.view(m, 1, 1, q).expand(m, self.k_z, self.k_t, q)
            z_exp = z.view(m, self.k_z, 1, q).expand(m, self.k_z, self.k_t, q)
            t_exp = t_grid.expand(m, self.k_z, self.k_t, 1)

            x_t = (1.0 - t_exp) * z_exp + t_exp * bb_exp
            v_target = bb_exp - z_exp

            flat_n = m * self.k_z * self.k_t
            c_flat = (
                c_emb.view(m, 1, 1, -1).expand(m, self.k_z, self.k_t, -1).reshape(flat_n, -1)
                if c_emb is not None
                else None
            )
            v_pred = self.net.forward_with_ctx(
                x_t.reshape(flat_n, q), c_flat, t_exp.reshape(flat_n, 1)
            ).reshape(m, self.k_z, self.k_t, q)

            trunc_res = torch.clamp(torch.abs(v_pred - v_target) / d_q, max=self.tau)
            acc_coord[s:e] = trunc_res.mean(dim=(1, 2))

        coord_np = acc_coord.cpu().numpy().astype(np.float32)
        return coord_np.sum(axis=1).astype(np.float32), coord_np

    def fit_conformal(self, cal_scores: np.ndarray, cal_traj_keys: Sequence[str]) -> np.ndarray:
        groups = group_indices_by_traj(cal_traj_keys)
        self.cal_traj_scores = np.array([float(cal_scores[g].max()) for g in groups], dtype=np.float64)
        return self.cal_traj_scores

    def conformal_pvalues(self, traj_max_scores: np.ndarray) -> np.ndarray:
        assert self.cal_traj_scores is not None, "Call fit_conformal() first."
        cal = self.cal_traj_scores
        n_cal = float(len(cal))
        return np.array(
            [(1.0 + float(np.sum(cal >= float(s)))) / (n_cal + 1.0) for s in traj_max_scores],
            dtype=np.float64,
        )
