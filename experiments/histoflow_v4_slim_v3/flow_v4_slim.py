"""HistoFlow v4-Slim v3: Manifold-Projection & Residual-Standardized Single-Model Detector.

Keeps the exact single ~30K-param ODE-free `_SmoothVelNet` + pure white-box `D4_28d`/`D1_12d`
architecture from v2 (`32a9454`), and adds four mathematically principled, zero-extra-param upgrades:

  1. Exact Clean-Manifold Projection Residual (`score_space="x1_proj"`):
     Since `x_t = (1-t)z + t*b` and `v_target = b - z`, the exact clean-manifold projection is
     `b_hat_t = x_t + (1-t)*v_pred`, so `b_hat_t - b = (1-t)*(v_pred - v_target)`.
     Multiplying by `(1-t)` removes the `1/(1-t)` variance explosion near `t=0.95`.
  2. Per-Coordinate Residual Standardization + One-Sided Excess Aggregation (`coord_agg="l2_excess"` / `"topk_excess"`):
     Instead of summing all 28 raw coordinate residuals equally (where noisy, unpredictable
     dimensions drown out sharp predictable ones), standardizes each coordinate's residual
     against its own clean residual distribution `(r_med_q, r_mad_q)` via `ReLU((r_q - r_med_q) / r_mad_q)`
     and aggregates with L2 or Top-K energy.
  3. Near-Data Time-Concentrated Training (`t_train_beta=(2.5, 1.0)`):
     Concentrates ~30K MLP capacity in the high-SNR scoring regime `t in [0.60, 0.98]` instead
     of wasting 70% of gradient updates on near-noise `t < 0.70`.
  4. Antithetic Variates (`z`, `-z`) + Soft-Margin Trajectory Aggregation (`soft_margin`, beta=0.5):
     Cuts Monte Carlo scoring variance with zero extra compute, and smoothly balances `raw_max`
     (strong short-trajectory TrAUC) with `peak_margin` (low OOD CleanFPR).
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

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


def compute_relative_event_scores(
    raw_scores: np.ndarray,
    traj_keys: Sequence[str],
    mode: str = "raw_max",
) -> np.ndarray:
    """Transform event scores with optional leave-one-out trajectory baseline subtraction.

    Modes:
      - "raw_max"     : `s_i` (beta = 0.0)
      - "soft_margin" : `s_i - 0.5 * median_{j != i}(s_j)` (balances short-traj TrAUC & OOD FPR)
      - "peak_margin" : `s_i - 1.0 * median_{j != i}(s_j)` (strongest OOD baseline cancellation)
    """
    s = np.asarray(raw_scores, dtype=np.float64)
    if mode == "raw_max":
        return s.astype(np.float32)
    beta = 0.5 if mode == "soft_margin" else (1.0 if mode == "peak_margin" else None)
    if beta is None:
        raise ValueError(f"Unknown traj_agg mode: {mode}")

    out = np.zeros_like(s, dtype=np.float64)
    for g in group_indices_by_traj(traj_keys):
        m = len(g)
        vals = s[g]
        if m <= 1:
            out[g] = vals
            continue
        for local_i, global_i in enumerate(g):
            peers = np.delete(vals, local_i)
            out[global_i] = float(vals[local_i]) - beta * float(np.median(peers))
    return out.astype(np.float32)


def aggregate_traj_scores(
    raw_scores: np.ndarray,
    traj_keys: Sequence[str],
    mode: str = "raw_max",
) -> Tuple[np.ndarray, np.ndarray]:
    rel = compute_relative_event_scores(raw_scores, traj_keys, mode=mode)
    groups = group_indices_by_traj(traj_keys)
    traj_s = np.array([float(rel[g].max()) for g in groups], dtype=np.float64)
    return rel, traj_s


def _fit_robust_scaler(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    med = np.median(x, axis=0, keepdims=True).astype(np.float32)
    mad = (1.4826 * np.median(np.abs(x - med), axis=0, keepdims=True)).astype(np.float32)
    std = x.std(axis=0, keepdims=True).astype(np.float32)
    scale = np.where(mad > 1e-2, mad, np.maximum(std, 1e-2)).astype(np.float32)
    return med, scale


def _soft_clip(x: np.ndarray, limit: float) -> np.ndarray:
    if limit <= 0.0:
        return x.astype(np.float32)
    return (limit * np.tanh(x / limit)).astype(np.float32)


class _SmoothVelNet(nn.Module):
    """Single-model HistoFlow SiLU conditional velocity MLP (~30K params)."""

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


class HistoFlowV4SlimV3:
    """Single-model HistoFlow v4-Slim v3 with Manifold-Projection & Residual Standardization."""

    def __init__(
        self,
        b_dim: int,
        c_dim: int = 0,
        *,
        t_train_alpha: float = 1.0,
        score_space: str = "x1_proj",
        antithetic: bool = True,
        clip_limit: float = 8.0,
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
        assert score_space in ("x1_proj", "vel"), f"Invalid score_space: {score_space}"
        self.b_dim = int(b_dim)
        self.raw_c_dim = int(c_dim)
        self.t_train_alpha = float(t_train_alpha)  # 1.0 = Uniform(0,1); 2.5 = Beta(2.5, 1.0) near-data
        self.score_space = str(score_space)
        self.antithetic = bool(antithetic)
        self.clip_limit = float(clip_limit)
        self.tau = float(tau)
        self.k_z = int(k_z)
        self.k_t = int(k_t)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.seed = int(seed)
        self.device = torch.device(device)

        torch.manual_seed(self.seed)
        self.net = _SmoothVelNet(self.b_dim, self.raw_c_dim, ctx_h=ctx_h, vel_h=vel_h).to(self.device)

        self.b_loc: Optional[np.ndarray] = None
        self.b_scale: Optional[np.ndarray] = None
        self.c_loc: Optional[np.ndarray] = None
        self.c_scale: Optional[np.ndarray] = None
        self.mad_scale: Optional[np.ndarray] = None
        # Clean per-coordinate residual stats (fitted on clean training set after fit())
        self.res_med: Optional[np.ndarray] = None
        self.res_mad: Optional[np.ndarray] = None
        self.cal_traj_scores: Dict[str, np.ndarray] = {}

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.net.parameters() if p.requires_grad)

    def _fit_scalers(self, b: np.ndarray, c: Optional[np.ndarray]) -> None:
        self.b_loc, self.b_scale = _fit_robust_scaler(b)
        if c is not None and self.raw_c_dim > 0:
            self.c_loc, self.c_scale = _fit_robust_scaler(c)

    def _transform(self, b: np.ndarray, c: Optional[np.ndarray]) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        assert self.b_loc is not None and self.b_scale is not None
        b_n = _soft_clip((b - self.b_loc) / self.b_scale, self.clip_limit)
        c_n = None
        if c is not None and self.raw_c_dim > 0:
            assert self.c_loc is not None and self.c_scale is not None
            c_n = _soft_clip((c - self.c_loc) / self.c_scale, self.clip_limit)
        return b_n, c_n

    def fit(
        self,
        b_clean: np.ndarray,
        c_clean: Optional[np.ndarray] = None,
        *,
        t_min: float = 0.70,
        t_max: float = 0.95,
    ) -> List[float]:
        torch.manual_seed(self.seed)
        self._fit_scalers(b_clean, c_clean)
        b_n, c_n = self._transform(b_clean, c_clean)

        med = np.median(b_n, axis=0)
        self.mad_scale = np.maximum(np.median(np.abs(b_n - med), axis=0), 1e-2).astype(np.float32)

        b_t = torch.from_numpy(b_n).to(self.device)
        c_t = torch.from_numpy(c_n).to(self.device) if c_n is not None else None
        n = b_t.shape[0]

        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, self.epochs), eta_min=1e-5)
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
                if self.t_train_alpha > 1.0:
                    # Beta(alpha, 1.0) via inverse CDF u^(1/alpha): concentrates capacity near data!
                    u = torch.rand((bb.shape[0], 1), device=self.device).clamp(1e-4, 1.0 - 1e-4)
                    t = u.pow(1.0 / self.t_train_alpha)
                else:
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
            sched.step()
            losses.append(ep_loss / max(1, cnt))

        # Fit clean per-coordinate residual standardization stats (zero leakage: clean train only)
        coord_clean = self.raw_coord_residuals(b_clean, c=c_clean, t_min=t_min, t_max=t_max)
        self.res_med = np.median(coord_clean, axis=0).astype(np.float32)
        rmad = 1.4826 * np.median(np.abs(coord_clean - self.res_med), axis=0)
        rstd = coord_clean.std(axis=0)
        self.res_mad = np.where(rmad > 1e-3, rmad, np.maximum(rstd, 1e-3)).astype(np.float32)
        return losses

    @torch.no_grad()
    def raw_coord_residuals(
        self,
        b: np.ndarray,
        c: Optional[np.ndarray] = None,
        *,
        t_min: float = 0.70,
        t_max: float = 0.95,
        eval_seed: int = 12345,
    ) -> np.ndarray:
        """Compute per-coordinate ODE-free residuals [N, q] with optional antithetic variates."""
        assert self.mad_scale is not None
        self.net.eval()
        b_n, c_n = self._transform(b, c)
        n, q = b_n.shape
        if n == 0:
            return np.zeros((0, q), dtype=np.float32)

        gen = torch.Generator(device="cpu").manual_seed(eval_seed)
        b_t = torch.from_numpy(b_n).to(self.device)
        c_t = torch.from_numpy(c_n).to(self.device) if c_n is not None else None
        d_q = torch.from_numpy(self.mad_scale).to(self.device).view(1, 1, 1, q)
        t_grid = torch.linspace(t_min, t_max, self.k_t, device=self.device).view(1, 1, self.k_t, 1)

        acc_coord = torch.zeros((n, q), device=self.device, dtype=torch.float32)
        chunk = 256
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            m = e - s
            bb = b_t[s:e]
            c_emb = self.net.encode_ctx(c_t[s:e]) if c_t is not None else None

            if self.antithetic and self.k_z >= 2:
                half = self.k_z // 2
                z_half = torch.randn((m, half, q), generator=gen, dtype=torch.float32)
                z = torch.cat([z_half, -z_half], dim=1).to(self.device)
                eff_kz = 2 * half
            else:
                z = torch.randn((m, self.k_z, q), generator=gen, dtype=torch.float32).to(self.device)
                eff_kz = self.k_z

            bb_exp = bb.view(m, 1, 1, q).expand(m, eff_kz, self.k_t, q)
            z_exp = z.view(m, eff_kz, 1, q).expand(m, eff_kz, self.k_t, q)
            t_exp = t_grid.expand(m, eff_kz, self.k_t, 1)

            x_t = (1.0 - t_exp) * z_exp + t_exp * bb_exp
            v_target = bb_exp - z_exp

            flat_n = m * eff_kz * self.k_t
            c_flat = (
                c_emb.view(m, 1, 1, -1).expand(m, eff_kz, self.k_t, -1).reshape(flat_n, -1)
                if c_emb is not None
                else None
            )
            v_pred = self.net.forward_with_ctx(
                x_t.reshape(flat_n, q), c_flat, t_exp.reshape(flat_n, 1)
            ).reshape(m, eff_kz, self.k_t, q)

            raw_diff = torch.abs(v_pred - v_target)
            if self.score_space == "x1_proj":
                # Exact clean-manifold projection error: |b_hat_t - b| = (1 - t) * |v_pred - v_target|
                raw_diff = (1.0 - t_exp) * raw_diff
            trunc_res = torch.clamp(raw_diff / d_q, max=self.tau)
            acc_coord[s:e] = trunc_res.mean(dim=(1, 2))

        return acc_coord.cpu().numpy().astype(np.float32)

    def aggregate_coord_scores(
        self, coord_res: np.ndarray, coord_agg: str = "l2_excess", topk_frac: float = 0.25
    ) -> np.ndarray:
        """Aggregate [N, q] coordinate residuals into scalar event anomaly scores [N].

        Modes:
          - "raw_sum"     : v2 behavior (`sum_q r_q`)
          - "sum_excess"  : `sum_q ReLU((r_q - res_med_q) / res_mad_q)`
          - "l2_excess"   : `sqrt(mean_q ReLU((r_q - res_med_q) / res_mad_q)^2)`
          - "topk_excess" : mean of top-K largest positive standardized coordinate excesses
        """
        if coord_agg == "raw_sum":
            return coord_res.sum(axis=1).astype(np.float32)
        assert self.res_med is not None and self.res_mad is not None
        excess = np.maximum((coord_res - self.res_med[None, :]) / self.res_mad[None, :], 0.0)
        excess = np.minimum(excess, self.tau)
        if coord_agg == "sum_excess":
            return excess.sum(axis=1).astype(np.float32)
        if coord_agg == "l2_excess":
            return np.sqrt(np.mean(excess ** 2, axis=1) + 1e-8).astype(np.float32)
        if coord_agg == "topk_excess":
            k = max(2, int(round(coord_res.shape[1] * topk_frac)))
            part = np.sort(excess, axis=1)[:, -k:]
            return part.mean(axis=1).astype(np.float32)
        raise ValueError(f"Unknown coord_agg: {coord_agg}")

    def fit_conformal(
        self,
        cal_event_scores: np.ndarray,
        cal_traj_keys: Sequence[str],
        modes: Sequence[str] = ("raw_max", "soft_margin", "peak_margin"),
    ) -> Dict[str, np.ndarray]:
        self.cal_traj_scores = {}
        for m in modes:
            _, traj_s = aggregate_traj_scores(cal_event_scores, cal_traj_keys, mode=m)
            self.cal_traj_scores[m] = traj_s
        return self.cal_traj_scores

    def conformal_pvalues(self, traj_scores: np.ndarray, mode: str = "soft_margin") -> np.ndarray:
        assert mode in self.cal_traj_scores, f"Mode '{mode}' not calibrated."
        cal = self.cal_traj_scores[mode]
        n_cal = float(len(cal))
        return np.array(
            [(1.0 + float(np.sum(cal >= float(s)))) / (n_cal + 1.0) for s in traj_scores],
            dtype=np.float64,
        )
