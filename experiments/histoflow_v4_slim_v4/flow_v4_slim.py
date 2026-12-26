"""HistoFlow v4-Slim v4: Signed Expected Manifold-Pull & Whitened Residual Flow.

Builds directly on v3 (`038cdf6`, single ~30K-param ODE-free pure white-box Flow) with three
zero-bloat mathematical upgrades:

  1. Signed Expected Manifold Pull (`signed_pull`):
     Instead of taking `abs()` BEFORE averaging over `(z, t)` (which accumulates zero-mean MC
     noise on clean events), averages the SIGNED clean-manifold displacement first:
       `e_bar_i = E_{z, t}[ (1 - t) * (v_theta(x_t, c_i, t) - (b_i - z)) ]  in R^q`
     With antithetic `(z, -z)`, zero-mean noise on clean events cancels while the coherent
     restoring pull on polluted events stays at full strength.
  2. Shrinkage-Whitened Mahalanobis on Signed Pull (`pull_maha`):
     Because the conditional Flow strips away the nonlinear `p(b | c)` manifold, the clean
     signed pull `e_bar_clean` is unimodal and zero-centered in `R^q`. Applying shrinkage
     Mahalanobis (`Sigma_reg = (1-lam)*Cov + lam*diag(Cov)`) accounts for cross-feature
     correlations across the 28 white-box dimensions with zero extra neural parameters.
  3. EMA Weights (`ema_decay=0.995`) + Near-Data Time Concentration (`Beta(alpha, 1.0)`):
     Stabilizes velocity predictions on small clean training sets (240–892 trajs).
"""
from __future__ import annotations

import copy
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
    mode: str = "soft_margin",
) -> np.ndarray:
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
    mode: str = "soft_margin",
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


class HistoFlowV4SlimV4:
    """Single-model HistoFlow v4-Slim v4 with Signed Expected Manifold Pull & Whitened Scoring."""

    def __init__(
        self,
        b_dim: int,
        c_dim: int = 0,
        *,
        t_train_alpha: float = 2.5,
        ema_decay: float = 0.995,
        shrinkage: float = 0.15,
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
        common_noise: bool = False,
    ) -> None:
        self.b_dim = int(b_dim)
        self.raw_c_dim = int(c_dim)
        self.t_train_alpha = float(t_train_alpha)
        self.ema_decay = float(ema_decay)
        self.shrinkage = float(shrinkage)
        self.clip_limit = float(clip_limit)
        self.tau = float(tau)
        self.k_z = int(k_z)
        self.k_t = int(k_t)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.seed = int(seed)
        self.device = torch.device(device)
        self.common_noise = common_noise

        torch.manual_seed(self.seed)
        self.net = _SmoothVelNet(self.b_dim, self.raw_c_dim, ctx_h=ctx_h, vel_h=vel_h).to(self.device)
        self.eval_net: Optional[_SmoothVelNet] = None

        self.b_loc: Optional[np.ndarray] = None
        self.b_scale: Optional[np.ndarray] = None
        self.c_loc: Optional[np.ndarray] = None
        self.c_scale: Optional[np.ndarray] = None
        self.mad_scale: Optional[np.ndarray] = None

        # Clean residual stats for unsigned excess (v3)
        self.res_med: Optional[np.ndarray] = None
        self.res_mad: Optional[np.ndarray] = None
        # Clean signed-pull stats for diagonal & whitened Mahalanobis (v4)
        self.pull_mean: Optional[np.ndarray] = None
        self.pull_mad: Optional[np.ndarray] = None
        self.pull_prec: Optional[np.ndarray] = None
        # Hybrid standardization stats (clean mean/std of pull_maha and l2_excess)
        self.hybrid_stats: Optional[Tuple[float, float, float, float]] = None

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

        ema_net = copy.deepcopy(self.net).to(self.device) if self.ema_decay > 0.0 else None
        rng = np.random.default_rng(self.seed)
        losses: List[float] = []
        step = 0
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

                step += 1
                if ema_net is not None:
                    d_ema = min(self.ema_decay, (1.0 + step) / (10.0 + step))
                    with torch.no_grad():
                        for pe, p in zip(ema_net.parameters(), self.net.parameters()):
                            pe.mul_(d_ema).add_(p, alpha=1.0 - d_ema)
                ep_loss += float(loss.item())
                cnt += 1
            sched.step()
            losses.append(ep_loss / max(1, cnt))

        self.eval_net = ema_net if ema_net is not None else self.net

        # Fit clean residual & signed-pull statistics (zero leakage: clean training set only)
        abs_clean, pull_clean = self.extract_residuals(b_clean, c=c_clean, t_min=t_min, t_max=t_max)

        # 1) Unsigned residual stats (v3)
        self.res_med = np.median(abs_clean, axis=0).astype(np.float32)
        rmad = 1.4826 * np.median(np.abs(abs_clean - self.res_med), axis=0)
        rstd = abs_clean.std(axis=0)
        self.res_mad = np.where(rmad > 1e-3, rmad, np.maximum(rstd, 1e-3)).astype(np.float32)

        # 2) Signed pull diagonal & shrinkage-whitened precision (v4)
        self.pull_mean = np.median(pull_clean, axis=0).astype(np.float64)
        pmad = 1.4826 * np.median(np.abs(pull_clean - self.pull_mean), axis=0)
        pstd = pull_clean.std(axis=0)
        self.pull_mad = np.where(pmad > 1e-3, pmad, np.maximum(pstd, 1e-3)).astype(np.float64)

        # Robustly clipped standardized pull for stable covariance estimation
        z_pull = np.clip((pull_clean.astype(np.float64) - self.pull_mean) / self.pull_mad, -self.tau, self.tau)
        cov = np.cov(z_pull, rowvar=False)
        if cov.ndim == 0:
            cov = np.array([[float(cov)]], dtype=np.float64)
        diag_cov = np.diag(np.maximum(np.diag(cov), 1e-3))
        cov_reg = (1.0 - self.shrinkage) * cov + self.shrinkage * diag_cov + 1e-3 * np.eye(cov.shape[0])
        self.pull_prec = np.linalg.inv(cov_reg).astype(np.float64)

        # 3) Clean scale stats for hybrid score
        s_maha = self.score_from_residuals(abs_clean, pull_clean, score_mode="pull_maha")
        s_l2 = self.score_from_residuals(abs_clean, pull_clean, score_mode="l2_excess")
        self.hybrid_stats = (
            float(np.median(s_maha)),
            max(float(1.4826 * np.median(np.abs(s_maha - np.median(s_maha)))), 1e-3),
            float(np.median(s_l2)),
            max(float(1.4826 * np.median(np.abs(s_l2 - np.median(s_l2)))), 1e-3),
        )
        return losses

    @torch.no_grad()
    def extract_residuals(
        self,
        b: np.ndarray,
        c: Optional[np.ndarray] = None,
        *,
        t_min: float = 0.70,
        t_max: float = 0.95,
        eval_seed: int = 12345,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Single-pass extraction of BOTH unsigned x1_proj residual [N, q] and signed expected pull [N, q]."""
        assert self.mad_scale is not None
        model = self.eval_net if self.eval_net is not None else self.net
        model.eval()
        b_n, c_n = self._transform(b, c)
        n, q = b_n.shape
        if n == 0:
            z0 = np.zeros((0, q), dtype=np.float32)
            return z0, z0

        gen = torch.Generator(device="cpu").manual_seed(eval_seed)
        b_t = torch.from_numpy(b_n).to(self.device)
        c_t = torch.from_numpy(c_n).to(self.device) if c_n is not None else None
        d_q = torch.from_numpy(self.mad_scale).to(self.device).view(1, 1, 1, q)
        t_grid = torch.linspace(t_min, t_max, self.k_t, device=self.device).view(1, 1, self.k_t, 1)

        acc_abs = torch.zeros((n, q), device=self.device, dtype=torch.float32)
        acc_signed = torch.zeros((n, q), device=self.device, dtype=torch.float32)
        chunk = 256
        half = max(1, self.k_z // 2)
        eff_kz = 2 * half
        # Opt-in for matched event rankings. Identical events must score identically
        # regardless of their position, cache order or the number of other examples.
        shared = (torch.randn((1, half, q), generator=gen, dtype=torch.float32)
                  if self.common_noise else None)

        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            m = e - s
            bb = b_t[s:e]
            c_emb = model.encode_ctx(c_t[s:e]) if c_t is not None else None

            z_half = (shared.expand(m, -1, -1) if shared is not None else
                      torch.randn((m, half, q), generator=gen, dtype=torch.float32))
            z = torch.cat([z_half, -z_half], dim=1).to(self.device)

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
            v_pred = model.forward_with_ctx(
                x_t.reshape(flat_n, q), c_flat, t_exp.reshape(flat_n, 1)
            ).reshape(m, eff_kz, self.k_t, q)

            # Exact signed clean-manifold displacement: b_hat_t - b = (1 - t) * (v_pred - v_target)
            signed_disp = (1.0 - t_exp) * (v_pred - v_target) / d_q
            acc_abs[s:e] = torch.clamp(torch.abs(signed_disp), max=self.tau).mean(dim=(1, 2))
            acc_signed[s:e] = torch.clamp(signed_disp, min=-self.tau, max=self.tau).mean(dim=(1, 2))

        return acc_abs.cpu().numpy().astype(np.float32), acc_signed.cpu().numpy().astype(np.float32)

    def score_from_residuals(
        self, abs_res: np.ndarray, pull_res: np.ndarray, score_mode: str = "pull_maha"
    ) -> np.ndarray:
        """Compute scalar event anomaly score [N] from extracted residuals.

        Modes:
          - "l2_excess"      : v3 winner (diagonal unsigned ReLU excess L2)
          - "pull_l2"        : diagonal L2 norm of signed expected manifold pull
          - "pull_maha"      : shrinkage-whitened Mahalanobis norm of signed expected manifold pull
          - "hybrid_maha_l2" : 50/50 robust-normalized blend of `pull_maha` + `l2_excess`
        """
        if score_mode == "l2_excess":
            assert self.res_med is not None and self.res_mad is not None
            ex = np.clip((abs_res - self.res_med[None, :]) / self.res_mad[None, :], 0.0, self.tau)
            return np.sqrt(np.mean(ex ** 2, axis=1) + 1e-8).astype(np.float32)

        assert self.pull_mean is not None and self.pull_mad is not None and self.pull_prec is not None
        z_pull = np.clip((pull_res.astype(np.float64) - self.pull_mean[None, :]) / self.pull_mad[None, :], -self.tau, self.tau)

        if score_mode == "pull_l2":
            return np.sqrt(np.mean(z_pull ** 2, axis=1) + 1e-8).astype(np.float32)

        if score_mode == "pull_maha":
            # Quadratic form: sqrt(z^T Sigma^{-1} z / q)
            quad = np.einsum("ni,ij,nj->n", z_pull, self.pull_prec, z_pull)
            return np.sqrt(np.maximum(quad, 0.0) / max(1, z_pull.shape[1]) + 1e-8).astype(np.float32)

        if score_mode == "hybrid_maha_l2":
            assert self.hybrid_stats is not None
            m_med, m_mad, l_med, l_mad = self.hybrid_stats
            sm = self.score_from_residuals(abs_res, pull_res, "pull_maha")
            sl = self.score_from_residuals(abs_res, pull_res, "l2_excess")
            return (0.5 * (sm - m_med) / m_mad + 0.5 * (sl - l_med) / l_mad).astype(np.float32)

        raise ValueError(f"Unknown score_mode: {score_mode}")

    def fit_conformal(
        self,
        cal_event_scores: np.ndarray,
        cal_traj_keys: Sequence[str],
        modes: Sequence[str] = ("raw_max", "soft_margin"),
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
