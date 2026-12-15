"""Principled Flow Matching Ablation Models (Zero Dataset Tricks, Pure One-Class).

Tests two mathematically grounded Flow Matching upgrades individually and jointly:
  - Upgrade A (Near-Data Time Sampling):
      Evaluates velocity residuals in the local manifold regime t in [t_min, t_max]
      (e.g., [0.50, 0.95] or [0.70, 0.95]) instead of Uniform(0, 1), eliminating
      high-noise t -> 0 regression-to-mean variance.
  - Upgrade B1 (Factorized Block Flow + Conformal Fisher Fusion):
      Separates behavior vector into:
        * Block 1: Internal LLM dynamics + structural consistency (b[:, :dyn_end])
        * Block 2: Semantic PCA subspace (b[:, dyn_end:])
      Fits an independent conditional flow per block, calibrates each block on clean
      calibration trajectories to conformal p-values p_1, p_2, and combines them via
      parameter-free Fisher's method: S = -2 * (log p_1 + log p_2).
  - Upgrade B2 (Exact Conditional Log-Density via CNF ODE + Exact Divergence):
      Uses a C^inf smooth SiLU velocity field and integrates the probability flow ODE
      backward from t = 1 -> 0 using RK4 with exact Jacobian trace tr(dv/dx) to obtain
      exact negative log-likelihood:
        -log p_theta(b | c) = -log p_0(y_0) + int_0^1 div_y v_theta(y_t, c, t) dt.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn


class _SmoothVelocityMLP(nn.Module):
    """Velocity field MLP with configurable activation (ReLU for baseline, SiLU for exact CNF)."""

    def __init__(
        self,
        behavior_dim: int,
        context_dim: int,
        ctx_hidden: int = 48,
        vel_hidden: int = 96,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        act_cls = nn.SiLU if activation == "silu" else nn.ReLU
        self.ctx_encoder = nn.Sequential(
            nn.Linear(context_dim, ctx_hidden),
            act_cls(),
            nn.Linear(ctx_hidden, ctx_hidden),
            act_cls(),
        )
        self.vel_net = nn.Sequential(
            nn.Linear(behavior_dim + ctx_hidden + 1, vel_hidden),
            act_cls(),
            nn.Linear(vel_hidden, vel_hidden),
            act_cls(),
            nn.Linear(vel_hidden, vel_hidden),
            act_cls(),
            nn.Linear(vel_hidden, behavior_dim),
        )

    def encode_ctx(self, c: torch.Tensor) -> torch.Tensor:
        return self.ctx_encoder(c)

    def forward_with_ctx_emb(self, x_t: torch.Tensor, c_emb: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.vel_net(torch.cat([x_t, c_emb, t], dim=-1))

    def forward(self, x_t: torch.Tensor, c: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.forward_with_ctx_emb(x_t, self.ctx_encoder(c), t)


class GeneralFlowCAD:
    """Conditional Flow Matching detector supporting:
    1) Arbitrary time evaluation window [t_min, t_max] (Upgrade A),
    2) Exact CNF negative log-density via RK4 + exact Jacobian trace (Upgrade B2).
    """

    def __init__(
        self,
        behavior_dim: int,
        context_dim: int,
        ctx_hidden: int = 48,
        vel_hidden: int = 96,
        activation: str = "relu",
        tau: float = 10.0,
        k_z: int = 16,
        k_t: int = 8,
        lr: float = 1e-3,
        epochs: int = 150,
        batch_size: int = 128,
        seed: int = 42,
        device: str = "cpu",
    ) -> None:
        self.behavior_dim = int(behavior_dim)
        self.context_dim = int(context_dim)
        self.ctx_hidden = int(ctx_hidden)
        self.vel_hidden = int(vel_hidden)
        self.activation = str(activation)
        self.tau = float(tau)
        self.k_z = int(k_z)
        self.k_t = int(k_t)
        self.lr = float(lr)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.device = torch.device(device)

        torch.manual_seed(self.seed)
        self.model = _SmoothVelocityMLP(
            behavior_dim, context_dim, ctx_hidden, vel_hidden, activation=activation
        ).to(self.device)
        self.mad_scale: Optional[np.ndarray] = None
        self.b_mean: Optional[np.ndarray] = None
        self.b_std: Optional[np.ndarray] = None
        self.c_mean: Optional[np.ndarray] = None
        self.c_std: Optional[np.ndarray] = None

    def _standardize_fit(self, b: np.ndarray, c: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        self.b_mean = b.mean(axis=0, keepdims=True).astype(np.float32)
        self.b_std = np.maximum(b.std(axis=0, keepdims=True), 1e-4).astype(np.float32)
        self.c_mean = c.mean(axis=0, keepdims=True).astype(np.float32)
        self.c_std = np.maximum(c.std(axis=0, keepdims=True), 1e-4).astype(np.float32)
        b_n = (b - self.b_mean) / self.b_std
        c_n = (c - self.c_mean) / self.c_std
        med = np.median(b_n, axis=0)
        mad = np.median(np.abs(b_n - med), axis=0)
        self.mad_scale = np.maximum(mad, 1e-2).astype(np.float32)
        return b_n, c_n

    def _standardize_apply(self, b: np.ndarray, c: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        assert self.b_mean is not None and self.b_std is not None
        assert self.c_mean is not None and self.c_std is not None
        return ((b - self.b_mean) / self.b_std).astype(np.float32), ((c - self.c_mean) / self.c_std).astype(np.float32)

    def fit(self, b_clean: np.ndarray, c_clean: np.ndarray) -> List[float]:
        torch.manual_seed(self.seed)
        b_n, c_n = self._standardize_fit(b_clean, c_clean)
        b_t = torch.from_numpy(b_n).to(self.device)
        c_t = torch.from_numpy(c_n).to(self.device)
        n = b_t.shape[0]

        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        losses: List[float] = []
        self.model.train()
        rng = np.random.default_rng(self.seed)
        for _ in range(self.epochs):
            perm = rng.permutation(n)
            ep_loss, cnt = 0.0, 0
            for start in range(0, n, self.batch_size):
                idx = perm[start : start + self.batch_size]
                bb, cc = b_t[idx], c_t[idx]
                z = torch.randn_like(bb)
                t = torch.rand((bb.shape[0], 1), device=self.device)
                x_t = (1.0 - t) * z + t * bb
                v_pred = self.model(x_t, cc, t)
                loss = ((v_pred - (bb - z)) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                ep_loss += float(loss.item())
                cnt += 1
            losses.append(ep_loss / max(1, cnt))
        return losses

    @torch.no_grad()
    def score_residual(
        self,
        b: np.ndarray,
        c: np.ndarray,
        *,
        t_min: float = 0.0,
        t_max: float = 1.0,
        eval_seed: int = 12345,
    ) -> np.ndarray:
        """Velocity residual score over t ~ Uniform(t_min, t_max)."""
        assert self.mad_scale is not None
        self.model.eval()
        b_n, c_n = self._standardize_apply(b, c)
        n, q = b_n.shape
        if n == 0:
            return np.zeros((0,), dtype=np.float32)

        gen = torch.Generator(device=self.device)
        gen.manual_seed(eval_seed)
        b_t = torch.from_numpy(b_n).to(self.device)
        c_t = torch.from_numpy(c_n).to(self.device)
        d_q = torch.from_numpy(self.mad_scale).to(self.device).view(1, 1, 1, q)

        scores = torch.zeros((n,), device=self.device, dtype=torch.float32)
        chunk = 256
        span_t = float(t_max) - float(t_min)
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            m = e - s
            bb, cc = b_t[s:e], c_t[s:e]
            z = torch.randn((m, self.k_z, q), generator=gen, device=self.device)
            t = float(t_min) + span_t * torch.rand((m, self.k_z, self.k_t, 1), generator=gen, device=self.device)

            bb_exp = bb.view(m, 1, 1, q).expand(m, self.k_z, self.k_t, q)
            z_exp = z.view(m, self.k_z, 1, q).expand(m, self.k_z, self.k_t, q)
            c_emb = self.model.encode_ctx(cc)
            c_exp = c_emb.view(m, 1, 1, -1).expand(m, self.k_z, self.k_t, c_emb.shape[-1])

            x_t = (1.0 - t) * z_exp + t * bb_exp
            v_target = bb_exp - z_exp

            flat_n = m * self.k_z * self.k_t
            v_pred = self.model.forward_with_ctx_emb(
                x_t.reshape(flat_n, q),
                c_exp.reshape(flat_n, c_emb.shape[-1]),
                t.reshape(flat_n, 1),
            ).reshape(m, self.k_z, self.k_t, q)

            trunc_res = torch.clamp(torch.abs(v_pred - v_target) / d_q, max=self.tau)
            scores[s:e] = trunc_res.mean(dim=(1, 2)).sum(dim=-1)

        return scores.cpu().numpy().astype(np.float32)

    def _vel_and_exact_div(
        self, y: torch.Tensor, c_emb: torch.Tensor, t_val: float
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute velocity v_theta(y, c, t) and exact divergence sum_i dv_i/dy_i."""
        m, q = y.shape
        y_req = y.detach().requires_grad_(True)
        t_tensor = torch.full((m, 1), float(t_val), device=y.device, dtype=y.dtype)
        v = self.model.forward_with_ctx_emb(y_req, c_emb, t_tensor)
        div = torch.zeros((m,), device=y.device, dtype=y.dtype)
        for j in range(q):
            grad_j = torch.autograd.grad(
                v[:, j].sum(),
                y_req,
                retain_graph=(j < q - 1),
                create_graph=False,
            )[0]
            div = div + grad_j[:, j]
        return v.detach(), div.detach()

    def score_exact_nll(
        self,
        b: np.ndarray,
        c: np.ndarray,
        *,
        n_steps: int = 8,
        chunk: int = 512,
    ) -> np.ndarray:
        """Exact conditional negative log-density -log p_theta(b | c) via RK4 backward ODE.

        Integrates backward from t = 1 -> 0 with step h = -1 / n_steps:
          dy/dt = v_theta(y, c, t)
          d(logp_change)/dt = -div_y v_theta(y, c, t)
        At t = 0:
          log p(b | c) = log N(y_0; 0, I) - int_0^1 div_y v_theta(y_t, c, t) dt
        Returns -log p(b | c) (higher = more anomalous).
        """
        self.model.eval()
        b_n, c_n = self._standardize_apply(b, c)
        n, q = b_n.shape
        if n == 0:
            return np.zeros((0,), dtype=np.float32)

        b_t = torch.from_numpy(b_n).to(self.device)
        c_t = torch.from_numpy(c_n).to(self.device)
        out_nll = np.zeros((n,), dtype=np.float32)
        h = -1.0 / float(n_steps)
        const_gauss = 0.5 * q * math.log(2.0 * math.pi)

        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            y = b_t[s:e].clone()
            with torch.no_grad():
                c_emb = self.model.encode_ctx(c_t[s:e]).detach()
            int_div = torch.zeros((e - s,), device=self.device, dtype=torch.float32)

            t_cur = 1.0
            for _ in range(n_steps):
                k1_v, k1_d = self._vel_and_exact_div(y, c_emb, t_cur)
                k2_v, k2_d = self._vel_and_exact_div(y + 0.5 * h * k1_v, c_emb, t_cur + 0.5 * h)
                k3_v, k3_d = self._vel_and_exact_div(y + 0.5 * h * k2_v, c_emb, t_cur + 0.5 * h)
                k4_v, k4_d = self._vel_and_exact_div(y + h * k3_v, c_emb, t_cur + h)

                y = y + (h / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
                # Integral over [0, 1] has positive dt = -h
                int_div = int_div + ((-h) / 6.0) * (k1_d + 2.0 * k2_d + 2.0 * k3_d + k4_d)
                t_cur += h

            neg_log_p0 = 0.5 * (y * y).sum(dim=-1) + const_gauss
            nll = neg_log_p0 + int_div
            out_nll[s:e] = nll.detach().cpu().numpy().astype(np.float32)

        return out_nll


class DualTemporalGeneralFlow:
    """Dual-Temporal wrapper around GeneralFlowCAD supporting residual [t_min, t_max] and exact CNF NLL."""

    def __init__(self, behavior_dim: int, context_dim: int, **kwargs) -> None:
        self.flow = GeneralFlowCAD(behavior_dim=behavior_dim, context_dim=context_dim, **kwargs)

    def fit(self, b_clean: np.ndarray, c_origin_clean: np.ndarray, c_current_clean: np.ndarray) -> List[float]:
        b_all = np.concatenate([b_clean, b_clean], axis=0)
        c_all = np.concatenate([c_origin_clean, c_current_clean], axis=0)
        return self.flow.fit(b_all, c_all)

    def score_residual(
        self,
        b: np.ndarray,
        c_origin: np.ndarray,
        c_current: np.ndarray,
        *,
        w_origin: float = 0.20,
        w_current: float = 0.80,
        t_min: float = 0.0,
        t_max: float = 1.0,
    ) -> np.ndarray:
        s_o = self.flow.score_residual(b, c_origin, t_min=t_min, t_max=t_max, eval_seed=101)
        s_c = self.flow.score_residual(b, c_current, t_min=t_min, t_max=t_max, eval_seed=202)
        return (w_origin * s_o + w_current * s_c).astype(np.float32)

    def score_exact_nll(
        self,
        b: np.ndarray,
        c_origin: np.ndarray,
        c_current: np.ndarray,
        *,
        w_origin: float = 0.20,
        w_current: float = 0.80,
        n_steps: int = 8,
    ) -> np.ndarray:
        s_o = self.flow.score_exact_nll(b, c_origin, n_steps=n_steps)
        s_c = self.flow.score_exact_nll(b, c_current, n_steps=n_steps)
        return (w_origin * s_o + w_current * s_c).astype(np.float32)


def conformal_pvalues(scores: np.ndarray, clean_cal_scores: np.ndarray) -> np.ndarray:
    """Exact split-conformal p-values: (1 + #{cal >= s}) / (n_cal + 1)."""
    ref = np.sort(clean_cal_scores.astype(np.float32))
    n_cal = len(ref)
    idx = np.searchsorted(ref, scores.astype(np.float32), side="left")
    return ((1.0 + (n_cal - idx)) / (n_cal + 1.0)).astype(np.float32)


def fisher_conformal_fusion(
    test_score_list: Sequence[np.ndarray],
    cal_score_list: Sequence[np.ndarray],
) -> np.ndarray:
    """Parameter-free Fisher's combined probability statistic across calibrated blocks.

    S_i = -2 * sum_m log(p_{i, m}), higher = more anomalous. Zero tuned weights.
    """
    assert len(test_score_list) == len(cal_score_list) and len(test_score_list) > 0
    total = np.zeros_like(test_score_list[0], dtype=np.float64)
    for ts, cs in zip(test_score_list, cal_score_list):
        p = np.clip(conformal_pvalues(ts, cs), 1e-8, 1.0)
        total += -2.0 * np.log(p)
    return total.astype(np.float32)
