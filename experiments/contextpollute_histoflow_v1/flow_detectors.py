"""HistoFlow v1 — Flow-CAD, Conditional TCCM, Conditional-Mean MLP & Mahalanobis Detectors.

Implements:
1. FlowCADDetector: Exact conditional linear-path Flow Matching (arXiv:2611.16184) with
   MAD robust per-dimension scaling, tau-truncation (anti-dictator effect), L1 aggregation,
   nested Monte Carlo scoring (K_z paths x K_t times), and native additive field attribution.
2. DualTemporalFlowCAD: Scores each event under both Origin Context and Current Context to
   distinguish origin-corrupted vs. stale/obsolete historical records.
3. ConditionalTCCMDetector: One-step contraction field baseline (inspired by NeurIPS 2025 TCCM).
4. ConditionalMeanMLPDetector & ConditionalMahalanobisDetector: Tight controlled baselines
   using the exact same (c, b) inputs to prove Flow Matching's distributional advantage.
5. ConformalScoreCalibrator: Calibrates anomaly + deterministic schema/state scores on
   clean validation data to guarantee target False Positive Rate (FPR).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


class _VelocityMLP(nn.Module):
    """Flow-CAD style context-conditioned MLP: g_phi(c) + h_psi([x_t, c_emb, t])."""

    def __init__(
        self,
        behavior_dim: int,
        context_dim: int,
        ctx_hidden: int = 32,
        vel_hidden: int = 64,
    ) -> None:
        super().__init__()
        self.ctx_encoder = nn.Sequential(
            nn.Linear(context_dim, ctx_hidden),
            nn.ReLU(),
            nn.Linear(ctx_hidden, ctx_hidden),
            nn.ReLU(),
        )
        self.vel_net = nn.Sequential(
            nn.Linear(behavior_dim + ctx_hidden + 1, vel_hidden),
            nn.ReLU(),
            nn.Linear(vel_hidden, vel_hidden),
            nn.ReLU(),
            nn.Linear(vel_hidden, vel_hidden),
            nn.ReLU(),
            nn.Linear(vel_hidden, behavior_dim),
        )

    def forward(self, x_t: torch.Tensor, c: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        c_emb = self.ctx_encoder(c)
        inp = torch.cat([x_t, c_emb, t], dim=-1)
        return self.vel_net(inp)


class FlowCADDetector:
    """Conditional Flow Matching detector following Flow-CAD (arXiv:2611.16184)."""

    def __init__(
        self,
        behavior_dim: int,
        context_dim: int,
        ctx_hidden: int = 32,
        vel_hidden: int = 64,
        tau: float = 10.0,
        k_z: int = 16,
        k_t: int = 8,
        lr: float = 1e-3,
        epochs: int = 120,
        batch_size: int = 128,
        seed: int = 42,
        device: str = "cpu",
    ) -> None:
        self.behavior_dim = behavior_dim
        self.context_dim = context_dim
        self.tau = float(tau)
        self.k_z = int(k_z)
        self.k_t = int(k_t)
        self.lr = float(lr)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.device = torch.device(device)

        torch.manual_seed(self.seed)
        self.model = _VelocityMLP(behavior_dim, context_dim, ctx_hidden, vel_hidden).to(self.device)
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
        # Compute per-dimension MAD scale on standardized behavior (Flow-CAD Section III-C)
        med = np.median(b_n, axis=0)
        mad = np.median(np.abs(b_n - med), axis=0)
        # Floor at 1e-3 (or 1e-6) to prevent constant binary columns from exploding
        self.mad_scale = np.maximum(mad, 1e-2).astype(np.float32)
        return b_n, c_n

    def _standardize_apply(self, b: np.ndarray, c: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        assert self.b_mean is not None and self.b_std is not None
        assert self.c_mean is not None and self.c_std is not None
        return ((b - self.b_mean) / self.b_std).astype(np.float32), ((c - self.c_mean) / self.c_std).astype(np.float32)

    def fit(self, b_clean: np.ndarray, c_clean: np.ndarray) -> List[float]:
        """One-class training strictly on clean (b, c) pairs."""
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
            ep_loss = 0.0
            n_batches = 0
            for start in range(0, n, self.batch_size):
                idx = perm[start : start + self.batch_size]
                bb = b_t[idx]
                cc = c_t[idx]
                z = torch.randn_like(bb)
                t = torch.rand((bb.shape[0], 1), device=self.device)
                x_t = (1.0 - t) * z + t * bb
                v_target = bb - z
                v_pred = self.model(x_t, cc, t)
                loss = ((v_pred - v_target) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                ep_loss += float(loss.item())
                n_batches += 1
            losses.append(ep_loss / max(1, n_batches))
        return losses

    @torch.no_grad()
    def score_with_attribution(
        self, b: np.ndarray, c: np.ndarray, eval_seed: int = 12345
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Nested Monte Carlo residual scoring with MAD scaling, tau-clipping, and L1 aggregation.

        Returns:
            scores: [N] total anomaly score
            coord_contrib: [N, Q] additive per-coordinate attribution (sums to scores)
        """
        assert self.mad_scale is not None
        self.model.eval()
        b_n, c_n = self._standardize_apply(b, c)
        n, q = b_n.shape
        if n == 0:
            return np.zeros((0,), dtype=np.float32), np.zeros((0, q), dtype=np.float32)

        gen = torch.Generator(device=self.device)
        gen.manual_seed(eval_seed)

        b_t = torch.from_numpy(b_n).to(self.device)
        c_t = torch.from_numpy(c_n).to(self.device)
        d_q = torch.from_numpy(self.mad_scale).to(self.device).view(1, 1, q)

        acc_coord = torch.zeros((n, q), device=self.device, dtype=torch.float32)
        chunk = 256
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            m = e - s
            bb = b_t[s:e]  # [m, q]
            cc = c_t[s:e]  # [m, p]
            # Draw K_z Gaussian paths and K_t time steps per path
            z = torch.randn((m, self.k_z, q), generator=gen, device=self.device)
            t = torch.rand((m, self.k_z, self.k_t, 1), generator=gen, device=self.device)

            bb_exp = bb.view(m, 1, 1, q).expand(m, self.k_z, self.k_t, q)
            z_exp = z.view(m, self.k_z, 1, q).expand(m, self.k_z, self.k_t, q)
            cc_exp = cc.view(m, 1, 1, -1).expand(m, self.k_z, self.k_t, cc.shape[-1])

            x_t = (1.0 - t) * z_exp + t * bb_exp
            v_target = bb_exp - z_exp

            flat_n = m * self.k_z * self.k_t
            v_pred = self.model(
                x_t.reshape(flat_n, q),
                cc_exp.reshape(flat_n, cc.shape[-1]),
                t.reshape(flat_n, 1),
            ).reshape(m, self.k_z, self.k_t, q)

            raw_res = torch.abs(v_pred - v_target)
            norm_res = raw_res / d_q.view(1, 1, 1, q)
            trunc_res = torch.clamp(norm_res, max=self.tau)
            acc_coord[s:e] = trunc_res.mean(dim=(1, 2))

        coord_np = acc_coord.cpu().numpy()
        scores_np = coord_np.sum(axis=1)
        return scores_np.astype(np.float32), coord_np.astype(np.float32)


@dataclass
class DualTemporalScores:
    origin_score: np.ndarray
    current_score: np.ndarray
    combined_score: np.ndarray
    origin_attr: np.ndarray
    current_attr: np.ndarray
    regimes: List[str]  # normal | origin_corrupted | stale_obsolete | past_anomaly


class DualTemporalFlowCAD:
    """Trains a single amortized Flow-CAD on both (c_origin, b) and (c_current, b) of clean data."""

    def __init__(self, behavior_dim: int, context_dim: int, **kwargs) -> None:
        self.flow = FlowCADDetector(behavior_dim=behavior_dim, context_dim=context_dim, **kwargs)
        self.origin_thresh: float = 0.0
        self.current_thresh: float = 0.0

    def fit(self, b_clean: np.ndarray, c_origin_clean: np.ndarray, c_current_clean: np.ndarray) -> List[float]:
        # Pool both temporal views of clean trajectories so the field understands temporal_flag in c
        b_all = np.concatenate([b_clean, b_clean], axis=0)
        c_all = np.concatenate([c_origin_clean, c_current_clean], axis=0)
        losses = self.flow.fit(b_all, c_all)
        s_o, _ = self.flow.score_with_attribution(b_clean, c_origin_clean, eval_seed=101)
        s_c, _ = self.flow.score_with_attribution(b_clean, c_current_clean, eval_seed=202)
        self.origin_thresh = float(np.quantile(s_o, 0.90))
        self.current_thresh = float(np.quantile(s_c, 0.90))
        return losses

    def score(
        self,
        b: np.ndarray,
        c_origin: np.ndarray,
        c_current: np.ndarray,
        w_origin: float = 0.35,
        w_current: float = 0.65,
    ) -> DualTemporalScores:
        s_o, a_o = self.flow.score_with_attribution(b, c_origin, eval_seed=101)
        s_c, a_c = self.flow.score_with_attribution(b, c_current, eval_seed=202)
        comb = w_origin * s_o + w_current * s_c
        regimes: List[str] = []
        for so, sc in zip(s_o, s_c):
            hi_o = so > self.origin_thresh
            hi_c = sc > self.current_thresh
            if not hi_o and not hi_c:
                regimes.append("normal")
            elif hi_o and hi_c:
                regimes.append("origin_corrupted")
            elif (not hi_o) and hi_c:
                regimes.append("stale_obsolete")
            else:
                regimes.append("past_anomaly")
        return DualTemporalScores(
            origin_score=s_o,
            current_score=s_c,
            combined_score=comb.astype(np.float32),
            origin_attr=a_o,
            current_attr=a_c,
            regimes=regimes,
        )


class ConditionalTCCMDetector:
    """Lightweight One-Step Contraction Flow baseline (inspired by NeurIPS 2025 TCCM)."""

    def __init__(
        self,
        behavior_dim: int,
        context_dim: int,
        hidden: int = 64,
        lr: float = 1e-3,
        epochs: int = 120,
        batch_size: int = 128,
        seed: int = 42,
        device: str = "cpu",
    ) -> None:
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed
        self.device = torch.device(device)
        torch.manual_seed(seed)
        self.net = _VelocityMLP(behavior_dim, context_dim, ctx_hidden=32, vel_hidden=hidden).to(self.device)
        self.b_mean: Optional[np.ndarray] = None
        self.b_std: Optional[np.ndarray] = None
        self.c_mean: Optional[np.ndarray] = None
        self.c_std: Optional[np.ndarray] = None

    def fit(self, b_clean: np.ndarray, c_clean: np.ndarray) -> List[float]:
        torch.manual_seed(self.seed)
        self.b_mean = b_clean.mean(axis=0, keepdims=True).astype(np.float32)
        self.b_std = np.maximum(b_clean.std(axis=0, keepdims=True), 1e-4).astype(np.float32)
        self.c_mean = c_clean.mean(axis=0, keepdims=True).astype(np.float32)
        self.c_std = np.maximum(c_clean.std(axis=0, keepdims=True), 1e-4).astype(np.float32)
        b_t = torch.from_numpy((b_clean - self.b_mean) / self.b_std).to(self.device)
        c_t = torch.from_numpy((c_clean - self.c_mean) / self.c_std).to(self.device)

        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        rng = np.random.default_rng(self.seed)
        n = b_t.shape[0]
        losses: List[float] = []
        self.net.train()
        for _ in range(self.epochs):
            perm = rng.permutation(n)
            tot, cnt = 0.0, 0
            for s in range(0, n, self.batch_size):
                idx = perm[s : s + self.batch_size]
                bb, cc = b_t[idx], c_t[idx]
                t = torch.rand((bb.shape[0], 1), device=self.device)
                # Contraction path toward origin: x_t = (1 - t) * b, target velocity = -b
                x_t = (1.0 - t) * bb
                v_pred = self.net(x_t, cc, t)
                loss = ((v_pred + bb) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += float(loss.item())
                cnt += 1
            losses.append(tot / max(1, cnt))
        return losses

    @torch.no_grad()
    def score(self, b: np.ndarray, c: np.ndarray, t_star: float = 0.0) -> np.ndarray:
        assert self.b_mean is not None and self.b_std is not None
        assert self.c_mean is not None and self.c_std is not None
        self.net.eval()
        b_t = torch.from_numpy(((b - self.b_mean) / self.b_std).astype(np.float32)).to(self.device)
        c_t = torch.from_numpy(((c - self.c_mean) / self.c_std).astype(np.float32)).to(self.device)
        t = torch.full((b_t.shape[0], 1), float(t_star), device=self.device)
        v_pred = self.net((1.0 - t) * b_t, c_t, t)
        return torch.abs(v_pred + b_t).sum(dim=-1).cpu().numpy().astype(np.float32)


class ConditionalMeanMLPDetector:
    """Controlled baseline: predicts E[b | c] and scores by MAD-scaled L1 residual."""

    def __init__(
        self,
        behavior_dim: int,
        context_dim: int,
        hidden: int = 64,
        lr: float = 1e-3,
        epochs: int = 120,
        batch_size: int = 128,
        seed: int = 42,
        device: str = "cpu",
    ) -> None:
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed
        self.device = torch.device(device)
        torch.manual_seed(seed)
        self.net = nn.Sequential(
            nn.Linear(context_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, behavior_dim),
        ).to(self.device)
        self.b_mean = self.b_std = self.c_mean = self.c_std = self.mad_scale = None

    def fit(self, b_clean: np.ndarray, c_clean: np.ndarray) -> None:
        torch.manual_seed(self.seed)
        self.b_mean = b_clean.mean(axis=0, keepdims=True).astype(np.float32)
        self.b_std = np.maximum(b_clean.std(axis=0, keepdims=True), 1e-4).astype(np.float32)
        self.c_mean = c_clean.mean(axis=0, keepdims=True).astype(np.float32)
        self.c_std = np.maximum(c_clean.std(axis=0, keepdims=True), 1e-4).astype(np.float32)
        b_n = (b_clean - self.b_mean) / self.b_std
        c_n = (c_clean - self.c_mean) / self.c_std
        med = np.median(b_n, axis=0)
        self.mad_scale = np.maximum(np.median(np.abs(b_n - med), axis=0), 1e-2).astype(np.float32)

        b_t = torch.from_numpy(b_n).to(self.device)
        c_t = torch.from_numpy(c_n).to(self.device)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        rng = np.random.default_rng(self.seed)
        self.net.train()
        for _ in range(self.epochs):
            perm = rng.permutation(len(b_t))
            for s in range(0, len(b_t), self.batch_size):
                idx = perm[s : s + self.batch_size]
                loss = ((self.net(c_t[idx]) - b_t[idx]) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()

    @torch.no_grad()
    def score(self, b: np.ndarray, c: np.ndarray, tau: float = 10.0) -> np.ndarray:
        self.net.eval()
        b_n = ((b - self.b_mean) / self.b_std).astype(np.float32)
        c_n = ((c - self.c_mean) / self.c_std).astype(np.float32)
        pred = self.net(torch.from_numpy(c_n).to(self.device)).cpu().numpy()
        res = np.abs(pred - b_n) / self.mad_scale[None, :]
        return np.minimum(res, tau).sum(axis=1).astype(np.float32)


class ConditionalMahalanobisDetector:
    """Controlled baseline: ridge-regressed conditional residual Mahalanobis distance."""

    def __init__(self, ridge: float = 1.0, cov_reg: float = 1e-2) -> None:
        self.ridge = float(ridge)
        self.cov_reg = float(cov_reg)
        self.W: Optional[np.ndarray] = None
        self.inv_cov: Optional[np.ndarray] = None
        self.b_mean = self.b_std = self.c_mean = self.c_std = None

    def fit(self, b_clean: np.ndarray, c_clean: np.ndarray) -> None:
        self.b_mean = b_clean.mean(axis=0, keepdims=True)
        self.b_std = np.maximum(b_clean.std(axis=0, keepdims=True), 1e-4)
        self.c_mean = c_clean.mean(axis=0, keepdims=True)
        self.c_std = np.maximum(c_clean.std(axis=0, keepdims=True), 1e-4)
        b_n = (b_clean - self.b_mean) / self.b_std
        c_n = (c_clean - self.c_mean) / self.c_std
        p = c_n.shape[1]
        self.W = np.linalg.solve(c_n.T @ c_n + self.ridge * np.eye(p), c_n.T @ b_n)
        res = b_n - c_n @ self.W
        cov = np.cov(res.T) + self.cov_reg * np.eye(res.shape[1])
        self.inv_cov = np.linalg.inv(cov)

    def score(self, b: np.ndarray, c: np.ndarray) -> np.ndarray:
        assert self.W is not None and self.inv_cov is not None
        b_n = (b - self.b_mean) / self.b_std
        c_n = (c - self.c_mean) / self.c_std
        res = b_n - c_n @ self.W
        return np.sqrt(np.maximum(0.0, np.sum((res @ self.inv_cov) * res, axis=1))).astype(np.float32)


class ConformalScoreCalibrator:
    """Calibrates raw Flow + Schema + State scores on held-out clean validation events."""

    def __init__(self, w_flow: float = 0.70, w_schema: float = 0.15, w_state: float = 0.15) -> None:
        self.w_flow = float(w_flow)
        self.w_schema = float(w_schema)
        self.w_state = float(w_state)
        self._clean_ref: Optional[np.ndarray] = None
        self._flow_scale: Tuple[float, float] = (0.0, 1.0)

    def fit(self, clean_flow: np.ndarray, clean_schema: np.ndarray, clean_state: np.ndarray) -> None:
        med = float(np.median(clean_flow))
        mad = float(np.median(np.abs(clean_flow - med)))
        self._flow_scale = (med, max(mad, 1e-4))
        fused = self._fuse(clean_flow, clean_schema, clean_state)
        self._clean_ref = np.sort(fused)

    def _fuse(self, flow: np.ndarray, schema: np.ndarray, state: np.ndarray) -> np.ndarray:
        med, scale = self._flow_scale
        z_flow = np.clip((flow - med) / scale, -5.0, 20.0)
        return (self.w_flow * z_flow + self.w_schema * (5.0 * schema) + self.w_state * (5.0 * state)).astype(np.float32)

    def score_and_pvalues(
        self, flow: np.ndarray, schema: np.ndarray, state: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (fused_score, conformal_p_value); smaller p-value => more anomalous."""
        assert self._clean_ref is not None
        fused = self._fuse(flow, schema, state)
        n_cal = len(self._clean_ref)
        # p_i = (1 + #{cal >= score_i}) / (n_cal + 1)
        idx = np.searchsorted(self._clean_ref, fused, side="left")
        n_ge = n_cal - idx
        pvals = (1.0 + n_ge) / (n_cal + 1.0)
        return fused, pvals.astype(np.float32)
