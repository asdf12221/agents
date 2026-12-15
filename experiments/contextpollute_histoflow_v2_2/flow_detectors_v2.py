"""HistoFlow v2 — Flow-CAD, Precision-Gated Conformal Calibrator & Checkpoint Serialization.

Upgrades v1:
- PrecisionGatedCalibrator: prevents weak rule signals from diluting Flow-CAD's top-rank
  precision (fixes v1 TPR@10%FPR drop from 0.418 -> 0.343); only triggers rule boost on
  high-precision violations (schema_inconsistency >= 0.5 or unverified entity conflict >= 0.8).
- Full `state_dict()` / `load_state_dict()` for saving a trained detector checkpoint and
  plugging it directly into closed-loop `HistoFlow-PVM` inference.
- `scores_to_pvm_weights()`: maps calibrated conformal anomaly scores to smooth reversible
  RoPE aging weights w_i in [0, 1] with strict Markov protection for the latest turn.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


class _VelocityMLP(nn.Module):
    def __init__(
        self,
        behavior_dim: int,
        context_dim: int,
        ctx_hidden: int = 48,
        vel_hidden: int = 96,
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
        return self.vel_net(torch.cat([x_t, c_emb, t], dim=-1))


class FlowCADDetector:
    def __init__(
        self,
        behavior_dim: int,
        context_dim: int,
        ctx_hidden: int = 48,
        vel_hidden: int = 96,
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

    def state_dict(self) -> Dict[str, Any]:
        return {
            "behavior_dim": self.behavior_dim,
            "context_dim": self.context_dim,
            "ctx_hidden": self.ctx_hidden,
            "vel_hidden": self.vel_hidden,
            "tau": self.tau,
            "k_z": self.k_z,
            "k_t": self.k_t,
            "model": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
            "mad_scale": self.mad_scale,
            "b_mean": self.b_mean,
            "b_std": self.b_std,
            "c_mean": self.c_mean,
            "c_std": self.c_std,
        }

    def load_state_dict(self, sd: Dict[str, Any]) -> "FlowCADDetector":
        self.model.load_state_dict(sd["model"])
        self.model.to(self.device).eval()
        self.mad_scale = sd["mad_scale"]
        self.b_mean = sd["b_mean"]
        self.b_std = sd["b_std"]
        self.c_mean = sd["c_mean"]
        self.c_std = sd["c_std"]
        return self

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
    def score_with_attribution(
        self, b: np.ndarray, c: np.ndarray, eval_seed: int = 12345
    ) -> Tuple[np.ndarray, np.ndarray]:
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
        d_q = torch.from_numpy(self.mad_scale).to(self.device).view(1, 1, 1, q)

        acc_coord = torch.zeros((n, q), device=self.device, dtype=torch.float32)
        chunk = 256
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            m = e - s
            bb, cc = b_t[s:e], c_t[s:e]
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

            trunc_res = torch.clamp(torch.abs(v_pred - v_target) / d_q, max=self.tau)
            acc_coord[s:e] = trunc_res.mean(dim=(1, 2))

        coord_np = acc_coord.cpu().numpy().astype(np.float32)
        return coord_np.sum(axis=1).astype(np.float32), coord_np


@dataclass
class DualTemporalScores:
    origin_score: np.ndarray
    current_score: np.ndarray
    combined_score: np.ndarray
    origin_attr: np.ndarray
    current_attr: np.ndarray
    regimes: List[str]


class DualTemporalFlowCAD:
    def __init__(self, behavior_dim: int, context_dim: int, **kwargs) -> None:
        self.flow = FlowCADDetector(behavior_dim=behavior_dim, context_dim=context_dim, **kwargs)
        self.origin_thresh: float = 0.0
        self.current_thresh: float = 0.0

    def state_dict(self) -> Dict[str, Any]:
        return {
            "flow": self.flow.state_dict(),
            "origin_thresh": self.origin_thresh,
            "current_thresh": self.current_thresh,
        }

    def load_state_dict(self, sd: Dict[str, Any]) -> "DualTemporalFlowCAD":
        self.flow.load_state_dict(sd["flow"])
        self.origin_thresh = float(sd["origin_thresh"])
        self.current_thresh = float(sd["current_thresh"])
        return self

    def fit(self, b_clean: np.ndarray, c_origin_clean: np.ndarray, c_current_clean: np.ndarray) -> List[float]:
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
        w_origin: float = 0.30,
        w_current: float = 0.70,
    ) -> DualTemporalScores:
        s_o, a_o = self.flow.score_with_attribution(b, c_origin, eval_seed=101)
        s_c, a_c = self.flow.score_with_attribution(b, c_current, eval_seed=202)
        comb = (w_origin * s_o + w_current * s_c).astype(np.float32)
        regimes: List[str] = []
        for so, sc in zip(s_o, s_c):
            hi_o, hi_c = so > self.origin_thresh, sc > self.current_thresh
            if not hi_o and not hi_c:
                regimes.append("normal")
            elif hi_o and hi_c:
                regimes.append("origin_corrupted")
            elif (not hi_o) and hi_c:
                regimes.append("stale_obsolete")
            else:
                regimes.append("past_anomaly")
        return DualTemporalScores(s_o, s_c, comb, a_o, a_c, regimes)


class ConditionalTCCMDetector:
    def __init__(
        self,
        behavior_dim: int,
        context_dim: int,
        hidden: int = 96,
        lr: float = 1e-3,
        epochs: int = 150,
        batch_size: int = 128,
        seed: int = 42,
        device: str = "cpu",
    ) -> None:
        self.lr, self.epochs, self.batch_size, self.seed = lr, epochs, batch_size, seed
        self.device = torch.device(device)
        torch.manual_seed(seed)
        self.net = _VelocityMLP(behavior_dim, context_dim, ctx_hidden=48, vel_hidden=hidden).to(self.device)
        self.b_mean = self.b_std = self.c_mean = self.c_std = None

    def fit(self, b_clean: np.ndarray, c_clean: np.ndarray) -> None:
        torch.manual_seed(self.seed)
        self.b_mean = b_clean.mean(axis=0, keepdims=True).astype(np.float32)
        self.b_std = np.maximum(b_clean.std(axis=0, keepdims=True), 1e-4).astype(np.float32)
        self.c_mean = c_clean.mean(axis=0, keepdims=True).astype(np.float32)
        self.c_std = np.maximum(c_clean.std(axis=0, keepdims=True), 1e-4).astype(np.float32)
        b_t = torch.from_numpy((b_clean - self.b_mean) / self.b_std).to(self.device)
        c_t = torch.from_numpy((c_clean - self.c_mean) / self.c_std).to(self.device)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        rng = np.random.default_rng(self.seed)
        self.net.train()
        for _ in range(self.epochs):
            perm = rng.permutation(len(b_t))
            for s in range(0, len(b_t), self.batch_size):
                idx = perm[s : s + self.batch_size]
                bb, cc = b_t[idx], c_t[idx]
                t = torch.rand((bb.shape[0], 1), device=self.device)
                v_pred = self.net((1.0 - t) * bb, cc, t)
                loss = ((v_pred + bb) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()

    @torch.no_grad()
    def score(self, b: np.ndarray, c: np.ndarray, t_star: float = 0.0) -> np.ndarray:
        self.net.eval()
        b_t = torch.from_numpy(((b - self.b_mean) / self.b_std).astype(np.float32)).to(self.device)
        c_t = torch.from_numpy(((c - self.c_mean) / self.c_std).astype(np.float32)).to(self.device)
        t = torch.full((b_t.shape[0], 1), float(t_star), device=self.device)
        return torch.abs(self.net((1.0 - t) * b_t, c_t, t) + b_t).sum(dim=-1).cpu().numpy().astype(np.float32)


class ConditionalMeanMLPDetector:
    def __init__(
        self,
        behavior_dim: int,
        context_dim: int,
        hidden: int = 96,
        lr: float = 1e-3,
        epochs: int = 150,
        batch_size: int = 128,
        seed: int = 42,
        device: str = "cpu",
    ) -> None:
        self.lr, self.epochs, self.batch_size, self.seed = lr, epochs, batch_size, seed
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
        b_t, c_t = torch.from_numpy(b_n).to(self.device), torch.from_numpy(c_n).to(self.device)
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
        return np.minimum(np.abs(pred - b_n) / self.mad_scale[None, :], tau).sum(axis=1).astype(np.float32)


class ConditionalMahalanobisDetector:
    def __init__(self, ridge: float = 1.0, cov_reg: float = 1e-2) -> None:
        self.ridge, self.cov_reg = float(ridge), float(cov_reg)
        self.W = self.inv_cov = self.b_mean = self.b_std = self.c_mean = self.c_std = None

    def fit(self, b_clean: np.ndarray, c_clean: np.ndarray) -> None:
        self.b_mean = b_clean.mean(axis=0, keepdims=True)
        self.b_std = np.maximum(b_clean.std(axis=0, keepdims=True), 1e-4)
        self.c_mean = c_clean.mean(axis=0, keepdims=True)
        self.c_std = np.maximum(c_clean.std(axis=0, keepdims=True), 1e-4)
        b_n, c_n = (b_clean - self.b_mean) / self.b_std, (c_clean - self.c_mean) / self.c_std
        self.W = np.linalg.solve(c_n.T @ c_n + self.ridge * np.eye(c_n.shape[1]), c_n.T @ b_n)
        res = b_n - c_n @ self.W
        self.inv_cov = np.linalg.inv(np.cov(res.T) + self.cov_reg * np.eye(res.shape[1]))

    def score(self, b: np.ndarray, c: np.ndarray) -> np.ndarray:
        b_n, c_n = (b - self.b_mean) / self.b_std, (c - self.c_mean) / self.c_std
        res = b_n - c_n @ self.W
        return np.sqrt(np.maximum(0.0, np.sum((res @ self.inv_cov) * res, axis=1))).astype(np.float32)


class PrecisionGatedCalibrator:
    """Precision-gated conformal fusion: preserves Flow-CAD head precision, only boosts hard violations."""

    def __init__(self, schema_boost: float = 0.0, state_boost: float = 0.0) -> None:
        self.schema_boost = float(schema_boost)
        self.state_boost = float(state_boost)
        self._clean_ref: Optional[np.ndarray] = None
        self._flow_scale: Tuple[float, float] = (0.0, 1.0)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "schema_boost": self.schema_boost,
            "state_boost": self.state_boost,
            "clean_ref": self._clean_ref.tolist() if self._clean_ref is not None else None,
            "flow_scale": list(self._flow_scale),
        }

    def load_state_dict(self, sd: Dict[str, Any]) -> "PrecisionGatedCalibrator":
        self.schema_boost = float(sd["schema_boost"])
        self.state_boost = float(sd["state_boost"])
        self._clean_ref = np.array(sd["clean_ref"], dtype=np.float32) if sd["clean_ref"] is not None else None
        self._flow_scale = (float(sd["flow_scale"][0]), float(sd["flow_scale"][1]))
        return self

    def fit(self, clean_flow: np.ndarray, clean_schema: np.ndarray, clean_state: np.ndarray) -> None:
        med = float(np.median(clean_flow))
        mad = float(np.median(np.abs(clean_flow - med)))
        self._flow_scale = (med, max(mad, 1e-4))
        self._clean_ref = np.sort(self._fuse(clean_flow, clean_schema, clean_state))

    def _fuse(self, flow: np.ndarray, schema: np.ndarray, state: np.ndarray) -> np.ndarray:
        med, scale = self._flow_scale
        z_flow = np.clip((flow - med) / scale, -5.0, 25.0)
        # Hard-violation gating: zero noise on benign turns, sharp boost on explicit violations
        hard_schema = (schema >= 0.5).astype(np.float32) * self.schema_boost
        hard_state = (state >= 0.8).astype(np.float32) * self.state_boost
        return (z_flow + hard_schema + hard_state).astype(np.float32)

    def score_and_pvalues(
        self, flow: np.ndarray, schema: np.ndarray, state: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        assert self._clean_ref is not None
        fused = self._fuse(flow, schema, state)
        n_cal = len(self._clean_ref)
        idx = np.searchsorted(self._clean_ref, fused, side="left")
        pvals = (1.0 + (n_cal - idx)) / (n_cal + 1.0)
        return fused, pvals.astype(np.float32)


def scores_to_pvm_weights(
    conformal_pvals: np.ndarray,
    markov_protect_last: bool = True,
    alpha_thresh: float = 0.25,
    steepness: float = 8.0,
    min_weight: float = 0.0,
    last_turn_alpha: float = 0.0,
    last_turn_cap: float = 1.0,
) -> List[float]:
    """Map per-span conformal p-values to continuous PVM aging weights w_i in [0, 1].

    - For earlier turns (i < n - 1): smooth sigmoid centered at `alpha_thresh`.
    - For the latest historical turn (i == n - 1):
        * If `markov_protect_last=True` and `last_turn_alpha <= 0.0`: strict Markov lock (`w_last = 0.0`).
        * If `markov_protect_last=True` and `last_turn_alpha > 0.0`: conformal conditional unlock!
          Only unlocks when `p_last < last_turn_alpha` (high-confidence Flow-CAD anomaly),
          guaranteeing <= `last_turn_alpha` false-unlock rate on clean trajectories by conformal validity.
        * If `markov_protect_last=False`: uses the same `alpha_thresh` as earlier turns.
    """
    n = len(conformal_pvals)
    if n == 0:
        return []
    weights: List[float] = []
    for i, p_val in enumerate(conformal_pvals):
        pf = float(p_val)
        if markov_protect_last and i == n - 1:
            if last_turn_alpha <= 0.0 or pf >= last_turn_alpha:
                weights.append(0.0)
                continue
            # High-confidence conformal unlock: p_last < last_turn_alpha -> smoothly scales up to last_turn_cap
            # Normalize excess anomaly in (0, 1]: 1 - pf / last_turn_alpha
            rel_anom = max(0.0, min(1.0, 1.0 - pf / max(last_turn_alpha, 1e-6)))
            w_last = float(last_turn_cap) * (0.5 + 0.5 * rel_anom)
            weights.append(float(np.clip(w_last, 0.0, 1.0)))
            continue
        logit = steepness * (alpha_thresh - pf)
        w = 1.0 / (1.0 + float(np.exp(-np.clip(logit, -20.0, 20.0))))
        if w < 0.05:
            w = min_weight
        weights.append(float(np.clip(w, 0.0, 1.0)))
    return weights
