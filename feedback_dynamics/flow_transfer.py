"""Study 3: Flow Matching method transfer validation on Attention-MLP feedback dynamics.

Transfers our zero-pollution-label Rectified Flow + Numerically integrated CNF Log-Density machinery
(`FeedbackFlow` & `ConditionalFeedbackFlowModel`) onto the late-layer Attention-MLP feedback loop:
- Marginal `FeedbackFlowModel`:
  p_theta(x_l | layer_pos) on observable feedback features x_l in R^10.
- Direction 3 Upgrade (`ConditionalFeedbackFlowModel`):
  Models the conditional Attention-MLP alternating computation directly:
    1) Attention transition flow: p_theta(dD_l^A, ||a_l||, rel_a | D_l, |D_l|, layer_pos)
    2) MLP transition flow:       p_theta(dD_l^M, ||m_l||, cos_am, opp, net_gain | D_l^A, dD_l^A, ||a_l||, D_l, layer_pos)
  Layer anomaly A_l = FlowError(dD_l^M | D_l^A, dD_l^A) (plus Attention and standardized joint transition error).
- Transfer A (Cross-Layout One-Class Anomaly Detection + Early Warning + Logit-Margin Baseline):
  Train strictly on healthy (`both_correct` on `wide`) observable features (zero gold/foil leakage).
  Evaluate zero-shot transfer to `back` on both full `far` and early-warning `far[:split]` bands,
  benchmarked against Mahalanobis, Autoencoder, MLP/Attn ratio rule, and mandatory scalar
  Candidate Logit Margin baselines (`logit_margin_final`, `logit_margin_early_far`).
- Transfer B (Cross-Regime Causal Sensitivity):
  Evaluate whether the SAME healthy Flow models assign higher anomaly scores to artificially
  induced runaway states (`push_same`, `push_same_lockA`) and lower scores to stabilized states
  (`push_same_lockM`, `zero_D`).
- Transfer C (Closed-Loop Flow-Gated MLP Damping):
  Two-pass replay: when Flow anomaly score at the early-far band exceeds calibrated threshold tau
  (healthy p90), dampen late MLP output by `gamma` (`flow_gated_mlp_damp`), compared against
  `always_mlp_damp` and `random_gated_mlp_damp` on both `back` (rescue) and `wide` (harm/retention).
"""

from __future__ import annotations

from contextlib import ExitStack
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn

from histoflow_role.flow_model import exact_divergence
from pollution_intervene import hook
from recovery.intervene import eligible, locations, observe
from retention.observe import complete, score


def _auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # Exact Mann-Whitney U with tie handling
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64)))


def _auprc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    if n_pos == 0 or n_pos == len(y):
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted)
    prec = tp / np.arange(1, len(y_sorted) + 1, dtype=np.float64)
    ends = np.r_[np.flatnonzero(np.diff(s[order])), len(s) - 1]
    return float(np.dot(prec[ends], np.diff(np.r_[0, tp[ends]])) / n_pos)


def _tpr_at_fpr(y_true: np.ndarray, scores: np.ndarray, target_fpr: float = 0.10) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    neg = s[y == 0]
    pos = s[y == 1]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    thr = np.sort(neg)[::-1][int(target_fpr * len(neg))]
    return float(np.mean(pos > thr))


class FeedbackVelocityNet(nn.Module):
    """Layer-conditioned Rectified Flow velocity field v_theta(z_t, t, layer_pos)."""

    def __init__(self, z_dim: int, hidden: int = 96):
        super().__init__()
        self.z_dim = z_dim
        self.net = nn.Sequential(
            nn.Linear(z_dim + 2, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, z_dim),
        )

    def forward(self, z_t: torch.Tensor, t: torch.Tensor, layer_pos: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z_t, t, layer_pos], dim=-1))


class ConditionalTransitionVelocityNet(nn.Module):
    """Context-conditioned Rectified Flow velocity field v_theta(y_t, t, cond)."""

    def __init__(self, y_dim: int, c_dim: int, hidden: int = 96):
        super().__init__()
        self.y_dim = y_dim
        self.c_dim = c_dim
        self.net = nn.Sequential(
            nn.Linear(y_dim + 1 + c_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, y_dim),
        )

    def forward(self, y_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([y_t, t, cond], dim=-1))


class _ConditionalFlowHead:
    """Reusable conditional Rectified Flow head p_theta(y | c) with vel_mid and CNF NLL."""

    def __init__(self, y_dim: int, c_dim: int, hidden: int = 96, seed: int = 2051301):
        self.y_dim = y_dim
        self.c_dim = c_dim
        self.hidden = hidden
        self.seed = seed
        self.y_mu: Optional[torch.Tensor] = None
        self.y_sd: Optional[torch.Tensor] = None
        self.c_mu: Optional[torch.Tensor] = None
        self.c_sd: Optional[torch.Tensor] = None
        self.net: Optional[ConditionalTransitionVelocityNet] = None

    def fit(
        self,
        Y_train: np.ndarray,
        C_train: np.ndarray,
        epochs: int = 120,
        batch_size: int = 128,
        lr: float = 2e-3,
    ) -> dict:
        torch.manual_seed(self.seed)
        y = torch.as_tensor(Y_train, dtype=torch.float32)
        c = torch.as_tensor(C_train, dtype=torch.float32)
        self.y_mu = y.mean(dim=0)
        self.y_sd = y.std(dim=0, unbiased=False).clamp_min(1e-4)
        self.c_mu = c.mean(dim=0)
        self.c_sd = c.std(dim=0, unbiased=False).clamp_min(1e-4)

        y1 = (y - self.y_mu) / self.y_sd
        cn = (c - self.c_mu) / self.c_sd

        self.net = ConditionalTransitionVelocityNet(self.y_dim, self.c_dim, hidden=self.hidden)
        opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-4)
        n = y1.shape[0]
        last_loss = 0.0
        self.net.train()
        for _ in range(epochs):
            perm = torch.randperm(n)
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                yb = y1[idx]
                cb = cn[idx]
                y0 = torch.randn_like(yb)
                t = torch.rand((yb.shape[0], 1))
                yt = (1.0 - t) * y0 + t * yb
                target = yb - y0
                pred = self.net(yt, t, cb)
                loss = torch.mean((pred - target) ** 2)
                opt.zero_grad()
                loss.backward()
                opt.step()
                last_loss = float(loss.detach())
        self.net.eval()
        return {"n_train": int(n), "y_dim": int(self.y_dim), "c_dim": int(self.c_dim), "final_fm_loss": last_loss}

    def _norm(self, Y: np.ndarray, C: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        assert self.y_mu is not None and self.y_sd is not None
        assert self.c_mu is not None and self.c_sd is not None
        y1 = (torch.as_tensor(Y, dtype=torch.float32) - self.y_mu) / self.y_sd
        cn = (torch.as_tensor(C, dtype=torch.float32) - self.c_mu) / self.c_sd
        return y1, cn

    @torch.no_grad()
    def score_vel_mid(self, Y: np.ndarray, C: np.ndarray, n_probes: int = 8) -> np.ndarray:
        assert self.net is not None
        y1, cn = self._norm(Y, C)
        gen = torch.Generator().manual_seed(self.seed + 17)
        t = torch.full((y1.shape[0], 1), 0.5, dtype=torch.float32)
        acc = torch.zeros(y1.shape[0], dtype=torch.float32)
        for _ in range(n_probes):
            y0 = torch.randn((1, self.y_dim), generator=gen).expand_as(y1)
            for sign in (1.0, -1.0):
                y0s = sign * y0
                yt = 0.5 * y0s + 0.5 * y1
                pred = self.net(yt, t, cn)
                acc += torch.mean((pred - (y1 - y0s)) ** 2, dim=-1)
        return (acc / (2.0 * n_probes)).numpy()

    def score_cnf_nll(self, Y: np.ndarray, C: np.ndarray, n_steps: int = 12) -> np.ndarray:
        assert self.net is not None
        z, cn = self._norm(Y, C)
        dt = -1.0 / n_steps
        log_det = torch.zeros(z.shape[0], dtype=torch.float32)

        for step in range(n_steps):
            t_cur = 1.0 + step * dt
            t_mid = t_cur + 0.5 * dt
            t_cur_t = torch.full((z.shape[0], 1), t_cur, dtype=torch.float32)
            t_mid_t = torch.full((z.shape[0], 1), t_mid, dtype=torch.float32)

            with torch.no_grad():
                k1 = self.net(z, t_cur_t, cn)
                z_mid = z + 0.5 * dt * k1

            def v_mid(z_in):
                return self.net(z_in, t_mid_t, cn)

            div_mid = exact_divergence(v_mid, z_mid)
            with torch.no_grad():
                k2 = self.net(z_mid, t_mid_t, cn)
                z = z + dt * k2
                log_det = log_det + div_mid * (-dt)

        log_p0 = -0.5 * (
            torch.sum(z ** 2, dim=-1) + self.y_dim * math.log(2.0 * math.pi)
        )
        return (-log_p0 + log_det).detach().numpy()


def _signed_to_transition_io(
    X_signed: np.ndarray,
    layer_pos: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split signed sub-layer trace [N, 11] into (Y_attn, C_attn, Y_mlp, C_mlp).

    X_signed columns:
      0: m_pre (D_l)
      1: dm_a  (dD_l^A)
      2: m_pa  (D_l^A)
      3: dm_m  (dD_l^M)
      4: m_pm  (D_{l+1})
      5: a_norm
      6: m_norm
      7: cos_am
      8: opp_ratio
      9: net_gain
     10: norm_ratio
    """
    x = np.asarray(X_signed, dtype=np.float32)
    lp = np.asarray(layer_pos, dtype=np.float32).reshape(-1, 1)
    m_pre = x[:, 0:1]
    dm_a = x[:, 1:2]
    m_pa = x[:, 2:3]
    dm_m = x[:, 3:4]
    a_norm = x[:, 5:6]
    m_norm = x[:, 6:7]
    cos_am = x[:, 7:8]
    opp_ratio = x[:, 8:9]
    net_gain = x[:, 9:10]
    rel_a = dm_a / (np.abs(m_pre) + 1.0)

    # Attention transition: p(dD_l^A, ||a_l||, rel_a | D_l, |D_l|, layer_pos)
    Y_attn = np.concatenate([dm_a, a_norm, rel_a], axis=1)
    C_attn = np.concatenate([m_pre, np.abs(m_pre), lp], axis=1)

    # MLP transition: p(dD_l^M, ||m_l||, cos_am, opp_ratio, net_gain | D_l^A, dD_l^A, ||a_l||, D_l, layer_pos)
    Y_mlp = np.concatenate([dm_m, m_norm, cos_am, opp_ratio, net_gain], axis=1)
    C_mlp = np.concatenate([m_pa, dm_a, a_norm, m_pre, lp], axis=1)
    return Y_attn, C_attn, Y_mlp, C_mlp


class ConditionalFeedbackFlowModel:
    """Direction 3: Conditional Attention-MLP transition Flow Matching model.

    Learns healthy alternating sub-layer computation:
      - p_theta(dD_l^A, ... | D_l, layer_pos)
      - p_theta(dD_l^M, ... | D_l^A, dD_l^A, layer_pos)
    So even when marginal writes look normal, anomalous MLP amplification of
    attention-processed bias triggers high conditional transition FlowError.
    """

    def __init__(self, hidden: int = 96, seed: int = 2051301):
        self.hidden = hidden
        self.seed = seed
        self.attn_head = _ConditionalFlowHead(y_dim=3, c_dim=3, hidden=hidden, seed=seed)
        self.mlp_head = _ConditionalFlowHead(y_dim=5, c_dim=5, hidden=hidden, seed=seed + 101)
        self.attn_vel_stats: Tuple[float, float] = (0.0, 1.0)
        self.mlp_vel_stats: Tuple[float, float] = (0.0, 1.0)
        self.attn_nll_stats: Tuple[float, float] = (0.0, 1.0)
        self.mlp_nll_stats: Tuple[float, float] = (0.0, 1.0)

    def fit(
        self,
        X_signed_train: np.ndarray,
        layer_pos_train: np.ndarray,
        epochs: int = 120,
        batch_size: int = 128,
        lr: float = 2e-3,
    ) -> dict:
        Y_a, C_a, Y_m, C_m = _signed_to_transition_io(X_signed_train, layer_pos_train)
        info_a = self.attn_head.fit(Y_a, C_a, epochs=epochs, batch_size=batch_size, lr=lr)
        info_m = self.mlp_head.fit(Y_m, C_m, epochs=epochs, batch_size=batch_size, lr=lr)

        # Standardize component scores on train set so joint error is scale-balanced
        va = self.attn_head.score_vel_mid(Y_a, C_a)
        vm = self.mlp_head.score_vel_mid(Y_m, C_m)
        self.attn_vel_stats = (float(np.mean(va)), float(max(np.std(va), 1e-4)))
        self.mlp_vel_stats = (float(np.mean(vm)), float(max(np.std(vm), 1e-4)))
        return {"attn": info_a, "mlp": info_m}

    def score_vel_mid(self, X_signed: np.ndarray, layer_pos: np.ndarray, n_probes: int = 8) -> Dict[str, np.ndarray]:
        Y_a, C_a, Y_m, C_m = _signed_to_transition_io(X_signed, layer_pos)
        err_a = self.attn_head.score_vel_mid(Y_a, C_a, n_probes=n_probes)
        err_m = self.mlp_head.score_vel_mid(Y_m, C_m, n_probes=n_probes)
        za = (err_a - self.attn_vel_stats[0]) / self.attn_vel_stats[1]
        zm = (err_m - self.mlp_vel_stats[0]) / self.mlp_vel_stats[1]
        return {
            "attn_err": err_a,
            "mlp_err": err_m,
            "joint_err": 0.5 * (za + zm),
        }

    def score_cnf_nll(self, X_signed: np.ndarray, layer_pos: np.ndarray, n_steps: int = 12) -> Dict[str, np.ndarray]:
        Y_a, C_a, Y_m, C_m = _signed_to_transition_io(X_signed, layer_pos)
        nll_a = self.attn_head.score_cnf_nll(Y_a, C_a, n_steps=n_steps)
        nll_m = self.mlp_head.score_cnf_nll(Y_m, C_m, n_steps=n_steps)
        return {
            "attn_nll": nll_a,
            "mlp_nll": nll_m,
            "joint_nll": nll_a + nll_m,
        }


class FeedbackFlowModel:
    """One-class Rectified Flow + Numerically integrated CNF Log-Density on late-layer feedback trajectories."""

    def __init__(self, z_dim: int, hidden: int = 96, seed: int = 2051201):
        self.z_dim = z_dim
        self.hidden = hidden
        self.seed = seed
        self.mu: Optional[torch.Tensor] = None
        self.sd: Optional[torch.Tensor] = None
        self.net: Optional[FeedbackVelocityNet] = None
        self.cond_flow: Optional[ConditionalFeedbackFlowModel] = None

    def fit(
        self,
        X_train: np.ndarray,
        layer_pos_train: np.ndarray,
        epochs: int = 120,
        batch_size: int = 128,
        lr: float = 2e-3,
    ) -> dict:
        torch.manual_seed(self.seed)
        x = torch.as_tensor(X_train, dtype=torch.float32)
        lp = torch.as_tensor(layer_pos_train, dtype=torch.float32).view(-1, 1)
        self.mu = x.mean(dim=0)
        self.sd = x.std(dim=0, unbiased=False).clamp_min(1e-4)
        z1 = (x - self.mu) / self.sd

        self.net = FeedbackVelocityNet(self.z_dim, hidden=self.hidden)
        opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-4)
        n = z1.shape[0]
        last_loss = 0.0

        self.net.train()
        for _ in range(epochs):
            perm = torch.randperm(n)
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                zb = z1[idx]
                lpb = lp[idx]
                z0 = torch.randn_like(zb)
                t = torch.rand((zb.shape[0], 1))
                zt = (1.0 - t) * z0 + t * zb
                target = zb - z0
                pred = self.net(zt, t, lpb)
                loss = torch.mean((pred - target) ** 2)
                opt.zero_grad()
                loss.backward()
                opt.step()
                last_loss = float(loss.detach())

        self.net.eval()
        return {"n_train": int(n), "z_dim": int(self.z_dim), "final_fm_loss": last_loss}

    def _standardize(self, X: np.ndarray) -> torch.Tensor:
        assert self.mu is not None and self.sd is not None
        return (torch.as_tensor(X, dtype=torch.float32) - self.mu) / self.sd

    @torch.no_grad()
    def score_vel_mid(self, X: np.ndarray, layer_pos: np.ndarray, n_probes: int = 8) -> np.ndarray:
        """Antithetic velocity-matching residual at t=0.5 (fast, deterministic)."""
        assert self.net is not None
        z1 = self._standardize(X)
        lp = torch.as_tensor(layer_pos, dtype=torch.float32).view(-1, 1)
        gen = torch.Generator().manual_seed(self.seed + 17)
        t = torch.full((z1.shape[0], 1), 0.5, dtype=torch.float32)
        acc = torch.zeros(z1.shape[0], dtype=torch.float32)
        for _ in range(n_probes):
            z0 = torch.randn((1, self.z_dim), generator=gen).expand_as(z1)
            for sign in (1.0, -1.0):
                z0s = sign * z0
                zt = 0.5 * z0s + 0.5 * z1
                pred = self.net(zt, t, lp)
                acc += torch.mean((pred - (z1 - z0s)) ** 2, dim=-1)
        return (acc / (2.0 * n_probes)).numpy()

    def score_cnf_nll(self, X: np.ndarray, layer_pos: np.ndarray, n_steps: int = 12) -> np.ndarray:
        """Midpoint reverse-ODE CNF negative log-density -log p(z1 | layer_pos)."""
        assert self.net is not None
        z = self._standardize(X)
        lp = torch.as_tensor(layer_pos, dtype=torch.float32).view(-1, 1)
        dt = -1.0 / n_steps
        log_det = torch.zeros(z.shape[0], dtype=torch.float32)

        for step in range(n_steps):
            t_cur = 1.0 + step * dt
            t_mid = t_cur + 0.5 * dt
            t_cur_t = torch.full((z.shape[0], 1), t_cur, dtype=torch.float32)
            t_mid_t = torch.full((z.shape[0], 1), t_mid, dtype=torch.float32)

            with torch.no_grad():
                k1 = self.net(z, t_cur_t, lp)
                z_mid = z + 0.5 * dt * k1

            def v_mid(z_in):
                return self.net(z_in, t_mid_t, lp)

            div_mid = exact_divergence(v_mid, z_mid)
            with torch.no_grad():
                k2 = self.net(z_mid, t_mid_t, lp)
                z = z + dt * k2
                log_det = log_det + div_mid * (-dt)

        log_p0 = -0.5 * (
            torch.sum(z ** 2, dim=-1) + self.z_dim * math.log(2.0 * math.pi)
        )
        nll = -log_p0 + log_det
        return nll.detach().numpy()


class MahalanobisBaseline:
    """Matched-feature regularized Mahalanobis one-class baseline."""

    def __init__(self, reg: float = 1e-3):
        self.reg = reg
        self.mu: Optional[np.ndarray] = None
        self.inv_cov: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> None:
        self.mu = X.mean(axis=0)
        xc = X - self.mu
        cov = (xc.T @ xc) / max(len(X) - 1, 1) + self.reg * np.eye(X.shape[1])
        self.inv_cov = np.linalg.inv(cov)

    def score(self, X: np.ndarray) -> np.ndarray:
        assert self.mu is not None and self.inv_cov is not None
        xc = X - self.mu
        return np.einsum("ij,jk,ik->i", xc, self.inv_cov, xc)


class AutoencoderBaseline:
    """Matched-feature MLP Autoencoder one-class baseline."""

    def __init__(self, z_dim: int, bottleneck: int = 4, seed: int = 2051202):
        self.z_dim = z_dim
        self.bottleneck = bottleneck
        self.seed = seed
        self.mu: Optional[torch.Tensor] = None
        self.sd: Optional[torch.Tensor] = None
        self.net: Optional[nn.Module] = None

    def fit(self, X: np.ndarray, epochs: int = 100, lr: float = 3e-3) -> None:
        torch.manual_seed(self.seed)
        x = torch.as_tensor(X, dtype=torch.float32)
        self.mu = x.mean(dim=0)
        self.sd = x.std(dim=0, unbiased=False).clamp_min(1e-4)
        z = (x - self.mu) / self.sd
        self.net = nn.Sequential(
            nn.Linear(self.z_dim, 32),
            nn.SiLU(),
            nn.Linear(32, self.bottleneck),
            nn.SiLU(),
            nn.Linear(self.bottleneck, 32),
            nn.SiLU(),
            nn.Linear(32, self.z_dim),
        )
        opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-4)
        self.net.train()
        for _ in range(epochs):
            loss = torch.mean((self.net(z) - z) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
        self.net.eval()

    @torch.no_grad()
    def score(self, X: np.ndarray) -> np.ndarray:
        assert self.net is not None and self.mu is not None and self.sd is not None
        z = (torch.as_tensor(X, dtype=torch.float32) - self.mu) / self.sd
        return torch.mean((self.net(z) - z) ** 2, dim=-1).numpy()


def _obs10_to_signed11(obs10: np.ndarray) -> np.ndarray:
    """Fallback converter from legacy 10-dim obs_features to 11-dim signed format."""
    arr = np.asarray(obs10, dtype=np.float32)
    m_pre = arr[..., 0:1]
    dm_a = arr[..., 1:2]
    dm_m = arr[..., 2:3]
    m_pa = m_pre + dm_a
    m_pm = m_pa + dm_m
    opp = arr[..., 3:4]
    net_gain = arr[..., 4:5]
    a_norm = arr[..., 5:6]
    m_norm = arr[..., 6:7]
    cos_am = arr[..., 7:8]
    norm_ratio = arr[..., 8:9]
    return np.concatenate(
        [m_pre, dm_a, m_pa, dm_m, m_pm, a_norm, m_norm, cos_am, opp, net_gain, norm_ratio],
        axis=-1,
    )


def _extract_far_samples(
    records: Sequence[dict],
    layout: str,
    outcomes: Optional[Sequence[str]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[dict]]:
    """Collect per-request far-layer feature matrices [N_req, L_far, 10], signed [N_req, L_far, 11], and metadata."""
    feats, signed_feats, lpos, meta = [], [], [], []
    for rec in records:
        if not rec.get("eligible") or rec.get("layout") != layout or "traces" not in rec:
            continue
        if outcomes is not None and rec.get("outcome") not in outcomes:
            continue
        far = rec["far_layers"]
        n_far = len(far)
        for tr in rec["traces"]:
            arr = np.asarray([tr["obs_features"][j] for j in far], dtype=np.float32)
            if "obs_signed" in tr:
                s_arr = np.asarray([tr["obs_signed"][j] for j in far], dtype=np.float32)
            else:
                s_arr = _obs10_to_signed11(arr)
            pos = np.linspace(0.0, 1.0, n_far, dtype=np.float32)
            feats.append(arr)
            signed_feats.append(s_arr)
            lpos.append(pos)
            # Observable final top-2 margin (label-free)
            top2_m = tr.get("top2_margin")
            if top2_m is None:
                top2_m = float(abs(s_arr[-1, 4]))
            meta.append({
                "outcome": rec["outcome"],
                "choice": tr["choice"],
                "side": tr["side"],
                "top2_margin": float(top2_m),
            })
    if not feats:
        return (
            np.zeros((0, 1, 10), dtype=np.float32),
            np.zeros((0, 1, 11), dtype=np.float32),
            np.zeros((0, 1), dtype=np.float32),
            [],
        )
    return np.stack(feats, axis=0), np.stack(signed_feats, axis=0), np.stack(lpos, axis=0), meta


def run_transfer_a_cross_layout(
    trajectory_records: Sequence[dict],
    seed: int = 2051201,
) -> Tuple[dict, Optional[FeedbackFlowModel]]:
    """Transfer A: Train strictly on healthy `wide` (both_correct), test zero-shot on `back`.

    Evaluates:
      - Marginal FeedbackFlow (`feedback_flow_vel_mid`, `feedback_flow_cnf_nll`)
      - Direction 3 Conditional Attention-MLP Transition Flow (`cond_flow_mlp_vel_mid`,
        `cond_flow_attn_vel_mid`, `cond_flow_joint_vel_mid`, `cond_flow_mlp_cnf_nll`, `cond_flow_joint_cnf_nll`)
      - Mandatory Strong Baselines (`logit_margin_final`, `logit_margin_early_far`)
      - Matched-feature baselines (`mahalanobis`, `autoencoder`, `mlp_attn_ratio_rule`)
      - Early-Warning band (`far[:split]`) comparison to verify whether Flow warns earlier than logit margin.
    """
    families = sorted({r["meta"]["family"] for r in trajectory_records})
    mid = len(families) // 2
    train_ids = families[: max(1, mid * 3 // 4)]
    cal_ids = families[len(train_ids) : mid]

    def subset(ids):
        return [r for r in trajectory_records if r["meta"]["family"] in ids]

    X_cal, S_cal, P_cal, _ = _extract_far_samples(subset(cal_ids), "wide", ("both_correct",))
    X_tr_seq, S_tr_seq, P_tr_seq, _ = _extract_far_samples(subset(train_ids), "wide", outcomes=("both_correct",))
    X_te_seq, S_te_seq, P_te_seq, meta_te = _extract_far_samples(subset(families[mid:]), "back")

    if len(X_tr_seq) < 4 or len(X_te_seq) < 4:
        return {"status": "insufficient_samples", "n_train_req": int(len(X_tr_seq)), "n_test_req": int(len(X_te_seq))}, None

    n_tr, n_far, d_feat = X_tr_seq.shape
    d_signed = S_tr_seq.shape[2]
    X_tr_flat = X_tr_seq.reshape(-1, d_feat)
    S_tr_flat = S_tr_seq.reshape(-1, d_signed)
    P_tr_flat = P_tr_seq.reshape(-1)

    flow = FeedbackFlowModel(z_dim=d_feat, hidden=96, seed=seed)
    train_info = flow.fit(X_tr_flat, P_tr_flat)

    cond_flow = ConditionalFeedbackFlowModel(hidden=96, seed=seed + 500)
    cond_train_info = cond_flow.fit(S_tr_flat, P_tr_flat)
    flow.cond_flow = cond_flow

    maha = MahalanobisBaseline()
    maha.fit(X_tr_flat)

    ae = AutoencoderBaseline(z_dim=d_feat, bottleneck=4, seed=seed + 1)
    ae.fit(X_tr_flat)

    # Evaluate on Back: positive (anomaly=1) = hijacked (both_late / both_early / choice==foil)
    n_te = X_te_seq.shape[0]
    X_te_flat = X_te_seq.reshape(-1, d_feat)
    S_te_flat = S_te_seq.reshape(-1, d_signed)
    P_te_flat = P_te_seq.reshape(-1)

    s_vel_layer = flow.score_vel_mid(X_te_flat, P_te_flat).reshape(n_te, n_far)
    s_cnf_layer = flow.score_cnf_nll(X_te_flat, P_te_flat).reshape(n_te, n_far)
    c_vel_dict = cond_flow.score_vel_mid(S_te_flat, P_te_flat)
    c_nll_dict = cond_flow.score_cnf_nll(S_te_flat, P_te_flat)

    c_attn_layer = c_vel_dict["attn_err"].reshape(n_te, n_far)
    c_mlp_layer = c_vel_dict["mlp_err"].reshape(n_te, n_far)
    c_joint_layer = c_vel_dict["joint_err"].reshape(n_te, n_far)
    c_mlp_nll_layer = c_nll_dict["mlp_nll"].reshape(n_te, n_far)
    c_joint_nll_layer = c_nll_dict["joint_nll"].reshape(n_te, n_far)

    s_vel = s_vel_layer.mean(axis=1)
    s_cnf = s_cnf_layer.mean(axis=1)
    s_maha = maha.score(X_te_flat).reshape(n_te, n_far).mean(axis=1)
    s_ae = ae.score(X_te_flat).reshape(n_te, n_far).mean(axis=1)
    s_rule = (X_te_seq[:, :, 8] * np.clip(X_te_seq[:, :, 3], 0.0, None)).mean(axis=1)

    # Mandatory strong baselines: negative candidate logit margin (smaller margin -> higher error risk)
    s_margin_final = -np.asarray([m["top2_margin"] for m in meta_te], dtype=np.float64)
    s_margin_early = -np.abs(S_te_seq[:, 0, 0]).astype(np.float64)

    # Calibrate healthy p90 thresholds on independent calibration families (wide both_correct)
    tau_p90 = None
    cond_tau_p90 = None
    k_early = max(1, n_far // 2)
    if len(X_cal) and n_far >= 2:
        sc_cal = flow.score_vel_mid(
            X_cal[:, :k_early].reshape(-1, d_feat),
            P_cal[:, :k_early].reshape(-1),
        )
        tau_p90 = float(np.quantile(sc_cal.reshape(-1, k_early).mean(1), 0.90))
        sc_cond_cal = cond_flow.score_vel_mid(
            S_cal[:, :k_early].reshape(-1, d_signed),
            P_cal[:, :k_early].reshape(-1),
        )["mlp_err"]
        cond_tau_p90 = float(np.quantile(sc_cond_cal.reshape(-1, k_early).mean(1), 0.90))

    keep = np.array([m["outcome"] in ("both_correct", "both_late", "both_early") for m in meta_te[::2]])
    y_pair_hijack = np.array([m["outcome"] != "both_correct" for m in meta_te[::2]], int)[keep]
    y_req_error = np.asarray([1 if m["choice"] != "correct" else 0 for m in meta_te], dtype=np.int64)

    full_scores = (
        ("feedback_flow_vel_mid", s_vel),
        ("feedback_flow_cnf_nll", s_cnf),
        ("cond_flow_mlp_vel_mid", c_mlp_layer.mean(axis=1)),
        ("cond_flow_attn_vel_mid", c_attn_layer.mean(axis=1)),
        ("cond_flow_joint_vel_mid", c_joint_layer.mean(axis=1)),
        ("cond_flow_mlp_cnf_nll", c_mlp_nll_layer.mean(axis=1)),
        ("cond_flow_joint_cnf_nll", c_joint_nll_layer.mean(axis=1)),
        ("logit_margin_final", s_margin_final),
        ("logit_margin_early_far", s_margin_early),
        ("mahalanobis", s_maha),
        ("autoencoder", s_ae),
        ("mlp_attn_ratio_rule", s_rule),
    )

    early_scores = (
        ("feedback_flow_vel_mid_early", s_vel_layer[:, :k_early].mean(axis=1)),
        ("cond_flow_mlp_vel_mid_early", c_mlp_layer[:, :k_early].mean(axis=1)),
        ("cond_flow_joint_vel_mid_early", c_joint_layer[:, :k_early].mean(axis=1)),
        ("logit_margin_early_far", s_margin_early),
    )

    def _pack_metrics(y: np.ndarray, score_items, paired: bool = False) -> dict:
        out = {}
        for name, sc in score_items:
            if paired:
                sc = sc.reshape(-1, 2).mean(1)[keep]
            out[name] = {
                "auroc": _auroc(y, sc),
                "auprc": _auprc(y, sc),
                "tpr_at_10fpr": _tpr_at_fpr(y, sc, 0.10),
                "mean_pos": float(np.mean(sc[y == 1])) if np.any(y == 1) else float("nan"),
                "mean_neg": float(np.mean(sc[y == 0])) if np.any(y == 0) else float("nan"),
            }
        return out

    result = {
        "status": "ok",
        "train_info": train_info,
        "cond_train_info": cond_train_info,
        "train_ids": train_ids,
        "calibration_ids": cal_ids,
        "test_ids": families[mid:],
        "n_cal_req": len(X_cal),
        "n_test_pairs_scored": int(keep.sum()),
        "n_train_req": int(n_tr),
        "n_test_req": int(n_te),
        "n_test_hijack": int(np.sum(y_pair_hijack == 1)),
        "n_test_req_error": int(np.sum(y_req_error == 1)),
        "healthy_tau_p90": tau_p90,
        "healthy_cond_tau_p90": cond_tau_p90,
        "pair_hijack_metrics": _pack_metrics(y_pair_hijack, full_scores, paired=True),
        "request_error_metrics": _pack_metrics(y_req_error, full_scores, paired=False),
        "early_warning_pair_hijack_metrics": _pack_metrics(y_pair_hijack, early_scores, paired=True),
        "early_warning_request_error_metrics": _pack_metrics(y_req_error, early_scores, paired=False),
    }
    return result, flow


def run_transfer_b_causal_sensitivity(
    hypothesis_records: Sequence[dict],
    flow: Optional[FeedbackFlowModel],
) -> dict:
    """Rescore each intervention using the same fitted marginal & conditional flow models."""
    arm_names = ("base", "push_same", "push_same_lockA", "push_same_lockM", "zero_D", "push_cross")
    buckets: Dict[str, List[float]] = {k: [] for k in arm_names}
    scores: Dict[str, List[float]] = {k: [] for k in arm_names}
    cond_scores: Dict[str, List[float]] = {k: [] for k in arm_names}
    ratios: Dict[str, List[float]] = {k: [] for k in arm_names}

    cond_flow = getattr(flow, "cond_flow", None) if flow is not None else None
    has_cond = isinstance(cond_flow, ConditionalFeedbackFlowModel)

    for rec in hypothesis_records:
        if not rec.get("eligible") or "hypotheses" not in rec:
            continue
        for side_rec in rec["hypotheses"]:
            arms = side_rec["arms"]
            for k in arm_names:
                if k not in arms:
                    continue
                a = arms[k]
                if flow is not None:
                    feat = np.array(a["obs_features"], np.float32)
                    pos = np.linspace(0, 1, len(feat), dtype=np.float32)
                    scores[k].append(float(flow.score_vel_mid(feat, pos).mean()))
                    if has_cond:
                        s_feat = np.array(a["obs_signed"], np.float32) if "obs_signed" in a else _obs10_to_signed11(feat)
                        cond_scores[k].append(float(cond_flow.score_vel_mid(s_feat, pos)["mlp_err"].mean()))
                opp = 1.0 if (a["dD_far_a"] * a["dD_far_m"] < 0) else 0.0
                imbalance = opp * (abs(a["dD_far_m"]) - abs(a["dD_far_a"]))
                buckets[k].append(float(imbalance))
                ratios[k].append(float(a["m_norm"] / max(a["a_norm"], 1e-6)))

    summary = {}
    for k in arm_names:
        entry = {
            "n": len(buckets[k]),
            "flow_mean": float(np.mean(scores[k])) if scores[k] else None,
            "paired_flow_delta": float(np.mean(np.subtract(scores[k], scores["base"]))) if scores[k] else None,
            "mean_imbalance_energy": float(np.mean(buckets[k])) if buckets[k] else float("nan"),
            "mean_mlp_to_attn_norm": float(np.mean(ratios[k])) if ratios[k] else float("nan"),
        }
        if has_cond and cond_scores[k]:
            entry["cond_mlp_flow_mean"] = float(np.mean(cond_scores[k]))
            entry["paired_cond_mlp_delta"] = float(np.mean(np.subtract(cond_scores[k], cond_scores["base"])))
        summary[k] = entry
    return {"status": "ok", "flow_scored": flow is not None, "cond_flow_scored": has_cond, "arms": summary}


def run_transfer_c_flow_gated_steering(
    ctx,
    prepared_list: Sequence,
    p: int,
    flow: Optional[FeedbackFlowModel],
    tau: Optional[float],
    mlp_damp_gamma: float = 0.25,
    max_pairs_per_layout: int = 32,
    use_conditional: bool = True,
) -> dict:
    """Transfer C: Two-pass Flow-Gated MLP Damping on `back` and `wide`.

    Uses `ConditionalFeedbackFlowModel` (`mlp_err`) when attached and `use_conditional=True`,
    falling back to marginal `FeedbackFlowModel` (`vel_mid`).
    """
    from controlprobe.design import CELLS

    if ctx is None or flow is None:
        return {"status": "skipped_no_model_or_flow"}

    if tau is None:
        return {"status": "insufficient_calibration_or_layers"}
    from .trajectory import trace_sublayers

    cond_flow = getattr(flow, "cond_flow", None)
    use_cond = bool(use_conditional and isinstance(cond_flow, ConditionalFeedbackFlowModel))
    out = {}

    for layout in ("back", "wide"):
        n_pairs = 0
        counts = {"base": 0, "flow_gated": 0, "always_damp": 0, "rand_gated": 0}
        harm = {"flow_gated": 0, "always_damp": 0, "rand_gated": 0}
        rescue = {"flow_gated": 0, "always_damp": 0, "rand_gated": 0}
        trigger_flags: List[int] = []
        pair_cache = []
        cases = []

        for cell in CELLS:
            for prepared in prepared_list:
                cut, data = prepared[0], prepared[1]
                if n_pairs >= max_pairs_per_layout:
                    break
                ab = data[(layout, *cell)]
                ctx.start(ab[0][1], cut)
                pair = observe(ctx, ab, p)
                if not eligible(pair):
                    continue
                n_pairs += 1
                far = locations(pair[0])["far"]
                split = max(1, len(far) // 2)
                mon_layers = far[:split]
                act_layers = far[split:] if len(far) > split else far[-1:]

                def _eval_obs(obs, damp_layers: Sequence[int]) -> str:
                    obs.position()
                    with ExitStack() as stack:
                        for j in damp_layers:
                            def damp_m(mod, args, out):
                                return (out.float() * (1.0 - mlp_damp_gamma)).to(out.dtype)

                            stack.enter_context(hook(ctx.blocks[j].mlp, damp_m))
                        y = obs.step(output_attentions=False).logits[0, -1]
                    score(ctx, y, obs.pair)
                    res = complete(ctx, obs.task, obs.pre, y)
                    return res["choice"]

                # Compute first-pass Flow score on monitor band (label-free)
                obs_triggers = []
                for side, obs in enumerate(pair):
                    tr = trace_sublayers(obs, side)
                    lpos = np.linspace(0, 1, len(far), dtype=np.float32)[:split]
                    if use_cond and "obs_signed" in tr:
                        s_feats = np.asarray([tr["obs_signed"][j] for j in mon_layers], dtype=np.float32)
                        sc = float(np.mean(cond_flow.score_vel_mid(s_feats, lpos)["mlp_err"]))
                    else:
                        feats = np.asarray([tr["obs_features"][j] for j in mon_layers], dtype=np.float32)
                        sc = float(np.mean(flow.score_vel_mid(feats, lpos)))
                    trig = int(sc > tau)
                    obs_triggers.append(trig)
                    trigger_flags.append(trig)

                base_c = [pair[0].r["choice"], pair[1].r["choice"]]
                fg_c = [_eval_obs(pair[k], act_layers if obs_triggers[k] else ()) for k in (0, 1)]
                ad_c = [_eval_obs(pair[k], act_layers) for k in (0, 1)]
                pair_cache.append((base_c, fg_c, ad_c, obs_triggers))
                cases.append(dict(family=ab[0][0]["family"], cell=cell, triggers=obs_triggers,
                                  base=base_c, gated=fg_c, always=ad_c))

        # Matched-rate random gate control (deterministic)
        rng = np.random.default_rng(2051299)
        trig_rate = float(np.mean(trigger_flags)) if trigger_flags else 0.0
        flags = iter(rng.permutation(trigger_flags))
        for case, (base_c, fg_c, ad_c, _) in zip(cases, pair_cache):
            b_ok = int(base_c == ["correct", "correct"])
            f_ok = int(fg_c == ["correct", "correct"])
            a_ok = int(ad_c == ["correct", "correct"])
            r_c = [ad_c[k] if next(flags) else base_c[k] for k in (0, 1)]
            case["random"] = r_c
            r_ok = int(r_c == ["correct", "correct"])

            counts["base"] += b_ok
            counts["flow_gated"] += f_ok
            counts["always_damp"] += a_ok
            counts["rand_gated"] += r_ok
            for name, ok in (("flow_gated", f_ok), ("always_damp", a_ok), ("rand_gated", r_ok)):
                if b_ok == 1 and ok == 0:
                    harm[name] += 1
                if b_ok == 0 and ok == 1:
                    rescue[name] += 1

        out[layout] = {
            "cases": cases,
            "n_pairs": n_pairs,
            "trigger_rate": trig_rate,
            "n_triggers_per_gate": sum(trigger_flags),
            "mlp_damp_gamma": mlp_damp_gamma,
            "both_correct": counts,
            "rescue": rescue,
            "harm": harm,
        }
    return {"status": "ok", "tau": tau, "scorer": "cond_flow_mlp" if use_cond else "marginal_flow", "layouts": out}
