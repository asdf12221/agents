"""HistoFlow v4-Slim v2: Shift-Invariant Single-Model Pure White-Box Detector.

Key upgrades over v1 (2a56822) addressing OOD Clean-FPR inflation & Cross-Domain Transfer collapse:
  1. Peer-Centered Residual Flow (`peer_mode="delta"`):
     Models `b_tilde_i = b_n_i - med_{j != i}(b_n_j)` instead of concatenating raw high-dim
     `med_{-i}` into `ctx_enc`. Exact per-trajectory / cross-domain translation invariance with
     ZERO extra parameters and no high-dim condition overfitting on OOD seeds.
  2. Within-Trajectory Relative Peak Aggregation (`traj_agg="peak_margin"` / `"peak_z"`):
     Replaces raw `max_i s_i` with leave-one-out relative peak `max_i (s_i - med_{j != i} s_j)`
     (or MAD-normalized `peak_z`), cancelling trajectory-length and domain baseline drift so
     Split Conformal `CleanFPR` stays calibrated under OOD and cross-domain shift.
  3. Robust Scaling + Soft Clipping + AdamW/Cosine Regularization:
     Replaces mean/std with median/MAD scaling + soft clipping to prevent heavy-tailed OOD
     events from saturating the velocity MLP.
  4. Zero-Retrain Unsupervised Target-Clean Recalibration (`recalibrate_target_clean`):
     Optionally updates normalization stats & conformal calibration set from a small batch of
     unlabeled clean target trajectories (e.g., N=50) while keeping Flow weights 100% frozen.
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


def leave_one_out_median(b_n: np.ndarray, traj_keys: Sequence[str]) -> np.ndarray:
    """Parameter-free, bidirectional peer baseline: med_{-i} = median_{j != i}(b_j)."""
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


def compute_relative_event_scores(
    raw_scores: np.ndarray,
    traj_keys: Sequence[str],
    mode: str = "peak_margin",
    eps: float = 0.25,
) -> np.ndarray:
    """Transform raw event scores into within-trajectory shift-invariant scores.

    Modes:
      - "raw_max"    : unchanged raw scores `s_i`
      - "peak_margin": `s_i - median_{j != i}(s_j)` (cancels additive trajectory/domain shift)
      - "peak_z"     : `(s_i - median_{j != i}(s_j)) / (1.4826 * MAD_{j != i}(s_j) + eps)`
                       (cancels both additive shift and multiplicative scale shift)
    """
    s = np.asarray(raw_scores, dtype=np.float64)
    if mode == "raw_max":
        return s.astype(np.float32)

    out = np.zeros_like(s, dtype=np.float64)
    for g in group_indices_by_traj(traj_keys):
        m = len(g)
        vals = s[g]
        if m <= 1:
            out[g] = 0.0
            continue
        for local_i, global_i in enumerate(g):
            peers = np.delete(vals, local_i)
            med = float(np.median(peers))
            diff = float(vals[local_i]) - med
            if mode == "peak_margin":
                out[global_i] = diff
            elif mode == "peak_z":
                mad = float(np.median(np.abs(peers - med)))
                out[global_i] = diff / (1.4826 * mad + eps)
            else:
                raise ValueError(f"Unknown mode: {mode}")
    return out.astype(np.float32)


def aggregate_traj_scores(
    raw_scores: np.ndarray,
    traj_keys: Sequence[str],
    mode: str = "peak_margin",
    eps: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (per_event_rel_scores, per_traj_max_scores) in trajectory group order."""
    rel = compute_relative_event_scores(raw_scores, traj_keys, mode=mode, eps=eps)
    groups = group_indices_by_traj(traj_keys)
    traj_s = np.array([float(rel[g].max()) for g in groups], dtype=np.float64)
    return rel, traj_s


def _fit_robust_scaler(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Median + 1.4826*MAD scaling (falls back to std if MAD is degenerate)."""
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


class HistoFlowV4SlimV2:
    """Shift-Invariant Single-Model HistoFlow v4-Slim v2.

    peer_mode:
      - "none"      : Standard point flow on `b_n` conditioned on `c_n`
      - "delta"     : Peer-centered residual flow on `b_n - med_{-i}(b_n)` conditioned on `c_n`
      - "delta_noc" : Pure peer-centered residual flow on `b_n - med_{-i}(b_n)` with NO `c`
                      (maximally invariant across domains when query-context `c` shifts)
      - "concat"    : v1 behavior (concatenates `med_{-i}(b_n)` into `c`, kept for ablation)
    """

    def __init__(
        self,
        b_dim: int,
        c_dim: int = 0,
        *,
        peer_mode: str = "delta",
        robust_scale: bool = True,
        clip_limit: float = 8.0,
        ctx_h: int = 48,
        vel_h: int = 96,
        tau: float = 10.0,
        k_z: int = 16,
        k_t: int = 8,
        epochs: int = 140,
        batch_size: int = 128,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        seed: int = 42,
        device: str = "cpu",
    ) -> None:
        assert peer_mode in ("none", "delta", "delta_noc", "concat"), f"Invalid peer_mode: {peer_mode}"
        self.b_dim = int(b_dim)
        self.peer_mode = str(peer_mode)
        self.raw_c_dim = 0 if self.peer_mode == "delta_noc" else int(c_dim)
        self.total_c_dim = self.raw_c_dim + (self.b_dim if self.peer_mode == "concat" else 0)
        self.robust_scale = bool(robust_scale)
        self.clip_limit = float(clip_limit)
        self.tau = float(tau)
        self.k_z = int(k_z)
        self.k_t = int(k_t)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.seed = int(seed)
        self.device = torch.device(device)

        torch.manual_seed(self.seed)
        self.net = _SmoothVelNet(self.b_dim, self.total_c_dim, ctx_h=ctx_h, vel_h=vel_h).to(self.device)

        self.b_loc: Optional[np.ndarray] = None
        self.b_scale: Optional[np.ndarray] = None
        self.c_loc: Optional[np.ndarray] = None
        self.c_scale: Optional[np.ndarray] = None
        self.mad_scale: Optional[np.ndarray] = None
        self.cal_traj_scores: Dict[str, np.ndarray] = {}

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.net.parameters() if p.requires_grad)

    def _fit_scalers(self, b: np.ndarray, c: Optional[np.ndarray]) -> None:
        if self.robust_scale:
            self.b_loc, self.b_scale = _fit_robust_scaler(b)
        else:
            self.b_loc = b.mean(axis=0, keepdims=True).astype(np.float32)
            self.b_scale = np.maximum(b.std(axis=0, keepdims=True), 1e-4).astype(np.float32)

        if c is not None and self.raw_c_dim > 0:
            if self.robust_scale:
                self.c_loc, self.c_scale = _fit_robust_scaler(c)
            else:
                self.c_loc = c.mean(axis=0, keepdims=True).astype(np.float32)
                self.c_scale = np.maximum(c.std(axis=0, keepdims=True), 1e-4).astype(np.float32)

    def _transform(
        self, b: np.ndarray, c: Optional[np.ndarray], traj_keys: Sequence[str]
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        assert self.b_loc is not None and self.b_scale is not None
        b_n = ((b - self.b_loc) / self.b_scale).astype(np.float32)

        if self.peer_mode in ("delta", "delta_noc"):
            med_peer = leave_one_out_median(b_n, traj_keys)
            b_target = _soft_clip(b_n - med_peer, self.clip_limit)
        else:
            b_target = _soft_clip(b_n, self.clip_limit)

        parts: List[np.ndarray] = []
        if c is not None and self.raw_c_dim > 0:
            assert self.c_loc is not None and self.c_scale is not None
            c_n = _soft_clip((c - self.c_loc) / self.c_scale, self.clip_limit)
            parts.append(c_n)
        if self.peer_mode == "concat":
            parts.append(_soft_clip(leave_one_out_median(b_n, traj_keys), self.clip_limit))

        c_full = np.concatenate(parts, axis=1) if parts else None
        return b_target, c_full

    def fit(
        self,
        b_clean: np.ndarray,
        traj_keys: Sequence[str],
        c_clean: Optional[np.ndarray] = None,
    ) -> List[float]:
        torch.manual_seed(self.seed)
        self._fit_scalers(b_clean, c_clean)
        b_n, c_full = self._transform(b_clean, c_clean, traj_keys)

        med = np.median(b_n, axis=0)
        self.mad_scale = np.maximum(np.median(np.abs(b_n - med), axis=0), 1e-2).astype(np.float32)

        b_t = torch.from_numpy(b_n).to(self.device)
        c_t = torch.from_numpy(c_full).to(self.device) if c_full is not None else None
        n = b_t.shape[0]

        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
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
        """ODE-free MAD-normalized truncated velocity residual score + per-feature attribution."""
        assert self.mad_scale is not None
        self.net.eval()
        b_n, c_full = self._transform(b, c, traj_keys)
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

    def fit_conformal(
        self,
        cal_raw_scores: np.ndarray,
        cal_traj_keys: Sequence[str],
        modes: Sequence[str] = ("raw_max", "peak_margin", "peak_z"),
    ) -> Dict[str, np.ndarray]:
        self.cal_traj_scores = {}
        for m in modes:
            _, traj_s = aggregate_traj_scores(cal_raw_scores, cal_traj_keys, mode=m)
            self.cal_traj_scores[m] = traj_s
        return self.cal_traj_scores

    def conformal_pvalues(self, traj_scores: np.ndarray, mode: str = "peak_margin") -> np.ndarray:
        assert mode in self.cal_traj_scores, f"Mode '{mode}' not calibrated. Call fit_conformal() first."
        cal = self.cal_traj_scores[mode]
        n_cal = float(len(cal))
        return np.array(
            [(1.0 + float(np.sum(cal >= float(s)))) / (n_cal + 1.0) for s in traj_scores],
            dtype=np.float64,
        )

    def recalibrate_target_clean(
        self,
        b_tgt_clean: np.ndarray,
        tk_tgt_clean: Sequence[str],
        c_tgt_clean: Optional[np.ndarray] = None,
        *,
        update_scalers: bool = True,
        t_min: float = 0.70,
        t_max: float = 0.95,
    ) -> Dict[str, np.ndarray]:
        """Zero-retrain unsupervised adaptation using a small batch of clean target trajectories.

        Splits the target clean batch 50/50 by trajectory (first half updates robust scalers,
        second half computes out-of-sample Split Conformal scores) to avoid in-sample FPR bias,
        while keeping all Flow network weights 100% frozen.
        """
        groups = group_indices_by_traj(tk_tgt_clean)
        if update_scalers and len(groups) >= 4:
            mid = len(groups) // 2
            fit_idx = [i for g in groups[:mid] for i in g]
            cal_idx = [i for g in groups[mid:] for i in g]
            b_fit, tk_fit = b_tgt_clean[fit_idx], [tk_tgt_clean[i] for i in fit_idx]
            c_fit = c_tgt_clean[fit_idx] if c_tgt_clean is not None else None
            self._fit_scalers(b_fit, c_fit)
            b_n, _ = self._transform(b_fit, c_fit, tk_fit)
            med = np.median(b_n, axis=0)
            self.mad_scale = np.maximum(np.median(np.abs(b_n - med), axis=0), 1e-2).astype(np.float32)

            b_cal, tk_cal = b_tgt_clean[cal_idx], [tk_tgt_clean[i] for i in cal_idx]
            c_cal = c_tgt_clean[cal_idx] if c_tgt_clean is not None else None
            cal_sc, _ = self.score_with_attribution(b_cal, tk_cal, c=c_cal, t_min=t_min, t_max=t_max)
            return self.fit_conformal(cal_sc, tk_cal)

        cal_sc, _ = self.score_with_attribution(
            b_tgt_clean, tk_tgt_clean, c=c_tgt_clean, t_min=t_min, t_max=t_max
        )
        return self.fit_conformal(cal_sc, tk_tgt_clean)
