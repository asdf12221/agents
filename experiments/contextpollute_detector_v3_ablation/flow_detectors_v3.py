"""HistoFlow v3 Principled Detector Modules (Zero Dataset Tricks, Pure One-Class).

Implements all 4 detector/calibration upgrades cleanly and modularly:
  - R2-2 (Conditional Copula Flow): Rank-Gauss marginal transform (Empirical CDF -> Phi^-1)
    fitted strictly on clean training events before Flow Matching.
  - R2-3 (Mondrian Conformal Calibration): Event-type stratified conformal p-value calibration,
    eliminating cross-role variance bias (e.g., long tool_response vs short tool_call).
  - R2-4 (Denoising Pullback Distance): Integrates lightly-noised x_{t0} back to t=1 along
    v_theta(., c, t) to measure manifold reconstruction distance ||b - b_hat(c)|| and
    dual-temporal divergence ||b_hat(c_curr) - b_hat(c_orig)||.
  - R1-2 (Causal Sequence Transition Flow): Lightweight causal self-attention over preceding
    trajectory events (b_1, ..., b_{i-1}) producing history state h_{i-1} so the flow models
    Markov transition density p(b_i | h_{i-1}, c).
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# R2-2: Rank-Gauss (Empirical Copula Marginal Normalizer)
# ---------------------------------------------------------------------------
class RankGaussTransform:
    """Maps each marginal coordinate via clean empirical CDF -> standard normal quantile."""

    def __init__(self, eps: float = 1e-4) -> None:
        self.eps = float(eps)
        self._sorted_cols: List[np.ndarray] = []

    def fit(self, X: np.ndarray) -> "RankGaussTransform":
        self._sorted_cols = [np.sort(X[:, j].astype(np.float64)) for j in range(X.shape[1])]
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        n, d = X.shape
        out = np.zeros((n, d), dtype=np.float32)
        for j in range(d):
            ref = self._sorted_cols[j]
            m = len(ref)
            lo = np.searchsorted(ref, X[:, j], side="left")
            hi = np.searchsorted(ref, X[:, j], side="right")
            u = (0.5 * (lo + hi) + 0.5) / (m + 1.0)
            u = np.clip(u, self.eps, 1.0 - self.eps)
            # Fast, exact inverse normal CDF via erfinv in torch
            u_t = torch.from_numpy(u)
            z_t = math.sqrt(2.0) * torch.erfinv(2.0 * u_t - 1.0)
            out[:, j] = z_t.numpy().astype(np.float32)
        return out


# ---------------------------------------------------------------------------
# R2-3: Mondrian (Role-Stratified) Conformal Calibration & Fisher Fusion
# ---------------------------------------------------------------------------
def global_conformal_pvalues(scores: np.ndarray, cal_scores: np.ndarray) -> np.ndarray:
    ref = np.sort(cal_scores.astype(np.float32))
    idx = np.searchsorted(ref, scores.astype(np.float32), side="left")
    return ((1.0 + (len(ref) - idx)) / (len(ref) + 1.0)).astype(np.float32)


def mondrian_conformal_pvalues(
    scores: np.ndarray,
    event_types: Sequence[str],
    cal_scores: np.ndarray,
    cal_event_types: Sequence[str],
    min_group_size: int = 15,
) -> np.ndarray:
    """R2-3: Stratified conformal p-values per event_type (falls back to global if group tiny)."""
    global_ref = np.sort(cal_scores.astype(np.float32))
    groups: Dict[str, List[float]] = defaultdict(list)
    for sc, et in zip(cal_scores, cal_event_types):
        groups[str(et)].append(float(sc))
    group_refs = {k: np.sort(np.array(v, dtype=np.float32)) for k, v in groups.items() if len(v) >= min_group_size}

    pvals = np.zeros(len(scores), dtype=np.float32)
    for i, (sc, et) in enumerate(zip(scores, event_types)):
        ref = group_refs.get(str(et), global_ref)
        idx = int(np.searchsorted(ref, float(sc), side="left"))
        pvals[i] = float((1.0 + (len(ref) - idx)) / (len(ref) + 1.0))
    return pvals


def score_from_pvalues(pvals: np.ndarray) -> np.ndarray:
    return (-2.0 * np.log(np.clip(pvals.astype(np.float64), 1e-8, 1.0))).astype(np.float32)


def fisher_fuse_pvalues(pval_list: Sequence[np.ndarray]) -> np.ndarray:
    total = np.zeros_like(pval_list[0], dtype=np.float64)
    for pv in pval_list:
        total += -2.0 * np.log(np.clip(pv.astype(np.float64), 1e-8, 1.0))
    return total.astype(np.float32)


# ---------------------------------------------------------------------------
# R1-2: Causal Trajectory Sequence Encoder (Strictly Causal h_{<i})
# ---------------------------------------------------------------------------
class _CausalSeqContextNet(nn.Module):
    """Lightweight 1-layer causal self-attention producing h_{i-1} from (b_0..b_{i-1})."""

    def __init__(self, b_dim: int, d_model: int = 48, n_heads: int = 4) -> None:
        super().__init__()
        self.in_proj = nn.Linear(b_dim, d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.norm2 = nn.LayerNorm(d_model)
        self.bos = nn.Parameter(torch.zeros(1, 1, d_model))

    def forward_trajectories(self, b_seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """b_seq: [B, T, b_dim], mask: [B, T] (True where valid). Returns h_{<i}: [B, T, d_model]."""
        B, T, _ = b_seq.shape
        x = self.in_proj(b_seq)  # [B, T, D]
        # Shift right by 1 with learned BOS so position i ONLY sees b_0 .. b_{i-1} (strictly causal!)
        bos_exp = self.bos.expand(B, 1, -1)
        x_shifted = torch.cat([bos_exp, x[:, :-1, :]], dim=1)  # [B, T, D]
        causal_mask = torch.triu(torch.ones((T, T), device=b_seq.device, dtype=torch.bool), diagonal=1)
        attn_out, _ = self.attn(x_shifted, x_shifted, x_shifted, attn_mask=causal_mask, need_weights=False)
        h = self.norm1(x_shifted + attn_out)
        h = self.norm2(h + self.ff(h))
        return h * mask.unsqueeze(-1).float()


def _group_indices_by_traj(traj_keys: Sequence[str]) -> List[List[int]]:
    groups: Dict[str, List[int]] = {}
    for idx, tk in enumerate(traj_keys):
        groups.setdefault(str(tk), []).append(idx)
    return list(groups.values())


# ---------------------------------------------------------------------------
# Unified FlowCAD v3 (Supports Copula R2-2, Pullback R2-4, Causal Seq R1-2)
# ---------------------------------------------------------------------------
class _VelNet(nn.Module):
    def __init__(self, b_dim: int, c_dim: int, ctx_h: int = 48, vel_h: int = 96) -> None:
        super().__init__()
        self.ctx_enc = nn.Sequential(nn.Linear(c_dim, ctx_h), nn.SiLU(), nn.Linear(ctx_h, ctx_h), nn.SiLU())
        self.vel = nn.Sequential(
            nn.Linear(b_dim + ctx_h + 1, vel_h), nn.SiLU(),
            nn.Linear(vel_h, vel_h), nn.SiLU(),
            nn.Linear(vel_h, vel_h), nn.SiLU(),
            nn.Linear(vel_h, b_dim),
        )

    def encode_ctx(self, c: torch.Tensor) -> torch.Tensor:
        return self.ctx_enc(c)

    def forward_with_ctx(self, x_t: torch.Tensor, c_emb: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.vel(torch.cat([x_t, c_emb, t], dim=-1))


class UnifiedFlowDetectorV3:
    """Supports standard FlowCAD, Copula Rank-Gauss (R2-2), Pullback (R2-4), and Causal Seq (R1-2)."""

    def __init__(
        self,
        b_dim: int,
        c_dim: int,
        *,
        use_copula: bool = False,
        use_causal_seq: bool = False,
        seq_dim: int = 48,
        epochs: int = 140,
        batch_size: int = 128,
        lr: float = 1e-3,
        seed: int = 42,
        device: str = "cpu",
    ) -> None:
        self.b_dim = int(b_dim)
        self.c_dim = int(c_dim)
        self.use_copula = bool(use_copula)
        self.use_causal_seq = bool(use_causal_seq)
        self.seq_dim = int(seq_dim) if use_causal_seq else 0
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.seed = int(seed)
        self.device = torch.device(device)

        torch.manual_seed(self.seed)
        self.copula = RankGaussTransform() if self.use_copula else None
        self.seq_enc = _CausalSeqContextNet(b_dim, d_model=seq_dim).to(self.device) if self.use_causal_seq else None
        self.net = _VelNet(b_dim, c_dim + self.seq_dim).to(self.device)

        self.b_mean = self.b_std = self.c_mean = self.c_std = self.mad_scale = None

    def _fit_norm(self, b: np.ndarray, c: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.copula is not None:
            b_n = self.copula.fit(b).transform(b)
            self.b_mean = np.zeros((1, b.shape[1]), dtype=np.float32)
            self.b_std = np.ones((1, b.shape[1]), dtype=np.float32)
        else:
            self.b_mean = b.mean(axis=0, keepdims=True).astype(np.float32)
            self.b_std = np.maximum(b.std(axis=0, keepdims=True), 1e-4).astype(np.float32)
            b_n = (b - self.b_mean) / self.b_std
        self.c_mean = c.mean(axis=0, keepdims=True).astype(np.float32)
        self.c_std = np.maximum(c.std(axis=0, keepdims=True), 1e-4).astype(np.float32)
        c_n = (c - self.c_mean) / self.c_std
        med = np.median(b_n, axis=0)
        self.mad_scale = np.maximum(np.median(np.abs(b_n - med), axis=0), 1e-2).astype(np.float32)
        return b_n.astype(np.float32), c_n.astype(np.float32)

    def _apply_norm(self, b: np.ndarray, c: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        b_n = self.copula.transform(b) if self.copula is not None else ((b - self.b_mean) / self.b_std)
        c_n = (c - self.c_mean) / self.c_std
        return b_n.astype(np.float32), c_n.astype(np.float32)

    def _encode_causal_history(self, b_n: np.ndarray, traj_keys: Sequence[str], train_mode: bool) -> torch.Tensor:
        """Compute strictly causal history embedding h_{<i} for every event i."""
        assert self.seq_enc is not None
        groups = _group_indices_by_traj(traj_keys)
        max_len = max(len(g) for g in groups)
        B = len(groups)
        b_pad = np.zeros((B, max_len, self.b_dim), dtype=np.float32)
        m_pad = np.zeros((B, max_len), dtype=bool)
        for bi, g in enumerate(groups):
            b_pad[bi, : len(g)] = b_n[g]
            m_pad[bi, : len(g)] = True

        b_t = torch.from_numpy(b_pad).to(self.device)
        m_t = torch.from_numpy(m_pad).to(self.device)
        if train_mode:
            h_seq = self.seq_enc.forward_trajectories(b_t, m_t)
        else:
            with torch.no_grad():
                h_seq = self.seq_enc.forward_trajectories(b_t, m_t)

        h_out = torch.zeros((len(b_n), self.seq_dim), device=self.device, dtype=torch.float32)
        for bi, g in enumerate(groups):
            h_out[g] = h_seq[bi, : len(g)]
        return h_out

    def fit(
        self,
        b_clean: np.ndarray,
        c_origin: np.ndarray,
        c_current: np.ndarray,
        traj_keys: Sequence[str],
    ) -> None:
        torch.manual_seed(self.seed)
        c_all_raw = np.concatenate([c_origin, c_current], axis=0)
        b_n, _ = self._fit_norm(b_clean, c_all_raw)
        co_n = ((c_origin - self.c_mean) / self.c_std).astype(np.float32)
        cc_n = ((c_current - self.c_mean) / self.c_std).astype(np.float32)

        params = list(self.net.parameters()) + (list(self.seq_enc.parameters()) if self.seq_enc is not None else [])
        opt = torch.optim.Adam(params, lr=self.lr)
        rng = np.random.default_rng(self.seed)

        if not self.use_causal_seq:
            b_t = torch.from_numpy(np.concatenate([b_n, b_n], axis=0)).to(self.device)
            c_t = torch.from_numpy(np.concatenate([co_n, cc_n], axis=0)).to(self.device)
            n = b_t.shape[0]
            self.net.train()
            for _ in range(self.epochs):
                perm = rng.permutation(n)
                for s in range(0, n, self.batch_size):
                    idx = perm[s : s + self.batch_size]
                    bb, cc = b_t[idx], c_t[idx]
                    z = torch.randn_like(bb)
                    t = torch.rand((bb.shape[0], 1), device=self.device)
                    v_pred = self.net.forward_with_ctx((1.0 - t) * z + t * bb, self.net.encode_ctx(cc), t)
                    loss = ((v_pred - (bb - z)) ** 2).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            return

        # Causal Sequence Transition Flow training (batch by trajectories)
        groups = _group_indices_by_traj(traj_keys)
        self.net.train()
        self.seq_enc.train()
        traj_bs = 32
        for _ in range(self.epochs):
            perm = rng.permutation(len(groups))
            for s in range(0, len(groups), traj_bs):
                sub_g = [groups[i] for i in perm[s : s + traj_bs]]
                flat_idx = [idx for g in sub_g for idx in g]
                sub_keys = [traj_keys[idx] for idx in flat_idx]
                h_hist = self._encode_causal_history(b_n[flat_idx], sub_keys, train_mode=True)
                bb = torch.from_numpy(b_n[flat_idx]).to(self.device)
                co = torch.from_numpy(co_n[flat_idx]).to(self.device)
                cc = torch.from_numpy(cc_n[flat_idx]).to(self.device)

                bb2 = torch.cat([bb, bb], dim=0)
                c2 = torch.cat([torch.cat([co, h_hist], dim=-1), torch.cat([cc, h_hist], dim=-1)], dim=0)
                z = torch.randn_like(bb2)
                t = torch.rand((bb2.shape[0], 1), device=self.device)
                v_pred = self.net.forward_with_ctx((1.0 - t) * z + t * bb2, self.net.encode_ctx(c2), t)
                loss = ((v_pred - (bb2 - z)) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()

    @torch.no_grad()
    def _prep_eval_tensors(
        self, b: np.ndarray, c: np.ndarray, traj_keys: Sequence[str]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        self.net.eval()
        if self.seq_enc is not None:
            self.seq_enc.eval()
        b_n, c_n = self._apply_norm(b, c)
        b_t = torch.from_numpy(b_n).to(self.device)
        c_t = torch.from_numpy(c_n).to(self.device)
        if self.use_causal_seq:
            h_hist = self._encode_causal_history(b_n, traj_keys, train_mode=False)
            c_t = torch.cat([c_t, h_hist], dim=-1)
        return b_t, c_t

    @torch.no_grad()
    def score_residual(
        self,
        b: np.ndarray,
        c_origin: np.ndarray,
        c_current: np.ndarray,
        traj_keys: Sequence[str],
        *,
        w_origin: float = 0.20,
        w_current: float = 0.80,
        k_z: int = 16,
        k_t: int = 8,
        tau: float = 10.0,
    ) -> np.ndarray:
        def _single(c_mat: np.ndarray, seed: int) -> np.ndarray:
            b_t, c_t = self._prep_eval_tensors(b, c_mat, traj_keys)
            n, q = b_t.shape
            gen = torch.Generator(device=self.device)
            gen.manual_seed(seed)
            d_q = torch.from_numpy(self.mad_scale).to(self.device).view(1, 1, 1, q)
            out = torch.zeros((n,), device=self.device, dtype=torch.float32)
            for s in range(0, n, 256):
                e = min(n, s + 256)
                m = e - s
                bb, cc = b_t[s:e], c_t[s:e]
                c_emb = self.net.encode_ctx(cc)
                z = torch.randn((m, k_z, q), generator=gen, device=self.device)
                t = torch.rand((m, k_z, k_t, 1), generator=gen, device=self.device)
                bb_e = bb.view(m, 1, 1, q).expand(m, k_z, k_t, q)
                z_e = z.view(m, k_z, 1, q).expand(m, k_z, k_t, q)
                ce_e = c_emb.view(m, 1, 1, -1).expand(m, k_z, k_t, c_emb.shape[-1])
                x_t = (1.0 - t) * z_e + t * bb_e
                vp = self.net.forward_with_ctx(
                    x_t.reshape(-1, q), ce_e.reshape(-1, c_emb.shape[-1]), t.reshape(-1, 1)
                ).reshape(m, k_z, k_t, q)
                out[s:e] = torch.clamp(torch.abs(vp - (bb_e - z_e)) / d_q, max=tau).mean(dim=(1, 2)).sum(dim=-1)
            return out.cpu().numpy().astype(np.float32)

        return (w_origin * _single(c_origin, 101) + w_current * _single(c_current, 202)).astype(np.float32)

    @torch.no_grad()
    def score_pullback(
        self,
        b: np.ndarray,
        c_origin: np.ndarray,
        c_current: np.ndarray,
        traj_keys: Sequence[str],
        *,
        t0: float = 0.75,
        n_steps: int = 4,
        k_z: int = 12,
        tau: float = 10.0,
    ) -> np.ndarray:
        """R2-4: Denoising Pullback Distance ||b - b_hat(c_curr)|| + 0.25 * ||b_hat(c_curr) - b_hat(c_orig)||."""
        def _reconstruct(c_mat: np.ndarray, seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
            b_t, c_t = self._prep_eval_tensors(b, c_mat, traj_keys)
            n, q = b_t.shape
            gen = torch.Generator(device=self.device)
            gen.manual_seed(seed)
            b_hat = torch.zeros((n, q), device=self.device, dtype=torch.float32)
            dt = (1.0 - float(t0)) / float(n_steps)
            for s in range(0, n, 256):
                e = min(n, s + 256)
                m = e - s
                bb, cc = b_t[s:e], c_t[s:e]
                c_emb = self.net.encode_ctx(cc).view(m, 1, -1).expand(m, k_z, -1).reshape(m * k_z, -1)
                z = torch.randn((m, k_z, q), generator=gen, device=self.device)
                x = ((1.0 - float(t0)) * z + float(t0) * bb.view(m, 1, q)).reshape(m * k_z, q)
                t_cur = float(t0)
                for _ in range(n_steps):
                    t_vec = torch.full((m * k_z, 1), t_cur, device=self.device)
                    v1 = self.net.forward_with_ctx(x, c_emb, t_vec)
                    t_mid = torch.full((m * k_z, 1), t_cur + 0.5 * dt, device=self.device)
                    v2 = self.net.forward_with_ctx(x + 0.5 * dt * v1, c_emb, t_mid)
                    x = x + dt * v2
                    t_cur += dt
                b_hat[s:e] = x.reshape(m, k_z, q).mean(dim=1)
            return b_t, b_hat

        b_t, bh_c = _reconstruct(c_current, 303)
        _, bh_o = _reconstruct(c_origin, 404)
        d_q = torch.from_numpy(self.mad_scale).to(self.device).view(1, -1)
        dist_curr = torch.clamp(torch.abs(b_t - bh_c) / d_q, max=tau).sum(dim=-1)
        dist_div = torch.clamp(torch.abs(bh_c - bh_o) / d_q, max=tau).sum(dim=-1)
        return (dist_curr + 0.25 * dist_div).cpu().numpy().astype(np.float32)
