"""HistoFlow v4 Grand Synthesis Models (Zero Pollution Labels, Zero Dataset Tricks).

Orthogonally combines the proven winners from:
  - Route A (FM Math Upgrades 8_ALL):
      * Near-data time sampling t in [t_min, t_max] ([0.50, 0.95] or [0.70, 0.95])
      * Physical 3-Block Factorized Flow (Structural | LLM Dynamics & Physics | Semantic PCA)
      * Exact Conditional Log-Density via CNF Backward RK4 ODE + Exact Jacobian Trace
      * Parameter-free Split-Conformal Fisher Fusion across blocks & scoring heads
  - Route B (Detector v3 Winners):
      * R2-2: Conditional Copula Flow (Rank-Gauss empirical CDF -> Phi^-1 on clean train)
      * R1-2: Strictly Causal Sequence Transition Encoder h_{<i} over preceding events
      * Dual-View Unsupervised Z-Score Fusion (Point-Anomaly Copula-CNF + CausalSeq-CNF)
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# R2-2: Rank-Gauss Empirical Copula Marginal Normalizer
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
            u_t = torch.from_numpy(u)
            z_t = math.sqrt(2.0) * torch.erfinv(2.0 * u_t - 1.0)
            out[:, j] = z_t.numpy().astype(np.float32)
        return out


# ---------------------------------------------------------------------------
# Calibration & Parameter-Free Fusion Helpers
# ---------------------------------------------------------------------------
def conformal_pvalues(scores: np.ndarray, clean_cal_scores: np.ndarray) -> np.ndarray:
    """Exact split-conformal p-values: (1 + #{cal >= s}) / (n_cal + 1)."""
    ref = np.sort(clean_cal_scores.astype(np.float32))
    n_cal = len(ref)
    idx = np.searchsorted(ref, scores.astype(np.float32), side="left")
    return ((1.0 + (n_cal - idx)) / (n_cal + 1.0)).astype(np.float32)


def fisher_conformal_fusion(
    test_score_list: Sequence[np.ndarray],
    cal_score_list: Sequence[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """Parameter-free Fisher's combined probability statistic for both test and cal splits.

    Returns (fused_test, fused_cal), where higher = more anomalous.
    """
    assert len(test_score_list) == len(cal_score_list) and len(test_score_list) > 0
    tot_test = np.zeros_like(test_score_list[0], dtype=np.float64)
    tot_cal = np.zeros_like(cal_score_list[0], dtype=np.float64)
    for ts, cs in zip(test_score_list, cal_score_list):
        pt = np.clip(conformal_pvalues(ts, cs), 1e-8, 1.0)
        pc = np.clip(conformal_pvalues(cs, cs), 1e-8, 1.0)
        tot_test += -2.0 * np.log(pt)
        tot_cal += -2.0 * np.log(pc)
    return tot_test.astype(np.float32), tot_cal.astype(np.float32)


def zscore_fuse(
    test_a: np.ndarray,
    cal_a: np.ndarray,
    test_b: np.ndarray,
    cal_b: np.ndarray,
    w_a: float = 0.5,
) -> np.ndarray:
    """Zero-tuning unsupervised fusion: standardize each head on clean cal split, then average."""
    ma, sa = float(np.mean(cal_a)), max(float(np.std(cal_a)), 1e-4)
    mb, sb = float(np.mean(cal_b)), max(float(np.std(cal_b)), 1e-4)
    za = (test_a - ma) / sa
    zb = (test_b - mb) / sb
    return (float(w_a) * za + (1.0 - float(w_a)) * zb).astype(np.float32)


# ---------------------------------------------------------------------------
# R1-2: Strictly Causal Trajectory Sequence Encoder
# ---------------------------------------------------------------------------
class _CausalSeqContextNet(nn.Module):
    """Lightweight 1-layer causal self-attention producing h_{<i} from (b_0 .. b_{i-1})."""

    def __init__(self, in_dim: int, d_model: int = 48, n_heads: int = 4) -> None:
        super().__init__()
        self.in_proj = nn.Linear(in_dim, d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.norm2 = nn.LayerNorm(d_model)
        self.bos = nn.Parameter(torch.zeros(1, 1, d_model))

    def forward_trajectories(self, b_seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """b_seq: [B, T, in_dim], mask: [B, T] (True where valid). Returns h_{<i}: [B, T, d_model]."""
        B, T, _ = b_seq.shape
        x = self.in_proj(b_seq)
        bos_exp = self.bos.expand(B, 1, -1)
        x_shifted = torch.cat([bos_exp, x[:, :-1, :]], dim=1)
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
# Smooth C^inf SiLU Velocity Field MLP (Supports Exact CNF Jacobian Trace)
# ---------------------------------------------------------------------------
class _SmoothVelNet(nn.Module):
    def __init__(self, b_dim: int, c_dim: int, ctx_h: int = 48, vel_h: int = 96) -> None:
        super().__init__()
        self.ctx_enc = nn.Sequential(
            nn.Linear(c_dim, ctx_h),
            nn.SiLU(),
            nn.Linear(ctx_h, ctx_h),
            nn.SiLU(),
        )
        self.vel = nn.Sequential(
            nn.Linear(b_dim + ctx_h + 1, vel_h),
            nn.SiLU(),
            nn.Linear(vel_h, vel_h),
            nn.SiLU(),
            nn.Linear(vel_h, vel_h),
            nn.SiLU(),
            nn.Linear(vel_h, b_dim),
        )

    def encode_ctx(self, c: torch.Tensor) -> torch.Tensor:
        return self.ctx_enc(c)

    def forward_with_ctx(self, x_t: torch.Tensor, c_emb: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.vel(torch.cat([x_t, c_emb, t], dim=-1))


# ---------------------------------------------------------------------------
# Core Unified Conditional Flow Block v4
# ---------------------------------------------------------------------------
class FlowBlockV4:
    """Single conditional flow block supporting Copula (R2-2), CausalSeq (R1-2),
    near-data residual scoring (A), and exact CNF RK4 Jacobian-trace NLL (B2).
    """

    def __init__(
        self,
        b_dim: int,
        c_dim: int,
        *,
        seq_in_dim: Optional[int] = None,
        use_copula: bool = False,
        use_causal_seq: bool = False,
        seq_dim: int = 48,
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
        self.c_dim = int(c_dim)
        self.seq_in_dim = int(seq_in_dim) if seq_in_dim is not None else int(b_dim)
        self.use_copula = bool(use_copula)
        self.use_causal_seq = bool(use_causal_seq)
        self.seq_dim = int(seq_dim) if use_causal_seq else 0
        self.tau = float(tau)
        self.k_z = int(k_z)
        self.k_t = int(k_t)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.seed = int(seed)
        self.device = torch.device(device)

        torch.manual_seed(self.seed)
        self.copula = RankGaussTransform() if self.use_copula else None
        self.seq_copula = RankGaussTransform() if (self.use_causal_seq and self.use_copula) else None
        self.seq_enc = (
            _CausalSeqContextNet(self.seq_in_dim, d_model=seq_dim).to(self.device)
            if self.use_causal_seq
            else None
        )
        self.net = _SmoothVelNet(self.b_dim, self.c_dim + self.seq_dim).to(self.device)

        self.b_mean = self.b_std = None
        self.seq_mean = self.seq_std = None
        self.c_mean = self.c_std = None
        self.mad_scale = None

    def _fit_norm(
        self,
        b: np.ndarray,
        c_all: np.ndarray,
        b_seq_full: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        if self.copula is not None:
            b_n = self.copula.fit(b).transform(b)
            self.b_mean = np.zeros((1, b.shape[1]), dtype=np.float32)
            self.b_std = np.ones((1, b.shape[1]), dtype=np.float32)
        else:
            self.b_mean = b.mean(axis=0, keepdims=True).astype(np.float32)
            self.b_std = np.maximum(b.std(axis=0, keepdims=True), 1e-4).astype(np.float32)
            b_n = (b - self.b_mean) / self.b_std

        seq_n = None
        if self.use_causal_seq:
            src = b_seq_full if b_seq_full is not None else b
            if self.seq_copula is not None:
                seq_n = self.seq_copula.fit(src).transform(src)
                self.seq_mean = np.zeros((1, src.shape[1]), dtype=np.float32)
                self.seq_std = np.ones((1, src.shape[1]), dtype=np.float32)
            else:
                self.seq_mean = src.mean(axis=0, keepdims=True).astype(np.float32)
                self.seq_std = np.maximum(src.std(axis=0, keepdims=True), 1e-4).astype(np.float32)
                seq_n = (src - self.seq_mean) / self.seq_std

        self.c_mean = c_all.mean(axis=0, keepdims=True).astype(np.float32)
        self.c_std = np.maximum(c_all.std(axis=0, keepdims=True), 1e-4).astype(np.float32)
        med = np.median(b_n, axis=0)
        self.mad_scale = np.maximum(np.median(np.abs(b_n - med), axis=0), 1e-2).astype(np.float32)
        return b_n.astype(np.float32), (seq_n.astype(np.float32) if seq_n is not None else None)

    def _apply_norm(
        self,
        b: np.ndarray,
        c: np.ndarray,
        b_seq_full: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        b_n = self.copula.transform(b) if self.copula is not None else ((b - self.b_mean) / self.b_std)
        c_n = (c - self.c_mean) / self.c_std
        seq_n = None
        if self.use_causal_seq:
            src = b_seq_full if b_seq_full is not None else b
            seq_n = self.seq_copula.transform(src) if self.seq_copula is not None else ((src - self.seq_mean) / self.seq_std)
            seq_n = seq_n.astype(np.float32)
        return b_n.astype(np.float32), c_n.astype(np.float32), seq_n

    def _encode_causal_history(
        self, seq_n: np.ndarray, traj_keys: Sequence[str], train_mode: bool
    ) -> torch.Tensor:
        assert self.seq_enc is not None
        groups = _group_indices_by_traj(traj_keys)
        max_len = max(len(g) for g in groups)
        B = len(groups)
        pad = np.zeros((B, max_len, self.seq_in_dim), dtype=np.float32)
        mask = np.zeros((B, max_len), dtype=bool)
        for bi, g in enumerate(groups):
            pad[bi, : len(g)] = seq_n[g]
            mask[bi, : len(g)] = True

        x_t = torch.from_numpy(pad).to(self.device)
        m_t = torch.from_numpy(mask).to(self.device)
        if train_mode:
            h_seq = self.seq_enc.forward_trajectories(x_t, m_t)
        else:
            with torch.no_grad():
                h_seq = self.seq_enc.forward_trajectories(x_t, m_t)

        h_out = torch.zeros((len(seq_n), self.seq_dim), device=self.device, dtype=torch.float32)
        for bi, g in enumerate(groups):
            h_out[g] = h_seq[bi, : len(g)]
        return h_out

    def fit(
        self,
        b_clean: np.ndarray,
        c_origin: np.ndarray,
        c_current: np.ndarray,
        traj_keys: Sequence[str],
        b_seq_full: Optional[np.ndarray] = None,
    ) -> None:
        torch.manual_seed(self.seed)
        c_all_raw = np.concatenate([c_origin, c_current], axis=0)
        b_n, seq_n = self._fit_norm(b_clean, c_all_raw, b_seq_full=b_seq_full)
        co_n = ((c_origin - self.c_mean) / self.c_std).astype(np.float32)
        cc_n = ((c_current - self.c_mean) / self.c_std).astype(np.float32)

        params = list(self.net.parameters()) + (
            list(self.seq_enc.parameters()) if self.seq_enc is not None else []
        )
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
                    x_t = (1.0 - t) * z + t * bb
                    v_pred = self.net.forward_with_ctx(x_t, self.net.encode_ctx(cc), t)
                    loss = ((v_pred - (bb - z)) ** 2).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
        else:
            assert seq_n is not None
            groups = _group_indices_by_traj(traj_keys)
            n_g = len(groups)
            b_all_t = torch.from_numpy(b_n).to(self.device)
            co_all_t = torch.from_numpy(co_n).to(self.device)
            cc_all_t = torch.from_numpy(cc_n).to(self.device)
            self.net.train()
            assert self.seq_enc is not None
            self.seq_enc.train()
            traj_bs = max(8, self.batch_size // 8)
            for _ in range(self.epochs):
                perm_g = rng.permutation(n_g)
                for gs in range(0, n_g, traj_bs):
                    sub_g = [groups[i] for i in perm_g[gs : gs + traj_bs]]
                    max_l = max(len(g) for g in sub_g)
                    B = len(sub_g)
                    pad = np.zeros((B, max_l, self.seq_in_dim), dtype=np.float32)
                    msk = np.zeros((B, max_l), dtype=bool)
                    flat_idx: List[int] = []
                    for bi, g in enumerate(sub_g):
                        pad[bi, : len(g)] = seq_n[g]
                        msk[bi, : len(g)] = True
                        flat_idx.extend(g)
                    h_seq = self.seq_enc.forward_trajectories(
                        torch.from_numpy(pad).to(self.device),
                        torch.from_numpy(msk).to(self.device),
                    )
                    h_flat = torch.cat([h_seq[bi, : len(g)] for bi, g in enumerate(sub_g)], dim=0)
                    idx_t = torch.tensor(flat_idx, dtype=torch.long, device=self.device)
                    bb = torch.cat([b_all_t[idx_t], b_all_t[idx_t]], dim=0)
                    cc_base = torch.cat([co_all_t[idx_t], cc_all_t[idx_t]], dim=0)
                    hh = torch.cat([h_flat, h_flat], dim=0)
                    cc = torch.cat([cc_base, hh], dim=-1)
                    z = torch.randn_like(bb)
                    t = torch.rand((bb.shape[0], 1), device=self.device)
                    x_t = (1.0 - t) * z + t * bb
                    v_pred = self.net.forward_with_ctx(x_t, self.net.encode_ctx(cc), t)
                    loss = ((v_pred - (bb - z)) ** 2).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()

    def _build_ctx_tensor(
        self,
        c_n: np.ndarray,
        seq_n: Optional[np.ndarray],
        traj_keys: Sequence[str],
    ) -> torch.Tensor:
        c_t = torch.from_numpy(c_n).to(self.device)
        if self.use_causal_seq:
            assert seq_n is not None
            h_t = self._encode_causal_history(seq_n, traj_keys, train_mode=False)
            c_t = torch.cat([c_t, h_t], dim=-1)
        return c_t

    @torch.no_grad()
    def _score_res_single(
        self,
        b_n: np.ndarray,
        c_t: torch.Tensor,
        *,
        t_min: float,
        t_max: float,
        eval_seed: int,
    ) -> np.ndarray:
        self.net.eval()
        if self.seq_enc is not None:
            self.seq_enc.eval()
        n, q = b_n.shape
        if n == 0:
            return np.zeros((0,), dtype=np.float32)

        gen = torch.Generator(device=self.device)
        gen.manual_seed(eval_seed)
        b_t = torch.from_numpy(b_n).to(self.device)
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
            c_emb = self.net.encode_ctx(cc)
            c_exp = c_emb.view(m, 1, 1, -1).expand(m, self.k_z, self.k_t, c_emb.shape[-1])
            x_t = (1.0 - t) * z_exp + t * bb_exp
            v_target = bb_exp - z_exp
            flat_n = m * self.k_z * self.k_t
            v_pred = self.net.forward_with_ctx(
                x_t.reshape(flat_n, q),
                c_exp.reshape(flat_n, c_emb.shape[-1]),
                t.reshape(flat_n, 1),
            ).reshape(m, self.k_z, self.k_t, q)
            trunc = torch.clamp(torch.abs(v_pred - v_target) / d_q, max=self.tau)
            scores[s:e] = trunc.mean(dim=(1, 2)).sum(dim=-1)
        return scores.cpu().numpy().astype(np.float32)

    def _vel_and_exact_div(
        self, y: torch.Tensor, c_emb: torch.Tensor, t_val: float
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        m, q = y.shape
        y_req = y.detach().requires_grad_(True)
        t_tensor = torch.full((m, 1), float(t_val), device=y.device, dtype=y.dtype)
        v = self.net.forward_with_ctx(y_req, c_emb, t_tensor)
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

    def _score_nll_single(
        self,
        b_n: np.ndarray,
        c_t: torch.Tensor,
        *,
        n_steps: int = 8,
        chunk: int = 512,
    ) -> np.ndarray:
        self.net.eval()
        if self.seq_enc is not None:
            self.seq_enc.eval()
        n, q = b_n.shape
        if n == 0:
            return np.zeros((0,), dtype=np.float32)

        b_t = torch.from_numpy(b_n).to(self.device)
        out_nll = np.zeros((n,), dtype=np.float32)
        h = -1.0 / float(n_steps)
        const_gauss = 0.5 * q * math.log(2.0 * math.pi)

        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            y = b_t[s:e].clone()
            with torch.no_grad():
                c_emb = self.net.encode_ctx(c_t[s:e]).detach()
            int_div = torch.zeros((e - s,), device=self.device, dtype=torch.float32)
            t_cur = 1.0
            for _ in range(n_steps):
                k1_v, k1_d = self._vel_and_exact_div(y, c_emb, t_cur)
                k2_v, k2_d = self._vel_and_exact_div(y + 0.5 * h * k1_v, c_emb, t_cur + 0.5 * h)
                k3_v, k3_d = self._vel_and_exact_div(y + 0.5 * h * k2_v, c_emb, t_cur + 0.5 * h)
                k4_v, k4_d = self._vel_and_exact_div(y + h * k3_v, c_emb, t_cur + h)
                y = y + (h / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
                int_div = int_div + ((-h) / 6.0) * (k1_d + 2.0 * k2_d + 2.0 * k3_d + k4_d)
                t_cur += h
            neg_log_p0 = 0.5 * (y * y).sum(dim=-1) + const_gauss
            out_nll[s:e] = (neg_log_p0 + int_div).detach().cpu().numpy().astype(np.float32)
        return out_nll

    def score_dual_residual(
        self,
        b: np.ndarray,
        c_origin: np.ndarray,
        c_current: np.ndarray,
        traj_keys: Sequence[str],
        *,
        b_seq_full: Optional[np.ndarray] = None,
        t_min: float = 0.0,
        t_max: float = 1.0,
        w_origin: float = 0.20,
        w_current: float = 0.80,
    ) -> np.ndarray:
        b_n, co_n, seq_n = self._apply_norm(b, c_origin, b_seq_full=b_seq_full)
        _, cc_n, _ = self._apply_norm(b, c_current, b_seq_full=b_seq_full)
        co_t = self._build_ctx_tensor(co_n, seq_n, traj_keys)
        cc_t = self._build_ctx_tensor(cc_n, seq_n, traj_keys)
        so = self._score_res_single(b_n, co_t, t_min=t_min, t_max=t_max, eval_seed=101)
        sc = self._score_res_single(b_n, cc_t, t_min=t_min, t_max=t_max, eval_seed=202)
        return (w_origin * so + w_current * sc).astype(np.float32)

    def score_dual_exact_nll(
        self,
        b: np.ndarray,
        c_origin: np.ndarray,
        c_current: np.ndarray,
        traj_keys: Sequence[str],
        *,
        b_seq_full: Optional[np.ndarray] = None,
        n_steps: int = 8,
        w_origin: float = 0.20,
        w_current: float = 0.80,
    ) -> np.ndarray:
        b_n, co_n, seq_n = self._apply_norm(b, c_origin, b_seq_full=b_seq_full)
        _, cc_n, _ = self._apply_norm(b, c_current, b_seq_full=b_seq_full)
        co_t = self._build_ctx_tensor(co_n, seq_n, traj_keys)
        cc_t = self._build_ctx_tensor(cc_n, seq_n, traj_keys)
        so = self._score_nll_single(b_n, co_t, n_steps=n_steps)
        sc = self._score_nll_single(b_n, cc_t, n_steps=n_steps)
        return (w_origin * so + w_current * sc).astype(np.float32)


# ---------------------------------------------------------------------------
# Factorized 3-Block HistoFlow v4 (Structural | Dynamics+Physics | Semantic PCA)
# ---------------------------------------------------------------------------
class FactorizedHistoFlowV4:
    """Fits one FlowBlockV4 per physical feature modality and fuses via Fisher conformal p-values."""

    def __init__(
        self,
        block_indices: Sequence[Sequence[int]],
        full_b_dim: int,
        c_dim: int,
        *,
        use_copula: bool = False,
        use_causal_seq: bool = False,
        epochs: int = 140,
        batch_size: int = 128,
        lr: float = 1e-3,
        seed: int = 42,
        device: str = "cpu",
    ) -> None:
        self.block_indices = [list(bi) for bi in block_indices]
        self.blocks: List[FlowBlockV4] = []
        for k, idxs in enumerate(self.block_indices):
            self.blocks.append(
                FlowBlockV4(
                    b_dim=len(idxs),
                    c_dim=c_dim,
                    seq_in_dim=full_b_dim,
                    use_copula=use_copula,
                    use_causal_seq=use_causal_seq,
                    epochs=epochs,
                    batch_size=batch_size,
                    lr=lr,
                    seed=seed + 17 * k,
                    device=device,
                )
            )

    def fit(
        self,
        b_clean: np.ndarray,
        c_origin: np.ndarray,
        c_current: np.ndarray,
        traj_keys: Sequence[str],
    ) -> None:
        for blk, idxs in zip(self.blocks, self.block_indices):
            blk.fit(
                b_clean[:, idxs],
                c_origin,
                c_current,
                traj_keys,
                b_seq_full=b_clean,
            )

    def score_components(
        self,
        b: np.ndarray,
        c_origin: np.ndarray,
        c_current: np.ndarray,
        traj_keys: Sequence[str],
        *,
        t_min: float = 0.70,
        t_max: float = 0.95,
        include_nll: bool = True,
        n_steps: int = 8,
    ) -> List[np.ndarray]:
        comps: List[np.ndarray] = []
        for blk, idxs in zip(self.blocks, self.block_indices):
            sub = b[:, idxs]
            comps.append(
                blk.score_dual_residual(
                    sub,
                    c_origin,
                    c_current,
                    traj_keys,
                    b_seq_full=b,
                    t_min=t_min,
                    t_max=t_max,
                )
            )
            if include_nll:
                comps.append(
                    blk.score_dual_exact_nll(
                        sub,
                        c_origin,
                        c_current,
                        traj_keys,
                        b_seq_full=b,
                        n_steps=n_steps,
                    )
                )
        return comps
