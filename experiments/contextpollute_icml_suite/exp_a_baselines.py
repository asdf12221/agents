"""Module A (A0-A11 Same-36d Baselines) & Module D (Strict Split-Conformal Deployment).

Implements all 12 methods on the exact same canonical feature matrix (default 36d)
using pure NumPy + PyTorch (zero external sklearn dependency):
  A0  Random
  A1  Recency / Distance-Decay
  A2  Regularized Mahalanobis (shrinkage covariance)
  A3  kNN Distance (standardized clean space)
  A4  Isolation Forest (pure NumPy)
  A5  Gaussian Mixture Model (EM with ridge regularization)
  A6  Autoencoder (MLP reconstruction error)
  A7  RealNVP (exact-likelihood affine coupling normalizing flow)
  A8  GRU Next-Event Predictor (causal sequence residual)
  A9  Point Flow (Factorized 3-block HistoFlow v4 + Copula)
  A10 Sequence Flow (Factorized 3-block HistoFlow v4 + CausalSeq)
  A11 Dual Flow (Point + Seq z-score fusion on fusion_norm split)

Strict Module D compliance:
  Clean calibration pool is split by seed_id into disjoint fusion_norm + conformal_cal
  before locking thresholds at alpha in {1%, 5%, 10%} with 1/(n+1) feasibility reporting.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from core_common import (
    assemble_canonical_features,
    build_audit_manifest,
    evaluate_conformal_deployment,
    evaluate_detector_full,
    load_v3_cache,
    paired_bootstrap_ci,
    split_by_seed_id,
)
from flow_v4_models import FactorizedHistoFlowV4, fisher_conformal_fusion, zscore_fuse


# ---------------------------------------------------------------------------
# Pure NumPy / PyTorch Baseline Detectors (A0 - A8)
# ---------------------------------------------------------------------------
def _standardize(X_tr: np.ndarray, *others: np.ndarray) -> Tuple[np.ndarray, ...]:
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-4)
    return tuple(((x - mu) / sd).astype(np.float32) for x in (X_tr, *others))


def _group_traj_positions(traj_keys: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
    """Return (pos_idx, traj_len) for each event in order."""
    by_t: Dict[str, List[int]] = defaultdict(list)
    for i, k in enumerate(traj_keys):
        by_t[str(k)].append(i)
    pos = np.zeros(len(traj_keys), dtype=np.float32)
    tlen = np.ones(len(traj_keys), dtype=np.float32)
    for idxs in by_t.values():
        L = len(idxs)
        for rank, idx in enumerate(idxs):
            pos[idx] = float(rank)
            tlen[idx] = float(L)
    return pos, tlen


class RandomDetector:
    name = "A0_Random"

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed

    def count_parameters(self) -> int:
        return 0

    def fit(self, X_tr: np.ndarray, traj_keys: Sequence[str]) -> None:
        pass

    def score(self, X: np.ndarray, traj_keys: Sequence[str]) -> np.ndarray:
        rng = np.random.default_rng(self.seed + len(X))
        return rng.random(len(X), dtype=np.float32)


class RecencyDetector:
    """A1: Distance-decay / recency baseline (higher score for more recent events)."""
    name = "A1_Recency"

    def __init__(self, decay: float = 0.85) -> None:
        self.decay = float(decay)

    def count_parameters(self) -> int:
        return 1

    def fit(self, X_tr: np.ndarray, traj_keys: Sequence[str]) -> None:
        pass

    def score(self, X: np.ndarray, traj_keys: Sequence[str]) -> np.ndarray:
        pos, tlen = _group_traj_positions(traj_keys)
        dist_from_end = np.maximum(0.0, tlen - 1.0 - pos)
        return (self.decay ** dist_from_end).astype(np.float32)


class MahalanobisDetector:
    """A2: Regularized Mahalanobis distance with shrinkage covariance."""
    name = "A2_Mahalanobis"

    def __init__(self, shrink: float = 0.05) -> None:
        self.shrink = float(shrink)
        self.mu: Optional[np.ndarray] = None
        self.prec: Optional[np.ndarray] = None

    def count_parameters(self) -> int:
        if self.mu is None:
            return 0
        d = len(self.mu)
        return d + d * d

    def fit(self, X_tr: np.ndarray, traj_keys: Sequence[str]) -> None:
        X = X_tr.astype(np.float64)
        self.mu = X.mean(axis=0)
        xc = X - self.mu
        cov = (xc.T @ xc) / max(len(X) - 1, 1)
        tr = float(np.trace(cov)) / cov.shape[0]
        cov_reg = (1.0 - self.shrink) * cov + self.shrink * max(tr, 1e-4) * np.eye(cov.shape[0])
        self.prec = np.linalg.pinv(cov_reg)

    def score(self, X: np.ndarray, traj_keys: Sequence[str]) -> np.ndarray:
        xc = X.astype(np.float64) - self.mu
        d2 = np.einsum("ni,ij,nj->n", xc, self.prec, xc)
        return np.sqrt(np.maximum(d2, 0.0)).astype(np.float32)


class KNNDetector:
    """A3: k-Nearest Neighbor average Euclidean distance in standardized clean space."""
    name = "A3_kNN"

    def __init__(self, k: int = 15, max_ref: int = 4000, seed: int = 42) -> None:
        self.k = int(k)
        self.max_ref = int(max_ref)
        self.seed = int(seed)
        self.ref: Optional[np.ndarray] = None

    def count_parameters(self) -> int:
        return int(self.ref.size) if self.ref is not None else 0

    def fit(self, X_tr: np.ndarray, traj_keys: Sequence[str]) -> None:
        if len(X_tr) > self.max_ref:
            rng = np.random.default_rng(self.seed)
            idx = rng.choice(len(X_tr), size=self.max_ref, replace=False)
            self.ref = X_tr[idx].astype(np.float32)
        else:
            self.ref = X_tr.astype(np.float32)

    def score(self, X: np.ndarray, traj_keys: Sequence[str]) -> np.ndarray:
        ref = self.ref
        k = min(self.k, len(ref))
        out = np.empty(len(X), dtype=np.float32)
        ref_sq = np.sum(ref * ref, axis=1, keepdims=True).T  # [1, M]
        bs = 512
        for i in range(0, len(X), bs):
            xb = X[i : i + bs].astype(np.float32)
            x_sq = np.sum(xb * xb, axis=1, keepdims=True)
            d2 = np.maximum(x_sq + ref_sq - 2.0 * (xb @ ref.T), 0.0)
            part = np.partition(d2, kth=k - 1, axis=1)[:, :k]
            out[i : i + bs] = np.sqrt(part).mean(axis=1)
        return out


class IsolationForestDetector:
    """A4: Pure NumPy Isolation Forest (100 trees, subsample=256)."""
    name = "A4_IsolationForest"

    def __init__(self, n_trees: int = 100, max_samples: int = 256, seed: int = 42) -> None:
        self.n_trees = int(n_trees)
        self.max_samples = int(max_samples)
        self.seed = int(seed)
        self.trees: List[Dict[str, Any]] = []
        self.c_norm: float = 1.0

    @staticmethod
    def _c(n: float) -> float:
        if n <= 1.0:
            return 0.0
        if n == 2.0:
            return 1.0
        return 2.0 * (math.log(n - 1.0) + 0.5772156649) - 2.0 * (n - 1.0) / n

    def _build_tree(self, X: np.ndarray, depth: int, max_depth: int, rng: np.random.Generator) -> Dict[str, Any]:
        n, d = X.shape
        if depth >= max_depth or n <= 1:
            return {"leaf": True, "size": n}
        col = int(rng.integers(0, d))
        mn, mx = float(X[:, col].min()), float(X[:, col].max())
        if mx <= mn + 1e-12:
            return {"leaf": True, "size": n}
        thr = float(rng.uniform(mn, mx))
        mask = X[:, col] < thr
        return {
            "leaf": False,
            "col": col,
            "thr": thr,
            "left": self._build_tree(X[mask], depth + 1, max_depth, rng),
            "right": self._build_tree(X[~mask], depth + 1, max_depth, rng),
        }

    def _path_len_vec(self, node: Dict[str, Any], X: np.ndarray, depth: int, out: np.ndarray, idx: np.ndarray) -> None:
        if len(idx) == 0:
            return
        if node["leaf"]:
            out[idx] = float(depth) + self._c(float(node["size"]))
            return
        go_left = X[idx, node["col"]] < node["thr"]
        self._path_len_vec(node["left"], X, depth + 1, out, idx[go_left])
        self._path_len_vec(node["right"], X, depth + 1, out, idx[~go_left])

    def count_parameters(self) -> int:
        def _cnt(node: Dict[str, Any]) -> int:
            return 1 if node["leaf"] else (2 + _cnt(node["left"]) + _cnt(node["right"]))
        return sum(_cnt(t) for t in self.trees)

    def fit(self, X_tr: np.ndarray, traj_keys: Sequence[str]) -> None:
        rng = np.random.default_rng(self.seed)
        n = len(X_tr)
        psi = min(self.max_samples, n)
        max_depth = max(1, int(math.ceil(math.log2(max(psi, 2)))))
        self.c_norm = max(self._c(float(psi)), 1e-6)
        self.trees = []
        for _ in range(self.n_trees):
            sub_idx = rng.choice(n, size=psi, replace=False)
            self.trees.append(self._build_tree(X_tr[sub_idx], 0, max_depth, rng))

    def score(self, X: np.ndarray, traj_keys: Sequence[str]) -> np.ndarray:
        n = len(X)
        all_idx = np.arange(n)
        tot = np.zeros(n, dtype=np.float64)
        for t in self.trees:
            pl = np.zeros(n, dtype=np.float64)
            self._path_len_vec(t, X, 0, pl, all_idx)
            tot += pl
        mean_pl = tot / max(len(self.trees), 1)
        return (2.0 ** (-mean_pl / self.c_norm)).astype(np.float32)


class DiagonalGMMDetector:
    """A5: Diagonal-covariance Gaussian Mixture Model via EM (pure NumPy)."""
    name = "A5_GMM"

    def __init__(self, n_components: int = 8, n_iters: int = 35, reg_var: float = 1e-2, seed: int = 42) -> None:
        self.K = int(n_components)
        self.n_iters = int(n_iters)
        self.reg_var = float(reg_var)
        self.seed = int(seed)
        self.weights: Optional[np.ndarray] = None
        self.means: Optional[np.ndarray] = None
        self.vars: Optional[np.ndarray] = None

    def count_parameters(self) -> int:
        if self.means is None:
            return 0
        K, D = self.means.shape
        return K + 2 * K * D

    def _log_prob_comp(self, X: np.ndarray) -> np.ndarray:
        # Returns [N, K] log(pi_k * N(x | mu_k, var_k))
        N, D = X.shape
        out = np.empty((N, self.K), dtype=np.float64)
        log2pi = math.log(2.0 * math.pi)
        for k in range(self.K):
            diff = X - self.means[k]
            v = self.vars[k]
            ll = -0.5 * (D * log2pi + np.sum(np.log(v)) + np.sum((diff * diff) / v, axis=1))
            out[:, k] = math.log(max(float(self.weights[k]), 1e-12)) + ll
        return out

    def fit(self, X_tr: np.ndarray, traj_keys: Sequence[str]) -> None:
        X = X_tr.astype(np.float64)
        N, D = X.shape
        rng = np.random.default_rng(self.seed)
        K = min(self.K, max(1, N // 4))
        self.K = K
        init_idx = rng.choice(N, size=K, replace=False)
        self.means = X[init_idx].copy()
        self.vars = np.tile(np.maximum(X.var(axis=0), self.reg_var), (K, 1))
        self.weights = np.full(K, 1.0 / K, dtype=np.float64)

        for _ in range(self.n_iters):
            lp = self._log_prob_comp(X)
            mx = lp.max(axis=1, keepdims=True)
            log_norm = mx + np.log(np.sum(np.exp(lp - mx), axis=1, keepdims=True) + 1e-12)
            resp = np.exp(lp - log_norm)
            nk = resp.sum(axis=0) + 1e-8
            self.weights = nk / nk.sum()
            self.means = (resp.T @ X) / nk[:, None]
            for k in range(K):
                diff = X - self.means[k]
                self.vars[k] = np.maximum((resp[:, k : k + 1] * (diff * diff)).sum(axis=0) / nk[k], self.reg_var)

    def score(self, X: np.ndarray, traj_keys: Sequence[str]) -> np.ndarray:
        lp = self._log_prob_comp(X.astype(np.float64))
        mx = lp.max(axis=1, keepdims=True)
        nll = -(mx[:, 0] + np.log(np.sum(np.exp(lp - mx), axis=1) + 1e-12))
        return nll.astype(np.float32)


class AutoencoderDetector:
    """A6: MLP Reconstruction Autoencoder."""
    name = "A6_Autoencoder"

    def __init__(self, hidden: int = 64, latent: int = 12, epochs: int = 100, lr: float = 1e-3, seed: int = 42, device: str = "cpu") -> None:
        self.hidden = hidden
        self.latent = latent
        self.epochs = epochs
        self.lr = lr
        self.seed = seed
        self.device = torch.device(device)
        self.net: Optional[nn.Module] = None

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.net.parameters()) if self.net is not None else 0

    def fit(self, X_tr: np.ndarray, traj_keys: Sequence[str]) -> None:
        torch.manual_seed(self.seed)
        d = X_tr.shape[1]
        self.net = nn.Sequential(
            nn.Linear(d, self.hidden), nn.SiLU(),
            nn.Linear(self.hidden, self.latent), nn.SiLU(),
            nn.Linear(self.latent, self.hidden), nn.SiLU(),
            nn.Linear(self.hidden, d),
        ).to(self.device)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        xt = torch.from_numpy(X_tr.astype(np.float32)).to(self.device)
        n = len(xt)
        bs = min(128, max(16, n))
        self.net.train()
        for _ in range(self.epochs):
            perm = torch.randperm(n, device=self.device)
            for i in range(0, n, bs):
                xb = xt[perm[i : i + bs]]
                opt.zero_grad(set_to_none=True)
                loss = ((self.net(xb) - xb) ** 2).mean()
                loss.backward()
                opt.step()

    @torch.no_grad()
    def score(self, X: np.ndarray, traj_keys: Sequence[str]) -> np.ndarray:
        self.net.eval()
        xt = torch.from_numpy(X.astype(np.float32)).to(self.device)
        err = ((self.net(xt) - xt) ** 2).mean(dim=1)
        return err.cpu().numpy().astype(np.float32)


class _AffineCoupling(nn.Module):
    def __init__(self, d: int, mask: torch.Tensor, hidden: int = 64) -> None:
        super().__init__()
        self.register_buffer("mask", mask)
        self.net = nn.Sequential(
            nn.Linear(d, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 2 * d),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        xm = x * self.mask
        st = self.net(xm)
        s, t = st.chunk(2, dim=-1)
        s = torch.tanh(s) * (1.0 - self.mask) * 1.5
        t = t * (1.0 - self.mask)
        z = xm + (1.0 - self.mask) * (x * torch.exp(s) + t)
        logdet = s.sum(dim=-1)
        return z, logdet


class RealNVPDetector:
    """A7: Exact-likelihood RealNVP normalizing flow (4 alternating affine coupling layers)."""
    name = "A7_RealNVP"

    def __init__(self, n_layers: int = 4, hidden: int = 64, epochs: int = 100, lr: float = 1e-3, seed: int = 42, device: str = "cpu") -> None:
        self.n_layers = n_layers
        self.hidden = hidden
        self.epochs = epochs
        self.lr = lr
        self.seed = seed
        self.device = torch.device(device)
        self.layers: Optional[nn.ModuleList] = None

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.layers.parameters()) if self.layers is not None else 0

    def _nll(self, x: torch.Tensor) -> torch.Tensor:
        z = x
        ld = torch.zeros(x.shape[0], device=x.device)
        for layer in self.layers:
            z, delta = layer(z)
            ld = ld + delta
        d = x.shape[1]
        log_pz = -0.5 * (d * math.log(2.0 * math.pi) + (z ** 2).sum(dim=-1))
        return -(log_pz + ld)

    def fit(self, X_tr: np.ndarray, traj_keys: Sequence[str]) -> None:
        torch.manual_seed(self.seed)
        d = X_tr.shape[1]
        masks = []
        for k in range(self.n_layers):
            m = torch.zeros(d)
            m[k % 2 :: 2] = 1.0
            masks.append(m)
        self.layers = nn.ModuleList([_AffineCoupling(d, m, self.hidden) for m in masks]).to(self.device)
        opt = torch.optim.AdamW(self.layers.parameters(), lr=self.lr, weight_decay=1e-4)
        xt = torch.from_numpy(X_tr.astype(np.float32)).to(self.device)
        n = len(xt)
        bs = min(128, max(16, n))
        self.layers.train()
        for _ in range(self.epochs):
            perm = torch.randperm(n, device=self.device)
            for i in range(0, n, bs):
                xb = xt[perm[i : i + bs]]
                opt.zero_grad(set_to_none=True)
                loss = self._nll(xb).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.layers.parameters(), 2.0)
                opt.step()

    @torch.no_grad()
    def score(self, X: np.ndarray, traj_keys: Sequence[str]) -> np.ndarray:
        self.layers.eval()
        xt = torch.from_numpy(X.astype(np.float32)).to(self.device)
        return self._nll(xt).cpu().numpy().astype(np.float32)


class GRUNextEventDetector:
    """A8: Causal GRU next-event predictor (prediction MSE anomaly score)."""
    name = "A8_GRU_NextEvent"

    def __init__(self, hidden: int = 64, epochs: int = 100, lr: float = 1e-3, seed: int = 42, device: str = "cpu") -> None:
        self.hidden = hidden
        self.epochs = epochs
        self.lr = lr
        self.seed = seed
        self.device = torch.device(device)
        self.gru: Optional[nn.GRU] = None
        self.head: Optional[nn.Linear] = None
        self.bos: Optional[nn.Parameter] = None

    def count_parameters(self) -> int:
        if self.gru is None:
            return 0
        return (
            sum(p.numel() for p in self.gru.parameters())
            + sum(p.numel() for p in self.head.parameters())
            + self.bos.numel()
        )

    @staticmethod
    def _pack_trajs(X: np.ndarray, traj_keys: Sequence[str], device: torch.device):
        groups: Dict[str, List[int]] = defaultdict(list)
        for i, k in enumerate(traj_keys):
            groups[str(k)].append(i)
        idx_lists = list(groups.values())
        B = len(idx_lists)
        T = max(len(g) for g in idx_lists)
        D = X.shape[1]
        seq = torch.zeros((B, T, D), dtype=torch.float32, device=device)
        mask = torch.zeros((B, T), dtype=torch.bool, device=device)
        for bi, g in enumerate(idx_lists):
            seq[bi, : len(g)] = torch.from_numpy(X[g].astype(np.float32)).to(device)
            mask[bi, : len(g)] = True
        return seq, mask, idx_lists

    def _predict(self, seq: torch.Tensor) -> torch.Tensor:
        B, T, D = seq.shape
        bos_exp = self.bos.expand(B, 1, D)
        shifted = torch.cat([bos_exp, seq[:, :-1, :]], dim=1)
        h, _ = self.gru(shifted)
        return self.head(h)

    def fit(self, X_tr: np.ndarray, traj_keys: Sequence[str]) -> None:
        torch.manual_seed(self.seed)
        D = X_tr.shape[1]
        self.gru = nn.GRU(D, self.hidden, batch_first=True).to(self.device)
        self.head = nn.Linear(self.hidden, D).to(self.device)
        self.bos = nn.Parameter(torch.zeros(1, 1, D, device=self.device))
        params = list(self.gru.parameters()) + list(self.head.parameters()) + [self.bos]
        opt = torch.optim.AdamW(params, lr=self.lr, weight_decay=1e-4)
        seq, mask, _ = self._pack_trajs(X_tr, traj_keys, self.device)
        self.gru.train()
        for _ in range(self.epochs):
            opt.zero_grad(set_to_none=True)
            pred = self._predict(seq)
            sq = ((pred - seq) ** 2).mean(dim=-1)
            loss = sq[mask].mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()

    @torch.no_grad()
    def score(self, X: np.ndarray, traj_keys: Sequence[str]) -> np.ndarray:
        self.gru.eval()
        seq, _, idx_lists = self._pack_trajs(X, traj_keys, self.device)
        pred = self._predict(seq)
        err = ((pred - seq) ** 2).mean(dim=-1).cpu().numpy()
        out = np.zeros(len(X), dtype=np.float32)
        for bi, g in enumerate(idx_lists):
            for t, orig_i in enumerate(g):
                out[orig_i] = float(err[bi, t])
        return out


# ---------------------------------------------------------------------------
# Main Runner for Module A + Module D
# ---------------------------------------------------------------------------
def run_module_a_suite(
    cache: Dict[str, Any],
    *,
    feature_mode: str = "36d",
    seeds: Sequence[int] = (42, 43, 44),
    epochs: int = 120,
    n_steps: int = 8,
    device: str = "cpu",
    cache_path: Optional[Path] = None,
) -> Dict[str, Any]:
    tr_pfx = "tr" if "tr_ctx_origin" in cache else "train"
    te_pfx = "te" if "te_ctx_origin" in cache else "test"

    X_tr, blocks, block_names = assemble_canonical_features(cache, tr_pfx, feature_mode)
    X_cal, _, _ = assemble_canonical_features(cache, "cal", feature_mode)
    X_te, _, _ = assemble_canonical_features(cache, te_pfx, feature_mode)

    co_tr, cc_tr = cache[f"{tr_pfx}_ctx_origin"].astype(np.float32), cache[f"{tr_pfx}_ctx_current"].astype(np.float32)
    co_cal, cc_cal = cache["cal_ctx_origin"].astype(np.float32), cache["cal_ctx_current"].astype(np.float32)
    co_te, cc_te = cache[f"{te_pfx}_ctx_origin"].astype(np.float32), cache[f"{te_pfx}_ctx_current"].astype(np.float32)

    tk_tr = [str(x) for x in cache[f"{tr_pfx}_traj_keys"].tolist()]
    tk_cal = [str(x) for x in cache["cal_traj_keys"].tolist()]
    tk_te = [str(x) for x in cache[f"{te_pfx}_traj_keys"].tolist()]

    sids_cal = cache["cal_seed_ids"].astype(str).tolist()
    views_cal = [str(x) for x in cache["cal_views"].tolist()] if "cal_views" in cache else ["clean"] * len(tk_cal)

    y_te = cache[f"{te_pfx}_labels"].astype(np.int32)
    sids_te = [str(x) for x in cache[f"{te_pfx}_sample_ids"].tolist()]
    views_te = [str(x) for x in cache[f"{te_pfx}_views"].tolist()]
    ptypes_te = [str(x) for x in cache[f"{te_pfx}_pollution_types"].tolist()]
    test_seeds = cache["te_seed_ids"].astype(str).tolist()
    seed_of = dict(zip(sids_te,test_seeds))
    n_test_trajs = max(1, len(set(zip(sids_te, views_te))))
    c_dim = co_tr.shape[1]

    X_tr_std, X_cal_std, X_te_std = _standardize(X_tr, X_cal, X_te)

    per_seed_results: Dict[int, Dict[str, Any]] = {}
    all_scores = {}
    joint = _standardize(*[np.column_stack(t) for t in (
        (X_tr, co_tr, cc_tr), (X_cal, co_cal, cc_cal), (X_te, co_te, cc_te))])

    for sd in seeds:
        # Module D: disjoint seed_id split of cal into fusion_norm (50%) and conformal_cal (50%)
        m_norm, m_conf = split_by_seed_id(sids_cal, frac_a=0.5, seed=42)
        last_seed_scores = {}
        all_scores[str(sd)] = last_seed_scores
        cal_conf_sids = [sids_cal[i] for i in range(len(sids_cal)) if m_conf[i]]
        cal_conf_views = [views_cal[i] for i in range(len(views_cal)) if m_conf[i]]

        seed_map: Dict[str, Any] = {}

        # A0 - A8 simple/neural baselines
        simple_models = [
            RandomDetector(seed=sd),
            RecencyDetector(),
            MahalanobisDetector(),
            KNNDetector(seed=sd),
            IsolationForestDetector(seed=sd),
            DiagonalGMMDetector(seed=sd),
            AutoencoderDetector(epochs=epochs, seed=sd, device=device),
            RealNVPDetector(epochs=epochs, seed=sd, device=device),
            GRUNextEventDetector(epochs=epochs, seed=sd, device=device),
        ]
        for mdl in simple_models[3:4]+simple_models[6:]:
            import copy
            other = copy.copy(mdl)
            other.name = mdl.name + "_JointContext"
            simple_models.append(other)
        for mdl in simple_models:
            xfit, xcal, xtest = joint if mdl.name.endswith("_JointContext") else (X_tr_std,X_cal_std,X_te_std)
            t0 = time.perf_counter()
            mdl.fit(xfit, tk_tr)
            fit_s = time.perf_counter() - t0
            t1 = time.perf_counter()
            sc_cal = mdl.score(xcal, tk_cal)
            sc_te = mdl.score(xtest, tk_te)
            inf_ms = (time.perf_counter() - t1) * 1000.0 / (n_test_trajs + max(1, len(set(tk_cal))))
            ev_all = evaluate_detector_full(sc_te, y_te, sids_te, views_te, ptypes_te)
            ev_w = evaluate_detector_full(sc_te, y_te, sids_te, views_te, ptypes_te, ptype_filter="wrong")
            ev_i = evaluate_detector_full(sc_te, y_te, sids_te, views_te, ptypes_te, ptype_filter="insufficient")
            conf = evaluate_conformal_deployment(sc_cal[m_conf], cal_conf_sids, cal_conf_views, sc_te, test_seeds, views_te)
            seed_map[mdl.name] = {
                "overall": {k: v for k, v in ev_all.items() if k != "per_sid_hit1"},
                "wrong_hit1": ev_w["hit1"],
                "insuff_hit1": ev_i["hit1"],
                "conformal": conf,
                "params": int(mdl.count_parameters()),
                "fit_sec": float(fit_s),
                "infer_ms_per_traj": float(inf_ms),
                "per_sid_hit1": ev_all["per_sid_hit1"],
            }
            last_seed_scores[mdl.name] = sc_te

        # A9 Point Flow (Copula=True, Seq=False)
        t0 = time.perf_counter()
        fm_pt = FactorizedHistoFlowV4(
            blocks, full_b_dim=X_tr.shape[1], c_dim=c_dim,
            use_copula=True, use_causal_seq=False, epochs=epochs, seed=sd, device=device,
        )
        fm_pt.fit(X_tr, co_tr, cc_tr, tk_tr)
        fit_pt = time.perf_counter() - t0
        t1 = time.perf_counter()
        pt_cal_comps = fm_pt.score_components(X_cal, co_cal, cc_cal, tk_cal, n_steps=n_steps)
        pt_te_comps = fm_pt.score_components(X_te, co_te, cc_te, tk_te, n_steps=n_steps)
        # Strict Module D: fit Fisher empirical CDF strictly on m_norm half of cal!
        pt_cal_norm_comps = [c[m_norm] for c in pt_cal_comps]
        pt_te_score, _ = fisher_conformal_fusion(pt_te_comps, pt_cal_norm_comps)
        pt_cal_all, _ = fisher_conformal_fusion(pt_cal_comps, pt_cal_norm_comps)
        inf_pt = (time.perf_counter() - t1) * 1000.0 / (n_test_trajs + max(1, len(set(tk_cal))))

        # A10 Sequence Flow (Copula=False, Seq=True)
        t0 = time.perf_counter()
        fm_sq = FactorizedHistoFlowV4(
            blocks, full_b_dim=X_tr.shape[1], c_dim=c_dim,
            use_copula=False, use_causal_seq=True, epochs=epochs, seed=sd + 101, device=device,
        )
        fm_sq.fit(X_tr, co_tr, cc_tr, tk_tr)
        fit_sq = time.perf_counter() - t0
        t1 = time.perf_counter()
        sq_cal_comps = fm_sq.score_components(X_cal, co_cal, cc_cal, tk_cal, n_steps=n_steps)
        sq_te_comps = fm_sq.score_components(X_te, co_te, cc_te, tk_te, n_steps=n_steps)
        sq_cal_norm_comps = [c[m_norm] for c in sq_cal_comps]
        sq_te_score, _ = fisher_conformal_fusion(sq_te_comps, sq_cal_norm_comps)
        sq_cal_all, _ = fisher_conformal_fusion(sq_cal_comps, sq_cal_norm_comps)
        inf_sq = (time.perf_counter() - t1) * 1000.0 / (n_test_trajs + max(1, len(set(tk_cal))))

        # A11 Dual Flow (Point + Seq z-score fusion normalized strictly on m_norm)
        dual_te_score = zscore_fuse(pt_te_score, pt_cal_all[m_norm], sq_te_score, sq_cal_all[m_norm], w_a=0.5)
        dual_cal_all = zscore_fuse(pt_cal_all, pt_cal_all[m_norm], sq_cal_all, sq_cal_all[m_norm], w_a=0.5)

        for name, sc_te, sc_cal, params, f_sec, i_ms in [
            ("A9_PointFlow", pt_te_score, pt_cal_all, fm_pt.count_parameters(), fit_pt, inf_pt),
            ("A10_SeqFlow", sq_te_score, sq_cal_all, fm_sq.count_parameters(), fit_sq, inf_sq),
            ("A11_DualFlow", dual_te_score, dual_cal_all, fm_pt.count_parameters() + fm_sq.count_parameters(), fit_pt + fit_sq, inf_pt + inf_sq),
        ]:
            ev_all = evaluate_detector_full(sc_te, y_te, sids_te, views_te, ptypes_te)
            ev_w = evaluate_detector_full(sc_te, y_te, sids_te, views_te, ptypes_te, ptype_filter="wrong")
            ev_i = evaluate_detector_full(sc_te, y_te, sids_te, views_te, ptypes_te, ptype_filter="insufficient")
            conf = evaluate_conformal_deployment(sc_cal[m_conf], cal_conf_sids, cal_conf_views, sc_te, test_seeds, views_te)
            seed_map[name] = {
                "overall": {k: v for k, v in ev_all.items() if k != "per_sid_hit1"},
                "wrong_hit1": ev_w["hit1"],
                "insuff_hit1": ev_i["hit1"],
                "conformal": conf,
                "params": int(params),
                "fit_sec": float(f_sec),
                "infer_ms_per_traj": float(i_ms),
                "per_sid_hit1": ev_all["per_sid_hit1"],
            }
            last_seed_scores[name] = sc_te

        per_seed_results[sd] = seed_map

    # Aggregate mean +/- std across seeds
    method_names = list(per_seed_results[seeds[0]].keys())
    summary: Dict[str, Any] = {}
    for m in method_names:
        def _agg(fn):
            vals = [float(fn(per_seed_results[s][m])) for s in seeds]
            return {"mean": float(np.mean(vals)), "std": float(np.std(vals))}

        summary[m] = {
            "event_auroc": _agg(lambda r: r["overall"]["event_auroc"]),
            "event_auprc": _agg(lambda r: r["overall"]["event_auprc"]),
            "traj_auroc": _agg(lambda r: r["overall"]["traj_auroc"]),
            "tpr_at_01fpr": _agg(lambda r: r["overall"]["tpr_at_01fpr"]),
            "tpr_at_05fpr": _agg(lambda r: r["overall"]["tpr_at_05fpr"]),
            "tpr_at_10fpr": _agg(lambda r: r["overall"]["tpr_at_10fpr"]),
            "hit1": _agg(lambda r: r["overall"]["hit1"]),
            "hit3": _agg(lambda r: r["overall"]["hit3"]),
            "wrong_hit1": _agg(lambda r: r["wrong_hit1"]),
            "insuff_hit1": _agg(lambda r: r["insuff_hit1"]),
            "params": int(per_seed_results[seeds[0]][m]["params"]),
            "fit_sec": _agg(lambda r: r["fit_sec"]),
            "infer_ms_per_traj": _agg(lambda r: r["infer_ms_per_traj"]),
            "conformal_seed0": per_seed_results[seeds[0]][m]["conformal"],
        }

    # Paired bootstrap on Hit@1: A11_DualFlow vs strongest simple baseline
    simple_names = [m for m in method_names if m.startswith(("A2_", "A3_", "A4_", "A5_", "A6_", "A7_", "A8_"))]
    best_simple = max(simple_names, key=lambda m: summary[m]["hit1"]["mean"])
    def mean_hits(method):
        maps = [per_seed_results[s][method]["per_sid_hit1"] for s in seeds]
        return {k:float(np.mean([d[k] for d in maps])) for k in maps[0]}
    h_dual, h_simp = mean_hits("A11_DualFlow"), mean_hits(best_simple)
    common_sids = sorted(set(h_dual.keys()) & set(h_simp.keys()))
    boot_vs_simple = paired_bootstrap_ci(
        [h_dual[k] for k in common_sids],
        [h_simp[k] for k in common_sids],
        [seed_of[s] for s in common_sids],
    )

    return {
        "manifest": build_audit_manifest(
            exp_name="module_A_baselines_and_D_conformal",
            cache_path=cache_path,
            seeds=seeds,
            extra={"feature_mode": feature_mode, "blocks": block_names, "epochs": epochs, "n_steps": n_steps},
        ),
        "summary": summary,
        "best_simple_baseline": best_simple,
        "paired_bootstrap_dual_vs_best_simple_hit1": boot_vs_simple,
        "per_seed": {str(k):d for k,d in per_seed_results.items()},
        "calibration_seed_ids": sorted(set(cal_conf_sids)),
        "fusion_seed_ids": sorted(set(np.asarray(sids_cal)[m_norm].tolist())),
        "_scores": all_scores,
    }


def _print_table(res: Dict[str, Any]) -> None:
    print("\n=== Module A (A0-A11) Same-Feature Leaderboard ===")
    hdr = f"{'Method':<20} {'EvAUC':>12} {'EvAUPRC':>12} {'TrAUC':>12} {'TPR@5%':>12} {'TPR@10%':>12} {'Hit@1':>12} {'W-H1':>8} {'I-H1':>8} {'Params':>9} {'ms/tr':>8}"
    print(hdr)
    print("-" * len(hdr))
    for name, s in res["summary"].items():
        print(
            f"{name:<20} "
            f"{s['event_auroc']['mean']*100:5.2f}±{s['event_auroc']['std']*100:4.2f} "
            f"{s['event_auprc']['mean']*100:5.2f}±{s['event_auprc']['std']*100:4.2f} "
            f"{s['traj_auroc']['mean']*100:5.2f}±{s['traj_auroc']['std']*100:4.2f} "
            f"{s['tpr_at_05fpr']['mean']*100:5.2f}±{s['tpr_at_05fpr']['std']*100:4.2f} "
            f"{s['tpr_at_10fpr']['mean']*100:5.2f}±{s['tpr_at_10fpr']['std']*100:4.2f} "
            f"{s['hit1']['mean']*100:5.2f}±{s['hit1']['std']*100:4.2f} "
            f"{s['wrong_hit1']['mean']*100:7.2f}% "
            f"{s['insuff_hit1']['mean']*100:7.2f}% "
            f"{s['params']:9d} "
            f"{s['infer_ms_per_traj']['mean']:8.2f}"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--feature_mode", type=str, default="36d", choices=["28d", "36d", "42d", "71d"])
    ap.add_argument("--seeds", type=str, default="42,43,44")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--n_steps", type=int, default=8)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    cache = load_v3_cache(args.cache)
    res = run_module_a_suite(
        cache, feature_mode=args.feature_mode, seeds=seeds,
        epochs=args.epochs, n_steps=args.n_steps, device=args.device, cache_path=args.cache,
    )
    _print_table(res)

    for sd,scores in res.pop("_scores").items():
        np.savez_compressed(args.out_dir / f"module_a_{args.feature_mode}_seed{sd}.npz",
            **scores, **{k: cache["te_"+k].astype(str) for k in ("sample_ids","seed_ids","traj_keys","views")})
    out_json = args.out_dir / f"module_a_{args.feature_mode}_summary.json"
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_json}")


if __name__ == "__main__":
    main()

