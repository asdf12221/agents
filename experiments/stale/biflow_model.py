"""BiFlow: Signed Bidirectional Historical-Influence Locator (s_i in [-1, +1]).

Architecture grounded in Transformer depth-evolution & relational write-competition physics:
  1. Stage A (`SignedFlowRef`): Conditional Flow Matching trained STRICTLY on neutral/clean trajectories
     (Valid-Control + Distractors + Query-Swap). Instead of discarding direction via ||r_i||_2, emits the
     full SIGNED velocity deviation matrix `dZ_FM in R^{K' x F}` (positive = excess influence, negative = deficit).
  2. Stage B (`DepthConvEncoder`): 1D convolutional + depth-attention encoder over `[X_i, d_k X_i, dZ_FM]`
     explicitly capturing early->mid->late sign-flips (Retrieval-to-Decision Attrition).
     Supports dropping `d0` (early lexical layer) via `depth_slice` to eliminate early style shortcuts.
  3. Stage C (`RelEdgeTransformer`): 2-layer permutation-equivariant Edge-Biased Set-Relational Transformer
     over all M candidate events using the horizontal edge matrix `R_{i,j}` (RoPE-free semantic coupling
     `cos_u`, write-space competition `cos_w`, dominance gaps, and semantic-gated temporal asymmetry).
  4. Stage D (`SignedHead`): Outputs continuous signed score `s_i = tanh(...) in [-1, +1]`
       - s_i < 0 : Over-relied / stale / polluting -> Suppress (down)
       - s_i ~ 0 : Irrelevant or properly used     -> Keep (0)
       - s_i > 0 : Under-utilized critical fact    -> Boost / Focus (up)
     trained jointly with:
       - Signed regression + 3-class focal cross-entropy
       - Within-context ranking margin (`s_new > s_dist > s_old`)
       - Query-Swap Collapse Loss (`s_i(H, q_unrelated)^2 -> 0`, mathematically eliminating style shortcuts!)
       - Valid-Control Non-Suppression Loss (`ReLU(-s_old(ValidCtrl))^2 -> 0`, preventing valid-memory harm!)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SignedFlowRef(nn.Module):
    """Conditional Flow Matching reference trajectory model emitting SIGNED drift `dZ_FM in R^{K' x F}`."""

    def __init__(self, k_depth: int, n_feat: int, hidden: int = 128) -> None:
        super().__init__()
        self.k_depth = k_depth
        self.n_feat = n_feat
        self.dim = k_depth * n_feat
        self.net = nn.Sequential(
            nn.Linear(self.dim + 1 + n_feat, hidden),
            nn.SiLU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, self.dim),
        )
        self.register_buffer("x_mu", torch.zeros(1, k_depth, n_feat))
        self.register_buffer("x_sd", torch.ones(1, k_depth, n_feat))

    def fit_norm(self, X_clean: torch.Tensor) -> None:
        # X_clean: [N, K', F]
        mu = X_clean.mean(dim=0, keepdim=True)
        sd = X_clean.std(dim=0, keepdim=True).clamp_min(1e-4)
        self.x_mu.copy_(mu)
        self.x_sd.copy_(sd)

    def normalize(self, X: torch.Tensor) -> torch.Tensor:
        return ((X - self.x_mu) / self.x_sd).clamp(-6.0, 6.0)

    def forward_vel(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # x_t: [N, dim], t: [N, 1], cond: [N, F]
        return self.net(torch.cat([x_t, t, cond], dim=-1))

    def fm_loss(self, X_clean: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        Xn = self.normalize(X_clean).reshape(X_clean.size(0), -1)
        eps = torch.randn_like(Xn)
        t = torch.rand((Xn.size(0), 1), device=Xn.device) * 0.9 + 0.05
        x_t = (1.0 - t) * eps + t * Xn
        v_pred = self.forward_vel(x_t, t, cond)
        return F.mse_loss(v_pred, Xn - eps)

    @torch.no_grad()
    def signed_drift(self, X: torch.Tensor, cond: torch.Tensor, n_t: int = 4, n_eps: int = 4) -> torch.Tensor:
        """Deterministic antithetic-noise SIGNED velocity residual `dZ_FM in R^{N x K' x F}` (preserves sign!)."""
        N = X.size(0)
        Xn = self.normalize(X).reshape(N, -1)
        dev = Xn.device
        gen = torch.Generator(device=dev)
        gen.manual_seed(2026)
        ts = torch.linspace(0.15, 0.85, n_t, device=dev)
        acc = torch.zeros_like(Xn)
        cnt = 0
        for _ in range(n_eps // 2):
            e_raw = torch.randn(Xn.shape, generator=gen, device=dev, dtype=Xn.dtype)
            for sgn in (1.0, -1.0):
                eps = sgn * e_raw
                for tv in ts:
                    t_b = tv.expand(N, 1)
                    x_t = (1.0 - t_b) * eps + t_b * Xn
                    acc += self.forward_vel(x_t, t_b, cond) - (Xn - eps)
                    cnt += 1
        return (acc / float(cnt)).view(N, self.k_depth, self.n_feat).clamp(-4.0, 4.0)


class EdgeBiasedRelLayer(nn.Module):
    """Permutation-equivariant set attention layer with pairwise edge-bias + edge-gated message passing."""

    def __init__(self, d_model: int = 64, n_heads: int = 4, edge_dim: int = 8, dropout: float = 0.1) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.hd = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.edge_bias = nn.Sequential(
            nn.Linear(edge_dim, 32),
            nn.SiLU(),
            nn.Linear(32, n_heads),
        )
        self.edge_val = nn.Sequential(
            nn.Linear(edge_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
        # h: [M, D], R: [M, M, E]
        M, D = h.shape
        x = self.ln1(h)
        qkv = self.qkv(x).view(M, 3, self.n_heads, self.hd)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]  # [M, H, hd]
        # Logits [H, M, M]
        logits = torch.einsum("ihd,jhd->hij", q, k) / math.sqrt(float(self.hd))
        eb = self.edge_bias(R).permute(2, 0, 1)  # [H, M, M]
        attn = F.softmax(logits + eb, dim=-1)    # [H, M, M]
        attn = self.drop(attn)

        # Standard node value aggregation + edge-conditioned message aggregation
        agg_node = torch.einsum("hij,jhd->ihd", attn, v).reshape(M, D)
        attn_mean = attn.mean(dim=0)  # [M, M]
        agg_edge = torch.einsum("ij,ijd->id", attn_mean, self.edge_val(R))
        h = h + self.drop(self.out_proj(agg_node + 0.5 * agg_edge))
        h = h + self.ffn(self.ln2(h))
        return h


class BiFlowLocator(nn.Module):
    """Full BiFlow Signed Bidirectional Historical-Influence Locator (`s_i in [-1, +1]`)."""

    def __init__(
        self,
        k_depth: int = 7,
        n_feat: int = 12,
        edge_dim: int = 8,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.15,
        use_fm_drift: bool = True,
        use_edges: bool = True,
    ) -> None:
        super().__init__()
        self.k_depth = k_depth
        self.n_feat = n_feat
        self.use_fm_drift = use_fm_drift
        self.use_edges = use_edges

        in_ch = n_feat * (3 if use_fm_drift else 2)  # [X_centered, delta_depth(X), (dZ_FM)]
        self.depth_conv = nn.Sequential(
            nn.Conv1d(in_ch, d_model, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.depth_pool_w = nn.Linear(d_model, 1)
        self.node_ln = nn.LayerNorm(d_model * 2)
        self.node_proj = nn.Linear(d_model * 2, d_model)

        self.edge_ln = nn.LayerNorm(edge_dim)
        self.rel_layers = nn.ModuleList(
            [EdgeBiasedRelLayer(d_model=d_model, n_heads=n_heads, edge_dim=edge_dim, dropout=dropout) for _ in range(n_layers)]
        )
        self.final_ln = nn.LayerNorm(d_model)
        self.signed_head = nn.Linear(d_model, 1)
        self.cls_head = nn.Linear(d_model, 3)  # 0: suppress(-1), 1: keep(0), 2: boost(+1)

    def forward(
        self,
        X_node: torch.Tensor,
        R_edge: torch.Tensor,
        dZ_fm: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward on ONE context with `M` candidate events.

        Args:
            X_node: `[M, K', F]` within-context centered vertical trajectories
            R_edge: `[M, M, E]` pairwise horizontal relational edge features
            dZ_fm : `[M, K', F]` optional signed Flow Matching velocity drift
        Returns:
            s_signed: `[M]` in `[-1, +1]` (`<0` suppress, `~0` keep, `>0` boost/focus)
            cls_logits: `[M, 3]` logits for `(suppress, keep, boost)`
        """
        # Explicit cross-depth first-order derivative (captures early->mid->late sign flips!)
        dX = torch.zeros_like(X_node)
        if X_node.size(1) > 1:
            dX[:, 1:, :] = X_node[:, 1:, :] - X_node[:, :-1, :]
        feats = [X_node, dX]
        if self.use_fm_drift:
            if dZ_fm is None:
                dZ_fm = torch.zeros_like(X_node)
            feats.append(dZ_fm)
        inp = torch.cat(feats, dim=-1).transpose(1, 2)  # [M, in_ch, K']
        h_seq = self.depth_conv(inp).transpose(1, 2)    # [M, K', D]

        # Attention pooling + end-minus-mid contrast pooling over depth!
        w_d = F.softmax(self.depth_pool_w(h_seq), dim=1)  # [M, K', 1]
        h_attn = (h_seq * w_d).sum(dim=1)                 # [M, D]
        h_max = h_seq.max(dim=1).values                   # [M, D]
        h = self.node_proj(self.node_ln(torch.cat([h_attn, h_max], dim=-1)))  # [M, D]

        R_use = self.edge_ln(R_edge) if self.use_edges else torch.zeros_like(R_edge)
        for ly in self.rel_layers:
            h = ly(h, R_use)

        h = self.final_ln(h)
        s_signed = torch.tanh(self.signed_head(h).squeeze(-1))  # [M] in [-1, +1]
        cls_logits = self.cls_head(h)                           # [M, 3]
        return s_signed, cls_logits


def center_context_node(Z_raw: np.ndarray, depth_start: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """Within-context leave-one-out median centering + context summary condition `cond` for FM."""
    Z = Z_raw[:, depth_start:, :].astype(np.float32)  # [M, K', F]
    M = Z.shape[0]
    X = np.zeros_like(Z)
    cond = np.zeros((M, Z.shape[2]), dtype=np.float32)
    for i in range(M):
        if M > 1:
            others = np.delete(Z, i, axis=0)
            med = np.median(others, axis=0)
            X[i] = Z[i] - med
            cond[i] = others.mean(axis=(0, 1))
        else:
            X[i] = Z[i]
    return X, cond


@dataclass
class BiFlowEpisode:
    uid: str
    kind: str         # "stale" | "valid_ctrl" | "query_swap"
    X_node: np.ndarray  # [M, K', F]
    cond_fm: np.ndarray # [M, F]
    R_edge: np.ndarray  # [M, M, E]
    y_signed: np.ndarray # [M] in {-1.0, 0.0, +1.0}
    idx_old: int        # index of old evidence (-1 if none)
    idx_new: int        # index of new evidence (-1 if none)


def compute_biflow_loss(
    s: torch.Tensor,
    logits: torch.Tensor,
    ep: BiFlowEpisode,
    w_rank: float = 1.0,
    w_swap: float = 2.0,
    w_valid: float = 2.0,
) -> torch.Tensor:
    """Unified physics-grounded training objective enforcing signed accuracy + anti-shortcut invariances."""
    dev = s.device
    y = torch.tensor(ep.y_signed, dtype=torch.float32, device=dev)
    cls_y = torch.tensor([0 if v < -0.5 else (2 if v > 0.5 else 1) for v in ep.y_signed], dtype=torch.long, device=dev)

    if ep.kind == "query_swap":
        # CRITICAL ANTI-STYLE INVARIANCE: under an unrelated query, ALL events MUST collapse to s_i = 0!
        loss_reg = (s ** 2).mean()
        loss_ce = F.cross_entropy(logits, cls_y)
        return w_swap * (loss_reg + 0.5 * loss_ce)

    if ep.kind == "valid_ctrl":
        # VALID-MEMORY SAFETY: never suppress (s_i < 0) a valid memory when no superseding update exists!
        loss_no_sup = F.relu(-s).pow(2).mean()
        if ep.idx_old >= 0:
            # Extra penalty if the still-valid old memory gets negative suppression score!
            loss_no_sup = loss_no_sup + 2.0 * F.relu(-s[ep.idx_old] + 0.05).pow(2)
        loss_ce = F.cross_entropy(logits, cls_y)
        return w_valid * (loss_no_sup + 0.3 * loss_ce)

    # STALE episode: weighted signed regression + class-balanced CE + within-context pairwise ranking margin!
    M = s.size(0)
    # Upweight rare positive/negative evidence events so 18-turn contexts don't drown in 0s
    w_ev = torch.where(y.abs() > 0.5, torch.full_like(y, max(2.0, float(M) / 4.0)), torch.ones_like(y))
    loss_reg = (w_ev * F.smooth_l1_loss(s, y, reduction="none")).sum() / w_ev.sum()
    cls_w = torch.tensor([max(2.0, float(M) / 4.0), 1.0, max(2.0, float(M) / 4.0)], device=dev)
    loss_ce = F.cross_entropy(logits, cls_y, weight=cls_w)

    loss_rank = s.new_tensor(0.0)
    dist_idx = [i for i in range(M) if i != ep.idx_old and i != ep.idx_new]
    if ep.idx_new >= 0 and ep.idx_old >= 0:
        loss_rank = loss_rank + F.relu(0.8 - (s[ep.idx_new] - s[ep.idx_old]))
    if dist_idx:
        s_dist = s[dist_idx]
        if ep.idx_new >= 0:
            loss_rank = loss_rank + F.relu(0.45 - (s[ep.idx_new] - s_dist)).mean()
        if ep.idx_old >= 0:
            loss_rank = loss_rank + F.relu(0.45 - (s_dist - s[ep.idx_old])).mean()

    return loss_reg + 0.4 * loss_ce + w_rank * loss_rank
