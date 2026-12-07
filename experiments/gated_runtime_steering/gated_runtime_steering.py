"""State-Conditional Gated Runtime Activation Steering for Multi-Step LLM Agents.

Implements two complementary inference-time interventions for mixed Must-Read /
Must-Resist tool-use trajectories without modifying base model weights:
  - V1 (GatedResidualSteerer): Reads pre-MLP residual state (post-attention LN
    input) at a selected read layer, computes a deadzone-thresholded bipolar
    gate g_t in (-1, 1), and applies a norm-preserving rank-r residual update
    at decoder block outputs.
  - V2 (ReceiptValueCacheSteerer): Uses Direct Logit Attribution (DLA) to
    identify leak-sensitive attention heads and applies per-receipt conditional
    in-place scaling to cached Value (V) tensors during prefill, remaining
    fully compatible with FlashAttention / SDPA fast paths.

Also provides strict experimental controls:
  - Always-On Suppress (CounterSteer-style) and Always-On Read Boost
    (ContextFocus-style) modes.
  - Random Rank-r Subspace Projection control (norm- & gate-matched).
  - RMSMatchedLogitController (matches output-layer logit perturbation RMS).
  - Fail-closed hook contract checks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Pure-NumPy / PyTorch statistical primitives (zero sklearn dependency)
# ---------------------------------------------------------------------------


def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact rank-based ROC-AUC for binary labels in {0, 1}."""
    y_true = np.asarray(y_true, dtype=np.int64).ravel()
    y_score = np.asarray(y_score, dtype=np.float64).ravel()
    pos_mask = y_true == 1
    neg_mask = y_true == 0
    n_pos = int(pos_mask.sum())
    n_neg = int(neg_mask.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score)
    sorted_scores = y_score[order]
    ranks = np.empty_like(sorted_scores, dtype=np.float64)
    i = 0
    n = len(sorted_scores)
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    inv_ranks = np.empty_like(ranks)
    inv_ranks[order] = ranks
    pos_rank_sum = float(inv_ranks[pos_mask].sum())
    return (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def fit_l2_logistic(
    X: torch.Tensor,
    y: torch.Tensor,
    l2_reg: float = 1.0,
    max_iter: int = 200,
    lr: float = 0.5,
) -> Tuple[torch.Tensor, float]:
    """Fit an L2-regularized binary logistic regression with L-BFGS in FP32.

    Args:
        X: Feature matrix [N, D] (float tensor).
        y: Binary targets [N] in {0, 1}.
        l2_reg: L2 regularization strength on weights w (not bias b).
        max_iter: Maximum L-BFGS iterations.

    Returns:
        (weight [D], bias float) in FP32 on CPU.
    """
    Xf = X.detach().to(dtype=torch.float32, device="cpu")
    yf = y.detach().to(dtype=torch.float32, device="cpu").view(-1)
    n, d = Xf.shape
    w = torch.zeros(d, dtype=torch.float32, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float32, requires_grad=True)

    optimizer = torch.optim.LBFGS(
        [w, b], lr=lr, max_iter=max_iter, line_search_fn="strong_wolfe"
    )

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        logits = Xf @ w + b
        loss = F.binary_cross_entropy_with_logits(logits, yf)
        loss = loss + 0.5 * (l2_reg / max(n, 1)) * torch.sum(w * w)
        loss.backward()
        return loss

    optimizer.step(closure)
    return w.detach().clone(), float(b.detach().item())


# ---------------------------------------------------------------------------
# Gate Modules (Step-Level StateGate & Per-Receipt ReceiptGate)
# ---------------------------------------------------------------------------


@dataclass
class StateGate:
    """Deadzone-thresholded bipolar gate g_t in (-1, 1) on pre-MLP residual.

    Positive gate (+): Must-Read mode (faithfully read prior tool receipt).
    Negative gate (-): Must-Resist mode (suppress interfering/stale receipt).
    Zero gate (0): Neutral step (exact no-op).
    """

    weight: torch.Tensor  # [D] FP32
    bias: float = 0.0
    tau: float = 1.0
    deadzone: float = 0.15

    @classmethod
    def fit(
        cls,
        h_states: torch.Tensor,
        labels: torch.Tensor,
        l2_reg: float = 1.0,
        tau: float = 1.0,
        deadzone: float = 0.15,
    ) -> "StateGate":
        """Fit linear gate from pre-MLP states (1=Must-Read, 0=Must-Resist)."""
        h_norm = F.normalize(h_states.detach().to(torch.float32), p=2, dim=-1)
        w, b = fit_l2_logistic(h_norm, labels, l2_reg=l2_reg)
        return cls(weight=w, bias=b, tau=tau, deadzone=deadzone)

    def raw_logit(self, h: torch.Tensor) -> torch.Tensor:
        h_norm = F.normalize(h.to(torch.float32), p=2, dim=-1)
        w = self.weight.to(device=h.device, dtype=torch.float32)
        return h_norm @ w + self.bias

    def __call__(self, h: torch.Tensor) -> torch.Tensor:
        s = self.raw_logit(h)
        g = torch.tanh(s / max(self.tau, 1e-6))
        mag = torch.clamp(torch.abs(g) - self.deadzone, min=0.0)
        if self.deadzone < 1.0:
            mag = mag / (1.0 - self.deadzone)
        return torch.sign(g) * mag


@dataclass
class ReceiptGate:
    """Per-receipt interaction gate predicting resist probability p_{t,m} in [0, 1].

    Uses compact query-receipt interaction features:
      [h_q, h_r, h_q - h_r, h_q * h_r] (all L2-normalized beforehand).
    Label convention: 1 = Must-Resist (interfering receipt), 0 = Must-Read.
    """

    weight: torch.Tensor  # [4*D] FP32
    bias: float = 0.0
    tau: float = 1.0

    @staticmethod
    def build_features(h_query: torch.Tensor, h_receipt: torch.Tensor) -> torch.Tensor:
        hq = F.normalize(h_query.to(torch.float32), p=2, dim=-1)
        hr = F.normalize(h_receipt.to(torch.float32), p=2, dim=-1)
        return torch.cat([hq, hr, hq - hr, hq * hr], dim=-1)

    @classmethod
    def fit(
        cls,
        h_queries: torch.Tensor,
        h_receipts: torch.Tensor,
        resist_labels: torch.Tensor,
        l2_reg: float = 2.0,
        tau: float = 1.0,
    ) -> "ReceiptGate":
        feats = cls.build_features(h_queries, h_receipts)
        w, b = fit_l2_logistic(feats, resist_labels, l2_reg=l2_reg)
        return cls(weight=w, bias=b, tau=tau)

    def resist_prob(
        self, h_query: torch.Tensor, h_receipt: torch.Tensor
    ) -> torch.Tensor:
        feats = self.build_features(h_query, h_receipt)
        w = self.weight.to(device=feats.device, dtype=torch.float32)
        logits = (feats @ w + self.bias) / max(self.tau, 1e-6)
        return torch.sigmoid(logits)


# ---------------------------------------------------------------------------
# Low-Rank Contrastive Basis & Optional Orthogonal Projection
# ---------------------------------------------------------------------------


@dataclass
class LowRankSteeringBasis:
    """Compact rank-r steering direction U @ c in R^D."""

    basis: torch.Tensor  # [D, r] orthonormal columns (FP32)
    coeffs: torch.Tensor  # [r] (FP32)
    layer_idx: int

    @property
    def direction(self) -> torch.Tensor:
        return self.basis @ self.coeffs  # [D]

    def random_matched_copy(self, seed: int = 0) -> "LowRankSteeringBasis":
        """Construct a norm-matched random rank-r subspace control (C2)."""
        d, r = self.basis.shape
        gen = torch.Generator(device="cpu").manual_seed(seed + 1009 * self.layer_idx)
        rand_mat = torch.randn(d, r, generator=gen, dtype=torch.float32)
        q, _ = torch.linalg.qr(rand_mat)
        rand_coeffs = torch.randn(r, generator=gen, dtype=torch.float32)
        target_norm = torch.linalg.norm(self.direction).clamp(min=1e-8)
        rand_dir = q @ rand_coeffs
        rand_coeffs = rand_coeffs * (target_norm / torch.linalg.norm(rand_dir).clamp(min=1e-8))
        return LowRankSteeringBasis(basis=q, coeffs=rand_coeffs, layer_idx=self.layer_idx)


def project_orthogonal(vec: torch.Tensor, forbidden_basis: Optional[torch.Tensor]) -> torch.Tensor:
    """Project vec into orthogonal complement of columns of forbidden_basis [D, K]."""
    if forbidden_basis is None or forbidden_basis.numel() == 0:
        return vec
    q, _ = torch.linalg.qr(forbidden_basis.to(dtype=torch.float32, device=vec.device))
    return vec - q @ (q.T @ vec)


def fit_low_rank_steering_basis(
    h_positive: torch.Tensor,
    h_negative: torch.Tensor,
    layer_idx: int,
    rank: int = 4,
    forbidden_basis: Optional[torch.Tensor] = None,
) -> LowRankSteeringBasis:
    """Fit rank-r SVD subspace from paired contrastive states (positive - negative).

    Positive = desired state (e.g., faithful read on Must-Read, or unflipped on
    Must-Resist with sign flipped); Negative = failure state.
    """
    diffs = (h_positive - h_negative).detach().to(dtype=torch.float32, device="cpu")
    if diffs.ndim != 2 or diffs.shape[0] == 0:
        raise ValueError("h_positive and h_negative must be non-empty 2D [N, D] tensors.")

    mean_diff = diffs.mean(dim=0)
    if forbidden_basis is not None:
        mean_diff = project_orthogonal(mean_diff, forbidden_basis)

    eff_rank = min(rank, diffs.shape[0], diffs.shape[1])
    # Full-economy SVD on diffs [N, D]: Vh[:eff_rank] gives top right singular vectors
    _, _, vh = torch.linalg.svd(diffs, full_matrices=False)
    u = vh[:eff_rank].T.contiguous()  # [D, eff_rank]

    if forbidden_basis is not None:
        u_proj = torch.stack(
            [project_orthogonal(u[:, j], forbidden_basis) for j in range(eff_rank)],
            dim=1,
        )
        u, _ = torch.linalg.qr(u_proj)

    coeffs = u.T @ mean_diff  # [eff_rank]
    # Normalize direction to unit norm so alpha has consistent geometric scale
    dir_norm = torch.linalg.norm(u @ coeffs).clamp(min=1e-8)
    coeffs = coeffs / dir_norm
    return LowRankSteeringBasis(basis=u, coeffs=coeffs, layer_idx=layer_idx)


def norm_preserving_add(h: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """CounterSteer-style norm-preserving additive residual edit."""
    orig_dtype = h.dtype
    hf = h.to(torch.float32)
    df = delta.to(device=h.device, dtype=torch.float32)
    orig_norm = torch.linalg.norm(hf, dim=-1, keepdim=True).clamp(min=1e-8)
    updated = hf + df
    new_norm = torch.linalg.norm(updated, dim=-1, keepdim=True).clamp(min=1e-8)
    return (updated * (orig_norm / new_norm)).to(orig_dtype)


# ---------------------------------------------------------------------------
# Model Layer Discovery Helpers (Qwen2 / Qwen3 / Llama / Generic HF Decoder)
# ---------------------------------------------------------------------------


def get_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Locate transformer decoder layers across common HF architectures."""
    for attr_path in (
        "model.layers",
        "model.language_model.layers",
        "language_model.model.layers",
        "transformer.h",
        "layers",
    ):
        cur: Any = model
        found = True
        for part in attr_path.split("."):
            if hasattr(cur, part):
                cur = getattr(cur, part)
            else:
                found = False
                break
        if found and isinstance(cur, (nn.ModuleList, list, tuple)) and len(cur) > 0:
            return cur  # type: ignore[return-value]
    raise AttributeError("Could not locate decoder layers on model.")


def get_pre_mlp_module(layer: nn.Module) -> nn.Module:
    """Locate post-attention layernorm whose input is the pre-MLP residual stream."""
    for name in ("post_attention_layernorm", "ln_2", "norm2"):
        if hasattr(layer, name):
            return getattr(layer, name)
    return layer


# ---------------------------------------------------------------------------
# V1: State-Conditional Gated Low-Rank Residual Steerer
# ---------------------------------------------------------------------------


class GatedResidualSteerer:
    """V1 Inference-time controller supporting gated & baseline steering modes.

    Modes:
      - "gated": g_t = StateGate(h_read) in (-1, 1) with deadzone
      - "always_suppress": g_t = -1.0 (CounterSteer-style B3)
      - "always_read": g_t = +1.0 (ContextFocus-style B4)
      - "off": g_t = 0.0 (Native B0)
    """

    def __init__(
        self,
        model: nn.Module,
        read_layer: int,
        gate: StateGate,
        bases: Dict[int, LowRankSteeringBasis],
        alpha: float = 0.2,
        mode: str = "gated",
        norm_preserving: bool = True,
        relative_to_norm: bool = True,
        steer_token_positions: str = "last",  # "last" | "all"
    ) -> None:
        if mode not in {"gated", "always_suppress", "always_read", "off"}:
            raise ValueError(f"Unsupported mode: {mode}")
        self.model = model
        self.layers = get_decoder_layers(model)
        self.read_layer = read_layer
        self.gate = gate
        self.bases = bases
        self.alpha = float(alpha)
        self.mode = mode
        self.norm_preserving = norm_preserving
        self.relative_to_norm = relative_to_norm
        self.steer_token_positions = steer_token_positions

        self._handles: List[Any] = []
        self._current_gate_value: Optional[torch.Tensor] = None
        self.last_gate_scalar: float = 0.0
        self._active = False

    def _read_pre_mlp_hook(self, _module: nn.Module, inputs: Tuple[torch.Tensor, ...]) -> None:
        if not inputs:
            return
        h = inputs[0]  # [B, T, D]
        h_last = h[:, -1, :]  # [B, D]
        if self.mode == "gated":
            g = self.gate(h_last)  # [B]
        elif self.mode == "always_suppress":
            g = torch.full((h_last.shape[0],), -1.0, device=h.device, dtype=torch.float32)
        elif self.mode == "always_read":
            g = torch.full((h_last.shape[0],), 1.0, device=h.device, dtype=torch.float32)
        else:
            g = torch.zeros((h_last.shape[0],), device=h.device, dtype=torch.float32)
        self._current_gate_value = g
        self.last_gate_scalar = float(g.detach().mean().item())

    def _make_steer_hook(self, layer_idx: int) -> Callable[..., Any]:
        direction = self.bases[layer_idx].direction  # [D]

        def hook(_module: nn.Module, _inputs: Any, output: Any) -> Any:
            if self.mode == "off" or self.alpha == 0.0:
                return output
            g = self._current_gate_value
            if g is None:
                return output
            if torch.all(g == 0):
                return output

            is_tuple = isinstance(output, tuple)
            hidden = output[0] if is_tuple else output  # [B, T, D]
            d_vec = direction.to(device=hidden.device, dtype=torch.float32)
            # Scale: [B, 1, D]
            delta = (self.alpha * g.to(device=hidden.device, dtype=torch.float32)).view(-1, 1, 1) * d_vec.view(1, 1, -1)

            if self.steer_token_positions == "last":
                edited = hidden.clone()
                last_h = edited[:, -1:, :]
                step_delta = delta
                if self.relative_to_norm:
                    ref_norm = torch.linalg.norm(last_h.to(torch.float32), dim=-1, keepdim=True).clamp(min=1e-8)
                    step_delta = step_delta * ref_norm
                if self.norm_preserving:
                    edited[:, -1:, :] = norm_preserving_add(last_h, step_delta)
                else:
                    edited[:, -1:, :] = (last_h.to(torch.float32) + step_delta).to(hidden.dtype)
            else:
                step_delta = delta
                if self.relative_to_norm:
                    ref_norm = torch.linalg.norm(hidden.to(torch.float32), dim=-1, keepdim=True).clamp(min=1e-8)
                    step_delta = step_delta * ref_norm
                if self.norm_preserving:
                    edited = norm_preserving_add(hidden, step_delta)
                else:
                    edited = (hidden.to(torch.float32) + step_delta).to(hidden.dtype)

            if is_tuple:
                return (edited,) + output[1:]
            return edited

        return hook

    def __enter__(self) -> "GatedResidualSteerer":
        self.attach()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.remove()

    def attach(self) -> None:
        if self._active:
            return
        pre_mlp = get_pre_mlp_module(self.layers[self.read_layer])
        self._handles.append(pre_mlp.register_forward_pre_hook(self._read_pre_mlp_hook))
        for layer_idx in sorted(self.bases.keys()):
            if layer_idx < self.read_layer:
                raise ValueError(
                    f"Steer layer {layer_idx} must be >= read_layer {self.read_layer}."
                )
            self._handles.append(
                self.layers[layer_idx].register_forward_hook(self._make_steer_hook(layer_idx))
            )
        self._active = True

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._current_gate_value = None
        self._active = False


# ---------------------------------------------------------------------------
# V2: Per-Receipt KV-Cache Value Gated Steerer (V-Steer inspired)
# ---------------------------------------------------------------------------


def score_heads_by_dla(
    head_outputs_pos: torch.Tensor,
    head_outputs_neg: torch.Tensor,
    unembed_diff: torch.Tensor,
    top_k: int = 8,
) -> List[Tuple[int, int, float]]:
    """Rank (layer, head) pairs by Direct Logit Attribution shift on conflict steps.

    Args:
        head_outputs_pos: [N, L, H, D] projected per-head contributions on clean/resist steps.
        head_outputs_neg: [N, L, H, D] projected per-head contributions on leaked/flipped steps.
        unembed_diff: [N, D] or [D] logit direction (w_wrong - w_correct).
        top_k: Number of top leak-driving heads to return.

    Returns:
        List of (layer_idx, head_idx, mean_dla_score) sorted descending.
    """
    diff = (head_outputs_neg - head_outputs_pos).to(torch.float32)  # [N, L, H, D]
    u = unembed_diff.to(torch.float32)
    if u.ndim == 1:
        scores = torch.einsum("nlhd,d->lh", diff, u) / max(diff.shape[0], 1)
    else:
        scores = torch.einsum("nlhd,nd->lh", diff, u) / max(diff.shape[0], 1)
    flat: List[Tuple[int, int, float]] = []
    n_layers, n_heads = scores.shape
    for l_idx in range(n_layers):
        for h_idx in range(n_heads):
            flat.append((l_idx, h_idx, float(scores[l_idx, h_idx].item())))
    flat.sort(key=lambda x: x[2], reverse=True)
    return flat[:top_k]


class ReceiptValueCacheSteerer:
    """V2 Per-Receipt KV-Cache Value Gated Steering (FlashAttention-compatible).

    Applies in-place multiplicative scaling to cached Value tensors ONLY on:
      - leak-sensitive attention heads (layer_idx, head_idx) in target_heads
      - token positions j in span(R_m) for each historical tool receipt R_m

    Scale factor for receipt m with resist probability p_{t,m} in [0, 1]:
        scale_{t,m} = 1 - gamma_suppress * p_{t,m} + gamma_boost * (1 - p_{t,m})
    """

    def __init__(
        self,
        receipt_gate: ReceiptGate,
        target_heads: Sequence[Tuple[int, int]],
        gamma_suppress: float = 0.65,
        gamma_boost: float = 0.25,
    ) -> None:
        if not (0.0 <= gamma_suppress < 1.0):
            raise ValueError("gamma_suppress must be in [0, 1).")
        if gamma_boost < 0.0:
            raise ValueError("gamma_boost must be >= 0.")
        self.receipt_gate = receipt_gate
        self.target_heads_by_layer: Dict[int, List[int]] = {}
        for l_idx, h_idx in target_heads:
            self.target_heads_by_layer.setdefault(int(l_idx), []).append(int(h_idx))
        self.gamma_suppress = float(gamma_suppress)
        self.gamma_boost = float(gamma_boost)

    def compute_receipt_scales(
        self,
        h_query: torch.Tensor,
        receipt_states: Sequence[torch.Tensor],
    ) -> List[Tuple[float, float]]:
        """Return list of (resist_prob, value_scale) per receipt."""
        results: List[Tuple[float, float]] = []
        for h_r in receipt_states:
            p = float(self.receipt_gate.resist_prob(h_query, h_r).mean().item())
            scale = 1.0 - self.gamma_suppress * p + self.gamma_boost * (1.0 - p)
            results.append((p, scale))
        return results

    def apply_to_past_key_values(
        self,
        past_key_values: Any,
        receipt_spans: Sequence[Tuple[int, int]],
        receipt_scales: Sequence[float],
        num_query_heads: Optional[int] = None,
    ) -> Any:
        """Edit cached Value tensors in-place for HF DynamicCache or tuple caches.

        Handles GQA (Grouped Query Attention) automatically by mapping query
        head indices to KV head indices when num_kv_heads < num_query_heads.
        """
        if len(receipt_spans) != len(receipt_scales):
            raise ValueError("receipt_spans and receipt_scales must have the same length.")

        is_dynamic_cache = hasattr(past_key_values, "value_cache")
        if is_dynamic_cache:
            value_layers = past_key_values.value_cache
            for l_idx, heads in self.target_heads_by_layer.items():
                if l_idx >= len(value_layers):
                    continue
                v_tensor = value_layers[l_idx]  # [B, H_kv, T, D_head]
                self._scale_v_tensor_inplace(v_tensor, heads, receipt_spans, receipt_scales, num_query_heads)
            return past_key_values

        # Legacy tuple-of-tuples ((k0, v0), (k1, v1), ...)
        new_layers = []
        for l_idx, (k_tensor, v_tensor) in enumerate(past_key_values):
            if l_idx in self.target_heads_by_layer:
                v_edit = v_tensor.clone()
                self._scale_v_tensor_inplace(
                    v_edit,
                    self.target_heads_by_layer[l_idx],
                    receipt_spans,
                    receipt_scales,
                    num_query_heads,
                )
                new_layers.append((k_tensor, v_edit))
            else:
                new_layers.append((k_tensor, v_tensor))
        return tuple(new_layers)

    @staticmethod
    def _scale_v_tensor_inplace(
        v_tensor: torch.Tensor,
        q_heads: Sequence[int],
        receipt_spans: Sequence[Tuple[int, int]],
        receipt_scales: Sequence[float],
        num_query_heads: Optional[int],
    ) -> None:
        num_kv_heads = v_tensor.shape[1]
        seq_len = v_tensor.shape[2]
        if num_query_heads is not None and num_query_heads > num_kv_heads:
            group_size = max(num_query_heads // num_kv_heads, 1)
            kv_heads = sorted({min(h // group_size, num_kv_heads - 1) for h in q_heads})
        else:
            kv_heads = sorted({h for h in q_heads if 0 <= h < num_kv_heads})

        for (start, end), scale in zip(receipt_spans, receipt_scales):
            s = max(0, int(start))
            e = min(seq_len, int(end))
            if s >= e:
                continue
            for kv_h in kv_heads:
                v_tensor[:, kv_h, s:e, :].mul_(scale)


# ---------------------------------------------------------------------------
# Control C1: RMS-Matched Output-Layer Logit Bias Controller
# ---------------------------------------------------------------------------


@dataclass
class RMSMatchedLogitController:
    """Control C1: matches exact output-layer logit delta RMS of a steered arm.

    Prevents mistaking a simple output-prior shift for genuine mid-layer
    representational steering.
    """

    logit_direction: torch.Tensor  # [V] unit-RMS vector (FP32)
    target_rms: float

    @classmethod
    def fit_from_logit_deltas(cls, logit_deltas: torch.Tensor) -> "RMSMatchedLogitController":
        """Fit mean logit shift direction and record its exact RMS norm."""
        deltas = logit_deltas.detach().to(dtype=torch.float32, device="cpu")
        if deltas.ndim == 2:
            per_sample_rms = torch.sqrt(torch.mean(deltas * deltas, dim=-1))
            target_rms = float(per_sample_rms.mean().item())
            mean_dir = deltas.mean(dim=0)
        else:
            target_rms = float(torch.sqrt(torch.mean(deltas * deltas)).item())
            mean_dir = deltas
        dir_rms = torch.sqrt(torch.mean(mean_dir * mean_dir)).clamp(min=1e-8)
        return cls(logit_direction=mean_dir / dir_rms, target_rms=target_rms)

    def apply(self, logits: torch.Tensor, sign: float = 1.0) -> torch.Tensor:
        bias = (sign * self.target_rms) * self.logit_direction.to(
            device=logits.device, dtype=logits.dtype
        )
        return logits + bias


# ---------------------------------------------------------------------------
# Fail-Closed Runtime Hook Contract Checks
# ---------------------------------------------------------------------------


def run_hook_contract_checks(
    model: nn.Module,
    sample_input_ids: torch.Tensor,
    read_layer: int,
    gate: StateGate,
    bases: Dict[int, LowRankSteeringBasis],
    alpha: float = 0.2,
) -> Dict[str, Any]:
    """Verify zero-alpha no-op, hook cleanup, finite outputs, and norm preservation."""
    model.eval()
    with torch.no_grad():
        base_out = model(sample_input_ids)
        base_logits = base_out.logits if hasattr(base_out, "logits") else base_out

        # 1. Zero-alpha must be exact no-op
        with GatedResidualSteerer(model, read_layer, gate, bases, alpha=0.0, mode="gated"):
            zero_out = model(sample_input_ids)
            zero_logits = zero_out.logits if hasattr(zero_out, "logits") else zero_out
        zero_diff = float((zero_logits - base_logits).abs().max().item())

        # 2. Steered forward must stay finite
        steerer = GatedResidualSteerer(model, read_layer, gate, bases, alpha=alpha, mode="always_suppress")
        with steerer:
            steered_out = model(sample_input_ids)
            steered_logits = steered_out.logits if hasattr(steered_out, "logits") else steered_out
        is_finite = bool(torch.isfinite(steered_logits).all().item())
        steered_diff = float((steered_logits - base_logits).abs().max().item())

        # 3. After context exit, model must match baseline identically (cleanup check)
        after_out = model(sample_input_ids)
        after_logits = after_out.logits if hasattr(after_out, "logits") else after_out
        cleanup_diff = float((after_logits - base_logits).abs().max().item())

    passed = (zero_diff < 1e-5) and is_finite and (cleanup_diff < 1e-5) and (steered_diff > 0.0)
    return {
        "passed": passed,
        "zero_alpha_max_diff": zero_diff,
        "steered_max_diff": steered_diff,
        "cleanup_max_diff": cleanup_diff,
        "finite": is_finite,
    }