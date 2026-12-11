#!/usr/bin/env python3
"""
Production-Ready Streaming D3 + D5 Multi-Turn KV Routing Engine (v12-fixed, Zero-Oracle Closed Loop).

Closes the full detection-to-intervention loop with REAL frozen `d3_listwise_gate.pt`:
  1. Compact Per-Span Incremental Hidden-State Cache (~16-32 KB/span):
     When a turn is first prefilled, caches ONLY L2-normalized `mean_vecs` and `last_vecs`
     at `rcpt_layers` (e.g., L16+L20) in float16 — ZERO re-prefill of historical hidden states
     on future turns.
  2. Exact Frozen D3 Incremental Scoring (`score_spans_with_d3`):
     Mathematically identical to full-sequence `score_units_d3` in `d3_rope_unified.py`,
     computing exact `hq`, `hc`, group-centered `hm_mean`/`hm_last`, and `4*n_layers+1`
     cosine/position scalars strictly from cached span vectors + the new turn's last-token `hq`.
  3. Differential Reversible RoPE State Machine (`step_with_d3` / `sync_kv_to_targets`):
     Tracks `current_delta[span_id]` and applies ONLY `delta_diff = target_delta - current_delta`:
       - Isolate conflicting span:  0 -> -4096 * p_u
       - Restore on historical Q:  -4096 * p_u -> 0 (0ms exact inverse rotation!)
       - Unchanged state:           0.00ms no-op
  4. Multi-Tenant Shared-Prefix Read-Only Guard (CoW / Auto-D2 Fallback):
     Spans overlapping `readonly_prefix_len` are NEVER mutated in-place; instead they are
     returned in `readonly_d2_spans` for read-only D2 Log-Prior attention bias.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F


@dataclass
class SpanRecord:
    span_id: str
    token_start: int
    token_end: int
    role: str
    # L2-normalized per-probe-layer vectors cached in float16 on CPU (~16-32 KB total)
    mean_vecs: Optional[List[torch.Tensor]] = None
    last_vecs: Optional[List[torch.Tensor]] = None
    current_delta: float = 0.0
    last_prob: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_tokens(self) -> int:
        return max(0, self.token_end - self.token_start)

    @property
    def vector_bytes(self) -> int:
        total = 0
        for lst in (self.mean_vecs, self.last_vecs):
            if lst:
                for t in lst:
                    total += int(t.numel() * t.element_size())
        return total


def split_span_into_chunks(
    token_start: int,
    token_end: int,
    chunk_tokens: int = 128,
    min_tail_tokens: int = 32,
) -> List[Tuple[int, int]]:
    """Splits long spans (> chunk_tokens) into fine-grained sub-chunks to prevent collateral aging."""
    length = token_end - token_start
    if length <= 0:
        return []
    if chunk_tokens <= 0 or length <= chunk_tokens:
        return [(token_start, token_end)]
    chunks: List[Tuple[int, int]] = []
    cur = token_start
    while cur < token_end:
        nxt = min(token_end, cur + chunk_tokens)
        if token_end - nxt < min_tail_tokens and nxt < token_end:
            nxt = token_end
        chunks.append((cur, nxt))
        cur = nxt
    return chunks


class LayerHiddenHookCollector:
    """Lightweight forward-pre-hook collector capturing pre-MLP `rcpt_layers` hidden states (exact D3 alignment)."""

    def __init__(self, model: Any, layer_indices: Sequence[int]) -> None:
        self.layer_indices = [int(i) for i in layer_indices]
        self.buffers: Dict[int, torch.Tensor] = {}
        self._handles: List[Any] = []
        layers = model.model.layers if hasattr(model, "model") and hasattr(model.model, "layers") else model.layers
        for li in self.layer_indices:
            layer_mod = layers[li]
            target_mod = getattr(layer_mod, "post_attention_layernorm", None)
            if target_mod is not None:
                def _make_pre_hook(layer_id: int):
                    def _pre_hook(_mod, inp):
                        h = inp[0]
                        self.buffers[layer_id] = h[0].detach().to(dtype=torch.float16, device="cpu")
                    return _pre_hook
                self._handles.append(target_mod.register_forward_pre_hook(_make_pre_hook(li)))
            else:
                def _make_hook(layer_id: int):
                    def _hook(_mod, _inp, out):
                        h = out[0] if isinstance(out, tuple) else out
                        self.buffers[layer_id] = h[0].detach().to(dtype=torch.float16, device="cpu")
                    return _hook
                self._handles.append(layer_mod.register_forward_hook(_make_hook(li)))

    def get_ordered_list(self) -> List[torch.Tensor]:
        return [self.buffers[li] for li in self.layer_indices]

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self.buffers.clear()


class StreamingD3D5Session:
    """
    Closed-loop multi-turn KV session manager integrating REAL frozen D3 scoring
    with the Differential Reversible RoPE State Machine and CoW read-only prefix guard.
    """

    def __init__(
        self,
        *,
        delta_age: float = -4096.0,
        rope_theta: float = 1000000.0,
        start_layer_frac: float = 0.15,
        readonly_prefix_len: int = 0,
        chunk_tokens: int = 128,
        d2_eps: float = 0.05,
    ) -> None:
        self.delta_age = float(delta_age)
        self.rope_theta = float(rope_theta)
        self.start_layer_frac = float(start_layer_frac)
        self.readonly_prefix_len = int(readonly_prefix_len)
        self.chunk_tokens = int(chunk_tokens)
        self.d2_eps = float(d2_eps)
        self.spans: Dict[str, SpanRecord] = {}
        self.span_order: List[str] = []
        self.history_ops: List[Dict[str, Any]] = []

    def register_turn_spans(
        self,
        base_id: str,
        token_start: int,
        token_end: int,
        role: str = "tool",
        rcpt_layer_h_list: Optional[Sequence[torch.Tensor]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> List[SpanRecord]:
        """
        Registers a newly prefilled span (chunking if > chunk_tokens) and caches ONLY
        the normalized `mean_vecs` and `last_vecs` per probe layer in float16.
        `rcpt_layer_h_list`: list of [seq_len, d_model] tensors for each layer in `rcpt_layers`.
        """
        chunks = split_span_into_chunks(token_start, token_end, chunk_tokens=self.chunk_tokens)
        created: List[SpanRecord] = []
        for idx, (s, e) in enumerate(chunks):
            sid = f"{base_id}_c{idx}" if len(chunks) > 1 else base_id
            m_vecs: Optional[List[torch.Tensor]] = None
            l_vecs: Optional[List[torch.Tensor]] = None
            if rcpt_layer_h_list is not None:
                m_vecs, l_vecs = [], []
                for h_layer in rcpt_layer_h_list:
                    seq_l = int(h_layer.shape[0])
                    if seq_l >= e:
                        seg = h_layer[s:e]
                    else:
                        rs = max(0, s - token_start)
                        re_ = min(seq_l, e - token_start)
                        seg = h_layer[rs:re_]
                    if seg.numel() > 0:
                        mv = F.normalize(seg.float().mean(dim=0), p=2, dim=-1).to(torch.float16).cpu()
                        lv = F.normalize(seg[-1].float(), p=2, dim=-1).to(torch.float16).cpu()
                    else:
                        mv = torch.zeros(h_layer.shape[-1], dtype=torch.float16)
                        lv = torch.zeros(h_layer.shape[-1], dtype=torch.float16)
                    m_vecs.append(mv)
                    l_vecs.append(lv)
            rec = SpanRecord(
                span_id=sid,
                token_start=s,
                token_end=e,
                role=role,
                mean_vecs=m_vecs,
                last_vecs=l_vecs,
                current_delta=0.0,
                metadata=dict(metadata or {}),
            )
            if sid not in self.spans:
                self.span_order.append(sid)
            self.spans[sid] = rec
            created.append(rec)
        return created

    def total_cached_vector_bytes(self) -> int:
        return sum(r.vector_bytes for r in self.spans.values())

    @torch.inference_mode()
    def score_spans_with_d3(
        self,
        gate_model: Any,
        hq_per_layer: Sequence[torch.Tensor],
        *,
        candidate_roles: Tuple[str, ...] = ("assistant", "tool"),
    ) -> Dict[str, float]:
        """
        Runs the EXACT frozen `LowRankBilinearListwiseGate` over cached span vectors
        without re-prefilling any historical hidden states!
        """
        cands = [
            self.spans[sid]
            for sid in self.span_order
            if self.spans[sid].role in candidate_roles
            and self.spans[sid].mean_vecs is not None
            and self.spans[sid].last_vecs is not None
        ]
        if not cands:
            return {}

        n_layers = len(hq_per_layer)
        hq_norm = [F.normalize(hq_per_layer[i].float().cpu(), p=2, dim=-1) for i in range(n_layers)]
        hq_cat = torch.cat(hq_norm, dim=-1)

        per_layer_means = [
            [c.mean_vecs[i].float() for c in cands]  # already L2-normalized at registration
            for i in range(n_layers)
        ]
        hc_per_layer = [
            F.normalize(torch.stack(ms, dim=0).mean(dim=0), p=2, dim=-1)
            for ms in per_layer_means
        ]
        hc_cat = torch.cat(hc_per_layer, dim=-1)

        hm_means, hm_lasts, scalar_rows = [], [], []
        m_cnt = len(cands)
        for r_i, rec in enumerate(cands):
            m_v = [per_layer_means[i][r_i] for i in range(n_layers)]
            l_v = [rec.last_vecs[i].float() for i in range(n_layers)]
            hm_means.append(torch.cat(m_v, dim=-1))
            hm_lasts.append(torch.cat(l_v, dim=-1))
            sc: List[float] = []
            for i in range(n_layers):
                sc.extend([
                    float((hq_norm[i] * m_v[i]).sum().item()),
                    float((m_v[i] * hc_per_layer[i]).sum().item()),
                    float((hq_norm[i] * l_v[i]).sum().item()),
                    float((l_v[i] * hc_per_layer[i]).sum().item()),
                ])
            sc.append((r_i + 1) / float(m_cnt))
            scalar_rows.append(sc)

        hq_t = hq_cat.unsqueeze(0).expand(m_cnt, -1).contiguous()
        hc_t = hc_cat.unsqueeze(0).expand(m_cnt, -1).contiguous()
        hm_t = torch.stack(hm_means, dim=0)
        hl_t = torch.stack(hm_lasts, dim=0)
        sc_t = torch.tensor(scalar_rows, dtype=torch.float32)

        dev = next(gate_model.parameters()).device
        probs = torch.sigmoid(
            gate_model(hq_t.to(dev), hm_t.to(dev), hl_t.to(dev), hc_t.to(dev), sc_t.to(dev))
        ).cpu().tolist()
        return {rec.span_id: float(p) for rec, p in zip(cands, probs)}

    def sync_kv_to_targets(
        self,
        past_key_values: Any,
        target_probs: Dict[str, float],
        *,
        apply_d5_fn: Any,
        threshold: float = 0.50,
    ) -> Dict[str, Any]:
        """Applies ONLY differential RoPE rotation delta_diff = target_delta - current_delta."""
        t0 = time.perf_counter()
        n_aged, n_restored, n_noop = 0, 0, 0
        readonly_d2_spans: List[Tuple[Tuple[int, int], float]] = []

        for sid in self.span_order:
            rec = self.spans[sid]
            prob = float(target_probs.get(sid, 0.0))
            rec.last_prob = prob
            active = prob >= threshold
            target_delta = (self.delta_age * prob) if active else 0.0

            if rec.token_start < self.readonly_prefix_len:
                if active:
                    readonly_d2_spans.append(((rec.token_start, rec.token_end), prob))
                continue

            delta_diff = target_delta - rec.current_delta
            if abs(delta_diff) < 1e-3:
                n_noop += 1
                continue

            apply_d5_fn(
                past_key_values,
                [((rec.token_start, rec.token_end), 1.0)],
                delta_pos=delta_diff,
                rope_theta=self.rope_theta,
                start_layer_frac=self.start_layer_frac,
            )
            if delta_diff < 0:
                n_aged += 1
            else:
                n_restored += 1
            rec.current_delta = target_delta

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        stats = {
            "op_ms": round(elapsed_ms, 3),
            "n_aged": n_aged,
            "n_restored": n_restored,
            "n_noop": n_noop,
            "readonly_d2_spans": readonly_d2_spans,
            "cached_vec_kb": round(self.total_cached_vector_bytes() / 1024.0, 2),
        }
        self.history_ops.append(stats)
        return stats

    def step_with_d3(
        self,
        past_key_values: Any,
        gate_model: Any,
        hq_per_layer: Sequence[torch.Tensor],
        *,
        apply_d5_fn: Any,
        threshold: float = 0.50,
    ) -> Dict[str, Any]:
        """Full closed-loop turn step: Real D3 incremental scoring -> Differential RoPE sync."""
        t0 = time.perf_counter()
        probs = self.score_spans_with_d3(gate_model, hq_per_layer)
        d3_ms = (time.perf_counter() - t0) * 1000.0
        sync_stats = self.sync_kv_to_targets(
            past_key_values, probs, apply_d5_fn=apply_d5_fn, threshold=threshold
        )
        sync_stats["d3_ms"] = round(d3_ms, 3)
        sync_stats["probs"] = probs
        return sync_stats

    def restore_all_spans(self, past_key_values: Any, *, apply_d5_fn: Any) -> Dict[str, Any]:
        return self.sync_kv_to_targets(past_key_values, {}, apply_d5_fn=apply_d5_fn)
